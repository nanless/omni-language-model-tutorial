# Omni & Speech Language Model Tutorial: Overview & Navigation

🌐 [简体中文](../chapters/00_overview.md) ｜ **English**

You whisper to your phone, "Check tomorrow's flights for me." Before the screen lights up, the assistant picks up the hesitation in your pause and begins replying in under half a second. In richer settings, it also watches a live camera feed, notices a whistling kettle in the kitchen, senses urgency in your tone, and yields the floor the instant you cut in.

Starting from basic one-dimensional audio sampling, this tutorial guides you step by step through the math, training and reinforcement learning methods, and real-time systems engineering of speech, general-audio, and omni-modal language models.

- **First-time readers**: Open the zero-install [Browser Lab 1 (Compression & Distortion)](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) and [Browser Lab 4 (Full-Duplex Barge-In & Latency)](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) first to hear ultra-low bitrates flatten Mandarin tones and feel the one-second conversational pause. Browse all six labs in the [Browser Labs Index](../assets/readme/lab/README_EN.md), then spend 15 minutes running the pure-NumPy [Quickstart](00a_quickstart.md) on your laptop.
- **Follow a beginner-friendly causal ramp**: After the [Quickstart](00a_quickstart.md), [Chapter 0](00_math-foundations.md) builds the minimal signal, information, and attention bedrock for Gates 1A and 1B (with four heavy proofs tucked into collapsible drawers and a ~45-minute Track A intuition pass), before progressing smoothly through Problem Definition (Ch. 1) → Front-Ends & Codecs (Ch. 2–3) → Single-Stream Hearing (Ch. 4 ASR) → Single-Stream Speaking (Ch. 5 TTS) → Multi-Stream Omni Synthesis (Ch. 6). Readers with DSP or text-LLM experience can jump in via **Track C** in Section 3.
- **Engineering and reproduction**: When ready for multi-GPU fine-tuning or live production deployment, pair the main chapters with the **[8 Source & Capstone Handbooks](../codes/chapters/ch00/research_en/README.md)**—including the [HB-07 End-to-End Capstone](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)—and the [Upstream Repository Guide](../codes/chapters/ch00/upstream/README_EN.md).

> **Information cutoff: 2026-12-15**. This edition adds 22 papers and technical reports from December 2026 plus an earlier analysis of binary gradient estimators. Check the model version, split and measurement conditions before reusing a benchmark or cost estimate.

> **Four-Stop Page Compass (Formula-Free Guide · Figs. 0 & 143)**
>
> - **See the three core tensions first ([§1](#sec-1))**: Pair Fig. 0 with `Lab 1` and `Lab 4` to grasp modality rate mismatch, diminishing RVQ returns, and the three V2V latency tiers.
> - **Scan all 26 chapters & 8 handbooks in one table ([§2](#sec-2))**: Check prerequisites, figure counts, and companion `HB-00`–`HB-07` manuals at a glance.
> - **Lock in your study track ([§3](#sec-3))**: Trace the Fig. 143 subway map, test four hands-on prediction cases, pick **Track A, B, C, or D**, and run `first_omni_lab.py`.
> - **Navigate by figure or audible failure mode ([§5–§9](#sec-5))**: Use the consolidated 169-figure map, the unified 18-chapter 112-WAV audition table, and `chapter00_exercises.py` to launch Week 1.

---

<a name="sec-1"></a>

## 1. What Kind of Tutorial Is This?

Traditional voice assistants chain three modules in series—speech recognition (ASR), a text LLM, and text-to-speech (TTS)—much like talking over a walkie-talkie. You stop talking, wait over a second while the system transcribes, thinks, and speaks back, and lose tone, laughter, hesitation, and room sounds at the text choke point.

Modern speech and omni language models bridge acoustic waveforms and semantic reasoning directly. The table below maps the six progressive core stages of this book:

| Core Stage | Real-World Problem Solved | Key Mechanisms | Chapters |
|---|---|---|---|
| **Front-Ends & Codecs** | Compress fast waveforms into compact tokens that still sound clear | STFT/Mel, SSL encoders, RVQ/FSQ, causal vocoders | Ch. 2–3 |
| **Single-Stream & Gen Tasks** | Master single-stream hearing (ASR) and speaking (TTS), then reasoning & AV | LLM-ASR/RNN-T, OT-CFM flow-matching TTS, Audio CoT | Ch. 4–5, 7–8 |
| **Multi-Stream Omni Backbones** | Align text, speech, and video running at different frame rates in one brain | Delay Pattern, RQ-Transformer, Thinker–Talker, 3D TMRoPE | Ch. 6 |
| **Full-Duplex Agents** | Separate "uh-huh" backchannels from barge-in while controlling cost | 5-state FSM, semantic EOT, WebRTC, KV rollback | Ch. 9–10 |
| **Data, RL & Serving** | Curate audio corpora, align with SFT/RL, and deploy on tight VRAM | Pretraining, preference SFT, audio RL, disaggregated serving | Ch. 11–14 |
| **Eval & Frontiers** | Catch benchmark/license traps and extend to safety, arrays & health | Four red lines, watermarks, diffusion LM, mic arrays & health | Ch. 15–20 |

Before turning to formal equations, examine Figure 0 below. Generated directly on CPU by the repository's quickstart script with a fixed seed, it places the three central tensions of this field side by side:

![Figure 0: Modality rate mismatch, RVQ bitrate-distortion trade-off, and full-duplex latency comparison](../figures_en/fig00_omni_overview.png)

Read Figure 0 from left to right and notice three critical visual cues:

- **(a) Logarithmic horizontal axis**: Each major tick marks a 10× jump, not a linear step. A 24 kHz waveform streams 24,000 samples/s, Log-Mel drops to 100 frames/s, self-supervised encoders to 50 frames/s, and modern codecs to 12.5 frames/s—still roughly 3× faster than spoken text (~4 tokens/s). Bridging this 6,000× gap is the theme of Chapters 2–3.
- **(b) Diminishing returns in residual quantization**: On the same 2.56 s four-vowel clip, stage 1 ($Q=1$, 50 bps) keeps only a rough envelope at 3.35 dB Mel SNR. Adding stage 2 jumps by `+2.97 dB` to 6.32 dB, while moving from $Q=3 \to 4$ (200 bps) adds just `+1.45 dB` (reaching 9.43 dB). Later codebooks cost more tokens for smaller fidelity gains.
- **(c) Watch the 200 ms human turn-taking line**: A classic cascade stacks endpointing, transcription, LLM first token, TTS first packet, and network buffering into 1,150 ms (5.75× human turn pauses). Native full-duplex steps causal streams in parallel to reach 320 ms, close to natural face-to-face rhythm.

> **Scope & Listen-First Tip**: Figure 0 uses a controlled synthetic vowel clip to isolate bitrate vs. distortion cleanly without background noise; real-model leaderboards live in Chapter 15 and [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md). To build auditory intuition first, audition the **[4 Featured A/B Contrasts on the Course Homepage](https://nanless.github.io/omni-language-model-tutorial/site_en/#course-cases)** or browse the [Section 7 Audio Map](#audio-assets).

To keep numbers consistent across chapters, the table below summarizes the three canonical Voice-to-Voice (V2V) latency tiers; detailed hop-by-hop breakdowns and P95 tail curves appear in [Chapter 10](10_voice-agent-engineering.md#sec-10-1) and [Appendix B](22_appendix-guide.md#sec-22-3):

| V2V Latency Tier | Typical Total Latency | Conversational Feel & Architecture | Main References |
|---|---|---|---|
| **Classic Unoptimized Cascade** | `1,150 ms` (sum of stage medians in a separate simulation: `785 ms`) | Walkie-talkie feel: conservative silence wait plus serial ASR/LLM/TTS | Fig. 0, `00a`, Ch. 1, 10 |
| **Optimized Speculative Cascade** | `370–410 ms` | Faster via semantic EOT, preemptive LLM generation, and clause TTS | Ch. 1, Ch. 10 |
| **Native Full-Duplex S2S** | `240 ms` before network buffering, `320 ms` with an 80 ms buffer | Live phone-call feel: causal dual streams near ~`200 ms` human gap | Fig. 0, `00a`, Ch. 1, 9–10 |

---

<a name="sec-2"></a>

## 2. Overview of All 26 Chapters and 8 Handbooks

This tutorial uses clean separation of concerns: **26 core chapters** focus on durable principles, step-by-step derivations, hand-worked anchors, and failure boundaries, while **8 source and capstone handbooks (`HB-00`–`HB-07`)** cover multi-GPU training recipes, upstream code walkthroughs, and production deployment. The repository ships **36 pure-NumPy zero-GPU kernel modules (58 source files), 338 runnable exercises, 169 bilingual figures, 112 deterministic audition WAVs, and 6 offline browser labs**.

> **Zero-Jump Physical Causal Order**: All 26 chapters sit in beginner-first causal order—master acoustic representations and neural codecs (Ch. 2–3), build single-stream hearing (Ch. 4 ASR), single-stream speaking (Ch. 5 TTS/OT-CFM), and multi-stream omni synthesis (Ch. 6–8), ground five-state full-duplex dialogue and Voice Agent systems with zero RL overhead (Ch. 9–10), advance through data curation, anti-forgetting SFT, offline preference alignment, and online audio RL plus DuplexPO (Ch. 11–13), finish production serving, evaluation red lines, and safety governance (Ch. 14–16), and explore four frontier extensions (Ch. 17–20). Numeric chapter order is the optimal reading order with zero forward jumps.

The unified roadmap table below indexes all 26 chapters (169 figures total) across five progressive stages:

| Stage & Doc | File & Prerequisite | Figs | One-Line Core Focus |
|---|---|---|---|
| Stage 0 · Overview | [`00_overview.md`](00_overview.md) (None) | 2 | Motivation, Fig. 0 tensions, Fig. 143 track map & roadmap |
| Stage 0 · Quickstart | [`00a_quickstart.md`](00a_quickstart.md) (None) | 1 | Zero-install labs, rate/irony hooks & 15-min pure-NumPy starter lab |
| Stage 0 · Ch. 0 | [`00_math-foundations.md`](00_math-foundations.md) (Linear Gates) | 8 | Gates 1A–1B signal, info & attention bedrock (folded proofs + 8 exercises) |
| Stage 0 · Ch. 1 | [`01_problem-definition.md`](01_problem-definition.md) (Gate 1A) | 5 | Five model boundaries, rate gap, six paradigms & voice tax |
| Stage 1 · Ch. 2 | [`02_acoustic-frontends-ssl.md`](02_acoustic-frontends-ssl.md) (Gate 1B) | 8 | STFT/Mel, causal conv receptive fields, SSL encoders & adapters |
| Stage 1 · Ch. 3 | [`03_neural-codecs-tokenizers.md`](03_neural-codecs-tokenizers.md) (Gate 2a) | 11 | VQ/RVQ/FSQ, semantic distillation, low-rate codecs & vocoders |
| Stage 2 · Ch. 4 | [`04_asr-translation-speaker.md`](04_asr-translation-speaker.md) (Gate 2b) | 10 | Single-stream hearing: CTC/RNN-T, LLM-ASR, text stabilizers, S2ST & diarization |
| Stage 2 · Ch. 5 | [`05_tts-speech-generation.md`](05_tts-speech-generation.md) (Gate 2b) | 10 | Single-stream speaking: 4-quadrant TTS, 1D OT-CFM/CFG, cloning & prosody |
| Stage 2 · Ch. 6 | [`06_multistream-omni-architectures.md`](06_multistream-omni-architectures.md) (Gate 2b) | 10 | Multi-stream omni synthesis: Delay Pattern, RQ-Transformer, Thinker–Talker & TMRoPE |
| Stage 2 · Ch. 7 | [`07_audio-understanding-reasoning.md`](07_audio-understanding-reasoning.md) (Gate 2b) | 9 | CLAP, Audio QA, emotion/SER, Audio CoT & interpretability |
| Stage 2 · Ch. 8 | [`08_music-sfx-av-generation.md`](08_music-sfx-av-generation.md) (Gate 2b) | 8 | Music & SFX, native joint audio-video diffusion & separation |
| Stage 3 · Ch. 9 | [`09_full-duplex-dialogue.md`](09_full-duplex-dialogue.md) (Gate 2b) | 10 | L0–L3 full-duplex, 5-state FSM, semantic EOT & backchannels |
| Stage 3 · Ch. 10 | [`10_voice-agent-engineering.md`](10_voice-agent-engineering.md) (Gate 1A+2b) | 8 | WebRTC/SIP, barge-in rollback, Bluetooth traps & unit economics |
| Stage 4 · Ch. 11 | [`11_data-engineering-and-multimodal-pretraining.md`](11_data-engineering-and-multimodal-pretraining.md) (Gate 2b) | 6 | Audio scaling laws, corpus curation, dedup & 4-modality pretraining |
| Stage 4 · Ch. 12 | [`12_multimodal-sft-and-preference.md`](12_multimodal-sft-and-preference.md) (Gate 2b) | 3 | Multimodal SFT, 5 anti-forgetting defenses, `varlen` packing & offline DPO/SimPO/KTO |
| Stage 4 · Ch. 13 | [`13_audio-reinforcement-learning.md`](13_audio-reinforcement-learning.md) (Gate 2b+3) | 6 | Minimal MDP, online GRPO/GSPO, Flow-GRPO, DiffRO & full-duplex DuplexPO |
| Stage 5 · Ch. 14 | [`14_streaming-serving-edge.md`](14_streaming-serving-edge.md) (Gate 1B+2b+3) | 9 | Disaggregated serving, few-step distillation, mixed quant & edge |
| Stage 5 · Ch. 15 | [`15_evaluation-benchmarks-selection.md`](15_evaluation-benchmarks-selection.md) (Gate 1A+2b) | 7 | Four evaluation red lines, SOTA matrices, licenses & selection |
| Stage 5 · Ch. 16 | [`16_safety-watermarking-privacy.md`](16_safety-watermarking-privacy.md) (Gate 2b+3) | 7 | Audio jailbreaks, partial spoof localization, watermarks & privacy gate |
| Stage 6 · Ch. 17 | [`17_continuous-and-diffusion-audio-lm.md`](17_continuous-and-diffusion-audio-lm.md) (Gate 3) | 6 | Extension I: Tokenizer-free continuous latent AR & discrete diffusion LMs |
| Stage 6 · Ch. 18 | [`18_spatial-array-enhancement-bridge.md`](18_spatial-array-enhancement-bridge.md) (Gate 3) | 7 | Extension II: FOA spatial audio, mic-array bridge & generative SE |
| Stage 6 · Ch. 19 | [`19_embodied-av-avatars-gui-agents.md`](19_embodied-av-avatars-gui-agents.md) (Gate 2b+3) | 5 | Extension III: AV clock sync, live avatars, Voice-to-GUI & Audio-VLA |
| Stage 6 · Ch. 20 | [`20_clinical-neuro-and-scientific-acoustics.md`](20_clinical-neuro-and-scientific-acoustics.md) (Gate 2b+3) | 5 | Extension IV (Elective): Clinical pathology, neural speech & bioacoustics |
| App. A | [`21_appendix-symbols-math.md`](21_appendix-symbols-math.md) (Reference Lookup) | 2 | Global notation, tensor axis bridge, glossary & 15 convention trap cards |
| App. B | [`22_appendix-guide.md`](22_appendix-guide.md) (Reference Triage) | 2 | Field map, 6-layer fault triage tree, 12 on-call cards & capstones |
| App. C | [`23_appendix-advanced-math.md`](23_appendix-advanced-math.md) (Gate 3 Proofs) | 4 | Proof toolbox: 6 derivations, boundary checks `E23-01..06` & verifiers |

All **8 source and capstone handbooks** live in [HB-00](../codes/chapters/ch00/research_en/README.md), covering codecs (`HB-01`), inference (`HB-02`), GPU training & RL (`HB-03`), serving & Voice Agents (`HB-04`), all 338 exercises & 112 WAVs (`HB-05`), benchmark & license ledgers (`HB-06`), and the [HB-07 End-to-End Full-Duplex Voice Agent & Omni LoRA Capstone](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md).

---

<a name="sec-3"></a>

## 3. Four Reading Tracks & Four-Gate Math Ladder (Tracks A–D)

This section is the book's **single canonical reading-route reference**, linked directly from [Appendix B §22.1](22_appendix-guide.md#sec-22-1). Before choosing a track, note how the **four-gate linear math ladder** keeps prerequisites manageable:

1. **Gate 1A ([Ch. 0 §0.1](00_math-foundations.md#sec-0-1)) → Unlocks Ch. 1**: Real sampling, decibels, dot products, and entropy—no complex numbers and no backpropagation.
2. **Gate 1B ([Ch. 0 §0.2](00_math-foundations.md#sec-0-2)) → Unlocks Ch. 2**: Complex phasors, STFT/Mel, 1D convolution receptive fields, attention and 1D RoPE.
3. **Gates 2a & 2b (derived just in time across Ch. 3–6; indexed in [Ch. 0 §0.3.1](00_math-foundations.md#sec-0-3-1)) → Unlocks Ch. 3–16**: VQ/RVQ/FSQ in Chapter 3, followed by CTC in Chapter 4, 1D OT-CFM and CFG in Chapter 5, and multi-codebook delay patterns plus 3D TMRoPE in Chapter 6 with zero front-loaded bloat.
4. **Gate 3 ([Appendix C](23_appendix-advanced-math.md)) → On Demand**: Graduate derivations (RL variance, discrete diffusion ELBO, FOA harmonics, Hessian quantization) live separately—skip on your first pass.

**Try four prediction cases as you pick your route** (time budgets below are planning aids; predict each outcome before checking the perturbation):

1. **Frame pooling and first-group span** ([synthesize a vowel](00a_quickstart.md) with NumPy, then read [§1.4](01_problem-definition.md#sec-1-4)): Pooling two frames gives a `20 ms` token hop while the first group needs `35 ms` of audio (if you see `63` frames, switch from `quickstart_demo` to `first_omni_lab`). *Change one condition*: Pool eight frames—does the first packet arrive at `80 ms`? No: the first group requires `95 ms` of audio, and offline fitting cannot time live packet delivery.
2. **Barge-in and stale callback generations** ([interrupt an order lookup](09_full-duplex-dialogue.md) after Lab 4, then read [§10.1](10_voice-agent-engineering.md#sec-10-1)): When the user replaces order A with B mid-reply, halt playback immediately and advance the main task generation (if A keeps playing, inspect both the playback queue and the callback's generation tag). *Change one condition*: If lookup A returns after B and succeeds, should the agent read A aloud? Never—discard stale-generation results.
3. **Text-only ceiling on sarcastic speech** ([test sarcasm](01_problem-definition.md#sec-1-4-3) after Gate 1A, then revisit [audio reasoning](07_audio-understanding-reasoning.md)): In the independent XOR model, a `25%` sarcasm rate caps optimal text-only accuracy at `75%` even at zero WER (scores above `75%` point to speaker leakage or broken independence). *Change one condition*: Raise sarcasm to `50%` and text-only accuracy drops to `50%`, carrying `0 bit` of mutual information about intent.
4. **Undersampling aliasing and recording confounders** ([check birdsong](20_clinical-neuro-and-scientific-acoustics.md#sec-20-3) after [sampling](00_math-foundations.md#sec-0-1-1)): Change the pure tone to `6412 Hz` and sample at `8 kHz` without filtering—it folds back to `1588 Hz` (if the peak vanishes, inspect the anti-alias filter). *Change one condition*: Switch to `16 kHz` so the tone stays in band, and hold site plus recorder fixed before attributing accuracy changes to bandwidth.

See the companion [Four-Station Learning Path](../docs/learning-path-en.md) for walkthroughs, or run `.venv/bin/python scripts/learning_path.py --quiz` from the repository root. Use the compact selector table below to pick your track, then follow Figure 143 and the steps underneath:

| Track | Best For | Budget | Core Outcome |
|---|---|---|---|
| **Track A** | Product architects, tech leads, big-picture readers | `6–8 hours` | Master six paradigms, latency/cost math & red lines |
| **Track B** | Beginners, speech/ML & voice engineers | `~6 weeks` | Build full core mastery & ship a live Voice Agent |
| **Track C** | Experienced speech DSP or text-LLM engineers | `2–4 weeks` | Skip familiar basics; close cross-domain blind spots |
| **Track D** | Researchers & full-stack technical leads | `10–14 weeks` | Derive Gate 3 proofs, frontier extensions & GPU runs |

Inspect the subway map in Figure 143 below to see at a glance how the four tracks stop at—or arch over—the linear math gates:

![Figure 143: Four reading tracks and four-gate linear math ladder subway map](../figures_en/fig143_concept_quickstart_tracks_map.png)

Read Figure 143 in three quick steps to lock in your route:

1. **Start with the four vertical shaded gate columns**: Moving left to right, they mark Gate 1A (Sampling · dB · Entropy), Gate 1B (STFT · Conv1D · Attention), Gates 2a/2b (RVQ · CTC · OT-CFM · Multi-Stream), and Gate 3 (Appendix C advanced math and frontier extensions). Each column supports the chapter stations framed inside it.
2. **Trace the four horizontal colored lines and dashed arches**: Solid rings mark required core stops; dashed arches mark sections you can safely skip on pass one. Track A (red-orange) jumps past codecs after Chapter 1 straight to the Ch. 9/10/15 selection ledgers; Track B (dark green) finishes the core spine, skips Chapters 17–20 on pass one, and lands on the HB-07 capstone (the Appendix C audit at that stop is only for Track D); Track C (blue) skips familiar basics to tackle cross-domain blind spots; Track D (purple) makes zero skips.
3. **Pick your starting card**: Choose the card on the left that matches your time budget and clear only the shaded math gates along your line instead of trying to swallow the whole book upfront.

### Track A · Weekend Architecture Sprint (6–8 hours)

- **Step 1 (1 hour)**: Finish the [Quickstart](00a_quickstart.md) plus Browser Labs 1 and 4 to feel rate distortion and the one-second latency wall.
- **Step 2 (3 hours)**: Follow the [Ch. 0 ~45-minute Track A intuition pass](00_math-foundations.md#sec-0-1) for Gate 1A takeaways (skipping folded proof drawers on pass one), then read [Chapter 1](01_problem-definition.md) to internalize the five model boundaries, rate gap, and six architectural paradigms.
- **Step 3 (3 hours)**: Focus on [Ch. 9 §9.1–§9.2](09_full-duplex-dialogue.md#sec-9-1), [Ch. 10 §10.1 & §10.4](10_voice-agent-engineering.md#sec-10-1), [Ch. 11 §11.2](11_data-engineering-and-multimodal-pretraining.md#sec-11-2), and [Chapter 15](15_evaluation-benchmarks-selection.md).
- **Exit capability**: Classify all six paradigms, budget V2V latency and per-minute costs, catch evaluation and license traps, and defend architecture choices.

### Track B · Core Algorithms & Voice Agent Spine (~6 weeks)

- **Week 1 (Foundations)**: Complete [Quickstart](00a_quickstart.md) → Gate 1A → [Ch. 1](01_problem-definition.md) → Gate 1B → [Ch. 2](02_acoustic-frontends-ssl.md).
- **Weeks 2–3 (Codecs, Single-Stream ASR/TTS & Multi-Stream Omni)**: Learn Gate 2a just in time inside [Ch. 3](03_neural-codecs-tokenizers.md) (VQ/RVQ/FSQ), then progress smoothly through [Ch. 4 (single-stream ASR & CTC)](04_asr-translation-speaker.md) → [Ch. 5 (single-stream TTS & 1D OT-CFM)](05_tts-speech-generation.md) → [Ch. 6 (multi-stream omni Delay Pattern & TMRoPE)](06_multistream-omni-architectures.md) and finish Chapters 7–8 (skip `[★★]` advanced sections on pass one).
- **Weeks 4–5 (Full-Duplex, Post-Training, Serving & Safety)**: Progress in physical chapter order through [Ch. 9 (five-state full-duplex & turn-taking physics)](09_full-duplex-dialogue.md) → [Ch. 10 (Voice Agent systems)](10_voice-agent-engineering.md) → [Ch. 11 (data curation & pretraining)](11_data-engineering-and-multimodal-pretraining.md) → [Ch. 12 (anti-forgetting SFT & offline preference)](12_multimodal-sft-and-preference.md) → [Ch. 13 (online audio RL & DuplexPO)](13_audio-reinforcement-learning.md) → [Ch. 14–16 (serving, evaluation red lines & safety governance)](14_streaming-serving-edge.md), pairing [Ch. 3 §3.3.4 (Mandarin tones)](03_neural-codecs-tokenizers.md#sec-3-3-4), [Ch. 4 §4.2.5 (Code-switching)](04_asr-translation-speaker.md#sec-4-2-5), and [§4.3 (Simultaneous translation)](04_asr-translation-speaker.md#sec-4-3).
- **Week 6 (Capstone)**: Practice troubleshooting with [Appendices A & B](21_appendix-symbols-math.md) and build the live WebRTC Voice Agent and Omni LoRA in [HB-07](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md) (skip Appendix C on pass one).

<a id="omni-mini-14d"></a>

> **🚀 14-Day Zero-GPU Sprint & 9-Station `Omni-Mini` Hands-On Build Thread** (for beginners who want to wire together an end-to-end voice agent spine in two weeks using pure CPU/NumPy while skipping folded proof drawers and `[★★]` sections on pass one):
>
> - **Days 1–2 (Signal Rulers & Problem Map)**: `Overview` → `Quickstart` → [Ch. 0 · Station 1a](00_math-foundations.md#omni-mini-1a) (PCM SQNR & causal attention) → [Ch. 1](01_problem-definition.md) (rate wall & sarcasm collapse).
> - **Days 3–4 (Acoustic Front-Ends & Discrete Codecs)**: [Ch. 2 · Station 1b](02_acoustic-frontends-ssl.md#omni-mini-1b) (conv receptive field & projector pooling) → [Ch. 3 · Station 2](03_neural-codecs-tokenizers.md#omni-mini-2) (RVQ loop & `Lab 01`).
> - **Days 5–7 (Single-Stream ASR/TTS Before Multi-Stream Fusion)**: [Ch. 4 · Station 3](04_asr-translation-speaker.md#omni-mini-3) (CTC prefix decoding) → [Ch. 5 · Station 4](05_tts-speech-generation.md#omni-mini-4) (1D OT-CFM & `Lab 03`) → [Ch. 6 · Station 5](06_multistream-omni-architectures.md#omni-mini-5) (Delay Pattern / 3D TMRoPE & `Lab 02`).
> - **Days 8–10 (Reasoning, Full-Duplex & Voice Agent Milestone)**: Ch. 7–8 core (`TSR` & `ITU-R BT.1359`) → [Ch. 9 · Station 6](09_full-duplex-dialogue.md#omni-mini-6) (5-state FSM & `Lab 04`) → [Ch. 10 · Station 7](10_voice-agent-engineering.md#omni-mini-7) (`played_ms` phantom rollback + **`HB-07 Stage A` 6-script pure-CPU loop**).
> - **Days 11–12 (Data Curation, Anti-Forgetting SFT & Audio RL)**: Ch. 11 cleaning funnel → [Ch. 12 · Station 8a](12_multimodal-sft-and-preference.md#omni-mini-8a) (text-replay knee & DPO) → [Ch. 13 · Station 8b](13_audio-reinforcement-learning.md#omni-mini-8b) (`§13.1–13.2.1` GRPO intuition & `Lab 05`).
> - **Days 13–14 (Streaming Quantization & Release Sign-Off)**: [Ch. 14 · Station 9a](14_streaming-serving-edge.md#omni-mini-9a) (hop-normalized RTF, hetero quant & `Lab 06`) → [Ch. 15 · Station 9b](15_evaluation-benchmarks-selection.md#omni-mini-9b) (4 eval red lines & 4-layer license sign-off) + Ch. 16 safety guardrails and [Appendix B](22_appendix-guide.md) triage.

### Track C · DSP & LLM Background Fast-Track (2–4 weeks)

- **Speech DSP / Mic-Array background**: Skim sampling and STFT/Mel in Ch. 0 (§0.1.1–0.1.2, §0.2.1–0.2.2) and focus on convolutions, attention, and RoPE (§0.2.3–0.2.5). Advance through Ch. 3, 5, 6, 9–14, [Ch. 18](18_spatial-array-enhancement-bridge.md) (bridging from *Microphone Array Signal Processing*), and [HB-07](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md).
- **Text-only LLM background**: Skim probability and standard attention in Ch. 0 (§0.1.3–0.1.4, §0.2.4) and study sampling aliasing, STFT/Mel, and 1D RoPE (§0.1.1–0.1.2, §0.2.1–0.2.2, §0.2.5). Advance through Ch. 1–6, 9–14 and [HB-07](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md) to close acoustic blind spots including bandwidth cutoffs, KV memory walls, INT4 vocoder buzz, and tone collapse.

### Track D · Frontier Research & Capstone Deployment (10–14 weeks)

- **Core mastery**: Complete Track B in full, including pure-NumPy kernel checks, all four unfolded Chapter 0 proof drawers, and all `[★★]` advanced sections.
- **Advanced math & extensions**: Work through all six toolboxes in [Appendix C Gate 3](23_appendix-advanced-math.md) alongside all four Frontier Extensions ([Chapters 17–20](17_continuous-and-diffusion-audio-lm.md)).
- **Reproduction**: Pair all [8 Layer-2 Handbooks](../codes/chapters/ch00/research_en/README.md) with pinned upstream repositories for multi-GPU reproduction and full-stack triage.

---

<a name="sec-4"></a>

## 4. Chapter-by-Chapter Learning Objectives: What You Will Be Able to Solve

Not sure whether a chapter matches your goal? Below is a plain-language summary of what real-world problem every one of the 26 documents solves.

### Onboarding & Foundations (`00_overview` – Ch. 1)

- **[Overview (`00_overview.md`)](00_overview.md)** (this page): Gives you the global map—what to hear first, what to run first, and which sections you can safely skip.
- **[Quickstart (`00a_quickstart.md`)](00a_quickstart.md)**: Sets up a zero-GPU Python workbench in 5 minutes, verifies the 6,000× rate gap and cascade irony collapse firsthand, walks through a standalone waveform → Mel → RVQ → latency-budget script, and exports a playable vowel WAV.
- **[Ch. 0 · Just-in-Time Signal, Information & Attention Foundations](00_math-foundations.md)**: Compute sampling rates, entropy, STFT frames, convolutional spans, and RoPE dot products—with a ~45-minute first-pass guide, four collapsible proof drawers, and a downstream index pointing to quantization, CTC, flow matching, and multi-stream schedules.
- **[Ch. 1 · Problem Definition & Six Paradigms](01_problem-definition.md)**: Explains why native omni models replace cascades. You will classify five model types, calculate 6,000× rate-gap context growth, and explain the "voice tax" drop in reasoning.

### Front-Ends & Neural Codecs (Ch. 2–3)

- **[Ch. 2 · Acoustic Front-Ends, SSL Encoders & Projectors](02_acoustic-frontends-ssl.md)**: Shows how raw sound turns into LLM-ready features. You will hand-compute STFT frame rates and receptive fields, compare speech vs. general-audio SSL encoders, and choose memory-safe adapters.
- **[Ch. 3 · Neural Audio Codecs, Tokenizers & Vocoders](03_neural-codecs-tokenizers.md)**: Solves how to compress waveforms to ~12.5 Hz discrete tokens and decode them without clicks. You will fix codebook collapse, separate semantic and acoustic streams, and eliminate chunk-seam pops with Hann OLA.

### Single-Stream ASR/TTS, Multi-Stream Omni & Audio Tasks (Ch. 4–8)

- **[Ch. 4 · ASR, Post-ASR Text, Simultaneous Translation & Speaker Intelligence](04_asr-translation-speaker.md)**: Grounds single-stream "sound-to-text" first, from batch transcription to low-jitter live captions and multi-speaker meetings (with §4.3 S2ST and §4.4 speaker intelligence tiered `[★★]` Advanced). You will compare CTC/RNN-T/LLM-ASR, stabilize partial captions, and tame Chinese stutter loops and Inverse Text Normalization (ITN).
- **[Ch. 5 · TTS, Zero-Shot Cloning & Conversational Generation](05_tts-speech-generation.md)**: Grounds single-stream "text-to-sound" next, pairing Ch. 4's ITN with its inverse G2P front-end and showing how modern TTS clones a voice from 3 seconds of audio with natural laughter and pacing. You will derive 1D OT-CFM flow matching and Classifier-Free Guidance (CFG) from scratch and tune CFG without clipping.
- **[Ch. 6 · Multi-Stream & Omni-Modal Backbones](06_multistream-omni-architectures.md)**: Synthesizes single-stream hearing and speaking into one multi-stream brain across mismatched text, multi-codebook speech, and video frame rates. You will compare Flatten, Parallel, Delay Pattern, and RQ-Transformer costs, explain Thinker–Talker decoupling, and compare 3D TMRoPE clocks of 40 ms (Qwen2.5-Omni) and 80 ms (Qwen3-Omni).
- **[Ch. 7 · General Audio Understanding, SER, Reasoning & Interpretability](07_audio-understanding-reasoning.md)**: Tackles why models hear words yet miss sarcasm or audio events. You will align audio and text, diagnose inverted scaling in long audio chain-of-thought, and inspect hallucinations with probes and AudioSAE.
- **[Ch. 8 · Music, SFX, Native AV Generation & Prompted Separation](08_music-sfx-av-generation.md)**: Extends Ch. 5's 1D flow matching beyond speech to the full audiovisual scene. You will understand DiT conditioning, long-form music stability, joint audio-video sync, and text/visual-prompted stem separation.

### Full-Duplex Dialogue, Post-Training Alignment & Production Safety (Ch. 9–16)

- **[Ch. 9 · Full-Duplex Dialogue, Turn-Taking & Interruption](09_full-duplex-dialogue.md)**: Unpacks how an assistant listens while speaking, keeps talking through "uh-huh", and halts within 150 ms on real barge-in using a five-state FSM and semantic endpointing.
- **[Ch. 10 · End-to-End Voice Agent Engineering & Economics](10_voice-agent-engineering.md)**: Brings models onto real phones and browsers. You will compare WebRTC vs. WebSocket packet loss, roll back unplayed history cleanly, avoid Bluetooth 3.4 kHz muffling, and budget API vs. GPU break-even.
- **[Ch. 11 · Audio Data Engineering & Multimodal Pretraining](11_data-engineering-and-multimodal-pretraining.md)**: Answers where clean speech corpora come from and how to add audio without erasing text skills via multi-stage filtering, four-layer licensing gates, deduplication, and text-replay schedules.
- **[Ch. 12 · Multimodal SFT, Anti-Forgetting Defenses & Offline Preference Alignment](12_multimodal-sft-and-preference.md)**: Solves how to teach spoken instruction adherence without eroding text reasoning via five anti-forgetting defenses, leak-free `varlen` packing, and duration-safe offline preference optimization (DPO/SimPO/KTO).
- **[Ch. 13 · Online Audio Reinforcement Learning, Flow-RL & Full-Duplex Alignment](13_audio-reinforcement-learning.md)**: Builds from a three-page episodic MDP primer to diagnose GRPO zero-variance collapse, stabilize sparse MoE routing with GSPO, balance DiffRO and Flow-GRPO, and align turn timing with DuplexPO.
- **[Ch. 14 · Streaming Serving, Distillation, Quantization & Edge](14_streaming-serving-edge.md)**: Fits large omni models onto tight VRAM at high concurrency using Roofline profiling, stage-disaggregated serving, 2-step flow distillation, and mixed-precision vocoder tails.
- **[Ch. 15 · Datasets, Benchmarks, Red Lines & System Selection](15_evaluation-benchmarks-selection.md)**: Equips you to spot flawed leaderboards and hidden license traps using four evaluation red lines, like-for-like SOTA matrices, and four-layer open-weight license checks.
- **[Ch. 16 · Audio Safety, Forgery Localization, Watermarking & Privacy](16_safety-watermarking-privacy.md)**: Guards the final pre-release production gate against audio jailbreaks and partial splices, contrasts washed-out waveform watermarks with surviving latent watermarks, and maps global compliance rules.

### Four Frontier Extensions & Appendices (Ch. 17–20, App. A/B/C)

- **[Ch. 17 · Extension I — Tokenizer-Free Continuous & Discrete Diffusion Audio LMs](17_continuous-and-diffusion-audio-lm.md)**: Explores next-generation alternatives beyond RVQ: noise-stabilized continuous latent AR plus parallel masked and block-causal discrete diffusion.
- **[Ch. 18 · Extension II — Spatial Audio, Mic-Array Bridge & Generative SE](18_spatial-array-enhancement-bridge.md)**: Explores how denoising can affect ASR and how to evaluate observation adding. It also covers 3D FOA sound fields and the directional information lost in mono, and uses comb filtering to explain the processing budget of under 5 ms in an open-fit hearing aid example.
- **[Ch. 19 · Extension III — Talking Avatars, Voice-to-GUI & Embodied Audio-VLA](19_embodied-av-avatars-gui-agents.md)**: Connects speech to live faces, screens, and physical robots via ITU lip-sync tolerances, long-session clock drift control, tactile audio sensing and spoken stop commands. The example budgets under 50 ms for local detection alone. Stopping also takes time for audio framing, control-bus communication and deceleration.
- **[Ch. 20 · Extension IV (Elective) — Clinical Pathology, Neural Speech & Scientific Acoustics](20_clinical-neuro-and-scientific-acoustics.md)**: Examine how endpoints can cut off a stutter, and how bandwidth and recording conditions affect silent speech, birdsong and bearing diagnostics.
- **[Appendix A · Global Symbols, Tensor Axes, Glossary & Traps](21_appendix-symbols-math.md)**: Quick desktop lookup for unifying notation, fixing cross-repo tensor axis transposes, and avoiding 15 common numerical bugs.
- **[Appendix B · Study Paths, Field Map, Fault Triage & Projects](22_appendix-guide.md)**: On-call playbook for tracing live latency spikes, echo loops, clicks, or quantization drops top-down through six system layers.
- **[Appendix C · Gate 3 Advanced Math Toolbox](23_appendix-advanced-math.md)**: Self-contained graduate proofs for audio RL, discrete diffusion, contrastive bounds, FOA harmonics, and Hessian quantization—open only when needed.
---

<a name="sec-5"></a>

## 5. Visual Navigation Map: All 169 Bilingual Figures

The textbook includes **169 numbered bilingual figures**: 99 deterministic pure-NumPy quantitative plots (`Fig. 0`–`Fig. 4`, `Fig. 6`–`Fig. 87`, including `80b / 82b`, plus `Fig. 155`–`Fig. 164`) and 70 conceptual architecture and mechanism diagrams (`Fig. 88`–`Fig. 154` and `Fig. 165`–`Fig. 167`).

**Three tips for reading figures**: (1) On **architecture diagrams**, locate input and output first, then follow arrows to watch tensor rates shrink; (2) on **quantitative plots**, check axis units, log scales, and red threshold lines before comparing curves; (3) on **comparison charts**, look for knees, crossovers, and failure boundaries first, then read the algebra. The consolidated five-stage map below summarizes all 169 figures:

| Stage Scope | Total Figs | Per-Chapter Figure IDs & Visual Focus |
|---|---:|---|
| **Overview, Quickstart & Ch. 0–1** (4 Docs) | 16 | Overview (Figs. 0, 143; 2), Quickstart (Fig. 165; 1), Ch. 0 (Figs. 1–4, 88–90, 145; 8), Ch. 1 (Figs. 6–8, 93–94; 5): log rate gap, 4-track subway map, sampling/STFT/GQA/RoPE & six paradigm topologies |
| **Ch. 2–3: Front-Ends & Codecs** (2 Docs) | 19 | Ch. 2 (Figs. 9–13, 95–97; 8), Ch. 3 (Figs. 14–19, 80, 91, 98–100; 11): HTK/Slaney Mel, SSL RF, STE/RVQ/FSQ, Mandarin pitch contours & causal vocoder latency |
| **Ch. 4–8: ASR, TTS, Omni & Gen Audio** (5 Docs) | 47 | Ch. 4 ASR (Figs. 25–29, 80b, 104–106, 144; 10), Ch. 5 TTS (Figs. 30–34, 92, 107–109, 147; 10), Ch. 6 Multi-Stream Omni (Figs. 20–24, 101–103, 146, 152; 10), Ch. 7 Reasoning (Figs. 35–39, 110–112, 161; 9), Ch. 8 Music/AV (Figs. 40–44, 113–115; 8) |
| **Ch. 9–16: Full-Duplex, Post-Training, Serving, Eval & Safety** (8 Docs) | 56 | Ch. 9 Full-Duplex (10), Ch. 10 Voice Agent (8), Ch. 11 Data/Pretrain (6), Ch. 12 SFT/Pref (3), Ch. 13 Online RL/DuplexPO (6), Ch. 14 Disaggregated/Quant (9), Ch. 15 Four Red Lines (7), Ch. 16 Safety/Watermarks (7) |
| **Ch. 17–20 & Appendices A/B/C** (7 Docs) | 31 | Ch. 17 Continuous/Diffusion (6), Ch. 18 Spatial/Arrays (7), Ch. 19 Avatars/Embodied (5), Ch. 20 Clinical/Bioacoustics (5), App. A/B/C (Figs. 83–87, 140–142; 8) |

---

<a name="sec-6"></a>

## 6. Ten Conceptual Threads Connecting All 26 Chapters

When studying any single chapter, anchor it back to one of these ten threads running across the entire book:

1. **Three-Stage Rate Compression**: Raw waveforms (16–48 kHz) → Mel spectrograms (100 Hz) → encoders/codecs (50–12.5 Hz) → spoken semantics (~4 tokens/s). Quantified in Ch. 1, built in Ch. 2–3, and trimmed further via dynamic pruning in Ch. 14.
2. **Causality & Streaming Latency**: Speaking while listening forbids peeking at future frames—linking causal convolutions (Ch. 0), Hann OLA and causal vocoders (Ch. 3), streaming ASR (Ch. 4), full-duplex turns (Ch. 9), and the 5 ms hearing-aid wall (Ch. 18).
3. **Modality Gap & "Voice Tax"**: Naively feeding speech into a text LLM erodes reasoning. Ch. 1 measures the drop, Ch. 6 decouples Thinker–Talker brains, and Ch. 11–13 protect text skills via replay and surgical masks.
4. **Quantization & Distortion Trade-Offs**: From PCM bit depth (Ch. 0) and RVQ/FSQ depth (Ch. 3) to Mandarin pitch collapse (Ch. 3) and mixed-precision vocoder tails (Ch. 14), every bit saved trades off a specific audible cue.
5. **Multi-Modal Spatiotemporal Alignment**: How do mismatched rates share one backbone? Ch. 6 contrasts Flatten, Parallel, Delay Pattern, RQ-Transformer, and 3D TMRoPE; Ch. 8 and Ch. 19 extend sync to live video and avatars.
6. **Evolution of Generative Modeling**: Audio generation progresses from discrete autoregressive tokens to straight-line OT-CFM flow matching, few-step distillation, and tokenizer-free continuous and discrete diffusion (Ch. 5, 8, 14, 17).
7. **Full-Duplex Timing & Rollback**: Natural conversation demands four tight links: echo cancellation (AEC), semantic endpointing, `DUAL` hold for backchannels, and 150 ms barge-in with millisecond-exact history rollback (Ch. 9–10).
8. **Data Curation & Reward Alignment**: Model ceilings start with clean deduplicated corpora (Ch. 11) and finish with audio-aware post-training addressing GRPO zero-variance collapse, spikes in DiffRO gradient variance at low temperatures, and WER reward hacking (Ch. 13).
9. **Evaluation Red Lines & Unit Economics**: Every leaderboard claim must pass four evaluation red lines and four-layer license checks (Ch. 15), then survive Roofline VRAM and per-minute cost math (Ch. 14, 10).
10. **Real-World Physical & Clinical Boundaries**: Real audio lives outside quiet studios. Ch. 16 and 18–20 extend models to reverberant rooms, adversarial spoofing, embodied robots, stuttering, and bioacoustics.

---

<a name="sec-7"></a>

## 7. Local Reproduction & Complete 18-Chapter, 112-WAV Audio Map

After setting up `.venv` via the [Quickstart](00a_quickstart.md), run these three commands from the repository root to verify your zero-GPU workbench (substitute `.\.venv\Scripts\python.exe` on Windows PowerShell):

```bash
.venv/bin/python -m codes.chapters.ch00.first_omni_lab --save-wav
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --lang en
.venv/bin/python -m unittest discover -s tests -v
```

Entry points for all 338 exercises live in the [Code Directory Guide](../codes/chapters/README_EN.md) and [HB-05 Exercises & Audio Manual](../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md).

<a id="audio-assets"></a>

### Complete 18-Chapter, 112-WAV Audition Map (Indexed by Audible Failure Mode)

> **Listening Safety Notice**: Lower your playback volume before opening any `.wav` clip—pure tones, clicks, high-CFG clipping, INT4 buzzing, and fault alarms sound markedly louder than speech. Headphones are recommended for stereo full-duplex (Ch. 9) and binaural 3D spatial clips (Ch. 18).

The [Course Homepage Contrast Showcase](https://nanless.github.io/omni-language-model-tutorial/site_en/#course-cases) features **4 quick-start A/B pairs (8 WAVs)**; the unified table below indexes all **112 deterministic WAV clips across 18 chapters** by what your ears can hear (Chapters 4–6 bind to frozen `ch05`/`ch06`/`ch04` audio folders for reproducible paths):

| Chapter | WAVs | What You Can Hear | Chapter & Manifest |
|---|---:|---|---|
| Ch. 0 | 4 | High-frequency chirp folding down (aliasing) & gritty 4-bit PCM quantization | [Ch. 0](00_math-foundations.md) · [`ch00 Manifest`](../codes/chapters/ch00/audio/MANIFEST.json) |
| Ch. 2 | 6 | Muffled 8-band Mel inversion & smeared plosives under 12.5 Hz pooling | [Ch. 2](02_acoustic-frontends-ssl.md) · [`ch02 Manifest`](../codes/chapters/ch02/audio/MANIFEST.json) |
| Ch. 3 | 8 | RVQ/FSQ depth sweeps; 160 ms hard-cut chunk clicks vs. smooth Hann OLA | [Ch. 3](03_neural-codecs-tokenizers.md) · [`ch03 Manifest`](../codes/chapters/ch03/audio/MANIFEST.json) |
| Ch. 4 | 6 | 5 dB noise, two overlapping speakers & long silence that triggers hallucinations | [Ch. 4](04_asr-translation-speaker.md) · [`ch05 Manifest`](../codes/chapters/ch05/audio/MANIFEST.json) |
| Ch. 5 | 6 | High-CFG metallic clipping (lower volume!) & neutral/happy/sad prosody | [Ch. 5](05_tts-speech-generation.md) · [`ch06 Manifest`](../codes/chapters/ch06/audio/MANIFEST.json) |
| Ch. 6 | 2 | Aligned multi-codebook speech vs. missing 1-frame (80 ms) delay smear | [Ch. 6](06_multistream-omni-architectures.md) · [`ch04 Manifest`](../codes/chapters/ch04/audio/MANIFEST.json) |
| Ch. 7 | 6 | Alarm/rain mixtures, reversed A-B temporal order & hesitant/excited cues | [Ch. 7](07_audio-understanding-reasoning.md) · [`ch07 Manifest`](../codes/chapters/ch07/audio/MANIFEST.json) |
| Ch. 8 | 6 | Blind chord vs. percussion stem separation & audiovisual timing examples | [Ch. 8](08_music-sfx-av-generation.md) · [`ch08 Manifest`](../codes/chapters/ch08/audio/MANIFEST.json) |
| Ch. 9 | 10 | Stereo full-duplex: 1.2 s dead air, pause cutoffs, backchannel hold vs. stall & echo self-interruption | [Ch. 9](09_full-duplex-dialogue.md) · [`ch11 Manifest`](../codes/chapters/ch11/audio/MANIFEST.json) |
| Ch. 10 | 6 | Bluetooth HFP / telephony narrowband fricative loss, 5% packet-loss PLC repair & echo leak | [Ch. 10](10_voice-agent-engineering.md) · [`ch12 Manifest`](../codes/chapters/ch12/audio/MANIFEST.json) |
| Ch. 11 | 4 | Wild noisy BGM clipping vs. Emilia cleaning; Gen 0 natural vs. Gen 8 monotone collapse | [Ch. 11](11_data-engineering-and-multimodal-pretraining.md) · [`ch09 Manifest`](../codes/chapters/ch09/audio/MANIFEST.json) |
| Ch. 13 | 4 | WER-only robotic drawl vs. prosody guard; GRPO routing jitter vs. stable GSPO | [Ch. 13](13_audio-reinforcement-learning.md) · [`ch10 Manifest`](../codes/chapters/ch10/audio/MANIFEST.json) |
| Ch. 14 | 8 | INT4 vocoder metallic buzz, W4A4 fricative smear & 2-step diffusion collapse | [Ch. 14](14_streaming-serving-edge.md) · [`ch13 Manifest`](../codes/chapters/ch13/audio/MANIFEST.json) |
| Ch. 16 | 8 | Partial splice spoofing, high-freq PGD perturbation, ambient prompt injection & latent watermarks | [Ch. 16](16_safety-watermarking-privacy.md) · [`ch17 Manifest`](../codes/chapters/ch17/audio/MANIFEST.json) |
| Ch. 17 | 6 | Unstabilized continuous AR late-half drift vs. noise floor, plus few-step discrete diffusion artifacts | [Ch. 17](17_continuous-and-diffusion-audio-lm.md) · [`ch16 Manifest`](../codes/chapters/ch16/audio/MANIFEST.json) |
| Ch. 18 | 8 | Over-denoised underwater musical noise, binaural panning vs. mono collapse & hearing-aid comb echo | [Ch. 18](18_spatial-array-enhancement-bridge.md) · [`ch15 Manifest`](../codes/chapters/ch15/audio/MANIFEST.json) |
| Ch. 19 | 4 | 120 ms visual-beat lip lag, robotic contact slip & factory-floor spoken emergency stop | [Ch. 19](19_embodied-av-avatars-gui-agents.md) · [`ch18 Manifest`](../codes/chapters/ch18/audio/MANIFEST.json) |
| Ch. 20 | 10 | Flattened Mandarin tones, stutter blocks, breath cues, birdsong aliasing & bearing fault whine | [Ch. 20](20_clinical-neuro-and-scientific-acoustics.md) · [`ch19 Manifest`](../codes/chapters/ch19/audio/MANIFEST.json) |

Beyond the 112 synthetic WAVs above, the repository includes 9 standalone real-voice excerpts ([Real-Voice Manifest](../assets/audio/real_voice/MANIFEST.json)); see the [Audio Listening & Verification Guide](../docs/audio-listening.md#english) for signal checks and blind-comparison protocols.

---

<a name="sec-8"></a>

## 8. Frequently Asked Questions (FAQ)

**Can I learn the entire book on a regular laptop with zero GPU?**

Yes. All 26 chapters, 6 zero-install browser labs, 112 audition WAVs, 36 pure-NumPy kernel modules (58 source files), and 338 exercises run in seconds on a laptop CPU. You only need a GPU when you follow the multi-GPU fine-tuning or production serving recipes in [HB-01 through HB-07](../codes/chapters/ch00/research_en/README.md).

**Where should I start if my math or signal-processing background is rusty?**

Do not read all of Chapter 0 upfront. Audition the four homepage contrasts, run the [Quickstart](00a_quickstart.md), then read only the visible intuition spine of [Gate 1A (§0.1)](00_math-foundations.md#sec-0-1) (skipping the four collapsible proof drawers on pass one) before jumping straight into [Chapter 1](01_problem-definition.md). Return to Gate 1B (§0.2) right before Chapter 2, and learn Gates 2a/2b just in time inside Chapters 3–6 (indexed in [Ch. 0 §0.3.1](00_math-foundations.md#sec-0-3-1)), skipping [Appendix C](23_appendix-advanced-math.md) on your first pass.

**Which chapters matter most if I only want architecture selection or a Voice Agent?**

Follow **Track A (Weekend Architecture Sprint)**: start with the [Quickstart](00a_quickstart.md) and [Chapter 1](01_problem-definition.md), then focus on [Chapters 9–10](09_full-duplex-dialogue.md) (full-duplex, WebRTC & costs), [Ch. 14 §14.2–§14.3](14_streaming-serving-edge.md#sec-14-2) (disaggregated serving & quantization), and [Chapter 15](15_evaluation-benchmarks-selection.md) (red lines & selection). Keep [Appendix B §22.3](22_appendix-guide.md#sec-22-3) bookmarked for live triage.

**How should bilingual readers pair the Chinese and English editions?**

Every one of the 26 chapters, 8 handbooks, 169 figures, and 6 browser labs shares identical section, equation, and exercise numbering with a one-click language switch at the top. Read concepts in whichever language feels smoother, and flip editions—or consult the [Appendix A Bilingual Glossary](21_appendix-symbols-math.md) and the [151-Term Bilingual Glossary](../docs/glossary.md#english)—whenever matching paper terminology or upstream code.

**Can I compare WER, MOS, or UTMOS numbers directly across different papers?**

No. Different text normalizers alone can shift WER by several percentage points on the same audio, human MOS drifts across listening panels, and neural proxy scores compress at the top end. Always enforce the [Chapter 15 Evaluation Red Lines](15_evaluation-benchmarks-selection.md) before ranking models.

**What if images fail to load or equations do not render?**

Keep the repository directory layout intact when opening Markdown files locally so relative figure paths stay valid. For completely offline reading with crisp vector math, open [`site_en/index.html`](../site_en/index.html) in any browser or read [`dist/omni-lm-tutorial-en.pdf`](../dist/omni-lm-tutorial-en.pdf)—both bundle offline vector SVG equation rendering with zero CDN dependency.

---

<a name="sec-9"></a>

## 9. Week-1 Hands-On Starter Checklist

- [ ] **Day 1**: Lower your volume, listen to all 4 A/B homepage contrasts, and trigger "Mandarin tone collapse" in Lab 1 and "cafe false barge-in" in Lab 4.
- [ ] **Day 2**: Follow the [Quickstart (`00a`)](00a_quickstart.md) to set up `.venv` in 5 minutes and run `.venv/bin/python -m codes.chapters.ch00.first_omni_lab --save-wav` to export and hear your own NumPy-synthesized `first_vowel.wav`.
- [ ] **Day 3**: Run all four "Change One Line" experiments in the Quickstart and pick your canonical study track (**Track A, B, C, or D**) from Section 3 above.
- [ ] **Day 4**: Complete [Chapter 0 Gate 1A (§0.1)](00_math-foundations.md#sec-0-1) and run `.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --lang en` to verify your setup.
- [ ] **Day 5**: Read [Chapter 1](01_problem-definition.md) and explain the 6,000× rate gap, the six paradigms, and the "voice tax" in your own words.
- [ ] **Day 6**: On Track A, jump directly to Chapters 9–10 and 14; on Tracks B or C, advance to [Gate 1B (§0.2)](00_math-foundations.md#sec-0-2) and [Chapter 2](02_acoustic-frontends-ssl.md).
- [ ] **Day 7**: Bookmark [Appendix A (Symbols)](21_appendix-symbols-math.md) and [Appendix B (Fault Triage)](22_appendix-guide.md) as permanent desk references as you progress.

---

> 📄 Page Info: 2 figures (Figs. 0, 143) | Next: [Quickstart: 15-Minute Zero-GPU Lab](00a_quickstart.md) | [Chapter 0: Just-in-Time Signal, Information & Attention Foundations](00_math-foundations.md) | [Appendix C: Gate 3 Advanced Math Toolbox](23_appendix-advanced-math.md)
