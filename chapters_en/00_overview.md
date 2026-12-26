# Omni & Speech Language Model Tutorial: Overview & Navigation

🌐 [简体中文](../chapters/00_overview.md) ｜ **English**

You whisper to your phone, "Check tomorrow's flights for me." Before the screen lights up, the voice assistant catches the hesitation in your pause and begins replying in under half a second. In richer settings, it also sees a live camera feed, notices a whistling kettle in the kitchen, senses urgency or sarcasm in your tone, and yields the floor the moment you cut in to change your mind. Starting from basic one-dimensional sound-wave sampling, this book follows a zero-forward-reference physical causal order to explain the mathematical principles, training and reinforcement learning methods, and real-time voice agent systems engineering behind speech, general-audio, and omni-modal language models.

> **Prerequisites & Reading Guide**: Information cutoff: 2026-12-25. All 26 main chapters, 8 source handbooks, 268 pinned upstream open-source repositories, 36 pure-NumPy kernels, 338 exercises, 39 pairs of bilingual chapter teaching SVGs + 169 bilingual figures, 18 real audio masters + 9 standalone LibriVox excerpts + 112 deterministic contrast WAVs, and 14 offline interactive tools (6 full labs + 8 chapter micro-simulators) run on an ordinary CPU laptop with zero GPU. Model API status, experiment versions, and measurement dates are listed separately; check the data split and input conditions before citing a leaderboard or estimating costs.
>
> - **First-time setup & auditory intuition**: Open the zero-install [Lab 1 (Compression Bitrate & Distortion)](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) and [Lab 4 (Full-Duplex Barge-In & Latency)](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) first (see all 14 offline interactive tools in the [Interactive Tools Index](../assets/readme/lab/README_EN.md)), then spend 15 minutes running your first pure-NumPy experiment in the [Quickstart](00a_quickstart.md).
> - **Zero-background equation reading guide**: All 485 standard numbered equations (+ 3 grouped multi-tag blocks in Ch. 15, 488 real `\tag` display blocks) follow one consistent rhythm—plain-language physical intuition first, symbol-by-symbol meanings and units next, then a tiny hand-worked substitution check and an explicit failure boundary. Paired with 39 bilingual chapter teaching SVGs and 14 browser tools, you can grasp the mechanism from figures and numbers first whenever a derivation slows you down.
> - **Three high-frequency tool entry points**: Look up terms as you read in the [Interactive Plain-Language Glossary (glossary.html)](../site_en/glossary.html) (backed by the source [151-Term Bilingual Glossary](../docs/glossary.md#english)); inspect the [Ecosystem & Three-Track Cost Dashboard (ecosystem.html)](../site_en/ecosystem.html) as of 2026-12-25, covering 268-repo license audits, 7 like-for-like state-of-the-art (SOTA) benchmark matrices, and shutdown/three-track pricing; and browse semantic lab commands with `python3 scripts/omni_lab.py list --lang en`.

![Global Knowledge Relay Map: From 16 kHz Sound Waves to Real-Time Full-Duplex Voice Agents](../figures_en/svg/svg_overview_roadmap.svg)

When reading the global knowledge relay map above, establish your bearings with three questions:

- **Which arrows to follow**: Read solid arrows from left to right for direct prerequisites; dashed arrows show on-demand cross-links. The teal bar along the bottom summarizes four typical tracks—Track A (Weekend Sprint & Engineering Selection), Track B (Zero-Background Core Spine), Track C (DSP / LLM Targeted Fast-Track), and Track D (Frontier Research & Full-Stack Reproduction). See the track table in [Section 3](#sec-3) for exact chapter scopes.
- **How the layers are organized**: The five-color legend at the top separates five themes—Signals & Representations (`Signal & Repr`), Codecs & Backbones (`Codec & LLM`), Understanding & Frontiers (`Audio & Adv.`), Real-Time & Serving (`Live & Deploy`), and Alignment & Safety Gates (`Align & Safety Gate`)—moving across four columns in physical causal order. The badges in the bottom-right corner of the 12 chapter cards indicate math gates (`Gate 1A / 1B`, `Gate 2a`, `Gate 2b`, `Gate 3 Ext.`) or chapter focus (`Entry Map`, `50 → 12.5 Hz`, `Core Spine`, `Audio + AV`, `Live Eng.`, `Alignment`, `Edge Serving`, `Ship Gate`).
- **How it helps you choose a route**: Identify the column that matches your goal and enter on the corresponding track. On **Track A** for voice agent engineering and selection, follow `00a` → Ch. 0 Gate 1A intuition → Ch. 1, 9–10, `11.2`, `14.2–14.3`, and 15. For codec or backbone R&D, follow **Track B** (Ch. 0–16) or **Track C** (`2–4 weeks` targeted fast-track) without tackling frontier extensions upfront.

---

<a name="sec-1"></a>

## 1. What Kind of Tutorial Is This? Three Core Tensions and Latency Tiers

Traditional voice assistants chain three modules in series—"automatic speech recognition (ASR) → text LLM → text-to-speech (TTS)"—making interaction feel like talking over a walkie-talkie. You stop speaking and wait while the system transcribes, thinks, and reads back a reply; tone, laughter, pauses, and ambient sounds get flattened into plain text, and serial waits stack past one second. The central job of modern speech, audio, and omni-modal language models is to bridge three fundamental gaps between continuous sound waves and discrete semantic reasoning. Figure 0 below, generated on CPU by the repository's zero-GPU starter script with a fixed seed, places all three tensions on one canvas:

![Figure 0: Modality rate gap, RVQ bitrate-distortion curve, and full-duplex latency comparison](../figures_en/fig00_omni_overview.png)

Read Figure 0 from left to right and check three key scales and turning points:

- **(a) A 6,000× rate gap on a logarithmic horizontal axis**: Each major tick marks a 10× jump. Moving top to bottom, speech sequences compress stage by stage: raw 24 kHz pulse-code modulation (`PCM`, the digital sequence sampled by a microphone at a fixed rate) streams 24,000 samples/s; Log-Mel spectrograms (`Log-Mel`, time-frequency maps warped to human pitch perception) drop to 100 frames/s (100 Hz); self-supervised learning encoders (`SSL`, encoders that learn acoustic features from massive unlabeled speech) run at 50 frames/s; and neural codecs (`Codec`, networks that compress waveforms into discrete indices and reconstruct audio back) fall to 12.5 frames/s (12.5 Hz). Even at 12.5 Hz, audio still runs roughly three times faster than spoken language (~4 tok/s, discrete text tokens generated per second). Compressing this gap is the focus of Chapters 2–3.
- **(b) Diminishing marginal returns in residual vector quantization (RVQ)**: `RVQ` first approximates speech features coarsely with a small Stage-1 codebook, then uses later stages to patch the residual error left by earlier stages. The vertical axis `SNR` measures signal-to-noise ratio in decibels (`dB`), where higher values mean closer acoustic reconstruction, and the horizontal axis `bps` is bits per second. Quantizing the same 2.56 s four-vowel synthetic clip at 25 Hz with codebook size `K=4` (`log2(4) = 2` bits per codeword) across `Q=1..4` stages yields `25 Hz × 1 × log2(4) = 50 bps` per stage, adding 50 bps per extra stage. `Q=1` (50 bps) keeps only a rough contour at 3.35 dB SNR; `Q=2` (100 bps) jumps +2.97 dB to 6.32 dB; `Q=3` (150 bps) reaches 7.98 dB; and `Q=4` (200 bps) narrows to +1.45 dB (9.43 dB total). Later stages cost more compute for smaller perceptual gains.
- **(c) Measured against the 200 ms human pause line**: A classic cascade waits sequentially through voice activity detection and end-of-turn (`VAD/EOT`, 300 ms), speech recognition (`ASR`, 200 ms), LLM time to first token (`TTFT`, time from input to the first output token, 350 ms), speech synthesis (`TTS`, 220 ms), and network buffering (80 ms), summing to `1,150 ms` (5.75× the 200 ms pause). Native full-duplex end-to-end speech-to-speech (`S2S`, direct audio-in and audio-out without a text handoff) advances causal frames in parallel, cutting total latency to `320 ms` (3.59× faster) and approaching face-to-face conversation.

> **Failure Boundary**: Figure 0 uses controlled synthetic vowels strictly to isolate bitrate-vs.-error mechanics. Real-model leaderboards and test conditions appear in [Chapter 15](15_evaluation-benchmarks-selection.md), [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md), and the [Ecosystem Dashboard](../site_en/ecosystem.html); do not substitute synthetic curves for real selection.

Across the book, end-to-end Voice-to-Voice (V2V) round-trip latency uses the three canonical tiers below; P95 (the latency ceiling met by 95% of requests) tail analysis appears in [Chapter 10](10_voice-agent-engineering.md#sec-10-1) and [Appendix B](22_appendix-guide.md#sec-22-3). Figure 0(c)'s `1,150 ms` sits `365 ms` above Chapter 10's `785 ms` sum of serial stage medians because the former includes conservative silence-wait and network/queue tail budgets, whereas the latter directly sums per-stage medians:

| Latency Tier | Typical Total Latency | Conversational Feel & System Characteristics | Main References |
|---|---|---|---|
| **Classic Unoptimized Cascade** | `1,150 ms` (with network/queue tail budget; sum of serial stage medians is `785 ms`, a `365 ms` gap) | Walkie-talkie feel: conservative silence wait plus serial transcription and synthesis create clear pauses | Fig. 0, `00a`, Ch. 1, 10 |
| **Optimized Speculative Cascade** | `370–410 ms` | Faster via semantic endpoint prediction, speculative LLM pre-generation, and clause-level streaming TTS | Ch. 1, Ch. 10 |
| **Native Full-Duplex S2S (End-to-End Speech-to-Speech)** | `240 ms` on-server; `320 ms` with an `80 ms` network buffer | Phone-call feel: direct audio-in/audio-out with causal dual streams listening while speaking, near the ~`200 ms` human rhythm | Fig. 0, `00a`, Ch. 1, 9–10 |

---

<a name="sec-2"></a>

## 2. All 26 Main Chapters, 8 Practical Handbooks, and Tooling Ecosystem

This tutorial is structured in two layers: **26 main chapters** focus on principles, zero-skip derivations, hand-worked examples, and failure boundaries, numbered in beginner sequential order; **8 practical handbooks (`HB-00`–`HB-07`)** cover multi-GPU training recipes and production engineering, paired with 36 pure-NumPy kernels (58 source files) and 18 real audio masters + 9 standalone LibriVox excerpts + 112 deterministic contrast WAVs.

| Stage & Doc | File & Prerequisite | Figures (169 PNG + 39 SVG) | Problems Solved After Reading |
|---|---|---|---|
| Stage 0 · Overview | [`00_overview.md`](00_overview.md) (None) | 2 numbered + 1 teaching SVG | Grasp the three core tensions, choose a reading track, and jump directly to the glossary, ecosystem dashboard, and lab entry points |
| Stage 0 · Quickstart | [`00a_quickstart.md`](00a_quickstart.md) (None) | 1 numbered + 1 teaching SVG | Set up a zero-GPU environment in 15 minutes, audition counterexamples, and run the four-vowel waveform and latency lab |
| Stage 0 · Ch. 0 | [`00_math-foundations.md`](00_math-foundations.md) (Linear Gates) | 8 numbered + 3 teaching SVGs | Build Gates 1A–1B bedrock: sampling, decibels, entropy, STFT/Mel spectrograms, conv receptive fields, grouped-query attention (GQA), and rotary position embeddings (RoPE) |
| Stage 0 · Ch. 1 | [`01_problem-definition.md`](01_problem-definition.md) (Gate 1A) | 5 numbered + 1 teaching SVG | Define boundaries across five speech model types, compute the 6,000× rate gap, and map six paradigms plus the "voice tax" |
| Stage 1 · Ch. 2 | [`02_acoustic-frontends-ssl.md`](02_acoustic-frontends-ssl.md) (Gate 1B) | 8 numbered + 1 teaching SVG | Trace tensor transforms from waveform to continuous features, separate speech vs. audio SSL roles, and design order-preserving projector adapters |
| Stage 1 · Ch. 3 | [`03_neural-codecs-tokenizers.md`](03_neural-codecs-tokenizers.md) (Gate 2a) | 11 numbered + 2 teaching SVGs | Diagnose VQ/RVQ/FSQ codebook collapse, decouple semantic and acoustic streams, and eliminate streaming chunk clicks with Hann OLA |
| Stage 2 · Ch. 4 | [`04_asr-translation-speaker.md`](04_asr-translation-speaker.md) (Gate 2b) | 10 numbered + 2 teaching SVGs | Master single-stream hearing: compare CTC/RNN-T vs. LLM-ASR, tame Chinese inverse text normalization (ITN), and extend to simultaneous translation and speaker diarization |
| Stage 2 · Ch. 5 | [`05_tts-speech-generation.md`](05_tts-speech-generation.md) (Gate 2b) | 10 numbered + 2 teaching SVGs | Master single-stream speaking: derive 1D flow matching (OT-CFM) and classifier-free guidance (CFG, controlling clarity and style strength), plus zero-shot voice cloning |
| Stage 2 · Ch. 6 | [`06_multistream-omni-architectures.md`](06_multistream-omni-architectures.md) (Gate 2b) | 10 numbered + 2 teaching SVGs | Fuse multiple streams into one brain: compare Delay Pattern, RQ, Thinker–Talker, DeltaNet, and 40 ms / 80 ms TMRoPE |
| Stage 2 · Ch. 7 | [`07_audio-understanding-reasoning.md`](07_audio-understanding-reasoning.md) (Gate 2b) | 9 numbered + 1 teaching SVG | Catch subtext and sarcasm, analyze inverted scaling in audio chain-of-thought, and localize acoustic hallucinations with probes |
| Stage 2 · Ch. 8 | [`08_music-sfx-av-generation.md`](08_music-sfx-av-generation.md) (Gate 2b) | 8 numbered + 2 teaching SVGs | Master audio DiT conditioning, prevent long-song tempo drift, synchronize native audio-video generation, and run prompted separation |
| Stage 3 · Ch. 9 | [`09_full-duplex-dialogue.md`](09_full-duplex-dialogue.md) (Gate 2b) | 10 numbered + 2 teaching SVGs | Design an L0–L3 five-state full-duplex dialogue machine and separate backchannels from real interruptions with semantic endpointing |
| Stage 3 · Ch. 10 | [`10_voice-agent-engineering.md`](10_voice-agent-engineering.md) (Gate 1A+2b) | 8 numbered + 1 teaching SVG | Deploy WebRTC/SIP calls, roll back history by played milliseconds, debug Bluetooth narrowband muffling, and budget per-minute unit costs |
| Stage 4 · Ch. 11 | [`11_data-engineering-and-multimodal-pretraining.md`](11_data-engineering-and-multimodal-pretraining.md) (Gate 2b) | 6 numbered + 1 teaching SVG | Build wild-audio cleaning and dedup funnels, enforce licensing gates, and design text replay plus four-modality pretraining |
| Stage 4 · Ch. 12 | [`12_multimodal-sft-and-preference.md`](12_multimodal-sft-and-preference.md) (Gate 2b) | 2 numbered + 1 teaching SVG | Deploy five anti-forgetting defenses, implement `varlen` packing, and resolve DPO duration bias (SimPO/KTO) |
| Stage 4 · Ch. 13 | [`13_audio-reinforcement-learning.md`](13_audio-reinforcement-learning.md) (Gate 2b+3) | 7 numbered + 2 teaching SVGs | Build from a minimal MDP to online GRPO/GSPO, Flow-GRPO, DiffRO, and full-duplex DuplexPO |
| Stage 5 · Ch. 14 | [`14_streaming-serving-edge.md`](14_streaming-serving-edge.md) (Gate 1B+2b+3) | 9 numbered + 1 teaching SVG | Map Prefill vs. Decode compute and bandwidth bottlenecks, and apply stage disaggregation, few-step distillation, and three-subsystem mixed quantization |
| Stage 5 · Ch. 15 | [`15_evaluation-benchmarks-selection.md`](15_evaluation-benchmarks-selection.md) (Gate 1A+2b) | 7 numbered + 1 teaching SVG | Spot inflated leaderboards with four evaluation red lines, and complete commercial selection via like-for-like matrices and the four-layer license tree |
| Stage 5 · Ch. 16 | [`16_safety-watermarking-privacy.md`](16_safety-watermarking-privacy.md) (Gate 2b+3) | 7 numbered + 2 teaching SVGs | Defend against acoustic jailbreaks and partial splices, understand codec-resilient latent watermarks, and satisfy audio compliance gates |
| Stage 6 · Ch. 17 | [`17_continuous-and-diffusion-audio-lm.md`](17_continuous-and-diffusion-audio-lm.md) (Gate 3) | 6 numbered + 2 teaching SVGs | Frontier Extension I: tokenizer-free continuous latent stability and discrete masked / block-diffusion audio language models |
| Stage 6 · Ch. 18 | [`18_spatial-array-enhancement-bridge.md`](18_spatial-array-enhancement-bridge.md) (Gate 3) | 7 numbered + 1 teaching SVG | Frontier Extension II: FOA spatial audio, microphone-array front-end bridging, and the 5 ms open-fit hearing-aid processing budget |
| Stage 6 · Ch. 19 | [`19_embodied-av-avatars-gui-agents.md`](19_embodied-av-avatars-gui-agents.md) (Gate 2b+3) | 5 numbered + 1 teaching SVG | Frontier Extension III: lip-sync tolerances, talking avatars, Voice-to-GUI, and the 50 ms local emergency-stop detection budget |
| Stage 6 · Ch. 20 | [`20_clinical-neuro-and-scientific-acoustics.md`](20_clinical-neuro-and-scientific-acoustics.md) (Gate 2b+3) | 5 numbered + 3 teaching SVGs | Frontier Extension IV (Elective): clinical stuttering and pathological speech, neural speech decoding, and bioacoustic / industrial limits |
| App. A | [`21_appendix-symbols-math.md`](21_appendix-symbols-math.md) (Reference Lookup) | 2 numbered | Global notation table, cross-repo tensor axis bridge, bilingual glossary, and 15 convention check cards |
| App. B | [`22_appendix-guide.md`](22_appendix-guide.md) (Reference Lookup) | 2 numbered | Field map, six-layer fault triage tree, 12 on-call diagnostic cards, and end-to-end capstone acceptance specs |
| App. C | [`23_appendix-advanced-math.md`](23_appendix-advanced-math.md) (Gate 3 Proofs) | 4 numbered + 3 teaching SVGs | Advanced proof toolbox: 6 zero-skip derivations, boundary self-checks `E23-01..06`, and automated verifiers |

All 8 source and capstone handbooks are indexed in [HB-00 Master Index](../codes/chapters/ch00/research_en/README.md): codec source code (`HB-01`), mainstream model inference (`HB-02`), multi-GPU training and RL recipes (`HB-03`), streaming serving and Voice Agents (`HB-04`), the master table of 338 exercises and 139 bundled WAVs (`HB-05`), benchmark snapshots and license audits (`HB-06`), and the [HB-07 End-to-End Full-Duplex Voice Agent and Omni Fine-Tuning Capstone](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md). All 268 pinned upstream repositories are indexed in the [Upstream Repository Index](../codes/chapters/ch00/upstream/README_EN.md).

<details>
<summary>Further Reading: Ten Core Conceptual Threads Running Through the Book</summary>

1. **Three-Stage Rate Compression**: Raw waveforms (16–48 kHz) → Mel spectrograms (100 Hz) → encoders/codecs (50–12.5 Hz) → natural text semantics (~4 tok/s), running through Ch. 1, 2, 3, and 14.
2. **Causality and Streaming Latency**: Anything that speaks while listening cannot peek at future frames—linking causal convolutions (Ch. 0), Hann OLA and causal vocoders (Ch. 3), streaming captions (Ch. 4), full-duplex dialogue (Ch. 9), and the 5 ms hearing-aid latency red line (Ch. 18).
3. **Modality Gap and Anti-Forgetting Against the "Voice Tax"**: Feeding speech straight into a text-only LLM degrades reasoning. Ch. 1 defines the voice tax, Ch. 6 isolates modalities via Thinker–Talker decoupling, and Ch. 11–13 preserve text intelligence with text replay and critical-window masks.
4. **Quantization Error and Distortion Trade-Offs**: From PCM bit depth (Ch. 0) to RVQ/FSQ depth and pitch-contour collapse (Ch. 3) to three-subsystem mixed quantization protecting the vocoder (Ch. 14), every bit saved trades off a specific audible cue.
5. **Multimodal Spatiotemporal Alignment**: Ch. 6 contrasts Flatten, Parallel, Delay Pattern, RQ-Transformer, and 3D TMRoPE; Ch. 8 and Ch. 19 extend alignment to audiovisual sync and multi-clock phase locking.
6. **Evolution of Generative Paradigms**: Speech and audio generation progresses from discrete autoregressive tokens → OT-CFM straight-line flow matching → few-step distillation → tokenizer-free continuous and discrete diffusion (Ch. 5, 8, 14, and 17).
7. **Full-Duplex Timing and State Rollback**: Front-end AEC suppresses echo → semantic endpointing detects turn completion → the `DUAL` state lets backchannels pass → real barge-in halts playback within 150 ms and trims history by played milliseconds (Ch. 9–10).
8. **Data Governance and Reward Alignment**: Ch. 11 sets the model ceiling through cleaning and deduplication; Ch. 12–13 resolve offline duration bias, GRPO zero-variance collapse, low-temperature DiffRO gradient-variance spikes, and single-WER reward hacking.
9. **Evaluation Red Lines and Engineering Economics**: Every metric must pass four evaluation red lines and four-layer license review (Ch. 15) before entering per-minute call cost, VRAM bandwidth, and break-even math (Ch. 10 and 14).
10. **Physical World and Long-Tail Population Boundaries**: Ch. 16, 18, 19, and 20 bring models back to reverberant rooms, adversarial spoofing, physical robots, clinical stuttering, and natural soundscapes to complete real-world deployment boundaries.

</details>

---

<a name="sec-3"></a>

## 3. Track Navigation: Four Routes, the Four-Gate Math Ladder, and the 14-Day Minimal Spine

This section is the single authoritative reading-route reference for the book; both [Appendix B §22.1](22_appendix-guide.md#sec-22-1) and the [Quickstart](00a_quickstart.md) link back here directly. Before picking a route, understand the book's on-demand **four-gate linear math ladder**:

- **Gate 1A ([Ch. 0 §0.1](00_math-foundations.md#sec-0-1)) → Unlocks Ch. 1**: Real-valued sampling, decibels, dot products, and Shannon entropy—zero complex numbers and zero backpropagation.
- **Gate 1B ([Ch. 0 §0.2](00_math-foundations.md#sec-0-2)) → Unlocks Ch. 2**: Complex phasors, STFT/Mel spectrograms, 1D convolution receptive fields, attention, and 1D RoPE.
- **Gates 2a / 2b (derived just in time across Ch. 3–6; indexed in [Ch. 0 §0.3.1](00_math-foundations.md#sec-0-3-1)) → Unlocks Ch. 3–16**: VQ/RVQ/FSQ, CTC, 1D OT-CFM/CFG, and multi-stream delay patterns are derived right where needed to avoid upfront overload.
- **Gate 3 ([Appendix C](23_appendix-advanced-math.md)) → On-Demand Reference**: RL variance proofs, discrete diffusion ELBO, FOA spherical harmonics, and Hessian quantization are archived separately—skip on your first pass.

The table below unifies reader goals with the four standard tracks (**Tracks A–D**) and the **14-day minimal spine**; sections marked `[★★]` in the main text are advanced optional topics that you can skip on pass one:

| Track & Positioning | Best For | Estimated Budget | Core Reading Scope | What You Can Do After |
|---|---|---|---|---|
| **Track A · Weekend Sprint & Engineering Selection** | Product architects, tech leads, engineering evaluators | `6–8 hours` | `00a` → Ch. 0 Gate 1A intuition → Ch. 1, 9–10, `11.2`, `14.2–14.3`, 15 | Distinguish six paradigms, budget three V2V latency tiers and per-minute costs, and avoid evaluation and licensing traps |
| **Track B · Zero-Background Core Spine** | Beginners, algorithm and speech-systems engineers | `~6 weeks` (condensed `14-day` spine below) | `00a` → Ch. 0–16 (skip `[★★]`, folded proofs, Ch. 17–20, and App. C on pass one) → `HB-07` | Master end-to-end principles with zero GPU and ship a WebRTC Voice Agent plus omni fine-tuning |
| **Track C · DSP / LLM Targeted Fast-Track** | Engineers with digital signal processing (DSP) or text-LLM backgrounds | `2–4 weeks` (targeted fast-track) | Skip familiar basics; target Ch. 3, 5–6, 9–14 (DSP adds Ch. 18; LLM adds Ch. 1–2; Ch. 4 optional) → `HB-07` | Rapidly close cross-domain blind spots in tone collapse, VRAM bandwidth walls, vocoder quantization, or sequence modeling |
| **Track D · Frontier Research & Full-Stack Reproduction** | Algorithm researchers, full-stack technical leads | `10–14 weeks` | Full Track B + `[★★]` advanced sections + Gate 3 math and four extensions (App. C + Ch. 17–20) + `HB-00`–`07` | Master advanced proofs, all four frontier extensions, and multi-GPU training reproduction |

![Figure 143: Subway map of the four reading tracks and four-gate linear math ladder](../figures_en/fig143_concept_quickstart_tracks_map.png)

Read the Figure 143 subway map in three steps to lock in your starting point:

1. **Inspect the five vertical shaded zones**: From left to right, the first four zones correspond to Gate 1A, Gate 1B, Gates 2a/2b, and Gate 3 (advanced math plus the four frontier extensions), each supporting the chapter stations inside it; the rightmost amber zone is the practical engineering exit `HB-07`, which requires no Gate 3 math.
2. **Trace the four colored lines and dashed arches**: Solid colored rings mark required stops, while dashed arches mark sections you can skip on pass one. Track A (red-orange) jumps from `00a` and Ch. 1 to Ch. 9–10, `11.2`, `14.2–14.3`, and 15; Track B (dark green) runs through Ch. 0–16, skips Ch. 17–20 and App. C on pass one, and lands on `HB-07`; Track C (blue) targets Ch. 3, 5–6, and 9–14 into `HB-07` (DSP adds Ch. 18, text-LLM adds Ch. 1–2, Ch. 4 optional); Track D (purple) covers every stop.
3. **Select one track for your time budget**: Clear only the shaded math gates along your line, and cross-check models and costs anytime in the [Ecosystem Dashboard](../site_en/ecosystem.html).

<a id="omni-mini-14d"></a>

> **Intuition Anchor**: 14-Day Zero-GPU Minimal Spine (9-Station `Omni-Mini` Build Route)—designed for readers who want to wire together a complete voice agent spine in two weeks using only an ordinary CPU and NumPy, skipping folded proofs and `[★★]` optional sections on pass one:
>
> - **Days 1–2 (Signal Rulers & Problem Map)**: Overview → [Quickstart](00a_quickstart.md) → [Ch. 0 · Station 1a](00_math-foundations.md#omni-mini-1a) (PCM quantization, causal attention & `Sim-01`) → [Ch. 1](01_problem-definition.md) (rate gap & sarcasm collapse).
> - **Days 3–4 (Acoustic Front-Ends & Discrete Codebooks)**: [Ch. 2 · Station 1b](02_acoustic-frontends-ssl.md#omni-mini-1b) (Mel front-end, conv receptive field & `Sim-02`) → [Ch. 3 · Station 2](03_neural-codecs-tokenizers.md#omni-mini-2) (RVQ codebooks & `Lab 01`).
> - **Days 5–7 (Single-Stream Hearing & Speaking Before Multi-Stream Fusion)**: [Ch. 4 · Station 3](04_asr-translation-speaker.md#omni-mini-3) (single-stream CTC transcription & `Sim-04`) → [Ch. 5 · Station 4](05_tts-speech-generation.md#omni-mini-4) (1D OT-CFM speech synthesis & `Lab 03`) → [Ch. 6 · Station 5](06_multistream-omni-architectures.md#omni-mini-5) (Delay Pattern / 3D TMRoPE & `Lab 02`).
> - **Days 8–10 (Acoustic Reasoning, Full-Duplex & Agent Integration)**: Core sections of Ch. 7–8 → [Ch. 9 · Station 6](09_full-duplex-dialogue.md#omni-mini-6) (five-state full-duplex & `Lab 04`) → [Ch. 10 · Station 7](10_voice-agent-engineering.md#omni-mini-7) (`played_ms` rollback straight into `HB-07 Stage A`).
> - **Days 11–12 (Cleaning, Anti-Forgetting & Audio RL)**: Ch. 11 cleaning funnel → [Ch. 12 · Station 8a](12_multimodal-sft-and-preference.md#omni-mini-8a) (text-replay knee, DPO & `Sim-09`) → [Ch. 13 · Station 8b](13_audio-reinforcement-learning.md#omni-mini-8b) (GRPO intuition & `Lab 05`).
> - **Days 13–14 (Streaming Quantization & Release Compliance Sign-Off)**: [Ch. 14 · Station 9a](14_streaming-serving-edge.md#omni-mini-9a) (hop-normalized real-time factor RTF, mixed quantization & `Lab 06`; RTF must stay below 1 for real-time operation) → [Ch. 15 · Station 9b](15_evaluation-benchmarks-selection.md#omni-mini-9b) (four evaluation red lines, four-layer license sign-off & `Sim-12`) + Ch. 16 guardrails (`Sim-13`) and the [Appendix B](22_appendix-guide.md) triage tree.

<details>
<summary>Further Reading: Weekly Breakdown for Tracks A–D and Four Hands-On Prediction Self-Checks</summary>

### Key Execution Notes by Track

- **Track A · Weekend Sprint & Engineering Selection (6–8 hours)**: Spend Hour 1 completing the [Quickstart](00a_quickstart.md) plus Lab 1 and Lab 4; spend the next 3 hours taking the ~45-minute intuition pass through [Ch. 0 §0.1](00_math-foundations.md#sec-0-1) and reading [Ch. 1](01_problem-definition.md); spend the final 3 hours studying [Ch. 9 §9.1–§9.2](09_full-duplex-dialogue.md#sec-9-1), [Ch. 10 §10.1 & §10.4](10_voice-agent-engineering.md#sec-10-1), [Ch. 11 §11.2](11_data-engineering-and-multimodal-pretraining.md#sec-11-2), [Ch. 14 §14.2–§14.3](14_streaming-serving-edge.md#sec-14-2), and [Ch. 15](15_evaluation-benchmarks-selection.md).
- **Track B · Zero-Background Core Spine (~6 weeks)**: Week 1 builds the base (Quickstart → Gate 1A → Ch. 1 → Gate 1B → Ch. 2); Weeks 2–3 tackle core sections of Ch. 3–8; Weeks 4–5 progress sequentially through Ch. 9–16 (skipping `[★★]`, folded proofs, Ch. 17–20, and App. C on pass one) alongside [Ch. 3 §3.3.4 (Mandarin tones)](03_neural-codecs-tokenizers.md#sec-3-3-4), [Ch. 4 §4.2.5 (code-switching)](04_asr-translation-speaker.md#sec-4-2-5), and [§4.3 (simultaneous translation)](04_asr-translation-speaker.md#sec-4-3); Week 6 pairs [Appendices A & B](21_appendix-symbols-math.md) with the [HB-07 Capstone](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md).
- **Track C · DSP / LLM Targeted Fast-Track (2–4 weeks)**: Tailored to readers with digital signal processing (DSP) or text-LLM backgrounds, sharing the core spine of Ch. 3, 5–6, and 9–14 into HB-07. DSP/array engineers can skim Ch. 0 §0.1.1–0.1.2 and §0.2.1–0.2.2, focus on convolution, attention, and RoPE (§0.2.3–0.2.5), and add [Ch. 18](18_spatial-array-enhancement-bridge.md). Text-LLM engineers can skim probability and standard attention (§0.1.3–0.1.4, §0.2.4), focus on sampling aliasing, STFT/Mel, and RoPE, and add Ch. 1–2 (Ch. 4 optional).
- **Track D · Frontier Research & Full-Stack Reproduction (10–14 weeks)**: Expand every folded proof and `[★★]` section on top of Track B, read [Appendix C](23_appendix-advanced-math.md) and [Ch. 17–20](17_continuous-and-diffusion-audio-lm.md), and pair all 8 source handbooks for multi-GPU reproduction.

### Four Hands-On Prediction Self-Checks (Paired with `learning_path.py --lang en --quiz`)

To test which starting line fits you best, compute each prediction mentally from the given parameters before opening the answers below, or verify interactively with `.venv/bin/python scripts/learning_path.py --lang en --quiz` (full walkthrough in the [Four-Station Practice Guide](../docs/learning-path-en.md)):

1. **Frame pooling and first-packet span** ([Quickstart](00a_quickstart.md) + [§1.4](01_problem-definition.md#sec-1-4)): An analysis window is `25 ms` long, starting a new frame every `10 ms` with no zero-padding. Pooling `2` frames per group gives a `20 ms` token hop, and the first group requires `35 ms` of audio. **Predict**: When pooling `8` frames per group, what are the token hop and the audio span needed for the first group? Can offline fitting replace live first-packet timing?
2. **Barge-in and stale callback generations** (Lab 4 + [Ch. 9](09_full-duplex-dialogue.md) + [§10.1](10_voice-agent-engineering.md#sec-10-1)): Two synthesized speech chunks end at `300 ms` and `500 ms`, and only fully played chunks return a playback receipt. Playback is interrupted at `350 ms`; the user changes the main order from `#42` to `#99`, and the `#99` lookup returns first. **Predict**: How many heard chunks are retained by receipt? Should the main task still accept the late, successful `#42` result?
3. **Text-only ceiling on sarcastic speech** (Gate 1A + [§1.4.3](01_problem-definition.md#sec-1-4-3) + [Ch. 7](07_audio-understanding-reasoning.md)): Literal utterances are split `50%` positive / `50%` negative, sarcastic tone independently flips true intent with probability `p`, and transcription has zero errors with no other cues. **Predict**: At `p = 25%` and `p = 50%`, what are the optimal text-only accuracy and the mutual information carried by text?
4. **Undersampling aliasing and recording confounders** ([Sampling](00_math-foundations.md#sec-0-1-1) + [§20.3](20_clinical-neuro-and-scientific-acoustics.md#sec-20-3)): A pure `6412 Hz` tone is sampled directly at `8 kHz` and `16 kHz` with no anti-aliasing filter. **Predict**: Where does the spectral peak land in each case? If field accuracy rises after switching to a higher sample rate, can you attribute the gain directly to bandwidth?

<details>
<summary>Expand to Check Answers and Explanations for All Four Prediction Questions</summary>

1. **Frame pooling and first-packet span**: Pooling `8` frames gives a token hop of `8 × 10 = 80 ms`, while the first group spans `25 + 7 × 10 = 95 ms` (it cannot arrive at `80 ms`, and offline fitting omits network and compute queuing, so it cannot replace live first-packet timing; also, if the terminal shows `63` frames, check codebook size to distinguish `quickstart_demo` from 4-frame-pooled `first_omni_lab`).
2. **Barge-in and stale callback generations**: By whole-chunk receipt, only `1` chunk (the `300 ms` chunk) is retained. Switching to `#99` advances the main task generation from `1` to `2`, so the late `#42` result must be intercepted and discarded by generation ID even though the query succeeded.
3. **Text-only ceiling on sarcastic speech**: At `p = 25%`, optimal text-only accuracy is `75%` (guessing literally, with mutual information ~`0.1887 bit`). At `p = 50%`, accuracy drops to `50%` and mutual information between text and true intent falls to `0 bit`.
4. **Undersampling aliasing and recording confounders**: Sampling at `8 kHz` folds the tone to `|6412 - 8000| = 1588 Hz`, while `16 kHz` keeps it in band at `6412 Hz`. Before comparing bandwidths in the field, hold the recorder, location, and filtering fixed to prevent confounding variables.

</details>

</details>

---

<a name="sec-4"></a>
<a name="sec-5"></a>

## 4. Hands-On Reproduction, Tooling Assets, and Week-1 Checklist

After setting up `.venv` via the [Quickstart](00a_quickstart.md), use the unified semantic entry point [`scripts/omni_lab.py`](../scripts/omni_lab.py) to run experiments and audition guides by chapter number, exercise ID (such as `E04-01` or `E22-09`), or triage card (`C01`–`C08`) without memorizing internal code folder names. On Windows PowerShell, replace `.venv/bin/python` with `.\.venv\Scripts\python.exe`:

```bash
python3 scripts/omni_lab.py list --lang en
.venv/bin/python scripts/omni_lab.py run ch04 --list --lang en
.venv/bin/python scripts/omni_lab.py audio ch14 --lang en
.venv/bin/python -m codes.chapters.ch00.first_omni_lab --save-wav
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --lang en
.venv/bin/python -m unittest discover -s tests -v
```

Entry points for all 338 zero-GPU exercises also live in the [Code Directory Guide](../codes/chapters/README_EN.md) and [HB-05 Exercises & Audio Manual](../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md).

> **Auditory Contrasts**: Lower your playback volume before opening any `.wav` file—pure tones, clicks, high-CFG clipping, INT4 electrical buzz, and industrial fault whines sound noticeably louder than ordinary speech. Headphones are recommended for stereo full-duplex clips (Ch. 9) and binaural 3D spatial sound fields (Ch. 18). For a zero-setup start, open the [4 Featured A/B Failure Contrasts](../site_en/index.html#course-cases) on the course homepage, or run `.venv/bin/python scripts/omni_lab.py audio all --lang en` in your terminal to browse all 18 audio suites.

<details>
<summary>Further Reading: Visual Navigation Table of All 169 Numbered Figures & 39 Teaching SVGs and Three Figure-Reading Rules</summary>

The book includes 39 pairs of bilingual chapter teaching SVGs (including the hero global vector relay map) and 169 numbered bilingual figures (99 pure-NumPy quantitative plots + 70 conceptual architecture and mechanism diagrams). Three figure-reading habits help most: (1) on architecture diagrams, locate inputs and outputs first, then trace arrows to see where tensor dimensions shrink; (2) on quantitative plots, scan axis units, log scales, and red threshold lines first; (3) on comparison charts, look for knees, crossovers, and failure boundaries before reading the derivation.

| Chapter Scope | Figure Count (PNG + SVG) | Per-Chapter Figure IDs & Teaching SVG Distribution |
|---|---:|---|
| **Overview, Quickstart & Ch. 0–1** (4 Docs) | 16 + 6 SVG | Overview (Figs. 0, 143 + 1 SVG), Quickstart (Fig. 165 + 1 SVG), Ch. 0 (Figs. 1–4, 88–90, 145 + 3 SVGs), Ch. 1 (Figs. 6–8, 93–94 + 1 SVG): log rate axis, 4-track subway map, sampling/STFT/GQA/RoPE, and six paradigm topologies |
| **Ch. 2–3: Front-Ends & Codecs** (2 Docs) | 19 + 3 SVG | Ch. 2 (Figs. 9–13, 95–97; 8 + 1 SVG), Ch. 3 (Figs. 14–19, 80, 91, 98–100; 11 + 2 SVGs): HTK/Slaney Mel, SSL receptive fields, STE/RVQ/FSQ, Mandarin four-tone pitch contours, and causal vocoder latency |
| **Ch. 4–8: Hearing, Speaking, Multi-Stream & Generation** (5 Docs) | 47 + 9 SVG | Ch. 4 ASR (10 + 2 SVGs), Ch. 5 TTS (10 + 2 SVGs), Ch. 6 Multi-Stream (10 + 2 SVGs), Ch. 7 Reasoning (9 + 1 SVG), Ch. 8 Music/AV (8 + 2 SVGs), covering Figs. 20–44, 80b, 92, 101–115, 144, 146, 147, 152, 161 |
| **Ch. 9–16: Full-Duplex, Post-Training, Serving, Eval & Safety** (8 Docs) | 56 + 11 SVG | Ch. 9 (10 + 2 SVGs), Ch. 10 (8 + 1 SVG), Ch. 11 (6 + 1 SVG), Ch. 12 (2 + 1 SVG), Ch. 13 (7 + 2 SVGs), Ch. 14 (9 + 1 SVG), Ch. 15 (7 + 1 SVG), Ch. 16 (7 + 2 SVGs) |
| **Ch. 17–20 & Appendices A/B/C** (7 Docs) | 31 + 10 SVG | Ch. 17 (6 + 2 SVGs), Ch. 18 (7 + 1 SVG), Ch. 19 (5 + 1 SVG), Ch. 20 (5 + 3 SVGs), Appendices A/B (Figs. 83–84, 140–141; 2 each), Appendix C (Figs. 85–87, 142; 4 + 3 SVGs) |

</details>

<a id="audio-assets"></a>

<details>
<summary>Further Reading: Master Table of All 139 Bundled WAVs Across 18 Chapters (18 Real Masters + 9 LibriVox + 112 Contrast WAVs)</summary>

The table below organizes the repository's audio assets across 18 chapters by audible failure mode: 18 real audio masters + 9 standalone LibriVox excerpts + 112 deterministic contrast WAVs. Run `scripts/omni_lab.py audio <chXX> --lang en` by chapter number to inspect any suite without memorizing internal folder names:

| Chapter | Clips | Typical Audible Phenomena | Chapter & Manifest |
|---|---:|---|---|
| Ch. 0 | 4 | High-frequency chirp folding downward (aliasing) & gritty 4-bit quantization grain | [Ch. 0](00_math-foundations.md) · [`ch00 Manifest`](../codes/chapters/ch00/audio/MANIFEST.json) |
| Ch. 2 | 6 | Muffled 8-band coarse Mel & smeared plosives from overly coarse 12.5 Hz downsampling | [Ch. 2](02_acoustic-frontends-ssl.md) · [`ch02 Manifest`](../codes/chapters/ch02/audio/MANIFEST.json) |
| Ch. 3 | 8 | RVQ/FSQ depth contrasts; 160 ms hard-cut "click" pops vs. smooth Hann OLA | [Ch. 3](03_neural-codecs-tokenizers.md) · [`ch03 Manifest`](../codes/chapters/ch03/audio/MANIFEST.json) |
| Ch. 4 | 6 | 5 dB noise, two-speaker overlapping barge-in & long silence triggering hallucinations | [Ch. 4](04_asr-translation-speaker.md) · [`ch05 Manifest`](../codes/chapters/ch05/audio/MANIFEST.json) |
| Ch. 5 | 6 | High-CFG metallic clipping distortion (lower volume) & happy/angry/neutral prosody | [Ch. 5](05_tts-speech-generation.md) · [`ch06 Manifest`](../codes/chapters/ch06/audio/MANIFEST.json) |
| Ch. 6 | 2 | Aligned multi-codebook speech vs. blurry ghosting from a missing 1-frame (80 ms) shift | [Ch. 6](06_multistream-omni-architectures.md) · [`ch04 Manifest`](../codes/chapters/ch04/audio/MANIFEST.json) |
| Ch. 7 | 6 | Alarm/rain mixtures, reversed A-B temporal order & hesitant/excited emotional cues | [Ch. 7](07_audio-understanding-reasoning.md) · [`ch07 Manifest`](../codes/chapters/ch07/audio/MANIFEST.json) |
| Ch. 8 | 6 | Blind separation of chord and percussion mixes, plus audiovisual synchronization contrasts | [Ch. 8](08_music-sfx-av-generation.md) · [`ch08 Manifest`](../codes/chapters/ch08/audio/MANIFEST.json) |
| Ch. 9 | 10 | Stereo full-duplex: 1.2 s dead air, hesitation cutoffs, backchannel hold/stall & echo self-interruption | [Ch. 9](09_full-duplex-dialogue.md) · [`ch11 Manifest`](../codes/chapters/ch11/audio/MANIFEST.json) |
| Ch. 10 | 6 | Bluetooth HFP / telephony narrowband fricative loss, 5% packet-loss repair & echo leak | [Ch. 10](10_voice-agent-engineering.md) · [`ch12 Manifest`](../codes/chapters/ch12/audio/MANIFEST.json) |
| Ch. 11 | 4 | Wild noisy clipping vs. Emilia cleaning; 8-generation synthetic recursion collapsing to flat monotone | [Ch. 11](11_data-engineering-and-multimodal-pretraining.md) · [`ch09 Manifest`](../codes/chapters/ch09/audio/MANIFEST.json) |
| Ch. 13 | 4 | Single-WER reward-hacked robotic drawl vs. prosody guard; GRPO routing jitter vs. stable GSPO | [Ch. 13](13_audio-reinforcement-learning.md) · [`ch10 Manifest`](../codes/chapters/ch10/audio/MANIFEST.json) |
| Ch. 14 | 8 | Vocoder INT4 metallic electrical buzz, W4A4 smeared fricatives & 2-step diffusion collapse | [Ch. 14](14_streaming-serving-edge.md) · [`ch13 Manifest`](../codes/chapters/ch13/audio/MANIFEST.json) |
| Ch. 16 | 8 | Partial splice spoofing, high-frequency adversarial perturbation, ambient prompt injection & imperceptible watermarks | [Ch. 16](16_safety-watermarking-privacy.md) · [`ch17 Manifest`](../codes/chapters/ch17/audio/MANIFEST.json) |
| Ch. 17 | 6 | Unstabilized continuous AR late-half tearing drift vs. stabilized output, plus few-step discrete diffusion artifacts | [Ch. 17](17_continuous-and-diffusion-audio-lm.md) · [`ch16 Manifest`](../codes/chapters/ch16/audio/MANIFEST.json) |
| Ch. 18 | 8 | Over-denoised "underwater bubbling" musical noise, binaural panning vs. mono collapse & hollow hearing-aid comb echo | [Ch. 18](18_spatial-array-enhancement-bridge.md) · [`ch15 Manifest`](../codes/chapters/ch15/audio/MANIFEST.json) |
| Ch. 19 | 4 | Visually driven 120 ms lip lag, robotic arm contact slip & shop-floor spoken emergency stop | [Ch. 19](19_embodied-av-avatars-gui-agents.md) · [`ch18 Manifest`](../codes/chapters/ch18/audio/MANIFEST.json) |
| Ch. 20 | 10 | Flattened Mandarin four-tone contours, stutter blocks, breath sounds, aliased birdsong & bearing fault whine | [Ch. 20](20_clinical-neuro-and-scientific-acoustics.md) · [`ch19 Manifest`](../codes/chapters/ch19/audio/MANIFEST.json) |

The repository also includes 9 standalone real-voice reading excerpts (see the [Real-Voice Manifest](../assets/audio/real_voice/MANIFEST.json)); full signal verification and offline paired blind-listening protocols live in the [Audio Listening & Verification Guide](../docs/audio-listening.md#english).

</details>

<details>
<summary>Further Reading: Frequently Asked Questions for Beginners (FAQ)</summary>

- **Can I learn the entire book on an ordinary CPU laptop?** Yes. All 26 main chapters, 14 offline interactive tools (6 full labs + 8 chapter micro-simulators), 139 bundled WAVs, 36 pure-NumPy kernels, and 338 exercises run in seconds on a standard CPU. Rent cloud GPUs using [HB-01–HB-07](../codes/chapters/ch00/research_en/README.md) only when fine-tuning multi-billion-parameter models or testing high-concurrency serving.
- **How should I start if my math or signal-processing background is weak?** Listen to the 4 counterexample pairs and complete the [Quickstart](00a_quickstart.md), then read only the [Ch. 0 Gate 1A (§0.1)](00_math-foundations.md#sec-0-1) intuition spine before entering [Ch. 1](01_problem-definition.md). Return for Gate 1B before Ch. 2, learn Gates 2a/2b just in time across Ch. 3–6, and skip folded proofs and [Appendix C](23_appendix-advanced-math.md) on pass one. Every one of the 485 standard numbered equations (+ 3 grouped Ch. 15 blocks, 488 real `\tag` display blocks) pairs physical intuition with symbol-by-symbol keys and a tiny hand-worked check, supported by 39 teaching SVGs and 14 browser tools.
- **Which chapters should I read if I only care about engineering selection and Voice Agent delivery?** Take **Track A (Weekend Sprint & Engineering Selection)**: `00a` → Ch. 0 Gate 1A intuition → Ch. 1, 9–10, `11.2`, `14.2–14.3`, and 15, pairing them with the [Ecosystem Dashboard](../site_en/ecosystem.html) and the [Appendix B §22.3](22_appendix-guide.md#sec-22-3) fault triage tree.
- **How do the Chinese/English editions and glossaries work together?** Every document includes a one-click language switch at the top, and numbering stays strictly synced across all 26 chapters, 8 handbooks, 169 figures, and 14 interactive tools. For acronym and symbol disambiguation, use the [Interactive Plain-Language Glossary](../site_en/glossary.html), the [Source Glossary](../docs/glossary.md#english), or [Appendix A](21_appendix-symbols-math.md).
- **Can WER, MOS, and UTMOS scores from different papers be compared directly?** No. Different text-normalization rules can shift the same model's WER by several percentage points, and listener panels cause MOS drift. Align test splits and budgets using the [four evaluation red lines in Chapter 15](15_evaluation-benchmarks-selection.md) before comparing models side by side.
- **What if images, equations, or audio seeking do not work locally?** Keep the full repository directory layout intact instead of copying individual Markdown files out. For local course-site reading, run `.venv/bin/python scripts/serve_site.py` from the repository root to start the local preview server with HTTP 206 range support, avoiding `file://` audio-seeking limits and iframe restrictions on embedded micro-simulators, then open `http://127.0.0.1:8877/site_en/index.html` (Chinese edition at `/site/index.html`). You can also open [`site_en/index.html`](../site_en/index.html) directly or read the thousand-page bilingual compiled PDFs—English [`dist/omni-lm-tutorial-en.pdf`](../dist/omni-lm-tutorial-en.pdf) and Chinese [`dist/omni-lm-tutorial.pdf`](../dist/omni-lm-tutorial.pdf), each bundling complete multi-level outline bookmarks and offline vector math rendering with no internet required (for exact page counts, file sizes, and verification metadata of the current build, see [`README_EN.md`](https://github.com/nanless/omni-language-model-tutorial/blob/main/README_EN.md) and [`docs/pdf-reading-check-en.md`](https://github.com/nanless/omni-language-model-tutorial/blob/main/docs/pdf-reading-check-en.md)).

</details>

### Week-1 Hands-On Starter Checklist

- [ ] **Day 1**: Lower your volume, listen to all 4 A/B counterexample pairs on the homepage, and manually trigger "Mandarin four-tone collapse" and "cafe false barge-in" in Lab 1 and Lab 4.
- [ ] **Day 2**: Set up `.venv` following the [Quickstart (`00a`)](00a_quickstart.md), run `first_omni_lab --save-wav`, and listen to your own synthesized four-vowel waveform.
- [ ] **Day 3**: Run `python3 scripts/omni_lab.py list --lang en` and all 4 parameter-sweep experiments in the Quickstart, then lock in **Track A / B / C / D** or the 14-day minimal spine in [Section 3](#sec-3).
- [ ] **Day 4**: Finish [Ch. 0 Gate 1A (§0.1)](00_math-foundations.md#sec-0-1) and run `chapter00_exercises --lang en` to check the numerical outputs.
- [ ] **Day 5**: Read [Ch. 1](01_problem-definition.md) and explain the 6,000× rate gap, the six paradigm boundaries, and the voice tax in your own words.
- [ ] **Day 6**: Track A readers advance to Ch. 9–10, `11.2`, `14.2–14.3`, and 15; Track B readers move through [Ch. 0 Gate 1B (§0.2)](00_math-foundations.md#sec-0-2) and [Ch. 2](02_acoustic-frontends-ssl.md) (skipping Ch. 17–20 and App. C on pass one); Track C readers jump straight into Ch. 3 or Ch. 1–2 blind spots based on their DSP or LLM background.
- [ ] **Day 7**: Bookmark the [Interactive Plain-Language Glossary](../site_en/glossary.html), the [Ecosystem Dashboard](../site_en/ecosystem.html), and the [Appendix B triage tree](22_appendix-guide.md), then launch Week 2.

---

> Chapter metadata: 2 numbered figures (Fig. 0, Fig. 143), plus 1 global knowledge relay vector diagram | Next: [Quickstart: 15-Minute Zero-GPU Setup](00a_quickstart.md) | [Chapter 0: Just-in-Time Signal, Information, and Attention Foundations](00_math-foundations.md) | [Appendix C: Gate 3 Advanced Math Toolbox](23_appendix-advanced-math.md)
