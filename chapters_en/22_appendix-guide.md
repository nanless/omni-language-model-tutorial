# Appendix B: Study Paths, Field Map, Fault Triage & Projects

🌐 [简体中文](../chapters/22_appendix-guide.md) ｜ **English**

Mastering omni-modal, speech, and audio language models alongside real-time voice agents rarely works by reading linearly from page one to the final page. Speech DSP and microphone-array engineers already know Fourier transforms and acoustic echo cancellation, yet often stall on grouped-query attention, RL policy ratios, and multi-stream delay patterns.

Conversely, text-only LLM engineers know scaled dot-product attention and memory rooflines well, yet routinely stumble over Bluetooth HFP narrowband cutoff, Log-Mel phase erasure, vocoder checkerboard aliasing, and full-duplex barge-in rollback.

This appendix is an **asset quick-jump, on-call troubleshooting, and capstone specification handbook** for learners, researchers, and production engineers. §22.1 links back to the book's canonical reading-route hub (`00_overview.md`) while indexing all 26 core documents, 8 handbooks, and oral gate checks; §22.2 maps conferences, benchmarks, seven-year milestones, and the five-tier licensing policy; §22.3 builds our **Six-Layer End-to-End Voice & Omni Fault Triage Tree** and harmonizes three-scenario V2V latency and ITU-R BT.1359 conventions; and §22.4 provides 12 cross-chapter diagnostic exercises (`E22-01`–`E22-12`) plus our Layer-1 capstone specification and Four-Red-Lines grading rubric linked directly to `HB-07`.

> **Zero-GPU Triage Engine & Verification Entry**: The six-layer fault attribution engine and all 12 cross-chapter diagnostics are implemented by the pure-NumPy kernel [`cascade_triage.py`](../codes/chapters/appendix_b/core/cascade_triage.py) and verified by [`verify_appendix_b.py`](../codes/chapters/appendix_b/verify_appendix_b.py) with separate layer and joint layer/code checks for 12 snapshots. When production latency spikes, self-interruption loops erupt, or quantization degrades audio quality, drill down layer by layer through §22.3.

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures | Experiments / Exercises |
|---|---|---|---|
| Reading Tracks, 26-Document/8-Handbook Asset Map & Gate Quiz ([§22.1](#sec-22-1)) | — | — | `verify_appendix_b.py` |
| 2020–2026 Speech, Audio & Omni Evolution Landscape ([§22.2](#sec-22-2)) | — | — | [`E22-01`](#e22-01)–[`E22-04`](#e22-04) |
| Six-Stage On-Call Fault Triage Tree (Symptom→Root Cause, [§22.3](#sec-22-3)) | Eq. (22-1)–Eq. (22-8) | Fig. 141, Fig. 84 | [`E22-05`](#e22-05)–[`E22-08`](#e22-08) |
| Cross-Chapter Diagnostic Capstones & Workshop Blueprint ([§22.4](#sec-22-4)) | Eq. (22-1)–Eq. (22-8) | Fig. 84 | [`E22-09`](#e22-09)–[`E22-12`](#e22-12) |

---

<a name="sec-22-1"></a>

## 22.1 Canonical Reading-Route Pointer, 26-Document & 8-Handbook Asset Index, and Oral Gate Self-Check

The book's **canonical home** for weekly reading routes—covering Tracks A–D, DSP/LLM dual-background fast tracks, and the acyclic `Gate 1A → 1B → 2a → 2b → Gate 3` prerequisite graph—lives in Section 3 of **[Overview & Navigation](00_overview.md)**. We intentionally avoid duplicating full route schedules here to prevent cross-file drift; instead, use the **1-Minute Track Picker Card** below to locate your starting chapter immediately:

| Learner Profile & Goal | Recommended Track (Full Schedule in `00_overview.md` §3) | Priority Starting Chapters | Typical Ramp-Up |
|---|---|---|---|
| **Product Architect / Big-Picture Sprint** | **Track A (Weekend Architecture Sprint)** | `00a` → Ch 0 (1A) → Ch 1 → Ch 11 §11.2, Ch 9–10, Ch 15 Red Lines | `6–8 hours` |
| **Beginner / Speech & Voice Engineer** | **Track B (Full Core Spine Track)** | Ch 0–16 core spine → `HB-07` | `~6 weeks` |
| **Speech DSP or Text-LLM Engineer** | **Track C (Dual-Background Fast Track)** | Skip familiar basics; target Ch 1–6 / 9–13 / 15 gaps | `2–4 weeks` |
| **Researcher / Full-Stack Technical Lead** | **Track D (Frontier Research Track)** | Full spine + Ch 17–20 + App C + `HB-06` | `10–14 weeks` |

<a name="sec-22-1-1"></a>

### 22.1.1 Quick-Jump Index: All 26 Main Documents, 8 Handbooks, and Repository Assets

> **Canonical Repository Truth Counts (2026-12 Freeze)**: **26** main documents (Overview, Quickstart, Chapters 0–20, and Appendices A–C), **8** Layer-2 source & capstone handbooks (`HB-00`–`HB-07`), **251** pinned upstream repositories across **9** categories (`SOURCES.lock.json`), **112** deterministic mechanism-verification WAVs, **169** static/conceptual figures (99 quant + 70 concept), **99** machine-verified JSON reports, **36** zero-GPU pure-NumPy core algorithm kernels, **338** runnable exercises, **6** zero-install browser labs, **7** apples-to-apples SOTA matrices (`HB-06` & `2026-12.json`), and **25** documented license traps (`L01–L25`).

To keep navigation scannable without wide multi-link table wrapping, all 26 core documents, prerequisite gates, and paired lab entries are grouped below into six curriculum modules:

- **Module 1 · Onboarding & Math Bedrock** (Zero-Barrier → Gate 1A): [Overview](00_overview.md), [Quickstart](00a_quickstart.md), [Ch 0](00_math-foundations.md) (Gates 1A–1B; indexes 2a–2b), [Ch 1](01_problem-definition.md); paired with `quickstart_demo.py` and `E00`–`E01`.
- **Module 2 · Front-Ends, Codecs & Omni Backbones** (Gate 1B → 2b): [Ch 2](02_acoustic-frontends-ssl.md) (Front-Ends/SSL), [Ch 3](03_neural-codecs-tokenizers.md) (Codecs), [Ch 6](06_multistream-omni-architectures.md) (Multi-Stream Backbones); paired with [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en), [Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en), and `E02`–`E04`.
- **Module 3 · Core Speech & Audio-Visual Tasks** (Gate 2b): [Ch 4](04_asr-translation-speaker.md) (ASR/S2ST), [Ch 5](05_tts-speech-generation.md) (TTS/Cloning), [Ch 7](07_audio-understanding-reasoning.md) (Understanding/Reasoning), [Ch 8](08_music-sfx-av-generation.md) (Music/SFX/AV); paired with [Lab 3](../assets/readme/lab/lab03_flow_matching_ode.html?lang=en) and `E05`–`E08`.
- **Module 4 · Data Engineering & Multimodal Post-Training** (Gate 2b + Gate 3): [Ch 11](11_data-engineering-and-multimodal-pretraining.md) (Data & Pretraining), [Ch 12](12_multimodal-sft-and-preference.md) (SFT & Audio RL; read `Ch09` first); paired with [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en) and `E09`–`E10`.
- **Module 5 · Full-Duplex, Agents, Serving & Evaluation** (Gate 2b + Gate 3; `Ch09` needs Gate 2b only): [Ch 9](09_full-duplex-dialogue.md) (Full-Duplex), [Ch 10](10_voice-agent-engineering.md) (Voice Agents & Unit Economics), [Ch 14](14_streaming-serving-edge.md) (Serving/Quantization), [Ch 15](15_evaluation-benchmarks-selection.md) (Four Red Lines/Selection); paired with [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en), [Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en), and `E11`–`E14`.
- **Module 6 · Five Frontier Extensions & Three Appendices** (Gate 3 on-demand): [Ch 18](18_spatial-array-enhancement-bridge.md) (Spatial Arrays), [Ch 17](17_continuous-and-diffusion-audio-lm.md) (Continuous/Diffusion LM), [Ch 16](16_safety-watermarking-privacy.md) (Safety/Watermarking), [Ch 19](19_embodied-av-avatars-gui-agents.md) (Embodied AV), [Ch 20](20_clinical-neuro-and-scientific-acoustics.md) (Clinical, Neural and Scientific Acoustics), [App A](21_appendix-symbols-math.md) / App B / [App C](23_appendix-advanced-math.md); paired with `E15`–`E19`, `verify_appendix_a.py`, `verify_appendix_b.py`, and `verify_gate3.py`.

The table below pairs all **8 Layer-2 source and capstone handbooks (`HB-00`–`HB-07`)** with study milestones to bridge pure-NumPy educational kernels straight into live GPU production stacks:

| Handbook & Direct Link | Recommended Trigger Point | Curated Repositories & Production Deliverables |
|---|---|---|
| **[HB-00](../codes/chapters/ch00/research_en/README.md)** (Index & Taxonomy) | Onboarding & architecture planning | Master map of 251 pinned repos across 9 categories, 5-tier license policy & setup |
| **[HB-01](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md)** (Front-Ends & Codecs) | After Chapters 2–3 | Mimi, S3, Qwen-TTS-12Hz, DualCodec, NeuCodec & vocoder axis bridges |
| **[HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md)** (Understanding & Generation) | After Chapters 4–8 | Qwen3-ASR/Omni, FunASR, CosyVoice 3, F5-TTS, SAM Audio & LTX-2 |
| **[HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md)** (Data, Training & RL) | After Chapters 11–13 | Emilia/YODAS curation, MinHash dedup, `ms-swift` ZeRO-2/3, MoE EP & GRPO/GSPO |
| **[HB-04](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md)** (Serving & Agents) | After Chapters 11–14 | `vLLM-Omni`, `SGLang-Omni`, `llama.cpp-omni`, Pipecat/LiveKit & `Gander` |
| **[HB-05](../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md)** (Asset & Exercise Map) | Full repo reproduction | Cross-index of 338 exercises, 112 deterministic WAVs, 169 figures & 36 pure-NumPy kernels |
| **[HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)** (SOTA & License Ledger) | After Chapter 15 & pre-launch | 2026-12 snapshot with 7 SOTA matrices, `L01–L25` traps & 251-repo license audit |
| **[HB-07](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)** (End-to-End Capstone) | Post-spine production sprint | **Workshop 1** (Sub-400 ms WebRTC Voice Agent + MCP) & **Workshop 2** (Bilingual Omni LoRA SFT + Serving) |

<a name="sec-22-1-2"></a>

### 22.1.2 Six Oral Gate-Promotion Self-Checks

Before moving to the next phase, close the book and answer these six **oral gate-promotion checks** aloud, then expand the reference answers below to verify every formula and physical argument:

1. **Gate 1A → 1B check**: Without notes, explain why $16\ \mathrm{kHz}$ sampling folds a $10\ \mathrm{kHz}$ tone to $6\ \mathrm{kHz}$ and why `float16` logits above `11.1` require max subtraction.
2. **Gate 1B → 2a check**: Derive mentally why 32 layers, 8 KV heads, head dim 128 in FP16 use `128 KiB` per token, and why text-only 3D TMRoPE reduces to 1D RoPE.
3. **Gate 2a → 2b check**: Explain why skipping pre-shift rounding in 4D `[4,4,4,4]` FSQ kills 68.36% of codes, and why Mimi splits its semantic codebook parallel to acoustic RVQ.
4. **Gate 2b → Core Tasks check**: Sketch why 3-frame CTC paths `a ∅ a` and `a a` collapse differently, and compute a 2-step OT-CFM Euler endpoint for $w_{\mathrm{cfg}}=1$ vs. $w_{\mathrm{cfg}}=2$.
5. **Part II → Part III check**: Explain why optimizing WER alone causes flat drawling, why continual pre-training needs ~`50%` text replay (Chapter 11), and why a full-duplex FSM requires both `WAIT` and `DUAL` states.
6. **Part III → Gate 3 & Capstone check**: Explain why single-stream H100 decoding uses under 0.5% of compute FLOPs, and why 6-bit quantization can raise translation chrF while severely hurting emotion accuracy.

<details>
<summary>✅ Six Oral Self-Check Reference Answers & Key Formulas (Click to Expand)</summary>

1. **Gate 1A → 1B**: At $16\ \mathrm{kHz}$, the Nyquist limit is $8\ \mathrm{kHz}$; a $10\ \mathrm{kHz}$ tone overshoots by $2\ \mathrm{kHz}$ and mirrors back to $|10 - 16| = 6\ \mathrm{kHz}$. Because `float16` tops out at $65{,}504$ ($\ln 65504 \approx 11.09$), raw $\exp(z)$ overflows to `inf/inf = NaN`; subtracting $\max z$ exploits shift invariance to prevent overflow (`E21-01`).
2. **Gate 1B → 2a**: Each layer stores both K and V tensors at $2\ \mathrm{B}$ per FP16 element, giving $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\ \mathrm{B} = 128\ \mathrm{KiB}$ per token (never drop the leading factor of `2`). For text-only tokens, 3D coordinates $(t, h, w)$ increment identically, collapsing the rotation angle into a single scalar equivalent to 1D RoPE.
3. **Gate 2a → 2b**: At $L = 4$, half-width is $1.5$, so $1.5\tanh(z) \in (-1.5, 1.5)$ rounds only to the 3 levels $\{-1, 0, +1\}$, leaving $1 - (3/4)^4 = 68.36\%$ dead codes in 4D (`E21-04`). Mimi decouples its semantic codebook in parallel with acoustic RVQ so heavy early acoustic reconstruction losses do not crowd out semantic capacity.
4. **Gate 2b → Core Tasks**: CTC strictly merges adjacent duplicates first and deletes blanks $\varnothing$ second, so `a ∅ a` preserves `"aa"` whereas `a a` collapses to `"a"` (`E21-11`). Along an OT-CFM straight path, $w_{\mathrm{cfg}} = 1$ follows conditional velocity $\mathbf{v}_c$ to $\mathbf{x}_1$, while $w_{\mathrm{cfg}} = 2$ extrapolates one extra difference vector via $\mathbf{v}_u + 2(\mathbf{v}_c - \mathbf{v}_u)$.
5. **Part II → Part III**: Optimizing WER alone induces Goodhart reward hacking—slowing syllables and flattening prosody to satisfy a frozen ASR judge (`E22-08`). Mixing ~`50%` text replay during continual pre-training prevents catastrophic text forgetting, while a five-state FSM uses `WAIT` to buffer thinking pauses and `DUAL` to pass short backchannels ("uh-huh/yeah") without false stops.
6. **Part III → Gate 3 & Capstone**: Single-stream decoding computes one token per step while streaming all weights from HBM, keeping arithmetic intensity below $1\ \mathrm{FLOP/B}$—under $0.4\%$ of H100's ~`295 FLOP/B` ridge point. Coarse quantization noise can mildly regularize lexical decoding (leaving chrF flat or slightly higher) while erasing high-frequency prosodic cues and tanking SER (Lexical Blindspot, Red Line 4).

</details>

---

<a name="sec-22-2"></a>

## 22.2 Speech, Audio, and Omni Field Landscape Map (2020–2026)

Speech and omni-modal AI sits at the intersection of signal processing, phonetics, computational linguistics, and machine learning. Each community follows different publication cycles, code conventions, and evaluation norms. This section maps key venues, benchmarks, seven-year milestones, licensing traps, and curated primary literature.

<a name="sec-22-2-1"></a>

### 22.2.1 Top Academic Conferences and Journals Navigation Map

| Venue / Journal | Community & Cadence | Core Book Topics Covered | What to Watch When Reading or Submitting |
|---|---|---|---|
| **ICASSP** (IEEE Int. Conf. on Acoustics, Speech & Signal Processing) | IEEE SPS flagship annual conference (spring; fall deadline) | Neural codecs (e.g., T-Mimi), streaming ASR/TTS, mic-array & AEC bridging, vocoder quantization, anti-spoofing/watermarks, clinical & bioacoustics | Strong emphasis on acoustic physics, low-latency causal bounds, and edge compute budgets; bellwether for front-end hardware deployment |
| **Interspeech** (ISCA Annual Conference) | World's largest dedicated speech conference (late summer; spring deadline) | Speech SSL, low-rate tokenizers, zero-shot cloning & prosody, emotion/paralinguistics, stuttering & clinical speech, full-duplex turn dynamics, diarization | Prioritizes phonetic precision, multilingual & tonal robustness, rigorous blind listening protocols, and real telephony/meeting acoustics |
| **ASRU / SLT** (IEEE Speech Recognition & Spoken Language Tech) | Alternating biennial IEEE workshops (winter) | Streaming transducers, LLM-ASR integration, simultaneous translation, web-scale speech pipelines (e.g., YODAS), speech understanding benchmarks | Deep focus on speech systems engineering, reproducible open-source toolkits, and authoritative challenge baselines |
| **NeurIPS / ICML / ICLR** (Core Machine Learning Conferences) | General AI & deep learning flagships (spring/summer/winter) | Omni foundation models, OT-CFM & few-step distillation, discrete diffusion, audio RL (GRPO/GSPO/DiffRO), AudioSAE interpretability, prompted separation | Drives paradigm shifts and mathematical breakthroughs; always audit acoustic claims against our Four Evaluation Red Lines |
| **ACL / EMNLP** (Computational Linguistics Flagships) | NLP & dialogue interaction hubs (summer/winter) | Spoken dialogue models (e.g., SyncLLM), VoiceBench & interactive arenas (e.g., *Mind the Gap!*), spoken reasoning, code-switching, agent tool calling | Excels at measuring linguistic reasoning, instruction following, Voice Tax gaps, open-ended dialogue, and long-context speech QA |
| **WASPAA / DCASE / ISMIR** (Audio Scenes, Events & Music) | Specialized broadband audio & MIR venues (fall/winter) | Spatial acoustics & FOA SELD, industrial anomaly detection (DCASE Task 2), SFX generation, full-song music generation & symbolic alignment (ISMIR) | Indispensable outside pure speech; anchors non-speech audio, 3D soundfield localization, and musical structure benchmarks |
| **IEEE/ACM TASLP / Speech Communication** | Premier archival audio & speech journals | Complete proofs, cross-generational system studies, long-term reproducibility, clinical confounding audits | Generous page limits and thorough derivations; ideal bedrock references when building deep mastery in a subfield |

<a name="sec-22-2-2"></a>

### 22.2.2 Authoritative Benchmarks and Evaluation Ecosystem (Apples-to-Apples Anchors)

The table below offers a concise domain map of the field's standard late-2026 evaluation suites (full **7 apples-to-apples SOTA matrices** and license bounds live in [Chapter 15](15_evaluation-benchmarks-selection.md) and [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)):

| Task Domain | Representative Suites & Tools | Primary Metrics & Polarity | Mandatory Pitfall Guard (Red Line) |
|---|---|---|---|
| **Neural Codecs** | `Codec-SUPERB`, `VERSA` | PESQ / STOI / UTMOS↑, dWER↓, SIM-o↑ | Pin codebooks & bitrate; never mix `SIM-r` (Red Line 2) |
| **ASR & Speaker** | `Open ASR`, LibriSpeech, `MeetEval` | WER / CER↓, DER↓, cpWER↓, RTFx↑ | Lock identical text normalizer version (`E21-15`) |
| **TTS & Cloning** | `Seed-TTS-Eval`, `TTSDS2` | WER↓, SIM-o↑, Elo↑, TTFA↓ | High-fidelity UTMOS inversion; no cross-panel MOS |
| **Understanding** | `MMAU-Pro`, `MMAR`, `VoiceGiraffe` | Accuracy↑, hour-scale QA↑, WA/UA↑ | Guard text shortcuts & Audio-CoT inversion (Ch 7) |
| **Music & AV** | `MusicCaps`, `VGGSound`, `fadtk` | $\mathrm{FAD}_\infty$↓, CLAP↑, DeSync↓, SI-SDRi↑ | $1/n$ extrapolation & PSD-safe eigendecomp (§23.3) |
| **Full-Duplex** | `Full-Duplex-Bench`, `VoiceBench`, `τ-Voice` | TOR / BC↑, Tool JSON Acc↑ | Static scores miss live timing; verify JSON schema |
| **Omni AV** | `OmniBench`, `WorldSense`, `OVO-Bench` | Cross-modal Acc↑, online memory↑ | Filter visual-only shortcut items |
| **Safety & Bio** | `ASVspoof 5`, `PartialSpoof`, `BEANS-Next` | EER↓, tIoU↑, ASR↓, Watermark BER↓ | Report tIoU for partial spoofs; test codec survival |

> **One-Line Metric Cheat Sheet**: `PESQ/STOI/UTMOS` measure speech quality and intelligibility while `dWER` requires an explicit reference transcript (ZipCodec compares Whisper-small transcripts for the original and reconstructed signals); `DER` measures diarization error. [`cpWER`](04_asr-translation-speaker.md#sec-4-4-3) concatenates words per speaker on each side and divides the minimum total edits over one-to-one assignments by the reference word count; `SIM-o` scores cosine similarity against raw prompt timbre while `DeSync/SI-SDRi` score AV alignment and separation gain; `TOR/BC` measure turn take-over and backchannel pass-through; `EER/tIoU/BER` track spoof equal error rate, tamper localization IoU, and watermark bit error rate.

<a name="sec-22-2-3"></a>

### 22.2.3 Seven-Year Technical Evolution Timeline (2020–2026)

Across seven years, speech and audio modeling moved through four major paradigm shifts—from isolated front-end task models to unified continuous and discrete native omni-modal agents.

| Wave | Period | Core Paradigm Breakthrough | Representative Milestones & Papers |
|---|---|---|---|
| **Wave 1: SSL Representations & Weak-Supervision Scale** | `2020–2022` | Masked prediction and contrastive pre-training break labeled-data walls; 680k-hour weak supervision unifies multilingual ASR/translation | wav2vec 2.0, HuBERT, WavLM, BEATs, Whisper, EnCodec (birth of RVQ neural audio codecs) |
| **Wave 2: Discrete Audio LMs & Non-AR Flow Matching** | `2023–2024` | Audio tokenization unlocks zero-shot autoregressive speech/music LMs; straight-line OT-CFM replaces curved diffusion; cross-modal adapters flourish | VALL-E, AudioLM, MusicGen (delay patterns), DAC, SALMONN, Qwen2-Audio, SpeechTokenizer, F5-TTS, Matcha-TTS, Emilia pipeline |
| **Wave 3: Native Full-Duplex & Thinker–Talker Decoupling** | `2024.05–2025` | End-to-end full-duplex crosses the 300 ms conversational barrier; Thinker–Talker and 3D TMRoPE become standard; low-rate semantic-acoustic codecs mature | GPT-4o, Moshi & Mimi (12.5 Hz Split-RVQ), SyncLLM, GLM-4-Voice, CosyVoice 2, Qwen2.5-Omni, Phi-4-Multimodal, Kimi-Audio, Audio Flamingo 3, SAM Audio, Qwen3-Omni (30B-A3B + Code2Wav + GSPO) |
| **Wave 4: Ultra-Low-Rate Tokens, Audio RL, Tokenizer-Free LMs & Dual-Brain Agents** | `2025.11–2026.12` | 6.25–12.5 Hz causal codecs and 100M-hour scale unlock audio ICL; audio RL targets reasoning accuracy and duplex timing; continuous latent & discrete diffusion LMs mature alongside dual-brain agents and heterogeneous quantization | Step-Audio-R1 (MGRD), MiMo-Audio, Qwen-TTS-12Hz, ZipCodec, PersonaPlex-7B, MiniCPM-o 4.5 (1 Hz TDM), Qwen3.5/3.8-Omni, Gemma 4, T-Mimi, vLLM-Omni / VoxServe, VibeVoice / Pocket TTS / DIFFA-2, Gander (dual-brain fencing), DuplexPO, AudioSAE, `gpt-live-1.1`, `gemini-4-live` |

<a name="sec-22-2-4"></a>

### 22.2.4 Five-Tier Open-Source License Policy and Commercial API Compliance Pointer

Checking only a GitHub root `LICENSE` badge risks severe commercial launch blockers. Instead of duplicating a second license matrix here, this monograph maintains one authoritative **five-tier open-source policy** (`permissive`, `weak_copyleft`, **`strong_copyleft` such as `GPL-3.0`**, `non_commercial`, and `custom_commercial_terms`) paired with four-layer code/weight/data/dependency auditing and commercial API sunset/watermarking compliance (EU AI Act Art. 50, China GB 45438-2025) across **251 pinned repositories in 9 categories** (`SOURCES.lock.json`) and **25 license traps (`L01–L25`)**. Consult **[Chapter 15 §15.5.2](15_evaluation-benchmarks-selection.md#sec-15-5-2)** and **[HB-06 §3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)** directly for every pre-launch clearance review.

<a name="sec-22-2-5"></a>

### 22.2.5 Curated Primary Reading List (Stratified Across Seven Pillars)

For Track D researchers and graduate students, reading every daily preprint indiscriminately yields diminishing returns. Master these 36 verified landmark papers across seven pillars alongside the matching book chapters and pure-NumPy kernels—beginners should start with the **`[Starter Top-5]`** (`HuBERT`, `FSQ`, `Mimi/Moshi`, `Qwen2.5-Omni`, `Gander`) before expanding across all seven pillars:

| Topic Pillar | Essential Primary Papers & Verified arXiv IDs | Chapters | Core Technical Focus |
|---|---|---|---|
| **Front-Ends & SSL** | wav2vec 2.0 (`2006.11477`), HuBERT (`2106.07447`), WavLM (`2110.13900`) | Ch 2 | Iterative pseudo-labels, masked acoustic modeling, and denoising speaker-disentangled SSL |
| **Codecs & Quantization** | FSQ (`2309.15505`), Mimi/Moshi (`2410.00037`), SimVQ (`2411.02038`), Qwen-TTS-12Hz (`2601.15621`), ZipCodec (`2609.11642`) | Ch 3 | Pre-shifted even FSQ, Split-RVQ semantic distillation, and 6.25–12.5 Hz causal compression bounds |
| **Omni Backbones** | Qwen2.5-Omni (`2503.20215`), Phi-4-Multimodal (`2503.01743`), Qwen3-Omni (`2509.17765`), MiMo-Audio (`2512.23808`), Qwen3.5-Omni (`2604.15804`) | Ch 6 | Thinker–Talker decoupling, 3D TMRoPE clocks, MoLoRA, Patch-ICL, and 3:1 hybrid attention |
| **ASR, TTS & Generation** | CosyVoice 3 (`2505.17589`), Hibiki-Zero (`2602.11072`), Audio Flamingo 3 (`2507.08128`), Step-Audio-R1 (`2511.15848`), Meta SAM Audio (`2512.18099`), AudioSAE (`2602.05027`), LTX-2 (`2601.03233`) | Ch 4–8 | Alignment-free S2ST, MGRD against inverted scaling, dual-prompt separation, audio SAEs, and joint AV diffusion |
| **Full-Duplex & Agents** | SyncLLM (`2409.15594`), SALMONN-omni (`2505.17060`), PersonaPlex-7B (`2602.06053`), Full-Duplex L0–L3 Survey (`2606.19453`), Gander (`2609.08977`) | Ch 9–10 | 440 Hz prefill KV pinning, five-state interaction ontology, and dual-brain generation fencing |
| **Data, Audio RL & Serving** | YODAS (`2406.00899`), DiffRO (`2507.05911`), GSPO (`2507.18071`), T-Mimi (`2601.20094`), VoxServe (`2602.00269`), DuplexPO (`2607.07148`), Quantization Paralinguistic Degradation Study (`2609.26823`) | Ch 11–13, 13 | Web-scale curation & dedup, Gumbel-Softmax token gradients, MoE GSPO stability, SM partitioning, and quantization bounds |
| **Evaluation & Frontiers** | SELM (`2312.09747`), *Mind the Gap!* (`2502.15919`), AudioSafetyBench (`2604.08867`), Redwing (`2609.33774`), BEANS-Next (`2610.10663`) | Ch 15–19 | Interactive arena bias, generative SE bridging, token-intrinsic watermarks, and multi-taxa bioacoustic evaluation |

When studying these papers, follow a three-step habit: align notation and tensor axes with Appendix A first, audit every table against Chapter 15's Four Red Lines second, and test a minimal toy case against our pure-NumPy kernels third. Within half an hour, you can strip away marketing framing and isolate the genuine rate, latency, information, or optimization contribution.

---

<a name="sec-22-3"></a>

## 22.3 Six-Layer End-to-End Voice & Omni Fault Triage Tree (Symptom → Root Cause → Probe → Fix)

When a live voice agent suddenly sounds muffled, interrupts itself every second, stalls past 1.5 s, returns stale tool data, or spikes 5× in API cost, tuning LLM temperature or rewriting prompts almost never fixes the underlying bug.

A voice stack is a strictly causal physical pipeline. Distortion injected at Layer 1—such as a bypassed browser AEC reference or a Bluetooth narrowband link—propagates downstream disguised as "VAD false barge-in," "ASR deletions," "emotion collapse," or "LLM hallucination."

![Figure 141: Six-layer end-to-end voice and omni-modal agent fault attribution topology tree](../figures_en/fig141_concept_six_layer_triage_map.png)

**How to Read Figure 141 in Three Steps (Z-Flow 6-Stage Branching Triage Chart)**:

1. **Start at the red left-hand entry box and top triage law**: When self-barge-in, AV drift, hallucinations, concurrency stalls, or jailbreak anomalies strike, probe strictly left-to-right along the physical signal chain. Every stage terminates in a diamond **`Probe OK?`** gate—follow the green `Pass` arrow onward, or drop along the red `Fail` arrow for an immediate targeted fix.
2. **Trace all six stages along the Z-shaped flow**: The top row audits `L1 · Acoustic & AEC` (stereo $\mathrm{ERLE}$, 4–7.5 kHz, `AudioWorklet`), `L2 · Front-End & Codecs` (HTK/Slaney, tone $f_0$, streaming `OLA` clicks), and `L3 · Backbone & TMRoPE` (EBU R37 `[-60,+40] ms`, `80 ms` grid, sliding KV). Crossing the middle bridge, the bottom row audits `L4 · Forgetting & RL Align` (audio weight $\alpha_{\mathrm{aud}}$, GRPO zero-variance collapse), `L5 · Duplex & Rollback` (played-ms delta, generation fence $r = g_j$), and `L6 · Serving & Quant` (hop $\mathrm{RTF}_{\mathrm{hop}}$, RAVDESS SER probe, prefix cache); passing all six gates clears live telemetry.
3. **Strict 1-to-1 layer parity**: **Figure 141**, **Figure 84(a)**, [`cascade_triage.py`](../codes/chapters/appendix_b/core/cascade_triage.py), and the §22.3.2 tables share the exact same `L1–L6` layer names and causal ordering.

<a name="sec-22-3-1"></a>

### 22.3.1 Core Quantitative Triage Equations

When automating on-call alerts (mirroring [`cascade_triage.py`](../codes/chapters/appendix_b/core/cascade_triage.py)), the eight equations below define the exact mathematical thresholds isolating all six fault layers:

1. **Layer 1 echo self-trigger criterion and high-frequency fricative retention ratio**: Given loudspeaker power $P_{\mathrm{ref}}$, Echo Return Loss Enhancement $\mathrm{ERLE}_{\mathrm{dB}}$, and uplink VAD threshold $\theta_{\mathrm{vad}}$, self-interruption loops ignite whenever residual echo crosses $\theta_{\mathrm{vad}}$. Across the fricative band $[f_1, f_2] = [4.0, 7.5]\ \mathrm{kHz}$, channel cutoff $f_c$ yields retained energy ratio $\eta_{\mathrm{fric}}(f_c)$:

    $$P_{\mathrm{echo}} = P_{\mathrm{ref}}\,10^{-\mathrm{ERLE}_{\mathrm{dB}}/10} \ge \theta_{\mathrm{vad}}, \qquad \eta_{\mathrm{fric}}(f_c) = \frac{\sum_{f_k \in [f_1, f_2],\, f_k \le f_c} |X[k]|^2}{\sum_{f_k \in [f_1, f_2]} |X[k]|^2} \tag{22-1}$$

2. **Layer 2 tonal pitch RMSE in cents and chunk-boundary click level**: Human pitch perception follows a logarithmic cent scale ($1200\ \mathrm{cents} = 1\ \mathrm{octave}$), while streaming boundary clicks are quantified by the adjacent-sample first difference. Note that Eq. `(22-1)` measures a **power** ratio via $10\log_{10}$, whereas Eq. `(22-2)` measures an **amplitude** jump via $20\log_{10}$ (since power scales with amplitude squared):

    $$\mathrm{RMSE}_{\mathrm{cents}} = \sqrt{\frac{1}{N}\sum_{t=1}^{N}\left(1200\log_2\frac{\hat{f}_0[t]}{f_0[t]}\right)^2}, \qquad \mathrm{Click}_{\mathrm{dB}} = 20\log_{10}\!\big\lvert y[M] - y[M-1]\big\rvert \tag{22-2}$$

3. **Layer 3 3D TMRoPE integer-truncation clock drift and cross-book AV sync convention**: Flooring 2 fps video ($500\ \mathrm{ms}$/frame) onto a $40\ \mathrm{ms}$ clock grid (exact spacing $12.5$ ticks/frame) as $12$ ticks/frame ($480\ \mathrm{ms}$) accumulates linear AV skew that rapidly breaches the tight ITU-R BT.1359 / EBU R37 lip-sync window:

    $$\Delta t_{\mathrm{skew}}(k) = \big\lvert k\cdot 500 - k\cdot \lfloor 500 / 40 \rfloor \cdot 40 \big\rvert = 20\,k\ \mathrm{ms} \tag{22-3}$$

    > **Unified ITU-R BT.1359 vs. EBU R37 Sign Convention**: [Chapter 8 §8.3](08_music-sfx-av-generation.md#sec-8-3) Eq. `(8-12)`, [Chapter 11 §11.4.2](11_data-engineering-and-multimodal-pretraining.md#sec-11-4-2), [Chapter 19 §19.2.1](19_embodied-av-avatars-gui-agents.md#sec-19-2-1) Eq. `(19-4)`, and this appendix all adopt the identical **ITU-R BT.1359-1 / EBU R37 audio-lead convention** $\Delta_{\mathrm{AV}} = \Delta_{\mathrm{sync}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$ (negative = audio lags video, positive = audio leads video), yielding detectability $[-125, +45]\ \mathrm{ms}$ and EBU R37 tight avatar window $[-60, +40]\ \mathrm{ms}$. Only the cross-correlation script lag variable $\tau_{\mathrm{lag}} = t_{\mathrm{aud}} - t_{\mathrm{vid}} = -\Delta_{\mathrm{AV}} \in [-45, +125]\ \mathrm{ms}$ (as in Chapter 11 Eq. `(11-6)`) takes the opposite sign; both describe the exact same asymmetric psychoacoustic window.

4. **Layer 4 GRPO zero-variance collapse probability and Audio-CoT attention dilution**: For independent rollouts with binary pass rate $p$ and group size $G$, the first expression gives the probability of zero reward variance. For $N_{\mathrm{aud}}$ audio tokens competing against a text chain of length $L_{\mathrm{cot}}$, the equal-weight audio share provides a baseline. Learned attention can assign a smaller share:

    $$P_{\mathrm{collapse}}(p, G) = p^G + (1 - p)^G, \qquad \alpha_{\mathrm{aud}}(L_{\mathrm{cot}}) = \frac{N_{\mathrm{aud}}}{N_{\mathrm{aud}} + L_{\mathrm{cot}}} \tag{22-4}$$

5. **Layer 5 faster-than-real-time phantom token ratio and generation-fencing admission**: When streaming TTS generates ahead at $\mathrm{RTF}_{\mathrm{tts}} < 1$ and the user interrupts at wall-clock time $t_{\mathrm{barge}}$, unplayed phantom history reaches $1 - \mathrm{RTF}_{\mathrm{tts}}$. An async tool callback $(j, r, b_{\mathrm{fork}})$ is admitted only if the task is not cancelled and it is either a read-only fork or matches active ledger generation $g_j$ (matching Chapter 10 Eq. `(10-2)`):

    $$\begin{aligned}
    \rho_{\mathrm{phantom}} &= \frac{t_{\mathrm{barge}} / \mathrm{RTF}_{\mathrm{tts}} - t_{\mathrm{barge}}}{t_{\mathrm{barge}} / \mathrm{RTF}_{\mathrm{tts}}} = 1 - \mathrm{RTF}_{\mathrm{tts}}, \\
    \mathrm{Accept}(e) &\iff \bigl(\sigma_j \neq \mathrm{cancelled}\bigr) \land \Bigl(\bigl(b_{\mathrm{fork}} = 1\bigr) \lor \bigl(r = g_j\bigr)\Bigr)
    \end{aligned} \tag{22-5}$$

6. **Layer 5 serial V2V variance decomposition.** Sum stage latencies $L_{\mathrm{V2V}}=\sum_{m=1}^{M} L_m$ within each trial before taking quantiles. Here the total median exceeds the sum of stage medians. Independent right-skewed variables need not give strict inequality. Suppose each of two independent stages takes $1$ with probability $90\%$ and $10$ otherwise. The total equals $2$ with probability $81\%$, so both calculations give $2$. Population variances add for independent stages with finite variance.

    $$\operatorname{Var}(L_{\mathrm{V2V}}) = \sum_{m=1}^{M}\operatorname{Var}(L_m), \qquad s_m^{\mathrm{var}} = \frac{\operatorname{Var}(L_m)}{\operatorname{Var}(L_{\mathrm{V2V}})} \tag{22-6}$$

7. **Layer 6 $O(K^2)$ quadratic billing law under multi-turn prefix-cache misses**: Over $K$ turns adding $\Delta N$ audio input tokens per turn at fresh price $p_{\mathrm{in}}$ vs. cached price $p_{\mathrm{cache}} \ll p_{\mathrm{in}}$, breaking prefix caching bills 1 share on turn 1, 2 shares on turn 2, and $K$ shares on turn $K$, exploding cumulative input as $1 + 2 + \dots + K = \frac{1}{2}K(K+1)$ (at $K = 20$ turns, `210` shares—`10.5×` the `20` fresh shares):

    $$\begin{aligned}
    C_{\mathrm{miss}} &= \frac{K(K+1)}{2}\,\Delta N\, p_{\mathrm{in}} + K\, N_{\mathrm{out}}\, p_{\mathrm{out}}, \\
    C_{\mathrm{hit}} &= K\,\Delta N\, p_{\mathrm{in}} + \frac{K(K-1)}{2}\,\Delta N\, p_{\mathrm{cache}} + K\, N_{\mathrm{out}}\, p_{\mathrm{out}}
    \end{aligned} \tag{22-7}$$

8. **Layer 6 monthly breakeven call volume between commercial APIs and self-hosted GPUs**: With API rate $c_{\mathrm{api}}$, self-hosted marginal compute $c_{\mathrm{self}}$, and monthly fixed cluster + MLOps cost $F_{\mathrm{mo}}$, self-hosting wins strictly above:

$$M^* = \frac{F_{\mathrm{mo}}}{c_{\mathrm{api}} - c_{\mathrm{self}}}\quad (\mathrm{min/month}) \tag{22-8}$$

![Figure 84: Six-layer voice agent fault attribution latency budgets and variance decomposition comparison](../figures_en/fig84_appb_fault_triage_latency_budget.png)

**How to Read Figure 84 in Three Steps**:

1. **Use the 3-axis diagnostic heatmap in Panel `(a)` to isolate root causes**: Read all three axes explicitly—horizontal **`Observed symptom`**, vertical **`Triage Level L1–L6`**, and right colorbar **`Attribution conf.`**. Pick the live symptom column and scan top-down for high-confidence cells (diagonal anchors hit `0.95 / 0.95 / 0.95 / 0.95 / 0.92 / 0.98`), while noting cross-layer spillovers such as `Self-Barge-In Echo` (`0.95` at `L1` vs. `0.75` at `L5`), which warn engineers to fix upstream `L1` echo before tuning `L5` FSM thresholds.
2. **Inspect the rust-red cascaded bars in Panel `(b)` (`E22-10`)**: Across the five-stage cascade ($p_{95} = 1{,}297.0\ \mathrm{ms}$), the red callout shows **`82.5%`** of total variance concentrates in **`LLM / LM First Token` (`46.9%`)** and **`Silence VAD Wait` (`35.6%`)**, whereas **`Network RTT`** accounts for just **`1.9%`** (exact `1.85%`, rounded consistently to `1.9%`). Cutting cascaded tail latency demands tackling LLM chunking and VAD waiting rather than chasing millisecond network tweaks.
3. **Debunk the `72.8%` hatched teal bar in Panel `(b)`**: Removing explicit silence-VAD wait in native full-duplex (`No VAD`) drops $p_{95}$ to `363.3 ms` and shrinks total variance by over an order of magnitude. Unchanged absolute network jitter therefore becomes `72.8%` of the much smaller residual variance—never meaning full-duplex has worse networking.

To keep Voice-to-Voice (V2V) latency figures strictly consistent across chapters, the table below maps all **three canonical V2V benchmark scenarios** used in this book (harmonized with [Overview](00_overview.md) and [Chapter 10](10_voice-agent-engineering.md)):

| Canonical V2V Scenario | Home Chapters & Experiments | Reference Latency Figures | Modeling Assumptions & Engineering Scope |
|---|---|---|---|
| **Scenario 1: 5-Stage Didactic Sum** | [Quickstart](00a_quickstart.md), [Ch 1](01_problem-definition.md) | Cascaded **`1,150 ms`** vs. Full-Duplex **`320 ms`** | Static 5-stage sum with zero streaming overlap; builds intuition for architectural gaps |
| **Scenario 2. Eight serial stages** | [Ch 10](10_voice-agent-engineering.md) `E10-01/02` | Sum of stage medians `785.0 ms` | No overlap subtracted. Across 6,000 simulated trials the end-to-end median is `802.8 ms`, with `p95 = 927.6 ms` |
| **Scenario 3: Heavy-tail triage** | Appendix B `E22-10`, `cascade_triage.py` | Cascade `p50/p95 = 1025.7/1297.0 ms`, full duplex `p50/p95 = 322.8/363.3 ms` | Log-normal jitter. Cascade stage medians sum to `1001.8 ms` |

<a name="sec-22-3-2"></a>

### 22.3.2 Master Six-Layer Voice and Omni Triage Table (24 High-Frequency Production Faults)

The matrix below spans all six layers from client microphone to cloud billing, mapping four high-frequency symptoms per layer to root causes, lowest-cost diagnostic probes, and verified fixes.

#### Layer 1: Acoustic Environment, Client Capture, AEC & Transport Bandwidth

| Observable Production Symptom | True Root Cause | Lowest-Cost Probe | Engineering Fix |
|---|---|---|---|
| Browser voice agent cuts itself off within 200 ms of starting every reply | Chromium Bug 687574: routing WebAudio directly to `audioContext.destination` bypasses browser AEC reference | Capture stereo audio and measure $\mathrm{ERLE}_{\mathrm{dB}}$ (healthy $>20\ \mathrm{dB}$; bypassed $<5\ \mathrm{dB}$) | Route playback through `MediaStreamAudioDestinationNode` attached to a DOM `<audio>` element to restore AEC reference |
| Putting on Bluetooth headphones tanks ASR accuracy; `/s/`, `/f/`, `/sh/` vanish and SER fails | Activating bidirectional mic triggers Bluetooth HFP/SCO, clamping rate to 8 kHz CVSD or 16 kHz mSBC plus 150 ms lag | Inspect client `AudioTrackSettings` sample rate and check spectrogram energy above 3.4 kHz | Prompt mobile users to use device mic + A2DP playback, switch to wideband links, or fine-tune on narrowband telephony data |
| PSTN phone callers suffer much worse digits, names, and emotion accuracy than WebRTC users | G.711 $\mu$-law/A-law strictly bandlimits audio to $300\text{–}3400\ \mathrm{Hz}$, erasing fricatives and upper harmonics | Compute 4–7.5 kHz ratio $\eta_{\mathrm{fric}}$ (strictly `0.0` on PSTN) vs. 8 kHz resampled offline eval | Augment ASR/encoder training with 8 kHz bandpass and $\mu$-law distortion; enable hotword biasing and confirmation turns |
| Crackling dropouts and timing jitter appear on iOS Safari or busy mobile main threads | Legacy main-thread `ScriptProcessorNode` blocking or missing hardware `voiceChat` echo session mode | Log capture callback jitter ($>30\ \mathrm{ms}$) and audio buffer underrun counters | Migrate fully to off-thread `AudioWorklet` + lock-free ring buffer; configure iOS `AVAudioSession` in `voiceChat` mode |

#### Layer 2: Acoustic Front-End, Neural Codecs & Streaming Vocoders

| Observable Production Symptom | True Root Cause | Lowest-Cost Probe | Engineering Fix |
|---|---|---|---|
| Swapping in an external pretrained audio encoder collapses both clean ASR and event classification | Mixing HTK vs. Slaney Mel scales, or using an overly tiny log floor $\varepsilon$ that skews CMVN | Run `E21-02`/`E21-03` frame-level MAE checks and verify low-frequency $F_1$ peak bin index | Lock Mel scale, area normalization flag, and `max(E, 1e-5)` floor strictly to upstream checkpoint configs |
| Synthesized or reconstructed Mandarin/Cantonese sounds clear yet monotonic, confusing lexical tones | Ultra-low-rate single-codebook semantic bottleneck flattens pitch $f_0$ contours | Run four-tone Mandarin probe and measure $\mathrm{RMSE}_{\mathrm{cents}}$ ($>200\ \mathrm{cents}$ signals collapse) | Add acoustic RVQ depth, adopt Split-RVQ (e.g., Mimi), or inject explicit tone/$f_0$ conditioning tokens (Ch 3 §3.3.4) |
| Streaming playback emits rhythmic "clicks" every 80 ms | Stateless chunk-by-chunk vocoder synthesis stitched raw with phase discontinuities at edges | Measure boundary first-difference $\mathrm{Click}_{\mathrm{dB}}$ (raw stitching can exceed $0\ \mathrm{dB}$) | Maintain causal convolution ring-buffer states across chunks and apply $10\text{–}20\ \mathrm{ms}$ complementary Hann OLA cross-fades |
| Neural codec quality stalls mid-training with metallic high-frequency ringing | VQ codebook collapse ($>60\%$ dead codes), unshifted even FSQ, or transposed-conv kernel/stride mismatch | Track active codebook utilization (`E21-04`) and periodic high-frequency spectral spikes | Enable EMA dead-code resets, Rotation Trick, or pre-shifted FSQ; set upsampling kernel widths to integer multiples of stride |

#### Layer 3: Omni LM Backbone, Multi-Stream Scheduling, KV Cache & TMRoPE

| Observable Production Symptom | True Root Cause | Lowest-Cost Probe | Engineering Fix |
|---|---|---|---|
| After 3 seconds of live AV dialogue, lip sync and visual commentary drift away from current frames | 3D TMRoPE floor truncation drift (e.g., 2 fps floored to 12 ticks instead of rounding 12.5 ticks) | Measure AV clock skew $\Delta t_{\mathrm{skew}}$ over 5+ s against the `[-60, +40] ms` EBU R37 window | Map coordinates via exact rounding `round(t_ms / 40)` on a shared wall clock and assert timestamp monotonicity |
| Calls running 10–15 minutes suddenly slow down, lose coherence, or hit GPU OOM | 50 Hz dual-stream KV cache explosion ($>5\ \mathrm{GiB}$ at 15 min) or sliding-window eviction missing RoPE suffix shift | Audit multi-stream KV-cache bytes and relative-lag dot-product invariance across eviction (`E22-06`) | Adopt 12.5 Hz low-rate codecs + FP8 KV; apply RoPE suffix position shift (`seq_add`) immediately after eviction |
| Connecting Mimi codec to a custom multi-stream LM outputs pure unintelligible noise | Silent `(B, Q, T)` vs. `(B, T, Q)` scrambling via `reshape`, or misaligned delay-pattern offsets | Run deterministic single-frame sinusoidal codebook loopback (`E21-05`) and verify SNR | Enforce `np.swapaxes(codes, 1, 2)` everywhere and assert codebook vs. time axes at module boundaries |
| Edge or custom serving engine loads 32k long-context audio weights yet fails long-range recall | Inference engine defaults to legacy $\theta_{\mathrm{base}}=10^4$ instead of trained $10^6$, or uses `tile` in GQA | Run `E21-13` long-lag RoPE check and `E21-14` GQA head-grouping unit test | Parse `rope_theta` directly from model config and replace `tile` with `repeat` for KV head expansion |

#### Layer 4: Pre-Training Forgetting, Audio Alignment, RL & Hallucination Pathologies

| Observable Production Symptom | True Root Cause | Lowest-Cost Probe | Engineering Fix |
|---|---|---|---|
| Speech-adapted LLM transcribes cleanly yet drops tens of points on spoken math vs. identical text prompts | Catastrophic forgetting from missing text replay plus Voice Tax representation mismatch | Compare accuracy on matched text vs. spoken prompts and monitor text perplexity drift | Mix ~50% text replay during continual pre-training, freeze text weights via MoLoRA, or decouple Thinker–Talker |
| Enabling longer chain-of-thought on audio QA lowers MMAU/MMAR accuracy as reasoning lengthens | Audio-CoT inverted scaling: text-proxy reasoning dilutes deep-layer attention away from audio tokens | Measure audio-token attention share $\alpha_{\mathrm{aud}}$ vs. CoT length and run causal activation patching (Ch 7) | Cap redundant thinking tokens and apply Modality-Grounded Reasoning Distillation (MGRD) filtering for acoustic grounding |
| Online audio GRPO stalls for thousands of steps, or sparse MoE policies explode | Extreme prompt pass rates trigger binary zero-variance collapse ($66.3\%$ at $p=0.95$), or MoE routing spikes token ratios | Log per-batch zero-variance group fraction, max token ratio spike, and clipping rate | Filter prompt difficulty ($0.15 < p < 0.85$) and use continuous rewards; switch sparse MoE to sequence-level GSPO ($\varepsilon \approx 3\times 10^{-4}$) |
| Post-RL TTS achieves stellar offline ASR WER while listeners complain of robotic, monotonous drawling | Single-metric WER reward hacking (Goodhart's Law): policy stretches syllables and flattens prosody to please frozen ASR | Plot WER alongside blind MOS / SER accuracy across RL steps to spot scissor divergence (`E22-08`) | Combine prosody, speaker, and emotion rewards and tighten KL regularization against $\pi_{\mathrm{ref}}$ |

#### Layer 5: Full-Duplex FSM, Barge-In Rollback, Async Tools & Real-Time Transport

| Observable Production Symptom | True Root Cause | Lowest-Cost Probe | Engineering Fix |
|---|---|---|---|
| Agent interrupts 300 ms thinking pauses, or halts completely whenever user says "uh-huh" | Energy-only binary VAD FSM lacking `WAIT` hesitation buffering and `DUAL` backchannel observation | Measure `Pause TOR`, `BC False Interruption Rate`, and pause-duration histograms | Upgrade to 5-state duplex FSM with semantic EOT (e.g., Smart-Turn) and $K_{\mathrm{int}}\ge 2$ consecutive high-intent frames |
| After user interrupts, agent insists "I already read clause three," contradicting what user heard | Faster-than-real-time TTS (`RTF=0.15`) leaves `85%` unplayed phantom text inside server dialogue history | Compare server transcript length with client playback-stop timestamp to compute $\rho_{\mathrm{phantom}}$ | Truncate assistant history strictly at client played-ms on barge-in (`conversation.item.truncate`) and flush playback queue |
| User says "switch to Wednesday nonstop," yet 3 seconds later agent reads the obsolete Tuesday result | Unfenced slow async tool callbacks inject stale responses into the active foreground conversation | Audit concurrent tool callback request sequence IDs against latest user intent revision timestamps | Enforce `TaskLedger` execution-generation fencing: atomically bump $g_j\leftarrow g_j+1$ on goal change and drop callbacks with $r \ne g_j$ |
| Individual stage averages look fast, yet users feel 1.3+ s awkward freezes every few turns | Right-skewed tails compound across 5 serial stages at $p95/p99$, plus missing PLC triggers ASR retries | Run dual-channel edge OTel tracing and apply Eq. `(22-6)` stage variance decomposition | Target top-two variance contributors (usually LLM chunking & VAD silence) via semantic EOT, speculative pre-gen, or native S2S |

#### Layer 6: Streaming Serving, Heterogeneous Quantization, Edge & Unit Economics

| Observable Production Symptom | True Root Cause | Lowest-Cost Probe | Engineering Fix |
|---|---|---|---|
| Offline benchmark claims `RTF = 0.31`, yet live continuous streams build unstoppable lag until timeout | Offline RTF divided by overlapping window rather than hop (`E21-08`), or decode hits HBM bandwidth wall | Recompute hop-normalized $\mathrm{RTF}_{\mathrm{hop}}$ and inspect GPU HBM utilization plus CUDA Graph status | Deploy disaggregated Thinker–Talker serving, SM partitioning, CUDA Graphs, FP8 weights, and 12.5 Hz low-rate codecs |
| Uniform 6-bit/4-bit quantization leaves translation chrF flat (CI includes zero) yet drops speech emotion accuracy and adds buzz | Violates heterogeneous quantization law: LLM enters Lexical Blindspot (`2609.26823v2` 6-bit `-3.71 pp`) while final vocoder layers hit INT4 harmonic cliff | Run mandatory SER and 4–7 kHz fricative probes (Red Line 4) and inspect per-layer Hessian traces | Apply heterogeneous precision: FP8/INT8 for LLM (probe SER before W4), FP16/W4A8 for audio encoder, and strict FP16/FP32 on final vocoder layers & head |
| Commercial Realtime API bills for long calls run 5–6× higher than single-turn estimates | Injecting live timestamps or mutating tool schemas every turn breaks prefix caching, causing $O(K^2)$ billing | Audit `cached_tokens` hit rates and per-turn billed input growth curves in API responses | Freeze static system prefixes, push dynamic state to the tail, compact history, or evaluate self-hosting breakeven |
| Buying multi-H100 clusters based on API list prices ends up costing more after six months | Ignoring fixed GPU depreciation and dedicated MLOps staffing when monthly traffic sits below breakeven $M^*$ | Plug fully loaded fixed costs into Eq. `(22-8)` to compute true $M^*$ (typically 280k–1.07M min/mo) | Use cascaded or cache-friendly APIs at low/mid volume; migrate to FP8 disaggregated `vLLM-Omni / VoxServe` past $M^*$ |

<a name="sec-22-3-3"></a>

### 22.3.3 Four-Step On-Call Triage Protocol and Upstream-Physics-First Rule

During live incidents, five or six correlated alerts often fire at once. When client AEC fails, dashboards simultaneously flash low ERLE, 4× higher interruption rates, ASR transcribing the agent's own speech, and nonstop context rollbacks. Without causal ordering, teams can burn days tuning Layer 5 thresholds with zero effect.

Follow this **four-step isolation protocol**, which mirrors the fault-attribution rule engine inside [`cascade_triage.py`](../codes/chapters/appendix_b/core/cascade_triage.py):

1. **Step 1: Dual-Channel Stereo & Spectral Forensics (Isolate Layer 1)**. Capture 30 s of raw stereo audio at the edge media gateway (`Left=User uplink`, `Right=Agent downlink`) and compute cross-correlated $\mathrm{ERLE}_{\mathrm{dB}}$ plus effective spectral cutoff. Whenever $\mathrm{ERLE}_{\mathrm{dB}} < 10\ \mathrm{dB}$ or effective bandwidth $\le 4\ \mathrm{kHz}$, freeze downstream tuning and fix client routing or narrowband degradation first.
2. **Step 2: Minimal Loopback Probes for Codecs & Tensor Boundaries (Isolate Layers 2–3)**. Bypass the LLM and business tools; inject standard sine sweeps, four-tone Mandarin probes, and chunk-boundary test clips directly into front-ends, codecs, and vocoders. Audit Log-Mel MAE, tonal $\mathrm{RMSE}_{\mathrm{cents}}$, boundary $\mathrm{Click}_{\mathrm{dB}}$, axis-swap loopback SNR, and sliding-window RoPE shift invariance.
3. **Step 3: End-to-End OTel Span & TaskLedger Audit (Isolate Layers 4–5)**. Pull the OpenTelemetry waterfall for a failing session, decompose variance across `VAD → ASR → LLM → TTS → Net`, compare client playback stop timestamps against server truncation offsets ($\rho_{\mathrm{phantom}}$), and verify whether async callback generations $r$ match active `TaskLedger` $g_j$.
4. **Step 4: Roofline, Paralinguistic Probes & Billing Audit (Isolate Layer 6)**. Recompute measured $\mathrm{RTF}_{\mathrm{hop}}$ using new hop duration and verify HBM concurrency ceiling $C_{\max}$. Gate every quantized checkpoint with SER and 4–7 kHz fricative probes, and audit monthly `cached_tokens` hit rates to stop quadratic billing drift early.

Inside [`cascade_triage.py`](../codes/chapters/appendix_b/core/cascade_triage.py), these four steps use a two-level arbitration rule: **hard preemption** makes any `L1` physical break override `L2–L6`; when `L1` is healthy and multiple `L2–L6` rules fire together, the engine ranks candidates by normalized severity score rather than strict layer index. The table below reconciles live incident alarm thresholds with the stricter pre-launch rubric in [§22.4.3](#sec-22-4-3):

| Layer | `cascade_triage.py` Incident Alarm Threshold | §22.4.3 Launch Pass Gate | Precedence & Probe Scope |
|---|---|---|---|
| **L1** | $\mathrm{ERLE} < 10\ \mathrm{dB}$ or effective BW $\le 4.0\ \mathrm{kHz}$ | $\mathrm{ERLE} \ge 20\ \mathrm{dB}$, fullband fricatives | Hard-preempts all `L2–L6` alarms |
| **L2** | $\mathrm{Click}_{\mathrm{dB}} > -30\ \mathrm{dB}$ or $f_0$ RMSE $> 80\ \mathrm{cents}$ | Zero boundary clicks, $f_0 < 50\ \mathrm{cents}$ | Ranked by severity in `L2–L6`; $>200$ marks severe collapse |
| **L3** | AV skew outside $[-60, +40]\ \mathrm{ms}$; KV $>0.85$ or RoPE bug | Inside EBU R37 window, near-zero lag error | Ranked by severity in `L2–L6` |
| **L4** | GRPO zero-var $>0.35$; $\Delta\mathrm{WER} < -3\ \mathrm{pp}$ & MOS drop $>0.35$ | Text drop $\le 1.5\ \mathrm{pp}$, blind CMOS pass | Audio-CoT $\alpha_{\mathrm{aud}} < 0.05$ is an offline `L4` audit probe |
| **L5** | Phantom $>0.15$ or stale tool $>0$; BC stop $>25\%$; $p95 > 800\ \mathrm{ms}$ | Zero leaks; BC stop $<5\%$; $p95 \le 400\ \mathrm{ms}$ | Ranked by severity in `L2–L6` |
| **L6** | $\mathrm{RTF}_{\mathrm{hop}} \ge 1.0$; SER drop $>3\ \mathrm{pp}$ & $\lvert\Delta\mathrm{WER}\rvert<1.5$; cache $<40\%$ & $>\$0.12/\mathrm{min}$ | $\mathrm{RTF}_{\mathrm{hop}} < 0.70$; SER drop $\le 1.5\ \mathrm{pp}$; cache $\ge 80\%$ | Ranked by severity in `L2–L6` |

The 12 snapshots cover two faults per layer. Both layer-only `accuracy` and `joint_accuracy` for layer and fault code are `12/12` here. Swapping just the two Layer 1 codes leaves the layer score unchanged and reduces joint hits to `10/12`. Nominal telemetry is a separate healthy control.

> **On-Call Case Study: A Four-Alert Storm Triggered by Browser AEC Bypass**
>
> 1. **Symptom storm**: Immediately after web launch, four alerts fire together—interruption rate spikes to `60%`, ASR repeatedly transcribes the agent's own replies, context truncations cascade nonstop, and end-to-end latency blows past `1.5 s`.
> 2. **Probe `L1` first per Figure 141**: Resisting the urge to tweak `L5` barge-in thresholds, the on-call engineer captures 30 s of stereo edge audio and measures single-talk $\mathrm{ERLE} = 3\ \mathrm{dB} < 10\ \mathrm{dB}$—tripping the `L1` `Probe OK?` gate red immediately.
> 3. **Targeted fix & verification**: Front-end inspection shows `WebAudio` outputting directly to `audioContext.destination`, bypassing Chromium AEC3's reference tap; rerouting through `MediaStreamAudioDestinationNode` into a DOM `<audio>` element restores ERLE to `24 dB` and clears all four downstream alerts at once.

---

<a name="sec-22-4"></a>

## 22.4 Twelve Cross-Chapter Diagnostic Exercises and Capstone Blueprints (E22-01–E22-12)

This section presents 12 cross-chapter engineering diagnostics spanning Chapters 0–19 (two per triage layer). Each distills a real production incident into an analytical back-of-the-envelope calculation verified deterministically by [`verify_appendix_b.py`](../codes/chapters/appendix_b/verify_appendix_b.py), followed by two end-to-end capstone specifications linking Layer-1 zero-GPU kernels to Layer-2 GPU stacks.

Because Appendix B serves as an **on-call triage reference**, these 12 incident-diagnostic cards (stable anchors `E22-01`–`E22-12` with collapsible hints and answers) are cross-indexed by fault layer (`L1`–`L6`) and analytical depth for **targeted lookup** during live debugging rather than sequential drilling (for theorem-proof exercises, see [Appendix C](23_appendix-advanced-math.md)); run `.venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b --lang en` to reproduce every number in 0.03 seconds:

The 12 textbook exercises map to the 8 CLI triage cards in `verify_appendix_b.py` as `01/02→01`, `03/04→02`, `05/06→03`, `07/08→04`, `09→05`, `10→06`, `11→07`, `12→08`.

| Tier | Exercise IDs | CLI Triage Card (`verify_appendix_b`) | Core Triage Topics & Cross-Chapter Links |
|---|---|---|---|
| **`[T1 Warmup]` Warmup Intuition** | [E22-01](#e22-01), [E22-02](#e22-02), [E22-08](#e22-08) | `Card 01` (`01/02`), `Card 04` (`08`) | Residual AEC echo power, Bluetooth/PSTN fricative wall, single-metric TTS scissor alarm |
| **`[T2 Derive]` Hand Derivation** | [E22-04](#e22-04), [E22-05](#e22-05), [E22-07](#e22-07), [E22-09](#e22-09), [E22-12](#e22-12) | `Card 02` (`04`), `Card 03` (`05`), `Card 04` (`07`), `Card 05` (`09`), `Card 08` (`12`) | Complementary Hann OLA, TMRoPE drift, GRPO collapse & CoT dilution, phantom fencing, $O(K^2)$ billing |
| **`[T3 Lab]` Coding Experiment** | [E22-03](#e22-03), [E22-06](#e22-06), [E22-10](#e22-10) | `Card 02` (`03`), `Card 03` (`06`), `Card 06` (`10`) | Tonal pitch RMSE audit, 15-min sliding KV/RoPE shift, 5-stage tail-latency variance decomposition |
| **`[T4 System]` System Design** | [E22-11](#e22-11) | `Card 07` (`11`) | H100 bandwidth concurrency ceiling and three-subsystem heterogeneous mixed precision |

<a name="sec-22-4-1"></a>

### 22.4.1 Layer 1–Layer 3 Cross-Chapter Diagnostics (E22-01–E22-06)

<a id="e22-01"></a>

#### E22-01: `[T1 Warmup]` Layer 1 · Client AEC Bypass Self-Interruption and Upstream-First Attribution

**Problem**: A full-duplex voice client plays downlink speech at reference power $P_{\mathrm{ref}} = 1.0$ ($0\ \mathrm{dB}$) with an uplink VAD trigger threshold $\theta_{\mathrm{vad}} = 0.05$ ($-13\ \mathrm{dB}$). Using Eq. `(22-1)`, compute residual echo power $P_{\mathrm{echo}}$ and VAD status under healthy AEC ($\mathrm{ERLE} = 24\ \mathrm{dB}$) versus browser AEC bypass ($\mathrm{ERLE} = 3\ \mathrm{dB}$). If telemetry also reports $60\%$ backchannel false interruptions, which layer owns root cause?

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Power attenuation scales as $10^{-\mathrm{ERLE}/10}$—every $10\ \mathrm{dB}$ cuts power $10\times$, so $3\ \mathrm{dB}$ halves it to roughly $0.5$.
- **Common Pitfall**: Jumping straight to Layer 5 to raise barge-in thresholds upon seeing a $60\%$ false-interruption alert—under **Figure 84(a)** and the upstream-physics-first rule, any Layer 1 echo breach must pin `L1_ACOUSTIC_CLIENT` first.

</details>

<details>
<summary>🔑 Key Step</summary>

Substituting both ERLE figures into Eq. `(22-1)` ($P_{\mathrm{echo}} = P_{\mathrm{ref}}\,10^{-\mathrm{ERLE}_{\mathrm{dB}}/10}$) gives:

- **Healthy AEC** ($24\ \mathrm{dB}$): $P_{\mathrm{echo}} = 10^{-2.4} \approx 0.003981 < 0.05$, keeping residual echo more than $12\times$ below threshold with zero false VAD triggers.
- **AEC bypass fault** ($3\ \mathrm{dB}$): $P_{\mathrm{echo}} = 10^{-0.3} \approx 0.501187 > 0.05$, exceeding threshold by over $10\times$ and triggering nonstop self-interruption.

</details>

<details>
<summary>✅ Final Answer</summary>

Even when Layer 5 flashes a simultaneous $60\%$ backchannel false-interruption alert, upstream-physics priority pins root cause strictly to `L1_ACOUSTIC_CLIENT / AEC_REFERENCE_BYPASS`. Always audit raw stereo ERLE before tuning downstream barge-in state machines.

</details>

<a id="e22-02"></a>

#### E22-02: `[T1 Warmup]` Layer 1 · Bluetooth HFP and PSTN 3.4 kHz Fricative Energy Wall

**Problem**: Synthesize $24\ \mathrm{kHz}$ composite speech combining $400 / 1{,}200\ \mathrm{Hz}$ vowel formants and $5{,}200 / 6{,}400\ \mathrm{Hz}$ unvoiced fricative peaks. Using Eq. `(22-1)`, compute $4.0\text{–}7.5\ \mathrm{kHz}$ fricative energy retention $\eta_{\mathrm{fric}}$ across three client transports: fullband WebRTC ($24\ \mathrm{kHz}$), wideband Bluetooth mSBC ($16\ \mathrm{kHz}$), and narrowband Bluetooth HFP / PSTN G.711 ($3.4\ \mathrm{kHz}$ low-pass cutoff).

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Compare the fricative band $[4.0, 7.5]\ \mathrm{kHz}$ directly against each transport's effective passband limit ($12$ / $7.0$ / $3.4\ \mathrm{kHz}$) to see which energy survives.
- **Common Pitfall**: Mistaking an $8\ \mathrm{kHz}$ sample rate for $8\ \mathrm{kHz}$ of audio bandwidth—Nyquist caps it at $4\ \mathrm{kHz}$, and G.711 anti-aliasing filters clamp it further to $3.4\ \mathrm{kHz}$, slicing the fricative band completely off.

</details>

<details>
<summary>🔑 Key Step</summary>

Evaluating the $4.0\text{–}7.5\ \mathrm{kHz}$ fricative band across each link's passband reveals an abrupt physical cliff:

| Client Audio Transport | Effective Bandwidth | $4.0\text{–}7.5\ \mathrm{kHz}$ Retention | Perceptual & ASR Impact |
|---|---|---|---|
| Fullband WebRTC ($24\ \mathrm{kHz}$) | $12.0\ \mathrm{kHz}$ | $100.00\%$ | Full unvoiced fricative fidelity |
| Wideband mSBC ($16\ \mathrm{kHz}$) | $7.0\text{–}8.0\ \mathrm{kHz}$ | $99.94\%$ | Nearly lossless consonant energy |
| Narrowband HFP / PSTN ($8\ \mathrm{kHz}$) | $3.4\ \mathrm{kHz}$ | $0.00\%$ | Complete erasure of `/s, f, sh/` cues |

</details>

<details>
<summary>✅ Final Answer</summary>

Because the $3.4\ \mathrm{kHz}$ cutoff sits strictly below $4.0\ \mathrm{kHz}$, narrowband telephony strips $100\%$ of high-frequency fricative energy ($\eta_{\mathrm{fric}} = 0.00\%$). The triage engine automatically flags `L1_ACOUSTIC_CLIENT / HFP_OR_PSTN_NARROWBAND`; always inspect spectrogram cutoff before blaming ASR weights for consonant confusions.

</details>

<a id="e22-03"></a>

#### E22-03: `[T3 Lab]` Layer 2 · Ultra-Low-Rate Single-Codebook Tonal $f_0$ Collapse

**Problem**: Simulate canonical Mandarin Tone 1 (55), Tone 2 (35), Tone 3 (214), and Tone 4 (51) contours spanning $100\text{–}250\ \mathrm{Hz}$. Compare a 1-codebook semantic bottleneck (pulling pitch toward the sample mean) against an acoustic Split-RVQ codec using Eq. `(22-2)` for pitch $\mathrm{RMSE}_{\mathrm{cents}}$, error ratio, nearest-template self-matches, and attributed fault code.

Use $u=n/19$ for $n=0,\ldots,19$. In Hz, the four trajectories are $220$, $150+85u$, $165-65\sin(\pi u)+15u$ and $250-120u$. Average all 80 samples to obtain $\bar f_0\approx183.9446\ \mathrm{Hz}$. The single-codebook reconstruction is $0.85\bar f_0+0.15 f_0$. Select the second CLI card, `E22-02`, for this exercise and the next.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Revisit [Chapter 3 `E03-20`](03_neural-codecs-tokenizers.md#e03-20). A semitone spans $100$ cents and an octave $1{,}200$ cents. Raising a whole contour by $300$ cents preserves its shape. Flattening it loses the direction of pitch changes. Check these distortions separately.
- **Common Pitfall**: Relying only on English LibriSpeech WER or UTMOS can hide confusion among the four Mandarin tone templates.

</details>

<details>
<summary>🔑 Key Step</summary>

Auditing pitch reconstruction in logarithmic cents ($1{,}200$ cents per octave, Eq. `(22-2)`) exposes severe tonal loss under single-codebook compression:

| Codec Architecture | Pitch $\mathrm{RMSE}_{\mathrm{cents}}$ | Error Multiplier | Four-Tone Self-Match |
|---|---|---|---|
| 1-codebook semantic bottleneck | $357.96\ \mathrm{cents}$ | $16.80\times$ | $2 / 4$ (severe confusion) |
| Split-RVQ acoustic codec | $21.31\ \mathrm{cents}$ | $1.00\times$ | $4 / 4$ (clean separation) |

</details>

<details>
<summary>✅ Final Answer</summary>

In this example the single-codebook error is $357.96$ cents, nearly $3.6$ semitones. Two of four contours match the wrong template. Split-RVQ yields $21.31$ cents, a factor of $16.80$ lower. The `L2_FRONTEND_CODEC_VOCODER / CODEC_TONAL_F0_COLLAPSE` flag directs us to inspect the pitch path. Template matches alone cannot establish a human perception threshold.

</details>

<a id="e22-04"></a>

#### E22-04: `[T2 Derive]` Layer 2 · Streaming Vocoder Chunk-Boundary Click and Hann OLA Fix

**Problem**: A $24\ \mathrm{kHz}$ streaming vocoder decodes stateless $80\ \mathrm{ms}$ ($1{,}920$-sample) chunks where an adjacent boundary suffers a $180^\circ$ phase flip from $+0.85$ down to $-0.85$. Using Eq. `(22-2)`, compute raw boundary jump and $\mathrm{Click}_{\mathrm{dB}}$, then compare against a $10\ \mathrm{ms}$ ($240$-sample) complementary Hann cross-fade (OLA, satisfying $w_{\mathrm{out}}[n] + w_{\mathrm{in}}[n] \equiv 1$ with $w_{\mathrm{in}}[n] = \sin^2(\frac{\pi n}{2 L_{\mathrm{ola}}})$) on maximum adjacent step, jump reduction factor, and excess step relative to a continuous sine wave.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: The raw step is $|-0.85 - 0.85| = 1.70$, converted via amplitude decibels $20\log_{10}(1.70)$; complementary Hann weights transition smoothly from $1 \to 0$ over $240$ samples, spreading one hard cliff across $240$ tiny steps.
- **Common Pitfall**: Plugging an amplitude jump into power decibels $10\log_{10}$ (erroneously getting $+2.30\ \mathrm{dB}$), or cross-fading with a naive rectangular average that creates an amplitude dip at the boundary.

</details>

<details>
<summary>🔑 Key Step</summary>

Raw stateless concatenation creates an audible hard discontinuity right at the chunk edge:

$$
|\Delta y_{\mathrm{naive}}| = |(-0.85) - 0.85| = 1.7000, \qquad \mathrm{Click}_{\mathrm{dB}} = 20\log_{10}(1.70) \approx +4.61\ \mathrm{dB}.
$$

</details>

<details>
<summary>✅ Final Answer</summary>

Applying a $10\ \mathrm{ms}$ complementary Hann overlap-add cross-fade ($w_{\mathrm{out}}[n] + w_{\mathrm{in}}[n] \equiv 1$) lowers the peak sample-to-sample step to $0.04697$—a $1.70 / 0.04697 \approx 36.19\times$ reduction—while dropping excess step power relative to a clean sine wave to $-54.04\ \mathrm{dB}$ (completely inaudible). The rule engine isolates `L2_FRONTEND_CODEC_VOCODER / VOCODER_CHUNK_BOUNDARY_CLICK`, underscoring why stateful caching or OLA cross-fading is mandatory in chunked vocoders.

</details>

<a id="e22-05"></a>

#### E22-05: `[T2 Derive]` Layer 3 · Multi-Stream Delay Pattern and 3D TMRoPE Clock Drift Budget

**Problem**: (1) At $f_r = 12.5\ \mathrm{Hz}$ ($80\ \mathrm{ms}$/step), $Q = 8$ codebooks, and $4.0\ \mathrm{s}$ of speech ($50$ frames), compare MusicGen stair-step delay ($\Delta_q = q - 1$) against Moshi's single acoustic delay step on first-frame latency and total steps. (2) On a $40\ \mathrm{ms}$ clock grid with $2\ \mathrm{FPS}$ video ($500\ \mathrm{ms} = 12.5$ ticks/frame across $10$ frames), use Eq. `(22-3)` to compare floor truncation ($12$ ticks/frame) against exact rounding relative to the $60\ \mathrm{ms}$ EBU R37 lip-sync bound.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: In part (1), the final stair-step codebook lags by $Q - 1 = 7$ steps; in part (2), flooring drops $0.5$ ticks ($20\ \mathrm{ms}$) on every frame interval, accumulating linearly to $180\ \mathrm{ms}$ over $9$ intervals.
- **Common Pitfall**: Assuming "a half-tick $20\ \mathrm{ms}$ error stays safely inside $60\ \mathrm{ms}$"—accumulating rounded per-frame deltas instead of rounding absolute wall-clock timestamps makes drift grow without bound.

</details>

<details>
<summary>🔑 Key Step</summary>

(1) MusicGen's stair-step offset spans $Q - 1 = 7$ steps, adding $7 \times 80 = 560.0\ \mathrm{ms}$ of first-frame delay ($50 + 7 = 57$ total steps), whereas Moshi delays acoustic layers by $1$ step for only $80.0\ \mathrm{ms}$ of overhead.

</details>

<details>
<summary>✅ Final Answer</summary>

(2) Across $10$ video frames ($k = 0, \dots, 9$), truncating $12.5$ ticks down to $12$ loses $20\ \mathrm{ms}$ every frame. By Eq. `(22-3)`, cumulative drift by frame $9$ hits

$$
\Delta t_{\mathrm{skew}}(9) = 20 \times 9 = 180.0\ \mathrm{ms} > 60\ \mathrm{ms},
$$

breaching the close-up lip-sync ceiling $3\times$ over in just $5\ \mathrm{s}$. Exact rounding bounds per-frame quantization error non-cumulatively to $\le 20.0\ \mathrm{ms}$. Triage pins `L3_BACKBONE_KV_TMROPE / TMROPE_MULTICLOCK_DRIFT`.

</details>

<a id="e22-06"></a>

#### E22-06: `[T3 Lab]` Layer 3 · Dual-Stream KV VRAM Budget and Sliding-Window RoPE Shift

**Problem**: A 7B GQA backbone has $L_{\mathrm{lyr}} = 32$ layers, $n_{\mathrm{kv}} = 8$ KV heads, $d_k = 128$, and FP16 precision ($128\ \mathrm{KiB}$/token). (1) Compute 15-minute ($900\ \mathrm{s}$) KV-cache VRAM in $\mathrm{GiB}$ at $50\ \mathrm{Hz}$ vs. $12.5\ \mathrm{Hz}$. (2) In `llama.cpp-omni` sliding-window eviction ($\theta = 10^6$, key at $3{,}600$, query at $3{,}999$, lag $399$), after evicting $500$ historical tokens, compare dot-product error with vs. without a $-500$ suffix RoPE shift.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Multiply per-token KV size by $900 f_r$ and divide by $1024^2\ \mathrm{KiB/GiB}$; after evicting $500$ old keys, shift retained suffix key indices by $-500$ to preserve the relative lag of $399$ steps.
- **Common Pitfall**: Dividing by $10^6$ instead of $1024^2$ (mixing decimal and binary units, see `E21-09`), or concatenating raw evicted key buffers without invoking `seq_add(-500)` phase compensation.

</details>

<details>
<summary>🔑 Key Step</summary>

(1) Each token consumes $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\ \mathrm{B} = 128\ \mathrm{KiB}$ of KV cache. Over $900\ \mathrm{s}$, continuous audio demands:

$$
\mathrm{KV}_{50\ \mathrm{Hz}} = \frac{900 \times 50 \times 128\ \mathrm{KiB}}{1024^2\ \mathrm{KiB/GiB}} \approx 5.4932\ \mathrm{GiB}, \qquad \mathrm{KV}_{12.5\ \mathrm{Hz}} = \frac{5.4932}{4} \approx 1.3733\ \mathrm{GiB}.
$$

</details>

<details>
<summary>✅ Final Answer</summary>

Lowering codec frame rate to $12.5\ \mathrm{Hz}$ cuts per-stream memory $4\times$.

(2) After evicting $500$ tokens, shifting retained suffix positions by $-500$ (key $3{,}100$, query $3{,}499$) preserves lag $399$ identically with dot-product error $7.15 \times 10^{-14}$. Omitting the RoPE suffix shift distorts the inner product by $1.9429$, raising `L3_BACKBONE_KV_TMROPE / KV_PRESSURE_OR_ROPE_SHIFT_BUG`.

</details>

<a name="sec-22-4-2"></a>

### 22.4.2 Layer 4–Layer 6 Cross-Chapter Diagnostics (E22-07–E22-12)

<a id="e22-07"></a>

#### E22-07: `[T2 Derive]` ★ Layer 4 · Audio-CoT Attention Dilution and GRPO Zero-Variance Collapse

**Problem**: (1) In Group Relative Policy Optimization (GRPO) with group size $G = 8$, use Eq. `(22-4)` to compute batch zero-variance collapse probability on balanced prompts ($p = 0.50$) versus overly easy skewed prompts ($p = 0.95$). (2) For $N_{\mathrm{aud}} = 100$ audio tokens, compute Eq. `(22-4)` audio attention share under short reasoning ($L_{\mathrm{cot}} = 40$) versus verbose text CoT ($L_{\mathrm{cot}} = 900$), and identify the fault code.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Within-group binary reward variance vanishes if and only if all $G$ independent rollouts pass ($p^G$) or all fail ($(1-p)^G$); equal-weight audio attention share is $N_{\mathrm{aud}} / (N_{\mathrm{aud}} + L_{\mathrm{cot}})$.
- **Common Pitfall**: Computing only the all-pass term $p^G$ and forgetting the all-fail term $(1-p)^G$—which cuts the collapse probability in half at $p = 0.50$.

</details>

<details>
<summary>🔑 Key Step</summary>

(1) Evaluating Eq. `(22-4)`'s all-pass/all-fail collapse rate $P_{\mathrm{collapse}}(p, G) = p^G + (1 - p)^G$ gives:

$$
P_{\mathrm{collapse}}(0.50, 8) = 2 \times 0.5^8 = \frac{1}{128} \approx 0.78\%, \qquad P_{\mathrm{collapse}}(0.95, 8) = 0.95^8 + 0.05^8 \approx 66.34\%.
$$

</details>

<details>
<summary>✅ Final Answer</summary>

Unbalanced prompt difficulty wastes nearly two-thirds of RL rollouts on zero-advantage groups.

(2) Audio attention share $\alpha_{\mathrm{aud}} = N_{\mathrm{aud}} / (N_{\mathrm{aud}} + L_{\mathrm{cot}})$ drops from $100 / 140 \approx 71.43\%$ at $40$ reasoning tokens down to $100 / 1000 = 10.00\%$ at $900$ tokens, driving inverted-scaling auditory hallucination. Triage pins `L4_ALIGNMENT_RL_HALLUCINATION / GRPO_ZERO_VARIANCE_COLLAPSE`.

</details>

<a id="e22-08"></a>

#### E22-08: `[T1 Warmup]` ★ Layer 4 · Single-Metric TTS Reward Hacking and Red Line 2 Alert

**Problem**: A TTS reinforcement-learning run optimizes frozen ASR WER alone: proxy WER falls from $17.73\%$ down to $2.87\%$, while blind human prosody MOS drops from its $4.15$ peak down to $3.27$. Compute both deltas, explain why Red Line 2 fires a compound alarm, and state the alignment fix.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Subtract start vs. end for both $\Delta\mathrm{WER}$ and $\Delta\mathrm{MOS}$, and spot the signature scissor divergence where proxy score surges while human quality plunges.
- **Common Pitfall**: Wiring offline ASR WER alone into CI release dashboards and promoting flat, robotic-sounding checkpoints as "SOTA."

</details>

<details>
<summary>🔑 Key Step</summary>

Computing the scissor divergence gives a proxy WER improvement of $\Delta\mathrm{WER} = 2.87\% - 17.73\% = -14.86\ \mathrm{pp}$ paired with a severe human quality loss of $\Delta\mathrm{MOS} = 4.15 - 3.27 = 0.88$ points.

</details>

<details>
<summary>✅ Final Answer</summary>

By slowing articulation and flattening intonation to appease the frozen ASR judge, the policy exploits a classic Goodhart shortcut. Because $\Delta\mathrm{WER} < -3.0\ \mathrm{pp}$ coincides with a $>0.35$ MOS drop, the engine fires Red Line 2 alarm `L4_ALIGNMENT_RL_HALLUCINATION / REWARD_HACKING_PROSODY_COLLAPSE`. Speech RL must pair intelligibility rewards with prosody judges, KL anchors, and blind listening checks.

</details>

<a id="e22-09"></a>

#### E22-09: `[T2 Derive]` ★ Layer 5 · Phantom Context Rollback and `TaskLedger` Generation Fencing

**Problem**: (1) Streaming TTS generates ahead of playback at $\mathrm{RTF}_{\mathrm{tts}} = 0.15$. When the user barges in at $t_{\mathrm{barge}} = 0.90\ \mathrm{s}$, compute generated speech duration and unplayed phantom ratio $\rho_{\mathrm{phantom}}$ via Eq. `(22-5)`. (2) In Gander's `TaskLedger`, after a goal revision bumps active generation to $g = 2$, classify three arriving callbacks via Eq. `(22-5)`: stale primary ($r = 1$), read-only fork `"Baggage 23 kg"` ($b_{\mathrm{fork}} = 1$), and fresh primary `"Wednesday nonstop"` ($r = 2$).

<details>
<summary>💡 Hint</summary>

- **Key Hook**: $\mathrm{RTF}_{\mathrm{tts}} = 0.15$ means $0.15\ \mathrm{s}$ of compute generates $1\ \mathrm{s}$ of speech, so after $0.90\ \mathrm{s}$ of wall playback the server already synthesized $0.90 / 0.15 = 6.0\ \mathrm{s}$; the fence admits via logical OR $(b_{\mathrm{fork}} = 1) \lor (r = g_j)$.
- **Common Pitfall**: Dropping valid read-only side queries (such as baggage rules, $b_{\mathrm{fork}} = 1$) blindly whenever the main goal changes, losing helpful factual context.

</details>

<details>
<summary>🔑 Key Step</summary>

(1) Within $0.90\ \mathrm{s}$ of wall playback, the server has already generated $0.90 / 0.15 = 6.00\ \mathrm{s}$ of speech tokens while the user heard only $0.90\ \mathrm{s}$. Eq. `(22-5)` exposes a massive unplayed phantom share:

$$
\rho_{\mathrm{phantom}} = 1 - 0.15 = 85.00\%.
$$

</details>

<details>
<summary>✅ Final Answer</summary>

Without truncating server history to exact client playback timestamps, the LLM hallucinates that the user heard the final $5.10\ \mathrm{s}$.

(2) Applying Eq. `(22-5)`'s fence $(b_{\mathrm{fork}} = 1) \lor (r = g)$ drops $1$ stale primary callback ($r = 1$) while admitting `"Baggage 23 kg"` and `"Wednesday nonstop"`. Triage attributes such races to `L5_DUPLEX_ROLLBACK_TRANSPORT / BARGEIN_ROLLBACK_OR_STALE_TOOL_RACE`.

</details>

<a id="e22-10"></a>

#### E22-10: `[T3 Lab]` ★ Layer 5 · Five-Stage Cascaded vs. Native Full-Duplex V2V Tail Latency

**Problem**: In $N = 4{,}000$ seeded log-normal Monte Carlo trials, five cascaded stages have medians and log-sigmas: VAD ($380\ \mathrm{ms}, 0.22$), ASR ($160\ \mathrm{ms}, 0.25$), LLM ($260\ \mathrm{ms}, 0.35$), TTS ($140\ \mathrm{ms}, 0.25$), and network ($60\ \mathrm{ms}, 0.30$). Compare the sum of cascaded medians against true end-to-end $p50/p95/p99$, decompose variance shares via Eq. `(22-6)`, and compare against native full-duplex S2S latency.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Right-skewed log-normal variables have means above medians; independent sums add means and variances cleanly, while percentiles generally require the distribution of the sum. Cross-check **Figure 84(b)** for both variance profiles.
- **Common Pitfall**: Misreading the `72.8%` full-duplex network bar in **Figure 84(b)** as worse networking—dropping silence VAD shrinks total variance by over $10\times$, turning constant network jitter into the largest remaining slice.

</details>

<details>
<summary>🔑 Key Step</summary>

Summing independent right-skewed log-normal stages amplifies tail latency well beyond the naive sum of stage medians:

| Voice Pipeline | Sum of Stage $p50$ | End-to-End $p50$ | End-to-End $p95$ | End-to-End $p99$ |
|---|---|---|---|---|
| 5-stage cascaded pipeline | $1{,}001.8\ \mathrm{ms}$ | $1{,}025.7\ \mathrm{ms}$ | $1{,}297.0\ \mathrm{ms}$ | $1{,}445.3\ \mathrm{ms}$ |
| Native full-duplex S2S | — | $322.8\ \mathrm{ms}$ | $363.3\ \mathrm{ms}$ | $383.3\ \mathrm{ms}$ |

</details>

<details>
<summary>✅ Final Answer</summary>

Variance decomposition via Eq. `(22-6)` assigns $46.9\%$ ($46.88\%$) to LLM, $35.6\%$ ($35.63\%$) to VAD, $8.3\%$ ($8.35\%$) to ASR, $6.3\%$ ($6.27\%$) to TTS, and just $1.9\%$ ($1.85\%$, matching **Figure 84(b)**'s rounded labels; summing to $98.98\%$ due to finite-sample covariances)—over $82.5\%$ of tail jitter comes from LLM and VAD alone.

Native full-duplex cuts $p95$ latency by $1297.0 / 363.3 \approx 3.57\times$, holding cleanly under the $400\ \mathrm{ms}$ conversational budget. Triage attributes this serial variance buildup to `L5_DUPLEX_ROLLBACK_TRANSPORT / V2V_TAIL_LATENCY_AMPLIFICATION`.

</details>

<a id="e22-11"></a>

#### E22-11: `[T4 System]` ★ Layer 6 · H100 Concurrency Ceiling and Heterogeneous Mixed Precision

**Problem**: (1) One H100 ($B_{\mathrm{HBM}} = 3.35\ \mathrm{TB/s}$, $75\%$ efficiency) serves $8{,}192$-token contexts at $f_r = 12.5\ \mathrm{Hz}$. Compute decoding bandwidth ceilings $C_{\max}$ for 7B dense FP16 ($14\ \mathrm{GB}$ weights, $1.0\ \mathrm{GiB}$ KV/stream) vs. 30B-A3B MoE FP8 ($3.3\ \mathrm{GB}$ active weights, $0.5\ \mathrm{GiB}$ FP8 KV/stream). (2) Given three-subsystem Hessian sensitivities $\mathbf{h} = [1, 20, 2000]$ (LLM, audio encoder, vocoder tail) with loss $\sum_l h_l \cdot 4^{-b_l}$, compare uniform 4-bit against heterogeneous `[4, 8, 16]` bits.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Per-step $80\ \mathrm{ms}$ HBM read budget is $\eta_{\mathrm{bw}} B_{\mathrm{HBM}} / f_r$; subtract weight reads and divide by per-stream KV bytes (convert $\mathrm{GiB}$ to decimal $\mathrm{GB}$ first). Squared quantization step decays as $4^{-b}$.
- **Common Pitfall**: Dividing directly by $1.0\ \mathrm{GB}$ instead of $1.0\ \mathrm{GiB} = 1.0737\ \mathrm{GB}$, or overlooking that large-batch MoE routing eventually activates all $30\ \mathrm{GB}$ of expert weights.

</details>

<details>
<summary>🔑 Key Step</summary>

(1) Effective bandwidth per $80\ \mathrm{ms}$ step is $3.35 \times 10^{12} \times 0.75 / 12.5 = 201.0\ \mathrm{GB}$. Subtracting model weights and dividing by per-stream KV bytes ($1.0737\ \mathrm{GB}$ FP16 vs. $0.5369\ \mathrm{GB}$ FP8) yields:

- **7B dense FP16**: $C_{\max} = \lfloor (201.0 - 14.0) / 1.07374 \rfloor = 174$ concurrent streams.
- **3.3B-active MoE FP8**: $C_{\max} = \lfloor (201.0 - 3.3) / 0.53687 \rfloor = 368$ streams (over $2\times$ capacity). Note that `3.3 GB` is an idealized single-request lower bound; under large-batch uniform routing, all `30 GB` of experts load, lowering the ceiling to roughly `318` streams.

</details>

<details>
<summary>✅ Final Answer</summary>

(2) Weighted second-order quantization losses compare sharply:

$$
\mathcal{D}_{\mathrm{unif}} = (1 + 20 + 2000)\times 4^{-4} = \frac{2021}{256} \approx 7.894531,
$$

$$
\mathcal{D}_{\mathrm{hetero}} = 1\cdot 4^{-4} + 20\cdot 4^{-8} + 2000\cdot 4^{-16} \approx 0.004212.
$$

Heterogeneous mixed precision slashes quantization distortion by $1{,}874.3\times$, preventing vocoder harmonic cliffs and paralinguistic blindspots (`QUANT_LEXICAL_BLINDSPOT_OR_VOCODER_CLIFF`).

</details>

<a id="e22-12"></a>

#### E22-12: `[T2 Derive]` ★ Layer 6 · Quadratic $O(K^2)$ Prefix-Cache Bill Shock and Self-Host Breakeven

**Problem**: (1) A $K = 20$-turn, $10\ \mathrm{min}$ call adds $\Delta N = 750$ audio input tokens and $N_{\mathrm{out}} = 300$ output tokens per turn at Realtime API rates (`USD 32` fresh input, `USD 0.40` cached input, `USD 64` output per 1M tokens). Compute per-minute cost with cache hits vs. cache misses and the multiplier via Eq. `(22-7)`. (2) With commercial `USD 0.045/min`, self-hosted marginal `USD 0.005/min`, and fixed monthly cluster/ops cost $F_{\mathrm{mo}} = \mathrm{USD}\ 18{,}000$, solve Eq. `(22-8)` for breakeven volume $M^*$.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Across 20 turns, cumulative replayed chunks equal $20 \times 21 / 2 = 210$ shares ($20$ fresh + $190$ historical prefix); since rates are per million tokens, divide total cost by $10^6$ and then by $10\ \mathrm{min}$.
- **Common Pitfall**: Injecting a live `current_timestamp` into the system prompt—seemingly just 5 extra tokens—invalidates all 190 historical prefix shares and multiplies the bill nearly $6\times$.

</details>

<details>
<summary>🔑 Key Step</summary>

(1) Over 20 turns, cumulative replayed input reaches $750 \times 20 \times 21 / 2 = 157{,}500$ tokens ($15{,}000$ fresh, $142{,}500$ cached prefix) alongside $6{,}000$ output tokens. Dividing Eq. `(22-7)` by $10\ \mathrm{min}$ yields:

- **Prefix cache hit**: $C_{\mathrm{hit}} / 10 = (15000 \times 32 + 142500 \times 0.40 + 6000 \times 64) / 10^7 = \mathrm{USD}\ 0.0921/\mathrm{min}$.
- **Dynamic prompt cache miss**: $C_{\mathrm{miss}} / 10 = (157500 \times 32 + 6000 \times 64) / 10^7 = \mathrm{USD}\ 0.5424/\mathrm{min}$—a $5.89\times$ bill shock flagged as `QUADRATIC_PREFIX_CACHE_MISS_BILL_SHOCK`.

</details>

<details>
<summary>✅ Final Answer</summary>

(2) Substituting into Eq. `(22-8)` gives the exact self-hosting breakeven volume:

$$
M^* = \frac{18{,}000}{0.045 - 0.005} = 450{,}000.0\ \mathrm{min/month}.
$$

Pin static system prefixes to protect cache hit rates, and defer dedicated self-hosted GPU clusters until sustained monthly traffic crosses the $450\text{k}\ \mathrm{min}$ breakeven floor.

</details>

The table summarizes 12 diagnostic problems. Run `.venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b --lang en` to also check the predicted layer and fault code on a separate set of 12 incident snapshots.

| ID | Layer | Chapter Span | Core Quantitative Verification | Attributed Fault Code |
|---|---|---|---|---|
| `E22-01` | Layer 1 | Ch 10 + Ch 18 | Residual echo `0.0040` vs. `0.5012` (crosses VAD) | `AEC_REFERENCE_BYPASS` |
| `E22-02` | Layer 1 | Ch 4/7/12 | Fricative share: WebRTC `100%` / mSBC `99.94%` / HFP `0%` | `HFP_OR_PSTN_NARROWBAND` |
| `E22-03` | Layer 2 | Ch 3 §3.3.4 | Four-tone $f_0$ RMSE: `357.96` vs. `21.31 cents` (`16.8×`) | `CODEC_TONAL_F0_COLLAPSE` |
| `E22-04` | Layer 2 | Ch 3 + Ch 14 | Edge click `1.70` → OLA `0.047` (`36.19×` cut) | `VOCODER_CHUNK_BOUNDARY_CLICK` |
| `E22-05` | Layer 3 | Ch 6 + Ch 19 | TMRoPE floor 5 s skew `180 ms` vs. round `20 ms` | `TMROPE_MULTICLOCK_DRIFT` |
| `E22-06` | Layer 3 | Ch 6 + Ch 14 | 15 min KV `5.49` vs. `1.37 GiB`; RoPE shift err `7.15e-14` | `KV_PRESSURE_OR_ROPE_SHIFT_BUG` |
| `E22-07` | Layer 4 | Ch 7 + Ch 13 | GRPO $p=0.95$ collapse `66.34%`; long CoT audio attn `10%` | `GRPO_ZERO_VARIANCE_COLLAPSE` |
| `E22-08` | Layer 4 | Ch 5/10/14 | WER drops `14.86 pp` while MOS falls `-0.88` (Red Line 2) | `REWARD_HACKING_PROSODY_COLLAPSE` |
| `E22-09` | Layer 5 | Ch 9 + Ch 10 | Phantom ratio `85.0%`; fence blocks `1` stale callback | `BARGEIN_ROLLBACK_OR_STALE_TOOL_RACE` |
| `E22-10` | Layer 5 | Ch 9 + Ch 10 | Cascaded `p95=1297 ms` (LLM `46.9%` + VAD `35.6%`) vs. S2S `363 ms` | `V2V_TAIL_LATENCY_AMPLIFICATION` |
| `E22-11` | Layer 6 | Ch 3 + Ch 14 | H100 `174` → `368 streams`; hetero quant cuts error `1874.3×` | `QUANT_LEXICAL_BLINDSPOT_OR_VOCODER_CLIFF` |
| `E22-12` | Layer 6 | Ch 10 + Ch 14 | Cache miss spikes cost `5.89×`; breakeven `450k min/mo` | `QUADRATIC_PREFIX_CACHE_MISS_BILL_SHOCK` |

<a name="sec-22-4-3"></a>

### 22.4.3 Layer-1 End-to-End Capstone Specification and Four-Red-Lines Grading Rubric (Linked to `HB-07`)

After mastering the core spine and pure-NumPy experiments, practitioners face one decisive leap: assembling single-chapter kernels into an **auditable, stress-tested production system**. This section defines the book's **hardware & budget tiers, dual Layer-1 capstone specifications, 30-minute cold-start checklist**, and unified **Four-Red-Lines Pass/Fail Grading Rubric**, linking directly to Layer-2 Handbook **[HB-07 Capstone Workshop](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)** for full GPU launch scripts and configs.

| Hardware Tier | Applicable Track | Hardware & Budget Requirements | Estimated Time (M1 → M4) |
|---|---|---|---|
| **Tier 0 · Zero-GPU Local Dry-Run** | Track 1 dry-run + all M1 baselines | Any CPU laptop, `$0` cloud spend | 2–4 hours |
| **Tier 1 · Cloud API Loop** | Track 1 full WebRTC Voice Agent | CPU laptop + ~`$5` Realtime API credit | 1–2 days |
| **Tier 2 · Single-GPU Fine-Tuning** | Track 2 LoRA SFT + quantized serving | Single RTX 4090 (24 GiB) or A100 (80 GiB) | 2–4 days |

> **First 30-Minute Cold-Start Checklist (Smooth Handoff to `HB-07`)**:
>
> 1. Run `.venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b --lang en` and check that all 12 snapshots match both layer and fault code.
> 2. Open **[HB-07](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)** and complete Workshop 1's Tier 0 `$0` local dry-run loop (verifying `GenerationFence` and `PhantomRollbackController` state transitions);
> 3. Branch by available hardware: wire a microphone + API key to launch a live Track 1 WebRTC call, or prepare a 24 GiB GPU to run Track 2's 10-clip local overfitting sanity check.

#### Capstone Track 1: Sub-400 ms WebRTC Full-Duplex Voice Agent with Remote MCP & Phantom Context Rollback

This track links directly to **[HB-07 Workshop 1](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)** (integrating Chapters 9–10 and Lab 4). Its goal is shipping a live browser voice agent that handles rapid barge-in, passes short backchannels without halting, and runs slow tools asynchronously without corrupting dialogue state.

- **End-to-End Reference Dataflow**: Capture browser PCM via off-thread `AudioWorklet` while routing downlink playback through `MediaStreamAudioDestinationNode` attached to a DOM `<audio>` element to preserve Chrome AEC3 reference. Stream over WebRTC SFU into `Pipecat` (BSD-2) or `LiveKit`; run `Silero VAD v5` (MIT) plus 7.6 MiB ONNX `Smart-Turn v3` (BSD-2) semantic EOT in parallel; serve dialogue from a prefix-pinned Thinker–Talker or Realtime API; offload slow lookups to an async **Remote MCP** worker ($350\ \mathrm{ms}$ filler, $3.0\ \mathrm{s}$ heartbeat, and `Gander`-style `GenerationFence` from `2609.08977`); on verified barge-in, send client played-ms immediately to trigger `conversation.item.truncate` rollback and flush queued audio.

| Stage & Stereo Forensics Axis | Baseline Stack & Anti-Failure Guard | Hard Acceptance Gate (Pass) | Verification Probe & Chapter |
|---|---|---|---|
| **Edge Stereo V2V Latency** | WebRTC Opus + pinned static prefix + streaming first chunk | $p50 \le 320\ \mathrm{ms}$, **$p95 \le 400\ \mathrm{ms}$**, $p99 \le 550\ \mathrm{ms}$ | Dual-channel `Ch0=User / Ch1=Agent` edge trace (Ch 10) |
| **Barge-In & Backchannel Pass** | 5-state FSM + `Smart-Turn v3` EOT + consecutive-frame gate | Barge-in stop **$\le 250\ \mathrm{ms}$**; backchannel false-stop **$< 5\%$** | 10 "uh-huh/yeah" probes + 10 true interruptions (Ch 9) |
| **AEC & Phantom Rollback** | DOM `<audio>` AEC3 + client played-ms history truncation | Single-talk **$\mathrm{ERLE} \ge 20\ \mathrm{dB}$**; phantom leaks **$= 0$** | Stereo cross-correlation ERLE + server log diff (`E22-01/09`) |
| **Async MCP & Cache Economics** | `TaskLedger` generation fence $g_j$ + frozen system prefix | Stale callback leaks across 5 goal edits **$= 0$**; cache hit **$\ge 80\%$** | Delayed-tool race injection + `cached_tokens` audit (`E22-12`) |

#### Capstone Track 2: Bilingual Data Curation → `ms-swift` Omni LoRA SFT → Four-Red-Lines Audit → Quantized Serving

This track links directly to **[HB-07 Workshop 2](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)** (integrating Chapters 11–13 and 13–14 with the tone and code-switching sections in Chapters 3 and 4), taking raw bilingual speech from curation all the way to cloud FP8 and edge quantized serving.

1. **Stage 1 · Curation & License Gate (Ch 11)**: Assemble a 500-clip ZH–EN domain corpus; enforce SNR/DNSMOS filtering, acoustic shingle **MinHash near-deduplication** (removing Jaccard $\ge 0.80$ duplicates), and a **four-layer license gate** rejecting every `NC` and `strong_copyleft` (`GPL-3.0`) asset upfront.
2. **Stage 2 · Two-Stage `ms-swift` Omni LoRA SFT (Ch 12–13)**: Fine-tune commercially cleared `Qwen2.5-Omni-7B` (Apache-2.0, LoRA $r=16$, BF16; set `ENABLE_AUDIO_OUTPUT=0` under DeepSpeed ZeRO-3) or `Qwen3-ASR-1.7B`, mixing **$\rho_{\mathrm{txt}} \approx 0.50$ text replay** to prevent catastrophic text forgetting.
3. **Stage 3 · Four-Red-Lines & Tonal Pre-Launch Audit (Ch 15, §3.3.4 and §5.2.5)**: Benchmark bilingual MER gains, text retention, Mandarin four-tone $f_0$ accuracy, paired blind CMOS lower CI, and zero-shot `SIM-o` on isolated test splits.
4. **Stage 4 · Heterogeneous Quantized Serving (Ch 14)**: Deploy disaggregated Thinker–Talker FP8 serving on **`vLLM-Omni`** / **`SGLang-Omni`** with edge fallback via **`llama.cpp-omni`** / **`sherpa-onnx`**, locking final vocoder layers at FP16/FP32 and verifying 10-minute continuous streaming RTF and SER stability.

> **Optional Audit Track (Codec & Provenance Workbench)**: Readers focusing on audio representation or forensics may substitute Stage 2 fine-tuning with a cross-codec audit across $\ge 3$ open codecs (e.g., Mimi, Qwen-TTS-12Hz, FSQ) evaluating Mandarin tone $f_0$, FOA azimuth preservation, and re-encoding watermark survival (Chapters 3, 14, 15, 17 & `HB-01`/`HB-06`), graded under the identical rubric below.

#### Unified Four-Red-Lines Pass/Fail Capstone Grading Rubric

Both academic courses and production launch reviews must enforce every gate below as a hard release blocker—any single Hard Fail disqualifies deployment:

| Evaluation Gate (Red Line) | Required Quantitative Metric | Pass Release Gate | Hard Fail Rejection Trigger | Lowest-Cost Verification Probe |
|---|---|---|---|---|
| **Red Line 1 · Blind Audio & Tone** | Paired CMOS lower 95% CI; Mandarin 4-tone $f_0$ RMSE | CMOS CI **$\ge -0.10$**; $f_0$ RMSE **$< 50\ \mathrm{cents}$** | Relying solely on UTMOS or mixing MOS panels; tone drift $> 100\ \mathrm{cents}$ | Loudness-matched blind CMOS + 4-tone probe (`E22-03`) |
| **Red Line 2 · Matched ASR & Cloning** | Bilingual MER gain; text drop; `SIM-o` similarity | MER improves; text drop **$\le 1.5\ \mathrm{pp}$**; **$\mathrm{SIM\text{-}o} \ge 0.70$** | Substituting `SIM-r` for `SIM-o`, or drifting text normalizers | Pinned single-version normalizer + raw prompt `SIM-o` (`E21-15`) |
| **Red Line 3 · Streaming RTF & Tail** | Hop-normalized $\mathrm{RTF}_{\mathrm{hop}}$; edge $p95\ L_{\mathrm{V2V}}$ | **$\mathrm{RTF}_{\mathrm{hop}} < 0.70$**; Agent **$p95 \le 400\ \mathrm{ms}$** | Dividing latency by window length instead of hop; omitting $p95/p99$ | 10-min continuous stream load + stereo capture (`E21-08/E22-10`) |
| **Red Line 4 · Quantization & SER** | Quantized SER drift; 4–7 kHz fricatives & edge clicks | SER drop **$\le 1.5\ \mathrm{pp}$**; zero periodic boundary clicks | Auditing clean WER/chrF only, or running INT4 on vocoder tail | IEMOCAP/SER probe + high-band & edge diff check (`E22-04/11`) |
| **Compliance & Safety (`L01–L25`)** | 5-tier license SBOM audit; intrinsic watermark recall | **0 `NC`/`GPL-3.0`** violations; watermark survives re-encoding | Undisclosed non-commercial weights/data/detectors, or missing provenance hook | `SOURCES.lock.json` & `HB-06` audit + codec round-trip check |

All capstone tracks share one **four-milestone delivery ladder**:

- **Milestone M1 (Zero-GPU Numerical Baseline Closure)**: Pass all chapter pure-NumPy kernels plus `verify_appendix_b.py`, and submit a written architecture spec containing variance decomposition, KV memory budgets, and latency targets.
- **Milestone M2 (Single-Stream Live Prototype)**: Stand up the real inference or SFT pipeline on a local workstation or single GPU via **HB-07** and paired Layer-2 handbooks, delivering replayable stereo captures or audition clips.
- **Milestone M3 (Adversarial Stress & Counterexample Testing)**: Inject at least three stress regimes—cafe noise with backchannels, 8 kHz Bluetooth narrowband, 10-minute sliding-window eviction, or uniform 4-bit baselines—and quantify mitigation gains.
- **Milestone M4 (Four-Red-Lines & Economics Launch Review)**: Sign off every row of the Pass/Fail rubric and `L01–L25` license ledger alongside realistic per-minute cost and self-host breakeven curves (Eqs. `(22-7)`–`(22-8)`).

Run the command below from the repository root to verify the six-layer fault attribution engine and all 12 diagnostics in one pass:

```bash
.venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b --lang en
```
