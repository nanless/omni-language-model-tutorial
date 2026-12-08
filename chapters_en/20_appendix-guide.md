# Appendix B: Study Paths, Field Map, Six-Layer Fault Triage, and Capstone Projects

🌐 [简体中文](../chapters/20_appendix-guide.md) ｜ **English**

Mastering omni-modal, speech, and audio language models alongside real-time voice agents rarely works by reading linearly from page one to the final page. Speech DSP and microphone-array engineers already know Fourier transforms and acoustic echo cancellation, yet often stall on grouped-query attention, RL policy ratios, and multi-stream delay patterns.

Conversely, text-only LLM engineers know scaled dot-product attention and memory rooflines well, yet routinely stumble over Bluetooth HFP narrowband cutoff, Log-Mel phase erasure, vocoder checkerboard aliasing, and full-duplex barge-in rollback.

This appendix is an **asset quick-jump, on-call troubleshooting, and capstone specification handbook** for learners, researchers, and production engineers. Section 20.1 links back to the book's canonical reading-route hub (`00_overview.md`) while indexing all 25 chapters, 8 handbooks, and oral gate checks; §20.2 maps conferences, benchmarks, seven-year milestones, and the five-tier licensing policy; §20.3 builds our **Six-Layer End-to-End Voice & Omni Fault Triage Tree** and harmonizes three-scenario V2V latency and ITU-R BT.1359 conventions; and §20.4 provides 12 cross-chapter diagnostic exercises (`E20-01`–`E20-12`) plus our Layer-1 capstone specification and Four-Red-Lines grading rubric linked directly to `HB-07`.

> **Zero-GPU Triage Engine & Verification Entry**: The six-layer fault attribution engine and all 12 cross-chapter diagnostics are implemented by the pure-NumPy kernel [`cascade_triage.py`](../codes/chapters/appendix_b/core/cascade_triage.py) and verified in under 30 ms by [`verify_appendix_b.py`](../codes/chapters/appendix_b/verify_appendix_b.py) with 12/12 attribution accuracy and full invariant checks. When production latency spikes, self-interruption loops erupt, or quantization degrades audio quality, drill down layer by layer through §20.3.

---

<a name="sec-20-1"></a>

## 20.1 Canonical Reading-Route Pointer, 25-Chapter & 8-Handbook Asset Index, and Oral Gate Self-Check

The book's **canonical home** for reading routes—covering Tracks A–D, DSP/LLM dual-background fast tracks, and the acyclic `Gate 1A → 1B → 2a → 2b → Gate 3` prerequisite graph—lives in Section 3 of **[Overview & Navigation](00_overview.md)**. We intentionally avoid duplicating route tables here to prevent cross-file drift. The core Track B engineering spine explicitly integrates **[Chapter 10a (Data Engineering & Multimodal Pretraining)](10a_data-engineering-and-multimodal-pretraining.md)**, **[Chapter 18 §18.1 (Tonal & Code-Switching Speech)](18_multilingual-clinical-bioacoustics.md#sec-18-1)**, and **[HB-07 Capstone Workshop](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)**.

<a name="sec-20-1-1"></a>

### 20.1.1 Quick-Jump Index: All 25 Chapters, 8 Handbooks, and Repository Assets

> **Canonical Repository Truth Counts (2026-12 Freeze)**: **25** main chapters (`+10a`), **8** Layer-2 source & capstone handbooks (`HB-00`–`HB-07`), **247** pinned upstream repositories across **9** categories (`SOURCES.lock.json`), **102** deterministic mechanism-verification WAVs, **143** figures, **88** JSON verification reports, **331** pure-NumPy exercises, **6** zero-install browser labs, **7** apples-to-apples SOTA matrices (`HB-06` & `2026-12.json`), and **25** documented license traps (`L01–L25`).

| Module Group | Core Documents Covered (All 25 Chapters) | Math Gate | Paired Browser Labs & Kernels |
|---|---|---|---|
| **Onboarding & Math Bedrock** | [Overview](00_overview.md), [Quickstart](00a_quickstart.md), [Ch 0](00_math-foundations.md) (Gates 1A–2b), [Ch 1](01_problem-definition.md) | Zero-Barrier → Gate 1A | `quickstart_demo.py`, `E00`–`E01` |
| **Front-Ends, Codecs & Backbones** | [Ch 2](02_acoustic-frontends-ssl.md) (SSL), [Ch 3](03_neural-codecs-tokenizers.md) (Codecs), [Ch 4](04_multistream-omni-architectures.md) (Omni Backbones) | Gate 1B → 2a → 2b | [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html), [Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html), `E02`–`E04` |
| **Core Speech & AV Tasks** | [Ch 5](05_asr-translation-speaker.md) (ASR/S2ST), [Ch 6](06_tts-speech-generation.md) (TTS/Cloning), [Ch 7](07_audio-understanding-reasoning.md) (Understanding), [Ch 8](08_music-sfx-av-generation.md) (Music/SFX/AV) | Gate 2b | [Lab 3](../assets/readme/lab/lab03_flow_matching_ode.html), `E05`–`E08` |
| **Full-Duplex, Agents & Data** | [Ch 9](09_full-duplex-dialogue.md) (Full-Duplex), [Ch 10](10_voice-agent-engineering.md) (Voice Agents), [Ch 10a](10a_data-engineering-and-multimodal-pretraining.md) (Data & Pretraining) | Gate 2b (+ §10.4 econ) | [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html), `E09`–`E10` (Ch 10a → `E11-01`–`E11-07`) |
| **RL, Serving & Selection** | [Ch 11](11_sft-preference-and-audio-rl.md) (Audio RL), [Ch 12](12_streaming-serving-edge.md) (Serving/Quant), [Ch 13](13_evaluation-benchmarks-selection.md) (Red Lines/Selection) | Gate 2b + Gate 3 | [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html), [Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html), `E11`–`E13` |
| **Five Extensions & Appendices** | [Ch 14](14_spatial-array-enhancement-bridge.md) (Spatial), [Ch 15](15_continuous-and-diffusion-audio-lm.md) (Diffusion LM), [Ch 16](16_safety-watermarking-privacy.md) (Safety), [Ch 17](17_embodied-av-avatars-gui-agents.md) (Embodied AV), [Ch 18](18_multilingual-clinical-bioacoustics.md) (`§18.1` Track B Core Ext + Clinical/Bio), [App A](19_appendix-symbols-math.md) / App B / [App C](21_appendix-advanced-math.md) | Gate 3 (on-demand) | `E14`–`E20`, `verify_appendix_a/b.py`, `verify_gate3.py` |

The table below pairs all **8 Layer-2 source and capstone handbooks (`HB-00`–`HB-07`)** with study milestones to bridge pure-NumPy educational kernels straight into live GPU production stacks:

| Handbook & Direct Link | Recommended Trigger Point | Curated Repositories & Production Deliverables |
|---|---|---|
| **[HB-00](../codes/chapters/ch00/research_en/README.md)** (Index & Taxonomy) | Onboarding & architecture planning | Master map of 247 pinned repos across 9 categories, 5-tier license policy & setup |
| **[HB-01](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md)** (Front-Ends & Codecs) | After Chapters 2–3 | Mimi, S3, Qwen-TTS-12Hz, DualCodec, NeuCodec & vocoder axis bridges |
| **[HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md)** (Understanding & Generation) | After Chapters 4–8 | Qwen3-ASR/Omni, FunASR, CosyVoice 3, F5-TTS, SAM Audio & LTX-2 |
| **[HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md)** (Data, Training & RL) | After Chapters 10a & 11 | Emilia/YODAS curation, MinHash dedup, `ms-swift` ZeRO-2/3, MoE EP & GRPO/GSPO |
| **[HB-04](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md)** (Serving & Agents) | After Chapters 9–10, 12, 14 | `vLLM-Omni`, `SGLang-Omni`, `llama.cpp-omni`, Pipecat/LiveKit & `Gander` |
| **[HB-05](../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md)** (Asset & Exercise Map) | Full repo reproduction | Cross-index of 331 exercises, 102 deterministic WAVs, 143 figures & 88 reports |
| **[HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)** (SOTA & License Ledger) | After Chapter 13 & pre-launch | 2026-12 snapshot with 7 SOTA matrices, `L01–L25` traps & 247-repo license audit |
| **[HB-07](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)** (End-to-End Capstone) | Post-spine production sprint | **Workshop 1** (Sub-400 ms WebRTC Voice Agent + MCP) & **Workshop 2** (Bilingual Omni LoRA SFT + Serving) |

<a name="sec-20-1-2"></a>

### 20.1.2 Six Oral Gate-Promotion Self-Checks

Before moving to the next phase, test true comprehension with these six **oral gate-promotion checks** rather than counting pages read:

1. **Gate 1A → 1B check**: Without notes, explain why $16\ \mathrm{kHz}$ sampling folds a $10\ \mathrm{kHz}$ tone to $6\ \mathrm{kHz}$ and why `float16` logits above `11.1` require max subtraction.
2. **Gate 1B → 2a check**: Derive mentally why 32 layers, 8 KV heads, head dim 128 in FP16 use `128 KiB` per token, and why text-only 3D TMRoPE reduces to 1D RoPE.
3. **Gate 2a → 2b check**: Explain why skipping pre-shift rounding in 4D `[4,4,4,4]` FSQ kills 68.36% of codes, and why Mimi splits its semantic codebook parallel to acoustic RVQ.
4. **Gate 2b → Core Tasks check**: Sketch why 3-frame CTC paths `a ∅ a` and `a a` collapse differently, and compute a 2-step OT-CFM Euler endpoint for $w_{\mathrm{cfg}}=1$ vs. $w_{\mathrm{cfg}}=2$.
5. **Part II → Part III check**: Explain why optimizing WER alone causes flat drawling, why continual pre-training needs ~`50%` text replay (Chapter 10a), and why a full-duplex FSM requires both `WAIT` and `DUAL` states.
6. **Part III → Gate 3 & Capstone check**: Explain why single-stream H100 decoding uses under 0.5% of compute FLOPs, and why 6-bit quantization can raise translation chrF while severely hurting emotion accuracy.

---

<a name="sec-20-2"></a>

## 20.2 Speech, Audio, and Omni Field Landscape Map (2020–2026)

Speech and omni-modal AI sits at the intersection of signal processing, phonetics, computational linguistics, and machine learning. Each community follows different publication cycles, code conventions, and evaluation norms. This section maps key venues, benchmarks, seven-year milestones, licensing traps, and curated primary literature.

<a name="sec-20-2-1"></a>

### 20.2.1 Top Academic Conferences and Journals Navigation Map

| Venue / Journal | Community & Cadence | Core Book Topics Covered | What to Watch When Reading or Submitting |
|---|---|---|---|
| **ICASSP** (IEEE Int. Conf. on Acoustics, Speech & Signal Processing) | IEEE SPS flagship annual conference (spring; fall deadline) | Neural codecs (e.g., T-Mimi), streaming ASR/TTS, mic-array & AEC bridging, vocoder quantization, anti-spoofing/watermarks, clinical & bioacoustics | Strong emphasis on acoustic physics, low-latency causal bounds, and edge compute budgets; bellwether for front-end hardware deployment |
| **Interspeech** (ISCA Annual Conference) | World's largest dedicated speech conference (late summer; spring deadline) | Speech SSL, low-rate tokenizers, zero-shot cloning & prosody, emotion/paralinguistics, stuttering & clinical speech, full-duplex turn dynamics, diarization | Prioritizes phonetic precision, multilingual & tonal robustness, rigorous blind listening protocols, and real telephony/meeting acoustics |
| **ASRU / SLT** (IEEE Speech Recognition & Spoken Language Tech) | Alternating biennial IEEE workshops (winter) | Streaming transducers, LLM-ASR integration, simultaneous translation, web-scale speech pipelines (e.g., YODAS), speech understanding benchmarks | Deep focus on speech systems engineering, reproducible open-source toolkits, and authoritative challenge baselines |
| **NeurIPS / ICML / ICLR** (Core Machine Learning Conferences) | General AI & deep learning flagships (spring/summer/winter) | Omni foundation models, OT-CFM & few-step distillation, discrete diffusion, audio RL (GRPO/GSPO/DiffRO), AudioSAE interpretability, prompted separation | Drives paradigm shifts and mathematical breakthroughs; always audit acoustic claims against our Four Evaluation Red Lines |
| **ACL / EMNLP** (Computational Linguistics Flagships) | NLP & dialogue interaction hubs (summer/winter) | Spoken dialogue models (e.g., SyncLLM), VoiceBench & interactive arenas (e.g., *Mind the Gap!*), spoken reasoning, code-switching, agent tool calling | Excels at measuring linguistic reasoning, instruction following, Voice Tax gaps, open-ended dialogue, and long-context speech QA |
| **WASPAA / DCASE / ISMIR** (Audio Scenes, Events & Music) | Specialized broadband audio & MIR venues (fall/winter) | Spatial acoustics & FOA SELD, industrial anomaly detection (DCASE Task 2), SFX generation, full-song music generation & symbolic alignment (ISMIR) | Indispensable outside pure speech; anchors non-speech audio, 3D soundfield localization, and musical structure benchmarks |
| **IEEE/ACM TASLP / Speech Communication** | Premier archival audio & speech journals | Complete proofs, cross-generational system studies, long-term reproducibility, clinical confounding audits | Generous page limits and thorough derivations; ideal bedrock references when building deep mastery in a subfield |

<a name="sec-20-2-2"></a>

### 20.2.2 Authoritative Benchmarks and Evaluation Ecosystem (Apples-to-Apples Anchors)

The table below catalogs the field's standard evaluation suites as of late 2026. All **7 apples-to-apples SOTA matrices**, bias diagnostics, and license details reside in [Chapter 13](13_evaluation-benchmarks-selection.md) and Layer-2 Handbook [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md).

| Task Domain | Representative Benchmarks & Toolkits | Primary Metrics & Polarity | Mandatory Pitfall Guard (Red Line) |
|---|---|---|---|
| **Neural Codecs & Quality** | `Codec-SUPERB`, `VERSA`, LibriSpeech-test | PESQ-WB ($\uparrow$), STOI ($\uparrow$), UTMOS ($\uparrow$), dWER ($\downarrow$), SIM-o ($\uparrow$) | Pin codebook depth and bitrate (e.g., Mimi 6/8/16 levels); never mix `SIM-r` (Red Line 2) |
| **ASR & Speaker Tasks** | `Open ASR Leaderboard`, LibriSpeech, WenetSpeech, FLEURS, `MeetEval` | WER / CER ($\downarrow$), DER ($\downarrow$), cpWER / tcpWER ($\downarrow$), RTFx ($\uparrow$) | Lock identical text-normalization versions to avoid Whisper rule swings (`E19-15`) |
| **TTS & Voice Cloning** | `Seed-TTS-Eval` (en/zh/hard), `EmergentTTS-Eval`, `TTSDS2`, blind arenas | WER ($\downarrow$), SIM-o ($\uparrow$), Bradley-Terry Elo ($\uparrow$), TTFA ($\downarrow$) | Watch for UTMOS rank inversion at high fidelity (`E13-15`); never mix panels' raw MOS (Red Line 1) |
| **Audio Understanding & Long QA** | `MMAU`, `MMAU-Pro`, `MMAR`, Clotho, AudioCaps, IEMOCAP, `AudioMarathon`, `BLAB`, `VoiceGiraffe` | Accuracy ($\uparrow$), hour-scale long-audio QA ($\uparrow$), WA/UA ($\uparrow$) | Audit text shortcuts & Audio-CoT inverted scaling (Ch 7 §7.4); `VoiceGiraffe` targets hour-scale audio QA |
| **Music, SFX & AV Sync** | `MusicCaps`, `AudioSet`, `VGGSound`, `fadtk` | $\mathrm{FAD}_\infty$ ($\downarrow$), CLAPScore ($\uparrow$), DeSync ($\downarrow$), SI-SDRi ($\uparrow$) | Extrapolate $\mathrm{FAD}_\infty$ via $1/n$ with PSD-safe eigendecomposition (§21.3); separate 16k vs. 48k backbones |
| **Full-Duplex & Agents** | `Full-Duplex-Bench v1–v3`, `VoiceBench`, `VoiceAgentBench`, `CAVA`, `τ-Voice`, `Big-Bench Audio` | Pause/Smooth/Int TOR, BC Resumption ($\uparrow$), Tool JSON Acc ($\uparrow$) | Static offline scores correlate weakly with live duplex preference; verify JSON schema stability (Ch 10, 13) |
| **Omni Audio-Visual** | `OmniBench`, `WorldSense`, `Daily-Omni`, `Video-MME`, `OVO-Bench` | Cross-modal QA Acc ($\uparrow$), streaming online memory Acc ($\uparrow$) | Separate visual-shortcut items from genuine joint audio-visual reasoning questions |
| **Safety, Spoofing & Bio** | `ASVspoof 5`, `CodecFake+`, `PartialSpoof`, `JALMBench`, `SACRED-Bench`, `AudioSafetyBench`, `BEANS-Next`, `BirdSet`, DCASE | EER ($\downarrow$), Segment F1/tIoU ($\uparrow$), Attack Success Rate ($\downarrow$), Watermark BER ($\downarrow$) | Report frame/segment localization for partial spoofs rather than utterance EER; test codec re-encoding survival |

<a name="sec-20-2-3"></a>

### 20.2.3 Seven-Year Technical Evolution Timeline (2020–2026)

Across seven years, speech and audio modeling moved through four major paradigm shifts—from isolated front-end task models to unified continuous and discrete native omni-modal agents.

| Wave | Period | Core Paradigm Breakthrough | Representative Milestones & Papers |
|---|---|---|---|
| **Wave 1: SSL Representations & Weak-Supervision Scale** | `2020–2022` | Masked prediction and contrastive pre-training break labeled-data walls; 680k-hour weak supervision unifies multilingual ASR/translation | wav2vec 2.0, HuBERT, WavLM, BEATs, Whisper, EnCodec (birth of RVQ neural audio codecs) |
| **Wave 2: Discrete Audio LMs & Non-AR Flow Matching** | `2023–2024` | Audio tokenization unlocks zero-shot autoregressive speech/music LMs; straight-line OT-CFM replaces curved diffusion; cross-modal adapters flourish | VALL-E, AudioLM, MusicGen (delay patterns), DAC, SALMONN, Qwen2-Audio, SpeechTokenizer, F5-TTS, Matcha-TTS, Emilia pipeline |
| **Wave 3: Native Full-Duplex & Thinker–Talker Decoupling** | `2024.05–2025` | End-to-end full-duplex crosses the 300 ms conversational barrier; Thinker–Talker and 3D TMRoPE become standard; low-rate semantic-acoustic codecs mature | GPT-4o, Moshi & Mimi (12.5 Hz Split-RVQ), SyncLLM, GLM-4-Voice, CosyVoice 2, Qwen2.5-Omni, Phi-4-Multimodal, Kimi-Audio, Audio Flamingo 3, SAM Audio, Qwen3-Omni (30B-A3B + Code2Wav + GSPO) |
| **Wave 4: Ultra-Low-Rate Tokens, Audio RL, Tokenizer-Free LMs & Dual-Brain Agents** | `2025.11–2026.12` | 6.25–12.5 Hz causal codecs and 100M-hour scale unlock audio ICL; audio RL fixes inverted scaling & duplex timing; continuous latent & discrete diffusion LMs mature alongside dual-brain agents and heterogeneous quantization | Step-Audio-R1 (MGRD), MiMo-Audio, Qwen-TTS-12Hz, ZipCodec, PersonaPlex-7B, MiniCPM-o 4.5 (1 Hz TDM), Qwen3.5/3.8-Omni, Gemma 4, T-Mimi, vLLM-Omni / VoxServe, VibeVoice / VoxCPM2 / DIFFA-2, Gander (dual-brain fencing), DuplexPO, AudioSAE, `gpt-live-1.1`, `gemini-4-live` |

<a name="sec-20-2-4"></a>

### 20.2.4 Five-Tier Open-Source License Policy and Commercial API Compliance Pointer

Checking only a GitHub root `LICENSE` badge risks severe commercial launch blockers. Instead of duplicating a second license matrix here, this monograph maintains one authoritative **five-tier open-source policy** (`permissive`, `weak_copyleft`, **`strong_copyleft` such as `GPL-3.0`**, `non_commercial`, and `custom_commercial_terms`) paired with four-layer code/weight/data/dependency auditing and commercial API sunset/watermarking compliance (EU AI Act Art. 50, China GB 45438-2025) across **247 pinned repositories in 9 categories** (`SOURCES.lock.json`) and **25 license traps (`L01–L25`)**. Consult **[Chapter 13 §13.5.2](13_evaluation-benchmarks-selection.md#sec-13-5-2)** and **[HB-06 §3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)** directly for every pre-launch clearance review.

<a name="sec-20-2-5"></a>

### 20.2.5 Curated Primary Reading List (Stratified Across Seven Pillars)

For Track C researchers and graduate students, reading every daily preprint indiscriminately yields diminishing returns. Master these 36 verified landmark papers across seven pillars first alongside the matching book chapters and pure-NumPy kernels:

| Topic Pillar | Essential Primary Papers & Verified arXiv IDs | Chapters | Core Technical Focus |
|---|---|---|---|
| **Front-Ends & SSL** | wav2vec 2.0 (`2006.11477`), HuBERT (`2106.07447`), WavLM (`2110.13900`) | Ch 2 | Iterative pseudo-labels, masked acoustic modeling, and denoising speaker-disentangled SSL |
| **Codecs & Quantization** | FSQ (`2309.15505`), Mimi/Moshi (`2410.00037`), SimVQ (`2411.02038`), Qwen-TTS-12Hz (`2601.15621`), ZipCodec (`2609.11642`) | Ch 3 | Pre-shifted even FSQ, Split-RVQ semantic distillation, and 6.25–12.5 Hz causal compression bounds |
| **Omni Backbones** | Qwen2.5-Omni (`2503.20215`), Phi-4-Multimodal (`2503.01743`), Qwen3-Omni (`2509.17765`), MiMo-Audio (`2512.23808`), Qwen3.5-Omni (`2604.15804`) | Ch 4 | Thinker–Talker decoupling, 3D TMRoPE clocks, MoLoRA, Patch-ICL, and 3:1 hybrid attention |
| **ASR, TTS & Generation** | CosyVoice 3 (`2505.17589`), Hibiki-Zero (`2602.11072`), Audio Flamingo 3 (`2507.08128`), Step-Audio-R1 (`2511.15848`), Meta SAM Audio (`2512.18099`), AudioSAE (`2602.05027`), LTX-2 (`2601.03233`) | Ch 5–8 | Alignment-free S2ST, MGRD against inverted scaling, dual-prompt separation, audio SAEs, and joint AV diffusion |
| **Full-Duplex & Agents** | SyncLLM (`2409.15594`), SALMONN-omni (`2505.17060`), PersonaPlex-7B (`2602.06053`), Full-Duplex L0–L3 Survey (`2606.19453`), Gander (`2609.08977`) | Ch 9–10 | 440 Hz prefill KV pinning, five-state interaction ontology, and dual-brain generation fencing |
| **Data, Audio RL & Serving** | YODAS (`2406.00899`), DiffRO (`2507.05911`), GSPO (`2507.18071`), T-Mimi (`2601.20094`), VoxServe (`2602.00269`), DuplexPO (`2607.07148`), Quantization Paralinguistic Degradation Study (`2609.26823`) | Ch 10a, 11–12 | Web-scale curation & dedup, Gumbel-Softmax token gradients, MoE GSPO stability, SM partitioning, and quantization bounds |
| **Evaluation & Frontiers** | SELM (`2312.09747`), *Mind the Gap!* (`2502.15919`), AudioSafetyBench (`2604.08867`), Redwing (`2609.33774`), BEANS-Next (`2610.10663`) | Ch 13–18 | Interactive arena bias, generative SE bridging, token-intrinsic watermarks, and multi-taxa bioacoustic evaluation |

When studying these papers, follow a three-step habit: align notation and tensor axes with Appendix A first, audit every table against Chapter 13's Four Red Lines second, and test a minimal toy case against our pure-NumPy kernels third. Within half an hour, you can strip away marketing framing and isolate the genuine rate, latency, information, or optimization contribution.

---

<a name="sec-20-3"></a>

## 20.3 Six-Layer End-to-End Voice & Omni Fault Triage Tree (Symptom → Root Cause → Probe → Fix)

When a live voice agent suddenly sounds muffled, interrupts itself every second, stalls past 1.5 s, returns stale tool data, or spikes 5× in API cost, tuning LLM temperature or rewriting prompts almost never fixes the underlying bug.

A voice stack is a strictly causal physical pipeline. Distortion injected at Layer 1—such as a bypassed browser AEC reference or a Bluetooth narrowband link—propagates downstream disguised as "VAD false barge-in," "ASR deletions," "emotion collapse," or "LLM hallucination."

![Figure 141: Six-layer end-to-end voice and omni-modal agent fault attribution topology tree](../figures_en/fig141_concept_six_layer_triage_map.png)

When consulting **Figure 141**, follow the discipline of **top-down isolation along physical boundaries, with bottom-up severity adjudication favoring upstream physics**. First eliminate Layer 1 hardware and transport damage using dual-channel stereo captures (`Ch0=User`, `Ch1=Agent`) and bandwidth probes. Then audit Layer 2 codec/vocoder fidelity, Layer 3 backbone clocks and KV memory, Layer 4 alignment/RL pathologies, Layer 5 duplex FSM and rollback coherence, and finally Layer 6 serving roofline, heterogeneous quantization, and billing curves.

<a name="sec-20-3-1"></a>

### 20.3.1 Core Quantitative Triage Equations

When automating on-call alerts (mirroring [`cascade_triage.py`](../codes/chapters/appendix_b/core/cascade_triage.py)), the eight equations below define the exact mathematical thresholds isolating all six fault layers:

1. **Layer 1 echo self-trigger criterion and high-frequency fricative retention ratio**: Given loudspeaker power $P_{\mathrm{ref}}$, Echo Return Loss Enhancement $\mathrm{ERLE}_{\mathrm{dB}}$, and uplink VAD threshold $\theta_{\mathrm{vad}}$, self-interruption loops ignite whenever residual echo crosses $\theta_{\mathrm{vad}}$. Across the fricative band $[f_1, f_2] = [4.0, 7.5]\ \mathrm{kHz}$, channel cutoff $f_c$ yields retained energy ratio $\eta_{\mathrm{fric}}(f_c)$:

$$P_{\mathrm{echo}} = P_{\mathrm{ref}}\,10^{-\mathrm{ERLE}_{\mathrm{dB}}/10} \ge \theta_{\mathrm{vad}}, \qquad \eta_{\mathrm{fric}}(f_c) = \frac{\sum_{f_k \in [f_1, f_2],\, f_k \le f_c} |X[k]|^2}{\sum_{f_k \in [f_1, f_2]} |X[k]|^2} \tag{20-1}$$

2. **Layer 2 tonal pitch RMSE in cents and chunk-boundary click level**: Human pitch perception follows a logarithmic cent scale ($1200\ \mathrm{cents} = 1\ \mathrm{octave}$), while streaming boundary clicks are quantified by the adjacent-sample first difference:

$$\mathrm{RMSE}_{\mathrm{cents}} = \sqrt{\frac{1}{N}\sum_{t=1}^{N}\left(1200\log_2\frac{\hat{f}_0[t]}{f_0[t]}\right)^2}, \qquad \mathrm{Click}_{\mathrm{dB}} = 20\log_{10}\!\big\lvert y[M] - y[M-1]\big\rvert \tag{20-2}$$

3. **Layer 3 3D TMRoPE integer-truncation clock drift and cross-book AV sync convention**: Flooring 2 fps video ($500\ \mathrm{ms}$/frame) onto a $40\ \mathrm{ms}$ clock grid (exact spacing $12.5$ ticks/frame) as $12$ ticks/frame ($480\ \mathrm{ms}$) accumulates linear AV skew that rapidly breaches the tight ITU-R BT.1359 / EBU R37 lip-sync window:

$$\Delta t_{\mathrm{skew}}(k) = \big\lvert k\cdot 500 - k\cdot \lfloor 500 / 40 \rfloor \cdot 40 \big\rvert = 20\,k\ \mathrm{ms} \tag{20-3}$$

   > **Unified ITU-R BT.1359 vs. EBU R37 Sign Convention**: [Chapter 8 §8.3](08_music-sfx-av-generation.md#sec-8-3) Eq. `(8-12)` uses **audio-lag relative to video** $\Delta_{\mathrm{AV}} = t_{\mathrm{aud}} - t_{\mathrm{vid}}$ (detectability $[-45, +125]\ \mathrm{ms}$, tight $[-40, +60]\ \mathrm{ms}$), whereas [Chapter 17 §17.2.1](17_embodied-av-avatars-gui-agents.md#sec-17-2-1) Eq. `(17-4)` and this appendix use **ITU-R BT.1359 / EBU R37 audio-lead** $\Delta_{\mathrm{sync}} = t_{\mathrm{vid}} - t_{\mathrm{aud}} = -\Delta_{\mathrm{AV}}$ (detectability $[-125, +45]\ \mathrm{ms}$, tight avatar window $[-60, +40]\ \mathrm{ms}$). Both sign conventions encode the exact same asymmetric physical tolerance window (stricter when audio leads video).

4. **Layer 4 GRPO zero-variance collapse probability and Audio-CoT attention dilution**: For binary pass rate $p$ and group size $G$, and for $N_{\mathrm{aud}}$ audio tokens competing against a verbose text chain of length $L_{\mathrm{cot}}$:

$$P_{\mathrm{collapse}}(p, G) = p^G + (1 - p)^G, \qquad \alpha_{\mathrm{aud}}(L_{\mathrm{cot}}) = \frac{N_{\mathrm{aud}}}{N_{\mathrm{aud}} + L_{\mathrm{cot}}} \tag{20-4}$$

5. **Layer 5 faster-than-real-time phantom token ratio and generation-fencing admission**: When streaming TTS generates ahead at $\mathrm{RTF}_{\mathrm{tts}} < 1$ and the user interrupts at wall-clock time $t_{\mathrm{barge}}$, unplayed phantom history reaches $1 - \mathrm{RTF}_{\mathrm{tts}}$. An async tool callback $(j, r, b_{\mathrm{fork}})$ is admitted only if the task is not cancelled and it is either a read-only fork or matches active ledger generation $g_j$ (matching Chapter 10 Eq. `(10-2)`):

$$\begin{aligned}
\rho_{\mathrm{phantom}} &= \frac{t_{\mathrm{barge}} / \mathrm{RTF}_{\mathrm{tts}} - t_{\mathrm{barge}}}{t_{\mathrm{barge}} / \mathrm{RTF}_{\mathrm{tts}}} = 1 - \mathrm{RTF}_{\mathrm{tts}}, \\
\mathrm{Accept}(e) &\iff \bigl(\sigma_j \neq \mathrm{cancelled}\bigr) \land \Bigl(\bigl(b_{\mathrm{fork}} = 1\bigr) \lor \bigl(r = g_j\bigr)\Bigr)
\end{aligned} \tag{20-5}$$

6. **Layer 5 serial multi-stage V2V tail-latency variance decomposition**: For independent serial stages $L_{\mathrm{V2V}} = \sum_{m=1}^{M} L_m$, total median exceeds the sum of stage medians under right-skewed tails, whereas stage variance shares add cleanly:

$$\operatorname{Var}(L_{\mathrm{V2V}}) = \sum_{m=1}^{M}\operatorname{Var}(L_m), \qquad s_m^{\mathrm{var}} = \frac{\operatorname{Var}(L_m)}{\operatorname{Var}(L_{\mathrm{V2V}})} \tag{20-6}$$

7. **Layer 6 $O(K^2)$ quadratic billing law under multi-turn prefix-cache misses**: Over $K$ turns adding $\Delta N$ audio input tokens per turn at fresh price $p_{\mathrm{in}}$ vs. cached price $p_{\mathrm{cache}} \ll p_{\mathrm{in}}$, breaking prefix caching blows billed input from linear $K\Delta N$ to quadratic $\frac{1}{2}K(K+1)\Delta N$:

$$\begin{aligned}
C_{\mathrm{miss}} &= \frac{K(K+1)}{2}\,\Delta N\, p_{\mathrm{in}} + K\, N_{\mathrm{out}}\, p_{\mathrm{out}}, \\
C_{\mathrm{hit}} &= K\,\Delta N\, p_{\mathrm{in}} + \frac{K(K-1)}{2}\,\Delta N\, p_{\mathrm{cache}} + K\, N_{\mathrm{out}}\, p_{\mathrm{out}}
\end{aligned} \tag{20-7}$$

8. **Layer 6 monthly breakeven call volume between commercial APIs and self-hosted GPUs**: With API rate $c_{\mathrm{api}}$, self-hosted marginal compute $c_{\mathrm{self}}$, and monthly fixed cluster + MLOps cost $F_{\mathrm{mo}}$, self-hosting wins strictly above:

$$M^* = \frac{F_{\mathrm{mo}}}{c_{\mathrm{api}} - c_{\mathrm{self}}}\quad (\mathrm{min/month}) \tag{20-8}$$

![Figure 84: Six-layer voice agent fault attribution latency budgets and variance decomposition comparison](../figures_en/fig84_appb_fault_triage_latency_budget.png)

Inspecting **Figure 84** against `cascade_triage.py` (`E20-10`) clarifies why cascaded pipelines ($p95 = 1{,}297.0\ \mathrm{ms}$) trail native full-duplex ($p95 = 363.3\ \mathrm{ms}$, which eliminates explicit silence-VAD wait). Cascaded variance concentrates in LLM first-token and chunking (`46.88%`) plus silence-VAD waiting (`35.63%`), while network accounts for just `1.85%`—so trimming 10 ms off network hops barely moves $p95$.

To keep Voice-to-Voice (V2V) latency figures strictly consistent across chapters, the table below maps all **three canonical V2V benchmark scenarios** used in this book (harmonized with [Overview](00_overview.md) and [Chapter 10](10_voice-agent-engineering.md)):

| Canonical V2V Scenario | Home Chapters & Experiments | Reference Latency Figures | Modeling Assumptions & Engineering Scope |
|---|---|---|---|
| **Scenario 1: 5-Stage Didactic Sum** | [Quickstart](00a_quickstart.md), [Ch 1](01_problem-definition.md) | Cascaded **`1,150 ms`** vs. Full-Duplex **`320 ms`** | Static 5-stage sum with zero streaming overlap; builds intuition for architectural gaps |
| **Scenario 2: 8-Hop Production Median** | [Ch 10](10_voice-agent-engineering.md) `E10-01/02` | Median **`785.0 ms`** (`p95 = 927.6 ms`) | Full 8-hop production path subtracting concurrent streaming overlap $\Delta_{\mathrm{ovl}}$ |
| **Scenario 3: Heavy-Tail Triage Regime** | Appendix B `E20-10`, `cascade_triage.py` | Cascaded median **`1,001.8 ms`** (**`p95 = 1,297.0 ms`**) vs. S2S **`363.3 ms`** | Log-normal heavy-tail network & queueing jitter for stage-variance triage |

<a name="sec-20-3-2"></a>

### 20.3.2 Master Six-Layer Voice and Omni Triage Table (24 High-Frequency Production Faults)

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
| Swapping in an external pretrained audio encoder collapses both clean ASR and event classification | Mixing HTK vs. Slaney Mel scales, or using an overly tiny log floor $\varepsilon$ that skews CMVN | Run `E19-02`/`E19-03` frame-level MAE checks and verify low-frequency $F_1$ peak bin index | Lock Mel scale, area normalization flag, and `max(E, 1e-5)` floor strictly to upstream checkpoint configs |
| Synthesized or reconstructed Mandarin/Cantonese sounds clear yet monotonic, confusing lexical tones | Ultra-low-rate single-codebook semantic bottleneck flattens pitch $f_0$ contours | Run four-tone Mandarin probe and measure $\mathrm{RMSE}_{\mathrm{cents}}$ ($>200\ \mathrm{cents}$ signals collapse) | Add acoustic RVQ depth, adopt Split-RVQ (e.g., Mimi), or inject explicit tone/$f_0$ conditioning tokens (Ch 18) |
| Streaming playback emits rhythmic "clicks" every 80 ms | Stateless chunk-by-chunk vocoder synthesis stitched raw with phase discontinuities at edges | Measure boundary first-difference $\mathrm{Click}_{\mathrm{dB}}$ (raw stitching exceeds $0\ \mathrm{dB}$) | Maintain causal convolution ring-buffer states across chunks and apply $10\text{–}20\ \mathrm{ms}$ complementary Hann OLA cross-fades |
| Neural codec quality stalls mid-training with metallic high-frequency ringing | VQ codebook collapse ($>60\%$ dead codes), unshifted even FSQ, or transposed-conv kernel/stride mismatch | Track active codebook utilization (`E19-04`) and periodic high-frequency spectral spikes | Enable EMA dead-code resets, Rotation Trick, or pre-shifted FSQ; set upsampling kernel widths to integer multiples of stride |

#### Layer 3: Omni LM Backbone, Multi-Stream Scheduling, KV Cache & TMRoPE

| Observable Production Symptom | True Root Cause | Lowest-Cost Probe | Engineering Fix |
|---|---|---|---|
| After 3 seconds of live AV dialogue, lip sync and visual commentary drift away from current frames | 3D TMRoPE floor truncation drift (e.g., 2 fps floored to 12 ticks instead of rounding 12.5 ticks) | Measure AV clock skew $\Delta t_{\mathrm{skew}}$ over 5+ s against the `[-60, +40] ms` ITU-R BT.1359 window | Map coordinates via exact rounding `round(t_ms / 40)` on a shared wall clock and assert timestamp monotonicity |
| Calls running 10–15 minutes suddenly slow down, lose coherence, or hit GPU OOM | 50 Hz dual-stream KV cache explosion ($>5\ \mathrm{GiB}$ at 15 min) or sliding-window eviction missing RoPE suffix shift | Audit multi-stream KV-cache bytes and relative-lag dot-product invariance across eviction (`E20-06`) | Adopt 12.5 Hz low-rate codecs + FP8 KV; apply RoPE suffix position shift (`seq_add`) immediately after eviction |
| Connecting Mimi codec to a custom multi-stream LM outputs pure unintelligible noise | Silent `(B, Q, T)` vs. `(B, T, Q)` scrambling via `reshape`, or misaligned delay-pattern offsets | Run deterministic single-frame sinusoidal codebook loopback (`E19-05`) and verify SNR | Enforce `np.swapaxes(codes, 1, 2)` everywhere and assert codebook vs. time axes at module boundaries |
| Edge or custom serving engine loads 32k long-context audio weights yet fails long-range recall | Inference engine defaults to legacy $\theta_{\mathrm{base}}=10^4$ instead of trained $10^6$, or uses `tile` in GQA | Run `E19-13` long-lag RoPE check and `E19-14` GQA head-grouping unit test | Parse `rope_theta` directly from model config and replace `tile` with `repeat` for KV head expansion |

#### Layer 4: Pre-Training Forgetting, Audio Alignment, RL & Hallucination Pathologies

| Observable Production Symptom | True Root Cause | Lowest-Cost Probe | Engineering Fix |
|---|---|---|---|
| Speech-adapted LLM transcribes cleanly yet drops tens of points on spoken math vs. identical text prompts | Catastrophic forgetting from missing text replay plus Voice Tax representation mismatch | Compare accuracy on matched text vs. spoken prompts and monitor text perplexity drift | Mix ~50% text replay during continual pre-training, freeze text weights via MoLoRA, or decouple Thinker–Talker |
| Enabling longer chain-of-thought on audio QA lowers MMAU/MMAR accuracy as reasoning lengthens | Audio-CoT inverted scaling: text-proxy reasoning dilutes deep-layer attention away from audio tokens | Measure audio-token attention share $\alpha_{\mathrm{aud}}$ vs. CoT length and run causal activation patching (Ch 7) | Cap redundant thinking tokens and apply Modality-Grounded Reasoning Distillation (MGRD) filtering for acoustic grounding |
| Online audio GRPO stalls for thousands of steps, or sparse MoE policies explode | Extreme prompt pass rates trigger binary zero-variance collapse ($66.3\%$ at $p=0.95$), or MoE routing spikes token ratios | Log per-batch zero-variance group fraction, max token ratio spike, and clipping rate | Filter prompt difficulty ($0.15 < p < 0.85$) and use continuous rewards; switch sparse MoE to sequence-level GSPO ($\varepsilon \approx 3\times 10^{-4}$) |
| Post-RL TTS achieves stellar offline ASR WER while listeners complain of robotic, monotonous drawling | Single-metric WER reward hacking (Goodhart's Law): policy stretches syllables and flattens prosody to please frozen ASR | Plot WER alongside blind MOS / SER accuracy across RL steps to spot scissor divergence (`E20-08`) | Combine prosody, speaker, and emotion rewards and tighten KL regularization against $\pi_{\mathrm{ref}}$ |

#### Layer 5: Full-Duplex FSM, Barge-In Rollback, Async Tools & Real-Time Transport

| Observable Production Symptom | True Root Cause | Lowest-Cost Probe | Engineering Fix |
|---|---|---|---|
| Agent interrupts 300 ms thinking pauses, or halts completely whenever user says "uh-huh" | Energy-only binary VAD FSM lacking `WAIT` hesitation buffering and `DUAL` backchannel observation | Measure `Pause TOR`, `BC False Interruption Rate`, and pause-duration histograms | Upgrade to 5-state duplex FSM with semantic EOT (e.g., Smart-Turn) and $K_{\mathrm{int}}\ge 2$ consecutive high-intent frames |
| After user interrupts, agent insists "I already read clause three," contradicting what user heard | Faster-than-real-time TTS (`RTF=0.15`) leaves `85%` unplayed phantom text inside server dialogue history | Compare server transcript length with client playback-stop timestamp to compute $\rho_{\mathrm{phantom}}$ | Truncate assistant history strictly at client played-ms on barge-in (`conversation.item.truncate`) and flush playback queue |
| User says "switch to Wednesday nonstop," yet 3 seconds later agent reads the obsolete Tuesday result | Unfenced slow async tool callbacks inject stale responses into the active foreground conversation | Audit concurrent tool callback request sequence IDs against latest user intent revision timestamps | Enforce `TaskLedger` execution-generation fencing: atomically bump $g_j\leftarrow g_j+1$ on goal change and drop callbacks with $r \ne g_j$ |
| Individual stage averages look fast, yet users feel 1.3+ s awkward freezes every few turns | Right-skewed tails compound across 5 serial stages at $p95/p99$, plus missing PLC triggers ASR retries | Run dual-channel edge OTel tracing and apply Eq. `(20-6)` stage variance decomposition | Target top-two variance contributors (usually LLM chunking & VAD silence) via semantic EOT, speculative pre-gen, or native S2S |

#### Layer 6: Streaming Serving, Heterogeneous Quantization, Edge & Unit Economics

| Observable Production Symptom | True Root Cause | Lowest-Cost Probe | Engineering Fix |
|---|---|---|---|
| Offline benchmark claims `RTF = 0.31`, yet live continuous streams build unstoppable lag until timeout | Offline RTF divided by overlapping window rather than hop (`E19-08`), or decode hits HBM bandwidth wall | Recompute hop-normalized $\mathrm{RTF}_{\mathrm{hop}}$ and inspect GPU HBM utilization plus CUDA Graph status | Deploy disaggregated Thinker–Talker serving, SM partitioning, CUDA Graphs, FP8 weights, and 12.5 Hz low-rate codecs |
| Uniform 6-bit/4-bit quantization improves translation chrF yet craters support emotion accuracy and adds buzz | Violates heterogeneous quantization law: LLM enters Lexical Blindspot while final vocoder layers hit INT4 harmonic cliff | Run mandatory SER and 4–7 kHz fricative probes (Red Line 4) and inspect per-layer Hessian traces | Apply heterogeneous precision: FP8/W4 for LLM, FP16/W4A8 for audio encoder, and strict FP16/FP32 on final vocoder layers & head |
| Commercial Realtime API bills for long calls run 5–6× higher than single-turn estimates | Injecting live timestamps or mutating tool schemas every turn breaks prefix caching, causing $O(K^2)$ billing | Audit `cached_tokens` hit rates and per-turn billed input growth curves in API responses | Freeze static system prefixes, push dynamic state to the tail, compact history, or evaluate self-hosting breakeven |
| Buying multi-H100 clusters based on API list prices ends up costing more after six months | Ignoring fixed GPU depreciation and dedicated MLOps staffing when monthly traffic sits below breakeven $M^*$ | Plug fully loaded fixed costs into Eq. `(20-8)` to compute true $M^*$ (typically 280k–1.07M min/mo) | Use cascaded or cache-friendly APIs at low/mid volume; migrate to FP8 disaggregated `vLLM-Omni / VoxServe` past $M^*$ |

<a name="sec-20-3-3"></a>

### 20.3.3 Four-Step On-Call Triage Protocol and Upstream-Physics-First Rule

During live incidents, five or six correlated alerts often fire at once. When client AEC fails, dashboards simultaneously flash low ERLE, 4× higher interruption rates, ASR transcribing the agent's own speech, and nonstop context rollbacks. Without causal ordering, teams can burn days tuning Layer 5 thresholds with zero effect.

Follow this **four-step isolation protocol**, which mirrors the fault-attribution rule engine inside [`cascade_triage.py`](../codes/chapters/appendix_b/core/cascade_triage.py):

1. **Step 1: Dual-Channel Stereo & Spectral Forensics (Isolate Layer 1)**. Capture 30 s of raw stereo audio at the edge media gateway (`Left=User uplink`, `Right=Agent downlink`) and compute cross-correlated $\mathrm{ERLE}_{\mathrm{dB}}$ plus effective spectral cutoff. Whenever $\mathrm{ERLE}_{\mathrm{dB}} < 10\ \mathrm{dB}$ or effective bandwidth $\le 4\ \mathrm{kHz}$, freeze downstream tuning and fix client routing or narrowband degradation first.
2. **Step 2: Minimal Loopback Probes for Codecs & Tensor Boundaries (Isolate Layers 2–3)**. Bypass the LLM and business tools; inject standard sine sweeps, four-tone Mandarin probes, and chunk-boundary test clips directly into front-ends, codecs, and vocoders. Audit Log-Mel MAE, tonal $\mathrm{RMSE}_{\mathrm{cents}}$, boundary $\mathrm{Click}_{\mathrm{dB}}$, axis-swap loopback SNR, and sliding-window RoPE shift invariance.
3. **Step 3: End-to-End OTel Span & TaskLedger Audit (Isolate Layers 4–5)**. Pull the OpenTelemetry waterfall for a failing session, decompose variance across `VAD → ASR → LLM → TTS → Net`, compare client playback stop timestamps against server truncation offsets ($\rho_{\mathrm{phantom}}$), and verify whether async callback generations $r$ match active `TaskLedger` $g_j$.
4. **Step 4: Roofline, Paralinguistic Probes & Billing Audit (Isolate Layer 6)**. Recompute measured $\mathrm{RTF}_{\mathrm{hop}}$ using new hop duration and verify HBM concurrency ceiling $C_{\max}$. Gate every quantized checkpoint with SER and 4–7 kHz fricative probes, and audit monthly `cached_tokens` hit rates to stop quadratic billing drift early.

Inside [`cascade_triage.py`](../codes/chapters/appendix_b/core/cascade_triage.py), these four steps are encoded as strict hierarchical priority rules: Layer 1 physical breaks strictly dominate downstream Layers 2–6 regardless of downstream severity scores, and lip-sync checks enforce the exact asymmetric ITU-R BT.1359 / EBU R37 bounds (`> +40 ms` audio lead or `< -60 ms` audio lag). Across 12 canonical fault snapshots spanning all six layers (two per layer), the engine achieves **`12 / 12` (`100.0%`) exact attribution** and cleanly reports a healthy no-fault state under nominal telemetry.

---

<a name="sec-20-4"></a>

## 20.4 Twelve Cross-Chapter Diagnostic Exercises and Capstone Blueprints (E20-01–E20-12)

This section presents 12 cross-chapter engineering diagnostics spanning Chapters 0–18 (two per triage layer). Each distills a real production incident into an analytical back-of-the-envelope calculation verified deterministically by [`verify_appendix_b.py`](../codes/chapters/appendix_b/verify_appendix_b.py), followed by three end-to-end capstone specifications linking Layer-1 zero-GPU kernels to Layer-2 GPU stacks.

All 12 cross-chapter diagnostics are grouped into two tiers by triage layer—master physical client, codec, and backbone diagnostics first, then tackle alignment, full-duplex concurrency, and unit economics:

| Exercise Tier | IDs | Prerequisites & Core Scope |
|---|---|---|
| **Core & Foundational Exercises** | `E20-01`–`E20-06` | Triage Layers 1–3 (Ch 3–5, 10, 12, 14, 17–18): AEC bypass, narrowband fricatives, tonal collapse, vocoder OLA clicks, TMRoPE drift, and sliding-window KV/RoPE |
| **★ Advanced & Frontier Exercises** | `E20-07`–`E20-12` | Triage Layers 4–6 (Ch 6–7, 9–13): GRPO collapse & CoT dilution, reward hacking, phantom rollback fencing, tail-latency variance, H100 hetero quant, and $O(K^2)$ billing |

<a name="sec-20-4-1"></a>

### 20.4.1 Layer 1–Layer 3 Cross-Chapter Diagnostics (E20-01–E20-06)

<a id="e20-01"></a>

#### E20-01: Layer 1 · Client AEC Bypass Self-Interruption and Upstream-First Attribution

A full-duplex voice client plays downlink speech at reference power $P_{\mathrm{ref}} = 1.0$ ($0\ \mathrm{dB}$) with an uplink VAD trigger threshold $\theta_{\mathrm{vad}} = 0.05$ ($-13\ \mathrm{dB}$). Using Eq. `(20-1)`, compute residual echo power $P_{\mathrm{echo}}$ and VAD status under healthy AEC ($\mathrm{ERLE} = 24\ \mathrm{dB}$) versus browser AEC bypass ($\mathrm{ERLE} = 3\ \mathrm{dB}$). If telemetry also reports $60\%$ backchannel false interruptions, which layer owns root cause?

**Reference Answer**: Substituting both ERLE figures into Eq. `(20-1)` ($P_{\mathrm{echo}} = P_{\mathrm{ref}}\,10^{-\mathrm{ERLE}_{\mathrm{dB}}/10}$) gives:

- **Healthy AEC** ($24\ \mathrm{dB}$): $P_{\mathrm{echo}} = 10^{-2.4} \approx 0.003981 < 0.05$, keeping residual echo more than $12\times$ below threshold with zero false VAD triggers.
- **AEC bypass fault** ($3\ \mathrm{dB}$): $P_{\mathrm{echo}} = 10^{-0.3} \approx 0.501187 > 0.05$, exceeding threshold by over $10\times$ and triggering nonstop self-interruption.

Even when Layer 5 flashes a simultaneous $60\%$ backchannel false-interruption alert, upstream-physics priority pins root cause strictly to `L1_ACOUSTIC_CLIENT / AEC_REFERENCE_BYPASS`. Always audit raw stereo ERLE before tuning downstream barge-in state machines.

<a id="e20-02"></a>

#### E20-02: Layer 1 · Bluetooth HFP and PSTN 3.4 kHz Fricative Energy Wall

Synthesize $24\ \mathrm{kHz}$ composite speech combining $400 / 1{,}200\ \mathrm{Hz}$ vowel formants and $5{,}200 / 6{,}400\ \mathrm{Hz}$ unvoiced fricative peaks. Using Eq. `(20-1)`, compute $4.0\text{–}7.5\ \mathrm{kHz}$ fricative energy retention $\eta_{\mathrm{fric}}$ across three client transports: fullband WebRTC ($24\ \mathrm{kHz}$), wideband Bluetooth mSBC ($16\ \mathrm{kHz}$), and narrowband Bluetooth HFP / PSTN G.711 ($3.4\ \mathrm{kHz}$ low-pass cutoff).

**Reference Answer**: Evaluating the $4.0\text{–}7.5\ \mathrm{kHz}$ fricative band across each link's passband reveals an abrupt physical cliff:

| Client Audio Transport | Effective Bandwidth | $4.0\text{–}7.5\ \mathrm{kHz}$ Retention | Perceptual & ASR Impact |
|---|---|---|---|
| Fullband WebRTC ($24\ \mathrm{kHz}$) | $12.0\ \mathrm{kHz}$ | $100.00\%$ | Full unvoiced fricative fidelity |
| Wideband mSBC ($16\ \mathrm{kHz}$) | $7.0\text{–}8.0\ \mathrm{kHz}$ | $99.94\%$ | Nearly lossless consonant energy |
| Narrowband HFP / PSTN ($8\ \mathrm{kHz}$) | $3.4\ \mathrm{kHz}$ | $0.00\%$ | Complete erasure of `/s, f, sh/` cues |

Because the $3.4\ \mathrm{kHz}$ cutoff sits strictly below $4.0\ \mathrm{kHz}$, narrowband telephony strips $100\%$ of high-frequency fricative energy ($\eta_{\mathrm{fric}} = 0.00\%$). The triage engine automatically flags `L1_ACOUSTIC_CLIENT / HFP_OR_PSTN_NARROWBAND`; always inspect spectrogram cutoff before blaming ASR weights for consonant confusions.

<a id="e20-03"></a>

#### E20-03: Layer 2 · Ultra-Low-Rate Single-Codebook Tonal $f_0$ Collapse

Simulate canonical Mandarin Tone 1 (55), Tone 2 (35), Tone 3 (214), and Tone 4 (51) contours spanning $100\text{–}250\ \mathrm{Hz}$. Compare a 1-codebook semantic bottleneck (pulling pitch toward the $185\ \mathrm{Hz}$ speaker mean) against an acoustic Split-RVQ codec using Eq. `(20-2)` for pitch $\mathrm{RMSE}_{\mathrm{cents}}$, error ratio, nearest-template self-matches, and attributed fault code.

**Reference Answer**: Auditing pitch reconstruction in logarithmic cents ($1{,}200$ cents per octave, Eq. `(20-2)`) exposes severe tonal loss under single-codebook compression:

| Codec Architecture | Pitch $\mathrm{RMSE}_{\mathrm{cents}}$ | Error Multiplier | Four-Tone Self-Match |
|---|---|---|---|
| 1-codebook semantic bottleneck | $357.96\ \mathrm{cents}$ | $16.80\times$ | $2 / 4$ (severe confusion) |
| Split-RVQ acoustic codec | $21.31\ \mathrm{cents}$ | $1.00\times$ | $4 / 4$ (clean separation) |

A $357.96\ \mathrm{cents}$ error spans nearly $3.6$ semitones, collapsing half the four-tone templates into wrong neighbors. Split-RVQ shrinks error by $16.80\times$ to $21.31\ \mathrm{cents}$ ($\sim 0.2$ semitones). Triage raises `L2_FRONTEND_CODEC_VOCODER / CODEC_TONAL_F0_COLLAPSE`, confirming tonal languages require explicit pitch or acoustic RVQ preservation.

<a id="e20-04"></a>

#### E20-04: Layer 2 · Streaming Vocoder Chunk-Boundary Click and Hann OLA Fix

A $24\ \mathrm{kHz}$ streaming vocoder decodes stateless $80\ \mathrm{ms}$ ($1{,}920$-sample) chunks where an adjacent boundary suffers a $180^\circ$ phase flip from $+0.85$ down to $-0.85$. Using Eq. `(20-2)`, compute raw boundary jump and $\mathrm{Click}_{\mathrm{dB}}$, then compare against a $10\ \mathrm{ms}$ ($240$-sample) complementary cosine cross-fade (OLA) on maximum adjacent step, jump reduction factor, and excess step relative to a continuous sine wave.

**Reference Answer**: Raw stateless concatenation creates an audible hard discontinuity right at the chunk edge:

$$
|\Delta y_{\mathrm{naive}}| = |(-0.85) - 0.85| = 1.7000, \qquad \mathrm{Click}_{\mathrm{dB}} = 20\log_{10}(1.70) \approx +4.61\ \mathrm{dB}.
$$

Applying a $10\ \mathrm{ms}$ complementary Hann overlap-add cross-fade lowers the peak sample-to-sample step to $0.04697$—a $1.70 / 0.04697 \approx 36.19\times$ reduction—while dropping excess step power relative to a clean sine wave to $-54.04\ \mathrm{dB}$ (completely inaudible). The rule engine isolates `L2_FRONTEND_CODEC_VOCODER / VOCODER_CHUNK_BOUNDARY_CLICK`, underscoring why stateful caching or OLA cross-fading is mandatory in chunked vocoders.

<a id="e20-05"></a>

#### E20-05: Layer 3 · Multi-Stream Delay Pattern and 3D TMRoPE Clock Drift Budget

(1) At $f_r = 12.5\ \mathrm{Hz}$ ($80\ \mathrm{ms}$/step), $Q = 8$ codebooks, and $4.0\ \mathrm{s}$ of speech ($50$ frames), compare MusicGen stair-step delay ($\Delta_q = q - 1$) against Moshi's single acoustic delay step on first-frame latency and total steps. (2) On a $40\ \mathrm{ms}$ clock grid with $2\ \mathrm{FPS}$ video ($500\ \mathrm{ms} = 12.5$ ticks/frame across $10$ frames), use Eq. `(20-3)` to compare floor truncation ($12$ ticks/frame) against exact rounding relative to the $60\ \mathrm{ms}$ ITU-R BT.1359 lip-sync bound.

**Reference Answer**: (1) MusicGen's stair-step offset spans $Q - 1 = 7$ steps, adding $7 \times 80 = 560.0\ \mathrm{ms}$ of first-frame delay ($50 + 7 = 57$ total steps), whereas Moshi delays acoustic layers by $1$ step for only $80.0\ \mathrm{ms}$ of overhead.

(2) Across $10$ video frames ($k = 0, \dots, 9$), truncating $12.5$ ticks down to $12$ loses $20\ \mathrm{ms}$ every frame. By Eq. `(20-3)`, cumulative drift by frame $9$ hits

$$
\Delta t_{\mathrm{skew}}(9) = 20 \times 9 = 180.0\ \mathrm{ms} > 60\ \mathrm{ms},
$$

breaching the close-up lip-sync ceiling $3\times$ over in just $5\ \mathrm{s}$. Exact rounding bounds per-frame quantization error non-cumulatively to $\le 20.0\ \mathrm{ms}$. Triage pins `L3_BACKBONE_KV_TMROPE / TMROPE_MULTICLOCK_DRIFT`.

<a id="e20-06"></a>

#### E20-06: Layer 3 · Dual-Stream KV VRAM Budget and Sliding-Window RoPE Shift

A 7B GQA backbone has $L_{\mathrm{lyr}} = 32$ layers, $n_{\mathrm{kv}} = 8$ KV heads, $d_k = 128$, and FP16 precision ($128\ \mathrm{KiB}$/token). (1) Compute 15-minute ($900\ \mathrm{s}$) KV-cache VRAM in $\mathrm{GiB}$ at $50\ \mathrm{Hz}$ vs. $12.5\ \mathrm{Hz}$. (2) In `llama.cpp-omni` sliding-window eviction ($\theta = 10^6$, key at $3{,}600$, query at $3{,}999$, lag $399$), after evicting $500$ historical tokens, compare dot-product error with vs. without a $-500$ suffix RoPE shift.

**Reference Answer**: (1) Each token consumes $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\ \mathrm{B} = 128\ \mathrm{KiB}$ of KV cache. Over $900\ \mathrm{s}$, continuous audio demands:

$$
\mathrm{KV}_{50\ \mathrm{Hz}} = \frac{900 \times 50 \times 128\ \mathrm{KiB}}{1024^2\ \mathrm{KiB/GiB}} \approx 5.4932\ \mathrm{GiB}, \qquad \mathrm{KV}_{12.5\ \mathrm{Hz}} = \frac{5.4932}{4} \approx 1.3733\ \mathrm{GiB}.
$$

Lowering codec frame rate to $12.5\ \mathrm{Hz}$ cuts per-stream memory $4\times$.

(2) After evicting $500$ tokens, shifting retained suffix positions by $-500$ (key $3{,}100$, query $3{,}499$) preserves lag $399$ identically with dot-product error $7.15 \times 10^{-14}$. Omitting the RoPE suffix shift distorts the inner product by $1.9429$, raising `L3_BACKBONE_KV_TMROPE / KV_PRESSURE_OR_ROPE_SHIFT_BUG`.

<a name="sec-20-4-2"></a>

### 20.4.2 Layer 4–Layer 6 Cross-Chapter Diagnostics (E20-07–E20-12)

<a id="e20-07"></a>

#### E20-07: ★ Layer 4 · Audio-CoT Attention Dilution and GRPO Zero-Variance Collapse

(1) In Group Relative Policy Optimization (GRPO) with group size $G = 8$, use Eq. `(20-4)` to compute batch zero-variance collapse probability on balanced prompts ($p = 0.50$) versus overly easy skewed prompts ($p = 0.95$). (2) For $N_{\mathrm{aud}} = 100$ audio tokens, compute Eq. `(20-4)` audio attention share under short reasoning ($L_{\mathrm{cot}} = 40$) versus verbose text CoT ($L_{\mathrm{cot}} = 900$), and identify the fault code.

**Reference Answer**: (1) Evaluating Eq. `(20-4)`'s all-pass/all-fail collapse rate $P_{\mathrm{collapse}}(p, G) = p^G + (1 - p)^G$ gives:

$$
P_{\mathrm{collapse}}(0.50, 8) = 2 \times 0.5^8 = \frac{1}{128} \approx 0.78\%, \qquad P_{\mathrm{collapse}}(0.95, 8) = 0.95^8 + 0.05^8 \approx 66.34\%.
$$

Unbalanced prompt difficulty wastes nearly two-thirds of RL rollouts on zero-advantage groups.

(2) Audio attention share $\alpha_{\mathrm{aud}} = N_{\mathrm{aud}} / (N_{\mathrm{aud}} + L_{\mathrm{cot}})$ drops from $100 / 140 \approx 71.43\%$ at $40$ reasoning tokens down to $100 / 1000 = 10.00\%$ at $900$ tokens, driving inverted-scaling auditory hallucination. Triage pins `L4_ALIGNMENT_RL_HALLUCINATION / GRPO_ZERO_VARIANCE_COLLAPSE`.

<a id="e20-08"></a>

#### E20-08: ★ Layer 4 · Single-Metric TTS Reward Hacking and Red Line 2 Alert

A TTS reinforcement-learning run optimizes frozen ASR WER alone: proxy WER falls from $17.73\%$ down to $2.87\%$, while blind human prosody MOS drops from its $4.15$ peak down to $3.27$. Compute both deltas, explain why Red Line 2 fires a compound alarm, and state the alignment fix.

**Reference Answer**: Computing the scissor divergence gives a proxy WER improvement of $\Delta\mathrm{WER} = 2.87\% - 17.73\% = -14.86\ \mathrm{pp}$ paired with a severe human quality loss of $\Delta\mathrm{MOS} = 4.15 - 3.27 = 0.88$ points.

By slowing articulation and flattening intonation to appease the frozen ASR judge, the policy exploits a classic Goodhart shortcut. Because $\Delta\mathrm{WER} < -3.0\ \mathrm{pp}$ coincides with a $>0.35$ MOS drop, the engine fires Red Line 2 alarm `L4_ALIGNMENT_RL_HALLUCINATION / REWARD_HACKING_PROSODY_COLLAPSE`. Speech RL must pair intelligibility rewards with prosody judges, KL anchors, and blind listening checks.

<a id="e20-09"></a>

#### E20-09: ★ Layer 5 · Phantom Context Rollback and `TaskLedger` Generation Fencing

(1) Streaming TTS generates ahead of playback at $\mathrm{RTF}_{\mathrm{tts}} = 0.15$. When the user barges in at $t_{\mathrm{barge}} = 0.90\ \mathrm{s}$, compute generated speech duration and unplayed phantom ratio $\rho_{\mathrm{phantom}}$ via Eq. `(20-5)`. (2) In Gander's `TaskLedger`, after a goal revision bumps active generation to $g = 2$, classify three arriving callbacks via Eq. `(20-5)`: stale primary ($r = 1$), read-only fork `"Baggage 23 kg"` ($b_{\mathrm{fork}} = 1$), and fresh primary `"Wednesday nonstop"` ($r = 2$).

**Reference Answer**: (1) Within $0.90\ \mathrm{s}$ of wall playback, the server has already generated $0.90 / 0.15 = 6.00\ \mathrm{s}$ of speech tokens while the user heard only $0.90\ \mathrm{s}$. Eq. `(20-5)` exposes a massive unplayed phantom share:

$$
\rho_{\mathrm{phantom}} = 1 - 0.15 = 85.00\%.
$$

Without truncating server history to exact client playback timestamps, the LLM hallucinates that the user heard the final $5.10\ \mathrm{s}$.

(2) Applying Eq. `(20-5)`'s fence $(b_{\mathrm{fork}} = 1) \lor (r = g)$ drops $1$ stale primary callback ($r = 1$) while admitting `"Baggage 23 kg"` and `"Wednesday nonstop"`. Triage attributes such races to `L5_DUPLEX_ROLLBACK_TRANSPORT / BARGEIN_ROLLBACK_OR_STALE_TOOL_RACE`.

<a id="e20-10"></a>

#### E20-10: ★ Layer 5 · Five-Stage Cascaded vs. Native Full-Duplex V2V Tail Latency

In $N = 4{,}000$ seeded log-normal Monte Carlo trials, five cascaded stages have medians and log-sigmas: VAD ($380\ \mathrm{ms}, 0.22$), ASR ($160\ \mathrm{ms}, 0.25$), LLM ($260\ \mathrm{ms}, 0.35$), TTS ($140\ \mathrm{ms}, 0.25$), and network ($60\ \mathrm{ms}, 0.30$). Compare the sum of cascaded medians against true end-to-end $p50/p95/p99$, decompose variance shares via Eq. `(20-6)`, and compare against native full-duplex S2S latency.

**Reference Answer**: Summing independent right-skewed log-normal stages amplifies tail latency well beyond the naive sum of stage medians:

| Voice Pipeline | Sum of Stage $p50$ | End-to-End $p50$ | End-to-End $p95$ | End-to-End $p99$ |
|---|---|---|---|---|
| 5-stage cascaded pipeline | $1{,}001.8\ \mathrm{ms}$ | $1{,}025.7\ \mathrm{ms}$ | $1{,}297.0\ \mathrm{ms}$ | $1{,}445.3\ \mathrm{ms}$ |
| Native full-duplex S2S | — | $322.8\ \mathrm{ms}$ | $363.3\ \mathrm{ms}$ | $383.3\ \mathrm{ms}$ |

Variance decomposition via Eq. `(20-6)` assigns $46.88\%$ to LLM, $35.63\%$ to VAD, $8.35\%$ to ASR, $6.27\%$ to TTS, and just $1.85\%$ to network (summing to $98.98\%$ due to finite-sample cross-stage covariances)—over $82\%$ of tail jitter comes from LLM and VAD alone. Native full-duplex cuts $p95$ latency by $1297.0 / 363.3 \approx 3.57\times$, holding cleanly under the $400\ \mathrm{ms}$ conversational budget. Triage attributes this serial variance buildup to `L5_DUPLEX_ROLLBACK_TRANSPORT / V2V_TAIL_LATENCY_AMPLIFICATION`.

<a id="e20-11"></a>

#### E20-11: ★ Layer 6 · H100 Concurrency Ceiling and Heterogeneous Mixed Precision

(1) One H100 ($B_{\mathrm{HBM}} = 3.35\ \mathrm{TB/s}$, $75\%$ efficiency) serves $8{,}192$-token contexts at $f_r = 12.5\ \mathrm{Hz}$. Compute decoding bandwidth ceilings $C_{\max}$ for 7B dense FP16 ($14\ \mathrm{GB}$ weights, $1.0\ \mathrm{GiB}$ KV/stream) vs. 30B-A3B MoE FP8 ($3.3\ \mathrm{GB}$ active weights, $0.5\ \mathrm{GiB}$ FP8 KV/stream). (2) Given three-subsystem Hessian sensitivities $\mathbf{h} = [1, 20, 2000]$ (LLM, audio encoder, vocoder tail) with loss $\sum_l h_l \cdot 4^{-b_l}$, compare uniform 4-bit against heterogeneous `[4, 8, 16]` bits.

**Reference Answer**: (1) Effective bandwidth per $80\ \mathrm{ms}$ step is $3.35 \times 10^{12} \times 0.75 / 12.5 = 201.0\ \mathrm{GB}$. Subtracting model weights and dividing by per-stream KV bytes ($1.0737\ \mathrm{GB}$ FP16 vs. $0.5369\ \mathrm{GB}$ FP8) yields:

- **7B dense FP16**: $C_{\max} = \lfloor (201.0 - 14.0) / 1.07374 \rfloor = 174$ concurrent streams.
- **3.3B-active MoE FP8**: $C_{\max} = \lfloor (201.0 - 3.3) / 0.53687 \rfloor = 368$ streams (over $2\times$ capacity). Note that `3.3 GB` is an idealized single-request lower bound; under large-batch uniform routing, all `30 GB` of experts load, lowering the ceiling to roughly `318` streams.

(2) Weighted second-order quantization losses compare sharply:

$$
\mathcal{D}_{\mathrm{unif}} = (1 + 20 + 2000)\times 4^{-4} = \frac{2021}{256} \approx 7.894531,
$$

$$
\mathcal{D}_{\mathrm{hetero}} = 1\cdot 4^{-4} + 20\cdot 4^{-8} + 2000\cdot 4^{-16} \approx 0.004212.
$$

Heterogeneous mixed precision slashes quantization distortion by $1{,}874.3\times$, preventing vocoder harmonic cliffs and paralinguistic blindspots (`QUANT_LEXICAL_BLINDSPOT_OR_VOCODER_CLIFF`).

<a id="e20-12"></a>

#### E20-12: ★ Layer 6 · Quadratic $O(K^2)$ Prefix-Cache Bill Shock and Self-Host Breakeven

(1) A $K = 20$-turn, $10\ \mathrm{min}$ call adds $\Delta N = 750$ audio input tokens and $N_{\mathrm{out}} = 300$ output tokens per turn at Realtime API rates (`USD 32` fresh input, `USD 0.40` cached input, `USD 64` output per 1M tokens). Compute per-minute cost with cache hits vs. cache misses and the multiplier via Eq. `(20-7)`. (2) With commercial `USD 0.045/min`, self-hosted marginal `USD 0.005/min`, and fixed monthly cluster/ops cost $F_{\mathrm{mo}} = \mathrm{USD}\ 18{,}000$, solve Eq. `(20-8)` for breakeven volume $M^*$.

**Reference Answer**: (1) Over 20 turns, cumulative replayed input reaches $750 \times 20 \times 21 / 2 = 157{,}500$ tokens ($15{,}000$ fresh, $142{,}500$ cached prefix) alongside $6{,}000$ output tokens. Dividing Eq. `(20-7)` by $10\ \mathrm{min}$ yields:

- **Prefix cache hit**: $C_{\mathrm{hit}} / 10 = (15000 \times 32 + 142500 \times 0.40 + 6000 \times 64) / 10^7 = \mathrm{USD}\ 0.0921/\mathrm{min}$.
- **Dynamic prompt cache miss**: $C_{\mathrm{miss}} / 10 = (157500 \times 32 + 6000 \times 64) / 10^7 = \mathrm{USD}\ 0.5424/\mathrm{min}$—a $5.89\times$ bill shock flagged as `QUADRATIC_PREFIX_CACHE_MISS_BILL_SHOCK`.

(2) Substituting into Eq. `(20-8)` gives the exact self-hosting breakeven volume:

$$
M^* = \frac{18{,}000}{0.045 - 0.005} = 450{,}000.0\ \mathrm{min/month}.
$$

Pin static system prefixes to protect cache hit rates, and defer dedicated self-hosted GPU clusters until sustained monthly traffic crosses the $450\text{k}\ \mathrm{min}$ breakeven floor.

The table below summarizes all 12 diagnostic checks; run `.venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b` to reproduce 12/12 six-layer attribution in 0.03 seconds:

| ID | Layer | Chapter Span | Core Quantitative Verification | Attributed Fault Code |
|---|---|---|---|---|
| `E20-01` | Layer 1 | Ch 10 + Ch 14 | Residual echo `0.0040` vs. `0.5012` (crosses VAD) | `AEC_REFERENCE_BYPASS` |
| `E20-02` | Layer 1 | Ch 5/7/10 | Fricative share: WebRTC `100%` / mSBC `99.94%` / HFP `0%` | `HFP_OR_PSTN_NARROWBAND` |
| `E20-03` | Layer 2 | Ch 3 + Ch 18 | Four-tone $f_0$ RMSE: `357.96` vs. `21.31 cents` (`16.8×`) | `CODEC_TONAL_F0_COLLAPSE` |
| `E20-04` | Layer 2 | Ch 3 + Ch 12 | Edge click `1.70` → OLA `0.047` (`36.19×` cut) | `VOCODER_CHUNK_BOUNDARY_CLICK` |
| `E20-05` | Layer 3 | Ch 4 + Ch 17 | TMRoPE floor 5 s skew `180 ms` vs. round `20 ms` | `TMROPE_MULTICLOCK_DRIFT` |
| `E20-06` | Layer 3 | Ch 4 + Ch 12 | 15 min KV `5.49` vs. `1.37 GiB`; RoPE shift err `7.15e-14` | `KV_PRESSURE_OR_ROPE_SHIFT_BUG` |
| `E20-07` | Layer 4 | Ch 7 + Ch 11 | GRPO $p=0.95$ collapse `66.34%`; long CoT audio attn `10%` | `GRPO_ZERO_VARIANCE_COLLAPSE` |
| `E20-08` | Layer 4 | Ch 6/11/13 | WER drops `14.86 pp` while MOS falls `-0.88` (Red Line 2) | `REWARD_HACKING_PROSODY_COLLAPSE` |
| `E20-09` | Layer 5 | Ch 9 + Ch 10 | Phantom ratio `85.0%`; fence blocks `1` stale callback | `BARGEIN_ROLLBACK_OR_STALE_TOOL_RACE` |
| `E20-10` | Layer 5 | Ch 9 + Ch 10 | Cascaded `p95=1297 ms` (LLM `46.9%` + VAD `35.6%`) vs. S2S `363 ms` | `V2V_TAIL_LATENCY_AMPLIFICATION` |
| `E20-11` | Layer 6 | Ch 3 + Ch 12 | H100 `174` → `368 streams`; hetero quant cuts error `1874.3×` | `QUANT_LEXICAL_BLINDSPOT_OR_VOCODER_CLIFF` |
| `E20-12` | Layer 6 | Ch 10 + Ch 12 | Cache miss spikes cost `5.89×`; breakeven `450k min/mo` | `QUADRATIC_PREFIX_CACHE_MISS_BILL_SHOCK` |

<a name="sec-20-4-3"></a>

### 20.4.3 Layer-1 End-to-End Capstone Specification and Four-Red-Lines Grading Rubric (Linked to `HB-07`)

After mastering the core spine and pure-NumPy experiments, practitioners face one decisive leap: assembling single-chapter kernels into an **auditable, stress-tested production system**. This section defines the book's **two flagship Layer-1 Engineering Capstone Specifications** and unified **Four-Red-Lines Pass/Fail Grading Rubric**, linking straight into Layer-2 Handbook **[HB-07 Capstone Workshop](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)** for full GPU launch scripts and configs.

#### Capstone Track 1: Sub-400 ms WebRTC Full-Duplex Voice Agent with Remote MCP & Phantom Context Rollback

This track links directly to **[HB-07 Workshop 1](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)** (integrating Chapters 9–10 and Lab 4). Its goal is shipping a live browser voice agent that handles rapid barge-in, passes short backchannels without halting, and runs slow tools asynchronously without corrupting dialogue state.

- **End-to-End Reference Dataflow**: Capture browser PCM via off-thread `AudioWorklet` while routing downlink playback through `MediaStreamAudioDestinationNode` attached to a DOM `<audio>` element to preserve Chrome AEC3 reference. Stream over WebRTC SFU into `Pipecat` (BSD-2) or `LiveKit`; run `Silero VAD v5` (MIT) plus 8 MB ONNX `Smart-Turn v3` (BSD-2) semantic EOT in parallel; serve dialogue from a prefix-pinned Thinker–Talker or Realtime API; offload slow lookups to an async **Remote MCP** worker ($350\ \mathrm{ms}$ filler, $3.0\ \mathrm{s}$ heartbeat, and `Gander`-style `GenerationFence` from `2609.08977`); on verified barge-in, send client played-ms immediately to trigger `conversation.item.truncate` rollback and flush queued audio.

| Stage & Stereo Forensics Axis | Baseline Stack & Anti-Failure Guard | Hard Acceptance Gate (Pass) | Verification Probe & Chapter |
|---|---|---|---|
| **Edge Stereo V2V Latency** | WebRTC Opus + pinned static prefix + streaming first chunk | $p50 \le 320\ \mathrm{ms}$, **$p95 \le 400\ \mathrm{ms}$**, $p99 \le 550\ \mathrm{ms}$ | Dual-channel `Ch0=User / Ch1=Agent` edge trace (Ch 10) |
| **Barge-In & Backchannel Pass** | 5-state FSM + `Smart-Turn v3` EOT + consecutive-frame gate | Barge-in stop **$\le 250\ \mathrm{ms}$**; backchannel false-stop **$< 5\%$** | 10 "uh-huh/yeah" probes + 10 true interruptions (Ch 9) |
| **AEC & Phantom Rollback** | DOM `<audio>` AEC3 + client played-ms history truncation | Single-talk **$\mathrm{ERLE} \ge 20\ \mathrm{dB}$**; phantom leaks **$= 0$** | Stereo cross-correlation ERLE + server log diff (`E20-01/09`) |
| **Async MCP & Cache Economics** | `TaskLedger` generation fence $g_j$ + frozen system prefix | Stale callback leaks across 5 goal edits **$= 0$**; cache hit **$\ge 80\%$** | Delayed-tool race injection + `cached_tokens` audit (`E20-12`) |

#### Capstone Track 2: Bilingual Data Curation → `ms-swift` Omni LoRA SFT → Four-Red-Lines Audit → Quantized Serving

This track links directly to **[HB-07 Workshop 2](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)** (integrating Chapters 10a, 11, 12, 13, and 18 §18.1), taking raw bilingual speech from curation all the way to cloud FP8 and edge quantized serving.

1. **Stage 1 · Curation & License Gate (Ch 10a)**: Assemble a 500-clip ZH–EN domain corpus; enforce SNR/DNSMOS filtering, acoustic shingle **MinHash near-deduplication** (removing Jaccard $\ge 0.80$ duplicates), and a **four-layer license gate** rejecting every `NC` and `strong_copyleft` (`GPL-3.0`) asset upfront.
2. **Stage 2 · Two-Stage `ms-swift` Omni LoRA SFT (Ch 11)**: Fine-tune commercially cleared `Qwen2.5-Omni-7B` (Apache-2.0, LoRA $r=16$, BF16; set `ENABLE_AUDIO_OUTPUT=0` under DeepSpeed ZeRO-3) or `Qwen3-ASR-1.7B`, mixing **$\rho_{\mathrm{txt}} \approx 0.50$ text replay** to prevent catastrophic text forgetting.
3. **Stage 3 · Four-Red-Lines & Tonal Pre-Launch Audit (Ch 13 & Ch 18 §18.1)**: Benchmark bilingual MER gains, text retention, Mandarin four-tone $f_0$ accuracy, paired blind CMOS lower CI, and zero-shot `SIM-o` on isolated test splits.
4. **Stage 4 · Heterogeneous Quantized Serving (Ch 12)**: Deploy disaggregated Thinker–Talker FP8 serving on **`vLLM-Omni`** / **`SGLang-Omni`** with edge fallback via **`llama.cpp-omni`** / **`sherpa-onnx`**, locking final vocoder layers at FP16/FP32 and verifying 10-minute continuous streaming RTF and SER stability.

> **Optional Audit Track (Codec & Provenance Workbench)**: Readers focusing on audio representation or forensics may substitute Stage 2 fine-tuning with a cross-codec audit across $\ge 3$ open codecs (e.g., Mimi, Qwen-TTS-12Hz, FSQ) evaluating Mandarin tone $f_0$, FOA azimuth preservation, and re-encoding watermark survival (Chapters 3, 14, 16, 18 & `HB-01`/`HB-06`), graded under the identical rubric below.

#### Unified Four-Red-Lines Pass/Fail Capstone Grading Rubric

Both academic courses and production launch reviews must enforce every gate below as a hard release blocker—any single Hard Fail disqualifies deployment:

| Evaluation Gate (Red Line) | Required Quantitative Metric | Pass Release Gate | Hard Fail Rejection Trigger | Lowest-Cost Verification Probe |
|---|---|---|---|---|
| **Red Line 1 · Blind Audio & Tone** | Paired CMOS lower 95% CI; Mandarin 4-tone $f_0$ RMSE | CMOS CI **$\ge -0.10$**; $f_0$ RMSE **$< 50\ \mathrm{cents}$** | Relying solely on UTMOS or mixing MOS panels; tone drift $> 100\ \mathrm{cents}$ | Loudness-matched blind CMOS + 4-tone probe (`E20-03`) |
| **Red Line 2 · Matched ASR & Cloning** | Bilingual MER gain; text drop; `SIM-o` similarity | MER improves; text drop **$\le 1.5\ \mathrm{pp}$**; **$\mathrm{SIM\text{-}o} \ge 0.70$** | Substituting `SIM-r` for `SIM-o`, or drifting text normalizers | Pinned single-version normalizer + raw prompt `SIM-o` (`E19-15`) |
| **Red Line 3 · Streaming RTF & Tail** | Hop-normalized $\mathrm{RTF}_{\mathrm{hop}}$; edge $p95\ L_{\mathrm{V2V}}$ | **$\mathrm{RTF}_{\mathrm{hop}} < 0.70$**; Agent **$p95 \le 400\ \mathrm{ms}$** | Dividing latency by window length instead of hop; omitting $p95/p99$ | 10-min continuous stream load + stereo capture (`E19-08/E20-10`) |
| **Red Line 4 · Quantization & SER** | Quantized SER drift; 4–7 kHz fricatives & edge clicks | SER drop **$\le 1.5\ \mathrm{pp}$**; zero periodic boundary clicks | Auditing clean WER/chrF only, or running INT4 on vocoder tail | IEMOCAP/SER probe + high-band & edge diff check (`E20-04/11`) |
| **Compliance & Safety (`L01–L25`)** | 5-tier license SBOM audit; intrinsic watermark recall | **0 `NC`/`GPL-3.0`** violations; watermark survives re-encoding | Undisclosed non-commercial weights/data/detectors, or missing provenance hook | `SOURCES.lock.json` & `HB-06` audit + codec round-trip check |

All capstone tracks share one **four-milestone delivery ladder**:

- **Milestone M1 (Zero-GPU Numerical Baseline Closure)**: Pass all chapter pure-NumPy kernels plus `verify_appendix_b.py`, and submit a written architecture spec containing variance decomposition, KV memory budgets, and latency targets.
- **Milestone M2 (Single-Stream Live Prototype)**: Stand up the real inference or SFT pipeline on a local workstation or single GPU via **HB-07** and paired Layer-2 handbooks, delivering replayable stereo captures or audition clips.
- **Milestone M3 (Adversarial Stress & Counterexample Testing)**: Inject at least three stress regimes—cafe noise with backchannels, 8 kHz Bluetooth narrowband, 10-minute sliding-window eviction, or uniform 4-bit baselines—and quantify mitigation gains.
- **Milestone M4 (Four-Red-Lines & Economics Launch Review)**: Sign off every row of the Pass/Fail rubric and `L01–L25` license ledger alongside realistic per-minute cost and self-host breakeven curves (Eqs. `(20-7)`–`(20-8)`).

Run the command below from the repository root to verify the six-layer fault attribution engine and all 12 diagnostics in one pass:

```bash
.venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b
```
