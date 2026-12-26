# Appendix B: Study Paths, Field Map, Six-Layer Fault Triage & Capstone

🌐 [简体中文](../chapters/22_appendix-guide.md) ｜ **English**

Mastering omni-modal, speech, and audio language models alongside real-time voice agents rarely works by reading linearly from page one to the end. Traditional DSP engineers know Fourier transforms and acoustic echo cancellation well, yet often stall on grouped-query attention, RL policy ratios, and multi-stream delay patterns. Conversely, text-only LLM engineers know scaled dot-product attention and memory rooflines, yet stumble over Bluetooth HFP narrowband cutoff, vocoder checkerboard aliasing, and full-duplex barge-in rollback.

This appendix serves learners, algorithm researchers, and on-call engineers as an **asset directory, six-layer fault triage manual, and capstone blueprint**. §22.1 links back to the canonical reading-route hub (`00_overview.md`) while indexing all 26 core documents, 8 source handbooks, the `omni_lab.py` unified CLI, and oral gate checks; §22.2 maps top venues, benchmarks, seven-year waves, five-tier licensing, and 37 primary papers; §22.3 builds our **first-minute quick-capture card and six-layer fault triage tree** unifying three-tier V2V latency and ITU-R BT.1359 / EBU R37 AV sync; and §22.4 provides 12 cross-chapter diagnostics (`E22-01`–`E22-12`) plus our Layer-1 capstone specification and Four-Red-Lines rubric linked directly to `HB-07`.

> **Zero-GPU Triage Engine & Decoupled CLI**: All six-layer attribution rules and 12 cross-chapter diagnostics are implemented in pure NumPy in [`cascade_triage.py`](../codes/chapters/appendix_b/core/cascade_triage.py) and cleanly decoupled via [`verify_appendix_b.py`](../codes/chapters/appendix_b/verify_appendix_b.py) into **12 chapter diagnostic exercises (`--exercise E22-01..E22-12`)** and **8 on-call triage cards (`--triage-card C01..C08`)**, all wired into the unified CLI [`scripts/omni_lab.py`](../scripts/omni_lab.py) (`list / run / audio`) that abstracts away underlying package names.

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures / Labs | Experiments / Exercises |
|---|---|---|---|
| Track Picker, 26-Doc & 8-Handbook Map, `omni_lab.py` & Oral Quiz ([§22.1](#sec-22-1)) | — | — | `omni_lab.py list --lang en` |
| 2020–2026 Venues, Benchmarks, 5-Tier Licenses & 37 Primary Papers ([§22.2](#sec-22-2)) | — | Lab 5 | [`E22-01`](#e22-01)–[`E22-04`](#e22-04) |
| First-Minute Quick Card & Six-Layer Triage Tree (Symptom→Cause→Probe→Fix, [§22.3](#sec-22-3)) | Eq. (22-1)–Eq. (22-8) | Fig. 141, Fig. 84, Lab 4 | `--triage-card C01..C08` |
| 12 Cross-Chapter Diagnostics & Capstone Architecture Blueprint ([§22.4](#sec-22-4)) | Eq. (22-1)–Eq. (22-8) | Fig. 84, Lab 6 | `--exercise E22-01..12` |

---

<a name="sec-22-1"></a>

## 22.1 Reading-Route Pointer, 26-Document Assets, `omni_lab.py` & Oral Gate Checks

The canonical weekly schedules for all 26 documents live in Section 3 of **[Overview & Navigation](00_overview.md)** (Tracks A–D and the `Gate 1A → 1B → 2a → 2b → Gate 3` prerequisite graph). Use this **1-Minute Track Picker Card** to jump straight in:

| Learner Profile & Goal | Recommended Track (Details in `00_overview.md` §3) | Priority Starting Chapters | Typical Ramp-Up |
|---|---|---|---|
| **Product Architect / Executive Overview** | **Track A (Weekend Architecture Sprint)** | `00a` → Ch 0 (Gate 1A) → Ch 1, 9–10, `11.2`, `14.2–14.3`, 15 | `6–8 hours` |
| **Beginner / Speech Systems Engineer** | **Track B (Core Spine Track)** | Ch 0–16 core spine → `HB-07` | `~6 weeks` |
| **DSP or Text-LLM Background** | **Track C (Dual-Background Fast Track)** | Target Ch 3, 5–6, 9–14 directly (DSP adds Ch 18; LLM adds Ch 1–2) → `HB-07` | `2–4 weeks` |
| **Researcher / Technical Lead** | **Track D (Frontier Research Track)** | Full spine + Ch 17–20 + App C + `HB-06` | `10–14 weeks` |

<a name="sec-22-1-1"></a>

### 22.1.1 26 Main Documents, 8 Source Handbooks & Unified CLI `scripts/omni_lab.py`

> **Canonical Repository Asset Baseline (2026-12-25 Freeze)**: **26** main monograph documents (Overview, Quickstart, Chapters 0–20, and Appendices A–C), **8** Layer-2 source and capstone handbooks (`HB-00`–`HB-07`), **268** pinned upstream open-source repositories across **9** categories (`SOURCES.lock.json`: 259 GitHub + 9 Hugging Face), **18** real audio master sources + **9** standalone LibriVox clips + **18** suites of **112** deterministic mechanism-verification WAVs, **169** bilingual figures (99 quant + 70 concept) plus **39** pairs of chapter instructional SVGs, **99** JSON verification reports, **36** pure-NumPy kernels, **338** runnable exercises, and **14** offline interactive tools (6 integrated labs + 8 chapter micro-simulators).
>
> **Math, Evidence & Compiled Publication Baseline**: **485** standard numbered equations (+ **3** grouped multi-tag blocks in Ch. 15, **488** real `\tag` display blocks), **831** active papers (including **802** supplemental readings), **1,211** benchmark fields, **1,070** evidence locks, **7** apples-to-apples SOTA matrices, **29** license traps (`L01–L29`), and thousand-page bilingual compiled PDFs (bundling complete multi-level outline bookmarks and offline vector math each; exact page counts, file sizes, and verification metadata for the current build live in [`README_EN.md`](https://github.com/nanless/omni-language-model-tutorial/blob/main/README_EN.md) and [`docs/pdf-reading-check-en.md`](https://github.com/nanless/omni-language-model-tutorial/blob/main/docs/pdf-reading-check-en.md)).

**Unified Semantic CLI (`scripts/omni_lab.py`)**: Because several chapters evolved past their original code package numbers (for example, Chapter 6 maps to `ch04` and Chapter 14 maps to `ch13`), invoke experiments by current chapter number, exercise ID, or triage card via `omni_lab.py`:

```bash
.venv/bin/python scripts/omni_lab.py list --lang en                 # List 26 chapters <-> packages <-> exercise prefixes <-> audio suites
.venv/bin/python scripts/omni_lab.py run ch14 --list --lang en      # List all runnable exercises for Chapter 14 by current chapter number
.venv/bin/python scripts/omni_lab.py run E22-09 --trace --lang en   # Run Appendix B Exercise 9 directly with step-by-step trace
.venv/bin/python scripts/omni_lab.py run C01 --trace --lang en      # Run On-Call Triage Card C01 (L1 echo & 3.4 kHz fricative wall)
.venv/bin/python scripts/omni_lab.py audio all --lang en            # List all 18 suites (112 WAVs); pass ch14 for single-chapter guide
```

All 26 core documents, prerequisite gates, current exercise prefixes, and all 14 interactive tools grouped into six modules (see the full [Interactive Tools Index](../assets/readme/lab/README_EN.md)):

- **Module 1 · Onboarding & Math Bedrock** (Zero-Barrier → Gate 1A): [Overview](00_overview.md), [Quickstart](00a_quickstart.md), [Ch 0](00_math-foundations.md) (Gates 1A–1B), [Ch 1](01_problem-definition.md); paired with [Sim-01](../assets/readme/lab/sim01_math_sampling_stft_rope.html?lang=en), `quickstart`, and `E00`–`E01`.
- **Module 2 · Front-Ends, Codecs & Omni Backbones** (Gate 1B → 2b): [Ch 2](02_acoustic-frontends-ssl.md) (Front-Ends/SSL), [Ch 3](03_neural-codecs-tokenizers.md) (Codecs), [Ch 6](06_multistream-omni-architectures.md) (Multi-Stream Backbones); paired with [Sim-02](../assets/readme/lab/sim02_frontend_mel_rf.html?lang=en), [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en), [Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en), and `E02`, `E03`, `E06`.
- **Module 3 · Core Speech & Audio-Visual Tasks** (Gate 2b): [Ch 4](04_asr-translation-speaker.md) (ASR/S2ST), [Ch 5](05_tts-speech-generation.md) (TTS/Cloning), [Ch 7](07_audio-understanding-reasoning.md) (Understanding/Reasoning), [Ch 8](08_music-sfx-av-generation.md) (Music/SFX/AV); paired with [Sim-04](../assets/readme/lab/sim04_ctc_rnnt_lattice.html?lang=en), [Lab 3](../assets/readme/lab/lab03_flow_matching_ode.html?lang=en), and `E04`, `E05`, `E07`, `E08`.
- **Module 4 · Full-Duplex Dialogue & Real-Time Voice Agents** (Gate 2b): [Ch 9](09_full-duplex-dialogue.md) (Full-Duplex), [Ch 10](10_voice-agent-engineering.md) (Voice Agents & Economics); paired with [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) and `E09`–`E10`.
- **Module 5 · Data Engineering, Post-Training Alignment, Serving & Evaluation** (Gate 2b + 3): [Ch 11](11_data-engineering-and-multimodal-pretraining.md) (Data/Pretraining), [Ch 12](12_multimodal-sft-and-preference.md) (Multimodal SFT & Offline Preference), [Ch 13](13_audio-reinforcement-learning.md) (Online Audio RL & Duplex Alignment), [Ch 14](14_streaming-serving-edge.md) (Serving/Quantization), [Ch 15](15_evaluation-benchmarks-selection.md) (Four Red Lines/Selection); paired with [Sim-09](../assets/readme/lab/sim09_data_mix_replay.html?lang=en), [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en), [Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en), [Sim-12](../assets/readme/lab/sim12_wer_cer_mer_diff.html?lang=en), and `E11`–`E15`.
- **Module 6 · Five Frontier Extensions & Three Appendices** (Gate 3 on-demand): [Ch 16](16_safety-watermarking-privacy.md) (Safety & Watermarking), [Ch 17](17_continuous-and-diffusion-audio-lm.md) (Continuous/Diffusion), [Ch 18](18_spatial-array-enhancement-bridge.md) (Spatial Arrays), [Ch 19](19_embodied-av-avatars-gui-agents.md) (Avatars & Embodied AV), [Ch 20](20_clinical-neuro-and-scientific-acoustics.md) (Clinical, Neural & Scientific Acoustics), [App A](21_appendix-symbols-math.md) / App B / [App C](23_appendix-advanced-math.md); paired with [Sim-13](../assets/readme/lab/sim13_watermark_privacy.html?lang=en), [Sim-14](../assets/readme/lab/sim14_masked_diffusion_lm.html?lang=en), [Sim-16](../assets/readme/lab/sim16_av_lipsync_estop.html?lang=en), `E16`–`E20`, `E21`–`E23`, and `C01`–`C08`.

The table below binds all **8 Layer-2 source and capstone handbooks (`HB-00`–`HB-07`)** to their study milestones:

| Handbook & Direct Link | Trigger Milestone | Curated Upstream Repos & Production Content |
|---|---|---|
| **[HB-00](../codes/chapters/ch00/research_en/README.md)** (Index & Taxonomy) | Onboarding & planning | 268-repo 9-category master index, 5-tier license policy & setup baseline |
| **[HB-01](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md)** (Front-Ends & Codecs) | After Chapters 2–3 | Mimi, S3, Qwen-TTS-12Hz, DualCodec, NeuCodec & vocoder axis layouts |
| **[HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md)** (Understanding & Generation) | After Chapters 4–8 | Qwen3-ASR/Omni, FunASR, CosyVoice 3, F5-TTS, SAM Audio & LTX-2 |
| **[HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md)** (Data, Training & RL) | After Chapters 11–13 | Emilia/YODAS curation, MinHash dedup, `ms-swift` ZeRO-2/3, GRPO/GSPO |
| **[HB-04](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md)** (Serving & Agents) | After Chapters 9–10, 14 | `vLLM-Omni`, `SGLang-Omni`, `llama.cpp-omni`, Pipecat/LiveKit & `Gander` |
| **[HB-05](../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md)** (Exercises & Audio Map) | Full repo reproduction | Full map of 338 exercises, 139 bundled WAVs (112 contrast WAVs), 169 figures & 36 pure-NumPy kernels |
| **[HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)** (SOTA & License Ledger) | After Ch 15 & pre-launch | 2026-12-25 snapshot of 7 SOTA matrices, `L01–L29` (29) traps & 268-repo audit ledger |
| **[HB-07](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)** (End-to-End Capstone) | Post-spine launch sprint | **Workshop 1** (Sub-400 ms WebRTC Agent + MCP) & **Workshop 2** (Bilingual Omni LoRA) |

<a name="sec-22-1-2"></a>

### 22.1.2 Six Oral Gate-Promotion Self-Checks

Before advancing to the next stage, close the book and answer these six questions aloud, then expand the reference answers to verify every calculation:

1. **Gate 1A→1B**: Explain why 16 kHz sampling folds a 10 kHz tone to 6 kHz, and why `float16` logits above 11.1 require max subtraction.
2. **Gate 1B→2a**: Compute mentally why 32 layers, 8 KV heads, head dim 128 in FP16 occupy `128 KiB` per token, and why text-only 3D TMRoPE collapses to 1D RoPE.
3. **Gate 2a→2b**: Explain why skipping pre-shift on `[4,4,4,4]` FSQ kills 68.36% of codes, and why Mimi splits semantic and acoustic codebooks in parallel.
4. **Gate 2b→Spine**: Distinguish 3-frame CTC collapse on `a ∅ a` vs. `a a`, and compute OT-CFM straight-line endpoints at $w_{\mathrm{cfg}}=1$ vs. $w_{\mathrm{cfg}}=2$.
5. **Part II→Part III**: Explain why optimizing WER alone causes robotic drawling, why continual pretraining needs `~50%` text replay, and why a 5-state FSM needs `WAIT/DUAL`.
6. **Part III→Gate 3 & Capstone**: Explain why single-stream H100 decoding uses under 0.5% compute FLOPs, and why 6-bit quantization leaves translation chrF flat while hurting emotion.

<details>
<summary>Six Oral Self-Check Reference Answers and Verification Keys (Click to Expand)</summary>

1. **Gate 1A→1B**: At 16 kHz, Nyquist is 8 kHz, so 10 kHz aliases to $|10 - 16| = 6\ \mathrm{kHz}$. Because `float16` max finite value is $65{,}504$ ($\ln 65504 \approx 11.09$), subtracting the max logit prevents `exp` overflow (`E21-01`).
2. **Gate 1B→2a**: Storing both K and V at 2 B/element uses $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\ \mathrm{B} = 128\ \mathrm{KiB}$ per token. Text-only coordinates $(t,t,t)$ increment identically, collapsing 3D rotation to 1D RoPE.
3. **Gate 2a→2b**: For $L=4$ ($h=1.5$), $1.5\tanh(z)\in(-1.5,1.5)$ rounds only to 3 levels, giving 4D dead-code rate $1-(3/4)^4 = 68.36\%$ (`E21-04`). Split-RVQ isolates gradients so acoustic loss does not crowd out semantics.
4. **Gate 2b→Spine**: CTC merges repeats first and drops $\varnothing$ second, so `a ∅ a` gives `"aa"` while `a a` gives `"a"` (`E21-11`). At $w_{\mathrm{cfg}}=2$, $\mathbf{v}_u + 2(\mathbf{v}_c - \mathbf{v}_u)$ extrapolates one extra difference vector beyond $\mathbf{v}_c$.
5. **Part II→Part III**: Single-metric WER invites Goodhart hacking—flattening prosody to appease a frozen ASR judge (`E22-08`). Roughly `50%` text replay counters continual-pretraining forgetting; `WAIT` buffers thinking pauses while `DUAL` filters "uh-huh/yeah" backchannels.
6. **Part III→Gate 3**: Single-stream decode streams full weights for 1 token, keeping arithmetic intensity `<1 FLOP/B` (`<0.4%` of H100's `295 FLOP/B` ridge point). Low-bit noise destroys fine prosodic cues, creating the Lexical Blindspot (Red Line 4).

</details>

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en&embed=1" data-sim-title="Lab 5 Micro-Simulator: GRPO/GSPO Routing Variance, DiffRO Temp & WER Prosody Alignment">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 5 GRPO/GSPO Zero-Variance Collapse & Single-Metric WER Hacking
      <span class="sim-embed-sub">Explore Chapter 13 and Triage Card C04: observe difficulty-skewed collapse rates and the WER-vs-MOS reward-hacking scissors gap</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Launch Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a name="sec-22-2"></a>

## 22.2 Speech, Audio, and Omni Field Landscape Map (2020–2026)

<a name="sec-22-2-1"></a>

### 22.2.1 Top Academic Conferences and Journals Navigation Map

| Venue / Journal | Community & Cadence | Core Book Coverage | What to Audit When Reading Papers |
|---|---|---|---|
| **ICASSP** | IEEE SPS flagship (Spring / Fall DL) | Codecs (`T-Mimi`), streaming ASR/TTS, array AEC, quantization, watermarking, clinical acoustics | Acoustic physics limits, strict causal lookahead & edge compute budgets |
| **Interspeech** | Largest dedicated speech conference (Summer / Spring DL) | Speech SSL, low-bitrate tokenizers, zero-shot cloning, paralinguistics, full-duplex turns | Phonetics, lexical tone stability, blind-test hygiene & real channels |
| **ASRU / SLT** | Alternating IEEE workshops (Winter) | Streaming transducers, LLM-ASR, S2ST, large-scale speech pipelines (YODAS) | Systems engineering, open toolchains & unified challenge baselines |
| **NeurIPS / ICML / ICLR** | Top three ML conferences | Omni backbones, OT-CFM distillation, discrete diffusion, audio RL, AudioSAE, prompt separation | Paradigm & math advances; always audit acoustics against the Four Red Lines |
| **ACL / EMNLP** | Computational linguistics (Summer / Winter) | Spoken dialogue (`SyncLLM`), VoiceBench, spoken reasoning, code-switching, tool calling | Instruction following, Voice Tax gaps & long-context logic benchmarks |
| **WASPAA / DCASE / ISMIR** | Acoustics, sound events & music | FOA spatial SELD, industrial anomaly detection (DCASE), SFX & full-song generation | Wideband non-speech audio, spatial soundfields & musical structure |
| **IEEE/ACM TASLP** | Premier archival audio journal | Complete proofs, cross-generation reproductions & clinical acoustic confounder audits | Generous page budget and rigorous proofs for building theoretical depth |

<a name="sec-22-2-2"></a>

### 22.2.2 Authoritative Benchmarks and Evaluation Ecosystem (Matched Anchors)

See [Chapter 15](15_evaluation-benchmarks-selection.md) and [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md) for all **7 apples-to-apples SOTA matrices** and license boundaries:

| Task Domain | Representative Benchmarks & Toolkits | Core Metrics & Direction | Mandatory Pitfall Guard (Red Lines) |
|---|---|---|---|
| **Neural Codecs** | `Codec-SUPERB`, `VERSA` | PESQ / STOI / UTMOS↑, dWER↓, SIM-o↑ | Pin codebook depth & bitrate; never mix `SIM-r` (Red Line 2) |
| **ASR & Speakers** | `Open ASR`, LibriSpeech, `MeetEval` | WER / CER↓, DER↓, cpWER↓, RTFx↑ | Pin one normalizer script version (`E21-15`) |
| **TTS & Cloning** | `Seed-TTS-Eval`, `TTSDS2` | WER↓, SIM-o↑, Elo↑, TTFA↓ | High-fidelity UTMOS inversions; never compare cross-panel MOS |
| **Understanding** | `MMAU-Pro`, `MMAR`, `VoiceGiraffe` | Acc↑, hour-long memory↑, WA/UA↑ | Guard against text-only shortcuts & CoT inverted scaling (Ch 7) |
| **Music & AV** | `MusicCaps`, `VGGSound`, `fadtk` | $\mathrm{FAD}_\infty$↓, CLAP↑, DeSync↓, SI-SDRi↑ | Small-sample $1/n$ extrapolation & PSD safety (§23.3) |
| **Duplex & Agents** | `Full-Duplex-Bench`, `VoiceBench`, `τ-Voice` | TOR / BC↑, Tool JSON Acc↑ | Static scores miss live timing; audit JSON collapse |
| **AV Omni** | `OmniBench`, `WorldSense`, `OVO-Bench` | Cross-modal Acc↑, online memory↑ | Filter vision-only guessable pseudo-multimodal items |
| **Safety & Bioacoustics** | `ASVspoof 5`, `PartialSpoof`, `BEANS-Next` | EER↓, tIoU↑, ASR↓, watermark BER↓ | Report tIoU for splices; test watermark re-encoding survival |

> **Metric Shorthand Key**: `PESQ/STOI/UTMOS` track perceptual quality and intelligibility; `dWER` compares original vs. reconstructed transcription drift; `DER` measures diarization error, while [`cpWER`](04_asr-translation-speaker.md#sec-4-4-3) scores optimal concatenated speaker permutations; `SIM-o` anchors speaker cosine similarity to raw audio; `TOR/BC` track pause take-overs and backchannel pass-through; `EER/tIoU/BER` measure anti-spoofing equal error rate, forgery span IoU, and watermark bit error rate.

<a name="sec-22-2-3"></a>

### 22.2.3 2020–2026 Evolution Timeline

| Evolution Wave | Window | Core Paradigm Breakthrough | Representative Systems & Papers |
|---|---|---|---|
| **Wave 1: SSL & Weakly Supervised Scale** | `2020–2022` | Masked prediction removes label bottlenecks; 680k-hour weak supervision unifies multilingual ASR | wav2vec 2.0, HuBERT, WavLM, BEATs, Whisper, EnCodec |
| **Wave 2: Discrete Audio LMs & Flow Matching** | `2023–2024` | Audio tokenization plugs into AR LMs; straight OT-CFM paths replace 100-step diffusion | VALL-E, AudioLM, MusicGen, DAC, SALMONN, Qwen2-Audio, F5-TTS, Emilia |
| **Wave 3: Native Full-Duplex & Thinker–Talker** | `2024.05–2025` | End-to-end duplex breaks the 300 ms barrier; 3D TMRoPE and decoupled backbones dominate | GPT-4o, Moshi/Mimi, SyncLLM, GLM-4-Voice, CosyVoice 2, Qwen2.5/3-Omni, SAM Audio |
| **Wave 4: Ultra-Low-Hz, Audio RL, Tokenizer-Free & Dual-Brain Agents** | `2025.11–2026.12` | 6.25–12.5 Hz causal tokens; audio RL aligns reasoning and timing; continuous/diffusion LMs and cerebellum–brain fencing productionize | Step-Audio-R1, MiMo-Audio, Qwen-TTS-12Hz, ZipCodec, PersonaPlex-7B, MiniCPM-o 4.5, Qwen3.5/3.8-Omni, T-Mimi, VoxServe, VibeVoice, DIFFA-2, Gander, DuplexPO, `gemini-live-1/duplex-1`, `gemini-4-live`, `gpt-live-1.1/1.2`, Meta Muse Realtime Voice, Voxtral 3.1, ZONOS3-Small, `qwen3.8-omni-flash-realtime` |

<a name="sec-22-2-4"></a>

### 22.2.4 Five-Tier Open-Source License Policy & Commercial API Compliance (Single-Source Index)

Before commercial launch, consult the **five-tier open-source license policy** maintained in [Chapter 15 §15.5.2](15_evaluation-benchmarks-selection.md#sec-15-5-2) and [HB-06 §3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md) (`permissive`, `weak_copyleft`, `strong_copyleft (GPL-3.0)`, `non_commercial`, `custom_commercial_terms`), layered with four-layer audits (code, weights, corpora, embedded dependencies) and synthetic watermarking rules (EU AI Act Art. 50, GB 45438-2025). The full ledger pins **268 upstream repositories across 9 categories** (`SOURCES.lock.json`) and **29 license traps (`L01–L29`)**.

<a name="sec-22-2-5"></a>

### 22.2.5 Curated Primary Reading List (37 Essential Papers Across 7 Tracks)

Beginners should start with the **`[Starter Top-5]`** (`HuBERT`, `FSQ`, `Mimi/Moshi`, `Qwen2.5-Omni`, `Gander`), then explore each thematic track alongside its pure-NumPy kernel:

| Thematic Track | Essential Primary Papers & Verified arXiv IDs | Chapters | Core Reading Focus |
|---|---|---|---|
| **Front-Ends & SSL** | wav2vec 2.0 (`2006.11477`), HuBERT (`2106.07447`), WavLM (`2110.13900`) | Ch 2 | Iterative discrete pseudo-labels, masked modeling & denoising speaker disentanglement |
| **Codecs & Quantization** | FSQ (`2309.15505`), Mimi/Moshi (`2410.00037`), SimVQ (`2411.02038`), Qwen-TTS-12Hz (`2601.15621`), ZipCodec (`2609.11642`) | Ch 3 | Even-level pre-shift FSQ, Split-RVQ semantic distillation & 6.25–12.5 Hz causal coding |
| **Omni Backbones** | Qwen2.5-Omni (`2503.20215`), Phi-4-Multimodal (`2503.01743`), Qwen3-Omni (`2509.17765`), MiMo-Audio (`2512.23808`), Qwen3.5-Omni (`2604.15804`) | Ch 6 | Thinker–Talker decoupling, 3D TMRoPE wall clock, MoLoRA, Patch-ICL & 3:1 hybrid attention |
| **ASR, TTS & Generation** | CosyVoice 3 (`2505.17589`), Hibiki-Zero (`2602.11072`), Audio Flamingo 3 (`2507.08128`), Step-Audio-R1 (`2511.15848`), Meta SAM Audio (`2512.18099`), AudioSAE (`2602.05027`), LTX-2 (`2601.03233`) | Ch 4–8 | Alignment-free S2ST, MGRD, dual-track promptable separation, AudioSAE & joint AV diffusion |
| **Full-Duplex & Agents** | SyncLLM (`2409.15594`), SALMONN-omni (`2505.17060`), PersonaPlex-7B (`2602.06053`), Full-Duplex L0–L3 Survey (`2606.19453`), Gander (`2609.08977`) | Ch 9–10 | 440 Hz prefill KV pinning, five-state interaction ontology & cerebellum–brain fencing |
| **Data, RL & Serving** | YODAS (`2406.00899`), DiffRO (`2507.05911`), GSPO (`2507.18071`), T-Mimi (`2601.20094`), VoxServe (`2602.00269`), DuplexPO (`2607.07148`), Quantization Paralinguistics (`2609.26823`) | Ch 11–14 | Million-hour dedup, straight-through Gumbel-Softmax, sequence MoE stability, SM partitioning & mixed precision |
| **Eval & Frontiers** | SELM (`2312.09747`), *Mind the Gap!* (`2502.15919`), AudioSafetyBench (`2604.08867`), Redwing (`2609.33774`), BEANS-Next (`2610.10663`) | Ch 15–20 | Arena bias, generative enhancement handoff, token-intrinsic watermarks & bioacoustics |

---

<a name="sec-22-3"></a>

## 22.3 Six-Layer End-to-End Voice & Omni Fault Triage Tree (Symptom → Root Cause → Probe → Fix)

Voice pipelines obey strict physical causality: **distortion injected at Layer 1 (bypassed echo reference, Bluetooth narrowband cutoff) propagates downstream disguised as "false VAD barge-in," "dropped ASR words," "emotion degradation," or "hallucinated LLM replies."** When production alerts erupt, capture raw probe metrics within 60 seconds using the quick card below, then walk **Fig. 141** left to right.

#### First-Minute Local 1-Line Symptom Capture Quick Card

| Production Symptom | Priority Layer | First-Minute Local 1-Line Command (Reproduces Probe & Thresholds) | Red-Line Trigger Threshold |
|---|---|---|---|
| Self-interrupts 200 ms after speaking, or Bluetooth/phone fricatives blur | **L1** | `.venv/bin/python scripts/omni_lab.py run C01 --trace --lang en` (also check gateway capture with `ffprobe -show_streams call.wav`) | $\mathrm{ERLE}<10\ \mathrm{dB}$ or effective BW $\le 4\ \mathrm{kHz}$ |
| Mandarin lexical tones flatten, or streaming playback clicks periodically | **L2** | `.venv/bin/python scripts/omni_lab.py run C02 --trace --lang en` (pair with `omni_lab.py audio ch03 --lang en` blind listening) | $f_0\ \mathrm{RMSE}>80\ \mathrm{cents}$ or $\mathrm{Click}_{\mathrm{dB}}>-30\ \mathrm{dB}$ |
| AV lip sync drifts after 3 s, or 15-min streams scramble | **L3** | `.venv/bin/python scripts/omni_lab.py run C03 --trace --lang en` | Offset outside EBU R37 `[-60,+40] ms` or RoPE lag error |
| Longer CoT scores worse, GRPO stalls, or TTS drones robotically | **L4** | `.venv/bin/python scripts/omni_lab.py run C04 --trace --lang en` | Zero-var $>35\%$, $\alpha_{\mathrm{aud}}<15\%$, or WER↓ while MOS collapses |
| Repeats unplayed text after barge-in, stale tool leaks, or `>1.3 s` pauses | **L5** | `.venv/bin/python scripts/omni_lab.py run C05,C06 --trace --lang en` | $\rho_{\mathrm{phantom}}>15\%$, stale-gen leaks $>0$, or $p95>800\ \mathrm{ms}$ |
| Offline RTF looks fine yet queues grow, quantized SER drops, or bills 5× | **L6** | `.venv/bin/python scripts/omni_lab.py run C07,C08 --trace --lang en` | $\mathrm{RTF}_{\mathrm{hop}}\ge 1.0$, SER drop $>3\ \mathrm{pp}$, or cache hit $<40\%$ |

![Fig. 141 Six-Layer End-to-End Voice & Omni Agent Fault Triage Topology](../figures_en/fig141_concept_six_layer_triage_map.png)

**Three-Step Guide to Fig. 141 (Z-Shaped Six-Layer Triage Flow)**:

1. **Start at the left red entry gate**: Run isolation probes strictly left to right along the physical signal chain. Advance on the green `Pass` arrow at each **`Probe OK?`** diamond; branch immediately down the red `Fail` arrow for targeted fixes.
2. **Trace the Z-path across all six gates**: Top row `L1 Capture & AEC` → `L2 Front-End & Codec` → `L3 Backbone & TMRoPE`, returning along the bottom row `L4 Forgetting & RL` → `L5 Duplex & FSM` → `L6 Serving & Quantization`. Launch only when all six gates turn green.
3. **Verify 1:1 alignment**: **Fig. 141**, **Fig. 84(a)**, [`cascade_triage.py`](../codes/chapters/appendix_b/core/cascade_triage.py), and §22.3.2 share identical `L1–L6` names and causal precedence.

<a name="sec-22-3-1"></a>

### 22.3.1 Quantitative Triage Criterion Equations (Synchronized with Ch 18/19 Notation)

These eight equations power the automated on-call engine [`cascade_triage.py`](../codes/chapters/appendix_b/core/cascade_triage.py), each paired with inline symbols and a 30-second verification:

**(1) Layer 1 echo self-trigger criterion & high-frequency fricative retention** (aligned with Ch 10 §10.3.3 and Appendix A ERLE power; array handoff in Ch 18 §18.1):

$$P_{\mathrm{echo}} = P_{\mathrm{ref}}\,10^{-\mathrm{ERLE}_{\mathrm{dB}}/10} \ge \theta_{\mathrm{vad}}, \qquad \eta_{\mathrm{fric}}(f_c) = \frac{\sum_{f_k \in [f_1, f_2],\, f_k \le f_c} |X[k]|^2}{\sum_{f_k \in [f_1, f_2]} |X[k]|^2} \tag{22-1}$$

where $P_{\mathrm{ref}}$ is downlink loudspeaker reference power, $\mathrm{ERLE}_{\mathrm{dB}}$ is Echo Return Loss Enhancement, $\theta_{\mathrm{vad}}$ is uplink VAD threshold, $[f_1, f_2] = [4.0, 7.5]\ \mathrm{kHz}$ is the voiceless fricative band, $f_c$ is channel cutoff, and $|X[k]|^2$ is spectral power. **30-second check**: With $P_{\mathrm{ref}}=1.0, \theta_{\mathrm{vad}}=0.05$, healthy AEC (`24 dB`) gives $P_{\mathrm{echo}}=0.0040 < 0.05$; bypassed AEC (`3 dB`) jumps to $0.5012$ (`10×` above threshold, causing self-interruption); PSTN $f_c = 3.4\ \mathrm{kHz} < 4.0\ \mathrm{kHz}$ forces $\eta_{\mathrm{fric}} = 0$.

**(2) Layer 2 tonal pitch RMSE in cents & streaming chunk-boundary click level** (aligned with Rule N6 lowercase $f_0$; power uses $10\log_{10}$, amplitude steps use $20\log_{10}$):

$$\mathrm{RMSE}_{\mathrm{cents}} = \sqrt{\frac{1}{N}\sum_{t=1}^{N}\left(1200\log_2\frac{\hat{f}_0[t]}{f_0[t]}\right)^2}, \qquad \mathrm{Click}_{\mathrm{dB}} = 20\log_{10}\!\big\lvert y[M] - y[M-1]\big\rvert \tag{22-2}$$

where $f_0[t], \hat{f}_0[t]$ are true and reconstructed frame-$t$ pitch ($\mathrm{Hz}$), $N$ is voiced frame count, $1200\ \mathrm{cents}=1$ octave, and $y[M], y[M-1]$ are adjacent samples across a chunk seam. **30-second check**: A phase-inverted step $|\Delta y| = |(-0.85)-0.85| = 1.70$ produces $\mathrm{Click}_{\mathrm{dB}} = +4.61\ \mathrm{dB}$; adding 10 ms complementary Hann OLA suppresses excess step level to `-54.04 dB`.

**(3) Layer 3 3D TMRoPE integer truncation drift & unified AV sync convention** (synchronized with Ch 8 Eq. `(8-7)`, Ch 11 §11.4.2, and Ch 19 Eq. `(19-4)`):

$$\Delta t_{\mathrm{skew}}(k) = \big\lvert k\cdot 500 - k\cdot \lfloor 500 / 40 \rfloor \cdot 40 \big\rvert = 20\,k\ \mathrm{ms} \tag{22-3}$$

where $k \in \mathbb{Z}_{\ge 0}$ indexes 2 fps video frames ($500\ \mathrm{ms}$ spacing) and $40\ \mathrm{ms}$ is the 3D TMRoPE wall-clock tick (exact spacing `12.5` ticks; flooring to `12` ticks loses `20 ms` per frame). **30-second check**: By frame $k=9$ (5 s), drift accumulates to $20\times 9 = 180\ \mathrm{ms}$—three times EBU R37's `60 ms` bound; rounding absolute wall-clock timestamps caps error at `20 ms`.

> **Unified ITU-R BT.1359 vs. EBU R37 Sign Convention**: Ch 8 Eq. `(8-7)`, Ch 11, Ch 19 Eq. `(19-4)`, and this appendix all define **audio lead** $\Delta_{\mathrm{AV}} = \Delta_{\mathrm{sync}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$ (negative = audio lags, positive = audio leads), yielding ITU-R BT.1359 detectability `[-125, +45] ms` and strict avatar EBU R37 `[-60, +40] ms`. Cross-correlation lag $\tau_{\mathrm{lag}} = t_{\mathrm{aud}} - t_{\mathrm{vid}} = -\Delta_{\mathrm{AV}} \in [-45, +125]\ \mathrm{ms}$ simply flips the sign on the exact same asymmetric window.

**(4) Layer 4 GRPO zero-variance collapse & Audio-CoT attention dilution** (synchronized with Ch 7 §7.4 and Ch 13 §13.2):

$$P_{\mathrm{collapse}}(p, G) = p^G + (1 - p)^G, \qquad \alpha_{\mathrm{aud}}(L_{\mathrm{cot}}) = \frac{N_{\mathrm{aud}}}{N_{\mathrm{aud}} + L_{\mathrm{cot}}} \tag{22-4}$$

where $p$ is per-rollout binary pass rate, $G$ is group size, $N_{\mathrm{aud}}$ is input audio token count, $L_{\mathrm{cot}}$ is text CoT length, and $\alpha_{\mathrm{aud}}$ is uniform-weight baseline audio attention share (actual attention can drop lower). **30-second check**: For $G=8$, $p=0.50 \implies P_{\mathrm{collapse}}=0.78\%$, while easy prompts $p=0.95 \implies 66.34\%$; for $N_{\mathrm{aud}}=100$ vs. $L_{\mathrm{cot}}=900$, $\alpha_{\mathrm{aud}}$ falls from `71.43%` (short CoT) to `10.00%`.

**(5) Layer 5 faster-than-real-time phantom share & generation-fencing predicate** (synchronized with Ch 10 Eq. `(10-2)` and §10.3):

$$\begin{aligned}
\rho_{\mathrm{phantom}} &= \frac{t_{\mathrm{barge}} / \mathrm{RTF}_{\mathrm{tts}} - t_{\mathrm{barge}}}{t_{\mathrm{barge}} / \mathrm{RTF}_{\mathrm{tts}}} = 1 - \mathrm{RTF}_{\mathrm{tts}}, \\
\mathrm{Accept}(e) &\iff \bigl(\sigma_j \neq \mathrm{cancelled}\bigr) \land \Bigl(\bigl(b_{\mathrm{fork}} = 1\bigr) \lor \bigl(r = g_j\bigr)\Bigr)
\end{aligned} \tag{22-5}$$

where $\mathrm{RTF}_{\mathrm{tts}} < 1$ is streaming TTS real-time factor, $t_{\mathrm{barge}}$ is user barge-in time, and event $e=(j,r,b_{\mathrm{fork}})$ carries task status $\sigma_j$, read-only fork flag $b_{\mathrm{fork}}=1$, callback epoch $r$, and active generation $g_j$. **30-second check**: At $\mathrm{RTF}_{\mathrm{tts}}=0.15$, interrupting at $0.90\ \mathrm{s}$ finds $6.00\ \mathrm{s}$ already generated ($\rho_{\mathrm{phantom}} = 85\%$); pivoting to $g_j=2$ silently drops stale $r=1$ callbacks.

**(6) Layer 5 serial multi-stage V2V variance decomposition**: End-to-end serial latency $L_{\mathrm{V2V}}=\sum_{m=1}^M L_m$ must be summed before taking quantiles; with finite variances, independent stage variances add cleanly. Note that independent right-skewed stages do not strictly guarantee total median exceeds the sum of stage medians (for instance, two independent stages taking `1` with `90%` probability and `10` with `10%` both yield median `2` either way):

$$\operatorname{Var}(L_{\mathrm{V2V}}) = \sum_{m=1}^{M}\operatorname{Var}(L_m), \qquad s_m^{\mathrm{var}} = \frac{\operatorname{Var}(L_m)}{\operatorname{Var}(L_{\mathrm{V2V}})} \tag{22-6}$$

where $L_m$ is stage-$m$ random latency, $M$ is stage count (`5` for cascade), and $s_m^{\mathrm{var}}$ is stage-$m$ variance share. **30-second check**: In `E22-10` cascade $p95=1{,}297.0\ \mathrm{ms}$, LLM (`46.9%`) and VAD (`35.6%`) drive `82.5%` of total variance, while network RTT accounts for just `1.9%`.

**(7) Layer 6 multi-turn prefix-cache miss $O(K^2)$ billing law** (synchronized with Ch 10 §10.4, all prices in `USD`):

$$\begin{aligned}
C_{\mathrm{miss}} &= \frac{K(K+1)}{2}\,\Delta N\, p_{\mathrm{in}} + K\, N_{\mathrm{out}}\, p_{\mathrm{out}}, \\
C_{\mathrm{hit}} &= K\,\Delta N\, p_{\mathrm{in}} + \frac{K(K-1)}{2}\,\Delta N\, p_{\mathrm{cache}} + K\, N_{\mathrm{out}}\, p_{\mathrm{out}}
\end{aligned} \tag{22-7}$$

where $K$ is turn count, $\Delta N$ and $N_{\mathrm{out}}$ are new audio input and output tokens per turn, and $p_{\mathrm{in}}, p_{\mathrm{cache}}, p_{\mathrm{out}}$ are uncached input, cached input, and output prices (`USD/token`). **30-second check**: Across $K=20$ turns, cache misses rebill $20\times 21/2 = 210$ input chunks (vs. 20 fresh chunks), spiking cost from `0.0921 USD/min` to `0.5424 USD/min` (`5.89×`).

**(8) Layer 6 commercial API vs. self-hosted GPU cluster monthly break-even volume** (synchronized with Ch 10 §10.4, `USD`):

$$M^* = \frac{F_{\mathrm{mo}}}{c_{\mathrm{api}} - c_{\mathrm{self}}}\quad (\mathrm{min/month}) \tag{22-8}$$

where $F_{\mathrm{mo}}$ is monthly fixed cluster depreciation and ops cost (`USD`), $c_{\mathrm{api}}$ is blended API rate (`USD/min`), and $c_{\mathrm{self}}$ is self-hosted marginal compute cost (`USD/min`). **30-second check**: $F_{\mathrm{mo}}=18{,}000\ \mathrm{USD},\ c_{\mathrm{api}}=0.045\ \mathrm{USD/min},\ c_{\mathrm{self}}=0.005\ \mathrm{USD/min} \implies M^* = 18{,}000/0.04 = 450{,}000\ \mathrm{min/month}$.

![Fig. 84 Six-Layer Voice Agent Fault Attribution, Latency Budget & Variance Decomposition](../figures_en/fig84_appb_fault_triage_latency_budget.png)

**Three-Step Guide to Fig. 84**:

1. **Locate the root layer in Panel `(a)`**: Columns show observed symptoms, rows show `L1–L6`, and shading shows attribution confidence (diagonal `0.92–0.98`). "Self-interruption echo" scores `0.95` at `L1` vs. `0.75` at `L5`, reminding engineers to clear `L1` echo before touching `L5` FSM thresholds.
2. **Inspect the rust cascade bars in Panel `(b)` (`E22-10`)**: Five-stage cascade hits $p95 = 1{,}297.0\ \mathrm{ms}$, with `82.5%` of total variance concentrated in LLM first-token (`46.9%`) and silence VAD (`35.6%`), while network RTT is only `1.9%`.
3. **Avoid misreading the `72.8%` teal bar**: Native full-duplex removes silence VAD wait and slashes $p95$ to `363.3 ms`. Because total variance shrinks by over an order of magnitude, unchanged network jitter surfaces as the largest remaining slice—network quality did not worsen.

The table below unifies all **three V2V latency benchmarks** across the book (matching [Overview](00_overview.md) and [Chapter 10](10_voice-agent-engineering.md)):

| Book V2V Benchmark Regime | Chapters & Exercises | Representative Latencies | Modeling Assumption & Engineering Scope |
|---|---|---|---|
| **Regime 1: 5-stage pedagogical sum** | [Quickstart](00a_quickstart.md), [Ch 1](01_problem-definition.md) | Cascade `1,150 ms` vs. Duplex `320 ms` | Static non-overlapping sum for order-of-magnitude intuition |
| **Regime 2: 8-hop serial simulation** | [Ch 10](10_voice-agent-engineering.md) `E10-01/02` | Sum of stage medians `785.0 ms` | 6,000-trial simulation: end-to-end `p50=802.8 ms`, `p95=927.6 ms` |
| **Regime 3: Heavy-tail triage benchmark** | App B `E22-10`, `cascade_triage.py` | Cascade `p50/p95 = 1025.7/1297.0 ms`; Duplex `322.8/363.3 ms` | Lognormal heavy tails (cascade stage-median sum `1001.8 ms`) |

<a name="sec-22-3-2"></a>

### 22.3.2 Six-Layer Voice & Omni Production Triage Matrix (24 Recurring Outages)

#### Layer 1: Acoustics, Client Capture, Echo Cancellation & Transport Bandwidth

| Observable Production Symptom | True Root Cause | Minimal Localization Probe | Engineering Fix |
|---|---|---|---|
| Browser agent self-interrupts ~200 ms after speaking | Chromium Bug 687574: WebAudio direct to `audioContext.destination` bypasses browser AEC reference | Record stereo and compute $\mathrm{ERLE}_{\mathrm{dB}}$ (healthy `>20 dB`; bypassed `<5 dB`) | Route playback via `MediaStreamAudioDestinationNode` into DOM `<audio>` to restore AEC |
| ASR degrades on Bluetooth headsets; `/s, f, sh/` vanish | Bidirectional mic triggers Bluetooth HFP/SCO, dropping to 8 kHz CVSD or 16 kHz mSBC (+150 ms lag) | Inspect `AudioTrackSettings` sample rate & energy above `3.4 kHz` | Prompt switching to device mic + A2DP, or fine-tune for 8 kHz telephony |
| PSTN telephony degrades digits, names, and emotion | G.711 hard bandlimit $300\text{–}3400\ \mathrm{Hz}$ wipes out fricatives and upper harmonics | Compute 4–7.5 kHz retention $\eta_{\mathrm{fric}}$ (PSTN equals `0.0`) | Augment training with 8 kHz bandpass & $\mu$-law; add hotwords & confirmation turns |
| iOS Safari main-thread stutters cause audio crackles | Legacy main-thread `ScriptProcessorNode` or missing hardware `voiceChat` session mode | Measure capture callback jitter (`>30 ms`) and underrun count | Migrate to `AudioWorklet` + lock-free ring buffer; enable `AVAudioSession` voiceChat |

#### Layer 2: Acoustic Front-End, Neural Codec & Streaming Vocoder

| Observable Production Symptom | True Root Cause | Minimal Localization Probe | Engineering Fix |
|---|---|---|---|
| Clean ASR/classification collapses after swapping encoder | HTK vs. Slaney mismatch, or tiny Log-Mel floor $\varepsilon$ skewing CMVN | Run `E21-02/03` to check feature MAE & low $F_1$ peak bin | Pin Mel scale, area-norm flag, and `max(E, 1e-5)` clamp to match checkpoint |
| Reconstructed Mandarin sounds crisp yet tones flatten | Ultra-low-bitrate single-codebook semantic bottleneck erases $f_0$ contours | Measure 4-tone probe $\mathrm{RMSE}_{\mathrm{cents}}$ (collapse `>200 cents`) | Add acoustic RVQ depth, adopt Split-RVQ, or add explicit pitch tokens (Ch 3 §3.3.4) |
| Streaming playback emits regular clicks every 80 ms | Stateless chunk vocoding concatenated directly causes boundary phase steps | Check seam first difference $\mathrm{Click}_{\mathrm{dB}}$ (unbuffered `>0 dB`) | Maintain causal conv ring-state caches across chunks + 10–20 ms Hann OLA |
| Codec stalls with high-pitched metallic buzz | VQ dead codes `>60%`, unshifted even FSQ, or transposed conv kernel non-multiple of stride | Check active codebook ratio (`E21-04`) & periodic high-freq spikes | Enable EMA dead-code reset / pre-shift FSQ; set upsample kernel multiple of stride |

#### Layer 3: Omni LM Backbone, Multi-Stream Scheduling, KV Cache & TMRoPE

| Observable Production Symptom | True Root Cause | Minimal Localization Probe | Engineering Fix |
|---|---|---|---|
| AV lip sync & visual descriptions drift after 3 s | 3D TMRoPE wall-clock coordinates floored instead of rounded (12 vs. 12.5 ticks at 2 fps) | Check 5 s+ skew $\Delta t_{\mathrm{skew}}$ against EBU R37 `[-60,+40] ms` | Round shared wall-clock ticks `round(t_ms / 40)` and audit timestamps end-to-end |
| Long 10–15 min calls suddenly slow, scramble, or OOM | 50 Hz dual-stream KV bloat (`>5 GiB` in 15 min) or eviction missing suffix RoPE shift | Audit KV bytes & post-eviction lag-dot invariance (`E22-06`) | Adopt 12.5 Hz + FP8 KV; apply suffix RoPE shift (`seq_add`) on eviction |
| Wiring Mimi to custom multi-stream LM outputs white noise | `(B, Q, T)` vs. `(B, T, Q)` scrambled by `reshape` or misaligned delay offsets | Single-frame sine codebook loopback (`E21-05`); check decoded SNR | Enforce `np.swapaxes(codes, 1, 2)` globally and assert codebook/time dims |
| Edge engine loses long-range recall at 32k context | Legacy RoPE base $10^4$ used instead of $10^6$, or GQA expanded with `tile` | Run `E21-13` long-lag dot product & `E21-14` GQA head group test | Pin `rope_theta` verbatim from checkpoint config; expand KV heads with `repeat` |

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en&embed=1" data-sim-title="Lab 4 Micro-Simulator: Five-Stage Cascade vs. Native Full-Duplex V2V Tail & Barge-In Rollback">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 4 Five-Stage V2V Tail Latency & Barge-In Rollback Lab
      <span class="sim-embed-sub">Paired with Triage Cards C05/C06: compare cascade vs. duplex p95 distributions, vary TTS RTF for phantom share, and test generation fencing</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Launch Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

#### Layer 4: Pretraining Forgetting, Audio Alignment, RL & Hallucination Pathologies

| Observable Production Symptom | True Root Cause | Minimal Localization Probe | Engineering Fix |
|---|---|---|---|
| Clean ASR works, yet spoken math reasoning drops sharply | Continual pretraining lacked pure-text replay, triggering catastrophic forgetting & Voice Tax | Compare matched text vs. spoken accuracy gap and perplexity drift | Mix `~50%` pure-text replay, freeze text via MoLoRA, or decouple Thinker–Talker |
| Longer thinking chains lower MMAU/MMAR accuracy | Audio-CoT inverted scaling: verbose text dilutes acoustic attention | Measure $\alpha_{\mathrm{aud}}$ across CoT lengths & causal patching (Ch 7) | Cap redundant CoT budget and apply Modality-Grounded Reasoning Distillation (MGRD) |
| Online audio GRPO stalls for thousands of steps; MoE diverges | Skewed prompt difficulty causes zero-variance collapse ($p=0.95 \to 66.3\%$), or routing jitter spikes ratios | Track zero-variance group rate, token ratio spikes, and clip rate | Filter prompts to $0.15 < p < 0.85$ with continuous rewards; use sequence GSPO for MoE |
| Offline TTS WER drops after RL, yet audio sounds robotic | Single-metric WER reward hacking slows speech and flattens prosody for frozen ASR | Plot WER vs. blind MOS / emotion scissors curve (`E22-08`) | Add composite prosody/speaker/emotion rewards and tighten KL anchor to $\pi_{\mathrm{ref}}$ |

#### Layer 5: Full-Duplex FSM, Barge-In Rollback, Async Tools & Real-Time Transport

| Observable Production Symptom | True Root Cause | Minimal Localization Probe | Engineering Fix |
|---|---|---|---|
| Cuts in during 300 ms pauses, or stops on "uh-huh/yeah" | Energy-only 2-state VAD lacks `WAIT` pause buffer & `DUAL` backchannel observation | Measure `Pause TOR` and `BC False Interruption Rate` | Upgrade to 5-state FSM + semantic EOT (`Smart-Turn`) + $K_{\mathrm{int}}\ge 2$ frame gate |
| After barge-in, agent insists it already read point 3 | Faster-than-real-time TTS (`RTF=0.15`) leaves `85%` unplayed phantom text in context | Compare server history vs. client played-ms stamp to compute $\rho_{\mathrm{phantom}}$ | Issue `conversation.item.truncate` at client played-ms stamp & flush playback queue |
| 3 s after pivoting to "Wednesday nonstop," old Tuesday flight returns | Async slow tool callback lacks generation fencing, polluting the new turn | Audit callback request epoch vs. latest user-pivot timestamp | Add `TaskLedger` fence: increment $g_j\leftarrow g_j+1$ on pivot; silently drop $r\ne g_j$ |
| Every module looks fast, yet conversations freeze `>1.3 s` | Serial right-skewed stages amplify $p95/p99$, compounded by missing PLC on drops | Trace stereo OTel spans; decompose 5-stage variance via Eq. `(22-6)` | Attack top-2 variance drivers (LLM chunking & VAD wait) via EOT, speculation, or duplex |

#### Layer 6: Streaming Serving, Heterogeneous Quantization, Edge Deployment & Economics

| Observable Production Symptom | True Root Cause | Minimal Localization Probe | Engineering Fix |
|---|---|---|---|
| Offline `RTF=0.31`, yet live streams pile up timeouts | Divided by overlapping window instead of hop (`E21-08`), or decode hits HBM wall | Recompute hop-normalized $\mathrm{RTF}_{\mathrm{hop}}$; check HBM util & CUDA Graph | Decouple Thinker–Talker, partition SMs, enable CUDA Graph, FP8 & 12.5 Hz codec |
| 6/4-bit quantization keeps translation chrF flat while SER drops | Violates heterogeneous rule: Lexical Blindspot (`2609.26823v2` 6-bit `-3.71 pp`) & vocoder INT4 cliff | Run emotion & 4–7 kHz fricative probes (Red Line 4); audit Hessian sensitivity | LLM FP8/INT8, encoder FP16/W4A8, vocoder final two layers & head locked FP16/FP32 |
| Commercial Realtime API bills surge `5–6×` on long calls | Dynamic per-turn timestamps or changing tool schemas break prefix cache (`O(K^2)` billing) | Audit `cached_tokens` hit rate & per-turn input token growth | Freeze static system prompt prefix, move dynamic state to tail, or evaluate break-even |
| Self-hosted H100 cluster costs more than API after 6 months | Fixed GPU depreciation & MLOps payroll overlooked below break-even volume $M^*$ | Plug fully loaded costs into Eq. `(22-8)`: typical `347k–1,119k min/mo` (`278k–1,071k min/mo` under `h_ha_0` if dual-GPU HA is amortized across workloads) | Use cache-friendly API at low/mid scale; migrate to `vLLM-Omni / VoxServe` past $M^*$ |

<a name="sec-22-3-3"></a>

### 22.3.3 Four-Step On-Call Protocol & Upstream Preemption Thresholds

Production alert storms often light up four or five alarms simultaneously. Follow this **four-step localization protocol** (matching [`cascade_triage.py`](../codes/chapters/appendix_b/core/cascade_triage.py)'s two-tier arbitration: **`L1` physical layer hard-preempts `L2–L6`**; when `L1` is clean, `L2–L6` rank by normalized severity):

1. **Step 1 (Lock L1)**: Capture 30 s stereo audio at the edge gateway to compute $\mathrm{ERLE}_{\mathrm{dB}}$ and effective cutoff; if $\mathrm{ERLE}<10\ \mathrm{dB}$ or bandwidth $\le 4\ \mathrm{kHz}$, freeze downstream tuning and fix the physical channel first.
2. **Step 2 (Lock L2–L3)**: Bypass the LLM with a minimal loopback probe injecting sine sweeps, 4-tone speech, and chunk seams to check Mel MAE, $f_0$ $\mathrm{RMSE}_{\mathrm{cents}}$, $\mathrm{Click}_{\mathrm{dB}}$, axis SNR, and RoPE shift error.
3. **Step 3 (Lock L4–L5)**: Inspect per-call OTel waterfalls via Eq. `(22-6)`, verifying client played-ms truncation ($\rho_{\mathrm{phantom}}$) and tool callback epoch $r = g_j$.
4. **Step 4 (Lock L6)**: Recompute hop-normalized $\mathrm{RTF}_{\mathrm{hop}}$ and HBM concurrency $C_{\max}$, run emotion/fricative probes before shipping quantization, and audit `cached_tokens` against $O(K^2)$ bill shocks.

| Layer | `cascade_triage.py` Production Alert Trigger | §22.4.3 Launch Release Gate | Arbitration & Probe Scope |
|---|---|---|---|
| **L1** | $\mathrm{ERLE} < 10\ \mathrm{dB}$ or effective BW $\le 4.0\ \mathrm{kHz}$ | $\mathrm{ERLE} \ge 20\ \mathrm{dB}$ & intact fricatives | Strictly hard-preempts `L2–L6` |
| **L2** | $\mathrm{Click}_{\mathrm{dB}} > -30\ \mathrm{dB}$ or $f_0$ err $> 80\ \mathrm{cents}$ | Zero clicks & $f_0 < 50\ \mathrm{cents}$ | Ranked in `L2–L6` by severity; `>200` severe collapse |
| **L3** | AV offset outside `[-60, +40] ms`; KV $>0.85$ or RoPE bug | Inside EBU R37 & near-zero lag error | Ranked in `L2–L6` by severity |
| **L4** | GRPO zero-var $>0.35$; $\Delta\mathrm{WER} < -3\ \mathrm{pp}$ & MOS drop $>0.35$ | Text drop $\le 1.5\ \mathrm{pp}$ & blind test pass | Audio-CoT $\alpha_{\mathrm{aud}} < 0.05$ offline `L4` probe |
| **L5** | Phantom $>0.15$ or stale tools $>0$; false barge-in $>25\%$; $p95 > 800\ \mathrm{ms}$ | Leaks $=0$; false barge-in $<5\%$; $p95 \le 400\ \mathrm{ms}$ | Ranked in `L2–L6` by severity |
| **L6** | $\mathrm{RTF}_{\mathrm{hop}} \ge 1.0$; SER drop $>3\ \mathrm{pp}$ & $\lvert\Delta\mathrm{WER}\rvert<1.5$; cache $<40\%$ & $>0.12\ \mathrm{USD/min}$ | $\mathrm{RTF}_{\mathrm{hop}} < 0.70$; SER drop $\le 1.5\ \mathrm{pp}$; cache $\ge 80\%$ | Ranked in `L2–L6` by severity |

> **On-Call Case Study: Quadruple Alert Storm Caused by Browser AEC Bypass**
> After launching a web support agent, four alarms fired together: `60%` barge-in rate, ASR transcribing the agent's own speech, frequent context truncations, and `>1.5 s` lag. Walking Fig. 141 at `L1`, the engineer recorded 30 s stereo audio and measured $\mathrm{ERLE} = 3\ \mathrm{dB} < 10\ \mathrm{dB}$. Tracing audio routing revealed WebAudio connected directly to `audioContext.destination`, bypassing Chromium AEC3. Re-routing through `MediaStreamAudioDestinationNode` into a DOM `<audio>` element restored ERLE to `24 dB` and cleared all four alarms at once.

---

<a name="sec-22-4"></a>

## 22.4 Cross-Chapter Diagnostic Workbook (Standalone Volume III)

> To keep the core chapter focused on intuition and principles without spoiling solutions inline, all **12 zero-GPU exercises (`E22-01–E22-12`)** live in Volume III.
>
- **Open full workbook & solutions**: [Appendix B: Study Paths, Field Map, Fault Triage & Projects Workbook (12 exercises)](../exercises_en/ex22_appendix-guide.md)
- **Verify student implementation**: `.venv/bin/python scripts/omni_lab.py check E22-01` or `check appendix_b`
