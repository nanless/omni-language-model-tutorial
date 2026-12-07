# Omni, Speech & Audio Language Models and Real-Time Voice Agents: From Foundations to Production

🌐 [简体中文](README.md) ｜ **English**

An open bilingual technical monograph, zero-GPU runnable laboratory, and interactive course site for beginners, researchers, and real-time voice systems engineers, structured in the companion style of *Microphone Array Signal Processing*. Start in your browser by hearing low-bitrate quantization flatten Mandarin tones and feeling the one-second cascade latency gap, then run the **15-Minute Quickstart** in pure NumPy. Chapter 0 prepares Gates 1A–2b while Appendix C supplies Gate 3 on demand. The chapters span **codecs, omni backbones, core audio tasks, full-duplex Voice Agents, RL, edge serving, and five frontier extensions**.

**[🚀 15-Minute Zero-GPU Quickstart](chapters_en/00a_quickstart.md)** · **[Interactive English Course →](https://nanless.github.io/omni-language-model-tutorial/site_en/)** · **[🔊 Audition Cases & Failure Contrasts](https://nanless.github.io/omni-language-model-tutorial/site_en/#course-cases)** · **[▶ 1-Click Mel/RVQ Browser Lab](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab01_mel_rvq_codec.html?lang=en)** · **[Monograph PDF](dist/omni-lm-tutorial-en.pdf)** · [Full 24-Doc Roadmap](chapters_en/00_overview.md)

**2 × 24 core documents · 2 × 7 Layer-2 source handbooks · 35 zero-GPU pure-NumPy kernels · 331 runnable exercises · 2 × 143 bilingual numbered figures · 88 per-figure numerical verification reports · 102 deterministic audition WAVs · 6 zero-install bilingual browser labs · 141 indexed upstream repositories** (plus the [15-Minute Quickstart](chapters_en/00a_quickstart.md), on-demand [Appendix C: Advanced Math Toolbox](chapters_en/21_appendix-advanced-math.md), and 16 CC0/CC-BY real-speech anchor specifications)

Original code is licensed under the [MIT License](LICENSE); original textbook prose, research handbooks, and instructional figures are licensed under [CC BY-NC-SA 4.0](LICENSE-DOCS). After cloning or downloading the repository, both the local static course sites—[`site_en/index.html`](site_en/index.html) and [`site/index.html`](site/index.html)—and the tagged A4 monograph PDFs—[`dist/omni-lm-tutorial-en.pdf`](dist/omni-lm-tutorial-en.pdf) and [`dist/omni-lm-tutorial.pdf`](dist/omni-lm-tutorial.pdf)—bundle MathJax SVG offline with zero CDN dependency, so you can read prose, inspect equations, and audition deterministic audio fully offline.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/readme/course-cover-still-en.svg">
  <img alt="Three-stage core mechanism of omni and speech language models: top-left shows a 24 kHz continuous waveform compressed via a 100 Hz Log-Mel spectrogram and Split-RVQ into 12.5 Hz discrete tokens; bottom-left shows Thinker–Talker decoupling, 3D TMRoPE timing, and causal Code2Wav vocoding; right compares a 1150 ms cascaded pipeline against 320 ms native full-duplex interaction (3.59x faster) with backchannels and barge-in rollback." src="assets/readme/course-cover-en.svg">
</picture>

---

## Listen First: Zero-Install Interactive Labs & Audition Contrasts

Before installing Python or downloading any weights, hear the core mechanisms and real failure boundaries directly in your browser:

- **[🔊 Interactive Audition Cases & Failure Contrasts](https://nanless.github.io/omni-language-model-tutorial/site_en/#course-cases)**: Organizes the book's 102 shared-gain deterministic audition WAV clips into switchable A/B cases covering ultra-low-bitrate quantization artifacts and lexical tone collapse, high-CFG OT-CFM metallic clipping, backchannel false barge-in, INT4 vocoder buzzing, and stereo-to-mono spatial collapse.
- **Half-Duplex Cascade (1150 ms) vs. Native Full-Duplex Dual-Stream (320 ms, 3.59× faster)** (paired with [Lab 4](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) and [Chapters 9–10](chapters_en/09_full-duplex-dialogue.md)):

![Timing comparison between a half-duplex cascaded pipeline (1150 ms serial dead air and turn-locked drops) and a native full-duplex dual-stream architecture (synchronized user audio, inner monologue, and system output at 320 ms latency—3.59x faster—with backchannel preservation and barge-in KV rollback)](assets/readme/duplex-compare-en.svg)

All **6 zero-install single-file bilingual browser labs** (each with an in-page language toggle, one-click critical counterexamples, and autoplay strictly disabled; full guide in [`assets/readme/lab/README_EN.md`](assets/readme/lab/README_EN.md)):

| Lab | Live Online (GitHub Pages) | Offline Local File | Core Mechanism & One-Click Failure Counterexample |
|---|---|---|---|
| **Lab 1** | [▶ Mel & RVQ Bitrate-Distortion](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) | [`lab01_mel_rvq_codec.html`](assets/readme/lab/lab01_mel_rvq_codec.html) | Sweep $Q=1\text{--}8$ to audition bitrate vs. distortion; **Counterexample**: $Q=1$ flattens Mandarin four-tone $f_0$ contours |
| **Lab 2** | [▶ Delay Pattern & 3D TMRoPE](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en) | [`lab02_delay_pattern_tmrope.html`](assets/readme/lab/lab02_delay_pattern_tmrope.html) | Compare Flatten / Parallel / Delay / RQ-Depth / 3D TMRoPE; **Counterexample**: flattening 10 min of 75 Hz × 8 codebooks explodes KV cache |
| **Lab 3** | [▶ OT-CFM Flow & Few-Step Distillation](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab03_flow_matching_ode.html?lang=en) | [`lab03_flow_matching_ode.html`](assets/readme/lab/lab03_flow_matching_ode.html) | Compare straight OT-CFM, curved VP-SDE, and 2-step MeanFlow synthesis; **Counterexample**: $w_{\mathrm{cfg}}=8.0$ overshoot clipping / 2-step curved collapse |
| **Lab 4** | [▶ Full-Duplex Barge-In & V2V Latency](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) | [`lab04_duplex_latency_bargein.html`](assets/readme/lab/lab04_duplex_latency_bargein.html) | 1150 ms cascade vs. 320 ms full-duplex 5-state machine & rollback; **Counterexample**: cafe noise + "uh-huh" backchannel triggers false barge-in |
| **Lab 5** | [▶ GRPO/GSPO, DiffRO & Audio RL](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en) | [`lab05_grpo_diffro_alignment.html`](assets/readme/lab/lab05_grpo_diffro_alignment.html) | Zero-variance collapse law $p^G+(1-p)^G$, $T_g$ trade-off & DuplexPO; **Counterexample**: identical rewards zero out gradient / WER reward hacking monotone |
| **Lab 6** | [▶ Heterogeneous Quantization & FOA](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en) | [`lab06_quantization_vram_spatial.html`](assets/readme/lab/lab06_quantization_vram_spatial.html) | H100 `GiB` VRAM/concurrency calculator & binaural FOA compass; **Counterexample**: INT4 vocoder buzz / mono downmix collapses sound image to center |

---

## Run Locally in 3 Commands (No GPU Required)

Open a terminal in the repository root directory containing `requirements.txt`. On macOS or Linux, check `python3 --version` before running the three lines below; if it reports a version older than 3.12, use a newer installed interpreter for the first line (such as `python3.13`). Windows PowerShell commands and setup troubleshooting are documented in the [15-Minute Quickstart](chapters_en/00a_quickstart.md).

```bash
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m codes.chapters.ch00.quickstart_demo
.venv/bin/python -m unittest discover -s tests -v
```

The second command synthesizes a fixed-seed 16 kHz vowel-formant waveform, computes a 100 Hz Log-Mel spectrogram, demonstrates 25 Hz multi-stage residual vector quantization ($Q = 1\text{--}4$, 50–200 bps, lifting Mel reconstruction SNR from 3.35 dB to 9.43 dB), and compares cascaded (1150 ms) against native full-duplex (320 ms, 3.59× faster) voice-to-voice latency. When the third command finishes with `OK` across all tests, both the zero-GPU workbench and cross-chapter self-checks are verified.

To run the 16 Chapter 0 foundation exercises or execute the full cross-platform regression gate next:

```bash
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises
.venv/bin/python scripts/run_portable_ci.py
```

---

## From 1D Waveforms to Real-Time Full-Duplex Agents: Six Core Pillars

Raw microphone waveforms deliver 16,000 to 48,000 samples per second, whereas spoken human language carries only about 3 to 5 text tokens per second. Modern audio, speech, and omni-modal language models bridge this three-order-of-magnitude rate gap while preserving lexical content, speaker timbre, paralinguistic affect, cross-modal spatiotemporal alignment, and sub-second conversational timing.

| Core Pillar | Real-World Problem Solved | Key Principles & Representative Routes | Deliverable & Direct Chapters |
|---|---|---|---|
| **Acoustic Representations & Neural Codecs** | How do we compress high-rate continuous waveforms into low-frame-rate sequences that LLMs can model and reconstruct? | STFT/Mel, HuBERT/WavLM/AuT self-supervised encoders, VQ/RVQ/Split-RVQ/FSQ, Mimi/Qwen-TTS-12Hz, and causal vocoders | Continuous acoustic features & low-rate tokens · [Ch. 2](chapters_en/02_acoustic-frontends-ssl.md) · [Ch. 3](chapters_en/03_neural-codecs-tokenizers.md) |
| **Multi-Stream & Omni-Modal Backbones** | Text, speech, general audio, and video run at different rates; how do we align and emit them synchronously in one model? | Delay Pattern, RQ-Transformer, Thinker–Talker decoupling, 3D TMRoPE, Qwen3/3.5-Omni, and MiMo-Audio | Spatiotemporally aligned multi-stream backbone · [Ch. 4](chapters_en/04_multistream-omni-architectures.md) |
| **Core Auditory & Speech Generation Tasks** | How do we unify recognition, synthesis, translation, emotion, acoustic reasoning, music/SFX, and prompted separation? | LLM-ASR/RNN-T/Hibiki, AR+OT-CFM TTS, Audio CoT & inverted scaling, audio mechanistic interpretability, LTX-2, and SAM Audio | Auditory understanding, controllable TTS & AV generation · [05](chapters_en/05_asr-translation-speaker.md) · [06](chapters_en/06_tts-speech-generation.md) · [07](chapters_en/07_audio-understanding-reasoning.md) · [08](chapters_en/08_music-sfx-av-generation.md) |
| **Full-Duplex Dialogue & Voice Agents** | How do we separate listener backchannels from true barge-in while pushing end-to-end latency near 300 ms? | L0–L3 full-duplex hierarchy, Moshi/PersonaPlex/MiniCPM-o 4.5, Smart-Turn EOT, WebRTC/Gander, barge-in rollback, and `$/min` unit economics | Sub-second voice agent architecture & unit economics · [Ch. 9](chapters_en/09_full-duplex-dialogue.md) · [Ch. 10](chapters_en/10_voice-agent-engineering.md) |
| **Training, RL & Streaming Edge Deployment** | How do we prevent "speech tax" forgetting, break acoustic bottlenecks with RL, and fit models onto edge hardware? | Emilia data pipeline, DPO/GRPO/GSPO/DiffRO/DuplexPO, vLLM-Omni/VoxServe, few-step distillation, and three-subsystem heterogeneous quantization | Scalable training recipes & low-VRAM edge serving · [Ch. 11](chapters_en/11_pretraining-data-rl.md) · [Ch. 12](chapters_en/12_streaming-serving-edge.md) |
| **Objective Evaluation, Safety & Frontiers** | How do we avoid evaluation pitfalls and judge bias while connecting to mic arrays, continuous/diffusion LMs, watermarks, and vertical acoustics? | Four evaluation red lines, six like-for-like SOTA matrices, mic-array bridging, CALM/DIFFA-2, AudioSeal/partial forgery localization, and tonal/clinical/bioacoustics | Selection decision tree & five frontier extensions · [13](chapters_en/13_evaluation-benchmarks-selection.md) · [14](chapters_en/14_spatial-array-enhancement-bridge.md) · [15](chapters_en/15_continuous-and-diffusion-audio-lm.md) · [16](chapters_en/16_safety-watermarking-privacy.md) · [17](chapters_en/17_embodied-av-avatars-gui-agents.md) · [18](chapters_en/18_multilingual-clinical-bioacoustics.md) |

---

## Four Pedagogical Highlights

- **15-Minute Zero-GPU Entry + Four-Gate Linear Math Ladder**: Start with the [Quickstart](chapters_en/00a_quickstart.md) and zero-install browser labs to build auditory intuition, then progress linearly through [Chapter 0](chapters_en/00_math-foundations.md)—**Gate 1A (sampling & probability) → Gate 1B (time–frequency, convolution & attention/TMRoPE) → Gate 2a/2b (VQ/RVQ/FSQ, CTC, delay patterns & OT-CFM)**. Advanced **Gate 3** tools—RL proofs, discrete diffusion ELBO, FOA spatial acoustics, and Hessian quantization—sit on demand in [Appendix C](chapters_en/21_appendix-advanced-math.md).
- **Zero-Skip Five-Step Derivations + 35 Pure-NumPy Kernels + 88 Numerical Verification Reports**: Every core equation unpacks via physical/information-theoretic intuition → minimal hand-worked example → step-by-step algebra → figure verification → failure boundary. All **2 × 143 bilingual numbered figures** and **331 runnable exercises** are deterministically script-generated and backed by **88 JSON numerical verification reports**, while heavy multi-GPU recipes, upstream source line numbers, and the 141-repository four-layer license lockfile are cleanly isolated in **[7 Layer-2 source handbooks](codes/chapters/ch00/research_en/README.md)**.
- **6 Interactive Labs & 102 Deterministic Audio Clips Focused on Failure Modes**: Shared-gain synthetic audio and one-click counterexample toggles let readers hear Mandarin lexical tone collapse at ultra-low bitrates, 10-minute flattened KV-cache explosion, cafe backchannel false barge-in, GRPO zero-variance collapse, INT4 vocoder metallic buzzing, and stereo-to-mono spatial collapse firsthand.
- **Four Evaluation Red Lines & Reproducible Engineering Gates**: Combines like-for-like SOTA matrices and date-stamped pricing snapshots ([`reports/snapshots/2026-12.json`](reports/snapshots/2026-12.json)) with bilingual static course sites, tagged A4 PDFs built via offline MathJax 3.2.2 SVG, portable cross-platform CI ([`scripts/run_portable_ci.py`](scripts/run_portable_ci.py)), style linting, and a zero-tolerance denylist for misattributed arXiv IDs.

---

## Complete Curriculum & Reading Paths by Reader Background

| Stage | Scope | Core Topics | Direct Links |
|---|---|---|---|
| **Warm-Up & Progressive Foundations** | Overview, Quickstart, Ch. 0–1 | 15-minute zero-GPU starter lab, linear math Gates 1A/1B/2a/2b, five model boundaries, rate mismatch, and six paradigms | [Overview](chapters_en/00_overview.md) · [Quickstart](chapters_en/00a_quickstart.md) · [Ch. 0 Math](chapters_en/00_math-foundations.md) · [01 Problem Def.](chapters_en/01_problem-definition.md) |
| **Representations, Codecs & Backbones** | Ch. 2–4 | STFT/Mel & speech/audio SSL, VQ/RVQ/Split-RVQ/FSQ & causal vocoders, Delay Pattern / RQ-Transformer / Thinker–Talker / 3D TMRoPE | [02 Front-Ends](chapters_en/02_acoustic-frontends-ssl.md) · [03 Codecs](chapters_en/03_neural-codecs-tokenizers.md) · [04 Omni Backbones](chapters_en/04_multistream-omni-architectures.md) |
| **Core Auditory & Speech Tasks** | Ch. 5–8 | LLM-ASR & simultaneous translation, AR+OT-CFM TTS & zero-shot cloning, Audio CoT & mechanistic interpretability, music/SFX/AV & SAM Audio | [05 ASR & ST](chapters_en/05_asr-translation-speaker.md) · [06 TTS](chapters_en/06_tts-speech-generation.md) · [07 Understanding](chapters_en/07_audio-understanding-reasoning.md) · [08 Music & AV](chapters_en/08_music-sfx-av-generation.md) |
| **Full-Duplex, Training & Production** | Ch. 9–13 | L0–L3 full-duplex & semantic EOT, WebRTC/SIP & `$/min` economics, pre-training & audio RL, disaggregated serving & quantization, evaluation & selection | [09 Full-Duplex](chapters_en/09_full-duplex-dialogue.md) · [10 Voice Agent](chapters_en/10_voice-agent-engineering.md) · [11 Training & RL](chapters_en/11_pretraining-data-rl.md) · [12 Edge Serving](chapters_en/12_streaming-serving-edge.md) · [13 Eval & Selection](chapters_en/13_evaluation-benchmarks-selection.md) |
| **Five Frontier Extensions & Appendices** | Ch. 14–18, App. A/B/C | Mic-array bridge, continuous & discrete-diffusion LMs, safety & watermarking, avatars/GUI/Audio-VLA, tonal/clinical/bioacoustics; notation, triage & Gate 3 math | [14 Spatial](chapters_en/14_spatial-array-enhancement-bridge.md) · [15 Diffusion LM](chapters_en/15_continuous-and-diffusion-audio-lm.md) · [16 Safety](chapters_en/16_safety-watermarking-privacy.md) · [17 Embodied AV](chapters_en/17_embodied-av-avatars-gui-agents.md) · [18 Vertical](chapters_en/18_multilingual-clinical-bioacoustics.md) · [App. A](chapters_en/19_appendix-symbols-math.md) · [App. B](chapters_en/20_appendix-guide.md) · [App. C](chapters_en/21_appendix-advanced-math.md) |

- **Beginners**: Start with the [15-Minute Quickstart](chapters_en/00a_quickstart.md) alongside [Lab 1](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) and [Lab 4](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en). Complete [Gate 1A](chapters_en/00_math-foundations.md#sec-0-1) to unlock [Chapter 1](chapters_en/01_problem-definition.md), then advance linearly through [Gate 1B](chapters_en/00_math-foundations.md#sec-0-2) → [Chapter 2](chapters_en/02_acoustic-frontends-ssl.md) → [Gate 2a](chapters_en/00_math-foundations.md#sec-0-3) → [Chapter 3](chapters_en/03_neural-codecs-tokenizers.md) → [Gate 2b](chapters_en/00_math-foundations.md#sec-0-4) → Chapters 4–13, skipping optional advanced subsections and Appendix C on a first pass.
- **Algorithm & ML Researchers**: Align notation using the [Ch. 0 §0.6 Equation Index](chapters_en/00_math-foundations.md#sec-0-6) and [Appendix A Notation & Tensor Axis Bridge](chapters_en/19_appendix-symbols-math.md), jump into Chapters 3–9, Chapter 11 on audio RL, and frontier Chapters 14–18, and pull [Appendix C Advanced Derivations](chapters_en/21_appendix-advanced-math.md), [Appendix B Field Map](chapters_en/20_appendix-guide.md#sec-20-2), and the [Layer-2 Source & RL Handbooks](codes/chapters/ch00/research_en/README.md) on demand.
- **Voice Agent & Edge Engineers**: Go straight to [Chapter 9 Full-Duplex Dialogue](chapters_en/09_full-duplex-dialogue.md), [Chapter 10 Voice Agent Engineering](chapters_en/10_voice-agent-engineering.md), [Chapter 12 Streaming Serving & Edge](chapters_en/12_streaming-serving-edge.md), [Chapter 13 Evaluation & Selection](chapters_en/13_evaluation-benchmarks-selection.md), the [Appendix B Six-Layer Fault Triage Tree](chapters_en/20_appendix-guide.md#sec-20-3), and [HB-04 Serving, Edge & Voice Agent Manual](codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md).

---

## Complete Repository Resource Map & Dual License

- **24-Document Roadmap & 15-Minute Zero-GPU Quickstart**: [`chapters_en/00_overview.md`](chapters_en/00_overview.md) · [`chapters_en/00a_quickstart.md`](chapters_en/00a_quickstart.md)
- **Index of 6 Zero-Install Bilingual Browser Labs**: [`assets/readme/lab/README_EN.md`](assets/readme/lab/README_EN.md)
- **Layer-2 Source Code & GPU Reproduction Handbooks (7 guides)**: [`codes/chapters/ch00/research_en/README.md`](codes/chapters/ch00/research_en/README.md)
- **22-Suite Zero-GPU NumPy Code, 331 Exercises, 102 Audition WAVs & 88 Reports Index**: [`codes/chapters/README_EN.md`](codes/chapters/README_EN.md) · [`codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md`](codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md)
- **Build, Figure, Site, PDF/UA & CI Scripts Index, SSOT Manifest & Portable CI Gate**: [`scripts/README_EN.md`](scripts/README_EN.md) · [`scripts/book_manifest.json`](scripts/book_manifest.json) · [`scripts/run_portable_ci.py`](scripts/run_portable_ci.py)
- **141-Repo Four-Layer License Lockfile (138 Pinned Real SHAs), `fetch_upstreams.py` Guide & Snapshot**: [`codes/chapters/ch00/upstream/README_EN.md`](codes/chapters/ch00/upstream/README_EN.md) · [`codes/chapters/ch00/SOURCES.lock.json`](codes/chapters/ch00/SOURCES.lock.json) · [`reports/snapshots/2026-12.json`](reports/snapshots/2026-12.json)
- **Algorithm Coverage Matrix & Third-Party License Notice**: [`codes/chapters/ch00/COVERAGE_EN.md`](codes/chapters/ch00/COVERAGE_EN.md) · [`codes/chapters/ch00/THIRD_PARTY_EN.md`](codes/chapters/ch00/THIRD_PARTY_EN.md)
- **Collaboration Governance, Offline Site & Chinese Edition**: [`AGENTS_EN.md`](AGENTS_EN.md) · [`site_en/index.html`](site_en/index.html) · [`README.md`](README.md) · [`chapters/`](chapters/00_overview.md) · [`dist/omni-lm-tutorial.pdf`](dist/omni-lm-tutorial.pdf)

Original software and scripts in this repository are licensed under the [MIT License](LICENSE); original textbook prose, research handbooks, and instructional figures are licensed under [CC BY-NC-SA 4.0](LICENSE-DOCS). Third-party open-source references, public audio datasets, and commercial pricing baselines retain their respective original licenses and date-stamped terms.
