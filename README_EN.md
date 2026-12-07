# Omni, Speech & Audio Language Models and Real-Time Voice Agents: From Foundations to Production

🌐 [简体中文](README.md) ｜ **English**

An open-source textbook, zero-GPU runnable laboratory, and interactive course site for beginners, algorithm researchers, and real-time voice systems engineers, structured in the companion style of *Microphone Array Signal Processing*. If you are new to audio and omni-modal foundation models, start in your browser by listening to how low-bitrate quantization reshapes vowels and lexical tones and feeling the one-second latency gap between cascaded pipelines and full-duplex systems, then run the **15-Minute Quickstart** in pure NumPy.

**[Online Course Site (EN)](https://nanless.github.io/omni-language-model-tutorial/site_en/)** · **[Online Site (ZH)](https://nanless.github.io/omni-language-model-tutorial/site/)** · **[15-Minute Zero-GPU Quickstart](chapters_en/00a_quickstart.md)** · **[Overview & 24-Document Roadmap](chapters_en/00_overview.md)** · **[6 Zero-Install Interactive Labs](assets/readme/lab/README_EN.md)** · **[English PDF](dist/omni-lm-tutorial-en.pdf)** · **[Chinese PDF](dist/omni-lm-tutorial.pdf)**

**Complete bilingual edition (Chinese + English): 2 × 24 core documents (Overview + Quickstart + Chapters 0–18 + Appendices A/B/C) · 2 × 7 Layer-2 source-code and GPU reproduction handbooks · 35 zero-GPU pure-NumPy kernels · 331 runnable exercises · 2 × 143 deterministic numbered figures (ZH & EN) · 102 deterministic audition WAV clips (plus 16 CC0/CC-BY real-speech anchor specifications) · 6 zero-install bilingual browser labs · bilingual static sites & tagged A4 PDFs · 141 upstream repositories in a four-layer license lockfile.**

Original code is licensed under the [MIT License](LICENSE); original textbook prose, research handbooks, and instructional figures are licensed under [CC BY-NC-SA 4.0](LICENSE-DOCS).

---

## Run Locally in 3 Commands (No GPU Required)

Open a terminal in the repository root directory containing `requirements.txt` (Python 3.12+ required, 3.13 recommended):

```bash
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m codes.chapters.ch00.quickstart_demo
.venv/bin/python -m unittest discover -s tests -v
```

The second command synthesizes a 16 kHz vowel-formant waveform, computes a 100 Hz Log-Mel spectrogram, demonstrates the bitrate vs. reconstruction SNR trade-off of 25 Hz multi-stage residual vector quantization ($Q = 1\text{--}4$), and compares cascaded (1150 ms) against native full-duplex (320 ms) voice-to-voice latency. When the third command finishes with `OK` across all tests, both the quickstart workbench and build self-checks are verified.

---

## From 1D Waveforms to Real-Time Full-Duplex Agents: Six Core Pillars

Raw microphone waveforms deliver 16,000 to 48,000 samples per second, whereas spoken human language carries only about 3 to 5 text tokens per second. Modern audio, speech, and omni-modal language models bridge this three-order-of-magnitude rate gap while preserving lexical content, speaker timbre, paralinguistic affect, cross-modal spatiotemporal alignment, and sub-second conversational timing.

| Core Pillar | Real-World Problem Solved | Key Principles & Representative Routes | Chapters |
|---|---|---|---|
| **Acoustic Representations & Neural Codecs** | How do we compress high-rate continuous waveforms into low-frame-rate sequences that LLMs can model and reconstruct? | STFT/Mel, HuBERT/WavLM/AuT self-supervised encoders, VQ/RVQ/Split-RVQ/FSQ, Mimi/Qwen-TTS-12Hz, and causal vocoders | Chapters 2–3 |
| **Multi-Stream & Omni-Modal Backbones** | Text, speech, general audio, and video run at different rates; how do we align and emit them synchronously in one model? | Delay Pattern, RQ-Transformer, Thinker–Talker decoupling, 3D TMRoPE, Qwen3/3.5-Omni, and MiMo-Audio | Chapter 4 |
| **Core Auditory & Speech Generation Tasks** | How do we unify recognition, synthesis, translation, emotion, acoustic reasoning, music/SFX, and prompted separation? | LLM-ASR/RNN-T/Hibiki, AR+OT-CFM TTS, Audio CoT & inverted scaling, audio mechanistic interpretability, LTX-2, and SAM Audio | Chapters 5–8 |
| **Full-Duplex Dialogue & Voice Agents** | How do we separate listener backchannels from true barge-in while pushing end-to-end latency near 300 ms? | L0–L3 full-duplex hierarchy, Moshi/PersonaPlex/MiniCPM-o 4.5, Smart-Turn EOT, WebRTC/Gander, barge-in rollback, and `$/min` unit economics | Chapters 9–10 |
| **Training, RL & Streaming Edge Deployment** | How do we prevent "speech tax" forgetting, break acoustic bottlenecks with RL, and fit models onto edge hardware? | Emilia data pipeline, DPO/GRPO/GSPO/DiffRO/DuplexPO, vLLM-Omni/VoxServe, few-step distillation, and three-subsystem heterogeneous quantization | Chapters 11–12 |
| **Objective Evaluation, Safety & Frontiers** | How do we avoid evaluation pitfalls and judge bias while connecting to mic arrays, continuous/diffusion LMs, watermarks, and vertical acoustics? | Four evaluation red lines, six like-for-like SOTA matrices, mic-array bridging, CALM/DIFFA-2, AudioSeal/partial forgery localization, and tonal/clinical/bioacoustics | Chapters 13–18 |

---

## Four Pedagogical Design Highlights

- **15-Minute Zero-GPU Entry + Four-Gate Linear Progression**: Start by hearing RVQ distortion and the one-second latency wall in zero-install browser labs, then advance linearly through Chapter 0 **Gate 1A (sampling & probability) -> Gate 1B (time–frequency, convolution & attention/TMRoPE) -> Gate 2 (VQ/RVQ/FSQ, CTC, delay patterns & OT-CFM)**. Advanced **Gate 3** tools—RL proofs, discrete diffusion ELBO, FOA spatial acoustics, and queueing theory—are isolated in Appendix C for on-demand lookup.
- **No-Skip Five-Step Derivations + 35 Zero-GPU Pure-NumPy Kernels**: Every core equation begins with physical or information-theoretic intuition and a minimal hand-worked example before expanding step by step and cross-checking against pure-NumPy kernels. Heavy GPU recipes, upstream source line numbers, and the 141-repository license lockfile are cleanly separated into **7 Layer-2 source reproduction handbooks**.
- **6 Interactive Labs & 102 Deterministic Audio Clips Focused on Failure Modes**: Controlled synthetic audio and one-click counterexample toggles let readers hear Mandarin tone collapse at ultra-low bitrates, cafe backchannel false barge-in, GRPO zero-variance collapse, vocoder INT4 metallic buzzing, and stereo-to-mono spatial collapse firsthand.
- **Four Evaluation Red Lines & Reproducible Engineering Gates**: Inherits the companion book's static course site, offline MathJax 3.2.2 SVG tagged A4 PDF, three-platform CI, style linter, and zero-tolerance denylist for misattributed arXiv IDs.

---

## Repository Resource Map

- **Overview & 24-Document Roadmap**: [`chapters_en/00_overview.md`](chapters_en/00_overview.md)
- **15-Minute Zero-GPU Quickstart**: [`chapters_en/00a_quickstart.md`](chapters_en/00a_quickstart.md)
- **Single-Source Book Manifest (SSOT)**: [`scripts/book_manifest.json`](scripts/book_manifest.json)
- **141-Repository Lockfile & Four-Layer License Matrix**: [`codes/chapters/ch00/SOURCES.lock.json`](codes/chapters/ch00/SOURCES.lock.json)
- **Date-Stamped Quantitative Benchmarks & Commercial Pricing Snapshot**: [`reports/snapshots/2026-12.json`](reports/snapshots/2026-12.json)
- **Index of 6 Zero-Install Interactive Browser Labs**: [`assets/readme/lab/README_EN.md`](assets/readme/lab/README_EN.md)
- **Algorithm Coverage Matrix & Third-Party Licenses**: [`codes/chapters/ch00/COVERAGE_EN.md`](codes/chapters/ch00/COVERAGE_EN.md) · [`codes/chapters/ch00/THIRD_PARTY_EN.md`](codes/chapters/ch00/THIRD_PARTY_EN.md)
- **Layer-2 Source Code & GPU Reproduction Handbook Index**: [`codes/chapters/ch00/research_en/README.md`](codes/chapters/ch00/research_en/README.md)
- **Long-Term Collaboration & Quality Governance**: [`AGENTS_EN.md`](AGENTS_EN.md)
