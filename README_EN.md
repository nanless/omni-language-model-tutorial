# Omni & Speech Language Model Tutorial: From Foundations to Real-Time Voice Agents

🌐 [简体中文](README.md) ｜ **English**

[![Cutoff: 2026-12-08](https://img.shields.io/badge/Cutoff-2026--12--08-1F5A92)](reports/snapshots/2026-12.json) [![Code: MIT](https://img.shields.io/badge/Code-MIT-237263)](LICENSE) [![Docs: CC BY-NC-SA 4.0](https://img.shields.io/badge/Docs-CC%20BY--NC--SA%204.0-5A554D)](LICENSE-DOCS)

An open bilingual technical monograph, zero-GPU runnable laboratory, and interactive course site for beginners, researchers, and real-time voice engineers, styled after *Microphone Array Signal Processing*. Start in your browser by hearing low-bitrate quantization flatten Mandarin tones, then run the **15-Minute Quickstart** in pure NumPy.

Chapter 0 builds math Gates 1A–2b while Appendix C provides Gate 3 on demand. The 25 chapters cover **codecs, omni backbones, core audio tasks, full-duplex Voice Agents, data engineering & pretraining, multimodal SFT & RL, edge serving, and five frontier extensions**.

**[🚀 15-Minute Zero-GPU Quickstart](chapters_en/00a_quickstart.md)** · **[Interactive English Course →](https://nanless.github.io/omni-language-model-tutorial/site_en/)** · **[🔊 Audition Cases & Failure Contrasts](https://nanless.github.io/omni-language-model-tutorial/site_en/#course-cases)** · **[▶ 1-Click Mel/RVQ Browser Lab](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab01_mel_rvq_codec.html?lang=en)** · **[Monograph PDF](dist/omni-lm-tutorial-en.pdf)** · [Full 25-Doc Roadmap](chapters_en/00_overview.md) · **[HB-07 Capstone](codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)**

**2 × 25 chapters · 2 × 8 Layer-2 handbooks · 35 zero-GPU NumPy kernels · 331 worked exercises · 2 × 143 bilingual figures · 88 JSON reports · 102 shipped WAVs · 6 browser labs · 247 pinned upstream repos**

Includes the [15-Minute Quickstart](chapters_en/00a_quickstart.md), on-demand [Appendix C: Advanced Math Toolbox](chapters_en/21_appendix-advanced-math.md), and 16 planned CC0/CC-BY real-anchor specs. Original code uses the [MIT License](LICENSE); prose, handbooks, and figures use [CC BY-NC-SA 4.0](LICENSE-DOCS).

After cloning, both local static sites—[`site_en/index.html`](site_en/index.html) and [`site/index.html`](site/index.html) (33 HTML pages each: 25 chapters + 8 handbooks)—and both tagged A4 PDFs—[`dist/omni-lm-tutorial-en.pdf`](dist/omni-lm-tutorial-en.pdf) and [`dist/omni-lm-tutorial.pdf`](dist/omni-lm-tutorial.pdf)—bundle offline MathJax SVG with zero CDN dependency.

> **Information Cutoff: 2026-12-08**. This tutorial incorporates only papers, models, benchmarks, pinned repository snapshots, and pricing published on or before 2026-12-08; releases, API changes, or price updates after this date are not included.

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
| **Lab 1** | [▶ Mel & RVQ Bitrate-Distortion](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) | [`lab01_mel_rvq_codec.html`](assets/readme/lab/lab01_mel_rvq_codec.html) | Sweep $Q=1\text{–}8$ to audition bitrate vs. distortion; **Counterexample**: $Q=1$ flattens Mandarin four-tone $f_0$ contours |
| **Lab 2** | [▶ Delay Pattern & 3D TMRoPE](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en) | [`lab02_delay_pattern_tmrope.html`](assets/readme/lab/lab02_delay_pattern_tmrope.html) | Compare Flatten / Parallel / Delay / RQ-Depth / 3D TMRoPE; **Counterexample**: flattening 10 min of 75 Hz × 8 codebooks explodes KV cache |
| **Lab 3** | [▶ OT-CFM Flow & Few-Step Distillation](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab03_flow_matching_ode.html?lang=en) | [`lab03_flow_matching_ode.html`](assets/readme/lab/lab03_flow_matching_ode.html) | Compare straight OT-CFM, curved VP-SDE, and 2-step MeanFlow synthesis; **Counterexample**: $w_{\mathrm{cfg}}=8.0$ overshoot clipping / 2-step curved collapse |
| **Lab 4** | [▶ Full-Duplex Barge-In & V2V Latency](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) | [`lab04_duplex_latency_bargein.html`](assets/readme/lab/lab04_duplex_latency_bargein.html) | 1150 ms cascade vs. 320 ms full-duplex 5-state machine & rollback; **Counterexample**: cafe noise + "uh-huh" backchannel triggers false barge-in |
| **Lab 5** | [▶ GRPO/GSPO, DiffRO & Audio RL](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en) | [`lab05_grpo_diffro_alignment.html`](assets/readme/lab/lab05_grpo_diffro_alignment.html) | Zero-variance collapse law $p^G+(1-p)^G$, $T_g$ trade-off & DuplexPO; **Counterexample**: identical rewards zero out gradient / WER reward hacking monotone |
| **Lab 6** | [▶ Heterogeneous Quantization & FOA](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en) | [`lab06_quantization_vram_spatial.html`](assets/readme/lab/lab06_quantization_vram_spatial.html) | H100 `GiB` VRAM/concurrency calculator & binaural FOA compass; **Counterexample**: INT4 vocoder buzz / mono downmix collapses sound image to center |

---

## Run Locally in 3 Commands (No GPU Required)

Open a terminal in the repo root containing `requirements.txt`. On macOS or Linux, check `python3 --version` first; if below 3.12, use a newer interpreter (e.g., `python3.13`). Windows PowerShell steps are in the [15-Minute Quickstart](chapters_en/00a_quickstart.md).

```bash
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m codes.chapters.ch00.quickstart_demo
.venv/bin/python -m unittest discover -s tests -v
```

The second command synthesizes a fixed-seed 16 kHz formant waveform, computes a 100 Hz Log-Mel spectrogram, and runs 25 Hz RVQ ($Q = 1\text{–}4$, 50–200 bps, lifting Mel SNR from 3.35 dB to 9.43 dB).

It also compares cascaded (1150 ms) against native full-duplex (320 ms, 3.59× faster) voice-to-voice latency. When all unit tests finish with `OK`, both the zero-GPU workbench and cross-chapter checks are verified.

To run the 16 Chapter 0 foundation exercises or execute the full cross-platform regression gate next:

```bash
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises
.venv/bin/python scripts/run_portable_ci.py
```

---

## From 1D Waveforms to Real-Time Full-Duplex Agents: Six Core Pillars

Raw microphone waveforms run at 16,000–48,000 samples/s, whereas human speech carries only 3–5 text tokens/s. Modern audio and omni-modal LMs bridge this three-order-of-magnitude rate gap while preserving lexical meaning, timbre, paralinguistics, spatiotemporal alignment, and sub-second timing.

| Core Pillar | Real-World Problem Solved | Key Principles & Representative Routes | Deliverable & Direct Chapters |
|---|---|---|---|
| **Acoustic Representations & Neural Codecs** | How do we compress high-rate continuous waveforms into low-frame-rate sequences that LLMs can model and reconstruct? | STFT/Mel, HuBERT/WavLM/AuT self-supervised encoders, VQ/RVQ/Split-RVQ/FSQ, Mimi/Qwen-TTS-12Hz, and causal vocoders | Continuous acoustic features & low-rate tokens · [Ch. 2](chapters_en/02_acoustic-frontends-ssl.md) · [Ch. 3](chapters_en/03_neural-codecs-tokenizers.md) |
| **Multi-Stream & Omni-Modal Backbones** | Text, speech, general audio, and video run at different rates; how do we align and emit them synchronously in one model? | Delay Pattern, RQ-Transformer, Thinker–Talker decoupling, 3D TMRoPE, Qwen3/3.5-Omni, and MiMo-Audio | Spatiotemporally aligned multi-stream backbone · [Ch. 4](chapters_en/04_multistream-omni-architectures.md) |
| **Core Auditory & Speech Generation Tasks** | How do we unify recognition, synthesis, translation, emotion, acoustic reasoning, music/SFX, and prompted separation? | LLM-ASR/RNN-T/Hibiki, AR+OT-CFM TTS, Audio CoT & inverted scaling, audio mechanistic interpretability, LTX-2, and SAM Audio | Auditory understanding, controllable TTS & AV generation · [05](chapters_en/05_asr-translation-speaker.md) · [06](chapters_en/06_tts-speech-generation.md) · [07](chapters_en/07_audio-understanding-reasoning.md) · [08](chapters_en/08_music-sfx-av-generation.md) |
| **Full-Duplex Dialogue & Voice Agents** | How do we separate listener backchannels from true barge-in while pushing end-to-end latency near 300 ms? | L0–L3 full-duplex hierarchy, Moshi/PersonaPlex/MiniCPM-o 4.5, Smart-Turn EOT, WebRTC/Gander, barge-in rollback, and `$/min` unit economics | Sub-second voice agent architecture & unit economics · [Ch. 9](chapters_en/09_full-duplex-dialogue.md) · [Ch. 10](chapters_en/10_voice-agent-engineering.md) |
| **Data, Pretraining, RL & Edge Serving** | How do we curate clean multi-modal data, curb "speech tax" forgetting, align with RL, and serve on edge hardware? | Emilia/YODAS v3 curation & 4-modality pretraining, multimodal SFT & DPO/GRPO/GSPO/DiffRO/DuplexPO, vLLM-Omni/SGLang-Omni/VoxServe, few-step distillation & quantization | Data curation, post-training RL & low-VRAM serving · [Ch. 10a](chapters_en/10a_data-engineering-and-multimodal-pretraining.md) · [Ch. 11](chapters_en/11_sft-preference-and-audio-rl.md) · [Ch. 12](chapters_en/12_streaming-serving-edge.md) |
| **Objective Evaluation, Safety & Frontiers** | How do we avoid judge bias while connecting to mic arrays, continuous/diffusion LMs, watermarks, and vertical acoustics? | Four evaluation red lines, 7 like-for-like SOTA matrices (88 datasets + 88 benchmarks + 17 closed-source systems), `L01–L25` license gotchas, mic-array bridge, CALM/DIFFA-2, AudioSeal & tonal/clinical/bioacoustics | Selection decision tree & five frontier extensions · [13](chapters_en/13_evaluation-benchmarks-selection.md) · [14](chapters_en/14_spatial-array-enhancement-bridge.md) · [15](chapters_en/15_continuous-and-diffusion-audio-lm.md) · [16](chapters_en/16_safety-watermarking-privacy.md) · [17](chapters_en/17_embodied-av-avatars-gui-agents.md) · [18](chapters_en/18_multilingual-clinical-bioacoustics.md) |

---

## Four Pedagogical Highlights

- **15-Minute Zero-GPU Entry + Four-Gate Linear Math Ladder**: Start with the [Quickstart](chapters_en/00a_quickstart.md) and zero-install browser labs to build auditory intuition, then progress linearly through [Chapter 0](chapters_en/00_math-foundations.md)—**Gate 1A (sampling & probability) → Gate 1B (time–frequency, convolution & attention/TMRoPE) → Gate 2a/2b (VQ/RVQ/FSQ, CTC, delay patterns & OT-CFM)**. Advanced **Gate 3** tools—RL proofs, discrete diffusion ELBO, FOA spatial acoustics, and Hessian quantization—sit on demand in [Appendix C](chapters_en/21_appendix-advanced-math.md).
- **Zero-Skip Five-Step Derivations + 35 Pure-NumPy Kernels + 88 Numerical Verification Reports**: Every core equation unpacks via physical/information-theoretic intuition → minimal hand-worked example → step-by-step algebra → figure verification → failure boundary. All **2 × 143 bilingual numbered figures** and **331 worked exercises** are deterministically script-generated and backed by **88 JSON numerical reports**, while heavy multi-GPU recipes, upstream source line numbers, the 247-repository 5-tier four-layer license lockfile, and end-to-end capstones live in **[8 Layer-2 handbooks (`HB-00`–`HB-07`)](codes/chapters/ch00/research_en/README.md)**.
- **6 Interactive Labs & 102 Deterministic Audio Clips Focused on Failure Modes**: Shared-gain synthetic audio and one-click counterexample toggles let readers hear Mandarin lexical tone collapse at ultra-low bitrates, 10-minute flattened KV-cache explosion, cafe backchannel false barge-in, GRPO zero-variance collapse, INT4 vocoder metallic buzzing, and stereo-to-mono spatial collapse firsthand.
- **Four Evaluation Red Lines & Reproducible Engineering Gates**: Combines 7 like-for-like SOTA matrices (including `matrix_7_audiogen_v2a_music_sep`), 88 datasets + 88 benchmarks, 17 closed-source system tech reports, `L01–L25` license gotchas, and date-stamped pricing snapshots ([`reports/snapshots/2026-12.json`](reports/snapshots/2026-12.json)) with 33-page bilingual static sites, 82 synced language-bar docs, offline MathJax 3.2.2 SVG tagged A4 PDFs, portable CI ([`scripts/run_portable_ci.py`](scripts/run_portable_ci.py)), style linting, and a zero-tolerance guard against 21 denylisted arXiv IDs and 6 retired acronyms.

---

## Complete 25-Chapter Curriculum, 8 Layer-2 Handbooks & Concise Reading Paths

| Stage | Scope | Core Topics | Direct Links |
|---|---|---|---|
| **Warm-Up & Progressive Foundations** | Overview, Quickstart, Ch. 0–1 | 15-minute zero-GPU starter lab, linear math Gates 1A/1B/2a/2b, five model boundaries, rate mismatch, and six paradigms | [Overview](chapters_en/00_overview.md) · [Quickstart](chapters_en/00a_quickstart.md) · [Ch. 0 Math](chapters_en/00_math-foundations.md) · [01 Problem Def.](chapters_en/01_problem-definition.md) |
| **Representations, Codecs & Backbones** | Ch. 2–4 | STFT/Mel & speech/audio SSL, VQ/RVQ/Split-RVQ/FSQ & causal vocoders, Delay Pattern / RQ-Transformer / Thinker–Talker / 3D TMRoPE | [02 Front-Ends](chapters_en/02_acoustic-frontends-ssl.md) · [03 Codecs](chapters_en/03_neural-codecs-tokenizers.md) · [04 Omni Backbones](chapters_en/04_multistream-omni-architectures.md) |
| **Core Auditory & Speech Tasks** | Ch. 5–8 | LLM-ASR & simultaneous translation (incl. `§5.3`), AR+OT-CFM TTS & zero-shot cloning, Audio CoT & mechanistic interpretability, music/SFX/AV & SAM Audio | [05 ASR & ST](chapters_en/05_asr-translation-speaker.md) · [06 TTS](chapters_en/06_tts-speech-generation.md) · [07 Understanding](chapters_en/07_audio-understanding-reasoning.md) · [08 Music & AV](chapters_en/08_music-sfx-av-generation.md) |
| **Full-Duplex, Data, RL & Production** | Ch. 9–13 (incl. `10a`) | L0–L3 full-duplex & semantic EOT, WebRTC/SIP & `$/min` economics, **`10a` audio data engineering & multimodal pretraining**, **`11` multimodal SFT & audio RL**, disaggregated serving & quantization, 7 SOTA matrices & `L01–L25` selection tree | [09 Full-Duplex](chapters_en/09_full-duplex-dialogue.md) · [10 Voice Agent](chapters_en/10_voice-agent-engineering.md) · [10a Data & Pretraining](chapters_en/10a_data-engineering-and-multimodal-pretraining.md) · [11 SFT & RL](chapters_en/11_sft-preference-and-audio-rl.md) · [12 Edge Serving](chapters_en/12_streaming-serving-edge.md) · [13 Eval & Selection](chapters_en/13_evaluation-benchmarks-selection.md) |
| **Five Frontier Extensions & Appendices** | Ch. 14–18, App. A/B/C | Mic-array bridge, continuous & discrete-diffusion LMs, safety & watermarking, avatars/GUI/Audio-VLA, tonal (`§18.1`)/clinical/bioacoustics; notation, triage & Gate 3 math | [14 Spatial](chapters_en/14_spatial-array-enhancement-bridge.md) · [15 Diffusion LM](chapters_en/15_continuous-and-diffusion-audio-lm.md) · [16 Safety](chapters_en/16_safety-watermarking-privacy.md) · [17 Embodied AV](chapters_en/17_embodied-av-avatars-gui-agents.md) · [18 Vertical](chapters_en/18_multilingual-clinical-bioacoustics.md) · [App. A](chapters_en/19_appendix-symbols-math.md) · [App. B](chapters_en/20_appendix-guide.md) · [App. C](chapters_en/21_appendix-advanced-math.md) |
| **Layer-2 Handbooks (8 Guides)** | `HB-00`–`HB-07` | Codec & model source analyses, training/RL recipes, streaming serving & agents, 331 exercises & 102 WAVs ledger, 88 datasets / 88 benchmarks / `L01–L25` audit, and **NEW `HB-07` End-to-End Full-Duplex Voice Agent & Omni SFT Capstone** | [HB-00 Index](codes/chapters/ch00/research_en/README.md) · [HB-01](codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md) · [HB-02](codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md) · [HB-03](codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md) · [HB-04](codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md) · [HB-05](codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md) · [HB-06](codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md) · [HB-07 Capstone](codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md) |

Concise reading routes (full week-by-week plans and self-check tables live in the [25-Doc Overview](chapters_en/00_overview.md) and [Appendix B](chapters_en/20_appendix-guide.md#sec-20-1)):

- **Track A · Weekend Architecture Sprint**: Complete the [15-Minute Quickstart](chapters_en/00a_quickstart.md) plus [Lab 1](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) and [Lab 4](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en), then read [Gate 1A](chapters_en/00_math-foundations.md#sec-0-1) → [Ch. 1](chapters_en/01_problem-definition.md) → [Ch. 9–10](chapters_en/09_full-duplex-dialogue.md) → [Ch. 13](chapters_en/13_evaluation-benchmarks-selection.md).
- **Track B · Core Algorithms & Voice Agent Spine**: Advance linearly across Gates 1A–2b and Ch. 0–13 (including **NEW `Ch. 10a`** data engineering & pretraining and refocused **`Ch. 11`** SFT & audio RL), pairing **[Ch. 18 §18.1 (Tonal $f_0$ & Code-Switching)](chapters_en/18_multilingual-clinical-bioacoustics.md#sec-18-1)** as a Track B Core Extension alongside **[Ch. 5 §5.3](chapters_en/05_asr-translation-speaker.md#sec-5-3)**; skip Appendix C on pass one.
- **Track C · Frontier Research & Capstone Deployment**: Build on Track B with Ch. 14–18, [Appendix C Gate 3](chapters_en/21_appendix-advanced-math.md), and all [8 Layer-2 handbooks](codes/chapters/ch00/research_en/README.md), concluding with **[HB-07 End-to-End Full-Duplex Voice Agent & Omni SFT Capstone](codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)**.

---

## Complete Repository Resource Map & Dual License

- **25-Document Roadmap (incl. `10a`) & 15-Minute Zero-GPU Quickstart**: [`chapters_en/00_overview.md`](chapters_en/00_overview.md) · [`chapters_en/00a_quickstart.md`](chapters_en/00a_quickstart.md) · [`chapters_en/10a_data-engineering-and-multimodal-pretraining.md`](chapters_en/10a_data-engineering-and-multimodal-pretraining.md)
- **Index of 6 Zero-Install Bilingual Browser Labs**: [`assets/readme/lab/README_EN.md`](assets/readme/lab/README_EN.md)
- **Layer-2 Source Code & GPU Reproduction Handbooks (8 guides: `HB-00`–`HB-07`)**: [`codes/chapters/ch00/research_en/README.md`](codes/chapters/ch00/research_en/README.md) · [`codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md`](codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)
- **22-Suite Zero-GPU NumPy Code, 331 Exercises, 102 Audition WAVs & 88 Reports Index**: [`codes/chapters/README_EN.md`](codes/chapters/README_EN.md) · [`codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md`](codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md)
- **Build, Figure, Site (33 pages/site), PDF/UA & CI Scripts Index and Canonical Manifest**: [`scripts/README_EN.md`](scripts/README_EN.md) · [`scripts/book_manifest.json`](scripts/book_manifest.json) · [`scripts/run_portable_ci.py`](scripts/run_portable_ci.py)
- **247-Repo 100% Pinned Five-Tier Four-Layer License Lockfile (9 Categories, 185 Default + 62 Opt-In, `L01–L25`) & Snapshot**: [`codes/chapters/ch00/upstream/README_EN.md`](codes/chapters/ch00/upstream/README_EN.md) · [`codes/chapters/ch00/SOURCES.lock.json`](codes/chapters/ch00/SOURCES.lock.json) · [`reports/snapshots/2026-12.json`](reports/snapshots/2026-12.json)
- **Algorithm Coverage Matrix & Third-Party License Notice**: [`codes/chapters/ch00/COVERAGE_EN.md`](codes/chapters/ch00/COVERAGE_EN.md) · [`codes/chapters/ch00/THIRD_PARTY_EN.md`](codes/chapters/ch00/THIRD_PARTY_EN.md)
- **Collaboration Governance, Offline Site & Chinese Edition**: [`AGENTS_EN.md`](AGENTS_EN.md) · [`site_en/index.html`](site_en/index.html) · [`README.md`](README.md) · [`chapters/`](chapters/00_overview.md) · [`dist/omni-lm-tutorial.pdf`](dist/omni-lm-tutorial.pdf)

Original software and scripts in this repository are licensed under the [MIT License](LICENSE); original textbook prose, research handbooks, and instructional figures are licensed under [CC BY-NC-SA 4.0](LICENSE-DOCS). Third-party open-source references, public audio datasets, and commercial pricing baselines retain their respective original licenses and date-stamped terms.
