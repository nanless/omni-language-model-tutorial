# Omni & Speech Language Model Tutorial: From Foundations to Real-Time Voice Agents

🌐 [简体中文](README.md) ｜ **English**

[![Cutoff: 2026-12-25](https://img.shields.io/badge/Cutoff-2026--12--25-1F5A92)](reports/snapshots/2026-12.json) [![Code: MIT](https://img.shields.io/badge/Code-MIT-237263)](LICENSE) [![Docs: CC BY-NC-SA 4.0](https://img.shields.io/badge/Docs-CC%20BY--NC--SA%204.0-5A554D)](LICENSE-DOCS)

An open bilingual textbook, zero-GPU runnable laboratory, and interactive course site for beginners, researchers, and real-time voice engineers, modeled on *Microphone Array Signal Processing*.

Before diving into equations, hear in your browser how heavy compression flattens Mandarin tones and feel the 830 ms gap between the two simulated responses in Lab 4 (1,150 ms and 320 ms), then run the **15-Minute Quickstart** in pure NumPy.

Chapter 0 climbs Gates 1A–1B (acoustic sampling, time–frequency analysis, 1D convolutions, and Transformer attention/RoPE). Gates 2a–2b (quantization, CTC, flow matching, and delay patterns) are derived just in time in Chapters 3–6 (indexed in Ch. 0 §0.3.1), while Appendix C holds Gate 3 graduate proofs on demand.

Across 26 chapters, the book spans **front-ends and codecs, multi-stream omni backbones, core audio tasks, full-duplex Voice Agents, data pretraining and audio RL, streaming edge serving, and four frontier extensions**.

**[🚀 15-Minute Zero-GPU Quickstart](chapters_en/00a_quickstart.md)** · **[Interactive English Course →](https://nanless.github.io/omni-language-model-tutorial/site_en/)** · **[🔊 4 Failure-Mode Audio Contrasts](https://nanless.github.io/omni-language-model-tutorial/site_en/#course-cases)** · **[▶ 1-Click Mel/RVQ Browser Lab](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab01_mel_rvq_codec.html?lang=en)** · **[Monograph PDF](dist/omni-lm-tutorial-en.pdf)** · [Full 26-Doc Roadmap](chapters_en/00_overview.md) · **[HB-07 Capstone](codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)** · **[中文版](README.md)**

**26 bilingual core documents · 8 source & capstone handbooks · 36 zero-GPU NumPy kernel modules (58 source files) · 338 worked exercises · 169 bilingual figures · 112 deterministic audition WAVs · 6 zero-install browser labs**

Original code uses the [MIT License](LICENSE); original prose, handbooks, and figures use [CC BY-NC-SA 4.0](LICENSE-DOCS).

The [English site](site_en/index.html) and [Chinese site](site/index.html) bundle offline MathJax SVG with zero CDN dependency. Keep the repository together for offline audio. The [English PDF](dist/omni-lm-tutorial-en.pdf) and [Chinese PDF](dist/omni-lm-tutorial.pdf) support offline reading. Their audio and lab links require a connection.

[New readings by chapter](docs/evidence-review.md#dec-2026) · [Model and API lifecycle notes](codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)

> **Information cutoff: 2026-12-25**. This edition advances the repository lockfile (268 pinned repos), model/API lifecycle baselines, and frontier coverage to 2026-12-25. Check the model version, split, and measurement conditions before reusing a benchmark or cost estimate. The course site pairs with an interactive plain-language glossary and ecosystem dashboard driven from `docs/glossary.md`, `SOURCES.lock.json`, and `reports/snapshots/2026-12.json`, alongside the unified `omni-lab` semantic CLI entrypoint for current chapter numbers.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/readme/course-cover-still-en.svg">
  <img alt="Three-stage core mechanism of omni and speech language models: top-left shows a 24 kHz continuous waveform compressed via a 100 Hz Log-Mel spectrogram and neural codec into 12.5 Hz discrete tokens; bottom-left shows Thinker–Talker decoupling, 3D TMRoPE timing, and a causal vocoder; right compares a 1150 ms cascaded pipeline against 320 ms native full-duplex interaction (3.59x faster) with backchannels and barge-in rollback." src="assets/readme/course-cover-en.svg">
</picture>

---

## Pick Your Starting Point: Three-Track Entry

To help readers choose a starting point in 30 seconds, the book organizes its **Track A–D** study routes into **three top-level entry tracks**:

| Entry Track | Audience & Time | Maps to Track A–D | Starting Point & Core Route |
| :--- | :--- | :--- | :--- |
| **Track 1 · Quick Panorama & Selection** | Product/system architects, engineering leads, and newcomers (**2–3 hours**) | `Track A` starter | Browser audition [Lab 1](assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) & [Lab 4](assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) → [`00a` Quickstart](chapters_en/00a_quickstart.md) → [Ch01](chapters_en/01_problem-definition.md) & [`§1.4.5` Metric/License Card](chapters_en/01_problem-definition.md#sec-1-4-5) → [Ch06](chapters_en/06_multistream-omni-architectures.md) → [Ch09](chapters_en/09_full-duplex-dialogue.md)–[Ch10](chapters_en/10_voice-agent-engineering.md) → [Ch15](chapters_en/15_evaluation-benchmarks-selection.md) |
| **Track 2 · Systematic Core Spine** | Beginners, students, and speech or text-LLM engineers (**no GPU required**) | `Track B` + `Track C` skips | [`00a`](chapters_en/00a_quickstart.md) → [Ch00](chapters_en/00_math-foundations.md) (**Gates 1A → 1B**; use the Dual-Background Skip Table) → [Ch01](chapters_en/01_problem-definition.md)–[Ch03](chapters_en/03_neural-codecs-tokenizers.md) → [Ch04](chapters_en/04_asr-translation-speaker.md)–[Ch06](chapters_en/06_multistream-omni-architectures.md) → **[Ch09](chapters_en/09_full-duplex-dialogue.md)–[Ch10](chapters_en/10_voice-agent-engineering.md) (Full-Duplex & Voice Agents) → [Ch11](chapters_en/11_data-engineering-and-multimodal-pretraining.md)–[Ch13](chapters_en/13_audio-reinforcement-learning.md) (Data/Pretraining, SFT/Preference & Online Audio RL) → [Ch14](chapters_en/14_streaming-serving-edge.md)–[Ch16](chapters_en/16_safety-watermarking-privacy.md) (Serving, Evaluation & Safety)** |
| **Track 3 · Frontier Research & Production** | Researchers, post-training/serving specialists, and production teams | `Track D` + `HB-00`–`HB-07` | [Ch07](chapters_en/07_audio-understanding-reasoning.md)–[Ch08](chapters_en/08_music-sfx-av-generation.md) & four frontier extensions [Ch17](chapters_en/17_continuous-and-diffusion-audio-lm.md)–[Ch20](chapters_en/20_clinical-neuro-and-scientific-acoustics.md) + [Appendix C](chapters_en/23_appendix-advanced-math.md) → **[8 Layer-2/3 Handbooks](codes/chapters/ch00/research_en/README.md)** (`268` SHA-pinned repos) → **[HB-07 End-to-End Capstone](codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)** |

### Track 1 · Quick Panorama & Architecture Selection (2–3 hours)

Build intuition, metric rulers, and trade-off boundaries before touching derivations:

1. **Listen First & Quick Run**: Audition [Lab 1](assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) (Mel/RVQ bitrate vs. Mandarin tone collapse) and [Lab 4](assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) (`1,150 ms` cascade vs. `320 ms` full-duplex and cafe barge-in) in the browser, then run [`00a` Quickstart](chapters_en/00a_quickstart.md) in pure NumPy in 15 minutes.
2. **One-Page Rulers & Cost Ledger**: Read [Chapter 1](chapters_en/01_problem-definition.md) for the 5 model classes, $6{,}000\times$ rate ladder, Paradigms A–F, Voice Tax, and the **[`§1.4.5` 11-Metric & 4-Layer License Quick-Reference Card](chapters_en/01_problem-definition.md#sec-1-4-5)**.
3. **Architecture & Selection**: Skim [Chapter 6](chapters_en/06_multistream-omni-architectures.md) (multi-stream Delay Pattern & Thinker–Talker) → [Chapters 9](chapters_en/09_full-duplex-dialogue.md)–[10](chapters_en/10_voice-agent-engineering.md) (full-duplex & Voice Agent cost/latency) → [Chapter 15](chapters_en/15_evaluation-benchmarks-selection.md) (4 evaluation red lines, `L01–L25` license audit & Pareto selection tree).

### Track 2 · Zero-Basis Systematic Core Spine (No GPU Required)

Progress from raw waveforms to real-time Voice Agents with math introduced right before use:

1. **Foundations & Skip Table**: After [`00a`](chapters_en/00a_quickstart.md), work through [Chapter 0](chapters_en/00_math-foundations.md): **Gate 1A** covers sampling, Gibbs ringing, uniform PCM integral SQNR, and Gibbs' inequality/KL; **Gate 1B** covers STFT, Hann NOLA/COLA, 10-layer SEANet receptive fields, $2\times 2$ attention/GQA, and 1D RoPE (minimal episodic MDP & clipped importance sampling are derived just in time in [Chapter 13 `§13.1`](chapters_en/13_audio-reinforcement-learning.md#sec-13-1)). DSP or pure-text LLM engineers can jump via `Ch00`'s Dual-Background Skip Table (`Track C`).
2. **Representations, Single-Stream Listen/Speak & Omni Backbones**: Study [Chapters 1–3](chapters_en/02_acoustic-frontends-ssl.md) (front-ends & RVQ/FSQ codecs) and [Chapters 4–6](chapters_en/04_asr-translation-speaker.md) (streaming ASR/ST, OT-CFM TTS, and multi-stream Thinker–Talker omni backbones, deriving Gates 2a–2b just in time).
3. **Linear Full-Duplex, Post-Training & Production Spine**: Follow the natural chapter order **[`Ch09` Full-Duplex Turn-Taking & 5-State Machine](chapters_en/09_full-duplex-dialogue.md) → [`Ch10` Voice Agent Engineering](chapters_en/10_voice-agent-engineering.md) → [`Ch11` Data & Pretraining](chapters_en/11_data-engineering-and-multimodal-pretraining.md) → [`Ch12` Multimodal SFT, Anti-Forgetting & Offline Preference](chapters_en/12_multimodal-sft-and-preference.md) → [`Ch13` Online Audio RL (GRPO/GSPO, DiffRO & DuplexPO)](chapters_en/13_audio-reinforcement-learning.md) → [`Ch14` Streaming Quantization](chapters_en/14_streaming-serving-edge.md)–[`Ch16` Evaluation & Safety](chapters_en/16_safety-watermarking-privacy.md)** with zero out-of-order jumps.

### Track 3 · Frontier Research & Production (`Track D` + `HB-00`–`HB-07`)

Built for paper reproduction, source anatomy, multi-GPU post-training, and live deployment:

1. **Understanding, Generation & Frontier Extensions**: Read [Chapters 7–8](chapters_en/07_audio-understanding-reasoning.md) (Audio Reasoning & AV DiT) and the four frontier extensions [Chapters 17–20](chapters_en/17_continuous-and-diffusion-audio-lm.md) (Continuous & Diffusion Audio LMs, Spatial FOA Arrays, Avatars/Audio-VLA, and Clinical/Neural/Industrial Acoustics; safety and watermarking live in core [Chapter 16](chapters_en/16_safety-watermarking-privacy.md)), paired with [Appendix C (Chapter 23)](chapters_en/23_appendix-advanced-math.md) Gate 3 proofs.
2. **Eight Layer-2/3 Handbooks (`268` SHA-Pinned Repos)**: [HB-00 Index](codes/chapters/ch00/research_en/README.md), [HB-01 Codec Anatomy](codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md), [HB-02 ASR/TTS/Omni Recipes](codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md), [HB-03 `ms-swift` / `verl-omni` SFT & RL](codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md), [HB-04 `MiniCPM-o 4.5` / `llama.cpp-omni` / `Gander` Serving](codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md), [HB-05 338 Exercises & 112 WAVs](codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md), and [HB-06 Corpora & License Ledgers](codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md).
3. **End-to-End Capstone**: Open **[HB-07](codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)** for Workshop 1 (sub-400 ms WebRTC Voice Agent with MCP and phantom-context rollback) and Workshop 2 (bilingual data curation, Omni LoRA SFT, and quantized deployment).

---

## Listen First: Zero-Install Audio Contrasts & 6 Browser Labs

Before installing Python or downloading weights, hear the real acoustic bottlenecks of speech and omni models directly in your browser:

- **[🔊 4 Featured A/B Failure Contrasts on the Course Homepage (8 shared-gain WAVs)](https://nanless.github.io/omni-language-model-tutorial/site_en/#course-cases)** — Turn the volume down first. Compare [chunk seams (Ch. 3)](chapters_en/03_neural-codecs-tokenizers.md#sec-3-5), [scripted overlap and interruption (Ch. 9)](chapters_en/09_full-duplex-dialogue.md#sec-9-2), [4/4 and 8/32 bits in the vocoder body and tail (Ch. 14)](chapters_en/14_streaming-serving-edge.md#sec-14-3), and [Mandarin contours and fixed pitch at 192 Hz (Ch. 3)](chapters_en/03_neural-codecs-tokenizers.md#sec-3-3-4).
- **Full 18-Chapter, 112-WAV Audition Catalog + 9 Real Human Voice Clips**: All 112 shared-gain synthetic WAVs (including the 4 homepage pairs) live inline across chapters—yielding 145 inline plus 8 homepage = 153 site `<audio>` players—covering misalignment, Emilia cleaning, reward hacking, metallic clipping, cafe false barge-in, Bluetooth loss, spatial collapse, and clinical/bioacoustic audio, alongside 9 bundled public-domain LibriVox clips in [`assets/audio/real_voice/`](assets/audio/real_voice/MANIFEST.json). Browse the listening map in [Overview Audio Map](chapters_en/00_overview.md#audio-assets) and [HB-05 Exercises & Audio Guide](codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md).
- **Half-Duplex Cascade (1150 ms) vs. Native Full-Duplex (320 ms, 3.59× faster)** (paired with [Lab 4](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) and [Chapters 9–10](chapters_en/09_full-duplex-dialogue.md)):

![Timing comparison between a half-duplex cascaded pipeline (1150 ms serial dead air and turn-locked drops) and a native full-duplex dual-stream architecture (synchronized user audio, inner monologue, and system output at 320 ms latency—3.59x faster—with backchannel preservation and barge-in KV rollback)](assets/readme/duplex-compare-en.svg)

All **6 zero-install single-file bilingual browser labs** include an in-page language switch, one-click failure counterexamples, and autoplay strictly disabled (full guide in [`assets/readme/lab/README_EN.md`](assets/readme/lab/README_EN.md)):

| Lab | Live Online | Offline Local File | What You Can Hear or Verify Firsthand (with Failure Toggle) |
|---|---|---|---|
| **Lab 1** | [▶ Compression & Distortion](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) | [`lab01_mel_rvq_codec.html`](assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) | Sweep codebook depth $Q=1\text{–}8$ and hear voice detail return as bitrate rises; **Failure**: ultra-low bitrate flattens Mandarin tones |
| **Lab 2** | [▶ Multi-Stream Alignment](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en) | [`lab02_delay_pattern_tmrope.html`](assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en) | Step through Flatten, Parallel, Delay Pattern, and 3D time grids; **Failure**: flattening 10 min of multi-codebook audio blows up memory |
| **Lab 3** | [▶ Noise-to-Speech Flow Matching](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab03_flow_matching_ode.html?lang=en) | [`lab03_flow_matching_ode.html`](assets/readme/lab/lab03_flow_matching_ode.html?lang=en) | Compare straight and curved paths at the same step count. Increase guidance to hear overshoot. |
| **Lab 4** | [▶ Walkie-Talkie vs. Live Call](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) | [`lab04_duplex_latency_bargein.html`](assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) | Compare simulated first responses at 1,150 ms and 320 ms. Test backchannels, interruptions and rollback in café noise. |
| **Lab 5** | [▶ Audio RL & Anti-Robot Guard](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en) | [`lab05_grpo_diffro_alignment.html`](assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en) | Check why equal rewards yield zero relative advantage. Compare simulated word errors with prosody. |
| **Lab 6** | [▶ GPU Quantization & 3D Compass](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en) | [`lab06_quantization_vram_spatial.html`](assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en) | Compare quantization at 50k steps and estimate concurrent capacity. Listen to spatial and mono renderings on headphones. |

---

## Run Locally in 3 Commands (No GPU Required)

Use Python 3.12 or later. Run the following commands from the repository root on macOS or Linux. See the [Quickstart](chapters_en/00a_quickstart.md) for PowerShell instructions.

```bash
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m codes.chapters.ch00.first_omni_lab --save-wav
.venv/bin/python -m unittest discover -s tests -v
```

The second command writes `first_vowel.wav` and pools pairs of Mel frames. At 50 Hz with eight codewords per level, the default 127 frames use 150 bps per level, reaching 1.20 kbps at eight levels. Mel reconstruction SNR rises from 6.86 to 15.19 dB in this example.

The 1,150 and 320 ms figures are illustrative latency budgets. For the separate 25 Hz demonstration with four codewords per level and 50–200 bps, run `.venv/bin/python -m codes.chapters.ch00.quickstart_demo`. The third command runs the tests.

To run all 8 zero-GPU foundational math exercises from Chapter 0 next:

```bash
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --lang en
```

---

## From 1D Waveforms to Real-Time Voice Agents: Six Core Problems

Raw microphones emit 16,000–48,000 samples per second, while spoken human meaning flows at roughly 3–5 text tokens per second. Modern speech and omni language models bridge this three-order-of-magnitude rate gap without losing words, speaker timbre, emotional tone, audiovisual sync, or sub-second conversational timing.

| Core Pillar | Real-World Problem Solved | Key Ideas & Representative Methods | Chapters |
|---|---|---|---|
| **Front-Ends & Neural Codecs** | How do we compress fast continuous waveforms into compact sequences that LLMs can model and reconstruct cleanly? | STFT/Mel, self-supervised encoders (HuBERT/WavLM), residual quantization (RVQ/FSQ), and causal vocoders | [Ch. 2](chapters_en/02_acoustic-frontends-ssl.md) · [Ch. 3](chapters_en/03_neural-codecs-tokenizers.md) |
| **Single-Stream Speech & Audio Tasks** | How do we handle streaming ASR, translation, zero-shot TTS, audio reasoning, and music/AV generation? | LLM-ASR & transducers, flow-matching TTS (OT-CFM), audio chain-of-thought, and joint AV diffusion | [04](chapters_en/04_asr-translation-speaker.md) · [05](chapters_en/05_tts-speech-generation.md) · [07](chapters_en/07_audio-understanding-reasoning.md) · [08](chapters_en/08_music-sfx-av-generation.md) |
| **Unified Multi-Stream Omni Backbones** | Text, speech, and video run at very different rates; how can one model align them in time and fuse listening with speaking? | Delay patterns, Thinker–Talker decoupling, and 3D time-aligned rotary embeddings (TMRoPE) | [Ch. 6](chapters_en/06_multistream-omni-architectures.md) |
| **Full-Duplex & Voice Agents** | How does an agent tell polite "uh-huh" backchannels from true barge-in while replying in ~300 ms? | Five-state full-duplex control, semantic endpointing, WebRTC transport, KV rollback, and `$/min` economics | [Ch. 9](chapters_en/09_full-duplex-dialogue.md) · [Ch. 10](chapters_en/10_voice-agent-engineering.md) |
| **Data, SFT, Audio RL & Serving** | How do we curate audio corpora, avoid "voice tax" forgetting, align with RL, and deploy on edge hardware? | Multimodal pretraining, anti-forgetting SFT & offline preference, online audio RL (GRPO/DiffRO/DuplexPO), disaggregated serving & quantization | [Ch. 11](chapters_en/11_data-engineering-and-multimodal-pretraining.md) · [Ch. 12](chapters_en/12_multimodal-sft-and-preference.md) · [Ch. 13](chapters_en/13_audio-reinforcement-learning.md) · [Ch. 14](chapters_en/14_streaming-serving-edge.md) |
| **Evaluation, Safety & Frontiers** | How do we avoid benchmark and license traps while bridging to watermarks, diffusion LMs, mic arrays, and vertical acoustics? | Four evaluation red lines & selection trees, latent watermarks & privacy, continuous/diffusion LMs, array front-ends, avatars & scientific acoustics | [15](chapters_en/15_evaluation-benchmarks-selection.md) · [16](chapters_en/16_safety-watermarking-privacy.md) · [17](chapters_en/17_continuous-and-diffusion-audio-lm.md) · [18](chapters_en/18_spatial-array-enhancement-bridge.md) · [19](chapters_en/19_embodied-av-avatars-gui-agents.md) · [20](chapters_en/20_clinical-neuro-and-scientific-acoustics.md) |

---

## Four Pedagogical Design Highlights

- **15-Minute Zero-GPU Entry + Linear Four-Gate Math Ladder**: Build auditory and code intuition first with the [Quickstart](chapters_en/00a_quickstart.md) and browser labs, then advance linearly through [Chapter 0](chapters_en/00_math-foundations.md) for **Gate 1A (sampling & probability) → Gate 1B (time–frequency, convolutions & attention/RoPE)**. **Gates 2a/2b (quantization, CTC, delay patterns & flow matching)** are derived just in time in Chapters 3–6 (indexed in [Ch. 0 §0.3.1](chapters_en/00_math-foundations.md#sec-0-3-1)), while graduate **Gate 3** derivations sit on demand in [Appendix C](chapters_en/23_appendix-advanced-math.md).
- **Zero-Skip Derivations + Pure-NumPy Verification**: Every key equation progresses from physical intuition and tiny hand-worked examples to step-by-step algebra, figure checks, and failure limits, with 338 worked exercises and 169 bilingual figures verifiable without a GPU. Heavy multi-GPU recipes and upstream source walkthroughs are cleanly decoupled into **[8 Layer-2 Handbooks (`HB-00`–`HB-07`)](codes/chapters/ch00/research_en/README.md)** so the core text stays readable.
- **Audition-First Failure Contrasts**: 112 shared-gain WAV clips and 6 interactive browser labs make production pitfalls directly audible—from Mandarin tone collapse and cafe false barge-in to INT4 vocoder metallic buzzing.
- **Honest Evaluation & Fully Offline Reading**: Chapter 15 unpacks text-normalizer bias, proxy-metric ceilings, open-weight licensing layers, and per-minute cost math, while both bilingual sites and tagged PDFs work completely offline.

---

## Curriculum Overview & Four Unified Reading Tracks (Tracks A–D)

| Stage | Chapters | Core Focus | Quick Links |
|---|---|---|---|
| **Warm-Up & Foundations** | Overview, Quickstart, Ch. 0–1 | 15-minute zero-GPU starter lab, Gates 1A–1B math bedrock, rate mismatch, and six paradigms | [Overview](chapters_en/00_overview.md) · [Quickstart](chapters_en/00a_quickstart.md) · [Ch. 0 Math](chapters_en/00_math-foundations.md) · [01 Problem Def.](chapters_en/01_problem-definition.md) |
| **Acoustic Front-Ends & Neural Codecs** | Ch. 2–3 | Spectrograms & SSL encoders, discrete neural codecs (RVQ/FSQ), and streaming causal vocoders | [02 Front-Ends](chapters_en/02_acoustic-frontends-ssl.md) · [03 Codecs](chapters_en/03_neural-codecs-tokenizers.md) |
| **Listen, Speak, Omni Backbones & Generation** | Ch. 4–8 | Streaming ASR & translation, zero-shot & OT-CFM TTS, multi-stream omni backbones, audio reasoning, music & AV generation | [04 ASR & ST](chapters_en/04_asr-translation-speaker.md) · [05 TTS](chapters_en/05_tts-speech-generation.md) · [06 Backbones](chapters_en/06_multistream-omni-architectures.md) · [07 Reasoning](chapters_en/07_audio-understanding-reasoning.md) · [08 Music & AV](chapters_en/08_music-sfx-av-generation.md) |
| **Full-Duplex, Data, Post-Training & Production** | Ch. 9–16 | Full-duplex dialogue, Voice Agents, pretraining, SFT & preference, online audio RL, serving, evaluation and safety | [09 Full-Duplex](chapters_en/09_full-duplex-dialogue.md) · [10 Voice Agent](chapters_en/10_voice-agent-engineering.md) · [11 Data & Pretraining](chapters_en/11_data-engineering-and-multimodal-pretraining.md) · [12 SFT & Preference](chapters_en/12_multimodal-sft-and-preference.md) · [13 Online Audio RL](chapters_en/13_audio-reinforcement-learning.md) · [14 Edge Serving](chapters_en/14_streaming-serving-edge.md) · [15 Selection](chapters_en/15_evaluation-benchmarks-selection.md) · [16 Safety](chapters_en/16_safety-watermarking-privacy.md) |
| **Frontier Extensions & Appendices** | Ch. 17–20, App. A/B/C | Continuous & diffusion LMs, spatial mic arrays, avatars/VLA, clinical, neural and industrial acoustics; notation, triage & Gate 3 | [17 Diffusion LM](chapters_en/17_continuous-and-diffusion-audio-lm.md) · [18 Spatial](chapters_en/18_spatial-array-enhancement-bridge.md) · [19 Embodied AV](chapters_en/19_embodied-av-avatars-gui-agents.md) · [20 Vertical](chapters_en/20_clinical-neuro-and-scientific-acoustics.md) · [App. A](chapters_en/21_appendix-symbols-math.md) · [App. B](chapters_en/22_appendix-guide.md) · [App. C](chapters_en/23_appendix-advanced-math.md) |
| **Source & Capstone Handbooks** | `HB-00`–`HB-07` (8 guides) | Codec & model source analyses, GPU SFT/RL recipes, streaming serving, exercises & WAV catalog, benchmarks & capstone workshop | [HB-00 Index](codes/chapters/ch00/research_en/README.md) · [HB-01](codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md) · [HB-02](codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md) · [HB-03](codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md) · [HB-04](codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md) · [HB-05](codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md) · [HB-06](codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md) · [HB-07 Capstone](codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md) |

> **Mapping to the Three-Track Entry above**: **Track 1 (Quick Panorama)** starts from **Track A**; **Track 2 (Systematic Core Spine)** covers **Track B** plus **Track C** skips in natural linear order **`Ch00 → Ch01–Ch08 → Ch09–Ch10 → Ch11–Ch13 → Ch14–Ch16`**; **Track 3 (Frontier Research & Production)** maps to **Track D** and `HB-00`–`HB-07`.

Every entry point uses the same four canonical study tracks (see full step-by-step plans in [Overview Section 3](chapters_en/00_overview.md) and [Appendix B §22.1](chapters_en/22_appendix-guide.md#sec-22-1)):

Try the [four checkpoints](docs/learning-path-en.md) twice. Change one input each time and compare the first audio frame, the late order reply, a sarcastic request and a bird call.

- **Track A · Weekend Architecture Sprint** (`6–8 hours`): For product architects, tech leads, and readers wanting the big picture first. Complete the [Quickstart](chapters_en/00a_quickstart.md) plus Labs 1 & 4, then read [Gate 1A](chapters_en/00_math-foundations.md#sec-0-1) → [Ch. 1](chapters_en/01_problem-definition.md) → [Ch. 9–10](chapters_en/09_full-duplex-dialogue.md) → [Ch. 11 §11.2](chapters_en/11_data-engineering-and-multimodal-pretraining.md#sec-11-2) → [Ch. 15](chapters_en/15_evaluation-benchmarks-selection.md).
- **Track B · Core Algorithms & Voice Agent Spine** (`~6 weeks`): For beginners and speech/ML/voice engineers. Advance linearly across Gates 1A–2b through Chapters 0–16 (**[Ch. 9–10](chapters_en/09_full-duplex-dialogue.md) Full-Duplex & Voice Agents → [Ch. 11](chapters_en/11_data-engineering-and-multimodal-pretraining.md) Data & Pretraining → [Ch. 12](chapters_en/12_multimodal-sft-and-preference.md) SFT & Preference → [Ch. 13](chapters_en/13_audio-reinforcement-learning.md) Online Audio RL → [Ch. 14–16](chapters_en/14_streaming-serving-edge.md) Serving, Evaluation & Safety**), study [Ch. 3 §3.3.4 (Tone)](chapters_en/03_neural-codecs-tokenizers.md#sec-3-3-4), [Ch. 4 §4.2.5 (Code-switching)](chapters_en/04_asr-translation-speaker.md#sec-4-2-5) and [Ch. 4 §4.3 (Translation)](chapters_en/04_asr-translation-speaker.md#sec-4-3), and finish with the [HB-07 Capstone](codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md) (skip Appendix C on pass one).
- **Track C · DSP & LLM Background Fast-Track** (`2–4 weeks`): For experienced speech/DSP engineers or text-only LLM engineers. Use the self-check map in [Overview Section 3](chapters_en/00_overview.md) to skip familiar material and close cross-domain gaps directly (the core spine is now arranged in natural causal order with zero out-of-order jumps).
- **Track D · Frontier Research & Capstone Deployment** (`10–14 weeks`): For researchers and full-stack builders. Complete Track B, then study [Appendix C Gate 3](chapters_en/23_appendix-advanced-math.md), all four frontier extensions ([Ch. 17–20](chapters_en/17_continuous-and-diffusion-audio-lm.md)), and all [8 Layer-2 Handbooks](codes/chapters/ch00/research_en/README.md).

---

## Repository Resource Map & Dual License

- **26-Document Roadmap & 15-Minute Quickstart**: [`chapters_en/00_overview.md`](chapters_en/00_overview.md) · [`chapters_en/00a_quickstart.md`](chapters_en/00a_quickstart.md)
- **Zero-Install Bilingual Browser Labs Guide (6 Labs)**: [`assets/readme/lab/README_EN.md`](assets/readme/lab/README_EN.md)
- **Layer-2 Source Code & GPU Reproduction Handbooks (`HB-00`–`HB-07`)**: [`codes/chapters/ch00/research_en/README.md`](codes/chapters/ch00/research_en/README.md) · [`codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md`](codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)
- **Pure-NumPy Kernels, 338 Exercises & 112 Audition WAVs**: [`codes/chapters/README_EN.md`](codes/chapters/README_EN.md) · [`codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md`](codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md)
- **Upstream Repository Index, Coverage & Date-Stamped Snapshot**: [`codes/chapters/ch00/upstream/README_EN.md`](codes/chapters/ch00/upstream/README_EN.md) · [`codes/chapters/ch00/SOURCES.lock.json`](codes/chapters/ch00/SOURCES.lock.json) · [`reports/snapshots/2026-12.json`](reports/snapshots/2026-12.json)
- **Build, Figure, Static Site & PDF Scripts**: [`scripts/README_EN.md`](scripts/README_EN.md) · [`scripts/book_manifest.json`](scripts/book_manifest.json)
- **Documentation Hub, Glossary & Review/Replay Guides**: [`docs/README.md`](docs/README.md) · [`docs/glossary.md#english`](docs/glossary.md#english) · [`docs/evidence-review.md#english`](docs/evidence-review.md#english) · [`docs/audio-listening.md#english`](docs/audio-listening.md#english) · [`docs/replay-duplex.md#english`](docs/replay-duplex.md#english)
- **Contributor Guide, Third-Party Notices & Chinese Edition**: [`AGENTS_EN.md`](AGENTS_EN.md) · [`THIRD_PARTY.md#english`](THIRD_PARTY.md#english) · [`codes/chapters/ch00/COVERAGE_EN.md`](codes/chapters/ch00/COVERAGE_EN.md) · [`codes/chapters/ch00/THIRD_PARTY_EN.md`](codes/chapters/ch00/THIRD_PARTY_EN.md) · [`README.md`](README.md) · [`site_en/index.html`](site_en/index.html)

Original software and scripts in this repository are licensed under the [MIT License](LICENSE); original textbook prose, research handbooks, and instructional figures are licensed under [CC BY-NC-SA 4.0](LICENSE-DOCS). Third-party open-source references, public audio datasets, and commercial pricing baselines retain their respective original licenses and date-stamped terms.
