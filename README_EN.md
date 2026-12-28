# Omni & Speech Language Model Tutorial: From Foundations to Real-Time Voice Agents

🌐 [简体中文](README.md) ｜ **English**

[![Release: v2.1.0](https://img.shields.io/badge/Release-v2.1.0-0F6D7A)](https://github.com/nanless/omni-language-model-tutorial/releases/tag/v2.1.0) [![Cutoff: 2026-12-25](https://img.shields.io/badge/Cutoff-2026--12--25-1F5A92)](reports/snapshots/2026-12.json) [![Code: MIT](https://img.shields.io/badge/Code-MIT-237263)](LICENSE) [![Docs: CC BY-NC-SA 4.0](https://img.shields.io/badge/Docs-CC%20BY--NC--SA%204.0-5A554D)](LICENSE-DOCS)

An open bilingual textbook for beginners, speech and multimodal researchers, and real-time voice engineers. Starting from 16 kHz raw microphone waveforms, it builds in causal order through neural codecs, multi-stream omni backbones, full-duplex Voice Agents, audio RL, and edge serving—**letting you hear how audio breaks before you derive a single equation**.

**[▶ Interactive Course Site](https://nanless.github.io/omni-language-model-tutorial/site_en/)** | **[🚀 10-Min Listening + 15-Min First Lab](chapters_en/00a_quickstart.md)** | **[⬇ Download v2.1.0 3-Volume Offline PDFs](https://github.com/nanless/omni-language-model-tutorial/releases/tag/v2.1.0)**

> **Information cutoff: 2026-12-25** · Every chapter, all 14 audible-collapse micro-toys, all 4 engineering workshops, and all 17 interactive browser tools run on an ordinary CPU laptop with zero GPU required.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/readme/course-cover-still-en.svg">
  <img alt="Three-stage core mechanism of omni and speech language models: top-left shows a 24 kHz continuous waveform compressed via a 100 Hz Log-Mel spectrogram and neural codec into 12.5 Hz discrete tokens; bottom-left shows Thinker–Talker decoupling, 3D TMRoPE timing, and a causal vocoder; right compares a 1150 ms cascaded pipeline against 320 ms native full-duplex interaction (3.59x faster) with backchannels and barge-in rollback." src="assets/readme/course-cover-en.svg">
</picture>

---

<a id="tracks-a-d"></a>

## Pick Your Study Track in 30 Seconds

| Study Track | Audience & Time | Recommended Route & Outcome |
| :--- | :--- | :--- |
| **⚡ Weekend Panorama (6 hours · `Track A`)** | Architects, engineering leads, and newcomers scanning the big picture | Audition the 4 failure contrasts plus Lab 1 and Lab 4 online → [`00a` Quickstart](chapters_en/00a_quickstart.md) → [Ch. 1 Problem Definition](chapters_en/01_problem-definition.md) → [Ch. 9–10 Full-Duplex & Voice Agents](chapters_en/09_full-duplex-dialogue.md) → [Ch. 15 Evaluation Red Lines & Licenses](chapters_en/15_evaluation-benchmarks-selection.md) |
| **🛠️ Hands-On Voice Agent Track (2–6 weeks · `Track B` / `Track C`)** | Beginners, students, and systems engineers (**no GPU needed**) | [`00a`](chapters_en/00a_quickstart.md) → [Ch. 0 Math Bedrock](chapters_en/00_math-foundations.md) (Gates 1A–1B) → [Ch. 1–6 Front-Ends, Codecs & Backbones](chapters_en/01_problem-definition.md) → [Ch. 9–10 Full-Duplex & Agents](chapters_en/09_full-duplex-dialogue.md) → [Ch. 11–16 Data, Alignment, Serving & Safety](chapters_en/11_data-engineering-and-multimodal-pretraining.md) → [`workshops/`](workshops/README_EN.md) & [HB-07 Capstone](codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md) |
| **🔬 Research & Multi-GPU Reproduction (10 weeks · `Track D`)** | Researchers, post-training specialists, and teams reproducing open weights | Build on the core spine with [Ch. 7–8 Reasoning & AV Generation](chapters_en/07_audio-understanding-reasoning.md), frontier topics [Ch. 17–20](chapters_en/17_continuous-and-diffusion-audio-lm.md), [Appendix C Proofs](chapters_en/23_appendix-advanced-math.md), and [`HB-00`–`HB-07` Source & Multi-GPU Handbooks](codes/chapters/ch00/research_en/README.md) |

> **For Text-LLM Engineers**: If you already know Transformers, GQA, and KV caches, follow the **Skip-to-Audio-Delta** fast track (`Track C`) at the top of each chapter to cover front-ends, codecs, delay patterns, and full-duplex mechanics in 2–4 weeks. You can also warm up with the [Four-Checkpoint Interactive Practice Guide](docs/learning-path-en.md).

---

## Run Locally in 3 Commands (10-Second Setup, No GPU)

The core learning runtime needs only `numpy>=1.26` on Python 3.10+ (3.12+ recommended)—no PyTorch install and no checkpoint downloads. Run from the repository root:

```bash
python3 -m venv .venv && .venv/bin/python -m pip install -e .
.venv/bin/python scripts/omni_lab.py doctor && .venv/bin/python scripts/omni_lab.py toy 01
.venv/bin/python scripts/serve_site.py --port 8877
```

- **Lightweight install**: Command 1 installs the pure-NumPy core in seconds and registers the `omni-lab` CLI. Install `pip install -e ".[publish]"` only if you rebuild figures, static pages, or PDFs locally.
- **Health check & instant audible demo**: Command 2 runs an environment, audio-master, and 14-toy check in under 1 s, then executes `toy 01` on a real 3.20 s cafe speech clip to export shared-gain aliasing and STFT smear WAVs. Swap in `toy 02` to hear single-layer RVQ metallic buzz and 160 ms chunk-boundary clicks.
- **Offline course site**: Command 3 starts a local preview server with HTTP 206 Range audio seeking at `http://127.0.0.1:8877/site_en/index.html` (or `/site/index.html` for Chinese). Both sites bundle offline MathJax SVG and local WAVs with zero CDN dependency.

---

## Edition 2.0: Three-Volume Architecture & 6-Step Map

Edition 2.0 separates core explanations, frontier recipes, and exercises into three volumes so newcomers never wade through multi-GPU configs or hundreds of problem sets on their first pass:

| Volume | Scope | Purpose & Access |
| :--- | :--- | :--- |
| **Volume I · Core Spine** | Overview, `00a`, Chapters 0–16 | Beginner-first core textbook: Ch. 0 covers Gates 1A–1B math, while Gates 2a–2b (quantization, CTC, flow matching, and delay patterns) are derived just in time in Ch. 3–6, running cleanly through full-duplex Voice Agents, data/RL alignment, serving, evaluation, and safety |
| **Volume II · Frontiers & Handbooks** | Chapters 17–20 + `HB-00`–`HB-07` | Tokenizer-free continuous and diffusion audio LMs, spatial mic-array bridging, embodied AV/GUI agents, clinical/scientific acoustics, and 8 source-code and multi-GPU handbooks |
| **Volume III · Workbook & Appendices** | [`exercises_en/`](exercises_en/README.md) (23 English workbooks; ZH pair in [`exercises/`](exercises/README.md)) + Appendices A/B/C | All 338 zero-GPU CLI exercises (332 chapter exercises plus 6 Gate 3 theorem checks in Appendix C) and 12 standalone `CAP-XX` system-design capstones (`CAP-03/04/05/06/07/09/10/11/13/14/15/19`, counted separately) with step-by-step solutions separated from the main prose, paired with global notation tables, a six-layer fault triage tree, and on-demand proofs |

Three-volume offline PDF outputs target `dist/omni-lm-tutorial-en-vol{1,2,3}.pdf` (Chinese: `dist/omni-lm-tutorial-vol{1,2,3}.pdf`), while the compatible main monographs sit in-repo at [`dist/omni-lm-tutorial-en.pdf`](dist/omni-lm-tutorial-en.pdf) (English) and [`dist/omni-lm-tutorial.pdf`](dist/omni-lm-tutorial.pdf) (Chinese), with release bundles hosted on [GitHub Releases (`v2.1.0`)](https://github.com/nanless/omni-language-model-tutorial/releases/tag/v2.1.0).

### From 1D Waveforms to Full-Duplex Voice Agents: Six Core Steps

Raw microphones sample `16,000–48,000` pressure values per second, whereas spoken meaning flows at roughly `4 tok/s`. Six modular stages bridge this `6,000x` rate gap while keeping response timing near `320 ms`:

| Step | Real-World Problem | Key Methods & Concepts | Chapters |
| :--- | :--- | :--- | :--- |
| **1. Front-Ends & Neural Codecs** | How do we compress dense waveforms into low-rate sequences without losing tones or fricatives? | STFT/Mel, self-supervised encoders (HuBERT/WavLM), RVQ/FSQ, and causal Hann OLA vocoders | [Ch. 0–3](chapters_en/00_math-foundations.md) |
| **2. Single-Stream Hearing & Generation** | How do we build streaming ASR, simultaneous translation, zero-shot TTS, audio reasoning, and AV generation? | CTC/RNN-T & LLM-ASR, OT-CFM flow-matching TTS, audio chain-of-thought, and joint AV diffusion | [04](chapters_en/04_asr-translation-speaker.md) · [05](chapters_en/05_tts-speech-generation.md) · [07](chapters_en/07_audio-understanding-reasoning.md) · [08](chapters_en/08_music-sfx-av-generation.md) |
| **3. Multi-Stream Omni Backbones** | Text, speech, and video run at mismatched rates; how does one model align them in time? | Delay patterns, Thinker–Talker decoupling, and 3D time-aligned rotary embeddings (TMRoPE) | [Ch. 6](chapters_en/06_multistream-omni-architectures.md) |
| **4. Full-Duplex & Voice Agents** | How does an agent ignore polite "uh-huh" backchannels, stop cleanly on real barge-in, and answer in ~`320 ms`? | Five-state duplex control, semantic endpointing, WebRTC transport, `played_ms` rollback, and call unit economics | [09](chapters_en/09_full-duplex-dialogue.md) · [10](chapters_en/10_voice-agent-engineering.md) |
| **5. Data, Alignment & Edge Serving** | How do we curate wild audio, prevent "voice tax" forgetting, align with RL, and serve on single-GPU or edge hardware? | Multimodal pretraining, text-replay SFT, GRPO/DiffRO audio RL, disaggregated serving, and mixed quantization | [11](chapters_en/11_data-engineering-and-multimodal-pretraining.md) · [12](chapters_en/12_multimodal-sft-and-preference.md) · [13](chapters_en/13_audio-reinforcement-learning.md) · [14](chapters_en/14_streaming-serving-edge.md) |
| **6. Evaluation, Safety & Frontiers** | How do we catch inflated leaderboards and license traps while bridging to watermarks, diffusion LMs, and arrays? | Four evaluation red lines, four-layer license gates, latent watermarks, diffusion audio LMs, spatial arrays, and scientific acoustics | [15](chapters_en/15_evaluation-benchmarks-selection.md) · [16](chapters_en/16_safety-watermarking-privacy.md) · [17–20](chapters_en/17_continuous-and-diffusion-audio-lm.md) |

![Timing comparison between a half-duplex cascaded pipeline (1150 ms serial dead air and turn-locked drops) and a native full-duplex dual-stream architecture (synchronized user audio, inner monologue, and system output at 320 ms latency—3.59x faster—with backchannel preservation and barge-in KV rollback)](assets/readme/duplex-compare-en.svg)

### Hands-On Trio: Micro-Toys · Workshops · Live Workbenches

- **14 Audible-Collapse Micro-Toys (<120 lines each, [`codes/toys/`](codes/toys/README_EN.md))**: Single-file pure-NumPy scripts (`codes/toys/toy01..14`) that load real speech masters and export `-18 dBFS` shared-gain A/B WAVs. Run `omni_lab.py toy list --lang en` to browse all 14 failure demos—from aliasing, RVQ metallic buzz, and Mandarin tone collapse to CFG clipping, echo self-interruption, GRPO chanting, INT4 vocoder buzz, audio sarcasm blindness (`toy13`), and evaluation traps (`toy14`).
- **4 Runnable Engineering Workshops ([`workshops/`](workshops/README_EN.md))**: Importable, unit-tested capstone projects (20 smoke tests: `6+3+5+6`) paired with `HB-07`, all runnable offline via `--mode cpu-offline`—full-duplex barge-in with async MCP, bilingual MER and four-red-line CI, audio curation with anti-forgetting SFT stitching, and streaming RTF/watermark/E-stop checks. Verify all four at once with `.venv/bin/python scripts/omni_lab.py workshop smoke`.
- **Live Site Workbenches**: Explore four interactive dashboards alongside the text—the Labs Hub `labs.html` ([Live Hub](https://nanless.github.io/omni-language-model-tutorial/site_en/labs.html) · [17 Offline Tools Index](assets/readme/lab/README_EN.md), including 9 audio/Audio Pack v2 tools with `?embed=1&tab=<name>` support), the Architecture Gallery `architectures.html` ([Live](https://nanless.github.io/omni-language-model-tutorial/site_en/architectures.html) · [Local](site_en/architectures.html), backed by `schema/architectures_ssot.json` with 59 exhibits across 12 tracks), the 6-Tab Ecosystem & Cost Dashboard `ecosystem.html` ([Live](https://nanless.github.io/omni-language-model-tutorial/site_en/ecosystem.html) · [Local](site_en/ecosystem.html), covering 268 pinned repos, 88 D2 extended models, 7 global audio AI regulations, 28 API lifecycle notices, and 29 license traps), and the Plain-Language Glossary `glossary.html` ([Live](https://nanless.github.io/omni-language-model-tutorial/site_en/glossary.html) · [Local](site_en/glossary.html)).

---

<a id="curriculum-map"></a>

## Complete Index, Workshop Details & Maintainer Ledgers

<details>
<summary><strong>Expand Full Directory: 26 Core Documents · 8 Handbooks (HB-00–HB-07) · 4 Workshops · 17 Browser Tools</strong></summary>

### 1. All 26 Core Documents & 8 Research Handbooks

| Stage | Scope | Quick Links |
| :--- | :--- | :--- |
| **Warm-Up & Math Bedrock** | Overview, `00a`, Ch. 0–1 | [Overview](chapters_en/00_overview.md) · [Quickstart `00a`](chapters_en/00a_quickstart.md) · [00 Math Bedrock](chapters_en/00_math-foundations.md) · [01 Problem Def.](chapters_en/01_problem-definition.md) |
| **Front-Ends & Neural Codecs** | Ch. 2–3 | [02 Front-Ends & SSL](chapters_en/02_acoustic-frontends-ssl.md) · [03 Neural Codecs](chapters_en/03_neural-codecs-tokenizers.md) |
| **Listen, Speak, Backbones & Generation** | Ch. 4–8 | [04 ASR & Translation](chapters_en/04_asr-translation-speaker.md) · [05 TTS & Flow Matching](chapters_en/05_tts-speech-generation.md) · [06 Omni Backbones](chapters_en/06_multistream-omni-architectures.md) · [07 Audio Reasoning](chapters_en/07_audio-understanding-reasoning.md) · [08 Music & AV](chapters_en/08_music-sfx-av-generation.md) |
| **Full-Duplex, Training & Production** | Ch. 9–16 | [09 Full-Duplex](chapters_en/09_full-duplex-dialogue.md) · [10 Voice Agents](chapters_en/10_voice-agent-engineering.md) · [11 Data & Pretraining](chapters_en/11_data-engineering-and-multimodal-pretraining.md) · [12 SFT & Preference](chapters_en/12_multimodal-sft-and-preference.md) · [13 Online Audio RL](chapters_en/13_audio-reinforcement-learning.md) · [14 Edge Serving](chapters_en/14_streaming-serving-edge.md) · [15 Evaluation & Selection](chapters_en/15_evaluation-benchmarks-selection.md) · [16 Safety & Watermarks](chapters_en/16_safety-watermarking-privacy.md) |
| **Frontiers & Reference Appendices** | Ch. 17–20, App. A/B/C | [17 Diffusion LM](chapters_en/17_continuous-and-diffusion-audio-lm.md) · [18 Spatial Arrays](chapters_en/18_spatial-array-enhancement-bridge.md) · [19 Embodied AV](chapters_en/19_embodied-av-avatars-gui-agents.md) · [20 Vertical Acoustics](chapters_en/20_clinical-neuro-and-scientific-acoustics.md) · [App. A](chapters_en/21_appendix-symbols-math.md) · [App. B](chapters_en/22_appendix-guide.md) · [App. C](chapters_en/23_appendix-advanced-math.md) |
| **Exercise Workbooks (Vol. III)** | Ch. 0–20 + App. A/B | [`exercises_en/README.md`](exercises_en/README.md) (332 chapter CLI exercises in 23 English workbooks, plus 6 Gate 3 theorem checks in Appendix C = 338 CLI exercises; plus 12 standalone `CAP-XX` system-design capstones counted separately) |
| **Source & GPU Handbooks** | `HB-00`–`HB-07` (8 guides) | [HB-00 Index](codes/chapters/ch00/research_en/README.md) · [HB-01 Codecs](codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md) · [HB-02 Models](codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md) · [HB-03 Training & RL](codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md) · [HB-04 Serving & Agents](codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md) · [HB-05 Exercises & Audio](codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md) · [HB-06 Benchmarks & Licenses](codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md) · [HB-07 Capstone](codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md) |

- **Track B key cross-language sections**: [Ch. 3 §3.3.4 (Tone)](chapters_en/03_neural-codecs-tokenizers.md#sec-3-3-4) · [Ch. 4 §4.2.5 (Code-switching)](chapters_en/04_asr-translation-speaker.md#sec-4-2-5) · [Ch. 4 §4.3 (Translation)](chapters_en/04_asr-translation-speaker.md#sec-4-3) · [HB-07 Capstone](codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md) (skip Appendix C on pass one).

### 2. Four Runnable `workshops/` Projects

| Workshop | Directory | Core Engineering Modules | Related Chapters & Handbooks |
| :--- | :--- | :--- | :--- |
| **Workshop 1 · Full-Duplex Voice Agent + Async MCP** | [`workshops/01_voice_agent_duplex/`](workshops/01_voice_agent_duplex/) | Word-timestamp rollback, loopback MCP order fixture, dual-processor barge-in fence, and single-clock stereo forensics | Ch. 9–10, `HB-04`, `HB-07` |
| **Workshop 2 · Codec Probes, Bilingual MER & Red-Line CI** | [`workshops/02_codec_eval_and_redlines/`](workshops/02_codec_eval_and_redlines/) | Dual-locked text normalizer, tone $f_0$ and fricative probes, and four-red-line compliance CI gate | Ch. 3–4, 15, `HB-01`, `HB-06` |
| **Workshop 3 · Audio Curation, Anti-Forgetting SFT & Talker Stitching** | [`workshops/03_omni_sft_data_and_lora/`](workshops/03_omni_sft_data_and_lora/) | PCM16/SNR/LSH curation pipeline, pure-NumPy text-replay defense, and Talker/Token2Wav checkpoint stitching | Ch. 11–13, `HB-03` |
| **Workshop 4 · Streaming Bench, Edge Fallback, Watermarks & E-Stop** | [`workshops/04_streaming_edge_and_safety/`](workshops/04_streaming_edge_and_safety/) | Hop-normalized RTF/TTFA and KV memory ledger, RVQ watermark stress test, splice localization, and voice E-stop clearance | Ch. 14, 16, 19, `HB-04` |

```bash
.venv/bin/python scripts/omni_lab.py workshop list
.venv/bin/python scripts/omni_lab.py workshop smoke
.venv/bin/python -m unittest discover -s workshops -v
```

### 3. 17 Offline Bilingual Browser Tools (6 Labs + 11 Micro-Simulators)

Full usage notes live in [`assets/readme/lab/README_EN.md`](assets/readme/lab/README_EN.md), and the 4 featured A/B failure contrasts sit on the [Course Homepage Failure Showcase](https://nanless.github.io/omni-language-model-tutorial/site_en/#course-play) (turn your volume down first).

> The links below point to the in-repo offline HTML source files; for online interactive use open [`labs.html`](https://nanless.github.io/omni-language-model-tutorial/site_en/labs.html) above, and for local interactive use run `serve_site.py` first (`?lang=en` selects English when served locally or on GitHub Pages, whereas GitHub's blob viewer ignores query strings).

- **6 Interactive Labs**: [Lab 1 Compression & Distortion](assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) · [Lab 2 Multi-Stream Alignment](assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en) · [Lab 3 Flow Matching & CFG](assets/readme/lab/lab03_flow_matching_ode.html?lang=en) · [Lab 4 Latency & Barge-In](assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) · [Lab 5 Audio RL & Anti-Robot Guard](assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en) · [Lab 6 Quantization & 3D Compass](assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en)
- **11 Chapter Micro-Simulators**: [Sim-01 Sampling/STFT/RoPE](assets/readme/lab/sim01_math_sampling_stft_rope.html?lang=en) · [Sim-02 Mel & Dilated Conv](assets/readme/lab/sim02_frontend_mel_rf.html?lang=en) · [Sim-04 CTC & RNN-T Lattice](assets/readme/lab/sim04_ctc_rnnt_lattice.html?lang=en) · [Sim-09 Data Mix & DPO](assets/readme/lab/sim09_data_mix_replay.html?lang=en) · [Sim-12 WER/CER/MER Diff](assets/readme/lab/sim12_wer_cer_mer_diff.html?lang=en) · [Sim-13 Watermarks & Privacy](assets/readme/lab/sim13_watermark_privacy.html?lang=en) · [Sim-14 Masked Diffusion LM](assets/readme/lab/sim14_masked_diffusion_lm.html?lang=en) · [Sim-16 Lip-Sync & Voice E-Stop](assets/readme/lab/sim16_av_lipsync_estop.html?lang=en) · [Sim-17 Audio Sarcasm & Reasoning](assets/readme/lab/sim17_audio_reasoning_sarcasm.html?lang=en) · [Sim-18 Full-Duplex 5-Architecture Microscope](assets/readme/lab/sim18_duplex_timeline_microscope.html?lang=en) · [Sim-19 Serving Budget & GRPO Sandbox](assets/readme/lab/sim19_serving_rl_step_sandbox.html?lang=en)

</details>

<details>
<summary><strong>Expand Maintainer Ledgers, Inventory Counts & Documentation Map</strong></summary>

### Repository Inventory (Verified 2026-12-25)

- **Text & Handbooks**: 26+26 bilingual core documents + 8+8 source and capstone handbooks (`HB-00`–`HB-07`) + **23+23 standalone exercise workbooks** (`exercises_en/` and `exercises/`, 332 chapter exercises + 6 Appendix C checks = 338 CLI exercises; plus **12 standalone `CAP-XX` system-design capstones** `CAP-03/04/05/06/07/09/10/11/13/14/15/19` counted separately), synced across **140 bilingual language-bar documents (70 pairs)**.
- **Code, Toolchain & Tests**: 36 zero-GPU pure-NumPy kernels (58 source files), **14 `<120`-line audible-collapse micro-toys** (`codes/toys/toy01..14`, including `toy13` audio sarcasm and `toy14` evaluation traps), 4 engineering workshops (`workshops/01..04/`, 20 smoke tests: `6+3+5+6`), 8 `scripts/omni_lab.py` subcommands (`list / labs / run / audio / doctor / toy / check / workshop`), 70 top-level scripts under `scripts/` (excluding `__init__.py`), **441 single-numbered `\tag{c-k}` display equations in chapter prose (plus 3 grouped-tag blocks in Ch. 15 = 444 prose `\tag` equations; `book_manifest.json` floor `min_equations: 420`)**, and **86 test suites / 896 unit tests** under `tests/`.
- **Figures, Audio & Browser Tools**: **92 bilingual SVG pairs** (**45** pedagogical chapter SVGs + **47** native bilingual architecture SVGs `svg_arch_*.svg`; `scripts/svg_kit/` houses **14** renderers—6 teaching + 8 `render_arch_01..08_*.py`—plus `layouts.py`, `arch_primitives.py`, `build_all.py`, and `chrome_audit.py`; `svg_en_translations.json`: `1,994` exact / `7` `svg_overrides` / `7` `style_overrides`) + 169 bilingual PNG figures (`figure_en_translations.json`: `3,820` exact; 99 per-figure JSON verification reports), **162 bundled WAVs** (18 real master clips at `2.22 MiB` + 9 LibriVox excerpts at `0.66 MiB` + 112 shared-gain chapter contrastive WAVs across 18 suites + 23 dedicated Audio Pack v2 teaching WAVs under `assets/audio/v2/`, where `MANIFEST_V2.json` indexes 37 clips incl. 14 reused real masters; `assets/audio/audio_peaks.json`: `89.8 KiB`), and **17 offline bilingual browser tools** (6 labs + 11 micro-simulators `sim01..19`; **9** audio/Audio Pack v2 enabled: Labs 1/3/4/5/6 and Sim-01/02/13/16; all supporting `?embed=1&tab=<name>`).
- **Provenance & Lockfiles**: 268 SHA-pinned open-source repositories, **88 D2 extended models (`extended_catalog`)**, **7 global audio AI regulations (`regulations`)**, 28 API lifecycle notices, 831 active papers, 88 datasets + 88 benchmarks (1,211 benchmark fields), 1,070 evidence locks, 17 closed-system reports, and `L01–L29` (29) four-layer license checks.
- **Offline Builds**: Both the [English site](site_en/index.html) and [Chinese site](site/index.html) ship **62 live pages + 28 redirects = 90 HTML** (including `00_overview.html`, four workbenches `labs.html` / `architectures.html` [SSOT `schema/architectures_ssot.json`, 59 exhibits / 12 tracks] / 6-Tab `ecosystem.html` / `glossary.html`, `ex00..ex22*.html`, 96-question beginner search, and **315 `<audio>` players** per site: 12 homepage + 269 chapters & appendices + 6 handbooks + 5 workbooks + 23 labs hub) with offline MathJax SVG and bundled WAVs (zero CDN). Eight PDF/UA-1 volumes sit in `dist/` (6 three-volume editions plus 2 compatible default volumes): English three-volume total `1,056 pages / 41.23 MiB / 764 bookmarks / 8,897 formulas` (Vol. I `dist/omni-lm-tutorial-en-vol1.pdf` synced to default [`dist/omni-lm-tutorial-en.pdf`](dist/omni-lm-tutorial-en.pdf): `481 pp / 23.56 MiB / 430 bookmarks`; Vol. II `dist/omni-lm-tutorial-en-vol2.pdf`: `256 pp / 9.25 MiB / 239 bookmarks`; Vol. III `dist/omni-lm-tutorial-en-vol3.pdf`: `319 pp / 8.42 MiB / 95 bookmarks`); Chinese three-volume total `1,002 pages / 48.61 MiB / 764 bookmarks / 8,952 formulas` (Vol. I `dist/omni-lm-tutorial-vol1.pdf` synced to default [`dist/omni-lm-tutorial.pdf`](dist/omni-lm-tutorial.pdf): `449 pp / 27.00 MiB / 430 bookmarks`; Vol. II `dist/omni-lm-tutorial-vol2.pdf`: `244 pp / 12.12 MiB / 239 bookmarks`; Vol. III `dist/omni-lm-tutorial-vol3.pdf`: `309 pp / 9.49 MiB / 95 bookmarks`). External audio and live lab links inside PDFs require internet access.

### Documentation & Engineering Guides

- **Reader & Review Guides**: [`docs/README.md`](docs/README.md) · [`docs/glossary.md#english`](docs/glossary.md#english) · [`docs/evidence-review.md#english`](docs/evidence-review.md#english) · [`docs/audio-listening.md#english`](docs/audio-listening.md#english) · [`docs/replay-duplex.md#english`](docs/replay-duplex.md#english)
- **Kernels, Lockfile & Snapshot**: [`codes/chapters/README_EN.md`](codes/chapters/README_EN.md) · [`codes/chapters/ch00/upstream/README_EN.md`](codes/chapters/ch00/upstream/README_EN.md) · [`codes/chapters/ch00/SOURCES.lock.json`](codes/chapters/ch00/SOURCES.lock.json) · [`reports/snapshots/2026-12.json`](reports/snapshots/2026-12.json)
- **Build Scripts & Contributor Charter**: [`scripts/README_EN.md`](scripts/README_EN.md) · [`scripts/book_manifest.json`](scripts/book_manifest.json) · [`AGENTS_EN.md`](AGENTS_EN.md)

</details>

<details>
<summary><strong>Expand Dual License, Governance & Citation</strong></summary>

- **Dual License**: Original software, scripts, micro-toys, and workshops use the [MIT License](LICENSE). Original textbook prose, research handbooks, and instructional figures use [CC BY-NC-SA 4.0](LICENSE-DOCS). Third-party components (including vendored offline MathJax), public-domain speech excerpts, and upstream repositories retain their original licenses; see [`THIRD_PARTY.md#english`](THIRD_PARTY.md#english), [`codes/chapters/ch00/THIRD_PARTY_EN.md`](codes/chapters/ch00/THIRD_PARTY_EN.md), and [`codes/chapters/ch00/COVERAGE_EN.md`](codes/chapters/ch00/COVERAGE_EN.md).
- **Governance & Citation**: [Contributing (`CONTRIBUTING.md`)](CONTRIBUTING.md#english) · [Citation (`CITATION.cff`)](CITATION.cff) · [Security Policy (`SECURITY.md`)](SECURITY.md) · [Code of Conduct (`CODE_OF_CONDUCT.md`)](CODE_OF_CONDUCT.md)

</details>
