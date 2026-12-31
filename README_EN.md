# Omni and Speech Language Model Tutorial: From Foundations to Real-Time Voice Agents

🌐 [简体中文](README.md) ｜ **English**

[![Edition: v3.0](https://img.shields.io/badge/Edition-v3.0-0F6D7A)](https://github.com/nanless/omni-language-model-tutorial/releases/latest) [![Cutoff: 2026-12-25](https://img.shields.io/badge/Cutoff-2026--12--25-1F5A92)](reports/snapshots/2026-12.json) [![Code: MIT](https://img.shields.io/badge/Code-MIT-237263)](LICENSE) [![Docs: CC BY-NC-SA 4.0](https://img.shields.io/badge/Docs-CC%20BY--NC--SA%204.0-5A554D)](LICENSE-DOCS)

An open bilingual textbook for beginners, speech and multimodal researchers, and real-time voice engineers. Built around a **Thinker-first architecture**, the 34-chapter core spine `Vol.1`–`Vol.5` measures a **`25.3 : 1`** (ZH, `3.8%` Talker) / **`23.6 : 1`** (EN, `4.1%` Talker) non-Talker-to-Talker byte ratio across `Ch17` plus sidebars `§24.6`/`§26.5` (`10.4 : 1` ZH / `9.2 : 1` EN if folding `Vol.6` elective generation `Ch35–36`). The RL pair `Ch25–26` devotes **`97.0%`** (ZH) / **`97.1%`** (EN) to the Thinker (`§26.5` Talker box = `3.0%` / `2.9%`), while `Vol.6` isolates three acoustic generation, music separation, and spatial embodied electives. Organized into **`1 + 8` hardcover volumes** (`Vol.0`–`Vol.8`), the curriculum starts from 16 kHz microphone waveforms and **lets you hear how audio breaks before deriving a single equation**.

**[▶ Interactive Course Site](https://nanless.github.io/omni-language-model-tutorial/site_en/)** | **[🚀 Zero-GPU Quickstart](chapters_en/00a_quickstart.md)** | **[⬇ Get Nine-Volume Offline PDFs](https://github.com/nanless/omni-language-model-tutorial/releases/latest)**

> **Information cutoff: 2026-12-25** · All 44 bilingual main documents, 40 standalone pure-NumPy v3 kernels, 18 audible-collapse micro-toys, 5 zero-GPU workshops, and 14 active offline browser tools run on an ordinary CPU laptop with zero GPU required.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/readme/course-cover-still-en.svg">
  <img alt="Core mechanism of omni and speech language models: 24 kHz waveforms compressed via Mel spectrograms and audio encoders into a Thinker–Talker backbone with 3D TMRoPE clocks, compared against a 1150 ms cascade and 320 ms native full-duplex interaction with barge-in rollback." src="assets/readme/course-cover-en.svg">
</picture>

---

<a id="tracks-a-d"></a>

## Pick Your Study Track in 30 Seconds

| Study Track | Audience & Time | Recommended Route & Outcome |
| :--- | :--- | :--- |
| **⚡ Track 1 · Zero-Background & Real-Time Voice Assistant (4 weeks)** | Beginners, students, and real-time voice engineers (no GPU needed) | [Vol.0 Beginner Ramp (4 chapters)](chapters_en/00_overview.md) → [Vol.1 Front-Ends & Streaming ASR](chapters_en/01_problem-definition.md) → [Vol.2 Understanding & Omni Backbones](chapters_en/10_general-audio-sed-music-lalm.md) → [Vol.3 Speech Output, Full-Duplex, Agents & Serving](chapters_en/17_pluggable-speech-output-codecs.md) → [Vol.5 Four Evaluation Red Lines](chapters_en/31_eval-principles-anti-shortcuts.md) → [`workshops/` Five Workshops](workshops/README_EN.md) |
| **🛠️ Track 2 · Fine-Tuning, Data, Evaluation & Selection (1–2 weeks)** | Tech leads, architects, post-training specialists, and evaluation engineers | [Overview](chapters_en/00_overview.md) · [`00a` VRAM Budgets](chapters_en/00a_quickstart.md) · [`00c` Interfaces & Metrics](chapters_en/00c_audio-llm-interfaces-metrics.md) → [Ch01](chapters_en/01_problem-definition.md) · [Ch04 Encoders](chapters_en/04_continuous-audio-encoders-alignment.md) · [Ch08–09 Diagnostics & Separation](chapters_en/08_asr-engineering-alignment-and-st.md) → [Vol.4 Pretraining, SFT, RL & Safety](chapters_en/23_data-pipelines-omni-pretraining.md) → [Vol.5 Corpora & Benchmarks](chapters_en/29_corpora-asr-dialects-speaker.md) → [Layer-4 Live Ecosystem](ecosystem/README_EN.md) |
| **🔬 Track 3 · Full-Stack Research & Reproduction (2–4 weeks)** | Researchers, graduate students, and teams reproducing open weights | Skim [Vol.0](chapters_en/00a_quickstart.md) → Read all [34 core chapters in Vol.1–Vol.5](chapters_en/01_problem-definition.md) → Add [Vol.6 Electives (3 chapters)](chapters_en/35_elective-modern-acoustic-generation.md), [Appendix C Proofs](chapters_en/40_appendix-advanced-math.md), and [Vol.8 `HB-00`–`HB-07` Source Handbooks](codes/chapters/ch00/research_en/README.md) |

> **Skip-to-Audio-Delta for Text-LLM Engineers**: If you already know attention and KV caches, skim [`00c` Audio-LLM Interfaces](chapters_en/00c_audio-llm-interfaces-metrics.md) and jump straight into [Vol.1 Ch01–02](chapters_en/01_problem-definition.md) and [Vol.2 Ch12 Omni Backbone Internals](chapters_en/12_omni-backbone-tmrope-deltanet.md). You can also warm up with the [Four-Checkpoint Interactive Practice Guide](docs/learning-path-en.md).

---

## Run Locally in 3 Commands (10-Second Setup, No GPU)

The core learning runtime needs only `numpy>=1.26` on Python 3.10+ (3.12+ recommended)—no PyTorch install and no checkpoint downloads. Run from the repository root:

```bash
python3 -m venv .venv && .venv/bin/python -m pip install -e .
.venv/bin/python scripts/omni_lab.py doctor && .venv/bin/python scripts/omni_lab.py toy 01
.venv/bin/python scripts/serve_site.py --port 8877
```

- **Lightweight install**: Command 1 installs the pure-NumPy core in seconds and registers the `omni-lab` CLI. Install `pip install -e ".[publish]"` only when rebuilding figures, static pages, or PDFs locally.
- **Health check & audible collapse demo**: Command 2 validates Python, NumPy, real speech masters, and all 18 micro-toys, then runs `toy 01` on a 3.20 s cafe clip to export shared-gain aliasing and STFT smear WAVs. Try `toy 13` or `toy 17` to inspect sarcasm blindness and orthogonal safety steering.
- **Offline course site**: Command 3 starts a local preview server with HTTP 206 byte-range seeking at `http://127.0.0.1:8877/site_en/index.html` (or `/site/index.html` for Chinese), bundling offline MathJax and local audio with zero CDN dependency. Both the site and portable homepage support 9-step site-wide content zoom (`70%–150%`, `Alt+-/=/0` shortcuts, cross-page `localStorage.omni_content_zoom` memory, and automatic print reset to `100%`).

---

## `1 + 8` Nine-Volume Architecture and Offline PDF Delivery

The tutorial separates durable foundations, standalone workbooks, GPU source guides, and volatile market data by half-life into **`1 + 8` hardcover volumes (`Vol.0`–`Vol.8`)** plus an online **Layer-4 Ecosystem**:

| Volume / Layer | Scope | Focus & Repository Entry |
| :--- | :--- | :--- |
| **Vol.0 · Beginner Ramp** | 4 chapters (`00_overview`, `00a`, `00b`, `00c`) | Four-hour zero-GPU on-ramp covering tracks, VRAM budgets, audio I/O and spectrogram forensics, audio-LLM interfaces, and the 20-question index → [`chapters_en/00_overview.md`](chapters_en/00_overview.md) |
| **Vol.1 · Perception & ASR** | 9 chapters (`Ch01`–`Ch09`) | Rate mismatch, clock drift and classical features, post-AEC dual-path gating, continuous encoders, eight SSL families, streaming and flagship ASR, forced alignment and translation, diarization and AVSR → [`chapters_en/01_problem-definition.md`](chapters_en/01_problem-definition.md) |
| **Vol.2 · Understanding & Omni Backbones** | 7 chapters (`Ch10`–`Ch16`) | General soundscapes and LALMs, paralinguistics and sarcasm, TMRoPE and hybrid attention, Thinker backbone dissections (Parts 1–2), acoustic reasoning and long memory, AudioSAE and SARSteer interpretability → [`chapters_en/10_general-audio-sed-music-lalm.md`](chapters_en/10_general-audio-sed-music-lalm.md) |
| **Vol.3 · Speech Output, Full-Duplex & Serving** | 6 chapters (`Ch17`–`Ch22`) | Pluggable speech output codecs, the 16-step full-duplex chain and WebRTC/AEC3, four full-duplex architectures (Parts 1–2), production Voice Agents, streaming serving quantization and rollback → [`chapters_en/17_pluggable-speech-output-codecs.md`](chapters_en/17_pluggable-speech-output-codecs.md) |
| **Vol.4 · Pretraining, RL & Safety** | 6 chapters (`Ch23`–`Ch28`) | Dual-track audio curation and pretraining, SFT anti-forgetting and offline preference, six RLVR optimizers and four Thinker RL battlefields (`97.0%` ZH / `97.1%` EN Thinker share; `§26.5` Talker box `3.0%` / `2.9%`), defense-in-depth guardrails, forgery localization, watermarks, and 7 regulations → [`chapters_en/23_data-pipelines-omni-pretraining.md`](chapters_en/23_data-pipelines-omni-pretraining.md) |
| **Vol.5 · Corpora, Benchmarks & Case Studies** | 6 chapters (`Ch29`–`Ch34`) | 144 corpora and 21 industrial annotation specimens, four evaluation red lines and anti-shortcut engineering, 125 active benchmarks across Tracks 1–7, 60 diagnostic cases, and 5 hard-case dissections → [`chapters_en/29_corpora-asr-dialects-speaker.md`](chapters_en/29_corpora-asr-dialects-speaker.md) |
| **Vol.6 · Electives** | 3 chapters (`Ch35`–`Ch37`) | Modern acoustic generation and flow-matching/diffusion LMs, broadband music/SFX and open-prompt separation, spatial microphone arrays, avatars, and embodied E-stop → [`chapters_en/35_elective-modern-acoustic-generation.md`](chapters_en/35_elective-modern-acoustic-generation.md) |
| **Vol.7 · Workbooks & Technical Appendices** | 38 workbooks + 16 Capstones + 3 Appendices | 420 zero-GPU CLI exercise solutions (`exercises_en/ex01..ex38`), 16 system-design capstones ([`capstones.md`](exercises_en/capstones.md)), and Appendices A (90 namespaces & 11 flagship axes), B (triage tree), and C (six theorem proofs) → [`exercises_en/README.md`](exercises_en/README.md) |
| **Vol.8 · Source Handbooks & Workshops** | 8 handbooks (`HB-00`–`HB-07`) + 5 workshops | Source walkthroughs for 278 pinned repos, 20 HF Config specimen groups (25 files), 10 GPU/live recipes, and 5 zero-GPU workshops → [`codes/chapters/ch00/research_en/README.md`](codes/chapters/ch00/research_en/README.md) |
| **Layer-4 · Live Ecosystem & Web Extension** | 4 ecosystem docs + 1 web extension | Quarterly pricing and TCO, API sunset calendar, quarterly selection matrix, and cross-disciplinary clinical/neuro/scientific acoustics → [`ecosystem/README_EN.md`](ecosystem/README_EN.md) · [`docs/extensions/clinical-neuro-scientific-acoustics_EN.md`](docs/extensions/clinical-neuro-scientific-acoustics_EN.md) |

### On-Demand Verified Download for 18 Tagged PDF/UA-1 Volumes

All **18 tagged A4 PDF/UA-1 volumes** (`v3.0.0` measured total **`3,829 pages / 178.03 MiB`**: 9 Chinese volumes `Vol.0`–`Vol.8` at `1,839 pages / 96.72 MiB` + 9 English volumes `Vol.0`–`Vol.8` at `1,990 pages / 81.31 MiB`) are distributed through [GitHub Releases](https://github.com/nanless/omni-language-model-tutorial/releases/latest), with authoritative per-volume page counts, byte sizes, and SHA-256 digests tracked in [`dist/PDF_MANIFEST.json`](dist/PDF_MANIFEST.json). Use the stdlib-only downloader `scripts/download_pdfs.py` to fetch and verify individual volumes or the complete set:

```bash
# Download English Vol.0 (pass --vol vol0,vol1,vol2 or --all; switch --lang zh for Chinese)
python3 scripts/download_pdfs.py --vol vol0 --lang en
python3 scripts/download_pdfs.py --all --lang en

# Validate the local manifest and check remote Release URLs via HEAD + Content-Length
python3 scripts/download_pdfs.py --check-manifest
python3 scripts/download_pdfs.py --verify-remote --lang both
```

![Timing comparison between a half-duplex cascaded pipeline (1150 ms serial dead air and turn-locked drops) and a native full-duplex dual-stream architecture (synchronized user audio, inner monologue, and system output at 320 ms latency—3.59x faster—with backchannel preservation and barge-in KV rollback)](assets/readme/duplex-compare-en.svg)

---

## Five-Part Hands-On Stack: Kernels · Micro-Toys · Workshops · Recipes · Workbenches

- **40 Standalone Pure-NumPy v3 Kernels + 6-Station `omni_mini` + 23 Legacy Packages**: [`codes/kernels/`](codes/kernels/README_EN.md) houses `G01`–`G40` zero-GPU modular kernels plus 6 v3 exercise suites; [`codes/omni_mini/`](codes/omni_mini/) chains a 6-station stateful pure-NumPy pipeline (`s01`–`s06`); [`codes/chapters/`](codes/chapters/README_EN.md) preserves all 23 legacy packages and 58 `core/*.py` modules unchanged for full backward compatibility.
- **18 Audible-Collapse Micro-Toys (`<120` lines each, [`codes/toys/`](codes/toys/README_EN.md))**: Single-file pure-NumPy scripts (`toy01`–`toy18`) exporting `-18 dBFS` shared-gain A/B WAVs from real speech masters. Run `.venv/bin/python scripts/omni_lab.py toy list --lang en` to inspect all 18 failure demonstrations, from aliasing, RVQ buzz, and tone collapse to sarcasm blindness, Audio-Zoom/MGRD, TMRoPE scaling, AudioSAE/SARSteer defense, and DeltaNet rollback.
- **5 Zero-GPU Engineering Workshops ([`workshops/`](workshops/README_EN.md))**: Five importable, unit-tested project repositories with **28 smoke tests** (`6+5+5+6+6`), all runnable offline via `--mode cpu-offline`. Verify every workshop in seconds with `.venv/bin/python scripts/omni_lab.py workshop smoke`.
- **10 Cloud & Single-GPU Engineering Recipes ([`codes/recipes/`](codes/recipes/README_EN.md))**: Isolates 8 single-A800 training/serving recipes (`r01`–`r08`, covering Whisper LoRA, Qwen-Omni Thinker SFT, GRPO/MGRD, Parakeet-TDT export, DiariZen+ReDimNet, vLLM-Omni, SARSteer guardrails, and heterogeneous quantization) plus `eval_bench.py` and `live_mic_100loc.py`, keeping the core pure-NumPy runtime clean.
- **Four Live Workbenches & 14 Active Browser Tools**: Explore [`labs.html`](https://nanless.github.io/omni-language-model-tutorial/site_en/labs.html) ([Local Tools Index](assets/readme/lab/README_EN.md), 14 active tools + 4 consolidated redirect shells = 18 HTML files), the Architecture Atlas [`architectures.html`](https://nanless.github.io/omni-language-model-tutorial/site_en/architectures.html) (59 exhibits across 12 tracks), the Ecosystem Dashboard [`ecosystem.html`](https://nanless.github.io/omni-language-model-tutorial/site_en/ecosystem.html) (278 pinned repos, 269 active corpora/benchmarks, 7 regulations, 27 lifecycle notices, and 29 license traps), and the Plain-Language Glossary [`glossary.html`](https://nanless.github.io/omni-language-model-tutorial/site_en/glossary.html).

---

<a id="curriculum-map"></a>

## Complete Directory, Workshops, and Maintainer Ledger (Expand on Demand)

<details>
<summary><strong>Expand Nine-Volume Directory: 44 Core Documents · 38 Workbooks · 16 Capstones · 8 Handbooks</strong></summary>

### 1. All 44 Core Documents (`Vol.0`–`Vol.7`) and 38 Standalone Exercise Workbooks

| Volume | Core Chapters (`chapters_en/`) | Standalone Workbooks (`exercises_en/`) |
| :--- | :--- | :--- |
| **Vol.0 · Beginner Ramp (4)** | [00 Overview](chapters_en/00_overview.md) · [00a Quickstart & VRAM](chapters_en/00a_quickstart.md) · [00b Sound I/O & Spectrograms](chapters_en/00b_sound-io-and-spectrograms.md) · [00c Interfaces & 20-Q Index](chapters_en/00c_audio-llm-interfaces-metrics.md) | Paired with `omni_lab.py doctor` and starter micro-toys rather than a separate workbook |
| **Vol.1 · Perception & ASR (9)** | [01 Problem Definition](chapters_en/01_problem-definition.md) · [02 Audio I/O & Clock Drift](chapters_en/02_audio-io-physics-classical-features.md) · [03 Front-End Gating & AEC](chapters_en/03_front-end-enhancement-aec-kws-vad.md) · [04 Continuous Encoders](chapters_en/04_continuous-audio-encoders-alignment.md) · [05 Eight SSL Families](chapters_en/05_self-supervised-speech-audio-ssl.md) · [06 Streaming ASR Core](chapters_en/06_streaming-asr-core-algorithms.md) · [07 Flagship ASR](chapters_en/07_flagship-asr-architectures.md) · [08 Alignment & Translation](chapters_en/08_asr-engineering-alignment-and-st.md) · [09 Diarization & AVSR](chapters_en/09_speaker-diarization-tse-avsr.md) | [ex01](exercises_en/ex01_problem-definition.md) · [ex02](exercises_en/ex02_audio-io-physics-classical-features.md) · [ex03](exercises_en/ex03_front-end-enhancement-aec-kws-vad.md) · [ex04](exercises_en/ex04_continuous-audio-encoders-alignment.md) · [ex05](exercises_en/ex05_self-supervised-speech-audio-ssl.md) · [ex06](exercises_en/ex06_streaming-asr-core-algorithms.md) · [ex07](exercises_en/ex07_flagship-asr-architectures.md) · [ex08](exercises_en/ex08_asr-engineering-alignment-and-st.md) · [ex09](exercises_en/ex09_speaker-diarization-tse-avsr.md) |
| **Vol.2 · Understanding & Omni Backbones (7)** | [10 Soundscapes & LALMs](chapters_en/10_general-audio-sed-music-lalm.md) · [11 Paralinguistics & Sarcasm](chapters_en/11_paralinguistics-emotion-asa.md) · [12 Omni Backbone Internals](chapters_en/12_omni-backbone-tmrope-deltanet.md) · [13 Thinker Backbones I](chapters_en/13_omni-thinker-architectures-part1.md) · [14 Thinker Backbones II](chapters_en/14_omni-thinker-architectures-part2.md) · [15 Reasoning & Long Memory](chapters_en/15_acoustic-reasoning-long-memory.md) · [16 AudioSAE & SARSteer](chapters_en/16_mechanistic-interp-audiosae-steer.md) | [ex10](exercises_en/ex10_general-audio-sed-music-lalm.md) · [ex11](exercises_en/ex11_paralinguistics-emotion-asa.md) · [ex12](exercises_en/ex12_omni-backbone-tmrope-deltanet.md) · [ex13](exercises_en/ex13_omni-thinker-architectures-part1.md) · [ex14](exercises_en/ex14_omni-thinker-architectures-part2.md) · [ex15](exercises_en/ex15_acoustic-reasoning-long-memory.md) · [ex16](exercises_en/ex16_mechanistic-interp-audiosae-steer.md) |
| **Vol.3 · Output, Full-Duplex & Serving (6)** | [17 Pluggable Speech Codecs](chapters_en/17_pluggable-speech-output-codecs.md) · [18 16-Step Duplex & WebRTC](chapters_en/18_full-duplex-16step-webrtc-svad.md) · [19 Duplex Architectures I](chapters_en/19_full-duplex-parallel-tdm-continuous.md) · [20 Duplex Architectures II](chapters_en/20_full-duplex-bypass-ssm-frontiers.md) · [21 Voice Agent Engineering](chapters_en/21_voice-agents-frameworks-edge-cases.md) · [22 Streaming Serving & Rollback](chapters_en/22_streaming-serving-quant-rollback.md) | [ex17](exercises_en/ex17_pluggable-speech-output-codecs.md) · [ex18](exercises_en/ex18_full-duplex-16step-webrtc-svad.md) · [ex19](exercises_en/ex19_full-duplex-parallel-tdm-continuous.md) · [ex20](exercises_en/ex20_full-duplex-bypass-ssm-architectures.md) · [ex21](exercises_en/ex21_voice-agents-frameworks-edge-cases.md) · [ex22](exercises_en/ex22_streaming-serving-quant-rollback.md) |
| **Vol.4 · Pretraining, RL & Safety (6)** | [23 Data & Omni Pretraining](chapters_en/23_data-pipelines-omni-pretraining.md) · [24 SFT & Offline Preference](chapters_en/24_multimodal-sft-offline-preference.md) · [25 Online RL I: 6 Optimizers](chapters_en/25_audio-online-rl-optimizers.md) · [26 Online RL II: 4 Battlefields](chapters_en/26_audio-online-rl-domains.md) · [27 Audio Safety Guardrails](chapters_en/27_audio-llm-safety-guardrails.md) · [28 Forgery, Watermarks & Law](chapters_en/28_forgery-localization-watermarks.md) | [ex23](exercises_en/ex23_data-pipelines-omni-pretraining.md) · [ex24](exercises_en/ex24_multimodal-sft-offline-preference.md) · [ex25](exercises_en/ex25_audio-online-rl-optimizers.md) · [ex26](exercises_en/ex26_audio-online-rl-domains.md) · [ex27](exercises_en/ex27_audio-llm-safety-guardrails.md) · [ex28](exercises_en/ex28_forgery-localization-watermarks.md) |
| **Vol.5 · Corpora, Benchmarks & Cases (6)** | [29 ASR & Multi-Speaker Corpora](chapters_en/29_corpora-asr-dialects-speaker.md) · [30 Understanding & 12 Core Formats (21 bundled `SPEC-01`–`SPEC-21`)](chapters_en/30_corpora-understanding-annotations.md) · [31 Eval Principles & Red Lines](chapters_en/31_eval-principles-anti-shortcuts.md) · [32 Benchmarks I (Tracks 1–2)](chapters_en/32_benchmarks-tracks-1-2-cases.md) · [33 Benchmarks II (Tracks 3–5)](chapters_en/33_benchmarks-tracks-3-5-cases.md) · [34 Benchmarks III (Tracks 6–7)](chapters_en/34_benchmarks-tracks-6-7-hardcases.md) | [ex29](exercises_en/ex29_corpora-asr-dialects-speaker.md) · [ex30](exercises_en/ex30_corpora-understanding-annotations.md) · [ex31](exercises_en/ex31_eval-principles-anti-shortcuts.md) · [ex32](exercises_en/ex32_benchmarks-tracks-1-2-cases.md) · [ex33](exercises_en/ex33_benchmarks-tracks-3-5-cases.md) · [ex34](exercises_en/ex34_benchmarks-tracks-6-7-hardcases.md) |
| **Vol.6 · Electives (3)** | [35 Acoustic Generation & Diffusion](chapters_en/35_elective-modern-acoustic-generation.md) · [36 Music, SFX & Separation](chapters_en/36_elective-music-sfx-av-separation.md) · [37 Spatial Arrays & Embodied](chapters_en/37_elective-spatial-arrays-avatars-embodied.md) | [ex35](exercises_en/ex35_elective-modern-acoustic-generation.md) · [ex36](exercises_en/ex36_elective-music-sfx-av-separation.md) · [ex37](exercises_en/ex37_elective-spatial-arrays-avatars-embodied.md) |
| **Vol.7 · Appendices & Capstones (3)** | [App. A Notation & 90 Namespaces](chapters_en/38_appendix-symbols-math.md) · [App. B Triage & 30-Q Checklist](chapters_en/39_appendix-triage-and-review.md) · [App. C Proofs & 6 Theorems](chapters_en/40_appendix-advanced-math.md) | [ex38 App. C Theorem Checks](exercises_en/ex38_appendix-advanced-math.md) · [CAP-01–CAP-16 System-Design Capstones](exercises_en/capstones.md) |

### 2. Vol.8 Source Handbooks (`HB-00`–`HB-07`), Layer-4 Ecosystem, and Web Extension

- **8 Layer-2 Source & Capstone Handbooks**: [HB-00 Index](codes/chapters/ch00/research_en/README.md) · [HB-01 Codecs](codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md) · [HB-02 Models](codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md) · [HB-03 Training & RL](codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md) · [HB-04 Serving & Agents](codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md) · [HB-05 Exercises & Audio](codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md) · [HB-06 Benchmarks & Licenses](codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md) · [HB-07 Capstone](codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)
- **4 Layer-4 Ecosystem Boards**: [Ecosystem Overview](ecosystem/README_EN.md) · [Pricing & TCO](ecosystem/pricing-and-tco_EN.md) · [Quarterly Selection](ecosystem/quarterly-selection_EN.md) · [API Sunset Calendar](ecosystem/sunset-calendar_EN.md)
- **1 Cross-Disciplinary Web Extension**: [Clinical Pathology, Neural Speech & Scientific Acoustics](docs/extensions/clinical-neuro-scientific-acoustics_EN.md) (index in [`docs/extensions/README_EN.md`](docs/extensions/README_EN.md))

### 3. Five Zero-GPU Engineering Workshops (`workshops/`, 28 Smoke Tests)

| Workshop | Directory | Core Modules | Related Chapters & Handbooks |
| :--- | :--- | :--- | :--- |
| **Workshop 1 · Full-Duplex Voice Agent + Async MCP** | [`workshops/01_voice_agent_duplex/`](workshops/01_voice_agent_duplex/) | Word-timestamp `played_ms` rollback, loopback MCP order fixture, dual-processor barge-in fence, and stereo forensics (6 smoke tests) | `Ch18`–`Ch21`, `HB-04`, `HB-07` |
| **Workshop 2 · Codec Probes, Bilingual MER & Red-Line CI** | [`workshops/02_codec_eval_and_redlines/`](workshops/02_codec_eval_and_redlines/) | Dual-locked text normalizer, tone pitch and fricative probes, and four-red-line compliance CI gate (5 smoke tests) | `Ch08`, `Ch17`, `Ch31`, `HB-01`, `HB-06` |
| **Workshop 3 · Audio Curation, Anti-Forgetting SFT & Talker Stitching** | [`workshops/03_omni_sft_data_and_lora/`](workshops/03_omni_sft_data_and_lora/) | PCM16/SNR/LSH curation pipeline, pure-NumPy text-replay defense, and Talker/Token2Wav stitching (5 smoke tests) | `Ch23`–`Ch24`, `HB-03` |
| **Workshop 4 · Streaming Bench, Edge Fallback, Watermarks & E-Stop** | [`workshops/04_streaming_edge_and_safety/`](workshops/04_streaming_edge_and_safety/) | Hop-normalized RTF/TTFA and KV VRAM ledger, RVQ watermark stress test, splice localization, and voice E-stop (6 smoke tests) | `Ch22`, `Ch28`, `Ch37`, `HB-04` |
| **Workshop 5 · Thinker Packing, Six RLVR Optimizers & SARSteer Red-Team** | [`workshops/05_thinker_rl_and_safety/`](workshops/05_thinker_rl_and_safety/) | `cu_seqlens` block-diagonal packing, six RLVR optimizers and KL $k_3$, MGRD/DuplexPO, SARSteer null-space steering, and `AR-01`–`AR-08` gate (6 smoke tests) | `Ch16`, `Ch24`–`Ch27`, `HB-03` |

```bash
.venv/bin/python scripts/omni_lab.py workshop list
.venv/bin/python scripts/omni_lab.py workshop smoke
.venv/bin/python -m unittest discover -s workshops -v
```

### 4. 18 Offline Browser HTML Files (14 Active Tools + 4 Consolidated Redirect Shells)

For online interactive use open [`labs.html`](https://nanless.github.io/omni-language-model-tutorial/site_en/labs.html); for local interactive use run `serve_site.py` first (`?lang=en` selects English when served locally or on GitHub Pages). See [`assets/readme/lab/README_EN.md`](assets/readme/lab/README_EN.md) for full instructions, and lower playback volume before clicking audio controls.

- **6 Active Interactive Labs**: [Lab 1 Compression & Distortion](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) · [Lab 2 Multi-Stream Alignment & TMRoPE](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en) · [Lab 3 Flow Matching, Diffusion & CFG](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab03_flow_matching_ode.html?lang=en) · [Lab 4 Full-Duplex Latency, 5-Arch Microscope & Barge-In](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) · [Lab 5 Audio RLVR, MGRD & DuplexPO](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en) · [Lab 6 Mixed Quantization, 200 ms Budget & Spatial](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en)
- **8 Active Micro-Simulators**: [Sim-01 Sampling/STFT/Mel/RoPE](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim01_math_sampling_stft_rope.html?lang=en) · [Sim-04 CTC & RNN-T/TDT Lattice](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim04_ctc_rnnt_lattice.html?lang=en) · [Sim-09 Data Mix & DPO](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim09_data_mix_replay.html?lang=en) · [Sim-12 WER/CER/MER Diff](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim12_wer_cer_mer_diff.html?lang=en) · [Sim-13 Watermarks & Privacy](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim13_watermark_privacy.html?lang=en) · [Sim-16 Lip-Sync & Voice E-Stop](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim16_av_lipsync_estop.html?lang=en) · [Sim-17 Sarcasm Reasoning & AudioSAE](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim17_audio_reasoning_sarcasm.html?lang=en) · [Sim-21 Variable-Length Packing & Masks](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim21_token_packing_mask_formats.html?lang=en)
- **4 Consolidated Redirect Shells**: `sim02_frontend_mel_rf.html` → `sim01?tab=mel_rf`, `sim14_masked_diffusion_lm.html` → `lab03?tab=mdlm`, `sim18_duplex_timeline_microscope.html` → `lab04?tab=microscope`, and `sim19_serving_rl_step_sandbox.html` → `lab06?tab=serving` or `lab05?tab=grpo`, preserving all query parameters for existing bookmarks.

</details>

<details>
<summary><strong>Expand Repository Tree, Inventory Counts & Maintainer Guides</strong></summary>

### Repository Directory Tree

```text
omni-language-model-tutorial/
├── chapters/ & chapters_en/          # 44 + 44 bilingual main documents (Vol.0–Vol.7)
├── exercises/ & exercises_en/        # 38 + 38 standalone workbooks (420 CLI) + capstones.md (16 CAP)
├── codes/
│   ├── kernels/                      # 40 standalone pure-NumPy v3 kernels (G01–G40) + 6 v3 exercise suites
│   ├── omni_mini/                    # 6-station stateful pure-NumPy pipeline (s01–s06)
│   ├── recipes/                      # 10 cloud/single-A800 & live-mic scripts (r01–r08 + eval + live_mic)
│   ├── toys/                         # 18 audible-collapse micro-toys (<120 lines each, toy01–toy18)
│   └── chapters/                     # 23 legacy packages (58 core/*.py), SOURCES.lock.json & HB-00–HB-07
├── workshops/                        # 5 zero-GPU workshops (28 smoke tests: 6+5+5+6+6)
├── ecosystem/                        # 4 + 4 Layer-4 live ecosystem documents
├── docs/                             # Reader guides, maintainer denylist & 1 + 1 web extension
├── figures/ & figures_en/            # 145 bilingual SVG pairs + 169 PNG pairs + 87 primary paper figures
├── assets/                           # 162 WAV + 120 Opus + 18 browser HTML + 20 HF Config + 21 annotation specs
├── schema/                           # counts_ssot, datasets_benchmarks_ssot, exercise_registry_v3 & SSOTs
├── reports/                          # Strict 21-file lock (13 evidence ledgers + 8 conservation JSONs)
├── dist/                             # PDF_MANIFEST.json (18 PDF/UA-1 volumes delivered via Releases)
└── scripts/                          # Builders, gates, 6 zero-hallucination guards, download_pdfs.py & omni_lab.py
```

### Verified Repository Inventory (Cutoff 2026-12-25, Aligned with `schema/counts_ssot.json`)

- **Bilingual Documents**: 44 + 44 core documents (`Vol.0` 4 + `Vol.1`–`Vol.5` 34 required spine + `Vol.6` 3 electives + `Vol.7` 3 appendices), 38 + 38 standalone workbooks (420 active CLI exercises plus 82 archived extension CLI specs), 16 + 16 standalone system-design capstones (`CAP-01`–`CAP-16`, counted separately), 8 + 8 Layer-2 source handbooks (`HB-00`–`HB-07`), 1 + 1 web extension, and 4 + 4 Layer-4 ecosystem boards.
- **Visuals & Audio**: 145 bilingual SVG pairs (290 SVGs: 98 teaching pairs + 47 native bilingual architecture pairs `svg_arch_*.svg`; Architecture Atlas showcases 59 exhibits across 12 tracks), 169 bilingual self-drawn PNG pairs with 99 quantitative JSON reports, 87 primary paper figures (54 Tier-1 + 33 Tier-2), 162 bundled WAVs (18 real masters + 9 LibriVox clips + 112 chapter contrastive WAVs + 23 dedicated Audio Pack v2 WAVs with `assets/audio/audio_peaks.json`), and 120 real-benchmark Opus clips (`assets/audio/real_bench/`, 20 shared-gain groups with `MANIFEST_REAL.json` and `audio_peaks_opus.json`).
- **Code, Verification & Specimens**: 40 standalone pure-NumPy v3 kernels (`G01`–`G40`) plus 23 legacy packages (58 `core/*.py` modules unchanged), 6-station `codes/omni_mini/`, 10 `codes/recipes/`, 18 `<120`-line micro-toys (`toy01`–`toy18`), 5 zero-GPU workshops (28 smoke tests: `6+5+5+6+6`), 926 non-circular numerical oracle checks plus 40-kernel / 155 transfer probes and 1,082 unit tests, 18 browser HTML files (14 active tools + 4 redirect shells), 8 top-level `scripts/omni_lab.py` subcommands (`list / labs / run / audio / doctor / toy / check / workshop`), 20 HF Config specimen groups totaling 25 files ([`assets/configs/specimens/CONFIGS_MANIFEST.json`](assets/configs/specimens/CONFIGS_MANIFEST.json)), and 21 annotation format specimens `SPEC-01`–`SPEC-21` ([`assets/annotations/specimens/SPECIMENS_MANIFEST.json`](assets/annotations/specimens/SPECIMENS_MANIFEST.json)).
- **Provenance & Governance**: 278 SHA-pinned open-source repositories (210 enabled by default / 68 isolated), 269 active corpora and benchmarks (144 corpora + 125 active benchmarks + `B46` retracted tombstone), 898 verified arXiv allowlist IDs, 7 global audio AI regulations, 27 API lifecycle notices, 29 four-layer license checks (`L01`–`L29`), strict 21-file `reports/` lock, six zero-hallucination guards (`N-01`–`N-06`), and 3 CI profiles (`zh-dev` / `ci-headless` / `full-release`).
- **Nine-Volume PDF/UA-1 Delivery**: 18 official tagged PDF/UA-1 volumes (`v3.0.0` measured total `3,829 pages / 178.03 MiB`: 9 Chinese at `1,839 pages / 96.72 MiB` + 9 English at `1,990 pages / 81.31 MiB`) are distributed via GitHub Releases; per-volume page counts, byte sizes, and SHA-256 checksums live in [`dist/PDF_MANIFEST.json`](dist/PDF_MANIFEST.json) for on-demand verified downloads via `scripts/download_pdfs.py`.

### Documentation and Engineering Guides

- **Reader & Review Guides**: [`docs/README.md`](docs/README.md) · [`docs/learning-path-en.md`](docs/learning-path-en.md) · [`docs/glossary.md#english`](docs/glossary.md#english) · [`docs/evidence-review.md#english`](docs/evidence-review.md#english) · [`docs/audio-listening.md#english`](docs/audio-listening.md#english) · [`docs/replay-duplex.md#english`](docs/replay-duplex.md#english) · [`docs/maintainers/denylist-and-governance.md#english`](docs/maintainers/denylist-and-governance.md#english)
- **Kernels, SSOTs & Snapshot**: [`codes/chapters/README_EN.md`](codes/chapters/README_EN.md) · [`codes/kernels/README_EN.md`](codes/kernels/README_EN.md) · [`codes/recipes/README_EN.md`](codes/recipes/README_EN.md) · [`codes/chapters/ch00/SOURCES.lock.json`](codes/chapters/ch00/SOURCES.lock.json) · [`schema/counts_ssot.json`](schema/counts_ssot.json) · [`reports/snapshots/2026-12.json`](reports/snapshots/2026-12.json)
- **Build Scripts & Contributor Charter**: [`scripts/README_EN.md`](scripts/README_EN.md) · [`scripts/book_manifest.json`](scripts/book_manifest.json) · [`AGENTS_EN.md`](AGENTS_EN.md)

</details>

<details>
<summary><strong>Expand Dual License, Governance & Citation</strong></summary>

- **Dual License**: Original software, scripts, micro-toys, and workshops use the [MIT License](LICENSE). Original textbook prose, research handbooks, and teaching figures use [CC BY-NC-SA 4.0](LICENSE-DOCS). Third-party components (including vendored offline MathJax), bundled real speech clips, and upstream repositories retain their original licenses; see [`THIRD_PARTY.md#english`](THIRD_PARTY.md#english), [`codes/chapters/ch00/THIRD_PARTY_EN.md`](codes/chapters/ch00/THIRD_PARTY_EN.md), and [`codes/chapters/ch00/COVERAGE_EN.md`](codes/chapters/ch00/COVERAGE_EN.md).
- **Governance & Citation**: [Contributing (`CONTRIBUTING.md`)](CONTRIBUTING.md#english) · [Citation (`CITATION.cff`)](CITATION.cff) · [Security Policy (`SECURITY.md`)](SECURITY.md) · [Code of Conduct (`CODE_OF_CONDUCT.md`)](CODE_OF_CONDUCT.md)

</details>
