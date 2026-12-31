# Nine-Volume Four-Track Learning Path and Four-Station Check

🌐 [简体中文](learning-path.md) ｜ **English**

[Orientation](../chapters_en/00_overview.md#sec-3) · [Script](../scripts/learning_path.py)

> **Link note**: Chapter links on this page point directly to source paths `../chapters_en/*.md` for GitHub and local editors; the static site stager (`scripts/stage_pages.py`) rewrites them automatically to `../site_en/*.html` when building GitHub Pages. Interactive browser-tool links append `?lang=en` so GitHub Pages and local HTTP previews (`scripts/serve_site.py`) render in English by default; when opening a local `.html` file directly over `file://`, open the plain `.html` path and use the top-right language toggle.

You do not need to read all nine volumes cover to cover before writing audio code. Spend ten minutes on the four-station interactive quiz below to calibrate intuition across sampling, frame hops, barge-in rollback, and spoken intent, then pick the shortest track for your background and goals.

---

## 1. Four-Station Interactive Check · Change One Condition at a Time

An assistant has enough audio to process an order request, and a lookup has succeeded. Should it read the result aloud? Predict what happens at each station, then identify the evidence still missing. Apply the same reasoning to a birdsong recording at the last stop.

### Start here

Work at the root of the repository or the fully extracted course bundle. The script uses Python 3.10 or later (3.12+ recommended) and NumPy. Check the interpreter with the first command. If it is missing or too old, follow the [quickstart](../chapters_en/00a_quickstart.md). On Windows PowerShell, replace `.venv/bin/python` with `.venv\Scripts\python.exe`.

```bash
.venv/bin/python --version
.venv/bin/python scripts/learning_path.py --lang en --quiz
.venv/bin/python scripts/learning_path.py --lang en --quiz --variant
```

Enter A, B, or C and press Return. The second round changes one condition per station. Append `--station 2` to either command to retry only the second station (choose any number from 1 to 4). Omit `--quiz` to see the results directly. The simulation runs in memory without accessing orders, recording audio, playing sound, or saving answers.

Keep three columns for each round. Write **your prediction, what the result establishes, and what you still need to measure**. Read the explanations below after trying the questions.

### Station 1 · Synthesize a vowel: when is the first group complete?

Start by converting samples to milliseconds. Run the quickstart module and compare it with the [response budget](../chapters_en/01_problem-definition.md#sec-1-4-2).

```bash
.venv/bin/python -m codes.chapters.ch00.first_omni_lab
.venv/bin/python -m codes.chapters.ch00.first_omni_lab --pool 8
```

The default two-frame group advances by 20 ms. The first window spans 25 ms and the next starts 10 ms later, so the group needs 35 ms of audio. Eight frames give an 80 ms hop and a 95 ms span. In the second round, four frames give 40 ms and 55 ms. None of these counts include queues, computation, or transport. To determine when the first packet arrives, record the reference event and packet receipt on a common clock.

**If you see 63 groups**, check the codebook. The four-frame quickstart module and `quickstart_demo` both give 63 groups. The former defaults to eight entries per stage and the latter uses four. Frame count alone cannot distinguish them.

### Station 2 · Interrupt a lookup: what happens to a late result?

Start with [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) and [turn-taking and semantic barge-in](../chapters_en/18_full-duplex-16step-webrtc-svad.md#sec-18-4). Distinguish [playback rollback and six-queue epoch flushing](../chapters_en/21_voice-agents-frameworks-edge-cases.md#sec-21-3) from [task-generation fencing `E21-04`](../exercises_en/ex21_voice-agents-frameworks-edge-cases.md#e21-04). Lower the volume before listening. Read Vol.3 in natural `Ch18 -> Ch21` order, then connect online RL alignment in Vol.4 [Ch. 26 §26.4.1 `DuplexPO`](../chapters_en/26_audio-online-rl-domains.md#sec-26-4-1).

Chunks end at 300 ms and 500 ms. Playback stops at 350 ms. Keeping only fully acknowledged chunks retains the first one. The receipt cannot tell us whether the listener understood the first 50 ms of the next chunk. Playback is the same in both rounds while the user's request changes.

- Replacing order 42 with 99 advances the main task from generation 1 to 2. The successful response for 42 is stale.
- A read-only delivery policy query leaves the main task at generation 1. It may accept the response for 42. Speaking still depends on who holds the turn.

**If the old order plays after a stop**, check both queued speech and the callback generation. Exercise `E21-04` demonstrates the rule with flight changes. Here the old order result arrives after the new result.

### Station 3 · Do perfect transcripts guarantee correct intent?

Review the [sarcasm example `E11-01`](../exercises_en/ex11_paralinguistics-emotion-asa.md#e11-01) and [paralinguistic cues](../chapters_en/11_paralinguistics-emotion-asa.md#sec-11-2). The two literal polarities are equally likely, sarcasm independently flips intent, and the transcript is perfect. Compare the success rates of trusting the words versus reversing their polarity.

At 25% sarcasm, trusting the words gives 75% accuracy. At 50%, either rule gives 50%, with zero bits of mutual information. At 75%, reversing the words gives 75% accuracy and about 0.1887 bit. The first and last conditions share the same accuracy yet require opposite decision rules.

**If an experiment beats this bound**, check independence and look for speaker cues shared by the training and test sets. The bound depends on the stated distribution.

### Station 4 · What can a spectral peak tell us about a field recording?

Read about [sampling and Nyquist aliasing](../chapters_en/02_audio-io-physics-classical-features.md#sec-2-1-1) alongside the [bioacoustics web extension](extensions/clinical-neuro-scientific-acoustics_EN.md), which shows a 6.2 kHz bird call folding to 1.8 kHz at 8 kHz sampling. Here a one-second cosine at an integer frequency stands in for a bird call, and the script compares the spectral peak with the folding formula under direct sampling without an anti-alias filter.

A 6412 Hz tone produces peaks at 1588 Hz and 6412 Hz when sampled at 8 kHz and 16 kHz respectively. At 9600 Hz both rates alias, yielding 1600 Hz and 6400 Hz. A low-pass filter before sampling can suppress the peak, and upsampling an 8 kHz file cannot restore lost frequencies.

**If accuracy rises after changing both recorder and site**, the improvement cannot yet be attributed to bandwidth. Derive paired versions of each high-rate recording, specify a common filtering rule, and hold the species split, classifier, and scoring method fixed before collecting more samples.

### Transfer the reasoning

A caller says *"That was fast"* and then changes the order number. How would you check the reply? Examine packet timing, playback progress, tool generation, and acoustic tone evidence separately. Measuring one does not settle the other three.

---

## 2. Two-Audience Split and Four Guided Tracks (Vol.0–Vol.8)

The monograph separates durable theory from volatile ecosystem data across **nine volumes (`Vol.0`–`Vol.8`, 44 chapters)**, paired with **38 standalone exercise workbooks** ([`exercises_en/README.md`](../exercises_en/README.md)), **16 system-design capstones** ([`exercises_en/capstones.md`](../exercises_en/capstones.md)), **8 source handbooks** (`HB-00`–`HB-07`), **5 zero-GPU workshops** ([`workshops/README_EN.md`](../workshops/README_EN.md)), and the online **Layer-4 Live Ecosystem** ([`ecosystem/README_EN.md`](../ecosystem/README_EN.md)).

### Two-Audience Starting Split

- **Audience 1 · Beginners and Cross-Domain Learners** (undergraduates, product/architecture leads, or engineers new to audio DSP): spend four hours reading **all four Vol.0 chapters** in order ([`00_overview`](../chapters_en/00_overview.md) -> [`00a`](../chapters_en/00a_quickstart.md) -> [`00b`](../chapters_en/00b_sound-io-and-spectrograms.md) -> [`00c`](../chapters_en/00c_audio-llm-interfaces-metrics.md)) while auditioning bundled WAVs and micro-toys, then start Track A or Track B. Skip `[★★]` advanced sections and Appendix C proofs on pass one.
- **Audience 2 · Text-LLM Researchers and Real-Time Voice Engineers** (already comfortable with Transformers, KV caches, or speech stacks): spend 45 minutes skimming latency tiers in [`00_overview`](../chapters_en/00_overview.md), VRAM formulas in [`00a`](../chapters_en/00a_quickstart.md), and sequence cliffs in [`00c`](../chapters_en/00c_audio-llm-interfaces-metrics.md). Skip `00b` basic I/O and jump straight into Track B, Track C, or Track D.

### Four Guided Learning Tracks

| Track | Target Audience & Goal | Required Reading Spine & Companion Assets | Safe to Skip on Pass One | Timeline & Deliverable |
|---|---|---|---|---|
| **Track A · 14-Day Beginner Sprint (`Omni-Mini`)** | Zero-background learners, product leads, and fast architecture orientation | **Vol.0** ([`00`](../chapters_en/00_overview.md)–[`00c`](../chapters_en/00c_audio-llm-interfaces-metrics.md)) -> **Vol.1** ([`Ch01`](../chapters_en/01_problem-definition.md)–[`Ch03`](../chapters_en/03_front-end-enhancement-aec-kws-vad.md), [`Ch06`](../chapters_en/06_streaming-asr-core-algorithms.md)) -> **Vol.2** ([`Ch10`](../chapters_en/10_general-audio-sed-music-lalm.md)–[`Ch13`](../chapters_en/13_omni-thinker-architectures-part1.md)) -> **Vol.3** ([`Ch17`](../chapters_en/17_pluggable-speech-output-codecs.md)–[`Ch18`](../chapters_en/18_full-duplex-16step-webrtc-svad.md)) -> **Vol.5** ([`Ch31`](../chapters_en/31_eval-principles-anti-shortcuts.md)) + [18 Micro-Toys](../codes/toys/README_EN.md) | **Vol.4**, **Vol.6**, `[★★]` sections, and [Appendix C](../chapters_en/40_appendix-advanced-math.md) | `14 days`: follow the [14-day schedule](../chapters_en/00_overview.md#omni-mini-14d) through `doctor` and audible collapse micro-toys |
| **Track B · Real-Time Voice Agent & Serving** | Backend, RTC, Voice Agent, edge, and inference serving engineers | **Vol.0** ([`00a`](../chapters_en/00a_quickstart.md), [`00c`](../chapters_en/00c_audio-llm-interfaces-metrics.md)) -> **Vol.1** ([`Ch02`](../chapters_en/02_audio-io-physics-classical-features.md)–[`Ch03`](../chapters_en/03_front-end-enhancement-aec-kws-vad.md), [`Ch06`](../chapters_en/06_streaming-asr-core-algorithms.md)–[`Ch09`](../chapters_en/09_speaker-diarization-tse-avsr.md)) -> **Vol.2** ([`Ch12`](../chapters_en/12_omni-backbone-tmrope-deltanet.md)) -> **Vol.3** ([`Ch17`](../chapters_en/17_pluggable-speech-output-codecs.md)–[`Ch22`](../chapters_en/22_streaming-serving-quant-rollback.md)) -> [Appendix B](../chapters_en/39_appendix-triage-and-review.md#sec-39-3) + [`CAP-07`](../exercises_en/capstones.md#cap-07)–[`CAP-10`](../exercises_en/capstones.md#cap-10) + [`HB-04`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md) + Workshops 01/04 | **Vol.4** pretraining internals, **Vol.6** electives, and discrete diffusion proofs | `2–3 weeks`: ship sub-`400 ms` rollback, quantization probes, and on-call triage playbooks |
| **Track C · Data Curation, Fine-Tuning, RL & Selection** | ML leads, post-training engineers, and evaluation/selection reviewers | **Vol.0** ([`00a`](../chapters_en/00a_quickstart.md), [`00c`](../chapters_en/00c_audio-llm-interfaces-metrics.md)) -> **Vol.1** ([`Ch01`](../chapters_en/01_problem-definition.md), [`Ch04`](../chapters_en/04_continuous-audio-encoders-alignment.md)–[`Ch05`](../chapters_en/05_self-supervised-speech-audio-ssl.md), [`Ch08`](../chapters_en/08_asr-engineering-alignment-and-st.md)) -> **Vol.4** ([`Ch23`](../chapters_en/23_data-pipelines-omni-pretraining.md)–[`Ch28`](../chapters_en/28_forgery-localization-watermarks.md)) -> **Vol.5** ([`Ch29`](../chapters_en/29_corpora-asr-dialects-speaker.md)–[`Ch34`](../chapters_en/34_benchmarks-tracks-6-7-hardcases.md)) -> [`CAP-11`](../exercises_en/capstones.md#cap-11)–[`CAP-14`](../exercises_en/capstones.md#cap-14) + [`HB-03`](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md) / [`HB-06`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md) + Workshops 02/03/05 + [Live Ecosystem](../ecosystem/README_EN.md) | Basic I/O in `00b`, **Vol.6** electives, and [Appendix C](../chapters_en/40_appendix-advanced-math.md) | `2–3 weeks`: deliver decontaminated curation, anti-forgetting SFT, four-red-lines CI, and TCO tables |
| **Track D · Full-Stack Research & Frontier Electives** | Graduate students, speech scientists, and omni-modal researchers | Full **Vol.1**–**Vol.5** spine (deep dive on [`Ch11`](../chapters_en/11_paralinguistics-emotion-asa.md)–[`Ch16`](../chapters_en/16_mechanistic-interp-audiosae-steer.md), [`Ch23`](../chapters_en/23_data-pipelines-omni-pretraining.md)–[`Ch28`](../chapters_en/28_forgery-localization-watermarks.md), [`Ch29`](../chapters_en/29_corpora-asr-dialects-speaker.md)–[`Ch34`](../chapters_en/34_benchmarks-tracks-6-7-hardcases.md)) -> **Vol.6** ([`Ch35`](../chapters_en/35_elective-modern-acoustic-generation.md)–[`Ch37`](../chapters_en/37_elective-spatial-arrays-avatars-embodied.md)) -> **Vol.7** ([App. A](../chapters_en/38_appendix-symbols-math.md), [App. C](../chapters_en/40_appendix-advanced-math.md), [38 Workbooks](../exercises_en/README.md)) -> **Vol.8** (`HB-00`–`HB-07` & 5 workshops) | Environment setup in `00a`; select one primary **Vol.6** elective first | `6–12 weeks`: connect theorem proofs and 40 NumPy kernels to A800 reproductions |

---

## 3. Nine-Volume Master Map (44 Chapters · 38 Workbooks · 16 Capstones · 8 Handbooks · 5 Workshops)

| Volume / Layer | Core Coverage | Direct Source Entry Points |
|---|---|---|
| **Vol.0 · Beginner Ramp (4 chapters)** | Audience and tracks, hardware VRAM formulas, sound I/O and spectrograms, audio-LLM interfaces, and `Q1–Q20` | [00 Overview](../chapters_en/00_overview.md) · [`00a`](../chapters_en/00a_quickstart.md) · [`00b`](../chapters_en/00b_sound-io-and-spectrograms.md) · [`00c`](../chapters_en/00c_audio-llm-interfaces-metrics.md) |
| **Vol.1 · Perception & ASR (9 chapters)** | Problem definition, containers and clock drift, denoising/AEC/wake/VAD, continuous encoders, SSL, streaming and flagship ASR, alignment and ST, multi-speaker | [`Ch01`](../chapters_en/01_problem-definition.md) · [`Ch02`](../chapters_en/02_audio-io-physics-classical-features.md) · [`Ch03`](../chapters_en/03_front-end-enhancement-aec-kws-vad.md) · [`Ch04`](../chapters_en/04_continuous-audio-encoders-alignment.md) · [`Ch05`](../chapters_en/05_self-supervised-speech-audio-ssl.md) · [`Ch06`](../chapters_en/06_streaming-asr-core-algorithms.md) · [`Ch07`](../chapters_en/07_flagship-asr-architectures.md) · [`Ch08`](../chapters_en/08_asr-engineering-alignment-and-st.md) · [`Ch09`](../chapters_en/09_speaker-diarization-tse-avsr.md) |
| **Vol.2 · Understanding & Omni Backbones (7 chapters)** | Soundscapes and music LALMs, paralinguistics and sarcasm, TMRoPE/DeltaNet internals, flagship Thinkers Parts 1–2, acoustic reasoning, AudioSAE steering | [`Ch10`](../chapters_en/10_general-audio-sed-music-lalm.md) · [`Ch11`](../chapters_en/11_paralinguistics-emotion-asa.md) · [`Ch12`](../chapters_en/12_omni-backbone-tmrope-deltanet.md) · [`Ch13`](../chapters_en/13_omni-thinker-architectures-part1.md) · [`Ch14`](../chapters_en/14_omni-thinker-architectures-part2.md) · [`Ch15`](../chapters_en/15_acoustic-reasoning-long-memory.md) · [`Ch16`](../chapters_en/16_mechanistic-interp-audiosae-steer.md) |
| **Vol.3 · Speech Output, Full-Duplex & Serving (6 chapters)** | Pluggable speech codecs, 16-step WebRTC/AEC3/sVAD, parallel/TDM/continuous duplex, bypass/SSM frontiers, Voice Agents, streaming serving and quantization | [`Ch17`](../chapters_en/17_pluggable-speech-output-codecs.md) · [`Ch18`](../chapters_en/18_full-duplex-16step-webrtc-svad.md) · [`Ch19`](../chapters_en/19_full-duplex-parallel-tdm-continuous.md) · [`Ch20`](../chapters_en/20_full-duplex-bypass-ssm-frontiers.md) · [`Ch21`](../chapters_en/21_voice-agents-frameworks-edge-cases.md) · [`Ch22`](../chapters_en/22_streaming-serving-quant-rollback.md) |
| **Vol.4 · Pretraining, SFT, Online RL & Safety (6 chapters)** | Data pipelines and omni pretraining, multimodal SFT and offline preference, online RL optimizers and domains, safety guardrails, forgery localization and watermarks | [`Ch23`](../chapters_en/23_data-pipelines-omni-pretraining.md) · [`Ch24`](../chapters_en/24_multimodal-sft-offline-preference.md) · [`Ch25`](../chapters_en/25_audio-online-rl-optimizers.md) · [`Ch26`](../chapters_en/26_audio-online-rl-domains.md) · [`Ch27`](../chapters_en/27_audio-llm-safety-guardrails.md) · [`Ch28`](../chapters_en/28_forgery-localization-watermarks.md) |
| **Vol.5 · Corpora, Benchmarks & Case Studies (6 chapters)** | ASR/dialect/speaker corpora, understanding annotations, anti-shortcut evaluation red lines, seven-track benchmarks and multi-model hard cases | [`Ch29`](../chapters_en/29_corpora-asr-dialects-speaker.md) · [`Ch30`](../chapters_en/30_corpora-understanding-annotations.md) · [`Ch31`](../chapters_en/31_eval-principles-anti-shortcuts.md) · [`Ch32`](../chapters_en/32_benchmarks-tracks-1-2-cases.md) · [`Ch33`](../chapters_en/33_benchmarks-tracks-3-5-cases.md) · [`Ch34`](../chapters_en/34_benchmarks-tracks-6-7-hardcases.md) |
| **Vol.6 · Frontier Electives (3 chapters)** | Modern acoustic generation and discrete diffusion, music/SFX and prompted separation, spatial arrays, avatars, and embodied E-stop | [`Ch35`](../chapters_en/35_elective-modern-acoustic-generation.md) · [`Ch36`](../chapters_en/36_elective-music-sfx-av-separation.md) · [`Ch37`](../chapters_en/37_elective-spatial-arrays-avatars-embodied.md) |
| **Vol.7 · Workbooks & Appendices (3 apps + 38 workbooks + 16 CAPs)** | 137 symbols and 11 flagship layouts (App. A), 8 failure cheat sheets and 30 review checks (App. B), advanced proofs (App. C), workbooks, and capstones | [App. A](../chapters_en/38_appendix-symbols-math.md) · [App. B](../chapters_en/39_appendix-triage-and-review.md) · [App. C](../chapters_en/40_appendix-advanced-math.md) · [38 Workbooks](../exercises_en/README.md) · [16 Capstones](../exercises_en/capstones.md) |
| **Vol.8 · Source Handbooks & Workshops (8 handbooks + 5 workshops)** | `HB-00`–`HB-07` multi-GPU source guides and recipes; Workshops 01–04 plus Workshop 05 (Thinker RL & safety) zero-GPU codebases | [HB-00](../codes/chapters/ch00/research_en/README.md) · [HB-01](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md) · [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md) · [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md) · [HB-04](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md) · [HB-05](../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md) · [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md) · [HB-07](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md) · [5 Workshops](../workshops/README_EN.md) · [Workshop 05](../workshops/05_thinker_rl_and_safety/README_EN.md) |
| **Layer-4 · Live Ecosystem & Extensions** | Commercial API rates and self-hosted TCO, quarterly selection matrix, API sunset calendar, and clinical/neuro/bio/industrial extensions | [Ecosystem Index](../ecosystem/README_EN.md) · [Pricing & TCO](../ecosystem/pricing-and-tco_EN.md) · [Selection](../ecosystem/quarterly-selection_EN.md) · [Sunset Calendar](../ecosystem/sunset-calendar_EN.md) · [Web Extensions](extensions/README_EN.md) |

---

## 4. Zero-GPU Four-Step Hands-On Loop

After completing the four-station reasoning checks and picking a track, execute this four-step CPU-only loop on any standard laptop:

1. **Environment check and audible micro-toys**: Run `.venv/bin/python scripts/omni_lab.py doctor` for a 10-second check, then audition the 18 standalone micro-toys ([`codes/toys/README_EN.md`](../codes/toys/README_EN.md), command `.venv/bin/python scripts/omni_lab.py toy 01..18`) to hear aliasing, tonal flattening, sarcasm blindness, and vocoder quantization artifacts directly.
2. **Workbooks, interactive browser tools, and student stub checks**: Pair the 38 standalone exercise workbooks ([`exercises_en/README.md`](../exercises_en/README.md)) and 16 system-design capstones ([`exercises_en/capstones.md`](../exercises_en/capstones.md)) with zero-leakage stubs under `codes/chapters/ch*/student/` verified via `.venv/bin/python scripts/omni_lab.py check --lang en`. Explore offline browser tools ([Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en), [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en), and chapter micro-simulators) to perturb parameters visually.
3. **Parameterized gain-matched listening and real-benchmark audition**: All 18 deterministic audio generators support `--guide --lang {zh,en}`; chapters with custom parameter sweeps export gain-matched A/B WAV pairs, `MANIFEST.json`, and an offline `index.html` player to `/tmp/omni_custom_audio/<ch>` so you can hear sample-rate, bitrate, SNR, packet-loss, and reverberation trade-offs directly, alongside the **120 real-world benchmark Opus clips** across 20 shared-gain groups under [`assets/audio/real_bench/`](../assets/audio/real_bench/MANIFEST_REAL.json).
4. **Five workshops and end-to-end capstone**: Run `.venv/bin/python scripts/omni_lab.py workshop smoke` across all five zero-GPU workshops (including [`workshops/05_thinker_rl_and_safety/README.md`](../workshops/05_thinker_rl_and_safety/README_EN.md)), then continue to [HB-07 End-to-End Voice Agent & Omni SFT Capstone](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md) across its four-stage `Stage A–D` roadmap and six-dimension rubric.
