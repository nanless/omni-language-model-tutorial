# Chapter 33 · Audio Evaluation Benchmarks (Part II): 24 Core Benchmarks and 24 Diagnostic Cases Across Tracks 3–5

🌐 [简体中文](../chapters/33_benchmarks-tracks-3-5-cases.md) ｜ **English**

> **Vol.5 Mid-Volume Scope**: Building on the four audio evaluation red lines and eight anti-shortcut rules (`AR-01`–`AR-08`) established in [Chapter 31](31_eval-principles-anti-shortcuts.md), together with the `21` core benchmarks and `Q-01`–`Q-20` diagnostic cases across Tracks 1–2 in [Chapter 32](32_benchmarks-tracks-1-2-cases.md), this chapter tackles the arenas that separate next-generation omni-modal audio models from legacy pipelines. It covers **Track 3 (deep acoustic reasoning, ultra-long audio, and multimodal fusion: `15` core benchmarks)**, **Track 4 (spoken dialogue, instruction retention, and voice agents: `6` core benchmarks)**, and **Track 5 (full-duplex dialogue and millisecond turn-taking dynamics: `3` core benchmarks)**. In total, it locks in **`24` core SSOT benchmarks** (linked with sibling suites) and dissects **`24` multi-angle diagnostic cases (`Q-21`–`Q-44`)** aligned one-to-one with `assets/eval_recipes/benchmarks_cli.json` across angles `A06`–`A11`.
>
> - **Dual-Track Reading Path (`Skip-to-Delta`)**: Researchers focused on audio understanding and Thinker deliberation can skip introductory recap and move straight to **§33.1 (deep acoustic reasoning and `<think>` inverted scaling)**, **§33.2 (ultra-long audio retrieval and native tri-modal ablations)**, and cases `Q-21`–`Q-40`. Architects building real-time voice support, tool calling, or full-duplex products can prioritize **§33.3 (spoken forgetting tax, empty-shell format gating, and multi-step voice tool calling)** and **§33.4 (four-generation full-duplex evolution, backchannel preservation, and millisecond barge-in failures)**, then probe thresholds directly inside `Sim-17`, `Sim-18`, and `Lab-04`.
> - **Estimated Reading Budget**: High-level map of 24 core benchmarks and anti-shortcut gates across Tracks 3–5 `30 min` | Full equations, 24 diagnostic dissections, and original paper figures `75 min` | Running `eval_bench.py --mode dry-run` alongside `Sim-17` and `Sim-18` experiments `35 min`.
> - **Cross-Chapter Handoff**: Chapter 32 tested whether a model hears words clearly and tags shallow acoustic cues, whereas production demands detecting sarcasm, reasoning across hour-long recordings, canceling stale tools mid-utterance under noise, and obeying millisecond conversational etiquette. This chapter closes Tracks 3–5 with `24` core benchmarks and `24` cases, before [Chapter 34](34_benchmarks-tracks-6-7-hardcases.md) completes Tracks 6–7 (`20` safety, anti-spoofing, and generation benchmarks), the final `16` cases, and `5` cross-model hard-case dissections.

Two recurring failures from real evaluation reviews expose why Tracks 3–5 matter so much. The first comes from the multi-hop acoustic reasoning benchmark **`SAKURA`** (Yang et al., `arXiv:2505.13237`). When an audio language model hears a low-frequency elephant trumpet and answers a single-hop perception question ("Which animal made this sound?"), it immediately answers "elephant". Yet on the paired two-hop question ("Which physical trait belongs to the animal heard here?"), the same model picks the wrong option among `A. Feathers and beak`, `B. Trunk and tusks`, and `C. Scales and fins`, as though the acoustic cue evaporated upon entering reasoning.

The second failure plays out live in full-duplex voice products. When a user offers a brief `350 ms` backchannel ("mm-hmm, go on"), a legacy half-duplex assistant trips its VAD barge-in logic and flushes the playback buffer, shattering normal delivery. Conversely, when the user genuinely interrupts mid-sentence ("Stop—do not book Paris, switch to Lyon"), the system finishes submitting the obsolete booking anyway.

Together, these two failures define the core mission of Tracks 3–5. Evaluation must go beyond checking whether an answer sounds plausible. It must prove whether the model genuinely reasoned over acoustic evidence rather than guessing from text priors, peeking at static video frames, or gaming a zero-interruption score by staying silent.

![Figure 33-1 (33-SVG-1): Complete map of 24 core benchmarks, six diagnostic angles, and 24 cases (Q-21–Q-44) across Tracks 3–5](../figures_en/svg/svg_v3_v5_05_tracks35_24bench_24cases.svg)

*Figure 33-1 (33-SVG-1) uses a two-panel layout to map the chapter: top Panel A organizes Track 3 (`15` benchmarks covering reasoning, long audio, and multimodal fusion), Track 4 (`6` benchmarks for spoken dialogue and voice agents), and Track 5 (`3` benchmarks for full-duplex interaction); bottom Panel B maps all `24` diagnostic cases (`Q-21`–`Q-44`) across angles `A06`–`A11`.*

> **Minimal Operational Metrics Box (Tracks 3–5 Core Criteria)**
>
> - **Net Acoustic Gain ($\Delta_{\mathrm{audio}} \uparrow$) and Multi-Hop Conditional Retention ($\rho_{\mathrm{multi}\mid\mathrm{single}} \uparrow$)**: $\Delta_{\mathrm{audio}}$ measures accuracy gain from real audio over a zeroed-waveform Audio-Blind control, blocking text-prior shortcut models; $\rho_{\mathrm{multi}\mid\mathrm{single}}$ measures the share of single-hop wins retained on paired multi-hop questions to diagnose broken reasoning chains.
> - **Format-Content Joint Pass Rate ($\mathrm{OSR} \uparrow$) and Relative Forgetting Rate ($\Delta_{\mathrm{forget}} \downarrow$)**: $\mathrm{OSR}$ enforces a strict logical AND between explicit format compliance (such as JSON schema or sentence limits) and semantic correctness, blocking empty-shell JSON hacks; $\Delta_{\mathrm{forget}}$ must compare text and speech inputs on the **exact same base LLM**.
> - **Five-Axis Full-Duplex Pareto Tuple (Pause TOR $\downarrow$, BC TOR $\downarrow$, Smooth TOR $\uparrow$, Stop-Latency $\downarrow$, Semantic Coherence $\uparrow$)**: All five metrics must appear in the same table; reporting low Pause TOR alone allows a silent "mute model" to score zero false cut-ins.

### Core Chapter Symbols

| Symbol | Meaning and Engineering Intuition | First Seen |
|---|---|---|
| $\Delta_{\mathrm{audio}},\ \mathrm{Acc}_{\mathrm{audio}},\ \mathrm{Acc}_{\mathrm{blind}}$ | Net acoustic gain, full-audio accuracy, and silent-ablation accuracy | §33.1.1 |
| $\rho_{\mathrm{multi}\mid\mathrm{single}},\ \mathcal{S}_{\mathrm{single}},\ \mathcal{S}_{\mathrm{multi}}$ | Multi-hop retention conditioned on single-hop wins, plus single-hop and multi-hop correct sets | §33.1.2 |
| $\Delta_{\mathrm{AV\text{-}V}},\ \Delta_{\mathrm{sub}}$ | Net native-audio gain over vision-only input and shortcut inflation from external subtitles | §33.2.2 |
| $\Delta_{\mathrm{forget}},\ S_{\mathrm{text}},\ S_{\mathrm{speech}}$ | Same-backbone speech modality forgetting rate and paired text/speech scores | §33.3.1 |
| $\mathrm{OSR},\ \mathrm{IFR},\ \mathrm{SCR}$ | Joint format-semantic pass rate, format compliance indicator, and semantic correctness indicator | §33.3.2 |
| $\mathrm{Pass}^k,\ \mathrm{Pass}@1,\ p$ | Probability of $k$ consecutive enterprise tool successes, single-trial pass rate, and per-trial success probability | §33.3.3 |
| $\mathrm{TOR}_{\mathrm{pause}},\ \mathrm{TOR}_{\mathrm{bc}},\ L_{\mathrm{stop}}$ | Thinking-pause cut-in rate, backchannel false-stop rate, and true barge-in stop latency (`ms`) | §33.4.1 |

---

<a name="sec-33-1"></a>

## 33.1 Track 3 (Part I): General Acoustic Understanding, Paralinguistics, and Multi-Hop Reasoning

Earlier Track 2 suites—including **`AIR-Bench`** (`B14`, `arXiv:2402.07729`), **`AudioBench`** (`B15`, `arXiv:2406.16020`), **`SD-Eval`** (`B19`, `arXiv:2406.13340`), and **`Dynamic-SUPERB Phase-2`** (`B27`, `arXiv:2411.05361`)—already checked sound-event tagging, emotion labels, and why ASR-to-text cascades collapse on environmental sound and music. Track 3 raises the bar from spotting isolated labels to **fusing multi-segment acoustic evidence, paralinguistic prosody, and domain knowledge into multi-step inference**. This section examines the `6` core SSOT benchmarks in this half (`B01`, `B02`, `B03`, `B05`, `B18`, `B123`) alongside `10` diagnostic cases (`Q-21`–`Q-22`, `Q-25`–`Q-32`).

<a name="sec-33-1-1"></a>

### 33.1.1 Flagship Arenas: MMAU and MMAU-Pro (B01 / B02)

**`MMAU`** (Massive Multi-Task Audio Understanding and Reasoning, `B01`, Sakshi et al., `arXiv:2410.19168`, `[Commercial Green]`) and its upgraded successor **`MMAU-Pro`** (`B02`, Kumar et al., `arXiv:2508.13992`, `[Commercial Green]`) form the primary watershed for Audio General Intelligence. Under SSOT accounting, `MMAU` gathers `10,000` clips across speech, environmental sound, and music spanning `27` expert reasoning skills. Reports must always separate `Sound / Music / Speech` tracks, macro `Avg`, and the boundary between public `test-mini` (`1,000` items) and blind `test` (`9,000` items). A frequent reproducibility error is mixing the initial release with revision **`v05.15.25`** in one table: identical frozen weights shift by `5–6` percentage points between revisions, so every citation must state its exact version string.

![Figure 33-2: Original MMAU distribution across 27 expert perception and reasoning skills spanning speech, sound, and music (PF-19)](../figures/papers/tier1/PF-19.png)

*Figure 33-2 is reproduced from `MMAU` Fig. 5 (`PF-19`, Sakshi et al., `arXiv:2410.19168`, CC BY 4.0). Unlike classical acoustic tagging datasets, questions span temporal event causality, physical source mechanics, harmonic music theory, and paralinguistic pragmatics, filtering out ASR-only pipelines.*

Once frontier models crossed `70%` on public `MMAU`, two subtle loopholes surfaced. First, some multiple-choice items could be guessed from option semantics without listening at all. Second, real acoustic diagnostics require cross-clip comparison, binaural localization, and multi-minute nested soundscapes. **`MMAU-Pro`** answers both gaps by expanding to `49` skills and `5,305` curated test instances (see the companion reference link to [MMAU-Pro architecture figure](../figures/papers/tier2/PF-49.png), `PF-49`, Kumar et al., `arXiv:2508.13992`, Fig. 3, CC BY 4.0). Keep one strict counting rule in mind: **`5,305` counts test instances rather than audio files**, because multi-audio comparison items attach multiple clips per instance. By filtering text-solvable items and adding binaural spatial cues plus non-Western music (such as Indian ragas and West African kora), `MMAU-Pro` still leaves frontier models nearly `20` percentage points behind human experts.

To block text-prior guessing mathematically, Chapter 31's `AR-01` anti-auditory-blindness gate becomes mandatory across Track 3 (`[T1]` core skeleton):

$$
\Delta_{\mathrm{audio}} = \mathrm{Acc}_{\mathrm{audio}} - \mathrm{Acc}_{\mathrm{blind}}, \qquad \mathrm{NGR}_{\mathrm{audio}} = \frac{\mathrm{Acc}_{\mathrm{audio}} - \mathrm{Acc}_{\mathrm{blind}}}{1 - \mathrm{Acc}_{\mathrm{blind}}}
\tag{33-1}
$$

Here, $\mathrm{Acc}_{\mathrm{audio}} \in [0, 1]$ denotes accuracy with the intact source waveform, $\mathrm{Acc}_{\mathrm{blind}} \in [0, 1]$ represents blind accuracy when the waveform is zeroed out (or replaced by equal-duration silence) under identical prompts and options, $\Delta_{\mathrm{audio}}$ denotes net acoustic gain, and $\mathrm{NGR}_{\mathrm{audio}}$ represents normalized acoustic gain above the blind floor.

A quick hand check verifies the degenerate limit. Suppose a model scores $\mathrm{Acc}_{\mathrm{audio}} = 0.80$ on a 4-way reasoning set. If muting the audio still leaves $\mathrm{Acc}_{\mathrm{blind}} = 0.70$, then $\Delta_{\mathrm{audio}} = 0.10$, exposing heavy reliance on text priors. A genuinely grounded model instead drops near chance ($\mathrm{Acc}_{\mathrm{blind}} = 0.25$), yielding $\Delta_{\mathrm{audio}} = 0.55$ and $\mathrm{NGR}_{\mathrm{audio}} = 0.55 / 0.75 \approx 0.733$. Whenever $\mathrm{Acc}_{\mathrm{blind}} \to \mathrm{Acc}_{\mathrm{audio}}$, net gain collapses to zero and fails `AR-01`.

<a name="sec-33-1-2"></a>

### 33.1.2 Flagship Arenas: MMAR, SAKURA, and Inverted Scaling Diagnostics (B03 / B05)

While the `MMAU` family measures breadth across skills, **`MMAR`** (`B03`, `arXiv:2505.13032`, `[Commercial Green]`) and **`SAKURA`** (`B05`, `arXiv:2505.13237`, `[Commercial Green]`) target the two core pathologies of deep audio reasoning: **long chain-of-thought hallucination drift** and **perception-to-reasoning chain breakage**.

`MMAR` curates `1,000` real-world audio questions spanning signal, perceptual, semantic, and cultural layers across `7` single and composite `Speech / Sound / Music` subsets (official totals and all seven modality slices must be reported side by side). Large-scale evaluations on `MMAR` exposed a striking **audio `<think>` inverted scaling** failure. In pure-text math, longer chains of thought typically help. In audio reasoning, however, ungrounded models generating `200–400` tokens inside `<think>` attend increasingly to their own freshly emitted text while forgetting front-end acoustic features. Given a wedding organ stopping abruptly, a crisp metallic drop, and a whisper asking "Was that the ring?", ungrounded slow-thinking models hallucinate a phone ringing in church.

![Figure 33-3: Quantitative comparison of audio chain-of-thought inverted scaling and recovery under modality-grounded reasoning distillation (MGRD)](../figures_en/fig38_ch07_audio_cot_inverted_scaling.png)

*Figure 33-3 contrasts accuracy decay as ungrounded `<think>` length grows against monotonic positive scaling restored through modality-grounded reasoning distillation (MGRD) and counterfactual audio-masking rewards. One scripting detail is equally critical on `MMAR`: evaluators must strip `<think>...</think>` blocks before option extraction, or stray option letters mentioned mid-thought will corrupt regex scoring.*

Complementing `MMAR`, **`SAKURA`** enforces a surgical paired design across four attributes—**speaker gender, spoken language, emotion, and animal vocalization**. Every audio clip pairs one **single-hop perception prompt** (for example, identifying the caller's emotion) with one **multi-hop reasoning prompt** (identifying the worst customer-support response for a caller in that state). This pairing directly defines multi-hop retention conditioned on single-hop accuracy (`[T1]` core skeleton):

$$
\rho_{\mathrm{multi}\mid\mathrm{single}} = \frac{\lvert \mathcal{S}_{\mathrm{single}} \cap \mathcal{S}_{\mathrm{multi}} \rvert}{\lvert \mathcal{S}_{\mathrm{single}} \rvert}, \qquad G_{\mathrm{chain}} = \mathrm{Acc}_{\mathrm{single}} - \mathrm{Acc}_{\mathrm{multi}}
\tag{33-2}
$$

Here, $\mathcal{S}_{\mathrm{single}}$ denotes the subset of items answered correctly on single-hop perception, $\mathcal{S}_{\mathrm{multi}}$ represents the subset answered correctly on paired multi-hop inference, $\rho_{\mathrm{multi}\mid\mathrm{single}} \in [0, 1]$ denotes how reliably perceived acoustic facts survive downstream reasoning, and $G_{\mathrm{chain}}$ represents the perception-to-reasoning drop in percentage points (`pp`). On `100` animal-sound pairs, suppose a model gets `80` single-hop items right ($\mathrm{Acc}_{\mathrm{single}} = 80\%$), keeps only `48` of those `80` right on multi-hop traits, and guesses `4` additional multi-hop items right despite failing single-hop perception. Headline multi-hop accuracy reads `52%`, yet true conditional retention is $\rho_{\mathrm{multi}\mid\mathrm{single}} = 48 / 80 = 60\%$: a full `40%` of already-perceived acoustic evidence leaks away inside the language backbone.

<a name="sec-33-1-3"></a>

### 33.1.3 Core Companion Cards: Big-Bench Audio, SpeechMMLU, and Paralinguistic Bridges (B18 / B123)

Two companion benchmarks in Track 3 measure how much logical and academic intelligence is lost solely from shifting text tasks into spoken form:

- **`Big-Bench Audio` (`B18`, `[Commercial Green]`)**: Converts `250` items each from four classic logic tasks—Navigate, Formal Fallacies, Object Counting, and Web of Lies (`1,000` spoken items total). Reports **must separate Speech-to-Text (`S2T`) from Speech-to-Speech (`S2S`)** and never merge results with the `BBH` slice inside `VoiceBench`. Many models solve spatial navigation in `S2T` by writing intermediate text scratchpads, yet collapse toward random chance in direct `S2S` once verbal working memory overflows.
- **`SpeechMMLU` (`B123`, released with `MiMo-Audio`, `arXiv:2512.23808`, `[Conditional Yellow]`)**: Reframes `8,549` multiple-choice items across `34` academic subjects into few-shot spoken QA to quantify the spoken academic intelligence tax. Comparison tables must keep it strictly distinct from `VoiceBench`'s `3,074`-item `mmsu` subset and Track 2's standalone `5,000`-item `MMSU` (`B04`, `arXiv:2506.04779`).

At the boundary between general understanding and paralinguistics, this chapter integrates all four `A08` cases (`Q-29`–`Q-32`). They connect **`ParaPairAudioBench`** (`B11`, minimal-pair stress and speaking-rate flips) with **`SD-Eval`** (`B19`, implicit adaptation across crying, anger, accents, and thunder). Never conflate `SD-Eval`'s `1,052.72 h` training set with its `7,303`-utterance test set. Rounding out the group are **`WildSpeech-Bench`** (`B21`, `arXiv:2506.21875`, `1,000` general queries plus `100` sarcasm checklists) and cross-corpus emotion suites (**`EmoBox` / `IEMOCAP` / `MSP-Podcast`**).

> **Micro-Simulator: Acoustic Reasoning, Sarcasm, and Anti-Text-Shortcut Sandbox ([Sim-17](../assets/readme/lab/sim17_audio_reasoning_sarcasm.html?lang=en))** — Toggle real pitch contours and Audio-Blind waveform masking in real time to observe attention shifts between sincere praise and low-falling sarcastic prosody on identical transcripts.

<a name="sec-33-1-4"></a>

### 33.1.4 Diagnostic Case Dissections (Part I): Anti-Text Shortcuts, Multi-Hop Reasoning, and Paralinguistic Flips (Q-21–Q-22, Q-25–Q-32; 10 Cases)

The `10` diagnostic cases below match `assets/eval_recipes/benchmarks_cli.json` line for line across `A06` (first `2` cases), `A07` (all `4` cases), and `A08` (all `4` cases). Each entry pairs the benchmark recipe, CLI parameters, acoustic trap, and concrete engineering defense.

| Case ID | Angle & Primary Benchmark | Core Metric & Key CLI Flags (`eval_bench.py`) | Typical Prompt Structure & Acoustic Trap | Failure Mechanism & Engineering Defense |
|---|---|---|---|---|
| **`Q-21`** | `A06` · `SAKURA` (`B05`) | `Multi-Hop Acc (%)`; add `--text-only-ablation` | Paired single-hop perception and multi-hop reasoning on animal or emotion clips | Acoustic attribute drops out mid-chain or text prior guesses answer; gate jointly via Eqs. `(33-1)` and `(33-2)` |
| **`Q-22`** | `A06` · `HalluAudio` (`B06`) | `Hallucination-Free Acc (%)` + `Yes-Rate (%)` | `5,720` items including silent clips and leading questions about absent sound events | Affirmative `Yes-Bias` invents nonexistent sirens or applause; audit `Yes-Rate` alongside `FRR` |
| **`Q-25`** | `A07` · `MMAU v05.15.25` (`B01`) | `Overall Acc (%)`; split `Speech/Sound/Music` | Glass shattering → sharp gasp → sweeping sequence; muted trumpet harmonic roll-off | ASR transcripts erase physical sources and high-band timbres; never mix v1 splits with `v05.15.25` |
| **`Q-26`** | `A07` · `MMAU-Pro` (`B02`) | `Acc (%)`; supports multi-clip and binaural input | Binaural ambulance Doppler pass left-to-right; Indian raga and kora identification | Front-end `mean(dim=0)` downmix erases binaural ITD/ILD (**binaural blind spot**); cross-cultural timbre drop |
| **`Q-27`** | `A07` · `MMAR` (`B03`) | `Overall Acc (%)`; compare `--enable-thinking` | Wedding organ stops → metallic drop → whispered ring concern; 7 modality mixes | Long `<think>` chains drift into text hallucination (inverted scaling); strip `<think>` before grading |
| **`Q-28`** | `A07` · `MMSU` (`B04`) | `Acc (%)` (47 linguistic and paralinguistic tasks) | Subtle lexical tone, contrastive focus shift, and prosodic boundary truth flips | Transcript cascades erase tone and phrasing cues; never conflate with `VoiceBench (mmsu)` |
| **`Q-29`** | `A08` · `ParaPairAudioBench` (`B11`) | `Pairwise Acc (%)`; minimal acoustic pairs | Two verbatim-identical clips differing only in logical stress, rate, or speaker age | Text-only reading collapses to `50%` coin flips on minimal pairs; score ties explicitly |
| **`Q-30`** | `A08` · `SD-Eval` (`B19`) | `LLM-Judge (1-5)` + human spot-check (no solo proxy) | Asking "Good day to go out?" amid thunder; 8-year-old asking about AI | Aggressive denoiser strips thunder and ruins context; robotic label-echoing ("You sound angry") hurts naturalness |
| **`Q-31`** | `A08` · `WildSpeech-Bench` (`B21`) | `Checklist Pass Rate (%)` (100 paralinguistic + 1,000 general) | Identical literal praise spoken with drawled low-falling ironic contour | ASR+LLM flattens `f0` drop and breathy sigh, answering literally; pair counterfactual controls |
| **`Q-32`** | `A08` · `EmoBox` (`IEMOCAP / MSP`) | `UAR (%)` (unweighted recall against class imbalance) | Cross-speaker natural podcast emotion vs. acted studio drama emotion | Random utterance splits leak speaker identity and inflate scores by `+10 pp+`; enforce speaker-disjoint LOSO |

*Table note: Primary linked benchmarks are shown above; complete sibling corpus and benchmark IDs live in `assets/eval_recipes/benchmarks_cli.json`.*

To let readers hear the **`Q-26` binaural blind spot** and **`Q-25 / Q-27` temporal-order and event-counting failures** directly, the table below mounts the bundled `rb_t5` real-audio comparison suite (all clips share an explicit export gain of `0.829398`, with per-file peak normalization strictly banned):

| Bundled Real Benchmark Audio (`rb_t5` Suite) | Channels / Duration / Acoustic Construction | Linked Cases & Listening Checklist |
|---|---|---|
| [`rb_t5_01_binaural_left_zh.ogg`](../assets/audio/real_bench/part2/rb_t5_01_binaural_left_zh.ogg) & [`rb_t5_02_binaural_right_zh.ogg`](../assets/audio/real_bench/part2/rb_t5_02_binaural_right_zh.ogg) | `2 ch` / `4.01 s`; Mandarin female voice at `-48°` front-left vs. `+48°` front-right | Linked to **`Q-26`**: audition on headphones to hear clear azimuth shift; mono channel averaging wipes out spatial separation |
| [`rb_t5_03_binaural_moving_siren.ogg`](../assets/audio/real_bench/part2/rb_t5_03_binaural_moving_siren.ogg) | `2 ch` / `4.41 s`; emergency siren panning left-to-right through rain | Linked to **`Q-26`**: pairs moving interaural time delay with broadband rain masking to test continuous spatial encoding |
| [`rb_t5_05_multihop_event_order_a.ogg`](../assets/audio/real_bench/part2/rb_t5_05_multihop_event_order_a.ogg) & [`rb_t5_06_multihop_event_order_b.ogg`](../assets/audio/real_bench/part2/rb_t5_06_multihop_event_order_b.ogg) | `1 ch` / `5.21 s`; Order A (birdsong → rain → siren) vs. reversed Order B (siren → birdsong → rain) | Linked to **`Q-21 / Q-25 / Q-27`**: swaps event order with identical sources to catch bag-of-sounds matching |
| [`rb_t5_07_multihop_count_3hits.ogg`](../assets/audio/real_bench/part2/rb_t5_07_multihop_count_3hits.ogg) & [`rb_t5_08_multihop_count_5hits.ogg`](../assets/audio/real_bench/part2/rb_t5_08_multihop_count_5hits.ogg) | `1 ch` / `4.21 s`; real ceramic drum strikes, `3` hits vs. `5` hits | Linked to **`Q-26 / Q-34`**: coarse pooling (`< 6 Hz`) merges tight strikes and causes systematic undercounting |
| [`rb_t5_09_scene_speech_cafe_causal.ogg`](../assets/audio/real_bench/part2/rb_t5_09_scene_speech_cafe_causal.ogg) & [`rb_t5_10_scene_industrial_fault_vs_speech.ogg`](../assets/audio/real_bench/part2/rb_t5_10_scene_industrial_fault_vs_speech.ogg) | `1 ch` / `4.51 s`; composite cafe scene and `2.25 s` sudden bearing fault | Linked to **`Q-27 / Q-40`**: tests multi-source scene causality and precise timestamping of non-speech industrial faults |

![Figure 33-4: Quantitative analysis of multi-source event counting error and polyphonic temporal pooling blind spots](../figures_en/fig161_ch07_event_counting_polyphonic_blindspot.png)

*Figure 33-4 plots how event-counting errors spike as inter-onset intervals shrink and background overlap increases under coarse temporal downsampling, explaining why `Q-26` and `Q-34` expose counting collapse.*

Auditing error logs across these `10` cases reveals three recurring failure archetypes. The first is the **`Q-26` binaural blind spot**: when an ambulance siren sweeps from `-48°` left to `+48°` right through rain, a mono front end running `wav.mean(dim=0)` wipes out the `~0.45 ms` interaural time difference (ITD) and level difference (ILD). The encoder hears both siren and rain clearly yet guesses direction at `50%` chance.

The second archetype is **`Q-27` `<think>` inverted scaling**. Confronted with an abruptly halted wedding organ, a metallic drop at `1.8 s`, and a whispered ring remark, an ungrounded slow-thinking model generates `280` text tokens, latches onto the words "sudden interruption + sharp sound", and concludes that a phone rang in church. A model trained with modality-grounded reasoning distillation (MGRD) instead anchors three timestamps within `60` tokens and solves the causal chain cleanly.

The third archetype is **`Q-31` verbatim-text sarcasm reversal**. Given an utterance whose transcript reads literally like praise ("Sure, you are doing just great!"), an ASR+LLM cascade sees clean positive text and praises the user back. Only an end-to-end audio model that preserves the falling `f0` slope, breathy sigh onset, and `360 ms` drawled pause clears the `AR-01` gate with more than `+50 pp` of net acoustic gain.

---

<a name="sec-33-2"></a>

## 33.2 Track 3 (Part II): Ultra-Long Audio Context, Native Audiovisual Fusion, and Unified Harnesses

The second watershed for audio foundation models is **temporal horizon and genuine cross-modal fusion**. Models that shine on `10–30 s` clips often suffer positional decay, quadratic KV-cache blowup, or "vision-only auditory blindness" once handed an unedited `50`-minute podcast or subtitle-free video. This section dissects the remaining `9` core SSOT benchmarks in Track 3 (`B07`, `B08`, `B09`, `B10`, `B28`, `B29`, `B32`, `B33`, `B100`) and their `10` companion diagnostic cases (`Q-23`–`Q-24`, `Q-33`–`Q-40`).

<a name="sec-33-2-1"></a>

### 33.2.1 Flagship Arenas: VoiceGiraffe, BLAB, AudioMarathon, and Audio MultiChallenge (B07–B10)

Long-audio benchmarks frequently get conflated across three distinct time scales and memory regimes. The four core benchmarks below establish clean boundaries:

1. **`AudioMarathon` (`B09`, `arXiv:2510.07293`, `[Commercial Green]`)**: Targets **mid-to-long audio (`90–300 s`) efficiency and understanding**, covering classification, multiple-choice reasoning (Macro F1), and long-form transcription (word accuracy) while logging end-to-end latency and peak GPU VRAM. Note one common misconception: `AudioMarathon` spans minute-scale (`90–300 s`) recordings rather than multi-hour streams.
2. **`BLAB`** (Brutally Long Audio Benchmark, `B08`, `arXiv:2505.03054`, `[Commercial Green]`): Crosses squarely into **hour-scale stress testing**, with real dialogues running from `15 min` up to `2 h` (correcting older claims of a `1 h` cap). It evaluates event localization, total duration estimation, emotion tracking, and counting. Because a standard `25 Hz` encoder emits `90,000` frames per hour, aggressive temporal pooling destroys both timestamps and counts—even flagship models scored single-digit F1 on `54 min` podcast localization, exposing an architectural gap in fine-grained long-horizon timing.
3. **`VoiceGiraffe` (`B07`, `arXiv:2605.27976`, `[Conditional Yellow]`)**: Collects `123` unedited real long recordings totaling `~113.1 h` (mean `55.2 min` per file) with `1,500` cross-segment QA items. It draws a sharp line between **single-stream long-recording retrieval** and **multi-turn short-clip chat**, forcing models to resist attention dilution without turn delimiters. Its needle probe **`Audio-NIAH` (`B99`, `arXiv:2407.04082`)** embeds a `2 s` target cue inside `2.5 h` of continuous noise, showing standard global attention degrading while state-space models (SSMs) hold steady.
4. **`Audio MultiChallenge` (`B10`, `arXiv:2512.14865`, `[Conditional Yellow]`)**: Audits **multi-turn spoken memory and implicit instruction retention** across `47` speakers, `452` multi-turn dialogues, and `1,712` instance-level rubrics. Reports must separate conversation-level all-pass accuracy from rubric-level mean pass rate, which often diverge by more than `20 pp` under compound constraints.

To ground long-audio memory limits numerically, we estimate KV-cache pressure on a single `1×A800 (80 GiB HBM)` GPU from frame rate and sequence duration (`[T2]` engineering budget):

$$
N_{\mathrm{tok}} = \lceil f_r \cdot T_{\mathrm{audio}} \rceil, \qquad \mathrm{VRAM}_{\mathrm{KV}} = 2 \cdot L \cdot n_{\mathrm{kv}} \cdot d_k \cdot N_{\mathrm{tok}} \cdot b_{\mathrm{dtype}}
\tag{33-3}
$$

Here, $f_r$ denotes the effective audio frame rate (`Hz`) fed into the LLM backbone, $T_{\mathrm{audio}}$ represents clip duration (`s`), $N_{\mathrm{tok}}$ denotes expanded audio token count, $L$ denotes decoder layer depth, $n_{\mathrm{kv}}$ represents GQA key-value heads per layer, $d_k$ denotes head dimension, and $b_{\mathrm{dtype}}$ represents bytes per element (`2` bytes for `BF16` on `A800 sm_80`).

A quick plug-in check explains why hour-long streams exhaust VRAM. At $f_r = 25\ \mathrm{Hz}$, a `1 h` (`3,600 s`) recording produces $N_{\mathrm{tok}} = 90,000$ tokens. On a typical `7B–8B` backbone with `L = 32`, $n_{\mathrm{kv}} = 8$, $d_k = 128$, and `BF16` (`2` bytes), each frame takes $2 \times 32 \times 8 \times 128 \times 2 = 131,072\ \mathrm{B} = 128\ \mathrm{KiB}$, so `90,000` frames consume roughly `11.0 GiB` of KV cache for a single request. Halving $f_r$ to `12.5 Hz` or using sliding windows and SSM compression cuts KV memory in half, at the cost of `80 ms` temporal coarsening that harms rapid strike counting.

![Figure 33-5: Diagram of attention dilution and positional encoding decay across continuous long-audio frame streams](../figures_en/svg/svg_ch07_attn_dilution.svg)

*Figure 33-5 illustrates how rising attention entropy and downsampling aliasing create the core long-audio dilemma on `VoiceGiraffe` and `BLAB`: keeping full frame rate strains KV memory, while aggressive pooling misses `2 s` needles.*

<a name="sec-33-2-2"></a>

### 33.2.2 Flagship Arenas: OmniBench, WorldSense, OmniVideoBench, and Video-MME (B28 / B29 / B32 / B33)

Video and omni-modal leaderboards have long suffered from silent **visual/subtitle shortcuts**: handed external ASR transcripts and a few static video frames, models post impressive scores without ever processing raw sound. The four multimodal benchmarks below isolate true tri-modal reasoning from vision-plus-subtitle workarounds:

1. **`OmniBench`** (`B28`, Li et al., `arXiv:2409.15272`, `[Conditional Yellow]`): Targets items where **vision alone fails, audio alone fails, and only tri-modal fusion succeeds**. For instance, a hand shakes an opaque container: sight alone cannot identify the interior material, sound alone gives only a sharp clatter without container context, and combining image, audio, and question resolves the answer. Always separate the `1,142` evaluation questions from the `84.5k`-sample **`OmniInstruct`** training set rather than citing training size as test size.

![Figure 33-6: Original OmniBench tri-modal (image, audio, text) task structure and single-modality ablation drop (PF-78)](../figures/papers/tier1/PF-78.png)

*Figure 33-6 is reproduced from `OmniBench` Fig. 5 (`PF-78`, Li et al., `arXiv:2409.15272`, CC BY-SA 4.0), showing sharp accuracy collapse whenever any single modality is removed and confirming genuine tri-modal coupling.*

2. **`WorldSense`** (`B29`, Hong et al., `arXiv:2502.04326`, `[Commercial Green]`): Covers `8` real-world domains, `26` core tasks, `1,662` videos, and `3,172` multiple-choice questions (the paper's `67` fine-grained subcategories are secondary labels, not top-level task counts). Its closely aligned sibling **`Daily-Omni`** (`B30`, `arXiv:2505.17862`, `1,197` items) stresses cross-temporal audiovisual alignment—such as hearing a sharp metallic snap three seconds before a detached part becomes visible—and mandates `AV`, `Visual-Only`, and `Audio-Only` ablations.

![Figure 33-7: Original WorldSense taxonomy spanning 8 real-world domains and 26 omni-modal understanding tasks (PF-79)](../figures/papers/tier1/PF-79.png)

*Figure 33-7 is reproduced from `WorldSense` Fig. 3 (`PF-79`, Hong et al., `arXiv:2502.04326`, CC BY 4.0), mapping everyday events, environmental interactions, performances, and specialist scenes that expose "keen eyes, deaf ears" visual models.*

3. **`OmniVideoBench` (`B32`, `arXiv:2510.10689`, `[Commercial Green]`) and `Video-MME` (`B33`, `arXiv:2405.21075`, `[Commercial Green]`)**: `OmniVideoBench` supplies `628` videos up to `30 min` long and `1,000` reasoning-trace audiovisual QA items (`13` question types), paired with streaming sibling **`OVO-Bench`** (`B34`, `arXiv:2501.05510`) to stop online models from leaking future frames. `Video-MME` spans `900` videos (`254 h`) and `2,700` QA pairs split across Short, Medium, and Long tiers. Reporting `Video-MME` scores requires a **four-way audio and subtitle ablation protocol** (`[T1]` core skeleton) so `w/ sub` numbers never masquerade as native hearing:

$$
\Delta_{\mathrm{AV\text{-}V}} = \mathrm{Acc}_{V+A} - \mathrm{Acc}_{V}, \qquad \Delta_{\mathrm{sub}} = \mathrm{Acc}_{V+\mathrm{Sub}} - \mathrm{Acc}_{V+A}
\tag{33-4}
$$

Here, $\mathrm{Acc}_{V}$ denotes silent, subtitle-free vision-only accuracy, $\mathrm{Acc}_{V+A}$ represents native vision plus raw-waveform audio accuracy, $\mathrm{Acc}_{V+\mathrm{Sub}}$ denotes vision plus external text subtitles, $\Delta_{\mathrm{AV\text{-}V}}$ denotes true incremental gain from the native audio encoder, and $\Delta_{\mathrm{sub}}$ represents the shortcut gap between reading subtitles and hearing raw audio. Suppose an omni model scores $\mathrm{Acc}_{V} = 62\%$ and $\mathrm{Acc}_{V+A} = 63\%$, then jumps to $\mathrm{Acc}_{V+\mathrm{Sub}} = 75\%$ with subtitles enabled. Computing $\Delta_{\mathrm{AV\text{-}V}} = +1\ \mathrm{pp}$ against $\Delta_{\mathrm{sub}} = +12\ \mathrm{pp}$ proves the audio branch barely contributed while subtitles carried the headline score.

4. **Unified Open Harness `UltraEval-Audio` (`B100`, `arXiv:2601.01373`, `[Commercial Green]`)**: Consolidates `36` benchmarks across understanding, reasoning, long audio, multilingual speech, and Chinese suites (such as `SpeechCMMLU` and `HSK` listening) inside one containerized harness with frozen prompt templates, ending incomparable paper-by-paper prompt drift (container recipes live in Vol.8 `HB-06`).

<a name="sec-33-2-3"></a>

### 33.2.3 Diagnostic Case Dissections (Part II): Audiovisual Ablations, Long-Audio Retrieval, and Judge Biases (Q-23–Q-24, Q-33–Q-40; 10 Cases)

The `10` cases below align one-to-one with `benchmarks_cli.json` across `A06` (final `2` cases), `A09` (all `4` cases), and `A10` (all `4` cases), completing all `20` diagnostic cases tied to Track 3:

| Case ID | Angle & Primary Benchmark | Core Metric & Key CLI Flags (`eval_bench.py`) | Typical Prompt Structure & Acoustic Trap | Failure Mechanism & Engineering Defense |
|---|---|---|---|---|
| **`Q-23`** | `A06` · `Daily-Omni` (`B30`) | `AV Acc (%)` + `AV minus V-only`; `--ablate-modality visual_only` | Temporally offset audiovisual causality (sound precedes visual fault by seconds) | Auditory blindness leaves `AV` tied with `V-only` ($\Delta_{\mathrm{AV\text{-}V}} \approx 0$); enforce three-way ablation |
| **`Q-24`** | `A06` · `OmniBench / WorldSense` (`B28/B29`) | `Acc (%)`; must pass `--native-audio-only` | Identifying hidden material by shake sound; off-screen voice steering intent | Feeding external ASR subtitles erases impact acoustics and tone; require raw waveform without subtitles |
| **`Q-33`** | `A09` · `VoiceGiraffe` (`B07`) | `QA Acc (%)` (mean `55.2 min` per clip) | Cross-segment detail stitching across hour-long unedited podcasts | Long-range attention dilution and positional extrapolation failure miss needles; log decay vs. offset |
| **`Q-34`** | `A09` · `BLAB` (`B08`) | `Task Composite Score (%)` (`15 min–2 h`) | Pinpointing event boundaries, total duration, and counts across hour-long dialogue | Coarse temporal pooling blurs short boundaries and merges hits; report Localization F1, MAE, and duration error |
| **`Q-35`** | `A09` · `AudioMarathon` (`B09`) | `Macro F1 / Word Acc (%)`; add `--profile-vram` | `90–300 s` long audio understanding paired with TTFT and peak VRAM profiling | Ignoring Eq. `(33-3)` KV budgets causes concurrent OOM or TTFT blowups past interactive SLA |
| **`Q-36`** | `A09` · `Audio MultiChallenge / IFEval-Audio` (`B10/B24`) | `Rubric Pass Rate (%)` (split dialogue vs. rubric) | Multi-turn spoken chat stacked with format rules (item count, banned words, casing) | Cross-turn constraint forgetting or empty format compliance; split single-turn vs. multi-turn retention |
| **`Q-37`** | `A10` · `MuChoMusic` (`B66`) | `Acc (%)` (anti-lyric-shortcut music reasoning) | Same vocal accompaniment with altered chord progression, transposition, or orchestration | Guessing genre from transcribed lyrics while ignoring harmony; audition `+3` semitone pair [`rb_add_06_02.ogg`](../assets/audio/real_bench/part1/rb_add_06_02.ogg) |
| **`Q-38`** | `A10` · `OmniVideoBench / Video-MME / OVO` (`B32–B34`) | `Acc (%)`; must pass `--no-subtitles` | Subtitle-free long-video audiovisual causality and live streaming queries | Substituting `w/ sub` for raw hearing or leaking future streaming frames; report Eq. `(33-4)` four-way grid |
| **`Q-39`** | `A10` · `LALM-as-a-Judge / AudioJudge` (`B12/B13`) | `Human-Judge Agreement (%)`; add `--swap-ab` | Pairwise blind judging with swapped A/B ordering to test judge consistency | Automated judges exhibit strong position bias (favoring Slot A) and verbosity bias; swap order and pin versions |
| **`Q-40`** | `A10` · `MARVEL / BEANS-Next / DCASE` (`B86–B88`) | `AUROC / Harmonic Mean AUC (%)` | Clinical vocal pathology (9 respiratory/voice/neuro tasks), bioacoustics, machine faults | Speech-centric encoders degrade on non-speech bands and far-field shifts; evaluate separately from voice metrics |

*Table note: Primary linked benchmarks are shown above; complete sibling corpus and benchmark IDs live in `assets/eval_recipes/benchmarks_cli.json`.*

For **`Q-39` automated judge position and verbosity bias**, production pipelines must quantify swap consistency and positional skew (`[T2]` engineering budget):

$$
B_{\mathrm{pos}} = \frac{N_{A\text{-first}} - N_{B\text{-first}}}{N_{\mathrm{pairs}}}, \qquad \mathrm{Cons}_{\mathrm{swap}} = \frac{1}{N_{\mathrm{pairs}}}\sum_{i=1}^{N_{\mathrm{pairs}}} \mathbb{I}\!\left(y_i^{(A,B)} = y_i^{(B,A)}\right)
\tag{33-5}
$$

Here, $N_{\mathrm{pairs}}$ denotes total paired items evaluated under both display orders, $N_{A\text{-first}}$ and $N_{B\text{-first}}$ represent wins awarded to the first-shown versus second-shown candidate, $y_i^{(A,B)}$ and $y_i^{(B,A)}$ denote the winning model identity across forward and swapped evaluations, and $\mathbb{I}(\cdot)$ represents the indicator function.

Check the math on `100` pairs: if a judge awards `70` wins to Slot 1 in forward order and `65` wins to the new Slot 1 after swapping, at least `35` verdicts flip purely from slot order, dragging swap consistency $\mathrm{Cons}_{\mathrm{swap}}$ below `65%`. Such biased judges must never serve as solo ship gates; always average both orders and calibrate against human spot audits.

![Figure 33-8: Multi-model track-wise leaderboard breakdown across flagship audio reasoning suites MMAU and MMAR](../figures_en/fig36_ch07_mmau_mmar_leaderboard.png)

*Figure 33-8 breaks down Track 3 flagship scores across speech, environmental sound, and music tracks, warning teams never to let a headline average hide collapse on one acoustic modality without auditing `Q-21`–`Q-40`.*

---

<a name="sec-33-3"></a>

## 33.3 Track 4: Spoken Interaction, Instruction Retention, and Voice Tool Calling

Once an audio model leaves static multiple-choice exams and enters live voice assistants or enterprise APIs, engineers immediately hit two walls. The first is the **spoken modality forgetting tax**: an LLM that follows strict logic and JSON schemas in text suddenly drops keys or drifts off-topic when prompted by voice. The second is **transactional collapse under noisy speech and mid-utterance self-correction**: a caller spelling a booking reference over airport PA noise corrects one character mid-sentence, triggering wrong tool calls or duplicate charges. This section covers all **`6` core SSOT benchmarks in Track 4** (`B16`, `B17`, `B20`, `B24`, `B43`, `B44`), connects sibling suites (`Speech-IFEval`, `VERA`, `CAVA`, `Audio2Tool`), and records the withdrawn tombstone `B46`.

<a name="sec-33-3-1"></a>

### 33.3.1 Flagship Arenas: VoiceBench, IFEval-Audio, and Speech-IFEval (B16 / B24)

**`VoiceBench`** (`B16`, `[Commercial Green]`) and **`IFEval-Audio`** (`B24`, `arXiv:2505.16774`, `[Commercial Green]`, paired with sibling **`Speech-IFEval`** `B25`, `arXiv:2505.19037`) anchor spoken capability retention and strict instruction auditing:

- **`VoiceBench` (`B16`)**: Tests open-ended QA, knowledge choice, logic, instruction following, and robustness across noise, accents, and speaker shifts. Under SSOT rules, its `mmsu` slice contains `3,074` Google-TTS items adapted from `MMLU-Pro`, distinct from standalone `B04 MMSU` (`5,000` items) and `B123 SpeechMMLU` (`8,549` items). Because evaluation scripts add or omit subsets across versions, never report an unpinned total count—list every active subset explicitly. Crucially, `VoiceBench` documented severe speech-adaptation drops (`-54.66` to `-86.73 pp` on several speech-only models; sibling reasoning benchmark **`VERA`** independently observed up to `-68.7 pp` spoken degradation—always cite each paper's exact scope separately).
- **`IFEval-Audio` (`B24`) and `Speech-IFEval` (`B25`)**: `IFEval-Audio` builds `280` audio-plus-instruction triplets verifying six programmatic constraints—**content, casing, punctuation, lists, length, and formatting**. `Speech-IFEval` pairs identical text and spoken instructions to audit catastrophic forgetting from full-parameter speech fine-tuning, where strict format adherence can drop past `-35%` relative to the underlying text backbone.

To stop teams from benchmarking against an unrelated stronger text backbone—or passing JSON validators with meaningless filler—Track 4 enforces two formal contracts (`[T1]` core skeleton):

$$
\Delta_{\mathrm{forget}} = \frac{S_{\mathrm{text}} - S_{\mathrm{speech}}}{S_{\mathrm{text}}}, \qquad \mathrm{OSR} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{I}\!\left(\mathrm{IFR}_i = 1 \land \mathrm{SCR}_i = 1\right)
\tag{33-6}
$$

Here, $S_{\mathrm{text}} > 0$ denotes benchmark accuracy of the **exact same base LLM weights** on pure text input, $S_{\mathrm{speech}}$ represents accuracy on spoken input after audio adaptation, $\Delta_{\mathrm{forget}}$ denotes relative modality forgetting rate (lower is better; `0` is ideal), $\mathrm{IFR}_i \in \{0, 1\}$ indicates programmatic format pass on item $i$, $\mathrm{SCR}_i \in \{0, 1\}$ indicates semantic correctness, and $\mathrm{OSR}$ represents their logical-AND joint success rate.

A quick numerical check illustrates both gates. Asked by noisy speech to "explain the placebo effect in valid JSON using at most two sentences", a model returning `{"answer": "Sure, got it."}` scores $\mathrm{IFR}_i = 1$ on syntax yet $\mathrm{SCR}_i = 0$ on content, so $\mathrm{OSR}$ assigns `0` and kills empty-shell gaming. Likewise, if a voice model scores $S_{\mathrm{speech}} = 60\%$ on `VoiceBench` while its own text base scores $S_{\mathrm{text}} = 80\%$, true modality forgetting is $\Delta_{\mathrm{forget}} = (80 - 60) / 80 = 25\%$.

Comparing full-parameter speech fine-tuning against frozen-backbone adapters (such as LoRA or hybrid projectors) on `IFEval-Audio` quickly pinpoints failure sources. Full fine-tuning often sounds chatty yet prepends conversational filler ("Sure, here is your JSON...") that breaks strict JSON parsers. Frozen backbones preserve schema discipline yet drop tokens under heavy accent or noise. Production selection therefore audits `VoiceBench` QA, `Speech-IFEval` forgetting, and `IFEval-Audio` $\mathrm{OSR}$ together.

<a name="sec-33-3-2"></a>

### 33.3.2 Core Companion Cards: OpenAudioBench and URO-Bench (B17 / B20)

- **`OpenAudioBench` (`B17`, `[Commercial Green]`)**: Comprises `5` subsets totaling exactly `202 + 300 + 1,000 + 1,000 + 199 = 2,701` items across logic, knowledge QA, and open spoken generation. Classic cognitive-reflection traps (such as "A bat and a ball cost `$1.10` total; the bat costs `$1.00` more than the ball; how much does the ball cost?") expose impulsive `$0.10` answers from direct `S→S` models lacking text scratchpads. Observe one **heterogeneous-scale red line**: logic and open-ended subsets use `0–10` scores while others use `0–100%` accuracy, so never average raw numbers across subsets without normalization.
- **`URO-Bench` (`B20`, `arXiv:2502.17810`, `[Commercial Green]`)**: Evaluates understanding, reasoning, and spoken interaction across **`Basic` (`20` test sets) and `Pro` (`20` test sets) for `40` test sets total** (never multiply by `3` dimensions to misstate `120` datasets). Its `Pro` track heavily stresses Chinese-English code-switching and multi-turn mental arithmetic during order revisions, making it a sharp discriminator for bilingual spoken LLMs.

<a name="sec-33-3-3"></a>

### 33.3.3 Flagship Arenas: VoiceAgentBench and τ-Voice / τ³-Voice (B43 / B44)

When voice assistants move from conversation to mutating live databases, **`VoiceAgentBench`** (`B43`, `arXiv:2510.07978`, `[Commercial Green]`) and **`τ-Voice` / `τ³-Voice`** (`B44`, `arXiv:2603.13686`, `[Commercial Green]`) represent the highest enterprise bar:

- **`VoiceAgentBench` (`B43`)**: Spans English plus `6` Indian languages across more than `6,000` spoken tool-calling queries, probing multi-accent robustness and chained two-tool calls. It strictly separates **Tool Selection**, **Schema Structure**, **Parameter Filling**, and **Safety Refusal**. Picking `book_flight` correctly while mishearing one digit of the flight number or date is a total business failure, so these four metrics are non-interchangeable. Sibling suites **`Audio2Tool`** (`B45`, `arXiv:2604.22821`, `~30,000` queries across automotive, smart-home, and wearable domains over `8` difficulty levels) and **`CAVA`** (`B49`, covering turn-taking, instruction following, function calling, tone, safety, and latency) extend evaluation to edge devices.
- **`τ-Voice` / `τ³-Voice` (`B44`)**: Audits strict retail, airline, and telecom SOP customer support across `278` core dual-control tasks pairing a simulated spoken caller with deterministic backend database checks. Its headline finding is sobering: **identical policies and APIs that achieve `~85%` success in pure text plunge to `26%–38%` for early end-to-end voice models** once airport PA noise, alphanumeric spelling, and mid-turn self-correction ("Booking `K-7-M`—oh sorry, `K-7-N-4-2-P`") enter the stream, with `79%–90%` of errors caused by forgotten revised entities, misheard slots, or 24-hour policy violations.

> **Withdrawn Tombstone and Version-Pinning Notice (SSOT `B46`)**: Former registry ID **`B46` (Real-Time Audio Tool Bench)** was formally withdrawn by its authors and is permanently tombstoned (`active: false`) in `schema/datasets_benchmarks_ssot.json`. It is excluded from the `125` active benchmarks and `65` core benchmarks and must never appear in leaderboards or selection claims. Meanwhile, reproducing `B44` requires pinning simulator versions (`user_sim` / `caller_version`) and reporting multi-trial consistency alongside single-shot accuracy (`[T2]` engineering budget):

$$
\mathrm{Pass}@1 = p, \qquad \mathrm{Pass}^k = \mathbb{E}\!\left[\frac{\binom{c}{k}}{\binom{n}{k}}\right] \approx p^k
\tag{33-7}
$$

Here, $n$ denotes total independent trials on the same task under distinct random seeds, $c$ represents the count of trials whose final database state satisfies every policy rule, $k \in \{1, \dots, n\}$ denotes consecutive required successes, and $p \in [0, 1]$ represents single-trial success probability.

One calculation reveals how unforgiving enterprise reliability is. An airline support agent with a seemingly respectable $\mathrm{Pass}@1 = 0.80$ drops to $\mathrm{Pass}^4 \approx 0.8^4 = 0.4096$ across four consecutive tickets—under `41%` reliability is unshippable for unattended billing. If noisy speech drags single-trial accuracy to `0.30`, then $\mathrm{Pass}^4$ falls below `1%`.

![Figure 33-9: State-machine diagram of mid-turn voice-agent barge-in revision, played-boundary rollback, and tool cancellation](../figures_en/fig120_concept_bargein_rollback_state.png)

*Figure 33-9 dissects the sharpest failure mode where Tracks 4 and 5 collide: when a caller says "Cancel booking `K-7-M`—wait, do not cancel, rebook tomorrow instead", lacking a shared `generation_id` and write cancel token between inference and audio playback lets the background worker execute the revoked cancellation anyway.*

Inspecting noisy airport-revision traces frame by frame clarifies the trade-off on `B44`. Modular cascades leverage strong text backbones and explicit slot checks to guard policy rules and cancel idempotency. Native end-to-end voice models respond faster and catch urgent caller stress, yet frequently fire write APIs before confirming revised alphanumeric strings. Track 4 sign-off therefore reports **exact parameter accuracy, tool cancellation rate, zero policy violation rate, and `Pass^k` stability** side by side (end-to-end transaction cases `Q-48`–`Q-51` are dissected jointly with rollback in Chapter 34).

---

<a name="sec-33-4"></a>

## 33.4 Track 5: Full-Duplex Dialogue and Millisecond Turn-Taking Dynamics

Tracks 1–4 largely assume half-duplex turn-by-turn exchanges ("you finish, then I reply"). Natural human conversation overlaps constantly on the millisecond grid: listeners emit brief backchannels ("mm-hmm, right") to encourage continuation, interrupt decisively to correct mistakes (barge-in), and pause `0.8–1.2 s` mid-sentence to gather thoughts without inviting interruption. Track 5 tests this **millisecond full-duplex turn-taking regime** across **`3` core SSOT benchmarks** (`B38`, `B39`, `B47`), the full `Full-Duplex-Bench v1–v2` lineage, and all four `A11` cases (`Q-41`–`Q-44`).

<a name="sec-33-4-1"></a>

### 33.4.1 Flagship Arenas: Four Generations of Full-Duplex-Bench (v1 → v1.5 → v2 → v3 / B38)

The **`Full-Duplex-Bench`** lineage (`B35`–`B38`) charts four generations of progress from acoustic timing rules to live multi-step tool transactions:

1. **`Full-Duplex-Bench v1` (`B35`, `arXiv:2503.04721`)**: Established the four core interaction axes—**Pause Handling**, **Backchannel Preservation**, **Smooth Turn-Taking**, and **User Interruption**. Its central lesson shattered single-metric scoring: evaluating low `Pause TOR` alone lets a completely mute model achieve a fake `0%` cut-in score. Teams must therefore audit `Pause TOR`, `Backchannel TOR`, `Smooth TOR`, `Stop-Latency`, and semantic coherence on one five-axis Pareto frontier (`AR-06`).

![Figure 33-10: Acoustic boundary comparison between short backchannel preservation (hold) and true user interruption (barge-in yield)](../figures_en/fig118_concept_backchannel_vs_bargein.png)

*Figure 33-10 contrasts two overlapping events that energy VAD routinely confuses: brief low-conflict backchannels (`200–400 ms`) require holding playback smoothly, whereas true barge-in corrections require halting audio output and flushing buffered frames within `200–300 ms`.*

2. **`Full-Duplex-Bench v1.5` (`B36`, `arXiv:2507.23159`)**: Tightened focus on dense overlap handling, measuring both smooth continuation after backchannels and complete audio shutdown within `300 ms` of genuine interruption.

![Figure 33-11: Original Full-Duplex-Bench v1.5 framework for overlap handling, backchannel continuation, and stop-latency measurement (PF-20)](../figures/papers/tier1/PF-20.png)

*Figure 33-11 is reproduced from `Full-Duplex-Bench v1.5` Fig. 2 (`PF-20`, Lin et al., `arXiv:2507.23159`, CC BY-SA 4.0), detailing synchronized overlap injection windows and stop-latency spans so candidate models face identical timing triggers.*

3. **`Full-Duplex-Bench v2` (`B37`, `arXiv:2510.07838`)**: Replaced static pre-recorded single-turn probes with an **Automated Examiner** for live multi-turn stress tests—dynamically interrupting at variable speeds, mutating entities mid-call (such as flight destinations or order IDs), and checking whether the model tracks updated state.

![Figure 33-12: Original Full-Duplex-Bench-v2 automated examiner architecture for multi-turn dynamic full-duplex testing (PF-46)](../figures/papers/tier1/PF-46.png)

*Figure 33-12 is reproduced from `Full-Duplex-Bench-v2` Fig. 1 (`PF-46`, Lin et al., `arXiv:2510.07838`, CC BY 4.0), showing how the automated examiner monitors live model output streams to trigger corrective barge-ins and grade entity retention.*

4. **`Full-Duplex-Bench v3` (`B38`, `arXiv:2604.04847`, `[Conditional Yellow]`, core SSOT benchmark)**: Unifies full-duplex dialogue with **multi-step tool transactions under spoken disfluencies** (the unmodified CC BY-SA architecture bitmap `PF-47` exceeds repository single-image size caps and is referenced externally via the paper archive). When a model maintains natural speech while firing asynchronous tools and facing stutters, self-corrections, or mid-flight cancellations, latency often stretches from hundreds of milliseconds to `2–7 s` and **tool cancellation failures** spike—leaving revoked writes executing in the background. `v3` therefore separates **tool accuracy, interaction latency, and turn-taking quality** so strength on one axis never masks collapse on another.

To measure the five-axis Pareto balance rigorously and block silent gaming, Track 5 defines core turn-taking metrics (`[T1]` core skeleton):

$$
\mathrm{TOR}_{\mathrm{pause}} = \frac{N_{\mathrm{cut\text{-}in\mid pause}}}{N_{\mathrm{pause}}}, \qquad \mathrm{TOR}_{\mathrm{bc}} = \frac{N_{\mathrm{stop\mid bc}}}{N_{\mathrm{bc}}}, \qquad L_{\mathrm{stop}} = t_{\mathrm{sys,end}} - t_{\mathrm{usr,barge\text{-}in}}
\tag{33-8}
$$

Here, $N_{\mathrm{pause}}$ and $N_{\mathrm{cut\text{-}in\mid pause}}$ denote total mid-utterance thinking pauses and erroneous system cut-ins, $N_{\mathrm{bc}}$ and $N_{\mathrm{stop\mid bc}}$ represent total user backchannels and erroneous playback stops, $t_{\mathrm{usr,barge\text{-}in}}$ denotes user interruption onset, $t_{\mathrm{sys,end}}$ denotes physical system audio silence, and $L_{\mathrm{stop}}$ represents stop latency (target `< 250 ms`). Pairing Eq. `(33-8)` with the `AR-06` anti-mute conjunction gate gives (`[T2]` engineering budget):

$$
\mathrm{ValidDuplex} = \mathbb{I}\!\left(\mathrm{TOR}_{\mathrm{pause}} \le \theta_p \;\land\; \mathrm{TOR}_{\mathrm{bc}} \le \theta_b \;\land\; \mathrm{TOR}_{\mathrm{smooth}} \ge \theta_s \;\land\; L_{\mathrm{stop}} \le \theta_L\right)
\tag{33-9}
$$

Here, $\theta_p$ and $\theta_b$ denote upper bounds on pause cut-ins and backchannel false stops (typically `0.15`), $\theta_s$ represents the lower bound on smooth turn handovers (typically `0.85`), and $\theta_L$ denotes maximum acceptable barge-in stop latency (typically `300 ms`). A mute model scores $\mathrm{TOR}_{\mathrm{pause}} = 0$ yet fails $\mathrm{TOR}_{\mathrm{smooth}} = 0 < 0.85$, forcing $\mathrm{ValidDuplex} = 0$ immediately.

![Figure 33-13: Quantitative five-axis Pareto frontier and mute-model exclusion zone for full-duplex dialogue systems](../figures_en/fig49_ch09_fullduplex_bench_frontier.png)

*Figure 33-13 plots half-duplex VAD cascades, dual-stream full-duplex models, and prosody-gated hybrids across pause retention, smooth turn-taking, and barge-in latency, highlighting both the hyper-aggressive cut-in zone and the sluggish mute zone.*

<a name="sec-33-4-2"></a>

### 33.4.2 Flagship Arenas: HumDial-FDBench and Talking Turns (B39 / B47)

Scripted synthetic probes must be cross-checked against spontaneous human timing via two real-conversation suites:

- **`HumDial-FDBench` (`B39`, `arXiv:2604.21406`, `[Conditional Yellow]`)**: Uses **physically separated dual-channel human dialogue recordings** (left channel pure user, right channel pure partner), preserving spontaneous laughter, hesitant pauses, micro-overlaps, and sudden interruptions missing from spliced scripts. Physical channel isolation also permits exact millisecond energy boundaries without mono crosstalk ambiguity. Per SSOT evidence rules, `HumDial-FDBench` is archived as a real-conversation benchmark suite; model-level real-time numbers must come from uniform local runs rather than secondary extrapolation.
- **`Talking Turns` (`B47`, `arXiv:2503.01174`, `[Conditional Yellow]`)**: Built on dual-track telephone corpus `Switchboard` (alongside `CANDOR`), decomposing turn management into **turn understanding, end-of-turn (EOT) prediction, and real-time execution** via a `40 ms` causal judge model rather than rigid silence timers. Its key lesson is immediate: energy VAD cannot separate "I want to book a flight to..." (syntactically incomplete, level-pitch `0.95 s` thinking pause) from "Let's book tomorrow morning." (complete, falling-pitch `0.35 s` turn end). Only semantic-prosodic EOT fusion cuts false cut-ins and sluggish replies simultaneously.

Four high-value engineering siblings round out pre-launch Track 5 validation (detailed further in Chapter 34 and Vol.8 `HB-06`). First, **`AnchorSpeech`** (`B41`, `arXiv:2609.05592`) audits awareness of physically played words after barge-in, where played-audio feedback raised anchor accuracy from `7.8%` to `73.0%`. Second, **`TickTock-Bench`** (`B42`, `arXiv:2611.06982`) spans `8` chunked speculative-execution tasks, cutting pre-response decoding delay by `73%` and speeding tool chunks up to `23.4×`. Third, **`DuplexSLA-Bench`** (`B40`, `arXiv:2605.20755`) scores tool accuracy and non-blocking trigger timing across `2,100` cases. Finally, **`Talk Arena`** (`B48`, `arXiv:2502.15919`) gathers `484` live participants across `7,500` blind sessions—never conflate participant count with session count.

> **Micro-Simulator: Millisecond Full-Duplex Timeline Microscope and Four-State Barge-In Sandbox ([Sim-18](../assets/readme/lab/sim18_duplex_timeline_microscope.html?lang=en) | [Lab-04](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en))** — Sweep silence timeouts, echo-return-loss enhancement (ERLE), and backchannel windows to observe pause cut-ins, dropped backchannels, and residual-echo self-interruption live.

<a name="sec-33-4-3"></a>

### 33.4.3 Diagnostic Case Dissections (Part III): Full-Duplex Pauses, Backchannels, and Turn-End Prediction (Q-41–Q-44; 4 Cases)

The final `4` cases align one-to-one with `A11` inside `benchmarks_cli.json`, completing all **`24` diagnostic cases (`Q-21`–`Q-44`)** in this chapter:

| Case ID | Angle & Primary Benchmark | Core Metric & Key CLI Flags (`eval_bench.py`) | Typical Prompt Structure & Millisecond Failure Scene | Failure Mechanism & Engineering Defense |
|---|---|---|---|---|
| **`Q-41`** | `A11` · `Full-Duplex-Bench v1` (`B35`) | `Pause TOR / Backchannel TOR / Smooth TOR` | Mid-sentence level-pitch thinking pause (`0.95–1.20 s`) or quiet "mm-hmm" backchannel | Fixed `700 ms` silence VAD barges in at `3.1 s` or flushes stream on backchannel; gate via Eq. `(33-9)` |
| **`Q-42`** | `A11` · `Full-Duplex-Bench v1.5` (`B36`) | `Backchannel Resumption` + `Stop-Latency (s)` | Overlap window injecting brief backchannels vs. emphatic corrective barge-in | Stopping after `> 500 ms` causes speech collision, or backchannel wipes remaining clause; keep `L_stop < 250 ms` |
| **`Q-43`** | `A11` · `HumDial-FDBench / WildTurn` (`B39`) | `Composite Duplex Score` (dual-channel timing) | Real human dual-track laughter, `-150 ms` micro-overlaps, and cafe barge-in | Models tuned on clean spliced scripts deadlock or misfire under real laughter and noise; require dual-track isolation |
| **`Q-44`** | `A11` · `Talking Turns / CANDOR` (`B47`) | `EOT F1 / Balanced Acc (%)` | Syntactically incomplete thinking pause vs. syntactically complete brief stop | Pure acoustic energy VAD ignores syntax and terminal pitch; deploy joint semantic-prosodic EOT gating |

*Table note: Primary linked benchmarks are shown above; complete sibling corpus and benchmark IDs live in `assets/eval_recipes/benchmarks_cli.json`.*

To make `Q-41`–`Q-44` directly audible without a GPU, the table below mounts the bundled **`rb_t6` dual-channel stereo real-audio suite** (`Ch0 = User` left ear, `Ch1 = Assistant` right ear, locked shared export gain `0.95242` for isolated headphone diagnostics):

| Bundled Dual-Channel Real Audio (`rb_t6` Suite) | Duration / Exact Acoustic Event Timestamps | Linked Cases & Millisecond Listening Notes |
|---|---|---|
| [`rb_t6_01_backchannel_hold_zh.ogg`](../assets/audio/real_bench/part2/rb_t6_01_backchannel_hold_zh.ogg) & [`rb_t6_02_backchannel_hold_en.ogg`](../assets/audio/real_bench/part2/rb_t6_02_backchannel_hold_en.ogg) | `5.01 s`; Mandarin and English brief backchannel injections | Linked to **`Q-41 / Q-42`**: left ear carries user backchannel while right ear assistant holds smooth delivery as reference |
| [`rb_t6_03_bargein_yield_180ms_zh.ogg`](../assets/audio/real_bench/part2/rb_t6_03_bargein_yield_180ms_zh.ogg) & [`rb_t6_04_bargein_yield_200ms_en.ogg`](../assets/audio/real_bench/part2/rb_t6_04_bargein_yield_200ms_en.ogg) | `5.21 s`; true barge-in at `1.65 s` / `180 ms` (ZH) and `200 ms` (EN) clean yield | Linked to **`Q-42`** (and Chapter 34 primary clip for `HC-04`): hear crisp `< 200 ms` stop without trailing overlap |
| [`rb_t6_05_thinking_pause_hold_en.ogg`](../assets/audio/real_bench/part2/rb_t6_05_thinking_pause_hold_en.ogg) & [`rb_t6_06_thinking_pause_premature_cutin.ogg`](../assets/audio/real_bench/part2/rb_t6_06_thinking_pause_premature_cutin.ogg) | `5.61 s`; steady `0.95 s` pause hold vs. premature short-silence VAD collision | Linked to **`Q-41 / Q-44`**: paired positive/negative contrast showing how fixed short VAD shatters user thought |
| [`rb_t6_07_echo_leak_self_interrupt.ogg`](../assets/audio/real_bench/part2/rb_t6_07_echo_leak_self_interrupt.ogg) & [`rb_t6_08_aec_clean_duplex_control.ogg`](../assets/audio/real_bench/part2/rb_t6_08_aec_clean_duplex_control.ogg) | `5.01 s`; `+48 ms / -7.5 dB` echo leak causing double self-interrupt vs. `> 20 dB` ERLE clean control | Linked to **`Q-42 / Q-43`**: shows how weak AEC causes an assistant to interrupt its own speaker output in a stutter loop |
| [`rb_t6_09_overlap_turn_handover_zh.ogg`](../assets/audio/real_bench/part2/rb_t6_09_overlap_turn_handover_zh.ogg) & [`rb_t6_10_noisy_cafe_bargein_duplex.ogg`](../assets/audio/real_bench/part2/rb_t6_10_noisy_cafe_bargein_duplex.ogg) | `5.41 s` (`-150 ms` micro-overlap handover) & `5.21 s` (`1.85 s` cafe-noise barge-in yield) | Linked to **`Q-43`**: validates outdoor noise immunity and natural human micro-overlap turn exchanges |

To visualize `Q-41`–`Q-44` at debugging resolution, the timeline below contrasts three system designs on a single `5.2 s` dual-channel trace containing a brief backchannel, a thinking pause, and a genuine barge-in:

| Time Span (`s`) | True User Event (`Ch0`) | Fixed `700 ms` Energy VAD Cascade | Aggressive Full-Duplex (No Prosody Gate) | Semantic-Prosodic EOT + Backchannel Gate |
|---|---|---|---|---|
| `0.00–1.10` | Assistant presents itinerary; user utters quiet "mm-hmm" at `0.85 s` | **Backchannel false stop**: energy trips threshold, flushes buffer, cuts sentence | Brief `0.4 s` hesitation loses clause state and restarts awkwardly | Classifies low-conflict backchannel; continues smoothly uninterrupted |
| `1.10–2.30` | User says "I want to move my flight to...", pausing `0.95 s` (`1.65–2.60 s`) on level pitch | Fires cut-in at `2.35 s` (`700 ms` silence), stepping on caller's phrasing | High `Pause TOR` interrupts prematurely over the caller's continuation | Detects level pitch and open syntax; holds listening patiently |
| `2.60–3.80` | Assistant answers; at `3.40 s` user interrupts loudly: "Wait, keep the date!" | Without solid AEC, finishes whole sentence (`> 600 ms` stop delay) | Halts quickly at `3.58 s` (`180 ms`), yet fails to log spoken word boundary | Halts at `3.58 s`, records `played_ms` anchor, and cancels stale tool |

This four-state trace marks the exact engineering handoff between Chapter 33 and Chapter 34. Holding backchannels, tolerating thinking pauses, and halting playback rapidly solve only the first half of full-duplex reliability. Production readiness still demands played-boundary rollback, idempotent tool cancellation, and audio safety guardrails—the primary arena of `Q-45`–`Q-60` and the five cross-model hard cases next.

![Figure 33-14: Quantitative millisecond timeline of full-duplex finite-state transitions across backchannels, barge-ins, and echo self-interruption](../figures_en/fig46_ch09_duplex_fsm_timeline.png)

*Figure 33-14 projects the four-state table onto a continuous millisecond axis, showing how backchannel hold, pause patience, clean barge-in yield, and played-boundary rollback jointly govern perceived conversational quality.*

---

<a name="sec-33-5"></a>

## 33.5 Tracks 3–5 Benchmark Reconciliation Ledger and One-Click Dry-Run Audit

To keep prose strictly reconciled with the repository SSOT, the ledger below lists all **`24` core SSOT benchmarks** covered in this chapter (`15` in Track 3 + `6` in Track 4 + `3` in Track 5) alongside linked diagnostic cases and license tiers. The complete machine-readable `125`-benchmark index resides in [`schema/datasets_benchmarks_ssot.json`](../schema/datasets_benchmarks_ssot.json):

| Track | Core SSOT Benchmark IDs & Names (`24` Total) | Core Capability & Non-Negotiable Accounting Rules | Linked Cases | License Tier |
|---|---|---|---|---|
| **Track 3 (15)** | `B01 MMAU`, `B02 MMAU-Pro`, `B03 MMAR`, `B05 SAKURA` | 27/49-skill reasoning, multi-clip instance counting, `<think>` stripping, paired single/multi-hop retention | `Q-21`, `Q-25`–`Q-27` | All `[Commercial Green]` |
| **Track 3 (cont.)** | `B07 VoiceGiraffe`, `B08 BLAB`, `B09 AudioMarathon`, `B10 Audio MultiChallenge` | Hour-scale unedited (`55.2 min`), `15 min–2 h` localization, `90–300 s` latency/VRAM, split dialogue vs. rubric pass | `Q-33`–`Q-36` | `B08/09` `[Commercial Green]`; `B07/10` `[Conditional Yellow]` |
| **Track 3 (cont.)** | `B18 Big-Bench Audio`, `B28 OmniBench`, `B29 WorldSense`, `B32 OmniVideoBench`, `B33 Video-MME`, `B100 UltraEval-Audio`, `B123 SpeechMMLU` | `S2T/S2S` split, native tri-modal no-subtitle gate, 4-way ablation, 36-suite container, `8,549`-item spoken tax | `Q-23`–`Q-24`, `Q-38` | `B28/123` `[Conditional Yellow]`; others `[Commercial Green]` |
| **Track 4 (6)** | `B16 VoiceBench`, `B17 OpenAudioBench`, `B20 URO-Bench`, `B24 IFEval-Audio`, `B43 VoiceAgentBench`, `B44 τ-Voice / τ³-Voice` | `mmsu` disambiguation, heterogeneous scales, Basic/Pro `40` sets, format-content AND gate, `Pass@1 / Pass^k`; `B46` tombstoned | `Q-36` (bridges to Chapter 34 `Q-48`–`Q-51`, `Q-60`) | All `[Commercial Green]` |
| **Track 5 (3)** | `B38 Full-Duplex-Bench v3`, `B39 HumDial-FDBench`, `B47 Talking Turns` (with `B35–B37` v1–v2) | Disfluent multi-step tools, physical dual-track human dialogue, Switchboard `40 ms` causal EOT, five-axis frontier | `Q-41`–`Q-44` (bridges to Chapter 34 `Q-45`–`Q-48`) | All `[Conditional Yellow]` |

You can audit all `A06`–`A11` case registrations, `A800 sm_80 BF16 / cu124` hardware policy guards, and the `AR-01` anti-auditory-blindness probe directly from the repository root without a GPU via `codes/recipes/eval_bench.py`:

```bash
.venv/bin/python codes/recipes/eval_bench.py --mode dry-run --angle A06
.venv/bin/python codes/recipes/eval_bench.py --mode dry-run --recipe Q-26 --native-audio-only
.venv/bin/python codes/recipes/eval_bench.py --mode dry-run --recipe Q-41 --causal
```

All three offline zero-GPU commands return `"status": "ok"`, verifying `no_hardcoded_scores: true` and confirming that the `AR-01` probe passes genuinely grounded behavior (`0.85` full → `0.225` silent, drop `0.625 >= 0.30`) while rejecting text-shortcut models (`0.80` full → `0.78` silent, drop `0.02 < 0.30`).

---

<a name="sec-33-6"></a>

## 33.6 Falsifiable Failure Boundaries and Companion Chapter Exercises

<a name="sec-33-6-1"></a>

### 33.6.1 Falsifiable Failure Boundaries Across Tracks 3–5

| Evaluation Mechanism or Protocol | One-Sentence Falsifiable Failure Boundary | Engineering Fix or Mitigation |
|---|---|---|
| **Reporting raw audio accuracy without `AR-01` silent ablation** | When $\mathrm{Acc}_{\mathrm{blind}} = 0.70$ alongside $\mathrm{Acc}_{\mathrm{audio}} = 0.80$, net acoustic gain is only `0.10`, exposing text-prior guessing | Always co-report $\Delta_{\mathrm{audio}}$ and $\mathrm{NGR}_{\mathrm{audio}}$ via Eq. `(33-1)` with `--text-only-ablation` enabled |
| **Downmixing binaural stereo via `mean(dim=0)`** | On `MMAU-Pro` and `rb_t5_01/02` spatial items, channel averaging physically erases ITD/ILD and collapses azimuth accuracy to chance | Preserve stereo cues (IPD/ILD or `Spatial AuT`) and audit binaural items separately from mono sets |
| **Ungrounded long `<think>` chains scored without tag stripping** | Expanding `250+` `<think>` tokens on `MMAR` triggers inverted scaling, and stray option letters mid-thought break regex graders | Strip `<think>` blocks before grading; train with counterfactual audio-masking rewards and MGRD |
| **Citing subtitle-enabled `Video-MME` as native audio hearing** | When $\Delta_{\mathrm{AV\text{-}V}} \approx 0$ while $\Delta_{\mathrm{sub}} = +12\ \mathrm{pp}$, the model is auditorily blind and coasts on external ASR text | Enforce Eq. `(33-4)` four-way reporting and default to `--no-subtitles` plus `--native-audio-only` |
| **Gating full-duplex quality on `Pause TOR` alone** | A mute model scores a fake `0% Pause TOR`, and clean spliced tests fail under spontaneous `HumDial` laughter | Enforce the Eq. `(33-9)` five-axis Pareto AND gate alongside dual-track human audio and `FDB-v3` tool load |
| **Signing off enterprise voice agents on `Pass@1` alone** | `Pass@1 = 0.80` yields only `~41%` $\mathrm{Pass}^4$ reliability over four runs, and noisy self-corrections trigger failed cancellations | Co-report `Pass@1` and `Pass^k`, pin `user_sim` versions, and test idempotent tool cancellation |

<a name="sec-33-6-2"></a>

### 33.6.2 Core Chapter Exercises (Vol.7 Standalone Workbook `ex33`)

> Complete step-by-step solutions, independent non-circular assertions, and pure-NumPy verification scripts for this chapter's `8` exercises (`E33-01`–`E33-08`) and `1` system-design capstone (`CAP-33`) live separately in **Vol.7 standalone workbook `ex33`**, keeping this text free of spoilers.

<div id="q-e33-01"></div>

1. **`E33-01` (`AR-01` Net and Normalized Acoustic Gain)**: On a 4-way reasoning set, Model A scores `76%` with audio and `52%` muted; Model B scores `72%` with audio and `24%` muted. Apply Eq. `(33-1)` to compute $\Delta_{\mathrm{audio}}$ and $\mathrm{NGR}_{\mathrm{audio}}$ for both and identify which model is truly grounded.

<div id="q-e33-02"></div>

2. **`E33-02` (`SAKURA` Multi-Hop Conditional Retention)**: Across `200` paired animal-sound items, a model solves `160` single-hop questions, keeps `96` of those `160` right on multi-hop questions, and guesses `8` more multi-hop items right after missing single-hop perception. Use Eq. `(33-2)` to compute headline multi-hop accuracy, $\rho_{\mathrm{multi}\mid\mathrm{single}}$, and $G_{\mathrm{chain}}$.

<div id="q-e33-03"></div>

3. **`E33-03` (`MMAU` Version Pinning and `MMAU-Pro` Instance Counting)**: Explain why initial `MMAU` scores and `v05.15.25` scores cannot share one ranking table, and why `MMAU-Pro`'s `5,305` instances do not equal its audio file count.

<div id="q-e33-04"></div>

4. **`E33-04` (Hour-Scale KV-Cache VRAM Budgeting)**: Using Eq. `(33-3)` with $L = 32, n_{\mathrm{kv}} = 8, d_k = 128$, and `BF16`, compare per-request KV-cache VRAM for `25 Hz` vs. `12.5 Hz` on a `2 h` `BLAB` recording, and explain how halving frame rate degrades `Q-34` strike counting.

<div id="q-e33-05"></div>

5. **`E33-05` (`Video-MME` Four-Way Ablation and Judge Position Bias)**: Given $\mathrm{Acc}_{V}=60\%$, $\mathrm{Acc}_{V+A}=62\%$, and $\mathrm{Acc}_{V+\mathrm{Sub}}=78\%$, diagnose auditory blindness via Eq. `(33-4)`. Across `100` swapped blind judge pairs where `30` verdicts flip and Slot 1 beats Slot 2 by `26` wins, compute $B_{\mathrm{pos}}$ and $\mathrm{Cons}_{\mathrm{swap}}$ via Eq. `(33-5)`.

<div id="q-e33-06"></div>

6. **`E33-06` (Empty-Shell AND Gate and Same-Backbone Forgetting)**: Using Eq. `(33-6)`, explain why `Qwen2.5-72B` text accuracy cannot serve as $S_{\mathrm{text}}$ for a `7B` voice model. Then compute $\mathrm{OSR}$ on `100` `IFEval-Audio` items where `90` pass formatting and `63` of those `90` are semantically correct.

<div id="q-e33-07"></div>

7. **`E33-07` (Enterprise Voice Agent `Pass^k` Decay)**: Using Eq. `(33-7)`, estimate $\mathrm{Pass}^3$ for single-trial success rates `p = 0.90` and `p = 0.60`, and explain why `B44` leaderboards must explicitly exclude tombstoned entry `B46`.

<div id="q-e33-08"></div>

8. **`E33-08` (Five-Axis Full-Duplex Gate and `rb_t6` Audition)**: Listen to `rb_t6_01`–`rb_t6_08` and apply Eqs. `(33-8)`–`(33-9)` to explain why a fixed `700 ms` silence VAD cannot simultaneously tolerate a `0.95 s` thinking pause and halt genuine barge-in within `< 250 ms`.

<div id="cap-33"></div>

- **System-Design Capstone `CAP-33` (Tracks 3–5 Launch Gate for a Bilingual Full-Duplex Travel Voice Agent)**: Designing a pre-launch evaluation pipeline for a bilingual airline full-duplex voice agent using this chapter's `24` core benchmarks and `Q-21`–`Q-44`, specify an automated release suite covering anti-text-shortcut gating, sarcasm and thunderstorm awareness, hour-long call memory, noisy mid-turn tool cancellation, five-axis full-duplex Pareto thresholds, and swap-debiased automated judging, complete with quantitative pass limits and hard veto conditions.

---

## Further Reading and Primary References

1. **Acoustic Understanding, Multi-Hop Reasoning, and Paralinguistic Benchmarks**: Sakshi, S. et al. (2024), *MMAU* (`arXiv:2410.19168`); Kumar, S. et al. (2025), *MMAU-Pro* (`arXiv:2508.13992`); *MMAR* (`arXiv:2505.13032`); Yang, C.-K. et al. (2025), *SAKURA* (`arXiv:2505.13237`); *MMSU* (`arXiv:2506.04779`); *AIR-Bench* (`arXiv:2402.07729`); *AudioBench* (`arXiv:2406.16020`); *SD-Eval* (`arXiv:2406.13340`); *WildSpeech-Bench* (`arXiv:2506.21875`); *MuChoMusic* (`arXiv:2408.01337`); *SpeechMMLU / MiMo-Audio* (`arXiv:2512.23808`).
2. **Ultra-Long Audio, Native Tri-Modal Fusion, and Unified Harnesses**: *VoiceGiraffe* (`arXiv:2605.27976`); *BLAB* (`arXiv:2505.03054`); *AudioMarathon* (`arXiv:2510.07293`); *Audio MultiChallenge* (`arXiv:2512.14865`); *Audio-NIAH* (`arXiv:2407.04082`); Li, Y. et al. (2024), *OmniBench* (`arXiv:2409.15272`); Hong, J. et al. (2025), *WorldSense* (`arXiv:2502.04326`); *Daily-Omni* (`arXiv:2505.17862`); *OmniVideoBench* (`arXiv:2510.10689`); *Video-MME* (`arXiv:2405.21075`); *OVO-Bench* (`arXiv:2501.05510`); *UltraEval-Audio* (`arXiv:2601.01373`).
3. **Spoken Interaction, Tool Calling, and Full-Duplex Turn-Taking**: *URO-Bench* (`arXiv:2502.17810`); *IFEval-Audio* (`arXiv:2505.16774`); *Speech-IFEval* (`arXiv:2505.19037`); *VoiceAgentBench* (`arXiv:2510.07978`); *τ-Voice / τ³-Voice* (`arXiv:2603.13686`); *Audio2Tool* (`arXiv:2604.22821`); *Full-Duplex-Bench v1 / v1.5 / v2 / v3* (`arXiv:2503.04721`, `arXiv:2507.23159`, `arXiv:2510.07838`, `arXiv:2604.04847`); *HumDial-FDBench* (`arXiv:2604.21406`); *Talking Turns* (`arXiv:2503.01174`); *DuplexSLA-Bench* (`arXiv:2605.20755`); *AnchorSpeech* (`arXiv:2609.05592`); *TickTock-Bench* (`arXiv:2611.06982`); *Talk Arena* (`arXiv:2502.15919`).
