# Chapter 32 · Audio Evaluation Benchmarks (Part I): 21 Core Benchmarks and 20 Real Cases across Tracks 1–2

🌐 [简体中文](../chapters/32_benchmarks-tracks-1-2-cases.md) ｜ **English**

> **Vol.5 Benchmarks Part I Scope**: Applying [Chapter 31](31_eval-principles-anti-shortcuts.md)'s four red lines, eight elements, and `AR-01`–`AR-08` anti-shortcut rules to real test arenas, this chapter dissects all **`21` book-featured benchmarks** in `schema/datasets_benchmarks_ssot.json`. It covers **Track 1 (front-end, ASR, dialects, translation, multi-mic meetings, diarization, speaker verification, and AVSR: 15 benchmarks)** and **Track 2 (general audio understanding, paralinguistics, and music QA: 6 benchmarks)**, paired 1:1 with **`Q-01`–`Q-20` CLI recipes** in `assets/eval_recipes/benchmarks_cli.json`. [Chapter 33](33_benchmarks-tracks-3-5-cases.md) continues into Tracks 3–5 covering deep reasoning, spoken tool use, and full-duplex interaction.
>
> - **Dual-Track Reading Path (`Skip-to-Delta`)**: (1) Speech engineers focused on ASR, meeting separation, voiceprints, and edge front ends should read **§32.1 (8 ASR/dialect/hotword benchmarks and Open ASR audit walk-through)**, **§32.2 (7 meeting/diarization/SV/AVSR benchmarks)**, and **§32.4 (`A01`–`A05`, 20 diagnostic cases)**. (2) Researchers building general audio LLMs and multimodal Thinkers can jump straight to **§32.3 (Track 2's `AIR-Bench`, `SD-Eval`, `AudioBench`, `Dynamic-SUPERB Phase-2`, `MMSU`, and `MuChoMusic`)**, then consult **§32.4** for multi-distortion, code-switching, and tone/fricative probes.
> - **Estimated Reading Budget**: Quick scan of the 21-benchmark tables and case index `30 min` | Deep read of benchmark rules, formulas, and all 20 cases `75 min` | Verifying CLI reproduction paths with `codes/recipes/eval_bench.py` and `meeteval / versa / simuleval` `40 min`.
> - **Single-Source Registry and Recipe Binding**: The master schema `schema/datasets_benchmarks_ssot.json` tracks **`144` active corpora + `125` active benchmarks = `269` active entries** (retracted slots stay permanently tombstoned). This chapter covers all `21` `book_featured` entries in Tracks 1–2, and all `20` cases map directly to `Q-01`–`Q-20` in [`assets/eval_recipes/benchmarks_cli.json`](../assets/eval_recipes/benchmarks_cli.json) (zero hardcoded fake scores) via [`codes/recipes/eval_bench.py`](../codes/recipes/eval_bench.py).

Many speech teams hit a baffling performance cliff the first time they ship a leaderboard-topping open model into production. An English model scoring `2%–3%` WER on `LibriSpeech test-clean` suddenly spikes toward `20%` on `EdAcc` across `40+` real global accents. A cascaded `ASR + LLM` stack that shines on clean single-turn speech QA wipes out a blaring fire alarm inside `AIR-Bench`, missing a life-safety cue entirely. On `SD-Eval`, turning on aggressive front-end denoising scrubs away heavy thunderstorm audio right before the caller asks *"Should we go for a picnic today?"*, erasing the exact evidence needed for a sensible answer.

Every one of those surprises shares one root cause: **a single high-scoring benchmark probes only a razor-thin slice of real acoustic space**. Following a "benchmark rules first, diagnostic case dissection second" layout, this chapter maps what all 21 core benchmarks in Tracks 1 and 2 actually measure, exposes their hidden traps, and dissects 20 reproducible CLI cases end to end.

### Core Symbols and Reporting Conventions

| Symbol or Tag | Meaning and Reporting Boundary | Track and First Seen |
|---|---|---|
| `B50`–`B125`, `B04`–`B66` | Unique primary keys in `datasets_benchmarks_ssot.json` (tombstones excluded) | Book-wide SSOT anchor |
| `[Commercial Green]` / `[Conditional Yellow]` / `[Non-Commercial Red]` | Four-layer license risk tiers (`green / yellow / red`) from SSOT | Chapter-wide license tags |
| $\mathrm{B\text{-}WER},\; \mathrm{U\text{-}WER},\; \mathrm{FBR}$ | Biased hotword WER, unbiased regular-word WER, and false biasing rate | §32.1.4, `Q-09` |
| $\mathrm{AL},\; \mathrm{LAAL}$ | Streaming simultaneous translation Average Lagging and Length-Adaptive AL (`s`) | §32.1.4, `Q-11` |
| $\mathrm{DER},\; \mathrm{MS},\; \mathrm{FA},\; \mathrm{SC},\; \mathrm{JER}$ | Diarization Error Rate (miss, false alarm, confusion) and Jaccard Error Rate | §32.2.1, `Q-15` |
| $\mathrm{EER},\; \mathrm{minDCF},\; G_{\mathrm{av}}$ | Speaker Equal Error Rate, asymmetric min detection cost, and AVSR relative gain | §32.2.3, `B98/B118` |
| $\mathrm{SI\text{-}SDRi},\; \mathrm{dWER}$ | Scale-invariant SDR improvement over noisy input (`dB`) and codec downstream WER delta | §32.4.1, `Q-04/Q-17` |

---

<a name="sec-32-1"></a>

## 32.1 Track 1 (Part I): Eight Core Benchmarks for ASR, Long-Form Audio, Dialects, Translation, and Hotwords

Track 1 (`track_1_asr_meeting_sv`) holds `26` active benchmarks in `schema/datasets_benchmarks_ssot.json`: **`15` book-featured core benchmarks** covered here and in §32.2, plus `11` long-tail specialist benchmarks searchable on the offline course site (`ecosystem.html`). This section covers the first **8 core benchmarks** spanning ASR, long-form audio, dialects, accents, translation, and hotword biasing; §32.2 dissects the remaining **7 multi-mic meeting, diarization, speaker verification, and AVSR benchmarks**.

![Figure 32-1 (32-SVG-1): Panoramic map of 21 core benchmarks across Tracks 1–2 and 20 real CLI cases (A01–A05)](../figures_en/svg/svg_v3_v5_04_tracks12_21bench_20cases.svg)

*Figure 32-1 (32-SVG-1) anchors the entire chapter in two panels. Panel A maps Track 1 (`15` entries across ASR, multilingual, meetings, speaker ID, and AVSR) beside Track 2 (`6` entries across general audio, paralinguistics, and music) for `21` total benchmarks. Panel B clusters all `20` reproducible CLI cases (`Q-01`–`Q-20`) across diagnostic angles `A01`–`A05`.*

<a name="sec-32-1-1"></a>

### 32.1.1 Master Quick-Reference Table of All 15 Track 1 Core Benchmarks

The table below mirrors exact scales, primary keys, license tiers, and primary sources from `schema/datasets_benchmarks_ssot.json` for fast cross-checking:

| Key | Benchmark Name | Core Scope and Exact Scale (SSOT) | Primary Metric and Reporting Guardrail | License Tier |
|---|---|---|---|---|
| **`B50`** | **HF Open ASR Leaderboard** | Paper covers `12` sets and `86` systems; classic 8-set and revised 9-set (`URGENT24`) | `WER (%)` + `RTFx`; never mix versions or GPU SKUs | `[Commercial Green]` |
| **`B90`** | **Earnings-22** | `119 h` global corporate earnings calls (diverse accents and finance jargon) | Full-file `WER` + entity acc; forbid pre-slicing | `[Commercial Green]` |
| **`B92`** | **WenetSpeech Eval** | `test_net` (wild BGM + ZH/EN code-switch) and `test_meeting` (far-field) | Mandarin `CER` + code-switch `MER`; split both sets | `[Non-Commercial Red]` |
| **`B124`** | **WenetSpeech-Wu-Bench & WSYue-Eval** | Wu `8` sub-dialects (ASR/QA/TTS) + Cantonese `WSYue-ASR/TTS-eval` | Non-Mandarin dialect `CER`; separate Wu/Yue licenses | `[Conditional Yellow]` |
| **`B108`** | **EdAcc** | `40+` global L1/L2 spontaneous English accents fairness benchmark | Overall + worst-accent-group `WER`; breaks clean bias | `[Conditional Yellow]` |
| **`B56`** | **FLEURS** | `102` parallel languages, `~1,400 h` total (`~12 h` per language; not `2,000+ h`) | Macro `WER/CER` + LID; CJK/Thai require CER | `[Commercial Green]` |
| **`B96`** | **CoVoST 2 (S2TT)** | `36` translation directions for multilingual speech-to-text translation | `SacreBLEU` (`zh/ja-mecab`) + `BLASER 2.0` | `[Commercial Green]` |
| **`B125`** | **ContextASR-Bench** | `~40,000` test clips / `>300,000` entities / `>10` industry domains | Pair hotword recall (`B-WER`) with false bias `FBR` | `[Conditional Yellow]` |
| **`B52`** | **AMI Meeting Corpus** | `~100 h` English meetings (`~2/3` scenario meetings, rest natural) | `DER / cpWER`; separate `IHM / SDM / MDM` tracks | `[Commercial Green]` |
| **`B55`** | **DIHARD III** | `34.15 h` dev + `33.01 h` eval = `67.16 h` across `11` extreme overlap domains | `DER` strictly at `0.0 s` collar with overlap included | `[Non-Commercial Red]` |
| **`B94`** | **NOTSOFAR-1 Challenge** | Single- and multi-device far-field office meeting separation and ASR | `tcpWER` (`5 s` collar) + `cpWER`; isolate SC vs. MC | `[Commercial Green]` |
| **`B93`** | **AISHELL-1/2/4** | Mandarin ladder (studio → iOS mobile → 8-mic far-field meetings) | `CER / cpCER / DER`; `AISHELL-4` is `CC BY-SA 4.0` | `[Conditional Yellow]` |
| **`B122`** | **AISHELL-5 In-Car** | `4`-mic ceiling in-cabin multi-speaker Mandarin (`60+` driving modes + echo) | `DER / cpCER`; OpenSLR `SLR159`, `CC BY-SA 4.0` | `[Conditional Yellow]` |
| **`B98`** | **CN-Celeb.E** | Cross-genre Chinese speaker verification (interview enroll vs. singing/drama) | Pair `EER (%)` with asymmetric `minDCF` | `[Conditional Yellow]` |
| **`B118`** | **AVSR (LRS2/LRS3/MuAViC)** | Audiovisual lip-reading trio (VSR-only, ASR-only, and fused AVSR) | Report clean + `MUSAN Babble (-5..+10 dB)` curves | `[Conditional Yellow]` |

<a name="sec-32-1-2"></a>

### 32.1.2 Leaderboard Forensics Walk-Through: `B50` Open ASR Leaderboard and `B90` Earnings-22

Public ASR leaderboards turn over quickly—memorizing today's #1 checkpoint expires in months, whereas **forensic table reading** stays durable forever. Take **`B50` Hugging Face Open ASR Leaderboard** (`arXiv:2510.06961`), whose paper surveys `12` datasets and `86` systems across English short-form, long-form, and multilingual splits. Over time it evolved three **non-interchangeable** aggregations: the classic 8-dataset average (benchmarked on A100), a 7-dataset subset dropping TED-LIUM, and a revised 9-dataset average adding multi-distortion **`URGENT24`** plus `2` private sets (with H200 `RTFx` timed across `7` public sets).

The table below walks through a disciplined apples-to-apples audit across five flagship open ASR backbones anchored to the book's `2026-12` snapshot (live rolling updates live in `ecosystem.html`):

| Active Open ASR Backbone (Size) | Classic 8-Set ($\downarrow$) | Revised 9-Set ($\downarrow$) | `URGENT24` ($\downarrow$) | `RTFx` ($\uparrow$, SKU Declared) | License and Role |
|---|---:|---:|---:|---:|---|
| **Cohere Transcribe 2** (2.0B / Nano) | N/A | **`4.97`** / `5.77` | **`6.77`** / `9.82` | H200 `8,718` / **`20,472`** | Apache-2.0; noisy frontier |
| **Qwen3-ASR-1.7B** (AuT+LLM) | N/A | `6.15` | `9.93` | H200 `836` | Apache-2.0; 30 langs + 22 dialects |
| **Granite 5.0 TurboCTC** (470M) | N/A | `7.41` | `11.79` | H100 `13,715` / H200 `21,435` | Apache-2.0; ultra-fast non-AR |
| **Parakeet-TDT-0.6B** (v2 / v3) | `6.05` / `6.32` | N/A / `6.95` | N/A / `11.50` | A100 `3,386` / H200 v3 `14,320` | CC-BY-4.0; fast streaming staple |
| **Whisper-large-v3** (1.55B anchor) | `7.44` | `8.24` | `13.73` | A100 `145.5` / H200 `471` | MIT; 99-lang cross-version anchor |

![Figure 32-2: Open-source ASR speed-vs-error Pareto frontier and Open ASR cross-version baseline anchoring](../figures_en/fig26_ch05_open_asr_frontier.png)

*Figure 32-2 plots flagship open ASR models on the throughput (`RTFx`) vs. word error rate (`WER`) Pareto plane. Notice that the exact same anchor model (`Whisper-large-v3`) shifts by `+0.80 pp` from classic 8-set (`7.44%`) to revised 9-set (`8.24%`), demonstrating why cross-column subtraction is invalid.*

Apply a **four-step forensic audit** to catch cross-version sleight of hand immediately: (1) **Track a shared cross-version anchor**—because `Whisper-large-v3` jumps `+0.80 pp` between the 8-set and 9-set columns, subtracting one model's 8-set score from another's 9-set score is meaningless. (2) **Respect `N/A` firewalls**—rank candidates only within columns they both completed. (3) **Verify GPU SKU and batch size**—never pit batched H200 `RTFx` against A100 runs. (4) **Verify unsegmented long-form protocols**.

Right alongside Open ASR sits the signature long-form arena, **`B90` Earnings-22** (`arXiv:2203.15591`, `119 h` of real global corporate earnings calls). Unlike 5-second read sentences, each Earnings-22 call spans `30–60` minutes of narrowband telephony, multi-national executive accents, dense financial acronyms (`non-GAAP`, `EPS`, `ARR`, `EMEA`), and `3–5 s` Q&A pauses. Its #1 reporting rule is **never pass off pre-segmented short-clip scores as full-file long-form results**: full-file decoding immediately exposes unguarded encoder-decoder loops during silence as well as boundary word drops and duplicate stitches.

<a name="sec-32-1-3"></a>

### 32.1.3 Mandarin Multi-Domain, Non-Mandarin Dialects, and Global Accent Fairness: `B92`, `B124`, and `B108`

Beyond clean English read speech, industrial Mandarin and global accented dialogue form the next critical test tier, anchored by three complementary benchmarks:

**`B92` WenetSpeech Eval (`arXiv:2110.03370`)**: The standard dual-track Mandarin ASR benchmark pairing `test_net` (wild variety shows, livestreams, and podcasts with loud BGM, fast speech, and dense Mandarin–English code-switching) against `test_meeting` (real far-field multi-speaker meetings). Avoid two traps: merging both splits into one average hides far-field or fast-speech weaknesses, and scoring `test_net` with pure Mandarin CER unfairly shreds English product names letter by letter—always report `MER` on code-switched subsets. Note its academic non-commercial license (`[Non-Commercial Red]`), which requires strict firewalling from commercial weight training.

**`B124` WenetSpeech-Wu-Bench and WSYue-Eval**: Sinitic speech extends far beyond Standard Mandarin, with major non-Mandarin branches diverging sharply in initials, checked tones, and core lexicon. `WenetSpeech-Wu-Bench` (`arXiv:2601.11027`) spans `8` Wu sub-dialects across understanding, ASR, and synthesis under a permissive Apache-2.0 license (`[Commercial Green]`). Its Cantonese counterpart, `WSYue-ASR / TTS-eval` (`arXiv:2509.03959`), uses `CC BY-NC 4.0` (`[Non-Commercial Red]`). Because the two halves carry different rights, SSOT entry `B124` is flagged `[Conditional Yellow]`, and commercial teams must split them in compliance manifests.

**`B108` EdAcc (`arXiv:2303.18110`)**: Built explicitly to shatter the myth that English ASR is "solved." EdAcc gathers spontaneous two-party English conversations across `40+` L1 and L2 accents worldwide—including Nigerian, Indian, Kenyan, Scottish, Latin American, and East Asian speakers. Models under `3%` WER on `LibriSpeech` routinely climb to `19%–20%+` overall on EdAcc, with `3×–4×` gaps between best and worst accent buckets. Global customer-service deployments must gate on **Worst-Group WER**, not just dataset averages.

<a name="sec-32-1-4"></a>

### 32.1.4 Multilingual Parallel, Speech Translation, and Hotword Biasing: `B56`, `B96`, and `B125`

![Figure 32-3 (32-SVG-2): Structural comparison of Whisper, Parakeet-TDT, and Qwen3-ASR across multilingual routing and hotword adaptation](../figures_en/svg/svg_arch_ch04_whisper_parakeet_qwen3asr.svg)

*Figure 32-3 (32-SVG-2) contrasts three representative ASR architectures—Whisper, Parakeet-TDT, and Qwen3-ASR—across shared multilingual vocabularies, language routing, and contextual hotword injection, illustrating why identical models diverge sharply across multilingual and hotword tests.*

**`B56` FLEURS (`arXiv:2205.12446`)**: A globally parallel `102`-language speech benchmark totaling roughly **`1,400 h`** (`~12 h` of supervised data per language—avoid repeating the common `2,000+ h` misconception) under `[Commercial Green · CC BY 4.0]`. FLEURS evaluates ASR, speech translation, cross-lingual retrieval, and language identification (LID) on one parallel sentence set. Guard against two errors: macro averages can conceal catastrophic drift where low-resource languages (such as Khmer or Amharic) collapse into English hallucinations, and unsegmented scripts (Chinese, Japanese, Thai) must switch to CER.

**`B96` CoVoST 2 (`arXiv:2007.10310`)**: A `36`-direction speech-to-text translation (S2TT) benchmark built on Common Voice (`21` languages into English and English into `15` languages; `[Commercial Green · CC0]`). Follow two strict scoring rules: (1) pin `SacreBLEU` tokenizers explicitly (`--tokenize zh` for Chinese, `ja-mecab` for Japanese) so space tokenization does not depress CJK BLEU; (2) pair BLEU with neural semantic metrics (`BLASER 2.0` or `COMET`) across low-resource source directions spanning three orders of magnitude in volume. When moving to streaming simultaneous translation (site benchmark `B58 RealSI` and case `Q-11`), plot quality against **Average Lagging (AL)** and **Length-Adaptive AL (LAAL)**:

$$
\mathrm{AL} = \frac{1}{\tau_{\mathrm{al}}(|\mathbf{x}|)} \sum_{t=1}^{\tau_{\mathrm{al}}(|\mathbf{x}|)} \left( d(t) - \frac{t - 1}{\gamma_{\mathrm{rate}}} \right), \qquad
\gamma_{\mathrm{rate}} = \frac{|\mathbf{y}|}{|\mathbf{x}|}
\tag{32-1}
$$

Here, $|\mathbf{x}|$ and $|\mathbf{y}|$ denote source audio duration and target translation length, $d(t)$ represents elapsed source speech duration when emitting target token $t$, $\gamma_{\mathrm{rate}}$ is the ideal speech-to-text rate, and $\tau_{\mathrm{al}}(|\mathbf{x}|) = \min\{t \mid d(t) = |\mathbf{x}|\}$ is the first step after reading the full source. `LAAL` replaces the denominator rate with $\max(|\mathbf{y}|, |\mathbf{y}^*|)/|\mathbf{x}|$, preventing models from gaming low lagging by outputting artificially truncated translations.

**`B125` ContextASR-Bench (`arXiv:2507.05727`)**: An enterprise-grade contextual hotword benchmark with roughly **`40,000`** test utterances, over **`300,000`** named entities, and `10+` verticals spanning healthcare, finance, law, e-commerce, and software. Legacy hotword tests tracked only recall, letting engineers crank biasing weights so high that ordinary spoken words got mangled into hotwords. ContextASR-Bench decomposes error into **Biased WER (`B-WER`)**, **Unbiased WER (`U-WER`)**, and **False Biasing Rate (`FBR`)**:

$$
\mathrm{B\text{-}WER} = \frac{E_{\mathrm{bias}}}{N_{\mathrm{bias}}}, \qquad
\mathrm{U\text{-}WER} = \frac{E_{\mathrm{unbias}}}{N_{\mathrm{unbias}}}, \qquad
\mathrm{FBR} = \frac{N_{\mathrm{false\_bias}}}{N_{\mathrm{unbias}}}
\tag{32-2}
$$

Here, $N_{\mathrm{bias}}$ and $N_{\mathrm{unbias}}$ denote reference word counts inside and outside the hotword list, $E_{\mathrm{bias}}$ and $E_{\mathrm{unbias}}$ represent their respective edit errors, and $N_{\mathrm{false\_bias}}$ counts non-hotword reference words wrongly rewritten into a hotword entry. Hotword injection succeeds only when `B-WER` drops without raising `U-WER` or spiking `FBR`.

---

<a name="sec-32-2"></a>

## 32.2 Track 1 (Part II): Seven Core Benchmarks for Multi-Mic Meetings, Diarization, Speaker Verification, and AVSR

Once speech moves from a single close-talk microphone to crowded conference tables, reverberant car cabins, or cross-genre speaker verification, single-channel ASR metrics break down completely. This section covers the remaining **`7` core Track 1 benchmarks** (`B52`, `B55`, `B94`, `B93`, `B122`, `B98`, `B118`), closing all `15` book-featured Track 1 entries alongside §32.1.

<a name="sec-32-2-1"></a>

### 32.2.1 Multi-Channel Meetings and Extreme-Overlap Diarization: `B52` AMI, `B55` DIHARD III, and `B94` NOTSOFAR-1

Speaker diarization answers "who spoke when." Its primary score is **Diarization Error Rate (DER)**—summing Missed Speech, False Alarm, and Speaker Confusion durations over total active speech—often paired with speaker-balanced **Jaccard Error Rate (JER)**:

$$
\mathrm{DER} = \frac{T_{\mathrm{MS}} + T_{\mathrm{FA}} + T_{\mathrm{SC}}}{T_{\mathrm{speech}}}, \qquad
\mathrm{JER} = \frac{1}{K}\sum_{s=1}^{K} \frac{T_{\mathrm{FA},s} + T_{\mathrm{MS},s}}{T_{\mathrm{total},s}}
\tag{32-3}
$$

Here, $T_{\mathrm{speech}}$ denotes total active speech duration across all speakers (counting overlapping segments once per active speaker), $T_{\mathrm{MS}}, T_{\mathrm{FA}}, T_{\mathrm{SC}}$ represent miss, false-alarm, and speaker-confusion durations, $K$ is the true speaker count, and $T_{\mathrm{total},s}$ is the union duration of reference and matched predicted tracks for speaker $s$. Two scoring flags can swing DER by **`10–15 pp`**: **forgiveness collar** (`0.0 s` strict vs. ignoring `±0.25 s` boundaries) and **overlap inclusion**. Never compare DER numbers across papers that omit collar and overlap flags.

![Figure 32-4: Multi-speaker overlap separation and diarization conceptual architecture (PIT, SOT, and DER three-way decomposition)](../figures_en/fig106_concept_sot_pit_diarization.png)

*Figure 32-4 contrasts Permutation Invariant Training (PIT) and Serialized Output Training (SOT) for overlapping speech while illustrating `DER`'s miss, false-alarm, and confusion breakdown—showing why single-label classifiers hit a hard overlap floor at `0.0 s` collar.*

**`B52` AMI Meeting Corpus**: The classic English meeting benchmark (`~100 h` total, roughly two-thirds scenario meetings and one-third natural; `[Commercial Green · CC BY 4.0]`). Every session records synchronized close-talk headsets (`IHM`), a single distant table mic (`SDM`), and an 8-mic circular array (`MDM`). Because difficulty spans orders of magnitude across these three captures, tables must isolate `IHM`, `SDM`, and `MDM` strictly and never pit beamformed multi-mic scores against single distant mics.

**`B55` DIHARD III (`arXiv:2012.01477`)**: The industry's toughest diarization stress test, combining `34.15 h` dev and `33.01 h` eval for **`67.16 h`** total (`[Non-Commercial Red · LDC]`). Spanning `11` challenging domains—clinical interviews, courtrooms, restaurants, web video, and child-language rooms—it mandates **`0.0 s` collar with full overlap scoring**. Any clustering pipeline restricted to one active speaker per frame hits an unbreakable missed-speech floor on DIHARD III.

**`B94` NOTSOFAR-1 Challenge (`arXiv:2401.08887`)**: Microsoft's real-office meeting benchmark for single- and multi-device far-field separation and multi-speaker ASR (`[Commercial Green]`), now integrated into `CHiME-8 DASR`. Scored via `5 s`-collar `tcpWER` and `cpWER`, it tests end-to-end speaker attribution under real room reverberation, moving talkers, and spontaneous interruptions while keeping single-channel (`SC`) and multi-channel (`MC`) tracks strictly apart.

<a name="sec-32-2-2"></a>

### 32.2.2 Mandarin Meetings and In-Cabin Multi-Channel Duo: `B93` AISHELL-1/2/4 and `B122` AISHELL-5

Mandarin far-field evaluation follows a clear acoustic difficulty ladder across the AISHELL family, where `CC BY-SA 4.0` share-alike obligations require explicit license tracking:

**`B93` AISHELL-1/2/4 Acoustic Ladder (`arXiv:2104.03603`)**: Progresses from `AISHELL-1` (`178 h` clean close-talk read speech, saturated and useful mainly as a sanity floor), through `AISHELL-2` (`1,000 h`, whose open academic edition carries only iOS mobile recordings—watch for device-domain overfitting), up to **`AISHELL-4`** (`120 h` real Mandarin meetings, 8-mic circular array, `14%–19%` overlap). On `AISHELL-4`, always disclose whether input uses Channel 0 alone or full 8-channel beamforming, and pair `cpCER` with `0.0 s`-collar `DER`; its license is **`[Conditional Yellow · CC BY-SA 4.0]`** (OpenSLR `SLR111`).

**`B122` AISHELL-5 In-Car Multi-Channel Challenge (`arXiv:2505.23036`)**: Targets real smart-cockpit pain points inside moving hybrid electric vehicles (OpenSLR `SLR159`, also **`[Conditional Yellow · CC BY-SA 4.0]`**). It captures over `100 h` of multi-speaker cabin dialogue via `4` ceiling far-field mics across `60+` driving conditions (highway tire roar, HVAC wind, open windows, and infotainment speaker echo) plus `40 h` of standalone cabin noise. Compact glass-walled interiors create severe early reflections and residual echo that break standard meeting denoisers, requiring echo references and spatial cues evaluated jointly.

<a name="sec-32-2-3"></a>

### 32.2.3 Cross-Genre Speaker Verification and Audiovisual AVSR: `B98` CN-Celeb.E and `B118` AVSR

![Figure 32-5 (32-SVG-3): Unified representation pipeline across ReDimNet2 speaker verification, Sortformer diarization, and target-speaker extraction](../figures_en/svg/svg_arch_ch04_speaker_redimnet_sortformer_tse.svg)

*Figure 32-5 (32-SVG-3) links speaker embeddings (`ReDimNet2`), end-to-end diarization (`Sortformer`), and target-speaker extraction along a shared representation pipeline, illustrating why cross-genre pitch shifts and low-SNR cocktail-party noise challenge both verification and audio-only ASR simultaneously.*

**`B98` CN-Celeb.E (`arXiv:2012.12468`)**: Whereas classic `VoxCeleb1-O/E/H` (site-only `B97`) tests same-genre Western celebrity interviews, `CN-Celeb.E` (`[Conditional Yellow]`) targets **cross-genre domain shift**—enrolling speakers from calm interviews and testing them across `11` contrasting genres including singing, gaming streams, comedy, movie dubbing, and street vlogs. Because singing and heightened speech warp $f_0$ and vocal-tract formants dramatically, standard models suffer `3×–5×` higher error than on same-genre tests. Always pair **Equal Error Rate (EER)** with asymmetric **minimum Detection Cost Function (minDCF)**:

$$
\mathrm{EER} = P_{\mathrm{fa}}(\theta^*) = P_{\mathrm{miss}}(\theta^*), \qquad
\mathrm{minDCF} = \min_{\theta} \frac{C_{\mathrm{miss}} P_{\mathrm{tar}} P_{\mathrm{miss}}(\theta) + C_{\mathrm{fa}} (1 - P_{\mathrm{tar}}) P_{\mathrm{fa}}(\theta)}{\min\!\bigl(C_{\mathrm{miss}} P_{\mathrm{tar}},\; C_{\mathrm{fa}} (1 - P_{\mathrm{tar}})\bigr)}
\tag{32-4}
$$

Here, $\theta$ denotes the cosine or PLDA decision threshold, $\theta^*$ is the equal-error operating point where false-accept rate $P_{\mathrm{fa}}$ equals miss rate $P_{\mathrm{miss}}$, $P_{\mathrm{tar}}$ represents target-speaker prior (`0.01` or `0.05`), and $C_{\mathrm{miss}}, C_{\mathrm{fa}}$ denote miss and false-accept cost weights. Under low priors and strict fraud penalties, two models sharing identical EER can differ by over `2×` on `minDCF`.

**`B118` AVSR Benchmark (LRS2 / LRS3 / MuAViC, `arXiv:1809.00496`)**: When ambient SNR drops below `0 dB` and audio-only ASR collapses, fusing `25 fps` lip motion unlocks robust audiovisual speech recognition (AVSR). This family (`[Conditional Yellow]`, noting `LRS2`'s academic non-commercial terms) requires three matched tracks—**visual-only lip-reading (VSR)**, **audio-only ASR**, and **fused AVSR**—scored clean and under `MUSAN Babble` noise at `-5, 0, +5, +10 dB`. Quantify fusion value via **relative audiovisual error reduction $G_{\mathrm{av}}$**:

$$
G_{\mathrm{av}}(\mathrm{SNR}) = \frac{\mathrm{WER}_{\mathrm{ASR}}(\mathrm{SNR}) - \mathrm{WER}_{\mathrm{AVSR}}(\mathrm{SNR})}{\mathrm{WER}_{\mathrm{ASR}}(\mathrm{SNR})}
\tag{32-5}
$$

Here, $\mathrm{WER}_{\mathrm{ASR}}(\mathrm{SNR})$ and $\mathrm{WER}_{\mathrm{AVSR}}(\mathrm{SNR})$ denote audio-only and audiovisual WER at the declared SNR. Compliant AVSR reports also separate `30 h` low-resource fine-tuning from `433 h` full fine-tuning and verify graceful degradation when video frames are occluded or audio drops out.

> **Track 1 Site-Only Long-Tail Index (`11` entries)**: Beyond these `15` core entries, `schema/datasets_benchmarks_ssot.json` archives `11` specialist Track 1 benchmarks searchable on `ecosystem.html` and linked in §32.4 cases. The ASR, meeting, and translation group covers `B51` CHiME-6/7/8 DASR, `B53` AliMeeting, `B54` VoxConverse (`3,830 min`, not `74 h`), `B58` RealSI, `B89` ESB, and `B91` SPGISpeech. The separation, speaker, and audiovisual group covers `B95` LibriCSS, `B97` VoxCeleb1-O/E/H & VoxSRC, `B106` AVA-Speech VAD, `B109` CALLHOME 500-Session Diarization, and `B119` MISP living-room audiovisual challenge.

---

<a name="sec-32-3"></a>

## 32.3 Track 2: Six Core Benchmarks for General Audio Understanding, Paralinguistics, and Music QA

Transcribing words is only the entry ticket for a voice agent. Real audio simultaneously blends environmental events (shattering glass, sirens, thunderstorms), paralinguistic cues (emotion, age, accent, ironic pauses), and musical instrumentation and harmony. Track 2 (`track_2_general_audio_paraling`) registers `13` active benchmarks in SSOT, including **`6` book-featured core benchmarks** that separate genuine native hearing from text-only transcription pipelines.

<a name="sec-32-3-1"></a>

### 32.3.1 Overview of All Six Track 2 Core Benchmarks and Site-Only Index

| Key | Benchmark Name | Core Scope and Exact Scale (SSOT) | Primary Metric and Anti-Cheat Red Line | License Tier |
|---|---|---|---|---|
| **`B14`** | **AIR-Bench** | Foundation track (`19` tasks, `~19,000` MCQs) + open Chat (`2,000` items) | Separate MCQ acc from Chat judge score; pin judge version | `[Commercial Green]` |
| **`B19`** | **SD-Eval** | Test set `7,303` clips / `8.76 h` (distinct from `1,052.72 h` train set) | Implicit emotion, accent, age, environment; forbid denoising | `[Commercial Green]` |
| **`B15`** | **AudioBench** | `8` task categories across `26` datasets (`7` newly constructed) | Break out speech, sound, paralinguistics; open `Llama-3-70B` judge | `[Commercial Green]` |
| **`B27`** | **Dynamic-SUPERB Phase-2** | `125` newly added tasks, `180` cumulative instruction tasks | Separate new vs. cumulative; report per domain (no universal #1) | `[Non-Commercial Red]` |
| **`B04`** | **MMSU** | `5,000` QA triplets spanning `47` perceptual and semantic reasoning tasks | Strictly separate from `VoiceBench` subset `mmsu-sub` (`B16`) | `[Commercial Green]` |
| **`B66`** | **MuChoMusic** | `1,187` human-verified music MCQs sourced from `644` tracks | Never confuse `644` tracks with question count; split knowledge vs. listening | `[Conditional Yellow]` |

![Figure 32-6 (32-SVG-4): General audio understanding, paralinguistic emotion encoding, and multimodal Thinker alignment backbones](../figures_en/svg/svg_arch_ch07_lalm_clap_af3_emotion2vec.svg)

*Figure 32-6 (32-SVG-4) traces how general audio encoders (`CLAP`, `Audio Flamingo 3`) and paralinguistic encoders (`emotion2vec`) feed a multimodal Thinker directly—bypassing the narrow ASR text bottleneck so environmental soundscapes, vocal emotion, and musical structure survive intact.*

> **Track 2 Site-Only Long-Tail Index (`7` entries)**: The course site also indexes seven specialist Track 2 benchmarks in `ecosystem.html`. The paralinguistic and judge-audit group includes `B11` ParaPairAudioBench (`5,175` pairs; report ties separately), `B12` LALM-as-a-Judge (`24,000` dialogues auditing position bias), and `B13` AudioJudge (separating lexical, quality, and paralinguistics). The general and bioacoustic group covers `B26` Dynamic-SUPERB v1 (`55` instances from `33` tasks × `22` datasets), `B85` BEANS, `B86` BEANS-Next (`45` tasks / `37,718` samples), and `B87` DCASE 2026 Task 2 (industrial anomaly dual-mic harmonic mean).

<a name="sec-32-3-2"></a>

### 32.3.2 Deep Dive on Two Cornerstones: `B14` AIR-Bench and `B19` SD-Eval

**`B14` AIR-Bench (`arXiv:2402.07729`)**: The first unified audio LLM benchmark spanning Speech, Sound, Music, and Mixed Audio across two tracks—**Foundation** (`19` tasks, `~19,000` closed four-way MCQs) and **Chat** (`2,000` open-ended prompts graded by an LLM judge; `[Commercial Green]`).

AIR-Bench delivered the field's sharpest empirical split between cascaded pipelines and native omni models. On pure `Speech`, strong text backbones let `ASR + LLM` cascades (scoring `7.54`) edge out early native audio models (`7.18`). Switch to `Sound`, `Music`, or `Mixed` clips—such as a frantic caller yelling *"Call the front desk right now!"* over a piercing fire alarm—and the cascade transcribes only text, discards the siren, and politely offers to send extra towels, plunging near zero while native audio models trigger an emergency evacuation warning. Two rules govern AIR-Bench: keep Foundation accuracy separate from Chat judge scores, and pin exact judge snapshots or add an open judge because legacy GPT-4 APIs drift over time.

**`B19` SD-Eval (`arXiv:2406.13340`)**: The flagship paralinguistic dialogue benchmark targeting models that read literal words yet miss unspoken subtext (`[Commercial Green]`). SD-Eval constructs four implicit axes—Emotion, Accent, Age, and Environment—requiring context-appropriate replies **without ever stating those attributes in the prompt**.

Three scenarios highlight its diagnostic power. First, **environment**: a user asks *"Should we go for a picnic now?"* while heavy rain and thunder roar behind them—running a speech enhancer first deletes the storm and tricks the model into recommending the park. Second, **age**: an `8`-year-old voice asks *"What is artificial intelligence?"*—a strong assistant naturally shifts to kid-friendly analogies without awkwardly announcing "I detect you are a child." Third, **emotion + accent**: a frustrated caller with a strong British accent reports a delayed order, requiring immediate empathy before policy scripts. Keep scales exact: **the test set is `7,303` utterances / `8.76 h`**—never conflate it with the `1,052.72 h` training corpus.

<a name="sec-32-3-3"></a>

### 32.3.3 Four Complementary Track 2 Arenas: `B15`, `B27`, `B04`, and `B66`

![Figure 32-7: Structural perception blind spots in general audio LLMs—pulse event counting collapse and polyphonic overlap blindness](../figures_en/fig161_ch07_event_counting_polyphonic_blindspot.png)

*Figure 32-7 exposes a recurring blind spot across Track 2 benchmarks: aggressive temporal pooling and low frame rates cause event-counting collapse and polyphonic overlap hallucinations, driving persistent gaps across `AudioBench`, `MMSU`, and `MuChoMusic`.*

**`B15` AudioBench (`arXiv:2406.16020`)**: A comprehensive instruction-following arena covering `8` task families across `26` datasets (`7` newly created; `[Commercial Green]`). AudioBench introduces two vital engineering upgrades. First, clips extend beyond `45 s` with mid-utterance self-corrections (eliminating pseudo-long models capped at Whisper's `30 s` window) alongside paraphrased prompts that expose overfit models reverting to literal ASR. Second, adopting open **`Llama-3-70B`** as judge removes silent closed-API drift. Always report speech, environmental sound, and paralinguistics separately.

**`B27` Dynamic-SUPERB Phase-2 (`arXiv:2411.05361`)**: Expands `v1` (`55` instances across `33` tasks and `22` datasets) with **`125` community-contributed tasks** for **`180` cumulative zero-shot instruction tasks** across speech, audio, and music (`[Non-Commercial Red]` due to bundled non-commercial subsets). Its core lesson debunks the "single-champion myth": tasks like channel reverberation estimation directly conflict with reverb-invariant ASR, so no one checkpoint dominates all `180` tasks. Always separate the `125` Phase-2 additions from the `180`-task cumulative total.

**`B04` MMSU (`arXiv:2506.04779`)**: A fine-grained spoken perception and semantic reasoning benchmark with **`5,000` QA triplets across `47` tasks** (`[Commercial Green]`), probing stress, pauses, sarcasm, speaking rate, pitch contours, and acoustic-linguistic inference. Watch naming disambiguation closely: **standalone `B04 MMSU` (`5,000` items / `47` tasks) is completely distinct from `VoiceBench` (`B16`)'s small multi-discipline subset `mmsu-sub`**.

**`B66` MuChoMusic (`arXiv:2408.01337`)**: An authoritative multiple-choice music QA benchmark comprising **`1,187` human-validated questions drawn from `644` diverse tracks** (`[Conditional Yellow]`; never report `644` tracks as question count). MuChoMusic decouples "music knowledge" (genre or instrument trivia) from "auditory reasoning" (when the cello enters, key modulations, rhythmic structure) with strong distractors. Models that score well on text-heavy knowledge prompts often collapse toward chance once genuine listening is required.

To keep large sub-datasets or text priors from distorting Track 2 aggregates, combine **macro-averaged task score $S_{\mathrm{macro}}$** with **effective audio grounding $E_{\mathrm{ground}}$**:

$$
S_{\mathrm{macro}} = \frac{1}{T}\sum_{t=1}^{T} S_t, \qquad
E_{\mathrm{ground}} = \frac{1}{T}\sum_{t=1}^{T} \max\!\bigl(0,\; S_t^{\mathrm{audio}} - S_t^{\mathrm{blind}}\bigr)
\tag{32-6}
$$

Here, $T$ denotes the number of distinct subtasks, $S_t$ is subtask $t$'s score, and $S_t^{\mathrm{audio}}$ and $S_t^{\mathrm{blind}}$ represent accuracy under normal audio versus all-zero silence. Genuine auditory progress occurs only when both $S_{\mathrm{macro}}$ and $E_{\mathrm{ground}}$ rise together.

---

<a name="sec-32-4"></a>

## 32.4 Deep Dissection of Twenty Multi-Angle CLI Benchmark Cases (`Q-01`–`Q-20`)

Reading benchmark specs is only warm-up. Real debugging power comes from knowing **what acoustic trap lives inside each case, why naive models fail, how naive metrics get fooled, and which exact CLI command reproduces the failure**. This section pairs 1:1 with [`assets/eval_recipes/benchmarks_cli.json`](../assets/eval_recipes/benchmarks_cli.json) across **`Q-01`–`Q-20`** spanning diagnostic angles `A01`–`A05`. Every recipe enforces zero hardcoded fake model scores (`no_hardcoded_scores: true`) and runs locally or on a single `1×A800-80GB` GPU via `codes/recipes/eval_bench.py` alongside `meeteval`, `versa`, and `simuleval`.

| Angle | Case Range | Core Diagnostic Target and CLI Stack | Linked SSOT Keys |
|---|---|---|---|
| **`A01`** | **`Q-01`–`Q-04`** | Noise, reverb, multi-distortion ASR, and enhancement robustness (`open_asr / versa / DNS`) | `B50, D08, B67, B68, B69` |
| **`A02`** | **`Q-05`–`Q-08`** | Multi-domain Mandarin, intra-sentential code-switching, heavy accents, `102`-lang tail (`UltraEval / open_asr`) | `D14–D16, D83–D86, B56, D11` |
| **`A03`** | **`Q-09`–`Q-12`** | Financial hotwords, long-form punctuation ITN, live simultaneous translation, dysarthria (`open_asr / SimulEval`) | `B50, D12, D07, B58, D80` |
| **`A04`** | **`Q-13`–`Q-16`** | Far-field multi-mic meetings, 8-ch Mandarin separation, `0.0 s`-collar overlap (`fgnt/meeteval`) | `B51, B53, D17, B55, B52, B54, B70` |
| **`A05`** | **`Q-17`–`Q-20`** | Ultra-low-bitrate causal codecs, hard zero-shot cloning, expressive control (bridging Track 7) | `B104, B59, B61–B65, B60` |

<a name="sec-32-4-1"></a>

### 32.4.1 Angle `A01`: Noise, Reverberation, Multi-Distortion ASR, and Enhancement (`Q-01`–`Q-04`)

#### `Q-01` · Multi-Distortion Noisy English ASR (HF Open ASR `URGENT24` Subtrack, linked to `B50 / B67`)

- **Real Prompt and Acoustic Trap**: Drawn from revised Open ASR 9-set's `urgent24_noisy` split, each clip combines heavy background noise, waveform clipping, and low-pass bandwidth truncation with `2–4 s` of noisy leading/trailing silence.
- **Why Naive Models Fail**: Encoder-decoder ASR trained on clean read speech suffers feature drift under clipping and band-limiting; once acoustic anchoring drops during silence, the autoregressive decoder loops on high-prior phrases like `"Thank you for watching"`.
- **Metric Trap and Precision Capture**: Aggregate WER blends looping insertions with normal substitutions. Always pair primary `WER (%)` with **`Insertion Rate (%)`** and `RTFx`—an insertion spike far above deletions immediately diagnoses silence hallucination.
- **Engineering Fix and CLI**: Gate inputs with lightweight acoustic VAD (`150–200 ms` hangover to protect word tails) and enable repeat n-gram penalties; run `python codes/recipes/eval_bench.py --recipe Q-01 --model {MODEL_ID} --data-dir {DATA_DIR} --out {OUT_DIR}/q01.json`.

#### `Q-02` · Low-SNR Read English Contrast (`LibriSpeech test-other`, linked to `D08 / B50`)

- **Real Prompt and Acoustic Trap**: Contrasts identical checkpoints across `test-clean` and `test-other`, where `test-other` bundles heavier accents, light background noise, and lower microphone clarity.
- **Why Naive Models Fail**: Models overfit to studio formant distributions lose weak unvoiced stops and fricatives (`/t/`, `/p/`, `/s/`), causing word-ending drops and near-homophone substitutions.
- **Metric Trap and Precision Capture**: Standalone `test-clean` has saturated near `1.5%–2.5%`. True discrimination lives in **`Clean-to-Other Delta (pp)`**—robust models stay within `1.5–2.5 pp`, while brittle ones blow out to `4–6 pp+`.
- **Engineering Fix and CLI**: Apply light online `MUSAN + RIRS` augmentation and avoid setting `DNSMOS` filters so high that realistic mild-noise `Track-T` training clips disappear; run `--recipe Q-02 --dataset librispeech --split test-other`.

#### `Q-03` · Seven-Distortion Universal Speech Enhancement (`URGENT 2026 Track 1`, linked to `B67`)

- **Real Prompt and Acoustic Trap**: Single utterances suffer up to `7` concurrent degradations—additive noise, room reverb, clipping, bandwidth limits, codec compression, packet loss, and wind noise.
- **Why Naive Models Fail**: Classical time-frequency masks cannot reconstruct missing high bands or packet-loss gaps, whereas strong diffusion enhancers at low SNR often invent smooth-sounding yet phonetically wrong words.
- **Metric Trap and Precision Capture**: Standalone `DNSMOS OVRL` (`1–5`) easily rewards clean-sounding phonetic hallucinations. `Q-03` therefore runs **`VERSA`** (`configs/urgent_panel.yaml`) pairing `DNSMOS OVRL`, `PESQ-WB`, `STOI`, and downstream **`ASR WER (%)`**, followed by human MOS/CMOS finals for top-6 contenders.
- **Engineering Fix and CLI**: Always measure net downstream WER change for ASR front ends (blending via observation adding when needed); run `python -m versa.bin.scorer --pred {PRED_WAV_SCP} --gt {GT_WAV_SCP} --score_config configs/urgent_panel.yaml --output {OUT_DIR}/q03.jsonl`.

#### `Q-04` · Non-Stationary Household Noise and Room Reverb Separation (`DNS / WHAMR!`, linked to `B68 / B69`)

- **Real Prompt and Acoustic Trap**: Combines heavy indoor reverberation (`RT60` of `0.6–1.0 s`) with sudden non-stationary home interferers such as TV dialogue, typing, and clattering dishes.
- **Why Naive Models Fail**: Stationary noise trackers leak sharp transient interferers as speech or chop weak vowels buried inside long reverberation tails, creating choppy audio cutouts.
- **Metric Trap and Precision Capture**: Absolute output `SI-SDR` depends heavily on input mixture difficulty. Always compute **SI-SDR improvement (`SI-SDRi`)** relative to the noisy mixture:

$$
\mathrm{SI\text{-}SDRi} = \mathrm{SI\text{-}SDR}(\hat{\mathbf{s}},\, \mathbf{s}) - \mathrm{SI\text{-}SDR}(\mathbf{x}_{\mathrm{mix}},\, \mathbf{s})
\tag{32-7}
$$

Here, $\mathbf{s}$ denotes the clean target reference, $\mathbf{x}_{\mathrm{mix}}$ is the noisy reverberant input, $\hat{\mathbf{s}}$ represents the enhanced output, and $\mathrm{SI\text{-}SDRi}$ (`dB`, higher is better) strips away baseline mixture difficulty. Pair it with `DNSMOS SIG/BAK/OVRL` and downstream `ASR WER` to catch over-suppression (`SIG` drops).
- **Engineering Fix and CLI**: Track noise removal (`BAK`) and speech fidelity (`SIG`) separately rather than trading weak phonemes for sterile silence; run `--recipe Q-04 --data-dir {DATA_DIR}/whamr_test`.

![Figure 32-8: Post-ASR streaming stabilizer and multi-domain transcription error decomposition](../figures_en/fig28_ch05_post_asr_stabilizer.png)

*Figure 32-8 shows the stability-vs-latency trade-off under noisy, accented, and code-switched decoding: well-tuned prefix stabilization windows paired with bilateral post-processing sharply reduce flicker rewrites and anomalous insertion errors.*

<a name="sec-32-4-2"></a>

### 32.4.2 Angle `A02`: Dialects, Accents, and Code-Switching (`Q-05`–`Q-08`)

#### `Q-05` · Multi-Domain Mandarin Meeting and Wild ASR (`WenetSpeech / AISHELL-2`, linked to `D14 / D16 / D15`)

- **Real Prompt and Acoustic Trap**: Evaluates Mandarin across `WenetSpeech test_meeting`, `test_net`, and `AISHELL-2 ios`, covering fast conversational coarticulation, loud variety-show BGM, and far-field room reverb.
- **Why Naive Models Fail**: Acoustic models tuned for `< 3%` on clean `AISHELL-1` lack conversational context and fall into dense homophone errors on reverberant domain terms (such as confusing Mandarin homophones for *formula* vs. *office* or *options* vs. *waiver*).
- **Metric Trap and Precision Capture**: Secondary `AISHELL-1 CER` fosters false confidence. Anchor primary decisions on `test_meeting` and `test_net` **`CER (%)`**, paired with `RTFx` to confirm LLM rescoring does not break serving throughput.
- **Engineering Fix and CLI**: Combine strong speech encoders with `Track-T` multi-domain conversational data and semantic rescoring; run `--recipe Q-05 --data-dir {DATA_DIR}/wenetspeech_aishell2` via `UltraEval-Audio`.

#### `Q-06` · Intra-Sentential Mandarin–English Code-Switching (`SwitchLingua / CS-Dialogue`, linked to `D83 / D84`)

- **Real Prompt and Acoustic Trap**: Samples dense intra-sentential code-switching from `SwitchLingua` (`arXiv:2506.00087`) and `CS-Dialogue`—Mandarin sentences switching into English terms like `"review"`, `"pipeline"`, and `"latency"` two to four times per clause.
- **Why Naive Models Fail**: Multilingual models locked to a single utterance-level LID tag force English technical words into nonsensical Mandarin phonetic transliterations or drop them completely.
- **Metric Trap and Precision Capture**: As Chapter 31 proved, space WER glues Chinese runs while pure CER over-penalizes English words. Lock **`MER (%)`** as primary metric and break out `ZH CER`, `EN WER`, and **Switch-Point Error** to isolate cross-language boundary failures.
- **Engineering Fix and CLI**: Remove single-language utterance locks during training and decoding, and mine hard errors within `±1` token of switch boundaries; run `--recipe Q-06 --data-dir {DATA_DIR}/code_switch`.

#### `Q-07` · Regional Heavy-Accent Multi-Domain English (`AfriSpeech-MultiBench / Dialog`, linked to `D85 / D86`)

- **Real Prompt and Acoustic Trap**: Uses clinical and general dialogue from `AfriSpeech-MultiBench` (`arXiv:2511.14255`), combining diverse non-native African English accents, vowel shifts, and dense medical terminology.
- **Why Naive Models Fail**: Models trained predominantly on North American and British speech misclassify shifted vowels and lack clinical priors, doubling or tripling WER while dropping critical drug names and symptoms.
- **Metric Trap and Precision Capture**: Pair overall `WER (%)` with **`Accent Group Worst-Case WER (%)`** and **`Entity Recall (%)`** so strong performance on major accents cannot mask total failure for minority accent groups.
- **Engineering Fix and CLI**: Use accent-balanced sampling plus lightweight domain LoRA adaptation and gate releases on worst-group WER; run `--recipe Q-07 --data-dir {DATA_DIR}/afrispeech`.

#### `Q-08` · 102-Language Long-Tail Multilingual ASR and LID (`FLEURS / Common Voice`, linked to `B56 / D11`)

- **Real Prompt and Acoustic Trap**: Spans all `102` `FLEURS` languages alongside crowdsourced `Mozilla Common Voice`, mixing high-resource giants with low-resource long-tail tongues such as Icelandic, Khmer, and Amharic.
- **Why Naive Models Fail**: High-resource gradients dominate joint training, causing low-resource audio under noise to trigger "language drift" into fluent English hallucinations. Training directly on `Common Voice validated.tsv` also leaks test speakers.
- **Metric Trap and Precision Capture**: Pin **`Macro WER/CER (%)`** (equal weight across `102` languages; CER for CJK/Thai), paired with **`LID Accuracy (%)`** and **`Low-Resource Tail WER (%)`** (bottom `20%` languages) to expose models riding high-resource averages.
- **Engineering Fix and CLI**: Apply temperature-smoothed sampling $p_l \propto N_l^{1/\tau_{\mathrm{mix}}}$ to lift tail coverage and strictly use official `train.tsv` speaker splits; run `--recipe Q-08 --data-dir {DATA_DIR}/fleurs`.

<a name="sec-32-4-3"></a>

### 32.4.3 Angle `A03`: Hotwords, Long-Form Formatting, Streaming Translation, and Accessibility (`Q-09`–`Q-12`)

#### `Q-09` · Financial Entities and Low-Frequency Hotword Biasing (`Earnings22 / SPGISpeech`, linked to `B50 / D12`)

- **Real Prompt and Acoustic Trap**: Real earnings calls packed with acronyms (`EBITDA`, `non-GAAP`), rare executive surnames, ticker symbols, and currency phrases (`"$3.25 million in Q4 2019"`), paired with session hotword lists `hotwords.txt`.
- **Why Naive Models Fail**: Vanilla CTC/RNN-T models lack external biasing hooks and split rare acronyms into common words, while stuffing hundreds of hotwords into an LLM-ASR prompt dilutes attention and triggers false rewrites of ordinary words.
- **Metric Trap and Precision Capture**: Aggressive Whisper normalization on `SPGISpeech` wipes currency and acronym formatting, creating a `> 35 pp` gulf against strict orthographic WER. Pair **Entity Recall / B-WER (%)** (biased hotword accuracy) with **U-WER (%)** (unbiased regular-word non-regression) and `Overall WER (%)` to audit true biasing gain versus collateral harm.
- **Engineering Fix and CLI**: Use shallow fusion, TCPGen, or acoustic top-K hotword retrieval per utterance, and dual-report orthographic vs. normalized error; run `--recipe Q-09 --data-dir {DATA_DIR}/earnings22 --hotwords {DATA_DIR}/hotwords.txt`.

#### `Q-10` · Long-Form Punctuation, Casing, and ITN (`LibriHeavy`, linked to `D07`)

- **Real Prompt and Acoustic Trap**: Continuous multi-minute audiobook chapters from `LibriHeavy` (`arXiv:2309.08105`) preserving full casing, punctuation, and multi-sentence context to test streaming stitch quality.
- **Why Naive Models Fail**: Hard `30 s` window slicing splits boundary words into drops or duplicates, while context-free decoding loses paragraph punctuation, entity capitalization, and consistent number/date ITN.
- **Metric Trap and Precision Capture**: Standard lowercased, unpunctuated WER is blind here. Enforce **`Punctuated WER (%)`** alongside **`Punctuation F1 (%)`** and **`Timestamp Drift (ms)`** to catch cumulative alignment drift.
- **Engineering Fix and CLI**: Decode with overlapping sliding windows using longest-common-prefix (LCP) deduplication and carry-over text prompts; run `--recipe Q-10 --data-dir {DATA_DIR}/libriheavy`.

#### `Q-11` · Bidirectional Chinese–English Simultaneous Translation Frontier (`RealSI`, linked to `B58 / D18 / D19`)

- **Real Prompt and Acoustic Trap**: Bidirectional Chinese–English live simultaneous translation from `RealSI` (`arXiv:2507.17527`). Structural word-order inversions across modifiers, clauses, and verb-final structures force careful wait-vs-emit decisions.
- **Why Naive Models Fail**: Overly eager streaming models commit before hearing key verbs or negations, scrambling meaning; overly conservative ones wait for full sentences, pushing latency to `5–8 s` and breaking simultaneous utility.
- **Metric Trap and Precision Capture**: Reporting `BLEU / COMET` without latency is invalid. Use `SimulEval` to plot **`BLEU / COMET`** against Eq. `(32-1)` **`Average Lagging (AL)` / `LAAL (s)`** and spoken **`ASR-BLEU`**, with pinned Chinese `SacreBLEU` tokenization.
- **Engineering Fix and CLI**: Compare systems only at matched latency operating points (such as `AL = 2.0 s` and `3.0 s`) or matched quality lines; run `simuleval --agent {AGENT_PY} --source {DATA_DIR}/realsi_src.list --target {DATA_DIR}/realsi_ref.txt --latency-metrics AL LAAL --output {OUT_DIR}/q11`.

![Figure 32-9: Simultaneous speech translation Wait-k and quality-vs-lagging (BLEU vs. LAAL) Pareto trade-off](../figures_en/fig29_ch05_s2st_waitk_lagging.png)

*Figure 32-9 illustrates the monotonic quality–latency frontier in simultaneous translation: Wait-k, semantic dynamic waiting, and direct streaming strategies can only be judged fairly along matched latency slices, never against offline full-sentence runs.*

#### `Q-12` · Dysarthric and Atypical Speech Accessibility (`Speech Accessibility Project`, linked to `D80`)

- **Real Prompt and Acoustic Trap**: Etiology- and severity-stratified test sets from the `Speech Accessibility Project (SAP)` (`arXiv:2507.22047`), capturing real speech from speakers with Parkinson's disease, cerebral palsy, and ALS (unsteady breath, slurred articulation, slow cadence, and glottal spasms).
- **Why Naive Models Fail**: Mainstream ASR trained on typical speakers triggers premature VAD cutoffs on slow speech and substitutes common-word hallucinations over shifted articulation.
- **Metric Trap and Precision Capture**: Global average WER lets mild cases hide total failure on severe speakers. Report **`Severity-Tier WER (%)`** stratified by mild/moderate/severe dysarthria alongside **`Semantic Similarity`** to verify preserved user intent.
- **Engineering Fix and CLI**: Relax front-end VAD silence timeouts and maintain strict speaker-disjoint splits during adaptation; run `--recipe Q-12 --data-dir {DATA_DIR}/sap_eval`.

<a name="sec-32-4-4"></a>

### 32.4.4 Angle `A04`: Multi-Speaker Overlap Separation and Diarization (`Q-13`–`Q-16`)

#### `Q-13` · Far-Field Multi-Mic Party and Meeting Joint Diarization and ASR (`CHiME-8 DASR / NOTSOFAR-1`, linked to `B51`)

- **Real Prompt and Acoustic Trap**: Far-field multi-mic sessions from `CHiME-8 DASR` (`arXiv:2407.16447`) where `4–6` participants move around reverberant rooms, interrupt freely over clinking tableware, and show minor cross-device clock drift.
- **Why Naive Models Fail**: Single-channel VAD followed by per-segment ASR keeps only the loudest speaker during overlaps and swaps speaker identities across entire turns whenever clock drift or clustering jumps occur.
- **Metric Trap and Precision Capture**: Plain WER ignores speaker misattribution. Score with **`fgnt/meeteval`** using `5 s`-collar **`tcpWER (%)`** (Chapter 31 Eq. `(31-11)`) alongside `cpWER (%)` and `DER (%)`, and never sum hours across CHiME-6/7/8 editions directly.
- **Engineering Fix and CLI**: Pair Guided Source Separation (GSS) or end-to-end target-speaker ASR (TS-ASR) with standard `STM` exports; run `meeteval-wer tcpwer -r {DATA_DIR}/chime8_ref.stm -h {PRED_DIR}/chime8_hyp.stm --collar 5`.

#### `Q-14` · Mandarin Far-Field 8-Channel Meeting ASR and Separation (`AliMeeting / AISHELL-4`, linked to `B53 / D17`)

- **Real Prompt and Acoustic Trap**: Combines 8-channel circular-array far-field meetings from `AliMeeting` (`arXiv:2110.07393`, `120 h` high-overlap Mandarin) and `AISHELL-4`, featuring `2–4` talkers with dense interruptions.
- **Why Naive Models Fail**: Single-mic Mandarin ASR suffers severe feature collision during simultaneous speech, dropping half-clauses or stitching two speakers into garbled sentences under the wrong speaker tag.
- **Metric Trap and Precision Capture**: Lock **`cpCER (%)`** as primary metric and break out **`Overlap Region CER (%)`** plus `DER (%)`. Systems tied on single-speaker segments routinely diverge by `15–25 pp` inside overlap regions.
- **Engineering Fix and CLI**: Declare single-channel vs. 8-mic beamforming clearly and pair spatial beamforming with SOT decoding or separate-then-transcribe pipelines; run `meeteval-wer cpwer -r {DATA_DIR}/alimeeting_ref.stm -h {PRED_DIR}/alimeeting_hyp.stm`.

#### `Q-15` · Zero-Collar Heavy-Overlap Speaker Diarization (`DIHARD III`, linked to `B55`)

- **Real Prompt and Acoustic Trap**: Full `DIHARD III` (`arXiv:2012.01477`) `eval_full_0collar` split covering `11` noisy domains packed with brief `0.3 s` backchannels (`"yeah"`, `"uh-huh"`) layered over main speakers.
- **Why Naive Models Fail**: Legacy `1.5 s`-window embedding extraction plus spectral clustering misses sub-second backchannels and cannot emit multiple simultaneous speaker labels, forfeiting all overlapped secondary speech.
- **Metric Trap and Precision Capture**: Switching to a `0.25 s` collar while ignoring overlap beautifies DIHARD III scores by `10–15 pp`. Lock **`DER (%, collar=0.0s, with overlap)`** and output `JER (%)` plus **`Miss / FA / Confusion`** breakdowns (Eq. `(32-3)`) to isolate VAD vs. clustering faults immediately.
- **Engineering Fix and CLI**: Adopt frame-level multi-label neural diarizers (EEND, Pyannote, Sortformer, or DiariZen) calibrated on real overlap data; run `meeteval-der md_eval_22 -r {DATA_DIR}/dihard3_ref.rttm -h {PRED_DIR}/dihard3_hyp.rttm --collar 0.0`.

#### `Q-16` · Cross-Domain Meeting Diarization and Blind Source Separation (`AMI / VoxConverse / LibriMix`, linked to `B52 / B54 / B70`)

- **Real Prompt and Acoustic Trap**: Combines `AMI SDM` single distant mic, `VoxConverse` (`arXiv:2007.01216`, `3,830 min` wild multi-domain video), and `LibriMix 2-mix` (`arXiv:2005.11262`) clean/noisy two-speaker mixtures to jointly test diarization transfer and waveform separation.
- **Why Naive Models Fail**: Diarizers tuned on close-talk headsets suffer false-alarm spikes from `AMI SDM` reverb tails; under-converged `LibriMix` separators leave faint "ghost speaker" crosstalk across output channels.
- **Metric Trap and Precision Capture**: Report **`DER (%) / SI-SDRi (dB)`** alongside `cpWER (%)` and **`Speaker Leakage (dB)`** (residual interferer energy inside the target stream) so separators cannot fake cleanliness by muting overlaps.
- **Engineering Fix and CLI**: Co-validate diarizers on close-talk and distant mics and add speaker-leakage ceilings to separation acceptance; run `--recipe Q-16 --data-dir {DATA_DIR}/ami_voxconverse_librimix`.

<a name="sec-32-4-5"></a>

### 32.4.5 Angle `A05`: Neural Codec Reconstruction, Tone/Fricative Probes, and Zero-Shot TTS (`Q-17`–`Q-20`)

Angle `A05` bridges into Track 7's synthesis and codec frontier (covered in full in Chapter 34), dissecting the four `Ch32`-assigned recipes in `benchmarks_cli.json` for their signal and perceptual traps.

![Figure 32-10: Cross-task Pareto frontiers across ASR speed-error, reasoning, bilingual TTS error, and codec bitrate-quality](../figures_en/fig67_ch13_sota_pareto_2026_12.png)

*Figure 32-10 panels `(d)` and `(c)` directly mirror Angle `A05`: neural codecs must compete along matched bitrate (`kbps`) and causality slices, while modern zero-shot TTS already nears human WER ceilings on clean sentences—pushing true discrimination into hard tongue-twisters, wild references, and expressive style control.*

#### `Q-17` · Ultra-Low-Bitrate Causal Neural Codec and Tone/Fricative Probes (`Codec-SUPERB`, linked to `D08 / B104 / B61`)

- **Real Prompt and Acoustic Trap**: Evaluates strictly causal streaming codecs below `1.5 kbps` on `LibriSpeech test-clean` plus Mandarin tonal and high-frequency fricative probe clips.
- **Why Naive Models Fail**: Extreme bitrate compression allocates codebook capacity to low-band vowel formants while starving `4–8 kHz` fricatives (`/s/`, `/sh/`, `/x/`) into metallic buzz and flattening Mandarin Tone 3 vs. Tone 2 pitch contours.
- **Metric Trap and Precision Capture**: Downstream frozen-ASR word error (**`dWER`**) can look reassuringly low even when metallic distortion destroys naturalness and voiceprint—producing "live semantics, dead acoustics." Follow `Codec-SUPERB` (`arXiv:2402.13071`) by plotting **bitrate–quality Pareto curves** combining `PESQ-WB`, `dWER`, `STOI`, `WavLM SIM`, `UTMOS`, and `Algo Latency (ms)`:

$$
\mathrm{dWER} = \mathrm{WER}\!\bigl(\mathrm{ASR}_{\mathrm{frozen}}(\hat{\mathbf{x}}_{\mathrm{codec}}),\; \mathbf{y}_{\mathrm{ref}}\bigr) - \mathrm{WER}\!\bigl(\mathrm{ASR}_{\mathrm{frozen}}(\mathbf{x}_{\mathrm{orig}}),\; \mathbf{y}_{\mathrm{ref}}\bigr)
\tag{32-8}
$$

Here, $\mathbf{x}_{\mathrm{orig}}$ and $\hat{\mathbf{x}}_{\mathrm{codec}}$ denote original and codec-reconstructed audio, $\mathrm{ASR}_{\mathrm{frozen}}$ is a pinned reference transcriber, and $\mathrm{dWER}$ isolates intelligibility loss introduced solely by the codec.
- **Engineering Fix and CLI**: Never compare codecs across unequal bitrates or causal vs. non-causal modes, and audit $f_0$ error plus sibilant clips on tonal speech; run `--recipe Q-17 --data-dir {DATA_DIR}/librispeech_clean --causal`.

#### `Q-18` · Zero-Shot Voice Cloning on Hard Sentences Against Looping (`SEED-TTS-Eval test-hard`, linked to `B59`)

- **Real Prompt and Acoustic Trap**: Uses `SEED-TTS-Eval` (unique key **`B59`**, `arXiv:2406.02430`; `1,000` English, `2,000` Mandarin, and **`400` hard Chinese `test-hard`** items) packed with tongue-twisters, repeated syllables, mixed alphanumeric strings, and rare polyphones.
- **Why Naive Models Fail**: Autoregressive discrete TTS models lose monotonic alignment on repeating syllables—looping indefinitely, skipping entire clauses, or drifting in timbre—while weak text front ends misread context-dependent polyphones.
- **Metric Trap and Precision Capture**: Pin official frozen transcribers (`whisper-large-v3` for English, `paraformer-zh` for Mandarin) for `CER/WER (%)`, lock voice similarity to original-reference **`SIM-o`** (blocking Chapter 31's `SIM-r` bias), and separate `test-hard` from `test-zh / test-en`.
- **Engineering Fix and CLI**: Add repetition-aware sampling (RAS) or monotonic alignment constraints plus contextual G2P front ends; run `--recipe Q-18 --data-dir {DATA_DIR}/seed_tts_eval --split test-hard`.

#### `Q-19` · Multilingual and Dialect Cloning from Wild References (`CV3-Eval / TTSDS2`, linked to `B62 / B61 / D21`)

- **Real Prompt and Acoustic Trap**: Pairs `CV3-Eval` (`arXiv:2505.17589`, where `3 s` prompts carry real cafe noise, reverb, and dialect accents) with distributional benchmark `TTSDS2` (`arXiv:2506.19441`) to test wild cross-lingual cloning stability.
- **Why Naive Models Fail**: Models trained solely on studio corpora like `LibriTTS` copy ambient cafe noise and boxy room reverb straight from the `3 s` prompt into generated audio, or lose target timbre across languages.
- **Metric Trap and Precision Capture**: Because clean prompts are saturated and near-human `UTMOS` inverts, evaluate jointly via `WER/CER`, `SIM-o`, **`TTSDS2 Composite`** (2-Wasserstein distance across prosody, speaker, environment, and general features—note the paper's **`0.67` is mean correlation with human ratings, not a perceptual score**), and human `Blind CMOS`.
- **Engineering Fix and CLI**: Keep `Track-S` synthesis targets studio-clean while training the prompt encoder for acoustic denoising and timbre disentanglement; run `--recipe Q-19 --data-dir {DATA_DIR}/cv3_eval`.

#### `Q-20` · Hierarchical Natural-Language Prosody and Emotion Control (`InstructTTSEval / EmergentTTS-Eval`, linked to `B63 / B60 / B64 / B65`)

- **Real Prompt and Acoustic Trap**: Combines `InstructTTSEval` (`arXiv:2506.16381`, `3` granularity tiers × `1,000` EN + `1,000` ZH = **`6,000`** prompts) with `EmergentTTS-Eval` (`arXiv:2505.23009`, **`1,645`** complex prompts covering emotions, paralinguistics, foreign words, syntax, and questions), requiring exact control over pacing, breathy sighs, pauses, and emotional arc.
- **Why Naive Models Fail**: Models optimized mostly for low WER ignore instructions like *"speak quietly with weary hesitation"*, reverting to flat broadcast narration and dropping rising intonation on rhetorical questions.
- **Metric Trap and Precision Capture**: Standard `WER` and `SIM-o` are blind to flat delivery—monotone reads often post the lowest WER! Anchor on **Instruction Following Accuracy** and **Pairwise Win Rate**, supported by `Audiobox-Aesthetics` (`arXiv:2502.05139`, `PQ / CE / CU / PC`) and human blind arena `TTS-Arena-V2` (`B65`) Bradley–Terry Elo. Enforce intelligibility and style jointly via **Instruction Controllability Rate (`ICR`)**:

$$
\mathrm{ICR} = \frac{1}{N_{\mathrm{inst}}} \sum_{i=1}^{N_{\mathrm{inst}}} \mathbb{I}\!\bigl(\mathrm{WER}_i \le \tau_{\mathrm{wer}} \;\land\; \mathrm{StylePass}_i = 1\bigr)
\tag{32-9}
$$

Here, $N_{\mathrm{inst}}$ denotes total instruction-control test items, $\tau_{\mathrm{wer}}$ is the intelligibility ceiling, and $\mathrm{StylePass}_i \in \{0, 1\}$ represents style compliance verified by order-swapped judges plus human spot checks. `ICR` blocks both failure modes: garbled screaming and emotionless perfection.
- **Engineering Fix and CLI**: Gate expressive TTS launches on the logical AND of intelligibility and style adherence backed by same-panel human listening; run `--recipe Q-20 --data-dir {DATA_DIR}/instruct_tts_eval`.

---

<a name="sec-32-5"></a>

## 32.5 Track 1–2 Failure-Boundary Summary, Exercises, and Further Reading

<a name="sec-32-5-1"></a>

### 32.5.1 Falsifiable Failure-Boundary Summary for Tracks 1–2 Benchmarks

| Track or Representative Benchmark | One-Sentence Falsifiable Failure Boundary | Engineering Fix and Required Paired Check |
|---|---|---|
| **Open ASR cross-version mixing (`B50`)** | Identical `Whisper-large-v3` shifts `+0.80 pp` from 8-set to 9-set, invalidating cross-column diffs | Anchor on a shared baseline, keep `N/A` isolated, and declare GPU SKU + batch size |
| **Pre-slicing long audio & clean-only (`B90 / B108`)** | Pre-cut chunks hide silence looping; `< 3%` `LibriSpeech` models jump toward `~20%` on `EdAcc` | Decode full unsegmented files with `Insertion Rate` and gate global launches on Worst-Group WER |
| **Recall-only hotword tuning (`B125 / Q-09`)** | Cranking biasing weights lifts recall while corrupting normal words, spiking `U-WER` and `FBR` | Enforce Eq. `(32-2)` (`B-WER / U-WER / FBR`) with dual raw/normalized reporting |
| **Loose collars & mixed channels (`B52 / B55 / B93`)** | `0.25 s` collar + no overlap artificially drops DER `10–15 pp`; 8-mic beamforming cannot mix with SDM | Pin `0.0 s` collar with overlap (`Miss/FA/Confusion`) and isolate channel tracks on `cpWER / tcpWER` |
| **Denoising paralinguistics & split mixups (`B19 / B04 / B66`)** | Front-end denoising erases `SD-Eval` storm cues; mixing `1,052.72 h` train or `B04`/`B16` breaks audits | Keep raw acoustic context intact and check SSOT test counts and durations strictly |
| **WER-only codec & TTS grading (`Q-17`–`Q-20`)** | Below `1.5 kbps`, codecs keep `dWER` low while ruining timbre/fricatives; monotone TTS posts lowest WER | Plot matched-bitrate curves (`dWER / PESQ / f0`) and combine `SIM-o + TTSDS2 + ICR` |

> **Chapter Handoff → Chapter 33**: We have now dissected all `21` core benchmarks across Tracks 1–2 and all `20` CLI cases (`Q-01`–`Q-20`), covering clean hearing, speaker separation, acoustic-scene and paralinguistic understanding, and accurate synthesis. [Chapter 33](33_benchmarks-tracks-3-5-cases.md) moves into the deep end where omni-modal LLMs truly separate: **Tracks 3–5 covering multi-step acoustic reasoning, hour-long audio retrieval, noisy spoken tool calling, and millisecond full-duplex dialogue**.

<a name="sec-32-5-2"></a>

### 32.5.2 Core Chapter Exercises (`E32-01` – `E32-10` and `CAP-32`)

> Below are 10 core exercises and 1 system-design capstone prompt. Full step-by-step solutions, reference scripts, and independent assertions live separately in **Vol.7 standalone workbook `ex32`**, anchored to [`codes/recipes/eval_bench.py`](../codes/recipes/eval_bench.py), [`schema/datasets_benchmarks_ssot.json`](../schema/datasets_benchmarks_ssot.json), and [`assets/eval_recipes/benchmarks_cli.json`](../assets/eval_recipes/benchmarks_cli.json).

<div id="q-e32-01"></div>

1. **`E32-01` (Open ASR Cross-Version Forensics)**: From the §32.1.2 table, a student subtracts Model A's `6.05%` (classic 8-set) from Model B's `6.15%` (revised 9-set) and claims "Model A significantly beats Model B by `0.10 pp`." Using the four-step audit and the `Whisper-large-v3` anchor, identify two fatal errors and specify a compliant re-test plan.

<div id="q-e32-02"></div>

2. **`E32-02` (Hotword Biasing `B-WER / U-WER / FBR` Hand Check)**: A `100`-word earnings transcript contains `20` hotwords and `80` regular words. After aggressive biasing, `2` hotwords and `8` regular words are wrong (`5` of those regular errors were falsely rewritten into hotwords). Use Eq. `(32-2)` to compute `B-WER`, `U-WER`, and `FBR`, and judge whether this setting is ready to ship.

<div id="q-e32-03"></div>

3. **`E32-03` (Multilingual and Dialect License Firewall Audit)**: Using §32.1.1's master table, a commercial Chinese speech team wants to use `WenetSpeech Eval`, `WenetSpeech-Wu-Bench`, `WSYue-Eval`, `AISHELL-4`, and `AISHELL-5` for evaluation and fine-tuning. Tag every entry's license tier and commercial boundary, identifying which two cannot enter closed commercial weight training and which two trigger share-alike duties.

<div id="q-e32-04"></div>

4. **`E32-04` (Diarization `DER` Decomposition and Zero-Collar Floor)**: In a `100 s` meeting, Speaker A speaks alone for `50 s`, Speaker B alone for `30 s`, both overlap for `10 s`, and `10 s` are silent. A single-label diarizer labels solo segments perfectly with zero false alarms, yet emits only Speaker A during the `10 s` overlap. Use Eq. `(32-3)` to compute $T_{\mathrm{speech}}$, $T_{\mathrm{MS}}$, and the theoretical minimum `0.0 s`-collar `DER`.

<div id="q-e32-05"></div>

5. **`E32-05` (Cross-Genre `EER / minDCF` and Audiovisual Gain $G_{\mathrm{av}}$)**: (1) Explain why speaker models post multi-fold higher EER on `CN-Celeb.E` than `VoxCeleb1-O`, and use Eq. `(32-4)` to show why `minDCF` fits financial fraud checks better under low priors and steep false-accept costs. (2) Under `0 dB` MUSAN Babble, audio-only ASR scores `40.0%` WER while AVSR drops to `16.0%`; compute $G_{\mathrm{av}}$ via Eq. `(32-5)`.

<div id="q-e32-06"></div>

6. **`E32-06` (Track 2 Disambiguation and Grounding Calibration)**: (1) Disambiguate three common mix-ups: `B04 MMSU` vs. `VoiceBench (mmsu-sub)`, `B19 SD-Eval` test (`8.76 h`) vs. train (`1,052.72 h`), and `B66 MuChoMusic` tracks (`644`) vs. questions (`1,187`). (2) A model scores `70%` on `4` subtasks with audio, yet scores `[25%, 25%, 65%, 75%]` on silence; compute $S_{\mathrm{macro}}$ and $E_{\mathrm{ground}}$ via Eq. `(32-6)` and diagnose the flaw.

<div id="q-e32-07"></div>

7. **`E32-07` (Angle `A01` and `A02` Failure Triage)**: Compare `Q-01` (`URGENT24`), `Q-03` (seven-distortion enhancement), and `Q-06` (code-switching). If a candidate shows surging insertion error on `Q-01`, higher `DNSMOS` but worse downstream `WER` on `Q-03`, and phonetic Chinese transliterations of English words on `Q-06`, state the exact root cause and first fix for each.

<div id="q-e32-08"></div>

8. **`E32-08` (Simultaneous Lagging `AL` and `Q-11 / Q-12` Boundaries)**: Explain why `Q-11 RealSI` requires pairing `BLEU / COMET` with `AL / LAAL` Pareto curves rather than reporting quality alone, and why `Q-12 SAP` dysarthric evaluation requires `Severity-Tier WER` alongside relaxed front-end VAD silence timeouts.

<div id="q-e32-09"></div>

9. **`E32-09` (Angle `A04` Meeting Channel and Metric Matrix)**: For `Q-13` (`CHiME-8 DASR`), `Q-14` (`AliMeeting & AISHELL-4`), and `Q-15` (`DIHARD III`), build a checklist specifying channel counts, primary metrics, collar settings, and exact `meeteval` commands, explaining why single-channel non-overlap scores cannot substitute for multi-mic acceptance.

<div id="q-e32-10"></div>

10. **`E32-10` (Angle `A05` Codec and Cloning Anti-Shortcut Audit)**: (1) On `Q-17`, frozen ASR posts `2.4%` WER on original audio and `3.9%` after a `1.0 kbps` causal codec; compute `dWER` via Eq. `(32-8)` and explain why `+1.5 pp` alone cannot clear launch. (2) Explain how `SIM-o`, `TTSDS2` (and the true meaning of its `0.67` figure), and Eq. `(32-9)` `ICR` close blind spots across `Q-18`–`Q-20`.

<div id="cap-32"></div>

- **System-Design Capstone `CAP-32` (Multimodal Speech Perception Evaluation Platform for Global Hybrid Work and Smart Cockpits)**: A global hardware and cloud vendor is launching a new speech front end and audio Thinker targeting three products: global multi-accent meeting minutes (EN, Mandarin, Cantonese, Wu, and code-switching), a 4-mic EV smart-cabin assistant, and an emotion-aware voice device. Using this chapter's `21` core benchmarks and `Q-01`–`Q-20` recipes, design a complete evaluation pipeline: (1) map each scenario to Track 1–2 benchmarks with strict `IHM / SDM / MDM` and single/multi-channel isolation; (2) architect a four-layer license firewall handling `CC BY-SA 4.0` (`AISHELL-4/5`) and `[Non-Commercial Red]` sets (`WenetSpeech`, `DIHARD III`, `Dynamic-SUPERB Phase-2`, `WSYue`) safely inside commercial evaluation isolation; (3) bind primary and anti-shortcut metrics (`Insertion Rate`, `B-WER / FBR`, `0.0 s`-collar `DER`, `cpCER / tcpWER`, $E_{\mathrm{ground}}$, `ICR`) to each scenario; and (4) define automated scheduling and alerting across `eval_bench.py`, `meeteval`, `versa`, and `UltraEval-Audio`. (Full reference design and rubric live in Vol.7 `ex32`.)

---

## Further Reading and Primary References

1. **Track 1 ASR, Long-Form, Dialects, Translation, and Hotword Benchmarks**: Srivastav, V. et al. (2025), *Open ASR Leaderboard* (`arXiv:2510.06961`); Del Rio, M. et al. (2022), *Earnings-22* (`arXiv:2203.15591`); Zhang, B. et al. (2022), *WenetSpeech* (`arXiv:2110.03370`); Conneau, A. et al. (2022), *FLEURS* (`arXiv:2205.12446`); Wang, C. et al. (2020), *CoVoST 2* (`arXiv:2007.10310`); Sanabria, R. et al. (2023), *EdAcc* (`arXiv:2303.18110`); *WenetSpeech-Wu-Bench* (`arXiv:2601.11027`) and *WSYue* (`arXiv:2509.03959`); *ContextASR-Bench* (`arXiv:2507.05727`).
2. **Track 1 Multi-Mic Meetings, Diarization, Speaker ID, AVSR, and Simultaneous Cases**: Ryant, N. et al. (2021), *DIHARD III* (`arXiv:2012.01477`); Fu, Y. et al. (2021), *AISHELL-4* (`arXiv:2104.03603`); *AISHELL-5* (`arXiv:2505.23036`); Vinnikov, A. et al. (2024), *NOTSOFAR-1* (`arXiv:2401.08887`); Cornell, S. et al. (2024), *CHiME-8 DASR* (`arXiv:2407.16447`); Yu, F. et al. (2022), *AliMeeting* (`arXiv:2110.07393`); Chung, J. S. et al. (2020), *VoxConverse* (`arXiv:2007.01216`); Fan, Y. et al. (2020), *CN-Celeb* (`arXiv:2012.12468`); Afouras, T. et al. (2018), *LRS3-TED AVSR* (`arXiv:1809.00496`); *SwitchLingua* (`arXiv:2506.00087`); *AfriSpeech-MultiBench* (`arXiv:2511.14255`); *LibriHeavy* (`arXiv:2309.08105`); *RealSI / Seed LiveInterpret 2.0* (`arXiv:2507.17527`); *Speech Accessibility Project* (`arXiv:2507.22047`).
3. **Track 2 General Audio Understanding, Paralinguistics, and Music QA**: Yang, Q. et al. (2024), *AIR-Bench* (`arXiv:2402.07729`); Ao, J. et al. (2024), *SD-Eval* (`arXiv:2406.13340`); Wang, B. et al. (2024), *AudioBench* (`arXiv:2406.16020`); Huang, C.-Y. et al. (2024), *Dynamic-SUPERB Phase-2* (`arXiv:2411.05361`); Wang, D. et al. (2025), *MMSU* (`arXiv:2506.04779`); Weck, B. et al. (2024), *MuChoMusic* (`arXiv:2408.01337`).
4. **Angles `A01` / `A05` Enhancement, Codecs, and Zero-Shot TTS Benchmarks**: *URGENT 2024–2026* (`arXiv:2601.13531`); Cosentino, J. et al. (2020), *LibriMix* (`arXiv:2005.11262`); Wu, H. et al. (2024), *Codec-SUPERB* (`arXiv:2402.13071`); Anastassiou, P. et al. (2024), *SEED-TTS-Eval* (`arXiv:2406.02430`); Du, Z. et al. (2025), *CV3-Eval / CosyVoice 3* (`arXiv:2505.17589`); Minixhofer, C. et al. (2025), *TTSDS2* (`arXiv:2506.19441`); *InstructTTSEval* (`arXiv:2506.16381`); *EmergentTTS-Eval* (`arXiv:2505.23009`); *Audiobox-Aesthetics* (`arXiv:2502.05139`).
