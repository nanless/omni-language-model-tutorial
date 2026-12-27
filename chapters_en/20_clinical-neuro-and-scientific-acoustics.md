# Chapter 20: Extension IV (Elective) — Clinical Pathology, Neural Speech & Scientific Acoustics

🌐 [简体中文](../chapters/20_clinical-neuro-and-scientific-acoustics.md) ｜ **English**

> **Volume II Positioning & Reading Guide**: This chapter belongs to **Volume II: Interdisciplinary Elective Topics**, an independent advanced module that does not block sequential reading of Volume I. Estimated deep-reading time is **35–50 minutes** (sources verified as of `2026-12-25`).
>
> - **General Mechanisms Consolidated into Volume I**: Two widely reusable engineering mechanisms—**stuttered silent-block adaptive hangover** and **within-class orthogonal device debiasing**—have been consolidated directly into Volume I [Chapter 9](09_full-duplex-dialogue.md) (full-duplex endpointing) and [Chapter 15](15_evaluation-benchmarks-selection.md) (evaluation and safety gates); Axis I (tonal languages and code-switching) moved forward to [Chapter 3 §3.3.4](03_neural-codecs-tokenizers.md#sec-3-3-4) and [Chapter 4 §4.2.5](04_asr-translation-speaker.md#sec-4-2-5). This chapter focuses on cross-disciplinary physical intuition, compact numerical checks, and research entry maps; §20.1, §20.2, and §20.3 stand independently and can be read in any order.
> - **Ecosystem & Commercial Offload**: Full milestone pillar tables across all three fields, commercial medical transcription APIs (e.g. ElevenLabs Scribe v3 Live Medical), and four-tier license audits live in the [Ecosystem & Compliance Atlas](../site_en/ecosystem.html#tab-repos) and [HB-06 §2.3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-2-3).
> - **Code, Audio & Interactive Labs**: Pure-NumPy kernels and listening clips keep the legacy prefix `ch19` (entry [`chapter19_experiments.py`](../codes/chapters/ch19/chapter19_experiments.py), audio [`generate_ch19_audio.py`](../codes/chapters/ch19/examples/generate_ch19_audio.py)). Chapter exercises and the unified CLI use `E20-01`–`E20-11`, paired with [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) and [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en).

A speech foundation model that scores near perfection in a quiet studio breaks rapidly when confronting radically different sound sources. When a speaker who stutters pauses tensely for 1 second mid-sentence, a default silence threshold cuts them off immediately. When a user with severe dysarthria takes 40 seconds to finish a sentence, a fixed 30-second encoder window slices off the tail. Feed a `16 kHz / 80-Mel` speech front-end wild birdsong or a spinning factory bearing, and high-frequency chirps fold into phantom bass notes while bearing fault sidebands smear together. Closing Volume II, this chapter maps four orthogonal domain-shift axes that break the "fluent healthy adult airborne speech" assumption—focusing on Axes II through IV:

| Domain-Shift Axis | Broken Classic Speech Assumption | Primary Home in This Book | Core Physical & Engineering Lever |
|---|---|---|---|
| **Axis I: Tonal & Code-Switching** | Non-tonal monolingual speech, fixed BPE | Moved to [Ch. 3 §3.3.4](03_neural-codecs-tokenizers.md#sec-3-3-4) / [Ch. 4 §4.2.5](04_asr-translation-speaker.md#sec-4-2-5) | Tone-preserving $f_0$ coding and code-switched BPE control |
| **Axis II: Accessibility & Clinical** | Fluent pace, `600 ms` silence = end, unbiased mics | **[§20.1](#sec-20-1)** (general mechanisms in Vol. I Ch. 9 / 15) | Syntax–SED adaptive hangover, VSA/FCR, device debiasing |
| **Axis III: Neural BCI & Articulatory** | Airborne pressure wave, full-utterance buffering | **[§20.2](#sec-20-2)** | `10 ms` microarrays, mental-password gates, SPARC smoothing |
| **Axis IV: Bioacoustics & Industrial** | Energy in `80 Hz–8 kHz`, stationary single mic | **[§20.3](#sec-20-3)** | `>= 32 kHz` anti-aliasing, `Perch 2.0`, BPFO envelope, dual-mic |

![Figure 138: Four orthogonal domain-shift axes breaking the inductive biases of clean adult speech tokenizers](../figures_en/fig138_concept_four_domain_shift_axes.png)

**Figure 138** summarizes the governing boundary of cross-domain audio AI: sample rate $f_s$, filterbank bandwidth, endpoint hangover, and transducer physics must match the underlying phenomenon. Once upstream preprocessing truncates, folds, or confounds the signal, no backend scale can reconstruct it.

### Core Symbol Reference

| Symbol | Meaning & Physical Intuition | First Seen |
|---|---|---|
| $T_{\mathrm{block}},\ T_{\mathrm{hang}}^{\mathrm{adapt}}$ | Stuttered silent-block duration and adaptive silence hangover (widening to `2,000 ms` mid-clause) | §20.1.2 |
| $\mathrm{VSA},\ \mathrm{FCR}$ | Three-vowel space area and formant centralization ratio (full collapse sends $\mathrm{VSA} \to 0,\ \mathrm{FCR} \to 2.0$) | §20.1.3 |
| $\rho_{\mathrm{conf}},\ \mathbf{P}_\perp$ | Clinical device-confound correlation and within-class orthogonal debiasing projector | §20.1.4 |
| $L_{\mathrm{stream}},\ \mathrm{RTF}_{\mathrm{causal}}$ | Incremental BCI first-sound latency and step-level real-time factor normalized by frame hop | §20.2.2 |
| $\mathbf{A},\ \mathbf{D}_2,\ \lambda_{\mathrm{kin}}$ | Forward articulatory-to-acoustic matrix, 2nd-order acceleration operator, and kinematic smoothness weight | §20.2.3 |
| $\Delta f(f),\ f_{\mathrm{alias}}$ | Local Mel-bin bandwidth (widening linearly with $700 + f$) and un-antialiased folded alias frequency | §20.3.1 |
| $\mathrm{BPFO},\ \alpha_c,\ \kappa_{\mathrm{ex}}$ | Bearing ball-pass frequency outer race, contact angle, and excess kurtosis (`0` for Gaussian noise) | §20.3.3 |
| $d_M^2,\ \Delta_{\mathrm{shift}},\ d_{\mathrm{adapt}}^2$ | Regularized Mahalanobis distance, quiet-axis shift inflation, and few-shot dual-center min distance | §20.3.4 |

---

<a name="sec-20-1"></a>

## 20.1 Axis II: Accessible Atypical Speech, Dysarthria & Clinical Debiasing

Even in standard English or Mandarin, speech deviating from fluent young adults—due to stuttering, Parkinson's disease, ALS, or stroke—triggers systematic failures in mainstream ASR and duplex agents. Extending further to cough and respiratory screening introduces a subtler trap: hardware-confounded shortcuts.

![Figure 20-ARCH-1: Four domain-shift closed loops across clinical health, articulatory inversion, 10 ms streaming BCI, and bio/industrial acoustics](../figures_en/svg/svg_arch_ch20_bci_sparc_bio_industrial.svg)

**Figure 20-ARCH-1** unifies clinical acoustics, articulatory inversion, neural BCIs, and scientific sensing around one design principle: match front-end bandwidth, endpointing, and debiasing gates to the physical sensor. The upper two rows cover human speech-production shifts—clinical pipelines apply syntax–SED adaptive hangover to prevent premature VAD cutoffs on stuttering while enforcing VSA/FCR metrics, device-orthogonal debiasing, and non-diagnostic compliance; articulatory coding exploits `5–15 Hz` tongue-lip inertia to invert `50 Hz / 14`-D SPARC tracks and compress them via Sylber 2.0 to `4.5 Hz / 54 bps`. The lower two rows move past airborne human speech: intracortical BCIs drive `10 ms` causal vocoders that retain pitch and singing alongside a `> 98%`-accurate mental-password privacy gate, whereas bioacoustics and factory monitoring pair `>= 32 kHz` anti-aliasing, full-rank `Perch 2.0` transfer, Hilbert envelope demodulation, and DCASE dual-center adaptation against quiet-axis inflation. Verify sample rate, endpoint window, device confounding, and ethical gating before every cross-domain deployment.

<a name="sec-20-1-1"></a>

### 20.1.1 Interaction Intuition: Exclusion by Fixed VAD & 30-Second Windows

Fluent conversational gaps average `~200 ms`, so voice agents typically set silence hangover at `500–800 ms`. Yet people who stutter routinely experience `1.0–2.0 s` laryngeal **silent blocks** before plosives: a `600 ms` threshold interrupts almost every mid-clause block, while syllable repetitions can push autoregressive ASR into repetition loops.

Dysarthria introduces two coupled shifts. First, limited tongue and jaw excursion pulls the three corner vowels `/a/, /i/, /u/` inward on the $(F_1, F_2)$ formant plane. Here $F_1$ tracks tongue height and jaw opening while $F_2$ tracks tongue front-back position, so the triangle area maps usable articulatory workspace. Second, slowed articulation stretches a `35`-word sentence from `15 s` to over `40 s` (`43.8 s` at `48 WPM`), colliding with Whisper's fixed `30 s` encoder window and truncating the final **`31.4%`** of words (`E20-02`).

<a name="sec-20-1-2"></a>

### 20.1.2 Core Eq. 1: Silent-Block Cutoff Probability & Syntax–SED Adaptive Hangover

Silent-block duration $T_{\mathrm{block}} > 0$ follows a right-skewed log-normal distribution $\ln T_{\mathrm{block}} \sim \mathcal{N}(\mu_{\ln}, \sigma_{\ln}^2)$ (e.g. $\mu_{\ln} = 6.75, \sigma_{\ln} = 0.45$, median `~854 ms`). Any fixed hangover $T_{\mathrm{hang}}$ incurs premature interruption probability:

$$
P\bigl(T_{\mathrm{block}} > T_{\mathrm{hang}}\bigr) = 1 - \Phi\!\left(\frac{\ln T_{\mathrm{hang}} - \mu_{\ln}}{\sigma_{\ln}}\right) = \frac{1}{2}\operatorname{erfc}\!\left(\frac{\ln T_{\mathrm{hang}} - \mu_{\ln}}{\sqrt{2}\,\sigma_{\ln}}\right) \tag{20-1}
$$

Here, $T_{\mathrm{block}}$ is silent-block duration, $T_{\mathrm{hang}}$ is fixed silence threshold, $\Phi(\cdot)$ is the standard normal CDF, $\operatorname{erfc}(\cdot)$ is the complementary error function, and $(\mu_{\ln}, \sigma_{\ln})$ parameterize log-duration. Widening hangover blindly to `2,000 ms` would make fluent turns sluggish. Consolidated into Volume I [Chapter 9](09_full-duplex-dialogue.md), adaptive endpointing combines streaming syntactic incompleteness $p_{\mathrm{cont}}(y_{1:t})$ with stuttering event detection (SED) confidence $s_{\mathrm{disf}}$ (`E20-01`):

$$
T_{\mathrm{hang}}^{\mathrm{adapt}} = T_{\mathrm{base}} + \Delta T_{\mathrm{max}}\cdot \operatorname{clip}\!\Bigl(p_{\mathrm{cont}}(y_{1:t})\bigl(1 + \alpha_{\mathrm{sed}}\,s_{\mathrm{disf}}\bigr),\; 0,\; 1\Bigr) \tag{20-2}
$$

In Eq. `(20-2)`, $T_{\mathrm{base}}$ denotes fluent baseline wait (`600 ms`), $\Delta T_{\mathrm{max}}$ is max extension (`1,400 ms`, capping at `2,000 ms`), and $\alpha_{\mathrm{sed}}$ is SED gain (`0.5`). At fluent sentence ends ($p_{\mathrm{cont}} \to 0$), wait snaps back to `600 ms`; mid-clause at $p_{\mathrm{cont}} = 0.90, s_{\mathrm{disf}} = 0.80$, the gate saturates at `2,000 ms`. Comparing four policies across `200` simulated blocks (`E20-01`):

| Silence Hangover Policy | Normalized Quantile $z$ | Theory Cutoff (Eq. 20-1) | Empirical Cutoff (`E20-01`, `200` blocks) |
|---|---:|---:|---:|
| Tight fixed `550 ms` | `-0.98` | **`83.6%`** | — (analytic reference) |
| Standard fixed `600 ms` | `-0.79` | **`78.4%`** | **`75.0%`** (`150 / 200`) |
| Relaxed fixed `1,500 ms` | `+1.25` | `10.5%` | `10.0%` (`20 / 200`) |
| **Adaptive gate (mean `1,989 ms`)** | `+1.88` | `3.0%` | **`4.5%`** (`9 / 200`, rescues `94.0%`) |

On fluent sentence ends ($p_{\mathrm{cont}} = 0.05, s_{\mathrm{disf}} = 0$), adaptive wait stays snappy at **`670 ms`**.

> **Failure Boundary**: A false positive in syntactic continuation $p_{\mathrm{cont}}$ adds at most $\Delta T_{\mathrm{max}} = 1.4\ \mathrm{s}$ to a fluent turn; an isolated SED false alarm adds roughly `0.47 s`.

<a name="sec-20-1-3"></a>

### 20.1.3 Core Eq. 2: Dysarthric Vowel Space Area (VSA) & Formant Centralization Ratio (FCR)

Given $(F_1, F_2)$ formant coordinates of corner vowels `/a/, /i/, /u/`, the 2-D shoelace formula yields **Vowel Space Area (VSA)**, while the vocal-tract-length-invariant **Formant Centralization Ratio (FCR)** quantifies articulatory collapse (`E20-02`):

$$
\mathrm{VSA} = \frac{1}{2}\Big|F_{1i}(F_{2a}-F_{2u}) + F_{1a}(F_{2u}-F_{2i}) + F_{1u}(F_{2i}-F_{2a})\Big|, \qquad \mathrm{FCR} = \frac{F_{2u} + F_{2a} + F_{1i} + F_{1u}}{F_{2i} + F_{1a}} \tag{20-3}
$$

Here, the FCR denominator holds the two extreme formant peaks ($F_2$ of `/i/` and $F_1$ of `/a/`) while the numerator holds the four lower coordinates. As weak muscles collapse toward neutral schwa `/ə/`, VSA approaches `0` while FCR climbs toward **`2.0`**—and uniform scaling across children and adults cancels out cleanly.

A round-number integer check warms up the geometry immediately. Take clean corner vowels `/a/ = (800, 1200) Hz`, `/i/ = (300, 2300) Hz`, and `/u/ = (300, 800) Hz`: because `/i/` and `/u/` share $F_1 = 300\ \mathrm{Hz}$ along a `1500 Hz` base and `/a/` rises `500 Hz` above it, base-times-height-over-two gives $\mathrm{VSA}_{\mathrm{int}} = \frac{1}{2} \times 1500 \times 500 = \mathbf{375{,}000\ \mathrm{Hz}^2}$ and $\mathrm{FCR} = (800 + 1200 + 300 + 300) / (2300 + 800) = 2600 / 3100 \approx \mathbf{0.839}$.

When dysarthria pulls all three vowels toward central schwa **`(500, 1400) Hz`**—say shrinking to `(580, 1360) / (460, 1520) / (460, 1280)` (`240 Hz` base, `120 Hz` height)—area plunges to **`14,400 Hz²`** (`96.2%` collapse). Full collapse onto `(500, 1400) Hz` zeros the area and drives $\mathrm{FCR} = (1400 + 1400 + 500 + 500) / (1400 + 500) = \mathbf{2.000}$.

Evaluating standard healthy adult reference coordinates directly:

- **VSA**: $\frac{1}{2}\lvert 270(1090-870) + 730(870-2290) + 300(2290-1090) \rvert = \frac{1}{2}\lvert 59{,}400 - 1{,}036{,}600 + 360{,}000 \rvert = \mathbf{308{,}600\ \mathrm{Hz}^2}$.
- **FCR**: $(870 + 1090 + 270 + 300) / (2290 + 730) = 2530 / 3020 \approx \mathbf{0.838}$.

| Articulatory State | Corner Vowels `/a/`, `/i/`, `/u/` (`Hz`) | VSA ($\mathrm{Hz}^2$) | Area Collapse | FCR |
|---|---|---:|---:|---:|
| **Healthy adult reference** | `(730, 1090)`, `(270, 2290)`, `(300, 870)` | **`308,600`** | `0.0%` | **`0.838`** |
| **Moderate dysarthria (`E20-02`)** | `(580, 1260)`, `(380, 1790)`, `(400, 1140)` | `59,700` | **`80.7%`** | `1.342` |
| **Severe dysarthria (Figure 20-SVG-1)** | `(560, 1280)`, `(390, 1760)`, `(410, 1160)` | **`46,200`** | **`85.0%`** | **`1.397`** |

![Figure 20-SVG-1: Sagittal vocal-tract anatomy and dysarthric vowel-space triangle (VSA) collapse toward central schwa](../figures_en/svg/svg_ch20_vocal_tract_vsa.svg)

**Figure 20-SVG-1** ties anatomy to acoustics directly: tongue elevation governs $F_1$ and front-back reach governs $F_2$, so dysarthria shrinks the triangle radially toward `/ə/` until vowel decision boundaries collide.

Supporting atypical speakers in production requires three concrete upgrades beyond scaling pretraining. First, drop hard `30 s` audio window truncation in favor of streaming or unbounded chunking. Second, report semantic intent retention (`SemScore`) alongside WER so intelligible non-standard phrasing is not scored as total failure. Third, expose lightweight per-speaker LoRA personalization, as dozens of personal utterances often close most of the formant-collapse gap. When breathiness or aphonia causes LPC trackers to lock onto harmonics, pair automatic metrics with human transcription review.

<a name="sec-20-1-4"></a>

### 20.1.4 Clinical Confounding, Exact ROC-AUC Audits & Listening Lab

Clinical acoustic screening suffers chronically from **device and hospital confounding** (general audit workflow consolidated in Volume I [Chapter 15](15_evaluation-benchmarks-selection.md)). Whenever disease label $y \in \{0, 1\}$ correlates with microphone label $d \in \{0, 1\}$ at rate $\rho_{\mathrm{conf}} > 0.5$ and hardware shift $\delta_{\mathrm{dev}}$ dwarfs subtle pathology $\delta_{\mathrm{bio}}$, classifiers learn "detect the clinic's phone" instead of the disease. Exact Mann–Whitney ROC-AUC for score $s(\mathbf{x})$ over $N_+$ positives and $N_-$ negatives is:

$$
\mathrm{AUC}(s;\, y) = \frac{1}{N_+ N_-}\sum_{i:\,y_i=1}\sum_{j:\,y_j=0}\Bigl(\mathbb{I}\bigl[s(\mathbf{x}_i) > s(\mathbf{x}_j)\bigr] + \frac{1}{2}\mathbb{I}\bigl[s(\mathbf{x}_i) = s(\mathbf{x}_j)\bigr]\Bigr) \tag{20-4}
$$

Here, $s(\mathbf{x}_i)$ is the scalar prediction score and $\mathbb{I}[\cdot]$ is the indicator function. With 2 positives scoring `[0.9, 0.5]` and 2 negatives scoring `[0.7, 0.2]`, 3 of 4 pairs rank properly and `(0.5, 0.7)` swaps, giving exact $\mathrm{AUC} = 3/4 = \mathbf{0.75}$. A pure device shortcut $s = d$ scores expected AUC $\rho_{\mathrm{conf}}$ (`0.90`) on confounded data, falls to chance (`0.50`) on balanced devices, and flips to `0.10` at a new hospital with reversed hardware.

To remove device bias without erasing pathology, **never subtract global device means across mixed classes**. In a 2-D toy space with pathology $\boldsymbol{\delta}_{\mathrm{bio}} = [1, 0]^\top$ and device $\boldsymbol{\delta}_{\mathrm{dev}} = [0, 3]^\top$ under `90%` confounding, global subtraction tilts `14.9°` to $[0.8, 3.0]^\top$, scrubbing real pathology while leaving device leakage behind. Instead, compute the device axis **within each disease class**, average, and project orthogonally (`E20-03`):

$$
\mathbf{v}_{\mathrm{within}} = \frac{1}{2}\sum_{c \in \{0, 1\}}\bigl(\boldsymbol{\mu}_{d=1,y=c} - \boldsymbol{\mu}_{d=0,y=c}\bigr), \qquad \hat{\mathbf{u}}_{\mathrm{dev}} = \frac{\mathbf{v}_{\mathrm{within}}}{\|\mathbf{v}_{\mathrm{within}}\|_2}, \qquad \tilde{\mathbf{x}} = \mathbf{P}_\perp \mathbf{x} = \mathbf{x} - \bigl(\hat{\mathbf{u}}_{\mathrm{dev}}^\top \mathbf{x}\bigr)\hat{\mathbf{u}}_{\mathrm{dev}} \tag{20-5}
$$

In Eq. `(20-5)`, $\boldsymbol{\mu}_{d,y}$ denotes the subgroup mean for device $d$ and label $y$, $\hat{\mathbf{u}}_{\mathrm{dev}}$ is the pure unit device vector, and $\mathbf{P}_\perp$ projects features orthogonally to remove device variation. In `E20-03` ($\rho_{\mathrm{conf}} = 0.90, \delta_{\mathrm{dev}} = 3.2, \delta_{\mathrm{bio}} = 0.55$), a naive classifier scores an inflated **`0.865`** on confounded data (`0.985` device leakage) before collapsing to `0.479` (balanced) and `0.107` (reversed hospital). Applying Eq. `(20-5)` knocks device leakage down to `0.576` and restores both out-of-site AUCs above chance (`0.588 / 0.556`).

![Figure 81: Stuttered silent blocks triggering premature fixed-VAD cutoffs versus adaptive hangover rescue alongside clinical device-confounded AUC collapse and orthogonal debiasing](../figures_en/fig81_ch18_stutter_vad_and_clinical_confound.png)

**Figure 81** pairs both rescue curves: adaptive hangover slices stutter cutoffs from `> 75%` down to `4.5%` on the left, while within-class orthogonal projection stops cross-hospital collapse (`0.865 -> 0.107`) on the right.

Run a three-step clinical debiasing audit before trusting any health-audio benchmark (full evaluation contract in Volume I [Chapter 15](15_evaluation-benchmarks-selection.md)):

| Clinical Audit Step | Concrete Verification Action | Pass Criterion |
|---|---|---|
| **1. Triple-Isolation Split** | Enforce strict disjoint splits by speaker, microphone model, and clinic site | Zero shared patients or recording sites across train/test |
| **2. Device-Leakage Probe** | Freeze embeddings and train a linear probe to predict *device/site* instead of disease | Post-debiasing device AUC drops cleanly toward `0.50` |
| **3. Non-Audio Baseline** | Train a tabular baseline on age, sex, and self-reported symptoms on the same cohort | Audio model delivers reproducible incremental gain |

> **Listen & Verify 20-A `[Real-Source Derived + Mechanism Synthesis]`: Accessibility & Respiratory Probes (lower volume first)**
>
> This chapter and `E20-04 / E20-10` use **excess kurtosis** $\kappa_{\mathrm{ex}} = \kappa_{\mathrm{raw}} - 3$ (`0` for Gaussian noise, distinct from Ch. 19's raw kurtosis `3.0`). Across the chapter's full 10-clip `ch19` audio suite (`8 real-source-derived + only 2 synthetic cough/wheeze` clips), the first two clips below derive from real human speech (shared gain `1.095`), while dry cough and wheeze are pure-NumPy non-clinical mechanism syntheses (shared gain `0.917`):
>
> | Audio Clip (`16 kHz` Mono) | Provenance & Tier | RMS / Peak (dBFS) | Audible & Quantitative Diagnosis |
> |---|---|---:|---|
> | [`ch19_stutter_block_prolong.wav`](../codes/chapters/ch19/audio/ch19_stutter_block_prolong.wav) | Derived from real `zh_male_clean.wav` | `-19.3` / `-1.4` | `1.25 s` silent block (`0.46–1.71 s`) followed by `0.80 s` prolongation |
> | [`ch19_dysarthric_slurred.wav`](../codes/chapters/ch19/audio/ch19_dysarthric_slurred.wav) | Derived from real `en_calm_slow.wav` | `-22.9` / `-2.5` | `1.55×` slowed rate, centralized formants, breathy tremor |
> | [`ch19_respiratory_dry_cough.wav`](../codes/chapters/ch19/audio/ch19_respiratory_dry_cough.wav) | Mechanism synth · non-clinical | `-23.9` / `-1.4` | Three sharp dry coughs: $\kappa_{\mathrm{ex}} = \mathbf{33.3}$, crest factor `13.3` |
> | [`ch19_respiratory_wheeze.wav`](../codes/chapters/ch19/audio/ch19_respiratory_wheeze.wav) | Mechanism synth · non-clinical | `-19.7` / `-11.9` | Continuous `~450 Hz` narrowband wheeze: $\kappa_{\mathrm{ex}} = \mathbf{-0.45}$, peak-to-median `75.7 dB` |

<a name="sec-20-1-5"></a>

### 20.1.5 Research Entry Map & Non-Diagnostic Compliance Red Line

Newcomers can enter accessibility and health acoustics along two open tracks. Full milestone pillars, commercial medical APIs, and four-tier licenses live in the [Ecosystem & Compliance Atlas](../site_en/ecosystem.html#tab-repos) and [HB-06 §2.3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-2-3):

- **Accessible Speech Track**: Start with `SEP-28k / TORGO / UASpeech`, then study **Project Euphonia** (`2409.09190`) and the **UIUC Speech Accessibility Project** (`2507.22047`), which spans stuttering and diverse etiologies while pairing WER with semantic `SemScore`.
- **Clinical Respiratory & Voice Track**: Benchmark against **Google HeAR** (`2403.02522`, HAI-DEF gated weights), **OPERA / RespLLM** (multi-source respiratory embeddings and symptom fusion), and **Bridge2AI-Voice / MARVEL** (operating on derived acoustic features to limit raw-voice privacy exposure).

> **Non-Diagnostic & Confounding Red Line (Coppock et al. 2024)**: [Coppock et al. (2024)](https://www.nature.com/articles/s42256-023-00773-8) audited `67,842` UK participants and found that matching age, sex, and self-reported symptoms wiped out audio screening gains over simple symptom questionnaires. Always enforce **speaker/device/site triple splits** against non-audio baselines. All simulations here are strictly educational—not medical diagnostics; clinical products must evaluate FDA PCCP SaMD classification and biometric health compliance (HIPAA / GDPR Article 9).

---

<a name="sec-20-2"></a>

## 20.2 `[★★ Advanced Elective]` Axis III: Neural BCI Instant Speech & Articulatory Coding

> **Scope Boundary**: This section examines neural speech and articulatory inversion strictly from signal-processing, causal-latency, and physical-representation perspectives—not neurosurgical protocols or medical device regulation.

<a name="sec-20-2-1"></a>

### 20.2.1 Sensor Physics: `10 ms` Instant Synthesis & Mental-Password Gates

To grasp the SNR gap across brain-computer interfaces (BCIs), imagine eavesdropping on a busy conference room. Ordinary **scalp EEG** stands in the hallway outside a thick concrete wall (the skull), hearing only blurred hum. Closer in, **subdural ECoG** presses a stethoscope against the door, catching macroscopic regional dynamics. Finally, **intracortical microelectrode arrays** place hundreds of tiny microphones inside the room next to individual speakers, unlocking single-neuron spike precision.

![Figure 20-SVG-2: Human cortical areas 6v, 4, and 55b alongside five BCI sensor classes and real-time speech decoding milestones](../figures_en/svg/svg_ch20_bci_cortex_sensors.svg)

**Figure 20-SVG-2** maps cortical anatomy straight onto two clinical breakthroughs: left ventral premotor area `6v` (phoneme gestures), primary motor cortex `4` (lips/tongue), and laryngeal prosody area `55b` (pitch), ranked across `EEG / MEG / fMRI / ECoG / Utah microarrays`.

Building on large-vocabulary `125,000`-word baselines (Willett, Metzger, and Card et al., achieving `2.5%–3.7%` free-speech WER), two landmarks on the right of Figure 20-SVG-2 broke the word-latency and mental-privacy barriers:

- **Instantaneous Prosodic Voice Synthesis (UC Davis, `Wairagkar et al.`, *Nature*)**: Using `256` intracortical microelectrodes in an `n = 1` ALS participant, the decoder bypassed text completely to drive a neural vocoder causally every **`10 ms`**, enabling real-time rising questions, lexical stress, and three-note singing.
- **Inner Speech Decoding & Mental-Password Gating (Stanford, `Kunz et al.`, *Cell*)**: Across `n = 4` participants, the system decoded imagined inner speech over a large vocabulary while introducing a **mental-password unlock gate (`> 98%` accuracy)**—keeping private thoughts locked until the user silently thinks an unlock phrase.

Full clinical tables comparing high-density subdural `ECoG` (UCSF `Littlejohn et al.`, `80 ms` incremental personalized synthesis) and non-invasive `MEG / EEG / sEMG` live in the [Ecosystem & Compliance Atlas](../site_en/ecosystem.html#tab-repos) and [HB-06 §2.3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-2-3).

<a name="sec-20-2-2"></a>

### 20.2.2 Causal Streaming BCI Latency & Pipeline Real-Time Constraints

Let neural capture hop be $T_{\mathrm{inc}}$, per-step encoder, transducer, vocoder, and playback-buffer latencies be $T_{\mathrm{enc}}, T_{\mathrm{dec}}, T_{\mathrm{voc}}, T_{\mathrm{buf}}$, and full utterance length be $D_{\mathrm{utt}}$. Streaming and utterance-batch first-sound latencies are (`E20-05`):

$$
L_{\mathrm{stream}} = T_{\mathrm{inc}} + T_{\mathrm{enc}} + T_{\mathrm{dec}} + T_{\mathrm{voc}} + T_{\mathrm{buf}}, \qquad L_{\mathrm{utt}} = D_{\mathrm{utt}} + T_{\mathrm{enc}} + T_{\mathrm{dec}} + T_{\mathrm{voc}} + T_{\mathrm{buf}} \tag{20-6}
$$

Here, $L_{\mathrm{stream}}$ and $L_{\mathrm{utt}}$ are streaming and offline first-sound latencies (`ms`). To prevent unbounded queue growth, check step-level real-time factor normalized by capture hop $T_{\mathrm{inc}}$:

$$
\mathrm{RTF}_{\mathrm{causal}} = \frac{T_{\mathrm{enc}} + T_{\mathrm{dec}} + T_{\mathrm{voc}}}{T_{\mathrm{inc}}} \tag{20-7}
$$

In Eq. `(20-7)`, $T_{\mathrm{enc}}, T_{\mathrm{dec}}, T_{\mathrm{voc}}$ denote per-step compute times. In `E20-05` (fixed backend $28 + 22 + 45 + 35 = 130\ \mathrm{ms}$), a `3,500 ms` offline batch stalls for **`3,630 ms`**, a `500 ms` window drops to `630 ms`, and `80 ms` causal ECoG hits **`210 ms`** (**`17.3×`** faster, well under `1,000 ms` dialogue limits). Although serial $\mathrm{RTF}_{\mathrm{causal}} = 95 / 80 = 1.19 > 1$, three-stage pipelining (like prep, chop, and cook running concurrently) stays backlog-free because the slowest stage (`45 ms`) beats `80 ms`. Shrinking hop to `40 ms` with a `45 ms` vocoder, however, builds `5 ms` of backlog every step and destabilizes. Intracortical `10 ms` synthesis breaks past ECoG's `80 ms` high-gamma (`70–150 Hz`) window floor, closing the auditory self-monitoring loop needed for live singing.

Notice how three latency scales govern three distinct feedback loops: Chapter 18's `5 ms` hearing-aid wall prevents ear-canal comb filtering; `210 ms` streaming ECoG sustains conversational turn-taking (`< 1,000 ms`); and `10 ms` microarrays restore real-time pitch self-correction.

<a name="sec-20-2-3"></a>

### 20.2.3 Core Eq. 3: SPARC Smooth Articulatory Inversion & Sylber 2.0 Compression

Muscle inertia naturally bandlimits human tongue, lip, jaw, and glottal motion to **`5–15 Hz`**. **SPARC** (`2406.12998`) exploits this to invert speech into `50 Hz`, `14`-D physical articulatory and source trajectories, which **Sylber / Sylber 2.0** (`2410.07168`, `2601.22306`) compress **`11.1×`** further along syllable boundaries to `4.5 Hz` (**`54 bps`**).

Because different tongue shapes can yield similar formants, the forward vocal-tract matrix $\mathbf{A}$ is **ill-conditioned** (`E20-06` minimum singular value `0.06`, amplifying tiny acoustic noise `16.7×` into violent tongue jitter with unregularized RMSE `0.759`). Adding a 2nd-order discrete acceleration penalty suppresses high-frequency noise quartically ($\propto \omega_k^4$) while passing smooth syllable motion untouched:

$$
\mathcal{L}_{\mathrm{AAI}}(\mathbf{U}) = \sum_{t=1}^{T}\big\|\mathbf{A}\mathbf{u}_t - \mathbf{y}_t\big\|_2^2 + \lambda_{\mathrm{kin}}\sum_{t=2}^{T-1}\big\|\mathbf{u}_{t+1} - 2\mathbf{u}_t + \mathbf{u}_{t-1}\big\|_2^2 = \big\|\mathbf{U}\mathbf{A}^\top - \mathbf{Y}\big\|_F^2 + \lambda_{\mathrm{kin}}\big\|\mathbf{D}_2\mathbf{U}\big\|_F^2 \tag{20-8}
$$

Here, $\mathbf{U} \in \mathbb{R}^{T \times M}$ is the articulatory trajectory matrix, $\mathbf{Y} \in \mathbb{R}^{T \times D}$ holds noisy acoustic frames, $\mathbf{D}_2$ is the 2nd-difference acceleration operator, and $\lambda_{\mathrm{kin}} \ge 0$ balances smoothness (temporal eigendecomposition decouples the matrix system into $T$ small independent solves; see `E20-06`).

Picking $\lambda_{\mathrm{kin}}$ has a clean physical sweet spot: constant positions and linear glides lie in the null space of $\mathbf{D}_2$ with zero penalty, `2–4.5 Hz` syllables pay almost nothing, and `> 15 Hz` ill-conditioned jitter is crushed by $\omega_k^4$. In `E20-06`, raising $\lambda_{\mathrm{kin}}$ from `0` to `0.35` slashes inversion RMSE **`2.88×`** from `0.759` down to **`0.264`**; pushing $\lambda_{\mathrm{kin}}$ too high over-flattens fast consonant transitions.

![Figure 139: Overview bridging neural silent speech (ECoG/sEMG) and SPARC/Sylber articulatory coding to wideband bioacoustic and industrial domain shifts](../figures_en/fig139_concept_neuro_sparc_bioacoustics.png)

**Figure 139** links §20.2 to §20.3: on the left, SPARC/Sylber kinematic compression and `80 ms / 10 ms` BCI latencies; on the right, breaking out of the `0–8 kHz` human speech gate into ecological and industrial acoustics.

<a name="sec-20-2-4"></a>

### 20.2.4 Neural BCI Research Entry Map & Failure Boundaries

Full sensor specs and cross-subject benchmarks live in the [Ecosystem & Compliance Atlas](../site_en/ecosystem.html#tab-repos). The table below summarizes the key trade-offs across four entry paths:

| Sensing / Coding Track | Carrier / Paradigm | Typical Latency & Vocabulary | Primary Research Bottleneck |
|---|---|---|---|
| **Intracortical Microarrays** | Utah array (`256` ch) | **`10 ms`** causal vocoder / `125k` vocab | Neurosurgery required; day-to-day neuron drift limits generalization beyond `n = 1` calibration |
| **Subdural ECoG** | High-density cortical grid | **`80 ms`** hop (`~210 ms` first sound) | High-gamma envelope window bounds latency, though stable across `61`-day pauses |
| **Non-Invasive MEG / EEG / sEMG** | External sensors | Offline or restricted phrases (typing MEG CER `~32%`, EEG `~67%`) | Skull low-pass attenuation; sEMG shifts with electrode placement and sweat |
| **Articulatory Coding** | SPARC (`50 Hz`) / Sylber 2.0 (`4.5 Hz`) | Ultra-low `54 bps` editable vocal-tract codes | Human-vocal-tract specific; cannot encode wideband SFX or polyphonic music faithfully |

Algorithm labs without clinical hardware can start immediately with open-source **SPARC / Sylber 2.0** and public **sEMG / MEG** datasets to master kinematic smoothing and streaming latency budgets before moving to invasive decoding and privacy-gate research.

---

<a name="sec-20-3"></a>

## 20.3 `[★★ Advanced Elective]` Axis IV: Wideband Bioacoustics & Bearing Fault Detection

Beyond the human vocal tract, passive bioacoustics and industrial anomaly detection share the same spectrogram-transformer primitives—once we dismantle the `16 kHz / 80-Mel` narrowband speech cage.

<a name="sec-20-3-1"></a>

### 20.3.1 Mel High-Frequency Broadening & Nyquist Aliasing

Songbird frequency sweeps fill `3–12 kHz`, odontocetes and bats reach `20–100 kHz`, and rolling-element bearing spalls strike `50–300 Hz` impacts that ring `2–10 kHz` housing resonances. Differentiating the HTK Mel scale gives local bin bandwidth $\Delta f(f)$ and the folded alias frequency $f_{\mathrm{alias}}$ produced by un-antialiased subsampling (`E20-08`):

$$
\begin{aligned}
\Delta f(f) &= \left(\frac{\mathrm{d}m}{\mathrm{d}f}\right)^{-1}\Delta m = \frac{\ln 10}{2595}\bigl(700 + f\bigr)\,\Delta m, \\
f_{\mathrm{alias}}(f;\,f_s) &= \left|f - f_s\,\operatorname{round}\!\left(\frac{f}{f_s}\right)\right| \in \left[0,\; \frac{f_s}{2}\right]
\end{aligned} \tag{20-11}
$$

In Eq. `(20-11)`, $\Delta m$ denotes Mel-bin spacing (`~35.1 mel` for `80`-bin speech). Contrasting narrowband speech front-ends against wideband scientific front-ends exposes the trap:

| Acoustic Phenomenon | Physical Frequency $f$ | Speech Front-End (`16 kHz / 80-Mel`) | Wideband Front-End (`>= 32 kHz / 256-Mel`) |
|---|---|---|---|
| **Voice pitch / low formants** | `300 Hz` | `31.1 Hz` bin width; crisp harmonics | Even finer low-band resolution |
| **Bird chirps / bearing sidebands** | `6,000 Hz` | Widens **`6.70×`** to **`208.4 Hz`**, smearing `107 Hz` sidebands | Tight **`82.7 Hz`** width preserves sidebands |
| **Unfiltered downsampling alias** | `6.2 kHz` (`8 kHz` rate) / `45 kHz` (`16 kHz` rate) | Folds into phantom **`1,800 Hz`** sweep / **`3,000 Hz`** fricative | Satisfies $f < f_s / 2$ with zero aliasing |

Sampling acts like an accordion: every crossing of $f_s / 2$ mirrors frequencies back into baseband, and without an analog anti-aliasing low-pass filter, folded ghosts fuse irreversibly with real signals.

![Figure 82: Comparison of 80 ms causal streaming ECoG onset latency against offline batching and 8 kHz Nyquist aliasing foldback of high-frequency birdsong](../figures_en/fig82_ch18_neuro_bio_domain_shift.png)

**Figure 82** pairs both physical walls: offline vs. `80 ms` ECoG vs. `10 ms` microarray onset latency on the left, and `32 kHz` birdsong (`4.2–6.2 kHz`) mirroring across `4 kHz` into `1.8–3.8 kHz` phantom echoes under unfiltered `8 kHz` capture on the right.

<a name="sec-20-3-2"></a>

### 20.3.2 Bioacoustic Intuition: The Perch 2.0 "Bittern Lesson"

Bioacoustics has shifted from single-species detectors to cross-taxa foundation models. Google's **`Perch 2.0`** (`2508.04665`, `2512.03219`), trained with fine-grained supervision and self-distillation across `14,597` terrestrial species, established the **"Bittern Lesson"**: forcing a network to distinguish thousands of subtle terrestrial vocalizations opens a full-rank acoustic feature space that transfers far better to unseen marine cetaceans than coarse models.

Evaluating effective rank $r_{\mathrm{eff}} = (\sum_j \sigma_j^2)^2 / \sum_j \sigma_j^4$ over singular values $\sigma_j$ confirms why (`E20-09`):

- **Fine-grained full-rank embeddings**: `16` equal singular values give $r_{\mathrm{eff}} = 16^2 / 16 = \mathbf{16.0}$, achieving **`98.7%`** `5-shot` accuracy (`148 / 150`) on unseen marine classes.
- **Coarse collapsed embeddings**: two active axes (`1.0`) and 14 shrunken axes (`0.08`) collapse effective rank to **`2.18`**, sinking unseen marine `5-shot` transfer to **`55.3%`** (`83 / 150`, a `43.3 pp` drop).

Full specs and licenses for `DolphinGemma` (`400M` marine research assistant for spotted-dolphin whistles and burst pulses—not a "human-dolphin translator"), `animal2vec`, `BirdMAE / BirdSet`, `AVEX`, and `NatureLM-audio / BEANS-Next` live in the [Ecosystem & Compliance Atlas (Repos)](../site_en/ecosystem.html#tab-repos) and [HB-06 §2.3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-2-3).

<a name="sec-20-3-3"></a>

### 20.3.3 Core Eq. 4: Bearing Outer-Race Fault Frequency (BPFO) & Hilbert Envelope

Picture an early bearing outer-race spall as an **AM radio transmitter**. Each ball rolling across the pit strikes a `3.4 kHz` metal bell: high-frequency housing resonance is the carrier, and the steady strike cadence is the low-frequency amplitude envelope. Because raw low-frequency FFT gets buried under shaft harmonics and floor noise, classic diagnostics apply a three-step demodulation chain. First, band-pass (`2–6.5 kHz`) to isolate the ringing carrier $x_{\mathrm{bp}}[n] \approx A(t)\cos(\omega_c t)$. Second, form the analytic signal $z_a[n] = x_{\mathrm{bp}}[n] + \mathrm{j}\mathcal{H}\{x_{\mathrm{bp}}\}[n]$ via the Hilbert transform and take modulus $\lvert z_a[n] \rvert = A(t)$ to strip the carrier. Third, remove DC and FFT the envelope to expose sharp `1× / 2×` fault lines.

From pure rolling kinematics (cage frequency times ball count $N_b$ with contact angle $\alpha_c$), the **Ball Pass Frequency Outer Race (BPFO)** is:

$$
\mathrm{BPFO} = \frac{N_b}{2}\,f_{\mathrm{shaft}}\left(1 - \frac{d_b}{D_p}\cos\alpha_c\right) \tag{20-12}
$$

Here, $N_b$ is the number of rolling balls, $f_{\mathrm{shaft}} = \mathrm{RPM}/60$ is shaft rotation frequency, $d_b$ and $D_p$ are ball and pitch diameters, and $\alpha_c$ is contact angle. Plugging in typical deep-groove bearing specs—$N_b = 9$, $f_{\mathrm{shaft}} = 30.0\ \mathrm{Hz}$ (`1,800 RPM`), $d_b = 8.2\ \mathrm{mm}$, $D_p = 40.0\ \mathrm{mm}$, $\alpha_c = 0^\circ$—gives theoretical $\mathrm{BPFO} = 4.5 \times 30.0 \times (1 - 0.205) = \mathbf{107.3\ \mathrm{Hz}}$. In `E20-10`, Hilbert demodulation across `2–6.5 kHz` boosts `1× BPFO` SNR from `6.5 dB` (healthy) to **`38.6 dB`** (faulty), lifting excess kurtosis $\kappa_{\mathrm{ex}}$ from `-0.49` to `+1.14`.

Real vibration measurements from the Case Western Reserve University dataset (CWRU SKF 6205, `1,796 RPM`) match closely: healthy baseline `97.mat` runs smoothly ($\kappa_{\mathrm{raw}} = \mathbf{2.79}$, RMS `0.073 g`), whereas `0.007 in` outer-race spall `135.mat` jumps `17.3×` in RMS (`1.26 g`), spikes kurtosis to **`6.73`**, and peaks at **`107.8 Hz`**—matching theory `107.3 Hz` cleanly. Under light-load slip or variable RPM, fixed-frequency peaks smear and require angular order tracking or learned detectors.

![Figure 20-SVG-3: Rolling-element bearing outer-race spall geometry (SKF 6205 BPFO) and three-stage Hilbert envelope demodulation chain](../figures_en/svg/svg_ch20_bearing_bpfo_envelope.svg)

**Figure 20-SVG-3** diagrams the SKF 6205 bearing alongside the `band-pass -> Hilbert envelope -> envelope FFT` chain: red `135.mat` rings sharply at `107.8 Hz` and its `2× / 3×` harmonics while green healthy `97.mat` stays flat.

#### Case-12: Dual-Track Walkthrough of CWRU Bearing Hilbert Envelope Demodulation & Clinical Stutter Hangover

Why does taking the modulus of the analytic signal strip away a high-frequency metallic carrier in one step? Recall the trigonometric identity $\cos^2(\omega_c t) + \sin^2(\omega_c t) = 1$: writing the band-passed housing resonance as $x_{\mathrm{bp}}(t) = A(t)\cos(\omega_c t)$, the Hilbert transform phase-shifts the cosine by $90^\circ$ into $A(t)\sin(\omega_c t)$, so taking the Euclidean magnitude yields $\sqrt{A^2(t)[\cos^2(\omega_c t) + \sin^2(\omega_c t)]} = \lvert A(t) \rvert$—canceling $\omega_c$ cleanly and exposing the `107.3 Hz` impact envelope $A(t)$. Using CWRU SKF 6205 specs (`1,796 RPM`, $f_{\mathrm{shaft}} = 1796/60 = 29.93\ \mathrm{Hz}$, `9` balls, $d_b / D_p \approx 0.2034$, giving theoretical $\mathrm{BPFO} \approx \mathbf{107.3\ \mathrm{Hz}}$ via Eq. 20-12), the table below traces industrial bearing diagnostics alongside clinical stutter hangover:

| Walkthrough Stage | Track A · Industrial Bearing Fault (CWRU `1,796 RPM` / 9 Balls) | Track B · Clinical Stutter Silent-Block Hangover (Eq. 20-2) |
|---|---|---|
| **Stage 1 · Raw Input** | Faulty `135.mat` hits `1.26 g` RMS (vs. `0.073 g` healthy `97.mat`); raw low-band FFT is buried under shaft harmonics | `0.00–0.46 s` clause onset; streaming syntax flags sentence incomplete ($p_{\mathrm{cont}} = 0.90$) |
| **Stage 2 · Preset Failure** | `16 kHz / 80-Mel` widens `6.7×` at `6 kHz`, smearing `107.3 Hz` modulation sidebands | `0.46–1.71 s` (`1.25 s`) silent block triggers premature `600 ms` fixed-VAD barge-in at `1.06 s` |
| **Stage 3 · Physics Fix** | `2–6.5 kHz` band-pass isolates carrier; Hilbert modulus strips $\omega_c$ via $\cos^2 + \sin^2 = 1$ | Syntax incompleteness plus SED score widens hangover to **`2,000 ms`** via Eq. `(20-2)` |
| **Stage 4 · Verification** | Zero-mean envelope FFT locks onto **`107.8 Hz`** (matching `107.3 Hz`); `1× BPFO` SNR jumps `8.0 -> 52.0 dB` (CWRU real-recording basis; `E20-10` synthetic probe yields `6.5 -> 38.6 dB`) | Preserves `1.71–2.51 s` prolongation and completion; drops cleanly back to `670 ms` at $p_{\mathrm{cont}} = 0.05$ |

Nine bundled WAV clips let you verify both domain shifts and wideband bioacoustics directly by ear: compare real and derived bearing captures in [`ind_machine_healthy_real.wav`](../assets/audio/real_voice/downloaded/ind_machine_healthy_real.wav), [`ind_machine_fault_real.wav`](../assets/audio/real_voice/downloaded/ind_machine_fault_real.wav), [`ch19_bearing_healthy.wav`](../codes/chapters/ch19/audio/ch19_bearing_healthy.wav), and [`ch19_bearing_fault_bpfo.wav`](../codes/chapters/ch19/audio/ch19_bearing_fault_bpfo.wav); check wideband nightingale chirps in [`bio_birdsong_real.wav`](../assets/audio/real_voice/downloaded/bio_birdsong_real.wav); and audition accessibility and respiratory probes in [`ch19_stutter_block_prolong.wav`](../codes/chapters/ch19/audio/ch19_stutter_block_prolong.wav), [`ch19_dysarthric_slurred.wav`](../codes/chapters/ch19/audio/ch19_dysarthric_slurred.wav), [`ch19_respiratory_dry_cough.wav`](../codes/chapters/ch19/audio/ch19_respiratory_dry_cough.wav), and [`ch19_respiratory_wheeze.wav`](../codes/chapters/ch19/audio/ch19_respiratory_wheeze.wav).

<a name="sec-20-3-4"></a>

### 20.3.4 DCASE Task 2 Regime-Shift Inflation, Dual-Center Adaptation & Dual-Mic Suppression

Factories rarely collect faulty audio before breakdown, so **DCASE Task 2** trains unsupervised anomalous sound detection (UASD) strictly on normal audio, scoring foundation-model embeddings $\mathbf{z} \in \mathbb{R}^D$ via regularized Mahalanobis distance $d_M^2$ or PCA reconstruction error $e_{\mathrm{AE}}$ (evaluated by low-false-alarm partial AUC $\mathrm{pAUC}_{0.1}$ over $\mathrm{FPR} \in [0, 0.1]$):

$$
d_M^2(\mathbf{z};\,\boldsymbol{\mu}_{\mathrm{src}}, \boldsymbol{\Sigma}_{\mathrm{src}}) = (\mathbf{z} - \boldsymbol{\mu}_{\mathrm{src}})^\top \bigl(\boldsymbol{\Sigma}_{\mathrm{src}} + \varepsilon \mathbf{I}\bigr)^{-1} (\mathbf{z} - \boldsymbol{\mu}_{\mathrm{src}}), \qquad e_{\mathrm{AE}}(\mathbf{z}) = \big\|(\mathbf{I} - \mathbf{V}_r\mathbf{V}_r^\top)(\mathbf{z} - \boldsymbol{\mu}_{\mathrm{src}})\big\|_2^2 \tag{20-13}
$$

Here, $\boldsymbol{\mu}_{\mathrm{src}}, \boldsymbol{\Sigma}_{\mathrm{src}}$ are source-domain normal mean and covariance, $\varepsilon > 0$ regularizes inversion, and $\mathbf{V}_r$ spans the top-$r$ principal subspace. Mahalanobis whitening rescales every axis by its variance—so a tiny shift along a **quiet axis** ($\lambda_j \ll 1$) triggers massive false alarms.

A 2-D check makes this stark: with $\lambda_1 = 1.0$ and quiet axis $\lambda_2 = 0.01$, a mild load-change shift $\boldsymbol{\delta}_{\mathrm{dom}} = [0, 0.8]^\top$ has Euclidean squared length `0.64`, yet Mahalanobis divides by `0.01` and explodes **`100×`** to **`64.0`**. In general, shift inflation equals $\Delta_{\mathrm{shift}} = \sum_j (\mathbf{u}_j^\top \boldsymbol{\delta}_{\mathrm{dom}})^2 / (\lambda_j + \varepsilon)$. In `E20-11`, quiet-axis inflation reaches `62.6` (measured `60.2`), collapsing unadapted $\mathrm{pAUC}_{0.1}$ from `1.000` to **`0.696`**.

In DCASE First-Shot adaptation, estimating target normal mean $\hat{\boldsymbol{\mu}}_{\mathrm{tgt}}$ from just `16` target clips and taking the minimum across source and target centers cancels the shift immediately:

$$
d_{\mathrm{adapt}}^2(\mathbf{z}) = \min\!\Bigl(d_M^2(\mathbf{z};\,\boldsymbol{\mu}_{\mathrm{src}}, \boldsymbol{\Sigma}_{\mathrm{src}}),\;\; d_M^2(\mathbf{z};\,\hat{\boldsymbol{\mu}}_{\mathrm{tgt}}, \boldsymbol{\Sigma}_{\mathrm{src}})\Bigr) \tag{20-15}
$$

In Eq. `(20-15)`, $\hat{\boldsymbol{\mu}}_{\mathrm{tgt}}$ denotes the few-shot target-regime centroid sharing source covariance $\boldsymbol{\Sigma}_{\mathrm{src}}$. In `E20-11`, those `16` normal samples restore mixed-regime $\mathrm{pAUC}_{0.1}$ to **`0.9997`** (PCA-AE AUC `1.000`). Against loud adjacent-machine bursts, the **DCASE 2026 Noise-Aware Track** (`2606.01578`) pairs a near-field target mic with a far-field reference mic (`NA-BEATs` reaches `70.2%` harmonic mean). Dual-mic reference cancellation in `E20-11` rescues burst-degraded single-mic $\mathrm{pAUC}_{0.1}$ from `0.543` back to **`0.994`** (watch that target fault energy does not leak into the reference mic).

![Figure 82b: DCASE 2025 bearing regime-shift collapse and 16-sample dual-center recovery alongside DCASE 2026 dual-mic spatial noise cancellation pAUC](../figures_en/fig82b_ch18_industrial_dcase_shift.png)

**Figure 82b** distills factory deployment into two rules: few-shot dual-center adaptation cures *machine operating-regime changes* (left), while far-field reference subtraction cures *ambient shop-floor noise bursts* (right).

> **Listen & Verify 20-B `[Real Recordings + Real-Source Derived]`: Wild Nightingale Aliasing & CWRU Bearing Faults (lower volume first)**
>
> Compare rows 1, 4, and 5 to hear unfiltered `8 kHz` subsampling turn crisp high-band chirps into eerie downward ghost whistles; compare rows 2, 3, 6, and 7 to hear the `107.3 Hz` metallic rattle of an outer-race bearing fault:
>
> | Audio Clip (`16 kHz`) | Provenance & Tier | Quantitative & Audible Observation |
> |---|---|---|
> | [`bio_birdsong_real.wav`](../assets/audio/real_voice/downloaded/bio_birdsong_real.wav) | Real wild nightingale (CC0) | Spectral centroid `4,235 Hz`; `62.7%` energy in `4–8 kHz` |
> | [`ind_machine_healthy_real.wav`](../assets/audio/real_voice/downloaded/ind_machine_healthy_real.wav) | Real CWRU `97.mat` (healthy) | `1,796 RPM` smooth hum: $\kappa_{\mathrm{raw}} = \mathbf{2.79}$, RMS `0.073 g` |
> | [`ind_machine_fault_real.wav`](../assets/audio/real_voice/downloaded/ind_machine_fault_real.wav) | Real CWRU `135.mat` (outer fault) | $\kappa_{\mathrm{raw}} = \mathbf{6.73}$, envelope peak **`107.8 Hz`** matches `BPFO = 107.3 Hz` |
> | [`ch19_birdsong_fm_chirp.wav`](../codes/chapters/ch19/audio/ch19_birdsong_fm_chirp.wav) | Nightingale-derived · wideband (gain `1.0`) | **`90.0%`** energy above `4 kHz`; crisp FM sweeps preserved |
> | [`ch19_birdsong_aliased_8k.wav`](../codes/chapters/ch19/audio/ch19_birdsong_aliased_8k.wav) | Nightingale-derived · unfiltered `8 kHz` | `4 kHz+` energy drops to **`0.0%`**; chirps fold into low ghost sweeps |
> | [`ch19_bearing_healthy.wav`](../codes/chapters/ch19/audio/ch19_bearing_healthy.wav) | CWRU `97.mat`-derived (gain `1.037`) | BPFO `1×` SNR `8.0 dB`, $\kappa_{\mathrm{ex}} = -0.20$ |
> | [`ch19_bearing_fault_bpfo.wav`](../codes/chapters/ch19/audio/ch19_bearing_fault_bpfo.wav) | CWRU `135.mat`-derived (gain `1.037`) | BPFO `1×` SNR surges to **`52.0 dB`**, $\kappa_{\mathrm{ex}} = +3.70$ |

<a name="sec-20-3-5"></a>

### 20.3.5 Bioacoustic & Industrial Research Entry Map

Full parameter tables and license ledgers for `Perch 2.0`, `DolphinGemma`, `animal2vec`, `BirdMAE`, `AVEX`, `NatureLM-audio`, `DCASE NA-BEATs`, and `FD-LLM / AeroGPT` live in the [Ecosystem & Compliance Atlas](../site_en/ecosystem.html#tab-repos) and [HB-06 §2.3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-2-3). Align your front-end settings against default speech assumptions before starting experiments:

| Front-End Setting | Default Speech Preset | Field Bioacoustics Preset | Industrial Bearing Preset |
|---|---|---|---|
| **Sample rate $f_s$** | `16 kHz` (`8 kHz` Nyquist) | `32–96 kHz` (prevent chirp/ultrasonic aliasing) | `16–48 kHz` (cover `2–10 kHz` housing resonances) |
| **Spectrum & norm** | `80-Mel` + static CMVN | `128–256-Mel` or linear spec + PCEN wind suppression | High-band pass + Hilbert envelope / fine-bin Mel |
| **Domain adaptation** | Speaker adaptation | Fine-grained multi-species pretraining + few-shot probes | 16-clip dual-center adaptation + far-field reference mic |
| **Primary metrics** | WER / CER / UTMOS | Macro mAP / cross-taxa few-shot accuracy | Low-FPR $\mathrm{pAUC}_{0.1}$ / `1× BPFO` envelope SNR |

With this chapter, **Volume II: Advanced Frontier Topics** concludes. Chapter 17 broke discrete and causal ceilings, Chapter 18 bridged physical arrays and 3-D sound fields, Chapter 19 unified multi-clock audiovisual and embodied safety loops, and Chapter 20 pushed audio foundation models across clinical, neural, ecological, and industrial physics. Continue to Volume III workbooks for hands-on kernels, or check the [Ecosystem & Compliance Atlas](../site_en/ecosystem.html#tab-sota) for live model and license tracking.

---

<a name="sec-20-4"></a>

## 20.4 Domain-Shift Selection Matrix & Standalone Workbook

<a name="sec-20-4-1"></a>

### 20.4.1 Three Interdisciplinary Domain-Shift Selection & Failure-Boundary Matrix

| Domain-Shift Axis | Broken Speech Assumption | Falsifiable Failure Boundary | Engineering Countermeasure |
|---|---|---|---|
| **Axis II: Accessibility & Clinical** | Fluent pace, `600 ms` silence = done, unbiased mics | `600 ms` VAD chops `> 70%` of stuttered blocks; `30 s` window clips slow dysarthria; device confounding inflates AUC `> 0.85` | Syntax–SED adaptive hangover (Vol. I Ch. 9) + personalization; speaker/device/site triple split + orthogonal debiasing (Vol. I Ch. 15) |
| **Axis III: Neural & Articulatory** | Airborne pressure wave, utterance buffering OK | Utterance ECoG stalls `> 3.5 s`; unregularized AAI inflates noise `> 2.8×`; ungated inner speech leaks private thought | `10 ms` microarrays / `80 ms` ECoG + mental-password gate; SPARC 2nd-diff smoothing & `4.5 Hz` Sylber 2.0 |
| **Axis IV: Bio & Industrial** | Energy in `80 Hz–8 kHz`, stationary single mic | `80-Mel` widens `6.7×` at `6 kHz`, `8 kHz` folds birdsong; unadapted regime shift sinks DCASE $\mathrm{pAUC}_{0.1} < 0.70$ | `>= 32 kHz` + `Perch 2.0 / BirdMAE`; Hilbert envelope + 16-sample dual-center adaptation & dual-mic suppression |

### Hands-On Micro-Toy & Standalone Workbook (E20-01–E20-11, 11 Exercises)

> To keep the main text focused on core principles without inline solution spoilers, all **11 zero-GPU exercises (`E20-01–E20-11`)** live in Volume III.
>
- **Cross-Chapter Reused Micro-Toy (Chapter 3 `toy03`, not chapter-specific)**: Running `.venv/bin/python scripts/omni_lab.py toy 03` demonstrates cross-chapter acoustic pitch distortion and four-tone quantization collapse (supports `--in your_voice.wav`; passing `--student` validates Chapter 3's `E03-03` VQ-STE stub). For this chapter's accessibility, BCI, and industrial acoustics checks, audition the dedicated WAV clips above and run `check ch20` below.
- **Open Full Workbook & Solutions**: [Chapter 20: Extension IV (Elective) — Clinical Pathology, Neural Speech & Scientific Acoustics Workbook (11 exercises)](../exercises_en/ex20_clinical-neuro-and-scientific-acoustics.md)
- **Auto-Grade Student Fill-Ins**: `.venv/bin/python scripts/omni_lab.py check E20-01` or `check ch20`

## Further Reading & Core References

1. **Accessible Speech & Clinical Acoustics**: Project Euphonia (`arXiv:2409.09190`); UIUC Speech Accessibility Project (`arXiv:2507.22047`); Google HeAR (`arXiv:2403.02522`); OPERA (`arXiv:2406.16148`); RespLLM (`arXiv:2410.05361`); Bridge2AI-Voice & MARVEL (`arXiv:2508.20717`); Coppock et al. (2024), *Nature Machine Intelligence*, 6, 229–242.
2. **Neural BCI Speech & Articulatory Coding**: Willett et al. (*Nature* 2023); Metzger et al. (*Nature* 2023); Card et al. (*NEJM* 2024); Littlejohn et al. (*Nature Neuroscience* 2025); Wairagkar et al. (*Nature* 2025, `doi:10.1038/s41586-025-09127-3`); Kunz et al. (*Cell* 2025, `doi:10.1016/j.cell.2025.06.015`); SPARC (`arXiv:2406.12998`); Sylber / 2.0 (`arXiv:2410.07168`, `2601.22306`).
3. **Bioacoustics & Industrial Anomaly Detection**: BirdSet (`arXiv:2403.10380`); animal2vec (`arXiv:2406.01253`); NatureLM-audio (`arXiv:2411.07186`); BirdMAE (`arXiv:2504.12880`); Google Perch 2.0 (`arXiv:2508.04665`, `2512.03219`); AVEX (`arXiv:2508.11845`); DCASE Task 2 (`arXiv:2406.07250`, `2506.10097`, `2606.01578`); CWRU Bearing Data Center (`97.mat` & `135.mat`); full milestone ledgers and licenses live in the [Ecosystem & Compliance Atlas](../site_en/ecosystem.html#tab-repos) and [HB-06 §2.3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-2-3).
