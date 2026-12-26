# Chapter 20: Extension IV (Elective) — Clinical Pathology, Neural Speech & Scientific Acoustics

🌐 [简体中文](../chapters/20_clinical-neuro-and-scientific-acoustics.md) ｜ **English**

> **Companion Handbooks & Interactive Labs (as of 2026-12-25)**: Check [HB-05](../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md) for the `ch19` deterministic clinical, bioacoustic, and industrial WAV suite with pure-NumPy kernels, and consult [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md) alongside the [Ecosystem & Compliance Atlas](../site_en/ecosystem.html) for full model lineages, datasets, and license terms. Inspect narrowband and low-bitrate formant/`f0` loss in [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en), and contrast dysarthric or stuttered pauses against fixed-VAD premature cutoff in [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en).

> **`[★★ Interdisciplinary Scientific Acoustics Elective]` & Core-Spine Routing**: Mandarin tonal low-bitrate $f_0$ collapse and `ToneUnit` pitch-preserving quantization live in **[Chapter 3 §3.3.4](03_neural-codecs-tokenizers.md#sec-3-3-4)**, and intra-sentential Chinese–English code-switching BPE inflation with frame-level LAL alignment lives in **[Chapter 4 §4.2.5](04_asr-translation-speaker.md#sec-4-2-5)**. This chapter covers **three scientific frontiers** that shatter the "fluent young adult airborne speech" assumption: (1) accessible stuttering/dysarthria interfaces and deconfounded clinical auscultation; (2) instantaneous intracortical speech synthesis, inner-speech privacy gating, high-density ECoG, and SPARC articulatory coding; and (3) wideband ecological bioacoustics plus CWRU/DCASE rotating-bearing anomaly detection.

![Figure 138: Overview of Four Orthogonal Domain-Shift Axes Breaking Clean Adult Speech Tokenizer Inductive Biases](../figures_en/fig138_concept_four_domain_shift_axes.png)

Read **Figure 138** as the physical diagnostic spine of cross-domain transfer: a speech foundation model generalizes only as far as its sample rate $f_s$, filterbank bandwidth, endpointing hangover, and sensor physics match the target process. A default `600 ms` VAD chops off stuttered silent blocks; utterance buffering stalls neural speech prostheses; `8 kHz` sampling without anti-aliasing folds a `6.2 kHz` bird chirp downward into phantom tones; and wide high-frequency bins in `16 kHz / 80-Mel` front ends smear bearing modulation sidebands. All 11 zero-GPU experiments live in [`chapter19_experiments.py`](../codes/chapters/ch19/chapter19_experiments.py), paired with 10 deterministic WAVs from [`generate_ch19_audio.py`](../codes/chapters/ch19/examples/generate_ch19_audio.py): 8 clips derive from real speech, birdsong, and CWRU bearing recordings, only 2 cough/wheeze clips are synthetic, and 2 additional Mandarin tone clips appear in Chapter 3 §3.3.4.

### Chapter Highlights Quick Index (Topic → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures | Experiments / Exercises |
|---|---|---|---|
| Stutter adaptive hangover, VSA/FCR collapse & clinical deconfounding ([§20.1](#sec-20-1)) | Eqs. (20-1)–(20-5) | Fig. 138, Fig. 20-SVG1, Fig. 81 | [`E20-01`](#e20-01)–[`E20-04`](#e20-04) |
| Intracortical/ECoG BCI speech, inner-speech gate & SPARC inversion ([§20.2](#sec-20-2)) | Eqs. (20-6)–(20-10) | Fig. 20-SVG2, Fig. 139, Fig. 82(a) | [`E20-05`](#e20-05)–[`E20-07`](#e20-07) |
| Wideband bioacoustic transfer & CWRU/DCASE bearing anomaly detection ([§20.3](#sec-20-3)) | Eqs. (20-11)–(20-15) | Fig. 82(b), Fig. 20-SVG3, Fig. 82b | [`E20-08`](#e20-08)–[`E20-11`](#e20-11) |

---

<a name="sec-20-1"></a>

## 20.1 Domain-Shift Axis II: Accessible Atypical Speech, Stuttering/Dysarthria, and Clinical Deconfounding

Even when speakers use standard Mandarin or English, voice production shifted by stuttering, dysarthria (from Parkinson's disease, ALS, or stroke), hearing loss, or vocal aging systematically breaks mainstream ASR and real-time Voice Agents. Extending further along the physiological axis, cough, breathing, and cardiopulmonary auscultation hold major clinical value yet readily trap models in hardware-confounding shortcuts.

<a name="sec-20-1-1"></a>

### 20.1.1 Physical and Interaction Intuition: How Fixed VAD and 30 s Windows Exclude Atypical Speakers

Fluent turn-taking gaps average ~`200 ms` (Chapter 9), so production Voice Agents typically fix VAD silence hangover at `500–800 ms`. People who stutter, however, frequently experience `1.0–2.0 s` laryngeal **silent blocks** before plosives—causing a `600 ms` endpointing gate to barge in mid-sentence repeatedly, while syllable repetitions and prolongations push autoregressive ASR into repetition loops.

Dysarthria introduces two orthogonal shifts: limited tongue and jaw excursion compresses the `/a/, /i/, /u/` anchor vowels inward toward a neutral schwa in the $(F_1, F_2)$ formant plane, and slower speaking rates stretch a `35`-word sentence from `15 s` to over `40 s`, overflowing Whisper-style fixed `30 s` encoder windows and truncating trailing words.

> **Interdisciplinary Physics Primer: $(F_1, F_2)$ Formants and the Oral "Vowel Territory"**
>
> The human vocal tract acts like a deformable acoustic resonance tube. First formant $F_1$ tracks **tongue height and jaw opening**: wider opening lowers the tongue and raises $F_1$ (e.g., `/a/` ~`730 Hz` vs. `/i/` ~`270 Hz`). Second formant $F_2$ tracks **tongue frontness**: advancing the tongue raises $F_2$ (`/i/` ~`2,290 Hz` vs. back vowel `/u/` ~`870 Hz`). The triangle spanned by `/a/, /i/, /u/` measures the tongue's 2D articulatory workspace; weakened muscles shrink this triangle toward the center, blurring distinct vowels together.

<a name="sec-20-1-2"></a>

### 20.1.2 Core Equation 1: Stuttering Block Truncation Probability and Syntax–SED Adaptive Hangover

Why model mid-utterance silent blocks with a right-skewed log-normal distribution? Block duration $T_{\mathrm{block}}$ is strictly positive—mostly clustering around `0.5–1.2 s` with a long `2–3 s` tail—so taking its logarithm $\ln T_{\mathrm{block}} \sim \mathcal{N}(\mu_{\ln}, \sigma_{\ln}^2)$ restores a symmetric Gaussian bell curve (for example, $\mu_{\ln}=6.75$ implies a median block of $e^{6.75}\approx 854\ \mathrm{ms}$). Under fixed silence hangover $T_{\mathrm{hang}} > 0$, standardizing to $z = (\ln T_{\mathrm{hang}}-\mu_{\ln})/\sigma_{\ln}$ gives premature cutoff probability as the right tail $1-\Phi(z)$ of the standard normal CDF, written in code via complementary error function $\operatorname{erfc}$ (`2×` the right tail):

$$P\bigl(T_{\mathrm{block}} > T_{\mathrm{hang}}\bigr) = 1 - \Phi\!\left(\frac{\ln T_{\mathrm{hang}} - \mu_{\ln}}{\sigma_{\ln}}\right) = \frac{1}{2}\operatorname{erfc}\!\left(\frac{\ln T_{\mathrm{hang}} - \mu_{\ln}}{\sqrt{2}\,\sigma_{\ln}}\right) \tag{20-1}$$

Here $\Phi(\cdot)$ is the standard normal CDF, $\operatorname{erfc}(\cdot)$ is the complementary error function, and $(\mu_{\ln}, \sigma_{\ln})$ are the log-normal parameters. Raising hangover unconditionally to `2,000 ms` makes fluent dialogue sluggish. Instead, fuse streaming syntactic incompleteness on prefix $y_{1:t}$ with a stuttering event detector (SED) score to modulate hangover dynamically:

$$T_{\mathrm{hang}}^{\mathrm{adapt}} = T_{\mathrm{base}} + \Delta T_{\mathrm{max}}\cdot \operatorname{clip}\!\Bigl(p_{\mathrm{cont}}(y_{1:t})\bigl(1 + \alpha_{\mathrm{sed}}\,s_{\mathrm{disf}}\bigr),\; 0,\; 1\Bigr) \tag{20-2}$$

| Symbol | Role | Plain Meaning | Dimension, Unit & Range |
|---|---|---|---|
| $T_{\mathrm{block}},\ T_{\mathrm{hang}}$ | Input/Control | Mid-utterance silent-block duration and fixed VAD hangover | `ms`, both $> 0$ |
| $\mu_{\ln},\ \sigma_{\ln}$ | State | Mean and std of log block duration | Dimensionless (`E20-01`: `6.75`, `0.45`; median ~`854 ms`) |
| $T_{\mathrm{base}}$ | Control | Base silence hangover at fluent turn boundaries | `ms` (default `600 ms`) |
| $\Delta T_{\mathrm{max}}$ | Control | Max extra patience added during mid-sentence blocks | `ms` (default `1,400 ms`; ceiling `2,000 ms`) |
| $p_{\mathrm{cont}}(y_{1:t})$ | Input | Probability that streaming prefix $y_{1:t}$ is syntactically unfinished | Scalar $\in [0, 1]$ |
| $s_{\mathrm{disf}},\ \alpha_{\mathrm{sed}}$ | Input/Control | Front-end SED tension/prolongation score & gate gain | $s_{\mathrm{disf}} \in [0, 1]$, $\alpha_{\mathrm{sed}} \ge 0$ (default `0.5`) |
| $T_{\mathrm{hang}}^{\mathrm{adapt}}$ | Target | Adaptive silence waiting threshold for the current pause | `ms`, bounded in $[T_{\mathrm{base}},\, T_{\mathrm{base}} + \Delta T_{\mathrm{max}}]$ |

> **30-Second Hand Check & 4-Tier Comparison (`E20-01`, $\mu_{\ln}=6.75,\ \sigma_{\ln}=0.45$)**: Under Eq. `(20-2)`, mid-sentence $p_{\mathrm{cont}}=0.90, s_{\mathrm{disf}}=0.80, \alpha_{\mathrm{sed}}=0.5$ clips $0.90\times 1.40 = 1.26$ to `1.0`, opening hangover to `2,000 ms` (already at `1,900 ms`, $z \approx +1.777$ gives `3.78%` theoretical cutoff), while a fluent sentence end ($p_{\mathrm{cont}}=0.05, s_{\mathrm{disf}}=0$) holds at **`670.0 ms`**:

| Silence Hangover Policy | Standardized $z$ | Theoretical Cutoff (Eq. 20-1) | Empirical Cutoff (`200` Trials, `E20-01`) |
|---|---:|---:|---:|
| Tight fixed `550 ms` | `-0.978` | **`83.60%`** | — (hand-check reference) |
| Standard fixed `600 ms` | `-0.785` | **`78.37%`** | **`75.0%`** (`150 / 200`) |
| Loose fixed `1,500 ms` | `+1.252` | `10.54%` | `10.0%` (`20 / 200`) |
| **Adaptive gate (mean `1,989 ms`)** | `+1.879` | `3.01%` | **`4.5%`** (`9 / 200`, rescues `94.0%`) |

<details data-pdf-mode="open-compact"><summary>Derivation &amp; Proof: Log-Normal Tail Substitution, Saturation Knee, and E20-01 Verification</summary>

1. **Tail integral**: Letting $z = (\ln T_{\mathrm{hang}} - \mu_{\ln})/\sigma_{\ln}$ and substituting $v = u/\sqrt{2}$ inside $\int_z^\infty \frac{1}{\sqrt{2\pi}}e^{-u^2/2}\,\mathrm{d}u$ yields $\frac{1}{\sqrt{\pi}}\int_{z/\sqrt{2}}^\infty e^{-v^2}\,\mathrm{d}v = \frac{1}{2}\operatorname{erfc}(z/\sqrt{2})$, i.e., Eq. `(20-1)`.
2. **Limits & knee**: At fluent completion ($p_{\mathrm{cont}} \to 0$), Eq. `(20-2)` collapses cleanly to $T_{\mathrm{base}}$; mid-sentence gating saturates at $p_{\mathrm{cont}}^* = (1 + \alpha_{\mathrm{sed}} s_{\mathrm{disf}})^{-1}$ (`0.714` at $\alpha_{\mathrm{sed}}=0.5, s_{\mathrm{disf}}=0.8$).
3. **`E20-01` zero-GPU audit**: Across `200` simulated blocks, fixed `600 ms` truncates `150/200` (**`75.0%`** vs. `78.3656%` theory) and `1,500 ms` truncates `20/200` (`10.0%` vs. `10.5358%`). Adaptive gating averages `1,989.18 ms` and truncates only `9/200` (**`4.5%`**), rescuing **`94.0%`** of premature cutoffs.

</details>

> **Failure Boundary**: False-positive $p_{\mathrm{cont}}$ on a fluent pause adds at most $\Delta T_{\mathrm{max}} = 1.4\ \mathrm{s}$ latency; at fixed $p_{\mathrm{cont}}$, an SED false alarm alone adds at most $\frac{\alpha_{\mathrm{sed}}}{1+\alpha_{\mathrm{sed}}}\Delta T_{\mathrm{max}} \approx 0.47\ \mathrm{s}$ (at $\alpha_{\mathrm{sed}}=0.5$).

<a name="sec-20-1-3"></a>

### 20.1.3 Core Equation 2: Dysarthric Vowel Space Area (VSA) and Formant Centralization Ratio (FCR)

Given $(F_1, F_2)$ formant coordinates for anchor vowels `/a/, /i/, /u/`, the 2D shoelace formula (half the cross-product magnitude of two triangle sides) defines **VSA**, paired with vocal-tract-scale-invariant **FCR**:

$$\mathrm{VSA} = \frac{1}{2}\Big|F_{1i}(F_{2a}-F_{2u}) + F_{1a}(F_{2u}-F_{2i}) + F_{1u}(F_{2i}-F_{2a})\Big|, \qquad \mathrm{FCR} = \frac{F_{2u} + F_{2a} + F_{1i} + F_{1u}}{F_{2i} + F_{1a}} \tag{20-3}$$

> **One-Line Mnemonic for FCR**: **Two peaks in the denominator, four valleys in the numerator.** In healthy speech, $F_{2i}$ (`2,290 Hz`) and $F_{1a}$ (`730 Hz`) are the extreme vocal-tract highs (denominator), whereas the other four formants sit lower (numerator). As weakened muscles pull vowels inward, highs fall and lows rise, driving FCR upward; if all three vowels collapse to one point, the 4 numerator terms equal `2×` the 2 denominator terms, giving the exact ceiling `2.0`.

| Symbol | Role | Plain Meaning | Dimension, Unit & Range |
|---|---|---|---|
| $(F_{1a}, F_{2a})$ | Input | First and second formants of low-central `/a/` | `Hz` (healthy adult reference `730, 1090 Hz`) |
| $(F_{1i}, F_{2i})$ | Input | First and second formants of high-front `/i/` | `Hz` (healthy adult reference `270, 2290 Hz`) |
| $(F_{1u}, F_{2u})$ | Input | First and second formants of high-back `/u/` | `Hz` (healthy adult reference `300, 870 Hz`) |
| $\mathrm{VSA}$ | Target | Triangle area spanned in the $(F_1, F_2)$ plane | $\mathrm{Hz}^2$; larger implies sharper vowel contrast |
| $\mathrm{FCR}$ | Target | Sum of four lower formants divided by two extreme formants | Dimensionless; healthy `~0.84`, full collapse $\to 2.0$ |

> **30-Second Hand Check & Three-Level Comparison**: For healthy adults, $\mathrm{VSA}_{\mathrm{healthy}} = \frac{1}{2}|270(220) + 730(-1420) + 300(1200)| = \mathbf{308{,}600\ \mathrm{Hz}^2}$ and $\mathrm{FCR} = (870+1090+270+300)/(2290+730) = \mathbf{0.8377}$:

| Articulation Regime | Vowel Coordinates `/a/`, `/i/`, `/u/` (`Hz`) | VSA ($\mathrm{Hz}^2$) | Area Collapse | FCR |
|---|---|---:|---:|---:|
| **Healthy adult reference** | `(730, 1090)`, `(270, 2290)`, `(300, 870)` | **`308,600`** | `0.00%` | **`0.8377`** |
| **Moderate dysarthria (`E20-02`)** | `(580, 1260)`, `(380, 1790)`, `(400, 1140)` | `59,700` | **`80.65%`** | `1.3418` |
| **Severe dysarthria (Fig. 20-SVG1)** | `(560, 1280)`, `(390, 1760)`, `(410, 1160)` | **`46,200`** | **`85.03%`** | **`1.3966`** (~`1.397`) |

<details data-pdf-mode="open-compact"><summary>Derivation &amp; Proof: FCR Vocal-Tract Scale Invariance, Centralization Limit, and 30 s Truncation</summary>

1. **Scale invariance**: Child vs. adult vocal tracts differ by ~`1.4×`; scaling all formants by $c > 0$ multiplies VSA by $c^2$, whereas FCR is homogeneous of degree 1 in numerator and denominator so $c$ cancels identically.
2. **Collapse limit**: When all three vowels merge to one neutral schwa $(F_1^*, F_2^*)$, VSA vanishes to `0` and $\mathrm{FCR} \to (2F_2^* + 2F_1^*)/(F_2^* + F_1^*) = \mathbf{2.0}$.
3. **30 s window cutoff (`E20-02`)**: A `35`-word sentence takes `15.0 s` at `140 WPM`, stretching to **`43.75 s`** at `48 WPM`—so a fixed `30 s` Whisper encoder clips **`31.43%`** of trailing words.

</details>

> **Failure Boundary**: VSA and FCR depend heavily on formant tracking; under severe breathiness, aphonia, or tremor, LPC poles mis-track harmonics or drop $F_2$, requiring human-verified transcripts and semantic-intent scores (`SemScore`) alongside acoustic metrics.

![Figure 20-SVG1: Sagittal Vocal-Tract Anatomy and Dysarthric VSA Vowel Triangle Collapse (FCR = 1.397)](../figures_en/svg/svg_ch20_vocal_tract_vsa.svg)

**Three Questions to Read Figure 20-SVG1**:

- **(1) How does the sagittal vocal tract on the left map onto the $(F_1, F_2)$ plane on the right?** Tongue height and jaw opening set pharyngeal/oral volume ratios ($F_1$), while front-back tongue position sets anterior cavity length ($F_2$), opening the healthy teal triangle (`/i/`, `/a/`, `/u/`, `308,600 Hz^2`).
- **(2) Why does dysarthria collapse the triangle inward rather than shifting it rigidly?** Weakened neuromotor control prevents extreme tongue/jaw excursions, pushing low formants up and high formants down toward neutral `/ə/`—shrinking the red severe triangle by `85.03%` to `46,200 Hz^2` (`FCR = 1.397` heading toward `2.0`) so vowel boundaries merge.
- **(3) What hidden engineering wall compounds vowel blurring?** Below `48 WPM`, ordinary sentences run past `40 s`, hitting both `30 s` fixed encoder caps and `600 ms` VAD cutoffs—demanding unbounded streaming encoders plus speaker personalization.

<a name="sec-20-1-4"></a>

### 20.1.4 Clinical Acoustic Confounding Decomposition, Exact ROC-AUC Audit, and Audition Contrasts

Clinical audio models frequently latch onto **device-confounding shortcuts**: let feature vector $\mathbf{x} = [\mathbf{z}_{\mathrm{bio}};\; \mathbf{z}_{\mathrm{dev}}] \in \mathbb{R}^{D}$ mix weak biological signal ($\delta_{\mathrm{bio}}$) with strong recording hardware signature ($\delta_{\mathrm{dev}} \gg \delta_{\mathrm{bio}}$). When hospital cohorts correlate disease label $y \in \{0,1\}$ with device $d \in \{0,1\}$ at probability $\rho_{\mathrm{conf}} > 0.5$, exact ROC-AUC for any linear score $s(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} - b$ is the Mann–Whitney pairwise ranking probability:

$$\mathrm{AUC}(s;\, y) = \frac{1}{N_+ N_-}\sum_{i:\,y_i=1}\sum_{j:\,y_j=0}\Bigl(\mathbb{I}\bigl[s(\mathbf{x}_i) > s(\mathbf{x}_j)\bigr] + \frac{1}{2}\mathbb{I}\bigl[s(\mathbf{x}_i) = s(\mathbf{x}_j)\bigr]\Bigr) \tag{20-4}$$

Here $N_+$ and $N_-$ denote positive and negative test sample counts, $s(\mathbf{x}_i)$ is the continuous classifier score for sample $i$, and $\mathbb{I}[\cdot]$ is the indicator function. Quick 2-pos / 2-neg check: positive scores `[0.9, 0.5]` vs. negative `[0.7, 0.2]` form `4` pairs, with `3` ranked correctly and `(0.5, 0.7)` inverted, giving exact $\mathrm{AUC} = 3/4 = \mathbf{0.75}$. A pure device shortcut $s = d$ scores expected AUC $\rho_{\mathrm{conf}}$ (`0.90`) on a confounded split, drops to `0.50` on a balanced split, and inverts to $1 - \rho_{\mathrm{conf}} = 0.10$ at a hospital using reversed hardware. To erase device shifts without wiping out pathology, compute the **within-class** device difference first, then apply orthogonal projection:

$$\mathbf{v}_{\mathrm{within}} = \frac{1}{2}\sum_{c \in \{0, 1\}}\bigl(\boldsymbol{\mu}_{d=1,y=c} - \boldsymbol{\mu}_{d=0,y=c}\bigr), \qquad \hat{\mathbf{u}}_{\mathrm{dev}} = \frac{\mathbf{v}_{\mathrm{within}}}{\|\mathbf{v}_{\mathrm{within}}\|_2}, \qquad \tilde{\mathbf{x}} = \mathbf{P}_\perp \mathbf{x} = \mathbf{x} - \bigl(\hat{\mathbf{u}}_{\mathrm{dev}}^\top \mathbf{x}\bigr)\hat{\mathbf{u}}_{\mathrm{dev}} \tag{20-5}$$

> **"Erase the Shadow" Intuition & 2D Toy Check**: Expanding $\mathbf{P}_\perp \mathbf{x}$ simply subtracts a feature vector's shadow along the device axis—measuring shadow length via inner product $\hat{\mathbf{u}}_{\mathrm{dev}}^\top \mathbf{x}$ and removing that exact component so $\tilde{\mathbf{x}}$ sits perpendicular to hardware shifts. Why avoid pooled subtraction $\boldsymbol{\mu}_{d=1} - \boldsymbol{\mu}_{d=0}$? Picture a 2D plane where horizontal = pathology ($\boldsymbol{\delta}_{\mathrm{bio}}=[1, 0]^\top$) and vertical = device ($\boldsymbol{\delta}_{\mathrm{dev}}=[0, 3]^\top$): if Device 1 holds `90%` patients and Device 0 holds `90%` controls, pooled subtraction yields a 14.9°-tilted vector $[0.8, 3.0]^\top$ (in general $\boldsymbol{\delta}_{\mathrm{dev}} + (2\rho_{\mathrm{conf}} - 1)\boldsymbol{\delta}_{\mathrm{bio}}$): subtracting it directly erases 80% of the pathology shift, while projecting out its unit direction $\hat{\mathbf{u}}\approx[0.258, 0.966]^\top$ via Eq. `(20-5)` both trims 6.6% of pathology energy and leaves an opposite-sign device residual of norm 0.773 (~77% of the pathology amplitude). Subtracting inside each class first isolates pure vertical $[0, 3]^\top$, projecting cleanly onto the horizontal axis to strip only hardware.

| Symbol | Role | Plain Meaning | Dimension, Unit & Range |
|---|---|---|---|
| $\mathbf{x},\ \tilde{\mathbf{x}}$ | Input/Output | Raw clinical acoustic feature vector & device-deconfounded projection | $\mathbb{R}^D$ (`E20-03`: $D=8$) |
| $y,\ d$ | Labels | True disease status and recording device / hospital site indicator | Binary $\{0, 1\}$ |
| $\rho_{\mathrm{conf}}$ | Control | Training correlation probability tying positive cases to one device | Scalar $\in [0.5, 1)$ (`E20-03`: `0.90`) |
| $\boldsymbol{\mu}_{d,y}$ | State | Mean feature vector of subgroup with device $d$ and label $y$ | $\mathbb{R}^D$; all 4 subgroups must be populated |
| $\mathbf{v}_{\mathrm{within}},\ \hat{\mathbf{u}}_{\mathrm{dev}}$ | State | Within-class mean device shift and unit direction vector | $\Vert \hat{\mathbf{u}}_{\mathrm{dev}}\Vert _2 = 1$ |
| $\mathbf{P}_\perp$ | Control | Orthogonal complement projector $\mathbf{I} - \hat{\mathbf{u}}_{\mathrm{dev}}\hat{\mathbf{u}}_{\mathrm{dev}}^\top$ | Symmetric idempotent $\mathbb{R}^{D\times D}$ |

In `E20-03` ($\rho_{\mathrm{conf}}=0.90, \delta_{\mathrm{dev}}=3.2, \delta_{\mathrm{bio}}=0.55$), a naive ridge classifier scores an inflated **`0.8646`** randomly (device leakage **`0.9850`**) yet crashes to `0.4786` balanced and `0.1067` reversed; Eq. `(20-5)` lowers leakage to `0.5763` and restores both balanced and reversed sites above chance (`0.5879 / 0.5559`).

![Figure 81: Stuttering Silent-Block Premature VAD Cutoffs with Adaptive Rescue and Inflated Clinical AUC Under Device Confounding](../figures_en/fig81_ch18_stutter_vad_and_clinical_confound.png)

**Three-Step Guide to Figure 81**:

1. Panel `(a)` (`E20-01`): Blue histogram shows right-skewed block durations; rust curve plots theoretical cutoff (`78.3656%` at `600 ms`, `10.5358%` at `1,500 ms`; red dots empirical `75.0% / 10.0%`), while the green adaptive marker (`1,989.18 ms` mean gate) crushes cutoffs to **`4.5%`**.
2. Panel `(b)` (`E20-03`): Relative to chance `0.50`, rust naive bars look artificially strong on confounded (`0.865`) and leakage (`0.985`) audits before collapsing on balanced (`0.479`) and reversed (`0.107`) hospitals.
3. Teal hatched bars show within-class orthogonal projection pulling both cross-site tests back above `0.55` (plot rounds to 3 decimals; `E20-03` reports 4).

> **Listen-First Box 20-A `[Real-Derived + Synthetic Mechanism Contrasts]`: Groups B & C Accessibility & Respiratory Probes (Shared Group Gains; Lower Volume First)**
>
> This chapter's suite spans 10 clips (`8` real-source-derived + only `2` synthetic cough/wheeze clips; 2 Mandarin tone clips live in Chapter 3 §3.3.4). Here and in `E20-04`/`E20-10`, we report **excess kurtosis** $\kappa_{\mathrm{ex}} = \kappa_{\mathrm{raw}} - 3$ (`0` for Gaussian noise), distinct from Chapter 19 Eq. `(19-18)`'s raw kurtosis (`3.0`). Group B uses real speech sources (shared gain `1.0953`); Group C is loudness-calibrated (shared gain `0.9171`, cough vs. wheeze RMS within **`4.22 dB`**):
>
> | Audition Clip (`16 kHz` Mono) | Provenance & Group Gain | RMS / Peak (dBFS) | Timestamps & Quantitative Acoustic Signature |
> |---|---|---:|---|
> | [`ch19_stutter_block_prolong.wav`](../codes/chapters/ch19/audio/ch19_stutter_block_prolong.wav) | Real `zh_male_clean.wav` derived (`1.0953`) | $-19.29$ / $-1.41$ | Onset `0.40 s`, then `1.25 s` silent block across `0.46–1.71 s` (`-54.14 dBFS`) followed by `0.80 s` prolongation |
> | [`ch19_dysarthric_slurred.wav`](../codes/chapters/ch19/audio/ch19_dysarthric_slurred.wav) | Real `en_calm_slow.wav` derived (`1.0953`) | $-22.94$ / $-2.54$ | `1.55×` slowed speech with centralized formants and subtle breathy tremor |
> | [`ch19_respiratory_dry_cough.wav`](../codes/chapters/ch19/audio/ch19_respiratory_dry_cough.wav) | Synthetic · non-clinical (`0.9171`) | $-23.89$ / $-1.41$ | Three dry cough bursts at `0.14 / 0.90 / 1.66 s`: $\kappa_{\mathrm{ex}} = \mathbf{33.25}$, crest `13.30`, flatness `0.4535` |
> | [`ch19_respiratory_wheeze.wav`](../codes/chapters/ch19/audio/ch19_respiratory_wheeze.wav) | Synthetic · non-clinical (`0.9171`) | $-19.67$ / $-11.91$ | Continuous ~`450 Hz` narrowband wheeze (`0.16–2.40 s`): $\kappa_{\mathrm{ex}} = \mathbf{-0.45}$, peak-to-median **`75.66 dB`** |

<a name="sec-20-1-5"></a>

### 20.1.5 Five Milestone Pillars in Accessibility & Clinical Acoustics and Compliance Boundaries

Five pillars anchor this domain (full open datasets `SEP-28k / TORGO / UASpeech / AphasiaBank / ICBHI 2017`, cardiopulmonary probes, and license notes in [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md) and the [Ecosystem & Compliance Atlas](../site_en/ecosystem.html)):

| Milestone Pillar | Source & Year | Pretraining Corpus & Backbone | Breakthrough & Engineering Boundary |
|---|---|---|---|
| **Project Euphonia & UIUC SAP** | `2409.09190` (2024) / `2507.22047` (2025) | ~`2,000` speakers, `1.2M` atypical English clips; SAP spans 5 etiologies (`415 h / 524` speakers) incl. stuttering | Separates training vs. evaluation reference drift; pairs **SemScore** with WER; combines with unified stuttering SED-LLM (`2505.22005`) |
| **Google HeAR** | `2403.02522` (2024) | Builds on Audio-MAE (`2207.06405`), ViT-MAE pretrained on **`313M`** `2 s` cough & breath clips | Supports low-label TB & lung-function screening; `L25` license gate: Apache-2.0 code, **HAI-DEF** gated weights |
| **OPERA & RespLLM** | `2406.16148` / `2410.05361` (2024) | `OPERA` aggregates `136k` clips (`440 h`); `RespLLM` fuses respiratory audio with demographics & symptom metadata | `19+` respiratory benchmarks; Table 2 7-source cross-task `RespLLM` mean AUROC `0.8072` vs. single-task audio `0.6597` (note differing inputs & protocols) |
| **Bridge2AI-Voice & MARVEL** | `2508.20717` (2025) | NIH multi-site voice + EHR cohort; `MARVEL` runs multi-task backbones strictly on derived acoustic features | Screens neurologic, respiratory & voice disorders without transmitting raw waveforms (still audit feature re-identification risk) |
| **ElevenLabs Scribe v3 Live Medical** | 2026 (Commercial API) | `90+` languages live/batch transcription with word timestamps, diarization, non-speech events & medical lexicon | Commercial clinical-scribing benchmark; verify HIPAA BAA and edge de-identification boundaries before deployment |

> **Scientific Rigor & Non-Diagnostic Compliance Warning (Coppock et al. 2024)**: Analyzing `67,842` UK PCR-matched recordings, [Coppock et al. (2024)](https://www.nature.com/articles/s42256-023-00773-8) showed that matching for age, sex, and self-reported symptoms caused audio screening classifiers to drop sharply and fail to beat a simple symptom questionnaire. Production evaluations must enforce **triple speaker/device/hospital isolation**, audit leakage via Eqs. `(20-4)`–`(20-5)`, and benchmark against non-audio baselines. All clinical simulations here are strictly educational—never diagnostic or therapeutic; regulated products must evaluate medical-device rules (e.g., FDA PCCP) and HIPAA / GDPR Article 9 health-data compliance.

> **Failure Boundary**: Standard `500–800 ms` Voice Agents prematurely interrupt `> 70%` of `> 1 s` stuttered blocks; fixed `30 s` encoder windows clip dysarthric utterances slower than `60 WPM`; and un-isolated clinical models reporting `> 0.85` random-split AUC frequently exploit hardware shortcuts rather than pathology.

---

<a name="sec-20-2"></a>

## 20.2 `[★★ Advanced]` Domain-Shift Axis III: Instantaneous Neural Speech, Inner-Speech Privacy Gating, and Articulatory Coding

> **Scope Boundary**: This section examines neural/silent speech decoding and articulatory inversion strictly from signal-processing, causal-latency, and physical-representation standpoints—not neurosurgical procedures or clinical device protocols.

<a name="sec-20-2-1"></a>

### 20.2.1 Physical and Neural Breakthroughs: 10 ms Intracortical Synthesis and Mental-Password Gating

Airborne sound oscillates thousands of times per second, yet its physical engine—tongue tip/blade/dorsum, lips, jaw, velum, and glottis—is a **low-dimensional inertia-limited dynamical system** naturally band-limited to **`5–15 Hz`**. This physical bottleneck links invasive speech neuroprostheses directly to ultra-low-bitrate articulatory coding.

Between 2023 and 2025, neural speech interfaces crossed three historic milestones, leaping from slow spelling to near-zero-latency expressive speech and privacy-gated inner speech:

- **Vocabulary & rate anchors (2023–2024)**: Willett et al. (*Nature* 2023, Utah microarrays `62 WPM`), Metzger et al. (*Nature* 2023, high-density ECoG `78.3 WPM` driving an avatar), and Card et al. (*NEJM* 2024, `50` words in `30 min` Day 1, **`125,000` words** after `+1.4 h` Day 2, steady conversational WER **`2.5%–3.7%`** at `31.6 WPM`) established the intracortical and ECoG baselines.
- **Breaking the word-latency wall — UC Davis `Wairagkar et al.` (*Nature* 2025, `doi:10.1038/s41586-025-09127-3`)**: Using `256` intracortical microelectrodes in the left ventral precentral gyrus of an `n=1` participant with severe ALS dysarthria, the decoder maps spikes directly to acoustic features and a neural vocoder every **`10 ms`** without waiting for text, words, or sentences. The participant controls rising question pitch, lexical stress, and even sings simple three-note melodies in real time (currently an `n=1` invasive implant; cross-subject transfer and chronic electrode drift remain open challenges).
- **Solving inner-speech privacy — Stanford `Kunz et al.` (*Cell* 2025, `doi:10.1016/j.cell.2025.06.015`)**: Across a small `n=4` paralyzed intracortical cohort, motor cortex signals decode `125,000`-word open **inner speech** silently without strenuous vocal attempt. Crucially, attempted speech and inner monologue occupy separable neural dimensions, enabling a **Mental Password Gate**: decoding stays locked until the user intentionally thinks a secret passphrase, unlocking at **`> 98%`** accuracy (`98.75%` reported) to prevent passive mind-reading—though surgical invasiveness and per-user calibration remain clinical barriers.
- **High-density ECoG & non-invasive / sEMG paths**: UCSF `Littlejohn et al.` (*Nature Neuroscience* 2025) achieve **`80 ms` causal streaming personalized synthesis** from `253` subdural ECoG channels via an RNN-T; non-invasive MEG/EEG scales log-linearly across `723` people (`2412.17829`), with Brain2Qwerty (`2502.17480`, `2608.18114`) reporting typed MEG `32%` CER (best `19%`), EEG `67%`, and natural-sentence MEG `39%` WER; surface EMG `emg2speech` (`2510.23969`) and channel-dropout training (`2602.06460`) target silent articulation (distinguish limited whispered-speech EEG probes like `arXiv:2612.21590` from unconstrained silent open-vocabulary decoding).

<details data-pdf-mode="open-compact"><summary>Baseline Archive: Willett (2023), Metzger (2023), and Card (2024) Eight-Element Clinical Comparison</summary>

| Protocol Axis | Willett et al. (*Nature*, 2023) | Metzger et al. (*Nature*, 2023) | Card et al. (*NEJM*, 2024) |
|---|---|---|---|
| **Array & Cortex** | Left ventral `6v` microarrays (`4×64=256` ch; `128` for sentences) | Left sensorimotor/temporal high-density `ECoG` (`253` ch, `3 mm` pitch) | Left precentral `6v / 4 / 55b` microarrays (`4×64=256` ch) |
| **Cohort & Calibration** | `n=1` (ALS T12), `15` days, `10,850` sentences (~`16.8 h`) | `n=1` (stroke `18 yr`), `13` days (~`17.7 h`) | `n=1` (ALS), Day 1 `30 min` (`213` sent) → Day 2 `+1.4 h`; `248.3 h` over `32 wk` |
| **Decoder & LM** | 5L GRU+CTC `39` phonemes → Kaldi `125k` `3-gram` | 1D-Conv+4L biGRU+CTC → KenLM `5-gram` + HuBERT vocoder | `80 ms` RNN phoneme decoder → open two-stage LM rescoring |
| **Vocab & WER** | `50` words `9.1%`; `125k` online `23.8%` (offline `11.8%`; unadapted ~`30%`) | `50` phrases `4.92%`; `1,024` words median `25.5%` (synthesized transcription `54.4%`); `39,378` words `27.6%` | `50` words `0.44%→0%`; `125k` `9.8%→2.5%`; free conversation `3.7%` |
| **Rate & Hop** | **`62 WPM`** (`3.4×` handwriting BCI); `20 ms` feature / `80 ms` step | **`78.3 WPM`** (`300–500 ms` pause); `120 ms` text, `5 ms` voice, `50 ms` avatar | **`31.6 WPM`** (residual `6.8 WPM`); `80 ms` step, 3 recalibrations in 29 days (~`7.5 min` each) |

Note: Subdural ECoG trades single-neuron resolution for long-term stability (`96.8%` frozen classifier accuracy across a `61`-day hiatus), whereas intracortical microarrays provide the single-neuron SNR powering 2025's `10 ms` Wairagkar synthesis and Kunz inner-speech decoding.

</details>

![Figure 20-SVG2: Cortical Areas 6v/4/55b, Five BCI Sensor Modalities, and Wairagkar (2025) vs. Kunz (2025) Real-Time Decoding Comparison](../figures_en/svg/svg_ch20_bci_cortex_sensors.svg)

**Three Questions to Read Figure 20-SVG2 (Left vs. Right Panels)**:

- **(1) Why does left panel `(a)` top highlight left-hemisphere areas `6v`, `4`, and `55b`?** Ventral premotor cortex (`6v`), orofacial primary motor cortex (`4`), and laryngeal prosody cortex (`55b`) encode phonetic articulatory plans, lip/tongue/jaw drive, and vocal-fold pitch modulation—making them primary intracortical targets.
- **(2) How do the five sensors in `(a)` bottom step up in invasiveness and spatial resolution?** Moving downward from scalp `EEG` (non-invasive, `~10–30 mm`) → `MEG` (`~5–10 mm`) → `fMRI` (`~1–3 mm`, slow BOLD lag) → subdural `ECoG` (semi-invasive, `~1–3 mm`) → `Utah microarrays` (intracortical, `~0.05–0.4 mm`), deeper access yields finer resolution and higher SNR.
- **(3) Why does right panel `(b)` pair `Wairagkar (2025)` with `Kunz (2025)`?** Top card (`Wairagkar`) uses `256` microelectrodes at `10 ms` causal hops to solve real-time expressive voice/pitch latency; bottom card (`Kunz`) places a mental-password privacy gate ahead of open-vocabulary inner-speech decoding to guard private thought.

<a name="sec-20-2-2"></a>

### 20.2.2 Causal Streaming BCI Latency Decomposition and Pipelined Real-Time Factor

Let incremental neural hop be $T_{\mathrm{inc}}$, stage compute times be $T_{\mathrm{enc}}, T_{\mathrm{dec}}, T_{\mathrm{voc}}$, playback buffer be $T_{\mathrm{buf}}$, and full utterance length be $D_{\mathrm{utt}}$. Streaming onset latency $L_{\mathrm{stream}}$, utterance-buffered latency $L_{\mathrm{utt}}$, and serial step RTF obey:

$$L_{\mathrm{stream}} = T_{\mathrm{inc}} + T_{\mathrm{enc}} + T_{\mathrm{dec}} + T_{\mathrm{voc}} + T_{\mathrm{buf}}, \qquad L_{\mathrm{utt}} = D_{\mathrm{utt}} + T_{\mathrm{enc}} + T_{\mathrm{dec}} + T_{\mathrm{voc}} + T_{\mathrm{buf}} \tag{20-6}$$

Here $L_{\mathrm{stream}}$ and $L_{\mathrm{utt}}$ (in `ms`) denote incremental streaming onset latency and full-utterance batch latency, $T_{\mathrm{inc}}$ is the neural increment hop, and $D_{\mathrm{utt}}$ is total utterance duration. To prevent unbounded streaming queue backlog over time, we must further verify the hop-normalized causal real-time factor:

$$\mathrm{RTF}_{\mathrm{causal}} = \frac{T_{\mathrm{enc}} + T_{\mathrm{dec}} + T_{\mathrm{voc}}}{T_{\mathrm{inc}}} \tag{20-7}$$

| Symbol | Role | Plain Meaning | Dimension, Unit & Range |
|---|---|---|---|
| $T_{\mathrm{inc}},\ D_{\mathrm{utt}}$ | Input | Causal streaming hop & full attempted utterance duration | `ms` (`E20-05`: `80 ms`, `3,500 ms`) |
| $T_{\mathrm{enc}}, T_{\mathrm{dec}}, T_{\mathrm{voc}}$ | State | Per-step encoder, causal transducer & streaming vocoder time | `ms` (`E20-05`: `28 / 22 / 45 ms`) |
| $T_{\mathrm{buf}}$ | State | Fixed audio playback buffer delay | `ms` (`E20-05`: `35 ms`) |
| $L_{\mathrm{stream}},\ L_{\mathrm{utt}}$ | Target | Streaming vs. utterance-buffered onset latency | `ms` (natural conversation `< 1,000 ms`) |
| $\mathrm{RTF}_{\mathrm{causal}}$ | Target | Serial step RTF normalized by incremental hop $T_{\mathrm{inc}}$ | Dimensionless; `> 1` requires 3-stage pipelining |

In `E20-05`, fixed backend stages sum to `130 ms` (`28+22+45+35`): utterance buffering (`3,500 ms`) stalls at **`3,630 ms`**, `500 ms` sliding windows take `630 ms`, and `80 ms` causal ECoG drops onset to **`210 ms`** (**`17.29×`** faster, well under `1,000 ms` conversational pacing, yet still `42.0×` Chapter 18's `5 ms` hearing-aid comb wall).

Why does three-stage pipelining stay backlog-free even though serial $\mathrm{RTF}_{\mathrm{causal}} = 95/80 = 1.1875 > 1$? Think of a restaurant kitchen's wash–chop–cook assembly line: the very first dish still waits for all three stages (`210 ms` onset), but once frame 1 enters the vocoder "wok" (`45 ms`), frame 2 immediately begins washing and chopping in parallel, so throughput cadence is capped only by the slowest single stage ($\max(T_{\mathrm{enc}}, T_{\mathrm{dec}}, T_{\mathrm{voc}}) = 45\ \mathrm{ms} < 80\ \mathrm{ms}$). Shrinking $T_{\mathrm{inc}}$ to `40 ms` while the vocoder takes `45 ms` causes unbounded `5 ms/step` queue growth. By contrast, Wairagkar et al. (*Nature* 2025) leverage high single-neuron SNR and a compact causal network to run end-to-end at **`10 ms`** hops (`2.0×` the hearing-aid wall), unlocking live pitch feedback—breaking past ECoG's high-gamma band (`70–150 Hz` cortical oscillations tracking local neuronal firing) window SNR floor ($\propto \sqrt{T_{\mathrm{win}}}$).

Keep these three feedback scales distinct: `5 ms` prevents open-ear comb coloration; `210 ms` supports natural conversational turn-taking (`< 1,000 ms`); and `10 ms` restores closed-loop self-hearing for continuous pitch tuning.

<a name="sec-20-2-3"></a>

### 20.2.3 Core Equation 3: SPARC Acoustic-to-Articulatory Inversion (AAI) and Sylber 2.0 Syllable Compression

UC Berkeley's **SPARC** (`2406.12998`) inverts speech into `50 Hz` `12`-channel EMA-like vocal-tract kinematics plus `2` primary source features (pitch and loudness; `14` standard channels, extensible to `17`) and speaker identity. **Sylber / Sylber 2.0** (`2410.07168`, `2601.22306`) further compresses along syllable boundaries to `4.5 Hz` (`270` units per `60 s`, **`11.11×`** shorter than `50 Hz`, **`54.0 bps`** at `12 bits/unit`).

Because different vocal-tract shapes can yield similar formants, forward matrix $\mathbf{A}$ is ill-conditioned: in `E20-06`, its smallest singular value is `0.06` (reciprocal `16.7`), so naive inversion magnifies `0.08` acoustic noise **`16.7×`** into `1.33` jagged tongue jitter (unregularized RMSE **`0.7590`**). Start with the 1D scalar intuition: first difference $u_t - u_{t-1}$ is velocity, and second difference $u_{t+1} - 2u_t + u_{t-1}$ is discrete acceleration. Because tongue muscles have inertia (`5–15 Hz` bandwidth), adding an acceleration penalty $\lambda_{\mathrm{kin}}(u_{t+1}-2u_t+u_{t-1})^2$ lets smooth syllable glides pass while crushing high-frequency noise spikes:

$$\mathcal{L}_{\mathrm{AAI}}(\mathbf{U}) = \sum_{t=1}^{T}\big\|\mathbf{A}\mathbf{u}_t - \mathbf{y}_t\big\|_2^2 + \lambda_{\mathrm{kin}}\sum_{t=2}^{T-1}\big\|\mathbf{u}_{t+1} - 2\mathbf{u}_t + \mathbf{u}_{t-1}\big\|_2^2 = \big\|\mathbf{U}\mathbf{A}^\top - \mathbf{Y}\big\|_F^2 + \lambda_{\mathrm{kin}}\big\|\mathbf{D}_2\mathbf{U}\big\|_F^2 \tag{20-8}$$

> **Symbol Gloss & Spectral Intuition (`E20-06`)**: Here stacking per-frame column vectors $\mathbf{u}_t, \mathbf{y}_t$ as rows of $\mathbf{U}\in\mathbb{R}^{T\times M}$ and $\mathbf{Y}\in\mathbb{R}^{T\times D}$ places transposed $\mathbf{A}^\top$ on the right; $\mathbf{D}_2$ is the second-difference acceleration operator and $\lambda_{\mathrm{kin}} \ge 0$ sets smoothness weight. In the temporal frequency domain, penalizing acceleration adds a fourth-power regularizer $\mu_k \approx \omega_k^4$ to the ill-conditioned normal matrix—stamping out high-frequency zigzags while leaving slow glides nearly intact. At $\lambda_{\mathrm{kin}}=0.35$, `E20-06` slashes RMSE **`2.88×`** from `0.7590` to **`0.2640`** (KKT residual **`8.56e-12`**).

<details data-pdf-mode="open-compact"><summary>Advanced Derivation: Sylvester Matrix Equation, Spectral Eigendecomposition, and Fourth-Order Roll-Off</summary>

Differentiating Eq. `(20-8)` with respect to $\mathbf{U}$ and writing symmetric PSD smoother $\mathbf{L} = \mathbf{D}_2^\top \mathbf{D}_2 \in \mathbb{R}^{T\times T}$ yields a continuous Sylvester equation:

$$\begin{aligned}
\frac{1}{2}\nabla_{\mathbf{U}}\mathcal{L}_{\mathrm{AAI}}(\mathbf{U})
&= \bigl(\mathbf{U}\mathbf{A}^\top - \mathbf{Y}\bigr)\mathbf{A} + \lambda_{\mathrm{kin}}\,\mathbf{D}_2^\top \mathbf{D}_2\,\mathbf{U} = \mathbf{0} \\
&\iff \mathbf{U}\bigl(\mathbf{A}^\top\mathbf{A}\bigr) + \lambda_{\mathrm{kin}}\,\mathbf{L}\,\mathbf{U} = \mathbf{Y}\mathbf{A}
\end{aligned} \tag{20-9}$$

Here $\mathbf{A}^\top\mathbf{A}$ couples articulatory channels from the right while $\mathbf{L}$ couples time frames from the left. Eigendecomposing $\mathbf{L} = \mathbf{Q}\operatorname{diag}(\mu_1, \dots, \mu_T)\mathbf{Q}^\top$, left-multiplying by $\mathbf{Q}^\top$ with $\tilde{\mathbf{U}} = \mathbf{Q}^\top\mathbf{U}$ and $\tilde{\mathbf{B}} = \mathbf{Q}^\top(\mathbf{Y}\mathbf{A})$, and transposing each row via symmetric $\mathbf{A}^\top\mathbf{A}$ decouples the system into $T$ independent $M \times M$ solves (cutting cost from $O(T^3 M^3)$ to $O(T^2 M + T M^3)$):

$$\bigl(\mathbf{A}^\top\mathbf{A} + \lambda_{\mathrm{kin}}\,\mu_k\,\mathbf{I}_M\bigr)\,\tilde{\mathbf{u}}_k = \tilde{\mathbf{b}}_k, \qquad k = 1, \dots, T, \qquad \hat{\mathbf{U}} = \mathbf{Q}\tilde{\mathbf{U}} \tag{20-10}$$

Here $\mu_k = |1 - 2e^{-\mathrm{j}\omega_k} + e^{-2\mathrm{j}\omega_k}|^2 = 16\sin^4(\omega_k/2) \approx \omega_k^4$ denotes the $k$-th temporal-mode eigenvalue and $\tilde{\mathbf{u}}_k, \tilde{\mathbf{b}}_k \in \mathbb{R}^M$ are transposed spectral rows. Constant and linear ramps sit in $\mathbf{L}$'s 2D nullspace ($\mu_1=\mu_2=0$) without distortion, while $\lambda_{\mathrm{kin}} \to \infty$ flattens genuine `2–4.5 Hz` syllable motion into straight lines.

</details>

| Symbol | Role | Plain Meaning | Dimension, Unit & Range |
|---|---|---|---|
| $\mathbf{U},\ \mathbf{u}_t$ | Target | Vocal-tract articulatory trajectory matrix and frame-$t$ vector | $\mathbf{U}\in\mathbb{R}^{T\times M}$ ($T=50$ for `1 s` at `50 Hz`) |
| $\mathbf{Y},\ \mathbf{y}_t$ | Input | Noisy acoustic observation matrix/vector ($\mathbf{y}_t = \mathbf{A}\mathbf{u}_t + \boldsymbol{\epsilon}_t$) | $\mathbf{Y}\in\mathbb{R}^{T\times D}$ |
| $\mathbf{A}$ | State | Ill-conditioned forward articulatory-to-acoustic Jacobian | $\mathbf{A}\in\mathbb{R}^{D\times M}$ (`E20-06`: $\kappa(\mathbf{A})=25.0$) |
| $\mathbf{D}_2,\ \mathbf{L}$ | Control | Second-difference acceleration operator & PSD smoother $\mathbf{D}_2^\top\mathbf{D}_2$ | $\mathbf{D}_2\in\mathbb{R}^{(T-2)\times T}$, $\mathbf{L}\in\mathbb{R}^{T\times T}$ |
| $\lambda_{\mathrm{kin}}$ | Control | Kinematic acceleration smoothness regularization weight | $\lambda_{\mathrm{kin}} \ge 0$ (`E20-06`: `0.35`) |
| $\mathbf{Q},\ \mu_k$ | State | Orthogonal eigenbasis of $\mathbf{L}$ & eigenvalues ($\approx \omega_k^4$) | $\mathbf{Q}^\top\mathbf{Q}=\mathbf{I}_T$, $\mu_k \ge 0$ (2D nullspace) |
| $\tilde{\mathbf{u}}_k,\ \tilde{\mathbf{b}}_k$ | State | Transposed $k$-th rows of spectral variables $\tilde{\mathbf{U}}, \tilde{\mathbf{B}}$ | $\mathbb{R}^M$, $k = 1,\dots,T$ |

> **Failure Boundary**: Low-frequency articulatory codecs (SPARC / Sylber 2.0) exploit human vocal-tract physics and cannot faithfully reconstruct broadband SFX, polyphonic music, or metallic friction; cross-lingual dental/pharyngeal consonants also need dedicated source channels.

![Figure 139: Overview of Neural/Silent ECoG & sEMG Decoding, SPARC/Sylber Articulatory Coding, and Bio- & Industrial Acoustic Domain Shifts](../figures_en/fig139_concept_neuro_sparc_bioacoustics.png)

**Three-Step Guide to Figure 139 (Bridging §20.2 to §20.3)**:

1. Left panel `(a)` top: SPARC factors speech into `50 Hz`, `14D` vocal-tract/source kinematics, and Sylber 2.0 compresses `11×` further to `4.5 Hz` syllable units.
2. Left panel `(a)` bottom: Contrasts `210 ms` (`80 ms` ECoG + `130 ms` backend) against the `5 ms` hearing-aid wall, linking directly to this section's `10 ms` intracortical synthesis breakthrough.
3. Right panel `(b)`: Transitions into §20.3—opening the `0–8 kHz` human voice bottleneck to `32–96 kHz` with PCEN for wildlife monitoring and industrial bearing diagnostics.

<a name="sec-20-2-4"></a>

### 20.2.4 Five Milestone Pillars in Neural BCI Speech & Articulatory Coding

Five pillars anchor neural speech and articulatory coding (mechanistic probes `2602.01247 / 2609.31992` and LLM survey `2603.11877` appear in [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md) and the [Ecosystem & Compliance Atlas](../site_en/ecosystem.html)):

| Milestone Pillar | Source & Year | Acquisition / Coding Paradigm | Quantitative Breakthrough & Boundary |
|---|---|---|---|
| **UC Davis `Wairagkar et al.`** | *Nature* 2025 (`doi:10.1038/s41586-025-09127-3`) | `256`-ch ventral precentral microarrays, **`10 ms`** causal direct vocoder | **Instantaneous `10 ms` speech synthesis** preserving question pitch, stress & simple singing (`n=1` ALS implant; extends Card *NEJM* 2024 `125k` `2.5%–3.7%` WER) |
| **Stanford `Kunz et al.`** | *Cell* 2025 (`doi:10.1016/j.cell.2025.06.015`) | Motor-cortex microarrays decoding **silent inner speech** | `n=4` intracortical validation of `125k` open inner speech plus **Mental Password Gate** (`> 98%` unlock) preventing involuntary thought leakage |
| **UCSF `Littlejohn et al.`** | *Nature Neuroscience* 2025 | Subdural high-density `ECoG` (`253` ch) + RNN-T | **`80 ms`** causal personalized voice streaming (`E20-05` `210 ms` onset), non-penetrating cortex & stable across `61`-day pauses |
| **Non-Invasive MEG/EEG & sEMG** | `2412.17829` / `2502.17480` / `2608.18114` / `2510.23969` | Non-invasive MEG/EEG alignment; face/neck sEMG to S3 speech tokens | Log-linear scaling across `723` people; typed MEG `32%` CER (best `19%`), EEG `67%`, sentence MEG `39%` WER; `emg2speech` + `2602.06460` channel dropout |
| **SPARC & Sylber 2.0** | `2406.12998` / `2410.07168` / `2601.22306` | `50 Hz` `14D` physical EMA kinematics $\to$ `4.5 Hz` syllable units | Physically editable cross-speaker/cross-lingual synthesis; **`11.11×`** compression over `50 Hz` SSL at **`54 bps`** |

> **Failure Boundary**: Invasive microarrays and ECoG remain predominantly `n=1` individually calibrated systems without cross-subject zero-shot transfer; scalp EEG (`~67%` typed CER) cannot yet support open-vocabulary live speech; sEMG degrades with electrode shift and sweat; and SPARC/Sylber serve human speech rather than general wideband audio.

---

<a name="sec-20-3"></a>

## 20.3 `[★★ Advanced]` Domain-Shift Axis IV: Wideband Bioacoustics and Industrial Rotating-Bearing Anomaly Detection

Moving microphones outside the human mouth puts audio foundation models through their harshest cross-domain stress test—**passive ecological bioacoustics** and **unsupervised industrial anomalous sound detection (UASD)**—provided we first dismantle the `16 kHz / 80-Mel` human speech cage.

<a name="sec-20-3-1"></a>

### 20.3.1 Physical Intuition: High-Frequency Mel Broadening and Nyquist Aliasing Fold-Back

Elephant and blue-whale infrasound drops below `20 Hz`, passerine FM chirps crowd `3–12 kHz`, dolphin whistles and bat echolocation reach `20–100 kHz`, and early outer-race bearing spalls strike at `50–300 Hz` while ringing `2–10+ kHz` steel housing resonances. Applying a speech front end causes two hard distortions:

Applying change-of-base differentiation to Chapter 0's HTK mel map gives $\frac{\mathrm{d}}{\mathrm{d}f}\!\left[2595\log_{10}\!\left(1+\frac{f}{700}\right)\right] = \frac{2595}{\ln 10}\cdot\frac{1}{700+f}$. Multiplying its inverse by uniform step $\Delta m = (m(f_{\max}) - m(f_{\min}))/(M + 1)$ yields local physical channel width $\Delta f(f)$ alongside exact un-filtered aliasing fold-back:

$$\begin{aligned}
\Delta f(f) &= \left(\frac{\mathrm{d}m}{\mathrm{d}f}\right)^{-1}\Delta m = \frac{\ln 10}{2595}\bigl(700 + f\bigr)\,\Delta m, \\
f_{\mathrm{alias}}(f;\,f_s) &= \left|f - f_s\,\operatorname{round}\!\left(\frac{f}{f_s}\right)\right| \in \left[0,\; \frac{f_s}{2}\right]
\end{aligned} \tag{20-11}$$

| Symbol | Role | Plain Meaning | Dimension, Unit & Range |
|---|---|---|---|
| $f,\ f_s$ | Input | True physical source frequency & ADC sample rate | `Hz` (Nyquist mirror sits at $f_s / 2$) |
| $M,\ \Delta m$ | Control | Mel channel count & uniform mel spacing $(m(f_{\max})-m(f_{\min}))/(M+1)$ | `80`-Mel speech spacing `~35.06 mel` |
| $\Delta f(f)$ | Target | Physical bandwidth covered by one mel filter at $f$ | `Hz`, grows linearly with $(700 + f)$ |
| $f_{\mathrm{alias}}(f; f_s)$ | Target | Aliased baseband frequency when anti-aliasing filter is absent | `Hz`, folded into $[0, f_s/2]$ |

Because $\Delta f(f) \propto (700 + f)$, standard `80`-Mel (`0–8 kHz`) widens from `31.11 Hz` at `300 Hz` to **`208.44 Hz`** at `6,000 Hz`—exactly $(700+6000)/(700+300) = \mathbf{6.70\times}$ wider (`255.11 Hz` at `7,500 Hz`), lumping `107 Hz` bearing sidebands into one bin. Upgrading to `32 kHz / 256-Mel` sharpens `6,000 Hz` resolution to **`82.70 Hz`**. Picture Nyquist folding as an accordion ruler: every time frequency crosses a half-sample-rate crease $f_s/2$, the spectrum folds backward onto itself (`4–8 kHz` lands upside down on `4–0 kHz`, flipping slope $\mathrm{d}f_{\mathrm{alias}}/\mathrm{d}f = -1$). Thus un-filtered `8 kHz` sampling turns a rising `6.2 kHz` chirp into a falling `1,800 Hz` phantom tone, and `16 kHz` folds `45 kHz` bat ultrasound into a `3,000 Hz` fake fricative.

![Figure 82: 80 ms Causal Streaming ECoG Onset Latency Comparison and 8 kHz High-Frequency Birdsong Nyquist Aliasing Fold-Back](../figures_en/fig82_ch18_neuro_bio_domain_shift.png)

**Three-Step Guide to Figure 82**:

1. Panel `(a)` (linking §20.2 & `E20-05`): Contrasts utterance buffering (`3,630 ms`), `500 ms` sliding (`630 ms`), `Littlejohn 2025` `80 ms` ECoG (`210 ms`, `17.3×` drop), and rightmost purple **`Wairagkar 2025` `10 ms` intracortical synthesis**, crossing the `1,000 ms` dialogue line toward instantaneous control.
2. Panel `(b)` (`E20-08`): Across the `4 kHz` red Nyquist mirror, teal `32 kHz` ground-truth birdsong (`4.2–6.2 kHz`) folds downward into the rust `8 kHz` aliased mirror (`1.8–3.8 kHz`).
3. Bottom callout: `BirdNET` / `Perch 2.0` (`32 kHz` + PCEN suppressing wind) and wideband `DolphinGemma` eliminate narrowband folding at the front end.

<a name="sec-20-3-2"></a>

### 20.3.2 Wideband Bioacoustics: Perch 2.0 "Bittern Lesson," DolphinGemma, and Ecological SSL Pillars

Ecological bioacoustics leaped from single-taxon detectors to cross-taxa foundation models across 2024–2026:

- **Google `Perch 2.0` "Bittern Lesson" & underwater transfer**: Playing on Sutton's classic *Bitter Lesson*, the **"Bittern Lesson"** shows that supervising a network to distinguish over ten thousand fine-grained terrestrial bird and wildlife calls forces it to keep a full-rank, high-dimensional acoustic embedding space—letting it outperform coarse models even on unseen marine mammals. `Perch 2.0` (`2508.04665`) pretrains across **`14,597` terrestrial species** via fine-grained supervision, self-distillation, and prototype learning, beating baselines on most underwater tasks via linear probes (`2512.03219`). `E20-09` illustrates this in 16D: effective rank $r_{\mathrm{eff}} = (\sum_j \sigma_j^2)^2 / \sum_j \sigma_j^4$ counts how many of the `16` axes truly carry signal—staying at **`16.00`** for equal singular values versus collapsing to **`2.18`** (`2.18259`) under a coarse two-axis spectrum (two `1`s, fourteen `0.08`s), dropping unseen-marine `5-shot` accuracy by **`43.33 pp`** from **`98.67%`** (`148/150`) to **`55.33%`** (`83/150`).
- **Google `DolphinGemma` (2025)**: Built by Google, Georgia Tech, and the Wild Dolphin Project (~**`400M`** parameters), `DolphinGemma` tokenizes wideband underwater Atlantic spotted dolphin signature whistles and burst pulses via **SoundStream** for sequence modeling and controlled signal generation on **Pixel**-powered **CHAT** underwater hardware—positioned as a marine bioacoustics research assistant, *not* a "dolphin natural-language translator."
- **Three ecological SSL & benchmark pillars (`animal2vec`, `BirdMAE`, `AVEX`)**: **`animal2vec`** (`2406.01253`) runs raw-waveform SSL on sparse noisy recordings and releases `MeerKAT`; **`BirdMAE`** (`2504.12880`) pairs domain MAE with prototype probes on **`BirdSet`** (`2403.10380`, `520k+` focal clips & 8 far-field soundscape tests with $1/r^2$ attenuation and `> 90%` negative frames); and Earth Species Project's **`AVEX`** (`2508.11845`, 26 benchmarks) joins **`NatureLM-audio`** (`2411.07186`) and **`BEANS-Next`** (`2610.10663`, `45` tasks, `37,718` samples) in advancing open audio–language wildlife QA.

<a name="sec-20-3-3"></a>

### 20.3.3 Core Equation 4: Rolling-Bearing Outer-Race Frequency BPFO (Contact Angle $\alpha_c$) and Hilbert Envelope Demodulation

> **Interdisciplinary Physics Primer: The "AM Radio" Analogy for BPFO and $\mathrm{pAUC}_{0.1}$**
>
> A bearing cage revolves at roughly half shaft speed; each ball rolling across an outer-race spall strikes a `3.4 kHz` metal bell `107.3` times per second—high-frequency structural resonance is the carrier, and periodic strikes form its AM envelope. Direct low-frequency FFT gets buried under shaft hum, so we bandpass-filter the "bell," extract its Hilbert envelope, subtract DC, and FFT the envelope to expose fault lines. Factory alarms evaluate partial ROC area over $\mathrm{FPR}\in[0, p]$ ($p=0.1$), because `> 10%` false alarms make operators mute alerts. Why does random guessing still score `0.50` when the x-axis is only `0.1` wide? Industry adopts **McClish standardization**:

$$\mathrm{pAUC}_p = \frac{1}{2}\!\left(1 + \frac{\mathrm{AUC}_{\mathrm{raw}}(p) - p^2/2}{p - p^2/2}\right)$$

> **Symbol Gloss**: Here $p$ is the FPR cap (`0.1` in DCASE) and $\mathrm{AUC}_{\mathrm{raw}}(p)$ is raw area under the ROC curve over $[0, p]$. Maximum area in that strip is $p$ (`0.1`) while the random diagonal encloses triangle area $p^2/2$ (`0.005`); linearly rescaling $[p^2/2,\, p]$ onto $[0.5,\, 1.0]$ preserves the intuitive `0.50` chance floor and `1.00` perfect ceiling.

From pure-rolling kinematics (average of fixed outer-race and spinning inner-race surface speeds times ball count $N_b$), Ball Pass Frequency Outer-race (**BPFO**) with contact angle $\alpha_c$ (avoiding azimuth/phase $\phi$) is:

$$\mathrm{BPFO} = \frac{N_b}{2}\,f_{\mathrm{shaft}}\left(1 - \frac{d_b}{D_p}\cos\alpha_c\right) \tag{20-12}$$

> **Geometry Discount Intuition**: Balls orbit at roughly half shaft speed, yet roll along an inner race smaller than pitch diameter $D_p$, discounting the pure $\frac{N_b}{2}f_{\mathrm{shaft}}$ rate slightly by $(1 - \frac{d_b}{D_p}\cos\alpha_c)$.

| Symbol | Role | Plain Meaning | Dimension, Unit & Range |
|---|---|---|---|
| $N_b$ | Input | Number of rolling balls in the bearing | Positive integer (`9` for common deep-groove bearings) |
| $f_{\mathrm{shaft}}$ | Input | Shaft rotational frequency ($\mathrm{RPM} / 60$) | `Hz` (`1,800 RPM` $\Rightarrow$ `30.0 Hz`) |
| $d_b,\ D_p$ | Input | Ball diameter and bearing pitch diameter | `mm`, $0 < d_b < D_p$ |
| $\alpha_c$ | Input | Nominal ball–raceway contact angle (distinct from $\phi$) | Degrees/radians (`0°` for deep-groove bearings) |
| $\mathrm{BPFO}$ | Target | Outer-race ball-pass impact frequency | `Hz` (light-load slip shifts measured peaks `1%–3%`) |

How does Hilbert demodulation strip the high-frequency carrier? The bandpass bell ring looks like $A(t)\cos(\omega_c t)$; the Hilbert transform $\mathcal{H}\{\cdot\}$ shifts that cosine cleanly by $90^\circ$ into $A(t)\sin(\omega_c t)$, so forming analytic signal $z_a[n] = x_{\mathrm{bp}}[n] + \mathrm{j}\mathcal{H}\{x_{\mathrm{bp}}\}[n]$ and taking modulus $\sqrt{A^2\cos^2 + A^2\sin^2} = A(t)$ peels off the `3.4 kHz` carrier and leaves only the `107.3 Hz` impact envelope. Subtracting mean from $e[n] = |z_a[n]| - \bar{e}$ and running FFT measures `1× / 2× BPFO` SNR alongside waveform **excess kurtosis** $\kappa_{\mathrm{ex}} = \frac{1}{N}\sum_{n}((x[n]-\bar{x})/\sigma_x)^4 - 3 = \kappa_{\mathrm{raw}} - 3$.

> **30-Second Hand Check & Real CWRU SKF 6205 Verification**:
>
> 1. **Standard teaching parameters (`E20-10`)**: With $N_b=9, f_{\mathrm{shaft}}=30.0\ \mathrm{Hz}\ (1{,}800\ \mathrm{RPM}), d_b=8.2\ \mathrm{mm}, D_p=40.0\ \mathrm{mm}, \alpha_c=0^\circ$, $\mathrm{BPFO} = 4.5\times 30.0\times(1 - 0.205) = \mathbf{107.325\ \mathrm{Hz}}$. `2–6.5 kHz` Hilbert demodulation locks **`107.422 Hz`**, lifting `1×` SNR from `6.52 dB` to **`38.60 dB`** (`2×`: `33.74 dB`) and $\kappa_{\mathrm{ex}}$ from `-0.490` to `+1.135`.
> 2. **Real industrial data (CWRU SKF 6205-2RS JEM drive-end, 0 HP / `1,796 RPM`)**: This repository ships authentic Case Western Reserve University `48 kHz` vibration captures (anti-aliased to `16 kHz` WAV; metadata in `scene_sources.json`). Healthy baseline **`97.mat`** (`ind_machine_healthy_real.wav`) shows near-Gaussian vibration ($\kappa_{\mathrm{raw}} = \mathbf{2.79}$, $\kappa_{\mathrm{ex}} = -0.21$, raw RMS `0.07269 g`). By contrast, `0.007 in` outer-race fault **`135.mat`** (`ind_machine_fault_real.wav`) spikes raw RMS `17.31×` to `1.25792 g`, drives raw kurtosis to $\kappa_{\mathrm{raw}} = \mathbf{6.73}$ ($\kappa_{\mathrm{ex}} = +3.73$), and locks its Hilbert envelope peak at **`107.75 Hz` (~`107.8 Hz`)**—hitting SKF 6205's theoretical **`BPFO = 107.3 Hz`** at `1,796 RPM` cleanly!

<details data-pdf-mode="open-compact"><summary>Derivation &amp; Proof: Pure-Rolling Cage Kinematics and One-Sided Analytic Filtering</summary>

1. **Cage kinematics**: With stationary outer race ($v_{\mathrm{out}} = 0$) and inner-race contact radius $R_{\mathrm{in}} = (D_p - d_b\cos\alpha_c)/2$, inner surface speed is $v_{\mathrm{in}} = \pi f_{\mathrm{shaft}}(D_p - d_b\cos\alpha_c)$. Without slip, cage speed $v_{\mathrm{cage}} = v_{\mathrm{in}}/2$ divided by circumference $\pi D_p$ yields $f_{\mathrm{cage}} = \frac{f_{\mathrm{shaft}}}{2}(1 - \frac{d_b}{D_p}\cos\alpha_c)$; multiplying by $N_b$ gives Eq. `(20-12)`.
2. **Analytic envelope & DC removal**: Doubling positive `[2.0, 6.5] kHz` FFT bins and zeroing negative frequencies yields $z_a[n]$ via inverse FFT; subtracting $\bar{e}$ prevents `0 Hz` Hann sidelobes from burying low-frequency BPFO peaks.

</details>

> **Failure Boundary**: Light-load ball slip or non-stationary variable shaft speeds smear fixed-frequency BPFO lines by `1%–3%`, requiring angular order tracking or unsupervised deep acoustic representations.

![Figure 20-SVG3: Rolling-Bearing Outer-Race Fault BPFO Cross-Section and Hilbert Envelope Demodulation Chain (1,796 RPM CWRU SKF 6205)](../figures_en/svg/svg_ch20_bearing_bpfo_envelope.svg)

**Three Questions to Read Figure 20-SVG3 (Left vs. Right Panels)**:

- **(1) What do left panel `(a)`'s cross-section and CWRU kurtosis card show?** An SKF 6205 bearing with $N_b = 9$ balls excites `2–6.5 kHz` shocks every time a ball crosses the 6-o'clock outer-race spall (theoretical $\mathrm{BPFO} = 107.3\ \mathrm{Hz}$ at `1,796 RPM`); the bottom card contrasts real CWRU `97.mat` (healthy `Kurt = 2.79`) against `135.mat` (fault `Kurt = 6.73`, a `2.41×` jump).
- **(2) Why does right panel `(b)` follow "HF bandpass → Hilbert envelope → envelope FFT" instead of raw low-frequency FFT?** The `107.3 Hz` impact cadence rides on `2–6.5 kHz` structural resonance while shaft hum buries raw low frequencies; Step (1) isolates the `3.4 kHz` ringing bursts ($T \approx 9.28\ \mathrm{ms}$), and Step (2) extracts $|z(t)|$ to strip the carrier.
- **(3) What diagnostic proof does Step (3) provide, and where is the controlled synthetic check?** Across `0–360 Hz`, red `135.mat` peaks at **`107.8 Hz`** (`0.5 Hz` from theory) with crisp `2× (215.6 Hz)` and `3× (323.4 Hz)` harmonics, while green dashed `97.mat` stays flat; for controllable damage-level verification in pure NumPy, run [`E20-10`](#e20-10).

<a name="sec-20-3-4"></a>

### 20.3.4 DCASE Task 2 Operating-Regime Shift Inflation, Dual-Center Adaptation, and Dual-Mic Noise Cancellation

Factories rarely gather fault recordings before breakdowns, so **DCASE Task 2** frames **Unsupervised Anomalous Sound Detection (UASD)** trained strictly on normal audio. Modern systems extract embeddings $\mathbf{z} \in \mathbb{R}^{D}$ (`PANNs / Audio-MAE / BEATs / EAT`) and compute two complementary anomaly scores:

- **Regularized Mahalanobis distance $d_M^2$**: Squeezes the elongated normal-data ellipsoid back into a unit sphere by dividing each axis by its normal variance, then measures distance from center; even a tiny shift along an ordinarily motionless quiet axis divides by near-zero variance and triggers an alarm immediately.
- **PCA-AE reconstruction error $e_{\mathrm{AE}}$**: Lays down a "normal floor" spanned by the top-$r$ principal directions $\mathbf{V}_r$ (projector $\mathbf{V}_r\mathbf{V}_r^\top$); $e_{\mathrm{AE}}$ is the squared residual height of a new sample dropping off that floor.

$$d_M^2(\mathbf{z};\,\boldsymbol{\mu}_{\mathrm{src}}, \boldsymbol{\Sigma}_{\mathrm{src}}) = (\mathbf{z} - \boldsymbol{\mu}_{\mathrm{src}})^\top \bigl(\boldsymbol{\Sigma}_{\mathrm{src}} + \varepsilon \mathbf{I}\bigr)^{-1} (\mathbf{z} - \boldsymbol{\mu}_{\mathrm{src}}), \qquad e_{\mathrm{AE}}(\mathbf{z}) = \big\|(\mathbf{I} - \mathbf{V}_r\mathbf{V}_r^\top)(\mathbf{z} - \boldsymbol{\mu}_{\mathrm{src}})\big\|_2^2 \tag{20-13}$$

Here $\boldsymbol{\mu}_{\mathrm{src}}$ and $\boldsymbol{\Sigma}_{\mathrm{src}}$ denote the source-domain normal embedding mean and covariance, $\varepsilon > 0$ is the covariance regularizer, and $\mathbf{V}_r\in\mathbb{R}^{D\times r}$ is the top-$r$ source PCA basis. Setting $\tilde{\boldsymbol{\Sigma}}_{\mathrm{src}} = \boldsymbol{\Sigma}_{\mathrm{src}} + \varepsilon \mathbf{I}$, a load or speed change shifts target normal embeddings to $\mathbf{z}_{\mathrm{tgt}} = \boldsymbol{\mu}_{\mathrm{src}} + \boldsymbol{\delta}_{\mathrm{dom}} + \boldsymbol{\eta}$ ($\mathbb{E}[\boldsymbol{\eta}] = \mathbf{0}$), inflating expected Mahalanobis score cleanly as:

$$\begin{aligned}
\mathbb{E}\!\left[d_M^2(\mathbf{z}_{\mathrm{tgt}};\,\boldsymbol{\mu}_{\mathrm{src}}, \boldsymbol{\Sigma}_{\mathrm{src}})\right]
&= \mathbb{E}\!\left[(\boldsymbol{\delta}_{\mathrm{dom}} + \boldsymbol{\eta})^\top \tilde{\boldsymbol{\Sigma}}_{\mathrm{src}}^{-1} (\boldsymbol{\delta}_{\mathrm{dom}} + \boldsymbol{\eta})\right] \\
&= \underbrace{\mathbb{E}\!\left[\boldsymbol{\eta}^\top \tilde{\boldsymbol{\Sigma}}_{\mathrm{src}}^{-1}\boldsymbol{\eta}\right]}_{d_{\mathrm{base}}^2} + 2\,\boldsymbol{\delta}_{\mathrm{dom}}^\top \tilde{\boldsymbol{\Sigma}}_{\mathrm{src}}^{-1}\underbrace{\mathbb{E}[\boldsymbol{\eta}]}_{\mathbf{0}} + \underbrace{\boldsymbol{\delta}_{\mathrm{dom}}^\top \tilde{\boldsymbol{\Sigma}}_{\mathrm{src}}^{-1}\boldsymbol{\delta}_{\mathrm{dom}}}_{\Delta_{\mathrm{shift}}}
\end{aligned} \tag{20-14}$$

| Symbol | Role | Plain Meaning | Dimension, Unit & Range |
|---|---|---|---|
| $\mathbf{z},\ \mathbf{z}_{\mathrm{tgt}}$ | Input | Frame-pooled machine embedding & shifted target normal embedding | $\mathbb{R}^D$ (`E20-11`: $D=12$) |
| $\boldsymbol{\mu}_{\mathrm{src}},\ \tilde{\boldsymbol{\Sigma}}_{\mathrm{src}}$ | State | Source normal mean & regularized covariance $\boldsymbol{\Sigma}_{\mathrm{src}} + \varepsilon\mathbf{I}$ | $\varepsilon > 0$ prevents singular inversion |
| $\mathbf{V}_r,\ e_{\mathrm{AE}}$ | State/Target | Source $r$-dim PCA basis & reconstruction anomaly score | $e_{\mathrm{AE}} \ge 0$, larger = more anomalous |
| $\boldsymbol{\delta}_{\mathrm{dom}},\ \Delta_{\mathrm{shift}}$ | State/Target | Load/speed regime shift vector & induced mean-score inflation | Quadratic form $\sum_j (\mathbf{u}_j^\top\boldsymbol{\delta}_{\mathrm{dom}})^2/(\lambda_j+\varepsilon)$ |
| $\hat{\boldsymbol{\mu}}_{\mathrm{tgt}},\ d_{\mathrm{adapt}}^2$ | Control/Target | Few-shot target normal mean & dual-center min Mahalanobis score | `E20-11` estimates $\hat{\boldsymbol{\mu}}_{\mathrm{tgt}}$ from `16` clips |

> **2D Toy Check for Quiet-Axis Explosion**: Suppose 2D normal data have variance $\lambda_1 = 1.0$ along Axis 1 and just $\lambda_2 = 0.01$ along quiet Axis 2. Shifting load by $\boldsymbol{\delta}_{\mathrm{dom}} = [0, 0.8]^\top$ gives squared Euclidean distance only `0.64`, yet Mahalanobis divides by `0.01` and explodes **`100×`** to `0.8² / 0.01 = 64.0`. Via spectral form $\Delta_{\mathrm{shift}} = \sum_j (\mathbf{u}_j^\top\boldsymbol{\delta}_{\mathrm{dom}})^2/(\lambda_j+\varepsilon)$, quiet axes drive `E20-11`'s theoretical inflation to **`62.58`** (empirical `60.17`), plunging unadapted $\mathrm{pAUC}_{0.1}$ from `1.0000` to **`0.6957`**.

For **DCASE 2024–2025 First-Shot**, estimating target center $\hat{\boldsymbol{\mu}}_{\mathrm{tgt}}$ from a few normal clips and taking the dual-center minimum removes regime bias:

$$d_{\mathrm{adapt}}^2(\mathbf{z}) = \min\!\Bigl(d_M^2(\mathbf{z};\,\boldsymbol{\mu}_{\mathrm{src}}, \boldsymbol{\Sigma}_{\mathrm{src}}),\;\; d_M^2(\mathbf{z};\,\hat{\boldsymbol{\mu}}_{\mathrm{tgt}}, \boldsymbol{\Sigma}_{\mathrm{src}})\Bigr) \tag{20-15}$$

Here $\hat{\boldsymbol{\mu}}_{\mathrm{tgt}}$ denotes the few-shot target-domain normal embedding mean (sharing source covariance $\boldsymbol{\Sigma}_{\mathrm{src}}$). Just `16` normal target clips restore Mahalanobis $\mathrm{pAUC}_{0.1}$ to **`0.9997`** (PCA-AE AUC `1.0000`) in `E20-11`. Extending to **DCASE 2026 Noise-Aware UASD** (`2606.01578`), pairing a near-field machine mic with a far-field reference mic captures ambient shop noise separately and subtracts its projection in feature or spectral space so neighboring-machine bursts are not mistaken for target faults. Dual-channel **`NA-BEATs`** hits **`70.24%`** harmonic mean, and `E20-11`'s dual-mic reference subtraction rescues single-mic $\mathrm{pAUC}_{0.1}$ from **`0.5432`** to **`0.9937`** (watch for target-fault bleed into the reference mic causing signal cancellation).

![Figure 82b: DCASE 2025 Bearing Operating-Regime Domain Shift with 16-Shot Dual-Center Adaptation and DCASE 2026 Dual-Mic Noise Cancellation pAUC](../figures_en/fig82b_ch18_industrial_dcase_shift.png)

**Three-Step Guide to Figure 82b** (`0.50` chance line; matches `E20-11`):

1. Panel `(a)` shows operating-regime shift dropping source `1.0000` by `0.3043` to `0.6957`, then `16`-shot dual-center adaptation recovering **`0.9997`**.
2. Panel `(b)` shows sudden shop noise collapsing single-mic $\mathrm{pAUC}_{0.1}$ to `0.5432`, while dual-mic reference cancellation rescues `+0.4505` to **`0.9937`**.
3. Rule of thumb: few-shot dual centers fix *machine regime shifts*; far-field reference mics fix *external workshop noise*.

> **Listen-First Box 20-B `[Authentic Field/Lab + Real-Derived Contrasts]`: Wild Nightingale, CWRU SKF 6205 Bearings & Groups D/E (Lower Volume First)**
>
> Note: Vibration papers usually quote raw kurtosis $\kappa_{\mathrm{raw}}$ (`3.0` Gaussian), whereas our NumPy kernel and `MANIFEST.json` report excess kurtosis $\kappa_{\mathrm{ex}} = \kappa_{\mathrm{raw}} - 3$ (`0` Gaussian); both conversions appear below:
>
> | Audition Clip (`16 kHz`) | Source Provenance & Gain | Quantitative Signature & Listening Focus |
> |---|---|---|
> | [`bio_birdsong_real.wav`](../assets/audio/real_voice/downloaded/bio_birdsong_real.wav) | Authentic wild nightingale (CC0, `44.1→16 kHz`) | Spectral centroid `4,235.0 Hz`, **`62.66%`** energy in `4–8 kHz`, $\kappa_{\mathrm{raw}} = 8.99$ ($\kappa_{\mathrm{ex}} = +5.99$) |
> | [`ind_machine_healthy_real.wav`](../assets/audio/real_voice/downloaded/ind_machine_healthy_real.wav) | **Authentic CWRU `97.mat`** (SKF 6205 healthy) | 0 HP / `1,796 RPM` steady hum: $\kappa_{\mathrm{raw}} = \mathbf{2.79}$ ($\kappa_{\mathrm{ex}} = -0.21$), raw RMS `0.07269 g` |
> | [`ind_machine_fault_real.wav`](../assets/audio/real_voice/downloaded/ind_machine_fault_real.wav) | **Authentic CWRU `135.mat`** (outer-race fault) | `0.007 in` spall: $\kappa_{\mathrm{raw}} = \mathbf{6.73}$ ($\kappa_{\mathrm{ex}} = +3.73$), envelope peak **`107.8 Hz`** hits `BPFO = 107.3 Hz` |
> | [`ch19_birdsong_fm_chirp.wav`](../codes/chapters/ch19/audio/ch19_birdsong_fm_chirp.wav) / [`ch19_birdsong_aliased_8k.wav`](../codes/chapters/ch19/audio/ch19_birdsong_aliased_8k.wav) | Derived from `bio_birdsong_real.wav` (shared gain `1.0000`) | Original `4 kHz+` energy **`90.01%`** (`-18.27 dBFS`); un-filtered `8 kHz` drops `4 kHz+` to **`0.0%`** (`-18.32 dBFS`), folding chirps down into phantom low tones |
> | [`ch19_bearing_healthy.wav`](../codes/chapters/ch19/audio/ch19_bearing_healthy.wav) / [`ch19_bearing_fault_bpfo.wav`](../codes/chapters/ch19/audio/ch19_bearing_fault_bpfo.wav) | Derived from CWRU `97.mat` / `135.mat` (shared gain `1.0366`) | Healthy BPFO `1×` SNR `8.03 dB`, $\kappa_{\mathrm{ex}} = -0.20$ (`-15.14 dBFS`); fault derives directly from authentic CWRU outer-race spall vibration with intrinsic `107.3 Hz` metallic impacts, jumping SNR to **`51.97 dB`**, $\kappa_{\mathrm{ex}} = +3.70$ (`-15.26 dBFS`) |

<a name="sec-20-3-5"></a>

### 20.3.5 Five Milestone Pillars in Bioacoustics & Industrial Anomaly Detection

Five pillars anchor ecological and factory acoustics (`PANNs / BirdNET / BioLingual / EAT` and `L25` license notes in [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md) and the [Ecosystem & Compliance Atlas](../site_en/ecosystem.html)):

| Milestone Pillar | Source & Year | Core Architecture & Training | Breakthrough & Selection Takeaway |
|---|---|---|---|
| **Google `Perch 2.0` & `DolphinGemma`** | `2508.04665` / `2512.03219` / Google–WDP 2025 | `14,597`-species fine-grained supervision + prototype self-distillation; ~`400M` Gemma + SoundStream on dolphin whistles/pulses | Terrestrial embeddings transfer few-shot underwater ("Bittern Lesson"); `DolphinGemma` runs on Pixel + CHAT for dolphin sequence research (not translation) |
| **`animal2vec`, `BirdMAE` & `AVEX`** | `2406.01253` / `2504.12880` / `2508.11845` | Sparse raw-waveform SSL (`MeerKAT`), `BirdSet` (`520k`) MAE + prototypes, 26-benchmark cross-taxa encoder | Beats general AudioSet pretraining under far-field low SNR, overlapping species & rare-call imbalance |
| **`NatureLM-audio` & `BEANS-Next`** | `2411.07186` (2024) / `2610.10663` (2026) | Tuned BEATs + Llama-3.1-8B open QA; `BEANS-Next` spans `45` tasks, `37,718` items | Opens unseen-species audio–language QA (`BEANS-Zero`); `L25`: MIT code, CC-BY-NC-SA-4.0 + Llama-3.1 weights |
| **DCASE 2024–2026 Task 2 & `NA-BEATs`** | `2406.07250` / `2506.10097` / `2606.01578` | First-Shot dual-center adaptation $\to$ 2026 dual-mic noise-aware UASD (**`NA-BEATs`**) | Eliminates per-machine tuning; **`NA-BEATs`** hits **`70.24%`** harmonic mean; combine regime recalibration with dual-mic denoising |
| **`FD-LLM` / `AeroGPT` & CWRU SKF 6205** | `2412.01218` / `2506.16225` / CWRU data | Spectral vibration alignment + diagnostic LLMs; real SKF 6205 (`97.mat` vs. `135.mat`) HF envelope check | Moves from scalar anomaly scores to natural-language root-cause reasoning; real `107.8 Hz` peak & $\kappa_{\mathrm{raw}}$ `2.79 → 6.73` prove physical front ends remain vital |

> **Failure Boundary**: Downsampling to `8 kHz` without anti-aliasing folds `> 4 kHz` calls downward; even at `16 kHz`, `80`-Mel's `6.7×` broadening at `6 kHz` blurs harmonics and bearing sidebands. Single-domain UASD covariance models fail $\mathrm{pAUC}_{0.1}$ under load changes or neighboring-machine noise unless paired with few-shot target centers and far-field reference mics.

---

<a name="sec-20-4"></a>

## 20.4 Domain-Shift Selection Matrix and 11 Zero-GPU Exercises (E20-01 – E20-11)

<a name="sec-20-4-1"></a>

### 20.4.1 Three Interdisciplinary Domain-Shift Selection & Failure-Boundary Matrix

| Domain-Shift Axis | Broken Speech Assumption | One-Sentence Falsifiable Failure Boundary | Engineering Countermeasure |
|---|---|---|---|
| **Axis II: Accessibility & Clinical** | Fluent pace, `600 ms` silence = done, unbiased mics | `600 ms` VAD chops `> 70%` of stuttered blocks; `30 s` window clips slow dysarthria; device confounding inflates AUC `> 0.85` | Syntax–SED adaptive hangover + personalization; speaker/device/site triple split + within-class orthogonal projection |
| **Axis III: Neural & Articulatory** | Airborne pressure wave, utterance buffering OK | Utterance ECoG stalls `> 3.5 s`; unregularized AAI inflates noise `> 2.8×`; ungated inner speech leaks private thought | **`10 ms` microarrays** / `80 ms` ECoG + **mental-password gate**; SPARC 2nd-diff smoothing & `4.5 Hz` Sylber 2.0 |
| **Axis IV: Bio & Industrial** | Energy in `80 Hz–8 kHz`, stationary single mic | `80-Mel` widens `6.7×` at `6 kHz`, `8 kHz` folds birdsong; unadapted regime shift sinks DCASE $\mathrm{pAUC}_{0.1} < 0.70$ | `>= 32 kHz` + `Perch 2.0 / DolphinGemma / BirdMAE`; Hilbert envelope + dual-center adaptation & `NA-BEATs` dual-mic |

<a name="sec-20-4-2"></a>

### 20.4.2 11 Zero-GPU Exercises (E20-01 – E20-11: 5 Core Required + 6 Extended)

All 11 exercises run via pure-NumPy kernel [`tonal_clinical_bio_toy.py`](../codes/chapters/ch19/core/tonal_clinical_bio_toy.py) and runner [`chapter19_experiments.py`](../codes/chapters/ch19/chapter19_experiments.py) in `< 0.1 s`, verifying all 10 deterministic WAVs (8 real-derived + 2 synthetic cough/wheeze; 2 Mandarin tone clips in Ch. 3 §3.3.4):

```bash
.venv/bin/python -m codes.chapters.ch19.chapter19_experiments
.venv/bin/python -m codes.chapters.ch19.examples.generate_ch19_audio --check
```

| Exercise Tier | Core Required (5) | Extended (6) | Core Training Objective |
|---|---|---|---|
| **[T1 Warm-Up]** | [E20-02](#e20-02), [E20-05](#e20-05) | — | Dysarthric VSA/FCR & 30 s cutoff; 80 ms ECoG / 10 ms microarray latency |
| **[T2 Derivation]** | [E20-01](#e20-01) | [E20-07](#e20-07), [E20-08](#e20-08) | Stuttering `erfc` cutoff, Sylber 2.0 bitrate, Mel broadening & Nyquist fold |
| **[T3 Experiment ★]** | [E20-10](#e20-10) | [E20-03](#e20-03), [E20-04](#e20-04), [E20-09](#e20-09) | Device deconfounding, respiratory probes, Perch transfer, BPFO & CWRU |
| **[T4 System ★]** | [E20-06](#e20-06) | [E20-11](#e20-11) | Ill-conditioned SPARC Sylvester inversion, DCASE dual-center & dual-mic |

> **Legend**: Exercises follow strict monotonic order `E20-01` – `E20-11`, with `★` marking `[T3 Experiment]` and `[T4 System]` challenges; complete the 5 core exercises first, then pick from the 6 extended problems.

<a id="e20-01"></a>

#### E20-01: `[T2 Derivation · Hand & Script]` Stuttering Silent-Block Fixed-VAD Cutoff vs. Adaptive Hangover Rescue

**Prompt**: `200` stuttered blocks follow $\ln T_{\mathrm{block}} \sim \mathcal{N}(6.75, 0.45^2)$ (`ms`, median ~`854 ms`). Compute theoretical cutoff rates at `600 ms` and `1,800 ms` via Eq. `(20-1)`; then apply Eq. `(20-2)` ($T_{\mathrm{base}}=600\ \mathrm{ms}$, $\Delta T_{\max}=1{,}400\ \mathrm{ms}$, $\alpha_{\mathrm{sed}}=0.5$, mid-sentence $p_{\mathrm{cont}}\in[0.68,0.96]$, $s_{\mathrm{disf}}\in[0.55,0.95]$) and check fluent end-of-sentence hangover ($p_{\mathrm{cont}}=0.05, s_{\mathrm{disf}}=0$).

<details><summary>Reference Solution</summary>

1. **Theory**: At `600 ms`, $(\ln 600 - 6.75)/(0.45\sqrt{2}) \approx -0.5548 \implies$ **`78.37%`** cutoff (`1,500 ms`: `10.5358%`); at `1,800 ms`, argument `+1.1715` lowers cutoff to **`4.88%`**.
2. **Script check**: Across `200` draws, fixed `600 ms` cuts `150` (**`75.0%`**) and `1,500 ms` cuts `20` (`10.0%`); adaptive gating averages `1,989.18 ms` and cuts only `9` (**`4.5%`**), rescuing **`94.0%`** of premature cutoffs while holding fluent turn-ends to $600 + 1400\times 0.05 = \mathbf{670.0\ \mathrm{ms}}$.

</details>

<a id="e20-02"></a>

#### E20-02: `[T1 Warm-Up · Hand & Script]` Dysarthric VSA Collapse, FCR Elevation, and 30 s Window Audit

**Prompt**: Healthy adult formants are `/a/(730, 1090)`, `/i/(270, 2290)`, `/u/(300, 870)` (`Hz`); moderate dysarthria compresses to `/a/(580, 1260)`, `/i/(380, 1790)`, `/u/(400, 1140)`. (1) Compute VSA, area loss `%`, and FCR via Eq. `(20-3)`; (2) compare `35`-word durations at `140 WPM` vs. `48 WPM` and `30 s` clipping loss.

<details><summary>Reference Solution</summary>

1. **VSA & FCR**: Healthy $\mathrm{VSA} = \mathbf{308{,}600.0\ \mathrm{Hz}^2}$, $\mathrm{FCR} = 2530/3020 \approx \mathbf{0.8377}$; dysarthric $\mathrm{VSA} = \mathbf{59{,}700.0\ \mathrm{Hz}^2}$, $\mathrm{FCR} = 3180/2370 \approx \mathbf{1.3418}$—an **`80.65%`** collapse (degenerate `(500, 1500)` gives exact `VSA = 0, FCR = 2.0`).
2. **30 s audit**: `140 WPM` finishes in `15.0 s` intact; `48 WPM` stretches to **`43.75 s`**, so a hard `30 s` cap discards **`31.43%`** of trailing words.

</details>

<a id="e20-03"></a>

#### E20-03: `[T3 Experiment · Zero-GPU Simulation]` ★ Clinical Device Confounding and Orthogonal Deconfounding

**Prompt**: In a `400`-train / `400`-test clinical simulation (pathology effect `0.55`, training device-label correlation `0.90`, device shift `3.2`), evaluate naive ridge vs. Eq. `(20-5)` within-class projection across random confounded, device-balanced, and reversed-hospital splits via Eq. `(20-4)`.

<details><summary>Reference Solution</summary>

| Model | Confounded AUC | Device Leakage AUC | Balanced AUC | Reversed-Hospital AUC |
|---|---:|---:|---:|---:|
| Naive ridge classifier | **`0.8646`** | **`0.9850`** | `0.4786` | `0.1067` |
| Within-class orthogonal projection | `0.5343` | `0.5763` | **`0.5879`** | **`0.5559`** |

Naive ridge exploits hardware shortcuts and inverts on reversed hospitals (`0.1067`); Eq. `(20-5)` strips within-class device shifts and restores both cross-site tests above chance.

</details>

<a id="e20-04"></a>

#### E20-04: `[T3 Experiment · Zero-GPU Probe]` ★ Dry-Cough Impulses vs. Narrowband Expiratory Wheeze Probes

**Prompt**: On the `16 kHz` loudness-calibrated synthetic dry-cough and wheeze waveforms (shared gain `0.9171`, `4.22 dB` RMS spread), extract excess kurtosis $\kappa_{\mathrm{ex}}$, crest factor, spectral flatness, and narrowband peak-to-median ratio (`dB`).

<details><summary>Reference Solution</summary>

| Respiratory Sound | Excess Kurtosis $\kappa_{\mathrm{ex}}$ | Crest Factor | Spectral Flatness | Narrowband Peak-to-Median (`dB`) |
|---|---:|---:|---:|---:|
| Synthetic dry cough bursts | **`33.247`** | **`13.298`** | **`0.4535`** | `18.066 dB` |
| Synthetic expiratory wheeze | **`-0.452`** | `2.442` | `0.0001` | **`75.659 dB`** |

Dry cough is a broadband transient (high $\kappa_{\mathrm{ex}}$, crest, flatness); wheeze is continuous ~`450 Hz` tonal oscillation (negative $\kappa_{\mathrm{ex}}$, near-zero flatness, huge tonal peak).

</details>

<a id="e20-05"></a>

#### E20-05: `[T1 Warm-Up · Hand & Script]` 80 ms Causal ECoG vs. Utterance Buffering and 10 ms Microarray Latency

**Prompt**: An ECoG pipeline has fixed backend stages: encoder `28 ms`, transducer `22 ms`, vocoder `45 ms`, playback buffer `35 ms`. Compare `80 ms` causal streaming, `500 ms` sliding window, and `3,500 ms` utterance buffering via Eqs. `(20-6)`–`(20-7)` in onset latency, speedup, serial $\mathrm{RTF}_{\mathrm{causal}}$, and ratio to the `5 ms` hearing-aid wall, alongside **`10 ms` intracortical BCI (Wairagkar 2025)**.

<details><summary>Reference Solution</summary>

Fixed backend sums to `130.0 ms` (`chapter19_experiments.py` verifies `80 ms ECoG` vs. `3,500 ms` batch):

| BCI Speech Mode | Hop / Utterance Wait | End-to-End Onset | Speedup vs. Batch | Ratio to `5 ms` Wall |
|---|---:|---:|---:|---:|
| Utterance batch (`3.5 s`) | `3,500 ms` | **`3,630.0 ms`** | `1.00×` | `726.0×` |
| `500 ms` sliding quasi-stream | `500 ms` | `630.0 ms` | `5.76×` | `126.0×` |
| `80 ms` causal ECoG (script baseline) | `80 ms` | **`210.0 ms`** | **`17.29×`** | **`42.0×`** |
| **`10 ms` microarray BCI (Wairagkar 2025)** | `10 ms` hop | **`10 ms` class (E2E)** | `~363×` (cross-pipeline scale) | **`2.0×`** (live pitch & singing) |

Note: At `80 ms`, serial $\mathrm{RTF}_{\mathrm{causal}} = (28+22+45)/80 = \mathbf{1.1875} > 1$ requires 3-stage pipelining (slowest stage `45 ms < 80 ms` keeps queues bounded); `~363×` compares `3,630 ms / 10 ms` across architectures because `Wairagkar (2025)` uses a lightweight direct causal vocoder without the `130 ms` ECoG backend.

</details>

<a id="e20-06"></a>

#### E20-06: `[T4 System · Derivation & Zero-GPU]` ★ Ill-Conditioned SPARC AAI and Second-Difference Kinematic Smoothing

**Prompt**: On `1.0 s`, `50 Hz` ($T=50$) 4-channel smooth kinematics (`2–4.5 Hz`) with forward matrix $\mathbf{A}\in\mathbb{R}^{6\times 4}$ having singular values `(1.5, 0.9, 0.35, 0.06)` and `0.08`-std Gaussian observation noise, compare unregularized least squares ($\lambda_{\mathrm{kin}}=0$) vs. smoothed Eq. `(20-8)`–`(20-10)` ($\lambda_{\mathrm{kin}}=0.35$) in $\kappa(\mathbf{A})$, RMSE reduction, and KKT residual.

<details><summary>Reference Solution</summary>

1. **Condition number**: $\kappa(\mathbf{A}) = 1.5/0.06 = \mathbf{25.0}$; unregularized inversion amplifies noise `16.7×` along the smallest singular axis, pushing RMSE to **`0.7590`**.
2. **Spectral decoupling & KKT**: Transposing row equations splits `(20-9) → (20-10)` into `50` independent `4×4` SPD solves; at $\lambda_{\mathrm{kin}}=0.35$, KKT gradient norm is **`8.56e-12`** and RMSE drops **`2.88×`** to **`0.2640`**.

</details>

<a id="e20-07"></a>

#### E20-07: `[T2 Derivation · Hand & Script]` SPARC (50 Hz) vs. Sylber 2.0 (4.5 Hz) 60-Second Sequence & Bitrate Ledger

**Prompt**: Compare `60 s` of speech across `50 Hz` HuBERT (`9 bits/frame`), `50 Hz` SPARC (`14` standard / `17` extended channels at `8 bits`), `12.5 Hz` Mimi (`8` codebooks, `1.10 kbps`), and `4.5 Hz` Sylber 2.0 (`12 bits/unit`).

<details><summary>Reference Solution</summary>

| Representation | Frame / Unit Rate | Steps per 60 s | Compression vs. `50 Hz` | Estimated Bitrate |
|---|---:|---:|---:|---:|
| `50 Hz` SSL (HuBERT) | `50.0 Hz` | `3,000` | `1.00×` | `450.0 bps` |
| `50 Hz` SPARC (14ch / 17ch) | `50.0 Hz` | `3,000` | `1.00×` | `5,600.0 bps` (17ch `6,800.0 bps`) |
| `12.5 Hz` Mimi (8 codebooks) | `12.5 Hz` | `750` | `4.00×` | `1,100.0 bps` |
| `4.5 Hz` Sylber 2.0 | `4.5 Hz` | **`270`** | **`11.11×`** | **`54.0 bps`** |

</details>

<a id="e20-08"></a>

#### E20-08: `[T2 Derivation · Hand & Script]` Birdsong/Ultrasound Nyquist Fold-Back and 80-Mel Broadening Theorem

**Prompt**: (1) Compute `80`-Mel (`0–8 kHz`) bandwidth $\Delta f(f)$ at `300 / 6,000 / 7,500 Hz`, the `6 kHz / 300 Hz` broadening ratio, and `256`-Mel `32 kHz` (`f_max = 16 kHz`) width at `6,000 Hz` via Eq. `(20-11)`; (2) compute aliased frequencies for `6.2 kHz` birdsong at `8 kHz` and `45 kHz` bat ultrasound at `16 kHz`.

<details><summary>Reference Solution</summary>

1. **Mel broadening**: $m(8000) \approx 2840.02\ \mathrm{mel}$, $\Delta m = 2840.02/81 \approx 35.06\ \mathrm{mel}$. Widths are `31.11 Hz` (`300 Hz`), **`208.44 Hz`** (`6,000 Hz`), and `255.11 Hz` (`7,500 Hz`)—exact **`6.70×`** broadening; `256`-Mel `32 kHz` narrows `6,000 Hz` to **`82.70 Hz`**.
2. **Nyquist fold-back**: $f_{\mathrm{alias}}(6200; 8000) = |6200 - 8000| = \mathbf{1{,}800.0\ \mathrm{Hz}}$ and $f_{\mathrm{alias}}(45000; 16000) = |45000 - 48000| = \mathbf{3{,}000.0\ \mathrm{Hz}}$.

</details>

<a id="e20-09"></a>

#### E20-09: `[T3 Experiment · Zero-GPU Simulation]` ★ Perch 2.0 "Bittern Lesson" Cross-Taxa Prototype Transfer

**Prompt**: Compare two 16D projections—fine-grained 48-species (equal nonzero singular values) vs. coarse (two `1`s, fourteen `0.08`s)—on 6 unseen marine taxa (`5` support, `25` query each), reporting effective rank, `5-shot` accuracy, and transfer gain.

<details><summary>Reference Solution</summary>

Fine-grained projection keeps effective rank **`16.00`** and reaches **`98.67%`** (`148/150`) `5-shot` accuracy; coarse projection collapses to effective rank **`2.18`** (exact `2.18259`; always substitute projection singular values $\sigma_j$—squaring them first as covariance eigenvalues $\sigma_j^2$ wrongly yields `2.00115`) and **`55.33%`** (`83/150`), yielding a **`+43.33 pp`** fine-grained transfer gain.

</details>

<a id="e20-10"></a>

#### E20-10: `[T3 Experiment · Derivation & Zero-GPU]` ★ Rolling-Bearing BPFO Calculation and Hilbert Envelope Detection

**Prompt**: For $N_b=9$, $f_{\mathrm{shaft}}=30.0\ \mathrm{Hz}$, $d_b=8.2\ \mathrm{mm}$, $D_p=40.0\ \mathrm{mm}$, $\alpha_c=0^\circ$, compute analytic $\mathrm{BPFO}$ via Eq. `(20-12)`, run `2–6.5 kHz` Hilbert demodulation on `16 kHz` synthetic healthy vs. fault (`0.72` severity) clips, report peak frequency, `1× / 2×` SNR, and $\kappa_{\mathrm{ex}}$, and compare with real CWRU SKF 6205.

<details><summary>Reference Solution</summary>

1. **Analytic BPFO**: $\mathrm{BPFO} = \frac{9}{2}\times 30.0\times(1 - \frac{8.2}{40.0}\cos 0^\circ) = 135.0\times 0.795 = \mathbf{107.325\ \mathrm{Hz}}$.
2. **Synthetic check**: Healthy `1×` SNR `6.52 dB`, $\kappa_{\mathrm{ex}} = \mathbf{-0.490}$; fault locks **`107.422 Hz`** (`< 0.1 Hz` error), lifting `1×` SNR to **`38.60 dB`**, `2×` to **`33.74 dB`**, and $\kappa_{\mathrm{ex}}$ to **`+1.135`**.
3. **Real CWRU echo**: On SKF 6205 (`1,796 RPM`), healthy `97.mat` has $\kappa_{\mathrm{raw}} = 2.79$ ($\kappa_{\mathrm{ex}}=-0.21$), while outer-race fault `135.mat` jumps to $\kappa_{\mathrm{raw}} = 6.73$ ($\kappa_{\mathrm{ex}}=+3.73$) with envelope peak `107.8 Hz` matching theoretical `107.3 Hz`.

</details>

<a id="e20-11"></a>

#### E20-11: `[T4 System · Zero-GPU Simulation]` ★ DCASE Task 2 Regime-Shift Adaptation and Dual-Mic Cancellation

**Prompt**: In 12D anisotropic embeddings (regime shift norm `3.4`, orthogonal fault norm `1.65`): (1) compare source, unadapted mixed-regime, and `16`-shot dual-center Mahalanobis $\mathrm{pAUC}_{0.1}$ and PCA-AE AUC via Eqs. `(20-13)`–`(20-15)`, checking theoretical vs. empirical shift inflation; (2) compare single-mic vs. dual-mic reference cancellation $\mathrm{pAUC}_{0.1}$ under DCASE 2026 heavy shop noise.

<details><summary>Reference Solution</summary>

1. **Regime shift & adaptation**: Source achieves Mahalanobis $\mathrm{AUC} = 1.0000$, $\mathrm{pAUC}_{0.1} = \mathbf{1.0000}$; unadapted shift inflates scores by **`62.58`** theory (`60.17` empirical), dropping $\mathrm{pAUC}_{0.1}$ to **`0.6957`** (PCA-AE AUC `0.7175`); `16`-shot dual-center adaptation restores **`0.9997`** (PCA-AE AUC **`1.0000`**).
2. **DCASE 2026 dual-mic**: Heavy noise collapses single-mic $\mathrm{pAUC}_{0.1}$ to **`0.5432`**, while far-field reference subtraction lifts it to **`0.9937`**.

</details>

---

## Further Reading & Core References

1. **Accessible Speech & Clinical Acoustics**: Project Euphonia (`arXiv:2409.09190`); UIUC Speech Accessibility Project (`arXiv:2507.22047`); Unified Stuttering SED-LLM (`arXiv:2505.22005`) & SEP-28k (`arXiv:2102.12394`); Audio-MAE (`arXiv:2207.06405`); Google HeAR (`arXiv:2403.02522`); OPERA (`arXiv:2406.16148`); RespLLM (`arXiv:2410.05361`); Cardiopulmonary Foundation Probes (`arXiv:2504.18004`, `2505.20745`); Bridge2AI-Voice & MARVEL (`arXiv:2508.20717`); Coppock et al. (2024), *Nature Machine Intelligence*, 6, 229–242.
2. **Neural BCI Speech, Inner Speech & Articulatory Coding**: Willett et al. (2023), *Nature*, 620, 1031–1036 (`doi:10.1038/s41586-023-06377-x`); Metzger et al. (2023), *Nature*, 620, 1037–1046 (`doi:10.1038/s41586-023-06443-4`); Card et al. (2024), *NEJM*, 391(7), 609–618; Littlejohn et al. (2025), *Nature Neuroscience*, 28, 902–912; **Wairagkar et al. (2025)**, *An instantaneous voice-synthesis neuroprosthesis*, *Nature*, 644, 145–152 (`doi:10.1038/s41586-025-09127-3`); **Kunz et al. (2025)**, *Inner speech in motor cortex and implications for speech neuroprostheses*, *Cell* (`doi:10.1016/j.cell.2025.06.015`); Non-invasive MEG/EEG Decoding (`arXiv:2412.17829`, `2502.17480`, `2608.18114`); Brain-to-Speech Mechanistic Probes (`arXiv:2602.01247`, `2609.31992`); Whispered-Speech EEG (`arXiv:2612.21590`); sEMG Silent Speech (`arXiv:2510.23969`, `2602.06460`, `2603.11877`); SPARC (`arXiv:2406.12998`, *IEEE JSTSP* 2024) & Sylber / 2.0 (`arXiv:2410.07168`, `2601.22306`).
3. **Bioacoustics & Ecological Foundation Models**: BirdNET (*Ecological Informatics*, 2021) & BirdSet (`arXiv:2403.10380`); BEANS / AVES / BEANS-Next (`arXiv:2210.12300`, `2210.14493`, `2610.10663`); BioLingual & NatureLM-audio (`arXiv:2308.04978`, `2411.07186`); **animal2vec & MeerKAT** (`arXiv:2406.01253`); **Bird-MAE** (`arXiv:2504.12880`); **AVEX** (`arXiv:2508.11845`); **Google Perch 2.0** (`arXiv:2508.04665`, `2512.03219`); **Google DolphinGemma** (Google / Georgia Tech / Wild Dolphin Project, 2025).
4. **Industrial Anomaly Detection & Bearing Benchmarks**: PANNs (`arXiv:1912.10211`); BEATs (`arXiv:2212.09058`) & EAT (`arXiv:2401.03497`); **DCASE Task 2 (2024–2026)** First-Shot & Noise-Aware UASD (`arXiv:2406.07250`, `2506.10097`, `2606.01578`, including dual-channel `NA-BEATs` baseline); FD-LLM (`arXiv:2412.01218`) & AeroGPT (`arXiv:2506.16225`); Case Western Reserve University (CWRU) Bearing Data Center (SKF 6205-2RS JEM `97.mat` & `135.mat`).
