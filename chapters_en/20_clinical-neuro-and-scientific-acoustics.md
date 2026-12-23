# Chapter 20: Extension IV (Elective) — Clinical Pathology, Neural Speech & Scientific Acoustics

🌐 [简体中文](../chapters/20_clinical-neuro-and-scientific-acoustics.md) ｜ **English**

> **Companion Handbooks & Browser Labs**: Check [HB-05](../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md) for the `ch19` deterministic clinical and bioacoustic WAV suite with pure-NumPy kernels and [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md) for domain datasets and compliance terms; inspect narrowband and low-bitrate formant and `f0` degradation in [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en), and contrast dysarthric or stuttered pauses against fixed-VAD premature cutoff in [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en).

> **`[★★ Interdisciplinary Scientific Acoustics Elective]` & Core-Spine Routing Note**: Two core multilingual speech modules have graduated directly into the main curriculum—**tonal $f_0$ collapse and `ToneUnit` pitch-preserving quantization** now live in **[Chapter 3 §3.3.4](03_neural-codecs-tokenizers.md#sec-3-3-4)** (Figure 80, `E03-19..20`), and **intra-sentential code-switching BPE fertility with frame-level LAL alignment** lives in **[Chapter 4 §4.2.5](04_asr-translation-speaker.md#sec-4-2-5)** (Figure 80b, `E04-19..20`). This chapter focuses cleanly on **three scientific and clinical acoustic frontiers** beyond fluent adult airborne speech: (1) accessible stuttering/dysarthria interfaces and deconfounded clinical auscultation biomarkers; (2) invasive cortical ECoG and SPARC articulatory speech neuroprostheses; and (3) ultrasonic bioacoustics and DCASE industrial rotating-machinery anomaly detection.

![Figure 138: Overview of Four Orthogonal Domain-Shift Axes Breaking Clean Adult Speech Tokenizer Inductive Biases](../figures_en/fig138_concept_four_domain_shift_axes.png)

Figure 138 anchors the governing physical law of cross-domain transfer: foundation-model generalization is bounded by whether sample rate $f_s$, filterbank resolution, endpointing hangover, and sensor physics match the physical carrier—default `600 ms` VAD truncates stuttered blocks, utterance buffering stalls neural prostheses, `8 kHz` sampling without anti-aliasing folds a `6.2 kHz` bird call, and broad high-frequency bins in a `16 kHz / 80-Mel` front end blur bearing modulation sidebands. All 11 zero-GPU experiments run via [`chapter19_experiments.py`](../codes/chapters/ch19/chapter19_experiments.py) with deterministic WAVs in [`generate_ch19_audio.py`](../codes/chapters/ch19/examples/generate_ch19_audio.py).

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures | Experiments / Exercises |
|---|---|---|---|
| Stuttering Adaptive Hangover, Dysarthric VSA & Clinical Confounds ([§20.1](#sec-20-1)) | Eq. (20-1)–Eq. (20-5) | Fig. 138, Fig. 81 | [`E20-01`](#e20-01)–[`E20-04`](#e20-04) |
| Cortical Speech Neuroprostheses, Silent sEMG & Articulatory Coding ([§20.2](#sec-20-2)) | Eq. (20-6)–Eq. (20-10) | Fig. 139 | [`E20-05`](#e20-05)–[`E20-07`](#e20-07) |
| Bioacoustic Passive Monitoring & Industrial Anomaly Detection ([§20.3](#sec-20-3)) | Eq. (20-11)–Eq. (20-15) | Fig. 82, Fig. 82b | [`E20-08`](#e20-08)–[`E20-11`](#e20-11) |

---

<a name="sec-20-1"></a>

## 20.1 Domain-Shift Axis 2: Accessible Atypical Speech, Stuttering/Dysarthria, and Clinical Acoustic Biomarkers

Even in standard Mandarin or English, speech recognition and real-time Voice Agents tuned for fluent young adults fail systematically when speakers experience stuttering, dysarthria (from Parkinson's disease, ALS, stroke, or cerebral palsy), deaf/hard-of-hearing speech, developing child vocal tracts, or aging voices. Extending this same physiological axis to non-verbal vocalizations—coughing, breathing, and cardiopulmonary auscultation—leads into promising yet trap-laden clinical health acoustic models.

<a name="sec-20-1-1"></a>

### 20.1.1 Physical and Interaction Intuition: How Default VAD and Fluent-Adult Priors Exclude Special Populations

Recall Chapter 9's full-duplex turn-taking physics: fluent human turn gaps average roughly $200\ \mathrm{ms}$, so production Voice Agents routinely tune silence endpointing (VAD / EOT) hangover timers to **$500\text{–}800\ \mathrm{ms}$** for snappy responsiveness.

For a speaker who stutters with **Silent Blocks**, however, $1.0\text{–}2.0\ \mathrm{s}$ of tense laryngeal arrest before releasing a plosive is physiologically common. Facing a rigid $600\ \mathrm{ms}$ silence cutoff, every mid-sentence block looks like turn completion, causing the assistant to barge in halfway through every sentence and rendering voice UI unusable; syllable repetitions and prolongations also trigger infinite repetition loops or hallucinations in autoregressive ASR.

Dysarthria introduces two orthogonal acoustic shifts. First, **reduced tongue and jaw excursion** collapses extreme vowels (`/a/, /i/, /u/`) toward a neutral central schwa on the $(F_1, F_2)$ formant plane, blurring phonetic boundaries. Second, **severely slowed speaking rate** stretches a 35-word utterance past $40\ \mathrm{s}$, exceeding Whisper-style fixed $30\ \mathrm{s}$ encoding windows and causing silent tail truncation or hallucinations.

> **Cross-Disciplinary First-Principles Physics: $(F_1, F_2)$ Formants and the Oral "Vowel Territory"**
>
> The human vocal tract behaves like a deformable resonant tube. The first formant $F_1$ tracks **tongue height and jaw opening**—lowering the tongue and widening the jaw raises $F_1$ (`/a/` near $730\ \mathrm{Hz}$ vs. `/i/` at $270\ \mathrm{Hz}$). The second formant $F_2$ tracks **tongue frontness**—moving the tongue forward raises $F_2$ (`/i/` near $2{,}290\ \mathrm{Hz}$ vs. back vowel `/u/` at $870\ \mathrm{Hz}$). The triangle spanned by `/a/, /i/, /u/` in the $(F_1, F_2)$ plane thus maps the tongue's 2D articulatory territory; muscle weakness pulls all three corners inward so vowels blur together.

Three landmark accessibility programs directly address this structural exclusion:

- **Google Project Euphonia (`arXiv:2409.09190`, Jiang et al.)** reports **about 1.2 million recordings of atypical English speech from roughly 2,000 participants**, including 352,130 recordings with human-reviewed transcripts. For nine speakers with Down syndrome, switching to corrected evaluation references lowered WER for seven speakers and raised it for two. Training on corrected transcripts yielded no statistically significant overall gain across the nine speakers. Check whether a reported change in WER follows a change to the training data or to the evaluation references.
- **UIUC Speech Accessibility Project (SAP) & Interspeech 2025 Challenge (`arXiv:2507.22047`, Zheng et al.)**: Built a **415-hour, 524-speaker, 5-etiology** shared corpus with five tech partners (partnering with AImpower.org for authentic stuttering speech) and paired verbatim WER with **SemScore (semantic intent preservation)** to capture true assistive utility.
- **Unified Stuttering ASR + SED LLM (`arXiv:2505.22005`) & Clinical Corpora**: Fuses CTC soft prompts with a **Stuttering Event Detection (SED)** branch on AS-70 to localize blocks, prolongations, and repetitions while cutting hallucination. Open research benchmarks further include **`SEP-28k`** (`arXiv:2102.12394`, 28k labeled stuttering clips), dysarthria suites **`TORGO`** and **`UASpeech`**, aphasia archive **`AphasiaBank`**, and respiratory auscultation benchmark **`ICBHI 2017`**.

<a name="sec-20-1-2"></a>

### 20.1.2 Minimal Hand-Worked Toy Examples: Stuttering VAD Cutoffs, Vowel Triangle Collapse, and Clinical Confounding Shortcuts

Three crisp calculations expose the mathematical mechanics behind accessibility cutoffs and clinical confounding:

1. **Stuttering Silent Blocks vs. Adaptive Hangover**: Model mid-sentence silent block duration $T_{\mathrm{block}}$ as log-normal, $\ln T_{\mathrm{block}} \sim \mathcal{N}(6.75,\; 0.45^2)$ (median $e^{6.75} \approx 854\ \mathrm{ms}$). Under a tight $550\ \mathrm{ms}$ cutoff, standardized score $z = (\ln 550 - 6.75)/0.45 \approx -0.978$ gives an **$83.60\%$** right-tail cutoff rate—more than eight premature interruptions out of every ten blocks. Extending hangover dynamically to $1{,}900\ \mathrm{ms}$ via syntax incompleteness $p_{\mathrm{cont}} = 0.90$ and SED tension $s_{\mathrm{disf}} = 0.80$ shifts $z$ to $+1.777$, slashing cutoffs to **$3.78\%$**.
2. **Vowel Space Area (VSA) Collapse**: On the $(F_1, F_2)$ plane (in Hz), take healthy adult corner vowels `/a/=(730, 1090)`, `/i/=(270, 2290)`, and `/u/=(300, 870)`. The 2D shoelace determinant yields:
   $$\mathrm{VSA}_{\mathrm{healthy}} = \frac{1}{2}\big|270(1090 - 870) + 730(870 - 2290) + 300(2290 - 1090)\big| = \frac{1}{2}|59{,}400 - 1{,}036{,}600 + 360{,}000| = 308{,}600\ \mathrm{Hz}^2$$
   When dysarthria contracts the triangle to `/a/=(560, 1280)`, `/i/=(390, 1760)`, and `/u/=(410, 1160)`, area collapses to $\mathrm{VSA}_{\mathrm{dys}} = 46{,}200\ \mathrm{Hz}^2$—losing **$85.03\%$** of discriminative vowel space.
3. **Simulated device confounding**: Suppose 85% of positive hospital patients record on clinic microphone A (high-frequency roll-off, higher noise floor) while 85% of healthy controls record at home on phone B. Even if cough acoustics carry zero pathological signal, a classifier that merely detects "microphone A" scores nearly $0.85$ ROC-AUC on a random split—yet collapses immediately on a balanced or reversed-hardware hospital cohort.

<a name="sec-20-1-3"></a>

### 20.1.3 Zero-Skip Mathematical Derivation: Adaptive Endpointing Hold, Formant Centralization, and Confounded AUC Auditing

#### 1. Stuttering Block Cutoff Probability and Syntax–Disfluency Adaptive Hangover

Model silent block duration $T_{\mathrm{block}} > 0$ as log-normal, $\ln T_{\mathrm{block}} \sim \mathcal{N}(\mu_{\ln}, \sigma_{\ln}^2)$—physical pauses are strictly positive with a right-skewed tail where most blocks last $0.5\text{–}1.2\ \mathrm{s}$ while a minority exceed $2\ \mathrm{s}$.

Setting $z = (\ln T_{\mathrm{hang}} - \mu_{\ln}) / \sigma_{\ln}$ and substituting $v = u/\sqrt{2}$ into the standard normal tail gives $\int_z^\infty \frac{1}{\sqrt{2\pi}}e^{-u^2/2}\,\mathrm{d}u = \frac{1}{\sqrt{\pi}}\int_{z/\sqrt{2}}^\infty e^{-v^2}\,\mathrm{d}v = \frac{1}{2}\operatorname{erfc}(z / \sqrt{2})$. Any fixed threshold $T_{\mathrm{hang}} > 0$ therefore incurs exact premature interruption probability:

$$P\bigl(T_{\mathrm{block}} > T_{\mathrm{hang}}\bigr) = \frac{1}{2}\operatorname{erfc}\!\left(\frac{\ln T_{\mathrm{hang}} - \mu_{\ln}}{\sqrt{2}\,\sigma_{\ln}}\right) \tag{20-1}$$

Hard-coding $T_{\mathrm{hang}} = 2{,}000\ \mathrm{ms}$ globally would make fluent turn-taking feel unbearably sluggish. Instead, gate hangover adaptively using streaming prefix continuation probability $p_{\mathrm{cont}}(y_{1:t}) \in [0, 1]$ and front-end SED disfluency score $s_{\mathrm{disf}} \in [0, 1]$:

$$T_{\mathrm{hang}}^{\mathrm{adapt}} = T_{\mathrm{base}} + \Delta T_{\mathrm{max}}\cdot \operatorname{clip}\!\Bigl(p_{\mathrm{cont}}(y_{1:t})\bigl(1 + \alpha_{\mathrm{sed}}\,s_{\mathrm{disf}}\bigr),\; 0,\; 1\Bigr) \tag{20-2}$$

**Degenerate Limit Check**: When a fluent speaker reaches a syntactic turn boundary, $p_{\mathrm{cont}} \to 0$ and Eq. `(20-2)` relaxes automatically to $T_{\mathrm{base}}$ (holding fluent turn-end latency at just $670.0\ \mathrm{ms}$ in `E20-01`).

During mid-clause disfluency, the gate saturates at the knee $p_{\mathrm{cont}}^* = (1 + \alpha_{\mathrm{sed}} s_{\mathrm{disf}})^{-1}$ (for $\alpha_{\mathrm{sed}} = 0.5, s_{\mathrm{disf}} = 0.8$, any $p_{\mathrm{cont}} \ge 0.714$ hits the $2{,}000\ \mathrm{ms}$ cap, explaining Figure 81(a)'s $1{,}989.18\ \mathrm{ms}$ mean).

Across 200 simulated blocks in `E20-01`, adaptive gating cuts empirical interruptions from **$75.0\%$** down to **$4.5\%$**, rescuing **$94.0\%$** of premature barge-ins. Its falsifiable failure boundary is turn-taking lag: a false trigger of $p_{\mathrm{cont}}$ on a fluent pause (alone or jointly with SED) adds up to $\Delta T_{\max} = 1.4\ \mathrm{s}$ of extra delay, whereas for fixed $p_{\mathrm{cont}}$ an SED false positive alone adds at most $\frac{\alpha_{\mathrm{sed}}}{1+\alpha_{\mathrm{sed}}}\Delta T_{\max} \approx 0.47\ \mathrm{s}$ (at $\alpha_{\mathrm{sed}} = 0.5$).

#### 2. Dysarthric Vowel Space Area and Formant Centralization Ratio (VSA / FCR)

Given anchor vowel formants $(F_{1a}, F_{2a}), (F_{1i}, F_{2i}), (F_{1u}, F_{2u})$ for `/a/, /i/, /u/`, define **Vowel Space Area (VSA)** and the vocal-tract-length-invariant dimensionless **Formant Centralization Ratio (FCR)**:

$$\mathrm{VSA} = \frac{1}{2}\Big|F_{1i}(F_{2a}-F_{2u}) + F_{1a}(F_{2u}-F_{2i}) + F_{1u}(F_{2i}-F_{2a})\Big|, \qquad \mathrm{FCR} = \frac{F_{2u} + F_{2a} + F_{1i} + F_{1u}}{F_{2i} + F_{1a}} \tag{20-3}$$

Why does FCR place those four formants in the numerator and two in the denominator? When muscle weakness pulls vowels toward the center of the mouth, the four low extremes ($F_{2u}, F_{2a}, F_{1i}, F_{1u}$) rise together while the two high extremes ($F_{2i}, F_{1a}$) fall together—magnifying contraction while canceling vocal-tract length scaling across speakers.

**Degenerate Limit Check**: As articulatory weakness pulls all three vowels toward a central schwa $(F_1^*, F_2^*)$, every parenthesized difference in VSA vanishes ($\mathrm{VSA} \to 0$) while $\mathrm{FCR} \to (2 F_2^* + 2 F_1^*)/(F_2^* + F_1^*) = 2.0$.

Experiment `E20-02` tracks progression from healthy speech ($\mathrm{FCR} = 0.8377$) to moderate–severe dysarthria ($\mathrm{FCR} = 1.3418$), and confirms that a 35-word utterance at $48\ \mathrm{WPM}$ spans $43.75\ \mathrm{s}$—causing a fixed $30\ \mathrm{s}$ Whisper window to silently clip **$31.43\%$** of the trailing words.

#### 3. Confounding Decomposition and Exact ROC-AUC Auditing in Clinical Acoustics

Let each clinical audio embedding $\mathbf{x} = [\mathbf{z}_{\mathrm{bio}};\; \mathbf{z}_{\mathrm{dev}}] \in \mathbb{R}^{D}$ mix a weak true physiological biomarker $\mathbf{z}_{\mathrm{bio}}$ (effect size $\delta_{\mathrm{bio}}$) with strong device/SNR signature $\mathbf{z}_{\mathrm{dev}}$ satisfying $\delta_{\mathrm{dev}} \gg \delta_{\mathrm{bio}}$.

Denote disease label $y \in \{0, 1\}$ and device/site label $d \in \{0, 1\}$, with confounded sampling $P(d = 1 \mid y = 1) = \rho_{\mathrm{conf}} > 0.5$ and $P(d = 1 \mid y = 0) = 1 - \rho_{\mathrm{conf}}$. Any linear score $s(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} - b$ has exact ROC-AUC given by the Mann–Whitney pairwise concordance:

$$\mathrm{AUC}(s;\, y) = \frac{1}{N_+ N_-}\sum_{i:\,y_i=1}\sum_{j:\,y_j=0}\Bigl(\mathbb{I}\bigl[s(\mathbf{x}_i) > s(\mathbf{x}_j)\bigr] + \frac{1}{2}\mathbb{I}\bigl[s(\mathbf{x}_i) = s(\mathbf{x}_j)\bigr]\Bigr) \tag{20-4}$$

Why does cross-hospital AUC invert below chance? For a pure device shortcut $s = d$, Eq. `(20-4)` evaluates in expectation to $\rho_{\mathrm{conf}}^2\cdot 1 + 2\rho_{\mathrm{conf}}(1-\rho_{\mathrm{conf}})\cdot\frac{1}{2} = \rho_{\mathrm{conf}}$ (`0.90` on confounded random splits), drops to `0.50` on balanced sites, and flips to $1 - \rho_{\mathrm{conf}}$ (`0.10` on reversed hospitals, matching `E20-03`'s `0.1067`).

Fitting regularized least squares $\mathbf{w}_{\mathrm{naive}} = (\mathbf{X}_c^\top \mathbf{X}_c + \lambda \mathbf{I})^{-1}\mathbf{X}_c^\top (2\mathbf{y} - \mathbf{1})$ on confounded training data concentrates almost all weight norm onto $\mathbf{z}_{\mathrm{dev}}$ because $\delta_{\mathrm{dev}} \gg \delta_{\mathrm{bio}}$.

To strip the device shortcut, estimate the device-shift vector **within each disease class** and average them to form $\hat{\mathbf{u}}_{\mathrm{dev}}$, then project via $\mathbf{P}_\perp = \mathbf{I} - \hat{\mathbf{u}}_{\mathrm{dev}}\hat{\mathbf{u}}_{\mathrm{dev}}^\top$. A pooled difference expands to $\boldsymbol{\mu}_{d=1} - \boldsymbol{\mu}_{d=0} = \boldsymbol{\delta}_{\mathrm{dev}} + (2\rho_{\mathrm{conf}} - 1)\boldsymbol{\delta}_{\mathrm{bio}}$ (leaking $80\%$ of $\boldsymbol{\delta}_{\mathrm{bio}}$ at $\rho_{\mathrm{conf}} = 0.90$), whereas within-class subtraction in Eq. `(20-5)` cancels $\boldsymbol{\delta}_{\mathrm{bio}}$ identically:

$$\mathbf{v}_{\mathrm{within}} = \frac{1}{2}\sum_{c \in \{0, 1\}}\bigl(\boldsymbol{\mu}_{d=1,y=c} - \boldsymbol{\mu}_{d=0,y=c}\bigr), \qquad \hat{\mathbf{u}}_{\mathrm{dev}} = \frac{\mathbf{v}_{\mathrm{within}}}{\|\mathbf{v}_{\mathrm{within}}\|_2}, \qquad \tilde{\mathbf{x}} = \mathbf{P}_\perp \mathbf{x} \tag{20-5}$$

Experiment `E20-03` reproduces this exact failure cliff ($\rho_{\mathrm{conf}} = 0.90$, $\delta_{\mathrm{dev}} = 3.2$, $\delta_{\mathrm{bio}} = 0.55$). The naive classifier boasts a flashy phantom **$\mathrm{AUC} = 0.8646$** on random splits while leaking device identity at **$0.9850$** AUC.

The naive model scores $0.4786$ on the balanced split and $0.1067$ on the reversed split. After projection with Eq. `(20-5)`, random-split AUC falls to $0.5343$ and device-leakage AUC to $0.5763$. Balanced and reversed AUC rise to $0.5879$ and $0.5559$ respectively. The classifier relies less on device identity in this simulation.

![Figure 81: Stuttering Silent-Block Premature VAD Cutoffs with Adaptive Rescue and Inflated Clinical AUC Under Device Confounding](../figures_en/fig81_ch18_stutter_vad_and_clinical_confound.png)

**How to Read Figure 81 in Three Steps**:

1. **Panel (a), `E20-01`.** Blue bars show block durations. The rust curve gives theoretical cutoff probabilities of $78.3656\%$ and $10.5358\%$ at fixed thresholds of $600$ and $1{,}500\ \mathrm{ms}$. The two red dots show $150$ and $20$ cutoffs in the same $200$ simulated blocks, or $75\%$ and $10\%$. The green dot uses the mean adaptive threshold of $1{,}989.18\ \mathrm{ms}$ for its horizontal position. Its height, $9/200=4.5\%$, comes from applying each individual threshold. Substituting the mean into the fixed-threshold formula would change the calculation.
2. **Audit the rust-red naive bars in Panel `(b)` (`E20-03`)**: Against the `AUC = 0.50` random dashed line, naive acoustic features inflate falsely on confounded splits (`0.865`) and device leakage (`0.985`), then crash on balanced (`0.479`) and device-flipped hospitals (`0.107`).
3. **Compare the hatched teal bars with the baseline.** Device-leakage AUC remains above $0.5$. Bar labels show three decimal places. The solution to `E20-03` rounds the original estimates to four.

> **Listening Comparison (Groups B & C Mechanism-Verification Synthetic Audio, Shared Gain Within Each Group; lower volume first, no autoplay)**: All four $16\ \mathrm{kHz}$ clips are deterministic pure-NumPy **mechanistic synthesis** (zero real patient recordings). Group C is ear-safe loudness-calibrated (shared gain `0.9171`) so dry cough ($-23.89\ \mathrm{dBFS}$) and expiratory wheeze ($-19.67\ \mathrm{dBFS}$) stay within a **`4.22 dB`** RMS window, preventing sudden headphone shock. Note that this chapter and `E20-04`/`E20-10` report **excess kurtosis** $\kappa - 3$ ($0.0$ for Gaussian), differing by constant $3$ from raw kurtosis in Chapter 19 Eq. `(19-18)`.
>
> | Audio File | Group & Shared Gain | RMS / Peak (dBFS) | Key Timestamps, Quantitative Cues & Auditory Notes |
> |---|---|---|---|
> | [`ch19_stutter_block_prolong.wav`](../codes/chapters/ch19/audio/ch19_stutter_block_prolong.wav) | Axis 2 Access (`0.4516`) | $-23.83$ / $-6.34$ | Onset at `0.06–0.46 s`, **`0.46–1.71 s` ($1.25\ \mathrm{s}$) silent block** ($-60.10\ \mathrm{dBFS}$), then fricative and vowel prolongation at `1.71–2.50 s` |
> | [`ch19_dysarthric_slurred.wav`](../codes/chapters/ch19/audio/ch19_dysarthric_slurred.wav) | Axis 2 Access (`0.4516`) | $-17.83$ / $-1.41$ | Across `0.12–2.44 s`: slow rate, formants collapsed toward neutral schwa, monotone pitch with ~`5 Hz` mild breathy tremor |
> | [`ch19_respiratory_dry_cough.wav`](../codes/chapters/ch19/audio/ch19_respiratory_dry_cough.wav) | Axis 2 Resp (`0.9171`) | $-23.89$ / $-1.41$ | Three dry-cough bursts at `0.14 / 0.90 / 1.66 s`: excess kurtosis **$33.25$**, crest factor $13.30$, broadband spectral flatness **$0.4535$** (`E20-04`) |
> | [`ch19_respiratory_wheeze.wav`](../codes/chapters/ch19/audio/ch19_respiratory_wheeze.wav) | Axis 2 Resp (`0.9171`) | $-19.67$ / $-11.91$ | Continuous `0.16–2.40 s` expiratory ~`450 Hz` monophonic wheeze (`4.22 dB` from cough): excess kurtosis **$-0.45$**, peak-to-median **$75.66\ \mathrm{dB}$** |
>
> **Blind Listening Self-Check**: While listening to `ch19_stutter_block_prolong.wav`, silently count past `0.46 s`—which delayed prolongation gets cut off if VAD barges in at `0.6 s`? Then compare dry cough against wheeze to hear the physical split between transient broadband impulse (high kurtosis) and sustained narrowband whistle (high peak-to-median ratio).

<a name="sec-20-1-4"></a>

### 20.1.4 Frontier Clinical and Respiratory Acoustic Foundation Models

Between 2024 and 2025, masked autoencoders (MAEs), contrastive self-supervision, and audio-LLM fusion moved rapidly into cough, breathing, phonocardiogram (PCG), and clinical voice biomarker research:

| Model or Initiative | Year & Verified Source | Pre-Training Data & Backbone | Clinical Research Scope & Engineering Takeaway |
|---|---|---|---|
| **Audio-MAE** | 2022, `arXiv:2207.06405` | 80%-mask spectrogram ViT masked autoencoder (NeurIPS 2022) | Establishes spectrogram MAE pre-training for non-speech health and general acoustics; architectural ancestor of Google `HeAR` |
| **Google HeAR** | 2024, `arXiv:2403.02522` | ViT MAE pretrained on **313M** 2 s non-speech health clips (cough, breathing, throat clearing) | Targets TB and spirometry screening; license trap `L25`: Apache-2.0 code, weights gated under **HAI-DEF** clinical terms |
| **OPERA** | 2024, `arXiv:2406.16148` | Open pre-training & benchmark suite (`OPERA-CT/CE/GT`) across `ICBHI 2017` & **~136k clips (440 h)** of respiratory audio | Establishes the first reproducible open benchmark across 19+ respiratory health tasks |
| **RespLLM** | 2024, `arXiv:2410.05361` | Cross-attention + instruction-tuned clinical audio LLM fusing respiratory audio with demographics & history | On the seven source tasks in Table 2, mean AUROC was 0.8072 for jointly trained RespLLM and 0.6597 for task-specific audio baselines. Both input and training differed |
| **Cardiopulmonary FM Probes** | 2025, `arXiv:2504.18004` / `2505.20745` | The first study compares frozen AST, BYOL-A, M2D, BEATs and OPERA-CT on four heart and respiratory sound tasks | The second probes layers of HuBERT, wav2vec 2.0, WavLM, Whisper and two CLAP models for heart-rate estimation from phonocardiograms (PCG) |
| **Bridge2AI-Voice & MARVEL** | 2025, `arXiv:2508.20717` | NIH multi-center clinical voice–EHR cohort; `MARVEL` multi-task backbone operates strictly on derived features | Explores neurological, respiratory, and vocal screening while reducing privacy exposure by **never transmitting raw waveforms** |
| **ElevenLabs Scribe v3 Live Medical** | 2026 (closed commercial API) | 90+ language streaming/batch STT with word timestamps, diarization, non-speech tagging & medical tier | Industry reference for clinical dictation and terminology accuracy; requires strict BAA compliance and edge redaction checks |

> **Scientific Rigor & Medical Compliance Warning Box (Coppock et al. 2024 Confounding Audit & Non-Diagnostic Disclaimer)**:
>
> 1. **Confounding and prediction.** [Coppock et al. (2024)](https://www.nature.com/articles/s42256-023-00773-8) analyzed recordings and PCR results from 67,842 people in the UK. Matching on age, gender and self-reported symptoms reduced discrimination of COVID-19 status. Audio classifiers did not outperform symptom checkers in the practical screening comparison. Recording conditions could still confound the results. The device shift in `E20-03` is a teaching assumption. The study did not attribute the residual difference to a particular microphone.
> 2. **Validation and privacy.** Hold out speakers, devices and sites separately. Check device leakage with Eqs. `(20-4)` and `(20-5)` and compare with a non-audio baseline. Assess re-identification risk for both recordings and derived features. Check whether HIPAA covers the parties involved. Under GDPR Article 9, distinguish health data from biometric data used to uniquely identify a person.
> 3. **Scope of use.** The simulations support teaching and research only. Do not use them for diagnosis or treatment decisions. Before clinical use, assess risk and regulatory requirements for the intended purpose. In the US, separately check medical device status and whether an FDA predetermined change control plan (PCCP) applies.

<a name="sec-20-1-5"></a>

### 20.1.5 Failure Boundaries

> **Failure Boundary**. With fixed $500\text{–}800\ \mathrm{ms}$ silence cutoffs, premature interruption rates can exceed $70\%$ for speakers with mid-utterance blocks longer than $1\ \mathrm{s}$. At speaking rates below $60\ \mathrm{WPM}$, long dysarthric utterances can outlast a fixed $30\ \mathrm{s}$ encoding window and lose trailing words. In clinical respiratory modeling, random-split AUCs above $0.85$ may reflect hardware or site confounding. Check generalization with separate speakers, devices, and hospitals.

---

<a name="sec-20-2"></a>

## 20.2 `[★★ Advanced]` Domain-Shift Axis 3: Neural/Silent Speech Decoding and Articulatory Kinematic Coding

> **Explicit Scope Boundary**: This section examines neural/silent speech decoding and articulatory kinematic compression strictly from signal-processing, latency-budgeting, and representation-coding viewpoints; it does not cover neurosurgical electrode implantation or clinical medical device procedures.

Before mapping a sensor recording to speech, specify the prediction target. [Kim and Lee](https://arxiv.org/html/2612.21590v1) compare time-domain and spectral EEG features for detecting the presence of vowels during whispered speech. The task assumes a particular speaking condition. Decoding unrestricted sentences continuously without any vocalization would require different data and evaluation.

<a name="sec-20-2-1"></a>

### 20.2.1 Physical and Information-Theoretic Intuition: 5–15 Hz Articulatory Bandwidth and the Causal BCI Latency Wall

Although acoustic pressure oscillates tens of thousands of times per second, its physical generator—tongue tip, blade, dorsum, lips, jaw, velum, and glottis—is a **low-dimensional smooth mechanical dynamical system** constrained by muscle mass and inertia. Human articulatory trajectories stay naturally band-limited within **$5\text{–}15\ \mathrm{Hz}$**; high-frequency acoustic richness arises simply from slow vocal-tract geometry modulating glottal excitation or turbulent airflow.

> **Cross-Disciplinary First-Principles Physics: Five Neural and Silent Speech Signal Carriers at a Glance**
>
> | Signal Carrier | Sensor Placement | Invasiveness | Spatial Resolution & SNR | Typical Interaction Frontier |
> |---|---|---|---|---|
> | **Intracortical Microelectrodes** | Implanted inside motor cortex | Invasive craniotomy | Ultra-high (single-neuron spikes) | 125k-word real-time BCI decoding |
> | **High-Density ECoG** | Placed on cortical surface | Invasive craniotomy | High (mm-scale local field potentials) | `80 ms` step, `210 ms` onset budget in `E20-05` |
> | **MEG** | External superconducting shield | Non-invasive | Moderate–high (no skull attenuation) | Typing-task open-vocab MEG CER `32%` (best `19%`) |
> | **Scalp EEG** | Placed on outer scalp | Non-invasive | Low (skull low-pass & volume conduction) | Lowest cost; open-vocab CER `~67%` |
> | **Surface EMG (sEMG)** | Facial & neck skin electrodes | Non-invasive | Moderate–high (direct muscle potentials) | Silent speech; sensitive to sweat/shift |

This single physical insight links invasive/non-invasive neural interfaces directly to ultra-low-bitrate articulatory speech codecs:

- **Shared 2023 origin of both routes**: Willett et al. (*Nature* 620, 1031–1036, 2023), archived as `doi:10.1038/s41586-023-06377-x` decoded attempted speech from intracortical microelectrode arrays at **62 words/min**, establishing the "single-neuron signal to large-vocabulary text" route; Metzger et al. (*Nature* 620, 1037–1046, 2023), archived as `doi:10.1038/s41586-023-06443-4` reached **78 words/min** with high-density ECoG while driving a talking avatar with lip and expression control. Together they fix the microelectrode-vs-ECoG coordinate origin that every later neural speech system has to state, and they anchor the rate references used in this section.
- **From brain signals to text.** [Card et al. (2024)](https://www.nejm.org/doi/10.1056/NEJMoa2314132) studied one participant with severe dysarthria due to ALS. On day one, 30 minutes of cortical recordings supported calibration for a 50-word vocabulary. On day two, an additional 1.4 hours of training data supported expansion to 125,000 words. The participant later communicated at about 32 WPM in self-paced conversation.

Aligning these three clinical milestones across Chapter 15's eight-element reporting protocol exposes the hardware trade-offs among vocabulary scale, calibration hours, WER, and signal stability:

| Eight-Element Dimension | Willett et al. (*Nature*, 2023) | Metzger et al. (*Nature*, 2023) | Card et al. (*NEJM*, 2024) |
|---|---|---|---|
| **1. Modality & Electrode Array** | Intracortical Utah arrays (`4×64` = `256` ch); sentence decoding used `128` ch in left ventral premotor area `6v` | Subdural high-density `ECoG` grid (`253` disc electrodes, `3 mm` pitch) over left sensorimotor and temporal cortex | Intracortical Utah arrays (`4×64` = `256` ch) across left precentral gyrus (`6v / 4 / 55b`) |
| **2. Cohort & Individual Calibration** | `n = 1` (bulbar-onset ALS, T12); zero cross-patient transfer; day-specific input layers + rolling z-score | `n = 1` (brainstem-stroke anarthria `>18` yr, Bravo-3); patient-specific training + `30 s` sliding z-score | `n = 1` (severe ALS dysarthria); individualized fMRI/HCP targeting + multi-day online fine-tuning |
| **3. Calibration & Training Budget** | `10,850` sentences across `15` days (`~16.8 h` attempted speech) | `13` days: `9,506` text/avatar trials and `6,449` synthesis trials (`~17.7 h`) | Day 1 **`30 min`** (`213` sentences, 50-w); Day 2 **`+1.4 h`** (125k-w); `248.3 h` cumulative use over `32` weeks |
| **4. Decoder & LM Pipeline** | `5`-layer unidirectional GRU + CTC `39` phonemes → Kaldi `125k`-word `3-gram` online beam search (+ offline rescoring) | 1D Conv + `4`-layer biGRU + CTC → KenLM `5-gram`; parallel biGRU→HuBERT vocoder and facial VQ-VAE | RNN phoneme decoder (`80 ms` step) + open-source word assembly and two-stage open-source LM rescoring |
| **5. Vocabulary Sizes Tested** | `50` words and `125,000` words | `50`-phrase (`119` w), `529`-phrase (`372` w), online `1,024` words, and offline `39,378` words | `50` words and `125,000` words (both prompted Copy Task and self-initiated Conversation Mode) |
| **6. Word Error Rate (WER)** | Online `50`-w `9.1%`; online `125k`-w **`23.8%`** (`11.8%` offline rescored + proximal; `~30%` without daily retraining) | Online `1,024`-w text median **`25.5%`** (human-transcribed audio `54.4%`); offline `39,378`-w `27.6%`; `50`-phrase `4.92%` | Day-1 `50`-w `0.44%` (Day-2 `0%`); `125k`-w Day-2 `9.8%` improving to **`2.5%`**; Conversation Mode **`3.7%`** |
| **7. Communication Rate (WPM)** | **`62 WPM`** mean on cued Copy Task (`3.4×` faster than `18 WPM` handwriting BCI) | **`78.3 WPM`** median online `1,024`-w (with `300–500 ms` inter-word pauses; `101 WPM` offline `50`-phrase) | **`31.6 WPM`** self-paced Copy Task (vs. `6.8 WPM` residual dysarthric baseline) |
| **8. Output Modality & Step / Latency** | Real-time streaming screen text (button-triggered sentence TTS); `20 ms` feature bins, `80 ms` phoneme step | Text + personalized voice synthesis + 3D facial avatar; `120 ms` text step / `8 s` window, `5 ms` audio chunks, `50 ms` avatar latency | Real-time text + Bluetooth keyboard + sentence-end pre-ALS voice-cloned TTS; `80 ms` phoneme emission step |

All three demonstrations remain tethered percutaneous **`n = 1` individual implants**: intracortical Utah arrays push `125,000`-word conversational WER down to `2.5%–3.7%` via single-neuron SNR while managing microelectrode drift (requiring only three `~7.5 min` user-requested recalibrations across 29 personal-use days in Card et al.), whereas subdural ECoG trades finer spatial resolution for long-term surface stability (`96.8%` accuracy on a frozen discrete classifier even after a `61`-day recording gap).

- **From brain signals to speech.** [Littlejohn et al. (2025)](https://www.nature.com/articles/s41593-025-01905-6) used a recurrent neural transducer on high-density electrocorticography (ECoG) signals from another participant. The model decoded every 80 ms to stream personalized speech. This step specifies the update interval. The next example estimates onset latency with separate assumptions about processing time.
- **Noninvasive MEG and EEG decoding**. In recordings from **723 participants exposed to about five million words**, d'Ascoli et al. (`arXiv:2412.17829`) found roughly log-linear improvement with training data volume and easier word decoding from MEG than EEG. In a typing task, Brain2Qwerty v1 (`2502.17480`) achieved mean CER of $32\%$ on MEG (best $19\%$) and $67\%$ on EEG. Version 2 (`2608.18114`) reported mean WER of $39\%$ (best $22\%$) on nine participants' MEG, a different metric. Two studies (`2602.01247`, `2609.31992`) used activation patching to probe shared representations of vocalized, mimed and imagined speech within decoders.
- **Surface EMG (sEMG) silent speech interfaces**. **`emg2speech`** (Gowda et al., `2510.23969`) maps orofacial EMG to self-supervised speech representations (S3). The authors demonstrated synthesis from silent articulation by one participant with amyotrophic lateral sclerosis (ALS). **`EMG-to-Speech with Fewer Channels`** (`2602.06460`) used random channel dropout during eight-channel pretraining. Fine-tuning on four to six channels outperformed training from scratch. The survey `arXiv:2603.11877` discusses language models as priors for sparse physiological signals.
- **Articulatory Kinematic Speech Coding (`SPARC` & `Sylber 2.0`)**: UC Berkeley's **SPARC** (Cho et al., `arXiv:2406.12998`, *IEEE JSTSP* 2024) inverts raw speech into **12 EMA-like physical vocal-tract trajectories** ($50\ \mathrm{Hz}$) plus **2 primary source tracks** (pitch and loudness, forming 14 canonical channels alongside auxiliary periodicity) and a disentangled speaker embedding for zero-shot cross-speaker and cross-lingual resynthesis. Follow-up **Sylber** (`2410.07168`) and **Sylber 2.0** (`2601.22306`) push articulatory smoothness down to **~4–5 Hz syllabic units**, cutting speech sequence length by an order of magnitude without sacrificing coherence.

<a name="sec-20-2-2"></a>

### 20.2.2 Minimal Hand-Worked Toy Examples: 80 ms Streaming ECoG Latency Budget and SPARC/Sylber Rate Ledger

Three concise hand-worked checks capture latency, inverse regularization, and token compression (experiments `E20-05`, `E20-06`, and `E20-07`):

1. **80 ms Streaming ECoG vs. Sliding-Window and Utterance-Buffered Latency**: Consider a $D_{\mathrm{utt}} = 3{,}500\ \mathrm{ms}$ attempted utterance with neural encoder $28\ \mathrm{ms}$, causal transducer $22\ \mathrm{ms}$, streaming vocoder $45\ \mathrm{ms}$, and playout buffer $35\ \mathrm{ms}$ ($130\ \mathrm{ms}$ fixed tail). Utterance-buffered decoding waits for the full sentence: $3{,}500 + 130 = 3{,}630\ \mathrm{ms}$; a $500\ \mathrm{ms}$ quasi-streaming window drops to $500 + 130 = 630\ \mathrm{ms}$; and $80\ \mathrm{ms}$ causal increments bring first audio down to $80 + 130 = 210\ \mathrm{ms}$ (**$17.29\times$ faster**, comfortably $<1\ \mathrm{s}$). Yet contrast [Chapter 18 §18.4](18_spatial-array-enhancement-bridge.md#sec-18-4)'s $<5\ \mathrm{ms}$ hearing-aid comb-filtering wall: $210\ \mathrm{ms}$ remains $42\times$ higher because the two occupy distinct physiological feedback loops.
2. **Ill-Posed Acoustic-to-Articulatory Inversion Intuition**: Because distinct tongue and lip postures can yield nearly identical formants (many-to-one vocal-tract mapping), SVD $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ gives pseudo-inverse noise amplification $\mathbf{A}^+\boldsymbol{\epsilon} = \mathbf{V}\boldsymbol{\Sigma}^{-1}\mathbf{U}^\top\boldsymbol{\epsilon}$. At condition number $\kappa(\mathbf{A}) = 1.5 / 0.06 = 25$, noise of amplitude $0.08$ blows up by $1/0.06 \approx 16.7\times$ along the weakest singular vector, shredding smooth tongue tracks into spikes; a $5\text{–}15\ \mathrm{Hz}$ acceleration penalty filters that jitter away immediately.
3. **60-Second Speech Sequence Compression Ledger**: Over $60\ \mathrm{s}$ of continuous speech, 50 Hz SSL or SPARC emits $3{,}000$ frames, 12.5 Hz Mimi emits $750$ frames, whereas 4.5 Hz Sylber 2.0 needs only **$270$ syllabic units** (**$11.11\times$ shorter** than 50 Hz). At ~12 bits per syllabic unit, its effective rate is just ~54 bps, dramatically easing quadratic attention cost for long-context speech LLMs.

<a name="sec-20-2-3"></a>

### 20.2.3 Zero-Skip Mathematical Derivation: Causal Streaming BCI Latency and Variational Acoustic-to-Articulatory Inversion

#### 1. Causal Streaming BCI End-to-End Latency Model

Let causal neural acquisition hop be $T_{\mathrm{inc}}$ and per-step compute times for neural encoder, causal transducer, streaming vocoder, and audio playout buffer be $T_{\mathrm{enc}}, T_{\mathrm{dec}}, T_{\mathrm{voc}}, T_{\mathrm{buf}}$. Streaming onset latency $L_{\mathrm{stream}}$, utterance-buffered latency $L_{\mathrm{utt}}$, and the hop-normalized causal real-time factor $\mathrm{RTF}_{\mathrm{causal}}$ (Chapter 15 Evaluation Red Line #3) are:

$$L_{\mathrm{stream}} = T_{\mathrm{inc}} + T_{\mathrm{enc}} + T_{\mathrm{dec}} + T_{\mathrm{voc}} + T_{\mathrm{buf}}, \qquad L_{\mathrm{utt}} = D_{\mathrm{utt}} + T_{\mathrm{enc}} + T_{\mathrm{dec}} + T_{\mathrm{voc}} + T_{\mathrm{buf}} \tag{20-6}$$

$$\mathrm{RTF}_{\mathrm{causal}} = \frac{T_{\mathrm{enc}} + T_{\mathrm{dec}} + T_{\mathrm{voc}}}{T_{\mathrm{inc}}} \tag{20-7}$$

When $\mathrm{RTF}_{\mathrm{causal}} > 1$ (as in `E20-05`, where serial compute is $95\ \mathrm{ms} > 80\ \mathrm{ms}$), the runtime must pipeline stages across overlapping hops. Throughput remains backlog-free whenever $\max(T_{\mathrm{enc}}, T_{\mathrm{dec}}, T_{\mathrm{voc}}) < T_{\mathrm{inc}}$ ($45\ \mathrm{ms} < 80\ \mathrm{ms}$), while first-audio onset stays fixed by Eq. `(20-6)`.

Why pick $T_{\mathrm{inc}} = 80\ \mathrm{ms}$ instead of shrinking the hop arbitrarily? Shorter increments reduce high-gamma averaging SNR ($\propto \sqrt{T_{\mathrm{win}}}$) and sacrifice right-context coarticulation, trading intelligibility and WER directly for milliseconds of latency.

#### 2. Closed-Form Variational Solution for SPARC Smooth Acoustic-to-Articulatory Inversion (AAI)

Over $T$ frames ($T=50$ for $1\ \mathrm{s}$ at $50\ \mathrm{Hz}$), let true articulatory trajectories be $\mathbf{U} = [\mathbf{u}_1, \dots, \mathbf{u}_T]^\top \in \mathbb{R}^{T \times M}$, acoustic observations $\mathbf{Y} \in \mathbb{R}^{T \times D}$, and forward vocal-tract map $\mathbf{y}_t = \mathbf{A}\mathbf{u}_t + \boldsymbol{\epsilon}_t$.

To encode $5\text{–}15\ \mathrm{Hz}$ inertial smoothness, build the second-order temporal difference operator $\mathbf{D}_2 \in \mathbb{R}^{(T-2)\times T}$ whose row $t$ computes acceleration $\mathbf{u}_{t+1} - 2\mathbf{u}_t + \mathbf{u}_{t-1}$. For $T = 5$ frames, $\mathbf{D}_2$ takes the explicit banded form:

$$\mathbf{D}_2 = \begin{bmatrix} 1 & -2 & 1 & 0 & 0 \\ 0 & 1 & -2 & 1 & 0 \\ 0 & 0 & 1 & -2 & 1 \end{bmatrix} \in \mathbb{R}^{3\times 5}$$

Combining framewise reconstruction and acceleration penalties in Frobenius norm minimizes the quadratic variational objective:

$$\mathcal{L}_{\mathrm{AAI}}(\mathbf{U}) = \sum_{t=1}^{T}\big\|\mathbf{A}\mathbf{u}_t - \mathbf{y}_t\big\|_2^2 + \lambda_{\mathrm{kin}}\sum_{t=2}^{T-1}\big\|\mathbf{u}_{t+1} - 2\mathbf{u}_t + \mathbf{u}_{t-1}\big\|_2^2 = \big\|\mathbf{U}\mathbf{A}^\top - \mathbf{Y}\big\|_F^2 + \lambda_{\mathrm{kin}}\big\|\mathbf{D}_2\mathbf{U}\big\|_F^2 \tag{20-8}$$

Expanding the Frobenius norms via $\operatorname{Tr}\bigl((\mathbf{U}\mathbf{A}^\top - \mathbf{Y})^\top(\mathbf{U}\mathbf{A}^\top - \mathbf{Y})\bigr) + \lambda_{\mathrm{kin}}\operatorname{Tr}(\mathbf{U}^\top \mathbf{D}_2^\top \mathbf{D}_2 \mathbf{U})$, setting symmetric PSD operator $\mathbf{L} = \mathbf{D}_2^\top \mathbf{D}_2 \in \mathbb{R}^{T \times T}$, and equating the gradient to zero yields:

$$\begin{aligned}
\frac{1}{2}\nabla_{\mathbf{U}}\mathcal{L}_{\mathrm{AAI}}(\mathbf{U})
&= \bigl(\mathbf{U}\mathbf{A}^\top - \mathbf{Y}\bigr)\mathbf{A} + \lambda_{\mathrm{kin}}\,\mathbf{D}_2^\top \mathbf{D}_2\,\mathbf{U} = \mathbf{0} \\
&\iff \mathbf{U}\bigl(\mathbf{A}^\top\mathbf{A}\bigr) + \lambda_{\mathrm{kin}}\,\mathbf{L}\,\mathbf{U} = \mathbf{Y}\mathbf{A}
\end{aligned} \tag{20-9}$$

Eq. `(20-9)` is a continuous Sylvester equation. Eigendecompose $\mathbf{L} = \mathbf{Q}\operatorname{diag}(\mu_1, \dots, \mu_T)\mathbf{Q}^\top$ ($\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_T$, $\mu_k \ge 0$), left-multiply by $\mathbf{Q}^\top$ with $\tilde{\mathbf{U}} = \mathbf{Q}^\top \mathbf{U}$ and $\tilde{\mathbf{B}} = \mathbf{Q}^\top (\mathbf{Y}\mathbf{A})$ to obtain $\tilde{\mathbf{U}}(\mathbf{A}^\top\mathbf{A}) + \lambda_{\mathrm{kin}}\boldsymbol{\Lambda}\tilde{\mathbf{U}} = \tilde{\mathbf{B}}$, and transpose each row $k$ using symmetry of $\mathbf{A}^\top\mathbf{A}$ to decouple into $T$ independent $M \times M$ linear solves:

$$\bigl(\mathbf{A}^\top\mathbf{A} + \lambda_{\mathrm{kin}}\,\mu_k\,\mathbf{I}_M\bigr)\,\tilde{\mathbf{u}}_k = \tilde{\mathbf{b}}_k, \qquad k = 1, \dots, T, \qquad \hat{\mathbf{U}} = \mathbf{Q}\tilde{\mathbf{U}} \tag{20-10}$$

**Physical Soul & Degenerate Verification**: Applying second-order differencing to $e^{\mathrm{j}\omega_k t}$ yields eigenvalues $\mu_k = |1 - 2e^{-\mathrm{j}\omega_k} + e^{-2\mathrm{j}\omega_k}|^2 = 16\sin^4(\omega_k/2) \approx \omega_k^4$. The operator $\mathbf{L} = \mathbf{D}_2^\top \mathbf{D}_2$ has a 2D null space ($\mu_1 = \mu_2 = 0$: constant and linear ramp), so DC and velocity modes pass with zero shrinkage.

High-frequency jitter modes receive fourth-order Tikhonov damping $\lambda_{\mathrm{kin}}\mu_k \mathbf{I}_M$ that suppresses noise blowup along small singular values of $\mathbf{A}^\top\mathbf{A}$. Conversely, the over-smoothing limit $\lambda_{\mathrm{kin}} \to \infty$ flattens $2\text{–}5\ \mathrm{Hz}$ syllabic articulation into a straight line.

Solving Eq. `(20-10)` in experiment `E20-06` ($\kappa(\mathbf{A}) = 25.0$, noise $\sigma = 0.08$, four articulators) cuts inversion RMSE from unregularized $0.7590$ down to **$0.2640$** at $\lambda_{\mathrm{kin}} = 0.35$ (a $2.88\times$ reduction), with KKT gradient residual $8.56\times 10^{-12}$.

![Figure 139: Overview of Neural/Silent ECoG & sEMG Decoding, SPARC/Sylber Articulatory Coding, and Bio- & Industrial Acoustic Domain Shifts](../figures_en/fig139_concept_neuro_sparc_bioacoustics.png)

**How to Read Figure 139 in Three Steps (Bridging §20.2 and §20.3)**:

1. **Inspect the top of Panel `(a)`**: SPARC disentangles vocal tract and source into 14-D articulatory trajectories at $50\ \mathrm{Hz}$, and Sylber 2.0 compresses them `11×` further down to $4.5\ \mathrm{Hz}$ syllabic units.
2. Figure 139(a) uses the `80 ms` decoding step reported by Littlejohn et al. Adding the assumed `130 ms` pipeline gives a `210 ms` onset budget. The `5 ms` hearing-aid reference concerns a different feedback loop.
3. **Transition right into Panel `(b)`**: Previews how §20.3 widens the `0–8 kHz` human speech gate to `32–96 kHz` (paired with PCEN against field wind noise) to unlock Perch 2.0 bioacoustics and DCASE industrial anomaly monitoring.

<a name="sec-20-2-4"></a>

### 20.2.4 Comparative Summary of Neural Speech, sEMG, and Articulatory Coding

| Signal Carrier or Coding Paradigm | Primary Work & Verified Source | Acquisition & Representation Traits | Quantitative Milestones & Engineering Boundaries |
|---|---|---|---|
| **Intracortical microelectrode array** | Card et al. (*NEJM*, 2024) | Intracortical activity | Day one used 30 minutes of calibration data for 50 words. Day two added 1.4 hours for 125,000 words. Later conversations averaged about 32 WPM. |
| **High-density streaming ECoG** | Littlejohn et al. (*Nature Neuroscience*, 2025) | Cortical surface array and recurrent neural transducer | Personalized speech decoding updates every 80 ms. See `E20-05` for the separate onset budget. |
| **Non-Invasive MEG / EEG Decoding** | d'Ascoli et al. (`2412.17829`); Lévy et al. (`2502.17480`); Zhang et al. (`2608.18114`) | Non-invasive MEG/EEG aligned to speech, typing & sentence spaces | Log-linear scaling over **723 participants**; v1 typing MEG mean CER $32\%$ (best $19\%$) vs. EEG $67\%$; v2 natural-sentence (MEG) mean WER $39\%$ (best $22\%$) |
| **Surface EMG (sEMG) Silent Speech** | `emg2speech` (`2510.23969`), fewer-channel dropout (`2602.06460`), LLM survey (`2603.11877`) | Non-invasive facial/neck muscle potentials, far higher SNR than EEG | End-to-end mapping to S3 speech tokens (ALS tested); sensitive to electrode shift & cross-user drift |
| **Articulatory Coding (`SPARC`)** | Cho et al. (UC Berkeley, `2406.12998`, *IEEE JSTSP* 2024) | 12 EMA vocal-tract + 2 primary source tracks (14 ch @ $50\ \mathrm{Hz}$) + speaker embedding | Compact, continuous, physically editable; zero-shot cross-speaker & cross-lingual synthesis |
| **Syllabic Articulatory Coding (`Sylber / 2.0`)** | Cho et al. (`2410.07168`; `2601.22306`) | Compresses articulatory continuity into **$4\text{–}5\ \mathrm{Hz}$ syllabic units** | Cuts sequence length **~11×** vs. 50 Hz SSL, giving long-dialogue speech LLMs compact physical primitives |

<a name="sec-20-2-5"></a>

### 20.2.5 Failure Boundaries

> **Failure boundary**. Skull attenuation and volume conduction affect scalp EEG. In the Brain2Qwerty typing task, the mean character error rate was about $67\%$ for EEG and $32\%$ for MEG. These figures do not measure spontaneous speech decoding. Silent sEMG interfaces are sensitive to electrode displacement and changes in impedance due to sweat. Low-frequency articulatory codecs (`SPARC`/`Sylber`) compress speech well but struggle to represent broadband non-vocal effects and polyphonic music.

---

<a name="sec-20-3"></a>

## 20.3 `[★★ Advanced]` Domain-Shift Axis 4: Bioacoustics and Industrial Rotating-Machinery Anomaly Detection

Stepping completely outside the human vocal tract delivers the ultimate stress test for "universal audio foundation models": **natural bioacoustics (ecoacoustics)** and **industrial unsupervised anomalous sound detection (UASD)**. Both domains share one striking scientific unity: the very same masked spectrogram autoencoders, self-supervised Transformers, and audio–language alignment primitives can decode rainforest birdsong, deep-ocean whale song, and a micron-scale spall forming on a bearing raceway—provided engineers first dismantle the sampling-rate and Mel-scale cage built for human speech.

<a name="sec-20-3-1"></a>

### 20.3.1 Physical and Information-Theoretic Intuition: Why 16 kHz / 80-Bin Speech Mel Front-Ends Alias Birdsong and Blur Bearing Faults

Because human speech intelligibility sits primarily inside $80\ \mathrm{Hz}\text{–}8\ \mathrm{kHz}$, virtually all speech backbones (Whisper, HuBERT, WavLM, standard neural codecs) hard-code **$f_s = 16\ \mathrm{kHz}$** and **80-bin Mel filterbanks**. Non-human acoustics span far wider physical scales:

- **Bioacoustic Range**: Elephant and blue-whale infrasound falls below **$<20\ \mathrm{Hz}$**, songbird rapid frequency-modulated (FM) chirps crowd **$3\text{–}12\ \mathrm{kHz}$**, and bat echolocation or toothed-whale clicks climb past **$>40\text{–}100\ \mathrm{kHz}$** into ultrasound.
- **Industrial Rotating Machinery**: Early wear on motors, gearboxes, pumps, and bearings produces microsecond impulse trains as rolling elements strike a raceway spall at a low fault frequency (e.g., Ball Pass Frequency Outer, BPFO, typically $50\text{–}300\ \mathrm{Hz}$), repeatedly ringing high-frequency metallic structural resonances at **$2\text{–}10+\ \mathrm{kHz}$**.

Forcing default speech front-ends onto these signals triggers two hard physical distortions. First, **Nyquist spectral aliasing** folds energy above $f_s / 2$ mirror-wise into low bands when anti-aliasing is absent, turning rising birdsong into phantom downward chirps. Second, **Mel high-frequency bandwidth broadening** expands channel widths nearly $7\text{–}8\times$ between $300\ \mathrm{Hz}$ and $6\text{–}7.5\ \mathrm{kHz}$, smearing crisp avian trills and bearing modulation sidebands into indistinguishable blurs.

<a name="sec-20-3-2"></a>

### 20.3.2 Minimal Hand-Worked Toy Examples: Mel High-Frequency Broadening, Nyquist Folding, and Bearing BPFO

Three rapid calculations pin down non-speech front-end and industrial diagnostic physics (experiments `E20-08`, `E20-10`, and `E20-11`):

1. **Mel High-Frequency Broadening Ratio**: Differentiating HTK Mel $m(f) = 2595\log_{10}(1 + f/700)$ shows local channel width $\Delta f(f) \propto (700 + f)$. Across an 80-bin Mel bank, the bandwidth ratio between $6{,}000\ \mathrm{Hz}$ and $300\ \mathrm{Hz}$ needs no lookup table:
   $$\frac{\Delta f(6000)}{\Delta f(300)} = \frac{700 + 6000}{700 + 300} = \frac{6700}{1000} = 6.70\times$$
   At $f_{\max} = 8{,}000\ \mathrm{Hz}$ (`E20-08`), bin width swells from $31.11\ \mathrm{Hz}$ at $300\ \mathrm{Hz}$ to **$208.44\ \mathrm{Hz}$** at $6{,}000\ \mathrm{Hz}$ ($255.11\ \mathrm{Hz}$ at $7{,}500\ \mathrm{Hz}$)—merging a pair of $107\ \mathrm{Hz}$ bearing sidebands into one single high-frequency bin.
2. **Nyquist High-Frequency Folding**: Capturing a $6.2\ \mathrm{kHz}$ bird note on an $f_s = 8\ \mathrm{kHz}$ narrowband recorder without anti-aliasing folds it to $|6200 - 8000 \times \mathrm{round}(6200/8000)| = 1{,}800\ \mathrm{Hz}$. Likewise, a $45\ \mathrm{kHz}$ bat call sampled at $16\ \mathrm{kHz}$ folds to $|45000 - 16000 \times 3| = 3{,}000\ \mathrm{Hz}$, impersonating a human fricative.
3. **Rolling-Bearing Outer-Race Fault Frequency (BPFO)**: Take a 9-ball industrial bearing ($N_b = 9$) running at $1{,}800\ \mathrm{RPM}$ ($f_{\mathrm{shaft}} = 30\ \mathrm{Hz}$) with ball diameter $d_b = 8.2\ \mathrm{mm}$, pitch diameter $D_p = 40.0\ \mathrm{mm}$, and contact angle $\phi = 0^\circ$. Balls strike an outer-race spall at:
   $$\mathrm{BPFO} = \frac{9}{2}\times 30 \times \left(1 - \frac{8.2}{40.0}\right) = 135 \times 0.795 = 107.325\ \mathrm{Hz}$$
   Pure-NumPy Hilbert envelope analysis in `E20-10` locks onto $107.422\ \mathrm{Hz}$ directly from noisy audio, lifting 1× BPFO SNR from $6.52\ \mathrm{dB}$ (healthy) to **$38.60\ \mathrm{dB}$** (faulty).

<a name="sec-20-3-3"></a>

### 20.3.3 Zero-Skip Mathematical Derivation: Mel Resolution Law, Perch 2.0 Transfer Geometry, and DCASE Domain-Shift Anomaly Detection

#### 1. Mel High-Frequency Resolution Decay and Nyquist Aliasing Formula

Differentiating Chapter 0's HTK Mel scale $m(f) = 2595\log_{10}(1 + f/700)$ and multiplying its reciprocal by uniform Mel spacing $\Delta m = \bigl(m(f_{\max}) - m(f_{\min})\bigr)/(M + 1)$ gives local Mel bin bandwidth alongside exact Nyquist aliasing frequency:

$$\begin{aligned}
\Delta f(f) &= \left(\frac{\mathrm{d}m}{\mathrm{d}f}\right)^{-1}\Delta m = \frac{\ln 10}{2595}\bigl(700 + f\bigr)\,\Delta m, \\
f_{\mathrm{alias}}(f;\,f_s) &= \left|f - f_s\,\operatorname{round}\!\left(\frac{f}{f_s}\right)\right| \in \left[0,\; \frac{f_s}{2}\right]
\end{aligned} \tag{20-11}$$

Why does an ascending chirp flip downward under aliasing? Differentiating Eq. `(20-11)` on any odd Nyquist zone $((2m-1)\frac{f_s}{2}, m f_s)$ gives $\mathrm{d}f_{\mathrm{alias}}/\mathrm{d}f = -1$, directly inverting rising $4.2 \to 6.2\ \mathrm{kHz}$ birdsong into falling $3.8 \to 1.8\ \mathrm{kHz}$ ghost sweeps at $f_s = 8\ \mathrm{kHz}$.

Modern bioacoustic models (**BirdNET**, **Perch 2.0**) therefore upgrade front-ends to $32\ \mathrm{kHz}$ or higher with finer spectral resolution, frequently paired with **Per-Channel Energy Normalization (PCEN)** to suppress steady field wind and rain noise dynamically (matching **Figure 139(b)**) so narrowband avian and marine modulations survive layer one. Experiment `E20-08` confirms that upgrading to $32\ \mathrm{kHz}$ / 256 bins sharpens $6\ \mathrm{kHz}$ resolution from $208.44\ \mathrm{Hz}$ down to $82.70\ \mathrm{Hz}$.

![Figure 82: 80 ms Causal Streaming ECoG Onset Latency Comparison and 8 kHz High-Frequency Birdsong Nyquist Aliasing Fold-Back](../figures_en/fig82_ch18_neuro_bio_domain_shift.png)

**How to Read Figure 82 in Three Steps**: This figure pairs two hard physical thresholds spanning §20.2 and §20.3.

1. Figure 82(a) shows the `E20-05` simulation. Relative to the `1,000 ms` dashed line, utterance buffering takes `3,630 ms` and a `500 ms` window takes `630 ms`. An `80 ms` step plus the assumed `130 ms` pipeline takes `210 ms`. The ratio of the first and last budgets is about `17.3×` for these waiting strategies.
2. **Trace the mirror reflection across the `4 kHz` dashed fold line in Panel `(b)` (`E20-08`)**: Above `4 kHz`, the solid teal curve is true `32 kHz` birdsong (`4.2–6.2 kHz`); inside the shaded telephony band below `4 kHz`, the dash-dot rust-red curve is its `8 kHz` narrowband ghost mirror (`1.8–3.8 kHz`).
3. **Follow the red callout arrow**: The `6.2 kHz` peak folds directly down into a `1.8 kHz` trough—compounded by `6.7×` 80-Mel broadening at `6 kHz`, explaining why speech front-ends fail ecoacoustics.

#### 2. Perch 2.0's "Bittern Lesson" and Fine-Grained Prototype Cross-Taxa Transfer Geometry

The **Perch 2.0** paper (`arXiv:2508.04665`) calls its observations on fine-grained species classification **“The Bittern Lesson.”** One way to test transfer is to ask whether features learned mostly from terrestrial animals also help with underwater recordings. A follow-up study (`2512.03219`) examines that question directly.

Perch 2.0 combines supervised pretraining on **14,597 species** with self-distillation, prototype learning and source prediction. Its training data contain almost no marine mammal audio. The follow-up study trained linear classifiers with a few labeled underwater examples. Perch 2.0 embeddings outperformed alternatives on most tasks tested. This supports few-shot transfer. Isotropy requires a separate measurement.

Exercise `E20-09` simulates two representations with prescribed linear projections. Given singular values $\{\sigma_1,\dots,\sigma_D\}$ of the **projection matrix**, define its effective rank by the participation ratio $r_{\mathrm{eff}}=(\sum_j \sigma_j^2)^2/\sum_j \sigma_j^4$. Equal nonzero values give $D$. A single nonzero value gives $1$.

The coarse projection has two singular values of $1$ and fourteen of $0.08$, giving $r_{\mathrm{eff}}=(2+14\times 0.08^2)^2/(2+14\times 0.08^4)\approx2.18259$. For identity input covariance and no noise, the output covariance has spectrum $\sigma_j^2$. Substituting that spectrum into the same formula would give $2.00115$. Observed covariance also depends on the input distribution and additive noise.

The fine projection has $16$ equal nonzero singular values and effective rank $16$. In this simulation, 5-shot prototype accuracy on unseen marine taxa increases from $55.33\%$ to $98.67\%$, a difference of $43.33$ percentage points before rounding.

Earth Species Project's **NatureLM-audio** (`arXiv:2411.07186`) connects a fine-tuned BEATs encoder to Llama-3.1-8B-Instruct. Training uses audio–text pairs from bioacoustics, speech and music. `BEANS-Zero` tests generalization to unseen species. The **`BEANS-Next`** (`arXiv:2610.10663`) [test set](https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Next) contains 37,718 examples across 45 tasks.

The avian benchmark **`BirdSet`** (`arXiv:2403.10380`) trains on over 520,000 focal recordings and evaluates on eight field soundscapes. That focal-to-soundscape shift combines four factors: far-field $1/r^2$ spreading plus atmospheric high-frequency absorption, wind/rain/insect SNR loss, multi-species polyphony, and a $>90\%$ negative-frame class-prior shift.

#### 3. Bearing BPFO Domain-Shift Counterexample and DCASE Task 2 Anomaly Detection

Full vibration-mechanics and Hilbert-envelope derivations for rotating machinery belong to the sister monograph *Microphone Array Signal Processing* (MASP Chapter 14). Here we retain bearing acoustics strictly as a **high-frequency narrowband domain-shift counterexample** for audio foundation models. In **DCASE Task 2**, **Unsupervised Anomalous Sound Detection (UASD)** uses only normal machine sounds to train the anomaly detector. At test time, it must detect faults despite changes in load, RPM, or workshop noise.

> **Cross-Disciplinary First-Principles Physics: The "AM Radio" Analogy for Bearing BPFO and $\mathrm{pAUC}_{0.1}$**
>
> - **Why high-frequency bandpass + Hilbert envelope?** The ball cage orbits at roughly half shaft speed ($\approx \frac{1}{2}f_{\mathrm{shaft}}$), sending $N_b$ balls over an outer-race spall like a tiny hammer ringing a $3.4\ \mathrm{kHz}$ metallic bell $107.3$ times per second—$3.4\ \mathrm{kHz}$ is the high-frequency carrier and $107.3\ \mathrm{Hz}$ is its amplitude envelope (just like AM radio). Baseband FFT barely sees it; filtering $2\text{–}6.5\ \mathrm{kHz}$ isolates the bell, Hilbert demodulation strips the envelope, and a final FFT reveals the sharp $107.3\ \mathrm{Hz}$ fault line.
> - **Why $\mathrm{pAUC}_{0.1}$ instead of full ROC-AUC?** Standardized partial AUC integrates only over $\mathrm{FPR} \in [0, 0.1]$. On a live factory floor, false-alarm rates above $10\%$ trigger alarm fatigue so operators mute monitors—making recall at high FPR operationally useless.

Outer-race impact kinematics are anchored by Eq. `(20-12)` (verified in `E20-10`), while modern DCASE pipelines extract embeddings $\mathbf{z} \in \mathbb{R}^{D}$ from general audio backbones (**PANNs** `1912.10211`, **Audio-MAE** `2207.06405`, **BEATs** `2212.09058`, **EAT** `2401.03497`) and score anomalies via regularized **Mahalanobis Distance** or **PCA-AE** reconstruction error (`E20-11`):

$$\mathrm{BPFO} = \frac{N_b}{2}\,f_{\mathrm{shaft}}\left(1 - \frac{d_b}{D_p}\cos\phi\right) \tag{20-12}$$

Eq. `(20-12)` follows from pure-rolling cage kinematics: with stationary outer race ($v_{\mathrm{out}} = 0$) and inner-race contact speed $v_{\mathrm{in}} = \pi f_{\mathrm{shaft}}(D_p - d_b\cos\phi)$, the cage orbits at $v_{\mathrm{cage}} = \frac{1}{2}v_{\mathrm{in}}$, giving $f_{\mathrm{cage}} = \frac{f_{\mathrm{shaft}}}{2}(1 - \frac{d_b}{D_p}\cos\phi)$ times $N_b$ balls.

This formula breaks by $1\text{–}3\%$ under light-load ball skidding or non-stationary RPM. To demodulate the fault line, form the Hilbert analytic signal $z_a[n] = x_{\mathrm{bp}}[n] + \mathrm{j}\mathcal{H}\{x_{\mathrm{bp}}\}[n]$ from bandpass audio and take the zero-mean envelope $e[n] = |z_a[n]| - \bar{e}$ before FFT to avoid DC bin leakage.

$$d_M^2(\mathbf{z};\,\boldsymbol{\mu}_{\mathrm{src}}, \boldsymbol{\Sigma}_{\mathrm{src}}) = (\mathbf{z} - \boldsymbol{\mu}_{\mathrm{src}})^\top \bigl(\boldsymbol{\Sigma}_{\mathrm{src}} + \varepsilon \mathbf{I}\bigr)^{-1} (\mathbf{z} - \boldsymbol{\mu}_{\mathrm{src}}), \qquad e_{\mathrm{AE}}(\mathbf{z}) = \big\|(\mathbf{I} - \mathbf{V}_r\mathbf{V}_r^\top)(\mathbf{z} - \boldsymbol{\mu}_{\mathrm{src}})\big\|_2^2 \tag{20-13}$$

To see why domain shift breaks an unadapted Mahalanobis detector, note its geometry: Mahalanobis scales the quietest, lowest-variance source directions by $1/\sigma_j$, so even a tiny load or RPM shift along a quiet axis squares into a huge false-anomaly score. Write the regularized covariance as $\tilde{\boldsymbol{\Sigma}}_{\mathrm{src}} = \boldsymbol{\Sigma}_{\mathrm{src}} + \varepsilon \mathbf{I}$.

Let a target operating regime shift normal embeddings by $\boldsymbol{\delta}_{\mathrm{dom}}$ so $\mathbf{z}_{\mathrm{tgt}} = \boldsymbol{\mu}_{\mathrm{src}} + \boldsymbol{\delta}_{\mathrm{dom}} + \boldsymbol{\eta}$ ($\mathbb{E}[\boldsymbol{\eta}] = \mathbf{0}$, $\operatorname{Cov}(\boldsymbol{\eta}) = \boldsymbol{\Sigma}$). Expanding the expected regularized score from Eq. `(20-13)` yields:

$$\begin{aligned}
\mathbb{E}\!\left[d_M^2(\mathbf{z}_{\mathrm{tgt}};\,\boldsymbol{\mu}_{\mathrm{src}}, \boldsymbol{\Sigma}_{\mathrm{src}})\right]
&= \mathbb{E}\!\left[(\boldsymbol{\delta}_{\mathrm{dom}} + \boldsymbol{\eta})^\top \tilde{\boldsymbol{\Sigma}}_{\mathrm{src}}^{-1} (\boldsymbol{\delta}_{\mathrm{dom}} + \boldsymbol{\eta})\right] \\
&= \underbrace{\mathbb{E}\!\left[\boldsymbol{\eta}^\top \tilde{\boldsymbol{\Sigma}}_{\mathrm{src}}^{-1}\boldsymbol{\eta}\right]}_{d_{\mathrm{base}}^2} + 2\,\boldsymbol{\delta}_{\mathrm{dom}}^\top \tilde{\boldsymbol{\Sigma}}_{\mathrm{src}}^{-1}\underbrace{\mathbb{E}[\boldsymbol{\eta}]}_{\mathbf{0}} + \underbrace{\boldsymbol{\delta}_{\mathrm{dom}}^\top \tilde{\boldsymbol{\Sigma}}_{\mathrm{src}}^{-1}\boldsymbol{\delta}_{\mathrm{dom}}}_{\Delta_{\mathrm{shift}}}
\end{aligned} \tag{20-14}$$

Alongside baseline source score $d_{\mathrm{base}}^2$, expanding the third term in the eigenbasis $\{\mathbf{u}_j, \lambda_j\}$ of $\boldsymbol{\Sigma}_{\mathrm{src}}$ gives $\Delta_{\mathrm{shift}} = \sum_{j=1}^D (\mathbf{u}_j^\top\boldsymbol{\delta}_{\mathrm{dom}})^2 / (\lambda_j + \varepsilon)$. Even a modest Euclidean shift along low-variance eigenvectors explodes $\Delta_{\mathrm{shift}}$ to `62.58`, pushing normal target clips above source faults and degrading $\mathrm{pAUC}_{0.1}$.

The **DCASE 2024–2025 First-Shot track (`2406.07250`, `2506.10097`)** targets deployment on new machine types without machine-specific hyperparameter tuning. As an example, use a few normal target-domain samples to estimate a second center. Share the source covariance and take the smaller of the two squared Mahalanobis distances.

$$d_{\mathrm{adapt}}^2(\mathbf{z}) = \min\!\Bigl(d_M^2(\mathbf{z};\,\boldsymbol{\mu}_{\mathrm{src}}, \boldsymbol{\Sigma}_{\mathrm{src}}),\;\; d_M^2(\mathbf{z};\,\hat{\boldsymbol{\mu}}_{\mathrm{tgt}}, \boldsymbol{\Sigma}_{\mathrm{src}})\Bigr) \tag{20-15}$$

**DCASE 2026's noise-aware track** (`arXiv:2606.01578`) allows two synchronized audio channels recorded near and far from the target machine. The distant microphone usually picks up more ambient noise and less direct machine sound, making it a potential noise reference for the front ends in Chapter 18. If the reference also captures an anomalous sound, subtraction can weaken the very cue we need. Compare both false alarms and misses against a single-microphone baseline under the same operating conditions and at the same threshold.

Experiment `E20-11` verifies Eqs. `(20-14)` and `(20-15)` end to end. Source Mahalanobis $\mathrm{pAUC}_{0.1} = 1.0000$ plunges to **$0.6957$** under mixed domain shift (analytic $\Delta_{\mathrm{shift}} = 62.58$, empirical $60.17$; PCA-AE AUC drops to $0.7175$).

Adapting with 16 target-normal clips restores Mahalanobis $\mathrm{pAUC}_{0.1}$ to **$0.9997$** and PCA-AE AUC to $1.0000$. Under intense workshop noise bursts, DCASE 2026 dual-mic cancellation lifts crashed single-mic $\mathrm{pAUC}_{0.1}$ from **$0.5432$** all the way to **$0.9937$**.

![Figure 82b: DCASE 2025 Bearing Operating-Regime Domain Shift with 16-Shot Dual-Center Adaptation and DCASE 2026 Dual-Mic Noise Cancellation pAUC](../figures_en/fig82b_ch18_industrial_dcase_shift.png)

**How to Read Figure 82b in Three Steps**: This split figure isolates two industrial field failures from `E20-11`, both anchored on the dashed `Random 0.50` floor.

1. **Inspect DCASE 2025 regime shift in Panel `(a)`**: In-domain source $\mathrm{pAUC}_{0.1}$ reaches `1.0000`; mixing load/RPM shifts without adaptation lowers this score by `0.3043` to `0.6957`; building a 16-shot dual-center minimum distance restores `0.9997`.
2. **Inspect DCASE 2026 workshop noise in Panel `(b)`**: Under loud ambient factory noise, a single near-field mic collapses near chance (`0.5432`); adding a far-field reference mic for spatial cancellation rescues `+0.4505` to `0.9937`.
3. **Combine both halves into the industrial rule**: Few-shot recalibration handles *intrinsic machine regime shift*, whereas dual-mic cancellation handles *extrinsic ambient workshop bursts*.

> **Listening Comparison (Groups D & E Mechanism-Verification Synthetic Audio, Shared Gain Within Each Group; lower volume first, no autoplay)**: These four $16\ \mathrm{kHz}$ clips let you hear high-frequency birdsong folding into low-frequency "ghost downward chirps" under $8\ \mathrm{kHz}$ aliasing, alongside healthy versus BPFO-spalled ($107.325\ \mathrm{Hz}$) rolling-bearing audio.
>
> | Audio File | Group & Shared Gain | RMS / Peak (dBFS) | Key Timestamps, Quantitative Cues & Auditory Notes |
> |---|---|---|---|
> | [`ch19_birdsong_fm_chirp.wav`](../codes/chapters/ch19/audio/ch19_birdsong_fm_chirp.wav) | Axis 4 Bio (`0.9122`) | $-9.29$ / $-2.15$ | Four crisp avian FM chirps (`3.0–7.5 kHz`) at `0.12 / 0.76 / 1.40 / 2.04 s`, with a full-clip Hann window giving **$95.85\%$** energy at or above $4\ \mathrm{kHz}$ |
> | [`ch19_birdsong_aliased_8k.wav`](../codes/chapters/ch19/audio/ch19_birdsong_aliased_8k.wav) | Axis 4 Bio (`0.9122`) | $-9.34$ / $-1.41$ | Downsampled to $8\ \mathrm{kHz}$ without anti-aliasing at identical timestamps: energy above $4\ \mathrm{kHz}$ hits $0.0\%$, folding bright upward chirps into low downward ghosts |
> | [`ch19_bearing_healthy.wav`](../codes/chapters/ch19/audio/ch19_bearing_healthy.wav) | Axis 4 Bearing (`0.5847`) | $-17.89$ / $-7.88$ | Across `0.00–2.56 s`: smooth $30\ \mathrm{Hz}$ shaft harmonics and steady floor; envelope BPFO SNR $7.06\ \mathrm{dB}$, excess kurtosis $-0.45$ |
> | [`ch19_bearing_fault_bpfo.wav`](../codes/chapters/ch19/audio/ch19_bearing_fault_bpfo.wav) | Axis 4 Bearing (`0.5847`) | $-16.20$ / $-1.41$ | Across `0.00–2.56 s`: metallic periodic ticking ($107.325\ \mathrm{Hz}$ ringing $3.4\ \mathrm{kHz}$ resonance); envelope BPFO SNR jumps to **$37.99\ \mathrm{dB}$** |
>
> **Listening check.** Compare the original with the 8 kHz aliased version. The first chirp starts at `0.12 s` and sweeps upward. Its aliased peak rises and then falls after crossing 4 kHz. The second chirp starts at `0.76 s` and originally sweeps downward. In the bearing pair, listen for short impulses over the low hum.

<a name="sec-20-3-4"></a>

### 20.3.4 Evolution of Bioacoustic and Industrial Anomaly Foundation Models

| Model or Challenge | Institution & Verified Source | Architecture & Training Paradigm | Breakthrough & Selection Takeaway |
|---|---|---|---|
| **PANNs / Audio-MAE** | Kong et al. (`1912.10211`) / Huang et al. (`2207.06405`) | Large-scale AudioSet CNN14 / Wavegram-Logmel & 80%-mask ViT spectrogram MAE | Classic transfer backbones for general, clinical, bioacoustic, and industrial audio representations |
| **BirdNET / 3.0+** | Cornell Lab / TU Chemnitz (*Ecol. Inform.*, 2021) | Compact spectrogram CNN classifier ($32\ \mathrm{kHz}$ front-end) | Edge biodiversity standard; license trap `L25`: **3.0+** is **Apache-2.0 + AUP**, whereas legacy $\le 2.4$ is **CC-BY-NC-SA-4.0** |
| **BirdSet** | Rauch et al. (`2403.10380`) | **>520k focal clips** ($>6{,}800\ \mathrm{h}$ train $+ >400\ \mathrm{h}$ across 8 soundscapes) | Premier open avian benchmark isolating focal-to-soundscape field domain shift |
| **BEANS / AVES / BEANS-Next** | Earth Species Project (`2210.12300` / `2210.14493` / `2610.10663`) | Multi-taxa suite + HuBERT animal SSL $\to$ **BEANS-Next** (**45 tasks / 37,718 examples**) | Scales bioacoustics from single-label tagging to cross-taxa audio–language QA and instruction evaluation |
| **BioLingual** | Robinson et al. / ESP (`2308.04978`) | CLAP-style contrastive audio–text pre-training (*AnimalSpeak*) | Unlocks zero-shot text-prompted wildlife species retrieval and classification |
| **NatureLM-audio** | Earth Species Project (`2411.07186`) | Fine-tuned BEATs + Llama-3.1-8B-Instruct (bio + speech + music) | First bioacoustic audio LLM (`BEANS-Zero`); license trap `L25`: MIT code, weights **CC-BY-NC-SA-4.0 + Llama-3.1** (non-commercial) |
| **Google Perch 2.0** | Google Research / DeepMind (`2508.04665` / `2512.03219`) | **14,597-species** fine-grained supervision + self-distillation + prototypes + source prediction | With linear classifiers trained on a few labeled underwater recordings, Perch 2.0 embeddings outperformed alternatives on most tasks tested |
| **DCASE 2024–2026 Task 2** | Nishida, Harada et al. (`2406.07250` / `2506.10097` / `2606.01578`) | 2024–2025 First-Shot cross-domain UASD $\to$ 2026 dual-mic Noise-Aware UASD | Eliminates per-machine tuning via BEATs/EAT embeddings, Mahalanobis/KNN scoring, and near/far-field reference suppression |
| **FD-LLM & AeroGPT** | Industrial Diagnostics (`2412.01218` / `2506.16225`) | Spectral statistics / Vibration Signal Alignment (VSA) + diagnostic LLMs | Moves beyond opaque scalar scores to natural-language root-cause reasoning and aero-bearing maintenance guidance |

<a name="sec-20-3-5"></a>

### 20.3.5 Failure Boundaries

> **Failure Boundary**: At $16\ \mathrm{kHz}$ sampling, a 6.2 kHz bird call lies within the passband. Downsampling to 8 kHz without anti-aliasing folds energy above $4\ \mathrm{kHz}$. Even before downsampling, an 80-bin Mel front end can blur details because bins at 6 kHz are $6.7\times$ as wide as those at 300 Hz. In industrial UASD, fitting source-only Mahalanobis covariance without few-shot target adaptation or far-field reference mics lets load, RPM, or adjacent-machine noise shifts collapse $\mathrm{pAUC}_{0.1}$ rapidly.

---

<a name="sec-20-4"></a>

## 20.4 Four-Axis Failure-Boundary Ledger and 11 Zero-GPU Exercises (`E20-01` – `E20-11`)

<a name="sec-20-4-1"></a>

### 20.4.1 Chapter-Wide Domain-Shift Selection and Failure-Boundary Table (Axes 2–4)

Before executing the 11 zero-GPU experiments, review this concise ledger mapping Axes 2–4 (Axis 1 on tonal pitch and code-switching moved to Chapter 3 §3.3.4 and Chapter 4 §4.2.5) to the clean-speech assumption each breaks, its one-sentence falsifiable failure boundary, and verified engineering remedies:

| Domain-Shift Axis | Clean-Speech Assumption Broken | One-Sentence Falsifiable Failure Boundary | Verified Engineering Remedies |
|---|---|---|---|
| **Axis 2: Accessible & Clinical** | Fluent adult rate; $600\ \mathrm{ms}$ silence ends turns; unbiased hardware | Default $600\ \mathrm{ms}$ VAD interrupts $>70\%$ of stuttering blocks; $30\ \mathrm{s}$ chunks clip slow dysarthria; hardware confounding fabricates $>0.85$ fake clinical AUC | Syntax–SED adaptive hangover + personal LoRA; **Subject/Device/Site-Disjoint splits** + orthogonal deconfounding + non-diagnostic bounds |
| **Axis 3: Neural & Articulatory** | Airborne broadband pressure input; utterance buffering acceptable | Utterance-buffered ECoG adds $>3.5\ \mathrm{s}$ latency blocking dialogue; unregularized AAI amplifies noise $>2.8\times$ on ill-conditioned vocal-tract maps | **$80\ \mathrm{ms}$ causal streaming transducer**; $5\text{–}15\ \mathrm{Hz}$ second-difference smooth inversion (**SPARC**) & $4.5\ \mathrm{Hz}$ syllabic coding (**Sylber 2.0**) |
| **Axis 4: Bio- & Industrial Acoustics** | Informative energy lies in $80\ \mathrm{Hz}\text{–}8\ \mathrm{kHz}$; stationary single mic | 80-bin speech Mel blurs $6\ \mathrm{kHz}$ by $6.7\times$ and $8\ \mathrm{kHz}$ sampling aliases birdsong; unadapted regime shifts drop DCASE $\mathrm{pAUC}_{0.1}$ below $0.70$ | Upgrade to $f_s \ge 32\ \mathrm{kHz}$ fine spectra + **Perch 2.0** fine-grained prototypes; dual-center adaptation + **DCASE 2026 dual-mic noise-aware** |

<a name="sec-20-4-2"></a>

### 20.4.2 Eleven Zero-GPU Exercises (`E20-01` – `E20-11`)

All 11 exercises run deterministically in pure NumPy without a GPU via [`tonal_clinical_bio_toy.py`](../codes/chapters/ch19/core/tonal_clinical_bio_toy.py) and [`chapter19_experiments.py`](../codes/chapters/ch19/chapter19_experiments.py), paired with 10 shared-gain deterministic WAVs (8 audited here in Groups B–E plus 2 Mandarin tone clips linked from Chapter 3 §3.3.4) from [`generate_ch19_audio.py`](../codes/chapters/ch19/examples/generate_ch19_audio.py). Run the three commands from the repository root to verify every figure and audio checksum in under $0.1\ \mathrm{s}$:

```bash
.venv/bin/python -m codes.chapters.ch19.chapter19_experiments --lang en
.venv/bin/python -m codes.chapters.ch19.examples.generate_ch19_audio --check
# The generator prints its listening guide in Chinese. Follow the English notes below.
.venv/bin/python -m codes.chapters.ch19.examples.generate_ch19_audio --guide
```

All 11 exercises follow a four-tier progression roadmap; IDs `E20-01`–`E20-11` remain stable with collapsible intuition hints and reference answers (solve independently before expanding):

| Tier | Exercise IDs | Core Training Focus & Prerequisite Topics |
|---|---|---|
| **`[T1 Warmup]` Warmup Intuition** | [E20-02](#e20-02), [E20-05](#e20-05) | Dysarthric VSA/30 s truncation, ECoG streaming latency ledger |
| **`[T2 Derive]` Hand Derivation** | [E20-01](#e20-01), [E20-07](#e20-07), [E20-08](#e20-08) | Stuttering `erfc` cutoffs, Sylber 2.0 rate ledger, Mel broadening & folding |
| **`[T3 Lab]` Coding Experiment** | [E20-03](#e20-03), [E20-04](#e20-04), [E20-09](#e20-09), [E20-10](#e20-10) | Simulated device confounding, respiratory probes, Perch 2.0 transfer, BPFO envelope |
| **`[T4 System]` System Design** | [E20-06](#e20-06), [E20-11](#e20-11) | SPARC ill-posed Sylvester smooth inversion, DCASE dual-center adaptation & dual-mic noise cancellation |

<a id="e20-01"></a>

#### E20-01: `[T2 Derive]` Stuttering Silent-Block Default VAD Cutoffs vs. Adaptive Hangover Rescue

**Problem**: A speaker who stutters exhibits $200$ mid-clause silent blocks distributed as $\ln T_{\mathrm{block}} \sim \mathcal{N}(6.75, 0.45^2)$ in $\mathrm{ms}$ (median $\approx 854\ \mathrm{ms}$). Compute theoretical cutoff probabilities at $600\ \mathrm{ms}$ and $1{,}800\ \mathrm{ms}$ via Eq. `(20-1)`. Then apply Eq. `(20-2)` adaptive hangover ($T_{\mathrm{base}} = 600\ \mathrm{ms}$, $\Delta T_{\max} = 1{,}400\ \mathrm{ms}$, $\alpha_{\mathrm{sed}} = 0.5$, $p_{\mathrm{cont}} \in [0.68, 0.96]$, $s_{\mathrm{disf}} \in [0.55, 0.95]$) and check fluent turn-end latency ($p_{\mathrm{cont}} = 0.05$, $s_{\mathrm{disf}} = 0$).

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Compute $\ln 600 \approx 6.3969$ and $\ln 1800 \approx 7.4955$, form $z = (\ln T_{\mathrm{hang}} - 6.75)/0.45$, and evaluate right-tail probability $1 - \Phi(z) = \frac{1}{2}\operatorname{erfc}(z/\sqrt{2})$.
- **Common Pitfall**: Omitting the $\sqrt{2}$ factor inside $\operatorname{erfc}(z/\sqrt{2})$, which throws off both $78.37\%$ and $4.88\%$.
- **Try It Yourself**: Evaluate Eq. `(20-1)` at $1{,}500\ \mathrm{ms}$ and compare the theoretical probability with the fraction $20/200$ in Figure 81(a).

</details>

<details>
<summary>🔑 Key Step</summary>

Evaluating Eq. `(20-1)` at $600\ \mathrm{ms}$ gives $(\ln 600 - 6.75) / (0.45\sqrt{2}) \approx -0.5548$, yielding a theoretical tail cutoff probability of $78.37\%$, which drops to $4.88\%$ when patience expands to $1{,}800\ \mathrm{ms}$.

</details>

<details>
<summary>✅ Final Answer</summary>

Across the $200$ simulated blocks, fixed $600\ \mathrm{ms}$ VAD prematurely cuts off $75.0\%$ of utterances ($150$ interruptions). Syntax–SED adaptive hangover raises the mid-clause tolerance window (mean $1{,}989\ \mathrm{ms}$) and slashes premature cutoffs to $4.5\%$ ($9$ interruptions), rescuing $94.0\%$ of lost turns. At a fluent turn ending, hangover remains crisp:

$$
T_{\mathrm{hang}}^{\mathrm{adapt}} = 600 + 1400 \times 0.05 = 670.0\ \mathrm{ms}.
$$

</details>

<a id="e20-02"></a>

#### E20-02: `[T1 Warmup]` Dysarthric Vowel Space Area Collapse, FCR Elevation, and 30 s Truncation

**Problem**: Canonical healthy adult corner vowels $(F_1, F_2)$ sit at `/a/(730, 1090)`, `/i/(270, 2290)`, and `/u/(300, 870)` $\mathrm{Hz}$; here a moderate dysarthria triangle—slightly wider than §20.1.2's severe example—centralizes them to `/a/(580, 1260)`, `/i/(380, 1790)`, and `/u/(400, 1140)` $\mathrm{Hz}$. (1) Compute Vowel Space Area (VSA), collapse percentage, and Formant Centralization Ratio (FCR) via Eq. `(20-3)`. (2) Compare durations of a $35$-word sentence at $140\ \mathrm{WPM}$ vs. $48\ \mathrm{WPM}$ and the tail lost to a rigid $30\ \mathrm{s}$ chunk.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Compute VSA with the 2D shoelace triangle determinant; for FCR, put the two maximum frequencies $F_{2i} + F_{1a}$ in the denominator and the other four formants in the numerator.
- **Common Pitfall**: Dropping the leading $\frac{1}{2}$ in the shoelace formula—that doubles absolute area even though the relative collapse percentage stays unchanged.
- **Try It Yourself**: Plug in a collapsed neutral schwa $(500, 1500)$ for all three vowels to verify $\mathrm{VSA} = 0$ and $\mathrm{FCR} = 2.0$ identically.

</details>

<details>
<summary>🔑 Key Step</summary>

(1) Applying Eq. `(20-3)` directly to both formant triangles gives:

- **Healthy speech**: $\mathrm{VSA} = 308{,}600.0\ \mathrm{Hz}^2$, $\mathrm{FCR} = (870 + 1090 + 270 + 300) / (2290 + 730) = 0.8377$.
- **Dysarthric speech**: $\mathrm{VSA} = 59{,}700.0\ \mathrm{Hz}^2$, $\mathrm{FCR} = (1140 + 1260 + 380 + 400) / (1790 + 580) = 1.3418$.

</details>

<details>
<summary>✅ Final Answer</summary>

Dysarthria collapses acoustic vowel space by $(1 - 59700 / 308600) \times 100\% = 80.65\%$ while sharply elevating FCR due to reduced articulatory range.

(2) A $35$-word sentence takes $35 / 140 \times 60 = 15.0\ \mathrm{s}$ at $140\ \mathrm{WPM}$ (fitting cleanly inside $30\ \mathrm{s}$), but stretches to $43.75\ \mathrm{s}$ at $48\ \mathrm{WPM}$, causing a $30\ \mathrm{s}$ encoder window to truncate $(43.75 - 30) / 43.75 = 31.43\%$ of the utterance. Accessible ASR must avoid hard $30\ \mathrm{s}$ clipping and personalize acoustic adaptation.

</details>

<a id="e20-03"></a>

#### E20-03: `[T3 Lab]` Simulated Device Confounding and Orthogonal Deconfounding

**Problem**: In a simulated respiratory cohort ($400$ train, $400$ test), true biological signal is modest (effect $0.55$), whereas recording device correlates with positive diagnosis at probability $0.90$ in training (device shift $3.2$). Using Eq. `(20-4)`, evaluate a naive ridge classifier and Eq. `(20-5)` within-class orthogonal deconfounding on random-split, device-balanced, and device-inverted hospital splits, alongside device-leakage AUC.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Run `chapter19_experiments.py` and compare all four AUC columns, noting how the naive model flips below $0.50$ into an anti-predictor on the device-inverted site.
- **Common Pitfall**: Judging projection by the lower random-split AUC alone. Check device leakage, balanced AUC and reversed AUC as well.
- **Try It Yourself**: Consider what happens to genuine biological signal if you replace Eq. `(20-5)`'s within-class difference $\mathbf{v}_{\mathrm{within}}$ with a raw pooled device-mean difference.

</details>

<details>
<summary>🔑 Key Step</summary>

Classifier AUC across all four evaluation protocols (matching **Figure 81(b)** bar for bar) exposes classic shortcut learning:

| Classifier Pipeline | Random-Split AUC | Device Leakage AUC | Balanced-Site AUC | Inverted-Site AUC |
|---|---|---|---|---|
| Naive ridge classifier | $0.8646$ | $0.9850$ | $0.4786$ | $0.1067$ |
| Within-class orthogonal projection | $0.5343$ | $0.5763$ | $0.5879$ | $0.5559$ |

</details>

<details>
<summary>✅ Final Answer</summary>

The naive model scores $0.8646$ on the random split, with device-leakage AUC of $0.9850$. Its AUC falls to $0.4786$ on the balanced split and $0.1067$ on the reversed split.

After projecting out the estimated within-class device direction with Eq. `(20-5)`, both balanced and reversed AUC exceed chance in this simulation. Testing transfer still requires subject-, device- and site-disjoint splits.

</details>

<a id="e20-04"></a>

#### E20-04: `[T3 Lab]` Synthetic Dry-Cough Impulses vs. Expiratory Wheeze Narrowband Harmonics

**Problem**: On deterministic $16\ \mathrm{kHz}$ synthetic dry-cough and expiratory-wheeze probes with ear-safe loudness calibration (shared gain `0.9171`, `4.22 dB` RMS difference), compute time-domain excess kurtosis ($0.0$ for Gaussian), crest factor (peak-to-RMS ratio), spectral flatness, and narrowband peak-to-median ratio ($\mathrm{dB}$). Contrast both physical signatures and state the non-diagnostic boundary.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Dry cough is a transient broadband impulse (high excess kurtosis, high crest factor, high spectral flatness), whereas expiratory wheeze is a sustained narrowband oscillation (low kurtosis, near-zero flatness, towering peak-to-median ratio).
- **Common Pitfall**: Confusing this chapter's **excess kurtosis** $\kappa - 3$ with Chapter 19's raw kurtosis $\kappa$—smooth sinusoidal waveforms naturally yield negative excess kurtosis (here $-0.452$).
- **Try It Yourself**: Audition Group C and verify that balancing RMS within `4.22 dB` keeps both physical signatures completely distinct while protecting headphone listeners.

</details>

<details>
<summary>🔑 Key Step</summary>

Deterministic time–frequency descriptors on the ear-safe calibrated probes cleanly separate impulsive airway clearance from resonant airway obstruction:

| Respiratory Acoustic Probe | Excess Kurtosis | Crest Factor | Spectral Flatness | Peak-to-Median Ratio |
|---|---|---|---|---|
| Synthetic dry cough | $33.247$ | $13.298$ | $0.4535$ | $18.066\ \mathrm{dB}$ |
| Synthetic expiratory wheeze | $-0.452$ | $2.442$ | $0.0001$ | $75.659\ \mathrm{dB}$ |

</details>

<details>
<summary>✅ Final Answer</summary>

Dry cough releases an explosive glottal burst with broadband noise energy, driving high excess kurtosis ($33.247$), high crest factor ($13.298$), and broadband spectral flatness ($0.4535$). Expiratory wheeze reflects sustained ~`450 Hz` airway self-oscillation, yielding smooth continuous amplitude (excess kurtosis $-0.452$), near-zero flatness ($0.0001$), and a $75.659\ \mathrm{dB}$ narrowband harmonic peak.

</details>

<a id="e20-05"></a>

#### E20-05: `[T1 Warmup]` ★ 80 ms Causal Streaming ECoG vs. Utterance-Buffered Latency Budget

**Problem**: A cortical ECoG brain-to-voice pipeline spends $28\ \mathrm{ms}$ in the encoder, $22\ \mathrm{ms}$ in the transducer decoder, $45\ \mathrm{ms}$ in the neural vocoder, and $35\ \mathrm{ms}$ in playback buffering. Using Eqs. `(20-6)`–`(20-7)`, compare $80\ \mathrm{ms}$ causal streaming, a $500\ \mathrm{ms}$ sliding window, and $3{,}500\ \mathrm{ms}$ utterance batching on onset latency, speedup ratio, causal $\mathrm{RTF}_{\mathrm{causal}}$, and ratio against the $5\ \mathrm{ms}$ open-fit hearing-aid comb-filtering limit.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Sum the four fixed downstream stages first ($130\ \mathrm{ms}$), then add each mode's wait ($80 / 500 / 3500\ \mathrm{ms}$). Remember $\mathrm{RTF}_{\mathrm{causal}}$ includes only the three compute stages (excluding the $35\ \mathrm{ms}$ playout buffer).
- **Common Pitfall**: Assuming $\mathrm{RTF}_{\mathrm{causal}} = 1.1875 > 1$ makes streaming impossible—pipelining the three stages across overlapping steps prevents backlog as long as the slowest single stage ($45\ \mathrm{ms}$) is under $80\ \mathrm{ms}$.
- **Try it yourself.** Compare **Figure 139(a)** and **Figure 82(a)**. Identify the waiting and processing terms in the `210 ms` onset budget and the feedback path constrained by the `5 ms` hearing-aid reference.

</details>

<details>
<summary>🔑 Key Step</summary>

Fixed compute and buffering stages sum to $28 + 22 + 45 + 35 = 130.0\ \mathrm{ms}$. Substituting into Eqs. `(20-6)`–`(20-7)` yields:

- **$80\ \mathrm{ms}$ causal streaming**: $L_{\mathrm{stream}} = 80 + 130 = 210.0\ \mathrm{ms}$, well under the $1{,}000\ \mathrm{ms}$ conversational ceiling; sequential compute $\mathrm{RTF}_{\mathrm{causal}} = (28 + 22 + 45)/80 = 1.1875 > 1$, so deployment pipelines all three stages (slowest stage $45\ \mathrm{ms} < 80\ \mathrm{ms}$) to prevent queue drift.
- **$500\ \mathrm{ms}$ quasi-streaming window**: $L_{\mathrm{win}} = 500 + 130 = 630.0\ \mathrm{ms}$ (middle bar in **Figure 82(a)**).
- **Utterance batching**: $L_{\mathrm{utt}} = 3500 + 130 = 3{,}630.0\ \mathrm{ms}$ (over $3.6\ \mathrm{s}$), breaking natural turn-taking cadence.

</details>

<details>
<summary>✅ Final Answer</summary>

The estimated onset latency ratio is $3630.0 / 210.0 \approx 17.29\times$. This ratio alone cannot predict the participant’s communication ability. Nevertheless, $210.0\ \mathrm{ms}$ is $42.0\times$ the $5.0\ \mathrm{ms}$ hearing-aid comb-filtering wall, underscoring why neural prostheses and acoustic hearing aids obey distinct physical latency budgets.

</details>

<a id="e20-06"></a>

#### E20-06: `[T4 System]` ★ SPARC Ill-Posed Acoustic-to-Articulatory Inversion and Kinematic Smoothing

**Problem**: A $1.0\ \mathrm{s}$, $50\ \mathrm{Hz}$ ($T = 50$ frames) 4-channel smooth articulatory trajectory ($2\text{–}4.5\ \mathrm{Hz}$) passes through an ill-conditioned $6 \times 4$ vocal-tract forward map $\mathbf{A}$ with singular values $(1.5, 0.9, 0.35, 0.06)$ plus Gaussian observation noise ($\sigma = 0.08$). Solve Eqs. `(20-8)`–`(20-10)` for unregularized inversion ($\lambda_{\mathrm{kin}} = 0$) versus second-difference kinematic smoothing ($\lambda_{\mathrm{kin}} = 0.35$). Report $\kappa(\mathbf{A})$, RMSE reduction, and the KKT gradient norm.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Condition number is $\kappa(\mathbf{A}) = \sigma_{\max}/\sigma_{\min}$; spectral decoupling in Eq. `(20-10)` breaks the coupled Sylvester problem into $T = 50$ tiny $4\times 4$ symmetric positive-definite solves before projecting back via $\mathbf{Q}$.
- **Common Pitfall**: Forgetting to transpose each row equation going from `(19-9)` to `(19-10)`, or confusing second-difference $\mathbf{D}_2^\top \mathbf{D}_2$ with a first-difference penalty.
- **Try It Yourself**: Notice why pushing $\lambda_{\mathrm{kin}}$ too high (e.g., $\lambda_{\mathrm{kin}} = 100$) raises RMSE back up—excessive fourth-order low-pass filtering smooths out genuine $4.5\ \mathrm{Hz}$ articulatory motion too.

</details>

<details>
<summary>🔑 Key Step</summary>

The forward vocal-tract matrix has condition number

$$
\kappa(\mathbf{A}) = \frac{1.5}{0.06} = 25.0.
$$

</details>

<details>
<summary>✅ Final Answer</summary>

Without temporal regularization ($\lambda_{\mathrm{kin}} = 0$), inverting the tiny $0.06$ singular value amplifies observation noise by $1/0.06 \approx 16.7\times$ along the weakest singular direction, yielding RMSE $0.7590$. Adding second-difference smoothing ($\lambda_{\mathrm{kin}} = 0.35$) and solving spectrally via Eq. `(20-10)` achieves KKT gradient norm $8.56 \times 10^{-12}$ (exact global optimum) while fourth-order low-pass damping ($\mu_k \propto \omega_k^4$) slashes RMSE to $0.2640$—a $2.88\times$ error reduction. Exploiting the physical $5\text{–}15\ \mathrm{Hz}$ low-pass mechanics of human articulators stabilizes ill-posed acoustic inversion.

</details>

<a id="e20-07"></a>

#### E20-07: `[T2 Derive]` ★ SPARC (50 Hz) vs. Sylber 2.0 (4.5 Hz) 60-Second Sequence and Bitrate Ledger

**Problem**: For $60\ \mathrm{s}$ of continuous speech, compare token counts and estimated bitrates across four representations: $50\ \mathrm{Hz}$ SSL (HuBERT at $9\ \mathrm{bits/frame}$ for 512 units), $50\ \mathrm{Hz}$ SPARC articulatory features (canonical 12 EMA + 2 primary source = 14 channels at $8\ \mathrm{bits/channel}$; the script's extended budget uses 17 channels), $12.5\ \mathrm{Hz}$ Mimi (8 codebooks, $1.10\ \mathrm{kbps}$), and $4.5\ \mathrm{Hz}$ Sylber 2.0 syllabic units (at 12 bits per unit). Compute the compression factor of Sylber 2.0 relative to $50\ \mathrm{Hz}$ frames.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Sequence length $= \text{rate} \times 60\ \mathrm{s}$; effective bitrate $= \text{rate} \times \text{bits per step}$.
- **Common Pitfall**: Dropping the channel multiplier (14 or 17 channels) on continuous SPARC frames, or confusing the $4.5\ \mathrm{Hz}$ syllabic rate with bitrate.
- **Try It Yourself**: Since Transformer self-attention memory scales quadratically as $O(T^2)$, how much smaller is the attention matrix at $4.5\ \mathrm{Hz}$ vs. $50\ \mathrm{Hz}$? (Hint: $11.11^2 \approx 123\times$.)

</details>

<details>
<summary>🔑 Key Step</summary>

Multiplying each representation's frame rate by $60\ \mathrm{s}$ and applying its bit-width assumptions gives the ladder below:

| Speech Representation | Frame / Unit Rate | 60 s Sequence Length | Compression vs. 50 Hz | Estimated Bitrate |
|---|---|---|---|---|
| 50 Hz SSL (HuBERT, 9 bits/frame) | $50.0\ \mathrm{Hz}$ | $3{,}000$ frames | $1.00\times$ | $450.0\ \mathrm{bps}$ |
| 50 Hz SPARC (12 EMA + 2 source, 8 bits/ch) | $50.0\ \mathrm{Hz}$ | $3{,}000$ frames | $1.00\times$ | $5{,}600.0\ \mathrm{bps}$ (17-ch ext. $6{,}800.0\ \mathrm{bps}$) |
| 12.5 Hz Mimi (8 codebooks) | $12.5\ \mathrm{Hz}$ | $750$ frames | $4.00\times$ | $1{,}100.0\ \mathrm{bps}$ |
| 4.5 Hz Sylber 2.0 (syllabic, 12 bits/unit) | $4.5\ \mathrm{Hz}$ | $270$ units | $11.11\times$ | $54.0\ \mathrm{bps}$ |

</details>

<details>
<summary>✅ Final Answer</summary>

Aligning discretization to the natural $4.5\ \mathrm{Hz}$ syllabic tempo shrinks 60-second sequences from $3{,}000$ frames to $270$ units ($50 / 4.5 = 11.11\times$ shorter) at an ultra-low $4.5 \times 12 = 54.0\ \mathrm{bps}$, drastically easing long-context attention and KV-cache pressure.

</details>

<a id="e20-08"></a>

#### E20-08: `[T2 Derive]` ★ High-Frequency Birdsong/Ultrasound Aliasing and 80-Bin Mel Broadening Law

**Problem**: (1) Using Eq. `(20-11)`, compute local bin widths $\Delta f(f)$ of an 80-bin HTK Mel bank ($0\text{–}8\ \mathrm{kHz}$) at $300$, $6{,}000$, and $7{,}500\ \mathrm{Hz}$, the $6\ \mathrm{kHz}$-to-$300\ \mathrm{Hz}$ broadening factor, and compare against a 256-bin $32\ \mathrm{kHz}$ front end ($f_{\max} = 16\ \mathrm{kHz}$) at $6{,}000\ \mathrm{Hz}$. (2) Compute Nyquist foldover frequencies for a $6.2\ \mathrm{kHz}$ bird call sampled at $8\ \mathrm{kHz}$ and a $45\ \mathrm{kHz}$ bat call sampled at $16\ \mathrm{kHz}$.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Because inverse HTK Mel slope scales with $700 + f$, any bandwidth ratio is simply $(700 + f_2)/(700 + f_1)$; for aliasing, find the integer multiple of $f_s$ nearest to $f$ and take the absolute difference.
- **Common Pitfall**: Dividing Mel span by $M = 80$ instead of the $M + 1 = 81$ triangular-filter intervals, or picking integer $2$ instead of nearest integer $3$ ($3\times 16 = 48\ \mathrm{kHz}$) for $45\ \mathrm{kHz}$ aliasing.
- **Try It Yourself**: Check **Figure 82(b)** to find where a $5.0\ \mathrm{kHz}$ call folds under $8\ \mathrm{kHz}$ sampling, then listen to `ch19_birdsong_aliased_8k.wav`.

</details>

<details>
<summary>🔑 Key Step</summary>

(1) Across $0\text{–}8\ \mathrm{kHz}$, $m(8000) \approx 2840.02\ \mathrm{mel}$ gives step $\Delta m = 2840.02 / 81 \approx 35.06\ \mathrm{mel}$. Eq. `(20-11)` scales width linearly with $700 + f$:

- Local 80-bin width widens from $31.11\ \mathrm{Hz}$ at $300\ \mathrm{Hz}$ to $208.44\ \mathrm{Hz}$ at $6{,}000\ \mathrm{Hz}$ and $255.11\ \mathrm{Hz}$ at $7{,}500\ \mathrm{Hz}$.
- The $6\ \mathrm{kHz}$ broadening factor is exact: $(700 + 6000) / (700 + 300) = 6.70\times$. Upgrading to a 256-bin $32\ \mathrm{kHz}$ bank sharpens $6\ \mathrm{kHz}$ width to $82.70\ \mathrm{Hz}$.

</details>

<details>
<summary>✅ Final Answer</summary>

(2) Applying Eq. `(20-11)`'s foldover law gives the aliased tones:

$$
f_{\mathrm{alias}}(6200;\, 8000) = |6200 - 8000 \times 1| = 1{,}800.0\ \mathrm{Hz},
$$

$$
f_{\mathrm{alias}}(45000;\, 16000) = |45000 - 16000 \times 3| = 3{,}000.0\ \mathrm{Hz}.
$$

Reusing $8\text{–}16\ \mathrm{kHz}$ speech Mel front ends in bioacoustics simultaneously smears fine high-frequency harmonics and aliases ultrasonic calls into spurious in-band artifacts.

</details>

<a id="e20-09"></a>

#### E20-09: `[T3 Lab]` ★ Perch 2.0 "Bittern Lesson" Cross-Taxa Prototype Transfer Simulation

**Problem**: Simulate two 16-D projections. A represents fine-grained supervision with 48 species and has equal nonzero singular values. B represents coarse supervision with two singular values of $1$ and fourteen of $0.08$. Use 5 support and 25 query samples per class for prototype classification over 6 unseen marine taxa. Report projection effective rank, accuracy and transfer gain.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Substitute projection singular values into $r_{\mathrm{eff}}=(\sum_j \sigma_j^2)^2/\sum_j \sigma_j^4$, then count correct predictions across $150$ queries.
- **Common Pitfall**: Treating the prescribed spectra as measurements from training on species data.
- **Try It Yourself**: Replace all entries of $0.08$ by zero. Check that $r_{\mathrm{eff}}$ falls from $2.18259$ to $2$.

</details>

<details>
<summary>🔑 Key Step</summary>

Evaluation across the $150$ unseen marine test queries highlights the geometric effect of supervision granularity:

| Simulated supervision | Projection effective rank | Unseen marine 5-shot accuracy | Transfer gain |
|---|---|---|---|
| Fine-grained 48-species labels | $16.00$ | $98.67\%$ | $+43.33\ \mathrm{pp}$ |
| Coarse broad-class labels | $2.18$ | $55.33\%$ | Baseline |

</details>

<details>
<summary>✅ Final Answer</summary>

The coarse projection attenuates fourteen directions and yields $83/150$ correct predictions. The fine projection preserves relative scales across directions and yields $148/150$. This simulation illustrates one possible mechanism. Label count alone cannot predict a trained encoder’s spectrum or transfer accuracy.

</details>

<a id="e20-10"></a>

#### E20-10: `[T3 Lab]` ★ Rolling-Bearing BPFO Analytical Calculation and Hilbert Envelope Detection

**Problem**: An industrial rolling bearing has $N_b = 9$ balls, shaft rate $f_{\mathrm{shaft}} = 30.0\ \mathrm{Hz}$, ball diameter $d_b = 8.2\ \mathrm{mm}$, pitch diameter $D_p = 40.0\ \mathrm{mm}$, and contact angle $\phi = 0^\circ$. Compute the analytical Ball Pass Frequency Outer (BPFO) via Eq. `(20-12)`. On $16\ \mathrm{kHz}$ synthetic healthy and faulty (severity $0.72$) signals, run $2\text{–}6.5\ \mathrm{kHz}$ bandpass Hilbert envelope analysis and compare peak frequency, 1×/2× SNR, and excess kurtosis.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Compute geometry factor $1 - (8.2/40.0)\cos 0^\circ = 0.795$, multiply by $\frac{9}{2}\times 30 = 135\ \mathrm{Hz}$, and recall the AM-radio analogy for why high-frequency bandpass precedes envelope demodulation.
- **Common Pitfall**: Plugging shaft speed `1,800 RPM` directly into $f_{\mathrm{shaft}}$ without dividing by $60$ to convert to hertz ($30\ \mathrm{Hz}$).
- **Try It Yourself**: If shaft speed doubles to `3,600 RPM` ($60\ \mathrm{Hz}$), what happens to BPFO? Notice why fixed-frequency templates fail under variable-speed industrial domain shift.

</details>

<details>
<summary>🔑 Key Step</summary>

Substituting bearing geometry into Eq. `(20-12)` yields the exact outer-race fault frequency:

$$
\mathrm{BPFO} = \frac{9}{2} \times 30.0 \times \left(1 - \frac{8.2}{40.0}\cos 0^\circ\right) = 135.0 \times 0.795 = 107.325\ \mathrm{Hz}.
$$

</details>

<details>
<summary>✅ Final Answer</summary>

Demodulating the $2\text{–}6.5\ \mathrm{kHz}$ structural resonance band via the Hilbert envelope separates healthy operation from outer-race spalling cleanly:

| Bearing State | Detected Peak | 1× BPFO Envelope SNR | 2× BPFO Envelope SNR | Waveform Excess Kurtosis |
|---|---|---|---|---|
| Healthy baseline | — | $6.52\ \mathrm{dB}$ | — | $-0.490$ |
| Outer-race fault | $107.422\ \mathrm{Hz}$ | $38.60\ \mathrm{dB}$ | $33.74\ \mathrm{dB}$ | $+1.135$ |

The envelope peak locks onto $107.422\ \mathrm{Hz}$ (within $0.1\ \mathrm{Hz}$ of theory), boosting 1× SNR by over $32\ \mathrm{dB}$ alongside a strong 2× harmonic ($33.74\ \mathrm{dB}$) and positive impulsive kurtosis. High-frequency bandpass demodulation is essential because ball impacts excite high-frequency housing resonances rather than baseband tones directly.

</details>

<a id="e20-11"></a>

#### E20-11: `[T4 System]` ★ DCASE Task 2 Domain-Shift Anomaly Detection and Dual-Mic Noise Cancellation

**Problem**: In a 12-D anisotropic industrial embedding, target-domain normal machines shift by norm $3.4$ relative to source normal data, while structural faults perturb a low-variance orthogonal subspace (norm $1.65$). (1) Using Eqs. `(20-13)`–`(20-15)`, compare source, unadapted mixed-domain, and 16-shot dual-center adapted Mahalanobis $\mathrm{pAUC}_{0.1}$ and PCA-AE AUC, plus Eq. `(20-14)`'s analytic vs. empirical shift inflation. (2) Compare single-mic vs. dual-mic noise cancellation in DCASE 2026 workshop noise.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Look at the quadratic form $\boldsymbol{\delta}_{\mathrm{dom}}^\top \tilde{\boldsymbol{\Sigma}}_{\mathrm{src}}^{-1}\boldsymbol{\delta}_{\mathrm{dom}}$ in Eq. `(20-14)`—inverse covariance blows up small-variance axes, so a norm-$3.4$ shift produces `62.58` score inflation.
- **Common Pitfall**: Confusing intrinsic machine regime shift with extrinsic workshop noise—as **Figure 82b(a)** and **(b)** show, the former needs few-shot dual-center adaptation while the latter requires dual-mic spatial cancellation.
- **Try It Yourself**: Consider what happens to Eq. `(20-15)`'s minimum-distance rule if those 16 target reference clips accidentally contain unlabeled *faulty* recordings.

</details>

<details>
<summary>🔑 Key Step</summary>

(1) On in-domain source data, Mahalanobis whitening achieves $\mathrm{AUC} = 1.0000$ and $\mathrm{pAUC}_{0.1} = 1.0000$. Under mixed domain shift, Eq. `(20-14)` predicts an analytic mean-distance inflation of $62.58$ (empirical $60.17$), flooding normal target samples with false alarms:

| Evaluation Regime | Mahalanobis $\mathrm{pAUC}_{0.1}$ | PCA-AE AUC | Governing Mechanism |
|---|---|---|---|
| Source domain (no shift) | $1.0000$ | — | Whitening isolates low-variance fault subspace |
| Mixed domain (unadapted) | $0.6957$ | $0.7175$ | Regime shift inflates normal score by $60.17$ |
| Mixed domain (16-shot adapted) | $0.9997$ | $1.0000$ | Eq. `(20-15)` dual-center min distance removes bias |

</details>

<details>
<summary>✅ Final Answer</summary>

(2) Under heavy workshop ambient noise (DCASE 2026), single-mic detection degrades to $\mathrm{pAUC}_{0.1} = 0.5432$, whereas dual-mic ambient subspace cancellation restores $\mathrm{pAUC}_{0.1} = 0.9937$. Few-shot target recalibration and dual-mic noise awareness form the two pillars of field-ready industrial anomaly detection.

</details>

---

## Further Reading and Primary References

*Note: Entries `#1–#17` document Axis-1 tonal and code-switching background migrated to Chapter 3 §3.3.4 and Chapter 4 §4.2.5; entries `#18+` cover Axes 2–4 in this chapter.*

1. Shen, G., Watkins, M., Alishahi, A., Bisazza, A., & Chrupała, G. (2024). *Encoding of Lexical Tone in Self-Supervised Models of Spoken Language*. `arXiv:2403.16865`.
2. Tao, D., Tan, D., Yeung, Y. T., Chen, X., & Lee, T. (2024). *ToneUnit: A Speech Discretization Approach for Tonal Language Speech Synthesis*. `arXiv:2406.08989`.
3. Mentzer, F., Minnen, D., Agustsson, E., & Tschannen, M. (2023). *Finite Scalar Quantization: VQ-VAE Made Simple*. `arXiv:2309.15505`.
4. Osakuade, O., & King, S. (2026). *Lexical Tone is Hard to Quantize: Probing Discrete Speech Units in Mandarin and Yorùbá*. `arXiv:2604.07467`.
5. Lovenia, H., Cahyawijaya, S., Winata, G., et al. (2021). *ASCEND: A Spontaneous Chinese-English Dataset for Code-Switching in Multi-Turn Conversation*. `arXiv:2112.06223`.
6. Zhou, J., Guo, Y., Zhao, S., et al. (2025). *CS-Dialogue: A 104-Hour Dataset of Spontaneous Mandarin-English Code-Switching Dialogues for Speech Recognition*. `arXiv:2502.18913`.
7. Xie, P., Liu, X., Chan, T. W., Bie, Y., Wang, Y., & Song, Y. (2025). *SwitchLingua: The First Large-Scale Multilingual and Multi-Ethnic Code-Switching Dataset*. `arXiv:2506.00087`.
8. Pratap, V., Tjandra, A., Shi, B., et al. (2023). *Scaling Speech Technology to 1,000+ Languages* (Meta MMS). `arXiv:2305.13516`.
9. Seamless Communication Team (2023). *SeamlessM4T: Massively Multilingual & Multimodal Machine Translation*. `arXiv:2308.11596`.
10. Meta Omnilingual ASR Team (2025). *Omnilingual ASR: Open-Source Multilingual Speech Recognition for 1,600+ Languages*. `arXiv:2511.09690`.
11. An, K., Chen, Q., Deng, C., et al. (2024). *FunAudioLLM: Voice Understanding and Generation Foundation Models for Natural Interaction Between Humans and LLMs* (SenseVoice). `arXiv:2407.04051`.
12. Du, Z., Gao, C., et al. (2025). *CosyVoice 3: Towards In-the-Wild Speech Generation via Scaling-Up and Post-Training*. `arXiv:2505.17589`.
13. Qwen Team (2026). *Qwen3-ASR Technical Report*. `arXiv:2601.21337`.
14. Conneau, A., Ma, M., Khanuja, S., et al. (2022). *FLEURS: Few-Shot Learning Evaluation of Universal Representations of Speech*. `arXiv:2205.12446`.
15. Olatunji, T., Afonja, T., Yadavalli, A., et al. (2023). *AfriSpeech-200*. `arXiv:2310.00274`; Sanni, M., et al. (2025). *Afrispeech-Dialog*. `arXiv:2502.03945`; Ashungafac, G. Z., et al. (2025). *AfriSpeech-MultiBench*. `arXiv:2511.14255`.
16. Javed, T., Nawale, J. A., George, E. I., et al. (2024). *IndicVoices*. `arXiv:2403.01926`; Sankar, A., et al. (2024). *IndicVoices-R*. `arXiv:2409.05356`.
17. Huzaifah, M., Lin, G., Liu, T., et al. (2024). *MERaLiON-SpeechEncoder*. `arXiv:2412.11538`; He, Y., Liu, Z., Sun, S., et al. (2024). *MERaLiON-AudioLLM*. `arXiv:2412.09818`; Sailor, H. B., Ti, A. A., et al. (2025). *MERaLiON-SER*. `arXiv:2511.04914`; Lovenia, H., Mahendra, R., et al. (2024). *SEACrowd*. `arXiv:2406.10118`.
18. Jiang, P.-P., Tobin, J., Tomanek, K., MacDonald, R. L., et al. (2024). *Learnings from Curating a Trustworthy, Well-Annotated, and Useful Dataset of Disordered English Speech* (Project Euphonia). `arXiv:2409.09190`.
19. Zheng, X., Phukon, B., Na, J., ..., & Hasegawa-Johnson, M. (2025). *The Interspeech 2025 Speech Accessibility Project Challenge*. `arXiv:2507.22047`.
20. Huang, S., Deng, J., Kang, J., & Zheng, R. (2025). *Leveraging LLM for Stuttering Speech: A Unified Architecture Bridging Recognition and Event Detection*. `arXiv:2505.22005`; Lea, C., Mitra, V., Joshi, A., Kajarekar, S., et al. (2021). *SEP-28k: A Dataset for Stuttering Event Detection From Podcasts With People Who Stutter*. `arXiv:2102.12394`.
21. Huang, P.-Y., Xu, H., Li, J., Baevski, A., et al. (2022). *Masked Autoencoders that Listen* (Audio-MAE). NeurIPS 2022, `arXiv:2207.06405`; Kong, Q., Cao, Y., Iqbal, T., Wang, Y., et al. (2020). *PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition*. *IEEE/ACM TASLP*, `arXiv:1912.10211`.
22. Baur, S., Nabulsi, Z., Weng, W.-H., et al. (2024). *HeAR — Health Acoustic Representations*. `arXiv:2403.02522`.
23. Zhang, Y., Xia, T., Han, J., et al. (2024). *Towards Open Respiratory Acoustic Foundation Models: Pretraining and Benchmarking* (OPERA). `arXiv:2406.16148`.
24. Zhang, Y., et al. (2024). *RespLLM: Unifying Audio and Text with Multimodal LLMs for Generalized Respiratory Health Prediction*. `arXiv:2410.05361`.
25. Niizumi, D., Takeuchi, D., Yasuda, M., et al. (2025). *Assessing the Utility of Audio Foundation Models for Heart and Respiratory Sound Analysis*. `arXiv:2504.18004`; Nie, J., Tran, T. D., Thakkar, K., et al. (2025). *Foundation Model Hidden Representations for Heart Rate Estimation from Auscultation*. `arXiv:2505.20745`.
26. Piao, R., Lu, Y., Kemps, H., Xia, T., & Saeed, A. (2025). *Unified Acoustic Representations for Screening Neurological and Respiratory Pathologies from Voice* (MARVEL on Bridge2AI-Voice). `arXiv:2508.20717`.
27. Coppock, H., Nicholson, G., Kiskin, I., et al. (2024). *Audio-based AI classifiers show no evidence of improved COVID-19 screening over simple symptoms checkers*. *Nature Machine Intelligence*, 6, 229–242.
28. Card, N. S., Wairagkar, M., Iacobacci, C., et al. (2024). *An Accurate and Rapidly Calibrating Speech Neuroprosthesis*. *New England Journal of Medicine*, 391(7), 609–618.
29. Littlejohn, K. T., Cho, C. J., Liu, J. R., Silva, A. B., Yu, B., Anderson, V. R., Slutzky, C. M., Anumanchipalli, G. K., & Chang, E. F. (2025). *A streaming brain-to-voice neuroprosthesis to restore naturalistic communication*. *Nature Neuroscience*, 28, 902–912.
30. d'Ascoli, S., Bel, C., Rapin, J., Banville, H., Benchetrit, Y., Pallier, C., & King, J.-R. (2024). *Decoding Individual Words from Non-Invasive Brain Recordings across 723 Participants*. `arXiv:2412.17829`; Lévy, J., Zhang, M., Pinet, S., et al. (2025). *Brain-to-Text Decoding: A Non-invasive Approach via Typing*. `arXiv:2502.17480`; Zhang, M., Lévy, J., Rommel, C., et al. (2026). *Accurate Decoding of Natural Sentences from Non-Invasive Brain Recordings*. `arXiv:2608.18114`.
31. Maghsoudi, M., & Mishra, A. (2026). *Mechanistic Interpretability of Brain-to-Speech Models Across Speech Modes*. `arXiv:2602.01247`; Maghsoudi, M., Mishra, A., & Dutta, S. (2026). *Mechanistic Interpretability Reveals Shared Causal Subspaces in Brain-to-Speech Decoders*. `arXiv:2609.31992`.
32. Gowda, H., et al. (2025). *emg2speech: Direct Synthesis of Speech from Surface Electromyography via Self-Supervised Speech Representations*. `arXiv:2510.23969`.
33. Hwang, I., Lee, J., & Lee, K. (2026). *EMG-to-Speech with Fewer Channels*. `arXiv:2602.06460`; Xu, K., et al. (2026). *Silent Speech Interfaces in the Era of Large Language Models: A Comprehensive Taxonomy and Systematic Review*. `arXiv:2603.11877`.
34. Cho, C. J., Wu, P., Prabhune, T. S., Agarwal, D., & Anumanchipalli, G. K. (2024). *Coding Speech through Vocal Tract Kinematics* (SPARC). *IEEE JSTSP*, `arXiv:2406.12998`.
35. Cho, C. J., et al. (2024/2026). *Sylber: Syllabic Embedding Representation of Speech from Raw Audio* & *Sylber 2.0*. `arXiv:2410.07168`; `arXiv:2601.22306`.
36. Kahl, S., Wood, C. M., Eibl, M., & Klinck, H. (2021). *BirdNET: A deep learning solution for avian diversity monitoring*. *Ecological Informatics*, 61, 101236; Rauch, L., Schwinger, R., Wirth, M., Heinrich, R., et al. (2024/2025). *BirdSet: A Large-Scale Dataset for Audio Classification in Avian Bioacoustics*. `arXiv:2403.10380`.
37. Hagiwara, M., Hoffman, B., Liu, J.-Y., et al. (2022). *BEANS: The Benchmark of Animal Sounds* & *AVES: Animal Vocalization Encoder based on Self-Supervision*. `arXiv:2210.12300`; `arXiv:2210.14493`; Plachouras, C., Robinson, D., Miron, M., Narula, G., et al. (2026). *BEANS-Next and ROOTS: Broadening Audio-Language Capabilities for Bioacoustics*. `arXiv:2610.10663`.
38. Robinson, D., Robinson, A., & Akrapongpisak, L. (2023/2024). *BioLingual* & *NatureLM-audio: An Audio-Language Foundation Model for Bioacoustics*. `arXiv:2308.04978`; `arXiv:2411.07186`.
39. van Merriënboer, B., Dumoulin, V., Hamer, J., Triantafillou, E., & Denton, T. (2025). *Perch 2.0: The Bittern Lesson for Bioacoustics*. `arXiv:2508.04665`; Burns, A., Harrell, L., et al. (2025). *Perch 2.0 Transfers 'Whale' to Underwater Tasks*. `arXiv:2512.03219`.
40. Nishida, T., Harada, N., Niizumi, D., Ohishi, Y., Takeuchi, D., & Yasuda, M. (2024/2025/2026). *DCASE Challenge Task 2: First-Shot and Noise-Aware Unsupervised Anomalous Sound Detection for Machine Condition Monitoring*. `arXiv:2406.07250`; `arXiv:2506.10097`; `arXiv:2606.01578`.
41. Chen, S., Wu, Y., Wang, C., et al. (2022) & Chen, W., et al. (2024). *BEATs* & *EAT: Self-Supervised Pre-Training with Efficient Audio Transformer*. `arXiv:2212.09058`; `arXiv:2401.03497`.
42. Qaid, H. A. A. M., Zhang, B., Li, D., Ng, S.-K., & Li, W. (2024). *FD-LLM: Large Language Model for Fault Diagnosis of Machines*. `arXiv:2412.01218`; Liu, J., Peng, D., Wang, H., et al. (2025). *AeroGPT: Leveraging Large-Scale Audio Model for Aero-Engine Bearing Fault Diagnosis*. `arXiv:2506.16225`.
43. Willett, F. R., Kunz, E. M., Fan, C., et al. (2023). *A high-performance speech neuroprosthesis*. *Nature*, 620, 1031–1036, `doi:10.1038/s41586-023-06377-x`.
44. Metzger, S. L., Littlejohn, K. T., Silva, A. B., et al. (2023). *A high-performance neuroprosthesis for speech decoding and avatar control*. *Nature*, 620, 1037–1046, `doi:10.1038/s41586-023-06443-4`.
