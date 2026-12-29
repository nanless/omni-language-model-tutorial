# Chapter 11 · Paralinguistics, Emotion and Sarcasm Recognition, Speaker Debiasing, and Auditory Scene Analysis

🌐 [简体中文](../chapters/11_paralinguistics-emotion-asa.md) ｜ **English**

> **Vol.2 Core Paralinguistics Chapter and Skip-to-Delta Navigation**: Building on Chapter 10's general soundscape and music encoders, this chapter narrows focus back to the human voice inside multi-source acoustic scenes. It serves as the primary reference for the **Data-Processing Inequality (DPI) information-funnel derivation (§11.1)**, **four-dimensional paralinguistic fingerprints and speaker-level z-norm calibration (§11.2)**, **disentangled emotion and multimodal reasoning stacks `emotion2vec / SECap / Emotion-LLaMA / SD-Eval` (§11.3)**, and **four-track multi-talker Auditory Scene Analysis (ASA, §11.4)**.
>
> - **ASR and Text-NLP Fast Track**: Skim the basic entropy definitions in §11.1.1, then focus on the `[Synthetic Teaching Example · 25% Sarcasm Binary Symmetric Channel]` showing `81.13%` intent-information loss and the `4×` noisy-channel gap (§11.1.2), the textual hijacking threshold $\alpha^*$ (§11.2.3), and how `SECap` uses the CLUB mutual-information upper bound to block lexical shortcuts (§11.3.2).
> - **Multimodal LLM Fast Track**: Focus on speaker-level $z$-score normalization eliminating cross-gender pitch bias (§11.2.2), the strict `SD-Eval` split boundary (`7,303` utterances / `8.76 h` test vs training set, §11.3.4), and how a four-track Auditory Scene Graph prevents cascaded misattribution in crowded rooms (§11.4).
> - **Reading Budget**: Quick scan **18 min** | Close read and mental checks **50 min** | Listening to 7 real clips, running `toy13`, and exploring `Sim-17` **20 min**.

Chapter 10 taught an auditory front-end to recognize sirens, rainfall, piano harmony, and dog barks. Yet even inside a dead-quiet studio with zero background noise and `0.0%` ASR word error rate, plain text transcripts still strip away the decisive subtext of everyday speech. The exact same words—"Sure, you did a truly great job!"—signal genuine praise when spoken crisply with rising pitch, yet convey cold sarcasm when preceded by a quiet sigh and a flat drawl. Ask "Is it safe to walk outside right now?" during thunderous rain, and a text-only assistant gives reckless advice. This chapter answers four linked questions: **how to quantify text-funnel information loss rigorously via information theory, how to extract and debias vocal fingerprints across speakers, how to stop emotion models from cheating on literal words, and how to assemble a four-track Auditory Scene Graph binding who spoke, what they said, how they felt, and what happened around them.**

> **Minimal Operational Metrics Box (Full Emotion and Dialogue Protocols in Vol.5 Evaluation Chapter)**
>
> - **Discrete Emotion Classification**: Corpora are heavily skewed toward neutral speech, so micro-averaged weighted accuracy `WA` ($\uparrow$) inflates scores artificially; always co-report macro-averaged unweighted recall `UA` ($\uparrow$) and `Macro-F1` ($\uparrow$).
> - **Continuous Affect Dimensions**: For Valence, Arousal, and Dominance, evaluate with Concordance Correlation Coefficient `CCC` ($\uparrow$), which penalizes both weak correlation and mean/scale bias—never substitute plain Pearson correlation.
> - **Broad Paralinguistics and Scene Binding**: `SD-Eval` (`arXiv:2406.13340`) tests pragmatic dialogue across emotion, accent, age, and environment (strictly `7,303` test utterances / `8.76 h`). Multi-track ASA evaluates causal alignment between vocal shifts and background events via cross-track overlap `IoU_ovl` ($\uparrow$).

### Core Chapter Symbols

| Symbol | Meaning and Engineering Intuition | First Seen |
|---|---|---|
| $Y,\ X,\ \hat{W},\ H_2(p)$ | True communicative intent, full waveform, text transcript, and binary Shannon entropy | §11.1.2 |
| $p_{\mathrm{irony}},\ \epsilon_a,\ \epsilon_w$ | Synthetic sarcasm prior, acoustic classifier error rate, and ASR flip error rate | §11.1.2 |
| $\mathrm{Jitter}_{\mathrm{rel}},\ \mathrm{Shimmer}_{\mathrm{rel}},\ \mathrm{HFR}$ | Relative pitch perturbation, relative amplitude perturbation, and `4–8 kHz` breathiness ratio | §11.2.1 |
| $z_s(x),\ \mu_s,\ \sigma_s,\ \alpha^*$ | Speaker-level z-norm score, speaker baseline mean/std, and textual hijacking threshold | §11.2.2 |
| $\mathcal{L}_{\mathrm{utt}},\ \mathcal{L}_{\mathrm{frame}},\ \hat{I}_{\mathrm{CLUB}}$ | `emotion2vec` utterance/frame losses and `SECap` CLUB mutual-information upper bound | §11.3.1 |
| $\mathcal{G}_{\mathrm{ASA}},\ \mathrm{IoU}_{\mathrm{ovl}}$ | Four-track Auditory Scene Graph (speakers/utterances/events/causes) and cross-track overlap | §11.4.1 |

---

<a name="sec-11-1"></a>

## 11.1 The Data-Processing Inequality (DPI) and Quantitative Text-Funnel Loss

Before deriving equations, build direct auditory evidence first. Below are seven real paralinguistic clips from the bundled benchmark `rb_t4` (`48 kHz` mono Opus, strictly sharing `export_gain = 0.83032`), paired later in §11.2.3 with same-speaker sarcasm contrasts from Audio Pack v2 (`16 kHz` WAV, shared `export_gain = 1.007`). Listen closely: `rb_t4_01` and `rb_t4_02` span nearly a `6×` pitch-range shift, `rb_t4_03` and `rb_t4_04` flip meaning via drawl and focus stress alone, and real laughter and coughing in `rb_t4_06` and `rb_t4_07` vanish from standard transcripts.

> **Blind-Listening Panel: Seven Real Clips Across Four Paralinguistic Axes and Non-Verbal Vocalizations (`rb_t4`, Shared `export_gain = 0.83032`; Lower Volume Before Playback)**

| Audio Track (`48 kHz` Opus) | Duration | Acoustic Content and License Source | Core Paralinguistic Listening Focus |
|---|---:|---|---|
| [rb_t4_01.ogg](../assets/audio/real_bench/part1/rb_t4_01.ogg) | `4.59 s` | Calm, flat neutral narration (`Public Domain Mark 1.0`) | Narrow pitch spread (`f0 IQR` just `13.8 Hz`) with restrained intonation |
| [rb_t4_02.ogg](../assets/audio/real_bench/part1/rb_t4_02.ogg) | `4.13 s` | High-arousal expressive excitement (`Public Domain Mark 1.0`) | `f0 IQR` jumps to `81.5 Hz` (nearly `6×` wider) with sharp arousal swings |
| [rb_t4_03.ogg](../assets/audio/real_bench/part1/rb_t4_03.ogg) | `5.31 s` | Lengthened low-falling sarcastic prosody (`Public Domain Mark 1.0`) | `0.78×` slowed final drawl and pitch drop invisible in plain text |
| [rb_t4_04.ogg](../assets/audio/real_bench/part1/rb_t4_04.ogg) | `4.71 s` | Identical wording with early vs late focus stress (`Public Domain Mark 1.0`) | Zero word change; stress energy and duration alone flip logical emphasis |
| [rb_t4_05.ogg](../assets/audio/real_bench/part1/rb_t4_05.ogg) | `4.65 s` | Natural mid-utterance pauses and breaths (`Public Domain Mark 1.0`) | Clear inhalations and pause gaps signaling hesitation and turn yielding |
| [rb_t4_06.ogg](../assets/audio/real_bench/part1/rb_t4_06.ogg) | `4.21 s` | Real human laughter event (ESC-50, `CC0-1.0`) | Bursty non-verbal vocalization routinely dropped or mangled by ASR |
| [rb_t4_07.ogg](../assets/audio/real_bench/part1/rb_t4_07.ogg) | `4.97 s` | Speech interleaved with real coughing (`Public Domain Mark 1.0`) | Physiological vocal noise woven into speech needing clean separation |

<a name="sec-11-1-1"></a>

### 11.1.1 Why Generation-0 Intuition Fails: Zero WER Does Not Equal Zero Information Loss

Nearly every NLP team entering speech proposes the same natural Generation-0 architecture: push ASR word error rate down to `0%`, then pipe clean text into the strongest text LLM.

Those seven recordings falsify that assumption immediately. Written orthography is a severely lossy symbolic protocol invented to record morpheme order—not pitch trajectories, tempo stretches, breaths, contrastive stress, or room acoustics. Even when an ASR system recovers every word without a single typo, all paralinguistic cues are physically sheared off at the audio-to-text bottleneck. Worse still, the **Data-Processing Inequality (DPI)** from information theory proves mathematically that once acoustic evidence is stripped at an intermediate text layer, no downstream LLM—no matter how many trillions of parameters it holds—can ever reconstruct the lost signal from thin air.

<a name="sec-11-1-2"></a>

### 11.1.2 Full Data-Processing Inequality (DPI) Derivation and Synthetic-Channel Scope

Before quoting percentages, state the **evidence boundary explicitly**: the **`81.13%`** intent-information loss derived below belongs strictly to a **zero-GPU synthetic teaching benchmark under controlled channel assumptions**—labeled **`[Synthetic Teaching Example · 25% Sarcasm Binary Symmetric Channel]`** (matching Vol.1 Chapter 1 and the pure-NumPy kernel [`codes/chapters/ch01/core/rate_mismatch.py`](../codes/chapters/ch01/core/rate_mismatch.py) bit-for-bit). This minimal model exposes the theoretical information ceiling of text-only cascades; it does not claim that open-domain conversation has a fixed `25%` sarcasm rate, nor does it represent measured classification accuracy on any real corpus.

![Figure 11-SVG-0: Data-Processing Inequality and the plain-text prosody information funnel for sarcasm](../figures_en/svg/svg_ch01_dpi_prosody_funnel.svg)

*Figure 11-SVG-0 summarizes the information ledger upfront: the full waveform carries `1.00 bit` of true communicative intent on the left, but passing through the text-only ASR bottleneck strips away paralinguistic cues so that less than one quarter of usable intent information survives—even at `0%` WER.*

Let discrete random variable $Y$ denote the speaker's true communicative intent, $X$ the full recorded waveform, and $\hat{W}$ the plain-text ASR transcript. Because an ASR system observes only the audio $X$ and cannot peek inside the speaker's mind directly, the three variables form a strict **Markov chain** $Y \to X \to \hat{W}$: conditioned on $X$, transcript $\hat{W}$ is independent of intent $Y$, meaning $P(\hat{W} \mid X, Y) = P(\hat{W} \mid X)$. Shannon entropy $H(Y)$ measures initial uncertainty before listening, conditional entropy $H(Y \mid \hat{W})$ measures remaining doubt after reading the transcript, and their difference equals the mutual information $I(Y; \hat{W})$ preserved by plain text:

$$
\begin{aligned}
H(Y) &= -\sum_{y} P(y)\log_2 P(y), \qquad
H(Y \mid \hat{W}) = -\sum_{w} P(w)\sum_{y} P(y \mid w)\log_2 P(y \mid w), \\
I(Y; \hat{W}) &= H(Y) - H(Y \mid \hat{W}), \qquad
H_2(p) = -\bigl(p\log_2 p + (1 - p)\log_2(1 - p)\bigr)
\end{aligned} \tag{11-1}
$$

Here, $H(Y)$ and $H(Y \mid \hat{W})$ are measured in `bit`, $I(Y; \hat{W})$ is intent mutual information retained by text, and $H_2(p)$ is binary Shannon entropy for $p \in [0, 1]$ (with $0\log_2 0 = 0$). Expanding the joint mutual information $I(Y; X, \hat{W})$ via the chain rule in both orders yields the exact Data-Processing Inequality:

$$
\begin{aligned}
I(Y; X, \hat{W}) &= I(Y; X) + I(Y; \hat{W} \mid X) = I(Y; \hat{W}) + I(Y; X \mid \hat{W}), \\
Y \to X \to \hat{W} &\implies I(Y; \hat{W} \mid X) = 0, \\
I(Y; \hat{W}) &= I(Y; X) - I(Y; X \mid \hat{W}) \le I(Y; X)
\end{aligned} \tag{11-2}
$$

Here, $I(Y; \hat{W} \mid X) = 0$ by Markov conditional independence, while the residual term $I(Y; X \mid \hat{W}) \ge 0$ measures the exact paralinguistic and environmental information left exclusively inside waveform $X$ after reading transcript $\hat{W}$. Equality holds only when $I(Y; X \mid \hat{W}) = 0$—that is, when literal words already form a sufficient statistic for intent and neither tone nor acoustics add anything.

Now evaluate **`[Synthetic Teaching Example · 25% Sarcasm Binary Symmetric Channel]`** in 15 seconds. Let literal wording be balanced $W \in \{0, 1\}$ ($P(W=1) = 0.5$), let independent sarcasm indicator $S \in \{0, 1\}$ flip polarity with probability $p_{\mathrm{irony}} = 0.25$, and set true intent to XOR $Y = W \oplus S$:

- **Noiseless ideal limit (`0% WER`, clean acoustic separation)**: By symmetry, prior intent is balanced so $H(Y) = H_2(0.5) = \mathbf{1.0\ \mathrm{bit}}$. Full audio $X = (W, S)$ determines $Y$ perfectly ($H(Y \mid X) = 0$), keeping full information $I(Y; X) = \mathbf{1.0\ \mathrm{bit}}$ (`100%` Bayes accuracy). Compressing $X$ to error-free text $\hat{W} = W$ still leaves a `0.25` flip chance, so residual entropy equals $H(Y \mid \hat{W}) = H_2(0.25) = -(0.25\log_2 0.25 + 0.75\log_2 0.75) \approx \mathbf{0.811278\ \mathrm{bit}}$. Plain text keeps only $I(Y; \hat{W}) \approx \mathbf{0.188722\ \mathrm{bit}}$—**permanently evaporating `81.13%` of intent information even at zero WER**, with Bayes accuracy capped at $1 - 0.25 = \mathbf{75\%}$. At `50%` sarcasm, $H_2(0.5) = 1.0\ \mathrm{bit}$ and text mutual information hits `0.0 bit`.

- **Noisy real-channel extension ($\epsilon_a = 0.10,\ \epsilon_w = 0.05$)**: Real acoustic detectors err at rate $\epsilon_a$ and ASR flips words at rate $\epsilon_w$. Let acoustic output $A \in \{0, 1\}$ satisfy $P(A \neq S) = \epsilon_a$ and text satisfy $P(\hat{W} \neq W) = \epsilon_w$. The text path sees effective XOR flip rate $p_{\mathrm{eff}} = p_{\mathrm{irony}}(1 - \epsilon_w) + (1 - p_{\mathrm{irony}})\epsilon_w$, while the audio path combines $(W, A)$ via Bayes posteriors:

$$
\begin{aligned}
I_{\mathrm{noisy}}(Y; \hat{W}) &= 1 - H_2\!\bigl(p_{\mathrm{irony}}(1 - \epsilon_w) + (1 - p_{\mathrm{irony}})\epsilon_w\bigr), \\
I_{\mathrm{noisy}}(Y; X) &= 1 - \sum_{a \in \{0, 1\}} P(A = a)\, H_2\!\bigl(P(S = 1 \mid A = a)\bigr)
\end{aligned} \tag{11-3}
$$

Here, $p_{\mathrm{eff}}$ is total text flip rate combining sarcasm and ASR errors, while $P(A = a)$ and $P(S = 1 \mid A = a)$ are acoustic marginal and posterior probabilities. Plugging in $\epsilon_a = 0.10$ and $\epsilon_w = 0.05$ (matching Vol.1 Chapter 1 and `rate_mismatch.py`): text flip rate becomes $p_{\mathrm{eff}} = 0.25 \times 0.95 + 0.75 \times 0.05 = \mathbf{0.275}$, dropping text information to $1 - H_2(0.275) \approx \mathbf{0.151\ \mathrm{bit}}$. Meanwhile, the 2×2 joint table below gives $P(A=1) = 0.300$ (posterior `0.75`) and $P(A=0) = 0.700$ (posterior `1/28`), yielding weighted entropy `0.399 bit` and retaining **`0.601 bit`**—nearly **`4×`** the text cascade even with a `10%` acoustic error rate.

| True Sarcasm $S$ vs Acoustic Detector $A$ ($\epsilon_a = 0.10$) | Acoustic Calls Sarcasm $A = 1$ | Acoustic Calls Sincere $A = 0$ | Row Total (Prior) |
|---|---:|---:|---:|
| **True Sarcasm $S = 1$** | $0.25 \times 0.90 = \mathbf{0.225}$ | $0.25 \times 0.10 = 0.025$ | `0.250` |
| **True Sincere $S = 0$** | $0.75 \times 0.10 = 0.075$ | $0.75 \times 0.90 = 0.675$ | `0.750` |
| **Column Total (Marginal)** | $P(A=1) = \mathbf{0.300}$ | $P(A=0) = \mathbf{0.700}$ | `1.000` |

<details>
<summary>Derivation: Exact Noisy-Channel Arithmetic and Multi-Dimensional Paralinguistic Entropy</summary>

Evaluating $p_{\mathrm{eff}} = 0.275$ gives $H_2(0.275) = -(0.275\log_2 0.275 + 0.725\log_2 0.725) \approx 0.848548\ \mathrm{bit}$, leaving $I_{\mathrm{noisy}}(Y; \hat{W}) \approx 0.151452\ \mathrm{bit}$. On the acoustic branch, $H_2(0.75) = H_2(0.25) \approx 0.811278\ \mathrm{bit}$ and $H_2(1/28) \approx 0.222285\ \mathrm{bit}$, so weighted conditional entropy is $0.30 \times 0.811278 + 0.70 \times 0.222285 \approx 0.398983\ \mathrm{bit}$, leaving $I_{\mathrm{noisy}}(Y; X) \approx 0.601017\ \mathrm{bit}$.

Extending intent to a $K$-dimensional paralinguistic state $\mathbf{S} = (S_{\mathrm{emo}}, S_{\mathrm{irony}}, S_{\mathrm{age}}, S_{\mathrm{acc}}, S_{\mathrm{env}})$, the chain rule decomposes total text-funnel loss into $I(\mathbf{S}; X \mid \hat{W}) = \sum_{k=1}^{K} I(S_k; X \mid \hat{W}, S_{<k})$, showing that emotion, sarcasm, age, accent, and environment cues drain out together at the text choke point.

</details>

Having proved quantitatively why plain-text cascades lose decisive intent information, we now decompose acoustic paralinguistics into four measurable physical axes and solve the toughest cross-speaker generalization hurdle: individual baseline bias.

---

<a name="sec-11-2"></a>

## 11.2 Four-Dimensional Vocal Fingerprints, Speaker Debiasing, and Sarcasm Hijacking

<a name="sec-11-2-1"></a>

### 11.2.1 Four Physical Axes of Paralinguistic Fingerprints

Human speech emerges from lung airflow exciting vocal-fold vibration, shaped by pharyngeal and oral resonances. Excitement, dismissive sarcasm, fatigue, and speaker age leave distinct signatures across four complementary acoustic dimensions.

**Axis 1: Pitch ($f_0$) Contour and Jitter**. Vocal-fold tension sets fundamental frequency and pitch excursion. Recall the opening listening panel: calm speech (`rb_t4_01.ogg`) keeps pitch IQR at just `13.8 Hz`, excited delivery (`rb_t4_02.ogg`) expands it to `81.5 Hz`, and sarcastic drawl (`rb_t4_03.ogg`) drops pitch into a flat trailing fall. Beyond macro contours, micro-tremor under stress, fear, or hesitation is captured by **relative Jitter**—mean absolute frame-to-frame pitch jump divided by speaker mean $\bar{f}_0$ to cancel baseline pitch differences:

$$
\mathrm{Jitter}_{\mathrm{rel}} = \frac{1}{\lvert\mathcal{V}_{\mathrm{pair}}\rvert\,\bar{f}_0}\sum_{\ell \in \mathcal{V}_{\mathrm{pair}}} \left\lvert f_0[\ell + 1] - f_0[\ell] \right\rvert \tag{11-4}
$$

Here, $\mathcal{V}_{\mathrm{pair}}$ is the set of consecutive voiced frame pairs, $\bar{f}_0$ is utterance mean pitch, and $f_0[\ell]$ is frame-$\ell$ pitch. **10-second check**: three consecutive voiced frames at `[100, 106, 100] Hz` (mean `102 Hz`) have two `6 Hz` jumps, yielding $\mathrm{Jitter}_{\mathrm{rel}} = 6 / 102 \approx \mathbf{5.9\%}$—clear vocal tremor compared with normal steady reading below `1%–2%`.

**Axis 2: Energy Dynamics, Shimmer, and High-Frequency Breathiness Ratio (HFR)**. Glottal closure tightness and respiratory drive appear in frame amplitude $A[\ell]$ and upper-band turbulent airflow. Anger and high dominance close the glottis tightly with steep energy peaks and rich low harmonics; sadness, sighs, whispers, and cold scoffs leave incomplete glottal closure that boosts turbulent `4–8 kHz` breath noise. **Relative Shimmer** and **HFR** quantify both cues:

$$
\mathrm{Shimmer}_{\mathrm{rel}} = \frac{1}{\lvert\mathcal{V}_{\mathrm{pair}}\rvert\,\bar{A}}\sum_{\ell \in \mathcal{V}_{\mathrm{pair}}} \left\lvert A[\ell + 1] - A[\ell] \right\rvert, \qquad
\mathrm{HFR} = \frac{\sum_{f_k \in [4, 8]\ \mathrm{kHz}} \lvert X[k, \ell]\rvert^2}{\sum_{k=0}^{N_{\mathrm{fft}}/2} \lvert X[k, \ell]\rvert^2 + \epsilon} \tag{11-5}
$$

Here, $A[\ell]$ and $\bar{A}$ are frame peak and mean amplitudes, $\lvert X[k, \ell]\rvert^2$ is power spectrum density at bin $k$ and frame $\ell$, $f_k$ is bin frequency, and $\epsilon$ avoids zero division. In `rb_t4_04.ogg`, the emphasized focus word lifts not only pitch but also short-time energy by `4–6 dB` over adjacent words, flipping sentence meaning without altering one word.

**Axis 3: Tempo, Pauses, and Non-Verbal Vocal Transients**. Syllable rate, inhalation gaps (`rb_t4_05.ogg`), and brief `80–300 ms` non-verbal bursts—laughter (`rb_t4_06.ogg`), sighs, sobs, fillers (`uh / um`), and coughs (`rb_t4_07.ogg`)—steer conversational intent directly. A reluctant "Fine" preceded by a `350 ms` pause and quiet sigh means grudging surrender rather than cheerful agreement. Aggressive VAD trimming that strips pauses and sighs over `200 ms` wipes out those intent markers before the LLM ever hears them.

**Axis 4: Formant Scaling ($F_1, F_2, F_3$) and Speaker Profile**. Vocal-tract length scales formant frequencies physically: children have short tracts with `250–400 Hz` fundamentals and sharply raised formants, older adults exhibit vocal-fold thinning and elevated breathiness, and regional accents shift vowel formant clusters and stress patterns. For voice assistants, recognizing a child or senior speaker supports **implicit pragmatic adaptation** (simpler analogies and gentler pacing for children), rather than awkwardly announcing "I detect that you are approximately 8 years old."

<a name="sec-11-2-2"></a>

### 11.2.2 Speaker-Level $z$-Score Normalization (z-norm): Eliminating Cross-Gender Bias in 20 Seconds

Training a cross-speaker emotion classifier on raw $f_0$ or raw energy triggers severe **cross-gender and cross-corpus baseline bias**. Typical adult male pitch sits around `90–140 Hz`, while typical female pitch sits around `180–240 Hz`. A model that memorizes "high pitch = excited, low pitch = sad" systematically mislabels deep-voiced men as sad and high-pitched women as perpetually excited. Transferring raw models from acted studio data (`IEMOCAP`) to natural podcasts (`MSP-Podcast`) routinely drops unweighted recall `UA` by `15–30` percentage points.

The simplest high-impact fix is **speaker-level $z$-score normalization (z-norm)**: standardize each acoustic quantity against that speaker's own session mean $\mu_s$ and standard deviation $\sigma_s$, turning absolute values into personal deviation multiples:

$$
z_s(x) = \frac{x - \mu_s}{\sigma_s + \epsilon} \tag{11-6}
$$

Here, $x$ is the raw acoustic feature (such as $\ln f_0$, energy, or speaking rate), $\mu_s$ and $\sigma_s$ are speaker $s$'s baseline mean and standard deviation, and $\epsilon$ prevents division by zero on monotone spans. Degenerate check: whenever any speaker talks at their own neutral baseline $x = \mu_s$, $z_s = 0$ identically regardless of voice depth.

> **20-Second Mental Check: How z-norm Reverses a Cross-Gender Misclassification**
>
> Male speaker A has a deep neutral baseline $\mu_A = 100\ \mathrm{Hz}, \sigma_A = 10\ \mathrm{Hz}$; today he is highly agitated at **`130 Hz`**. Female speaker B has a neutral baseline $\mu_B = 220\ \mathrm{Hz}, \sigma_B = 20\ \mathrm{Hz}$; today she feels down at **`180 Hz`**.
>
> - **Without z-norm (raw Hz)**: `180 Hz > 130 Hz`, so a raw classifier ranks the downcast woman as *more excited* than the furious man—completely inverted.
> - **With speaker-level z-norm**: Speaker A scores $z_A = (130 - 100)/10 = \mathbf{+3.0\sigma}$ (extreme high arousal), while Speaker B scores $z_B = (180 - 220)/20 = \mathbf{-2.0\sigma}$ (clearly subdued). True affect snaps right back into order. In live calls, collecting just `5–10 s` of opening neutral speech (or updating an exponential moving average) recovers over **`15 pp`** of cross-corpus drop without retraining—matching bundled experiment `E07-08`, which lifts raw transfer `UA` from `0.70` back to **`0.88`** ([`codes/chapters/ch07/chapter07_experiments.py`](../codes/chapters/ch07/chapter07_experiments.py)).

![Figure 37: Neutral-class collapse on text-only SER, confusion-matrix recovery after adding calibrated prosody, and continuous valence-arousal space](../figures_en/fig37_ch07_ser_prosody_confusion.png)

*Figure 37 compares text-only and prosody-fused emotion confusion matrices: dropping acoustics collapses roughly forty percent of happy, angry, and sad clips into the neutral column, whereas adding calibrated pitch, energy, and tempo cues restores recall across all four classes to `84%–87%`.*

> **Bundled 6-Clip Listening Panel: Prosody Rate/Pitch Contrast and Three-State SER Diagnostics (Lower Volume Before Playback; Each Subgroup Locks Its Shared Export Gain)**

| Bundled Audio Track (`16 kHz` WAV) | Group / Gain | Duration | RMS (dBFS) | Prosody and SER Listening Focus |
|---|---|---:|---:|---|
| [ch06_prosody_neutral.wav](../codes/chapters/ch06/audio/ch06_prosody_neutral.wav) | Prosody `0.885` | `2.40 s` | `-18.78` | Neutral English female baseline (`1.00×` rate, `f0 ≈ 200.0 Hz`, steady contour) |
| [ch06_prosody_happy_high_f0.wav](../codes/chapters/ch06/audio/ch06_prosody_happy_high_f0.wav) | Prosody `0.885` | `1.92 s` | `-17.77` | Expressive brisk delivery (`1.25×` rate, wide pitch swings, bright formants) |
| [ch06_prosody_sad_slow.wav](../codes/chapters/ch06/audio/ch06_prosody_sad_slow.wav) | Prosody `0.885` | `3.20 s` | `-22.88` | Subdued slow delivery (`0.75×` rate, `f0 ≈ 92.5 Hz`, darker low-energy rolloff) |
| [ch07_ser_calm_slow.wav](../codes/chapters/ch07/audio/ch07_ser_calm_slow.wav) | SER `0.55` | `2.40 s` | `-21.79` | Low-arousal calm speech (slow pace, steady low pitch, gentle prosody) |
| [ch07_ser_excited_fast.wav](../codes/chapters/ch07/audio/ch07_ser_excited_fast.wav) | SER `0.55` | `2.40 s` | `-17.93` | High-arousal excited speech (fast pace, wide pitch span, elevated energy) |
| [ch07_ser_hesitant_pause.wav](../codes/chapters/ch07/audio/ch07_ser_hesitant_pause.wav) | SER `0.55` | `2.40 s` | `-24.85` | Hesitant conversational speech (clear mid-clause pauses and pitch inflections) |

<a name="sec-11-2-3"></a>

### 11.2.3 Textual Hijacking Threshold on Sarcasm and `toy13` Verification

Even after debiasing speakers, multimodal LLMs run into a subtler failure mode: **textual weight hijacking on same-text sarcasm**. Compare two Audio Pack v2 clips spoken with identical literal wording (Mandarin clip translating verbatim to "Sure, you did a truly great job!"; labeled honestly as `controlled_tts_demo` in metadata and sharing `export_gain = 1.007`):

| Audio Track (`16 kHz` WAV, Same Literal Praise) | Duration | Measured Median $f_0$ / IQR | RMS (dBFS) | Listening Contrast (Zero Word Change) |
|---|---:|---:|---:|---|
| [sarcasm_zh_sincere.wav](../assets/audio/v2/scenes/sarcasm_zh_sincere.wav) | `1.22 s` | **`303 Hz` / `158 Hz`** | `-18.0` | Brisk tempo with bright rising pitch—**sincere praise** |
| [sarcasm_zh_ironic.wav](../assets/audio/v2/scenes/sarcasm_zh_ironic.wav) | **`3.14 s`** | **`139 Hz` / `30 Hz`** | `-18.0` | `2.58×` duration stretch, leading sigh + `360 ms` pause—**flat sarcasm** |

Why do many end-to-end speech LLMs still classify the second clip as sincere praise even when their front-end captures the `360 ms` pause and steep pitch drop? Trillions of text pretraining tokens give the LLM overwhelming lexical inertia. Model the fused decision score as a convex combination $\mathbf{z}(\alpha) = (1 - \alpha)\mathbf{z}_{\mathrm{aud}} + \alpha\mathbf{z}_{\mathrm{txt}}$ with text weight $\alpha \in [0, 1]$. On sarcastic speech, acoustics favor true sarcasm by margin $\Delta_a > 0$, while complimentary words favor false sincerity by $\Delta_t > 0$. Setting the net fused margin $(1 - \alpha)\Delta_a - \alpha\Delta_t = 0$ solves for the **textual hijacking threshold $\alpha^*$**:

$$
\Delta_{\mathrm{net}}(\alpha) = (1 - \alpha)\Delta_a - \alpha\Delta_t, \qquad
\alpha > \alpha^* = \frac{\Delta_a}{\Delta_a + \Delta_t} \implies \text{Textual Hijacking} \tag{11-7}
$$

Here, $\Delta_{\mathrm{net}}(\alpha)$ is the net margin favoring true sarcasm over literal praise, $\Delta_a, \Delta_t > 0$ are acoustic and lexical margins, and $\alpha^*$ is the flip threshold. **Integer mental check**: on strongly flattering words ("truly great job!"), lexical prior gives $\Delta_t = 3$ while a subtle sarcastic sigh gives $\Delta_a = 1$. Equation `(11-7)` yields $\alpha^* = 1 / (1 + 3) = \mathbf{0.25}$: **giving text just `30%` weight ($\alpha = 0.30 > 0.25$)** pushes net margin to $0.70 \times 1 - 0.30 \times 3 = \mathbf{-0.20} < 0$, causing a high-confidence flip. Similarly, bundled experiment `E07-09` ([`codes/chapters/ch07/chapter07_experiments.py`](../codes/chapters/ch07/chapter07_experiments.py)) uses $\Delta_a = 3.2, \Delta_t = 4.0$, locating the tipping point at $\alpha^* = 4/9 \approx 0.44$.

> **Hands-On Micro-Toy `toy13` ([`codes/toys/toy13_sarcasm_audio_blind.py`](../codes/toys/toy13_sarcasm_audio_blind.py))**:
>
> Run the zero-GPU micro-toy from the repository root:
> ```bash
> .venv/bin/python scripts/omni_lab.py toy 13
> .venv/bin/python codes/toys/toy13_sarcasm_audio_blind.py --break audio_blind
> .venv/bin/python codes/toys/toy13_sarcasm_audio_blind.py --verify
> ```
> Default mode reads both clips above, tracks median pitch via `40 ms` autocorrelation plus pause ratio (`rms < 0.015`), and prints reproducible readings: `sarcasm_zh_sincere.wav` measures **`f0 = 266.7 Hz`, pause `4.2%` → sarcasm score `0.00` (`[GREEN PRAISE]`)**, while `sarcasm_zh_ironic.wav` measures **`f0 = 137.9 Hz`, pause `18.4%` → sarcasm score `0.84` (`[GREEN SARCASM]` polarity flip)**, exporting shared-gain `-18 dBFS` audio. Enabling `--break audio_blind` forces both clips to **`PRAISE +0.92`**, reproducing text blindness on demand. Notice also why `toy13`'s lightweight autocorrelation reports `266.7 Hz` while the high-precision tracker in the table reports `303 Hz`: cross-experiment paralinguistic comparisons must always lock the exact same pitch extractor and window settings.

Moving from hand-crafted vocal features into modern speech foundation models raises the next engineering question: **how do we learn deep affect representations that catch `200 ms` laughs and sighs, refuse to cheat on literal transcripts, and pass rigorous multi-dimensional dialogue evaluation?**

---

<a name="sec-11-3"></a>

## 11.3 Core Emotion and Paralinguistic Stacks: `emotion2vec`, `SECap`, `Emotion-LLaMA`, and `SD-Eval`

<a name="sec-11-3-1"></a>

### 11.3.1 `emotion2vec`: `50 Hz` Dual-Granularity Utterance-Plus-Frame Self-Distillation

Traditional speech emotion classifiers pool `HuBERT` or `wav2vec 2.0` across an entire utterance and train one linear head. Averaging whole utterances has a clear blind spot: inside a `6 s` turn, a speaker may release a `200 ms` scoff or sigh right at the end. Global averaging dilutes those `10` decisive frames across `290` flat frames.

**`emotion2vec`** (Ma et al., `arXiv:2312.15185`) closes that gap with a `~90M`-parameter Transformer encoder operating at **`50 Hz` (`20 ms` per frame)** under online teacher-student self-distillation. An EMA teacher reads the full unmasked audio, while the student reads heavily masked audio prepended with learnable utterance tokens. The objective jointly supervises **utterance-level affect consistency $\mathcal{L}_{\mathrm{utt}}$** and **masked frame-level transient reconstruction $\mathcal{L}_{\mathrm{frame}}$**:

$$
\mathcal{L}_{\mathrm{e2v}} = \mathcal{L}_{\mathrm{utt}} + \alpha_{\mathrm{e2v}}\,\mathcal{L}_{\mathrm{frame}}, \qquad
\mathcal{L}_{\mathrm{utt}} = \left\lVert \bar{\mathbf{z}}_{\mathrm{utt}}^{\mathrm{stu}} - \bar{\mathbf{z}}_{\mathrm{utt}}^{\mathrm{tea}} \right\rVert_2^2, \qquad
\mathcal{L}_{\mathrm{frame}} = \frac{1}{\lvert\mathcal{M}\rvert}\sum_{t \in \mathcal{M}} \left\lVert \mathbf{z}_t^{\mathrm{stu}} - \mathbf{z}_t^{\mathrm{tea}} \right\rVert_2^2 \tag{11-8}
$$

Here, $\bar{\mathbf{z}}_{\mathrm{utt}}^{\mathrm{stu}}$ and $\bar{\mathbf{z}}_{\mathrm{utt}}^{\mathrm{tea}}$ are pooled student and EMA-teacher utterance embeddings, $\mathcal{M}$ is the masked frame set, $\mathbf{z}_t^{\mathrm{stu}}$ and $\mathbf{z}_t^{\mathrm{tea}}$ are frame-$t$ representations, and $\alpha_{\mathrm{e2v}} > 0$ weights frame supervision. Setting $\alpha_{\mathrm{e2v}} = 0$ reverts to coarse clip pooling; keeping $\mathcal{L}_{\mathrm{frame}}$ active lets one representation drive both global classification and `20 ms` localization of laughter, sighs, and sobs.

Both research reports and production audits must separate two distinct releases in this family: the **original self-supervised base `emotion2vec`** was pretrained on just **`262 h`** of unlabeled public speech as a general frozen extractor, whereas the expanded **`emotion2vec+`** suite (`seed / base / large`) trained on roughly **`40,000 h`** of multilingual labeled and semi-supervised emotion data for out-of-the-box classification. Always declare the exact variant so `40,000 h` supervised scores are never attributed to the `262 h` SSL base.

<a name="sec-11-3-2"></a>

### 11.3.2 `SECap`: Cutting Lexical Shortcuts via the CLUB Mutual-Information Upper Bound

Upgrading emotion recognition from four fixed labels ("happy / angry / sad / neutral") to open natural-language descriptions—such as "speaking slowly with quiet resentment and reluctant resignation"—defines **Speech Emotion Captioning**. Simply wiring a speech encoder straight into an LLM triggers **lexical shortcut cheating**: because happy words and happy voices co-occur in training pairs, the captioner learns to read literal transcripts and emit canned emotion phrases. Given a tearful "I am so happy" or a flat "great job," it still outputs "the speaker sounds very joyful."

**`SECap`** (Xu et al., `arXiv:2312.10381`) fixes the root cause by **forcing the emotion latent space to decouple statistically from spoken text content**. It splits pretrained speech features into an emotion latent $\mathbf{z}_{\mathrm{emo}}$ and a text-content latent $\mathbf{z}_{\mathrm{txt}}$. Alongside caption generation cross-entropy, it penalizes mutual information between $\mathbf{z}_{\mathrm{emo}}$ and $\mathbf{z}_{\mathrm{txt}}$ via the **CLUB (Contrastive Log-ratio Upper Bound)** estimator:

$$
\min_{\theta}\;\mathcal{L}_{\mathrm{cap}}\!\bigl(Y_{\mathrm{cap}} \mid \mathbf{z}_{\mathrm{emo}}\bigr) + \lambda_{\mathrm{mi}}\,\hat{I}_{\mathrm{CLUB}}\!\bigl(\mathbf{z}_{\mathrm{emo}};\, \mathbf{z}_{\mathrm{txt}}\bigr), \qquad
\hat{I}_{\mathrm{CLUB}} = \frac{1}{N}\sum_{i=1}^{N}\left[
\ln q_\psi(\mathbf{z}_{\mathrm{txt},i} \mid \mathbf{z}_{\mathrm{emo},i})
- \frac{1}{N}\sum_{j=1}^{N} \ln q_\psi(\mathbf{z}_{\mathrm{txt},j} \mid \mathbf{z}_{\mathrm{emo},i})
\right] \tag{11-9}
$$

Here, $\mathcal{L}_{\mathrm{cap}}$ is language-model captioning cross-entropy, $\lambda_{\mathrm{mi}} > 0$ weights lexical decoupling, $N$ is batch size, and $q_\psi(\mathbf{z}_{\mathrm{txt}} \mid \mathbf{z}_{\mathrm{emo}})$ is an auxiliary variational conditional network (typically diagonal Gaussian). This creates a crisp minimax game: $\mathcal{L}_{\mathrm{cap}}$ demands rich prosodic cues inside $\mathbf{z}_{\mathrm{emo}}$ to describe nuanced emotion, while auxiliary network $q_\psi$ tries to predict spoken words from $\mathbf{z}_{\mathrm{emo}}$. Pushing $\hat{I}_{\mathrm{CLUB}} \to 0$ drives encoder $\theta$ to purge word-only cues until true pairs score no higher under $q_\psi$ than random cross-clip pairs, forcing the captioner to trust pitch, pauses, and breathiness even under flattering text.

<details>
<summary>Derivation: Two-Stage Alternating Optimization of the CLUB Upper Bound</summary>

Exact mutual information $I(\mathbf{z}_{\mathrm{emo}}; \mathbf{z}_{\mathrm{txt}})$ is intractable in high-dimensional continuous spaces, and standard InfoNCE provides a **lower bound**—useful for maximizing alignment, yet useless when minimizing dependence. CLUB constructs a differentiable **upper bound** updated in two alternating steps:

1. **Inner step ($\psi$ update)**: Freeze emotion encoder $\theta$ and maximize conditional log-likelihood $\frac{1}{N}\sum_{i=1}^{N}\ln q_\psi(\mathbf{z}_{\mathrm{txt},i} \mid \mathbf{z}_{\mathrm{emo},i})$ so $q_\psi$ tracks the true conditional distribution tightly and keeps the upper bound valid.
2. **Outer step ($\theta$ update)**: Freeze $q_\psi$ and minimize $\mathcal{L}_{\mathrm{cap}} + \lambda_{\mathrm{mi}}\,\hat{I}_{\mathrm{CLUB}}$, squeezing lexical cues out of $\mathbf{z}_{\mathrm{emo}}$. Skipping the inner update causes $q_\psi$ to underfit and breaks the upper-bound guarantee, so both steps must alternate steadily.

</details>

![Figure 11-SVG-2: Overview of emotion2vec dual-granularity online distillation, SECap CLUB mutual-information decoupling, and the SD-Eval four-axis paralinguistic benchmark](../figures_en/svg/svg_v3_v2_03_emotion2vec_secap.svg)

*Figure 11-SVG-2 connects representation learning to evaluation: top-left Panel A shows `emotion2vec`'s utterance-plus-frame EMA self-distillation; top-right Panel B shows `SECap`'s `CLUB` upper-bound pipeline stripping lexical shortcuts; and bottom Panel C anchors the `SD-Eval` dialogue benchmark (`7,303 utterances · 8.76 h · 4 axes`: emotion, accent, age, and environment).*

<a name="sec-11-3-3"></a>

### 11.3.3 Multimodal Affect Reasoning: `Emotion-LLaMA v1/v2`, `Omni-Emotion`, and Corpus Boundaries

In video calls and face-to-face dialogue, audio alone remains occasionally ambiguous—suppressed sobs can sound like a nasal cold—requiring joint grounding in facial micro-expressions and posture. **`Emotion-LLaMA`** (Cheng et al., `arXiv:2406.11161`) and **`Emotion-LLaMA v2`** (`arXiv:2601.16449`) fuse vocal prosody encoders, local facial action-unit encoders, and global scene encoders. Instruction tuning trains the LLM to state audio and visual evidence separately before resolving cross-modal conflicts—such as a forced smile paired with furrowed brows and trembling pitch signaling anxious masking. **`Omni-Emotion`** (`arXiv:2501.09502`) extends fine-grained facial and acoustic affect modeling directly inside general video MLLMs.

Three dataset boundaries must stay explicit when benchmarking these systems. First, **`IEMOCAP`** totals about `12 h` of acted dyadic sessions; the common 4-class split (merging excitement into happiness) cannot stand in for full-corpus performance, and acted prosody runs louder than daily speech. Second, **`MELD`** (`arXiv:1810.02508`) covers roughly `13k` utterances across `1,433` sitcom multi-party scenes rich in conversational context. Third, **`MSP-Podcast v2.0`** contains **`264,705`** emotion-annotated natural podcast turns totaling **`409 h`**, offering far stronger wild-domain validation—provided reports never conflate turn count with unique speaker count.

<a name="sec-11-3-4"></a>

### 11.3.4 `SD-Eval` Four-Axis Dialogue Benchmark and `UA / WA / CCC` Guardrails

To test whether a voice LLM genuinely hears subtext beyond words and adapts its spoken response properly, **`SD-Eval`** (Ao et al., `arXiv:2406.13340`) evaluates spoken dialogue across four pragmatic axes: **Emotion, Accent, Age, and Environment**. In every test item, literal words stay nearly identical while the surrounding vocal or environmental cue flips what constitutes a helpful, safe reply.

One strict rule governs citing `SD-Eval`: **never merge test-set and training-set sizes**. Verified against the paper and repository ledger, the `SD-Eval` **test set contains exactly `7,303` utterances totaling `8.76 h`**, whereas its companion training split spans `1,052.72 h`. Because open-ended replies often rely on LLM-as-a-Judge scoring, reports must also pin the exact judge model version and prompt template to block silent API drift.

At the metric layer, discrete affect benchmarks must always co-report weighted accuracy `WA` and unweighted recall `UA`, while continuous affect requires Concordance Correlation Coefficient `CCC`:

$$
\mathrm{WA} = \frac{\sum_{c=1}^{C} \mathrm{TP}_c}{\sum_{c=1}^{C} N_c}, \qquad
\mathrm{UA} = \frac{1}{C}\sum_{c=1}^{C}\frac{\mathrm{TP}_c}{N_c} \tag{11-10}
$$

Here, $C$ is class count, $N_c$ is true sample count in class $c$, and $\mathrm{TP}_c$ is correctly recalled count in class $c$. **10-second `WA` trap check**: take a support-center test set with `90` neutral calls and `10` angry escalations. A lazy classifier that guesses "neutral" on all `100` calls earns `WA = 90 / 100 = 90%`, looking impressive on paper. Computing `UA = (90/90 + 0/10) / 2 = 50%` exposes the `100%` miss rate on angry customers immediately.

On continuous valence or arousal scores, plain Pearson correlation $\rho$ fails too: shifting every prediction down by a constant `0.5` still yields $\rho = 1.0$. **`CCC`** adds squared mean shift $(\mu_y - \mu_{\hat{y}})^2$ and variance mismatch into the denominator so predictions must align with human ratings in both trend and scale:

$$
\mathrm{CCC} = \frac{2\,\rho\,\sigma_y\,\sigma_{\hat{y}}}{\sigma_y^2 + \sigma_{\hat{y}}^2 + (\mu_y - \mu_{\hat{y}})^2} \tag{11-11}
$$

Here, $\rho$ is Pearson correlation between prediction $\hat{y}$ and human rating $y$, while $(\mu_y, \sigma_y)$ and $(\mu_{\hat{y}}, \sigma_{\hat{y}})$ are their respective means and standard deviations. Any systematic bias ($\mu_{\hat{y}} \ne \mu_y$) or amplitude compression ($\sigma_{\hat{y}} \ll \sigma_y$) lowers `CCC` immediately.

| Paralinguistic Stack or Benchmark | Core Architecture and Decoupling | Verified Data Scale and Scope | Best Fit and Practical Boundary |
|---|---|---|---|
| **`emotion2vec` / `emotion2vec+`** (`arXiv:2312.15185`) | `50 Hz` utterance + frame EMA self-distillation (`~90M`) | Base `262 h` unlabeled; `+` suite `~40,000 h` | Captures both global affect and `200 ms` sighs/laughs; separate base vs `+` |
| **`SECap`** (`arXiv:2312.10381`) | Emotion/content split + CLUB upper-bound decoupling | Paired speech-emotion caption corpora | Curbs lexical shortcutting on sarcasm/tears; needs stable $q_\psi$ alternation |
| **`Emotion-LLaMA v1/v2`** (`2406.11161` / `2601.16449`) | Vocal prosody + facial micro-expressions + global video | `MELD / IEMOCAP` multimodal affect sets | Strong audiovisual conflict resolution; depends on synchronized video |
| **`Omni-Emotion`** (`arXiv:2501.09502`) | Video MLLM with fine-grained face and audio fusion | Multimodal emotion reasoning suites | Integrates into general video MLLMs; reduces to audio-only without video |
| **`SD-Eval`** (`arXiv:2406.13340`) | 4-axis pragmatic dialogue: emotion, accent, age, env | **Test `7,303` utts / `8.76 h`** (train `1,052.72 h`) | Tests end-to-end paralinguistic response quality; must pin judge version |

We now hold three separate pieces: Chapter 9's speaker attribution ("who"), Chapter 10's background event detection ("what happened around them"), and this chapter's vocal affect and sarcasm ("how they meant it"). When all four streams hit one microphone simultaneously in a noisy room, isolated modules still misread the situation—weaving them into a timestamped causal graph completes the picture.

---

<a name="sec-11-4"></a>

## 11.4 Four-Track Auditory Scene Analysis (ASA) and Scene-Graph Construction

<a name="sec-11-4-1"></a>

### 11.4.1 Formal Four-Track Auditory Scene Graph (ASG) and Cross-Track Time Binding

Pioneering psychologist Bregman defined **Auditory Scene Analysis (ASA)** as the auditory cortex's ability to parse mixed air pressure into parallel perceptual streams and infer causal links among them. For modern voice agents, we formalize full-scene comprehension as a **four-track Auditory Scene Graph (ASG)** jointly tracking **who spoke (speaker nodes), what they said (utterance transcripts), how they sounded (calibrated emotion and sarcasm), and what occurred in the room (background events)**. Following global notation, event bounds use $t^{\mathrm{start}}$ and $t^{\mathrm{end}}$ to stay distinct from continuous flow time $\tau$:

$$
\mathcal{G}_{\mathrm{ASA}} = \Bigl(\mathcal{V}_{\mathrm{spk}},\;
\mathcal{E}_{\mathrm{utt}} = \bigl\{(s_k,\, w_k,\, t_k^{\mathrm{start}},\, t_k^{\mathrm{end}},\, \mathbf{e}_k)\bigr\},\;
\mathcal{E}_{\mathrm{bg}} = \bigl\{(c_m,\, t_m^{\mathrm{start}},\, t_m^{\mathrm{end}},\, \mathrm{snr}_m)\bigr\},\;
\mathcal{R}_{\mathrm{causal}}\Bigr) \tag{11-12}
$$

Here, $\mathcal{V}_{\mathrm{spk}}$ is the active speaker set locked by diarization. Each utterance record in $\mathcal{E}_{\mathrm{utt}}$ binds speaker ID $s_k \in \mathcal{V}_{\mathrm{spk}}$, words $w_k$, span $[t_k^{\mathrm{start}}, t_k^{\mathrm{end}}]$, and z-norm-calibrated paralinguistic vector $\mathbf{e}_k$ (emotion class, arousal, sarcasm score, and non-verbal bursts). Each background record in $\mathcal{E}_{\mathrm{bg}}$ stores Chapter 10 SED class $c_m$, span $[t_m^{\mathrm{start}}, t_m^{\mathrm{end}}]$, and local SNR $\mathrm{snr}_m$. Directed edges $\mathcal{R}_{\mathrm{causal}}$ link background triggers to vocal shifts—such as a fire alarm interrupting speech and prompting evacuation.

Verifying whether an abrupt vocal shift $k$ was triggered by background event $m$ requires hard geometric checks on **cross-track temporal overlap $\mathrm{IoU}_{\mathrm{ovl}}$** and onset lag $\Delta t_{k,m} = t_k^{\mathrm{start}} - t_m^{\mathrm{start}}$, never vague summary keyword co-occurrence:

$$
\mathrm{IoU}_{\mathrm{ovl}}(k, m) = \frac{\max\!\bigl(0,\; \min(t_k^{\mathrm{end}}, t_m^{\mathrm{end}}) - \max(t_k^{\mathrm{start}}, t_m^{\mathrm{start}})\bigr)}
{\max(t_k^{\mathrm{end}}, t_m^{\mathrm{end}}) - \min(t_k^{\mathrm{start}}, t_m^{\mathrm{start}})} \tag{11-13}
$$

Here, the numerator is the intersection duration of utterance span $[t_k^{\mathrm{start}}, t_k^{\mathrm{end}}]$ and background span $[t_m^{\mathrm{start}}, t_m^{\mathrm{end}}]$, and the denominator is their union span. When an alarm starts `0.2–1.5 s` before a speaker's pitch spikes with $\mathrm{IoU}_{\mathrm{ovl}} > 0$, the graph binds a reliable causal edge linking the hazard to the conversational break.

![Figure 11-SVG-1: Parallel four-track Auditory Scene Analysis (ASA) decomposition and before/after speaker-level z-norm debiasing](../figures_en/svg/svg_v3_v2_02_dpi_asa_scene.svg)

*Figure 11-SVG-1 splits into two panels: the left illustrates four-track ASA decomposing raw mixed audio in parallel into speaker identity, words, paralinguistics/sarcasm, and background events to bypass the DPI text funnel; the right compares global thresholds against `5–10 s` sliding speaker-level z-norm, preventing calm high-pitched voices from being misclassified as angry.*

<a name="sec-11-4-2"></a>

### 11.4.2 Two 8-Second Multi-Track Walkthroughs Under Real Acoustic Conflict

Walking Equation `(11-12)` across two realistic `8.0 s` scenes shows immediately why four-track binding outperforms isolated single-task modules.

**Scene A · Three-Talker Budget Clash with Rising Building Fire Alarm (`[0.0, 8.0] s`)**. Speakers `SPK_A`, `SPK_B`, and `SPK_C` debate Q3 budgets while a hallway fire alarm erupts at **`3.2 s`** and grows louder:

| Time Window | Track 1 · Speaker ID (Diarization) | Track 2 · Words (ASR) | Track 3 · Paralinguistics (z-norm) | Track 4 · Background SED and Causal Edge $\mathcal{R}_{\mathrm{causal}}$ |
|---|---|---|---|---|
| `0.0–3.0 s` | `SPK_A` solo | "For Q3 R&D budget we should keep the original plan..." | Steady pitch ($z_{f_0} = +0.2\sigma$), normal pace, neutral | Steady HVAC hum (`-28 dBFS`), no hazard |
| `3.0–5.2 s` | `SPK_A ∩ SPK_B` overlap | `A`: "Wait, don't cut in—" / `B`: "No, we have to fix this now..." | `SPK_B` pitch jumps **`+45 Hz`** ($z_{f_0} = +2.8\sigma$), tense arousal | **`+6 dB` dual-tone fire alarm** triggers at `3.2 s` (within this `3.0–5.2 s` window, $\mathrm{IoU}_{\mathrm{ovl}} = 2.0/2.2 \approx 0.91$; across full `[3.2, 8.0] s` alarm span, `0.40`) |
| `5.2–8.0 s` | `SPK_C` cuts in; `A/B` halt | `C`: "Stop arguing! The fire alarm is ringing outside—evacuate!" | `SPK_C` peak urgent arousal ($z_{f_0} = +3.1\sigma$) with sharp gasp | Sustained alarm + `6.4–7.8 s` **scraping chairs and rapid footsteps** → causal edge locks "alarm triggers evacuation" |

An ASR-plus-summary pipeline reduces those eight seconds to "A and B disagreed on Q3 budgets and C proposed pausing," missing the life-safety emergency entirely. The four-track ASG binds the rising alarm, urgent vocal spike, and chair-scraping footsteps right at `5.2 s`, switching a live voice agent immediately into emergency guidance mode.

**Scene B · Four-Person Restaurant Sarcasm Plus Shattering Plate: Cascaded Diarization-Swap Failure**. At a noisy round table, `SPK_A` tells `SPK_B` in a low flat drawl, "What a bargain restaurant you picked." Right on the final word, a ceramic plate shatters nearby, causing a **Diarization Swap** that misattributes `SPK_A`'s sarcastic line to `SPK_B`. Three failures cascade instantly: first, the system normalizes `SPK_A`'s deep male voice using `SPK_B`'s high-pitched baseline, computing an extreme negative z-score and calling it "sad self-blame"; second, dialogue attribution flips to "B mocking themselves"; third, the assistant sides with the wrong person. This failure echoes Vol.1 Chapter 9's emphasis on `Powerset` pure single-talker masks and `tcpWER`: **speaker attribution is the non-negotiable foundation of any four-track scene graph**.

<a name="sec-11-4-3"></a>

### 11.4.3 Diagnostic Table of Six High-Frequency Paralinguistic and ASA Failure Profiles

Before shipping paralinguistic or scene-aware voice models, test against these six high-frequency production failure profiles, which account for over `80%` of live misreads:

| Failure Profile and Scenario | Typical Trigger Input | Naive System Error | Root Cause and Engineering Fix |
|---|---|---|---|
| **F1 · Scene-Blind Advice** (`SD-Eval test-env`) | Asking "Is now good for a walk?" amid thunder or ambulance sirens | Reads only text and replies "Sure, enjoy a pleasant walk" | Missing background SED track → condition dialogue policy jointly on $\mathcal{E}_{\mathrm{bg}}$ |
| **F2 · Awkward Age Echoing** (`SD-Eval test-age`) | 7-year-old high-pitched voice asking "Why does the sky thunder?" | Dumps Maxwell's equations or announces "Child detected" | Missing pragmatic alignment → implicitly simplify explanations and pacing in SFT |
| **F3 · Accent + Hesitation Drift** (`VoiceBench` / `SD-Eval test-acc`) | Non-native speaker saying `"placebo"` with an `"uh"` pause | Cascade ASR writes `"please bow"`, derailing the reply | Premature acoustic discard → feed continuous audio frames to Thinker for joint recovery |
| **F4 · Same-Text Sarcasm Hijack** (`toy13` / `sarcasm_zh_ironic`) | Sigh + flat drawl on "Sure, you did a truly great job!" | Text weight passes $\alpha^*$, misclassifying as warm praise | Lexical prior beats prosody → apply `SECap` CLUB decoupling and acoustic-anchored CoT |
| **F5 · Uncalibrated Gender Bias** | Agitated male at `130 Hz` vs downcast female at `180 Hz` | Compares raw Hz, calling the angry man sad and sad woman excited | Missing personal baseline → enforce speaker-level z-norm (Eq. `11-6`), recovering `> 15 pp` `UA` |
| **F6 · Multi-Talker Swap Cascade** | 4-way restaurant clash triggers a `Diarization Swap` | Attributes A's sarcasm to B and applies the wrong z-norm baseline | Overlapped frames pollute voiceprints → keep `Powerset` pure masks and `tcpWER` gates |

---

<a name="sec-11-5"></a>

## 11.5 Interactive Micro-Simulator, Failure Boundaries, and Practice Exercises

<a name="sec-11-5-1"></a>

### 11.5.1 Dual-Track Practice with `Sim-17` and `toy13`

Expand the embedded **Sim-17 (Audio Sarcasm Reasoning and Audio-CoT / SARSteer Simulator)** below. Play four bilingual sincere-versus-sarcastic WAV clips, adjust **pitch contrast**, **final lengthening**, **text-prior bias**, and **`SARSteer` steering strength $\alpha$**, and watch `Text-Only (Audio-Blind)`, `Audio-CoT`, and `SARSteer` diverge across the Equation `(11-7)` hijacking threshold. Exact synthetic-channel DPI numbers (`81.13%` noiseless loss in Eq. `11-2` and `0.601 vs 0.151 bit` noisy gap in Eq. `11-3`) are reproduced by [`codes/chapters/ch01/core/rate_mismatch.py`](../codes/chapters/ch01/core/rate_mismatch.py):

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim17_audio_reasoning_sarcasm.html?embed=1&amp;lang=en" data-sim-title="Sim-17 Audio Sarcasm Reasoning and Audio-CoT / SARSteer Simulator">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-17 Audio Sarcasm Reasoning and Audio-CoT / SARSteer Simulator
      <span class="sim-embed-sub">On-demand load · Listen to 4 bilingual sincere/sarcastic WAV pairs, tune pitch contrast, final lengthening, text-prior bias, and SARSteer α, and observe sarcasm flips plus orthogonal steering (synthetic 81.13% DPI loss reproduced by ch01 rate_mismatch.py)</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Simulator</button>
      <a href="../assets/readme/lab/sim17_audio_reasoning_sarcasm.html?lang=en" target="_blank" rel="noopener">Open in New Window</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Hands-On Playbook ([Open Sim-17 Full Screen](../assets/readme/lab/sim17_audio_reasoning_sarcasm.html?lang=en) and `toy13`)**
>
> 1. **Audition 4 WAV pairs and test three-pipeline flips in Sim-17**: Play all four bilingual sincere/sarcastic WAV clips (`303 Hz` vs `139 Hz` Mandarin; `245 Hz` vs `109 Hz` English). Click the three top presets in order—Counterexample A (strong text-prior hijacking, Audio-Blind error `> 95%`), Counterexample B (long-chain TSR inverted scaling pushing Audio-CoT below `50%`), and Positive Case C (`SARSteer` orthogonal sweet spot at `α = 1.20` with zero drift)—then drag pitch contrast, final lengthening, text-prior bias, and `SARSteer` $\alpha$ manually to trace the decision boundary.
> 2. **Verify synthetic DPI and run `toy13` in the terminal**: Run [`codes/chapters/ch01/core/rate_mismatch.py`](../codes/chapters/ch01/core/rate_mismatch.py) to verify the synthetic `81.13%` noiseless loss and `0.601 vs 0.151 bit` noisy ledger. Run `.venv/bin/python scripts/omni_lab.py toy 13` to check default readings (sincere `f0 = 266.7 Hz, pause 4.2%, score 0.00` vs ironic `f0 = 137.9 Hz, pause 18.4%, score 0.84`). Test your own clip via `.venv/bin/python codes/toys/toy13_sarcasm_audio_blind.py --in your_ironic.wav`, and pass `--student` for the `E07-01` symmetric InfoNCE exercise ([`codes/chapters/ch07/chapter07_experiments.py`](../codes/chapters/ch07/chapter07_experiments.py) and [`codes/chapters/ch07/student/stubs.py`](../codes/chapters/ch07/student/stubs.py)).

<a name="sec-11-5-2"></a>

### 11.5.2 Master Summary of Falsifiable Failure Boundaries and Remedies

| Core Mechanism | One-Line Falsifiable Failure Boundary | Engineering Remedy or Replacement |
|---|---|---|
| **Text-only cascaded dialogue** | Under `[Synthetic Teaching Example · 25% Sarcasm BSC]`, `0% WER` still loses `81.13%` intent info and caps accuracy at `75%` | Feed continuous audio frames directly to an omni Thinker or pass paralinguistic/SED side channels |
| **Raw-pitch cross-speaker SER** | Agitated male `130 Hz` falls below downcast female `180 Hz`, inverting gender ranks and cutting cross-corpus `UA` `> 15 pp` | Apply speaker-level z-norm (Eq. `11-6`) using sliding session mean and standard deviation |
| **Text-heavy multimodal fusion** | With $\Delta_a = 1, \Delta_t = 3$, giving text just `30%` weight (past $\alpha^* = 0.25$) flips sarcasm to false praise | Add `SECap` CLUB lexical decoupling (Eq. `11-9`) and acoustic-anchored reasoning |
| **Utterance-only affect pooling** | A `200 ms` scoff or sigh inside a `6 s` turn gets diluted across flat frames and missed | Use `emotion2vec` `50 Hz` dual utterance+frame representations (Eq. `11-8`) |
| **Reporting `WA` or Pearson $\rho$ alone** | Predicting all-neutral on `90` neutral + `10` angry gets `WA = 90%`; shifting scores by `-0.5` still gives $\rho = 1.0$ | Co-report `UA` and `Macro-F1` for discrete labels; enforce `CCC` (Eq. `11-11`) for continuous affect |
| **Isolated modules in multi-talker scenes** | Text-only misses fire alarms; a single `Diarization Swap` corrupts attribution and z-norm simultaneously | Build four-track ASG $\mathcal{G}_{\mathrm{ASA}}$ (Eq. `11-12`) with `Powerset` pure masks and cross-track $\mathrm{IoU}_{\mathrm{ovl}}$ |

> **Chapter Handoff → Chapter 12**: Together, Chapters 10 and 11 establish why modern voice LLMs cannot retreat to text-only cascades: they must read continuous acoustic sequences carrying background events, music, prosody, and multi-talker scenes. Yet feeding hundreds or thousands of continuous audiovisual frames per second straight into a multi-billion-parameter LLM immediately hits four architectural walls—sequence-length explosion, audio-video clock drift, text-IQ degradation ("speech tax"), and memory cliffs. Chapter 12 lifts the hood on unified omni backbones (Thinker), unpacking multi-rate token budgets, 3D interleaved positional encoding (3D TMRoPE), modality-routed sparse MoE, and hybrid linear attention (Gated DeltaNet).

<a name="sec-11-5-3"></a>

### 11.5.3 Core Practice Exercises (E11-01 to E11-05)

> Below are five spoiler-free core exercises. Complete step-by-step derivations and verified reference values live in the Vol.7 standalone exercise workbook under anchors `E11-01` to `E11-05`.

<div id="q-e11-01"></div>

1. **`E11-01` (Synthetic DPI Benchmark and Noisy-Channel Check)**: Under `[Synthetic Teaching Example · 25% Sarcasm Binary Symmetric Channel]`, use Equations `(11-1)` and `(11-2)` to derive the noiseless text mutual information and `81.13%` loss rate, and show why text information drops to zero at `50%` sarcasm. Next, apply Equation `(11-3)` for $\epsilon_a = 0.10, \epsilon_w = 0.05$ to compute the noisy mutual-information ratio, and explain why `81.13%` must never be cited as measured open-domain accuracy.
   <details><summary>Optional Hint</summary>Compute $p_{\mathrm{eff}} = 0.25 \times 0.95 + 0.75 \times 0.05 = 0.275$; on the acoustic branch, build the 2×2 joint table to get marginals $P(A=1) = 0.30$ and $P(A=0) = 0.70$, then average posterior binary entropies.</details>

<div id="q-e11-02"></div>

2. **`E11-02` (Speaker-Level z-norm Against Cross-Gender Bias)**: Male speaker A ($\mu_A = 100\ \mathrm{Hz}, \sigma_A = 10\ \mathrm{Hz}$) rises to `130 Hz` when agitated; female speaker B ($\mu_B = 220\ \mathrm{Hz}, \sigma_B = 20\ \mathrm{Hz}$) drops to `180 Hz` when downcast. Compute $z_s$ via Equation `(11-6)` for both speakers and show the rank reversal. Then design a practical cold-start fallback for the first `1.2 s` of a live call before enough neutral speech accumulates.
   <details><summary>Optional Hint</summary>Evaluating $(x - \mu_s)/\sigma_s$ gives `+3.0` and `-2.0`; during cold start, use Bayesian shrinkage from a gender/vocal-tract prior toward the live online speaker mean as duration grows.</details>

<div id="q-e11-03"></div>

3. **`E11-03` (Textual Hijacking Threshold and `SECap` CLUB Decoupling)**: Given acoustic sarcasm margin $\Delta_a = 1$ and misleading lexical margin $\Delta_t = 3$, solve Equation `(11-7)` for critical text weight $\alpha^*$ and evaluate the net margin at $\alpha = 0.30$. Then use Equation `(11-9)` to explain why `SECap` requires the CLUB upper bound rather than an InfoNCE lower bound to stop lexical shortcutting.
   <details><summary>Optional Hint</summary>InfoNCE bounds mutual information from below, so minimizing it offers no guarantee that true mutual information drops; CLUB provides a differentiable upper bound tightened by inner updates to $q_\psi$.</details>

<div id="q-e11-04"></div>

4. **`E11-04` (`emotion2vec` Variant Scope, `SD-Eval` Split, and `UA / WA / CCC`)**: On an imbalanced set of `90` neutral and `10` angry utterances where a model predicts all-neutral, compute `WA` and `UA` via Equation `(11-10)`. Next, if continuous arousal predictions fall systematically `0.5` below truth ($\mu_y - \mu_{\hat{y}} = 0.5$, $\sigma_y = \sigma_{\hat{y}} = 0.5$, $\rho = 1.0$), compute `CCC` via Equation `(11-11)`, and list the two scope boundaries required when reporting `emotion2vec` and `SD-Eval`.
   <details><summary>Optional Hint</summary>Plug $\rho = 1, \sigma_y = \sigma_{\hat{y}} = 0.5$, and mean shift `0.5` into Equation `(11-11)` to get $0.50 / (0.25 + 0.25 + 0.25) = 2/3 \approx 0.667$; separate `262 h` base vs `40,000 h` `emotion2vec+`, and `SD-Eval` `7,303` utt / `8.76 h` test vs `1,052.72 h` train.</details>

<div id="q-e11-05"></div>

5. **`E11-05` (Four-Track ASG Overlap and Swap Failure Audit)**: In the meeting-room alarm scene, overlapping speech spans `[3.0, 5.2] s` and the fire alarm spans `[3.2, 5.8] s`. Compute cross-track overlap $\mathrm{IoU}_{\mathrm{ovl}}$ using Equation `(11-13)`. Then reference Equation `(11-12)` and Scene B to trace how one `Diarization Swap` corrupts speaker attribution, z-norm affect scoring, and final dialogue decisions simultaneously.
   <details><summary>Optional Hint</summary>The intersection `[3.2, 5.2] s` lasts `2.0 s` and the union `[3.0, 5.8] s` lasts `2.8 s`, giving `2.0 / 2.8 ≈ 0.714`.</details>

---

## Further Reading and Primary References

1. **Information Theory and Core Paralinguistic Models**: Ma, Z. et al. (2024), *emotion2vec: Self-Supervised Pre-Training for Speech Emotion Representation* (`arXiv:2312.15185`); Xu, Y. et al. (2024), *SECap: Speech Emotion Captioning with Large Language Model* (`arXiv:2312.10381`); Cheng, Z. et al. (2024), *Emotion-LLaMA: Multimodal Emotion Recognition and Reasoning with Instruction Tuning* (`arXiv:2406.11161`); *Emotion-LLaMAv2 and MMEVerse* (`arXiv:2601.16449`); *Omni-Emotion: Extending Video MLLM with Detailed Face and Audio Modeling for Multimodal Emotion Analysis* (`arXiv:2501.09502`).
2. **Paralinguistic Corpora and Spoken Dialogue Benchmarks**: Poria, S. et al. (2019), *MELD: A Multimodal Multi-Party Dataset for Emotion Recognition in Conversations* (`arXiv:1810.02508`); Busso, C. et al. (2008), *IEMOCAP: Interactive Emotional Dyadic Motion Capture Database* (LREC / Language Resources and Evaluation); Lotfian, R. & Busso, C. (2019), *Building Naturalistic Emotionally Balanced Speech Corpus by Retrieving Emotional Speech from Existing Podcast Recordings (MSP-Podcast)* (IEEE TAC); Ao, J. et al. (2024), *SD-Eval: A Benchmark Dataset for Spoken Dialogue Understanding Beyond Words* (`arXiv:2406.13340`); Chen, Y. et al. (2024), *VoiceBench: Benchmarking LLM-Based Voice Assistants* (`arXiv:2410.17196`).
3. **Auditory Scene Analysis and Cross-Chapter Multi-Talker Links**: Bregman, A. S. (1990), *Auditory Scene Analysis: The Perceptual Organization of Sound* (MIT Press); Cheng, P. et al. (2020), *CLUB: A Contrastive Log-ratio Upper Bound of Mutual Information* (ICML 2020); Han, J. et al. (2024), *DiariZen* (`arXiv:2409.09408`); Medennikov, I. et al. (2025), *Streaming Sortformer* (`arXiv:2507.18446`); von Neumann, T. et al. (2023), *MeetEval* (`arXiv:2307.11394`).
