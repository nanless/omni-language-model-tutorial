# Companion Solutions · Chapter 3 · Speech Front-End Gating: Denoising, Post-AEC Dual-Path Bifurcation, Wake-Word Detection, and Multi-Tier Endpointing

🌐 [简体中文](../exercises/ex03_front-end-enhancement-aec-kws-vad.md) ｜ **English**

> This standalone companion workbook (Volume VII) collects all **12** registered zero-GPU exercises (`E03-01`–`E03-12`) for [Chapter 3 · Speech Front-End Gating: Denoising, Post-AEC Dual-Path Bifurcation, Wake-Word Detection, and Multi-Tier Endpointing](../chapters_en/03_front-end-enhancement-aec-kws-vad.md). It covers acoustic front-end probes, triage cards, Wiener denoising and musical noise, dual-path AEC gating, pre-roll wake buffering, and four-state Schmitt hysteresis VAD. All numbered equations use the dedicated solution namespace `S3-k`.
>
> - **Back to main chapter**: [Chapter 3 · Speech Front-End Gating: Denoising, Post-AEC Dual-Path Bifurcation, Wake-Word Detection, and Multi-Tier Endpointing](../chapters_en/03_front-end-enhancement-aec-kws-vad.md)
> - **Batch verification command**: `python3 scripts/omni_lab.py run <cli_spec_id> --trace` (`E03-03` and `E03-06` also include student fill-in-the-blank checks via `omni_lab.py check <id> --lang en`)

## Core Equations and Exercise Quick Reference

These 12 exercises span all four front-end gates: denoising gain and musical noise, AEC echo suppression and dual-path splitting, pre-roll ring buffering and wake-word operating points, and four-state Schmitt VAD with stuttering-block rescue. We start with the frequency-domain Wiener gain and echo return loss enhancement (ERLE):

$$
G_{\mathrm{Wiener}}(\xi) = \frac{\xi}{1 + \xi}, \qquad
\mathrm{ERLE}_{\mathrm{dB}} = 10\log_{10}\!\left(\frac{P_{\mathrm{echo,in}}}{P_{\mathrm{echo,res}}}\right)
\tag{S3-1}
$$

Here, $\xi = P_s / P_n$ denotes the a priori signal-to-noise power ratio (linear scale), while $P_{\mathrm{echo,in}}$ and $P_{\mathrm{echo,res}}$ denote loudspeaker echo power before AEC and residual echo power after cancellation.

| Exercise | Tier and Type | Core Topic | CLI Replay ID | Student Check |
|---|---|---|---|---|
| [`E03-01`](#e03-01) | `T1` Warm-up · Lab | Orthonormal DCT-II and 39-dim MFCC decorrelation | `E02-03` | — |
| [`E03-02`](#e03-02) | `T1` Warm-up · Lab | Frame RMS energy, autocorrelation pitch, and Mel inversion | `E02-04` | — |
| [`E03-03`](#e03-03) | `T2` Derivation · Budget | AuT 4-stage 2D Conv 16× downsampling and waveform field | `E02-05` | `omni_lab.py check E02-05 --lang en` |
| [`E03-04`](#e03-04) | `T1` Warm-up · Triage | Card C01 (L1): AEC bypass self-barge and 3.4 kHz wall | `E22-01` (`C01`) | — |
| [`E03-05`](#e03-05) | `T2` Derivation · Triage | Card C02 (L2): 1-CB tone collapse and vocoder OLA fix | `E22-02` (`C02`) | — |
| [`E03-06`](#e03-06) | `T2` Derivation · Sim | Stuttering silent-block VAD cutoff and adaptive hangover | `E20-01` | `omni_lab.py check E20-01 --lang en` |
| [`E03-07`](#e03-07) | `T1` Warm-up · Audit | 4-state VAD event-log transitions and monotonic clock check | `V3-E03-07` | — |
| [`E03-08`](#e03-08) | `T2` Derivation · Budget | 300 ms pre-roll ring buffer and onset-clipping defense | `V3-E03-08` | — |
| [`E03-09`](#e03-09) | `T2` Derivation · Lab | Closed-form Wiener gain and spectral-subtraction kurtosis | `V3-E03-09` | — |
| [`E03-10`](#e03-10) | `T3` Lab · FSM | 4-state Schmitt hysteresis VAD and spike rejection | `V3-E03-10` | — |
| [`E03-11`](#e03-11) | `T3` Lab · Sim | Dual-path post-AEC residual split and ERLE < 12 dB alarm | `V3-E03-11` | — |
| [`E03-12`](#e03-12) | `T4` System · Trade-off | KWS dual-threshold FRR and hourly false-accept sweep | `V3-E03-12` | — |

### Chapter-End Thought Exercises ↔ Companion CLI Solutions

| Chapter Prompt | Core Topic in Main Text | Matching CLI Solution | Coverage Note |
|---|---|---|---|
| [`q-e03-01`](../chapters_en/03_front-end-enhancement-aec-kws-vad.md#q-e03-01) | Wiener gain and SNR monotonicity hand check | [`E03-09`](#e03-09) | End notes add $\xi \in \{0, 9\}$ and matching input dB values |
| [`q-e03-02`](../chapters_en/03_front-end-enhancement-aec-kws-vad.md#q-e03-02) | Oversubtraction musical-noise kurtosis vs. decision-directed smoothing | [`E03-09`](#e03-09) | End notes explain the $\beta_{\mathrm{fl}} = 0.02$ floor trade-off |
| [`q-e03-03`](../chapters_en/03_front-end-enhancement-aec-kws-vad.md#q-e03-03) | In-cabin post-AEC A/B dual-path split and wet-mix design | [`E03-11`](#e03-11) | End notes add the A/B split plan and falsification protocol |
| [`q-e03-04`](../chapters_en/03_front-end-enhancement-aec-kws-vad.md#q-e03-04) | 24 h wake false-alarm conversion and 2-ch pre-roll capacity | [`E03-08`](#e03-08), [`E03-12`](#e03-12) | End notes compute 24 h `FA/h` and `1.9 s` dual-channel `KiB` |
| [`q-e03-05`](../chapters_en/03_front-end-enhancement-aec-kws-vad.md#q-e03-05) | `G07` four-state Schmitt FSM vs. single-threshold trace | [`E03-10`](#e03-10) | End notes trace the chapter's 12-frame sequence under both modes |
| [`q-e03-06`](../chapters_en/03_front-end-enhancement-aec-kws-vad.md#q-e03-06) | Three-tier endpoint budget and four-VAD license audit | End notes below | Standalone from CLI; exact math and L08 compliance guidance below |

---

<a id="e03-01"></a>

### E03-01: Orthonormal DCT-II Matrix and 39-Dim MFCC Covariance Decorrelation

- **Type / Difficulty**: Feature transform and numerical verification (`T1` Warm-up)
- **Replay command**: `python3 scripts/omni_lab.py run E02-03 --trace`

**Problem**: Construct a `40 × 40` orthonormal DCT-II matrix on an `80`-frame, `40`-channel Log-Mel vowel spectrogram. Retain the first `13` static cepstral coefficients and stack first and second temporal deltas ($W_\Delta = 2$) to form `39`-dim MFCCs. Verify matrix orthogonality error, MFCC tensor shape, and the change in off-diagonal covariance ratio $\rho_{\mathrm{off}}$.

$$
\rho_{\mathrm{off}}(\boldsymbol{\Sigma}) = \frac{\|\boldsymbol{\Sigma} - \operatorname{diag}(\boldsymbol{\Sigma})\|_F}{\|\boldsymbol{\Sigma}\|_F}
\tag{S3-2}
$$

Here, $\boldsymbol{\Sigma}$ denotes the feature-channel covariance matrix and $\|\cdot\|_F$ denotes the Frobenius norm.

<details><summary>Show reference solution and numerical check</summary>

1. **Orthogonal decorrelation principle**: Because an orthonormal matrix $\mathbf{C}$ satisfies $\mathbf{C}\mathbf{C}^\top = \mathbf{I}_{40}$, the Frobenius norm of the channel covariance matrix is strictly preserved while energy concentrates into low-order cepstral axes, shrinking cross-channel coupling as quantified by Eq. `(S3-2)`.
2. **Numerical verification**: The orthogonality error satisfies $\max|\mathbf{C}\mathbf{C}^\top - \mathbf{I}_{40}| < 10^{-12}$ (at the `float64` machine limit). Stacking static, $\Delta$, and $\Delta^2$ features produces shape `(39, 80)`, while the off-diagonal covariance norm ratio drops from `0.9225` in Log-Mel space to `0.7821` after full DCT-II.

</details>

> **Common pitfall**: Truncating MFCCs at coefficient `13` strips high-quefrency pitch harmonics. That is useful for classical acoustic models and tiny KWS classifiers, but unsuitable as the sole input to neural vocoders or omni audio models.

---

<a id="e03-02"></a>

### E03-02: Frame Energy, Autocorrelation Pitch Tracking, and 40/8-Channel Mel Inversion

- **Type / Difficulty**: Acoustic diagnostic experiment (`T1` Warm-up)
- **Replay command**: `python3 scripts/omni_lab.py run E02-04 --trace`

**Problem**: On a `16 kHz`, `0.815 s` four-vowel voiced signal with $f_0(t) = 150 + 25\sin(2\pi\cdot 1.2 t)\ \mathrm{Hz}$, measure three probes: frame RMS energy ($N_{\mathrm{win}}=400, H=160$), autocorrelation pitch tracking with parabolic interpolation ($N_{\mathrm{win}}=512$), and log-spectral distance (LSD) after `40`-channel versus `8`-channel Mel pseudoinverse plus `16` Griffin-Lim iterations.

<details><summary>Show reference solution and numerical check</summary>

1. **Three-probe measurements**:
    - **Frame energy**: mean frame RMS energy is `-12.56 dB`, with a voiced fraction of `1.0` across the clip.
    - **Pitch tracking**: three-point parabolic refinement breaks the integer lag grid, achieving a mean absolute $f_0$ error of only `0.092 Hz`.
    - **Mel bottleneck**: `40`-channel pseudoinverse reconstruction yields `26.428 dB` LSD. Compressing down to `8` channels flattens formant valleys and degrades LSD to `47.777 dB` (a net `+21.349 dB` penalty).

</details>

> **Common pitfall**: Mel projection is a lossy, irreversible bottleneck. Once an overly narrow filterbank or aggressive denoiser erases formant valleys, no downstream decoder can invent the missing spectral detail.

---

<a id="e03-03"></a>

### E03-03: Qwen3.5-Omni AuT Four-Stage 2D Mel Conv 16× Downsampling and Waveform Field

- **Type / Difficulty**: Multi-stage downsampling derivation (`T2` Derivation)
- **Replay command**: `python3 scripts/omni_lab.py run E02-05 --trace` | **Student check**: `python3 scripts/omni_lab.py check E02-05 --lang en`

**Problem**: A front end feeds `100 Hz` Log-Mel spectrograms (`16 kHz` PCM, $N_{\mathrm{win}}=400, H=160$) into `4` centered 2D convolutions `Conv2D(k=(3,3), s=(2,2), d=(1,1))`. Compute total downsampling stride $S_4$, output frame rate and hop, dual-axis Mel receptive field $(R_{4,t}, R_{4,f})$, raw-waveform receptive field $R_{\mathrm{wav}}$, and overlap between adjacent output tokens.

$$
R_{4,t} = R_{4,f} = 1 + 2(1 + 2 + 4 + 8) = 31, \qquad
R_{\mathrm{wav}} = N_{\mathrm{win}} + (R_{4,t} - 1)\,H
\tag{S3-3}
$$

Here, $N_{\mathrm{win}} = 400$ denotes the initial STFT window length, $H = 160$ denotes the hop size, and $(R_{4,t} - 1)H$ captures the cross-frame span.

<details><summary>Show reference solution and numerical check</summary>

1. **Mel-axis recurrence and waveform conversion**: Four `k=3, s=2` stages have incoming strides `1, 2, 4, 8`, yielding symmetric time and frequency receptive fields per Eq. `(S3-3)`.
2. **Numerical check**:
    - Total stride $S_4 = 2^4 = 16$, output rate $100 / 16 = 6.25\ \mathrm{Hz}$, output hop `160.0 ms` (`2,560` samples).
    - Raw-waveform receptive field: $R_{\mathrm{wav}} = 400 + 30 \times 160 = 5{,}200$ samples, or `325.0 ms`.
    - Adjacent token overlap: $325.0 - 160.0 = 165.0\ \mathrm{ms}$.

</details>

> **Common pitfall**: Converting a Mel receptive field to waveform samples via $R_{\mathrm{mel}} \cdot H = 4{,}960$ drops the `15 ms` excess ($N_{\mathrm{win}} - H = 240$ samples) of the first analysis window.

---

<a id="e03-04"></a>

### E03-04: Triage Card C01 (L1 Physical Capture First) · AEC Bypass Self-Barge and 3.4 kHz Fricative Wall

- **Type / Difficulty**: Incident triage arithmetic (`T1` Warm-up)
- **Replay command**: `python3 scripts/omni_lab.py run C01 --trace` (runs triage card `C01` jointly; individual sub-problems run via `omni_lab.py run E22-01 --trace` and `E22-02 --trace`)

**Problem**: (1) With downlink playback reference power $P_{\mathrm{ref}} = 1.0$ (`0 dB`) and uplink VAD energy threshold $\theta_{\mathrm{vad}} = 0.05$ (`-13 dB`), compare residual echo power $P_{\mathrm{echo}}$ and false-barge status between healthy AEC (`ERLE = 24 dB`) and browser bypass (`ERLE = 3 dB`). (2) On `24 kHz` test speech containing `400 / 1,200 Hz` vowel peaks and `5,200 / 6,400 Hz` unvoiced fricative peaks, compute `[4.0, 7.5] kHz` fricative energy retention $\eta_{\mathrm{fric}}$ across WebRTC (`24 kHz`), Bluetooth mSBC (`16 kHz`), and Bluetooth HFP/PSTN (`3.4 kHz` effective bandwidth). When both defects co-occur with `65%` self-barge, which layer must triage lock onto first?

<details><summary>Show reference solution and numerical check</summary>

1. **Residual echo power under AEC bypass**: Solving Eq. `(S3-1)` gives $P_{\mathrm{echo}} = P_{\mathrm{ref}} \cdot 10^{-\mathrm{ERLE}/10}$:
    - **Healthy AEC (`24 dB`)**: $P_{\mathrm{echo}} = 10^{-2.4} \approx 0.003981 < 0.05$ (`healthy_triggers_vad = False`), zero false barge-in.
    - **AEC bypass (`3 dB`)**: $P_{\mathrm{echo}} = 10^{-0.3} \approx 0.501187 > 0.05$ (`bypass_triggers_vad = True`), exceeding the gate by over `10×` and triggering constant self-interruption.
2. **Transport-link `3.4 kHz` fricative energy wall**:

| Transport Link | Effective Upper Cutoff | `4.0–7.5 kHz` Fricative Retention | Perceptual and ASR Impact |
|---|---|---|---|
| WebRTC fullband (`24 kHz`) | `12.0 kHz` | `1.0000` (`100.00%`) | Unvoiced fricatives fully intact |
| Bluetooth mSBC (`16 kHz`) | `7.0–8.0 kHz` | `0.9994` (`99.94%`) | High-frequency fricatives preserved |
| HFP / PSTN (`8 kHz`) | `3.4 kHz` | `0.0000` (`0.00%`) | `/s, f, sh/` energy completely zeroed |

3. **Joint attribution**: Because the `3.4 kHz` low-pass ceiling sits below the `4.0 kHz` fricative floor, unvoiced fricatives vanish before entering any encoder (`HFP_OR_PSTN_NARROWBAND`). Under L1-capture-first triage, primary attribution locks immediately onto `L1_ACOUSTIC_CLIENT / AEC_REFERENCE_BYPASS`.

</details>

> **Common pitfall**: When production suffers simultaneous self-barge and missing unvoiced fricatives, inspect client AEC loopback wiring and Bluetooth/telephony link bandwidth before tuning backend VAD or dialogue thresholds.

---

<a id="e03-05"></a>

### E03-05: Triage Card C02 (L2 Codec and Vocoder) · 1-Codebook Tone Collapse and Chunk-Edge Click OLA Fix

- **Type / Difficulty**: L2 acoustic front-end triage (`T2` Derivation)
- **Replay command**: `python3 scripts/omni_lab.py run C02 --trace` (runs triage card `C02` jointly; individual sub-problems run via `omni_lab.py run E22-03 --trace` and `E22-04 --trace`)

**Problem**: (1) On Mandarin four-tone pitch trajectories, compare reconstructed $f_0$ RMSE in `cents` and collapse ratio between an ultra-low-bitrate single semantic codebook (1-CB) and decoupled acoustic residual quantization (Split-RVQ). (2) At streaming vocoder chunk boundaries (naive hard-splice jump `1.70`), compare boundary click power (`dB`) under hard splicing versus excess step power (`dB`) and jump reduction under complementary Hann overlap-add (OLA), and assign the L2 fault codes.

<details><summary>Show reference solution and numerical check</summary>

1. **Mandarin four-tone $f_0$ cent collapse (`CODEC_TONAL_F0_COLLAPSE`)**: Pitch error in cents is $1{,}200\log_2(\hat{f}_0 / f_0)$. A single semantic codebook preserves coarse phonetic identity while discarding continuous pitch contours, causing a severe RMSE of **`357.96 cents`** (over three semitones, collapsing lexical tone). Switching to Split-RVQ retains shallow acoustic residuals and cuts RMSE to **`21.31 cents`**, a **`16.8×`** error reduction.
2. **Streaming chunk-edge clicks and complementary Hann OLA (`VOCODER_CHUNK_BOUNDARY_CLICK`)**:

| Streaming Vocoder Splicing Mode | Boundary Step / Click Metric | Perceptual and Engineering Verdict |
|---|---|---|
| Naive hard-splice | Boundary jump `1.70`, click power **`+4.61 dB`** | Periodic metallic clicks; unshippable |
| Complementary Hann OLA | Max single step `0.04697`, excess step **`-54.04 dB`** | Jump cut **`36.19×`**; seamless edges |

3. **L2 attribution**: Both defects map to `L2_FRONTEND_CODEC_VOCODER` (`CODEC_TONAL_F0_COLLAPSE` and `VOCODER_CHUNK_BOUNDARY_CLICK`) and must be resolved directly at the codec and chunk-synthesis layer.

</details>

> **Common pitfall**: Even when individual vocoder chunks sound pristine in isolation, raw hard splicing introduces phase jumps that emit `+4.61 dB` boundary clicks every frame, and tonal languages cannot rely on a single semantic codebook alone for pitch reconstruction.

---

<a id="e03-06"></a>

### E03-06: Stuttering Silent-Block VAD Premature Cutoff and Adaptive Hangover Rescue

- **Type / Difficulty**: Probability derivation and Monte Carlo check (`T2` Derivation)
- **Replay command**: `python3 scripts/omni_lab.py run E20-01 --trace` | **Student check**: `python3 scripts/omni_lab.py check E20-01 --lang en`

**Problem**: Suppose `200` mid-utterance stuttering silent blocks follow a log-normal distribution $\ln T_{\mathrm{block}} \sim \mathcal{N}(6.75, 0.45^2)$ in milliseconds (median ~`854 ms`). Compute theoretical cutoff probabilities at fixed `600 ms` and `1,800 ms` thresholds. Then apply dynamic hangover with $T_{\mathrm{base}} = 600\ \mathrm{ms}$, $\Delta T_{\max} = 1{,}400\ \mathrm{ms}$, and $\alpha_{\mathrm{sed}} = 0.5$ to check simulated cutoff rates and hangover durations for mid-utterance blocks ($p_{\mathrm{cont}} \in [0.68, 0.96], s_{\mathrm{disf}} \in [0.55, 0.95]$) versus fluent turn ends ($p_{\mathrm{cont}} = 0.05, s_{\mathrm{disf}} = 0$).

$$
P(T_{\mathrm{block}} > \theta_{\mathrm{blk}}) = \frac{1}{2}\operatorname{erfc}\!\left(\frac{\ln\theta_{\mathrm{blk}} - \mu}{\sigma\sqrt{2}}\right), \qquad
T_{\mathrm{hang}} = T_{\mathrm{base}} + \Delta T_{\max}\!\left(p_{\mathrm{cont}} + \alpha_{\mathrm{sed}}\,s_{\mathrm{disf}}\right)
\tag{S3-4}
$$

Here, $\theta_{\mathrm{blk}}$ denotes the silent-block cutoff threshold, $\mu = 6.75$ and $\sigma = 0.45$ denote the log-duration parameters, $p_{\mathrm{cont}}$ denotes semantic continuation probability, and $s_{\mathrm{disf}}$ denotes the disfluency-block score (with the total hangover capped at $T_{\mathrm{base}} + \Delta T_{\max}$).

<details><summary>Show reference solution and numerical check</summary>

1. **Log-normal tail probability and adaptive hangover evaluation**: Substitute the fixed thresholds and dynamic hangover parameters into Eq. `(S3-4)`.
2. **Exact numerical check**:
    - **Theoretical tail cutoff**: `78.37%` at `600 ms`, `10.5358%` at `1,500 ms`, and `4.88%` once relaxed to `1,800 ms`.
    - **200-trial simulation**: fixed `600 ms` prematurely cuts `75.0%` (`150/200`), and fixed `1,500 ms` cuts `10.0%`. Adaptive hangover averages `1,989.18 ms` during disfluency, lowering cutoffs to `4.5%` (`9/200`) and rescuing `94.0%` of premature barge-ins while keeping fluent turn-end hangover at just $600 + 1{,}400 \times 0.05 = 670.0\ \mathrm{ms}$.

</details>

> **Common pitfall**: Globally extending a fixed VAD silence timer slows down every normal turn. Modulating hangover jointly with acoustic disfluency cues and semantic continuation rescues stuttered pauses without sacrificing conversational snappiness.

---

<a id="e03-07"></a>

### E03-07: Four-State VAD Event-Log Transition Contract and Monotonic Timestamp Audit

- **Type / Difficulty**: State-machine contract audit (`T1` Warm-up)
- **Replay command**: `python3 scripts/omni_lab.py run V3-E03-07 --trace`

**Problem**: A four-state acoustic VAD defines states `{SILENCE, MAYBE_SPEECH, SPEECH, HANGOVER}` with legal edges `SILENCE -> {SILENCE, MAYBE_SPEECH}`, `MAYBE_SPEECH -> {MAYBE_SPEECH, SPEECH, SILENCE}`, `SPEECH -> {SPEECH, HANGOVER}`, and `HANGOVER -> {HANGOVER, SPEECH, SILENCE}`, plus strictly increasing timestamps. Audit the valid trace `[(0,SILENCE),(20,MAYBE_SPEECH),(40,SPEECH),(60,HANGOVER),(80,SILENCE)]` and malformed trace `[(0,SILENCE),(20,SPEECH),(40,SILENCE),(30,MAYBE_SPEECH)]` for illegal transitions and timestamp regressions.

<details><summary>Show reference solution and numerical check</summary>

1. **Valid trace audit**: All `4` consecutive edges belong to the allowed transition graph and timestamps satisfy `0 < 20 < 40 < 60 < 80`, giving `0` illegal edges and `0` non-monotonic timestamps.
2. **Malformed trace audit**:
    - `(0, SILENCE) -> (20, SPEECH)`: bypasses onset confirmation `MAYBE_SPEECH` (`+1` illegal edge).
    - `(20, SPEECH) -> (40, SILENCE)`: bypasses trailing `HANGOVER` (`+1` illegal edge).
    - `(40, SILENCE) -> (30, MAYBE_SPEECH)`: transition is legal, but timestamp `30 <= 40` moves backward (`+1` non-monotonic clock violation).
   Total violations: `2` illegal edges and `1` timestamp regression; the auditor rejects the stream.

</details>

> **Common pitfall**: Multi-threaded audio callbacks routinely emit out-of-order timestamps or state skips under jitter. Guard the VAD event bus with a monotonic clock assertion and strict transition table before shipping.

---

<a id="e03-08"></a>

### E03-08: Pre-Roll Ring Buffer (`300 ms @ 16 kHz`) and First-Syllable Clipping Defense

- **Type / Difficulty**: Real-time memory and energy accounting (`T2` Derivation)
- **Replay command**: `python3 scripts/omni_lab.py run V3-E03-08 --trace`

**Problem**: A front end runs at `16 kHz` with `20 ms` frame hop and reserves a `300 ms` pre-roll ring buffer to cover `120 ms` of onset confirmation lag. Compute the ring buffer capacity in samples and frames. Then, on a `420 ms` synthetic utterance comprising a `[0, 120 ms]` plosive burst (amplitude `0.45`, `600 Hz`) followed by a `[120, 420 ms]` vowel (amplitude `0.70`, `240 Hz`), compute the onset energy percentage lost if pre-roll is disabled.

$$
\eta_{\mathrm{loss}} = \frac{0.45^2 \times 0.12}{0.45^2 \times 0.12 + 0.70^2 \times 0.30} \times 100\% = \frac{0.0243}{0.1713} \times 100\% \approx 14.1856\%
\tag{S3-5}
$$

Here, the numerator represents the `[0, 120 ms]` plosive onset energy proxy and the denominator represents total `420 ms` utterance energy.

<details><summary>Show reference solution and numerical check</summary>

1. **Ring-buffer capacity**:
    - Samples: $N_{\mathrm{pre}} = 16{,}000 \times 0.300 = 4{,}800$ samples (`9,600 B = 9.375 KiB` for `16-bit` mono).
    - Frames: $4{,}800 / 320 = 15$ frames at `20 ms` hop.
2. **Onset energy loss derivation**: Both sinusoids span integer cycles, so segment energy scales with $A^2 \cdot T$, giving the loss fraction in Eq. `(S3-5)`. Enabling the `300 ms` pre-roll preserves `100.0%` of the onset, while disabling it clips `14.1856%` of utterance energy.

</details>

> **Common pitfall**: Feed the pre-roll ring buffer from the clean post-AEC Path A passthrough rather than the aggressively denoised Path B, so wake handoff preserves unvoiced onset consonants and acoustic context for downstream encoders.

---

<a id="e03-09"></a>

### E03-09: Closed-Form Wiener Gain and Spectral-Subtraction Musical-Noise Kurtosis

- **Type / Difficulty**: Statistical signal derivation and lab (`T2` Derivation)
- **Replay command**: `python3 scripts/omni_lab.py run V3-E03-09 --trace`

**Problem**: Using Eq. `(S3-1)`, compute exact Wiener gains at a priori SNR $\xi \in \{3, 1, 0.25\}$. Then run `g06_spectral_wiener_se.py` to compare oversubtraction spectral subtraction ($\alpha_{\mathrm{os}} = 3.0, \beta_{\mathrm{fl}} = 0$) against decision-directed Wiener filtering in noise-only residual spectral kurtosis and enhanced speech SNR.

<details><summary>Show reference solution and numerical check</summary>

1. **Closed-form gains**:
    - $\xi = 3$ (`+4.77 dB`): $G = 3 / (1 + 3) = 0.75$.
    - $\xi = 1$ (`0 dB`): $G = 1 / (1 + 1) = 0.50$ (equal signal and noise power warrants a mild `6 dB` attenuation rather than destructive zeroing).
    - $\xi = 0.25$ (`-6.02 dB`): $G = 0.25 / 1.25 = 0.20$.
2. **Musical-noise kurtosis check**: Aggressive spectral subtraction clamps most random noise bins to zero while leaving isolated spikes that sound like metallic water droplets, pushing noise-only spectral kurtosis to `150.3582`. Decision-directed Wiener smoothing recursively tracks a priori SNR, cutting residual kurtosis to `55.1608` while reaching `18.7574 dB` output speech SNR.

</details>

> **Common pitfall**: Cranking up the oversubtraction factor with a zero spectral floor makes silent gaps look dark on a spectrogram, but it creates sharp isolated peaks that induce musical noise and shift ASR feature statistics.

---

<a id="e03-10"></a>

### E03-10: Four-State Schmitt Hysteresis VAD and Single-Frame Glitch Rejection

- **Type / Difficulty**: FSM hand trace and kernel check (`T3` Lab)
- **Replay command**: `python3 scripts/omni_lab.py run V3-E03-10 --trace`

**Problem**: Given the 12-frame speech probability trace `[0.1, 0.2, 0.7, 0.8, 0.9, 0.4, 0.7, 0.8, 0.2, 0.1, 0.1, 0.1]` with dual thresholds $\theta_{\mathrm{on}} = 0.6, \theta_{\mathrm{off}} = 0.3$, minimum speech `2` frames, minimum silence `3` frames, and `pad_frames = 0`, trace the emitted segment bounds frame by frame. Also verify spike rejection and pause bridging on the `32`-frame standard demo in `g07_vad_schmitt_fsm.py`.

<details><summary>Show reference solution and numerical check</summary>

1. **12-frame state trace**:
    - `t = 0, 1` (`0.1, 0.2 < 0.6`): remain in `SILENCE`.
    - `t = 2` (`0.7 >= 0.6`): enter `MAYBE_SPEECH` (count `1`, candidate start `2`).
    - `t = 3` (`0.8 >= 0.6`): reach `2` consecutive frames and promote to `SPEECH`; `t = 4` (`0.9`) stays in `SPEECH`.
    - `t = 5` (`0.4`): sits in the deadband `[0.3, 0.6)`, still above $\theta_{\mathrm{off}} = 0.3$, so `SPEECH` continues uninterrupted.
    - `t = 6, 7` (`0.7, 0.8`): remain in `SPEECH`.
    - `t = 8, 9, 10` (`0.2, 0.1, 0.1 < 0.3`): three consecutive frames below $\theta_{\mathrm{off}}$ complete `HANGOVER` and return to `SILENCE`, emitting one clean half-open span `[2, 8]` (`worked_12frame_segment_count = 1`).
2. **32-frame standard demo**: Emits raw speech segment `[8, 22]`, rejects the isolated single-frame spike (`demo_spike_rejected = True`), and bridges the brief mid-utterance dip (`demo_pause_bridged = True`).

</details>

> **Common pitfall**: A single-threshold VAD fractures one utterance into fragments whenever probabilities jitter around the cutoff. Both the hysteresis deadband $[\theta_{\mathrm{off}}, \theta_{\mathrm{on}})$ and onset/hangover frame counters are essential.

---

<a id="e03-11"></a>

### E03-11: Post-AEC Dual-Path Residual Split and `ERLE < 12 dB` Gate Alarm

- **Type / Difficulty**: Mechanism simulation and routing policy (`T3` Lab)
- **Replay command**: `python3 scripts/omni_lab.py run V3-E03-11 --trace`

**Problem**: Set the AEC health alarm at `ERLE < 12.0 dB`. Across three conditions—converged room (`-18.5 dB` residual echo relative to `0 dB` input), unfrozen double-talk (`-7.2 dB`), and SRO unlock (`-4.0 dB`)—compute each scenario's ERLE, alarm flag, routing branch, and proxy Wiener residual gain using $\xi_{\mathrm{proxy}} = 10^{(\mathrm{ERLE}-12)/10}$.

<details><summary>Show reference solution and numerical check</summary>

| Acoustic Scenario | ERLE (`dB`) | Alarm Status | Routing Decision | Proxy Wiener Gain |
|---|---|---|---|---|
| Converged room (`converged_room`) | `18.5` | Clear (`False`) | `wiener_residual_suppressor` | `0.8171` |
| Unfrozen double-talk (`double_talk_unfrozen`) | `7.2` | Triggered (`True`) | `conservative_doubletalk_gate` | `0.2488` |
| SRO unlock (`sro_unlocked`) | `4.0` | Triggered (`True`) | `conservative_doubletalk_gate` | `0.1368` |

Evaluating Eq. `(S3-1)` on $\xi_{\mathrm{proxy}}$ gives $\xi = 10^{0.65} \approx 4.4668 \Rightarrow G = 0.8171$ at `18.5 dB`, $\xi = 10^{-0.48} \approx 0.3311 \Rightarrow G = 0.2488$ at `7.2 dB`, and $\xi = 10^{-0.8} \approx 0.1585 \Rightarrow G = 0.1368$ at `4.0 dB`. Two of the three scenarios fire the echo-gate alarm and switch to the conservative double-talk branch.

</details>

> **Common pitfall**: Once ERLE falls below `12 dB`, linear AEC has lost lock; letting standard Path B VAD pass frames unhindered triggers runaway self-barge. Switch to conservative gating while keeping Path A safe from heavy distortion.

---

<a id="e03-12"></a>

### E03-12: Wake-Word Dual-Threshold False Rejection Rate (FRR) and Hourly False-Accept Sweep

- **Type / Difficulty**: ROC operating-point trade-off (`T4` System)
- **Replay command**: `python3 scripts/omni_lab.py run V3-E03-12 --trace`

**Problem**: On a `2.0 h` wake-word evaluation set, `10` positive utterances score `[0.48, 0.62, 0.71, 0.78, 0.84, 0.88, 0.91, 0.94, 0.96, 0.98]` and `10` hard negative candidates score `[0.05, 0.12, 0.18, 0.25, 0.31, 0.42, 0.55, 0.68, 0.74, 0.82]`. Sweep thresholds $\theta \in \{0.40, 0.65, 0.85\}$ to compute `FRR`, false-accept count, and false accepts per hour (`FA/h`), verifying the monotonic trade-off law.

$$
\mathrm{FRR}(\theta) = \frac{1}{N_{+}}\sum_{i=1}^{N_{+}} \mathbb{I}(s_i^{+} < \theta), \qquad
\mathrm{FA/h}(\theta) = \frac{1}{T_{\mathrm{hr}}}\sum_{j=1}^{N_{-}} \mathbb{I}(s_j^{-} \ge \theta)
\tag{S3-6}
$$

Here, $s_i^{+}$ and $s_j^{-}$ denote positive and negative event scores, $N_{+} = 10$ is the positive count, $T_{\mathrm{hr}} = 2.0\ \mathrm{h}$ is evaluation duration, and $\mathbb{I}(\cdot)$ is the indicator function.

<details><summary>Show reference solution and numerical check</summary>

1. **Event-level metric evaluation**: Apply Eq. `(S3-6)` across all three thresholds to count missed positives and false accepts.
2. **Three-point sweep results**:

| Threshold $\theta$ | Missed Positives | Miss Rate (`FRR`) | False Accepts (`FA`) | Hourly Rate (`FA/h`) |
|---|---|---|---|---|
| `0.40` | `0 / 10` | `0.0` | `5` | `2.5` |
| `0.65` | `2 / 10` | `0.2` | `3` | `1.5` |
| `0.85` | `5 / 10` | `0.5` | `0` | `0.0` |

As $\theta$ increases, `FRR` rises monotonically (`0.0 <= 0.2 <= 0.5`) while `FA/h` falls monotonically (`2.5 >= 1.5 >= 0.0`). Production systems resolve this tension with a two-stage cascade: a low-threshold edge spotter (e.g., `0.40`) preserves recall, and a high-threshold cloud verifier crushes `FA/h`.

</details>

> **Common pitfall**: Never score always-on wake-word engines with frame accuracy—over `99.9%` negative frames mask severe false-trigger rates. Always choose operating points on an event-level `FRR @ FA/h` curve.

---

## Chapter-End Thought-Exercise Notes

This section covers extended-parameter and standalone chapter-end prompts from [Chapter 3 Exercises](../chapters_en/03_front-end-enhancement-aec-kws-vad.md#q-e03-01).

- **[`q-e03-01`](../chapters_en/03_front-end-enhancement-aec-kws-vad.md#q-e03-01) and [`q-e03-02`](../chapters_en/03_front-end-enhancement-aec-kws-vad.md#q-e03-02) (Full Five-Point Wiener Table and Spectral Floor Trade-Off)**:
  <details><summary>Show supplementary notes and arithmetic</summary>

  1. **Five-point Wiener gain table**: $\xi = 0 \Rightarrow G = 0.00$; $\xi = 0.25$ (`-6.02 dB`) $\Rightarrow G = 0.20$; $\xi = 1$ (`0.00 dB`) $\Rightarrow G = 0.50$; $\xi = 3$ (`+4.77 dB`) $\Rightarrow G = 0.75$; $\xi = 9$ (`+9.54 dB`) $\Rightarrow G = 0.90$. At $\xi = 1$, signal and noise carry equal energy; MSE-optimal attenuation scales amplitude to `0.5`, whereas hard zeroing wipes out just as much speech as noise.
  2. **Spectral floor $\beta_{\mathrm{fl}} = 0.02$ trade-off**: Raising $\beta_{\mathrm{fl}}$ leaves a gentle residual noise cushion so noise bins are not zeroed except at isolated spikes. That markedly lowers residual kurtosis and suppresses metallic droplets at the modest cost of slightly less absolute noise suppression.

  </details>

- **[`q-e03-03`](../chapters_en/03_front-end-enhancement-aec-kws-vad.md#q-e03-03) (In-Cabin Post-AEC A/B Dual-Path Split and Falsification Experiment)**:
  <details><summary>Show supplementary notes</summary>

  Split the AEC output into two dedicated feeds: **Path A (semantic and omni branch)** stays clean passthrough or ultra-light wet mix ($\eta_{\mathrm{wet}} = 0$, or DeepFilterNet3 capped at `atten_lim_db = 6–12 dB`) feeding ASR and siren sensing; **Path B (gating branch)** applies heavy denoising exclusively for far-field KWS and VAD. To falsify the claim that single-path heavy denoising is lossless, run identical in-cabin recordings containing both sirens and speech through Path A versus Path B and compare siren recall and ASR WER. Any drop in siren recall or rise in unvoiced-consonant WER immediately falsifies the single-path claim.

  </details>

- **[`q-e03-04`](../chapters_en/03_front-end-enhancement-aec-kws-vad.md#q-e03-04) (`24 h` False-Alarm Rate and `1.9 s` Dual-Channel Pre-Roll Capacity)**:
  <details><summary>Show supplementary notes and arithmetic</summary>

  1. **Hourly false-accept ceiling**: At most `2` false triggers in `24` hours corresponds to $\mathrm{FA/h} \le 2 / 24 \approx 0.0833\ \mathrm{FA/h}$.
  2. **Exact ring-buffer capacity**: Covering a `1.2 s` wake phrase, `0.20 s` confirmation lag, and `0.5 s` pre-roll yields $T_{\mathrm{buf}} = 1.90\ \mathrm{s}$ (counting only the `0.5 s` pure pre-roll gives `15.625 KiB` mono / `31.250 KiB` dual-channel). At `16 kHz × 2 B/sample = 32,000 B/s`, the full `1.90 s` window requires `60,800 B = 59.375 KiB` mono and `121,600 B = 118.750 KiB` dual-channel. Always buffer Path A so connected-speech onset consonants and ambient cues survive handoff.

  </details>

- **[`q-e03-05`](../chapters_en/03_front-end-enhancement-aec-kws-vad.md#q-e03-05) (`G07` Dual-Mode Frame-by-Frame Trace on the Chapter's 12-Frame Sequence)**:
  <details><summary>Show supplementary notes and arithmetic</summary>

  Tracing `[0.10, 0.72, 0.12, 0.65, 0.78, 0.42, 0.20, 0.68, 0.55, 0.15, 0.10, 0.08]` under both modes gives:

  1. **Four-state Schmitt hysteresis** ($\theta_{\mathrm{on}}=0.50, \theta_{\mathrm{off}}=0.35, N_{\mathrm{sp}}=2, N_{\mathrm{sil}}=2, N_{\mathrm{pad}}=1$): the single-frame spike `0.72` at `t=1` drops at `t=2` and is rejected; `t=3, 4` confirm `SPEECH`; `t=5` sits in the deadband and holds; `t=6` (`0.20`) dips for only `1` frame into `HANGOVER` before `t=7` bridges it back; `t=9, 10` drop below `0.35` consecutively to close raw span `[3, 9]`, which expands with `1`-frame padding to a single segment **`[(2, 10)]`**.

  2. **Single-threshold mode** ($\theta_{\mathrm{on}}=\theta_{\mathrm{off}}=0.50, N_{\mathrm{sp}}=1, N_{\mathrm{sil}}=1, N_{\mathrm{pad}}=0$): falsely fires on the `t=1` spike and splits the utterance across `t=5, 6`, fragmenting the trace into **`3`** segments: **`[(1, 2), (3, 5), (7, 9)]`**.

  </details>

- **[`q-e03-06`](../chapters_en/03_front-end-enhancement-aec-kws-vad.md#q-e03-06) (Three-Tier Endpoint Latency Budget and Four-VAD Compliance Audit)**:
  <details><summary>Show supplementary notes and arithmetic</summary>

  1. **Dynamic hangover via Eq. `(3-11)`**: With $p_{\mathrm{eou}} = 0.4\,p_{\mathrm{turn}}^{\mathrm{ac}} + 0.6\,p_{\mathrm{turn}}^{\mathrm{sem}}$ and $T_{\mathrm{hang,dyn}} = 160 + (1 - p_{\mathrm{eou}})\times(1{,}400 - 160)$:
     - **Crisp command** (`0.90, 0.95`): $p_{\mathrm{eou}} = 0.36 + 0.57 = 0.93 \Rightarrow T_{\mathrm{hang,dyn}} = 160 + 0.07\times 1{,}240 = \mathbf{246.8\ \mathrm{ms}}$.
     - **Hesitant pause** (`0.25, 0.10`): $p_{\mathrm{eou}} = 0.10 + 0.06 = 0.16 \Rightarrow T_{\mathrm{hang,dyn}} = 160 + 0.84\times 1{,}240 = \mathbf{1{,}201.6\ \mathrm{ms}}$.

  2. **Commercial open-source selection and compliance**: Prefer **Silero-VAD** (`MIT`) or **FSMN-VAD** (FunASR `MIT`) as permissive general-purpose baselines, and **FireRedVAD** (`Apache-2.0`, supporting three-class mVAD) when in-cabin singing interferes with speech. **Do not deploy TEN-VAD as plain Apache-2.0**—its `L08` non-OSI addendum restricts edge/terminal device deployment and prohibits competing with Agora, requiring independent legal sign-off before commercial use.

  </details>
