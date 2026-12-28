# Chapter 3 · Speech Front-End Gating: Denoising, Post-AEC Dual-Path Bifurcation, Wake-Word Detection, and Multi-Tier Endpointing

🌐 [简体中文](../chapters/03_front-end-enhancement-aec-kws-vad.md) ｜ **English**

> **Reading Pace**: 40–50 min close reading from scratch; ~18 min fast track for engineers familiar with audio front-ends or ASR.
>
> **Skip-to-Audio-Delta (for LLM Engineers)**: Engineers moving straight from text LLMs often assume you can feed raw mic audio directly into an encoder. This chapter dissects four indispensable front-end gates. First, **classical denoising and musical noise** (§3.1) show why heavy oversubtraction drives noise-only kurtosis up to `150.36` and creates water-droplet artifacts. Second, **post-AEC dual-path bifurcation** (§3.2) explains why single-path denoising causes `SE-ASR Mismatch` and deafens omni models to sirens, alongside DeepFilterNet and neural AEC. Third, **keyword spotting and the `0.5 s` pre-roll handoff** (§3.3) fix one-shot command clipping with a `15.63 KiB` ring buffer. Fourth, **multi-tier acoustic VAD, the four-state Schmitt FSM, and semantic endpointing** (§3.4) show why energy thresholds fail on keyboards and how three-tier defense feeds full-duplex dialogue.
>
> **Prerequisites and Hands-On Entry**: [Chapter 2](02_audio-io-physics-classical-features.md) already covered audio containers, capture-playback clock drift (SRO) compensation, STFT, and log-Mel spectrograms. Starting directly from clean aligned time–frequency frames, we focus completely on the four gates standing ahead of the encoder. Run offline pure-NumPy kernels [`codes/kernels/g06_spectral_wiener_se.py`](../codes/kernels/g06_spectral_wiener_se.py) and [`codes/kernels/g07_vad_schmitt_fsm.py`](../codes/kernels/g07_vad_schmitt_fsm.py), audition `.venv/bin/python scripts/omni_lab.py toy 07`, and adjust live endpoint budgets in [§3.4](#sec-3-4-4). Multi-speaker separation and target-speaker extraction backbones (`MossFormer2`, `TF-GridNet`) reside in [Vol.1 Ch.9](09_speaker-diarization-tse-avsr.md); full-duplex dual-stream barge-in and rollback reside in Vol.3 Ch.18.

Clean studio speech is a laboratory fiction. Microphones in real meeting rooms, living rooms, and cars simultaneously capture steady HVAC hum, room reverberation, loudspeaker echo, keystrokes, and background chatter. Without front-end gating, a large language model burns GPU attention on tens of minutes of silence per hour and mistakes its own loudspeaker playback for new user commands, looping endlessly into self-interruption. Yet aggressive, indiscriminate denoising strips away every non-speech cue—leaving an omni-modal model deaf to smoke alarms, shattering glass, and soft sighs. This chapter follows the physical signal chain through denoising, post-AEC dual-path bifurcation, wake-word pre-roll buffering, and multi-tier endpointing to balance both sides cleanly.

### Chapter Core Symbol Quick Reference

| Symbol | Meaning and Engineering Role | Typical Range / Unit |
|---|---|---|
| $Y[k,\ell], S[k,\ell], D[k,\ell]$ | Complex STFT spectra of noisy speech, clean target speech, and additive noise | Bin $k$, frame $\ell$ |
| $\lambda_s[k,\ell], \lambda_d[k,\ell]$ | Estimated target-speech and background-noise power spectral densities | Non-negative linear power |
| $\gamma[k,\ell], \xi[k,\ell], G[k,\ell]$ | A posteriori SNR, a priori SNR, and real/complex time–frequency gain | $G \in [0, 1]$, dimensionless |
| $\alpha_{\mathrm{os}}, \beta_{\mathrm{fl}}, \alpha_{\mathrm{dd}}$ | Spectral oversubtraction factor, spectral floor, and decision-directed smoothing | $\alpha_{\mathrm{os}} \ge 1$, $\alpha_{\mathrm{dd}} \approx 0.92$ |
| $X_{\mathrm{far}}[k,\ell], \hat{E}[k,\ell], \eta_{\mathrm{wet}}$ | Far-end loudspeaker reference spectrum, estimated echo, and wet-mix ratio | $\eta_{\mathrm{wet}} \in [0, 1]$ |
| $\mathrm{FAR}, \mathrm{FRR}, \mathrm{FA/h}$ | Wake-word false-alarm rate, false-reject rate, and false alarms per hour | Production target $\le 0.1\ \mathrm{FA/h}$ |
| $p_t, \theta_{\mathrm{on}}, \theta_{\mathrm{off}}$ | Frame speech posterior probability, Schmitt onset threshold, and release threshold | $0 \le \theta_{\mathrm{off}} < \theta_{\mathrm{on}} \le 1$ |

![Figure 3-SVG-1: Speech front-end gating pipeline and post-AEC dual-path bifurcation contract](../figures_en/svg/svg_v3_v1_02_front_gate_aec_bifurcation.svg)

*Figure 3-SVG-1 maps all four front-end gates: audio exits capture and SRO alignment, passes reference-aligned linear plus neural AEC to strip self-echo, and immediately bifurcates into Path A (dry or lightly mixed for encoders to preserve scene cues and crisp consonants) and Path B (heavily denoised strictly for KWS and acoustic VAD).*

---

<a name="sec-3-1"></a>

## 3.1 Acoustic Denoising Foundations: Spectral Subtraction, Wiener Filtering, and Musical Noise Diagnostics

Before tackling neural speech enhancement, we need the two foundational rules of time–frequency gain denoising: power spectral subtraction and minimum mean-square error (MMSE) Wiener filtering. Both still serve as ultra-low-power first-stage denoisers on Bluetooth DSPs, and both expose a universal physical trade-off: any amplitude suppression built on finite noise estimates balances **residual noise variance** against **speech distortion**.

<a name="sec-3-1-1"></a>

### 3.1.1 Short-Time Additive Observation Model and the Noisy-Phase Assumption

Under an anechoic single-microphone model, noisy speech is $y[n] = s[n] + d[n]$, where target speech $s[n]$ and noise $d[n]$ are zero-mean and statistically independent. Applying Chapter 2's linear periodic-Hann STFT maps time-domain addition into complex addition at every time–frequency cell $[k, \ell]$:

$$
Y[k,\ell] = S[k,\ell] + D[k,\ell] = \lvert Y[k,\ell] \rvert e^{\mathrm{j}\phi_Y[k,\ell]}
\tag{3-1}
$$

> **Symbol quick guide**: $k \in \{0,\dots,N_{\mathrm{fft}}/2\}$ is the one-sided FFT bin index and $\ell$ is the frame index; $Y[k,\ell], S[k,\ell], D[k,\ell] \in \mathbb{C}$ are the noisy, clean, and noise complex spectra; $\lvert Y[k,\ell] \rvert$ and $\phi_Y[k,\ell]$ are observed magnitude and phase.

Classical single-channel denoisers rely on one key approximation: **estimate only the clean magnitude $\lvert \hat{S}[k,\ell] \rvert$ and reuse the noisy phase $\phi_Y[k,\ell]$ during ISTFT**, i.e., $\hat{S}[k,\ell] = G[k,\ell]\,Y[k,\ell]$. Above `+6 dB` SNR, human ears tolerate mild phase perturbations well. Below `0 dB`, however, noise vectors pull $\phi_Y[k,\ell]$ far off target; even an oracle non-negative real gain $G[k,\ell]$ leaves rough, hoarse distortion—the exact physical motivation behind complex deep filtering in `DeepFilterNet` (§3.2).

<a name="sec-3-1-2"></a>

### 3.1.2 Generalized Power Spectral Subtraction and the Physics of Musical Noise

When speech and noise are independent, cross terms vanish in expectation so $\mathbb{E}[\lvert Y[k,\ell] \rvert^2] = \lambda_s[k,\ell] + \lambda_d[k,\ell]$. The simplest denoising idea estimates average noise power $\hat{\lambda}_d[k]$ during pauses and subtracts it from every frame. Yet instantaneous noise power $\lvert D[k,\ell] \rvert^2$ fluctuates wildly around its mean—under complex Gaussian noise, it follows an exponential distribution whose standard deviation equals its mean. Naive subtraction $\lvert Y \rvert^2 - \hat{\lambda}_d$ therefore leaves isolated positive peaks wherever noise spikes above average and negative values wherever it dips below.

To clamp those random peaks, Berouti introduced generalized power spectral subtraction with an oversubtraction factor $\alpha_{\mathrm{os}}$ and a spectral floor $\beta_{\mathrm{fl}}$, applying the resulting real gain back to the noisy complex spectrum:

$$
\lvert \hat{S}[k,\ell] \rvert^2 = \max\!\left(\lvert Y[k,\ell] \rvert^2 - \alpha_{\mathrm{os}}\,\hat{\lambda}_d[k],\; \beta_{\mathrm{fl}}\,\hat{\lambda}_d[k]\right), \qquad
G_{\mathrm{ss}}[k,\ell] = \sqrt{\frac{\lvert \hat{S}[k,\ell] \rvert^2}{\max(\lvert Y[k,\ell] \rvert^2,\; \varepsilon)}}
\tag{3-2}
$$

> **Symbol quick guide**: $\hat{\lambda}_d[k]$ is the noise power estimate at bin $k$ from leading noise-only frames, and $\alpha_{\mathrm{os}} \ge 1$ is the oversubtraction factor (higher values zero out more noise spikes but eat weak speech harmonics). The spectral floor $\beta_{\mathrm{fl}} \in [0, 0.1]$ preserves a smooth, faint noise bed to mask isolated peaks, while $\varepsilon > 0$ is a tiny float64 floor preventing division by zero (below $10^{-12}$ in `G06`).
>
> **15-Second Exponential Tail Check**: In noise-only frames, complex Gaussian bin power $Z = \lvert D[k,\ell] \rvert^2$ is exponential with mean $\lambda_d$, so its tail probability is exactly $P(Z > \alpha_{\mathrm{os}}\lambda_d) = e^{-\alpha_{\mathrm{os}}}$. Without oversubtraction ($\alpha_{\mathrm{os}} = 1$), $e^{-1} \approx \mathbf{36.8\%}$ of noise cells survive positive; cranking $\alpha_{\mathrm{os}} = 3$ wipes out `95.0%` of cells yet leaves $e^{-3} \approx \mathbf{5.0\%}$ standing as tall, isolated spikes. That heavy-tailed "mostly zero, scattered tall peaks" pattern creates audible warbling tones.

Cranking oversubtraction high while disabling the spectral floor ($\alpha_{\mathrm{os}} = 3.0, \beta_{\mathrm{fl}} = 0.0$) triggers a counterintuitive artifact: almost every noise-only cell hits zero, while rare long-tail peaks poke above $3\hat{\lambda}_d$ at random frequencies from frame to frame. After ISTFT overlap-add, those isolated bright speckles turn into `10–30 ms` chirping bursts—**musical noise**. Besides fatiguing human listeners, musical noise plants fake high-frequency bursts on the spectrogram that trick downstream ASR and VAD into mistaking noise for voiceless consonants.

<a name="sec-3-1-3"></a>

### 3.1.3 MMSE Wiener Filtering, Hand Anchors, and `G06` Diagnostic Measurements

Instead of hard-clipping subtracted power, we can choose the optimal linear gain $G[k,\ell]$ minimizing mean-square spectral error $\mathbb{E}[\lvert S[k,\ell] - G[k,\ell]Y[k,\ell] \rvert^2]$. Expanding the square with $\mathbb{E}[S D^*] = 0$ and setting the derivative to zero yields the classic frequency-domain **Wiener gain**:

$$
G_{\mathrm{Wiener}}(\xi) = \frac{\lambda_s}{\lambda_s + \lambda_d} = \frac{\xi}{1 + \xi}, \qquad
\xi[k,\ell] \triangleq \frac{\lambda_s[k,\ell]}{\lambda_d[k,\ell]}
\tag{3-3}
$$

> **Symbol quick guide**: $\xi[k,\ell] \ge 0$ is the **a priori SNR** (ratio of true clean speech power to noise power), and $G_{\mathrm{Wiener}}(\xi) \in [0, 1)$ is the optimal real amplitude scaling factor.
>
> **Quick Anchor Mental Check**: Two integer ratios capture Wiener behavior immediately. When speech power is `3×` noise ($\xi = 3$, about $+4.77\ \mathrm{dB}$), $G(3) = 3 / (1 + 3) = \mathbf{3/4 = 0.75}$ (retaining `75%` amplitude); at equal power ($\xi = 1$, `0 dB`), $G(1) = 1 / (1 + 1) = \mathbf{1/2 = 0.50}$ (halving amplitude). Checking limits: silence $\xi \to 0$ drives $G \to 0$, while clean high-SNR frames $\xi \to \infty$ pass through nearly untouched with $G \to 1$.

<details data-pdf-mode="open-compact">
<summary>Derivation: Minimum Mean-Square Error Solution for Frequency-Domain Wiener Gain (Eq. 3-3)</summary>

Fix one time–frequency cell and drop $[k,\ell]$. Define $J(G) = \mathbb{E}[\lvert S - G(S + D) \rvert^2]$. Because $S$ and $D$ are zero-mean and independent, cross-expectation vanishes:

$$
J(G) = \mathbb{E}\!\left[\lvert (1 - G)S - G D \rvert^2\right]
= (1 - G)^2 \lambda_s + G^2 \lambda_d
$$

Differentiating with respect to real gain $G$ and setting to zero gives:

$$
\frac{\mathrm{d} J}{\mathrm{d} G} = -2(1 - G)\lambda_s + 2 G \lambda_d = 0
\implies G^* = \frac{\lambda_s}{\lambda_s + \lambda_d} = \frac{\xi}{1 + \xi}
$$

Since $\mathrm{d}^2 J / \mathrm{d} G^2 = 2(\lambda_s + \lambda_d) > 0$, $G^*$ is the unique global minimum.

</details>

At inference time, true speech power $\lambda_s[k,\ell]$ is unknown. Replacing it with instantaneous a posteriori SNR $\gamma[k,\ell] = \lvert Y[k,\ell] \rvert^2 / \hat{\lambda}_d[k]$ via $\hat{\xi}_{\mathrm{inst}} = \max(\gamma - 1, 0)$ still tracks frame-by-frame noise spikes and breeds musical noise. Ephraim and Malah's **Decision-Directed (DD)** recursion solves this cleanly by heavily weighting the previous frame's enhanced speech estimate with $\alpha_{\mathrm{dd}} \in [0.92, 0.98]$ and mixing in only a tiny slice of the instantaneous estimate:

$$
\hat{\xi}[k,\ell] = \max\!\left(
\alpha_{\mathrm{dd}}\,\frac{\lvert \hat{S}[k,\ell-1] \rvert^2}{\hat{\lambda}_d[k]}
+ (1 - \alpha_{\mathrm{dd}})\,\max\!\left(\gamma[k,\ell] - 1,\; 0\right),\;
\xi_{\min}
\right)
\tag{3-4}
$$

> **Symbol quick guide**: $\gamma[k,\ell] = \lvert Y[k,\ell] \rvert^2 / \hat{\lambda}_d[k]$ is a posteriori SNR; $\lvert \hat{S}[k,\ell-1] \rvert^2 = G^2[k,\ell-1]\lvert Y[k,\ell-1] \rvert^2$ is the prior frame's enhanced speech power; $\alpha_{\mathrm{dd}} \in [0, 1)$ is the recursive smoothing weight; and $\xi_{\min} > 0$ is a lower bound (`1e-4` in `G06`).

Temporal recursion suppresses musical noise decisively: a one-frame random spike carries only $(1 - \alpha_{\mathrm{dd}}) = 8\%$ weight and gets smoothed away, while sustained vowels build high a priori SNR rapidly. Running `run_demo()` in [`codes/kernels/g06_spectral_wiener_se.py`](../codes/kernels/g06_spectral_wiener_se.py) on a `10.50 dB` noisy multi-harmonic signal (first `640` samples noise-only, `N_fft=256, hop=64`) quantifies all three strategies side by side:

| Enhancement Strategy (`G06`, Input SNR `10.50 dB`) | Key Parameters | Speech Output SNR | Noise Floor-Hit Rate | Noise Spectral Kurtosis | Auditory and Engineering Diagnosis |
|---|---|---:|---:|---:|---|
| Oversubtracted Spectral Sub (no floor) | $\alpha_{\mathrm{os}}=3.0,\ \beta_{\mathrm{fl}}=0.0$ | `18.04 dB` | `86.14%` | **`150.36`** | Extreme isolated spikes; harsh musical noise |
| Mild Spectral Sub (with floor) | $\alpha_{\mathrm{os}}=1.2,\ \beta_{\mathrm{fl}}=0.02$ | `14.35 dB` | — | Low spike residue | Milder distortion, modest denoising depth |
| Decision-Directed Wiener (DD-Wiener) | $\alpha_{\mathrm{dd}}=0.92,\ G_{\min}=0.05$ | **`18.76 dB`** | — | **`55.16`** | Higher SNR; musical-noise kurtosis cut nearly two-thirds |

**Noise spectral kurtosis** is an incisive probe for musical noise: smooth suppressed noise stays low-kurtosis, whereas zeroing `86.14%` of cells while leaving scattered tail spikes drives kurtosis to `150.36`. DD smoothing still carries a crisp failure boundary: when a user abruptly utters an onset plosive (`/p/, /t/, /k/`), high inertia ($\alpha_{\mathrm{dd}} = 0.92$) lags by 1–2 frames and slightly dulls the attack. Worse, at low SNR or under reverberation and loudspeaker echo, static noise estimates $\hat{\lambda}_d[k]$ break down—and even generative speech enhancers hit a phoneme-hallucination cliff between `-10 dB` and `0 dB` (Figure 162), motivating modern neural enhancement and post-AEC bifurcation.

![Figure 162: Low-SNR speech enhancement phoneme hallucination cliff and multi-dimensional URGENT evaluation profile](../figures_en/fig162_ch15_gen_se_hallucination_urgent.png)

*Figure 162 illustrates the real cost of aggressive enhancement at low SNR: below `0 dB`, generative enhancers trying to reconstruct missing spectral regions rapidly trigger phoneme hallucinations, reminding engineers to bound suppression depth and distortion.*

---

<a name="sec-3-2"></a>

## 3.2 Modern Neural Enhancement and the Post-AEC Dual-Path Bifurcation Contract

Deep neural networks have pushed single-channel speech enhancement to impressive human-listening quality. Yet engineering teams who drop a top-scoring neural denoiser directly ahead of ASR or an omni-modal model repeatedly witness a paradox: *"cleaner to human ears, worse word error rate for the machine."* Solving that paradox requires zooming out from a single denoiser to a system-level front-end contract.

<a name="sec-3-2-1"></a>

### 3.2.1 Six-Step Problem Chain: From Single-Path Artifacts to Post-AEC Dual-Path Bifurcation

Six tight engineering steps explain why production voice systems converge on **post-AEC dual-path bifurcation**:

First comes the **field anomaly**: teams place a high-PESQ/DNSMOS single-channel neural denoiser straight between microphone and ASR, only to watch ASR word error rate rise in mild noise while omni-modal recall on door knocks, laughter, and sirens collapses.

Second is **processing-distortion mismatch (`SE-ASR Mismatch`)**. Empirical studies using Orthogonal Projection Decomposition (`arXiv:2201.06685`, `arXiv:2404.14860`) show that neural denoisers leave tiny **over-suppression holes** (erasing high-frequency fricatives `/s/, /sh/, /f/`) and **synthetic harmonic artifacts**. Modern end-to-end ASR and omni encoders already handle real background noise from millions of noisy training hours, yet have never seen a specific denoiser's nonlinear artifacts. Mixing back a fraction of raw noisy audio (**Observation Adding**) routinely creates a U-shaped WER curve that dips below pure enhanced output (Figure 69).

![Figure 69: SE-ASR mismatch paradox showing orthogonal projection decomposition and U-shaped WER curve under observation adding](../figures_en/fig69_ch14_se_asr_opd_oa.png)

*Figure 69 quantifies why single-path heavy denoising hurts ASR: pure enhanced speech reduces noise but adds processing artifacts; blending back raw observation boosts Signal-to-Artifact Ratio (SAR) and minimizes WER at an intermediate wet mix, motivating the dual-path contract below.*

Third is **omni-modal scene deafness**. Telephony denoisers aim solely to keep close-talk speech and erase everything else. Embodied agents, in-car cabins, and omni assistants, however, must hear crying babies, fire alarms, music, and off-screen sounds. Single-path heavy denoising blindfolds half of an omni model's ears before inference even starts.

Fourth is **full-duplex echo coupling and clock-drift unlock**. While an assistant speaks through its loudspeaker, room reflections feed high-energy echo straight back into the microphone. Without Acoustic Echo Cancellation (AEC), even a `45 ms` nonlinearly clipped echo causes self-interruption loops; furthermore, tens of `ppm` capture–playback clock drift (SRO) on USB mics or Bluetooth speakers unlocks pure linear filters within minutes, leaking harsh metallic echo.

Fifth is the **architectural fix—Post-AEC Dual-Path Bifurcation**. The one universal, non-negotiable front-end stage is **AEC (linear adaptive filtering + neural residual echo suppression)**, because self-playback is never external world information. Immediately after the AEC exit, split the audio into two isolated paths:

- **Path A (Omni Primary Perception Path, dry or conservatively wet-mixed)**: Takes the post-AEC near-end signal straight through—or blends a mild wet weight $\eta_{\mathrm{wet}} \in [0, 0.3]$—preserving acoustic scenes, sighs, fricatives, and room cues for omni encoders (AuT, Whisper) and sound-event detectors.
- **Path B (Heavy-Denoised Gating and Human-Listening Path)**: Passes through strong neural denoising (DeepFilterNet3 or GTCRN) to strip steady and impulsive background noise strictly for far-field KWS, acoustic VAD, human call monitoring, and tiny edge command recognizers.

One linear wet-mix equation controls Path A's suppression-versus-distortion knob (mirroring DeepFilterNet3's `atten_lim_db` cap):

$$
Y_{\mathrm{A}}[k,\ell] = \left(1 - \eta_{\mathrm{wet}}\right)\, Y_{\mathrm{aec}}[k,\ell] + \eta_{\mathrm{wet}}\, \hat{S}_{\mathrm{se}}[k,\ell], \qquad
Y_{\mathrm{B}}[k,\ell] = \hat{S}_{\mathrm{se}}[k,\ell]
\tag{3-5}
$$

> **Symbol quick guide**: $Y_{\mathrm{aec}}[k,\ell]$ is the near-end spectrum after linear plus neural AEC strips far-end echo; $\hat{S}_{\mathrm{se}}[k,\ell]$ is the heavily enhanced speech spectrum; and $\eta_{\mathrm{wet}} \in [0, 1]$ sets Path A's wet mix—typically `0.0` (lossless passthrough) for omni scene understanding, or tuned to `0.2–0.3` for extreme-noise speech-only ASR.

Sixth is **scope discipline**. This section covers single-channel and reference-assisted front-end gating; multi-talker blind speech separation and target-speaker extraction (`MossFormer2` `arXiv:2312.11825`, `TF-GridNet` `arXiv:2211.12433`) belong exclusively in [Vol.1 Ch.9](09_speaker-diarization-tse-avsr.md). Check Figure 3-SVG-1 above to trace exact A/B branch placement.

<a name="sec-3-2-2"></a>

### 3.2.2 The DeepFilterNet Trilogy: Coarse ERB Envelopes and Low-Frequency Complex Deep Filtering

For real-time full-band (`48 kHz`) single-channel enhancement, the **DeepFilterNet** trilogy (`DF1 arXiv:2110.05588`, `DF2 arXiv:2205.05474`, `DF3 arXiv:2305.08227`) defines the modern engineering blueprint. It attacks two full-band bottlenecks simultaneously: predicting complex masks across all `481` bins (`20 ms` window at `48 kHz`) costs too much CPU, while speech energy and periodic harmonics live mostly below `5 kHz`—above `5 kHz`, aperiodic fricatives need only a coarse magnitude envelope.

DeepFilterNet splits enhancement into **two hybrid stages** (original paper Figure `PF-57` below). Stage 1 predicts coarse real gains $G_{\mathrm{erb}}[\ell, b]$ across `32` Equivalent Rectangular Bandwidth (ERB) bands to suppress global noise and produce coarse spectrum $Y_G[\ell, k]$. Stage 2 predicts order-$N$ (typically `N = 5`) **complex multi-frame Deep Filtering weights** $w^{\mathrm{DF}}_{i}[\ell, k]$ only over the periodic low-frequency subband (`0–4.8 kHz`, roughly the first `96` bins), linearly combining neighboring frames to repair pitch phase and clear inter-harmonic noise:

$$
Y_{\mathrm{DF}}[\ell, k] = \sum_{i = 0}^{N - 1} w^{\mathrm{DF}}_{i}[\ell, k] \cdot Y_{G}[\ell - i + l_{\mathrm{df}},\; k], \qquad
0 \le k < k_{\mathrm{df}}
\tag{3-6}
$$

> **Symbol quick guide**: Following global `N1` notation, $\ell$ indexes time frames and $k$ indexes frequency bins (matching $(k, f)$ in original Figure `PF-57`). Here $Y_G$ is the Stage-1 ERB-enhanced complex spectrum, and $w^{\mathrm{DF}}_i \in \mathbb{C}$ are the $N$-tap complex filter weights predicted by the DF decoder. Local lookahead is $l_{\mathrm{df}} \in \{0, 1, 2\}$, and $k_{\mathrm{df}}$ is the low-band cutoff (`96` bins, or `4.8 kHz` at `48 kHz`), above which $Y_G$ passes directly to concatenation and `ISTFT`.

![Figure 3-PF-57: Original DeepFilterNet two-stage hybrid speech enhancement architecture (CC BY-SA 4.0 unmodified)](../figures/papers/tier1/PF-57.png)

*Figure 3-PF-57 is adapted verbatim from Schröter et al. (`arXiv:2305.08227`, Fig. 1; license `CC BY-SA 4.0`, preserved unaltered on its original white background). The upper orange branch runs Stage 1 (ERB features → shared encoder → ERB decoder → real gains $G_{\mathrm{erb}}$); the lower green branch runs Stage 2 (low-band complex features → DF decoder → multi-frame complex weights $w^{\mathrm{DF}}$) before concatenation and `ISTFT`.*

Rather than simply scaling parameters, the three papers iterate across full-band feasibility, embedded speed, and perceptual fidelity:

| Version and Citation | Core Architectural Evolution | Lookahead and Algorithmic Delay | Engineering Role and Highlights |
|---|---|---|---|
| **DeepFilterNet 1** (`arXiv:2110.05588`) | Introduced two-stage `ERB + low-band complex DF` with dual separate decoders | `40 ms` (`20 ms` window + `2`-frame lookahead) | Proved `48 kHz` full-band real-time execution on a single desktop CPU core |
| **DeepFilterNet 2** (`arXiv:2205.05474`) | Unified shared encoder, trimmed GRU/conv channels, grouped linear layers | `20–40 ms` (configurable lookahead) | Major speedup and RAM cut for Raspberry Pi and embedded edge targets |
| **DeepFilterNet 3** (`arXiv:2305.08227`) | Upgraded multi-frame DF, multi-resolution perceptual loss, `atten_lim_db` cap | `20–40 ms` (`10 ms` hop) | Cuts over-suppression and metallic ringing; strong Path-B workhorse |

Pay special attention to DeepFilterNet 3's `atten_lim_db` knob (e.g., capping maximum noise reduction at `12 dB` or `18 dB`): leaving a gentle, natural noise bed prevents harsh `-60 dB` vacuum gating that clips trailing syllables and shocks downstream classifiers.

<a name="sec-3-2-3"></a>

### 3.2.3 Ultra-Light Edge Causal Enhancement (GTCRN) and Three Generations of Neural AEC

On smartphones, earbuds, and microphone-array DSPs, even DeepFilterNet2's millions of parameters can exceed memory budgets. **GTCRN** (Grouped Temporal Convolutional Recurrent Network, Rong et al., ICASSP 2024) pushes ultra-light causal enhancement to an extreme. Combining subband extraction, **Grouped Temporal Convolutions (GTConv)**, and Dual-Path Grouped RNNs (DPGRNN) across frequency and time, it delivers strictly causal `16 kHz` enhancement in under **`50 K`** parameters (`~33 M MACs/s`)—ideal for Path-B preprocessing right ahead of edge KWS and VAD.

Yet no single-channel denoiser knows what the device's own loudspeaker is playing; it faithfully treats loudspeaker speech echo as "clean human voice." Removing echo requires feeding the far-end playback reference $X_{\mathrm{far}}[k,\ell]$ explicitly into an **Acoustic Echo Cancellation (AEC)** module.

Classical linear AEC (such as Partitioned Block Frequency-Domain Adaptive Filtering, PBFDAF; see `codes/kernels/g26_pbfdaf_aec_dtd.py`) cancels most direct and early-reflection echo linearly, yet amplifier clipping, plastic enclosure resonance, and speaker nonlinearities still leave `-15` to `-10 dB` of residual echo. Production front-ends therefore pair **linear AEC + neural residual suppression** or **end-to-end aligned neural AEC**:

| Neural AEC Lineage | Core Alignment and Modeling Mechanism | Key Pain Point Solved | Engineering Operating Boundary |
|---|---|---|---|
| **DTLN-aec** (`arXiv:2010.14337`) | Dual-signal transform two-core LSTM: Core 1 masks STFT magnitude with reference; Core 2 refines waveform/phase in learned time space | Compact two-stage skeleton clearing linear and nonlinear residual echo; easy quantization | Lacks explicit large-delay alignment; degrades once reference lag drifts tens of ms |
| **Align-CRUSE** (Interspeech 2022) | Embeds **implicit attention delay alignment** at the bottleneck of a causal U-Net (CRUSE) over mic and far-end features | Drops external delay estimators; absorbs dynamic Bluetooth/driver buffer jitter | Attention cost scales with max supported lag; bound search window carefully |
| **Align-ULCNet** (`arXiv:2410.13620`) | Explicit frame-level cross-correlation delay alignment + ultra-low-complexity two-stage complex network (ULCNet) | High ERLE and clean near-end double-talk preservation at tiny compute and footprint | Sustained clock drift (`>50 ppm`) still requires outer SRO resampling |

**Real-Bench Auditory Diagnostics (`real_bench` group `rb_t8`, shared export gain `0.794476`)**: Lower your playback volume and audition six verified front-end degradation clips under `assets/audio/real_bench/part1/`. Each clip is generated from public-domain human speech with controlled room acoustics, echo, and clock drift, exported under one locked gain so loudness never deceives your ear:

| Audition Sample (Shared Gain `0.794476`) | Duration | Physical Degradation Condition and Listening Diagnostic |
|---|---:|---|
| [`rb_t8_01.ogg`](../assets/audio/real_bench/part1/rb_t8_01.ogg) | `4.20 s` | **Close-talk clean anchor**: zero reverb, zero echo, crisp sibilants—baseline reference |
| [`rb_t8_02.ogg`](../assets/audio/real_bench/part1/rb_t8_02.ogg) | `4.55 s` | **Moderate meeting-room reverb** (`RT60 = 0.50 s`, `DRR = +3 dB`): mild tail spread, clear intelligibility |
| [`rb_t8_03.ogg`](../assets/audio/real_bench/part1/rb_t8_03.ogg) | `4.75 s` | **Far-field heavy reverb** (`RT60 = 1.10 s`, `DRR = -3 dB`): reflections overpower direct sound, blurring syllables |
| [`rb_t8_04.ogg`](../assets/audio/real_bench/part1/rb_t8_04.ogg) | `4.20 s` | **Double-talk uncancelled echo** (`45 ms` far-end leak): overlapping voices trigger instant self-barge-in |
| [`rb_t8_05.ogg`](../assets/audio/real_bench/part1/rb_t8_05.ogg) | `4.20 s` | **Nonlinear residual echo** (`-12 dB` residue): main echo gone, harsh nonlinear tail requires neural RES |
| [`rb_t8_06.ogg`](../assets/audio/real_bench/part1/rb_t8_06.ogg) | `4.51 s` | **`62.5 ppm` SRO clock-drift unlock**: phase slip unlocks linear filter, making echo swell periodically |

![Figure 150: Acoustic echo cancellation feedback loop and future voice activity projection heatmap](../figures_en/fig150_concept_aec_loop_vap_heatmap.png)

*The left half of Figure 150 maps the physical acoustic loop from loudspeaker through room impulse response back into the mic alongside linear/neural AEC cancellation; the right half previews continuous Voice Activity Projection (VAP) developed in Vol.3 Ch.18.*

Hearing `rb_t8_04` through `rb_t8_06` makes the pipeline order unmistakable: lock capture–playback clocks first (SRO), strip far-end echo via linear plus neural AEC second, and bifurcate immediately into Paths A and B third so downstream KWS and VAD never chase self-echo.

---

<a name="sec-3-3"></a>

## 3.3 Keyword Spotting (KWS) and the 0.5 s Pre-Roll Ring-Buffer Handoff

On smart speakers, car cabins, earbuds, and standby phones, microphones listen 24/7, yet keeping a cloud LLM open continuously wastes battery, bandwidth, and privacy. Devices therefore run an ultra-low-power on-device watchdog—**Keyword Spotting (KWS)**—that listens locally for a wake phrase (such as *"Hey Assistant"*) and wakes the full voice stack only upon detection.

<a name="sec-3-3-1"></a>

### 3.3.1 DET Trade-Offs and False Alarms per Hour (`FA/h`) Accounting

Reporting plain classification accuracy for KWS is a rookie trap. Across 24 hours of real living-room audio, nobody says the wake word more than `99.9%` of the time—an all-negative dummy model scores over `99.9%` accuracy. Production KWS instead evaluates **Detection Error Trade-off (DET) curves**, plotting **False Reject Rate (`FRR`)** against **False Alarms per Hour (`FA/h`)** or frame-level False Alarm Rate (`FAR`):

$$
\mathrm{FRR}(\tau) = \frac{N_{\mathrm{FN}}(\tau)}{N_{\mathrm{pos}}}, \qquad
\mathrm{FAR}(\tau) = \frac{N_{\mathrm{FP}}(\tau)}{N_{\mathrm{neg}}}, \qquad
\mathrm{FA/h}(\tau) = \frac{N_{\mathrm{FP,event}}(\tau)}{T_{\mathrm{hours}}}
\tag{3-7}
$$

> **Symbol quick guide**: $\tau \in (0, 1)$ is the wake-word confidence threshold; $N_{\mathrm{pos}}$ is ground-truth wake-word occurrences and $N_{\mathrm{FN}}(\tau)$ is missed detections; $N_{\mathrm{neg}}$ is negative test windows; and $N_{\mathrm{FP,event}}(\tau)$ counts distinct false-wake events after cooldown debouncing (merging triggers within `1–2 s`) over $T_{\mathrm{hours}}$ hours of negative audio.
>
> **15-Second Baseline Check**: A `100 Hz` streaming KWS (`10 ms` hop) makes $3{,}600 \times 100 = \mathbf{360{,}000}$ frame decisions every hour. Even a seemingly tiny `0.01%` ($10^{-4}$) frame-level FAR would fire $360{,}000 \times 10^{-4} = \mathbf{36}$ false wakes per hour without smoothing and cooldown—lighting up the speaker every two minutes overnight! Consumer hardware typically targets **`<= 0.05–0.1 FA/h`** (at most one false wake every 10–20 hours) at `2%–5%` `FRR`, backed by cloud second-pass verification to drive user-visible false triggers near zero.

<a name="sec-3-3-2"></a>

### 3.3.2 Four Lightweight On-Device KWS Architectures and a Commercial Reference

Always-on KWS runs on tens-of-MHz MCUs, DSPs, or efficiency cores inside tens to hundreds of `KiB` of SRAM. Architectural design revolves around maximizing frequency formant discrimination and temporal context per MAC, yielding four open lineages plus one commercial baseline:

| System Lineage | Core Backbone and Efficiency Trick | Params / Compute | Strengths and Typical Use Cases |
|---|---|---|---|
| **BC-ResNet** (Kim et al., Interspeech 2021) | **Broadcasted Residual Blocks**: 2D frequency depthwise conv → average across frequency to 1D time conv → broadcast back to 2D residual | `9 K–320 K` params; huge 2D MAC reduction | Pareto-optimal accuracy vs. compute on Speech Commands and noise |
| **MatchboxNet** (Majumdar & Ginsburg, Interspeech 2020) | Stacked 1D Time-Channel Separable Convolutions (TCSConv), streamlined from QuartzNet | `77 K–140 K` params; pure 1D ops for NPU/DSP | Regular ops with zero tensor reshaping; clean TensorRT / TFLite Micro export |
| **WeKws** (Wang et al., 2022) | Streaming **DFSMN / MDTC** backbone + **Max-Pooling loss** backpropagating positive gradients only at peak wake-word frame | `< 300 K` params; native frame-by-frame low latency | Eliminates forced frame alignment; locks cleanly onto wake-word trailing syllable |
| **openWakeWord** (Open-source toolkit) | Frozen shared speech-embedding backbone + tiny custom FC/RNN head per wake word, cold-started via TTS data | Tens of thousands of params per head; multi-word sharing | Ideal for open-source smart home and rapid user-defined wake phrases |
| **Porcupine** (Picovoice, commercial closed reference) | Proprietary ultra-light on-device engine with multilingual custom wake-word compilation (weights closed; reference baseline only) | Vendor-rated real-time low-RAM on Cortex-M MCUs | Cross-platform offline commercial KWS; requires commercial license |

Two architectural insights separate top performers. First, **BC-ResNet's 2D-to-1D broadcast folding**: on a `(C, F, T)` Mel tensor, full 2D temporal depthwise convolution costs $O(C \cdot F \cdot T \cdot k_t)$. BC-ResNet runs lightweight local 2D conv along frequency, pools along frequency into `(C, 1, T)`, runs wide-receptive-field 1D temporal conv once, and broadcasts back to `(C, F, T)`—cutting temporal compute roughly $F$-fold. Second, **WeKws's Max-Pooling loss** computes binary cross-entropy solely on the peak score $p_{\max} = \max_{t \in \mathcal{W}} p_t$ inside each wake-word span $\mathcal{W}$, letting the model self-align onto the distinct trailing syllable without brittle forced alignments while cutting mid-phrase false triggers.

Audition negative sample [`rb_t8_07.ogg`](../assets/audio/real_bench/part1/rb_t8_07.ogg) (`4.13 s`, everyday speech with confusable near-homophones in `+8 dB` cafe babble, same shared gain) to hear why KWS training sets must heavily weight confusable hard negatives and background chatter rather than plain white noise.

<a name="sec-3-3-3"></a>

### 3.3.3 The 0.5 s Pre-Roll Ring Buffer and One-Shot Seamless Handoff Contract

Real users rarely pause for a chime after saying a wake word; they speak **one-shot commands** seamlessly, like *"Hey Assistant will it rain in Beijing tomorrow?"* Here lurks a classic timing bug: smoothing and debounce push physical wake detection $t_{\mathrm{trig}}$ roughly `120–250 ms` *past* the actual end of the wake word—by then, the user has already spoken *"will it"*! Opening the upstream stream only at $t_{\mathrm{trig}}$ truncates the command into *"...rain in Beijing tomorrow?"*

The standard engineering primitive fixing both one-shot clipping and cloud second-pass verification is a fixed-size **Pre-Roll Ring Buffer** fed continuously by the capture thread with zero dynamic allocation. Once KWS fires at $t_{\mathrm{trig}}$, the device atomically rewinds its read pointer to flush the wake word plus a **`0.5 s` leading pre-roll**, seamlessly followed by live audio:

$$
B_{\mathrm{ring}} = \left(T_{\mathrm{pre}} + T_{\mathrm{kw}} + T_{\mathrm{la,kws}}\right) \cdot f_s \cdot b_{\mathrm{sample}}, \qquad
n_{\mathrm{send,0}} = \left(n_{\mathrm{trig}} - \left\lfloor (T_{\mathrm{pre}} + T_{\mathrm{kw}})\, f_s \right\rfloor\right) \bmod N_{\mathrm{cap}}
\tag{3-8}
$$

> **Symbol quick guide**: $T_{\mathrm{pre}}$ is leading context duration (`0.5 s` standard, giving acoustic onset breathing room and noise context for cloud re-verification), $T_{\mathrm{kw}}$ is max wake-word duration (`~1.0 s`), and $T_{\mathrm{la,kws}}$ is KWS confirmation lag (`0.15–0.25 s`). Sample rate is $f_s$ (`16,000 Hz`), bytes per sample is $b_{\mathrm{sample}}$ (`2 B` for 16-bit PCM), $N_{\mathrm{cap}}$ is ring capacity in samples, and $n_{\mathrm{send,0}}$ is the handoff read pointer.
>
> **15-Second SRAM Budget**: At `16 kHz / 16-bit` mono, the `0.5 s` pre-roll itself costs only $0.5 \times 16{,}000 \times 2 = \mathbf{16{,}000\ B \approx 15.63\ KiB}$. Including a `1.0 s` wake word and `0.25 s` lag (`1.75 s` total), the entire ring buffer occupies just $1.75 \times 32{,}000 = 56{,}000\ B \approx \mathbf{54.69\ KiB}$—fitting effortlessly inside embedded SRAM. Watch two handoff details: buffer **Path A (post-AEC clean near-end)** rather than heavily denoised Path B so KWS artifacts never reach the cloud omni backbone, and tag replayed packets with timestamp offsets so the server performs a `100–200 ms` **burst catch-up** to live time without adding permanent latency.

---

![Figure 3-SVG-AEC: On-device browser and Bluetooth AEC reference alignment and capture-playback timing pitfalls](../figures_en/svg/svg_ch10_browser_aec_pitfalls.svg)

*Figure 3-SVG-AEC summarizes reference-signal offset, disabled hardware AEC, and Bluetooth HFP narrowband fallback traps—always run physical loopback verification on target capture drivers before shipping wake-word and pre-roll handoffs.*

<a name="sec-3-4"></a>

## 3.4 Multi-Tier Acoustic VAD, the G07 Four-State Schmitt Hysteresis FSM, and Semantic Endpointing

Once a channel wakes or joins a call, the system faces its highest-frequency decision: **has the user started speaking, and have they finished?** Endpointing is the #1 latency and UX bottleneck in cascaded voice agents—cut too early and the assistant rudely interrupts mid-breath; wait too long and every crisp command stalls for over a second.

<a name="sec-3-4-1"></a>

### 3.4.1 From Energy "Clap-Switches" to Neural Human-Speech Gatekeepers

Legacy telecom detectors (classic WebRTC GMM-VAD and energy/zero-crossing thresholds) behave like hallway **sound-activated clap switches**: whenever short-time energy spikes above the noise floor, the light turns on. That works in a quiet booth, yet fails immediately in real offices and homes: mechanical keyboards, ceramic mugs, coughs, and claps carry huge energy and trigger false speech segments—causing ASR models like Whisper to hallucinate phrases such as *"Thanks for watching!"* over pure noise—while soft voiceless fricatives and trailing syllables fall below threshold and get clipped off.

Modern **Neural Acoustic VAD** replaces raw loudness with speech-specific structure: lightweight time–frequency conv/recurrent nets inspect harmonic pitch combs, formant tracks, and syllabic modulation to emit calibrated frame-level human-speech posteriors $p_t = P(\text{human speech} \mid \mathbf{x}_{1:t}) \in [0, 1]$. Audition two matched `rb_t8` samples side by side:

- [`rb_t8_08.ogg`](../assets/audio/real_bench/part1/rb_t8_08.ogg) (`4.66 s`): clean speech with soft onsets/offsets and a **`250 ms` mid-utterance pause**, testing whether the state machine preserves weak edges and bridges brief breaths;
- [`rb_t8_09.ogg`](../assets/audio/real_bench/part1/rb_t8_09.ogg) (`4.51 s`): **keyboard typing, coughs, and handclaps**—high-energy non-speech transients that trip energy VADs completely while a neural gatekeeper must stay silent.

<a name="sec-3-4-2"></a>

### 3.4.2 Four Production Acoustic VADs and Open-Source License Audit

Four open-weight acoustic VADs dominate production deployments, each with distinct backbone trade-offs, stride granularity, and legal boundaries. Always verify upstream licenses before selection—specifically, **`TEN-VAD` is NOT under a standard OSI open-source license, but under `Apache-2.0 + Additional Restrictions` (`L08` non-OSI restrictions explicitly prohibiting terminal/edge-device deployment and competition with Agora)**, requiring formal legal clearance prior to commercial deployment rather than being treated as plain `Apache-2.0`.

| Production Acoustic VAD | Core Backbone and Output Classes | Stride / Typical Latency | License and Compliance Boundary | Key Strengths and Trade-Offs |
|---|---|---|---|---|
| **Silero-VAD** | STFT + Conv/LSTM (`~2 MiB` ONNX/JIT, tiny single-core CPU load) | `32 ms` (`512` samples @ `16 kHz`) | **`MIT`** (commercially permissive) | Maturest ecosystem and plug-and-play ease; coarser boundary tightness in fast barge-in or harsh non-stationary noise |
| **TEN-VAD** | Ultra-light low-latency time–frequency neural detector built for live full-duplex | `10 ms` / `16 ms` fine stride | **`Apache-2.0 + Additional Restrictions`** (`L08` non-OSI: prohibits terminal/edge-device deployment and competition with Agora)\* | Razor-tight onset/offset boundaries and rapid barge-in; requires strict `L08` Non-OSI legal review and isolation |
| **FireRedVAD** (`arXiv:2603.10420`) | Lightweight **DFSMN** (`~0.6 M` params), streaming VAD + **mVAD 3-class (speech / singing / music-noise)** | `10 ms` hop, `~160 ms` typical endpoint wait | `Apache-2.0` (per repo notice) | 3-class mVAD eliminates false wakes from in-car radio and background singing; unified streaming/offline API |
| **FSMN-VAD** (Deep-FSMN 2018 / FunASR 2023) | Feedforward Sequential Memory Network replacing RNN recurrence with finite memory blocks | `10 ms` hop, bounded lookahead | `MIT` (FunASR repo) | Zero recurrence gives very high throughput and rock-solid long Mandarin segmentation; coarser micro-segment edges in severe noise |

\*Compliance red line: `TEN-VAD`'s upstream repository attaches `L08` non-OSI restrictions explicitly prohibiting terminal/edge-device deployment and competition with Agora onto `Apache-2.0`, making it **`Apache-2.0 + Additional Restrictions` (`L08` Non-OSI)**. Never abbreviate or treat it as plain `Apache-2.0`.

When benchmarking acoustic VADs, watch one often-missed confounder: **window length and hop-grid ($H$) alignment**. Kumar et al.'s noise benchmark (`arXiv:2610.14607`) mixes LibriSpeech speech with 9 noise categories from `-5 dB` to `+20 dB` and maps sample-exact forced-alignment ground truth onto a shared hop grid $H$ to compute `AUC`, `AP`, and `F1@0.5`. Inspect the original benchmark pipeline online at [PF-56: Window-Size VAD Noise Benchmark Pipeline (arXiv:2610.14607 Fig. 1, Tier-2 link)](../figures/papers/tier2/PF-56.png). Comparing `10 ms` and `32 ms` models on mismatched label grids skews F1 systematically; fair benchmarks must evaluate all detectors against one identical sample-level reference grid.

<a name="sec-3-4-3"></a>

### 3.4.3 The `G07` Four-State Schmitt Hysteresis FSM and 12-Frame Hand Trace

Can you simply threshold neural probabilities with `if p_t >= 0.5: speech`? No. During fricatives, coarticulation, and breaths, $p_t$ jitters rapidly across `0.40–0.55`; a single threshold chops one sentence into seven fragments (**chatter**) while clipping weak consonant onsets.

Production pipelines eliminate chatter using an electronic **Schmitt Trigger dual-threshold hysteresis** inside an explicit **four-state finite state machine (4-State FSM)**: `SILENCE`, `MAYBE_SPEECH`, `SPEECH`, and `HANGOVER`. A high onset threshold $\theta_{\mathrm{on}}$ and lower release threshold $\theta_{\mathrm{off}}$ ($\theta_{\mathrm{off}} < \theta_{\mathrm{on}}$) carve out a hysteresis deadband of width $\theta_{\mathrm{on}} - \theta_{\mathrm{off}}$:

$$
S_t =
\begin{cases}
\mathrm{SPEECH}, & S_{t-1} \in \{\mathrm{SILENCE},\, \mathrm{MAYBE}\} \;\land\; p_t \ge \theta_{\mathrm{on}} \;\land\; c_{\mathrm{sp}} + 1 \ge N_{\mathrm{sp}}, \\
\mathrm{MAYBE}, & S_{t-1} \in \{\mathrm{SILENCE},\, \mathrm{MAYBE}\} \;\land\; p_t \ge \theta_{\mathrm{on}} \;\land\; c_{\mathrm{sp}} + 1 < N_{\mathrm{sp}}, \\
\mathrm{SILENCE}, & S_{t-1} = \mathrm{MAYBE} \;\land\; p_t < \theta_{\mathrm{on}}, \\
\mathrm{SPEECH}, & S_{t-1} \in \{\mathrm{SPEECH},\, \mathrm{HANGOVER}\} \;\land\; p_t \ge \theta_{\mathrm{off}}, \\
\mathrm{SILENCE}, & S_{t-1} \in \{\mathrm{SPEECH},\, \mathrm{HANGOVER}\} \;\land\; p_t < \theta_{\mathrm{off}} \;\land\; c_{\mathrm{sil}} + 1 \ge N_{\mathrm{sil}}, \\
\mathrm{HANGOVER}, & S_{t-1} \in \{\mathrm{SPEECH},\, \mathrm{HANGOVER}\} \;\land\; p_t < \theta_{\mathrm{off}} \;\land\; c_{\mathrm{sil}} + 1 < N_{\mathrm{sil}}
\end{cases}
\tag{3-9}
$$

> **Symbol quick guide**: $S_t$ is the state after frame $t$ ($\mathrm{MAYBE}$ abbreviates `MAYBE_SPEECH`); $p_t \in [0, 1]$ is frame speech probability; $\theta_{\mathrm{on}}$ gates onset entry/confirmation while $\theta_{\mathrm{off}}$ sustains active speech or recovers from hangover; $c_{\mathrm{sp}}$ and $c_{\mathrm{sil}}$ count consecutive active and silent frames; $N_{\mathrm{sp}}$ (`min_speech_frames`) rejects brief impulsive clicks; and $N_{\mathrm{sil}}$ (`min_silence_frames`) bridges brief mid-sentence pauses before closing a turn.

Once `HANGOVER` accumulates $N_{\mathrm{sil}}$ low frames, the FSM closes raw speech span $[s_{\mathrm{onset}},\, t_{\mathrm{last}} + 1)$—rewinding the end strictly to the **last active frame** $t_{\mathrm{last}}$ rather than including trailing silence. Every raw span then receives symmetric padding $N_{\mathrm{pad}}$ (`pad_frames`) with adjacent/overlapping spans merged to protect quiet plosive attacks and trailing breaths:

$$
[\tilde{s}_m,\, \tilde{e}_m) = \left[\max(0,\, s_m - N_{\mathrm{pad}}),\; \min(T,\, e_m + N_{\mathrm{pad}})\right), \qquad
[\tilde{s}_{m-1},\, \tilde{e}_{m-1}) \cup [\tilde{s}_m,\, \tilde{e}_m) \;\text{if}\; \tilde{s}_m \le \tilde{e}_{m-1}
\tag{3-10}
$$

> **Symbol quick guide**: $[s_m, e_m)$ is the $m$-th raw half-open speech span, and $[\tilde{s}_m, \tilde{e}_m)$ is the padded output clamped to $[0, T]$; whenever $\tilde{s}_m \le \tilde{e}_{m-1}$, consecutive spans merge into $[\tilde{s}_{m-1},\, \max(\tilde{e}_{m-1},\, \tilde{e}_m))$.

![Figure 159: Single-threshold VAD chatter vs. Schmitt hysteresis hangover and empty feasible latency region](../figures_en/fig159_ch11_vad_schmitt_empty_feasible.png)

*The left panel of Figure 159 contrasts single-threshold fragmentation against smooth Schmitt hysteresis protection; the right panel shows the acoustic ceiling—protecting a `400 ms` mid-sentence thinking pause while staying under a `500 ms` response budget leaves an empty feasible region for pure acoustic timers, driving the move to semantic endpointing.*

**Exact 12-Frame Hand Trace (matches [`codes/kernels/g07_vad_schmitt_fsm.py`](../codes/kernels/g07_vad_schmitt_fsm.py))**: Set $\theta_{\mathrm{on}} = 0.50$, $\theta_{\mathrm{off}} = 0.35$, $N_{\mathrm{sp}} = 2$, $N_{\mathrm{sil}} = 2$, and $N_{\mathrm{pad}} = 1$, and trace `p = [0.10, 0.72, 0.12, 0.65, 0.78, 0.42, 0.20, 0.68, 0.55, 0.15, 0.10, 0.08]`:

| Frame $t$ | Prob $p_t$ | Threshold Check | New State $S_t$ | Counters and Segment Action |
|---:|---:|---|---|---|
| `0` | `0.10` | $< 0.50$ | `SILENCE` | Initial silence |
| `1` | `0.72` | $\ge 0.50$ | `MAYBE_SPEECH` | Transient spike enters trial: `onset=1, sp=1 < 2` |
| `2` | `0.12` | $< 0.50$ | `SILENCE` | **1-frame click rejected**; reset `onset`, `sp=0` |
| `3` | `0.65` | $\ge 0.50$ | `MAYBE_SPEECH` | True speech onset: `onset=3, sp=1` |
| `4` | `0.78` | $\ge 0.50$ | `SPEECH` | `sp=2 >= 2` confirmed; `last_active=4` |
| `5` | `0.42` | $\in [0.35, 0.50)$ | `SPEECH` | **Inside deadband ($\ge \theta_{\mathrm{off}}$): weak syllable kept**, `last_active=5` |
| `6` | `0.20` | $< 0.35$ | `HANGOVER` | Short mid-sentence pause: `sil=1 < 2` (hold turn) |
| `7` | `0.68` | $\ge 0.35$ | `SPEECH` | **Seamless recovery from hangover**; `sil=0`, `last_active=7` |
| `8` | `0.55` | $\ge 0.35$ | `SPEECH` | Sustained speech; `last_active=8` |
| `9` | `0.15` | $< 0.35$ | `HANGOVER` | Trailing silence starts: `sil=1 < 2` |
| `10` | `0.10` | $< 0.35$ | `SILENCE` | `sil=2 >= 2` closes raw span **`[3, 9)`** (`last_active+1=9`) |
| `11` | `0.08` | $< 0.50$ | `SILENCE` | Remains silent |

Applying `pad_frames = 1` to raw span `[3, 9)` outputs **`[(2, 10)]`**. Twelve frames exercise every safeguard: Frame 1's click is rejected, Frame 5's `0.42` weak syllable survives inside the hysteresis band, and Frame 6's pause bridges cleanly without splitting the utterance. Running `g07_vad_schmitt_fsm.py`'s built-in 32-frame `run_demo()` ($\theta_{\mathrm{on}}=0.50, \theta_{\mathrm{off}}=0.35, N_{\mathrm{sp}}=3, N_{\mathrm{sil}}=5, N_{\mathrm{pad}}=1$) likewise rejects two-frame impulse `[3, 4]`, preserves weak frames `[13, 14]`, bridges pause `[15, 17]`, and emits one raw span `[8, 22)` and padded span `[7, 23)` (`SILENCE=12, MAYBE_SPEECH=4, SPEECH=9, HANGOVER=7`).

<a name="sec-3-4-4"></a>

### 3.4.4 Three-Tier Endpoint Defense and Evolution to Semantic Turn Detection (`Smart-Turn v3` and `LiveKit Turn Detector`)

Even a perfectly tuned acoustic VAD hits one unbreakable physical ceiling: **acoustic VAD measures only how long lips stayed closed, not whether the thought is finished**. Suppose a user says: *"Book me a flight tomorrow afternoon to... (600 ms pause thinking of the airport) ...Shanghai Hongqiao."* Setting `min_silence_frames` to `300 ms` barges in rudely after *"to"*; stretching it to `1,200 ms` forces every crisp command (*"Turn on the AC"*) to stall awkwardly for `1.2 s`.

Modern Voice Agents therefore deploy a **three-tier acoustic–prosodic–semantic defense** that flexes hangover duration dynamically at tiny compute cost:

- **Tier 1 · Acoustic VAD (`10–32 ms` cadence)**: Silero-VAD, FireRedVAD, or FSMN-VAD acts as the millisecond sentinel, dropping silence, spotting speech onset and barge-in, and raising candidate pause triggers.
- **Tier 2 · End-to-End Acoustic–Prosodic Turn Classifier (`Smart-Turn v3`)**: Once Tier 1 sees a brief pause (`150–200 ms`), without waiting for ASR text, a Whisper-Tiny-based classifier inspects the last few seconds of audio (`Smart-Turn v3` INT8 weights are only `~8 MiB`, FP32 `~32 MiB`, running in ~10+ ms on CPU across multiple languages). Falling pitch closure versus flat/rising suspense and trailing deceleration immediately yield acoustic completion probability $p_{\mathrm{turn}}^{\mathrm{ac}}$.
- **Tier 3 · Text–Semantic Turn Predictor (`LiveKit Turn Detector v1 → v1.1`)**: In streaming ASR cascades or semi-cascades, a tiny causal LM reads the latest partial transcript (evolving from English-only `v1` to multilingual `v1.1` supporting Chinese and over ten languages) to score syntactic completion $p_{\mathrm{turn}}^{\mathrm{sem}}$. Incomplete fragments like *"Could you check..."* score near zero, stretching hangover from `300 ms` to `1,500 ms`; complete imperatives like *"Turn on the living room light"* fire immediately in `150–200 ms`.

Combining both signals into a single dynamic hangover mapping gives code simultaneous control over both interruptions and snappiness:

$$
T_{\mathrm{hang,dyn}} = T_{\mathrm{min}} + \left(1 - p_{\mathrm{eou}}\right)\,\left(T_{\mathrm{max}} - T_{\mathrm{min}}\right), \qquad
p_{\mathrm{eou}} = w_{\mathrm{ac}}\, p_{\mathrm{turn}}^{\mathrm{ac}} + (1 - w_{\mathrm{ac}})\, p_{\mathrm{turn}}^{\mathrm{sem}}
\tag{3-11}
$$

> **Symbol quick guide**: $p_{\mathrm{eou}} \in [0, 1]$ blends acoustic-prosodic completion $p_{\mathrm{turn}}^{\mathrm{ac}}$ and semantic completion $p_{\mathrm{turn}}^{\mathrm{sem}}$ via weight $w_{\mathrm{ac}} \in [0, 1]$ ($w_{\mathrm{ac}} = 1$ in audio-only setups); $T_{\mathrm{min}}$ and $T_{\mathrm{max}}$ bound allowed hangover (e.g., `160 ms` to `1,400 ms`). A crisp finished command ($p_{\mathrm{eou}} = 0.95$) commits in `222 ms`, while a mid-sentence stall ($p_{\mathrm{eou}} = 0.10$) patiently holds for `1,276 ms`.

![Figure 47: Acoustic silence-timer VAD versus prosodic and semantic end-of-turn ROC and latency trade-off curves](../figures_en/fig47_ch09_vad_vs_eot_roc.png)

*Figure 47 compares fixed acoustic timers against prosodic/semantic EOT prediction along the Pareto frontier: at equal premature-interruption rates, three-tier defense shaves hundreds of milliseconds off average turn latency, handing that budget straight back to LLM generation.*

In native full-duplex models, discrete turn-cutting evolves further into continuous dual-stream anticipation—predicting both speakers' upcoming activity while talking (as in Voice Activity Projection `VAP` `arXiv:2205.09812`, `TurnGPT` `arXiv:2010.10874`, and native dual-stream models). Full-duplex overlap classification, backchannel hold, and barge-in rollback are developed systematically in **Vol.3 Ch.18**.

> **Interactive Lab and 10-Second Audible Counterexample**: Expand **Lab 4** below, drag the `VAD Silence Wait` slider, or click the `FireRedVAD (0.6M DFSMN · 160 ms)` preset to watch endpointing dominate cascaded latency. Then run `.venv/bin/python scripts/omni_lab.py toy 07` ([`codes/toys/toy07_duplex_collision.py`](../codes/toys/toy07_duplex_collision.py)) to hear naive energy VAD rudely ducking an assistant to `4%` volume on a polite *"mm-hmm"* backchannel versus multi-feature backchannel holding.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab04_duplex_latency_bargein.html?embed=1&amp;tab=vad_aec&amp;lang=en" data-sim-title="Lab 4 · End-to-End Voice Latency Breakdown, VAD Endpointing, and Duplex Barge-In Lab">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 4 Front-End Gating and Full-Duplex Latency Lab — VAD Wait, AEC Echo, and Cascade vs. Duplex Budgets
      <span class="sim-embed-sub">Load on demand · Drag VAD silence wait, toggle the FireRedVAD preset and noisy-cafe mode, and quantify endpointing's share of Time-to-First-Audio</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Lab</button>
      <a href="../assets/readme/lab/lab04_duplex_latency_bargein.html?tab=vad_aec&amp;lang=en" target="_blank" rel="noopener">Open in New Window</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a name="sec-3-5"></a>

## 3.5 Failure-Boundary Ledger, Front-End Selection Matrix, and Companion Exercises

<a name="sec-3-5-1"></a>

### 3.5.1 Chapter Core Failure-Boundary Ledger

The table below summarizes falsifiable failure lines and remediation steps across all four front-end gates. Every statistics-driven front-end must pair dual-path isolation with explicit license screening.

| Front-End Gate | One-Sentence Falsifiable Failure Boundary | Engineering Diagnostics and Remediation |
|---|---|---|
| **Oversubtraction and real masks** | At $\alpha_{\mathrm{os}}=3.0, \beta_{\mathrm{fl}}=0$, noise kurtosis spikes to `150.36` with harsh musical noise; below `0 dB`, noisy phase caps quality | Switch to DD-Wiener or complex deep filtering (DeepFilterNet3) with bounded `atten_lim_db` |
| **Blind single-path neural SE** | Putting heavy denoising directly ahead of encoders causes `SE-ASR Mismatch` and blinds omni models to sirens and sighs | Enforce **Post-AEC Dual-Path Bifurcation**: dry/mild Path A for encoders, heavy Path B for VAD/KWS |
| **Linear AEC without SRO sync** | `62.5 ppm` clock drift unlocks linear adaptive filters within seconds to minutes, leaking periodic self-interrupting echo | Compensate SRO upstream, then cascade neural residual echo suppression (Align-CRUSE / Align-ULCNet) |
| **KWS handoff without pre-roll** | Opening upstream audio only after `120–250 ms` wake lag clips the opening words of one-shot commands | Maintain a `0.5 s` (`15.63 KiB`) to `1.75 s` (`54.69 KiB`) Path-A ring buffer with burst catch-up |
| **Energy VAD and license oversight** | Energy gates false-fire on keys/coughs and single thresholds shatter weak syllables; shipping `TEN-VAD` as plain `Apache-2.0` creates legal exposure | Pair neural speech posteriors + 4-state Schmitt FSM + semantic EOT; audit `TEN-VAD`'s **`L08` non-OSI restrictions** (explicitly prohibiting terminal/edge-device deployment and competition with Agora) |

<a name="sec-3-5-2"></a>

### 3.5.2 Front-End Gating Selection Matrix Across Four Deployment Profiles

| Deployment Scenario | AEC and Dual-Path Setup | KWS and Pre-Roll Plan | Acoustic and Semantic Endpoint Stack |
|---|---|---|---|
| **Live Omni Voice Agent (Mobile / Web)** | Linear AEC + Align-ULCNet or hardware AEC; dry Path A ($\eta_{\mathrm{wet}}=0$) to omni encoder | Push-to-talk or optional edge WeKws + `0.5 s` Path-A pre-roll | Silero-VAD / FireRedVAD (legal review before `TEN-VAD`) + Smart-Turn v3 + LiveKit Turn Detector v1.1 |
| **Smart Speaker / Car Cabin (Always-On Far-Field)** | Mic-array beamforming (Vol.6) + SRO sync + neural AEC; A/B bifurcation | Edge BC-ResNet / WeKws (`<= 0.1 FA/h`) + `1.75 s` ring buffer + cloud re-verify | Path B via DeepFilterNet3/GTCRN into FireRedVAD (mVAD rejects cabin music and singing) |
| **Offline Meeting / Podcast Transcription** | No live AEC needed (pre-recorded) | No KWS needed | Batch FSMN-VAD or FireRedVAD with 4-state hysteresis and symmetric padding |
| **Ultra-Low-Power Wearable / MCU Commands** | Single-core lightweight linear AEC or half-duplex switching | MatchboxNet / BC-ResNet (`< 100 K` params) + `55 KiB` static SRAM ring | Ultra-light causal GTCRN (`< 50 K` params) + tiny neural VAD + local fixed vocabulary |

> **Handoff to Vol.1 Ch.4**: Past these four front-end gates, audio has shed loudspeaker echo and dead silence while keeping Path A's full acoustic fidelity intact, arriving cleanly at the encoder entrance as aligned `100 Hz` Mel frames. Next, [Chapter 4 · Modern Continuous Audio Encoder Backbones and Cross-Modal Norm Calibration](04_continuous-audio-encoders-alignment.md) opens the "auditory cortex" of ASR and omni models: comparing `Conformer`, `Cache-Aware FastConformer`, `Zipformer`, and three generations of `AuT` dynamic-window encoders compressing `100 Hz` frames into `25 / 12.5 / 6.25 Hz` representations, and solving residual-stream norm calibration into Pre-RMSNorm LLMs.

---

### Companion Chapter Exercises (E03-01 – E03-06)

> These six tiered exercises cover every core derivation and front-end engineering ledger in this chapter. Pure-NumPy reference code lives in [`codes/kernels/g06_spectral_wiener_se.py`](../codes/kernels/g06_spectral_wiener_se.py) and [`codes/kernels/g07_vad_schmitt_fsm.py`](../codes/kernels/g07_vad_schmitt_fsm.py); complete worked solutions appear in the Vol.7 standalone exercise workbook.

- <a id="q-e03-01"></a>**E03-01 (Tier 1 · Wiener Gain and SNR Monotonicity)**: Using Equation `(3-3)`, $G(\xi) = \xi / (1 + \xi)$, hand-calculate gains and input dB values $10\log_{10}\xi$ ($\xi > 0$) at $\xi \in \{0, 0.25, 1, 3, 9\}$, explain why $\xi = 1$ (`0 dB`) attenuates amplitude to `0.5` rather than `0`, and verify with `g06_spectral_wiener_se.wiener_gain`.
- <a id="q-e03-02"></a>**E03-02 (Tier 2 · Oversubtraction Musical-Noise Kurtosis vs. DD Smoothing)**: Run `spectral_subtraction_enhance` and `wiener_enhance_signal` in `codes/kernels/g06_spectral_wiener_se.py` across $\alpha_{\mathrm{os}} \in \{1.0, 1.5, 2.5, 3.0\}$ at both $\beta_{\mathrm{fl}} = 0.0$ and $\beta_{\mathrm{fl}} = 0.02$. Record speech output SNR, noise floor-hit rate, and residual kurtosis, explaining via exponential tails why raising $\beta_{\mathrm{fl}}$ cuts kurtosis at the expense of noise-floor suppression depth.
- <a id="q-e03-03"></a>**E03-03 (Tier 2 · Post-AEC Dual-Path Bifurcation and Wet-Mix Boundaries)**: An automotive omni voice assistant handles command ASR, external ambulance siren alerts, and far-field wake-word detection concurrently. Sketch the post-AEC Path A/B signal graph, justify settings for Path A's $\eta_{\mathrm{wet}}$ and DeepFilterNet3's `atten_lim_db`, and design an offline controlled experiment capable of falsifying the claim that single-path heavy denoising is lossless.
- <a id="q-e03-04"></a>**E03-04 (Tier 2 · Wake-Word `FA/h` and Pre-Roll Ring-Buffer Memory)**: A `16 kHz / 16-bit` dual-channel smart speaker runs a `100 Hz` KWS limited to at most `2` false wakes over a `24`-hour living-room test, supporting up to a `1.2 s` wake word, `0.20 s` detection lag, and `0.5 s` pre-roll for one-shot commands. Calculate the `FA/h` ceiling, exact binary ring-buffer bytes (`KiB`) for mono and dual-channel capture, and explain why pre-roll must buffer Path A rather than Path B.
- <a id="q-e03-05"></a>**E03-05 (Tier 2 · `G07` Four-State Schmitt FSM Trace)**: On the 12-frame sequence `[0.10, 0.72, 0.12, 0.65, 0.78, 0.42, 0.20, 0.68, 0.55, 0.15, 0.10, 0.08]`, first verify output `[(2, 10)]` under $\theta_{\mathrm{on}}=0.50, \theta_{\mathrm{off}}=0.35, N_{\mathrm{sp}}=2, N_{\mathrm{sil}}=2, N_{\mathrm{pad}}=1$; then re-trace by hand in single-threshold mode ($\theta_{\mathrm{on}}=\theta_{\mathrm{off}}=0.50, N_{\mathrm{sp}}=1, N_{\mathrm{sil}}=1, N_{\mathrm{pad}}=0$), compare segment fragmentation, and check with `g07_vad_schmitt_fsm.schmitt_vad_fsm`.
- <a id="q-e03-06"></a>**E03-06 (Tier 3 · Three-Tier Endpoint Budget and License Compliance Brief)**: Using Equation `(3-11)` with `10 ms` VAD stride, `T_min = 160 ms`, `T_max = 1,400 ms`, and `w_ac = 0.4`, compute dynamic hangover for a crisp command ($p_{\mathrm{turn}}^{\mathrm{ac}} = 0.90, p_{\mathrm{turn}}^{\mathrm{sem}} = 0.95$) versus a mid-sentence hesitation ($p_{\mathrm{turn}}^{\mathrm{ac}} = 0.25, p_{\mathrm{turn}}^{\mathrm{sem}} = 0.10$). Then draft a concise (< 150-word) selection and license compliance brief covering Silero-VAD, TEN-VAD, FireRedVAD, and FSMN-VAD for a commercial startup.

---

## Primary Sources and Further Reading

1. **Classical Enhancement and Processing Distortions**: Boll, S. F. (1979), *Suppression of Acoustic Noise in Speech Using Spectral Subtraction*, IEEE TASSP; Ephraim, Y. & Malah, D. (1984), *Speech Enhancement Using a Minimum Mean-Square Error Short-Time Spectral Amplitude Estimator*, IEEE TASSP; Iwamoto, K. et al. (2022), *How Bad Are Artifacts?: Analyzing the Impact of Speech Enhancement Errors on ASR* ([arXiv:2201.06685](https://arxiv.org/abs/2201.06685)); Sato, H. et al. (2024), *Rethinking Processing Distortions: Disentangling the Impact of Speech Enhancement Errors on Speech Recognition Performance* ([arXiv:2404.14860](https://arxiv.org/abs/2404.14860)).
2. **Modern Neural Speech Enhancement and Lightweight Models**: Schröter, H. et al. (2022), *DeepFilterNet* ([arXiv:2110.05588](https://arxiv.org/abs/2110.05588)); Schröter, H. et al. (2022), *DeepFilterNet2* ([arXiv:2205.05474](https://arxiv.org/abs/2205.05474)); Schröter, H. et al. (2023), *DeepFilterNet: Perceptually Motivated Real-Time Speech Enhancement* ([arXiv:2305.08227](https://arxiv.org/abs/2305.08227)); Rong, X. et al. (2024), *GTCRN: A Speech Enhancement Model Requiring Ultralow Computational Resources*, ICASSP 2024; *Ultra-Low Latency Speech Enhancement - A Comprehensive Study* ([arXiv:2409.10358](https://arxiv.org/abs/2409.10358)). Multi-speaker separation references: MossFormer2 ([arXiv:2312.11825](https://arxiv.org/abs/2312.11825)); TF-GridNet ([arXiv:2211.12433](https://arxiv.org/abs/2211.12433)).
3. **Neural Acoustic Echo Cancellation (AEC)**: Cutler, R. et al. (2021), *ICASSP 2021 Acoustic Echo Cancellation Challenge* ([arXiv:2009.04972](https://arxiv.org/abs/2009.04972)); Westhausen, N. L. & Meyer, B. T. (2021), *Acoustic Echo Cancellation with the Dual-Signal Transformation LSTM Network (DTLN-aec)* ([arXiv:2010.14337](https://arxiv.org/abs/2010.14337)); Braun, S. et al. (2022), *Align-CRUSE: Neural Acoustic Echo Cancellation with Implicit Alignment*, Interspeech 2022; *Align-ULCNet* ([arXiv:2410.13620](https://arxiv.org/abs/2410.13620)).
4. **On-Device Keyword Spotting (KWS)**: Majumdar, S. & Ginsburg, B. (2020), *MatchboxNet: 1D Time-Channel Separable Convolutional Neural Network Architecture for Speech Commands Recognition*, Interspeech 2020; Kim, B. et al. (2021), *Broadcasted Residual Learning for Efficient Keyword Spotting (BC-ResNet)*, Interspeech 2021; Wang, J. et al. (2022), *WeKws: A Production-First Keyword Spotting Toolkit*; openWakeWord open-source project and Picovoice Porcupine official documentation.
5. **Acoustic VAD and Semantic Turn Detection**: Zhang, S. et al. (2018), *Deep-FSMN for Large Vocabulary Continuous Speech Recognition*, ICASSP 2018; Gao, Z. et al. (2023), *FunASR: A Fundamental End-to-End Speech Recognition Toolkit*, Interspeech 2023; Xu, K. et al. (2026), *FireRedASR2S* ([arXiv:2603.10420](https://arxiv.org/abs/2603.10420)); Kumar, A. et al. (2026), *Window Size Matters: Benchmarking Voice Activity Detectors in Noise* ([arXiv:2610.14607](https://arxiv.org/abs/2610.14607)); Ekstedt, E. & Skantze, G. (2020/2022), *TurnGPT* ([arXiv:2010.10874](https://arxiv.org/abs/2010.10874)) and *Voice Activity Projection (VAP)* ([arXiv:2205.09812](https://arxiv.org/abs/2205.09812)); Silero-VAD, TEN-VAD, Smart-Turn v3, and LiveKit Turn Detector official repositories.
