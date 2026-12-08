# Chapter 2: Acoustic Front-Ends, SSL Encoders & Projectors

🌐 [简体中文](../chapters/02_acoustic-frontends-ssl.md) ｜ **English**

> **Prerequisite Gate: Gate 1B**. Before reading this chapter, review Chapter 0 on discrete sampling, the short-time Fourier transform (STFT), the constant overlap-add (COLA) condition, 1D convolutional receptive fields, and scaled dot-product attention. Connectionist Temporal Classification (CTC) loss derivations, end-to-end ASR fine-tuning, and decoding are covered exclusively in Chapter 5.

Chapter 1 established the rate mismatch facing speech and omni-modal language models: 16,000 waveform samples per second cannot be fed directly as input tokens to a large language model (LLM).

This chapter examines the continuous auditory front-end pipeline and answers three core questions. First, how do time-frequency front-ends compress raw waveforms into 100 Hz log-Mel spectrograms while retaining essential physical cues? Second, how do strided convolutions, low-frame-rate stacking, and self-supervised encoders extract hierarchical representations at 50 Hz down to 12.5 Hz while controlling causal latency? Third, how do five classes of cross-modal adapters fit audio sequences within an LLM context budget?

---

<a name="sec-2-1"></a>

## 2.1 From Waveforms to Log-Mel Spectrograms: HTK/Slaney Scales, MFCCs, and Physical Information Preservation

Even though end-to-end neural networks dominate modern auditory modeling, classical digital signal processing (DSP) front-ends still fulfill two irreplaceable roles. First, they remain the direct input representation for most production encoders, including Whisper, SenseVoice, FastConformer, Qwen3-Omni's Audio Transformer (AuT), and Voxtral. Second, they define the physical distortion metric for the multi-resolution spectral reconstruction losses used by neural audio codecs and vocoders in Chapter 3.

![Figure 95: Five-stage rate and representation compression chain from raw waveforms to omni-modal LLM inputs](../figures_en/fig95_concept_waveform_to_llm_chain.png)

When reading Figure 95, follow the **five-stage rate compression** running through the entire pipeline. A raw 16 kHz, 16-bit (`int16`, 256 kbps) pulse-code modulation (PCM) waveform is converted via short-time analysis into a 100 Hz log-Mel spectrogram ($160\times$ compression), then downsampled by a convolutional front-end or self-supervised encoder to 50 Hz, 16.67 Hz, or 12.5 Hz, and finally mapped by a cross-modal projection adapter into the LLM backbone. Each stage makes an explicit trade-off among temporal resolution, spectral granularity, and context compute cost.

<a name="sec-2-1-1"></a>

### 2.1.1 Complex STFT Spectra, Time-Frequency Uncertainty, and the COLA Reconstruction Baseline

**Physical intuition**. Human speech is a short-time stationary signal: vocal-tract geometry remains approximately constant over 20–30 ms, yet shifts rapidly over longer intervals as phonemes change. The short-time Fourier transform isolates a local segment with a smooth window and computes its discrete Fourier transform, so every frame encodes both local timing and frequency energy distribution.

Let $x[n]$ denote a single-channel discrete waveform sampled at $f_s$, let $w[n] = 0.5 - 0.5\cos(2\pi n / N_{\mathrm{win}})$ be a periodic Hann window of length $N_{\mathrm{win}}$, let $H$ be the hop size, and let $N_{\mathrm{fft}} \ge N_{\mathrm{win}}$ be the DFT size. The complex spectrum at frame $\ell$ and frequency bin $k$ is:

$$
X[k, \ell] = \sum_{n=0}^{N_{\mathrm{win}}-1} x[\ell H + n]\, w[n]\, \exp\!\left(-\mathrm{j}\frac{2\pi k n}{N_{\mathrm{fft}}}\right), \qquad k \in \{0, 1, \dots, N_{\mathrm{fft}}/2\}
\tag{2-1}
$$

Because a real-valued signal has a conjugate-symmetric spectrum, only $N_{\mathrm{bins}} = N_{\mathrm{fft}}/2 + 1$ non-negative bins are retained, spaced by $\Delta f = f_s / N_{\mathrm{fft}}$. At $f_s = 16{,}000\ \mathrm{Hz}$, larger $N_{\mathrm{fft}}$ sharpens frequency resolution: 256 points yield $\Delta f = 62.50\ \mathrm{Hz}$, 512 points yield $31.25\ \mathrm{Hz}$, and 1024 points yield $15.62\ \mathrm{Hz}$. Longer windows, however, smear brief transients such as voiceless plosive bursts along the time axis—the classic **time-frequency uncertainty trade-off**.

Under the standard configuration $N_{\mathrm{win}} = N_{\mathrm{fft}} = 400$ (25 ms) and $H = 160$ (10 ms), running Chapter 0's `stft_1d` and squared-window inverse `istft_1d` on 16 kHz speech satisfies the constant overlap-add (COLA) condition across the interior, achieving double-precision accuracy. In `E02-02`, the maximum interior reconstruction error is only $3.33 \times 10^{-16}$. Thus **the complex STFT itself is lossless**; irreversible loss occurs only when phase is discarded and frequency bins are merged into Mel bands.

<a name="sec-2-1-2"></a>

### 2.1.2 HTK vs. Slaney Scales: Frequency Mapping and White-Noise Spectral Tilt

**Physical intuition**. The human basilar membrane resolves low-frequency pitch with high precision, easily distinguishing 200 Hz from 300 Hz, yet barely separates 6000 Hz from 6100 Hz. A Mel filterbank places narrow, closely packed triangular bandpass filters at low frequencies and wide, sparse filters at high frequencies, matching perceptual resolution with far fewer channels.

Two incompatible Mel implementations coexist in engineering practice: the **HTK / Kaldi scale** and the **Slaney / librosa scale**. They differ not only in their frequency-warping formulas, but also fundamentally in how filter gains are normalized.

**Minimal hand-worked example**. Evaluate the reference frequency $f = 1000\ \mathrm{Hz}$. Under the HTK scale, $\log_{10}(1 + 1000/700) = \log_{10}(17/7) \approx 0.385351$; multiplying by 2595 yields $m_{\mathrm{HTK}}(1000) \approx 999.986\ \mathrm{mel}$. Under the Slaney scale, 1000 Hz sits exactly at the linear-to-logarithmic splice point, so $m_{\mathrm{Slaney}}(1000) = 3 \times 1000 / 200 = 15.0\ \mathrm{mel}$. Their numerical units are completely incompatible, and mixing them breaks the input distribution of pretrained models.

Below are the complete, step-by-step formulas for both scales. The HTK scale applies a single logarithmic curve across the entire frequency range:

$$
m_{\mathrm{HTK}}(f) = 2595 \log_{10}\!\left(1 + \frac{f}{700}\right), \qquad f_{\mathrm{HTK}}(m) = 700\left(10^{m / 2595} - 1\right)
\tag{2-2}
$$

The Slaney scale uses a strictly linear mapping below $f_{\mathrm{sp}} = 1000\ \mathrm{Hz}$ with slope step $200/3\ \mathrm{Hz/mel}$, then switches to a logarithmic mapping above $1000\ \mathrm{Hz}$ such that every 27 Mel steps multiply frequency by $6.4$:

$$
m_{\mathrm{Slaney}}(f) =
\begin{cases}
\dfrac{3 f}{200}, & 0 \le f < 1000\ \mathrm{Hz}, \\[8pt]
15 + \dfrac{27}{\ln(6.4)}\ln\!\left(\dfrac{f}{1000}\right), & f \ge 1000\ \mathrm{Hz}
\end{cases}
\tag{2-3}
$$

Let us check continuity and derivative matching of Eq. (2-3) at the splice point $f = 1000\ \mathrm{Hz}$. The left limit is $3 \times 1000 / 200 = 15.0$ and the right limit is $15 + 0 = 15.0$, so the curve is strictly continuous. The left derivative is $3/200 = 0.01500\ \mathrm{mel/Hz}$ and the right derivative is $27 / (1000\ln 6.4) \approx 0.01455\ \mathrm{mel/Hz}$, differing by only $3\%$ for a smooth transition.

Even more consequential than the frequency scale is **filter normalization**. Let the $b$-th triangular filter have left, center, and right edges $(f_b, f_{b+1}, f_{b+2})$, with raw unit-peak triangular weight $T_b(f) = \max\!\left(0,\; \min\!\left(\frac{f - f_b}{f_{b+1} - f_b},\; \frac{f_{b+2} - f}{f_{b+2} - f_{b+1}}\right)\right)$. Following global notation `N3` ($\mathbf{W}_{\mathrm{mel}}$ for the Mel filterbank matrix and $\mathbf{M}_{\mathrm{mel}}$ for the log-Mel spectrogram), HTK retains unit peak height 1 by default, whereas Slaney (the default in `librosa` and Whisper preprocessing) multiplies by the inverse bandwidth so each triangle has unit continuous area:

$$
W_{\mathrm{HTK}}[b, k] = T_b(f_k), \qquad W_{\mathrm{Slaney}}[b, k] = \frac{2}{f_{b+2} - f_b}\, T_b(f_k)
\tag{2-4}
$$

**Degenerate-limit check with white noise**. For flat white noise $|X[k, \ell]|^2 \equiv 1$, the output power of band $b$ equals its row sum $\sum_k W_{\mathrm{mel}}[b, k]$. Because unit-peak HTK filters widen exponentially at high frequencies and span far more DFT bins, high-frequency band power climbs sharply. Slaney's area normalization factor $2/(f_{b+2} - f_b)$ cancels this bandwidth growth, preserving a flat spectral response across all bands.

Running `compare_htk_slaney` in `stft_mel.py` reproduces `E02-01` (16 kHz, 512-point FFT, 80 channels):

| Comparison Metric (16 kHz, $N_{\mathrm{fft}}=512$, 80 bands) | HTK (Unit Peak) | Slaney (Unit Area) | Engineering Implication |
|---|---|---|---|
| Mel value at $1000\ \mathrm{Hz}$ | $999.986\ \mathrm{mel}$ | $15.000\ \mathrm{mel}$ | Scales are numerically incompatible |
| Filters centered below $1000\ \mathrm{Hz}$ | $28$ ($35.0\%$) | $26$ ($32.5\%$) | Similar coverage density for low formants |
| White-noise energy ratio (top 1/4 vs. bottom 1/4 bands) | **$6.515\times$** | **$1.005\times$** | Strong high-frequency tilt in HTK; flat in Slaney |
| Representative upstream systems | Kaldi, Torchaudio default Fbank | librosa default, Whisper feature extractor | Training and inference front-ends must match strictly |

![Figure 9: HTK vs. Slaney Mel scales, 80-band filterbank responses, and white-noise spectral tilt comparison](../figures_en/fig09_ch02_htk_vs_slaney_mel.png)

In Figure 9, compare the left and right panels closely. The left panel shows that HTK and Slaney allocate normalized filter centers across 0–8 kHz quite similarly, yet the right panel exposes the decisive difference in filter row sums: HTK row sums climb steeply to more than $6.5\times$ their low-frequency level, whereas Slaney area-normalized row sums stay pinned to the flat reference line (high-to-low ratio $1.005$).

Logarithmic dynamic-range compression is then applied to the filterbank-aggregated power spectrum, approximating the Weber–Fechner logarithmic law of human loudness perception, with a floor $\epsilon > 0$ (typically $10^{-10}$) to prevent silent frames from producing $-\infty$:

$$
M_{\mathrm{mel}}[b, \ell] = \ln\!\left(\max\!\left(\sum_{k=0}^{N_{\mathrm{fft}}/2} W_{\mathrm{mel}}[b, k]\, |X[k, \ell]|^2,\; \epsilon\right)\right), \qquad b \in \{0, \dots, K_{\mathrm{mel}} - 1\}
\tag{2-5}
$$

Modern audio models have converged on two de facto channel counts: $K_{\mathrm{mel}} = 80$ (Whisper v1/v2, SenseVoice, FastConformer, Phi-4-Multimodal) and $K_{\mathrm{mel}} = 128$ (Whisper-large-v3/v3-turbo, Qwen3-Omni AuT, Audio-MAE, Voxtral). Moving to 128 channels resolves high-frequency musical harmonics and fricatives more finely while adding only minor front-end matrix-multiplication cost and leaving the frame rate unchanged.

> **One-Sentence Falsifiable Failure Boundary**: If Slaney area-normalized features are fed at inference time into an encoder pretrained on HTK unit-peak features (or vice versa), the white-noise high-to-low band energy ratio shifts systematically by roughly $6.5\times$ ($+8.1\ \mathrm{dB}$), directly degrading word error rate without touching any model weights.

<a name="sec-2-1-3"></a>

### 2.1.3 Orthonormal DCT-II, 39-Dimensional MFCC Decorrelation, and the Shift to Raw Log-Mel in Deep Encoders

**Physical intuition**. Adjacent triangular Mel filters overlap by up to $50\%$ along frequency, leaving neighboring Mel channels strongly correlated at every frame. Classical Gaussian mixture / hidden Markov models (GMM-HMMs) routinely assumed diagonal feature covariances, motivating a Discrete Cosine Transform (DCT-II) across frequency to rotate correlated bands into nearly uncorrelated cepstral coefficients (MFCCs).

Let $\mathbf{m}_\ell = M_{\mathrm{mel}}[:, \ell] \in \mathbb{R}^{K_{\mathrm{mel}}}$ be the log-Mel vector for frame $\ell$. The orthonormal Type-II DCT matrix $\mathbf{C} \in \mathbb{R}^{N_{\mathrm{mfcc}} \times K_{\mathrm{mel}}}$ and its static cepstral output $\mathbf{c}_\ell$ are defined as:

$$
C[c, b] = \alpha_c \cos\!\left(\frac{\pi c (2b + 1)}{2 K_{\mathrm{mel}}}\right), \qquad
\alpha_c =
\begin{cases}
\sqrt{1 / K_{\mathrm{mel}}}, & c = 0, \\
\sqrt{2 / K_{\mathrm{mel}}}, & c \ge 1,
\end{cases}
\qquad \mathbf{c}_\ell = \mathbf{C}\mathbf{m}_\ell
\tag{2-6}
$$

When all coefficients are retained ($N_{\mathrm{mfcc}} = K_{\mathrm{mel}}$), exact orthonormality $\mathbf{C}\mathbf{C}^\top = \mathbf{C}^\top \mathbf{C} = \mathbf{I}$ holds. In `E02-03`, the $40 \times 40$ DCT-II matrix achieves an orthonormality error of $\|\mathbf{C}\mathbf{C}^\top - \mathbf{I}\|_\infty = 5.06 \times 10^{-15}$.

In practice, systems keep the lowest $N_{\mathrm{mfcc}} = 13$ dimensions to capture smooth vocal-tract formant envelopes, then append first-order ($\Delta \mathbf{c}_\ell$) and second-order ($\Delta^2 \mathbf{c}_\ell$) temporal regression deltas (window radius $W_\Delta = 2$ with edge replication), forming the classic **39-dimensional MFCC** vector:

$$
\Delta \mathbf{c}_\ell = \frac{\sum_{d=1}^{W_\Delta} d\left(\mathbf{c}_{\ell + d} - \mathbf{c}_{\ell - d}\right)}{2 \sum_{d=1}^{W_\Delta} d^2}, \qquad
\Delta^2 \mathbf{c}_\ell = \frac{\sum_{d=1}^{W_\Delta} d\left(\Delta \mathbf{c}_{\ell + d} - \Delta \mathbf{c}_{\ell - d}\right)}{2 \sum_{d=1}^{W_\Delta} d^2}
\tag{2-7}
$$

How can we quantify DCT-II decorrelation rigorously? Let $\mathbf{\Sigma} \in \mathbb{R}^{K_{\mathrm{mel}} \times K_{\mathrm{mel}}}$ be the sample covariance of frame-centered features. Because the full-rank orthogonal rotation $\tilde{\mathbf{\Sigma}} = \mathbf{C}\mathbf{\Sigma}\mathbf{C}^\top$ strictly preserves the Frobenius norm (Parseval conservation), we define the off-diagonal covariance energy ratio:

$$
\|\mathbf{C}\mathbf{\Sigma}\mathbf{C}^\top\|_F = \|\mathbf{\Sigma}\|_F, \qquad
\rho_{\mathrm{off}}(\mathbf{\Sigma}) = \frac{\|\mathbf{\Sigma} - \operatorname{diag}(\mathbf{\Sigma})\|_F}{\|\mathbf{\Sigma}\|_F} \in [0, 1)
\tag{2-8}
$$

In the 40-channel synthetic vowel experiment of `E02-03`, raw log-Mel features have an off-diagonal energy ratio of $\rho_{\mathrm{off}}(\mathbf{\Sigma}_{\mathrm{mel}}) = 0.9225$. After orthonormal DCT-II rotation—with total energy conserved—this ratio drops to $\rho_{\mathrm{off}}(\tilde{\mathbf{\Sigma}}_{\mathrm{DCT}}) = 0.7821$. This explains mathematically why HuBERT used 39-dimensional MFCCs for its first-iteration offline Euclidean $k$-means clustering.

Yet modern 2D convolutional encoders (such as AuT and FastConformer) and vision-style Transformers (such as Audio-MAE and BEATs) almost universally discard MFCCs and ingest log-Mel spectrograms directly. Because DCT-II is a global linear mix across all frequencies, it destroys **local frequency-axis translation equivariance**: a local formant shift is a local pixel shift on a Mel spectrogram, but turns into a global oscillation across every MFCC dimension, stripping small kernels and 2D spectrogram patches of their inductive bias.

<a name="sec-2-1-4"></a>

### 2.1.4 Physical Information Probes: Frame Energy, Autocorrelation $f_0$, and Mel Pseudoinverse Reconstruction

A Mel filterbank discards phase $\phi[k, \ell]$ via weighted averaging and merges individual high-frequency harmonics. How much fundamental frequency ($f_0$), loudness envelope, and formant structure actually survives? We measure each attribute using three reproducible physical probes.

**Probe 1: Frame RMS energy**. To track loudness, stress, and silence boundaries, we compute the linear root-mean-square (RMS) energy and decibel energy of frame $\ell$ directly from the waveform:

$$
E_{\mathrm{rms}}[\ell] = \sqrt{\frac{1}{N_{\mathrm{win}}}\sum_{n=0}^{N_{\mathrm{win}}-1} x[\ell H + n]^2}, \qquad
E_{\mathrm{dB}}[\ell] = 20 \log_{10}\!\left(\max\!\left(E_{\mathrm{rms}}[\ell],\; 10^{-12}\right)\right)
\tag{2-9}
$$

**Probe 2: Normalized autocorrelation $f_0$ estimation**. Voiced vowels are driven by periodic vocal-fold vibration, whose fundamental frequency $f_0$ governs intonation, emotion, and Mandarin lexical tones (roughly 80–180 Hz for adult males and 165–255 Hz for adult females). On the zero-mean frame $\tilde{x}_\ell[n] = x[\ell H + n] - \bar{x}_\ell$, we evaluate normalized autocorrelation over lag range $m \in [\lfloor f_s / f_{0,\max} \rfloor,\; \lceil f_s / f_{0,\min} \rceil]$ and refine the peak $m^*$ via three-point parabolic interpolation for sub-sample precision:

$$
r_\ell[m] = \frac{\sum_{n=0}^{N_{\mathrm{win}}-1-m} \tilde{x}_\ell[n]\,\tilde{x}_\ell[n+m]}{\sqrt{\sum_{n=0}^{N_{\mathrm{win}}-1-m}\tilde{x}_\ell[n]^2 \cdot \sum_{n=0}^{N_{\mathrm{win}}-1-m}\tilde{x}_\ell[n+m]^2} + \epsilon}, \qquad
\hat{f}_0[\ell] = \frac{f_s}{m^* + \delta_{\mathrm{parab}}}
\tag{2-10}
$$

Here the parabolic peak offset is $\delta_{\mathrm{parab}} = \frac{r_\ell[m^*-1] - r_\ell[m^*+1]}{2(r_\ell[m^*-1] - 2r_\ell[m^*] + r_\ell[m^*+1])}$.

A classic implementation pitfall is **octave halving**: a periodic waveform peaks strongly at both its true period $T_0$ and the double period $2T_0$, so noise often nudges the $2T_0$ peak slightly higher and misestimates pitch as $f_0/2$. In `estimate_f0_autocorr` inside `stft_mel.py`, picking the **earliest local maximum** satisfying $r_\ell[m] \ge 0.92 \max r_\ell$ prevents half-frequency jumps, achieving a mean absolute $f_0$ error of $0.092\ \mathrm{Hz}$ in `E02-04`.

**Probe 3: Mel pseudoinverse and Griffin-Lim phase reconstruction**. To inspect directly how much spectral detail disappears at different Mel channel counts, we map the Mel power matrix $\mathbf{P}_{\mathrm{mel}} = \mathbf{W}_{\mathrm{mel}} |\mathbf{X}|^2$ back to linear DFT bins via a damped right pseudoinverse, reuse Chapter 0's `stft_1d` and `istft_1d` for deterministic Griffin-Lim phase recovery, and evaluate amplitude distortion with frame-averaged log-spectral distance (LSD):

$$
\begin{aligned}
\hat{\mathbf{P}} &= \max\!\left(\mathbf{W}_{\mathrm{mel}}^\top (\mathbf{W}_{\mathrm{mel}}\mathbf{W}_{\mathrm{mel}}^\top + \lambda \mathbf{I})^{-1}\mathbf{P}_{\mathrm{mel}},\; 0\right), \\
\mathrm{LSD}_{\mathrm{dB}} &= \frac{1}{L}\sum_{\ell=0}^{L-1}\sqrt{\frac{1}{N_{\mathrm{bins}}}\sum_{k=0}^{N_{\mathrm{bins}}-1}\bigl(20\log_{10}|X[k,\ell]| - 20\log_{10}|\hat{X}[k,\ell]|\bigr)^2}
\end{aligned}
\tag{2-11}
$$

> **Numerical Pitfall Note**: At the unpadded edges of a finite waveform, the sum of squared periodic Hann windows approaches zero; normalizing overlap-add directly on a random-phase spectrum can amplify the first or last 1–2 samples by orders of magnitude. `griffin_lim` in `stft_mel.py` pads $\lceil N_{\mathrm{win}}/H \rceil$ silent frames onto both ends of the target magnitude spectrogram so every valid sample lies strictly inside the constant COLA region, then crops back to the exact length—reusing Chapter 0's `istft_1d` cleanly without boundary singularities.

In `E02-04`, inverting a 40-band Mel spectrogram yields an LSD of $26.428\ \mathrm{dB}$ and preserves legible formant trajectories. Compressing to a coarse 8-band Mel spectrogram degrades LSD to $47.777\ \mathrm{dB}$ (a $+21.35\ \mathrm{dB}$ penalty), smearing high harmonics and adjacent formants into indistinct noise.

<a name="sec-2-1-5"></a>

### 2.1.5 Companion Listening Comparison (6 Shared-Gain Synthesized WAVs)

The six deterministic 16 kHz audio clips below are generated by `generate_ch02_audio.py` using a fixed seed and a single explicit export gain of $0.60$ across the entire group (no per-file peak normalization, preserving true loudness and distortion differences). **Lower your device volume before listening**.

| Audio Clip Link (2.015 s, 16 kHz mono) | RMS Level (dBFS) | Peak Level (dBFS) | Perceptual Cue and Underlying Mechanism |
|---|---|---|---|
| [ch02_vowel_clean.wav](../codes/chapters/ch02/audio/ch02_vowel_clean.wav) | $-14.543$ | $-4.437$ | Reference anchor: smooth four-vowel formant transitions plus three 10 ms short bursts |
| [ch02_stft_cola_recon.wav](../codes/chapters/ch02/audio/ch02_stft_cola_recon.wav) | $-14.543$ | $-4.437$ | Exact Hann STFT-to-iSTFT reconstruction; perceptually identical to reference |
| [ch02_mel_40bin_inv.wav](../codes/chapters/ch02/audio/ch02_mel_40bin_inv.wav) | $-14.396$ | $-2.627$ | 40-band Mel pseudoinverse + Griffin-Lim: clear vowel timbre with mild metallic phase artifact |
| [ch02_mel_8bin_coarse.wav](../codes/chapters/ch02/audio/ch02_mel_8bin_coarse.wav) | $-14.152$ | $-0.937$ | Counterexample 1 (8-band Mel): severe formant blurring; harmonic pitch becomes muffled |
| [ch02_stride_50hz.wav](../codes/chapters/ch02/audio/ch02_stride_50hz.wav) | $-14.669$ | $-1.616$ | 50 Hz (20 ms blocking): smooth vowels, short burst contours largely intact |
| [ch02_stride_12hz.wav](../codes/chapters/ch02/audio/ch02_stride_12hz.wav) | $-14.960$ | $-4.014$ | Counterexample 2 (naive 12.5 Hz / 80 ms blocking): bursts flattened with audible stair-stepping |

Compare the final two clips closely. Naively averaging every 8 frames of a 100 Hz spectrogram down to 12.5 Hz causes heavy transient smearing—in `E02-08`, relative magnitude error jumps from $0.1196$ at 50 Hz to $0.3570$ at 12.5 Hz. Section 2.2 shows how multi-layer strided convolutions and contextual encoders reach 12.5 Hz while retaining critical transients.

---

<a name="sec-2-2"></a>

## 2.2 Strided Convolutions, Causal Receptive Fields, and Temporal Downsampling Chains

When analyzing speech encoders, beginners frequently conflate three distinct physical quantities: **output frame rate**, **receptive field width**, and **lookahead latency**. Output frame rate only counts vectors emitted per second; receptive field width measures how much past and future audio feeds each vector; and lookahead latency governs how many extra milliseconds of future audio a streaming system must wait for before emitting the current frame.

<a name="sec-2-2-1"></a>

### 2.2.1 Exact Input-Interval Derivation for Strides, Receptive Fields, and Three Padding Modes

**Physical intuition**. Picture a conveyor belt of $L$ cascaded 1D convolutional layers. Each layer shrinks sequence length by its stride $s_\ell$ while blending neighboring features across a kernel of width $k_\ell$ and dilation $d_\ell$. Total output stride is simply the product of layer strides, whereas the receptive field grows layer by layer by adding the current kernel span scaled by the accumulated stride.

Let the input sequence rate (either raw waveform sampling rate or front-end spectrogram frame rate) be $f_{\mathrm{in}}$. Across $L$ cascaded 1D convolutions, the cumulative stride $S_L$, output frame rate $f_r$, and frame hop duration $\Delta t_{\mathrm{frame}}$ are:

$$
S_0 = 1, \qquad S_\ell = S_{\ell-1} s_\ell = \prod_{j=1}^{\ell} s_j, \qquad
f_r = \frac{f_{\mathrm{in}}}{S_L}, \qquad \Delta t_{\mathrm{frame}} = \frac{S_L}{f_{\mathrm{in}}} = \frac{1}{f_r}
\tag{2-12}
$$

The receptive field width $R_L$—the total number of input elements influencing one output frame—follows the recurrence established in Chapter 0:

$$
R_0 = 1, \qquad R_\ell = R_{\ell-1} + (k_\ell - 1)\, d_\ell\, S_{\ell-1} = 1 + \sum_{j=1}^{\ell} (k_j - 1)\, d_j\, S_{j-1}
\tag{2-13}
$$

Knowledge of $R_L$ alone cannot distinguish causal from centered bidirectional convolutions; each layer's left padding $p_\ell^{\mathrm{left}}$ must enter the recurrence. Suppose layer $\ell$ computes output index $v$ by reading input indices $[s_\ell v - p_\ell^{\mathrm{left}},\; s_\ell v - p_\ell^{\mathrm{left}} + (k_\ell - 1)d_\ell]$.

By mathematical induction back to layer 0, if layer $\ell - 1$ output index $u$ spans $[S_{\ell-1} u - P_{\ell-1},\; S_{\ell-1} u - P_{\ell-1} + R_{\ell-1} - 1]$, substituting $u_{\min} = s_\ell v - p_\ell^{\mathrm{left}}$ and $u_{\max} = u_{\min} + (k_\ell - 1)d_\ell$ yields the cumulative left-padding offset $P_L$ and the **exact closed input interval** for output $t$ at layer $L$:

$$
P_0 = 0, \qquad P_\ell = P_{\ell-1} + p_\ell^{\mathrm{left}} S_{\ell-1}, \qquad
n(t) \in \left[S_L t - P_L,\; S_L t - P_L + R_L - 1\right]
\tag{2-14}
$$

From Eq. (2-14), we define the **convolutional lookahead span** $L_{\mathrm{la}}$ uniformly as the number of input steps by which output frame $t$ peers into the future past its nominal timestamp $S_L t$:

$$
L_{\mathrm{la}} = \max\!\left(0,\; (S_L t - P_L + R_L - 1) - S_L t\right) = \max\!\left(0,\; R_L - 1 - P_L\right)
\tag{2-15}
$$

Under Eq. (2-15), the three standard padding modes exhibit clean limiting behaviors:

1. **Strictly causal padding (Causal)**: Every layer pads $p_\ell^{\mathrm{left}} = (k_\ell - 1)d_\ell$ zeros on the left and $0$ on the right. Then $P_L = \sum_{j=1}^L (k_j - 1)d_j S_{j-1} = R_L - 1$, so the input interval lies strictly within $[S_L t - (R_L - 1),\; S_L t]$ with **lookahead $L_{\mathrm{la}} \equiv 0$**—never peeking at any future frame.
2. **Symmetric centered padding (Centered)**: Each layer uses $p_\ell^{\mathrm{left}} = \lfloor (k_\ell - 1)d_\ell / 2 \rfloor$, splitting the span roughly evenly between past and future with lookahead $L_{\mathrm{la}} \approx \lfloor R_L / 2 \rfloor$.
3. **Unpadded valid convolution (Valid)**: Each layer sets $p_\ell^{\mathrm{left}} = 0$, giving $P_L = 0$ and interval $[S_L t,\; S_L t + R_L - 1]$. Relative to nominal hop $S_L$, consecutive frames share an overlapping lookahead of $R_L - S_L$ input elements.

**Minimal hand-worked example**. Consider three identical stride-2 convolutions $(k, s, d) = (3, 2, 1)$, matching $8\times$ downsampling of a 100 Hz Mel spectrogram to 12.5 Hz. Applying the recurrence layer by layer:

- Layer 1: $S_1 = 2$, $R_1 = 1 + 2 \times 1 = 3$;
- Layer 2: $S_2 = 4$, $R_2 = 3 + 2 \times 2 = 7$;
- Layer 3: $S_3 = 8$, $R_3 = 7 + 2 \times 4 = 15$ frames.

Now evaluate the exact input interval for output index $t = 2$ (nominal position $S_3 t = 16$). Under **strictly causal padding**, $p_\ell^{\mathrm{left}} = 2$, yielding $P_3 = 2 + 4 + 8 = 14$, interval $[2, 16]$, and $0$ lookahead frames.

Under **symmetric centered padding**, $p_\ell^{\mathrm{left}} = 1$, yielding $P_3 = 1 + 2 + 4 = 7$, interval $[9, 23]$, and a future lookahead of $L_{\mathrm{la}} = 7$ frames (70 ms). These hand-computed intervals match `E02-08`'s outputs `[2, 16]` and `[9, 23]` identically.

For 2D spectrogram convolutions (such as Qwen3-Omni AuT and FastConformer), the time and frequency axes have independent kernel widths $(k_{\ell,t}, k_{\ell,f})$, strides $(s_{\ell,t}, s_{\ell,f})$, and dilations $(d_{\ell,t}, d_{\ell,f})$, so Eq. (2-13) applies separately along each axis:

$$
R_L^{(t)} = 1 + \sum_{j=1}^{L} (k_{j,t} - 1)\, d_{j,t}\, S_{j-1}^{(t)}, \qquad
R_L^{(f)} = 1 + \sum_{j=1}^{L} (k_{j,f} - 1)\, d_{j,f}\, S_{j-1}^{(f)}
\tag{2-16}
$$

When convolutions sit atop a 100 Hz Mel spectrogram (window $N_{\mathrm{win}}$, hop $H$), a convolutional receptive field spanning $R_{\mathrm{mel}}$ consecutive Mel frames traces back to the raw 1D waveform across the first window plus $R_{\mathrm{mel}} - 1$ hops:

$$
R_{\mathrm{wav}} = N_{\mathrm{win}} + (R_{\mathrm{mel}} - 1)\, H
\tag{2-17}
$$

Checking the degenerate limit: when $R_{\mathrm{mel}} = 1$ (no temporal convolution, only a single Mel frame), $R_{\mathrm{wav}} = N_{\mathrm{win}} = 400$ samples (25 ms), recovering the exact single-frame STFT window length.

Streaming speech systems must strictly distinguish `streaming` (chunked), `strictly causal`, and measured real-time execution (Evaluation Red Line 3). For algorithmic front-end latency alone, every output frame incurs at least three additive latency terms from microphone capture to feature emission:

$$
T_{\mathrm{front}} = T_{\mathrm{hop}} + T_{\mathrm{la,conv}} + T_{\mathrm{la,attn}}, \qquad T_{\mathrm{hop}} = \frac{S_{\mathrm{wav}}}{f_s}
\tag{2-18}
$$

Here $T_{\mathrm{hop}}$ is the output frame-buffering wait, $T_{\mathrm{la,conv}}$ is convolutional lookahead latency, and $T_{\mathrm{la,attn}}$ is encoder attention lookahead latency.

Equation (2-18) exposes a counterintuitive constraint. Even for a **strictly causal** network ($T_{\mathrm{la,conv}} = T_{\mathrm{la,attn}} = 0$), lowering the output frame rate to $12.5\ \mathrm{Hz}$ still enforces an unavoidable frame-buffering floor of $T_{\mathrm{hop}} = 1 / 12.5 = 80\ \mathrm{ms}$ (the system must accumulate 80 ms of new audio before computing a frame). Dropping further to $6.25\ \mathrm{Hz}$ doubles this buffering floor alone to $160\ \mathrm{ms}$.

<a name="sec-2-2-2"></a>

### 2.2.2 Complete Hand-Worked Analysis of Five Production Acoustic Front-Ends

Using Eqs. (2-12)–(2-18), we now hand-verify the downsampling chains of five production architectures, all cross-checked by `receptive_field.py` and `E02-05`–`E02-07`. Unless otherwise noted, $f_s = 16\ \mathrm{kHz}$ with STFT parameters $N_{\mathrm{win}} = 400$ and $H = 160$.

**Architecture 1: wav2vec 2.0 / HuBERT / WavLM 7-layer waveform CNN (50 Hz)**. Ingests 16 kHz PCM directly through seven unpadded 1D convolutions with kernels $(10, 3, 3, 3, 3, 2, 2)$, strides $(5, 2, 2, 2, 2, 2, 2)$, and all dilations equal to 1:

- Cumulative stride: $S_7 = 5 \times 2^6 = 320$ samples, hop $20.0\ \mathrm{ms}$, output rate **$50.0\ \mathrm{Hz}$**.
- Receptive field recurrence: $R_1 = 10 \to R_2 = 20 \to R_3 = 40 \to R_4 = 80 \to R_5 = 160 \to R_6 = 240 \to R_7 = 240 + 1\times 160 = \mathbf{400}$ samples $= \mathbf{25.0\ \mathrm{ms}}$.
- Consecutive frames overlap by $400 - 320 = 80$ samples ($5.0\ \mathrm{ms}$), mirroring a classic 25 ms window and 20 ms hop; however, the Transformer back-end uses full-utterance bidirectional attention and is not causally streaming.

**Architecture 2: Whisper encoder (50 Hz + 30 s chunking)**. Extracts a 100 Hz log-Mel spectrogram (80 bands in v1/v2, 128 bands in v3/turbo), followed by two centered 1D convolutions $(k_1=3, s_1=1)$ and $(k_2=3, s_2=2)$:

- Mel stride $S_{\mathrm{mel}} = 2$, yielding output rate **$50.0\ \mathrm{Hz}$** ($20.0\ \mathrm{ms}$/frame).
- Mel receptive field $R_1 = 3 \to R_2 = \mathbf{5}$ frames; equivalent waveform receptive field $R_{\mathrm{wav}} = 400 + 4\times 160 = \mathbf{1040}$ samples $= \mathbf{65.0\ \mathrm{ms}}$.
- Centered convolution lookahead is $L_{\mathrm{la}} = 2$ Mel frames ($20.0\ \mathrm{ms}$). Yet the encoder hard-pads inputs to 30 seconds (3000 Mel frames $\to$ 1500 frames) with global bidirectional attention, incurring $30{,}000\ \mathrm{ms}$ attention lookahead and heavy padding waste on short utterances.

**Architecture 3: SenseVoice low-frame-rate stacking LFR (16.67 Hz)**. SenseVoice (`arXiv:2407.04051`) uses parameter-free low-frame-rate stacking (`lfr_m = 7, lfr_n = 6`), concatenating 7 consecutive 80D Fbank frames into a $560$-dimensional vector sliding with stride 6:

- LFR is equivalent to a single $(k = 7, s = 6, d = 1)$ operator: output rate $100 / 6 \approx \mathbf{16.67\ \mathrm{Hz}}$, hop $60.0\ \mathrm{ms}$ (960 samples).
- Mel receptive field $R_{\mathrm{mel}} = 7$ frames (1-frame / 10 ms neighbor overlap); waveform receptive field $R_{\mathrm{wav}} = 400 + 6\times 160 = \mathbf{1360}$ samples $= \mathbf{85.0\ \mathrm{ms}}$.
- Centered left padding of 3 frames gives $30.0\ \mathrm{ms}$ lookahead; paired with a bidirectional SAN-M encoder for fast offline transcription, it also anchors CosyVoice's S3Tokenizer (Chapter 3).

**Architecture 4: Qwen3-Omni AuT encoder (12.5 Hz)**. Qwen3-Omni (`arXiv:2509.17765`) places **3 Conv2D downsampling blocks** before its AuT Transformer on 100 Hz, 128-band Mel spectrograms to achieve $8\times$ temporal compression and native **$12.5\ \mathrm{Hz}$** output (full omni backbone in Chapter 4). Because the technical report specifies 3 Conv2D blocks for $8\times$ downsampling, we evaluate standard centered $3\times 3$ stride-$(2, 2)$ blocks below:

- By Eq. (2-16), cumulative stride is $2^3 = 8$ on both axes, yielding $\mathbf{12.5\ \mathrm{Hz}}$ ($80.0\ \mathrm{ms}$/frame) and compressing frequency from 128 down to 16 channels.
- Both axes reach receptive field $R_3^{(t)} = R_3^{(f)} = 15$; equivalent waveform receptive field is $R_{\mathrm{wav}} = 400 + 14\times 160 = \mathbf{2640}$ samples $= \mathbf{165.0\ \mathrm{ms}}$, with $70.0\ \mathrm{ms}$ centered lookahead.
- Dynamic block-window attention supports chunked streaming and arbitrary audio durations, eliminating Whisper's 30-second padding waste.

**Architecture 5: Voxtral Realtime strictly causal encoder (12.5 Hz, zero lookahead)**. Following Voxtral (`arXiv:2507.13264`), Mistral's Voxtral Realtime (`arXiv:2602.11298`) runs a strictly causal 50 Hz encoder on 100 Hz Mel inputs, followed by causal temporal pooling with factor $p = 4$ to emit **$12.5\ \mathrm{Hz}$**. Evaluating a canonical causal stem $[(3, 1, 1), (3, 2, 1)]$ plus causal pooling $(4, 4, 1)$:

- Cumulative stride $S_3 = 1 \times 2 \times 4 = 8$, output rate $\mathbf{12.5\ \mathrm{Hz}}$, hop $80.0\ \mathrm{ms}$ (1280 samples).
- Receptive field $R_1 = 3 \to R_2 = 5 \to R_3 = 5 + 3\times 2 = \mathbf{11}$ Mel frames; waveform receptive field $R_{\mathrm{wav}} = 400 + 10\times 160 = \mathbf{2000}$ samples $= \mathbf{125.0\ \mathrm{ms}}$.
- Cumulative left padding $P_3 = 2 + 2 + 6 = 10 = R_3 - 1$, giving **convolutional lookahead $L_{\mathrm{la}} = 0\ \mathrm{ms}$**. Combined with strictly causal sliding-window attention ($T_{\mathrm{la,attn}} = 0$), total algorithmic front-end latency reduces to just one frame-buffering hop of **$80.0\ \mathrm{ms}$**.

| Front-End Architecture | Input Domain | Output Rate (Hz) | Hop $T_{\mathrm{hop}}$ (ms) | Equiv. Waveform RF (samples / ms) | Conv Lookahead (ms) | Encoder Attention Mode | Strictly Causal Streaming |
|---|---|---|---|---|---|---|---|
| **wav2vec 2.0 / HuBERT** | 16 kHz PCM | $50.00$ | $20.0$ | $400$ / $25.0$ | $5.0$ (overlap) | Full-utterance bidirectional | No |
| **Whisper Encoder** | 100 Hz Mel | $50.00$ | $20.0$ | $1040$ / $65.0$ | $20.0$ | 30 s fixed-block bidirectional | No |
| **SenseVoice LFR (7/6)** | 100 Hz Fbank | $16.67$ | $60.0$ | $1360$ / $85.0$ | $30.0$ | Full-utterance bidirectional SAN-M | No |
| **Qwen3-Omni AuT** | 100 Hz Mel (128) | $12.50$ | $80.0$ | $2640$ / $165.0$ | $70.0$ (centered $3\times 3$) | Dynamic chunked window | Chunked streaming |
| **Voxtral Realtime** | 100 Hz Mel (128) | $12.50$ | $80.0$ | $2000$ / $125.0$ | **$0.0$** | Strictly causal sliding window | **Yes** |

![Figure 10: Temporal stride, equivalent waveform receptive field, and lookahead latency across five production acoustic front-ends](../figures_en/fig10_ch02_ssl_stride_rf_compare.png)

In Figure 10, notice the fundamental tension between frame rate and latency. Compressing 50 Hz down to 12.5 Hz cuts sequence length to one quarter, yet unavoidably raises the minimum frame-buffering floor from 20 ms to 80 ms. Only by zeroing both convolutional and attention lookahead—as in Voxtral Realtime—can a 12.5 Hz encoder stay at the 80 ms streaming floor.

> **One-Sentence Falsifiable Failure Boundary**: If a streaming pipeline retains even one centered strided convolution (not converted to left-only padding) or even a single frame of future attention in its encoder, perturbing future input samples $t > t_0$ will necessarily induce a non-zero shift in outputs at $t \le t_0$ (verified as exact $0.0$ future leakage for strictly causal convolution in `E02-12`).

---

<a name="sec-2-3"></a>

## 2.3 Self-Supervised Speech and General Audio Encoders (HuBERT, WavLM, Whisper Encoder, BEATs/EAT/AuT)

Mel spectrograms and local strided convolutions alone cannot enable an LLM to comprehend spoken language and complex acoustic scenes. Modern audio LLMs therefore stack large-scale pretrained encoders on top of the front-end in two roles: directly feeding an LLM through a continuous projection adapter (as in Qwen3-Omni, SALMONN, and Voxtral), or serving as frozen semantic teachers that guide discrete codec distillation in Chapter 3 (such as WavLM for Mimi and w2v-BERT 2.0 for X-Codec 2.0).

This section first introduces a minimal operational definition box for self-supervised clustering and masked prediction, then derives speech SSL encoders, weakly supervised encoders, layerwise representation trends, and general audio encoders for music and environmental sounds.

> **Minimal Operational Definition Box: Deterministic $k$-Means Clustering and Masked-Frame SSL Objectives**
> 1. **Mask span**: Given $T$ encoder frames $\{\mathbf{h}_t\}_{t=1}^T \subset \mathbb{R}^D$, sample a contiguous masked index set $\mathcal{M} \subset \{1, \dots, T\}$ and replace masked inputs with a learnable mask vector.
> 2. **Lloyd $k$-means**: Alternate nearest-centroid assignment $z_t \in \{1, \dots, K\}$ and cluster-mean updates $\boldsymbol{\mu}_c$, guaranteeing monotonic non-increase of total squared distance.
> 3. **Masked contrastive InfoNCE (wav2vec 2.0)**: At $t \in \mathcal{M}$, use temperature-scaled cosine similarity ($\kappa$) to distinguish the true quantized target $\mathbf{q}_t$ from $N_{\mathrm{neg}}$ in-utterance distractors.
> 4. **Masked discrete cross-entropy (HuBERT)**: Replace online negative sampling with offline $k$-means pseudo-labels $z_t$ and compute $K$-way cross-entropy over cluster embeddings at $t \in \mathcal{M}$.
> 5. **Downstream scope boundary**: SSL pre-training learns general acoustic representations only; downstream Wav2Vec2-CTC ASR fine-tuning and decoding reside exclusively in Chapter 5.

![Figure 96: Comparison of three self-supervised masked prediction paradigms: HuBERT/WavLM offline clustering, BEST-RQ random-projection quantization, and Audio-MAE/BEATs 2D spectrogram patching](../figures_en/fig96_concept_ssl_masking_hubert_beats.png)

When reading Figure 96, trace the distinctions across all three masked-prediction paths. (a) HuBERT and WavLM stabilize self-supervision via iterative offline $k$-means classification; (b) BEST-RQ eliminates multi-round clustering with a frozen random projection and frozen codebook to scale to millions of hours; and (c) Audio-MAE and BEATs bring masked modeling to 2D Mel patches—where Audio-MAE feeds only visible patches to its ViT encoder and reconstructs masked patches via MSE, whereas BEATs encodes the full sequence with `[MASK]` tokens to predict iterative tokenizer labels.

<a name="sec-2-3-1"></a>

### 2.3.1 Deterministic $k$-Means Objective, Monotonic Convergence, and Cluster Purity

**Physical intuition**. Unlabeled speech carries no phoneme annotations, yet occurrences of the same vowel across time naturally form tight clusters in feature space. By repeatedly assigning each frame to its nearest prototype and recomputing prototype centers, $k$-means automatically carves continuous speech into discrete acoustic pseudo-labels for masked prediction.

Given $T$ feature vectors $\{\mathbf{h}_t\}_{t=1}^T \subset \mathbb{R}^D$, Lloyd's algorithm minimizes the clustering inertia objective:

$$
\begin{aligned}
&\mathcal{J}_{\mathrm{km}}\!\left(\{\boldsymbol{\mu}_c\}_{c=1}^K,\; \{z_t\}_{t=1}^T\right) = \sum_{t=1}^{T} \|\mathbf{h}_t - \boldsymbol{\mu}_{z_t}\|_2^2, \\
&z_t^{(s)} = \arg\min_{c \in \{1,\dots,K\}} \|\mathbf{h}_t - \boldsymbol{\mu}_c^{(s-1)}\|_2^2, \qquad
\boldsymbol{\mu}_c^{(s)} = \frac{1}{|C_c^{(s)}|}\sum_{t \in C_c^{(s)}} \mathbf{h}_t
\end{aligned}
\tag{2-19}
$$

Here $C_c^{(s)} = \{t : z_t^{(s)} = c\}$. Why does every iteration monotonically non-increase the objective? In the assignment step with fixed centroids, picking each frame's nearest centroid guarantees its squared distance cannot exceed the previous assignment. In the update step with fixed assignments, setting the gradient of $\sum_{t \in C_c} \|\mathbf{h}_t - \boldsymbol{\mu}\|_2^2$ to zero yields the sample mean $\boldsymbol{\mu}_c^{(s)}$ as the unique global minimizer. Together these establish the exact inequality chain $\mathcal{J}_{\mathrm{km}}^{(s)} \le \mathcal{J}_{\mathrm{km}}^{(s - 1/2)} \le \mathcal{J}_{\mathrm{km}}^{(s-1)}$.

In practice, uniform random initialization frequently drops two centroids into the same dense cluster while leaving another cluster uncovered, trapping Lloyd's algorithm in poor local minima. Deterministic $k$-means++ initialization (sampling each new centroid with probability proportional to squared distance $D^2$ from existing centroids) prevents empty or merged clusters. In `E02-09`, clustering 40-dimensional four-vowel Mel features reduces inertia monotonically from $19467.87$ to $7392.66$ in 3 steps without oscillation.

When ground-truth discrete labels $y_t \in \{1, \dots, C\}$ (such as phonemes or speaker IDs) are available, **cluster purity** measures whether each acoustic cluster corresponds cleanly to a single true class:

$$
\mathrm{Purity}(z, y) = \frac{1}{T}\sum_{c=1}^{K} \max_{a \in \{1,\dots,C\}} \left|\{t \in \{1,\dots,T\} : z_t = c \;\land\; y_t = a\}\right| \in \left[\frac{1}{C},\; 1\right]
\tag{2-20}
$$

Higher purity indicates cleaner Euclidean separability of the target attribute (phoneme or speaker) at that layer. In `E02-09`, raw Mel spectrograms achieve a four-vowel purity of only $0.7000$, demonstrating that low-level spectral features remain confounded by pitch shifts and formant transitions and still require deeper contextual encoding.

<a name="sec-2-3-2"></a>

### 2.3.2 wav2vec 2.0 Contrastive InfoNCE and HuBERT Masked Discrete Prediction

> **Prerequisite Micro-Bridge: InfoNCE and Gumbel-Softmax Intuition**. Before deriving Eq. (2-21), keep two concise primitives in mind. **InfoNCE** casts self-supervised learning as a $(1 + N_{\mathrm{neg}})$-way classification game scaled by temperature $\kappa$, pulling matched context-target pairs together while pushing distractors apart (full dual-tower mutual-information proofs and contrastive alignment live in Chapter 7 §7.1 and Chapter 11). **Gumbel-Softmax** (`arXiv:1611.01144`) perturbs discrete logits with Gumbel noise and applies an annealed softmax so forward passes approximate hard code selection while gradients still flow smoothly backward (full discrete quantization math follows in Chapter 3 §3.1).

**wav2vec 2.0 masked contrastive learning** (`arXiv:2006.11477`). After the seven-layer CNN produces 50 Hz latent vectors $\mathbf{z}_t$, the pipeline forks. One branch passes $\mathbf{z}_t$ through a Gumbel-Softmax product quantizer to obtain discrete targets $\mathbf{q}_t$ (quantization math is detailed in Chapter 3); the other replaces masked spans $\mathcal{M}$ with a mask embedding and passes the sequence through a bidirectional Transformer to output context vectors $\mathbf{c}_t$.

Let unit cosine similarity be $\mathrm{sim}(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a}^\top \mathbf{b}}{\|\mathbf{a}\|_2 \|\mathbf{b}\|_2}$. Sampling $N_{\mathrm{neg}}$ distractor quantized vectors $\{\tilde{\mathbf{q}}_{t,j}\}_{j=1}^{N_{\mathrm{neg}}}$ from other masked steps in the same utterance, the contrastive InfoNCE loss (with temperature $\kappa = 0.1$ in the original paper) is:

$$
\mathcal{L}_{\mathrm{InfoNCE}} = -\frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}} \ln \frac{\exp\!\left(\mathrm{sim}(\mathbf{c}_t, \mathbf{q}_t)/\kappa\right)}{\exp\!\left(\mathrm{sim}(\mathbf{c}_t, \mathbf{q}_t)/\kappa\right) + \sum_{j=1}^{N_{\mathrm{neg}}}\exp\!\left(\mathrm{sim}(\mathbf{c}_t, \tilde{\mathbf{q}}_{t,j})/\kappa\right)}
\tag{2-21}
$$

**Minimal hand-worked example and degenerate-limit check**. Set dimension $D = 4$, distractors $N_{\mathrm{neg}} = 3$, and temperature $\kappa = 0.1$:

- **Perfect alignment**: Let $\mathbf{c}_t = \mathbf{q}_t = (1, 0, 0, 0)^\top$ and let the three negatives be the other three orthonormal basis vectors. Positive similarity is $1$ and negative similarities are $0$, giving scaled logits $(10, 0, 0, 0)$. Plugging into Eq. (2-21) gives $\mathcal{L} = \ln(1 + 3 e^{-10}) \approx 0.000136\ \mathrm{nats}$.
- **Orthogonal degenerate limit**: If $\mathbf{c}_t$ is orthogonal to both positive and negative targets ($\mathrm{sim} = 0$), every exponential equals $1$; for any temperature $\kappa$, the loss collapses exactly to the uniform-guessing entropy:

$$
\mathcal{L}_{\mathrm{InfoNCE}}^{\mathrm{orth}} = -\ln\frac{1}{1 + N_{\mathrm{neg}}} = \ln(1 + N_{\mathrm{neg}})
\tag{2-22}
$$

For $N_{\mathrm{neg}} = 3$, $\ln 4 \approx 1.386294\ \mathrm{nats}$, matching `E02-10` digit for digit (aligned loss $0.000136$, orthogonal loss $1.386294$, limit error $0.0$). Moreover, wav2vec 2.0 requires an auxiliary codebook diversity loss to prevent product-quantizer collapse, and in-utterance sampling can mistakenly treat another frame of the same phoneme as a negative (false negatives). Downstream CTC fine-tuning and greedy/beam decoding on pretrained wav2vec 2.0 backbones are covered in Chapter 5.

**HuBERT iterative offline clustering and masked prediction** (`arXiv:2106.07447`). HuBERT keeps the exact same 50 Hz seven-layer CNN and Transformer backbone as wav2vec 2.0, yet eliminates online quantizer collapse and false-negative conflicts through a cleaner iterative recipe:

1. **Iteration 1**: Run offline $k$-means ($K = 100$) on 39-dimensional MFCC features of unlabeled speech to produce frame-level pseudo-labels $z_t$.
2. **Iteration 2 and beyond**: Extract intermediate Transformer features (e.g., layer 6 or 9 of HuBERT Base) from the previous iteration and re-cluster ($K = 500$), yielding pseudo-labels with far higher phoneme purity than MFCCs.
3. **Masked prediction objective**: Compute scaled cosine cross-entropy (temperature $T_{\mathrm{hub}} = 0.1$, following `N5`) solely over masked positions $t \in \mathcal{M}$ between projected context $\mathbf{W}_p \mathbf{c}_t$ and the $K$ cluster embeddings $\{\mathbf{e}_c\}_{c=1}^K$:

$$
\mathcal{L}_{\mathrm{HuBERT}} = -\frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}} \ln \frac{\exp\!\left(\mathrm{sim}(\mathbf{W}_p \mathbf{c}_t, \mathbf{e}_{z_t})/T_{\mathrm{hub}}\right)}{\sum_{c=1}^{K}\exp\!\left(\mathrm{sim}(\mathbf{W}_p \mathbf{c}_t, \mathbf{e}_c)/T_{\mathrm{hub}}\right)}
\tag{2-23}
$$

Evaluating the loss exclusively on masked positions is critical. Including unmasked frames allows the model to score well simply by memorizing the local front-end mapping without learning cross-frame linguistic context. Restricting supervision to hidden contiguous spans forces the Transformer to perform both **acoustic modeling** and **implicit phonemic language modeling** simultaneously.

<a name="sec-2-3-3"></a>

### 2.3.3 Speech Backbone Taxonomy: WavLM, w2v-BERT 2.0, BEST-RQ, Whisper, and AuT

Building on wav2vec 2.0 and HuBERT, speech and omni-modal encoders branched into three complementary lines, each occupying a clear engineering niche:

- **WavLM (Microsoft, `arXiv:2110.13900`)**: Extends HuBERT with **utterance-mixing denoising pre-training** (adding interfering speakers and noise while predicting only the primary speaker's clean pseudo-labels) and **gated relative position bias**. Excelling across ASR, speaker identity, and paralinguistics, it became the go-to semantic teacher for Mimi, FocalCodec, and ZipCodec (Chapter 3).
- **w2v-BERT, BEST-RQ, and Data2Vec 2.0**: **Conformer** (`arXiv:2005.08100`), fusing depthwise convolutions with self-attention, underpins modern speech backbones. w2v-BERT 1.0/2.0 (`arXiv:2108.06209`, `2312.05187`, ~600M) combines contrastive and masked objectives across 143+ languages, backing X-Codec 2.0 and DualCodec. BEST-RQ (`arXiv:2202.01855`) uses a frozen random projection and frozen codebook to prevent collapse; Data2Vec and **Data2Vec 2.0** (`arXiv:2202.03555`, `2212.07525`) regress continuous EMA teacher targets, with v2 encoding only unmasked frames and amortizing teacher passes for $2\text{–}16\times$ faster pre-training.
- **Massively Multilingual Speech SSL**: Scaling beyond English produced a clear multilingual ladder: Meta's **XLS-R** (`arXiv:2111.09296`, 2B wav2vec 2.0, 128 languages) and **MMS** (`arXiv:2305.13516`, 1,000+ languages), **Google USM** (`arXiv:2303.01037`, 2B Conformer + BEST-RQ on 12M hours across 300+ languages), compact open-license **mHuBERT-147** (`arXiv:2406.06371`, 147 languages), CMU/ESPnet's **XEUS** (`arXiv:2407.00837`, 4,000+ languages, 1M+ hours with dereverberation), and **Meta Omnilingual ASR** (`arXiv:2511.09690`, 7B Apache-2.0 SSL spanning 1,600+ languages).
- **Articulatory and Syllabic Speech SSL**: **SPARC** (`arXiv:2406.12998`) decodes speech into 14-channel 50 Hz vocal-tract kinematics plus pitch and loudness for explicit speaker-articulation disentanglement, while **Sylber** (`arXiv:2410.07168`) extracts ~4–5 Hz syllabic embeddings directly from raw audio, bridging SSL toward ultra-low-rate coding (Chapter 3) and clinical/articulatory modeling (Chapter 18).
- **Whisper Encoder, SenseVoice, FastConformer, and AuT**: Whisper (`arXiv:2212.04356`) achieves strong noise robustness via massive weak supervision—`v3-turbo` keeps the 32-layer encoder while trimming the decoder to 4 layers (809M)—yet remains bound to 30 s zero-padding. Importantly, **Whisper-AT** (`arXiv:2307.03183`) showed that Whisper's frozen encoder still retains rich environmental sound cues (supporting strong AudioSet tagging with a tiny frozen-backbone head); non-speech cues are filtered mainly by the ASR text-decoding bottleneck rather than erased inside the encoder. SenseVoice (`arXiv:2407.04051`) adds paralinguistic heads; FastConformer (`arXiv:2305.05084`) applies $8\times$ depthwise-separable Conv2D for cache-aware streaming; Qwen3-Omni's **AuT** (`arXiv:2509.17765`, ~0.6B) trains from scratch on 20M hours of mixed audio to emit native 12.5 Hz features.

| Encoder Family | Pre-Training Supervision | Input $\to$ Native Rate | Primary Strengths | Typical Downstream Role & Structural Limits |
|---|---|---|---|---|
| **HuBERT** | Iterative offline $k$-means masked CE | 16 kHz PCM $\to$ 50 Hz | Phoneme separation, textless speech modeling | GSLM and SpeechTokenizer teacher; non-streaming, weak on non-speech |
| **WavLM** | Masked CE + mixed-speaker denoising | 16 kHz PCM $\to$ 50 Hz | Full-stack speech (ASR + speaker + overlap robustness) | Preferred Mimi / FocalCodec semantic teacher; non-streaming, not general SFX |
| **w2v-BERT 2.0** | Contrastive + masked dual-objective Conformer | 16 kHz Fbank $\to$ 50 Hz | Cross-lingual semantics across 143+ languages | Semantic trunk for X-Codec 2.0 / DualCodec; relatively large (~600M) |
| **BEST-RQ / USM / Omnilingual** | Frozen random projection or massive multilingual SSL | 16 kHz Mel/PCM $\to$ 25–50 Hz | 300–4,000+ languages, multi-million-hour scaling | USM / XEUS / Omnilingual ASR (7B); compute-heavy, typically non-causal |
| **SPARC / Sylber** | Vocal-tract kinematics / syllabic SSL segmentation | 16 kHz PCM $\to$ 50 Hz / 4–5 Hz | Interpretable articulatory coding & ultra-low-rate syllables | Bridges low-rate codecs and clinical speech; not built for general SFX |
| **Whisper Encoder** | Large-scale weakly supervised multilingual ASR/ST | 16 kHz Mel $\to$ 50 Hz | Noise/accent robustness; frozen encoder retains ambient cues | Starting point for many LALMs; 30 s padding, ASR top bottleneck filters SFX |
| **Qwen3-Omni AuT** | 20M hours mixed speech & general audio | 16 kHz 128-Mel $\to$ 12.5 Hz | Native low frame rate covering speech & general audio | Avoids 30 s padding, dynamic-window streaming; full backbone in Chapter 4 |

<a name="sec-2-3-4"></a>

### 2.3.4 Layerwise Evolution: From Low-Level Acoustics to Mid-to-Upper-Level Linguistics

A common engineering mistake when using self-supervised encoders is pulling the Transformer's **final layer** hidden states by default for downstream clustering or adapters. The **SUPERB** benchmark (`arXiv:2105.01051`) and foundational layerwise probing by **Pasad et al.** (`arXiv:2107.04734`, `2211.03929`) across wav2vec 2.0, HuBERT, and WavLM reveal a consistent inverted-U profile:

1. **Early layers (layers 1–3)**: Still close to the convolutional feature extractor, these layers densely encode local spectral envelopes, pitch $f_0$, channel reverberation, and speaker identity, yielding low phoneme cluster purity.
2. **Mid-to-upper layers (roughly 60%–80% depth, e.g., layers 6–9 of a 12-layer model or layers 15–21 of a 24-layer model)**: Cross-frame attention denoises and disambiguates context while suppressing content-irrelevant speaker variation, so **phoneme and lexical purity peak here**.
3. **Topmost layers (final 1–2 layers)**: To satisfy the pre-training loss (reconstructing masked low-level MFCCs or acoustic cluster IDs), representations bend slightly back toward acoustic targets, often reducing phoneme purity relative to mid-to-upper layers.

In our controlled three-layer synthetic probe `E02-11`, the early layer is speaker-dominated, the middle layer is phoneme-dominated, and the top layer adds target-regression perturbation. Probing all three layers with identical deterministic $k$-means yields a crisp hierarchy: phoneme purity follows early $\to$ mid $\to$ top as **`0.2500 → 1.0000 → 0.7969`** (peaking mid-network and dipping at the top), while speaker purity plunges from **`1.0000`** early to **`0.2500`** mid-network.

![Figure 11: Layerwise evolution of k-means phoneme purity and speaker information across a self-supervised speech encoder](../figures_en/fig11_ch02_kmeans_purity_layers.png)

Keep the two crossing curves in Figure 11 firmly in mind. When downstream tasks target **semantic tokens or ASR**, extract mid-to-upper layers. When tasks require **speaker verification, emotion recognition, or voice cloning**, retain early layers—or adopt SUPERB-style learnable layer-weighted fusion with non-negative normalized weights:

$$
\tilde{\mathbf{h}}_t = \sum_{\ell=1}^{L} w_\ell\, \mathbf{h}_t^{(\ell)}, \qquad w_\ell = \frac{\exp(\lambda_\ell)}{\sum_{j=1}^{L}\exp(\lambda_j)}
\tag{2-24}
$$

In practice, Eq. (2-24) adds only $L$ scalar parameters (such as 24 floats), yet enables a frozen pretrained encoder to shift its effective extraction depth automatically across speaker verification, emotion recognition, and speech transcription.

<a name="sec-2-3-5"></a>

### 2.3.5 [★★ Advanced] General Audio Encoders: BEATs Iterative Acoustic Tokenization, Audio-MAE, and EAT / Dasheng

> **First-Pass Reading Tip**: If you are currently building a speech-only ASR or voice-dialogue pipeline, you may skip ahead to §2.4. If your omni-modal LLM must understand symphonies, kettle whistles, sirens, and layered acoustic scenes, this subsection explains why speech SSL encoders fall short there and how general audio encoders solve the problem.

**Why do speech-only SSL models degrade sharply on music and environmental audio?** Speech is largely monophonic and 1D-sequential: at any instant, typically a single vocal tract dominates, so wav2vec 2.0 and HuBERT slice audio strictly along 1D time frames. Real music and environmental scenes (such as rain overlapping with guitar and barking in AudioSet) are **polyphonic and 2D time-frequency overlapped**, with independent sound sources occupying distinct frequency bands simultaneously. Collapsing all frequency bands into one 1D frame vector mixes those sources together.

General audio encoders therefore adopt the Vision Transformer (ViT) paradigm, splitting 2D log-Mel spectrograms into local $16 \times 16$ time-frequency patches for 2D self-attention. Spanning CNN baselines, ViTs, JEPA, and dedicated music SSL, six complementary paths have emerged:

1. **PANNs, AST, and Audio-MAE**: **PANNs** (`arXiv:1912.10211`) established the large-scale AudioSet CNN tagging baseline; AST (`arXiv:2104.01778`) models 2D Mel patches with a convolution-free pure ViT; Audio-MAE (`arXiv:2207.06405`) reconstructs masked Mel patches at an $80\%$ mask ratio and serves as the general-audio semantic backbone of SemantiCodec (Chapter 3).
2. **BEATs (Microsoft, `arXiv:2212.09058`) and Whisper-AT**: BEATs introduces **iterative audio pre-training**, alternating optimization of a discrete acoustic tokenizer and a masked-label ViT so capacity is not wasted reconstructing background noise; SALMONN pairs Whisper with BEATs in parallel. Complementarily, **Whisper-AT** (`arXiv:2307.03183`) proves that freezing Whisper's encoder with a tiny temporal head yields strong AudioSet tagging, refuting the myth that Whisper erases ambient sound internally.
3. **EAT (`arXiv:2401.03497`) and EMA self-distillation**: Extending Data2Vec 2.0 (`arXiv:2212.07525`) with 2D **inverse block masking**, student $\boldsymbol{\theta}_{\mathrm{stu}}$ sees only sparse visible patches yet regresses both frame-level and utterance-level full representations of EMA teacher $\boldsymbol{\theta}_{\mathrm{tea}}$ ($\eta \in (0.99, 0.9999)$):

$$
\boldsymbol{\theta}_{\mathrm{tea}} \leftarrow \eta\, \boldsymbol{\theta}_{\mathrm{tea}} + (1 - \eta)\, \boldsymbol{\theta}_{\mathrm{stu}}, \qquad
\mathcal{L}_{\mathrm{EAT}} = \mathcal{L}_{\mathrm{frame}}\!\left(\hat{\mathbf{h}}_{\mathcal{M}}^{\mathrm{stu}},\; \bar{\mathbf{h}}_{\mathcal{M}}^{\mathrm{tea}}\right) + \mathcal{L}_{\mathrm{utt}}\!\left(\hat{\mathbf{g}}^{\mathrm{stu}},\; \bar{\mathbf{g}}^{\mathrm{tea}}\right)
\tag{2-25}
$$

4. **Dasheng and CLAP**: Dasheng (`arXiv:2406.06992`) scales general-audio MAE to 1.2B parameters (spawning DashengTokenizer in Chapter 3); contrastive audio-text **CLAP** (`arXiv:2206.04769`, `2211.06687`) and its evaluation metrics are covered in Chapters 7 and 13.
5. **Latent-Prediction JEPA (Audio-JEPA and WavJEPA)**: Joint-Embedding Predictive Architectures predict masked targets in latent space rather than reconstructing noisy spectrogram pixels. **Audio-JEPA** (`arXiv:2507.02915`) applies masked latent prediction to spectrogram patches, while **WavJEPA** (`arXiv:2509.23238`) runs semantic JEPA directly on raw waveforms without discarding phase, unifying speech and environmental audio.
6. **Music SSL and Cross-Modal Music Encoders**: For harmony, rhythm, and long-range musical form, **MERT** (`arXiv:2306.00107`) combines acoustic RVQ-VAE and musical CQT teachers; **MusicFM** (`arXiv:2311.03318`) adapts BEST-RQ to music informatics; **MuQ / MuQ-MuLan** (`arXiv:2501.01108`) pairs Mel-RVQ self-supervision with bilingual EN/ZH music-text alignment; and **CLaMP 2** (`arXiv:2410.13267`) and **CLaMP 3** (`arXiv:2502.10362`) unify audio, MIDI, sheet music, and 100+ languages in one retrieval space (music generation follows in Chapter 8).

---

<a name="sec-2-4"></a>

## 2.4 Five Cross-Modal Projection Adapters and Frame-Rate Compression

Once a continuous encoder outputs 50 Hz features (Whisper, WavLM, BEATs) or 12.5 Hz features (AuT, FastConformer) as $\mathbf{H}_a \in \mathbb{R}^{B \times T' \times d_a}$, can we simply prepend them directly to a text LLM of hidden dimension $d_{\mathrm{llm}}$?

Let us do the **long-audio sequence budget arithmetic** (`E02-16`). Take a **10-minute ($600\ \mathrm{s}$)** recording plus $L_{\mathrm{txt}} = 128$ text prompt tokens fed into a 32-layer, 8-KV-head, head-dim $d_h = 128$, BF16 LLM:

- Raw 16 kHz waveform: $9{,}600{,}000$ samples; 100 Hz log-Mel spectrogram: $60{,}000$ frames.
- Uncompressed 50 Hz Whisper output: $T' = 30{,}000$ vectors, total length $30{,}128$, requiring $9.08 \times 10^8$ self-attention pairs per layer and $3{,}766.0\ \mathrm{MiB}$ of KV cache.
- Downsampled $4\times$ to **12.5 Hz**: $T_a = 7{,}500$ tokens, cutting self-attention pairs by **$15.6\times$** and KV cache to $953.5\ \mathrm{MiB}$.
- Compared with spoken English text for the same clip (~2.5 tokens/s): only about **$1{,}500$ text tokens**—even at 12.5 Hz, audio remains roughly $5\times$ denser than text.

This defines the core mission of a cross-modal projection adapter (Connector / Projector): compressing continuous encoder outputs $\mathbf{H}_a \in \mathbb{R}^{B \times T' \times d_a}$ into LLM-compatible low-rate embeddings $\mathbf{Z}_a = g_{\mathrm{conn}}(\mathbf{H}_a) \in \mathbb{R}^{B \times T_a \times d_{\mathrm{llm}}}$ while retaining semantics and key paralinguistic cues, enabling efficient autoregressive decoding under Paradigm B (continuous encoder + adapter $\to$ text LLM):

$$
P(\mathbf{y}_{\mathrm{txt}} \mid \mathbf{X}_{\mathrm{mel}}, \mathbf{p}) = \prod_{i=1}^{L_y} P_\theta\!\left(y_i \mid y_{<i},\; g_{\mathrm{conn}}\!\left(f_{\mathrm{enc}}(\mathbf{X}_{\mathrm{mel}})\right),\; \mathbf{E}(\mathbf{p})\right)
\tag{2-26}
$$

Around Eq. (2-26), research and industry have developed **five distinct adapter topologies**. Every one of the five modules is implemented in pure NumPy inside `ssl_kmeans_projector.py`.

![Figure 97: Topological comparison of five cross-modal projection adapters connecting continuous audio encoders to LLMs](../figures_en/fig97_concept_five_adapters.png)

When reading Figure 97, follow the structural progression from fixed-stride local stacking, to windowed attention summarization, to content-adaptive variable-rate emission, and finally to external gated cross-attention injection. Notice how each design trades off sequence length against temporal alignment.

<a name="sec-2-4-1"></a>

### 2.4.1 Type 1: Frame-Stack MLP

**Mechanism and exact tensor operations**. This is the simplest topology, yet it became the dominant baseline in SLAM-ASR (`arXiv:2402.08846`), LTU (`arXiv:2305.10790`), Ultravox, and Audio Flamingo 3 (`arXiv:2507.08128`). Without recurrence or attention, it concatenates $r$ consecutive frames along the channel dimension (zero-padding any trailing remainder) and projects them to $d_{\mathrm{llm}}$ via a two-layer GELU or SwiGLU MLP:

$$
\tilde{\mathbf{H}} = \operatorname{Reshape}\!\left(\mathbf{H}_a,\; \left[B,\; \lceil T'/r \rceil,\; r d_a\right]\right), \qquad
\mathbf{Z}_a = \sigma\!\left(\tilde{\mathbf{H}}\mathbf{W}_1 + \mathbf{b}_1\right)\mathbf{W}_2 + \mathbf{b}_2 \in \mathbb{R}^{B \times \lceil T'/r \rceil \times d_{\mathrm{llm}}}
\tag{2-27}
$$

Here $\mathbf{W}_1 \in \mathbb{R}^{(r d_a) \times d_{\mathrm{mid}}}$ and $\mathbf{W}_2 \in \mathbb{R}^{d_{\mathrm{mid}} \times d_{\mathrm{llm}}}$. On a 50 Hz encoder, $r = 4$ yields $12.5\ \mathrm{Hz}$; Ultravox applies $r = 8$ atop Whisper-v3-turbo to drop directly to **$6.25\ \mathrm{Hz}$**. In `E02-12`, an input tensor of shape `(2, 100, 16)` stacked with $r = 4$ reshapes to `(2, 25, 64)` and projects to `(2, 25, 24)`.

**Engineering trade-offs**. Frame-Stack MLP keeps parameter count modest, optimizes smoothly, and strictly preserves chronological frame order; SLAM-ASR showed it matches far heavier Q-Formers on speech recognition. Its main limitation is non-overlapping hard blocking, leaving all cross-block interaction to the downstream LLM self-attention layers.

<a name="sec-2-4-2"></a>

### 2.4.2 Type 2: Strided Conv1D and Average-Pooling Downsampling (Strided Conv1D / AvgPool)

**Mechanism and exact tensor operations**. Representative systems include Qwen-Audio (`arXiv:2311.07919`) and Qwen2-Audio (`arXiv:2407.10759`, stride-2 average pooling from 50 Hz to 25 Hz plus linear projection), Qwen3-Omni AuT ($8\times$ Conv2D stem for native 12.5 Hz), and Voxtral Realtime (causal stride-4 pooling from 50 Hz to 12.5 Hz). Given $\mathbf{H}_a \in \mathbb{R}^{B \times T' \times d_a}$, kernel width $k$, stride $r$, and weights $\mathbf{W}_{\mathrm{conv}} \in \mathbb{R}^{d_{\mathrm{llm}} \times d_a \times k}$, strided 1D convolution computes:

$$
\mathbf{Z}_a[b, t, o] = b_o + \sum_{c=1}^{d_a}\sum_{u=0}^{k-1} W_{\mathrm{conv}}[o, c, u]\, \mathbf{H}_a^{\mathrm{pad}}[b,\; r t + u,\; c], \qquad T_a = \left\lfloor \frac{T' + p_L + p_R - k}{r} \right\rfloor + 1
\tag{2-28}
$$

Unlike frame stacking, choosing $k > r$ (e.g., $k = 5, r = 4$) introduces smooth overlap between adjacent output tokens, softening block-boundary artifacts. Setting left-only padding $p_L = k - 1, p_R = 0$ enforces strict causality for streaming. In `E02-12`'s causality probe, adding a $+10.0$ perturbation to every input frame from index 41 onward produces an exact **$0.0$** change across the first 11 causal output frames (which depend only on indices $\le 40$).

<a name="sec-2-4-3"></a>

### 2.4.3 Type 3: Window-Level Q-Former Cross-Attention Resampling (Window Q-Former)

**Mechanism and exact tensor operations**. Originating in **BLIP-2** (`arXiv:2301.12597`)—alongside **Flamingo**'s (`arXiv:2204.14198`) **Perceiver Resampler**—a global Q-Former summarizes variable-length inputs into a fixed set of learnable query vectors. Applied to whole audio clips, however, those queries become diluted once inference runs far longer than training clips, causing **length-generalization collapse**.

SALMONN (`arXiv:2310.13289`) resolves this with a window-level Q-Former. It partitions concatenated 50 Hz Whisper + BEATs features into $M_w = \lceil T' / W \rceil$ fixed windows $\mathbf{H}_a^{(w)} \in \mathbb{R}^{W \times d_a}$ (typically $W = 17$ frames, $\approx 0.34\ \mathrm{s}$), runs independent cross-attention with $N_q$ learnable queries $\mathbf{Q} \in \mathbb{R}^{N_q \times d_q}$ inside each window, and concatenates the outputs sequentially:

$$
\begin{aligned}
\mathbf{Z}_a^{(w)} &= \operatorname{Softmax}\!\left(\frac{\mathbf{Q}\left(\mathbf{H}_a^{(w)}\mathbf{W}_K\right)^\top}{\sqrt{d_q}}\right)\left(\mathbf{H}_a^{(w)}\mathbf{W}_V\right)\mathbf{W}_O \in \mathbb{R}^{N_q \times d_{\mathrm{llm}}}, \\
\mathbf{Z}_a &= \operatorname{Concat}_{w=1}^{M_w}\!\left(\mathbf{Z}_a^{(w)}\right) \in \mathbb{R}^{B \times (M_w N_q) \times d_{\mathrm{llm}}}
\end{aligned}
\tag{2-29}
$$

**Numerical example and trade-offs**. With $W = 17$ and $N_q = 1$, 102 frames (2.04 s) compress into $M_w = 6$ tokens—a $17\times$ reduction to an effective rate of **$2.94\ \mathrm{Hz}$** (`E02-13`). A 10-minute clip produces just $1{,}765$ tokens, comparable to plain text.

The cost of extreme compression is **intra-window temporal blurring**. If two rapid syllables or a brief interruption occur within one $0.34\ \mathrm{s}$ window, a single query blends their exact timestamps together. Window Q-Formers excel at long-audio comprehension and summarization, but are poorly suited to millisecond timestamp alignment or full-duplex barge-in control.

<a name="sec-2-4-4"></a>

### 2.4.4 Type 4: CIF / C-Former Content-Adaptive Soft Integration (Adaptive Variable Rate)

**Physical intuition**. The first three adapters downsample on a **fixed clock**: whether a speaker rattles off a tongue-twister or pauses silently for three seconds, they emit tokens at the same rate—wasting context on silence while cramping rapid consonant clusters.

Drawing on **Continuous Integrate-and-Fire (CIF)** from end-to-end ASR (Dong & Xu, `arXiv:1905.11235`), the **C-Former** (CIF + Transformer) in X-LLM (`arXiv:2305.04160`) acts like a spiking neuron's membrane potential. Each frame contributes an information-density weight $\alpha_t \in (0, 1)$—near zero during silence and larger during active speech—and whenever the accumulated charge crosses threshold $\beta_{\mathrm{cif}}$ (typically $\beta_{\mathrm{cif}} = 1.0$), the unit fires one word-aligned fused vector.

**Step-by-step mathematical derivation**. For continuous features $\mathbf{h}_t \in \mathbb{R}^{d_a}$ ($t = 1, \dots, T'$), predict per-frame weights $\alpha_t = \sigma(\mathbf{w}_\alpha^\top \mathbf{h}_t + b_\alpha) \in (0, 1)$. Maintain scalar accumulator $a$ and vector accumulator $\mathbf{c}$ (both initialized to 0) and scan frame by frame:

$$
\begin{aligned}
&\text{if } a + \alpha_t < \beta_{\mathrm{cif}}: \quad a \leftarrow a + \alpha_t, \qquad \mathbf{c} \leftarrow \mathbf{c} + \alpha_t \mathbf{h}_t, \\
&\text{if } a + \alpha_t \ge \beta_{\mathrm{cif}}: \quad \alpha_{t,1} = \beta_{\mathrm{cif}} - a, \quad \alpha_{t,2} = \alpha_t - \alpha_{t,1}, \\
&\qquad\qquad\qquad\quad \mathbf{z}_j = \frac{1}{\beta_{\mathrm{cif}}}\left(\mathbf{c} + \alpha_{t,1}\mathbf{h}_t\right)\mathbf{W}_p, \quad
a \leftarrow \alpha_{t,2}, \quad \mathbf{c} \leftarrow \alpha_{t,2}\mathbf{h}_t
\end{aligned}
\tag{2-30}
$$

When $\beta_{\mathrm{cif}} = 1.0$, every firing sums weights to exactly 1, so the pre-projection vector $\mathbf{c} + \alpha_{t,1}\mathbf{h}_t$ is strictly a **convex combination** of contributing frames, while boundary frames split smoothly as $(\alpha_{t,1}, \alpha_{t,2})$ across adjacent tokens—making the operator differentiable almost everywhere with respect to $\alpha_t$. Because every weight $\alpha_t$ is either consumed by a firing (cost $\beta_{\mathrm{cif}}$) or left in the trailing remainder $a_{\mathrm{rem}} \in [0, \beta_{\mathrm{cif}})$, an exact **weight conservation theorem** holds:

$$
\tilde{L}\,\beta_{\mathrm{cif}} + a_{\mathrm{rem}} = \sum_{t=1}^{T'} \alpha_t, \qquad \tilde{L} = \left\lfloor \frac{1}{\beta_{\mathrm{cif}}}\sum_{t=1}^{T'} \alpha_t \right\rfloor
\tag{2-31}
$$

**Minimal hand-worked example** (matching `E02-14` exactly). Take a 10-frame sequence with weights: 3 silent frames $(0.05, 0.05, 0.05)$, word 1 at frames 3–5 $(0.40, 0.50, 0.30)$, 2 silent frames $(0.05, 0.05)$, and word 2 at frames 8–9 $(0.60, 0.70)$, with $\beta_{\mathrm{cif}} = 1.0$:

- $t = 0, 1, 2$: $a$ rises $0.05 \to 0.10 \to 0.15 < 1$ (silence does not fire);
- $t = 3$: $a = 0.55 < 1$; at $t = 4$, $0.55 + 0.50 = 1.05 \ge 1$, triggering the **first firing at $t = 4$** (split $0.45 / 0.05$), leaving $a \leftarrow 0.05$;
- $t = 5, 6, 7$: $a$ rises $0.35 \to 0.40 \to 0.45 < 1$ (mid-utterance pause does not fire);
- $t = 8$: $0.45 + 0.60 = 1.05 \ge 1$, triggering the **second firing at $t = 8$** (split $0.55 / 0.05$), leaving $a \leftarrow 0.05$;
- $t = 9$: $a = 0.05 + 0.70 = 0.75 < 1$; scan ends.

Checking Eq. (2-31): total weight $\sum \alpha_t = 2.75$, emitted tokens $\tilde{L} = 2$ (indices `[4, 8]`), remainder $a_{\mathrm{rem}} = 0.75$, and $2 \times 1.0 + 0.75 = 2.75$ (conservation error exact $0.0$).

CIF adapts output rates to speaking speed (~2.5–4 Hz), yet suffers from **train-inference length-scaling mismatch**. Training typically normalizes $\alpha_t$ against ground-truth target text length, whereas inference lacks a reference length; under loud noise or long pauses, tiny positive biases in $\alpha_t$ accumulate into ghost firings (hallucinated tokens).

<a name="sec-2-4-5"></a>

### 2.4.5 Type 5: Gated Cross-Attention (`XATTN-Dense`)

**Mechanism and exact tensor operations**. All four preceding adapters prepend audio vectors directly into the LLM self-attention sequence, so self-attention compute and KV cache grow with audio duration.

Following **Flamingo** (`arXiv:2204.14198`), Audio Flamingo 1 (`arXiv:2402.01831`) and Audio Flamingo 2 (`arXiv:2503.03983`) keep audio features $\mathbf{Z}_a \in \mathbb{R}^{B \times T_a \times d_{\mathrm{llm}}}$ **outside the self-attention trunk**, injecting them at interleaved layers into text hidden states $\mathbf{X}_{\mathrm{txt}}^{(\ell)}$ via hyperbolic-tangent gated cross-attention:

$$
\mathbf{Y}_{\mathrm{txt}}^{(\ell)} = \mathbf{X}_{\mathrm{txt}}^{(\ell)} + \tanh(\gamma_\ell)\,\operatorname{Softmax}\!\left(\frac{\left(\mathbf{X}_{\mathrm{txt}}^{(\ell)}\mathbf{W}_Q\right)\left(\mathbf{Z}_a\mathbf{W}_K\right)^\top}{\sqrt{d_k}}\right)\left(\mathbf{Z}_a\mathbf{W}_V\right)\mathbf{W}_O
\tag{2-32}
$$

**Zero-initialization identity limit**. Initializing the scalar gate to $\gamma_\ell = 0$ yields $\tanh(0) = 0$, so Eq. (2-32) collapses identically to $\mathbf{Y}_{\mathrm{txt}}^{(\ell)} \equiv \mathbf{X}_{\mathrm{txt}}^{(\ell)}$ (maximum difference exact $0.0$ in `E02-15`). Even with a frozen LLM, step 0 injects zero random noise into the text backbone, preventing cold-start gradient shock and catastrophic forgetting of text capabilities.

An even stronger benefit is **decoupling long-audio complexity**. Compare total attention pairs for prefix concatenation versus gated cross-attention:

$$
C_{\mathrm{prefix}} = (L_{\mathrm{txt}} + T_a)^2, \qquad
C_{\mathrm{xattn}} = L_{\mathrm{txt}}^2 + L_{\mathrm{txt}}\, T_a
\tag{2-33}
$$

Under prefix concatenation, self-attention KV cache scales linearly with total length; downsampling a 50 Hz sequence by factor $r$ reduces KV cache and compute asymptotically by:

$$
\frac{\mathrm{KV}_{\mathrm{raw}}}{\mathrm{KV}_{r}} = \frac{T' + L_{\mathrm{txt}}}{T'/r + L_{\mathrm{txt}}} \xrightarrow{T' \gg L_{\mathrm{txt}}} r, \qquad
\frac{C_{\mathrm{raw}}}{C_{r}} \xrightarrow{T' \gg L_{\mathrm{txt}}} r^2
\tag{2-34}
$$

Under gated cross-attention, **text self-attention KV cache stays completely independent of audio length $T_a$**. In `E02-16`'s 10-minute ($600\ \mathrm{s}$) benchmark ($L_{\mathrm{txt}} = 128$), the five adapters compare as follows:

| Adapter Configuration (10-min audio, 50 Hz encoder, $L_{\mathrm{txt}}=128$) | Audio Tokens $T_a$ | Effective Rate (Hz) | Attention Pairs | Compute Reduction vs. Raw 50 Hz | Self-Attn KV Cache (MiB) |
|---|---|---|---|---|---|
| Uncompressed raw 50 Hz prefix | $30{,}000$ | $50.00$ | $9.08 \times 10^8$ | $1.0\times$ | $3{,}766.0$ |
| **1. Frame-Stack MLP ($r=4$)** | $7{,}500$ | $12.50$ | $5.82 \times 10^7$ | $15.6\times$ | $953.5$ |
| **1b. Frame-Stack MLP ($r=8$, Ultravox style)** | $3{,}750$ | $6.25$ | $1.50 \times 10^7$ | $60.4\times$ | $484.8$ |
| **2. Strided Conv1D ($s=4$)** | $7{,}500$ | $12.50$ | $5.82 \times 10^7$ | $15.6\times$ | $953.5$ |
| **3. Window Q-Former ($W=17, N_q=1$)** | $1{,}765$ | $2.94$ | $3.58 \times 10^6$ | $253.3\times$ | $236.6$ |
| **4. CIF / C-Former (adaptive $\sim 3.5\ \mathrm{Hz}$)** | $2{,}100$ | $3.50$ | $4.96 \times 10^6$ | $182.9\times$ | $278.5$ |
| **5. Gated Cross-Attention (12.5 Hz KV)** | $7{,}500$ (external) | $12.50$ | **$9.76 \times 10^5$** | **$929.7\times$** | **$16.0$** |

![Figure 12: Token count, self-attention pairs, and KV-cache compression across five adapters for a 10-minute audio clip](../figures_en/fig12_ch02_projector_compression.png)

Figure 12 highlights the dramatic memory advantage of gated cross-attention on 10-minute audio: text self-attention KV cache locks at 16.0 MiB while attention pairs drop nearly a thousandfold. Remarkably, NVIDIA still retired cross-attention in **Audio Flamingo 3** (`arXiv:2507.08128`) and returned to a plain **MLP projector**.

Deep cross-modal reasoning and native dialogue drove that shift. When audio tokens sit outside self-attention, they cannot participate directly in multi-hop interleaved text-vision-audio reasoning across every LLM layer, nor scale cleanly to streaming voice dialogue and acoustic chain-of-thought (Chapter 7). Industry practice has therefore converged on the balanced recipe of a 12.5 Hz or 6.25 Hz low-rate encoder paired with a lightweight MLP or strided convolution.

![Figure 13: Frame-rate convergence across major speech and omni-modal encoders and adapters](../figures_en/fig13_ch02_audio_encoder_rates.png)

Figure 13 traces the macro frame-rate convergence of continuous front-ends and adapters from 2020 through 2026: starting from 100 Hz Mel spectrograms and 50 Hz SSL encoders, stepping through 25 Hz, and converging onto **12.5 Hz (80 ms/frame)** for real-time full-duplex streaming alongside **6.25 Hz (160 ms/frame)** for ultra-long contexts and low-cost inference.

> **Omni Vision-Audio Bridge: Pairing Audio Encoders with Vision Encoders (SigLIP 2 / Qwen-ViT)**. In full omni-modal LLMs, these 12.5–25 Hz audio encoders run alongside dynamic-resolution vision encoders inside one shared backbone—such as **SigLIP 2** (`arXiv:2502.14786`, native aspect-ratio NaFlex in MiniCPM-o 4.5 and Gemma 4) or **Qwen-ViT** (`arXiv:2509.17765`, dynamic spatiotemporal patching in Qwen3-Omni). Token rates differ by orders of magnitude: spoken text runs at roughly $2.5\text{–}4\ \mathrm{tokens/s}$, low-rate audio at $12.5\text{–}25\ \mathrm{tokens/s}$, and $2\ \mathrm{fps}$ video after spatial merging at $130\text{–}500\ \mathrm{tokens/s}$. Chapter 4 §4.3 details 3D TMRoPE audio-visual synchronization, while Chapter 10a §10a.4 addresses modality loss reweighting so dense video gradients do not overwhelm sparse audio gradients during pre-training.

---

<a name="sec-2-5"></a>

## 2.5 Failure Boundaries, Encoder Selection, and 16 Exercises (E02-01 to E02-16)

<a name="sec-2-5-1"></a>

### 2.5.1 Master Ledger of One-Sentence Falsifiable Failure Boundaries

Before shipping any front-end or adapter from this chapter to production, audit it against these seven falsifiable checks:

1. **Mel scale and normalization mismatch**: Mixing HTK unit-peak and Slaney area-normalized features between training and inference immediately shifts the white-noise high-to-low energy ratio by $6.5\times$ ($+8.1\ \mathrm{dB}$), causing measurable recognition degradation without altering weights.
2. **Ultra-low Mel channel collapse**: Dropping below 8 Mel channels inflates log-spectral distance by more than $+21\ \mathrm{dB}$ relative to 40 bands, blending adjacent formants and harmonics so no downstream linear pseudoinverse can restore vowel separability.
3. **Pseudo-causal streaming lookahead leak**: Leaving even one centered convolution or block-bidirectional attention layer inside a purportedly streaming encoder or adapter produces a measurable non-zero shift in current or past outputs whenever future input frames are modified.
4. **Speech-only encoder out-of-domain limits**: Deploying speech-transcribed or speech-SSL encoders (Whisper/HuBERT) alone on polyphonic music or layered ambient scenes hits a structural ceiling—even though `Whisper-AT` (`arXiv:2307.03183`) showed Whisper's frozen encoder retains ambient cues, 1D framing and ASR top-layer bottlenecks still require pairing with 2D general-audio or music encoders.
5. **Extracting the wrong SSL top layer**: Pulling final-layer features instead of 60%–80% mid-to-upper layers for semantic clustering or distillation typically lowers phoneme purity due to top-layer reversion toward acoustic reconstruction targets.
6. **Temporal blurring in high-compression window adapters**: Giving a Window Q-Former a span wider than $0.3\ \mathrm{s}$ with only one query per window irreversibly merges onset/offset timestamps of rapid events, disqualifying it for word timestamps or millisecond barge-in.
7. **CIF inference length-scaling mismatch**: Running unconstrained CIF on noisy audio or extended silence allows small positive biases in $\alpha_t$ to integrate past $\beta_{\mathrm{cif}}$, triggering hallucinated ghost tokens.

<a name="sec-2-5-2"></a>

### 2.5.2 Engineering Selection Matrix: Pairing Encoders and Adapters Across Scenarios

Combining the math and cost analyses from §§2.1–2.4, the matrix below provides recommended starting pairings for five representative workloads (quantitative benchmarks and the four evaluation red lines reside in Chapter 13):

| Target Application | Recommended Front-End & Encoder | Recommended Adapter | Target Rate | Key Trade-Offs & Cross-Chapter Links |
|---|---|---|---|---|
| **High-accuracy multilingual ASR & LLM-ASR** | Whisper-v3-turbo / SenseVoice / FastConformer | Frame-Stack MLP ($r=4$ or $r=5$) or LFR | 10–16.7 Hz | Preserves frame alignment, simple and stable training; decoding & post-ASR in Chapter 5 |
| **General audio understanding (speech + music + SFX)** | Qwen3-Omni AuT or Whisper + BEATs / EAT dual-path | Lightweight MLP / Strided Conv (or Window Q-Former for very long clips) | 3–12.5 Hz | 2D spectrogram patches cover polyphonic ambient blind spots; reasoning & CoT in Chapter 7 |
| **Low-latency streaming ASR & full-duplex voice** | Voxtral Realtime causal encoder / causal FastConformer | Strictly causal Strided Conv1D / causal pooling | 12.5 Hz (80 ms) | Zero future lookahead honors strict causal streaming floor; full-duplex scheduling in Chapters 9–10 |
| **Ultra-long audio QA (10 min to multi-hour)** | AuT dynamic window / sliding CLAP / chunked Whisper | High-ratio MLP ($r=8$) / Window Q-Former / XATTN-Dense | 2.9–6.25 Hz | Controls KV cache and quadratic self-attention explosion; serving optimizations in Chapter 12 |
| **Semantic teacher for discrete audio codecs** | Frozen WavLM (mid-upper layers) or w2v-BERT 2.0 / SenseVoice | Layer-weighted fusion or direct mid-layer tap | 25–50 Hz | Tap the 60%–80% phoneme-purity peak; codec distillation details in Chapter 3 |

<a name="sec-2-5-3"></a>

### 2.5.3 Sixteen Zero-GPU Hands-On Exercises (`E02-01` to `E02-16`)

Run the following commands from the repository root to reproduce all 16 deterministic experiments on a laptop CPU in ~0.2 s (all kernels live in `codes/chapters/ch02/core/`):

```bash
.venv/bin/python -m codes.chapters.ch02.chapter02_experiments
.venv/bin/python -m codes.chapters.ch02.examples.generate_ch02_audio --check
```

The $16$ exercises below are grouped into two difficulty tiers covering the full pipeline from short-time spectra to cross-modal adapters:

| Study Tier | Exercise IDs | Core Skills | Text Sections |
|---|---|---|---|
| **Core & Foundational Exercises** | [E02-01](#e02-01)–[E02-08](#e02-08) | HTK/Slaney Mel scales, STFT COLA, DCT-II/MFCC, $f_0$ & inversion probes, conv stride/RF & causal lookahead | §§2.1–2.2 |
| **★ Advanced & Frontier Exercises** | [E02-09](#e02-09)–[E02-16](#e02-16) | $k$-means++ inertia, InfoNCE orthogonal limit, HuBERT layer purity, five cross-modal adapters & 10-min compute ledger | §§2.3–2.4 |

<a id="e02-01"></a>

#### E02-01: HTK vs. Slaney 80-Band Mel Filterbanks and White-Noise Spectral Tilt

**Problem**: Construct $K_{\mathrm{mel}} = 80$ triangular Mel filterbanks over $[0, 8{,}000]\ \mathrm{Hz}$ at $f_s = 16\ \mathrm{kHz}$ and $N_{\mathrm{fft}} = 512$ under HTK (unit-peak) and Slaney (unit-area) conventions. Using Eqs. (2-2)–(2-4), compute: (1) Mel values at $f = 1{,}000\ \mathrm{Hz}$; (2) filter counts with centers below $1\ \mathrm{kHz}$; (3) the ratio of mean top-quarter to bottom-quarter filter row sums under flat white noise.

**Reference Answer**: Substituting into Eqs. (2-2)–(2-4) and cross-checking numerically:

- **(1) $1\ \mathrm{kHz}$ scale anchors**: HTK yields $2595 \log_{10}(1 + 1000/700) \approx 999.986\ \mathrm{Mel}$; Slaney's linear segment has spacing $200/3\ \mathrm{Hz/Mel}$, landing on exactly $15.0\ \mathrm{Mel}$ at $1\ \mathrm{kHz}$.
- **(2) Sub-$1\ \mathrm{kHz}$ allocation and white-noise tilt**: HTK places $28$ filters below $1\ \mathrm{kHz}$ versus $26$ for Slaney. Because high-frequency triangles span more FFT bins, unit-peak HTK produces a $6.515\times$ high-to-low white-noise energy tilt, whereas area-normalized Slaney ($2 / (f_{b+2} - f_b)$) stays flat at $1.005\times$.

**Physical takeaway**: Never mix HTK and Slaney front-ends across training and inference; feeding unit-peak HTK features into a Slaney-trained Whisper encoder injects over $8\ \mathrm{dB}$ of spurious high-frequency boost.

<a id="e02-02"></a>

#### E02-02: STFT Hann COLA Perfect Reconstruction and Frequency Resolution Grid

**Problem**: On the synthetic $16\ \mathrm{kHz}$, $80$-frame voiced vowel trajectory ($N = 400 + 79 \times 160 = 13{,}040$ samples, $0.815\ \mathrm{s}$), apply real STFT ($N_{\mathrm{fft}} = 400$, hop $H = 160$, Hann window) and WOLA inversion. Find the complex spectrogram shape, maximum absolute interior error on $[400, N-400)$, and frequency bin spacing $\Delta f = f_s / N_{\mathrm{fft}}$ for $N_{\mathrm{fft}} \in \{256, 512, 1024\}$.

**Reference Answer**: Evaluating Eq. (2-1) and the overlap-add interior bound:

- **Spectrogram shape and COLA precision**: Non-negative bins equal $400/2 + 1 = 201$ across $80$ frames, giving shape $201 \times 80$. Inside $[400, N-400)$ where Hann overlap sums constantly, maximum absolute reconstruction error is $3.33 \times 10^{-16}$ (double-precision machine zero).
- **Frequency-resolution grid**: At $16\ \mathrm{kHz}$, $\Delta f$ equals $62.5\ \mathrm{Hz}$ ($N_{\mathrm{fft}} = 256$), $31.25\ \mathrm{Hz}$ ($N_{\mathrm{fft}} = 512$), and $15.625\ \mathrm{Hz}$ ($N_{\mathrm{fft}} = 1024$, rounded to $15.62\ \mathrm{Hz}$ in script output).

**Physical takeaway**: Short windows preserve crisp plosive transients at coarse frequency spacing, while long windows resolve dense harmonic spacing at the cost of smearing rapid syllable onsets.

<a id="e02-03"></a>

#### E02-03: Orthonormal Type-II DCT and 39D MFCC Covariance Decorrelation

**Problem**: From the $80$-frame $16\ \mathrm{kHz}$ trajectory above, extract a $40$-band Log-Mel spectrogram ($N_{\mathrm{fft}} = 400, H = 160$), build the $40 \times 40$ orthonormal DCT-II matrix $\mathbf{C}$ via Eq. (2-6), and form $39$-dimensional MFCCs ($13$ static + $\Delta$ + $\Delta^2$, $W_\Delta = 2$) via Eq. (2-7). Verify $\|\mathbf{C}\mathbf{C}^\top - \mathbf{I}_{40}\|_{\max}$, the MFCC shape, and the off-diagonal covariance ratio from Eq. (2-8) before and after DCT-II.

**Reference Answer**: Checking matrix orthogonality and covariance energy transfer:

- **Orthonormality and feature shape**: The $40 \times 40$ DCT-II basis satisfies $\max|\mathbf{C}\mathbf{C}^\top - \mathbf{I}_{40}| = 5.06 \times 10^{-15}$. Stacking $13$ static cepstra with first and second deltas produces a $39 \times 80$ matrix.
- **Decorrelation gain**: Under Eq. (2-8), $\rho_{\mathrm{off}}(\mathbf{\Sigma}) = \|\mathbf{\Sigma} - \operatorname{diag}(\mathbf{\Sigma})\|_F / \|\mathbf{\Sigma}\|_F$ drops from $0.9225$ on overlapping $40$-band Log-Mel down to $0.7821$ after the $40$-point DCT-II rotation.

**Physical takeaway**: DCT-II approximates Karhunen–Loève decorrelation for legacy diagonal-covariance GMMs, whereas deep CNNs and Transformers exploit local band adjacency directly and therefore favor raw Log-Mel inputs.

<a id="e02-04"></a>

#### E02-04: Frame Energy, Autocorrelation Pitch Tracking, and 40/8-Band Mel Inversion

**Problem**: On the $0.815\ \mathrm{s}$, $16\ \mathrm{kHz}$ voiced vowel trajectory (ground-truth $f_0(t) = 150 + 25\sin(2\pi \cdot 1.2 t)\ \mathrm{Hz}$), evaluate: (1) mean frame RMS energy ($\mathrm{dB}$, $N_{\mathrm{win}} = 400, H = 160$) via Eq. (2-9); (2) voiced frame ratio and $f_0$ MAE using normalized autocorrelation with parabolic refinement ($N_{\mathrm{win}} = 512, H = 160$) via Eq. (2-10); (3) Log-Spectral Distance ($\mathrm{LSD}$, Eq. (2-11)) after damped pseudo-inverse plus $16$-step Griffin–Lim inversion at $40$ vs. $8$ Mel bands.

**Reference Answer**: Evaluating all three physical probes deterministically:

- **(1) Energy and pitch accuracy**: Mean frame RMS energy is $-12.56\ \mathrm{dB}$. Normalized autocorrelation detects $100\%$ voiced frames (voiced ratio $1.0$) and tracks the modulated pitch trajectory with an MAE of just $0.092\ \mathrm{Hz}$.
- **(2) Mel compression distortion**: Inverting $40$ Mel bands yields an $\mathrm{LSD}$ of $26.428\ \mathrm{dB}$, whereas crushing resolution to $8$ Mel bands degrades $\mathrm{LSD}$ severely to $47.777\ \mathrm{dB}$.

**Physical takeaway**: Triangular Mel pooling and phase discard are strictly lossy; starving the filterbank of channels erases vocal-tract formants and harmonic detail that downstream decoders cannot recover.

<a id="e02-05"></a>

#### E02-05: Seven-Layer Raw-Waveform CNN Stride and Receptive Field in wav2vec 2.0

**Problem**: The shared wav2vec 2.0 / HuBERT / WavLM waveform encoder applies seven `valid` 1D convolutions to $16\ \mathrm{kHz}$ PCM with $(k_\ell, s_\ell, d_\ell)$ equal to $(10, 5, 1)$, four layers of $(3, 2, 1)$, and two layers of $(2, 2, 1)$. Using Eqs. (2-12) and (2-13), derive cumulative stride $S_7$, receptive field $R_7$, output frame rate, and frame overlap duration, and verify agreement with Chapter 0's utility.

**Reference Answer**: Unrolling Eqs. (2-12) and (2-13) from $S_0 = 1, R_0 = 1$:

- **Cumulative stride and rate**: $S_7 = 5 \times 2^6 = 320$ samples, giving a $20.0\ \mathrm{ms}$ hop and $16{,}000 / 320 = 50.0\ \mathrm{Hz}$ frame rate.
- **Receptive field and overlap**: Layer prefix strides are $1, 5, 10, 20, 40, 80, 160$, yielding $R_7 = 1 + 9\cdot 1 + 2(5 + 10 + 20 + 40) + 1(80 + 160) = 400$ samples ($25.0\ \mathrm{ms}$). Frame overlap equals $(400 - 320)/16 = 5.0\ \mathrm{ms}$, matching Chapter 0's receptive-field recurrence exactly.

**Physical takeaway**: The seven-layer waveform stem rediscovers classical speech processing's $25\ \mathrm{ms}$ window / $20\ \mathrm{ms}$ stride quasi-stationary grid while replacing fixed sinusoids with learned filters.

<a id="e02-06"></a>

#### E02-06: Whisper Encoder vs. SenseVoice LFR Frame Rates and Waveform Fields

**Problem**: Both encoders start from $100\ \mathrm{Hz}$, $80$-bin Mel/Fbank spectrograms ($N_{\mathrm{win}} = 400, H = 160$ at $16\ \mathrm{kHz}$). Whisper applies two centered Conv1D layers `[(3, 1, 1), (3, 2, 1)]`; SenseVoice applies Low Frame Rate stacking (window width $m = 7$, stride $n = 6$). Using Eqs. (2-12), (2-13), and (2-17), compute output frame rates, hops, raw-waveform receptive fields ($\mathrm{ms}$), and the stacked SenseVoice LFR channel dimension.

**Reference Answer**: Computing Mel-domain strides and converting back to waveform samples via $R_{\mathrm{wav}} = N_{\mathrm{win}} + (R_{\mathrm{mel}} - 1) H$:

- **Whisper Encoder**: Cumulative stride $2$ produces $50.0\ \mathrm{Hz}$ ($20.0\ \mathrm{ms}$ hop). Mel receptive field is $1 + 2\cdot 1 + 2\cdot 1 = 5$ frames, corresponding to $400 + 4 \times 160 = 1{,}040$ samples ($65.0\ \mathrm{ms}$).
- **SenseVoice LFR**: Stride $6$ reduces rate to $100 / 6 \approx 16.6667\ \mathrm{Hz}$ ($60.0\ \mathrm{ms}$ hop). Stacking $7$ frames spans $400 + 6 \times 160 = 1{,}360$ samples ($85.0\ \mathrm{ms}$) and expands channel width to $7 \times 80 = 560$ dimensions.

**Physical takeaway**: Zero-parameter LFR frame stacking cuts sequence length to one-third of Whisper's before attention even starts, delivering massive offline throughput for non-autoregressive encoders.

<a id="e02-07"></a>

#### E02-07: Qwen3-Omni AuT 2D Downsampling vs. Voxtral Realtime Strict Causality

**Problem**: Both front-ends map $100\ \mathrm{Hz}$ Mel frames ($N_{\mathrm{win}} = 400, H = 160$ at $16\ \mathrm{kHz}$) down to $12.5\ \mathrm{Hz}$. Qwen3-Omni AuT uses three centered Conv2D layers with kernel $(3, 3)$, stride $(2, 2)$, and dilation $(1, 1)$; Voxtral Realtime uses strictly causal Conv1D layers `[(3, 1, 1), (3, 2, 1)]` plus causal pooling `(4, 4, 1)`. Using Eqs. (2-15)–(2-18), find AuT's 2D Mel receptive field and waveform span, plus Voxtral's waveform span and convolutional lookahead.

**Reference Answer**: Analyzing the separable 2D stack and strictly causal 1D stack:

- **Qwen3-Omni AuT**: Temporal stride is $2^3 = 8$ ($12.5\ \mathrm{Hz}$, $80\ \mathrm{ms}$ hop). By Eq. (2-16), both time and frequency Mel receptive fields equal $1 + 2(1 + 2 + 4) = 15$ units, giving raw-waveform span $400 + 14 \times 160 = 2{,}640$ samples ($165.0\ \mathrm{ms}$).
- **Voxtral Realtime**: Cumulative stride $1 \times 2 \times 4 = 8$ also yields $12.5\ \mathrm{Hz}$. Mel receptive field is $1 + 2\cdot 1 + 2\cdot 1 + 3\cdot 2 = 11$ frames, spanning $400 + 10 \times 160 = 2{,}000$ samples ($125.0\ \mathrm{ms}$). Because every layer pads solely on the left, convolutional future lookahead is strictly $0.0\ \mathrm{ms}$.

**Physical takeaway**: Matching output frame rate ($12.5\ \mathrm{Hz}$) hides a sharp latency divide: centered 2D stems harvest bidirectional local context, while strictly causal stems guarantee zero future-frame delay.

<a id="e02-08"></a>

#### E02-08: Causal vs. Centered Input Spans and Naive Temporal Downsampling Distortion

**Problem**: Consider a $3$-layer Conv1D stack `[(3, 2, 1)] × 3` ($S_3 = 8, R_3 = 15$). (1) Using Eqs. (2-14) and (2-15), find the exact input index span $[n_{\min}(2), n_{\max}(2)]$ at output step $t = 2$ and right lookahead frame count under causal versus centered padding. (2) On the $80$-frame $100\ \mathrm{Hz}$ magnitude spectrogram from `E02-02`, measure relative Frobenius error after naive block averaging to $50\ \mathrm{Hz}$ ($2\times$) and $12.5\ \mathrm{Hz}$ ($8\times$) followed by piecewise repetition.

**Reference Answer**: Computing padding shifts and box-averaging distortion:

- **(1) Causal vs. centered spans at $t = 2$**: Causal padding ($p_\ell^{\mathrm{left}} = 2$) accumulates $P_3 = 2(1 + 2 + 4) = 14$ and zero lookahead ($0$ frames), mapping $t = 2$ strictly to $[16 - 14, 16] = [2, 16]$. Centered padding ($p_\ell^{\mathrm{left}} = 1$) accumulates $P_3 = 7$ and $15 - 1 - 7 = 7$ frames of future lookahead, mapping $t = 2$ to $[9, 23]$.
- **(2) Naive downsampling error**: Box-averaging to $50\ \mathrm{Hz}$ incurs $0.1196$ ($11.96\%$) relative magnitude error, while $8\times$ averaging to $12.5\ \mathrm{Hz}$ jumps to $0.3570$ ($35.70\%$).

**Failure boundary**: Aggressive temporal compression cannot rely on parameter-free frame averaging; learned strided convolutions or channel stacking are required to transfer time resolution into feature channels.

<a id="e02-09"></a>

#### E02-09: Deterministic $k$-means++ Inertia Monotonicity and Four-Vowel Purity

**Problem**: Run deterministic Lloyd's $k$-means with $k$-means++ seeding ($K = 4$, fixed seed `2026`) via Eq. (2-19) on the $80 \times 40$ four-vowel Log-Mel matrix ($20$ consecutive frames per vowel). Verify convergence step count, starting and final inertia, strict monotonic non-increase across steps, and cluster purity via Eq. (2-20) against the ground-truth vowel labels.

**Reference Answer**: Checking Lloyd's alternating minimization invariant and vowel separation:

- **Monotonic convergence**: Because each assignment and centroid update minimizes Euclidean squared error, inertia is guaranteed non-increasing. On the $40$-dimensional vowel trajectories, the run converges in $3$ steps as inertia falls strictly monotonically from $19{,}467.87$ to $7{,}392.66$.
- **Vowel cluster purity**: Summing majority-vowel counts across all $4$ clusters via Eq. (2-20) gives purity $0.70$ ($70\%$ of frames align with their cluster's dominant vowel).

**Physical takeaway**: Unsupervised $k$-means on raw Mel features captures coarse vowel formant clusters well enough to bootstrap HuBERT Iteration 1, though pitch variation and vowel transitions cap acoustic purity.

<a id="e02-10"></a>

#### E02-10: wav2vec 2.0 Masked Contrastive InfoNCE and the Orthogonal Limit

**Problem**: Evaluate wav2vec 2.0's masked contrastive InfoNCE loss in Eq. (2-21) with $N_{\mathrm{neg}} = 3$ distractors and temperature $\kappa = 0.1$ under two reference geometries: (1) context perfectly aligned with the positive target ($\mathrm{sim} = 1.0$) and orthogonal to all $3$ negatives ($\mathrm{sim} = 0.0$); (2) context orthogonal to both positive and negative vectors, verifying exact convergence to Eq. (2-22)'s $\ln(1 + N_{\mathrm{neg}})$ limit.

**Reference Answer**: Scaling cosine similarities by $1 / \kappa = 10$ inside the cross-entropy objective:

- **(1) Aligned geometry**: Logits are $[10, 0, 0, 0]$, yielding $-\ln\!\frac{e^{10}}{e^{10} + 3} = \ln(1 + 3e^{-10}) \approx 0.000136\ \mathrm{nats}$.
- **(2) Orthogonal degenerate limit**: All four logits equal $0$, producing uniform probability $1/4$ and exact loss $-\ln(1/4) = \ln 4 \approx 1.386294\ \mathrm{nats}$, with numerical discrepancy $0.0$ against Eq. (2-22).

**Physical takeaway**: The value $\ln(1 + N_{\mathrm{neg}})$ serves as a clean diagnostic floor during pretraining—if loss stalls near this plateau, the encoder has collapsed to uninformative representations.

<a id="e02-11"></a>

#### E02-11: HuBERT Masked Cross-Entropy and Three-Layer Representation Hierarchy

**Problem**: Synthesize $T = 64$ frames crossing $4$ phonemes with $4$ speakers across three layers: an early layer dominated by speaker prototypes ($0.85$ weight), a middle layer dominated by phoneme prototypes ($0.85$ weight), and a noisy top layer ($0.65$ phoneme weight). Compute middle-layer HuBERT masked cross-entropy from Eq. (2-23) (even frames masked, $T_{\mathrm{hub}} = 0.1$) and compare $K = 4$ phoneme and speaker purities across layers.

**Reference Answer**: Tracing layer-wise cluster purity and masked prediction loss:

- **Masked discrete CE**: Because the middle layer strongly concentrates phonetic prototypes, masked prediction cross-entropy across the $32$ masked frames reaches just $0.0111\ \mathrm{nats}$.
- **Dual-axis hierarchy**: From early to middle to top layers, **phoneme purity** rises from $0.25$ to $1.0$ before dipping to $0.7969$ near the output layer. Conversely, **speaker purity** starts at $1.0$ in the early layer and drops to chance level $0.25$ in the middle layer.

**Physical takeaway**: Shallow SSL layers retain speaker timbre while middle-upper layers abstract phonetic content, explaining why codecs and ASR adapters tap 60%–80% depth or learned layer weights in Eq. (2-24).

<a id="e02-12"></a>

#### E02-12: Frame-Stack MLP and Strictly Causal Strided Conv1D Leakage Test

**Problem**: Given encoder features of shape $(B = 2, T' = 100, d_a = 16)$, target dimension $d_{\mathrm{llm}} = 24$, and stride $r = 4$: (1) compute output shapes for a $2$-layer Frame-Stack MLP (hidden width $32$, Eq. (2-27)) and a strictly causal strided Conv1D ($k = 5, r = 4$, Eq. (2-28)); (2) add a $+10.0$ perturbation strictly to future input indices $t \ge 41$ and measure maximum leakage across causal output steps $0$ through $10$.

**Reference Answer**: Checking temporal compression shapes and strict causal boundaries:

- **(1) Output dimensions**: Stacking $r = 4$ frames maps $100 \to 25$ steps, giving MLP output shape $(2, 25, 24)$. Causal Conv1D pads $p_L = k - 1 = 4, p_R = 0$, giving $\lfloor (100 + 4 - 5)/4 \rfloor + 1 = 25$ steps and matching shape $(2, 25, 24)$.
- **(2) Zero future leakage**: Causal output step $10$ reads up to input index $10 \times 4 = 40$, strictly disjoint from perturbed indices $t \ge 41$; measured leakage across steps $0 \dots 10$ is identically $0.0$.

**Physical takeaway**: Injecting a large future step perturbation is the fastest unit test for catching centered-padding bugs or batch-norm future leakage before deploying a streaming adapter.

<a id="e02-13"></a>

#### E02-13: SALMONN-Style Window Q-Former Compression and Attention Normalization

**Problem**: Pass a single utterance of shape $(1, 102, 16)$ through a Window-Level Q-Former as in Eq. (2-29) with window size $W = 17$, $N_q = 1$ shared learnable query ($d_q = 12$), and output dimension $d_{\mathrm{llm}} = 24$. Determine the output tensor shape, temporal compression factor, and sum of cross-attention weights in window $0$.

**Reference Answer**: Applying non-overlapping window partitioning and scaled dot-product attention:

- **Shape and compression ratio**: Dividing $102$ frames by $W = 17$ yields $M_w = 6$ exact windows and $1$ query token per window, producing output shape $(1, 6, 24)$—a $17.0\times$ reduction (compressing a $50\ \mathrm{Hz}$ encoder to $\approx 2.94\ \mathrm{Hz}$).
- **Attention conservation**: Softmax over the $17$ valid frames in window $0$ sums strictly to $1.0$.

**Physical takeaway**: Window Q-Formers sustain extreme token compression while generalizing to arbitrary utterance lengths, trading away fine sub-second frame timestamps for long-audio efficiency.

<a id="e02-14"></a>

#### E02-14: CIF Adaptive Silence Skipping and Exact Weight Conservation

**Problem**: Consider a $10$-frame sequence containing silence at indices $0\text{–}2$ and $6\text{–}7$, with frame firing weights $\boldsymbol{\alpha} = [0.05, 0.05, 0.05, 0.40, 0.50, 0.30, 0.05, 0.05, 0.60, 0.70]$ and threshold $\beta_{\mathrm{cif}} = 1.0$. Trace Eqs. (2-30) and (2-31) step by step to find total weight, number of emitted tokens, firing indices, residual tail weight, and exact conservation error.

**Reference Answer**: Tracing the running accumulator $a$ across all $10$ frames:

- **First emission**: Silent frames $0\text{–}2$ accumulate only $0.15$; frame $3$ reaches $0.55$; frame $4$ adds $0.50$ to reach $1.05 \ge 1.0$, **firing token 1 at index $4$** (using $0.45$, carrying over $0.05$).
- **Second emission and tail**: Frames $5\text{–}7$ reach $0.35, 0.40, 0.45$; frame $8$ adds $0.60$ to hit $1.05 \ge 1.0$, **firing token 2 at index $8$** (carrying over $0.05$). Frame $9$ adds $0.70$, leaving residual weight $a_{\mathrm{rem}} = 0.75$.
- **Exact conservation**: Total weight is $\sum \alpha_t = 2.75$, matching $2 \times 1.0 + 0.75 = 2.75$ with conservation error identically $0.0$.

**Physical takeaway**: CIF adaptively skips silent spans and allocates tokens proportional to lexical density, provided training includes quantity supervision to prevent emission drift.

<a id="e02-15"></a>

#### E02-15: Gated Cross-Attention XATTN-Dense Zero-Initialization Identity

**Problem**: Evaluate Audio Flamingo's gated cross-attention block in Eq. (2-32) on text hidden states of shape $(1, 8, 16)$ and audio features of shape $(1, 25, 16)$ at gate values $\gamma = 0.0$ and $\gamma = 0.8$. Compute the maximum absolute hidden-state shift in both regimes and report the cross-attention weight matrix shape.

**Reference Answer**: Evaluating $\mathbf{Y}_{\mathrm{txt}} = \mathbf{X}_{\mathrm{txt}} + \tanh(\gamma)\,\mathrm{CrossAttn}(\mathbf{X}_{\mathrm{txt}}, \mathbf{Z}_a)$:

- **Zero-init identity ($\gamma = 0.0$)**: Because $\tanh(0) = 0$, the audio branch vanishes identically at step $0$ (maximum shift $0.0$), preserving the frozen LLM's pretrained text trajectories without cold-start shock.
- **Active audio injection ($\gamma = 0.8$)**: Opening the gate to $\tanh(0.8) \approx 0.6640$ injects audio context with a maximum hidden-state shift of $0.43639$; the cross-attention map has shape $8 \times 25$ ($L_{\mathrm{txt}} \times T_a$).

**Physical takeaway**: Zero-initialized tanh gating allows multimodal cross-attention layers to grow smoothly out of an exact identity map, protecting backbone text reasoning during alignment.

<a id="e02-16"></a>

#### E02-16: Chapter Capstone — 10-Minute Compute and KV-Cache Ledger Across Five Adapters

**Problem**: A $10\ \mathrm{min}$ ($600\ \mathrm{s}$) utterance exits a $50\ \mathrm{Hz}$ encoder and enters a GQA LLM ($L = 32, H_{\mathrm{kv}} = 8, d_h = 128$, FP16 $= 128\ \mathrm{KiB/token}$) alongside $L_{\mathrm{txt}} = 128$ text prompt tokens. Using Eqs. (2-33) and (2-34), compare audio token counts, attention pair reductions vs. raw $50\ \mathrm{Hz}$, and self-attention KV cache ($\mathrm{MiB}$) for raw $50\ \mathrm{Hz}$, Frame-Stack MLP ($r = 4 \to 12.5\ \mathrm{Hz}$), Window Q-Former ($W = 17, N_q = 1$), and Gated Cross-Attention ($12.5\ \mathrm{Hz}$ KV).

**Reference Answer**: Evaluating token budgets, pair counts, and binary KV footprints:

- **Raw $50\ \mathrm{Hz}$ baseline**: Generates $30{,}000$ audio tokens ($30{,}128$ total) and $30{,}128^2 = 907{,}696{,}384$ self-attention pairs.
- **Frame-Stack MLP ($r = 4 \to 12.5\ \mathrm{Hz}$)**: Compresses audio to $7{,}500$ tokens ($7{,}628$ total, $58{,}186{,}384$ pairs), cutting attention pairs by $15.6\times$ (near the $r^2 = 16\times$ asymptote) with a $953.5\ \mathrm{MiB}$ self-attention KV cache.
- **Window Q-Former and Gated Cross-Attention**: Window Q-Former reduces audio to $\lceil 30{,}000 / 17 \rceil = 1{,}765$ tokens ($\approx 2.94\ \mathrm{Hz}$). Gated Cross-Attention requires only $128^2 + 128 \times 7{,}500 = 976{,}384$ pairs—a $929.7\times$ reduction vs. raw $50\ \mathrm{Hz}$—while keeping backbone self-attention KV cache fixed at $128 \times 128 / 1{,}024 = 16.0\ \mathrm{MiB}$ regardless of audio length.

**Physical takeaway**: For multi-minute audio QA, prefix-concatenated adapters remain bound to quadratic self-attention scaling, whereas windowed resamplers and gated cross-attention decouple audio duration from text-side KV memory.

---

## Primary References and Further Reading

1. **Short-Time Analysis, Mel Scales, and Phase Reconstruction**: Griffin, D. W., & Lim, J. S. (1984), *Signal Estimation from Modified Short-Time Fourier Transform*, IEEE TASSP; Slaney, M. (1998), *Auditory Toolbox*, Interval Research Technical Report #1998-010; Young, S. et al., *The HTK Book* (standard definitions of the HTK Mel scale and $\Delta/\Delta^2$ regression differences).
2. **Self-Supervised Speech Encoders and Layerwise Probing**: Jang, E., Gu, S., & Poole, B. (2016), *Categorical Reparameterization with Gumbel-Softmax* ([arXiv:1611.01144](https://arxiv.org/abs/1611.01144)); Gulati, A. et al. (2020), *Conformer* ([arXiv:2005.08100](https://arxiv.org/abs/2005.08100)); Baevski, A. et al. (2020), *wav2vec 2.0* ([arXiv:2006.11477](https://arxiv.org/abs/2006.11477)); Yang, S.-W. et al. (2021), *SUPERB* ([arXiv:2105.01051](https://arxiv.org/abs/2105.01051)); Hsu, W.-N. et al. (2021), *HuBERT* ([arXiv:2106.07447](https://arxiv.org/abs/2106.07447)); Pasad, A., Chou, J.-C., & Livescu, K. (2021) / Pasad, A., Shi, B., & Livescu, K. (2022), *Layer-wise Analysis of Self-Supervised Speech Models* ([arXiv:2107.04734](https://arxiv.org/abs/2107.04734), [arXiv:2211.03929](https://arxiv.org/abs/2211.03929)); Chen, S. et al. (2022), *WavLM* ([arXiv:2110.13900](https://arxiv.org/abs/2110.13900)); Baevski, A. et al. (2022), *data2vec & data2vec 2.0* ([arXiv:2202.03555](https://arxiv.org/abs/2202.03555), [arXiv:2212.07525](https://arxiv.org/abs/2212.07525)); Chiu, C.-C. et al. (2022), *BEST-RQ* ([arXiv:2202.01855](https://arxiv.org/abs/2202.01855)); Chung, Y.-A. et al. (2021) / Seamless Comm. (2023), *w2v-BERT 1.0 & 2.0* ([arXiv:2108.06209](https://arxiv.org/abs/2108.06209), [arXiv:2312.05187](https://arxiv.org/abs/2312.05187)); Cho, C. J. et al. (2024), *SPARC* ([arXiv:2406.12998](https://arxiv.org/abs/2406.12998)) & *Sylber* ([arXiv:2410.07168](https://arxiv.org/abs/2410.07168)).
3. **Massively Multilingual SSL, Weakly Supervised, and Omni Encoders**: Babu, A. et al. (2021), *XLS-R* ([arXiv:2111.09296](https://arxiv.org/abs/2111.09296)); Radford, A. et al. (2022), *Whisper* ([arXiv:2212.04356](https://arxiv.org/abs/2212.04356)); Zhang, Y. et al. (2023), *Google USM* ([arXiv:2303.01037](https://arxiv.org/abs/2303.01037)); Pratap, V. et al. (2023), *MMS* ([arXiv:2305.13516](https://arxiv.org/abs/2305.13516)); Rekesh, D. et al. (2023), *FastConformer* ([arXiv:2305.05084](https://arxiv.org/abs/2305.05084)); Gong, Y. et al. (2023), *Whisper-AT* ([arXiv:2307.03183](https://arxiv.org/abs/2307.03183)); Boito, M. Z. et al. (2024), *mHuBERT-147* ([arXiv:2406.06371](https://arxiv.org/abs/2406.06371)); Chen, W. et al. (2024), *XEUS* ([arXiv:2407.00837](https://arxiv.org/abs/2407.00837)); An, K. et al. (2024), *FunAudioLLM / SenseVoice* ([arXiv:2407.04051](https://arxiv.org/abs/2407.04051)); Tschannen, M. et al. (2025), *SigLIP 2* ([arXiv:2502.14786](https://arxiv.org/abs/2502.14786)); Xu, J. et al. (2025), *Qwen3-Omni Technical Report (AuT)* ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765)); Omnilingual ASR Team (2025), *Omnilingual ASR* ([arXiv:2511.09690](https://arxiv.org/abs/2511.09690)); Liu, A. H. et al. / Mistral AI (2025/2026), *Voxtral & Voxtral Realtime* ([arXiv:2507.13264](https://arxiv.org/abs/2507.13264), [arXiv:2602.11298](https://arxiv.org/abs/2602.11298)).
4. **General Audio, JEPA, and Music SSL Encoders**: Kong, Q. et al. (2019), *PANNs* ([arXiv:1912.10211](https://arxiv.org/abs/1912.10211)); Gong, Y. et al. (2021), *AST* ([arXiv:2104.01778](https://arxiv.org/abs/2104.01778)); Elizalde, B. et al. (2022) / Wu, Y. et al. (2022), *CLAP* ([arXiv:2206.04769](https://arxiv.org/abs/2206.04769), [arXiv:2211.06687](https://arxiv.org/abs/2211.06687)); Huang, P.-Y. et al. (2022), *Audio-MAE* ([arXiv:2207.06405](https://arxiv.org/abs/2207.06405)); Chen, S. et al. (2022), *BEATs* ([arXiv:2212.09058](https://arxiv.org/abs/2212.09058)); Li, Y. et al. (2023), *MERT* ([arXiv:2306.00107](https://arxiv.org/abs/2306.00107)); Won, M. et al. (2023), *MusicFM* ([arXiv:2311.03318](https://arxiv.org/abs/2311.03318)); Chen, W. et al. (2024), *EAT* ([arXiv:2401.03497](https://arxiv.org/abs/2401.03497)); Dinkel, H. et al. (2024), *Dasheng* ([arXiv:2406.06992](https://arxiv.org/abs/2406.06992)); Wu, S. et al. (2024/2025), *CLaMP 2 & CLaMP 3* ([arXiv:2410.13267](https://arxiv.org/abs/2410.13267), [arXiv:2502.10362](https://arxiv.org/abs/2502.10362)); Zhu, H. et al. (2025), *MuQ & MuQ-MuLan* ([arXiv:2501.01108](https://arxiv.org/abs/2501.01108)); Tuncay, L. et al. (2025), *Audio-JEPA* ([arXiv:2507.02915](https://arxiv.org/abs/2507.02915)); Yuksel, G. et al. (2025), *WavJEPA* ([arXiv:2509.23238](https://arxiv.org/abs/2509.23238)).
5. **Five Cross-Modal Projection Adapters**: Dong, L., & Xu, B. (2019), *CIF: Continuous Integrate-and-Fire* ([arXiv:1905.11235](https://arxiv.org/abs/1905.11235)); Alayrac, J.-B. et al. (2022), *Flamingo* ([arXiv:2204.14198](https://arxiv.org/abs/2204.14198)); Li, J. et al. (2023), *BLIP-2* ([arXiv:2301.12597](https://arxiv.org/abs/2301.12597)); Chen, F. et al. (2023), *X-LLM (C-Former / CIF)* ([arXiv:2305.04160](https://arxiv.org/abs/2305.04160)); Gong, Y. et al. (2023), *LTU* ([arXiv:2305.10790](https://arxiv.org/abs/2305.10790)); Tang, C. et al. (2023), *SALMONN (Window Q-Former)* ([arXiv:2310.13289](https://arxiv.org/abs/2310.13289)); Chu, Y. et al. (2023/2024), *Qwen-Audio & Qwen2-Audio* ([arXiv:2311.07919](https://arxiv.org/abs/2311.07919), [arXiv:2407.10759](https://arxiv.org/abs/2407.10759)); Ma, Z. et al. (2024), *SLAM-ASR* ([arXiv:2402.08846](https://arxiv.org/abs/2402.08846)); Kong, Z. et al. (2024) / Ghosh, S. et al. (2025) / Goel, A. et al. (2025), *Audio Flamingo 1, 2 & 3* ([arXiv:2402.01831](https://arxiv.org/abs/2402.01831), [arXiv:2503.03983](https://arxiv.org/abs/2503.03983), [arXiv:2507.08128](https://arxiv.org/abs/2507.08128)).
