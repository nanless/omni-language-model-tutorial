# Chapter 2: Acoustic Front-Ends, SSL Encoders & Projectors

🌐 [简体中文](../chapters/02_acoustic-frontends-ssl.md) ｜ **English**

> **Recommended Prerequisites**: Before reading this chapter, review Chapter 0 on discrete sampling, the short-time Fourier transform (STFT), the constant overlap-add (COLA) condition, 1D convolutional receptive fields, and scaled dot-product attention. End-to-end ASR fine-tuning and decoding (CTC / RNN-T) are covered in Chapter 4.

> **Companion Handbooks & Browser Labs**: Pair this chapter's acoustic frontend and SSL pipeline with [HB-01](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md) to bridge continuous features and discrete tokenizers, [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md) for streaming encoder and SSL projector source anatomy, and [HB-05](../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md) for the `ch02` pure-NumPy kernel and test WAV guide; use [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) to interactively compare HTK versus Slaney Mel filterbanks and resolution trade-offs.

Chapter 1 exposed the **rate mismatch** facing speech and omni-modal language models: 16,000 continuous waveform samples per second far exceed what an LLM context window can absorb directly.

This chapter dissects the continuous auditory front-end around three progressive questions. First, how do time-frequency front-ends compress raw waveforms into 100 Hz log-Mel spectrograms while retaining essential physical cues? Second, how do convolutional stems and self-supervised encoders extract speech semantics at 50 Hz down to 12.5 Hz while honoring streaming causality? Third, how do five cross-modal adapter families fit audio within an LLM compute budget?

> **Single Running Example Throughout This Chapter**: From here through the end of §2.4, we track the exact same **$10\ \mathrm{s}$, $16\ \mathrm{kHz}$ mono utterance** (roughly 25 spoken characters/words, shape `(B, 160000)`; or `(B, 16000)` per second). Under steady-state boundary padding this yields `1,000` STFT frames (unpadded valid STFT yields $1+\lfloor(160{,}000-400)/160\rfloor = 998$ frames). Watch how it slims down at every stage:
>
> `Waveform (B, 160000)` $\xrightarrow{\text{STFT}}$ `(B, 201, 1000)` $\xrightarrow{\text{Log-Mel}}$ `(B, 80, 1000)` $\xrightarrow{\text{Transpose + Encoder}}$ `(B, 500, d_a)` $\xrightarrow{\text{Adapter}}$ `(B, 125, d_llm)`.

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures | Experiments / Exercises |
|---|---|---|---|
| HTK/Slaney Mel Filterbanks, Empty-Bin Trap & MFCC ([§2.1](#sec-2-1)) | Eq. (2-1)–Eq. (2-11) | Fig. 95, Fig. 9 | [`E02-01`](#e02-01)–[`E02-04`](#e02-04) |
| 2D Strided Subsampling & Waveform Receptive Field ([§2.2](#sec-2-2)) | Eq. (2-12)–Eq. (2-18) | Fig. 10 | [`E02-05`](#e02-05)–[`E02-08`](#e02-08) |
| Speech & General Audio SSL Encoders ([§2.3](#sec-2-3)) | Eq. (2-19)–Eq. (2-25) | Fig. 96, Fig. 11 | [`E02-09`](#e02-09)–[`E02-11`](#e02-11) |
| Five Audio Projectors, CIF & KV Memory Ledger ([§2.4](#sec-2-4)) | Eq. (2-26)–Eq. (2-34) | Fig. 97, Fig. 12, Fig. 13 | [`E02-12`](#e02-12)–[`E02-16`](#e02-16) |

---

<a name="sec-2-1"></a>

## 2.1 From Waveforms to Log-Mel Spectrograms: HTK/Slaney Scales, MFCCs, and Physical Information Preservation

Even though end-to-end neural networks dominate modern auditory modeling, classical digital signal processing (DSP) front-ends still fulfill two irreplaceable roles. First, they remain the direct input representation for Whisper, SenseVoice, FastConformer, Qwen3-Omni's Audio Transformer (AuT), and Voxtral. Second, they define the physical distortion ruler for the multi-resolution spectral reconstruction losses used by neural audio codecs in Chapter 3.

![Figure 95: Six-step tensor-shape and rate-compression chain from a 10 s 16 kHz waveform to an omni-modal LLM token stream](../figures_en/fig95_concept_waveform_to_llm_chain.png)

**Three Steps to Read Figure 95**:

1. **Follow the top rate badges for total compression**: A $10\ \mathrm{s}$, $16\ \mathrm{kHz}$, 16-bit (`256 kbps`) waveform holds $160{,}000$ samples. STFT compresses it to $1{,}000$ steady-state padded frames ($998$ unpadded; $100\ \mathrm{Hz}$), and an encoder plus $4\times$ cross-modal projector brings it down to $125$ steps ($12.5\ \mathrm{Hz}$)—a **$1{,}280\times$** sequence reduction that slashes quadratic self-attention cost by **$1.64 \times 10^6\times$**.
2. **Watch the white shape boxes for the silent axis transpose**: Boxes 2 and 3—STFT `(B, 201, 1000)` and Log-Mel `(B, 80, 1000)`—use the audio-DSP layout `(B, Frequency F, Time T)`. Entering Box 4's audio encoder `(B, 500, d_a)`, **frequency and time quietly swap to the Transformer layout `(B, Time T, Channel D)`**. Missing this transpose is the most frequent beginner shape bug.
3. **Separate lossless reorganization, lossy compression, and the raw-waveform bypass**: Moving from Box 1 to Box 2 preserves complete complex magnitude and phase with near-zero loss; irreversible compression only begins between Box 2 and Box 3 when phase is discarded and frequency bins merge into Mel bands. Note that raw-waveform SSL encoders (`wav2vec 2.0 / HuBERT / WavLM`, §2.2.2) bypass Boxes 2–3 altogether, passing $16\ \mathrm{kHz}$ PCM through a 7-layer stride-320 1D CNN stem directly into Box 4 `(B, 500, d_a)` ($50\ \mathrm{Hz}$).

<a name="sec-2-1-1"></a>

### 2.1.1 Complex STFT Spectra, Time-Frequency Uncertainty, and the WOLA Reconstruction Baseline

**Building intuition from 2 concrete frames**. Before writing a summation, picture how human speech behaves: the vocal tract stays roughly stationary for $20\text{–}30\ \mathrm{ms}$, then glides into the next phoneme. The short-time Fourier transform (STFT) takes a straightforward approach—slide a $25\ \mathrm{ms}$ window ($N_{\mathrm{win}} = 400$ samples at $16\ \mathrm{kHz}$) across the waveform in $10\ \mathrm{ms}$ steps (hop $H = 160$ samples):

- Frame $0$ slices `x[0:400]` and frame $1$ slices `x[160:560]`, sharing $400 - 160 = 240$ interior samples ($60\%$ overlap) so frame boundaries transition smoothly without clicks.
- Taking a $400$-point Fourier transform on $400$ real samples yields a conjugate-symmetric spectrum, so only non-negative frequencies are needed: exactly $N_{\mathrm{fft}}/2 + 1 = 201$ bins—consisting of $0\ \mathrm{Hz}$ DC, $199$ interior bins, and the $8{,}000\ \mathrm{Hz}$ Nyquist bin.
- Every complex bin carries **magnitude** and **phase**: think of magnitude as "how loudly each musical pitch is struck" and phase as "the exact millisecond inside the window when each sinusoid starts oscillating."

Writing this windowing and projection formally, let $x[n]$ be a single-channel discrete waveform sampled at $f_s$, let $w[n] = 0.5 - 0.5\cos(2\pi n / N_{\mathrm{win}})$ be a periodic Hann window of length $N_{\mathrm{win}}$, let $H$ be the hop size, and let $N_{\mathrm{fft}} \ge N_{\mathrm{win}}$ be the DFT size. The complex spectrum at frame $\ell$ and bin $k$ is:

$$
X[k, \ell] = \sum_{n=0}^{N_{\mathrm{win}}-1} x[\ell H + n]\, w[n]\, \exp\!\left(-\mathrm{j}\frac{2\pi k n}{N_{\mathrm{fft}}}\right), \qquad k \in \{0, 1, \dots, N_{\mathrm{fft}}/2\}
\tag{2-1}
$$

The number of non-negative bins is $N_{\mathrm{bins}} = N_{\mathrm{fft}}/2 + 1$ with bin spacing $\Delta f = f_s / N_{\mathrm{fft}}$. At $f_s = 16{,}000\ \mathrm{Hz}$, larger $N_{\mathrm{fft}}$ reduces the spacing between frequency bins: $256$ points give $\Delta f = 62.50\ \mathrm{Hz}$, $512$ give $31.25\ \mathrm{Hz}$, and $1024$ give $15.625\ \mathrm{Hz}$. Wider windows, however, smear brief plosive bursts (`/p/`, `/t/`, `/k/` last ~10 ms) across time—the **time-frequency uncertainty trade-off**.

Under the classic $N_{\mathrm{win}} = N_{\mathrm{fft}} = 400$ ($25\ \mathrm{ms}$) and $H = 160$ ($10\ \mathrm{ms}$), calling Chapter 0's `stft_1d` and squared-window inverse `istft_1d` on $16\ \mathrm{kHz}$ speech reconstructs the interior via **weighted overlap-add (WOLA)** with pointwise normalization. In `E02-02`, maximum interior reconstruction error is just $3.33 \times 10^{-16}$ (double-precision machine zero), proving **the complex STFT itself is lossless**; irreversible loss starts only when phase is dropped and Mel bands merge.

A periodic Hann window satisfies strict linear COLA at $50\%$ overlap ($H = N_{\mathrm{win}}/2$): with $\phi = 2\pi m / N_{\mathrm{win}}$, adjacent windows sum to $w[m] + w[m + N_{\mathrm{win}}/2] = (0.5 - 0.5\cos\phi) + (0.5 + 0.5\cos\phi) \equiv 1$. This repository uses $H = 160 = 0.4 N_{\mathrm{win}}$ ($60\%$ overlap), where non-integer $N_{\mathrm{win}}/H = 2.5$ alternates between 2-frame and 3-frame coverage so $W_2[n] = \sum_\ell w^2[n - \ell H] \in [0.8568, 1.0182]$ is non-constant and only satisfies the non-zero overlap-add condition (NOLA). `istft_1d` still reconstructs exactly by dividing pointwise by $W_2[n]$ (WOLA normalization), not COLA.

<a name="sec-2-1-2"></a>

### 2.1.2 HTK vs. Slaney Scales: Frequency Mapping and White-Noise Spectral Tilt

**Building intuition from the cochlea and a 2-triangle hand check**. The human basilar membrane perceives pitch logarithmically: you easily distinguish $200\ \mathrm{Hz}$ from $300\ \mathrm{Hz}$, yet barely tell $6{,}000\ \mathrm{Hz}$ from $6{,}100\ \mathrm{Hz}$. A Mel filterbank mirrors this biology by packing narrow triangular filters at low frequencies and wide filters at high frequencies, compressing $201$ linear bins into $80$ or $128$ Mel bands.

A tiny hand check explains why mixing the two industry conventions—**HTK / Kaldi** and **Slaney / librosa**—causes silent inference failures. Suppose the input is flat white noise with power $1.0$ in every bin, and compare one low-frequency filter with one high-frequency filter:

- **Narrow low-frequency triangle** (spanning $3$ bins with weights $[0.5, 1.0, 0.5]$): weighted sum produces output power $0.5 + 1.0 + 0.5 = 2.0$.
- **Wide high-frequency triangle** ($4\times$ wider base spanning $16$ bin steps with $15$ interior bins $[1/8, \dots, 1, \dots, 1/8]$, still with peak height $1.0$): its exact discrete weight sum equals $16 \times 1 / 2 = 8.0$!
- **Divergence between normalization rules**: **HTK unit-peak** leaves every triangle apex at $1$, amplifying high-frequency white noise severalfold. **Slaney unit-area** multiplies each triangle by $2 / (f_{b+2} - f_b)$, pushing high-frequency peaks down to cancel the wider base and keeping white-noise output flat across all bands.

Also verify their numerical units at the $f = 1{,}000\ \mathrm{Hz}$ anchor. Under HTK, $\log_{10}(1 + 1000/700) \approx 0.385351$, giving $m_{\mathrm{HTK}}(1000) \approx 999.986\ \mathrm{mel}$. Under Slaney, $1{,}000\ \mathrm{Hz}$ sits right at the linear-to-log splice point, giving $m_{\mathrm{Slaney}}(1000) = 3 \times 1000 / 200 = 15.0\ \mathrm{mel}$. The two scales are numerically incompatible.

Below are the complete definitions of both scales. The HTK scale uses one logarithmic curve across all frequencies:

$$
m_{\mathrm{HTK}}(f) = 2595 \log_{10}\!\left(1 + \frac{f}{700}\right), \qquad f_{\mathrm{HTK}}(m) = 700\left(10^{m / 2595} - 1\right)
\tag{2-2}
$$

The Slaney scale is strictly linear below $f_{\mathrm{sp}} = 1{,}000\ \mathrm{Hz}$ with step $200/3\ \mathrm{Hz/mel}$, then switches to a logarithmic curve above $1{,}000\ \mathrm{Hz}$ so that every $27$ Mel steps multiply frequency by $6.4$:

$$
m_{\mathrm{Slaney}}(f) =
\begin{cases}
\dfrac{3 f}{200}, & 0 \le f < 1000\ \mathrm{Hz}, \\[8pt]
15 + \dfrac{27}{\ln(6.4)}\ln\!\left(\dfrac{f}{1000}\right), & f \ge 1000\ \mathrm{Hz}
\end{cases}
\tag{2-3}
$$

Checking continuity and slope at $f = 1{,}000\ \mathrm{Hz}$: the left limit is $3 \times 1000 / 200 = 15.0$ and the right limit is $15 + 0 = 15.0$, so the curve is strictly continuous. The left derivative is $3/200 = 0.01500\ \mathrm{mel/Hz}$ and the right derivative is $27 / (1000\ln 6.4) \approx 0.01455\ \mathrm{mel/Hz}$, differing by just $3\%$ for a smooth transition. Placing filterbank knots uses the inverse warp: $f_{\mathrm{Slaney}}(m) = \frac{200}{3}m$ for $m < 15$, and $f_{\mathrm{Slaney}}(m) = 1000 \cdot 6.4^{(m - 15)/27}$ for $m \ge 15$.

Let the $b$-th triangular filter have left, center, and right edges $(f_b, f_{b+1}, f_{b+2})$, with raw unit-peak weight $T_b(f) = \max\!\left(0,\; \min\!\left(\frac{f - f_b}{f_{b+1} - f_b},\; \frac{f_{b+2} - f}{f_{b+2} - f_{b+1}}\right)\right)$.

Denote the Mel filterbank matrix by $\mathbf{W}_{\mathrm{mel}}$ and the log-Mel spectrogram by $\mathbf{M}_{\mathrm{mel}}$. HTK keeps unit peak height $1$, whereas Slaney (default in `librosa` and Whisper) multiplies by the inverse bandwidth so every triangle has unit area:

$$
W_{\mathrm{HTK}}[b, k] = T_b(f_k), \qquad W_{\mathrm{Slaney}}[b, k] = \frac{2}{f_{b+2} - f_b}\, T_b(f_k)
\tag{2-4}
$$

The area-normalization factor follows directly from integration: a unit-peak triangle of width $f_{b+2} - f_b$ has continuous area $\int_{f_b}^{f_{b+2}} T_b(f)\,\mathrm{d}f = \frac{f_{b+2} - f_b}{2}$, so dividing by this area yields $\frac{2}{f_{b+2} - f_b}$. Consequently, the discrete row sum $\sum_k W_{\mathrm{Slaney}}[b, k] \approx 1 / \Delta f$ remains constant across bands, whereas $\sum_k W_{\mathrm{HTK}}[b, k] \approx \frac{f_{b+2} - f_b}{2\Delta f}$ scales linearly with bandwidth.

Running `compare_htk_slaney(16000, 512, 80)` in `stft_mel.py` reproduces the classic 80-band comparison below; Exercise `E02-01` separately tests the low-frequency empty-band trap across HTK and Slaney when upgrading to 128 bands under short FFT sizes:

| Comparison Dimension (16 kHz, $N_{\mathrm{fft}}=512$, 80 bands) | HTK (Unit Peak) | Slaney (Unit Area) | Engineering Implication |
|---|---|---|---|
| Mel value at $1000\ \mathrm{Hz}$ | $999.986\ \mathrm{mel}$ | $15.000\ \mathrm{mel}$ | Scale units are incompatible |
| Filters centered below $1000\ \mathrm{Hz}$ | $28$ ($35.0\%$) | $26$ ($32.5\%$) | Similar low-formant density |
| White-noise ratio (top 1/4 vs. bottom 1/4 bands) | **$6.515\times$** ($+8.1\ \mathrm{dB}$) | **$1.005\times$** ($0.0\ \mathrm{dB}$) | HTK tilts high bands up; Slaney stays flat |
| Representative upstream systems | Kaldi, Torchaudio default Fbank | librosa default, Whisper front-end | Training and inference must match strictly |

![Figure 9: HTK vs. Slaney Mel frequency-warping curves and 40-band white-noise high-frequency gain bias under unit-peak vs. unit-area normalization](../figures_en/fig09_ch02_htk_vs_slaney_mel.png)

**Three Steps to Read Figure 9**:

1. **Check panel (a) first to avoid a false diagnosis**: Normalized to $[0, 1]$, the blue HTK curve and red dashed Slaney curve nearly overlap, diverging only slightly near the green $1.0\ \mathrm{kHz}$ splice marker. Their primary gap lies **not in frequency spacing, but in filter normalization**.
2. **Inspect panel (b) to spot the high-frequency trap**: Panel (b) plots 40-band filterbank white-noise gain (indices $m = 0\text{–}39$) relative to band $0$. The red dashed Slaney curve hugs the $0\ \mathrm{dB}$ flat reference, while the blue HTK curve climbs monotonically past **$+10\ \mathrm{dB}$** at the top band.
3. **Reconcile both numbers**: Figure 9(b) compares the highest single band against band $0$ ($>10\ \mathrm{dB}$), whereas the table above compares the mean of the top quarter versus the bottom quarter across 80 bands ($6.515\times$, or $+8.1\ \mathrm{dB}$). Both measure the exact same wide-triangle energy tilt.

Logarithmic compression is then applied to the aggregated Mel power spectrum, matching the Weber–Fechner logarithmic law of loudness perception, with floor $\epsilon > 0$ (typically $10^{-10}$) preventing silent frames from hitting $-\infty$:

$$
M_{\mathrm{mel}}[b, \ell] = \ln\!\left(\max\!\left(\sum_{k=0}^{N_{\mathrm{fft}}/2} W_{\mathrm{mel}}[b, k]\, |X[k, \ell]|^2,\; \epsilon\right)\right), \qquad b \in \{0, \dots, B_{\mathrm{mel}} - 1\}
\tag{2-5}
$$

Modern audio models rely on two de facto channel standards for $B_{\mathrm{mel}}$: $80$ bands (Whisper v1/v2, SenseVoice, FastConformer, Phi-4-Multimodal) and $128$ bands (Whisper-large-v3/v3-turbo, Qwen3-Omni AuT, Audio-MAE, Voxtral). Moving to $128$ bands resolves musical harmonics and fricatives more sharply with minimal matrix-multiply overhead and no change to the $100\ \mathrm{Hz}$ frame rate.

Watch out for the **128-Mel short-FFT empty-filter trap**: at $f_s = 16\ \mathrm{kHz}$ and $N_{\mathrm{fft}} = 400$ ($\Delta f = 40\ \mathrm{Hz}$), HTK band 0 spans only $27.89\ \mathrm{Hz} < \Delta f$, leaving $4$ all-zero filters; zero-pad to $N_{\mathrm{fft}} = 1{,}024$ or switch to Slaney to avoid silent bands (see `E02-01`).

> **One-Sentence Falsifiable Failure Boundary**: Feeding Slaney area-normalized features at inference time into an encoder pretrained on HTK unit-peak features (or vice versa) shifts the white-noise high-to-low band energy ratio by roughly $6.5\times$ ($+8.1\ \mathrm{dB}$), degrading word error rate measurably without touching any model weights.

<a name="sec-2-1-3"></a>

### 2.1.3 Orthonormal DCT-II, 39-Dimensional MFCC Decorrelation, and the Shift to Raw Log-Mel in Deep Encoders

**Grasping the source-filter intuition behind the cepstrum**. Beginners often wonder why classical pipelines run a Discrete Cosine Transform (DCT-II) on top of a log-Mel spectrogram and keep only the lowest $13$ numbers. Under the source-filter model of speech production, the magnitude spectrum we hear is the product of two distinct factors:

- **Periodic glottal pulses** (governing speaker pitch $f_0$, appearing as dense, rapid fine teeth along frequency) $\times$ **vocal-tract resonance envelope** (governing vowel timbre `/a/`, `/i/`, `/u/`, appearing as broad, slow spectral waves).
- **Taking the logarithm turns multiplication into addition**: $\log(\text{fine pitch teeth} \times \text{broad vocal-tract envelope}) = \log(\text{fine teeth}) + \log(\text{broad envelope})$.
- **Applying DCT-II along frequency** measures how rapidly the spectral shape itself oscillates: the smooth vocal-tract envelope packs into the lowest $13$ coefficients, while rapid pitch ripples move into higher coefficients. Truncating to $13$ dimensions simultaneously **decorrelates adjacent bands** and **strips pitch to isolate vocal-tract formants**.

Moreover, adjacent triangular Mel filters overlap by up to $50\%$, leaving neighboring channels tightly correlated. Traditional Gaussian mixture models (GMM-HMMs) routinely assumed diagonal covariance matrices, making orthonormal DCT-II rotation into nearly uncorrelated cepstral coefficients (MFCCs) essential.

Let $\mathbf{m}_\ell = M_{\mathrm{mel}}[:, \ell] \in \mathbb{R}^{B_{\mathrm{mel}}}$ be one log-Mel frame. The orthonormal Type-II DCT matrix $\mathbf{C} \in \mathbb{R}^{N_{\mathrm{mfcc}} \times B_{\mathrm{mel}}}$ and its static cepstral output $\mathbf{c}_\ell$ are defined as:

$$
C[c, b] = \alpha_c \cos\!\left(\frac{\pi c (2b + 1)}{2 B_{\mathrm{mel}}}\right), \qquad
\alpha_c =
\begin{cases}
\sqrt{1 / B_{\mathrm{mel}}}, & c = 0, \\
\sqrt{2 / B_{\mathrm{mel}}}, & c \ge 1,
\end{cases}
\qquad \mathbf{c}_\ell = \mathbf{C}\mathbf{m}_\ell
\tag{2-6}
$$

When all coefficients are retained ($N_{\mathrm{mfcc}} = B_{\mathrm{mel}}$), exact orthonormality $\mathbf{C}\mathbf{C}^\top = \mathbf{C}^\top \mathbf{C} = \mathbf{I}$ holds (`E02-03` verifies a $40 \times 40$ orthogonality error of just $5.06 \times 10^{-15}$). Truncating to the first $13$ static coefficients and appending first-order velocity ($\Delta \mathbf{c}_\ell$) and second-order acceleration ($\Delta^2 \mathbf{c}_\ell$) across a $5$-frame window ($W_\Delta = 2$, edge-replicated) produces the classic **39-dimensional MFCC**:

$$
\Delta \mathbf{c}_\ell = \frac{\sum_{d=1}^{W_\Delta} d\left(\mathbf{c}_{\ell + d} - \mathbf{c}_{\ell - d}\right)}{2 \sum_{d=1}^{W_\Delta} d^2}, \qquad
\Delta^2 \mathbf{c}_\ell = \frac{\sum_{d=1}^{W_\Delta} d\left(\Delta \mathbf{c}_{\ell + d} - \Delta \mathbf{c}_{\ell - d}\right)}{2 \sum_{d=1}^{W_\Delta} d^2}
\tag{2-7}
$$

Here the denominator $2\sum_{d=1}^{W_\Delta} d^2$ is the ordinary least-squares linear-regression slope denominator over $[-W_\Delta, +W_\Delta]$, which equals $2(1^2 + 2^2) = 10$ for $W_\Delta = 2$. Let $\mathbf{\Sigma} \in \mathbb{R}^{B_{\mathrm{mel}} \times B_{\mathrm{mel}}}$ be the centered sample covariance across frames. Because full-rank orthogonal rotation $\tilde{\mathbf{\Sigma}} = \mathbf{C}\mathbf{\Sigma}\mathbf{C}^\top$ strictly conserves the Frobenius norm, we quantify decorrelation via the off-diagonal covariance norm ratio:

$$
\|\mathbf{C}\mathbf{\Sigma}\mathbf{C}^\top\|_F = \|\mathbf{\Sigma}\|_F, \qquad
\rho_{\mathrm{off}}(\mathbf{\Sigma}) = \frac{\|\mathbf{\Sigma} - \operatorname{diag}(\mathbf{\Sigma})\|_F}{\|\mathbf{\Sigma}\|_F} \in [0, 1)
\tag{2-8}
$$

On the 40-band synthetic vowels in `E02-03` the off-diagonal norm ratio falls from 0.9225 to 0.7821. Eq. (2-8) requires nonzero covariance. A full orthonormal transform changes coordinates but preserves Euclidean distances and hence the clustering objective for fixed assignments. For independent bands of variance 1 and 4, two-band DCT-II divides their sum and difference by $\sqrt{2}$. Cross-covariance rises in magnitude from zero to $(1-4)/2=-1.5$ while the Frobenius norm stays at $\sqrt{17}$. Decorrelation depends on the input distribution. Retaining only the first 13 coefficients is a separate operation.

Yet modern 2D convolutional encoders (AuT, FastConformer) and vision-style Transformers (Audio-MAE, BEATs) almost universally discard MFCCs and ingest log-Mel spectrograms directly. Because DCT-II mixes all frequencies globally, shifting a speaker's formants up by $2$ bins stays a **local pixel shift** on a Mel spectrogram—ideal for small kernels and 2D patches—but triggers a global oscillation across all $13$ MFCC coordinates, destroying local frequency translation equivariance.

<a name="sec-2-1-4"></a>

### 2.1.4 Physical Information Probes: Frame Energy, Autocorrelation $f_0$, and Mel Pseudoinverse Reconstruction

A Mel filterbank discards phase $\phi[k, \ell]$ via weighted averaging and merges individual high-frequency harmonics. How much fundamental pitch $f_0$, loudness envelope, and formant geometry actually survives? We test all three attributes with reproducible physical probes.

**Probe 1: Frame RMS energy**. Capturing loudness, stress, and silence endpoints, we define linear root-mean-square energy and decibel energy directly on each waveform frame $\ell$:

$$
E_{\mathrm{rms}}[\ell] = \sqrt{\frac{1}{N_{\mathrm{win}}}\sum_{n=0}^{N_{\mathrm{win}}-1} x[\ell H + n]^2}, \qquad
E_{\mathrm{dB}}[\ell] = 20 \log_{10}\!\left(\max\!\left(E_{\mathrm{rms}}[\ell],\; 10^{-12}\right)\right)
\tag{2-9}
$$

**Probe 2: Normalized autocorrelation $f_0$ estimation**. Voiced vowels are driven by periodic vocal-fold vibration, whose fundamental frequency $f_0$ governs intonation, emotion, and lexical tones (~$80\text{–}180\ \mathrm{Hz}$ for adult males; ~$165\text{–}255\ \mathrm{Hz}$ for adult females). On zero-mean frame $\tilde{x}_\ell[n] = x[\ell H + n] - \bar{x}_\ell$, we compute normalized autocorrelation across lags $m \in [\lceil f_s / f_{0,\max}-0.5 \rceil,\; \lfloor f_s / f_{0,\min}+0.5 \rfloor]$ and apply three-point parabolic interpolation around peak $m^*$ for sub-sample precision:

$$
r_\ell[m] = \frac{\sum_{n=0}^{N_{\mathrm{win}}-1-m} \tilde{x}_\ell[n]\,\tilde{x}_\ell[n+m]}{\sqrt{\sum_{n=0}^{N_{\mathrm{win}}-1-m}\tilde{x}_\ell[n]^2 \cdot \sum_{n=0}^{N_{\mathrm{win}}-1-m}\tilde{x}_\ell[n+m]^2} + \epsilon}, \qquad
\hat{f}_0[\ell] = \frac{f_s}{m^* + \delta_{\mathrm{parab}}}
\tag{2-10}
$$

Here the parabolic peak offset $\delta_{\mathrm{parab}} = \frac{r_\ell[m^*-1] - r_\ell[m^*+1]}{2(r_\ell[m^*-1] - 2r_\ell[m^*] + r_\ell[m^*+1])}$ is the vertex $\delta_{\mathrm{parab}} = -b/(2a)$ of the quadratic $a\delta^2 + b\delta + c$ fitted through $(-1, y_-)$, $(0, y_0)$, and $(+1, y_+)$.

A periodic signal can peak at both $T_0$ and $2T_0$. When the second peak is higher, taking the maximum can halve the pitch estimate. `estimate_f0_autocorr` prefers the earliest local peak with $r_\ell[m]\ge0.92\max r_\ell$. One extra neighbor at each end serves only for peak detection and interpolation. At 16 kHz, a 399 Hz period spans 40.10 samples. Skipping lag 40 at the 400 Hz limit can select lag 80 instead. Mean absolute error on the synthetic `E02-04` signal is about $0.092\ \mathrm{Hz}$.

**Probe 3: Mel pseudoinverse and Griffin-Lim phase reconstruction**. Inferring power in $201$ linear bins from $80$ Mel bands $\mathbf{P}_{\mathrm{mel}} = \mathbf{W}_{\mathrm{mel}} |\mathbf{X}|^2$ is underdetermined. The **damped right pseudoinverse** in Eq. (2-11) solves least squares per frame with a squared norm penalty. For unit weight and unit observation, minimizing $(z-1)^2+\lambda z^2$ gives $z=1/(1+\lambda)$. Positive damping $\lambda>0$ shrinks the solution. The limit $\lambda\to0^+$ recovers the original minimum-norm least-squares solution. The code separately clips negative powers to zero and takes square roots before the **four-step Griffin-Lim loop**.

1. Assign random initial phases to the target magnitude spectrum $|\hat{\mathbf{X}}|$;
2. Call `istft_1d` to synthesize a temporary time-domain waveform;
3. Call `stft_1d` on that waveform, **discarding its magnitude and keeping only its newly overlap-consistent phase**;
4. Graft that phase back onto the target magnitude, iterate $16\text{–}32$ rounds, and measure amplitude distortion via frame-averaged log-spectral distance (LSD):

$$
\begin{aligned}
\hat{\mathbf{P}} &= \max\!\left(\mathbf{W}_{\mathrm{mel}}^\top (\mathbf{W}_{\mathrm{mel}}\mathbf{W}_{\mathrm{mel}}^\top + \lambda \mathbf{I})^{-1}\mathbf{P}_{\mathrm{mel}},\; 0\right), \qquad \varepsilon_{\mathrm{lsd}} = 10^{-5}, \\
\mathrm{LSD}_{\mathrm{dB}} &= \frac{1}{L}\sum_{\ell=0}^{L-1}\sqrt{\frac{1}{N_{\mathrm{bins}}}\sum_{k=0}^{N_{\mathrm{bins}}-1}\bigl(20\log_{10}\max(|X[k,\ell]|, \varepsilon_{\mathrm{lsd}}) - 20\log_{10}\max(|\hat{X}[k,\ell]|, \varepsilon_{\mathrm{lsd}})\bigr)^2}
\end{aligned}
\tag{2-11}
$$

> **Numerical Boundary Tip**: At the unpadded edges of a finite waveform, the sum of squared periodic Hann windows approaches zero; naive overlap-add normalization can blow up the first or last $1\text{–}2$ samples by orders of magnitude. `griffin_lim` in `stft_mel.py` pads $\lceil N_{\mathrm{win}}/H \rceil$ silent frames onto both ends so all valid samples sit strictly inside the WOLA-normalized interior, then crops back to the exact original length.

In `E02-04`, inverting a 40-band Mel spectrogram yields an LSD of $26.428\ \mathrm{dB}$ with crisp formant trajectories. Compressing down to 8 bands degrades LSD to $47.777\ \mathrm{dB}$ (a $+21.35\ \mathrm{dB}$ penalty), smearing harmonics and formants together.

<a name="sec-2-1-5"></a>

### 2.1.5 Companion Listening Comparison (6 Shared-Gain Synthesized WAVs)

The $6$ deterministic $16\ \mathrm{kHz}$ clips below are generated by `generate_ch02_audio.py` (fixed seed `2026`, shared export gain `0.60`, metadata in [MANIFEST.json](../codes/chapters/ch02/audio/MANIFEST.json)). The reference utterance glides across four vowels (`0.00–0.50 s` `/a/`, `0.50–1.01 s` `/i/`, `1.01–1.51 s` `/u/`, and `1.51–2.015 s` `/e/`) punctuated by three crisp $10\ \mathrm{ms}$ bursts at **`0.50 s`, `1.01 s`, and `1.51 s`**. **Lower your volume before playback**.

| Audio Clip (2.015 s, 16 kHz) | RMS / Peak (dBFS) | Key Listening Timestamps | Perceptual Cue & Physical Mechanism |
|---|---|---|---|
| [ch02_vowel_clean.wav](../codes/chapters/ch02/audio/ch02_vowel_clean.wav) | $-14.54$ / $-4.44$ | `0.50 / 1.01 / 1.51 s` | Reference anchor: smooth four-vowel formant glide and three crisp $10\ \mathrm{ms}$ bursts |
| [ch02_stft_cola_recon.wav](../codes/chapters/ch02/audio/ch02_stft_cola_recon.wav) | $-14.54$ / $-4.44$ | Full clip vs. reference | Lossless Hann STFT-to-iSTFT WOLA reconstruction; indistinguishable from reference |
| [ch02_mel_40bin_inv.wav](../codes/chapters/ch02/audio/ch02_mel_40bin_inv.wav) | $-14.40$ / $-2.63$ | `0.00–2.01 s` vowels | 40-band Mel pseudoinverse + Griffin-Lim: clear vowels with mild metallic phase artifact |
| [ch02_mel_8bin_coarse.wav](../codes/chapters/ch02/audio/ch02_mel_8bin_coarse.wav) | $-14.15$ / $-0.94$ | `0.50–1.51 s` `/i/→/u/` | 8-band counterexample: formants smear together, muffled timbre ($\mathrm{LSD} +21.35\ \mathrm{dB}$) |
| [ch02_stride_50hz.wav](../codes/chapters/ch02/audio/ch02_stride_50hz.wav) | $-14.67$ / $-1.62$ | `0.50 / 1.01 / 1.51 s` | 50 Hz ($20\ \mathrm{ms}$ blocking): smooth vowels, all three burst outlines remain legible |
| [ch02_stride_12hz.wav](../codes/chapters/ch02/audio/ch02_stride_12hz.wav) | $-14.96$ / $-4.01$ | `0.50 / 1.01 / 1.51 s` | Naive 12.5 Hz ($80\ \mathrm{ms}$ blocking) counterexample: bursts smeared with audible stair-stepping |

> **Auditory Takeaway**: The first four clips map the boundary of frequency compression—with enough bands ($\ge 40\text{–}80$), dropping phase still preserves clear semantics. The final two clips frame the central problem of §2.2: naively averaging every $8$ frames from $100\ \mathrm{Hz}$ to $12.5\ \mathrm{Hz}$ sends relative magnitude error soaring from $0.1196$ ($50\ \mathrm{Hz}$) to $0.3570$ ($12.5\ \mathrm{Hz}$) and wipes out bursts. Modern front-ends must use **learned multi-layer strided convolutions and contextual modeling** to move temporal detail into rich hidden channels.

---

<a name="sec-2-2"></a>

## 2.2 Strided Convolutions, Causal Receptive Fields, and Temporal Downsampling Chains

Picking up directly from the `ch02_stride_12hz.wav` counterexample: to compress a $100\ \mathrm{Hz}$ spectrogram or $16\ \mathrm{kHz}$ waveform cleanly to $50\ \mathrm{Hz}$ or $12.5\ \mathrm{Hz}$ while preserving real-time responsiveness, keep three frequently conflated physical quantities separate: **output frame rate** (vectors emitted per second), **receptive field width** (how much context feeds one vector), and **lookahead latency** (how many milliseconds of future audio the model must wait for before emitting the current frame).

<a name="sec-2-2-1"></a>

### 2.2.1 Exact Input-Interval Derivation for Strides, Receptive Fields, and Three Padding Modes

**Start with a 4-sample intuition before the recurrence**. Suppose a microphone has captured $4$ frames $[x_0, x_1, x_2, x_3]$ and the current instant is $t_0 = 2$ (meaning $x_3$ has not arrived yet). Computing $y[2]$ with a kernel of width $k = 3$ splits sharply by padding mode:

- **Symmetric centered padding (Same)**: The window centers on $x_2$ and reads $[x_1, x_2, x_3]$—peeking $1$ frame into the future at $x_3$! Stacking $3$ symmetric layers with dilations $d = 1, 2, 4$ leaks a full $+7$ future frames (see [Chapter 0 Figure 145](00_math-foundations.md#sec-0-2-3), left panel), forcing a streaming pipeline to stall until future audio arrives.
- **Strictly causal left padding (Causal)**: Shift the window left by padding $p_{\mathrm{left}} = (k - 1)d$ zeros solely on the left, so $y[2]$ reads only $[x_0, x_1, x_2]$. Right-side connections vanish identically, keeping full receptive-field width while achieving **zero future lookahead** (compare [Chapter 0 Figure 145](00_math-foundations.md#sec-0-2-3), right panel).

With single-layer causality clear, cascade $L$ 1D convolutions like a conveyor belt, each with kernel width $k_l$, stride $s_l$, and dilation $d_l$ ($d_l > 1$ inserts $d_l - 1$ gaps between kernel taps to widen span). For input rate $f_{\mathrm{in}}$, the cumulative stride $S_L$, output frame rate $f_r$, and frame hop duration $\Delta t_{\mathrm{frame}}$ are:

$$
S_0 = 1, \qquad S_l = S_{l-1} s_l = \prod_{j=1}^{l} s_j, \qquad
f_r = \frac{f_{\mathrm{in}}}{S_L}, \qquad \Delta t_{\mathrm{frame}} = \frac{S_L}{f_{\mathrm{in}}} = \frac{1}{f_r}
\tag{2-12}
$$

The receptive field width $R_L$—the number of input steps influencing a single output frame—unrolls via Chapter 0's recurrence:

$$
R_0 = 1, \qquad R_l = R_{l-1} + (k_l - 1)\, d_l\, S_{l-1} = 1 + \sum_{j=1}^{l} (k_j - 1)\, d_j\, S_{j-1}
\tag{2-13}
$$

$R_L$ alone cannot tell causal from bidirectional convolutions apart; each layer's left padding $p_l^{\mathrm{left}}$ must enter the recurrence. When layer $l$ computes output index $v$, it reads the closed interval $[u_{\min}, u_{\max}] = [s_l v - p_l^{\mathrm{left}},\; s_l v - p_l^{\mathrm{left}} + (k_l - 1)d_l]$ from layer $l - 1$.

By induction back to layer $0$, if layer $l - 1$ index $u$ covers raw inputs $[S_{l-1} u - P_{l-1},\; S_{l-1} u - P_{l-1} + R_{l-1} - 1]$, substituting $u_{\min}$ at the left edge and $u_{\max}$ at the right edge—and defining $P_l = P_{l-1} + p_l^{\mathrm{left}} S_{l-1}$—gives the **exact closed raw-input interval** for layer-$L$ output $t$:

$$
\begin{aligned}
n_{\min}^{(l)}(v) &= S_{l-1}\bigl(s_l v - p_l^{\mathrm{left}}\bigr) - P_{l-1} = S_l v - P_l, \qquad P_0 = 0,\quad P_l = P_{l-1} + p_l^{\mathrm{left}} S_{l-1}, \\
n_{\max}^{(l)}(v) &= n_{\min}^{(l)}(v) + S_{l-1}(k_l - 1)d_l + R_{l-1} - 1 = S_l v - P_l + R_l - 1, \\
n(t) &\in \left[S_L t - P_L,\; S_L t - P_L + R_L - 1\right]
\end{aligned}
\tag{2-14}
$$

From Eq. (2-14), we define the **convolutional lookahead span** $L_{\mathrm{la}}$ as the number of input steps by which output frame $t$ peers into the future past its nominal timestamp $S_L t$:

$$
L_{\mathrm{la}} = \max\!\left(0,\; (S_L t - P_L + R_L - 1) - S_L t\right) = \max\!\left(0,\; R_L - 1 - P_L\right)
\tag{2-15}
$$

Under Eq. (2-15), the three padding modes show crisp physical limits:

1. **Strictly causal padding (Causal)**: Pad $p_l^{\mathrm{left}} = (k_l - 1)d_l$ zeros on the left and $0$ on the right. Then $P_L = R_L - 1$, the input interval stays strictly within $[S_L t - (R_L - 1),\; S_L t]$, and **lookahead $L_{\mathrm{la}} \equiv 0$**—never peeking at any future frame (matching [Chapter 0 Figure 145](00_math-foundations.md#sec-0-2-3), right panel).
2. **Symmetric centered padding (Centered)**: Set $p_l^{\mathrm{left}} = \lfloor (k_l - 1)d_l / 2 \rfloor$, splitting context evenly between past and future with lookahead $L_{\mathrm{la}} \approx \lfloor R_L / 2 \rfloor$.
3. **Unpadded valid convolution (Valid)**: Set $p_l^{\mathrm{left}} = 0$, giving $P_L = 0$ and interval $[S_L t,\; S_L t + R_L - 1]$. Note the anchor convention: causal and centered convolutions anchor frame $t$ at input index $S_L t$ (Eq. 2-15), whereas valid unpadded convolution spans the current hop $[S_L t,\; S_L(t+1)-1]$, so its overflow past the hop end is $(S_L t + R_L - 1) - (S_L(t+1) - 1) = R_L - S_L$ (e.g., $400 - 320 = 80$ samples or $5.0\ \mathrm{ms}$ in wav2vec 2.0).

**Tiny hand-worked example**. Take three identical stride-2 convolutions $(k, s, d) = (3, 2, 1)$, downsampling a $100\ \mathrm{Hz}$ Mel spectrogram $8\times$ to $12.5\ \mathrm{Hz}$:

- Layer 1: $S_1 = 2$, $R_1 = 1 + 2 \times 1 = 3$;
- Layer 2: $S_2 = 4$, $R_2 = 3 + 2 \times 2 = 7$;
- Layer 3: $S_3 = 8$, $R_3 = 7 + 2 \times 4 = 15$ frames.

Now evaluate output index $t = 2$ (nominal position $S_3 t = 16$). Under **strictly causal padding**, $p_l^{\mathrm{left}} = 2$, giving $P_3 = 2 + 4 + 8 = 14$, interval $[2, 16]$, and $0$ lookahead frames. Under **symmetric centered padding**, $p_l^{\mathrm{left}} = 1$, giving $P_3 = 1 + 2 + 4 = 7$, interval $[9, 23]$, and lookahead $L_{\mathrm{la}} = 7$ frames ($70\ \mathrm{ms}$)—matching `E02-08`'s `[2, 16]` and `[9, 23]` identically.

As a dilated $d_l > 1$ check, take the 3-layer causal chain `[(3,1,1), (3,1,2), (3,1,4)]` from Chapter 0 Figure 145: cumulative stride $S_3 = 1$, receptive field $R_3 = 1 + 2(1 + 2 + 4) = 15$, and left padding $P_3 = 2 + 4 + 8 = 14$, yielding interval $[t - 14,\; t]$ with $L_{\mathrm{la}} = 0$.

For 2D spectrogram convolutions (such as Qwen3-Omni AuT and FastConformer), time and frequency kernels $(k_{l,t}, k_{l,f})$, strides $(s_{l,t}, s_{l,f})$, and dilations $(d_{l,t}, d_{l,f})$ are independent, so Eq. (2-13) applies separately on each axis:

$$
R_L^{(t)} = 1 + \sum_{j=1}^{L} (k_{j,t} - 1)\, d_{j,t}\, S_{j-1}^{(t)}, \qquad
R_L^{(f)} = 1 + \sum_{j=1}^{L} (k_{j,f} - 1)\, d_{j,f}\, S_{j-1}^{(f)}
\tag{2-16}
$$

When convolutions sit on top of a $100\ \mathrm{Hz}$ Mel spectrogram (window $N_{\mathrm{win}}$, hop $H$), converting a Mel-frame receptive field $R_{\mathrm{mel}}$ back to raw waveform samples counts the first full window plus $R_{\mathrm{mel}} - 1$ hops:

$$
R_{\mathrm{wav}} = N_{\mathrm{win}} + (R_{\mathrm{mel}} - 1)\, H
\tag{2-17}
$$

Degenerate-limit check: when $R_{\mathrm{mel}} = 1$ (no temporal convolution, just one Mel frame), $R_{\mathrm{wav}} = N_{\mathrm{win}} = 400$ samples ($25\ \mathrm{ms}$), recovering the single STFT window exactly.

Chunked streaming, strict causality and measured real-time performance are separate questions. Eq. (2-18) counts only the time spent waiting for audio. Assume the history is available or left-padded. Start the clock at the beginning of the current output hop, collect one full hop, then wait for any extra future audio required by convolution and attention in turn. The three waits do not overlap. Compute and scheduling costs are separate.

$$
T_{\mathrm{front}} = T_{\mathrm{hop}} + T_{\mathrm{la,conv}} + T_{\mathrm{la,attn}}, \qquad T_{\mathrm{hop}} = \frac{S_{\mathrm{wav}}}{f_s}
\tag{2-18}
$$

**Steady state and cold start**. At $12.5\ \mathrm{Hz}$, a strictly causal network has $T_{\mathrm{la,conv}} = T_{\mathrm{la,attn}} = 0$ and waits only $T_{\mathrm{hop}} = 80\ \mathrm{ms}$ under this convention. At startup, check the analysis window as well. For example, an unpadded STFT at $16\ \mathrm{kHz}$ needs $400$ samples ($25\ \mathrm{ms}$) for the first window, then another $160$ samples ($10\ \mathrm{ms}$) for each subsequent window.

Return to steady state at $12.5\ \mathrm{Hz}$. With the symmetric centered $8\times$ convolution above and no attention lookahead, the extra $7$ Mel hops take $70\ \mathrm{ms}$, giving $80+70=150\ \mathrm{ms}$ in all. At an output rate of $6.25\ \mathrm{Hz}$, buffering a single output hop alone takes $160\ \mathrm{ms}$.

<a name="sec-2-2-2"></a>

### 2.2.2 Five Production Acoustic Front-Ends: Evolution from Offline Waveforms to Zero-Lookahead Streaming

Following the progression **"offline raw waveforms $\to$ Mel acceleration $\to$ $12.5\ \mathrm{Hz}$ & dynamic windows $\to$ strictly causal zero lookahead,"** we verify five production stems via Eqs. (2-12)–(2-18). All numbers are cross-checked by `receptive_field.py` and `E02-05`–`E02-07` at $f_s = 16\ \mathrm{kHz}$, $N_{\mathrm{win}} = 400$, $H = 160$.

- **Step 1 (Raw-waveform anchor): wav2vec 2.0 / HuBERT / WavLM 7-layer CNN ($50\ \mathrm{Hz}$)**. Why does this stem use seven unpadded layers with kernels $(10, 3, 3, 3, 3, 2, 2)$ and strides $(5, 2, 2, 2, 2, 2, 2)$ on $16\ \mathrm{kHz}$ PCM? Plugging into Eqs. (2-12)–(2-13) reveals cumulative stride $S_7 = 5 \times 2^6 = 320$ samples ($20.0\ \mathrm{ms}$ hop, **$50.0\ \mathrm{Hz}$**) and receptive field $R_1 = 10 \to 20 \to 40 \to 80 \to 160 \to 240 \to R_7 = \mathbf{400}$ samples (**$25.0\ \mathrm{ms}$**)—rediscovering speech processing's classic $25\ \mathrm{ms}$ window / $20\ \mathrm{ms}$ hop with learned filters! Yet raw-waveform convolutions are heavy, and the full-utterance bidirectional Transformer prevents streaming.
- **Step 2 (Faster via Mel, but trapped by 30 s padding): Whisper Encoder ($50\ \mathrm{Hz}$)**. Takes a $100\ \mathrm{Hz}$ Mel spectrogram through two centered 1D convolutions `[(3, 1, 1), (3, 2, 1)]`: Mel stride $S_{\mathrm{mel}} = 2$ (**$50.0\ \mathrm{Hz}$**), Mel span $R_{\mathrm{mel}} = 5$ frames, waveform span $R_{\mathrm{wav}} = 400 + 4\times 160 = \mathbf{1040}$ samples (**$65.0\ \mathrm{ms}$**), and $20.0\ \mathrm{ms}$ convolutional lookahead. However, hard-padding inputs to $30\ \mathrm{s}$ ($3000 \to 1500$ frames) under global bidirectional attention wastes compute on short utterances.
- **Step 3 (Zero-parameter stacking & $8\times$ downsampling): SenseVoice LFR ($16.67\ \mathrm{Hz}$) and Qwen3-Omni AuT ($12.5\ \mathrm{Hz}$)**.
  - **SenseVoice** (`arXiv:2407.04051`) applies parameter-free Low Frame Rate stacking (`lfr_m = 7, lfr_n = 6`), concatenating $7$ consecutive 80D Fbank frames into $560$ dims with stride $6$: equivalent to $(k=7, s=6, d=1)$, emitting **$16.67\ \mathrm{Hz}$** ($60.0\ \mathrm{ms}$/frame), $R_{\mathrm{wav}} = 400 + 6\times 160 = \mathbf{1360}$ samples ($85.0\ \mathrm{ms}$), and $30.0\ \mathrm{ms}$ centered lookahead. Paired with bidirectional SAN-M attention, it also anchors CosyVoice's S3Tokenizer (Chapter 3).
  - **Qwen3-Omni AuT** (`arXiv:2509.17765`) places 3 Conv2D downsampling blocks on $100\ \mathrm{Hz}$, 128-band Mel inputs for native **$12.5\ \mathrm{Hz}$** ($80.0\ \mathrm{ms}$/frame). Evaluating standard centered $3\times 3$ stride-$(2, 2)$ blocks gives $R_3^{(t)} = R_3^{(f)} = 15$, compresses frequency $128 \to 16$, spans $R_{\mathrm{wav}} = 400 + 14\times 160 = \mathbf{2640}$ samples (**$165.0\ \mathrm{ms}$**), and incurs $70.0\ \mathrm{ms}$ lookahead; dynamic chunked attention eliminates Whisper's 30 s padding.
- **Step 4 (Zeroing lookahead to lock the $80\ \mathrm{ms}$ streaming floor): Voxtral Realtime ($12.5\ \mathrm{Hz}$)**. Building on Voxtral (`arXiv:2507.13264`), Mistral's Voxtral Realtime (`arXiv:2602.11298` Table 1 & §2) applies a 2-layer strictly causal conv stem `[(3, 1, 1), (3, 2, 1)]` that downsamples $100\ \mathrm{Hz}$ `128-Mel` inputs to $50\ \mathrm{Hz}$: $R_{\mathrm{mel}} = 1 + 2\cdot 1 + 2\cdot 1 = 5$ Mel frames, local waveform RF $R_{\mathrm{wav}} = 400 + 4\times 160 = \mathbf{1{,}040}$ samples (**$65.0\ \mathrm{ms}$**), and left padding $P_2 = 4 = R_{\mathrm{mel}} - 1$ for $0.0\ \mathrm{ms}$ conv lookahead. It then runs **32 layers of `750`-frame ($15.0\ \mathrm{s}$) causal sliding-window self-attention** and an exit **`4×` frame-stacking MLP (`1280×4 → 3072`)** to reach **$12.5\ \mathrm{Hz}$** ($80.0\ \mathrm{ms}$ hop) with zero conv or attention lookahead.

| Front-End Architecture | Input Domain | Rate / Hop | Stem Waveform RF | Conv Lookahead / Streaming | Encoder Attention & Adapter |
|---|---|---|---|---|---|
| **wav2vec 2.0 / HuBERT** | 16 kHz PCM | $50.0\ \mathrm{Hz}$ / $20\ \mathrm{ms}$ | $400$ smp ($25\ \mathrm{ms}$) | $5.0\ \mathrm{ms}$ overlap / Offline | Full-utterance bidirectional |
| **Whisper Encoder** | 100 Hz Mel | $50.0\ \mathrm{Hz}$ / $20\ \mathrm{ms}$ | $1040$ smp ($65\ \mathrm{ms}$) | $20.0\ \mathrm{ms}$ / Offline | 30 s fixed-block bidirectional |
| **SenseVoice LFR (7/6)** | 100 Hz Fbank | $16.67\ \mathrm{Hz}$ / $60\ \mathrm{ms}$ | $1360$ smp ($85\ \mathrm{ms}$) | $30.0\ \mathrm{ms}$ / Offline | Full-utterance SAN-M |
| **Qwen3-Omni AuT** | 100 Hz 128-Mel | $12.5\ \mathrm{Hz}$ / $80\ \mathrm{ms}$ | $2640$ smp ($165\ \mathrm{ms}$) | $70.0\ \mathrm{ms}$ / Chunked | Dynamic chunked window |
| **Voxtral Realtime** | 100 Hz 128-Mel | $12.5\ \mathrm{Hz}$ / $80\ \mathrm{ms}$ | $1040$ smp ($65.0\ \mathrm{ms}$) | **$0.0\ \mathrm{ms}$ / Strictly causal** | 32L `15 s` causal window + `4×` Frame-Stack MLP |

![Figure 10: Cumulative frame step, pure convolutional receptive field, and inter-frame overlap ratio across five representative audio convolutional front-ends](../figures_en/fig10_ch02_ssl_stride_rf_compare.png)

**Three Steps to Read Figure 10** (comparing production encoder stems alongside Chapter 3 codec stems):

1. **Read the solid blue bars in panel (a) (pre-attention convolutional hop $\Delta t$)**: EnCodec 24k ($13.3\ \mathrm{ms}$), HuBERT/WavLM and Whisper ($20.0\ \mathrm{ms}$), and Mimi's pre-attention 25 Hz SEANet ($40.0\ \mathrm{ms}$, followed by $10\ \mathrm{s}$ causal attention and $s=2$ downsampling to $80.0\ \mathrm{ms}$) step upward progressively, while $8\times$-compressed FastConformer/AuT jumps straight to **$80.0\ \mathrm{ms}$**.
2. **Compare the hatched green bars on the right (pre-attention pure convolutional receptive field $R$)**: At $20.0\ \mathrm{ms}$ hop, HuBERT spans $25.0\ \mathrm{ms}$ while Whisper adds STFT width to reach $65.0\ \mathrm{ms}$. Counting `k=3` residual blocks and stem/tail convs, 10-layer causal SEANet spans $59.9\ \mathrm{ms}$ (`1,438` samples) in EnCodec 24k and **$178.3\ \mathrm{ms}$ (`4,280` samples)** in Mimi 25 Hz SEANet, while AuT spans $165.0\ \mathrm{ms}$.
3. **Check the inter-frame overlap ratio $R / \Delta t$ in panel (b)**: Above the red dashed floor $R / \Delta t = 1$, practical front-ends span $1.25\times$ to $4.49\times$ ($4.49\times$ and $4.46\times$ for 10-layer EnCodec and Mimi SEANet), trading overlap compute for smooth frame transitions.

> **One-Sentence Falsifiable Failure Boundary**: Leaving even one centered strided convolution (instead of left-only padding) or one frame of future attention inside a streaming encoder guarantees that modifying future inputs $t > t_0$ induces a non-zero shift at $t \le t_0$ (`E02-12` verifies exact $0.0$ future leakage for strictly causal convolution).

---

<a name="sec-2-3"></a>

## 2.3 Self-Supervised Speech and General Audio Encoders (HuBERT, WavLM, Whisper Encoder, BEATs/EAT/AuT)

Mel spectrograms and local strided convolutions only see energy levels—they do not understand phonemes or semantics. Modern audio LLMs stack large pretrained encoders atop these front-ends in two roles: as continuous encoders wired to an LLM via an adapter (Qwen3-Omni, SALMONN, Voxtral), or as frozen semantic teachers distilling Chapter 3's discrete audio codecs (WavLM for Mimi, w2v-BERT 2.0 for X-Codec 2.0).

**A beginner's first-principles puzzle: why can't we just apply text BERT straight to speech?** Text ships with a finite vocabulary (say $50{,}000$ subwords), so masking a few words into `[MASK]` reduces pre-training to multi-class cross-entropy. Speech, however, is a continuous stream of floating-point frames with neither word boundaries nor a ready-made dictionary. Regressing masked Mel frames with MSE wastes capacity memorizing background noise and speaker timbre instead of learning phonetic structure.

Every breakthrough in speech self-supervised learning (SSL) attacks this single core dilemma: **continuous speech lacks a discrete vocabulary**. Let us map the three main solutions visually before deriving their equations.

![Figure 96: Three self-supervised masked-prediction paradigms compared: HuBERT/WavLM offline clustering, BEST-RQ frozen random projection quantization, and Audio-MAE/BEATs 2D spectrogram patching](../figures_en/fig96_concept_ssl_masking_hubert_beats.png)

**Three Steps to Read Figure 96** (an overview map; full derivations follow in §§2.3.1–2.3.5):

1. **Column (a) HuBERT / WavLM (offline latent clustering)**: A 7-layer CNN compresses $16\ \mathrm{kHz}$ PCM into $50\ \mathrm{Hz}$ frames `[z1, z2, [M], [M], z5, z6]`, masks contiguous spans into `[M]`, and trains a bidirectional Transformer to predict offline $k$-means cluster IDs via cross-entropy $\mathcal{L}_{\mathrm{CE}}$ solely on masked positions.
2. **Column (b) BEST-RQ (frozen random-projection quantization)**: Eliminates expensive multi-round clustering. A side branch projects Mel frames through a **permanently frozen random matrix $\mathbf{R}$ and frozen codebook $\mathbf{C}$** to grab nearest-neighbor pseudo-labels; the masked Conformer predicts those indices with zero codebook collapse, powering 10M+-hour multilingual models like Google USM and NVIDIA NEST.
3. **Column (c) Audio-MAE / BEATs (2D time-frequency patches)**: Built for music and environmental scenes, these slice 2D Mel spectrograms into $16 \times 16$ patches and mask $75\%\text{–}80\%$. Audio-MAE feeds only visible patches to its encoder and reconstructs masked pixels in a decoder; BEATs feeds the full sequence with `[MASK]` tokens to predict discrete labels from an iterative acoustic tokenizer.

> **Minimal Operational Definition Box: Four Building Blocks of Masked-Frame SSL**
>
> 1. **Contiguous mask spans**: From $T$ frames $\{\mathbf{h}_t\}_{t=1}^T$, replace randomly sampled contiguous spans $\mathcal{M}$ with a learnable `[M]` vector (masking multiple adjacent frames prevents trivial 1-frame interpolation shortcuts).
> 2. **Lloyd $k$-means**: Alternate nearest-centroid assignment and cluster-mean updates to partition continuous speech frames into $K$ acoustic prototypes.
> 3. **Masked contrastive InfoNCE (wav2vec 2.0)**: At $t \in \mathcal{M}$, use temperature-$\kappa$ scaled cosine similarity to pick the true quantized target $\mathbf{q}_t$ from $N_{\mathrm{neg}}$ in-utterance distractors.
> 4. **Masked discrete cross-entropy (HuBERT)**: Replace online negative sampling with offline $k$-means pseudo-labels $z_t$ and compute $K$-way cross-entropy at $t \in \mathcal{M}$ (downstream CTC ASR fine-tuning lives in Chapter 4).

<a name="sec-2-3-1"></a>

### 2.3.1 Deterministic $k$-Means Objective, Monotonic Convergence, and Cluster Purity

**Start with a 4-number 1D toy clustering**. Suppose four 1D frames are $\{1.0, 2.0, 8.0, 9.0\}$ with $K = 2$ initial centroids $\mu_1 = 1.0, \mu_2 = 8.0$. Step 1 (assign): $\{1.0, 2.0\}$ join cluster 1 and $\{8.0, 9.0\}$ join cluster 2, giving total squared distance $0^2 + 1^2 + 0^2 + 1^2 = 2.0$. Step 2 (recompute means): $\mu_1 \leftarrow 1.5, \mu_2 \leftarrow 8.5$, cutting squared distance to $0.5^2 \times 4 = 1.0$—converged!

Generalizing this "nearest-assignment, mean-update" cycle to $T$ $D$-dimensional speech vectors $\{\mathbf{h}_t\}_{t=1}^T \subset \mathbb{R}^D$, Lloyd's algorithm minimizes within-cluster squared inertia:

$$
\begin{aligned}
&\mathcal{J}_{\mathrm{km}}\!\left(\{\boldsymbol{\mu}_c\}_{c=1}^K,\; \{z_t\}_{t=1}^T\right) = \sum_{t=1}^{T} \|\mathbf{h}_t - \boldsymbol{\mu}_{z_t}\|_2^2, \\
&z_t^{(s)} = \arg\min_{c \in \{1,\dots,K\}} \|\mathbf{h}_t - \boldsymbol{\mu}_c^{(s-1)}\|_2^2, \qquad
\boldsymbol{\mu}_c^{(s)} = \frac{1}{|C_c^{(s)}|}\sum_{t \in C_c^{(s)}} \mathbf{h}_t
\end{aligned}
\tag{2-19}
$$

Here $C_c^{(s)} = \{t : z_t^{(s)} = c\}$. Why is every iteration guaranteed monotonically non-increasing? Holding centroids fixed, picking each frame's nearest centroid cannot increase its squared distance. Holding assignments fixed, taking the gradient $\nabla_{\boldsymbol{\mu}}\sum_{t \in C_c} \|\mathbf{h}_t - \boldsymbol{\mu}\|_2^2 = -2\sum_{t \in C_c}(\mathbf{h}_t - \boldsymbol{\mu}) = \mathbf{0}$ (with positive-definite Hessian $2|C_c|\mathbf{I} \succ 0$) identifies the cluster mean $\boldsymbol{\mu}_c^{(s)}$ as the unique global minimizer, guaranteeing $\mathcal{J}_{\mathrm{km}}^{(s)} \le \mathcal{J}_{\mathrm{km}}^{(s - 1/2)} \le \mathcal{J}_{\mathrm{km}}^{(s-1)}$.

Deterministic $k$-means++ seeding (drawing each new centroid with probability proportional to its squared distance $D^2$ from existing centroids) prevents two seeds from colliding in one cluster. On `E02-09`'s 40D four-vowel Mel features, inertia falls strictly monotonically from $19{,}467.87$ to $7{,}392.66$ in $3$ steps.

When reference labels $y_t \in \{1, \dots, C\}$ (such as ground-truth phonemes or speakers) are available, **cluster purity** measures how cleanly each cluster maps to a single class:

$$
\mathrm{Purity}(z, y) = \frac{1}{T}\sum_{c=1}^{K} \max_{a \in \{1,\dots,C\}} \left|\{t \in \{1,\dots,T\} : z_t = c \;\land\; y_t = a\}\right| \in \left[\frac{1}{C},\; 1\right]
\tag{2-20}
$$

Purity measures majority-label accuracy for a given clustering: for 4 frames with true labels `[a, a, i, i]` assigned to clusters `[0, 0, 0, 1]`, cluster 0 has majority count 2 and cluster 1 has count 1, giving $(2+1)/4 = 0.75$. The four-vowel score of 0.7000 in `E02-09` concerns one sample and clustering.

Label opposite corners of a square alike and the other pair differently; four singleton clusters give purity 1, yet the two class hulls intersect at the center. More generally, setting $K = T$ mechanically yields $\mathrm{Purity} = 1.0$ even on pure noise, so layerwise comparisons must fix $K$ and the clustering protocol (Figure 11b) or report normalized mutual information (NMI).

<a name="sec-2-3-2"></a>

### 2.3.2 wav2vec 2.0 Contrastive InfoNCE and HuBERT Masked Discrete Prediction

> **Prerequisite Micro-Bridge: InfoNCE and Gumbel-Softmax Intuition**. **InfoNCE** frames unlabeled representation learning as a "$1$ positive vs. $N_{\mathrm{neg}}$ distractors" classification contest scaled by temperature $\kappa$ (cross-modal alignment proofs live in Chapter 7 §7.1). **Gumbel-Softmax** (`arXiv:1611.01144`) perturbs discrete logits with Gumbel noise and applies an annealed softmax so forward passes approximate hard selection while gradients still flow backward (quantization gradient flow follows in Chapter 3 §3.1).

**Route 1: wav2vec 2.0 online quantization + contrastive InfoNCE** (`arXiv:2006.11477`). After the seven-layer waveform CNN produces $50\ \mathrm{Hz}$ latents $\mathbf{z}_t$, two branches diverge: one passes $\mathbf{z}_t$ through a Gumbel-Softmax product quantizer into discrete targets $\mathbf{q}_t$, while the other replaces masked spans $\mathcal{M}$ with `[M]` and runs a bidirectional Transformer to produce context vectors $\mathbf{c}_t$.

Let unit cosine similarity be $\mathrm{sim}(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a}^\top \mathbf{b}}{\|\mathbf{a}\|_2 \|\mathbf{b}\|_2}$. Sampling $N_{\mathrm{neg}}$ distractor targets $\{\tilde{\mathbf{q}}_{t,j}\}_{j=1}^{N_{\mathrm{neg}}}$ from the same utterance, the contrastive InfoNCE loss (paper default $\kappa = 0.1$) is:

$$
\mathcal{L}_{\mathrm{InfoNCE}} = -\frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}} \ln \frac{\exp\!\left(\mathrm{sim}(\mathbf{c}_t, \mathbf{q}_t)/\kappa\right)}{\exp\!\left(\mathrm{sim}(\mathbf{c}_t, \mathbf{q}_t)/\kappa\right) + \sum_{j=1}^{N_{\mathrm{neg}}}\exp\!\left(\mathrm{sim}(\mathbf{c}_t, \tilde{\mathbf{q}}_{t,j})/\kappa\right)}
\tag{2-21}
$$

**Tiny hand-worked example and degenerate limit**. Set $D = 4$, $N_{\mathrm{neg}} = 3$, and $\kappa = 0.1$:

- **Perfect alignment**: $\mathbf{c}_t = \mathbf{q}_t = (1, 0, 0, 0)^\top$ with the three remaining orthonormal basis vectors as negatives. Scaled logits are $(10, 0, 0, 0)$, so Eq. (2-21) gives $\mathcal{L} = \ln(1 + 3 e^{-10}) \approx 0.000136\ \mathrm{nats}$.
- **Orthogonal degenerate limit**: If $\mathbf{c}_t$ is orthogonal to both positive and negative vectors ($\mathrm{sim} = 0$), every exponential equals $1$ and the loss reduces to uniform-guessing entropy:

$$
\mathcal{L}_{\mathrm{InfoNCE}}^{\mathrm{orth}} = -\ln\frac{1}{1 + N_{\mathrm{neg}}} = \ln(1 + N_{\mathrm{neg}})
\tag{2-22}
$$

For $N_{\mathrm{neg}} = 3$, $\ln 4 \approx 1.386294\ \mathrm{nats}$, matching `E02-10` digit for digit. Yet wav2vec 2.0 faces two pain points: online quantization risks codebook collapse (requiring an auxiliary diversity penalty), and in-utterance negative sampling can falsely penalize another frame of the same vowel (**false negatives**).

**Route 2: Core anchor HuBERT offline iterative clustering** (`arXiv:2106.07447`). Keeping the identical $50\ \mathrm{Hz}$ seven-layer CNN and Transformer, HuBERT eliminates both collapse and false negatives with a "freeze pseudo-labels first, classify second" loop:

1. **Iteration 1 (why only $K = 100$ clusters?)**: Run offline $k$-means on 39D MFCCs to generate pseudo-labels $z_t$. Because raw MFCCs are noisy with moderate purity, forcing too many clusters merely shatters noise into fragmented bins; starting coarse at $K = 100$ keeps targets stable.
2. **Iteration 2 (why expand to $K = 500$ clusters?)**: Extract mid-layer features (e.g., layer 6 or 9 of HuBERT Base) from Iteration 1 and re-cluster. With speaker variance largely stripped out, expanding to $K = 500$ captures fine context-dependent allophones.
3. **Cross-entropy on masked positions only**: On toy sequence `[z1, z2, [M], [M], z5, z6]`, compute scaled cosine cross-entropy (temperature $T_{\mathrm{hub}} = 0.1$) solely on masked frames $3$ and $4$ between projected context $\mathbf{W}_p \mathbf{c}_t$ and the $K$ cluster embeddings $\{\mathbf{e}_c\}_{c=1}^K$:

$$
\mathcal{L}_{\mathrm{HuBERT}} = -\frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}} \ln \frac{\exp\!\left(\mathrm{sim}(\mathbf{W}_p \mathbf{c}_t, \mathbf{e}_{z_t})/T_{\mathrm{hub}}\right)}{\sum_{c=1}^{K}\exp\!\left(\mathrm{sim}(\mathbf{W}_p \mathbf{c}_t, \mathbf{e}_c)/T_{\mathrm{hub}}\right)}
\tag{2-23}
$$

**Why evaluate the loss only on `[M]` positions?** Scoring unmasked frames lets the model cheat by memorizing the local MFCC mapping; grading solely on hidden contiguous spans forces the Transformer to combine surrounding context and learn both acoustic modeling and implicit phonemic language modeling simultaneously.

Contrasting the two denominators highlights their core difference: wav2vec 2.0 (Eq. 2-21) uses a sampled $(1 + N_{\mathrm{neg}})$-way denominator prone to false-negative collisions, whereas HuBERT (Eq. 2-23) uses a fixed $K$-class denominator with orthogonal limit $\ln K$. Because unit cosine similarity lies strictly inside $[-1, 1]$, low temperature $\kappa = T_{\mathrm{hub}} = 0.1$ is essential: at $K = 100$ with perfect alignment ($\mathrm{sim}_+ = 1, \mathrm{sim}_- = 0$), setting $T_{\mathrm{hub}} = 1.0$ yields only $\frac{e^1}{e^1 + 99} = 2.67\%$ probability ($\mathcal{L} = 3.62\ \mathrm{nats}$), whereas $T_{\mathrm{hub}} = 0.1$ stretches the positive logit to $10$ and lifts probability to $\frac{e^{10}}{e^{10} + 99} = 99.55\%$ ($\mathcal{L} = 0.0045\ \mathrm{nats}$).

<a name="sec-2-3-3"></a>

### 2.3.3 From Anchor to Lineage: How Speech Encoders Overcame HuBERT's Three Bottlenecks

Anchored on HuBERT, the past five years of production speech encoders are not a random catalog—they address three successive **structural bottlenecks**:

- **Wall A (Collapse under overlapping speakers and noise) $\to$ WavLM (`arXiv:2110.13900`)**. HuBERT pretrained only on clean single-speaker speech and stumbled in noisy multi-talker rooms. WavLM constructs mixtures $x_{\mathrm{mix}} = x_{\mathrm{prim}} + \gamma x_{\mathrm{sec}}$ with overlap kept strictly below $50\%$ so duration dominance unambiguously identifies the primary speaker, demanding that masked heads **predict only the primary speaker's clean cluster IDs $z_t$**, aided by gated relative position bias. That joint "masked prediction + denoising" objective made WavLM the preferred semantic teacher for Mimi, FocalCodec, and ZipCodec.
- **Wall B (Offline multi-round $k$-means is too slow on 10M+ hours) $\to$ Conformer + BEST-RQ / w2v-BERT 2.0**.
  - **Conformer** (`arXiv:2005.08100`) sandwiches self-attention and depthwise-separable convolution between feed-forward blocks to capture both global context and local spectral structure.
  - **BEST-RQ** (`arXiv:2202.01855`) bypasses offline $k$-means with a counterintuitive trick: initialize a random projection $\mathbf{R}$ and codebook $\mathbf{C}$ and **keep both frozen forever**. Why can random partitions train top-tier encoders? Because masked SSL truly requires **target consistency** (similar acoustic frames always land in the same bucket), not pre-baked phonetic semantics! **Google USM** (`arXiv:2303.01037`, 2B) used 12M hours of unlabeled audio in over $300$ languages to pretrain its encoder. After fine-tuning, it performed ASR in over $100$ languages.
  - Two companion scalable lines are **w2v-BERT 2.0** (`arXiv:2312.05187`, 600M, $143+$ languages, semantic trunk of X-Codec 2.0), unifying contrastive and masked objectives, and **Data2Vec 2.0** (`arXiv:2212.07525`), which regresses continuous EMA teacher targets while encoding only visible frames. With a convolutional decoder and reused teacher representations, Data2Vec 2.0 matched wav2vec 2.0 on LibriSpeech with a $10.6\times$ pretraining speedup.
- **Wall C (Out-of-domain generalization and the $50\ \mathrm{Hz}$ rate bottleneck) $\to$ Weakly supervised Whisper and native $12.5\ \mathrm{Hz}$ AuT**. **Whisper** (`arXiv:2212.04356`) achieves high noise robustness via massive weak transcription supervision (`v3-turbo` keeps 32 encoder layers with a 4-layer decoder, 809M), and **Whisper-AT** (`arXiv:2307.03183`) showed its frozen encoder retains ambient cues that a lightweight classifier can use to identify background sounds. To eliminate 30 s padding and $50\ \mathrm{Hz}$ bloat altogether, Qwen3-Omni's **AuT** (`arXiv:2509.17765`, ~0.6B) pretrains from scratch on 20M hours of speech and general audio to emit native $12.5\ \mathrm{Hz}$ features with dynamic chunked windows.

For massively multilingual scaling (Meta XLS-R, MMS, Omnilingual ASR 7B, mHuBERT-147, XEUS) and articulatory/syllabic frontiers (SPARC, Sylber), use the quick-reference matrix below:

| Encoder Family | Core Mechanism / Supervision | Input $\to$ Native Rate | Strengths & Downstream Roles | Key Engineering Limits |
|---|---|---|---|---|
| **HuBERT** | Offline iterative $k$-means masked CE | 16 kHz PCM $\to$ 50 Hz | Phoneme separation benchmark; SpeechTokenizer teacher | Non-streaming; clean single-speaker focus |
| **WavLM** | Masked CE + mixed-speaker denoising | 16 kHz PCM $\to$ 50 Hz | ASR + speaker + overlap robustness; Mimi semantic teacher | Non-streaming; weak on general SFX/music |
| **w2v-BERT 2.0** | Contrastive + masked Conformer | 16 kHz Fbank $\to$ 50 Hz | Cross-lingual semantics across $143+$ languages; X-Codec 2.0 | Large footprint (~600M); non-streaming |
| **BEST-RQ / USM / Omnilingual** | Frozen random quantizer or massive SSL | Mel / PCM $\to$ 25–50 Hz | Pretraining across 300–4,000+ languages (USM / XEUS / MMS) | Heavy compute; mostly offline encoding |
| **SPARC / Sylber** | Vocal-tract kinematics / syllabic SSL | 16 kHz PCM $\to$ 50 / 4–5 Hz | Disentangled articulation; ultra-low-rate syllables | Speech-focused; unsuitable for complex SFX |
| **Whisper Encoder** | Massive weakly supervised ASR/ST | 16 kHz Mel $\to$ 50 Hz | Strong noise & accent robustness; standard LALM start | 30 s fixed zero-padding; non-causal |
| **Qwen3-Omni AuT** | 20M hours mixed speech & general audio | 16 kHz 128-Mel $\to$ 12.5 Hz | Native 12.5 Hz, no padding, covers speech & SFX | Full dual-brain design in Chapter 6 |

<a name="sec-2-3-4"></a>

### 2.3.4 Layerwise Evolution: From Low-Level Acoustics to Mid-to-Upper-Level Linguistics

How should we decide whether to use the **final layer** of a pretrained speech encoder? **SUPERB** (`arXiv:2105.01051`) uses a weighted sum of layers. Layerwise probes by **Pasad et al.** (`arXiv:2107.04734`, `2211.03929`) find that the layers richest in phonetic information vary with the model and pretraining objective. The synthetic encoder in Figure 11 illustrates one possible pattern, an **inverted-U phoneme curve crossed by a U-shaped speaker curve**.

A **two-way information bottleneck** offers one intuition for the drop in phoneme purity at the final layer of this simulation.

1. **Early layers (layers 1–3)**: Close to the waveform CNN, these layers preserve speaker timbre, pitch $f_0$, and channel acoustics while leaving phonemes tangled together.
2. **Mid-to-upper layers (layers 6–9 of this 12-layer example)**: Cross-frame attention denoises context and intentionally flattens content-irrelevant speaker differences, **pushing phoneme purity to its peak**.
3. **Topmost layers (layers 10–12)**: Sitting right next to the masked reconstruction head, representations bend back from abstract phonemes toward local acoustic cluster IDs to satisfy the pre-training loss—dropping phoneme purity while letting speaker acoustics rebound.

![Figure 11: Inverted-U phoneme purity curve, U-shaped speaker purity curve, and vocabulary-size K saturation trade-off in a 12-phoneme synthetic encoder](../figures_en/fig11_ch02_kmeans_purity_layers.png)

**Three Steps to Read Figure 11** (deterministic 12-layer, 12-phoneme, 4-speaker teaching probe):

1. **Trace the solid blue curve in panel (a) (phoneme cluster purity, $K = 16$)**: Purity climbs steeply from `32.4%` at layer 1 into the green mid-deep distillation zone (layers 6–9), **peaking at `89.2%` in layer 8** (`88.6%` in layer 9), then falls back to **`40.6%`** across layers 10–12—a textbook inverted-U peak.
2. **Contrast the brick-red dashed curve in panel (a) (speaker cluster purity)**: It mirrors the phoneme curve cleanly—starting at **`87.6%`** in layer 1, bottoming out at **`30.3%`** in layer 9 (where speaker identity is suppressed in favor of phonetic identity), and rebounding to **`60.0%`** by layer 12 as the model regresses acoustic targets.
3. **Read the dual y-axes in panel (b) (vocabulary size $K$ sweep)**: Log-scaled $K \in \{4, 8, 16, 32, 64, 128\}$ corresponds to bitrate $50 \log_2 K\ \mathrm{bps}$. Solid green phoneme purity (left axis) jumps from `33.2%` ($K=4$) to `76.4%` ($K=16$) and plateaus once all $12$ synthetic phonemes are covered, while dashed gold quantization MSE (right axis) keeps dropping from `0.80` to `0.10`—showing larger $K$ refines acoustic detail rather than phonetic categories.

> Figure 11 scans 12 layers and 12 phonemes. A separate three-layer, four-phoneme simulation in `E02-11` gives phoneme purities of `0.2500 → 1.0000 → 0.7969` and speaker purities of `1.0000 → 0.2500 → 0.390625`. Real networks need not follow either pattern.

For semantic distillation or ASR, include mid-to-upper layers in a layerwise comparison on a validation set. Consider SUPERB's learnable layer-weighted fusion (adding only $L$ scalar weights, e.g., 24 floats) when downstream tasks span speaker, emotion, and content:

$$
\tilde{\mathbf{h}}_t = \sum_{l=1}^{L} w_l\, \mathbf{h}_t^{(l)}, \qquad w_l = \frac{\exp(\lambda_l)}{\sum_{j=1}^{L}\exp(\lambda_j)}
\tag{2-24}
$$

<a name="sec-2-3-5"></a>

### 2.3.5 [★★ Advanced] General Audio Encoders: 2D Spectrogram Patches, BEATs, and EAT / Audio-JEPA

> **First-Pass Reading Tip**: If you only need speech recognition or voice chat right now, skip ahead to §2.4. If your model must also understand symphonies, sirens, and kitchen soundscapes, this subsection explains why speech SSL breaks down there and how general audio encoders solved it in two leaps.

**Why do speech-only encoders struggle with complex soundscapes?** Human speech is roughly monophonic and 1D-sequential—usually one vocal tract speaks at a time—so HuBERT slices audio into 1D time frames. Real acoustic scenes (rain plus guitar plus barking) are **polyphonic and 2D time-frequency overlapped**: low bass drums, mid vocals, and high birdsong occupy the exact same millisecond. Collapsing frequency into one 1D frame vector blurs those sources together.

**One concrete patching anchor plus two paradigm leaps**:

- **Anchor calculation (2D patches + pixel reconstruction: Audio-MAE)**: Treat a $10\ \mathrm{s}$, $128$-band Mel spectrogram (shape $1{,}000 \times 128$) as an image and tile it into $16 \times 16$ time-frequency patches: $\lfloor 1000 / 16 \rfloor = 62$ columns along time $\times$ $128 / 16 = 8$ rows along frequency $= 496$ patches! **Audio-MAE** (`arXiv:2207.06405`, building on CNN baseline **PANNs** and pure-ViT **AST**) masks $80\%$ of patches, feeds only ~100 visible patches into the encoder, and reconstructs masked pixels in a decoder (powering Chapter 3's SemantiCodec).
- **Leap 1 (Pixel MSE wastes compute on high-frequency noise) $\to$ BEATs discrete acoustic labels**: **BEATs** (`arXiv:2212.09058`) drops pixel MSE in favor of a two-stage iterative self-distillation loop that maps each 2D patch into a discrete acoustic label. Iteration 1 trains an initial ViT on random-projection patch labels (BEST-RQ style); Iteration $i \ge 2$ trains a self-distilled VQ tokenizer to reconstruct the previous ViT's semantic latents rather than raw pixels, then freezes it to generate higher-level discrete targets. SALMONN pairs Whisper and BEATs in parallel to cover both speech and ambient scenes.
- **Leap 2 (Predict abstract latents instead of raw pixels) $\to$ EAT and Audio-JEPA / WavJEPA**: Predicting a teacher's latent features operates at a higher semantic level than raw pixels. **EAT** (`arXiv:2401.03497`) applies 2D inverse block masking (keeping small contiguous islands visible while masking broad context) and regresses both frame-level and utterance-level features of an EMA teacher ($\eta \in (0.99, 0.9999)$):

$$
\boldsymbol{\theta}_{\mathrm{tea}} \leftarrow \eta\, \boldsymbol{\theta}_{\mathrm{tea}} + (1 - \eta)\, \boldsymbol{\theta}_{\mathrm{stu}}, \qquad
\mathcal{L}_{\mathrm{EAT}} = \mathcal{L}_{\mathrm{frame}}\!\left(\hat{\mathbf{h}}_{\mathcal{M}}^{\mathrm{stu}},\; \bar{\mathbf{h}}_{\mathcal{M}}^{\mathrm{tea}}\right) + \mathcal{L}_{\mathrm{utt}}\!\left(\hat{\mathbf{g}}^{\mathrm{stu}},\; \bar{\mathbf{g}}^{\mathrm{tea}}\right)
\tag{2-25}
$$

Following the same latent-prediction philosophy, **Audio-JEPA** (`arXiv:2507.02915`) runs joint-embedding prediction on Mel patches, while **WavJEPA** (`arXiv:2509.23238`) predicts semantic latents directly on raw waveforms without losing phase. The compact table below indexes key general-audio and music extensions (linked to Chapters 7, 8, and 15):

| Domain Extension Encoder | Core Design Highlight | Target Workload & Chapter Pointer |
|---|---|---|
| **Dasheng (1.2B)** | Large-scale general-audio MAE scaling | General soundscapes & DashengTokenizer (Ch. 3) |
| **CLAP** | Dual-tower audio–text contrastive alignment | Zero-shot audio retrieval & evaluation metrics (Ch. 7, 15) |
| **MERT / MusicFM / MuQ** | CQT music theory + RVQ / BEST-RQ / Mel-RVQ | Harmony, rhythm & full-song music understanding (Ch. 8) |
| **CLaMP 2 / CLaMP 3** | Unified audio, MIDI, sheet music & 100+ language space | Cross-modal symbolic-and-waveform music retrieval (Ch. 8) |

---

<a name="sec-2-4"></a>

## 2.4 Five Cross-Modal Projection Adapters and Frame-Rate Compression

Once a continuous encoder produces $50\ \mathrm{Hz}$ features (Whisper, WavLM, BEATs) or $12.5\ \mathrm{Hz}$ features (AuT, FastConformer) as $\mathbf{H}_a \in \mathbb{R}^{B \times T' \times d_a}$, can we just prepend them straight into an LLM prompt?

Check the **context budget for a 10-minute recording** ($600\ \mathrm{s}$ plus $L_{\mathrm{txt}} = 128$ text tokens) entering a 32-layer, 8-KV-head, $d_h = 128$, BF16 LLM (verified in `E02-16`):

- Feeding raw $50\ \mathrm{Hz}$ Whisper outputs directly: $T' = 30{,}000$ vectors, total length $30{,}128$, requiring $9.08 \times 10^8$ self-attention pairs per layer and $3{,}766.0\ \mathrm{MiB}$ of KV cache.
- Downsampling $4\times$ to **$12.5\ \mathrm{Hz}$**: $T_a = 7{,}500$ tokens, slashing self-attention pairs **$15.6\times$** and KV cache down to $953.5\ \mathrm{MiB}$.
- Comparing against the spoken transcript (~$2.5\ \mathrm{tok/s}$): only about **$1{,}500$ text tokens**—even at $12.5\ \mathrm{Hz}$, audio stays $5\times$ longer than plain text!

The mission of a cross-modal projection adapter $g_{\mathrm{conn}}(\cdot)$ is to compress $\mathbf{H}_a \in \mathbb{R}^{B \times T' \times d_a}$ into compact LLM-space embeddings $\mathbf{Z}_a \in \mathbb{R}^{B \times T_a \times d_{\mathrm{llm}}}$ while keeping semantics and paralinguistics intact, making Paradigm-B autoregressive decoding tractable:

$$
P(\mathbf{y}_{\mathrm{txt}} \mid \mathbf{X}_{\mathrm{mel}}, \mathbf{p}) = \prod_{i=1}^{L_y} P_\theta\!\left(y_i \mid y_{<i},\; g_{\mathrm{conn}}\!\left(f_{\mathrm{enc}}(\mathbf{X}_{\mathrm{mel}})\right),\; \mathbf{E}(\mathbf{p})\right)
\tag{2-26}
$$

**Trace a single $10\ \mathrm{s}$ anchor clip (25 spoken characters/words, encoder output `(B, 500, d_a) @ 50 Hz`) across all five adapters**: the five industrial topologies around Eq. (2-26) form a direct engineering progression in which each design resolves the primary bottleneck of its predecessor.

![Figure 97: Matched-anchor comparison of tensor shapes and emitted token counts across five cross-modal adapters for the same 10 s 50 Hz utterance](../figures_en/fig97_concept_five_adapters.png)

**Three Steps to Read Figure 97** (lock onto the shared top anchor: `10 s speech (25 chars) → (B, 500, d_a) @ 50 Hz`):

1. **Columns 1–2 (fixed-clock $4\times$ compression $\to$ `125 tokens`)**: ① Frame-Stack MLP concatenates every $4$ adjacent frames and ② Strided Conv1D slides a smoothing kernel with stride $4$; both turn `500` frames into exactly **`125 tokens` ($12.5\ \mathrm{Hz}$)** in strict chronological order.
2. **Columns 3–4 (aggressive compression near word count $\to$ `~30 / ~25 tokens`)**: ③ Windowed Q-Former polls each local window with fixed queries to produce **`~30 tokens` (~$3\ \mathrm{Hz}$)**; ④ C-Former (CIF) skips silence like an integrating neuron and fires only on speech content, yielding **`~25 tokens`**—matching the clip's 25 spoken units!
3. **Column 5 (stepping outside the prefix $\to$ `0` added self-attention tokens)**: ⑤ Gated Cross-Attention never appends audio into the text self-attention sequence; text layers query external audio memory via interleaved cross-attention, keeping added self-attention tokens at **`0`**.

All five modules are implemented in pure NumPy inside `ssl_kmeans_projector.py`. Below we walk through each topology's formula and the wall that motivates the next one.

<a name="sec-2-4-1"></a>

### 2.4.1 Type 1: Frame-Stack MLP

**Starting point and simplest tensor operation**. To shorten `(B, 500, d_a)` by $r=4$ along the time axis, concatenate every four frames into a $4d_a$-dimensional vector, pad the last group with zeros if needed, and use a two-layer MLP with GELU to project to $d_{\mathrm{llm}}$. This example uses four frames. SLAM-ASR (`arXiv:2402.08846`) used five and ReLU. The next example also gives the stacking factor for Ultravox. LTU (`arXiv:2305.10790`) averages across frequency and downsamples in time by two. Audio Flamingo 3 (`arXiv:2507.08128`) uses stride-two pooling on audio features. We can write stacking and projection as

$$
\tilde{\mathbf{H}} = \operatorname{Reshape}\!\left(\mathbf{H}_a,\; \left[B,\; \lceil T'/r \rceil,\; r d_a\right]\right), \qquad
\mathbf{Z}_a = \sigma\!\left(\tilde{\mathbf{H}}\mathbf{W}_1 + \mathbf{b}_1\right)\mathbf{W}_2 + \mathbf{b}_2 \in \mathbb{R}^{B \times \lceil T'/r \rceil \times d_{\mathrm{llm}}}
\tag{2-27}
$$

Here $\mathbf{W}_1 \in \mathbb{R}^{(r d_a) \times d_{\mathrm{mid}}}$ and $\mathbf{W}_2 \in \mathbb{R}^{d_{\mathrm{mid}} \times d_{\mathrm{llm}}}$. Using a unified Whisper-large-v3 to 8B LLM anchor ($d_a = 1{,}280,\; d_{\mathrm{mid}} = d_{\mathrm{llm}} = 4{,}096$): $r = 4$ takes $\approx 21.0\mathrm{M}$ parameters in $\mathbf{W}_1$ and $5{,}120\times 4{,}096 + 4{,}096^2 \approx 37.7\mathrm{M}$ total; Ultravox sets $r = 8$ to drop directly to $6.25\ \mathrm{Hz}$, doubling $\mathbf{W}_1$ to $41.9\mathrm{M}$ ($\approx 58.7\mathrm{M}$ total). On our $10\ \mathrm{s}$ anchor, $r = 4$ yields $\lceil 500 / 4 \rceil = \mathbf{125\ \mathrm{tokens}}$ ($12.5\ \mathrm{Hz}$); in `E02-12`, input `(2, 100, 16)` reshapes to `(2, 25, 64)` and projects to `(2, 25, 24)`.

**Where should the projection enter?** Hard chunking splits a phone spanning frames 4 and 5. Later layers must combine the pieces. Even at fixed width, the injection layer matters. A [speech alignment study](https://arxiv.org/html/2612.14970v1) uses ridge regression to align audio with different layers of frozen language models. Hold the data and mapping method fixed, vary the layer and compare spoken QA. Validate the choice on the target backbone.

<a name="sec-2-4-2"></a>

### 2.4.2 Type 2: Strided Conv1D and Average-Pooling Downsampling (Strided Conv1D / AvgPool)

**Sharing boundary frames**. A kernel wider than the stride (e.g., $k=5,r=4$) makes adjacent windows overlap, which can reduce boundary artifacts. The downsampling factor alone cannot establish overlap. Qwen-Audio (`arXiv:2311.07919`) and Qwen2-Audio (`arXiv:2407.10759`) use stride-two pooling to reach $25\ \mathrm{Hz}$. Qwen3-Omni AuT and Voxtral Realtime both output $12.5\ \mathrm{Hz}$. Voxtral Realtime uses an MLP adapter for its final fourfold downsampling.

For input $\mathbf{H}_a \in \mathbb{R}^{B \times T' \times d_a}$, kernel width $k$, stride $r$, and weights $\mathbf{W}_{\mathrm{conv}} \in \mathbb{R}^{d_{\mathrm{llm}} \times d_a \times k}$, strided 1D convolution computes:

$$
\mathbf{Z}_a[b, t, o] = b_o + \sum_{c=1}^{d_a}\sum_{u=0}^{k-1} W_{\mathrm{conv}}[o, c, u]\, \mathbf{H}_a^{\mathrm{pad}}[b,\; r t + u,\; c], \qquad T_a = \left\lfloor \frac{T' + p_L + p_R - k}{r} \right\rfloor + 1
\tag{2-28}
$$

Under the unified anchor ($d_a = 1{,}280,\; d_{\mathrm{llm}} = 4{,}096$), a $k = 5$ kernel $\mathbf{W}_{\mathrm{conv}}$ holds $k d_a d_{\mathrm{llm}} = 5\times 1{,}280\times 4{,}096 \approx 26.2\mathrm{M}$ parameters. On our $10\ \mathrm{s}$ anchor ($T' = 500$), setting strictly causal left padding $p_L = k - 1 = 4$, $p_R = 0$, and $r = 4$ yields $T_a = \lfloor (500 + 4 + 0 - 5)/4 \rfloor + 1 = \mathbf{125\ \mathrm{tokens}}$ ($12.5\ \mathrm{Hz}$), and `E02-12` confirms exact **$0.0$** leakage across the first $11$ output steps when a $+10.0$ perturbation hits future frames.

**Finite sequences.** With kernel width $5$, step $124$ reads indices $492\text{–}496$, missing the last three of $500$ inputs. At end of stream, `flush_tail=True` pads $(1 - 500)\bmod 4 = 1$ zero on the right so step $125$ covers $496\text{–}500$, yielding $T_a = 126$ outputs. If the kernel is at least as wide as the stride, append $(1-T')\bmod r$ zeros. Across chunks, carry four frames of history and the global stride phase; independent calls reset both, so flush only after the last chunk.

**Long-context token inflation**: Although $12.5\ \mathrm{Hz}$ is streaming-friendly, a 10-minute recording still takes $7{,}500$ tokens—$5\times$ longer than text. Can we summarize each local stretch of audio into far fewer tokens?

<a name="sec-2-4-3"></a>

### 2.4.3 Type 3: Window-Level Q-Former Cross-Attention Resampling (Window Q-Former)

**Summarizing locally with a fixed checklist of questions**. Inspired by **BLIP-2** (`arXiv:2301.12597`) and **Flamingo** (`arXiv:2204.14198`), a query resampler trains $N_q$ learnable query vectors $\mathbf{Q}$—like a fixed shortlist of questions ("what was said here? what is the tone?")—that cross-attend over audio frames and return compact summaries. Sharing one global query set over arbitrarily long audio, however, dilutes attention and fails to generalize beyond training durations.

SALMONN (`arXiv:2310.13289`, §4.1) uses a window-level Q-Former with $W=17$ frames per window, reported as approximately $0.33\ \mathrm{s}$. At $50\ \mathrm{Hz}$ this gives $17/50=0.34\ \mathrm{s}$. In our example we pad the final partial window and split the features into $M_w = \lceil T' / W \rceil$ local windows $\mathbf{H}_a^{(w)} \in \mathbb{R}^{W \times d_a}$, run $N_q$-query cross-attention independently inside each window, and concatenate the results:

$$
\begin{aligned}
\mathbf{Z}_a^{(w)} &= \operatorname{Softmax}\!\left(\frac{\mathbf{Q}\left(\mathbf{H}_a^{(w)}\mathbf{W}_K\right)^\top}{\sqrt{d_q}}\right)\left(\mathbf{H}_a^{(w)}\mathbf{W}_V\right)\mathbf{W}_O \in \mathbb{R}^{N_q \times d_{\mathrm{llm}}}, \\
\mathbf{Z}_a &= \operatorname{Concat}_{w=1}^{M_w}\!\left(\mathbf{Z}_a^{(w)}\right) \in \mathbb{R}^{B \times (M_w N_q) \times d_{\mathrm{llm}}}
\end{aligned}
\tag{2-29}
$$

Here $\mathbf{W}_K, \mathbf{W}_V \in \mathbb{R}^{d_a \times d_q}$, $\mathbf{W}_O \in \mathbb{R}^{d_q \times d_{\mathrm{llm}}}$, and the per-window attention score matrix has shape $N_q \times W$ (at the unified anchor with $d_q = 768$, these three projections total $\approx 5.1\mathrm{M}$ parameters). When the final window is partial, padded zero positions must be masked out before Softmax—as implemented in `ssl_kmeans_projector.py`—so attention mass never leaks onto zero-padded tail frames.

On our $10\ \mathrm{s}$ ($500$-frame) anchor, $W = 17, N_q = 1$ yields $M_w = \lceil 500 / 17 \rceil = \mathbf{30\ \mathrm{tokens}}$ (effective rate $3.0\ \mathrm{Hz}$, matching Figure 97's middle column); in `E02-13`, $102$ frames compress $17\times$ into $6$ tokens.

**Timestamp blurring and silent-frame waste**: Window Q-Former pays two prices. First, multiple rapid syllables inside one $0.34\ \mathrm{s}$ window blur into a single query, losing fine timestamps. Second, even if a speaker falls silent for three seconds, its fixed clock still keeps emitting empty window tokens.

<a name="sec-2-4-4"></a>

### 2.4.4 Type 4: CIF / C-Former Content-Adaptive Soft Integration (Adaptive Variable Rate)

**Accumulating frame weights**. The speech interface in X-LLM draws on **Continuous Integrate-and-Fire (CIF)** from ASR (`arXiv:1905.11235`). In X-LLM (`arXiv:2305.04160`), the **C-Former** uses CIF to compress the speech sequence and a Transformer to model context. CIF predicts a weight $\alpha_t\in(0,1)$ for each frame. When silent frames have near-zero weights, the total grows slowly. In this example, reaching the threshold $\beta_{\mathrm{cif}}=1.0$ emits a fused vector. The target length counts transcript tokens, so a firing point need not mark a whole-word boundary.

Given $\mathbf{h}_t \in \mathbb{R}^{d_a}$, compute $\alpha_t = \sigma(\mathbf{w}_\alpha^\top \mathbf{h}_t + b_\alpha) \in (0, 1)$, initialize scalar accumulator $a = 0$ and vector accumulator $\mathbf{c} = \mathbf{0}$, and scan frame by frame:

$$
\begin{aligned}
&\text{if } a + \alpha_t < \beta_{\mathrm{cif}}: \quad a \leftarrow a + \alpha_t, \qquad \mathbf{c} \leftarrow \mathbf{c} + \alpha_t \mathbf{h}_t, \\
&\text{if } a + \alpha_t \ge \beta_{\mathrm{cif}}: \quad \alpha_{t,1} = \beta_{\mathrm{cif}} - a, \quad \alpha_{t,2} = \alpha_t - \alpha_{t,1}, \\
&\qquad\qquad\qquad\quad \mathbf{z}_j = \frac{1}{\beta_{\mathrm{cif}}}\left(\mathbf{c} + \alpha_{t,1}\mathbf{h}_t\right)\mathbf{W}_p, \quad
a \leftarrow \alpha_{t,2}, \quad \mathbf{c} \leftarrow \alpha_{t,2}\mathbf{h}_t
\end{aligned}
\tag{2-30}
$$

Here the output projection is $\mathbf{W}_p \in \mathbb{R}^{d_a \times d_{\mathrm{llm}}}$ ($\approx 5.2\mathrm{M}$ parameters at the unified anchor). Each firing consumes exactly $\beta_{\mathrm{cif}}$ of weight and normalizes by $\beta_{\mathrm{cif}}$ to keep the emitted vector a convex combination of input frames, splitting boundary frames cleanly as $(\alpha_{t,1}, \alpha_{t,2})$. When $\beta_{\mathrm{cif}} < 1.0$, a single large $\alpha_t$ can trigger multiple firings, so implementations use a `while` loop (`ssl_kmeans_projector.py`) to preserve the convex hull and the exact **weight conservation theorem**:

$$
\tilde{L}\,\beta_{\mathrm{cif}} + a_{\mathrm{rem}} = \sum_{t=1}^{T'} \alpha_t, \qquad \tilde{L} = \left\lfloor \frac{1}{\beta_{\mathrm{cif}}}\sum_{t=1}^{T'} \alpha_t \right\rfloor
\tag{2-31}
$$

During training, a quantity loss $\mathcal{L}_{\mathrm{qua}} = \left|\sum_{t=1}^{T'} \alpha_t - L_{\mathrm{target}}\right|$ aligns total weight with ground-truth transcript length, so on our $10\ \mathrm{s}$, 25-unit anchor clip it skips pauses and emits **`~25 tokens`** (Figure 97, column 4).

**Tiny 6-frame walkthrough**: let weights be leading silence `0.10`, syllable 1 `(0.45, 0.65)`, brief pause `0.10`, and syllable 2 `(0.55, 0.50)` with $\beta_{\mathrm{cif}} = 1.0$:

- $t = 0 \to 1$: $a$ climbs from $0.10$ to $0.55 < 1$ (integrating smoothly across onset);
- $t = 2$: $0.55 + 0.65 = 1.20 \ge 1$, **first firing at $t = 2$** (split $0.45 / 0.20$, carry $a \leftarrow 0.20$);
- $t = 3 \to 4$: $a$ steps $0.30 \to 0.85 < 1$ (bridging the mid-utterance pause);
- $t = 5$: $0.85 + 0.50 = 1.35 \ge 1$, **second firing at $t = 5$**, leaving tail remainder $a_{\mathrm{rem}} = 0.35$.

Conservation check: total weight $2.35 = 2 \times 1.0 + 0.35$, error exact $0.0$ (Exercise `E02-14` further verifies this law on a longer 10-frame dual-pause trajectory). CIF's practical vulnerability is **missing target-length supervision at inference**: in strong noise or long pauses, tiny positive biases in $\alpha_t$ eventually integrate past $1.0$ and emit hallucinated "ghost tokens."

<a name="sec-2-4-5"></a>

### 2.4.5 Type 5: Gated Cross-Attention (`XATTN-Dense`)

**Escaping quadratic prefix blow-up**. All four preceding adapters prepend audio into the LLM's self-attention sequence. For multi-minute recordings, can we **keep audio out of backbone self-attention altogether**?

Audio Flamingo 1 (`arXiv:2402.01831`) and Audio Flamingo 2 (`arXiv:2503.03983`) follow Flamingo by holding audio features $\mathbf{Z}_a \in \mathbb{R}^{B \times T_a \times d_{\mathrm{llm}}}$ outside self-attention and injecting them into text hidden states $\mathbf{X}_{\mathrm{txt}}^{(l)}$ at interleaved layers via $\tanh(\gamma_l)$-gated cross-attention:

$$
\mathbf{Y}_{\mathrm{txt}}^{(l)} = \mathbf{X}_{\mathrm{txt}}^{(l)} + \tanh(\gamma_l)\,\operatorname{Softmax}\!\left(\frac{\left(\mathbf{X}_{\mathrm{txt}}^{(l)}\mathbf{W}_Q\right)\left(\mathbf{Z}_a\mathbf{W}_K\right)^\top}{\sqrt{d_k}}\right)\left(\mathbf{Z}_a\mathbf{W}_V\right)\mathbf{W}_O
\tag{2-32}
$$

Here $\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V \in \mathbb{R}^{d_{\mathrm{llm}} \times d_k}$ and $\mathbf{W}_O \in \mathbb{R}^{d_k \times d_{\mathrm{llm}}}$ ($\approx 67.1\mathrm{M}$ parameters per cross-attention layer at $d_k = d_{\mathrm{llm}} = 4{,}096$). **Zero-initialization safeguard**: Setting $\gamma_l = 0$ at step $0$ yields $\tanh(0) = 0$, so Eq. (2-32) collapses to the exact identity $\mathbf{Y}_{\mathrm{txt}}^{(l)} \equiv \mathbf{X}_{\mathrm{txt}}^{(l)}$ (`E02-15` measures exact $0.0$ drift), preventing random audio gradients from disrupting a frozen LLM at cold start.

Compare total attention pairs for prefix concatenation versus gated cross-attention:

$$
C_{\mathrm{prefix}} = (L_{\mathrm{txt}} + T_a)^2, \qquad
C_{\mathrm{xattn}} = L_{\mathrm{txt}}^2 + L_{\mathrm{txt}}\, T_a
\tag{2-33}
$$

Under prefix concatenation, compressing a $50\ \mathrm{Hz}$ sequence by $r\times$ reduces self-attention KV cache roughly by $r\times$ and quadratic compute by $r^2$:

$$
\frac{\mathrm{KV}_{\mathrm{raw}}}{\mathrm{KV}_{r}} = \frac{T' + L_{\mathrm{txt}}}{T'/r + L_{\mathrm{txt}}} \xrightarrow{T' \gg L_{\mathrm{txt}}} r, \qquad
\frac{C_{\mathrm{raw}}}{C_{r}} \xrightarrow{T' \gg L_{\mathrm{txt}}} r^2
\tag{2-34}
$$

Under gated cross-attention, backbone self-attention KV cache is **completely independent of audio duration $T_a$** ($0$ added self-attention tokens), staying fixed at $16.0\ \mathrm{MiB}$. Memory budgets must still account for the **external audio KV cache**: interleaved cross-attention layers cache static audio keys and values once during prefill—with $L_{\mathrm{xattn}} = 8$ of $32$ layers, $7{,}500$ audio frames still occupy $\frac{8}{32} \times 937.5 = 234.4\ \mathrm{MiB}$. The table below summarizes `E02-16`'s **10-minute audio ($600\ \mathrm{s}$, $L_{\mathrm{txt}} = 128$)** full ledger:

| Adapter (10-min audio, 50 Hz encoder) | Audio Tokens / Rate | Attention Pairs | Compute Cut vs. 50 Hz | Self-Attn KV (MiB) |
|---|---|---|---|---|
| Uncompressed raw 50 Hz prefix | $30{,}000$ ($50.0\ \mathrm{Hz}$) | $9.08 \times 10^8$ | $1.0\times$ | $3{,}766.0$ |
| **1. Frame-Stack MLP ($r=4$)** | $7{,}500$ ($12.5\ \mathrm{Hz}$) | $5.82 \times 10^7$ | $15.6\times$ | $953.5$ |
| **1b. Frame-Stack MLP ($r=8$)** | $3{,}750$ ($6.25\ \mathrm{Hz}$) | $1.50 \times 10^7$ | $60.4\times$ | $484.8$ |
| **2. Strided Conv1D ($s=4$)** | $7{,}500$ ($12.5\ \mathrm{Hz}$) | $5.82 \times 10^7$ | $15.6\times$ | $953.5$ |
| **3. Window Q-Former ($W=17$)** | $1{,}765$ ($2.94\ \mathrm{Hz}$) | $3.58 \times 10^6$ | $253.3\times$ | $236.6$ |
| **4. CIF / C-Former (adaptive)** | $2{,}100$ ($\sim 3.5\ \mathrm{Hz}$) | $4.96 \times 10^6$ | $182.9\times$ | $278.5$ |
| **5. Gated XATTN (12.5 Hz external)** | $7{,}500$ (0 prefix tokens) | **$9.76 \times 10^5$** | **$929.7\times$** | **$16.0$** |

![Figure 12: Per-minute audio token counts and quadratic self-attention FLOPs savings relative to raw 50 Hz outputs across seven prefix projector setups](../figures_en/fig12_ch02_projector_compression.png)

**Three Steps to Read Figure 12** (focused on the **per-minute `60 s`** budget of prefix-injected projectors):

1. **Read panel (a) per-minute tokens (`tokens / 60 s`, further left is more compact)**: Raw $50\ \mathrm{Hz}$ Whisper emits `3,000 tok/min`; mainstream $12.5\ \mathrm{Hz}$ designs (AuT / Voxtral) drop to `750 tok/min`; MiniCPM-o 4.5 ($10\ \mathrm{Hz}$) and Ultravox ($6.25\ \mathrm{Hz}$) reach `600` and `375 tok/min`; adaptive CIF and Window Q-Former compress all the way to `192` and `180 tok/min`.
2. **Read panel (b) log-scale FLOPs savings (further right saves more compute)**: Because self-attention scales quadratically (Eq. 2-34), $4\times$ compression ($12.5\ \mathrm{Hz}$) yields **`16.0×`** savings, $8\times$ ($6.25\ \mathrm{Hz}$) yields **`64.0×`**, and Window Q-Former ($3.0\ \mathrm{Hz}$) hits **`277.8×`**. The small rate offset from the 10-minute table comes from different scopes: Figure 12 plots pure-audio 60 s rates ($L_{\mathrm{txt}} = 0$, rounded `3.0 Hz` Q-Former and `3.2 Hz` CIF), whereas the table uses exact $\lceil 30{,}000 / 17 \rceil = 1{,}765$ (`2.94 Hz`), `3.5 Hz` CIF, and $L_{\mathrm{txt}} = 128$ (`253.3×` vs. `277.8×`).
3. **Compare with external cross-attention and the industry reversal**: The table shows gated cross-attention locks 10-minute self-attention KV at `16.0 MiB` (`929.7×` compute cut). Yet NVIDIA retired cross-attention in **Audio Flamingo 3** (`arXiv:2507.08128`) and returned to a plain **MLP projector**—because external audio cannot join multi-hop interleaved text-vision-audio reasoning or streaming dialogue across every LLM layer (Chapter 7).

![Figure 13: Native backbone frame rates versus final LLM interface rates across major speech and general-audio encoders](../figures_en/fig13_ch02_audio_encoder_rates.png)

**Three Steps to Read Figure 13**:

1. **Separate gray bars from blue bars**: Gray bars show each encoder's native backbone frame rate; blue bars show the final projected token rate entering the LLM. Most classic backbones (Whisper, HuBERT, Voxtral, MiniCPM-o 4.5, Ultravox) still have gray bars at **`50 Hz`**, relying on downstream adapters to shrink the sequence.
2. **Spot the green "$12.5\ \mathrm{Hz}$ streaming omni sweet spot"**: Whether via native $8\times$ front-end convolutions (Qwen3-Omni AuT, Phi-4-Multimodal, FastConformer / Parakeet) or a $50\ \mathrm{Hz}$ causal attention trunk plus $4\times$ frame-stacking MLP (Voxtral Realtime), blue interface bars converge cleanly on **`12.5 Hz` ($80\ \mathrm{ms}$/frame)**.
3. **Note the extremes**: Staying at $25\text{–}50\ \mathrm{Hz}$ preserves fine acoustic detail at steep KV cost; pushing down to `6.25 Hz` (Ultravox and Qwen3.5-Omni) maximizes context length at the price of a $160\ \mathrm{ms}$ frame-buffering hop.

> **Omni Vision-Audio Bridge: Joining Audio Encoders with Vision Encoders (SigLIP 2 / Qwen-ViT)**. In full omni-modal LLMs, these $12.5\text{–}25\ \mathrm{Hz}$ audio encoders run side by side with dynamic-resolution vision encoders—**Qwen-ViT** in Qwen2.5-Omni (`arXiv:2503.20215`), and the Qwen3-VL vision encoder initialized from **SigLIP 2** (`SigLIP2-So400m`, originally about `400M`, `arXiv:2502.14786`) in **Qwen3-Omni** (`arXiv:2509.17765`, Chapter 6 Figure 102). Qwen3-Omni reports about `543M` parameters for its vision encoder. MiniCPM-o 4.5 uses a SigLIP ViT. Gemma 4 configurations vary, with no separate vision encoder in the 12B model. Token densities differ dramatically: spoken text runs at ~$2.5\text{–}4\ \mathrm{tok/s}$, low-rate audio at $12.5\text{–}25\ \mathrm{tok/s}$, and $2\ \mathrm{fps}$ spatially merged video at $130\text{–}500\ \mathrm{tok/s}$. Chapter 6 §6.3 derives 3D TMRoPE alignment, and Chapter 11 §11.4 covers multimodal gradient balancing.

<a id="omni-mini-1b"></a>

> **🔧 Omni-Mini Zero-GPU Station 1b / 9 (Day 3 · Acoustic Receptive Field & Projector Downsampling)**
> Building on [Station 1a](00_math-foundations.md#omni-mini-1a), audit empty Mel-filterbank traps, multi-layer 1D convolution waveform spans, and frame-stacking adapters that compress `100 Hz / 50 Hz` features to LLM-friendly rates.
>
> - **Verify reference oracle**: `python3 -m codes.chapters.ch02.chapter02_experiments --exercise E02-05`
> - **Zero-leakage student workspace**: Complete `todo_e02_01_empty_mel_bands` and `todo_e02_05_conv_rf_and_waveform_span` in `codes/chapters/ch02/student/stubs.py`, then check with `--mode student --check-student`.
> - **Next stop**: Continuous features feed comprehension; head to [Chapter 3 · Station 2](03_neural-codecs-tokenizers.md#omni-mini-2) to quantize audio into discrete RVQ tokens.

---

<a name="sec-2-5"></a>

## 2.5 Failure Boundaries, Encoder Selection, and 16 Exercises (E02-01 to E02-16)

<a name="sec-2-5-1"></a>

### 2.5.1 Master Ledger of One-Sentence Falsifiable Failure Boundaries

Before promoting any front-end or adapter from this chapter to production, audit it against these seven falsifiable checks:

1. **Mel scale and normalization mismatch**: Mixing HTK unit-peak and Slaney area-normalized features across training and inference shifts the white-noise high-to-low ratio by $6.5\times$ ($+8.1\ \mathrm{dB}$), degrading accuracy measurably without altering weights.
2. **Ultra-low Mel channel collapse**: Dropping below $8$ Mel bands raises log-spectral distance by more than $+21\ \mathrm{dB}$ versus $40$ bands, blurring adjacent formants and harmonics beyond what any linear pseudoinverse can recover.
3. **Pseudo-causal streaming lookahead leak**: Leaving even one centered convolution or intra-block bidirectional attention layer inside a purportedly streaming encoder or adapter creates measurable non-zero drift in current/past outputs when future inputs are perturbed.
4. **Speech-only encoder out-of-domain limits**: Running speech-only Whisper or HuBERT encoders alone on polyphonic music or complex ambient soundscapes hits a structural ceiling—even though `Whisper-AT` (`arXiv:2307.03183`) showed Whisper's frozen encoder keeps ambient cues, 1D framing and ASR top bottlenecks still require pairing with 2D general-audio or music encoders.
5. **Using only the final SSL layer**. In the simulation in Figure 11, phoneme purity peaks at layer 8 and declines by layer 12. Checking only the last layer can miss better intermediate representations for content clustering or semantic distillation.
6. **Temporal blurring in high-compression window adapters**: Setting a Window Q-Former span above $0.3\ \mathrm{s}$ with one query per window irreversibly blends onset/offset timestamps of rapid events, ruling out word timestamps or millisecond barge-in.
7. **CIF inference length-scaling mismatch**: Running unconstrained CIF on noisy audio or long silences lets tiny positive biases in $\alpha_t$ accumulate past $\beta_{\mathrm{cif}}$, firing hallucinated ghost tokens.

<a name="sec-2-5-2"></a>

### 2.5.2 Engineering Selection Matrix: Pairing Encoders and Adapters Across Scenarios

Combining the math and cost ledgers from §§2.1–2.4, the matrix below provides recommended starting pairings for five representative workloads (quantitative benchmarks and evaluation protocols reside in Chapter 15):

| Target Application | Recommended Front-End & Encoder | Recommended Adapter | Target Rate | Key Trade-Offs & Cross-Chapter Links |
|---|---|---|---|---|
| **High-accuracy multilingual ASR & LLM-ASR** | Whisper-v3-turbo / SenseVoice / FastConformer | Frame-Stack MLP ($r=4$ or $r=5$) or LFR | 10–16.7 Hz | Frame-aligned, simple and stable training; decoding & post-ASR in Chapter 4 |
| **General audio understanding (speech + music + SFX)** | Qwen3-Omni AuT or Whisper + BEATs / EAT dual-path | Lightweight MLP / Strided Conv (or Window Q-Former for long clips) | 3–12.5 Hz | 2D spectrogram patches close polyphonic ambient blind spots; reasoning in Chapter 7 |
| **Low-latency streaming ASR & full-duplex voice** | Voxtral Realtime causal encoder / causal FastConformer | `4×` Frame-Stack MLP (`1280×4→3072`) / causal Strided Conv | 12.5 Hz (80 ms) | Timestamp a stack at its final frame to avoid lookahead. See Chapters 9–10 for duplex scheduling. |
| **Ultra-long audio QA (10 min to multi-hour)** | AuT dynamic window / sliding CLAP / chunked Whisper | High-ratio MLP ($r=8$) / Window Q-Former / XATTN-Dense | 2.9–6.25 Hz | Controls KV cache and quadratic attention blow-up; serving optimizations in Chapter 14 |
| **Semantic teacher for discrete audio codecs** | Frozen WavLM, w2v-BERT 2.0 or SenseVoice | Layer-weighted fusion or a single layer | 25–50 Hz | Compare layers on held-out data for the target task. See Chapter 3 for distillation |

<a name="sec-2-5-3"></a>

### 2.5.3 Sixteen Zero-GPU Hands-On Exercises (`E02-01` to `E02-16`)

Run these commands from the repository root to reproduce all 16 deterministic experiments on a laptop CPU in ~0.2 s (all kernels live in `codes/chapters/ch02/core/`):

```bash
.venv/bin/python -m codes.chapters.ch02.chapter02_experiments --lang en
.venv/bin/python -m codes.chapters.ch02.examples.generate_ch02_audio --check
```

The $16$ exercises below follow a **4-tier progressive roadmap**. Try working each problem on paper for $2$ minutes before opening the intuition hint and reference answer:

| Exercise Tier | Exercise IDs | Core Training Focus | Suggested Approach |
|---|---|---|---|
| **Tier 1 · Time-Frequency Front-End Basics** | [E02-01](#e02-01)–[E02-04](#e02-04) | HTK/Slaney tilt, STFT WOLA, DCT-II decorrelation & physical probes | Hand math + CPU verification |
| **Tier 2 · Convolutions & Streaming Causality** | [E02-05](#e02-05)–[E02-08](#e02-08) | Stride recurrence, waveform RF, causal vs. centered spans & naive averaging | Layer-by-layer hand recurrence |
| **Tier 3 · Self-Supervised Representations** | [E02-09](#e02-09)–[E02-11](#e02-11) | $k$-means++ inertia, InfoNCE orthogonal red line & inverted-U layer purity | Derivation + zero-GPU probe |
| **Tier 4 · Adapters & Compute Ledgers** | [E02-12](#e02-12)–[E02-16](#e02-16) | Causal leak unit test, Window Q-Former, CIF conservation, zero gate & 10-min KV | End-to-end system accounting |

<a id="e02-01"></a>

#### E02-01: 128-Band HTK/Slaney Mel Empty-Filter Trap (`N_fft=256/400/512`) and `N_fft=1024` Rescue

**Problem** (hand math + zero-GPU check): Modern audio foundations (Audio-MAE, Whisper v3, Qwen3-Omni AuT) expand Mel resolution to $B_{\mathrm{mel}} = 128$ bands over $[0, 8{,}000]\ \mathrm{Hz}$ at $f_s = 16\ \mathrm{kHz}$. Use Eqs. `(2-2)`–`(2-4)` for the following calculations.

1. Find the **full base width** $W_0 = f_2 - f_0$ of the 0th triangular filter $(f_0, f_2)$ under both the all-log HTK scale and the piecewise-linear Slaney scale.
2. Across $N_{\mathrm{fft}} \in \{256, 400, 512\}$ ($\Delta f \in \{62.5,\; 40.0,\; 31.25\}\ \mathrm{Hz}$), how many **all-zero empty triangular filters** appear in HTK vs. Slaney, and why does `N_fft=400` leave 4 empty bands in HTK vs. 0 in Slaney while a $16\ \mathrm{ms}$ window (`N_fft=256`) leaves 13 empty bands even in Slaney?
3. After zero-padding to $N_{\mathrm{fft}} = 1{,}024$, what do the empty-filter counts and flat white-noise top-quarter to bottom-quarter ratios (Slaney vs. HTK) become?

<details>
<summary>💡 Hint</summary>

1. Band $b$ is nonempty exactly when an integer bin $k$ satisfies $f_b<k\Delta f<f_{b+2}$. A base wider than the spacing suffices. Narrower triangles depend on position. On a 40 Hz grid, (39, 41) Hz still contains 40 Hz, while (0, 40) Hz hits the grid only at its endpoints.
2. At $8{,}000\ \mathrm{Hz}$, HTK reaches $2840.0237\ \mathrm{mel}$ ($\Delta m \approx 22.0157\ \mathrm{mel}$, $f_1 \approx 13.81\ \mathrm{Hz}$, $f_2 \approx 27.89\ \mathrm{Hz}$), whereas Slaney's sub-$1\ \mathrm{kHz}$ linear floor maintains a wider step of $\approx 23.3828\ \mathrm{Hz}$.

</details>

<details>
<summary>🔑 Key Step</summary>

- **(1) 128-Mel first-triangle full base width**: HTK's first step is $13.8088\ \mathrm{Hz}$ with full base width $W_{\mathrm{HTK},0} = \mathbf{27.8901\ \mathrm{Hz}}$; Slaney's linear floor has step $23.3828\ \mathrm{Hz}$ and full base width $W_{\mathrm{Slaney},0} = 2 \times 23.3828 = \mathbf{46.7655\ \mathrm{Hz}}$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **(2) Count each open interval.** For `N_fft = 256 / 400 / 512 / 1024` the empty counts are **14 / 4 / 1 / 0** for HTK and **13 / 0 / 0 / 0** for Slaney. At 400 points the first HTK base ends at 27.89 Hz, before the first positive bin at 40 Hz. Even the narrowest Slaney base spans 46.77 Hz.
- **(3) `N_fft = 1024` zero-padding rescue**: $\Delta f_{1024} = \mathbf{15.625\ \mathrm{Hz}} < 27.8901\ \mathrm{Hz}$, eliminating empty filters across both scales (**$0$**); under flat white noise, Slaney's top-quarter to bottom-quarter ratio stays flat at **$1.001\times$** versus **$6.525\times$** for unnormalized HTK.

</details>

<a id="e02-02"></a>

#### E02-02: STFT Hann WOLA Perfect Reconstruction and Frequency Resolution Grid

**Problem** (hand math + zero-GPU check): Generate an $80$-frame voiced vowel trajectory at $f_s = 16\ \mathrm{kHz}$ of length $N = 400 + 79 \times 160 = 13{,}040$ samples (~$0.815\ \mathrm{s}$), and apply real STFT ($N_{\mathrm{fft}} = 400$, hop $H = 160$, periodic Hann window) plus weighted overlap-add inversion. Find the complex spectrogram shape, maximum absolute error inside $[400, N-400)$, and frequency bin spacing $\Delta f$ for $N_{\mathrm{fft}} \in \{256, 512, 1024\}$.

<details>
<summary>💡 Hint</summary>

1. A real signal's DFT is conjugate-symmetric, keeping $N_{\mathrm{fft}}/2 + 1$ non-negative frequency bins spaced by $\Delta f = f_s / N_{\mathrm{fft}}$.
2. **Common pitfall**: Do not write $N_{\mathrm{bins}} = N_{\mathrm{fft}}/2 = 200$—that drops either $0\ \mathrm{Hz}$ DC or Nyquist. Also inspect only the interior WOLA-normalized steady-state interval, excluding the $400$-sample edges.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Shape and WOLA precision**: Non-negative bins equal $400/2 + 1 = 201$ across $80$ frames, giving shape **$201 \times 80$**; inside the WOLA-normalized interior, maximum absolute reconstruction error is **$3.33 \times 10^{-16}$** (double-precision machine zero).

</details>

<details>
<summary>✅ Final Answer</summary>

- **Frequency grid**: $\Delta f$ equals **$62.50\ \mathrm{Hz}$** ($256$), **$31.25\ \mathrm{Hz}$** ($512$), and **$15.625\ \mathrm{Hz}$** ($1024$, printed as $15.62\ \mathrm{Hz}$).

</details>

<a id="e02-03"></a>

#### E02-03: Orthonormal Type-II DCT and 39D MFCC Covariance Decorrelation

**Problem** (zero-GPU code experiment): From `E02-02`'s $80$-frame $16\ \mathrm{kHz}$ signal, extract a $40$-band log-Mel spectrogram ($N_{\mathrm{fft}} = 400, H = 160$), build the $40 \times 40$ orthonormal DCT-II matrix $\mathbf{C}$ via Eq. (2-6), and stack $13$ static cepstra plus $\Delta$ and $\Delta^2$ ($W_\Delta = 2$, Eq. 2-7) into 39D MFCCs. Verify $\|\mathbf{C}\mathbf{C}^\top - \mathbf{I}_{40}\|_\infty$, the 39D shape, and the shift in off-diagonal covariance ratio from Eq. (2-8).

<details>
<summary>💡 Hint</summary>

1. Run `chapter02_experiments` to inspect $\rho_{\mathrm{off}}(\mathbf{\Sigma})$ before and after orthogonal rotation.
2. **Common pitfall**: Row $c = 0$ of DCT-II scales by $\sqrt{1/B_{\mathrm{mel}}}$, whereas rows $c \ge 1$ scale by $\sqrt{2/B_{\mathrm{mel}}}$; forgetting that distinction breaks orthonormality.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Orthonormality and shape**: The $40 \times 40$ DCT-II basis achieves $\max|\mathbf{C}\mathbf{C}^\top - \mathbf{I}_{40}| = \mathbf{5.06 \times 10^{-15}}$; concatenating static, delta, and delta-delta produces a **$39 \times 80$** feature matrix.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Decorrelation gain**: The off-diagonal covariance ratio drops from **$0.9225$** on raw log-Mel down to **$0.7821$** after DCT-II rotation while strictly conserving Frobenius norm.

</details>

<a id="e02-04"></a>

#### E02-04: Frame Energy, Autocorrelation Pitch Tracking, and 40/8-Band Mel Inversion

**Problem** (zero-GPU code experiment): On the $0.815\ \mathrm{s}$, $16\ \mathrm{kHz}$ four-vowel voiced signal (true $f_0(t) = 150 + 25\sin(2\pi \cdot 1.2 t)\ \mathrm{Hz}$), run three probes: (1) mean frame RMS energy in $\mathrm{dB}$ ($N_{\mathrm{win}} = 400, H = 160$, Eq. 2-9);

(2) voiced ratio and $f_0$ MAE via normalized autocorrelation with parabolic refinement ($N_{\mathrm{win}} = 512, H = 160$, Eq. 2-10); (3) log-spectral distance ($\mathrm{LSD}$, Eq. 2-11) after damped pseudoinverse plus $16$-step Griffin-Lim inversion at $40$ vs. $8$ Mel bands.

<details>
<summary>💡 Hint</summary>

1. Pitch sweeps $125\text{–}175\ \mathrm{Hz}$, corresponding to lags $m \in [91, 128]$ samples at $16\ \mathrm{kHz}$; pick the **earliest local peak** satisfying $r_\ell[m] \ge 0.92\max r_\ell$ to reduce the risk of octave halving.
2. **Common pitfall**: Pad silent frames on both sides of the magnitude spectrogram before Griffin-Lim and crop back afterward, preventing near-zero Hann boundary weights from blowing up.

</details>

<details>
<summary>🔑 Key Step</summary>

- **(1) Energy and pitch**: Mean frame RMS energy is **$-12.56\ \mathrm{dB}$**; voiced ratio is **$1.0$** ($100\%$), and parabolic refinement cuts $f_0$ MAE to **$0.092\ \mathrm{Hz}$**.

</details>

<details>
<summary>✅ Final Answer</summary>

- **(2) Mel inversion distortion**: 40-band inversion gives $\mathrm{LSD} = \mathbf{26.428\ \mathrm{dB}}$, whereas 8-band compression degrades $\mathrm{LSD}$ to **$47.777\ \mathrm{dB}$** ($+21.35\ \mathrm{dB}$ worse).

</details>

<a id="e02-05"></a>

#### E02-05: Qwen3.5-Omni AuT 4-Stage 2D Mel Convolution $16\times$ Stride and Waveform Receptive Field

**Problem** (hand math + check): Ultra-low-rate auditory front-ends (such as the $6.25\ \mathrm{Hz}$ tier of Qwen3.5-Omni AuT) stack **four centered 2D convolutions `Conv2D(k=(3,3), s=(2,2), d=(1,1))`** atop a $100\ \mathrm{Hz}$ Mel spectrogram ($16\ \mathrm{kHz}$ PCM, STFT window $N_{\mathrm{win}} = 400$ samples / $25\ \mathrm{ms}$, hop $H = 160$ samples / $10\ \mathrm{ms}$). Using Eqs. `(2-12)`, `(2-13)`, `(2-16)`, and `(2-17)`, calculate: (1) the 4-stage cumulative temporal stride $S_4$, output token rate, and hop in milliseconds; (2) the 2D Mel receptive field $(R_{4,t}, R_{4,f})$; and (3) the raw $16\ \mathrm{kHz}$ waveform receptive field $R_{\mathrm{wav}}$ in samples and milliseconds, plus the inter-token overlap duration.

<details>
<summary>💡 Hint</summary>

1. Across four $(k=3, s=2, d=1)$ stages, prefix cumulative strides are $S_0=1, S_1=2, S_2=4, S_3=8$, reaching $S_4 = 16$.
2. **Common pitfall**: When mapping $R_{\mathrm{mel}}$ back to waveform samples, always apply Eq. `(2-17)` $R_{\mathrm{wav}} = N_{\mathrm{win}} + (R_{\mathrm{mel}} - 1) H$ rather than $R_{\mathrm{mel}} \times H$, which undercounts the initial window overhang $N_{\mathrm{win}} - H = 240$ samples ($15\ \mathrm{ms}$)!

</details>

<details>
<summary>🔑 Key Step</summary>

- **(1) Cumulative stride and token rate**: $S_4 = 2^4 = \mathbf{16}$ Mel frames, giving output rate $100\ \mathrm{Hz} / 16 = \mathbf{6.25\ \mathrm{Hz}}$ and hop $16 \times 10 = \mathbf{160.0\ \mathrm{ms}}$ ($2{,}560$ samples).

</details>

<details>
<summary>✅ Final Answer</summary>

- **(2) 2D Mel receptive field**: Time and frequency recurrences are symmetric: $R_{4,t} = R_{4,f} = 1 + 2 \times (1 + 2 + 4 + 8) = \mathbf{31}$ ($31$ Mel frames $\times 31$ Mel bands).
- **(3) Raw waveform RF and overlap**: Substituting into Eq. `(2-17)` gives $R_{\mathrm{wav}} = 400 + (31 - 1) \times 160 = \mathbf{5{,}200}$ samples ($5{,}200 / 16 = \mathbf{325.0\ \mathrm{ms}}$), with inter-token waveform overlap $325.0 - 160.0 = \mathbf{165.0\ \mathrm{ms}}$.

</details>

<a id="e02-06"></a>

#### E02-06: Whisper Encoder vs. SenseVoice LFR Frame Rates and Waveform Fields

**Problem** (hand math + check): Both encoders ingest $100\ \mathrm{Hz}$, 80-band Mel/Fbank features ($N_{\mathrm{win}} = 400$ / $25\ \mathrm{ms}$, $H = 160$ / $10\ \mathrm{ms}$ at $16\ \mathrm{kHz}$). Whisper uses two centered convolutions `[(3, 1, 1), (3, 2, 1)]`; SenseVoice uses Low Frame Rate stacking ($m = 7, n = 6$). Using Eqs. (2-12), (2-13), and (2-17), compute both output rates, hops, waveform receptive fields, and the stacked LFR channel width.

<details>
<summary>💡 Hint</summary>

1. Compute $R_{\mathrm{mel}}$ in Mel frames first, then convert to raw waveform samples with Eq. (2-17): $R_{\mathrm{wav}} = N_{\mathrm{win}} + (R_{\mathrm{mel}} - 1)H$.
2. **Common pitfall**: Never multiply $R_{\mathrm{mel}}$ directly by $H = 160$—the first frame spans $N_{\mathrm{win}} = 400$, not $160$, so multiplying directly undercounts by $240$ samples ($15\ \mathrm{ms}$).

</details>

<details>
<summary>🔑 Key Step</summary>

- **Whisper Encoder**: Stride $2 \Rightarrow \mathbf{50.0\ \mathrm{Hz}}$ ($20.0\ \mathrm{ms}$); $R_{\mathrm{mel}} = 1 + 2\cdot 1 + 2\cdot 1 = 5$ frames, waveform RF $= 400 + 4\times 160 = \mathbf{1{,}040}$ samples (**$65.0\ \mathrm{ms}$**).

</details>

<details>
<summary>✅ Final Answer</summary>

- **SenseVoice LFR**: Stride $6 \Rightarrow \mathbf{16.67\ \mathrm{Hz}}$ ($60.0\ \mathrm{ms}$); $R_{\mathrm{mel}} = 7$ frames, waveform RF $= 400 + 6\times 160 = \mathbf{1{,}360}$ samples (**$85.0\ \mathrm{ms}$**); stacked channel width $7 \times 80 = \mathbf{560}$.

</details>

<a id="e02-07"></a>

#### E02-07: Qwen3-Omni AuT 2D Downsampling vs. Voxtral Realtime Strict Causality

**Problem** (hand math + check): Both systems ingest $100\ \mathrm{Hz}$ Mel spectrograms ($N_{\mathrm{win}} = 400, H = 160, f_s = 16\ \mathrm{kHz}$) and feed the LLM at $12.5\ \mathrm{Hz}$. AuT uses three centered Conv2D layers with kernel $(3, 3)$, stride $(2, 2)$, dilation $(1, 1)$; Voxtral Realtime (`arXiv:2602.11298`) runs a 2-layer strictly causal conv stem `[(3, 1, 1), (3, 2, 1)]` to $50\ \mathrm{Hz}$, 32 layers of `750`-frame ($15.0\ \mathrm{s}$) causal sliding-window self-attention, and an exit `4×` frame-stacking MLP (`1280×4 → 3072`) to $12.5\ \mathrm{Hz}$. Using Eqs. (2-15)–(2-18), find AuT's 2D Mel and waveform spans, plus Voxtral Realtime's stem local waveform RF, conv lookahead, and final interface hop.

<details>
<summary>💡 Hint</summary>

1. Do not splice the exit `4×` frame-stacking MLP across 32 layers of $15.0\ \mathrm{s}$ causal attention into the entry conv recurrence—evaluate pure conv RF strictly on the 2-layer entry stem `[(3, 1, 1), (3, 2, 1)]`.
2. **Common pitfall**: Although Voxtral Realtime has zero conv and attention lookahead ($L_{\mathrm{la}} = 0$), its exit `4×` frame-stacking to $12.5\ \mathrm{Hz}$ still carries an $80\ \mathrm{ms}$ frame-accumulation hop $T_{\mathrm{hop}}$.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Qwen3-Omni AuT**: Cumulative stride $2^3 = 8 \Rightarrow 12.5\ \mathrm{Hz}$; both time and frequency Mel spans equal $1 + 2(1+2+4) = \mathbf{15}$ units, mapping to $400 + 14\times 160 = \mathbf{2{,}640}$ samples (**$165.0\ \mathrm{ms}$**).

</details>

<details>
<summary>✅ Final Answer</summary>

- **Voxtral Realtime**: Entry 2-layer causal stem has stride $1\times 2 = 2 \Rightarrow 50\ \mathrm{Hz}$ and Mel RF $R_{\mathrm{mel}} = 1 + 2\cdot 1 + 2\cdot 1 = \mathbf{5}$ frames, mapping to local waveform RF $400 + 4\times 160 = \mathbf{1{,}040}$ samples (**$65.0\ \mathrm{ms}$**) with exact **$0.0\ \mathrm{ms}$** conv lookahead; after 32 layers of $15.0\ \mathrm{s}$ causal sliding attention, the exit `4×` frame-stacking MLP emits **$12.5\ \mathrm{Hz}$ ($80.0\ \mathrm{ms}$ hop)**.

</details>

<a id="e02-08"></a>

#### E02-08: Causal vs. Centered Input Spans and Naive Temporal Downsampling Distortion

**Problem** (hand math + zero-GPU check): Consider a 3-layer Conv1D stack `[(3, 2, 1)] × 3` ($S_3 = 8, R_3 = 15$). (1) Using Eqs. (2-14) and (2-15), find the exact input index interval $[n_{\min}(2), n_{\max}(2)]$ at output step $t = 2$ and future lookahead count under strictly causal vs. centered padding. (2) On `E02-02`'s $80$-frame $100\ \mathrm{Hz}$ magnitude spectrogram, compute relative Frobenius error after naive block averaging to $50\ \mathrm{Hz}$ and $12.5\ \mathrm{Hz}$ followed by repetition.

<details>
<summary>💡 Hint</summary>

1. Cumulative left padding is $P_3 = p_1^{\mathrm{left}}\cdot 1 + p_2^{\mathrm{left}}\cdot 2 + p_3^{\mathrm{left}}\cdot 4$, with $p^{\mathrm{left}} = 2$ (causal) or $1$ (centered).
2. **Common pitfall**: The right endpoint in Eq. (2-14) is $S_3 t - P_3 + R_3 - 1$—do not forget the $-1$; cross-check zero right leak against [Chapter 0 Figure 145](00_math-foundations.md#sec-0-2-3).

</details>

<details>
<summary>🔑 Key Step</summary>

- **(1) Exact input spans**: Nominal position at $t = 2$ is $S_3 t = 16$. Strictly causal padding gives $P_3 = 14$, **$0$ lookahead frames**, and interval **`[2, 16]`**; centered padding gives $P_3 = 7$, **$7$ lookahead frames**, and interval **`[9, 23]`**.

</details>

<details>
<summary>✅ Final Answer</summary>

- **(2) Naive averaging distortion**: $2\times$ averaging to $50\ \mathrm{Hz}$ incurs relative error **$0.1196$**, surging to **$0.3570$** at $8\times$ ($12.5\ \mathrm{Hz}$), echoing the `ch02_stride_12hz.wav` counterexample in §2.1.5.

</details>

<a id="e02-09"></a>

#### E02-09: Deterministic $k$-means++ Inertia Monotonicity and Four-Vowel Purity

**Problem** (zero-GPU code experiment): Feed `E02-03`'s $80 \times 40$ log-Mel spectrogram ($4$ synthetic vowels of $20$ consecutive frames each) into Lloyd $k$-means with deterministic $k$-means++ seeding (seed `2026`, $K = 4$, Eq. 2-19). Verify step count to convergence, monotonic inertia decrease from start to finish, and four-vowel cluster purity via Eq. (2-20).

<details>
<summary>💡 Hint</summary>

1. Run `chapter02_experiments` to print the per-step inertia trace; cluster purity is permutation-invariant—sum each cluster's majority-class count and divide by $80$.
2. **Common pitfall**: Purity is not fixed-index classification accuracy; cluster 0 does not have to align with vowel 0.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Monotonic convergence**: Converges completely in **$3$ steps**, as within-cluster inertia drops strictly monotonically from **$19{,}467.87$** to **$7{,}392.66$**.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Cluster purity**: Raw Mel features reach four-vowel purity **$0.70$** ($70\%$).

</details>

<a id="e02-10"></a>

#### E02-10: wav2vec 2.0 Masked Contrastive InfoNCE and the Orthogonal Limit

**Problem** (hand math + check): Evaluate wav2vec 2.0's masked InfoNCE loss in Eq. (2-21) with $N_{\mathrm{neg}} = 3$ distractors and temperature $\kappa = 0.1$ under two geometries (in $\mathrm{nats}$): (1) cosine similarity $1.0$ with the positive and $0.0$ with all $3$ negatives; (2) orthogonal to both positive and negatives, verifying exact equality with Eq. (2-22)'s $\ln(1 + N_{\mathrm{neg}})$.

<details>
<summary>💡 Hint</summary>

1. Divide cosine similarities by $\kappa = 0.1$ to get logits, then plug into $-\ln\frac{e^{l_+}}{e^{l_+} + \sum e^{l_-}}$.
2. **Common pitfall**: Use natural logarithms ($\mathrm{nats}$), not base-2 $\mathrm{bits}$; note $\ln(1 + 3e^{-10}) \approx 3e^{-10} \approx 0.000136$.

</details>

<details>
<summary>🔑 Key Step</summary>

- **(1) Perfect alignment**: Logits $(10, 0, 0, 0)$ yield $\ln(1 + 3e^{-10}) \approx \mathbf{0.000136\ \mathrm{nats}}$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **(2) Orthogonal degenerate limit**: All logits are $0$, yielding uniform probability $1/4$ and exact loss $\ln 4 \approx \mathbf{1.386294\ \mathrm{nats}}$ (discrepancy $0.0$).

</details>

<a id="e02-11"></a>

#### E02-11: HuBERT Masked Cross-Entropy and Three-Layer Representation Hierarchy

**Problem** (zero-GPU code experiment): Build a $T = 64$-frame synthetic representation crossing $4$ phonemes with $4$ speakers: early layer speaker weight $0.85$, middle layer phoneme weight $0.85$, and noisy acoustic-reversion top layer (phoneme weight $0.65$). Compute middle-layer HuBERT masked cross-entropy on even frames ($T_{\mathrm{hub}} = 0.1$, Eq. 2-23) and compare $K = 4$ phoneme and speaker purities across all three layers.

<details>
<summary>💡 Hint</summary>

1. With four classes the largest fraction in each cluster is at least 0.25. Even random clusters can exceed this lower bound on a finite sample.
2. **Common pitfall**: This is a 3-layer, 4-phoneme minimal probe—do not confuse its numbers with Figure 11's 12-layer, 12-phoneme sweep (`89.2% → 40.6%`).

</details>

<details>
<summary>🔑 Key Step</summary>

- **Masked cross-entropy**: Middle-layer average cross-entropy across the $32$ masked even frames is just **$0.0111\ \mathrm{nats}$**.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Layerwise change.** Generate 64 frames with seed 2026 and fit four clusters per layer with seed 7. Reuse each assignment for both labels. Phoneme majority counts of 16, 64 and 51 yield `0.2500 → 1.0000 → 0.7969`. Speaker counts of 64, 16 and 25 yield `1.0000 → 0.2500 → 0.390625`.

</details>

<a id="e02-12"></a>

#### E02-12: Frame-Stack MLP and Strictly Causal Strided Conv1D Leakage Test

**Problem** (hand math + zero-GPU unit test): Given features of shape $(B = 2, T' = 100, d_a = 16)$, target dimension $d_{\mathrm{llm}} = 24$, and stride $r = 4$: (1) find output shapes for a Frame-Stack MLP (hidden width $32$, Eq. 2-27) and a strictly causal strided Conv1D ($k = 5, r = 4$, Eq. 2-28); (2) add $+10.0$ strictly to future input indices $t \ge 41$ and find the maximum absolute change across causal output steps $0\text{–}10$. (3) How many zeros at end of stream give complete coverage?

<details>
<summary>💡 Hint</summary>

1. Strictly causal convolution uses $p_L = k - 1 = 4, p_R = 0$; substitute into Eq. (2-28) to confirm $T_a$.
2. Output step $t = 10$ reads up to unpadded input index $r \cdot t = 4 \times 10 = 40$, stopping strictly before the perturbation onset at $41$!

</details>

<details>
<summary>🔑 Key Step</summary>

- **(1) Output shapes**: Both Frame-Stack MLP and strictly causal Conv1D emit **`(2, 25, 24)`** (causal length $\lfloor (100 + 4 - 5)/4 \rfloor + 1 = 25$).

</details>

<details>
<summary>✅ Final Answer</summary>

- **(2) Zero future leakage**: Causal steps $0\text{–}10$ depend solely on $t \le 40$, so maximum absolute drift is identically **`0.0`**. **(3) Tail coverage**: The last step reaches index 96; right-pad one zero frame at end of stream for **`(2, 26, 24)`**.

</details>

<a id="e02-13"></a>

#### E02-13: SALMONN-Style Window Q-Former Compression and Attention Normalization

**Problem** (hand math + check): Feed a single clip of shape $(1, 102, 16)$ into a Window Q-Former (Eq. 2-29) with window size $W = 17$, $N_q = 1$ shared learnable query ($d_q = 12$), and output width $d_{\mathrm{llm}} = 24$. Find the output tensor shape, temporal compression factor, and sum of cross-attention weights in window $0$.

<details>
<summary>💡 Hint</summary>

1. Compute window count $M_w = \lceil T' / W \rceil$, then multiply by $N_q$ for output sequence length.
2. **Common pitfall**: Cross-attention softmax normalizes over the $W = 17$ queried audio keys, so the weights always sum to $1.0$.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Shape and compression**: $M_w = 102 / 17 = 6$ windows yield shape **`(1, 6, 24)`**, a **$17.0\times$** reduction (compressing a $50\ \mathrm{Hz}$ stream to $2.94\ \mathrm{Hz}$).

</details>

<details>
<summary>✅ Final Answer</summary>

- **Attention conservation**: Weights across the $17$ frames in window $0$ sum strictly to **$1.0$**.

</details>

<a id="e02-14"></a>

#### E02-14: CIF Adaptive Silence Skipping and Exact Weight Conservation

**Problem** (hand math + check): Given $T' = 10$ weights $\boldsymbol{\alpha} = [0.05, 0.05, 0.05, 0.40, 0.50, 0.30, 0.05, 0.05, 0.60, 0.70]$ and threshold $\beta_{\mathrm{cif}} = 1.0$, trace accumulator $a$ via Eqs. (2-30)–(2-31) to find total weight, emitted token count, firing indices, tail remainder, and conservation error.

<details>
<summary>💡 Hint</summary>

1. Whenever cumulative weight crosses $1.0$, carry the excess $\alpha_{t,2} = a + \alpha_t - 1.0$ forward into $a$—never reset $a$ to zero!
2. At the end of the scan, verify $\tilde{L}\cdot 1.0 + a_{\mathrm{rem}} = \sum \alpha_t$.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Frame-by-frame firings**: Silent frames $0\text{–}2$ total $0.15$ (skipped); $t = 3 \to 4$ reaches $1.05$, **firing at `t = 4`** (carry $0.05$); $t = 5\text{–}7$ reach $0.45$; $t = 8$ reaches $1.05$, **firing at `t = 8`** (carry $0.05$); $t = 9$ leaves remainder **$a_{\mathrm{rem}} = 0.75$**.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Conservation check**: Total weight is **$2.75$**, emitting **$\tilde{L} = 2$** tokens (indices `[4, 8]`), with $2 \times 1.0 + 0.75 = 2.75$ and exact error **$0.0$**.

</details>

<a id="e02-15"></a>

#### E02-15: Gated Cross-Attention XATTN-Dense Zero-Initialization Identity

**Problem** (hand math + zero-GPU check): Using Eq. (2-32) with text hidden states $(B = 1, L_{\mathrm{txt}} = 8, d_{\mathrm{llm}} = 16)$ and audio context $(B = 1, T_a = 25, d_{\mathrm{llm}} = 16)$, run forward passes at $\gamma = 0.0$ and $\gamma = 0.8$. Find the maximum absolute shift from the input text states in both regimes and the cross-attention matrix shape.

<details>
<summary>💡 Hint</summary>

1. At $\gamma = 0$, $\tanh(0) = 0$ determines the answer immediately without computing attention scores.
2. Text queries audio, so the attention map has shape $(L_{\mathrm{txt}}, T_a)$, not $(T_a, L_{\mathrm{txt}})$.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Zero init ($\gamma = 0.0$)**: $\tanh(0) = 0$, so maximum hidden-state drift is identically **$0.0$**.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Active gate ($\gamma = 0.8$)**: $\tanh(0.8) \approx 0.6640$ induces maximum shift **$0.43639$**; the cross-attention matrix has shape **`8 × 25`**.

</details>

<a id="e02-16"></a>

#### E02-16: Chapter Capstone — 10-Minute Compute and KV-Cache Ledger Across Five Adapters

**Problem** (hand math + system check): A $10$-minute ($600\ \mathrm{s}$) clip exits a $50\ \mathrm{Hz}$ encoder alongside $L_{\mathrm{txt}} = 128$ text tokens into a GQA LLM ($L = 32, H_{\mathrm{kv}} = 8, d_h = 128$, FP16 $= 128\ \mathrm{KiB/token}$).

Using Eqs. (2-33) and (2-34), compute audio token counts, attention pair reduction ratios, and self-attention KV memory ($\mathrm{MiB}$) for raw $50\ \mathrm{Hz}$, $4\times$ MLP ($12.5\ \mathrm{Hz}$), Window Q-Former ($W = 17, N_q = 1$), and Gated Cross-Attention ($12.5\ \mathrm{Hz}$ external KV).

<details>
<summary>💡 Hint</summary>

1. Per-token KV cache $= 2 \times 32 \times 8 \times 128 \times 2\ \mathrm{B} = 131{,}072\ \mathrm{B} = 128\ \mathrm{KiB} = 0.125\ \mathrm{MiB}$.
2. **Common pitfall**: Under gated cross-attention, backbone self-attention only holds $L_{\mathrm{txt}} = 128$ tokens; the $7{,}500$ audio frames enter only the cross term $L_{\mathrm{txt}} T_a$, never the quadratic self-attention term or backbone KV cache.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Raw $50\ \mathrm{Hz}$ baseline**: $30{,}000$ audio tokens ($30{,}128$ total), **$9.08 \times 10^8$** pairs, **$3{,}766.0\ \mathrm{MiB}$** KV cache.

</details>

<details>
<summary>✅ Final Answer</summary>

- **$4\times$ Frame-Stack MLP ($12.5\ \mathrm{Hz}$)**: $7{,}500$ audio tokens ($7{,}628$ total), **$5.82 \times 10^7$** pairs (**$15.6\times$** reduction), **$953.5\ \mathrm{MiB}$** KV cache.
- **Window Q-Former & Gated Cross-Attention**: Window Q-Former keeps $\lceil 30{,}000 / 17 \rceil = \mathbf{1{,}765}$ tokens ($253.3\times$ cut, $236.6\ \mathrm{MiB}$ KV); Gated Cross-Attention requires only $128^2 + 128\times 7{,}500 = \mathbf{976{,}384}$ pairs (**$929.7\times$** cut) and locks backbone self-attention KV at $128 \times 0.125 = \mathbf{16.0\ \mathrm{MiB}}$.

</details>

---

## Primary References and Further Reading

1. **Short-Time Analysis, Mel Scales, and Phase Reconstruction**: Griffin, D. W., & Lim, J. S. (1984), *Signal Estimation from Modified Short-Time Fourier Transform*, IEEE TASSP; Slaney, M. (1998), *Auditory Toolbox*, Interval Research Technical Report #1998-010; Young, S. et al., *The HTK Book* (standard definitions of the HTK Mel scale and $\Delta/\Delta^2$ regression differences).
2. **Self-Supervised Speech Encoders and Layerwise Probing**: Jang, E., Gu, S., & Poole, B. (2016), *Categorical Reparameterization with Gumbel-Softmax* ([arXiv:1611.01144](https://arxiv.org/abs/1611.01144)); Gulati, A. et al. (2020), *Conformer* ([arXiv:2005.08100](https://arxiv.org/abs/2005.08100)); Baevski, A. et al. (2020), *wav2vec 2.0* ([arXiv:2006.11477](https://arxiv.org/abs/2006.11477)); Yang, S.-W. et al. (2021), *SUPERB* ([arXiv:2105.01051](https://arxiv.org/abs/2105.01051)); Hsu, W.-N. et al. (2021), *HuBERT* ([arXiv:2106.07447](https://arxiv.org/abs/2106.07447)); Pasad, A., Chou, J.-C., & Livescu, K. (2021) / Pasad, A., Shi, B., & Livescu, K. (2022), *Layer-wise Analysis of Self-Supervised Speech Models* ([arXiv:2107.04734](https://arxiv.org/abs/2107.04734), [arXiv:2211.03929](https://arxiv.org/abs/2211.03929)); Chen, S. et al. (2022), *WavLM* ([arXiv:2110.13900](https://arxiv.org/abs/2110.13900)); Baevski, A. et al. (2022), *data2vec & data2vec 2.0* ([arXiv:2202.03555](https://arxiv.org/abs/2202.03555), [arXiv:2212.07525](https://arxiv.org/abs/2212.07525)); Chiu, C.-C. et al. (2022), *BEST-RQ* ([arXiv:2202.01855](https://arxiv.org/abs/2202.01855)); Chung, Y.-A. et al. (2021) / Seamless Comm. (2023), *w2v-BERT 1.0 & 2.0* ([arXiv:2108.06209](https://arxiv.org/abs/2108.06209), [arXiv:2312.05187](https://arxiv.org/abs/2312.05187)); Cho, C. J. et al. (2024), *SPARC* ([arXiv:2406.12998](https://arxiv.org/abs/2406.12998)) & *Sylber* ([arXiv:2410.07168](https://arxiv.org/abs/2410.07168)).
3. **Massively Multilingual SSL, Weakly Supervised, and Omni Encoders**: Babu, A. et al. (2021), *XLS-R* ([arXiv:2111.09296](https://arxiv.org/abs/2111.09296)); Radford, A. et al. (2022), *Whisper* ([arXiv:2212.04356](https://arxiv.org/abs/2212.04356)); Zhang, Y. et al. (2023), *Google USM* ([arXiv:2303.01037](https://arxiv.org/abs/2303.01037)); Pratap, V. et al. (2023), *MMS* ([arXiv:2305.13516](https://arxiv.org/abs/2305.13516)); Rekesh, D. et al. (2023), *FastConformer* ([arXiv:2305.05084](https://arxiv.org/abs/2305.05084)); Gong, Y. et al. (2023), *Whisper-AT* ([arXiv:2307.03183](https://arxiv.org/abs/2307.03183)); Boito, M. Z. et al. (2024), *mHuBERT-147* ([arXiv:2406.06371](https://arxiv.org/abs/2406.06371)); Chen, W. et al. (2024), *XEUS* ([arXiv:2407.00837](https://arxiv.org/abs/2407.00837)); An, K. et al. (2024), *FunAudioLLM / SenseVoice* ([arXiv:2407.04051](https://arxiv.org/abs/2407.04051)); Tschannen, M. et al. (2025), *SigLIP 2* ([arXiv:2502.14786](https://arxiv.org/abs/2502.14786)); Xu, J. et al. (2025), *Qwen3-Omni Technical Report (AuT)* ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765)); Omnilingual ASR Team (2025), *Omnilingual ASR* ([arXiv:2511.09690](https://arxiv.org/abs/2511.09690)); Liu, A. H. et al. / Mistral AI (2025/2026), *Voxtral & Voxtral Realtime* ([arXiv:2507.13264](https://arxiv.org/abs/2507.13264), [arXiv:2602.11298](https://arxiv.org/abs/2602.11298)).
4. **General Audio, JEPA, and Music SSL Encoders**: Kong, Q. et al. (2019), *PANNs* ([arXiv:1912.10211](https://arxiv.org/abs/1912.10211)); Gong, Y. et al. (2021), *AST* ([arXiv:2104.01778](https://arxiv.org/abs/2104.01778)); Elizalde, B. et al. (2022) / Wu, Y. et al. (2022), *CLAP* ([arXiv:2206.04769](https://arxiv.org/abs/2206.04769), [arXiv:2211.06687](https://arxiv.org/abs/2211.06687)); Huang, P.-Y. et al. (2022), *Audio-MAE* ([arXiv:2207.06405](https://arxiv.org/abs/2207.06405)); Chen, S. et al. (2022), *BEATs* ([arXiv:2212.09058](https://arxiv.org/abs/2212.09058)); Li, Y. et al. (2023), *MERT* ([arXiv:2306.00107](https://arxiv.org/abs/2306.00107)); Won, M. et al. (2023), *MusicFM* ([arXiv:2311.03318](https://arxiv.org/abs/2311.03318)); Chen, W. et al. (2024), *EAT* ([arXiv:2401.03497](https://arxiv.org/abs/2401.03497)); Dinkel, H. et al. (2024), *Dasheng* ([arXiv:2406.06992](https://arxiv.org/abs/2406.06992)); Wu, S. et al. (2024/2025), *CLaMP 2 & CLaMP 3* ([arXiv:2410.13267](https://arxiv.org/abs/2410.13267), [arXiv:2502.10362](https://arxiv.org/abs/2502.10362)); Zhu, H. et al. (2025), *MuQ & MuQ-MuLan* ([arXiv:2501.01108](https://arxiv.org/abs/2501.01108)); Tuncay, L. et al. (2025), *Audio-JEPA* ([arXiv:2507.02915](https://arxiv.org/abs/2507.02915)); Yuksel, G. et al. (2025), *WavJEPA* ([arXiv:2509.23238](https://arxiv.org/abs/2509.23238)).
5. **Five Cross-Modal Projection Adapters**: Dong, L., & Xu, B. (2019), *CIF: Continuous Integrate-and-Fire* ([arXiv:1905.11235](https://arxiv.org/abs/1905.11235)); Alayrac, J.-B. et al. (2022), *Flamingo* ([arXiv:2204.14198](https://arxiv.org/abs/2204.14198)); Li, J. et al. (2023), *BLIP-2* ([arXiv:2301.12597](https://arxiv.org/abs/2301.12597)); Chen, F. et al. (2023), *X-LLM (C-Former / CIF)* ([arXiv:2305.04160](https://arxiv.org/abs/2305.04160)); Gong, Y. et al. (2023), *LTU* ([arXiv:2305.10790](https://arxiv.org/abs/2305.10790)); Tang, C. et al. (2023), *SALMONN (Window Q-Former)* ([arXiv:2310.13289](https://arxiv.org/abs/2310.13289)); Chu, Y. et al. (2023/2024), *Qwen-Audio & Qwen2-Audio* ([arXiv:2311.07919](https://arxiv.org/abs/2311.07919), [arXiv:2407.10759](https://arxiv.org/abs/2407.10759)); Ma, Z. et al. (2024), *SLAM-ASR* ([arXiv:2402.08846](https://arxiv.org/abs/2402.08846)); Kong, Z. et al. (2024) / Ghosh, S. et al. (2025) / Goel, A. et al. (2025), *Audio Flamingo 1, 2 & 3* ([arXiv:2402.01831](https://arxiv.org/abs/2402.01831), [arXiv:2503.03983](https://arxiv.org/abs/2503.03983), [arXiv:2507.08128](https://arxiv.org/abs/2507.08128)).
