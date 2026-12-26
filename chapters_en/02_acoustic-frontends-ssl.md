# Chapter 2: Acoustic Front-Ends, Self-Supervised Encoders & Cross-Modal Projectors

🌐 [简体中文](../chapters/02_acoustic-frontends-ssl.md) ｜ **English**

> **Prerequisites & Reading Guide**: This chapter builds directly on [Chapter 0 §0.2.1–§0.2.3](00_math-foundations.md#sec-0-2-1), which established the complex STFT spectrum (Eq. 0-7), periodic Hann-window WOLA/COLA reconstruction (Eq. 0-8), log-Mel compression (Eq. 0-9), and 1D causal dilated convolutional receptive fields (Eq. 0-10). Rather than repeating those derivations, we move straight into the incremental design differences and engineering boundaries of production auditory front-ends. End-to-end ASR decoding lives in [Chapter 4](04_asr-translation-speaker.md), discrete neural codecs in [Chapter 3](03_neural-codecs-tokenizers.md), and omni-modal multi-stream backbones in [Chapter 6](06_multistream-omni-architectures.md). Pair this chapter with [HB-01](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md), [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md), [HB-05](../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md), and [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en).

Chapter 1 exposed the **rate gap** that appears whenever raw sound enters a large language model: $16{,}000$ continuous waveform samples per second far exceed what self-attention can absorb directly. Throughout this chapter, we track the exact same **$10\ \mathrm{s}$, $16\ \mathrm{kHz}$ mono utterance**—about 25 spoken characters, shape `(B, 160000)`, yielding `1,000` steady-state padded STFT frames or $1+\lfloor(160{,}000-400)/160\rfloor = 998$ unpadded valid frames. Using this single anchor, we answer three progressive questions: how Mel scale conventions and time-frequency masking govern feature quality; how strided convolutions and self-supervised encoders extract speech, soundscape, and music semantics from $50\ \mathrm{Hz}$ down to $6.25\ \mathrm{Hz}$ while honoring causality; and how five cross-modal adapter families pack continuous audio into an LLM compute budget.

### Chapter Core Symbol Quick Reference

| Symbol | Role | Plain-English Meaning | Typical Shape / Unit / Range |
|---|---|---|---|
| $m_{\mathrm{HTK}}, m_{\mathrm{Slaney}}, W_{\mathrm{mel}}$ | State / Control | Two Mel frequency scales and triangular filterbank matrix | $1000\ \mathrm{Hz} \to$ `999.986` / `15.000 mel` |
| $R_L^{(t)}, R_L^{(f)}, R_{\mathrm{wav}}, L_{\mathrm{la}}$ | Output / Control | 2D Mel receptive fields, waveform span, and conv lookahead | Positive samples or frames; causal $L_{\mathrm{la}} \equiv 0$ |
| $\mathcal{M}, \mathbf{c}_t, \mathbf{q}_t, z_t, \kappa, T_{\mathrm{hub}}$ | State / Control | Masked frames, context/quantized vectors, pseudo-labels, temperatures | $\kappa = T_{\mathrm{hub}} = 0.1$, cosine similarity $\in [-1, 1]$ |
| $\mathbf{H}_a, \mathbf{Z}_a, r, W, N_q$ | Input / Output | Encoder features, aligned audio sequence, compression hyperparameters | `(B, T', d_a) → (B, T_a, d_llm)` |
| $\alpha_t, \beta_{\mathrm{cif}}, a, \gamma_l$ | State / Control | CIF frame weight, firing threshold, water-level accumulator, XATTN gate | $\alpha_t \in (0,1)$, $\beta_{\mathrm{cif}}=1.0$, $\gamma_l$ zero-init |

---

<a name="sec-2-1"></a>

## 2.1 Time-Frequency Front-End Deltas: HTK vs. Slaney Scales, Empty-Band Traps & SpecAugment

For the foundational derivations of complex STFT spectra, the time-frequency uncertainty trade-off, periodic Hann-window WOLA perfect reconstruction, and log-Mel energy compression, refer back to [Chapter 0 §0.2.1–§0.2.2](00_math-foundations.md#sec-0-2-1) (Eqs. 0-7–0-9). Under this chapter's standard configuration of `16 kHz`, $N_{\mathrm{win}}=N_{\mathrm{fft}}=400$ ($25\ \mathrm{ms}$), and $H=160$ ($10\ \mathrm{ms}$), Exercise `E02-02` measures an interior WOLA reconstruction error of just $3.33 \times 10^{-16}$ (double-precision machine zero). This confirms that **the complex STFT itself is lossless**; irreversible information compression begins only when phase is discarded and linear bins are merged into Mel bands.

![Figure 95: Six-step tensor-shape and rate-compression chain from a 10 s 16 kHz waveform to an omni-modal LLM sequence stream](../figures_en/fig95_concept_waveform_to_llm_chain.png)

*How to read Figure 95: What to look at—six cards from left to right follow the same `10 s · 16 kHz` speech clip (`int16`, `256 kbps`) as it slims down stage by stage. Where the axes transpose—Boxes 2 `STFT (B, 201, 1000)` and 3 `Log-Mel (B, 80, 1000)` follow the audio convention `(B, Frequency F, Time T)`, whereas entering Box 4 `Audio Encoder (B, 500, d_a)`, Box 5 `Cross-Modal Projector (B, 125, d_llm)`, and Box 6 `LLM Stream (B, L + 125, d)` swaps the second dimension to time and the third to channels, completing the `(B, F, T) → (B, T, D)` transpose. What claim it proves—total sequence length drops from `160,000` samples to `125` steps (`1,280×` compression), cutting quadratic self-attention cost by `1.64 × 10^6` times, while raw-waveform SSL encoders (`wav2vec 2.0 / HuBERT / WavLM`) bypass Boxes 2–3 and enter Box 4 directly.*

<a name="sec-2-1-1"></a>

### 2.1.1 HTK vs. Slaney Mel Frequency Mapping: Scale Divergence & Splice Smoothness

The most insidious source of silent accuracy degradation in production auditory front-ends is mixing the **HTK / Kaldi** and **Slaney / librosa / Whisper** Mel implementations. Their divergence begins with the frequency-warping formula itself. HTK applies a single logarithmic curve across the entire spectrum, whereas Slaney stays strictly linear below $1{,}000\ \mathrm{Hz}$ to protect low-frequency pitch and the first two formants, switching to a logarithmic curve only above $1{,}000\ \mathrm{Hz}$. Slaney's four constants are easy to decode: below $1{,}000\ \mathrm{Hz}$, every $200/3 \approx 66.7\ \mathrm{Hz}$ equals `1 mel` (so $1{,}000\ \mathrm{Hz}$ sits at exactly `15 mel`); above $1{,}000\ \mathrm{Hz}$, every `6.4×` frequency jump adds `27 mel`, chosen so the slopes on both sides of the splice nearly match (`0.0150` vs. `0.0146`):

$$
\begin{aligned}
m_{\mathrm{HTK}}(f)
&= 2595 \log_{10}\!\left(1 + \frac{f}{700}\right), \\
m_{\mathrm{Slaney}}(f)
&= \begin{cases}
\dfrac{3 f}{200}, & 0 \le f < 1000\ \mathrm{Hz}, \\[6pt]
15 + \dfrac{27}{\ln(6.4)}\ln\!\left(\dfrac{f}{1000}\right), & f \ge 1000\ \mathrm{Hz}
\end{cases}
\end{aligned}
\tag{2-1}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units & Range |
|---|---|---|---|
| $f$ | Input | Linear physical frequency | Real scalar in $\mathrm{Hz}$, $f \in [0, f_s/2]$ |
| $m_{\mathrm{HTK}}(f)$ | Output / Target | Mel frequency under the HTK / Kaldi all-log scale | Real scalar in `mel` ($0\text{–}8\ \mathrm{kHz} \to$ `0–2840.02 mel`) |
| $m_{\mathrm{Slaney}}(f)$ | Output / Target | Mel frequency under the Slaney / librosa linear-log scale | Real scalar in `mel` (exact `15.000 mel` at $1\ \mathrm{kHz}$) |
| $1000\ \mathrm{Hz}$ | Control | Splice frequency between Slaney's linear and log segments | Fixed acoustic knot, linear step $200/3\ \mathrm{Hz/mel}$ |

> **30-Second Hand Check**: Plug the $f = 1{,}000\ \mathrm{Hz}$ anchor into Eq. `(2-1)`. HTK yields $2595 \log_{10}(1 + 1000/700) \approx 2595 \times 0.385351 = \mathbf{999.986\ \mathrm{mel}}$. Slaney gives $3 \times 1000 / 200 = \mathbf{15.000\ \mathrm{mel}}$ from the left and $15 + 0 = \mathbf{15.000\ \mathrm{mel}}$ from the right, so the curve is strictly continuous. Checking slopes on both sides of the splice gives $3/200 = 0.01500\ \mathrm{mel/Hz}$ on the left and $27 / (1000\ln 6.4) \approx 0.01455\ \mathrm{mel/Hz}$ on the right—a $3\%$ difference that ensures a smooth transition.

<details data-pdf-mode="open-compact">
<summary>Derivation: Closed-Form Inverse Mappings of the HTK and Slaney Scales for Evenly Spaced Filter Centers</summary>

After placing $B_{\mathrm{mel}} + 2$ evenly spaced knots along the Mel axis, we map them back to physical frequency in $\mathrm{Hz}$ to construct triangular filters. Inverting Eq. `(2-1)` piecewise gives:

$$
\begin{aligned}
f_{\mathrm{HTK}}(m) &= 700\left(10^{m / 2595} - 1\right), \\
f_{\mathrm{Slaney}}(m) &=
\begin{cases}
\dfrac{200}{3}\, m, & 0 \le m < 15, \\[6pt]
1000 \cdot 6.4^{(m - 15)/27}, & m \ge 15
\end{cases}
\end{aligned}
$$

where $m$ is the Mel-axis coordinate and $f_{\mathrm{HTK}}(m), f_{\mathrm{Slaney}}(m)$ are the corresponding physical frequencies in $\mathrm{Hz}$. At $f_s = 16\ \mathrm{kHz}$ and $B_{\mathrm{mel}} = 80$, both inverse mappings place almost the same count of filters below $1{,}000\ \mathrm{Hz}$: HTK places $28$ ($35.0\%$) and Slaney places $26$ ($32.5\%$). This shows that their major engineering gap comes not from filter placement, but from amplitude normalization in the next step.

</details>

> **Failure Boundary**: Feeding HTK Mel coordinates into the Slaney inverse function (or vice versa) shifts filter centers across the entire spectrum; training and inference must lock the same forward/inverse pair.

<a name="sec-2-1-2"></a>

### 2.1.2 Unit-Peak vs. Unit-Area Normalization & the 128-Mel Short-FFT Empty-Band Trap

Let the $b$-th triangular filter span left, center, and right physical frequencies $(f_b, f_{b+1}, f_{b+2})$, with raw unit-peak triangular response $T_b(f)$ peaking at `1` and tapering linearly to `0` across base width $W_b = f_{b+2} - f_b$. Picture flat white noise with constant power `1.0` at every frequency bin. A narrow low-frequency triangle covering `3` bins (weights `[0.5, 1.0, 0.5]`) sums to `2.0`, whereas a high-frequency triangle four times wider covers `15` nonzero bins and sums to `8.0`. **HTK unit-peak** keeps peak height `1`, amplifying high-frequency white noise; **Slaney unit-area** divides each triangle by its continuous area—by basic geometry, a triangle of base $W_b$ and height `1` has area $W_b / 2$, so dividing by area simply multiplies by $2 / W_b$ to keep white noise flat across all bands:

$$
W_{\mathrm{HTK}}[b, k] = T_b(f_k), \qquad
W_{\mathrm{Slaney}}[b, k] = \frac{2}{f_{b+2} - f_b}\, T_b(f_k)
\tag{2-2}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units & Range |
|---|---|---|---|
| $b, k$ | State | Mel channel index and one-sided linear STFT bin index | $b \in \{0, \dots, B_{\mathrm{mel}}-1\}$, $k \in \{0, \dots, N_{\mathrm{fft}}/2\}$ |
| $f_k$ | Input | Physical frequency of the $k$-th STFT bin | $f_k = k f_s / N_{\mathrm{fft}}$ in $\mathrm{Hz}$, bin spacing $\Delta f = f_s / N_{\mathrm{fft}}$ |
| $f_b, f_{b+1}, f_{b+2}$ | Control | Left edge, peak center, and right edge of filter $b$ | Strictly increasing frequencies ($\mathrm{Hz}$), base $W_b = f_{b+2} - f_b$ |
| $T_b(f_k)$ | State | Standard unit-peak triangular bandpass weight | $\max\!\bigl(0,\min(\frac{f_k-f_b}{f_{b+1}-f_b},\frac{f_{b+2}-f_k}{f_{b+2}-f_{b+1}})\bigr)\in[0,1]$ |
| $W_{\mathrm{HTK}}, W_{\mathrm{Slaney}}$ | Output / Target | Unit-peak and unit-area Mel filterbank projection matrices | Non-negative matrix $\mathbb{R}_{\ge 0}^{B_{\mathrm{mel}} \times (N_{\mathrm{fft}}/2 + 1)}$ |

> **30-Second Hand Check**:
>
> - **(1) High-frequency spectral tilt**: Running `compare_htk_slaney(16000, 512, 80)` on flat white noise yields a top-quarter to bottom-quarter band mean ratio of **`6.515×` (`+8.1 dB`)** under HTK versus **`1.005×` (`0.0 dB`)** under Slaney (`6.525×` vs. `1.001×` at 128 bands, `N_fft=1024`).
> - **(2) 128-Mel short-FFT empty-band trap (`E02-01`)**: Modern models commonly use `128-Mel` (Whisper-v3, Qwen3/3.5-Omni AuT, Voxtral). At $f_s = 16\ \mathrm{kHz}$, HTK filter 0 has a base of only `27.89 Hz` (`46.77 Hz` for Slaney). With $N_{\mathrm{fft}} = 400$ ($\Delta f = 40.0\ \mathrm{Hz}$), filter 0 falls entirely between two FFT grid points, creating all-zero dead channels:

```text
FFT grid (N_fft=400):  | 0 Hz (edge weight=0)            | 40 Hz            | 80 Hz
HTK filter 0:          <=== 0 .. 27.89 Hz ===>  (misses every positive bin -> all-zero row!)
```

Empty-band counts across four `N_fft` settings are compared below (zero-padding to $N_{\mathrm{fft}} = 1{,}024$ clears both scales):

| FFT Size $N_{\mathrm{fft}}$ | Bin Spacing $\Delta f$ (`16 kHz`) | HTK 128-Mel Empty Bands | Slaney 128-Mel Empty Bands |
|---:|---:|---:|---:|
| `256` | `62.500 Hz` | `14` bands | `13` bands |
| `400` | `40.000 Hz` | **`4` bands** | `0` bands |
| `512` | `31.250 Hz` | `1` band | `0` bands |
| `1,024` (zero-padded) | `15.625 Hz` | **`0` bands** | **`0` bands** |

<details data-pdf-mode="open-compact">
<summary>Derivation: Continuous Area Integral Behind the Slaney Unit-Area Normalization Factor</summary>

Integrating any asymmetric unit-peak triangle $T_b(f)$ of base width $W_b = f_{b+2} - f_b$ along frequency depends solely on its base width:

$$
\int_{f_b}^{f_{b+2}} T_b(f)\,\mathrm{d}f
= \frac{1}{2}(f_{b+1} - f_b)\cdot 1 + \frac{1}{2}(f_{b+2} - f_{b+1})\cdot 1
= \frac{f_{b+2} - f_b}{2}
$$

where $f_b, f_{b+1}, f_{b+2}$ are the left, center, and right triangle edges in $\mathrm{Hz}$. Dividing $T_b(f)$ by this continuous area yields the scaling factor $\frac{2}{f_{b+2} - f_b}$ in Eq. `(2-2)`. Consequently, the discrete row sum $\sum_k W_{\mathrm{Slaney}}[b, k] \approx 1 / \Delta f$ stays nearly constant across the spectrum, whereas $\sum_k W_{\mathrm{HTK}}[b, k] \approx W_b / (2\Delta f)$ grows linearly with filter bandwidth.

</details>

![Figure 9: HTK vs. Slaney Mel frequency-warping curves and 40-band white-noise high-frequency gain bias under unit-peak vs. unit-area normalization](../figures_en/fig09_ch02_htk_vs_slaney_mel.png)

*How to read Figure 9: What to look at—panel (a) compares normalized frequency-warping curves, while panel (b) plots 40-band white-noise gain relative to band 0. Axes—panel (a) plots physical frequency ($\mathrm{kHz}$) vs. normalized Mel value; panel (b) plots filter index $m=0\text{–}39$ vs. relative gain ($\mathrm{dB}$). What claim it proves—panel (a) confirms that frequency spacing barely differs between scales, whereas panel (b) pins the `+8.1 dB` (80-band quartile mean ratio) to `> +10 dB` (40-band first-to-last band ratio) high-frequency tilt squarely on unit-peak normalization.*

> **Failure Boundary**: Feeding Slaney unit-area features into an encoder pretrained on HTK unit-peak features (or the reverse) shifts the white-noise high-to-low energy ratio by `6.5×` (`+8.1 dB`) and degrades recognition WER without changing a single weight; under `128-Mel` with unpadded `N_fft=400`, HTK permanently outputs floor constants in its lowest 4 channels.

<a name="sec-2-1-3"></a>

### 2.1.3 SpecAugment Time-Frequency Masking & Physical Probe Listening Check

Before feeding log-Mel spectrograms into a neural encoder, production ASR and general-audio models apply **SpecAugment** (Park et al., `arXiv:1904.08779`) directly in feature space at near-zero CPU cost. Simply picture painting over $m_F$ horizontal frequency stripes and $m_T$ vertical time stripes on the 2D spectrogram, forcing the encoder to reconstruct missing cues from surrounding formants and syllables:

```text
Freq b ^  ....###........###....   (### = painted vertical time masks)
       |  ######################   (full row = horizontal frequency mask; intersections overlap)
       |  ....###........###....   -> Time frame l
```

In formula form, any pixel $(b, \ell)$ falling inside either a horizontal or vertical stripe is replaced with fill value $\mu_{\mathrm{fill}}$:

$$
\tilde{M}_{\mathrm{mel}}[b, \ell] =
\begin{cases}
\mu_{\mathrm{fill}}, & b \in \bigcup_{r=1}^{m_F}[f_0^{(r)},\, f_0^{(r)} + w_F^{(r)}) \;\lor\; \ell \in \bigcup_{s=1}^{m_T}[t_0^{(s)},\, t_0^{(s)} + w_T^{(s)}), \\[6pt]
M_{\mathrm{mel}}[b, \ell], & \text{otherwise}
\end{cases}
\tag{2-3}
$$

> **Symbol Key**: Here $M_{\mathrm{mel}}[b,\ell]$ is the input spectrogram and $\tilde{M}_{\mathrm{mel}}[b,\ell]$ is the masked output, with band $b \in \{0,\dots,B_{\mathrm{mel}}-1\}$ and frame $\ell \in \{0,\dots,L-1\}$. The symbol $\lor$ denotes logical OR; $m_F, m_T$ set the number of horizontal and vertical stripes (often 2 each), with widths sampled uniformly $w_F^{(r)} \sim \mathcal{U}(0, F_{\max})$ and $w_T^{(s)} \sim \mathcal{U}(0, \min(T_{\max}, p_T L))$ from caps $F_{\max}, T_{\max}$ and ratio cap $p_T \in (0, 1)$, starting at random offsets $f_0^{(r)}, t_0^{(s)}$; $\mu_{\mathrm{fill}}$ is the utterance mean or `0` after normalization.
>
> **30-Second Inclusion-Exclusion Check**: On an `80 × 1000` spectrogram, two disjoint $w_F=15$ stripes mask $30/80 = 37.5\%$ of rows and two disjoint $w_T=40$ stripes mask $80/1000 = 8.0\%$ of columns. Why is the total masked area not `37.5% + 8.0% = 45.5%`? Because the intersections are counted twice! Computing the **unmasked fraction** first gives $(1 - 30/80)(1 - 80/1000) = 0.625 \times 0.92 = 57.5\%$, so the true masked area is $1 - 57.5\% = \mathbf{42.5\%}$.

> **Failure Boundary**: On short commands (`< 0.5 s`), omitting the length-ratio cap $p_T$ (typically $p_T \le 0.2$) allows a single time mask to erase the entire wake word; SpecAugment must also be strictly disabled at inference.

<details>
<summary>Further Reading: Classical 39-Dim MFCC Orthogonal Decorrelation and Three Physical-Retention Probes (E02-03, E02-04)</summary>

1. **Orthogonal DCT-II and 39-Dim MFCCs**: Adjacent Mel triangles overlap by `50%`, so classical diagonal-covariance GMM-HMMs multiply along the frequency axis by the orthonormal DCT-II matrix $C[c, b] = \alpha_c \cos\!\left(\frac{\pi c (2b+1)}{2B_{\mathrm{mel}}}\right)$ ($\alpha_0 = \sqrt{1/B_{\mathrm{mel}}}$, $\alpha_{c\ge 1} = \sqrt{2/B_{\mathrm{mel}}}$). Keeping the first 13 static cepstral coefficients strips vocal-fold fine ripple, and appending 5-frame velocity $\Delta \mathbf{c}_\ell$ and acceleration $\Delta^2 \mathbf{c}_\ell$ ($W_\Delta = 2$, denominator $2\sum_{d=1}^2 d^2 = 10$) forms 39-dim MFCCs. In `E02-03`, the $40\times 40$ orthogonality error is `5.06 × 10^-15` and the off-diagonal covariance norm ratio $\rho_{\mathrm{off}}(\mathbf{\Sigma}) = \|\mathbf{\Sigma}-\operatorname{diag}(\mathbf{\Sigma})\|_F / \|\mathbf{\Sigma}\|_F$ drops from `0.9225` to `0.7821`. Modern Conv and ViT encoders skip MFCCs and read log-Mel directly because DCT-II mixes all frequencies globally, breaking local formant translation equivariance.
2. **Three Physical-Retention Probes**: Three reproducible probes quantify what survives phase removal and Mel compression. First, frame RMS energy $E_{\mathrm{dB}}[\ell] = 20\log_{10}\max(E_{\mathrm{rms}}[\ell], 10^{-12})$ tracks loudness and silence endpoints (`E02-04` mean `-12.56 dB`). Second, normalized autocorrelation with 3-point parabolic interpolation $\hat{f}_0[\ell] = f_s / (m^* + \delta_{\mathrm{parab}})$—picking the earliest local peak with $r_\ell[m]\ge 0.92\max r_\ell$ to prevent octave-halving errors—achieves `1.0` voiced ratio and `0.092 Hz` MAE in `E02-04`. Third, damped Mel right-pseudoinverse $\hat{\mathbf{P}} = \max(\mathbf{W}_{\mathrm{mel}}^\top(\mathbf{W}_{\mathrm{mel}}\mathbf{W}_{\mathrm{mel}}^\top + \lambda \mathbf{I})^{-1}\mathbf{P}_{\mathrm{mel}}, 0)$ plus 16-iteration padded Griffin-Lim phase recovery yields `26.428 dB` log-spectral distance (LSD) at `40` bands, exploding to `47.777 dB` (`+21.35 dB` worse) at `8` bands as formants smear together.

</details>

<a name="sec-2-1-4"></a>

### 2.1.4 Companion Listening Comparison (6 Shared-Gain Real Mandarin Female Speech WAVs)

The six deterministic `16 kHz`, `2.015 s` clips below are generated by `generate_ch02_audio.py` (seed `2026`, shared export gain `0.60`; see [MANIFEST.json](../codes/chapters/ch02/audio/MANIFEST.json)). All six derive from a public-domain `16 kHz` real Mandarin female clean speech master (`zh_female_clean.wav`, LibriVox Public Domain Mark 1.0), isolating frequency-band compression and temporal subsampling distortion on natural continuous speech. **Lower your speaker volume before listening.**

| Listening Clip (`2.015 s`, `16 kHz` real Mandarin female speech) | RMS / Peak Level (dBFS) | Key Listening Cues | Auditory Phenomenon & Physical Mechanism |
|---|---|---|---|
| [ch02_vowel_clean.wav](../codes/chapters/ch02/audio/ch02_vowel_clean.wav) | $-22.71$ / $-6.60$ | Full-clip consonants & vowels | Real female clean anchor: crisp formants and natural sibilant articulation |
| [ch02_stft_cola_recon.wav](../codes/chapters/ch02/audio/ch02_stft_cola_recon.wav) | $-22.71$ / $-6.60$ | Full-clip A/B baseline | Hann-window STFT → iSTFT lossless WOLA; indistinguishable from reference |
| [ch02_mel_40bin_inv.wav](../codes/chapters/ch02/audio/ch02_mel_40bin_inv.wav) | $-22.49$ / $-2.92$ | Vowel harmonics & sibilants | 40-band HTK Mel pseudoinverse + Griffin-Lim: clear speech, slight metallic phase |
| [ch02_mel_8bin_coarse.wav](../codes/chapters/ch02/audio/ch02_mel_8bin_coarse.wav) | $-22.32$ / $-1.08$ | Continuous syllable transitions | 8-band coarse counterexample: blurred formants and harmonics, muffled timbre |
| [ch02_stride_50hz.wav](../codes/chapters/ch02/audio/ch02_stride_50hz.wav) | $-23.02$ / $-5.86$ | Syllable onset transients | 50 Hz (`20 ms` block averaging): smooth vowels, consonant onsets remain legible |
| [ch02_stride_12hz.wav](../codes/chapters/ch02/audio/ch02_stride_12hz.wav) | $-24.28$ / $-6.08$ | Plosives & crisp syllable onsets | 12.5 Hz naive `80 ms` counterexample: smeared transients and blocky stepping |

This listening check leads directly into §2.2. As long as Mel resolution stays at $\ge 40\text{–}80$ bands, spectral compression preserves clear semantics. Yet naively averaging every 8 frames of a `100 Hz` spectrogram down to `12.5 Hz` pushes relative magnitude error from `0.1196` at `50 Hz` up to `0.3570` (`E02-08`), wiping out short plosive bursts. Modern auditory front-ends therefore rely on learnable strided convolutions to fold fine temporal detail into high-dimensional channels.

---

<a name="sec-2-2"></a>

## 2.2 2D Strided Subsampling, Causal Lookahead Boundaries & Production Front-Ends

[Chapter 0 Eq. (0-10)](00_math-foundations.md#sec-0-2-3) derived cumulative stride $S_l = \prod_{j=1}^l s_j$, the receptive-field recursion $R_l = R_{l-1} + (k_l-1)d_l S_{l-1}$, and the strict left-padding rule for 1D convolutions. Here we add three incremental ledgers where production front-ends most frequently slip: the **exact raw input closed interval and lookahead count** across padding modes, the **exact millisecond waveform span of 2D Mel convolutions**, and a verified audit of six flagship industrial front-ends.

<a name="sec-2-2-1"></a>

### 2.2.1 Padding Modes, Exact Input Intervals & Waveform-Scale Mapping

Receptive field width $R_L$ alone cannot separate causal from bidirectional convolutions. Start with **one conv layer**: without padding, output $t$ starts at $st$ and grabs $k$ slots $[st,\; st+k-1]$; inserting $p$ zeros on the left shifts that grab left by $p$ slots to $[st - p,\; st - p + k - 1]$, so its right edge peeks $k - 1 - p$ slots past $st$. Extending to $L$ layers via cumulative left padding $P_l = P_{l-1} + p_l^{\mathrm{left}} S_{l-1}$ ($P_0 = 0$) gives the exact closed input interval seen by layer-$L$ output $t$ and its **convolutional lookahead** $L_{\mathrm{la}}$:

$$
n(t) \in \left[S_L t - P_L,\; S_L t - P_L + R_L - 1\right], \qquad
L_{\mathrm{la}} = \max\!\left(0,\; R_L - 1 - P_L\right)
\tag{2-4}
$$

> **Symbol Key**: Here $S_L$ and $R_L$ are the $L$-layer cumulative stride and receptive field (Eq. 0-10), $P_L = \sum_{j=1}^{L} p_j^{\mathrm{left}} S_{j-1}$ is cumulative left padding projected onto raw inputs, $n(t)$ is the closed input interval read by output $t$, and $L_{\mathrm{la}}$ is the future lookahead count.
>
> **Three Padding Regimes & 3-Layer Check (`E02-08`)**: (1) **Strictly causal** sets $p_l^{\mathrm{left}}=(k_l-1)d_l \Rightarrow P_L = R_L - 1 \Rightarrow L_{\mathrm{la}} \equiv 0$; (2) **centered symmetric** sets $p_l^{\mathrm{left}}=\lfloor(k_l-1)d_l/2\rfloor \Rightarrow L_{\mathrm{la}}\approx\lfloor R_L/2\rfloor$; (3) **unpadded Valid** sets $P_L=0$, yielding overlap lookahead $R_L - S_L$ (`400 - 320 = 80` samples or `5.0 ms` in wav2vec 2.0). For 3 layers of `(k=3, s=2, d=1)` ($S_3=8, R_3=15$) at $t=2$ (nominal index `16`), strictly causal ($P_3=14$) reads `[2, 16]` with `0` lookahead, whereas centered ($P_3=7$) reads `[9, 23]` and peeks `7` frames (`70 ms`) ahead.

Production encoders (Whisper, FastConformer, Qwen3/3.5/3.8-Omni AuT, Voxtral) stack 2D convolutions on `100 Hz` Mel spectrograms. Break the waveform span and latency math into two clean steps. **Step 1 — Independent 2D Mel receptive fields**: time and frequency axes never mix their indices, so each runs the standard 1D recursion independently:

$$
R_L^{(t)} = 1 + \sum_{j=1}^{L} (k_{j,t} - 1)\, d_{j,t}\, S_{j-1}^{(t)}, \qquad
R_L^{(f)} = 1 + \sum_{j=1}^{L} (k_{j,f} - 1)\, d_{j,f}\, S_{j-1}^{(f)}
$$

where $(k_{j,t}, k_{j,f})$, $(d_{j,t}, d_{j,f})$, and $(S_{j-1}^{(t)}, S_{j-1}^{(f)})$ are layer-$j$ kernel widths, dilations, and incoming strides along time and frequency, yielding temporal Mel span $R_{\mathrm{mel}} = R_L^{(t)}$ frames and frequency span $R_L^{(f)}$ bands.

**Step 2 — Converting Mel frames back to raw waveform samples**: how many raw samples do $R_{\mathrm{mel}}$ overlapping Mel frames cover? A 3-frame staircase ($N_{\mathrm{win}}=400, H=160$) shows why the formula is $N_{\mathrm{win}} + (R_{\mathrm{mel}} - 1)H$ rather than $R_{\mathrm{mel}}\cdot H$—frame 0 takes a full `400`-sample window, and each additional frame extends rightward by only `160` new samples:

```text
Mel frame 0: [0 ........... 399]                              (400 samples)
Mel frame 1:       [160 ........... 559]                      (+160 samples)
Mel frame 2:             [320 ........... 719]                (+160 -> 400 + 2×160 = 720 samples)
```

This yields the raw waveform span $R_{\mathrm{wav}}$, effective waveform hop $S_{\mathrm{wav}}$, and steady-state algorithmic front-end latency floor $T_{\mathrm{front}}$:

$$
R_{\mathrm{wav}} = N_{\mathrm{win}} + \left(R_{\mathrm{mel}} - 1\right) H, \qquad
S_{\mathrm{wav}} = S_L^{(t)} H, \qquad
T_{\mathrm{front}} = \frac{1000\, S_{\mathrm{wav}}}{f_s} + T_{\mathrm{la,conv}} + T_{\mathrm{la,attn}}
\tag{2-5}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units & Range |
|---|---|---|---|
| $R_{\mathrm{mel}}, S_L^{(t)}$ | Input | Temporal Mel receptive field and total temporal stride from Step 1 | Positive integers, $R_{\mathrm{mel}} = R_L^{(t)}$, $S_L^{(t)}=\prod_{i=1}^L s_{i,t}$ |
| $N_{\mathrm{win}}, H, f_s$ | Control | STFT analysis window, hop size, and sampling rate | Samples and $\mathrm{Hz}$ (standard `16 kHz`: $400, 160, 16{,}000$) |
| $R_{\mathrm{wav}}$ | Output / Target | Total raw waveform samples seen by one output feature | Positive integer, duration $1000\, R_{\mathrm{wav}} / f_s\ \mathrm{ms}$ ($R_{\mathrm{mel}}=1 \to N_{\mathrm{win}}$) |
| $S_{\mathrm{wav}}, T_{\mathrm{hop}}$ | State | Effective raw waveform hop and single-step buffering period | $S_{\mathrm{wav}} = S_L^{(t)} H$, $T_{\mathrm{hop}} = 1000\, S_{\mathrm{wav}} / f_s\ \mathrm{ms}$ |
| $T_{\mathrm{la,conv}}, T_{\mathrm{la,attn}}$ | Control | Additional future audio waited for by conv and attention layers | Non-negative ($\mathrm{ms}$); both equal `0.0 ms` under strict causality |
| $T_{\mathrm{front}}$ | Output / Target | Steady-state algorithmic front-end latency floor (excl. compute/net) | Positive ($\mathrm{ms}$); cold start adds initial window $1000\, N_{\mathrm{win}}/f_s\ \mathrm{ms}$ |

> **30-Second Hand Check**: Verify three flagship front-ends at `16 kHz`, $N_{\mathrm{win}}=400, H=160$ (including `E02-05`):

| Flagship Front-End | Conv Stack & Total Stride $S_L^{(t)}$ | Mel RF $R_{\mathrm{mel}}$ | Waveform RF $R_{\mathrm{wav}}$ | Rate / Hop / Notes |
|---|---|---|---|---|
| **Whisper** | 2L centered `[(3,1),(3,2)]`, $S=2$ | $1+2+2=\mathbf{5}$ | $400+4\times 160=\mathbf{1{,}040}$ (`65.0 ms`) | `50.0 Hz` / `20 ms` |
| **Qwen3-Omni AuT** | 3L `Conv2D(3×3, s=2)`, $S=8$ | $1+2(1+2+4)=\mathbf{15}$ | $400+14\times 160=\mathbf{2{,}640}$ (`165.0 ms`) | `12.5 Hz` / `80 ms` (`70 ms` lookahead) |
| **Qwen3.5/3.8 AuT** | 4L `Conv2D(3×3, s=2)`, $S=16$ | $1+2(1+2+4+8)=\mathbf{31}$ | $400+30\times 160=\mathbf{5{,}200}$ (`325.0 ms`) | **`6.25 Hz`** / `160 ms` (`165 ms` overlap) |

<details data-pdf-mode="open-compact">
<summary>Derivation: Mathematical Induction Proof of the Exact Multi-Layer Input Interval in Eq. (2-4)</summary>

For the base case $l = 0$, we have $S_0 = 1, R_0 = 1, P_0 = 0$, so the input interval $[t, t]$ holds trivially. Assume layer $l - 1$ output index $u$ covers raw input interval $[S_{l-1} u - P_{l-1},\; S_{l-1} u - P_{l-1} + R_{l-1} - 1]$. Computing layer $l$ output $v$ reads layer $l - 1$ indices $[u_{\min}, u_{\max}] = [s_l v - p_l^{\mathrm{left}},\; s_l v - p_l^{\mathrm{left}} + (k_l - 1)d_l]$. Substituting $u_{\min}$ into the left endpoint and $u_{\max}$ into the right endpoint yields:

$$
\begin{aligned}
n_{\min}^{(l)}(v) &= S_{l-1}\bigl(s_l v - p_l^{\mathrm{left}}\bigr) - P_{l-1} = S_l v - P_l, \\
n_{\max}^{(l)}(v) &= n_{\min}^{(l)}(v) + S_{l-1}(k_l - 1)d_l + R_{l-1} - 1 = S_l v - P_l + R_l - 1
\end{aligned}
$$

where $n_{\min}^{(l)}(v)$ and $n_{\max}^{(l)}(v)$ denote the exact leftmost and rightmost raw input indices read by output $v$ at layer $l$. Combining both lines completes the induction, directly giving lookahead $L_{\mathrm{la}} = \max(0,\; n_{\max}^{(L)}(t) - S_L t) = \max(0,\; R_L - 1 - P_L)$.

</details>

> **Failure Boundary**: Approximating waveform span as $R_{\mathrm{mel}} \times H$ omits the extra $N_{\mathrm{win}} - H = 240$ samples (`15.0 ms`) from the first window and systematically biases every Mel front-end; in any purportedly streaming stack, leaving even one centered conv layer or one frame of future attention causes measurable historical drift when future input is perturbed.

<a name="sec-2-2-2"></a>

### 2.2.2 Production Front-End Evolution: From Offline Waveforms to Zero-Lookahead & 6.25 Hz

Following the trajectory **"offline raw waveform → Mel speed-up → `12.5 / 6.25 Hz` subsampling & dynamic windows → strict zero-lookahead causality"**, the table below summarizes six representative production front-ends verified via `receptive_field.py` and `E02-05`–`E02-07` (default `16 kHz`, $N_{\mathrm{win}}=400, H=160$):

| Front-End Architecture | Input Domain & Entry Stem | Output Rate / Hop | Entry Waveform RF | Conv Lookahead / Streaming | Encoder Attention & Evolutionary Role |
|---|---|---|---|---|---|
| **wav2vec 2.0 / HuBERT** | 16 kHz PCM · 7L Valid CNN | `50.0 Hz` / `20 ms` | `400` pts (`25 ms`) | `5.0 ms` overlap / Offline | Full-utterance bidir; CNN mimics 25 ms window |
| **Whisper Encoder** | 100 Hz Mel · 2L centered Conv1D | `50.0 Hz` / `20 ms` | `1,040` pts (`65 ms`) | `20.0 ms` / Offline | Fixed 30 s zero-pad bidir; wastes short-clip FLOPs |
| **SenseVoice LFR (7/6)** | 100 Hz Fbank · 0-param frame stack | `16.67 Hz` / `60 ms` | `1,360` pts (`85 ms`) | `30.0 ms` / Offline | 560-d into bidir SAN-M; S3Tokenizer backbone |
| **Qwen3-Omni AuT** | 100 Hz 128-Mel · 3L `Conv2D(3×3,s=2)` | `12.5 Hz` / `80 ms` | `2,640` pts (`165 ms`) | `70.0 ms` / Chunk stream | 20M-hour pretraining; dynamic window avoids 30 s pad |
| **Qwen3.5 / 3.8-Omni AuT** | 100 Hz 128-Mel · 4L `Conv2D` mode | **`6.25 Hz` / `160 ms`** | `5,200` pts (`325 ms`) | Chunk stream (3.8 adds FOA) | 2× longer audiovisual context; backbone in Ch. 6 |
| **Voxtral Realtime** | 100 Hz 128-Mel · 2L causal Stem | `12.5 Hz` / `80 ms`\* | `1,040` pts (`65 ms`) | **`0.0 ms` / Strict causal** | 32L `15 s` causal sliding window + exit `4×` stack MLP |

\*Note: In Voxtral Realtime (`arXiv:2602.11298`, Table 1 & §2), the 2-layer strictly causal entry stem `[(3,1,1),(3,2,1)]` first downsamples to `50 Hz` (`65.0 ms` local waveform RF, `0.0 ms` lookahead). After 32 layers of `750`-frame (`15.0 s`) causal sliding-window attention, an exit `4×` frame-stacking MLP (`1280×4 → 3072`) produces `12.5 Hz` (`80.0 ms` step), keeping both convolutional and attention lookahead at exactly zero. On `2026-12-21`, the commercial line released the Voxtral 3.1 service stack (active as of `2026-12-25`, delivering `<500 ms` end-to-end real-time latency with built-in end-of-turn EOT detection).

![Figure 10: Cumulative frame hop, pure convolutional receptive field, and frame-overlap factor across five representative audio front-ends](../figures_en/fig10_ch02_ssl_stride_rf_compare.png)

*How to read Figure 10: What to look at—panel (a) places pre-attention cumulative frame hop $\Delta t$ (dark blue) beside pure convolutional receptive field $R$ (hatched green), while panel (b) plots overlap factor $R/\Delta t$. Axes—panel (a) is in milliseconds; panel (b) is a dimensionless ratio (red dashed line $R/\Delta t=1$ marks the zero-overlap floor). What claim it proves—at the same `20 ms` hop, Whisper's STFT window gives a `2.6×` wider waveform span than HuBERT, while Mimi's 10-layer causal SEANet and AuT push local span to `178.3 ms` and `165.0 ms` via deep residuals and `8×` subsampling, trading `1.25×–4.49×` overlap for smooth frame transitions.*

> **Micro-Simulator**: In the `Sim-02` in-browser lab below, you can verify the two engineering red lines of §2.1 and §2.2 side by side. Toggle `HTK / Slaney`, `N_fft` (`256/400/512/1024`), and band count (`40/80/128`) on the left to watch low-frequency empty bands and white-noise spectral tilt appear or vanish instantaneously; on the right, assemble multi-layer `(k, s, d)` stacks with `Causal / Centered / Valid` padding to inspect exact input intervals, millisecond waveform spans, and future leakage counts live.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim02_frontend_mel_rf.html?embed=1&lang=en" data-sim-title="Sim-02 · HTK vs. Slaney Mel Filterbank & Causal Dilated Conv Receptive Field Lab">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Interactive Micro-Simulator: Sim-02 Front-End Kernel Lab — HTK vs. Slaney Mel Filterbank &amp; Causal Dilated Conv Receptive Field
      <span class="sim-embed-sub">Load on demand · Toggle HTK/Slaney, N_fft, and multi-layer causal convolution settings to verify Eqs. 2-1–2-2 dead bands and Eqs. 2-4–2-5 receptive fields live</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a href="../assets/readme/lab/sim02_frontend_mel_rf.html?lang=en" target="_blank" rel="noopener">Open in new tab</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a name="sec-2-3"></a>

## 2.3 Self-Supervised Speech, General Audio & Music Encoders

Mel spectrograms and local strided convolutions only reveal energy fluctuations; they do not yet understand phonemes, speakers, or harmony. Porting text BERT's masked language modeling directly to speech hits a fundamental wall: **speech is a stream of continuous floating-point frames with neither natural word boundaries nor a finite vocabulary**. Regressing masked Mel frames with pixel-wise MSE wastes model capacity memorizing background hiss and fine timbre. The entire history of auditory self-supervised learning (SSL) revolves around constructing better masked prediction targets for continuous sound.

![Figure 96: Three self-supervised masked prediction mechanisms—HuBERT/WavLM offline clustering, BEST-RQ random-projection quantization, and Audio-MAE/BEATs 2D spectrogram patching](../figures_en/fig96_concept_ssl_masking_hubert_beats.png)

*How to read Figure 96: What to look at—three columns compare the main target-construction paradigms for speech and general-audio SSL. How to trace paths—each column separates the "feature/target generation branch" from the "masked context prediction branch" from bottom to top. What claim it proves—HuBERT/WavLM (left) break collapse via offline $k$-means pseudo-labels, BEST-RQ / NVIDIA NEST (center) remove multi-round offline clustering using frozen random projections, and Audio-MAE / BEATs / OpenBEATs (right) shift to `16×16` 2D time-frequency patches to capture polyphonic soundscapes and music.*

<a name="sec-2-3-1"></a>

### 2.3.1 Deterministic $k$-Means Pseudo-Labels & Cluster Purity

The simplest tool for turning continuous acoustic frames into $K$ discrete prototypes is Lloyd $k$-means. Given $T$ feature vectors $\{\mathbf{h}_t\}_{t=1}^T \subset \mathbb{R}^D$, it alternates two steps—assigning each frame to its nearest centroid $\boldsymbol{\mu}_c$, then moving each centroid to its cluster mean—monotonically reducing within-cluster inertia $\mathcal{J}_{\mathrm{km}}$:

$$
\mathcal{J}_{\mathrm{km}}
= \sum_{t=1}^{T} \|\mathbf{h}_t - \boldsymbol{\mu}_{z_t}\|_2^2, \qquad
\boldsymbol{\mu}_c^{(s)} = \frac{1}{|C_c^{(s)}|}\sum_{t \in C_c^{(s)}} \mathbf{h}_t
$$

where $z_t \in \{1,\dots,K\}$ is frame $t$'s cluster ID and $C_c^{(s)} = \{t : z_t^{(s)} = c\}$ is the set of frames assigned to cluster $c$ at step $s$.

When ground-truth phoneme labels $y_t \in \{1,\dots,C\}$ exist, **cluster purity** scores how cleanly clusters match classes in plain terms: count the majority true phoneme inside every cluster, sum those majority counts across all clusters, and divide by $T$ (by the pigeonhole principle, even random grouping yields at least $1/C$ in every cluster):

$$
\mathrm{Purity}(z, y)
= \frac{1}{T}\sum_{c=1}^{K} \max_{a \in \{1,\dots,C\}} \left|\{t : z_t = c \;\land\; y_t = a\}\right| \in \left[\frac{1}{C},\; 1\right]
\tag{2-6}
$$

> **Symbol Key & 30-Second Toy Check**: Here $C$ is the number of true classes and $|\{\cdot\}|$ counts matching frames; always fix $K$ when comparing layers (otherwise $K=T$ trivially scores `1.0` on pure noise). On 1D toy points $\{1, 2, 8, 9\}$ initialized at $\mu_1=1, \mu_2=8$: (1) round 1 assigns $\{1,2\}$ and $\{8,9\}$ with inertia $(0^2+1^2)+(0^2+1^2) = \mathbf{2.0}$; (2) updating centroids to cluster means $1.5$ and $8.5$ lowers inertia to $4 \times 0.5^2 = \mathbf{1.0}$ and converges. On `E02-09`'s 40-dim four-vowel Mel features, $k$-means++ converges in 3 steps, dropping inertia from `19,467.87` to `7,392.66` (purity `0.70`).

<a name="sec-2-3-2"></a>

### 2.3.2 wav2vec 2.0 Contrastive InfoNCE, HuBERT Iterative Clustering & WavLM Denoising Masks

Three foundational speech SSL anchors sequentially solved **online contrastive learning**, **stable offline classification**, and **multi-speaker overlap denoising**.

**Anchor 1: wav2vec 2.0 Masked Contrastive InfoNCE (`arXiv:2006.11477`)**. After a 7-layer waveform CNN produces `50 Hz` latent frames $\mathbf{z}_t$, the stream splits into two paths. One quantizes frames into discrete targets $\mathbf{q}_t$—because hard discrete selection is non-differentiable, Gumbel-Softmax (`arXiv:1611.01144`) uses annealed noise to keep gradients flowing. The other replaces contiguous spans $\mathcal{M}$ with `[M]` and passes them through a bidirectional Transformer to produce context vectors $\mathbf{c}_t$. InfoNCE is simply **multiple-choice cross-entropy with $1 + N_{\mathrm{neg}}$ choices**: divide cosine similarities against 1 true target and $N_{\mathrm{neg}}$ same-utterance distractors by temperature $\kappa$ and apply Softmax (when all vectors are orthogonal, blind uniform guessing $1/(1+N_{\mathrm{neg}})$ yields the reference floor $\mathcal{L}_{\mathrm{InfoNCE}}^{\mathrm{orth}} = \ln(1+N_{\mathrm{neg}})$):

$$
\mathcal{L}_{\mathrm{InfoNCE}}
= -\frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}}
   \ln \frac{\exp\!\left(\operatorname{sim}(\mathbf{c}_t, \mathbf{q}_t)/\kappa\right)}
            {\exp\!\left(\operatorname{sim}(\mathbf{c}_t, \mathbf{q}_t)/\kappa\right)
             + \sum_{j=1}^{N_{\mathrm{neg}}}\exp\!\left(\operatorname{sim}(\mathbf{c}_t, \tilde{\mathbf{q}}_{t,j})/\kappa\right)}
\tag{2-7}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units & Range |
|---|---|---|---|
| $\mathcal{M}$ | Control | Contiguous time-frame indices replaced with mask token `[M]` | Subset $\subset \{1,\dots,T\}$; multi-frame spans block local interpolation |
| $\mathbf{c}_t$ | State | Bidirectional Transformer context prediction at masked frame $t$ | Column vector $\mathbb{R}^{d_c}$ |
| $\mathbf{q}_t, \tilde{\mathbf{q}}_{t,j}$ | Target / Neg | True quantized target at $t$ and $j$-th in-utterance distractor | Column vectors $\mathbb{R}^{d_c}$, $j \in \{1,\dots,N_{\mathrm{neg}}\}$ |
| $\operatorname{sim}(\cdot,\cdot)$ | State | Unit-normalized cosine similarity $\mathbf{a}^\top\mathbf{b}/(\lVert\mathbf{a}\rVert_2\lVert\mathbf{b}\rVert_2)$ | Real scalar $\in [-1, 1]$ |
| $\kappa, N_{\mathrm{neg}}$ | Control | Cosine temperature and count of in-utterance negative samples | $\kappa = 0.1 > 0$; original paper sets $N_{\mathrm{neg}} = 100$ |
| $\mathcal{L}_{\mathrm{InfoNCE}}$ | Output / Target | Masked contrastive loss in `nats` (theoretical floor `0`) | Non-negative scalar; lower means tighter context-target match |

> **30-Second Hand Check (`E02-10`)**: Set $N_{\mathrm{neg}} = 3$ and $\kappa = 0.1$. First, under **perfect alignment** (positive cosine `1.0`, three negatives `0.0`), scaled logits are `(10, 0, 0, 0)`. Dividing numerator and denominator of Eq. `(2-7)` by $e^{10}$ gives $-\ln\frac{1}{1+3e^{-10}} = \ln(1 + 3e^{-10}) \approx \mathbf{0.000136\ \mathrm{nats}}$. Second, under **all-orthogonal blind guessing** (all four cosines `0.0`), all exponentials equal `1`, yielding exact $\ln 4 \approx \mathbf{1.386294\ \mathrm{nats}}$, matching $\ln(1 + N_{\mathrm{neg}})$.

> **Failure Boundary**: Jointly training the quantizer and encoder online invites codebook collapse (requiring an auxiliary entropy diversity loss), and sampling negatives from the same utterance frequently mislabels another frame of the same vowel as a negative, creating false-negative gradient conflict.

**Anchor 2: HuBERT Offline Iterative Clustering (`arXiv:2106.07447`)**. HuBERT keeps the exact same 7-layer waveform CNN and Transformer, yet eliminates online collapse and false negatives by **freezing discrete pseudo-labels first and running pure multi-class classification**. Round 1 clusters noisy 39-dim MFCCs into $K=100$ coarse units; Round 2 extracts mid-upper hidden layers (layer 6 or 9) from the Round-1 model and re-clusters into $K=500$ finer allophonic units (context-dependent acoustic variants of the same phoneme). Because Transformer states are typically `768`-dim while cluster embeddings are `256`-dim, a linear projection $\mathbf{W}_p$ aligns dimensions before computing cosine cross-entropy strictly over masked frames $t \in \mathcal{M}$:

$$
\mathcal{L}_{\mathrm{HuBERT}}
= -\frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}}
  \ln \frac{\exp\!\left(\operatorname{sim}(\mathbf{W}_p \mathbf{c}_t,\, \mathbf{e}_{z_t}) / T_{\mathrm{hub}}\right)}
           {\sum_{c=1}^{K}\exp\!\left(\operatorname{sim}(\mathbf{W}_p \mathbf{c}_t,\, \mathbf{e}_c) / T_{\mathrm{hub}}\right)}
\tag{2-8}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units & Range |
|---|---|---|---|
| $\mathbf{W}_p$ | Control | Linear projection mapping context states to cluster space | Weight matrix $\mathbb{R}^{d_e \times d_c}$ (typically $d_e = 256$) |
| $\mathbf{e}_c, K$ | Control | Learnable embedding for cluster prototype $c$ and cluster count | $\mathbf{e}_c \in \mathbb{R}^{d_e}$, $K \in \{100, 500\}$ |
| $z_t$ | Input / Target | Frozen offline $k$-means pseudo-label for frame $t$ | Discrete integer $z_t \in \{1,\dots,K\}$ |
| $T_{\mathrm{hub}}$ | Control | Cosine cross-entropy temperature controlling distribution sharpness | Positive real scalar, standard value $T_{\mathrm{hub}} = 0.1$ |
| $\mathcal{L}_{\mathrm{HuBERT}}$ | Output / Target | Mean masked discrete cross-entropy (orthogonal floor $\ln K$) | Non-negative real scalar in `nats` |

> **30-Second Hand Check**: Why must temperature drop to $T_{\mathrm{hub}} = 0.1$? Unit cosine similarity is trapped in $[-1, 1]$. With $K = 100$, even if the true class scores $\operatorname{sim}_+ = 1$ and all 99 wrong classes are orthogonal ($\operatorname{sim}_- = 0$), setting $T_{\mathrm{hub}} = 1.0$ leaves true-class probability at just $\frac{e^1}{e^1 + 99} = \mathbf{2.67\%}$ (loss `3.62 nats`), starving gradients. Lowering temperature to $T_{\mathrm{hub}} = 0.1$ scales the positive logit to `10` and lifts probability to $\frac{e^{10}}{e^{10} + 99} = \mathbf{99.55\%}$ (loss `0.0045 nats`). Restricting loss to `[M]` positions blocks the shortcut of memorizing local MFCCs, forcing the model to learn both acoustics and an implicit phonemic language model.

> **Failure Boundary**: Multi-round offline $k$-means incurs heavy I/O and compute overhead at multi-million-hour scale; moreover, HuBERT is pretrained on clean single-speaker speech and degrades sharply in overlapping or noisy meetings.

**Anchor 3: WavLM Mixed-Speaker Denoising Masking (`arXiv:2110.13900`)**. To conquer overlapping speakers and room noise, WavLM works in two steps. First, it mixes a primary clip with an interferer under a **duration-dominance rule** keeping secondary overlap strictly below `50%` so the primary speaker stays unambiguous:

$$
x_{\mathrm{mix}}[n]
= x_{\mathrm{prim}}[n] + \gamma_{\mathrm{mix}}\, x_{\mathrm{sec}}[n], \qquad
\rho_{\mathrm{ovl}} = \frac{L_{\mathrm{sec}}}{L_{\mathrm{prim}}} < 0.5
$$

where the gain $\gamma_{\mathrm{mix}} = \frac{\mathrm{RMS}_{\mathrm{prim}}}{\mathrm{RMS}_{\mathrm{sec}}} 10^{-\mathrm{SNR}_{\mathrm{mix}}/20}$ comes directly from inverting [Chapter 0 Eq. (0-3)](00_math-foundations.md#sec-0-1-2): since $\mathrm{SNR}_{\mathrm{mix}} = 20\log_{10}(\mathrm{RMS}_{\mathrm{prim}} / (\gamma_{\mathrm{mix}}\mathrm{RMS}_{\mathrm{sec}}))$, a higher target SNR demands a smaller interferer scale $\gamma_{\mathrm{mix}}$, explaining the minus sign. Second, feeding $x_{\mathrm{mix}}$ into the encoder, the masked head is trained to **predict only the primary speaker's clean pseudo-labels $z_t^{\mathrm{prim}}$**:

$$
\mathcal{L}_{\mathrm{WavLM}}
= -\frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}}
   \ln \frac{\exp\!\left(\operatorname{sim}(\mathbf{W}_p \mathbf{c}_t^{\mathrm{mix}},\, \mathbf{e}_{z_t^{\mathrm{prim}}}) / T_{\mathrm{hub}}\right)}
            {\sum_{c=1}^{K}\exp\!\left(\operatorname{sim}(\mathbf{W}_p \mathbf{c}_t^{\mathrm{mix}},\, \mathbf{e}_c) / T_{\mathrm{hub}}\right)}
\tag{2-9}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units & Range |
|---|---|---|---|
| $x_{\mathrm{prim}}[n], x_{\mathrm{sec}}[n]$ | Input | Clean primary waveform and sampled interfering speech or noise | 16 kHz mono sequences summed in-window to form $x_{\mathrm{mix}}$ |
| $\gamma_{\mathrm{mix}}$ | Control | Interferer amplitude scale derived from target $\mathrm{SNR}_{\mathrm{mix}}$ | Positive scalar, $\gamma_{\mathrm{mix}} = \frac{\mathrm{RMS}_{\mathrm{prim}}}{\mathrm{RMS}_{\mathrm{sec}}} 10^{-\mathrm{SNR}_{\mathrm{mix}}/20}$ |
| $\rho_{\mathrm{ovl}}$ | Control | Duration ratio of interfering clip to primary utterance | Strictly $< 0.5$ so primary speaker remains duration-dominant |
| $\mathbf{c}_t^{\mathrm{mix}}, z_t^{\mathrm{prim}}$ | State / Target | Context vector from mixed audio and primary clean pseudo-label | Forces denoising and primary-speaker phoneme tracking |
| $\mathcal{L}_{\mathrm{WavLM}}$ | Output / Target | Masked denoising classification loss in `nats` | Strong across ASR, speaker ID, and separation; Mimi's semantic teacher |

> **30-Second Hand Check**: Take a `2.0 s` primary clip ($\mathrm{RMS}=0.10$) mixed with a `0.7 s` equal-RMS interferer at target SNR `6.0 dB`. First check the overlap ratio: $\rho_{\mathrm{ovl}} = 0.7 / 2.0 = \mathbf{0.35 < 0.50}$, keeping primary identity unique. Next compute the amplitude gain: $\gamma_{\mathrm{mix}} = 10^{-6/20} \approx \mathbf{0.5012}$. Predicting only the primary speaker's clean cluster IDs from this mixture compels lower encoder layers to learn single-channel speech separation implicitly.

> **Failure Boundary**: Once an interfering speaker exceeds `50%` duration overlap, primary-speaker identity becomes ambiguous and supervising on the original labels injects corrupted gradients; furthermore, WavLM still models 1D speech frames and hits a ceiling on symphonic music and complex soundscapes.

<a name="sec-2-3-3"></a>

### 2.3.3 Layer-Wise Evolution: Why You Should Not Blindly Tap the Top SSL Layer

When integrating pretrained speech SSL encoders such as HuBERT or WavLM, pulling features from the final Transformer layer is rarely optimal. **SUPERB** (`arXiv:2105.01051`) and **Pasad et al.'s** layer-wise probing (`arXiv:2107.04734`, `2211.03929`) uncovered a **bidirectional information bottleneck** across depth. Shallow layers stay close to raw waveforms, preserving timbre and fundamental frequency $f_0$. Mid-upper layers leverage wide self-attention to normalize speaker differences, pushing phoneme purity to its peak. The top layers sit right beneath the masked acoustic reconstruction head, forcing abstract phonemes to translate back toward local acoustic cluster IDs—so phoneme purity drops while speaker acoustics rebound.

![Figure 11: Layer-wise inverted-U phoneme purity, U-shaped speaker purity, and codebook-size K trade-off in a 12-phoneme synthetic encoder](../figures_en/fig11_ch02_kmeans_purity_layers.png)

*How to read Figure 11: What to look at—panel (a) tracks phoneme purity (solid dark blue) and speaker purity (dashed brick red) across a 12-layer synthetic encoder, while panel (b) sweeps codebook size $K \in \{4, \dots, 128\}$ against purity and quantization MSE. Axes—panel (a) plots layer index vs. cluster purity (%); panel (b) plots log-$K$ against purity and quantization MSE. What claim it proves—panel (a) visualizes the mirror-image split between inverted-U phoneme purity (Layer 1 `32.4%` → Layer 8 peak `89.2%` → Layer 12 dip `40.6%`) and U-shaped speaker purity (`87.6% → 30.3% → 60.0%`), while panel (b) shows purity saturating once $K$ covers all 12 phonemes ($K=16$ hits `76.4%`), after which larger $K$ mainly lowers acoustic MSE (`0.80 → 0.10`). Note: Figure 11 and `E02-11` (a 3-layer 4-phoneme minimal probe: `0.2500 → 1.0000 → 0.7969`) are controlled teaching simulations; real checkpoints must be probed per layer on a validation split.*

When a downstream task needs ASR, speaker identity, and prosody simultaneously, avoid guessing a single layer. Following SUPERB, add just $L$ scalar parameters (only 24 floats for a 24-layer encoder) for learnable Softmax layer fusion:

$$
\tilde{\mathbf{h}}_t = \sum_{l=1}^{L} w_l\, \mathbf{h}_t^{(l)}, \qquad
w_l = \frac{\exp(\lambda_l)}{\sum_{j=1}^{L}\exp(\lambda_j)}
\tag{2-10}
$$

> **Symbol Key**: Here $\mathbf{h}_t^{(l)} \in \mathbb{R}^{d_a}$ is the hidden state of encoder layer $l$ at step $t$ (input) across $L$ total layers, $\lambda_l \in \mathbb{R}$ is the learnable unnormalized scalar logit for layer $l$, $w_l \in (0,1)$ is its Softmax-normalized weight satisfying $\sum_{l=1}^L w_l = 1$, and $\tilde{\mathbf{h}}_t$ is the adaptively fused representation.

> **30-Second Hand Check & Failure Boundary**: Suppose a 3-layer encoder (shallow/mid/top) learns logits $\boldsymbol{\lambda} = [0, 2, 0]$. Eq. `(2-10)` assigns $w_2 = e^2 / (e^2 + 2) \approx \mathbf{0.787}$ to the middle phoneme-peak layer and $\mathbf{0.107}$ each to the shallow and top layers, preserving minor timbre and acoustic cues. **Failure Boundary**: If hidden-state norms differ sharply across layers without per-layer `LayerNorm` (rescaling every layer to mean `0` and variance `1`), a layer whose magnitude is $10\times$ larger still dominates $\tilde{\mathbf{h}}_t$ even under a tiny $w_l$, defeating learned weighting.

<a name="sec-2-3-4"></a>

### 2.3.4 Speech & General Audio Encoder Pillars (As of 2026-12-25)

Cutting through intermediate variants, production auditory encoders have converged onto five clear pillars as of `2026-12-25`. The first pillar removes slow offline clustering: **BEST-RQ** (`arXiv:2202.01855`) replaces $k$-means with a frozen random projection and codebook, powering **Google USM** and **NVIDIA NEST** (`arXiv:2408.13106`), which unites FastConformer `8×` subsampling, frozen random quantization, and generalized noise-mixing augmentation. The second pillar covers large-scale weak supervision and omni-native low frame rates: **Whisper** and **Qwen3/3.5/3.8-Omni AuT** (`12.5 Hz → 6.25 Hz`). The third moves to fully open-source multi-domain audio encoding: **OpenBEATs** (`arXiv:2507.14129`), pretrained on roughly 20,000 hours of environmental sound, music, and bioacoustics, closing original BEATs' closed-source pretraining and AudioSet-only gap. Multilingual and long-tail families (XLS-R, MMS, Omnilingual ASR 7B, w2v-BERT 2.0, Data2Vec 2.0, mHuBERT-147, XEUS, SPARC, and Sylber) are cataloged in the [Ecosystem Dashboard (ecosystem.html)](../site_en/ecosystem.html) and [HB-01](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md).

| Encoder Pillar | Core Mechanism / Supervision | Input → Native Rate | Production Role & Downstream Use | Primary Engineering Limit |
|---|---|---|---|---|
| **HuBERT / WavLM** | Offline cluster masked CE + overlap denoising | `16 kHz PCM → 50 Hz` | Phoneme/speaker anchor; Mimi, FocalCodec teacher | Non-streaming, speech-centric, weak on polyphonic music |
| **BEST-RQ / NVIDIA NEST** | Frozen random quantizer + FastConformer `8×` + noise mix | `16 kHz Mel → 12.5–25 Hz` | Multi-million-hour low-cost SSL base (USM/NeMo) | Mostly offline encoding; needs task fine-tuning |
| **Whisper / SenseVoice** | Large-scale weak ASR / 0-param LFR + SAN-M | `16 kHz Mel → 50 / 16.67 Hz` | Noisy accented ASR & classic Audio-LLM front-end | Whisper hard `30 s` zero-pad, non-causal |
| **Qwen3 / 3.5 / 3.8-Omni AuT** | 20M-hour speech + audio, dynamic chunk windows | `16 kHz 128-Mel → 12.5 / 6.25 Hz` | Omni-native low-rate base (3.8 adds FOA spatial) | `6.25 Hz` adds `160 ms` hop; dual-brain in Ch. 6 |
| **OpenBEATs / EAT / MERT·MuQ** | 2D patch iterative VQ / EMA latent pred / CQT+RVQ | `16–24 kHz spec → 25–75 Hz` | Soundscapes, bioacoustics, music & REPA teacher | 2D patching incurs clip/window buffering latency |

<a name="sec-2-3-5"></a>

### 2.3.5 Latent Representation Prediction (EAT) & Music SSL (MERT / MuQ)

Pure speech encoders treat sound as a monophonic 1D stream, whereas rain over guitar or an orchestra is polyphonic across 2D time-frequency space. General-audio encoders therefore slice Mel spectrograms into 2D patches (such as `16×16`) and advance from pixel reconstruction (Audio-MAE) to **chasing an exponential moving average (EMA) teacher in latent space**. **Why can the teacher not update via backprop alongside the student?** If both updated together, they could collude to output all zeros and score zero loss instantly (collapse). Updating the teacher via assignment ($\leftarrow$) at a slow momentum $\eta$ acts like a voltage regulator that blocks that shortcut:

$$
\boldsymbol{\theta}_{\mathrm{tea}}
\leftarrow \eta\, \boldsymbol{\theta}_{\mathrm{tea}} + (1 - \eta)\, \boldsymbol{\theta}_{\mathrm{stu}}
$$

where $\boldsymbol{\theta}_{\mathrm{stu}}$ and $\boldsymbol{\theta}_{\mathrm{tea}}$ are trainable student and stop-gradient teacher weights and $\eta \in (0.99, 0.9999)$ is the EMA decay. On top of this, **EAT** (`arXiv:2401.03497`) applies inverse block masking (keeping scattered patches visible while hiding broad regions) and minimizes element-wise squared error $\|\cdot\|_2^2$ on both masked frames and clip-level pooled vectors (bars $\bar{\mathbf{h}}_t^{\mathrm{tea}}$ denote multi-layer averaged teacher targets):

$$
\mathcal{L}_{\mathrm{EAT}}
= \frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}}
   \left\|\hat{\mathbf{h}}_{t}^{\mathrm{stu}} - \bar{\mathbf{h}}_{t}^{\mathrm{tea}}\right\|_2^2
 + \left\|\hat{\mathbf{g}}^{\mathrm{stu}} - \bar{\mathbf{g}}^{\mathrm{tea}}\right\|_2^2
\tag{2-11}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units & Range |
|---|---|---|---|
| $\boldsymbol{\theta}_{\mathrm{stu}}, \boldsymbol{\theta}_{\mathrm{tea}}$ | State | Trainable student weights and stop-gradient EMA teacher weights | Identical weight tensors; $\boldsymbol{\theta}_{\mathrm{tea}}$ receives no backprop |
| $\eta$ | Control | Teacher EMA momentum decay coefficient | Real scalar $\eta \in (0.99, 0.9999)$, annealed toward `1` |
| $\mathcal{M}$ | Control | Indices of 2D spectrogram patches hidden by inverse block mask | Typical mask ratio `80%`; only visible patches enter student |
| $\hat{\mathbf{h}}_t^{\mathrm{stu}}, \bar{\mathbf{h}}_t^{\mathrm{tea}}$ | State / Target | Student decoder prediction at patch $t$ and teacher top-$K_L$ averaged target (ViT-Base 12L uses $K_L=12$ or top $8$) | Column vectors $\mathbb{R}^{d_a}$ (teacher sees full unmasked spectrogram) |
| $\hat{\mathbf{g}}^{\mathrm{stu}}, \bar{\mathbf{g}}^{\mathrm{tea}}$ | State / Target | Student mean-pooled visible clip projection and teacher global mean target | Column vectors $\mathbb{R}^{d_a}$, enforcing clip-level semantics |
| $\mathcal{L}_{\mathrm{EAT}}$ | Output / Target | Sum of frame-level and utterance-level latent MSE (lower is tighter) | Non-negative dimensionless scalar; balances local + global tasks |

> **30-Second Hand Check**: With typical momentum $\eta = 0.999$, each step mixes only `0.1%` of new student weights into the teacher; after `1,000` steps, $0.999^{1000} \approx \mathbf{0.3677}$ of the initial weights remain, turning the teacher into a slow voltage regulator that smooths gradient jitter. If a masked patch has 4D error `[0.2, -0.1, 0.0, 0.3]` and the clip error is `[0.1, 0.1, -0.1, 0.1]`, frame squared error is $0.2^2 + (-0.1)^2 + 0^2 + 0.3^2 = \mathbf{0.14}$, clip squared error is $0.1^2 + 0.1^2 + (-0.1)^2 + 0.1^2 = \mathbf{0.04}$, and total $\mathcal{L}_{\mathrm{EAT}} = \mathbf{0.18}$.

> **Failure Boundary**: Setting $\eta$ too small (such as `< 0.9`) lets student and teacher quickly collapse together into a constant zero output; dropping the clip-level term $\hat{\mathbf{g}}$ noticeably weakens whole-clip event classification and retrieval.

**Music Self-Supervised Representations: Why Speech SSL Misses Harmony, and How MERT & MuQ Solve It**. Music differs from speech in two structural ways. First, instruments stack overtone series (integer multiples of each note's pitch) along **logarithmic equal-tempered semitones (12 semitones per octave, frequency ratio $2^{1/12}$)**, whereas Mel bands widen dramatically at high frequencies and warp semitone geometry. Second, music layers timbre texture, chord progressions, and multi-bar meter simultaneously. Two primary self-supervised music encoders address this:

- **MERT (`arXiv:2306.00107`)**: Runs **dual acoustic + music-theory teacher masked prediction**. One teacher uses RVQ discrete codes from a pretrained neural audio codec to capture instrument timbre and mix texture; the other uses the **Constant-Q Transform (CQT)**. Whereas STFT slices frequency into equal-Hz bins, CQT slices it geometrically by the piano semitone ratio $2^{1/12}$, so the same chord keeps an identical geometric shape across octaves. Because it unites acoustics with music theory, MERT is also the go-to frozen semantic teacher for representation alignment loss (REPA, aligning generator hidden states to a frozen teacher) in diffusion and flow-matching music generation such as ACE-Step ([Chapter 8](08_music-sfx-av-generation.md)).
- **MuQ & MuQ-MuLan (`arXiv:2501.01108`)**: Removes external codec teachers by running iterative self-supervised **Mel Residual Vector Quantization (Mel-RVQ)** directly on Mel spectrograms, then trains the bilingual English-Chinese music-text contrastive model **MuQ-MuLan** to align genre and mood prompts with whole-track embeddings. Check license boundaries before deployment: some Apache-2.0 music generators condition on non-commercial MuQ-MuLan-large weights by default, which must be stripped or replaced for commercial use (see Chapter 15 and [ecosystem.html](../site_en/ecosystem.html)). For unified cross-modal retrieval over audio, MIDI, and sheet music, connect with **CLaMP 2 / CLaMP 3** (`arXiv:2410.13267`, `2502.10362`, Chapter 8).

<details>
<summary>Further Reading: General-Audio Encoder Lineage (PANNs, AST, Audio-MAE, BEATs, Dasheng, JEPA)</summary>

- **From CNN Baselines to 2D Spectrogram Patching (PANNs → AST → Audio-MAE)**: Convolutional baseline **PANNs** (`arXiv:1912.10211`) and pure-ViT **AST** (`arXiv:2104.01778`) launched 2D Mel spectrogram classification. **Audio-MAE** (`arXiv:2207.06405`) slices a `10 s`, 128-band spectrogram (`1000 × 128`) into `16 × 16` patches ($\lfloor 1000/16 \rfloor = 62$ time columns by $128/16 = 8$ frequency rows = `496` patches), masks `80%`, and feeds ~`100` visible patches into the encoder for pixel reconstruction (powering Chapter 3's SemantiCodec); **Dasheng 1.2B** (`arXiv:2406.06992`) scales this to a billion-parameter soundscape backbone.
- **Discrete Patch Labels (BEATs → OpenBEATs)**: **BEATs** (`arXiv:2212.09058`) uses a two-stage iterative self-distilled tokenizer to map patches into discrete acoustic labels, avoiding wasted capacity on high-frequency white-noise pixel reconstruction (SALMONN pairs Whisper with BEATs as dual towers). **OpenBEATs** (`arXiv:2507.14129`) fully open-sources the pretraining code and multi-domain recipe.
- **Joint-Embedding Prediction & Audio-Text Contrastive Towers**: Sharing EAT's latent-space philosophy, **Audio-JEPA** (`arXiv:2507.02915`) predicts masked patch latents while **WavJEPA** (`arXiv:2509.23238`) performs joint-embedding prediction directly in raw-waveform latent space. Dual-tower audio-text model **CLAP** (`arXiv:2206.04769`, `2211.06687`) anchors zero-shot sound retrieval and Chapter 15 evaluation metrics.

</details>

---

<a name="sec-2-4"></a>

## 2.4 Five Cross-Modal Projector Families & Frame-Rate Compression

Once an encoder outputs continuous `50 Hz` (Whisper, WavLM) or `12.5 Hz` (AuT) features $\mathbf{H}_a \in \mathbb{R}^{B \times T' \times d_a}$, why must we still insert a cross-modal adapter $g_{\mathrm{conn}}(\cdot)$ before the LLM? A **10-minute recording (`600 s` plus `128` text tokens)** on a 32-layer, $H_{\mathrm{kv}}=8$, $d_h=128$, BF16 backbone (`128 KiB` KV per token, matching `E02-16`) settles the question immediately. Raw `50 Hz` features inject `30,000` audio tokens, generating `9.08 × 10^8` self-attention pairs per layer and **`3,766.0 MiB`** of KV cache. Compressing `4×` to `12.5 Hz` cuts this to `7,500` tokens, slashing attention pairs by **`15.6×`** and KV cache to **`953.5 MiB`**—still `5×` longer than the ~`1,500` text tokens of the spoken transcript.

![Figure 97: Output tensor shapes and token counts when a 10 s 50 Hz speech clip passes through five cross-modal adapter families](../figures_en/fig97_concept_five_adapters.png)

*How to read Figure 97: What to look at—five vertical branches pass the exact same `10 s`, 25-character utterance (`(B, 500, d_a) @ 50 Hz`) through five adapter families. How to group them—columns 1–2 apply fixed-clock `4×` compression (exact `125 tokens @ 12.5 Hz`), columns 3–4 push token count toward transcript length (`~30` and `~25 tokens`), and column 5 keeps audio outside self-attention (`0` new prefix tokens). What claim it proves—no single adapter wins everywhere; selection explicitly trades off frame-level timing precision, long-audio KV memory, and deep cross-modal reasoning.*

<a name="sec-2-4-1"></a>

### 2.4.1 Fixed-Clock Workhorses: Frame-Stacking MLP & Strictly Causal Strided Conv1D

Two straightforward architectures shorten `(B, 500, d_a)` along time by factor $r$. The first is a **frame-stacking MLP** (SLAM-ASR `arXiv:2402.08846` uses $r=5$, Voxtral Realtime's exit uses $r=4$, Ultravox uses $r=8$ to reach `6.25 Hz`), which packs every $r$ consecutive frames into an $r d_a$-dim vector and passes it through a two-layer MLP to reach $d_{\mathrm{llm}}$:

$$
\mathbf{Z}_a^{\mathrm{mlp}}
= \sigma\!\left(\operatorname{Reshape}\!\left(\mathbf{H}_a,\, [B, \lceil T'/r \rceil, r d_a]\right)\mathbf{W}_1 + \mathbf{b}_1\right)\mathbf{W}_2 + \mathbf{b}_2
$$

where $\mathbf{H}_a \in \mathbb{R}^{B\times T'\times d_a}$ is the input audio tensor, $\mathbf{W}_1 \in \mathbb{R}^{(r d_a)\times d_{\mathrm{mid}}}$ and $\mathbf{W}_2 \in \mathbb{R}^{d_{\mathrm{mid}}\times d_{\mathrm{llm}}}$ are the two linear weights, and $\sigma(\cdot)$ is an activation such as GELU or ReLU.

The second is a **strided 1D convolution (Conv1D)**: a sliding weighted window of width $k$ averages $k$ input frames into one output step and hops right by $r$ frames. Setting $k > r$ (e.g., $k=5, r=4$) overlaps adjacent windows so brief consonants are not sliced in half, while $p_L = k-1, p_R = 0$ enforces strict causality. Output length $T_a = \lfloor(T'+p_L+p_R-k)/r\rfloor + 1$ has a simple geometric meaning: padded length minus kernel width $k$ is the remaining slack to slide rightward, dividing by stride $r$ counts hops, and adding `+1` counts the starting position:

$$
\mathbf{Z}_a^{\mathrm{conv}}[b, t, o]
= b_o + \sum_{c=1}^{d_a}\sum_{u=0}^{k-1} W_{\mathrm{conv}}[o, c, u]\, \mathbf{H}_a^{\mathrm{pad}}[b,\, r t + u,\, c], \qquad
T_a = \left\lfloor \frac{T' + p_L + p_R - k}{r} \right\rfloor + 1
\tag{2-12}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units & Range |
|---|---|---|---|
| $\mathbf{H}_a, \mathbf{H}_a^{\mathrm{pad}}$ | Input | Encoder features and time-padded tensor with $(p_L, p_R)$ zeros | $\mathbf{H}_a \in \mathbb{R}^{B \times T' \times d_a}$, $\mathbf{H}_a^{\mathrm{pad}} \in \mathbb{R}^{B \times (T' + p_L + p_R) \times d_a}$; $T'=500$ at 10 s `50 Hz` |
| $B, b, t, o, c, u$ | State | Batch size and indices: item, output step, out/in channel, tap | $b \in \{0,\dots,B-1\}$, $t \in \{0,\dots,T_a-1\}$, $o \in \{1,\dots,d_{\mathrm{llm}}\}$, $c \in \{1,\dots,d_a\}$, $u \in \{0,\dots,k-1\}$ |
| $r, k, p_L, p_R$ | Control | Subsampling stride, conv kernel width, and left/right zero-pad | Positive integers ($p_L, p_R \ge 0$); strict causal sets $p_L = k - 1, p_R = 0$ |
| $\mathbf{W}_{\mathrm{conv}}, b_o$ | Control | Multi-channel 1D conv weights and scalar bias for output channel $o$ | $\mathbf{W}_{\mathrm{conv}}\in\mathbb{R}^{d_{\mathrm{llm}}\times d_a \times k}$, $b_o \in \mathbb{R}$ |
| $\mathbf{Z}_a, T_a$ | Output / Target | Audio sequence aligned to LLM embedding space and output length | $\mathbb{R}^{B \times T_a \times d_{\mathrm{llm}}}$; $r=4$ compresses `50 Hz` to `12.5 Hz` |

> **30-Second Hand Check (`E02-12`)**:
>
> - **(1) Parameter budget** (Whisper-large-v3 to an 8B LLM: $d_a=1{,}280, d_{\mathrm{mid}}=d_{\mathrm{llm}}=4{,}096$):

| Adapter Design | Parameter Formula | Total Parameters |
|---|---|---:|
| Frame-Stack MLP ($r=4$) | $(4\times 1{,}280)\times 4{,}096 + 4{,}096^2 + 2\times 4{,}096$ | **`37.8M`** (`58.7M` at $r=8$) |
| Strided Conv1D ($k=5$) | $5\times 1{,}280\times 4{,}096 + 4{,}096$ | **`26.2M`** |

> - **(2) Strict causality & tail flushing**: At $T'=500$ with causal $k=5, r=4, p_L=4, p_R=0$, Eq. `(2-12)` gives $T_a = \lfloor(500+4-5)/4\rfloor + 1 = \mathbf{125}$ tokens. For $T'=100$, output length is `25` steps and injecting `+10.0` at $t\ge 41$ produces exact **`0.0`** drift across steps `0–10`. Because step 24 stops at input index `96` rather than the final index `99`, setting `flush_tail=True` right-pads $(1 - T') \bmod r = 1$ zero so a final step 25 spans raw indices `96–99` plus the trailing pad at `100` (where `1 - T'` comes from aligning the last index $T'-1$ modulo $r$), yielding `26` steps. Audio features need not enter only at Layer 0 either: a [mid-layer speech alignment study](https://arxiv.org/html/2612.14970v1) used ridge regression to project speech into intermediate frozen LLM layers, though optimal injection depth must be measured per backbone.

> **Failure Boundary**: Hard frame-stacking splits brief consonants that straddle group boundaries; during chunked streaming, a causal strided Conv1D must persist a $(k-1)$-frame ring buffer and global stride phase across chunks, or independent chunk calls reset phase and inject seam artifacts.

<a name="sec-2-4-2"></a>

### 2.4.2 Window-Level Q-Former Cross-Attention Resampler

For long-recording summarization, even a fixed `12.5 Hz` clock remains long. Here we make our first leap from self-attention to **cross-attention**: instead of audio frames querying themselves, a small bank of fixed learnable "question vectors" $\mathbf{Q}$ queries keys $\mathbf{K}$ and values $\mathbf{V}$ projected from audio, compressing long spans into fixed-size summaries (following BLIP-2 `arXiv:2301.12597` and Flamingo `arXiv:2204.14198`). To keep global queries from diluting over long audio, **SALMONN** (`arXiv:2310.13289` §4.1) partitions one utterance into $M_w = \lceil T'/W \rceil$ local windows ($W=17$ frames, `0.34 s` at `50 Hz`, reported as ~`0.33 s`), runs cross-attention per window, and concatenates outputs in order (evaluated in parallel across batch $B$):

$$
\begin{aligned}
\mathbf{Z}_a^{(w)}
&= \operatorname{Softmax}\!\left(\frac{\mathbf{Q}\left(\mathbf{H}_a^{(w)}\mathbf{W}_K\right)^\top}{\sqrt{d_q}}\right)
   \left(\mathbf{H}_a^{(w)}\mathbf{W}_V\right)\mathbf{W}_O \in \mathbb{R}^{N_q \times d_{\mathrm{llm}}}, \\
\mathbf{Z}_a
&= \operatorname{Concat}_{w=1}^{M_w}\!\left(\mathbf{Z}_a^{(w)}\right) \in \mathbb{R}^{(M_w N_q) \times d_{\mathrm{llm}}}
\end{aligned}
\tag{2-13}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units & Range |
|---|---|---|---|
| $W, M_w$ | Control / State | Frames per local window and total partitioned windows | $M_w = \lceil T'/W \rceil$; short final window is zero-padded and masked |
| $\mathbf{H}_a^{(w)}$ | Input | Single-sample audio encoder slice for time window $w$ | Matrix $\mathbb{R}^{W \times d_a}$ (evaluated in parallel across batch $B$) |
| $\mathbf{Q}, N_q, d_q$ | Control | Shared learnable query matrix, queries per window, query dim | $\mathbf{Q} \in \mathbb{R}^{N_q \times d_q}$ (SALMONN uses $N_q = 1, d_q = 768$) |
| $\mathbf{W}_K, \mathbf{W}_V, \mathbf{W}_O$ | Control | Key, value, and output linear projection matrices | $\mathbf{W}_K,\mathbf{W}_V\in\mathbb{R}^{d_a\times d_q}$, $\mathbf{W}_O\in\mathbb{R}^{d_q\times d_{\mathrm{llm}}}$ |
| $\mathbf{Z}_a, \mathbf{Z}_a^{(w)}$ | Output / Target | Concatenated low-rate audio summaries for one utterance | Single sample $\mathbb{R}^{(M_w N_q) \times d_{\mathrm{llm}}}$ (batched $\mathbb{R}^{B \times T_a \times d_{\mathrm{llm}}}$, $T_a = M_w N_q$) |

> **30-Second Hand Check (`E02-13`)**: On our `10 s`, `50 Hz` (`500`-frame) anchor with $W = 17$ and $N_q = 1$, we obtain $M_w = \lceil 500/17 \rceil = \mathbf{30}$ tokens (effective `3.0 Hz`). In `E02-13`, `102` frames compress to $102/17 = \mathbf{6}$ tokens (`17.0×` compression), and the 17 Softmax weights in window 0 sum to exact **`1.0`**. Under our shared anchor ($d_a=1280, d_q=768, d_{\mathrm{llm}}=4096$), the three projection matrices total only about **`5.1M`** parameters.

> **Failure Boundary**: Once window span exceeds `0.3 s` with a single query $N_q=1$, timestamps of rapid syllables inside the window irreversibly blur together—preventing word-level alignment or millisecond barge-in—while long silences still emit mechanical empty-window tokens on a fixed clock.

<a name="sec-2-4-3"></a>

### 2.4.3 CIF / C-Former Content-Adaptive Soft Integration Water Level

To skip silence without spending tokens while allocating more tokens to fast speech, **Continuous Integrate-and-Fire (CIF)** (`arXiv:1905.11235`) and **X-LLM C-Former** (`arXiv:2305.04160`) introduce a simple water-cup rule. Indexing frames from 0 ($t \in \{0, \dots, T'-1\}$), a lightweight head predicts each frame's weight $\alpha_t = \sigma(\mathbf{w}_\alpha^\top \mathbf{h}_t + b_\alpha) \in (0,1)$ (near `0` on silence, larger on speech) and pours it into an accumulator $a$. The algorithm runs in three steps: (1) **accumulate** while below threshold $\beta_{\mathrm{cif}}$ (typically `1.0`); (2) **split and fire** once $a + \alpha_t \ge \beta_{\mathrm{cif}}$, splitting $\alpha_t$ into the cup-filling piece $\alpha_{t,1}$ and overflow $\alpha_{t,2}$ (dividing by $\beta_{\mathrm{cif}}$ computes a proper weighted average because total cup weight equals $\beta_{\mathrm{cif}}$); (3) **conserve total weight** across the whole utterance:

$$
\begin{aligned}
\text{if } a + \alpha_t < \beta_{\mathrm{cif}}: \quad
  & a \leftarrow a + \alpha_t, \qquad \mathbf{c} \leftarrow \mathbf{c} + \alpha_t \mathbf{h}_t, \\
\text{if } a + \alpha_t \ge \beta_{\mathrm{cif}}: \quad
  & \alpha_{t,1} = \beta_{\mathrm{cif}} - a, \qquad \alpha_{t,2} = \alpha_t - \alpha_{t,1}, \\
  & \mathbf{z}_j = \frac{1}{\beta_{\mathrm{cif}}}\mathbf{W}_p\left(\mathbf{c} + \alpha_{t,1}\mathbf{h}_t\right), \quad
    a \leftarrow \alpha_{t,2}, \quad \mathbf{c} \leftarrow \alpha_{t,2}\mathbf{h}_t
\end{aligned}
\tag{2-14}
$$

Here $\mathbf{h}_t$ is frame $t$'s feature vector and $a, \mathbf{c}$ are the water-level and feature accumulators; after scanning all $T'$ frames, exact weight conservation links emitted count $\tilde{L}$ and residual water level $a_{\mathrm{rem}}$:

$$
\tilde{L}\,\beta_{\mathrm{cif}} + a_{\mathrm{rem}} = \sum_{t=0}^{T'-1} \alpha_t, \qquad
\tilde{L} = \left\lfloor \frac{1}{\beta_{\mathrm{cif}}}\sum_{t=0}^{T'-1} \alpha_t \right\rfloor
$$

where $\tilde{L}$ is the total emitted token count and $a_{\mathrm{rem}} \in [0, \beta_{\mathrm{cif}})$ is the leftover water at utterance end; full symbol roles appear below:

| Symbol | Role | Plain-English Meaning | Dimensions, Units & Range |
|---|---|---|---|
| $\mathbf{h}_t, T'$ | Input | Frame-$t$ encoder column vector and total frame count ($t \in \{0,\dots,T'-1\}$) | Column vector $\mathbf{h}_t \in \mathbb{R}^{d_a}$, $T' \in \mathbb{Z}_{+}$ |
| $\mathbf{w}_\alpha, b_\alpha, \sigma(\cdot)$ | Control | Weight-head parameters and logistic sigmoid gate (distinct from Eq. `2-12`) | $\mathbf{w}_\alpha \in \mathbb{R}^{d_a}$, $b_\alpha \in \mathbb{R}$, $\sigma(x)=(1+e^{-x})^{-1}\in(0,1)$ |
| $\alpha_t$ | State | Predicted information density of frame $t$ (near zero on silence) | Real scalar $\in (0, 1)$, via $\alpha_t = \sigma(\mathbf{w}_\alpha^\top \mathbf{h}_t + b_\alpha)$ |
| $\beta_{\mathrm{cif}}$ | Control | Full-cup water-level threshold triggering one emission | Positive real scalar, standard value $\beta_{\mathrm{cif}} = 1.0$ |
| $a, \mathbf{c}$ | State | Scalar accumulated water level and weighted feature accumulator | $a \in [0, \beta_{\mathrm{cif}})$, $\mathbf{c} \in \mathbb{R}^{d_a}$ (init zero); split $\alpha_{t,1} + \alpha_{t,2} = \alpha_t$ |
| $\mathbf{W}_p, \mathbf{z}_j, j$ | Control / Output | Left-multiplied output projection, $j$-th emitted vector, emission index | $\mathbf{W}_p \in \mathbb{R}^{d_{\mathrm{llm}}\times d_a}$ (~`5.2M` params), $\mathbf{z}_j \in \mathbb{R}^{d_{\mathrm{llm}}}$, $j \in \{1,\dots,\tilde{L}\}$ |
| $\tilde{L}, a_{\mathrm{rem}}$ | Output / Target | Total emitted token count and final residual water level | Satisfies $\tilde{L}\beta_{\mathrm{cif}} + a_{\mathrm{rem}} \equiv \sum_{t=0}^{T'-1} \alpha_t$ (exact `0` error) |

> **30-Second Hand Check (6-Frame Water-Level Trace)**: For weights `[0.10, 0.45, 0.65, 0.10, 0.55, 0.50]` and $\beta_{\mathrm{cif}} = 1.0$, every frame aligns cell-by-cell with panel (b) of Figure 2-SVG:

| Frame $t$ | Weight $\alpha_t$ | Incoming $a$ | Sum $a+\alpha_t$ | Action & Split ($\alpha_{t,1} / \alpha_{t,2}$) | Carry $a$ |
|---:|---:|---:|---:|---|---:|
| `0` | `0.10` | `0.00` | `0.10` | Accumulate | `0.10` |
| `1` | `0.45` | `0.10` | `0.55` | Accumulate | `0.55` |
| **`2`** | `0.65` | `0.55` | **`1.20`** | **Fire $\mathbf{z}_1$** (split `0.45 / 0.20`) | `0.20` |
| `3` | `0.10` | `0.20` | `0.30` | Accumulate (skips short pause) | `0.30` |
| `4` | `0.55` | `0.30` | `0.85` | Accumulate | `0.85` |
| **`5`** | `0.50` | `0.85` | **`1.35`** | **Fire $\mathbf{z}_2$** (split `0.15 / 0.35`) | **`0.35`** |

Conservation check: total weight `2.35 = 2 × 1.0 + 0.35`, error strictly `0.0`. During training, a quantity loss $\mathcal{L}_{\mathrm{qua}} = |\sum_{t=0}^{T'-1} \alpha_t - L_{\mathrm{target}}|$ aligns emissions to ground-truth transcript length, compressing our 10 s, 25-character utterance adaptively to **`~25 tokens`**.

<details data-pdf-mode="open-compact">
<summary>Derivation: While-Loop Weight Conservation When the Firing Threshold Is Below 1 and a Frame Fires Multiple Times</summary>

If $\beta_{\mathrm{cif}} < 1.0$, a single frame can satisfy $a + \alpha_t \ge 2\beta_{\mathrm{cif}}$ and fire multiple times. In `ssl_kmeans_projector.py`, a `while` loop deducts $\beta_{\mathrm{cif}}$ repeatedly: if frame $t$ fires $m_t \ge 0$ times, each firing removes exactly $\beta_{\mathrm{cif}}$ from the cumulative weight pool and carries $a' = \alpha_t - (\beta_{\mathrm{cif}} - a) - (m_t - 1)\beta_{\mathrm{cif}}$ into the next step.

Summing over all frames $t = 0, \dots, T'-1$, intermediate water levels telescope and cancel, leaving the exact invariant $\bigl(\sum_{t=0}^{T'-1} m_t\bigr)\beta_{\mathrm{cif}} + a_{\mathrm{rem}} = \sum_{t=0}^{T'-1} \alpha_t$, where $0 \le a_{\mathrm{rem}} < \beta_{\mathrm{cif}}$ uniquely determines $\tilde{L} = \lfloor (\sum_{t=0}^{T'-1} \alpha_t)/\beta_{\mathrm{cif}} \rfloor$.

</details>

![Figure 2-SVG: CIF soft-integration water level and multi-stage frame-rate compression chain](../figures_en/svg/svg_ch02_cif_waterlevel.svg)

*How to read Figure 2-SVG: What to look at—top panel (a) traces `10 s` speech (`160,000` samples) through STFT to `100 Hz` Log-Mel (`1,000` frames) and `2×` conv to a `50 Hz` encoder (Whisper anchor, `500` frames), then branches in parallel into a `4×` fixed-stride adapter (`12.5 Hz`, `125` frames) and CIF soft integration (skipping silence down to `~25 tokens`)—note the two paths are parallel alternatives, not chained. Bottom panel (b) replays the 6-frame hand trace. How to read it—x-axis indexes frames $t=0\text{–}5$, y-axis shows water level $a+\alpha_t$, red dashed line marks $\beta_{\mathrm{cif}}=1.00$, cyan = carry-over, purple/gray = increment, green = full-cup fire, orange dashed = overflow $\alpha_{t,2}$. What it proves—visually confirms Eq. `(2-14)` firing $\mathbf{z}_1$ at `t=2` (`1.20`, carry `0.20`) and $\mathbf{z}_2$ at `t=5` (`1.35`, residual `0.35`), skipping silence while obeying `2 × 1.00 + 0.35 = 2.35`.*

> **Failure Boundary**: At inference time without transcript-length supervision, even a tiny `0.01` positive bias on silent frames under heavy noise or long pauses accumulates across `100` frames (`2 s`) to cross $\beta_{\mathrm{cif}}$ and emit hallucinated "ghost tokens."

<a name="sec-2-4-4"></a>

### 2.4.4 Gated Cross-Attention & 10-Minute Audio KV Memory Ledger

The first four adapter families all prepend audio tokens into text self-attention. For recordings lasting tens of minutes, **Audio Flamingo 1 / 2** (`arXiv:2402.01831`, `2503.03983`) follow Flamingo's **Gated Cross-Attention (`XATTN-Dense`)**, holding audio features $\mathbf{Z}_a$ outside self-attention and injecting them into interleaved text layers $\mathbf{X}_{\mathrm{txt}}^{(l)}$ through a scalar gate $\tanh(\gamma_l)$. Wrapping $\gamma_l$ inside $\tanh$ rather than multiplying by $\gamma_l$ directly preserves cold-start identity at $\tanh(0)=0$ while gently capping injection strength inside $(-1, 1)$ so audio never overwhelms a frozen LLM backbone:

$$
\mathbf{Y}_{\mathrm{txt}}^{(l)}
= \mathbf{X}_{\mathrm{txt}}^{(l)}
+ \tanh(\gamma_l)\,
  \operatorname{Softmax}\!\left(\frac{\left(\mathbf{X}_{\mathrm{txt}}^{(l)}\mathbf{W}_Q\right)\left(\mathbf{Z}_a\mathbf{W}_K\right)^\top}{\sqrt{d_k}}\right)
  \left(\mathbf{Z}_a\mathbf{W}_V\right)\mathbf{W}_O
\tag{2-15}
$$

> **Symbol Key**: Here $\mathbf{X}_{\mathrm{txt}}^{(l)}, \mathbf{Y}_{\mathrm{txt}}^{(l)} \in \mathbb{R}^{B \times L_{\mathrm{txt}} \times d_{\mathrm{llm}}}$ are layer-$l$ text hidden states before and after injection, and $\mathbf{Z}_a \in \mathbb{R}^{B \times T_a \times d_{\mathrm{llm}}}$ is the external audio context (evaluated per batch item). Projection matrices satisfy $\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V \in \mathbb{R}^{d_{\mathrm{llm}} \times d_k}$ and $\mathbf{W}_O \in \mathbb{R}^{d_k \times d_{\mathrm{llm}}}$ (at $d_k = d_{\mathrm{llm}} = 4{,}096$, totaling ~**`67.1M`** parameters), and $\gamma_l \in \mathbb{R}$ is a learnable scalar gate. At $\gamma_l = 0$, $\tanh(0)=0$ yields exact identity (`E02-15` reports `0.0` drift; opening to $\gamma=0.8$ gives $\tanh(0.8)\approx 0.6640$, max hidden shift `0.43639`, attention shape `8 × 25`).

> **Failure Boundary**: Initializing $\gamma_l$ to a large nonzero value on a frozen LLM immediately floods pretrained text hidden states with unaligned cross-attention noise and destabilizes gradients; furthermore, external one-way cross-attention inserted only in interleaved layers limits multi-turn interleaved audio-text reasoning compared with full prefix self-attention.

Why does external cross-attention slash 10-minute compute by **`929.7×`**? Expanding the square of prefix concatenation exposes the exact reason—external cross-attention completely eliminates the quadratic audio self-interaction term **$T_a^2$** ($9\times 10^8$ at 30,000 frames), leaving only text self-attention plus text-to-audio cross-attention:

$$
C_{\mathrm{prefix}} = (L_{\mathrm{txt}} + T_a)^2 = L_{\mathrm{txt}}^2 + 2 L_{\mathrm{txt}} T_a + T_a^2, \qquad
C_{\mathrm{xattn}} = L_{\mathrm{txt}}^2 + L_{\mathrm{txt}}\, T_a
$$

where $L_{\mathrm{txt}}$ is text length and $T_a = T'/r$ is the $r\times$-compressed audio length. For prefix adapters, KV memory and quadratic compute relative to raw `50 Hz` length $T'$ follow one clean scaling law:

$$
\frac{\mathrm{KV}_{\mathrm{raw}}}{\mathrm{KV}_{r}}
= \frac{T' + L_{\mathrm{txt}}}{T'/r + L_{\mathrm{txt}}} \xrightarrow{T' \gg L_{\mathrm{txt}}} r, \qquad
\frac{C_{\mathrm{raw}}}{C_{r}}
= \frac{(T' + L_{\mathrm{txt}})^2}{(T'/r + L_{\mathrm{txt}})^2} \xrightarrow{T' \gg L_{\mathrm{txt}}} r^2
\tag{2-16}
$$

> **Symbol Key**: Here $C_{\mathrm{raw}} = (T' + L_{\mathrm{txt}})^2$ and $C_r = (T'/r + L_{\mathrm{txt}})^2$ are single-layer self-attention pair counts before and after $r\times$ prefix compression, and $\mathrm{KV}_{\mathrm{raw}} / \mathrm{KV}_r$ is the corresponding backbone KV-cache ratio. Prefix compression by $r\times$ buys linear $r\times$ KV savings and quadratic $r^2\times$ compute savings; external cross-attention locks backbone self-attention KV at $L_{\mathrm{txt}}$, though production budgets must still include static external audio KV—for instance, 8 cross-attention layers in a 32-layer backbone still hold $\frac{8}{32} \times 937.5 = \mathbf{234.4\ \mathrm{MiB}}$ for `7,500` frames during prefill.

The table below summarizes `E02-16`'s full ledger for a **10-minute recording (`600 s`, 50 Hz front-end, $L_{\mathrm{txt}}=128$, `128 KiB` KV per token)**:

| Adapter Scheme (10-Minute Audio) | Audio Tokens / Rate | Attention Pairs | Compute Cut vs. 50 Hz | Backbone Self-Attn KV (MiB) |
|---|---|---|---|---|
| Uncompressed raw `50 Hz` prefix | `30,000` (`50.0 Hz`) | `9.08 × 10^8` | `1.0×` | `3,766.0` |
| **1. Frame-Stack MLP (`r=4`)** | `7,500` (`12.5 Hz`) | `5.82 × 10^7` | `15.6×` | `953.5` |
| **1b. Frame-Stack MLP (`r=8`)** | `3,750` (`6.25 Hz`) | `1.50 × 10^7` | `60.4×` | `484.8` |
| **2. Strided Conv1D (`s=4`)** | `7,500` (`12.5 Hz`) | `5.82 × 10^7` | `15.6×` | `953.5` |
| **3. Window Q-Former (`W=17`)** | `1,765` (`2.94 Hz`) | `3.58 × 10^6` | `253.3×` | `236.6` |
| **4. CIF / C-Former (Adaptive)** | `2,100` (`~3.5 Hz`) | `4.96 × 10^6` | `182.9×` | `278.5` |
| **5. Gated XATTN (`12.5 Hz` External)** | `7,500` (0 prefix) | **`9.76 × 10^5`** | **`929.7×`** | **`16.0`** (+ external static KV) |

![Figure 12: Per-minute audio token counts and quadratic self-attention compute savings relative to 50 Hz across seven prefix projector schemes](../figures_en/fig12_ch02_projector_compression.png)

*How to read Figure 12: What to look at—panel (a) lists per-minute (`60 s`) audio tokens emitted by each prefix scheme, while panel (b) plots quadratic compute reduction relative to `50 Hz` on a log x-axis. Axes—further left in (a) means more compact; further right in (b) means greater compute savings. What claim it proves—`4×` compression (`12.5 Hz`) saves `16.0×`, `8×` (`6.25 Hz`) saves `64.0×`, and Window Q-Former (`3.0 Hz`) hits `277.8×` (differing from the table's `253.3×` only because the table includes $L_{\mathrm{txt}}=128$). Notably, NVIDIA moved away from external cross-attention in **Audio Flamingo 3** (`arXiv:2507.08128`) back to a plain MLP prefix, because external audio cannot participate in multi-hop deep reasoning and interleaved multimodal turns across every LLM layer (see [Chapter 7](07_audio-understanding-reasoning.md)).*

![Figure 13: Native backbone frame rates versus final LLM interface rates across flagship speech and general-audio encoders](../figures_en/fig13_ch02_audio_encoder_rates.png)

*How to read Figure 13: What to look at—gray bars mark native encoder frame rates and blue bars mark final interface rates fed into the LLM after projection. Axes—x-axis is frame rate ($\mathrm{Hz}$), with the pale-green band highlighting the `12.5 Hz` (`80 ms`) streaming omni-modal sweet spot. What claim it proves—whether pairing a native `50 Hz` encoder with a `4×` adapter (Whisper, Voxtral Realtime) or using native `8×` convolutions (Qwen3-Omni AuT, FastConformer), real-time interfaces converge on `12.5 Hz`, while Ultravox and Qwen3.5-Omni push down to `6.25 Hz` for ultra-long contexts at the cost of a `160 ms` single-step buffer.*

> **Omni-Modal Bridge Note**: Inside an omni-modal LLM, these `6.25–25 Hz` auditory encoders merge into the backbone alongside vision encoders—for instance, Qwen3-Omni uses a ~543M Qwen3-VL vision encoder initialized from `SigLIP2-So400m` (`arXiv:2502.14786`), and MiniCPM-o 4.5 uses a SigLIP ViT. Spoken text runs ~`2.5–4 tok/s`, low-rate audio runs `6.25–12.5 tok/s`, and `2 fps` video still produces `130–500 tok/s` even after spatial merging. Cross-rate timeline alignment (TMRoPE) is covered in [Chapter 6 §6.3](06_multistream-omni-architectures.md#sec-6-3), and pretraining gradient balancing in [Chapter 11 §11.4](11_data-engineering-and-multimodal-pretraining.md#sec-11-4).

<a id="omni-mini-1b"></a>

> **Micro-Simulator**: **Omni-Mini Zero-GPU Relay Station 1b / 9 (Day 3 · Front-End Receptive Fields & Frame-Stack Subsampling)**—continuing from [Chapter 0 Station 1a](00_math-foundations.md#omni-mini-1a)'s STFT frames, verify empty bands and causal intervals in `Sim-02` above, run `python3 -m codes.chapters.ch02.chapter02_experiments --exercise E02-05`, and complete `todo_e02_01_empty_mel_bands` and `todo_e02_05_conv_rf_and_waveform_span` in `codes/chapters/ch02/student/stubs.py` (verify with `--mode student --check-student`). Next stop: [Chapter 3 Station 2](03_neural-codecs-tokenizers.md#omni-mini-2) to build a bidirectional discrete audio RVQ codebook.

---

<a name="sec-2-5"></a>

## 2.5 Failure-Boundary Ledger, Engineering Selection & 16 Zero-GPU Exercises (E02-01 – E02-16)

<a name="sec-2-5-1"></a>

### 2.5.1 One-Sentence Falsifiable Failure-Boundary Ledger

| Mechanism Module | One-Sentence Falsifiable Failure Boundary | Engineering Check / Mitigation |
|---|---|---|
| **Mel Scale & Norm** | Mixing HTK unit-peak and Slaney unit-area shifts white-noise high/low mean ratio by `6.5×` (`+8.1 dB`) | Lock one forward/inverse pair & norm; avoid short-FFT dead bands at 128-Mel |
| **Ultra-Low Mel Bands** | Compressing below `8` bands worsens LSD by `> +21 dB`, smearing adjacent formants and harmonics | Keep modern auditory front-ends at `80` or `128` Mel bands |
| **Pseudo-Causal Streaming** | Leaving even one centered conv layer or 1 future attention frame leaks measurable drift when future audio changes | Enforce left pad $p_L=(k-1)d$ end-to-end; persist ring cache & stride phase |
| **Speech-SSL Out-of-Domain** | 1D single-speaker speech SSL (HuBERT/WavLM) hits a structural ceiling on polyphonic music and soundscapes | Pair with OpenBEATs / EAT / MERT·MuQ or adopt multi-domain native AuT |
| **Tapping Top SSL Layer** | The top layer sits under the masked acoustic head and drops phoneme purity (Fig. 11 L8 `89.2%` → L12 `40.6%`) | Probe layers on a dev split or use Eq. `(2-10)` learnable layer fusion |
| **Wide Single-Query Q-Former** | Windows `> 0.3 s` with `1` query irreversibly blend timestamps of multiple transient events inside each window | Use fixed-clock MLP/Conv for live turn-taking; keep Q-Former for long summaries |
| **Unconstrained CIF Inference** | Under heavy noise or long silence, tiny positive $\alpha_t$ biases accumulate past $\beta_{\mathrm{cif}}$ and fire ghost tokens | Add VAD silence gating or an external maximum-length cap |

<a name="sec-2-5-2"></a>

### 2.5.2 Engineering Selection Matrix: Five Starting Configurations

| Target Application | Recommended Front-End & Encoder | Recommended Adapter | Target Rate | Core Trade-Off & Cross-Chapter Link |
|---|---|---|---|---|
| **Accurate Multilingual ASR / LLM-ASR** | Whisper-v3-turbo / SenseVoice / NVIDIA NEST | Frame-Stack MLP (`r=4` or `5`) / LFR | `10–16.7 Hz` | Preserves frame alignment & stable training; decoding in [Ch. 4](04_asr-translation-speaker.md) |
| **General Soundscape & Music QA** | Qwen3/3.5-Omni AuT or Whisper + OpenBEATs / MERT·MuQ | Light MLP / Strided Conv (Window Q-Former for long clips) | `3–12.5 Hz` | Balances speech, acoustics & semitone harmony; music gen in [Ch. 8](08_music-sfx-av-generation.md) |
| **Low-Latency Streaming & Full-Duplex** | Voxtral Realtime causal encoder / causal FastConformer | `4×` Frame-Stack MLP / strict causal strided Conv1D | `12.5 Hz` (`80 ms`) | Zero future lookahead, end-of-group timestamps; full-duplex in [Ch. 9–10](09_full-duplex-dialogue.md) |
| **Long Recordings (10 min – hours)** | Qwen3.5/3.8-Omni AuT (`6.25 Hz`) / chunked sliding window | High-ratio MLP (`r=8`) / Window Q-Former / XATTN | `2.9–6.25 Hz` | Caps quadratic attention & KV memory; serving in [Ch. 14](14_streaming-serving-edge.md) |
| **Discrete Codec Semantic Teacher** | Frozen WavLM / w2v-BERT 2.0 / SenseVoice | Eq. `(2-10)` layer fusion or dev-selected middle layer | `25–50 Hz` | Avoids top-layer acoustic regression dip; distillation in [Ch. 3](03_neural-codecs-tokenizers.md) |

<a name="sec-2-5-3"></a>

### 2.5.3 16 Zero-GPU Exercises: 5 Core Required + 11 Progressive Extensions (`E02-01` – `E02-16`)

Run the commands below from the repository root to reproduce all 16 deterministic experiments on CPU in roughly `0.2 s` (algorithmic kernels live in `codes/chapters/ch02/core/`):

```bash
.venv/bin/python -m codes.chapters.ch02.chapter02_experiments
.venv/bin/python -m codes.chapters.ch02.examples.generate_ch02_audio --check
```

Below are the **5 core required exercises** spanning all four parts of the chapter, followed by a folded drawer preserving all 11 progressive exercises, anchors, and exact reference values.

<a id="e02-01"></a>

#### E02-01 (Core 1): 128-Band HTK/Slaney Empty-Band Trap (`N_fft=256/400/512`) & `N_fft=1024` Fix

**Problem** (hand calculation + zero-GPU check): Set $B_{\mathrm{mel}} = 128$, $f_s = 16\ \mathrm{kHz}$, and passband $[0, 8{,}000]\ \mathrm{Hz}$. Using Eqs. `(2-1)` and `(2-2)`, compute: (1) full base width $W_0 = f_2 - f_0$ of filter 0 under HTK and Slaney; (2) all-zero empty-band counts for both scales at $N_{\mathrm{fft}} \in \{256, 400, 512\}$ ($\Delta f \in \{62.5, 40.0, 31.25\}\ \mathrm{Hz}$); (3) empty-band counts and flat white-noise top-quarter to bottom-quarter mean ratios after zero-padding to $N_{\mathrm{fft}} = 1{,}024$.

<details><summary>Hint</summary>

Band $b$ is non-empty if and only if an integer $k$ satisfies $f_b < k\Delta f < f_{b+2}$. HTK reaches `2840.0237 mel` at `8,000 Hz` (first step `13.8088 Hz`), while Slaney's linear step below `1 kHz` is constant at `23.3828 Hz`.

</details>
<details><summary>Key Step</summary>

Filter 0 full base widths: HTK gives $W_{\mathrm{HTK},0} = \mathbf{27.8901\ \mathrm{Hz}}$, while Slaney gives $W_{\mathrm{Slaney},0} = 2 \times 23.3828 = \mathbf{46.7655\ \mathrm{Hz}}$.

</details>
<details><summary>Final Answer</summary>

For `N_fft = 256 / 400 / 512 / 1024`, HTK empty bands are **`14 / 4 / 1 / 0`** and Slaney empty bands are **`13 / 0 / 0 / 0`**. Zero-padding to `1024` ($\Delta f = \mathbf{15.625\ \mathrm{Hz}}$) clears all empty bands; white-noise top/bottom quarter mean ratios are **`1.001×`** (Slaney) and **`6.525×`** (HTK).

</details>

<a id="e02-05"></a>

#### E02-05 (Core 2): Qwen3.5-Omni AuT 4-Stage 2D Mel Subsampling (`16×`) & Waveform Receptive Field

**Problem** (hand calculation + verification): An ultra-low-rate front-end (Qwen3.5/3.8-Omni AuT `6.25 Hz` mode) stacks **4 centered 2D layers `Conv2D(k=(3,3), s=(2,2), d=(1,1))`** on `100 Hz` Mel spectrograms (`16 kHz` PCM, $N_{\mathrm{win}}=400, H=160$). Using Eq. `(2-5)`, compute: (1) cumulative stride $S_4$, output frame rate, and hop in milliseconds; (2) 2D Mel receptive fields $(R_{4,t}, R_{4,f})$; (3) raw waveform sample span $R_{\mathrm{wav}}$, duration in milliseconds, and overlap between adjacent tokens.

<details><summary>Hint</summary>

Preceding cumulative strides are $1, 2, 4, 8$; convert to waveform span via $R_{\mathrm{wav}} = N_{\mathrm{win}} + (R_{\mathrm{mel}} - 1)H$ without omitting the extra `240` samples (`15 ms`) from the first window.

</details>
<details><summary>Key Step</summary>

$S_4 = 2^4 = \mathbf{16} \Rightarrow \mathbf{6.25\ \mathrm{Hz}}$ (hop **`160.0 ms`** = `2,560` samples); both Mel receptive fields equal $R_{4,t} = R_{4,f} = 1 + 2(1+2+4+8) = \mathbf{31}$.

</details>
<details><summary>Final Answer</summary>

Waveform receptive field is $R_{\mathrm{wav}} = 400 + 30 \times 160 = \mathbf{5{,}200}$ samples (**`325.0 ms`**); adjacent `6.25 Hz` tokens overlap by $325.0 - 160.0 = \mathbf{165.0\ \mathrm{ms}}$.

</details>

<a id="e02-10"></a>

#### E02-10 (Core 3): wav2vec 2.0 Masked Contrastive InfoNCE & Orthogonal Collapse Limit

**Problem** (hand calculation + verification): Using Eq. `(2-7)` with $N_{\mathrm{neg}} = 3$ and $\kappa = 0.1$, compute the loss in `nats` for two cases: (1) context-to-positive cosine `1.0` and all 3 negatives `0.0`; (2) all positive and negative cosines `0.0`, checking the discrepancy against $\ln(1 + N_{\mathrm{neg}})$.

<details><summary>Hint</summary>

Divide cosine similarities by $\kappa = 0.1$ before applying Softmax negative log-likelihood in natural log units (`nats`).

</details>
<details><summary>Key Step</summary>

Under perfect alignment, scaled logits are `(10, 0, 0, 0)`, giving loss $\ln(1 + 3e^{-10}) \approx \mathbf{0.000136\ \mathrm{nats}}$.

</details>
<details><summary>Final Answer</summary>

The all-orthogonal limit equals $\ln 4 \approx \mathbf{1.386294\ \mathrm{nats}}$, matching the closed-form reference with exact **`0.0`** discrepancy.

</details>

<a id="e02-14"></a>

#### E02-14 (Core 4): CIF Adaptive Silence Skipping & Exact Weight Conservation

**Problem** (hand calculation + verification): Given $T' = 10$ frame weights $\boldsymbol{\alpha} = [0.05, 0.05, 0.05, 0.40, 0.50, 0.30, 0.05, 0.05, 0.60, 0.70]$ and threshold $\beta_{\mathrm{cif}} = 1.0$, trace accumulator $a$ via Eq. `(2-14)` to find total weight, emitted token count, firing frame indices, residual weight, and conservation error.

<details><summary>Hint</summary>

Whenever the sum crosses `1.0`, carry overflow $\alpha_{t,2} = a + \alpha_t - 1.0$ into the next step, then check $\tilde{L}\cdot 1.0 + a_{\mathrm{rem}} = \sum \alpha_t$.

</details>
<details><summary>Key Step</summary>

The first 3 silent frames sum to `0.15`; `t = 4` hits `1.05` and fires first (carry `0.05`); `t = 5–7` reach `0.45`; `t = 8` hits `1.05` and fires second (carry `0.05`); final frame `t = 9` leaves **`0.75`**.

</details>
<details><summary>Final Answer</summary>

Total weight is **`2.75`**, emitting **$\tilde{L} = 2$** tokens at indices **`[4, 8]`**, with tail residual **`0.75`** ($2 \times 1.0 + 0.75 = 2.75$, conservation error **`0.0`**).

</details>

<a id="e02-16"></a>

#### E02-16 (Core 5): Chapter Capstone—10-Minute Audio Compute & KV Cache Ledger Across Five Adapters

**Problem** (hand math + system check): A `10 min` (`600 s`) recording passes through a `50 Hz` encoder and joins $L_{\mathrm{txt}} = 128$ text tokens on a 32-layer, $H_{\mathrm{kv}}=8$, $d_h=128$, FP16 backbone (`128 KiB = 0.125 MiB` per token). Using Eq. `(2-16)`, compute audio tokens, attention reduction ratio, and backbone self-attention KV (`MiB`) for raw `50 Hz`, `4×` MLP (`12.5 Hz`), Window Q-Former (`W=17, N_q=1`), and external Gated XATTN (`12.5 Hz`).

<details><summary>Hint</summary>

Under external cross-attention, backbone self-attention holds only the $L_{\mathrm{txt}}=128$ text tokens, while the `7,500` audio tokens appear only in the cross term $L_{\mathrm{txt}} T_a$.

</details>
<details><summary>Key Step</summary>

Raw `50 Hz` baseline: `30,000` audio tokens, total length `30,128`, **`9.08 × 10^8`** attention pairs, **`3,766.0 MiB`** KV. `4×` MLP: `7,500` audio tokens, **`5.82 × 10^7`** pairs (**`15.6×`** cut), **`953.5 MiB`** KV.

</details>
<details><summary>Final Answer</summary>

Window Q-Former keeps $\lceil 30{,}000/17 \rceil = \mathbf{1{,}765}$ tokens (**`253.3×`** cut, **`236.6 MiB`** KV); Gated XATTN needs just `976,384` pairs (**`929.7×`** cut) and locks backbone self-attention KV at **`16.0 MiB`**.

</details>

<details>
<summary>Extended Exercises: Remaining 11 Progressive Experiments and Reference Solutions (E02-02–04, E02-06–09, E02-11–13, E02-15)</summary>

<a id="e02-02"></a>

#### E02-02: Periodic Hann STFT WOLA Perfect Reconstruction & Frequency Grid

**Problem**: Generate 80 frames of a voiced vowel trajectory at $f_s = 16\ \mathrm{kHz}$ ($N = 13{,}040$ samples) and run periodic Hann STFT and WOLA iSTFT ($N_{\mathrm{fft}}=400, H=160$, [Chapter 0 Eqs. 0-7–0-8](00_math-foundations.md#sec-0-2-1)). Find the complex spectrogram shape, maximum interior error on `[400, N-400)`, and bin spacing $\Delta f$ for $N_{\mathrm{fft}} \in \{256, 512, 1024\}$.

<details><summary>Hint and Reference Answer</summary>

Non-negative bins equal $400/2+1 = 201$, giving shape **`201 × 80`**; pointwise squared-window normalized interior error is **`3.33 × 10^-16`**; $\Delta f = f_s / N_{\mathrm{fft}}$ equals **`62.50 Hz`**, **`31.25 Hz`**, and **`15.625 Hz`** (script prints `15.62 Hz`).

</details>

<a id="e02-03"></a>

#### E02-03: Orthogonal DCT-II Matrix & 39-Dim MFCC Covariance Decorrelation

**Problem**: Extract 40-band log-Mel features from `E02-02`'s 80 frames, build the $40 \times 40$ orthonormal DCT-II matrix, and stack the first 13 static cepstra with $\Delta, \Delta^2$ ($W_\Delta = 2$) into 39-dim MFCCs. Verify orthogonality error, output shape, and the drop in off-diagonal covariance ratio $\rho_{\mathrm{off}}$.

<details><summary>Hint and Reference Answer</summary>

Orthogonality error $\max|\mathbf{C}\mathbf{C}^\top - \mathbf{I}_{40}| = \mathbf{5.06 \times 10^{-15}}$, MFCC shape **`39 × 80`**, and off-diagonal covariance ratio drops from **`0.9225`** to **`0.7821`** (Frobenius norm strictly conserved).

</details>

<a id="e02-04"></a>

#### E02-04: Frame Energy, Autocorrelation Pitch Tracking & 40/8-Band Mel Inversion Probes

**Problem**: On a `16 kHz`, `0.815 s` four-vowel voiced signal ($f_0(t)=150+25\sin(2\pi\cdot 1.2 t)\ \mathrm{Hz}$), run three probes: frame RMS energy ($N_{\mathrm{win}}=400, H=160$), autocorrelation plus parabolic interpolation $f_0$ ($N_{\mathrm{win}}=512$), and 40/8-band Mel pseudoinverse with 16-iteration Griffin-Lim LSD.

<details><summary>Hint and Reference Answer</summary>

Mean frame RMS energy is **`-12.56 dB`**; voiced fraction is **`1.0`** with parabolic $f_0$ MAE **`0.092 Hz`**; 40-band inversion LSD is **`26.428 dB`**, degrading at 8 bands to **`47.777 dB`** (`+21.35 dB` worse).

</details>

<a id="e02-06"></a>

#### E02-06: Whisper Encoder vs. SenseVoice LFR Frame Rate & Waveform Span

**Problem**: Both consume `100 Hz`, 80-dim Mel/Fbank features ($N_{\mathrm{win}}=400, H=160, f_s=16\ \mathrm{kHz}$). Whisper uses two centered convolutions `[(3,1,1),(3,2,1)]`; SenseVoice uses LFR ($m=7, n=6$). Using Eq. `(2-5)`, find output rate, hop, waveform receptive field, and LFR stacked dimension.

<details><summary>Hint and Reference Answer</summary>

**Whisper**: `50.0 Hz` (`20.0 ms`), $R_{\mathrm{mel}}=5$ frames, waveform span **`1,040` samples (`65.0 ms`)**. **SenseVoice LFR**: `16.67 Hz` (`60.0 ms`), $R_{\mathrm{mel}}=7$ frames, waveform span **`1,360` samples (`85.0 ms`)**, stacked width $7 \times 80 = \mathbf{560}$.

</details>

<a id="e02-07"></a>

#### E02-07: Qwen3-Omni AuT 2D Subsampling vs. Voxtral Realtime Strictly Causal Front-End

**Problem**: Both ingest `100 Hz` Mel spectrograms and emit `12.5 Hz` to the LLM. AuT uses 3 centered `Conv2D(k=(3,3), s=(2,2))` layers; Voxtral Realtime uses a 2-layer causal stem `[(3,1,1),(3,2,1)]` to `50 Hz`, 32 layers of `15.0 s` causal sliding-window attention, and an exit `4×` frame stack to `12.5 Hz`. Using Eqs. `(2-4)`–`(2-5)`, find Mel spans, local waveform spans, and conv lookahead.

<details><summary>Hint and Reference Answer</summary>

**Qwen3-Omni AuT**: `12.5 Hz`, both Mel receptive fields **`15`**, waveform span **`2,640` samples (`165.0 ms`)**. **Voxtral Realtime**: causal stem outputs `50 Hz`, $R_{\mathrm{mel}} = \mathbf{5}$ frames, local waveform span **`1,040` samples (`65.0 ms`)**, conv lookahead strictly **`0.0 ms`**; exit `4×` stack outputs **`12.5 Hz` (`80.0 ms` hop)**.

</details>

<a id="e02-08"></a>

#### E02-08: Causal vs. Centered Input Intervals & Naive Temporal Subsampling Distortion

**Problem**: (1) For three 1D conv layers `[(3,2,1)]×3` ($S_3=8, R_3=15$), use Eq. `(2-4)` to find exact input closed intervals and right lookahead at $t=2$ under strict causal and centered padding; (2) naively block-average `E02-02`'s 80-frame magnitude spectrogram to `50 Hz` and `12.5 Hz`, upsample back, and compute relative Frobenius magnitude error.

<details><summary>Hint and Reference Answer</summary>

Strict causal ($P_3=14$) has **`0` frames** lookahead over **`[2, 16]`**; centered ($P_3=7$) has **`7` frames** lookahead over **`[9, 23]`**. Naive averaging yields relative magnitude error **`0.1196`** at `50 Hz`, jumping to **`0.3570`** at `12.5 Hz`.

</details>

<a id="e02-09"></a>

#### E02-09: Deterministic $k$-Means++ Monotonic Inertia Drop & Four-Vowel Cluster Purity

**Problem**: On `E02-03`'s `80 × 40` four-vowel log-Mel matrix, run $k$-means++ and Lloyd iterations with seed `2026` and $K=4$ (Eq. 2-6). Verify iteration count, monotonic inertia drop, and vowel cluster purity.

<details><summary>Hint and Reference Answer</summary>

Converges in **`3` steps**, dropping inertia monotonically from **`19,467.87`** to **`7,392.66`**; four-vowel cluster purity is **`0.70`** (`70%`).

</details>

<a id="e02-11"></a>

#### E02-11: HuBERT Masked Cross-Entropy & Shallow/Mid/Top Layer Purity Evolution

**Problem**: Construct $T=64$ frames of orthogonal 4-phoneme × 4-speaker synthetic features (shallow speaker weight `0.85`, mid phoneme weight `0.85`, top phoneme weight `0.65`). Using Eq. `(2-8)` with $T_{\mathrm{hub}}=0.1$, compute masked cross-entropy on mid-layer even frames and compare $K=4$ purity across the three layers.

<details><summary>Hint and Reference Answer</summary>

Mean cross-entropy across the 32 masked even frames is **`0.0111 nats`**; shallow → mid → top phoneme purity is **`0.2500 → 1.0000 → 0.7969`**, while speaker purity is **`1.0000 → 0.2500 → 0.390625`** (note this 3-layer 4-phoneme probe is distinct from Figure 11's 12-layer simulation).

</details>

<a id="e02-12"></a>

#### E02-12: Frame-Stack MLP & Strict Causal Strided Conv1D Future-Leakage Test

**Problem** (hand math + zero-GPU check): Given input `(B=2, T'=100, d_a=16)`, target $d_{\mathrm{llm}}=24$, and $r=4$, apply Eq. `(2-12)` to find output shapes for a frame-stack MLP (hidden 32) and strict causal Conv1D ($k=5, r=4, p_L=4, p_R=0$). Inject a `+10.0` spike at $t\ge 41$ to measure max drift on steps `0–10`, and find output shape after tail zero-padding.

<details><summary>Hint and Reference Answer</summary>

Both emit shape **`(2, 25, 24)`**; steps `0–10` read only $t \le 40$, so max absolute drift is exact **`0.0`**; appending 1 zero at stream end yields **`(2, 26, 24)`**.

</details>

<a id="e02-13"></a>

#### E02-13: SALMONN-Style Window Q-Former Compression Ratio & Attention Normalization

**Problem** (hand math + check): For a single utterance with $T'=102, d_a=16$, construct a Window Q-Former with $W=17, N_q=1, d_q=12, d_{\mathrm{llm}}=24$ via Eq. `(2-13)`. Compute output tensor shape, temporal compression factor, and window-0 attention weight sum.

<details><summary>Hint and Reference Answer</summary>

Window count $M_w = 102/17 = 6$, output shape **`(1, 6, 24)`**, temporal compression **`17.0×`** (`50 Hz → 2.94 Hz`), and window-0 17-frame weights sum to exact **`1.0`**.

</details>

<a id="e02-15"></a>

#### E02-15: Zero-Initialized Identity Check for Gated Cross-Attention XATTN-Dense

**Problem** (hand math + zero-GPU check): Following Eq. `(2-15)` with text hidden states `(1, 8, 16)` and audio context `(1, 25, 16)`, evaluate max absolute drift relative to input text and cross-attention matrix shape at $\gamma=0.0$ and $\gamma=0.8$.

<details><summary>Hint and Reference Answer</summary>

At $\gamma=0.0$, $\tanh(0)=0$ yields exact **`0.0`** drift; at $\gamma=0.8$, $\tanh(0.8)\approx 0.6640$ gives max hidden shift **`0.43639`** and cross-attention shape **`8 × 25`**.

</details>

</details>

---

## Primary References & Further Reading

1. **Time-Frequency Front-Ends, Mel Scales & SpecAugment**: Griffin, D. W., & Lim, J. S. (1984), *Signal Estimation from Modified Short-Time Fourier Transform*, IEEE TASSP; Slaney, M. (1998), *Auditory Toolbox*, Interval Research Technical Report #1998-010; Young, S. et al., *The HTK Book*; Park, D. S. et al. (2019), *SpecAugment* ([arXiv:1904.08779](https://arxiv.org/abs/1904.08779)).
2. **Speech Self-Supervised Learning & Layer Probing**: Jang, E. et al. (2016), *Gumbel-Softmax* ([arXiv:1611.01144](https://arxiv.org/abs/1611.01144)); Gulati, A. et al. (2020), *Conformer* ([arXiv:2005.08100](https://arxiv.org/abs/2005.08100)); Baevski, A. et al. (2020), *wav2vec 2.0* ([arXiv:2006.11477](https://arxiv.org/abs/2006.11477)); Yang, S.-W. et al. (2021), *SUPERB* ([arXiv:2105.01051](https://arxiv.org/abs/2105.01051)); Hsu, W.-N. et al. (2021), *HuBERT* ([arXiv:2106.07447](https://arxiv.org/abs/2106.07447)); Pasad, A. et al. (2021/2022), *Layer-wise Analysis of SSL Speech Models* ([arXiv:2107.04734](https://arxiv.org/abs/2107.04734), [arXiv:2211.03929](https://arxiv.org/abs/2211.03929)); Chen, S. et al. (2022), *WavLM* ([arXiv:2110.13900](https://arxiv.org/abs/2110.13900)); Chiu, C.-C. et al. (2022), *BEST-RQ* ([arXiv:2202.01855](https://arxiv.org/abs/2202.01855)); Huang, H. et al. / NVIDIA (2024), *NEST: Self-supervised Fast Conformer* ([arXiv:2408.13106](https://arxiv.org/abs/2408.13106)).
3. **Large-Scale Weak Supervision & Omni Low-Rate Front-Ends**: Radford, A. et al. (2022), *Whisper* ([arXiv:2212.04356](https://arxiv.org/abs/2212.04356)); Rekesh, D. et al. (2023), *FastConformer* ([arXiv:2305.05084](https://arxiv.org/abs/2305.05084)); An, K. et al. (2024), *FunAudioLLM / SenseVoice* ([arXiv:2407.04051](https://arxiv.org/abs/2407.04051)); Tschannen, M. et al. (2025), *SigLIP 2* ([arXiv:2502.14786](https://arxiv.org/abs/2502.14786)); Xu, J. et al. / Qwen Team (2025/2026), *Qwen3-Omni* ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765)), *Qwen3.5-Omni* ([arXiv:2604.15804](https://arxiv.org/abs/2604.15804)) & *Qwen3.8-Omni* ([arXiv:2609.25611](https://arxiv.org/abs/2609.25611)); Mistral AI (2025/2026), *Voxtral & Voxtral Realtime* ([arXiv:2507.13264](https://arxiv.org/abs/2507.13264), [arXiv:2602.11298](https://arxiv.org/abs/2602.11298)).
4. **General Audio, Latent Prediction & Music Representations**: Kong, Q. et al. (2019), *PANNs* ([arXiv:1912.10211](https://arxiv.org/abs/1912.10211)); Gong, Y. et al. (2021), *AST* ([arXiv:2104.01778](https://arxiv.org/abs/2104.01778)); Elizalde, B. / Wu, Y. et al. (2022), *CLAP* ([arXiv:2206.04769](https://arxiv.org/abs/2206.04769), [arXiv:2211.06687](https://arxiv.org/abs/2211.06687)); Huang, P.-Y. et al. (2022), *Audio-MAE* ([arXiv:2207.06405](https://arxiv.org/abs/2207.06405)); Chen, S. et al. (2022), *BEATs* ([arXiv:2212.09058](https://arxiv.org/abs/2212.09058)); Shikhar, B. et al. (2025), *OpenBEATs* ([arXiv:2507.14129](https://arxiv.org/abs/2507.14129)); Li, Y. et al. (2023), *MERT* ([arXiv:2306.00107](https://arxiv.org/abs/2306.00107)); Chen, W. et al. (2024), *EAT* ([arXiv:2401.03497](https://arxiv.org/abs/2401.03497)); Dinkel, H. et al. (2024), *Dasheng* ([arXiv:2406.06992](https://arxiv.org/abs/2406.06992)); Wu, S. et al. (2024/2025), *CLaMP 2 & 3* ([arXiv:2410.13267](https://arxiv.org/abs/2410.13267), [arXiv:2502.10362](https://arxiv.org/abs/2502.10362)); Zhu, H. et al. (2025), *MuQ & MuQ-MuLan* ([arXiv:2501.01108](https://arxiv.org/abs/2501.01108)); Tuncay, L. / Yuksel, G. et al. (2025), *Audio-JEPA & WavJEPA* ([arXiv:2507.02915](https://arxiv.org/abs/2507.02915), [arXiv:2509.23238](https://arxiv.org/abs/2509.23238)).
5. **Five Cross-Modal Projector Adapters**: Dong, L., & Xu, B. (2019), *CIF* ([arXiv:1905.11235](https://arxiv.org/abs/1905.11235)); Alayrac, J.-B. et al. (2022), *Flamingo* ([arXiv:2204.14198](https://arxiv.org/abs/2204.14198)); Li, J. et al. (2023), *BLIP-2* ([arXiv:2301.12597](https://arxiv.org/abs/2301.12597)); Chen, F. et al. (2023), *X-LLM (C-Former)* ([arXiv:2305.04160](https://arxiv.org/abs/2305.04160)); Tang, C. et al. (2023), *SALMONN* ([arXiv:2310.13289](https://arxiv.org/abs/2310.13289)); Ma, Z. et al. (2024), *SLAM-ASR* ([arXiv:2402.08846](https://arxiv.org/abs/2402.08846)); Kong, Z. / Ghosh, S. / Goel, A. et al. (2024/2025), *Audio Flamingo 1, 2 & 3* ([arXiv:2402.01831](https://arxiv.org/abs/2402.01831), [arXiv:2503.03983](https://arxiv.org/abs/2503.03983), [arXiv:2507.08128](https://arxiv.org/abs/2507.08128)).
