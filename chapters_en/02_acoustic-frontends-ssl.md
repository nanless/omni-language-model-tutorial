# Chapter 2: Acoustic Front-Ends, Self-Supervised Encoders & Cross-Modal Projectors

🌐 [简体中文](../chapters/02_acoustic-frontends-ssl.md) ｜ **English**

> **Estimated Reading Time**: About **35–45 minutes** for a full read from scratch, or **15 minutes** via the fast-track delta below if you already know Transformers.
>
> **Skip-to-Audio-Delta for Text-LLM Engineers**: If you already work with text Transformers, only three ideas here diverge sharply from text pipelines. First, **Mel-scale dead bands and normalization traps** (§2.1): mixing HTK and Slaney tilts flat white noise by `6.5×`, and `128-Mel` on a short FFT yields all-zero channels. Second, **strictly causal strided convolutions and waveform receptive fields** (§2.2): one centered layer or a missed initial window width silently breaks streaming latency contracts. Third, **compressing `50 Hz` continuous audio into an LLM compute budget** (§2.4): simple `4×` frame stacking slashes quadratic attention cost on a 10-minute clip by `15.6×`. Basic STFT identities refer back to [Chapter 0 §0.2](00_math-foundations.md#sec-0-2-1) and can be skipped as needed.
>
> **Prerequisites & Hands-On Entry**: This chapter builds directly on the complex STFT (Eq. 0-7), periodic-Hann WOLA inversion (Eq. 0-8), and 1D causal receptive fields (Eq. 0-10) from [Chapter 0](00_math-foundations.md#sec-0-2-1). For a 10-second audible sanity check, run `.venv/bin/python scripts/omni_lab.py toy 01` (using the Audio Pack v2 clean cafe anchor [`hero_en_cafe_clean_3200ms.wav`](../assets/audio/v2/hero/hero_en_cafe_clean_3200ms.wav)), or open [Sim-02](../assets/readme/lab/sim02_frontend_mel_rf.html?lang=en) and [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en). Discrete neural codecs live in [Chapter 3](03_neural-codecs-tokenizers.md), ASR decoding in [Chapter 4](04_asr-translation-speaker.md), and multi-stream omni backbones in [Chapter 6](06_multistream-omni-architectures.md).

Chapter 1 quantified the rate wall between raw sound and language models: `16,000` continuous samples per second overwhelm self-attention long before a conversation finishes. In this chapter we track a single **`10 s`, `16 kHz` mono utterance** (`(B, 160000)` samples, padded to `1,000` steady-state frames) through three progressive stages. First, we expose how Mel-scale choices and short-FFT dead bands shape front-end fidelity. Second, we analyze strided convolutions and self-supervised encoders that extract speech, soundscape, and music representations down to `50–6.25 Hz` while honoring strict causality. Third, we compare five cross-modal adapters that fit continuous features inside LLM memory and compute budgets.

### Chapter Core Symbol Quick Reference

| Symbol | Meaning and Engineering Role | Typical Value / Unit |
|---|---|---|
| $m_{\mathrm{HTK}}, m_{\mathrm{Slaney}}, W_{\mathrm{mel}}$ | HTK and Slaney Mel scales and triangular filterbank matrices | `1000 Hz` maps to `1000` / `15 mel` |
| $R_L^{(t)}, R_L^{(f)}, R_{\mathrm{wav}}, L_{\mathrm{la}}$ | 2D Mel receptive fields, waveform span, and convolution lookahead | frames or samples; $L_{\mathrm{la}} \equiv 0$ if causal |
| $\mathcal{M}, \mathbf{c}_t, z_t, T_{\mathrm{hub}}$ | Masked frame set, context vector, cluster pseudo-label, and temperature | $T_{\mathrm{hub}} = 0.1$, cosine $\in [-1, 1]$ |
| $\mathbf{H}_a, \mathbf{Z}_a, r, W, N_q$ | Encoder output, projected audio sequence, and compression hyperparameters | `(B, T', d_a) → (B, T_a, d_llm)` |
| $\alpha_t, \beta_{\mathrm{cif}}, a, \gamma_l$ | CIF frame weight, fire threshold, water level, and cross-attention gate | $\alpha_t \in (0,1)$, $\beta_{\mathrm{cif}}=1.0$, $\gamma_l = 0$ init |

---

<a name="sec-2-1"></a>

## 2.1 Time-Frequency Front-End Delta: HTK vs. Slaney, Dead Bands & SpecAugment

At `16 kHz` with window length $N_{\mathrm{win}} = N_{\mathrm{fft}} = 400$ (`25 ms`) and hop $H = 160$ (`10 ms`), a periodic-Hann STFT inverts via WOLA to machine precision (`E02-02` confirms near-zero error). **Irreversible compression begins only when we discard complex phase and merge linear FFT bins into Mel bands.**

While reading Figure 95, watch for a subtle axis transpose. Audio toolkits stack frequency vertically and time horizontally as `(B, F, T)`. Language models read one time step per row, so features transpose into `(B, T, D)` before entering the encoder and projector.

![Figure 95: Six-step tensor shape and rate-compression chain from 10 s 16 kHz audio to an omni LLM stream](../figures_en/fig95_concept_waveform_to_llm_chain.png)

*Figure 95 tracks a `10 s · 16 kHz` clip (`160,000` samples) step by step: STFT and Log-Mel use `(B, F, T)`, then transpose to `(B, T, D)` inside the encoder and projector. Overall length drops `1,280×` to `125` steps, shrinking quadratic attention pairs by over a millionfold, while raw-waveform SSL models skip stages 2–3 and jump straight to stage 4.*

<a name="sec-2-1-1"></a>

### 2.1.1 HTK vs. Slaney Mel Mapping: Scale Divergence and Knee Continuity

One of the most insidious silent accuracy regressions in production speech stacks comes from mixing **HTK / Kaldi** and **Slaney / librosa / Whisper** Mel implementations. HTK applies a single logarithmic curve across the full spectrum. Slaney stays strictly linear below `1,000 Hz` to protect fundamental pitch and the first two formants (every $200/3 \approx 66.7\ \mathrm{Hz}$ equals `1 mel`, placing `1,000 Hz` at `15 mel`). Above `1,000 Hz`, each `6.4×` frequency jump adds `27 mel`, keeping the slope almost seamless across the knee (`0.0150` vs. `0.0146 mel/Hz`):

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

Here $f \in [0, f_s/2]$ is linear physical frequency in `Hz`, $m_{\mathrm{HTK}}(f)$ and $m_{\mathrm{Slaney}}(f)$ are Mel coordinates under the two conventions, and `1,000 Hz` is Slaney's linear-to-log knee. Training and inference must lock the exact same forward and inverse mapping, or every frequency band shifts out of alignment.

A quick anchor check confirms the scale jump: at $f = 1{,}000\ \mathrm{Hz}$, Slaney's left branch gives $3 \times 1000 / 200 = \mathbf{15\ \mathrm{mel}}$ and its right branch ($\ln 1 = 0$) matches at **`15 mel`**. HTK evaluates $2595 \log_{10}(1 + 1000/700) \approx \mathbf{1{,}000\ \mathrm{mel}}$. At `16 kHz / 80-Mel`, both scales allocate nearly the same number of filters below `1,000 Hz` (`28` for HTK vs. `26` for Slaney). The real divergence happens at the next step: filter amplitude normalization.

<details data-pdf-mode="open-compact">
<summary>Derivation: Closed-Form Inverse Mel Mappings for Filter Center Placement</summary>

After placing $B_{\mathrm{mel}} + 2$ evenly spaced points along the Mel axis, invert Eq. `(2-1)` piecewise back to physical `Hz` to construct the triangular filter boundaries:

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

</details>

<a name="sec-2-1-2"></a>

### 2.1.2 Unit-Peak vs. Unit-Area Normalization and the 128-Mel Short-FFT Dead-Band Trap

Let $(f_b, f_{b+1}, f_{b+2})$ be the left, center, and right frequencies of Mel triangle $b$, with base width $W_b = f_{b+2} - f_b$ and unit-peak response $T_b(f) \in [0, 1]$. Consider flat white noise with power `1` in every FFT bin. If a narrow low-frequency triangle spans `2` effective bins, it outputs energy **`2`**. A high-frequency triangle that is `5×` wider at the same peak height `1` spans `10` bins and outputs **`10`**—amplifying high-frequency white noise by **`5×`** out of thin air. **HTK unit-peak** keeps peak height `1`, tilting energy upward with frequency. **Slaney unit-area** divides each triangle by its area $W_b/2$ (multiplying by $2/W_b$). Dividing the narrow triangle by `2` and the wide one by `10` immediately restores the flat white-noise ratio from `5×` back to **`1×`**:

$$
W_{\mathrm{HTK}}[b, k] = T_b(f_k), \qquad
W_{\mathrm{Slaney}}[b, k] = \frac{2}{f_{b+2} - f_b}\, T_b(f_k)
\tag{2-2}
$$

Here $b \in \{0,\dots,B_{\mathrm{mel}}-1\}$ indexes Mel channels, $k \in \{0,\dots,N_{\mathrm{fft}}/2\}$ indexes one-sided FFT bins at frequency $f_k = k f_s / N_{\mathrm{fft}}$ (spacing $\Delta f = f_s / N_{\mathrm{fft}}$), and $W_{\mathrm{HTK}}, W_{\mathrm{Slaney}} \in \mathbb{R}_{\ge 0}^{B_{\mathrm{mel}} \times (N_{\mathrm{fft}}/2 + 1)}$ are the two filterbank matrices.

Two engineering checks are mandatory in production. First, running `compare_htk_slaney(16000, 512, 80)` on flat white noise gives a top-quartile to bottom-quartile band ratio of **`6.52×` (`+8.1 dB`)** under HTK versus **`1.01×` (`0.0 dB`)** under Slaney. Swapping implementations at inference injects an `+8.1 dB` spectral tilt. Second, modern omni encoders (Whisper-v3, Qwen3/3.5-Omni AuT, Voxtral) adopt **`128-Mel`**. At `16 kHz`, HTK triangle `0` is only `27.9 Hz` wide. On `N_fft = 400` ($\Delta f = 40\ \mathrm{Hz}$), that narrow triangle falls completely between FFT bins and produces all-zero dead channels (`E02-01`):

```text
FFT bin grid (N_fft=400):  | 0 Hz (endpoint weight = 0)        | 40 Hz             | 80 Hz
HTK triangle #0:           <==== 0 .. 27.9 Hz ====>   (hits zero interior bins -> entire row is 0!)
```

| FFT Size $N_{\mathrm{fft}}$ (`16 kHz`) | Bin Spacing $\Delta f$ | Empty HTK 128-Mel Bands | Empty Slaney 128-Mel Bands |
|---:|---:|---:|---:|
| `256` | `62.5 Hz` | `14` bands | `13` bands |
| `400` | `40.0 Hz` | **`4` bands** | `0` bands |
| `512` | `31.25 Hz` | `1` band | `0` bands |
| `1,024` (zero-padded) | `15.625 Hz` | **`0` bands** | **`0` bands** |

![Figure 9: HTK vs. Slaney Mel frequency curves and white-noise high-frequency gain bias across 40 channels](../figures_en/fig09_ch02_htk_vs_slaney_mel.png)

*Figure 9 compares normalized frequency curves on the left (nearly overlapping) and relative white-noise gain across 40 channels on the right. The `+8.1 dB` quartile tilt (over `+10 dB` end-to-end) comes from unit-peak normalization rather than the frequency curve itself.*

<a name="sec-2-1-3"></a>

### 2.1.3 SpecAugment Time-Frequency Masking Regularization

Before feeding Log-Mel spectrograms into an encoder during training, production pipelines apply zero-copy **SpecAugment** (`arXiv:1904.08779`). Treat the spectrogram as a 2D image and black out $m_F$ horizontal frequency bands and $m_T$ vertical time strips. The encoder must reconstruct masked speech from neighboring formants and surrounding context:

$$
\tilde{M}_{\mathrm{mel}}[b, \ell] =
\begin{cases}
\mu_{\mathrm{fill}}, & b \in \bigcup_{r=1}^{m_F}[f_0^{(r)},\, f_0^{(r)} + w_F^{(r)}) \;\lor\; \ell \in \bigcup_{s=1}^{m_T}[t_0^{(s)},\, t_0^{(s)} + w_T^{(s)}), \\[6pt]
M_{\mathrm{mel}}[b, \ell], & \text{otherwise}
\end{cases}
\tag{2-3}
$$

Here $M_{\mathrm{mel}}[b,\ell]$ and $\tilde{M}_{\mathrm{mel}}[b,\ell]$ are the clean and masked spectrogram entries, and $\lor$ denotes logical OR. Training typically draws $m_F = m_T = 2$ masks bounded by $F_{\max}, T_{\max}$ and a relative utterance cap $p_T \le 0.2$ so short wake words are never erased completely. Masked pixels take the utterance mean or normalized `0` (training only).

Watch out for inclusion-exclusion when estimating masked coverage. On a `10 × 10` grid, masking `2` rows (`20%`) and `3` columns (`30%`) does not hide `50%` of the grid because the `2 × 3 = 6` overlapping cells get counted twice. Multiply the unmasked fractions $(1 - 0.2)(1 - 0.3) = 0.56$ and subtract from `1` to get the exact masked area: **`44%`**.

<details>
<summary>Extended Note: 39-D MFCC Decorrelation & Three Physical Preservation Probes (E02-03, E02-04)</summary>

Classic diagonal-covariance GMM-HMM systems applied an orthogonal DCT-II across overlapping Mel bands, kept the first 13 cepstral coefficients, and appended 5-frame deltas and delta-deltas to build 39-D MFCCs (`E02-03` measures off-diagonal covariance norm ratio dropping from `0.92` to `0.78`). Modern CNN and ViT encoders skip DCT-II and consume Log-Mel directly because DCT-II mixes all frequencies globally, breaking local translation equivariance over formants. Three probes verify what survives after dropping phase (`E02-04`): frame energy $E_{\mathrm{dB}}$ tracks loudness endpoints, three-point parabolic autocorrelation tracks $f_0$ within `< 0.1 Hz`, and damped pseudo-inverse plus 16-iteration Griffin-Lim yields log-spectral distance LSD of `26.4 dB` at `40-Mel` versus `47.8 dB` at `8-Mel` (`+21.4 dB` worse as formants smear together).

</details>

<a name="sec-2-1-4"></a>

### 2.1.4 Listening Lab: Audio Pack v2 Cafe Clips & Six Front-End Probes

Start in your terminal with `.venv/bin/python scripts/omni_lab.py toy 01`. Using the Audio Pack v2 clean speech anchor [`hero_en_cafe_clean_3200ms.wav`](../assets/audio/v2/hero/hero_en_cafe_clean_3200ms.wav) (`3.20 s`), you can hear 4× un-antialiased aliasing artifacts, `128 ms` window smear, and exact `25 ms` WOLA inversion side by side. To inspect real background babble burying the spectrogram, audition the shared-gain cafe mixes [`hero_cafe_mix_snr10db.wav`](../assets/audio/v2/hero/hero_cafe_mix_snr10db.wav) and [`hero_cafe_mix_snr5db.wav`](../assets/audio/v2/hero/hero_cafe_mix_snr5db.wav).

The six deterministic `16 kHz`, `2.02 s` clips below derive from a public-domain female voice (`zh_female_clean.wav`, shared export gain `0.60`; see [MANIFEST.json](../codes/chapters/ch02/audio/MANIFEST.json)). **Lower your volume before playback** and audition the three A/B pairs in order:

| Pair & Audio Clip (`16 kHz` real voice) | RMS / Peak (`dBFS`) | Listening Anchor & Physical Effect |
|---|---|---|
| **Pair 1A**: [ch02_vowel_clean.wav](../codes/chapters/ch02/audio/ch02_vowel_clean.wav) | $-22.7$ / $-6.6$ | Clean reference: crisp formants and voiceless fricatives |
| **Pair 1B**: [ch02_stft_cola_recon.wav](../codes/chapters/ch02/audio/ch02_stft_cola_recon.wav) | $-22.7$ / $-6.6$ | Matches 1A: periodic-Hann WOLA lossless inversion (Eq. `0-8`), audibly identical |
| **Pair 2A**: [ch02_mel_40bin_inv.wav](../codes/chapters/ch02/audio/ch02_mel_40bin_inv.wav) | $-22.5$ / $-2.9$ | `0.50–1.50 s`: 40-bin Mel inversion (Eqs. `2-1`–`2-2`), intelligible with light metallic sheen |
| **Pair 2B**: [ch02_mel_8bin_coarse.wav](../codes/chapters/ch02/audio/ch02_mel_8bin_coarse.wav) | $-22.3$ / $-1.1$ | `0.50–1.50 s`: 8-bin coarse Mel counterexample, formants smear into muffled hum |
| **Pair 3A**: [ch02_stride_50hz.wav](../codes/chapters/ch02/audio/ch02_stride_50hz.wav) | $-23.0$ / $-5.9$ | `0.20–0.80 s`: `50 Hz` block averaging, plosive contours remain recognizable |
| **Pair 3B**: [ch02_stride_12hz.wav](../codes/chapters/ch02/audio/ch02_stride_12hz.wav) | $-24.3$ / $-6.1$ | `0.20–0.80 s`: naive `12.5 Hz` (`80 ms`) hard averaging smears consonants into stair steps |

Listening to Pair 3 motivates the next section immediately. Naive 8-frame averaging from `100 Hz` down to `12.5 Hz` triples relative magnitude error from `0.12` (at `50 Hz`) to `0.36` (`E02-08`), flattening plosive bursts. Production front-ends replace hard pooling with learned strided convolutions that trade temporal resolution for rich channel dimensionality.

---

<a name="sec-2-2"></a>

## 2.2 2D Strided Downsampling, Causal Lookahead & Production Front-Ends

[Chapter 0 Eq. (0-10)](00_math-foundations.md#sec-0-2-3) gave the 1D cumulative stride $S_l = \prod_{j=1}^l s_j$ and receptive field $R_l = R_{l-1} + (k_l-1)d_l S_{l-1}$. Production front-ends routinely get three calculations wrong: **future lookahead frames** across padding modes, **equivalent raw-waveform span** of 2D Mel convolutions, and the algorithmic latency floor of causal streaming.

<a name="sec-2-2-1"></a>

### 2.2.1 Padding Modes, Exact Input Intervals & Waveform-Scale Mapping

Receptive field width alone cannot distinguish causal from bidirectional convolutions. Test a single `(k=3, s=2)` layer at output step $t=1$ (nominal input index `2`). Strict causal padding adds $p = k - 1 = 2$ zeros on the left, reads `[0, 1, 2]`, and peeks **`0` frames** into the future. Symmetric centered padding adds `1` zero on each side, reads `[1, 2, 3]`, and peeks **`1` frame** ahead. Projecting each layer's left padding $p_l^{\mathrm{left}}$ back to the input via cumulative left padding $P_l = P_{l-1} + p_l^{\mathrm{left}} S_{l-1}$ ($P_0 = 0$) yields the exact closed input interval for output frame $t$ and its **convolution lookahead** $L_{\mathrm{la}}$:

$$
n(t) \in \left[S_L t - P_L,\; S_L t - P_L + R_L - 1\right], \qquad
L_{\mathrm{la}} = \max\!\left(0,\; R_L - 1 - P_L\right)
\tag{2-4}
$$

Here $S_L$ and $R_L$ denote cumulative stride and receptive field, $P_L = \sum_{j=1}^{L} p_j^{\mathrm{left}} S_{j-1}$ is cumulative left padding in input steps, and $L_{\mathrm{la}}$ counts future steps peeked past nominal time $S_L t$. Strict causality sets $p_l^{\mathrm{left}} = (k_l - 1)d_l$ so $P_L = R_L - 1$ and $L_{\mathrm{la}} = 0$. Centered padding peeks roughly $\lfloor R_L/2 \rfloor$ steps ahead, while unpadded Valid convolutions have overlap lookahead $R_L - S_L$.

Verify this on a 3-layer stack (`E02-08`): three `(k=3, s=2, d=1)` layers give $S_3 = 2^3 = 8$ and $R_3 = 1 + 2(1 + 2 + 4) = 15$. At $t=2$ (nominal index `16`), strict causal padding has $P_3 = 14$, reading `[2, 16]` with **`0` lookahead frames**. Centered padding has $P_3 = 7$, reading `[9, 23]` and leaking **`7` future frames (`70 ms`)**.

For 2D Mel convolutions, apply the 1D recursion independently along time ($R_{\mathrm{mel}} = R_L^{(t)}$) and frequency ($R_L^{(f)}$). Converting $R_{\mathrm{mel}}$ overlapping Mel frames back to raw waveform samples follows a staircase law: frame `0` covers the full window $N_{\mathrm{win}}$, and every additional frame advances by just one hop $H$. Writing $R_{\mathrm{mel}} \cdot H$ silently drops the initial overhang $N_{\mathrm{win}} - H = 240$ samples (`15 ms`):

$$
R_{\mathrm{wav}} = N_{\mathrm{win}} + \left(R_{\mathrm{mel}} - 1\right) H, \qquad
S_{\mathrm{wav}} = S_L^{(t)} H, \qquad
T_{\mathrm{front}} = \frac{1000\, S_{\mathrm{wav}}}{f_s} + T_{\mathrm{la,conv}} + T_{\mathrm{la,attn}}
\tag{2-5}
$$

Here $R_{\mathrm{mel}}$ and $S_L^{(t)}$ denote the temporal Mel receptive field and stride, while $N_{\mathrm{win}}, H, f_s$ are the STFT window, hop, and sample rate (`400, 160, 16000` at `16 kHz`). Their waveform-domain equivalents are span $R_{\mathrm{wav}}$ and hop $S_{\mathrm{wav}}$ in samples. Adding convolution lookahead $T_{\mathrm{la,conv}}$ and attention lookahead $T_{\mathrm{la,attn}}$ (both `0 ms` when strictly causal) gives the steady-state front-end latency floor $T_{\mathrm{front}}$ in `ms`.

| Reference Front-End (`16 kHz`, $N_{\mathrm{win}}=400, H=160$) | Conv Stride $S_L^{(t)}$ | Mel RF $R_{\mathrm{mel}}$ | Waveform Span $R_{\mathrm{wav}}$ | Output Rate / Hop |
|---|---:|---:|---:|---|
| **Whisper** (2 centered Conv1D layers) | `2` | `5` frames | $400 + 4\times 160 = \mathbf{1{,}040}$ smp (`65 ms`) | `50.0 Hz` / `20 ms` |
| **Qwen3-Omni AuT** (3 `Conv2D(3×3,s=2)`) | `8` | `15` frames | $400 + 14\times 160 = \mathbf{2{,}640}$ smp (`165 ms`) | `12.5 Hz` / `80 ms` |
| **Qwen3.5/3.8 AuT** (4 `Conv2D(3×3,s=2)`) | `16` | `31` frames | $400 + 30\times 160 = \mathbf{5{,}200}$ smp (`325 ms`) | **`6.25 Hz`** / `160 ms` |

<details data-pdf-mode="open-compact">
<summary>Derivation: Inductive Proof of Multi-Layer Exact Input Intervals (Eq. 2-4)</summary>

At base case $l = 0$, $S_0 = 1, R_0 = 1, P_0 = 0$, giving $[t, t]$. Assume output index $u$ at layer $l-1$ spans $[S_{l-1} u - P_{l-1},\; S_{l-1} u - P_{l-1} + R_{l-1} - 1]$. Layer $l$ at output $v$ reads $[u_{\min}, u_{\max}] = [s_l v - p_l^{\mathrm{left}},\; s_l v - p_l^{\mathrm{left}} + (k_l - 1)d_l]$. Substituting the endpoints yields:

$$
\begin{aligned}
n_{\min}^{(l)}(v) &= S_{l-1}\bigl(s_l v - p_l^{\mathrm{left}}\bigr) - P_{l-1} = S_l v - P_l, \\
n_{\max}^{(l)}(v) &= n_{\min}^{(l)}(v) + S_{l-1}(k_l - 1)d_l + R_{l-1} - 1 = S_l v - P_l + R_l - 1
\end{aligned}
$$

The lookahead past nominal index $S_L t$ follows directly as $L_{\mathrm{la}} = \max(0,\; n_{\max}^{(L)}(t) - S_L t) = \max(0,\; R_L - 1 - P_L)$.

</details>

<a name="sec-2-2-2"></a>

### 2.2.2 Production Front-End Evolution: From Offline Waveforms to Zero-Lookahead & 6.25 Hz

Tracing the arc from offline raw waveforms to Mel stems, `12.5 / 6.25 Hz` downsampling, and zero-lookahead causal streaming, six industrial front-ends cover the design space (`E02-05`–`E02-07`, `16 kHz` default):

| Front-End Architecture | Input Domain & Stem | Output Rate / Hop | Entry Waveform RF | Conv Lookahead / Streaming | Core Engineering Role |
|---|---|---|---|---|---|
| **WavLM / Gen-1 Waveform SSL** | 16 kHz PCM · 7 Valid CNNs | `50.0 Hz` / `20 ms` | `400` smp (`25 ms`) | `5 ms` overlap / Offline | Learns 25 ms filterbank end-to-end; full bidirectional |
| **Whisper Encoder** | 100 Hz Mel · 2 centered Conv1D | `50.0 Hz` / `20 ms` | `1,040` smp (`65 ms`) | `20 ms` / Offline | Fixed 30 s zero-padded window wastes compute on short clips |
| **SenseVoice LFR (7/6)** | 100 Hz Fbank · 0-param splice | `16.67 Hz` / `60 ms` | `1,360` smp (`85 ms`) | `30 ms` / Offline | Stacks 7 frames with hop 6 into 560-D vectors for SAN-M |
| **Qwen3-Omni AuT** | 100 Hz 128-Mel · 3-stage `Conv2D` | `12.5 Hz` / `80 ms` | `2,640` smp (`165 ms`) | `70 ms` / Chunk streaming | 20M-hour pretraining with dynamic windows (no 30 s pad) |
| **Qwen3.5/3.8 AuT** | 100 Hz 128-Mel · 4-stage `Conv2D` | **`6.25 Hz` / `160 ms`** | `5,200` smp (`325 ms`) | Chunk streaming (3.8 adds FOA) | 2× longer audiovisual context efficiency (backbone in Ch. 6) |
| **Voxtral Realtime** | 100 Hz 128-Mel · 2 causal stems | `12.5 Hz` / `80 ms`\* | `1,040` smp (`65 ms`) | **`0 ms` / Strictly causal** | 32L `15 s` causal sliding window + `4×` exit frame-stack MLP |

\*Note: Voxtral Realtime (`arXiv:2602.11298`) first compresses Mel frames to `50 Hz` via two strictly causal stem layers (`65 ms` waveform RF, `0 ms` lookahead), passes through a `15 s` causal sliding-window Transformer, and applies an exit `4×` frame-stack MLP to output `12.5 Hz` (`80 ms` steps) with zero convolution or attention lookahead.

![Figure 10: Cumulative hop, convolutional receptive field, and overlap factor across five audio front-ends](../figures_en/fig10_ch02_ssl_stride_rf_compare.png)

*Figure 10 compares cumulative hop $\Delta t$ and receptive field $R$ on the left with overlap factor $R/\Delta t$ on the right. At the same `20 ms` hop, Whisper spans `2.6×` wider than a raw-waveform CNN because of its `25 ms` STFT window, while Mimi's 10-layer causal SEANet (`178 ms`) and AuT (`165 ms`) keep `1.25×–4.49×` overlap for smooth transitions.*

> **Interactive Check in Sim-02**: Expand `Sim-02` below and trigger two failure modes—combining `256`-point FFT with `128-Mel` to expose dead zero bands, and flipping Voxtral Realtime to centered padding to watch future lookahead jump from `0 ms` to `20 ms`.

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

> **101 Stepping Stone: The Conformer Four-Part Sandwich (Modern Speech Encoder Workhorse)**
>
> Standard Transformers excel at long-range sentence context, yet struggle to catch sharp tens-of-milliseconds consonant bursts. A **Conformer** (Convolution-augmented Transformer) sandwiches local convolutions inside attention across four stages: half-step feed-forward (`½ FFN`), multi-head self-attention for global context, a gated depthwise-separable `Conv1D` module for local acoustic detail, and a second `½ FFN`, ending with layer normalization. `FastConformer` swaps the entry stem for an `8×` depthwise-separable strided convolution, forming the backbone of NEST and modern streaming SSL encoders below.

<a name="sec-2-3"></a>

## 2.3 Self-Supervised Encoders for Speech, General Audio & Music

Porting BERT-style masked prediction from text to speech hits one immediate roadblock: **audio consists of continuous floating-point frames with no finite vocabulary**. Regressing raw MSE over masked Mel frames wastes capacity memorizing room noise and fine timbre quirks. Every major advance in audio self-supervised learning (SSL) solves the same problem: how to construct stable, informative targets for masked continuous sound.

![Figure 96: Comparison of three SSL masking paradigms: HuBERT/WavLM offline clustering, BEST-RQ random projection, and Audio-MAE/BEATs 2D spectrogram patches](../figures_en/fig96_concept_ssl_masking_hubert_beats.png)

*Figure 96 contrasts three masking paradigms: HuBERT and WavLM prevent collapse with offline $k$-means pseudo-labels (left), BEST-RQ and NVIDIA NEST replace clustering with frozen random projection (center), and 2D patch encoders operate on `16×16` spectrogram tiles to capture polyphonic soundscapes and music (right).*

<a name="sec-2-3-1"></a>

### 2.3.1 Deterministic $k$-Means Pseudo-Labels and Cluster Purity

The simplest way to turn continuous acoustic frames into $K$ discrete prototypes is Lloyd $k$-means. It alternates between assigning each frame to its nearest centroid $\boldsymbol{\mu}_c$ and updating each centroid to its cluster mean, monotonically lowering within-cluster inertia $\sum_{t=1}^{T}\|\mathbf{h}_t - \boldsymbol{\mu}_{z_t}\|_2^2$. Given ground-truth phoneme labels $y_t \in \{1,\dots,C\}$, summing the majority phoneme count in every cluster and dividing by total frames $T$ defines **cluster purity**:

$$
\mathrm{Purity}(z, y)
= \frac{1}{T}\sum_{c=1}^{K} \max_{a \in \{1,\dots,C\}} \left|\{t : z_t = c \;\land\; y_t = a\}\right| \in \left[\frac{1}{C},\; 1\right]
\tag{2-6}
$$

Here $z_t \in \{1,\dots,K\}$ is the cluster ID at frame $t$ and $C$ is the number of phoneme classes. Comparing purity across layers requires holding $K$ fixed—otherwise setting $K = T$ lets random noise score `1.0`. On four 1D integer points `{1, 3, 9, 11}` with initial centroids `1` and `9`, one assignment splits them into `{1, 3}` and `{9, 11}`, and updating centroids to means `2` and `10` cuts total inertia in half from $4 + 4 = \mathbf{8}$ down to $4 \times 1^2 = \mathbf{4}$ at convergence.

<a name="sec-2-3-2"></a>

### 2.3.2 Three Generations of Speech SSL & the WavLM Denoising Teacher

Speech SSL evolved rapidly from 2020 to 2022 along a clear three-generation ladder. We summarize the first two milestones in a compact evolution card and reserve full mathematical anatomy for **WavLM**, which remains the workhorse semantic teacher for Mimi, ZipCodec, and modern low-bitrate tokenizers:

| Generation | Flagship Model | Masked Target Construction | Breakthrough & Remaining Limitation |
|---|---|---|---|
| **Gen 1 · Online Contrastive** (2020) | **wav2vec 2.0** (`2006.11477`) | Quantizes targets on the fly via Gumbel-Softmax and solves InfoNCE against `100` same-utterance distractors | Bootstrapped pure unlabeled speech, but online quantization risks codebook collapse and same-utterance distractors create false negatives on repeated vowels |
| **Gen 2 · Offline Clustering** (2021) | **HuBERT** (`2106.07447`) | Freezes offline $k$-means pseudo-labels (Iter 1 MFCC $K=100$ → Iter 2 mid-layer $K=500$) and runs low-temperature ($T_{\mathrm{hub}}=0.1$) cosine cross-entropy on masked spans | Eliminated online collapse and false-negative collisions, but training only on clean single-talker audio degrades sharply in multi-talker meetings |
| **Gen 3 · Overlapped Denoising** (2022) | **WavLM** (`2110.13900`) | Mixes noise or interfering speech into the input (capping interferer overlap $< 50\%$ to lock the primary speaker) while predicting **only the clean primary speaker's cluster IDs** | Jointly learns phonetic representation and single-channel separation, remaining the evergreen semantic teacher for modern neural codecs |

**Anatomy of WavLM's Overlapped-Speech Denoising Objective (`arXiv:2110.13900`)**. WavLM dynamically blends primary speech $x_{\mathrm{prim}}$ with interfering speech or noise $x_{\mathrm{sec}}$ at a target signal-to-noise ratio $\mathrm{SNR}_{\mathrm{mix}}$. To ensure the primary speaker stays uniquely defined, a **duration-dominance rule** enforces strict overlap ratio $\rho_{\mathrm{ovl}} < 0.5$:

$$
x_{\mathrm{mix}}[n]
= x_{\mathrm{prim}}[n] + \gamma_{\mathrm{mix}}\, x_{\mathrm{sec}}[n], \qquad
\rho_{\mathrm{ovl}} = \frac{L_{\mathrm{sec}}}{L_{\mathrm{prim}}} < 0.5
$$

Here $\gamma_{\mathrm{mix}} = \frac{\mathrm{RMS}_{\mathrm{prim}}}{\mathrm{RMS}_{\mathrm{sec}}} 10^{-\mathrm{SNR}_{\mathrm{mix}}/20}$ denotes the decibel-derived amplitude scale (higher target SNR shrinks the interferer), and $L_{\mathrm{prim}}, L_{\mathrm{sec}}$ are the primary and interfering durations. The encoder listens to the noisy mixture $\mathbf{c}_t^{\mathrm{mix}}$, yet the loss forces it to predict only the clean primary speaker's pseudo-labels $z_t^{\mathrm{prim}}$:

$$
\mathcal{L}_{\mathrm{WavLM}}
= -\frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}}
   \ln \frac{\exp\!\left(\operatorname{sim}(\mathbf{W}_p \mathbf{c}_t^{\mathrm{mix}},\, \mathbf{e}_{z_t^{\mathrm{prim}}}) / T_{\mathrm{hub}}\right)}
            {\sum_{c=1}^{K}\exp\!\left(\operatorname{sim}(\mathbf{W}_p \mathbf{c}_t^{\mathrm{mix}},\, \mathbf{e}_c) / T_{\mathrm{hub}}\right)}
\tag{2-9}
$$

Here $\mathbf{c}_t^{\mathrm{mix}} \in \mathbb{R}^{d_c}$ is the mixture context vector at masked frame $t \in \mathcal{M}$, $\mathbf{W}_p \in \mathbb{R}^{d_e \times d_c}$ projects into prototype space $\mathbf{e}_c \in \mathbb{R}^{d_e}$ ($K \in \{100, 500\}$), and $\operatorname{sim}(\cdot,\cdot) \in [-1, 1]$ is cosine similarity. Dividing by low temperature $T_{\mathrm{hub}} = 0.1$ is essential: because cosine similarity caps at `1`, leaving $T_{\mathrm{hub}} = 1$ gives a perfect positive match less than `3%` softmax probability across 100 classes.

Check the mixing numbers on a `10 s` primary clip ($\mathrm{RMS}=2$) mixed with `3 s` of interfering talk ($\mathrm{RMS}=2$) at `6 dB` SNR (roughly a `2×` amplitude ratio). Overlap is $\rho_{\mathrm{ovl}} = 3 / 10 = \mathbf{0.3 < 0.5}$, locking the primary speaker unambiguously, and $\gamma_{\mathrm{mix}} = 10^{-6/20} \approx \mathbf{0.5}$. Guessing clean primary labels through interference forces the encoder to internalize speaker tracking and denoising.

<a name="sec-2-3-3"></a>

### 2.3.3 Layer-Wise Specialization: Why the Top SSL Layer Is Rarely Optimal

When plugging a pretrained WavLM or HuBERT backbone into downstream ASR or codec distillation, grabbing the final Transformer layer is a common mistake. **SUPERB** (`arXiv:2105.01051`) and **Pasad et al.** (`arXiv:2107.04734`, `2211.03929`) revealed a clean bidirectional bottleneck. Shallow layers hug the waveform, preserving timbre and $f_0$. Upper-middle layers aggregate context to drive phoneme purity to its peak. The topmost layers sit directly underneath the masked acoustic cluster head, so they translate abstract phonemes back into local acoustic IDs—causing phoneme purity to dip while acoustic cues rebound.

![Figure 11: Layer-wise inverted-U phoneme purity, U-shaped speaker purity, and vocabulary-size K trade-off](../figures_en/fig11_ch02_kmeans_purity_layers.png)

*Figure 11 (controlled 12-phoneme simulation) shows inverted-U phoneme purity (Layer 1 `32.4%` → Layer 8 peak `89.2%` → Layer 12 dip `40.6%`) mirroring U-shaped speaker purity on the left. On the right, purity saturates once $K$ covers all phonemes; larger $K$ mainly reduces acoustic MSE. Always probe real checkpoints on a validation split.*

When a downstream task needs semantics, timbre, and prosody together, follow SUPERB and learn just $L$ scalar softmax weights across all layers (apply `LayerNorm` per layer first so high-norm layers cannot hijack the sum):

$$
\tilde{\mathbf{h}}_t = \sum_{l=1}^{L} w_l\, \mathbf{h}_t^{(l)}, \qquad
w_l = \frac{\exp(\lambda_l)}{\sum_{j=1}^{L}\exp(\lambda_j)}
\tag{2-10}
$$

Here $\mathbf{h}_t^{(l)} \in \mathbb{R}^{d_a}$ is the layer-$l$ hidden state, $\lambda_l \in \mathbb{R}$ is a learnable scalar logit, and $w_l$ are non-negative weights summing to `1`. For three layers (shallow, middle, top) with logits `[0, 2, 0]`, the middle layer receives $w_2 = e^2 / (e^2 + 2) \approx \mathbf{79\%}$ while the shallow and top layers share about **`10.5%`** each.

<a name="sec-2-3-4"></a>

### 2.3.4 Active Encoder Pillars: BEST-RQ / NEST, AuT & Multi-Domain Backbones

Multi-round offline $k$-means becomes an I/O bottleneck at tens of millions of hours. To eliminate clustering overhead, **BEST-RQ** (`arXiv:2202.01855`) uses a **frozen random projection matrix and frozen random codebook**: multiply each Mel frame by the fixed matrix, pick the nearest random codeword, and get instant pseudo-labels at zero clustering cost. Building on that idea, **NVIDIA NEST** (`arXiv:2408.13106`) combines `8×` FastConformer downsampling, BEST-RQ frozen quantization, and WavLM-style noise mixing into an open multilingual base. Alongside it, weak supervision and omni front-ends converge on **Whisper**, **Qwen3/3.5/3.8-Omni AuT** (`12.5 / 6.25 Hz`), and fully open multi-domain **OpenBEATs** (`arXiv:2507.14129`):

| Active Encoder Pillar | Core Mechanism / Supervision | Input → Native Rate | Industrial Role & Downstream Use |
|---|---|---|---|
| **WavLM** | Offline cluster masked CE + overlap denoising | `16 kHz PCM → 50 Hz` | Phoneme & speaker reference; Mimi/ZipCodec semantic teacher |
| **BEST-RQ / NVIDIA NEST** | Frozen random quantization + FastConformer `8×` + mixing | `16 kHz Mel → 12.5–25 Hz` | Low-cost multilingual SSL foundation at massive scale |
| **Whisper / SenseVoice** | Weak transcription supervision / 0-param LFR + SAN-M | `16 kHz Mel → 50 / 16.67 Hz` | Noisy multi-accent ASR and classic Audio-LLM entry point |
| **Qwen3 / 3.5 / 3.8-Omni AuT** | 20M-hour speech + general audio, dynamic chunk windows | `16 kHz 128-Mel → 12.5 / 6.25 Hz` | Native low-rate omni hearing backbone (3.8 adds FOA spatial path) |
| **OpenBEATs / EAT / MERT·MuQ** | 2D patch iterative VQ / EMA latent pred / CQT+RVQ | `16–24 kHz spec → 25–75 Hz` | Soundscapes, music QA, and REPA generation alignment teachers |

Multilingual and long-tail encoder families (XLS-R, MMS, w2v-BERT 2.0, Data2Vec 2.0, mHuBERT-147, XEUS, SPARC, Sylber) and version matrices are maintained in the course [Ecosystem Dashboard (`ecosystem.html`)](../site_en/ecosystem.html#tab-repos) and [HB-01 §5](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md#sec-5).

![Figure 2-ARCH-1: End-to-end architecture comparison across four SSL auditory front-end families (WavLM / BEST-RQ / BEATs / EAT-MERT)](../figures_en/svg/svg_arch_ch02_ssl_wavlm_beats_mert.svg)

*Figure 2-ARCH-1 compares the end-to-end block diagrams, tensor shapes, and pseudo-label pipelines across four SSL encoder families—helping you match speech backbones, massive multilingual scale, general soundscapes, and music alignment directly.*

#### End-to-End Dissection of Four SSL Front-End Families (WavLM Flagship + Three Compact Cards)

- **Flagship · WavLM (Offline Clustering + Overlapped Denoising Benchmark)**: Mixes `16 kHz` primary speech online with noise or interfering speech (capped below `50%` overlap), then downsamples via a 7-layer strided CNN into `50 Hz` frames `(B, 50T, 768)`. A Transformer backbone with **Gated Relative Position Bias** predicts only the clean primary speaker's offline HuBERT $k$-means labels (two rounds, `K=100 → 500`) through a low-temperature cosine head. One shared checkpoint thus learns phonetics, speaker locking, and single-channel denoising—making WavLM the evergreen teacher for ASR, speaker verification, and Mimi semantic distillation. **Failure boundary**: its 1D single-speaker speech prior hits a structural ceiling on polyphonic soundscapes and orchestral music, and blindly taking the top layer hurts phoneme purity (use Eq. `2-10` SUPERB fusion or probe mid-upper layers).
- **BEST-RQ / NVIDIA NEST (Clustering-Free Frozen Random Projection)**: Compresses `100 Hz` Mel frames via `8×` FastConformer strides to `12.5–25 Hz` `(B, 12.5T, 512)`, multiplies by a completely frozen random matrix, and picks the nearest entry in a frozen codebook. Single-pass cross-entropy scales straight to tens of millions of multilingual hours without offline clustering I/O. **Failure boundary**: on very small datasets, random quantizers yield slightly lower phoneme purity than multi-round refined clusters.
- **BEATs / OpenBEATs (Iterative 2D Patch Bootstrapping)**: Slices spectrograms into `16×16` 2D time-frequency patches fed to a bidirectional ViT encoder (`75%` masking), alternating self-distillation with an iterative acoustic tokenizer from random initialization. It emits high-level sound-event tokens capturing polyphonic harmonics and sharp transients (SALMONN's soundscape partner). **Failure boundary**: full-utterance bidirectional attention is non-causal, requiring chunked front-ends for low-latency streaming.
- **EAT & MERT (EMA Latent Prediction / Music CQT Dual Teacher)**: EAT pairs `80%` large inverse-block masking with a `0.999` EMA teacher under frame-plus-clip MSE alignment for strong general audio understanding. MERT combines an acoustic RVQ teacher with a Constant-Q Transform (`CQT`) teacher spaced at 12 semitones per octave, keeping chord geometry invariant across octaves as the go-to music REPA teacher in Chapter 8. **Failure boundary**: both trail speech-specialized WavLM on fine phoneme boundary precision.

<a name="sec-2-3-5"></a>

### 2.3.5 Latent Representation Prediction (EAT) & Music SSL (MERT / MuQ)

Speech encoders treat audio as a single-voice 1D sequence, whereas rain over acoustic guitar or an orchestral chord is inherently 2D time-frequency polyphony. General-audio encoders therefore slice spectrograms into 2D patches (such as `16×16`) and predict **latent representations from an Exponential Moving Average (EMA) teacher** rather than raw pixels. Updating the gradient-free teacher slowly with high momentum $\eta \in (0.99, 0.9999)$ via $\boldsymbol{\theta}_{\mathrm{tea}} \leftarrow \eta\,\boldsymbol{\theta}_{\mathrm{tea}} + (1 - \eta)\,\boldsymbol{\theta}_{\mathrm{stu}}$ prevents trivial collapse to zero vectors.

**EAT** (`arXiv:2401.03497`) sharpens this with **inverse block masking**: instead of scattering tiny random holes that local interpolation solves easily, it blacks out `80%` of the spectrogram in large contiguous blocks and leaves only a few visible islands. The student matches both masked patch features and the utterance-level pooled vector via squared error:

$$
\mathcal{L}_{\mathrm{EAT}}
= \frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}}
   \left\|\hat{\mathbf{h}}_{t}^{\mathrm{stu}} - \bar{\mathbf{h}}_{t}^{\mathrm{tea}}\right\|_2^2
 + \left\|\hat{\mathbf{g}}^{\mathrm{stu}} - \bar{\mathbf{g}}^{\mathrm{tea}}\right\|_2^2
\tag{2-11}
$$

Here $\hat{\mathbf{h}}_t^{\mathrm{stu}}, \bar{\mathbf{h}}_t^{\mathrm{tea}} \in \mathbb{R}^{d_a}$ are the student prediction and top-$K_L$ normalized teacher target on masked patch $t \in \mathcal{M}$, and $\hat{\mathbf{g}}^{\mathrm{stu}}, \bar{\mathbf{g}}^{\mathrm{tea}}$ are clip-level mean embeddings (removing this global term weakens clip classification and retrieval). If a masked patch error is `[2, -1, 0, 1]` (squared norm `6`) and the global error is `[1, 1, 0, 0]` (squared norm `2`), total loss is $\mathcal{L}_{\mathrm{EAT}} = 6 + 2 = \mathbf{8}$. At momentum $\eta = 0.999$, each step mixes in only `0.1%` new weight, so `37%` of the initial weight still persists after `1,000` steps.

**Music Self-Supervision (MERT / MuQ)**. Speech Mel filterbanks widen sharply at high frequencies, distorting musical overtones spaced strictly by **12 semitones per octave (ratio $2^{1/12}$)**. To preserve harmonic geometry, **MERT** (`arXiv:2306.00107`) pairs an acoustic RVQ teacher with a **Constant-Q Transform (CQT)** music-theory teacher whose bins align across octaves, making it the standard REPA teacher for music flow matching in [Chapter 8](08_music-sfx-av-generation.md). In parallel, **MuQ and MuQ-MuLan** (`arXiv:2501.01108`) replace offline clustering with learnable Mel-RVQ and align representations with bilingual music descriptions. Earlier 2D spectrogram and contrastive lineages are indexed in [`ecosystem.html`](../site_en/ecosystem.html#tab-repos) and [HB-01 §5](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md#sec-5).

---

<a name="sec-2-4"></a>

## 2.4 Five Cross-Modal Projector Adapters & Frame-Rate Compression

Once an encoder emits `50 Hz` continuous features $\mathbf{H}_a \in \mathbb{R}^{B \times T' \times d_a}$, why insert a dedicated adapter before the LLM? Run the VRAM ledger on a **10-minute recording (`600 s` + `128` text tokens)** for a 32-layer backbone with $H_{\mathrm{kv}}=8$, $d_h=128$, BF16 (`128 KiB` per token, matching `E02-16`). Feeding `50 Hz` raw creates `30,000` steps and consumes **`3,766 MiB`** of KV cache. Compressing `4×` to `12.5 Hz` cuts length to `7,500` steps, slashes attention pairs by **`15.6×`**, and drops KV cache to **`953.5 MiB`**.

![Figure 97: Output tensor shapes and token counts of five cross-modal adapters on a 10 s 50 Hz utterance](../figures_en/fig97_concept_five_adapters.png)

*Figure 97 feeds the same `10 s`, `50 Hz` (`500` frames, roughly 25 words/characters) clip into five adapters: the left two lock `4×` compression to `125` steps, the middle two approach text length (`30` and `~25` steps), and the rightmost keeps audio external for `0` prefix tokens. Selection trades temporal precision, VRAM, and deep multi-hop reasoning.*

<a name="sec-2-4-1"></a>

### 2.4.1 Fixed-Clock Workhorses: Frame-Stack MLP & Causal Strided Conv1D

Two simple adapters shorten `(B, 500, d_a)` by factor $r$ on a fixed clock. **Frame-Stack MLP** (SLAM-ASR `arXiv:2402.08846` uses $r=5$; Voxtral Realtime exit uses $r=4$; Ultravox uses $r=8$) concatenates every $r$ adjacent frames into an $r d_a$-dimensional vector and projects it through a two-layer MLP to $d_{\mathrm{llm}}$. Four 2-D frames `(1,2), (3,4), (5,6), (7,8)` with $r=2$ become two 4-D frames `(1,2,3,4), (5,6,7,8)`—halving sequence length with zero dropped numbers.

**Strided Conv1D** aggregates frames through a sliding window of width $k$ (often $k > r$, e.g., $k=5, r=4$, so adjacent windows overlap slightly without tearing consonants). Setting left padding $p_L = k - 1$ and right padding $p_R = 0$ preserves strict causality:

$$
\mathbf{Z}_a^{\mathrm{conv}}[b, t, o]
= b_o + \sum_{c=1}^{d_a}\sum_{u=0}^{k-1} W_{\mathrm{conv}}[o, c, u]\, \mathbf{H}_a^{\mathrm{pad}}[b,\, r t + u,\, c], \qquad
T_a = \left\lfloor \frac{T' + p_L + p_R - k}{r} \right\rfloor + 1
\tag{2-12}
$$

Here $\mathbf{H}_a^{\mathrm{pad}}$ is the zero-padded feature sequence under $(p_L, p_R)$, $r$ and $k$ are stride and kernel width, $\mathbf{W}_{\mathrm{conv}} \in \mathbb{R}^{d_{\mathrm{llm}} \times d_a \times k}$ and $b_o$ are weights and bias, and $T_a$ is the exact output length.

Bridging `d_a = 1280` to an 8B backbone (`d_llm = 4096`) takes roughly **`37.8M`** parameters for an `r=4` Frame-Stack MLP (`58.7M` at `r=8`) and **`26.2M`** for a `k=5` Strided Conv1D (`E02-12`). On `10 s` ($T'=500$) with $k=5, r=4, p_L=4, p_R=0$, Eq. `(2-12)` gives $T_a = \lfloor(500+4-5)/4\rfloor + 1 = \mathbf{125}$ steps. Streaming chunks must persist a $(k-1)$-frame ring buffer and stride phase across chunk boundaries, adding right padding only at end-of-utterance flush.

<a name="sec-2-4-2"></a>

### 2.4.2 Window-Level Q-Former Cross-Attention Resampler

For long-audio summarization, **Q-Former** (adapted from BLIP-2 `arXiv:2301.12597` and Flamingo `arXiv:2204.14198`) acts like a secretary holding $N_q$ fixed questions. It slices audio into $M_w = \lceil T'/W \rceil$ windows of width $W$ (SALMONN `arXiv:2310.13289` sets $W = 17$ frames, or `0.34 s`), summarizes each window via cross-attention with learnable queries $\mathbf{Q}$, and concatenates the summaries in order:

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

Here $\mathbf{H}_a^{(w)} \in \mathbb{R}^{W \times d_a}$ is window $w$, $\mathbf{Q} \in \mathbb{R}^{N_q \times d_q}$ is the shared query bank, and $\mathbf{W}_K, \mathbf{W}_V, \mathbf{W}_O$ are projection matrices totaling only **`5.1M`** parameters (`E02-13`). On `10 s` at `50 Hz` (`500` frames) with $W=17, N_q=1$, output shrinks to $\lceil 500/17 \rceil = \mathbf{30}$ steps (`3.0 Hz`; `102` frames map to exactly `6` steps in `E02-13`). Windows wider than `0.3 s` with a single query blur sub-window syllable timestamps, and long silences still emit empty window tokens.

> **Beginner Shape Check: Who Plays `Q` and Who Plays `K / V`?**
> Across both Q-Former and gated cross-attention below, beginners routinely wire queries `Q` and keys/values `K/V` backward. Check the matrix shapes using **`10` text tokens (or query slots) `(10, d)`** and **`300` audio frames `(300, d)`**:
>
> - **Right wiring (short queries as `Q`, long audio as `K/V`)**: Multiplying `(10, d)` by `K^T` `(d, 300)` gives a **`(10, 300)`** score matrix, and multiplying by `V` `(300, d)` locks the output to **`(10, d)`**. Each query pulls what it needs from `300` frames while keeping sequence length pinned at `10`.
> - **Reversed wiring (long audio as `Q`, short text as `K/V`)**: Multiplying `(300, d)` by `(d, 10)` and `(10, d)` blows output length up **`30×`** to **`(300, d)`**, defeating compression completely. Keep one rule of thumb: **whoever sets the output step count plays `Q`; whichever audio bank gets searched plays `K` and `V`.**

<a name="sec-2-4-3"></a>

### 2.4.3 CIF / C-Former Content-Adaptive Soft Integration Water Level

To spend zero tokens on silence and denser tokens on rapid speech, **Continuous Integrate-and-Fire (CIF)** (`arXiv:1905.11235`) and **X-LLM C-Former** (`arXiv:2305.04160`) predict a scalar weight $\alpha_t = \sigma(\mathbf{w}_\alpha^\top\mathbf{h}_t + b_\alpha) \in (0, 1)$ per frame and pour it into a cup. While cumulative level $a + \alpha_t$ stays below threshold $\beta_{\mathrm{cif}}$ (typically `1.0`), the cup keeps filling. Once full, the frame splits into $\alpha_{t,1}$ to top off the cup and overflow $\alpha_{t,2}$ carried to the next cup, firing a weighted feature $\mathbf{z}_j$ under exact mass conservation $\tilde{L}\,\beta_{\mathrm{cif}} + a_{\mathrm{rem}} = \sum_{t=0}^{T'-1}\alpha_t$:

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

Here $\mathbf{h}_t \in \mathbb{R}^{d_a}$ is frame $t$, $a$ and $\mathbf{c}$ are the water level and feature accumulator (both initialized to zero), $\mathbf{W}_p \in \mathbb{R}^{d_{\mathrm{llm}} \times d_a}$ is the output projection (`~5.2M` parameters), $\tilde{L} = \lfloor(\sum \alpha_t)/\beta_{\mathrm{cif}}\rfloor$ is the emitted count, and $a_{\mathrm{rem}}$ is the tail remainder. Adding a quantity loss $|\sum \alpha_t - L_{\mathrm{target}}|$ during training compresses a 25-unit `10 s` clip to roughly `25` tokens.

Trace six frames in pure integers by scaling $\beta_{\mathrm{cif}} = 1.0$ by `10×` to cup capacity `10`. Given weights `[1, 4, 7, 1, 5, 5]` (matching Figure 2-SVG-1, sum `23`): the first two frames fill to `1 + 4 = 5`. Frame 2 adds `7` to reach **`12 ≥ 10`**, using `5` to fire $\mathbf{z}_1$ and spilling **`2`** forward. Frame 3 (pause) nudges it to `3`; frame 4 adds `5` to `8`; frame 5 adds `5` to reach **`13 ≥ 10`**, firing $\mathbf{z}_2$ with remainder **`3`**. Conservation checks out exactly: `2 × 10 + 3 = 23`.

![Figure 2-SVG-1: CIF soft-integration water level and multi-stage frame-rate compression chain](../figures_en/svg/svg_ch02_cif_waterlevel.svg)

*Figure 2-SVG-1 (top) branches a `10 s` clip after `50 Hz` into fixed-stride downsampling (`125` steps) versus content-adaptive CIF (`~25` steps skipping silence). The bottom panel traces exact threshold firing and overflow carry-over at `t=2` and `t=5`.*

<a name="sec-2-4-4"></a>

### 2.4.4 Gated Cross-Attention & the 10-Minute Audio KV Memory Ledger

For recordings spanning tens of minutes, **Audio Flamingo 1 / 2** (`arXiv:2402.01831`, `2503.03983`) keep audio features $\mathbf{Z}_a$ outside text self-attention and inject them only at interleaved layers through a gated residual $\tanh(\gamma_l)$. Zero-initializing $\gamma_l = 0$ makes $\tanh(0) = 0$ for an identity cold start, while bounding the gain inside $(-1, 1)$ protects the frozen text backbone:

$$
\mathbf{Y}_{\mathrm{txt}}^{(l)}
= \mathbf{X}_{\mathrm{txt}}^{(l)}
+ \tanh(\gamma_l)\,
  \operatorname{Softmax}\!\left(\frac{\left(\mathbf{X}_{\mathrm{txt}}^{(l)}\mathbf{W}_Q\right)\left(\mathbf{Z}_a\mathbf{W}_K\right)^\top}{\sqrt{d_k}}\right)
  \left(\mathbf{Z}_a\mathbf{W}_V\right)\mathbf{W}_O
\tag{2-15}
$$

Here $\mathbf{X}_{\mathrm{txt}}^{(l)}, \mathbf{Y}_{\mathrm{txt}}^{(l)} \in \mathbb{R}^{B \times L_{\mathrm{txt}} \times d_{\mathrm{llm}}}$ are text states before and after injection, $\mathbf{Z}_a$ is the external audio context, and the four projections total `67.1M` parameters (`E02-15` verifies zero shift at $\gamma = 0$ and $\tanh(0.8) \approx 0.66$).

Why does external cross-attention save orders of magnitude in compute on 10-minute audio? Expanding prefix self-attention pairs $(L_{\mathrm{txt}} + T_a)^2 = L_{\mathrm{txt}}^2 + 2 L_{\mathrm{txt}} T_a + T_a^2$ reveals the culprit: external cross-attention deletes the quadratic audio-to-audio term **$T_a^2$**, leaving only $L_{\mathrm{txt}}^2 + L_{\mathrm{txt}} T_a$. For prefix adapters, compressing by factor $r$ yields linear $r\times$ KV savings and quadratic $r^2\times$ attention savings:

$$
\frac{\mathrm{KV}_{\mathrm{raw}}}{\mathrm{KV}_{r}}
= \frac{T' + L_{\mathrm{txt}}}{T'/r + L_{\mathrm{txt}}} \xrightarrow{T' \gg L_{\mathrm{txt}}} r, \qquad
\frac{C_{\mathrm{raw}}}{C_{r}}
= \frac{(T' + L_{\mathrm{txt}})^2}{(T'/r + L_{\mathrm{txt}})^2} \xrightarrow{T' \gg L_{\mathrm{txt}}} r^2
\tag{2-16}
$$

Here $C_{\mathrm{raw}}$ and $C_r$ denote single-layer self-attention pairs for raw `50 Hz` and $r\times$-compressed prefixes, and $\mathrm{KV}_{\mathrm{raw}}/\mathrm{KV}_r$ is the backbone KV-cache ratio. External cross-attention locks backbone self-attention KV to $L_{\mathrm{txt}}$ alone, though you still budget static cross-attention KV (`7,500` frames across 8 interleaved layers add `234.4 MiB`).

The ledger below compares all five adapters on a **10-minute clip (`600 s`, `50 Hz`, $L_{\mathrm{txt}} = 128$, `128 KiB/token`, `E02-16`)**:

| Adapter Configuration (10-Minute Clip) | Audio Tokens / Rate | Attention Pairs | Compute Cut vs. 50 Hz | Backbone Self-Attn KV (`MiB`) |
|---|---|---|---|---|
| Uncompressed `50 Hz` Prefix | `30,000` (`50.0 Hz`) | `9.08 × 10⁸` | `1.0×` | `3,766.0` |
| **1. Frame-Stack MLP (`r=4`)** | `7,500` (`12.5 Hz`) | `5.82 × 10⁷` | `15.6×` | `953.5` |
| **1b. Frame-Stack MLP (`r=8`)** | `3,750` (`6.25 Hz`) | `1.50 × 10⁷` | `60.4×` | `484.8` |
| **2. Strided Conv1D (`s=4`)** | `7,500` (`12.5 Hz`) | `5.82 × 10⁷` | `15.6×` | `953.5` |
| **3. Window Q-Former (`W=17`)** | `1,765` (`2.94 Hz`) | `3.58 × 10⁶` | `253.3×` | `236.6` |
| **4. CIF / C-Former (adaptive)** | `2,100` (`~3.5 Hz`) | `4.96 × 10⁶` | `182.9×` | `278.5` |
| **5. Gated XATTN (`12.5 Hz` external)** | `7,500` (`0` prefix) | **`9.76 × 10⁵`** | **`929.7×`** | **`16.0`** (+ static external KV) |

![Figure 12: Per-minute prefix token counts and quadratic attention savings across seven projectors](../figures_en/fig12_ch02_projector_compression.png)

*Figure 12 plots per-minute prefix tokens and quadratic attention reductions (`4×` saves `16×`, `8×` saves `64×`, Window Q-Former saves `278×`). Yet **Audio Flamingo 3** (`arXiv:2507.08128`) abandoned external cross-attention and returned to a plain MLP prefix, because external audio cannot participate in deep multi-hop alternating reasoning across every LLM layer (see [Chapter 7](07_audio-understanding-reasoning.md)).*

![Figure 2-ARCH-2: Auditory front-end to LLM projector architecture comparison (AuT / SALMONN / Voxtral / SLAM-ASR)](../figures_en/svg/svg_arch_ch02_aut_salmonn_adapters.svg)

*Figure 2-ARCH-2 connects front-end downsampling and five projector families into three complete industrial pipelines, annotating exact 10-minute prefix step counts and backbone KV-cache budgets.*

#### End-to-End Comparison of Three Representative Industrial Pipelines (AuT / SALMONN / Voxtral + SLAM-ASR)

- **Qwen-Omni AuT (Native Entry-Stem Compression)**: Feeds `100 Hz` 128-Mel dynamic windows (chunked to real utterance length without `30 s` padding) through three `Conv2D` stages for `8×` compression down to `12.5 Hz` (`165 ms` waveform span, `70 ms` conv lookahead; four stages reach `6.25 Hz`), followed by chunked Transformer blocks and a light projector. Ten minutes of audio take just `7,500` steps and `953.5 MiB` of backbone KV cache (`484.8 MiB` at `6.25 Hz`). **Failure boundary**: fixed-clock entry downsampling still spends steps on long silence, and streaming retains chunk lookahead.
- **SALMONN Dual Encoder (Speech + Soundscape Concat + Window Q-Former)**: Concatenates `50 Hz` Whisper speech features with BEATs soundscape features frame by frame, then runs a single-query `W=17` (`0.34 s`) Window Q-Former for `17×` compression to `~3.0 Hz`. Ten minutes shrink to `1,765` steps and `236.6 MiB` KV (`253×` attention reduction). **Failure boundary**: windows wider than `0.3 s` blur syllable timestamps, and long silences still emit empty windows.
- **Voxtral Realtime + SLAM-ASR Lineage (Zero-Lookahead Causal + Exit Projector)**: Voxtral uses a 2-layer strict causal stem down to `50 Hz` plus 32 layers of `15 s` causal sliding-window attention (`0 ms` lookahead), then applies an `r=4` Frame-Stack MLP at the exit to deliver `12.5 Hz` tokens to the LLM. The right column summarizes the five projector trade-offs led by SLAM-ASR: compressing prefixes by $r\times$ saves $r\times$ KV and $r^2\times$ attention compute, whereas external gated cross-attention weakens deep multi-hop reasoning and overly aggressive Q-Former/CIF compression hurts temporal localization.

![Figure 13: Native backbone frame rates vs. projected LLM interface rates across major audio encoders](../figures_en/fig13_ch02_audio_encoder_rates.png)

*Figure 13 shows real-time LLM interfaces converging tightly on the `12.5 Hz` (`80 ms`) green band, while Ultravox and Qwen3.5-Omni push down to `6.25 Hz` to cut long-context costs at a `160 ms` hop price. Cross-rate audiovisual clock alignment (TMRoPE) is covered in [Chapter 6 §6.3](06_multistream-omni-architectures.md#sec-6-3).*

<a id="omni-mini-1b"></a>

> **Omni-Mini Milestone 1b / 9 (Day 3 · Front-End RF & Downsampling)**: Continuing from [Chapter 0 Milestone 1a](00_math-foundations.md#omni-mini-1a), run `.venv/bin/python scripts/omni_lab.py run E02-05` and complete `todo_e02_01_empty_mel_bands` and `todo_e02_05_conv_rf_and_waveform_span` in `codes/chapters/ch02/student/stubs.py`. Next stop: [Chapter 3 Milestone 2](03_neural-codecs-tokenizers.md#omni-mini-2) to build a discrete audio codebook.

---

<a name="sec-2-5"></a>

## 2.5 Failure-Boundary Ledger, Engineering Selection & Workbook

<a name="sec-2-5-1"></a>

### 2.5.1 Chapter Failure-Boundary Ledger

| Mechanism | Falsifiable Failure Boundary | Engineering Audit / Remedy |
|---|---|---|
| **Mel Scale & Dead Bands** | Mixing HTK and Slaney shifts white-noise band ratio by `6.5×` (`+8.1 dB`); `128-Mel` at `N_fft=400` yields 4 empty HTK bands | Lock identical forward/inverse scale across train & serve; zero-pad `128-Mel` to `N_fft=1024` |
| **Pseudo-Causal Streaming** | One centered conv or 1 future attention frame leaks non-zero drift into past frames when future samples change | Enforce left padding $p_L=(k-1)d$ end-to-end and persist ring buffer plus stride phase across chunks |
| **Speech-Only SSL Blindness** | 1D single-speaker SSL (WavLM) hits a structural ceiling on polyphonic music and complex soundscapes | Pair with OpenBEATs / EAT / MERT·MuQ or adopt a multi-domain native AuT encoder |
| **Blindly Taking Top SSL Layer** | The final layer suffers phoneme purity dip near the acoustic cluster head (Fig. 11: `89.2%` at L8 → `40.6%` at L12) | Probe layers on a dev set or use Eq. `(2-10)` learnable layer fusion with `LayerNorm` |
| **Q-Former / CIF Overreach** | Windows `> 0.3 s` with `1` query blur syllable timestamps; unconstrained CIF accumulates tiny positive bias in silence into ghost tokens | Use fixed-clock MLP/Conv for live interaction; gate CIF with VAD and a length cap |

<a name="sec-2-5-2"></a>

### 2.5.2 Five-Scenario Front-End & Adapter Selection Matrix

| Target Application | Recommended Front-End & Encoder | Recommended Adapter & Interface Rate | Cross-Chapter Link |
|---|---|---|---|
| **High-Accuracy Multilingual ASR / LLM-ASR** | Whisper-v3-turbo / SenseVoice / NVIDIA NEST | Frame-Stack MLP (`r=4` or `5`) / LFR (`10–16.7 Hz`) | Decoding in [Chapter 4](04_asr-translation-speaker.md) |
| **General Soundscape & Music QA** | Qwen3/3.5-Omni AuT or Whisper + OpenBEATs / MERT·MuQ | Light MLP / Strided Conv (Q-Former for long clips, `3–12.5 Hz`) | Music generation in [Chapter 8](08_music-sfx-av-generation.md) |
| **Low-Latency Streaming & Full-Duplex** | Voxtral Realtime causal encoder / causal FastConformer | `4×` Frame-Stack MLP / strict causal Conv1D (`12.5 Hz`) | Full-duplex in [Chapters 9–10](09_full-duplex-dialogue.md) |
| **Long Recordings (10 min – hours)** | Qwen3.5/3.8-Omni AuT (`6.25 Hz`) / chunked sliding window | High-ratio MLP (`r=8`) / Window Q-Former / XATTN (`2.9–6.25 Hz`) | Serving in [Chapter 14](14_streaming-serving-edge.md) |
| **Discrete Codec Semantic Teacher** | Frozen WavLM / w2v-BERT 2.0 / SenseVoice | Eq. `(2-10)` layer fusion or dev-picked middle layer (`25–50 Hz`) | Distillation in [Chapter 3](03_neural-codecs-tokenizers.md) |

> **Baton → Chapter 3**: We have now compressed `16 kHz` continuous waveforms cleanly down to `12.5 Hz` or `6.25 Hz` vector streams that fit comfortably inside an LLM's context window. Yet a continuous encoder is strictly a one-way street—it lets the model hear, not speak back into crisp air pressure. [Chapter 3 · Neural Audio Codecs, Discrete Tokenizers, and Streaming Vocoders](03_neural-codecs-tokenizers.md) completes the return half of the bridge, turning continuous latents into discrete integer indices and synthesizing click-free speech in under `100 ms`.

### Hands-On Micro-Toys & Standalone Workbook (E02-01–E02-16, 16 Exercises)

> To keep the core chapter focused on intuition and principles without spoiling solutions inline, all **16 zero-GPU exercises (`E02-01–E02-16`)** live in Volume III.
>
- **10-Second Audible Collapse Micro-Toy (`toy01`)**: Run `.venv/bin/python scripts/omni_lab.py toy 01` to audition un-antialiased folding noise against `4 ms / 128 ms` STFT uncertainty smear (supports `--in your_voice.wav` and `--student` verification).
- **Open full workbook & solutions**: [Chapter 2: Acoustic Front-Ends, SSL Encoders & Projectors Workbook (16 exercises)](../exercises_en/ex02_acoustic-frontends-ssl.md)
- **Verify student implementation**: `.venv/bin/python scripts/omni_lab.py check E02-01` or `check ch02`

## Primary References & Further Reading

1. **Time-Frequency Front-Ends & Regularization**: Slaney, M. (1998), *Auditory Toolbox*; Park, D. S. et al. (2019), *SpecAugment* ([arXiv:1904.08779](https://arxiv.org/abs/1904.08779)).
2. **Speech Self-Supervised Learning & Layer Probing**: Baevski, A. et al. (2020), *wav2vec 2.0* ([arXiv:2006.11477](https://arxiv.org/abs/2006.11477)); Yang, S.-W. et al. (2021), *SUPERB* ([arXiv:2105.01051](https://arxiv.org/abs/2105.01051)); Hsu, W.-N. et al. (2021), *HuBERT* ([arXiv:2106.07447](https://arxiv.org/abs/2106.07447)); Pasad, A. et al. (2021/2022), *Layer-wise Analysis of SSL Speech Models* ([arXiv:2107.04734](https://arxiv.org/abs/2107.04734), [arXiv:2211.03929](https://arxiv.org/abs/2211.03929)); Chen, S. et al. (2022), *WavLM* ([arXiv:2110.13900](https://arxiv.org/abs/2110.13900)); Chiu, C.-C. et al. (2022), *BEST-RQ* ([arXiv:2202.01855](https://arxiv.org/abs/2202.01855)); Huang, H. et al. / NVIDIA (2024), *NEST* ([arXiv:2408.13106](https://arxiv.org/abs/2408.13106)).
3. **Weak Supervision & Omni Front-Ends**: Whisper ([arXiv:2212.04356](https://arxiv.org/abs/2212.04356)); FastConformer ([arXiv:2305.05084](https://arxiv.org/abs/2305.05084)); SenseVoice ([arXiv:2407.04051](https://arxiv.org/abs/2407.04051)); Qwen3/3.5/3.8-Omni ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765), [arXiv:2604.15804](https://arxiv.org/abs/2604.15804), [arXiv:2609.25611](https://arxiv.org/abs/2609.25611)); Voxtral Realtime ([arXiv:2602.11298](https://arxiv.org/abs/2602.11298)).
4. **General Audio & Music Representations**: OpenBEATs ([arXiv:2507.14129](https://arxiv.org/abs/2507.14129)); MERT ([arXiv:2306.00107](https://arxiv.org/abs/2306.00107)); EAT ([arXiv:2401.03497](https://arxiv.org/abs/2401.03497)); MuQ & MuQ-MuLan ([arXiv:2501.01108](https://arxiv.org/abs/2501.01108)).
5. **Cross-Modal Projector Adapters**: CIF ([arXiv:1905.11235](https://arxiv.org/abs/1905.11235)); Flamingo ([arXiv:2204.14198](https://arxiv.org/abs/2204.14198)); BLIP-2 ([arXiv:2301.12597](https://arxiv.org/abs/2301.12597)); X-LLM ([arXiv:2305.04160](https://arxiv.org/abs/2305.04160)); SALMONN ([arXiv:2310.13289](https://arxiv.org/abs/2310.13289)); SLAM-ASR ([arXiv:2402.08846](https://arxiv.org/abs/2402.08846)); Audio Flamingo 1–3 ([arXiv:2402.01831](https://arxiv.org/abs/2402.01831), [arXiv:2503.03983](https://arxiv.org/abs/2503.03983), [arXiv:2507.08128](https://arxiv.org/abs/2507.08128)).
