# Chapter 0 · Just-in-Time Signal, Information & Sequence Attention Foundations

🌐 [简体中文](../chapters/00_math-foundations.md) ｜ **English**

> **Reading Pace**: 45 min close reading (Gate 1A 20 min + Gate 1B 25 min) · 5 min listening · 10 min micro-toys
>
> **Skip-to-Audio-Delta (for LLM Engineers)**: Already fluent in Softmax, KL divergence, GQA KV caching, and 1D RoPE? Skip §0.1.3–§0.1.4 and §0.2.4–§0.2.5 and read only **§0.1.1 (aliasing), §0.1.2 (quantization & crest factor), §0.2.1–§0.2.2 (STFT, Hann COLA & Mel spectrograms), and §0.2.3 (causal dilated convolutions)**. Twenty minutes is enough to close the entire acoustic gap.

Speech and omni-modal language models blend three toolkits: acoustic signal processing, information theory, and sequence neural networks. This chapter keeps only the minimal math needed for Chapters 1–2 and every hardware budget in the book. It moves linearly from time sampling to amplitude quantization, probability distributions, time-frequency analysis, causal convolutions, and attention with positional encoding. Every specialized derivation—`VQ/RVQ/FSQ`, `CTC`, `OT-CFM`, `TMRoPE`, and audio reinforcement learning—waits until its own home chapter; see the quick index in [§0.3.1](#sec-0-3-1).

> **Zero-Background Primer: Four Deep-Learning Building Blocks** (skip straight to §0.1 if you already train neural networks):
>
> - **Tensor shape `(B, T, D)`**: Picture a stack of spreadsheets. `B` is the batch size (how many recordings you process together), `T` is the number of time steps (rows per recording), and `D` is the feature dimension (columns describing sound at each step).
> - **Loss, gradient, and backpropagation**: Imagine walking downhill blindfolded to find the lowest valley. **Loss** is your current altitude (lower is better), the **gradient** points along the steepest slope under your feet, and **backpropagation** passes error signals backward layer by layer to nudge every parameter downhill.
> - **Weight matrices and freezing**: A neural network's weight matrices act like knobs on a mixing console, and training turns them to shrink the loss. **Freezing** a module locks its knobs under a glass cover so training adjusts only newly attached adapters without erasing existing skills.
> - **Pretraining, SFT, distillation, and GANs**: Pretraining builds general intuition via massive fill-in-the-blank practice; supervised fine-tuning (`SFT`) trains against labeled targets; distillation lets a compact student imitate a larger teacher; and a `GAN` pits a generator against a discriminator to sharpen audio realism.

---

<a name="sec-0-1"></a>

## 0.1 Gate 1A: Sampling, Quantization & Decibels, Softmax & Asymmetric KL

Sound in air is a continuous pressure wave, whereas computers compute on discrete arrays and finite-precision floats. Gate 1A brings continuous waves into probability space in four steps using only real numbers, logarithms, and basic trigonometry—no complex numbers and no backpropagation. Finishing Gate 1A unlocks [Chapter 1](01_problem-definition.md) immediately.

![Figure 88: Four-gate mathematical roadmap and chapter dependency map](../figures_en/fig88_concept_gate_roadmap.png)

The book splits its math into four on-demand gates. Gates 1A and 1B on the left form this chapter's foundation; Gates 2a and 2b arrive just in time across Chapters 3–6; and Gate 3 lives in [Appendix C](23_appendix-advanced-math.md) for on-demand reference.

<a name="sec-0-1-1"></a>

### 0.1.1 Sampling Theorem, Nyquist Aliasing & the Gibbs Phenomenon

Spinning car wheels in movies often look as if they are turning backward. The wheel never reversed; the camera simply took too few snapshots per second. Once a spoke rotates more than half a turn between frames, your eye connects the dots along the shorter backward arc. A microphone obeys the exact same rule: recording instantaneous pressure every $T_s = 1 / f_s$ seconds produces the discrete sequence $x[n] = x(n T_s)$.

High-school trigonometry explains the hard frequency limit. Shifting a frequency by one full $f_s$ changes the phase step between consecutive samples by exactly $2\pi$ (one full circle), leaving every discrete sample unchanged. Whenever a true frequency exceeds the folding (Nyquist) frequency $f_{\mathrm{nyq}} = f_s / 2$, its discrete samples land identically on a lower-frequency impostor—an irreversible distortion called **aliasing**:

$$
\begin{aligned}
f_s &> 2 f_{\max}, \\
f_{\mathrm{alias}}(f)
&= \left\lvert f - f_s \cdot
   \operatorname{round}\!\left(\frac{f}{f_s}\right) \right\rvert
\end{aligned}
\tag{0-1}
$$

Here $f_s$ is the sampling rate (`Hz`, snapshots per second), $f_{\max}$ is the highest frequency present in the original signal, $f$ is the true frequency of a sinusoidal component, $\operatorname{round}(\cdot)$ rounds to the nearest integer, and $f_{\mathrm{alias}}(f) \in [0, f_s/2]$ is the fake frequency observed after folding.

> **Quick Integer Check**: Sample an $f = 8\ \mathrm{Hz}$ sine wave at $f_s = 10\ \mathrm{Hz}$ (folding limit $5\ \mathrm{Hz}$). Since $\operatorname{round}(8/10) = 1$, Eq. `(0-1)` gives $f_{\mathrm{alias}} = \lvert 8 - 10 \times 1 \rvert = \mathbf{2\ \mathrm{Hz}}$. The $8\ \mathrm{Hz}$ wave lands point-for-point on an inverted $2\ \mathrm{Hz}$ sine wave. The same thing happens in telephony: sampling a crisp $6.5\ \mathrm{kHz}$ sibilant directly at $f_s = 8\ \mathrm{kHz}$ folds it down to $\lvert 6.5 - 8 \rvert = \mathbf{1.5\ \mathrm{kHz}}$, and no downstream neural network can ever separate that impostor back into $6.5\ \mathrm{kHz}$.

Why must the bound be strictly greater than $2 f_{\max}$ rather than greater than or equal? Right on the boundary $f = f_s / 2$, each sample jumps by $\pi$ radians, so $\sin(\pi n) = 0$ vanishes into pure silence. Practical audio formats therefore leave transition headroom: narrowband telephony uses $8\ \mathrm{kHz}$ ($0\text{–}4\ \mathrm{kHz}$, muffled but intelligible), wideband ASR uses $16\ \mathrm{kHz}$ (preserving `/s/` and `/f/` fricatives), high-fidelity dialogue and TTS use $24\ \mathrm{kHz}$, and music masters use $44.1 / 48\ \mathrm{kHz}$.

Before downsampling, an anti-aliasing low-pass filter must strip frequencies above $f_s / 2$. Yet that filter cannot drop vertically like an ideal brick wall. A razor-sharp frequency cutoff corresponds in time to a sliding weighted sum with a slowly decaying $\operatorname{sinc}$ wave (formalized as convolution in §0.2.3). This forces sharp plosives (`/p/`, `/t/`, `/k/`) to ring with a stubborn **`8.95%`** overshoot beside the edge—the **Gibbs phenomenon** (distinct from Gibbs' inequality in §0.1.4). Real resamplers reserve a smooth transition band across $0.45 f_s \to 0.50 f_s$. In code, never downsample by naive slicing (`wav[::2]`); always call a filtered resampler.

<details>
<summary>Optional Derivation: Aliasing Trigonometric Identity & the 8.95% Gibbs Overshoot Constant</summary>

For any integer $k$, because $2\pi k n$ is an exact multiple of $2\pi$, we have $\sin\!\bigl(2\pi \frac{k f_s - f}{f_s} n\bigr) = -\sin\!\bigl(2\pi \frac{f}{f_s} n\bigr)$: sine components invert phase upon folding while cosine components keep their sign. An ideal rectangular low-pass filter $H_{\mathrm{ideal}}(f) = \mathbb{I}(\lvert f \rvert \le f_c)$ has inverse Fourier transform $2 f_c \operatorname{sinc}(2 f_c t_{\mathrm{c}})$, whose first step overshoot equals $\operatorname{Si}(\pi)/\pi - 1/2 \approx 0.0895$ (full proof in Appendix C).

</details>

![Figure 1: Nyquist undersampling time-domain aliasing foldback and uniform PCM bit-depth SQNR scaling](../figures_en/fig01_ch00_sampling_aliasing.png)

Figure 1 (left) shows a high-frequency wave intersecting its inverted low-frequency alias at every sample point. The right panel previews the next section: every extra bit of uniform quantization buys roughly `6 dB` of signal-to-noise ratio.

> **Real Speech vs. Undersampled Aliasing Contrast** (lower your playback volume first): listen to the clean `16 kHz` English reference [hero_en_cafe_clean_3200ms.wav](../assets/audio/v2/hero/hero_en_cafe_clean_3200ms.wav), which keeps the full `0–8 kHz` band and crisp `/s/` sibilants intact. Next, compare it with the `4 kHz` undersampled sweep [ch00_alias_folded_4k.wav](../codes/chapters/ch00/audio/ch00_alias_folded_4k.wav), which hits the `2,000 Hz` Nyquist ceiling at `1.0 s` and folds back downward. Run `.venv/bin/python scripts/omni_lab.py toy 01` to hear `hero_en_cafe_clean_3200ms.wav` fold its high-frequency sibilants into low metallic artifacts under naive `4×` decimation.

<a name="sec-0-1-2"></a>

### 0.1.2 Uniform PCM Quantization, Crest Factor, Bitrate & Decibels

Sampling fixes *how often* we measure air pressure; **quantization** fixes *how many bits* store each sample. Partitioning $[-A_{\max}, +A_{\max}]$ into $2^{B_{\mathrm{bit}}}$ equal steps is like measuring height with a discrete ruler, leaving a rounding residual $e[n] = \hat{x}[n] - x[n]$. Audio codecs typically place `0` directly on a quantization level (mid-tread quantization) so silence maps cleanly to zero.

Under high-resolution conditions—no clipping, moderate-to-high bit depth, and quantization error spread roughly uniformly over $[-\Delta_{\mathrm{pcm}}/2, +\Delta_{\mathrm{pcm}}/2]$ with step $\Delta_{\mathrm{pcm}} = 2 A_{\max} / 2^{B_{\mathrm{bit}}}$—the error variance equals $\sigma_e^2 = \Delta_{\mathrm{pcm}}^2 / 12$ (continuous derivation in [Chapter 14](14_streaming-serving-edge.md)). Remember one golden rule of thumb: **each extra bit doubles the step count, halves the step width, cuts error power $\Delta_{\mathrm{pcm}}^2 / 12$ by `4×`, and lifts SNR by $10\log_{10}(4) \approx 6.02\ \mathrm{dB}$** (`~6 dB per bit`). For a full-scale sine wave ($P_s = A_{\max}^2 / 2$), the quantization SNR is:

$$
\begin{aligned}
\mathrm{SQNR}_{\mathrm{dB}}
&= 10\log_{10}\!\left(\frac{P_s}{\sigma_e^2}\right) \\
&= 10\log_{10}\!\left(\frac{3}{2}\right)
 + B_{\mathrm{bit}}\cdot 10\log_{10}(4) \\
&\approx 6.02\,B_{\mathrm{bit}} + 1.76
\end{aligned}
\tag{0-2}
$$

Here $B_{\mathrm{bit}}$ is the uniform PCM bit depth (`bits`), $P_s$ is the full-scale sine power, $\sigma_e^2$ is the quantization noise variance, and $\mathrm{SQNR}_{\mathrm{dB}}$ is the signal-to-quantization-noise ratio in decibels. The constant `1.76 dB` comes from $10\log_{10}(3/2)$, the ratio of sine power factor $1/2$ to uniform error factor $1/3$.

> **Quick Mental Check**: Take a tiny signed **3-bit** ruler ($2^3 = 8$ levels, step $\Delta_{\mathrm{pcm}} = 0.25$, valid ticks `-1.00, -0.75, ..., 0, +0.25, +0.50, +0.75`). Sample `+0.3` snaps to `+0.25` (error `-0.05`), whereas `+0.95` hits the ceiling `+0.75` and clips hard. Using `6 dB/bit + 2 dB`, common depths land at `~26 dB` (`4-bit`), `~50 dB` (`8-bit`), **`98.1 dB`** (`16-bit`), and **`146.3 dB`** (`24-bit`).

![Figure 168: Uniform quantization staircase, ±Δ/2 sawtooth error, and overload clipping](../figures_en/svg/svg_ch00_quant_clipping.svg)

Figure 168 contrasts normal quantization against overload clipping. Within range, rounding error stays boxed inside $\pm \Delta/2$; once a transient peak crosses $\pm A_{\max}$, the waveform flat-tops and sprays harsh harmonics. Real speech sits quiet most of the time and spikes sharply on plosives. The ratio of peak amplitude to RMS average is the **crest factor** ($\mathrm{CF}_{\mathrm{dB}} = 20\log_{10}(A_{\mathrm{peak}} / A_{\mathrm{rms}})$): just `3 dB` for a sine wave, but `12–18 dB` for natural speech. Leaving headroom to prevent clipping costs `9–15 dB` of practical dynamic range on `16-bit` speech (yielding `~83–89 dB`), which is why studios record at `24-bit` around `-18 dBFS`.

| Audio Format / Codec | Sample Rate $f_s$ | Channels & Bit Depth / Rate | Bitrate (`kbps`) | Size per Hour (`MiB/hr`) | Typical Use |
|---|---|---|---|---|---|
| Narrowband telephony PCM | $8\ \mathrm{kHz}$ | Mono, `8-bit` | $64.0$ | $27.5$ | Telephony baseline |
| Standard ASR PCM | $16\ \mathrm{kHz}$ | Mono, `16-bit` | $256.0$ | $109.9$ | Whisper and ASR front-ends |
| Dialogue & TTS PCM | $24\ \mathrm{kHz}$ | Mono, `16-bit` | $384.0$ | $164.8$ | High-fidelity dialogue & vocoders |
| CD / Studio PCM | $44.1 / 48\ \mathrm{kHz}$ | Stereo `16-bit` / Mono `24-bit` | $1411.2 / 1152.0$ | $605.6 / 494.4$ | Music mastering / studio capture |
| Mimi (8-stage RVQ) | $24\ \mathrm{kHz}$ | $12.5\ \mathrm{Hz} \times 8 \times 11\ \mathrm{bit}$ | $1.1$ | $\approx 0.47$ | Full-duplex discrete acoustic tokens |
| GLM-4-Voice (single code) | $16\ \mathrm{kHz}$ | $12.5\ \mathrm{Hz} \times 1 \times 14\ \mathrm{bit}$ | $0.175$ | $\approx 0.08$ | Ultra-low-bitrate semantic speech LM |

Decibels turn wide ratios into simple addition and subtraction. Because acoustic power scales with squared amplitude ($P \propto A^2$), $\log_{10}(A^2) = 2\log_{10} A$ gives a factor of `10` for power ratios and `20` for amplitude ratios:

$$
\begin{aligned}
\mathrm{SNR}_{\mathrm{dB}}
&= 10\log_{10}\!\left(\frac{P_{\mathrm{signal}}}{P_{\mathrm{noise}}}\right)
 = 10\log_{10}\!\left(\frac{A_{\mathrm{rms,sig}}^2}{A_{\mathrm{rms,noise}}^2}\right) \\
&= 20\log_{10}\!\left(\frac{A_{\mathrm{rms,sig}}}{A_{\mathrm{rms,noise}}}\right)
\end{aligned}
\tag{0-3}
$$

Here $P_{\mathrm{signal}}$ and $P_{\mathrm{noise}}$ are average signal and noise powers, $A_{\mathrm{rms,sig}}$ and $A_{\mathrm{rms,noise}}$ are their root-mean-square amplitudes, and $\mathrm{SNR}_{\mathrm{dB}}$ is the signal-to-noise ratio in decibels. Memorize three quick anchors: `2×` power is `+3 dB`, `10×` is `+10 dB`, and `100×` is `+20 dB`. Never take a plain arithmetic mean of dB values across clips: averaging `0 dB` (ratio `1`) and `20 dB` (ratio `100`) directly gives `10 dB`, whereas averaging linearly to `(1 + 100)/2 = 50.5` and converting back yields `17.0 dB`—a full `7 dB` difference.

> **Auditory Contrasts** (lower your playback volume first):
>
> - **Chirp aliasing pair (Eq. 0-1)**: Over `2.0 s`, pitch sweeps steadily from `400 Hz` to `3,600 Hz`. Compare the clean reference [ch00_alias_clean_16k.wav](../codes/chapters/ch00/audio/ch00_alias_clean_16k.wav) (smooth upward glide) against `4 kHz` undersampling [ch00_alias_folded_4k.wav](../codes/chapters/ch00/audio/ch00_alias_folded_4k.wav), which hits the `2,000 Hz` folding ceiling at `1.0 s` and bends backward downward.
> - **Real-voice quantization pair (Eq. 0-2)**: On real female speech (crest factor `16.1 dB`), compare `16-bit` [ch00_pcm_16bit.wav](../codes/chapters/ch00/audio/ch00_pcm_16bit.wav) (`85.0 dB` measured SQNR) against `4-bit` [ch00_pcm_4bit_quant.wav](../codes/chapters/ch00/audio/ch00_pcm_4bit_quant.wav) (`13.7 dB`, audibly gritty on quiet tails). For `1–2 bit` depths, silence, or clipped peaks, the high-resolution assumption behind Eq. `(0-2)` breaks down.

<a name="sec-0-1-3"></a>

### 0.1.3 Dot Products, Cosine Similarity & Stable Half-Precision Softmax

Once audio frames enter a neural network, each frame or token lives as a vector $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$. Two inner-product tools measure similarity: the **dot product** responds to both angle and length, while **cosine similarity** divides out vector norms to compare pure direction:

$$
\begin{aligned}
\langle \mathbf{u}, \mathbf{v} \rangle
&= \sum_{i=1}^{d} u_i v_i
 = \lVert \mathbf{u} \rVert_2 \lVert \mathbf{v} \rVert_2 \cos\theta, \\
\operatorname{sim}(\mathbf{u}, \mathbf{v})
&= \frac{\langle \mathbf{u}, \mathbf{v} \rangle}
   {\lVert \mathbf{u} \rVert_2 \lVert \mathbf{v} \rVert_2}
\end{aligned}
\tag{0-4}
$$

Here $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$ are feature vectors, $\lVert \mathbf{u} \rVert_2 = \sqrt{\sum u_i^2}$ is the Euclidean norm, $\theta \in [0, \pi]$ is the angle between them, and $\operatorname{sim} \in [-1, 1]$ is cosine similarity.

> **Quick Integer Check**: Set $\mathbf{u} = [3, 4]^\top$ (norm `5`), scaled vector $\mathbf{v}_1 = [6, 8]^\top$ (norm `10`), and rotated vector $\mathbf{v}_2 = [4, 3]^\top$ (norm `5`). Their dot products are $3\times 6 + 4\times 8 = \mathbf{50}$ and $3\times 4 + 4\times 3 = \mathbf{24}$. Dividing by the norms gives cosine similarities of $50/50 = \mathbf{1.0}$ and $24/25 = \mathbf{0.96}$. That is why speaker verification (`SIM-o`) normalizes out length, while classification heads use raw dot products where shrinking vector norm directly weakens prediction confidence.

A model's output head emits raw real scores (logits) $\mathbf{z} \in \mathbb{R}^V$, which **Softmax** turns into probabilities via $e^{z_i}$. In half precision (`float16`), the largest finite number is just `65,504` ($\ln 65{,}504 \approx 11.1$). A single logit of `12` overflows $e^{12} \approx 162{,}755$ to `Inf` and poisons the batch with `NaN`. Subtracting the maximum score $m = \max_j z_j$ multiplies numerator and denominator by the same factor $e^{-m / T_{\mathrm{temp}}}$, capping the largest exponent safely at $e^0 = 1$:

$$
p_i
= \frac{e^{z_i / T_{\mathrm{temp}}}}{\sum_{j=1}^{V} e^{z_j / T_{\mathrm{temp}}}}
= \frac{e^{z_i / T_{\mathrm{temp}}} \cdot e^{-m / T_{\mathrm{temp}}}}
       {\sum_{j=1}^{V} e^{z_j / T_{\mathrm{temp}}} \cdot e^{-m / T_{\mathrm{temp}}}}
= \frac{e^{(z_i - m) / T_{\mathrm{temp}}}}
       {\sum_{j=1}^{V} e^{(z_j - m) / T_{\mathrm{temp}}}}
\tag{0-5}
$$

Here $\mathbf{z} \in \mathbb{R}^V$ holds unnormalized logits across $V$ vocabulary items, $m = \max_j z_j$ is the largest entry, $T_{\mathrm{temp}} > 0$ is sampling temperature (low sharpens peaks, high flattens them), and $p_i \in (0, 1]$ is the normalized probability.

When computing log-probabilities $\ln p_i$ during training ($T_{\mathrm{temp}} = 1$), computing $p_i$ first risks underflowing tiny values to `0` and hitting $\ln(0) = -\infty$. Factoring out $e^m$ gives the **log-sum-exp** trick $\operatorname{LSE}(\mathbf{z})$, guarding against both overflow and underflow:

$$
\operatorname{LSE}(\mathbf{z}) = \ln\!\left(e^m \sum_{j=1}^{V} e^{z_j - m}\right) = m + \ln\!\left(\sum_{j=1}^{V} e^{z_j - m}\right),
\qquad
\ln p_i = z_i - \operatorname{LSE}(\mathbf{z})
$$

Here $m = \max_j z_j$, so every exponential inside the sum satisfies $e^{z_j - m} \le 1$, and $\ln p_i$ stays numerically finite.

> **Quick Integer Check**: Compare $\mathbf{z} = [2, 2, 0]^\top$ with the shifted vector $\mathbf{z}' = [102, 102, 100]^\top$. Raw $e^{102}$ overflows both `float16` and `float32`, yet subtracting $m$ maps both vectors to $[0, 0, -2]^\top$. At $T_{\mathrm{temp}} = 1$, weights are $[1, 1, 0.14]$, giving probabilities $[0.47, 0.47, 0.06]^\top$. Lowering temperature to $T_{\mathrm{temp}} = 0.25$ stretches differences to $[0, 0, -8]^\top$ and puts nearly all mass on the top two entries; raising it to $T_{\mathrm{temp}} = 4$ flattens them toward uniform. On a `152,000`-token multimodal vocabulary, even shifted exponentials can exceed `65,504` when summed in `float16`, so reductions and cross-entropy always run in `float32`.

<a name="sec-0-1-4"></a>

### 0.1.4 Entropy, Cross-Entropy, Gibbs' Inequality & Asymmetric KL

Define the "surprise" of observing outcome $i$ as $-\ln p_i$ (measured in `nats`; using $\log_2$ gives `bits`, with $1\ \mathrm{nat} \approx 1.44\ \mathrm{bits}$). A certainty ($p=1$) carries zero surprise, while rare events carry huge surprise. Averaging true surprise under true probabilities $\mathbf{p}$ gives **entropy** $H(\mathbf{p})$; averaging a model's surprise $-\ln q_i$ under true probabilities $\mathbf{p}$ gives **cross-entropy** $H(\mathbf{p}, \mathbf{q})$:

$$
H(\mathbf{p}) = -\sum_{i} p_i \ln p_i, \qquad
H(\mathbf{p}, \mathbf{q}) = -\sum_{i} p_i \ln q_i
$$

Here $p_i$ is the ground-truth probability of class $i$ and $q_i$ is the model's predicted probability. The extra coding penalty paid by predicting $\mathbf{q}$ instead of $\mathbf{p}$ is the **Kullback–Leibler (KL) divergence**—remember one rule: **in $D_{\mathrm{KL}}(\mathbf{A} \parallel \mathbf{B})$, whichever distribution sits on the left sets the averaging weights**:

$$
D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q})
= \sum_{i} p_i \ln\frac{p_i}{q_i}
= H(\mathbf{p}, \mathbf{q}) - H(\mathbf{p})
\tag{0-6}
$$

Here $\mathbf{p}$ is the target distribution and $\mathbf{q}$ is the model distribution (with $0\ln 0 = 0$). By **Gibbs' inequality**, $D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q}) \ge 0$ always, with equality if and only if $\mathbf{p} = \mathbf{q}$.

Swap the two arguments to get **reverse KL**, $D_{\mathrm{KL}}(\mathbf{q} \parallel \mathbf{p}) = \sum_i q_i \ln(q_i / p_i)$, weighted by the model's own $q_i$. When real speech has two equally valid pronunciations (a bimodal target with a low-probability valley between them), the two directions behave like opposites. Under **forward KL** (supervised fine-tuning, SFT), weights follow $p_i$: missing either true peak triggers a huge penalty, pushing the model to smear mass across the valley (mean-seeking, sometimes blurry speech). Under **reverse KL** (reinforcement learning constraints), weights follow $q_i$: placing mass in the valley where $p_i \approx 0$ triggers a massive penalty, forcing the model to lock onto one crisp mode (mode-seeking).

> **Quick Numerical Check**: Let true speech be bimodal $\mathbf{p} = [0.49, 0.02, 0.49]^\top$ (middle bin is the invalid valley). Compare a broad smear $\mathbf{q}_{\mathrm{broad}} = [0.34, 0.32, 0.34]^\top$ against a sharp single mode $\mathbf{q}_{\mathrm{mode}} = [0.96, 0.02, 0.02]^\top$:
>
> - **Forward KL (SFT view)**: Ignoring the right mode costs $\mathbf{q}_{\mathrm{mode}}$ a penalty of $0.49 \ln(0.49 / 0.02) \approx +1.57$, giving total divergence **`1.24`** versus **`0.30`** for the broad distribution.
> - **Reverse KL (RL view)**: Bridging the valley costs $\mathbf{q}_{\mathrm{broad}}$ a penalty of $0.32 \ln(0.32 / 0.02) \approx +0.89$, giving total divergence **`0.64`**, so the sharp mode wins at **`0.58`**.
>
> Keep perplexity $\mathrm{PPL} = e^{\mathrm{CE}}$ handy as well: a cross-entropy of `0.41 nats` corresponds to $\mathrm{PPL} \approx 1.5$ equally likely choices per step. In code, always compute KL in log-space via `log_softmax` so underflowed zeros never corrupt gradients.

<details>
<summary>Optional Derivation: Three-Line Proof of Gibbs' Inequality D_KL(p ‖ q) ≥ 0</summary>

For every $u > 0$, the tangent line to $\ln u$ at $u = 1$ lies strictly above the curve: $\ln u \le u - 1$, with equality only at $u = 1$. Setting $u_i = q_i / p_i$ on the positive support $S = \{i : p_i > 0\}$ yields $-D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q}) = \sum_{i\in S} p_i \ln(q_i/p_i) \le \sum_{i\in S} p_i(q_i/p_i - 1) = \sum_{i\in S} q_i - 1 \le 0$. Multiplying both sides by $-1$ proves $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q}) \ge 0$ (extended discussion in Appendix C).

</details>

![Figure 169: From cosine similarity to numerically stable Softmax and asymmetric KL divergence](../figures_en/svg/svg_ch00_softmax_kl.svg)

Figure 169 links this entire section: cosine similarity isolates direction (left), temperature sharpens or flattens Softmax (center), and forward versus reverse KL pull models toward broad coverage or crisp single modes (right).

> **Gate 1A Checkpoint**: You now have every real-valued tool required for [Chapter 1 (Problem Definition & Six Paradigms)](01_problem-definition.md). Beginners can jump ahead to Chapter 1 right now for the big picture and return for Gate 1B before starting [Chapter 2](02_acoustic-frontends-ssl.md)—or keep going straight through below.

---

<a name="sec-0-2"></a>

## 0.2 Gate 1B: Time–Frequency Analysis, Causal Convolutions, Attention & 1D RoPE

A Transformer cannot ingest 24,000 raw pressure samples per second: quadratic attention collapses immediately, and a single voltage sample carries no phonetic meaning. Gate 1B builds five core sequence pillars: the Short-Time Fourier Transform and window overlap-add, Mel projection, 1D causal dilated convolutions, causal attention with GQA memory accounting, and 1D rotary position embeddings.

<a name="sec-0-2-1"></a>

### 0.2.1 Complex Phasors, 4-Point DFT, Uncertainty & Hann COLA Reconstruction

Measure a pure sine wave with a cosine ruler alone and their inner product over a full period cancels to zero—shifting the waveform by a quarter cycle makes a single ruler completely blind. A complex number $a + b\mathrm{j}$ acts as a 2D arrow whose real part $a$ measures the cosine component and whose imaginary part $b$ measures the negative sine component. Via Euler's formula $e^{-\mathrm{j}\theta} = \cos\theta - \mathrm{j}\sin\theta$, the Discrete Fourier Transform (`DFT`) applies both orthogonal rulers at once: shifting a wave in time leaves the arrow's length (magnitude) intact while its angle (phase) records the exact shift.

Because speech pitch and timbre change every few tens of milliseconds, we multiply the waveform by a short smooth window $w[m]$ of length $N_{\mathrm{win}}$, slide it forward by hop stride $H$, and run a DFT on each slice. That gives the **Short-Time Fourier Transform (`STFT`)**. Engineers typically zero-pad a `400`-sample (`25 ms`) speech window on the right up to $N_{\mathrm{fft}} = 512$ ($2^9$) for fast FFT execution. Throughout this book, spectrograms use `(F, L)` axis order (frequency bins × time frames):

$$
\begin{aligned}
X[k, \ell]
&= \sum_{m=0}^{N_{\mathrm{win}}-1}
   x[\ell H + m] \, w[m] \,
   e^{-\mathrm{j}\frac{2\pi}{N_{\mathrm{fft}}} k m}, \\
k &= 0, \dots, N_{\mathrm{fft}}-1
\end{aligned}
\tag{0-7}
$$

Here $x[n]$ is the time-domain waveform, $w[m]$ is the length-$N_{\mathrm{win}}$ analysis window (usually a periodic Hann window), $H$ is the hop stride, $N_{\mathrm{fft}} \ge N_{\mathrm{win}}$ is the FFT grid size, $k$ and $\ell$ index frequency bin and STFT frame (distinct from network layer $l$), $\mathrm{j} = \sqrt{-1}$, and $X[k, \ell]$ is the complex spectrogram. Real signals have conjugate-symmetric spectra, so we keep only the $F = N_{\mathrm{fft}}/2 + 1$ one-sided bins (`257` bins for $N_{\mathrm{fft}} = 512$).

> **Quick Integer Check (4-Point DFT)**: Set $N_{\mathrm{fft}} = 4$ with base rotation $W_4 = -\mathrm{j}$ (powers cycle through `1, -j, -1, j`). Compare a cosine-phase clip $x = [1, 0, -1, 0]^\top$ against a quarter-cycle shifted sine-phase clip $x_{\mathrm{shift}} = [0, 1, 0, -1]^\top$:
>
> - $k = 0$ (ruler `[1, 1, 1, 1]`): both dot products equal `0`;
> - $k = 1$ (ruler `[1, -j, -1, j]`): $x$ gives $1 + 0 + 1 + 0 = \mathbf{2}$, while $x_{\mathrm{shift}}$ gives $0 - \mathrm{j} + 0 - \mathrm{j} = \mathbf{-2\mathrm{j}}$;
> - $k = 2$ (ruler `[1, -1, 1, -1]`): both equal `0`;
> - $k = 3$ (ruler `[1, j, -1, -j]`): `2` and `+2j` (exact complex conjugates of $k = 1$).
>
> Three properties pop out immediately: time shifting leaves magnitude untouched ($\lvert 2 \rvert = \lvert -2\mathrm{j} \rvert = 2$), phase rotates from `0` to $-\pi/2$ to encode the shift, and $k = 3$ is a redundant mirror of $k = 1$. Quick frame-count check: a `10 s` clip (`160,000` samples) with $N_{\mathrm{fft}} = 512$ and $H = 160$ gives $\lfloor(160000 - 512)/160\rfloor + 1 = \mathbf{997}$ unpadded frames (`center=False`), or **`1,001`** padded frames (`center=True`).

Choosing window length runs straight into the **Gabor time–frequency uncertainty principle**, $\Delta t \cdot \Delta f \ge 1 / (4\pi)$. A `5 ms` window tracks sharp plosives cleanly but blurs frequency by `200 Hz`, merging speech harmonics. A `64 ms` window resolves `15.6 Hz` harmonics yet smears rapid consonants together. ASR therefore compromises on a `25 ms` window (`10 ms` hop, `100 Hz`), while vocoder training sums losses across short, medium, and long windows simultaneously (multi-resolution STFT loss). Using a smooth periodic Hann window instead of a hard rectangle also drops first-sidelobe spectral leakage from `-13.3 dB` to `-31.5 dB`.

![Figure 89: Gabor time-frequency uncertainty tiling across short, standard, and long windows](../figures_en/fig89_concept_stft_uncertainty.png)

When inverting an edited STFT back to audio (`torch.istft`), synthesis multiplies each frame by $w[m]$ a second time before overlapping and adding—**weighted overlap-add (`WOLA`)**. That second taper avoids dividing by zero at Hann endpoints and fades out boundary clicks. Exact waveform recovery depends on the summed **squared-window envelope** $W_2[n]$:

$$
W_2[n] = \sum_{\ell} w^2[n - \ell H]
\begin{cases}
> 0, & \mathrm{NOLA} \\
= C\ (C > 0), & \mathrm{COLA}
\end{cases}
\tag{0-8}
$$

Here $w[\cdot]$ is the periodic window, $n$ is the sample index, $H$ is the hop stride, and $W_2[n]$ sums all overlapping squared windows at sample $n$. Strictly positive $W_2[n]$ is **NOLA** (exact inversion after dividing by $W_2[n]$); constant $W_2[n] = C$ is **COLA** (exact inversion by pure summation, no division).

> **Quick Numerical Check (4-Point Periodic Hann Window)**: The window `[0, 0.5, 1, 0.5]` squares to `[0, 0.25, 1, 0.25]`. At **50% overlap** ($H=2$), alternating samples sum to `1.0 + 0 = 1.0` and `0.25 + 0.25 = 0.5`—rippling between `0.5` and `1.0`, so strictly **NOLA**. At **75% overlap** ($H=1$), every sample sums all four numbers in a rotated order: `0 + 0.25 + 1 + 0.25 = 1.5`, satisfying exact **COLA** with $C = \mathbf{1.5}$. Always pass `periodic=True` (dividing by $N_{\mathrm{win}}$, not $N_{\mathrm{win}} - 1$) and never use 0% overlap, where $w[0] = 0$ erases seam samples permanently.

<details>
<summary>Optional Derivation: Why Periodic Hann Gives 50% NOLA and Exact 1.5 COLA at 75% Overlap</summary>

Squaring the periodic Hann window $w[m] = \frac{1}{2}(1 - \cos\phi_m)$ expands to $w^2[m] = \frac{3}{8} - \frac{1}{2}\cos\phi_m + \frac{1}{8}\cos(2\phi_m)$. At 50% overlap, adjacent frames differ by $\pi$: the fundamental cosine cancels while the second harmonic doubles, yielding $W_2[n] = 0.75 + 0.25\cos(4\pi n / N_{\mathrm{win}}) \in [0.5, 1.0]$. At 75% overlap, four frames sit $\pi/2$ apart, so both first- and second-harmonic sums vanish identically, leaving $4 \times \frac{3}{8} = 1.5$.

</details>

<a name="sec-0-2-2"></a>

### 0.2.2 Mel Filterbank Projection, Log Compression & Double Irreversibility

Human hearing resolves low pitches finely and high pitches coarsely (`100 → 200 Hz` sounds like a full octave, whereas `4,000 → 4,100 Hz` is barely noticeable), and perceives loudness roughly logarithmically. A **log-Mel spectrogram** warps physical frequency onto the Mel scale, multiplies the linear power spectrum by a fixed matrix $\mathbf{W}_{\mathrm{mel}}$ of triangular filters (narrow at low frequencies, wide at high frequencies) to shrink $F$ bins down to $B_{\mathrm{mel}}$ channels (`40`, `80`, or `128`), and takes the natural logarithm:

$$
\begin{aligned}
m_{\mathrm{mel}}(f)
&= 2595 \log_{10}\!\left(1 + \frac{f}{700}\right), \\
\mathbf{M}_{\mathrm{mel}}[\ell]
&= \ln\!\left(\max\!\left(
   \mathbf{W}_{\mathrm{mel}}
   \lvert \mathbf{X}[\cdot, \ell] \rvert^2,\,
   \varepsilon\right)\right)
\end{aligned}
\tag{0-9}
$$

Here $f$ is frequency (`Hz`), $m_{\mathrm{mel}}(f)$ is the Mel scale ($1000\ \mathrm{Hz} \approx 1000\ \mathrm{Mel}$), $\lvert \mathbf{X}[\cdot, \ell] \rvert^2$ is the phase-stripped power spectrum at frame $\ell$, $\mathbf{W}_{\mathrm{mel}} \in \mathbb{R}^{B_{\mathrm{mel}} \times F}$ is the fixed triangular filterbank matrix, $\varepsilon$ is a small floor preventing $\ln(0)$ (typically $10^{-5}$), and $\mathbf{M}_{\mathrm{mel}}[\ell]$ is the resulting log-Mel feature vector.

> **Quick Integer Check (Two Equations Cannot Solve Five Unknowns)**: Take the $2 \times 5$ matrix $\mathbf{W}_{\mathrm{mel}} = \begin{bmatrix}0 & 1 & 0 & 0 & 0 \\ 0 & 0 & 1 & 1 & 0\end{bmatrix}$. Multiplying a normal power spectrum $\mathbf{p} = [0, 3, 5, 5, 2]^\top$ and a corrupted spectrum with a huge `99` high-frequency whistle $\mathbf{p}' = [0, 3, 2, 8, 99]^\top$ produces the exact same output **`[3, 10]`**. Because a wide matrix has a huge nullspace and taking $\lvert X \rvert^2$ already erased phase, log-Mel extraction is a **doubly irreversible one-way street**. Reconstructing speech from Mel features requires a neural vocoder (Chapter 3) to hallucinate phase and fine harmonics from learned priors. Remember also: Mel projection compresses frequency only; frame rate $f_s / H$ stays untouched.

![Figure 2: Periodic Hann squared-window NOLA vs. 75% constant COLA, 40-band HTK Mel filterbank, and log-Mel spectrogram](../figures_en/fig02_ch00_stft_cola_mel.png)

Figure 2 connects both steps: the 50% NOLA ripple versus flat 75% COLA line (left), 40 triangular Mel bands spaced densely at low frequencies (center), and the final log-Mel spectrogram (right).

<a name="sec-0-2-3"></a>

### 0.2.3 1D Causal Dilated Convolutions & the Mimi SEANet Receptive-Field Ledger

To downsample 24,000 samples/s or `100 Hz` Mel frames down to `12.5–50 Hz` tokens, speech front-ends rely on **1D convolutions**—sliding a weighted kernel of width $k_l$ across time with stride $s_l$, optionally inserting $d_l - 1$ gaps (dilation) between taps to widen context without adding parameters:

```text
Input:       x0   x1   x2   x3   x4   x5   x6
k=3,s=1,d=1: [w0   w1   w2]  -> shift 1 to [x1, x2, x3]
k=3,s=2,d=1: [w0   w1   w2]  -> shift 2 to [x2, x3, x4] (halves frame rate)
k=3,s=1,d=2: [w0   .    w1   .    w2]  (3 weights span 5 input steps)
```

In live streaming dialogue, future audio has not arrived yet. To guarantee zero future leakage, each layer pads **only on the left** by $(k_l - 1) d_l$ zeros and adds zero padding on the right:

$$
p_l^{\mathrm{left}} = (k_l - 1) d_l, \qquad S_l = S_{l-1} s_l \qquad (S_0 = 1)
$$

Here $l$ indexes the convolution layer, $k_l, s_l, d_l$ are its kernel width, stride, and dilation, $p_l^{\mathrm{left}}$ is the exact left-padding (which equals that layer's streaming ring-buffer size), and $S_l$ is the cumulative downsampling stride after layer $l$ (output frame rate $f_s / S_l$).

Now compute the **cumulative receptive field $R_l$**. The crucial insight is that adjacent elements entering layer $l$ are already spaced by $S_{l-1}$ raw waveform samples, so this layer's $(k_l - 1) d_l$ span multiplies the **incoming stride $S_{l-1}$**, never its own output stride $S_l$:

$$
R_l = R_{l-1} + (k_l - 1) d_l S_{l-1} \qquad (R_0 = 1)
\tag{0-10}
$$

Here $R_l$ is the number of raw input waveform samples seen by one output step of layer $l$, spanning $R_l / f_s$ seconds of acoustic history.

> **Quick Integer Checks**:
>
> - **3-layer dilated stack** ($k=3, s=1, d=[1, 2, 4]$): Stride stays `1`, so receptive field grows $1 \to 3 \to 7 \to \mathbf{15}$ samples. Symmetric `padding="same"` peeks `+7` samples into the future and cracks on streaming chunk seams; left-only padding `[2, 4, 8]` keeps the full `15`-sample span with zero future leakage.
> - **wav2vec 2.0 7-layer CNN** (`16 kHz`, $d=1$, strides `5, 2, 2, 2, 2, 2, 2`, kernels `10, 3, 3, 3, 3, 2, 2`): Total stride is $S_7 = 5 \times 2^6 = \mathbf{320}$ (**`50 Hz`**), and accumulating Eq. `(0-10)` yields $R_7 = 1 + 9 + 10 + 20 + 40 + 80 + 80 + 160 = \mathbf{400}$ samples (exactly **`25 ms`**).

![Figure 145: 3-layer dilated 1D convolution receptive field contrasting symmetric same padding vs. strict causal left padding](../figures_en/fig145_concept_conv1d_causal_padding.png)

Applying Eq. `(0-10)` to the full-duplex codec **Mimi (`24 kHz` SEANet)** reveals a striking surprise. Its first nine layers accumulate stride $S_9 = 4 \times 5 \times 6 \times 8 = 960$ (`25 Hz`, receptive field `2,360` samples). Then layer 10—a modest `(k=3, s=1)` tail convolution—multiplies by $S_9 = 960$ and injects `1,920` samples (`80 ms`) in a single step, pushing the pure-convolution history to **`4,280` samples (`178.3 ms`)**. Layer 11 then applies `2×` downsampling for total stride $S_{\mathrm{tot}} = 1{,}920$ (**`12.5 Hz`**).

![Figure 3: Multi-layer convolution receptive field and stride scaling across seven mainstream audio front-ends](../figures_en/fig03_ch00_conv_rf_scaling.png)

Note: The Mimi curve in Figure 3 tracks the first 10 SEANet convolution layers (`25 Hz`, cumulative pure-convolution receptive field `4,280` samples / `178.3 ms`), followed by an 11th `2×` downsampling layer that yields the final `12.5 Hz` rate ($S_{\mathrm{tot}} = 1{,}920$).

Never confuse two distinct streaming quantities: **causal receptive field is not algorithmic waiting latency**. Because strict left-padding looks exclusively into past ring-buffer history, looking back `178 ms` adds zero milliseconds of future wait. The minimum frame-accumulation period is set strictly by the total stride: $\tau_{\mathrm{alg}} = 1{,}920 / 24{,}000 = \mathbf{80\ \mathrm{ms}}$.

| Audio Front-End | Sample Rate $f_s$ | Output Rate (Total Stride $S$) | Local History Span | Min Frame Buffer | Representative Systems |
|---|---|---|---|---|---|
| Log-Mel (`80 / 128` bands) | $16\ \mathrm{kHz}$ | $100\ \mathrm{Hz}$ ($H=160$) | $25\ \mathrm{ms}$ | $10\ \mathrm{ms}$ hop | Whisper, Qwen-Audio |
| wav2vec 2.0 7-layer CNN | $16\ \mathrm{kHz}$ | $50\ \mathrm{Hz}$ ($S=320$) | $25\ \mathrm{ms}$ | Non-causal (full clip) | wav2vec 2.0, HuBERT |
| Mimi SEANet (`10+1` stages) | $24\ \mathrm{kHz}$ | $12.5\ \mathrm{Hz}$ ($S=1{,}920$) | $178.3\ \mathrm{ms}$ pure conv | $80\ \mathrm{ms}$ | Moshi, full-duplex codecs |

<a name="sec-0-2-4"></a>

### 0.2.4 Scaled Dot-Product Attention, Causal Masking & GQA Memory Accounting

Once audio is compressed to `12.5–50` tokens per second, **scaled dot-product attention** connects distant frames. Multiplying input features $\mathbf{X} \in \mathbb{R}^{T \times d_{\mathrm{model}}}$ by three learned projections splits each token into three roles—like searching an archive of meeting tapes: **Queries $\mathbf{Q}$** ask what the current frame needs, **Keys $\mathbf{K}$** label every past folder, and **Values $\mathbf{V}$** hold the acoustic and semantic payload to retrieve:

$$
\mathbf{Q} = \mathbf{X}\mathbf{W}_Q, \qquad
\mathbf{K} = \mathbf{X}\mathbf{W}_K, \qquad
\mathbf{V} = \mathbf{X}\mathbf{W}_V
$$

Here $\mathbf{W}_Q, \mathbf{W}_K \in \mathbb{R}^{d_{\mathrm{model}} \times d_k}$ and $\mathbf{W}_V \in \mathbb{R}^{d_{\mathrm{model}} \times d_v}$ are per-head projection matrices (normally $d_k = d_v = d_h$).

Computing all $T \times T$ match scores via $\mathbf{Q}\mathbf{K}^\top$ requires two safeguards. First, **dividing by $\sqrt{d_k}$** prevents dot-product variance from growing with dimension and saturating Softmax. Second, **adding $-\infty$ to the future upper triangle before Softmax** sets $e^{-\infty} = 0$, blocking all future leakage while keeping valid history weights normalized to `1`:

$$
\begin{aligned}
\mathbf{A} &= \operatorname{softmax}\!\left(
   \frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}
   + \mathbf{M}^{\mathrm{causal}}\right), \qquad
\operatorname{Attn}(\mathbf{Q},\mathbf{K},\mathbf{V}) = \mathbf{A}\mathbf{V}, \\
M^{\mathrm{causal}}_{t,s}
&= \begin{cases}
0, & s \le t,\\
-\infty, & s > t.
\end{cases}
\end{aligned}
\tag{0-11}
$$

Here $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ are query, key, and value matrices, $d_k$ is head dimension (written $d_h$ below), $\mathbf{M}^{\mathrm{causal}}$ masks future positions ($s > t$) with $-\infty$, $\mathbf{A}$ is the row-stochastic attention matrix, and $\operatorname{Attn}(\mathbf{Q}, \mathbf{K}, \mathbf{V})$ is the contextualized output.

> **Quick $2 \times 2$ Causal Check**: Set $T=2, d_h=2$, $\mathbf{Q}=\begin{bmatrix}1&0\\1&1\end{bmatrix}$, $\mathbf{K}=\begin{bmatrix}1&-1\\2&0\end{bmatrix}$, and $\mathbf{V}=\begin{bmatrix}2&4\\6&0\end{bmatrix}$. Raw scores are $\mathbf{Q}\mathbf{K}^\top = \begin{bmatrix}1&2\\0&2\end{bmatrix}$. Scaling by $\sqrt{2} \approx 1.41$ and masking row 1's future slot yields $\begin{bmatrix}0.71 & -\infty \\ 0 & 1.41\end{bmatrix}$. Row-wise Softmax gives `[1, 0]` and `[0.20, 0.80]`. Multiplying by $\mathbf{V}$ makes row 1 equal $\mathbf{v}_1^\top = \mathbf{[2, 4]}$—even replacing $\mathbf{v}_2$ with `[999, -999]` leaves row 1 untouched. Zeroing the upper triangle *after* Softmax breaks row normalization and leaks future gradients.

Production models split the hidden width into $H_q$ parallel heads (**multi-head attention, MHA**) and store past $(\mathbf{K}_{1:t-1}, \mathbf{V}_{1:t-1})$ in a **KV cache** so step $t$ computes only one new row. Long audio quickly hits the VRAM bandwidth wall, so modern backbones use **Grouped-Query Attention (`GQA`)**: keeping $H_q$ query heads while letting every $g_{\mathrm{gqa}} = H_q / H_{\mathrm{kv}}$ query heads share one key–value head, shrinking KV memory by $g_{\mathrm{gqa}}\times$:

$$
\begin{aligned}
M_{\mathrm{KV}}
&= 2 \cdot L_{\mathrm{lyr}} \cdot B \cdot H_{\mathrm{kv}}
   \cdot T \cdot d_h \cdot b_{\mathrm{elem}}, \\
g_{\mathrm{gqa}} &= \frac{H_q}{H_{\mathrm{kv}}}
\end{aligned}
$$

Here `2` counts both K and V tensors, $L_{\mathrm{lyr}}$ is decoder layer count, $B$ is concurrent batch size, $H_q$ and $H_{\mathrm{kv}}$ are query and KV head counts, $T$ is sequence length in steps, $d_h$ is head dimension, $b_{\mathrm{elem}}$ is bytes per element (`2 B` for FP16/BF16), and $M_{\mathrm{KV}}$ is binary-scaled memory (`KiB / MiB / GiB`, base `1,024`).

> **Quick 1-Hour Call Ledger (`16×` Memory Drop)**: Take a standard 7B–8B FP16 backbone ($L_{\mathrm{lyr}}=32, H_q=32, d_h=128, b_{\mathrm{elem}}=2\ \mathrm{B}, B=1$). With GQA-4 ($H_{\mathrm{kv}}=8$), each step costs $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\ \mathrm{B} = \mathbf{128\ \mathrm{KiB}}$ (exactly `1 MiB` per 8 steps). One hour of `12.5 Hz` speech ($T = 45{,}000$) fits in **`5.49 GiB`**. Reverting to `50 Hz` MHA (`4×` frame rate × `4×` KV heads) inflates memory `16×` to **`87.89 GiB`**, blowing past a single `80 GiB` GPU. When coding GQA inference, expand KV heads with grouped `repeat_interleave` (`[0,0,1,1]`) rather than cyclic `tile` (`[0,1,0,1]`); both match tensor shapes, yet `tile` scrambles pretrained head pairings into gibberish.

![Figure 90: Causal attention mask, grouped-query attention (GQA), and incremental KV-cache reuse](../figures_en/fig90_concept_causal_gqa.png)

Stacking `RMSNorm → causal GQA with RoPE → residual add → RMSNorm + SwiGLU → residual add` 32 times yields a complete 32-layer audio language model backbone. Two standard building blocks inside every layer take 30 seconds to master:

- **Root Mean Square Normalization (`RMSNorm`) with a 2D Integer Check**: Compute the root mean square $\mathrm{RMS}(\mathbf{x}) = \sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2}$, divide the vector by $\mathrm{RMS}(\mathbf{x})$, and multiply by a learned scale. Test two 2D vectors by hand: for $\mathbf{x}_1 = [4, 4]^\top$, the mean square is $(16 + 16)/2 = 16$, so $\mathrm{RMS} = \mathbf{4}$ and the normalized vector is `[1.0, 1.0]`. For $\mathbf{x}_2 = [6, 8]^\top$, the mean square is $(36 + 64)/2 = 50$, so $\mathrm{RMS} = \sqrt{50} \approx \mathbf{7.07}$ (about `7`) and the normalized vector is roughly `[0.85, 1.13]`. Unlike classic `LayerNorm`, `RMSNorm` **rescales overall magnitude without subtracting the mean**: it drops one cross-dimension reduction while preserving DC offset, making it the default in Qwen, Llama, and Moshi backbones.
- **Swish-Gated Linear Unit (`SwiGLU`) in Plain English**: A classic feed-forward network (`FFN`) widens and shrinks features along one plain channel. `SwiGLU` splits the widened path into two parallel branches: one linear projection proposes candidate features, while the second passes through smooth `Swish` activation ($\mathrm{SiLU}(x) = x / (1 + e^{-x})$) to act as a bank of continuous mixer faders. Multiplying the two branches element-wise before projecting back lets the model open or mute specific channels dynamically for each acoustic context, extracting sharper speech features at matched compute.

<a name="sec-0-2-5"></a>

### 0.2.5 1D Rotary Position Embeddings (RoPE): Relative-Angle Invariance

Pure dot-product attention is blind to word or frame order: shuffling tokens shuffles outputs identically. **1D Rotary Position Embeddings (`1D RoPE`)** split each even head dimension $d_h$ into $d_h / 2$ two-dimensional planes, acting like clock hands spinning at different speeds. Pair `0` is a fast second hand turning once every `6.3` steps (tracking adjacent consonants), while the last pair is an ultra-slow hour hand spanning minutes. Rotating query $m$ and key $n$ makes absolute positions cancel inside the dot product, leaving only **relative distance $n - m$**:

$$
\begin{aligned}
\mathbf{R}_{\Theta, m}^{(i)} &=
\begin{bmatrix}
\cos(m\theta_i) & -\sin(m\theta_i) \\
\sin(m\theta_i) & \cos(m\theta_i)
\end{bmatrix}, \qquad
\theta_i = B_{\mathrm{rope}}^{-2i/d_h}, \\
\bigl(\mathbf{R}_{\Theta, m}^{(i)}\mathbf{q}_m^{(i)}\bigr)^\top
\bigl(\mathbf{R}_{\Theta, n}^{(i)}\mathbf{k}_n^{(i)}\bigr)
&= \bigl(\mathbf{q}_m^{(i)}\bigr)^\top
   \mathbf{R}_{\Theta, n-m}^{(i)} \mathbf{k}_n^{(i)}
\end{aligned}
\tag{0-12}
$$

Here $m, n$ are query and key positions, $i \in \{0, \dots, d_h/2 - 1\}$ indexes the 2D rotation plane, $B_{\mathrm{rope}}$ is the frequency base (`10^4` standard, often `10^6` for long audio; written $\theta_{\mathrm{base}}$ in Appendix A, matching Figure 4), $\theta_i$ is the per-step rotation angle, $\mathbf{R}_{\Theta, m}^{(i)}$ is a length-preserving orthogonal rotation matrix, and $\mathbf{q}_m^{(i)}, \mathbf{k}_n^{(i)} \in \mathbb{R}^2$ are the paired 2D subvectors.

Absolute position vanishes in two steps: transposing a rotation matrix reverses its angle ($\mathbf{R}_{\Theta, m}^\top = \mathbf{R}_{\Theta, -m}$), and angle-addition merges $\mathbf{R}_{\Theta, -m}\mathbf{R}_{\Theta, n} = \mathbf{R}_{\Theta, n-m}$. Because its determinant equals `1`, RoPE preserves norms and keeps the $1 / \sqrt{d_h}$ variance scaling intact.

![Figure 0-SVG-3: 1D RoPE 2D clock-hand rotation and relative-angle invariance intuition](../figures_en/svg/svg_ch00_rope_clock.svg)

> **Quick Integer Check**: Take one plane ($d_h = 2$) with step angle $\theta_0 = \pi/2$ ($90^\circ$) and fixed content vectors $\mathbf{q} = [2, 0]^\top$, $\mathbf{k} = [0, 3]^\top$:
>
> - **Positions $(m, n) = (2, 3)$**: Relative offset $n - m = +1$ rotates $\mathbf{k}$ counterclockwise $90^\circ$ to $[-3, 0]^\top$; dot product with $\mathbf{q}$ is **`-6`**.
> - **Shift both by +100 frames to $(102, 103)$**: Relative offset stays $+1$, so the dot product stays identically **`-6`**.
> - **Swap order to $(3, 2)$**: Relative offset flips to $-1$, rotating $\mathbf{k}$ clockwise to $[3, 0]^\top$; dot product flips cleanly to **`+6`**.
>
> Raising $B_{\mathrm{rope}}$ from $10^4$ to $10^6$ stretches the slowest hand ($d_h = 128$) from `54,000` frames to **`5.06 million`** frames, so a 1-hour `12.5 Hz` recording (`45,000` frames) travels under `1%` of one revolution with zero wrap-around confusion. Always rotate keys *before* writing them to the KV cache, and keep global positions strictly monotonic across streaming chunks—resetting chunk 2 to index `0` causes instant amnesia.

![Figure 4: 1D RoPE relative-distance decay and combined frame-rate/GQA KV-cache VRAM reduction](../figures_en/fig04_ch00_rope_kv_growth.png)

Figure 4 compares average relative-distance decay across RoPE bases (left) alongside the `16×` KV-cache drop from combining `12.5 Hz` framing with GQA-4 (right). When video enters alongside audio in [Chapter 6](06_multistream-omni-architectures.md), 1D RoPE generalizes naturally into **3D `TMRoPE`** across time, height, and width.

Use the embedded offline simulator below to test all three Gate 1B mechanisms interactively: verify `6.5 kHz @ 8 kHz → 1.5 kHz` aliasing, sweep STFT windows from `4 ms` to `64 ms`, and shift RoPE indices `(m, n)` by `+100` to watch `-6` remain invariant.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim01_math_sampling_stft_rope.html?lang=en&embed=1" data-sim-title="Sim-01 Math Kernel Lab: Aliasing FFT · STFT Window Trade-Off · RoPE Plane Rotation">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Interactive Micro-Simulator: Sim-01 Math Kernel Lab — Aliasing FFT · STFT Window Trade-Off · RoPE Plane Rotation
      <span class="sim-embed-sub">Load on demand · Tune sampling rate, STFT window (4 ms / 64 pts to 64 ms / 1024 pts), and RoPE indices to verify Eqs. 0-1, 0-7, and 0-12 live</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Simulator</button>
      <a href="../assets/readme/lab/sim01_math_sampling_stft_rope.html?lang=en" target="_blank" rel="noopener">Open in New Window</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a id="omni-mini-1a"></a>

> **Omni-Mini Station 1a / 9 (Quantization & Causal Attention)**: Verify the reference solutions with `.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --exercise E00-01 --lang en` and `--exercise E00-08 --lang en`. Fill in `codes/chapters/ch00/student/stubs.py`, grade with `omni_lab.py check ch00`, and continue to [Chapter 2 · Station 1b](02_acoustic-frontends-ssl.md#omni-mini-1b).

---

<a name="sec-0-3"></a>

## 0.3 Book-Wide Math Index & Zero-GPU Exercise Entry

<a name="sec-0-3-1"></a>

### 0.3.1 Where Each Mathematical Tool Lives

| Topic | Key Formula or Mechanism | Primary Home | Chapters Served |
|---|---|---|---|
| Aliasing, Gibbs ringing, uniform PCM & dB | Eqs. (0-1)–(0-3): $f_{\mathrm{alias}}$, `~6 dB/bit` | This chapter [§0.1.1](#sec-0-1-1)–[§0.1.2](#sec-0-1-2) (integral proof in Ch. 14) | Ch. 1, 2, 3, 10, 14, 18, 20 |
| Cosine similarity, stable Softmax & asymmetric KL | Eqs. (0-4)–(0-6): $\operatorname{LSE}$ and $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q})$ | This chapter [§0.1.3](#sec-0-1-3)–[§0.1.4](#sec-0-1-4) | Classification, distillation & RL book-wide |
| STFT $X[k,\ell]$, Hann COLA & log-Mel | Eqs. (0-7)–(0-9): $W_2[n]=1.5$, $\mathbf{W}_{\mathrm{mel}}\lvert\mathbf{X}\rvert^2$ | This chapter [§0.2.1](#sec-0-2-1)–[§0.2.2](#sec-0-2-2) | Ch. 2, 3, 4, 5, 8 |
| 1D causal conv RF, causal GQA & 1D RoPE | Eqs. (0-10)–(0-12): $R_l$, $M_{\mathrm{KV}}$, $\mathbf{R}_{\Theta, n-m}$ | This chapter [§0.2.3](#sec-0-2-3)–[§0.2.5](#sec-0-2-5) | Encoders & backbones book-wide |
| VQ-VAE, STE, RVQ & FSQ/LFQ | Commitment loss, EMA revival, mixed-radix bijection | [Ch. 3 §3.1–§3.2](03_neural-codecs-tokenizers.md#sec-3-1) | Ch. 3, 4, 5, 6, 8 discrete codecs |
| Connectionist Temporal Classification (`CTC`) | Collapse operator $\mathcal{B}$ & forward–backward DP | [Ch. 4 §4.1](04_asr-translation-speaker.md#sec-4-1) | Ch. 2, 4 ASR & translation |
| Optimal-Transport Flow Matching (`OT-CFM`) & CFG | Straight-line velocity field, ODE integration & $w_{\mathrm{cfg}}$ | [Ch. 5 §5.2](05_tts-speech-generation.md#sec-5-2) | Ch. 5, 8, 14, 17 continuous generation |
| Multi-codebook Delay Pattern & 3D `TMRoPE` | Staircase delay $T_a + Q - 1$, millisecond clocks | [Ch. 6 §6.1, §6.3](06_multistream-omni-architectures.md#sec-6-1) | Ch. 6, 9, 14, 19 omni backbones |
| Sequential decision making & audio RL | Off-policy ratios, clipped objective & group advantage | [Ch. 13 §13.1](13_audio-reinforcement-learning.md#sec-13-1) | Ch. 7, 13 audio reasoning & RL |
| Gate 3 frontier theorems & proofs | GSPO variance bound, CTMC ELBO, FOA harmonics & Hessian quant | [Appendix C](23_appendix-advanced-math.md) | Frontier chapters & `[★★]` electives |

With sampling, quantization, time-frequency transforms, causal convolutions, and attention in hand, we can zoom out from a single waveform to entire speech and omni-modal systems. In [Chapter 1](01_problem-definition.md) next, we start with two recordings of the exact same English sentence whose tones mean complete opposites, prove why error-free transcription still discards `81%` of speaker intent, and use rate-mismatch, KV-memory, and real-time-factor ledgers to map all six architectural paradigms cleanly.

### Hands-On Micro-Toys & Standalone Workbook (E00-01–E00-08, 8 Exercises)

> To keep the core chapter focused on intuition and principles without spoiling solutions inline, all **8 zero-GPU exercises (`E00-01–E00-08`)** live in Volume III.

- **10-second audible failure micro-toy (`toy 01`)**: Run `.venv/bin/python scripts/omni_lab.py toy 01` to audition aliasing foldback and STFT window smearing (supports `--in your_voice.wav` and `--student` check mode).
- **Open full workbook & solutions**: [Chapter 0: Just-in-Time Signal, Information & Attention Foundations Workbook (8 exercises)](../exercises_en/ex00_math-foundations.md)
- **Verify student implementation**: `.venv/bin/python scripts/omni_lab.py check E00-01` or `check ch00`
