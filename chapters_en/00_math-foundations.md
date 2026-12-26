# Chapter 0 · Just-in-Time Signal, Information & Sequence Attention Foundations

🌐 [简体中文](../chapters/00_math-foundations.md) ｜ **English**

Speech and omni-modal language models span three separate notational traditions: acoustic signal processing, information theory, and sequence neural networks. This chapter presents only the minimal mathematical bedrock needed to read Chapters 1–2 and every engineering budget in this book. It progresses linearly—time sampling → amplitude quantization → probability distributions → time–frequency transforms → causal convolutions → attention and positional encoding—with zero forward dependencies. All remaining topic-specific derivations (`VQ/RVQ/FSQ`, `CTC`, `OT-CFM`, `TMRoPE`, and audio RL) are derived once, just in time, in their dedicated home chapters; see the quick index in [§0.3.1](#sec-0-3-1).

> **Prerequisites & Reading Guide**: This chapter advances through two gates. **Gate 1A ([§0.1](#sec-0-1))** relies only on real-valued sampling, logarithmic decibels, vector dot products, and probability entropy, and directly unlocks [Chapter 1](01_problem-definition.md). **Gate 1B ([§0.2](#sec-0-2))** completes the Short-Time Fourier Transform, Mel spectrograms, 1D causal convolutions, GQA memory accounting, and 1D RoPE, directly unlocking [Chapter 2](02_acoustic-frontends-ssl.md) and the core architecture chapters that follow. All four lengthy proofs are tucked into collapsible drawers so you can master the main five-part flow and hand-worked numbers on a first pass, then expand the derivations on demand. Every worked calculation is reproduced offline by the pure-NumPy kernel [`math_foundations.py`](../codes/chapters/ch00/core/math_foundations.py) and exercise CLI [`chapter00_exercises.py`](../codes/chapters/ch00/chapter00_exercises.py). For hands-on study, pair this chapter with [HB-00 Source & Practice Handbook Index](../codes/chapters/ch00/research_en/README.md), [HB-05 Exercises, Audition & Labs Handbook](../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md), and the zero-install browser labs [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en), [Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en), [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en), and [Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en).

### Core Symbol Quick Reference

> You do not need to memorize this table on a first pass; treat it as a quick lookup while reading.

| Symbol | Meaning & Role | Typical Shape / Units / Range | Confusable-Boundary Reminder |
|---|---|---|---|
| $x[n], f_s$ | Discrete waveform sample sequence and sampling rate (input) | $n\in\mathbb{Z}_{\ge 0}$, units $\mathrm{Hz}$ | $f_s$ is sampling rate, never vocal pitch $f_0$ |
| $B_{\mathrm{bit}}, \Delta_{\mathrm{pcm}}$ | Uniform quantization bit depth and step size (control) | $B_{\mathrm{bit}}\in\mathbb{Z}_{>0}$, $\Delta_{\mathrm{pcm}}=2A_{\max}/2^{B_{\mathrm{bit}}}$ | Bitrates use decimal `kbps`; memory uses binary `GiB` |
| $\mathbf{z}, T_{\mathrm{temp}}, \mathbf{p}, \mathbf{q}$ | Raw candidate scores (positive or negative, not yet probabilities), temperature, true & predicted distributions | $\mathbf{z}\in\mathbb{R}^V$, $T_{\mathrm{temp}}>0$, $\sum p_i=1$ | Always write $T_{\mathrm{temp}}$ for temperature, never bare $T$ |
| $X[k, \ell], H$ | Short-Time Fourier Transform (STFT) complex spectrum and hop length | Shape `(F, L)`, $k$ frequency bin, $\ell$ frame index | Frame index uses $\ell$; network layer depth uses $l$ |
| $\mathbf{W}_{\mathrm{mel}}, \mathbf{M}_{\mathrm{mel}}$ | Triangular Mel filterbank matrix and log-Mel spectrogram | $\mathbf{W}_{\mathrm{mel}}\in\mathbb{R}^{B_{\mathrm{mel}}\times F}$, output `(B_mel, L)` | Compresses only frequency; frame rate $f_s/H$ is unchanged |
| $k_l, s_l, d_l, S_l, R_l$ | Layer-$l$ kernel width, stride, dilation, cumulative stride, and RF | All positive integers, $S_0=1, R_0=1$ | RF increment multiplies **input** stride $S_{l-1}$, not $S_l$ |
| $H_q, H_{\mathrm{kv}}, d_k, d_h, M_{\mathrm{KV}}$ | Query heads, KV heads, per-head dim, and KV-cache bytes | $d_k=d_v=d_h$, $g_{\mathrm{gqa}}=H_q/H_{\mathrm{kv}}$, units `GiB` | Per-head dim $d_k=d_h$; memory uses binary `GiB` |
| $\mathbf{R}_{\Theta, m}^{(i)}, \theta_i, B_{\mathrm{rope}}$ | 1D RoPE $i$-th 2D rotation matrix, angle step per token, and base | $\theta_i=B_{\mathrm{rope}}^{-2i/d_h}$ (rad/token) | Inner product depends only on $n-m$; preserves vector length |

---

<a name="sec-0-1"></a>

## 0.1 Gate 1A: Sampling Theory, Quantization SNR, Decibels & Probability

Sound in nature is a continuous fluctuation of air pressure, whereas GPUs process only discrete integers and finite-precision floating-point tensors. Gate 1A walks continuous sound into probability space in four linear steps: **slicing the time axis (sampling) → ruling the amplitude axis (quantization and decibels) → scoring in vector space (dot product, cosine, and stable Softmax) → measuring mismatch in probability space (entropy, cross-entropy, and asymmetric KL)**.

![Figure 88: Four-gate mathematical roadmap and chapter dependency map](../figures_en/fig88_concept_gate_roadmap.png)

*Figure 88 Reading Guide: What to look for—four color-coded bands mark the book's four sequential mathematical gates; Axes / direction—left to right indicates prerequisite flow rather than study time; Claim verified—Gates 1A→1B on the left form this chapter's minimal bedrock, Gates 2a→2b in the middle live on demand inside Chapters 3–6, and the dashed purple Gate 3 column on the right belongs to [Appendix C](23_appendix-advanced-math.md), so beginners never need to digest every equation upfront.*

<a name="sec-0-1-1"></a>

### 0.1.1 Sampling Theorem, Nyquist Aliasing & the Gibbs Phenomenon

Speeding car wheels in movies often appear to spin backward. The wheel has not reversed; the camera simply captures too few frames per second. When a spoke rotates more than half a turn between frames, your brain picks the shorter angular shortcut and perceives slow backward motion. Audio time sampling obeys the exact same trigonometric periodicity: a microphone records the instantaneous voltage of continuous pressure $x(t_{\mathrm{c}})$ every $T_s = 1 / f_s$ seconds, yielding the discrete sequence $x[n] = x(n T_s)$.

Why does any frequency above half the sampling rate fold back? High-school trigonometry gives the whole picture: shifting a frequency by one full $f_s$ changes the phase between adjacent samples by exactly one full turn ($2\pi$), so the sampled sine or cosine values are identical. If subtracting the nearest integer multiple of $f_s$ yields a negative number (such as $6500 - 8000 = -1500$), that negative frequency simply means an inverted wave spinning backward, and its apparent pitch magnitude is the absolute value. Thus, once a true frequency exceeds the folding frequency $f_{\mathrm{nyq}} = f_s / 2$, its discrete samples coincide point-for-point with a lower-frequency impostor—an irreversible distortion called **aliasing**:

$$
\begin{aligned}
f_s &> 2 f_{\max}, \\
f_{\mathrm{alias}}(f)
&= \left\lvert f - f_s \cdot
   \operatorname{round}\!\left(\frac{f}{f_s}\right) \right\rvert
\end{aligned}
\tag{0-1}
$$

| Symbol | Role | Plain-English Meaning | Shape, Units & Valid Range |
|---|---|---|---|
| $f_s$ | Control | Sampling rate: number of sound snapshots captured per second | Real scalar, units $\mathrm{Hz}$ (typically $8\text{–}48\ \mathrm{kHz}$) |
| $f_{\max}$ | Input | Highest frequency carrying non-zero energy in the continuous signal | Real scalar, units $\mathrm{Hz}$, $f_{\max} \ge 0$ |
| $f$ | Input | True frequency of a single sinusoidal component under inspection | Real scalar, units $\mathrm{Hz}$, $f \ge 0$ |
| $\operatorname{round}(\cdot)$ | State | Rounds to the nearest integer to locate the closest multiple of $f_s$ | Integer map, $\mathbb{R}\to\mathbb{Z}$ |
| $f_{\mathrm{alias}}(f)$ | Output / Target | Apparent fake frequency observed in the discrete sequence after folding | Real scalar, units $\mathrm{Hz}$, always in $[0, f_s/2]$ |

> **30-Second Worked Calculation**: Set $f_s = 8000\ \mathrm{Hz}$ (folding frequency $4000\ \mathrm{Hz}$) and directly sample a pure $f = 6500\ \mathrm{Hz}$ sine wave $\sin(2\pi \cdot 6500\,t_{\mathrm{c}})$.
>
> - **(1) Compute the apparent fake frequency**: First take $f / f_s = 6500 / 8000 = 0.8125$, round to $\operatorname{round}(0.8125) = 1$, and plug into Eq. `(0-1)` to get $f_{\mathrm{alias}} = \lvert 6500 - 8000 \times 1 \rvert = 1500\ \mathrm{Hz}$.
> - **(2) Why the low-frequency impostor carries a minus sign**: Plugging sample times $t_{\mathrm{c}} = n / 8000$ into the angle gives $2\pi \cdot 6500 \cdot (n/8000) = 13\pi n / 8$. Splitting out full turns yields $13\pi n / 8 = 2\pi n - 3\pi n / 8$. By the identity $\sin(2\pi n - \alpha) = -\sin\alpha$, we obtain $\sin(13\pi n/8) = -\sin(3\pi n/8)$, where the minus sign comes directly from phase inversion.
> - **(3) Point-by-point check on the first 4 samples**:

| Sample index $n$ | True high-freq $\sin(13\pi n / 8)$ | Inverted impostor $-\sin(3\pi n / 8)$ | Difference |
|---|---|---|---|
| $n = 0$ | $0.000000$ | $0.000000$ | $0$ |
| $n = 1$ | $-0.923880$ | $-0.923880$ | $0$ |
| $n = 2$ | $-0.707107$ | $-0.707107$ | $0$ |
| $n = 3$ | $+0.382683$ | $+0.382683$ | $0$ |

All four samples match to six decimal places; no downstream neural network can ever recover $6.5\ \mathrm{kHz}$ from that sequence.

Why is the inequality $f_s > 2 f_{\max}$ strict rather than allowing $f_s = 2 f_{\max}$? Right on the folding boundary $f = f_s / 2$, each sample advances phase by exactly $\pi$ radians. A sine wave $\sin(\pi n) = 0$ vanishes completely into silence, while a cosine wave $\cos(\pi n + \phi) = (-1)^n \cos\phi$ tangles initial phase $\phi$ inseparably with amplitude scaling $\cos\phi$. Speech engineering therefore leaves headroom matched to target bandwidth: narrowband telephony uses $8\ \mathrm{kHz}$ (covering vocal-cord pitch $f_0 \approx 80\text{–}300\ \mathrm{Hz}$ and the first three vocal-tract resonance peaks $F_1\text{–}F_3$, though muffled), wideband ASR uses $16\ \mathrm{kHz}$ (preserving crisp fricatives `/s/` and `/f/`), high-fidelity dialogue and TTS use $24\ \mathrm{kHz}$ (retaining breathiness and sibilance), and music uses $44.1 / 48\ \mathrm{kHz}$ (clearing the $20\ \mathrm{kHz}$ hearing ceiling with transition headroom).

Nor can we block frequencies above $f_s / 2$ before downsampling using an infinitely sharp "brick-wall" filter. Cutting off high frequencies abruptly forces sharp waveform edges to overshoot and oscillate with lingering ripples. Whenever a sudden plosive burst such as `/p/`, `/t/`, or `/k/` hits that hard cutoff, a stubborn **8.95%** overshoot appears beside the step regardless of how fine the filter is (a two-sided $-1\to +1$ jump shows $17.90\%$ peak-to-peak overshoot). This is the **Gibbs phenomenon**. Practical anti-aliasing resamplers therefore reserve a smooth transition band across $0.45 f_s \to 0.50 f_s$, suppressing unwanted highs by 80 dB to 100 dB while eliminating audible pre-ringing before plosives. The exact link between frequency cutoffs and time-domain ripples will become transparent once we cover the Fourier transform in [§0.2.1](#sec-0-2-1). Keep the two names distinct: the **Gibbs phenomenon** is time-domain ringing from hard frequency truncation, whereas **Gibbs' inequality** in [§0.1.4](#sec-0-1-4) is the information-theoretic theorem that KL divergence is non-negative.

<details data-pdf-mode="open-compact">
<summary>Derivation Proof: Aliasing Trigonometric Folding Identity, Ideal Low-Pass sinc Inverse Transform & Gibbs Constant Si(π)</summary>

> Note: Proof 2 below uses the inverse Fourier transform. First-time readers may read Proof 1 now and return to Proof 2 after finishing [§0.2.1](#sec-0-2-1).

**Proof 1 · Arbitrary Integer-Multiple Folding Algebra**: For any positive integer $k$ and frequency $f' = k f_s \pm f$, because $2\pi k n$ is always an integer multiple of $2\pi$, trigonometric periodicity and parity give:

$$
\begin{aligned}
\cos\!\left(2\pi \frac{k f_s \pm f}{f_s} n\right)
&= \cos\!\left(\pm 2\pi \frac{f}{f_s} n\right)
 = \cos\!\left(2\pi \frac{f}{f_s} n\right), \\
\sin\!\left(2\pi \frac{k f_s \pm f}{f_s} n\right)
&= \sin\!\left(\pm 2\pi \frac{f}{f_s} n\right)
 = \pm \sin\!\left(2\pi \frac{f}{f_s} n\right)
\end{aligned}
$$

where $n \in \mathbb{Z}_{\ge 0}$ is the discrete sample index. Thus cosine components fold back in phase at $k f_s - f$, while sine components reverse sign (complex conjugate flip in spectrum).

**Proof 2 · Ideal Brick-Wall Low-Pass Kernel & 8.95% Overshoot Limit**: Let $\mathrm{j} = \sqrt{-1}$ be the imaginary unit, $f_c$ be the low-pass cutoff frequency, and $\mathbb{I}(\cdot)$ be the indicator function (equal to $1$ when the condition holds and $0$ otherwise). Taking the inverse Fourier transform of the rectangular response $H_{\mathrm{ideal}}(f)=\mathbb{I}(\lvert f\rvert\le f_c)$ yields the time-domain impulse response:

$$
\begin{aligned}
h_{\mathrm{ideal}}(t_{\mathrm{c}})
&= \int_{-f_c}^{+f_c} e^{\mathrm{j} 2\pi f t_{\mathrm{c}}}\,\mathrm{d}f \\
&= \frac{e^{\mathrm{j} 2\pi f_c t_{\mathrm{c}}}
   - e^{-\mathrm{j} 2\pi f_c t_{\mathrm{c}}}}{\mathrm{j} 2\pi t_{\mathrm{c}}} \\
&= 2 f_c \frac{\sin(2\pi f_c t_{\mathrm{c}})}{2\pi f_c t_{\mathrm{c}}}
 = 2 f_c \operatorname{sinc}(2 f_c t_{\mathrm{c}})
\end{aligned}
$$

where $t_{\mathrm{c}} \in \mathbb{R}$ denotes continuous time. Convolving a unit step with $h_{\mathrm{ideal}}(t_{\mathrm{c}})$ produces its first extremum at $t_{\mathrm{c}} = 1 / (2 f_c)$, where the overshoot equals the Wilbraham–Gibbs constant:

$$
\begin{aligned}
G_{\mathrm{Gibbs}}
&= \frac{1}{\pi}\int_{0}^{\pi} \frac{\sin u}{u}\,\mathrm{d}u - \frac{1}{2} \\
&= \frac{\operatorname{Si}(\pi)}{\pi} - \frac{1}{2}
 \approx \frac{1.851937}{3.141593} - 0.5 \approx 0.08949
\end{aligned}
$$

where $\operatorname{Si}(x) = \int_0^x (\sin u / u)\,\mathrm{d}u$ is the sine integral function.

</details>

![Figure 1: Nyquist undersampling time-domain aliasing fold-back vs. uniform PCM bit-depth SQNR](../figures_en/fig01_ch00_sampling_aliasing.png)

*Figure 1 Reading Guide: What to look for—the left panel traces a high-frequency sine wave intersecting its inverted low-frequency impostor at every undersampled instant, while the right panel plots the linear slope between bit depth and SQNR; Axes—left plots normalized amplitude vs. time, right plots $\mathrm{SQNR}\ (\mathrm{dB})$ vs. bit depth $B_{\mathrm{bit}}$; Claim verified—directly confirms the irreversible sample-for-sample coincidence of Eq. `(0-1)` and previews the $+6.02\ \mathrm{dB/bit}$ line of Eq. `(0-2)`.*

> **Failure Boundary**: Downsampling $16\ \mathrm{kHz}$ audio to $8\ \mathrm{kHz}$ via naive array slicing `wav[::2]` without an anti-aliasing low-pass filter folds $4\text{–}8\ \mathrm{kHz}$ sibilants like `/s/` into the $0\text{–}4\ \mathrm{kHz}$ speech band as unrecoverable metallic buzz. Conversely, forcing a zero-transition brick-wall filter injects audible pre-echo ringing right before sharp plosives.

<a name="sec-0-1-2"></a>

### 0.1.2 Uniform PCM Quantization Integral, Crest Factor, Bitrate & Decibels

Sampling decides *how often* we measure voltage; **quantization** decides *how many binary bits* each measurement gets. Dividing the continuous amplitude range $[-A_{\max}, +A_{\max}]$ into $2^{B_{\mathrm{bit}}}$ equal ticks works like measuring height with a coarse staircase ruler: every sample rounds to the nearest tick, leaving a quantization error $e[n] = \hat{x}[n] - x[n]$. Speech codecs use a **mid-tread** staircase with an explicit tick right on `0` (such as `..., -0.25, 0, +0.25, ...`) so tiny silence noise inside $[-\Delta_{\mathrm{pcm}}/2, +\Delta_{\mathrm{pcm}}/2]$ snaps cleanly to zero instead of chattering between `-0.125` and `+0.125` as in a mid-riser staircase.

Under Bennett's four high-resolution assumptions—no clipping, high bit depth, smooth density inside each bin, and rich enough signal variation that rounding remainders behave like random noise—the step size is $\Delta_{\mathrm{pcm}} = 2 A_{\max} / 2^{B_{\mathrm{bit}}}$, the error is uniform on $[-\Delta_{\mathrm{pcm}}/2, +\Delta_{\mathrm{pcm}}/2]$ with variance $\sigma_e^2 = \Delta_{\mathrm{pcm}}^2 / 12$, and a full-scale sine wave has mean power $P_s = A_{\max}^2 / 2$. Taking the decibel ratio cancels $A_{\max}$ and splits the log of a product into a sum:

$$
\begin{aligned}
\mathrm{SQNR}_{\mathrm{dB}}
&= 10\log_{10}\!\left(\frac{P_s}{\sigma_e^2}\right) \\
&= 10\log_{10}\!\left(
   \frac{A_{\max}^2 / 2}{(4 A_{\max}^2 / 2^{2 B_{\mathrm{bit}}}) / 12}
   \right) \\
&= 10\log_{10}\!\left(\frac{3}{2}\right)
 + B_{\mathrm{bit}}\cdot 10\log_{10}(4) \\
&\approx 6.0206\,B_{\mathrm{bit}} + 1.7609
\end{aligned}
\tag{0-2}
$$

Both classic constants have clear physical origins: **$6.0206 = 10\log_{10}(4)$** comes from doubling the number of steps per extra bit, which halves step size $\Delta_{\mathrm{pcm}}$ and shrinks error power $\Delta_{\mathrm{pcm}}^2/12$ to $1/4$ (a guaranteed $+6.02\ \mathrm{dB}$ per bit); **$1.7609 = 10\log_{10}(3/2)$** comes from dividing the full-scale sine power factor $1/2$ by the uniform-error factor $4/12 = 1/3$ to get $3/2$.

| Symbol | Role | Plain-English Meaning | Shape, Units & Valid Range |
|---|---|---|---|
| $A_{\max}$ | Control | Full-scale peak amplitude before clipping | Real scalar, normalized to $1.0$ (`0 dBFS`, decibels relative to full scale) |
| $B_{\mathrm{bit}}$ | Control | Uniform PCM bit depth per sample | Positive integer, units `bit` (typically $16$ or $24$ for speech) |
| $\Delta_{\mathrm{pcm}}$ | State | Voltage spacing between adjacent quantization ticks | Real scalar, $\Delta_{\mathrm{pcm}} > 0$, halves per extra bit |
| $P_s$ | Input | Mean power of a full-scale sinusoidal signal | Real scalar, $P_s = A_{\max}^2 / 2 > 0$ |
| $\sigma_e^2$ | State | Mean-square power (variance) of uniform quantization error | Real scalar, $\sigma_e^2 = \Delta_{\mathrm{pcm}}^2 / 12 > 0$ |
| $\mathrm{SQNR}_{\mathrm{dB}}$ | Output / Target | Signal-to-quantization-noise ratio in decibels | Real scalar, units $\mathrm{dB}$; higher means cleaner audio |

> **30-Second Worked Calculation**: Start with a `3-bit` two's-complement staircase ($A_{\max} = 1.0$, $2^3 = 8$ levels, step $\Delta_{\mathrm{pcm}} = 2.0 / 8 = 0.25$, error box $\pm 0.125$). Because signed integers devote 1 slot to `0`, the negative side gets 4 ticks (`-4` to `-1`) while the positive side has only 3 (`+1` to `+3`), yielding the 8 valid ticks `[-1.00, -0.75, -0.50, -0.25, 0.00, +0.25, +0.50, +0.75]`—which is why the upper ceiling stops at `+0.75` rather than `+1.00`. Three sample readings land as follows:

| Raw 3-bit sample $x[n]$ | Nearest tick $\hat{x}[n]$ (signed code) | Error $e = \hat{x} - x$ | Clipped? |
|---|---|---|---|
| $+0.31$ | $+0.25$ (`+1`) | $-0.06$ | No (within $\pm 0.125$) |
| $-0.62$ | $-0.50$ (`-2`) | $+0.12$ | No (near edge) |
| $+0.95$ | $+0.75$ (`+3`) | $-0.20$ | Yes (exceeds top tick) |

Plugging common recording bit depths into Eq. `(0-2)` gives: `4-bit` (16 levels) = $25.84\ \mathrm{dB}$; `8-bit` (256 levels) = $49.93\ \mathrm{dB}$; standard `16-bit` ($65{,}536$ levels, $\Delta_{\mathrm{pcm}} \approx 0.00003052$) = $6.0206 \times 16 + 1.7609 =$ **$98.09\ \mathrm{dB}$**; and `24-bit` ($16{,}777{,}216$ levels) = $146.26\ \mathrm{dB}$.

<details data-pdf-mode="open-compact">
<summary>Derivation Proof: Uniform Quantization Noise Variance Δ²/12 & Full-Scale Sine Power Integral</summary>

**Proof 1 · Error Variance $\Delta_{\mathrm{pcm}}^2 / 12$**: On $[-\Delta_{\mathrm{pcm}}/2, +\Delta_{\mathrm{pcm}}/2]$, the probability density is constant at $p_E(e) = 1 / \Delta_{\mathrm{pcm}}$. By odd-function symmetry, $\mathbb{E}[E] = 0$, so the variance equals the second-moment definite integral:

$$
\begin{aligned}
\sigma_e^2
&= \int_{-\Delta_{\mathrm{pcm}}/2}^{+\Delta_{\mathrm{pcm}}/2}
   \frac{1}{\Delta_{\mathrm{pcm}}}\, e^2\,\mathrm{d}e \\
&= \frac{1}{\Delta_{\mathrm{pcm}}}
   \left[\frac{e^3}{3}\right]_{-\Delta_{\mathrm{pcm}}/2}^{+\Delta_{\mathrm{pcm}}/2} \\
&= \frac{1}{3\Delta_{\mathrm{pcm}}}
   \left(\frac{\Delta_{\mathrm{pcm}}^3}{8}
   + \frac{\Delta_{\mathrm{pcm}}^3}{8}\right)
 = \frac{\Delta_{\mathrm{pcm}}^2}{12}
\end{aligned}
$$

where $e$ denotes the continuous quantization-error variable inside one bin.

**Proof 2 · Full-Scale Sine Wave Mean Power**: For $x(t_{\mathrm{c}}) = A_{\max}\sin(2\pi f_0 t_{\mathrm{c}})$, applying the double-angle identity $\sin^2\theta = (1 - \cos 2\theta)/2$ over one full period $T_0 = 1/f_0$ gives:

$$
\begin{aligned}
P_s
&= \frac{1}{T_0}\int_{0}^{T_0}
   A_{\max}^2 \sin^2(2\pi f_0 t_{\mathrm{c}})\,\mathrm{d}t_{\mathrm{c}} \\
&= \frac{A_{\max}^2}{2 T_0}\int_{0}^{T_0}
   \bigl(1 - \cos(4\pi f_0 t_{\mathrm{c}})\bigr)\,\mathrm{d}t_{\mathrm{c}}
 = \frac{A_{\max}^2}{2}
\end{aligned}
$$

where $f_0$ is the sine frequency and $T_0 = 1/f_0$ is its period; integrating two cosine cycles yields zero, leaving the mean $1/2$ of the constant term.

</details>

![Figure 168 [Teaching SVG]: Uniform quantization staircase, bounded ±Δ/2 sawtooth error, and overload clipping](../figures_en/svg/svg_ch00_quant_clipping.svg)

*Figure 168 Reading Guide: What to look for—from left to right, observe the 3-bit staircase approximation, bounded sawtooth error inside the normal range, and hard flat-top clipping beyond full scale; Axes—all three panels plot discrete sample index horizontally, with pressure amplitude, quantization error $e[n]$, and overloaded amplitude relative to $\pm A_{\max}$ vertically; Claim verified—without overload, error stays strictly inside $[-\Delta/2, +\Delta/2]$ (variance $\Delta^2/12$), whereas crossing $\pm A_{\max}$ slices off wave peaks and injects harsh odd harmonics, explaining why real speech needs headroom.*

Real human speech is far spikier than a steady sine wave. Average loudness is measured by the root-mean-square amplitude $A_{\mathrm{rms}} = \sqrt{\frac{1}{N}\sum_{n} x[n]^2}$ (square each voltage, average, then take the square root), and the peak-to-RMS ratio is the **crest factor** $\mathrm{CF}_{\mathrm{dB}} = 20\log_{10}(A_{\mathrm{peak}} / A_{\mathrm{rms}})$. A full-scale sine wave has $A_{\mathrm{rms}} = A_{\mathrm{peak}} / \sqrt{2}$, giving a crest factor of only $20\log_{10}\sqrt{2} \approx 3.01\ \mathrm{dB}$, whereas natural speech stays quiet most of the time and spikes sharply on loud vowels or bursts, reaching $12\text{–}18\ \mathrm{dB}$. Turning down recording gain to protect those peaks leaves $(\mathrm{CF}_{\mathrm{dB}} - 3.01)\ \mathrm{dB}$ of unused dynamic range. Consequently, the effective SQNR of `16-bit` PCM on real speech drops to roughly $98.09 + (3.01 - 12.0) = 89.10\ \mathrm{dB}$ ($14.51$ effective bits) at $\mathrm{CF} = 12\ \mathrm{dB}$, $86.10\ \mathrm{dB}$ ($14.01$ bits) at $\mathrm{CF} = 15\ \mathrm{dB}$, and $83.10\ \mathrm{dB}$ ($13.51$ bits) at $\mathrm{CF} = 18\ \mathrm{dB}$.

Studio pipelines therefore record in `24-bit` with nominal peaks parked near `-18 dBFS` (leaving $18\ \mathrm{dB}$ of headroom below digital full scale): sudden laughter never clips, yet more than `18 bit` of clean dynamic range remains intact. When reducing `24-bit` audio down to `16-bit`, engineers add tiny random dither (TPDF dither) to break periodic low-level truncation distortion into a smooth noise floor.

| Audio Format / Codec | Sampling Rate $f_s$ | Channels & Bit Depth / Rate | Bitrate (`kbps`) | Hourly Size (`MiB/hr`) | Typical Role |
|---|---|---|---|---|---|
| Narrowband telephony PCM | $8\ \mathrm{kHz}$ | Mono, `8-bit` | $64.0$ | $27.47$ | Legacy narrowband baseline |
| Standard ASR PCM | $16\ \mathrm{kHz}$ | Mono, `16-bit` | $256.0$ | $109.86$ | Whisper & ASR front-ends |
| Dialogue & TTS PCM | $24\ \mathrm{kHz}$ | Mono, `16-bit` | $384.0$ | $164.79$ | High-fidelity vocoder targets |
| CD stereo / Studio PCM | $44.1 / 48\ \mathrm{kHz}$ | Stereo `16-bit` / Mono `24-bit` | $1411.2 / 1152.0$ | $605.62 / 494.38$ | Music mastering / studio capture |
| Mimi (8-layer RVQ) | $24\ \mathrm{kHz}$ | $12.5\ \mathrm{Hz} \times 8 \times 11\ \mathrm{bit}$ | $1.1$ | $\approx 0.47$ | Full-duplex discrete acoustic tokens |
| GLM-4-Voice (single code) | $16\ \mathrm{kHz}$ | $12.5\ \mathrm{Hz} \times 1 \times 14\ \mathrm{bit}$ | $0.175$ | $\approx 0.08$ | Ultra-low-bitrate semantic speech LM |

Decibels turn ratios spanning a dozen orders of magnitude into simple additions and subtractions. Because acoustic power scales with amplitude squared ($P \propto A^2$) and $\log_{10}(A^2) = 2\log_{10} A$, power ratios carry a factor of `10` whereas amplitude ratios carry a factor of `20`:

$$
\begin{aligned}
\mathrm{SNR}_{\mathrm{dB}}
&= 10\log_{10}\!\left(\frac{P_{\mathrm{signal}}}{P_{\mathrm{noise}}}\right)
 = 10\log_{10}\!\left(\frac{A_{\mathrm{rms,sig}}^2}{A_{\mathrm{rms,noise}}^2}\right) \\
&= 20\log_{10}\!\left(\frac{A_{\mathrm{rms,sig}}}{A_{\mathrm{rms,noise}}}\right)
\end{aligned}
\tag{0-3}
$$

> **Symbol Quick-Read**: $P_{\mathrm{signal}}$ and $P_{\mathrm{noise}}$ are mean signal and noise powers (inputs, $>0$); $A_{\mathrm{rms,sig}}$ and $A_{\mathrm{rms,noise}}$ are their corresponding RMS amplitudes (inputs, $>0$); $\mathrm{SNR}_{\mathrm{dB}}$ is the signal-to-noise ratio in decibels (output). Quick anchors: a $4\times$ power increase is $+6.02\ \mathrm{dB}$, whereas a $4\times$ amplitude increase is $+12.04\ \mathrm{dB}$.

> **30-Second Worked Calculation**: Do not take the arithmetic mean of decibel values across clips—because the logarithm is strictly concave (concave downward), averaging after taking logs systematically understates the true mean. Suppose clip A sits at $0\ \mathrm{dB}$ (linear power ratio $10^0 = 1$) and clip B sits at $20\ \mathrm{dB}$ (linear power ratio $10^2 = 100$). Averaging dB directly gives $(0 + 20) / 2 = 10.00\ \mathrm{dB}$. Converting back to the linear power domain first gives $(1 + 100) / 2 = 50.50$, whose logarithm is $10\log_{10}(50.50) \approx 17.03\ \mathrm{dB}$—a **$7.03\ \mathrm{dB}$** gap!

> **Audition Comparison**: Put on headphones and compare two deterministic WAV groups separating controlled physical sweeps from real speech quantization: (1) **Controlled linear chirp aliasing** (2.0 s `400 → 3,600 Hz` linear sweep, shared export gain `0.50`): clean reference [ch00_alias_clean_16k.wav](../codes/chapters/ch00/audio/ch00_alias_clean_16k.wav) ($16\ \mathrm{kHz}$, alias-free) vs. undersampled aliasing [ch00_alias_folded_4k.wav](../codes/chapters/ch00/audio/ch00_alias_folded_4k.wav) ($4\ \mathrm{kHz}$ decimation folding highs into harsh false tones); (2) **Real Mandarin female speech quantization** (2.0 s `zh_female_clean.wav`, LibriVox PD, crest factor $\mathrm{CF} = 16.08\ \mathrm{dB}$, shared export gain `0.65`): `16-bit` [ch00_pcm_16bit.wav](../codes/chapters/ch00/audio/ch00_pcm_16bit.wav) (full-scale sine ceiling $98.09\ \mathrm{dB}$; measured SQNR **$85.04\ \mathrm{dB}$** on this real speech) vs. `4-bit` [ch00_pcm_4bit_quant.wav](../codes/chapters/ch00/audio/ch00_pcm_4bit_quant.wav) (full-scale sine ceiling $25.84\ \mathrm{dB}$; measured SQNR **$13.70\ \mathrm{dB}$**, leaving obvious gritty hiss on decaying tails).

> **Failure Boundary**: For extreme low bit depths (`1-bit`/`2-bit`), sustained silence, or overloaded clipped waveforms, Bennett's four assumptions fail and Eq. `(0-2)` no longer applies. Likewise, averaging per-utterance dB numbers directly in an evaluation script systematically underestimates the true mean linear power ratio.

<a name="sec-0-1-3"></a>

### 0.1.3 Vector Dot Product, Cosine Similarity & Half-Precision Stable Softmax

Once audio is sliced into frames and passed into a neural network, every frame and token becomes a high-dimensional vector $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$. Two rulers measure how alike two vectors are: the **dot product** responds to both angle and length, while **cosine similarity** divides out the norms to project both vectors onto the unit sphere, comparing direction alone. Every linear layer in this book—from Mel projections to attention projections—is simply a batch of parallel dot products between an input vector and target directions.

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

| Symbol | Role | Plain-English Meaning | Shape, Units & Valid Range |
|---|---|---|---|
| $\mathbf{u}, \mathbf{v}$ | Input | Two feature vectors being compared (e.g., speaker or token embeddings) | Column vectors $\mathbb{R}^d$ with entries $u_i, v_i \in \mathbb{R}$ |
| $d$ | Control | Vector feature dimensionality | Positive integer (typically $256\text{–}4096$ in speech LMs) |
| $\lVert \mathbf{u} \rVert_2, \lVert \mathbf{v} \rVert_2$ | State | Euclidean norms ($\sqrt{\sum u_i^2}$) of both vectors | Non-negative scalars, both required $> 0$ for cosine |
| $\theta$ | State | Directional angle between the two vectors in $d$-D space | Radians, $\theta \in [0, \pi]$ |
| $\langle \mathbf{u}, \mathbf{v} \rangle, \operatorname{sim}(\mathbf{u}, \mathbf{v})$ | Output / Target | Raw dot product and norm-invariant cosine similarity | Dot product $\in \mathbb{R}$; cosine similarity $\in [-1, 1]$ |

> **30-Second Worked Calculation**: Fix $\mathbf{u} = [3, 4]^\top$ (norm $\sqrt{3^2+4^2}=5$) and compare it against a $2\times$ scaled copy $\mathbf{v}_1 = [6, 8]^\top$ (norm $10$) and a rotated equal-length vector $\mathbf{v}_2 = [4, 3]^\top$ (norm $5$). Their dot products are $3\times 6 + 4\times 8 = 50$ and $3\times 4 + 4\times 3 = 24$, while their cosine similarities are $50/(5\times 10) = 1.0000$ and $24/(5\times 5) = 0.9600$. That is why speaker similarity (`SIM-o`) must divide out vector norms to stay invariant to loudness, whereas a classifier head's dot product sharpens logits whenever hidden-state norms grow.

A model's final linear layer outputs raw scores (logits) $\mathbf{z} \in \mathbb{R}^V$ that can be positive or negative, which must be turned into positive probabilities summing to `1`. Why not simply divide $z_i / \sum_j z_j$? Negative scores would create negative probabilities or a zero denominator, and adding a constant to every score would alter the ratios. Applying the exponential $e^{z_i}$ solves all three issues at once: every value becomes strictly positive, gaps between top candidates stand out, and any uniform constant shift cancels between numerator and denominator.

On GPU half-precision hardware, however, dynamic range is tight: the largest finite `float16` value is just $65{,}504$, so a single score reaching $z_i = 12$ sends $\exp(12) \approx 162{,}755$ straight to `Inf`, immediately causing `Inf / Inf = NaN` (`bfloat16` and `float32` overflow near $88.72$). Multiplying numerator and denominator by $e^{-m / T_{\mathrm{temp}}}$ (where $m = \max_j z_j$) caps the largest exponent at $e^0 = 1$:

$$
p_i
= \frac{e^{z_i / T_{\mathrm{temp}}}}{\sum_{j=1}^{V} e^{z_j / T_{\mathrm{temp}}}}
= \frac{e^{z_i / T_{\mathrm{temp}}} \cdot e^{-m / T_{\mathrm{temp}}}}
       {\sum_{j=1}^{V} e^{z_j / T_{\mathrm{temp}}} \cdot e^{-m / T_{\mathrm{temp}}}}
= \frac{e^{(z_i - m) / T_{\mathrm{temp}}}}
       {\sum_{j=1}^{V} e^{(z_j - m) / T_{\mathrm{temp}}}}
\tag{0-5}
$$

| Symbol | Role | Plain-English Meaning | Shape, Units & Valid Range |
|---|---|---|---|
| $\mathbf{z}, z_i$ | Input | Unnormalized logit vector and its $i$-th entry | $\mathbf{z} \in \mathbb{R}^V$, $z_i \in \mathbb{R}$ |
| $V$ | Control | Vocabulary or codebook size | Positive integer (merged omni vocabularies reach $152{,}000$) |
| $m$ | State | Maximum entry of $\mathbf{z}$, subtracted to stop exponent overflow | Real scalar, ensuring all $z_j - m \le 0$ |
| $T_{\mathrm{temp}}$ | Control | Sampling temperature governing distribution sharpness | Real scalar, $T_{\mathrm{temp}} > 0$ (low sharpens, high flattens) |
| $Z$ | State | Shifted partition function, $Z = \sum_{j=1}^{V} e^{(z_j - m)/T_{\mathrm{temp}}}$ | Positive scalar; must accumulate in `float32` to prevent overflow |
| $p_i$ | Output / Target | Normalized predicted probability for class $i$ | $p_i \in (0, 1]$ with $\sum_{i=1}^V p_i = 1$ |

During cross-entropy training, we need log-probabilities $\ln p_i$. Computing $p_i$ first and then taking $\ln$ fails whenever a tiny probability underflows to `0`, triggering $\ln(0) = -\infty$. At $T_{\mathrm{temp}}=1$, production code computes the stable log-partition function $\operatorname{LSE}(\mathbf{z})$ and subtracts it directly:

$$
\operatorname{LSE}(\mathbf{z}) = m + \ln\!\left(\sum_{j=1}^{V} e^{z_j - m}\right),
\qquad
\ln p_i = z_i - \operatorname{LSE}(\mathbf{z})
$$

Here $\operatorname{LSE}(\mathbf{z}) = \ln\!\bigl(\sum_{j=1}^V e^{z_j}\bigr)$ is the log of the unshifted denominator; factoring $e^m$ outside keeps every summed term at most `1`, preventing both overflow and underflow.

> **30-Second Worked Calculation**: Compare $\mathbf{z} = [2.0, 1.0, 0.0]^\top$ with the shifted vector $\mathbf{z}' = [100.0, 99.0, 98.0]^\top$ obtained by adding 98. Naive $\exp(100)$ overflows immediately in both `float16` and `float32`, whereas subtracting $m$ maps both identically to $[0, -1, -2]^\top$. At $T_{\mathrm{temp}}=1.0$, the denominator is $Z = e^0 + e^{-1} + e^{-2} = 1 + 0.367879 + 0.135335 = 1.503215$, yielding $\mathbf{p} = [0.665241, 0.244728, 0.090031]^\top$. The table below compares three temperature settings (the exact uncertainty metric for these distributions is introduced in the next section):

| Temperature $T_{\mathrm{temp}}$ | Scaled shifted logits $(z - m)/T_{\mathrm{temp}}$ | Output probabilities $\mathbf{p}$ | Shape of distribution |
|---|---|---|---|
| $0.25$ (cold) | $[0,\ -4,\ -8]^\top$ | $[0.9817,\ 0.0180,\ 0.0003]^\top$ | Razor-sharp, nearly greedy |
| $1.0$ (standard) | $[0,\ -1,\ -2]^\top$ | $[0.6652,\ 0.2447,\ 0.0900]^\top$ | Preserves raw logit gaps |
| $4.0$ (hot) | $[0,\ -0.25,\ -0.50]^\top$ | $[0.4192,\ 0.3265,\ 0.2543]^\top$ | Flattened toward uniform $[0.333, 0.333, 0.333]^\top$ |

> **Failure Boundary**: Even after max-subtraction, summing $V \approx 152{,}000$ near-unit terms in `float16` during model initialization crosses $65{,}504$ on the $65{,}505$-th term and overflows to `Inf`. Always upcast Softmax denominator reductions, $\operatorname{LSE}$, and cross-entropy loss to `float32`. Also, as $T_{\mathrm{temp}} \to 0^+$, always **subtract $m$ before dividing by $T_{\mathrm{temp}}$**, avoiding `Inf - Inf = NaN`.

<a name="sec-0-1-4"></a>

### 0.1.4 Surprisal, Entropy, Cross-Entropy, Gibbs' Inequality & Asymmetric KL

Define an event's **surprisal** as $I(x) = -\ln p(x)$ in `nats` (or using $\log_2$ in `bits`, where $1\ \mathrm{nat} \approx 1.4427\ \mathrm{bits}$): a sunny day in the desert ($p=0.99$) brings almost no surprise ($0.0145\ \mathrm{bits}$), while a desert blizzard ($p=0.01$) carries $6.6439\ \mathrm{bits}$. Two foundational averages come first: averaging a true distribution $\mathbf{p}$'s own surprisal gives **Shannon entropy** $H(\mathbf{p})$, and averaging a model distribution $\mathbf{q}$'s surprisal under the true weights $\mathbf{p}$ gives **cross-entropy** $H(\mathbf{p}, \mathbf{q})$:

$$
H(\mathbf{p}) = -\sum_{i} p_i \ln p_i, \qquad
H(\mathbf{p}, \mathbf{q}) = -\sum_{i} p_i \ln q_i
$$

where $p_i$ is the true probability of class $i$ and $q_i$ is the model's predicted probability. For the $T_{\mathrm{temp}}=1.0$ distribution $[0.6652, 0.2447, 0.0900]^\top$ from §0.1.3, entropy equals $0.8324\ \mathrm{nats}$, dropping to $0.0930\ \mathrm{nats}$ at $T_{\mathrm{temp}}=0.25$ and climbing to $1.0781\ \mathrm{nats}$ at $T_{\mathrm{temp}}=4.0$ (close to the uniform ceiling $\ln 3 \approx 1.0986\ \mathrm{nats}$).

The extra coding detour paid because $\mathbf{q}$ disagrees with $\mathbf{p}$ is the **KL divergence**. The double bar `||` is directional—remember this rule of thumb: **in $D_{\mathrm{KL}}(\mathbf{A}\parallel\mathbf{B})$, whichever distribution sits on the left supplies the probability weights that tally every term**:

$$
D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q})
= \sum_{i} p_i \ln\frac{p_i}{q_i}
= H(\mathbf{p}, \mathbf{q}) - H(\mathbf{p})
\tag{0-6}
$$

| Symbol | Role | Plain-English Meaning | Shape, Units & Valid Range |
|---|---|---|---|
| $\mathbf{p}, p_i$ | Input | Ground-truth target probability distribution and class-$i$ mass | Non-negative numbers summing to 1: $p_i \ge 0$, $\sum_i p_i = 1$ |
| $\mathbf{q}, q_i$ | State | Model's predicted probability distribution and class-$i$ mass | Non-negative numbers summing to 1: $q_i \ge 0$, $\sum_i q_i = 1$ |
| $H(\mathbf{p})$ | State | Intrinsic uncertainty of the true distribution (constant in training) | Non-negative scalar, units `nats`, $H(\mathbf{p}) \in [0, \ln V]$ |
| $H(\mathbf{p}, \mathbf{q})$ | Output / Target | Mean coding cost of true distribution $\mathbf{p}$ under model $\mathbf{q}$ | Non-negative scalar, units `nats`, always $H(\mathbf{p}, \mathbf{q}) \ge H(\mathbf{p})$ |
| $D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q})$ | Output / Target | Relative entropy weighted by left-hand $\mathbf{p}$ (with $0\ln 0 = 0$) | Non-negative scalar, units `nats`, asymmetric: $\mathrm{KL}(\mathbf{p}\parallel\mathbf{q}) \neq \mathrm{KL}(\mathbf{q}\parallel\mathbf{p})$ |

Swapping $\mathbf{p}$ and $\mathbf{q}$ yields the **reverse KL** $D_{\mathrm{KL}}(\mathbf{q} \parallel \mathbf{p}) = \sum_i q_i \ln(q_i / p_i)$. Because the model $\mathbf{q}$ now sits on the left, putting non-zero mass $q_i > 0$ into a low-probability valley where $p_i \approx 0$ blows up $q_i / p_i$ and incurs a massive penalty. Conversely, dropping $q_i \approx 0$ on a second true mode barely costs anything, so the model avoids valleys and locks onto one crisp mode. That asymmetry explains why supervised fine-tuning (SFT, minimizing forward KL) spreads mass to cover every valid pronunciation, whereas reinforcement learning (RL, anchored by reverse KL) locks onto one sharp prosodic mode.

> **30-Second Worked Calculation (with Anchor Calculation 0-1)**:
>
> - **(1) Anchor Calculation 0-1 (Cross-Entropy & Perplexity PPL)**: In supervised training, a ground-truth label is encoded as a **one-hot vector** (`1` on the sole correct class, `0` everywhere else). Reusing $\mathbf{z} = [2.0, 1.0, 0.0]^\top$ with $\mathbf{p} = [1, 0, 0]^\top$ gives $q_0 = 0.665241$ from §0.1.3, so $\mathrm{CE} = -\ln q_0 = \ln(1.503215) = 0.407606\ \mathrm{nats}$ ($0.588051\ \mathrm{bits}$). **Perplexity** $\mathrm{PPL} = e^{\mathrm{CE}}$ measures how many equally likely choices the model is effectively guessing among—here $\mathrm{PPL} = 1.503215$, equivalent to rolling a fair 1.50-sided die.
> - **(2) Forward vs. Reverse KL Reversal on a Bimodal Target**: Take a bimodal prosody target $\mathbf{p} = [0.49, 0.02, 0.49]^\top$ ($H(\mathbf{p}) = 0.7773\ \mathrm{nats}$, with class 2 as a $0.02$ valley), and compare a valley-bridging wide guess $\mathbf{q}_{\mathrm{broad}} = [0.34, 0.32, 0.34]^\top$ against a single-mode guess $\mathbf{q}_{\mathrm{mode}} = [0.96, 0.02, 0.02]^\top$. Breaking down every term by class makes the reversal unmistakable:

| Class | True $p_i$ | Broad $q_{\mathrm{broad}}$ | Mode $q_{\mathrm{mode}}$ | Forward $p_i\ln(p_i/q_i)$ (broad / mode) | Reverse $q_i\ln(q_i/p_i)$ (broad / mode) |
|---|---|---|---|---|---|
| 1 (left peak) | $0.49$ | $0.34$ | $0.96$ | $+0.1791$ / $-0.3295$ | $-0.1243$ / $+0.6456$ |
| 2 (valley) | $0.02$ | $0.32$ | $0.02$ | $-0.0555$ / $0.0000$ | **$+0.8872$** / $0.0000$ |
| 3 (right peak) | $0.49$ | $0.34$ | $0.02$ | $+0.1791$ / **$+1.5673$** | $-0.1243$ / $-0.0640$ |
| **Total (`nats`)** | $1.00$ | $1.00$ | $1.00$ | **0.3027** (broad wins) / 1.2378 | 0.6387 / **0.5817** (mode wins) |

The two bold cells tell the whole story: forward KL weights by true $p_i$, penalizing the missed right peak by **$+1.5673$** so the broad guess wins cleanly ($0.3027$ vs. $1.2378$); reverse KL weights by model $q_i$, penalizing the filled valley by **$+0.8872$** so the single-mode guess flips ahead ($0.5817$ vs. $0.6387$).

<details data-pdf-mode="open-compact">
<summary>Derivation Proof: Proving Gibbs Inequality via the Logarithm Tangent Bound ln u ≤ u - 1</summary>

For $u > 0$, $\ln u$ has value $0$ and derivative $1$ at $u = 1$, giving tangent line $y = u - 1$. Define $g(u) = (u - 1) - \ln u$; its derivative $g'(u) = 1 - 1/u$ is strictly negative on $(0,1)$ and strictly positive on $(1,+\infty)$. Hence $u = 1$ is the unique global minimum with $g(1)=0$, proving $\ln u \le u - 1$ with equality if and only if $u = 1$. Let $S = \{i : p_i > 0\}$ denote the positive support of $\mathbf{p}$. If any $i\in S$ has $q_i = 0$, the divergence is $+\infty$ trivially; otherwise $q_i > 0$ on $S$, and setting $u_i = q_i / p_i$ gives:

$$
-D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q})
= \sum_{i \in S} p_i \ln\!\left(\frac{q_i}{p_i}\right)
\le \sum_{i \in S} p_i \left(\frac{q_i}{p_i} - 1\right)
= \sum_{i \in S} q_i - 1 \le 0
$$

where $p_i, q_i$ are the entries of the two distributions on support $S$. Multiplying both sides by $-1$ reverses the inequality to $D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q}) \ge 0$, with equality if and only if $\mathbf{p} = \mathbf{q}$.

</details>

![Figure 169 [Teaching SVG]: End-to-end probability chain from cosine scoring to stable Softmax and asymmetric KL divergence](../figures_en/svg/svg_ch00_softmax_kl.svg)

*Figure 169 Reading Guide: What to look for—left shows unit-circle cosine angle, center compares low- and high-temperature probability bars, and right contrasts forward-KL vs. reverse-KL fits to a bimodal target; Axes—left plots normalized 2D feature coordinates, center plots probability vs. class, right plots probability density vs. continuous acoustic/prosodic feature; Claim verified—links Eqs. `(0-4)`, `(0-5)`, and `(0-6)` into one pipeline and shows visually why pure SFT (forward KL) blurs across a bimodal valley whereas reverse-KL-constrained RL locks onto one crisp peak.*

> **Failure Boundary**: Coding `p * log(p / q)` directly causes `NaN` gradients whenever any $q_i$ underflows to `0`; always work in log-probability space via `log_softmax` using `p * (log_p - log_q)` or `F.kl_div`. Moreover, fitting multimodal speech prosody with unimodal forward KL forces mass into low-density valleys between valid modes, causing muffled or blurred speech.

---

<a name="sec-0-2"></a>

## 0.2 Gate 1B: Time–Frequency Analysis, Causal Conv RF, Attention & 1D RoPE

Language models cannot directly swallow $16{,}000\text{–}24{,}000$ raw waveform samples per second: quadratic attention memory explodes, and a single voltage sample carries almost no standalone semantics. Gate 1B builds five pillars in order: **STFT and window reconstruction → Mel matrix projection → 1D causal downsampling convolutions and receptive fields → causal attention and the GQA memory ledger → 1D RoPE relative rotation**.

<a name="sec-0-2-1"></a>

### 0.2.1 Complex Phasors, 4-Point DFT Trace, Uncertainty & Hann NOLA/COLA

Measuring a pure sine wave with a single cosine probe fails completely: positive and negative halves cancel over a full period, giving zero inner product. Shift the wave by a quarter cycle and a single-probe detector goes totally blind. The Discrete Fourier Transform (DFT) uses Euler's formula $e^{-\mathrm{j}\theta} = \cos\theta - \mathrm{j}\sin\theta$ to deploy two $90^\circ$-orthogonal probes at once—cosine (real) and negative sine (imaginary). No matter how far the wave shifts in time, the squared magnitude stays invariant while the complex phase angle records the exact shift.

Start with a minimal **4-point single-frame DFT**: for $N_{\mathrm{fft}}=4$, the unit twiddle factor is $W_4 = e^{-\mathrm{j}\pi/2} = -\mathrm{j}$ (whose powers cycle $1, -\mathrm{j}, -1, \mathrm{j}$), so bin $k$ is simply the dot product of the 4 samples with the $k$-th complex ruler in the table below. Because speech pitch and timbre change every fraction of a second, we multiply each slice by a smooth window $w[m]$ of length $N_{\mathrm{win}}$ and slide it forward in steps of $H$ samples (zero-padding on the right whenever $N_{\mathrm{fft}} > N_{\mathrm{win}}$) to obtain the **Short-Time Fourier Transform (STFT)**. Matching `torch.stft`, `librosa`, Chapter 2, and Appendix A, we standardize on axis order `(F, L)` and write $X[k, \ell]$:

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

| Symbol | Role | Plain-English Meaning | Shape, Units & Valid Range |
|---|---|---|---|
| $x[n]$ | Input | Raw discrete time-domain waveform | 1D real sequence, $n \in \mathbb{Z}_{\ge 0}$ |
| $w[m]$ | Control | Analysis window of length $N_{\mathrm{win}}$ (typically periodic Hann) | Real sequence, $0 \le m < N_{\mathrm{win}}$, smoothly tapers to zero |
| $m$ | State | Local sample summation index inside the current analysis window | Non-negative integer, $m \in \{0, 1, \dots, N_{\mathrm{win}} - 1\}$ |
| $H, N_{\mathrm{win}}, N_{\mathrm{fft}}$ | Control | Hop length, true window length, and FFT grid size | Positive integers, $N_{\mathrm{fft}} \ge N_{\mathrm{win}}$; one-sided bins $F = N_{\mathrm{fft}}/2 + 1$ (`+1` keeps both $0\ \mathrm{Hz}$ DC and $f_s/2$) |
| $k, \ell$ | State | Frequency bin index $k$ and STFT time frame index $\ell$ | Non-negative integers; physical freq $k f_s / N_{\mathrm{fft}}$, frame rate $f_s / H$ |
| $L$ | Output / Target | Total number of STFT time frames across the utterance | Positive integer; unpadded $L = \lfloor (N - N_{\mathrm{fft}}) / H \rfloor + 1$ ($N$ total samples, following `torch.stft(..., center=False)` framing with slot length $N_{\mathrm{fft}}$) |
| $\mathrm{j}$ | State | Imaginary unit $\sqrt{-1}$, typeset upright to avoid index clashes | Constant, $\mathrm{j}^2 = -1$ |
| $X[k, \ell]$ | Output / Target | Complex spectrum at frame $\ell$ and bin $k$ (magnitude + phase) | Complex matrix $\mathbb{C}^{F \times L}$; real signals obey $X[N_{\mathrm{fft}}-k,\ell]=X^*[k,\ell]$ (`*` flips the imaginary sign) |

> **30-Second Worked Calculation**:
>
> - **(1) 4-Point DFT Ruler Table** (rectangular window $w[m]\equiv 1$, comparing cosine-phase $x = [1, 0, -1, 0]^\top$ and quarter-shifted sine-phase $x_{\mathrm{shift}} = [0, 1, 0, -1]^\top$):

| Bin $k$ | 4-point DFT ruler $W_4^{km}$ | Dot product with $x=[1,0,-1,0]^\top$ | Dot product with $x_{\mathrm{shift}}=[0,1,0,-1]^\top$ |
|---|---|---|---|
| $k = 0$ | $[1,\ 1,\ 1,\ 1]$ | $1 + 0 - 1 + 0 = 0$ | $0 + 1 + 0 - 1 = 0$ |
| $k = 1$ | $[1,\ -\mathrm{j},\ -1,\ \mathrm{j}]$ | $1 + 0 + 1 + 0 = \mathbf{2}$ | $0 - \mathrm{j} + 0 - \mathrm{j} = \mathbf{-2\mathrm{j}}$ |
| $k = 2$ | $[1,\ -1,\ 1,\ -1]$ | $1 + 0 - 1 + 0 = 0$ | $0 - 1 + 0 + 1 = 0$ |
| $k = 3$ | $[1,\ \mathrm{j},\ -1,\ -\mathrm{j}]$ | $1 + 0 + 1 + 0 = 2$ | $0 + \mathrm{j} + 0 + \mathrm{j} = +2\mathrm{j}$ |

Three laws jump out from the table: peak magnitude $\lvert X[1] \rvert = \lvert X_{\mathrm{shift}}[1] \rvert = 2$ (time shift leaves magnitude intact), phase rotates from $0$ to $-\pi/2$ (phase encodes shift), and $X[3] = X^*[1]$ (real signals only need $F = N_{\mathrm{fft}}/2 + 1$ one-sided bins, e.g. $257$ bins for $N_{\mathrm{fft}}=512$).

> - **(2) 10-Second Speech Frame Count**: For $N$ samples under `torch.stft(..., center=False)` framing with slot length $N_{\mathrm{fft}}$, the unpadded frame count is $L = \lfloor(N - N_{\mathrm{fft}})/H\rfloor + 1$. On `10 s` of `16 kHz` speech ($N=160{,}000$) with $N_{\mathrm{win}}=400, N_{\mathrm{fft}}=512, H=160$:
>   - `center=False` (no end padding): $L = \lfloor(160000 - 512)/160\rfloor + 1 = \mathbf{997}$ frames, shape `[257, 997]`;
>   - `center=True` (padding $N_{\mathrm{fft}}/2 = 256$ on each end, total $160{,}512$): $L = \lfloor(160512 - 512)/160\rfloor + 1 = \mathbf{1001}$ frames, shape `[257, 1001]`.

Window length $N_{\mathrm{win}}$ is rigidly bounded by the **Gabor time–frequency uncertainty principle** $\Delta t \cdot \Delta f \ge 1 / (4\pi)$, where $\Delta t$ and $\Delta f$ are the energy standard deviations of the window in time and frequency. Shrinking the window to $5\ \mathrm{ms}$ ($N_{\mathrm{win}}=80, H=40$, $400\ \mathrm{Hz}$ frame rate) pinpoints `/p/, /t/, /k/` transients, but smears frequency main lobes across $200\ \mathrm{Hz}$, blurring male pitch harmonics together. Stretching to $64\ \mathrm{ms}$ ($N_{\mathrm{win}}=1024, H=256$, $62.5\ \mathrm{Hz}$) resolves harmonics down to $15.6\ \mathrm{Hz}$, yet blurs fast transitions. The standard $25\ \mathrm{ms}$ window ($N_{\mathrm{win}}=400, H=160$, $100\ \mathrm{Hz}$ frame rate, minimum distinguishable frequency spacing or Rayleigh resolution $40\ \mathrm{Hz}$) is the classic ASR compromise, while neural vocoders combine short, medium, and long windows in a multi-resolution STFT loss.

Chopping a waveform abruptly with a rectangular window creates sharp cliffs at both ends, splashing energy into neighboring false frequencies (known as **spectral leakage**). Switching to a smoothly tapered periodic Hann window drops the strongest false sidelobe from $-13.3\ \mathrm{dB}$ down to $-31.5\ \mathrm{dB}$ (single-frame mean squared energy $\frac{1}{N_{\mathrm{win}}}\sum w^2 = 3/8 = 0.3750$; Hamming reaches $-42.7\ \mathrm{dB}$, Blackman $-58.1\ \mathrm{dB}$). Note that zero-padding $N_{\mathrm{fft}} > N_{\mathrm{win}}$ only interpolates a denser frequency grid without improving true physical resolution.

![Figure 89: Gabor time-frequency uncertainty across short, standard, and long windows motivating multi-resolution STFT](../figures_en/fig89_concept_stft_uncertainty.png)

*Figure 89 Reading Guide: What to look for—three panels compare the time–frequency tiles carved by short ($5\ \mathrm{ms}$), standard ($25\ \mathrm{ms}$), and long ($64\ \mathrm{ms}$) windows; Axes—horizontal shows time resolution and vertical shows frequency resolution, with single-tile area locked by the uncertainty floor; Claim verified—no single window resolves both sharp transients and tight harmonics simultaneously, explaining why ASR favors $25\ \mathrm{ms}$ while vocoders require multi-resolution STFT losses.*

To invert an STFT back to a waveform (`torch.istft` or Griffin–Lim), why multiply by $w[m]$ a **second time** during synthesis (forming $w^2[m]$) and overlap-add (**Weighted Overlap-Add, WOLA**), instead of simply dividing out the analysis window $w[m]$? First, a Hann window hits `0` at its endpoints, so direct division would explode by dividing by zero. Second, when a neural network edits a spectrogram, adjacent reconstructed frames no longer match seamlessly; multiplying by the window again fades each frame smoothly in and out to prevent audible clicks. The sliding overlap pattern looks like this (each 8-slot frame represents $N_{\mathrm{win}}$, so every 2 slots equal $N_{\mathrm{win}}/4$):

```text
50% overlap (H = N_win/2, shift 4 slots; 2 frames overlap, W_2 ripples):
  Frame 0  [========]
  Frame 1      [========]
  Frame 2          [========]
  Frame 3              [========]
75% overlap (H = N_win/4, shift 2 slots; 4 frames overlap, W_2 = 1.5):
  Frame 0  [========]
  Frame 1    [========]
  Frame 2      [========]
  Frame 3        [========]
```

Lossless waveform recovery therefore hinges on the **squared-window sum envelope** $W_2[n]$:

$$
W_2[n] = \sum_{\ell} w^2[n - \ell H]
\begin{cases}
> 0, & \mathrm{NOLA} \\
= C\ (C > 0), & \mathrm{COLA}
\end{cases}
\tag{0-8}
$$

| Symbol | Role | Plain-English Meaning | Shape, Units & Valid Range |
|---|---|---|---|
| $w[\cdot]$ | Input | Periodic analysis/synthesis window sampled uniformly | Real sequence, $w[m] = \frac{1}{2}(1 - \cos(2\pi m / N_{\mathrm{win}}))$ |
| $n, \ell, H$ | State | Time sample index $n$, frame index $\ell$, and hop length $H$ | Integers; overlap fraction equals $1 - H / N_{\mathrm{win}}$ |
| $W_2[n]$ | Output / Target | Sum of squared window weights across all frames covering sample $n$ | Non-negative sequence; $W_2[n] > 0$ (NOLA) enables exact division |
| $C$ | Output / Target | Time-invariant positive flat constant (COLA) | Positive scalar; periodic Hann at 75% overlap equals exactly $1.5$ |

> **30-Second Worked Calculation**: Expand the squared periodic Hann window as $w^2[m] = \frac{3}{8} - \frac{1}{2}\cos\phi_m + \frac{1}{8}\cos(2\phi_m)$ with $\phi_m = 2\pi m / N_{\mathrm{win}}$. (1) At 50% overlap ($H = N_{\mathrm{win}}/2$, 2 overlapping frames), the fundamental cosines sit $\pi$ apart and cancel, but the double-frequency cosines sit $2\pi$ apart and add constructively, yielding $W_2^{(50\%)}[n] = 0.75 + 0.25\cos(4\pi n / N_{\mathrm{win}}) \in [0.5, 1.0]$. Despite rippling, it stays $\ge 0.5 > 0$, satisfying **NOLA** (exact recovery after pointwise division by $W_2[n]$). (2) At 75% overlap ($H = N_{\mathrm{win}}/4$, 4 overlapping frames), all four-phase cosine sums cancel identically, leaving $W_2^{(75\%)}[n] = 4 \times 3/8 = 1.5$—strict division-free **COLA**.

<details data-pdf-mode="open-compact">
<summary>Derivation Proof: Periodic Hann 50% NOLA & 75% Constant COLA (W₂[n] = 1.5) Trigonometric Proof</summary>

Let $w_{\mathrm{Hann}}[m] = \frac{1}{2}(1 - \cos\phi_m)$ be the periodic Hann window with $\phi_m = \frac{2\pi m}{N_{\mathrm{win}}}$. Using $\cos^2\phi = \frac{1 + \cos(2\phi)}{2}$ expands the squared window to:

$$
\begin{aligned}
w_{\mathrm{Hann}}^2[m]
&= \frac{1}{4}\!\left(1 - 2\cos\phi_m
   + \frac{1 + \cos(2\phi_m)}{2}\right) \\
&= \frac{3}{8} - \frac{1}{2}\cos\phi_m
   + \frac{1}{8}\cos(2\phi_m)
\end{aligned}
$$

where $m \in \{0, \dots, N_{\mathrm{win}}-1\}$ is the within-frame index.

- **50% overlap ($H = N_{\mathrm{win}}/2$)**: Two active frames carry phases $\phi$ and $\phi + \pi$, summing to:

$$
\begin{aligned}
W_2^{(50\%)}[n]
&= \frac{3}{4} - \frac{1}{2}(\cos\phi - \cos\phi)
   + \frac{1}{8}(\cos 2\phi + \cos 2\phi) \\
&= \frac{3}{4} + \frac{1}{4}
   \cos\!\left(\frac{4\pi n}{N_{\mathrm{win}}}\right)
   \in [0.5, 1.0]
\end{aligned}
$$

where $n$ is the global sample index.

- **75% overlap ($H = N_{\mathrm{win}}/4$)**: Four active frames carry phases $\phi + r\pi/2\ (r=0,1,2,3)$. Both fundamental and second-harmonic sums vanish identically—$\sum_{r=0}^3 \cos(\phi + r\pi/2) = 0$ and $\sum_{r=0}^3 \cos(2\phi + r\pi) = 0$—giving $W_2^{(75\%)}[n] = 4 \times \frac{3}{8} = 1.5$. The same expansion gives the exact single-frame window energy $\sum_{m=0}^{N_{\mathrm{win}}-1} w_{\mathrm{Hann}}^2[m] = \frac{3}{8}N_{\mathrm{win}}$ (exactly $96.0$ when $N_{\mathrm{win}}=256$).

</details>

> **Failure Boundary**: Always enable `periodic=True` (denominator $N_{\mathrm{win}}$) for Hann windows; using a symmetric window `sym=True` (denominator $N_{\mathrm{win}}-1$) causes $W_2[n]$ at $N_{\mathrm{win}}=256$ and 75% overlap to drift across $[1.4939, 1.4944]$. Setting zero overlap ($H = N_{\mathrm{win}}$) is fatal: because $w[0]=0$, every frame seam has $W_2[\ell N_{\mathrm{win}}]=0$, permanently erasing the waveform sample at each seam.

<a name="sec-0-2-2"></a>

### 0.2.2 Mel Filterbank Matrix Projection, Log Compression & Double Irreversibility

The human cochlea perceives both frequency and loudness nonlinearly. Stepping from $100\ \mathrm{Hz}$ to $200\ \mathrm{Hz}$ spans a full musical octave, whereas the same $100\ \mathrm{Hz}$ step from $4000\ \mathrm{Hz}$ to $4100\ \mathrm{Hz}$ is barely perceptible. Similarly, vowels carry tens of thousands of times more power than unvoiced fricatives, so feeding raw power into a network lets loud vowels dominate every gradient. A **log-Mel spectrogram** first maps physical Hz onto the perceptual Mel scale (where `700` sets the corner frequency transitioning from roughly linear to logarithmic spacing, and `2595` calibrates the scale so $1000\ \mathrm{Hz} \approx 1000\ \mathrm{Mel}$). Next, a fixed triangular bandpass matrix $\mathbf{W}_{\mathrm{mel}}$—narrow at low frequencies, wide at high frequencies—compresses $F$ linear power bins (computed as $\lvert X[k,\ell]\rvert^2 = \mathrm{Re}^2 + \mathrm{Im}^2$) into $B_{\mathrm{mel}}$ Mel bands (e.g., 40, 80, or 128), and taking the natural log packs a `10,000×` dynamic range into roughly `9.21` log units (turning any global gain factor $a$ into an additive constant $+2\ln a$ that normalization removes):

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

| Symbol | Role | Plain-English Meaning | Shape, Units & Valid Range |
|---|---|---|---|
| $f$ | Input | Linear physical frequency in $\mathrm{Hz}$ | Non-negative scalar, $f \in [0, f_s / 2]$ |
| $m_{\mathrm{mel}}(f)$ | State | Perceptual Mel frequency under the HTK curve | Non-negative scalar, units `Mel` ($1000\ \mathrm{Hz} \approx 999.99\ \mathrm{Mel}$) |
| $\lvert \mathbf{X}[\cdot, \ell] \rvert^2$ | Input | One-sided linear power spectrum column at frame $\ell$ (phase discarded) | Non-negative vector $\mathbb{R}_{\ge 0}^{F}$, $F = N_{\mathrm{fft}}/2 + 1$ |
| $\mathbf{W}_{\mathrm{mel}}$ | Control | Fixed triangular Mel filterbank projection matrix (zero learnable weights) | Non-negative matrix $\mathbb{R}_{\ge 0}^{B_{\mathrm{mel}} \times F}$, $B_{\mathrm{mel}} < F$ (rank-reducing) |
| $B_{\mathrm{mel}}$ | Control | Number of target Mel frequency channels | Positive integer; commonly $40, 80,$ or $128$ |
| $L$ | State | Total number of time frames (identical to STFT; projection preserves rate) | Positive integer; frame rate $f_s / H$ |
| $\varepsilon$ | Control | Floor clamp preventing $\ln(0)$ and exploding gradients on silence | Tiny positive constant, typically $10^{-5}$ ($\approx -100\ \mathrm{dB}$) |
| $\mathbf{M}_{\mathrm{mel}}[\ell]$ | Output / Target | Log-Mel feature column vector at frame $\ell$ | Real vector $\mathbb{R}^{B_{\mathrm{mel}}}$, stacked into shape `(B_mel, L)` |

> **30-Second Worked Calculation**: First check HTK warping strength: $100\to 200\ \mathrm{Hz}$ jumps from $150.49$ to $283.23\ \mathrm{Mel}$ (a span of $132.74\ \mathrm{Mel}$), whereas $4000\to 4100\ \mathrm{Hz}$ moves only from $2146.06$ to $2169.79\ \mathrm{Mel}$ (a span of $23.73\ \mathrm{Mel}$—over $5.5\times$ narrower). Next trace a $2\times 5$ projection at $f_s = 8\ \mathrm{kHz}, N_{\mathrm{fft}} = 8$ (5 one-sided bins at $0, 1, 2, 3, 4\ \mathrm{kHz}$) with $\mathbf{W}_{\mathrm{mel}} = \begin{bmatrix} 0 & 1 & 0 & 0 & 0 \\ 0 & 0 & 1 & 0.5 & 0 \end{bmatrix}$. From complex spectrum $\mathbf{X} = [0, 2\mathrm{j}, 1+3\mathrm{j}, \sqrt{6}, -\sqrt{2}]^\top$, computing $\mathrm{Re}^2 + \mathrm{Im}^2$ gives $\mathbf{p} = [0, 4, 10, 6, 2]^\top$. Compare $\mathbf{p}$ side by side against a tampered spectrum $\mathbf{p}' = [0, 4, 7, 12, 99]^\top$ hiding a massive 99-power screech at $4\ \mathrm{kHz}$:
>
> - **Original power $\mathbf{p}$**: $\mathbf{e} = \mathbf{W}_{\mathrm{mel}}\mathbf{p} = [4,\ 10 + 0.5\times 6]^\top = [4,\ 13]^\top \;\Rightarrow\; \mathbf{M}_{\mathrm{mel}} \approx [1.3863,\ 2.5649]^\top$;
> - **Tampered power $\mathbf{p}'$**: $\mathbf{e}' = \mathbf{W}_{\mathrm{mel}}\mathbf{p}' = [4,\ 7 + 0.5\times 12]^\top = [4,\ 13]^\top \;\Rightarrow\; \mathbf{M}'_{\mathrm{mel}} \approx [1.3863,\ 2.5649]^\top$.
>
> Two totally different power spectra produce byte-for-byte identical Mel outputs!

The reason mirrors middle-school algebra: **2 equations cannot uniquely solve for 5 unknowns**. Once the wide matrix $\mathbf{W}_{\mathrm{mel}} \in \mathbb{R}^{B_{\mathrm{mel}} \times F}$ (e.g., Whisper-v3 maps $F=201$ to $B_{\mathrm{mel}}=128$, a $1.57\times$ reduction; Kaldi maps $257$ to $40/80$, a $6.43\times / 3.21\times$ reduction) compresses $F$ bins into $B_{\mathrm{mel}}$ bands, infinitely many distinct raw power spectra map to the exact same Mel vector (called null-space collapse in linear algebra). Combined with discarding all phase in the squared-magnitude step, log-Mel extraction is a **doubly irreversible one-way street**: reconstructing speech from Mel spectrograms requires neural vocoders such as HiFi-GAN or BigVGAN (Chapter 3) to hallucinate plausible phase and fine harmonics from data priors. Always remember too that **Mel filtering compresses only the frequency axis; the time frame rate stays strictly $f_s / H$** (so $H=160$ at $16\ \mathrm{kHz}$ remains $100\ \mathrm{Hz}$, giving $3{,}000$ frames per `30 s` clip).

![Figure 2: Periodic Hann NOLA vs. 75% COLA comparison, 40-band HTK Mel filterbank, and log-Mel spectrogram](../figures_en/fig02_ch00_stft_cola_mel.png)

*Figure 2 Reading Guide: What to look for—left compares 50%-overlap NOLA ripple against the flat 75%-overlap COLA line, center displays 40 densely-packed-low / wide-high triangular Mel filters, and right shows the resulting log-Mel spectrogram; Axes—left plots $W_2[n]$ vs. sample index, center plots filter weight vs. frequency ($\mathrm{Hz}$), right plots Mel channel vs. time frame $\ell$; Claim verified—bridges Eq. `(0-8)`'s reconstruction criterion with Eq. `(0-9)`'s frequency compression, illustrating how Mel spectrograms save dimensions while preserving vocal-tract formant contours.*

> **Failure Boundary**: Computing $\ln(0)$ on digital silence immediately emits $-\infty$ and `NaN`. Setting the clamp floor $\varepsilon$ too small (such as $10^{-12}$) produces an explosive log derivative $1/\varepsilon = 10^{12}$ whenever audio hits the floor; use a safe floor like $\varepsilon = 10^{-5}$ with `clamp(min=eps)` so gradients vanish cleanly inside the clamped zone.

<a name="sec-0-2-3"></a>

### 0.2.3 1D Causal Dilated Conv Receptive Fields, Leakage & Mimi SEANet Ledger

Compressing $16{,}000\text{–}24{,}000\ \mathrm{Hz}$ waveforms or $100\ \mathrm{Hz}$ Mel frames down to $12.5\text{–}50\ \mathrm{Hz}$ while giving each token tens or hundreds of milliseconds of history relies on **1D convolution**. A 1D convolution slides a small weighted ruler of width $k_l$ from left to right across time, multiplying each covered sample by its weight and summing them into one output. Three knobs govern its behavior: **kernel width $k_l$** (number of taps), **stride $s_l$** (how many slots the ruler hops rightward after each output), and **dilation $d_l$** (inserting $d_l - 1$ gaps between taps to widen span without adding parameters):

```text
Input:       x0   x1   x2   x3   x4   x5   x6
k=3,s=1,d=1: [w0   w1   w2]  -> next step hops 1 right to [x1, x2, x3]
k=3,s=2,d=1: [w0   w1   w2]  -> next step hops 2 right to [x2, x3, x4] (halves rate)
k=3,s=1,d=2: [w0   .    w1   .    w2]  (3 weights span 5 input slots)
```

In live streaming dialogue, future audio has not arrived yet, so every output may look only into the past. For $k=3, d=1$, aligning the kernel's right tip with $x_0$ at $t=0$ leaves its two left taps hanging at indices $-1$ and $-2$. Padding $(k_l - 1)d_l = 2$ zeros strictly on the **left** (and `0` on the right) enforces strict causality, computed as $y[t] = \sum_{j=0}^{k_l - 1} w[j]\, x[t s_l - j d_l]$ with zero for negative indices. First write the left-padding count and cumulative stride update:

$$
p_l^{\mathrm{left}} = (k_l - 1) d_l, \qquad S_l = S_{l-1} s_l \qquad (S_0 = 1)
$$

where $p_l^{\mathrm{left}}$ is the left-only zero padding needed at layer $l$ and $S_l$ is the cumulative downsampling stride through layer $l$.

Now for the crucial question: **why does layer $l$'s receptive-field growth multiply the incoming stride $S_{l-1}$ rather than its own stride $s_l$ or $S_l$?** Because two neighboring slots on layer $l$'s input grid already lie $S_{l-1}$ raw audio samples apart at the bottom waveform. Spanning $(k_l - 1)d_l$ gaps on that input grid therefore adds $(k_l - 1)d_l S_{l-1}$ raw samples to the current output's view. Layer $l$'s own stride $s_l$ only dictates how far the *next* output hops rightward—it does not change how wide the current output sees, and only takes effect once the *next* layer combines those spaced-out outputs:

$$
R_l = R_{l-1} + (k_l - 1) d_l S_{l-1} \qquad (R_0 = 1)
\tag{0-10}
$$

| Symbol | Role | Plain-English Meaning | Shape, Units & Valid Range |
|---|---|---|---|
| $l, L_{\mathrm{lyr}}$ | State | Current convolutional layer index and total layer count | Positive integers, $l \in \{1, \dots, L_{\mathrm{lyr}}\}$ (distinct from STFT frame $\ell$) |
| $k_l, s_l, d_l$ | Control | Layer-$l$ kernel width, downsampling stride, and dilation rate | Positive integers, $k_l, s_l, d_l \ge 1$ |
| $p_l^{\mathrm{left}}$ | Control | Left-only zero-padding needed for strict causality (right is always `0`) | Non-negative integer; equals the streaming ring-buffer length |
| $S_{l-1}, S_l$ | State | Cumulative downsampling stride entering and exiting layer $l$ | Positive integers; output frame rate equals $f_s / S_l$ |
| $R_{l-1}, R_l$ | Output / Target | Number of raw input waveform samples covered by one output step | Positive integers; physical history span $\tau_{\mathrm{hist}} = R_l / f_s$ |

> **30-Second Worked Calculation**:
>
> - **(1) 3-Layer Dilated Stack ($k=3, s=1, d=[1,2,4]$)**: Since every stride is $1$, $S_l \equiv 1$, and the receptive field grows as $R_1 = 1 + 2\times 1 = 3$, $R_2 = 3 + 2\times 2 = 7$, and $R_3 = 7 + 2\times 4 = 15$ samples. Symmetric `padding="same"` spans $[t_0-7, t_0+7]$ (peeking $+7$ samples into the future), whereas causal left padding $p^{\mathrm{left}}=[2,4,8]$ spans $[t_0-14, t_0]$—the same 15-sample window with zero future leakage.
> - **(2) wav2vec 2.0 7-Layer Front-End ($16\ \mathrm{kHz}, d_l=1$)**: Stepping `(k, s)` stages `(10,5)`, four `(3,2)`, and two `(2,2)` from $(S_0, R_0) = (1, 1)$ through Eq. `(0-10)` yields:

| Layer $l$ | $(k_l, s_l)$ | Incoming stride $S_{l-1}$ | RF increment $(k_l-1)S_{l-1}$ | Cumulative RF $R_l$ | Outgoing stride $S_l$ |
|---|---|---|---|---|---|
| $1$ | $(10, 5)$ | $1$ | $9 \times 1 = 9$ | $1 + 9 = 10$ | $5$ |
| $2$ | $(3, 2)$ | $5$ | $2 \times 5 = 10$ | $10 + 10 = 20$ | $10$ |
| $3$ | $(3, 2)$ | $10$ | $2 \times 10 = 20$ | $20 + 20 = 40$ | $20$ |
| $4$ | $(3, 2)$ | $20$ | $2 \times 20 = 40$ | $40 + 40 = 80$ | $40$ |
| $5$ | $(3, 2)$ | $40$ | $2 \times 40 = 80$ | $80 + 80 = 160$ | $80$ |
| $6$ | $(2, 2)$ | $80$ | $1 \times 80 = 80$ | $160 + 80 = 240$ | $160$ |
| $7$ | $(2, 2)$ | $160$ | $1 \times 160 = 160$ | $240 + 160 = \mathbf{400}$ | $\mathbf{320}$ |

The final $R_7 = 400$ samples equals exactly **$25.0\ \mathrm{ms}$** (matching a classic Mel window) at a frame rate of $16000 / 320 = \mathbf{50.0\ \mathrm{Hz}}$.

![Figure 145: 3-layer dilated 1D conv receptive field comparing symmetric Same future leakage vs. strict causal left padding](../figures_en/fig145_concept_conv1d_causal_padding.png)

*Figure 145 Reading Guide: What to look for—left highlights the red future-peeking cone under symmetric padding, while right shows a strictly historical blue dependency tree; Axes—horizontal is sample time index and vertical ascends across conv layers $l = 1, 2, 3$; Claim verified—for the exact same parameter budget and 15-sample span, symmetric `same` padding leaks $+7$ future samples (causing streaming chunk clicks), whereas left-only padding from Eq. `(0-10)` achieves zero future leakage.*

Applying Eq. `(0-10)` to the production full-duplex codec **Mimi `24 kHz` SEANet** (10 pre-attention causal conv layers + 8 causal Transformer layers + an 11th `(4,2,1)` bottleneck downsampler) reveals a striking architectural rule. The first 9 layers multiply the stride up to $S_9 = 4\times 5\times 6\times 8 = 960$ ($25.0\ \mathrm{Hz}$, RF $2{,}360$ samples). Then the seemingly modest 10th tail conv `(k=3, s=1)` adds $\Delta R_{10} = (3-1)\times 1\times 960 = 1{,}920$ samples ($80.0\ \mathrm{ms}$) in a single stroke, stretching the pure-conv history to **$4{,}280$ samples ($178.33\ \mathrm{ms}$)**! After the 11th layer, total stride reaches $S_{\mathrm{tot}} = 1{,}920$ (frame rate **$12.5\ \mathrm{Hz}$**).

![Figure 3: Multi-stage conv receptive field and stride scaling curves across seven major audio front-ends](../figures_en/fig03_ch00_conv_rf_scaling.png)

*Figure 3 Reading Guide: What to look for—exponential growth curves of cumulative stride and physical receptive field across layers for seven audio front-ends; Axes—horizontal is layer depth, vertical is equivalent samples and millisecond span (always convert to milliseconds when comparing different sampling rates); Claim verified—placing a small-kernel conv at a deep high-stride layer expands historical context far more forcefully than stacking wide kernels at the raw waveform input.*

Let us clear up the number-one conceptual bug in streaming audio engineering: **historical receptive field width is NOT algorithmic streaming latency**. In a strictly causal conv stack, the entire receptive field points into the past—each layer keeps only a tiny ring buffer of length $p_l^{\mathrm{left}}$ (e.g., `6` raw samples at layer 1, and just `2` frames at layer 10, each covering 40 ms of history). Looking $178.33\ \mathrm{ms}$ backward adds zero milliseconds of future wait. The true minimum framing delay forced by waiting to collect one output step is set solely by cumulative stride: $\tau_{\mathrm{alg}} = S_{\mathrm{tot}} / f_s = 1{,}920 / 24{,}000 = \mathbf{80.0\ \mathrm{ms}}$.

<details>
<summary>Further Reading: Mimi 24 kHz SEANet 11-Stage Causal Conv Receptive Field Table & Four Front-End Comparison</summary>

| Layer & Module | $(k_l, s_l, d_l)$ | Left Pad $p_l^{\mathrm{left}}$ | Stride $S_{l-1}\to S_l$ (Rate) | $\Delta R_l$ | Cumulative RF $R_l$ (Duration) |
|---|---|---|---|---|---|
| $1$ · Stem Conv | $(7, 1, 1)$ | $6$ | $1 \to 1$ ($24{,}000.0\ \mathrm{Hz}$) | $6$ | $7$ ($0.29\ \mathrm{ms}$) |
| $2$ · ResBlock-1 | $(3, 1, 1)$ | $2$ | $1 \to 1$ ($24{,}000.0\ \mathrm{Hz}$) | $2$ | $9$ ($0.38\ \mathrm{ms}$) |
| $3$ · Downsample-1 | $(8, 4, 1)$ | $7$ | $1 \to 4$ ($6{,}000.0\ \mathrm{Hz}$) | $7$ | $16$ ($0.67\ \mathrm{ms}$) |
| $4$ · ResBlock-2 | $(3, 1, 1)$ | $2$ | $4 \to 4$ ($6{,}000.0\ \mathrm{Hz}$) | $8$ | $24$ ($1.00\ \mathrm{ms}$) |
| $5$ · Downsample-2 | $(10, 5, 1)$ | $9$ | $4 \to 20$ ($1{,}200.0\ \mathrm{Hz}$) | $36$ | $60$ ($2.50\ \mathrm{ms}$) |
| $6$ · ResBlock-3 | $(3, 1, 1)$ | $2$ | $20 \to 20$ ($1{,}200.0\ \mathrm{Hz}$) | $40$ | $100$ ($4.17\ \mathrm{ms}$) |
| $7$ · Downsample-3 | $(12, 6, 1)$ | $11$ | $20 \to 120$ ($200.0\ \mathrm{Hz}$) | $220$ | $320$ ($13.33\ \mathrm{ms}$) |
| $8$ · ResBlock-4 | $(3, 1, 1)$ | $2$ | $120 \to 120$ ($200.0\ \mathrm{Hz}$) | $240$ | $560$ ($23.33\ \mathrm{ms}$) |
| $9$ · Downsample-4 | $(16, 8, 1)$ | $15$ | $120 \to 960$ ($25.0\ \mathrm{Hz}$) | $1{,}800$ | $2{,}360$ ($98.33\ \mathrm{ms}$) |
| $10$ · Latent Tail | $(3, 1, 1)$ | $2$ | $960 \to 960$ (**$25.0\ \mathrm{Hz}$**) | $1{,}920$ | **4,280** (**178.33 ms**) |
| $11$ · Post-Attn Down\* | $(4, 2, 1)$ | $3$ | $960 \to 1{,}920$ (**$12.5\ \mathrm{Hz}$**) | $2{,}880$ | **7,160**\* (**298.33 ms**\*) |

\*Note: Row 11 reports the pure-conv skeleton lower bound; real Mimi inserts an 8-layer causal Transformer between layers 10 and 11, extending effective historical context to several seconds.

| Front-End Design | $f_s$ | Output Rate (Stride $S$) | Local Span | Min Framing Delay | Representative Systems |
|---|---|---|---|---|---|
| Periodic Hann STFT (75% overlap) | $16\ \mathrm{kHz}$ | $100\text{–}200\ \mathrm{Hz}$ | $25\ \mathrm{ms}$ | $H/f_s$ ($5\text{–}10\ \mathrm{ms}$) | Speech enhancement, ISTFT vocoders |
| Log-Mel spectrogram (80 / 128 ch) | $16\ \mathrm{kHz}$ | $100\ \mathrm{Hz}$ ($H=160$) | $25\ \mathrm{ms}$ | $10.0\ \mathrm{ms}$ (+ half-window) | Whisper, Qwen-Audio front-ends |
| wav2vec 2.0 7-layer CNN | $16\ \mathrm{kHz}$ | $50\ \mathrm{Hz}$ ($S=320$) | $25.0\ \mathrm{ms}$ | Non-causal (full utterance) | wav2vec 2.0, HuBERT |
| Mimi SEANet (10+1 stages) | $24\ \mathrm{kHz}$ | $12.5\ \mathrm{Hz}$ ($S=1{,}920$) | $178.33\ \mathrm{ms}$ pure conv | $80.0\ \mathrm{ms}$ | Moshi, real-time full-duplex codecs |

</details>

> **Failure Boundary**: The most common hand-calculation mistake is multiplying $(k_l-1)d_l$ by the layer's output stride $S_l$ instead of its input stride $S_{l-1}$. Equally damaging, training with symmetric `padding="same"` for convenience and then zero-padding missing future frames at streaming deployment produces persistent chunk-boundary clicks and clipped word onsets.

<a name="sec-0-2-4"></a>

### 0.2.4 Scaled Dot-Product Attention, Causal Mask, KV Cache & GQA Memory Ledger

Once audio is downsampled to $12.5\text{–}50$ tokens per second, the backbone links distant frames via **scaled dot-product attention**. First, the input feature matrix $\mathbf{X} \in \mathbb{R}^{T\times d_{\mathrm{model}}}$ is multiplied by three learnable weight matrices to create three roles, much like searching a recorded meeting archive: the **query $\mathbf{Q}$** asks a question at the current step ("which earlier proposal was just referenced?"), the **key $\mathbf{K}$** serves as the folder-tab label on each past record, and the **value $\mathbf{V}$** holds the acoustic and semantic payload stored inside:

$$
\mathbf{Q} = \mathbf{X}\mathbf{W}_Q, \qquad
\mathbf{K} = \mathbf{X}\mathbf{W}_K, \qquad
\mathbf{V} = \mathbf{X}\mathbf{W}_V
$$

where $\mathbf{W}_Q, \mathbf{W}_K \in \mathbb{R}^{d_{\mathrm{model}}\times d_k}$ and $\mathbf{W}_V \in \mathbb{R}^{d_{\mathrm{model}}\times d_v}$ are the learnable projection matrices for one head. Decoupling index matching from payload retrieval lets a query match pause prosody while fetching speaker intent from the value.

After computing match scores $\mathbf{Q}\mathbf{K}^\top$, two safeguards apply. First, we **divide by $\sqrt{d_k}$**: summing $d_k$ dimensions makes dot-product magnitudes grow by $\sqrt{d_k}$ ($11.31\times$ at $d_k = 128$), which would push Softmax into extreme near-0/near-1 saturation where gradients vanish. Second, we **add $-\infty$ to future positions before Softmax**: adding $-\infty$ rather than multiplying by `0` guarantees $e^{-\infty} = 0$, zeroing future weights while letting valid past weights automatically normalize to `1`:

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

| Symbol | Role | Plain-English Meaning | Shape, Units & Valid Range |
|---|---|---|---|
| $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ | Input | Single-head query, key, and value matrices projected from $\mathbf{X}$ | $\mathbf{Q},\mathbf{K}\in\mathbb{R}^{T\times d_k}$, $\mathbf{V}\in\mathbb{R}^{T\times d_v}$ (typically $d_k=d_v=d_h$) |
| $\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V$ | Control | Learnable linear projection weights mapping hidden states to Q/K/V | Weight matrices $\in\mathbb{R}^{d_{\mathrm{model}}\times d_k}$ ($\mathbf{W}_V$ outputs $d_v$) |
| $d_{\mathrm{model}}, H_q$ | Control | Model hidden width and number of query attention heads | Positive integers, $d_k = d_h = d_{\mathrm{model}} / H_q$ (e.g. $4096 / 32 = 128$) |
| $T, d_k$ | Control | Sequence token length and per-head dimension (same $d_h$ as Fig. 90 / Ch. 1) | Positive integers (typically $d_k = d_h = 128$) |
| $\mathbf{M}^{\mathrm{causal}}$ | Control | Causal mask: zeros on/below diagonal, $-\infty$ strictly above | Matrix $\mathbb{R}^{T\times T}$, query step $t$, past key step $s$ |
| $\mathbf{A}$ | State | Row-wise stable-Softmax attention weight matrix | Matrix $[0,1]^{T\times T}$, every row sums exactly to $1$ |
| $\operatorname{Attn}(\mathbf{Q},\mathbf{K},\mathbf{V})$ | Output / Target | Attention-weighted mixture of historical value vectors | Matrix $\mathbb{R}^{T\times d_h}$; row $t$ depends only on $s \le t$ |

> **30-Second Worked Calculation (5-Step Asymmetric $2\times 2$ Causal Attention Trace)**: Set $T=2, d_h=2$ with $\mathbf{Q}=\begin{bmatrix}1&0\\1&1\end{bmatrix}$, $\mathbf{K}=\begin{bmatrix}1&-1\\2&0\end{bmatrix}$, and $\mathbf{V}=\begin{bmatrix}2&4\\6&0\end{bmatrix}$.
>
> 1. **Raw dot products**: $\mathbf{S}=\mathbf{Q}\mathbf{K}^\top=\begin{bmatrix}1&2\\0&2\end{bmatrix}$;
> 2. **Divide by $\sqrt{2}$**: $\mathbf{S}/\sqrt{2} \approx \begin{bmatrix}0.7071&1.4142\\0&1.4142\end{bmatrix}$;
> 3. **Add causal mask before Softmax**: row 1 masks its future entry to $[0.7071,\ -\infty]$, while row 2 keeps both past entries $[0,\ 1.4142]$;
> 4. **Row-wise stable Softmax**: row 1 becomes exactly $[1,\ 0]$; row 2 subtracts $\sqrt{2}$ to get $[e^{-\sqrt{2}},\ 1] = [0.243117,\ 1]$, dividing by $1.243117$ for $[0.195570,\ 0.804430]$;
> 5. **Multiply by $\mathbf{V}$**: $\mathbf{O} = \mathbf{A}\mathbf{V} \approx \begin{bmatrix}2.0000&4.0000\\5.2177&0.7823\end{bmatrix}$.
>
> Row 1 equals $\mathbf{v}_1^\top$ exactly—even replacing $\mathbf{v}_2$ with `[999, -999]` leaves row 1 untouched. Zeroing the upper triangle *after* Softmax instead leaves row 1 summing to $0.330238 \ne 1$, breaking both normalization and causality.

Real models never run just one attention head; they split the hidden width into $H_q$ parallel heads (**Multi-Head Attention, MHA**)—like seating 32 specialists around one audio track, where one tracks pitch contours, another tracks pronoun references, and another watches turn pauses, then concatenating their findings. Moreover, because the causal mask guarantees past keys and values $(\mathbf{k}_s, \mathbf{v}_s)$ never change as new tokens arrive, autoregressive decoding caches past $(\mathbf{K}_{1:t-1}, \mathbf{V}_{1:t-1})$ in GPU memory (**KV cache**) and computes only one new row per step, avoiding recomputing the whole prefix every step (which would sum $\sum_{t=1}^T t^2 \approx T^3/3$, cutting total compute from $\mathcal{O}(T^3 d_h)$ to $\mathcal{O}(T^2 d_h)$). Yet each decode step must stream the entire cached history out of VRAM, quickly turning real-time long audio **memory-bandwidth bound**. **Grouped-Query Attention (GQA)** keeps $H_q$ distinct query heads while every $g_{\mathrm{gqa}} = H_q / H_{\mathrm{kv}}$ query heads share one key/value head pair, slashing both VRAM and bandwidth by $g_{\mathrm{gqa}}\times$ ($H_{\mathrm{kv}}=H_q$ is MHA; $H_{\mathrm{kv}}=1$ is Multi-Query Attention, MQA). The unnumbered binary memory ledger below shares its exact formulation with Figure 90 and [Chapter 1 Eq. (1-5)](01_problem-definition.md#sec-1-2):

$$
\begin{aligned}
M_{\mathrm{KV}}
&= 2 \cdot L_{\mathrm{lyr}} \cdot B \cdot H_{\mathrm{kv}}
   \cdot T \cdot d_h \cdot b_{\mathrm{elem}}, \\
g_{\mathrm{gqa}} &= \frac{H_q}{H_{\mathrm{kv}}}
\end{aligned}
$$

| Symbol | Role | Plain-English Meaning | Shape, Units & Valid Range |
|---|---|---|---|
| $L_{\mathrm{lyr}}, B$ | Control | Total Transformer decoder layers and concurrent batch size | Positive integers (typically $L_{\mathrm{lyr}}=32$, $B\in\{1, 16\}$) |
| $H_q, H_{\mathrm{kv}}$ | Control | Number of query heads and stored key/value heads | Positive integers with $H_{\mathrm{kv}}$ dividing $H_q$ |
| $T, d_h$ | Input / Control | Session token sequence length and per-head dimension | Positive integers (1 hr at $12.5\ \mathrm{Hz}$ is $T=45{,}000$, matching Ch01 $N$) |
| $b_{\mathrm{elem}}$ | Control | Bytes stored per cached scalar element | Positive integer: $2\ \mathrm{B}$ for FP16/BF16, $1\ \mathrm{B}$ for FP8/INT8 |
| $M_{\mathrm{KV}}, g_{\mathrm{gqa}}$ | Output / Target | Total KV-cache bytes (factor `2` for K + V) and GQA compression ratio | Converted strictly via binary $1024$ into `KiB / MiB / GiB` |

> **30-Second Worked Calculation ($16\times$ Memory Reduction on a 1-Hour Session)**: Take a standard audio LM with $L_{\mathrm{lyr}}=32, H_q=32, d_h=128$, FP16 ($b_{\mathrm{elem}}=2\ \mathrm{B}$), and $B=1$. (1) **Per-token cost (GQA-4, $H_{\mathrm{kv}}=8$)**: $2 \times 32 \times 1 \times 8 \times 1 \times 128 \times 2 = 131{,}072\ \mathrm{B} = \mathbf{128.00\ \mathrm{KiB}}$. (2) **1 hour at $12.5\ \mathrm{Hz}$ ($T=45{,}000$)**: $131{,}072 \times 45{,}000 = 5{,}898{,}240{,}000\ \mathrm{B} \div 1024^3 \approx$ **5.49 GiB**. (3) **Compare against $50\ \mathrm{Hz}$ MHA ($T=180{,}000, H_{\mathrm{kv}}=32$)**: $4\times$ higher frame rate times $4\times$ more KV heads equals $16\times$ more memory, exploding to **87.89 GiB** ($1{,}406.25\ \mathrm{GiB}$ at $B=16$; extreme 32× MQA drops $B=1$ to $0.69\ \mathrm{GiB}$).
>
> Keeping up with $12.5\ \mathrm{Hz}$ real-time playback near the end of an hour requires reading $5.49 \times 12.5 \approx 68.66\ \mathrm{GiB/s}$ for a single GQA-4 stream, or $1{,}098.63\ \mathrm{GiB/s}$ at $B=16$. During training, materializing a single layer's 32-head $45{,}000\times 45{,}000$ FP16 attention matrix would demand $120.70\ \mathrm{GiB}$, which is why FlashAttention tiles online Softmax on-chip to hold memory at $\mathcal{O}(T)$.

| Config ($L_{\mathrm{lyr}}=32, H_q=32, d_h=128$, FP16) | Rate / Length $T$ | $H_{\mathrm{kv}}$ (Ratio $g_{\mathrm{gqa}}$) | Cost per Token | $B=1$ VRAM | $B=16$ VRAM |
|---|---|---|---|---|---|
| MHA baseline (high rate) | $50\ \mathrm{Hz}$ / $180{,}000$ | $32$ ($1\times$) | $512.00\ \mathrm{KiB}$ | $87.89\ \mathrm{GiB}$ | $1{,}406.25\ \mathrm{GiB}$ |
| MHA (low rate) | $12.5\ \mathrm{Hz}$ / $45{,}000$ | $32$ ($1\times$) | $512.00\ \mathrm{KiB}$ | $21.97\ \mathrm{GiB}$ | $351.56\ \mathrm{GiB}$ |
| GQA-4 (sweet spot) | $12.5\ \mathrm{Hz}$ / $45{,}000$ | $8$ ($4\times$) | $128.00\ \mathrm{KiB}$ | $5.49\ \mathrm{GiB}$ | $87.89\ \mathrm{GiB}$ |
| MQA (max compression) | $12.5\ \mathrm{Hz}$ / $45{,}000$ | $1$ ($32\times$) | $16.00\ \mathrm{KiB}$ | $0.69\ \mathrm{GiB}$ | $10.99\ \mathrm{GiB}$ |

![Figure 90: Causal masked attention matrix, Grouped-Query Attention (GQA), and incremental KV cache reuse](../figures_en/fig90_concept_causal_gqa.png)

*Figure 90 Reading Guide: What to look for—left shows the dark visible lower triangle and pale $-\infty$ masked upper triangle, center shows $H_q=8$ query heads sharing $H_{\mathrm{kv}}=2$ KV head pairs, and right shows incremental decoding appending one new KV row per step; Axes—left plots query step $q_t$ vs. past key step $k_s$, center/right depict tensor dimensions and cache flow; Claim verified—unifies Eq. `(0-11)`'s causal mask, GQA's $H_q / H_{\mathrm{kv}}$ reduction, and incremental cache reuse in one diagram.*

Stacking these pieces, a 32-layer audio language model simply repeats four operations 32 times: RMS normalization (`RMSNorm`, which rescales each vector by its root-mean-square to steady numerical scale) → causal GQA attention with `RoPE` ([§0.2.5](#sec-0-2-5)) → a residual shortcut $\mathbf{h} = \mathbf{x} + \operatorname{Attn}(\operatorname{RMSNorm}(\mathbf{x}))$ (adding the raw input back so gradients flow cleanly through deep stacks) → another `RMSNorm` plus a per-frame nonlinear feed-forward network (FFN) residual addition.

> **Failure Boundary**: When expanding $H_{\mathrm{kv}}=2$ KV heads to match $H_q=4$ query heads by hand, using cyclic `tile` (head order `[0,1,0,1]`) instead of contiguous grouping `repeat_interleave` (`[0,0,1,1]`) passes every shape assertion without raising an error, yet silently scrambles pretrained query–key pairings and collapses output quality (see Appendix A `E21-14`).

<a name="sec-0-2-5"></a>

### 0.2.5 1D Rotary Position Embedding (1D RoPE): Relative Rotation & Decay

Pure attention dot products are completely blind to order: shuffling audio tokens simply shuffles the outputs. If we simply add absolute position vectors to content features, the dot product expands as $(\mathbf{x}_m+\mathbf{p}_m)^\top(\mathbf{x}_n+\mathbf{p}_n) = \mathbf{x}_m^\top\mathbf{x}_n + \mathbf{x}_m^\top\mathbf{p}_n + \mathbf{p}_m^\top\mathbf{x}_n + \mathbf{p}_m^\top\mathbf{p}_n$, where the middle cross-terms mix content with absolute coordinates as noise and break shift invariance whenever a streaming sliding window evicts old cache entries.

**1D Rotary Position Embedding (1D RoPE)** instead borrows high-school 2D plane rotation: rotating a point $(x, y)$ counterclockwise by angle $\alpha$ yields $(x\cos\alpha - y\sin\alpha,\ x\sin\alpha + y\cos\alpha)$, written in matrix form as $\mathbf{R}_{\Theta, m}^{(i)}$ below. RoPE pairs an even head dimension $d_h$ into $d_h/2$ independent 2D planes, each acting like a clock hand turning at its own speed. Because there are $d_h/2$ pairs, indexing by $i / (d_h/2) = 2i/d_h$ explains the factor of `2` in the exponent—it spaces angular speeds evenly from the fast hand ($i=0$, $\theta_0=1\ \mathrm{rad/token}$, one full circle every $2\pi \approx 6.28$ frames to separate adjacent consonants within 200 ms) down to the ultra-slow hand ($i=d_h/2-1$, tracking turns across minutes). Rotating query $m$ and key $n$ makes absolute positions cancel inside the dot product, leaving only the **relative offset $n - m$**:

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

Two elementary trigonometric identities explain why absolute positions $m$ and $n$ disappear. First, the transpose of a rotation matrix rotates backward by the same angle: $\bigl(\mathbf{R}_{\Theta, m}^{(i)}\bigr)^\top = \mathbf{R}_{\Theta, -m}^{(i)}$. Second, multiplying $\mathbf{R}_{\Theta, -m}^{(i)} \mathbf{R}_{\Theta, n}^{(i)}$ entrywise via angle-addition identities puts $\cos(-m\theta_i)\cos(n\theta_i) - \sin(-m\theta_i)\sin(n\theta_i) = \cos((n-m)\theta_i)$ in the top-left corner, collapsing the product into a single relative rotation $\mathbf{R}_{\Theta, n-m}^{(i)}$.

| Symbol | Role | Plain-English Meaning | Shape, Units & Valid Range |
|---|---|---|---|
| $m, n$ | Input | Query token position index $m$ and key token position index $n$ | Non-negative integers; must grow monotonically in streaming |
| $d_h, i$ | Control / State | Per-head dim (identical to $d_k = d_h$ in Eq. 0-11) and 2D plane index | Even positive integer $d_h$; $i \in \{0, 1, \dots, d_h/2 - 1\}$ |
| $B_{\mathrm{rope}}$ | Control | Rotary base controlling the slowest clock hand's wavelength | Positive real, commonly $10^4$ (standard) or $10^6$ (long audio) |
| $\Theta, \theta_i$ | State | Set of 2D angular speeds $\Theta = \{\theta_i\}_{i=0}^{d_h/2-1}$ and $i$-th speed | $\theta_i = B_{\mathrm{rope}}^{-2i/d_h}$, $\mathrm{rad/token}$, wavelength $\lambda_i = 2\pi / \theta_i$ |
| $\mathbf{R}_{\Theta, m}^{(i)}$ | State | $2\times 2$ length-preserving 2D rotation matrix at step $m$ (transpose = inverse) | Orthogonal matrix, determinant $1$, strictly norm-preserving |
| $\mathbf{q}_m^{(i)}, \mathbf{k}_n^{(i)}$ | Input | 2D sub-vectors of query $m$ and key $n$ in the $i$-th coordinate pair | Column vectors $\mathbb{R}^2$; dot product depends only on $n - m$ |

![Figure 0-SVG-3 1D RoPE 2D Clock-Hand Rotation and Relative-Angle Invariance](../figures_en/svg/svg_ch00_rope_clock.svg)

*Figure 0-SVG-3 Reading Guide: What to look for—the left and right clock faces compare $(m,n)=(2,3)$ with the 100-step shifted pair $(102,103)$, rotating both hands together by $100\theta_i$; Claim verified—even though absolute orientations change completely, the angle between $\mathbf{R}_m\mathbf{q}$ and $\mathbf{R}_n\mathbf{k}$ stays locked at $\phi_0 + (n-m)\theta_i$ (where $\phi_0$ is the initial content angle, independent of absolute position, reducing to $(n-m)\theta_i$ when aligned), keeping their dot product strictly invariant.*

> **30-Second Worked Calculation (Anchor Calculation 0-2: Direct $n-m$ Check)**: Fix one plane $d_h=2$ with $\theta_0 = \pi/2$ and content vectors $\mathbf{q}=[2, 0]^\top$, $\mathbf{k}=[0, 3]^\top$, and evaluate $\mathbf{q}^\top \mathbf{R}_{\Theta, n-m} \mathbf{k}$ directly from Eq. `(0-12)`:
>
> 1. **At $(m, n)=(2, 3)$**: relative offset $n - m = +1$ (angle $+\pi/2$), rotating $\mathbf{k}$ counterclockwise by $90^\circ$ gives $\mathbf{R}_{+1}\mathbf{k} = \begin{bmatrix}0&-1\\1&0\end{bmatrix}\begin{bmatrix}0\\3\end{bmatrix} = \begin{bmatrix}-3\\0\end{bmatrix}$, and its dot product with $\mathbf{q}=[2, 0]^\top$ is **$-6$**;
> 2. **Shift 100 frames to $(m, n)=(102, 103)$**: relative offset $n - m$ is still $+1$, so the matrix and dot product remain exactly **$-6$**;
> 3. **Swap order to $(m, n)=(3, 2)$**: relative offset flips to $n - m = -1$ (angle $-\pi/2$), giving $\mathbf{R}_{-1}\mathbf{k} = [3, 0]^\top$ and flipping the dot product to **$+6$**.
>
> Next check how $B_{\mathrm{rope}}$ stretches the slowest hand's wavelength $\lambda_i = 2\pi B_{\mathrm{rope}}^{2i/d_h}$ at $d_h=128, i=63$: $B_{\mathrm{rope}}=10^4$ gives $\lambda_{63} \approx 54{,}410$ frames, whereas raising $B_{\mathrm{rope}}$ to $10^6$ stretches it to **$5{,}063{,}256$ frames**. A full 1-hour $12.5\ \mathrm{Hz}$ audio session ($45{,}000$ frames) covers less than $1\%$ of one revolution, preventing slow-hand wrap-around confusion.

Because $\det(\mathbf{R}_{\Theta, m}^{(i)}) = \cos^2(m\theta_i) + \sin^2(m\theta_i) = 1$, rotation strictly preserves vector norms and never upsets the $1/\sqrt{d_h}$ variance scaling of Eq. `(0-11)`. When we reach Chapter 6's multi-stream audio–video architectures, 1D RoPE generalizes cleanly into **3D `TMRoPE`**, allocating frequency bands across time, height, and width.

![Figure 4: 1D RoPE relative-distance cosine decay and joint frame-rate + GQA KV memory savings](../figures_en/fig04_ch00_rope_kv_growth.png)

*Figure 4 Reading Guide: What to look for—left panel (a) traces the mean cosine across 64 rotary planes ($d_h=128$) versus relative offset $\Delta = \lvert m - n \rvert$, while right panel (b) compares 1-hour KV VRAM bars across frame rates and GQA ratios; Axes—left plots mean cosine vs. $\Delta$, right plots KV VRAM ($\mathrm{GiB}$) vs. configuration tier; Claim verified—left reveals that multi-frequency sums are non-monotonic (at $\Delta=128$, $B_{\mathrm{rope}}=10^5$ gives $0.58218$ above $10^6$'s $0.53751$, while $10^6$ rebounds to $0.57905$ at the right edge $\Delta=255$ and reaches $0.58911$ at $\Delta=256$), and right confirms the $16\times$ KV reduction ($87.89 \to 5.49\ \mathrm{GiB}$) from combining low frame rate with GQA-4.*

> **Failure Boundary**: Always rotate $\mathbf{k}_n$ by its absolute position **before writing it to the KV cache** so past keys are never recomputed. During chunked streaming, resetting the local position index back to $m=0$ on chunk 2 (global start $t=500$) tricks frame 500 into colliding with frame 0, destroying relative offsets $n-m$. Maintain a single monotonically growing global index—or apply a uniform backward shift rotation to cached keys after sliding-window eviction.

> **Interactive Micro-Simulator**: The embedded pure-browser math kernel below lets you verify this chapter's three hardest concepts offline. Try two quick checks: (1) in the sampling panel, drag the input sine frequency past $f_s / 2$ and watch the FFT peak reflect across the Nyquist mirror back into low frequencies; (2) in the STFT and RoPE panels, slide the window from $4\ \mathrm{ms}$ (`64` samples) to $64\ \mathrm{ms}$ (`1024` samples) to see transient vs. harmonic sharpness trade off, then shift $(m, n)$ together and verify that the RoPE relative angle $(n-m)\theta_i$ and dot product remain constant.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim01_math_sampling_stft_rope.html?embed=1&lang=en" data-sim-title="Sim-01 Math Kernel Lab: Sampling Aliasing FFT · STFT Window Trade-Off · RoPE Complex Rotation">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Interactive Micro-Simulator: Sim-01 Math Kernel Lab — Sampling Aliasing FFT · STFT Window Trade-Off · RoPE Complex Rotation
      <span class="sim-embed-sub">Load on demand · Adjust sampling rate, STFT window length (4 ms / 64 samples to 64 ms / 1024 samples), and RoPE indices to verify Eqs. 0-1, 0-7, and 0-12 live</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a href="../assets/readme/lab/sim01_math_sampling_stft_rope.html?lang=en" target="_blank" rel="noopener">Open in new tab</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a id="omni-mini-1a"></a>

> **Intuition Anchor**: **Omni-Mini Zero-GPU Station 1a / 9 (Day 1 · Signal Quantization & Causal Attention Bedrock)**—This station launches the book's 9-station pure-CPU/NumPy build-from-scratch track. Verify reference solutions with one command: `python3 -m codes.chapters.ch00.chapter00_exercises --exercise E00-01` and `--exercise E00-08`. For zero-leakage hands-on practice, complete `todo_e00_01_pcm_sqnr_and_db` and `todo_e00_08_causal_sdpa` in `codes/chapters/ch00/student/stubs.py`, then check via `--mode student --check-student`. Next stop: [Chapter 2 · Station 1b](02_acoustic-frontends-ssl.md#omni-mini-1b).

---

<a name="sec-0-3"></a>

## 0.3 Book-Wide Just-in-Time Math Index & Zero-GPU Exercises

<a name="sec-0-3-1"></a>

### 0.3.1 Chapter Equations & Downstream Specialized Math Index

| Knowledge Module | Core Equation or Theorem | Canonical Home | Primary Chapters Served |
|---|---|---|---|
| Sampling aliasing, Gibbs ringing & uniform PCM / dB | Eqs. (0-1)–(0-3) $f_{\mathrm{alias}}$, $6.0206\,B_{\mathrm{bit}}+1.7609\ \mathrm{dB}$ | This chapter [§0.1.1](#sec-0-1-1)–[§0.1.2](#sec-0-1-2) | Chs. 1, 2, 3, 10, 14, 18, 20 |
| Cosine similarity, stable Softmax, Gibbs' inequality & KL | Eqs. (0-4)–(0-6) $\operatorname{LSE}$ and $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q})$ | This chapter [§0.1.3](#sec-0-1-3)–[§0.1.4](#sec-0-1-4) | Classification, distillation & RL |
| STFT $X[k,\ell]$, Hann WOLA & log-Mel projection | Eqs. (0-7)–(0-9) $W_2[n]=1.5$ and $\mathbf{W}_{\mathrm{mel}}\lvert\mathbf{X}\rvert^2$ | This chapter [§0.2.1](#sec-0-2-1)–[§0.2.2](#sec-0-2-2) (HTK/Slaney in [Ch. 2 §2.1](02_acoustic-frontends-ssl.md#sec-2-1)) | Chs. 2, 3, 4, 5, 8 |
| 1D causal conv RF, causal GQA & 1D RoPE | Eqs. (0-10)–(0-12) $R_l$, $M_{\mathrm{KV}}$, and $\mathbf{R}_{\Theta, n-m}$ | This chapter [§0.2.3](#sec-0-2-3)–[§0.2.5](#sec-0-2-5) | Encoders & Transformer backbones |
| VQ-VAE, STE, RVQ & FSQ/LFQ implicit grids | Commitment loss, EMA restart, mixed-radix bijection | **[Chapter 3 §3.1–§3.2](03_neural-codecs-tokenizers.md#sec-3-1)** | Chs. 3, 4, 5, 6, 8 discrete codecs |
| Connectionist Temporal Classification (CTC) & forward-backward | Collapse operator $\mathcal{B}$ and prefix beam search | **[Chapter 4 §4.1](04_asr-translation-speaker.md#sec-4-1)** | Chs. 2, 4 ASR & translation |
| Optimal-Transport Conditional Flow Matching (OT-CFM) & CFG | Straight velocity field, ODE integration & $w_{\mathrm{cfg}}$ | **[Chapter 5 §5.2](05_tts-speech-generation.md#sec-5-2)** | Chs. 5, 8, 14, 17 continuous gen. |
| Multi-codebook Delay Pattern, 3D TMRoPE & dual-stream KV | Staggered delay $T_a+Q-1$, ms clock & dual KV | **[Chapter 6 §6.1, §6.3–§6.4](06_multistream-omni-architectures.md#sec-6-1)** | Chs. 6, 9, 14, 19 omni backbones |
| Sequential decision making & audio RL | Off-policy ratio, clipped objective & group advantage | **[Chapter 13 §13.1](13_audio-reinforcement-learning.md#sec-13-1)** | Chs. 7, 13 audio reasoning & RL |
| Gate 3 advanced theorems & boundary proofs | GSPO variance bound, CTMC ELBO, FOA harmonics, Hessian quant | **[Appendix C](23_appendix-advanced-math.md)** on demand | Frontier & starred sections |

<details>
<summary>Further Reading: Gate 1A / 1B Troubleshooting Table & 60-Second 6-Question Oral Self-Check</summary>

| Observed Symptom | Most Likely Math / Tensor Root Cause | One-Step Fix |
|---|---|---|
| Pre-ringing ripples near plosives or low-frequency whine after downsampling | Downsampling without low-pass filter (aliasing) or zero-transition brick-wall cutoff ($8.95\%$ Gibbs overshoot) | Apply a smooth-transition polyphase anti-aliasing low-pass filter before decimation |
| Forward Softmax emits `Inf / NaN` at initialization on huge vocabularies | Summing $152{,}000$ max-shifted terms in `float16` overflows $65{,}504$ | Upcast Softmax denominator sum, $\operatorname{LSE}$, and cross-entropy to `float32` |
| Streaming conv scores well offline but clicks at every chunk seam online | Trained with symmetric `padding="same"` peeking ahead, leaving missing future samples online | Switch to left-only causal padding $p_l^{\mathrm{left}}=(k_l-1)d_l$ and right pad `0` |
| Training loss plunges near `0` while validation perplexity stays sky-high | Zeroing upper triangle *after* Softmax, or omitting the $-\infty$ causal mask | Apply `scores.masked_fill(mask, float("-inf"))` strictly *before* Softmax |
| GQA outputs gibberish even though all tensor shapes and VRAM look right | Expanding KV heads via cyclic `tile` (`[0,1,0,1]`) instead of grouped repetition | Use `repeat_interleave(g_gqa, dim=1)` for contiguous grouping (`[0,0,1,1]`) |
| Streaming speech forgets context on chunk 2 and repeats the opening phrase | Resetting local RoPE position index to $m=0$ per chunk, breaking relative offset $n-m$ | Keep one monotonically increasing global index, or back-rotate evicted cache keys |

**60-Second 6-Question Oral Self-Check (Before Starting Chapter 1)**:

1. **Two Gibbs concepts**: The Gibbs phenomenon is time-domain $\operatorname{sinc}$ ringing ($\approx 8.95\%$ step overshoot) from hard frequency truncation; Gibbs' inequality proves $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q}) \ge 0$ via $\ln u \le u-1$.
2. **Origin of `6.02 dB/bit`**: Each added bit halves step size $\Delta_{\mathrm{pcm}}$ and quarters error variance $\Delta_{\mathrm{pcm}}^2/12$, yielding $10\log_{10} 4 \approx 6.0206\ \mathrm{dB}$.
3. **Hann 50% vs. 75% overlap**: The squared Hann window contains a second harmonic $\frac{1}{8}\cos 2\phi$; at 50% overlap it adds constructively (NOLA only), whereas at 75% overlap four phases cancel identically to $W_2[n]=1.5$ (COLA).
4. **SEANet deep-kernel multiplier**: Mimi's layer 10 `(k=3, s=1)` sees incoming stride $S_9=960$, so it appends $2\times 960 = 1{,}920$ samples ($80.0\ \mathrm{ms}$) to the receptive field.
5. **Causal mask & GQA memory ledger**: $-\infty$ must precede Softmax to preserve row normalization and zero future gradients; moving from $50\ \mathrm{Hz}$ MHA to $12.5\ \mathrm{Hz}$ GQA-4 cuts KV VRAM by $16\times$ ($87.89 \to 5.49\ \mathrm{GiB}$).
6. **1D RoPE invariance & streaming chunks**: Because $\mathbf{R}_{\Theta, m}^\top \mathbf{R}_{\Theta, n} = \mathbf{R}_{\Theta, n-m}$ with determinant $1$, dot products depend only on $n-m$ without altering score variance; streaming chunks must keep a monotonically increasing global position index.

</details>

<a name="sec-0-3-2"></a>

### 0.3.2 Chapter Exercises (4 Core Required + 4 Folded Extensions, E00-01 to E00-08)

All eight zero-GPU exercises use fresh engineering parameters distinct from the main-text worked examples. Four core required exercises appear directly below (covering quantization decibels, stable Softmax, Mimi receptive fields, and causal attention with RoPE); the remaining four extension exercises live in the collapsible drawer underneath. Run from the repository root:

```bash
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --list
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --exercise E00-07 --trace
```

<a id="e00-01"></a>

#### E00-01: Effective SQNR of 12-bit & 24-bit PCM on Wide-Dynamic Speech and Power vs. Amplitude dB

**Problem**: Consider natural speech with soft pauses having crest factor $\mathrm{CF}_{\mathrm{dB}} = 12.0\ \mathrm{dB}$. Compute both the full-scale sine theoretical SQNR and the effective speech SQNR for `12-bit` and `24-bit` uniform PCM, and compare the decibel gain of a $4\times$ power increase versus a $4\times$ amplitude increase.

<details>
<summary>Hint</summary>

Apply Eq. (0-2) for the full-scale sine baseline. For wide-dynamic real speech, the effective SQNR depends on the crest-factor offset $4.7712 - \mathrm{CF}_{\mathrm{dB}}$ (where $4.7712 = 10\log_{10}(3) \approx 1.7609 + 3.0103$ combines the full-scale sine intercept and sine crest factor). Distinguish power ($10\log_{10}$) from amplitude ($20\log_{10}$) when converting $4\times$ gains.

</details>

<details>
<summary>Key Step</summary>

Write down the per-bit SQNR slope $20\log_{10} 2 \approx 6.0206\ \mathrm{dB}$ and the crest-factor drop relative to a full-scale sine wave $\Delta_{\mathrm{CF}} = 12.0 - 3.0103 = 8.9897\ \mathrm{dB}$; then evaluate at $B_{\mathrm{bit}} \in \{12, 24\}$ and for the $4\times$ factor.

</details>

<details>
<summary>Final Answer</summary>

- **`12-bit` / `24-bit` SQNR**: `12-bit` full-scale sine **$74.0081\ \mathrm{dB}$**, effective speech **$65.0184\ \mathrm{dB}$**; `24-bit` full-scale sine **$146.2553\ \mathrm{dB}$**, effective speech **$137.2656\ \mathrm{dB}$** (exact difference **$72.2472\ \mathrm{dB}$**).
- **Decibel gain**: $4\times$ power $\Rightarrow \mathbf{+6.0206\ \mathrm{dB}}$; $4\times$ amplitude $\Rightarrow \mathbf{+12.0412\ \mathrm{dB}}$.

</details>

<a id="e00-02"></a>

#### E00-02: High-Temperature Distillation vs. Standard Stable Softmax, fp16 Overflow Shift & Cross-Entropy

**Problem**: Distinct from Anchor Calculation 0-1, take wide-margin 3-class logits $\mathbf{z} = [4.0, 1.0, 0.0]^\top$ with true class $y = 0$. Compute predicted probabilities $\mathbf{p}$, cross-entropy $\mathcal{L}_{\mathrm{CE}}$, and perplexity $\mathrm{PPL}$ at standard temperature $T_{\mathrm{temp}} = 1.0$ and distillation temperature $T_{\mathrm{temp}} = 2.0$, and verify that shifting all logits by $+80.0$ (which overflows naive `float16` exponentials) yields `0.0` maximum absolute error.

<details>
<summary>Hint</summary>

To prevent `float16` exponent overflow, subtract the maximum entry $m = \max_k z_k = 4.0$ first, then divide by $T_{\mathrm{temp}}$ before computing the partition function $Z_T = \sum_k \exp((z_k - m)/T_{\mathrm{temp}})$.

</details>

<details>
<summary>Key Step</summary>

The shifted vector is $[0, -3, -4]^\top$: at $T_{\mathrm{temp}} = 1.0$, $Z_1 = 1 + e^{-3} + e^{-4} \approx 1.068103$; at $T_{\mathrm{temp}} = 2.0$, the scaled vector is $[0, -1.5, -2.0]^\top$ with $Z_2 = 1 + e^{-1.5} + e^{-2} \approx 1.358465$. Because $z_y = m$, $\mathcal{L}_{\mathrm{CE}} = \ln Z_T$.

</details>

<details>
<summary>Final Answer</summary>

- **Standard $T_{\mathrm{temp}} = 1.0$**: $\mathbf{p}_1 = [\mathbf{0.936240},\ 0.046613,\ 0.017148]^\top$, $\mathcal{L}_{\mathrm{CE}} = \mathbf{0.065884\ \mathrm{nats}}$, $\mathrm{PPL} = \mathbf{1.068103}$.
- **High temperature $T_{\mathrm{temp}}=2$**: $\mathbf{p}_2=[0.736125,0.164252,0.099624]^\top$, cross-entropy is $0.306356\ \mathrm{nats}$, and $\mathrm{PPL}=1/p_{2,0}\approx1.358465$. In `float64`, shifting by $+80$ gives `0.0` max absolute error; summing $70{,}000$ ones overflows in `float16` but equals exactly $70{,}000$ in `float32`.

</details>

<a id="e00-07"></a>

#### E00-07: Mimi Codec Pre-Attention 25 Hz 10-Layer SEANet Receptive Field & 12.5 Hz Total Stride

**Problem**: Before its 8-layer causal Transformer, Mimi ($f_s = 24\ \mathrm{kHz}$) runs a complete **10-layer causal SEANet conv chain** `[(7,1), (3,1), (8,4), (3,1), (10,5), (3,1), (12,6), (3,1), (16,8), (3,1)]` ($d_l=1$), followed post-attention by one `(4, 2)` causal downsampling conv down to $12.5\ \mathrm{Hz}$. Find the pre-attention cumulative stride $S_{\mathrm{pre}}$, pure-conv receptive field $R_{\mathrm{pre}}$ (in samples and milliseconds), and total end-to-end stride $S_{\mathrm{tot}}$.

<details>
<summary>Hint</summary>

Do not skip the `4` residual convs plus `1` tail conv—all `5` have kernel width `3` and stride `1`. Even though they leave cumulative stride $S$ unchanged, each expands the receptive field by $2 S_{l-1}$; include the post-attention `(4, 2)` layer separately for total stride.

</details>

<details>
<summary>Key Step</summary>

The 10-layer pre-attention stride product is $S_{\mathrm{pre}} = 1\times 1\times 4\times 1\times 5\times 1\times 6\times 1\times 8\times 1 = 960$. Accumulating $(k_l - 1)S_{l-1}$ gives $560 + 15\times 120 = 2{,}360$ at layer 9 and $2{,}360 + 2\times 960 = 4{,}280$ samples at layer 10.

</details>

<details>
<summary>Final Answer</summary>

- **Pre-attention 10-layer conv chain**: $S_{\mathrm{pre}} = \mathbf{960}$ (pre-attention frame rate **$25.0\ \mathrm{Hz}$**), $R_{\mathrm{pre}} = \mathbf{4{,}280}$ samples (**$178.3333\ \mathrm{ms}$** at $24\ \mathrm{kHz}$).
- **End-to-end total stride**: $S_{\mathrm{tot}} = 960 \times 2 = \mathbf{1{,}920}$ (output frame rate **$12.5\ \mathrm{Hz}$**, hop $80.0\ \mathrm{ms}$).

</details>

<a id="e00-08"></a>

#### E00-08: Asymmetric 2×2 Causal Scaled Dot-Product Attention & 1D RoPE Relative-Offset Invariance

**Problem**: Set $d_h = 2$, $\mathbf{Q} = \begin{bmatrix}1 & 1\\ 0 & 1\end{bmatrix}$, $\mathbf{K} = \mathbf{I}_2$, and $\mathbf{V} = \begin{bmatrix}4 & 0\\ 0 & 8\end{bmatrix}$. Compute the causally masked attention weights $\mathbf{A}$ and output matrix $\mathbf{A}\mathbf{V}$. Next, using default base $B_{\mathrm{rope}} = 10{,}000$ on 4D vectors $\mathbf{a} = [1.0, 2.0, -1.0, 0.5]^\top$ and $\mathbf{b} = [0.5, -1.5, 2.0, 1.0]^\top$, verify $\langle \mathbf{R}_0\mathbf{a}, \mathbf{R}_3\mathbf{b}\rangle = \langle \mathbf{R}_7\mathbf{a}, \mathbf{R}_{10}\mathbf{b}\rangle$.

<details>
<summary>Hint</summary>

Causal masking sets future scores ($s > t$) to $-\infty$, locking row $0$'s weights without needing any exponentials. 1D RoPE relies on the orthogonal group property $\mathbf{R}_m^\top \mathbf{R}_n = \mathbf{R}_{n-m}$.

</details>

<details>
<summary>Key Step</summary>

Scaled scores $\mathbf{Q}\mathbf{K}^\top / \sqrt{2}$ become $[1/\sqrt{2}, -\infty]$ on row $0$ and $[0, 1/\sqrt{2}]$ on row $1$, yielding binary Softmax weights $[1/(1+e^{1/\sqrt{2}}),\ e^{1/\sqrt{2}}/(1+e^{1/\sqrt{2}})]$, which then multiply $\mathbf{V} = \mathrm{diag}(4, 8)$.

</details>

<details>
<summary>Final Answer</summary>

- **Causal attention**: weights $\mathbf{A} \approx \begin{bmatrix}\mathbf{1.0} & \mathbf{0.0}\\ \mathbf{0.330238} & \mathbf{0.669762}\end{bmatrix}$, output matrix $\approx \begin{bmatrix}\mathbf{4.0000} & \mathbf{0.0000}\\ \mathbf{1.3210} & \mathbf{5.3581}\end{bmatrix}$.
- **1D RoPE**: With base $10{,}000$ and adjacent coordinate pairing, both position pairs share relative offset $3$, rotating the two planes by $3$ and $0.03$ radians. Pair 1 contributes $-2.5\cos(3)+2.5\sin(3)$ and pair 2 contributes $-1.5\cos(0.03)+2\sin(0.03)$, summing to **`1.388447211432`**, invariant under shifting $(0,3)$ to $(7,10)$.

</details>

<details>
<summary>Further Reading: 4 Extension Exercises (E00-03 to E00-06: Asymmetric KL, WOLA Breakdown, 128-Band Mel & DAC RF)</summary>

<a id="e00-03"></a>

#### E00-03: Quantifying Forward vs. Reverse KL Asymmetry on a Sharp Distribution

**Problem**: Given a sharp true distribution $\mathbf{p} = [0.90, 0.10]^\top$ and a flat approximation $\mathbf{q} = [0.50, 0.50]^\top$, compute both forward KL $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q})$ and reverse KL $D_{\mathrm{KL}}(\mathbf{q}\parallel\mathbf{p})$ in $\mathrm{nats}$.

<details>
<summary>Hint</summary>

Expand $\sum_i p_i \ln(p_i / q_i)$ using Eq. (0-6). Swapping $\mathbf{p}$ and $\mathbf{q}$ flips both the expectation weights and the log-ratio fraction simultaneously.

</details>

<details>
<summary>Key Step</summary>

Write out both exact log sums: $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q}) = 0.9\ln(0.9/0.5) + 0.1\ln(0.1/0.5)$, whereas $D_{\mathrm{KL}}(\mathbf{q}\parallel\mathbf{p}) = 0.5\ln(0.5/0.9) + 0.5\ln(0.5/0.1) = 0.5\ln(25/9)$.

</details>

<details>
<summary>Final Answer</summary>

- **Forward KL**: $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q}) = \mathbf{0.368064\ \mathrm{nats}}$.
- **Reverse KL**: $D_{\mathrm{KL}}(\mathbf{q}\parallel\mathbf{p}) = \mathbf{0.510826\ \mathrm{nats}}$ (significantly larger than forward KL).

</details>

<a id="e00-04"></a>

#### E00-04: Periodic Hann WOLA Reconstruction Under 60% Overlap (NOLA) vs. Zero-Overlap Failure

**Problem**: At $f_s=16000\ \mathrm{Hz}$, construct a 1680-sample signal $x[n]=\sin(2\pi\,440n/f_s)+0.5\cos(2\pi\,1000n/f_s)$ using a 400-point periodic Hann window and 400-point FFT. Use the full signal for hop 160, and the first 1600 samples for hop 400 (keeping exact whole frames). Trim 400 samples from each end in both cases and compare the interior minimum squared-window sum and maximum absolute reconstruction error.

<details>
<summary>Hint</summary>

Exact WOLA inversion requires only NOLA ($W_2[n] > 0$) in Eq. (0-8), not constant COLA; inspect the value of the periodic Hann window at frame start $m = 0$.

</details>

<details>
<summary>Key Step</summary>

Because $w_{\mathrm{Hann}}[0] = 0$, `hop_length = 160` (60% overlap) covers every zero with neighboring frames so interior $W_2[n] > 0$; at `hop_length = 400` (zero overlap), every seam $n = 400k$ is touched by one frame alone, causing $W_2[400k] = 0$ and irreversible zeroing.

</details>

<details>
<summary>Final Answer</summary>

- **Hop 160**: On interior $400\le n<1280$, the squared-window sum ranges from minimum `0.856762746` to maximum `1.018237254`, satisfying NOLA with maximum reconstruction error below $10^{-13}$.
- **Hop 400**: On interior $400\le n<1200$, seams have $W_2[400k]=0$; every 400 samples holds exactly 11 sine cycles and 25 cosine cycles so $x[400k]=0.5$, which reconstruction wipes to zero for a max absolute error near `0.5`.

</details>

<a id="e00-05"></a>

#### E00-05: 128-Band Log-Mel Frequency Compression Ratio & Time Frame-Rate Conservation

**Problem**: Project the $16\ \mathrm{kHz}$ power STFT above ($N_{\mathrm{fft}}=400, H=160$) onto a modern $B_{\mathrm{mel}} = 128$-channel log-Mel spectrogram (as used in Whisper-v3 / Qwen3-ASR). Compute the per-frame frequency compression ratio, output matrix shape, and output time frame rate.

<details>
<summary>Hint</summary>

Separate frequency-axis subspace projection from time-axis framing: left-multiplying by $\mathbf{W}_{\mathrm{mel}} \in \mathbb{R}^{B_{\mathrm{mel}} \times F}$ reduces only the frequency row count while keeping frame count $L$ untouched.

</details>

<details>
<summary>Key Step</summary>

From $N_{\mathrm{fft}} = 400$, one-sided non-negative bins equal $F = 400/2 + 1 = 201$; framing $1{,}680$ samples with $N_{\mathrm{win}}=400, H=160$ produces $L = (1680 - 400)/160 + 1 = 9$ frames.

</details>

<details>
<summary>Final Answer</summary>

- **Output shape & frequency compression**: shape **`(128, 9)`**, per-frame compression ratio $201 / 128 \approx \mathbf{1.5703\times}$.
- **Time frame rate**: strictly conserved at $16000 / 160 = \mathbf{100.0\ \mathrm{Hz}}$ ($10.0\ \mathrm{ms}$ hop).

</details>

<a id="e00-06"></a>

#### E00-06: Recursive Frame Rate & Receptive Field of DAC (44.1 kHz) Five-Stage Backbone

**Problem**: Distinct from the wav2vec 2.0 example in the text, take the high-fidelity music codec **DAC `44.1 kHz`** 5-stage 1D causal downsampling backbone `[(7, 1), (4, 2), (8, 4), (16, 8), (16, 8)]` (dilation $d_l = 1$). Use Eq. (0-10) step by step to find total cumulative stride $S_5$, latent frame rate ($\mathrm{Hz}$), and backbone receptive field $R_5$ (in samples and milliseconds).

<details>
<summary>Hint</summary>

Recur bottom-up via Eq. (0-10) from $S_0 = 1, R_0 = 1$: always multiply $(k_l - 1) d_l$ by the *incoming* stride $S_{l-1}$ before updating $S_l = S_{l-1} s_l$.

</details>

<details>
<summary>Key Step</summary>

The first four stages yield $(R_1,S_1)=(7,1) \to (10,2) \to (24,8) \to (144,64)$; stage 5 `(16, 8)` adds $(16 - 1)\times 64 = 960$ samples, and dividing by $f_s$ converts stride and RF into $\mathrm{Hz}$ and milliseconds.

</details>

<details>
<summary>Final Answer</summary>

- **Total stride & latent frame rate**: $S_5 = \mathbf{512}$, frame rate $44100 / 512 = \mathbf{86.1328\ \mathrm{Hz}}$ ($11.61\ \mathrm{ms}$ hop).
- **5-stage conv receptive field**: $R_5 = \mathbf{1{,}104}$ samples, equivalent to **$25.0340\ \mathrm{ms}$**.

</details>

</details>
