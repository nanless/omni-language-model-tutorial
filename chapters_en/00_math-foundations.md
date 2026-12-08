# Chapter 0: Math, Signal & Deep Learning Foundations

🌐 [简体中文](../chapters/00_math-foundations.md) ｜ **English**

When studying speech, general-audio, and omni-modal language models, readers are rarely stopped by the system architectures themselves. More often, the rhythm breaks because the notation spans several distinct disciplines at once.

Classical acoustic signal processing speaks in sampling theorems, decibels, and short-time Fourier transforms. Deep learning uses strided convolutions, scaled dot-product attention, and rotary positional embeddings. Neural audio codecs introduce residual vector quantization and straight-through estimators, while streaming generation and alignment rely on connectionist temporal classification and optimal-transport flow matching.

This chapter organizes every mathematical and deep learning prerequisite for the book's core spine in a **strictly linear, zero-forward-dependency order** across four progressive gates: **Gate 1A → Gate 1B → Gate 2a → Gate 2b**. No complex exponential appears before complex phasors are defined, no multi-stream factorization appears before attention and positional embeddings, and multi-codebook autoregression waits until quantization is established.

The sole starting baseline assumed across the book is undergraduate calculus, basic real linear algebra, elementary probability, and basic Python/NumPy.

Advanced derivations for reinforcement learning alignment, discrete diffusion Markov chains, contrastive learning and Fréchet Audio Distance, spatial acoustics, and second-order Hessian quantization belong to **Gate 3** in Appendix C (`21_appendix-advanced-math.md`). Beginners reading Chapters 0–10a for the first time can skip Gate 3 entirely and consult it on demand for Chapters 11–18; global notation conventions and cross-repository tensor-axis mappings live in Appendix A (`19_appendix-symbols-math.md`).

> **Scope & Reproducibility Note**: This chapter provides 5 pencil-and-paper **Anchor Calculations** (`Anchor Calculation 0-1` through `0-5`), 10 quantitative and conceptual figures, and 4 fixed-gain synthetic audition WAV clips. Every numerical example and all 16 zero-GPU exercises (`E00-01` through `E00-16`) are deterministically reproduced by the pure-NumPy kernel [`math_foundations.py`](../codes/chapters/ch00/core/math_foundations.py) and exercise runner [`chapter00_exercises.py`](../codes/chapters/ch00/chapter00_exercises.py); the audition WAV files are generated and verified (`--check`) by [`generate_ch00_audio.py`](../codes/chapters/ch00/examples/generate_ch00_audio.py).

### Four-Gate Progression Overview

| Gate & Role | Section Scope | Core Math & Deep Learning Tools Mastered | Unlocks Directly |
|---|---|---|---|
| **Gate 1A** (Zero-Barrier Bedrock) | [§0.1](#sec-0-1) | Sampling theorem & aliasing, PCM SQNR, bitrate arithmetic, decibels, dot product & cosine, stable Softmax, cross-entropy, KL, perplexity | Chapter 1, Ch. 10 cost/latency budgets, Ch. 13 metric basics |
| **Gate 1B** (Time–Frequency & Sequences) | [§0.2](#sec-0-2) | Complex phasors & DFT/STFT, Hann COLA, HTK/Slaney Mel spectrograms, 1D strided causal conv receptive fields, Attention/GQA/KV memory, RoPE & TMRoPE | Chapter 2, Ch. 3 acoustic front-ends, Ch. 12 memory modeling |
| **Gate 2a** (Discretization & Quantization) | [§0.3](#sec-0-3) | VQ-VAE, Straight-Through Estimator (STE), EMA & dead-code reset, Residual Vector Quantization (RVQ), FSQ & LFQ | Chapter 3 neural audio codecs & tokenizers |
| **Gate 2b** (Alignment & Generation) | [§0.4](#sec-0-4)–[§0.5](#sec-0-5) | CTC blank collapsing & forward–backward DP, multi-stream AR & delay patterns, OT-CFM flow matching, Euler/Midpoint ODE solvers & CFG | Chapters 4–10, 10a core book spine |
| **Gate 3** (On-Demand Advanced) | Appendix C (`21_appendix-advanced-math.md`) | Audio RL, discrete diffusion, InfoNCE/FAD, FOA spatial acoustics, queueing tail latency, Hessian quantization analysis | Chapters 11–18 advanced derivations (skippable on first pass) |

### Dual-Background Self-Check & Skip Table (DSP vs. Pure-Text LLM)

Readers who already master parts of this material need not re-read familiar derivations line by line. Use the self-check below to verify what you can recall fluently, then jump straight to the sections you need; beginners should read all sections sequentially.

| Reader Background | Sections to Skim | Sections to Study Closely | Three-Second Self-Check Before Skipping |
|---|---|---|---|
| **Beginners** | None (read sequentially) | All of §0.1–§0.6 | Run `E00-01`–`E00-16` and verify all 5 anchor calculations |
| **Speech & DSP Engineers** | §0.1.1, §0.1.2, §0.2.1 | §0.1.3–§0.1.4, §0.2.3–§0.2.5, §0.3–§0.5 | State HTK vs. Slaney Mel differences and the dB-averaging trap |
| **Pure-Text LLM Engineers** | §0.1.3–§0.1.4, §0.2.4 | §0.1.1–§0.1.2, §0.2.1–§0.2.3, §0.2.5, §0.3–§0.5 | Compute GQA KV-cache bytes by hand and prove RoPE relative-shift invariance |
| **Architects & Product Leaders** | All of §0.2, derivations in §0.3–§0.5 | All of §0.1, §0.2.4 memory table, §0.4.2 delay-pattern table | Quantify bitrate and KV-memory gaps between $100\ \mathrm{Hz}$ Mel and $12.5\ \mathrm{Hz}$ tokens |

---

<a name="sec-0-1"></a>

## 0.1 Gate 1A: Sampling Theory, Quantization SNR, Decibels & Information Theory

Gate 1A is the book's lowest mathematical entry point. It relies exclusively on real algebra, calculus, and discrete probability—no complex numbers and no neural backpropagation appear here.

Completing this section unlocks the [Overview](00_overview.md), [Quickstart](00a_quickstart.md), and all of Chapter 1. Begin with Figure 88 to orient yourself on how the four gates map onto the rest of the book.

![Figure 88: Four-gate mathematical progression and chapter dependency roadmap](../figures_en/fig88_concept_gate_roadmap.png)

Trace the left-to-right dependency arrows in Figure 88 with three points in mind:

- **Directed acyclic topology**: Every gate depends solely on mathematical primitives to its left, with zero forward circular references. Gate 1A stays purely real; complex phasors and matrix attention enter only in Gate 1B.
- **Core-spine convergence**: Passing Gates 2a and 2b completes the mathematical toolkit needed for neural codecs, omni-modal backbones, ASR, flow-matching TTS, and full-duplex systems across Chapters 3–10.
- **On-demand advanced isolation**: Gate 3 (Appendix C) sits on the far right with dashed borders and connectors linking to Chapters 11–18, freeing first-time readers from memorizing RL or discrete diffusion formulas up front.

<a name="sec-0-1-1"></a>

### 0.1.1 Sampling Theorem and Nyquist Aliasing Fold-Back

A microphone converts continuous acoustic pressure fluctuations over continuous time $t_{\mathrm{c}}$ into a continuous real-valued signal $x_{\mathrm{c}}(t_{\mathrm{c}})$. Digital computers cannot store uncountably many instants; instead, they record amplitude values at uniform intervals $T_s = 1 / f_s$.

This yields the discrete sequence $x[n] = x_{\mathrm{c}}(n / f_s)$, where integer $n$ is the sample index and $f_s$ is the **sampling rate** in hertz ($\mathrm{Hz}$).

Intuitively, capturing the peaks and troughs of a sinusoid without ambiguity requires strictly more than two samples per full cycle. If the sampling interval is too coarse, a high-frequency sinusoid lands on the exact same sample values as a much lower-frequency sinusoid. This irreversible confusion between a true high frequency and a false low frequency is called **aliasing**.

Consider a tiny hand-worked example. Set $f_s = 4\ \mathrm{Hz}$ and sample two cosines: a $1\ \mathrm{Hz}$ wave $\cos(2\pi \cdot 1 \cdot n/4)$ and a $3\ \mathrm{Hz}$ wave $\cos(2\pi \cdot 3 \cdot n/4)$.

Evaluating $n = 0, 1, 2, 3$ gives $1, 0, -1, 0$ for the $1\ \mathrm{Hz}$ cosine. For the $3\ \mathrm{Hz}$ cosine, the phases are $0, \frac{3\pi}{2}, 3\pi, \frac{9\pi}{2}$, whose cosines are likewise $1, 0, -1, 0$. Because the discrete sequences match sample for sample, no downstream algorithm can recover the original $3\ \mathrm{Hz}$ tone.

We now prove the general folding rule entirely in the real domain. Let $x_{\mathrm{c}}(t_{\mathrm{c}}) = \cos(2\pi f t_{\mathrm{c}})$ for $f > 0$, and take any integer $k \in \mathbb{Z}$. For any cosine at frequency $f' = k f_s \pm f$, evaluate its phase at sample times $t_{\mathrm{c}} = n / f_s$:

$$\begin{aligned}
x'[n] &= \cos\!\left(2\pi (k f_s \pm f)\frac{n}{f_s}\right) \\
&= \cos\!\left(2\pi k n \pm \frac{2\pi f n}{f_s}\right) \\
&= \cos\!\left(\pm \frac{2\pi f n}{f_s}\right) \\
&= \cos\!\left(\frac{2\pi f n}{f_s}\right) = x[n].
\end{aligned}$$

Line 2 to line 3 uses the $2\pi$-periodicity of cosine since $kn \in \mathbb{Z}$, and line 3 to line 4 uses even symmetry $\cos(-\phi) = \cos(\phi)$. Consequently, every frequency differing from $f$ by an integer multiple of $f_s$, or mirrored across $k f_s / 2$, folds into the principal band $[0, f_s / 2]$.

Defining the **Nyquist frequency** $f_{\mathrm{Nyq}} = f_s / 2$, the sampling condition and closed-form aliased frequency are:

$$\begin{aligned}
f_{\max} &< \frac{f_s}{2} \quad \text{(Nyquist sampling condition)},\\
f_{\mathrm{alias}}(f, f_s) &= \bigl\lvert f - k f_s \bigr\rvert,\qquad k = \operatorname{round}\!\left(\frac{f}{f_s}\right) \in \mathbb{Z}.
\end{aligned}\tag{0-1}$$

Check two boundary limits of Eq. (0-1). When $0 \le f \le f_s / 2$, we have $k = 0$ and $f_{\mathrm{alias}} = f$ (zero aliasing). When $f = f_s$, we get $k = 1$ and $f_{\mathrm{alias}} = 0\ \mathrm{Hz}$, collapsing the entire oscillation into constant DC.

Now test two common engineering cases:

- **16 kHz speech pipeline**: The Nyquist frequency is $8\ \mathrm{kHz}$. If an unfiltered $f = 10\ \mathrm{kHz}$ whistle enters the ADC, $k = \operatorname{round}(10/16) = 1$, folding it into a phantom spectral spike at $f_{\mathrm{alias}} = \lvert 10 - 16 \rvert = 6\ \mathrm{kHz}$.
- **Naive $4\times$ decimation**: Taking every 4th sample of $16\ \mathrm{kHz}$ audio drops the rate to $f_s' = 4\ \mathrm{kHz}$ ($f_{\mathrm{Nyq}}' = 2\ \mathrm{kHz}$). Original components at $2800\ \mathrm{Hz}$ and $3600\ \mathrm{Hz}$ fold with $k = 1$ to $\lvert 2800 - 4000 \rvert = 1200\ \mathrm{Hz}$ and $\lvert 3600 - 4000 \rvert = 400\ \mathrm{Hz}$.

![Figure 1: Nyquist sampling aliasing fold-back and PCM bit-depth SQNR scaling](../figures_en/fig01_ch00_sampling_aliasing.png)

Inspect Figure 1 alongside the companion audio clips below:

- **Left panel (sampling and aliasing fold-back)**: Shows how a continuous waveform above Nyquist passes through identical discrete sample dots, appearing in time as a slow envelope and in frequency as a mirror reflection across $f_s / 2$.
- **Right panel (PCM bit depth vs. SQNR)**: Illustrates uniform quantization staircase error and the theoretical linear climb with bit depth $B_{\mathrm{bit}}$ of approximately $6.02\ \mathrm{dB}$ per bit derived in the next subsection.

To hear Eq. (0-1) directly, **lower your playback volume first**, then listen to two fixed shared-gain (`0.50`, peak $-6.02\ \mathrm{dBFS}$) synthetic clips:

- **Clean upward chirp ($16\ \mathrm{kHz}$)**: [`ch00_alias_clean_16k.wav`](../codes/chapters/ch00/audio/ch00_alias_clean_16k.wav). Duration $2.0\ \mathrm{s}$, sweeping linearly from $400\ \mathrm{Hz}$ to $3600\ \mathrm{Hz}$—well below the $8\ \mathrm{kHz}$ Nyquist ceiling, heard as a smooth rising pitch.
- **Unfiltered $4\times$ decimated chirp ($4\ \mathrm{kHz}$)**: [`ch00_alias_folded_4k.wav`](../codes/chapters/ch00/audio/ch00_alias_folded_4k.wav). Subsampled directly by keeping every 4th sample. From $0\text{–}1.0\ \mathrm{s}$ pitch rises from $400\ \mathrm{Hz}$ to $2000\ \mathrm{Hz}$; after hitting the Nyquist wall at $t_{\mathrm{c}} = 1.0\ \mathrm{s}$, pitch unmistakably **folds downward** from $2000\ \mathrm{Hz}$ back to $400\ \mathrm{Hz}$.

**Failure Boundary**: In audio resampling or codec pre-processing, discarding samples without first applying an anti-aliasing low-pass filter below $f_s'/2$ permanently mixes folded high-frequency energy into the speech band; no subsequent denoiser can cleanly separate it.

<a name="sec-0-1-2"></a>

### 0.1.2 Uniform PCM Quantization SNR, Bitrate Arithmetic & Decibel Scale

Sampling achieves **time discretization**, leaving each sample amplitude as a continuous real number. Pulse-Code Modulation (PCM) performs **amplitude discretization** by rounding each sample onto a finite staircase of levels.

Over a full-scale range $[-A_{\max}, +A_{\max}]$, an unbiased uniform $B_{\mathrm{bit}}$-bit quantizer (global symbol `N7`, distinct from batch size $B$) uses $2^{B_{\mathrm{bit}}}$ levels spaced by step size $\Delta_{\mathrm{pcm}} = 2 A_{\max} / 2^{B_{\mathrm{bit}}} = A_{\max} \cdot 2^{1-B_{\mathrm{bit}}}$.

Provided the signal does not clip, the quantization error $e = \hat{x} - x$ stays inside $[-\Delta_{\mathrm{pcm}} / 2, +\Delta_{\mathrm{pcm}} / 2]$. Under the **high-resolution assumption** ($B_{\mathrm{bit}}$ sufficiently large and signal spanning many steps), $e$ is well modeled as zero-mean uniform noise with density $p(e) = 1 / \Delta_{\mathrm{pcm}}$. Integrating directly gives the quantization noise power $\sigma_e^2$:

$$\begin{aligned}
\sigma_e^2 &= \mathbb{E}[e^2] = \int_{-\Delta_{\mathrm{pcm}} / 2}^{+\Delta_{\mathrm{pcm}} / 2} e^2 \cdot \frac{1}{\Delta_{\mathrm{pcm}}}\,\mathrm{d}e \\
&= \frac{1}{\Delta_{\mathrm{pcm}}}\left[\frac{e^3}{3}\right]_{-\Delta_{\mathrm{pcm}} / 2}^{+\Delta_{\mathrm{pcm}} / 2}
= \frac{1}{\Delta_{\mathrm{pcm}}} \cdot \frac{2(\Delta_{\mathrm{pcm}} / 2)^3}{3} = \frac{\Delta_{\mathrm{pcm}}^2}{12}.
\end{aligned}$$

To establish a universal benchmark, substitute a full-scale sinusoid $x_{\mathrm{c}}(t_{\mathrm{c}}) = A_{\max}\sin(2\pi f t_{\mathrm{c}})$. Its average power over one period $T_0 = 1 / f$ is $P_s = \frac{1}{T_0}\int_0^{T_0} A_{\max}^2 \sin^2(2\pi f t_{\mathrm{c}})\,\mathrm{d}t_{\mathrm{c}} = A_{\max}^2 / 2$.

Dividing $P_s$ by $\sigma_e^2 = \Delta_{\mathrm{pcm}}^2 / 12 = A_{\max}^2 / (3 \cdot 2^{2B_{\mathrm{bit}}})$ and converting to decibels yields the **full-scale sinusoidal Signal-to-Quantization-Noise Ratio (SQNR)**:

$$\begin{aligned}
\mathrm{SQNR}_{\mathrm{lin}} &= \frac{P_s}{\sigma_e^2}
= \frac{A_{\max}^2 / 2}{A_{\max}^2 / (3 \cdot 2^{2B_{\mathrm{bit}}})}
= \frac{3}{2} \cdot 2^{2B_{\mathrm{bit}}},\\
\mathrm{SQNR}_{\mathrm{dB}} &= 10\log_{10}\!\left(\frac{3}{2}\right) + 20 B_{\mathrm{bit}} \log_{10} 2 \\
&\approx 6.0206\,B_{\mathrm{bit}} + 1.7609\ \mathrm{dB}.
\end{aligned}\tag{0-2}$$

Eq. (0-2) yields a crisp rule of thumb: **each additional bit halves the quantization step, quarters the noise power, and raises SQNR by exactly $20\log_{10} 2 \approx 6.02\ \mathrm{dB}$**. Common bit depths give $25.84\ \mathrm{dB}$ at $B_{\mathrm{bit}} = 4$, $49.93\ \mathrm{dB}$ at $B_{\mathrm{bit}} = 8$, and $98.09\ \mathrm{dB}$ at $B_{\mathrm{bit}} = 16$ (the CD and speech corpus standard; see Exercise `E00-01`).

Real speech, however, is far from a full-scale sine wave—it contains quiet consonants and silences. The ratio of peak amplitude to root-mean-square (RMS) amplitude is the **crest factor**, $\mathrm{CF}_{\mathrm{dB}} = 20\log_{10}(A_{\max} / x_{\mathrm{rms}})$.

Because a full-scale sine wave has crest factor $20\log_{10}\sqrt{2} \approx 3.01\ \mathrm{dB}$, speech signals incur an extra crest-factor penalty: $\mathrm{SQNR}_{\mathrm{dB}} \approx 6.02 B_{\mathrm{bit}} + 4.77 - \mathrm{CF}_{\mathrm{dB}}$.

Listen at low volume to our second shared-gain (`0.65`, peak $-3.74\ \mathrm{dBFS}$) audio pair, generated from a three-vowel harmonic phrase with crest factor $\mathrm{CF} = 10.30\ \mathrm{dB}$:

- **16-bit uniform PCM**: [`ch00_pcm_16bit.wav`](../codes/chapters/ch00/audio/ch00_pcm_16bit.wav). Measured SQNR is $90.78\ \mathrm{dB}$—exactly $7.31\ \mathrm{dB} \approx 10.30 - 3.01\ \mathrm{dB}$ below the full-scale sine theory ($98.09\ \mathrm{dB}$), sounding completely clean.
- **4-bit uniform PCM**: [`ch00_pcm_4bit_quant.wav`](../codes/chapters/ch00/audio/ch00_pcm_4bit_quant.wav). Restricted to $16$ levels and stored in a 16-bit container at identical loudness, measured SQNR drops to $18.36\ \mathrm{dB}$, introducing audible gritty hiss during soft onset and offset segments.

With sampling rate and bit depth in hand, we can quantify the **bitrate gap** between raw waveforms and discrete audio tokens. For $C$-channel PCM and a discrete neural codec emitting $f_r$ frames/s across $Q$ codebooks (with $q$-th vocabulary size $V_q$), bitrates (using decimal `bps/kbps` for transmission rates and binary `KiB/MiB/GiB` for memory throughout this book) are:

$$\begin{aligned}
R_{\mathrm{PCM}} &= f_s \cdot B_{\mathrm{bit}} \cdot C\ \mathrm{bps},\\
R_{\mathrm{tok}} &= f_r \sum_{q=1}^{Q} \log_2 V_q\ \mathrm{bps}.
\end{aligned}\tag{0-3}$$

Concrete numbers highlight the compression scale. Mono $16\ \mathrm{kHz}$, $16\ \mathrm{bit}$ raw PCM runs at $16000 \times 16 = 256\ \mathrm{kbps}$.

By contrast, a modern $12.5\ \mathrm{Hz}$, $Q = 8$-stage codec with $V_q = 2048$ ($11\ \mathrm{bits}$ per stage) operates at just $12.5 \times 8 \times 11 = 1100\ \mathrm{bps} = 1.1\ \mathrm{kbps}$—a $232.7\times$ compression ratio.

**Decibel (dB) Scale and the Multi-Frame Averaging Trap**

Acoustic power spans six to ten orders of magnitude, so engineers use the base-10 logarithmic **decibel ($\mathrm{dB}$)** scale to turn products into sums. By definition, decibels always measure a **power (energy or variance) ratio**. Only when two signals share identical impedance so that $P \propto \lvert A\rvert^2$ does pulling the exponent $2$ out front turn the factor $10$ into $20$:

$$\begin{aligned}
\Delta L_{\mathrm{dB}} &= 10\log_{10}\!\left(\frac{P_2}{P_1}\right)
= 10\log_{10}\!\left(\frac{\lvert A_2\rvert^2}{\lvert A_1\rvert^2}\right)
= 20\log_{10}\!\left(\frac{\lvert A_2\rvert}{\lvert A_1\rvert}\right),\\
\frac{1}{N}\sum_{i=1}^{N} 10\log_{10} P_i
&= 10\log_{10}\!\left(\prod_{i=1}^{N} P_i\right)^{1/N}
\le 10\log_{10}\!\left(\frac{1}{N}\sum_{i=1}^{N} P_i\right).
\end{aligned}\tag{0-4}$$

Memorize two anchor conversions from Eq. (0-4): doubling power adds $10\log_{10} 2 \approx +3.0103\ \mathrm{dB}$, while doubling amplitude (quadrupling power) adds $20\log_{10} 2 \approx +6.0206\ \mathrm{dB}$ (Exercise `E00-01`).

The second line of Eq. (0-4) follows from the AM–GM inequality: **averaging decibels across frames computes the geometric mean of power, which is always less than or equal to the decibel value of the arithmetic mean power**.

Test this with two frames: $P_1 = 1$ ($0\ \mathrm{dB}$) and $P_2 = 100$ ($20\ \mathrm{dB}$). Averaging in dB gives $(0 + 20)/2 = 10.00\ \mathrm{dB}$, whereas true mean power $(1 + 100)/2 = 50.5$ corresponds to $10\log_{10}(50.5) \approx 17.03\ \mathrm{dB}$—a full $7.03\ \mathrm{dB}$ gap. Always sum power linearly before converting to dB for global utterance SNR; average per-frame dB only when explicitly computing segmental SNR (SegSNR).

**Failure Boundary**: Eq. (0-2) assumes no clipping and uniform uncorrelated error. At very low bit depths ($B_{\mathrm{bit}} \le 3$) or tiny amplitudes toggling across one or two levels around zero, quantization error correlates strongly with the signal and degrades into harsh harmonic distortion rather than stationary white noise.

<a name="sec-0-1-3"></a>

### 0.1.3 Real Dot Products, Cosine Similarity & Numerically Stable Softmax

In audio and language models, spectral frames, speaker embeddings, and text tokens are represented as $D$-dimensional real column vectors $\mathbf{a}, \mathbf{b} \in \mathbb{R}^D$. Directional alignment is measured by the **Euclidean dot product**, **$\ell_2$ norm**, and **cosine similarity**:

$$\begin{aligned}
\mathbf{a}^\top \mathbf{b} &= \sum_{d=1}^{D} a_d b_d = \|\mathbf{a}\|_2 \|\mathbf{b}\|_2 \cos\gamma,\\
\|\mathbf{a}\|_2 &= \sqrt{\mathbf{a}^\top \mathbf{a}}, \qquad
\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a}^\top \mathbf{b}}{\|\mathbf{a}\|_2 \|\mathbf{b}\|_2} \in [-1, 1].
\end{aligned}\tag{0-5}$$

While the dot product responds to both vector magnitude and angle $\gamma$, cosine similarity normalizes each vector onto the unit sphere, yielding scale invariance $\cos(\alpha \mathbf{a}, \mathbf{b}) = \cos(\mathbf{a}, \mathbf{b})$ for every $\alpha > 0$. This makes cosine similarity the standard metric for speaker verification (`SIM-o`) and cross-modal acoustic retrieval in Chapters 5–7.

When a language model scores a discrete vocabulary of size $V$ with unnormalized real **logits** $\mathbf{z} = [z_1, \dots, z_V]^\top \in \mathbb{R}^V$, we convert them into a valid probability distribution using a positive **temperature** $T_{\mathrm{temp}} > 0$ (global symbol `N5`): $p_k = \exp(z_k / T_{\mathrm{temp}}) / \sum_{j=1}^V \exp(z_j / T_{\mathrm{temp}})$.

In half precision (`float16` overflows near $65504$, where $\ln 65504 \approx 11.09$), any entry with $z_k / T_{\mathrm{temp}} > 12$ yields `inf` and causes `inf / inf = NaN`. Factoring out $\exp(z_{\max} / T_{\mathrm{temp}})$ with $z_{\max} = \max_j z_j$ proves exact **shift invariance**:

$$\begin{aligned}
p_k &= \frac{\exp(z_k / T_{\mathrm{temp}})}{\sum_{j=1}^{V} \exp(z_j / T_{\mathrm{temp}})}
= \frac{\exp(z_{\max} / T_{\mathrm{temp}}) \cdot \exp\bigl((z_k - z_{\max}) / T_{\mathrm{temp}}\bigr)}{\exp(z_{\max} / T_{\mathrm{temp}}) \cdot \sum_{j=1}^{V} \exp\bigl((z_j - z_{\max}) / T_{\mathrm{temp}}\bigr)} \\
&= \frac{\exp\bigl((z_k - z_{\max}) / T_{\mathrm{temp}}\bigr)}{\sum_{j=1}^{V} \exp\bigl((z_j - z_{\max}) / T_{\mathrm{temp}}\bigr)},\\
\operatorname{LSE}(\mathbf{z}) &= \ln \sum_{j=1}^{V} e^{z_j} = z_{\max} + \ln \sum_{j=1}^{V} e^{z_j - z_{\max}}.
\end{aligned}\tag{0-6}$$

In Eq. (0-6), every shifted exponent $(z_k - z_{\max}) / T_{\mathrm{temp}} \le 0$ maps into $(0, 1]$, with at least one term equal to $e^0 = 1$. The denominator is always at least $1$, preventing both overflow and division by zero.

Check the two temperature extremes:

- As $T_{\mathrm{temp}} \to 0^+$, every non-maximal gap $(z_k - z_{\max}) / T_{\mathrm{temp}} \to -\infty$, collapsing probability mass onto the deterministic `argmax` (one-hot distribution).
- As $T_{\mathrm{temp}} \to +\infty$, every exponent approaches $0$, yielding the uniform distribution $p_k = 1 / V$.

<a name="sec-0-1-4"></a>

### 0.1.4 Entropy, Cross-Entropy, KL Divergence, Perplexity & Anchor Calculation 0-1

Given discrete probability distributions, information theory measures prediction accuracy and distributional mismatch. Let $p = (p_1, \dots, p_V)$ be the ground-truth distribution and $q = (q_1, \dots, q_V)$ the model prediction, using natural logarithms $\ln$ by default (units in $\mathrm{nats}$; divide by $\ln 2$ to convert to $\mathrm{bits}$).

We define **Shannon entropy** $H(p)$ as intrinsic uncertainty, **cross-entropy** $H(p, q)$ as the average coding cost under model $q$, **KL divergence** $D_{\mathrm{KL}}(p \| q)$ as the excess coding cost, and **perplexity** ($\mathrm{PPL}$) as the exponential of mean negative log-likelihood:

$$\begin{aligned}
H(p) &= -\sum_{k=1}^{V} p_k \ln p_k, \qquad
H(p, q) = -\sum_{k=1}^{V} p_k \ln q_k,\\
D_{\mathrm{KL}}(p \| q) &= \sum_{k=1}^{V} p_k \ln \frac{p_k}{q_k} = H(p, q) - H(p) \ge 0,\\
\mathcal{L}_{\mathrm{CE}}(\mathbf{z}, y^*) &= -\ln q_{y^*} = \operatorname{LSE}(\mathbf{z}) - z_{y^*}, \qquad
\mathrm{PPL} = \exp\!\left(\bar{\mathcal{L}}_{\mathrm{CE}}\right).
\end{aligned}\tag{0-7}$$

We prove **Gibbs' inequality** $D_{\mathrm{KL}}(p \| q) \ge 0$ using elementary calculus. Define $g(u) = u - 1 - \ln u$ for $u > 0$, whose derivative is $g'(u) = 1 - 1/u$.

Because $g'(u) < 0$ on $(0, 1)$ and $g'(u) > 0$ on $(1, +\infty)$, $g$ attains its unique global minimum $g(1) = 0$ at $u = 1$. Thus $\ln u \le u - 1$ for all $u > 0$, with equality if and only if $u = 1$. Substituting $u = q_k / p_k$ over indices where $p_k > 0$ (assuming $q_k > 0$):

$$\begin{aligned}
-D_{\mathrm{KL}}(p \| q) &= \sum_{k:\,p_k > 0} p_k \ln \frac{q_k}{p_k}
\le \sum_{k:\,p_k > 0} p_k \left(\frac{q_k}{p_k} - 1\right) \\
&= \sum_{k:\,p_k > 0} q_k - \sum_{k:\,p_k > 0} p_k \le 1 - 1 = 0.
\end{aligned}$$

Multiplying by $-1$ establishes $D_{\mathrm{KL}}(p \| q) \ge 0$, with equality if and only if $q_k = p_k$ for all $k$. When the ground truth $p$ is fixed, minimizing cross-entropy $H(p, q)$ is therefore identical to minimizing $D_{\mathrm{KL}}(p \| q)$.

Crucially, KL divergence is **asymmetric**: in general $D_{\mathrm{KL}}(p \| q) \ne D_{\mathrm{KL}}(q \| p)$. Verify this with the binary pair from Exercise `E00-03`, $p = [0.8, 0.2]^\top$ and $q = [0.5, 0.5]^\top$:

- **Forward KL**: $D_{\mathrm{KL}}(p \| q) = 0.8 \ln(0.8 / 0.5) + 0.2 \ln(0.2 / 0.5) = 0.8 \ln 1.6 + 0.2 \ln 0.4 \approx 0.376003 - 0.183258 = 0.192745\ \mathrm{nats}$.
- **Reverse KL**: $D_{\mathrm{KL}}(q \| p) = 0.5 \ln(0.5 / 0.8) + 0.5 \ln(0.5 / 0.2) = 0.5 \ln(0.625 \times 2.5) = 0.5 \ln(1.5625) \approx 0.223144\ \mathrm{nats}$.

Perplexity $\mathrm{PPL}$ gives cross-entropy an immediate combinatorial interpretation: guessing uniformly among $K$ tokens yields $\mathcal{L}_{\mathrm{CE}} = -\ln(1/K) = \ln K$ and $\mathrm{PPL} = e^{\ln K} = K$. Thus $\mathrm{PPL}$ acts as the model's **effective branching factor** per step.

> **Anchor Calculation 0-1: 3-Token Stable Softmax, Temperature Scaling & Perplexity (matches `E00-02`)**
>
> Given vocabulary size $V = 3$, logits $\mathbf{z} = [2.0, 1.0, 0.0]^\top$, and ground-truth target index $0$ ($z_0 = 2.0$):
>
> 1. **Standard temperature $T_{\mathrm{temp}} = 1.0$**: Subtract $z_{\max} = 2.0$ to obtain $[0.0, -1.0, -2.0]^\top$. Exponentiating gives $[1.000000,\ 0.367879,\ 0.135335]^\top$ with sum $Z = 1.503215$. Normalizing yields $\mathbf{p} = [0.665241,\ 0.244728,\ 0.090031]^\top$, cross-entropy $\mathcal{L}_{\mathrm{CE}} = -\ln(0.665241) = \ln(1.503215) = 0.407606\ \mathrm{nats}$, perplexity $\mathrm{PPL} = e^{0.407606} = 1.503215$ (exactly equal to the shifted partition sum $Z$), and entropy $H(p) = 0.832396\ \mathrm{nats}$. Adding $1000.0$ to every logit and subtracting $z_{\max} = 1002.0$ via Eq. (0-6) yields a probability discrepancy of strictly $0.0$.
> 2. **Low temperature $T_{\mathrm{temp}} = 0.5$**: Scaled shifted logits are $[0.0, -2.0, -4.0]^\top$, exponentials $[1.000000,\ 0.135335,\ 0.018316]^\top$, sum $1.153651$, giving $\mathbf{p} = [0.866813,\ 0.117310,\ 0.015876]^\top$, $\mathcal{L}_{\mathrm{CE}} = 0.142932\ \mathrm{nats}$, $\mathrm{PPL} = 1.153651$, and $H(p) = 0.441057\ \mathrm{nats}$.
> 3. **High temperature $T_{\mathrm{temp}} = 2.0$**: Scaled shifted logits are $[0.0, -0.5, -1.0]^\top$, exponentials $[1.000000,\ 0.606531,\ 0.367879]^\top$, sum $1.974410$, giving $\mathbf{p} = [0.506480,\ 0.307196,\ 0.186324]^\top$, $\mathcal{L}_{\mathrm{CE}} = 0.680270\ \mathrm{nats}$, $\mathrm{PPL} = 1.974410$, and $H(p) = 1.020191\ \mathrm{nats}$.

**Failure Boundary**: Omitting max-subtraction on `float16` logits causes a single large outlier to trigger exponential overflow and `NaN` gradients. Similarly, evaluating $D_{\mathrm{KL}}(p \| q)$ whenever $q_k = 0$ at any index with $p_k > 0$ diverges to $+\infty$; production implementations clip probabilities or work directly in log-softmax space.

---

<a name="sec-0-2"></a>

## 0.2 Gate 1B: Time–Frequency Analysis, Conv Receptive Fields, Attention & Time-Aligned RoPE

Gate 1A covered waveform digitization and discrete probability. Audio language models, however, do not feed tens of thousands of raw samples per second into a Transformer.

Instead, they compress waveforms into compact frame sequences via time–frequency transforms or 1D strided convolutions, then process those frames with attention and rotary positional embeddings. We build these four mechanisms in strict linear order.

<a name="sec-0-2-1"></a>

### 0.2.1 Complex Phasors, DFT, STFT & Hann COLA Perfect Reconstruction

Tracking both amplitude and initial phase of a sinusoid using real trigonometric identities quickly grows cumbersome. Introducing the imaginary unit $\mathrm{j} = \sqrt{-1}$ (written upright $\mathrm{j}$ throughout to distinguish it from indices $i, j$), Euler's identity $e^{\mathrm{j}\phi} = \cos\phi + \mathrm{j}\sin\phi$ packages rotating phase on the unit circle into a single complex phasor.

For a finite discrete signal $x[0], \dots, x[N-1]$ of length $N$, the **Discrete Fourier Transform (DFT)** projects the signal onto $N$ equally spaced complex exponentials, while the inverse DFT (IDFT) recombines them in the time domain:

$$\begin{aligned}
X[k] &= \sum_{n=0}^{N-1} x[n]\, e^{-\mathrm{j} 2\pi k n / N}, \qquad
x[n] = \frac{1}{N} \sum_{k=0}^{N-1} X[k]\, e^{+\mathrm{j} 2\pi k n / N},\\
\sum_{n=0}^{N-1} \lvert x[n]\rvert^2 &= \frac{1}{N} \sum_{k=0}^{N-1} \lvert X[k]\rvert^2 \quad \text{(Parseval identity)},\\
X[N - k] &= X^*[k] \quad (\text{for real } x[n],\ k = 1, \dots, N-1).
\end{aligned}\tag{0-8}$$

We prove Parseval's energy conservation identity without skipping steps. First check root-of-unity orthogonality: for any integer $m$, if $N \mid m$ then $\sum_{k=0}^{N-1} e^{\mathrm{j}2\pi k m / N} = N$.

If $N \nmid m$, the sum is a geometric series with ratio $r = e^{\mathrm{j}2\pi m / N} \ne 1$, giving $(1 - r^N)/(1 - r) = (1 - e^{\mathrm{j}2\pi m})/(1 - r) = 0$. Substituting $\lvert X[k]\rvert^2 = X[k] X^*[k]$ and exchanging summation order gives:

$$\begin{aligned}
\frac{1}{N}\sum_{k=0}^{N-1} \lvert X[k]\rvert^2
&= \frac{1}{N}\sum_{k=0}^{N-1} \left(\sum_{n=0}^{N-1} x[n] e^{-\mathrm{j}2\pi kn / N}\right) \left(\sum_{m=0}^{N-1} x^*[m] e^{+\mathrm{j}2\pi km / N}\right) \\
&= \sum_{n=0}^{N-1}\sum_{m=0}^{N-1} x[n] x^*[m] \left(\frac{1}{N}\sum_{k=0}^{N-1} e^{\mathrm{j}2\pi k(m-n)/N}\right)
= \sum_{n=0}^{N-1} \lvert x[n]\rvert^2.
\end{aligned}$$

For conjugate symmetry, whenever $x[n] \in \mathbb{R}$, we have $X[N-k] = \sum_n x[n] e^{-\mathrm{j}2\pi(N-k)n/N} = \sum_n x[n] e^{+\mathrm{j}2\pi kn/N} = X^*[k]$. The upper half of the spectrum carries no new information, so a real FFT (`rfft`) retains only $N_{\mathrm{fft}} / 2 + 1$ non-negative bins (e.g., $201$ bins for $N_{\mathrm{fft}} = 400$; Exercise `E00-04`).

Speech is strongly **non-stationary**: glottal voicing, vowel formants, and fricatives shift every tens of milliseconds, so a single global DFT erases when each sound occurred. The **Short-Time Fourier Transform (STFT)** resolves this by slicing the signal with a local window $w[m]$ of length $N_{\mathrm{win}}$, advancing by hop size $H$, and computing an $N_{\mathrm{fft}}$-point DFT per frame.

Using frame index $\ell$, frequency bin $k$ (global symbol `N1`), and a periodic (DFT-even) Hann window:

$$\begin{aligned}
w[m] &= 0.5 - 0.5\cos\!\left(\frac{2\pi m}{N_{\mathrm{win}}}\right), \qquad m = 0, 1, \dots, N_{\mathrm{win}} - 1,\\
X[k, \ell] &= \sum_{m=0}^{N_{\mathrm{win}} - 1} x[\ell H + m]\, w[m]\, e^{-\mathrm{j} 2\pi k m / N_{\mathrm{fft}}},\\
\hat{x}[n] &= \frac{\sum_{\ell} w[n - \ell H]\, \tilde{x}_\ell[n - \ell H]}{\sum_{\ell} w^2[n - \ell H]}, \qquad
\tilde{x}_\ell[m] = \frac{1}{N_{\mathrm{fft}}} \sum_{k=0}^{N_{\mathrm{fft}}-1} X[k, \ell]\, e^{+\mathrm{j} 2\pi k m / N_{\mathrm{fft}}}.
\end{aligned}\tag{0-9}$$

Why can a window not be simultaneously ultra-short and ultra-narrow in frequency? The **time–frequency uncertainty principle** enforces a fundamental lower bound $\Delta t \cdot \Delta f \ge \frac{1}{4\pi}$: short windows pinpoint transients in time ($\Delta t$ small) but widen spectral main lobes ($\Delta f$ large), whereas long windows do the reverse.

Classical speech modeling settles on a $25\ \mathrm{ms}$ window with a $10\ \mathrm{ms}$ hop. At $16\ \mathrm{kHz}$, this corresponds exactly to $N_{\mathrm{win}} = 400$, $H = 160$, and a $100\ \mathrm{Hz}$ frame rate.

![Figure 89: STFT time-frequency uncertainty trade-off with short-window vs. long-window tiling](../figures_en/fig89_concept_stft_uncertainty.png)

Compare the two time–frequency tilings in Figure 89:

- **Wideband spectrogram (short window)**: Narrow time cells and wide frequency cells clearly resolve plosive bursts and glottal pitch pulses, while blending adjacent harmonics into broad bands.
- **Narrowband spectrogram (long window)**: Fine frequency cells and wide time cells separate the fundamental frequency and its harmonics individually, while smearing brief consonant boundaries along time.

Now prove that weighted overlap-add (WOLA) in line 3 of Eq. (0-9) satisfies **Constant Overlap-Add (COLA) perfect reconstruction**. When complex spectra $X[k, \ell]$ are unmodified, the IDFT exactly recovers each windowed frame $\tilde{x}_\ell[m] = x[\ell H + m]\, w[m]$ for $0 \le m < N_{\mathrm{win}}$. Substituting into the numerator of $\hat{x}[n]$ gives:

$$\sum_{\ell} w[n - \ell H]\, \tilde{x}_\ell[n - \ell H]
= \sum_{\ell} w[n - \ell H] \cdot \bigl(x[n]\, w[n - \ell H]\bigr)
= x[n] \sum_{\ell} w^2[n - \ell H].$$

Whenever the squared-window sum $W_2[n] = \sum_\ell w^2[n - \ell H] > 0$, $W_2[n]$ cancels identically, yielding $\hat{x}[n] = x[n]$. Comparing unsquared vs. squared Hann sums at $50\%$ overlap ($H = N_{\mathrm{win}} / 2$), where two frames separated by phase $\pi$ cover every interior sample:

$$\begin{aligned}
w[m] + w\!\left[m + \frac{N_{\mathrm{win}}}{2}\right] &= \left(0.5 - 0.5\cos\phi\right) + \left(0.5 - 0.5\cos(\phi + \pi)\right) = 1,\\
w^2[m] + w^2\!\left[m + \frac{N_{\mathrm{win}}}{2}\right] &= 0.5 + 0.5\cos^2\phi = 0.75 + 0.25\cos(2\phi) \in [0.5, 1.0].
\end{aligned}$$

Thus $50\%$ overlap satisfies strict constant COLA only for the **unsquared** Hann window ($\sum w = 1$), whereas the **squared** Hann sum oscillates across $[0.5, 1.0]$ (mean $0.75$, still strictly positive so Eq. (0-9)'s division by $W_2[n]$ stays lossless). Only at $75\%$ overlap ($H = N_{\mathrm{win}} / 4$), where four frames offset by $\pi / 2$ satisfy $\cos^2\phi + \cos^2(\phi + \pi/2) = 1$ and $\cos\phi + \cos(\phi + \pi) = 0$, does the squared sum equal an exact constant $W_2[n] = \frac{3}{2} = 1.50$. In Exercise `E00-04` ($N_{\mathrm{win}} = N_{\mathrm{fft}} = 400$, $H = 160$), normalizing by $W_2[n]$ keeps maximum interior error at $6.66 \times 10^{-16}$—double-precision machine epsilon.

**Failure Boundary**: Perfect reconstruction in Eq. (0-9) holds only when both magnitude and phase are preserved and boundary frames provide full overlap. Modifying magnitudes nonlinearly while reusing original phases introduces cross-frame phase conflicts, so the inverted waveform no longer matches the target magnitude spectrogram.

<a name="sec-0-2-2"></a>

### 0.2.2 Mel Scale (HTK vs. Slaney), Triangular Filterbanks & Phase Erasure

Human cochlear frequency resolution is nonlinear: listeners easily distinguish $200\ \mathrm{Hz}$ from $300\ \mathrm{Hz}$, yet barely tell $5200\ \mathrm{Hz}$ from $5300\ \mathrm{Hz}$. The **Mel scale** warps physical frequency $f$ toward perceptual pitch spacing.

In practice, two incompatible Mel conventions coexist across open-source ecosystems, and mixing them causes silent regressions during model transfer:

- **HTK formula** (purely logarithmic curve, used in [`math_foundations.py`](../codes/chapters/ch00/core/math_foundations.py) and `torchaudio`'s default): applies one smooth logarithmic warp across all frequencies.
- **Slaney formula** (piecewise linear + logarithmic, default in `librosa` and Whisper's front-end): maps linearly below $1000\ \mathrm{Hz}$ and logarithmically above $1000\ \mathrm{Hz}$, typically paired with area-normalized triangular filters.

Both mappings and the complete log-Mel spectrogram computation $\mathbf{M}_{\mathrm{mel}} \in \mathbb{R}^{B_{\mathrm{mel}} \times L}$ (global symbol `N3`) are:

$$\begin{aligned}
m_{\mathrm{HTK}}(f) &= 2595\log_{10}\!\left(1 + \frac{f}{700}\right), \qquad
f_{\mathrm{HTK}}(m) = 700\left(10^{m / 2595} - 1\right),\\
m_{\mathrm{Slaney}}(f) &= \begin{cases}
\dfrac{3f}{200}, & f < 1000\ \mathrm{Hz}, \\[6pt]
15 + \dfrac{27}{\ln(6.4)}\ln\!\left(\dfrac{f}{1000}\right), & f \ge 1000\ \mathrm{Hz},
\end{cases}\\
\mathbf{M}_{\mathrm{mel}} &= \ln\!\left(\max\!\left(\mathbf{W}_{\mathrm{mel}}\,\lvert \mathbf{X}\rvert^2,\ \varepsilon\right)\right),
\qquad \mathbf{W}_{\mathrm{mel}} \in \mathbb{R}^{B_{\mathrm{mel}} \times (N_{\mathrm{fft}}/2 + 1)}.
\end{aligned}\tag{0-10}$$

Evaluating four frequencies makes the mismatch obvious. At $500$, $1000$, $4000$, and $8000\ \mathrm{Hz}$, HTK yields $607.45$, $999.99$, $2146.06$, and $2840.02$, whereas Slaney yields $7.50$, $15.00$, $35.16$, and $45.25$. Splitting 80 triangular filters evenly on each scale produces noticeably different center frequencies and high-frequency weights.

Notice two irreversible information losses in $\mathbf{W}_{\mathrm{mel}} \lvert \mathbf{X}\rvert^2$. First, computing the power spectrum $\lvert X[k, \ell]\rvert^2 = (\operatorname{Re} X[k,\ell])^2 + (\operatorname{Im} X[k,\ell])^2$ **erases complex phase $\angle X[k, \ell]$** completely.

Second, the non-negative filterbank matrix $\mathbf{W}_{\mathrm{mel}}$ projects $201$ linear bins ($N_{\mathrm{fft}} = 400$) down to $80$ Mel bands (Exercise `E00-05`), an underdetermined compression. Log-Mel spectrograms therefore excel as inputs for recognition and understanding encoders, yet **cannot be linearly inverted back to waveforms**—the mathematical reason Chapters 3 and 6 require neural vocoders.

![Figure 2: Periodic Hann squared-window overlap-add (COLA/WOLA), 40-band HTK Mel filterbank, and log-Mel spectrogram](../figures_en/fig02_ch00_stft_cola_mel.png)

Check three features when reading Figure 2:

- **Left panel (periodic Hann squared-window sum & reconstruction)**: $75\%$ overlap ($H = 100$) stays strictly constant at $1.50$, whereas $50\%$ overlap ($H = 200$) oscillates across $[0.5, 1.0]$ (mean $0.75$) while remaining strictly positive; dividing by the squared-window sum gives machine-zero interior STFT→ISTFT RMS error at $60\%$ overlap ($H = 160$).
- **Middle panel (40-band HTK triangular Mel filterbank)**: Low-frequency triangles are narrow and dense to resolve formants, while high-frequency ones widen to mirror cochlear log compression.
- **Right panel (four-vowel log-Mel spectrogram)**: Displays bright `/a/`, `/i/`, `/u/`, `/e/` formant trajectories on the $100\ \mathrm{Hz}$ temporal grid induced by a $10\ \mathrm{ms}$ hop.

**Failure Boundary**: When porting a pretrained audio encoder across codebases, switching accidentally from Slaney area-normalized filters and clipped $\log_{10}$ to unnormalized HTK filters and $\ln$ shifts high-frequency channels by several standard deviations, sharply degrading ASR word error rate.

<a name="sec-0-2-3"></a>

### 0.2.3 1D Strided Convolutions, Dilation, Causal Padding & Receptive Field Recurrence

Alongside handcrafted STFT/Mel front-ends, self-supervised speech encoders (such as wav2vec 2.0) and neural audio codecs (such as Mimi) commonly stack **1D strided convolutions** directly on raw waveforms to produce low-frame-rate latent sequences.

Let layer $l$ have kernel width $k_l$, stride $s_l$, dilation $d_l$, and input $\mathbf{u}^{(l-1)}$. Streaming systems cannot peek at future samples, so they apply **left-only causal padding** of $(k_l - 1) d_l$ zeros on the left and $0$ on the right.

The span of raw input samples influencing a single layer-$l$ output step is its **receptive field** $R_l$, while the raw-sample spacing between adjacent layer-$l$ outputs is its **cumulative stride** $S_l$.

We derive the $(S_l, R_l)$ recurrence cleanly. At layer $0$ (raw waveform), each sample sees only itself, so $R_0 = 1$ and $S_0 = 1$. After $l - 1$ layers, neighboring features sit $S_{l-1}$ raw samples apart and each spans $R_{l-1}$ raw samples.

Layer $l$ reads $k_l$ positions spaced by $d_l$ on $\mathbf{u}^{(l-1)}$, so its first and last taps span $(k_l - 1) d_l$ steps of layer $l - 1$—an extra $(k_l - 1) d_l S_{l-1}$ raw samples. Combining the outer coverage yields the exact recurrence:

$$\begin{aligned}
y_t^{(l)} &= \sum_{m=0}^{k_l - 1} w_m^{(l)}\, u^{(l-1)}_{\,s_l t - d_l m} \quad (\text{causal 1D convolution}),\\
S_0 &= 1, \qquad R_0 = 1,\\
R_l &= R_{l-1} + (k_l - 1)\, d_l\, S_{l-1}, \qquad S_l = S_{l-1} \cdot s_l = \prod_{j=1}^{l} s_j.
\end{aligned}\tag{0-11}$$

Check two boundary limits: if every layer is pointwise ($k_l = 1$), then $(k_l - 1) = 0$ and $R_l = 1$ forever, preventing temporal aggregation; for a single layer with $k_1 = 10, d_1 = 1$, $R_1 = 1 + 9 \times 1 \times 1 = 10$, matching the kernel width.

Now apply Eq. (0-11) layer by layer to two flagship audio architectures (matching Exercises `E00-06` and `E00-07`):

**Case A: wav2vec 2.0 seven-layer convolutional front-end ($f_s = 16\ \mathrm{kHz}$, all $d_l = 1$)**

| Layer $l$ | $(k_l, s_l, d_l)$ | Recurrence $R_l = R_{l-1} + (k_l - 1) d_l S_{l-1}$ | Cumulative Stride $S_l$ (ms) | Receptive Field $R_l$ (ms) |
|---|---|---|---|---|
| $1$ | $(10, 5, 1)$ | $1 + 9 \times 1 \times 1 = 10$ | $5$ ($0.31$) | $10$ ($0.62$) |
| $2$ | $(3, 2, 1)$ | $10 + 2 \times 1 \times 5 = 20$ | $10$ ($0.62$) | $20$ ($1.25$) |
| $3$ | $(3, 2, 1)$ | $20 + 2 \times 1 \times 10 = 40$ | $20$ ($1.25$) | $40$ ($2.50$) |
| $4$ | $(3, 2, 1)$ | $40 + 2 \times 1 \times 20 = 80$ | $40$ ($2.50$) | $80$ ($5.00$) |
| $5$ | $(3, 2, 1)$ | $80 + 2 \times 1 \times 40 = 160$ | $80$ ($5.00$) | $160$ ($10.00$) |
| $6$ | $(2, 2, 1)$ | $160 + 1 \times 1 \times 80 = 240$ | $160$ ($10.00$) | $240$ ($15.00$) |
| $7$ | $(2, 2, 1)$ | $240 + 1 \times 1 \times 160 = \mathbf{400}$ | $\mathbf{320}$ ($\mathbf{20.00}$) | $\mathbf{400}$ ($\mathbf{25.00}$) |

Notice how cleanly this pure-convolutional stack lands on a $20\ \mathrm{ms}$ hop ($f_r = 16000 / 320 = 50\ \mathrm{Hz}$) and a $25\ \mathrm{ms}$ receptive field—precisely matching classical short-time speech analysis windows.

**Case B: Mimi SEANet five-stage downsampling backbone ($f_s = 24\ \mathrm{kHz}$, all $d_l = 1$)**

| Layer $l$ | $(k_l, s_l, d_l)$ | Recurrence $R_l = R_{l-1} + (k_l - 1) d_l S_{l-1}$ | Cumulative Stride $S_l$ (ms) | Receptive Field $R_l$ (ms) |
|---|---|---|---|---|
| $1$ | $(8, 4, 1)$ | $1 + 7 \times 1 \times 1 = 8$ | $4$ ($0.17$) | $8$ ($0.33$) |
| $2$ | $(10, 5, 1)$ | $8 + 9 \times 1 \times 4 = 44$ | $20$ ($0.83$) | $44$ ($1.83$) |
| $3$ | $(12, 6, 1)$ | $44 + 11 \times 1 \times 20 = 264$ | $120$ ($5.00$) | $264$ ($11.00$) |
| $4$ | $(16, 8, 1)$ | $264 + 15 \times 1 \times 120 = 2064$ | $960$ ($40.00$) | $2064$ ($86.00$) |
| $5$ | $(4, 2, 1)$ | $2064 + 3 \times 1 \times 960 = \mathbf{4944}$ | $\mathbf{1920}$ ($\mathbf{80.00}$) | $\mathbf{4944}$ ($\mathbf{206.00}$) |

Multiplying all five strides yields $4 \times 5 \times 6 \times 8 \times 2 = 1920$, compressing $24\ \mathrm{kHz}$ audio straight down to $f_r = 24000 / 1920 = 12.5\ \mathrm{Hz}$ ($80\ \mathrm{ms}$ per frame) with a $4944$-sample ($206.0\ \mathrm{ms}$) receptive field spanning a full syllable transition.

![Figure 3: Multi-stage convolutional receptive field scaling and mainstream audio front-end comparison](../figures_en/fig03_ch00_conv_rf_scaling.png)

In Figure 3, compare both panels: the left panel contrasts strided downsampling (HuBERT 7-CNN) against dilated convolutions, showing how large late-stage strides $S_{l-1}$ amplify each kernel tap into tens of milliseconds; the right panel compares frame stride and local receptive field across six mainstream front-ends (such as EnCodec-24k at $29.0\ \mathrm{ms}$, AuT at $165\ \mathrm{ms}$, and Mimi at $206\ \mathrm{ms}$). Causal left padding places the entire receptive field in the past (zero lookahead latency), whereas symmetric non-causal padding incurs roughly $R_L / 2$ of algorithmic lookahead.

**Failure Boundary**: In a streaming codec, accidentally using symmetric padding on even one residual branch leaks future frames, breaking strict causality and causing chunk-by-chunk streaming inference to drift systematically from offline full-utterance inference.

<a name="sec-0-2-4"></a>

### 0.2.4 Scaled Dot-Product Attention, Cross-Attention, GQA, Causal Masks & KV Memory

A 1D convolution views only a fixed local window, whereas a proper noun spoken at second $1$ may dictate semantics or prosodic stress at second $8$. **Scaled dot-product attention** lets any two sequence positions exchange information directly by matching queries against keys to form weighted averages of values.

Given queries $\mathbf{Q} \in \mathbb{R}^{T_q \times d_k}$, keys $\mathbf{K} \in \mathbb{R}^{T_k \times d_k}$, values $\mathbf{V} \in \mathbb{R}^{T_k \times d_v}$, and an additive mask $\mathbf{M} \in \mathbb{R}^{T_q \times T_k}$, attention is defined as:

$$\begin{aligned}
\mathbf{A} &= \operatorname{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} + \mathbf{M}\right) \in \mathbb{R}^{T_q \times T_k},\\
\operatorname{Attn}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) &= \mathbf{A}\,\mathbf{V} \in \mathbb{R}^{T_q \times d_v},\\
M_{t, s}^{\mathrm{causal}} &= \begin{cases}
0, & s \le t, \\
-\infty, & s > t.
\end{cases}
\end{aligned}\tag{0-12}$$

Why is the $1 / \sqrt{d_k}$ scaling factor indispensable? Suppose components of $\mathbf{q}, \mathbf{k} \in \mathbb{R}^{d_k}$ are independent with mean $0$ and variance $1$.

For each coordinate $j$, $\mathbb{E}[q_j k_j] = 0$ and $\operatorname{Var}(q_j k_j) = \mathbb{E}[q_j^2]\mathbb{E}[k_j^2] = 1$. Summing across $d_k$ independent coordinates yields $\operatorname{Var}(\mathbf{q}^\top \mathbf{k}) = d_k$ and standard deviation $\sqrt{d_k}$.

Without dividing by $\sqrt{d_k}$, a head dimension of $d_k = 128$ routinely produces dot products near $\pm 20$, saturating Softmax onto a single entry and driving gradients toward zero. Dividing by $\sqrt{d_k}$ restores unit variance $\operatorname{Var}(\mathbf{q}^\top \mathbf{k} / \sqrt{d_k}) = 1$, keeping Softmax in its responsive regime.

Eq. (0-12) unifies the two core attention patterns used in audio foundation models:

- **Self-Attention**: $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ project from the same sequence ($T_q = T_k = T$). Autoregressive generation adds $M_{t,s}^{\mathrm{causal}}$ so future positions $s > t$ receive weight $e^{-\infty} = 0$, blocking future leakage; streaming encoders frequently adopt chunk-causal masks (bidirectional inside each chunk, causal across chunks).
- **Cross-Attention**: $\mathbf{Q} \in \mathbb{R}^{T_q \times d_k}$ comes from the decoder sequence (e.g., text tokens) while $\mathbf{K}, \mathbf{V}$ come from the encoder sequence (e.g., acoustic frames). Their lengths need not match ($T_q \ne T_k$), providing the alignment bridge in encoder–decoder ASR (Whisper) and TTS models.

Verify causal attention by hand with Exercise `E00-08`. Set $\mathbf{Q} = \mathbf{K} = \mathbf{I}_2$ ($d_k = 2$) and $\mathbf{V} = \begin{bmatrix}10 & 0\\ 0 & 20\end{bmatrix}$. The scaled score matrix is $\mathbf{Q}\mathbf{K}^\top / \sqrt{2} = \begin{bmatrix}0.7071 & 0\\ 0 & 0.7071\end{bmatrix}$, and the causal mask sets the upper-right entry to $-\infty$:

- Row $0$ sees only itself: $a_{0,0} = 1.0$, $a_{0,1} = 0.0$, giving output row $0$ equal to $1.0 \times [10, 0] = [10.0, 0.0]$.
- Row $1$ sees positions $0$ and $1$: logits are $[0, 1/\sqrt{2}] \approx [0, 0.707107]$, yielding $a_{1,0} = \frac{1}{1 + e^{0.707107}} = 0.330238$, $a_{1,1} = 0.669762$, and weighted output $[3.302385,\ 13.395231]$.

**Grouped-Query Attention (GQA) and KV-Cache Memory Formula**

In Multi-Head Attention (MHA), all $H_q$ query heads maintain separate key and value heads ($H_{\mathrm{kv}} = H_q$). During autoregressive decoding, past $\mathbf{K}, \mathbf{V}$ tensors stay resident in GPU memory as the **KV cache** to avoid recomputation; on long audio sequences, MHA KV caches quickly saturate memory bandwidth.

**Grouped-Query Attention (GQA)** divides $H_q$ query heads evenly into $H_{\mathrm{kv}}$ groups (with $H_{\mathrm{kv}} \mid H_q$), so each group of $g = H_q / H_{\mathrm{kv}}$ query heads shares one key head and one value head.

Setting $H_{\mathrm{kv}} = H_q$ recovers standard MHA, while $H_{\mathrm{kv}} = 1$ yields Multi-Query Attention (MQA). For an $L$-layer backbone at batch size $B$, sequence length $S$, head dimension $d_h$, and $b_{\mathrm{elem}}$ bytes per element, the head routing and exact KV-cache footprint are:

$$\begin{aligned}
\operatorname{head}_h &= \operatorname{Attn}\!\left(\mathbf{Q}_h,\ \mathbf{K}_{\lfloor h / g \rfloor},\ \mathbf{V}_{\lfloor h / g \rfloor}\right),
\qquad h \in \{0, \dots, H_q - 1\},\ g = \frac{H_q}{H_{\mathrm{kv}}},\\
\mathrm{Mem}_{\mathrm{KV}} &= 2 \cdot L \cdot B \cdot H_{\mathrm{kv}} \cdot S \cdot d_h \cdot b_{\mathrm{elem}}\ \mathrm{bytes}.
\end{aligned}\tag{0-13}$$

The factor of $2$ accounts for storing both keys and values. Checking Exercise `E00-09`: with $H_q = 4, H_{\mathrm{kv}} = 2$ ($g = 2$), query heads $0, 1$ read KV head $0$ (output $1.0$) while query heads $2, 3$ read KV head $1$ (output $5.0$).

Substituting $L = 32, B = 1, H_{\mathrm{kv}} = 8, S = 4096, d_h = 128, b_{\mathrm{elem}} = 2$ (BF16/FP16) yields $\mathrm{Mem}_{\mathrm{KV}} = 2 \times 32 \times 1 \times 8 \times 4096 \times 128 \times 2 = 536{,}870{,}912\ \mathrm{bytes} = 512.00\ \mathrm{MiB}$.

Now evaluate a realistic 7B-class GQA backbone ($L = 28, H_{\mathrm{kv}} = 4, d_h = 128, b_{\mathrm{elem}} = 2$), where each token consumes $2 \times 28 \times 4 \times 128 \times 2 = 57{,}344\ \mathrm{bytes} = 56.0\ \mathrm{KiB}$. For a $5$-minute ($300\ \mathrm{s}$) utterance:

| Representation | Frame Rate | 5-Min Total Steps $S$ | Single-Stream KV Cache ($\mathrm{MiB}$) | Multiple vs. Text |
|---|---|---|---|---|
| Log-Mel spectrogram | $100\ \mathrm{Hz}$ | $30{,}000$ | $1640.62\ \mathrm{MiB}$ | $33.3\times$ |
| $25\ \mathrm{Hz}$ audio tokens | $25\ \mathrm{Hz}$ | $7{,}500$ | $410.16\ \mathrm{MiB}$ | $8.3\times$ |
| $12.5\ \mathrm{Hz}$ low-rate codec | $12.5\ \mathrm{Hz}$ | $3{,}750$ | $205.08\ \mathrm{MiB}$ | $4.2\times$ |
| Spoken text transcript | $\approx 3\ \mathrm{Hz}$ | $900$ | $49.22\ \mathrm{MiB}$ | $1.0\times$ |

This table draws a direct causal line linking the Chapter 1 rate mismatch, Chapter 3 $12.5\ \mathrm{Hz}$ codecs, and Chapter 12 serving memory bottlenecks.

![Figure 90: Causal attention mask structure and Grouped-Query Attention (GQA) head sharing](../figures_en/fig90_concept_causal_gqa.png)

Figure 90 contrasts both ideas: on the left, the additive causal mask $M_{\mathrm{causal}}$ sets allowed lower-triangular entries to $0$ and future upper-triangular entries to $-\infty$; on the right, groups of query heads converge onto shared KV slots, shrinking cache memory by the factor $H_{\mathrm{kv}} / H_q$.

**Failure Boundary**: Dense self-attention scales as $O(S^2)$ in compute while KV caches grow linearly with $S$ and concurrency $B$. Feeding tens of minutes of uncompressed $100\ \mathrm{Hz}$ Mel frames into global self-attention quickly breaches single-GPU memory and time-to-first-token limits.

<a name="sec-0-2-5"></a>

### 0.2.5 1D Rotary Positional Embeddings (RoPE), 3D TMRoPE & Anchor Calculation 0-2

Inspect Eq. (0-12): permuting the input sequence merely permutes the output rows identically without changing any attention weights. This property—**permutation equivariance**—means attention has no built-in sense of order, yet temporal ordering is everything in speech and video.

**1D Rotary Positional Embedding (RoPE)** encodes order without adding vectors to features. It splits an even-dimensional vector $\mathbf{x} \in \mathbb{R}^d$ into $d / 2$ two-dimensional planes, rotating plane $j \in \{0, 1, \dots, d/2 - 1\}$ by angle $m \theta_j$ at angular frequency $\theta_j = \mathrm{base}^{-2j/d}$ (default $\mathrm{base} = 10000$) for position index $m$:

$$\begin{aligned}
\mathbf{R}(\phi) &= \begin{bmatrix} \cos\phi & -\sin\phi \\ \sin\phi & \cos\phi \end{bmatrix},
\qquad \theta_j = \mathrm{base}^{-2j / d},\\
\bigl(\mathbf{R}_m \mathbf{x}\bigr)_{2j : 2j+1} &= \mathbf{R}(m \theta_j) \begin{bmatrix} x_{2j} \\ x_{2j+1} \end{bmatrix}
= \begin{bmatrix} x_{2j}\cos(m\theta_j) - x_{2j+1}\sin(m\theta_j) \\ x_{2j}\sin(m\theta_j) + x_{2j+1}\cos(m\theta_j) \end{bmatrix}.
\end{aligned}$$

RoPE's central elegance is **relative-shift invariance**: rotating a query at position $m$ and a key at position $n$ produces an inner product depending solely on the displacement $(n - m)$, never on absolute positions $m$ or $n$.

We prove this directly via $2 \times 2$ matrix multiplication. Within plane $j$, write $\alpha = m\theta_j$ and $\beta = n\theta_j$:

$$\begin{aligned}
\mathbf{R}(\alpha)^\top \mathbf{R}(\beta)
&= \begin{bmatrix} \cos\alpha & \sin\alpha \\ -\sin\alpha & \cos\alpha \end{bmatrix}
   \begin{bmatrix} \cos\beta & -\sin\beta \\ \sin\beta & \cos\beta \end{bmatrix} \\
&= \begin{bmatrix}
\cos\alpha\cos\beta + \sin\alpha\sin\beta & -\cos\alpha\sin\beta + \sin\alpha\cos\beta \\
-\sin\alpha\cos\beta + \cos\alpha\sin\beta & \sin\alpha\sin\beta + \cos\alpha\cos\beta
\end{bmatrix} \\
&= \begin{bmatrix} \cos(\beta - \alpha) & -\sin(\beta - \alpha) \\ \sin(\beta - \alpha) & \cos(\beta - \alpha) \end{bmatrix}
= \mathbf{R}\bigl((n - m)\theta_j\bigr).
\end{aligned}\tag{0-14}$$

Line 2 to line 3 applies the angle-difference identities $\cos(\beta - \alpha) = \cos\alpha\cos\beta + \sin\alpha\sin\beta$ and $\sin(\beta - \alpha) = \sin\beta\cos\alpha - \cos\beta\sin\alpha$.

Summing over all $d / 2$ planes gives $\langle \mathbf{R}_m \mathbf{q}, \mathbf{R}_n \mathbf{k} \rangle = \sum_{j=0}^{d/2 - 1} \mathbf{q}^{(j)\top} \mathbf{R}\bigl((n - m)\theta_j\bigr) \mathbf{k}^{(j)}$, depending exclusively on $(n - m)$. Because $\mathbf{R}(\phi)$ is orthogonal, rotation also preserves vector norm: $\|\mathbf{R}_m \mathbf{x}\|_2 = \|\mathbf{x}\|_2$.

**3D Time-Aligned Multimodal RoPE (TMRoPE) and Abstract Wall-Clock Ticks**

Native omni-modal models (such as the Qwen-Omni family analyzed in Chapter 4) face a synchronization dilemma under plain 1D indexing. Audio runs at $25\ \mathrm{Hz}$, video runs at $2\ \mathrm{fps}$ (with 2D spatial height $H$ and width $W$ grids), and text tokens carry no physical clock.

Concatenating all modalities along a single 1D index causes the index distance between lip motion and its matching speech frame to drift unpredictably with resolution and speaking rate.

**3D Time-Aligned RoPE (TMRoPE)** partitions the $d/2$ rotary pairs into separate temporal ($T$), height ($H$), and width ($W$) subspaces, anchoring the $T$-axis to a shared **abstract physical wall-clock tick** $\Delta_{\mathrm{tick}}$ (e.g., $40\ \mathrm{ms}$ per tick):

$$\begin{aligned}
t_{\mathrm{stream}}[m] &= \operatorname{round}\!\left(\frac{m}{f_{\mathrm{stream}}} \cdot \frac{1000}{\Delta_{\mathrm{tick}}}\right),\\
\mathbf{p}_{\mathrm{text}}(i) &= (i,\, i,\, i), \qquad
\mathbf{p}_{\mathrm{aud}}(m) = \bigl(t_{\mathrm{aud}}[m],\, t_{\mathrm{aud}}[m],\, t_{\mathrm{aud}}[m]\bigr),\\
\mathbf{p}_{\mathrm{vid}}(m, r, c) &= \bigl(t_{\mathrm{vid}}[m],\, r,\, c\bigr).
\end{aligned}\tag{0-15}$$

Check the degeneration boundary in Eq. (0-15): for pure text, assigning $(i, i, i)$ gives all three subspaces identical angles, so 3D TMRoPE **collapses seamlessly to standard 1D RoPE**, preserving pretrained text capabilities.

For synchronized audio–video streams, $25\ \mathrm{Hz}$ audio advances by $1$ tick ($40\ \mathrm{ms}$) per frame while $2\ \mathrm{fps}$ video advances by $500\ \mathrm{ms} = 12.5$ ticks per frame. Co-occurring audio and video tokens therefore have near-zero $T$-axis lag, enabling attention heads to lock onto lip-sync directly.

> **Anchor Calculation 0-2: 4D RoPE Shift Invariance & 3D TMRoPE Clock Ticks (matches `E00-10`)**
>
> 1. **Analytic two-plane check**: Set $d = 4$, $\mathbf{q} = [1, 0, 1, 0]^\top$, $\mathbf{k} = [0, 1, 1, 0]^\top$, with $\theta_0 = 1.0$ and $\theta_1 = 0.1\ \mathrm{rad/step}$. For relative lag $n - m = 2$, plane $0$ contributes $[1, 0]\,\mathbf{R}(2.0)\,[0, 1]^\top = -\sin(2.0) = -0.909297$, and plane $1$ contributes $[1, 0]\,\mathbf{R}(0.2)\,[1, 0]^\top = \cos(0.2) = 0.980067$, summing to $\mathbf{0.070769}$. Evaluating $(m, n) = (1, 3)$ or $(5, 7)$ directly yields the exact same $0.070769$.
> 2. **Standard `base=10000` & 3D tick check (`E00-10`)**: For $\mathbf{a} = [1.0, 2.0, -1.0, 0.5]^\top$ and $\mathbf{b} = [0.5, -1.5, 2.0, 1.0]^\top$ with $\theta_0 = 1.0$ and $\theta_1 = 10000^{-2/4} = 0.01$, rotated dot products at $(0, 3)$ and $(7, 10)$ both equal $1.388447$ with discrepancy $4.44 \times 10^{-16}$. Over a $2.0\ \mathrm{s}$ audio–video stream ($\Delta_{\mathrm{tick}} = 40\ \mathrm{ms}$), $25\ \mathrm{Hz}$ audio emits $50$ ticks ($0, 1, \dots, 49$), while $2\ \mathrm{fps}$ video timestamps $0, 0.5, 1.0, 1.5\ \mathrm{s}$ map to $0, 12.5, 25.0, 37.5$ ticks and round under IEEE round-to-even (`np.round`) to `[0, 12, 25, 38]`.

![Figure 4: RoPE relative-shift invariance verification and multi-frame-rate audio KV-cache growth](../figures_en/fig04_ch00_rope_kv_growth.png)

Read Figure 4 side by side: the left panel shows that rotated dot-product curves coincide whenever $(n - m)$ is fixed regardless of absolute position, while the right panel compares KV-cache growth slopes across $100\ \mathrm{Hz}$ Mel, $25\ \mathrm{Hz}$ tokens, $12.5\ \mathrm{Hz}$ tokens, and $3\ \mathrm{Hz}$ text.

**Failure Boundary**: When inference audio far exceeds the pretraining context window, high-frequency rotary channels wrap past unseen phase combinations, causing periodic attention artifacts and long-range forgetting; YaRN/NTK frequency scaling or sliding-window caches (Chapter 12) are required to mitigate this.

---

<a name="sec-0-3"></a>

## 0.3 Gate 2a: Discretization & Quantization Math (VQ-VAE, STE, RVQ & FSQ/LFQ)

Gate 1B showed how convolutional encoders compress raw waveforms into low-frame-rate continuous feature sequences $\mathbf{z}_{e,1}, \dots, \mathbf{z}_{e,T} \in \mathbb{R}^D$. Standard autoregressive language models, however, output probability distributions over finite discrete vocabularies.

To let a language model predict and generate audio the way it predicts text subwords, continuous vectors must be discretized into integer token IDs. This section builds the complete mathematical foundation for Chapter 3's neural audio codecs and speech tokenizers.

<a name="sec-0-3-1"></a>

### 0.3.1 Vector Quantization (VQ-VAE), Straight-Through Estimator (STE) & EMA Updates

The core idea of **Vector Quantization (VQ)** is simple: maintain a learnable **codebook** $\mathcal{E} = \{\mathbf{e}_1, \dots, \mathbf{e}_K\} \subset \mathbb{R}^D$ containing $K$ prototype vectors.

Each continuous encoder output $\mathbf{z}_e \in \mathbb{R}^D$ is replaced by its nearest Euclidean prototype $\mathbf{e}_{k^*}$, recording the integer index $k^*$. Geometrically, this partitions $\mathbb{R}^D$ into $K$ convex Voronoi cells, collapsing every continuous vector in a cell onto its single centroid.

During backpropagation, this step hits an immediate wall: the nearest-neighbor index $k^* = \arg\min_k \|\mathbf{z}_e - \mathbf{e}_k\|_2^2$ is piecewise constant. Away from Voronoi cell boundaries, small perturbations to $\mathbf{z}_e$ do not change $k^*$, so $\frac{\partial \mathbf{z}_q}{\partial \mathbf{z}_e} = \mathbf{0}$ almost everywhere and decoder reconstruction gradients never reach the encoder.

To bypass this non-differentiability, VQ-VAE introduces the **Straight-Through Estimator (STE)**. Define the stop-gradient operator $\operatorname{sg}[\cdot]$, which acts as the identity in the forward pass ($\operatorname{sg}[\mathbf{u}] = \mathbf{u}$) but has zero Jacobian in the backward pass ($\partial \operatorname{sg}[\mathbf{u}] / \partial \mathbf{u} = \mathbf{0}$). The quantized output and training loss become:

$$\begin{aligned}
k^* &= \arg\min_{k \in \{1, \dots, K\}} \|\mathbf{z}_e - \mathbf{e}_k\|_2^2,\\
\mathbf{z}_q &= \mathbf{z}_e + \operatorname{sg}\!\left[\mathbf{e}_{k^*} - \mathbf{z}_e\right],
\qquad \frac{\partial \mathbf{z}_q}{\partial \mathbf{z}_e} = \mathbf{I},\\
\mathcal{L}_{\mathrm{VQ}} &= \mathcal{L}_{\mathrm{rec}}\!\left(x, \hat{x}(\mathbf{z}_q)\right)
+ \bigl\|\operatorname{sg}[\mathbf{z}_e] - \mathbf{e}_{k^*}\bigr\|_2^2
+ \beta_{\mathrm{cmt}}\,\bigl\|\mathbf{z}_e - \operatorname{sg}[\mathbf{e}_{k^*}]\bigr\|_2^2.
\end{aligned}\tag{0-16}$$

Verify the forward and backward behavior of Eq. (0-16) term by term:

1. **Forward pass**: $\mathbf{z}_q = \mathbf{z}_e + (\mathbf{e}_{k^*} - \mathbf{z}_e) = \mathbf{e}_{k^*}$, so the decoder still receives a strictly discrete codebook entry.
2. **Backward pass (decoder to encoder)**: Differentiating with respect to $\mathbf{z}_e$ zeroes the $\operatorname{sg}[\cdot]$ term, leaving $\frac{\partial \mathbf{z}_q}{\partial \mathbf{z}_e} = \mathbf{I}$. The chain rule copies $\frac{\partial \mathcal{L}_{\mathrm{rec}}}{\partial \mathbf{z}_q}$ unchanged back to the encoder output $\mathbf{z}_e$.
3. **Codebook and commitment terms**: The second term $\|\operatorname{sg}[\mathbf{z}_e] - \mathbf{e}_{k^*}\|_2^2$ updates only $\mathbf{e}_{k^*}$, pulling selected prototypes toward encoder outputs. The third term $\beta_{\mathrm{cmt}}\|\mathbf{z}_e - \operatorname{sg}[\mathbf{e}_{k^*}]\|_2^2$ updates only the encoder, keeping $\mathbf{z}_e$ committed near its assigned prototype (typically $\beta_{\mathrm{cmt}} \approx 0.25$).

Check the limiting boundary: when the encoder output lands exactly on its centroid ($\mathbf{z}_e = \mathbf{e}_{k^*}$), both auxiliary loss terms vanish along with the STE gradient approximation gap.

**Exponential Moving Average (EMA) Updates and Dead-Code Reset**

In practice, updating codebook entries via raw gradient descent can oscillate under small batches or aggressive learning rates, stranding many entries permanently unselected—a failure known as **codebook collapse**.

Neural audio codecs instead update codebooks using online $k$-means via **Exponential Moving Averages (EMA)**. With decay $\gamma \in (0, 1)$ (typically $0.99$), minibatch assignment set $S_k$ of size $n_k = \lvert S_k\rvert$, and Laplace smoothing $\varepsilon_{\mathrm{lap}}$:

$$\begin{aligned}
N_k^{(\mathrm{new})} &= \gamma N_k + (1 - \gamma)\, n_k, \qquad
\mathbf{m}_k^{(\mathrm{new})} = \gamma \mathbf{m}_k + (1 - \gamma) \sum_{i \in S_k} \mathbf{z}_{e, i},\\
\tilde{N}_k &= \frac{N_k^{(\mathrm{new})} + \varepsilon_{\mathrm{lap}}}{N_{\mathrm{tot}} + K \varepsilon_{\mathrm{lap}}} \cdot N_{\mathrm{tot}}, \qquad
\mathbf{e}_k^{(\mathrm{new})} = \frac{\mathbf{m}_k^{(\mathrm{new})}}{\tilde{N}_k},
\end{aligned}\tag{0-17}$$

where $N_{\mathrm{tot}} = \sum_{j=1}^K N_j^{(\mathrm{new})}$. The smoothed denominator $\tilde{N}_k$ prevents division-by-zero instability for rarely visited codes.

Codecs pair EMA with **Dead-Code Reset**: whenever an entry's usage count $N_k$ drops below a threshold (such as $1.0$ or $2.0$), it is overwritten with a randomly sampled active encoder feature from the current batch plus tiny Gaussian noise, returning it to competition.

<a name="sec-0-3-2"></a>

### 0.3.2 Residual Vector Quantization (RVQ) & Monotonic Residual Energy Decay

Single-stage vector quantization hits an immediate combinatorial wall. Achieving $40\ \mathrm{bits}$ per frame of high-fidelity acoustic resolution with one codebook would require $K = 2^{40} \approx 1.1 \times 10^{12}$ entries—infeasible in memory and search cost.

**Residual Vector Quantization (RVQ)** solves this by sketching coarsely first and refining details stage by stage. It cascades $Q$ moderately sized independent codebooks (e.g., $V = 1024$, $10\ \mathrm{bits}$ each): stage $1$ quantizes $\mathbf{z}_e$, stage $2$ quantizes the leftover residual error, and so on up to stage $Q$, summing all chosen prototypes.

Following global notation `N3` (where $\mathbf{e}_{q, k}$ denotes the $k$-th entry of codebook $q$):

$$\begin{aligned}
\mathbf{r}_0 &= \mathbf{z}_e, \qquad
k_q = \arg\min_{k \in \{1, \dots, V_q\}} \bigl\|\mathbf{r}_{q-1} - \mathbf{e}_{q, k}\bigr\|_2^2,\\
\mathbf{r}_q &= \mathbf{r}_{q-1} - \mathbf{e}_{q, k_q}, \qquad
\hat{\mathbf{z}} = \sum_{q=1}^{Q} \mathbf{e}_{q, k_q} = \mathbf{z}_e - \mathbf{r}_Q.
\end{aligned}\tag{0-18}$$

Summing the residual recurrence in Eq. (0-18) from $q = 1$ to $Q$ telescopes every intermediate term $\mathbf{r}_1, \dots, \mathbf{r}_{Q-1}$, yielding the exact identity $\mathbf{z}_e - \hat{\mathbf{z}} = \mathbf{r}_Q$. Total reconstruction mean-squared error therefore equals the final residual energy $\|\mathbf{r}_Q\|_2^2$.

Why does increasing depth $Q$ monotonically improve reconstruction SNR? We prove the **monotonic residual energy decay theorem** under optimal centroids. Assume stage-$q$ centroids equal the exact cluster means $\mathbf{e}_{q, k} = \frac{1}{\lvert S_k\rvert} \sum_{i \in S_k} \mathbf{r}_{q-1, i}$ on partition $S_k$. Expanding residual energy within cluster $S_k$:

$$\begin{aligned}
\sum_{i \in S_k} \bigl\|\mathbf{r}_{q-1, i} - \mathbf{e}_{q, k}\bigr\|_2^2
&= \sum_{i \in S_k} \left(\|\mathbf{r}_{q-1, i}\|_2^2 - 2\,\mathbf{r}_{q-1, i}^\top \mathbf{e}_{q, k} + \|\mathbf{e}_{q, k}\|_2^2\right) \\
&= \sum_{i \in S_k} \|\mathbf{r}_{q-1, i}\|_2^2 - 2\left(\lvert S_k\rvert\,\mathbf{e}_{q, k}\right)^\top \mathbf{e}_{q, k} + \lvert S_k\rvert\,\|\mathbf{e}_{q, k}\|_2^2 \\
&= \sum_{i \in S_k} \|\mathbf{r}_{q-1, i}\|_2^2 - \lvert S_k\rvert\,\|\mathbf{e}_{q, k}\|_2^2
\le \sum_{i \in S_k} \|\mathbf{r}_{q-1, i}\|_2^2.
\end{aligned}$$

Summing over all $k = 1, \dots, V_q$ shows that as long as at least one centroid is nonzero, stage-$q$ residual energy strictly drops by exactly $\sum_k \lvert S_k\rvert \|\mathbf{e}_{q, k}\|_2^2$. Because early stages absorb dominant signal variance, deeper stages naturally yield diminishing marginal SNR gains—matching the empirical curve in the [Quickstart](00a_quickstart.md).

During training, codecs commonly apply **Quantizer Dropout**: for each example, sample a random cutoff depth $Q_{\mathrm{drop}} \sim \operatorname{Uniform}\{1, \dots, Q\}$ and pass only the first $Q_{\mathrm{drop}}$ codebooks to the decoder. This forces stage $1$ to capture core phonetic and pitch structure alone, enabling dynamic bitrate switching at inference and laying the groundwork for semantic–acoustic distillation in Chapter 3.

<a name="sec-0-3-3"></a>

### 0.3.3 Finite Scalar Quantization (FSQ), Lookup-Free Quantization (LFQ) & Anchor Calculation 0-3

Both VQ and RVQ must maintain explicit codebook matrices and tune commitment weights, EMA decay, and dead-code resets. Can we eliminate explicit lookup tables altogether and prevent codebook collapse by construction? **Finite Scalar Quantization (FSQ)** offers a remarkably simple answer.

FSQ linearly projects high-dimensional features down to a small dimension $d_{\mathrm{fsq}}$ (typically $5\text{–}8$), assigning each coordinate $j$ an integer number of discrete levels $L_j \ge 2$. With half-width $h_j = (L_j - 1) / 2$, it squashes each coordinate into $(-h_j, +h_j)$ via $\tanh$, **shifts by $+h_j$ into $(0, L_j - 1)$ before rounding** to an integer digit $d_j$ (passing gradients via STE), centers the quantized value as $\tilde{u}_j = d_j - h_j$, and packs digits into a collision-free token ID $I$ using **mixed-radix encoding**:

$$\begin{aligned}
h_j &= \frac{L_j - 1}{2}, \qquad
u_j = h_j \tanh(z_j),\\
d_j &= \operatorname{clip}\!\left(\operatorname{round}(u_j + h_j),\ 0,\ L_j - 1\right), \qquad
\tilde{u}_j = d_j - h_j,\\
\hat{u}_j &= u_j + \operatorname{sg}[\tilde{u}_j - u_j], \qquad
\hat{z}_j = \frac{\hat{u}_j}{h_j} \in [-1, 1],\\
I &= \sum_{j=1}^{d_{\mathrm{fsq}}} d_j \prod_{r = j+1}^{d_{\mathrm{fsq}}} L_r, \qquad
V_{\mathrm{FSQ}} = \prod_{j=1}^{d_{\mathrm{fsq}}} L_j.
\end{aligned}\tag{0-19}$$

Notice why Eq. (0-19) must **shift by $+h_j$ before rounding**: for even $L_j$ (such as $L_j = 2$ with $h_j = 0.5$, or $L_j = 4$ with $h_j = 1.5$), rounding $u_j$ first collapses $L_j = 2$ identically to $0$ since $u_j \in (-0.5, 0.5)$. Shifting before rounding populates all $L_j$ bins symmetrically for every integer $L_j \ge 2$. In particular, setting $L_j = 2$ yields $\hat{z}_j \in \{-1, +1\}$, recovering **Lookup-Free Quantization (LFQ)** with implicit binary hypercube vocabulary $V_{\mathrm{LFQ}} = 2^{d_{\mathrm{lfq}}}$ (matching `fsq_quantize` in [`math_foundations.py`](../codes/chapters/ch00/core/math_foundations.py) and Chapter 3 Eq. (3-15)).

FSQ offers compelling engineering benefits: zero codebook matrices, zero commitment or EMA hyperparameters, and exponential implicit vocabulary growth. Compare two real speech-tokenizer configurations verified in Exercise `E00-12`:

- **S3Tokenizer-style configuration**: $d_{\mathrm{fsq}} = 8$ with $L_j = 3$ levels ($\{-1, 0, +1\}$) per dimension, yielding $V = 3^8 = 6561$.
- **Official NeuCodec configuration**: $d_{\mathrm{fsq}} = 8$ with uniform level vector $[4, 4, 4, 4, 4, 4, 4, 4]$ ($[4]^8$), yielding implicit vocabulary $V = 4^8 = 65{,}536$ ($16\ \mathrm{bits/frame}$, or $800.0\ \mathrm{bps}$ at $50\ \mathrm{Hz}$, with boundary indices `neucodec_boundary_ids: [0, 65535]`).

![Figure 91: Geometric comparison of VQ Voronoi cells, multi-stage RVQ residual refinement, and FSQ hypercube grids](../figures_en/fig91_concept_rvq_fsq_geometry.png)

Compare the three geometric views in Figure 91:

- **Left panel (single-stage VQ)**: Irregular Voronoi polytopes partition space; centroids drifting off the data manifold become dead codes.
- **Middle panel (multi-stage RVQ)**: Coarse stages step broadly toward the target while finer stages spiral inward, shrinking residuals toward the origin.
- **Right panel (FSQ/LFQ)**: Discrete points form a regular bounded hypercube lattice; $\tanh$ naturally fills the box, achieving near-$100\%$ utilization without lookup tables.

> **Anchor Calculation 0-3: 2D Two-Stage RVQ Decay & 3D FSQ Mixed-Radix Encoding (matches `E00-11` and `E00-12`)**
>
> **Part 1 (exact zero-residual check, `E00-11`)**: Take two 2D frames $\mathbf{z}^{(0)} = [1.2, -0.8]^\top$ and $\mathbf{z}^{(1)} = [-0.9, 1.1]^\top$, with initial per-coordinate energy $\mathrm{MSE}_0 = (1.44 + 0.64 + 0.81 + 1.21)/4 = 1.025$. Set $\mathcal{C}_1 = \{[1.0, -1.0]^\top, [-1.0, 1.0]^\top\}$ and $\mathcal{C}_2 = \{[0.2, 0.2]^\top, [0.1, 0.1]^\top\}$.
>
> - **Stage 1**: $\mathbf{z}^{(0)}$ has squared distance $0.2^2 + 0.2^2 = 0.08$ to $\mathbf{e}_{1,0}$ (vs. $8.08$ to $\mathbf{e}_{1,1}$), giving $k_1^{(0)} = 0$ and residual $\mathbf{r}_1^{(0)} = [0.2, 0.2]^\top$. Likewise $\mathbf{z}^{(1)}$ selects $k_1^{(1)} = 1$ with $\mathbf{r}_1^{(1)} = [0.1, 0.1]^\top$. Mean squared error drops to $\mathrm{MSE}_1 = (0.08 + 0.02)/4 = 0.025$.
> - **Stage 2**: $\mathbf{r}_1^{(0)}$ matches $\mathbf{e}_{2,0}$ exactly ($k_2^{(0)} = 0$) and $\mathbf{r}_1^{(1)}$ matches $\mathbf{e}_{2,1}$ ($k_2^{(1)} = 1$). Frame index pairs are $(0, 0)$ and $(1, 1)$ with $\mathrm{MSE}_2 = 0.0$.
>
> **Part 2 (nonzero residual SNR gain)**: Replace the target by $\mathbf{z} = [1.3, -0.7]^\top$ ($\|\mathbf{z}\|_2^2 = 2.18$) and set $\mathcal{C}_2' = \{[0.25, 0.25]^\top, [-0.25, -0.25]^\top\}$. Stage 1 leaves $\mathbf{r}_1 = [0.3, 0.3]^\top$ (energy $0.18$), giving $\mathrm{SNR}_1 = 10\log_{10}(2.18 / 0.18) = 10.83\ \mathrm{dB}$. Stage 2 leaves $\mathbf{r}_2 = [0.05, 0.05]^\top$ (energy $0.005$), jumping to $\mathrm{SNR}_2 = 10\log_{10}(2.18 / 0.005) = 26.39\ \mathrm{dB}$ (a $+15.56\ \mathrm{dB}$ gain from one extra bit).
>
> **Part 3 (3D FSQ mixed-radix IDs, `E00-12`)**: Set $L = [3, 3, 3]$, so all half-widths are $h_j = 1$, vocabulary size is $V = 27$, and mixed-radix strides are $[3 \times 3,\ 3,\ 1] = [9, 3, 1]$.
>
> - Input $[0.0, 0.0, 0.0]^\top$: $u_j = \tanh(0) = 0$; shifting by $+1$ before rounding gives digits $(1, 1, 1)$ ($\tilde{\mathbf{u}} = [0, 0, 0]^\top$) and ID $I = 1 \times 9 + 1 \times 3 + 1 \times 1 = \mathbf{13}$.
> - Input $[5.0, 5.0, 5.0]^\top$: $u_j = \tanh(5) \approx 0.9999$; shifting by $+1$ to $1.9999$ and rounding gives digits $(2, 2, 2)$ ($\tilde{\mathbf{u}} = [1, 1, 1]^\top$) and ID $I = 2 \times 9 + 2 \times 3 + 2 \times 1 = \mathbf{26}$.

**Failure Boundary**: High-dimensional single-stage VQ on skewed batches loses over half its codebook within thousands of steps unless dead-code reset or FSQ is used. Conversely, if FSQ's implicit vocabulary $V_{\mathrm{FSQ}}$ grows too large for a downstream language model softmax head, it must still be split into multiple parallel streams.

---

<a name="sec-0-4"></a>

## 0.4 Gate 2b (Part 1): Sequence Alignment & Multi-Stream Autoregression (CTC & Delay Pattern)

Once audio is discretized into symbolic tokens, audio language models confront two core sequence-modeling problems. First is **monotonic cross-length alignment**: an acoustic encoder emits $50$ frames/s while text runs at $4$ tokens/s, with unknown word timestamps.

Second is **2D multi-stream unfolding**: RVQ outputs $Q$ codebooks per frame, forming a $(T, Q)$ grid that must enter a 1D autoregressive backbone without blowing up latency or fidelity. We dissect both tools below.

<a name="sec-0-4-1"></a>

### 0.4.1 Connectionist Temporal Classification (CTC): Blank Collapsing, Forward–Backward DP & Prefix Beam Search

When training ASR without frame-level alignment labels, an input has $T$ acoustic frames and a target text sequence $\mathbf{y} = (y_1, \dots, y_U)$ with $U \le T$. **Connectionist Temporal Classification (CTC)** augments the alphabet $\mathcal{V}$ with a special **blank** symbol $\varnothing$, forming $\mathcal{V}' = \mathcal{V} \cup \{\varnothing\}$.

At each frame $t \in \{1, \dots, T\}$, the model independently predicts probabilities $p_{t, k}$ over $\mathcal{V}'$. A frame-level path $\boldsymbol{\pi} = (\pi_1, \dots, \pi_T) \in (\mathcal{V}')^T$ maps to text via the **collapsing map** $\mathcal{B}$ in two strict steps:

1. **Step 1 (merge consecutive duplicates)**: Collapse adjacent identical symbols into a single symbol.
2. **Step 2 (remove all blanks $\varnothing$)**: Drop every $\varnothing$ to obtain the final transcript.

Why introduce $\varnothing$ instead of simply merging duplicates? Natural languages contain repeated letters (such as `"pp"` in `"apple"` or `"aa"`). Using $\varnothing$ as a separator distinguishes single letters from double letters cleanly:

- $\mathcal{B}(\mathrm{a}, \mathrm{a}, \varnothing) = \mathcal{B}_{\text{del}}(\mathrm{a}, \varnothing) = \text{"a"}$;
- $\mathcal{B}(\mathrm{a}, \varnothing, \mathrm{a}) = \mathcal{B}_{\text{del}}(\mathrm{a}, \varnothing, \mathrm{a}) = \text{"aa"}$.

Because many frame paths collapse to the same transcript $\mathbf{y}$, CTC defines the marginal likelihood as the **sum over all valid paths** (assuming conditional independence across frames given acoustic features $\mathbf{X}$):

$$\begin{aligned}
P(\boldsymbol{\pi} \mid \mathbf{X}) &= \prod_{t=1}^{T} p_{t, \pi_t}, \qquad
P(\mathbf{y} \mid \mathbf{X}) = \sum_{\boldsymbol{\pi} \in \mathcal{B}^{-1}(\mathbf{y})} P(\boldsymbol{\pi} \mid \mathbf{X}),\\
\mathcal{L}_{\mathrm{CTC}}(\mathbf{X}, \mathbf{y}) &= -\ln P(\mathbf{y} \mid \mathbf{X}).
\end{aligned}\tag{0-20}$$

Enumerating $\mathcal{B}^{-1}(\mathbf{y})$ grows exponentially with $T$, so CTC computes the exact sum in $O(T U)$ time via **Forward–Backward Dynamic Programming (DP)**. Insert $\varnothing$ at both ends and between every pair of target symbols to form the **extended label sequence** $\mathbf{y}' = (\varnothing, y_1, \varnothing, y_2, \dots, y_U, \varnothing)$ of length $S' = 2U + 1$, indexed by $s \in \{1, \dots, S'\}$.

Let the **forward variable** $\alpha_t(s)$ be the total probability of all length-$t$ prefixes ending at state $s$, and let the **backward variable** $\beta_t(s)$ be the total probability of valid completions over frames $t + 1, \dots, T$ starting from state $s$ (excluding $p_{t, y'_s}$). To reach state $s$ at frame $t$, frame $t - 1$ must have been in one of three predecessors:

1. Stay in state $s$ (repeating the same symbol or consecutive blanks).
2. Advance one step from $s - 1$ to $s$ (entering a character from blank, or vice versa).
3. **Skip a blank** from $s - 2$ to $s$—permitted **only when $y'_s \ne \varnothing$ and $y'_s \ne y'_{s-2}$**. You cannot skip a real character ($y'_s = \varnothing$), nor can you skip the mandatory blank separating repeated letters ($y'_s = y'_{s-2}$, as in `"aa"`).

Combining boundary conditions, recurrences, and exact logit gradients yields:

$$\begin{aligned}
\alpha_1(1) &= p_{1, \varnothing}, \qquad \alpha_1(2) = p_{1, y_1}, \qquad \alpha_1(s) = 0 \ \ (s > 2),\\
\alpha_t(s) &= \begin{cases}
\bigl(\alpha_{t-1}(s) + \alpha_{t-1}(s-1)\bigr)\, p_{t, y'_s}, & \text{if } y'_s = \varnothing \text{ or } y'_s = y'_{s-2}, \\[4pt]
\bigl(\alpha_{t-1}(s) + \alpha_{t-1}(s-1) + \alpha_{t-1}(s-2)\bigr)\, p_{t, y'_s}, & \text{otherwise},
\end{cases}\\
P(\mathbf{y} \mid \mathbf{X}) &= \alpha_T(S') + \alpha_T(S' - 1),\\
\beta_T(S') &= 1, \qquad \beta_T(S' - 1) = 1, \qquad \beta_T(s) = 0 \ \ (s < S' - 1),\\
\frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{t, k}} &= p_{t, k} - \frac{1}{P(\mathbf{y} \mid \mathbf{X})} \sum_{s:\, y'_s = k} \alpha_t(s)\,\beta_t(s).
\end{aligned}\tag{0-21}$$

We derive the gradient in Eq. (0-21) step by step. All complete valid paths passing through state $s$ at frame $t$ have combined probability $\alpha_t(s)\,\beta_t(s)$, so $P(\mathbf{y} \mid \mathbf{X}) = \sum_{s=1}^{S'} \alpha_t(s)\,\beta_t(s)$.

Only states with $y'_s = k$ contain a single factor of $p_{t, k}$, giving $\frac{\partial P}{\partial p_{t, k}} = \frac{1}{p_{t, k}} \sum_{s: y'_s = k} \alpha_t(s)\,\beta_t(s)$.

Applying the chain rule with the Softmax Jacobian $\frac{\partial p_{t, j}}{\partial z_{t, k}} = p_{t, j}(\delta_{j k} - p_{t, k})$ to $\mathcal{L}_{\mathrm{CTC}} = -\ln P$ produces:

$$\begin{aligned}
\frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{t, k}}
&= -\frac{1}{P} \sum_{j} \frac{\partial P}{\partial p_{t, j}}\, p_{t, j}(\delta_{j k} - p_{t, k}) \\
&= -\frac{1}{P} \left(\sum_{s:\, y'_s = k} \alpha_t(s)\beta_t(s) - p_{t, k} \sum_{s=1}^{S'} \alpha_t(s)\beta_t(s)\right)
= p_{t, k} - \frac{1}{P} \sum_{s:\, y'_s = k} \alpha_t(s)\beta_t(s).
\end{aligned}$$

This mirrors standard cross-entropy gradient $p_{t, k} - y_{t, k}$: the second term is simply the **posterior soft-alignment probability** that frame $t$ emits symbol $k$ given the utterance transcript. In code, all products and sums run in log space via Eq. (0-6)'s $\operatorname{LSE}$ (see `ctc_forward_logprob` in [`math_foundations.py`](../codes/chapters/ch00/core/math_foundations.py)) to avoid floating-point underflow on long utterances.

**Why Greedy Decoding Fails and Prefix Beam Search Intuition**

The simplest inference rule is **greedy decoding**: pick $\hat{\pi}_t = \arg\max_k p_{t, k}$ independently at every frame, then collapse. However, this maximizes the single best path $\arg\max_{\boldsymbol{\pi}} P(\boldsymbol{\pi} \mid \mathbf{X})$ rather than the highest-probability collapsed transcript $\arg\max_{\mathbf{y}} \sum_{\boldsymbol{\pi} \in \mathcal{B}^{-1}(\mathbf{y})} P(\boldsymbol{\pi} \mid \mathbf{X})$.

Consider a minimal two-frame counterexample over $\{\varnothing, \mathrm{a}\}$ where both frames predict $[0.55, 0.45]$. The single highest-probability path is $(\varnothing, \varnothing)$ with probability $0.55^2 = 0.3025$, so greedy decoding outputs the empty string.

Yet the three paths collapsing to `"a"`—$(\varnothing, \mathrm{a})$, $(\mathrm{a}, \varnothing)$, and $(\mathrm{a}, \mathrm{a})$—sum to $0.2475 + 0.2475 + 0.2025 = \mathbf{0.6975}$, more than double the empty string.

**Prefix Beam Search** fixes this mismatch by tracking two separate probabilities per candidate prefix $\ell$ at step $t$—$P_{\mathrm{blank}}(\ell, t)$ ending in blank and $P_{\mathrm{nonblank}}(\ell, t)$ ending in a non-blank—merging equivalent paths immediately before pruning to the beam width.

> **Anchor Calculation 0-4: 3-Frame Exact CTC Forward DP vs. Brute-Force Enumeration (matches `E00-13`, exactly `0.8`)**
>
> Set alphabet $\{\varnothing, \mathrm{a}\}$ (index $0 = \varnothing$, $1 = \mathrm{a}$), target $\mathbf{y} = (\mathrm{a})$, and extended sequence $\mathbf{y}' = (\varnothing, \mathrm{a}, \varnothing)$ ($S' = 3$). Use the exact three-frame probabilities from `E00-13`: $P_1 = [0.5, 0.5]$, $P_2 = [0.4, 0.6]$, $P_3 = [0.7, 0.3]$.
>
> **Method 1 (enumerate all $2^3 = 8$ paths)**:
>
> - Path collapsing to **empty string** ($1$ path): $(\varnothing, \varnothing, \varnothing) = 0.5 \times 0.4 \times 0.7 = 0.140$.
> - Path collapsing to **`"aa"`** ($1$ path, excluded): $(\mathrm{a}, \varnothing, \mathrm{a}) = 0.5 \times 0.4 \times 0.3 = 0.060$.
> - Valid paths collapsing to **`"a"`** ($6$ paths): $(\mathrm{a}, \varnothing, \varnothing) = 0.140$, $(\varnothing, \mathrm{a}, \varnothing) = 0.210$, $(\varnothing, \varnothing, \mathrm{a}) = 0.060$, $(\mathrm{a}, \mathrm{a}, \varnothing) = 0.210$, $(\varnothing, \mathrm{a}, \mathrm{a}) = 0.090$, $(\mathrm{a}, \mathrm{a}, \mathrm{a}) = 0.090$.
> - Exact sum: $0.140 + 0.210 + 0.060 + 0.210 + 0.090 + 0.090 = \mathbf{0.800}$ (verified by complement: $1 - 0.140 - 0.060 = \mathbf{0.800}$).
>
> **Method 2 (fill the forward DP table via Eq. (0-21))**:
>
> | Frame $t$ | $\alpha_t(1)$ (state $\varnothing$) | $\alpha_t(2)$ (state $\mathrm{a}$) | $\alpha_t(3)$ (state $\varnothing$) |
> |---|---|---|---|
> | $t = 1$ | $0.500$ | $0.500$ | $0.000$ |
> | $t = 2$ | $0.5 \times 0.4 = 0.200$ | $(0.5 + 0.5) \times 0.6 = 0.600$ | $(0.5 + 0.0) \times 0.4 = 0.200$ |
> | $t = 3$ | $0.2 \times 0.7 = 0.140$ | $(0.2 + 0.6) \times 0.3 = 0.240$ | $(0.6 + 0.2) \times 0.7 = 0.560$ |
>
> Terminal sum: $P(\mathrm{a} \mid \mathbf{X}) = \alpha_3(2) + \alpha_3(3) = 0.240 + 0.560 = \mathbf{0.800}$, matching brute force and `E00-13` (`0.8`) with loss $\mathcal{L}_{\mathrm{CTC}} = -\ln 0.8 \approx 0.223144\ \mathrm{nats}$. Note that state $s = 3$ is $\varnothing$, so skipping from $s = 1$ over $s = 2$ is forbidden at $t = 2, 3$; allowing that skip would illegally include $(\varnothing, \varnothing, \varnothing)$.

**Failure Boundary**: CTC assumes strictly monotonic alignment ($U \le T$) and frame-wise conditional independence. It fits ASR naturally, but cannot handle heavy word reordering in simultaneous translation (requiring cross-attention or autoregressive decoders in Chapter 5) and lacks strong standalone language modeling.

<a name="sec-0-4-2"></a>

### 0.4.2 Multi-Stream Autoregressive Factorization & Delay Pattern

Now turn to **multi-codebook autoregressive generation** for speech and general audio. After $Q$-stage RVQ (§0.3.2), a $T$-frame audio clip becomes a 2D integer grid $\mathbf{A} = \{a_{t, q}\}_{t=0..T-1,\, q=1..Q}$.

By the chain rule of probability, $P(\mathbf{A})$ can be factorized along different orderings, each trading off compute, acoustic coherence, and streaming time-to-first-audio.

Four canonical multi-stream factorizations dominate modern audio foundation models (whose flagship systems are dissected in Chapter 4):

$$\begin{aligned}
P_{\mathrm{flat}}(\mathbf{A}) &= \prod_{t=0}^{T-1} \prod_{q=1}^{Q} P\!\left(a_{t, q} \mid \mathbf{a}_{<t, :},\, a_{t, <q}\right),\\
P_{\mathrm{par}}(\mathbf{A}) &= \prod_{t=0}^{T-1} \prod_{q=1}^{Q} P\!\left(a_{t, q} \mid \mathbf{a}_{<t, :}\right),\\
P_{\mathrm{delay}}(\mathbf{A}) &= \prod_{s=0}^{T + Q - 2} \prod_{q=1}^{Q} P\!\left(a_{s - \Delta_q,\, q} \mid \bigl\{a_{s' - \Delta_{q'},\, q'} : s' < s\bigr\}\right), \qquad \Delta_q = q - 1,\\
P_{\mathrm{RQ}}(\mathbf{A}) &= \prod_{t=0}^{T-1} \prod_{q=1}^{Q} P_{\mathrm{depth}}\!\left(a_{t, q} \mid \mathbf{h}_t(\mathbf{a}_{<t, :}),\, a_{t, <q}\right).
\end{aligned}\tag{0-22}$$

Although the four lines of Eq. (0-22) look similar on paper, their systems consequences differ starkly:

| Factorization Paradigm | Backbone Steps | Attention Complexity | Intra-Frame Coarse-to-Fine $a_{t, q} \mid a_{t, <q}$ | Extra Streaming Delay | Primary Trade-Off |
|---|---|---|---|---|---|
| **Flattened** | $Q T$ | $O(Q^2 T^2)$ | Fully preserved | $0$ | Sequence lengthens $Q\times$; KV cache and latency explode |
| **Parallel** | $T$ | $O(T^2)$ | **Lost** (independent within frame) | $0$ | Fast, but conflicting intra-frame residuals cause metallic artifacts |
| **Delay Pattern** | $T + Q - 1$ | $O\bigl((T+Q)^2\bigr)$ | **Fully preserved** (via time stagger) | $(Q - 1) / f_r$ | Restores coarse-to-fine chain with only $Q - 1$ extra steps |
| **Hierarchical Temporal–Depth (RQ / Depth)** | Backbone $T$ + Depth $Q T$ | Backbone $O(T^2)$ | **Fully preserved** (via lightweight depth head) | $0$ | Short backbone and zero stagger delay; requires a depth module |

Examine the **Delay Pattern** in line 3 (used in MusicGen and Exercise `E00-14`). Codebook $q$ ($q = 1, \dots, Q$, or $0, \dots, Q - 1$ in 0-indexed code) is shifted right by $\Delta_q = q - 1$ steps relative to stage $1$. At macro step $s$, the backbone predicts the diagonal slice $(a_{s, 1},\, a_{s-1, 2},\, \dots,\, a_{s - Q + 1, Q})$ simultaneously.

Notice how this achieves both short sequence length and full coarse-to-fine conditioning: when step $s = t + q - 1$ predicts $a_{t, q}$, all coarser codebooks $a_{t, 1}, \dots, a_{t, q-1}$ for frame $t$ were already generated at steps $t, \dots, t + q - 2$ and sit in history.

In Exercise `E00-14` ($T = 4$ frames, $Q = 4$ codebooks), total steps equal $4 + 4 - 1 = 7$ (with `-1` denoting inactive padding slots):

- **Step $0$**: source frame indices `[0, -1, -1, -1]` (only the coarsest stage starts).
- **Step $1$**: source frame indices `[1, 0, -1, -1]` (stage $2$ generates frame $0$ after observing stage $1$ of frame $0$).
- **Step $3$** (steady full stream): source frame indices `[3, 2, 1, 0]` (all four codebooks of frame $0$ are now complete, ready for the causal vocoder to emit the first audio packet).
- **Step $6$** (tail drain): source frame indices `[-1, -1, -1, 3]`.

Check the boundary limit: when $Q = 1$ or $\Delta_q = 0$, total steps collapse to $T$ and the delay pattern reduces to parallel decoding. Its exact latency cost is also clear: assembling all $Q$ codebooks of frame $0$ adds $\Delta L_{\mathrm{delay}} = (Q - 1) / f_r$.

At $12.5\ \mathrm{Hz}$ ($80\ \mathrm{ms}$/frame) with $Q = 8$, a full staircase delay adds $7 \times 80 = 560\ \mathrm{ms}$. Real-time full-duplex systems in Chapters 4 and 9 therefore restrict semantic–acoustic delay to $\Delta = 1$ or adopt a zero-delay Depth Transformer.

**Failure Boundary**: Increasing RVQ depth $Q$ under pure parallel decoding without a delay pattern or depth head causes independent sampling across stages to pick incompatible branches, quickly producing warbling and high-frequency crackling.

---

<a name="sec-0-5"></a>

## 0.5 Gate 2b (Part 2): Continuous Generation Foundations (OT-CFM, Euler Integration & CFG)

Discrete autoregression excels at semantic structure and coarse prosody, yet converting coarse tokens, phonemes, or text prompts into high-fidelity continuous Mel spectrograms or waveform latents (Chapter 3 vocoders, Chapter 6 flow-matching TTS, Chapter 8 music/SFX generation) relies heavily on **Conditional Flow Matching (CFM)**.

Using only first-year ordinary differential equations and elementary expectation, this section develops Optimal-Transport CFM (OT-CFM), ODE integration, and Classifier-Free Guidance without invoking stochastic differential equations or Gate 3 diffusion theory.

<a name="sec-0-5-1"></a>

### 0.5.1 Probability Flow, Continuity Equation & Optimal-Transport CFM (OT-CFM)

Imagine starting from simple Gaussian noise particles $\mathbf{x}_0 \sim p_0 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ and transporting them smoothly over continuous **flow time** $\tau \in [0, 1]$ (global symbol `N2`, distinct from discrete token step $t$) onto a target acoustic distribution $\mathbf{x}_1 \sim p_1 = p_{\mathrm{data}}$.

Assigning a deterministic velocity field $\mathbf{v}_\tau(\mathbf{x})$ moves particles along an ODE trajectory. Exactly like mass conservation in fluid dynamics, probability density $p_\tau(\mathbf{x})$ evolves according to the **continuity equation** (rate of density increase equals net inward probability flux).

For real speech distributions $p_1$, the marginal velocity field $\mathbf{v}_\tau(\mathbf{x})$ has no closed form. The insight of **Optimal-Transport Conditional Flow Matching (OT-CFM)** is simple: once we **condition on a paired noise sample $\mathbf{x}_0$ and real target $\mathbf{x}_1$**, the straightest, minimum-energy path connecting them is a constant-velocity line:

$$\begin{aligned}
\frac{\mathrm{d}\mathbf{x}_\tau}{\mathrm{d}\tau} &= \mathbf{v}_\tau(\mathbf{x}_\tau), \qquad
\frac{\partial p_\tau(\mathbf{x})}{\partial \tau} + \nabla_{\mathbf{x}} \cdot \bigl(p_\tau(\mathbf{x})\,\mathbf{v}_\tau(\mathbf{x})\bigr) = 0,\\
\mathbf{x}_\tau &= (1 - \tau)\,\mathbf{x}_0 + \tau\,\mathbf{x}_1, \qquad
\mathbf{u}_\tau(\mathbf{x}_\tau \mid \mathbf{x}_0, \mathbf{x}_1) = \frac{\mathrm{d}\mathbf{x}_\tau}{\mathrm{d}\tau} = \mathbf{x}_1 - \mathbf{x}_0.
\end{aligned}\tag{0-23}$$

Check both endpoints of Eq. (0-23): at $\tau = 0$, $\mathbf{x}_0$ is pure noise; at $\tau = 1$, $\mathbf{x}_1$ is the real acoustic sample; across $\tau \in [0, 1]$, conditional velocity stays constant at $\mathbf{x}_1 - \mathbf{x}_0$ with zero acceleration.

A natural question follows: we want to learn the unknown marginal field $\mathbf{v}_\tau(\mathbf{x})$, yet training only gives us single-pair conditional velocities $\mathbf{u}_\tau = \mathbf{x}_1 - \mathbf{x}_0$. Why does regressing a neural network $\mathbf{v}_\theta(\mathbf{x}_\tau, \tau)$ directly onto $\mathbf{x}_1 - \mathbf{x}_0$ recover $\mathbf{v}_\tau(\mathbf{x})$ without bias?

We prove the **gradient-equivalence theorem** without skipping steps. Define the ideal marginal objective $\mathcal{L}_{\mathrm{FM}}(\theta) = \mathbb{E}_{\tau, \mathbf{x}_\tau}[\|\mathbf{v}_\theta(\mathbf{x}_\tau, \tau) - \mathbf{v}_\tau(\mathbf{x}_\tau)\|_2^2]$ alongside the tractable conditional objective $\mathcal{L}_{\mathrm{CFM}}(\theta) = \mathbb{E}_{\tau, \mathbf{x}_0, \mathbf{x}_1}[\|\mathbf{v}_\theta(\mathbf{x}_\tau, \tau) - \mathbf{u}_\tau\|_2^2]$.

By construction, the marginal velocity equals the conditional expectation of all conditional velocities passing through $\mathbf{x}_\tau = \mathbf{x}$, namely $\mathbf{v}_\tau(\mathbf{x}) = \mathbb{E}[\mathbf{u}_\tau \mid \mathbf{x}_\tau = \mathbf{x}]$. Expand both squared norms:

$$\begin{aligned}
\mathcal{L}_{\mathrm{FM}}(\theta)
&= \mathbb{E}_{\tau, \mathbf{x}_\tau}\!\left[\|\mathbf{v}_\theta(\mathbf{x}_\tau, \tau)\|_2^2\right]
- 2\,\mathbb{E}_{\tau, \mathbf{x}_\tau}\!\left[\mathbf{v}_\theta(\mathbf{x}_\tau, \tau)^\top \mathbf{v}_\tau(\mathbf{x}_\tau)\right] + C_1,\\
\mathcal{L}_{\mathrm{CFM}}(\theta)
&= \mathbb{E}_{\tau, \mathbf{x}_0, \mathbf{x}_1}\!\left[\|\mathbf{v}_\theta(\mathbf{x}_\tau, \tau)\|_2^2\right]
- 2\,\mathbb{E}_{\tau, \mathbf{x}_0, \mathbf{x}_1}\!\left[\mathbf{v}_\theta(\mathbf{x}_\tau, \tau)^\top \mathbf{u}_\tau\right] + C_2,
\end{aligned}$$

where $C_1 = \mathbb{E}[\|\mathbf{v}_\tau\|_2^2]$ and $C_2 = \mathbb{E}[\|\mathbf{u}_\tau\|_2^2]$ do not depend on $\theta$. Applying the **law of iterated expectations** to the cross-term in $\mathcal{L}_{\mathrm{CFM}}$:

$$\begin{aligned}
\mathbb{E}_{\mathbf{x}_0, \mathbf{x}_1}\!\left[\mathbf{v}_\theta(\mathbf{x}_\tau, \tau)^\top \mathbf{u}_\tau\right]
&= \mathbb{E}_{\mathbf{x}_\tau}\!\Bigl[\mathbf{v}_\theta(\mathbf{x}_\tau, \tau)^\top \,\mathbb{E}\!\left[\mathbf{u}_\tau \mid \mathbf{x}_\tau\right]\Bigr]
= \mathbb{E}_{\mathbf{x}_\tau}\!\left[\mathbf{v}_\theta(\mathbf{x}_\tau, \tau)^\top \mathbf{v}_\tau(\mathbf{x}_\tau)\right].
\end{aligned}$$

Subtracting the two losses gives $\mathcal{L}_{\mathrm{CFM}}(\theta) - \mathcal{L}_{\mathrm{FM}}(\theta) = C_2 - C_1$, a constant independent of $\theta$. Their parameter gradients are therefore identically equal:

$$\begin{aligned}
\nabla_\theta \mathcal{L}_{\mathrm{FM}}(\theta)
&= \nabla_\theta \mathcal{L}_{\mathrm{CFM}}(\theta)
= \nabla_\theta\, \mathbb{E}_{\tau \sim \mathcal{U}(0,1),\,\mathbf{x}_0 \sim p_0,\,\mathbf{x}_1 \sim p_1}\!\Bigl[\bigl\|\mathbf{v}_\theta\bigl((1-\tau)\mathbf{x}_0 + \tau\mathbf{x}_1,\ \tau\bigr) - (\mathbf{x}_1 - \mathbf{x}_0)\bigr\|_2^2\Bigr].
\end{aligned}\tag{0-24}$$

This proof explains why OT-CFM training takes just three lines of code: draw $\tau \in [0, 1]$, linearly interpolate $\mathbf{x}_\tau$, and regress onto $\mathbf{x}_1 - \mathbf{x}_0$ with MSE.

![Figure 92: Geometric comparison between straight OT-CFM transport paths and curved diffusion trajectories](../figures_en/fig92_concept_otcfm_vs_diffusion.png)

Figure 92 highlights the core geometric intuition: curved diffusion paths bend repeatedly, so large integration steps veer off-manifold, whereas straight OT-CFM conditional trajectories straighten the marginal flow as well, achieving low truncation error in just $4\text{–}16$ steps.

<a name="sec-0-5-2"></a>

### 0.5.2 Euler & Midpoint ODE Integrators and Classifier-Free Guidance (CFG)

At inference time, we draw $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, divide $[0, 1]$ into $N$ uniform steps of size $\Delta\tau = 1 / N$, and march $\mathbf{x}_0$ to $\mathbf{x}_1$ with an explicit ODE solver. Audio flow-matching systems predominantly use **Forward Euler** and **Midpoint (RK2)**:

$$\begin{aligned}
\text{Euler:}\quad \mathbf{x}_{\tau + \Delta\tau} &= \mathbf{x}_\tau + \Delta\tau\,\mathbf{v}_\theta(\mathbf{x}_\tau, \tau),\\
\text{Midpoint:}\quad \mathbf{x}_{\tau + \Delta\tau / 2} &= \mathbf{x}_\tau + \frac{\Delta\tau}{2}\,\mathbf{v}_\theta(\mathbf{x}_\tau, \tau), \qquad
\mathbf{x}_{\tau + \Delta\tau} = \mathbf{x}_\tau + \Delta\tau\,\mathbf{v}_\theta\!\left(\mathbf{x}_{\tau + \Delta\tau / 2},\ \tau + \frac{\Delta\tau}{2}\right).
\end{aligned}\tag{0-25}$$

By Taylor expansion, Euler costs $1$ neural function evaluation ($1\ \mathrm{NFE}$) per step with global truncation error $O(\Delta\tau)$—and is exact even at $N = 1$ along a straight constant-velocity line. Midpoint probes the half-step velocity to cut global error to $O(\Delta\tau^2)$ along curved flows, at the price of $2\ \mathrm{NFE}$ per step.

In TTS or text-to-audio synthesis, generated Mel spectrograms must adhere tightly to conditioning $\mathbf{c}$ (text, speaker reference, or prompt), whereas plain conditional sampling $\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c})$ often sounds overly smooth.

During training, dropping $\mathbf{c}$ to a null condition $\varnothing$ with probability around $10\%$ teaches one network both conditional velocity $\mathbf{v}_c = \mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c})$ and unconditional velocity $\mathbf{v}_u = \mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing)$. Inference applies **Classifier-Free Guidance (CFG)** with guidance scale $w_{\mathrm{cfg}}$ (global symbol `N5`):

$$\begin{aligned}
\tilde{\mathbf{v}}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c})
&= (1 - w_{\mathrm{cfg}})\,\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing)
+ w_{\mathrm{cfg}}\,\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) \\
&= \mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing)
+ w_{\mathrm{cfg}}\bigl(\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) - \mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing)\bigr).
\end{aligned}\tag{0-26}$$

Check every boundary point and cross-repository convention in Eq. (0-26):

- **$w_{\mathrm{cfg}} = 0$**: Conditional term vanishes, yielding pure unconditional generation $\tilde{\mathbf{v}}_\theta = \mathbf{v}_u$.
- **$w_{\mathrm{cfg}} = 1$**: Unconditional terms cancel, recovering unguided conditional generation $\tilde{\mathbf{v}}_\theta = \mathbf{v}_c$ (Exercise `E00-15`).
- **$w_{\mathrm{cfg}} > 1$**: Extrapolates along the conditional contrast $(\mathbf{v}_c - \mathbf{v}_u)$, sharpening adherence to $\mathbf{c}$.
- **Cross-repo notation warning**: Some codebases write $\tilde{\mathbf{v}}_\theta = \mathbf{v}_c + \alpha_{\mathrm{cfg}}(\mathbf{v}_c - \mathbf{v}_u)$, which shifts the parameter by $\alpha_{\mathrm{cfg}} = w_{\mathrm{cfg}} - 1$. Thus $w_{\mathrm{cfg}} = 3.0$ here equals $\alpha_{\mathrm{cfg}} = 2.0$ there; always verify definitions before porting hyperparameters.

<a name="sec-0-5-3"></a>

### 0.5.3 Anchor Calculation 0-5 (1D Gaussian OT-CFM, Euler Exactness & CFG Overshoot)

> **Anchor Calculation 0-5: OT-CFM Straight-Line Exactness & CFG Overshoot (matches `E00-15`)**
>
> **Part 1 (constant-velocity path & CFG boundary check, `E00-15`)**: Take $x_0 = -1.0$, $x_1 = 3.0$, and constant velocity $u = x_1 - x_0 = 4.0$. Running $N = 4$ Euler steps ($\Delta\tau = 0.25$) adds $\Delta\tau \cdot u = 1.0$ per step along $-1.0 \to 0.0 \to 1.0 \to 2.0 \to \mathbf{3.0}$, hitting the target with zero error. For $v_c = 2.0$ and $v_u = 0.5$ in Eq. (0-26), $w_{\mathrm{cfg}} = 1.0$ gives $\tilde{v} = 0.5 + 1.0(2.0 - 0.5) = \mathbf{2.0}$ (exact $v_c$), while $w_{\mathrm{cfg}} = 3.0$ gives $\tilde{v} = 0.5 + 3.0(1.5) = \mathbf{5.0}$.
>
> **Part 2 (1D marginal Gaussian OT transport & CFG overshoot)**: Transport $\mathcal{N}(0, 1)$ to $\mathcal{N}(\mu, \sigma_1^2)$ with $\sigma_1 = 0.5$, unconditional mean $\mu_u = 0.0$, and conditional mean $\mu_c = 2.0$. The exact marginal OT velocity is $v(x, \tau; \mu) = \mu - \frac{1 - \sigma_1}{1 - (1 - \sigma_1)\tau}(x - \tau \mu) = \mu - \frac{0.5}{1 - 0.5\tau}(x - \tau \mu)$. Starting at $x_0 = -1.0$ with $N = 2$ Euler steps ($\Delta\tau = 0.5$):
>
> - **Unguided ($w_{\mathrm{cfg}} = 1.0$)**: Step 1 ($\tau = 0.0$) gives $v_c = 2.0 - 0.5(-1.0) = 2.5000$ and $x_{0.5} = -1.0 + 0.5 \times 2.5000 = \mathbf{0.2500}$; Step 2 ($\tau = 0.5$) gives $v_c = 2.0 - \frac{0.5}{0.75}(0.25 - 1.0) = 2.0 - (-0.5) = 2.5000$ (constant velocity) and $x_1 = 0.25 + 0.5 \times 2.5000 = \mathbf{1.5000}$. Against the exact OT endpoint $\mu_c + \sigma_1 x_0 = 2.0 + 0.5(-1.0) = 1.5000$, **discretization error is strictly zero**.
>
> - **Strong guidance ($w_{\mathrm{cfg}} = 2.0$)**: Step 1 ($\tau = 0.0$) gives $v_u = 0 - 0.5(-1.0) = 0.5000$, $v_c = 2.5000$, $\tilde{v} = 0.5 + 2.0(2.5 - 0.5) = 4.5000$, and $x_{0.5} = -1.0 + 0.5 \times 4.5000 = \mathbf{1.2500}$; Step 2 ($\tau = 0.5$) gives $v_u = 0 - \frac{0.5}{0.75}(1.25) = -0.8333$, $v_c = 2.0 - \frac{0.5}{0.75}(1.25 - 1.0) = 1.8333$, $\tilde{v} = -0.8333 + 2.0(1.8333 + 0.8333) = 4.5000$, and $x_1 = 1.25 + 0.5 \times 4.5000 = \mathbf{3.5000}$.

Comparing those two endpoints is eye-opening: $w_{\mathrm{cfg}} = 1.0$ lands squarely within $1\sigma_1$ of $\mathcal{N}(2.0, 0.5^2)$ at $1.50$, whereas $w_{\mathrm{cfg}} = 2.0$ slingshots the sample out to $3.50$ ($+3\sigma_1$ beyond the mean). In Mel spectrogram synthesis, such overshoot saturates high-frequency energy and triggers harsh metallic ringing and hiss through the neural vocoder.

![Figure 5: 3-frame CTC forward DP lattice and 1D OT-CFM flow-matching/CFG trajectory comparison](../figures_en/fig05_ch00_ctc_otcfm_toy.png)

Figure 5 pairs both halves of Gate 2b: the left panel visualizes Anchor Calculation 0-4's CTC state lattice with allowed and forbidden skip transitions, while the right panel contrasts unguided straight paths against strong CFG trajectories that overshoot the target support.

**Failure Boundary**: CFG doubles per-step inference compute by evaluating both conditional and unconditional branches, and excessive $w_{\mathrm{cfg}}$ pushes trajectories off the data manifold into clipped spectrograms and robotic timbre. Production audio flow-matching models typically cap $w_{\mathrm{cfg}} \in [1.5, 3.0]$ or distill CFG into a single forward pass (Chapter 12).

---

<a name="sec-0-6"></a>

## 0.6 Book-Wide Equation Index & 16 Zero-GPU Foundation Exercises (E00-01 to E00-16)

You have now cleared all four foundational gates in Chapter 0. Before advancing to Chapter 1, keep the equation cross-reference table below handy, then verify your understanding with all 16 deterministic zero-GPU exercises.

<a name="sec-0-6-1"></a>

### 0.6.1 Core Equation & Downstream Chapter Dependency Table

The table below maps all 26 numbered equations in this chapter to downstream core and extension chapters; consult Appendix C (`21_appendix-advanced-math.md`) on demand for Gate 3 tools.

| Gate | Equation Numbers | Core Mathematical Tools | Directly Used In |
|---|---|---|---|
| **Gate 1A** | `(0-1)`–`(0-4)` | Nyquist aliasing, PCM SQNR, bitrate arithmetic, decibels & averaging trap | Chapters 1, 2, 3, 10, 13 |
| **Gate 1A** | `(0-5)`–`(0-7)` | Dot product & cosine, stable Softmax, cross-entropy, KL & perplexity | Chapters 1, 5, 6, 7, 11, 13 |
| **Gate 1B** | `(0-8)`–`(0-10)` | DFT/Parseval, STFT/Hann COLA, HTK/Slaney Mel spectrograms | Chapters 2, 3, 5, 6, 14 |
| **Gate 1B** | `(0-11)` | 1D strided/dilated/causal conv & receptive-field recurrence (wav2vec 2.0, Mimi) | Chapters 2, 3, 9, 12 |
| **Gate 1B** | `(0-12)`–`(0-15)` | Self/cross-attention, GQA, KV memory, 1D RoPE & 3D TMRoPE | Chapters 2, 4, 5, 7, 9, 12, 17 |
| **Gate 2a** | `(0-16)`–`(0-19)` | VQ-VAE, STE, EMA dead-code reset, RVQ energy decay & FSQ/LFQ | Chapters 3, 4, 6, 8, 15 |
| **Gate 2b** | `(0-20)`–`(0-22)` | CTC collapsing & forward–backward DP, multi-stream AR, Delay Pattern & RQ | Chapters 4, 5, 6, 9 |
| **Gate 2b** | `(0-23)`–`(0-26)` | Continuity equation, OT-CFM gradient equivalence, Euler/Midpoint & CFG | Chapters 3, 6, 8, 12, 15 |
| **Gate 3 (On-Demand)** | Appendix C (`21_appendix-advanced-math.md`) | Audio RL (DPO/GRPO/GSPO/DiffRO), discrete diffusion, InfoNCE/FAD, FOA acoustics, queueing latency, Hessian quantization | Chapters 11–18 (not needed on first pass) |

Beyond these four core gates, localized architecture primitives are introduced via self-contained micro-bridges right where first needed: InfoNCE and Gumbel-Softmax in [Ch. 2 §2.3](02_acoustic-frontends-ssl.md#sec-2-3), adversarial GAN discriminators and DiT in [Ch. 3 §3.1](03_neural-codecs-tokenizers.md#sec-3-1) and [Ch. 6](06_tts-speech-generation.md), sparse MoE and Gated DeltaNet in [Ch. 4 §4.4](04_multistream-omni-architectures.md#sec-4-4), and HBM memory-bandwidth rooflines in [Ch. 10 §10.4](10_voice-agent-engineering.md#sec-10-4) linking to [Ch. 12 §12.1](12_streaming-serving-edge.md#sec-12-1).

<a name="sec-0-6-2"></a>

### 0.6.2 Chapter Exercises (E00-01 to E00-16)

This section collects all 16 deterministic zero-GPU exercises for Chapter 0 in their original `E00-01`–`E00-16` order. To support progressive self-testing without changing any ID or anchor, the table below organizes them into two tiers:

| Tier | Recommended Exercises | Core Topics Covered |
|---|---|---|
| **Core & Foundational Exercises** | `E00-01`–`E00-09`, `E00-11`, `E00-12`, `E00-14` | PCM SQNR & decibels, stable Softmax/CE/PPL, KL asymmetry, STFT COLA perfect reconstruction, Log-Mel spectrograms, wav2vec 2.0 & Mimi receptive fields, causal attention, GQA & KV cache, 2-stage RVQ, FSQ mixed-radix coding, and Delay Pattern grids |
| **★ Advanced & Frontier Exercises** | `E00-10`, `E00-13`, `E00-15`, `E00-16` | 1D RoPE relative shift invariance & 3D TMRoPE audio-video clock sync, 3-frame exact CTC forward DP, OT-CFM Euler straight-line exactness & CFG boundaries, and Gate 2 end-to-end integration (Log-Mel → Delay Grid → Causal KV memory) |

> **Scope & Reproduction Note**: All 16 exercises are verified deterministically in pure NumPy by [`math_foundations.py`](../codes/chapters/ch00/core/math_foundations.py) and [`chapter00_exercises.py`](../codes/chapters/ch00/chapter00_exercises.py); shared environment and listening conventions appear in the [15-Minute Quickstart](00a_quickstart.md). Run the command below from the repository root to check every answer on CPU in under half a second:

```bash
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises
```

<a id="e00-01"></a>

#### E00-01: Why Does Each PCM Bit Add 6.02 dB While Power and Amplitude Differ by 2×?

Using Eqs. (0-2) and (0-4), compute the theoretical full-scale sinusoidal signal-to-quantization-noise ratio (SQNR, in $\mathrm{dB}$) for $8$-bit and $16$-bit uniform linear PCM. Then compute the decibel equivalents of a $2\times$ power ratio and a $2\times$ equal-impedance amplitude ratio, explaining why the two logarithmic prefactors differ by a factor of two.

**Reference Answer**: Substituting $B_{\mathrm{bit}} = 8$ and $B_{\mathrm{bit}} = 16$ into $\mathrm{SQNR}_{\mathrm{dB}} = 6.0206\,B_{\mathrm{bit}} + 1.7609$ gives an SQNR of $\mathbf{49.9257\ \mathrm{dB}}$ for $8$-bit uniform PCM and $\mathbf{98.0905\ \mathrm{dB}}$ for $16$-bit uniform PCM. Every extra bit adds $20\log_{10} 2 \approx 6.0206\ \mathrm{dB}$ (so $8$ extra bits add $+48.1648\ \mathrm{dB}$).

Decibels always measure power ratios: doubling power yields $10\log_{10} 2 \approx \mathbf{3.0103\ \mathrm{dB}}$, whereas doubling amplitude at equal impedance quadruples power and yields $20\log_{10} 2 \approx \mathbf{6.0206\ \mathrm{dB}}$. Boundary condition: this SQNR formula assumes a full-scale input with uniform white quantization error; quiet speech $20\ \mathrm{dB}$ below full scale loses $20\ \mathrm{dB}$ of effective SQNR.

<a id="e00-02"></a>

#### E00-02: Why Is Numerically Stable Softmax Invariant to Additive Shifts?

Given logits $\mathbf{z} = [2.0, 1.0, 0.0]^\top$ with target class index $0$, use Eqs. (0-5) and (0-6) to compute the leading probability $p_0$, cross-entropy loss $\mathcal{L}_{\mathrm{CE}}$ (in $\mathrm{nats}$), and perplexity $\mathrm{PPL}$. Then add $+1000.0$ to every entry of $\mathbf{z}$ and verify the maximum absolute discrepancy after max-shift stabilization.

**Reference Answer**: Subtracting $m = 2.0$ shifts the logits to $[0.0, -1.0, -2.0]^\top$, yielding partition sum $Z = 1 + e^{-1} + e^{-2} \approx 1.503215$. This gives $p_0 = 1 / Z \approx \mathbf{0.665241}$ (with $p_1 \approx 0.244728$ and $p_2 \approx 0.090031$), cross-entropy loss $\mathcal{L}_{\mathrm{CE}} = -\ln p_0 = \ln Z \approx \mathbf{0.407606\ \mathrm{nats}}$, and perplexity $\mathrm{PPL} = e^{\mathcal{L}_{\mathrm{CE}}} = Z \approx \mathbf{1.503215}$.

Adding any constant $c = 1000.0$ raises the maximum to $m + c$, so every difference $(z_k + c) - (m + c) = z_k - m$ remains bit-for-bit identical and the maximum absolute probability error is strictly $\mathbf{0.0}$. Without max-subtraction, evaluating $e^{1002}$ overflows IEEE 754 double precision to `inf`, producing `inf / inf = NaN`.

<a id="e00-03"></a>

#### E00-03: Why Does Swapping the Arguments of KL Divergence Change Its Value?

Take two binary probability distributions $p = [0.8, 0.2]^\top$ and $q = [0.5, 0.5]^\top$. Using Eq. (0-7), evaluate both the forward divergence $D_{\mathrm{KL}}(p \| q)$ and the reverse divergence $D_{\mathrm{KL}}(q \| p)$ in $\mathrm{nats}$, and explain what this asymmetry implies for audio model distillation and reinforcement learning regularization.

**Reference Answer**: Weighting log-ratios by $p$ gives the forward KL divergence:

$$
D_{\mathrm{KL}}(p \| q) = 0.8\ln\!\left(\frac{0.8}{0.5}\right) + 0.2\ln\!\left(\frac{0.2}{0.5}\right) = 0.8\ln 1.6 + 0.2\ln 0.4 \approx \mathbf{0.192745\ \mathrm{nats}}.
$$

Weighting by $q$ instead yields the reverse KL divergence:

$$
D_{\mathrm{KL}}(q \| p) = 0.5\ln\!\left(\frac{0.5}{0.8}\right) + 0.5\ln\!\left(\frac{0.5}{0.2}\right) = 0.5\ln(0.625 \times 2.5) \approx \mathbf{0.223144\ \mathrm{nats}}.
$$

The gap of $0.030399\ \mathrm{nats}$ confirms that KL divergence is asymmetric and not a true metric. Minimizing forward KL encourages mode-covering behavior across the target support, whereas minimizing reverse KL favors mode-seeking concentration around a dominant peak, so distillation and RL penalties must specify direction explicitly.

<a id="e00-04"></a>

#### E00-04: How Do Hann-Windowed STFT and WOLA Achieve Machine-Zero Reconstruction?

At $f_s = 16\ \mathrm{kHz}$, synthesize a $1680$-sample ($400 + 8 \times 160$) two-tone signal $x[n] = \sin(2\pi \cdot 440\,n / f_s) + 0.5\cos(2\pi \cdot 1000\,n / f_s)$. Compute its one-sided real STFT with a periodic Hann window of length $N_{\mathrm{fft}} = 400$ ($25\ \mathrm{ms}$) and hop $H = 160$ ($10\ \mathrm{ms}$), invert via Eq. (0-9) WOLA, and find the spectrogram dimensions and maximum absolute error over interior interval $[400, 1280)$.

**Reference Answer**: One-sided frequency bins equal $N_{\mathrm{fft}} / 2 + 1 = 400 / 2 + 1 = 201$, and unpadded complete frames equal $1 + (1680 - 400) / 160 = 9$, giving a complex spectrogram of shape $\mathbf{201 \times 9}$. At hop $H = 160$ ($60\%$ overlap), the squared periodic Hann window sum $\sum_\ell w^2[n - \ell H]$ is strictly positive throughout the interior.

Pointwise squared-window normalization in inverse STFT achieves a maximum interior reconstruction error of $\mathbf{6.66 \times 10^{-16}}$ (exact script value $6.661338 \times 10^{-16}$), at the double-precision rounding floor. Boundary note: the first and last $400$ samples lack full overlap, and substituting a symmetric window or omitting squared-window normalization introduces amplitude ripple.

<a id="e00-05"></a>

#### E00-05: Does Projecting a Power Spectrogram onto 80 Mel Bands Change Frame Rate?

Pass the $16\ \mathrm{kHz}$, $1680$-sample signal from E00-04 through an $80$-band HTK triangular Mel filterbank ($N_{\mathrm{fft}} = 400$, $H = 160$, log floor $10^{-10}$) following Eq. (0-10). Determine the output Log-Mel matrix dimensions and its temporal frame rate.

**Reference Answer**: Multiplying the $80 \times 201$ Mel filterbank matrix into the $201 \times 9$ STFT power spectrogram compresses only the frequency axis from $201$ linear bins to $80$ perceptual Mel bands while preserving all $9$ time frames, producing shape $\mathbf{80 \times 9}$.

The temporal frame rate depends solely on sampling rate and hop size: $f_{\mathrm{stft}} = f_s / H = 16000 / 160 = \mathbf{100.0\ \mathrm{Hz}}$ ($10\ \mathrm{ms}$ per frame). Because Mel pooling discards complex phase and merges high-frequency linear bins irreversibly, waveform synthesis must rely on a neural vocoder (Chapters 3 and 6).

<a id="e00-06"></a>

#### E00-06: Tracing Cumulative Stride and Receptive Field in wav2vec 2.0

The wav2vec 2.0 convolutional front end processes $16\ \mathrm{kHz}$ waveforms through seven 1D convolutional layers with `(kernel, stride)` pairs $(10, 5)$, $(3, 2)$, $(3, 2)$, $(3, 2)$, $(3, 2)$, $(2, 2)$, and $(2, 2)$ (all dilation $1$). Apply Eq. (0-11) layer by layer to obtain cumulative stride, receptive field (in samples and milliseconds), and output frame rate.

**Reference Answer**: Starting from $S_0 = 1$ and $R_0 = 1$ with $R_\ell = R_{\ell-1} + (k_\ell - 1) S_{\ell-1}$ and $S_\ell = S_{\ell-1} s_\ell$, layer $1$ yields $R_1 = 10, S_1 = 5$. The next four $(3, 2)$ layers step through $R = 20, 40, 80, 160$ and $S = 10, 20, 40, 80$, and the final two $(2, 2)$ layers reach $R_6 = 240, S_6 = 160$ and terminal values $R_7 = \mathbf{400}$ and $S_7 = \mathbf{320}$.

At $16\ \mathrm{kHz}$, a cumulative stride of $320$ samples equals $\mathbf{20.0\ \mathrm{ms}}$ (frame rate $16000 / 320 = \mathbf{50.0\ \mathrm{Hz}}$), and the receptive field of $400$ samples equals $\mathbf{25.0\ \mathrm{ms}}$. Thus wav2vec 2.0's convolutional front end deliberately mirrors the classic $25\ \mathrm{ms}$ window and $20\ \mathrm{ms}$ hop of short-time speech analysis.

<a id="e00-07"></a>

#### E00-07: How Does Mimi Compress 24 kHz Waveforms Down to 12.5 Hz?

Mimi's SEANet encoder stacks five strided 1D convolutions on $24\ \mathrm{kHz}$ audio with kernel widths $(8, 10, 12, 16, 4)$ and strides $(4, 5, 6, 8, 2)$ (all dilation $1$). Use Eq. (0-11) to compute the total downsampling factor, token frame rate, and receptive field duration, and contrast the streaming latency implications against E00-06.

**Reference Answer**: Multiplying all five strides yields a total downsampling factor of $S_5 = 4 \times 5 \times 6 \times 8 \times 2 = \mathbf{1920}$ samples. At $24\ \mathrm{kHz}$, each frame spans $1920 / 24000 = 80.0\ \mathrm{ms}$, producing an exact token rate of $24000 / 1920 = \mathbf{12.5\ \mathrm{Hz}}$.

Accumulating receptive field via Eq. (0-11) progresses through $1 \to 8 \to 44 \to 264 \to 2064 \to \mathbf{4944}$ samples, or $\mathbf{206.0\ \mathrm{ms}}$. Compared with E00-06's $50\ \mathrm{Hz}$ rate, $12.5\ \mathrm{Hz}$ shrinks sequence length by $4\times$ and quadratic attention cost by $16\times$, while committing $80.0\ \mathrm{ms}$ of inherent algorithmic framing delay per step.

<a id="e00-08"></a>

#### E00-08: Hand-Checking 2 × 2 Causal Scaled Dot-Product Attention

Let single-head query and key matrices be $\mathbf{Q} = \mathbf{K} = \mathbf{I}_2$ ($d_k = 2$) and value matrix be $\mathbf{V} = \operatorname{diag}(10, 20)$. Apply strict upper-triangular causal masking via Eq. (0-12), then compute row-$0$ attention weights $w_{0,0}, w_{0,1}$, row-$0$'s leading output entry, and row-$1$'s full weight and output vectors.

**Reference Answer**: Unmasked scaled scores equal $\mathbf{Q}\mathbf{K}^\top / \sqrt{2} = \operatorname{diag}(1/\sqrt{2}, 1/\sqrt{2})$. Causal masking sets future entry $(0, 1)$ to $-\infty$, forcing Softmax weights $w_{0,0} = \mathbf{1.0}$ and $w_{0,1} = \mathbf{0.0}$, so row $0$ outputs $[10.0, 0.0]$ with leading entry $\mathbf{10.0}$.

Row $1$ attends to both positions $0$ and $1$ with scaled scores $[0, 1/\sqrt{2}] \approx [0, 0.707107]$, yielding weights $[0.330238, 0.669762]$ and output $[3.302385, 13.395231]$. Setting masked scores to $0$ instead of $-\infty$ would leave $e^0 = 1$, leaking future token $1$'s values into step $0$ and breaking autoregression.

<a id="e00-09"></a>

#### E00-09: How Does Grouped-Query Attention Map Query Heads and Shrink KV Memory?

Consider Grouped-Query Attention (GQA) with $H_q = 4$ query heads and $H_{\mathrm{kv}} = 2$ key–value heads ($T = 3$, $d_h = 2$). All query and key entries equal $1.0$, KV group $0$ values are all $1.0$, and KV group $1$ values are all $5.0$. Find the causal outputs of query heads $0$ and $2$, then compute KV-cache VRAM (in binary $\mathrm{MiB}$) via Eq. (0-13) for $L = 32$, $H_{\mathrm{kv}} = 8$, $d_h = 128$, $S = 4096$, $B = 1$, and $b_{\mathrm{elem}} = 2$.

**Reference Answer**: Each KV head serves a group of $g = H_q / H_{\mathrm{kv}} = 2$ query heads. Query heads $0$ and $1$ read KV head $0$, so any convex combination of its constant-$1.0$ values outputs $\mathbf{1.0}$; query heads $2$ and $3$ read KV head $1$ and output $\mathbf{5.0}$.

By Eq. (0-13), KV-cache size equals $2 \times 32 \times 1 \times 8 \times 4096 \times 128 \times 2 = 536{,}870{,}912\ \mathrm{bytes}$, which divides by $2^{20}$ to exactly $\mathbf{512.0\ \mathrm{MiB}}$. Compared to standard multi-head attention ($H_{\mathrm{kv}} = 32$ requiring $2048\ \mathrm{MiB}$), $4:1$ grouping saves $75\%$ of long-context audio KV memory while scaling linearly with $S$.

<a id="e00-10"></a>

#### E00-10: Verifying 1D RoPE Shift Invariance and 3D TMRoPE Clock Alignment

Take $\mathbf{a} = [1.0, 2.0, -1.0, 0.5]^\top$ and $\mathbf{b} = [0.5, -1.5, 2.0, 1.0]^\top$ with rotation base $\theta_0 = 10000$. Using Eq. (0-14), compute the 1D RoPE rotated inner products at position pairs $(0, 3)$ and $(7, 10)$ and their absolute discrepancy. Then, using Eq. (0-15) for a $2.0\ \mathrm{s}$ audio–video stream ($25\ \mathrm{Hz}$ audio, $2\ \mathrm{fps}$ video, $40\ \mathrm{ms}$ clock tick), find the audio tick count and video tick sequence.

**Reference Answer**: Both $(0, 3)$ and $(7, 10)$ share relative displacement $\Delta m = 3$, and orthogonality guarantees $\mathbf{R}_{m_1}^\top \mathbf{R}_{m_2} = \mathbf{R}_{m_2 - m_1}$. Evaluating both 2D rotation blocks (Anchor Calculation 0-2) gives an inner product of $\mathbf{1.388447}$ in both cases, with double-precision discrepancy $\mathbf{4.44 \times 10^{-16}}$ (script value $4.440892 \times 10^{-16}$).

On a shared $40\ \mathrm{ms}$ clock, $25\ \mathrm{Hz}$ audio steps by exactly $1$ tick per frame, yielding $\mathbf{50}$ consecutive ticks ($0, 1, \dots, 49$). Video at $2\ \mathrm{fps}$ steps by $500\ \mathrm{ms}$ ($12.5$ ticks), rounding timestamps $0, 0.5, 1.0, 1.5\ \mathrm{s}$ onto ticks $\mathbf{0, 12, 25, 38}$ so both modalities lock to wall-clock time despite a $12.5\times$ rate mismatch.

<a id="e00-11"></a>

#### E00-11: How Does Two-Stage RVQ Drive Residual Reconstruction Error to Zero?

Given two feature frames $\mathbf{z}^{(0)} = [1.2, -0.8]^\top$ and $\mathbf{z}^{(1)} = [-0.9, 1.1]^\top$ with stage-$1$ codebook $\mathcal{C}_1 = \{[1.0, -1.0]^\top, [-1.0, 1.0]^\top\}$ and stage-$2$ codebook $\mathcal{C}_2 = \{[0.2, 0.2]^\top, [0.1, 0.1]^\top\}$, run two-stage nearest-neighbor RVQ via Eq. (0-18). Report both frames' codebook index pairs and compare per-coordinate mean-squared error (MSE) after stage $1$ and stage $2$.

**Reference Answer**: At stage $1$, $\mathbf{z}^{(0)}$ is closest to $\mathbf{e}_{1,0} = [1.0, -1.0]^\top$ (index $0$), leaving residual $\mathbf{r}_1^{(0)} = [0.2, 0.2]^\top$; $\mathbf{z}^{(1)}$ is closest to $\mathbf{e}_{1,1} = [-1.0, 1.0]^\top$ (index $1$), leaving $\mathbf{r}_1^{(1)} = [0.1, 0.1]^\top$. Stage-$1$ per-coordinate MSE is $(0.2^2 + 0.2^2 + 0.1^2 + 0.1^2) / 4 = 0.025$.

At stage $2$, $\mathbf{r}_1^{(0)}$ matches index $0$ and $\mathbf{r}_1^{(1)}$ matches index $1$ identically, giving index pairs $\mathbf{(0, 0)}$ and $\mathbf{(1, 1)}$. Summing both stages reconstructs the original vectors exactly, driving final MSE to $\mathbf{0.0}$ and illustrating how early RVQ stages capture coarse structure while later stages absorb shrinking residuals.

<a id="e00-12"></a>

#### E00-12: Implicit FSQ Vocabulary Size and Collision-Free Mixed-Radix Coding

Using Eq. (0-19), compute the implicit vocabulary sizes of S3Tokenizer-style $[3]^8$ and official 8D NeuCodec $[4, 4, 4, 4, 4, 4, 4, 4]$ ($[4]^8$) Finite Scalar Quantization (FSQ), verify NeuCodec's $50\ \mathrm{Hz}$ bitrate and saturated boundary IDs for $[-5.0]^8$ and $[5.0]^8$, and compute the mixed-radix token IDs on the 3D toy grid $L = [3, 3, 3]$ for $[0.0, 0.0, 0.0]^\top$ and $[5.0, 5.0, 5.0]^\top$.

**Reference Answer**: The implicit vocabulary is $|\mathcal{V}| = \prod_d L_d$. S3Tokenizer-style $[3]^8$ yields $3^8 = \mathbf{6561}$ codes, while official 8D NeuCodec $[4, 4, 4, 4, 4, 4, 4, 4]$ yields $4^8 = \mathbf{65{,}536}$ codes ($16\ \mathrm{bits/frame}$, giving $50 \times 16 = \mathbf{800.0\ \mathrm{bps}}$ at $50\ \mathrm{Hz}$).

On NeuCodec's $[4]^8$ lattice, each axis has half-width $h_j = 1.5$ and digits in $\{0, 1, 2, 3\}$: shifting by $+1.5$ before rounding maps $[-5.0]^8$ to all-$0$ digits and $[5.0]^8$ to all-$3$ digits, giving exact boundary indices `neucodec_boundary_ids: [0, 65535]`. For $L = [3, 3, 3]$, strides are $(9, 3, 1)$, so $[0.0, 0.0, 0.0]^\top$ maps to digits $(1, 1, 1)$ with ID $\mathbf{13}$ and $[5.0, 5.0, 5.0]^\top$ maps to $(2, 2, 2)$ with ID $\mathbf{26}$. FSQ eliminates dead-code EMA resets provided latent variance spans each bounded axis.

<a id="e00-13"></a>

#### E00-13: 3-Frame Exact CTC Forward Dynamic Programming vs. Complement Enumeration

Over alphabet $\{\varnothing, \mathrm{a}\}$ (indices $0$ and $1$) with target transcript $\mathbf{y} = (\mathrm{a})$, suppose three frames emit probabilities $[0.5, 0.5]$, $[0.4, 0.6]$, and $[0.7, 0.3]$. Compute marginal probability $P(\mathrm{a} \mid \mathbf{X})$ via both Eq. (0-21) log-space forward DP and complement path enumeration, verifying their exact discrepancy and resulting CTC loss.

**Reference Answer**: With extended sequence $\mathbf{y}' = (\varnothing, \mathrm{a}, \varnothing)$, filling the forward DP lattice (Anchor Calculation 0-4) produces $\alpha_1 = (0.50, 0.50, 0.00)$, $\alpha_2 = (0.20, 0.60, 0.20)$, and $\alpha_3 = (0.14, 0.24, 0.56)$. Terminal summation yields $P(\mathrm{a} \mid \mathbf{X}) = \alpha_3(2) + \alpha_3(3) = 0.24 + 0.56 = \mathbf{0.8}$.

Among all $2^3 = 8$ paths, only two fail to collapse to `"a"`: $(\varnothing, \varnothing, \varnothing)$ with probability $0.5 \times 0.4 \times 0.7 = 0.14$ and $(\mathrm{a}, \varnothing, \mathrm{a})$ with probability $0.5 \times 0.4 \times 0.3 = 0.06$. Their complement gives $1.0 - 0.14 - 0.06 = \mathbf{0.8}$ with exact discrepancy $\mathbf{0.0}$ and loss $-\ln 0.8 \approx 0.223144\ \mathrm{nats}$. Skipping from $s = 1$ to blank state $s = 3$ is forbidden, otherwise the all-blank path leaks into the target sum.

<a id="e00-14"></a>

#### E00-14: Building a MusicGen Delay-Pattern Grid and Locating First-Audio Readiness

For an audio clip of $T = 4$ frames and $Q = 4$ RVQ codebooks, construct the Delay Pattern scheduling grid ($\Delta_q = q - 1$, $q = 1, \dots, 4$) from Eq. (0-22), using $-1$ for inactive padding slots. Find the total backbone steps, grid dimensions, startup slice at step $0$, and steady-state slice at step $3$.

**Reference Answer**: Total macro steps equal $S = T + Q - 1 = 4 + 4 - 1 = 7$, forming a $\mathbf{7 \times 4}$ scheduling matrix where entry $(s, q)$ reads source frame $t = s - (q - 1)$ if $0 \le t < T$ and $-1$ otherwise.

At step $0$, source indices are $\mathbf{(0, -1, -1, -1)}$ as only the coarsest codebook starts. By step $3$, indices reach $\mathbf{(3, 2, 1, 0)}$—every codebook is active and frame $0$ holds all four codebooks for the first time, letting a causal vocoder emit the first audio packet. Full staircase delay restores intra-frame conditioning in $Q - 1$ extra steps, at a streaming wait of $(Q - 1)/f_r$ (reaching $560\ \mathrm{ms}$ at $12.5\ \mathrm{Hz}$ with $Q = 8$).

<a id="e00-15"></a>

#### E00-15: Verifying 1D OT-CFM Euler Exactness and CFG Extrapolation Boundaries

Take a 1D Optimal-Transport Conditional Flow Matching path from noise $x_0 = -1.0$ to target $x_1 = 3.0$ with constant velocity $u = x_1 - x_0 = 4.0$. Integrate $N = 4$ forward Euler steps ($\Delta\tau = 0.25$) via Eq. (0-25) and check the endpoint error; then evaluate Eq. (0-26) Classifier-Free Guidance velocity for $v_c = 2.0$ and $v_u = 0.5$ at scales $w_{\mathrm{cfg}} = 1.0$ and $w_{\mathrm{cfg}} = 3.0$.

**Reference Answer**: Each Euler step adds $\Delta\tau \cdot u = 0.25 \times 4.0 = 1.0$, stepping along $-1.0 \to 0.0 \to 1.0 \to 2.0 \to \mathbf{3.0}$ and reaching $x_1 = 3.0$ with zero discretization error because all second and higher trajectory derivatives vanish along a straight line.

Evaluating $\tilde{v} = v_u + w_{\mathrm{cfg}}(v_c - v_u)$ yields $\mathbf{2.0}$ at $w_{\mathrm{cfg}} = 1.0$ (recovering unguided conditional velocity $v_c$ identically) and $\mathbf{5.0}$ at $w_{\mathrm{cfg}} = 3.0$. Boundary note: real marginal audio flows retain slight curvature, and pushing $w_{\mathrm{cfg}}$ too high overshoots the Mel spectrogram support (Anchor Calculation 0-5 Part 2), causing metallic vocoder ringing.

<a id="e00-16"></a>

#### E00-16: End-to-End Gate 2 Capstone (Log-Mel → Delay Grid → Causal KV Memory)

Feed E00-04's $16\ \mathrm{kHz}$, $1680$-sample signal into a $16$-band HTK Log-Mel front end ($N_{\mathrm{fft}} = 400$, $H = 160$), schedule the resulting frames with a $Q = 4$ Delay Pattern, and pass the delayed sequence length $S$ into a lightweight causal decoder ($L = 12$, $H_{\mathrm{kv}} = 4$, $d_h = 64$, $B = 1$, $b_{\mathrm{elem}} = 2$). Compute the Log-Mel frame count $T$, delayed step count $S$, and exact KV-cache memory in bytes.

**Reference Answer**: First, windowing $1680$ samples with $N_{\mathrm{fft}} = 400$ and hop $H = 160$ yields $T = 1 + (1680 - 400) / 160 = \mathbf{9}$ Log-Mel frames (choosing $16$ Mel bands affects feature width, not temporal count).

Second, applying a $Q = 4$ staircase delay pattern (Eq. (0-22)) expands the sequence to $S = T + Q - 1 = 9 + 4 - 1 = \mathbf{12}$ macro steps. Third, substituting $S = 12$ into Eq. (0-13) yields exact KV-cache memory:

$$
M_{\mathrm{KV}} = 2 \times 12 \times 1 \times 4 \times 12 \times 64 \times 2 = \mathbf{147{,}456\ \mathrm{bytes}} \quad (\text{exactly } 144.0\ \mathrm{KiB}).
$$

This end-to-end chain links acoustic hop size, multi-codebook scheduling, and GQA cache sizing into a single closed-form budget—allowing engineers to compute memory and first-packet latency bounds before launching a single training run.

---

To turn these quantization and Mel-spectrogram derivations into hands-on auditory intuition, open the zero-install [Browser Lab 1 (Mel & RVQ Quantization)](../assets/readme/lab/lab01_mel_rvq_codec.html), or continue to [Chapter 1](01_problem-definition.md) to examine the six architectural paradigms linking raw waveforms to omni-modal intelligence.
