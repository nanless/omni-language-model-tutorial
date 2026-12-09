# Chapter 0: Math, Signal & Deep Learning Foundations

🌐 [简体中文](../chapters/00_math-foundations.md) ｜ **English**

When studying speech, general-audio, and omni-modal language models, readers are rarely stopped by the system architectures themselves. More often, the rhythm breaks because the notation spans several distinct disciplines at once.

Classical acoustic signal processing speaks in sampling theorems, decibels, and short-time Fourier transforms. Deep learning uses strided convolutions, scaled dot-product attention, and rotary positional embeddings. Neural audio codecs introduce residual vector quantization and straight-through estimators, while streaming generation and alignment rely on connectionist temporal classification and optimal-transport flow matching.

This chapter organizes every mathematical and deep learning prerequisite for the book's core spine in a **strictly linear, zero-forward-dependency order** across four progressive gates: **Gate 1A → Gate 1B → Gate 2a → Gate 2b**. No complex exponential appears before complex phasors are defined, no multi-stream factorization appears before attention and positional embeddings, and multi-codebook autoregression waits until quantization is established.

The sole starting baseline assumed across the book is undergraduate calculus, basic real linear algebra, elementary probability, and basic Python/NumPy.

Advanced derivations for reinforcement learning alignment, discrete diffusion Markov chains, contrastive learning and Fréchet Audio Distance, spatial acoustics, and second-order Hessian quantization belong to **Gate 3** in Appendix C (`21_appendix-advanced-math.md`). Beginners reading Chapters 0–10a for the first time can skip Gate 3 entirely and consult it on demand for Chapters 11–18; global notation conventions and cross-repository tensor-axis mappings live in Appendix A (`19_appendix-symbols-math.md`).

> **Scope & Reproducibility Note**: This chapter provides 5 pencil-and-paper **Anchor Calculations** (`Anchor Calculation 0-1` through `0-5`), 12 quantitative and conceptual figures, and 4 fixed-gain synthetic audition WAV clips. Every numerical example and all 16 zero-GPU exercises (`E00-01` through `E00-16`) are deterministically reproduced by the pure-NumPy kernel [`math_foundations.py`](../codes/chapters/ch00/core/math_foundations.py) and exercise runner [`chapter00_exercises.py`](../codes/chapters/ch00/chapter00_exercises.py); the audition WAV files are generated and verified (`--check`) by [`generate_ch00_audio.py`](../codes/chapters/ch00/examples/generate_ch00_audio.py).

> **Book-Wide Formula Quick-Reading Box (Three Conventions for Your First Pass)**
>
> - **Typeface encodes rank**: Regular italic letters such as $x, f_s, \tau$ denote single real numbers (scalars); bold lowercase letters such as $\mathbf{z}, \mathbf{q}$ denote 1D column vectors; bold uppercase letters such as $\mathbf{X}, \mathbf{W}$ denote 2D matrices; upright $\mathrm{j} = \sqrt{-1}$ denotes the imaginary unit and is never confused with indices $i, j$.
> - **Four time indices keep domains distinct**: $n$ indexes raw waveform samples (e.g., $16{,}000$/s); $\ell$ indexes STFT analysis frames (e.g., $100$/s); $t$ indexes discrete language-model token steps (e.g., $12.5$/s); $\tau \in [0, 1]$ is reserved for continuous flow-matching time.
> - **Decimal bitrates vs. binary memory**: Communication bitrates use decimal `bps / kbps` (base $1{,}000$), while VRAM and RAM footprints use binary `KiB / MiB / GiB` (base $1{,}024$). Consult [Appendix A](19_appendix-symbols-math.md) anytime a symbol looks unfamiliar.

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

Read Figure 88 from left to right in three steps to anchor the book's dependency map:

1. **Left two gates build the bedrock (Gate 1A → Gate 1B)**: Gate 1A uses only real sampling, PCM decibels, and discrete entropy to unlock the budgets of Chapters 1, 10, and 13; Gate 1B adds STFT/Mel, 1D causal convolutions, GQA/KV memory, and 1D RoPE for Chapters 2, 3, and 12.
2. **Middle two gates unlock the generative spine (Gate 2a → Gate 2b)**: Gate 2a focuses on VQ-VAE, RVQ, and implicit lattice FSQ (including binary LFQ/BSQ) to unlock Chapter 3 codecs; Gate 2b ties together multi-codebook delay scheduling, CTC dynamic programming, and OT-CFM straight flows—and brings the 3D TMRoPE clock introduced in §0.2.5 into Chapter 4's omni backbone, supporting Chapters 4–10a and the core parts of Chapters 17–18.
3. **Far-right dashed column opens on demand (Gate 3)**: The purple dashed box links to [Appendix C](21_appendix-advanced-math.md) for RL, discrete diffusion, spatial harmonics, and Hessian quantization in Chapters 11–16. Note that Chapter 10a's data and pretraining spine requires only Gate 2b—placing it in Figure 88's right column is purely a stage grouping, so you can safely skip Gate 3 on your first pass.

<a name="sec-0-1-1"></a>

### 0.1.1 Sampling Theorem and Nyquist Aliasing Fold-Back

A microphone converts continuous acoustic pressure fluctuations over continuous time $t_{\mathrm{c}}$ into a continuous real-valued signal $x_{\mathrm{c}}(t_{\mathrm{c}})$. Before writing equations, orient yourself with this **human voice frequency map**—speech energy is concentrated in distinct perceptual bands:

| Acoustic Band | Typical Frequency Range | Perceptual Information Carried | Target Sampling Rate ($f_s$) |
|---|---|---|---|
| **Fundamental pitch ($f_0$)** | $85\text{–}300\ \mathrm{Hz}$ | Speaker gender, intonation, Mandarin four tones | $8\ \mathrm{kHz}$ narrowband telephony suffices |
| **Vowel formants ($F_1\text{–}F_3$)** | $300\text{–}3400\ \mathrm{Hz}$ | Core intelligibility of `/a/ /i/ /u/ /e/` vowels | Barely intelligible on $8\ \mathrm{kHz}$ telephony |
| **Fricatives & breath** | $4000\text{–}8000\ \mathrm{Hz}$ | Crispness of `s / sh / f / x` consonants & naturalness | **$16\ \mathrm{kHz}$ speech AI standard** ($8\ \mathrm{kHz}$ ceiling) |
| **Overtones & studio air** | $8000\text{–}20000\ \mathrm{Hz}$ | Metallic instrument overtones & studio presence | **$24 / 48\ \mathrm{kHz}$ codec & music standard** |

Digital computers cannot store uncountably many instants; instead, they record amplitude values at uniform intervals $T_s = 1 / f_s$. This yields the discrete sequence $x[n] = x_{\mathrm{c}}(n / f_s)$, where integer $n$ is the sample index and $f_s$ is the **sampling rate** in hertz ($\mathrm{Hz}$).

Intuitively, tracing the peaks and troughs of a sinusoid unambiguously requires strictly more than two samples per cycle. If the sampling interval is too coarse, a high-frequency wave hits the exact same sample points as a much slower wave—just as a fast-spinning wagon wheel in a movie appears to turn backward. This irreversible confusion between a true high tone and a false low tone is called **aliasing**.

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

Now test three common engineering cases—the first maps directly onto Figure 1(a) below:

- **8 kHz telephony undersampling (matches Figure 1(a))**: At $f_s = 8\ \mathrm{kHz}$ ($f_{\mathrm{Nyq}} = 4\ \mathrm{kHz}$), an input tone at $f = 6.5\ \mathrm{kHz}$, $\sin(2\pi \cdot 6500\,t_{\mathrm{c}})$, has $k = \operatorname{round}(6.5/8) = 1$ and folds to $f_{\mathrm{alias}} = \lvert 6.5 - 8.0 \rvert = \mathbf{1.5\ \mathrm{kHz}}$. Checking the first four samples $n = 0, 1, 2, 3$ (step $0.125\ \mathrm{ms}$): phases $0, 1.625\pi, 3.25\pi, 4.875\pi$ give sines $0, -0.9239, -0.7071, +0.3827$, matching the inverted $1.5\ \mathrm{kHz}$ wave $-\sin(2\pi \cdot 1500\,t_{\mathrm{c}})$ identically!
- **16 kHz speech pipeline**: The Nyquist frequency is $8\ \mathrm{kHz}$. If an unfiltered $f = 10\ \mathrm{kHz}$ whistle enters the ADC, $k = \operatorname{round}(10/16) = 1$, folding it into a phantom spectral spike at $f_{\mathrm{alias}} = \lvert 10 - 16 \rvert = 6\ \mathrm{kHz}$.
- **Naive $4\times$ decimation**: Taking every 4th sample of $16\ \mathrm{kHz}$ audio drops the rate to $f_s' = 4\ \mathrm{kHz}$ ($f_{\mathrm{Nyq}}' = 2\ \mathrm{kHz}$). Original components at $2800\ \mathrm{Hz}$ and $3600\ \mathrm{Hz}$ fold with $k = 1$ to $\lvert 2800 - 4000 \rvert = 1200\ \mathrm{Hz}$ and $\lvert 3600 - 4000 \rvert = 400\ \mathrm{Hz}$.

Beginners often ask: **if high frequencies cause the trouble, why not sample first and low-pass filter out the alias afterward?** Look back at those four numbers: once undersampling happens, only the array $[0, -0.9239, -0.7071, +0.3827, \dots]$ remains, bit-for-bit identical to a genuine $1.5\ \mathrm{kHz}$ tone. True speech and aliased ghost have fused permanently, so anti-aliasing low-pass filtering must always happen **before** sampling or downsampling.

![Figure 1: Nyquist undersampling time-domain aliasing fold-back and uniform PCM bit-depth SQNR scaling](../figures_en/fig01_ch00_sampling_aliasing.png)

Read Figure 1 in three steps to tie both panels to the equations:

1. **Focus on the dark-green sample dots in panel (a)**: At $f_s = 8\ \mathrm{kHz}$ ($0.125\ \mathrm{ms}$ spacing), the solid blue true $6.5\ \mathrm{kHz}$ sine wave and dashed rust $1.5\ \mathrm{kHz}$ alias pass through every single green dot simultaneously—visual proof that undersampling makes them indistinguishable.
2. **Trace the slope in panel (b)**: The blue line plots the theoretical $6.02B + 1.76\ \mathrm{dB}$ rule derived next, while rust squares mark measured uniform-quantization SQNR from 8-bit telephony ($49.9\ \mathrm{dB}$) and 16-bit PCM ($98.1\ \mathrm{dB}$) up to 24-bit mastering ($146.3\ \mathrm{dB}$), climbing steadily at $+6.02\ \mathrm{dB}$ per bit.
3. **Spot the leftmost $B = 4$-bit red square in panel (b)**: It dips visibly below the blue theoretical line—firsthand visual evidence that the high-resolution uniform-error assumption begins breaking down at low bit depths.

**Failure Boundary**: In audio resampling or codec pre-processing, discarding samples without first applying an anti-aliasing low-pass filter below $f_s'/2$ permanently mixes folded high-frequency energy into the speech band; no subsequent denoiser can cleanly separate it. Both aliasing clips and the quantization clips from the next subsection are collected together in the audition table at the end of §0.1.2.

<a name="sec-0-1-2"></a>

### 0.1.2 Uniform PCM Quantization SNR, Bitrate Arithmetic & Decibel Scale

Sampling achieves **time discretization**, leaving each sample amplitude as a continuous real number. Pulse-Code Modulation (PCM) performs **amplitude discretization** by rounding each sample onto a finite staircase of levels.

Over a full-scale range $[-A_{\max}, +A_{\max}]$, an unbiased uniform $B_{\mathrm{bit}}$-bit quantizer (distinct from batch size $B$) uses $2^{B_{\mathrm{bit}}}$ levels spaced by step size $\Delta_{\mathrm{pcm}} = 2 A_{\max} / 2^{B_{\mathrm{bit}}} = A_{\max} \cdot 2^{1-B_{\mathrm{bit}}}$.

Provided the signal does not clip, the quantization error $e = \hat{x} - x$ stays inside $[-\Delta_{\mathrm{pcm}} / 2, +\Delta_{\mathrm{pcm}} / 2]$. Under the **high-resolution assumption** ($B_{\mathrm{bit}}$ sufficiently large and signal spanning many steps), $e$ is well modeled as zero-mean uniform noise with density $p(e) = 1 / \Delta_{\mathrm{pcm}}$. Integrating directly gives the quantization noise power $\sigma_e^2$:

$$\begin{aligned}
\sigma_e^2 &= \mathbb{E}[e^2] = \int_{-\Delta_{\mathrm{pcm}} / 2}^{+\Delta_{\mathrm{pcm}} / 2} e^2 \cdot \frac{1}{\Delta_{\mathrm{pcm}}}\,\mathrm{d}e \\
&= \frac{1}{\Delta_{\mathrm{pcm}}}\left[\frac{e^3}{3}\right]_{-\Delta_{\mathrm{pcm}} / 2}^{+\Delta_{\mathrm{pcm}} / 2}
= \frac{1}{\Delta_{\mathrm{pcm}}} \cdot \frac{2(\Delta_{\mathrm{pcm}} / 2)^3}{3} = \frac{\Delta_{\mathrm{pcm}}^2}{12}.
\end{aligned}$$

To establish a universal benchmark, substitute a full-scale sinusoid $x_{\mathrm{c}}(t_{\mathrm{c}}) = A_{\max}\sin(2\pi f t_{\mathrm{c}})$. Applying the power-reduction identity $\sin^2\theta = (1 - \cos 2\theta)/2$, its average power over one period $T_0 = 1 / f$ evaluates cleanly because $\cos(4\pi f t_{\mathrm{c}})$ completes two full cycles and integrates to zero:

$$P_s = \frac{1}{T_0}\int_0^{T_0} A_{\max}^2 \frac{1 - \cos(4\pi f t_{\mathrm{c}})}{2}\,\mathrm{d}t_{\mathrm{c}} = \frac{A_{\max}^2}{2}.$$

Dividing $P_s$ by $\sigma_e^2 = \Delta_{\mathrm{pcm}}^2 / 12 = A_{\max}^2 / (3 \cdot 2^{2B_{\mathrm{bit}}})$ and converting to decibels yields the **full-scale sinusoidal Signal-to-Quantization-Noise Ratio (SQNR)**:

$$\begin{aligned}
\mathrm{SQNR}_{\mathrm{lin}} &= \frac{P_s}{\sigma_e^2}
= \frac{A_{\max}^2 / 2}{A_{\max}^2 / (3 \cdot 2^{2B_{\mathrm{bit}}})}
= \frac{3}{2} \cdot 2^{2B_{\mathrm{bit}}},\\
\mathrm{SQNR}_{\mathrm{dB}} &= 10\log_{10}\!\left(\frac{3}{2}\right) + 20 B_{\mathrm{bit}} \log_{10} 2 \\
&\approx 6.0206\,B_{\mathrm{bit}} + 1.7609\ \mathrm{dB}.
\end{aligned}\tag{0-2}$$

Eq. (0-2) yields a crisp rule of thumb: **each additional bit halves the quantization step, quarters the noise power, and raises SQNR by exactly $20\log_{10} 2 \approx 6.02\ \mathrm{dB}$**. Common bit depths give $25.84\ \mathrm{dB}$ at $B_{\mathrm{bit}} = 4$, $49.93\ \mathrm{dB}$ at $B_{\mathrm{bit}} = 8$, and $98.09\ \mathrm{dB}$ at $B_{\mathrm{bit}} = 16$ (the CD and speech corpus standard; see Exercise `E00-01`).

Real speech, however, is far from a full-scale sine wave—it contains quiet consonants and silences. Define the **crest factor** as $\mathrm{CF}_{\mathrm{lin}} = A_{\max} / x_{\mathrm{rms}}$, or $\mathrm{CF}_{\mathrm{dB}} = 20\log_{10}(\mathrm{CF}_{\mathrm{lin}})$ in decibels. Substituting $P_s = x_{\mathrm{rms}}^2 = A_{\max}^2 / \mathrm{CF}_{\mathrm{lin}}^2$ into the SQNR ratio derives the exact $4.77$ constant step by step:

$$\begin{aligned}
\mathrm{SQNR}_{\mathrm{lin}} &= \frac{A_{\max}^2 / \mathrm{CF}_{\mathrm{lin}}^2}{A_{\max}^2 / (3 \cdot 2^{2B_{\mathrm{bit}}})}
= \frac{3 \cdot 2^{2B_{\mathrm{bit}}}}{\mathrm{CF}_{\mathrm{lin}}^2},\\
\mathrm{SQNR}_{\mathrm{dB}} &= 10\log_{10} 3 + 20 B_{\mathrm{bit}}\log_{10} 2 - \mathrm{CF}_{\mathrm{dB}}
\approx 6.0206\,B_{\mathrm{bit}} + 4.7712 - \mathrm{CF}_{\mathrm{dB}}.
\end{aligned}$$

Check the sine-wave boundary: a full-scale sine wave has $x_{\mathrm{rms}} = A_{\max}/\sqrt{2}$, so $\mathrm{CF}_{\mathrm{dB}} = 20\log_{10}\sqrt{2} \approx 3.0103\ \mathrm{dB}$, giving $4.7712 - 3.0103 = 1.7609\ \mathrm{dB}$—recovering Eq. (0-2) identically. Real speech typically has $\mathrm{CF}_{\mathrm{dB}} \in [10, 15]\ \mathrm{dB}$, lowering measured SQNR by $7\text{–}12\ \mathrm{dB}$ below the full-scale sine benchmark.

With sampling rate and bit depth in hand, we can quantify the **bitrate gap** between raw waveforms and discrete audio tokens. For $C$-channel PCM and a discrete neural codec emitting $f_r$ frames/s across $Q$ codebooks (with $q$-th vocabulary size $V_q$), communication bitrates (decimal `bps/kbps`) are:

$$\begin{aligned}
R_{\mathrm{PCM}} &= f_s \cdot B_{\mathrm{bit}} \cdot C\ \mathrm{bps},\\
R_{\mathrm{tok}} &= f_r \sum_{q=1}^{Q} \log_2 V_q\ \mathrm{bps}.
\end{aligned}\tag{0-3}$$

Substituting common audio formats and modern neural codecs makes the compression scale unmistakable:

| Audio Representation | Rate & Bit Depth / Codebooks | Exact Bitrate | Compression vs. 16 kHz PCM |
|---|---|---:|---:|
| **8 kHz Telephony PCM** | $8000\ \mathrm{Hz},\ 8\text{-bit}$ mono | $64.0\ \mathrm{kbps}$ | $4.0\times$ |
| **16 kHz Speech AI PCM** | $16000\ \mathrm{Hz},\ 16\text{-bit}$ mono | $256.0\ \mathrm{kbps}$ | $1.0\times$ (baseline) |
| **24 kHz Codec Input PCM** | $24000\ \mathrm{Hz},\ 16\text{-bit}$ mono | $384.0\ \mathrm{kbps}$ | $0.67\times$ |
| **48 kHz Stereo Music PCM** | $48000\ \mathrm{Hz},\ 16\text{-bit}$ stereo | $1536.0\ \mathrm{kbps}$ | $0.17\times$ |
| **Mimi Neural Codec (Ch. 3)** | $12.5\ \mathrm{Hz},\ Q = 8,\ V_q = 2048$ ($11\ \mathrm{bit}$) | **$1.10\ \mathrm{kbps}$** | **$232.7\times$** |
| **GLM-4-Voice Single Codebook (Ch. 3)** | $12.5\ \mathrm{Hz},\ Q = 1,\ V_1 = 16384$ ($14\ \mathrm{bit}$) | **$0.175\ \mathrm{kbps}$** | **$1462.9\times$** |

**Decibel (dB) Scale and the Multi-Frame Averaging Trap**

Acoustic power spans six to ten orders of magnitude, so engineers use the base-10 logarithmic **decibel ($\mathrm{dB}$)** scale to turn products into sums. By definition, decibels always measure a **power (energy or variance) ratio**; only when two signals share identical impedance so that $P \propto \lvert A\rvert^2$ does pulling the exponent $2$ out front turn the factor $10$ into $20$.

Keep six anchor landmarks on your mental decibel ruler: double amplitude ($4\times$ power) is **$+6.02\ \mathrm{dB}$**, double power is **$+3.01\ \mathrm{dB}$**, equality is **$0\ \mathrm{dB}$**, half power is **$-3.01\ \mathrm{dB}$**, half amplitude is **$-6.02\ \mathrm{dB}$**, and $1/10$ amplitude ($1/100$ power) is **$-20.00\ \mathrm{dB}$**.

Build intuition for multi-frame averaging from two positive powers $P_1, P_2 > 0$: expanding $(\sqrt{P_1} - \sqrt{P_2})^2 \ge 0$ gives $\sqrt{P_1 P_2} \le (P_1 + P_2)/2$. Extending to $N$ frames and applying $10\log_{10}$ yields the complete decibel conversion and averaging inequality:

$$\begin{aligned}
\Delta L_{\mathrm{dB}} &= 10\log_{10}\!\left(\frac{P_2}{P_1}\right)
= 10\log_{10}\!\left(\frac{\lvert A_2\rvert^2}{\lvert A_1\rvert^2}\right)
= 20\log_{10}\!\left(\frac{\lvert A_2\rvert}{\lvert A_1\rvert}\right),\\
\frac{1}{N}\sum_{i=1}^{N} 10\log_{10} P_i
&= 10\log_{10}\!\left(\prod_{i=1}^{N} P_i\right)^{1/N}
\le 10\log_{10}\!\left(\frac{1}{N}\sum_{i=1}^{N} P_i\right).
\end{aligned}\tag{0-4}$$

The second line of Eq. (0-4) follows from the AM–GM inequality: **averaging decibels across frames computes the geometric mean of power, which is always less than or equal to the decibel value of the arithmetic mean power**.

Test this with two frames: $P_1 = 1$ ($0\ \mathrm{dB}$) and $P_2 = 100$ ($20\ \mathrm{dB}$). Averaging in dB gives $(0 + 20)/2 = 10.00\ \mathrm{dB}$, whereas true mean power $(1 + 100)/2 = 50.5$ corresponds to $10\log_{10}(50.5) \approx 17.03\ \mathrm{dB}$—a full $7.03\ \mathrm{dB}$ gap. Always sum power linearly before converting to dB for global utterance SNR; average per-frame dB only when explicitly computing segmental SNR (SegSNR).

**Four Deterministic Audition Clips for Chapter 0 (Lower Playback Volume First)**

To hear §0.1.1's aliasing fold-back and this section's PCM bit-depth noise directly, audition the four shared-gain fixed-seed WAV clips below. Note that `ch00_alias_folded_4k.wav` applies unfiltered $4\times$ decimation to $4\ \mathrm{kHz}$ ($f_{\mathrm{Nyq}} = 2\ \mathrm{kHz}$) and then reconstructs back into a **universal $16\ \mathrm{kHz}$ WAV container** via an ideal $2\ \mathrm{kHz}$ sinc low-pass filter, avoiding staircase artifacts so every laptop or phone plays back the exact folded pitch cleanly:

| Audio File | Pair & Key Parameters | Timestamped Listening Cues | Key Takeaway |
|---|---|---|---|
| [`ch00_alias_clean_16k.wav`](../codes/chapters/ch00/audio/ch00_alias_clean_16k.wav) | Aliasing · $16\ \mathrm{kHz}$ clean reference (gain `0.50`) | `0.0–2.0 s`: pitch sweeps smoothly upward from $400\ \mathrm{Hz}$ to $3600\ \mathrm{Hz}$ | Stays well below $8\ \mathrm{kHz}$ Nyquist; zero fold-back artifacts |
| [`ch00_alias_folded_4k.wav`](../codes/chapters/ch00/audio/ch00_alias_folded_4k.wav) | Aliasing · unfiltered $4\times$ decimation ($16\ \mathrm{kHz}$ container) | `0.0–1.0 s`: climbs to $2000\ \mathrm{Hz}$; **at `1.0 s`, bounces downward** back to $400\ \mathrm{Hz}$ | Confirms undersampling folds highs into irreversible low-frequency ghosts |
| [`ch00_pcm_16bit.wav`](../codes/chapters/ch00/audio/ch00_pcm_16bit.wav) | Quantization · $16$-bit PCM (measured SQNR `90.78 dB`) | `0.0–2.0 s`: three-vowel phrase ($\mathrm{CF}=10.3\ \mathrm{dB}$); soft ends stay pitch-black clean | Despite a $7.31\ \mathrm{dB}$ crest-factor gap vs. full-scale sine, noise is inaudible |
| [`ch00_pcm_4bit_quant.wav`](../codes/chapters/ch00/audio/ch00_pcm_4bit_quant.wav) | Quantization · $4$-bit 16-level (measured SQNR `18.36 dB`) | `0.0–0.3 s` and `1.6–2.0 s`: **audible gritty hiss & grainy distortion on soft fades** | Coarse low-bit staircases turn quantization error from white noise into harsh grit |

**Failure Boundary**: Eq. (0-2) assumes no clipping and uniform uncorrelated error. At low bit depths ($B_{\mathrm{bit}} \le 4$) or tiny amplitudes toggling across one or two levels around zero, quantization error correlates strongly with the signal and degrades into harsh harmonic distortion—matching both the leftmost red square in Figure 1(b) and `ch00_pcm_4bit_quant.wav`.

<a name="sec-0-1-3"></a>

### 0.1.3 Real Dot Products, Cosine Similarity & Numerically Stable Softmax

In audio and language models, spectral frames, speaker embeddings, and text tokens are represented as $D$-dimensional real column vectors $\mathbf{a}, \mathbf{b} \in \mathbb{R}^D$. Directional alignment is measured by the **Euclidean dot product**, **$\ell_2$ norm**, and **cosine similarity**:

$$\begin{aligned}
\mathbf{a}^\top \mathbf{b} &= \sum_{d=1}^{D} a_d b_d = \|\mathbf{a}\|_2 \|\mathbf{b}\|_2 \cos\gamma,\\
\|\mathbf{a}\|_2 &= \sqrt{\mathbf{a}^\top \mathbf{a}}, \qquad
\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a}^\top \mathbf{b}}{\|\mathbf{a}\|_2 \|\mathbf{b}\|_2} \in [-1, 1].
\end{aligned}\tag{0-5}$$

While the dot product responds to both vector magnitude and angle $\gamma$, cosine similarity normalizes each vector onto the unit sphere, yielding exact scale invariance $\cos(\alpha \mathbf{a}, \mathbf{b}) = \cos(\mathbf{a}, \mathbf{b})$ for every $\alpha > 0$.

A tiny 2D check makes the difference concrete: take speaker vector $\mathbf{a} = [3, 4]^\top$ (length $5$) and reference voiceprint $\mathbf{b} = [3, 4]^\top$. Their dot product is $3 \times 3 + 4 \times 4 = 25$ and cosine similarity is $25 / (5 \times 5) = \mathbf{1.00}$. Turning up microphone gain $10\times$ to $10\mathbf{a} = [30, 40]^\top$ inflates the dot product $10\times$ to $250$, yet cosine similarity stays locked at $250 / (50 \times 5) = \mathbf{1.00}$—the reason speaker verification (`SIM-o`) in Chapters 5–7 relies on cosine similarity.

When a language model scores a discrete vocabulary of size $V$ with unnormalized real **logits** $\mathbf{z} = [z_1, \dots, z_V]^\top \in \mathbb{R}^V$, we convert them into a valid probability distribution using a positive **temperature** $T_{\mathrm{temp}} > 0$: $p_k = \exp(z_k / T_{\mathrm{temp}}) / \sum_{j=1}^V \exp(z_j / T_{\mathrm{temp}})$.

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

Before moving on, let us prepare one key derivative we will reuse in §0.4.1's CTC gradient proof. At $T_{\mathrm{temp}} = 1$, differentiate $p_j = e^{z_j} / Z$ (where $Z = \sum_m e^{z_m}$) by the quotient rule using the Kronecker delta $\delta_{jk}$ ($1$ if $j = k$, $0$ otherwise):

$$\begin{aligned}
\frac{\partial p_j}{\partial z_k}
&= \frac{\delta_{jk} e^{z_j} \cdot Z - e^{z_j} \cdot e^{z_k}}{Z^2}
= \frac{e^{z_j}}{Z}\!\left(\delta_{jk} - \frac{e^{z_k}}{Z}\right)
= p_j(\delta_{jk} - p_k).
\end{aligned}$$

For a one-hot target $y_k = \delta_{k, y^*}$ and cross-entropy loss $\mathcal{L}_{\mathrm{CE}} = -\ln p_{y^*}$, applying the chain rule gives an extraordinarily clean gradient:

$$\frac{\partial \mathcal{L}_{\mathrm{CE}}}{\partial z_k}
= -\frac{1}{p_{y^*}} \cdot \frac{\partial p_{y^*}}{\partial z_k}
= -\frac{1}{p_{y^*}} \cdot p_{y^*}(\delta_{y^*, k} - p_k)
= p_k - y_k.$$

The takeaway is completely intuitive: the gradient pushes each logit back in exact proportion to the overshoot $p_k - y_k$. When we derive the CTC logit gradient in §0.4.1, this exact same pattern will reappear.

<a name="sec-0-1-4"></a>

### 0.1.4 Entropy, Cross-Entropy, KL Divergence, Perplexity & Anchor Calculation 0-1

Given discrete probability distributions, information theory measures prediction accuracy and distributional mismatch. Ground **self-information (surprise)** in a quick guessing game: guessing a fair coin flip takes $1$ yes/no question, or $-\log_2(1/2) = 1\ \mathrm{bit}$; pinpointing one of $8$ equally likely phonemes via binary search takes $3$ questions, or $-\log_2(1/8) = 3\ \mathrm{bits}$. Rarer events carry greater surprise and cost more bits to code.

Let $p = (p_1, \dots, p_V)$ be the ground-truth distribution and $q = (q_1, \dots, q_V)$ the model prediction, using natural logarithms $\ln$ by default (units in $\mathrm{nats}$; divide by $\ln 2$ to convert to $\mathrm{bits}$).

We define **Shannon entropy** $H(p)$ as average surprise (intrinsic uncertainty), **cross-entropy** $H(p, q)$ as the average coding cost under model $q$, **KL divergence** $D_{\mathrm{KL}}(p \| q)$ as the excess coding cost, and **perplexity** ($\mathrm{PPL}$) as the exponential of mean negative log-likelihood:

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

Picture this asymmetry in speech synthesis: suppose the reply "okay" can sound either **cheerful** or **calm** (a two-peaked distribution $p$). Minimizing forward KL $D_{\mathrm{KL}}(p \| q)$ penalizes missing any peak, pushing $q$ to cover both modes—often yielding a bland, blurred average voice. Minimizing reverse KL $D_{\mathrm{KL}}(q \| p)$ lets $q$ lock sharply onto the single "calm" mode for crisp quality while sacrificing expressive diversity, explaining why Chapter 11 distillation and RL penalties must specify KL direction explicitly.

Perplexity $\mathrm{PPL}$ gives cross-entropy an immediate combinatorial interpretation: guessing uniformly among $K$ tokens yields $\mathcal{L}_{\mathrm{CE}} = -\ln(1/K) = \ln K$ and $\mathrm{PPL} = e^{\ln K} = K$. Thus $\mathrm{PPL}$ acts as the model's **effective branching factor** per step.

> **Anchor Calculation 0-1: 3-Token Stable Softmax, Temperature Scaling & Perplexity (matches `E00-02`)**
>
> Given vocabulary size $V = 3$, logits $\mathbf{z} = [2.0, 1.0, 0.0]^\top$, and ground-truth target index $0$ ($z_0 = 2.0$):
>
> 1. **Standard temperature $T_{\mathrm{temp}} = 1.0$**: Subtract $z_{\max} = 2.0$ to obtain $[0.0, -1.0, -2.0]^\top$. Exponentiating gives $[1.000000,\ 0.367879,\ 0.135335]^\top$ with sum $Z = 1.503215$. Normalizing yields $\mathbf{p} = [0.665241,\ 0.244728,\ 0.090031]^\top$, cross-entropy $\mathcal{L}_{\mathrm{CE}} = -\ln(0.665241) = \ln(1.503215) = 0.407606\ \mathrm{nats}$, perplexity $\mathrm{PPL} = e^{0.407606} = 1.503215$ (exactly equal to the shifted partition sum $Z$), and entropy $H(p) = 0.832396\ \mathrm{nats}$. Adding $1000.0$ to every logit and subtracting $z_{\max} = 1002.0$ via Eq. (0-6) yields a probability discrepancy of strictly $0.0$.
> 2. **Low temperature $T_{\mathrm{temp}} = 0.5$**: Scaled shifted logits are $[0.0, -2.0, -4.0]^\top$, exponentials $[1.000000,\ 0.135335,\ 0.018316]^\top$, sum $1.153651$, giving $\mathbf{p} = [0.866813,\ 0.117310,\ 0.015876]^\top$, $\mathcal{L}_{\mathrm{CE}} = 0.142932\ \mathrm{nats}$, $\mathrm{PPL} = 1.153651$, and $H(p) = 0.441057\ \mathrm{nats}$.
> 3. **High temperature $T_{\mathrm{temp}} = 2.0$**: Scaled shifted logits are $[0.0, -0.5, -1.0]^\top$, exponentials $[1.000000,\ 0.606531,\ 0.367879]^\top$, sum $1.974410$, giving $\mathbf{p} = [0.506480,\ 0.307196,\ 0.186324]^\top$, $\mathcal{L}_{\mathrm{CE}} = 0.680270\ \mathrm{nats}$, $\mathrm{PPL} = 1.974410$, and $H(p) = 1.020191\ \mathrm{nats}$.

**Failure Boundary**: Omitting max-subtraction on `float16` logits causes a single large outlier to trigger exponential overflow and `NaN` gradients. Similarly, evaluating $D_{\mathrm{KL}}(p \| q)$ whenever $q_k = 0$ at any index with $p_k > 0$ diverges to $+\infty$; production implementations clip probabilities or work directly in log-softmax space.

> **Gate 1A Checkpoint**: You now have every mathematical tool needed to read [Chapter 1 (Problem Definition & Six Architectural Paradigms)](01_problem-definition.md)! Beginners and Track A readers can pause Chapter 0 here, build big-picture intuition in Chapter 1, and return to §0.2 Gate 1B right before tackling Chapter 2's acoustic front-ends.

---

<a name="sec-0-2"></a>

## 0.2 Gate 1B: Time–Frequency Analysis, Conv Receptive Fields, Attention & Time-Aligned RoPE

Gate 1A covered waveform digitization and discrete probability. Audio language models, however, do not feed tens of thousands of raw samples per second into a Transformer.

Instead, they compress waveforms into compact frame sequences via time–frequency transforms or 1D strided convolutions, then process those frames with attention and rotary positional embeddings. We build these four mechanisms in strict linear order.

<a name="sec-0-2-1"></a>

### 0.2.1 Complex Phasors, DFT, STFT & Hann COLA Perfect Reconstruction

Tracking both amplitude and initial phase of a sinusoid using real trigonometric identities quickly grows cumbersome. Introducing the imaginary unit $\mathrm{j} = \sqrt{-1}$ (written upright $\mathrm{j}$ throughout so it never collides with indices $i, j$), four simple geometric rules turn complex algebra into rotating arrows in the plane:

- **Multiplying by $\mathrm{j}$ rotates $90^\circ$ counterclockwise**: $1 \xrightarrow{\times \mathrm{j}} \mathrm{j} \xrightarrow{\times \mathrm{j}} -1 \xrightarrow{\times \mathrm{j}} -\mathrm{j} \xrightarrow{\times \mathrm{j}} 1$, returning home after four quarter-turns.
- **Complex conjugation mirrors across the real axis**: for $z = a + \mathrm{j}b$, the conjugate $z^* = a - \mathrm{j}b$ flips the arrow vertically.
- **Squared magnitude equals $z\,z^*$**: $\lvert z\rvert^2 = (a + \mathrm{j}b)(a - \mathrm{j}b) = a^2 + b^2$, directly measuring real signal energy.
- **Euler's formula packs rotation into one phasor**: $e^{\mathrm{j}\phi} = \cos\phi + \mathrm{j}\sin\phi$ traces the unit circle at angle $\phi$. Beginners often wonder where "negative frequencies" live in nature—adding a counterclockwise phasor $e^{+\mathrm{j}\phi}$ and a clockwise phasor $e^{-\mathrm{j}\phi}$ cancels the imaginary parts to produce a real cosine $\cos\phi = \frac{1}{2}(e^{+\mathrm{j}\phi} + e^{-\mathrm{j}\phi})$! Pairing opposite rotations is simply the cleanest way to describe real oscillations.

For a finite discrete signal $x[0], \dots, x[N-1]$ of length $N$, the **Discrete Fourier Transform (DFT)** projects the signal onto $N$ equally spaced complex exponentials, while the inverse DFT (IDFT) recombines them in the time domain:

$$\begin{aligned}
X[k] &= \sum_{n=0}^{N-1} x[n]\, e^{-\mathrm{j} 2\pi k n / N}, \qquad
x[n] = \frac{1}{N} \sum_{k=0}^{N-1} X[k]\, e^{+\mathrm{j} 2\pi k n / N},\\
\sum_{n=0}^{N-1} \lvert x[n]\rvert^2 &= \frac{1}{N} \sum_{k=0}^{N-1} \lvert X[k]\rvert^2 \quad \text{(Parseval identity)},\\
X[N - k] &= X^*[k] \quad (\text{for real } x[n],\ k = 1, \dots, N-1).
\end{aligned}\tag{0-8}$$

Work Eq. (0-8) by hand on a **4-point toy signal**. Take the alternating cosine $x = [1, 0, -1, 0]$ ($N = 4$), where the base rotation factor is $e^{-\mathrm{j}2\pi / 4} = -\mathrm{j}$. Summing bin by bin for $k = 0, 1, 2, 3$:

- $k = 0$ (DC): $X[0] = 1 + 0 + (-1) + 0 = \mathbf{0}$;
- $k = 1$ (positive fundamental): $X[1] = 1\cdot 1 + 0\cdot(-\mathrm{j}) + (-1)\cdot(-1) + 0\cdot\mathrm{j} = \mathbf{2}$;
- $k = 2$ (Nyquist): $X[2] = 1\cdot 1 + 0\cdot(-1) + (-1)\cdot 1 + 0\cdot(-1) = \mathbf{0}$;
- $k = 3$ (negative mirror): $X[3] = 1\cdot 1 + 0\cdot\mathrm{j} + (-1)\cdot(-1) + 0\cdot(-\mathrm{j}) = \mathbf{2} = X^*[1]$.

Check energy conservation right away: time-domain energy is $1^2 + 0^2 + (-1)^2 + 0^2 = \mathbf{2}$, and normalized frequency-domain energy is $\frac{1}{4}(0^2 + 2^2 + 0^2 + 2^2) = \mathbf{2}$—an exact match! We now prove Parseval's identity for arbitrary $N$ without skipping steps. First check root-of-unity orthogonality: for any integer $m$, if $N \mid m$ then $\sum_{k=0}^{N-1} e^{\mathrm{j}2\pi k m / N} = N$.

If $N \nmid m$, the sum is a geometric series with ratio $r = e^{\mathrm{j}2\pi m / N} \ne 1$, giving $(1 - r^N)/(1 - r) = (1 - e^{\mathrm{j}2\pi m})/(1 - r) = 0$. Substituting $\lvert X[k]\rvert^2 = X[k] X^*[k]$ and exchanging summation order gives:

$$\begin{aligned}
\frac{1}{N}\sum_{k=0}^{N-1} \lvert X[k]\rvert^2
&= \frac{1}{N}\sum_{k=0}^{N-1} \left(\sum_{n=0}^{N-1} x[n] e^{-\mathrm{j}2\pi kn / N}\right) \left(\sum_{m=0}^{N-1} x^*[m] e^{+\mathrm{j}2\pi km / N}\right) \\
&= \sum_{n=0}^{N-1}\sum_{m=0}^{N-1} x[n] x^*[m] \left(\frac{1}{N}\sum_{k=0}^{N-1} e^{\mathrm{j}2\pi k(m-n)/N}\right)
= \sum_{n=0}^{N-1} \lvert x[n]\rvert^2.
\end{aligned}$$

For conjugate symmetry, whenever $x[n] \in \mathbb{R}$, we have $X[N-k] = \sum_n x[n] e^{-\mathrm{j}2\pi(N-k)n/N} = \sum_n x[n] e^{+\mathrm{j}2\pi kn/N} = X^*[k]$. The upper half of the spectrum carries no new information, so a real FFT (`rfft`) retains only $N_{\mathrm{fft}} / 2 + 1$ non-negative bins (e.g., $201$ bins for $N_{\mathrm{fft}} = 400$; Exercise `E00-04`).

Speech is strongly **non-stationary**: glottal voicing, vowel formants, and fricatives shift every tens of milliseconds, so a single global DFT erases when each sound occurred. The **Short-Time Fourier Transform (STFT)** resolves this by slicing the signal with a local window $w[m]$ of length $N_{\mathrm{win}}$, advancing by hop size $H$, and computing an $N_{\mathrm{fft}}$-point DFT per frame.

Why multiply by a smooth bell-shaped **Hann window** instead of chopping out a rectangular slice? A DFT implicitly tiles the slice periodically end to end; hard rectangular cuts create sharp step cliffs at the frame edges that spill single-tone energy into neighboring bins (**spectral leakage**). A Hann window tapers both ends smoothly to zero, suppressing side-lobe leakage. Using frame index $\ell$, frequency bin $k$, and a periodic (DFT-even) Hann window:

$$\begin{aligned}
w[m] &= 0.5 - 0.5\cos\!\left(\frac{2\pi m}{N_{\mathrm{win}}}\right), \qquad m = 0, 1, \dots, N_{\mathrm{win}} - 1,\\
X[k, \ell] &= \sum_{m=0}^{N_{\mathrm{win}} - 1} x[\ell H + m]\, w[m]\, e^{-\mathrm{j} 2\pi k m / N_{\mathrm{fft}}},\\
\hat{x}[n] &= \frac{\sum_{\ell} w[n - \ell H]\, \tilde{x}_\ell[n - \ell H]}{\sum_{\ell} w^2[n - \ell H]}, \qquad
\tilde{x}_\ell[m] = \frac{1}{N_{\mathrm{fft}}} \sum_{k=0}^{N_{\mathrm{fft}}-1} X[k, \ell]\, e^{+\mathrm{j} 2\pi k m / N_{\mathrm{fft}}}.
\end{aligned}\tag{0-9}$$

Why can a window not be simultaneously ultra-short and ultra-narrow in frequency? The **Gabor time–frequency uncertainty principle** enforces a fundamental lower bound $\Delta t \cdot \Delta f \ge \frac{1}{4\pi}$: short windows pinpoint transients in time ($\Delta t$ small) but coarsen frequency spacing ($\Delta f$ large), whereas long windows do the reverse.

Two quick calculations on a $16\ \mathrm{kHz}$ male voice ($f_0 = 120\ \mathrm{Hz}$, harmonics spaced every $120\ \mathrm{Hz}$) show this trade-off immediately. A short $N_{\mathrm{win}} = 128$ ($8\ \mathrm{ms}$) window gives bin spacing $16000 / 128 = \mathbf{125\ \mathrm{Hz}}$, wider than the $120\ \mathrm{Hz}$ harmonic gap, blurring adjacent harmonics together.

Switching to the speech standard $N_{\mathrm{win}} = 400$ ($25\ \mathrm{ms}$, hop $H = 160 = 10\ \mathrm{ms}$) refines bin spacing to $16000 / 400 = \mathbf{40\ \mathrm{Hz}}$—three bins per harmonic—while still tracking $25\ \mathrm{ms}$ phoneme transitions cleanly.

![Figure 89: Gabor time-frequency uncertainty trade-off across short, standard, and long windows plus multi-resolution STFT](../figures_en/fig89_concept_stft_uncertainty.png)

Read Figure 89 left to right and then check the bottom banner:

1. **Panel (a) short window $N = 128$ ($8\ \mathrm{ms}$)**: Tall, narrow tiles lock sharply onto the `/p/` plosive burst (vertical dashed line), but coarse vertical bins blur fundamental pitch harmonics together.
2. **Panel (b) standard window $N = 400$ ($25\ \mathrm{ms}$) vs. panel (c) long window $N = 2048$ ($128\ \mathrm{ms}$)**: Panel (b) hits the Whisper/HuBERT/Log-Mel sweet spot balancing formants and phoneme boundaries, whereas panel (c) separates $200\ \mathrm{Hz}$ harmonics into crisp horizontal dashed lines at the cost of heavy temporal smearing.
3. **Bottom Multi-Resolution STFT (MR-STFT) banner**: Because no single window wins on both axes, modern neural vocoders (Chapter 3) stack five STFT losses across $N \in \{128, 256, 512, 1024, 2048\}$ simultaneously—short windows guard transients while long windows guard harmonics.

Now prove that normalized weighted overlap-add (WOLA) in line 3 of Eq. (0-9) achieves perfect reconstruction if and only if it satisfies **Nonzero Overlap-Add (NOLA, $W_2[n] > 0$)**, and distinguish NOLA sharply from strict **Constant Overlap-Add (COLA, $W_2[n] \equiv C$)**. When complex spectra $X[k, \ell]$ are unmodified, the IDFT recovers each windowed frame $\tilde{x}_\ell[m] = x[\ell H + m]\, w[m]$ for $0 \le m < N_{\mathrm{win}}$. Substituting into the numerator of $\hat{x}[n]$ gives:

$$\sum_{\ell} w[n - \ell H]\, \tilde{x}_\ell[n - \ell H]
= \sum_{\ell} w[n - \ell H] \cdot \bigl(x[n]\, w[n - \ell H]\bigr)
= x[n] \sum_{\ell} w^2[n - \ell H].$$

Whenever the **NOLA condition** $W_2[n] = \sum_\ell w^2[n - \ell H] > 0$ holds (`scipy.signal.check_NOLA`), $W_2[n]$ cancels identically to yield $\hat{x}[n] = x[n]$; strict squared-window **COLA** ($W_2[n] \equiv C$) is required only if pointwise division by $W_2[n]$ is omitted.

Setting $\phi = 2\pi m / N_{\mathrm{win}}$, expand unsquared vs. squared Hann sums at $50\%$ overlap ($H = N_{\mathrm{win}} / 2$) using $\cos(\phi + \pi) = -\cos\phi$ and $\cos^2\phi = (1 + \cos 2\phi)/2$:

$$\begin{aligned}
w[m] + w\!\left[m + \frac{N_{\mathrm{win}}}{2}\right]
&= (0.5 - 0.5\cos\phi) + (0.5 + 0.5\cos\phi) = 1,\\
w^2[m] + w^2\!\left[m + \frac{N_{\mathrm{win}}}{2}\right]
&= (0.25 - 0.5\cos\phi + 0.25\cos^2\phi) + (0.25 + 0.5\cos\phi + 0.25\cos^2\phi) \\
&= 0.5 + 0.5\cos^2\phi = 0.5 + 0.25(1 + \cos 2\phi) = 0.75 + 0.25\cos(2\phi) \in [0.5, 1.0].
\end{aligned}$$

Thus $50\%$ overlap satisfies strict COLA only for the **unsquared** Hann window ($\sum w = 1$), whereas the **squared** sum ripples across $[0.5, 1.0]$—yet obeys NOLA $W_2[n] > 0$ everywhere, so Eq. (0-9) WOLA remains lossless.

At $75\%$ overlap ($H = N_{\mathrm{win}} / 4$), four overlapping frames carry phases $\phi, \phi + \frac{\pi}{2}, \phi + \pi, \phi + \frac{3\pi}{2}$. Pairing the two $\pi$-shifted pairs gives $(0.75 + 0.25\cos 2\phi) + (0.75 - 0.25\cos 2\phi) = \mathbf{1.50}$ identically—a **division-free squared-window COLA special case** requiring only constant scaling by $2/3$! In Exercise `E00-04` ($N_{\mathrm{win}} = N_{\mathrm{fft}} = 400$), standard $60\%$ overlap ($H = 160$, $W_2[n] \in [0.85, 1.02]$) and even $H = 250$ satisfy NOLA $W_2[n] > 0$, reaching $6.66 \times 10^{-16}$ machine-zero error after dividing by $W_2[n]$; reconstruction breaks down only at zero overlap $H = 400$, where $w[0] = 0$ forces $W_2[400\ell] = 0$ and violates NOLA.

**Failure Boundary**: Perfect reconstruction in Eq. (0-9) holds only when both magnitude and phase are preserved and boundary frames provide full overlap. Modifying magnitudes nonlinearly while reusing original phases introduces cross-frame phase conflicts, so the inverted waveform no longer matches the target magnitude spectrogram.

<a name="sec-0-2-2"></a>

### 0.2.2 Mel Scale (HTK vs. Slaney), Triangular Filterbanks & Phase Erasure

Human cochlear frequency resolution is nonlinear: listeners easily distinguish $200\ \mathrm{Hz}$ from $300\ \mathrm{Hz}$, yet barely tell $5200\ \mathrm{Hz}$ from $5300\ \mathrm{Hz}$. The **Mel scale** warps physical frequency $f$ toward perceptual pitch spacing.

In practice, two incompatible Mel conventions coexist across open-source ecosystems, and mixing them causes silent regressions during model transfer:

- **HTK formula** (purely logarithmic curve, used in [`math_foundations.py`](../codes/chapters/ch00/core/math_foundations.py) and `torchaudio`'s default): applies one smooth logarithmic warp across all frequencies.
- **Slaney formula** (piecewise linear + logarithmic, default in `librosa` and Whisper's front-end): maps linearly below $1000\ \mathrm{Hz}$ and logarithmically above $1000\ \mathrm{Hz}$, typically paired with area-normalized triangular filters.

Both mappings and the complete log-Mel spectrogram computation $\mathbf{M}_{\mathrm{mel}} \in \mathbb{R}^{B_{\mathrm{mel}} \times L}$ are:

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

How is each triangular row of $\mathbf{W}_{\mathrm{mel}}$ built? Space $B_{\mathrm{mel}} + 2$ anchor points evenly on the Mel axis $[m(0), m(f_s/2)]$, then invert back to Hz ($f_0 < f_1 < \dots < f_{B_{\mathrm{mel}}+1}$). Filter $m$ rises linearly from $0$ at $f_{m-1}$ to $1$ at center $f_m$, then falls back to $0$ at $f_{m+1}$:

$$W_{\mathrm{mel}}[m, k] = \max\!\left(0,\ \min\!\left(\frac{f_k - f_{m-1}}{f_m - f_{m-1}},\ \frac{f_{m+1} - f_k}{f_{m+1} - f_m}\right)\right).$$

Trace a tiny **5-bin to 2-Mel-band** hand multiplication: let five FFT bins sit at $[0, 1, 2, 3, 4]\ \mathrm{kHz}$ with power vector $\mathbf{p} = [0, 4, 10, 6, 2]^\top$. Filter 1 peaks at $1\ \mathrm{kHz}$ over $[0, 2]$ with weights $[0, 1, 0, 0, 0]$; Filter 2 peaks at $2\ \mathrm{kHz}$ over $[1, 4]$ with weights $[0, 0, 1, 0.5, 0]$.

Multiplying gives band energies $e_1 = 1 \times 4 = 4$ and $e_2 = 1 \times 10 + 0.5 \times 6 = 13$, and taking the natural log yields $[\ln 4, \ln 13]^\top \approx [1.386, 2.565]^\top$.

Why take $\ln$ at the end? Two physical payoffs work together. First, human loudness perception is logarithmic, so $\ln$ compresses huge energy ratios into a neural-network-friendly dynamic range. Second, vocal-fold excitation $E(f)$ and vocal-tract formants $H(f)$ multiply in frequency ($X(f) = E(f)\cdot H(f)$); taking $\ln$ turns multiplication into addition ($\ln\lvert E\rvert + \ln\lvert H\rvert$), helping linear layers disentangle pitch from vowel identity.

Evaluating four frequencies makes the HTK vs. Slaney mismatch obvious. At $500$, $1000$, $4000$, and $8000\ \mathrm{Hz}$, HTK yields $607.45$, $999.99$, $2146.06$, and $2840.02$, whereas Slaney yields $7.50$, $15.00$, $35.16$, and $45.25$. Splitting 80 triangular filters evenly on each scale produces noticeably different center frequencies and high-frequency weights.

Notice two irreversible information losses in $\mathbf{W}_{\mathrm{mel}} \lvert \mathbf{X}\rvert^2$. First, computing the power spectrum $\lvert X[k, \ell]\rvert^2 = (\operatorname{Re} X[k,\ell])^2 + (\operatorname{Im} X[k,\ell])^2$ **erases complex phase $\angle X[k, \ell]$** completely.

Second, the non-negative filterbank matrix $\mathbf{W}_{\mathrm{mel}}$ projects $201$ linear bins ($N_{\mathrm{fft}} = 400$) down to $80$ Mel bands (Exercise `E00-05`), an underdetermined compression. Log-Mel spectrograms therefore excel as inputs for recognition and understanding encoders, yet **cannot be linearly inverted back to waveforms**—the mathematical reason Chapters 3 and 6 require neural vocoders.

![Figure 2: Periodic Hann squared-window NOLA vs. 75% constant COLA, 40-band HTK Mel filterbank, and log-Mel spectrogram](../figures_en/fig02_ch00_stft_cola_mel.png)

Read Figure 2 left, middle, and right to verify three key details:

1. **Panel (a) Hann squared-window NOLA vs. 75% constant COLA**: Solid green ($75\%$ overlap, $H = 100$) holds flat at exact constant $1.50$ (division-free squared-window COLA); dashed blue ($60\%$ overlap, $H = 160$) ripples across $0.85\text{–}1.02$ and dotted red ($50\%$ overlap, $H = 200$) oscillates across $[0.5, 1.0]$—non-constant yet strictly satisfying NOLA $W_2[n] > 0$, so normalized Eq. (0-9) WOLA at $H = 160$ achieves interior STFT→ISTFT RMS error `5.3e-17`. Green drops back to zero near `90 ms` simply because the plot draws **12 frames** and the shorter hop hits the right edge sooner.
2. **Panel (b) 40-band HTK Mel filterbank**: Plotting every 3rd triangle avoids visual crowding while showing narrow, dense low-frequency filters (for sharp formant tracking) widening into broad log-compressed high-frequency bands.
3. **Panel (c) 4-vowel log-Mel spectrogram ($100\ \mathrm{Hz}$)**: Mel bands $0\text{–}39$ show bright yellow winding $F_1/F_2$ formant tracks sweeping through `/a/ → /i/ → /u/ → /e/`.

**Failure Boundary**: When porting a pretrained audio encoder across codebases, switching accidentally from Slaney area-normalized filters and clipped $\log_{10}$ to unnormalized HTK filters and $\ln$ shifts high-frequency channels by several standard deviations, sharply degrading ASR word error rate.

<a name="sec-0-2-3"></a>

### 0.2.3 1D Strided Convolutions, Dilation, Causal Padding & Receptive Field Recurrence

Alongside handcrafted STFT/Mel front-ends, self-supervised speech encoders (such as wav2vec 2.0) and neural audio codecs (such as Mimi) commonly stack **1D strided convolutions** directly on raw waveforms to produce low-frame-rate latent sequences.

Let layer $l$ have kernel width $k_l$, stride $s_l$, dilation $d_l$, and input $\mathbf{u}^{(l-1)}$. Streaming systems cannot peek at future samples, so they apply **left-only causal padding** of $p_{\mathrm{left}} = (k_l - 1) d_l$ zeros on the left (out-of-bounds negative indices read $0$) and $0$ on the right. The span of raw samples influencing one output step is the **receptive field** $R_l$, while the spacing between adjacent outputs is the **cumulative stride** $S_l$.

Walk through a **6-sample causal strided convolution** by hand before reading the indices. Set $u = [1, 2, 3, 4, 5, 6]$ and kernel $w = [0.5, 1.0, 0.5]$ ($k = 3, s = 2, d = 1$). Since $p_{\mathrm{left}} = (3 - 1) \times 1 = 2$, left-pad two zeros to get $[0, 0, 1, 2, 3, 4, 5, 6]$, then step right by $s = 2$ (rightmost tap aligned to the current instant, never peeking ahead):

- Output $y_0$ (at $u_0 = 1$): window $[0, 0, 1] \implies 0.5\times 0 + 1.0\times 0 + 0.5\times 1 = \mathbf{0.5}$;
- Output $y_1$ (at $u_2 = 3$): window $[1, 2, 3] \implies 0.5\times 1 + 1.0\times 2 + 0.5\times 3 = \mathbf{4.0}$;
- Output $y_2$ (at $u_4 = 5$): window $[3, 4, 5] \implies 0.5\times 3 + 1.0\times 4 + 0.5\times 5 = \mathbf{8.0}$.

Three lines achieve both strict causality and $2\times$ downsampling at once. Now derive the stacked $(S_l, R_l)$ recurrence cleanly. At layer $0$ (raw waveform), each sample sees only itself, so $R_0 = 1$ and $S_0 = 1$. After $l - 1$ layers, neighboring features sit $S_{l-1}$ raw samples apart and each spans $R_{l-1}$ raw samples.

Layer $l$ reads $k_l$ positions spaced by $d_l$ on $\mathbf{u}^{(l-1)}$, so its first and last taps span $(k_l - 1) d_l$ steps of layer $l - 1$—an extra $(k_l - 1) d_l S_{l-1}$ raw samples. Combining the outer coverage yields the exact recurrence:

$$\begin{aligned}
y_t^{(l)} &= \sum_{m=0}^{k_l - 1} w_m^{(l)}\, u^{(l-1)}_{\,s_l t - d_l m} \quad (\text{causal 1D convolution}),\\
S_0 &= 1, \qquad R_0 = 1,\\
R_l &= R_{l-1} + (k_l - 1)\, d_l\, S_{l-1}, \qquad S_l = S_{l-1} \cdot s_l = \prod_{j=1}^{l} s_j.
\end{aligned}\tag{0-11}$$

Check two boundary limits: if every layer is pointwise ($k_l = 1$), then $(k_l - 1) = 0$ and $R_l = 1$ forever, preventing temporal aggregation; for a single layer with $k_1 = 10, d_1 = 1$, $R_1 = 1 + 9 \times 1 \times 1 = 10$, matching the kernel width.

Before plugging in full encoders, hand-check a **3-layer dilated stack**: set $k_l = 3$, $s_l = 1$ (no downsampling), and exponentially doubling dilations $d = (1, 2, 4)$. By Eq. (0-11), $R_1 = 1 + 2\times 1 = 3$, $R_2 = 3 + 2\times 2 = 7$, and $R_3 = 7 + 2\times 4 = \mathbf{15}$ frames!

With the same $15$-frame receptive field, default symmetric `same` padding lets $y[t_0]$ peek $+7$ future frames to the right, whereas strict causal left padding packs all $15$ frames into $[t_0 - 14,\; t_0]$ with **zero lookahead**. Figure 145 makes the contrast crystal clear:

![Figure 145: 3-layer dilated 1D convolution receptive field comparing symmetric same-padding future leakage vs. strict causal left padding](../figures_en/fig145_concept_conv1d_causal_padding.png)

Read Figure 145 in three steps to lock in the streaming causality rule:

1. **Inspect the pink future zone past the dashed red line in panel (a)**: Under symmetric `same` padding ($k = 3,\ d = 1, 2, 4$), edges computing $y[t_0]$ reach all the way to $t_0 + 7$, leaking **$+7$ future frames** and forcing a real-time assistant to stall while buffering future audio.
2. **Compare the empty future region past the dashed green line in panel (b)**: Switching to causal left padding confines every edge inside the past cone $[t_0 - 14,\; t_0]$ ($t \le t_0$), preserving the exact $15$-frame receptive field with **zero edges into the future** (lookahead $= 0$).
3. **Memorize the bottom padding rule**: Pad every layer strictly with $p_{\mathrm{left}} = (k - 1) d$ zeros on the left and $p_{\mathrm{right}} = 0$ on the right—total receptive field $R = 1 + \sum (k - 1) d$ is unchanged while streaming stays instantaneous.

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

**Case B: Mimi's pre-attention 25 Hz 10-layer causal SEANet backbone ($f_s = 24\ \mathrm{kHz}$, all $d_l = 1$)**

In official `kyutai-labs/moshi` (`loaders.py`), Mimi's 25 Hz SEANet **before** its 8-layer causal Transformer comprises stem `(7,1,1)`, four `res(3,1,1) + down(2s,s,1)` stages ($s = 4, 5, 6, 8$; each residual block's trailing $1\times 1$ conv adds zero span), and tail `(3,1,1)`—10 spatial conv layers in total:

| Stage (Layers) | $(k_l, s_l, d_l)$ | Recurrence $R_l = R_{l-1} + (k_l - 1) d_l S_{l-1}$ | Cumulative Stride $S_l$ (ms) | Local RF $R_l$ (ms) |
|---|---|---|---|---|
| Stem (`L1`) | $(7, 1, 1)$ | $1 + 6 \times 1 = 7$ | $1$ ($0.04$) | $7$ ($0.29$) |
| Stage 1 (`L2–L3`) | $(3,1,1)\to(8,4,1)$ | $7 + 2\cdot 1 + 7\cdot 1 = 16$ | $4$ ($0.17$) | $16$ ($0.67$) |
| Stage 2 (`L4–L5`) | $(3,1,1)\to(10,5,1)$ | $16 + 2\cdot 4 + 9\cdot 4 = 60$ | $20$ ($0.83$) | $60$ ($2.50$) |
| Stage 3 (`L6–L7`) | $(3,1,1)\to(12,6,1)$ | $60 + 2\cdot 20 + 11\cdot 20 = 320$ | $120$ ($5.00$) | $320$ ($13.33$) |
| Stage 4 (`L8–L9`) | $(3,1,1)\to(16,8,1)$ | $320 + 2\cdot 120 + 15\cdot 120 = 2360$ | $960$ ($40.00$) | $2360$ ($98.33$) |
| Tail (`L10`) | $(3, 1, 1)$ | $2360 + 2 \times 960 = \mathbf{4280}$ | $\mathbf{960}$ ($\mathbf{40.00}$) | $\mathbf{4280}$ ($\mathbf{178.33}$) |

Pre-attention strides multiply to $4 \times 5 \times 6 \times 8 = 960$ ($25\ \mathrm{Hz}$, $40.0\ \mathrm{ms}$/frame) with a pure convolutional local receptive field of **$4280$ samples ($178.33\ \mathrm{ms}$)**. Mimi then runs an 8-layer `250`-frame ($10.0\ \mathrm{s}$) causal sliding-window Transformer before a final stride-2 causal conv `(4, 2, 1)` reaches $S = 960 \times 2 = \mathbf{1920}$ ($12.5\ \mathrm{Hz}$, $80.0\ \mathrm{ms}$/frame); never splice the post-attention `(4,2,1)` layer directly onto the pre-attention conv chain.

![Figure 3: Multi-stage convolutional receptive field scaling and comparison of seven mainstream audio front-ends](../figures_en/fig03_ch00_conv_rf_scaling.png)

Read Figure 3 in three steps to connect both panels:

1. **Panel (a) two expansion paths**: Solid blue (HuBERT 7-CNN receptive field) and dashed green (cumulative stride) accelerate sharply through multiplied strides to land at $R_7 = 400$ samples ($25.0\ \mathrm{ms}$) and $S_7 = 320$ samples ($20.0\ \mathrm{ms} = 50\ \mathrm{Hz}$); dash-dotted rust plots dilated convolutions ($d = 1, \dots, 32$, stride only $S = 2$), reaching a $16.2\ \mathrm{ms}$ receptive field at $0.125\ \mathrm{ms}$ fine resolution—the key trick behind WaveNet and HiFi-GAN vocoders.
2. **Panel (b) blue hop bars vs. hatched brown RF bars across seven front-ends**: Blue bars mark cumulative conv hop $\Delta t$, while hatched brown bars mark pre-attention/pre-RNN pure convolutional local receptive field—spanning `Log-Mel (10.0 / 25.0 ms)`, `EnCodec-24k 10L SEANet (13.3 / 59.9 ms, 1438 smp)`, `HuBERT/WavLM (20.0 / 25.0 ms)`, `Qwen2.5-Omni (40.0 / 85.0 ms)`, `Mimi 25Hz SEANet (40.0 / 178.3 ms, 4280 smp)`, `AuT (80.0 / 165.0 ms)`, and ultra-low-rate `ZipCodec (6.25 Hz, 160.0 / 240.0 ms)`.
3. **Link back to Figure 145's latency boundary**: Streaming stems like Mimi SEANet ($178.3\ \mathrm{ms}$ pre-attention RF, followed by $10\ \mathrm{s}$ causal attention and $s=2$ downsampling to an $80.0\ \mathrm{ms}$ hop) avoid future lookahead penalties by placing the entire local span strictly in the past via causal left padding.

**Failure Boundary**: In a streaming codec, accidentally using symmetric padding on even one residual branch leaks future frames, breaking strict causality and causing chunk-by-chunk streaming inference to drift systematically from offline full-utterance inference.

<a name="sec-0-2-4"></a>

### 0.2.4 Scaled Dot-Product Attention, Cross-Attention, GQA, Causal Masks & KV Memory

A 1D convolution views only a fixed local window, whereas a proper noun spoken at second $1$ may dictate semantics or prosodic stress at second $8$. **Scaled dot-product attention** lets any two sequence positions exchange information directly.

For readers coming from signal processing, the clearest analogy is a **differentiable soft dictionary lookup**: input features $\mathbf{X} \in \mathbb{R}^{T \times d_{\mathrm{model}}}$ pass through three learned projections to form $\mathbf{Q} = \mathbf{X}\mathbf{W}_Q$, $\mathbf{K} = \mathbf{X}\mathbf{W}_K$, and $\mathbf{V} = \mathbf{X}\mathbf{W}_V$.

Here **Query** encodes what the current frame is looking for, **Key** encodes each past frame's search label, and **Value** holds its actual content. Each query scores all keys by dot product, converts scores via **row-wise** Softmax into non-negative weights, and outputs the weighted sum of values.

Given queries $\mathbf{Q} \in \mathbb{R}^{T_q \times d_k}$, keys $\mathbf{K} \in \mathbb{R}^{T_k \times d_k}$, values $\mathbf{V} \in \mathbb{R}^{T_k \times d_v}$, and an additive mask $\mathbf{M} \in \mathbb{R}^{T_q \times T_k}$, attention is defined as:

$$\begin{aligned}
\mathbf{A} &= \operatorname{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} + \mathbf{M}\right) \in \mathbb{R}^{T_q \times T_k},\\
\operatorname{Attn}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) &= \mathbf{A}\,\mathbf{V} \in \mathbb{R}^{T_q \times d_v},\\
M_{t, s}^{\mathrm{causal}} &= \begin{cases}
0, & s \le t, \\
-\infty, & s > t.
\end{cases}
\end{aligned}\tag{0-12}$$

Why is the $1 / \sqrt{d_k}$ scaling factor indispensable? Suppose components of $\mathbf{q}, \mathbf{k} \in \mathbb{R}^{d_k}$ are independent with mean $0$ and variance $1$. For each coordinate $j$, $\mathbb{E}[q_j k_j] = \mathbb{E}[q_j]\mathbb{E}[k_j] = 0$, and independence gives:

$$\operatorname{Var}(q_j k_j) = \mathbb{E}[q_j^2 k_j^2] - (\mathbb{E}[q_j k_j])^2 = \mathbb{E}[q_j^2]\mathbb{E}[k_j^2] - 0 = 1 \times 1 = 1.$$

Summing across $d_k$ independent coordinates yields $\operatorname{Var}(\mathbf{q}^\top \mathbf{k}) = d_k$ and standard deviation $\sqrt{d_k}$. Without dividing by $\sqrt{d_k}$, a head dimension of $d_k = 128$ routinely produces dot products near $\pm 20$, saturating Softmax onto a single entry and driving gradients toward zero. Dividing by $\sqrt{d_k}$ restores unit variance $\operatorname{Var}(\mathbf{q}^\top \mathbf{k} / \sqrt{d_k}) = 1$, keeping Softmax in its responsive regime.

Eq. (0-12) unifies the two core attention patterns used in audio foundation models:

- **Self-Attention**: $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ project from the same sequence ($T_q = T_k = T$). Autoregressive generation adds $M_{t,s}^{\mathrm{causal}}$ so future positions $s > t$ receive weight $e^{-\infty} = 0$, blocking future leakage; streaming encoders frequently adopt chunk-causal masks (bidirectional inside each chunk, causal across chunks).
- **Cross-Attention**: $\mathbf{Q} \in \mathbb{R}^{T_q \times d_k}$ comes from the decoder sequence (e.g., text tokens) while $\mathbf{K}, \mathbf{V}$ come from the encoder sequence (e.g., acoustic frames). Their lengths need not match ($T_q \ne T_k$), providing the alignment bridge in encoder–decoder ASR (Whisper) and TTS models.

Verify causal attention by hand with Exercise `E00-08`. Set $\mathbf{Q} = \mathbf{K} = \mathbf{I}_2$ ($d_k = 2$) and $\mathbf{V} = \begin{bmatrix}10 & 0\\ 0 & 20\end{bmatrix}$. The scaled score matrix is $\mathbf{Q}\mathbf{K}^\top / \sqrt{2} = \begin{bmatrix}0.7071 & 0\\ 0 & 0.7071\end{bmatrix}$, and the causal mask sets the upper-right entry to $-\infty$:

- Row $0$ sees only itself: $a_{0,0} = 1.0$, $a_{0,1} = 0.0$, giving output row $0$ equal to $1.0 \times [10, 0] = [10.0, 0.0]$.
- Row $1$ sees positions $0$ and $1$: logits are $[0, 1/\sqrt{2}] \approx [0, 0.707107]$, yielding $a_{1,0} = \frac{1}{1 + e^{0.707107}} = 0.330238$, $a_{1,1} = 0.669762$, and weighted output $[3.302385,\ 13.395231]$.

**Multi-Head Attention (MHA), Grouped-Query Attention (GQA) & Incremental KV Cache**

One single attention head struggles to track the previous sentence's subject, the current syllable's stress, and a background doorbell simultaneously. **Multi-Head Attention (MHA)** splits $d_{\mathrm{model}}$ into $H_q$ parallel subspaces ($d_h = d_{\mathrm{model}} / H_q$), runs independent attention in each, and concatenates the outputs; in standard MHA, every query head owns its own key and value head ($H_{\mathrm{kv}} = H_q$).

During step-by-step decoding at frame $t$, recomputing full attention from frame $1$ costs $O(t^2)$ per step. Storing past keys and values in VRAM as an **incremental KV cache** lets step $t$ project only the new $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t)$, append $(\mathbf{k}_t, \mathbf{v}_t)$ to the cache, and multiply $\mathbf{q}_t \mathbf{K}_{1:t}^\top$ in $O(t)$ time.

On long audio streams, however, standard MHA KV caches quickly saturate memory bandwidth. **Grouped-Query Attention (GQA)** partitions the $H_q$ query heads evenly into $H_{\mathrm{kv}}$ groups ($H_{\mathrm{kv}} \mid H_q$), so each group of $g = H_q / H_{\mathrm{kv}}$ query heads shares one key head and one value head.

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

![Figure 90: Causal self-attention mask, Grouped-Query Attention (GQA) sharing, and incremental KV-cache reuse](../figures_en/fig90_concept_causal_gqa.png)

Read Figure 90 left to right across the three panels capturing modern audio Transformer decoding:

1. **Panel (a) causal mask $M_{\mathrm{causal}}$**: Lower-triangular green cells hold $0$ (step $t$ attends only to history $1 \dots t$), while upper-triangular gray cells hold $-\infty$ (forcing Softmax weights on future steps $j > t$ strictly to $0$).
2. **Panel (b) GQA shared KV ($H_q = 8,\ H_{\mathrm{kv}} = 2$)**: Query heads $Q_1\text{–}Q_4$ share KV Group 1 $(K_1, V_1)$ and $Q_5\text{–}Q_8$ share KV Group 2 $(K_2, V_2)$, cutting KV VRAM by $H_q / H_{\mathrm{kv}} = 4\times$.
3. **Panel (c) incremental KV-cache reuse**: Each incoming token $x_t$ projects only a single $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t)$, appends $(\mathbf{k}_t, \mathbf{v}_t)$ onto cached past $K, V$, and replaces $O(t^2)$ recomputation with a single $O(t)$ multiply $\mathbf{q}_t \mathbf{K}_{1:t}^\top$.

**Failure Boundary**: Dense self-attention scales as $O(S^2)$ in compute while KV caches grow linearly with $S$ and concurrency $B$. Feeding tens of minutes of uncompressed $100\ \mathrm{Hz}$ Mel frames into global self-attention quickly breaches single-GPU memory and time-to-first-token limits.

<a name="sec-0-2-5"></a>

### 0.2.5 1D Rotary Positional Embeddings (RoPE), 3D TMRoPE & Anchor Calculation 0-2

Inspect Eq. (0-12): permuting the input sequence merely permutes the output rows identically without changing any attention weights. This property—**permutation equivariance**—means attention has no built-in sense of order, yet temporal ordering is everything in speech and video.

**1D Rotary Positional Embedding (RoPE)** encodes order without adding vectors to features. It splits an even-dimensional vector $\mathbf{x} \in \mathbb{R}^d$ into $d / 2$ two-dimensional planes, rotating plane $j \in \{0, 1, \dots, d/2 - 1\}$ by angle $m \theta_j$ at angular frequency $\theta_j = \mathrm{base}^{-2j/d}$ (default $\mathrm{base} = 10000$) for position index $m$.

Picture a **multi-hand clock with $d/2$ hands**: low-index planes ($j$ small) spin fast like a **second hand** to resolve adjacent phoneme boundaries, while high-index planes ($j$ large) creep slowly like an **hour hand** to track topic context over tens of seconds. Raising $\mathrm{base}$ from $10{,}000$ to $100{,}000$ or $10^6$ slows intermediate hands so long-audio attention decays much more gradually (Figure 4(a)):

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

For synchronized audio–video streams, $25\ \mathrm{Hz}$ audio advances by $1$ tick ($40\ \mathrm{ms}$) per frame while $2\ \mathrm{fps}$ video advances by $500\ \mathrm{ms} = 12.5$ ticks per frame, letting attention lock onto lip-sync directly. The table below traces $(T, H, W)$ triples for a **$1.0\ \mathrm{s}$ clip** combining $25\ \mathrm{Hz}$ audio, $2\ \mathrm{fps}$ $2 \times 2$ video patches, and $2$ text prompt tokens:

| Modality & Physical Time | Example Tokens | 3D Coordinates $(T, H, W)$ | Axis Assignment & Sync Intuition |
|---|---|---|---|
| **Text prompt** (no clock) | `tok_0, tok_1` | $(0, 0, 0),\ (1, 1, 1)$ | Identical triple collapses strictly to 1D RoPE |
| **Audio stream** ($t = 0.00\text{–}0.96\ \mathrm{s}$) | `aud_0 .. aud_24` | $(0,0,0) \dots (24,24,24)$ | Steps $+1$ tick per $40\ \mathrm{ms}$ along physical time |
| **Video frame 0** ($t = 0.0\ \mathrm{s}$) | $2\times 2$ patches | $(0,0,0), (0,0,1), (0,1,0), (0,1,1)$ | $T = 0$ aligns with `aud_0`; $H, W$ encode layout |
| **Video frame 1** ($t = 0.5\ \mathrm{s}$) | $2\times 2$ patches | $(12,0,0), (12,0,1), (12,1,0), (12,1,1)$ | $T = 12$ tracks `aud_12` ($480\ \mathrm{ms}$) for lip-sync |

> **Anchor Calculation 0-2: 4D RoPE Shift Invariance & 3D TMRoPE Clock Ticks (matches `E00-10`)**
>
> 1. **Analytic two-plane check**: Set $d = 4$, $\mathbf{q} = [1, 0, 1, 0]^\top$, $\mathbf{k} = [0, 1, 1, 0]^\top$, with $\theta_0 = 1.0$ and $\theta_1 = 0.1\ \mathrm{rad/step}$. For relative lag $n - m = 2$, plane $0$ contributes $[1, 0]\,\mathbf{R}(2.0)\,[0, 1]^\top = -\sin(2.0) = -0.909297$, and plane $1$ contributes $[1, 0]\,\mathbf{R}(0.2)\,[1, 0]^\top = \cos(0.2) = 0.980067$, summing to $\mathbf{0.070769}$. Evaluating $(m, n) = (1, 3)$ or $(5, 7)$ directly yields the exact same $0.070769$.
> 2. **Standard `base=10000` & 3D tick check (`E00-10`)**: For $\mathbf{a} = [1.0, 2.0, -1.0, 0.5]^\top$ and $\mathbf{b} = [0.5, -1.5, 2.0, 1.0]^\top$ with $\theta_0 = 1.0$ and $\theta_1 = 10000^{-2/4} = 0.01$, rotated dot products at $(0, 3)$ and $(7, 10)$ both equal $1.388447$ with discrepancy $4.44 \times 10^{-16}$. Over a $2.0\ \mathrm{s}$ audio–video stream ($\Delta_{\mathrm{tick}} = 40\ \mathrm{ms}$), $25\ \mathrm{Hz}$ audio emits $50$ ticks ($0, 1, \dots, 49$), while $2\ \mathrm{fps}$ video timestamps $0, 0.5, 1.0, 1.5\ \mathrm{s}$ map to $0, 12.5, 25.0, 37.5$ ticks and round under IEEE round-to-even (`np.round`) to `[0, 12, 25, 38]`.

![Figure 4: 1D RoPE relative-distance decay across base frequencies and joint KV VRAM savings from frame-rate compression and GQA](../figures_en/fig04_ch00_rope_kv_growth.png)

Read Figure 4 in three steps to connect rotary bases with long-audio VRAM limits:

1. **Panel (a) three base-frequency decay curves**: Over $\Delta m \in [0, 250]$ steps ($\approx 20\ \mathrm{s}$ at $12.5\ \mathrm{Hz}$), classic red ($\theta = 10{,}000$) decays fastest toward $0.3$, whereas raising the base to dashed gold ($100{,}000$) and dash-dotted blue ($10^6$) markedly slows long-range decay for extended audio contexts.
2. **Panel (b) the overlapping middle curves and the $24\ \mathrm{GiB}$ ceiling**: On a 32-layer BF16 backbone ($B = 1$), solid red (`50 Hz + MHA`) hits the single-GPU $24\ \mathrm{GiB}$ OOM line at **$\approx 17$ minutes**. Notice that dashed gold (`50 Hz + GQA-4`) and dash-dotted purple (`12.5 Hz + MHA`) **overlap identically**—by Eq. (0-13), cutting frame rate $4\times$ and grouping KV heads $4\times$ save the exact same VRAM!
3. **Bottom solid green line (`12.5 Hz + GQA-4`)**: Combining both levers slashes 1-hour continuous audio KV VRAM by **$16\times$** (under $6\ \mathrm{GiB}$), fitting long conversations onto a single consumer GPU.

**Failure Boundary**: When inference audio far exceeds the pretraining context window, high-frequency rotary channels wrap past unseen phase combinations, causing periodic attention artifacts and long-range forgetting; YaRN/NTK frequency scaling or sliding-window caches (Chapter 12) are required to mitigate this.

> **Gate 1B Checkpoint**: You have now mastered STFT/Mel spectrograms, causal 1D convolutions, attention/GQA/KV memory, and RoPE/TMRoPE. You can jump straight into [Chapter 2 (Acoustic Front-Ends, SSL Encoders & Cross-Modal Projectors)](02_acoustic-frontends-ssl.md), then return to §0.3 Gate 2a right before studying discrete neural codecs.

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

Check a **1D three-codebook hand example** to see how forward and backward paths split work. Take 1D codebook $\{e_0, e_1, e_2\} = \{0.0, 1.0, 2.0\}$ and encoder output $z_e = 1.3$, which snaps to nearest neighbor $e_1 = 1.0$ ($z_q = 1.0$). Suppose the decoder sends back reconstruction gradient $\frac{\partial \mathcal{L}_{\mathrm{rec}}}{\partial z_q} = -0.4$ with commitment weight $\beta_{\mathrm{cmt}} = 0.25$. Differentiating with respect to $z_e$ and $e_1$:

$$\begin{aligned}
\frac{\partial \mathcal{L}_{\mathrm{VQ}}}{\partial z_e}
&= \underbrace{-0.4}_{\text{STE copied rec. grad}} + 2 \times 0.25 \times (1.3 - 1.0)
= -0.4 + 0.15 = \mathbf{-0.25},\\
\frac{\partial \mathcal{L}_{\mathrm{VQ}}}{\partial e_1}
&= -2(1.3 - 1.0) = \mathbf{-0.60}.
\end{aligned}$$

Check the signs (gradient descent steps opposite the gradient): $e_1$'s negative gradient $-0.60$ pulls it upward toward $1.3$, while $z_e$ balances decoder reconstruction (pushing upward) against commitment (tugging back toward $1.0$ by $+0.15$). In the limit where $\mathbf{z}_e = \mathbf{e}_{k^*}$, both auxiliary losses and the STE approximation error vanish identically.

**Exponential Moving Average (EMA) Updates and Dead-Code Reset**

In practice, updating codebook entries via raw gradient descent can oscillate under small batches or aggressive learning rates, stranding many entries permanently unselected—a failure known as **codebook collapse**.

Neural audio codecs instead update codebooks using online $k$-means via **Exponential Moving Averages (EMA)**. With decay $\gamma \in (0, 1)$ (typically $0.99$), minibatch assignment set $S_k$ of size $n_k = \lvert S_k\rvert$, and Laplace smoothing $\varepsilon_{\mathrm{lap}}$:

$$\begin{aligned}
N_k^{(\mathrm{new})} &= \gamma N_k + (1 - \gamma)\, n_k, \qquad
\mathbf{m}_k^{(\mathrm{new})} = \gamma \mathbf{m}_k + (1 - \gamma) \sum_{i \in S_k} \mathbf{z}_{e, i},\\
\tilde{N}_k &= \frac{N_k^{(\mathrm{new})} + \varepsilon_{\mathrm{lap}}}{N_{\mathrm{tot}} + K \varepsilon_{\mathrm{lap}}} \cdot N_{\mathrm{tot}}, \qquad
\mathbf{e}_k^{(\mathrm{new})} = \frac{\mathbf{m}_k^{(\mathrm{new})}}{\tilde{N}_k},
\end{aligned}\tag{0-17}$$

where $N_{\mathrm{tot}} = \sum_{j=1}^K N_j^{(\mathrm{new})}$. Check total mass conservation on the smoothed denominator: summing $\tilde{N}_k$ over all $k = 1, \dots, K$ produces numerator $N_{\mathrm{tot}} + K\varepsilon_{\mathrm{lap}}$, which cancels the denominator identically to leave $\sum_{k=1}^K \tilde{N}_k = N_{\mathrm{tot}}$.

A quick numerical check: with $\gamma = 0.9$, old count $N_k = 10$, and old sum $m_k = 10.0$ (centroid $1.0$), suppose a new batch assigns $n_k = 2$ frames summing to $2.8$. Then $N_k^{(\mathrm{new})} = 9.0 + 0.2 = 9.2$ and $m_k^{(\mathrm{new})} = 9.0 + 0.28 = 9.28$, gliding the centroid smoothly to $9.28 / 9.2 \approx 1.0087$ without jitter.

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

Verify why Eq. (0-19) must **shift by $+h_j$ before rounding** with one tiny number: take $L_j = 2$ ($h_j = 0.5$) and $z_j = 0.3$, giving $u_j = 0.5\tanh(0.3) \approx 0.1456$. Rounding $u_j$ directly collapses every value in $(-0.5, 0.5)$ to $0$! Shifting first gives $0.1456 + 0.5 = 0.6456$, which rounds to $d_j = 1$, centers to $\tilde{u}_j = +0.5$, and normalizes cleanly onto level $+1$.

With shift-before-round, every odd or even $L_j \ge 2$ populates all $L_j$ grid levels symmetrically. Setting $L_j = 2$ on every axis yields $\hat{z}_j \in \{-1, +1\}$, recovering **Lookup-Free Quantization (LFQ)** with implicit binary hypercube vocabulary $V_{\mathrm{LFQ}} = 2^{d_{\mathrm{lfq}}}$ (matching `fsq_quantize` in [`math_foundations.py`](../codes/chapters/ch00/core/math_foundations.py) and Chapter 3 Eq. (3-15)).

FSQ offers compelling engineering benefits: zero codebook matrices, zero commitment or EMA hyperparameters, and exponential implicit vocabulary growth. Compare two real speech-tokenizer configurations verified in Exercise `E00-12`:

- **S3Tokenizer-style configuration**: $d_{\mathrm{fsq}} = 8$ with $L_j = 3$ levels ($\{-1, 0, +1\}$) per dimension, yielding $V = 3^8 = 6561$.
- **Official NeuCodec configuration**: Fixed $16\ \mathrm{kHz}$ input ($24\ \mathrm{kHz}$ decode), $d_{\mathrm{fsq}} = 8$ with $[4]^8$, yielding implicit vocabulary $V = 4^8 = 65{,}536$ ($800.0\ \mathrm{bps}$ at $50\ \mathrm{Hz}$, a $320\times$ compression against $16\ \mathrm{kHz}$ 16-bit PCM, with extreme boundary IDs `neucodec_boundary_ids: [0, 65535]`). Note Eq. (0-19) writes big-endian basis weights $\prod_{r=j+1}^d L_r$, whereas `neuphonic/neucodec` (`vector-quantize-pytorch`) applies even-level pre-shifting with a **little-endian** basis $\sum_{j=1}^d d_j \prod_{r=1}^{j-1} L_r$—align endianness when matching intermediate upstream token IDs.

![Figure 91: Two geometric philosophies of discrete audio quantization: multi-stage RVQ residual refinement vs. FSQ implicit integer grid](../figures_en/fig91_concept_rvq_fsq_geometry.png)

Read Figure 91 left and right to lock in the geometric contrast:

1. **Panel (a) multi-stage RVQ**: Dashed lines mark stage-1 explicit codebook Voronoi boundaries; the large blue vector $q_1 = e_1$ captures coarse semantics, then green $q_2$ and red $q_3$ step across shrinking dotted error circles to approximate $z_e \approx q_1 + q_2 + q_3$, supporting variable-bitrate truncation at the cost of EMA and dead-code resets.
2. **Panel (b) Finite Scalar Quantization (FSQ)**: $\operatorname{round}(2\tanh(z_j)) \in \{-2, \dots, 2\}$ lays down a regular $5 \times 5 = 25$-point green implicit lattice; red arrows snap each continuous vector straight to its nearest grid point with zero explicit lookup tables and zero EMA hyperparameters.
3. **Bottom decision boxes**: Choose RVQ when you need hierarchical single-frame truncation or semantic–acoustic splitting (e.g., Mimi); choose FSQ/LFQ when you want near-$100\%$ utilization and minimal training overhead (e.g., NeuCodec, S3-style tokenizers).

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

> **Gate 2a Checkpoint**: You have cleared all quantization foundations (VQ, STE, EMA, RVQ, FSQ/LFQ)! You can jump straight into [Chapter 3 (Neural Audio Codecs, Discrete Tokenizers & Streaming Vocoders)](03_neural-codecs-tokenizers.md) to put these tools to work, then return to §0.4–§0.5 Gate 2b before Chapters 4–8.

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

Why introduce $\varnothing$ (often written `_` in code and diagrams) instead of simply merging duplicates? Languages contain double letters such as `"oo"` in `"book"` or `"pp"` in `"apple"`. Test the 5-frame path `(b, o, _, o, k)` in strict order: merging duplicates first keeps both `"o"` tokens separated by the blank `_`, and deleting `_` second produces **`"book"`**! Reversing the order (deleting `_` first) causes both `"o"` tokens to collide and collapse into **`"bok"`**:

- $\mathcal{B}(\mathrm{a}, \mathrm{a}, \varnothing) = \mathcal{B}_{\text{del}}(\mathrm{a}, \varnothing) = \text{"a"}$;
- $\mathcal{B}(\mathrm{a}, \varnothing, \mathrm{a}) = \mathcal{B}_{\text{del}}(\mathrm{a}, \varnothing, \mathrm{a}) = \text{"aa"}$;
- $\mathcal{B}(\mathrm{b}, \mathrm{o}, \varnothing, \mathrm{o}, \mathrm{k}) = \text{"book"}$, whereas without the blank separator $\mathcal{B}(\mathrm{b}, \mathrm{o}, \mathrm{o}, \mathrm{k}) = \text{"bok"}$.

![Figure 144: CTC blank collapse rule and 5-frame lattice path trace ("book" vs. "bok")](../figures_en/fig144_concept_ctc_trellis_collapse.png)

Read Figure 144 in three steps to lock in the exact role of the CTC blank (`_` in the figure denotes $\varnothing$ in the equations):

1. **Panel (a) solid green path vs. dashed red path**: The green path detours through the gold blank node `_` at $t = 3$ to separate the two `"o"` frames at $t = 2$ and $t = 4$, spelling `"book"`; skipping `_` along the dashed red shortcut collapses the word into `"bok"`.
2. **Panel (b) two collapse orders on `["b","o","_","o","k"]`**: The top green box runs **① Dedup → ② Drop `_`** and preserves both `"o"`s (`"book"`); the bottom red box flips the order (**① Drop `_` → ② Merge dups**), making the two `"o"`s collide into `"bok"`.
3. **Bottom rule**: The CTC blank `_` / $\varnothing$ is far more than "silence"—it is the sole mathematical barrier distinguishing one sustained vowel from two consecutive identical characters.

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

Complete Eq. (0-21) with the mirror-symmetric **backward recurrence** marching from $t = T - 1$ down to $t = 1$ (multiplying by the **next-frame $t + 1$** emission probabilities):

$$\beta_t(s) = \begin{cases}
\beta_{t+1}(s)\, p_{t+1, y'_s} + \beta_{t+1}(s+1)\, p_{t+1, y'_{s+1}}, & \text{if } y'_s = \varnothing \text{ or } y'_s = y'_{s+2}, \\[4pt]
\beta_{t+1}(s)\, p_{t+1, y'_s} + \beta_{t+1}(s+1)\, p_{t+1, y'_{s+1}} + \beta_{t+1}(s+2)\, p_{t+1, y'_{s+2}}, & \text{otherwise}.
\end{cases}$$

Now derive the logit gradient in Eq. (0-21) step by step. All complete valid paths passing through state $s$ at frame $t$ have combined probability $\alpha_t(s)\,\beta_t(s)$, so $P(\mathbf{y} \mid \mathbf{X}) = \sum_{s=1}^{S'} \alpha_t(s)\,\beta_t(s)$ holds at every frame $t$. Only states with $y'_s = k$ carry a single factor of $p_{t, k}$, giving $\frac{\partial P}{\partial p_{t, k}} = \frac{1}{p_{t, k}} \sum_{s: y'_s = k} \alpha_t(s)\,\beta_t(s)$.

Applying the Softmax Jacobian $\frac{\partial p_{t, j}}{\partial z_{t, k}} = p_{t, j}(\delta_{j k} - p_{t, k})$ proved in §0.1.3 to $\mathcal{L}_{\mathrm{CTC}} = -\ln P$ and expanding both terms:

$$\begin{aligned}
\frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{t, k}}
&= -\frac{1}{P} \sum_{j} \frac{\partial P}{\partial p_{t, j}}\, p_{t, j}(\delta_{j k} - p_{t, k}) \\
&= -\frac{1}{P}\!\left(\sum_{j} \frac{\partial P}{\partial p_{t, j}} p_{t, j}\delta_{jk} - p_{t, k} \sum_{j} \frac{\partial P}{\partial p_{t, j}} p_{t, j}\right) \\
&= -\frac{1}{P} \left(\sum_{s:\, y'_s = k} \alpha_t(s)\beta_t(s) - p_{t, k} \sum_{s=1}^{S'} \alpha_t(s)\beta_t(s)\right)
= p_{t, k} - \frac{1}{P} \sum_{s:\, y'_s = k} \alpha_t(s)\beta_t(s).
\end{aligned}$$

From line 2 to line 3, the left sum collapses via $\delta_{jk}$ onto $j = k$ (canceling $p_{t,k}$), while the right sum merges every symbol $j$ back into the full state sum $\sum_{s=1}^{S'}\alpha_t(s)\beta_t(s) = P$, canceling $-\frac{1}{P}$ to leave $+p_{t,k}$!

This mirrors §0.1.3's cross-entropy gradient $p_{t, k} - y_{t, k}$: the second term is simply the **posterior soft-alignment probability** that frame $t$ emits symbol $k$ given the utterance transcript. In code, all products and sums run in log space via Eq. (0-6)'s $\operatorname{LSE}$ (see `ctc_forward_logprob` in [`math_foundations.py`](../codes/chapters/ch00/core/math_foundations.py)) to avoid floating-point underflow on long utterances.

**Why Greedy Decoding Fails and Prefix Beam Search Intuition**

The simplest inference rule is **greedy decoding**: pick $\hat{\pi}_t = \arg\max_k p_{t, k}$ independently at every frame, then collapse. However, this maximizes the single best path $\arg\max_{\boldsymbol{\pi}} P(\boldsymbol{\pi} \mid \mathbf{X})$ rather than the highest-probability collapsed transcript $\arg\max_{\mathbf{y}} \sum_{\boldsymbol{\pi} \in \mathcal{B}^{-1}(\mathbf{y})} P(\boldsymbol{\pi} \mid \mathbf{X})$.

Consider a minimal two-frame counterexample over $\{\varnothing, \mathrm{a}\}$ where both frames predict $[0.55, 0.45]$. The single highest-probability path is $(\varnothing, \varnothing)$ with probability $0.55^2 = 0.3025$, so greedy decoding outputs the empty string.

Yet the three paths collapsing to `"a"`—$(\varnothing, \mathrm{a})$, $(\mathrm{a}, \varnothing)$, and $(\mathrm{a}, \mathrm{a})$—sum to $0.2475 + 0.2475 + 0.2025 = \mathbf{0.6975}$, more than double the empty string.

**Prefix Beam Search** fixes this mismatch by tracking two probabilities per candidate prefix $\ell$ at step $t$—$P_{\mathrm{blank}}(\ell, t)$ ending in blank and $P_{\mathrm{nonblank}}(\ell, t)$ ending in non-blank. Fill out the two-frame table for `[0.55, 0.45]` to watch `"a"` overtake `""` via path merging:

| Frame & Prefix $\ell$ | Ending in Blank $P_{\mathrm{blank}}(\ell, t)$ | Ending in Non-Blank $P_{\mathrm{nonblank}}(\ell, t)$ | Merged Total $P(\ell, t)$ |
|---|---|---|---|
| $t = 1$: empty `""` | $0.5500$ | $0.0000$ | $0.5500$ (leads briefly) |
| $t = 1$: prefix `"a"` | $0.0000$ | $0.4500$ | $0.4500$ |
| $t = 2$: empty `""` | $0.55 \times 0.55 = 0.3025$ | $0.0000$ | $0.3025$ |
| $t = 2$: prefix `"a"` | $0.45 \times 0.55 = 0.2475$ | $(0.55 + 0.45) \times 0.45 = 0.4500$ | **$0.6975$ (overtakes `""`!)** |

> **Anchor Calculation 0-4: 3-Frame Exact CTC Forward–Backward DP, Gradient Check & Brute Force (matches `E00-13`, exact `0.8`)**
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
> **Method 2 (fill both forward $\alpha$ and backward $\beta$ tables via Eq. (0-21))**:
>
> | Frame $t$ | $\alpha_t(1),\ \alpha_t(2),\ \alpha_t(3)$ | $\beta_t(1),\ \beta_t(2),\ \beta_t(3)$ | Per-Frame Conservation $\sum_{s=1}^3 \alpha_t(s)\beta_t(s)$ |
> |---|---|---|---|
> | $t = 1$ | $0.500,\ 0.500,\ 0.000$ | $0.720,\ 0.880,\ 0.280$ | $0.360 + 0.440 + 0 = \mathbf{0.800}$ |
> | $t = 2$ | $0.200,\ 0.600,\ 0.200$ | $0.300,\ 1.000,\ 0.700$ | $0.060 + 0.600 + 0.140 = \mathbf{0.800}$ |
> | $t = 3$ | $0.140,\ 0.240,\ 0.560$ | $0.000,\ 1.000,\ 1.000$ | $0 + 0.240 + 0.560 = \mathbf{0.800}$ |
>
> Check two details: (1) Terminal sum $P(\mathrm{a} \mid \mathbf{X}) = \alpha_3(2) + \alpha_3(3) = 0.240 + 0.560 = \mathbf{0.800}$ ($\mathcal{L}_{\mathrm{CTC}} = -\ln 0.8 \approx 0.223144\ \mathrm{nats}$), and $\sum_s \alpha_t(s)\beta_t(s)$ holds at exactly `0.800` on all three frames; (2) Plugging frame $2$, symbol `"a"` ($s = 2$ only) into Eq. (0-21) gives exact logit gradient $\frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{2, \mathrm{a}}} = p_{2,\mathrm{a}} - \frac{\alpha_2(2)\beta_2(2)}{P} = 0.600 - \frac{0.600 \times 1.000}{0.800} = 0.600 - 0.750 = \mathbf{-0.150}$, nudging the model to raise `"a"`'s confidence on frame $2$. Remember state $s = 3$ is $\varnothing$, forbidding a skip from $s = 1$ over $s = 2$ (which would illegally include $(\varnothing, \varnothing, \varnothing)$).

**Failure Boundary**: CTC assumes strictly monotonic alignment ($U \le T$) and frame-wise conditional independence. It fits ASR naturally, but cannot handle heavy word reordering in simultaneous translation (requiring cross-attention or autoregressive decoders in Chapter 5) and lacks strong standalone language modeling.

<a name="sec-0-4-2"></a>

### 0.4.2 Multi-Stream Autoregressive Factorization & Delay Pattern

Now turn to **multi-codebook autoregressive generation** for speech and general audio. Before reading the product symbols, picture a short clip of $T = 4$ frames with $Q = 4$ RVQ levels—a $4 \times 4 = 16$-cell integer grid $\mathbf{A} = \{a_{t, q}\}_{t=0..3,\, q=1..4}$. Feeding this 2D grid into a 1D left-to-right language model drove a clear four-step evolution:

1. **Flattened**: Unroll the $4 \times 4$ grid frame by frame into $a_{0,1}, a_{0,2}, a_{0,3}, a_{0,4}, a_{1,1}, \dots$—every dependency stays intact, yet steps swell to $Q T = 16$ and attention explodes $Q^2 = 16\times$.
2. **Parallel**: Predict all $4$ codebooks of a frame at once to restore $T = 4$ steps—fast, yet level $2$ cannot see what level $1$ just sampled, causing clashing residuals and metallic noise.
3. **Delay Pattern**: Shift codebook $q$ right by $\Delta_q = q - 1$ steps like a musical round—in just $T + Q - 1 = 7$ steps, every finer codebook sees all coarser levels from the same frame!
4. **Hierarchical Temporal–Depth (RQ / Depth Transformer)**: At $12.5\ \mathrm{Hz}$ with $Q = 8$, a $7$-step stagger waits $560\ \mathrm{ms}$ before speaking; let the big backbone run $T = 4$ steps and hand each step to a tiny vertical depth head for zero stagger wait.

With that 2D grid evolution in mind, read the unified equations for all four factorizations (whose flagship systems are dissected in Chapter 4):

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

Inspect the complete $7 \times 4$ **Delay Pattern** scheduling grid for Exercise `E00-14` (MusicGen style, $T = 4$ frames, $Q = 4$ codebooks, `-1` = inactive pad slot), tracing **bold frame `0`** down the diagonal:

| Macro Step $s$ | Codebook $q = 1$ ($\Delta = 0$) | Codebook $q = 2$ ($\Delta = 1$) | Codebook $q = 3$ ($\Delta = 2$) | Codebook $q = 4$ ($\Delta = 3$) | Streaming State |
|---|---|---|---|---|---|
| $s = 0$ | **`0`** | `-1` | `-1` | `-1` | Coarsest stage 1 starts alone |
| $s = 1$ | `1` | **`0`** | `-1` | `-1` | Stage 2 already sees $a_{0,1}$ |
| $s = 2$ | `2` | `1` | **`0`** | `-1` | Stage 3 sees $a_{0,1}, a_{0,2}$ |
| $s = 3$ | `3` | `2` | `1` | **`0`** | **Steady full stream: frame 0 complete, first audio ready!** |
| $s = 4$ | `-1` | `3` | `2` | `1` | Frame 1 complete & emitted |
| $s = 5$ | `-1` | `-1` | `3` | `2` | Frame 2 complete & emitted |
| $s = 6$ | `-1` | `-1` | `-1` | `3` | Tail drain: frame 3 complete |

This grid exposes both elegance and cost at once: whenever step $s = t + q - 1$ predicts $a_{t, q}$, all coarser codebooks $a_{t, 1}, \dots, a_{t, q-1}$ for frame $t$ already sit in history; setting $Q = 1$ or $\Delta_q = 0$ collapses the grid back to $T$ parallel steps. The price is waiting $(Q - 1)$ steps to complete frame $0$, adding $\Delta L_{\mathrm{delay}} = (Q - 1) / f_r$.

At $12.5\ \mathrm{Hz}$ ($80\ \mathrm{ms}$/frame) with $Q = 8$, a full staircase delay adds $7 \times 80 = 560\ \mathrm{ms}$. Real-time full-duplex systems in Chapters 4 and 9 therefore restrict semantic–acoustic delay to $\Delta = 1$ or adopt a zero-delay Depth Transformer.

**Failure Boundary**: Increasing RVQ depth $Q$ under pure parallel decoding without a delay pattern or depth head causes independent sampling across stages to pick incompatible branches, quickly producing warbling and high-frequency crackling.

---

<a name="sec-0-5"></a>

## 0.5 Gate 2b (Part 2): Continuous Generation Foundations (OT-CFM, Euler Integration & CFG)

Discrete autoregression excels at semantic structure and coarse prosody, yet converting coarse tokens, phonemes, or text prompts into high-fidelity continuous Mel spectrograms or waveform latents (Chapter 3 vocoders, Chapter 6 flow-matching TTS, Chapter 8 music/SFX generation) relies heavily on **Conditional Flow Matching (CFM)**.

Using only first-year ordinary differential equations and elementary expectation, this section develops Optimal-Transport CFM (OT-CFM), ODE integration, and Classifier-Free Guidance without invoking stochastic differential equations or Gate 3 diffusion theory.

<a name="sec-0-5-1"></a>

### 0.5.1 Probability Flow, Continuity Equation & Optimal-Transport CFM (OT-CFM)

Imagine starting from simple Gaussian noise particles $\mathbf{x}_0 \sim p_0 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ and transporting them smoothly over continuous **flow time** $\tau \in [0, 1]$ (distinct from discrete token step $t$) onto a target acoustic distribution $\mathbf{x}_1 \sim p_1 = p_{\mathrm{data}}$.

Assigning a deterministic velocity field $\mathbf{v}_\tau(\mathbf{x})$ moves particles along an ODE trajectory. Understand the continuity equation and divergence $\nabla_{\mathbf{x}}\cdot$ through a **1D water pipe** of water density $\rho(x, \tau)$ and speed $v(x, \tau)$: whenever more water flows in on the left than exits on the right ($\frac{\partial(\rho v)}{\partial x} < 0$), water level rises at rate $\frac{\partial \rho}{\partial \tau} = -\frac{\partial(\rho v)}{\partial x} > 0$. Summing flux derivatives over all $D$ axes defines divergence $\nabla_{\mathbf{x}} \cdot \mathbf{f} = \sum_{d=1}^D \frac{\partial f_d}{\partial x_d}$, giving high-dimensional probability conservation.

For real speech distributions $p_1$, the marginal velocity field $\mathbf{v}_\tau(\mathbf{x})$ has no closed form. The insight of **Optimal-Transport Conditional Flow Matching (OT-CFM)** is simple: once we **condition on a paired noise sample $\mathbf{x}_0$ and real target $\mathbf{x}_1$**, the straightest, minimum-energy path connecting them is a constant-velocity line:

$$\begin{aligned}
\frac{\mathrm{d}\mathbf{x}_\tau}{\mathrm{d}\tau} &= \mathbf{v}_\tau(\mathbf{x}_\tau), \qquad
\frac{\partial p_\tau(\mathbf{x})}{\partial \tau} + \nabla_{\mathbf{x}} \cdot \bigl(p_\tau(\mathbf{x})\,\mathbf{v}_\tau(\mathbf{x})\bigr) = 0,\\
\mathbf{x}_\tau &= (1 - \tau)\,\mathbf{x}_0 + \tau\,\mathbf{x}_1, \qquad
\mathbf{u}_\tau(\mathbf{x}_\tau \mid \mathbf{x}_0, \mathbf{x}_1) = \frac{\mathrm{d}\mathbf{x}_\tau}{\mathrm{d}\tau} = \mathbf{x}_1 - \mathbf{x}_0.
\end{aligned}\tag{0-23}$$

Check both endpoints of Eq. (0-23): at $\tau = 0$, $\mathbf{x}_0$ is pure noise; at $\tau = 1$, $\mathbf{x}_1$ is the real acoustic sample; across $\tau \in [0, 1]$, conditional velocity stays constant at $\mathbf{x}_1 - \mathbf{x}_0$ with zero acceleration.

Beginners often spot an intriguing puzzle here: **randomly paired straight lines clearly cross mid-flight—which velocity should the network learn at a crossing?** A 1D two-particle toy example resolves it in seconds. Let Path A run from $-1$ to $+1$ (velocity $+2$) and Path B run from $+1$ to $-1$ (velocity $-2$), crossing at $\tau = 0.5, x = 0$. Regressing both with MSE predicts their conditional mean $\frac{(+2) + (-2)}{2} = \mathbf{0}$, so at inference two opposing streams gently slow and veer apart instead of colliding, uncrossing straight lines into a valid non-intersecting probability flow!

We now prove the **gradient-equivalence theorem** without skipping steps. Define the ideal marginal objective $\mathcal{L}_{\mathrm{FM}}(\theta) = \mathbb{E}_{\tau, \mathbf{x}_\tau}[\|\mathbf{v}_\theta(\mathbf{x}_\tau, \tau) - \mathbf{v}_\tau(\mathbf{x}_\tau)\|_2^2]$ alongside the tractable conditional objective $\mathcal{L}_{\mathrm{CFM}}(\theta) = \mathbb{E}_{\tau, \mathbf{x}_0, \mathbf{x}_1}[\|\mathbf{v}_\theta(\mathbf{x}_\tau, \tau) - \mathbf{u}_\tau\|_2^2]$.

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

<a name="sec-0-5-2"></a>

### 0.5.2 Euler & Midpoint ODE Integrators and Classifier-Free Guidance (CFG)

At inference time, we draw $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, divide $[0, 1]$ into $N$ uniform steps of size $\Delta\tau = 1 / N$, and march $\mathbf{x}_0$ to $\mathbf{x}_1$ with an explicit ODE solver. Audio flow-matching systems predominantly use **Forward Euler** and **Midpoint (RK2)**:

$$\begin{aligned}
\text{Euler:}\quad \mathbf{x}_{\tau + \Delta\tau} &= \mathbf{x}_\tau + \Delta\tau\,\mathbf{v}_\theta(\mathbf{x}_\tau, \tau),\\
\text{Midpoint:}\quad \mathbf{x}_{\tau + \Delta\tau / 2} &= \mathbf{x}_\tau + \frac{\Delta\tau}{2}\,\mathbf{v}_\theta(\mathbf{x}_\tau, \tau), \qquad
\mathbf{x}_{\tau + \Delta\tau} = \mathbf{x}_\tau + \Delta\tau\,\mathbf{v}_\theta\!\left(\mathbf{x}_{\tau + \Delta\tau / 2},\ \tau + \frac{\Delta\tau}{2}\right).
\end{aligned}\tag{0-25}$$

By Taylor expansion, Euler costs $1$ neural function evaluation ($1\ \mathrm{NFE}$) per step with global truncation error $O(\Delta\tau)$—and is exact even at $N = 1$ along a straight constant-velocity line. Midpoint probes the half-step velocity to cut global error to $O(\Delta\tau^2)$ along curved flows, at the price of $2\ \mathrm{NFE}$ per step.

Hand-test both integrators with $N = 2$ steps ($\Delta\tau = 0.5$) on a simple **curved trajectory** $x(\tau) = \tau^2$ ($v(\tau) = 2\tau$, from $x(0)=0$ to true endpoint $x(1)=\mathbf{1.00}$):

- **2-step Euler**: Step 1 uses start speed $v(0) = 0 \implies x_{0.5} = 0$; Step 2 uses $v(0.5) = 1.0 \implies x_1 = 0 + 0.5 \times 1.0 = \mathbf{0.50}$ (a huge **$0.50$** error!).
- **2-step Midpoint**: Step 1 checks midpoint $\tau = 0.25$ ($v = 0.5 \implies x_{0.5} = 0.25$); Step 2 checks $\tau = 0.75$ ($v = 1.5 \implies x_1 = 0.25 + 0.5 \times 1.5 = \mathbf{1.00}$, **zero error**!).

In TTS or text-to-audio synthesis, generated Mel spectrograms must adhere tightly to conditioning $\mathbf{c}$ (text, speaker reference, or prompt), whereas plain conditional sampling $\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c})$ often sounds overly smooth.

During training, dropping $\mathbf{c}$ to a null condition $\varnothing$ with probability around $10\%$ teaches one network both conditional velocity $\mathbf{v}_c = \mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c})$ and unconditional velocity $\mathbf{v}_u = \mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing)$. Inference applies **Classifier-Free Guidance (CFG)** with guidance scale $w_{\mathrm{cfg}}$:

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

Figure 92 brings §0.5.1's straight transport and this section's CFG vector extrapolation together side by side:

![Figure 92: Optimal-Transport Conditional Flow Matching (OT-CFM) straight path vs. curved VP-SDE diffusion and CFG geometry](../figures_en/fig92_concept_otcfm_vs_diffusion.png)

Read Figure 92 in three steps to combine path geometry with vector guidance:

1. **Panel (a) solid green line vs. dashed rust curve**: Moving from prior noise $x_0 = (-2, 1)$ to conditional target $x_1 = (3, 4)$, a classical curved diffusion path (VP-SDE, 20–50 steps) bends repeatedly, whereas OT-CFM drives straight at constant velocity $u_\tau = x_1 - x_0 = (5, 3)$ in just $2\text{–}10$ steps.
2. **Panel (b) three velocity arrows**: The dotted line from $\mathbf{v}_{\mathrm{uncond}}$ to $\mathbf{v}_{\mathrm{cond}}$ marks the text-and-timbre contrast direction $\mathbf{v}_c - \mathbf{v}_u$; setting $w > 1$ extends past $\mathbf{v}_{\mathrm{cond}}$ along that line to the rust vector $\mathbf{v}_{\mathrm{cfg}}$.
3. **Bottom oversaturation warning**: Pushing $w$ too high sharpens conditioning at first, then slingshots samples outside the valid acoustic manifold—the exact overshoot computed next in Anchor Calculation 0-5.

<a name="sec-0-5-3"></a>

### 0.5.3 Anchor Calculation 0-5 (1D Gaussian OT-CFM, Euler Exactness & CFG Overshoot)

Before Part 2 of Anchor Calculation 0-5, derive the **exact 1D monotone Gaussian OT marginal velocity field** (transporting $\mathcal{N}(0, 1)$ to $\mathcal{N}(\mu, \sigma_1^2)$) in four elementary algebraic steps:

1. The order-preserving linear map $x_1 = \mu + \sigma_1 x_0$ transforms standard normal $x_0 \sim \mathcal{N}(0, 1)$ identically into $\mathcal{N}(\mu, \sigma_1^2)$.
2. Substitute into the straight-line path: $x_\tau = (1 - \tau) x_0 + \tau(\mu + \sigma_1 x_0) = \tau\mu + \bigl(1 - (1 - \sigma_1)\tau\bigr) x_0$.
3. Invert for the unique starting noise corresponding to $x_\tau$: $x_0 = \dfrac{x_\tau - \tau\mu}{1 - (1 - \sigma_1)\tau}$.
4. Plug into the constant velocity $u = x_1 - x_0 = \mu - (1 - \sigma_1) x_0$ to obtain the exact marginal field:

$$v(x, \tau; \mu) = \mu - \frac{1 - \sigma_1}{1 - (1 - \sigma_1)\tau}(x - \tau\mu).$$

> **Anchor Calculation 0-5: OT-CFM Straight-Line Exactness & CFG Overshoot (matches `E00-15`)**
>
> **Part 1 (constant-velocity path & CFG boundary check, `E00-15`)**: Take $x_0 = -1.0$, $x_1 = 3.0$, and constant velocity $u = x_1 - x_0 = 4.0$. Running $N = 4$ Euler steps ($\Delta\tau = 0.25$) adds $\Delta\tau \cdot u = 1.0$ per step along $-1.0 \to 0.0 \to 1.0 \to 2.0 \to \mathbf{3.0}$, hitting the target with zero error. For $v_c = 2.0$ and $v_u = 0.5$ in Eq. (0-26), $w_{\mathrm{cfg}} = 1.0$ gives $\tilde{v} = 0.5 + 1.0(2.0 - 0.5) = \mathbf{2.0}$ (exact $v_c$), while $w_{\mathrm{cfg}} = 3.0$ gives $\tilde{v} = 0.5 + 3.0(1.5) = \mathbf{5.0}$.
>
> **Part 2 (1D marginal Gaussian OT transport & CFG overshoot)**: Set $\sigma_1 = 0.5$, unconditional mean $\mu_u = 0.0$, and conditional mean $\mu_c = 2.0$ in the exact marginal velocity field $v(x, \tau; \mu) = \mu - \frac{0.5}{1 - 0.5\tau}(x - \tau \mu)$ derived above. Starting at $x_0 = -1.0$ with $N = 2$ Euler steps ($\Delta\tau = 0.5$):
>
> - **Unguided ($w_{\mathrm{cfg}} = 1.0$)**: Step 1 ($\tau = 0.0$) gives $v_c = 2.0 - 0.5(-1.0) = 2.5000$ and $x_{0.5} = -1.0 + 0.5 \times 2.5000 = \mathbf{0.2500}$; Step 2 ($\tau = 0.5$) gives $v_c = 2.0 - \frac{0.5}{0.75}(0.25 - 1.0) = 2.0 - (-0.5) = 2.5000$ (constant velocity) and $x_1 = 0.25 + 0.5 \times 2.5000 = \mathbf{1.5000}$. Against the exact OT endpoint $\mu_c + \sigma_1 x_0 = 2.0 + 0.5(-1.0) = 1.5000$, **discretization error is strictly zero**.
>
> - **Strong guidance ($w_{\mathrm{cfg}} = 2.0$)**: Step 1 ($\tau = 0.0$) gives $v_u = 0 - 0.5(-1.0) = 0.5000$, $v_c = 2.5000$, $\tilde{v} = 0.5 + 2.0(2.5 - 0.5) = 4.5000$, and $x_{0.5} = -1.0 + 0.5 \times 4.5000 = \mathbf{1.2500}$; Step 2 ($\tau = 0.5$) gives $v_u = 0 - \frac{0.5}{0.75}(1.25) = -0.8333$, $v_c = 2.0 - \frac{0.5}{0.75}(1.25 - 1.0) = 1.8333$, $\tilde{v} = -0.8333 + 2.0(1.8333 + 0.8333) = 4.5000$, and $x_1 = 1.25 + 0.5 \times 4.5000 = \mathbf{3.5000}$.

Comparing those two endpoints is eye-opening: $w_{\mathrm{cfg}} = 1.0$ lands squarely within $1\sigma_1$ of $\mathcal{N}(2.0, 0.5^2)$ at $1.50$, whereas $w_{\mathrm{cfg}} = 2.0$ slingshots the sample out to $3.50$ ($+3\sigma_1$ beyond the mean). In Mel spectrogram synthesis, such overshoot saturates high-frequency energy and triggers harsh metallic ringing and hiss through the neural vocoder.

![Figure 5: 6-frame CTC peaky posteriors with full-path sum and OT-CFM straight-flow vs. curved-trajectory step-error comparison](../figures_en/fig05_ch00_ctc_otcfm_toy.png)

Read Figure 5 in three steps to inspect both quantitative simulations for Gate 2b:

1. **Panel (a) 6-frame CTC peaky posteriors & full path sum**: Over symbols `ε (blank / ∅)`, `a`, and `b` across 6 frames $t = 0 \dots 5$ (target $\mathbf{y} = [a, b]$), following the dashed red greedy path yields only $P_{\mathrm{greedy}} = 0.72\times 0.81\times 0.65\times 0.78\times 0.82\times 0.74 \approx \mathbf{0.179}$, whereas summing all valid alignments via Eq. (0-21) forward DP jumps to $P_{\mathrm{exact}} = \mathbf{0.598}$ (over $3.3\times$ higher!).
2. **Panel (b) straight OT-CFM vs. curved-path Euler error**: Moving from $x(0) = -1.2$ to target $x(1) = 2.0$, straight OT-CFM Euler lands squarely on **`2.00`** whether using $1$, $2$, or $4$ steps; by contrast, running $2$-step Euler on the curved diffusion path (dotted purple) suffers **`+1.49`** truncation drift and overshoots to **`3.49`**.
3. **Bottom CFG box in panel (b)**: With $v_u = 0.8$, $v_c = 3.2$, and $w = 2.0$, CFG extrapolates to $v_{\mathrm{cfg}} = 0.8 + 2.0(3.2 - 0.8) = 5.6$—echoing Anchor Calculation 0-5's warning against pushing samples off the acoustic manifold.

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

This section preserves all 16 deterministic zero-GPU exercises (`E00-01`–`E00-16`) with their original IDs and anchors, organized into a **4-tier (T1–T4) progressive roadmap**. Both the intuition hint and full answer start collapsed to avoid spoilers—work each calculation by hand first, then expand to verify:

| Tier | Recommended Exercises | Difficulty & Goal | Core Topics Covered |
|---|---|---|---|
| **T1 · Conceptual Warm-Up & Dimensional Fluency** | `E00-01`, `E00-02`, `E00-03`, `E00-05` | Cement Gate 1A rulers and matrix-shape intuition | PCM SQNR & decibels, stable Softmax/PPL, KL asymmetry, Log-Mel shape & frame rate |
| **T2 · Classic Signal & Backbone Hand Checks** | `E00-04`, `E00-06`, `E00-07`, `E00-08`, `E00-09` | Master Gate 1B time–frequency and attention arithmetic | Hann STFT WOLA/NOLA, wav2vec 2.0 & Mimi receptive fields, causal masks, GQA & KV memory |
| **T3 · Quantization, Alignment & Generation Core** | `E00-11`, `E00-12`, `E00-13`, `E00-14`, `E00-15` | Connect Gate 2a/2b discrete and continuous engines | Two-stage RVQ decay, FSQ mixed-radix IDs, CTC forward DP, Delay grids, OT-CFM & CFG |
| **T4 · Cross-Module Synthesis & Frontier Bridge** | `E00-10`, `E00-16` | Unify omni-modal clocks and closed-loop budgets | 1D RoPE invariance & 3D TMRoPE AV clock, end-to-end Mel → Delay Grid → Causal KV budget |

> **Scope & Reproduction Note**: All 16 exercises are verified deterministically in pure NumPy by [`math_foundations.py`](../codes/chapters/ch00/core/math_foundations.py) and [`chapter00_exercises.py`](../codes/chapters/ch00/chapter00_exercises.py); shared environment and listening conventions appear in the [15-Minute Quickstart](00a_quickstart.md). Run the command below from the repository root to check every answer on CPU in under half a second:

```bash
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises
```

<a id="e00-01"></a>

#### E00-01: Why Does Each PCM Bit Add 6.02 dB While Power and Amplitude Differ by 2×?

Using Eqs. (0-2) and (0-4), compute the theoretical full-scale sinusoidal signal-to-quantization-noise ratio (SQNR, in $\mathrm{dB}$) for $8$-bit and $16$-bit uniform linear PCM. Then compute the decibel equivalents of a $2\times$ power ratio and a $2\times$ equal-impedance amplitude ratio, explaining why the two logarithmic prefactors differ by a factor of two.

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

Plug into the full-scale sine ruler $6.0206\,B_{\mathrm{bit}} + 1.7609$, then return to the power-ratio definition $10\log_{10}(P_2 / P_1)$. A classic pitfall is plugging a $2\times$ amplitude jump into $10\log_{10}(2) \approx 3.01\ \mathrm{dB}$ instead of remembering that equal-impedance power scales as amplitude squared ($2\times$ amplitude $\implies 4\times$ power).

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

Substituting $B_{\mathrm{bit}} = 8$ and $B_{\mathrm{bit}} = 16$ into $\mathrm{SQNR}_{\mathrm{dB}} = 6.0206\,B_{\mathrm{bit}} + 1.7609$ gives an SQNR of $\mathbf{49.9257\ \mathrm{dB}}$ for $8$-bit uniform PCM and $\mathbf{98.0905\ \mathrm{dB}}$ for $16$-bit uniform PCM. Every extra bit adds $20\log_{10} 2 \approx 6.0206\ \mathrm{dB}$ (so $8$ extra bits add $+48.1648\ \mathrm{dB}$).

Decibels always measure power ratios: doubling power yields $10\log_{10} 2 \approx \mathbf{3.0103\ \mathrm{dB}}$, whereas doubling amplitude at equal impedance quadruples power and yields $20\log_{10} 2 \approx \mathbf{6.0206\ \mathrm{dB}}$. Boundary condition: this SQNR formula assumes a full-scale input with uniform white quantization error; quiet speech $20\ \mathrm{dB}$ below full scale loses $20\ \mathrm{dB}$ of effective SQNR.

</details>

<a id="e00-02"></a>

#### E00-02: Why Is Numerically Stable Softmax Invariant to Additive Shifts?

Given logits $\mathbf{z} = [2.0, 1.0, 0.0]^\top$ with target class index $0$, use Eqs. (0-6) and (0-7) to compute the leading probability $p_0$, cross-entropy loss $\mathcal{L}_{\mathrm{CE}}$ (in $\mathrm{nats}$), and perplexity $\mathrm{PPL}$. Then add $+1000.0$ to every entry of $\mathbf{z}$ and verify the maximum absolute discrepancy after max-shift stabilization.

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

Subtract the maximum $z_{\max} = 2.0$ first so the largest exponent becomes $e^0 = 1$. Notice a neat shortcut: because the target entry happens to be the maximum (shifted to $0$), $\mathcal{L}_{\mathrm{CE}} = -\ln(1/Z) = \ln Z$, making perplexity $\mathrm{PPL} = e^{\ln Z}$ equal the shifted partition sum $Z$ directly.

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

Subtracting $m = 2.0$ shifts the logits to $[0.0, -1.0, -2.0]^\top$, yielding partition sum $Z = 1 + e^{-1} + e^{-2} \approx 1.503215$. This gives $p_0 = 1 / Z \approx \mathbf{0.665241}$ (with $p_1 \approx 0.244728$ and $p_2 \approx 0.090031$), cross-entropy loss $\mathcal{L}_{\mathrm{CE}} = -\ln p_0 = \ln Z \approx \mathbf{0.407606\ \mathrm{nats}}$, and perplexity $\mathrm{PPL} = e^{\mathcal{L}_{\mathrm{CE}}} = Z \approx \mathbf{1.503215}$.

Adding any constant $c = 1000.0$ raises the maximum to $m + c$, so every difference $(z_k + c) - (m + c) = z_k - m$ remains bit-for-bit identical and the maximum absolute probability error is strictly $\mathbf{0.0}$. Without max-subtraction, evaluating $e^{1002}$ overflows IEEE 754 double precision to `inf`, producing `inf / inf = NaN`.

</details>

<a id="e00-03"></a>

#### E00-03: Why Does Swapping the Arguments of KL Divergence Change Its Value?

Take two binary probability distributions $p = [0.8, 0.2]^\top$ and $q = [0.5, 0.5]^\top$. Using Eq. (0-7), evaluate both the forward divergence $D_{\mathrm{KL}}(p \| q)$ and the reverse divergence $D_{\mathrm{KL}}(q \| p)$ in $\mathrm{nats}$, and explain what this asymmetry implies for audio model distillation and reinforcement learning regularization.

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

Remember the rule: the distribution on the left of `||` both weights the sum and sits in the numerator inside the logarithm. $D_{\mathrm{KL}}(p \| q)$ heavily penalizes small $q$ wherever $p > 0$, whereas $D_{\mathrm{KL}}(q \| p)$ penalizes small $p$ wherever $q > 0$; avoid treating KL like a symmetric Euclidean distance.

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

Weighting log-ratios by $p$ gives the forward KL divergence:

$$
D_{\mathrm{KL}}(p \| q) = 0.8\ln\!\left(\frac{0.8}{0.5}\right) + 0.2\ln\!\left(\frac{0.2}{0.5}\right) = 0.8\ln 1.6 + 0.2\ln 0.4 \approx \mathbf{0.192745\ \mathrm{nats}}.
$$

Weighting by $q$ instead yields the reverse KL divergence:

$$
D_{\mathrm{KL}}(q \| p) = 0.5\ln\!\left(\frac{0.5}{0.8}\right) + 0.5\ln\!\left(\frac{0.5}{0.2}\right) = 0.5\ln(0.625 \times 2.5) \approx \mathbf{0.223144\ \mathrm{nats}}.
$$

The gap of $0.030399\ \mathrm{nats}$ confirms that KL divergence is asymmetric and not a true metric. Minimizing forward KL encourages mode-covering behavior across the target support, whereas minimizing reverse KL favors mode-seeking concentration around a dominant peak, so distillation and RL penalties must specify direction explicitly.

</details>

<a id="e00-04"></a>

#### E00-04: How Do Hann-Windowed STFT and WOLA Achieve Machine-Zero Reconstruction?

At $f_s = 16\ \mathrm{kHz}$, synthesize a $1680$-sample ($400 + 8 \times 160$) two-tone signal $x[n] = \sin(2\pi \cdot 440\,n / f_s) + 0.5\cos(2\pi \cdot 1000\,n / f_s)$. Compute its one-sided real STFT with a periodic Hann window of length $N_{\mathrm{fft}} = 400$ ($25\ \mathrm{ms}$) and hop $H = 160$ ($10\ \mathrm{ms}$), invert via Eq. (0-9) WOLA, and find the spectrogram dimensions and maximum absolute error over interior interval $[400, 1280)$.

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

One-sided real FFT bins equal $N_{\mathrm{fft}}/2 + 1$ (including DC and Nyquist), and unpadded frame count is $1 + (N - N_{\mathrm{win}})/H$. Although $H = 160$ ($60\%$ overlap) is not squared-window constant COLA ($W_2 \equiv 1.50$ requires $75\%$ overlap), it strictly satisfies **NOLA** ($W_2[n] = \sum_\ell w^2[n - \ell H] > 0$), so dividing pointwise by $W_2[n]$ yields machine-zero interior reconstruction.

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

One-sided frequency bins equal $N_{\mathrm{fft}} / 2 + 1 = 400 / 2 + 1 = 201$, and unpadded complete frames equal $1 + (1680 - 400) / 160 = 9$, giving a complex spectrogram of shape $\mathbf{201 \times 9}$. At hop $H = 160$ ($60\%$ overlap), the squared periodic Hann window sum $W_2[n] = \sum_\ell w^2[n - \ell H]$ strictly obeys NOLA ($W_2[n] > 0$) across the interior.

Pointwise $W_2[n]$ normalization in WOLA achieves a maximum interior reconstruction error of $\mathbf{6.66 \times 10^{-16}}$ (exact script value $6.661338 \times 10^{-16}$), at the double-precision rounding floor. At zero overlap $H = 400$, the window endpoint $w[0] = 0$ forces $W_2[400\ell] = 0$ (violating NOLA) and ruins reconstruction at frame boundaries; without dividing by $W_2[n]$, only $75\%$ overlap ($H = 100$, $W_2 \equiv 1.50$) avoids amplitude ripple.

</details>

<a id="e00-05"></a>

#### E00-05: Does Projecting a Power Spectrogram onto 80 Mel Bands Change Frame Rate?

Pass the $16\ \mathrm{kHz}$, $1680$-sample signal from E00-04 through an $80$-band HTK triangular Mel filterbank ($N_{\mathrm{fft}} = 400$, $H = 160$, log floor $10^{-10}$) following Eq. (0-10). Determine the output Log-Mel matrix dimensions and its temporal frame rate.

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

Write out the matrix dimensions $(80 \times 201) \times (201 \times 9)$ to see whether the filterbank compresses frequency or time. A frequent trap is dividing by window length $25\ \mathrm{ms}$ to get $40\ \mathrm{Hz}$—frame rate is always governed strictly by the **hop $H$**, never by $N_{\mathrm{fft}}$.

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

Multiplying the $80 \times 201$ Mel filterbank matrix into the $201 \times 9$ STFT power spectrogram compresses only the frequency axis from $201$ linear bins to $80$ perceptual Mel bands while preserving all $9$ time frames, producing shape $\mathbf{80 \times 9}$.

The temporal frame rate depends solely on sampling rate and hop size: $f_{\mathrm{stft}} = f_s / H = 16000 / 160 = \mathbf{100.0\ \mathrm{Hz}}$ ($10\ \mathrm{ms}$ per frame). Because Mel pooling discards complex phase and merges high-frequency linear bins irreversibly, waveform synthesis must rely on a neural vocoder (Chapters 3 and 6).

</details>

<a id="e00-06"></a>

#### E00-06: Tracing Cumulative Stride and Receptive Field in wav2vec 2.0

The wav2vec 2.0 convolutional front end processes $16\ \mathrm{kHz}$ waveforms through seven 1D convolutional layers with `(kernel, stride)` pairs $(10, 5)$, $(3, 2)$, $(3, 2)$, $(3, 2)$, $(3, 2)$, $(2, 2)$, and $(2, 2)$ (all dilation $1$). Apply Eq. (0-11) layer by layer to obtain cumulative stride, receptive field (in samples and milliseconds), and output frame rate.

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

Respect the update order: when computing layer $l$'s receptive field $R_l = R_{l-1} + (k_l - 1) S_{l-1}$, multiply by the **previous** cumulative stride $S_{l-1}$ first, and only afterward update $S_l = S_{l-1} s_l$. Accidentally using $S_l$ inflates the receptive field by a factor of two.

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

Starting from $S_0 = 1$ and $R_0 = 1$ with $R_\ell = R_{\ell-1} + (k_\ell - 1) S_{\ell-1}$ and $S_\ell = S_{\ell-1} s_\ell$, layer $1$ yields $R_1 = 10, S_1 = 5$. The next four $(3, 2)$ layers step through $R = 20, 40, 80, 160$ and $S = 10, 20, 40, 80$, and the final two $(2, 2)$ layers reach $R_6 = 240, S_6 = 160$ and terminal values $R_7 = \mathbf{400}$ and $S_7 = \mathbf{320}$.

At $16\ \mathrm{kHz}$, a cumulative stride of $320$ samples equals $\mathbf{20.0\ \mathrm{ms}}$ (frame rate $16000 / 320 = \mathbf{50.0\ \mathrm{Hz}}$), and the receptive field of $400$ samples equals $\mathbf{25.0\ \mathrm{ms}}$. Thus wav2vec 2.0's convolutional front end deliberately mirrors the classic $25\ \mathrm{ms}$ window and $20\ \mathrm{ms}$ hop of short-time speech analysis.

</details>

<a id="e00-07"></a>

#### E00-07: Mimi's 25 Hz 10-Layer SEANet Receptive Field and 12.5 Hz Total Stride Chain

On $24\ \mathrm{kHz}$ audio, Mimi downsamples in two phases: a pre-attention 10-layer causal SEANet stacking stem $(7,1,1)$, four `res + down` pairs `[(3,1,1),(8,4,1), (3,1,1),(10,5,1), (3,1,1),(12,6,1), (3,1,1),(16,8,1)]`, and tail $(3,1,1)$, followed by an 8-layer $10\ \mathrm{s}$ causal sliding-window Transformer and a post-attention $(4,2,1)$ causal conv. Using Eq. (0-11), compute the pre-attention SEANet stride and pure convolutional receptive field, plus the final output token rate. (Spiral link: Chapter 3 `E03-10` extends this chain to Split-RVQ and semantic distillation.)

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

Include stem/tail `k=7, 3` and all four `k=3` residual convs across the pre-attention stride $4 \times 5 \times 6 \times 8 = 960$ ($25\ \mathrm{Hz}$); the post-attention `(4, 2, 1)` conv doubles total stride to $1920$ ($12.5\ \mathrm{Hz}$) and must not be spliced across the $10\ \mathrm{s}$ attention window into pure conv RF.

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

Mimi's 10-layer pre-attention causal SEANet accumulates stride $S_{\mathrm{SEANet}} = 4 \times 5 \times 6 \times 8 = \mathbf{960}$ ($25\ \mathrm{Hz}$, $40.0\ \mathrm{ms}$/frame) and pure convolutional local receptive field $7 \to 16 \to 60 \to 320 \to 2360 \to \mathbf{4280}$ samples, or $4280 / 24000 = \mathbf{178.33\ \mathrm{ms}}$.

After the 8-layer $10.0\ \mathrm{s}$ causal sliding-window Transformer, the trailing $(4,2,1)$ conv doubles total stride to $S_{\mathrm{total}} = 960 \times 2 = \mathbf{1920}$ samples ($80.0\ \mathrm{ms}$/frame), yielding $24000 / 1920 = \mathbf{12.5\ \mathrm{Hz}}$. Relative to E00-06's $50\ \mathrm{Hz}$, $12.5\ \mathrm{Hz}$ cuts backbone sequence length $4\times$ and quadratic attention cost $16\times$ while holding the causal single-frame buffer at $80.0\ \mathrm{ms}$.

</details>

<a id="e00-08"></a>

#### E00-08: Hand-Checking 2 × 2 Causal Scaled Dot-Product Attention

Let single-head query and key matrices be $\mathbf{Q} = \mathbf{K} = \mathbf{I}_2$ ($d_k = 2$) and value matrix be $\mathbf{V} = \operatorname{diag}(10, 20)$. Apply strict upper-triangular causal masking via Eq. (0-12), then compute row-$0$ attention weights $w_{0,0}, w_{0,1}$, row-$0$'s leading output entry, and row-$1$'s full weight and output vectors.

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

Follow three strict steps: compute $\mathbf{Q}\mathbf{K}^\top / \sqrt{2}$, **add $-\infty$** to upper-triangular entry $(0, 1)$, and only then run row-wise Softmax. A classic mistake is filling the masked slot with `0`—since $e^0 = 1 \ne 0$, zero-masking leaks future token $1$ straight into step $0$.

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

Unmasked scaled scores equal $\mathbf{Q}\mathbf{K}^\top / \sqrt{2} = \operatorname{diag}(1/\sqrt{2}, 1/\sqrt{2})$. Causal masking sets future entry $(0, 1)$ to $-\infty$, forcing Softmax weights $w_{0,0} = \mathbf{1.0}$ and $w_{0,1} = \mathbf{0.0}$, so row $0$ outputs $[10.0, 0.0]$ with leading entry $\mathbf{10.0}$.

Row $1$ attends to both positions $0$ and $1$ with scaled scores $[0, 1/\sqrt{2}] \approx [0, 0.707107]$, yielding weights $[0.330238, 0.669762]$ and output $[3.302385, 13.395231]$. Setting masked scores to $0$ instead of $-\infty$ would leave $e^0 = 1$, leaking future token $1$'s values into step $0$ and breaking autoregression.

</details>

<a id="e00-09"></a>

#### E00-09: How Does Grouped-Query Attention Map Query Heads and Shrink KV Memory?

Consider Grouped-Query Attention (GQA) with $H_q = 4$ query heads and $H_{\mathrm{kv}} = 2$ key–value heads ($T = 3$, $d_h = 2$). All query and key entries equal $1.0$, KV group $0$ values are all $1.0$, and KV group $1$ values are all $5.0$. Find the causal outputs of query heads $0$ and $2$, then compute KV-cache VRAM (in binary $\mathrm{MiB}$) via Eq. (0-13) for $L = 32$, $H_{\mathrm{kv}} = 8$, $d_h = 128$, $S = 4096$, $B = 1$, and $b_{\mathrm{elem}} = 2$.

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

Compute group size $g = H_q / H_{\mathrm{kv}}$ and route query head $h$ to KV group $\lfloor h / g \rfloor$. When budgeting VRAM via Eq. (0-13), remember the leading factor of $2$ (for both K and V) and divide by binary $1024^2$ ($\mathrm{MiB}$), not decimal $10^6$.

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

Each KV head serves a group of $g = H_q / H_{\mathrm{kv}} = 2$ query heads. Query heads $0$ and $1$ read KV head $0$, so any convex combination of its constant-$1.0$ values outputs $\mathbf{1.0}$; query heads $2$ and $3$ read KV head $1$ and output $\mathbf{5.0}$.

By Eq. (0-13), KV-cache size equals $2 \times 32 \times 1 \times 8 \times 4096 \times 128 \times 2 = 536{,}870{,}912\ \mathrm{bytes}$, which divides by $2^{20}$ to exactly $\mathbf{512.0\ \mathrm{MiB}}$. Compared to standard multi-head attention ($H_{\mathrm{kv}} = 32$ requiring $2048\ \mathrm{MiB}$), $4:1$ grouping saves $75\%$ of long-context audio KV memory while scaling linearly with $S$.

</details>

<a id="e00-10"></a>

#### E00-10: Verifying 1D RoPE Shift Invariance and 3D TMRoPE Clock Alignment

Take $\mathbf{a} = [1.0, 2.0, -1.0, 0.5]^\top$ and $\mathbf{b} = [0.5, -1.5, 2.0, 1.0]^\top$ with rotation base $\theta_0 = 10000$. Using Eq. (0-14), compute the 1D RoPE rotated inner products at position pairs $(0, 3)$ and $(7, 10)$ and their absolute discrepancy. Then, using Eq. (0-15) for a $2.0\ \mathrm{s}$ audio–video stream ($25\ \mathrm{Hz}$ audio, $2\ \mathrm{fps}$ video, $40\ \mathrm{ms}$ clock tick), find the audio tick count and video tick sequence.

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

$d = 4$ splits into two 2D planes with angular speeds $\theta_0 = 10000^0 = 1.0$ and $\theta_1 = 10000^{-2/4} = 0.01$; since $3 - 0 = 10 - 7 = 3$, both pairs share the exact same relative angles $3\theta_j$. For video ticks, note that `np.round` uses IEEE round-to-even (`12.5 -> 12`, `37.5 -> 38`).

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

Both $(0, 3)$ and $(7, 10)$ share relative displacement $\Delta m = 3$, and orthogonality guarantees $\mathbf{R}_{m_1}^\top \mathbf{R}_{m_2} = \mathbf{R}_{m_2 - m_1}$. Evaluating both 2D rotation blocks (Anchor Calculation 0-2) gives an inner product of $\mathbf{1.388447}$ in both cases, with double-precision discrepancy $\mathbf{4.44 \times 10^{-16}}$ (script value $4.440892 \times 10^{-16}$).

On a shared $40\ \mathrm{ms}$ clock, $25\ \mathrm{Hz}$ audio steps by exactly $1$ tick per frame, yielding $\mathbf{50}$ consecutive ticks ($0, 1, \dots, 49$). Video at $2\ \mathrm{fps}$ steps by $500\ \mathrm{ms}$ ($12.5$ ticks), rounding timestamps $0, 0.5, 1.0, 1.5\ \mathrm{s}$ onto ticks $\mathbf{0, 12, 25, 38}$ so both modalities lock to wall-clock time despite a $12.5\times$ rate mismatch.

</details>

<a id="e00-11"></a>

#### E00-11: How Does Two-Stage RVQ Drive Residual Reconstruction Error to Zero?

Given two feature frames $\mathbf{z}^{(0)} = [1.2, -0.8]^\top$ and $\mathbf{z}^{(1)} = [-0.9, 1.1]^\top$ with stage-$1$ codebook $\mathcal{C}_1 = \{[1.0, -1.0]^\top, [-1.0, 1.0]^\top\}$ and stage-$2$ codebook $\mathcal{C}_2 = \{[0.2, 0.2]^\top, [0.1, 0.1]^\top\}$, run two-stage nearest-neighbor RVQ via Eq. (0-18). Report both frames' codebook index pairs and compare per-coordinate mean-squared error (MSE) after stage $1$ and stage $2$.

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

Stage $2$ searches on the **stage-$1$ leftover residual** $\mathbf{r}_1 = \mathbf{z} - \mathbf{e}_{1, k_1}$, never on the raw vector $\mathbf{z}$. When computing per-coordinate MSE across two 2D frames, divide the sum of squared errors by $2 \times 2 = 4$ total scalar coordinates.

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

At stage $1$, $\mathbf{z}^{(0)}$ is closest to $\mathbf{e}_{1,0} = [1.0, -1.0]^\top$ (index $0$), leaving residual $\mathbf{r}_1^{(0)} = [0.2, 0.2]^\top$; $\mathbf{z}^{(1)}$ is closest to $\mathbf{e}_{1,1} = [-1.0, 1.0]^\top$ (index $1$), leaving $\mathbf{r}_1^{(1)} = [0.1, 0.1]^\top$. Stage-$1$ per-coordinate MSE is $(0.2^2 + 0.2^2 + 0.1^2 + 0.1^2) / 4 = 0.025$.

At stage $2$, $\mathbf{r}_1^{(0)}$ matches index $0$ and $\mathbf{r}_1^{(1)}$ matches index $1$ identically, giving index pairs $\mathbf{(0, 0)}$ and $\mathbf{(1, 1)}$. Summing both stages reconstructs the original vectors exactly, driving final MSE to $\mathbf{0.0}$ and illustrating how early RVQ stages capture coarse structure while later stages absorb shrinking residuals.

</details>

<a id="e00-12"></a>

#### E00-12: Implicit FSQ Vocabulary Size and Collision-Free Mixed-Radix Coding

Using Eq. (0-19), compute the implicit vocabulary sizes of S3Tokenizer-style $[3]^8$ and official 8D NeuCodec $[4, 4, 4, 4, 4, 4, 4, 4]$ ($[4]^8$) Finite Scalar Quantization (FSQ), verify NeuCodec's $50\ \mathrm{Hz}$ bitrate and saturated boundary IDs for $[-5.0]^8$ and $[5.0]^8$, and compute the mixed-radix token IDs on the 3D toy grid $L = [3, 3, 3]$ for $[0.0, 0.0, 0.0]^\top$ and $[5.0, 5.0, 5.0]^\top$. (Spiral link: Chapter 3 Exercise `E03-09` revisits both FSQ configurations in a full codec comparison.)

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

Stick to Eq. (0-19)'s exact sequence: **scale $\tanh(z_j)$ by $h_j = (L_j - 1)/2$, shift by $+h_j$, and round last**. For even level counts like $L_j = 4$ ($h_j = 1.5$), rounding before shifting misaligns or collapses the even grid bins.

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

The implicit vocabulary is $|\mathcal{V}| = \prod_d L_d$. S3Tokenizer-style $[3]^8$ yields $3^8 = \mathbf{6561}$ codes, while official 8D NeuCodec $[4, 4, 4, 4, 4, 4, 4, 4]$ yields $4^8 = \mathbf{65{,}536}$ codes ($16\ \mathrm{bits/frame}$, giving $50 \times 16 = \mathbf{800.0\ \mathrm{bps}}$ at $50\ \mathrm{Hz}$).

On NeuCodec's $[4]^8$ lattice, each axis has half-width $h_j = 1.5$ and digits in $\{0, 1, 2, 3\}$: shifting by $+1.5$ before rounding maps $[-5.0]^8$ to all-$0$ digits and $[5.0]^8$ to all-$3$ digits, giving exact boundary indices `neucodec_boundary_ids: [0, 65535]`. For $L = [3, 3, 3]$, strides are $(9, 3, 1)$, so $[0.0, 0.0, 0.0]^\top$ maps to digits $(1, 1, 1)$ with ID $\mathbf{13}$ and $[5.0, 5.0, 5.0]^\top$ maps to $(2, 2, 2)$ with ID $\mathbf{26}$. FSQ eliminates dead-code EMA resets provided latent variance spans each bounded axis.

</details>

<a id="e00-13"></a>

#### E00-13: 3-Frame Exact CTC Forward Dynamic Programming vs. Complement Enumeration

Over alphabet $\{\varnothing, \mathrm{a}\}$ (indices $0$ and $1$) with target transcript $\mathbf{y} = (\mathrm{a})$, suppose three frames emit probabilities $[0.5, 0.5]$, $[0.4, 0.6]$, and $[0.7, 0.3]$. Compute marginal probability $P(\mathrm{a} \mid \mathbf{X})$ via both Eq. (0-21) log-space forward DP and complement path enumeration, verifying their exact discrepancy and resulting CTC loss.

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

The extended sequence $\mathbf{y}' = (\varnothing, \mathrm{a}, \varnothing)$ has $3$ states. The single most common bug is letting state $s = 3$ jump directly from $s = 1$—because $y'_3 = \varnothing$, a blank state can never skip a real character! For the complement check, subtract only $(\varnothing, \varnothing, \varnothing)$ and $(\mathrm{a}, \varnothing, \mathrm{a})$ from $1$.

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

With extended sequence $\mathbf{y}' = (\varnothing, \mathrm{a}, \varnothing)$, filling the forward DP lattice (Anchor Calculation 0-4) produces $\alpha_1 = (0.50, 0.50, 0.00)$, $\alpha_2 = (0.20, 0.60, 0.20)$, and $\alpha_3 = (0.14, 0.24, 0.56)$. Terminal summation yields $P(\mathrm{a} \mid \mathbf{X}) = \alpha_3(2) + \alpha_3(3) = 0.24 + 0.56 = \mathbf{0.8}$.

Among all $2^3 = 8$ paths, only two fail to collapse to `"a"`: $(\varnothing, \varnothing, \varnothing)$ with probability $0.5 \times 0.4 \times 0.7 = 0.14$ and $(\mathrm{a}, \varnothing, \mathrm{a})$ with probability $0.5 \times 0.4 \times 0.3 = 0.06$. Their complement gives $1.0 - 0.14 - 0.06 = \mathbf{0.8}$ with exact discrepancy $\mathbf{0.0}$ and loss $-\ln 0.8 \approx 0.223144\ \mathrm{nats}$. Skipping from $s = 1$ to blank state $s = 3$ is forbidden, otherwise the all-blank path leaks into the target sum.

</details>

<a id="e00-14"></a>

#### E00-14: Building a MusicGen Delay-Pattern Grid and Locating First-Audio Readiness

For an audio clip of $T = 4$ frames and $Q = 4$ RVQ codebooks, construct the Delay Pattern scheduling grid ($\Delta_q = q - 1$, $q = 1, \dots, 4$) from Eq. (0-22), using $-1$ for inactive padding slots. Find the total backbone steps, grid dimensions, startup slice at step $0$, and steady-state slice at step $3$.

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

At macro step $s$, codebook $q \in \{1, \dots, Q\}$ reads source frame $t = s - (q - 1)$, filling $-1$ whenever $t < 0$ or $t \ge T$. A common slip is writing $T + Q = 8$ total steps, forgetting that stage $1$ has zero shift so the overhead is strictly $Q - 1$.

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

Total macro steps equal $S = T + Q - 1 = 4 + 4 - 1 = 7$, forming a $\mathbf{7 \times 4}$ scheduling matrix where entry $(s, q)$ reads source frame $t = s - (q - 1)$ if $0 \le t < T$ and $-1$ otherwise.

At step $0$, source indices are $\mathbf{(0, -1, -1, -1)}$ as only the coarsest codebook starts. By step $3$, indices reach $\mathbf{(3, 2, 1, 0)}$—every codebook is active and frame $0$ holds all four codebooks for the first time, letting a causal vocoder emit the first audio packet. Full staircase delay restores intra-frame conditioning in $Q - 1$ extra steps, at a streaming wait of $(Q - 1)/f_r$ (reaching $560\ \mathrm{ms}$ at $12.5\ \mathrm{Hz}$ with $Q = 8$).

</details>

<a id="e00-15"></a>

#### E00-15: Verifying 1D OT-CFM Euler Exactness and CFG Extrapolation Boundaries

Take a 1D Optimal-Transport Conditional Flow Matching path from noise $x_0 = -1.0$ to target $x_1 = 3.0$ with constant velocity $u = x_1 - x_0 = 4.0$. Integrate $N = 4$ forward Euler steps ($\Delta\tau = 0.25$) via Eq. (0-25) and check the endpoint error; then evaluate Eq. (0-26) Classifier-Free Guidance velocity for $v_c = 2.0$ and $v_u = 0.5$ at scales $w_{\mathrm{cfg}} = 1.0$ and $w_{\mathrm{cfg}} = 3.0$.

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

Add $\Delta\tau \cdot u$ at each Euler step, and verify Eq. (0-26)'s CFG form $\tilde{v} = v_u + w_{\mathrm{cfg}}(v_c - v_u)$. A frequent cross-codebase slip is using $v_c + \alpha_{\mathrm{cfg}}(v_c - v_u)$ with $w_{\mathrm{cfg}}$ plugged into $\alpha_{\mathrm{cfg}}$, adding one unwanted extra $(v_c - v_u)$.

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

Each Euler step adds $\Delta\tau \cdot u = 0.25 \times 4.0 = 1.0$, stepping along $-1.0 \to 0.0 \to 1.0 \to 2.0 \to \mathbf{3.0}$ and reaching $x_1 = 3.0$ with zero discretization error because all second and higher trajectory derivatives vanish along a straight line.

Evaluating $\tilde{v} = v_u + w_{\mathrm{cfg}}(v_c - v_u)$ yields $\mathbf{2.0}$ at $w_{\mathrm{cfg}} = 1.0$ (recovering unguided conditional velocity $v_c$ identically) and $\mathbf{5.0}$ at $w_{\mathrm{cfg}} = 3.0$. Boundary note: real marginal audio flows retain slight curvature, and pushing $w_{\mathrm{cfg}}$ too high overshoots the Mel spectrogram support (Anchor Calculation 0-5 Part 2), causing metallic vocoder ringing.

</details>

<a id="e00-16"></a>

#### E00-16: End-to-End Gate 2 Capstone (Log-Mel → Delay Grid → Causal KV Memory)

Feed E00-04's $16\ \mathrm{kHz}$, $1680$-sample signal into a $16$-band HTK Log-Mel front end ($N_{\mathrm{fft}} = 400$, $H = 160$), schedule the resulting frames with a $Q = 4$ Delay Pattern, and pass the delayed sequence length $S$ into a lightweight causal decoder ($L = 12$, $H_{\mathrm{kv}} = 4$, $d_h = 64$, $B = 1$, $b_{\mathrm{elem}} = 2$). Compute the Log-Mel frame count $T$, delayed step count $S$, and exact KV-cache memory in bytes.

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

Chain three tools from across this chapter: first compute unpadded frames $T = 1 + (N - N_{\mathrm{fft}})/H$ (16 Mel bands do not alter time length), then expand to $S = T + Q - 1$, and finally substitute $S$—not $T$—into Eq. (0-13) with the factor of $2$ for K and V.

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

First, windowing $1680$ samples with $N_{\mathrm{fft}} = 400$ and hop $H = 160$ yields $T = 1 + (1680 - 400) / 160 = \mathbf{9}$ Log-Mel frames (choosing $16$ Mel bands affects feature width, not temporal count).

Second, applying a $Q = 4$ staircase delay pattern (Eq. (0-22)) expands the sequence to $S = T + Q - 1 = 9 + 4 - 1 = \mathbf{12}$ macro steps. Third, substituting $S = 12$ into Eq. (0-13) yields exact KV-cache memory:

$$
M_{\mathrm{KV}} = 2 \times 12 \times 1 \times 4 \times 12 \times 64 \times 2 = \mathbf{147{,}456\ \mathrm{bytes}} \quad (\text{exactly } 144.0\ \mathrm{KiB}).
$$

This end-to-end chain links acoustic hop size, multi-codebook scheduling, and GQA cache sizing into a single closed-form budget—allowing engineers to compute memory and first-packet latency bounds before launching a single training run.

</details>

---

To turn these quantization and Mel-spectrogram derivations into hands-on auditory intuition, open the zero-install [Browser Lab 1 (Mel & RVQ Quantization)](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en), or continue to [Chapter 1](01_problem-definition.md) to examine the six architectural paradigms linking raw waveforms to omni-modal intelligence.
