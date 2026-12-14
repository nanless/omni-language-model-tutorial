# Chapter 0: Math, Signal & Deep Learning Foundations

🌐 [简体中文](../chapters/00_math-foundations.md) ｜ **English**

What slows newcomers down in speech, general-audio, and omni-modal language models is rarely the block diagram itself—it is the constant context-switching across acoustic signal processing, information theory, and sequence deep learning notation. This chapter distills the **minimal signal and attention bedrock truly required to read Chapters 1–2 and every engineering budget in the book**, organized in a strictly linear, zero-forward-dependency sequence across two foundational gates: **Gate 1A (real sampling, quantization SQNR, decibels, and discrete probability) → Gate 1B (time–frequency analysis, 1D causal convolution receptive fields, minimal scaled dot-product attention, and 1D rotary positional embeddings)**.

Rather than front-loading specialized paradigm derivations before you meet the models that motivate them, downstream mathematical tools—discrete vector quantization (`VQ/RVQ/FSQ`), 3D cross-modal clocks (`TMRoPE`) and `GQA` dual-stream KV memory, Connectionist Temporal Classification (`CTC`) and multi-stream delay grids, and Optimal-Transport Conditional Flow Matching (`OT-CFM`) with `CFG`—are derived **just in time, once and completely** in Chapters 3–6 (indexed in [§0.3.1](#sec-0-3-1)). Advanced proofs for audio RL, discrete diffusion, spatial spherical harmonics, queueing tail latency, and Hessian quantization live on demand in Appendix C ([Chapter 22](22_appendix-advanced-math.md), Gate 3). Finishing `§0.1–§0.2` unlocks Chapter 1 immediately.

> **Scope & Reproducibility Note**: This chapter provides 2 pencil-and-paper **Anchor Calculations** (`Anchor Calculation 0-1` and `0-2`), 8 quantitative and conceptual figures, 4 fixed-gain synthetic audition WAV clips, and 8 zero-GPU exercises (`E00-01` through `E00-08`). All calculations and exercises are deterministically reproduced by [`math_foundations.py`](../codes/chapters/ch00/core/math_foundations.py) and [`chapter00_exercises.py`](../codes/chapters/ch00/chapter00_exercises.py); audition WAVs are generated and checked (`--check`) by [`generate_ch00_audio.py`](../codes/chapters/ch00/examples/generate_ch00_audio.py).

> **Book-Wide Formula Quick-Reading Box (Three Conventions for Your First Pass)**
>
> - **Typeface encodes rank**: Italic letters ($x, f_s, \tau$) denote real scalars; bold lowercase ($\mathbf{z}, \mathbf{q}$) denote column vectors; bold uppercase ($\mathbf{X}, \mathbf{W}$) denote matrices; upright $\mathrm{j} = \sqrt{-1}$ denotes the imaginary unit and never collides with indices $i, j$.
> - **Four time indices keep domains distinct**: $n$ indexes raw waveform samples (e.g., $16{,}000\ \mathrm{Hz}$); $\ell$ indexes STFT analysis frames (e.g., $100\ \mathrm{Hz}$), while network layer depth always uses $l \in \{1, \dots, L_{\mathrm{lyr}}\}$; $t$ indexes discrete language-model token steps (e.g., $12.5\ \mathrm{Hz}$); $\tau \in [0, 1]$ is reserved for continuous flow-matching time.
> - **Decimal bitrates vs. binary memory**: Communication bitrates use decimal `bps / kbps` (base $1{,}000$), whereas VRAM/RAM capacities use binary `KiB / MiB / GiB` (base $1{,}024$). Consult [Appendix A](20_appendix-symbols-math.md) for the full notation reference.

### Gate Progression & On-Demand Mathematical Roadmap

| Gate & Role | Canonical Home | Core Math & Signal Tools | Unlocks Directly |
|---|---|---|---|
| **Gate 1A** (Zero-Barrier Bedrock) | This chapter [§0.1](#sec-0-1) | Sampling theorem & aliasing, uniform PCM SQNR, bitrate arithmetic, decibels, dot product & cosine, stable Softmax, cross-entropy & KL | Chapter 1 rate mismatch, book-wide latency/cost & metric ledgers |
| **Gate 1B** (Time–Frequency & Sequence Base) | This chapter [§0.2](#sec-0-2) | Complex phasors & STFT, Hann NOLA/COLA reconstruction, triangular Mel aggregation, 1D causal conv receptive fields, scaled dot-product attention & 1D RoPE | Chapter 2 front-ends, Ch. 3–4 convolutional & attention foundations |
| **Gates 2a / 2b** (Just-in-Time Core Derivations) | Chapters 3–6 home sections (see [§0.3.1](#sec-0-3-1)) | VQ-VAE / STE / RVQ / FSQ (Ch. 3), Delay Pattern / 3D TMRoPE / GQA KV ledger (Ch. 4), CTC dynamic programming (Ch. 5), OT-CFM & CFG (Ch. 6) | Chapters 3–14 core modeling, training & real-time engineering spine |
| **Gate 3** (On-Demand Advanced Proofs) | [Appendix C](22_appendix-advanced-math.md) | Sequence RL variance bounds, absorbing discrete diffusion ELBO, InfoNCE/FAD, FOA spherical harmonics, Kingman queueing, Hessian bit allocation | Extension chapters & advanced starred sections (skippable on first pass) |

### Dual-Background Self-Check & Skip Table (DSP vs. Pure-Text LLM)

| Reader Background | Sections to Skim | Sections to Study Closely | Three-Second Self-Check Before Skipping |
|---|---|---|---|
| **Beginners** | None (read sequentially) | All of §0.1–§0.3 | Run `E00-01`–`E00-08` and check both anchor calculations |
| **Speech & DSP Engineers** | §0.1.1–§0.1.2, §0.2.1 | §0.1.3–§0.1.4, §0.2.3–§0.2.5 | Explain the dB-averaging trap, Softmax shift invariance & causal attention masks |
| **Pure-Text LLM Engineers** | §0.1.3–§0.1.4, §0.2.4 | §0.1.1–§0.1.2, §0.2.1–§0.2.3, §0.2.5 | Contrast NOLA vs. COLA reconstruction and recur multi-layer strided conv receptive fields |
| **Architects & Product Leaders** | Derivations in §0.2 | All of §0.1, §0.2.4 quadratic attention scaling, §0.3.1 index | Compute bitrate and sequence-length ratios between $16\ \mathrm{kHz}$ PCM and $12.5\ \mathrm{Hz}$ tokens |

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures | Experiments / Exercises |
|---|---|---|---|
| Sampling Aliasing, Uniform PCM SQNR & Decibels ([§0.1](#sec-0-1)) | Eq. (0-1)–Eq. (0-3) | Fig. 88, Fig. 1 | [`E00-01`](#e00-01) |
| Dot Product, Stable Softmax, Cross-Entropy & Asymmetric KL ([§0.1](#sec-0-1)) | Eq. (0-4)–Eq. (0-6) | — | [`E00-02`](#e00-02), [`E00-03`](#e00-03) |
| STFT, Hann NOLA/COLA Inversion & Log-Mel Projection ([§0.2](#sec-0-2)) | Eq. (0-7)–Eq. (0-9) | Fig. 89, Fig. 2 | [`E00-04`](#e00-04), [`E00-05`](#e00-05) |
| 1D Causal Conv Receptive Field, Attention & 1D RoPE ([§0.2](#sec-0-2)) | Eq. (0-10)–Eq. (0-12) | Fig. 145, Fig. 3, Fig. 90, Fig. 4 | [`E00-06`](#e00-06)–[`E00-08`](#e00-08) |

---

<a name="sec-0-1"></a>

## 0.1 Gate 1A: Sampling Theory, Quantization SNR, Decibels & Information Theory

This section uses only real algebra, single-variable calculus, and discrete probability—zero complex numbers and zero backpropagation. Completing it unlocks [Chapter 1](01_problem-definition.md). Begin with Figure 88 to see how the four gates connect across the curriculum.

![Figure 88: Four-gate mathematical progression and chapter dependency roadmap](../figures_en/fig88_concept_gate_roadmap.png)

Read Figure 88 from left to right across three tiers: **Gate 1A → 1B** on the left builds this chapter's compact signal and attention bedrock; **Gate 2a → 2b** in the center introduces discrete quantization, multi-stream delay grids, CTC, and flow matching right where Chapters 3–6 first deploy them; the dashed purple **Gate 3** column on the right points to [Appendix C](22_appendix-advanced-math.md) on demand.

<a name="sec-0-1-1"></a>

### 0.1.1 Sampling Theorem and Nyquist Aliasing Fold-Back

Continuous acoustic pressure at a microphone is a real waveform $x_{\mathrm{c}}(t_{\mathrm{c}})$. Speech and music distribute perceptual cues unevenly across frequency bands:

| Acoustic Band | Typical Frequency Span | Perceptual Information Carried | Standard Engineering Sample Rate ($f_s$) |
|---|---|---|---|
| **Fundamental Pitch ($f_0$)** | $85\text{–}300\ \mathrm{Hz}$ | Speaker gender, intonation contour & lexical tone | Preserved even at $8\ \mathrm{kHz}$ telephony |
| **Vowel Formants ($F_1\text{–}F_3$)** | $300\text{–}3400\ \mathrm{Hz}$ | Core `/a/ /i/ /u/ /e/` vowel intelligibility | Barely intelligible at $8\ \mathrm{kHz}$ |
| **Unvoiced Fricatives & Aspiration** | $4000\text{–}8000\ \mathrm{Hz}$ | Crispness of `s / sh / f` sibilants & naturalness | **$16\ \mathrm{kHz}$ Speech AI Standard** ($8\ \mathrm{kHz}$ ceiling) |
| **Overtones & Musical Air** | $8000\text{–}20000\ \mathrm{Hz}$ | Instrument harmonics & studio presence | **$24 / 48\ \mathrm{kHz}$ Codec & Music Standard** |

Digital hardware records discrete samples $x[n] = x_{\mathrm{c}}(n / f_s)$ spaced by $T_s = 1 / f_s$ ($n \in \mathbb{Z}$, sample rate $f_s$ in $\mathrm{Hz}$). Sampling too coarsely makes a high-frequency sinusoid pass through the exact same sample values as a much lower-frequency sinusoid—irreversible **spectral aliasing**. For any real cosine at frequency $f > 0$, integer $k \in \mathbb{Z}$, and shifted frequency $f' = k f_s \pm f$, $2\pi$-periodicity and even symmetry give at $t_{\mathrm{c}} = n / f_s$:

$$x'[n] = \cos\!\left(2\pi(k f_s \pm f)\frac{n}{f_s}\right) = \cos\!\left(2\pi k n \pm \frac{2\pi f n}{f_s}\right) = \cos\!\left(\frac{2\pi f n}{f_s}\right) = x[n].$$

Every component above the **Nyquist frequency** $f_{\mathrm{Nyq}} = f_s / 2$ therefore folds back into $[0, f_s / 2]$:

$$\begin{aligned}
f_{\max} &< \frac{f_s}{2} \quad \text{(Nyquist sampling condition)},\\
f_{\mathrm{alias}}(f, f_s) &= \bigl\lvert f - k f_s \bigr\rvert,\qquad k = \operatorname{round}\!\left(\frac{f}{f_s}\right) \in \mathbb{Z}.
\end{aligned}\tag{0-1}$$

For $0 \le f < f_s/2$, $k=0$ and $f_{\mathrm{alias}} = f$. At $f=f_s/2$, either tie-breaking convention yields the original frequency, but arbitrary phase cannot be recovered. A zero-phase sine gives $\sin(\pi n)=0$ at every sample while a cosine gives $(-1)^n$. At $f=f_s$, $k=1$ and all samples are constant.

Geometrically, $k = \operatorname{round}(f/f_s)$ picks the nearest integer multiple $k f_s$ so $\lvert f - k f_s\rvert \le f_s/2$ folds into baseband, inverting phase on even Nyquist zones (e.g., Zone 2 $[f_s/2, f_s]$) and preserving it on odd zones (Zones 1, 3, ...). Matching Figure 1(a), sampling a $6.5\ \mathrm{kHz}$ sine at $f_s = 8\ \mathrm{kHz}$ ($f_{\mathrm{Nyq}} = 4\ \mathrm{kHz}$) gives $k = 1$ and $f_{\mathrm{alias}} = \lvert 6.5 - 8.0\rvert = \mathbf{1.5\ \mathrm{kHz}}$.

By odd symmetry, $\sin(2\pi\cdot 6.5\,n/8) = \sin(2\pi n - 3\pi n/8) = -\sin(3\pi n/8)$, evaluating at $n=0,1,2,3$ to $0, -0.9239, -0.7071, +0.3827$—sample-for-sample identical to an inverted $1.5\ \mathrm{kHz}$ sine. **Failure boundary**: any nonzero energy above $f_s'/2$ before decimation permanently overlaps baseband energy and cannot be removed by post-hoc filtering (`ch00_alias_folded_4k.wav`), so anti-aliasing low-pass filtering must precede sampling or decimation.

![Figure 1: Nyquist undersampling time-domain aliasing fold-back and uniform PCM bit-depth SQNR scaling](../figures_en/fig01_ch00_sampling_aliasing.png)

Check three visual takeaways in Figure 1: (1) in panel (a), dark-green sample dots lie simultaneously on the $6.5\ \mathrm{kHz}$ solid blue wave and the $1.5\ \mathrm{kHz}$ dashed rust alias; (2) in panel (b), measured uniform PCM SQNR climbs $+6.02\ \mathrm{dB}$ per bit along the $6.02 B_{\mathrm{bit}} + 1.76\ \mathrm{dB}$ line; (3) the leftmost $B_{\mathrm{bit}}=4$ square dips slightly below the line where the uniform uncorrelated error model begins to break down.

<a name="sec-0-1-2"></a>

### 0.1.2 Uniform PCM Quantization SNR, Bitrate Arithmetic & Decibel Scale

Pulse-Code Modulation (PCM) rounds continuous amplitudes in $[-A_{\max}, +A_{\max}]$ onto $2^{B_{\mathrm{bit}}}$ uniform levels spaced by $\Delta_{\mathrm{pcm}} = 2 A_{\max} / 2^{B_{\mathrm{bit}}}$. Under unclipped high-resolution quantization, rounding error $e \sim \mathcal{U}[-\Delta_{\mathrm{pcm}}/2, +\Delta_{\mathrm{pcm}}/2]$ has noise power $\sigma_e^2 = \int_{-\Delta_{\mathrm{pcm}}/2}^{+\Delta_{\mathrm{pcm}}/2} \frac{e^2}{\Delta_{\mathrm{pcm}}}\,\mathrm{d}e = \frac{1}{\Delta_{\mathrm{pcm}}}\bigl[\frac{e^3}{3}\bigr]_{-\Delta_{\mathrm{pcm}}/2}^{+\Delta_{\mathrm{pcm}}/2} = \frac{\Delta_{\mathrm{pcm}}^2}{12} = \frac{A_{\max}^2}{3\cdot 2^{2B_{\mathrm{bit}}}}$.

Dividing a full-scale sine wave's average power $P_s = A_{\max}^2 / 2$ by $\sigma_e^2$ cancels $A_{\max}^2$ and yields the **Signal-to-Quantization-Noise Ratio (SQNR)**:

$$\begin{aligned}
\mathrm{SQNR}_{\mathrm{lin}} &= \frac{P_s}{\sigma_e^2} = \frac{A_{\max}^2 / 2}{\Delta_{\mathrm{pcm}}^2 / 12} = \frac{A_{\max}^2 / 2}{A_{\max}^2 / (3\cdot 2^{2B_{\mathrm{bit}}})} = \frac{3}{2}\cdot 2^{2B_{\mathrm{bit}}},\\
\mathrm{SQNR}_{\mathrm{dB}} &= 10\log_{10}\!\left(\frac{3}{2}\right) + 20 B_{\mathrm{bit}}\log_{10} 2 \approx 6.0206\,B_{\mathrm{bit}} + 1.7609\ \mathrm{dB}.
\end{aligned}\tag{0-2}$$

Each extra bit halves step size, quarters noise variance, and adds $+6.02\ \mathrm{dB}$ ($49.93\ \mathrm{dB}$ at $8$-bit; $98.09\ \mathrm{dB}$ at $16$-bit). For speech with crest factor $\mathrm{CF}_{\mathrm{dB}} = 20\log_{10}(A_{\max}/x_{\mathrm{rms}})$ (typically $10\text{–}15\ \mathrm{dB}$), substituting $P_s = x_{\mathrm{rms}}^2 = A_{\max}^2 10^{-\mathrm{CF}_{\mathrm{dB}}/10}$ gives $6.0206\,B_{\mathrm{bit}} + 10\log_{10}(3) - \mathrm{CF}_{\mathrm{dB}} \approx 6.0206\,B_{\mathrm{bit}} + 4.7712 - \mathrm{CF}_{\mathrm{dB}}$, recovering $4.7712 - 3.0103 = 1.7609\ \mathrm{dB}$ for a full-scale sine.

**Failure boundary**: When $B_{\mathrm{bit}} \le 4$, weak signals span only a few steps, or peaks clip beyond $\pm A_{\max}$, the uniform white-noise error model breaks down into signal-correlated harmonic buzz (see Fig. 1b at $B_{\mathrm{bit}}=4$ and `ch00_pcm_4bit_quant.wav`).

We can now state side by side the decimal communication bitrate of $C$-channel raw PCM versus a discrete neural codec ($f_r$ frames/s, $Q$ codebooks of vocabulary $V_q$), together with the **decibel ($\mathrm{dB}$) conversion law** for power vs. equal-impedance amplitude ($P \propto \lvert A\rvert^2$):

$$\begin{aligned}
R_{\mathrm{PCM}} &= f_s \cdot B_{\mathrm{bit}} \cdot C\ \mathrm{bps}, \qquad R_{\mathrm{tok}} = f_r \sum_{q=1}^{Q}\log_2 V_q\ \mathrm{bps},\\
G_{\mathrm{dB}} &= 10\log_{10}\!\left(\frac{P_2}{P_1}\right) = 20\log_{10}\!\left(\frac{\lvert A_2\rvert}{\lvert A_1\rvert}\right).
\end{aligned}\tag{0-3}$$

| Audio Representation | Rate & Bit-Depth / Codebook Spec | Exact Decimal Bitrate | Compression vs. 16 kHz PCM |
|---|---|---:|---:|
| **16 kHz Speech AI Standard PCM** | $16000\ \mathrm{Hz},\ 16\text{-bit}$ mono | $256.00\ \mathrm{kbps}$ | $1.0\times$ (baseline) |
| **24 kHz Neural Codec Input PCM** | $24000\ \mathrm{Hz},\ 16\text{-bit}$ mono | $384.00\ \mathrm{kbps}$ | $0.67\times$ |
| **Mimi Real-Time 8-Codebook (Ch. 3)** | $12.5\ \mathrm{Hz},\ Q=8,\ V_q=2048$ ($11\ \mathrm{bit}$) | **$1.10\ \mathrm{kbps}$** | **$232.7\times$** |
| **GLM-4-Voice Single-Stream (Ch. 3)** | $12.5\ \mathrm{Hz},\ Q=1,\ V_1=16384$ ($14\ \mathrm{bit}$) | **$0.175\ \mathrm{kbps}$** | **$1462.9\times$** |

Beware the **multi-frame decibel averaging trap**: because $\log_{10}$ is strictly concave, Jensen's inequality guarantees that averaging dB values directly always underestimates true mean power. Across a $0\ \mathrm{dB}$ frame ($P_1=1$) and a $20\ \mathrm{dB}$ frame ($P_2=100$), true mean power is $10\log_{10}(50.5) = \mathbf{17.03\ \mathrm{dB}}$, whereas naive dB averaging reports $10.0\ \mathrm{dB}$ (over $7\ \mathrm{dB}$ low). Always **average linear power first and convert to dB at the final step**.

**Four Deterministic Audition Clips for Chapter 0 (Lower Playback Volume First)**

| Audition WAV File | Signal Setup & Physical Phenomenon | Duration & Listening Focus |
|---|---|---|
| [`ch00_alias_clean_16k.wav`](../codes/chapters/ch00/audio/ch00_alias_clean_16k.wav) | Aliasing · $16\ \mathrm{kHz}$ clean upward chirp | `0.80 s`: pitch rises smoothly and monotonically |
| [`ch00_alias_folded_4k.wav`](../codes/chapters/ch00/audio/ch00_alias_folded_4k.wav) | Aliasing · unfiltered $4\times$ decimation to $4\ \mathrm{kHz}$ | `0.80 s`: pitch bends downward past $2\ \mathrm{kHz}$ then bounces up |
| [`ch00_pcm_16bit.wav`](../codes/chapters/ch00/audio/ch00_pcm_16bit.wav) | Quantization · $16$-bit uniform PCM (measured SQNR `90.78 dB`) | `0.80 s`: silent noise floor, smooth triad chord |
| [`ch00_pcm_4bit_quant.wav`](../codes/chapters/ch00/audio/ch00_pcm_4bit_quant.wav) | Quantization · $4$-bit 16-level PCM (measured SQNR `18.36 dB`) | `0.80 s`: gritty quantization hiss and correlated harmonic buzz |

<a name="sec-0-1-3"></a>

### 0.1.3 Real Dot Products, Cosine Similarity & Numerically Stable Softmax

Encoders and language models represent every acoustic frame or token as a vector $\mathbf{a}, \mathbf{b} \in \mathbb{R}^d$. For two nonzero vectors, **cosine similarity** measures directional alignment independently of their lengths:

$$\langle \mathbf{a}, \mathbf{b}\rangle = \mathbf{a}^\top \mathbf{b} = \sum_{i=1}^{d} a_i b_i, \qquad \cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a}^\top \mathbf{b}}{\lVert\mathbf{a}\rVert_2\,\lVert\mathbf{b}\rVert_2} \in [-1, 1], \qquad \lVert\mathbf{a}\rVert_2 = \sqrt{\sum_{i=1}^{d} a_i^2}.\tag{0-4}$$

An output head maps unnormalized logits $\mathbf{z} \in \mathbb{R}^V$ at temperature $T_{\mathrm{temp}} > 0$ (distinct from sequence length $T$) onto the probability simplex via **Softmax**. In `float16` (max finite value $65504$, so $\exp(12) \approx 162755$ already overflows to `inf`), naive exponentiation produces `inf / inf = NaN`. Multiplying numerator and denominator by $\exp(-m / T_{\mathrm{temp}})$ with $m = \max_k z_k$ gives the exact, overflow-proof **shift-invariant Softmax** and **LogSumExp**:

$$\begin{aligned}
p_i &= \operatorname{softmax}_i(\mathbf{z}; T_{\mathrm{temp}}) = \frac{\exp\!\bigl((z_i - m)/T_{\mathrm{temp}}\bigr)}{\sum_{j=1}^{V}\exp\!\bigl((z_j - m)/T_{\mathrm{temp}}\bigr)}, \qquad m = \max_{1 \le k \le V} z_k,\\
\operatorname{LSE}(\mathbf{z}; T_{\mathrm{temp}}) &= m + T_{\mathrm{temp}}\ln\sum_{j=1}^{V}\exp\!\bigl((z_j - m)/T_{\mathrm{temp}}\bigr).
\end{aligned}\tag{0-5}$$

For finite scores, subtracting the maximum bounds each exponential by 1 and leaves at least one term equal to 1. If $r$ entries share the maximum, each gets probability $1/r$ as $T_{\mathrm{temp}}\to0^+$. For example, $[2,2,1]$ tends to $[0.5,0.5,0]$. Only a unique maximum yields a one-hot limit. At infinite temperature the distribution becomes uniform.

Small terms can still round to zero. Even when all terms equal 1, adding 70,000 of them in `float16` exceeds 65,504. Using `np.sum(terms, dtype=np.float32)` gives 70,000.

<a name="sec-0-1-4"></a>

### 0.1.4 Entropy, Cross-Entropy, KL Divergence, Perplexity & Anchor Calculation 0-1

For ground-truth distribution $\mathbf{p}$ and model prediction $\mathbf{q}$ (natural logs measure information in $\mathrm{nats}$, where $1\ \mathrm{nat} = \log_2 e \approx 1.4427\ \mathrm{bits}$), **Shannon entropy** $H(\mathbf{p})$, **cross-entropy** $H(\mathbf{p}, \mathbf{q})$, **KL divergence** $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q})$, and **perplexity** are:

$$\begin{aligned}
H(\mathbf{p}) &= -\sum_{i=1}^{V} p_i \ln p_i, \qquad H(\mathbf{p}, \mathbf{q}) = -\sum_{i=1}^{V} p_i \ln q_i = H(\mathbf{p}) + D_{\mathrm{KL}}(\mathbf{p}\parallel \mathbf{q}),\\
D_{\mathrm{KL}}(\mathbf{p}\parallel \mathbf{q}) &= \sum_{i=1}^{V} p_i \ln\!\left(\frac{p_i}{q_i}\right) \ge 0, \qquad \mathrm{PPL} = \exp\!\bigl(\mathcal{L}_{\mathrm{CE}}\bigr).
\end{aligned}\tag{0-6}$$

Non-negativity $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q}) \ge 0$ follows in one line from Gibbs' inequality via $\ln u \le u - 1$: $-D_{\mathrm{KL}} = \sum_{i:p_i>0} p_i\ln(q_i/p_i) \le \sum_i q_i - \sum_i p_i = 0$, with equality iff $\mathbf{p}=\mathbf{q}$. For a one-hot target $y \in \{0, \dots, V-1\}$, substituting Eq. (0-5) yields the underflow-free cross-entropy $\mathcal{L}_{\mathrm{CE}}(\mathbf{z}, y) = -\ln\frac{e^{z_y-m}}{\sum_j e^{z_j-m}} = (m + \ln Z) - z_y = \operatorname{LSE}(\mathbf{z}; 1) - z_y$.

Note **KL asymmetry**: forward $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q})$ is *mean-seeking* (diverging to $+\infty$ if $q_i \to 0$ wherever $p_i > 0$), whereas reverse $D_{\mathrm{KL}}(\mathbf{q}\parallel\mathbf{p})$ used in policy distillation and RL regularization is *mode-seeking*, allowing $\mathbf{q}$ to lock onto a single high-probability mode.

> **Anchor Calculation 0-1: 3-Class Stable Softmax, Cross-Entropy & Perplexity ($T_{\mathrm{temp}}=1$)**
>
> Given vocabulary $V = 3$, logits $\mathbf{z} = [2.0, 1.0, 0.0]^\top$, and target class $y = 0$ ($z_0 = 2.0$):
>
> 1. **Shift stabilization**: $m = 2.0$ gives $\mathbf{z} - m = [0.0, -1.0, -2.0]^\top$; adding $+1000$ to $\mathbf{z}$ leaves this shifted vector unchanged.
> 2. **Partition sum & probabilities**: $e^0 = 1.000000$, $e^{-1} \approx 0.367879$, $e^{-2} \approx 0.135335$, sum $Z = 1.503215$, giving $\mathbf{q} \approx [\mathbf{0.665241},\ 0.244728,\ 0.090031]^\top$.
> 3. **Cross-entropy & perplexity**: $\mathcal{L}_{\mathrm{CE}} = (m + \ln Z) - z_0 = (2.0 + \ln 1.503215) - 2.0 = \mathbf{0.407606\ \mathrm{nats}}$ ($0.588051\ \mathrm{bits}$) and $\mathrm{PPL} = e^{0.407606} = \mathbf{1.503215}$ (effective branching factor between $1$ and $3$).

<a name="sec-0-2"></a>

## 0.2 Gate 1B: Time–Frequency Analysis, Causal Conv Receptive Fields, Attention & 1D RoPE

Speech formants evolve every few milliseconds—global Fourier transforms lose *when* a phoneme occurred, while purely local convolutions cannot link words seconds apart. Gate 1B establishes the four building blocks bridging waveforms to sequence backbones: STFT and WOLA reconstruction, Mel filterbank aggregation, 1D causal strided/dilated convolution receptive fields, and scaled dot-product attention with 1D RoPE.

<a name="sec-0-2-1"></a>

### 0.2.1 Complex Phasors, DFT, STFT & Hann NOLA/COLA Reconstruction

By Euler's formula $e^{\mathrm{j}\theta} = \cos\theta + \mathrm{j}\sin\theta$ ($\mathrm{j}^2 = -1$), unit-circle phasors track both **magnitude** and **phase**. Multiplying $x[n]$ by an $N_{\mathrm{win}}$-sample window $w[m]$ advancing by **hop size** $H$ samples per frame $\ell$ and taking an $N_{\mathrm{fft}}$-point DFT defines the **Short-Time Fourier Transform (STFT)**:

$$\begin{aligned}
X[k, \ell] &= \sum_{m=0}^{N_{\mathrm{win}}-1} x[\ell H + m]\,w[m]\,e^{-\mathrm{j}2\pi k m / N_{\mathrm{fft}}}, \qquad k \in \left\{0, \dots, \frac{N_{\mathrm{fft}}}{2}\right\},\\
\lvert X[k, \ell]\rvert &= \sqrt{(\operatorname{Re} X[k,\ell])^2 + (\operatorname{Im} X[k,\ell])^2}, \qquad \angle X[k, \ell] = \operatorname{atan2}\!\bigl(\operatorname{Im} X[k,\ell],\ \operatorname{Re} X[k,\ell]\bigr).
\end{aligned}\tag{0-7}$$

Checking Eq. (0-7) on a 4-point rectangular-window signal $x=[1,0,-1,0]$ gives $X[1] = 1 - (-1) = 2 = X^*[3]$ (magnitude $2$, phase $0$), illustrating conjugate symmetry $X[N_{\mathrm{fft}}-k, \ell] = X^*[k, \ell]$ so `rfft` stores only $N_{\mathrm{fft}}/2 + 1$ non-negative bins. Time resolution $\Delta t = N_{\mathrm{win}}/f_s$ and bin spacing $\Delta f = f_s/N_{\mathrm{fft}}$ obey the **Gabor time–frequency uncertainty trade-off** (Figure 89).

![Figure 89: Gabor time-frequency uncertainty across short, standard, and long windows motivating multi-resolution STFT losses](../figures_en/fig89_concept_stft_uncertainty.png)

In Figure 89, a `5 ms` window pinpoints plosive bursts at poor frequency resolution; the speech-AI default `25 ms / 10 ms` ($N_{\mathrm{win}}=400, H=160$ at $16\ \mathrm{kHz}$, yielding $100\ \mathrm{Hz}$ frames) balances consonant transients with formant envelopes; a `64 ms` window resolves fine harmonics while blurring onset timing—motivating **multi-resolution STFT losses** in Chapters 3 and 6.

Take the **periodic (DFT-even) Hann window** as an example, using the same real window $w$ for analysis and synthesis. Restore conjugate bins of the unmodified spectrum and invert each frame to obtain $\tilde{x}_\ell[m]=x[\ell H+m]w[m]$. Applying the window again and adding overlapping frames weights each sample by the sum of squared windows $W_2[n]$. **Weighted Overlap-Add (WOLA)** normalizes by this sum.

$$\begin{aligned}
w_{\mathrm{Hann}}[m] &= 0.5 - 0.5\cos\!\left(\frac{2\pi m}{N_{\mathrm{win}}}\right), \qquad m \in \{0, \dots, N_{\mathrm{win}}-1\},\\
\hat{x}[n] &= \frac{\sum_{\ell} \tilde{x}_\ell[n - \ell H]\,w[n - \ell H]}{W_2[n]}, \qquad W_2[n] = \sum_{\ell} w^2[n - \ell H] > 0.
\end{aligned}\tag{0-8}$$

**Nonzero Overlap-Add (NOLA)** requires $W_2[n]>0$ on the reconstruction interval. The numerator in Eq. (0-8) is $x[n]W_2[n]$, so exact arithmetic recovers $x[n]$. In `E00-04`, $N_{\mathrm{win}}=400,H=160$ ($60\%$ overlap) gives interior $W_2[n]\in[0.85,1.02]$ and maximum error below $10^{-13}$. The error depends on numerical precision and window coverage.

Here **Constant Overlap-Add (COLA)** applies to the analysis–synthesis product $w^2$. Setting $\phi_m = 2\pi m/N_{\mathrm{win}}$ expands $w_{\mathrm{Hann}}^2[m] = \frac{3}{8} - \frac{1}{2}\cos\phi_m + \frac{1}{8}\cos(2\phi_m)$. At $75\%$ overlap ($H = N_{\mathrm{win}}/4 = 100$), the four summed phases spaced by $\frac{\pi}{2}$ ($\phi + \{0, \frac{\pi}{2}, \pi, \frac{3\pi}{2}\}$) cancel both $\cos\phi$ and $\cos(2\phi)$ terms to zero, leaving exact $W_2[n] = 4\times\frac{3}{8} = 1.5$—so fold a gain of $2/3$ into synthesis or divide by $W_2[n]$.

Exact cancellation requires the periodic (DFT-even) denominator $N_{\mathrm{win}}$ rather than $N_{\mathrm{win}}-1$ so frame phases divide $2\pi$ evenly. At $50\%$ overlap ($H=N_{\mathrm{win}}/2$), linear windows sum to $1$ (linear COLA), yet $\cos(2\phi_m)$ adds in phase so $W_2[n] = 0.75 + 0.25\cos(4\pi n/N_{\mathrm{win}}) \in [0.5, 1.0]$ (NOLA only); at zero overlap ($H=400$), $w[0]=0$ breaks NOLA at seams.

<a name="sec-0-2-2"></a>

### 0.2.2 Triangular Mel Filterbank Aggregation & Irreversible Phase Erasure

Human pitch resolution is fine at low frequencies and logarithmic at high frequencies. Placing $B_{\mathrm{mel}}$ overlapping triangles evenly along a nonlinear **Mel warp** (e.g., $m(f) = 2595\log_{10}(1 + f/700)$; ecosystem differences between `HTK` and area-normalized `Slaney` filterbanks are analyzed in [Chapter 2 §2.1](02_acoustic-frontends-ssl.md#sec-2-1)) builds a projection matrix $\mathbf{W}_{\mathrm{mel}} \in \mathbb{R}^{B_{\mathrm{mel}} \times (N_{\mathrm{fft}}/2+1)}$ that maps power spectra to the **log-Mel spectrogram**:

$$\mathbf{M}_{\mathrm{mel}} = \ln\!\Bigl(\max\!\bigl(\mathbf{W}_{\mathrm{mel}}\,\lvert \mathbf{X}\rvert^2,\ \varepsilon\bigr)\Bigr) \in \mathbb{R}^{B_{\mathrm{mel}} \times L_{\mathrm{frm}}}, \qquad \varepsilon > 0.\tag{0-9}$$

Projecting `5` FFT bins $[0,1,2,3,4]\ \mathrm{kHz}$ with power $\mathbf{p}=[0,4,10,6,2]^\top$ through `2` triangular rows $[0,1,0,0,0]$ and $[0,0,1,0.5,0]$ gives band energies $e_1 = 4, e_2 = 13$ and log-Mel vector $[\ln 4, \ln 13]^\top \approx [1.386, 2.565]^\top$. Taking $\ln$ matches perceptual loudness compression and turns source–filter multiplication $E(f)H(f)$ into additive $\ln\lvert E\rvert + \ln\lvert H\rvert$.

Crucially, Eq. (0-9) incurs **two irreversible losses**: $\lvert X[k,\ell]\rvert^2$ discards complex phase $\angle X[k,\ell]$, and $\mathbf{W}_{\mathrm{mel}}$ underdeterminedly compresses $201$ bins ($N_{\mathrm{fft}}=400$) into $80$ or $128$ bands (**compressing only frequency while keeping frame rate $f_s/H$ unchanged**). Because log-Mel spectrograms cannot be linearly inverted to waveforms, speech generation requires neural vocoders.

![Figure 2: Periodic Hann squared-window NOLA vs. 75% constant COLA, 40-band HTK Mel filterbank, and log-Mel spectrogram](../figures_en/fig02_ch00_stft_cola_mel.png)

Verify all three panels of Figure 2: (a) $75\%$ overlap solid green sits flat at $1.50$ (constant COLA), while $60\%$ dashed blue ripples above zero (NOLA satisfied, WOLA RMS error `5.3e-17`); (b) Mel triangles pack tightly at low frequencies and widen at high frequencies; (c) the $100\ \mathrm{Hz}$ four-vowel `/a/ → /i/ → /u/ → /e/` log-Mel spectrogram traces smooth horizontal formant trajectories.

<a name="sec-0-2-3"></a>

### 0.2.3 1D Strided Convolutions, Dilation, Causal Padding & Receptive Field Recurrence

Self-supervised encoders (wav2vec 2.0) and neural codecs (DAC, Mimi) apply $L_{\mathrm{lyr}}$ stacked **1D strided/dilated convolutions** directly to raw waveforms. Let layer $l$ have kernel width $k_l$, stride $s_l$, and dilation $d_l$. Streaming systems cannot peek at future samples, requiring **strict left-only causal padding** $p_l^{\mathrm{left}} = (k_l - 1)d_l$ (zero right padding). Starting from $S_0 = 1, R_0 = 1$, **cumulative stride** $S_l$ and **receptive field** $R_l$ obey the closed-form recurrence:

$$\begin{aligned}
y^{(l)}[t] &= \sum_{m=0}^{k_l - 1} w^{(l)}[m]\,u^{(l-1)}\!\bigl[t\cdot s_l - (k_l - 1)d_l + m\cdot d_l\bigr],\\
S_l &= S_{l-1}\cdot s_l = \prod_{i=1}^{l} s_i, \qquad R_l = R_{l-1} + (k_l - 1)\,d_l\,S_{l-1}.
\end{aligned}\tag{0-10}$$

Checking Eq. (0-10)'s endpoints confirms causality: $m=0$ reads $t s_l - (k_l-1)d_l$ (proving why $p_l^{\mathrm{left}} = (k_l-1)d_l$), while $m=k_l-1$ lands exactly on $t s_l$ with zero future lookahead. Each unit step entering layer $l$ already spans $S_{l-1}$ raw samples, so $(k_l-1)d_l$ intervals add $(k_l-1)d_l S_{l-1}$ samples beyond $R_{l-1}$. Figure 145 contrasts symmetric future leakage against strict left causal padding.

![Figure 145: 3-layer dilated 1D convolution receptive field contrasting symmetric Same future leakage against strict causal left padding](../figures_en/fig145_concept_conv1d_causal_padding.png)

In Figure 145, a 3-layer `k=3, s=1, d=[1,2,4]` stack reaches $R_3 = 1 + 2(1+2+4) = \mathbf{15}$ samples under both paddings, but symmetric padding peeks $+7$ samples ahead whereas strict left padding (`2, 4, 8` zeros) confines all $15$ samples to $[t-14, t]$ for zero-lookahead streaming.

Tracing `wav2vec 2.0`'s 7-layer extractor `[(10,5,1), (3,2,1)×4, (2,2,1)×2]` at $16\ \mathrm{kHz}$ gives Layer 1 $R_1 = 1 + 9\cdot 1 = 10, S_1 = 5$ and Layer 2 $R_2 = 10 + 2\cdot 5 = 20$ (multiplying by incoming $S_1$, not outgoing $S_2=10$), continuing to $S_7 = 5\times 2^6 = \mathbf{320}$ ($50\ \mathrm{Hz}$) and $R_l$: $10 \to 20 \to 40 \to 80 \to 160 \to 240 \to \mathbf{400}$ samples ($25.0\ \mathrm{ms}$). **Failure boundary**: any right padding leaks future perturbations at $n > S_L t$ directly into $y^{(L)}[t]$.

![Figure 3: Multi-stage convolutional receptive-field and stride evolution alongside seven mainstream audio front-ends](../figures_en/fig03_ch00_conv_rf_scaling.png)

Figure 3 shows (a) both strided and exponentially dilated stacks expand receptive fields rapidly while strided stacks simultaneously compress sequence rate by $S_L$, and (b) pure convolutional front-ends span only tens to under two hundred milliseconds (e.g., Mimi's 10-layer `25 Hz` pre-attention SEANet spans $4{,}280$ samples $= 178.33\ \mathrm{ms}$ before an 8-layer causal Transformer and a post-attention `s=2` conv reach $12.5\ \mathrm{Hz}$, $S_{\mathrm{tot}}=1{,}920$), leaving multi-second dependencies to attention.

<a name="sec-0-2-4"></a>

### 0.2.4 Minimal Scaled Dot-Product Attention, Causal Masking & Incremental KV Reuse

Unlike fixed-window convolutions, **Scaled Dot-Product Attention** lets any sequence position retrieve information directly from past context. For queries $\mathbf{Q} \in \mathbb{R}^{T_q \times d_k}$, keys $\mathbf{K} \in \mathbb{R}^{T_k \times d_k}$, values $\mathbf{V} \in \mathbb{R}^{T_k \times d_v}$, and mask $\mathbf{M} \in \mathbb{R}^{T_q \times T_k}$:

$$\operatorname{Attn}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \operatorname{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} + \mathbf{M}\right)\mathbf{V}, \qquad M_{t, s}^{\mathrm{causal}} = \begin{cases}0, & s \le t,\\ -\infty, & s > t.\end{cases}\tag{0-11}$$

Why divide by $\sqrt{d_k}$? If components of $\mathbf{q}, \mathbf{k}$ are independent with zero mean and unit variance, $\operatorname{Var}(\mathbf{q}^\top\mathbf{k}) = \sum_{i=1}^{d_k}\operatorname{Var}(q_i)\operatorname{Var}(k_i) = d_k$. At $d_k = 128$, the unscaled standard deviation is $\sqrt{128} \approx 11.3$, so a $2\sigma$ logit gap ($22.6$) pushes Softmax to $1 - 1.5\times 10^{-10}$ and collapses gradients $p(1-p) \approx 1.5\times 10^{-10}$; dividing by $\sqrt{d_k}$ restores unit variance.

Adding the upper-triangular $-\infty$ mask $M_{t,s}^{\mathrm{causal}}$ forces $e^{-\infty} = 0$ on future positions $s > t$ (autoregressive self-attention), whereas drawing $\mathbf{Q}$ from text tokens and $\mathbf{K},\mathbf{V}$ from acoustic frames ($T_q \ne T_k$) yields cross-attention.

![Figure 90: Causal attention mask, Grouped-Query Attention (GQA) head sharing, and incremental KV-cache reuse](../figures_en/fig90_concept_causal_gqa.png)

Figure 90 highlights two scaling laws that govern omni-model systems: (1) prefill computes an $O(T^2)$ lower-triangular matrix—compressing $100\ \mathrm{Hz}$ Mel frames to $12.5\ \mathrm{Hz}$ tokens ($8\times$ shorter) cuts attention FLOPs by $64\times$; (2) caching past keys and values (**KV Cache**) lowers per-step autoregressive decoding from $O(T^2)$ to $O(T)$, while **Grouped-Query Attention (GQA)** shares one KV head across query groups to slash memory-bandwidth bottlenecks (exact dual-stream GQA KV byte equations are derived in [Chapter 4 §4.4](04_multistream-omni-architectures.md#sec-4-4)).

<a name="sec-0-2-5"></a>

### 0.2.5 1D Rotary Positional Embeddings (1D RoPE) & Anchor Calculation 0-2

Raw dot-product attention is permutation-equivariant, whereas streaming audio models must weight interactions by **relative time offset $n - m$** regardless of stream start time. **1D Rotary Positional Embedding (1D RoPE)** pairs adjacent feature dimensions into $d_k/2$ 2D sub-planes ($i \in \{0, \dots, d_k/2 - 1\}$) and rotates sub-plane $i$ at step $m$ counterclockwise by $m\theta_i$ (inverse frequency $\theta_i = B_{\mathrm{rope}}^{-2i/d_k}$, rotary base $B_{\mathrm{rope}} \in [10^4, 10^6]$):

$$\begin{aligned}
\mathbf{R}_m^{(i)} &= \begin{bmatrix}\cos(m\theta_i) & -\sin(m\theta_i)\\ \sin(m\theta_i) & \cos(m\theta_i)\end{bmatrix}, \qquad \mathbf{R}_m^{(i)\top}\mathbf{R}_n^{(i)} = \begin{bmatrix}\cos((n-m)\theta_i) & -\sin((n-m)\theta_i)\\ \sin((n-m)\theta_i) & \cos((n-m)\theta_i)\end{bmatrix} = \mathbf{R}_{n-m}^{(i)},\\
\bigl(\mathbf{R}_m\mathbf{q}\bigr)^\top\bigl(\mathbf{R}_n\mathbf{k}\bigr) &= \mathbf{q}^\top\bigl(\mathbf{R}_m^\top\mathbf{R}_n\bigr)\mathbf{k} = \mathbf{q}^\top\mathbf{R}_{n-m}\mathbf{k}.
\end{aligned}\tag{0-12}$$

Applying the angle-difference identities $\cos(m\theta_i)\cos(n\theta_i) + \sin(m\theta_i)\sin(n\theta_i) = \cos((n-m)\theta_i)$ and its sine counterpart yields $\mathbf{R}_m^{(i)\top}\mathbf{R}_n^{(i)} = \mathbf{R}_{n-m}^{(i)}$, so **the rotated inner product depends strictly on relative offset $n - m$**. Its 3D cross-modal physical-clock extension `TMRoPE` for audio-video synchronization is derived in [Chapter 4 §4.3.2](04_multistream-omni-architectures.md#sec-4-3-2).

Each sub-plane has rotational wavelength $\lambda_i = 2\pi / \theta_i = 2\pi B_{\mathrm{rope}}^{2i/d_k}$. At $d_k = 128$, the fastest plane $i=0$ cycles every $\lambda_0 = 2\pi \approx 6.28$ steps regardless of base, while the slowest plane $i=63$ stretches from $\lambda_{63} \approx 5.44\times 10^4$ steps at $B_{\mathrm{rope}}=10^4$ to $\approx 5.06\times 10^6$ steps at $10^6$ (nearly $100\times$ longer before phase wrapping).

> **Anchor Calculation 0-2: One-Step 2D RoPE Relative-Shift Invariance Check**
>
> Take a single 2D plane ($d_k = 2$) with $\theta_0 = \frac{\pi}{2}$ ($90^\circ$ rotation per step), $\mathbf{q} = [2, 0]^\top$, and $\mathbf{k} = [0, 3]^\top$:
>
> - **Positions $(m=0, n=1)$ (offset $+1$)**: $\mathbf{R}_0\mathbf{q} = [2, 0]^\top$ and $\mathbf{R}_1\mathbf{k} = [-3, 0]^\top$ ($90^\circ$ turn), giving dot product $2\times(-3) + 0 = \mathbf{-6}$.
> - **Shifted positions $(m=2, n=3)$ (same offset $+1$)**: $\mathbf{R}_2\mathbf{q} = [-2, 0]^\top$ ($180^\circ$) and $\mathbf{R}_3\mathbf{k} = [3, 0]^\top$ ($270^\circ$), giving $(-2)\times 3 + 0 = \mathbf{-6}$—strictly shift-invariant.

![Figure 4: 1D RoPE relative-distance decay across rotary bases and joint frame-rate/GQA KV-memory reduction](../figures_en/fig04_ch00_rope_kv_growth.png)

Figure 4(a) plots $\frac{1}{64}\sum_{i=0}^{63}\cos(\Delta\cdot\theta_i)$ for identical 128-D equal-entry unit vectors over lags 0–255. Constructive and destructive interference across sub-planes makes the curve non-monotonic: at lag 128, raising the base from $10^5$ to $10^6$ drops the dot product from 0.58218 to 0.53751, so it does not bound arbitrary inputs. **Failure boundary**: extrapolating past training context $T_{\mathrm{train}}$ without Adjusted Base Frequency (ABF) or YaRN frequency rescaling exposes unseen cross-plane phase combinations and degrades long-range attention.

Figure 4(b) holds layer count, head dimension, concurrency and precision fixed. Moving from 50 Hz to 12.5 Hz divides the step count by four. Reducing KV heads from 32 to 8 divides the bytes per step by four again. Over one hour the KV cache falls from 87.89 GiB to 5.49 GiB, a factor of 16.

<a name="sec-0-3"></a>

## 0.3 Just-in-Time Downstream Math Index & 8 Zero-GPU Exercises (E00-01 to E00-08)

Completing `§0.1–§0.2` equips you for Chapters 1 and 2 right away. To eliminate cross-chapter derivation bloat, the table below indexes this chapter's 12 bedrock equations alongside the exact downstream sections where specialized paradigm math is derived once in full.

<a name="sec-0-3-1"></a>

### 0.3.1 Bedrock Equations & Downstream Just-in-Time Math Migration Table

| Mathematical Topic | Core Equation or Theorem | Canonical Home Location | Primary Consumer Chapters |
|---|---|---|---|
| Sampling & Aliasing Fold-Back | Eq. (0-1) $f_{\mathrm{alias}} = \lvert f - k f_s\rvert$ | This chapter [§0.1.1](#sec-0-1-1) | Chapters 1, 2, 3, 12, 15, 19 |
| Uniform PCM SQNR, Bitrate & Decibels | Eqs. (0-2)–(0-3) $6.02 B_{\mathrm{bit}} + 1.76\ \mathrm{dB}$ | This chapter [§0.1.2](#sec-0-1-2) | Chapters 1, 3, 12, 13 |
| Cosine Similarity, Stable Softmax & CE/KL | Eqs. (0-4)–(0-6) $\operatorname{LSE}$ & $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q})$ | This chapter [§0.1.3](#sec-0-1-3)–[§0.1.4](#sec-0-1-4) | Book-wide classification, distillation & RL |
| STFT, Hann NOLA/COLA & Log-Mel Projection | Eqs. (0-7)–(0-9) WOLA & $\mathbf{W}_{\mathrm{mel}}\lvert\mathbf{X}\rvert^2$ | This chapter [§0.2.1](#sec-0-2-1)–[§0.2.2](#sec-0-2-2) (HTK vs. Slaney in [Ch. 2 §2.1](02_acoustic-frontends-ssl.md#sec-2-1)) | Chapters 2, 3, 5, 6, 8 |
| 1D Causal Strided/Dilated Conv Receptive Field | Eq. (0-10) $R_l = R_{l-1} + (k_l-1)d_l S_{l-1}$ | This chapter [§0.2.3](#sec-0-2-3) | Chapters 2, 3 encoders & vocoders |
| Scaled Dot-Product Attention & 1D RoPE | Eqs. (0-11)–(0-12) $\mathbf{q}^\top\mathbf{R}_{n-m}\mathbf{k}$ | This chapter [§0.2.4](#sec-0-2-4)–[§0.2.5](#sec-0-2-5) | Book-wide Transformer backbones |
| VQ-VAE, STE, EMA Dead-Code Reset & RVQ | Commitment loss, rotation trick & multi-stage residual decay | **Migrated to [Chapter 3 §3.1–§3.2](03_neural-codecs-tokenizers.md#sec-3-1)** | Chapters 3, 4, 6, 8 discrete codecs |
| Implicit Lattice Quantization (FSQ / LFQ / BSQ) | Even-level pre-shift, mixed-radix bijection & two-term entropy | **Migrated to [Chapter 3 §3.2.4](03_neural-codecs-tokenizers.md#sec-3-2-4)** (with Fig. 91) | Chapters 3, 5, 6 single-stream tokenizers |
| Multi-Stream Delay Pattern, 3D TMRoPE & GQA KV Ledger | Diagonal step count $T_a + Q - 1$, millisecond AV clock, dual KV | **Migrated to [Chapter 4 §4.1, §4.3.2, §4.4](04_multistream-omni-architectures.md#sec-4-1)** | Chapters 4, 11, 13, 18 omni backbones |
| Connectionist Temporal Classification (CTC) | Collapse operator $\mathcal{B}$, forward–backward DP & prefix beam search | **Migrated to [Chapter 5 §5.1](05_asr-translation-speaker.md#sec-5-1)** (with Fig. 144) | Chapters 2, 5 ASR & speech translation |
| Optimal-Transport Flow Matching (OT-CFM) & CFG | Straight velocity fields, Euler/Midpoint order, Sway & $w_{\mathrm{cfg}}$ | **Migrated to [Chapter 6 §6.2](06_tts-speech-generation.md#sec-6-2)** (with Figs. 92 & 5) | Chapters 6, 8, 13, 16 continuous generation |
| Gate 3 Advanced Proofs & Failure Bounds | GSPO variance bound, CTMC ELBO, FOA harmonics, Kingman & Hessian | **On demand in [Appendix C](22_appendix-advanced-math.md)** | Advanced RL, diffusion, spatial & quantization |

<a name="sec-0-3-2"></a>

### 0.3.2 Chapter Exercises (E00-01 to E00-08)

These 8 zero-GPU exercises cover every Gate 1A and 1B calculation using **fresh engineering parameters distinct from the main-text anchor boxes**. Run them from the repository root:

```bash
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --list --lang en
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --exercise E00-06 --trace --lang en
```

<a id="e00-01"></a>

#### E00-01: Effective SQNR of 12-Bit vs. 24-Bit PCM on Wide-Crest Speech and Power vs. Amplitude Decibels

**Problem**: For conversational speech with crest factor $\mathrm{CF}_{\mathrm{dB}} = 12.0\ \mathrm{dB}$, compute both full-scale sine SQNR and effective speech SQNR for `12-bit` and `24-bit` uniform PCM, then compare $4\times$ power gain against $4\times$ amplitude gain in $\mathrm{dB}$.

<details>
<summary>💡 Hint</summary>

Use Eq. (0-2) for the full-scale sine baseline, shift by $4.7712 - \mathrm{CF}_{\mathrm{dB}}$ for wide-crest speech, and distinguish $10\log_{10}$ (power) from $20\log_{10}$ (amplitude).

</details>

<details>
<summary>🔑 Key Step</summary>

Each extra bit adds $20\log_{10} 2 \approx 6.0206\ \mathrm{dB}$, while $\mathrm{CF}_{\mathrm{dB}} = 12.0\ \mathrm{dB}$ sits $8.9897\ \mathrm{dB}$ above a full-scale sine's $3.0103\ \mathrm{dB}$ crest factor; evaluate at $B_{\mathrm{bit}} \in \{12, 24\}$ and $4\times$ gain.

</details>

<details>
<summary>✅ Final Answer</summary>

- **`12-bit` / `24-bit` SQNR**: `12-bit` full-scale **$74.0081\ \mathrm{dB}$**, effective speech **$65.0184\ \mathrm{dB}$**; `24-bit` full-scale **$146.2553\ \mathrm{dB}$**, effective speech **$137.2656\ \mathrm{dB}$** (exact gap **$72.2472\ \mathrm{dB}$**).
- **Decibel gain**: $4\times$ power $\Rightarrow \mathbf{+6.0206\ \mathrm{dB}}$; $4\times$ amplitude $\Rightarrow \mathbf{+12.0412\ \mathrm{dB}}$.

</details>

<a id="e00-02"></a>

#### E00-02: Stable Softmax, `fp16` Overflow Shielding, and Cross-Entropy Under Standard vs. Distillation Temperatures

**Problem**: Distinct from Anchor Calculation 0-1, take wide-margin logits $\mathbf{z} = [4.0, 1.0, 0.0]^\top$ with target $y = 0$. Compute probabilities $\mathbf{p}$, cross-entropy $\mathcal{L}_{\mathrm{CE}}$, and perplexity at $T_{\mathrm{temp}} = 1.0$ versus distillation temperature $T_{\mathrm{temp}} = 2.0$, and verify zero shift error after adding $+80.0$ (which overflows naive `float16` `exp`).

<details>
<summary>💡 Hint</summary>

Subtract the maximum logit $m = \max_k z_k = 4.0$ and divide the differences by $T_{\mathrm{temp}}$. Then exponentiate and sum to form $Z_T$. The shift prevents `float16` exponential overflow.

</details>

<details>
<summary>🔑 Key Step</summary>

Shifted logits $[0, -3, -4]^\top$ yield $Z_1 = 1 + e^{-3} + e^{-4} \approx 1.068103$ at $T_{\mathrm{temp}}=1.0$ and $Z_2 = 1 + e^{-1.5} + e^{-2} \approx 1.358465$ at $T_{\mathrm{temp}}=2.0$, with $\mathcal{L}_{\mathrm{CE}} = \ln Z_T$ since $z_y = m$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **$T_{\mathrm{temp}} = 1.0$**: $\mathbf{p}_1 = [\mathbf{0.936240},\ 0.046613,\ 0.017148]^\top$, $\mathcal{L}_{\mathrm{CE}} = \mathbf{0.065884\ \mathrm{nats}}$, $\mathrm{PPL} = \mathbf{1.068103}$.
- At **$T_{\mathrm{temp}}=2$**, $\mathbf{p}_2=[0.736125,0.164252,0.099624]^\top$, cross-entropy is $0.306356\ \mathrm{nats}$ and $\mathrm{PPL}=1/p_{2,0}\approx1.358465$. The `float64` shift test gives zero maximum error after adding 80. A separate sum of 70,000 ones compares `float16` with `float32` accumulation.

</details>

<a id="e00-03"></a>

#### E00-03: Quantifying Forward vs. Reverse KL Asymmetry on a Peaked Target Distribution

**Problem**: For peaked ground truth $\mathbf{p} = [0.90, 0.10]^\top$ and uniform approximation $\mathbf{q} = [0.50, 0.50]^\top$, evaluate both $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q})$ and $D_{\mathrm{KL}}(\mathbf{q}\parallel\mathbf{p})$ in $\mathrm{nats}$.

<details>
<summary>💡 Hint</summary>

Expand $\sum_i p_i \ln(p_i / q_i)$ via Eq. (0-6), noting that swapping $\mathbf{p}$ and $\mathbf{q}$ simultaneously flips the expectation weights and the log-ratio sign.

</details>

<details>
<summary>🔑 Key Step</summary>

Write both exact sums: $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q}) = 0.9\ln(1.8) + 0.1\ln(0.2)$, whereas $D_{\mathrm{KL}}(\mathbf{q}\parallel\mathbf{p}) = 0.5\ln(5/9) + 0.5\ln(5) = 0.5\ln(25/9)$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Forward KL**: $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q}) = \mathbf{0.368064\ \mathrm{nats}}$.
- **Reverse KL**: $D_{\mathrm{KL}}(\mathbf{q}\parallel\mathbf{p}) = \mathbf{0.510826\ \mathrm{nats}}$ (strictly larger due to heavy tail penalty on $\mathbf{q}$).

</details>

<a id="e00-04"></a>

#### E00-04: Periodic Hann WOLA Reconstruction at 60% Overlap (NOLA) vs. Zero-Overlap Breakdown

**Problem**: At $f_s=16000\ \mathrm{Hz}$, generate 1,680 samples of $x[n]=\sin(2\pi\,440n/f_s)+0.5\cos(2\pi\,1000n/f_s)$. Use a 400-point periodic Hann window and a 400-point FFT. For hop 160 use the whole clip. For hop 400 keep only the first 1,600 samples to obtain complete frames. Exclude 400 samples at each end of each signal and compare the minimum squared-window sum and maximum absolute reconstruction error.

<details>
<summary>💡 Hint</summary>

Exact WOLA inversion requires the NOLA denominator condition $W_2[n] > 0$ everywhere (Eq. 0-8), not constant COLA; inspect the periodic Hann window at endpoint $m = 0$.

</details>

<details>
<summary>🔑 Key Step</summary>

Because $w_{\mathrm{Hann}}[0] = 0$, `hop_length = 160` ($60\%$ overlap) covers every boundary with overlapping nonzero interiors ($W_2[n] > 0$), whereas zero-overlap `hop_length = 400` leaves $W_2[400k] = 0$ at every frame boundary.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Hop 160**. Sum the squared window values of all frames covering each sample. For $400\le n<1280$ the minimum is 0.856762746 and the maximum is 1.018237254. NOLA holds and the maximum reconstruction error is below $10^{-13}$.
- **Hop 400**. Within $400\le n<1200$, seams have $W_2[400k]=0$. Every 400 samples span 11 sine periods and 25 cosine periods, giving $x[400k]=0.5$. Reconstruction sets these samples to zero. The maximum absolute error is about 0.5 for this signal and depends on the seam amplitude.

</details>

<a id="e00-05"></a>

#### E00-05: 128-Band Log-Mel Frequency Compression Ratio and Frame-Rate Conservation

**Problem**: Project the $16\ \mathrm{kHz}$ signal's power STFT ($N_{\mathrm{fft}}=400, H=160$) onto $B_{\mathrm{mel}} = 128$ log-Mel bands (Whisper-v3 / Qwen3-ASR band count). Find the per-frame bin compression ratio, output matrix shape, and output frame rate.

<details>
<summary>💡 Hint</summary>

Left-multiplying by $\mathbf{W}_{\mathrm{mel}} \in \mathbb{R}^{128 \times F}$ projects only the frequency rows and leaves the time-frame column count $L_{\mathrm{frm}}$ untouched.

</details>

<details>
<summary>🔑 Key Step</summary>

With $N_{\mathrm{fft}} = 400$, one-sided frequency bins equal $F = 400/2 + 1 = 201$, and $1{,}680$ samples framed with $N_{\mathrm{win}}=400, H=160$ give $L_{\mathrm{frm}} = (1680 - 400)/160 + 1 = 9$ frames.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Output shape & bin compression**: shape **`(128, 9)`**, per-frame frequency compression $201 / 128 \approx \mathbf{1.5703\times}$.
- **Time frame rate**: conserved at $16000 / 160 = \mathbf{100.0\ \mathrm{Hz}}$ ($10.0\ \mathrm{ms}$ hop).

</details>

<a id="e00-06"></a>

#### E00-06: Tracing Stride, Frame Rate, and Receptive Field in the 44.1 kHz DAC 5-Stage Backbone

**Problem**: Distinct from the main-text wav2vec 2.0 trace, recur Eq. (0-10) across the **DAC `44.1 kHz`** 5-stage causal downsampling skeleton `[(7, 1), (4, 2), (8, 4), (16, 8), (16, 8)]` ($d_l = 1$) to find cumulative stride $S_5$, latent frame rate ($\mathrm{Hz}$), and receptive field $R_5$ (samples and $\mathrm{ms}$).

<details>
<summary>💡 Hint</summary>

Recurse Eq. (0-10) bottom-up from $S_0 = 1, R_0 = 1$: multiply $(k_l - 1)d_l$ by the **incoming** cumulative stride $S_{l-1}$ before updating $S_l = S_{l-1} s_l$.

</details>

<details>
<summary>🔑 Key Step</summary>

Stages 1–4 progress as $(R_1,S_1)=(7,1) \to (10,2) \to (24,8) \to (144,64)$; Stage 5 `(16, 8)` adds $15 \times 64 = 960$ samples to $R_4$, then converts via $f_s / S_5$ and $R_5 / f_s$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Cumulative stride & latent rate**: $S_5 = \mathbf{512}$, latent frame rate $44100 / 512 = \mathbf{86.1328\ \mathrm{Hz}}$ ($11.61\ \mathrm{ms}$ hop).
- **5-stage receptive field**: $R_5 = \mathbf{1{,}104}$ samples (**$25.0340\ \mathrm{ms}$**).

</details>

<a id="e00-07"></a>

#### E00-07: Mimi's 25 Hz 10-Layer Pre-Attention SEANet Receptive Field and 12.5 Hz Total Stride

**Problem**: Before its 8-layer causal Transformer, **Mimi** ($f_s = 24\ \mathrm{kHz}$) runs a **10-layer causal SEANet stack** `[(7,1), (3,1), (8,4), (3,1), (10,5), (3,1), (12,6), (3,1), (16,8), (3,1)]` ($d_l=1$), followed post-attention by one `(4, 2)` causal conv to reach $12.5\ \mathrm{Hz}$. Compute pre-attention stride $S_{\mathrm{pre}}$, pure convolutional receptive field $R_{\mathrm{pre}}$ (samples and $\mathrm{ms}$), and full-stack stride $S_{\mathrm{tot}}$.

<details>
<summary>💡 Hint</summary>

Include all five unit-stride (`k=3, s=1`) layers (four residual + one tail)—they preserve cumulative stride $S$ while expanding receptive field by $2 S_{l-1}$—and account for the post-attention `(4, 2)` downsample separately.

</details>

<details>
<summary>🔑 Key Step</summary>

Across the 10 pre-attention SEANet layers, $S_{\mathrm{pre}} = 1\cdot 1\cdot 4\cdot 1\cdot 5\cdot 1\cdot 6\cdot 1\cdot 8\cdot 1 = 960$, while $(k_l - 1)S_{l-1}$ accumulates to $560 + 15\times 120 = 2{,}360$ at layer 9 and $2{,}360 + 2\times 960 = 4{,}280$ at layer 10.

</details>

<details>
<summary>✅ Final Answer</summary>

- **10-layer pre-attention SEANet**: $S_{\mathrm{pre}} = \mathbf{960}$ (**$25.0\ \mathrm{Hz}$**), $R_{\mathrm{pre}} = \mathbf{4{,}280}$ samples (**$178.3333\ \mathrm{ms}$** @ $24\ \mathrm{kHz}$).
- **End-to-end stride**: $S_{\mathrm{tot}} = 960 \times 2 = \mathbf{1{,}920}$ (**$12.5\ \mathrm{Hz}$** output rate, $80.0\ \mathrm{ms}$ hop).

</details>

<a id="e00-08"></a>

#### E00-08: Asymmetric $2 \times 2$ Causal Scaled Dot-Product Attention and 1D RoPE Shift Invariance

**Problem**: With $d_k = 2$, $\mathbf{Q} = \begin{bmatrix}1 & 1\\ 0 & 1\end{bmatrix}$, $\mathbf{K} = \mathbf{I}_2$, and $\mathbf{V} = \begin{bmatrix}4 & 0\\ 0 & 8\end{bmatrix}$, compute the causally masked weight matrix $\mathbf{A}$ and output $\mathbf{A}\mathbf{V}$; then verify $\langle \mathbf{R}_0\mathbf{a}, \mathbf{R}_3\mathbf{b}\rangle = \langle \mathbf{R}_7\mathbf{a}, \mathbf{R}_{10}\mathbf{b}\rangle$ for $\mathbf{a} = [1.0, 2.0, -1.0, 0.5]^\top, \mathbf{b} = [0.5, -1.5, 2.0, 1.0]^\top$.

<details>
<summary>💡 Hint</summary>

Causal masking sets upper-triangular scores $j > i$ to $-\infty$ so Row 0 puts all weight on position 0; 1D RoPE invariance follows from orthogonal group homomorphism $\mathbf{R}_m^\top \mathbf{R}_n = \mathbf{R}_{n-m}$.

</details>

<details>
<summary>🔑 Key Step</summary>

Scaled scores $\mathbf{Q}\mathbf{K}^\top / \sqrt{2}$ give $[1/\sqrt{2}, -\infty]$ on Row 0 and $[0, 1/\sqrt{2}]$ on Row 1, yielding Row-1 Softmax weights $[1/(1+e^{1/\sqrt{2}}),\ e^{1/\sqrt{2}}/(1+e^{1/\sqrt{2}})]$ multiplying $\mathbf{V} = \mathrm{diag}(4, 8)$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Causal attention**: weights $\mathbf{A} \approx \begin{bmatrix}\mathbf{1.0} & \mathbf{0.0}\\ \mathbf{0.330238} & \mathbf{0.669762}\end{bmatrix}$, output $\approx \begin{bmatrix}\mathbf{4.0000} & \mathbf{0.0000}\\ \mathbf{1.3210} & \mathbf{5.3581}\end{bmatrix}$.
- **1D RoPE** pairs adjacent coordinates with base 10,000. Both position pairs have relative offset 3, so the planes rotate by 3 and 0.03 radians. The first contributes $-2.5\cos(3)+2.5\sin(3)$ and the second $-1.5\cos(0.03)+2\sin(0.03)$. Their sum is **`1.388447211432`** at both $(0,3)$ and $(7,10)$.

</details>
