# Chapter 0: Just-in-Time Signal, Information & Attention Foundations

🌐 [简体中文](../chapters/00_math-foundations.md) ｜ **English**

What slows newcomers down in speech, general-audio, and omni-modal language models is rarely the block diagram itself—it is the constant context-switching across acoustic signal processing, information theory, and sequence deep learning notation. This chapter distills the **minimal signal, attention, and sequential-decision bedrock truly required to read Chapters 1–2 and every engineering budget in the book**, organized in a strictly linear, zero-forward-dependency sequence across two foundational gates: **Gate 1A** (sampling, Gibbs ringing, uniform PCM integral, decibels, discrete probability) → **Gate 1B** (STFT, SEANet RF, $2\times 2$ attention & GQA, 1D RoPE, minimal MDP IS).

Rather than front-loading specialized paradigm derivations before you meet the models that motivate them, downstream mathematical tools—discrete vector quantization (`VQ/RVQ/FSQ`), Connectionist Temporal Classification (`CTC`), 1D Optimal-Transport Conditional Flow Matching (`OT-CFM`) with `CFG`, and multi-stream delay grids plus 3D cross-modal clocks (`TMRoPE`)—are derived **just in time, once and completely** along a gentle causal progression in Chapters 3–6 (indexed in [§0.3.1](#sec-0-3-1)). Graduate-level variance bounds for audio RL, discrete diffusion, spatial spherical harmonics, queueing tail latency, and Hessian quantization live on demand in Appendix C ([Chapter 22](22_appendix-advanced-math.md), Gate 3). Finishing `§0.1–§0.2` unlocks Chapter 1 immediately.

> **Scope & Reproducibility Note**: This chapter provides 2 pencil-and-paper **Anchor Calculations** (`Anchor Calculation 0-1` and `0-2`), step-by-step tiny hand-worked tables, 8 quantitative and conceptual figures, 4 fixed-gain synthetic audition WAV clips, and 8 zero-GPU exercises (`E00-01` through `E00-08`). All calculations and exercises are deterministically reproduced by [`math_foundations.py`](../codes/chapters/ch00/core/math_foundations.py) and [`chapter00_exercises.py`](../codes/chapters/ch00/chapter00_exercises.py); audition WAVs are generated and checked (`--check`) by [`generate_ch00_audio.py`](../codes/chapters/ch00/examples/generate_ch00_audio.py). Keep [HB-00 Handbook Index](../codes/chapters/ch00/research_en/README.md), [HB-05 Exercises & Audio Handbook](../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md), and zero-install browser labs [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en), [Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en), [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en), and [Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en) open alongside the text.

> **Book-Wide Formula Quick-Reading Box (Three Conventions for Your First Pass)**
>
> - **Typeface encodes rank**: Italic letters ($x, f_s, \tau$) denote real scalars; bold lowercase ($\mathbf{z}, \mathbf{q}$) denote column vectors; bold uppercase ($\mathbf{X}, \mathbf{W}$) denote matrices; upright $\mathrm{j} = \sqrt{-1}$ denotes the imaginary unit and never collides with indices $i, j$.
> - **Four time indices keep domains distinct**: $n$ indexes raw waveform samples (e.g., $16{,}000\ \mathrm{Hz}$); $\ell$ indexes STFT analysis frames (e.g., $100\ \mathrm{Hz}$), while network layer depth always uses $l \in \{1, \dots, L_{\mathrm{lyr}}\}$; $t$ indexes discrete language-model token steps (e.g., $12.5\ \mathrm{Hz}$); $\tau \in [0, 1]$ is reserved for continuous flow-matching time.
> - **Decimal bitrates vs. binary memory**: Communication bitrates use decimal `bps / kbps` (base $1{,}000$), whereas VRAM/RAM capacities use binary `KiB / MiB / GiB` (base $1{,}024$). Consult [Appendix A](20_appendix-symbols-math.md) for the full notation reference.

> **Track A & First-Time Reader ~45-Minute Intuition Pass Guide (4 Heavy Proofs Folded)**
>
> You do not need to grind through long definite integrals or trigonometric expansions on your first visit—the chapter's 4 heaviest algebraic proofs are tucked into collapsible drawers so reading the visible spine gives you every core equation and engineering rule right away:
> 1. **Sampling & Gibbs overshoot ([§0.1.1](#sec-0-1-1), ~10 min)**: Trace the stroboscopic aliasing table, Eq. `(0-1)`, and the universal `8.95%` brick-wall step overshoot rule (skip the $\operatorname{Si}(\pi)$ integral drawer).
> 2. **Quantization & decibel traps ([§0.1.2](#sec-0-1-2), ~10 min)**: Follow the `3-bit` staircase example, Eq. `(0-2)`'s `+6.02 dB/bit` slope, and why decibels can never be averaged arithmetically (skip the $\Delta_{\mathrm{pcm}}^2 / 12$ definite-integral drawer).
> 3. **Stable Softmax & asymmetric KL ([§0.1.3](#sec-0-1-3)–[§0.1.4](#sec-0-1-4), ~10 min)**: Check max-shift overflow protection and the `32×` forward-vs.-reverse KL asymmetry table (skip the Gibbs' inequality tangent-proof drawer).
> 4. **Causal mask & GQA VRAM ledger ([§0.2.4](#sec-0-2-4), ~15 min)**: Track A readers can jump straight to `§0.2.4`'s $2\times 2$ causal attention trace and the `87.89 GiB → 5.49 GiB` ($16\times$ smaller) KV-cache ledger to unlock [Chapter 1](01_problem-definition.md) in ~45 minutes, returning for `§0.2.1–§0.2.3` and `§0.2.5` right before [Chapter 2](02_acoustic-frontends-ssl.md) (where the WOLA double-angle proof is likewise folded).

### Gate Progression & On-Demand Mathematical Roadmap

| Gate & Role | Canonical Home | Core Math & Signal Tools | Unlocks Directly |
|---|---|---|---|
| **Gate 1A** (Zero-Barrier Bedrock) | This chapter [§0.1](#sec-0-1) | Sampling theorem, aliasing & Gibbs phenomenon, uniform PCM integral SQNR, bitrate arithmetic, decibels, dot product & cosine, stable Softmax, Gibbs' inequality & asymmetric KL | Chapter 1 rate mismatch, book-wide latency/cost & metric ledgers |
| **Gate 1B** (Time–Frequency & Sequence Base) | This chapter [§0.2](#sec-0-2) | Complex phasors & 4-point DFT/STFT, Hann NOLA/COLA reconstruction, triangular Mel aggregation, 1D causal conv & Mimi SEANet receptive fields, $2\times 2$ causal attention & GQA VRAM ledger, 1D RoPE, minimal MDP & off-policy importance sampling | Chapter 2 front-ends, Ch. 3–6 conv & attention foundations, Ch. 7 & 10 audio RL bridge |
| **Gates 2a / 2b** (Just-in-Time Core Derivations) | Chapters 3–6 home sections (see [§0.3.1](#sec-0-3-1)) | VQ-VAE / STE / RVQ / FSQ (Ch. 3), CTC dynamic programming (Ch. 4), 1D OT-CFM & CFG (Ch. 5), Delay Pattern / 3D TMRoPE / dual KV (Ch. 6) | Chapters 3–14 core modeling, training & real-time engineering spine |
| **Gate 3** (On-Demand Advanced Proofs) | [Appendix C](22_appendix-advanced-math.md) | Sequence RL variance bounds, absorbing discrete diffusion ELBO, InfoNCE/FAD, FOA spherical harmonics, Kingman queueing, Hessian bit allocation | Extension chapters & advanced starred sections (skippable on first pass) |

### Dual-Background Self-Check & Skip Table (DSP vs. Pure-Text LLM)

| Reader Background | Sections to Skim | Sections to Study Closely | Three-Second Self-Check Before Skipping |
|---|---|---|---|
| **Beginners** | 4 folded proof drawers (optional on pass 1) | Main spine & hand traces of §0.1–§0.3 | Run `E00-01`–`E00-08` and check both anchor calculations and subsection self-checks |
| **Speech & DSP Engineers** | §0.1.1–§0.1.2, §0.2.1 | §0.1.3–§0.1.4, §0.2.3–§0.2.6 | Explain the dB-averaging trap, trace $2\times 2$ causal attention, GQA binary VRAM & IS clipping |
| **Pure-Text LLM Engineers** | §0.1.3–§0.1.4, §0.2.4 | §0.1.1–§0.1.2, §0.2.1–§0.2.3, §0.2.5–§0.2.6 | Contrast Gibbs phenomenon vs. Gibbs' inequality, NOLA vs. COLA, and recur 10-layer SEANet receptive fields |
| **Architects & Product Leaders** | Derivations in §0.2 | All of §0.1, §0.2.4 GQA VRAM ledger, §0.3.1 index | Compute bitrate, sequence-length, and KV-memory ratios between $16\ \mathrm{kHz}$ PCM and $12.5\ \mathrm{Hz}$ tokens |

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures | Experiments / Exercises |
|---|---|---|---|
| Sampling Aliasing, Gibbs Ringing, Uniform PCM Integral SQNR & Decibels ([§0.1](#sec-0-1)) | Eq. (0-1)–Eq. (0-3) | Fig. 88, Fig. 1 | [`E00-01`](#e00-01) |
| Dot Product, Half-Precision Stable Softmax, Gibbs' Inequality & Asymmetric KL ([§0.1](#sec-0-1)) | Eq. (0-4)–Eq. (0-6) | — | [`E00-02`](#e00-02), [`E00-03`](#e00-03) |
| 4-Point DFT, STFT, Hann NOLA/COLA Inversion & Log-Mel Projection ([§0.2](#sec-0-2)) | Eq. (0-7)–Eq. (0-9) | Fig. 89, Fig. 2 | [`E00-04`](#e00-04), [`E00-05`](#e00-05), [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) |
| 1D Causal Conv & 10-Layer Mimi SEANet RF, $2\times 2$ Attention/GQA & 1D RoPE ([§0.2](#sec-0-2)) | Eq. (0-10)–Eq. (0-12) | Fig. 145, Fig. 3, Fig. 90, Fig. 4 | [`E00-06`](#e00-06)–[`E00-08`](#e00-08), [Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en), [Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en) |
| Minimal Episodic MDP, Off-Policy Importance Sampling Clipping & Group Advantage ([§0.2.6](#sec-0-2-6)) | Eq. (0-13)–Eq. (0-15) | — | [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en) |

---

<a name="sec-0-1"></a>

## 0.1 Gate 1A: Sampling Theory, Quantization SNR, Decibels & Information Theory

Gate 1A answers one deceptively simple question that underpins every multimodal audio model in this book: **how does a continuous air-pressure wave in nature turn step by step into integer token indices, floating-point tensors, and probability distributions inside GPU memory?**

The digitization journey performs four distinct translations. First, we slice the **time axis** (§0.1.1 sampling and anti-aliasing). Next, we lay a ruler along the **amplitude axis** (§0.1.2 quantization and decibels). Then we measure similarity and normalize scores stably inside **vector space** (§0.1.3 dot product, cosine, and Softmax). Finally, we quantify surprise and mismatch inside **probability space** (§0.1.4 entropy, cross-entropy, and KL divergence).

![Figure 88: Four-gate mathematical progression and chapter dependency roadmap](../figures_en/fig88_concept_gate_roadmap.png)

Read Figure 88 from left to right across three tiers: **Gate 1A → 1B** on the left builds this chapter's signal, attention, and sequential-decision bedrock; **Gate 2a → 2b** in the center introduces discrete quantization, CTC, 1D flow matching, and multi-stream delay grids in causal order right where Chapters 3–6 first deploy them; the dashed purple **Gate 3** column on the right points to [Appendix C](22_appendix-advanced-math.md) on demand.

<a name="sec-0-1-1"></a>

### 0.1.1 Sampling Theorem, Nyquist Aliasing & the Gibbs Phenomenon

#### 1. Everyday Intuition: The Stroboscopic Wagon Wheel & Human Voice Bands

You have almost certainly seen a car speeding forward on film whose wheel spokes appear to slow down, freeze, or spin backward. The wheel never reverses direction; the camera simply captures too few frames per second. When a spoke completes nearly a full rotation between two frames, your brain picks the shortest apparent motion and hallucinates slow backward rotation.

Digital audio follows the exact same geometry along time. Sound travels through air as a continuous pressure waveform $x(t_{\mathrm{c}})$ . A microphone records one voltage value every $T_s = 1 / f_s$ seconds, yielding the discrete sequence $x[n] = x(n T_s)$ . That rate $f_s$ (in $\mathrm{Hz}$ ) is the **sampling rate**: how many snapshots of the sound we capture per second.

If higher sampling rates always retain more fidelity, why do speech models not run everything at $192\ \mathrm{kHz}$ ? The answer balances human speech physics against sequence-length compute budgets:

- **Telephony speech ($8\ \mathrm{kHz}$)**: Nyquist ceiling of $4\ \mathrm{kHz}$ . It captures fundamental pitch $f_0$ (roughly $80\text{–}300\ \mathrm{Hz}$ for adults) and the first three formants $F_1\text{–}F_3$ , making vowels and most words intelligible, but it strips high-frequency fricatives like `/s/` and `/f/` so voices sound muffled.
- **Wideband ASR speech ($16\ \mathrm{kHz}$)**: Nyquist ceiling of $8\ \mathrm{kHz}$ . It preserves consonant bursts and clarity while keeping encoder sequence lengths tractable, which is why models like Whisper standardize on $16\ \mathrm{kHz}$ .
- **High-fidelity TTS & omni audio ($24\ \mathrm{kHz}$)**: Nyquist ceiling of $12\ \mathrm{kHz}$ . It naturally reproduces breath noise, sibilance, and airy vocal texture while keeping acoustic token frame rates affordable.
- **Music & studio mastering ($44.1 / 48\ \mathrm{kHz}$)**: Nyquist ceilings of $22.05 / 24\ \mathrm{kHz}$ . Both sit above the $20\ \mathrm{kHz}$ human hearing limit, leaving generous transition headroom for analog and digital anti-aliasing filters.

The **Nyquist–Shannon sampling theorem** gives the exact threshold for lossless reconstruction: if every frequency component in a continuous band-limited signal $x(t_{\mathrm{c}})$ stays strictly below the folding frequency $f_{\mathrm{nyq}} = f_s / 2$ , the discrete samples $x[n]$ preserve the entire signal without loss.

$$
f_s > 2 f_{\max}, \qquad f_{\mathrm{alias}}(f) = \left\lvert f - f_s \cdot \operatorname{round}\!\left(\frac{f}{f_s}\right) \right\rvert \tag{0-1}
$$

> **Equation Reading Card (Eq. 0-1)**
>
> - $f_s$ : sampling rate (samples per second); never confuse this with fundamental pitch $f_0$ .
> - $f_{\max}$ : highest frequency carrying signal energy. The strict inequality `>` means **sitting exactly at $f_s / 2$ is still unsafe**.
> - $\operatorname{round}(\cdot)$ : rounds to the nearest integer, shifting high frequencies to the closest integer multiple of $f_s$ around DC.
> - $f_{\mathrm{alias}}(f)$ : the aliased **apparent frequency** (in $\mathrm{Hz}$ ), which always folds back into $[0, f_s / 2]$ .

#### 2. Tiny Hand-Worked Table: Catching a High-Frequency Impostor

Suppose we fix the sampling rate at $f_s = 8000\ \mathrm{Hz}$ (folding frequency $4000\ \mathrm{Hz}$ ) and directly sample a pure high-frequency sine wave $x(t_{\mathrm{c}}) = \sin(2\pi \cdot 6500\, t_{\mathrm{c}})$ . Plugging into Eq. `(0-1)`:

$$
\frac{f}{f_s} = \frac{6500}{8000} = 0.8125 \implies \operatorname{round}(0.8125) = 1 \implies f_{\mathrm{alias}} = \lvert 6500 - 8000 \rvert = 1500\ \mathrm{Hz}
$$

On paper that looks like subtracting $8000$ once, but what actually happens at the sample points? Write down the first four samples $n = 0, 1, 2, 3$ and compare the true high-frequency wave $\sin(2\pi \cdot 6500 n / 8000)$ against an **inverted low-frequency impostor** $-\sin(2\pi \cdot 1500 n / 8000)$ :

| Sample $n$ | Time $t_n\ (\mathrm{ms})$ | True phase $\frac{6500 n}{8000} \cdot 2\pi$ | High-freq value $\sin\!\left(\frac{13\pi n}{8}\right)$ | Impostor phase $\frac{1500 n}{8000} \cdot 2\pi$ | Inverted low-freq $-\sin\!\left(\frac{3\pi n}{8}\right)$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| $0$ | $0.000$ | $0$ | $+0.000000$ | $0$ | $-0.000000$ |
| $1$ | $0.125$ | $13\pi / 8 = 2\pi - 3\pi/8$ | $-0.923880$ | $3\pi / 8$ | $-0.923880$ |
| $2$ | $0.250$ | $26\pi / 8 = 4\pi - 6\pi/8$ | $-0.707107$ | $6\pi / 8$ | $-0.707107$ |
| $3$ | $0.375$ | $39\pi / 8 = 6\pi - 9\pi/8$ | $+0.382683$ | $9\pi / 8$ | $+0.382683$ |

All four sample values match to six decimal places! No downstream algorithm—neither a deeper Transformer, nor a larger Mel filterbank, nor a stronger vocoder—can tell from these numbers alone whether the room contained a $6.5\ \mathrm{kHz}$ hiss or an inverted $1.5\ \mathrm{kHz}$ whistle. **Aliasing irreversibly destroys frequency identity at the instant of sampling**, so it must be blocked by a low-pass filter before sampling or decimation.

#### 3. Zero-Skip Folding Algebra & the $f = f_s / 2$ Boundary Check

For any positive integer $k$ , consider a high frequency $f' = k f_s \pm f$ . Because $2\pi k n$ is an exact integer multiple of $2\pi$ for every integer sample index $n$ , periodicity and even/odd symmetry yield the exact folding identities without skipping a step:

$$
\begin{aligned}
\cos\!\left(2\pi \frac{k f_s \pm f}{f_s} n\right) &= \cos\!\left(2\pi k n \pm 2\pi \frac{f}{f_s} n\right) = \cos\!\left(\pm 2\pi \frac{f}{f_s} n\right) = \cos\!\left(2\pi \frac{f}{f_s} n\right), \\
\sin\!\left(2\pi \frac{k f_s \pm f}{f_s} n\right) &= \sin\!\left(2\pi k n \pm 2\pi \frac{f}{f_s} n\right) = \sin\!\left(\pm 2\pi \frac{f}{f_s} n\right) = \pm \sin\!\left(2\pi \frac{f}{f_s} n\right)
\end{aligned}
$$

Those two lines highlight a subtlety beginners often miss: cosine components stay in phase under reflection $k f_s - f$ , whereas sine components on the minus branch (for instance, $k = 1, f' = f_s - f$ ) undergo a **phase inversion** (complex-conjugate spectral flip).

Now test the degenerate boundary $f = f_s / 2$ where the strict inequality fails. Every sample step advances the phase by exactly $\pi$ radians (half a cycle):

- For a sine wave: $\sin(\pi n) = 0$ for every integer $n = 0, 1, 2, 3, \dots$ . **The entire waveform vanishes into exact digital silence.**
- For a cosine wave: $\cos(\pi n) = (-1)^n = [+1, -1, +1, -1, \dots]$ . Worse, any initial phase shift $\phi$ collapses into $\cos(\pi n + \phi) = (-1)^n \cos\phi$ , permanently tangling phase offset $\phi$ with amplitude scaling $\cos\phi$ .

#### 4. The Gibbs Phenomenon: Why Brick-Wall Low-Pass Filters Ring

After learning about aliasing, a natural reaction is to ask: "If frequencies above $f_c = f_s / 2$ cause trouble, why not multiply the spectrum by a razor-sharp rectangular box $H_{\mathrm{ideal}}(f) = \mathbb{I}(\lvert f \rvert \le f_c)$ and zero out everything above $f_c$ instantly?"

Nature pushes back with the **Gibbs phenomenon** (time-domain ringing overshoot): a razor-sharp rectangular frequency box acts in time as convolution with an infinitely oscillating $\operatorname{sinc}$ kernel, exciting pre-ringing and post-ringing around sharp plosive steps like `/p/, /t/, /k/` (skip straight to the $8.95\%$ engineering takeaway below on pass one, or expand the integral derivation):

<details data-pdf-mode="open-compact">
<summary>📐 Optional Proof 1: Ideal Low-Pass sinc Inverse Transform & Wilbraham–Gibbs Constant Si(π) (Skippable on Pass 1)</summary>

Taking the inverse Fourier transform of a rectangular frequency box produces not a neat local bell curve, but an infinitely wide $\operatorname{sinc}$ kernel decaying slowly as $1 / \lvert t_{\mathrm{c}} \rvert$:

$$
h_{\mathrm{ideal}}(t_{\mathrm{c}}) = \int_{-f_c}^{+f_c} e^{\mathrm{j} 2\pi f t_{\mathrm{c}}}\,\mathrm{d}f = \frac{e^{\mathrm{j} 2\pi f_c t_{\mathrm{c}}} - e^{-\mathrm{j} 2\pi f_c t_{\mathrm{c}}}}{\mathrm{j} 2\pi t_{\mathrm{c}}} = 2 f_c \frac{\sin(2\pi f_c t_{\mathrm{c}})}{2\pi f_c t_{\mathrm{c}}} = 2 f_c \operatorname{sinc}(2 f_c t_{\mathrm{c}})
$$

Notice the decay rate of its tails: $\lvert h_{\mathrm{ideal}}(t_{\mathrm{c}}) \rvert \propto 1 / \lvert t_{\mathrm{c}} \rvert$ . It fades extraordinarily slowly, oscillating positive and negative forever in both directions.

Whenever speech hits a sharp transient—such as a plosive burst `/p/, /t/, /k/` modeled as a unit step $u(t_{\mathrm{c}})$ jumping from $0$ to $1$ —convolving with this ideal low-pass kernel creates **pre-ringing** before the sound starts and **post-ringing** after it arrives.

Evaluating the truncated Fourier step at its first extremum $t_{\mathrm{c}} = 1 / (2 f_c)$ gives the universal **Wilbraham–Gibbs constant**:

$$
G_{\mathrm{Gibbs}} = \frac{1}{\pi}\int_{0}^{\pi} \frac{\sin u}{u}\,\mathrm{d}u - \frac{1}{2} = \frac{\operatorname{Si}(\pi)}{\pi} - \frac{1}{2} \approx \frac{1.851937}{3.141593} - 0.5 \approx 0.08949
$$

</details>

The engineering consequence is profound: **no matter how high you raise the cutoff frequency $f_c$ or how many Fourier harmonics you keep, the first overshoot beside a step jump remains $\approx 8.95\%$ of the step height** (or $\approx 17.90\%$ peak-to-peak across a symmetric $-1 \to +1$ jump). Raising the cutoff squeezes the ringing narrower in time, yet never shrinks that $8.95\%$ spike.

This is why real anti-aliasing resamplers—such as the polyphase Kaiser-window FIR filters in `torchaudio` and `scipy`—deliberately insert a smooth **transition band** before Nyquist (for example, rolling off from $0.45 f_s$ to $0.50 f_s$ ). Smooth frequency roll-off makes the time-domain impulse response decay exponentially, eliminating audible pre-echo before plosives. By the exact same duality, §0.2.1 replaces rectangular time windows with smooth Hann tapers to suppress spectral leakage. Do not confuse this signal-processing **Gibbs phenomenon** ($\approx 8.95\%$ time-domain $\operatorname{sinc}$ ringing) with information theory's **Gibbs' inequality** ([§0.1.4](#sec-0-1-4), proving $D_{\mathrm{KL}} \ge 0$).

| Anti-Aliasing Filter Design | Transition Band (rel. to $f_s$ ) | Stopband Attenuation | Plosive Pre-Ringing Risk | Typical Use Case |
| :--- | :---: | :---: | :---: | :--- |
| Ideal brick-wall low-pass (theory) | $0$ (vertical cliff) | $\infty$ | Very high (persistent $8.95\%$ overshoot) | Analytical reference bound only |
| Steep linear-phase FIR (polyphase) | $\approx 0.05 f_s$ ($0.45 f_s \to 0.50 f_s$ ) | $\approx 80\text{–}100\ \mathrm{dB}$ | Very low, confined to milliseconds | Offline dataset resampling ($48\to 16/24\ \mathrm{kHz}$ ) |
| Low-latency min-phase IIR/FIR | Wider ($\approx 0.08\text{–}0.12 f_s$ ) | $\approx 50\text{–}70\ \mathrm{dB}$ | Nearly zero pre-ringing (mild phase warp) | Real-time full-duplex speech front-ends |

#### 5. Visual Reading Guide, Failure Boundary & Self-Check

![Figure 1: Nyquist undersampling time-domain aliasing fold-back and uniform PCM bit-depth SQNR scaling](../figures_en/fig01_ch00_sampling_aliasing.png)

*Figure 1 reading guide: the left/top panel shows how undersampling makes a fast continuous wave coincide exactly with an inverted low-frequency impostor at every sample tick; the right/bottom panel plots the uniform PCM quantization staircase and the $6.02\ \mathrm{dB/bit}$ SQNR slope. Note that each extra bit adds a constant $6.02\ \mathrm{dB}$ (roughly $4\times$ power ratio), not a simple factor of two in dB.*

**Falsifiable failure boundary**: naively downsampling $16\ \mathrm{kHz}$ speech by 2 with array slicing `wav[::2]` and no low-pass filter folds $4\text{–}8\ \mathrm{kHz}$ sibilant `/s/` energy straight back into the $0\text{–}4\ \mathrm{kHz}$ speech core as irreversible metallic buzz. Conversely, deploying an overly steep zero-transition brick-wall filter introduces faint pre-echo ringing ahead of strong plosive bursts.

> **One-Sentence Self-Check (§0.1.1)**
>
> If a $12\ \mathrm{kHz}$ recording pipeline accidentally captures a $10\ \mathrm{kHz}$ whistle without filtering, at what apparent frequency will it fold back? And why is raising the sampling rate to exactly $20\ \mathrm{kHz}$ still risky?
>
> *Hint*: $12000 - 10000 = 2000\ \mathrm{Hz}$ inverted impostor; at exactly $20\ \mathrm{kHz}$, $f = f_s / 2$ zeroes out sine waves and blinds cosine phase.

<a name="sec-0-1-2"></a>

### 0.1.2 Uniform PCM Quantization Integral Derivation, Crest Factor, Bitrate & Decibels

#### 1. Everyday Intuition: The Staircase Ruler & Zero-Silence Deadzone

Sampling decides *how often* we measure; **quantization** decides *how many digits* we keep per measurement. Mapping continuous voltages in $[-A_{\max}, +A_{\max}]$ onto $B_{\mathrm{bit}}$-bit integers resembles measuring a person's height using a staircase ruler with only $L = 2^{B_{\mathrm{bit}}}$ rungs: finer rungs mean smaller rounding remainders.

Two alignments dominate hardware design. A **mid-riser** quantizer places $0$ on a vertical cliff between two rungs, forcing absolute silence ($0.0$) to round up or down to $\pm \Delta_{\mathrm{pcm}} / 2$ and creating constant idle hiss. A **mid-tread** quantizer places $0$ in the middle of a flat step so any tiny voltage inside $[-\Delta_{\mathrm{pcm}}/2, +\Delta_{\mathrm{pcm}}/2]$ cleanly maps to `0`, preserving true silence in speech codecs.

To feel the quantization error $e = \hat{x} - x$ in your bones, trace a **`3-bit` hand example**: take full-scale amplitude $A_{\max} = 1.0$ , total levels $L = 2^3 = 8$ , and uniform step size:

$$
\Delta_{\mathrm{pcm}} = \frac{2 A_{\max}}{2^{B_{\mathrm{bit}}}} = \frac{2.0}{8} = 0.25
$$

Rounding three sample voltages to the nearest allowed mid-tread rung —specifically `-0.75` to `+0.75` in steps of `0.25` for signed 3-bit two's-complement— gives:

| Sample | True voltage $x[n]$ | Quantized $\hat{x}[n]$ | Error $e[n] = \hat{x}[n] - x[n]$ | Inside $[-\Delta_{\mathrm{pcm}}/2, +\Delta_{\mathrm{pcm}}/2]$ ? |
| :---: | :---: | :---: | :---: | :---: |
| $n = 0$ | $+0.31$ | $+0.25$ | $-0.06$ | Yes ($\lvert -0.06 \rvert \le 0.125$ ) |
| $n = 1$ | $-0.62$ | $-0.50$ | $+0.12$ | Yes (close to upper edge $+0.125$ ) |
| $n = 2$ | $+0.95$ | $+0.75$ (clipped) | $-0.20$ | **No** (exceeds top rung; hard clipping) |

The last row shows the first essential boundary: quantization error stays trapped inside the narrow $\Delta_{\mathrm{pcm}}$ box only when the signal never clips.

#### 2. Bennett's Four Assumptions & the Three-Step Definite Integral Derivation

Deriving the famous $6.02\,B_{\mathrm{bit}} + 1.76\ \mathrm{dB}$ rule rests on **Bennett's high-resolution uniform-error model**, which requires four explicit assumptions:

1. **No clipping**: every sample satisfies $\lvert x[n] \rvert \le A_{\max}$ , staying inside the quantizer range.
2. **High resolution**: bit depth is large ($B_{\mathrm{bit}} \gg 1$ ), so each step $\Delta_{\mathrm{pcm}}$ is tiny relative to full scale.
3. **Locally smooth PDF**: the signal's probability density is nearly flat across any single narrow bin $\Delta_{\mathrm{pcm}}$ .
4. **Sufficient excitation**: the waveform crosses many bins per millisecond, making the error sequence $e[n]$ approximately uncorrelated with the signal and spectrally white.

Under those four assumptions, uniform quantization noise power equals $\sigma_e^2 = \Delta_{\mathrm{pcm}}^2 / 12$ and full-scale sine power equals $P_s = A_{\max}^2 / 2$, so substituting $\Delta_{\mathrm{pcm}} = 2 A_{\max} / 2^{B_{\mathrm{bit}}}$ cancels $A_{\max}^2$ directly to yield Eq. `(0-2)` below (open the drawer for the three definite integrals):

<details data-pdf-mode="open-compact">
<summary>📐 Optional Proof 2: Uniform Noise Variance Δ²/12 & Full-Scale Sine Power Integrals (Skippable on Pass 1)</summary>

**Step 1: Define the uniform error density and verify normalization and zero mean.** Error $E$ is equally likely anywhere in $[-\Delta_{\mathrm{pcm}}/2, +\Delta_{\mathrm{pcm}}/2]$, giving constant density $p_E(e) = 1 / \Delta_{\mathrm{pcm}}$ . Its total area integrates to $\int_{-\Delta_{\mathrm{pcm}}/2}^{+\Delta_{\mathrm{pcm}}/2} \frac{1}{\Delta_{\mathrm{pcm}}}\,\mathrm{d}e = 1$ . Because $e$ is an odd function integrated over a symmetric interval around zero, the mean error is $\mathbb{E}[E] = 0$ .

**Step 2: Integrate the quantization noise variance (average power) $\sigma_e^2$ .** With zero mean, variance equals the second-moment definite integral:

$$
\sigma_e^2 = \int_{-\Delta_{\mathrm{pcm}}/2}^{+\Delta_{\mathrm{pcm}}/2} \frac{1}{\Delta_{\mathrm{pcm}}}\, e^2\,\mathrm{d}e = \frac{1}{\Delta_{\mathrm{pcm}}}\left[\frac{e^3}{3}\right]_{-\Delta_{\mathrm{pcm}}/2}^{+\Delta_{\mathrm{pcm}}/2} = \frac{1}{3\Delta_{\mathrm{pcm}}}\left(\frac{\Delta_{\mathrm{pcm}}^3}{8} - \left(-\frac{\Delta_{\mathrm{pcm}}^3}{8}\right)\right) = \frac{\Delta_{\mathrm{pcm}}^2}{12}
$$

That is the entire origin of the ubiquitous "$\Delta^2 / 12$" noise-power rule: two eighths add up to one quarter, and dividing by three produces one twelfth.

**Step 3: Integrate full-scale sine power.** Using the double-angle identity $\sin^2\theta = (1 - \cos 2\theta) / 2$, the average power of $x(t_{\mathrm{c}}) = A_{\max}\sin(2\pi f_0 t_{\mathrm{c}})$ over one period $T_0 = 1 / f_0$ is:

$$
P_s = \frac{1}{T_0}\int_{0}^{T_0} A_{\max}^2 \sin^2(2\pi f_0 t_{\mathrm{c}})\,\mathrm{d}t_{\mathrm{c}} = \frac{A_{\max}^2}{2 T_0}\int_{0}^{T_0} \left(1 - \cos(4\pi f_0 t_{\mathrm{c}})\right)\,\mathrm{d}t_{\mathrm{c}} = \frac{A_{\max}^2}{2}
$$

The $\cos(4\pi f_0 t_{\mathrm{c}})$ term integrates to zero over two complete cycles, leaving $A_{\max}^2 / 2$ .

</details>

Plugging $P_s = A_{\max}^2 / 2$ and $\sigma_e^2 = \Delta_{\mathrm{pcm}}^2 / 12$ into the decibel SQNR definition cancels $A_{\max}^2$ cleanly:

$$
\mathrm{SQNR}_{\mathrm{dB}} = 10\log_{10}\!\left(\frac{P_s}{\sigma_e^2}\right) = 10\log_{10}\!\left(\frac{A_{\max}^2 / 2}{(4 A_{\max}^2 / 2^{2 B_{\mathrm{bit}}}) / 12}\right) = 10\log_{10}\!\left(\frac{3}{2}\cdot 2^{2 B_{\mathrm{bit}}}\right) \approx 6.0206\,B_{\mathrm{bit}} + 1.7609 \tag{0-2}
$$

> **Equation Reading Card (Eq. 0-2)**
>
> - $20\log_{10}(2) \approx 6.0206\ \mathrm{dB}$ : every extra bit halves the step size, quarters the quantization noise power, and adds roughly $6.02\ \mathrm{dB}$ of SQNR.
> - $10\log_{10}(3/2) \approx 1.7609\ \mathrm{dB}$ : holds specifically for a full-scale sine wave whose peak-to-RMS ratio is $\sqrt{2}$ ($3.01\ \mathrm{dB}$ crest factor).
> - **Degenerate cases where Eq. (0-2) fails**: at very low bit depths (`1-bit` or `2-bit`), during digital silence, or under heavy clipping, Bennett's four assumptions break down completely.

Plugging common bit depths into Eq. `(0-2)` reveals the scaling ladder directly:

| Bit Depth $B_{\mathrm{bit}}$ | Total Levels $2^{B_{\mathrm{bit}}}$ | Normalized Step $\Delta_{\mathrm{pcm}}$ (on $[-1, 1]$ ) | Theoretical Sine SQNR ($\mathrm{dB}$ ) | Typical Audio Role |
| :---: | :---: | :---: | :---: | :--- |
| `3-bit` | $8$ | $0.25000000$ | $19.82$ | Hand-worked demo & coarse staircase reference |
| `4-bit` | $16$ | $0.12500000$ | $25.84$ | Audition clip `ch00_pcm_4bit_quant.wav` |
| `8-bit` | $256$ | $0.00781250$ | $49.93$ | Legacy telephony (often paired with $\mu$-law companding) |
| `16-bit` | $65{,}536$ | $0.00003052$ | $98.09$ | Standard uncompressed ASR / TTS / CD mastering |
| `24-bit` | $16{,}777{,}216$ | $0.00000012$ | $146.26$ | Studio capture with generous headroom |

**Practical note on dither**: when down-converting studio recordings from `24-bit` to `16-bit`, quiet tails smaller than $\Delta_{\mathrm{pcm}}$ suffer correlated truncation distortion that sounds like sputtering metallic buzz. Engineers intentionally add tiny triangular-PDF random noise (TPDF dither) before rounding, trading harmonic distortion for a smooth, nearly inaudible white noise floor.

#### 3. Speech Crest Factor, Headroom Budget & Bitrate Comparison

Natural human speech is not a steady sine wave; it alternates between quiet pauses, gentle fricatives, and sudden vowel bursts. We measure that peakiness with the **crest factor**: $\mathrm{CF}_{\mathrm{dB}} = 20\log_{10}(A_{\mathrm{peak}} / A_{\mathrm{rms}})$ .

A pure sine wave has a crest factor of only $3.01\ \mathrm{dB}$ , whereas natural speech typically spans $12\text{–}18\ \mathrm{dB}$ . Because engineers also pull average levels down so loud plosives never smash into `0 dBFS`, real speech effective SNR shrinks linearly with crest factor:

- At $\mathrm{CF} = 12\ \mathrm{dB}$ : `16-bit` PCM delivers roughly $98.09 + (3.01 - 12.0) \approx 89.10\ \mathrm{dB}$ SNR, or $\approx 14.51$ effective bits (ENOB).
- At $\mathrm{CF} = 15\ \mathrm{dB}$ : real speech SNR drops to $\approx 86.10\ \mathrm{dB}$ ($\approx 14.01$ ENOB).
- At $\mathrm{CF} = 18\ \mathrm{dB}$ : real speech SNR drops to $\approx 83.10\ \mathrm{dB}$ ($\approx 13.51$ ENOB).

That is why field recorders and studios love `24-bit` PCM ($146.26\ \mathrm{dB}$ ceiling): not to surpass human ears, but to let peaks hover safely around `-18 dBFS` so sudden laughter never clips while leaving more than `18` clean effective bits underneath.

The table below compares raw PCM formats against the neural audio codecs featured throughout this book, using binary storage units (`MiB/hr`):

| Audio Format / Codec | Sample Rate $f_s$ | Channels & Precision / Frame Rate | Bitrate (kbps) | Storage ($\mathrm{MiB/hr}$ ) | Typical Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Telephony PCM equiv. | $8\ \mathrm{kHz}$ | Mono, `8-bit` | $64.0$ | $27.47$ | Legacy narrowband baseline |
| Standard ASR PCM | $16\ \mathrm{kHz}$ | Mono, `16-bit` | $256.0$ | $109.86$ | Whisper & speech encoder input |
| TTS / Omni PCM | $24\ \mathrm{kHz}$ | Mono, `16-bit` | $384.0$ | $164.79$ | High-fidelity vocoder target |
| CD Stereo PCM | $44.1\ \mathrm{kHz}$ | Stereo, `16-bit` | $1411.2$ | $605.62$ | Music distribution & mastering |
| Pro Mono Studio PCM | $48\ \mathrm{kHz}$ | Mono, `24-bit` | $1152.0$ | $494.38$ | High-headroom studio capture |
| Mimi (8-layer RVQ, ref.) | $24\ \mathrm{kHz}$ | $12.5\ \mathrm{Hz} \times 8 \times 11\ \mathrm{bit}$ | $1.1$ | $\approx 0.47$ | Moshi full-duplex acoustic tokens |
| GLM-4-Voice (single code) | $16\ \mathrm{kHz}$ | $12.5\ \mathrm{Hz} \times 1 \times 14\ \mathrm{bit}$ | $0.175$ | $\approx 0.08$ | Ultra-low-bitrate speech LLM |

#### 4. Decibels & the Jensen Averaging Trap (Hand Check)

Decibels compress ratios spanning many orders of magnitude into simple addition and subtraction. **Power ratios** $P / P_0$ use $10\log_{10}(P / P_0)$ ; **amplitude ratios** $A / A_0$ use $20\log_{10}(A / A_0)$ because power scales with squared amplitude ($P \propto A^2$ ), pulling the exponent `2` out front:

$$
\mathrm{SNR}_{\mathrm{dB}} = 10\log_{10}\!\left(\frac{P_{\mathrm{signal}}}{P_{\mathrm{noise}}}\right) = 20\log_{10}\!\left(\frac{A_{\mathrm{rms,sig}}}{A_{\mathrm{rms,noise}}}\right) \tag{0-3}
$$

One of the most common evaluation bugs is **averaging dB numbers directly**. Because $\log_{10}(\cdot)$ is strictly concave, Jensen's inequality guarantees that the arithmetic mean of logs underestimates the log of the true average power ratio. Check a two-clip example in your head:

- Clip A has $\mathrm{SNR} = 0\ \mathrm{dB}$ (linear ratio $10^0 = 1$ ); Clip B has $\mathrm{SNR} = 20\ \mathrm{dB}$ (linear ratio $10^2 = 100$ ).
- **Wrong (averaging dB directly)**: $(0 + 20) / 2 = 10.00\ \mathrm{dB}$ .
- **Right (average linear power first)**: $(1 + 100) / 2 = 50.50 \implies 10\log_{10}(50.50) \approx 17.03\ \mathrm{dB}$ .

That is a massive **$7.03\ \mathrm{dB}$** error! Always average MSE, noise power, or spectral energy in the linear domain first, converting back to decibels only as the final display step.

#### 5. Four-Clip Listening Guide & Self-Check

Put on headphones and audition the four deterministically generated `.wav` files below in order, turning the equations into auditory memory:

1. **Clean baseline ($16\ \mathrm{kHz}$ )**: [ch00_alias_clean_16k.wav](../codes/chapters/ch00/audio/ch00_alias_clean_16k.wav) — crisp high harmonics with no fold-back artifacts.
2. **Undersampled alias ($4\ \mathrm{kHz}$ fold-back)**: [ch00_alias_folded_4k.wav](../codes/chapters/ch00/audio/ch00_alias_folded_4k.wav) — notice how high-frequency energy folds down into an eerie low-pitched impostor tone.
3. **Fine quantization (`16-bit` PCM)**: [ch00_pcm_16bit.wav](../codes/chapters/ch00/audio/ch00_pcm_16bit.wav) — $\approx 98.09\ \mathrm{dB}$ theoretical SQNR; the noise floor is effectively inaudible.
4. **Coarse quantization (`4-bit` PCM)**: [ch00_pcm_4bit_quant.wav](../codes/chapters/ch00/audio/ch00_pcm_4bit_quant.wav) — only $16$ levels ($\approx 25.84\ \mathrm{dB}$ SQNR); listen to the sandy granular hiss riding every fading tail.

> **One-Sentence Self-Check (§0.1.2)**
>
> Dropping a recording from `16-bit` to `8-bit` amplifies quantization noise power by roughly what factor? And why can we not average two clips' `dB` scores directly?
>
> *Hint*: losing 8 bits drops SQNR by $\approx 48.16\ \mathrm{dB}$, multiplying noise power by $2^{16} = 65{,}536$ ; decibels are logarithmic, so averages belong in linear power space.

<a name="sec-0-1-3"></a>

### 0.1.3 Vector Dot Product, Cosine Similarity & Half-Precision Stable Softmax

#### 1. Everyday Intuition: Projection Length vs. Angle

Once audio frames and text tokens enter a neural network, each element becomes a high-dimensional list of numbers—a **vector** $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$ . Deep learning measures similarity in two ways: the **dot product** (sensitive to both angle and vector norm) and **cosine similarity** (purely angular, invariant to positive scaling):

$$
\langle \mathbf{u}, \mathbf{v} \rangle = \sum_{i=1}^{d} u_i v_i = \lVert \mathbf{u} \rVert_2 \lVert \mathbf{v} \rVert_2 \cos\theta, \qquad \operatorname{sim}(\mathbf{u}, \mathbf{v}) = \frac{\langle \mathbf{u}, \mathbf{v} \rangle}{\lVert \mathbf{u} \rVert_2 \lVert \mathbf{v} \rVert_2} \tag{0-4}
$$

Test this on a 2D toy example: fix $\mathbf{u} = [3, 4]^\top$ (norm $\sqrt{3^2+4^2}=5$ ), and compare $\mathbf{v}_1 = [6, 8]^\top$ (same direction, twice as long, norm $10$ ) against $\mathbf{v}_2 = [4, 3]^\top$ (same norm $5$ , slightly rotated):

- $\mathbf{u}$ vs $\mathbf{v}_1$ : dot product $= 3\times 6 + 4\times 8 = 50$ ; cosine similarity $= 50 / (5 \times 10) = 1.0000$ .
- $\mathbf{u}$ vs $\mathbf{v}_2$ : dot product $= 3\times 4 + 4\times 3 = 24$ ; cosine similarity $= 24 / (5 \times 5) = 0.9600$ .

**This distinction foreshadows two major themes later in the book**: first, in Chapter 1's "Voice Tax" analysis, inflating hidden-state or classifier-head norms amplifies dot-product logits even when angular alignment never improves; second, in Chapter 14's speaker-cloning metric `SIM-o`, dividing by both norms removes loudness bias so similarity reflects pure timbre direction.

#### 2. IEEE-754 Half-Precision Survival Guide: Why Naive Softmax Explodes to `NaN`

A model's final linear layer outputs raw scores (logits) $\mathbf{z} \in \mathbb{R}^V$ , which Softmax turns into a probability vector summing to 1. On paper $e^{z_i} / \sum_j e^{z_j}$ looks harmless, but finite-precision GPU hardware overflows $e^z$ alarmingly fast:

| Format | Bit Layout (sign-exp-mantissa) | Largest Finite Positive | `exp(z)` Overflow $\ln(\text{max})$ | `float32` Normal / Subnormal Underflow | Typical Role |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `float16` (FP16) | `1 - 5 - 10` | $65{,}504$ | $\approx 11.0899$ | Underflows to `0` aggressively | Fast inference (overflow-prone) |
| `bfloat16` (BF16) | `1 - 8 - 7` | $\approx 3.39 \times 10^{38}$ | $\approx 88.7189$ | Coarse mantissa precision | Default modern LLM training |
| `float32` (FP32) | `1 - 8 - 23` | $\approx 3.40 \times 10^{38}$ | $\approx 88.7228$ | Normal $-87.34$ ; subnormal zero $-103.97$ | Safe Softmax / loss accumulation |

Stare at that `float16` ceiling: if a single logit creeps up to $z_i = 12$ , `exp(12) ≈ 162,755` immediately exceeds $65{,}504$ and turns into `Inf`, turning `Inf / Inf` into `NaN` across the entire backward pass!

#### 3. Zero-Skip Derivation: Max-Shift Softmax & LogSumExp

The fix is both simple and exact: **multiply numerator and denominator by the constant $e^{-m}$**, where $m = \max_j z_j$ is the largest entry, while optionally including a temperature $T_{\mathrm{temp}} > 0$ to sharpen or flatten the distribution:

$$
p_i = \frac{e^{z_i / T_{\mathrm{temp}}}}{\sum_{j=1}^{V} e^{z_j / T_{\mathrm{temp}}}} = \frac{e^{(z_i - m) / T_{\mathrm{temp}}}}{\sum_{j=1}^{V} e^{(z_j - m) / T_{\mathrm{temp}}}}, \qquad \operatorname{LSE}(\mathbf{z}) = m + \ln\!\left(\sum_{j=1}^{V} e^{z_j - m}\right) \tag{0-5}
$$

Three properties make Eq. `(0-5)` rock-solid on real GPUs:

1. **Zero overflow**: every index satisfies $z_j - m \le 0$ , so every exponential term $e^{z_j - m}$ lies strictly inside $(0, 1]$ and can never exceed `1.0`.
2. **Zero division by zero**: at least one index $j^*$ achieves $z_{j^*} = m$ , contributing exactly $e^0 = 1$ to the denominator. The sum is therefore guaranteed $\ge 1.0$ , ruling out `0 / 0 = NaN`.
3. **Direct log-probabilities**: cross-entropy training really wants $\ln p_i$ . Computing `log(softmax(z))` risks underflowing tiny probabilities to `0` and hitting `log(0) = -Inf`. Using the identity $\ln p_i = z_i - \operatorname{LSE}(\mathbf{z})$ skips that round-trip completely.

Check both temperature limits for $T_{\mathrm{temp}}$ (assuming scaling happens before shifting):

- As $T_{\mathrm{temp}} \to 0^+$ : if a unique maximum $z_{i^*}$ exists, all other exponents $(z_j - z_{i^*}) / T_{\mathrm{temp}} \to -\infty$ and the distribution collapses to deterministic one-hot (greedy decoding). If $k$ indices tie for the maximum, each tie receives exact probability $1 / k$ .
- As $T_{\mathrm{temp}} \to +\infty$ : every ratio $(z_j - m) / T_{\mathrm{temp}} \to 0$ , so every exponential approaches $1$ and the distribution flattens to uniform $p_i = 1 / V$ (maximum uncertainty).

Evaluating our anchor logits $\mathbf{z} = [2.0, 1.0, 0.0]^\top$ across temperatures illustrates the smooth transition toward maximum entropy ($\ln 3 \approx 1.0986\ \mathrm{nats}$ ):

| Temperature $T_{\mathrm{temp}}$ | $p_0$ (top logit) | $p_1$ (middle) | $p_2$ (lowest) | Entropy $H(\mathbf{p})\ (\mathrm{nats})$ | Decoding Intuition |
| :---: | :---: | :---: | :---: | :---: | :--- |
| $0.25$ | $0.9817$ | $0.0180$ | $0.0003$ | $0.0930$ | Nearly greedy argmax |
| $0.50$ | $0.8668$ | $0.1173$ | $0.0159$ | $0.4411$ | Common low-temp TTS regime |
| $1.00$ | $0.6652$ | $0.2447$ | $0.0900$ | $0.8324$ | Unscaled baseline Softmax |
| $2.00$ | $0.5065$ | $0.3072$ | $0.1863$ | $1.0202$ | Noticeably flatter, more diverse |
| $4.00$ | $0.4192$ | $0.3265$ | $0.2543$ | $1.0781$ | Approaching uniform ($\approx 1/3$ ) |

#### 4. The Large-Vocabulary Accumulator Trap & Self-Check

Even with max-shifting enabled, omni-modal language models face a subtle second overflow trap. Unified text-plus-audio vocabularies (as in Qwen2.5-Omni) routinely reach $V \approx 152{,}000$ . Near initialization when logits are nearly tied, every shifted term sits near $e^{z_j - m} \approx 1.0$ . If the denominator reduction accumulates inside `float16`, the running sum punches straight through `65,504` around item `65,505` and overflows to `Inf`!

**Engineering rule**: regardless of whether the Transformer backbone runs in `float16` or `bfloat16`, always promote Softmax denominator sums, LogSumExp, and cross-entropy reductions to `float32` (matching PyTorch's `F.cross_entropy` default).

> **One-Sentence Self-Check (§0.1.3)**
>
> Given logits `[100.0, 99.0, 98.0]`, why does naive `exp(z)` fail? After subtracting `m = 100.0`, is the resulting Softmax distribution identical to `[2.0, 1.0, 0.0]`?
> (Hint: `exp(100)` overflows in both FP16 and FP32; subtracting the max produces `[0, -1, -2]` in both cases, yielding identical probabilities.)

<a name="sec-0-1-4"></a>

### 0.1.4 Surprise, Entropy, Cross-Entropy, Gibbs' Inequality & Asymmetric KL

#### 1. Everyday Intuition: How Many Yes/No Questions to Guess the Weather?

Information theory measures how unexpected an event is through **surprise** (self-information): $I(x) = -\ln p(x)$ measured in `nats`; using $\log_2$ yields `bits`, where $1\ \mathrm{nat} = 1 / \ln 2 \approx 1.4427\ \mathrm{bits}$ and $1\ \mathrm{bit} = \ln 2 \approx 0.6931\ \mathrm{nats}$ .

If a desert forecast predicts sunny weather with $p = 0.99$ , sunshine delivers virtually zero surprise: $-\log_2(0.99) \approx 0.0145\ \mathrm{bits}$ . If it predicts a blizzard with $p = 0.01$ , actual snow carries huge surprise: $-\log_2(0.01) \approx 6.6439\ \mathrm{bits}$ .

Averaging true surprise under the true distribution $\mathbf{p}$ defines **entropy** $H(\mathbf{p})$ . Scoring surprise using a model distribution $\mathbf{q}$ while averaging over true draws from $\mathbf{p}$ gives **cross-entropy** $H(\mathbf{p}, \mathbf{q})$ . Their extra wasted gap is the **KL divergence** (relative entropy):

$$
H(\mathbf{p}) = -\sum_{i} p_i \ln p_i, \qquad H(\mathbf{p}, \mathbf{q}) = -\sum_{i} p_i \ln q_i, \qquad D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q}) = \sum_{i} p_i \ln\frac{p_i}{q_i} = H(\mathbf{p}, \mathbf{q}) - H(\mathbf{p}) \tag{0-6}
$$

> **Equation Reading Card (Eq. 0-6)**
>
> - $H(\mathbf{p})$ depends only on the data distribution itself and stays constant during training, so **minimizing cross-entropy $H(\mathbf{p}, \mathbf{q})$ has the exact same gradient as minimizing KL divergence $D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q})$**.
> - By convention $0 \ln 0 = 0$ : outcomes that never happen contribute zero to the sum.
> - The double bar $\parallel$ signals **directionality**: in general, $D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q}) \neq D_{\mathrm{KL}}(\mathbf{q} \parallel \mathbf{p})$ .

#### 2. Complete Geometric & Algebraic Proof of Gibbs' Inequality

Why can KL divergence never dip below zero, no matter how badly a model guesses? That fundamental result is **Gibbs' inequality**: $D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q}) \ge 0$ , with equality if and only if $\mathbf{p} = \mathbf{q}$ . Although both honor physicist J. W. Gibbs, it is completely distinct from [§0.1.1](#sec-0-1-1)'s **Gibbs phenomenon** ($\approx 8.95\%$ Fourier step-truncation overshoot).

Geometrically, non-negativity follows because the concave curve $\ln u$ never rises above its tangent line $y = u - 1$ at $u = 1$ (expand the three-step proof below, or continue straight to Anchor Calculation 0-1):

<details data-pdf-mode="open-compact">
<summary>📐 Optional Proof 3: Proving Gibbs' Inequality via the Tangent Bound ln u ≤ u - 1 (Skippable on Pass 1)</summary>

Draw the natural logarithm $y = \ln u$ ($u > 0$ ) and its tangent line at $u = 1$ in three steps:

- **Step 1 (tangent line at $u = 1$)**: the derivative is $(\ln u)' = 1 / u$ . At $u = 1$ we have value $\ln 1 = 0$ and slope $1 / 1 = 1$ , giving the tangent line $y = u - 1$ .
- **Step 2 (prove $\ln u$ never rises above its tangent)**: define $g(u) = (u - 1) - \ln u$ . Its derivative $g'(u) = 1 - 1 / u$ is strictly negative on $(0, 1)$ and strictly positive on $(1, \infty)$ , making $u = 1$ the unique global minimum with $g(1) = 0$ (equality holds if and only if $u = 1$):

$$
\ln u \le u - 1 \quad (\forall u > 0)
$$

- **Step 3 (substitute $u_i = q_i / p_i$)**: let $S = \{i : p_i > 0\}$ be the positive support of $\mathbf{p}$ . If any $i \in S$ has $q_i = 0$ , then $-p_i \ln q_i = +\infty$ and KL is trivially non-negative. Assuming $q_i > 0$ throughout $S$ , apply the tangent bound to negative KL divergence:

$$
-D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q}) = \sum_{i \in S} p_i \ln\!\left(\frac{q_i}{p_i}\right) \le \sum_{i \in S} p_i \left(\frac{q_i}{p_i} - 1\right) = \sum_{i \in S} q_i - \sum_{i \in S} p_i = \sum_{i \in S} q_i - 1 \le 1 - 1 = 0
$$

Multiplying both sides by $-1$ flips the sign to yield $D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q}) \ge 0$ . Equality requires $q_i = p_i$ for every $i \in S$ together with $\sum_{i \in S} q_i = 1$ , i.e., $\mathbf{p} = \mathbf{q}$ .

</details>

#### 3. Anchor Calculation 0-1: From Logits to Cross-Entropy & Perplexity

Reuse the standard anchor vector $\mathbf{z} = [2.0, 1.0, 0.0]^\top$ from §0.1.3, assuming class 0 is the ground truth (one-hot $\mathbf{p} = [1, 0, 0]^\top$ ). Tracing every intermediate number:

- Max-shift: $m = 2.0$ , shifted logits $\mathbf{z} - m = [0.0, -1.0, -2.0]^\top$ .
- Shifted sum: $Z = e^0 + e^{-1} + e^{-2} = 1 + 0.367879 + 0.135335 = 1.503215$ .
- Softmax output: $\mathbf{q} = [0.665241, 0.244728, 0.090031]^\top$ (summing to $1.000000$ ).
- Cross-entropy loss: $\mathrm{CE} = -\ln q_0 = \ln Z = \ln(1.503215) = 0.407606\ \mathrm{nats}$ ($0.588051\ \mathrm{bits}$ ).
- **Perplexity (PPL)**: $\mathrm{PPL} = e^{\mathrm{CE}} = e^{0.407606} = 1.503215$ , meaning the model's average uncertainty equals guessing uniformly among roughly 1.50 equally likely tokens.

#### 4. Asymmetric KL Hand-Worked Table: Why SFT Covers Mass While RL Locks a Mode

Real speech prosody and pronunciation are often **multimodal**: more than one acoustic rendering is completely valid. Consider a 3-token ground-truth distribution $\mathbf{p} = [0.50, 0.40, 0.10]^\top$ , whose entropy is:

$$
H(\mathbf{p}) = -(0.50\ln 0.50 + 0.40\ln 0.40 + 0.10\ln 0.10) \approx 0.9433\ \mathrm{nats}
$$

Compare two candidate approximations: a **broad mass-covering** model $\mathbf{q}_{\mathrm{broad}} = [0.40, 0.40, 0.20]^\top$ and a **collapsed mode-seeking** model $\mathbf{q}_{\mathrm{sharp}} = [0.98, 0.01, 0.01]^\top$ :

| Candidate $\mathbf{q}$ | Cross-Entropy $H(\mathbf{p}, \mathbf{q})$ | Forward KL $D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q})$ | Reverse KL $D_{\mathrm{KL}}(\mathbf{q} \parallel \mathbf{p})$ | Model Entropy $H(\mathbf{q})$ | Behavioral Signature |
| :---: | :---: | :---: | :---: | :---: | :--- |
| $\mathbf{q}_{\mathrm{broad}} = [0.40, 0.40, 0.20]^\top$ | $0.9856$ | **$0.0423$** | **$0.0494$** | $1.0549$ | **Covers all valid modes** (zero-avoiding) |
| $\mathbf{q}_{\mathrm{sharp}} = [0.98, 0.01, 0.01]^\top$ | $2.3127$ | **$1.3693$** | **$0.5996$** | $0.1119$ | **Locks primary mode** (mode-seeking) |

Look at the dramatic asymmetry across the two KL columns. Under **forward KL** (maximum-likelihood SFT), putting only $q_1 = 0.01$ on a real mode $p_1 = 0.40$ injects a penalty of $0.40\ln(40) \approx 1.4756$ , blowing forward KL up to `1.3693`—**over 32× worse** than the broad model! SFT is therefore forced to cover every plausible prosody (mass-covering), occasionally averaging two incompatible pronunciations into slurred hybrids.

Under **reverse KL** (used in RL alignment and select distillation objectives), the sum is weighted by the model's own samples $\mathbf{q}$ . As long as the sharper policy avoids sampling low-probability garbage, it escapes catastrophic penalties on ignored modes—which is why audio RL alignment (GRPO / DiffRO in Chapter 10) helps models commit cleanly to one crisp, natural speaking style.

**Numerical implementation note**: never compute KL divergence or cross-entropy with raw `p * log(p / q)`. Whenever a small entry in `q` underflows to `0.0`, division by zero or `log(0)` contaminates the entire backward pass with `Inf` or `NaN`. In PyTorch, always compute in log-probability space via `p * (log_p - log_q)` or `torch.nn.functional.kl_div` fed by `log_softmax` outputs, matching the stability rules from §0.1.3.

> **One-Sentence Self-Check (§0.1.4)**
>
> In multimodal SFT, why does assigning near-zero probability to a rare valid pronunciation trigger a far harsher forward-KL penalty than assigning `0.1` probability to an impossible token?
> (Hint: forward KL weights $\ln(p_i / q_i)$ by the true $p_i$ ; whenever $p_i > 0$ and $q_i \to 0^+$ , that term diverges to $+\infty$ , whereas $p_i = 0$ terms have zero weight.)

<a name="sec-0-2"></a>

## 0.2 Gate 1B: Time–Frequency Analysis, Causal Conv Receptive Fields, Attention & 1D RoPE

Having passed Gate 1A (`§0.1`: waveform discretization, sampling, and quantization), we now know how continuous acoustic pressure from a microphone turns into a sequence of discrete numbers sampled at `16 kHz` or `24 kHz`. Yet a large language model (LLM) cannot directly consume tens of thousands of raw samples every second. Long raw sequences immediately hit the quadratic compute and memory wall of self-attention, and any single instantaneous amplitude sample carries almost no standalone semantic meaning.

Gate 1B bridges that gap by assembling the six progressive mathematical pillars connecting raw audio waveforms to modern sequence models. We begin with complex phasors, the short-time Fourier transform (STFT), and Hann window reconstruction (`§0.2.1`); move to Mel filterbank matrix projection and logarithmic compression (`§0.2.2`); and derive 1D causal dilated convolutional receptive fields alongside the full Mimi encoder cascade (`§0.2.3`). From there, the remainder of Gate 1B develops scaled dot-product attention and grouped-query attention (`§0.2.4`), 1D rotary position embeddings (`§0.2.5`), and minimal sequential decision-making with importance sampling (`§0.2.6`, preparing the ground for reinforcement learning and preference alignment).

This unit focuses on the first three pillars (`§0.2.1` through `§0.2.3`). As you work through every derivation and numerical example, keep one unifying question in front of you: **why must each stage intentionally discard a specific type of information, or fold a chunk of the time axis into fewer tokens?** Once that design trade-off clicks, every hyperparameter in later chapters—Whisper's Mel front-end, EnCodec and Mimi acoustic codecs, and streaming full-duplex latency budgets—becomes transparent and auditable by hand.

<a name="sec-0-2-1"></a>

### 0.2.1 Complex Phasors, 4-Point DFT Hand Trace, Time–Frequency Uncertainty & Hann NOLA / COLA Reconstruction

#### Step 1: Intuition — Why Must Frequency Measurement Use Both Cosine and Negative Sine?

When beginners first encounter the imaginary unit $\mathrm{j}=\sqrt{-1}$ inside the discrete Fourier transform (DFT), it often feels like an arbitrary mathematical hurdle. In reality, it serves one very concrete geometric job: **it creates a pointer spinning at constant speed around the unit circle so we can measure whether a waveform contains energy spinning at the same rate.**

By Euler's formula, a rotating frequency pointer is written as $e^{-\mathrm{j}\theta} = \cos\theta - \mathrm{j}\sin\theta$. The real component $\cos\theta$ is an even function, while the imaginary component $-\sin\theta$ is an odd function separated from cosine by exactly $90^\circ$ ($\pi/2$ radians). Why place two orthogonal rulers on the circle instead of measuring with cosine alone?

Suppose you want to detect the energy of a pure sine wave $\sin(2\pi f_0 t)$. If you multiply it pointwise against a same-frequency cosine $\cos(2\pi f_0 t)$ and sum over one full period, the positive and negative halves cancel identically, yielding zero! In other words, **shifting a signal by just a quarter cycle makes a cosine-only detector completely blind.** By pairing cosine (real) and negative sine (imaginary) as two perpendicular axes, the squared length (magnitude squared) of the projection stays strictly invariant to time shifts, while the angle (phase) faithfully records exactly how far the wave was shifted.

#### Step 2: Standard Definition of the Short-Time Fourier Transform (STFT)

Real speech lasts seconds or minutes, alternating rapidly across vowels, consonants, and silence. Applying a single DFT across an entire utterance tells you *which* frequencies appeared somewhere in the recording, but erases *when* each frequency occurred. The solution is to lay a sliding window function $w[m]$ of length $N_{\mathrm{win}}$ over the signal, advance it by hop size $H$ samples per frame, and take an $N_{\mathrm{fft}}$-point DFT ($N_{\mathrm{fft}} \ge N_{\mathrm{win}}$) of each local slice.

Let $x[n]$ denote the discrete waveform, $w[m]$ ($0 \le m < N_{\mathrm{win}}$) the window, $\ell \in \{0, 1, \dots, L-1\}$ the STFT frame index, and $k \in \{0, 1, \dots, N_{\mathrm{fft}}-1\}$ the frequency bin index. The standard discrete STFT is defined as:

$$
X[\ell, k] = \sum_{m=0}^{N_{\mathrm{win}}-1} x[\ell H + m] \, w[m] \, e^{-\mathrm{j}\frac{2\pi}{N_{\mathrm{fft}}} k m}, \qquad k = 0, \dots, N_{\mathrm{fft}}-1 \tag{0-7}
$$

Two index conventions in Eq. `(0-7)` deserve close attention because they prevent constant confusion across the book: we reserve $\ell$ strictly for the STFT time-frame index, whereas neural-network layer depth always uses italic $l \in \{1, \dots, L_{\mathrm{lyr}}\}$. Note also that $N_{\mathrm{fft}}$ may exceed $N_{\mathrm{win}}$ (zero-padding). Zero-padding interpolates a denser frequency grid (smaller bin spacing $\Delta f_{\mathrm{bin}} = f_s / N_{\mathrm{fft}}$), which makes spectrogram plots look smoother, yet **it does not improve the physical ability to separate two closely spaced spectral lines**—true Rayleigh resolution remains governed by the active window duration $N_{\mathrm{win}} / f_s$.

To make the tensor dimensions concrete, take `10 s` of `16 kHz` audio ($N = 160{,}000$ samples) with $N_{\mathrm{win}} = 400$, $N_{\mathrm{fft}} = 512$, and hop $H = 160$. With PyTorch's default `center=True` (padding $N_{\mathrm{fft}}/2 = 256$ samples on each end), the STFT emits $L = 1 + \lfloor 160{,}000 / 160 \rfloor = 1{,}001$ frames; with `center=False`, it emits $L = 1 + \lfloor (160{,}000 - 512) / 160 \rfloor = 997$ frames. Because the waveform is real, the one-sided complex spectrogram tensor has shape `[257, 1001]` or `[257, 997]`.

#### Step 3: Complete 4-Point DFT Hand Trace (Phase Rotation & Conjugate Symmetry)

To strip away all abstraction from Eq. `(0-7)`, set the window to an all-ones rectangular window and choose the smallest nontrivial even size, $N_{\mathrm{fft}} = 4$. The fundamental twiddle factor is $W_4 = e^{-\mathrm{j}2\pi/4} = e^{-\mathrm{j}\pi/2} = -\mathrm{j}$. Its successive powers step clockwise around the unit circle in $90^\circ$ increments: $W_4^0 = 1$, $W_4^1 = -\mathrm{j}$, $W_4^2 = -1$, and $W_4^3 = \mathrm{j}$. Written as a matrix-vector product, the 4-point DFT is:

$$
\begin{bmatrix} X[0] \\ X[1] \\ X[2] \\ X[3] \end{bmatrix}
=
\begin{bmatrix}
1 & 1 & 1 & 1 \\
1 & -\mathrm{j} & -1 & \mathrm{j} \\
1 & -1 & 1 & -1 \\
1 & \mathrm{j} & -1 & -\mathrm{j}
\end{bmatrix}
\begin{bmatrix} x[0] \\ x[1] \\ x[2] \\ x[3] \end{bmatrix}
$$

Now plug in two 4-sample toy signals that differ only by a quarter-cycle circular shift: $x = [1, 0, -1, 0]^\top$ (cosine-aligned) and $x_{\mathrm{shift}} = [0, 1, 0, -1]^\top$ (sine-aligned):

$$
\begin{aligned}
x = [1, 0, -1, 0]^\top \implies X &= \begin{bmatrix} 1 + 0 - 1 + 0 \\ 1 + 0 + 1 + 0 \\ 1 - 0 - 1 - 0 \\ 1 + 0 + 1 + 0 \end{bmatrix} = \begin{bmatrix} 0 \\ 2 \\ 0 \\ 2 \end{bmatrix}, \\
x_{\mathrm{shift}} = [0, 1, 0, -1]^\top \implies X_{\mathrm{shift}} &= \begin{bmatrix} 0 + 1 + 0 - 1 \\ 0 - \mathrm{j} + 0 - \mathrm{j} \\ 0 - 1 + 0 + 1 \\ 0 + \mathrm{j} + 0 + \mathrm{j} \end{bmatrix} = \begin{bmatrix} 0 \\ -2\mathrm{j} \\ 0 \\ 2\mathrm{j} \end{bmatrix}
\end{aligned}
$$

Pause for ten seconds and read off the three foundational laws of Fourier analysis directly from those four numbers:

- **Shift invariance of magnitude**: At bin $k=1$, both waveforms produce the exact same magnitude: $\lvert X[1] \rvert = \lvert 2 \rvert = 2$ and $\lvert X_{\mathrm{shift}}[1] \rvert = \lvert -2\mathrm{j} \rvert = 2$. All energy lands cleanly in bin 1 (one quarter of the sampling rate, or half the Nyquist frequency).
- **Phase encodes time alignment**: Shifting the input right by $1$ sample (a quarter period) rotates the complex output clockwise from $+2$ on the positive real axis to $-2\mathrm{j}$ on the negative imaginary axis—moving $\angle X[1]$ from $0$ to $-\pi/2$. Had we kept only the real part, the shifted signal's energy at $k=1$ would have vanished to zero.
- **Conjugate symmetry for real signals**: Because both inputs are purely real, $X[3] = X^*[1]$ holds identically ($2 = 2^*$ and $2\mathrm{j} = (-2\mathrm{j})^*$). For any even $N_{\mathrm{fft}}$, we always have $X[N_{\mathrm{fft}} - k] = X^*[k]$. The upper half of the spectrum is a redundant mirror image, which is why `rfft` and `torch.stft` return only $N_{\mathrm{fft}}/2 + 1$ non-negative bins: `3` bins for $N_{\mathrm{fft}} = 4$, and `257` complex bins for the standard speech setting $N_{\mathrm{fft}} = 512$.

| Bin $k$ | Physical Freq ($f_s=16\ \mathrm{kHz}$) | $X[k]$ (Cosine) | Mag / Phase (Cosine) | $X_{\mathrm{shift}}[k]$ (Shifted) | Mag / Phase (Shifted) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| $0$ | $0\ \mathrm{kHz}$ (DC) | $0$ | $0$ / — | $0$ | $0$ / — |
| $1$ | $4\ \mathrm{kHz}$ (Positive peak) | $2$ | $2$ / $0$ | $-2\mathrm{j}$ | $2$ / $-\pi/2$ |
| $2$ | $8\ \mathrm{kHz}$ (Nyquist) | $0$ | $0$ / — | $0$ | $0$ / — |
| $3$ | $-4\ \mathrm{kHz}$ (Conjugate mirror) | $2$ | $2$ / $0$ | $2\mathrm{j}$ | $2$ / $+\pi/2$ |

#### Step 4: Gabor Time–Frequency Uncertainty & Window Spectral Leakage

Returning to real speech, how long should $N_{\mathrm{win}}$ be? A hard physical bound—the Gabor time–frequency uncertainty principle—forbids making both time resolution $\Delta t$ and frequency resolution $\Delta f$ arbitrarily sharp at once: $\Delta t \cdot \Delta f \ge \frac{1}{4\pi}$. Picture every STFT cell as a tile of fixed area. Narrowing the tile horizontally to catch millisecond plosive bursts forces it to stretch vertically (blurring frequency); thinning it vertically to resolve individual harmonic lines forces it to widen horizontally (smearing timing).

![Figure 89: Gabor time-frequency uncertainty across short, standard, and long windows motivating multi-resolution STFT losses](../figures_en/fig89_concept_stft_uncertainty.png)

Figure 89 illustrates the three canonical speech window scales at $f_s = 16\ \mathrm{kHz}$:

- **Short window (`5 ms`, $N_{\mathrm{win}} = 80$, $H = 40$, $N_{\mathrm{fft}} = 128$)**: The frame rate jumps to $400.0\ \mathrm{Hz}$, pinning stop-consonant bursts (`/p/, /t/, /k/`) to a couple of milliseconds. The price is a wide Rayleigh spacing of $f_s / N_{\mathrm{win}} = 200.0\ \mathrm{Hz}$, which cannot resolve adjacent pitch harmonics in a typical male voice ($100\text{–}130\ \mathrm{Hz}$).
- **Standard speech window (`25 ms`, $N_{\mathrm{win}} = 400$, $H = 160$, $N_{\mathrm{fft}} = 512$)**: The frame rate lands at exactly $16000 / 160 = 100.0\ \mathrm{Hz}$ (`10 ms` hop), with a Rayleigh spacing of $40.0\ \mathrm{Hz}$ (`31.25 Hz` bin spacing after zero-padding). This sweet spot matches quasi-stationary vowel frames and vocal-tract formant transitions, explaining its dominance in ASR and Mel front-ends.
- **Long window (`64 ms`, $N_{\mathrm{win}} = 1024$, $H = 256$, $N_{\mathrm{fft}} = 1024$)**: The frame rate drops to $62.5\ \mathrm{Hz}$, tightening Rayleigh spacing to $15.6\ \mathrm{Hz}$ so dense low-frequency harmonics stand out crisply, but fast consonant transitions smear together inside one frame. This exact trade-off is why neural vocoders and codecs rely on *multi-resolution STFT losses* combining short, medium, and long windows simultaneously.

Window *shape* matters just as much as window *length*. Cutting a raw waveform abruptly with a rectangular window creates sharp step discontinuities at both frame edges. Just like the Gibbs ringing studied in `§0.1.1`, sharp time-domain edges excite tall, slowly decaying frequency sidelobes (the rectangular window's highest sidelobe sits at $-13.3\ \mathrm{dB}$). Strong frequencies spill energy across the entire spectrum, a phenomenon called **spectral leakage**. Tapering frame edges smoothly to zero with a periodic Hann window widens the mainlobe slightly, yet suppresses the highest sidelobe to $-31.5\ \mathrm{dB}$ so quiet upper harmonics remain visible.

| Window Function (Periodic) | Mainlobe Zero-Width (bins) | Highest Sidelobe | Energy Ratio $\frac{1}{N_{\mathrm{win}}}\sum w^2[m]$ | Typical Speech Engineering Use |
| :--- | :--- | :--- | :--- | :--- |
| Rectangular | $2$ | $-13.3\ \mathrm{dB}$ | $1.0000$ | Textbook proofs, integer-cycle sine tests |
| Periodic Hann | $4$ | $-31.5\ \mathrm{dB}$ | $0.3750$ ($3/8$) | Whisper, HiFi-GAN, default PyTorch STFT |
| Hamming | $4$ | $-42.7\ \mathrm{dB}$ | $0.3974$ | Classic Kaldi / HTK ASR Mel front-ends |
| Blackman | $6$ | $-58.1\ \mathrm{dB}$ | $0.3046$ | High-dynamic-range harmonic measurement |

#### Step 5: Zero-Skip Trigonometric Proof of WOLA NOLA vs. 75% Constant COLA (Eq. `0-8`)

To invert an STFT back to a time-domain waveform (ISTFT, or iterative phase reconstruction such as Griffin-Lim), each frame undergoes an inverse DFT, is multiplied a second time by the synthesis window $w[m]$, and is overlap-added at stride $H$. This "analysis window $\to$ inverse DFT $\to$ synthesis window $\to$ overlap-add" pipeline is known as Weighted Overlap-Add (**WOLA**).

Before writing a line of algebra, draw a crisp distinction that trips up many beginners. If you perform *unweighted* linear overlap-add (no second multiplication by $w$ on synthesis), perfect reconstruction asks only for $\sum_\ell w[n - \ell H] = 1$, which periodic Hann already satisfies at 50% overlap. However, in dual-window WOLA pipelines such as `torch.istft` and Griffin-Lim, every frame passes through $w$ twice, so reconstruction depends on the **squared-window envelope** $W_2[n]$:

$$
W_2[n] = \sum_{\ell} w^2[n - \ell H] \begin{cases} > 0 & (\text{NOLA}) \\ = C & (\text{COLA},\ C > 0) \end{cases} \tag{0-8}
$$

The two branches of Eq. `(0-8)` define distinct guarantees. Under **NOLA** (Nonzero Overlap-Add), $W_2[n]$ may ripple as long as it stays strictly bounded away from zero, allowing exact recovery by dividing each output sample by $W_2[n]$. Under the stricter **COLA** (Constant Overlap-Add) condition, $W_2[n]$ equals a flat positive constant $C$, allowing direct summation with no per-sample division.

For a periodic Hann window, two direct coding rules summarize the behavior: **50% overlap** ripples across $[0.5, 1.0]$ and satisfies **NOLA** (`torch.istft` divides pointwise by $W_2[n]$ for exact inversion), whereas **75% overlap** cancels all harmonics to a flat constant $W_2[n] = 1.5$ satisfying division-free **constant COLA** (expand the full double-angle trigonometric proof below):

<details data-pdf-mode="open-compact">
<summary>📐 Optional Proof 4: Periodic Hann 50% NOLA vs. 75% Constant COLA (W₂[n] = 1.5) Trigonometric Proof (Skippable on Pass 1)</summary>

Take the periodic Hann window $w_{\mathrm{Hann}}[m] = \frac{1}{2}(1 - \cos\phi_m)$ with $\phi_m = \frac{2\pi m}{N_{\mathrm{win}}}$ ($m = 0, \dots, N_{\mathrm{win}}-1$), and expand its square via the double-angle identity $\cos^2\phi = \frac{1 + \cos(2\phi)}{2}$:

$$
\begin{aligned}
w_{\mathrm{Hann}}^2[m]
&= \frac{1}{4}\left(1 - 2\cos\phi_m + \cos^2\phi_m\right) \\
&= \frac{1}{4}\left(1 - 2\cos\phi_m + \frac{1 + \cos(2\phi_m)}{2}\right) \\
&= \frac{3}{8} - \frac{1}{2}\cos\phi_m + \frac{1}{8}\cos(2\phi_m)
\end{aligned}
$$

The squared window splits into three terms: DC constant $\frac{3}{8}$, fundamental cosine $-\frac{1}{2}\cos\phi_m$, and second harmonic $+\frac{1}{8}\cos(2\phi_m)$.

**Case A: 50% overlap ($H = N_{\mathrm{win}}/2$, two active frames per sample).** The two overlapping frames sit at phases $\phi$ and $\phi + \pi$. Adding them term-by-term gives:

$$
\begin{aligned}
W_2^{(50\%)}[n]
&= \left(\frac{3}{8} - \frac{1}{2}\cos\phi + \frac{1}{8}\cos 2\phi\right) + \left(\frac{3}{8} - \frac{1}{2}\cos(\phi+\pi) + \frac{1}{8}\cos(2\phi+2\pi)\right) \\
&= \frac{3}{4} - \frac{1}{2}(\cos\phi - \cos\phi) + \frac{1}{8}(\cos 2\phi + \cos 2\phi) \\
&= \frac{3}{4} + \frac{1}{4}\cos\left(\frac{4\pi n}{N_{\mathrm{win}}}\right) \in [0.5, 1.0]
\end{aligned}
$$

The fundamental cancels, **yet the double-angle shift becomes $2\pi$ so the second harmonic adds in phase and doubles**, causing $W_2[n]$ to ripple across $[0.5, 1.0]$; because its minimum is $0.5 > 0$, it satisfies **NOLA** and inverts cleanly once divided by $W_2[n]$.

**Case B: 75% overlap ($H = N_{\mathrm{win}}/4$, four active frames per sample).** The four overlapping frames sit at phases $\phi, \phi+\frac{\pi}{2}, \phi+\pi, \phi+\frac{3\pi}{2}$. Summing across all four phases gives:

$$
\begin{aligned}
\sum_{r=0}^{3} \cos\left(\phi + \frac{r\pi}{2}\right) &= \cos\phi - \sin\phi - \cos\phi + \sin\phi = 0, \\
\sum_{r=0}^{3} \cos\left(2\phi + r\pi\right) &= \cos 2\phi - \cos 2\phi + \cos 2\phi - \cos 2\phi = 0, \\
W_2^{(75\%)}[n] &= 4 \times \frac{3}{8} = 1.5
\end{aligned}
$$

Both harmonics vanish identically across the four phases, leaving flat $W_2[n] = 1.5$ and satisfying **constant COLA**.

</details>

> **Engineering Checklist (Three Subtle Boundary Failures)**
>
> - **Why `periodic=True` (DFT-even) instead of symmetric (`N_win - 1`)?** The exact trigonometric cancellations above require the denominator to be $N_{\mathrm{win}}$ so adjacent cycles tile seamlessly at uniform spacing $\frac{2\pi}{N_{\mathrm{win}}}$. Using a symmetric window (`sym=True`, denominator $N_{\mathrm{win}} - 1$) introduces a tiny phase seam on every hop: measured numerically at $N_{\mathrm{win}} = 256$ and 75% overlap, $W_2[n]$ drifts off $1.5000$ into $[1.4939, 1.4944]$.
> - **Why does 0% overlap ($H = N_{\mathrm{win}}$) break irreversibly?** Periodic Hann vanishes at its left endpoint ($w[0] = 0$). With no neighboring frame overlapping the seam, $W_2[\ell N_{\mathrm{win}}] = 0$ at every frame boundary, triggering division-by-zero exceptions and permanently erasing samples at each seam.
> - **Single-frame energy constant:** The same trig expansion yields $\sum_{m=0}^{N_{\mathrm{win}}-1} w_{\mathrm{Hann}}^2[m] = \frac{3}{8} N_{\mathrm{win}}$ (exactly $96.0$ at $N_{\mathrm{win}} = 256$), which is handy whenever auditing Parseval energy scaling between waveform and STFT losses.

<a name="sec-0-2-2"></a>

### 0.2.2 Mel Filterbank Matrix Projection, Log Compression & Dual Non-Invertibility

#### Step 1: Intuition — Why Human Hearing Demands a Warped Frequency Axis

From `§0.2.1`, we obtain a complex STFT spectrum $X[\ell, k]$ laid out on a linear frequency grid from $0\ \mathrm{Hz}$ to Nyquist ($f_s/2$). At $f_s = 16\ \mathrm{kHz}$ and $N_{\mathrm{fft}} = 512$, every single bin spans the exact same width of $31.25\ \mathrm{Hz}$.

Human cochlear perception, however, is profoundly nonlinear. Moving from $100\ \mathrm{Hz}$ to $200\ \mathrm{Hz}$ spans an entire octave and sounds like a huge jump in pitch. Moving by the exact same linear interval from $4000\ \mathrm{Hz}$ to $4100\ \mathrm{Hz}$ is barely perceptible to the human ear. Feeding raw linear bins straight into a neural network wastes capacity on overly fine high-frequency ticks while under-allocating representation to the lower bands where fundamental pitch and vowel formants live.

The **Mel scale** mimics the cochlea's critical bands: roughly linear below $1\ \mathrm{kHz}$ and roughly logarithmic above it. By grouping linear power-spectrum bins through a bank of triangular bandpass filters spaced uniformly in Mel (narrow and dense at low frequencies, wide and sparse at high frequencies), we project $F = N_{\mathrm{fft}}/2 + 1$ linear bins down to $M_{\mathrm{mel}}$ channels (typically $40$, $80$, or $128$), then apply a logarithm to match human loudness perception.

#### Step 2: HTK Mel Formula & Log-Mel Matrix Representation (Eq. `0-9`)

Under the standard HTK definition, mapping physical frequency $f$ (in $\mathrm{Hz}$) to Mel frequency $m_{\mathrm{mel}}$, followed by projecting power spectrum $\lvert \mathbf{X}[\ell] \rvert^2$ through the triangular filterbank matrix $\mathbf{W}_{\mathrm{mel}} \in \mathbb{R}^{M_{\mathrm{mel}} \times F}$, reads:

$$
m_{\mathrm{mel}}(f) = 2595 \log_{10}\!\left(1 + \frac{f}{700}\right), \qquad \mathbf{M}_{\mathrm{mel}}[\ell] = \ln\!\left(\max\!\left(\mathbf{W}_{\mathrm{mel}} \lvert \mathbf{X}[\ell] \rvert^2,\, \varepsilon\right)\right) \tag{0-9}
$$

Check the compression ratio with our two ear examples: $100\ \mathrm{Hz} \to 200\ \mathrm{Hz}$ maps to $150.49 \to 283.23\ \mathrm{Mel}$, a span of $132.74\ \mathrm{Mel}$. By contrast, the same $+100\ \mathrm{Hz}$ step from $4000\ \mathrm{Hz} \to 4100\ \mathrm{Hz}$ maps to $2146.06 \to 2169.79\ \mathrm{Mel}$, a span of only $23.73\ \mathrm{Mel}$—over $5.5\times$ narrower! At the anchor point $f = 1000\ \mathrm{Hz}$, $m_{\mathrm{mel}}(1000) \approx 999.99\ \mathrm{Mel}$, aligning closely with the linear scale.

![Figure 2: Periodic Hann squared-window NOLA vs. 75% constant COLA, 40-band HTK Mel filterbank, and log-Mel spectrogram](../figures_en/fig02_ch00_stft_cola_mel.png)

Figure 2 links `§0.2.1` directly to this section: the left panel contrasts the 50%-overlap NOLA ripple against the flat 75%-overlap constant COLA plateau ($1.5$); the center panel shows how 40 HTK triangular filters pack tightly below $1\ \mathrm{kHz}$ and widen smoothly above it; and the right panel displays the resulting log-Mel spectrogram for real speech.

> **Interactive Lab Pointer**: Open [Lab 1: Mel Spectrogram & RVQ Codec Lab](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) and drag the window length, overlap, and Mel-band sliders. Watch three phenomena live: first, how short vs. long windows trade crisp vertical transient bars for thin horizontal pitch harmonics; second, how dropping the Mel channel count merges adjacent formants into blurry bands; and third, how raising the log floor $\varepsilon$ brightens or suppresses background silence.

#### Step 3: Explicit $2 \times 5$ Mel Matrix-Vector Hand Calculation

To eliminate any mystery around filterbank projection, construct a tiny 5-bin-to-2-Mel toy example. Suppose the five linear FFT bins lie at $[0, 1, 2, 3, 4]\ \mathrm{kHz}$ with complex STFT vector $\mathbf{X} = [0,\ 2\mathrm{j},\ 1+3\mathrm{j},\ \sqrt{6},\ -\sqrt{2}]^\top$. Compute the squared-magnitude power vector $\mathbf{p} = \lvert \mathbf{X} \rvert^2$ entry by entry:

- $p_0 = 0^2 = 0$
- $p_1 = 0^2 + 2^2 = 4$
- $p_2 = 1^2 + 3^2 = 10$
- $p_3 = (\sqrt{6})^2 = 6$
- $p_4 = (-\sqrt{2})^2 = 2$

Now define a toy filterbank $\mathbf{W}_{\mathrm{mel}} \in \mathbb{R}^{2 \times 5}$ where the low-frequency Mel band isolates `1 kHz` and the high-frequency band combines `2 kHz` (weight $1.0$) with `3 kHz` (weight $0.5$):

$$
\mathbf{e} = \mathbf{W}_{\mathrm{mel}} \mathbf{p}
= \begin{bmatrix} 0 & 1 & 0 & 0 & 0 \\ 0 & 0 & 1 & 0.5 & 0 \end{bmatrix}
\begin{bmatrix} 0 \\ 4 \\ 10 \\ 6 \\ 2 \end{bmatrix}
= \begin{bmatrix} 4 \\ 10 + 0.5 \times 6 \end{bmatrix}
= \begin{bmatrix} 4 \\ 13 \end{bmatrix},
\qquad
\mathbf{M}_{\mathrm{mel}} = \ln(\mathbf{e}) \approx \begin{bmatrix} 1.3863 \\ 2.5649 \end{bmatrix}
$$

In PyTorch, the entire Mel front-end is nothing more than that batched matrix multiply followed by an elementwise $\ln$. There are zero learned parameters in a standard HTK or Slaney filterbank.

#### Step 4: Dual Non-Invertibility — Why You Cannot Invert a Mel Spectrogram by Linear Algebra

A common beginner question is: "If a Mel spectrogram is just a matrix multiply plus a log, why can't we invert the matrix to recover the original audio?" The answer is that Eq. `(0-9)` executes **two distinct irreversible erasures**, and we can prove both with explicit counterexamples using our toy vector:

1. **Erasure 1 — Squared magnitude destroys phase.** Compare two signals sharing an identical energy spectrum: a sharp impulse click where every frequency aligns in phase at $t = 0$, versus a dispersed chirp with randomized initial phases that sounds like soft wideband noise. Both share the exact same $\lvert \mathbf{X} \rvert^2$ and become indistinguishable before $\mathbf{W}_{\mathrm{mel}}$ is even applied.
2. **Erasure 2 — The wide matrix $\mathbf{W}_{\mathrm{mel}}$ collapses a high-dimensional null space (rank compression).** Alter our toy power vector to a dramatically different spectrum:

$$
\mathbf{p}' = \begin{bmatrix} 0 \\ 4 \\ 7 \\ 12 \\ 99 \end{bmatrix}
\implies
\mathbf{W}_{\mathrm{mel}} \mathbf{p}' = \begin{bmatrix} 4 \\ 7 + 0.5 \times 12 \end{bmatrix} = \begin{bmatrix} 4 \\ 13 \end{bmatrix} = \mathbf{W}_{\mathrm{mel}} \mathbf{p}
$$

Even after subtracting $3$ from `2 kHz`, adding $6$ to `3 kHz`, and injecting a piercing whistle of energy $99$ at `4 kHz`, the projected Mel energies remain locked at $[4, 13]^\top$! Because $\mathbf{W}_{\mathrm{mel}}$ has shape $2 \times 5$, its null space has dimension at least $3$. In real front-ends (such as Whisper compressing $F = 201$ bins into $M_{\mathrm{mel}} = 80$ or $128$), infinitely many harmonic distributions collapse onto the same Mel frame.

Consequently, Mel projection is a one-way street. Reconstructing natural speech waveforms from a Mel spectrogram requires **neural vocoders** such as HiFi-GAN or BigVGAN (Chapter 3), which draw on priors learned from thousands of hours of real speech to synthesize plausible phase and fine harmonic structure.

#### Step 5: Silence Floor $\varepsilon$, Log Dynamic Range & Invariant Frame Rate

The most common implementation bug in Eq. `(0-9)` occurs in silent segments. Computing $\ln(0)$ directly yields $-\infty$ on the forward pass and `NaN` gradients on backpropagation. Conversely, plugging in a microscopic floor such as $\varepsilon = 10^{-12}$ looks harmless until a gradient flows through an active bottomed-out term: $\frac{\mathrm{d}}{\mathrm{d}e}\ln(e) = \frac{1}{\varepsilon} = 10^{12}$, triggering instant **gradient explosion**! Production front-ends typically clamp with `clamp(min=eps)` at a safe floor such as $\varepsilon = 10^{-5}$ (around $-100\ \mathrm{dB}$ amplitude floor), zeroing out gradients beneath the noise floor.

Why apply $\ln$ at all? Human speech spans a `60–80 dB` dynamic range: loud voiced vowels carry roughly `10,000×` more energy than soft unvoiced fricatives like `/s/` or `/f/`. On a linear scale, vowels dominate every gradient step; after $\ln$, that `10,000×` ratio compresses gently to `9.21` log units. Moreover, multiplying the entire waveform by a constant gain $a$ scales power by $a^2$, which becomes a mere additive shift $+2\ln a$ in log space—making simple dynamic-range clamping (such as Whisper capping values within `8.0` units of the clip maximum) remarkably robust to microphone loudness.

Finally, keep one critical dimension invariant in mind: **the Mel filterbank compresses only the frequency axis and leaves the time frame rate completely untouched.** As long as hop size $H = 160$ at $f_s = 16\ \mathrm{kHz}$, the frame rate stays `100 Hz`. A `30 s` utterance still spans `3,000` frames; reducing that sequence rate down to `50 Hz`, `25 Hz`, or `12.5 Hz` for efficient Transformer attention is the job of strided 1D causal convolutions in the next section.

| Front-End / Spec | Sample Rate $f_s$ | $N_{\mathrm{fft}}$ / $N_{\mathrm{win}}$ | Hop $H$ (Frame Rate) | Linear Bins $F$ | Mel Bands $M_{\mathrm{mel}}$ | Freq Compression $F/M_{\mathrm{mel}}$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Classic HTK / Kaldi ASR | $16\ \mathrm{kHz}$ | $512 / 400$ (`25 ms`) | $160$ (`100.0 Hz`) | $257$ | $40$ / $80$ | $6.43\times$ / $3.21\times$ |
| Whisper v1/v2 / large-v3 | $16\ \mathrm{kHz}$ | $400 / 400$ (`25 ms`) | $160$ (`100.0 Hz`) | $201$ | $80$ / $128$ | $2.51\times$ / $1.57\times$ |
| Tacotron 2 / HiFi-GAN | $22.05\ \mathrm{kHz}$ | $1024 / 1024$ (`46.4 ms`) | $256$ (`86.1 Hz`) | $513$ | $80$ | $6.41\times$ |
| BigVGAN (wideband vocoder) | $24\ \mathrm{kHz}$ | $1024 / 1024$ (`42.7 ms`) | $256$ (`93.8 Hz`) | $513$ | $100$ | $5.13\times$ |

<a name="sec-0-2-3"></a>

### 0.2.3 1D Causal Dilated Conv Receptive Fields, Future-Leakage Audit & Full Mimi SEANet Ledger

#### Step 1: Intuition — Why Do We Need Both Strided Downsampling and Dilated Spacing?

Facing `16,000` or `24,000` raw waveform samples per second, a speech model must satisfy two competing objectives simultaneously. It needs to compress time-axis sequence length $T$ sharply—down to `12.5–50` tokens per second—so downstream Transformer attention remains computationally tractable. At the same time, each output token needs a wide acoustic horizon spanning tens to hundreds of milliseconds so it can distinguish consonants, vowels, and prosodic turns.

1D convolutional stacks resolve this tension using two complementary levers. **Striding** ($s_l > 1$) steps the sliding kernel forward in multi-sample jumps, steadily folding the time axis into richer feature vectors. **Dilation** ($d_l > 1$) inserts $d_l - 1$ gaps between adjacent kernel taps, expanding the acoustic horizon exponentially without adding a single extra parameter. Together, these levers power both self-supervised encoders (wav2vec 2.0, HuBERT) and neural audio codecs (EnCodec, Mimi).

#### Step 2: Causal Left Padding & General Receptive-Field Recurrence (Eq. `0-10`)

In real-time streaming conversation or live translation, the model must emit an output at step $t$ before future microphone samples $x_{t+1}, x_{t+2}, \dots$ even exist. Strict **causality** therefore places the entire padding budget of $(k_l - 1) d_l$ zeros on the **left** side of the time axis, and exactly zero samples on the right.

Index the raw waveform as layer $0$ with cumulative stride $S_0 = 1$ and receptive field $R_0 = 1$. For each convolutional layer $l \in \{1, \dots, L_{\mathrm{lyr}}\}$ with kernel size $k_l$, stride $s_l$, and dilation $d_l$, derive the recurrence without skipping an index: one output element of layer $l$ reads $k_l$ taps from layer $l-1$, whose leftmost and rightmost taps sit $(k_l - 1) d_l$ grid steps apart on the layer-$(l-1)$ feature map. Because each grid step of layer $l-1$ corresponds to $S_{l-1}$ samples in the original waveform, those taps add $(k_l - 1) d_l S_{l-1}$ extra raw samples beyond the $R_{l-1}$ samples already covered by the leftmost tap:

$$
p_l^{\mathrm{left}} = (k_l - 1) d_l, \qquad S_l = S_{l-1} s_l, \qquad R_l = R_{l-1} + (k_l - 1) d_l S_{l-1} \tag{0-10}
$$

Guard against the #1 beginner arithmetic bug right here: **multiplying $(k_l - 1) d_l$ by the outgoing stride $S_l$ instead of the incoming stride $S_{l-1}$.** The layer itself lays its kernel taps onto the *previous* layer's spacing grid; its own stride $s_l$ only determines how far apart the *next* layer's outputs will sit, never how wide a single current output sees.

Verify Eq. `(0-10)` immediately against three degenerate sanity checks:

$$
\begin{aligned}
\text{(a) } 1\times 1\ \text{conv } (k_l = 1) &: \quad R_l = R_{l-1} + 0 = R_{l-1}, \\
\text{(b) } s_l = 1\ \text{dilated stack} &: \quad S_l = 1 \implies R_L = 1 + \sum_{l=1}^{L_{\mathrm{lyr}}} (k_l - 1) d_l, \\
\text{(c) single layer } (L_{\mathrm{lyr}} = 1, S_0 = 1) &: \quad R_1 = 1 + (k_1 - 1) d_1
\end{aligned}
$$

#### Step 3: Coordinate Trace of a 3-Layer Dilated Stack & `same`-Padding Future-Leakage Audit

Figure 145 zooms in on a 3-layer stack with kernel width $k = 3$, unit stride $s = 1$, and exponentially growing dilations $d = [1, 2, 4]$, contrasting symmetric padding against strict causal left padding.

![Figure 145: 3-layer dilated 1D convolution receptive field contrasting symmetric Same future leakage against strict causal left padding](../figures_en/fig145_concept_conv1d_causal_padding.png)

With symmetric `padding="same"` (splitting $(k_l - 1)d_l$ evenly between left and right), center the output at current time $t_0$:

- Layer $1$ ($d_1 = 1$): spans $[t_0 - 1,\ t_0 + 1]$, peeking $+1$ sample into the future.
- Layer $2$ ($d_2 = 2$): expands both boundaries by $2$, spanning $[t_0 - 3,\ t_0 + 3]$ (`+3` future samples).
- Layer $3$ ($d_3 = 4$): expands both boundaries by $4$, spanning $[t_0 - 7,\ t_0 + 7]$—a total leakage of $+1 + 2 + 4 = +7$ future samples past $t_0$!

Switching to the strict causal left padding shown on the right of Figure 145 ($p^{\mathrm{left}} = [2, 4, 8]$, right pad `0`) turns every layer into a purely historical span:

$$
\begin{aligned}
l=1\ (d_1=1,\ p_1^{\mathrm{left}}=2) &: \quad [t_0 - 2,\ t_0], \quad R_1 = 1 + 2 \times 1 = 3, \\
l=2\ (d_2=2,\ p_2^{\mathrm{left}}=4) &: \quad [t_0 - 6,\ t_0], \quad R_2 = 3 + 2 \times 2 = 7, \\
l=3\ (d_3=4,\ p_3^{\mathrm{left}}=8) &: \quad [t_0 - 14,\ t_0], \quad R_3 = 7 + 2 \times 4 = 15
\end{aligned}
$$

The receptive field stays at $15$ samples with zero added parameters, yet future leakage drops identically to zero. Conversely, training offline with symmetric `same` padding and then deploying chunk-by-chunk with missing future frames forces a train-vs-streaming distribution mismatch at every chunk seam, manifesting audibly as periodic clicks or clipped syllable onsets.

#### Step 4: From wav2vec 2.0 to the Full 11-Stage Production Mimi `24 kHz` SEANet Ledger

First, warm up Eq. `(0-10)` on the classic **wav2vec 2.0** 7-layer CNN frontend ($f_s = 16\ \mathrm{kHz}$, all $d_l = 1$), whose `(k, s)` pairs are `(10,5), (3,2), (3,2), (3,2), (3,2), (2,2), (2,2)`. Starting at $S_0 = 1, R_0 = 1$:

- $l=1$ `(10,5)`: $S_1 = 5$, $R_1 = 1 + 9 \times 1 = 10$ (`0.62 ms`)
- $l=2$ `(3,2)`: $S_2 = 10$, $R_2 = 10 + 2 \times 5 = 20$ (`1.25 ms`)
- $l=3$ `(3,2)`: $S_3 = 20$, $R_3 = 20 + 2 \times 10 = 40$ (`2.50 ms`)
- $l=4$ `(3,2)`: $S_4 = 40$, $R_4 = 40 + 2 \times 20 = 80$ (`5.00 ms`)
- $l=5$ `(3,2)`: $S_5 = 80$, $R_5 = 80 + 2 \times 40 = 160$ (`10.00 ms`)
- $l=6$ `(2,2)`: $S_6 = 160$, $R_6 = 160 + 1 \times 80 = 240$ (`15.00 ms`)
- $l=7$ `(2,2)`: $S_7 = 320$, $R_7 = 240 + 1 \times 160 = \mathbf{400}$ samples (`25.0 ms`, frame rate $16000 / 320 = \mathbf{50.0\ \mathrm{Hz}}$)

Notice the symmetry: wav2vec 2.0 deliberately aligns its learned raw-waveform receptive field to the exact `25 ms` width of a classic speech STFT window while halving the frame rate from `100 Hz` down to `50 Hz`.

![Figure 3: Multi-stage convolutional receptive-field and stride evolution alongside seven mainstream audio front-ends](../figures_en/fig03_ch00_conv_rf_scaling.png)

Figure 3 extends that scaling curve across seven mainstream audio front-ends. Below is the complete, auditable layer-by-layer ledger for the **Mimi `24 kHz` SEANet causal encoder** (all causal convs use $d_l = 1$): the **10 causal convolutional layers** preceding its 8-layer causal Transformer, plus the **11th post-Transformer bottleneck downsampling layer**:

| Layer & Module | $(k_l, s_l, d_l)$ | Left Pad $p_l^{\mathrm{left}}$ | Stride $S_{l-1}\to S_l$ | $\Delta R_l$ | Cumulative RF $R_l$ (Duration) | Rate (Hz) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| $1$ · Stem Conv | $(7, 1, 1)$ | $6$ | $1 \to 1$ | $6$ | $7$ (`0.29 ms`) | `24,000.0` |
| $2$ · ResBlock-1 Conv | $(3, 1, 1)$ | $2$ | $1 \to 1$ | $2$ | $9$ (`0.38 ms`) | `24,000.0` |
| $3$ · Downsample-1 | $(8, 4, 1)$ | $7$ | $1 \to 4$ | $7$ | $16$ (`0.67 ms`) | `6,000.0` |
| $4$ · ResBlock-2 Conv | $(3, 1, 1)$ | $2$ | $4 \to 4$ | $8$ | $24$ (`1.00 ms`) | `6,000.0` |
| $5$ · Downsample-2 | $(10, 5, 1)$ | $9$ | $4 \to 20$ | $36$ | $60$ (`2.50 ms`) | `1,200.0` |
| $6$ · ResBlock-3 Conv | $(3, 1, 1)$ | $2$ | $20 \to 20$ | $40$ | $100$ (`4.17 ms`) | `1,200.0` |
| $7$ · Downsample-3 | $(12, 6, 1)$ | $11$ | $20 \to 120$ | $220$ | $320$ (`13.33 ms`) | `200.0` |
| $8$ · ResBlock-4 Conv | $(3, 1, 1)$ | $2$ | $120 \to 120$ | $240$ | $560$ (`23.33 ms`) | `200.0` |
| $9$ · Downsample-4 | $(16, 8, 1)$ | $15$ | $120 \to 960$ | $1{,}800$ | $2{,}360$ (`98.33 ms`) | `25.0` |
| $10$ · Latent Tail Conv | $(3, 1, 1)$ | $2$ | $960 \to 960$ | $1{,}920$ | **4,280** (**`178.33 ms`**) | **`25.0`** |
| $11$ · Post-Attn Downsample | $(4, 2, 1)$ | $3$ | $960 \to 1{,}920$ | $2{,}880$ | **7,160**\* (**`298.33 ms`**\*) | **`12.5`** |

\*Note: Row 11 reports the pure-convolutional skeleton bound assuming the intermediate 8-layer causal Transformer were omitted. In production Mimi, those 8 attention layers sit between layers 10 and 11, expanding effective causal context from hundreds of milliseconds to several seconds.

Pause on Row 10 ("Latent Tail Conv"). **How does a seemingly tiny `(k=3, s=1)` layer add `1,920` samples (`80.0 ms`) to the receptive field in a single stroke?** Eq. `(0-10)` exposes the mechanism instantly: by the time a signal enters layer 10, the cumulative stride has already reached $S_9 = 4 \times 5 \times 6 \times 8 = 960$, so $\Delta R_{10} = (3 - 1) \times 1 \times 960 = 1{,}920$! Stacking one small residual kernel deep inside a strided encoder expands history far more aggressively than stacking dozens of wide kernels at the raw-waveform entrance.

#### Step 5: Clearing Up the Biggest Streaming Myth — Receptive Field $\ne$ Algorithmic Latency

Almost every speech beginner who computes `178.33 ms` or `298.33 ms` in the table above immediately worries: "Does Mimi have to stall for nearly 300 milliseconds before emitting its very first token?"

No! Two fundamentally different quantities are being confused:

$$
\tau_{\mathrm{hist}} = \frac{R_{10}}{f_s} = \frac{4{,}280}{24{,}000} \approx 178.33\ \mathrm{ms}, \qquad \tau_{\mathrm{alg}} = \frac{S_{\mathrm{tot}}}{f_s} = \frac{1{,}920}{24{,}000} = 80.0\ \mathrm{ms}
$$

Here $\tau_{\mathrm{hist}}$ is the purely **causal historical horizon**, while $\tau_{\mathrm{alg}}$ is the **algorithmic frame-buffering latency**. Because a strictly causal convolution extends only into the *past*, keeping past feature frames inside a ring buffer lets the network compute each new output frame immediately as soon as the latest chunk arrives—looking further into the past adds **zero** future wait time. What actually forces the system to wait before computing the next token is the total stride hop $S_{\mathrm{tot}} / f_s$: at `24 kHz` and `12.5 Hz`, collecting `1,920` fresh audio samples requires exactly `80.0 ms`. Adding compute time and decoder buffering yields the physical latency floor of a full-duplex voice agent.

> **How do streaming ring buffers stay tiny?** Implementing causal layer $l$ does **not** require storing all `4,280` raw waveform samples inside every layer. Each layer caches only $p_l^{\mathrm{left}} = (k_l - 1)d_l$ past frames on its *own* feature-map clock: layer 1 holds `6` raw samples, layer 9 holds `15` feature frames, and layer 10 holds just `2` feature frames (each already representing `40 ms` of acoustics). This per-layer relay buffer keeps live streaming memory tiny on edge hardware.

#### Cross-Section Synthesis & Front-End Selection Guide

Putting `§0.2.1` through `§0.2.3` side by side clarifies why modern audio LLMs split across distinct front-end architectures:

| Front-End Design | Sample Rate $f_s$ | Output Rate (Stride $S$) | Local Horizon (@ $f_s$) | Min Frame-Wait Latency | Discarded Info / Invertibility | Representative Models |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Periodic Hann STFT (75% overlap) | `16 kHz` | `100–200 Hz` | `25 ms` (`400` samp) | $H/f_s$ (`5–10 ms`) | None (COLA/NOLA invertible) | Speech enhancement, ISTFT vocoders |
| Log-Mel Spectrogram (80/128-ch) | `16 kHz` | `100 Hz` ($H=160$) | `25 ms` (`400` samp) | `10.0 ms` (+ half win) | Phase erased + null-space collapse | Whisper, Qwen-Audio front-ends |
| wav2vec 2.0 7-Layer CNN | `16 kHz` | `50 Hz` ($S=320$) | `25.0 ms` (`400` samp) | Non-causal (offline) | Learned compressed semantics | wav2vec 2.0, HuBERT |
| Mimi SEANet (10+1 causal) | `24 kHz` | `12.5 Hz` ($S=1{,}920$) | `178.33 ms` conv-only\* | `80.0 ms` ($1{,}920/24\mathrm{k}$) | Discretized via RVQ codebooks | Moshi, full-duplex voice agents |

\*Note: Mimi inserts an 8-layer causal Transformer between layer 10 (`25.0 Hz`) and layer 11 (`12.5 Hz`), extending effective causal context to multiple seconds.

- **When to stick with log-Mel spectrograms:** For offline understanding tasks (ASR, audio tagging, emotion recognition) or limited training data, the parameter-free auditory prior of a log-Mel filterbank remains remarkably robust and data-efficient.
- **When to adopt a 1D causal convolutional front-end:** When you must synthesize waveforms end-to-end, compress sequences down to `12.5–25 Hz` to slash LLM decoding cost, or enforce strict low-latency full-duplex streaming constraints, causal SEANet-style encoders are the natural workhorse.
- **Three-second front-end debugging checklist:** If synthesized audio emits periodic seam clicks, check for accidental symmetric windows (`sym=True`) or future-leaking `padding="same"`. If training loss jumps to `NaN` on silent clips, inspect your $\ln(\cdot)$ floor $\varepsilon$ and `clamp` gradient cutoff. If streaming time-to-first-token disagrees with your spreadsheet, confirm you did not mistake historical receptive field ($R_l / f_s$) for frame-buffering latency ($S_{\mathrm{tot}} / f_s$).

Together, these three sections complete the mathematical bridge from complex spectra and Mel projections to causally downsampled audio token sequences. Next, in `§0.2.4`, we feed those `12.5–50 Hz` audio tokens into scaled dot-product self-attention and grouped-query attention to model long-range semantic structure across the full utterance.

<a name="sec-0-2-4"></a>

### 0.2.4 Scaled Dot-Product Attention, Causal Masking, Incremental KV Caching, and the MHA/GQA/MQA Memory Ledger

If the linear algebra, calculus, and probability tools in the preceding subsections are the “atoms” of an audio language model, then scaled dot-product attention is the first true “molecule” that assembles those atoms into contextual reasoning. Whether the system processes discrete acoustic tokens at 12.5 Hz or continuous speech features at 50 Hz, every transformer layer must answer the same fundamental question: **at the current time step, which positions in the past sequence should the model look back at, and with what weights should their contents be blended into the current representation?**

#### 1. Intuition: “Query Questions, Index Labels, and Folder Contents” in an Archive Room

A classic question for beginners encountering attention for the first time is straightforward: if every input frame is already a vector $\mathbf{x}_t \in \mathbb{R}^{d_{\mathrm{model}}}$, why not take dot products directly between two frame vectors instead of multiplying by three separate learned matrices $\mathbf{W}_Q$, $\mathbf{W}_K$, and $\mathbf{W}_V$?

You can picture these three roles as searching through an audio archive room. Imagine listening to a one-hour meeting recording and reaching the third minute, where someone says, “We will finalize that proposal next week.” To figure out what “that proposal” refers to, you perform three distinct jobs inside the archive:

- **Query vector $\mathbf{Q} = \mathbf{X}\mathbf{W}_Q$ (what I am looking for)**: You encode the current utterance into a search question, such as “What was the most recent project proposal mentioned earlier in this meeting?”
- **Key vector $\mathbf{K} = \mathbf{X}\mathbf{W}_K$ (the index label on each old folder)**: Every past frame carries a concise tab on its folder cover, such as “42 s: budget spreadsheet” or “118 s: speech denoising proposal.” The query only takes dot products against these labels to judge relevance quickly.
- **Value vector $\mathbf{V} = \mathbf{X}\mathbf{W}_V$ (the acoustic and semantic payload inside the folder)**: Once relevance weights are determined, the representation actually retrieved and averaged is not the index label itself, but the rich content payload stored inside each selected folder.

Decoupling “how to match” ($\mathbf{Q}, \mathbf{K}$) from “what to retrieve” ($\mathbf{V}$) gives the model asymmetric routing power. In full-duplex spoken dialogue, for example, the current frame’s $\mathbf{Q}$ can specifically search for pause-prosody labels $\mathbf{K}$ within the past 200 ms and then pull speaker emotion or barge-in intent features out of $\mathbf{V}$, without forcing a single coordinate system to serve two conflicting roles simultaneously.

If we crammed all $d_{\mathrm{model}}$ dimensions into a **single** attention head, each step could produce only one set of blending weights, forcing a compromise between tracking adjacent phoneme boundaries and recalling a speaker identity from three minutes ago. **Multi-Head Attention (MHA)** solves this by splitting $d_{\mathrm{model}} = 4096$ into $n_h = 32$ parallel low-dimensional subspaces, each with width $d_k = d_{\mathrm{model}}/n_h = 128$. The tensor starts as `(B, T, 4096)`, projects and reshapes into `(B, 32, T, 128)`, computes attention independently per head, concatenates back to `(B, T, 4096)`, and applies an output projection $\mathbf{W}_O \in \mathbb{R}^{4096 \times 4096}$ to mix information across heads. Because $32 \times (4096 \times 128) = 4096^2$, splitting into multiple heads does not increase projection parameter count, while letting different heads simultaneously specialize in prosody, semantics, speaker identity, and turn-taking pauses.

#### 2. Variance Proof of the $1/\sqrt{d_k}$ Scaling Factor and Equation `(0-11)`

Given a sequence of length $T$ and a single attention head with projected matrices $\mathbf{Q} \in \mathbb{R}^{T \times d_k}$, $\mathbf{K} \in \mathbb{R}^{T \times d_k}$, and $\mathbf{V} \in \mathbb{R}^{T \times d_v}$, causal scaled dot-product attention is defined as:

$$
\operatorname{Attn}(\mathbf{Q},\mathbf{K},\mathbf{V})
= \operatorname{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} + \mathbf{M}^{\mathrm{causal}}\right)\mathbf{V},
\qquad
M^{\mathrm{causal}}_{t,s} = \begin{cases}
0, & s \le t,\\
-\infty, & s > t.
\end{cases}
\tag{0-11}
$$

Beginners often ask why we divide by $\sqrt{d_k}$ instead of dividing by $d_k$ or omitting scaling altogether. A basic independent-component variance calculation makes the reason completely transparent. Suppose one query row $\mathbf{q} = (q_1, \dots, q_{d_k})$ and one key row $\mathbf{k} = (k_1, \dots, k_{d_k})$ have independent entries, each with mean $0$ and variance $1$:

- For a single product term $q_r k_r$, the expectation is $\mathbb{E}[q_r k_r] = \mathbb{E}[q_r]\mathbb{E}[k_r] = 0$, and the variance is $\operatorname{Var}(q_r k_r) = \mathbb{E}[q_r^2 k_r^2] = \mathbb{E}[q_r^2]\mathbb{E}[k_r^2] = 1 \cdot 1 = 1$.
- Summing $d_k$ independent product terms yields the dot product $S = \sum_{r=1}^{d_k} q_r k_r$, whose variance grows linearly to $\operatorname{Var}(S) = d_k$, giving a standard deviation of $\sqrt{d_k}$.
- At head dimension $d_k = 128$, the standard deviation reaches $\sqrt{128} \approx 11.31$. Unscaled logits routinely swing into $[-25, +25]$, pushing Softmax into near one-hot saturation `[0, ..., 1, ..., 0]` where local gradients vanish and backpropagation stalls.
- Dividing by $\sqrt{d_k}$ gives $\operatorname{Var}(S/\sqrt{d_k}) = \frac{1}{d_k}\operatorname{Var}(S) = 1$. Whether $d_k$ is $64$ or $128$, the scaled scores remain near unit variance and gradients stay healthy. By contrast, dividing by $d_k$ would shrink the variance to $1/d_k$, collapsing logits near $0$ and forcing attention toward a blurry uniform average that loses sharp focus.

#### 3. Complete Hand Calculation: Asymmetric $2 \times 2$ Causal Self-Attention

To verify the exact operation order of scaling, causal masking, and Softmax, let us work through a small **asymmetric** $2 \times 2$ example entry by entry (using numbers distinct from exercise `E00-08` for independent practice). Take sequence length $T = 2$ and head dimension $d_k = d_v = 2$, with:

- Query matrix $\mathbf{Q} = \begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix}$, key matrix $\mathbf{K} = \begin{bmatrix} 1 & -1 \\ 2 & 0 \end{bmatrix}$, and value matrix $\mathbf{V} = \begin{bmatrix} 2 & 4 \\ 6 & 0 \end{bmatrix}$.

**Step 1: Compute the raw dot-product score matrix $\mathbf{S} = \mathbf{Q}\mathbf{K}^\top$.** Each entry is $S_{t,s} = \mathbf{q}_t^\top \mathbf{k}_s$:

- $S_{1,1} = 1 \cdot 1 + 0 \cdot (-1) = 1$ and $S_{1,2} = 1 \cdot 2 + 0 \cdot 0 = 2$;
- $S_{2,1} = 1 \cdot 1 + 1 \cdot (-1) = 0$ and $S_{2,2} = 1 \cdot 2 + 1 \cdot 0 = 2$.

**Step 2: Multiply by the scaling factor $1/\sqrt{2} \approx 0.707107$.** Notice that Row 1, Column 2 (position 1 peeking ahead at future position 2) starts with raw score $2$ and becomes approximately $+1.414214$ after scaling:

$$
\mathbf{S} = \mathbf{Q}\mathbf{K}^\top = \begin{bmatrix} 1 & 2 \\ 0 & 2 \end{bmatrix},
\qquad
\frac{\mathbf{S}}{\sqrt{2}} \approx \begin{bmatrix} 0.707107 & 1.414214 \\ 0.000000 & 1.414214 \end{bmatrix}.
$$

**Step 3: Add the causal mask $\mathbf{M}^{\mathrm{causal}} = \begin{bmatrix} 0 & -\infty \\ 0 & 0 \end{bmatrix}$ *before* Softmax.** This overwrites Row 1’s future peek $+1.414214$ with $-\infty$. Why can we not run Softmax first and simply zero out the upper triangle afterward? Plugging Row 1 directly into the exponential proves why: $e^{0.707107} \approx 2.028115$ and $e^{1.414214} \approx 4.113250$, summing to $6.141365$. Softmax before masking would assign only $2.028115 / 6.141365 \approx 0.330238$ to the valid past token and let the future token steal $4.113250 / 6.141365 \approx 0.669762$. Zeroing out the future entry afterward leaves row weights summing to $0.330238 \ne 1$, breaking probability normalization, shrinking output magnitude by a factor of three, and still leaking future-token perturbations through the denominator during backpropagation. **Only adding $-\infty$ prior to Softmax** guarantees $e^{-\infty} = 0$ vanishes cleanly from both numerator and denominator.

**Step 4: Apply numerically stable row-wise Softmax.** Row 1 is $[0.707107, -\infty]$, so the valid entry receives all probability mass: $[1, 0]$. For Row 2, $[0, \sqrt{2}]$, shift by the row maximum $m = \sqrt{2} \approx 1.414214$ to obtain $[-\sqrt{2}, 0]$. Taking exponentials yields $e^{-\sqrt{2}} \approx 0.243117$ and $e^0 = 1$, giving $A_{2,1} = \frac{0.243117}{1.243117} \approx 0.195570$ and $A_{2,2} = \frac{1}{1.243117} \approx 0.804430$, which sum exactly to $1$.

**Step 5: Multiply $\mathbf{O} = \mathbf{A}\mathbf{V}$ to obtain the output representation.** Combining Steps 3 through 5:

$$
\mathbf{A} = \operatorname{softmax}\!\left(\frac{\mathbf{S}}{\sqrt{2}} + \mathbf{M}^{\mathrm{causal}}\right)
\approx \begin{bmatrix} 1.000000 & 0.000000 \\ 0.195570 & 0.804430 \end{bmatrix},
\qquad
\mathbf{O} = \mathbf{A}\mathbf{V}
\approx \begin{bmatrix} 2.0000 & 4.0000 \\ 5.2177 & 0.7823 \end{bmatrix}.
$$

Verify both rows: Row 1 outputs $1 \cdot [2, 4] + 0 \cdot [6, 0] = [2.0000, 4.0000]$, equal to $\mathbf{v}_1^\top$. Even if you replace future value $\mathbf{v}_2$ with $[999, -999]$, Row 1 does not budge by a single decimal digit. Row 2 outputs $0.195570 \times 2 + 0.804430 \times 6 = 0.391140 + 4.826580 \approx 5.2177$ and $0.195570 \times 4 + 0.804430 \times 0 \approx 0.7823$, a clean convex combination of both value vectors.

![Figure 90: Causal attention mask, Grouped-Query Attention (GQA) head sharing, and incremental KV-cache reuse](../figures_en/fig90_concept_causal_gqa.png)

> **Figure 90 reading guide**: The shaded lower triangle on the left corresponds to the valid region $M^{\mathrm{causal}}_{t,s}=0$ in Eq. `(0-11)`, while the light upper triangle is masked with $-\infty$. The center panel shows how multiple query heads ($Q$ heads) share fewer key/value heads ($K/V$ heads), compressing KV-cache width by $1/g_{\mathrm{gqa}}$. The right panel shows how incremental decoding appends only a single new row $(\mathbf{k}_t, \mathbf{v}_t)$ without recomputing the historical matrix.

#### 4. Autoregressive Incremental KV-Cache Reuse Trace ($t=1 \to t=2 \to t=3$)

Causal masking does more than prevent future leakage during training; it enables a transformative inference optimization: **past keys $\mathbf{k}_s$ and values $\mathbf{v}_s$ never change when future tokens arrive**. Tracing the first three generation steps $t = 1, 2, 3$ makes the reuse pattern unmistakable:

| Decode step | New input token | Newly computed vectors | History read from KV cache | Attention dot-product shape | Cache update |
| :--- | :--- | :--- | :--- | :--- | :--- |
| $t = 1$ | $\mathbf{x}_1$ | $\mathbf{q}_1, \mathbf{k}_1, \mathbf{v}_1$ | Empty (self only) | $1 \times 1$ | Write $(\mathbf{k}_1, \mathbf{v}_1)$ |
| $t = 2$ | $\mathbf{x}_2$ | Only $\mathbf{q}_2, \mathbf{k}_2, \mathbf{v}_2$ | Read cached $\mathbf{k}_1, \mathbf{v}_1$ | $1 \times 2$ | Append $(\mathbf{k}_2, \mathbf{v}_2)$ |
| $t = 3$ | $\mathbf{x}_3$ | Only $\mathbf{q}_3, \mathbf{k}_3, \mathbf{v}_3$ | Read cached $\mathbf{K}_{1:2}, \mathbf{V}_{1:2}$ | $1 \times 3$ | Append $(\mathbf{k}_3, \mathbf{v}_3)$ |

Without a KV cache, generating each new token would require re-projecting the entire prefix $\mathbf{X}_{1:t}$ and recomputing a full $t \times t$ attention matrix, pushing total generation work to $\sum_{t=1}^T \mathcal{O}(t^2 d_k) = \mathcal{O}(T^3 d_k)$. With KV caching enabled, step $t$ computes only **one** new query row $\mathbf{q}_t \in \mathbb{R}^{1 \times d_k}$ and **one** new key-value pair $(\mathbf{k}_t, \mathbf{v}_t)$, slashing single-step attention compute from $\mathcal{O}(t^2 d_k)$ to $\mathcal{O}(t d_k)$ and total work to $\mathcal{O}(T^2 d_k)$.

However, engineering offers no free lunch: KV caching trades **VRAM capacity and memory bandwidth** for saved FLOPs. During single-token decode ($q_{\mathrm{len}} = 1$), every GPU layer must stream the entire historical $\mathbf{K}_{1:t}, \mathbf{V}_{1:t}$ cache out of memory just to perform a modest number of multiply-add operations. Consequently, long-context real-time audio serving shifts decisively from **compute-bound** to **memory-bound**.

#### 5. Binary VRAM Byte Ledger for MHA, GQA, and MQA (`KiB / MiB / GiB`)

Suppose a Transformer backbone has $L_{\mathrm{lyr}}$ layers, batch size $B$, $n_h$ query heads, $n_{\mathrm{kv}}$ stored key/value heads, head dimension $d_k$ (assuming $d_v = d_k$), sequence length $T$, and element width $b_{\mathrm{elem}}$ bytes ($2\ \mathrm{B}$ for FP16/BF16, $1\ \mathrm{B}$ for FP8/INT8). Because keys and values are stored separately, the exact KV-cache byte budget and group compression factor are (strictly in binary units: $1\ \mathrm{KiB} = 1024\ \mathrm{B}$, $1\ \mathrm{MiB} = 1024^2\ \mathrm{B}$, $1\ \mathrm{GiB} = 1024^3\ \mathrm{B}$):

$$
M_{\mathrm{KV}} = 2 \cdot L_{\mathrm{lyr}} \cdot B \cdot n_{\mathrm{kv}} \cdot T \cdot d_k \cdot b_{\mathrm{elem}},
\qquad
g_{\mathrm{gqa}} = \frac{n_h}{n_{\mathrm{kv}}}.
$$

Setting $n_{\mathrm{kv}} = n_h$ gives standard Multi-Head Attention (MHA); setting $1 < n_{\mathrm{kv}} < n_h$ yields Grouped-Query Attention (GQA, where each group of $g_{\mathrm{gqa}}$ query heads shares one K/V head pair); and setting $n_{\mathrm{kv}} = 1$ yields Multi-Query Attention (MQA, where all query heads share a single K/V pair). GQA dominates modern speech and multimodal backbones because each query head still retains its own independent $\mathbf{W}_Q^{(h)}$ projection to ask distinct retrieval questions while sharing fewer archive labels and payloads ($\mathbf{K}, \mathbf{V}$), preserving nearly full MHA quality at $1/4$ or $1/8$ the cache footprint.

For a representative backbone with $L_{\mathrm{lyr}} = 32$, $n_h = 32$, $d_k = 128$, and FP16 ($b_{\mathrm{elem}} = 2\ \mathrm{B}$), the table below computes the exact binary VRAM ledger for a **1-hour ($3600\ \mathrm{s}$) voice session** ($T = 45{,}000$ tokens at $12.5\ \mathrm{Hz}$, $T = 180{,}000$ tokens at $50\ \mathrm{Hz}$):

| Configuration | Frame rate / length $T$ | $n_{\mathrm{kv}}$ (factor $g_{\mathrm{gqa}}$) | Per-token 32-layer cost | $B=1$ total VRAM | $B=16$ total VRAM |
| :--- | :--- | :--- | :--- | :--- | :--- |
| MHA baseline (high rate) | $50\ \mathrm{Hz}$ / $180{,}000$ | $32$ ($1\times$) | $512.00\ \mathrm{KiB}$ | $87.89\ \mathrm{GiB}$ | $1{,}406.25\ \mathrm{GiB}$ |
| MHA (low rate) | $12.5\ \mathrm{Hz}$ / $45{,}000$ | $32$ ($1\times$) | $512.00\ \mathrm{KiB}$ | $21.97\ \mathrm{GiB}$ | $351.56\ \mathrm{GiB}$ |
| GQA-4 (sweet spot) | $12.5\ \mathrm{Hz}$ / $45{,}000$ | $8$ ($4\times$) | $128.00\ \mathrm{KiB}$ | $5.49\ \mathrm{GiB}$ | $87.89\ \mathrm{GiB}$ |
| MQA (extreme sharing) | $12.5\ \mathrm{Hz}$ / $45{,}000$ | $1$ ($32\times$) | $16.00\ \mathrm{KiB}$ | $0.69\ \mathrm{GiB}$ | $10.99\ \mathrm{GiB}$ |

This ledger explains why Chapters 2 and 3 invest heavily in compressing speech token rates down to $12.5\ \mathrm{Hz}$: **cutting frame rate by $4\times$ ($50 \to 12.5\ \mathrm{Hz}$) and adding GQA-4 head sharing ($32 \to 8$) multiply together for a full $16\times$ reduction in KV memory and decode bandwidth ($87.89\ \mathrm{GiB} \to 5.49\ \mathrm{GiB}$)**. A quick bandwidth sanity check makes the hardware stakes immediate: at the end of a 1-hour session ($T = 45{,}000$), keeping up with real-time $12.5\ \mathrm{Hz}$ decoding on just one GQA-4 stream demands reading $5.49 \times 12.5 \approx 68.66\ \mathrm{GiB/s}$ of sustained memory bandwidth; serving $B = 16$ independent streams concurrently demands roughly $1{,}098.63\ \mathrm{GiB/s}$ just for KV-cache reads—the exact pressure driving KV quantization and sliding-window eviction in Chapters 12 and 13.

During **training** (when all $T$ tokens run in parallel), the dominant memory spike comes from a different matrix: the $T \times T$ score matrix $\mathbf{Q}\mathbf{K}^\top$. At $T = 45{,}000$ in FP16 ($2\ \mathrm{B}$), materializing that matrix in HBM requires $45{,}000^2 \times 2\ \mathrm{B} = 4.05 \times 10^9\ \mathrm{B} \approx 3.77\ \mathrm{GiB}$ for a **single head**, and $120.70\ \mathrm{GiB}$ for 32 heads in **just one layer**. FlashAttention (used in Chapters 9 and 10) avoids ever writing the full $T \times T$ matrix to HBM by tiling blocks inside tiny on-chip SRAM and tracking online running maxima $m$, collapsing attention activation memory from $\mathcal{O}(T^2)$ back down to $\mathcal{O}(T)$.

**From one attention head to a full Transformer block (4-step pipeline)**: Whenever you inspect an omni audio backbone diagram in Chapter 6, trace this simple four-step loop: (1) apply `RMSNorm` (`§0.1.3`); (2) run causal GQA attention with `RoPE` (`§0.2.5`) to mix context across frames; (3) add a residual skip connection $\mathbf{h} = \mathbf{x} + \operatorname{Attn}(\operatorname{RMSNorm}(\mathbf{x}))$ so gradients flow cleanly; and (4) apply a second `RMSNorm` plus a feed-forward network (FFN) with another residual skip. A 32-layer audio language model simply repeats those four steps 32 times.

**Implementation caveat (group-repeat vs. cycle-tile)**: When expanding $n_{\mathrm{kv}} = 2$ key/value heads to match $n_h = 4$ query heads in custom GQA code, the correct mapping is **contiguous group-repeat (`repeat`)**, producing head order `[0, 0, 1, 1]` so query heads 0–1 share K/V head 0 and query heads 2–3 share K/V head 1. Mistakenly using cycle-tile (`tile`) yields `[0, 1, 0, 1]`—the tensor shape matches and no runtime error fires, yet the pretrained query/key pairing is silently scrambled, causing severe semantic degradation (see Appendix A `E20-14` for the full debugging walkthrough). To drag sequence length and GQA ratio interactively, open [Lab 6: Quantization, VRAM & Spatial Acoustics Lab](../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en).

<a name="sec-0-2-5"></a>

### 0.2.5 1D Rotary Positional Embeddings (1D RoPE): Orthogonal Relative Rotations and Frequency-Band Decay

The raw dot product $\mathbf{q}_m^\top \mathbf{k}_n$ is completely permutation-invariant: if you shuffle an audio sequence backward without positional encoding, the model outputs the exact same shuffled representations and cannot tell “I called you” apart from “you called me.” Position indices $m$ and $n$ must therefore enter the attention score explicitly.

#### 1. Why Additive Absolute Positional Encodings Pollute Inner Products

Early Transformers added fixed or learned position vectors straight onto token embeddings: $\tilde{\mathbf{x}}_m = \mathbf{x}_m + \mathbf{p}_m$. Expanding the resulting attention dot product creates four terms:

- $\mathbf{x}_m^\top \mathbf{x}_n$ (pure content similarity)
- $\mathbf{x}_m^\top \mathbf{p}_n + \mathbf{p}_m^\top \mathbf{x}_n$ (content-by-absolute-position cross terms)
- $\mathbf{p}_m^\top \mathbf{p}_n$ (absolute position bias)

The trouble surfaces immediately in long streaming audio. When a 40-minute conversation triggers sliding-window eviction to drop the oldest 10 minutes from the KV cache, a frame originally stamped with absolute position $m = 30{,}000$ shifts into a new relative window where its offset looks totally different. Additive position embeddings tie representations to absolute coordinates and introduce hard-to-control cross terms. What we actually want is clean and shift-invariant: **the inner product between frame $m$’s query and frame $n$’s key should depend strictly on their contents and relative distance $m - n$**.

#### 2. Multi-Speed Clock-Hand Intuition and Orthogonal Derivation (Equation `(0-12)`)

1D Rotary Positional Embeddings (1D RoPE) split even-width $d_k$ vectors $\mathbf{q}_m$ and $\mathbf{k}_n$ into $d_k/2$ independent 2D planes. Each plane $i \in \{0, 1, \dots, d_k/2 - 1\}$ behaves like a clock hand spinning at a fixed angular speed $\theta_i$:

- **High-frequency plane ($i = 0$, fast second hand)**: Highest angular speed, $\theta_0 = 1\ \mathrm{rad/token}$, completing one full circle every $2\pi \approx 6.28$ tokens. It excels at separating adjacent consonants, syllable boundaries, and fine timing within 200 ms.
- **Low-frequency plane ($i = d_k/2 - 1$, slow hour hand)**: Tiny angular speed, taking tens of thousands or millions of tokens to finish one revolution. Even across multi-minute turns, the phase shift stays gentle, tracking paragraph-level dialogue context.

On each 2D plane, RoPE multiplies the vector by the orthogonal rotation matrix $\mathbf{R}_{\Theta, m}^{(i)}$ for angle $m\theta_i$:

$$
\mathbf{R}_{\Theta, m}^{(i)} =
\begin{bmatrix}
\cos(m\theta_i) & -\sin(m\theta_i) \\
\sin(m\theta_i) & \cos(m\theta_i)
\end{bmatrix},
\qquad
\theta_i = B_{\mathrm{rope}}^{-2i/d_k},
\qquad
\bigl(\mathbf{R}_{\Theta, m}^{(i)}\mathbf{q}_m^{(i)}\bigr)^\top
\bigl(\mathbf{R}_{\Theta, n}^{(i)}\mathbf{k}_n^{(i)}\bigr)
= \bigl(\mathbf{q}_m^{(i)}\bigr)^\top \mathbf{R}_{\Theta, n-m}^{(i)} \mathbf{k}_n^{(i)}.
\tag{0-12}
$$

Three short trigonometric steps verify the right-hand identity and prove that absolute positions $m$ and $n$ vanish completely:

1. Because $\mathbf{R}$ is orthogonal, its transpose equals its inverse rotation: $\bigl(\mathbf{R}_{\Theta, m}^{(i)}\bigr)^\top = \mathbf{R}_{\Theta, -m}^{(i)}$ (simply flip the signs of the off-diagonal entries).
2. Multiplying $\mathbf{R}_{\Theta, -m}^{(i)} \mathbf{R}_{\Theta, n}^{(i)}$ via angle-addition identities yields $\cos(-m\theta_i)\cos(n\theta_i) - \sin(-m\theta_i)\sin(n\theta_i) = \cos((n-m)\theta_i)$ in the top-left entry and $-\sin((n-m)\theta_i)$ in the top-right entry, collapsing directly into $\mathbf{R}_{\Theta, n-m}^{(i)}$.
3. Its determinant is $\cos^2(m\theta_i) + \sin^2(m\theta_i) = 1$, so rotation **strictly preserves vector norms**: $\|\mathbf{R}_{\Theta, m}^{(i)}\mathbf{q}_m^{(i)}\|_2 = \|\mathbf{q}_m^{(i)}\|_2$. Consequently, RoPE leaves the dot-product variance scaling from `§0.2.4` untouched and coexists seamlessly with $1/\sqrt{d_k}$.

#### 3. Wavelength Schedule, Anchor Calculation 0-2, and Figure 4 Reading Guide

The number of tokens required for plane $i$ to rotate a full $2\pi$ radians is its **wavelength** $\lambda_i = \frac{2\pi}{\theta_i} = 2\pi B_{\mathrm{rope}}^{2i/d_k}$. The table below compares four representative planes at $d_k = 128$ as the rotary base $B_{\mathrm{rope}}$ increases from $10^4$ to $10^6$:

| Plane index $i$ | $\theta_i$ ($B_{\mathrm{rope}}=10^4$) | Wavelength $\lambda_i$ ($10^4$) | $\theta_i$ ($B_{\mathrm{rope}}=10^6$) | Wavelength $\lambda_i$ ($10^6$) |
| :--- | :--- | :--- | :--- | :--- |
| $i = 0$ (fastest second hand) | $1.000000$ | $6.28$ | $1.00000000$ | $6.28$ |
| $i = 21$ (local prosody) | $0.048697$ | $129.03$ | $0.01074608$ | $584.70$ |
| $i = 42$ (multi-turn context) | $0.002371$ | $2{,}649.60$ | $0.00011548$ | $54{,}410.14$ |
| $i = 63$ (slowest hour hand) | $0.000115$ | $54{,}410.14$ | $0.00000124$ | $5{,}063{,}255.79$ |

With $B_{\mathrm{rope}} = 10^6$, the slowest plane ($i = 63$) stretches its wavelength to roughly $5{,}063{,}256$ tokens. Even across a full hour of $12.5\ \mathrm{Hz}$ audio ($45{,}000$ frames), the slowest hand turns less than $1\%$ of a circle, preventing wrap-around aliasing at long horizons:

$$
\lambda_i = 2\pi B_{\mathrm{rope}}^{2i/d_k},
\qquad
\mathbf{R}_{-\pi/2}\begin{bmatrix} 2 \\ 0 \end{bmatrix}
= \begin{bmatrix} 0 & 1 \\ -1 & 0 \end{bmatrix}\begin{bmatrix} 2 \\ 0 \end{bmatrix}
= \begin{bmatrix} 0 \\ -2 \end{bmatrix},
\qquad
\begin{bmatrix} 0 \\ -2 \end{bmatrix}^\top \begin{bmatrix} 0 \\ 3 \end{bmatrix} = -6.
$$

**Anchor Calculation 0-2 (shift invariance by hand)**: Fix a single 2D plane ($d_k = 2$) with $\theta_0 = \pi/2$ and content vectors $\mathbf{q} = [2, 0]^\top$, $\mathbf{k} = [0, 3]^\top$. At positions $m = 2$ and $n = 3$ (relative offset $n - m = +1$, i.e., $m - n = -1$), rotating $\mathbf{q}$ by $(m-n)\theta_0 = -\pi/2$ gives $[0, -2]^\top$, whose dot product with $\mathbf{k} = [0, 3]^\top$ equals $-6$. Shifting the entire utterance forward to $m = 102$ and $n = 103$ preserves $m - n = -1$, so the inner product remains exactly $-6$. Reversing the order so $m - n = +1$ ($m = 3, n = 2$) flips the relative angle to $+\pi/2$ and negates the dot product cleanly to $+6$.

![Figure 4: 1D RoPE relative-distance decay across rotary bases and joint frame-rate/GQA KV-memory reduction](../figures_en/fig04_ch00_rope_kv_growth.png)

> **Figure 4 reading guide**: Panel 4(a) plots the average cosine similarity across all $64$ 2D planes at $d_k = 128$, namely $\frac{1}{64}\sum_{i=0}^{63}\cos(\Delta\theta_i)$, versus relative distance $\Delta = |m - n|$. Notice a subtle, counterintuitive effect verified directly in Python: **this multi-plane decay is not strictly monotonic**. At lag $\Delta = 128$, $B_{\mathrm{rope}} = 10^4$ has already dropped to $0.33279$, whereas $B_{\mathrm{rope}} = 10^5$ reads $0.58218$—actually *higher* than $B_{\mathrm{rope}} = 10^6$ at $0.53751$—and $B_{\mathrm{rope}} = 10^6$ rebounds back up to $0.58911$ at $\Delta = 256$ due to constructive phase interference across planes. Long-context papers should therefore never describe RoPE as a smooth monotonic exponential decay. Panel 4(b) visualizes the `§0.2.4` VRAM ledger: switching a 1-hour session from $50\ \mathrm{Hz}$ MHA ($87.89\ \mathrm{GiB}$) to $12.5\ \mathrm{Hz}$ GQA-4 ($5.49\ \mathrm{GiB}$) cuts memory by exactly $16\times$.

**KV-cache rotation order and streaming chunk offsets**: Implementations normally apply the absolute rotation $n\theta_i$ to $\mathbf{k}_n$ *before* storing it in the KV cache, so each decode step rotates only the single new $\mathbf{q}_m$ instead of re-rotating tens of thousands of cached keys. A notorious streaming bug occurs when chunk 2 (starting at global frame $t = 500$) accidentally resets its local position ID back to $m = 0$, tricking frame 500 into colliding with frame 0 and destroying relative distances $m - n$. Always maintain **globally monotonic position IDs** across chunks (or apply a uniform inverse shift rotation upon sliding-window eviction).

**Generalizing to 3D `TMRoPE`**: When Chapter 6 moves to multi-stream omni-modal architectures—where video frames, microphone audio frames, and text tokens no longer sit on a single 1D timeline—1D RoPE generalizes naturally to **3D `TMRoPE`**, allocating separate rotary bands to time, height, and width. Explore those phase rotations interactively in [Lab 2: Multi-Stream Layout & Spatio-Temporal RoPE Lab](../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en).

<a name="sec-0-2-6"></a>

### 0.2.6 Minimal Sequential Decision-Making (MDP) & Off-Policy Importance Sampling Bridge

The first five subsections cover everything needed for pretraining and supervised fine-tuning (SFT). However, when Chapters 7 and 10 ask a speech model to **lower word error rate (WER), preserve speaker similarity, and stop speaking immediately upon barge-in**, cross-entropy teacher forcing (`§0.1.4`) hits a wall. Teacher forcing only penalizes single-step token mistakes while conditioning on ground-truth prefixes. At inference time, one early acoustic slip compounds frame by frame (**exposure bias**), and real utterance-level objectives such as WER, speaker cosine similarity, and format-rule checks are typically **non-differentiable**.

To connect full-utterance autoregressive generation to reinforcement learning, we need only three minimal mathematical bridges: an episodic Markov decision process (MDP) with policy gradients, off-policy importance sampling with clipping, and critic-free group-relative advantages (GRPO).

#### 1. Casting Autoregressive Audio Generation as an Episodic MDP (Equation `(0-13)`)

View “given prompt $x$, autoregressively sample a $T$-token reply $y = a_{1:T}$” as a finite-horizon episodic MDP:

- **State $s_t = (x, a_{1:t-1})$**: The original prompt concatenated with all text or audio tokens generated through step $t - 1$.
- **Action $a_t \in \mathcal{V}$**: The next discrete token sampled from vocabulary $\mathcal{V}$ at step $t$.
- **Deterministic transition**: Selecting $a_t$ deterministically appends it to form $s_{t+1} = (s_t, a_t)$; there is no extra environment stochasticity.
- **Policy $\pi_\theta(a_t \mid s_t)$**: Simply the Softmax output head of our Transformer at step $t$.
- **Episode return $R(x, a_{1:T})$**: A verifiable scalar reward awarded once the utterance finishes, such as $1 - \mathrm{WER}$, speaker cosine similarity, or a $0/1$ rule-compliance score.

The trajectory likelihood factorization and the score-function (REINFORCE) policy-gradient identity read:

$$
\pi_\theta(a_{1:T}\mid x) = \prod_{t=1}^{T} \pi_\theta(a_t \mid s_t),
\qquad
\nabla_\theta \mathbb{E}_{y\sim\pi_\theta}\!\left[R(x,y)\right]
= \mathbb{E}_{y\sim\pi_\theta}\!\left[R(x,y)\sum_{t=1}^{T}\nabla_\theta \ln \pi_\theta(a_t \mid s_t)\right].
\tag{0-13}
$$

How can a non-differentiable black-box reward yield a valid gradient over discrete token sampling? Three lines of elementary calculus over finite vocabulary $\mathcal{V}$ prove it:

1. Expand the expectation and move $\nabla_\theta$ inside the sum: $\nabla_\theta \sum_y \pi_\theta(y\mid x) R(x,y) = \sum_y R(x,y)\nabla_\theta \pi_\theta(y\mid x)$ (the black-box verifier $R(x,y)$ does not depend on $\theta$).
2. Apply the log-derivative identity $\nabla_\theta \ln f(\theta) = \frac{\nabla_\theta f(\theta)}{f(\theta)}$ to rewrite $\nabla_\theta \pi_\theta(y\mid x) = \pi_\theta(y\mid x)\nabla_\theta \ln \pi_\theta(y\mid x)$.
3. Fold $\pi_\theta(y\mid x)$ back into the expectation $\mathbb{E}_{y\sim\pi_\theta}[\cdot]$ and expand $\ln \prod_{t=1}^T \pi_\theta(a_t\mid s_t) = \sum_{t=1}^T \ln \pi_\theta(a_t\mid s_t)$ to recover the right-hand side of Eq. `(0-13)`.

**Degenerate sanity check (constant reward & baseline invariance)**: If every output $y$ receives the exact same constant reward $R(x,y) \equiv c$, the expected gradient must be zero. Substituting gives $\sum_y c\,\nabla_\theta \pi_\theta(y\mid x) = c\,\nabla_\theta \sum_y \pi_\theta(y\mid x) = c\,\nabla_\theta 1 = 0$. This three-line proof immediately justifies **subtracting any action-independent baseline $b(x)$ from $R(x,y)$ without biasing the expected gradient**. A quick numeric check shows why baselines matter so dramatically: if two replies score raw rewards $100$ and $101$, the mean squared reward magnitude is $(100^2 + 101^2)/2 = 10{,}100.5$, drowning the signal in a huge shared constant. Subtracting baseline $b = 100.5$ turns them into $-0.5$ and $+0.5$, slashing the mean square to $0.25$—a variance-scale drop of $40{,}402\times$.

#### 2. Off-Policy Importance Sampling, Ratio Explosion, and Clipping (Equation `(0-14)`)

In real speech training, decoding 8 full spoken-audio rollouts takes seconds. Throwing those samples away after a single gradient step (strictly on-policy) wastes most GPU time waiting on autoregressive generation. Instead, practical pipelines draw a batch of rollouts once from an older snapshot $\pi_{\mathrm{old}}$ and run several gradient updates on $\pi_\theta$ using those cached trajectories (**off-policy** updates).

To keep expectations unbiased under the shift from $\pi_{\mathrm{old}}$ to $\pi_\theta$, we insert the **importance sampling ratio** $\rho$ (valid whenever $\pi_{\mathrm{old}}(y\mid x) > 0$ everywhere $\pi_\theta(y\mid x) > 0$):

$$
\mathbb{E}_{y\sim\pi_\theta}[f(y)]
= \mathbb{E}_{y\sim\pi_{\mathrm{old}}}\!\left[\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{old}}(y\mid x)}\,f(y)\right],
\qquad
\rho_t(\theta) = \frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{old}}(a_t\mid s_t)},
\qquad
L^{\mathrm{clip}}_t(\theta) = \min\!\Bigl(\rho_t\hat{A},\;\operatorname{clip}(\rho_t,\,1-\varepsilon_{\mathrm{clip}},\,1+\varepsilon_{\mathrm{clip}})\hat{A}\Bigr).
\tag{0-14}
$$

In the on-policy limit $\pi_\theta = \pi_{\mathrm{old}}$, the ratio collapses cleanly to $\rho_t = 1$. Once the policies diverge, however, raw ratios can explode. A **3-action hand calculation** illustrates clipping in action:

- Suppose the vocabulary has 3 tokens with old probabilities $\pi_{\mathrm{old}} = [0.70,\, 0.28,\, 0.02]^\top$, and the rollout happens to sample the rare action $a = 3$ ($\pi_{\mathrm{old}}(3) = 0.02$).
- After two gradient steps, the updated policy shifts to $\pi_\theta = [0.50,\, 0.20,\, 0.30]^\top$. The raw importance ratio jumps to $\rho = 0.30 / 0.02 = \mathbf{15.0}$.
- Multiplied directly by positive advantage $\hat{A} = +1$, one lucky rare sample would get amplified $15\times$ and destabilize training. With symmetric clipping $\varepsilon_{\mathrm{clip}} = 0.20$, $\operatorname{clip}(15.0, 0.80, 1.20) = \mathbf{1.20}$, and $\min(15.0, 1.20) = 1.20$ cleanly caps the update.

| Advantage sign | Ratio zone ($\varepsilon_{\mathrm{clip}}=0.20$) | Value of $\min(\rho_t\hat{A}, \operatorname{clip}(\rho_t)\hat{A})$ | Gradient behavior & intuition |
| :--- | :--- | :--- | :--- |
| $\hat{A} > 0$ (good action) | $\rho_t > 1.20$ | $1.20\,\hat{A}$ (constant) | **Zeroed out**: stops over-pushing good tokens |
| $\hat{A} > 0$ (good action) | $\rho_t < 0.80$ | $\rho_t\,\hat{A}$ (active) | **Active**: lets under-weighted good tokens recover |
| $\hat{A} < 0$ (bad action) | $\rho_t < 0.80$ | $0.80\,\hat{A}$ (constant) | **Zeroed out**: prevents crushing probability to $0$ |
| $\hat{A} < 0$ (bad action) | $\rho_t > 1.20$ | $\rho_t\,\hat{A}$ (active) | **Active**: pushes inflated bad tokens back down |

**Long-sequence ratio explosion warning**: Multiplying per-token ratios across a 200-token audio sequence $\prod_{t=1}^{200} \rho_t$ compounds tiny per-token drifts exponentially: $\rho_t = 1.05$ at every step blows up to $1.05^{200} \approx \mathbf{17{,}292.58}$, while $\rho_t = 0.95$ collapses to $0.95^{200} \approx \mathbf{0.000035}$. That is why GSPO (Chapter 10, `§10.4`) replaces the raw product with the **sequence geometric-mean ratio** $s_j(\theta) = \bigl(\pi_\theta(y_j\mid x)/\pi_{\mathrm{old}}(y_j\mid x)\bigr)^{1/\lvert y_j\rvert}$ to keep variance on a stable token-scale footing. Practical objectives also add a gentle KL penalty $\beta D_{\mathrm{KL}}(\pi_\theta \| \pi_{\mathrm{ref}})$ against a frozen reference policy to discourage reward hacking into garbled speech.

#### 3. Critic-Free Group-Relative Advantage & Population Std `ddof=0` (Equation `(0-15)`)

Standard PPO trains a separate Critic network roughly as large as the policy itself to estimate the baseline $b(x)$, nearly doubling VRAM footprint for audio LLMs. GRPO eliminates the Critic completely: **sample a group of $G$ replies $\{y_1, \dots, y_G\}$ for the same prompt $x$, score them with scalar rewards $\{r_1, \dots, r_G\}$, and standardize each reward relative to the group mean and population standard deviation**:

$$
\mu_R = \frac{1}{G}\sum_{j=1}^{G} r_j,
\qquad
\sigma_R = \sqrt{\frac{1}{G}\sum_{j=1}^{G}(r_j - \mu_R)^2},
\qquad
\hat{A}_j = \frac{r_j - \mu_R}{\sigma_R + \delta}.
\tag{0-15}
$$

Watch one subtle implementation detail: **Eq. `(0-15)` uses the population standard deviation (`ddof=0`, dividing by $G$), not the unbiased sample standard deviation (`ddof=1`, dividing by $G - 1$)**. Let us work through $G = 4$ rollouts with $\delta \to 0$ and reward vector $\mathbf{r} = [1.0,\, 0.8,\, 0.6,\, 0.0]^\top$:

$$
\mu_R = \frac{1.0 + 0.8 + 0.6 + 0.0}{4} = 0.60,
\qquad
\sigma_R^2 = \frac{0.4^2 + 0.2^2 + 0.0^2 + (-0.6)^2}{4} = \frac{0.56}{4} = 0.14,
\qquad
\sigma_R = \sqrt{0.14} \approx 0.374166,
$$
$$
\hat{\mathbf{A}} = \frac{[+0.4,\; +0.2,\; 0.0,\; -0.6]^\top}{0.374166}
\approx [+1.0690,\; +0.5345,\; 0.0000,\; -1.6036]^\top.
$$

Sanity check: the four advantages sum exactly to zero ($+1.0690 + 0.5345 + 0.0000 - 1.6036 \approx 0$), reinforcing the strongest rollout and suppressing below-average ones. By contrast, accidentally passing `ddof=1` (dividing by $3$) yields $\sigma_R \approx 0.432049$ and shrinks all advantage magnitudes to $[+0.9258, +0.4629, 0.0000, -1.3887]^\top$.

Mapping those abstract numbers to a real voice-assistant request (“Move tomorrow’s 3 PM meeting back by half an hour”) makes the reward signal concrete:

| Rollout | Spoken response outcome | Verifiable reward $r_j$ | Deviation $r_j - 0.60$ | Standardized advantage $\hat{A}_j$ (`ddof=0`) |
| :--- | :--- | :--- | :--- | :--- |
| $y_1$ | Clean & exact: “Moved to 3:30 PM tomorrow.” | $1.0$ | $+0.40$ | $+1.0690$ (strong reinforce) |
| $y_2$ | Correct with filler word: “Um, moved to 3:30 PM.” | $0.8$ | $+0.20$ | $+0.5345$ (mild reinforce) |
| $y_3$ | Correct info, trailing syllable clipped | $0.6$ | $0.00$ | $0.0000$ (neutral) |
| $y_4$ | Wrong time: “Moved to 2:30 PM tomorrow.” | $0.0$ | $-0.60$ | $-1.6036$ (strong suppress) |

**Zero-variance failure boundary & GRPO vs. DiffRO preview**: If all four rollouts in a binary-reward group succeed (`[1,1,1,1]`) or all four fail (`[0,0,0,0]`), then $\sigma_R = 0$ and every numerator $r_j - \mu_R = 0$, so **the entire group produces zero gradient**. Chapter 10 explores two complementary alignment paths:

- **GRPO (black-box discrete rewards)**: Relies on Eqs. `(0-13)–(0-15)` so it works with any non-differentiable ASR WER scorer or rule verifier, at the cost of rollout sampling.
- **DiffRO (differentiable reward backpropagation)**: When a reward model (such as a differentiable speaker or prosody judge) is smooth with respect to continuous audio features, it bypasses high-variance sampling by passing gradients directly through Gumbel-Softmax relaxations.

Try setting all four rewards equal inside [Lab 5: Audio RL GRPO / DiffRO Alignment Lab](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en) to watch the gradient collapse to zero in real time (Chapter 10, `§10.4`, covers dynamic filtering and curriculum sampling to mitigate this bottleneck).

<a name="sec-0-3"></a>

## 0.3 Just-in-Time Downstream Math Index & 8 Zero-GPU Exercises (E00-01 to E00-08)

Completing `§0.1–§0.2` equips you for Chapters 1 and 2 as well as every audio-RL alignment objective later in the book. To eliminate cross-chapter derivation bloat, the table below indexes all 15 bedrock equations from this chapter alongside the exact downstream sections where specialized paradigm math is derived once in full.

<a name="sec-0-3-1"></a>

### 0.3.1 Bedrock Equations & Downstream Just-in-Time Math Migration Table

| Mathematical Topic | Core Equation or Theorem | Canonical Home Location | Primary Consumer Chapters |
|---|---|---|---|
| Sampling, Aliasing & Gibbs Ringing | Eq. (0-1) $f_{\mathrm{alias}} = \lvert f - k f_s\rvert$ & $\approx 8.95\%$ step overshoot | This chapter [§0.1.1](#sec-0-1-1) | Chapters 1, 2, 3, 12, 15, 19 |
| Uniform PCM Variance Integral, Crest Factor, Bitrate & Decibels | Eqs. (0-2)–(0-3) $\Delta_{\mathrm{pcm}}^2 / 12$ & $6.0206\,B_{\mathrm{bit}} + 1.7609\ \mathrm{dB}$ | This chapter [§0.1.2](#sec-0-1-2) | Chapters 1, 3, 12, 13 |
| Cosine Similarity, Stable Softmax, Gibbs' Inequality & Asymmetric KL | Eqs. (0-4)–(0-6) $\operatorname{LSE}$, $\ln u \le u - 1$ & $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q})$ | This chapter [§0.1.3](#sec-0-1-3)–[§0.1.4](#sec-0-1-4) | Book-wide classification, distillation & RL |
| 4-Point DFT, STFT, Hann NOLA/COLA & Log-Mel Projection | Eqs. (0-7)–(0-9) WOLA $W_2[n]=1.5$ & $\mathbf{W}_{\mathrm{mel}}\lvert\mathbf{X}\rvert^2$ | This chapter [§0.2.1](#sec-0-2-1)–[§0.2.2](#sec-0-2-2) (HTK vs. Slaney in [Ch. 2 §2.1](02_acoustic-frontends-ssl.md#sec-2-1)) | Chapters 2, 3, 4, 5, 8 |
| 1D Causal Strided/Dilated Conv & 10-Layer Mimi SEANet RF | Eq. (0-10) $R_l = R_{l-1} + (k_l-1)d_l S_{l-1}$ ($4{,}280$ samples / $178.33\ \mathrm{ms}$) | This chapter [§0.2.3](#sec-0-2-3) | Chapters 2, 3 encoders & vocoders |
| $2\times 2$ Causal Attention, Binary GQA Memory Ledger & 1D RoPE | Eqs. (0-11)–(0-12) $M_{\mathrm{KV}}$ & $\mathbf{q}^\top\mathbf{R}_{n-m}\mathbf{k}$ | This chapter [§0.2.4](#sec-0-2-4)–[§0.2.5](#sec-0-2-5) | Book-wide Transformer backbones & KV caches |
| Minimal Episodic MDP, Off-Policy IS Clipping & Group Advantage | Eqs. (0-13)–(0-15) $\rho_t = \pi_\theta / \pi_{\mathrm{old}}$, $\operatorname{clip}$ & `ddof=0` advantage | This chapter [§0.2.6](#sec-0-2-6) | Chapter 7 reasoning & [Chapter 10](10_sft-preference-and-audio-rl.md) audio RL |
| VQ-VAE, STE, EMA Dead-Code Reset & RVQ | Commitment loss, rotation trick & multi-stage residual decay | **Migrated to [Chapter 3 §3.1–§3.2](03_neural-codecs-tokenizers.md#sec-3-1)** | Chapters 3, 5, 6, 8 discrete codecs |
| Implicit Lattice Quantization (FSQ / LFQ / BSQ) | Even-level pre-shift, mixed-radix bijection & two-term entropy | **Migrated to [Chapter 3 §3.2.4](03_neural-codecs-tokenizers.md#sec-3-2-4)** (with Fig. 91) | Chapters 3, 4, 5 single-stream tokenizers |
| Connectionist Temporal Classification (CTC) | Collapse operator $\mathcal{B}$, forward–backward DP & prefix beam search | **Migrated to [Chapter 4 §4.1](04_asr-translation-speaker.md#sec-4-1)** (with Fig. 144) | Chapters 2, 4 ASR & speech translation |
| Optimal-Transport Flow Matching (OT-CFM) & CFG | Straight velocity fields, Euler/Midpoint order, Sway & $w_{\mathrm{cfg}}$ | **Migrated to [Chapter 5 §5.2](05_tts-speech-generation.md#sec-5-2)** (with Fig. 92) | Chapters 5, 8, 13, 16 continuous generation |
| Multi-Stream Delay Pattern, 3D TMRoPE & Dual-Stream KV Ledger | Diagonal step count $T_a + Q - 1$, millisecond AV clock, dual KV | **Migrated to [Chapter 6 §6.1, §6.3.2, §6.4](06_multistream-omni-architectures.md#sec-6-1)** | Chapters 6, 11, 13, 18 omni backbones |
| Gate 3 Advanced Proofs & Failure Bounds | GSPO variance bound, CTMC ELBO, FOA harmonics, Kingman & Hessian | **On demand in [Appendix C](22_appendix-advanced-math.md)** | Advanced RL, diffusion, spatial & quantization |

**Gate 1A / 1B Symptom-to-Math Debugging Cheat Sheet**: Keep this quick lookup table handy whenever a minimal prototype or audio pipeline behaves unexpectedly:

| Observed Symptom | Most Likely Math / Tensor Root Cause | One-Line Fix |
| :--- | :--- | :--- |
| Pre-ringing ripples around plosive bursts or phantom low-frequency whistles after resampling | Decimating without a low-pass filter (aliasing) or brick-wall frequency zeroing ($\approx 8.95\%$ Gibbs overshoot) | Filter before decimation using a smooth transition-band polyphase anti-aliasing FIR |
| Conv stack scores well offline, yet emits rhythmic clicks when switched to chunked streaming | Symmetric `padding="same"` leaked future right-hand samples during training | Replace with strict left causal zero-padding $p_l^{\mathrm{left}} = (k_l - 1)d_l$ and zero right pad |
| Validation perplexity spikes while training loss collapses near $0$ | Causal mask applied *after* Softmax, or missing $-\infty$ upper-triangle fill | Run `scores.masked_fill(mask, float("-inf"))` before Softmax |
| GQA outputs gibberish even though tensor shapes and VRAM footprint look normal | K/V heads expanded via `tile` (`[0,1,0,1]`) instead of grouped repetition | Use `repeat_interleave(g_gqa, dim=1)` (`[0,0,1,1]`) |
| GRPO training stalls with gradient norm stuck at $0$ | All $G$ rollouts for a prompt achieved identical reward ($\sigma_R = 0$) | Check within-group reward variance; filter zero-variance groups or increase $G$ |
| Policy gradient explodes to `NaN` past token 200 on long audio | Multiplying raw per-token importance ratios $\prod_{t=1}^T \rho_t$ across long rollouts | Apply per-token symmetric clipping (Eq. `0-14`) or sequence geometric-mean ratios (Ch. 10 `§10.4`) |

**60-Second Oral Exit Self-Check (6 Readiness Questions Before Chapter 1)**: Before attempting `E00-01` through `E00-08` or turning to Chapter 1, answer each prompt aloud in about 10 seconds:

- **1. Two distinct "Gibbs" results**: How does the **Gibbs phenomenon** in signal processing differ from **Gibbs' inequality** in information theory? — *Answer:* The Gibbs phenomenon is time-domain $\operatorname{sinc}$ ringing with a universal $\approx 8.95\%$ step overshoot from brick-wall frequency truncation; Gibbs' inequality uses $\ln u \le u - 1$ to prove $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q}) \ge 0$.
- **2. Origin of `6.02 dB/bit`**: Why does adding $1\ \mathrm{bit}$ to uniform PCM raise SQNR by $\approx 6.02\ \mathrm{dB}$? — *Answer:* Halving step size $\Delta_{\mathrm{pcm}}$ quarters uniform noise variance $\Delta_{\mathrm{pcm}}^2 / 12$, multiplying linear SNR by $4$, and $10\log_{10} 4 \approx 6.0206\ \mathrm{dB}$.
- **3. Hann 50% vs. 75% WOLA**: Under dual-window WOLA, why does a periodic Hann window satisfy only NOLA at $50\%$ overlap yet constant COLA at $75\%$ overlap? — *Answer:* Squaring introduces $\frac{1}{8}\cos 2\phi$, which adds in phase at $\pi$ hop spacing ($50\%$) yet cancels across four $\pi/2$-spaced frames ($75\%$) to flat $W_2[n] = 1.5$.
- **4. Deep SEANet stride amplification**: Why does a single `(k=3, s=1)` tail conv at layer 10 of Mimi's SEANet add $1{,}920$ samples ($80\ \mathrm{ms}$) of receptive field? — *Answer:* Because incoming cumulative stride is already $S_9 = 960$, so $2$ steps at layer 10 span $2 \times 960 = 1{,}920$ raw samples.
- **5. Causal mask timing & GQA ledger**: Why must $-\infty$ precede Softmax, and by what factor does moving from $50\ \mathrm{Hz}$ MHA ($32$ heads) to $12.5\ \mathrm{Hz}$ GQA-4 ($8$ KV heads) shrink 1-hour FP16 KV memory? — *Answer:* Pre-Softmax $-\infty$ preserves $\sum A_{t,s}=1$ without future denominator leakage; $4\times$ rate cut times $4\times$ head cut yields a $16\times$ drop from $87.89\ \mathrm{GiB}$ to $5.49\ \mathrm{GiB}$.
- **6. Importance ratio explosion & zero-variance groups**: Why clip $\rho_t = \pi_\theta / \pi_{\mathrm{old}}$, and why does `[1,1,1,1]` yield zero GRPO gradient? — *Answer:* Tiny old probabilities in the denominator blow up $\rho_t$ on noisy rollouts, while identical rewards give $r_j - \mu_R = 0$ and $\sigma_R = 0$ under `ddof=0`.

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
