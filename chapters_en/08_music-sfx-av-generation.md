# Chapter 8: Music, SFX, Native Audio-Video Generation & Prompted Separation

🌐 [简体中文](../chapters/08_music-sfx-av-generation.md) ｜ **English**

Step into a virtual recording studio and you immediately meet three auditory tasks wholly distinct from speech alone. First, synthesizing full-band sound effects from a prompt like *"a glass shattering on tile during a midnight storm."* Second, turning lyrics and style tags into a four-minute stereo song with structured verses, choruses, intelligible vocals, and tight accompaniment. Third, scoring a silent video with millisecond-locked Foley—or isolating a single instrument from a dense mix using text, a visual mask, or timestamp spans.

Chapters 4–7 covered speech recognition, speech synthesis, multi-stream omni backbones, and audio understanding. This chapter closes Part II with **music, sound effects (SFX), native joint audio-video generation, and prompted separation**. One unifying architectural thread ties the entire chapter together: why non-speech generation shifted decisively from 2D U-Net latent diffusion to Diffusion Transformers (DiT) powered by `AdaLN-Zero` and optimal-transport conditional flow matching (OT-CFM), and how that continuous foundation scales to full-length songs, joint audio-video diffusion, and mixture-consistent dual-stem separation.

> **Prerequisites & Dual-Track Reading Guide (First Pass vs. Deep Dive)**: This chapter belongs to **Gate 2b** and assumes [Chapter 0](00_math-foundations.md)'s STFT/Mel and attention/RoPE, [Chapter 5 §5.2](05_tts-speech-generation.md#sec-5-2)'s OT-CFM straight flows, Euler/Midpoint ODE solvers, and CFG, plus Chapter 3's continuous VAEs and neural codecs. All 16 pure-NumPy, zero-GPU verification experiments reside in [`chapter08_experiments.py`](../codes/chapters/ch08/chapter08_experiments.py).
>
> - **🌱 First-Pass Core Track**: §8.1 (DiT AdaLN-Zero, $v$-prediction, and Dual-CFG), §8.2.1–§8.2.2 (long-form music frame-rate budgets and full-song architectures), §8.3.1–§8.3.3 (AV sync tolerance windows, MMAudio, and JAVG), and §8.4.2–§8.4.3 (SAM Audio prompted separation and SI-SDR).
> - **🔬 Second-Pass Advanced & Lineage Reading**: `[★★ Advanced]` §8.2.3 (symbolic alignment and mastering), collapsed early-stage model lineages across subsections, plus companion handbooks [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md) / [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md).

> **Companion Handbooks & Browser Labs**: Check [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md) for generative backbone source anatomy and [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md) for music and SFX dataset licensing boundaries; compare OT-CFM straight ODE trajectories against curved paths and high-CFG metallic overshoot in [Lab 3](../assets/readme/lab/lab03_flow_matching_ode.html?lang=en), and verify 3D `TMRoPE` audio-video frame synchronization in [Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en).

> **Minimal Operational Metric Box #3 (Music, SFX, Audio-Video Generation, and Separation)**: Anchor the five operational metrics recurring throughout this chapter; full definitions, splits, and the four Audio Evaluation Red Lines appear in **Chapter 14** and **Appendix C §22.3**.
>
> | Metric | Direction | Minimal Operational Meaning | Engineering Red-Line Note |
> |---|---|---|---|
> | **FAD** | $\downarrow$ lower is better | Gaussian Fréchet distance between real and generated sets in a frozen audio encoder feature space | 16 kHz VGGish-FAD misses high-frequency artifacts; 44.1/48 kHz music requires CLAP or EnCodec features |
> | **KLD** | $\downarrow$ lower is better | KL divergence between classifier event-label distributions of real and generated clips | Captures event class alignment only, not stereo imaging or fine timbral realism |
> | **CLAPScore** | $\uparrow$ higher is better | Cosine similarity between generated audio and text prompt on CLAP's shared hypersphere | Suffers from bag-of-words bias and order blindness; never replaces blind human listening |
> | **DeSync** | Smaller absolute error $\downarrow$ | Audio-visual timing offset ($\mathrm{ms}$) from Synchformer or onset cross-correlation | Check the signed offset separately against ITU-R BT.1359. Audio lag is negative (to $-125\ \mathrm{ms}$), audio lead positive (to $+45\ \mathrm{ms}$). |
> | **SI-SDR** | $\uparrow$ higher is better | Scale-invariant signal-to-distortion ratio ($\mathrm{dB}$) removing linear gain differences | Separation must also report improvement over raw mix (**SI-SDRi**) and residual bleed |

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures | Experiments / Exercises |
|---|---|---|---|
| Latent DiT/Flow SFX: AdaLN-Zero, $v$-Pred & Dual-CFG ([§8.1](#sec-8-1)) | Eq. (8-1)–Eq. (8-9) | Fig. 113, Fig. 40, Fig. 41 | [`E08-01`](#e08-01)–[`E08-07`](#e08-07) |
| Full-Song Music Generation & Symbolic Structure Alignment ([§8.2](#sec-8-2)) | Eq. (8-10)–Eq. (8-11) | Fig. 42 | [`E08-08`](#e08-08), [`E08-09`](#e08-09) |
| Video-to-Audio Foley, DeSync / Scaled RoPE & Joint AV Generation ([§8.3](#sec-8-3)) | Eq. (8-12)–Eq. (8-16) | Fig. 43, Fig. 114 | [`E08-10`](#e08-10)–[`E08-12`](#e08-12) |
| Instruction Editing & Promptable Separation (SAM Audio, [§8.4](#sec-8-4)) | Eq. (8-17)–Eq. (8-22) | Fig. 115, Fig. 44 | [`E08-13`](#e08-13)–[`E08-16`](#e08-16) |

---

<a name="sec-8-1"></a>

## 8.1 Latent Diffusion and Flow-Matching SFX Generation: AdaLN-Zero, v-Prediction, and Dual-CFG

Whereas speech concentrates within $80\ \mathrm{Hz}\text{–}8\ \mathrm{kHz}$ under vocal-tract constraints, general SFX and Foley span the full $20\ \mathrm{Hz}\text{–}20\ \mathrm{kHz}$ spectrum—mixing sharp transients, broadband noise textures, and room reverberation. Early models applied 2D convolutional U-Nets to Mel latents under noise-prediction diffusion, but local receptive fields struggled with long-range rhythm and variable durations. Modern audio generation therefore standardized on **continuous audio VAEs + 1D DiT + OT-CFM**.

<a name="sec-8-1-1"></a>

### 8.1.1 Physical and Information-Theoretic Intuition: Why Audio Generation Shifted from U-Net to DiT Flow Matching

Picture latent audio synthesis as sculpting Gaussian white noise $\mathbf{z}_0$ into a target audio representation $\mathbf{z}_1$. A 2D U-Net treats spectrograms like images, sharing shift-invariant kernels along both frequency and time. Yet acoustic frequency is *not* shift-invariant: shifting a $200\ \mathrm{Hz}$ low-end resonance to $4{,}000\ \mathrm{Hz}$ completely changes the perceived physical material.

A 1D DiT solves this cleanly: a continuous VAE folds each $40\text{–}46\ \mathrm{ms}$ full-band acoustic slice into one continuous vector $\mathbf{z}_t \in \mathbb{R}^{D}$, and global self-attention models arbitrary temporal dependencies. Paired with **Adaptive Layer Normalization Zero (`AdaLN-Zero`)**, flow time $\tau \in [0, 1]$ and conditioning vectors modulate activations cleanly at every block; paired with **OT-CFM straight paths**, trajectory curvature vanishes, delivering full-band fidelity in just $10\text{–}25$ ODE steps.

<a name="sec-8-1-2"></a>

### 8.1.2 Minimal Hand-Calculated Toy Examples: AdaLN-Zero Identity, v-Prediction Inversion, and Dual-CFG

Three paper-and-pencil calculations build intuition for this section's core formulas (verified in `E08-01`, `E08-02`, and `E08-05`):

1. **AdaLN-Zero identity "water valve" by hand**: Picture residual gate $\boldsymbol{\alpha}$ as a valve at each sub-block outlet—tightly shut at step 0 ($\boldsymbol{\alpha}=\mathbf{0}$) so latents stream untouched along the residual trunk with zero gradient decay across dozens of layers. For $\mathbf{h} = [1.0, 3.0]^\top$, affine-free LayerNorm subtracts mean $2.0$ and divides by standard deviation $1.0$, yielding $\bar{\mathbf{h}} = [-1.0, 1.0]^\top$; zero-initialized gates turn the block into exact identity $\mathbf{x}_{\mathrm{out}} = \mathbf{x}$. Once trained, given $\boldsymbol{\gamma} = [0.5, -0.5]^\top$ and $\boldsymbol{\beta} = [2.0, -1.0]^\top$:
   $$\tilde{\mathbf{h}} = (1 + \boldsymbol{\gamma}) \odot \bar{\mathbf{h}} + \boldsymbol{\beta} = \begin{bmatrix} 1.5 \times (-1.0) + 2.0 \\ 0.5 \times 1.0 + (-1.0) \end{bmatrix} = \begin{bmatrix} 0.5 \\ -0.5 \end{bmatrix}$$
2. **Low-SNR inversion**. Let $\alpha_\tau=\sin(\pi\tau/2)$ and $\sigma_\tau=\cos(\pi\tau/2)$. At $\tau=0.05$ the SNR is about $-22.08\ \mathrm{dB}$. Holding the noisy input fixed, adding $0.001$ to each prediction changes the reconstructed signal by about $-0.012706$ for noise and $-0.000997$ for velocity. This comparison concerns inversion alone.
3. **Dual-CFG independent two-modality velocity addition**: Single-scalar CFG pulls visual rhythm and textual timbre together with one knob; Dual-CFG decomposes them on a 2D plane, giving visual increment $\Delta\mathbf{v}_v$ and text increment $\Delta\mathbf{v}_t$ separate knobs $(w_v, w_t)$. With unconditional $\mathbf{v}(\varnothing,\varnothing) = [0.2, -0.1]^\top$, video-only $[0.8, 0.3]^\top$ ($\Delta\mathbf{v}_v = [0.6, 0.4]^\top$), and video+text $[0.9, 0.8]^\top$ ($\Delta\mathbf{v}_t = [0.1, 0.5]^\top$), setting $(w_v, w_t) = (2.0, 3.0)$ adds directly:
   $$\tilde{\mathbf{v}} = \begin{bmatrix} 0.2 \\ -0.1 \end{bmatrix} + 2.0\begin{bmatrix} 0.6 \\ 0.4 \end{bmatrix} + 3.0\begin{bmatrix} 0.1 \\ 0.5 \end{bmatrix} = \begin{bmatrix} 1.7 \\ 2.2 \end{bmatrix}$$
   Whenever $w_v = w_t = w_{\mathrm{cfg}}$, the intermediate $\mathbf{v}(\mathbf{c}_v,\varnothing)$ cancels identically, collapsing cleanly to single-condition CFG.

<a name="sec-8-1-3"></a>

### 8.1.3 Zero-Skip Derivations: AdaLN-Zero, v-Prediction vs. OT-CFM Curvature, and Dual-CFG

#### 1. DiT and AdaLN-Zero Conditioning

Given latent sequence $\mathbf{X} \in \mathbb{R}^{T \times D}$ and conditioning summary $\mathbf{c}_{\mathrm{emb}} \in \mathbb{R}^{D_c}$ (summing sinusoidal Fourier features of $\tau \in [0, 1]$ with global text and timing embeddings), each DiT block regresses six modulation vectors via a zero-initialized linear layer:

$$\bigl[\boldsymbol{\gamma}_1,\; \boldsymbol{\beta}_1,\; \boldsymbol{\alpha}_1,\; \boldsymbol{\gamma}_2,\; \boldsymbol{\beta}_2,\; \boldsymbol{\alpha}_2\bigr] = \mathbf{W}_{\mathrm{mod}}\,\mathrm{SiLU}(\mathbf{c}_{\mathrm{emb}}) + \mathbf{b}_{\mathrm{mod}} \in \mathbb{R}^{6D} \tag{8-1}$$

Applying affine-free LayerNorm $\mathrm{LN}(\cdot)$ followed by scale-shift modulation and gated residuals gives:

$$\begin{aligned}
\mathbf{H}_1 &= \bigl(\mathbf{1} + \boldsymbol{\gamma}_1\bigr) \odot \mathrm{LN}(\mathbf{X}) + \boldsymbol{\beta}_1, \qquad
\mathbf{Y} = \mathbf{X} + \boldsymbol{\alpha}_1 \odot \mathrm{Attn}(\mathbf{H}_1), \\
\mathbf{H}_2 &= \bigl(\mathbf{1} + \boldsymbol{\gamma}_2\bigr) \odot \mathrm{LN}(\mathbf{Y}) + \boldsymbol{\beta}_2, \qquad
\mathbf{Z} = \mathbf{Y} + \boldsymbol{\alpha}_2 \odot \mathrm{FFN}(\mathbf{H}_2)
\end{aligned} \tag{8-2}$$

**Degenerate-limit check and step-0 wake-up**: Initializing $\mathbf{W}_{\mathrm{mod}} = \mathbf{0}$ and $\mathbf{b}_{\mathrm{mod}} = \mathbf{0}$ zeros Eq. (8-1), giving $\mathbf{Y} = \mathbf{X}$, $\mathbf{Z} = \mathbf{X}$, and per-block Jacobian $\partial \mathbf{Z} / \partial \mathbf{X} = \mathbf{I}$, which composes across $L$ blocks to $\partial\mathbf{X}^{(L)}/\partial\mathbf{X}^{(0)} = \prod_{l=1}^{L}\mathbf{I} = \mathbf{I}$ (`E08-01` confirms `0.0` output error and Jacobian deviation $< 10^{-9}$).

Why write $(1+\boldsymbol{\gamma})\odot\mathrm{LN}(\mathbf{X})$ instead of $\boldsymbol{\gamma}\odot\mathrm{LN}(\mathbf{X})$, and how does a block escape $\boldsymbol{\alpha}=\mathbf{0}$ at step 0? Keeping $(1+\boldsymbol{\gamma})$ preserves $\mathbf{H}_1 = \mathrm{LN}(\mathbf{X}) \ne \mathbf{0}$ at $\boldsymbol{\gamma}=\mathbf{0}$, so $\mathrm{Attn}(\mathbf{H}_1)\ne\mathbf{0}$ delivers a nonzero step-0 gate gradient $\partial\mathcal{L}/\partial\boldsymbol{\alpha}_1 = \sum_{t=1}^{T}(\partial\mathcal{L}/\partial\mathbf{Y}_t)\odot\mathrm{Attn}(\mathrm{LN}(\mathbf{X}))_t\ne\mathbf{0}$ that opens the valve.

Using $\boldsymbol{\gamma}\odot\mathrm{LN}(\mathbf{X})$ instead would zero $\mathbf{H}_1$ and trap both $\boldsymbol{\alpha}$ and $\boldsymbol{\gamma}$ at a dead zero-gradient saddle; once $\boldsymbol{\alpha}_1 \ne \mathbf{0}$ after step 1, gradients flow cleanly into $\boldsymbol{\gamma}_1, \boldsymbol{\beta}_1$ and the attention and FFN weights.

![Figure 113: Audio flow-matching DiT strict left-to-right flow: explicit AdaLN-Zero modulation wires plus external Dual-CFG and REPA](../figures_en/fig113_concept_adaln_zero_dit.png)

Trace **Figure 113** strictly **left to right** across `① → ② → ③` to separate inside-block modulation from external training and inference hooks:

1. **Stage ① — three inputs enter the trunk**: Flow time $\tau \in [0,1]$ plus duration embedding passes through `SiLU + Zero-Init MLP` to emit the six-parameter bus $(\boldsymbol{\gamma}, \boldsymbol{\beta}, \boldsymbol{\alpha})\times 2$; the middle stream is the `25 Hz` continuous audio latent $\mathbf{X} = \mathbf{z}_\tau$; the bottom stream carries multimodal conditioning $\mathbf{c}$ (T5/CLAP text or SigLIP-2 video).
2. **Stage ② — inside the AdaLN-Zero DiT block**: Audio latents run `LN(X)×(1+γ1)+β1 → Self-Attn → ×α1` and add to the dashed residual skip; conditional DiTs then apply **Cross-Attention** (`K/V = c`) to read text or video (Eq. 8-2 highlights the core AdaLN modulation trunk); finally latents pass `LN(Y)×(1+γ2)+β2 → FFN → ×α2` plus residual skip. Zero-initialized $\alpha_1 = \alpha_2 = 0$ close both valves at step 0 for exact identity flow.
3. **Stage ③ — external inference and training hooks**: Top right explicitly places **Dual-CFG velocity mixing outside the DiT block**—running three full forward passes over the entire network before combining velocities via Eq. (8-7) for 16-step ODE integration (never inside one attention layer). Bottom right shows the train-only **REPA semantic alignment loss** tapped from an intermediate layer (Eq. 8-9 below).

#### 2. $v$-Prediction Latent Diffusion vs. OT-CFM Trajectory Curvature

Using global flow time `N2` ($\tau \in [0, 1]$), $\tau = 0$ is Gaussian noise $\mathbf{z}_0 \sim \mathcal{N}(\mathbf{0},\mathbf{I})$ and $\tau = 1$ is clean audio latent $\mathbf{z}_1 = \mathcal{E}(\mathbf{x})$.

**Path A: Variance-Preserving $v$-Prediction LDM (Stable Audio 1/2/Open)**. With unit-circle cosine schedule $\alpha_\tau = \sin(\tfrac{\pi}{2}\tau)$, $\sigma_\tau = \cos(\tfrac{\pi}{2}\tau)$ ($\alpha_\tau^2 + \sigma_\tau^2 = 1$), the noisy latent and $v$-target are:

$$\mathbf{z}_\tau = \alpha_\tau \mathbf{z}_1 + \sigma_\tau \mathbf{z}_0, \qquad \mathbf{v}_\tau = \alpha_\tau \mathbf{z}_0 - \sigma_\tau \mathbf{z}_1 \tag{8-3}$$

Eliminating variables by linear combination with $\alpha_\tau$ and $\sigma_\tau$ yields the exact inversion formulas:

$$\begin{aligned}
\alpha_\tau \mathbf{z}_\tau - \sigma_\tau \mathbf{v}_\tau &= \alpha_\tau(\alpha_\tau \mathbf{z}_1 + \sigma_\tau \mathbf{z}_0) - \sigma_\tau(\alpha_\tau \mathbf{z}_0 - \sigma_\tau \mathbf{z}_1) = (\alpha_\tau^2 + \sigma_\tau^2)\mathbf{z}_1 = \mathbf{z}_1, \\
\sigma_\tau \mathbf{z}_\tau + \alpha_\tau \mathbf{v}_\tau &= \sigma_\tau(\alpha_\tau \mathbf{z}_1 + \sigma_\tau \mathbf{z}_0) + \alpha_\tau(\alpha_\tau \mathbf{z}_0 - \sigma_\tau \mathbf{z}_1) = (\sigma_\tau^2 + \alpha_\tau^2)\mathbf{z}_0 = \mathbf{z}_0
\end{aligned} \tag{8-4}$$

Training minimizes $\mathcal{L}_{v\text{-LDM}}(\theta) = \mathbb{E}_{\tau,\mathbf{z}_0,\mathbf{z}_1}[\|\mathbf{v}_\theta(\mathbf{z}_\tau,\tau,\mathbf{c}) - \mathbf{v}_\tau\|_2^2]$. In Eq. (8-3), the coefficients $(\sigma_\tau,\alpha_\tau)$ trace a unit quarter circle. The latent path does so only for orthonormal endpoints. Differentiating gives $\dot{\mathbf{z}}_\tau = \tfrac{\pi}{2}(\cos(\tfrac{\pi}{2}\tau)\mathbf{z}_1 - \sin(\tfrac{\pi}{2}\tau)\mathbf{z}_0)$.

**Path B: Optimal-Transport Conditional Flow Matching (OT-CFM / Rectified Flow)**. Adopted by AudioBox, TangoFlux, MMAudio, ACE-Step, and SAM Audio ([Chapter 5 §5.2](05_tts-speech-generation.md#sec-5-2)), OT-CFM uses a constant-velocity straight line:

$$\mathbf{z}_\tau = (1 - \tau)\mathbf{z}_0 + \tau \mathbf{z}_1, \qquad \mathbf{u}_\tau(\mathbf{z}_\tau \mid \mathbf{z}_0, \mathbf{z}_1) = \mathbf{z}_1 - \mathbf{z}_0, \qquad \mathcal{L}_{\mathrm{CFM}}(\theta) = \mathbb{E}_{\tau,\mathbf{z}_0,\mathbf{z}_1}\!\Big[\big\|\mathbf{v}_\theta(\mathbf{z}_\tau, \tau, \mathbf{c}) - (\mathbf{z}_1 - \mathbf{z}_0)\big\|_2^2\Big] \tag{8-5}$$

For distinct endpoints, **tortuosity** $\rho_{\mathrm{len}}$ compares distance traveled with chord length. **Rectified Flow curvature** $S_{\mathrm{curv}}$ measures squared deviations from average velocity. A path returning to its starting point has zero chord length and undefined tortuosity.

$$\rho_{\mathrm{len}} = \frac{\int_0^1 \|\dot{\mathbf{z}}_\tau\|_2\,\mathrm{d}\tau}{\|\mathbf{z}_1 - \mathbf{z}_0\|_2} \ge 1, \qquad S_{\mathrm{curv}} = \int_0^1 \big\|\dot{\mathbf{z}}_\tau - (\mathbf{z}_1 - \mathbf{z}_0)\big\|_2^2\,\mathrm{d}\tau \ge 0 \tag{8-6}$$

**Truncation error**. Let $h=1/N$. For a smooth field with state Lipschitz constant $L$, Euler omits the leading term $h^2\ddot{\mathbf{z}}_\tau/2$. Discrete Gronwall gives $E_{\mathrm{Euler}}(N)\le\frac{e^L-1}{2LN}\max_\tau\|\ddot{\mathbf{z}}_\tau\|_2$, with coefficient $1/(2N)$ as $L\to0$. Explicit midpoint predicts the midpoint state by half an Euler step. Its $O(h^2)$ state error changes the slope by $O(Lh^2)$. Multiplication by $h$ adds $O(Lh^3)$ local error to midpoint quadrature error. Summing over $N$ steps gives $O(N^{-2})$. Even with zero third derivative, $z(0)=0$, $\dot z=2\tau+z-\tau^2$ has solution $z=\tau^2$ but one midpoint step gives $0.75$.

Differentiating Eq. (8-3) again yields $\ddot{\mathbf{z}}_\tau = -(\frac{\pi}{2})^2\mathbf{z}_\tau$. For orthogonal unit endpoints $\mathbf{z}_0=(1,0)$ and $\mathbf{z}_1=(0,1)$ the arc length is $\pi/2$, the chord length is $\sqrt{2}$ and tortuosity is $\pi/(2\sqrt{2}) \approx 1.1107$. The constant-velocity OT-CFM path has $\dot{\mathbf{z}}_\tau \equiv \mathbf{z}_1 - \mathbf{z}_0$ and $\ddot{\mathbf{z}}_\tau \equiv \mathbf{0}$. For distinct endpoints this gives $\rho_{\mathrm{len}} = 1$, $S_{\mathrm{curv}} = 0$ and exact one-step Euler transport.

Why might a model still need several steps? Equation (8-5) constructs a path for a given endpoint pair. The network observes only the current state, time and conditioning. Under squared loss the optimal velocity is $\mathbb{E}[\mathbf{z}_1-\mathbf{z}_0\mid\mathbf{z}_\tau,\tau,\mathbf{c}]$. Where paths intersect, this averages velocities under the conditional distribution. The resulting field may change direction along a trajectory, so one Euler step can miss the target. Chapter 13 §13.4 discusses reducing the step count with MeanFlow.

In `E08-03` on 4D latents, OT-CFM gives `0.0` curvature and `0.0` 1-step Euler error; curved VP trajectories suffer $0.2895$ error under 4-step Euler, dropping to $0.0204$ under 4-step Midpoint, and $4\times$ more steps (16-step Midpoint) cut error $14.6\times \approx 4^2$ down to $0.0014$ (visualized in 2D in Figure 41(a) below).

#### 3. Dual-CFG Decomposition, Timing Conditioning, Masked ODE Inpainting, and REPA Speedup

When generation depends on two heterogeneous conditions $(\mathbf{c}_1, \mathbf{c}_2)$—such as video $\mathbf{c}_v$ and text $\mathbf{c}_t$, or lyrics $\mathbf{c}_{\mathrm{lyr}}$ and style $\mathbf{c}_{\mathrm{sty}}$—a single CFG scale lets the dominant modality drown out the weaker control. **Dual-CFG** combines full-network velocity outputs outside the DiT in a two-step chain:

$$\tilde{\mathbf{v}}_\theta(\mathbf{z}_\tau, \tau; \mathbf{c}_1, \mathbf{c}_2) = \mathbf{v}_\theta(\varnothing, \varnothing) + w_1\bigl(\mathbf{v}_\theta(\mathbf{c}_1, \varnothing) - \mathbf{v}_\theta(\varnothing, \varnothing)\bigr) + w_2\bigl(\mathbf{v}_\theta(\mathbf{c}_1, \mathbf{c}_2) - \mathbf{v}_\theta(\mathbf{c}_1, \varnothing)\bigr) \tag{8-7}$$

**Bayesian chain rule and condition ordering**: Why does Eq. (8-7) use sequential conditioning $\mathbf{v}_\theta(\mathbf{c}_1,\mathbf{c}_2)-\mathbf{v}_\theta(\mathbf{c}_1,\varnothing)$ instead of naive additive $\mathbf{v}_\theta(\varnothing,\mathbf{c}_2)-\mathbf{v}_\theta(\varnothing,\varnothing)$? By the exact score chain rule $\nabla\log p(\mathbf{c}_1,\mathbf{c}_2\mid\mathbf{z})=\nabla\log p(\mathbf{c}_1\mid\mathbf{z})+\nabla\log p(\mathbf{c}_2\mid\mathbf{z},\mathbf{c}_1)$, the second difference extracts only the residual signal $\mathbf{c}_2$ adds given $\mathbf{c}_1$, preventing double-counting of shared audio-visual semantics whenever $\mathbf{c}_1$ and $\mathbf{c}_2$ correlate. Because the decomposition is non-commutative, always place the stricter temporal anchor (such as video frames or lyrics) first as $\mathbf{c}_1$.

**Degenerate limits and compute**: Setting $w_1 = w_2 = w_{\mathrm{cfg}}$ cancels $w_{\mathrm{cfg}}\mathbf{v}_\theta(\mathbf{c}_1,\varnothing)$ identically, recovering standard single-condition CFG; $w_1=w_2=1$ recovers unguided $\mathbf{v}_\theta(\mathbf{c}_1,\mathbf{c}_2)$; $w_1=w_2=0$ recovers the unconditional prior. Dual-CFG requires $3$ network passes per ODE step ($1.5\times$ standard CFG's $2$ passes).

**Norm-ball geometry and clipping cliff**: Writing $\mathbf{v}_0=\mathbf{v}_\theta(\varnothing,\varnothing)$ and increments $\Delta\mathbf{v}_1,\Delta\mathbf{v}_2$, the squared norm $\|\tilde{\mathbf{v}}\|_2^2 = \|\mathbf{v}_0 + w_1\Delta\mathbf{v}_1 + w_2\Delta\mathbf{v}_2\|_2^2 \le R_{\mathrm{VAE}}^2$ contains the cross-term $2w_1w_2\langle\Delta\mathbf{v}_1,\Delta\mathbf{v}_2\rangle$ and obeys $\|\tilde{\mathbf{v}}\|_2 \le \|\mathbf{v}_0\|_2 + w_1\|\Delta\mathbf{v}_1\|_2 + w_2\|\Delta\mathbf{v}_2\|_2$. Positively correlated increments thus slice diagonally across $(w_v, w_t)$ space into Figure 40(a)'s $w_v+w_t>9$ clipping boundary; in `E08-05`, raising $w_2$ from $1.0$ to $10.0$ drives clipping distortion from $0.0$ to $6.379$.

![Figure 40: Dual-CFG alignment-quality Pareto contours and matched-parameter three-term velocity geometry](../figures_en/fig40_ch08_dual_cfg_pareto.png)

Read **Figure 40** in three steps to see how Dual-CFG breaks single-scalar CFG's diagonal lock:

1. **Left panel (a) — locate the Pareto optimum and clipping line**: Horizontal video/melody scale $w_v$ and vertical text/lyrics scale $w_t$ map darker blue to higher perceptual utility. Single-scalar CFG is trapped on the yellow dashed diagonal $w_v = w_t$, peaking at the diamond **`(3.6, 3.6)`** before hitting the red dotted **`w_v + w_t > 9` saturation/clipping boundary**. Decoupling both axes lets the red star **`(w_v = 4.4, w_t = 2.7)`** sit squarely inside the deepest utility basin.
2. **Right panel (b) — confirm with matched-parameter vector geometry**: Starting from unconditional $\mathbf{v}(0,0)$, the purple single-CFG arrow **`(w = 3.6)`** scales both axes rigidly together; the green Dual-CFG arrow uses the exact same **`(w_v = 4.4, w_t = 2.7)`** coordinates to boost temporal beat attraction along the horizontal axis without oversaturating text timbre.
3. **Engineering tuning rule**: In V2A Foley or vocal-plus-accompaniment generation, stay inside $w_v + w_t \le 9$ headroom and allocate slightly higher weight to the timing-critical modality.

**Stable Audio** (`arXiv:2402.04825`) uses **Timing Conditioning**. It learns embeddings for the window start `seconds_start` and total duration `seconds_total`, concatenates them with text features and passes the result to cross-attention layers in a diffusion U-Net. In `E08-04`, Fourier features illustrate how position matters. Two $10\ \mathrm{s}$ windows at the intro `(0, 180)` and outro `(170, 180)` have conditioning vectors with cosine similarity $0.3009$. This measures a difference in encoding. It does not evaluate how naturally the music ends.

For local **audio inpainting or DAW repainting**, let $\mathbf{z}_{\mathrm{known}} \in \mathbb{R}^{T\times D}$ be the original latent and $\mathbf{m}_{\mathrm{bin}} \in \{0, 1\}^{T}$ mark edited frames (`1`) vs. preserved context (`0`).

Why not paste clean $\mathbf{z}_{\mathrm{known}}$ directly into preserved frames? At $\tau = 0.2$, masked frames sit in 80% noise; pasting 100% clean context right beside them creates a jarring SNR cliff that disrupts DiT self-attention. Preserved frames must therefore be clamped onto the matching-SNR OT-CFM linear bridge at every step:

$$\mathbf{z}_\tau^{\mathrm{clamp}} = \mathbf{m}_{\mathrm{bin}} \odot \mathbf{z}_\tau + (\mathbf{1} - \mathbf{m}_{\mathrm{bin}}) \odot \bigl((1-\tau)\mathbf{z}_0 + \tau \mathbf{z}_{\mathrm{known}}\bigr) \tag{8-8}$$

At $\tau=1$, Eq. (8-8) restores visible frames exactly. Recovery inside the mask depends on the velocity field. `E08-06` checks clamping separately, then uses visible boundaries to distinguish integration error from recovery error.

**Representation Alignment (REPA)** (Yu et al., `arXiv:2410.06940`) originally aligned projected hidden states of a denoising network processing noisy images with a visual teacher’s clean-image representations. Our audio example adapts this idea. A lightweight projector $h_\phi$ aligns DiT layer-$l$ states $\mathbf{h}_{t}^{(l)}$ with features $\mathbf{y}_t^*$ from a frozen self-supervised audio teacher such as MERT or ATST-Frame.

$$\mathcal{L}_{\mathrm{REPA}} = -\frac{1}{T}\sum_{t=1}^{T} \frac{\big\langle h_\phi(\mathbf{h}_t^{(l)}),\; \mathbf{y}_t^* \big\rangle}{\big\|h_\phi(\mathbf{h}_t^{(l)})\big\|_2\,\big\|\mathbf{y}_t^*\big\|_2}, \qquad \mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{CFM}} + \lambda_{\mathrm{REPA}}\,\mathcal{L}_{\mathrm{REPA}} \tag{8-9}$$

In `E08-07`, a finite difference checks one projector weight in Eq. (8-9). Mean cosine rises from $0.0420$ to $0.5843$ over 60 updates despite 16 decreases.

![Figure 41: 2D vector-field comparison of straight OT-CFM vs. curved diffusion truncation drift and REPA intermediate-layer training speedup](../figures_en/fig41_ch08_otcfm_vs_curved_dit.png)

Read **Figure 41** in three steps to pair OT-CFM inference speed with REPA training speed:

1. **Left panel (a) — inference speedup via straight paths**: Traveling from prior noise $\mathbf{x}_0 = (-2, -1.5)$ to target acoustic latent $\mathbf{x}_1 = (2, 1.5)$, green **OT-CFM** follows constant velocity and hits the star exactly in 4 Euler steps; by contrast, curved diffusion (navy dashed) drifts wildly off-manifold up to $z_2 \approx 2.5$ under 4-step Euler (red-cross dotted line).
2. **Right panel (b) — illustrative REPA training speedup**: Panel (b) is a **pedagogical schematic (parameterized assumptions of this book, not measured)**—both exponential-decay curves are hand-set in the plotting script, and the axis itself is labeled *"Illustrative Convergence"*. Under that schematic, reaching target quality `CLAP-FAD = 2.5` takes **`288k`** steps for a pure flow-matching DiT (red dashed) versus **`60k`** steps for **DiT + REPA** aligned to frozen MERT/ATST teachers (solid green)—a schematic **`4.8×`** speedup—and settles at a lower final distance (lower-left is better). These step counts and the multiplier illustrate a relative trend only; **they are not empirical training measurements**.
3. **Dual-engine takeaway**: OT-CFM slashes **inference sampling steps**, while REPA slashes **pretraining optimization steps**—together defining the modern 1D audio DiT recipe.

<a name="sec-8-1-4"></a>

### 8.1.4 Three-Generation SFX Architecture Lineage (AudioGen to ThinkSound)

Rather than wading through a dozen raw model specs, organize 2022–2026 text-to-audio (T2A) systems into **three generational paradigm shifts** (full multi-metric tables and `L06/L17/L19` license details live in Chapter 14 §14.5 and [`HB-06`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)):

> **Chapter License Code Legend (`L06 / L10 / L13 / L17 / L18 / L19 / L20`)**: `L06` marks non-commercial research-only weights (e.g., CC-BY-NC-4.0); `L10/L13/L17/L18` mark revenue caps, geographic bans, or custom commercial terms (e.g., `LTX-2 < USD 10M ARR`, `Stable Audio < USD 1M ARR`, `HunyuanVideo-Foley` EU/UK/KR ban); `L19` flags non-commercial contamination from broadcast/wild SFX corpora; and `L20` marks tiered licensing across sibling model variants. See the full four-tier table in [Chapter 1 §1.4.5](01_problem-definition.md#sec-1-4-5).

**Generation 1: Discrete Codecs (Autoregressive → Parallel Masked)**

| Representative Model | Representation & Backbone | Key Advance & Trade-Off |
|---|---|---|
| **AudioGen** (`2209.15352`) | Discrete neural codec + T5 AR Transformer | Pioneered open-vocabulary SFX; slow serial decoding (NC weights) |
| **MAGNeT** (`2401.04577`) | EnCodec codebooks + single-stage NAR masked Transformer | Parallel span decoding; bridge from AR codecs to flow models |

**Generation 2: Mel-Spectrogram Latent Diffusion (2D U-Net → Instruct & Preference Alignment)**

| Representative Model | Representation & Backbone | Key Advance & Trade-Off |
|---|---|---|
| **AudioLDM 1/2** (`2301.12503`/`2308.05734`) | Mel VAE + 2D U-Net (v2 adds Language of Audio bridge) | CLAP-enabled text-free pretraining; v2 unifies speech, SFX & music |
| **Make-An-Audio 1/2** (`2301.12661`/`2305.18474`) | Mel VAE → 1D temporal layout + LLM temporal parsing | Curbs dropped events and reversed order in multi-event prompts |
| **Tango 1/2** (`2304.13731`/`2404.09956`) | Mel VAE + FLAN-T5 LDM + Diffusion-DPO | Tango beat the tested AudioLDM on most AudioCaps metrics. Tango 2 uses preference pairs targeting event coverage and order |

**Generation 3: Continuous VAE + 1D DiT Flow Matching & CoT Planning (2024–2026 Mainstream)**

| Representative Model | Representation & Backbone | Key Advance & Commercial Role |
|---|---|---|
| **AudioBox** (`2312.15821`) | Continuous audio latents + OT-CFM + masked infilling | Unifies speech and SFX editing; decouples content from acoustic style |
| **Stable Audio Open / Small** (`2407.14358`/`2505.08175`) | 44.1 kHz stereo 21.5 Hz VAE + DiT (Small 341M) | 47 s stereo output; Small runs `<8 s` on Arm CPUs (`L17` `<$1M ARR`) |
| **GenAu / EzAudio** (`2406.19388`/`2409.10819`) | GenAu uses a 1D VAE over mel spectrograms. EzAudio uses a waveform VAE and a DiT | GenAu recaptions audio with AutoCap. EzAudio uses AdaLN-SOLA and long skip connections to improve training efficiency |
| **TangoFlux / AudioX / ThinkSound** (`2412.21037`/`2503.10522`/`2506.21448`) | Continuous VAE + OT-CFM DiT + CRPO / anything-to-audio / CoT | Combines fast synthesis, multimodal fusion & CoT scripts (`L19` NC weights) |

Unified understanding-plus-generation models also emerged in 2026: **Audio-Omni** (`arXiv:2604.10708`) extends multimodal comprehension directly into versatile audio generation and editing, while **MiDashengLM-Gen** (`arXiv:2608.11804`, Apache-2.0) drives per-token autoregressive conditional flow matching from an LLM for mixed-scene synthesis (connecting to Chapter 16).

> **Cross-Chapter Pointer**: Preference methods—Tango 2 (Diffusion-DPO) and TangoFlux (CRPO)—live in **Chapter 10** and **Appendix C §22.1**; few-step consistency and MeanFlow distillation live in **Chapter 13 §13.4**; four-layer commercial license audits for `L06 / L17 / L19` reside in **Chapter 14 §14.5** and [`HB-06`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md).

<a name="sec-8-1-5"></a>

### 8.1.5 Failure Boundary

> **Failure Boundary**: Single-pass DiT SFX generators conditioned only on global text and continuous VAEs still drop, miscount, or reorder events when prompts specify **more than 3 precisely timed overlapping actions** (e.g., *"two metal clanks amid an approaching siren, with glass shattering at second 4"*). Pushing single-CFG guidance past $w_{\mathrm{cfg}} > 7$—or exceeding the combined Dual-CFG headroom budget ($w_1 + w_2 \le 9$ in Figure 40's utility plane)—drives VAE latents out of bounds into metallic whistling and clipping, requiring explicit CoT scripts (ThinkSound) or timestamp conditioning.

---

<a name="sec-8-2"></a>

## 8.2 Music Understanding, Full-Length Song Generation, and Symbolic Alignment (MusicGen, YuE2, ACE-Step 1.5, and DiffRhythm 2)

While 10-second SFX tests local transients and texture, a 3–5 minute song raises modeling complexity by an order of magnitude: across hundreds of seconds, the model must maintain **key and harmonic coherence, macro verse–chorus–bridge repetition, intelligible sung lyrics, and microsecond rhythmic lock between vocals and multi-instrument accompaniment**.

<a name="sec-8-2-1"></a>

### 8.2.1 Mathematical Challenges of Long-Form Music: Tempo Drift, Dual-Track Coupling, and Frame-Rate Budgets

#### 1. Physical and Information-Theoretic Intuition

Generating a four-minute song with a pure open-loop autoregressive LM is like asking a musician to improvise 96 bars blindfolded without a metronome or score: even a $2.5\ \mathrm{ms}$ per-bar tempo bias plus small timing jitter accumulates like a biased random walk, drifting half a beat off tempo and forgetting the opening motif by minute three. Expanding four minutes at $50\ \mathrm{Hz} \times 4$ codebooks also inflates context toward 50,000 tokens, saturating quadratic attention and VRAM.

#### 2. Minimal Hand Calculation and Drift Derivation

Consider a standard four-minute ($D = 240\ \mathrm{s}$), $120\ \mathrm{BPM}$ song in $4/4$ time: each bar lasts $T_{\mathrm{bar}} = 4 \times (60/120) = 2.0\ \mathrm{s}$, totaling $N_{\mathrm{bars}} = 120$ bars (`E08-08` evaluates a 96-bar / $192\ \mathrm{s}$ core form). Sequence length across four music codec generations obeys:

$$L_{\mathrm{seq}} = D \cdot f_r \cdot Q_{\mathrm{eff}} \tag{8-10}$$

Plugging in four mainstream frame rates for $D = 240\ \mathrm{s}$:

- **MusicGen ($50\ \mathrm{Hz} \times 4$ codebooks)**: $240 \times 50 \times 4 = 48{,}000$ codes (compressed to $12{,}003$ backbone steps via Chapter 6's delay pattern).
- **Stable Audio 2 ($21.5\ \mathrm{Hz}$ continuous stereo VAE)**: $240 \times 21.5 = 5{,}160$ frames.
- **HeartCodec ($12.5\ \mathrm{Hz}$ compact music codec)**: $240 \times 12.5 = 3{,}000$ frames.
- **DiffRhythm 2 ($5\ \mathrm{Hz}$ ultra-compact music VAE)**: $240 \times 5 = 1{,}200$ frames—a $40\times$ reduction vs. MusicGen codes.

Now derive cumulative bar-phase error for open-loop AR vs. global-grid flow-matching DiT. If open-loop AR adds i.i.d. bar timing error $\delta_k \sim (\mu_{\mathrm{bias}}, \sigma_{\mathrm{jit}}^2)$ per bar, cumulative drift at bar $b$ is $E_b = \sum_{k=1}^{b} \delta_k$, with mean squared error:

$$\begin{aligned}
\mathbb{E}\!\left[E_b^2\right]
&= \bigl(\mathbb{E}[E_b]\bigr)^2 + \operatorname{Var}(E_b) \\
&= \left(\sum_{k=1}^{b}\mu_{\mathrm{bias}}\right)^2 + \sum_{k=1}^{b}\operatorname{Var}(\delta_k) \\
&= b^2\,\mu_{\mathrm{bias}}^2 + b\,\sigma_{\mathrm{jit}}^2
\end{aligned} \tag{8-11}$$

Open-loop AR RMS drift therefore diverges unboundedly as $\sqrt{b^2 \mu_{\mathrm{bias}}^2 + b \sigma_{\mathrm{jit}}^2}$—growing linearly $O(b)$ whenever even slight tempo bias $\mu_{\mathrm{bias}} \ne 0$ exists. By contrast, a **hybrid LM structural planner + global-grid flow-matching DiT** (ACE-Step 1.5, DiffRhythm 2, LeVo 2) anchors global section boundaries and beat grids upfront, keeping RMS error bounded at stationary constant $\sigma_{\mathrm{hyb}} = O(1)$.

**Degenerate limit and simulation check**: At $\mu_{\mathrm{bias}} = 0$, Eq. (8-11) reduces to Brownian diffusion $\sqrt{b}\,\sigma_{\mathrm{jit}}$. In `E08-08` ($\mu_{\mathrm{bias}} = 2.5\ \mathrm{ms}$, $\sigma_{\mathrm{jit}} = 14.0\ \mathrm{ms}$, $\sigma_{\mathrm{hyb}} = 12.0\ \mathrm{ms}$), theoretical bar-96 drift reaches $\sqrt{(96\times 2.5)^2 + 96\times 14^2} = 276.43\ \mathrm{ms}$.

A 64-trial Monte Carlo check confirms the same divergence: open-loop AR reaches $262.61\ \mathrm{ms}$ by bar 96 (over half a beat), 8-bar periodic anchors cut drift to $24.78\ \mathrm{ms}$, and hybrid planning + global DiT holds flat at **$12.33\ \mathrm{ms}$** (over $21\times$ lower).

![Figure 42: Four-minute song key/beat consistency trajectory and structured full-song chorus recurrence self-similarity matrix (mechanistic simulation)](../figures_en/fig42_ch08_music_longform_drift.png)

Read **Figure 42** (mechanistic simulation, not an empirical curve of any single commercial or open-source model) across its two panels to capture both requirements of full-length songs—holding tempo steady and recalling the chorus:

1. **Panel (a) plots three prescribed curves.** Sample every two seconds from 0 to 240 s for 121 points. The dashed blue eight-bar timing curve spans 0.687–0.910. The solid green global planner with chunk flow matching spans 0.864–0.943. The dotted red local autoregressive curve ends at 0.084. Higher scores indicate more consistent key and tempo in this simulation. See E08-08 for the separate drift calculation in milliseconds from Eq. 8-11.
2. **Panel (b) shows a self-similarity matrix.** Both axes follow six sections of four bars each. Choruses C1 and C2 share a feature prototype. Add independent noise to each bar, normalize the vectors and compute pairwise cosine similarities. The repeated prototype produces matching dark blocks at (C1, C2) and (C2, C1) away from the main diagonal.
3. **How could we test a planner?** This example builds repetition into the inputs. To assess a generator, keep prompts, duration and sampling conditions fixed and compare outputs with the planner enabled and disabled. Compute the same matrix for both groups and compare the melodies and harmonies in a blind listening test.

<a name="sec-8-2-2"></a>

### 8.2.2 First-Generation Instrumental Models and the Convergence of Full-Song Vocal + Accompaniment Architectures

Music generation crossed a generational divide from short instrumental loops to full-length stereo vocal-plus-accompaniment productions.

#### First Generation: Instrumental & Symbolic Conditioning (2023–2024)

- **MusicLM** (Google, `arXiv:2301.11325`): adopted AudioLM's three-stage AR hierarchy using **MuLan** music-text embeddings to bridge w2v-BERT semantic tokens and 24 kHz SoundStream acoustic tokens.
- **MusicGen & MAGNeT** (Meta, `arXiv:2306.05284` / `arXiv:2401.04577`): MusicGen models 32 kHz 4-codebook EnCodec in one AR Transformer using the **codebook delay pattern** (Chapter 6 §6.1) plus chromagram melody conditioning; sibling **MAGNeT** switches to single-stage non-autoregressive masked-token prediction, bridging pure AR codecs and modern flow models.
- **JASCO** (Meta, `arXiv:2406.10970`) & **Stable Audio 2** (Stability AI, `arXiv:2404.10301`): JASCO injects chords, melody, and drum tracks jointly via CFM over continuous EnCodec latents; Stable Audio 2 uses a timing-conditioned DiT over $21.5\ \mathrm{Hz}$ VAE latents to generate stereo music up to 4 minutes and 45 seconds long.

#### Second Generation: Full-Song Hybrid LM–DiT Convergence via One Concrete Anchor (2025–2026)

Consider how **ACE-Step 1.5** divides planning and synthesis between a language model and a diffusion Transformer in a **hybrid LM–DiT** architecture. We can follow four steps to understand how it generates a four-minute song with lyrics.

```text
[Lyrics + Style / Instrumentation Prompt]
  -> (1) The planning LM generates tempo, key, duration and structure, followed by audio codes
  -> (2) Use 5 Hz discrete codes for structure alongside caption, timbre and lyric features
  -> (3) The DiT groups 25 Hz latents into 12.5 Hz patches. For repainting, a mask selects the region
  -> (4) The VAE decodes the generated latents into 48 kHz stereo. Stem extraction is a separate task
```

With that four-step blueprint in mind, compare flagship full-song branches below; complete same-harness scores, SongBench metrics, GPU recipes, and license checks reside in [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json) `Matrix 7` Sub-table B, [`HB-02`](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md) §4.5/§5.3, and [`HB-06`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md):

| Flagship Full-Song Model | Date & arXiv | Architecture & Frame Rate | Planning Signature | Speed, License & Role |
|---|---|---|---|---|
| **YuE1 $\to$ YuE2** | `2503.08638` / `2609.33757` | v2 single-backbone AR–NAR MoT | Explicit symbolic score planning | Leads open quality (PER `0.0979`); NC weights |
| **ACE-Step 1.5** | `2506.00045` / `2602.00744` | Planner LM + ~2B DiT alternating windowed and global attention | Structural CoT + DAW repaint | MIT code. The paper reports `<2 s` per song on an A100. Measure runtime separately on local devices |
| **DiffRhythm 2** | `2503.01183` / `2510.22950` | **5 Hz** compact VAE + block flow | Manual-LRC-free alignment | 25.6 s on an RTX 4090 (`RTF 0.213`) |
| **StepAudio 3 Music** | `2609.16034` | Hybrid discrete/continuous song model | **ABC-notation CoT** | Reasons over key/meter score before audio render |
| **SongGen** | `2502.13128` | Single-stage AR Transformer | Unified mix / dual-track control | Clean **Apache-2.0** commercial baseline |
| **LeVo 2** | `2506.07520` / `2606.30642` | LeLM planner + stem LM + diffusion | Progressive multi-pref DPO | Polished pop arrangement (PQ `8.40`, NC) |
| **SongBloom / Inspire** | `2506.07634` / `2503.00084` | Interleaved AR sketch + block diff / SR | Removes hard two-stage seam | Watch SongBloom `L20` relicense to MIT-NC |
| **HeartMuLa** | `2601.10547` | **12.5 Hz** HeartCodec + 7B LLM | Accompaniment-robust music ASR | Apache-2.0 core (audit sub-checkpoints) |

Quantitative evaluation increasingly pairs **Meta Audiobox-Aesthetics** (`arXiv:2502.05139`, 4-axis CE/CU/PC/PQ scores on a 1–10 scale) with `SongEval` (1–5) and lyric phoneme error rate (`PER`).

On `WildSongBench`, open **YuE2 (Bo8 symbolic plan)** reaches SongBench `6.9632`, PQ `8.2714`, and PER `0.0979`—matching closed **Suno v5** (`6.8721` / PQ `8.1698` / PER `0.0810`) head-on; MIT-licensed **ACE-Step 1.5** hits PQ `8.35` and SongEval coherence `4.72`.

> **Closed-Source Platforms (Suno, Udio, and Google Lyria 2 / Lyria RealTime)**: Suno v5 and Udio do not publish peer-reviewed papers, but public disclosures point to the same hybrid LM–DiT convergence. Enterprise music APIs also include **Google DeepMind `Lyria 2` and `Lyria RealTime`**: `Lyria 2` delivers controllable 48 kHz multi-minute text-to-music (BPM, key, arrangement), while `Lyria RealTime` offers a causal interactive streaming instrumental API (16-bit PCM steered via live prompt weights), both embedding **SynthID** watermarks (Chapter 17).

<a name="sec-8-2-3"></a>

### 8.2.3 [★★ Advanced] Music Understanding, Symbolic Score Alignment, and Mixing/Mastering Post-Processing

Unlike general SFX tagging, **music understanding** demands recognizing chord progressions, key modulations, polyphonic counterpoint, section boundaries, and vocal expression.

#### 1. Dedicated Music Encoders and Music-Flamingo

Speech encoders like Whisper target monophonic vocal phonemes and are insensitive to polyphonic harmony and absolute pitch. Music LALMs therefore rely on dedicated self-supervised front-ends:

- **MERT** (`arXiv:2306.00107`): uses **dual-teacher masked prediction**—an RVQ acoustic teacher for timbre/texture and a **Constant-Q Transform (CQT)** music teacher distilling log-frequency semitone pitch and harmony (also used by ACE-Step's REPA loss).
- **MuQ** (`arXiv:2501.01108`): learns music representations via Mel-RVQ self-supervision, paired with contrastive **MuQ-MuLan** for music-text alignment.

Music understanding progressed from pseudo-labeled captioning through timestamped structural descriptions to chain-of-thought music-theory reasoning flagships (full lineage in [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md)).

<details>
<summary>📚 Extended Reading: Early Music-Understanding Model Lineage (LP-MusicCaps to Music-Flamingo)</summary>

Music understanding progressed cleanly in three steps: pseudo-labeled captioning **LP-MusicCaps** (`arXiv:2307.16372`) and QA model **MU-LLaMA** (`arXiv:2308.11276`), timestamped structural captioning **FUTGA** (`arXiv:2407.20445`), and deep music-theory reasoning flagship **Music-Flamingo** (NVIDIA & UMD, `arXiv:2511.10289`).

</details>

Built on Audio Flamingo 3 with Rotary Time Embeddings, Music-Flamingo cold-starts on `MF-Skills` (harmony, form, timbre, lyrics, cultural context) and `MF-Think` music-theory CoT before GRPO RL post-training (algorithms in Chapter 10), delivering broad gains across over a dozen music-reasoning benchmarks.

#### 2. The Perceptual Rift Between Symbolic Scores (ABC/MIDI) and Raw-Audio MLLMs

Contrasting **ChatMusician** (`arXiv:2402.16153`, teaching text LLaMA-2 symbolic music theory and composition via **ABC notation**) with raw-audio MLLMs like **Music-Flamingo** reveals a fundamental divide:

| Dimension | Symbolic Music LM (ABC / MIDI, e.g., ChatMusician) | Raw-Audio Music MLLM (e.g., Music-Flamingo) |
|---|---|---|
| **Pitch, intervals & theory** | Lossless discrete symbols (major third $= 4$ semitones, $0\ \mathrm{cent}$ error); excels at counterpoint and transposition | Infers harmony implicitly from spectra/CQT; misreads inversions in dense polyphony or distorted guitars |
| **Temporal & rhythmic precision** | Explicit barlines and fractional note durations with exact beat resolution | Constrained by low-rate pooling ($12.5\ \mathrm{Hz} = 80\ \mathrm{ms}$), causing **frame-collision collapse** on fast notes |
| **Timbre, micro-groove & mix** | **Completely blind**: ignores breathy vocals, reverb space, compression groove, and live expressivity | **Core strength**: hears timbre, vocal emotion, stereo width, and mastering style directly |

Experiment `E08-09` quantifies audio frame collapse by hand: at $160\ \mathrm{BPM}$, sixteenth-note inter-onset intervals (IOI) are $60{,}000/(160\times 4) = 93.75\ \mathrm{ms}$, and thirty-second-note ornaments or fast arpeggios strike every $46.875\ \mathrm{ms}$.

In `E08-09`, start on a frame boundary and divide each onset time by the $80$ ms frame step, rounding down. The eight onsets occupy slots `0, 0, 1, 1, 2, 2, 3, 4`. The collision fraction is $1-5/8=37.5\%$. A frame index alone loses the ordering within that slot. A learned vector might still encode finer timing. Compare the symbolic conditioning in JASCO and ACE-Step 1.5 with fine-grained timing tasks in **MusTBench** (`arXiv:2605.29300`).

#### 3. Post-Generation Mixing, Headroom, and Stem Mastering

Raw stereo outputs from generative models rarely match release-ready masters. Production pipelines add three studio stages downstream:

1. **Stem balancing and DAW repainting**: Separate vocals, drums, bass, and harmony (natively via YuE/ACE-Step 1.5 or §8.4 SAM Audio), carve $200\text{–}500\ \mathrm{Hz}$ mud with EQ, and fix blemished bars via Eq. (8-8) masked ODE repainting.
2. **Loudness normalization and headroom**: Streaming targets integrate around $-14\ \mathrm{LUFS}$ with $-1.0\ \mathrm{dBTP}$ true-peak ceilings; if high CFG already clipped waveforms in latent space, downstream limiters cannot recover flat-topped transients.
3. **Low-frequency stereo phase coherence**: Stereo 44.1/48 kHz VAEs occasionally generate out-of-phase sub-bass ($< 120\ \mathrm{Hz}$) that cancels out on mono phone speakers; mastering collapses sub-bass to mono.

<a name="sec-8-2-4"></a>

### 8.2.4 Failure Boundary

> **Failure boundary.** In Eq. (8-11), persistent timing errors can accumulate without periodic anchors. To test the onset example, lower the tempo to $100$ BPM. Thirty-second notes now arrive every $75$ ms, still faster than $12.5$ notes/s. The eight onsets occupy seven slots, so the collision fraction falls to $12.5\%$. It depends on spacing and alignment with the grid.

---

<a name="sec-8-3"></a>

## 8.3 Video-to-Audio Foley and Native Joint Audio-Video Generation (MMAudio, Veo 3, LTX-2, and Ovi)

Scoring silent video (**Video-to-Audio, V2A**) and generating synchronized video and sound in a single pass (**Native Joint Audio-Video Generation, JAVG**) represent a major multimodal shift. Both tasks face a far stricter physical bar than semantic relevance alone: **millisecond cross-modal synchronization**.

<a name="sec-8-3-1"></a>

### 8.3.1 Perceptual Physics of Audio-Visual Synchronization and Cross-Correlation DeSync Derivation

#### 1. Asymmetric Psychoacoustic Tolerance Window (Unified ITU-R BT.1359 Sign Convention)

Because light travels far faster than sound and visual/auditory pathways differ in neural transit latency, **ITU-R BT.1359** defines a strongly asymmetric tolerance window. Throughout this book—unified identically with Chapter 18 (Figure 78)—we adopt the **standard ITU-R BT.1359 sign convention** $\Delta_{\mathrm{AV}} = t_{\mathrm{video}} - t_{\mathrm{audio}}$, where **negative means audio lags video and positive means audio leads video**:

$$-125\ \mathrm{ms} \;\le\; \Delta_{\mathrm{AV}} = t_{\mathrm{video}} - t_{\mathrm{audio}} \;\le\; +45\ \mathrm{ms} \tag{8-12}$$

The physics is immediately intuitive: audio arriving slightly after video ($\Delta_{\mathrm{AV}} < 0$) remains acceptable down to **$-125\ \mathrm{ms}$**; once audio precedes video ($\Delta_{\mathrm{AV}} > 0$) by over **$+45\ \mathrm{ms}$**, viewers perceive jarring causal reversal ("sound before impact").

> **Cross-Chapter Standard Unification**: ITU-R BT.1359-1 and EBU R37 share the exact same sign across [Chapter 18 §18.1–§18.2](18_embodied-av-avatars-gui-agents.md#sec-18-1) and Figures 43, 114, and 78:
>
> | Broadcast Sync Standard | Unified ITU-R Sign $\Delta_{\mathrm{AV}} = t_{\mathrm{video}} - t_{\mathrm{audio}}$ | Equivalent Lag $\tau_{\mathrm{lag}} = t_{\mathrm{audio}} - t_{\mathrm{video}} = -\Delta_{\mathrm{AV}}$ | Target Application |
> |---|---|---|---|
> | **EBU R37 (Strict Lip-Sync)** | **$[-60,\; +40]\ \mathrm{ms}$** (matches Eq. `18-4`) | $[-40,\; +60]\ \mathrm{ms}$ | Close-up talking avatars, hard transient Foley |
> | **ITU-R BT.1359-1 (Detectability)** | **$[-125,\; +45]\ \mathrm{ms}$** (Eq. `8-12`, Figs. 43/114) | $[-45,\; +125]\ \mathrm{ms}$ | General broadcast & V2A Foley dubbing |
> | **ITU-R BT.1359-1 (Acceptability)** | **$[-185,\; +90]\ \mathrm{ms}$** | $[-90,\; +185]\ \mathrm{ms}$ | Wide-shot ambience & tolerant streaming bounds |
>
> **Mnemonic**: **Negative = audio lags (wider tolerance to `-125 ms`); Positive = audio leads (strict cap at `+45 ms`)**. Evaluators must always report signed offsets so unsigned magnitudes never hide severe early-audio glitches.

> **Physical Intuition & 5-Frame `@ 25 Hz` Cross-Correlation Check (Acoustic Lag vs. Pre-Echo Failure)**: In air at room temperature, sound travels at $c_{\mathrm{sound}} \approx 343\ \mathrm{m/s}$. Watching a hammer strike from $10\ \mathrm{m}$ away, light arrives almost instantaneously (~$33.3\ \mathrm{ns}$) while sound lags naturally by $10 / 343 \approx 29.2\ \mathrm{ms}$. Because human perception evolved for sound trailing light, ITU-R BT.1359 is strongly asymmetric: audio *lagging* video ($\Delta_{\mathrm{AV}} < 0$, lag $\tau_{\mathrm{lag}} = -\Delta_{\mathrm{AV}} > 0$) is tolerated down to **$-125\ \mathrm{ms}$**, whereas audio *leading* video ($\Delta_{\mathrm{AV}} > 0$, hearing a strike before seeing it) triggers annoyance past **$+45\ \mathrm{ms}$**.
>
> Consider a 5-frame sequence at $25\ \mathrm{Hz}$ ($40\ \mathrm{ms}$/frame): visual optical-flow impact $\mathbf{v}_{\mathrm{vis}} = [0, 1, 0, 0, 0]$ (frame `1`, $t = 40\ \mathrm{ms}$) and generated Foley onset $\mathbf{a}_{\mathrm{aud}} = [0, 0, 0, 1, 0]$ (frame `3`, $t = 120\ \mathrm{ms}$). Computing discrete cross-correlation $C[\Delta k] = \sum_\ell v_{\mathrm{vis}}[\ell]\,a_{\mathrm{aud}}[\ell + \Delta k]$ across candidate shifts:
>
> | Candidate Shift $\Delta k$ | $-2$ ($-80\ \mathrm{ms}$) | $-1$ ($-40\ \mathrm{ms}$) | $0$ ($0\ \mathrm{ms}$) | $+1$ ($+40\ \mathrm{ms}$) | **$+2$ ($+80\ \mathrm{ms}$)** |
> |---|---:|---:|---:|---:|---:|
> | Cross-Correlation $C[\Delta k]$ | $0$ | $0$ | $0$ | $0$ | **$1$ (peak)** |
>
> The peak lands at $\Delta k^* = +2$ frames, giving acoustic lag $\tau_{\mathrm{lag}} = +80\ \mathrm{ms}$ (`|DeSync| = 0.080 s`) and unified ITU-R offset **$\Delta_{\mathrm{AV}} = -80\ \mathrm{ms}$**—comfortably inside `[-125, +45] ms`. Flipping the same `80 ms` error into **audio lead** ($\tau_{\mathrm{lag}} = -80\ \mathrm{ms}$, $\Delta_{\mathrm{AV}} = +80\ \mathrm{ms} > +45\ \mathrm{ms}$) immediately fails perception as jarring pre-echo ("hammer heard before impact").

#### 2. Onset Cross-Correlation `DeSync` and Sub-Frame Parabolic Refinement

**Start with a 6-frame hand example**. At $f_r = 100\ \mathrm{Hz}$ ($10\ \mathrm{ms}$/frame), let a visual strike occur at frame `2`, $\mathbf{v} = [0, 0, 1, 0, 0, 0]$, and a wood knock arrive $20\ \mathrm{ms}$ late at frame `4`, $\mathbf{a} = [0, 0, 0, 0, 1, 0]$.

Sliding $\mathbf{a}$ left by $k$ frames to compute $\sum_\ell v[\ell]\,a[\ell + k]$ hits its peak `1.0` solely at $k^* = +2$ ($a[2+2] = a[4] = 1$). Audio thus lags video by $20\ \mathrm{ms}$—written in unified ITU-R BT.1359 sign as **$\Delta_{\mathrm{AV}} = -20\ \mathrm{ms}$** (comfortably inside `[-125, +45] ms`).

Generalizing to continuous waveforms ([`av_sync_sam_audio.py`](../codes/chapters/ch08/core/av_sync_sam_audio.py), `E08-10`), first extract a half-wave rectified **Spectral Flux Onset Envelope** from log-magnitude STFT frames:

$$a[\ell] = \frac{1}{K}\sum_{k=0}^{K-1} \max\!\Big(0,\; \ln\bigl(1 + 10|X[k,\ell]|\bigr) - \ln\bigl(1 + 10|X[k,\ell-1]|\bigr)\Big) \tag{8-13}$$

Sample both video impact envelope $v[\ell]$ and audio onset envelope $a[\ell]$ at common rate $f_r$ (e.g., $100\ \mathrm{Hz}$), remove means, and compute normalized cross-correlation over integer shifts $k \in [-L_{\max}, +L_{\max}]$:

$$R[k] = \frac{\sum_{\ell} \tilde{v}[\ell]\,\tilde{a}[\ell + k]}{\|\tilde{\mathbf{v}}\|_2\,\|\tilde{\mathbf{a}}\|_2}, \qquad k^* = \arg\max_{k} R[k] \tag{8-14}$$

Positive $k > 0$ means $a[\ell + k]$ aligns with $v[\ell]$ (audio lags video). Eq. (8-14)'s fixed denominator $\|\tilde{\mathbf{v}}\|_2\|\tilde{\mathbf{a}}\|_2$ acts as a bias-stabilizing taper at large $|k|$ (matching `av_sync_sam_audio.py`), avoiding the edge-variance blowup of unbiased $1/(n-|k|)$ normalization when overlap shrinks.

To resolve sub-frame timing past $10\ \mathrm{ms}$, fit $f(\delta)=a\delta^2+b\delta+c$ through $(-1,R[k^*-1])$, $(0,R[k^*])$, and $(+1,R[k^*+1])$, giving $b=(R[k^*+1]-R[k^*-1])/2$ and $a=(R[k^*-1]-2R[k^*]+R[k^*+1])/2<0$. Setting $f'(\delta^*)=2a\delta^*+b=0$ gives $\delta^*=-b/(2a)$, and negating converts lag into unified ITU-R BT.1359 offset $\hat{\Delta}_{\mathrm{AV}}$:

$$\delta^* = \frac{R[k^* - 1] - R[k^* + 1]}{2\bigl(R[k^* - 1] - 2R[k^*] + R[k^* + 1]\bigr)}, \qquad \hat{\Delta}_{\mathrm{AV}} = -\frac{k^* + \delta^*}{f_r} \times 1000\ \mathrm{ms} \tag{8-15}$$

**3-point check, script sign bridge, and failure modes**: Plugging $(0.70, 0.90, 0.80)$ gives $\delta^* = (0.70-0.80)/[2(0.70-1.80+0.80)] = +1/6$ frame, which at $f_r=100\ \mathrm{Hz}$ equals $+1.67\ \mathrm{ms}$ lag (shifting $\hat{\Delta}_{\mathrm{AV}}$ by $-1.67\ \mathrm{ms}$); symmetric envelopes ($R[k^*-1]=R[k^*+1]$) yield $\delta^*=0$. Note that `av_sync_sam_audio.py` and `MANIFEST.json` print lag $\tau_{\mathrm{lag}} = -\Delta_{\mathrm{AV}}$, so 120 ms lagging audio appears as **$\Delta_{\mathrm{AV}} = -120\ \mathrm{ms}$** in ITU-R notation and Figure 43 and `+120 ms` in the script lag field.

Onset cross-correlation also faces two physical limits: on steady 120 BPM drums ($T_{\mathrm{beat}}=500\ \mathrm{ms}$), $R[k]$ repeats every $500\ \mathrm{ms}$, requiring search radius $L_{\max}<T_{\mathrm{beat}}/2$ to prevent off-by-one-beat aliasing; on flat-flux ambience such as steady rain, onset variance vanishes, motivating neural synchronizers like **Synchformer** in MMAudio and HunyuanVideo-Foley.

Across six ground-truth offsets $\Delta_{\mathrm{AV}} \in \{+80, +30, 0, -40, -120, -200\}\ \mathrm{ms}$ in `E08-10`, parabolic cross-correlation achieves max error **$0.0112\ \mathrm{ms}$**, rejecting early $+80\ \mathrm{ms}$ and late $-200\ \mathrm{ms}$ while passing $+30, 0, -40, -120\ \mathrm{ms}$.

#### 3. Cross-Rate Scaled RoPE and Streaming Audio Sink Tokens

Inside a neural backbone, video latents run at $r_v \in \{8, 24, 25\}\ \mathrm{FPS}$ while audio latents run at $r_a \in \{21.5, 25, 43.07\}\ \mathrm{Hz}$.

A 3-line check shows the mismatch: at wall-clock $t = 2.0\ \mathrm{s}$, `24 fps` video reaches frame **`48`** while `25 Hz` audio reaches frame **`50`**; sharing one base frequency $\theta_j$ drifts by `10` frames in 10 seconds. Scaling audio frequencies by $24 / 25 = 0.96$ turns frame 50's phase into $50 \times 0.96\theta = \mathbf{48\theta}$, phase-locking both streams exactly.

**MMAudio** (`2412.15322`) and **Ovi** (`2510.01284`) use **Scaled RoPE**. With a common time origin and fixed frame rates, scaling makes the continuous position coordinates of both modalities yield the same rotation angle at a given time.

$$\theta_j^{(\mathrm{aud})} = \theta_j^{(\mathrm{vid})} \cdot \frac{r_v}{r_a} \implies \theta_j^{(\mathrm{aud})}\, p_a = \left(\theta_j^{(\mathrm{vid})} \frac{r_v}{r_a}\right)\!(r_a t_{\mathrm{sec}}) = \theta_j^{(\mathrm{vid})}\, p_v \tag{8-16}$$

In `E08-11` ($r_v = 25\ \mathrm{Hz}$, $r_a = 43.0664\ \mathrm{Hz}$), unscaled RoPE accumulates $3.0705\ \mathrm{rad}$ wrapped phase error by $t_{\mathrm{sec}} = 1.0\ \mathrm{s}$ (nearly complete phase inversion), whereas Eq. (8-16) drives phase error to machine zero ($10^{-15}\ \mathrm{rad}$) at both $1.0\ \mathrm{s}$ and $3.5\ \mathrm{s}$.

Distinguish cross-rate Scaled RoPE from **long-horizon rotary length extrapolation**. Eq. (8-16) locks heterogeneous clocks, but pushing inference beyond training length $L_{\mathrm{train}}$ drives mid-frequency pairs $\theta_j = b^{-2j/D_{\mathrm{head}}}$ into unseen phase angles and distorts attention—explaining Kling-Foley's drift past `20 s` below and echoing §8.2.1's 4-minute frame budget (`5,160` frames at `21.5 Hz` versus `1,200` frames at `5 Hz`, which fits directly inside the training horizon).

When extrapolating past $L_{\mathrm{train}}$ by scale factor $s = L/L_{\mathrm{train}} > 1$, uniform Position Interpolation ($\theta_j/s$) blurs high-frequency transient resolution, whereas NTK-aware base scaling $b' = b\cdot s^{D_{\mathrm{head}}/(D_{\mathrm{head}}-2)}$ or **YaRN** stretches low-frequency macro-form wavelengths while keeping high-frequency beat alignment sharp.

Streaming block-causal audio-video generation can leave very little visible history. When **OmniForcing** (`2603.11647`) switches from bidirectional to block-causal attention, early audio tokens can attend to very few keys. The authors observed sharply concentrated softmax weights and unstable gradients during training.

OmniForcing places learnable **Audio Sink Tokens** in the global prefix. Identity RoPE leaves them free of positional rotation. To isolate the effect of diverting attention, `E08-11` uses one sink pair $(\mathbf{k}_{\mathrm{sink}}, \mathbf{v}_{\mathrm{sink}})$ with $\mathbf{v}_{\mathrm{sink}}=\mathbf{0}$. This slot absorbs $74.08\%$ of attention and the noise output norm falls from $2.0799$ to $0.5390$.

![Figure 43: ITU-R BT.1359 and EBU R37 asymmetric AV-sync tolerance windows and cross-modal onset cross-correlation curves (mechanistic simulation)](../figures_en/fig43_ch08_av_sync_offset_curve.png)

Read **Figure 43** (mechanistic simulation) in three steps to connect international broadcast tolerance windows, simulated offset distributions, and cross-correlation diagnostics:

1. **Left panel (a) — lock in the unified ITU-R BT.1359 sign and nested windows (mechanistic simulation)**: The top banner states the book-wide convention (**Neg = audio lags `[-125 ms]` | Pos = audio leads `[+45 ms]`**), while the light-green and light-blue shaded bands mark the `ITU-R BT.1359` detectability window `[-125, +45] ms` and the stricter `EBU R37` broadcast window `[-60, +40] ms`. Human acceptance (slate curve) slopes gently on the lag side yet plunges past `+45 ms` on the lead side. Shared-timestep joint AV generation (dashed green mechanistic simulation) forms a tight spike inside both windows, whereas unaligned post-hoc dubbing (orange dash-dot) spreads wide across the boundaries.
2. **Right panel (b) — read the cross-correlation peak**: Synchronized Foley (solid green) peaks at **`Δ_AV = 0 ms`**, whereas 120 ms lagging Foley (dashed red) shifts left to **`Δ_AV = -120 ms`**, brushing right against the `-125 ms` human lag cliff.
3. **Verify immediately with headphones**: Both companion WAVs below embed a crisp **`2.6 kHz` visual-beat click cue** so your ears hear `0 ms` single hits versus `-120 ms` double strikes even without video.

> **Audition Comparison (Shared Export Gain `0.5307`, Embedded `2.6 kHz` Visual-Beat Click Cue; lower volume first)**: Synthesized deterministically by [`generate_ch08_audio.py`](../codes/chapters/ch08/examples/generate_ch08_audio.py) at $16\ \mathrm{kHz}$ with crisp **`2.6 kHz` visual-beat clicks** at **`[0.40, 1.00, 1.60, 2.20] s`** layered with wooden Foley knocks (verified via `MANIFEST.json` and `--check`):
>
> | Audio Clip (2.56 s, 16 kHz) | RMS / Peak (dBFS) | ITU-R Offset $\Delta_{\mathrm{AV}}$ (Script Lag) | Timestamps & Unmistakable Auditory Cue |
> |---|---|---|---|
> | [`ch08_av_in_sync.wav`](../codes/chapters/ch08/audio/ch08_av_in_sync.wav) | $-28.48$ / $-1.41$ | **`-0.02 ms`** (lag `0.02 ms`) | `2.6 kHz` click and wood knock lock together at `0.40 / 1.00 / 1.60 / 2.20 s` as **4 crisp unified single strikes** |
> | [`ch08_av_desync_120ms.wav`](../codes/chapters/ch08/audio/ch08_av_desync_120ms.wav) | $-28.36$ / $-3.75$ | **`-120.05 ms`** (lag `120.05 ms`) | `2.6 kHz` click stays on `0.40 / 1.00 / 1.60 / 2.20 s` while wood knock drags to `0.52 / 1.12 / 1.72 / 2.32 s`, creating a clear **"tick–tock" double strike** |

<a name="sec-8-3-2"></a>

### 8.3.2 Synchronized V2A Foley Dubbing: From Semantic Adapters to MMAudio, ThinkSound, Kling-Foley, and HunyuanVideo-Foley

**Can a door slam before the door appears?** Video-to-audio generation (V2A) must accommodate off-screen cues. [StemCue](https://arxiv.org/html/2612.17710v1) generates stems independently from shared video features. Each frame can be active, silent or unspecified. An editor can cue the slam early while leaving the background timeline unspecified. Count missed activity separately from sound in requested silence. The study targets 9-second, 16 kHz temporary tracks for post-production. Long-form continuity needs separate testing.

1. **Early semantic bridges and adapters (2023–2024)**: These systems attached visual semantic mappers and onset controllers onto frozen text-to-audio backbones, proving feasibility while inheriting synchronization limits from decoupled training (full comparison in [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md)).
2. **Multimodal flow-matching synchronization and CoT planning (late 2024–2025)**:
   - **MMAudio** (Cheng et al., `arXiv:2412.15322`): overcame scarce paired AV data by jointly training an **MM-DiT** with OT-CFM across large audio-text and AV corpora. CLIP samples video at **8 FPS** for semantics. **Synchformer** (`arXiv:2401.16423`) takes 25 FPS input and produces 24 Hz synchronization features on the paper’s 8 s and 10 s clips. MMAudio uses framewise AdaLN and scaled RoPE (Eq. `(8-16)`). On `VGGSound`, `MMAudio-L-44.1kHz` (1.03B) slashes `DeSync` from FoleyCrafter's `1.225 s` down to **`0.442 s`** and `FD_PaSST` from `140.09` to **`60.6`** in `1.96 s` per sample on an H100 after warm-up, excluding disk I/O (**`L06` CC-BY-NC-4.0 weights**).
   - **AudioX** (Tian et al., `arXiv:2503.10522`): unifies text, video, image, music, and audio prompts via Multimodal Adaptive Fusion (`MAF`), reaching `VGGSound` V2A `FAD 1.15 / IS 11.69` and TV2A `IS 12.90` (**`L19` CC-BY-NC-4.0**).
   - **DeepSound-V1** (`arXiv:2503.22208`) uses multimodal reasoning to detect voice-over and examines the effect of removing mismatched speech. **ThinkSound** (Liu et al., `arXiv:2506.21448`) uses chain-of-thought (CoT) reasoning for initial Foley generation, interactive object refinement and targeted editing. Table 1 compares ThinkSound with and without CoT on the VGGSound test set. Enabling CoT reduced `FD` from `39.84` to **`34.56`**. In the same listening study, mean `MOS-Q` rose from `3.91` to **`4.02`** and `MOS-A` from `4.04` to **`4.18`** (reported time `1.07 s` per clip with CoT, subject to `L19` NC research and Stability VAE terms).
3. **Industrial arbitrary-length Foley and representation alignment (late 2025–2026)**:
   - **Kling-Foley** (Wang et al., Kuaishou, `arXiv:2506.19774`): uses MM-DiT and conditional flow matching for Foley generation, conditioned on clip start time and duration. The team released **`Kling-Audio-Eval`** and notes that clips over 20 seconds can drift out of sync.
   - **HunyuanVideo-Foley** (Shan et al., Tencent, `arXiv:2508.16930`): builds a hybrid DiT ($N_1$ multimodal + $N_2$ audio-only blocks) over 48 kHz **DAC-VAE** latents using SigLIP-2 and CLAP, adding **ATST-Frame REPA** alignment Eq. `(8-9)` to reduce the risk of visual gradients overwhelming acoustic detail. It achieves `FD_PANNs 6.07` / `PQ 6.12` / `DeSync 0.54 s` on `Kling-Audio-Eval` and `MOS-Q 4.14` / `MOS-T 4.15` on `MovieGen-Audio-Bench`. **Compliance Alert (`L18`)**: its license **explicitly prohibits use in the EU, UK, and South Korea** plus a 100M MAU cap.
   - **Mirelo SFX 2.0 (Commercial Production Note, Oct 2026)**: no public paper; exemplifies studio 10-minute frame-locked Foley with **Preserve Speech**, negative prompting, and multi-stem DAW export.

<details>
<summary>📚 Extended Reading: Early V2A Semantic-Bridge & Adapter Lineage (2023–2024)</summary>

1. **Early semantic bridges and adapters (2023–2024)**. **V2A-Mapper** (`2308.09300`) uses a regression or generative mapper to turn CLIP visual features into a pseudo CLAP audio embedding for AudioLDM. **Seeing and Hearing** (`2402.17723`) uses ImageBind to guide audio and video latent alignment at inference. **FoleyCrafter** (`arXiv:2407.01494`) adds a semantic adapter and a temporal controller with an onset detector to a pretrained text-to-audio model. **MultiFoley** (`2411.17698`) supports video, text and optional reference audio for 48 kHz Foley generation.

</details>

The table below summarizes V2A Foley architectures, same-harness benchmarks from [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json) **`Matrix 7` (Sub-table A)**, GPU recipes in [`HB-02`](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md) §4.5/§5.3, and four-layer license bounds:

| V2A Foley System | Year & arXiv | Core Sync & Generative Mechanism | Representative Same-Harness Scores (`Matrix 7` Sub-table A) | Four-Layer License Bound |
|---|---|---|---|---|
| **FoleyCrafter** | 2024, `2407.01494` | Pretrained T2A LDM + semantic adapter + onset controller | `VGGSound`: `FD_PaSST 140.09`, `DeSync 1.225 s` | Open research baseline |
| **MMAudio-L** | 2024, `2412.15322` | MM-DiT OT-CFM + 8 FPS CLIP + 25 FPS Synchformer + Scaled RoPE | `VGGSound`: **`FD_PaSST 60.6`**, `FD_PANNs 4.72`, **`DeSync 0.442 s`**, `1.96 s` | **`L06`** MIT code / CC-BY-NC-4.0 weights |
| **AudioX** | 2025, `2503.10522` | Anything-to-Audio DiT + Multimodal Adaptive Fusion (`MAF`) | `VGGSound`: V2A `FAD 1.15 / IS 11.69`; TV2A `IS 12.90` | **`L19`** CC-BY-NC-4.0 |
| **ThinkSound** | 2025, `2506.21448` | MLLM CoT acoustic planning + interactive flow DiT | Tab. 1 (w/ CoT): **`FD 34.56`**, `MOS-Q 4.02`, `MOS-A 4.18`, `1.07 s` | **`L19`** NC research + Stability VAE |
| **Kling-Foley** | 2025, `2506.19774` | Arbitrary-length MM-DiT CFM + `Kling-Audio-Eval` | Open industrial `Kling-Audio-Eval` benchmark | Closed model / open eval suite |
| **HunyuanVideo-Foley** | 2025, `2508.16930` | 48 kHz DAC-VAE + Hybrid DiT + SigLIP-2 + ATST-Frame REPA | `Kling-Eval`: **`FD_PANNs 6.07`**, `PQ 6.12`, `DeSync 0.54 s`; `MovieGen MOS-T 4.15` | **`L18`** **EU/UK/KR ban** + 100M MAU |

<a name="sec-8-3-3"></a>

### 8.3.3 Native Joint Audio-Video Generation (JAVG): Unified DiT Cross-Attention and the 2025–2026 Frontier

Cascading silent video generation followed by V2A dubbing hits a structural ceiling: the video model renders lip motion, string plucks, and pouring fluids blind to the audio waveform, forcing downstream Foley to chase pixels retroactively and breaking on dialogue lip-sync, music performance, and off-screen causality.

**Native Joint Audio-Video Generation (JAVG)** resolves this split by denoising spatiotemporal video patches and 1D audio latents simultaneously from noise inside one backbone, locking causal audio-visual dynamics at every flow step.

![Figure 114: Native joint audio-video generation (JAVG): heterogeneous latents, dual-tower phase-locked DiT (ITU-R BT.1359 sign), and offline vs. streaming decode](../figures_en/fig114_concept_joint_av_ltx2.png)

Read **Figure 114** left to right across `① → ② → ③` by tracing a 2-second clip generated jointly from noise:

1. **Stage ① — extreme token-count asymmetry**: For the same 2 seconds, a 24 fps 3D causal video VAE with $8\times$ temporal stride (48 frames $\to$ 6 steps) emits `[6×16×28] ≈ 2.7k` spacetime patches, while a 25 Hz 1D stereo audio VAE emits just `[50, 128] = 50` frames—still a **~54× visual-to-audio ratio** that would drown audio gradients if weights were shared naively.
2. **Stage ② — joint phase-locked DiT trunk**: Video and audio branches maintain isolated QKV projections and AdaLN-Zero blocks; bidirectional cross-attention in the center uses physical-clock **Scaled-RoPE** to keep sync inside the unified **ITU-R BT.1359 window (Neg = audio lags `[-125 ms]`, Pos = audio leads `[+45 ms]`)**.
3. **Stage ③. Offline generation and streaming distillation**. In the top-right blue box, **LTX-2 / Ovi** use bidirectional attention over the entire sequence. In the bottom-right red box, **OmniForcing** uses block-causal attention. The gold **Audio Sink Token** column on the left gives early audio blocks additional keys. The paper reports sustained throughput of about `25 FPS` on one GPU and first-chunk latency of about `0.7 s`.

#### 1. Three Core Architectural Mechanics of Unified Audio-Video DiTs

Linking 3D video latents ($T_v \times H_v \times W_v$) with 1D audio latents ($T_a$) inside one DiT (**Figure 114**) relies on three essential designs:

1. **Modality-isolated QKV / AdaLN-Zero and dual topologies**: Facing that ~54× token disparity, open JAVG splits into two families: **unified multimodal DiTs (`LTX-2`, `JavisDiT++`)** assign modality-specific `AdaLN-Zero` and `Q/K/V` projections inside shared joint self-attention, while **symmetric twin-tower stitching (`Ovi`, `UniVerse-1`)** mirrors a pretrained video DiT (Wan 2.1/2.2) with a matching audio DiT linked by blockwise bidirectional cross-attention to slash pretraining cost.
2. **Unified 3D-video / 1D-audio temporal RoPE phase lock**: Beginners often wonder how hundreds of spatial video patches align with one audio frame. The answer is clean: all $16\times 28 = 448$ spatial patches in frame $t_v$ **share the exact same temporal coordinate $p_v = r_v t_v$** while carrying $(h, w)$ in separate spatial channels; cross-modal attention matches audio solely on the temporal RoPE channel, naturally locking onto moving lips or an impacting hammer. Scaling audio rotary frequencies via Eq. `(8-16)` makes the temporal inner product depend strictly on physical time lag $\Delta t = t_v - t_a$ by rotation-matrix orthogonality $\mathbf{R}(\phi_v)^\top\mathbf{R}(\phi_a)=\mathbf{R}(\phi_a-\phi_v)$:

    $$
    \left\langle \mathbf{R}\!\left(\theta^{(\mathrm{vid})}\,r_v t_v\right)\mathbf{q}_{v,t_v},\; \mathbf{R}\!\left(\theta^{(\mathrm{aud})}\,r_a t_a\right)\mathbf{k}_{a,t_a} \right\rangle
    = \mathbf{q}_{v,t_v}^\top\,\mathbf{R}\!\left(\theta^{(\mathrm{vid})}\,r_v (t_a - t_v)\right)\mathbf{k}_{a,t_a}
    $$

    This identity phase-locks every audio frame to all co-occurring spatial patches without face detectors or optical flow, enabling data-driven multi-speaker lip-sync and physical impact timing.

3. **Modality-balanced noise schedules and streaming Audio Sink Tokens**: Because 3D video patches carry higher spatial redundancy than compact 1D audio latents, `LTX-2` and `Ovi` apply decoupled flow-time shifts or balanced loss weights across modalities. For chunk-causal real-time streaming (`OmniForcing`), prepending the zero-rotation **Audio Sink Token** (§8.3.1) reduces excessive attention concentration when early audio blocks have little visible history.

#### 2. Commercial and Open-Weight JAVG Landscape (2025–2026)

The table below contrasts flagship closed and open JAVG systems across architecture, synchronization, and commercial licensing:

| Representative System | Date & Source | Joint Architecture & Sync Mechanism | Core Capabilities, License & Role |
|---|---|---|---|
| **Google Veo 3 / Veo 3.1** | May 2025+ (closed) | Unified single-pass spatiotemporal video-patch & audio-latent denoising | Commercial landmark: native lip-synced dialogue, physical Foley, ambience, and music (3.1: 4K / 48 kHz) |
| **Kuaishou Kling 2.6 / 3.0 Omni** | Late 2025–2026 (closed) | Native multimodal unified spatiotemporal AV co-generation | Commercial counterpart: up to 15 s, 4K, multi-shot storyboard coherence with native speech, SFX & ambience |
| **OpenAI Sora 2 / Pro** | 2025–2026 (closed) | Physics-aware joint AV spatiotemporal Transformer + camera control | Integrates character dialogue, soundscapes, and coherent cinematography natively |
| **LTX-2** (Lightricks) | 2026-01, `2601.03233` | Unified open T2AV / A2V DiT with 2-stage synced upscaling & FP8/NVFP4 quantization | Widely deployed open production JAVG backbone; note **`L10` `<$10M ARR` revenue cap** |
| **Ovi** (Character.AI & Yale) | 2025-10, `2510.01284` | **Symmetric Twin Towers**: 5B Wan 2.2 video DiT + 5B audio DiT + bidirectional cross-attn + **Scaled RoPE** | Purely data-driven multi-speaker lip-sync and contextual Foley with no face detectors |
| **JavisDiT / JavisDiT++** | `2503.23377` / `2602.19163` | Joint AV DiT + Hierarchical Spatio-Temporal Prior Sync (`HiST-Sypo`) | Early open JAVG pioneer; released the `JavisBench` evaluation suite |
| **UniVerse-1** | 2025-09, `2509.06155` | **Expert Stitching**: blockwise fusion of pretrained video DiT (Wan 2.1) & audio DiT | Avoids full joint pretraining cost while strengthening ambient & lip synchronization |
| **OmniForcing** | 2026-03, `2603.11647` | **Joint Self-Forcing Distillation** converting offline JAVG (LTX-2) into chunk-causal streaming + **Audio Sink Token** | About **25 FPS** sustained on one GPU, with about $0.7\ \mathrm{s}$ to generate and decode the prefix and first chunk |

<a name="sec-8-3-4"></a>

### 8.3.4 Failure Boundary

> **Failure boundary**. **AV-Phys Bench** (`arXiv:2605.07061`, May 2026) evaluated three proprietary and four open joint audio-video generators. Scores fell on event and environment transitions. Even strong proprietary models struggled with **Anti-AV-Physics prompts**, such as asking a feather landing on cotton to sound like a hammer strike. The prompts target eight-second clips. Audio-video drift in streaming runs beyond ten seconds requires a separate test.

---

<a name="sec-8-4"></a>

## 8.4 Instruction-Based Audio Editing and Universal Prompted Separation (Deep Dive: Meta SAM Audio)

In post-production, film mixing, and agent front-ends, users often want **surgical edits to an existing recording** rather than synthesis from scratch: removing a siren from a street interview, pulling lead guitar out of a live rehearsal, or replacing seconds 3–5 of applause with rain. This capability underwent a major architectural transition from **discriminative time-frequency masking** to **generative multimodal-prompted dual-stem flow matching**.

<a name="sec-8-4-1"></a>

### 8.4.1 From Discriminative Masks to Generative Flow-Matching Editing: AUDIT, AudioSep, FlowSep, and InstructAudio

Early text-queried separation and editing developed along two complementary lines:

1. **Discriminative time-frequency masking (AudioSep & CLAPSep, `arXiv:2308.05037`, `arXiv:2402.17455`)**: **AudioSep** guides a ResUNet with a frozen CLAP text encoder to predict a magnitude mask $M(k,\ell)$ and a phase residual from the complex mixture STFT; **CLAPSep** (Ma et al., `arXiv:2402.17455`) adds positive/negative multimodal text-and-audio queries for sharper target extraction. In a simplified example without phase correction, complementary real masks $M$ and $1-M$ on the same complex spectrum yield stems whose spectra sum to the mixture spectrum. Their energies need not add to the mixture energy. For $M=0.5$, each stem has one quarter of the original energy. Masking faces limits on **heavily overlapped mixes** where tangled phases force a trade-off between bleed and spectral hollowing ("underwater metallic noise").
2. **Generative latent diffusion and flow-matching editing (AUDIT, AudioEditor, FlowSep, InstructAudio, and Audio-Omni)**:
   - **AUDIT** (`arXiv:2304.00830`): feeds input audio latents plus T5 edit instructions (add, drop, replace, inpaint, super-resolve) directly into an LDM without requiring full target captions.
   - **AudioEditor** (`arXiv:2409.12466`): uses DDIM inversion and null-text optimization without retraining the model. It then applies end-of-token (EOT) suppression and updates prompt embeddings using differences between cross-attention maps.
   - **FlowSep** (`arXiv:2409.07614`): replaces discriminative masks with **generative OT-CFM** inside a Mel VAE latent space, resynthesizing occluded harmonics cleanly to curb bleed and spectral hollowing.
   - **InstructAudio** (`arXiv:2511.18487`) and **Audio-Omni** (`arXiv:2604.10708`): unify conversational instruction parsing with versatile speech, music, and SFX editing.

Two issues remain. **Can the prompt identify the object and time span?** Some systems combine text and audio, but text alone cannot easily pinpoint *"the speaker in red on the left"* or *"only the cough at 1.2–2.8 s"*. **Does the separated audio remain consistent with the mixture?** Generating a single stem without constraints can introduce absent notes or drop subtle background cues. **Meta SAM Audio** was engineered to close both gaps at once.

<a name="sec-8-4-2"></a>

### 8.4.2 Deep Architecture Anatomy of Meta SAM Audio: DAC-VAE Dual-Stem Latents and Tri-Modal Prompting

**Meta SAM Audio** (`arXiv:2512.18099`, Dec 2025) brings vision's *Segment Anything* interaction paradigm to $48\ \mathrm{kHz}$ universal audio, unifying speech, music, and environmental sound separation inside one flow-matching DiT built on four core design choices:

#### 1. 48 kHz DAC-VAE Continuous Latents and Dual-Stem Tensor Puzzle

Start with a 3-second tensor puzzle (matching Figure 115 and `E08-15`). Suppose a 3-second mix layers human speech with keyboard typing and you prompt **"Extract typing sound."** SAM Audio replaces Descript Audio Codec's discrete RVQ bottleneck with a continuous Gaussian VAE (**DAC-VAE**), compressing $48\ \mathrm{kHz}$ waveforms to **$25\ \mathrm{Hz}$** ($1{,}920\times$ ratio, $40\ \mathrm{ms}$/frame, so 3 s equals $T = 75$ frames) into `[75, 128]` matrices.

Rather than predicting only the target source, SAM Audio stacks **target latent** $\mathbf{z}_{\mathrm{tgt}}$ (keyboard, `128d`) and **residual background latent** $\mathbf{z}_{\mathrm{res}}$ (clean speech, `128d`) along channels into a `256d` joint target, concatenating every **frame-aligned 25 Hz stream** along channels while routing **variable-length text** through Cross-Attention:

See **Figure 115** below for the complete 464-dim per-frame channel concatenation ($\mathbf{x}_\tau$ `256d` + $\mathbf{z}_{\mathrm{mix}}$ `128d` + $\mathbf{c}_{\mathrm{vis}}$ `64d` + $\mathbf{c}_{\mathrm{span}}$ `16d`) alongside frozen T5-base text cross-attention.

This reflects a universal multimodal DiT design rule: **frame-synchronous signals concatenate along channels; variable-length global semantics inject via cross-attention**. Written as dual-stem OT-CFM:

$$\mathbf{x}_1 = \bigl[\mathbf{z}_{\mathrm{tgt}} \;\|\; \mathbf{z}_{\mathrm{res}}\bigr] \in \mathbb{R}^{T \times 256}, \qquad \mathbf{x}_\tau = (1 - \tau)\mathbf{x}_0 + \tau \mathbf{x}_1, \qquad \mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{T\times 256}) \tag{8-17}$$

Why does joint dual-stem training lift single-stem FlowSep from `SAJ 2.27` to `4.52`? Forcing every acoustic component of $\mathbf{z}_{\mathrm{mix}}$ to be accounted for in either target or residual imposes an implicit energy-partition constraint that curbs dropped tails and hallucinated notes, while text, visual masks, and time spans orthogonally disambiguate **class, spatial instance, and time interval**. The decoded waveforms are approximately mixture-consistent when $\mathrm{Dec}(\mathbf{z}_{\mathrm{tgt}}) + \mathrm{Dec}(\mathbf{z}_{\mathrm{res}}) \approx \mathbf{x}_{\mathrm{mix}}$, though joint prediction alone does not enforce exact zero-sum error; Eq. (8-21) provides the explicit projection.

![Figure 115: Meta SAM Audio tri-modal separation architecture: left-to-right flow across multimodal encoding, dual-track flow DiT, and dual-stem decode with reranking](../figures_en/fig115_concept_sam_audio_dual_stem.png)

#### 2. Figure 115 Left-to-Right Walkthrough (`① → ② → ③`) and Tri-Modal Prompt Topology

Follow **Figure 115** strictly left to right across `① → ② → ③`:

- **① Mix & Trimodal Prompt**: The 48 kHz mixture encodes to 25 Hz `z_mix` (`[T, 128]`), joined on demand by SAM 2 visual masks `c_vis`, active time spans `c_span` (`+ / <sil>`), and T5 text (`"Extract typing sound"`).
- **② Dual-Track Flow-Matching DiT (500M / 1B / 3B)**: Concatenates all four 25 Hz frame-aligned streams along channels, injects T5 text via per-layer Cross-Attention, and adds early/mid-layer auxiliary AED alignment loss.
- **③ Channel Split → Dual 48 kHz Wave Decode & Best-of-$k$ Rerank**: Splits output $\hat{\mathbf{x}}_1$ (`256d`) into 48 kHz target (keyboard) and residual (clean vocals), then reranks default $k = 8$ draws via reference-free **SAJ + CLAP**; see [`HB-02`](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md) §4.5/§5.3 for GPU recipes.

| Conditioning Input | Front-End Encoder | Latent Geometry & Alignment | DiT Injection Pathway |
|---|---|---|---|
| **Original Mixture** | Frozen DAC-VAE encoder | $\mathbf{z}_{\mathrm{mix}} \in \mathbb{R}^{T \times 128}$ (exact 25 Hz frame lock) | **Channel-concatenated** with noisy state $\mathbf{x}_\tau \in \mathbb{R}^{T\times 256}$ |
| **Text Prompt** | Frozen **T5-base** | Variable-length semantic token sequence $\mathbf{c}_{\mathrm{text}}$ | **Dedicated cross-attention** inside every DiT block |
| **Visual Object Masks** | Meta **PE** (+ SAM 2 masks) | Framewise sounding-object visual features resampled to 25 Hz ($\mathbf{c}_{\mathrm{vis}}$) | **Channel-concatenated** onto the 25 Hz latent grid |
| **Temporal Span Anchors** | Framewise span encoder | Maps start/end timestamps to 25 Hz discrete anchors (`+` active / `<sil>` inactive) | **Channel-concatenated** onto the 25 Hz latent grid |

In `E08-15`, encoding two spans $[(0.4, 1.0), (1.8, 2.4)]\ \mathrm{s}$ across $3.0\ \mathrm{s}$ ($75$ frames) activates exactly $30$ `+` frames ($40.0\%$), giving a concatenated DiT frame width of `256 + 128 + 64 + 16 = 464`.

#### 3. Model Sizes, Time Modulation, and Auxiliary Audio Event Detection (AED) Alignment Loss

> **Cross-Chapter Acronym Disambiguation (Must Read)**: Here, **`AED`** follows the original paper's **Audio Event Detection** (synonymous with Chapter 7 §7.1's Sound Event Detection, SED), recognizing which sound events occur in each frame. It is **completely distinct** from Chapter 4's ASR acronym **Attention-based Encoder–Decoder (AED)**. Whenever you read "frozen AED teacher" below, read it as a frozen *sound-event detector*, never a Whisper-style transcription encoder–decoder.

SAM Audio releases three open DiT scales (counting DiT parameters only, excluding frozen T5-base, visual **PE**, and DAC-VAE; `PE-AV` is used only inside judge `SAJ`): **`sam-audio-small`** (~500M, 12 layers, hidden width `1536`, auxiliary alignment at block 2), **`sam-audio-base`** (~1B, 16 layers, width `2048`, block 4), and **`sam-audio-large`** (~3B, 22 layers, width `2816`, block 6). While Table 8 discloses hidden widths, exact head counts, auxiliary weight $\lambda_{\mathrm{aux}}$, and the external AED teacher checkpoint ID remain undisclosed.

A shared MLP maps flow time $\tau \in [0, 1]$ to global modulation parameters combined with per-layer learned depth biases for AdaLN and residual gating. Training sums OT-CFM velocity regression with early-layer **Audio Event Detection (AED / SED) teacher alignment** (cognate with §8.1.3 REPA):

$$\mathcal{L}_{\mathrm{SAM\text{-}Audio}}(\theta) = \mathbb{E}_{\tau,\mathbf{x}_0,\mathbf{x}_1,\mathbf{c}}\!\Big[\big\|\mathbf{v}_\theta(\mathbf{x}_\tau, \tau \mid \mathbf{z}_{\mathrm{mix}}, \mathbf{c}_{\mathrm{text}}, \mathbf{c}_{\mathrm{vis}}, \mathbf{c}_{\mathrm{span}}) - (\mathbf{x}_1 - \mathbf{x}_0)\big\|_2^2\Big] + \lambda_{\mathrm{aux}}\,\mathcal{L}_{\mathrm{aux}}\!\bigl(\mathrm{MLP}_l(\mathbf{h}^{(l)}),\; \mathbf{f}_{\mathrm{AED}}\bigr) \tag{8-18}$$

#### 4. Inference Pipeline: CFG-Free 16-Step Midpoint ODE and $k=8$ Perceptual Reranking (SAJ)

At inference, SAM Audio samples $k = 8$ Gaussian seeds $\mathbf{x}_0^{(j)} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ in parallel, integrating each with **$N = 16$ Midpoint ODE steps** and, per §6.1 of the primary paper, **no classifier-free guidance**—the authors report that CFG yielded no improvement in their setting. Each candidate therefore costs only $16 \times 2 = 32$ DiT passes (`E08-13`), splitting $(\hat{\mathbf{z}}_{\mathrm{tgt}}^{(j)}, \hat{\mathbf{z}}_{\mathrm{res}}^{(j)})$ and decoding to $48\ \mathrm{kHz}$ dual waveforms.

It then applies **test-time compute scaling (Best-of-$k$ reranking)**: frozen **CLAP** (or ImageBind for visual prompts) paired with reference-free **SAM-Audio-Judge (SAJ)** scores all $k = 8$ candidates and outputs the highest-ranked separation.

<a name="sec-8-4-3"></a>

### 8.4.3 Dual-Stem Mixture Consistency, SI-SDR Scale Invariance, and Best-of-k Reranking

#### 1. SI-SDR Derivation and Nonzero Scale-Invariance Proof

Eq. (8-19) acts on the supplied vectors. `E08-14` centers each signal and normalizes each to unit norm. A centered reference energy below $10^{-12}$ raises an error. Zero estimate or projection gives $-\infty$. A residual power floor of $10^{-12}$ caps the normalized score at $120\ \mathrm{dB}$. For reference $[1,-1]$ and estimate $[2,0]$, the raw score is $0\ \mathrm{dB}$ and centering gives positive infinity. The floor alone after centering gives $10\log_{10}(2/10^{-12})=123.0103\ \mathrm{dB}$, or $120\ \mathrm{dB}$ with normalization.

**Scale-Invariant Signal-to-Distortion Ratio (SI-SDR)** compares energy aligned with a reference to energy in the orthogonal error. Project the estimate $\hat{\mathbf{s}}$ onto a nonzero reference $\mathbf{s}$ to obtain the target component $\mathbf{s}_{\mathrm{tgt}} = \alpha^*\mathbf{s}$ and residual $\mathbf{e}_{\mathrm{noise}}$. Multiply the base-ten logarithm of their energy ratio by $10$ to obtain SI-SDR in decibels.

$$\alpha^* = \arg\min_{\alpha} \|\hat{\mathbf{s}} - \alpha \mathbf{s}\|_2^2 = \frac{\langle \hat{\mathbf{s}}, \mathbf{s} \rangle}{\|\mathbf{s}\|_2^2}, \qquad \mathbf{e}_{\mathrm{noise}} = \hat{\mathbf{s}} - \alpha^* \mathbf{s}, \qquad \mathrm{SI\text{-}SDR}(\mathbf{s}, \hat{\mathbf{s}}) = 10\log_{10}\frac{\|\alpha^*\mathbf{s}\|_2^2}{\|\hat{\mathbf{s}} - \alpha^*\mathbf{s}\|_2^2} \tag{8-19}$$

**Any nonzero real gain preserves the score**. Set $\hat{\mathbf{s}}'=c\hat{\mathbf{s}}$ with $c\ne 0$. In Eq. (8-19) the projection coefficient and residual both scale by $c$. Both energies therefore scale by $c^2$, preserving the ratio wherever it was defined.

$$\begin{aligned}
\alpha' &= \frac{\langle c\hat{\mathbf{s}}, \mathbf{s} \rangle}{\|\mathbf{s}\|_2^2} = c\,\alpha^*, \qquad
\mathbf{e}_{\mathrm{noise}}' = c\hat{\mathbf{s}} - (c\alpha^*)\mathbf{s} = c\,\mathbf{e}_{\mathrm{noise}}, \\
\mathrm{SI\text{-}SDR}(\mathbf{s}, c\hat{\mathbf{s}}) &= 10\log_{10}\frac{\|c\alpha^*\mathbf{s}\|_2^2}{\|c\mathbf{e}_{\mathrm{noise}}\|_2^2} = 10\log_{10}\frac{c^2\|\alpha^*\mathbf{s}\|_2^2}{c^2\|\mathbf{e}_{\mathrm{noise}}\|_2^2} = \mathrm{SI\text{-}SDR}(\mathbf{s}, \hat{\mathbf{s}})
\end{aligned} \tag{8-20}$$

**Degenerate limit, bleed decomposition, and phase-shift collapse**: By projection orthogonality $\langle \mathbf{s}_{\mathrm{tgt}}, \mathbf{e}_{\mathrm{noise}} \rangle = 0$, orthogonal noise with $1/100$ of target power yields exact $20.00\ \mathrm{dB}$ at any nonzero gain; in `E08-14`, scaling by $3.7\times$ changes SI-SDR by exact $0.0\ \mathrm{dB}$.

For separation diagnostics, split $\mathbf{e}_{\mathrm{noise}} = \mathbf{e}_{\mathrm{interf}} + \mathbf{e}_{\mathrm{artif}}$ into interference projected onto $\mathbf{s}_{\mathrm{res}}$ plus orthogonal generative artifacts, and define residual bleed ratio $\mathrm{Bleed} = \langle\hat{\mathbf{s}}_{\mathrm{tgt}},\mathbf{s}_{\mathrm{res}}\rangle^2 / (\|\hat{\mathbf{s}}_{\mathrm{tgt}}\|_2^2\|\mathbf{s}_{\mathrm{res}}\|_2^2)$ (matching `0.36%` in the audition table below). This also proves why raw SI-SDR collapses under generative phase shifts: for $\mathbf{s}=\cos(\omega n)$ and shifted $\hat{\mathbf{s}}=\cos(\omega n+\phi)$, $\alpha^*=\cos\phi$ yields $\mathrm{SI\text{-}SDR}=10\log_{10}(\cot^2\phi)$—a barely audible **$1\ \mathrm{ms}$** shift on a $250\ \mathrm{Hz}$ tone ($\phi=\pi/2$) drives SI-SDR to **$-\infty\ \mathrm{dB}$**.

#### 2. Linear Mixture-Conservation Projection and Best-of-$k$ Reranking Bounds

For dual-stem estimates $(\hat{\mathbf{s}}_{\mathrm{tgt}}, \hat{\mathbf{s}}_{\mathrm{res}})$, define mixture consistency error $\mathbf{e}_{\mathrm{cons}} = \mathbf{x}_{\mathrm{mix}} - (\hat{\mathbf{s}}_{\mathrm{tgt}} + \hat{\mathbf{s}}_{\mathrm{res}})$ and relative conservation error $\epsilon_{\mathrm{cons}} = \|\mathbf{e}_{\mathrm{cons}}\|_2 / \|\mathbf{x}_{\mathrm{mix}}\|_2$.

When workflows require exact lossless mixture reconstruction (such as film-stem replacement), apply orthogonal least-squares conservation projection:

$$\tilde{\mathbf{s}}_{\mathrm{tgt}} = \hat{\mathbf{s}}_{\mathrm{tgt}} + \frac{1}{2}\mathbf{e}_{\mathrm{cons}}, \qquad \tilde{\mathbf{s}}_{\mathrm{res}} = \hat{\mathbf{s}}_{\mathrm{res}} + \frac{1}{2}\mathbf{e}_{\mathrm{cons}} \implies \tilde{\mathbf{s}}_{\mathrm{tgt}} + \tilde{\mathbf{s}}_{\mathrm{res}} \equiv \mathbf{x}_{\mathrm{mix}} \tag{8-21}$$

In `E08-14`, Eq. (8-21) reduces unconstrained $9.85\%$ conservation error to machine zero ($6.7\times 10^{-17}$) while preserving $+15.61\ \mathrm{dB}$ SI-SDRi. Note the **consistency-vs-bleed trade-off** of this 50/50 split: exact sum conservation is guaranteed, yet whenever $\hat{\mathbf{s}}_{\mathrm{res}}$ carries estimation error, half of that error leaks back into $\tilde{\mathbf{s}}_{\mathrm{tgt}}$.

Finally, examine **Best-of-$k$ reranking**: if true quality $Q_j$ and judge score $S_j = w_{\mathrm{clap}} s_{\mathrm{clap},j} + w_{\mathrm{saj}} s_{\mathrm{saj},j}$ across $k$ random ODE draws are jointly normal with correlation $\rho \in [0, 1]$, picking $j^* = \arg\max_j S_j$ yields expected true gain proportional to $\rho$ times the standard normal maximum order statistic:

$$\Delta Q_{\mathrm{Bo}k} = \mathbb{E}\!\left[Q_{j^*} - \bar{Q}\right] \approx \rho\,\sigma_Q\,\mathbb{E}\!\left[\max_{1 \le j \le k} Z_j\right] \tag{8-22}$$

In `E08-16`, well-calibrated CLAP + SAJ grows real separation gain monotonically across $k = 1 \to 2 \to 4 \to 8$ ($0.0 \to +1.46 \to +2.06 \to +2.90\ \mathrm{dB}$) with clear logarithmic diminishing returns; once an out-of-domain judge loses correlation ($\rho \approx 0$), gain collapses to noise ($+0.29\ \mathrm{dB}$) while burning $8\times$ compute.

![Figure 44: Meta SAM Audio empirical 6-domain SAJ / Human OVR scores and test-time Best-of-k diminishing returns](../figures_en/fig44_ch08_sam_audio_stem_snr.png)

Read **Figure 44** in three steps to connect the original paper's empirical perceptual scores, the `Best-of-8` (`256 NFE`) default, and the 4-track audition table right below:

1. **Left panel (a) — empirical 6-domain text-prompted separation scores (`arXiv:2512.18099` Table 10, 1–5 Likert scale)**: Because generative separation subtly adjusts phase and amplitude—decoupling sample-level `SI-SDR` from human perception—the paper evaluates across six tasks (General SFX, Speech, Target Speaker, Music, Instrument-wild, Instrument-pro) using reference-free **SAJ Overall** (green bars) and blind **Human OVR** (hatched blue bars). Single-stem flow-matching **FlowSep** averages `SAJ 2.27 / OVR 2.42`, discriminative T-F masking **AudioSep** averages `SAJ 2.67 / OVR 2.85`, while dual-stem $[\mathbf{z}_{\mathrm{tgt}} \Vert \mathbf{z}_{\mathrm{res}}]$ **SAM Audio** leaps to **`SAJ 4.52 / OVR 4.09`**.
2. **Right panel (b) — pinpoint the `Best-of-8` (`256 NFE`) cost-efficiency knee (mechanistic simulation)**: Scaling CFG-free 16-step Midpoint ODE draws (`32 NFE` per candidate) across $k = 1 \to 2 \to 4 \to 8 \to 16$ exhibits Eq. (8-22)'s logarithmic diminishing returns—moving from $k=1$ to **`k = 8`** (`256 NFE`) gains **`+2.54`** simulated quality units (mirroring `E08-16`'s `+2.90` sub-linear curve), whereas doubling compute again to $k = 16$ (`512 NFE`) adds only **`+0.62`**, explaining SAM Audio's default `k = 8`.
3. **Verify by ear on the four tracks below**: Audition the clean chord target and crisp snare residual, hear how linear mixing masks sustained tails (`+3.47 dB`), then play the blind dual-stem separation (`SI-SDRi +12.33 dB`, `0.36%` bleed, `0.0` conservation error).

> **Audition Comparison (4 Tracks, Shared Export Gain `0.7879`; lower volume first, no autoplay)**: Synthesized by [`generate_ch08_audio.py`](../codes/chapters/ch08/examples/generate_ch08_audio.py) at $16\ \mathrm{kHz}$ showing harmonic chords + percussion residual = linear mix and blind dual-stem conserving separation (zero ground-truth leakage):
>
> | Audio Clip | Shared Gain | RMS / Peak (dBFS) | `SI-SDR` vs. Target | Listening & Separation Audit |
> |---|---|---|---|---|
> | [`ch08_chord_target.wav`](../codes/chapters/ch08/audio/ch08_chord_target.wav) | `0.7879` | $-16.97$ / $-7.75$ | Reference anchor | Clean 4-bar sustained C–F–G–C harmonic chord progression (target stem) |
> | [`ch08_percussion_residual.wav`](../codes/chapters/ch08/audio/ch08_percussion_residual.wav) | `0.7879` | $-20.45$ / $-5.03$ | Interferer stem | 16-beat crisp broadband snare & shaker transients (residual stem) |
> | [`ch08_mixture_sum.wav`](../codes/chapters/ch08/audio/ch08_mixture_sum.wav) | `0.7879` | $-15.36$ / $-1.11$ | $+3.472\ \mathrm{dB}$ | Exact linear waveform sum; dense percussion masks sustained chord tails |
> | [`ch08_sam_separated_target.wav`](../codes/chapters/ch08/audio/ch08_sam_separated_target.wav) | `0.7879` | $-18.32$ / $-7.87$ | **$+15.807\ \mathrm{dB}$** | Blind dual-stem Wiener separation: **SI-SDRi $+12.334\ \mathrm{dB}$** (from unrounded values), residual bleed $0.36\%$, `0.0` conservation error |

> **Cross-Chapter Architectural Bridge: Prompted Separation (§8.4) ↔ Generative Speech Enhancement & Source Separation ([Chapter 15 §15.2](15_spatial-array-enhancement-bridge.md#sec-15-2))**
>
> - **Task & Prompting Boundary**: Here, **SAM Audio** (gated SAM License `L13`), **AudioSep**, and **CLAPSep** perform **open-vocabulary universal separation** across speech, instruments, and ambient sound via text, visual masks, or spans for offline post-production. By contrast, [Chapter 15 §15.2](15_spatial-array-enhancement-bridge.md#sec-15-2) governs **speech-centric enhancement, blind separation, and universal restoration** under tight ASR-fidelity and latency budgets—spanning discriminative `MossFormer2` (`24.1 dB` SI-SDRi on WSJ0-2mix), Observation Adding (OA), and generative `AnyEnhance`, `LLaSE-G1`, `Miipher-2`, and URGENT 2026 #1 `UniPASE`.
> - **Separate quality from relevance**. A clean telephone ring can miss a doorbell prompt. A [language-queried separation study](https://arxiv.org/html/2612.22063v1) rated these dimensions separately on 30 items from each of four domains. Table 4 shows that metric correlations with listener judgments vary by domain and method. Retain waveform comparisons where references exist and check phase errors. Reference-free **SAJ** and **Meta Audiobox-Aesthetics** (`arXiv:2502.05139`) can help screen outputs before blind listening. See [`Matrix 7`, Sub-table C](../reports/snapshots/2026-12.json).

<a name="sec-8-4-4"></a>

### 8.4.4 Failure Boundary

> **Failure Boundary**: Generative dual-stem separation combining a CFG-free 16-step Midpoint ODE and $k=8$ reranking (Meta SAM Audio, gated SAM License `L13`) consumes $8 \times 32 = 256$ DiT passes—an **offline studio post-production architecture**, unsuitable for $<50\ \mathrm{ms}$ live call denoising (covered in [Chapter 15 §15.2](15_spatial-array-enhancement-bridge.md#sec-15-2)). Furthermore, when reference-free judges (CLAP / SAJ) lose calibration on niche instruments or dense reverb ($\rho \to 0$), scaling $k$ wastes compute and amplifies biased picks.

---

<a name="sec-8-5"></a>

## 8.5 Failure Boundaries and 16 Exercises (E08-01 to E08-16)

<a name="sec-8-5-1"></a>

### 8.5.1 Master Table of Core Mechanism Failure Boundaries

Review this quick-reference ledger of falsifiable failure boundaries across Chapter 8's four generative and separation pillars:

| Mechanism Module | Operating Premise | Falsifiable One-Sentence Failure Boundary | Engineering Remedy / Alternative |
|---|---|---|---|
| **OT-CFM + AdaLN-Zero + Dual-CFG** | $10\text{–}25$ step NAR full-band SFX & music generation | Single-CFG $w_{\mathrm{cfg}} > 7$ or combined Dual-CFG budget $w_1+w_2$ overflow (e.g. $>9$ in Fig. 40) clips VAE latents; $>3$ overlapping events risk omissions or swaps | Lock single-CFG in $[2.5, 5.0]$ and Dual-CFG in $w_1+w_2\le 9$; add ThinkSound CoT or timestamps, and audit `L17/L19` licenses |
| **Open-Loop AR Full-Song LM** | Short-to-medium clips needing sharp lyric articulation | Without periodic anchors, timing drift diverges via Eq. (8-11), causing tempo wander and tonal drift past 3 minutes | Switch to symbolic-planned MoT or hybrid LM+DiT (YuE2 / ACE-Step 1.5 / DiffRhythm 2 / StepAudio 3 Music); watch `L20` SongBloom relicense |
| **Low-Rate Music MLLMs & V2A/JAVG** | Moderate-tempo music QA & clean single-shot AV sync | At $160$ BPM, eight aligned 32nd-note onsets share five slots on the $12.5\ \mathrm{Hz}$ grid; anti-physics prompts yield to visual priors | Pair symbolic scores or higher-rate front-ends; combine 25 FPS Synchformer + REPA + Scaled RoPE + Audio Sink, and audit `L10/L18` |
| **Generative Dual-Stem Separation (SAM Audio)** | Offline studio multimodal separation & editing | $k=8$ with a CFG-free 16-step Midpoint solver costs 256 NFE (non-streaming); generative phase shifts invalidate raw SI-SDR and uncalibrated judges ($\rho\approx 0$) collapse reranking | Use [Chapter 15 §15.2](15_spatial-array-enhancement-bridge.md#sec-15-2) causal/generative SE for live calls; add Eq. (8-21) hard conservation & SAJ panels |

<a name="sec-8-5-2"></a>

### 8.5.2 16 Zero-GPU Exercises (E08-01 to E08-16)

All 16 exercises run deterministically in pure NumPy without a GPU via [`chapter08_experiments.py`](../codes/chapters/ch08/chapter08_experiments.py), backed by [`flow_matching_dit.py`](../codes/chapters/ch08/core/flow_matching_dit.py), [`av_sync_sam_audio.py`](../codes/chapters/ch08/core/av_sync_sam_audio.py), and the 6-clip audio generator [`generate_ch08_audio.py`](../codes/chapters/ch08/examples/generate_ch08_audio.py). Run from the repository root to verify all 16 results in under $0.1\ \mathrm{s}$:

```bash
.venv/bin/python -m codes.chapters.ch08.chapter08_experiments --lang en
.venv/bin/python -m codes.chapters.ch08.examples.generate_ch08_audio --check
```

All 16 exercises keep stable IDs (preserving cross-chapter anchors) and follow a **four-tier progressive roadmap**. Start with the 5-minute pencil-and-paper warm-ups, then step through core derivations, zero-GPU labs, and frontier audio-visual separation challenges:

| Progressive Tier | Recommended IDs | Format & Effort | Core Learning Goals & Linked Sections |
|---|---|---|---|
| **Tier 1: Warm-Up & Intuition** | `E08-02`, `E08-05`, `E08-09`, `E08-12`, `E08-15` | `[Warm-up · 5 min Pencil]` | Low-SNR $v$-prediction & Dual-CFG (§8.1), note frame collapse (§8.2), closed-form FAD/CLAP (Metric Box #3 / Appendix C §22.3), SAM Audio 464d puzzle (§8.4) |
| **Tier 2: Core Derivations** | `E08-04`, `E08-08`, `E08-10`, `E08-13` | `[Core · Derivation]` | Timing conditioning (§8.1), song budgets & beat drift (§8.2), ITU-R AV cross-correlation (§8.3), DAC-VAE & 32 NFE (§8.4) |
| **Tier 3: Zero-GPU Lab Exploration** | `E08-01`, `E08-03`, `E08-06`, `E08-07` | `[Lab · Zero-GPU]` | AdaLN-Zero identity Jacobian, OT-CFM curvature & Midpoint ODE, masked ODE repainting, REPA spherical gradients (§8.1) |
| **Tier 4 ★: Frontier AV & Separation** | `E08-11`, `E08-14`, `E08-16` | `[Challenge ★ · Lab]` | Cross-rate Scaled RoPE & Audio Sink (§8.3), SI-SDR invariance & conservation projection, Best-of-$k$ reranking (§8.4) |

<a id="e08-01"></a>

#### E08-01 `[Lab · Zero-GPU]`: DiT AdaLN-Zero Identity Initialization and Non-Zero Modulation

Verify Eq. (8-1)–(8-2)'s AdaLN-Zero "identity valve" by combining a paper check with the zero-GPU script:

1. **Pencil warm-up**: Given $\mathbf{h} = (1.0, 3.0)^\top$ with affine-free LayerNorm $\bar{\mathbf{h}} = (-1.0, 1.0)^\top$, prove why setting $\mathbf{W}_{\mathrm{mod}} = \mathbf{0}$ and $\mathbf{b}_{\mathrm{mod}} = \mathbf{0}$ forces $\mathbf{Z} = \mathbf{X}$ and exact Jacobian $\partial\mathbf{Z}/\partial\mathbf{X} = \mathbf{I}$ for any $\mathbf{X}$.
2. **Zero-GPU verification**: Run `chapter08_experiments.py` on a $4\times 8$ Gaussian latent $\mathbf{X}$ (seed `801`) and 16-dim sinusoidal embedding at $\tau = 0.35$. Verify zero-init output error, $2\times 4$ slice finite-difference Jacobian deviation from $\mathbf{I}_8$, and conditional displacement $\|\mathbf{Z} - \mathbf{X}\|_2$ plus $\|\boldsymbol{\alpha}_1\|_2$ under random weights ($\sigma = 0.25$).

<details>
<summary>💡 Hint</summary>

Zeroing Eq. (8-1) forces all six modulation vectors $(\boldsymbol{\gamma}_1,\boldsymbol{\beta}_1,\boldsymbol{\alpha}_1,\boldsymbol{\gamma}_2,\boldsymbol{\beta}_2,\boldsymbol{\alpha}_2)$ to zero; multiplying both residual branches by $\boldsymbol{\alpha}_1 = \boldsymbol{\alpha}_2 = \mathbf{0}$ shuts both branch valves completely regardless of what attention or FFN outputs.

</details>

<details>
<summary>🔑 Key Step</summary>

Setting $\mathbf{W}_{\mathrm{mod}} = \mathbf{0}$ and $\mathbf{b}_{\mathrm{mod}} = \mathbf{0}$ zeroes all six vectors in Eq. (8-1). Substituting into Eq. (8-2) yields $\mathbf{Y} = \mathbf{X} + \mathbf{0}\odot\mathrm{Attn}(\mathbf{H}_1) = \mathbf{X}$ and $\mathbf{Z} = \mathbf{Y} + \mathbf{0}\odot\mathrm{FFN}(\mathbf{H}_2) = \mathbf{X}$, so $\partial\mathbf{Z}/\partial\mathbf{X} = \mathbf{I}$ identically.

</details>

<details>
<summary>✅ Final Answer</summary>

Running `.venv/bin/python -m codes.chapters.ch08.chapter08_experiments --lang en` for `E08-01` confirms:

- Zero-init max output error is exact **`0.0`**, with central finite-difference $8\times 8$ Jacobian deviation from $\mathbf{I}_8$ at just **$1.4\times 10^{-10}$**;
- Switching to random $\sigma = 0.25$ modulation weights opens the gate to $\|\boldsymbol{\alpha}_1\|_2 = \mathbf{0.410798}$ and displaces latents by $\|\mathbf{Z} - \mathbf{X}\|_2 = \mathbf{1.791313}$.

- **Common pitfall**: Zero-initializing $(\boldsymbol{\gamma}, \boldsymbol{\beta})$ while forgetting to zero the residual gates $(\boldsymbol{\alpha}_1, \boldsymbol{\alpha}_2)$, letting random attention outputs inject variance directly into deep residual streams at step 0.
- **Parameter exploration**: Change `w_zero` in `ch08/chapter08_experiments.py` (`_run_e08_01`) to unit-variance random weights across 24 stacked blocks to watch activation variance explode across depth.

</details>

<a id="e08-02"></a>

#### E08-02 `[Warm-up · Pencil & Paper]`: Closed-Form $v$-Prediction Inversion and Low-SNR Stability

Under the cosine variance-preserving schedule $\alpha_\tau = \sin(\frac{\pi}{2}\tau)$, $\sigma_\tau = \cos(\frac{\pi}{2}\tau)$, take $\mathbf{z}_1 = (1.2, -0.8, 0.5, -1.5)^\top$ and $\boldsymbol{\epsilon} = (-0.4, 0.9, -1.1, 0.7)^\top$.

1. Hand-calculate $\alpha_\tau$, $\sigma_\tau$, and $\mathrm{SNR}(\tau) = 10\log_{10}(\alpha_\tau^2 / \sigma_\tau^2)$ at $\tau \in \{0.05, 0.50, 0.95\}$.
2. Using Eqs. (8-3)–(8-4), compare the prediction-error amplification factor of $\epsilon$-prediction vs. $v$-prediction when recovering $\hat{\mathbf{z}}_1$ at low-SNR $\tau = 0.05$.

<details>
<summary>💡 Hint</summary>

At $\tau = 0.05$, the angle is $\frac{\pi}{2}\times 0.05 = 0.07854\ \mathrm{rad}$, giving $\sin\theta \approx 0.0785$ and $\cos\theta \approx 0.9969$. Inverting $\epsilon$-prediction divides by tiny $\alpha_\tau$, whereas $v$-prediction multiplies only by bounded $\sigma_\tau \le 1$.

</details>

<details>
<summary>🔑 Key Step</summary>

- $\tau = 0.05$: $\alpha_{0.05} = \sin(0.025\pi) \approx 0.07846$, $\sigma_{0.05} \approx 0.99692$, $\mathrm{SNR} = 10\log_{10}(0.07846^2 / 0.99692^2) \approx \mathbf{-22.08\ \mathrm{dB}}$;
- $\tau = 0.50$: $\alpha_{0.50} = \sigma_{0.50} = \sqrt{2}/2$, $\mathrm{SNR} = \mathbf{0.0\ \mathrm{dB}}$;
- $\tau = 0.95$: by symmetry $\alpha_{0.95} = \sigma_{0.05}$, giving $\mathrm{SNR} \approx \mathbf{+22.08\ \mathrm{dB}}$.

</details>

<details>
<summary>✅ Final Answer</summary>

Eq. (8-4) ($\hat{\mathbf{z}}_1 = \alpha_\tau\mathbf{z}_\tau - \sigma_\tau\mathbf{v}_\tau$) reconstructs $\mathbf{z}_1$ to floating-point machine zero (**$2.22\times 10^{-16}$** in `E08-02`). Holding $\mathbf{z}_\tau$ fixed gives $\delta\hat{\mathbf{z}}_1=-(\sigma_\tau/\alpha_\tau)\delta\hat{\boldsymbol{\epsilon}}$ and $\delta\hat{\mathbf{z}}_1=-\sigma_\tau\delta\hat{\mathbf{v}}$. At $\tau=0.05$ the gains are $12.7062$ and $0.9969$. Their ratio $1/\alpha_\tau\approx12.7455$ also describes perturbations to the entire numerator. At $\tau=0.5$ the noise gain is $1$.

- **Common pitfall**: Writing $\mathrm{SNR}(\tau) = 10\log_{10}(\alpha_\tau / \sigma_\tau)$ without squaring amplitudes, under-reporting dB values by half (`-11.04 dB` instead of `-22.08 dB`).
- **Engineering takeaway**. Velocity inversion stays finite at zero SNR. Training stability also depends on the optimizer and network.

</details>

<a id="e08-03"></a>

#### E08-03 `[Lab · Zero-GPU]`: OT-CFM Straight Flow vs. Curved VP Curvature and ODE Error

Given 4D endpoints $\mathbf{z}_0 = (1.0, 0.0, -0.8, 0.6)^\top$ and $\mathbf{z}_1 = (-0.5, 1.2, 0.9, -0.4)^\top$, compare Eq. (8-5)'s straight OT-CFM path against the curved trigonometric VP arc $\mathbf{z}_*(\tau) = \cos(\frac{\pi}{2}\tau)\mathbf{z}_0 + \sin(\frac{\pi}{2}\tau)\mathbf{z}_1$. For numerical integration use $\mathbf{v}(\mathbf{z},\tau)=\dot{\mathbf{z}}_*(\tau)+0.35(\mathbf{z}-\mathbf{z}_*(\tau))$. The feedback vanishes on the exact path but amplifies deviations from it.

1. Explain by hand from Eq. (8-6) why this constant-velocity interpolation has $\rho_{\mathrm{len}} \equiv 1$, $S_{\mathrm{curv}} \equiv 0$, and zero 1-step Euler error.
2. Run the script to compare tortuosity, curvature, and Euler vs. 2nd-order Midpoint (RK2) endpoint $L_2$ errors at $1, 4$, and $16$ steps.

<details>
<summary>💡 Hint</summary>

Along $\mathbf{z}_\tau = (1-\tau)\mathbf{z}_0 + \tau\mathbf{z}_1$, velocity $\dot{\mathbf{z}}_\tau = \mathbf{z}_1 - \mathbf{z}_0$ never bends with $\tau$, so path length equals chord length and a single Euler jump $\mathbf{z}_0 + 1\cdot(\mathbf{z}_1 - \mathbf{z}_0) = \mathbf{z}_1$ lands right on target.

</details>

<details>
<summary>🔑 Key Step</summary>

With constant velocity $\dot{\mathbf{z}}_\tau \equiv \mathbf{z}_1 - \mathbf{z}_0$, Eq. (8-6) yields $\rho_{\mathrm{len}} = \|\mathbf{z}_1 - \mathbf{z}_0\|_2 / \|\mathbf{z}_1 - \mathbf{z}_0\|_2 = \mathbf{1}$ and $S_{\mathrm{curv}} = \int_0^1 0\,\mathrm{d}\tau = \mathbf{0}$, so 1-step Euler achieves exact $0.0$ error.

</details>

<details>
<summary>✅ Final Answer</summary>

**Step 2 · Zero-GPU Solver Comparison** (verified via `E08-03`): The curved VP arc reaches tortuosity **`1.026693`** and curvature **`0.462397`**, giving:

| ODE Solver & Steps | Curved VP Endpoint $L_2$ Error | Convergence Behavior |
|---|---|---|
| 4-step Euler (1st order) | $0.289519$ | Large tangent drift off the arc (echoes Figure 41(a)) |
| 4-step Midpoint (2nd order) | $0.020367$ | **`14.2×`** smaller error than 4-step Euler |
| 16-step Midpoint (2nd order) | $0.001392$ | $4\times$ more steps cut error **`14.6×`** ($\approx O(h^2)$) |

- **Change one parameter**. Removing feedback preserves the exact path but changes the four-step errors to `0.254954` for Euler and `0.017771` for midpoint. To compare solvers, specify how the field acts off the path as well as the exact trajectory.
- **Common pitfall**: Assuming 4-step Midpoint costs the same compute as 4-step Euler—Midpoint probes the midpoint slope on every step, spending `2×` network evaluations (4 Midpoint steps = 8 NFE), yet still wins decisively in accuracy.

</details>

<a id="e08-04"></a>

#### E08-04 `[Core · Derivation]`: Stable Audio Timing-Conditioning Position Disambiguation

Using a $32$-dim Stable Audio Fourier timing encoder (maximum reference duration $512\ \mathrm{s}$), encode four identical $10\ \mathrm{s}$ windows: song intro $(0, 180)$, chorus $(60, 180)$, outro $(170, 180)$, and standalone short SFX $(0, 10)$.

1. Hand-calculate normalized start progress $t_{\mathrm{start}}/t_{\mathrm{total}}$ and end progress $(t_{\mathrm{start}}+10)/t_{\mathrm{total}}$ for all four windows.
2. Run the script to check pairwise embedding cosines and explain why the model never mistakes a 10 s song intro for an abruptly ending short SFX.

<details>
<summary>💡 Hint</summary>

Both intro `(0, 180)` and standalone SFX `(0, 10)` start at `0 s`, yet the intro finishes at only `5.6%` of the track whereas the standalone SFX reaches `100%` completion at second 10—signaling immediately whether to resolve the ending.

</details>

<details>
<summary>🔑 Key Step</summary>

- Song intro $(0, 180)$: start $0$, end $10/180 \approx \mathbf{0.0556}$;
- Song chorus $(60, 180)$: start $60/180 = 0.3333$, end $70/180 \approx \mathbf{0.3889}$;
- Song outro $(170, 180)$: start $170/180 \approx 0.9444$, end $180/180 = \mathbf{1.0000}$;
- Standalone short SFX $(0, 10)$: start $0$, end $10/10 = \mathbf{1.0000}$.

</details>

<details>
<summary>✅ Final Answer</summary>

**Step 2 · Zero-GPU Cosine Separation** (verified via `E08-04`): Embedding cosines separate structural roles cleanly despite identical $10\ \mathrm{s}$ lengths—intro vs. outro is **`0.3009`**, intro vs. standalone SFX is **`0.4950`**, and chorus vs. outro drops to **`0.0614`**.

- **Common pitfall**: Passing `seconds_total = 180 s` at inference when generating a 30 s standalone SFX, tricking the DiT into generating an unresolved intro pad that cuts off mid-air.
- **Engineering takeaway**: Explicitly injecting start and total duration coordinates frees fixed-window DiTs from random-crop mid-phrase cutoffs.

</details>

<a id="e08-05"></a>

#### E08-05 `[Warm-up · Pencil & Paper]`: Dual-CFG Velocity Decomposition, Telescoping, and the Clipping Cliff

Take 4D velocity vectors $\mathbf{v}(\varnothing, \varnothing) = (0.2, -0.1, 0.15, 0.05)^\top$, $\mathbf{v}(\mathbf{c}_1, \varnothing) = (0.8, 0.3, 0.15, -0.05)^\top$, and $\mathbf{v}(\mathbf{c}_1, \mathbf{c}_2) = (0.9, 0.4, 0.85, 0.55)^\top$.

1. Hand-calculate both conditional increments $\Delta\mathbf{v}_1$ and $\Delta\mathbf{v}_2$, prove Eq. (8-7) telescopes to single CFG at $w_1 = w_2 = 4.0$ and recovers $\mathbf{v}(\mathbf{c}_1, \mathbf{c}_2)$ at $w_1 = w_2 = 1.0$, and give the per-step NFE ratio over single CFG.
2. Fixing $w_1 = 3.0$ and clip radius $R_{\mathrm{clip}} = 3.5$, compute clipping overflow $\max(0, \|\tilde{\mathbf{v}}\|_2 - 3.5)$ across $w_2 \in \{1.0, 3.0, 6.0, 10.0\}$.

<details>
<summary>💡 Hint</summary>

Once you compute $\Delta\mathbf{v}_1 = \mathbf{v}(\mathbf{c}_1,\varnothing) - \mathbf{v}(\varnothing,\varnothing)$ and $\Delta\mathbf{v}_2 = \mathbf{v}(\mathbf{c}_1,\mathbf{c}_2) - \mathbf{v}(\mathbf{c}_1,\varnothing)$, notice $\Delta\mathbf{v}_1$ drives the first two coordinates while $\Delta\mathbf{v}_2$ drives the last two—compute $\|\tilde{\mathbf{v}}\|_2$ and subtract `3.5`.

</details>

<details>
<summary>🔑 Key Step</summary>

$\Delta\mathbf{v}_1 = (0.6, 0.4, 0.0, -0.1)^\top$ and $\Delta\mathbf{v}_2 = (0.1, 0.1, 0.7, 0.6)^\top$. Setting $w_1 = w_2 = w_{\mathrm{cfg}}$ cancels the intermediate $\mathbf{v}(\mathbf{c}_1,\varnothing)$ terms identically (script error $4.44\times 10^{-16}$), collapsing to single CFG; setting $w_{\mathrm{cfg}} = 1$ recovers $\mathbf{v}(\mathbf{c}_1,\mathbf{c}_2)$. Evaluating 3 branches instead of 2 multiplies per-step compute by **$3/2 = 1.5\times$**.

</details>

<details>
<summary>✅ Final Answer</summary>

With $w_1 = 3.0$, base $\mathbf{v}_0 + 3\Delta\mathbf{v}_1 = (2.0, 1.1, 0.15, -0.25)^\top$:

| Second-Modality Scale $w_2$ | Combined Velocity $\tilde{\mathbf{v}}$ | Norm $\|\tilde{\mathbf{v}}\|_2$ | Clipping Overflow past `3.5` |
|---|---|---|---|
| $1.0$ | $(2.1, 1.2, 0.85, 0.35)^\top$ | $2.5875$ | **`0.000000`** |
| $3.0$ | $(2.3, 1.4, 2.25, 1.55)^\top$ | $3.8360$ | **`0.336014`** |
| $6.0$ | $(2.6, 1.7, 4.35, 3.35)^\top$ | $6.3083$ | **`2.808328`** |
| $10.0$ | $(3.0, 2.1, 7.15, 5.75)^\top$ | $9.8790$ | **`6.379018`** |

- **Common pitfall**: Imagining Dual-CFG runs inside one DiT cross-attention block—as Figure 113 Stage ③ shows, it linearly combines three full-network velocity evaluations outside the DiT.
- **Engineering takeaway**: Pushing guidance weights to `6–10` breaches VAE latent bounds; keep $w_1 + w_2$ inside Figure 40(a)'s safe headroom line.

</details>

<a id="e08-06"></a>

#### E08-06 `[Lab · Zero-GPU]`: Masked-ODE Audio Inpainting (DAW Repainting)

In `chapter08_experiments.py`, a smooth $32$-frame, $6$-channel sinusoidal latent $\mathbf{z}_{\mathrm{known}}$ has its central $12$ frames $[10, 22)$ masked and repainted from noise (seed `806`) via 16-step Midpoint masked-ODE clamping preserved frames to Eq. (8-8), using the boundary-interpolated linear-relaxation velocity $v(z,\tau)=h-z$ (where $h$ linearly interpolates visible frames 9 and 22).

1. Explain from §8.1.3 why preserved frames must be clamped to $(1-\tau)\mathbf{z}_0 + \tau\mathbf{z}_{\mathrm{known}}$ rather than pasting clean $\mathbf{z}_{\mathrm{known}}$ directly.
2. Compare preservation, integration and recovery errors and the jump between frames 9 and 10.

<details>
<summary>💡 Hint</summary>

At flow time $\tau$, the DiT expects the entire input sequence to sit at one uniform SNR level; clamping known frames onto the same-$\tau$ linear bridge prevents an SNR cliff while returning exactly to $\mathbf{z}_{\mathrm{known}}$ at $\tau = 1$.

</details>

<details>
<summary>🔑 Key Step</summary>

Use a known endpoint to check clamping. For recovery, erase the masked frames and linearly interpolate $h$ between frames 9 and 22. Solving $dz/d\tau=h-z$ gives $d[e^\tau(z-h)]/d\tau=0$, hence $z(1)=h+(z_0-h)/e$. For $h=1,z_0=0$, Euler gives $1$ in one step and $0.75$ in two.

</details>

<details>
<summary>✅ Final Answer</summary>

**Step 2 · Error comparison**. In `E08-06` all 20 preserved frames are exact. Inside the mask, 16 midpoint steps give RMSE $0.000303$ against the analytic solution and $0.694878$ against hidden truth. The seam jump $\|\mathbf{z}[10]-\mathbf{z}[9]\|_2$ drops from $1.5171$ with a zero cut to $1.4831$. This measures only latent displacement.

- **Common pitfall**: A velocity field with access to hidden ground truth cannot establish recovery from missing data.
- **Parameter exploration**. Two Euler steps raise integration RMSE to $0.142189$ but reduce recovery RMSE to $0.584875$. How might discretization partly offset model bias?

</details>

<a id="e08-07"></a>

#### E08-07 `[Lab · Zero-GPU]`: REPA Intermediate Alignment Loss and Analytic Gradient Check

In `chapter08_experiments.py`, $24\times 10$ intermediate DiT states align to $24\times 8$ frozen SSL teacher targets via linear projector $\mathbf{W}_{\mathrm{proj}} \in \mathbb{R}^{8\times 10}$ (seed `807`) under Eq. (8-9) negative-cosine loss.

1. By analogy with Chapter 7 Eq. (7-5), show why Eq. (8-9)'s gradient with respect to projected feature $\mathbf{p}_t = h_\phi(\mathbf{h}_t^{(l)})$ is strictly orthogonal to $\hat{\mathbf{p}}_t$.
2. Run the script to check entry `(2, 5)` analytic vs. finite-difference gradient ($\epsilon = 10^{-6}$) and mean cosine alignment before and after $60$ gradient steps (step size `0.5`).

<details>
<summary>💡 Hint</summary>

Negative cosine loss depends only on the angle between $\mathbf{p}_t$ and $\mathbf{y}_t^*$ (never $\|\mathbf{p}_t\|_2$), so differentiating yields the tangent projection $-\left(\hat{\mathbf{y}}_t^* - \cos_t\,\hat{\mathbf{p}}_t\right)/(T\|\mathbf{p}_t\|_2)$.

</details>

<details>
<summary>🔑 Key Step</summary>

With $\hat{\mathbf{p}}_t = \mathbf{p}_t/\|\mathbf{p}_t\|_2$ and $\cos_t = \hat{\mathbf{p}}_t^\top\hat{\mathbf{y}}_t^*$, differentiating $-\cos_t$ gives $-\frac{1}{\|\mathbf{p}_t\|_2}(\hat{\mathbf{y}}_t^* - \cos_t\,\hat{\mathbf{p}}_t)$. Its dot product with $\hat{\mathbf{p}}_t$ equals $-\frac{1}{\|\mathbf{p}_t\|_2}(\cos_t - \cos_t) = 0$, rotating direction toward the teacher without stretching norm.

</details>

<details>
<summary>✅ Final Answer</summary>

**Step 2 · Zero-GPU check**. In `E08-07`, the finite difference error at `(2, 5)` is about $1.14\times10^{-11}$. With seed 807 and learning rate 0.5, 24-frame mean cosine rises from 0.041993 to 0.584331 over 60 updates. The trace shows 16 decreases, the largest from 0.582974 at step 53 to 0.556709 at step 54; these arise because the $1/\|\mathbf{p}_t\|_2$ factor in the spherical cosine gradient amplifies local curvature as projected norms vary, causing fixed-step `lr = 0.5` overshoot.

- **Common pitfall**: Attaching REPA to the very last DiT layer rather than an early/middle block—the final block must predict raw acoustic velocity, so forcing semantic teacher alignment there blurs high-frequency waveform detail (Figure 113 Stage ③ and Figure 41(b)).
- **Engineering takeaway**: Injecting frozen MERT/ATST semantics into intermediate layers produces the convergence-acceleration trend sketched in Figure 41(b)'s schematic (that figure is a pedagogical illustration, not a measurement).

</details>

<a id="e08-08"></a>

#### E08-08 `[Core · Derivation]`: Four-Minute Song Budgets and 96-Bar Beat-Drift Simulation

Consider a $D = 240\ \mathrm{s}$ (4-minute), $120\ \mathrm{BPM}$ song in $4/4$ time:

1. Using Eq. (8-10), hand-calculate full-song sequence sizes for MusicGen ($50\ \mathrm{Hz}$, $4$ codebooks), Stable Audio 2 ($21.5\ \mathrm{Hz}$), HeartCodec ($12.5\ \mathrm{Hz}$), and DiffRhythm 2 ($5\ \mathrm{Hz}$).
2. Using Eq. (8-11), hand-calculate theoretical bar-96 (96 bars $= 192\ \mathrm{s}$ core section) RMS drift for open-loop AR ($\mu_{\mathrm{bias}} = 2.5\ \mathrm{ms}$, $\sigma_{\mathrm{jit}} = 14.0\ \mathrm{ms}$), then compare against the script's 64-trial Monte Carlo results for 8-bar anchors and hybrid LM+DiT ($\sigma_{\mathrm{hyb}} = 12.0\ \mathrm{ms}$).

<details>
<summary>💡 Hint</summary>

Multiply `240 s` by each frame rate (and by `4` codebooks for MusicGen). In Part 2, systematic bias grows **quadratically** ($b^2\mu_{\mathrm{bias}}^2$) inside MSE while random variance grows only linearly ($b\sigma_{\mathrm{jit}}^2$)—by bar 96, tiny `2.5 ms` bias accounts for over three-quarters of total squared error!

</details>

<details>
<summary>🔑 Key Step</summary>

- MusicGen: $240 \times 50 \times 4 = \mathbf{48{,}000}$ codes;
- Stable Audio 2: $240 \times 21.5 = \mathbf{5{,}160}$ frames;
- HeartCodec: $240 \times 12.5 = \mathbf{3{,}000}$ frames;
- DiffRhythm 2: $240 \times 5.0 = \mathbf{1{,}200}$ frames (**`40×`** reduction vs. MusicGen).

</details>

<details>
<summary>✅ Final Answer</summary>

**Step 2 · Bar-96 Drift Theory vs. Simulation** (verified via `E08-08`): Eq. (8-11) predicts:

$$
\mathrm{RMS}_{\mathrm{AR}}(96) = \sqrt{(96 \times 2.5)^2 + 96 \times 14.0^2} = \sqrt{57{,}600 + 18{,}816} = \sqrt{76{,}416} \approx \mathbf{276.43\ \mathrm{ms}}.
$$

Across 64 Monte Carlo trials, open-loop AR drifts **`262.61 ms`** (exceeding one half-beat = `250 ms` at 120 BPM), 8-bar periodic anchors cut drift to **`24.78 ms`**, and global-grid hybrid LM+DiT stays locked at **`12.33 ms`** (over `21×` tighter, echoing Figure 42).

- **Common pitfall**: Adding linearly as $96\times(2.5 + 14.0)$ or forgetting to square $b\mu_{\mathrm{bias}}$—bias sums linearly while independent jitter adds in variance ($\sqrt{b}$ standard deviation).
- **Engineering takeaway**: Combining a global temporal blueprint with a low-rate flow-matching DiT solves both the 40× sequence-length bottleneck and long-song structural drift (echoing Figure 42).

</details>

<a id="e08-09"></a>

#### E08-09 `[Warm-up · Pencil & Paper]`: Symbolic Pitch Exactness vs. 12.5 Hz Fast-Note Collision Collapse

Consider a fast $160\ \mathrm{BPM}$ passage containing $8$ consecutive thirty-second notes.

1. Hand-calculate quarter-note, sixteenth-note, and thirty-second-note inter-onset intervals (IOI, in ms).
2. Map all $8$ note onsets onto a $12.5\ \mathrm{Hz}$ ($80.0\ \mathrm{ms}$/frame) grid to count distinct occupied frame slots and the collision collapse rate, contrasting with symbolic MIDI semitone intervals for a C-major triad (`60, 64, 67`).

<details>
<summary>💡 Hint</summary>

Divide `60,000 ms` by `160 BPM` to get one quarter-note beat (`375 ms`); a 16th note splits one beat into 4, and a 32nd note splits one beat into 8. Floor-divide $k \times \mathrm{IOI}_{32}$ ($k=0,\dots,7$) by `80 ms` and count distinct integers!

</details>

<details>
<summary>🔑 Key Step</summary>

Quarter note $= 60{,}000/160 = \mathbf{375.0\ \mathrm{ms}}$; sixteenth note $\mathrm{IOI}_{16} = 375.0/4 = \mathbf{93.75\ \mathrm{ms}}$; thirty-second note $\mathrm{IOI}_{32} = 375.0/8 = \mathbf{46.875\ \mathrm{ms}}$.

</details>

<details>
<summary>✅ Final Answer</summary>

Each $12.5\ \mathrm{Hz}$ frame spans $1{,}000/12.5 = 80.0\ \mathrm{ms}$. Floor-dividing all 8 onsets by `80.0`:

- Onset times (ms): `0, 46.875, 93.75, 140.625, 187.5, 234.375, 281.25, 328.125`;
- Frame indices: `0, 0, 1, 1, 2, 2, 3, 4` — only **`5`** distinct frame slots, colliding 3 pairs!
- Collision collapse rate $= (8 - 5)/8 = \mathbf{0.375}$ (**`37.5%`**). Symbolic MIDI encodes C-major `(60, 64, 67)` losslessly as `[4, 7]` semitones (`400 / 700` cents) with zero frame aliasing.

- **Common pitfall**: Dividing `375 ms` by `32` instead of `8`—in `4/4` time one beat is a **quarter note**, not a whole note, so a 32nd note is $1/8$ of a beat.
- **Engineering takeaway**: Pairing symbolic score planners with continuous audio renderers (YuE2, StepAudio 3 Music) captures both micro-timing exactness and rich studio timbre.

</details>

<a id="e08-10"></a>

#### E08-10 `[Core · Derivation]`: Cross-Correlation Onset DeSync Estimator and Unified ITU-R Asymmetric Bounds

Under the book-wide **ITU-R BT.1359 sign convention**, Eq. (8-12) and Figure 43 define $\Delta_{\mathrm{AV}} = t_{\mathrm{video}} - t_{\mathrm{audio}} \in [-125, +45]\ \mathrm{ms}$ (**negative = audio lags video; positive = audio leads video**). Synthesize $3.0\ \mathrm{s}$ envelopes at $100\ \mathrm{Hz}$ with 4 visual Gaussian peaks ($15\ \mathrm{ms}$ width at `0.50, 1.15, 1.80, 2.35 s`) across six known offsets:

- **Unified ITU-R offsets $\Delta_{\mathrm{AV}}$**: `{+80, +30, 0, -40, -120, -200} ms`. Note: in `chapter08_experiments.py`, the lag input reads `test_lags_ms = (-80, -30, 0, +40, +120, +200)`, satisfying $\tau_{\mathrm{lag}} = -\Delta_{\mathrm{AV}}$.

1. Before running code, classify all six offsets as pass or fail against Eq. (8-12)'s `[-125, +45] ms` window.
2. Run the script to verify Eqs. (8-14)–(8-15) cross-correlation plus 3-point parabolic refinement max estimation error.

<details>
<summary>💡 Hint</summary>

Apply the mnemonic directly: **negative = audio lags (tolerated down to `-125 ms`), positive = audio leads (strictly capped at `+45 ms`)**. Thus `+80 ms` means audio arrives 80 ms *early* (clearly failing `+45 ms`), while `-120 ms` means audio lags 120 ms (just inside `-125 ms`).

</details>

<details>
<summary>🔑 Key Step</summary>

**Step 1 · Unified ITU-R BT.1359 Classification** against `[-125, +45] ms`:

- **Within tolerance (pass)**: `+30 ms` (audio 30 ms early), `0 ms`, `-40 ms` (audio 40 ms late), and `-120 ms` (audio 120 ms late, brushing `-125 ms`);
- **Out of tolerance (fail)**: **`+80 ms`** (audio 80 ms early $> +45\ \mathrm{ms}$, causal reversal) and **`-200 ms`** (audio 200 ms late $< -125\ \mathrm{ms}$, visible drag).

</details>

<details>
<summary>✅ Final Answer</summary>

**Step 2 · Zero-GPU Parabolic Refinement** (verified via `E08-10`): Coarse integer correlation locks the peak within `10 ms`, and Eq. (8-15)'s 3-point parabola narrows the max absolute error across all six offsets to **`0.0112 ms`**. The script's `human_tolerance_flags` keys use lag $\tau_{\mathrm{lag}} = -\Delta_{\mathrm{AV}}$, yielding the exact same pass/fail partition.

- **Common pitfall**: Using an unsigned threshold `|Δ_AV| < 100 ms` that mistakenly passes jarring early audio at `+80 ms` while rejecting acceptable lagging Foley at `-120 ms`.
- **Engineering takeaway**: Always tag AV-sync telemetry explicitly as either ITU-R offset $\Delta_{\mathrm{AV}} = t_{\mathrm{video}} - t_{\mathrm{audio}}$ or lag $\tau_{\mathrm{lag}} = -\Delta_{\mathrm{AV}}$ to prevent cross-team sign inversions.

</details>

<a id="e08-11"></a>

#### E08-11 `[Challenge ★ · Lab]`: ★ Cross-Rate Scaled RoPE and Streaming Audio Sink Token

Verify both cross-modal attention stabilization mechanisms from §8.3.1 and §8.3.3:

1. **Scaled RoPE (hand + script)**: With video $r_v = 25\ \mathrm{Hz}$, audio $r_a = 43.06640625\ \mathrm{Hz}$, and head dim $64$ (base $10{,}000$), compute the audio frequency scaling factor $r_v/r_a$ from Eq. (8-16), then run the script to compare unscaled vs. Scaled RoPE wrapped phase errors at $1.0\ \mathrm{s}$ and $3.5\ \mathrm{s}$.
2. **Audio Sink Token (script)**: On $4$ queries attending to $12$ noisy weak keys (seed `811`), compare output noise norm and absorbed sink mass without vs. with an identity-RoPE zero-value sink token ($\mathbf{k}_{\mathrm{sink}} = 2.5\mathbf{1}$, $\mathbf{v}_{\mathrm{sink}} = \mathbf{0}$).

<details>
<summary>💡 Hint</summary>

Audio steps through `43.0664` positions per second while video steps through `25`; slowing audio rotary angles by `25 / 43.0664 ≈ 0.5805` guarantees equal total rotation every second. For Audio Sink, a strong key logit captures surplus Softmax mass while $\mathbf{v}_{\mathrm{sink}} = \mathbf{0}$ emits zero noise.

</details>

<details>
<summary>🔑 Key Step</summary>

The scaling factor is $r_v / r_a = 25 / 43.06640625 \approx \mathbf{0.5805}$. Running `E08-11` shows unscaled RoPE hits **`3.0705 rad`** wrapped phase error at $1.0\ \mathrm{s}$ (nearly $\pi$ inversion), while Eq. (8-16) drops errors to **$1.78\times 10^{-15}\ \mathrm{rad}$** ($1.0\ \mathrm{s}$) and **$7.11\times 10^{-15}\ \mathrm{rad}$** ($3.5\ \mathrm{s}$).

</details>

<details>
<summary>✅ Final Answer</summary>

Without a sink, Softmax puts `100%` weight onto noisy keys (output norm **`2.0799`**); prepending the zero-rotation sink absorbs **`74.08%`** of idle attention mass and cuts noise norm to **`0.5390`** (`74.1%` reduction).

- **Common pitfall**: Applying time-varying RoPE to the Audio Sink Token—that destroys its uniform attraction across arbitrary timestamps; the sink must use identity RoPE (zero rotation).
- **Parameter exploration**: Vary `k_sink` magnitude between `0.5` and `4.0` in code to inspect the trade-off between residual hiss and over-absorbing genuine sound events.

</details>

<a id="e08-12"></a>

#### E08-12 `[Warm-up · Pencil & Paper]`: ★ Minimal Metric Box #3: Closed-Form Gaussian FAD and CLAP Alignment

Consider two 4D diagonal Gaussians $\mathcal{N}\bigl(\mathbf{0}, \mathrm{diag}(1.0, 0.64, 0.25, 0.16)\bigr)$ and $\mathcal{N}\bigl((0.5, -0.3, 0.2, 0.1)^\top, \mathrm{diag}(1.44, 0.81, 0.36, 0.25)\bigr)$.

1. Compute exact FAD by hand via the diagonal reduction $d_F^2 = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \sum_i (\sqrt{\sigma_{r,i}^2} - \sqrt{\sigma_{g,i}^2})^2$ (full PSD-safe derivation in [Appendix C §22.3](22_appendix-advanced-math.md#sec-22-3)).
2. Compute CLAP cosine similarity of audio embedding $\mathbf{e}_a = (0.8, 0.5, 0.2, -0.1)^\top$ against matched text $\mathbf{e}_{t+} = (0.75, 0.55, 0.25, -0.05)^\top$ and mismatched text $\mathbf{e}_{t-} = (-0.4, 0.1, 0.7, 0.6)^\top$.

<details>
<summary>💡 Hint</summary>

All eight variances are exact squares: $\sqrt{(1.0, 0.64, 0.25, 0.16)} = (1.0, 0.8, 0.5, 0.4)$ and $\sqrt{(1.44, 0.81, 0.36, 0.25)} = (1.2, 0.9, 0.6, 0.5)$, giving standard-deviation gaps `(0.2, 0.1, 0.1, 0.1)`!

</details>

<details>
<summary>🔑 Key Step</summary>

- Squared mean shift: $0.5^2 + (-0.3)^2 + 0.2^2 + 0.1^2 = 0.25 + 0.09 + 0.04 + 0.01 = \mathbf{0.39}$;
- Squared std-dev gap: $(1.0-1.2)^2 + (0.8-0.9)^2 + (0.5-0.6)^2 + (0.4-0.5)^2 = 0.04 + 0.01 + 0.01 + 0.01 = \mathbf{0.07}$;
- Total $d_F^2 = 0.39 + 0.07 = \mathbf{0.460000}$ (matching the script's general eigensolver to $8.88\times 10^{-16}$).

</details>

<details>
<summary>✅ Final Answer</summary>

With $\|\mathbf{e}_a\|_2 = \sqrt{0.94} \approx 0.9695$:

- Matched text: dot product $0.93$, $\|\mathbf{e}_{t+}\|_2 = \sqrt{0.93} \approx 0.9644$, cosine $\approx \mathbf{0.9947}$;
- Mismatched text: dot product $-0.19$, $\|\mathbf{e}_{t-}\|_2 = \sqrt{1.02} \approx 1.0100$, cosine $\approx \mathbf{-0.1940}$.
- **Common pitfall**: Subtracting and squaring *variances* instead of *standard deviations* (square roots of variances) inside the diagonal Fréchet term.

</details>

<a id="e08-13"></a>

#### E08-13 `[Core · Derivation]`: ★ Meta SAM Audio DAC-VAE Dual-Stem Packing and 16-Step Midpoint ODE

Audit Meta SAM Audio's acoustic latent specs: $48\ \mathrm{kHz}$ audio, $25\ \mathrm{Hz}$ latent rate, and $128$ channels per stem (target + residual).

1. **Pencil audit**: Compute DAC-VAE compression ratio, frame duration (ms), $1.0\ \mathrm{s}$ dual-stem tensor shape, single-candidate NFE for a CFG-free 16-step Midpoint ODE (2 evaluations per substep), and total NFE with default `Best-of-8` reranking.
2. **Zero-GPU verification**: Run the script to compare 4-step Euler vs. 16-step Midpoint (both without CFG) latent RMSE.

<details>
<summary>💡 Hint</summary>

Compression ratio equals sample rate divided by latent rate; Midpoint ODE evaluates both start and midpoint slopes (2 substeps/step), and SAM Audio inference uses no CFG, so single-candidate NFE $= \text{steps} \times 2$.

</details>

<details>
<summary>🔑 Key Step</summary>

- Compression ratio: $48{,}000 / 25 = \mathbf{1{,}920\times}$; frame duration: $1{,}000 / 25 = \mathbf{40.0\ \mathrm{ms}}$;
- $1.0\ \mathrm{s}$ covers 25 frames, stacking two `[25, 128]` stems into shape **`(25, 256)`** (`0.0` unpack error);
- One 16-step Midpoint draw takes $16 \times 2 = \mathbf{32\ \mathrm{NFE}}$ (no CFG); default `k = 8` reranking totals $8 \times 32 = \mathbf{256\ \mathrm{NFE}}$.

</details>

<details>
<summary>✅ Final Answer</summary>

**Step 2 · Zero-GPU Accuracy Check** (verified via `E08-13`): 4-step Euler yields latent RMSE **`0.021608`**, whereas 16-step Midpoint slashes RMSE **`37.8×`** down to **`0.000571`**.

- **Common pitfall**: Computing `16 NFE` for a 16-step Midpoint solver by forgetting the 2× substep factor of second-order Midpoint integration—or mistakenly multiplying CFG-free SAM Audio by an extra CFG `×2` factor.
- **Engineering takeaway**: A 256-NFE budget positions SAM Audio for offline studio mastering; real-time call denoising belongs to Chapter 15 §15.2's causal architectures.

</details>

<a id="e08-14"></a>

#### E08-14 `[Challenge ★ · Lab]`: ★ Dual-Stem Mixture Consistency Projection and SI-SDR Nonzero Scale Invariance

In `chapter08_experiments.py`, a $2{,}048$-sample ($16\ \mathrm{kHz}$) synthetic mixture $\mathbf{x}_{\mathrm{mix}} = \mathbf{s}_{\mathrm{tgt}} + \mathbf{s}_{\mathrm{res}}$ (seed `814`) is paired with leaky, gain-biased dual-stem estimates.

1. **Pencil proof**: Show algebraically that Eq. (8-21) enforces exact $\tilde{\mathbf{s}}_{\mathrm{tgt}} + \tilde{\mathbf{s}}_{\mathrm{res}} \equiv \mathbf{x}_{\mathrm{mix}}$ and minimizes squared edit cost $\|\boldsymbol{\delta}_1\|_2^2 + \|\boldsymbol{\delta}_2\|_2^2$.
2. **Zero-GPU verification**: Run the script to audit SI-SDR invariance under $3.7\times$ scaling, relative conservation error before/after Eq. (8-21), and net SI-SDRi gain.

<details>
<summary>💡 Hint</summary>

Adding $\frac{1}{2}\mathbf{e}_{\mathrm{cons}}$ to each stem sums to $\mathbf{e}_{\mathrm{cons}}$ and closes the gap exactly; by Cauchy–Schwarz ($a^2 + b^2 \ge \frac{1}{2}(a+b)^2$), splitting the residual 50/50 minimizes total squared modification!

</details>

<details>
<summary>🔑 Key Step</summary>

Summing both halves of Eq. (8-21) adds $\mathbf{e}_{\mathrm{cons}} = \mathbf{x}_{\mathrm{mix}} - \hat{\mathbf{s}}_{\mathrm{tgt}} - \hat{\mathbf{s}}_{\mathrm{res}}$, enforcing $\tilde{\mathbf{s}}_{\mathrm{tgt}} + \tilde{\mathbf{s}}_{\mathrm{res}} \equiv \mathbf{x}_{\mathrm{mix}}$. Minimizing $\|\boldsymbol{\delta}_1\|_2^2 + \|\boldsymbol{\delta}_2\|_2^2$ subject to $\boldsymbol{\delta}_1 + \boldsymbol{\delta}_2 = \mathbf{e}_{\mathrm{cons}}$ uniquely yields $\boldsymbol{\delta}_1 = \boldsymbol{\delta}_2 = \frac{1}{2}\mathbf{e}_{\mathrm{cons}}$.

</details>

<details>
<summary>✅ Final Answer</summary>

**Step 2 · Zero-GPU Audit** (verified via `E08-14`): Scaling by $3.7\times$ alters SI-SDR by exact **$0.0\ \mathrm{dB}$**. Unconstrained relative mixture error **`0.098479`** (`9.85%`) drops to **$6.71\times 10^{-17}$** (machine zero) after Eq. (8-21), while target SI-SDR jumps from mixture `1.007 dB` to **`16.618 dB`** (**`SI-SDRi = +15.611 dB`**).

- **Common pitfall (polarity check)**: With $c=-1$ the projection coefficient becomes $-\alpha^*$. For reference $[1,0]$ and estimate $[2,1]$ in Eq. (8-19), inverting polarity changes the coefficient from $2$ to $-2$ while the energy ratio stays at $4$. SI-SDR misses the inversion, yet correlated components can cancel in a remix. For $c=0$ the raw formula gives $0/0$ and the code returns $-\infty$ by convention.
- **Mixture check**. Eq. (8-21) ensures that both stems sum to the original mix. Adding any waveform to one stem and subtracting it from the other preserves the same sum, so each stem still needs a separate distortion check.

</details>

<a id="e08-15"></a>

#### E08-15 `[Warm-up · Pencil & Paper]`: ★ SAM Audio Framewise Span Anchors and Multimodal Channel Width

A $3.0\ \mathrm{s}$ audio clip is encoded at $25\ \mathrm{Hz}$ with active target spans $[0.4, 1.0]\ \mathrm{s}$ and $[1.8, 2.4]\ \mathrm{s}$ embedded into $16$ channels.

1. Hand-calculate total latent frames, active frame count, and active fraction.
2. Compute total DiT input channel width when stacking the $256$-ch noisy dual-stem latent, $128$-ch mixture latent, $64$-ch visual mask, and $16$-ch span embedding, and explain why text prompts skip channel concatenation.

<details>
<summary>💡 Hint</summary>

Multiply seconds by `25 Hz` to get frame counts, then sum the four side-by-side blocks in Figure 115 Stage ②.

</details>

<details>
<summary>🔑 Key Step</summary>

Total frames $T = 3.0 \times 25 = \mathbf{75}$. Each $0.6\ \mathrm{s}$ span covers $0.6 \times 25 = 15$ frames, giving **`30`** active frames and active fraction $30/75 = \mathbf{0.4000}$ (`40.0%`).

</details>

<details>
<summary>✅ Final Answer</summary>

$$
C_{\mathrm{in}} = 256 + 128 + 64 + 16 = \mathbf{464}.
$$

All four streams align frame-for-frame on the `25 Hz` timeline and stack cleanly along channels; variable-length T5 text tokens lack 1-to-1 frame correspondence and therefore inject via per-layer Cross-Attention.

- **Common pitfall**: Counting the noisy latent as single-stem `128` channels (giving `336`) instead of dual-stem `[tgt || res]` `256` channels!
- **Engineering takeaway**: This rule—frame-aligned streams via channel concatenation, variable-length semantics via cross-attention—generalizes across almost all modern audio and audiovisual DiTs.

</details>

<a id="e08-16"></a>

#### E08-16 `[Challenge ★ · Lab]`: ★ Test-Time Best-of-$k$ Reranking Gain vs. Judge-Mismatch Collapse

Across $60$ Monte Carlo trials (seed `816`), candidate quality follows $Q \sim \mathcal{N}(10.0, 2.5^2)\ \mathrm{dB}$. Compare a calibrated equal-weight CLAP+SAJ judge across $k \in \{1, 2, 4, 8\}$ against an uncorrelated random judge ($\rho = 0$) at $k = 8$.

1. Predict analytically from Eq. (8-22) what expected reranking gain $\Delta Q_{\mathrm{Bo}k}$ must be when $\rho = 0$.
2. Run the script to record gains across all four pool sizes and the random judge, explaining why Figure 44(b) and production defaults stop at `k = 8`.

<details>
<summary>💡 Hint</summary>

Plugging $\rho = 0$ into Eq. (8-22) $\Delta Q_{\mathrm{Bo}k} \approx \rho\,\sigma_Q\,\mathbb{E}[\max_{1\le j \le k} Z_j]$ zeroes expected gain immediately. Meanwhile, Gaussian order statistics scale only as $\sqrt{2\ln k}$ while inference compute doubles linearly with $k$!

</details>

<details>
<summary>🔑 Key Step</summary>

By Eq. (8-22), $\rho = 0$ predicts exact **`0.0 dB`** expected gain; any small deviation is pure 60-trial finite-sample noise.

</details>

<details>
<summary>✅ Final Answer</summary>

**Step 2 · Zero-GPU Reranking Audit** (verified via `E08-16`):

| Candidate Pool $k$ | Calibrated CLAP+SAJ Gain | Marginal Scaling Pattern |
|---|---|---|
| $1$ | $+0.000\ \mathrm{dB}$ | Single-sample baseline |
| $2$ | $+1.459\ \mathrm{dB}$ | Sharp first-doubling jump |
| $4$ | $+2.064\ \mathrm{dB}$ | Slower marginal increment (`+0.605 dB`) |
| $8$ | $+2.902\ \mathrm{dB}$ | Approaching logarithmic knee (echoes Figure 44(b) `Best-of-8`) |

At $k = 8$ (`256 NFE`), the uncorrelated judge ($\rho = 0$) collapses to **`+0.291 dB`** of random fluctuation.

- **Common pitfall**: Expecting linear quality gains from doubling $k$ indefinitely—past `k = 8`, doubling compute (`256 → 512 NFE`) typically returns under `0.6 dB`.
- **Parameter exploration**: Raise `saj_s` noise std in code from `0.06` to `0.80` to simulate an out-of-domain judge and watch `Best-of-8` gains evaporate.

</details>

---

## Further Reading and Primary References

1. Kreuk, F., Synnaeve, G., Polyak, A., et al. (2022). *AudioGen: Textually Guided Audio Generation*. `arXiv:2209.15352`.
2. Liu, H., Chen, Z., Yuan, Y., et al. (2023). *AudioLDM: Text-to-Audio Generation with Latent Diffusion Models*. `arXiv:2301.12503`.
3. Liu, H., Yuan, Y., Liu, X., et al. (2023). *AudioLDM 2: Learning Holistic Audio Generation with Self-supervised Pretraining*. `arXiv:2308.05734`.
4. Ghosal, D., Majumder, N., Mehrish, A., & Poria, S. (2023). *Text-to-Audio Generation using Instruction-Tuned LLM and Latent Diffusion Model* (Tango). `arXiv:2304.13731`.
5. Majumder, N., Hung, C.-Y., Ghosal, D., et al. (2024). *Tango 2: Aligning Diffusion-based Text-to-Audio Generations through Direct Preference Optimization*. `arXiv:2404.09956`.
6. Hung, C.-Y., Majumder, N., Kong, Z., et al. (2024). *TangoFlux: Super Fast and Faithful Text to Audio Generation with Flow Matching and Clap-Ranked Preference Optimization*. `arXiv:2412.21037`.
7. Vyas, A., Shi, B., Le, M., et al. (2023). *Audiobox: Unified Audio Generation with Natural Language Prompts*. `arXiv:2312.15821`; Tjandra, A., Wu, Y.-C., et al. (2025). *Meta Audiobox Aesthetics: Unified Automatic Quality Assessment for Speech, Music, and Sound*. `arXiv:2502.05139`.
8. Evans, Z., Carr, C., Taylor, J., Hawley, S. H., & Pons, J. (2024). *Fast Timing-Conditioned Latent Audio Diffusion* (Stable Audio 1). `arXiv:2402.04825`.
9. Evans, Z., Parker, J. D., Carr, C., et al. (2024). *Long-form Music Generation with Latent Diffusion* (Stable Audio 2) & *Stable Audio Open*. `arXiv:2404.10301`; `arXiv:2407.14358`; Novack, Z., Evans, Z., Zukowski, Z., et al. (2025). *Fast Text-to-Audio Generation with Adversarial Post-Training* (Stable Audio Open Small). `arXiv:2505.08175`.
10. Hai, J., Xu, Y., Zhang, H., et al. (2024). *EzAudio: Enhancing Text-to-Audio Generation with Efficient Diffusion Transformer*. `arXiv:2409.10819`; Ziv, A., Gat, I., Lan, G. L., et al. (2024). *Masked Audio Generation using a Single Non-Autoregressive Transformer* (MAGNeT). `arXiv:2401.04577`.
11. Tian, Z., Liu, Z., Jin, Y., et al. (2025/2026). *AudioX: A Unified Framework for Anything-to-Audio Generation* & *Audio-Omni: Extending Multi-modal Understanding to Versatile Audio Generation and Editing*. `arXiv:2503.10522`; `arXiv:2604.10708`; Sun, X., Dinkel, H., Li, G., et al. (2026). *MiDashengLM-Gen*. `arXiv:2608.11804`.
12. Liu, H., Luo, K., Wang, J., et al. (2025). *ThinkSound: Chain-of-Thought Reasoning in Multimodal Large Language Models for Audio Generation and Editing*. `arXiv:2506.21448`.
13. Agostinelli, A., Denk, T. I., Borsos, Z., et al. (2023). *MusicLM: Generating Music From Text*. `arXiv:2301.11325`.
14. Copet, J., Kreuk, F., Gat, I., et al. (2023). *Simple and Controllable Music Generation* (MusicGen). `arXiv:2306.05284`.
15. Tal, O., Ziv, A., Gat, I., Kreuk, F., & Adi, Y. (2024). *Joint Audio and Symbolic Conditioning for Temporally Controlled Text-to-Music Generation* (JASCO). `arXiv:2406.10970`.
16. Yuan, R., Lin, H., Guo, S., et al. (2025) & Yuan, R., Pan, J., Jiang, J., et al. (2026). *YuE: Scaling Open Foundation Models for Long-Form Music Generation* & *YuE2: Unifying Symbolic and Audio Music Generation at Frontier Quality*. `arXiv:2503.08638`; `arXiv:2609.33757`.
17. Gong, J., Zhao, S., Wang, S., et al. (2025) & Gong, J., Song, Y., Zhao, W., et al. (2026). *ACE-Step* & *ACE-Step 1.5: Pushing the Boundaries of Open-Source Music Generation*. `arXiv:2506.00045`; `arXiv:2602.00744`.
18. Ning, Z., Chen, H., Jiang, Y., et al. (2025) & Jiang, Y., Chen, H., Ning, Z., et al. (2025). *DiffRhythm* & *DiffRhythm 2: Efficient and High Fidelity Song Generation via Block Flow Matching*. `arXiv:2503.01183`; `arXiv:2510.22950`.
19. Lei, S., Zhang, H., Wu, D., et al. (2025/2026). *LeVo* & *LeVo 2*. `arXiv:2506.07520`; `arXiv:2606.30642`; Liu, Z., Ding, S., Zhang, Z., et al. (2025). *SongGen*. `arXiv:2502.13128`; Yang, C., Wang, S., Chen, H., et al. (2025). *SongBloom*. `arXiv:2506.07634`; Zhang, C., Ma, Y., Chen, Q., et al. (2025). *InspireMusic*. `arXiv:2503.00084`.
20. Yang, D., Xie, Y., Yin, Y., et al. (2026). *HeartMuLa: A Family of Open Sourced Music Foundation Models*. `arXiv:2601.10547`; Feng, C., Wu, Z., Song, J., et al. (2026). *StepAudio 3 Music Technical Report*. `arXiv:2609.16034`.
21. Li, Y., Yuan, R., Zhang, G., et al. (2023). *MERT: Acoustic Music Understanding Model with Large-Scale Self-supervised Training*. `arXiv:2306.00107`.
22. Yuan, R., Lin, H., Wang, Y., et al. (2024). *ChatMusician: Understanding and Generating Music Intrinsically with LLM*. `arXiv:2402.16153`.
23. Ghosh, S., Kong, Z., Kumar, S., et al. (2025). *Music-Flamingo: Scaling Music Understanding in Audio Language Models*. `arXiv:2511.10289`.
24. Zhang, Y., Gu, Y., Zeng, Y., et al. (2024). *FoleyCrafter*. `arXiv:2407.01494`; Cheng, H. K., Ishii, M., Hayakawa, A., Shibuya, T., Schwing, A., & Mitsufuji, Y. (2024). *Taming Multimodal Joint Training for High-Quality Video-to-Audio Synthesis* (MMAudio). `arXiv:2412.15322`.
25. Iashin, V., Xie, W., Rahtu, E., & Zisserman, A. (2024). *Synchformer: Efficient Synchronization from Sparse Cues*. `arXiv:2401.16423`; Wang, J., Zeng, X., Qiang, C., et al. (2025). *Kling-Foley: Multimodal Diffusion Transformer for High-Quality Video-to-Audio Generation*. `arXiv:2506.19774`.
26. Shan, S., Li, Q., Cui, Y., et al. (2025). *HunyuanVideo-Foley: Multimodal Diffusion with Representation Alignment for High-Fidelity Foley Audio Generation*. `arXiv:2508.16930`.
27. Yu, S., Kwak, S., Jang, H., et al. (2024). *Representation Alignment for Generation: Training Diffusion Transformers Is Easier Than You Think* (REPA). `arXiv:2410.06940`.
28. Low, C., Wang, W., Katyal, C., et al. (2025). *Ovi: Twin Backbone Cross-Modal Fusion for Audio-Video Generation*. `arXiv:2510.01284`.
29. HaCohen, Y., Brazowski, B., Chiprut, N., et al. (2026). *LTX-2: Efficient Joint Audio-Visual Foundation Model*. `arXiv:2601.03233`.
30. Liu, K., Li, W., Chen, L., et al. (2025/2026). *JavisDiT* & *JavisDiT++*. `arXiv:2503.23377`; `arXiv:2602.19163`.
31. Su, Y., Li, Y., Xue, Z., et al. (2026). *OmniForcing: Unleashing Real-time Joint Audio-Visual Generation*. `arXiv:2603.11647`.
32. Wang, Y., Ju, Z., Tan, X., et al. (2023). *AUDIT: Audio Editing by Following Instructions with Latent Diffusion Models*. `arXiv:2304.00830`.
33. Liu, X., Kong, Q., Zhao, Y., et al. (2023). *Separate Anything You Describe* (AudioSep). `arXiv:2308.05037`; Ma, H., Peng, Z., Li, X., et al. (2024). *CLAPSep: Leveraging Contrastive Pre-trained Model for Multi-Modal Query-Conditioned Target Sound Extraction*. `arXiv:2402.17455`.
34. Yuan, Y., Liu, X., Liu, H., Plumbley, M. D., & Wang, W. (2024). *FlowSep: Language-Queried Sound Separation with Rectified Flow Matching*. `arXiv:2409.07614`.
35. Shi, B., Tjandra, A., Hoffman, J., et al. (2025). *SAM Audio: Segment Anything in Audio*. `arXiv:2512.18099`.
36. Huang, R., Huang, J., Yang, D., et al. (2023). *Make-An-Audio: Text-To-Audio Generation with Prompt-Enhanced Diffusion Models*. `arXiv:2301.12661`.
37. Huang, J., Ren, Y., Huang, R., et al. (2023). *Make-An-Audio 2: Temporal-Enhanced Text-to-Audio Generation*. `arXiv:2305.18474`.
38. Haji-Ali, M., Menapace, W., Siarohin, A., et al. (2024). *Taming Data and Transformers for Audio Generation* (GenAu). `arXiv:2406.19388`.
39. Doh, S., Choi, K., Lee, J., & Nam, J. (2023). *LP-MusicCaps: LLM-Based Pseudo Music Captioning*. `arXiv:2307.16372`.
40. Liu, S., Hussain, A. S., Sun, C., & Shan, Y. (2023). *Music Understanding LLaMA: Advancing Text-to-Music Generation with Question Answering and Captioning*. `arXiv:2308.11276`.
41. Wu, J., Novack, Z., Namburi, A., et al. (2024). *Futga: Towards Fine-grained Music Understanding through Temporally-enhanced Generative Augmentation*. `arXiv:2407.20445`.
42. Zhu, H., Zhou, Y., Chen, H., et al. (2025). *MuQ: Self-Supervised Music Representation Learning with Mel Residual Vector Quantization*. `arXiv:2501.01108`.
43. Kwon, D., Wu, Q., Kuriya, S., et al. (2026). *MusTBench: Benchmarking and Advancing Temporal Grounding in Music LLMs*. `arXiv:2605.29300`.
44. Wang, H., Ma, J., Pascual, S., et al. (2023). *V2A-Mapper: A Lightweight Solution for Vision-to-Audio Generation by Connecting Foundation Models*. `arXiv:2308.09300`.
45. Xing, Y., He, Y., Tian, Z., et al. (2024). *Seeing and Hearing: Open-domain Visual-Audio Generation with Diffusion Latent Aligners*. `arXiv:2402.17723`.
46. Chen, Z., Seetharaman, P., Russell, B., et al. (2024). *Video-Guided Foley Sound Generation with Multimodal Controls*. `arXiv:2411.17698`.
47. Liang, Y., Chen, Z., Ding, C., & Di, X. (2025). *DeepSound-V1: Start to Think Step-by-Step in the Audio Generation from Videos*. `arXiv:2503.22208`.
48. Wang, D., Zuo, W., Li, A., et al. (2025). *UniVerse-1: Unified Audio-Video Generation via Stitching of Experts*. `arXiv:2509.06155`.
49. Cui, Z., Liu, X., Fang, H., et al. (2026). *Do Joint Audio-Video Generation Models Understand Physics?* `arXiv:2605.07061`.
50. Jia, Y., Chen, Y., Zhao, J., et al. (2024). *AudioEditor: A Training-Free Diffusion-Based Audio Editing Framework*. `arXiv:2409.12466`.
51. Qiang, C., Yin, K., Wang, X., et al. (2025). *InstructAudio: Unified speech and music generation with natural language instruction*. `arXiv:2511.18487`.
