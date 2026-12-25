# Chapter 8: Music, Sound Effects, Native Audio-Visual Generation & Prompted Separation

🌐 [简体中文](../chapters/08_music-sfx-av-generation.md) ｜ **English**

Step into a recording studio and three tasks beyond speech immediately stand out: synthesizing broadband environmental sound effects from a sentence like *"a glass shatters on tile during a heavy rainstorm"*; turning lyrics and style prompts into a four-minute full stereo song with tight verse–chorus structure and locked vocal–instrumental timing; or scoring silent video with millisecond-accurate Foley—and surgically isolating a single instrument from a dense mix using text, a video mask, or timestamp spans.

Chapters 5–7 covered speech synthesis, multi-stream omni backbones, and audio reasoning. Closing Part II, this chapter traces one unifying architecture—a continuous audio Variational Autoencoder (VAE) paired with a zero-initialized Adaptive Layer Norm (`AdaLN-Zero`) Diffusion Transformer (DiT) and Optimal-Transport Conditional Flow Matching (OT-CFM)—scaling seamlessly from 10-second sound effects to multi-minute songs, native joint audio-visual diffusion, and dual-stem mix-consistent separation.

> **Prerequisites & Dual-Track Reading Guide**: This chapter belongs to **Gate 2b**, assuming [Chapter 0](00_math-foundations.md) (STFT/Mel, RoPE), [Chapter 3](03_neural-codecs-tokenizers.md) (continuous VAEs and neural codecs), and [Chapter 5 §5.2](05_tts-speech-generation.md#sec-5-2) (OT-CFM straight flows, Euler/Midpoint integration, and CFG). Read §8.1–§8.4 and the 5 core exercises on a first pass, saving answer drawers and extended exercises for a second pass. All 16 pure-NumPy zero-GPU scripts live in [`chapter08_experiments.py`](../codes/chapters/ch08/chapter08_experiments.py); the full 268-repo catalog, matched leaderboards, and four-layer licenses reside in [`ecosystem.html`](../site_en/ecosystem.html), [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md), and [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md).

> **Minimal Operational Metrics Box #3 (Music, SFX, AV Generation & Separation Core Metrics)**: Five metrics anchor this chapter; full definitions and the four audio evaluation red lines live in [Chapter 15](15_evaluation-benchmarks-selection.md) and [Appendix C §23.3](23_appendix-advanced-math.md#sec-23-3). Intuitively, **FAD** pictures real and generated feature embeddings as two high-dimensional Gaussian ellipsoid clouds, measuring both center separation and shape mismatch; **SI-SDR** compares waveforms sample by sample, so even a perceptually identical `1 ms` time shift aligns a `250 Hz` peak with a zero crossing and collapses the score.
>
> | Metric | Direction | Minimal Operational Meaning | Engineering Red-Line Alert |
> |---|---|---|---|
> | **FAD** | $\downarrow$ lower is better | Gaussian Fréchet distance between real and generated embeddings in a frozen audio encoder | 16 kHz VGGish-FAD misses high-frequency distortion; 44.1/48 kHz music requires CLAP or EnCodec features |
> | **KLD** | $\downarrow$ lower is better | KL divergence between real and generated event-classifier label distributions | Captures class presence only—blind to stereo image and timbral realism |
> | **CLAPScore** | $\uparrow$ higher is better | Cosine similarity between generated audio and text prompt on CLAP's unit sphere | Suffers bag-of-sounds and order blindness; never replaces blind listening |
> | **DeSync** | Abs offset $\downarrow$ smaller | Audio-visual timing offset (`ms`) from Synchformer or onset cross-correlation | Signed offset follows ITU-R BT.1359: audio late is negative (to `-125 ms`), audio early is positive (to `+45 ms`) |
> | **SI-SDR** | $\uparrow$ higher is better | Scale-invariant signal-to-distortion ratio (`dB`) after removing linear gain | Separation must also report gain over mix **SI-SDRi** and crosstalk; generative phase shifts break raw SI-SDR |

### Core Notation Quick Reference

| Symbol | Meaning & Engineering Role | Dimension / Units / Indexing |
|---|---|---|
| $\tau,\ \mathbf{z}_0,\ \mathbf{z}_1$ | Continuous flow time, Gaussian prior noise, clean audio latent | $\tau\in[0,1]$; $\mathbf{z}_0,\mathbf{z}_1\in\mathbb{R}^{T\times D}$ |
| $\boldsymbol{\gamma},\ \boldsymbol{\beta},\ \boldsymbol{\alpha}$ | AdaLN-Zero scale delta, shift bias, residual gate valve | Each $\in\mathbb{R}^{D}$; zero-init forces $\mathbf{Y}=\mathbf{Z}=\mathbf{X}$ |
| $w_{\mathrm{cfg}},\ w_1,\ w_2$ | Single-condition CFG & independent Dual-CFG weights | Non-negative scalars; dual safety budget typically $w_1+w_2\le 9$ |
| $D,\ f_r,\ \mu_{\mathrm{bias}},\ \sigma_{\mathrm{jit}}$ | Song duration, latent frame rate, per-bar tempo bias & jitter | $D$ in `s`; $f_r$ in `Hz`; bias and jitter in `ms` |
| $\Delta_{\mathrm{AV}},\ \tau_{\mathrm{lag}}$ | Unified ITU-R AV offset vs. script audio-lag convention | $\Delta_{\mathrm{AV}}=t_{\mathrm{video}}-t_{\mathrm{audio}}=-\tau_{\mathrm{lag}}$ (negative = late, positive = early) |
| $r_v,\ r_a,\ \theta_j$ | Video latent FPS, audio latent Hz, RoPE angular frequency | Multiply audio $\theta_j$ by $r_v/r_a$ to phase-lock physical seconds |
| $\mathbf{z}_{\mathrm{tgt}},\ \mathbf{z}_{\mathrm{res}},\ \mathbf{e}_{\mathrm{cons}}$ | SAM Audio dual-stem latents & waveform mix-conservation residual | Two 128d stems packed into 256d; $\mathbf{e}_{\mathrm{cons}}=\mathbf{x}_{\mathrm{mix}}-(\hat{\mathbf{s}}_{\mathrm{tgt}}+\hat{\mathbf{s}}_{\mathrm{res}})$ |

### Chapter Navigation Index

| Section | Core Equations | Figures & Audio | Exercises |
|---|---|---|---|
| §8.1 SFX Generation: AdaLN-Zero, $v$-prediction, Inpainting & REPA ([§8.1](#sec-8-1)) | Eqs. `(8-1)`–`(8-5)` | Fig. 113, Fig. 40, Fig. 41, Lab 3 | [`E08-01`](#e08-01)–[`E08-07`](#e08-07) |
| §8.2 Full-Song Music Generation & Long-Horizon Beat Control ([§8.2](#sec-8-2)) | Eq. `(8-6)` | Fig. 42 | [`E08-08`](#e08-08), [`E08-09`](#e08-09) |
| §8.3 Video-to-Audio Foley, Scaled-RoPE & Native JAVG ([§8.3](#sec-8-3)) | Eqs. `(8-7)`–`(8-10)` | Fig. 8-SVG, Fig. 43, Fig. 114, 2 WAVs | [`E08-10`](#e08-10)–[`E08-12`](#e08-12) |
| §8.4 Instruction Editing & Prompted Separation (Meta SAM Audio, [§8.4](#sec-8-4)) | Eqs. `(8-11)`–`(8-14)` | Fig. 115, Fig. 44, 4 WAVs | [`E08-13`](#e08-13)–[`E08-16`](#e08-16) |

---

<a name="sec-8-1"></a>

## 8.1 Latent Diffusion & Flow-Matching SFX Generation: AdaLN-Zero, v-Prediction & REPA

Unlike speech—concentrated in `80 Hz–8 kHz` under strong vocal-tract constraints—general sound effects (SFX) and Foley span `20 Hz–20 kHz`, combining razor-sharp transients, broadband textures, and room reverberation. Early 2D convolutional U-Nets treated Mel spectrograms like images, violating acoustic physics: translating a `200 Hz` resonance upward to `4,000 Hz` changes material and timbre completely rather than shifting a rigid object.

Switching to **continuous audio VAE + 1D Diffusion Transformer (1D DiT) + Optimal-Transport Flow Matching (OT-CFM)** packs each `40–46 ms` broadband slice into a single continuous frame vector and models arbitrary temporal dependencies with global self-attention. Flow time $\tau \in [0, 1]$ and conditioning vectors modulate every block through zero-initialized residual valves, stabilizing deep training and rendering high-fidelity broadband audio in `10–25` ODE steps.

<a name="sec-8-1-1"></a>

### 8.1.1 AdaLN-Zero Zero-Initialized Residual Valves (Core Mechanism 1)

**Physical Intuition**: Picture AdaLN-Zero's three modulation vectors as three mixing-console knobs on each attention and feed-forward branch—$\boldsymbol{\gamma}$ is the channel gain knob (scaling amplitude), $\boldsymbol{\beta}$ is the offset knob (shifting the baseline), and $\boldsymbol{\alpha}$ at the exit is the master water valve. Shutting every valve at step 0 ($\boldsymbol{\alpha}=\mathbf{0}$) sends audio latents straight through the residual highway untouched, preventing deep networks from diverging under random initial weights.

Given audio latents $\mathbf{X} \in \mathbb{R}^{T \times D}$ and a conditioning vector $\mathbf{c}_{\mathrm{emb}} \in \mathbb{R}^{D_c}$ (summing sinusoidal embeddings of flow time $\tau \in [0, 1]$, duration, and global cues), one DiT block regresses six modulation vectors through a zero-initialized linear layer:

$$\bigl[\boldsymbol{\gamma}_1,\; \boldsymbol{\beta}_1,\; \boldsymbol{\alpha}_1,\; \boldsymbol{\gamma}_2,\; \boldsymbol{\beta}_2,\; \boldsymbol{\alpha}_2\bigr] = \mathbf{W}_{\mathrm{mod}}\,\mathrm{SiLU}(\mathbf{c}_{\mathrm{emb}}) + \mathbf{b}_{\mathrm{mod}} \in \mathbb{R}^{6D} \tag{8-1}$$

> **Symbol Gloss**: $\mathbf{c}_{\mathrm{emb}} \in \mathbb{R}^{D_c}$ fuses flow time $\tau$, duration, and multimodal context; $\mathbf{W}_{\mathrm{mod}}, \mathbf{b}_{\mathrm{mod}}$ are zero-initialized projection weights and bias; outputs split into scale $\boldsymbol{\gamma}$, shift $\boldsymbol{\beta}$, and residual gate $\boldsymbol{\alpha}$ ($\in \mathbb{R}^{D}$) for self-attention and FFN sub-layers.

Each sub-layer applies affine modulation after affine-free layer normalization $\mathrm{LN}(\cdot)$ and gated residual addition:

$$\begin{aligned}
\mathbf{H}_1 &= \bigl(\mathbf{1} + \boldsymbol{\gamma}_1\bigr) \odot \mathrm{LN}(\mathbf{X}) + \boldsymbol{\beta}_1, \qquad
\mathbf{Y} = \mathbf{X} + \boldsymbol{\alpha}_1 \odot \mathrm{Attn}(\mathbf{H}_1), \\
\mathbf{H}_2 &= \bigl(\mathbf{1} + \boldsymbol{\gamma}_2\bigr) \odot \mathrm{LN}(\mathbf{Y}) + \boldsymbol{\beta}_2, \qquad
\mathbf{Z} = \mathbf{Y} + \boldsymbol{\alpha}_2 \odot \mathrm{FFN}(\mathbf{H}_2)
\end{aligned} \tag{8-2}$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\mathbf{X},\ \mathbf{Y},\ \mathbf{Z}$ | State | Audio latent sequence before, between, and after attention & FFN | $\in \mathbb{R}^{T\times D}$ ($T$ frames, $D$ channels) |
| $\mathrm{LN}(\cdot)$ | Operator | Affine-free layer normalization (zero mean, unit variance per frame) | $\in \mathbb{R}^{T\times D}$ |
| $\boldsymbol{\gamma}_1,\ \boldsymbol{\gamma}_2$ | Control | Scale offsets written as $1+\boldsymbol{\gamma}$ to prevent zero-gradient deadlock | $\in \mathbb{R}^{D}$, initialized to $\mathbf{0}$ |
| $\boldsymbol{\beta}_1,\ \boldsymbol{\beta}_2$ | Control | Channel-wise conditioning shift biases | $\in \mathbb{R}^{D}$, initialized to $\mathbf{0}$ |
| $\boldsymbol{\alpha}_1,\ \boldsymbol{\alpha}_2$ | Control | Residual-exit gate valves | $\in \mathbb{R}^{D}$, initialized to $\mathbf{0}$ for exact identity |

**30-Second 4-Step Single-Frame Check & Identity Limit**: At zero initialization ($\mathbf{W}_{\mathrm{mod}}=\mathbf{0}, \mathbf{b}_{\mathrm{mod}}=\mathbf{0}$), Eq. `(8-1)` outputs zero so Eq. `(8-2)` satisfies $\mathbf{Y}=\mathbf{Z}=\mathbf{X}$ with exact Jacobian $\partial\mathbf{Z}/\partial\mathbf{X}=\mathbf{I}$ (`E08-01` confirms `0.0` error and `< 1e-9` Jacobian deviation). Once opened to $\boldsymbol{\gamma}=[0.5, -0.5]^\top$ and $\boldsymbol{\beta}=[2.0, -1.0]^\top$, trace 2D frame $\mathbf{h}=[1.0, 3.0]^\top$ in four steps:

| Step | Operation | Calculation | Output Vector |
|---|---|---|---|
| `1` | Raw frame input | $\mathbf{h}$ | `[1.0, 3.0]` |
| `2` | Affine-free $\mathrm{LN}$ | Subtract mean `2.0`, divide by std `1.0` | `[-1.0, 1.0]` |
| `3` | Channel scale $(1+\boldsymbol{\gamma})\odot\bar{\mathbf{h}}$ | `[1.5×(-1.0), 0.5×1.0]` | `[-1.5, 0.5]` |
| `4` | Add shift $+\boldsymbol{\beta}$ | `[-1.5+2.0, 0.5-1.0]` | **`[0.5, -0.5]`** |

**Why write `(1+γ)` instead of bare `γ`?** The table below contrasts both forms at step-0 zero initialization ($\boldsymbol{\gamma}=\mathbf{0},\ \boldsymbol{\alpha}=\mathbf{0}$):

| Scale Formulation | Step-0 Sub-Layer Input $\mathbf{H}_1$ | Gate & Scale Gradients at Step 0 | Training Startup Behavior |
|---|---|---|---|
| **Bare `γ`**: $\boldsymbol{\gamma}\odot\mathrm{LN}(\mathbf{X})$ | Identically $\mathbf{0}$ (blanks out attention) | $\partial\mathcal{L}/\partial\boldsymbol{\alpha}_1=\mathbf{0}$ and $\partial\mathcal{L}/\partial\boldsymbol{\gamma}_1=\mathbf{0}$ | Bidirectional zero-gradient deadlock; valve never opens |
| **Standard `(1+γ)`**: $(\mathbf{1}+\boldsymbol{\gamma})\odot\mathrm{LN}(\mathbf{X})$ | Preserves $\mathrm{LN}(\mathbf{X})\ne\mathbf{0}$ intact | $\sum_t(\partial\mathcal{L}/\partial\mathbf{Y}_t)\odot\mathrm{Attn}(\mathrm{LN}(\mathbf{X}))_t\ne\mathbf{0}$ | Gate gradient opens valve immediately, unlocking $\boldsymbol{\gamma}$ |

![Figure 113: Strict Left-to-Right Audio Flow-Matching DiT Dataflow with AdaLN-Zero Modulation, External Dual-CFG & REPA](../figures_en/fig113_concept_adaln_zero_dit.png)

**Three Steps to Read Figure 113 (Verifying Exact Identity)**:

1. **Stage ① (Left inputs)**: Top conditioning vector $\mathbf{c}_{\mathrm{emb}}$ merges flow time $\tau$, duration, and global cues through `SiLU + zero-init MLP` into six modulation buses; middle feeds `25 Hz` noisy latents $\mathbf{X}=\mathbf{z}_\tau$; bottom feeds T5/CLAP text or SigLIP-2 video via conditioning or joint sequence concatenation.
2. **Stage ② (Center AdaLN-Zero DiT block, zero extra cross-attn)**: Latents traverse `LN(X)×(1+γ1)+β1 → Self-Attn → ×α1 → +` and `LN(Y)×(1+γ2)+β2 → FFN → ×α2 → +` guarded by zero-init valves $\alpha_1,\alpha_2$. Omitting ungated extra cross-attention keeps initial identity $\mathbf{Y}=\mathbf{Z}=\mathbf{X}$ and $\partial\mathbf{Z}/\partial\mathbf{X}=\mathbf{I}$ intact.
3. **Stage ③ (Right external inference & training)**: Top-right runs Dual-CFG velocity combination and 16-step ODE integration outside the block; bottom-right taps an intermediate layer for REPA semantic alignment (Eq. `8-5`) during training only, discarded at zero cost during inference.

<a name="sec-8-1-2"></a>

### 8.1.2 Singularity-Free v-Prediction, OT-CFM Curvature & Dual-CFG Clipping Limits (Core Mechanism 2)

Retaining global flow time $\tau \in [0, 1]$ from pure Gaussian noise $\mathbf{z}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ ($\tau=0$) to clean audio latent $\mathbf{z}_1 = \mathcal{E}(\mathbf{x})$ ($\tau=1$):

**Physical Intuition**: Near $\tau \to 0$ (almost pure noise), recovering clean $\mathbf{z}_1$ from an $\epsilon$-prediction divides by vanishing signal scale $\alpha_\tau$, magnifying small errors tenfold. **$v$-prediction** (used in Stable Audio 1/2/Open) defines an orthogonal tangent on the unit circle so inversion becomes a bounded linear combination with zero singularity.

Under the unit-circle cosine schedule $\alpha_\tau = \sin(\tfrac{\pi}{2}\tau)$, $\sigma_\tau = \cos(\tfrac{\pi}{2}\tau)$ ($\alpha_\tau^2 + \sigma_\tau^2 = 1$), forward noising, velocity target, and exact inversion are:

$$\begin{aligned}
\mathbf{z}_\tau &= \alpha_\tau \mathbf{z}_1 + \sigma_\tau \mathbf{z}_0, \qquad
\mathbf{v}_\tau = \alpha_\tau \mathbf{z}_0 - \sigma_\tau \mathbf{z}_1, \\
\mathbf{z}_1 &= \alpha_\tau \mathbf{z}_\tau - \sigma_\tau \mathbf{v}_\tau, \qquad
\mathbf{z}_0 = \sigma_\tau \mathbf{z}_\tau + \alpha_\tau \mathbf{v}_\tau
\end{aligned} \tag{8-3}$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\tau$ | Index | Continuous flow time from noise to clean latent | Dimensionless real, $\tau \in [0, 1]$ |
| $\alpha_\tau,\ \sigma_\tau$ | Control | Cosine-schedule signal and noise amplitudes | $\alpha_\tau=\sin(\frac{\pi}{2}\tau),\ \sigma_\tau=\cos(\frac{\pi}{2}\tau)$, $\alpha_\tau^2+\sigma_\tau^2=1$ |
| $\mathbf{z}_0,\ \mathbf{z}_1,\ \mathbf{z}_\tau$ | State | Gaussian noise, clean target latent, noisy latent | $\in \mathbb{R}^{T\times D}$ |
| $\mathbf{v}_\tau$ | Target | Orthogonal unit-circle tangent velocity target | $\in \mathbb{R}^{T\times D}$; exact singularity-free inversion |

**Two-Line Trig Elimination & Contrast with $\epsilon$-Prediction**: Multiplying the top two equations in Eq. `(8-3)` by $\alpha_\tau$ and $\sigma_\tau$ and applying $\alpha_\tau^2 + \sigma_\tau^2 = 1$ cancels the cross terms cleanly without division:

$$\begin{aligned}
\alpha_\tau\mathbf{z}_\tau - \sigma_\tau\mathbf{v}_\tau &= (\alpha_\tau^2+\sigma_\tau^2)\mathbf{z}_1 + (\alpha_\tau\sigma_\tau - \sigma_\tau\alpha_\tau)\mathbf{z}_0 = \mathbf{z}_1, \\
\sigma_\tau\mathbf{z}_\tau + \alpha_\tau\mathbf{v}_\tau &= (\sigma_\tau\alpha_\tau - \alpha_\tau\sigma_\tau)\mathbf{z}_1 + (\sigma_\tau^2+\alpha_\tau^2)\mathbf{z}_0 = \mathbf{z}_0
\end{aligned}$$

Here the cross terms cancel identically, eliminating every denominator. By contrast, classic $\epsilon$-prediction ($\hat{\boldsymbol{\epsilon}}\approx\mathbf{z}_0$) must divide by $\alpha_\tau$:

$$\hat{\mathbf{z}}_1^{(\epsilon)} = \frac{\mathbf{z}_\tau - \sigma_\tau\,\hat{\boldsymbol{\epsilon}}}{\alpha_\tau}$$

where vanishing $\alpha_\tau$ near $\tau\to 0$ magnifies small errors drastically. At $\tau=0.05$ ($\alpha_{0.05}\approx 0.07846,\ \sigma_{0.05}\approx 0.99692,\ \mathrm{SNR}\approx\mathbf{-22.08\ \mathrm{dB}}$), applying a `+0.001` prediction perturbation yields (`E08-02` exact inversion error $2.22\times 10^{-16}$; limit check $\tau=0.5$ gives equal gain `1.0`):

| Prediction Target | Clean Latent Inversion | Error Gain at $\tau=0.05$ | Error from `+0.001` Perturbation |
|---|---|---|---|
| **$\epsilon$-prediction** (noise) | $(\mathbf{z}_\tau - \sigma_\tau\hat{\boldsymbol{\epsilon}})/\alpha_\tau$ | $\sigma_\tau/\alpha_\tau\approx\mathbf{12.71\times}$ | `-0.012706` (explodes at low SNR) |
| **$v$-prediction** (Eq. `8-3`) | $\alpha_\tau\mathbf{z}_\tau - \sigma_\tau\hat{\mathbf{v}}_\tau$ | $\sigma_\tau\approx\mathbf{0.9969\times}$ | **`-0.000997`** (bounded, singularity-free) |

**Incremental Contrast with OT-CFM Straight Flow (refer to [Chapter 5 §5.2](05_tts-speech-generation.md#sec-5-2) Eqs. `5-9`–`5-10`)**: Chapter 5 derived straight OT-CFM interpolation $\mathbf{z}_\tau=(1-\tau)\mathbf{z}_0+\tau\mathbf{z}_1$ and constant velocity $\mathbf{u}_\tau=\mathbf{z}_1-\mathbf{z}_0$. For broadband SFX and full songs, OT-CFM replaces Eq. `(8-3)`'s curved path by driving **curvature to zero**: differentiating Eq. `(8-3)` twice gives $\ddot{\mathbf{z}}_\tau=-(\frac{\pi}{2})^2\mathbf{z}_\tau$ with orthogonal arc-to-chord tortuosity $\rho_{\mathrm{len}}=\pi/(2\sqrt{2})\approx 1.1107$, whereas OT-CFM has zero acceleration, tortuosity `1`, and zero curvature.

`E08-03` verifies this order law on 4D latents: curved VP incurs `0.2895` error under 4-step Euler, dropping to `0.0204` under 4-step Midpoint (RK2, 8 NFE) and `0.0014` under 16-step Midpoint, while straight OT-CFM hits exact zero in 1 Euler step. Real neural networks still need `10–25` steps because crossing conditional paths curve the marginal expectation $\mathbb{E}[\mathbf{z}_1-\mathbf{z}_0\mid\mathbf{z}_\tau,\tau,\mathbf{c}]$; compressing further to 1–4 steps via MeanFlow distillation is covered in [Chapter 14 §14.4](14_streaming-serving-edge.md#sec-14-4).

**Dual-CFG Modality Ordering & Clipping Ceiling (refer to [Chapter 5 §5.2](05_tts-speech-generation.md#sec-5-2) Eq. `5-16`)**: When conditioning jointly on two heterogeneous signals $(\mathbf{c}_1, \mathbf{c}_2)$—such as video $\mathbf{c}_v$ + text $\mathbf{c}_t$ or lyrics + style—promote Chapter 5's external chain to three aligned lines:

$$\begin{aligned}
\tilde{\mathbf{v}}_\theta(\mathbf{z}_\tau, \tau)
&= \mathbf{v}_\theta(\varnothing, \varnothing) \\
&\quad + w_1\Bigl(\mathbf{v}_\theta(\mathbf{c}_1, \varnothing) - \mathbf{v}_\theta(\varnothing, \varnothing)\Bigr) \\
&\quad + w_2\Bigl(\mathbf{v}_\theta(\mathbf{c}_1, \mathbf{c}_2) - \mathbf{v}_\theta(\mathbf{c}_1, \varnothing)\Bigr)
\end{aligned}$$

where line 1 is the unconditional velocity, line 2 adds the pure delta of primary anchor $\mathbf{c}_1$ scaled by $w_1$, and line 3 extracts only the incremental detail of $\mathbf{c}_2$ given $\mathbf{c}_1$ scaled by $w_2$. Think of scoring a film scene: first ask the drummer to watch the silent video and lock every hit onto the exact visual impact ($\mathbf{c}_1$), then ask a sound designer to reshape the drum skin from damp wood to crisp metal via text ($\mathbf{c}_2$) without shifting a single beat. Because chain-rule conditioning is non-commutative, **place the tighter temporal anchor (video frames or lyrics) first as $\mathbf{c}_1$**.

Stay within the VAE manifold radius: positively correlated deltas cut diagonally across $(w_v, w_t)$, causing metallic high-frequency screech when summed weights overshoot headroom (at `1.5×` single-CFG NFE). In `E08-05` ($w_1=3.0$, clip radius `3.5`), four $w_2$ settings show how clipping escalates:

| Text Weight $w_2$ (Fixed $w_1=3.0$) | Combined Norm $\Vert \tilde{\mathbf{v}}\Vert _2$ | Clipping Overflow (Past `3.5`) | Perceptual Regime |
|---|---|---|---|
| `1.0` | `2.587` | **`0.000000`** | Safely inside manifold; natural timbre |
| `3.0` | `3.836` | `0.336014` | Grazing edge; highs start hardening |
| `6.0` | `6.308` | `2.808328` | Clearly overdriven; metallic saturation |
| `10.0` | `9.879` | **`6.379018`** | Severe screeching & clipped transients |

![Figure 40: Dual-CFG Weight Pareto Contours and Matched Three-Pass Velocity Vector Geometry](../figures_en/fig40_ch08_dual_cfg_pareto.png)

**Three Steps to Read Figure 40**: (1) Left `(a)` shows single-CFG diagonal $w_v=w_t$ stalling at `(3.6, 3.6)` before crossing the red clipping line $w_v+w_t>9$; decoupling lands the red star `(w_v=4.4, w_t=2.7)` inside the dark-blue optimum. (2) Right `(b)` confirms geometrically that green Dual-CFG amplifies visual timing pull horizontally without over-saturating timbre. (3) Keep $w_v+w_t\le 9$, assigning larger weight to the temporal anchor.

<a name="sec-8-1-3"></a>

### 8.1.3 Timing Embeddings, Masked ODE Inpainting & REPA Alignment (Core Mechanism 3)

**Timing Conditioning & Masked ODE Inpainting**: Stable Audio (`arXiv:2402.04825`) injects `seconds_start` and `seconds_total` embeddings so models separate *"intro of a 180 s song"* from *"a standalone 10 s sound effect"* (`E08-04` measures `0.4950` cosine between them and `0.3009` between intro and outro). For local DAW repair (inpainting) with known latents $\mathbf{z}_{\mathrm{known}}$ and binary mask $\mathbf{m}_{\mathrm{bin}}\in\{0,1\}^{T}$ (`1` regenerate, `0` preserve), picture denoising as lifting fog off a sculpture: at $\tau=0.2$, the regenerated gap still sits under `80%` fog, so pasting crystal-clear preserved frames next to it creates an audible seam. Clamping preserved frames under the **exact same fog density** at every step lets the whole clip clear smoothly together at $\tau=1$:

$$\mathbf{z}_\tau^{\mathrm{clamp}} = \mathbf{m}_{\mathrm{bin}} \odot \mathbf{z}_\tau + (\mathbf{1} - \mathbf{m}_{\mathrm{bin}}) \odot \bigl((1-\tau)\mathbf{z}_0 + \tau \mathbf{z}_{\mathrm{known}}\bigr) \tag{8-4}$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\mathbf{m}_{\mathrm{bin}}$ | Control | Binary temporal mask (`1` regenerate gap, `0` preserve) | $\in\{0,1\}^T$ |
| $\mathbf{z}_{\mathrm{known}},\ \mathbf{z}_0$ | Input | Clean preserved context and shared initial Gaussian noise | Each $\in\mathbb{R}^{T\times D}$ |
| $\mathbf{z}_\tau^{\mathrm{clamp}}$ | Target | Matched-noise clamped latent fed into the current ODE step | $\in\mathbb{R}^{T\times D}$; returns exactly to $\mathbf{z}_{\mathrm{known}}$ at $\tau=1$ |

> **30-Second Boundary-Repair Check**: In `E08-06`, masking `[10, 22)` and interpolating linear target $h$ from visible boundary frames 9 and 22 defines an **analytic toy integrator benchmark** $\mathrm{d}z/\mathrm{d}\tau=h-z$ (not a neural velocity field; exact closed solution $z(1)=h+(z_0-h)/e$). With 16-step Midpoint, all 20 preserved frames hold **`0.0`** error, ODE integration RMSE vs. $z(1)$ is just `0.000303`, while reconstruction RMSE against the hidden sinusoid is `0.694878`—cleanly separating numerical error from model prior error.

**REPA Intermediate Representation Alignment (Core Mechanism 3)**: Training a randomly initialized audio DiT to learn denoising and high-level semantics from scratch converges slowly. **Representation Alignment (REPA, Yu et al., `arXiv:2410.06940`)** aligns early-middle DiT layer-$l$ hidden states $\mathbf{h}_t^{(l)}$ via a lightweight training-only head $h_\phi$ to frozen SSL teacher features $\mathbf{y}_t^*$ (such as MERT or ATST-Frame). Because higher cosine similarity means tighter alignment (max `+1`) while gradient descent *minimizes* loss, the leading **minus sign** turns maximizing similarity into standard minimization (optimum `-1`):

$$\mathcal{L}_{\mathrm{REPA}} = -\frac{1}{T}\sum_{t=1}^{T} \frac{\big\langle h_\phi(\mathbf{h}_t^{(l)}),\; \mathbf{y}_t^* \big\rangle}{\big\|h_\phi(\mathbf{h}_t^{(l)})\big\|_2\,\big\|\mathbf{y}_t^*\big\|_2}, \qquad \mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{CFM}} + \lambda_{\mathrm{REPA}}\,\mathcal{L}_{\mathrm{REPA}} \tag{8-5}$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\mathbf{h}_t^{(l)}$ | State | Frame-$t$ hidden state at early-to-middle DiT layer $l$ | $\in \mathbb{R}^{D}$; never place on the final layer |
| $h_\phi(\cdot)$ | Operator | Lightweight MLP alignment projector (discarded at inference) | $\mathbb{R}^{D} \to \mathbb{R}^{D_{\mathrm{tea}}}$ |
| $\mathbf{y}_t^*$ | Target | Frozen audio SSL teacher feature (MERT / ATST) at frame $t$ | $\in \mathbb{R}^{D_{\mathrm{tea}}}$, stop-gradient |
| $\lambda_{\mathrm{REPA}}$ | Control | Balance weight relative to main flow-matching loss | Non-negative real; `0` recovers pure OT-CFM |

> **30-Second Gradient Check & Layer Rule**: Letting $\mathbf{p}_t=h_\phi(\mathbf{h}_t^{(l)})$ and $\hat{\mathbf{p}}_t=\mathbf{p}_t/\|\mathbf{p}_t\|_2$, per-frame gradient $-\frac{1}{\|\mathbf{p}_t\|_2}(\hat{\mathbf{y}}_t^*-\cos_t\,\hat{\mathbf{p}}_t)$ stays strictly orthogonal to $\hat{\mathbf{p}}_t$, rotating features toward the teacher without norm drift (`E08-07` gradient check error `1.14e-11`, cosine rises `0.0420 → 0.5843` over 60 steps). **Placement boundary**: never attach REPA to the final DiT layer—output layers must remain dedicated to raw velocity prediction to preserve crisp waveform transients.

![Figure 41: 2D Vector Field OT-CFM Straight Flow vs. Curved Diffusion Drift and Pedagogical REPA Convergence Acceleration](../figures_en/fig41_ch08_otcfm_vs_curved_dit.png)

**Three Steps to Read Figure 41**: (1) Left `(a)` shows 4-step Euler on green OT-CFM hitting the target star cleanly, whereas 4-step Euler on curved diffusion drifts outward to $z_2\approx 2.5$ (red X). (2) Right `(b)` is a **pedagogical trend illustration (parameterized, not measured training logs)** depicting REPA cutting steps to `CLAP-FAD = 2.5` from `288k` to `60k` (`4.8×`). (3) OT-CFM compresses **inference steps** while REPA compresses **training steps**, forming the modern 1D audio DiT recipe.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab03_flow_matching_ode.html?lang=en&embed=1" data-sim-title="Lab 3 Interactive Lab: OT-CFM Straight ODE Paths, Curved Trajectories & High-CFG Overshoot">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Lab 3 Interactive Lab: OT-CFM Straight ODE Paths, Curved Trajectories &amp; High-CFG Overshoot
      <span class="sim-embed-sub">Adjust step count and CFG sliders to compare straight flows, curved VP drift, and high-CFG metallic clipping counterexamples</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab03_flow_matching_ode.html?lang=en">Open Full-Screen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Offline Direct Link**: [Browser Lab 3: Flow-Matching ODE & High-CFG Overshoot Interactive Demo](../assets/readme/lab/lab03_flow_matching_ode.html?lang=en).

<a name="sec-8-1-4"></a>

### 8.1.4 Representative T2A SFX Landscape & Failure Boundary

From 2022 to 2026, SFX generation advanced across three waves: discrete AR/masked tokens (AudioGen, MAGNeT) → Mel 2D U-Net latent diffusion (AudioLDM, Tango) → continuous VAE + 1D DiT flow matching and CoT planning. Five architectural anchors follow (complete lineage, preference tuning, and licenses in [`ecosystem.html`](../site_en/ecosystem.html), [Chapter 12](12_multimodal-sft-and-preference.md), and [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md)):

| Representative System | Architecture & Scale | Key Engineering Advance & Licensing |
|---|---|---|
| **AudioLDM 2** (`2308.05734`) | Mel VAE + 2D U-Net latent diffusion + unified AudioMAE bridge | Second-generation baseline unifying speech, SFX, and music |
| **Stable Audio 2.5 / Open Small** (`2407.14358` / `2505.08175`) | 44.1 kHz stereo 21.5 Hz VAE + DiT (Open Small 341M) | `<8 s` on edge Arm CPU (Open Small); 2.5 stereo control (community license `<$1M` annual rev) |
| **TangoFlux** (`2412.21037`) | Continuous VAE + OT-CFM DiT + CLAP-ranked preference (CRPO) | Fast few-step generation with stronger multi-event adherence (non-commercial research weights) |
| **ThinkSound** (`2506.21448`) | MLLM CoT acoustic script planning + interactive flow DiT | Explicit event scripts reduce missed events and order swaps (non-commercial research license) |
| **MiDashengLM-Gen** (`2608.11804`) | LLM-driven token-by-token autoregressive conditional flow matching | Understanding backbone extended directly into soundscape synthesis; commercial Apache-2.0 |

> **Ecosystem Errata Note**: `Meta AudioBox` (`arXiv:2312.15821`) released only its reference-free aesthetic scorer **Audiobox-Aesthetics** (`arXiv:2502.05139`), not its closed audio generation weights; other SFX models (AudioGen, Make-An-Audio, GenAu, EzAudio, AudioX, Audio-Omni) live in [`ecosystem.html`](../site_en/ecosystem.html).

> **§8.1 Failure Boundary**: A globally text-conditioned single DiT still drops, miscounts, or swaps events when prompted with >3 precisely overlapping sounds; pushing $w_{\mathrm{cfg}}>7$ or Dual-CFG $w_1+w_2>9$ drives latents into metallic clipping, requiring explicit timestamps or CoT scripts.

---

<a name="sec-8-2"></a>

## 8.2 Full-Song Music Generation & Long-Horizon Beat Control

Stretching generation from 10-second effects to 3–5 minute songs shifts the bottleneck from local transients to macro structure: holding key and chord progression steady over hundreds of seconds, recapitulating verse–chorus–bridge motifs, keeping sung lyrics intelligible, and locking vocals tightly to multi-instrument percussion.

> **Cross-Chapter Routing**: Music SSL encoders (`MERT`, `MuQ`) belong to [Chapter 2](02_acoustic-frontends-ssl.md); music QA and theory reasoning (`Music-Flamingo`, etc.) belong to [Chapter 7](07_audio-understanding-reasoning.md). This section focuses on full-song synthesis and beat/stem control.

<a name="sec-8-2-1"></a>

### 8.2.1 Frame Budgets, Tempo-Drift Variance Decomposition & Note Collisions (Core Mechanism 4)

**Physical Intuition**: Generating a four-minute song purely open-loop autoregressively is like asking a band to improvise 100+ bars blindfolded without a metronome—even a `2.5 ms` rush per bar plus slight jitter accumulates across bars until tempo derails completely by minute three, while high-rate multi-codebook streams balloon to nearly 50,000 tokens.

**Mean-Squared + Variance Expansion of Tempo Drift**: With i.i.d. per-bar timing errors $\delta_k\sim(\mu_{\mathrm{bias}}, \sigma_{\mathrm{jit}}^2)$, cumulative drift $E_b=\sum_{k=1}^{b}\delta_k$ sums mean and variance separately, and the identity $\mathbb{E}[E_b^2]=(\mathbb{E}[E_b])^2+\mathrm{Var}(E_b)$ expands directly:

$$\begin{aligned}
\mathbb{E}[E_b] &= \sum_{k=1}^{b}\mathbb{E}[\delta_k] = b\,\mu_{\mathrm{bias}}, \qquad
\mathrm{Var}(E_b) = \sum_{k=1}^{b}\mathrm{Var}(\delta_k) = b\,\sigma_{\mathrm{jit}}^2, \\
\mathbb{E}[E_b^2] &= \bigl(\mathbb{E}[E_b]\bigr)^2 + \mathrm{Var}(E_b) = b^2\,\mu_{\mathrm{bias}}^2 + b\,\sigma_{\mathrm{jit}}^2
\end{aligned}$$

Here systematic bias scales quadratically ($b^2$) whereas random jitter scales linearly ($b$)—doubling song length quadruples bias energy while only doubling jitter energy. Pairing this decomposition with song sequence budget $L_{\mathrm{seq}}$ gives:

$$L_{\mathrm{seq}} = D \cdot f_r \cdot Q_{\mathrm{eff}}, \qquad \mathbb{E}\!\left[E_b^2\right] = b^2\,\mu_{\mathrm{bias}}^2 + b\,\sigma_{\mathrm{jit}}^2 \tag{8-6}$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $D,\ f_r,\ Q_{\mathrm{eff}}$ | Input | Song length, latent frame rate, effective codebook layers | `s`, `Hz` (`5–50 Hz`), $Q_{\mathrm{eff}}\ge 1$ |
| $L_{\mathrm{seq}}$ | Target | Total expanded sequence steps or tokens per song | Governs quadratic self-attention cost |
| $b$ | Index | Bar index reached in the song | Positive integer (`120` bars for 4 min @ 120 BPM 4/4) |
| $\mu_{\mathrm{bias}},\ \sigma_{\mathrm{jit}}$ | Params | Systematic per-bar tempo bias and zero-mean random jitter std | `ms`; bias grows as $b$, jitter diffuses as $\sqrt{b}$ |
| $\mathbb{E}[E_b^2]$ | Target | Mean-squared cumulative beat phase error at bar $b$ | $\mathrm{ms}^2$; square root gives RMS drift |

**30-Second Dual-Table Verification & Limit**: (1) **Four-minute ($D=240\ \mathrm{s}$) sequence budget across four models**:

| System / Codec | Frame Rate $f_r$ | Effective Codebooks $Q_{\mathrm{eff}}$ | 4-Min Length $L_{\mathrm{seq}}$ | Compression vs. MusicGen |
|---|---|---|---|---|
| **MusicGen** (4-codebook EnCodec) | `50 Hz` | `4` | `48,000` | `1.0×` (baseline) |
| **Stable Audio 2** (continuous VAE) | `21.5 Hz` | `1` | `5,160` | `9.3×` |
| **HeartCodec** (low-rate codes) | `12.5 Hz` | `1` | `3,000` | `16.0×` |
| **DiffRhythm 2** (5 Hz VAE) | **`5 Hz`** | `1` | **`1,200`** | **`40.0×`** |

(2) **96-bar drift check**: At $\mu_{\mathrm{bias}}=2.5\ \mathrm{ms}, \sigma_{\mathrm{jit}}=14.0\ \mathrm{ms}$, bar $b=96$ reaches theoretical RMS drift $\sqrt{(96\times 2.5)^2 + 96\times 14^2} = \mathbf{276.43\ \mathrm{ms}}$ (exceeding a 120 BPM half-beat `250 ms`). Across 64 Monte Carlo runs in `E08-08`, open-loop AR drifts **`262.61 ms`**, 8-bar anchoring cuts it to `24.78 ms`, and global-grid hybrid LM+DiT locks at **`12.33 ms`** (`>21×` reduction). Limit: $\mu_{\mathrm{bias}}=0$ reduces Eq. `(8-6)` to pure Brownian $\sqrt{b}\,\sigma_{\mathrm{jit}}$.

(3) **Low-rate 32nd-note slot collision table (`E08-09`)**: Aggressive downsampling risks rhythmic collapse. Quantizing 8 consecutive 32nd notes at `160 BPM` (`60,000 / 160 / 8 = 46.875 ms` apart) onto a `12.5 Hz` (`80 ms`) grid assigns slot $\lfloor t/80\rfloor$:

| Note Index | Onset Time (`ms`) | Assigned Slot $\lfloor t/80\rfloor$ | Slot & Collision Status |
|---|---|---|---|
| `1` | `0.000` | Slot `0` | First note in slot `0` |
| `2` | `46.875` | Slot `0` | **Collision #1** (merges with note 1) |
| `3` | `93.750` | Slot `1` | Opens slot `1` |
| `4` | `140.625` | Slot `1` | **Collision #2** (merges with note 3) |
| `5` | `187.500` | Slot `2` | Opens slot `2` |
| `6` | `234.375` | Slot `2` | **Collision #3** (merges with note 5) |
| `7` | `281.250` | Slot `3` | Opens slot `3` |
| `8` | `328.125` | Slot `4` | Opens slot `4` |

All 8 notes land in **`0, 0, 1, 1, 2, 2, 3, 4`**, occupying just `5` distinct slots with `3` collisions (**`3 / 8 = 37.5%`** collapse)—whereas symbolic ABC/MIDI scores record pitch and subdivisions losslessly, motivating two-tier "symbolic/structural planner + flow-matching audio renderer" designs.

![Figure 42: Four-Minute Full-Song Key/Tempo Coherence Evolution & Structured Chorus Self-Similarity Matrix (Mechanism Simulation)](../figures_en/fig42_ch08_music_longform_drift.png)

**Three Steps to Read Figure 42 (Mechanism Simulation)**: (1) Left `(a)` samples coherence every 2 s across 0–240 s: unanchored local AR (red dotted) collapses to `0.084` by 240 s, 8-bar anchoring (blue dashed) stays within `0.687–0.910`, and global planning + chunked flow (green solid) holds `0.864–0.943`. (2) Right `(b)` plots a 6-section self-similarity matrix where shared chorus prototypes create symmetric off-diagonal blue blocks `(C1, C2)` and `(C2, C1)`. (3) Always test true chorus recall by ablating the planner on matched prompts alongside blind listening.

<a name="sec-8-2-2"></a>

### 8.2.2 Hybrid LM–DiT Pipeline & Active 2026-12 Full-Song Flagships

Anchored by open MIT leader **ACE-Step 1.5 / 1.5 XL**, full-song vocal + instrumental generators converge onto a four-stage split:

```text
[Lyrics + Style / Instrumentation Prompt]
  -> (1) Planner LM outputs BPM, key, duration, section outline & 5 Hz discrete structure codes
  -> (2) Combine style, vocal timbre & lyrics into a global song-wide temporal condition grid
  -> (3) Chunked 1D DiT runs OT-CFM on a 12.5 Hz latent grid (supporting Eq. 8-4 DAW inpainting)
  -> (4) 48 kHz stereo VAE decodes waveform -> stem balance, -14 LUFS loudness & mono-bass mastering
```

Five active full-song flagships as of **`2026-12-25`** follow, evaluated via `Meta Audiobox-Aesthetics` Production Quality `PQ` (1–10), `SongEval` (1–5), and lyric `PER` (full matrices including `MusicLM / MusicGen / JASCO / HeartMuLa / LeVo 2 / SongGen / StepAudio 3 Music` live in [`ecosystem.html`](../site_en/ecosystem.html) and [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md)):

| Representative System | Architecture & Scale | Same-Protocol Metrics & Licensing |
|---|---|---|
| **ACE-Step 1.5 / 1.5 XL (4B)** (`2602.00744` + 4B) | Planner LM + 12.5 Hz chunked DiT (XL scales DiT to 4B) + DAW inpainting | **MIT fully commercial open**; 1.5 paper logs `<2 s/song` on A100 (`<4 GiB` VRAM), `PQ 8.35`, `SongEval coherence 4.72` |
| **MiniMax-Music3** (`2026-08-13` open) | ~11B hybrid full-song backbone | `WildSongBench` 1-pass `SongBench 6.2830 / PQ 8.2825 / PER 0.0627`; community license `<$20M` annual rev |
| **YuE2** (`2609.33757`) | Single-backbone AR–NAR Mixture-of-Transformers (MoT) + symbolic score planner | `WildSongBench` 1-pass `SongBench 6.7316 / PER 0.0844`, `Bo8` `6.9632 / PQ 8.2714` (non-commercial weights) |
| **DiffRhythm 2** (`2510.22950`) | 5 Hz ultra-compressed 48 kHz music VAE + chunked CFM (no manual LRC) | RTX 4090 `25.6 s` (`RTF 0.213`); repo Apache-2.0, but **default style encoder depends on non-commercial `MuQ-MuLan-large`**—swap for commercial use |
| **Google Lyria 4 / Suno v6 (v6.1)** (Closed) | Enterprise collaborative song creation, stems & local repainting | `Lyria 4` (`2026-12-15`): 48 kHz stereo, 45 s–5 min, `$0.10/song` (SynthID watermarked); `Suno` active at `v6/v6.1` (`WildSongBench` reference row `Suno v5`: `6.8721 / PQ 8.1698 / PER 0.0810`) |

> **Sunset & Compliance Alert**: Google `lyria-realtime-exp` shut down permanently on `2026-12-15` upon `Lyria 4`'s launch; `SongBloom` was removed after upstream breakage and a mid-stream license shift from Apache-2.0 to MIT-NC. Full sunset logs live in [`ecosystem.html`](../site_en/ecosystem.html) and [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md).

**Three Post-Generation Mastering Passes**: Release-ready stereo output still benefits from three light steps: (1) **Stem balancing & local repainting**—split vocals, drums, bass, and harmony natively or via §8.4 SAM Audio to clean `200–500 Hz` mud with EQ and patch flawed bars via Eq. `(8-4)`; (2) **Loudness & true-peak headroom**—target `~-14 LUFS` integrated loudness and `-1.0 dBTP` ceiling (post-limiters cannot rescue transients already hard-clipped by excessive CFG); (3) **Sub-bass mono summing**—collapse stereo VAE energy below `120 Hz` to mono (`Mono Bass`) so phase cancellation never empties the low end on phone speakers.

> **§8.2 Failure Boundary**: Without global section anchors, open-loop AR tempo bias diverges linearly per Eq. `(8-6)`, drifting half a beat past 3 minutes; meanwhile, `5–12.5 Hz` grids suffer `12.5%–37.5%` onset collisions on fast 32nd-note passages, calling for symbolic score guidance or high-rate refinement.

---

<a name="sec-8-3"></a>

## 8.3 Video-to-Audio Foley (V2A) & Native Joint Audio-Visual Generation (JAVG)

Scoring silent video (**V2A**) and generating synchronized video and audio jointly from noise (**JAVG**) face a physical constraint far stricter than semantic accuracy: **millisecond-level cross-modal phase locking**.

<a name="sec-8-3-1"></a>

### 8.3.1 ITU-R Asymmetric Sync Window, Onset Cross-Correlation & Scaled-RoPE (Core Mechanisms 5 & 6)

**Physical Intuition**: Sound travels at `~343 m/s` in air, so watching a hammer strike 10 m away lets light arrive instantaneously while sound trails by `~29.2 ms`. Human brains expect slight audio lag yet reject hearing a crash *before* impact—giving **ITU-R BT.1359** a sharply **asymmetric** detectability window.

Using this book's unified signed audio-lead convention $\Delta_{\mathrm{AV}} = t_{\mathrm{video}} - t_{\mathrm{audio}}$ (**negative = audio late, positive = audio early**), the ITU-R BT.1359 detectability safe window is:

$$-125\ \mathrm{ms} \;\le\; \Delta_{\mathrm{AV}} = t_{\mathrm{video}} - t_{\mathrm{audio}} \;\le\; +45\ \mathrm{ms} \tag{8-7}$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $t_{\mathrm{video}},\ t_{\mathrm{audio}}$ | Input | Onset timestamp of the same physical event in video and audio | `ms` or `s` |
| $\Delta_{\mathrm{AV}}$ | Target | Signed ITU-R AV offset (negative = audio late, positive = early) | Detectable `[-125, +45] ms`; strict lip-sync EBU R37 `[-60, +40] ms` |
| $\tau_{\mathrm{lag}}$ | Convert | Audio-lag convention printed by cross-correlation scripts | Exact opposite sign: $\tau_{\mathrm{lag}} = -\Delta_{\mathrm{AV}} \in [-45, +125]\ \mathrm{ms}$ |

**30-Second 5-Frame Alignment Check**: On a `25 Hz` (`40 ms`/frame) 5-frame grid with visual impact at frame 1 and Foley onset at frame 3:

| Frame Index (`25 Hz`) | `0` (`0 ms`) | `1` (`40 ms`) | `2` (`80 ms`) | `3` (`120 ms`) | `4` (`160 ms`) |
|---|---|---|---|---|---|
| **Video impact $\mathbf{v}$** | `0` | **`1` (visual)** | `0` | `0` | `0` |
| **Audio onset $\mathbf{a}$** | `0` | `0` | `0` | **`1` (2 frames late)** | `0` |

Audio trails by 2 frames ($\Delta_{\mathrm{AV}}=40-120=\mathbf{-80\ \mathrm{ms}}$), passing `[-125, +45] ms`. Flipping the same `80 ms` to audio-early ($\Delta_{\mathrm{AV}}=+80\ \mathrm{ms}>+45\ \mathrm{ms}$) immediately feels broken—never report unsigned `|DeSync|` alone.

| International Broadcast Standard | Unified Offset $\Delta_{\mathrm{AV}}=t_{\mathrm{video}}-t_{\mathrm{audio}}$ | Equivalent Lag $\tau_{\mathrm{lag}}=-\Delta_{\mathrm{AV}}$ | Typical Application |
|---|---|---|---|
| **EBU R37 (Strict Lip Sync)** | **$[-60,\; +40]\ \mathrm{ms}$** | $[-40,\; +60]\ \mathrm{ms}$ | Close-up talking heads, crisp hard Foley |
| **ITU-R BT.1359-1 (Detectability)** | **$[-125,\; +45]\ \mathrm{ms}$** (Eq. `8-7`) | $[-45,\; +125]\ \mathrm{ms}$ | Broadcast TV and general V2A Foley |
| **ITU-R BT.1359-1 (Acceptability)** | **$[-185,\; +90]\ \mathrm{ms}$** | $[-90,\; +185]\ \mathrm{ms}$ | Wide-shot ambience and tolerant streaming |

Resampling spectral-flux audio onsets $a[\ell]$ and visual motion impacts $v[\ell]$ to a common rate $f_r$ (`100 Hz`), mean-centering, finding peak integer lag $k^*$ via normalized cross-correlation, and refining with 3-point parabolic interpolation recovers sub-frame offset $\delta^*$:

$$R[k] = \frac{\sum_{\ell} \tilde{v}[\ell]\,\tilde{a}[\ell + k]}{\|\tilde{\mathbf{v}}\|_2\,\|\tilde{\mathbf{a}}\|_2}, \qquad
\delta^* = \frac{R[k^* - 1] - R[k^* + 1]}{2\bigl(R[k^* - 1] - 2R[k^*] + R[k^* + 1]\bigr)}, \qquad
\hat{\Delta}_{\mathrm{AV}} = -\frac{k^* + \delta^*}{f_r} \times 1000\ \mathrm{ms} \tag{8-8}$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\tilde{v}[\ell],\ \tilde{a}[\ell]$ | Input | Mean-centered visual motion and audio onset envelopes at rate $f_r$ | Real sequences; zero-mean removes DC bias |
| $R[k],\ k^*$ | State | Normalized cross-correlation at lag $k$ and integer peak lag | $R[k]\in[-1,1]$; $k^*>0$ indicates audio lag |
| $\delta^*$ | Target | Sub-frame vertex offset from 3-point parabola fit | $\delta^*\in(-0.5, +0.5)$ frames |
| $\hat{\Delta}_{\mathrm{AV}}$ | Target | Signed ITU-R offset estimate (negated from lag convention) | `ms` (negative = audio late, positive = early) |

> **Parabolic Derivative Intuition & 3-Point Hand Check**: Fitting a downward parabola $y(x)=ax^2+bx+c$ through $(-1, R[k^*-1]),\ (0, R[k^*]),\ (+1, R[k^*+1])$ and setting $2ax+b=0$ locates the true vertex at $x=-b/(2a)$, giving $\delta^*$ in Eq. `(8-8)`. For `100 Hz` values $R[k^*-1]=0.80,\ R[k^*]=0.95,\ R[k^*+1]=0.86$, numerator is `0.80 - 0.86 = -0.06` and denominator is `2×(0.80 - 1.90 + 0.86) = -0.48`, yielding $\delta^* = -0.06/(-0.48) = \mathbf{+0.125}$ frames (`1.25 ms` right of $k^*$). `E08-10` achieves **`0.0112 ms`** max error across `{+80, +30, 0, -40, -120, -200} ms`. **Failure boundary**: periodic drums require search half-window `< half beat` to avoid cycle aliasing, and flat envelopes like rain require neural synchronizers such as Synchformer (`arXiv:2401.16423`).

**Scaled-RoPE Cross-Rate Phase Locking (Core Mechanism 6)**: Inside a joint Transformer, video latent frames run at $r_v \in \{8, 24, 25\}\ \mathrm{FPS}$ while audio latent frames run at $r_a \in \{21.5, 25, 43.07\}\ \mathrm{Hz}$. Sharing raw RoPE angular frequencies makes audio indices race ahead of video indices, drifting out of phase within seconds. Scaling audio frequencies by $r_v / r_a$ locks both clocks in two algebraic steps:

$$\begin{aligned}
\theta^{(\mathrm{aud})}\,r_a t_a &= \left(\theta^{(\mathrm{vid})}\cdot\frac{r_v}{r_a}\right) r_a t_a = \theta^{(\mathrm{vid})}\,r_v t_a, \\
\mathbf{R}\!\left(\theta^{(\mathrm{vid})}r_v t_v\right)^\top \mathbf{R}\!\left(\theta^{(\mathrm{vid})}r_v t_a\right) &= \mathbf{R}\!\left(\theta^{(\mathrm{vid})}\,r_v (t_a - t_v)\right)
\end{aligned}$$

Here step 1 cancels $r_a$ identically to put audio rotation on the video clock, and step 2 uses orthogonal rotation subtraction so inner products depend purely on physical lag $t_a - t_v$:

$$\theta_j^{(\mathrm{aud})} = \theta_j^{(\mathrm{vid})} \cdot \frac{r_v}{r_a} \implies \left\langle \mathbf{R}\!\left(\theta^{(\mathrm{vid})}\,r_v t_v\right)\mathbf{q}_{v,t_v},\; \mathbf{R}\!\left(\theta^{(\mathrm{aud})}\,r_a t_a\right)\mathbf{k}_{a,t_a} \right\rangle = \mathbf{q}_{v,t_v}^\top\,\mathbf{R}\!\left(\theta^{(\mathrm{vid})}\,r_v (t_a - t_v)\right)\mathbf{k}_{a,t_a} \tag{8-9}$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $r_v,\ r_a$ | Params | Video latent rate (`FPS`) and audio latent rate (`Hz`) | Positive reals (e.g., $r_v=25\ \mathrm{Hz},\ r_a=43.0664\ \mathrm{Hz}$) |
| $\theta_j^{(\mathrm{vid})},\ \theta_j^{(\mathrm{aud})}$ | Control | Video and audio angular frequencies for rotary pair $j$ | $\theta_j^{(\mathrm{vid})}=b^{-2j/D_{\mathrm{head}}}$; audio scaled by $r_v/r_a$ |
| $t_v,\ t_a$ | Index | Continuous physical seconds of video and audio frames | `s`; all spatial patches in frame $t_v$ share the same $t_v$ |
| $\mathbf{R}(\cdot)$ | Operator | Block-diagonal 2D orthogonal RoPE rotation matrix | Obeys $\mathbf{R}(\phi_v)^\top\mathbf{R}(\phi_a)=\mathbf{R}(\phi_a-\phi_v)$ |
| $\mathbf{q}_{v,t_v},\ \mathbf{k}_{a,t_a}$ | Input | Pre-rotation single-head video query and audio key vectors | $\in\mathbb{R}^{D_{\mathrm{head}}}$ |

> **30-Second Hand Check & Attention Sink Intuition**: At $t=2.0\ \mathrm{s}$, `24 FPS` video reaches frame 48 while `25 Hz` audio reaches frame 50; multiplying audio frequencies by $24/25=0.96$ rotates frame 50 by $50\times 0.96\theta=\mathbf{48\theta}$—exact phase lock (`E08-11` cuts `1.0 s` error at `25 vs 43.0664 Hz` from `3.0705 rad` to $10^{-15}\ \mathrm{rad}$). Extrapolating past training length still needs NTK/YaRN scaling.
>
> **How does an Attention Sink stop streaming drift?** Softmax forces attention weights at every step to sum to `1`, so when an audio frame has no relevant past context, leftover probability mass gets dumped onto early normal frames as noise. **OmniForcing** (`2603.11647`) prepends a zero-rotation, zero-value "acoustic wastebasket" slot (**Audio Sink Token**) that safely absorbs idle weight (`E08-11`: `74.08%` absorbed, dropping noise norm from `2.0799` to `0.5390`) without tainting real outputs.

![Figure 8-SVG: Cross-Frame-Rate Audio-Visual Scaled-RoPE Phase Locking & ITU-R Asymmetric Sync Window](../figures_en/svg/svg_ch08_scaled_rope_av.svg)

**Three Questions to Read Figure 8-SVG**:

1. **What does top panel `(a)` illustrate?** Using `24 fps` video (`41.7 ms`/frame) and `12.5 Hz` audio (`80.0 ms`/frame), scaling audio rotary frequencies by $24/12.5 = 1.92$ ($\theta_a = 1.92\,\theta_v$) locks `v6↔a3 (≈0.25 s)`, `v12↔a6 (≈0.50 s)`, and `v19↔a10 (≈0.80 s)` onto the exact same physical timestamps, eliminating cross-modal phase drift (see `E08-11` for the `25 Hz` vs. `43.07 Hz` numerical comparison).
2. **How does bottom panel `(b)` connect to `(a)`?** Scaled-RoPE is the **internal geometric mechanism** pinning clocks together; ITU-R BT.1359 (`[-125, +45] ms`) and EBU R37 (`[-60, +40] ms`) are the **external perceptual acceptance judge** ensuring outputs never breach the `+45 ms` early-audio cliff.
3. **What engineering takeaway does this prove?** Cross-modal sync comes from unified physical time coordinates plus signed window audits—not raw data scale alone (also inspect 3D grids in [Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en)).

![Figure 43: ITU-R BT.1359 & EBU R37 Asymmetric Sync Windows and Cross-Modal Onset Cross-Correlation Curves (Mechanism Simulation)](../figures_en/fig43_ch08_av_sync_offset_curve.png)

**Three Steps to Read Figure 43 & Audio Demo**: (1) Panel `(a)` shades `ITU-R BT.1359` and `EBU R37` safe bands: shared-clock joint generation (green dashed) stays well inside, while unaligned post-dubbing (orange) spills out. (2) Panel `(b)` peaks at `0 ms` when locked and shifts to `-120 ms` (brushing the `-125 ms` cliff) when delayed `120 ms`. (3) Listen to the two shared-gain WAVs from [`generate_ch08_audio.py`](../codes/chapters/ch08/examples/generate_ch08_audio.py) built from real CC0 African ceramic hand-drum impacts plus `2.6 kHz` visual beat ticks (lower volume first):

| Audio File (2.56 s, 16 kHz, Shared Gain `0.8722`) | RMS / Peak (dBFS) | Signed $\Delta_{\mathrm{AV}}$ | Listening Cue (Beats at `0.40 / 1.00 / 1.60 / 2.20 s`) |
|---|---|---|---|
| [`ch08_av_in_sync.wav`](../codes/chapters/ch08/audio/ch08_av_in_sync.wav) | $-23.81$ / $-1.41$ | **`-0.23 ms`** | `2.6 kHz` tick locks tightly onto real hand-drum impact as 4 crisp hits |
| [`ch08_av_desync_120ms.wav`](../codes/chapters/ch08/audio/ch08_av_desync_120ms.wav) | $-23.83$ / $-3.35$ | **`-120.31 ms`** | Hand-drum impact lags at `0.52 / 1.12 / 1.72 / 2.32 s`, producing clear double-hit drag |

<a name="sec-8-3-2"></a>

### 8.3.2 Synchronized V2A Foley Representative Matrix

Video Foley evolved from frozen T2A adapters (V2A-Mapper, FoleyCrafter, MultiFoley) to joint multimodal flow matching, CoT planning, and motion-tracked stereo. Frame-level sounding/silence controls such as [StemCue](https://arxiv.org/html/2612.17710v1) add fine-grained voiceover editing, while AudioX, Kling-Foley, and `Kling-Audio-Eval` reside in [`ecosystem.html`](../site_en/ecosystem.html):

| V2A Foley Representative | Core Sync & Generation Mechanism | Same-Protocol Metrics & Licensing |
|---|---|---|
| **MMAudio-L** (`2412.15322`, 1.03B) | MM-DiT OT-CFM + 8 FPS CLIP + 25 FPS Synchformer + Scaled-RoPE | `VGGSound`: `FD_PaSST 60.6`, `FD_PANNs 4.72`, `DeSync 0.442 s` (H100 `1.96 s`); MIT code / NC weights |
| **ThinkSound** (`2506.21448`, 1.30B) | MLLM CoT acoustic script planning + interactive flow DiT | Paper Table 1 (w/ CoT): `FD 34.56`, `MOS-Q 4.02`, `MOS-A 4.18` (`1.07 s`); non-commercial license |
| **HunyuanVideo-Foley** (`2508.16930`) | 48 kHz DAC-VAE + hybrid DiT + SigLIP-2 + ATST-Frame REPA | `Kling-Eval`: `FD_PANNs 6.07 / PQ 6.12 / DeSync 0.54 s`; `MovieGen MOS-T 4.15`; EU/UK/KR restricted, 100M MAU cap |
| **Mirelo SFX 2.1** (2026 Commercial) | Motion-tracked spatial stereo Foley + 10-min long-shot lock | Dialogue preservation, negative prompting & DAW stem export for film post-production |

<a name="sec-8-3-3"></a>

### 8.3.3 Native Joint Audio-Visual Diffusion (JAVG, Core Mechanism 7) & Active 2026-12 Flagships

**Physical Intuition**: Rendering silent video first blinds the video generator to dialogue cadence and impact acoustics, causing lip-sync and collision errors. **Native Joint Audio-Visual Generation (JAVG)** denoises 3D spatiotemporal video patches $\mathbf{z}^{(v)}$ and 1D audio frames $\mathbf{z}^{(a)}$ together from Gaussian noise inside one joint backbone so sight and sound co-evolve at every step.

Because 2 s of 3D video VAE holds `~2.7k` patches while 25 Hz audio holds just `50` frames (`~54×` token disparity) with different SNR decay rates, JAVG assigns isolated QKV/AdaLN-Zero weights and decoupled flow times $(\tau_v, \tau_a)$ while sharing Eq. `(8-9)` physical clocks for bidirectional attention:

$$\mathcal{L}_{\mathrm{JAVG}}(\theta) = \mathbb{E}_{\tau_v,\tau_a,\mathbf{z}_0,\mathbf{z}_1}\!\Big[\big\|\mathbf{v}_\theta^{(v)}(\mathbf{z}_{\tau_v}^{(v)}, \mathbf{z}_{\tau_a}^{(a)}, \tau_v, \tau_a, \mathbf{c}) - (\mathbf{z}_1^{(v)} - \mathbf{z}_0^{(v)})\big\|_2^2 + \lambda_a\,\big\|\mathbf{v}_\theta^{(a)}(\mathbf{z}_{\tau_v}^{(v)}, \mathbf{z}_{\tau_a}^{(a)}, \tau_v, \tau_a, \mathbf{c}) - (\mathbf{z}_1^{(a)} - \mathbf{z}_0^{(a)})\big\|_2^2\Big] \tag{8-10}$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\mathbf{z}_{\tau_v}^{(v)},\ \mathbf{z}_{\tau_a}^{(a)}$ | State | Independently interpolated 3D video patches and 1D audio frames | Video $(T_v H_v W_v)\times D_v$, audio $T_a\times D_a$ |
| $\tau_v,\ \tau_a$ | Control | Decoupled or shifted video and audio flow times | $\in [0, 1]$, balancing 3D visual redundancy vs. dense 1D audio |
| $\mathbf{v}_\theta^{(v)},\ \mathbf{v}_\theta^{(a)}$ | Target | Joint DiT predicted velocities under shared Scaled-RoPE | Regress straight targets $\mathbf{z}_1^{(v)}-\mathbf{z}_0^{(v)}$ and $\mathbf{z}_1^{(a)}-\mathbf{z}_0^{(a)}$ |
| $\lambda_a$ | Control | Audio loss weight preventing `~54×` more video tokens from drowning audio | Positive scalar; $\lambda_a=0$ reduces to silent video generation |

> **30-Second Compute & Limit Check**: Two seconds of `24 FPS` video compressed `8×` temporally gives 6 steps × $16\times 28=448$ patches = `2,688` tokens vs. `50` audio tokens (`53.76×` ratio). If all `2,688` video tokens and `50` audio tokens are pooled together into one sequence-wide sum (or divided uniformly by `2,738` total tokens) with $\lambda_a=1$, audio gradients make up only `50 / 2,738 ≈ 1.8%` and are drowned `~54×` by vision; losses must therefore be averaged independently per modality before applying $\lambda_a$. Limit: clamping $\mathbf{z}_1^{(v)}$ ($\tau_v\equiv 1$) and training only term 2 reduces Eq. `(8-10)` exactly to synchronized V2A Foley.

![Figure 114: Native Joint Audio-Visual Generation (JAVG): Heterogeneous Latents, Dual-Stream Phase-Locked DiT (ITU-R BT.1359) & Offline vs. Streaming Decoding](../figures_en/fig114_concept_joint_av_ltx2.png)

**Three Steps to Read Figure 114**: (1) Stage ① visualizes the `~54×` token ratio (`~2.7k` video vs. `50` audio). (2) Stage ② runs isolated QKV/AdaLN-Zero streams linked via Scaled-RoPE to hold outputs inside ITU-R tolerances. (3) Stage ③ contrasts offline bidirectional generation (LTX-2.5, OpenMOSS MOVA) with chunk-causal streaming distillation (OmniForcing: `~25 FPS` single-GPU throughput, `~0.7 s` first-chunk latency via Audio Sink Token).

**How do spatial patches align with 1D audio without face bounding boxes?** All spatial patches inside video frame $t_v$ share the same time coordinate $p_v=r_v t_v$ while varying only in spatial coordinates $(h,w)$. Cross-modal attention phase-locks audio frame $t_a$ exclusively against the time RoPE channels via Eq. `(8-9)`, naturally attending to moving lips or colliding objects at the exact physical millisecond without external face detectors.

Five active native JAVG flagships as of **`2026-12-25`** (earlier dual-tower `Ovi / JavisDiT++ / UniVerse-1` archived in [`ecosystem.html`](../site_en/ecosystem.html)):

| Active JAVG Representative | Joint Architecture & Sync | Capabilities, Licensing & Positioning |
|---|---|---|
| **Google Veo 3.1 / `gemini-omni-1.2-flash`** (Closed) | Unified spatiotemporal AV diffusion & native multimodal AV editing | `Veo 3.1`: 4K/48 kHz lip-synced dialogue & physical Foley; `gemini-omni-1.2-flash`: low-latency AV gen & editing |
| **Seedance 2.5 / Wan 3.0 / Kling 4.5 Preview** (Late-2026) | Unified multi-shot spatiotemporal AV trunks | Multi-shot continuity, multi-speaker dialogue & dynamic physical soundscapes |
| **Lightricks LTX-2.5** (`2026-08-11`, 22B + Gemma-4-12B) | Open unified T2AV/A2V DiT + 2-stage sync upscaling + FP8/NVFP4 | Deployable consumer-grade base; Apache-2.0 code, LTX-2.x community license free `<$10M` combined annual rev |
| **OpenMOSS MOVA** (32B MoE) | Sparse-MoE unified native AV diffusion DiT | **Apache-2.0 fully commercial open**, pairing large capacity with sparse active compute |
| **OmniForcing** (`2603.11647`) | Joint Self-Forcing chunk-causal distillation + zero-rotation Audio Sink | `~25 FPS` sustained on single GPU, `~0.7 s` prefix + first-chunk decode |

> **Sunset Notice**: `OpenAI Sora 2 / Pro` shut down permanently on `2026-09-24` with no direct API replacement and is excluded from active selection; lifecycle archive in [`ecosystem.html`](../site_en/ecosystem.html) and [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json).

> **§8.3 Failure Boundary**: **AV-Phys Bench** (`arXiv:2605.07061`) audits closed and open JAVG systems on 8 s clips, revealing sharp sync drops during abrupt scene/event transitions and capitulation to visual priors on **counter-physical prompts** (e.g., a feather hitting cotton producing a hammer clang); streaming sync drift past `10 s` still requires dedicated verification.

---

<a name="sec-8-4"></a>

## 8.4 Instruction Audio Editing & Prompted Separation (Deep Dive: Meta SAM Audio)

Post-production and agent front-ends often need surgical isolation—stripping a car horn from a street interview or extracting lead guitar from a full band mix. Between 2023 and 2026, separation evolved from discriminative time-frequency masks to generative multimodal dual-stem flow matching:

| Separation / Editing Line | Paradigm & Conditioning | Strengths & Bottlenecks |
|---|---|---|
| **AudioSep / CLAPSep** (`2308.05037` / `2402.17455`) | Discriminative CLAP text/multimodal query + complex-mask ResUNet | Fast, high phase fidelity; dense overlaps leave crosstalk or spectral holes |
| **AUDIT / AudioEditor** (`2304.00830` / `2409.12466`) | Instruction latent diffusion / training-free DDIM attention editing | Natural-language add/drop/replace; single-stem diffusion limits background fidelity |
| **FlowSep** (`2409.07614`) | Single-stem OT-CFM in Mel VAE latent space | Generative priors repair masked harmonics; no conservation invites tail loss or hallucinations |
| **Meta SAM Audio** (`2512.18099`) | 48 kHz DAC-VAE dual-stem OT-CFM + text/vision/span prompts | Explicit target + residual stems yield huge 6-domain gains; high offline rerank cost (SAM license) |

<a name="sec-8-4-1"></a>

### 8.4.1 Meta SAM Audio Anatomy & Dual-Stem Flow Matching (Core Mechanism 8)

**Physical Intuition**: A single-stem generative separator is like painting a cutout foreground without handing back the background—quiet tails vanish or extra artifacts creep in. **Meta SAM Audio** forces the DiT to synthesize **both target and residual stems** simultaneously so all mixture energy stays accounted for, following one clean wiring rule: **25 Hz frame-aligned cues (mixture, visual mask, time spans) concatenate along channels, while variable-length text injects via per-layer cross-attention**.

Removing DAC's discrete RVQ bottleneck, SAM Audio uses a continuous **48 kHz / 25 Hz DAC-VAE** (`1,920×` compression, `40 ms`/frame, `128d` per stem). Target $\mathbf{z}_{\mathrm{tgt}}$ and residual $\mathbf{z}_{\mathrm{res}}$ pack into `256d` $\mathbf{x}_1$, concatenated framewise with mixture $\mathbf{z}_{\mathrm{mix}}$ (`128d`), visual mask $\mathbf{c}_{\mathrm{vis}}$ (`64d`), and time-span anchors $\mathbf{c}_{\mathrm{span}}$ (`16d`, `+`/`<sil>`), plus per-layer T5-base cross-attention $\mathbf{c}_{\mathrm{text}}$ into DiT (open 500M / 1B / 3B) supervised by an early-middle Sound Event Detection (AED/SED, distinct from Chapter 4 ASR AED) alignment loss:

$$\begin{aligned}
\mathbf{x}_1 &= \bigl[\mathbf{z}_{\mathrm{tgt}} \;\|\; \mathbf{z}_{\mathrm{res}}\bigr] \in \mathbb{R}^{T \times 256}, \qquad
\mathbf{x}_\tau = (1 - \tau)\mathbf{x}_0 + \tau \mathbf{x}_1, \\
\mathcal{L}_{\mathrm{SAM\text{-}Audio}}(\theta) &= \mathbb{E}\!\Big[\big\|\mathbf{v}_\theta(\mathbf{x}_\tau, \tau \mid \mathbf{z}_{\mathrm{mix}}, \mathbf{c}_{\mathrm{text}}, \mathbf{c}_{\mathrm{vis}}, \mathbf{c}_{\mathrm{span}}) - (\mathbf{x}_1 - \mathbf{x}_0)\big\|_2^2\Big] + \lambda_{\mathrm{aux}}\,\mathcal{L}_{\mathrm{aux}}\!\bigl(\mathrm{MLP}_l(\mathbf{h}^{(l)}),\; \mathbf{f}_{\mathrm{AED}}\bigr)
\end{aligned} \tag{8-11}$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\mathbf{z}_{\mathrm{tgt}},\ \mathbf{z}_{\mathrm{res}}$ | Target | 25 Hz DAC-VAE target and residual stem latents | Each $\in \mathbb{R}^{T\times 128}$, packed into clean $\mathbf{x}_1\in\mathbb{R}^{T\times 256}$ |
| $\mathbf{x}_0,\ \mathbf{x}_\tau,\ \tau$ | State | Dual-stem Gaussian noise and interpolated state at $\tau\in[0,1]$ | $\mathbf{x}_0,\mathbf{x}_\tau\in\mathbb{R}^{T\times 256}$, regressing velocity $\mathbf{x}_1-\mathbf{x}_0$ |
| $\mathbf{v}_\theta(\cdot)$ | Model | Dual-stem DiT predicting `256d` joint velocity field | Takes `464d` concatenated frame stream + text cross-attention |
| $\mathbf{z}_{\mathrm{mix}},\ \mathbf{c}_{\mathrm{vis}},\ \mathbf{c}_{\mathrm{span}}$ | Input | Frame-aligned mix, SAM 2 visual mask, and time-span anchors | `128d`, `64d`, `16d`, concatenated with `256d` noise into `464d` |
| $\mathbf{c}_{\mathrm{text}}$ | Input | Frozen T5-base variable-length natural-language embeddings | Injected via per-layer Cross-Attention |
| $\mathbf{h}^{(l)},\ \mathrm{MLP}_l,\ \mathbf{f}_{\mathrm{AED}},\ \lambda_{\mathrm{aux}}$ | Control | Early-mid layer-$l$ state, projection head, AED/SED teacher & weight | Applied at blocks 2/4/6 during training only against drift |

**30-Second `464d` Block List & Midpoint NFE Check**: A `3.0 s` mix at `25 Hz` spans $T=75$ frames; two target spans `[0.4, 1.0] s` and `[1.8, 2.4] s` mark `15 + 15 = 30` active frames (`40.0%`). Five `25 Hz` streams stack into **`464d`** at the DiT entrance (`E08-15`; T5 text enters via cross-attention):

| Block | Concatenated Stream | Width | Physical Role |
|---|---|---|---|
| `1` | Noisy target stem (first half of $\mathbf{x}_\tau$) | `128d` | Target sound currently being denoised |
| `2` | Noisy residual stem (second half of $\mathbf{x}_\tau$) | `128d` | Companion background stem (`1+2 = 256d`) |
| `3` | Raw mixture latent $\mathbf{z}_{\mathrm{mix}}$ | `128d` | Full input mixture reference |
| `4` | Visual mask cue $\mathbf{c}_{\mathrm{vis}}$ | `64d` | SAM 2 + Meta PE visual stream at `25 Hz` |
| `5` | Time-span anchor $\mathbf{c}_{\mathrm{span}}$ | `16d` | Frame-level `+`/`<sil>` timestamp switches (total **`464d`**) |

Inference runs without CFG. Each candidate uses a **16-step second-order Midpoint ODE**: every step calls the network twice—once at the start to step halfway, then again at the midpoint for a sharper full-step slope—costing $16\times 2 = \mathbf{32\ \mathrm{NFE}}$/candidate (`37.8×` lower latent RMSE than 4-step Euler in `E08-13`), totaling **`256 NFE`** across default `k=8` reranking.

![Figure 115: Meta SAM Audio Unified Trimodal Separation Architecture: Multimodal Encoding, Dual-Stem Flow DiT & Dual Decoding + Reranking](../figures_en/fig115_concept_sam_audio_dual_stem.png)

**Three Steps to Read Figure 115**: (1) Left encodes `48 kHz` audio into `25 Hz` `z_mix` alongside optional visual masks, time spans, and T5 text. (2) Center packs four `25 Hz` streams into `464d` for dual-stem flow DiT while T5 enters every block via cross-attention. (3) Right splits the `256d` output into `48 kHz` target and residual stems, reranked across $k=8$ candidates by reference-free **SAJ + CLAP**.

| Conditioning Input | Front-End Encoder | Latent Spec & Alignment | DiT Injection Path |
|---|---|---|---|
| **Raw Mixture** | Frozen DAC-VAE encoder | $\mathbf{z}_{\mathrm{mix}}\in\mathbb{R}^{T\times 128}$ (exact 25 Hz aligned) | **Channel concat** with `256d` noisy dual stems |
| **Visual Object Mask** | Meta PE (with SAM 2 mask) | Resampled to 25 Hz $\mathbf{c}_{\mathrm{vis}}$ (`64d`) | **Channel concat** on 25 Hz grid |
| **Time-Span Anchors** | Frame-level span encoder | Start/end timestamps mapped to 25 Hz frame-level `+`/`<sil>` (`16d`) | **Channel concat** on 25 Hz grid |
| **Text Prompt** | Frozen T5-base | Variable-length token sequence $\mathbf{c}_{\mathrm{text}}$ | Per-layer **Cross-Attention** |

Three open DiT tiers (DiT trunk params only): `sam-audio-small` (~500M, 12L, `d=1536`, block 2 align), `sam-audio-base` (~1B, 16L, `d=2048`, block 4 align), and `sam-audio-large` (~3B, 22L, `d=2816`, block 6 align); per primary paper, attention head counts and external AED teacher weights are undisclosed.

<a name="sec-8-4-2"></a>

### 8.4.2 SI-SDR Stem Evaluation, Mix-Conservation Projection & Best-of-k Limits (Core Mechanism 9)

**Physical Intuition**: If a separator extracts spotless vocals at half volume, turning up the fader fixes it completely—so linear gain should not count as distortion. **Scale-Invariant Signal-to-Distortion Ratio (SI-SDR)** projects estimate $\hat{\mathbf{s}}$ orthogonally onto reference $\mathbf{s}$ to strip any non-zero gain $c \ne 0$, then compares aligned signal power against orthogonal residual power:

$$\alpha^* = \frac{\langle \hat{\mathbf{s}}, \mathbf{s} \rangle}{\|\mathbf{s}\|_2^2}, \qquad
\mathrm{SI\text{-}SDR}(\mathbf{s}, \hat{\mathbf{s}}) = 10\log_{10}\frac{\|\alpha^*\mathbf{s}\|_2^2}{\|\hat{\mathbf{s}} - \alpha^*\mathbf{s}\|_2^2}, \qquad
\mathrm{SI\text{-}SDR}(\mathbf{s}, c\hat{\mathbf{s}}) = \mathrm{SI\text{-}SDR}(\mathbf{s}, \hat{\mathbf{s}})\quad (c \ne 0) \tag{8-12}$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\mathbf{s},\ \hat{\mathbf{s}}$ | Input | Non-zero reference target waveform and estimated stem | $\in \mathbb{R}^{N}$, typically zero-meaned before scoring |
| $\alpha^*$ | State | Least-squares optimal projection scale minimizing $\Vert \hat{\mathbf{s}}-\alpha\mathbf{s}\Vert _2^2$ | Real scalar; $\alpha^*<0$ flags inverted polarity |
| $\hat{\mathbf{s}}-\alpha^*\mathbf{s}$ | Error | Orthogonal distortion component (crosstalk + artifacts) | $\in \mathbb{R}^{N}$, strictly orthogonal to $\alpha^*\mathbf{s}$ |
| $c$ | Check | Any non-zero real gain factor | $c^2$ cancels identically in numerator & denominator (`dB`) |

**Two-Step Proof of Orthogonal Projection & `1 ms @ 250 Hz` Collapse**: (1) **Why is $\alpha^*$ an orthogonal drop?** Minimize squared error $J(\alpha)$ with respect to $\alpha$:

$$J(\alpha) = \|\hat{\mathbf{s}} - \alpha\mathbf{s}\|_2^2 = \|\hat{\mathbf{s}}\|_2^2 - 2\alpha\langle\hat{\mathbf{s}},\mathbf{s}\rangle + \alpha^2\|\mathbf{s}\|_2^2 \;\Longrightarrow\; \frac{\mathrm{d}J}{\mathrm{d}\alpha}=0 \;\Longrightarrow\; \alpha^* = \frac{\langle\hat{\mathbf{s}},\mathbf{s}\rangle}{\|\mathbf{s}\|_2^2}$$

Here $\alpha^*\mathbf{s}$ is geometrically the foot of the perpendicular dropped from $\hat{\mathbf{s}}$ onto reference line $\mathbf{s}$, leaving error $\hat{\mathbf{s}}-\alpha^*\mathbf{s}$ strictly orthogonal. (2) **Why does a `1 ms` phase shift break SI-SDR?** Expand shifted pure tone $\hat{s}(t)=\cos(\omega t+\phi)$ against $s(t)=\cos(\omega t)$ and plug in `250 Hz` (period $T=1/250=4\ \mathrm{ms}$):

$$\begin{aligned}
\hat{s}(t) &= \cos(\omega t + \phi) = \underbrace{\cos\phi\,\cos(\omega t)}_{s_\parallel = \alpha^* s} - \underbrace{\sin\phi\,\sin(\omega t)}_{e_\perp} \;\Longrightarrow\; \mathrm{SI\text{-}SDR} = 10\log_{10}\!\left(\frac{\cos^2\phi}{\sin^2\phi}\right) = 10\log_{10}\!\left(\cot^2\phi\right), \\
\Delta t &= 1\ \mathrm{ms} = \frac{1}{4}\,T_{250\mathrm{Hz}} \;\Longrightarrow\; \phi = \frac{\pi}{2} \;\Longrightarrow\; \cot^2\!\left(\frac{\pi}{2}\right) = 0 \;\Longrightarrow\; \mathrm{SI\text{-}SDR} = -\infty\ \mathrm{dB}
\end{aligned}$$

Here step 1 uses orthogonality and equal energy of $\cos(\omega t)$ and $\sin(\omega t)$, and step 2 shows a tiny `1 ms` lag is a full quarter-period ($\pi/2$) at `250 Hz`, zeroing the aligned projection. Moreover, while `E08-14` confirms `0.0 dB` change under `3.7×` scaling, full polarity inversion ($c=-1$) also leaves $(\alpha')^2=(-\alpha^*)^2$ untouched yet cancels on remix—always check $\alpha^*>0$. That is why generative separators rely on reference-free perceptual judge **SAJ** (SAM Audio Judge, Meta's 1–5 automatic quality/adherence scorer) plus human listening score **OVR** (Overall, 1–5 scale).

![Figure 8-SVG-2 SI-SDR Orthogonal Projection and 250 Hz Phase-Shift Trap](../figures_en/svg/svg_ch08_sisdr_phase_trap.svg)

**Two Questions to Read Figure 8-SVG-2**:

1. **How does the left panel prove scale invariance geometrically?** Dropping a perpendicular from $\hat{\mathbf{s}}$ onto $\mathbf{s}$ splits it into aligned component $\alpha^*\mathbf{s}$ and orthogonal error $\mathbf{e}_\perp=\hat{\mathbf{s}}-\alpha^*\mathbf{s}$; scaling $\hat{\mathbf{s}}$ by any non-zero $c$ scales the right triangle uniformly, preserving angle $\theta$ and $\cot^2\theta$ identically.
2. **Why does the right panel show a `1 ms` lag crashing `250 Hz` SI-SDR to $-\infty\ \mathrm{dB}$?** A `250 Hz` sine repeats every `4 ms`, so `1 ms` is a full quarter-cycle ($\phi=\pi/2$)—lining peaks up with zero crossings so vectors become $90^\circ$ orthogonal even though both tracks sound indistinguishable.

**Dual-Stem Mix-Conservation Projection & Best-of-$k$ Reranking**: Let residual $\mathbf{e}_{\mathrm{cons}}=\mathbf{x}_{\mathrm{mix}}-(\hat{\mathbf{s}}_{\mathrm{tgt}}+\hat{\mathbf{s}}_{\mathrm{res}})$. When film mastering requires exact null-test mix reconstruction with edits $\delta_1+\delta_2=\mathbf{e}_{\mathrm{cons}}$, the elementary inequality $a^2+b^2\ge\frac{1}{2}(a+b)^2$ proves that splitting the residual 50/50 uniquely minimizes total squared edit energy:

$$\tilde{\mathbf{s}}_{\mathrm{tgt}} = \hat{\mathbf{s}}_{\mathrm{tgt}} + \frac{1}{2}\mathbf{e}_{\mathrm{cons}}, \qquad
\tilde{\mathbf{s}}_{\mathrm{res}} = \hat{\mathbf{s}}_{\mathrm{res}} + \frac{1}{2}\mathbf{e}_{\mathrm{cons}} \implies \tilde{\mathbf{s}}_{\mathrm{tgt}} + \tilde{\mathbf{s}}_{\mathrm{res}} \equiv \mathbf{x}_{\mathrm{mix}} \tag{8-13}$$

> **Symbol Gloss & Mini Hand Check**: $\mathbf{e}_{\mathrm{cons}}\in\mathbb{R}^N$ is the discrepancy between original mix $\mathbf{x}_{\mathrm{mix}}$ and summed stems. For one sample with $x_{\mathrm{mix}}=10$, $\hat{s}_{\mathrm{tgt}}=6$, and $\hat{s}_{\mathrm{res}}=2$ (gap $e_{\mathrm{cons}}=+2$), splitting `+1` to each stem gives $\tilde{s}_{\mathrm{tgt}}=7,\ \tilde{s}_{\mathrm{res}}=3$ (exact sum `10`) with squared cost $1^2+1^2=2 < 2^2+0^2=4$. `E08-14` cuts `9.85%` error to machine zero $6.71\times 10^{-17}$ while holding `+15.61 dB` SI-SDRi (though half of residual-stem error transfers into target).

For $k$ random ODE draws with true quality $Q_j$ (std $\sigma_Q$) correlated at $\rho\in[0,1]$ with reranker score $S_j$ (CLAP + SAJ), selecting $j^*=\arg\max_j S_j$ yields sublinear logarithmic expected gain:

$$\Delta Q_{\mathrm{Bo}k} = \mathbb{E}\!\left[Q_{j^*} - \bar{Q}\right] \approx \rho\,\sigma_Q\,\mathbb{E}\!\left[\max_{1 \le j \le k} Z_j\right] \tag{8-14}$$

> **Symbol Gloss**: $\bar{Q}=\mathbb{E}[Q_j]$ is single-draw mean quality; $\rho$ is judge–human correlation; $\sigma_Q$ is quality spread; i.i.d. standard normals $Z_j\sim\mathcal{N}(0,1)$ grow slowly as $\sim\sqrt{2\ln k}$. The table below maps compute vs. gain across $k\in\{1,2,4,8,16\}$, locating the **`k = 8` sweet spot**:

| Candidates $k$ | Total NFE (`32k`) | Expected Peak $\mathbb{E}[\max Z_j]$ | `E08-16` Calibrated Gain | Cost-Benefit Verdict |
|---|---|---|---|---|
| `1` | `32` | `0.0000` | `0.000 dB` | Baseline single draw; occasional artifacts |
| `2` | `64` | `0.5642` | `+1.459 dB` | Largest marginal jump from first doubling |
| `4` | `128` | `1.0294` | `+2.064 dB` | Steady quality climb at moderate cost |
| **`8` (default knee)** | **`256`** | **`1.4237`** | **`+2.902 dB`** | Golden balance of quality and compute |
| `16` | `512` (`2×` cost) | `1.7661` (`+0.34` only) | Diminishing (`+0.62` sim units in Fig. 44b) | Doubles compute for slim audible gain |

Under an uncalibrated OOD judge ($\rho=0$), theoretical gain drops to `0.0 dB` (`+0.29 dB` noise in `E08-16`), wasting `8×` compute.

![Figure 44: Meta SAM Audio Six-Domain Text-Prompted Separation SAJ/OVR Scores & Test-Time Best-of-k Diminishing Returns](../figures_en/fig44_ch08_sam_audio_stem_snr.png)

**Three Steps to Read Figure 44 & Four-Stem Listening Demo**: (1) Left `(a)` quotes Paper Table 10 6-domain means (1–5 scale): FlowSep `SAJ 2.27 / OVR 2.42`, AudioSep `2.67 / 2.85`, dual-stem SAM Audio **`SAJ 4.52 / OVR 4.09`**. (2) Right `(b)` pinpoints `k=8` (`256 NFE`) as the cost-benefit knee—doubling to `k=16` (`512 NFE`) adds only `0.62` sim units. (3) Audition the four shared-gain WAVs from [`generate_ch08_audio.py`](../codes/chapters/ch08/examples/generate_ch08_audio.py) built from real CC0 Bach grand piano and African ceramic hand-drum masters (lower volume first):

| Audio Clip (16 kHz, Shared Gain `0.8596`) | RMS / Peak (dBFS) | Target `SI-SDR` | Separation Audit Cue |
|---|---|---|---|
| [`ch08_chord_target.wav`](../codes/chapters/ch08/audio/ch08_chord_target.wav) | $-16.21$ / $-3.74$ | Reference anchor | Clean real CC0 Bach grand piano passage (target stem) |
| [`ch08_percussion_residual.wav`](../codes/chapters/ch08/audio/ch08_percussion_residual.wav) | $-17.79$ / $-2.64$ | Background interferer | Real CC0 African ceramic hand-drum percussion (residual stem) |
| [`ch08_mixture_sum.wav`](../codes/chapters/ch08/audio/ch08_mixture_sum.wav) | $-13.88$ / $-1.11$ | $+1.649\ \mathrm{dB}$ | Exact linear physical mix; low hand-drum transients mask piano overtones |
| [`ch08_sam_separated_target.wav`](../codes/chapters/ch08/audio/ch08_sam_separated_target.wav) | $-16.53$ / $-3.93$ | **`+16.693 dB`** | Dual-stem consistent soft-Wiener separation: **`SI-SDRi +15.044 dB`**, `0.43%` (`0.004329`) residual bleed, `0.0` conservation error |

> **Cross-Chapter Bridge & Evaluation Note**: Open-vocabulary prompted separation (SAM Audio / AudioSep) targets offline post-production; low-latency real-time denoising, blind source separation, and universal speech restoration (MossFormer2, AnyEnhance, UniPASE) belong to [Chapter 18 §18.2](18_spatial-array-enhancement-bridge.md#sec-18-2). Furthermore, a [language-queried separation study](https://arxiv.org/html/2612.22063v1) stresses decoupling *audio clarity* from *prompt adherence* (e.g., cleanly extracting a phone ring when asked for a doorbell), checking phase when references exist and never substituting reference-free SAJ or Audiobox-Aesthetics for blind listening.

> **§8.4 Failure Boundary**: SAM Audio's default `k=8` × 16-step Midpoint costs `256 NFE`—strictly offline post-production, unsuitable for `<50 ms` live call denoising; when the reference-free judge fails OOD ($\rho \to 0$), larger $k$ amplifies judge bias into distorted picks.

---

<a name="sec-8-5"></a>

## 8.5 Failure-Boundary Summary & 16 Zero-GPU Exercises (E08-01 – E08-16)

<a name="sec-8-5-1"></a>

### 8.5.1 Chapter-Wide Mechanism Failure-Boundary Matrix

| Mechanism Module | Valid Regime | Falsifiable One-Line Failure Boundary | Engineering Remedy / Alternative |
|---|---|---|---|
| **AdaLN-Zero + OT-CFM + Dual-CFG** | `10–25` step broadband SFX & music | Single CFG $w_{\mathrm{cfg}}>7$ or Dual-CFG $w_1+w_2>9$ triggers VAE clipping; >3 overlapping events drop/swap | Keep $w_1+w_2\le 9$; add CoT scripts or timestamps; check licenses in [`ecosystem.html`](../site_en/ecosystem.html) |
| **Open-Loop AR Full-Song LM** | Lyric-focused short/medium passages | Unanchored tempo bias diverges linearly per Eq. `(8-6)`, derailing past 3 min | Use hybrid LM+DiT or symbolic planner (ACE-Step 1.5 XL / MiniMax-Music3 / YuE2); audit DiffRhythm 2 deps |
| **V2A / JAVG Cross-Rate Sync** | Single-shot clear AV sync & Foley | `160 BPM` 32nd notes collide `37.5%` on `12.5 Hz`; counter-physical prompts bow to visual priors | Pair 25 FPS Synchformer + REPA + Scaled-RoPE & Audio Sink; avoid sunset APIs |
| **Dual-Stem Flow Separation (SAM Audio)** | Offline trimodal high-precision stems | `Best-of-8` (`256 NFE`) cannot stream live; phase shifts break raw SI-SDR; $\rho\to 0$ breaks reranking | Route live denoising to [Ch. 18 §18.2](18_spatial-array-enhancement-bridge.md#sec-18-2); add Eq. `(8-13)` projection + SAJ + blind test |

<a name="sec-8-5-2"></a>

### 8.5.2 16 Zero-GPU Exercises (5 Core Inline + 11 Extended in Drawer)

All 16 deterministic pure-NumPy labs run in `< 0.1 s` from the repository root:

```bash
.venv/bin/python -m codes.chapters.ch08.chapter08_experiments
.venv/bin/python -m codes.chapters.ch08.examples.generate_ch08_audio --check
```

The **5 core exercises** (`E08-01`, `E08-05`, `E08-08`, `E08-10`, `E08-14`) appear inline, with the remaining **11 extended exercises** inside the collapsible drawer below:

| Tier | Exercise IDs | Format | Core Learning Goal |
|---|---|---|---|
| **Tier 1: Warm-Up Hand Calc** | `E08-02`, `E08-05`, `E08-09`, `E08-12`, `E08-15` | 5-min paper | $v$-pred inversion, Dual-CFG, collisions, closed FAD, 464d concat |
| **Tier 2: Core Derivations** | `E08-04`, `E08-08`, `E08-10`, `E08-13` | Math & budgets | Timing disambiguation, song drift, ITU-R xcorr, 32/256 NFE |
| **Tier 3: Zero-GPU Labs** | `E08-01`, `E08-03`, `E08-06`, `E08-07` | NumPy verify | AdaLN-Zero Jacobian, OT-CFM curvature, inpainting, REPA grad |
| **Tier 4 ★: Frontier Labs** | `E08-11`, `E08-14`, `E08-16` | AV & separation | Scaled-RoPE + Audio Sink, SI-SDR conservation, Best-of-$k$ |

<a id="e08-01"></a>

#### E08-01 `[Core · Lab]`: DiT AdaLN-Zero Identity Initialization & Non-Zero Modulation

Using Eqs. `(8-1)`–`(8-2)`: (1) prove for $\mathbf{h}=(1.0, 3.0)^\top$ that $\mathbf{W}_{\mathrm{mod}}=\mathbf{0}, \mathbf{b}_{\mathrm{mod}}=\mathbf{0}$ yields exact $\mathbf{Z}=\mathbf{X}$ and $\partial\mathbf{Z}/\partial\mathbf{X}=\mathbf{I}$; (2) run `chapter08_experiments.py` on $4\times 8$ latents (seed `801`, $\tau=0.35$) to check zero-init error, $8\times 8$ Jacobian error, and post-activation $\|\boldsymbol{\alpha}_1\|_2$ and $\|\mathbf{Z}-\mathbf{X}\|_2$ (`std=0.25`).

<details>
<summary>Hints and Solution</summary>

- **Hint**: Zero-init zeroes all six vectors so both gates $\boldsymbol{\alpha}_1=\boldsymbol{\alpha}_2=\mathbf{0}$ stay closed while $(1+\boldsymbol{\gamma})$ keeps step-0 gate gradients non-zero.
- **Key Step**: $\mathbf{Y}=\mathbf{X}+\mathbf{0}=\mathbf{X}$ and $\mathbf{Z}=\mathbf{Y}+\mathbf{0}=\mathbf{X}$, making the input–output Jacobian identically $\mathbf{I}$.
- **Final Answer**: Zero-init max error is **`0.0`**, finite-difference Jacobian deviation is **`1.4e-10`**; active modulation gives $\|\boldsymbol{\alpha}_1\|_2 = \mathbf{0.410798}$ and displacement $\|\mathbf{Z}-\mathbf{X}\|_2 = \mathbf{1.791313}$.

</details>

<a id="e08-05"></a>

#### E08-05 `[Core · Paper]`: Dual-CFG Velocity Decomposition, Collapse & Clipping Ceiling

Given $\mathbf{v}(\varnothing,\varnothing)=(0.2,-0.1,0.15,0.05)^\top$, $\mathbf{v}(\mathbf{c}_1,\varnothing)=(0.8,0.3,0.15,-0.05)^\top$, and $\mathbf{v}(\mathbf{c}_1,\mathbf{c}_2)=(0.9,0.4,0.85,0.55)^\top$: (1) compute $\Delta\mathbf{v}_1,\Delta\mathbf{v}_2$, verify exact collapse to single CFG at $w_1=w_2=4.0$, and state the NFE multiplier; (2) fixing $w_1=3.0$ and clip radius `3.5`, compute clipping overflow $\max(0,\|\tilde{\mathbf{v}}\|_2-3.5)$ at $w_2\in\{1.0, 3.0, 6.0, 10.0\}$.

<details>
<summary>Hints and Solution</summary>

- **Hint**: Expanding Chapter 5 Eq. `(5-16)` cancels intermediate terms at $w_1=w_2$; Dual-CFG runs 3 passes instead of 2.
- **Key Step**: $\Delta\mathbf{v}_1=(0.6,0.4,0.0,-0.1)^\top$, $\Delta\mathbf{v}_2=(0.1,0.1,0.7,0.6)^\top$; collapse error `4.44e-16`, NFE multiplier **`1.5×`**.
- **Final Answer**: From base $(2.0,1.1,0.15,-0.25)^\top$, clipping overflows are **`0.000000`**, **`0.336014`**, **`2.808328`**, and **`6.379018`** (matching Fig. 40).

</details>

<a id="e08-08"></a>

#### E08-08 `[Core · Derivation]`: Four-Minute Song Frame Budget & 96-Bar Tempo Drift

For a $D=240\ \mathrm{s}$, `120 BPM` `4/4` song: (1) compute Eq. `(8-6)` sequence budgets for MusicGen (`50 Hz × 4`), Stable Audio 2 (`21.5 Hz`), HeartCodec (`12.5 Hz`), and DiffRhythm 2 (`5 Hz`); (2) at $\mu_{\mathrm{bias}}=2.5\ \mathrm{ms}, \sigma_{\mathrm{jit}}=14.0\ \mathrm{ms}$, compute bar $b=96$ theoretical RMS drift and compare with 64-run Monte Carlo outputs.

<details>
<summary>Hints and Solution</summary>

- **Hint**: Systematic bias squares as $b^2\mu_{\mathrm{bias}}^2$ while random variance scales linearly as $b\sigma_{\mathrm{jit}}^2$.
- **Key Step**: Sequence lengths are **`48,000`**, **`5,160`**, **`3,000`**, and **`1,200`** (`40×` compression from MusicGen to DiffRhythm 2).
- **Final Answer**: Theoretical RMS drift is $\sqrt{(96\times 2.5)^2 + 96\times 14^2} \approx \mathbf{276.43\ \mathrm{ms}}$; 64 runs measure **`262.61 ms`** open-loop AR (`> 250 ms` half-beat), **`24.78 ms`** with 8-bar anchors, and **`12.33 ms`** under hybrid LM+DiT (`>21×` smaller).

</details>

<a id="e08-10"></a>

#### E08-10 `[Core · Derivation]`: ITU-R Asymmetric Sync Window & Sub-Frame Parabolic Cross-Correlation

Inject six signed ITU-R offsets $\Delta_{\mathrm{AV}}\in\{+80, +30, 0, -40, -120, -200\}\ \mathrm{ms}$ on a `100 Hz`, `3.0 s` grid (script takes $\tau_{\mathrm{lag}}=-\Delta_{\mathrm{AV}}$): (1) classify pass/fail under Eq. `(8-7)`; (2) verify max estimation error of Eq. `(8-8)` 3-point parabolic refinement.

<details>
<summary>Hints and Solution</summary>

- **Hint**: Negative = audio late (tolerant down to `-125 ms`); positive = audio early (strict ceiling `+45 ms`).
- **Key Step**: `+30, 0, -40, -120 ms` pass; **`+80 ms`** (too early past `+45 ms`) and **`-200 ms`** (too late past `-125 ms`) fail.
- **Final Answer**: `E08-10` achieves **`0.0112 ms`** max absolute error across all 6 cases, catching early-audio failures hidden by unsigned `|DeSync|`.

</details>

<a id="e08-14"></a>

#### E08-14 `[Challenge ★ · Core Lab]`: Dual-Stem Mix-Conservation Projection & SI-SDR Scale Invariance

On `16 kHz` synthetic mix (`2,048` samples, seed `814`): (1) prove Eq. `(8-13)` guarantees $\tilde{\mathbf{s}}_{\mathrm{tgt}}+\tilde{\mathbf{s}}_{\mathrm{res}}\equiv\mathbf{x}_{\mathrm{mix}}$ with minimum squared edit energy; (2) verify `3.7×` SI-SDR invariance, pre/post conservation error, SI-SDRi gain, and the $c=-1$ polarity blind spot.

<details>
<summary>Hints and Solution</summary>

- **Hint**: Equal split meets Cauchy–Schwarz $a^2+b^2\ge\frac{1}{2}(a+b)^2$; in Eq. `(8-12)`, $c=-1$ leaves $(\alpha')^2=(-\alpha^*)^2$ unchanged.
- **Key Step**: $\tilde{\mathbf{s}}_{\mathrm{tgt}}+\tilde{\mathbf{s}}_{\mathrm{res}} = \hat{\mathbf{s}}_{\mathrm{tgt}}+\hat{\mathbf{s}}_{\mathrm{res}}+\mathbf{e}_{\mathrm{cons}} \equiv \mathbf{x}_{\mathrm{mix}}$; `3.7×` scaling changes SI-SDR by **`0.0 dB`**.
- **Final Answer**: Relative conservation error drops from **`0.098479`** (`9.85%`) to **`6.71e-17`**; target SI-SDR improves from `1.007 dB` to **`16.618 dB`** (**`SI-SDRi = +15.611 dB`**); always check $\alpha^*>0$ to catch $c=-1$ inversion.

</details>

<details>
<summary>Extended Exercises: Remaining 11 Hand Calculations and Zero-GPU Labs (E08-02 to E08-04, E08-06 to E08-07, E08-09, E08-11 to E08-13, E08-15 to E08-16)</summary>

<a id="e08-02"></a>

#### E08-02 `[Warm-Up · Paper]`: Exact $v$-Prediction Inversion & Ultra-Low-SNR Stability

Under $\alpha_\tau=\sin(\frac{\pi}{2}\tau)$, $\sigma_\tau=\cos(\frac{\pi}{2}\tau)$ for $\mathbf{z}_1=(1.2,-0.8,0.5,-1.5)^\top$ and $\boldsymbol{\epsilon}=(-0.4,0.9,-1.1,0.7)^\top$: (1) compute $\mathrm{SNR}(\tau)$ at $\tau\in\{0.05, 0.50, 0.95\}$; (2) compare $\epsilon$-pred vs. Eq. `(8-3)` $v$-pred error amplification at $\tau=0.05$.

- **Solution**: SNRs are **`-22.08 dB`**, **`0.0 dB`**, **`+22.08 dB`**; max reconstruction error is **`2.22e-16`**; at $\tau=0.05$, $\epsilon$-pred amplifies error `12.7062×` vs. $v$-pred's `0.9969×` (ratio $1/\alpha_\tau\approx 12.7455$).

<a id="e08-03"></a>

#### E08-03 `[Lab · Zero-GPU]`: OT-CFM Straight Flow vs. Curved VP Curvature & ODE Error

Compare straight OT-CFM against curved VP on $\mathbf{z}_0=(1.0,0.0,-0.8,0.6)^\top$, $\mathbf{z}_1=(-0.5,1.2,0.9,-0.4)^\top$ with feedback field $\mathbf{v}(\mathbf{z},\tau)=\dot{\mathbf{z}}_*(\tau)+0.35(\mathbf{z}-\mathbf{z}_*(\tau))$ over `1, 4, 16` Euler/RK2 steps.

- **Solution**: OT-CFM has tortuosity `1.0`, curvature `0.0`, and `0.0` 1-step Euler error; curved VP has tortuosity **`1.026693`** and curvature **`0.462397`**, giving **`0.289519`** (4 Euler), **`0.020367`** (4 Midpoint, `14.2×` better), and **`0.001392`** (16 Midpoint, $O(h^2)$).

<a id="e08-04"></a>

#### E08-04 `[Core · Derivation]`: Stable Audio Timing Embedding Section Disambiguation

Encode four 10 s windows with a 32D Fourier timing encoder: intro `(0, 180)`, chorus `(60, 180)`, outro `(170, 180)`, and standalone SFX `(0, 10)`. Compute end progress and cosine similarities.

- **Solution**: End progress is **`0.0556`**, **`0.3889`**, **`1.0000`**, **`1.0000`**; embedding cosines are **`0.3009`** (intro vs. outro), **`0.4950`** (intro vs. SFX), and **`0.0614`** (chorus vs. outro).

<a id="e08-06"></a>

#### E08-06 `[Lab · Zero-GPU]`: Masked ODE Audio Inpainting (DAW Local Repair)

Mask frames `[10, 22)` of a $32\times 6$ sinusoidal sequence, clamp context via Eq. `(8-4)`, and run 16-step Midpoint relaxation toward boundary frames 9 and 22 (seed `806`).

- **Solution**: All 20 preserved frames hold **`0.0`** error; 16-step Midpoint hits **`0.000303`** integration RMSE vs. $h+(z_0-h)/e$ and **`0.694878`** vs. hidden ground truth, smoothing seam 9→10 from `1.5171` to `1.4831`.

<a id="e08-07"></a>

#### E08-07 `[Lab · Zero-GPU]`: REPA Intermediate Alignment Loss & Analytic Gradient Check

Evaluate Eq. `(8-5)` on $24\times 10$ student and $24\times 8$ frozen teacher features (seed `807`), verifying `(2, 5)` finite-difference gradient and 60-step (`lr=0.5`) mean cosine progress.

- **Solution**: Tangent gradient matches central difference to **`1.14e-11`**; mean cosine climbs from **`0.041993`** to **`0.584331`** over 60 steps (`16` overshoots under fixed large step due to $1/\|\mathbf{p}_t\|_2$ curvature).

<a id="e08-09"></a>

#### E08-09 `[Warm-Up · Paper]`: Symbolic Exact Intervals vs. 12.5 Hz Rapid-Note Frame Collisions

Compute onset spacing (IOI), distinct frame count, and collision ratio for 8 consecutive 32nd notes at `160 BPM` quantized onto a `12.5 Hz` (`80 ms`) grid.

- **Solution**: Quarter / 16th / 32nd IOIs are **`375.0 ms`**, **`93.75 ms`**, **`46.875 ms`**; the 8 notes collapse onto frames `0, 0, 1, 1, 2, 2, 3, 4` (**`5`** slots, **`37.5%`** collision), while MIDI `(60, 64, 67)` stores `[4, 7]` semitones losslessly.

<a id="e08-11"></a>

#### E08-11 `[Challenge ★ · Lab]`: Cross-Rate Scaled-RoPE Phase Locking & Audio Sink Token

(1) Compute Eq. `(8-9)` scale factor and `1.0 s / 3.5 s` phase errors for $r_v=25\ \mathrm{Hz}, r_a=43.06640625\ \mathrm{Hz}$; (2) verify zero-rotation Audio Sink absorption on 4 queries and 12 noisy keys (seed `811`).

- **Solution**: Scale $r_v/r_a\approx\mathbf{0.5805}$ drops `1.0 s` error from **`3.0705 rad`** to **`1.78e-15 rad`** (`7.11e-15 rad` at `3.5 s`); Audio Sink absorbs **`74.08%`** excess attention, cutting noise norm from **`2.0799`** to **`0.5390`**.

<a id="e08-12"></a>

#### E08-12 `[Warm-Up · Paper]`: Metrics Box #3 — Closed-Form Gaussian FAD & CLAP Cosine

Compute closed-form FAD between $\mathcal{N}(\mathbf{0}, \mathrm{diag}(1.0, 0.64, 0.25, 0.16))$ and $\mathcal{N}((0.5,-0.3,0.2,0.1)^\top, \mathrm{diag}(1.44, 0.81, 0.36, 0.25))$, plus CLAP cosines of $(0.8, 0.5, 0.2, -0.1)^\top$ against matched `(0.75, 0.55, 0.25, -0.05)` and mismatched `(-0.4, 0.1, 0.7, 0.6)`.

- **Solution**: Mean squared diff `0.39` + std squared diff `0.07` = **`FAD = 0.460000`** (subtract stds, not variances); CLAP cosines are **`0.9947`** (match) and **`-0.1940`** (mismatch).

<a id="e08-13"></a>

#### E08-13 `[Core · Derivation]`: Meta SAM Audio DAC-VAE Dual-Stem Packing & 16-Step Midpoint ODE

For 48 kHz / 25 Hz dual 128d stems: (1) find compression ratio, frame step, 1 s packed shape, and CFG-free 16-step Midpoint NFE for 1 draw and `Best-of-8`; (2) compare 4-step Euler vs. 16-step Midpoint latent RMSE.

- **Solution**: **`1,920×`** compression, **`40.0 ms`** frame, 1 s shape **`(25, 256)`**, `32 NFE`/draw, **`256 NFE`** for `Best-of-8`; latent RMSE drops `37.8×` from **`0.021608`** (4 Euler) to **`0.000571`** (16 Midpoint).

<a id="e08-15"></a>

#### E08-15 `[Warm-Up · Paper]`: SAM Audio Frame-Level Time-Span Anchors & 464d Channel Concat

On a `3.0 s`, `25 Hz` clip with target spans `[0.4, 1.0] s` and `[1.8, 2.4] s` (`16d` span embed), compute total frames, active fraction, and DiT frame channel width.

- **Solution**: **`75`** total frames, **`30`** active (**`40.0%`**); channel concat width `256 + 128 + 64 + 16 = 464`, while variable-length T5 text enters via Cross-Attention.

<a id="e08-16"></a>

#### E08-16 `[Challenge ★ · Lab]`: Test-Time Best-of-$k$ Reranking Gain & Judge-Mismatch Boundary

Over 60 trials ($Q\sim\mathcal{N}(10.0, 2.5^2)\ \mathrm{dB}$, seed `816`), predict Eq. `(8-14)` gain at $\rho=0$ and verify calibrated (CLAP+SAJ) vs. random judge gains across $k\in\{1,2,4,8\}$.

- **Solution**: $\rho=0$ predicts **`0.0 dB`**; calibrated reranking achieves `0.000`, `+1.459`, `+2.064`, **`+2.902 dB`** (supporting default `k=8`), while a random judge collapses to **`+0.291 dB`** noise at `256 NFE`.

</details>

---

## Further Reading & Core References

1. **SFX Diffusion, DiT Modulation & Alignment**: Liu et al. (2023), *AudioLDM 2* (`arXiv:2308.05734`); Vyas et al. (2023), *Audiobox* (`arXiv:2312.15821`) & Tjandra et al. (2025), *Audiobox Aesthetics* (`arXiv:2502.05139`); Evans et al. (2024), *Stable Audio 1/2/Open* (`arXiv:2402.04825`, `2404.10301`, `2407.14358`) & Novack et al. (2025), *Stable Audio Open Small* (`arXiv:2505.08175`); Yu et al. (2024), *REPA* (`arXiv:2410.06940`); Hung et al. (2024), *TangoFlux* (`arXiv:2412.21037`); Liu et al. (2025), *ThinkSound* (`arXiv:2506.21448`); Sun et al. (2026), *MiDashengLM-Gen* (`arXiv:2608.11804`).
2. **Full-Song Music Generation & Long-Horizon Planning**: Copet et al. (2023), *MusicGen* (`arXiv:2306.05284`); Gong et al. (2025/2026), *ACE-Step* & *ACE-Step 1.5* (`arXiv:2506.00045`, `2602.00744`); Jiang et al. (2025), *DiffRhythm 2* (`arXiv:2510.22950`); Yuan et al. (2025/2026), *YuE* & *YuE2* (`arXiv:2503.08638`, `2609.33757`); Yang et al. (2026), *HeartMuLa* (`arXiv:2601.10547`); Lei et al. (2026), *LeVo 2* (`arXiv:2606.30642`); Feng et al. (2026), *StepAudio 3 Music* (`arXiv:2609.16034`).
3. **Synchronized V2A Foley & Native JAVG**: Iashin et al. (2024), *Synchformer* (`arXiv:2401.16423`); Cheng et al. (2024), *MMAudio* (`arXiv:2412.15322`); Wang et al. (2025), *Kling-Foley* (`arXiv:2506.19774`); Shan et al. (2025), *HunyuanVideo-Foley* (`arXiv:2508.16930`); Low et al. (2025), *Ovi* (`arXiv:2510.01284`); HaCohen et al. (2026), *LTX-2* (`arXiv:2601.03233`); Su et al. (2026), *OmniForcing* (`arXiv:2603.11647`); Cui et al. (2026), *AV-Phys Bench* (`arXiv:2605.07061`); *StemCue* (`arXiv:2612.17710`).
4. **Instruction Editing & Prompted Separation**: Wang et al. (2023), *AUDIT* (`arXiv:2304.00830`); Liu et al. (2023), *AudioSep* (`arXiv:2308.05037`); Ma et al. (2024), *CLAPSep* (`arXiv:2402.17455`); Yuan et al. (2024), *FlowSep* (`arXiv:2409.07614`); Shi et al. (2025), *SAM Audio* (`arXiv:2512.18099`); Language-Queried Audio Separation Evaluation (`arXiv:2612.22063`).
5. **Official 2026-12-25 Releases & License Sources**: Google DeepMind (`Lyria 4` launch & `lyria-realtime-exp` shutdown, 2026-12-15; `Veo 3.1` / `gemini-omni-1.2-flash`); MiniMax (`MiniMax-Music3` open weights & community license, 2026-08-13); Lightricks (`LTX-2.5` 22B & LTX-2.x Community License, 2026-08-11 / rev. 2026-11-11); OpenMOSS (`MOVA` 32B MoE Apache-2.0); ACE-Step (`1.5 XL 4B` MIT); Stability AI (`Stable Audio 2.5`); Mirelo (`SFX 2.1`); Suno (`v6 / v6.1`); Seedance 2.5 / Wan 3.0 / Kling 4.5 Preview; OpenAI API Deprecations (`Sora 2 / Pro` shutdown, 2026-09-24).
