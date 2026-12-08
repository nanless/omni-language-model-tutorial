# Chapter 8: Music, SFX, Native Audio-Video Generation & Prompted Separation

🌐 [简体中文](../chapters/08_music-sfx-av-generation.md) ｜ **English**

Step into a virtual recording studio and you immediately meet three auditory tasks wholly distinct from speech alone. First, synthesizing full-band sound effects from a prompt like *"a glass shattering on tile during a midnight storm."* Second, turning lyrics and style tags into a four-minute stereo song with structured verses, choruses, intelligible vocals, and tight accompaniment. Third, scoring a silent video with millisecond-locked Foley—or isolating a single instrument from a dense mix using text, a visual mask, or timestamp spans.

Chapters 5–7 covered speech recognition, speech synthesis, and audio understanding. This chapter closes Part II with **music, sound effects (SFX), native joint audio-video generation, and prompted separation**. One unifying architectural thread ties the entire chapter together: why non-speech generation shifted decisively from 2D U-Net latent diffusion to Diffusion Transformers (DiT) powered by `AdaLN-Zero` and optimal-transport conditional flow matching (OT-CFM), and how that continuous foundation scales to full-length songs, joint audio-video diffusion, and energy-conserving dual-stem separation.

> **Prerequisites & Dual-Track Reading Guide**: This chapter belongs to **Gate 2b** and assumes Chapter 0's STFT/Mel, attention/RoPE, OT-CFM straight flows, Euler/Midpoint ODE solvers, and CFG, plus Chapter 3's continuous VAEs and neural codecs. The **core required track** covers §8.1, §8.2.1–§8.2.2, **§8.3 (V2A Foley & Native Joint Audio-Video Generation)**, §8.4, and §8.5; on a first pass, readers need only skip `[★★ Advanced]` §8.2.3. All 16 pure-NumPy, zero-GPU verification experiments reside in [`chapter08_experiments.py`](../codes/chapters/ch08/chapter08_experiments.py).

> **Minimal Operational Metric Box #3 (Music, SFX, Audio-Video Generation, and Separation)**: Anchor the five operational metrics recurring throughout this chapter; full definitions, splits, and the four Audio Evaluation Red Lines appear in **Chapter 13** and **Appendix C §21.3**.
>
> | Metric | Direction | Minimal Operational Meaning | Engineering Red-Line Note |
> |---|---|---|---|
> | **FAD** | $\downarrow$ lower is better | Gaussian Fréchet distance between real and generated sets in a frozen audio encoder feature space | 16 kHz VGGish-FAD misses high-frequency artifacts; 44.1/48 kHz music requires CLAP or EnCodec features |
> | **KLD** | $\downarrow$ lower is better | KL divergence between classifier event-label distributions of real and generated clips | Captures event class alignment only, not stereo imaging or fine timbral realism |
> | **CLAPScore** | $\uparrow$ higher is better | Cosine similarity between generated audio and text prompt on CLAP's shared hypersphere | Suffers from bag-of-words bias and order blindness; never replaces blind human listening |
> | **DeSync** | $\downarrow$ lower is better | Absolute audio-visual timing offset ($\mathrm{ms}$) via Synchformer or onset cross-correlation | Human tolerance is asymmetric: audio early up to $45\ \mathrm{ms}$, audio late up to $125\ \mathrm{ms}$ |
> | **SI-SDR** | $\uparrow$ higher is better | Scale-invariant signal-to-distortion ratio ($\mathrm{dB}$) removing linear gain differences | Separation must also report improvement over raw mix (**SI-SDRi**) and residual bleed |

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

1. **AdaLN-Zero modulation by hand**: Let a frame state be $\mathbf{h} = [1.0, 3.0]^\top$. Affine-free LayerNorm subtracts mean $2.0$ and divides by standard deviation $1.0$, giving $\bar{\mathbf{h}} = [-1.0, 1.0]^\top$. Under zero initialization ($\gamma=\beta=\alpha=\mathbf{0}$), modulation returns $(1+\mathbf{0})\odot \bar{\mathbf{h}} + \mathbf{0} = \bar{\mathbf{h}}$, and residual gate $\alpha=\mathbf{0}$ turns the entire block into exact identity $\mathbf{x}_{\mathrm{out}} = \mathbf{x}$. Once trained, given $\boldsymbol{\gamma} = [0.5, -0.5]^\top$ and $\boldsymbol{\beta} = [2.0, -1.0]^\top$:
   $$\tilde{\mathbf{h}} = (1 + \boldsymbol{\gamma}) \odot \bar{\mathbf{h}} + \boldsymbol{\beta} = \begin{bmatrix} 1.5 \times (-1.0) + 2.0 \\ 0.5 \times 1.0 + (-1.0) \end{bmatrix} = \begin{bmatrix} 0.5 \\ -0.5 \end{bmatrix}$$
2. **Low-SNR robustness of $v$-prediction**: Under cosine schedule $\alpha_\tau = \sin(\tfrac{\pi}{2}\tau)$ and $\sigma_\tau = \cos(\tfrac{\pi}{2}\tau)$, noisy time $\tau = 0.05$ gives $\alpha_{0.05} \approx 0.07846$ and $\sigma_{0.05} \approx 0.99692$ ($-22.08\ \mathrm{dB}$ SNR). Inverting classic $\epsilon$-prediction via $\hat{\mathbf{z}}_1 = (\mathbf{z}_\tau - \sigma_\tau \hat{\boldsymbol{\epsilon}})/\alpha_\tau$ amplifies prediction error by $1/\alpha_{0.05} \approx 12.75\times$; inverting $v$-prediction via $\hat{\mathbf{z}}_1 = \alpha_\tau \mathbf{z}_\tau - \sigma_\tau \hat{\mathbf{v}}_\tau$ scales error by only $\sigma_{0.05} \approx 0.9969 < 1$, eliminating low-SNR gradient explosions.
3. **Dual-CFG bimodal velocity synthesis**: Given unconditional $\mathbf{v}(\varnothing,\varnothing) = [0.2, -0.1]^\top$, video-only $\mathbf{v}(\mathbf{c}_v,\varnothing) = [0.8, 0.3]^\top$, and video+text $\mathbf{v}(\mathbf{c}_v,\mathbf{c}_t) = [0.9, 0.8]^\top$, setting $w_v = 2.0$ and $w_t = 3.0$ accumulates increments $\Delta\mathbf{v}_v = [0.6, 0.4]^\top$ and $\Delta\mathbf{v}_t = [0.1, 0.5]^\top$:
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

**Degenerate-limit check**: Initializing $\mathbf{W}_{\mathrm{mod}} = \mathbf{0}$ and $\mathbf{b}_{\mathrm{mod}} = \mathbf{0}$ zeros Eq. (8-1), giving $\mathbf{Y} = \mathbf{X}$, $\mathbf{Z} = \mathbf{X}$, and exact input Jacobian $\partial \mathbf{Z} / \partial \mathbf{X} = \mathbf{I}$ (`E08-01` confirms `0.0` output error and Jacobian deviation $< 10^{-9}$). Deep audio DiTs thus begin training with lossless identity gradient highways.

![Figure 113: Audio DiT AdaLN-Zero six-parameter modulation and zero-initialized identity flow topology](../figures_en/fig113_concept_adaln_zero_dit.png)

In **Figure 113**, $(\boldsymbol{\gamma}_1,\boldsymbol{\beta}_1)$ and $(\boldsymbol{\gamma}_2,\boldsymbol{\beta}_2)$ inject denoising-stage SNR context ahead of self-attention and FFN, while residual gates $(\boldsymbol{\alpha}_1,\boldsymbol{\alpha}_2)$ start closed at zero and open smoothly during training.

#### 2. $v$-Prediction Latent Diffusion vs. OT-CFM Trajectory Curvature

Using global flow time `N2` ($\tau \in [0, 1]$), $\tau = 0$ is Gaussian noise $\mathbf{z}_0 \sim \mathcal{N}(\mathbf{0},\mathbf{I})$ and $\tau = 1$ is clean audio latent $\mathbf{z}_1 = \mathcal{E}(\mathbf{x})$.

**Path A: Variance-Preserving $v$-Prediction LDM (Stable Audio 1/2/Open)**. With unit-circle cosine schedule $\alpha_\tau = \sin(\tfrac{\pi}{2}\tau)$, $\sigma_\tau = \cos(\tfrac{\pi}{2}\tau)$ ($\alpha_\tau^2 + \sigma_\tau^2 = 1$), the noisy latent and $v$-target are:

$$\mathbf{z}_\tau = \alpha_\tau \mathbf{z}_1 + \sigma_\tau \mathbf{z}_0, \qquad \mathbf{v}_\tau = \alpha_\tau \mathbf{z}_0 - \sigma_\tau \mathbf{z}_1 \tag{8-3}$$

Eliminating variables by linear combination with $\alpha_\tau$ and $\sigma_\tau$ yields the exact inversion formulas:

$$\begin{aligned}
\alpha_\tau \mathbf{z}_\tau - \sigma_\tau \mathbf{v}_\tau &= \alpha_\tau(\alpha_\tau \mathbf{z}_1 + \sigma_\tau \mathbf{z}_0) - \sigma_\tau(\alpha_\tau \mathbf{z}_0 - \sigma_\tau \mathbf{z}_1) = (\alpha_\tau^2 + \sigma_\tau^2)\mathbf{z}_1 = \mathbf{z}_1, \\
\sigma_\tau \mathbf{z}_\tau + \alpha_\tau \mathbf{v}_\tau &= \sigma_\tau(\alpha_\tau \mathbf{z}_1 + \sigma_\tau \mathbf{z}_0) + \alpha_\tau(\alpha_\tau \mathbf{z}_0 - \sigma_\tau \mathbf{z}_1) = (\sigma_\tau^2 + \alpha_\tau^2)\mathbf{z}_0 = \mathbf{z}_0
\end{aligned} \tag{8-4}$$

Training minimizes $\mathcal{L}_{v\text{-LDM}}(\theta) = \mathbb{E}_{\tau,\mathbf{z}_0,\mathbf{z}_1}[\|\mathbf{v}_\theta(\mathbf{z}_\tau,\tau,\mathbf{c}) - \mathbf{v}_\tau\|_2^2]$. Geometrically, however, Eq. (8-3) swings along a quarter-circle arc whose tangent $\dot{\mathbf{z}}_\tau = \tfrac{\pi}{2}(\cos(\tfrac{\pi}{2}\tau)\mathbf{z}_1 - \sin(\tfrac{\pi}{2}\tau)\mathbf{z}_0)$ rotates continuously.

**Path B: Optimal-Transport Conditional Flow Matching (OT-CFM / Rectified Flow)**. Adopted by AudioBox, TangoFlux, MMAudio, ACE-Step, and SAM Audio ([Chapter 0 §0.5.1 Eq. (0-23)](00_math-foundations.md#sec-0-5-1)), OT-CFM uses a constant-velocity straight line:

$$\mathbf{z}_\tau = (1 - \tau)\mathbf{z}_0 + \tau \mathbf{z}_1, \qquad \mathbf{u}_\tau(\mathbf{z}_\tau \mid \mathbf{z}_0, \mathbf{z}_1) = \mathbf{z}_1 - \mathbf{z}_0, \qquad \mathcal{L}_{\mathrm{CFM}}(\theta) = \mathbb{E}_{\tau,\mathbf{z}_0,\mathbf{z}_1}\!\Big[\big\|\mathbf{v}_\theta(\mathbf{z}_\tau, \tau, \mathbf{c}) - (\mathbf{z}_1 - \mathbf{z}_0)\big\|_2^2\Big] \tag{8-5}$$

Quantify path curvature via **Tortuosity** $\rho_{\mathrm{len}}$ and the **Rectified Flow Curvature Functional** $S_{\mathrm{curv}}$:

$$\rho_{\mathrm{len}} = \frac{\int_0^1 \|\dot{\mathbf{z}}_\tau\|_2\,\mathrm{d}\tau}{\|\mathbf{z}_1 - \mathbf{z}_0\|_2} \ge 1, \qquad S_{\mathrm{curv}} = \int_0^1 \big\|\dot{\mathbf{z}}_\tau - (\mathbf{z}_1 - \mathbf{z}_0)\big\|_2^2\,\mathrm{d}\tau \ge 0 \tag{8-6}$$

**Degenerate-limit and numerical check**: Any straight path $\dot{\mathbf{z}}_\tau \equiv \mathbf{z}_1 - \mathbf{z}_0$ achieves $\rho_{\mathrm{len}} = 1$ and $S_{\mathrm{curv}} = 0$, reaching $\mathbf{z}_1$ exactly in $N = 1$ Euler step. By contrast, a cosine arc between orthogonal endpoints $\mathbf{z}_0=(1,0)$ and $\mathbf{z}_1=(0,1)$ has arc length $\pi/2$ over chord $\sqrt{2}$, yielding tortuosity $\pi/(2\sqrt{2}) \approx 1.1107$ and requiring 2nd-order Midpoint (RK2) or finer steps.

In `E08-03` on 4D latents, OT-CFM gives `0.0` curvature and `0.0` 1-step Euler error; curved VP trajectories suffer $0.2895$ error under 4-step Euler, dropping to $0.0204$ under 4-step Midpoint and $0.0014$ under 16-step Midpoint. Compressing sampling further to $1\text{–}4$ steps via Consistency Models or MeanFlow distillation lives in Chapter 12 §12.4.

![Figure 40: Path tortuosity and Euler vs. Midpoint ODE truncation errors comparing straight OT-CFM and curved VP trajectories](../figures_en/fig40_ch08_otcfm_vs_curved_dit.png)

#### 3. Dual-CFG Decomposition, Timing Conditioning, and Masked ODE Inpainting

When generation depends on two heterogeneous conditions $(\mathbf{c}_1, \mathbf{c}_2)$—such as video $\mathbf{c}_v$ and text $\mathbf{c}_t$, or lyrics $\mathbf{c}_{\mathrm{lyr}}$ and style $\mathbf{c}_{\mathrm{sty}}$—a single CFG scale lets the dominant modality drown out the weaker control. **Dual-CFG** decomposes guidance into a two-step chain:

$$\tilde{\mathbf{v}}_\theta(\mathbf{z}_\tau, \tau; \mathbf{c}_1, \mathbf{c}_2) = \mathbf{v}_\theta(\varnothing, \varnothing) + w_1\bigl(\mathbf{v}_\theta(\mathbf{c}_1, \varnothing) - \mathbf{v}_\theta(\varnothing, \varnothing)\bigr) + w_2\bigl(\mathbf{v}_\theta(\mathbf{c}_1, \mathbf{c}_2) - \mathbf{v}_\theta(\mathbf{c}_1, \varnothing)\bigr) \tag{8-7}$$

**Degenerate limits and compute**: Setting $w_1 = w_2 = w_{\mathrm{cfg}}$ cancels $w_{\mathrm{cfg}}\mathbf{v}_\theta(\mathbf{c}_1,\varnothing)$ identically, recovering standard single-condition CFG; $w_1=w_2=1$ recovers unguided $\mathbf{v}_\theta(\mathbf{c}_1,\mathbf{c}_2)$; $w_1=w_2=0$ recovers the unconditional prior. Dual-CFG requires $3$ network passes per ODE step ($1.5\times$ standard CFG's $2$ passes).

**Pareto boundary and clipping cliff**: Pushing $(w_1, w_2)$ too high forces latents off the VAE manifold into saturation clipping. In `E08-05`, raising $w_2$ from $1.0$ to $10.0$ drives clipping distortion from $0.0$ to $6.379$. Pareto grid sweeps anchor $(w_1, w_2)$ inside the $2.5\text{–}5.0$ perceptual sweet spot (**Figure 41**).

![Figure 41: Dual-CFG Pareto frontier trading text/visual adherence against latent clipping distortion](../figures_en/fig41_ch08_dual_cfg_pareto.png)

To stop fixed-window generators from chopping songs abruptly mid-phrase, **Stable Audio** (`arXiv:2402.04825`) introduced **Timing Conditioning**: mapping window start `seconds_start`, total length `seconds_total`, and relative progress into Fourier features concatenated to DiT conditioning. In `E08-04`, identical $10\ \mathrm{s}$ windows placed at intro `(0, 180)` vs. outro `(170, 180)` share only $0.3009$ cosine similarity, letting the model fade in at intros and resolve cleanly at outros.

For local **audio inpainting or DAW repainting**, let $\mathbf{z}_{\mathrm{known}} \in \mathbb{R}^{T\times D}$ be the original latent and $\mathbf{m}_{\mathrm{bin}} \in \{0, 1\}^{T}$ mark edited frames (`1`) vs. preserved context (`0`). At every flow step $\tau$, clamp preserved frames onto the exact OT-CFM linear bridge while integrating only masked frames:

$$\mathbf{z}_\tau^{\mathrm{clamp}} = \mathbf{m}_{\mathrm{bin}} \odot \mathbf{z}_\tau + (\mathbf{1} - \mathbf{m}_{\mathrm{bin}}) \odot \bigl((1-\tau)\mathbf{z}_0 + \tau \mathbf{z}_{\mathrm{known}}\bigr) \tag{8-8}$$

At $\tau = 1$, preserved frames return exactly to $\mathbf{z}_{\mathrm{known}}$ (`0.0` error) while repainted regions blend smoothly under global self-attention. In `E08-06`, repainting 12 central frames inside a 32-frame latent gives `0.0` context error and cuts seam discontinuity by $74\%$ vs. zero-cut splicing.

Because high-dimensional audio DiTs converge slowly under cross-modal conditioning, **Representation Alignment (REPA)** (Yu et al., `arXiv:2410.06940`) aligns intermediate DiT layer-$\ell$ states $\mathbf{h}_{t}^{(\ell)}$ via lightweight projector $h_\phi$ to frozen SSL audio teacher features $\mathbf{y}_t^*$ (such as MERT or ATST-Frame):

$$\mathcal{L}_{\mathrm{REPA}} = -\frac{1}{T}\sum_{t=1}^{T} \frac{\big\langle h_\phi(\mathbf{h}_t^{(\ell)}),\; \mathbf{y}_t^* \big\rangle}{\big\|h_\phi(\mathbf{h}_t^{(\ell)})\big\|_2\,\big\|\mathbf{y}_t^*\big\|_2}, \qquad \mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{CFM}} + \lambda_{\mathrm{REPA}}\,\mathcal{L}_{\mathrm{REPA}} \tag{8-9}$$

In `E08-07`, analytic gradients of Eq. (8-9) match central finite differences to $1.14\times 10^{-11}$, and 60 optimization steps raise mean cosine alignment monotonically from $0.0420$ to $0.5843$.

<a name="sec-8-1-4"></a>

### 8.1.4 SFX Architecture Lineage and Engineering Evolution (AudioGen to ThinkSound)

Tracing text-to-audio (T2A) generation highlights coordinated evolution across latent spaces, backbones, and alignment objectives:

| Representative Model | Year & arXiv | Latent Space / Codec | Backbone & Objective | Key Innovation & Engineering Role |
|---|---|---|---|---|
| **AudioGen** | 2022, `2209.15352` | Discrete neural audio codec | T5-conditioned multi-codebook AR Transformer | Pioneered open-vocabulary SFX generation; strong compositionality, slow serial decoding (`L06` NC weights) |
| **MAGNeT** | 2024, `2401.04577` | Discrete EnCodec codebooks | Single NAR masked-token Transformer (300M / 1.5B) | Predicts parallel token spans; pedagogical bridge from AR AudioGen/MusicGen to flow models (`L06` NC) |
| **AudioLDM / 2** | 2023, `2301.12503` / `2308.05734` | Mel VAE + HiFi-GAN | 2D U-Net LDM (v2 adds Language of Audio bridge) | v1 enabled text-free pretraining via CLAP audio embeddings; v2 unified speech, SFX, and music |
| **Make-An-Audio 1/2** | 2023, `2301.12661` / `2305.18474` | Mel VAE (v2 uses 1D temporal layout) | 1D Conv/Transformer LDM + temporal parsing | LLM parses temporal event order, curbing dropped or reversed multi-event prompts |
| **Tango / Tango 2** | 2023, `2304.13731` / 2024, `2404.09956` | Mel VAE | Frozen FLAN-T5 LDM + Diffusion-DPO | Showed instruction-tuned text encoders beat CLAP text towers; v2 adds preference alignment |
| **AudioBox** | 2023, `2312.15821` | Continuous audio latents | Flow Matching (CFM) + masked infilling | Unified speech/SFX generation and editing, decoupling text content from acoustic style |
| **Stable Audio 1 / Open / Small** | 2024–2025, `2402.04825` / `2407.14358` / `2505.08175` | 44.1 kHz stereo **21.5 Hz** continuous VAE | Open 1.05B DiT; **Small 341M** adversarial post-training (Arm co-design) | Open renders $47\ \mathrm{s}$ stereo; Small runs `<8 s` on smartphone Arm CPUs (**`L17` `<$1M ARR` cap**) |
| **GenAu** | 2024, `2406.19388` | Continuous audio autoencoder | 1.25B DiT + AutoReCap-XL recaptioning | Proved high-quality synthetic recaptioning lifts fidelity more than scaling DiT parameters alone |
| **EzAudio** | 2024, `2409.10819` | 1D waveform latent VAE | Lightweight DiT (AdaLN-Zero + long skip + QK-Norm) | Strong T2A quality under modest data/compute via 1D waveform latents + DiT |
| **TangoFlux** | 2024, `2412.21037` | 44.1 kHz stereo continuous VAE | 515M hybrid MMDiT+DiT + **OT-CFM** + **CRPO** | Generates $30\ \mathrm{s}$ in ~$3.7\ \mathrm{s}$ on one A40; beware **`L19` WavCaps/Stability NC taint** |
| **AudioX** | 2025, `2503.10522` | Continuous multimodal audio latents | Anything-to-Audio DiT + Multimodal Adaptive Fusion | Accepts any subset of text, video, image, music, and audio prompts (**`L19` CC-BY-NC-4.0**) |
| **ThinkSound** | 2025, `2506.21448` | Continuous flow-matching audio latents | MLLM CoT acoustic planning + interactive DiT | Plans scene sound sources via CoT before rendering (**`L19` NC research + Stability VAE**) |

Unified understanding-plus-generation models also emerged in 2026: **Audio-Omni** (`arXiv:2604.10708`) extends multimodal comprehension directly into versatile audio generation and editing, while **MiDashengLM-Gen** (`arXiv:2608.11804`, Apache-2.0) drives per-token autoregressive conditional flow matching from an LLM for mixed-scene synthesis (connecting to Chapter 15).

> **Cross-Chapter Pointer (Alignment, Distillation & Four-Layer Licenses)**: Preference methods in this table—Tango 2 (Diffusion-DPO) and TangoFlux (CRPO)—live in **Chapter 11** and **Appendix C §21.1**; few-step consistency and MeanFlow distillation live in **Chapter 12 §12.4**; full commercial-license audits for `L06 / L17 / L19` traps reside in **Chapter 13 §13.5** and [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json).

<a name="sec-8-1-5"></a>

### 8.1.5 Failure Boundary

> **Failure Boundary**: Single-pass DiT SFX generators conditioned only on global text and continuous VAEs still drop, miscount, or reorder events when prompts specify **more than 3 precisely timed overlapping actions** (e.g., *"two metal clanks amid an approaching siren, with glass shattering at second 4"*). Pushing Dual-CFG beyond $w_{\mathrm{cfg}} > 7$ (e.g., $w_1, w_2 > 7$) drives VAE latents out of bounds into metallic whistling and clipping, requiring explicit CoT scripts (ThinkSound) or timestamp conditioning.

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

- **MusicGen ($50\ \mathrm{Hz} \times 4$ codebooks)**: $240 \times 50 \times 4 = 48{,}000$ codes (compressed to $12{,}003$ backbone steps via Chapter 4's delay pattern).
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

![Figure 42: Beat-phase drift across 96 bars comparing open-loop AR, periodic section anchors, and hybrid LM+DiT](../figures_en/fig42_ch08_music_longform_drift.png)

<a name="sec-8-2-2"></a>

### 8.2.2 First-Generation Instrumental Models and the Convergence of Full-Song Vocal + Accompaniment Architectures

Music generation crossed a generational divide from short instrumental loops to full-length stereo vocal-plus-accompaniment productions.

#### First Generation: Instrumental & Symbolic Conditioning (2023–2024)

- **MusicLM** (Google, `arXiv:2301.11325`): adopted AudioLM's three-stage AR hierarchy using **MuLan** music-text embeddings to bridge w2v-BERT semantic tokens and 24 kHz SoundStream acoustic tokens.
- **MusicGen & MAGNeT** (Meta, `arXiv:2306.05284` / `arXiv:2401.04577`): MusicGen models 32 kHz 4-codebook EnCodec in one AR Transformer using the **codebook delay pattern** ($\Delta_q = q - 1$, derived in Chapter 4 §4.1) plus chromagram melody conditioning; sibling **MAGNeT** (`arXiv:2401.04577`) switches to single-stage non-autoregressive masked-token prediction, bridging pure AR codecs and modern flow/masked music models.
- **JASCO** (Meta, `arXiv:2406.10970`): applied **conditional flow matching (CFM)** to continuous EnCodec latents using temporal blurring to fuse text, **chord progressions**, **melody contours**, **drum tracks**, and reference audio jointly.
- **Stable Audio 2** (Stability AI, `arXiv:2404.10301`): paired a RoPE + timing-conditioned DiT with a $21.5\ \mathrm{Hz}$ 44.1 kHz stereo VAE, delivering the first non-autoregressive 3-minute structured instrumentals and audio-to-audio transfers.

#### Second Generation: Full-Song Vocal + Accompaniment and Hybrid LM–DiT Convergence (2025–2026)

Studio-grade open music arrived with **full-song vocal + accompaniment** foundation models. Pure AR models nail rap, rock energy, and sharp lyric articulation yet decode slowly; early NAR diffusion (like DiffRhythm v1) ran $10\times$ faster yet needed manual LRC timestamps and slurred lyrics. Open systems quickly converged on a **hybrid paradigm: a discrete semantic LM plans structure and lyric alignment, while a low-frame-rate flow-matching DiT renders high-fidelity stereo audio**:

| Flagship Full-Song Model | Date & arXiv | Architecture & Frame Rate | Vocal / Accompaniment & Planning | Trade-Off, License & Positioning |
|---|---|---|---|---|
| **YuE1 $\to$ YuE2** | `2503.08638` / 2026-09, `2609.33757` | v1: 7B+1B LLaMA AR + XCodec; **YuE2 shifts to a single AR–NAR Mixture-of-Transformers (MoT)** | **YuE2 symbolic score planning**: writes readable melody/harmony scores before expanding semantic tokens to stereo audio, enabling score-level editing & zero-shot covers | Leads open `WildSongBench` (Bo8 SongBench `6.9632`, PER `0.0979`); Apache-2.0 code, CC-BY-NC-4.0 weights (waived for individual creators) |
| **ACE-Step / 1.5** | `2506.00045` / 2026-02, `2602.00744` | **v1.5 upgrades to Hybrid planning LM + 4B linear DiT (OT-CFM)** + DCAE + REPA (MERT/m-HuBERT) | Planner LM drafts structural CoT blueprints; DiT supports DAW repainting, Vocal-to-BGM, and stems | **Full MIT** (`ACE-Music/ACE-Step-1.5`); `<2 s/song` on A100 (`<4 GB VRAM`), AudioBox PQ `8.35` |
| **DiffRhythm / 2** | `2503.01183` / 2025-10, `2510.22950` | **v2 uses a 5 Hz (48 kHz) compact Music VAE + semi-AR Block Flow Matching** | Eliminates v1's manual LRC timestamps; cross-pair preference alignment cures vocal slurring | Ultra-fast full songs (`RTF 0.213`, low VRAM) balancing chunked decoding and beat lock |
| **StepAudio 3 Music** | 2026-09, `2609.16034` | Hybrid discrete/continuous song model + **ABC-notation CoT (`ABC-CoT`)** | Plans explicit ABC harmonic, rhythmic, and structural scores before audio rendering | Directly bridges §8.2.3's symbolic-vs-audio perceptual divide |
| **SongGen** | 2025-02, `2502.13128` | Single-stage autoregressive Transformer (ICML 2025) | Controllable text-to-song supporting both mixed and dual-track vocal/accompaniment modes | Clean **Apache-2.0** single-stage baseline for research and commercial builds |
| **LeVo / LeVo 2** | `2506.07520` / 2026-06, `2606.30642` | v2 hybrid LLM–Diffusion (LeLM semantic planner $\to$ stem LM $\to$ diffusion codec) | Progressive multi-preference DPO balancing musicality and vocal-instrumental mix | `WildSongBench` AudioBox PQ `8.3966`; polished pop arrangement (`L12` NC weights) |
| **SongBloom / InspireMusic** | `2506.07634` / `2503.00084` | SongBloom: interleaved AR sketch + block diffusion; InspireMusic: low-rate AR + 48 kHz SR flow | Removes hard two-stage AR-to-diffusion bottlenecks with 48 kHz fidelity | **License Trap (`L20`)**: SongBloom relicensed mid-flight from Apache-2.0 to **MIT-NC** |
| **HeartMuLa** | 2026-01, `2601.10547` | Quartet: **HeartCodec (12.5 Hz)** + HeartCLAP + HeartTranscriptor + 7B hierarchical LLM | Compact 12.5 Hz codec shrinks long contexts; accompaniment-robust ASR supervises lyrics | `WildSongBench` SongEval `4.5519`; Apache-2.0 core (verify sub-checkpoint NC terms) |

Quantitative evaluation increasingly pairs **Meta Audiobox-Aesthetics** (`arXiv:2502.05139`, 4-axis CE/CU/PC/PQ scores on a 1–10 scale) with `SongEval` (1–5) and lyric phoneme error rate (`PER`).

In our new **`Matrix 7`** (`matrix_7_audiogen_v2a_music_sep`, Sub-table B) inside [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json), open **YuE2 (Bo8 symbolic plan)** reaches SongBench `6.9632`, PQ `8.2714`, and PER `0.0979` on `WildSongBench`—leaping far past `YuE1` (`4.9165` / PER `0.3638`) and matching closed **Suno v5** (`6.8721` / PQ `8.1698` / PER `0.0810`). On the `ACE-Step 1.5` Tab. 1 suite, MIT-licensed **ACE-Step 1.5** hits PQ `8.35` and coherence `4.72` in `<2 s/song`.

> **Closed-Source Platforms (Suno, Udio, and Google Lyria 2 / Lyria RealTime)**: Suno v5 and Udio do not publish peer-reviewed papers, but public disclosures point to the same hybrid LM–DiT convergence. Enterprise music APIs also include **Google DeepMind `Lyria 2` and `Lyria RealTime`**: `Lyria 2` delivers controllable 48 kHz multi-minute text-to-music (BPM, key, arrangement), while `Lyria RealTime` offers a causal interactive streaming instrumental API (16-bit PCM steered via live prompt weights), both embedding **SynthID** watermarks (Chapter 16).

<a name="sec-8-2-3"></a>

### 8.2.3 [★★ Advanced] Music Understanding, Symbolic Score Alignment, and Mixing/Mastering Post-Processing

Unlike general SFX tagging, **music understanding** demands recognizing chord progressions, key modulations, polyphonic counterpoint, section boundaries, and vocal expression.

#### 1. Dedicated Music Encoders and Music-Flamingo

Speech encoders like Whisper target monophonic vocal phonemes and are insensitive to polyphonic harmony and absolute pitch. Music LALMs therefore rely on dedicated self-supervised front-ends:

- **MERT** (`arXiv:2306.00107`): uses **dual-teacher masked prediction**—an RVQ acoustic teacher for timbre/texture and a **Constant-Q Transform (CQT)** music teacher distilling log-frequency semitone pitch and harmony (also used by ACE-Step's REPA loss).
- **MuQ** (`arXiv:2501.01108`): learns music representations via Mel-RVQ self-supervision, paired with contrastive **MuQ-MuLan** for music-text alignment.

Music understanding progressed cleanly in three steps: pseudo-labeled captioning **LP-MusicCaps** (`arXiv:2307.16372`) and QA model **MU-LLaMA** (`arXiv:2308.11276`), timestamped structural captioning **FUTGA** (`arXiv:2407.20445`), and deep music-theory reasoning flagship **Music-Flamingo** (NVIDIA & UMD, `arXiv:2511.10289`).

Built on Audio Flamingo 3 with Rotary Time Embeddings, Music-Flamingo cold-starts on `MF-Skills` (harmony, form, timbre, lyrics, cultural context) and `MF-Think` music-theory CoT before GRPO RL post-training (algorithms in Chapter 11), delivering broad gains across over a dozen music-reasoning benchmarks.

#### 2. The Perceptual Rift Between Symbolic Scores (ABC/MIDI) and Raw-Audio MLLMs

Contrasting **ChatMusician** (`arXiv:2402.16153`, teaching text LLaMA-2 symbolic music theory and composition via **ABC notation**) with raw-audio MLLMs like **Music-Flamingo** reveals a fundamental divide:

| Dimension | Symbolic Music LM (ABC / MIDI, e.g., ChatMusician) | Raw-Audio Music MLLM (e.g., Music-Flamingo) |
|---|---|---|
| **Pitch, intervals & theory** | Lossless discrete symbols (major third $= 4$ semitones, $0\ \mathrm{cent}$ error); excels at counterpoint and transposition | Infers harmony implicitly from spectra/CQT; misreads inversions in dense polyphony or distorted guitars |
| **Temporal & rhythmic precision** | Explicit barlines and fractional note durations with exact beat resolution | Constrained by low-rate pooling ($12.5\ \mathrm{Hz} = 80\ \mathrm{ms}$), causing **frame-collision collapse** on fast notes |
| **Timbre, micro-groove & mix** | **Completely blind**: ignores breathy vocals, reverb space, compression groove, and live expressivity | **Core strength**: hears timbre, vocal emotion, stereo width, and mastering style directly |

Experiment `E08-09` quantifies audio frame collapse by hand: at $160\ \mathrm{BPM}$, sixteenth-note inter-onset intervals (IOI) are $60{,}000/(160\times 4) = 93.75\ \mathrm{ms}$, and thirty-second-note ornaments or fast arpeggios strike every $46.875\ \mathrm{ms}$.

Feeding audio into a $12.5\ \mathrm{Hz}$ ($80.0\ \mathrm{ms}$/frame) encoder maps $8$ consecutive thirty-second notes into just $5$ distinct frame slots—a **$37.5\%$ collision-collapse rate**. Adjacent notes merge inside one vector before the LLM ever sees them, motivating symbolic-plus-audio hybrids (JASCO, ACE-Step 1.5) and fine-timestamp benchmarks like **MusTBench** (`arXiv:2605.29300`).

#### 3. Post-Generation Mixing, Headroom, and Stem Mastering

Raw stereo outputs from generative models rarely match release-ready masters. Production pipelines add three studio stages downstream:

1. **Stem balancing and DAW repainting**: Separate vocals, drums, bass, and harmony (natively via YuE/ACE-Step 1.5 or §8.4 SAM Audio), carve $200\text{–}500\ \mathrm{Hz}$ mud with EQ, and fix blemished bars via Eq. (8-8) masked ODE repainting.
2. **Loudness normalization and headroom**: Streaming targets integrate around $-14\ \mathrm{LUFS}$ with $-1.0\ \mathrm{dBTP}$ true-peak ceilings; if high CFG already clipped waveforms in latent space, downstream limiters cannot recover flat-topped transients.
3. **Low-frequency stereo phase coherence**: Stereo 44.1/48 kHz VAEs occasionally generate out-of-phase sub-bass ($< 120\ \mathrm{Hz}$) that cancels out on mono phone speakers; mastering collapses sub-bass to mono.

<a name="sec-8-2-4"></a>

### 8.2.4 Failure Boundary

> **Failure Boundary**: Open-loop autoregressive song LMs without periodic structural anchors accumulate beat drift via Eq. (8-11), suffering audible tempo drift, melodic wander, or buried vocals past 3 minutes. Meanwhile, low-frame-rate music encoders ($\le 12.5\ \mathrm{Hz}$) suffer irreversible frame-collision collapse ($\ge 37\%$) on passages exceeding $12.5$ notes/s such as fast arpeggios, drum rolls, and dense inversions.

---

<a name="sec-8-3"></a>

## 8.3 Video-to-Audio Foley and Native Joint Audio-Video Generation (MMAudio, Veo 3, LTX-2, and Ovi)

Scoring silent video (**Video-to-Audio, V2A**) and generating synchronized video and sound in a single pass (**Native Joint Audio-Video Generation, JAVG**) represent a major multimodal shift. Both tasks face a far stricter physical bar than semantic relevance alone: **millisecond cross-modal synchronization**.

<a name="sec-8-3-1"></a>

### 8.3.1 Perceptual Physics of Audio-Visual Synchronization and Cross-Correlation DeSync Derivation

#### 1. Asymmetric Psychoacoustic Tolerance Window

Because light travels far faster than sound and human visual/auditory pathways differ in neural transit latency, broadcast standard ITU-R BT.1359 and psychoacoustic tests define a strongly **asymmetric synchronization window**:

$$-45\ \mathrm{ms} \;\le\; \Delta_{\mathrm{AV}} = t_{\mathrm{audio}} - t_{\mathrm{video}} \;\le\; +125\ \mathrm{ms} \tag{8-12}$$

With $\Delta_{\mathrm{AV}} = t_{\mathrm{audio}} - t_{\mathrm{video}}$, negative $\Delta_{\mathrm{AV}} < 0$ means audio arrives *before* video, while positive $\Delta_{\mathrm{AV}} > 0$ means audio lags *behind* video. Audio arriving over $45\ \mathrm{ms}$ early triggers jarring causal reversal, while audio lagging past $125\ \mathrm{ms}$ visibly detaches from impact or lip motion.

> **Cross-Chapter Standard Unification (ITU-R BT.1359-1 vs. EBU R37; Bridge to [Chapter 17 §17.1–§17.2](17_embodied-av-avatars-gui-agents.md#sec-17-1))**: Audio-visual papers use two opposite sign conventions; use this exact mapping to avoid sign confusion:
>
> | Broadcast Standard | Chapter 8 Audio-Lag Sign $\Delta_{\mathrm{AV}} = t_{\mathrm{audio}} - t_{\mathrm{video}}$ | Chapter 17 Audio-Lead Sign $\Delta_{\mathrm{sync}} = t_{\mathrm{video}} - t_{\mathrm{audio}} = -\Delta_{\mathrm{AV}}$ | Target Application |
> |---|---|---|---|
> | **EBU R37 (Strict Lip-Sync)** | **$[-40,\; +60]\ \mathrm{ms}$** (early $\le 40\ \mathrm{ms}$, late $\le 60\ \mathrm{ms}$) | **$[-60,\; +40]\ \mathrm{ms}$** (see Eq. `(17-4)`) | Close-up talking avatars, hard transient Foley |
> | **ITU-R BT.1359-1 (Detectability)** | **$[-45,\; +125]\ \mathrm{ms}$** (Eq. `(8-12)`) | **$[-125,\; +45]\ \mathrm{ms}$** | General broadcast & V2A Foley dubbing |
> | **ITU-R BT.1359-1 (Acceptability)** | **$[-90,\; +185]\ \mathrm{ms}$** | **$[-185,\; +90]\ \mathrm{ms}$** | Wide-shot ambience & tolerant streaming bounds |
>
> Both chapters express the exact same psychoacoustic asymmetry: humans tolerate less than half as much audio-early error as audio-late error, so evaluators must always report signed offsets.

#### 2. Onset Cross-Correlation `DeSync` and Sub-Frame Parabolic Refinement

To measure timing offsets purely on CPU ([`av_sync_sam_audio.py`](../codes/chapters/ch08/core/av_sync_sam_audio.py), `E08-10`), first extract a half-wave rectified **Spectral Flux Onset Envelope** from log-magnitude STFT frames:

$$a[\ell] = \frac{1}{K}\sum_{k=0}^{K-1} \max\!\Big(0,\; \ln\bigl(1 + 10|X[k,\ell]|\bigr) - \ln\bigl(1 + 10|X[k,\ell-1]|\bigr)\Big) \tag{8-13}$$

Sample both video impact envelope $v[\ell]$ and audio onset envelope $a[\ell]$ at common rate $f_r$ (e.g., $100\ \mathrm{Hz}$, $10\ \mathrm{ms}$/frame), remove means, and compute normalized cross-correlation over integer lags $k \in [-L_{\max}, +L_{\max}]$:

$$R[k] = \frac{\sum_{\ell} \tilde{v}[\ell]\,\tilde{a}[\ell + k]}{\|\tilde{\mathbf{v}}\|_2\,\|\tilde{\mathbf{a}}\|_2}, \qquad k^* = \arg\max_{k} R[k] \tag{8-14}$$

Positive $k > 0$ means $a[\ell + k]$ aligns with $v[\ell]$ (audio lags video). To break past $10\ \mathrm{ms}$ integer quantization, fit a quadratic parabola through peak neighbors $(R[k^*-1], R[k^*], R[k^*+1])$ and solve for its zero-derivative vertex $\delta^*$:

$$\delta^* = \frac{R[k^* - 1] - R[k^* + 1]}{2\bigl(R[k^* - 1] - 2R[k^*] + R[k^* + 1]\bigr)}, \qquad \hat{\Delta}_{\mathrm{AV}} = \frac{k^* + \delta^*}{f_r} \times 1000\ \mathrm{ms} \tag{8-15}$$

**Degenerate limit and check**: For symmetric synchronized envelopes, $R[k^*-1] = R[k^*+1]$ yields exact $\delta^* = 0$. Across six ground-truth lags $\{-80, -30, 0, +40, +120, +200\}\ \mathrm{ms}$ in `E08-10`, parabolic cross-correlation recovers every lag within **$0.0112\ \mathrm{ms}$**, flagging $-80\ \mathrm{ms}$ and $+200\ \mathrm{ms}$ out of bounds while passing $-30, 0, +40, +120\ \mathrm{ms}$.

#### 3. Cross-Rate Scaled RoPE and Streaming Audio Sink Tokens

Inside a neural backbone, video latents run at $r_v \in \{8, 24, 25\}\ \mathrm{FPS}$ while audio latents run at $r_a \in \{21.5, 25, 43.07\}\ \mathrm{Hz}$. Sharing identical 1D RoPE frequencies $\theta_j = 10000^{-2j/d_h}$ assigns unequal indices $p_v = r_v t_{\mathrm{sec}} \ne p_a = r_a t_{\mathrm{sec}}$ to the same wall-clock second $t_{\mathrm{sec}}$, causing severe relative phase drift across attention dot products.

**MMAudio** (`2412.15322`) and **Ovi** (`2510.01284`) eliminate phase drift with **Scaled RoPE**, rescaling audio angular frequencies by the rate ratio $r_v / r_a$:

$$\theta_j^{(\mathrm{aud})} = \theta_j^{(\mathrm{vid})} \cdot \frac{r_v}{r_a} \implies \theta_j^{(\mathrm{aud})}\, p_a = \left(\theta_j^{(\mathrm{vid})} \frac{r_v}{r_a}\right)\!(r_a t_{\mathrm{sec}}) = \theta_j^{(\mathrm{vid})}\, p_v \tag{8-16}$$

In `E08-11` ($r_v = 25\ \mathrm{Hz}$, $r_a = 43.0664\ \mathrm{Hz}$), unscaled RoPE accumulates $3.0705\ \mathrm{rad}$ wrapped phase error by $t_{\mathrm{sec}} = 1.0\ \mathrm{s}$ (nearly complete phase inversion), whereas Eq. (8-16) drives phase error to machine zero ($10^{-15}\ \mathrm{rad}$) at both $1.0\ \mathrm{s}$ and $3.5\ \mathrm{s}$.

Streaming chunk-causal JAVG (such as **OmniForcing**, `2603.11647`) faces a second numerical trap: dense video patches far outnumber sparse audio tokens, so during quiet visual scenes Softmax forces $100\%$ cross-attention mass onto noisy audio keys, amplifying background hiss.

OmniForcing prepends a learnable **Audio Sink Token** $(\mathbf{k}_{\mathrm{sink}}, \mathbf{v}_{\mathrm{sink}})$ carrying **identity RoPE (zero rotation)** to absorb excess attention safely during silence. In `E08-11`, the sink absorbs $74.08\%$ of silent attention mass and cuts noise output norm from $2.0799$ to $0.5390$.

![Figure 43: Cross-correlation DeSync curves for synced vs. +120 ms lagging Foley against the asymmetric ITU-R BT.1359 tolerance window ([-45, +125] ms)](../figures_en/fig43_ch08_av_sync_offset_curve.png)

> **Audition Comparison (Shared Export Gain `0.6680`; lower volume first, no autoplay)**: Rendered by [`generate_ch08_audio.py`](../codes/chapters/ch08/examples/generate_ch08_audio.py) at $16\ \mathrm{kHz}$ for four visual impacts at $[0.40, 1.00, 1.60, 2.20]\ \mathrm{s}$ and verified via `MANIFEST.json` and `--check`:
>
> | Audio Clip | Shared Gain | RMS / Peak (dBFS) | Measured `DeSync` | Listening & Timing Cue |
> |---|---|---|---|---|
> | [`ch08_av_in_sync.wav`](../codes/chapters/ch08/audio/ch08_av_in_sync.wav) | `0.6680` | $-27.22$ / $-1.11$ | **$+0.01\ \mathrm{ms}$** | All 4 strikes lock onto visual impacts well inside the $\pm 50\ \mathrm{ms}$ Foley zone |
> | [`ch08_av_desync_120ms.wav`](../codes/chapters/ch08/audio/ch08_av_desync_120ms.wav) | `0.6680` | $-26.95$ / $-1.75$ | **$+119.98\ \mathrm{ms}$** | Shifted $+120\ \mathrm{ms}$ late, brushing the $+125\ \mathrm{ms}$ lag boundary with audible drag |

<a name="sec-8-3-2"></a>

### 8.3.2 Synchronized V2A Foley Dubbing: From Semantic Adapters to MMAudio, ThinkSound, Kling-Foley, and HunyuanVideo-Foley

Video-to-Audio (V2A) dubbing advanced through three clear waves from coarse semantic scoring to frame-locked, chain-of-thought-guided Foley production:

1. **Early semantic bridges and adapters (2023–2024)**: **V2A-Mapper** (`2308.09300`) projected CLIP features into AudioLDM's CLAP text space without tight sync; **Seeing and Hearing** (`2402.17723`) used ImageBind classifier guidance between frozen generators; **FoleyCrafter** (`arXiv:2407.01494`) injected parallel semantic adapters and onset detectors into pretrained T2A LDMs; **MultiFoley** (`2411.17698`) conditioned 48 kHz Foley jointly on video, text, and reference audio.
2. **Multimodal flow-matching synchronization and CoT planning (late 2024–2025)**:
   - **MMAudio** (Cheng et al., `arXiv:2412.15322`): overcame scarce paired AV data by jointly training an **MM-DiT** with OT-CFM across large audio-text and AV corpora. Dual-rate vision encoding pairs **8 FPS CLIP** semantics with **25 FPS Synchformer** (`arXiv:2401.16423`) motion cues via framewise AdaLN and Scaled RoPE Eq. `(8-16)`. On `VGGSound`, `MMAudio-L-44.1kHz` (1.03B) slashes `DeSync` from FoleyCrafter's `1.225 s` down to **`0.442 s`** and `FD_PaSST` from `140.09` to **`60.6`** in `1.96 s` (**`L06` CC-BY-NC-4.0 weights**).
   - **AudioX** (Tian et al., `arXiv:2503.10522`): unifies text, video, image, music, and audio prompts via Multimodal Adaptive Fusion (`MAF`), reaching `VGGSound` V2A `FAD 1.15 / IS 11.69` and TV2A `IS 12.90` (**`L19` CC-BY-NC-4.0**).
   - **DeepSound-V1** (`arXiv:2503.22208`) and **ThinkSound** (Liu et al., `arXiv:2506.21448`): add an MLLM Chain-of-Thought (CoT) acoustic planning stage identifying off-screen sources, cuts, and material physics before flow-matching synthesis and interactive editing. On ThinkSound Tab. 1, enabling CoT cuts `FD` from `39.84` to **`34.56`** and boosts `MOS-Q` (`3.91 → 4.02`) and `MOS-A` (**`4.18`**) in `1.07 s` (**`L19` NC research + Stability VAE**).
3. **Industrial arbitrary-length Foley and representation alignment (late 2025–2026)**:
   - **Kling-Foley** (Wang et al., Kuaishou, `arXiv:2506.19774`): pairs MM-DiT and conditional flow matching for arbitrary-length frame-locked Foley and releases the open industrial **`Kling-Audio-Eval`** benchmark.
   - **HunyuanVideo-Foley** (Shan et al., Tencent, `arXiv:2508.16930`): builds a hybrid DiT ($N_1$ multimodal + $N_2$ audio-only blocks) over 48 kHz **DAC-VAE** latents using SigLIP-2 and CLAP, adding **ATST-Frame REPA** alignment Eq. `(8-9)` so visual gradients never drown acoustic detail. It achieves `FD_PANNs 6.07` / `PQ 6.12` / `DeSync 0.54 s` on `Kling-Audio-Eval` and `MOS-Q 4.14` / `MOS-T 4.15` on `MovieGen-Audio-Bench`. **Compliance Alert (`L18`)**: its license **explicitly prohibits use in the EU, UK, and South Korea** plus a 100M MAU cap.
   - **Mirelo SFX 2.0 (Commercial Production Note, Oct 2026)**: no public paper; exemplifies studio 10-minute frame-locked Foley with **Preserve Speech**, negative prompting, and multi-stem DAW export.

The table below summarizes V2A Foley architectures, same-harness benchmarks from [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json) **`Matrix 7` (Sub-table A)**, and four-layer license bounds:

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

![Figure 114: Native joint audio-video diffusion backbones showing symmetric twin-tower bidirectional cross-attention and Scaled RoPE alignment](../figures_en/fig114_concept_joint_av_ltx2.png)

#### 1. Three Core Architectural Mechanics of Unified Audio-Video DiTs

Linking 3D video latents ($T_v \times H_v \times W_v$) with 1D audio latents ($T_a$) inside one DiT (**Figure 114**) relies on three essential designs:

1. **Modality-isolated QKV / AdaLN-Zero and dual topologies**: One second of video emits thousands of spacetime tokens versus tens of audio frames; sharing all weights lets dense visual gradients crush acoustics. Open JAVG therefore splits into two families: **unified multimodal DiTs (`LTX-2`, `JavisDiT++`)** use modality-specific `AdaLN-Zero` and linear `Q/K/V` projections inside shared joint self-attention, while **symmetric twin-tower stitching (`Ovi`, `UniVerse-1`)** mirrors a pretrained video DiT (Wan 2.1/2.2) with a matching audio DiT linked by blockwise bidirectional cross-attention to slash joint pretraining cost.
2. **Unified 3D-video / 1D-audio temporal RoPE phase lock**: Video applies 3D RoPE across time $p_v = r_v t$ and space $(h, w)$, whereas audio applies 1D temporal RoPE across $p_a = r_a t$. Rescaling audio rotary frequencies via Eq. `(8-16)` ($\theta_j^{(\mathrm{aud})} = \theta_j^{(\mathrm{vid})}(r_v / r_a)$) forces cross-modal temporal attention scores to depend strictly on physical wall-clock lag $\Delta t = t_v - t_a$:

$$
\left\langle \mathbf{R}\!\left(\theta^{(\mathrm{vid})}\,r_v t_v\right)\mathbf{q}_{v,t_v},\; \mathbf{R}\!\left(\theta^{(\mathrm{aud})}\,r_a t_a\right)\mathbf{k}_{a,t_a} \right\rangle
= \mathbf{q}_{v,t_v}^\top\,\mathbf{R}\!\left(\theta^{(\mathrm{vid})}\,r_v (t_a - t_v)\right)\mathbf{k}_{a,t_a}
$$

This identity phase-locks every audio frame to all co-occurring spatial patches without face detectors or optical flow, enabling data-driven multi-speaker lip-sync and physical impact timing.

3. **Modality-balanced noise schedules and streaming Audio Sink Tokens**: Because 3D video patches carry higher spatial redundancy than compact 1D audio latents, `LTX-2` and `Ovi` apply decoupled flow-time shifts or balanced loss weights across modalities. For chunk-causal real-time streaming (`OmniForcing`), prepending the zero-rotation **Audio Sink Token** (§8.3.1) absorbs surplus visual cross-attention during quiet shots.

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
| **OmniForcing** | 2026-03, `2603.11647` | **Joint Self-Forcing Distillation** converting offline JAVG (LTX-2) into chunk-causal streaming + **Audio Sink Token** | Single-GPU **~25 FPS real-time streaming** joint AV generation (~$0.7\ \mathrm{s}$ first-frame latency) |

<a name="sec-8-3-4"></a>

### 8.3.4 Failure Boundary

> **Failure Boundary**: Evaluations on **AV-Phys Bench** (`arXiv:2605.07061`, May 2026) show that both closed and open JAVG systems frequently yield to visual priors on **anti-physics prompts** (e.g., *"a feather landing on cotton with a heavy hammer slam"*) or abrupt acoustic scene jumps, and develop exposure-bias AV drift during streaming rollouts past 10 seconds. Whenever speaking subjects are occluded, off-frame, or murmuring simultaneously, 2D visual sync cues also degrade sharply.

---

<a name="sec-8-4"></a>

## 8.4 Instruction-Based Audio Editing and Universal Prompted Separation (Deep Dive: Meta SAM Audio)

In post-production, film mixing, and agent front-ends, users often want **surgical edits to an existing recording** rather than synthesis from scratch: removing a siren from a street interview, pulling lead guitar out of a live rehearsal, or replacing seconds 3–5 of applause with rain. This capability underwent a major architectural transition from **discriminative time-frequency masking** to **generative multimodal-prompted dual-stem flow matching**.

<a name="sec-8-4-1"></a>

### 8.4.1 From Discriminative Masks to Generative Flow-Matching Editing: AUDIT, AudioSep, FlowSep, and InstructAudio

Early text-queried separation and editing developed along two complementary lines:

1. **Discriminative time-frequency masking (AudioSep & CLAPSep, `arXiv:2308.05037`, `arXiv:2402.17455`)**: **AudioSep** guides a ResUNet with a frozen CLAP text encoder to predict soft STFT masks $M(k,\ell) \in [0, 1]$; **CLAPSep** (Ma et al., `arXiv:2402.17455`) adds positive/negative multimodal text-and-audio queries for sharper target extraction. Discriminative masks conserve energy and run fast, yet hit a physical ceiling on **heavily overlapped mixes** where tangled phases force a trade-off between bleed and spectral hollowing ("underwater metallic noise").
2. **Generative latent diffusion and flow-matching editing (AUDIT, AudioEditor, FlowSep, InstructAudio, and Audio-Omni)**:
   - **AUDIT** (`arXiv:2304.00830`): feeds input audio latents plus T5 edit instructions (add, drop, replace, inpaint, super-resolve) directly into an LDM without requiring full target captions.
   - **AudioEditor** (`arXiv:2409.12466`): enables training-free zero-shot editing via DDIM null-text inversion and cross-attention map replacement.
   - **FlowSep** (`arXiv:2409.07614`): replaces discriminative masks with **generative OT-CFM** inside a Mel VAE latent space, resynthesizing occluded harmonics cleanly to curb bleed and spectral hollowing.
   - **InstructAudio** (`arXiv:2511.18487`) and **Audio-Omni** (`arXiv:2604.10708`): unify conversational instruction parsing with versatile speech, music, and SFX editing.

Still, two gaps remained: **single-modality prompts**—text alone cannot easily pinpoint *"the speaker in red on the left"* or *"only the cough at 1.2–2.8 s"*—and **unconstrained single-stem outputs**, where generative separators hallucinate absent notes or drop subtle background cues. **Meta SAM Audio** was engineered to close both gaps at once.

<a name="sec-8-4-2"></a>

### 8.4.2 Deep Architecture Anatomy of Meta SAM Audio: DAC-VAE Dual-Stem Latents and Tri-Modal Prompting

**Meta SAM Audio** (`arXiv:2512.18099`, Dec 2025) brings vision's *Segment Anything* interaction paradigm to $48\ \mathrm{kHz}$ universal audio, unifying speech, music, and environmental sound separation inside one flow-matching DiT built on four core design choices:

#### 1. 48 kHz DAC-VAE Continuous Latents and Channel-Stacked Dual-Stem Output

SAM Audio modifies Descript Audio Codec (DAC) by replacing discrete RVQ bottlenecks with a continuous Gaussian VAE (**DAC-VAE**), compressing $48\ \mathrm{kHz}$ full-band audio to **$25\ \mathrm{Hz}$** ($40\ \mathrm{ms}$/frame, exact ratio $48{,}000 / 25 = 1{,}920\times$) into continuous matrices $\mathbf{z} \in \mathbb{R}^{T \times 128}$.

Rather than generating only the target source, SAM Audio concatenates the **target latent** $\mathbf{z}_{\mathrm{tgt}} \in \mathbb{R}^{T \times 128}$ and the **residual background latent** $\mathbf{z}_{\mathrm{res}} \in \mathbb{R}^{T \times 128}$ (everything else in the mix) along the channel dimension into a joint $\mathbb{R}^{T \times 256}$ OT-CFM target:

$$\mathbf{x}_1 = \bigl[\mathbf{z}_{\mathrm{tgt}} \;\|\; \mathbf{z}_{\mathrm{res}}\bigr] \in \mathbb{R}^{T \times 256}, \qquad \mathbf{x}_\tau = (1 - \tau)\mathbf{x}_0 + \tau \mathbf{x}_1, \qquad \mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{T\times 256}) \tag{8-17}$$

Predicting both stems jointly forces the model at every step to account for both what stays and what leaves, imposing soft waveform-domain conservation after DAC-VAE decoding ($\mathrm{Dec}(\mathbf{z}_{\mathrm{tgt}}) + \mathrm{Dec}(\mathbf{z}_{\mathrm{res}}) \approx \mathbf{x}_{\mathrm{mix}}$) that sharply curtails bleed and generative hallucination.

![Figure 115: Meta SAM Audio 48 kHz DAC-VAE dual-stem channel-concatenated flow matching and tri-modal prompting architecture](../figures_en/fig115_concept_sam_audio_dual_stem.png)

#### 2. Mixture Conditioning and Tri-Modal Prompt Injection Topology

As shown in **Figure 115**, SAM Audio's DiT accepts the mixture encoding plus any combination of three prompt modalities, matched to each modality's temporal geometry:

| Conditioning Input | Front-End Encoder | Latent Geometry & Alignment | DiT Injection Pathway |
|---|---|---|---|
| **Original Mixture** | Frozen DAC-VAE encoder | $\mathbf{z}_{\mathrm{mix}} \in \mathbb{R}^{T \times 128}$ (exact 25 Hz frame lock) | **Channel-concatenated** with noisy state $\mathbf{x}_\tau \in \mathbb{R}^{T\times 256}$ |
| **Text Prompt** | Frozen **T5-base** | Variable-length semantic token sequence $\mathbf{c}_{\mathrm{text}}$ | **Dedicated cross-attention** inside every DiT block |
| **Visual Object Masks** | Meta **PE-AV** (+ SAM 2 masks) | Framewise sounding-object visual features resampled to 25 Hz ($\mathbf{c}_{\mathrm{vis}}$) | **Channel-concatenated** onto the 25 Hz latent grid |
| **Temporal Span Anchors** | Framewise span encoder | Maps start/end timestamps to 25 Hz discrete anchors (`+` active / `<sil>` inactive) | **Channel-concatenated** onto the 25 Hz latent grid |

In `E08-15`, encoding two spans $[(0.4, 1.0), (1.8, 2.4)]\ \mathrm{s}$ across $3.0\ \mathrm{s}$ ($75$ frames) activates exactly $30$ `+` frames ($40.0\%$), concatenating cleanly with dual-stem, mixture, and visual channels into one frame-aligned tensor.

#### 3. Model Sizes, Time Modulation, and Auxiliary AED Alignment Loss

SAM Audio releases three open DiT scales (counting DiT parameters only, excluding frozen T5-base, PE-AV, and DAC-VAE): **`sam-audio-small`** (~500M, 12 layers, auxiliary alignment at block 2), **`sam-audio-base`** (~1B, 16 layers, block 4), and **`sam-audio-large`** (~3B, 22 layers, block 6). Primary-source transparency note: the paper does not disclose exact hidden widths, head counts, auxiliary loss weight $\lambda_{\mathrm{aux}}$, or the external AED teacher checkpoint ID.

A shared MLP maps flow time $\tau \in [0, 1]$ to global modulation parameters combined with per-layer learned depth biases for AdaLN and residual gating. Training sums OT-CFM velocity regression with early-layer **Audio Event Detection (AED) teacher alignment** (cognate with §8.1.3 REPA):

$$\mathcal{L}_{\mathrm{SAM\text{-}Audio}}(\theta) = \mathbb{E}_{\tau,\mathbf{x}_0,\mathbf{x}_1,\mathbf{c}}\!\Big[\big\|\mathbf{v}_\theta(\mathbf{x}_\tau, \tau \mid \mathbf{z}_{\mathrm{mix}}, \mathbf{c}_{\mathrm{text}}, \mathbf{c}_{\mathrm{vis}}, \mathbf{c}_{\mathrm{span}}) - (\mathbf{x}_1 - \mathbf{x}_0)\big\|_2^2\Big] + \lambda_{\mathrm{aux}}\,\mathcal{L}_{\mathrm{aux}}\!\bigl(\mathrm{MLP}_\ell(\mathbf{h}^{(\ell)}),\; \mathbf{f}_{\mathrm{AED}}\bigr) \tag{8-18}$$

#### 4. Inference Pipeline: 16-Step Midpoint ODE, CFG, and $k=8$ Perceptual Reranking (SAJ)

At inference, SAM Audio samples $k = 8$ Gaussian seeds $\mathbf{x}_0^{(j)} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ in parallel, integrating each with **$N = 16$ Midpoint ODE steps** plus CFG ($64$ DiT passes per candidate at $w_{\mathrm{cfg}} = 3.0$; `E08-13`), splitting $(\hat{\mathbf{z}}_{\mathrm{tgt}}^{(j)}, \hat{\mathbf{z}}_{\mathrm{res}}^{(j)})$ and decoding to $48\ \mathrm{kHz}$ dual waveforms.

It then applies **test-time compute scaling (Best-of-$k$ reranking)**: frozen **CLAP** (or ImageBind for visual prompts) paired with reference-free **SAM-Audio-Judge (SAJ)** scores all $k = 8$ candidates and outputs the highest-ranked separation.

<a name="sec-8-4-3"></a>

### 8.4.3 Dual-Stem Energy Conservation, SI-SDR Scale Invariance, and Best-of-k Reranking

#### 1. SI-SDR Derivation and Positive Scale-Invariance Proof

Because mild overall gain differences do not affect perceived separation quality, evaluation uses **Scale-Invariant Signal-to-Distortion Ratio (SI-SDR)**. For zero-mean reference target $\mathbf{s} \in \mathbb{R}^{N}$ and estimate $\hat{\mathbf{s}} \in \mathbb{R}^{N}$, project $\hat{\mathbf{s}}$ orthogonally onto the ray $\{\alpha \mathbf{s}\}$:

$$\alpha^* = \arg\min_{\alpha} \|\hat{\mathbf{s}} - \alpha \mathbf{s}\|_2^2 = \frac{\langle \hat{\mathbf{s}}, \mathbf{s} \rangle}{\|\mathbf{s}\|_2^2}, \qquad \mathbf{e}_{\mathrm{noise}} = \hat{\mathbf{s}} - \alpha^* \mathbf{s}, \qquad \mathrm{SI\text{-}SDR}(\mathbf{s}, \hat{\mathbf{s}}) = 10\log_{10}\frac{\|\alpha^*\mathbf{s}\|_2^2}{\|\hat{\mathbf{s}} - \alpha^*\mathbf{s}\|_2^2} \tag{8-19}$$

Verify **strict positive scale invariance** step by step for any scalar gain $c > 0$ ($\hat{\mathbf{s}}' = c\hat{\mathbf{s}}$):

$$\begin{aligned}
\alpha' &= \frac{\langle c\hat{\mathbf{s}}, \mathbf{s} \rangle}{\|\mathbf{s}\|_2^2} = c\,\alpha^*, \qquad
\mathbf{e}_{\mathrm{noise}}' = c\hat{\mathbf{s}} - (c\alpha^*)\mathbf{s} = c\,\mathbf{e}_{\mathrm{noise}}, \\
\mathrm{SI\text{-}SDR}(\mathbf{s}, c\hat{\mathbf{s}}) &= 10\log_{10}\frac{\|c\alpha^*\mathbf{s}\|_2^2}{\|c\mathbf{e}_{\mathrm{noise}}\|_2^2} = 10\log_{10}\frac{c^2\|\alpha^*\mathbf{s}\|_2^2}{c^2\|\mathbf{e}_{\mathrm{noise}}\|_2^2} = \mathrm{SI\text{-}SDR}(\mathbf{s}, \hat{\mathbf{s}})
\end{aligned} \tag{8-20}$$

**Degenerate limit and check**: By projection orthogonality $\langle \mathbf{s}_{\mathrm{tgt}}, \mathbf{e}_{\mathrm{noise}} \rangle = 0$, orthogonal noise with $1/100$ of target power yields exact $10\log_{10}(100) = 20.00\ \mathrm{dB}$ at any positive gain; in `E08-14`, scaling by $3.7\times$ changes SI-SDR by $< 4\times 10^{-13}\ \mathrm{dB}$.

#### 2. Linear Mixture-Conservation Projection and Best-of-$k$ Reranking Bounds

For dual-stem estimates $(\hat{\mathbf{s}}_{\mathrm{tgt}}, \hat{\mathbf{s}}_{\mathrm{res}})$, define mixture consistency error $\mathbf{e}_{\mathrm{cons}} = \mathbf{x}_{\mathrm{mix}} - (\hat{\mathbf{s}}_{\mathrm{tgt}} + \hat{\mathbf{s}}_{\mathrm{res}})$ and relative conservation error $\epsilon_{\mathrm{cons}} = \|\mathbf{e}_{\mathrm{cons}}\|_2 / \|\mathbf{x}_{\mathrm{mix}}\|_2$.

When workflows require exact lossless mixture reconstruction (such as film-stem replacement), apply orthogonal least-squares conservation projection:

$$\tilde{\mathbf{s}}_{\mathrm{tgt}} = \hat{\mathbf{s}}_{\mathrm{tgt}} + \frac{1}{2}\mathbf{e}_{\mathrm{cons}}, \qquad \tilde{\mathbf{s}}_{\mathrm{res}} = \hat{\mathbf{s}}_{\mathrm{res}} + \frac{1}{2}\mathbf{e}_{\mathrm{cons}} \implies \tilde{\mathbf{s}}_{\mathrm{tgt}} + \tilde{\mathbf{s}}_{\mathrm{res}} \equiv \mathbf{x}_{\mathrm{mix}} \tag{8-21}$$

In `E08-14`, Eq. (8-21) reduces unconstrained $9.85\%$ conservation error to machine zero ($6.7\times 10^{-17}$) while preserving $+15.61\ \mathrm{dB}$ SI-SDRi.

Finally, examine **Best-of-$k$ reranking**: if true quality $Q_j$ and judge score $S_j = w_{\mathrm{clap}} s_{\mathrm{clap},j} + w_{\mathrm{saj}} s_{\mathrm{saj},j}$ across $k$ random ODE draws are jointly normal with correlation $\rho \in [0, 1]$, picking $j^* = \arg\max_j S_j$ yields expected true gain proportional to $\rho$ times the standard normal maximum order statistic:

$$\Delta Q_{\mathrm{Bo}k} = \mathbb{E}\!\left[Q_{j^*} - \bar{Q}\right] \approx \rho\,\sigma_Q\,\mathbb{E}\!\left[\max_{1 \le j \le k} Z_j\right] \tag{8-22}$$

In `E08-16`, well-calibrated CLAP + SAJ grows real separation gain monotonically across $k = 1 \to 2 \to 4 \to 8$ ($0.0 \to +1.46 \to +2.06 \to +2.90\ \mathrm{dB}$) with clear logarithmic diminishing returns; once an out-of-domain judge loses correlation ($\rho \approx 0$), gain collapses to noise ($+0.29\ \mathrm{dB}$) while burning $8\times$ compute.

![Figure 44: Meta SAM Audio dual-stem mixture conservation audit, SI-SDRi gains, and Best-of-k reranking curves](../figures_en/fig44_ch08_sam_audio_stem_snr.png)

> **Audition Comparison (4 Tracks, Shared Export Gain `0.7879`; lower volume first, no autoplay)**: Synthesized by [`generate_ch08_audio.py`](../codes/chapters/ch08/examples/generate_ch08_audio.py) at $16\ \mathrm{kHz}$ showing harmonic chords + percussion residual = linear mix and blind dual-stem conserving separation (zero ground-truth leakage):
>
> | Audio Clip | Shared Gain | RMS / Peak (dBFS) | `SI-SDR` vs. Target | Listening & Separation Audit |
> |---|---|---|---|---|
> | [`ch08_chord_target.wav`](../codes/chapters/ch08/audio/ch08_chord_target.wav) | `0.7879` | $-16.97$ / $-7.75$ | Reference anchor | Clean 4-bar sustained C–F–G–C harmonic chord progression (target stem) |
> | [`ch08_percussion_residual.wav`](../codes/chapters/ch08/audio/ch08_percussion_residual.wav) | `0.7879` | $-20.45$ / $-5.03$ | Interferer stem | 16-beat crisp broadband snare & shaker transients (residual stem) |
> | [`ch08_mixture_sum.wav`](../codes/chapters/ch08/audio/ch08_mixture_sum.wav) | `0.7879` | $-15.36$ / $-1.11$ | $+3.472\ \mathrm{dB}$ | Exact linear waveform sum; dense percussion masks sustained chord tails |
> | [`ch08_sam_separated_target.wav`](../codes/chapters/ch08/audio/ch08_sam_separated_target.wav) | `0.7879` | $-18.32$ / $-7.87$ | **$+15.807\ \mathrm{dB}$** | Blind dual-stem Wiener separation: **SI-SDRi $+12.334\ \mathrm{dB}$** (from unrounded values), residual bleed $0.36\%$, `0.0` conservation error |

> **Cross-Chapter Architectural Bridge: Prompted Separation (§8.4) ↔ Generative Speech Enhancement & Source Separation ([Chapter 14 §14.2](14_spatial-array-enhancement-bridge.md#sec-14-2))**
>
> - **Task & Prompting Boundary**: Here, **SAM Audio** (gated SAM License `L13`), **AudioSep**, and **CLAPSep** perform **open-vocabulary universal separation** across speech, instruments, and ambient sound via text, visual masks, or spans for offline post-production. By contrast, [Chapter 14 §14.2](14_spatial-array-enhancement-bridge.md#sec-14-2) governs **speech-centric enhancement, blind separation, and universal restoration** under tight ASR-fidelity and latency budgets—spanning discriminative `MossFormer2` (`24.1 dB` SI-SDRi on WSJ0-2mix), Observation Adding (OA), and generative `AnyEnhance`, `LLaSE-G1`, `Miipher-2`, and URGENT 2026 #1 `UniPASE`.
> - **Evaluation Red Line**: Generative separation alters waveform phase and gain, invalidating raw samplewise `SI-SDR`; evaluate with reference-free **SAJ**, **Meta Audiobox-Aesthetics** (`arXiv:2502.05139`), and human blind panels (see [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json) **`Matrix 7` Sub-table C**).

<a name="sec-8-4-4"></a>

### 8.4.4 Failure Boundary

> **Failure Boundary**: Generative dual-stem separation combining 16-step Midpoint ODE, CFG, and $k=8$ reranking (Meta SAM Audio, gated SAM License `L13`) consumes $8 \times 64 = 512$ DiT passes—an **offline studio post-production architecture**, unsuitable for $<50\ \mathrm{ms}$ live call denoising (covered in [Chapter 14 §14.2](14_spatial-array-enhancement-bridge.md#sec-14-2)). Furthermore, when reference-free judges (CLAP / SAJ) lose calibration on niche instruments or dense reverb ($\rho \to 0$), scaling $k$ wastes compute and amplifies biased picks.

---

<a name="sec-8-5"></a>

## 8.5 Failure Boundaries and 16 Exercises (E08-01 to E08-16)

<a name="sec-8-5-1"></a>

### 8.5.1 Master Table of Core Mechanism Failure Boundaries

Review this quick-reference ledger of falsifiable failure boundaries across Chapter 8's four generative and separation pillars:

| Mechanism Module | Operating Premise | Falsifiable One-Sentence Failure Boundary | Engineering Remedy / Alternative |
|---|---|---|---|
| **OT-CFM + AdaLN-Zero + Dual-CFG** | $10\text{–}25$ step NAR full-band SFX & music generation | Pushing $w_{\mathrm{cfg}} > 7$ drives latents off manifold into VAE clipping; $>3$ precisely timed overlapping events trigger omissions or swaps | Lock $w_{\mathrm{cfg}} \in [2.5, 5.0]$ sweet spot; add ThinkSound CoT scripts or explicit timestamps, and audit `L17/L19` licenses |
| **Open-Loop AR Full-Song LM** | Short-to-medium clips needing sharp lyric articulation | Without periodic anchors, timing drift diverges via Eq. (8-11), causing tempo wander and tonal drift past 3 minutes | Switch to symbolic-planned MoT or hybrid LM+DiT (YuE2 / ACE-Step 1.5 / DiffRhythm 2 / StepAudio 3 Music); watch `L20` SongBloom relicense |
| **Low-Rate Music MLLMs & V2A/JAVG** | Moderate-tempo music QA & clean single-shot AV sync | $12.5\ \mathrm{Hz}$ encoders suffer $\ge 37\%$ collision collapse on fast 32nd notes; anti-physics prompts yield to visual priors | Pair symbolic scores or higher-rate front-ends; combine 25 FPS Synchformer + REPA + Scaled RoPE + Audio Sink, and audit `L10/L18` |
| **Generative Dual-Stem Separation (SAM Audio)** | Offline studio multimodal separation & editing | $k=8$ with 16-step Midpoint costs 512 NFE (non-streaming); generative phase shifts invalidate raw SI-SDR and uncalibrated judges ($\rho\approx 0$) collapse reranking | Use [Chapter 14 §14.2](14_spatial-array-enhancement-bridge.md#sec-14-2) causal/generative SE for live calls; add Eq. (8-21) hard conservation & SAJ panels |

<a name="sec-8-5-2"></a>

### 8.5.2 16 Zero-GPU Exercises (E08-01 to E08-16)

All 16 exercises run deterministically in pure NumPy without a GPU via [`chapter08_experiments.py`](../codes/chapters/ch08/chapter08_experiments.py), backed by [`flow_matching_dit.py`](../codes/chapters/ch08/core/flow_matching_dit.py), [`av_sync_sam_audio.py`](../codes/chapters/ch08/core/av_sync_sam_audio.py), and the 6-clip audio generator [`generate_ch08_audio.py`](../codes/chapters/ch08/examples/generate_ch08_audio.py). Run from the repository root to verify all 16 results in under $0.1\ \mathrm{s}$:

```bash
.venv/bin/python -m codes.chapters.ch08.chapter08_experiments
.venv/bin/python -m codes.chapters.ch08.examples.generate_ch08_audio --check
```

The 16 exercises are organized into two tiers below. Work through the core DiT, flow-matching, and synchronization set first, then proceed to the advanced AV fusion and SAM Audio separation problems:

| Exercise Tier | IDs | Core Topics & Linked Sections |
|---|---|---|
| **Core & Foundational Exercises** | `E08-01`–`E08-10` | AdaLN-Zero, $v$-prediction & OT-CFM, timing conditioning, Dual-CFG, inpainting & REPA (§8.1), long-form rhythmic drift & symbolic complementarity (§8.2), AV DeSync (§8.3) |
| **★ Advanced & Frontier Exercises** | `E08-11`–`E08-16` | Scaled RoPE & Audio Sink, closed-form FAD/CLAP (§8.3), SAM Audio dual-stem DAC-VAE, conservation projection, span anchors & Best-of-$k$ reranking (§8.4) |

<a id="e08-01"></a>

#### E08-01: AdaLN-Zero DiT Identity Initialization and Non-Zero Conditioning

Run one AdaLN-Zero DiT block (Eqs. (8-1)–(8-2)) on a $4\times 8$ Gaussian latent matrix $\mathbf{X}$ (seed $801$) with a $16$-dim sinusoidal timestep embedding $\mathbf{c}_\tau$ at $\tau = 0.35$.

1. Under all-zero modulation weights and biases, verify the identity error $\|\mathbf{Z} - \mathbf{X}\|_\infty$ and check the finite-difference Jacobian $\partial\mathbf{Z}/\partial\mathbf{X}$ against $\mathbf{I}_8$ on a $2\times 4$ slice.
2. Switch to random modulation weights ($\sigma = 0.25$) and report the conditional displacement $\|\mathbf{Z} - \mathbf{X}\|_2$ and attention gate norm $\|\boldsymbol{\alpha}_1\|_2$.

**Reference Answer**: Setting $\mathbf{W}_{\mathrm{mod}} = \mathbf{0}$ and $\mathbf{b}_{\mathrm{mod}} = \mathbf{0}$ zeros all six modulation vectors, reducing Eq. (8-2) to $\mathbf{Y} = \mathbf{X}$ and $\mathbf{Z} = \mathbf{X}$. The measured identity error is exact $0.0$, and the finite-difference Jacobian matches $\mathbf{I}_8$ within $1.4\times 10^{-10}$.

Once random modulation weights are activated, the attention residual gate opens to $\|\boldsymbol{\alpha}_1\|_2 = 0.410798$ and the block produces a conditional displacement of $\|\mathbf{Z} - \mathbf{X}\|_2 = 1.791313$.

Zero-initializing residual gates lets deep audio DiTs begin training as clean identity maps, preventing gradient blow-up across dozens of stacked blocks.

<a id="e08-02"></a>

#### E08-02: Closed-Form $v$-Prediction Inversion and Low-SNR Stability

Under the cosine variance-preserving schedule $\alpha_\tau = \sin(\frac{\pi}{2}\tau)$, $\sigma_\tau = \cos(\frac{\pi}{2}\tau)$, take $\mathbf{z}_1 = (1.2, -0.8, 0.5, -1.5)^\top$ and $\boldsymbol{\epsilon} = (-0.4, 0.9, -1.1, 0.7)^\top$. Evaluate $\mathrm{SNR}(\tau)$ and Eq. (8-4) reconstruction error across $\tau \in \{0.05, 0.50, 0.95\}$, then compare $\epsilon$-prediction vs. $v$-prediction error amplification at $\tau = 0.05$.

**Reference Answer**: Using $\mathrm{SNR}(\tau) = 10\log_{10}(\alpha_\tau^2/\sigma_\tau^2)$ yields $-22.08\ \mathrm{dB}$ at $\tau = 0.05$, $0.0\ \mathrm{dB}$ at $\tau = 0.50$, and $+22.08\ \mathrm{dB}$ at $\tau = 0.95$. Applying Eq. (8-4) ($\hat{\mathbf{z}}_1 = \alpha_\tau \mathbf{z}_\tau - \sigma_\tau \mathbf{v}_\tau$) recovers $\mathbf{z}_1$ to machine precision ($2.22\times 10^{-16}$ max error).

At the low-SNR endpoint $\tau = 0.05$, inverting $\epsilon$-prediction via $(\mathbf{z}_\tau - \sigma_\tau\hat{\boldsymbol{\epsilon}})/\alpha_\tau$ amplifies noise error by $1/\alpha_{0.05} = 12.7455\times$. In contrast, $v$-prediction scales velocity error by only $\sigma_{0.05} = 0.9969\times$ ($< 1$).

Eliminating the $1/\alpha_\tau$ singularity near pure noise is why audio latent diffusion systems such as Stable Audio rely on $v$-prediction for full-SNR stability.

<a id="e08-03"></a>

#### E08-03: OT-CFM Straightness vs. Curved VP Curvature and ODE Error

Given 4D endpoints $\mathbf{z}_0 = (1.0, 0.0, -0.8, 0.6)^\top$ and $\mathbf{z}_1 = (-0.5, 1.2, 0.9, -0.4)^\top$, compare OT-CFM linear interpolation (Eq. (8-5)) against the curved trigonometric VP arc $\mathbf{z}(\tau) = \cos(\frac{\pi}{2}\tau)\mathbf{z}_0 + \sin(\frac{\pi}{2}\tau)\mathbf{z}_1$. Compute tortuosity $\rho_{\mathrm{len}}$ and curvature $S_{\mathrm{curv}}$ (Eq. (8-6)), plus Euler and Midpoint endpoint errors at $1, 4$, and $16$ steps.

**Reference Answer**: Because OT-CFM has constant velocity $\mathbf{z}_1 - \mathbf{z}_0$, its tortuosity is $\rho_{\mathrm{len}} = 1.000000$, its curvature is $S_{\mathrm{curv}} = 0.0$, and 1-step Euler achieves exact $0.0$ error. The curved VP arc bends outward with $\rho_{\mathrm{len}} = 1.026693$ and $S_{\mathrm{curv}} = 0.462397$.

Integrating the curved VP field reveals strong solver sensitivity:

| ODE Solver & Steps | Curved VP Endpoint $L_2$ Error | Convergence Behavior |
|---|---|---|
| 4-step Euler (1st order) | $0.289519$ | Large tangent drift off the arc |
| 4-step Midpoint (2nd order) | $0.020367$ | $14.2\times$ smaller error than 4-step Euler |
| 16-step Midpoint (2nd order) | $0.001392$ | $4\times$ more steps cut error $14.6\times$ ($\approx O(h^2)$) |

Straighter probability flows minimize ODE truncation error directly, explaining why OT-CFM audio generators need far fewer sampling steps than curved diffusion paths.

<a id="e08-04"></a>

#### E08-04: Stable Audio Timing-Conditioning Position Disambiguation

Using a $32$-dim Stable Audio Fourier timing encoder (maximum reference duration $512\ \mathrm{s}$), encode four $10\ \mathrm{s}$ windows: intro $(0, 180)$, chorus $(60, 180)$, outro $(170, 180)$, and standalone short SFX $(0, 10)$. Compute normalized end-of-window progress and pairwise embedding cosine similarities.

**Reference Answer**: The encoder combines normalized start time, total duration, and relative start/end progress. Normalized end progress separates structural roles immediately: intro ends at $10/180 = 0.0556$, whereas both the song outro ($180/180$) and the standalone SFX ($10/10$) reach $1.0000$.

Pairwise cosine similarities confirm clean disambiguation despite identical $10\ \mathrm{s}$ window lengths:

- Intro vs. outro: $0.3009$;
- Intro vs. standalone short SFX: $0.4950$;
- Chorus vs. outro: $0.0614$.

Providing explicit structural coordinates lets a fixed-window DiT open gently on intros and resolve naturally on outros instead of cutting tracks abruptly.

<a id="e08-05"></a>

#### E08-05: Dual-CFG Telescoping Identities and the Clipping Cliff

Take 4D velocities $\mathbf{v}(\varnothing, \varnothing) = (0.2, -0.1, 0.15, 0.05)^\top$, $\mathbf{v}(\mathbf{c}_1, \varnothing) = (0.8, 0.3, 0.15, -0.05)^\top$, and $\mathbf{v}(\mathbf{c}_1, \mathbf{c}_2) = (0.9, 0.4, 0.85, 0.55)^\top$.

1. Verify Eq. (8-7) telescopes identically to single CFG at $w_1 = w_2 = 4.0$, recovers $\mathbf{v}(\mathbf{c}_1, \mathbf{c}_2)$ at $w_1 = w_2 = 1.0$, and quantify its per-step NFE ratio over single CFG.
2. Fixing $w_1 = 3.0$ and clip radius $3.5$, sweep $w_2 \in \{1.0, 3.0, 6.0, 10.0\}$ and measure clipping distortion.

**Reference Answer**: At $w_1 = w_2 = 4.0$, the intermediate $\mathbf{v}(\mathbf{c}_1, \varnothing)$ terms cancel identically, matching single CFG to $4.44\times 10^{-16}$. At $w_1 = w_2 = 1.0$, the formula recovers the unguided joint velocity within $5.55\times 10^{-17}$. Evaluating three branches instead of two raises per-step compute by $3/2 = 1.5\times$.

Sweeping the second modality weight $w_2$ at $w_1 = 3.0$ exposes the saturation cliff:

| Second-Modality Weight $w_2$ | $1.0$ | $3.0$ | $6.0$ | $10.0$ |
|---|---|---|---|---|
| Clipping Distortion ($L_2$ overflow) | $0.000000$ | $0.336014$ | $2.808328$ | $6.379018$ |

Moderate guidance ($w_2 \approx 3$) balances adherence and fidelity, whereas pushing $w_2$ to $6$–$10$ drives latents outside the VAE manifold and triggers harsh clipping artifacts.

<a id="e08-06"></a>

#### E08-06: Masked-ODE Audio Inpainting (DAW Repainting)

Construct a smooth $32$-frame, $6$-channel sinusoidal latent $\mathbf{z}_{\mathrm{known}}$ and mask the central $12$ frames $[10, 22)$. Run a $16$-step Midpoint masked-ODE solver (seed $806$) enforcing Eq. (8-8) clamping at every substep. Verify unmasked context error, inpainted RMSE, and seam jump across frames $9 \to 10$ against a zero-cut splice.

**Reference Answer**: Clamping unmasked frames onto the exact OT-CFM bridge at every substep preserves all $20$ known frames with exact $0.0$ maximum error at $\tau = 1$. Guided by the surrounding context, the $12$ masked frames likewise converge to $0.0$ RMSE.

At the edit boundary $\|\mathbf{z}[10] - \mathbf{z}[9]\|_2$, a naive zero-cut splice produces a jarring $1.5171$ discontinuity (audible click), whereas masked-ODE inpainting lowers the seam jump to $0.3938$—a $74.0\%$ reduction.

Bridge clamping delivers seamless workstation-grade audio repainting without retraining or altering the base DiT architecture.

<a id="e08-07"></a>

#### E08-07: REPA Intermediate Alignment Loss and Analytic Gradient Check

Evaluate Eq. (8-9) negative-cosine REPA alignment between $24\times 10$ DiT hidden states and $24\times 8$ frozen SSL teacher targets via linear projector $\mathbf{W}_{\mathrm{proj}} \in \mathbb{R}^{8\times 10}$ (seed $807$). Verify entry $(2, 5)$ analytic gradient against central finite differences ($\epsilon = 10^{-6}$), then run $60$ gradient-descent steps (step size $0.5$).

**Reference Answer**: Differentiating the framewise cosine similarity yields a tangent-space gradient $-\left(\hat{\mathbf{y}}_t^* - \cos_t\,\hat{\mathbf{p}}_t\right)/(T\|\mathbf{p}_t\|_2)$ per frame. Checking entry $(2, 5)$ against central finite differences confirms an absolute error of only $1.14\times 10^{-11}$.

Over $60$ optimization steps, mean cosine alignment rises monotonically from $0.0420$ at initialization to $0.5843$. In HunyuanVideo-Foley and ACE-Step, aligning early DiT layers to frozen SSL teachers injects semantic structure early and accelerates flow-matching convergence.

<a id="e08-08"></a>

#### E08-08: Four-Minute Song Budgets and 96-Bar Beat-Drift Simulation

Consider a $D = 240\ \mathrm{s}$ (4-minute), $120\ \mathrm{BPM}$ song in $4/4$ time:

1. Using Eq. (8-10), compute full-song sequence lengths for MusicGen ($50\ \mathrm{Hz}$, $4$ codebooks), Stable Audio 2 ($21.5\ \mathrm{Hz}$), HeartCodec ($12.5\ \mathrm{Hz}$), and DiffRhythm 2 ($5\ \mathrm{Hz}$).
2. Over $96$ bars ($64$ trials, seed $808$), compare bar-96 RMS beat drift (Eq. (8-11)) for open-loop AR ($\mu_{\mathrm{bias}} = 2.5\ \mathrm{ms}$, $\sigma_{\mathrm{jit}} = 14.0\ \mathrm{ms}$), 8-bar anchor resets, and a global-grid hybrid LM+DiT ($\sigma_{\mathrm{hyb}} = 12.0\ \mathrm{ms}$).

**Reference Answer**: Sequence budgets span a $40\times$ range across generations: MusicGen requires $48{,}000$ tokens, Stable Audio 2 uses $5{,}160$ frames, HeartCodec uses $3{,}000$ frames, and DiffRhythm 2 compresses a full song to $1{,}200$ frames.

By bar $96$, Eq. (8-11) predicts open-loop AR drift of

$$
\mathrm{RMS}_{\mathrm{AR}}(96) = \sqrt{(96 \times 2.5)^2 + 96 \times 14.0^2} = \sqrt{57{,}600 + 18{,}816} \approx 276.43\ \mathrm{ms}.
$$

Simulation confirms $262.61\ \mathrm{ms}$ RMS drift for open-loop AR (exceeding half a beat), $24.78\ \mathrm{ms}$ with 8-bar anchors, and stationary $12.33\ \mathrm{ms}$ for hybrid LM+DiT. Global metrical conditioning is essential for beat-tight multi-minute song synthesis.

<a id="e08-09"></a>

#### E08-09: Symbolic Pitch Exactness vs. 12.5 Hz Fast-Note Collision Collapse

Consider a fast $160\ \mathrm{BPM}$ passage containing $8$ consecutive 32nd notes. Compute the 16th-note and 32nd-note inter-onset intervals (IOI), map all $8$ note onsets onto a $12.5\ \mathrm{Hz}$ audio codec grid to compute the collision collapse ratio, and contrast with symbolic MIDI intervals for a C-major triad (notes $60, 64, 67$).

**Reference Answer**: At $160\ \mathrm{BPM}$, one quarter note lasts $375.0\ \mathrm{ms}$, giving a 16th-note IOI of $93.75\ \mathrm{ms}$ and a 32nd-note IOI of $46.875\ \mathrm{ms}$. Meanwhile, a $12.5\ \mathrm{Hz}$ neural codec advances in coarse $80.0\ \mathrm{ms}$ frames.

The $8$ consecutive onsets ($0, 46.875, \dots, 328.125\ \mathrm{ms}$) land in only $5$ distinct $80\ \mathrm{ms}$ slots (frames $0$ through $4$), collapsing $(8 - 5)/8 = 0.375$ ($37.5\%$) of note attacks into shared frames.

Symbolic MIDI, by contrast, preserves exact semitone intervals $[4, 7]$ ($400$ and $700$ cents) with zero frame-stride aliasing. Combining symbolic score conditioning with low-rate audio latents yields both musical precision and rich timbre.

<a id="e08-10"></a>

#### E08-10: Cross-Correlation Onset DeSync Estimator and Perceptual Bounds

Generate $3.0\ \mathrm{s}$ audio and visual impulse envelopes at $100\ \mathrm{Hz}$ ($4$ Gaussian peaks of width $15\ \mathrm{ms}$ at $0.50, 1.15, 1.80, 2.35\ \mathrm{s}$). Test six known audio-minus-video lags $\{-80, -30, 0, +40, +120, +200\}\ \mathrm{ms}$ using cross-correlation plus 3-point parabolic refinement (Eqs. (8-14)–(8-15)) and evaluate ITU-R BT.1359 pass/fail limits (Eq. (8-12), $[-45, +125]\ \mathrm{ms}$).

**Reference Answer**: Coarse integer lag search locates the peak within $10\ \mathrm{ms}$, and parabolic sub-sample interpolation refines the offset to a maximum absolute error of just $0.0112\ \mathrm{ms}$ across all six ground-truth lags.

Applying the asymmetric ITU-R BT.1359 human tolerance window $[-45, +125]\ \mathrm{ms}$ classifies the lags as follows:

- **Within tolerance (pass)**: $-30\ \mathrm{ms}$, $0\ \mathrm{ms}$, $+40\ \mathrm{ms}$, and $+120\ \mathrm{ms}$;
- **Out of tolerance (fail)**: $-80\ \mathrm{ms}$ (audio noticeably early) and $+200\ \mathrm{ms}$ (audio visibly late).

Because humans reject audio-leading-video more than twice as strictly as audio-lagging-video, Foley evaluators must track signed offsets rather than unsigned magnitudes alone.

<a id="e08-11"></a>

#### E08-11: ★ Cross-Rate Scaled RoPE and Streaming Audio Sink Token

Verify two cross-modal attention mechanisms:

1. Given $r_v = 25\ \mathrm{Hz}$ video and $r_a = 43.06640625\ \mathrm{Hz}$ audio streams (head dim $64$, base $10{,}000$), compare max wrapped phase error at $1.0\ \mathrm{s}$ and $3.5\ \mathrm{s}$ for unscaled vs. Scaled RoPE (Eq. (8-16)).
2. On $4$ queries attending to $12$ weak noisy keys with large values (seed $811$), compare attention output norm without vs. with an identity-RoPE sink token ($\mathbf{k}_{\mathrm{sink}} = 2.5\mathbf{1}$, $\mathbf{v}_{\mathrm{sink}} = \mathbf{0}$).

**Reference Answer**: Without frequency scaling, index drift between $p_v = 25$ and $p_a = 43.07$ at $t = 1.0\ \mathrm{s}$ drives max wrapped phase error to $3.0705\ \mathrm{rad}$ (near-complete phase reversal). Scaling audio rotary frequencies by $r_v / r_a$ per Eq. (8-16) collapses phase error to $1.78\times 10^{-15}\ \mathrm{rad}$ at $1.0\ \mathrm{s}$ and $7.11\times 10^{-15}\ \mathrm{rad}$ at $3.5\ \mathrm{s}$.

During weak-alignment segments, standard softmax forces $100\%$ weight onto noisy tokens, producing output norm $2.0799$. Prepending the zero-value Audio Sink absorbs $74.08\%$ of surplus attention mass and cuts noisy output norm down to $0.5390$.

<a id="e08-12"></a>

#### E08-12: ★ Minimal Metric Box #3: Closed-Form Gaussian FAD and CLAP Alignment

Compute the exact Fréchet distance (FAD) between $\mathcal{N}\bigl(\mathbf{0}, \mathrm{diag}(1.0, 0.64, 0.25, 0.16)\bigr)$ and $\mathcal{N}\bigl((0.5, -0.3, 0.2, 0.1)^\top, \mathrm{diag}(1.44, 0.81, 0.36, 0.25)\bigr)$, verify the zero self-distance limit, and evaluate CLAP cosine scores of audio embedding $(0.8, 0.5, 0.2, -0.1)^\top$ against matched $(0.75, 0.55, 0.25, -0.05)^\top$ and mismatched $(-0.4, 0.1, 0.7, 0.6)^\top$ text vectors.

**Reference Answer**: For diagonal Gaussians, squared Fréchet distance reduces to the sum of squared mean shifts plus squared standard-deviation differences:

$$
\begin{aligned}
d_F^2 &= \left(0.5^2 + (-0.3)^2 + 0.2^2 + 0.1^2\right) + \left((1.0-1.2)^2 + (0.8-0.9)^2 + (0.5-0.6)^2 + (0.4-0.5)^2\right) \\
&= 0.39 + 0.07 = 0.460000.
\end{aligned}
$$

The symmetric eigendecomposition solver yields $8.88\times 10^{-16}$ for identical Gaussians and $0.460000$ for the shifted pair (matching the closed form to $8.88\times 10^{-16}$). CLAP cosine scores cleanly separate matched ($0.9947$) from mismatched ($-0.1940$) audio-text pairs.

Reporting FAD and CLAP jointly prevents generative models from gaming fidelity scores with clean yet off-prompt audio.

<a id="e08-13"></a>

#### E08-13: ★ Meta SAM Audio DAC-VAE Dual-Stem Packing and 16-Step Midpoint ODE

Audit Meta SAM Audio's $48\ \mathrm{kHz}$ / $25\ \mathrm{Hz}$ DAC-VAE latent specs ($128$ channels per stem). Using a $1.0\ \mathrm{s}$ ($25$-frame, seed $813$) target-residual pair, verify Eq. (8-17) dual-stem packing/unpacking and compare 4-step Euler ($\mathrm{CFG}=1$), 16-step Midpoint ($\mathrm{CFG}=1$), and 16-step Midpoint ($\mathrm{CFG}=3$) on latent RMSE and NFE count.

**Reference Answer**: Downsampling $48\ \mathrm{kHz}$ audio to $25\ \mathrm{Hz}$ yields a $1{,}920\times$ temporal compression ratio ($40.0\ \mathrm{ms}$ per frame). Channel-concatenating two $(25, 128)$ stems produces shape $(25, 256)$, and unpacking recovers both stems with exact $0.0$ error.

Integrating the curved dual-stem flow with 4-step Euler gives latent RMSE $0.021608$, whereas 16-step Midpoint cuts RMSE by $37.8\times$ down to $0.000571$. With classifier-free guidance (two evaluations per substep), 16-step Midpoint requires $16 \times 2 \times 2 = 64$ NFE.

This budget delivers studio-grade offline separation quality, while underscoring why live calls still rely on lightweight causal streaming enhancers (Chapter 14).

<a id="e08-14"></a>

#### E08-14: ★ Dual-Stem Energy Conservation Projection and SI-SDR Invariance

Synthesize a $2{,}048$-sample ($16\ \mathrm{kHz}$) mixture $\mathbf{x}_{\mathrm{mix}} = \mathbf{s}_{\mathrm{tgt}} + \mathbf{s}_{\mathrm{res}}$ (seed $814$) with harmonic target ($330/660\ \mathrm{Hz}$) and noisy residual ($520\ \mathrm{Hz}$ plus Gaussian noise), plus biased leaky estimates. Using Eqs. (8-19)–(8-21), verify SI-SDR invariance under $3.7\times$ gain scaling, measure mixture-consistency error before/after projection, and compute SI-SDRi.

**Reference Answer**: Multiplying the estimated target by $3.7$ scales both numerator and denominator of Eq. (8-20) by $3.7^2$, leaving SI-SDR invariant to within $3.62\times 10^{-13}\ \mathrm{dB}$.

Before projection, the unconstrained target and residual sum deviates from the input mixture by $0.098479$ relative $L_2$ error. Applying the Eq. (8-21) orthogonal conservation projection eliminates that error to $6.71\times 10^{-17}$, enforcing exact $\tilde{\mathbf{s}}_{\mathrm{tgt}} + \tilde{\mathbf{s}}_{\mathrm{res}} \equiv \mathbf{x}_{\mathrm{mix}}$.

Against an input mixture SI-SDR of $1.007\ \mathrm{dB}$, the projected target reaches $16.618\ \mathrm{dB}$—an improvement of $+15.611\ \mathrm{dB}$ SI-SDRi with zero energy drift for mastering workflows.

<a id="e08-15"></a>

#### E08-15: ★ SAM Audio Framewise Span Anchors and Multimodal Channel Width

A $3.0\ \mathrm{s}$ audio clip is encoded at $25\ \mathrm{Hz}$ with user-specified active spans $[0.4, 1.0]\ \mathrm{s}$ and $[1.8, 2.4]\ \mathrm{s}$ embedded into $16$ channels. Compute total frames, active frame count, and active fraction; then find the concatenated DiT input channel width when stacking the $256$-ch noisy dual-stem latent, $128$-ch mixture latent, $64$-ch visual mask, and $16$-ch span embedding.

**Reference Answer**: At $25\ \mathrm{Hz}$ ($40\ \mathrm{ms}$ per frame), $3.0\ \mathrm{s}$ spans $75$ latent frames. Each $0.6\ \mathrm{s}$ active interval covers $15$ frame centers, totaling $30$ active frames—an active fraction of $30 / 75 = 0.4000$ ($40.0\%$).

Stacking all four frame-aligned streams along the channel axis gives total DiT input width

$$
C_{\mathrm{in}} = 256 + 128 + 64 + 16 = 464.
$$

Explicit span anchors resolve ambiguity whenever multiple instances of the same sound class appear at different timestamps, complementing text and visual masks.

<a id="e08-16"></a>

#### E08-16: ★ Test-Time Best-of-$k$ Reranking Gain vs. Judge-Mismatch Collapse

Across $60$ Monte Carlo trials (seed $816$), draw candidate SI-SDR values from $\mathcal{N}(10.0, 2.5^2)\ \mathrm{dB}$ and rerank $k \in \{1, 2, 4, 8\}$ candidates with an equal-weight calibrated CLAP+SAJ judge correlated with true quality. Compare the mean SI-SDR gain over random selection against an uncorrelated judge at $k = 8$ to verify Eq. (8-22).

**Reference Answer**: With a calibrated judge, Best-of-$k$ delivers the sub-linear monotonic scaling predicted by Eq. (8-22):

| Candidate Pool $k$ | Calibrated CLAP+SAJ SI-SDR Gain | Scaling Pattern |
|---|---|---|
| $1$ | $+0.000\ \mathrm{dB}$ | Single-sample baseline |
| $2$ | $+1.459\ \mathrm{dB}$ | Sharp initial jump |
| $4$ | $+2.064\ \mathrm{dB}$ | Continued gain with slower slope |
| $8$ | $+2.902\ \mathrm{dB}$ | Approaching logarithmic extreme-value ceiling |

Under an uncorrelated random judge ($\rho = 0$) at $k = 8$, the mean gain collapses to $+0.291\ \mathrm{dB}$ of finite-sample noise despite burning $8\times$ inference compute ($512$ NFE with 16-step CFG Midpoint). Test-time reranking pays off only in proportion to judge calibration correlation $\rho$.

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
