# Chapter 8: Music, Sound Effects, Native Audio-Visual Generation & Prompted Separation

🌐 [简体中文](../chapters/08_music-sfx-av-generation.md) ｜ **English**

> **Estimated Reading Time**: Core track **35 min** | With Audio Pack v2 listening & hands-on labs **60 min**
>
> **Skip-to-Audio-Delta (for LLM Engineers)**: If you already know Transformers, RoPE, and the OT-CFM straight flows from Chapter 5, skip the standard boilerplate and lock onto the **4 physical deltas** that actually govern broadband audio and video generation:
> 1. **Zero-Init Deadlock Guard (§8.1)**: Audio DiT `AdaLN-Zero` scaling must be written as `1 + γ` rather than bare `γ`; otherwise, closing the residual valve at step 0 triggers a two-way zero-gradient deadlock.
> 2. **Long-Song Beat-Drift Law (§8.2)**: Even a `2.5 ms` per-bar rush in an open-loop autoregressive LM makes timing error energy explode quadratically as $b^2$, forcing 4-minute songs into a "low-rate macro planner + continuous flow matching" split.
> 3. **Dual-Watch Phase Locking (§8.3)**: A `24 FPS` video watch ticks `24` times per second while a `25 Hz` audio watch ticks `25` times; joint audio-video diffusion relies on `Scaled-RoPE` to match their angular speeds.
> 4. **Dual-Stem Conservation & the Phase Trap (§8.4)**: Single-stem generative separation drops quiet tails into a void, and a mere `1 ms` global shift collapses pointwise SI-SDR straight to zero signal projection.

Push open the studio door and human dialogue is only one corner of the acoustic world. Four distinct challenges sit waiting on the console. You may need full-band sound effects from a prompt like *"a glass shatters on tile during a heavy rainstorm,"* or a four-minute stereo song with tight verse–chorus structure and locked vocals. You may also need millisecond-accurate Foley for silent video—even lip-synced video and audio in one pass—or surgical separation of one instrument from a dense mix using text, a video mask, or timestamps.

Chapters 5–7 built speech synthesis, multi-stream omni backbones, and audio reasoning. Closing Part II, this chapter follows one unifying architectural spine: a continuous audio Variational Autoencoder (VAE) paired with a zero-initialized Adaptive Layer Norm (`AdaLN-Zero`) Diffusion Transformer (DiT) and Optimal-Transport Conditional Flow Matching (OT-CFM), scaling from 10-second sound effects to four-minute songs, native joint audio-visual diffusion, and dual-stem mix-consistent separation.

> **Prerequisites & Tool Entry**: This chapter belongs to **Gate 2b**, assuming [Chapter 0](00_math-foundations.md) (STFT/RoPE), [Chapter 3](03_neural-codecs-tokenizers.md) (continuous VAEs and neural codecs), and [Chapter 5 §5.2](05_tts-speech-generation.md#sec-5-2) (OT-CFM straight flows and classifier-free guidance). All 16 zero-GPU pure-NumPy scripts live in [`chapter08_experiments.py`](../codes/chapters/ch08/chapter08_experiments.py) (run any item via `.venv/bin/python scripts/omni_lab.py run E08-YY --trace`). The full model taxonomy, live pricing, and four-layer license matrix reside in the [Ecosystem Dashboard · SOTA Table](../site_en/ecosystem.html#tab-sota), [HB-02 §4.5](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md#sec-4-5), and [HB-06 §2.1](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-2-1).

> **Minimal Metric Box #3 (5 listening rulers before diving in; full red lines in [Chapter 15](15_evaluation-benchmarks-selection.md) and [Appendix C §23.3](23_appendix-advanced-math.md#sec-23-3))**
>
> | Metric | Better | Operational Meaning | Engineering Pitfall |
> |---|---|---|---|
> | **FAD** | $\downarrow$ | Models real and generated audio features as two Gaussian clouds and measures mean/shape distance | `16 kHz` VGGish-FAD misses treble; `44.1/48 kHz` music needs CLAP or full-band EnCodec features |
> | **KLD** | $\downarrow$ | KL divergence between event-classifier distributions on real vs. generated audio | Checks event classes only; blind to stereo imaging and timbre grain |
> | **CLAPScore** | $\uparrow$ | Cosine similarity between generated audio and text prompt in CLAP spherical space | Suffers bag-of-words and order bias; never replaces human blind listening |
> | **DeSync** | $\downarrow$ | Audio-visual time offset (`ms`) estimated by Synchformer or onset cross-correlation | Must keep sign under ITU-R BT.1359: lagging audio is negative (to `-125 ms`), leading is positive (to `+45 ms`) |
> | **SI-SDR** | $\uparrow$ | Target-source signal-to-distortion ratio (`dB`) invariant to arbitrary non-zero gain | Report gain over raw mix (**SI-SDRi**) and bleed; tiny generative phase shifts collapse raw SI-SDR |

### Chapter Core Symbol Quick-Reference

| Symbol | Meaning & Engineering Role | Dimension / Unit |
|---|---|---|
| $\tau,\ \mathbf{z}_0,\ \mathbf{z}_1$ | Continuous flow time, Gaussian noise, and clean latent | $\tau\in[0,1]$; $\mathbb{R}^{T\times D}$ |
| $\boldsymbol{\gamma},\ \boldsymbol{\beta},\ \boldsymbol{\alpha}$ | `AdaLN-Zero` scale delta, shift, and residual valve | $\mathbb{R}^{D}$, zero-initialized |
| $w_{\mathrm{cfg}},\ w_1,\ w_2$ | Single-condition and Dual-CFG guidance weights | Non-negative scalars, $w_1+w_2\le 9$ |
| $D,\ f_r,\ \mu_{\mathrm{bias}},\ \sigma_{\mathrm{jit}}$ | Song length, latent frame rate, tempo bias, and jitter | `s`, `Hz`, `ms`, `ms` |
| $\Delta_{\mathrm{AV}},\ r_v,\ r_a$ | Audio-visual offset ($t_v-t_a$) and video/audio latent rates | `ms`, `FPS`, `Hz` |
| $\mathbf{z}_{\mathrm{tgt}},\ \mathbf{z}_{\mathrm{res}},\ \mathbf{e}_{\mathrm{cons}}$ | SAM Audio dual-stem latents and mix-conservation residual | Dual `128d×2` packed as `256d` |

---

<a name="sec-8-1"></a>

## 8.1 Broadband Sound Effects: AdaLN-Zero, v-Prediction & REPA

In speech synthesis, almost all energy stays inside the `80 Hz–8 kHz` vocal-tract band. Step into general sound effects (SFX) and Foley, and the spectrum fills `20 Hz–20 kHz`—combining sub-millisecond glass transients, continuous broadband rain texture, and long room reverb tails.

Early SFX models (such as AudioLDM) treated a Mel spectrogram like a 2D grayscale image and denoised it with a 2D convolutional U-Net. That breaks acoustic physics: shifting a cat ten pixels left in an image leaves a cat, whereas shifting a `200 Hz` wood knock up to `4,000 Hz` turns it into a metallic scrape. Moving to a **continuous audio VAE + 1D Diffusion Transformer (1D DiT) + flow matching (OT-CFM)** packs each `40–46 ms` full-band frame into one continuous vector. The 1D DiT then models arbitrary temporal dependencies with global self-attention, synthesizing crisp broadband waveforms in just `10–25` integration steps.

<a name="sec-8-1-1"></a>

### 8.1.1 AdaLN-Zero: Why the Console Knob Must Be `1 + γ`

Picture a deep audio DiT as a rack of studio mixing consoles wired in series. If every block randomly amplifies and injects noise at step 0, gradients explode within a few batches. **`AdaLN-Zero`** solves this cleanly by placing three conditioned knobs on each self-attention and feed-forward (FFN) sub-layer: a channel gain $\boldsymbol{\gamma}$, a baseline shift $\boldsymbol{\beta}$, and an output residual valve $\boldsymbol{\alpha}$. At initialization every valve starts shut ($\boldsymbol{\alpha}=\mathbf{0}$), so audio latents pass straight down the residual highway unchanged and the whole network starts as an exact identity map.

Given an audio latent sequence $\mathbf{X} \in \mathbb{R}^{T \times D}$ and a pooled condition vector $\mathbf{c}_{\mathrm{emb}} \in \mathbb{R}^{D_c}$ encoding flow time $\tau \in [0, 1]$, duration, and global cues, each DiT block predicts six modulation vectors through a zero-initialized linear layer:

$$
\bigl[\boldsymbol{\gamma}_1,\; \boldsymbol{\beta}_1,\; \boldsymbol{\alpha}_1,\; \boldsymbol{\gamma}_2,\; \boldsymbol{\beta}_2,\; \boldsymbol{\alpha}_2\bigr] = \mathbf{W}_{\mathrm{mod}}\,\mathrm{SiLU}(\mathbf{c}_{\mathrm{emb}}) + \mathbf{b}_{\mathrm{mod}} \in \mathbb{R}^{6D} \tag{8-1}
$$

Here $\mathbf{W}_{\mathrm{mod}}$ and $\mathbf{b}_{\mathrm{mod}}$ are zero-initialized projection weights and biases, producing scale deltas $\boldsymbol{\gamma}_{1,2}$, shifts $\boldsymbol{\beta}_{1,2}$, and residual gates $\boldsymbol{\alpha}_{1,2}$ in $\mathbb{R}^D$. After applying affine-free LayerNorm $\mathrm{LN}(\cdot)$, the block broadcasts those knobs across all $T$ frames:

$$
\begin{aligned}
\mathbf{H}_1 &= \bigl(\mathbf{1} + \boldsymbol{\gamma}_1\bigr) \odot \mathrm{LN}(\mathbf{X}) + \boldsymbol{\beta}_1, \qquad
\mathbf{Y} = \mathbf{X} + \boldsymbol{\alpha}_1 \odot \mathrm{Attn}(\mathbf{H}_1), \\
\mathbf{H}_2 &= \bigl(\mathbf{1} + \boldsymbol{\gamma}_2\bigr) \odot \mathrm{LN}(\mathbf{Y}) + \boldsymbol{\beta}_2, \qquad
\mathbf{Z} = \mathbf{Y} + \boldsymbol{\alpha}_2 \odot \mathrm{FFN}(\mathbf{H}_2)
\end{aligned} \tag{8-2}
$$

Here $\mathbf{H}_1,\mathbf{H}_2$ are the modulated inputs to attention and FFN, $\mathbf{Y}$ is the post-attention hidden state, and $\mathbf{Z}$ is the block output. A classic implementation bug is writing bare $\boldsymbol{\gamma}_1$ instead of $(\mathbf{1} + \boldsymbol{\gamma}_1)$. Trace step 0 with $\boldsymbol{\gamma}_1=\mathbf{0}$ and $\boldsymbol{\alpha}_1=\mathbf{0}$: bare $\boldsymbol{\gamma}_1 \odot \mathrm{LN}(\mathbf{X})$ zeroes out $\mathbf{H}_1$, forcing $\mathrm{Attn}(\mathbf{H}_1)=\mathbf{0}$. During backpropagation, $\partial\mathcal{L}/\partial\boldsymbol{\alpha}_1$ multiplies the zero attention output while $\partial\mathcal{L}/\partial\boldsymbol{\gamma}_1$ multiplies the closed valve $\boldsymbol{\alpha}_1=\mathbf{0}$—a two-way zero-gradient deadlock that keeps the valve welded shut forever.

Writing $(\mathbf{1} + \boldsymbol{\gamma}_1)$ breaks the deadlock immediately. At step 0, $\mathbf{H}_1 = \mathrm{LN}(\mathbf{X}) \neq \mathbf{0}$ passes live features through attention, giving $\boldsymbol{\alpha}_1$ a non-zero gradient to crack the valve open; on the next step, $\boldsymbol{\gamma}_1$ begins learning normally. Check a single 2D frame $\mathbf{h}=[1, 3]^\top$ with $\boldsymbol{\gamma}=[0.5, -0.5]^\top$ and $\boldsymbol{\beta}=[2, -1]^\top$: affine-free $\mathrm{LN}$ subtracts mean `2` and divides by std `1` to yield `[-1, 1]`, scaling by `1 + γ = [1.5, 0.5]` gives `[-1.5, 0.5]`, and adding $\boldsymbol{\beta}$ lands cleanly at **`[0.5, -0.5]`** (`E08-01` confirms an exact identity Jacobian at step 0).

![Figure 113: Left-to-right data flow of an audio flow-matching DiT showing AdaLN-Zero modulation buses, out-of-block Dual-CFG, and training-only REPA](../figures_en/fig113_concept_adaln_zero_dit.png)

Reading Figure 113 from left to right clarifies the three-stage layout. The left column pools flow time $\tau$, duration, and conditioning into the six modulation buses. The center block stays pure `AdaLN-Zero`—no extra cross-attention layers that would break the step-0 identity map, feeding text or video cues through modulation or sequence concatenation. The right column cleanly separates two out-of-block operations: inference runs Dual-CFG velocity combination and ODE integration outside the backbone, while training taps an early-middle layer for REPA alignment and strips that branch before deployment at zero runtime cost.

<a name="sec-8-1-2"></a>

### 8.1.2 Why `v`-Prediction Avoids Singularities, Why OT-CFM Flies Straight, and the Dual-CFG Clipping Line

Across this book, flow time $\tau \in [0, 1]$ starts at pure Gaussian noise $\mathbf{z}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ ($\tau=0$) and ends at clean audio latents $\mathbf{z}_1 = \mathcal{E}(\mathbf{x})$ ($\tau=1$). Early diffusion models predicted noise $\hat{\boldsymbol{\epsilon}} \approx \mathbf{z}_0$, recovering the clean signal via $\hat{\mathbf{z}}_1 = (\mathbf{z}_\tau - \sigma_\tau\hat{\boldsymbol{\epsilon}})/\alpha_\tau$. The trouble lies in dividing by $\alpha_\tau$: near pure noise (say $\tau=0.05$, where $\alpha_\tau \approx 0.08$ and $\sigma_\tau \approx 1.0$), dividing by `0.08` magnifies any tiny prediction error by **`12.5×`**, destabilizing low-SNR steps.

Stable Audio uses **$v$-prediction** on a unit-circle cosine schedule $\alpha_\tau = \sin(\tfrac{\pi}{2}\tau)$, $\sigma_\tau = \cos(\tfrac{\pi}{2}\tau)$ (always satisfying $\alpha_\tau^2 + \sigma_\tau^2 = 1$). Predicting the velocity orthogonal to the noisy state eliminates division completely:

$$
\begin{aligned}
\mathbf{z}_\tau &= \alpha_\tau \mathbf{z}_1 + \sigma_\tau \mathbf{z}_0, \qquad
\mathbf{v}_\tau = \alpha_\tau \mathbf{z}_0 - \sigma_\tau \mathbf{z}_1, \\
\mathbf{z}_1 &= \alpha_\tau \mathbf{z}_\tau - \sigma_\tau \mathbf{v}_\tau, \qquad
\mathbf{z}_0 = \sigma_\tau \mathbf{z}_\tau + \alpha_\tau \mathbf{v}_\tau
\end{aligned} \tag{8-3}
$$

Here $\mathbf{z}_\tau$ is the interpolated latent at time $\tau$, and $\mathbf{v}_\tau$ is its tangent velocity on the unit circle. Picture $(\alpha_\tau, \sigma_\tau)$ as a clock hand sweeping smoothly with $\tau$, and test the familiar Pythagorean triple **`(0.6, 0.8)`** ($0.6^2 + 0.8^2 = 0.36 + 0.64 = 1$) in a **5-second mental check** with clean signal $z_1 = 10$ and noise $z_0 = 5$:

- Forward noisy state: $z_\tau = 0.6 \times 10 + 0.8 \times 5 = 6 + 4 = \mathbf{10}$;
- Orthogonal tangent velocity: $v_\tau = 0.6 \times 5 - 0.8 \times 10 = 3 - 8 = \mathbf{-5}$;
- Division-free recovery: $\alpha_\tau z_\tau - \sigma_\tau v_\tau = 0.6 \times 10 - 0.8 \times (-5) = 6 + 4 = \mathbf{10} = z_1$.

Every denominator is gone. Even when $\alpha_\tau$ drops to `0.08` at $\tau = 0.05$, any error in $v_\tau$ is multiplied only by $\sigma_\tau \approx 1.0$ and stays smoothly bounded (`E08-02` confirms exact inversion with zero residual error).

Modern SFX and music generators go one step further, replacing the curved unit-circle arc with the **OT-CFM straight flow** from [Chapter 5 §5.2](05_tts-speech-generation.md#sec-5-2) ($\mathbf{z}_\tau=(1-\tau)\mathbf{z}_0+\tau\mathbf{z}_1$, constant target velocity $\mathbf{u}_\tau=\mathbf{z}_1-\mathbf{z}_0$). Because Eq. `(8-3)` bends along a quarter-circle, its second derivative $\ddot{\mathbf{z}}_\tau=-(\tfrac{\pi}{2})^2\mathbf{z}_\tau$ is non-zero; a 4-step Euler solver flies off along the tangent (`E08-03` terminal error `0.29`). An ideal OT-CFM straight trajectory has zero acceleration and lands on target in one Euler step. Real neural fields still need `10–25` steps where conditioned paths cross, while `1–4` step inference relies on MeanFlow distillation in [Chapter 14 §14.4](14_streaming-serving-edge.md#sec-14-4).

When audio depends on two heterogeneous conditions $(\mathbf{c}_1, \mathbf{c}_2)$—such as silent video $\mathbf{c}_v$ plus text timbre $\mathbf{c}_t$, or lyrics plus style tags—scalar CFG ties both forces to a single slider. **Dual-CFG** applies Bayes' chain rule outside the DiT to split guidance into two sequential increments:

$$
\begin{aligned}
\tilde{\mathbf{v}}_\theta(\mathbf{z}_\tau, \tau)
&= \mathbf{v}_\theta(\varnothing, \varnothing) \\
&\quad + w_1\Bigl(\mathbf{v}_\theta(\mathbf{c}_1, \varnothing) - \mathbf{v}_\theta(\varnothing, \varnothing)\Bigr) \\
&\quad + w_2\Bigl(\mathbf{v}_\theta(\mathbf{c}_1, \mathbf{c}_2) - \mathbf{v}_\theta(\mathbf{c}_1, \varnothing)\Bigr)
\end{aligned}
$$

Here $\tilde{\mathbf{v}}_\theta$ is the guided velocity, $w_1$ scales the primary condition $\mathbf{c}_1$, and $w_2$ scales the conditional refinement $\mathbf{c}_2$. Think of scoring a film scene: first the drummer watches the silent cut to lock impact timing ($\mathbf{c}_1$), then the sound designer dials in drumhead texture from text ($\mathbf{c}_2$). Because the chain rule is non-commutative, **the tighter temporal anchor must occupy slot $\mathbf{c}_1$**. Dual-CFG costs 3 forward passes per step (`1.5×` single CFG). Pushing both sliders together drives correlated velocity vectors outside the VAE manifold, causing metallic treble clipping (`E08-05` fixes $w_1=3$ and manifold radius `3.5`: $w_2=1$ gives norm `2.6` cleanly, $w_2=6$ overshoots to `6.3`, and $w_2=10$ slams into `9.9`).

![Figure 40: Dual-CFG two-condition Pareto contours and three-step velocity vector geometry](../figures_en/fig40_ch08_dual_cfg_pareto.png)

Figure 40 maps the safe tuning zone clearly. On the left, the yellow diagonal $w_v=w_t$ shows single-scalar CFG capping out at `(3.6, 3.6)` before breaching the red dashed clipping boundary $w_v+w_t>9$. Decoupling the two axes lets the optimal red star reach `(w_v=4.4, w_t=2.7)`, matching the green vector on the right—maximizing visual timing lock without overdriving timbre. In production, hold $w_1+w_2\le 9$ and allocate the larger weight to the temporal anchor.

<a name="sec-8-1-3"></a>

### 8.1.3 Duration Conditioning, Masked ODE Inpainting & REPA Semantic Guidance

Two 10-second clips can demand totally different envelopes: a standalone 10-second sound effect must attack and resolve cleanly, whereas the first 10 seconds of a 180-second symphony should open as a slow prelude. Stable Audio (`arXiv:2402.04825`) injects explicit `seconds_start` and `seconds_total` embeddings so the DiT knows exactly where a window sits in the full piece (`E08-04` shows a cosine similarity of just `0.30` between intro and outro duration embeddings).

To edit or repair a few flawed seconds without regenerating the whole track (inpainting / DAW repainting), let $\mathbf{z}_{\mathrm{known}}$ denote the untouched latent context and $\mathbf{m}_{\mathrm{bin}}\in\{0,1\}^{T}$ mark regions to repaint (`1`) versus keep (`0`). Think of a denoising trajectory as a statue emerging from dense fog: at $\tau=0.2$, the repainted zone still sits in `80%` fog. Pasting crystal-clear kept audio right beside it creates a harsh boundary pop. Instead, clamp the kept zone to the **same noise level $\tau$** at every step so both sides clear together at $\tau=1$:

$$
\mathbf{z}_\tau^{\mathrm{clamp}} = \mathbf{m}_{\mathrm{bin}} \odot \mathbf{z}_\tau + (\mathbf{1} - \mathbf{m}_{\mathrm{bin}}) \odot \bigl((1-\tau)\mathbf{z}_0 + \tau \mathbf{z}_{\mathrm{known}}\bigr) \tag{8-4}
$$

Here $\mathbf{z}_\tau^{\mathrm{clamp}}$ is the clamped latent fed to the next ODE step and $\mathbf{z}_0$ is the starting noise draw. At $\tau=1$, the $(1-\tau)$ term vanishes identically so kept regions return to $\mathbf{z}_{\mathrm{known}}$ with zero error while repainted frames absorb surrounding harmony and reverb tails through global attention.

Even with straight flows, training an audio DiT from random weights is slow because it must learn low-level denoising and high-level semantics simultaneously. To accelerate convergence, **Representation Alignment (REPA, Yu et al., `arXiv:2410.06940`)** acts like a mid-mountain trail guide. A lightweight projector $h_\phi$ aligns early-middle DiT hidden states $\mathbf{h}_t^{(l)}$ to a frozen self-supervised audio teacher $\mathbf{y}_t^*$ (such as MERT or ATST-Frame) during training, then drops out at inference. Negating cosine similarity turns directional alignment into a minimization loss:

$$
\mathcal{L}_{\mathrm{REPA}} = -\frac{1}{T}\sum_{t=1}^{T} \frac{\big\langle h_\phi(\mathbf{h}_t^{(l)}),\; \mathbf{y}_t^* \big\rangle}{\big\|h_\phi(\mathbf{h}_t^{(l)})\big\|_2\,\big\|\mathbf{y}_t^*\big\|_2}, \qquad \mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{CFM}} + \lambda_{\mathrm{REPA}}\,\mathcal{L}_{\mathrm{REPA}} \tag{8-5}
$$

Here $\mathcal{L}_{\mathrm{CFM}}$ is the flow-matching velocity loss and $\lambda_{\mathrm{REPA}}$ weights the alignment term. Viewing $\mathbf{p}_t = h_\phi(\mathbf{h}_t^{(l)})$ as a 2D compass needle reveals its clean geometry: if the student points due north `(0, 1)` and the unit teacher points northeast `(0.71, 0.71)`, the cosine gradient `(-0.71, 0)` has dot product `0` with `(0, 1)`. Thus **REPA gently rotates the needle toward the teacher without stretching or squashing feature norms**, avoiding any fight with flow-matching scale (`E08-07` lifts mean cosine from `0.04` to `0.58` in 60 steps). Observe one placement rule: **never attach REPA to the final DiT layer**, which must remain dedicated to high-fidelity velocity prediction rather than high-level semantic pooling.

![Figure 41: 2D vector field comparing straight OT-CFM against curved diffusion truncation drift and REPA mid-layer alignment speedup](../figures_en/fig41_ch08_otcfm_vs_curved_dit.png)

Figure 41 puts both speedups side by side. On the left, 4-step Euler along green OT-CFM hits the target star while the curved blue arc overshoots along its tangent to the red cross. On the right, parameterized training curves illustrate REPA's convergence acceleration: OT-CFM trims **inference steps**, REPA trims **training steps**, and together they form the backbone of modern 1D audio DiTs.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab03_flow_matching_ode.html?lang=en&embed=1" data-sim-title="Lab 3 Interactive Lab: OT-CFM Straight ODE vs. Curved Paths & High-CFG Overshoot">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Lab 3 Interactive Lab: OT-CFM Straight ODE vs. Curved Paths &amp; High-CFG Overshoot
      <span class="sim-embed-sub">Drag step count and CFG sliders to compare straight flow, curved VP drift, and high-CFG metallic clipping</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab03_flow_matching_ode.html?lang=en">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

Open [Lab 3](../assets/readme/lab/lab03_flow_matching_ode.html?lang=en) right now and trigger two quick counterexamples. First switch to the curved VP trajectory at `4` Euler steps to watch the path fly past the target, then flip back to straight OT-CFM. Next drag the CFG weight past `7.0` and listen to the harsh metallic clipping appear.

<a name="sec-8-1-4"></a>

### 8.1.4 Convergence of General SFX Architectures & Failure Boundaries

General sound-effect generation converged in three clear waves: discrete codebook AR/masked models (AudioGen) $\to$ 2D Mel U-Net latent diffusion (AudioLDM 2, `2308.05734`) $\to$ continuous VAE + 1D DiT flow matching with chain-of-thought audio scripting. Four representative architectures cover the current design space (full lineage, live pricing, and licenses live in the [Ecosystem Dashboard · SOTA Table](../site_en/ecosystem.html#tab-sota) and [HB-02 §4.5](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md#sec-4-5)):

| Representative Route | Core Architectural Signature | Engineering Bottleneck Solved |
|---|---|---|
| **Stable Audio Open / 2.5** (`2407.14358` / `2505.08175`) | `44.1 kHz` stereo `21.5 Hz` VAE + 1D DiT (Small is just `341M`) | Fits broadband stereo DiT onto edge Arm CPUs (`<8 s` generation) |
| **TangoFlux** (`2412.21037`) | Continuous VAE + OT-CFM DiT + CLAP ranking preference tuning | Fast few-step generation with stronger multi-event prompt fidelity |
| **ThinkSound** (`2506.21448`) | MLLM chain-of-thought audio script + interactive flow-matching DiT | Reduces dropped events and swapped order on composite prompts |
| **MiDashengLM-Gen** (`2608.11804`) | Audio-understanding LLM driving per-token conditional flow matching (`Apache-2.0`) | Lets an understanding backbone double as a hybrid soundscape generator |

Zooming out across the full span from 10-second SFX to 4-minute songs reveals four distinct architectural routes. Placing delayed discrete AR, latent 1D DiT, ultra-compressed NAR diffusion, and hybrid Planner LM–DiT on one `4-minute (240 s)` ruler clarifies their exact trade-offs:

![Figure 8-ARCH-1: Four-route architecture comparison for full-song music and SFX generation (MusicGen / Stable Audio Open / DiffRhythm / ACE-Step 1.5)](../figures_en/svg/svg_arch_ch08_music_acestep_diffrhythm_musicgen.svg)

Reading Figure 8-ARCH-1 as four compact 1-2-1 cards:

- **MusicGen** (`2306.05284`): Drives `50 Hz × 4` delayed 4-RVQ autoregressive decoding from T5 text and chroma melody, decoded via `32 kHz` EnCodec. Four minutes require **`48,000` steps**; without global anchors, 96-bar drift reaches `276 ms`, making it best for short backing loops.
- **Stable Audio Open**: Uses `seconds_start / total` timing gates to drive a `21.5 Hz` 1D latent DiT (`5,160` steps, `9.3×` compression) with a `44.1 kHz` stereo VAE. It anchors broadband SFX cleanly (`341M` Small fits edge Arm CPUs), though >3 overlapping events still need explicit scripts.
- **DiffRhythm / 2**: Feeds lyrics and style references in parallel into a **`5 Hz`** full-song NAR latent diffusion DiT (`1,200` steps, `40×` compression) for fast vocal-plus-accompaniment synthesis, trading away fine onset resolution on rapid notes.
- **ACE-Step 1.5** (`MIT`, `<2 s/song`): Splits into a `5 Hz` structural Planner LM (BPM, key, verse–chorus grid), a `12.5 Hz` chunked OT-CFM DiT (drift `<= 12 ms`), and a `48 kHz` stereo VAE with `-14 LUFS` mastering—uniting long-form structure, DAW repainting, and clean commercial licensing (dissected in §8.2).

Watch out for one common misconception: `Meta AudioBox` (`arXiv:2312.15821`) released only its reference-free aesthetic scorer **Audiobox-Aesthetics** (`arXiv:2502.05139`), not its closed generator weights. Moreover, **single-prompt global SFX DiTs hit a hard boundary**: beyond three precisely overlapping events they routinely drop or reorder sounds, and pushing single CFG above `7` or Dual-CFG past $w_1+w_2>9$ clips the VAE high end. Complex multi-event scenes require explicit timestamps or chain-of-thought audio scripts.

---

<a name="sec-8-2"></a>

## 8.2 Full-Song Music Generation & Long-Horizon Tempo Control

Stretching audio from a 10-second sound effect to a four-minute song changes the engineering problem entirely. Local transients no longer tell the whole story. Across hundreds of seconds, the system must simultaneously preserve key and harmony, keep verse–chorus–bridge macro-structure coherent, articulate intelligible lyrics, and lock vocals tightly onto the drums and bass. Music understanding front-ends (MERT, MuQ) and music theory QA (Music-Flamingo) belong to [Chapter 2](02_acoustic-frontends-ssl.md) and [Chapter 7](07_audio-understanding-reasoning.md); this section focuses exclusively on full-song generation and beat control.

<a name="sec-8-2-1"></a>

### 8.2.1 Frame-Rate Budgets, Beat-Drift Variance Decomposition & Symbolic Frame Collisions

Asking a pure open-loop autoregressive model to generate a four-minute song in one breath is like asking a musician to improvise a hundred bars blindfolded with no metronome or lead sheet. Even a tiny `2.5 ms` rush per bar plus `14 ms` of random jitter accumulates bar after bar. Worse, running high-rate multi-codebook tokens across four minutes pushes sequence length close to fifty thousand steps, blowing up quadratic attention memory.

Let $\delta_k$ denote the timing error on bar $k$ with mean $\mu_{\mathrm{bias}}$ and variance $\sigma_{\mathrm{jit}}^2$. Across $b$ bars, the cumulative drift $E_b = \sum_{k=1}^b \delta_k$ adds its mean linearly in $b$ and its variance linearly in $b$. Applying $\mathbb{E}[E_b^2]=(\mathbb{E}[E_b])^2+\mathrm{Var}(E_b)$ alongside the full-song sequence budget gives:

$$
L_{\mathrm{seq}} = D \cdot f_r \cdot Q_{\mathrm{eff}}, \qquad \mathbb{E}\!\left[E_b^2\right] = b^2\,\mu_{\mathrm{bias}}^2 + b\,\sigma_{\mathrm{jit}}^2 \tag{8-6}
$$

Here $L_{\mathrm{seq}}$ is the total token length for song duration $D$ at latent frame rate $f_r$ and effective codebook count $Q_{\mathrm{eff}}$, while $\mathbb{E}[E_b^2]$ is the expected squared timing drift after $b$ bars. Focus on the exponent gap in the second equation: **systematic tempo bias grows quadratically as $b^2$, whereas random jitter grows only linearly as $b$**. Doubling the bar count quadruples bias drift energy. Plug in a 4-minute pop track (`120 BPM`, 4/4 time, ~120 bars) with $\mu_{\mathrm{bias}}=2.5\ \mathrm{ms}$ and $\sigma_{\mathrm{jit}}=14\ \mathrm{ms}$: by bar `96`, systematic bias alone reaches `96 × 2.5 = 240 ms`, and adding random jitter pushes RMS drift to **`276 ms`**—more than half a `500 ms` beat off grid! In `E08-08`, open-loop AR drifts `263 ms`, adding 8-bar periodic anchors cuts drift to `25 ms`, and a global grid driving hybrid LM+DiT locks error to **`12 ms`** (a `>21×` reduction). When $\mu_{\mathrm{bias}}=0$, Eq. `(8-6)` reduces to a pure random walk $\sqrt{b}\,\sigma_{\mathrm{jit}}$.

Meanwhile, lowering the latent frame rate shrinks 4-minute (`240 s`) sequence budgets dramatically:

| Acoustic Representation Tier | Frame Rate $f_r$ | Effective Codebooks $Q_{\mathrm{eff}}$ | 4-Min Steps $L_{\mathrm{seq}}$ | Compression Ratio |
|---|---|---|---|---|
| **Multi-codebook discrete streams** (MusicGen / EnCodec) | `50 Hz` | `4` | `48,000` | `1×` (baseline) |
| **Standard stereo continuous VAE** (Stable Audio 2) | `21.5 Hz` | `1` | `5,160` | `9.3×` |
| **Low-rate structural grid** (ACE-Step / HeartCodec) | `12.5 Hz` | `1` | `3,000` | `16×` |
| **Ultra-compressed music VAE** (DiffRhythm 2) | **`5 Hz`** | `1` | **`1,200`** | **`40×`** |

Compression is never free, however. At `160 BPM`, a rapid run of eight consecutive 32nd notes spaces adjacent onsets just `46.9 ms` apart. Quantizing those eight notes onto a `12.5 Hz` grid (`80 ms` per frame) crams them into frame indices **`0, 0, 1, 1, 2, 2, 3, 4`**—only `5` distinct slots, collapsing `3` onsets (`37.5%` frame collision rate, `E08-09`). Symbolic scores (MIDI or ABC notation) preserve every semitone and microsecond beat losslessly, explaining why flagship music systems pair a symbolic or macro-structural planner with continuous flow-matching rendering.

**Lock your ears onto a true tempo grid first (Audio Pack v2 real beat reference; lower volume before playing)**: Play [`music_120bpm_beat_real.wav`](../assets/audio/v2/scenes/music_120bpm_beat_real.wav), a real CC0 clay hand-drum track aligned strictly to `120 BPM` (`500 ms` per beat across 8 beats / `4.0 s`). That crisp pulse is what a zero-drift global grid feels like; by bar 96, a `276 ms` open-loop drift lands the downbeat squarely halfway between two beats.

![Figure 42: Four-minute key/tempo consistency evolution and structured chorus-recurrence self-similarity matrix (mechanistic simulation)](../figures_en/fig42_ch08_music_longform_drift.png)

Figure 42 summarizes long-form coherence in two mechanistic views. On the left, unanchored open-loop AR (red dotted curve) collapses to `0.08` by minute four, while global planning + chunked flow matching (solid green curve) holds `0.86–0.94` end to end. On the right, because choruses C1 and C2 share a macro planning prototype, two symmetric dark-blue off-diagonal blocks `(C1, C2)` emerge cleanly in the self-similarity matrix. To verify whether a real music generator truly remembers its chorus, compare self-similarity matrices with and without the planner under identical prompts alongside blind human listening.

<a name="sec-8-2-2"></a>

### 8.2.2 Hybrid LM–DiT Backbones & Three Release-Grade Mastering Passes

Using the MIT-licensed open-source flagship **ACE-Step 1.5 / 1.5 XL** (`arXiv:2602.00744`) as an anatomical reference, modern full-song vocal-plus-accompaniment architectures have converged onto a four-stage pipeline:

```text
[Lyrics + Style / Instrument Prompt]
  -> Step 1: Planner LM generates BPM, key, section outline, and 5 Hz coarse structure codes
  -> Step 2: Combines style description and lyrics into a song-wide global timing grid
  -> Step 3: Chunked 1D DiT runs OT-CFM rendering on a 12.5 Hz latent grid (supports Eq. 8-4 repainting)
  -> Step 4: 48 kHz stereo VAE decodes waveforms, followed by three release-grade mastering passes
```

Open-source music families trade off planning depth against latent compression differently:

| Architectural Family | Open-Source Anchor | Core Trade-Off & License Note |
|---|---|---|
| **Planner LM + Chunked DiT** | **ACE-Step 1.5 / 1.5 XL** (`2602.00744`) | **MIT open source**; balances `<2 s/song` speed with DAW local repainting |
| **AR–NAR MoE + Symbolic Score** | **YuE2** (`2609.33757`) | Explicit symbolic score protects fast-tempo rhythm and lyric intelligibility (non-commercial research license) |
| **Ultra-Compressed Latent Direct** | **DiffRhythm 2** (`2510.22950`) | `5 Hz` 48 kHz VAE avoids manual alignment, but default style encoder is non-commercial—swap before shipping |

Commercial full-song engines, live leaderboards, pricing, and service-sunset status are tracked in the [Ecosystem Dashboard · Pricing](../site_en/ecosystem.html#tab-pricing) and [HB-06 §2.1](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-2-1) rather than hardcoded in textbook prose.

Even after a DiT outputs clean stereo waveforms, streaming release still needs three lightweight mastering passes. First, **stem balance and local repainting** separate vocals, drums, bass, and harmony to clear `200–500 Hz` low-mid mud, repainting flawed phrases via Eq. `(8-4)`. Second, **loudness and true-peak limiting** normalize integrated loudness near `-14 LUFS` with true peaks below `-1.0 dBTP` (post-hoc limiters cannot rescue transients already clipped by high CFG). Third, **mono bass summing** collapses energy below `120 Hz` to mono so single-speaker phone playback never cancels out the bass through phase inversion.

Keep the engineering failure boundary sharp: pure open-loop AR without macro anchors inevitably derails past three minutes via Eq. `(8-6)`, while `5–12.5 Hz` grids suffer up to `37.5%` onset collisions on fast runs—making the two-tier "symbolic/macro planner + continuous flow renderer" pairing essential.

---

<a name="sec-8-3"></a>

## 8.3 Video-to-Audio Foley (V2A) & Native Joint Audio-Visual Generation (JAVG)

Once video enters the studio, generative models face a physical law far stricter than semantic alignment: **millisecond-level cross-modal phase locking**.

<a name="sec-8-3-1"></a>

### 8.3.1 Asymmetric AV Sync Windows, Cross-Correlation Offset & Scaled-RoPE Dual-Watch Locking

Watch a blacksmith strike an anvil ten meters away: light hits your retina almost instantaneously, while sound traveling at `343 m/s` arrives nearly `30 ms` later. Evolution trained the human brain to tolerate slightly late sound, yet it reacts instantly to sound arriving *before* the hammer lands—a violation of causality. Consequently, the **ITU-R BT.1359** sync tolerance window is inherently **asymmetric**. Across this book, we define audio lead as $\Delta_{\mathrm{AV}} = t_{\mathrm{video}} - t_{\mathrm{audio}}$ (**negative = audio lags, positive = audio leads**):

$$
-125\ \mathrm{ms} \;\le\; \Delta_{\mathrm{AV}} = t_{\mathrm{video}} - t_{\mathrm{audio}} \;\le\; +45\ \mathrm{ms} \tag{8-7}
$$

Here $t_{\mathrm{video}}$ and $t_{\mathrm{audio}}$ denote the physical timestamps of the same event in the visual and audio tracks. Close-up lip-synced dialogue enforces the tighter **EBU R37** window **`[-60, +40] ms`**, while distant ambient scenes tolerate up to `[-185, +90] ms`. Check a `25 Hz` (`40 ms`/frame) 5-frame clip: visual impact at frame 1 (`40 ms`) and audio hit at frame 3 (`120 ms`) yield $\Delta_{\mathrm{AV}} = 40 - 120 = \mathbf{-80\ \mathrm{ms}}$, comfortably inside the safe zone. Flip that same `80 ms` gap to audio leading (`+80 ms > +45 ms`) and the shot immediately feels broken. **Never report only unsigned `|DeSync|`—always preserve the sign.**

To measure exact offset, resample the video motion-impulse envelope $\tilde{v}[\ell]$ and audio spectral-flux onset envelope $\tilde{a}[\ell]$ to a common rate $f_r$ (e.g., `100 Hz`), subtract their means, locate the integer cross-correlation peak $k^*$, and fit a parabola through the peak and its two neighbors for sub-frame refinement $\delta^*$:

$$
R[k] = \frac{\sum_{\ell} \tilde{v}[\ell]\,\tilde{a}[\ell + k]}{\|\tilde{\mathbf{v}}\|_2\,\|\tilde{\mathbf{a}}\|_2}, \qquad
\delta^* = \frac{R[k^* - 1] - R[k^* + 1]}{2\bigl(R[k^* - 1] - 2R[k^*] + R[k^* + 1]\bigr)}, \qquad
\hat{\Delta}_{\mathrm{AV}} = -\frac{k^* + \delta^*}{f_r} \times 1000\ \mathrm{ms} \tag{8-8}
$$

Here $R[k]$ is the normalized cross-correlation at integer lag $k$, and $\hat{\Delta}_{\mathrm{AV}}$ is the estimated signed offset in milliseconds. Plug in three sample correlation values at `100 Hz`—left neighbor `0.80`, peak `0.95`, right neighbor `0.86`—to get numerator `-0.06` and denominator `-0.48`, yielding $\delta^* = \mathbf{+0.125}$ frames and refining a `10 ms` grid down to `1.25 ms` (`E08-10` achieves `0.01 ms` max error across six offsets). Two boundaries apply: on periodic drum beats, cap the search half-window below half a beat to avoid locking onto the next bar; on steady rain or wind with no sharp peaks, use a learned neural sync judge like Synchformer (`arXiv:2401.16423`).

With external measurement settled, how does a model lock heterogeneous video and audio streams **internally**? Picture two watches running at different tick rates: **the video watch ticks `24` times per second while the audio watch ticks `25` times per second**. If both streams share the same RoPE base angular frequency $\theta$, then at `t = 2 s` the video hand has rotated `48θ` while the audio hand has raced ahead to `50θ`. Within seconds, cross-modal attention loses phase lock between simultaneous sights and sounds.

**Scaled-RoPE** fixes this with one memorable rule: **when a watch ticks faster, shrink each tick's angle proportionally**. Scaling the audio angular frequency by the rate ratio $r_v / r_a = 24 / 25 = 0.96$ turns `50` audio ticks at `2 s` into `50 × 0.96θ = 48θ`, aligning both hands exactly. In general, $r_a$ cancels out so cross-modal attention depends strictly on true physical time difference $t_a - t_v$:

$$
\theta_j^{(\mathrm{aud})} = \theta_j^{(\mathrm{vid})} \cdot \frac{r_v}{r_a} \implies \left\langle \mathbf{R}\!\left(\theta^{(\mathrm{vid})}\,r_v t_v\right)\mathbf{q}_{v,t_v},\; \mathbf{R}\!\left(\theta^{(\mathrm{aud})}\,r_a t_a\right)\mathbf{k}_{a,t_a} \right\rangle = \mathbf{q}_{v,t_v}^\top\,\mathbf{R}\!\left(\theta^{(\mathrm{vid})}\,r_v (t_a - t_v)\right)\mathbf{k}_{a,t_a} \tag{8-9}
$$

Here $\theta_j^{(\mathrm{vid})}$ and $\theta_j^{(\mathrm{aud})}$ are the $j$-th RoPE frequencies for video and audio, $\mathbf{R}(\cdot)$ is the rotary matrix, and $\mathbf{q}_{v,t_v}, \mathbf{k}_{a,t_a}$ are video queries and audio keys at physical times $t_v, t_a$.

Streaming long video hits another subtle snag: the **Attention Sink**. Softmax forces attention weights to sum to `1` at every step; when an audio frame has nothing to do with earlier video frames, leftover probability mass spills into early tokens and injects crosstalk. OmniForcing (`arXiv:2603.11647`) prepends a zero-rotation, zero-value "acoustic wastebasket" slot that absorbs unused mass (`E08-11` drains `74%` of surplus weight and cuts noise norm by nearly three-quarters), satisfying softmax without corrupting valid frames.

![Figure 8-SVG-1: Cross-rate audio-visual Scaled-RoPE phase locking and asymmetric ITU-R sync window](../figures_en/svg/svg_ch08_scaled_rope_av.svg)

Figure 8-SVG-1 stacks internal clock alignment directly above the perceptual referee. In the top band, scaling `12.5 Hz` audio against `24 fps` video by `24 / 12.5 = 1.92` pins both timelines to the same physical ticks (`0.25 s`, `0.50 s`, `0.80 s`). In the bottom band, the asymmetric ITU-R and EBU R37 bounds show why internal locking matters—any positive drift quickly slams into the `+45 ms` early-audio wall (you can also inspect 3D rotary grids interactively in [Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en)).

![Figure 43: ITU-R BT.1359 and EBU R37 asymmetric AV sync tolerance windows and cross-modal onset correlation curve (mechanistic simulation)](../figures_en/fig43_ch08_av_sync_offset_curve.png)

Pair Figure 43 with the two shared-gain listening sets below to hear a `+120 ms` sync slip firsthand (lower volume first):

| Listening File | Signed AV Offset | What to Listen For |
|---|---|---|
| [`av_sync_0ms.wav`](../assets/audio/v2/scenes/av_sync_0ms.wav) (Audio Pack v2) | **`0 ms` locked** | Real CC0 clay hand drum lands dead-on the `0.40–2.90 s` (`500 ms`) visual beat grid |
| [`av_sync_plus120ms_desync.wav`](../assets/audio/v2/scenes/av_sync_plus120ms_desync.wav) (Audio Pack v2) | **`+120 ms` delayed** | Same drum shifted `120 ms` late (`0.52–3.02 s`), sitting right on the ITU-R `-125 ms` cliff |
| [`ch08_av_in_sync.wav`](../codes/chapters/ch08/audio/ch08_av_in_sync.wav) (tick + drum reference) | **`-0.2 ms`** | `2.6 kHz` visual cue tick and drum strike fuse into four tight single hits |
| [`ch08_av_desync_120ms.wav`](../codes/chapters/ch08/audio/ch08_av_desync_120ms.wav) (tick + drum reference) | **`-120.3 ms`** | Drum lags the tick by `120 ms`, splitting immediately into an obvious "tick–thud" flam |

<a name="sec-8-3-2"></a>

### 8.3.2 Mainstream Synchronized V2A Foley Designs

Video-to-audio Foley has moved past frozen audio backbones with bolt-on visual adapters toward joint multimodal flow matching and motion tracking (with frame-level sounding/silence interfaces such as [StemCue](https://arxiv.org/html/2612.17710v1) opening off-screen and stem-level editing):

| V2A Architecture | Core Sync & Generation Mechanism | Engineering Profile & Boundary |
|---|---|---|
| **MMAudio** (`2412.15322`, 1.0B) | MM-DiT OT-CFM + `8 FPS` CLIP + `25 FPS` Synchformer + Scaled-RoPE | Open-source Foley benchmark; `<2 s` on H100 (`MIT` code / non-commercial weights) |
| **ThinkSound** (`2506.21448`, 1.3B) | MLLM chain-of-thought audio script + interactive flow-matching DiT | Drops fewer events on busy multi-object shots (non-commercial research license) |
| **HunyuanVideo-Foley** (`2508.16930`) | `48 kHz` DAC-VAE + hybrid DiT + SigLIP-2 + ATST-Frame REPA | Strong full-band texture; check regional and MAU community license terms before shipping |

For a side-by-side structural comparison and isolated reproduction scripts covering MMAudio, ThinkSound, and SAM Audio, consult [HB-02 §4.5](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md#sec-4-5).

<a name="sec-8-3-3"></a>

### 8.3.3 Native Joint Audio-Visual Diffusion (JAVG): Why Post-Dubbing Falls Short

Generating silent video first and dubbing sound afterward leaves the visual branch "deaf" during lip closures and rigid collisions, causing subtle mismatches on close-ups. In contrast, **Native Joint Audio-Visual Generation (JAVG)** evolves 3D spatiotemporal video latents $\mathbf{z}^{(v)}$ and 1D audio latents $\mathbf{z}^{(a)}$ together from noise inside one backbone, locking cause and effect at every denoising step.

Combining both streams immediately exposes a massive token imbalance. On a 2-second `24 FPS` clip, `8×` temporal and spatial compression still leaves `6 × 448 = 2,688` video latent patches, whereas `25 Hz` audio needs only `50` frames—**nearly `54×` more visual tokens than audio tokens**. Averaging one global loss across all tokens starves audio to under `2%` of total gradient energy. JAVG therefore separates per-modality QKV projections and `AdaLN-Zero` layers, allows decoupled flow times $(\tau_v, \tau_a)$ on the shared physical clock of Eq. `(8-9)`, normalizes each modality's loss independently, and balances audio gradients via $\lambda_a$:

$$
\mathcal{L}_{\mathrm{JAVG}}(\theta) = \mathbb{E}_{\tau_v,\tau_a,\mathbf{z}_0,\mathbf{z}_1}\!\Big[\big\|\mathbf{v}_\theta^{(v)}(\mathbf{z}_{\tau_v}^{(v)}, \mathbf{z}_{\tau_a}^{(a)}, \tau_v, \tau_a, \mathbf{c}) - (\mathbf{z}_1^{(v)} - \mathbf{z}_0^{(v)})\big\|_2^2 + \lambda_a\,\big\|\mathbf{v}_\theta^{(a)}(\mathbf{z}_{\tau_v}^{(v)}, \mathbf{z}_{\tau_a}^{(a)}, \tau_v, \tau_a, \mathbf{c}) - (\mathbf{z}_1^{(a)} - \mathbf{z}_0^{(a)})\big\|_2^2\Big] \tag{8-10}
$$

Here $\mathbf{v}_\theta^{(v)}$ and $\mathbf{v}_\theta^{(a)}$ are the predicted video and audio velocities conditioned on prompt $\mathbf{c}$, and $\lambda_a$ is the audio loss weight. Pinning clean video ($\tau_v \equiv 1$) and training only the second term reduces Eq. `(8-10)` exactly to synchronized V2A Foley; setting $\lambda_a = 0$ reduces it to silent video generation. Even better, multi-speaker lip sync emerges without face detectors. All `448` spatial patches in one video frame share the same temporal index $p_v = r_v t_v$ while keeping distinct $(h, w)$ spatial coordinates, so time-axis RoPE cross-attention binds audio frame $t_a$ directly to whichever mouth or object is moving.

![Figure 114: Native joint audio-visual generation (JAVG): heterogeneous latents, dual-tower phase-locked DiT (unified ITU-R BT.1359 sign), and offline vs. streaming decoding](../figures_en/fig114_concept_joint_av_ltx2.png)

Figure 114 traces the entire path from `~54×` token-imbalanced latents through the dual-tower phase-locked DiT to two deployment tracks. Offline high-fidelity production is anchored by **LTX-2.5** (`22B` unified AV DiT, community license capped at `USD 10M` annual revenue) and **OpenMOSS MOVA** (`32B` sparse MoE, `Apache-2.0`). Streaming low-latency deployment is represented by **OmniForcing** (`arXiv:2603.11647`), which combines block-causal distillation with Audio Sink tokens to reach `~25 FPS` and `~0.7 s` first-chunk latency on one GPU. Closed commercial systems and deprecated API statuses are tracked centrally in the [Ecosystem Dashboard · SOTA Table](../site_en/ecosystem.html#tab-sota).

> **Cross-Modal Physical Failure Boundary**: Testing multiple JAVG models on 8-second clips, **AV-Phys Bench** (`arXiv:2605.07061`) found that abrupt camera cuts or physical transitions immediately degrade AV sync scores. On **counter-physical prompts** (such as *"a feather landing on cotton makes a sledgehammer clang"*), models still defer to visual priors, and streaming drift past 10 seconds requires dedicated regression checks.

---

<a name="sec-8-4"></a>

## 8.4 Instruction Audio Editing & Universal Prompted Separation (Anatomy: Meta SAM Audio)

The first three sections built audio from scratch. In post-production and voice-agent front-ends, engineers just as often need surgical extraction—pulling an ambulance siren out of a street interview or lifting a lead guitar cleanly from a band mix. This task evolved from discriminative complex masks (AudioSep / CLAPSep) and single-stem instruction diffusion (AUDIT / FlowSep) to **dual-stem joint flow matching (Meta SAM Audio, `arXiv:2512.18099`)**, which we dissect in full here.

<a name="sec-8-4-1"></a>

### 8.4.1 Meta SAM Audio: Why Two Canvases Beat One (the `464d` Concatenation Rule)

A single-stem generative separator is like asking an illustrator to turn in only a cut-out foreground without the background: quiet guitar tails quietly vanish into thin air, or hallucinated textures creep in uninvited. To prevent energy leakage, **Meta SAM Audio** forces the DiT to synthesize both the **target stem $\mathbf{z}_{\mathrm{tgt}}$** and the **residual stem $\mathbf{z}_{\mathrm{res}}$** on the same canvas, making every bit of mix energy account for itself.

To remove discrete RVQ bottlenecks from Descript Audio Codec (DAC), SAM Audio adopts a continuous **`48 kHz / 25 Hz` DAC-VAE** (`40 ms` per frame, `128d` per stem) and follows one clean multimodal wiring rule: **every signal aligned frame-by-frame at `25 Hz` concatenates along channels; variable-length text enters through per-layer cross-attention**. Concatenating target (`128d`) and residual (`128d`) gives a `256d` dual-stem state. Appending the raw mixture (`128d`), SAM 2 visual mask features (`64d`), and frame-level span switches (`16d`, `+`/`<sil>`) packs each DiT frame into **`464d`** across `500M / 1B / 3B` open checkpoints, regularized early by an auxiliary AED/SED alignment loss:

$$
\begin{aligned}
\mathbf{x}_1 &= \bigl[\mathbf{z}_{\mathrm{tgt}} \;\|\; \mathbf{z}_{\mathrm{res}}\bigr] \in \mathbb{R}^{T \times 256}, \qquad
\mathbf{x}_\tau = (1 - \tau)\mathbf{x}_0 + \tau \mathbf{x}_1, \\
\mathcal{L}_{\mathrm{SAM\text{-}Audio}}(\theta) &= \mathbb{E}\!\Big[\big\|\mathbf{v}_\theta(\mathbf{x}_\tau, \tau \mid \mathbf{z}_{\mathrm{mix}}, \mathbf{c}_{\mathrm{text}}, \mathbf{c}_{\mathrm{vis}}, \mathbf{c}_{\mathrm{span}}) - (\mathbf{x}_1 - \mathbf{x}_0)\big\|_2^2\Big] + \lambda_{\mathrm{aux}}\,\mathcal{L}_{\mathrm{aux}}\!\bigl(\mathrm{MLP}_l(\mathbf{h}^{(l)}),\; \mathbf{f}_{\mathrm{AED}}\bigr)
\end{aligned} \tag{8-11}
$$

Here $\mathbf{x}_1$ stacks clean target and residual latents, $\mathbf{z}_{\mathrm{mix}}$ is the encoded mix, $\mathbf{c}_{\mathrm{text}},\mathbf{c}_{\mathrm{vis}},\mathbf{c}_{\mathrm{span}}$ are trimodal prompts, and $\mathbf{f}_{\mathrm{AED}}$ is the auxiliary acoustic-event target weighted by $\lambda_{\mathrm{aux}}$.

| Input Feature | Encoder & Temporal Alignment | Channel Width / Path |
|---|---|---|
| **Dual-stem noisy state $\mathbf{x}_\tau$** | Target `128d` + residual `128d` | `256d` · channel concat |
| **Raw mixture $\mathbf{z}_{\mathrm{mix}}$** | Frozen DAC-VAE (`25 Hz`) | `128d` · channel concat |
| **Visual mask $\mathbf{c}_{\mathrm{vis}}$** | SAM 2 + Meta PE resampled to `25 Hz` | `64d` · channel concat |
| **Time span $\mathbf{c}_{\mathrm{span}}$** | Start/end timestamps encoded as `+`/`<sil>` | `16d` · channel concat (total **`464d`**) |
| **Text prompt $\mathbf{c}_{\mathrm{text}}$** | Frozen T5-base variable-length sequence | Per-layer Cross-Attention |

At inference, SAM Audio disables CFG and runs a **16-step second-order Midpoint ODE**—each step probes halfway with the starting slope and re-evaluates at the midpoint, costing `16 × 2 = 32 NFE` per draw (`E08-13` shrinks error nearly `38×` relative to 4-step Euler). Sampling `k = 8` parallel candidates and reranking with a reference-free judge totals **`256 NFE`**.

![Figure 115: Meta SAM Audio trimodal separation pipeline: multimodal encoding, dual-stem flow matching, and dual-stem decoding with reranking](../figures_en/fig115_concept_sam_audio_dual_stem.png)

Figure 115 reads straight left to right. The left block encodes the 48 kHz mix plus visual, span, and text prompts, and the middle block feeds `464d` frame-aligned inputs into the dual-stem DiT with T5 cross-attention. On the right, the `256d` output splits into target and residual stems so **SAJ + CLAP** can pick the cleanest draw among 8 candidates. Walk the repository mixture [`ch08_mixture_sum.wav`](../codes/chapters/ch08/audio/ch08_mixture_sum.wav) (Bach piano + African hand drum; clean target [`ch08_chord_target.wav`](../codes/chapters/ch08/audio/ch08_chord_target.wav)) through SAM Audio's **end-to-end tensor and conservation pipeline** (audition the §8.4.2 soft-Wiener teaching proxy [`ch08_sam_separated_target.wav`](../codes/chapters/ch08/audio/ch08_sam_separated_target.wav)):

| Walkthrough Stage | Tensor Shape & Core Operation (at $T_{\mathrm{sec}} = 2.5\ \mathrm{s}$, `25 Hz` $\Rightarrow T \approx 63$ frames) | Physical & Engineering Role |
|---|---|---|
| **1. Assemble `464d` canvas** | DAC-VAE encodes mix to `(1, T, 128)`, concatenating dual Gaussian noise `(1, T, 256)` + zero visual pad `(1, T, 64)` + full span `(1, T, 16)` $\to$ **`(1, T, 464)`** | Channel-concatenates all frame-aligned cues for exact millisecond phase lock |
| **2. 16-step Midpoint ODE** | Prompt `"solo grand piano"` enters per-layer cross-attention via T5; 16 second-order midpoint steps (`32 NFE`/draw) emit clean dual latents `(1, T, 256)` | Target and residual compete on one canvas so soft piano tails never vanish |
| **3. Best-of-8 & conservation** | Draws 8 candidates (`256 NFE`), splits `2 × (1, T, 128)` into waveforms, reranks with `SAJ + CLAP`, and splits residual $\tfrac{1}{2}\mathbf{e}_{\mathrm{cons}}$ via Eq. `(8-13)` | Enforces zero null-test mix error (proxy lifts SI-SDR from `+1.6` to **`+16.7 dB`**) |

<a name="sec-8-4-2"></a>

### 8.4.2 Proving the SI-SDR Phase Trap in 4 Numbers, Mix-Conservation Projection & the Best-of-`k` Knee

A separator should not lose points simply for outputting a stem at half volume. Accordingly, **Scale-Invariant Signal-to-Distortion Ratio (SI-SDR)** projects estimate $\hat{\mathbf{s}}$ orthogonally onto reference $\mathbf{s}$ to find optimal gain $\alpha^*$, removing any non-zero scale $c \neq 0$ before taking the log energy ratio of parallel signal to orthogonal error:

$$
\alpha^* = \frac{\langle \hat{\mathbf{s}}, \mathbf{s} \rangle}{\|\mathbf{s}\|_2^2}, \qquad
\mathrm{SI\text{-}SDR}(\mathbf{s}, \hat{\mathbf{s}}) = 10\log_{10}\frac{\|\alpha^*\mathbf{s}\|_2^2}{\|\hat{\mathbf{s}} - \alpha^*\mathbf{s}\|_2^2}, \qquad
\mathrm{SI\text{-}SDR}(\mathbf{s}, c\hat{\mathbf{s}}) = \mathrm{SI\text{-}SDR}(\mathbf{s}, \hat{\mathbf{s}})\quad (c \ne 0) \tag{8-12}
$$

Here $\alpha^*\mathbf{s}$ is the aligned target projection and $\hat{\mathbf{s}} - \alpha^*\mathbf{s}$ is the orthogonal distortion vector. SI-SDR works nicely for discriminative masks, yet it hides a stunning trap for generative separators: **even if a generated stem sounds perceptually flawless, a global lag of just `1 ms` can plunge SI-SDR straight to $-\infty\ \mathrm{dB}$**. You need zero trig identities—**4 numbers prove it outright**:

1. Sample a `250 Hz` sine wave (period `4 ms`) every `1 ms`; one full cycle is four numbers: $\mathbf{s} = [1,\ 0,\ -1,\ 0]$.
2. Delay that waveform by just **`1 ms`** (one quarter-cycle); the four samples shift to: $\hat{\mathbf{s}} = [0,\ 1,\ 0,\ -1]$.
3. Take their inner product: $\langle \hat{\mathbf{s}}, \mathbf{s} \rangle = 0\times 1 + 1\times 0 + 0\times(-1) + (-1)\times 0 = \mathbf{0}$!

With zero inner product, $\alpha^* = 0$, the numerator energy vanishes, and SI-SDR crashes to $-\infty\ \mathrm{dB}$. Watch out for pure polarity inversion ($c = -1$) as well: it leaves the squared ratio unchanged yet cancels on remix, so always verify $\alpha^* > 0$. This phase fragility is exactly why generative separation pairs SI-SDR with reference-free perceptual judge **SAJ** (SAM Audio Judge, 1–5 scale) and human overall listening scores **OVR**.

![Figure 8-SVG-2: SI-SDR orthogonal projection geometry and 250 Hz phase-shift zero-projection trap](../figures_en/svg/svg_ch08_sisdr_phase_trap.svg)

Figure 8-SVG-2 turns both proofs into simple geometry. On the left, stretching $\hat{\mathbf{s}}$ scales the right triangle uniformly without changing its angle, keeping SI-SDR constant. On the right, a `1 ms` lag aligns the `250 Hz` peaks with the reference zero-crossings, turning the two vectors perpendicular so the projection vanishes.

When post-production demands that separated target and residual stems sum **exactly** back to the original mix, define the conservation gap $\mathbf{e}_{\mathrm{cons}}=\mathbf{x}_{\mathrm{mix}}-(\hat{\mathbf{s}}_{\mathrm{tgt}}+\hat{\mathbf{s}}_{\mathrm{res}})$. By the elementary inequality $a^2+b^2 \ge \tfrac{1}{2}(a+b)^2$, splitting the gap **50/50** across both stems achieves exact reconstruction at the minimum total squared edit energy:

$$
\tilde{\mathbf{s}}_{\mathrm{tgt}} = \hat{\mathbf{s}}_{\mathrm{tgt}} + \frac{1}{2}\mathbf{e}_{\mathrm{cons}}, \qquad
\tilde{\mathbf{s}}_{\mathrm{res}} = \hat{\mathbf{s}}_{\mathrm{res}} + \frac{1}{2}\mathbf{e}_{\mathrm{cons}} \implies \tilde{\mathbf{s}}_{\mathrm{tgt}} + \tilde{\mathbf{s}}_{\mathrm{res}} \equiv \mathbf{x}_{\mathrm{mix}} \tag{8-13}
$$

Here $\tilde{\mathbf{s}}_{\mathrm{tgt}}$ and $\tilde{\mathbf{s}}_{\mathrm{res}}$ are the projected stems that reconstruct $\mathbf{x}_{\mathrm{mix}}$ with zero null-test residue. Check one sample in three seconds: mix `10`, predicted target `6`, predicted residual `2` (sum `8`, gap `+2`); adding `+1` to each stem gives `7` and `3` with squared cost $1^2+1^2 = 2$, strictly below dumping all `+2` onto one stem ($2^2+0^2 = 4$). In `E08-14`, this wipes out a `9.9%` conservation error while preserving `+15.6 dB` SI-SDRi—at the trade-off that half of any residual error leaks back into the target.

Finally, weigh the compute trade-off of Best-of-$k$ test-time reranking. With single-draw quality spread $\sigma_Q$ and judge–human correlation $\rho \in [0, 1]$, expected selection gain grows sublinearly like $\sim\sqrt{2\ln k}$ for standard normal draws $Z_j \sim \mathcal{N}(0,1)$:

$$
\Delta Q_{\mathrm{Bo}k} = \mathbb{E}\!\left[Q_{j^*} - \bar{Q}\right] \approx \rho\,\sigma_Q\,\mathbb{E}\!\left[\max_{1 \le j \le k} Z_j\right] \tag{8-14}
$$

Here $\bar{Q}$ is the mean single-draw quality and $Q_{j^*}$ is the true quality of the top-ranked candidate.

| Candidates $k$ | Total NFE (`32k`) | Extreme-Value Factor $\mathbb{E}[\max Z_j]$ | `E08-16` Calibrated Gain | Cost-Benefit Verdict |
|---|---|---|---|---|
| `1` | `32` | `0.00` | `0.0 dB` | Single-draw baseline; occasional bleed |
| `2` | `64` | `0.56` | `+1.5 dB` | Biggest jump from first doubling |
| `4` | `128` | `1.03` | `+2.1 dB` | Steady improvement at moderate cost |
| **`8` (golden knee)** | **`256`** | **`1.42`** | **`+2.9 dB`** | **Default sweet spot for quality vs. cost** |
| `16` | `512` (`2×` cost) | `1.77` (`+0.34` only) | Sharp diminishing returns | Doubles compute for barely audible gain |

The sharper hazard sits in $\rho$: on unusual instruments or heavy reverberation where the judge decouples from human ears ($\rho \to 0$), expected gain collapses to zero, burning `8×` compute or even picking distorted samples that game the judge.

![Figure 44: Meta SAM Audio six-domain text-prompted separation SAJ/OVR scores and test-time Best-of-k diminishing returns](../figures_en/fig44_ch08_sam_audio_stem_snr.png)

Figure 44(a) quotes six-domain paper averages where dual-stem `SAM Audio` (`SAJ 4.52 / OVR 4.09`) decisively beats single-stem `FlowSep` (`2.27 / 2.42`) and discriminative `AudioSep` (`2.67 / 2.85`). Panel (b) pins the diminishing-returns knee at `k = 8` (`256 NFE`): great for offline studio stems, yet far too heavy for `<50 ms` live call denoising (covered in [Chapter 18 §18.2](18_spatial-array-enhancement-bridge.md#sec-18-2)).

**Four-Stem Three-Step Listening Audit** (lower volume first): The separated track below uses a dual-stem mix-consistent soft-Wiener teaching proxy rather than SAM Audio neural weights, exported at shared gain from real CC0 Bach piano and clay hand-drum masters. Listen in the order mix $\to$ separated $\to$ clean reference to verify `+15.0 dB` SI-SDRi and exact mix conservation:

| Listening Order & Audio File | Target `SI-SDR` | Listening & Separation Audit Cue |
|---|---|---|
| **Step 1 · Raw mix**: [`ch08_mixture_sum.wav`](../codes/chapters/ch08/audio/ch08_mixture_sum.wav) | `+1.6 dB` | Physical sum of piano and drum; low drum transients mask piano overtones |
| **Step 2 · Proxy separation**: [`ch08_sam_separated_target.wav`](../codes/chapters/ch08/audio/ch08_sam_separated_target.wav) | **`+16.7 dB`** | **`SI-SDRi +15.0 dB`**, residual bleed `0.4%`, exact `0` conservation error via Eq. `(8-13)` |
| **Step 3 · Target reference**: [`ch08_chord_target.wav`](../codes/chapters/ch08/audio/ch08_chord_target.wav) | Reference anchor | Clean Bach grand piano passage (target stem) |
| **Bonus · Residual reference**: [`ch08_percussion_residual.wav`](../codes/chapters/ch08/audio/ch08_percussion_residual.wav) | Interferer reference | Clean African clay hand-drum percussion (residual stem) |

One closing evaluation warning: a [language-queried separation study](https://arxiv.org/html/2612.22063v1) shows that evaluation must score *audio cleanliness* separately from *prompt adherence* (cleanly extracting a phone ring when asked for a doorbell still fails), and reference-free judges never replace phase checks or blind listening.

---

<a name="sec-8-5"></a>

## 8.5 Failure-Boundary Summary & 16 Zero-GPU Exercises (E08-01 – E08-16)

<a name="sec-8-5-1"></a>

### 8.5.1 Chapter-Wide Mechanism Failure-Boundary Matrix

| Mechanism Module | Valid Regime | Falsifiable One-Line Failure Boundary | Engineering Remedy / Alternative |
|---|---|---|---|
| **AdaLN-Zero + OT-CFM + Dual-CFG** | `10–25` step broadband SFX & music | Single CFG $w_{\mathrm{cfg}}>7$ or Dual-CFG $w_1+w_2>9$ clips treble; >3 overlapping events drop or swap | Hold $w_1+w_2\le 9$; add CoT scripts or timestamps; audit licenses in [`ecosystem.html#tab-license`](../site_en/ecosystem.html#tab-license) |
| **Open-Loop AR Full-Song LM** | Short/medium lyric passages | Unanchored tempo bias explodes quadratically per Eq. `(8-6)`, derailing past 3 minutes | Switch to hybrid Planner LM + chunked DiT or symbolic score; audit style-encoder licenses |
| **V2A / JAVG Cross-Rate Sync** | Single-shot clear AV sync | `160 BPM` 32nd notes collide `37.5%` on `12.5 Hz`; counter-physical prompts bow to visual priors | Pair Scaled-RoPE + `25 FPS` sync features + Audio Sink; verify with signed ITU-R windows |
| **Dual-Stem Flow Separation (SAM Audio)** | Offline trimodal high-precision stems | `Best-of-8` (`256 NFE`) cannot stream live; `1 ms` phase shift collapses SI-SDR; $\rho\to 0$ breaks reranking | Route live denoising to [Ch. 18 §18.2](18_spatial-array-enhancement-bridge.md#sec-18-2); apply Eq. `(8-13)` projection + SAJ + blind test |

### Hands-On Micro-Toys & Standalone Workbook (E08-01 – E08-16, 16 Exercises)

> To keep the core chapter focused on physical intuition without spoiling answers inline, all **16 zero-GPU exercises (`E08-01 – E08-16`)** live in Volume III.
>
- **10-second audible failure micro-toy (`toy05`)**: Run `.venv/bin/python scripts/omni_lab.py toy 05` to hear CFG overshoot and audio generation guidance firsthand (supports `--in your_voice.wav` and `--student` checks).
- **Open full workbook & step-by-step solutions**: [Chapter 8: Music, SFX, Native Audio-Video Generation & Prompted Separation Workbook (16 exercises)](../exercises_en/ex08_music-sfx-av-generation.md)
- **Check student stubs by ID**: `.venv/bin/python scripts/omni_lab.py check E08-01` or `check ch08`

> **3-Sentence Relay Baton (handing off to [Chapter 9: Full-Duplex Dialogue](09_full-duplex-dialogue.md))**:
> 1. You now command the core levers—continuous VAEs, 1D DiT flow matching, Scaled-RoPE dual-watch phase locking, and dual-stem mix conservation—for synthesizing and dissecting arbitrary broadband sound and video.
> 2. Yet every generator in this chapter worked inside a quiet studio, pressing generate once and outputting one-way audio; put it on a live phone line across from a human who pauses mid-thought, murmurs "mm-hmm," or cuts in mid-sentence, and one-way generation collapses instantly.
> 3. Next, Part III opens Real-Time Dialogue & Voice Agent Systems by stepping into one real 5-second flight-rebooking phone call to unpack how models listen, speak, and yield on a `200 ms` cadence.

## Further Reading & Core References

1. **SFX Diffusion & Representation Alignment**: Liu et al. (2023), *AudioLDM 2* (`2308.05734`); Tjandra et al. (2025), *Audiobox Aesthetics* (`2502.05139`); Evans et al. (2024), *Stable Audio* (`2402.04825`, `2407.14358`) & Novack et al. (2025), *Open Small* (`2505.08175`); Yu et al. (2024), *REPA* (`2410.06940`); Hung et al. (2024), *TangoFlux* (`2412.21037`); Liu et al. (2025), *ThinkSound* (`2506.21448`); Sun et al. (2026), *MiDashengLM-Gen* (`2608.11804`).
2. **Full-Song Music Generation**: Copet et al. (2023), *MusicGen* (`2306.05284`); Gong et al. (2026), *ACE-Step 1.5* (`2602.00744`); Jiang et al. (2025), *DiffRhythm 2* (`2510.22950`); Yuan et al. (2026), *YuE2* (`2609.33757`).
3. **AV Sync & Native JAVG**: Iashin et al. (2024), *Synchformer* (`2401.16423`); Cheng et al. (2024), *MMAudio* (`2412.15322`); Shan et al. (2025), *HunyuanVideo-Foley* (`2508.16930`); HaCohen et al. (2026), *LTX-2* (`2601.03233`); Su et al. (2026), *OmniForcing* (`2603.11647`); Cui et al. (2026), *AV-Phys Bench* (`2605.07061`); *StemCue* (`2612.17710`).
4. **Prompted Separation & Editing**: Liu et al. (2023), *AudioSep* (`2308.05037`); Yuan et al. (2024), *FlowSep* (`2409.07614`); Shi et al. (2025), *SAM Audio* (`2512.18099`); Language-Queried Audio Separation Evaluation (`2612.22063`).
