# Chapter 36 · Elective Extension II: Broadband SFX, Long-Form Music, Audiovisual Sync, and Open-Prompt Separation

🌐 [简体中文](../chapters/36_elective-music-sfx-av-separation.md) ｜ **English**

> **Vol.6 Elective Extension Scope**: This chapter is the second elective module in **Vol.6 (Elective Extensions)** and does not block linear reading of the speech LLM and full-duplex core in Volumes 1–5. General Optimal-Transport Conditional Flow Matching (OT-CFM) continuity equations, bimodal closed-form velocity fields, and Euler/Heun solvers reside in [Chapter 35 §35.2](35_elective-modern-acoustic-generation.md#sec-35-2) (paired with kernel [`g39_otcfm_bimodal_euler_heun.py`](../codes/kernels/g39_otcfm_bimodal_euler_heun.py)). Here we connect briefly to that foundation and focus on four mechanisms unique to broadband audio and audiovisual modeling:
> 1. **Broadband SFX DiT Mathematics (§36.1)**: `AdaLN-Zero` scaling with `1 + γ` to prevent zero-gradient deadlock, singularity-free `v`-prediction at high noise, masked ODE local inpainting, and training-only `REPA` semantic guidance.
> 2. **Long-Form Song Structure and Release Mastering (§36.2)**: Four-minute frame-rate and token budgets, tempo-drift variance decomposition $b^2\mu_{\mathrm{bias}}^2 + b\sigma_{\mathrm{jit}}^2$, and three mastering stages (`-14 LUFS`, `-1.0 dBTP`, and `<120 Hz` mono bass).
> 3. **Audiovisual Sync and V2A Foley (§36.3)**: Asymmetric ITU-R sync windows rooted in physical sound propagation delay, `Scaled-RoPE` dual-clock phase locking, and comparisons across MMAudio, AudioX, and ThinkSound.
> 4. **Native JAVG and Full Dissection of `Meta SAM Audio 464d` (§36.4)**: Dual-tower `54×` token-volume imbalance weighting, `464d` channel concatenation, a `2.5 s` layer-by-layer tensor walkthrough, 16-step Midpoint ODE integration, a four-number proof of the SI-SDR phase-shift trap, mixture-conservation splitting, and the `Best-of-8` inflection point.
>
> - **Dual-Track Reading Path (`Skip-to-Delta`)**: Engineers familiar with flow matching and diffusion basics can skim the §36.1.1 intro and jump straight to `AdaLN-Zero` / `v`-prediction and `REPA`, long-song tempo-drift variance decomposition, `Scaled-RoPE` audiovisual phase locking, and `Meta SAM Audio 464d` conservation projection; beginners should read §36.1–§36.4 sequentially while running `omni_lab.py run E08-YY --trace`.
> - **Code and Ecosystem Entry Points**: All zero-GPU pure-NumPy verification scripts reside in [`chapter08_experiments.py`](../codes/chapters/ch08/chapter08_experiments.py) (run directly via `.venv/bin/python scripts/omni_lab.py run E08-YY --trace`). Full commercial pricing and four-layer license ledgers live in the [Ecosystem Dashboard](../site_en/ecosystem.html#tab-sota), [HB-02 §4.5](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md#sec-4-5), and [HB-06 §2.1](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-2-1).

Stepping into a sound studio reveals four engineering problems far beyond conversational speech. A system may synthesize `20 Hz–20 kHz` broadband sound effects from a sentence like "a glass shatters on tile during a storm," or compose a four-minute stereo song with crisp vocals locked to a tight drum grid. It may also generate millisecond-accurate Foley for silent video, synthesize lip-locked native audiovisual streams in one pass, or isolate one instrument from a mix using text, visual masks, or time spans.

All four tasks have converged onto a shared engineering backbone. A full-band continuous audio Variational Autoencoder (VAE) compresses raw waveforms into dense latent frames. A 1D Diffusion Transformer (1D DiT) with `AdaLN-Zero` conditioning then performs flow-matching denoising and cross-modal alignment, while conservation projections and perceptual judges guard against objective-metric blind spots.

![Figure 36-1 (36-SVG-1): Overview of broadband SFX AdaLN-Zero and v-prediction/REPA, four-minute song tempo drift, Scaled-RoPE audiovisual phase locking, and Meta SAM Audio 464d dual-stem separation](../figures_en/svg/svg_v3_v6_03_music_v2a_sam_audio_464d.svg)

*Figure 36-1 (36-SVG-1) unifies the four threads of this chapter. `AdaLN-Zero` and `v`-prediction with `REPA` stabilize broadband SFX training and inference, low-frame-rate planning and three-stage mastering lock four-minute song structure, `Scaled-RoPE` aligns heterogeneous audiovisual clocks, and `Meta SAM Audio 464d` performs open-prompt separation via dual-stem flow matching and conservation projection.*

> **Minimal Operational Metrics Box (See [Chapter 31](31_eval-principles-anti-shortcuts.md) for all four audio red lines and the eight-element reporting standard)**
>
> | Metric | Better | Minimal Operational Meaning | Practical Engineering Reminder |
> |---|---|---|---|
> | **FAD** | $\downarrow$ | Gaussian mean and covariance distance between real and generated audio features | `16 kHz` VGGish misses high frequencies; use CLAP or full-band encoders with $\mathrm{FAD}_\infty$ debiasing for `44.1/48 kHz` music |
> | **KLD** | $\downarrow$ | KL divergence between event-classifier posteriors on real vs. generated clips | Checks event class alignment only; blind to stereo imaging and high-frequency buzz |
> | **CLAPScore** | $\uparrow$ | Cosine similarity between generated audio and text prompts in CLAP space | Vulnerable to bag-of-words bias and event-order blindness; never replaces human blind listening |
> | **DeSync** | $\downarrow$ | Estimated audiovisual timing offset (`ms`) via Synchformer or onset cross-correlation | Preserve the sign under ITU-R BT.1359: lagging audio is negative (to `-125 ms`), leading audio is positive (to `+45 ms`) |
> | **SI-SDR** | $\uparrow$ | Scale-invariant target signal-to-distortion ratio (`dB`) after optimal scalar scaling | Report net gain **SI-SDRi** and crosstalk together; tiny generative phase shifts can drive raw SI-SDR to zero |

### Core Chapter Symbols

| Symbol | Meaning and Engineering Role | Dimension / Unit |
|---|---|---|
| $\tau,\ \mathbf{z}_0,\ \mathbf{z}_1$ | Continuous flow time, standard Gaussian noise, and clean latent | $\tau\in[0,1]$; $\mathbb{R}^{T\times D}$ |
| $\boldsymbol{\gamma},\ \boldsymbol{\beta},\ \boldsymbol{\alpha}$ | `AdaLN-Zero` scale delta, shift bias, and residual output gate | $\mathbb{R}^{D}$, zero-initialized |
| $\alpha_\tau,\ \sigma_\tau,\ \mathbf{v}_\tau$ | Unit-circle cosine schedule coefficients and orthogonal `v`-prediction target | $\alpha_\tau^2+\sigma_\tau^2=1$ |
| $w_{\mathrm{cfg}},\ w_1,\ w_2$ | Single-condition and Dual-CFG guidance weights | Non-negative scalars, $w_1+w_2\le 9$ |
| $D,\ f_r,\ Q_{\mathrm{eff}},\ \mu_{\mathrm{bias}},\ \sigma_{\mathrm{jit}}$ | Song duration, latent frame rate, effective codebooks, tempo bias, and random jitter | `s`, `Hz`, integer, `ms`, `ms` |
| $\Delta_{\mathrm{AV}},\ r_v,\ r_a,\ \theta_j$ | Audiovisual offset ($t_{\mathrm{video}}-t_{\mathrm{audio}}$), video/audio frame rates, and RoPE angular frequencies | `ms`, `FPS`, `Hz`, `rad` |
| $\mathbf{z}_{\mathrm{tgt}},\ \mathbf{z}_{\mathrm{res}},\ \mathbf{e}_{\mathrm{cons}}$ | SAM Audio dual-stem latents and mixture-conservation residual | Dual `128d×2` concatenated to `256d` |

---

<a name="sec-36-1"></a>

## 36.1 Broadband SFX Generation Math: AdaLN-Zero, Singularity-Free v-Prediction, and REPA

Human conversational speech packs most of its energy into the `80 Hz–8 kHz` vocal-tract band and always originates from the same physical instrument. General sound effects (SFX) and Foley immediately span the full `20 Hz–20 kHz` audible spectrum. A single clip can mix sub-millisecond glass-shatter transients, dense broadband rain textures, and multi-second hall reverb tails.

Early diffusion SFX models such as AudioLDM and AudioLDM 2 treated a Mel spectrogram as a 2D grayscale image inside a convolutional U-Net. That visual borrowing hides a physical flaw. Shifting a cat ten pixels left leaves it a cat, so translation equivariance holds for vision. Along the acoustic frequency axis, however, harmonic spacing and critical bandwidths are strongly non-uniform; shifting a `200 Hz` wood knock up to `4,000 Hz` turns it into harsh metallic scraping.

Switching to a **full-band continuous audio VAE + 1D Diffusion Transformer (1D DiT) + conditional flow matching** solves this bottleneck. The encoder compresses each `40–46 ms` slice across the entire frequency band into one continuous latent vector, breaking rigid frequency-translation assumptions inside the channel dimension. The 1D DiT then applies global temporal self-attention across impacts and reverb tails, producing high-fidelity broadband stereo in `10–25` integration steps.

<a name="sec-36-1-1"></a>

### 36.1.1 AdaLN-Zero: Why the Scale Knob Must Be Written as 1 + γ

Picture a deep audio DiT as a rack of chained studio mixing consoles. If step 0 randomly amplifies injected noise, gradients in deep layers explode within a few batches. **`AdaLN-Zero`** attaches three conditioning knobs to each attention and feed-forward sublayer: a scale delta $\boldsymbol{\gamma}$, a baseline shift $\boldsymbol{\beta}$, and a residual output gate $\boldsymbol{\alpha}$. Zero initialization closes the output valves at step 0, making every block start as a strict identity map.

Given an audio latent sequence $\mathbf{X} \in \mathbb{R}^{T \times D}$ and a pooled conditioning vector $\mathbf{c}_{\mathrm{emb}} \in \mathbb{R}^{D_c}$ encoding flow time $\tau$, timing metadata, and global context, each DiT block regresses six $D$-dimensional modulation vectors via a zero-initialized linear layer:

$$
\bigl[\boldsymbol{\gamma}_1,\; \boldsymbol{\beta}_1,\; \boldsymbol{\alpha}_1,\; \boldsymbol{\gamma}_2,\; \boldsymbol{\beta}_2,\; \boldsymbol{\alpha}_2\bigr] = \mathbf{W}_{\mathrm{mod}}\,\mathrm{SiLU}(\mathbf{c}_{\mathrm{emb}}) + \mathbf{b}_{\mathrm{mod}} \in \mathbb{R}^{6D} \tag{36-1}
$$

Here, $\mathbf{W}_{\mathrm{mod}}$ and $\mathbf{b}_{\mathrm{mod}}$ denote zero-initialized modulation weights and biases, $\mathbf{c}_{\mathrm{emb}}$ represents the pooled conditioning vector, and the output splits into six $D$-dimensional control vectors $\boldsymbol{\gamma}_{1,2}, \boldsymbol{\beta}_{1,2}, \boldsymbol{\alpha}_{1,2} \in \mathbb{R}^D$. After affine-free LayerNorm $\mathrm{LN}(\cdot)$, the block broadcasts scale, shift, and residual gating across time:

$$
\begin{aligned}
\mathbf{H}_1 &= \bigl(\mathbf{1} + \boldsymbol{\gamma}_1\bigr) \odot \mathrm{LN}(\mathbf{X}) + \boldsymbol{\beta}_1, \qquad
\mathbf{Y} = \mathbf{X} + \boldsymbol{\alpha}_1 \odot \mathrm{Attn}(\mathbf{H}_1), \\
\mathbf{H}_2 &= \bigl(\mathbf{1} + \boldsymbol{\gamma}_2\bigr) \odot \mathrm{LN}(\mathbf{Y}) + \boldsymbol{\beta}_2, \qquad
\mathbf{Z} = \mathbf{Y} + \boldsymbol{\alpha}_2 \odot \mathrm{FFN}(\mathbf{H}_2)
\end{aligned} \tag{36-2}
$$

Here, $\mathbf{X}, \mathbf{Y}, \mathbf{Z} \in \mathbb{R}^{T\times D}$ denote the block input, post-attention state, and post-FFN output, $\odot$ represents elementwise multiplication, and $\mathbf{1} \in \mathbb{R}^D$ denotes the all-ones vector.

A classic implementation bug drops the unit offset and writes bare $\boldsymbol{\gamma}_1$ instead of $(\mathbf{1} + \boldsymbol{\gamma}_1)$. Evaluating the step-0 gradients at zero initialization ($\boldsymbol{\gamma}_1 = \mathbf{0}, \boldsymbol{\alpha}_1 = \mathbf{0}$) exposes the mutual deadlock immediately:

$$
\begin{aligned}
\mathbf{H}_1^{\mathrm{bad}} = \boldsymbol{\gamma}_1 \odot \mathrm{LN}(\mathbf{X})\Big|_{\mathbf{0}}
&\implies \mathbf{H}_1^{\mathrm{bad}} = \mathbf{0},\quad
\frac{\partial \mathcal{L}}{\partial \boldsymbol{\alpha}_1} = \frac{\partial \mathcal{L}}{\partial \mathbf{Y}} \odot \mathrm{Attn}(\mathbf{0}) = \mathbf{0},\quad
\frac{\partial \mathcal{L}}{\partial \boldsymbol{\gamma}_1} = \mathbf{0}, \\
\mathbf{H}_1 = (\mathbf{1}+\boldsymbol{\gamma}_1) \odot \mathrm{LN}(\mathbf{X})\Big|_{\mathbf{0}}
&\implies \mathbf{H}_1 = \mathrm{LN}(\mathbf{X}) \neq \mathbf{0},\quad
\frac{\partial \mathcal{L}}{\partial \boldsymbol{\alpha}_1} = \frac{\partial \mathcal{L}}{\partial \mathbf{Y}} \odot \mathrm{Attn}\bigl(\mathrm{LN}(\mathbf{X})\bigr) \neq \mathbf{0}
\end{aligned} \tag{36-3}
$$

Here, $\partial\mathcal{L}/\partial\mathbf{Y}$ denotes the upstream loss gradient at the residual exit and $\mathrm{Attn}(\cdot)$ represents an unbiased attention operator. With bare $\boldsymbol{\gamma}_1$, the attention input collapses to zero, killing $\partial\mathcal{L}/\partial\boldsymbol{\alpha}_1$, while the zero valve $\boldsymbol{\alpha}_1 = \mathbf{0}$ kills $\partial\mathcal{L}/\partial\boldsymbol{\gamma}_1$. Both branches stay frozen forever. Adding $\mathbf{1}$ lets $\mathrm{LN}(\mathbf{X})$ pass through attention at step 0, creating a nonzero gradient that opens $\boldsymbol{\alpha}_1$ and wakes up $\boldsymbol{\gamma}_1$ on the next step.

Verify this by hand on a single frame $\mathbf{x}=[1, 3]^\top$ with $\boldsymbol{\gamma}_1=[0.5, -0.5]^\top$ and $\boldsymbol{\beta}_1=[2, -1]^\top$. Affine-free $\mathrm{LN}(\mathbf{x})$ produces `[-1, 1]`, scaling by `1 + γ = [1.5, 0.5]` yields `[-1.5, 0.5]`, and adding $\boldsymbol{\beta}_1$ lands at **`[0.5, -0.5]`**. Running repository check `E08-01` confirms a zero-init identity error of `0.0`, Jacobian deviation from the identity matrix of `1.40e-10`, and active conditioned output change norm of `1.7913`.

![Figure 36-2 (Fig. 113): Strict left-to-right data flow of an audio flow-matching DiT with explicit AdaLN-Zero modulation wires plus out-of-block Dual-CFG and REPA](../figures_en/fig113_concept_adaln_zero_dit.png)

*Figure 36-2 (Fig. 113) separates in-block and out-of-block roles cleanly. The left column fuses flow time, duration, and conditioning into a shared modulation bus; the middle block preserves step-0 identity via `AdaLN-Zero`; the right column splits inference-time Dual-CFG from training-only early-mid REPA heads, which are pruned before deployment for zero serving overhead.*

<a name="sec-36-1-2"></a>

### 36.1.2 Singularity-Free v-Prediction, OT-CFM Straight Paths, and Dual-CFG Limits

Across this book, continuous flow time runs over $\tau \in [0, 1]$, from Gaussian noise $\mathbf{z}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ at $\tau=0$ to the clean latent $\mathbf{z}_1 = \mathcal{E}(\mathbf{x})$ at $\tau=1$. Classical noise prediction ($\epsilon$-prediction) reconstructs clean latents via $\hat{\mathbf{z}}_1 = (\mathbf{z}_\tau - \sigma_\tau\hat{\boldsymbol{\epsilon}})/\alpha_\tau$, amplifying prediction errors by $\sigma_\tau/\alpha_\tau$. Near pure noise (such as $\tau = 0.05$, SNR `-22.08 dB`, where $\alpha_\tau \approx 0.0785$ and $\sigma_\tau \approx 0.9969$), dividing by $\alpha_\tau$ blows up small errors by **`12.71×`** and triggers a numerical singularity as $\tau \to 0^+$.

**`v`-prediction** adopts a unit-circle cosine schedule $\alpha_\tau = \sin(\tfrac{\pi}{2}\tau)$ and $\sigma_\tau = \cos(\tfrac{\pi}{2}\tau)$ satisfying $\alpha_\tau^2 + \sigma_\tau^2 = 1$, replacing the target with an orthogonal tangential velocity that eliminates division during inversion:

$$
\begin{aligned}
\mathbf{z}_\tau &= \alpha_\tau \mathbf{z}_1 + \sigma_\tau \mathbf{z}_0, \qquad
\mathbf{v}_\tau = \alpha_\tau \mathbf{z}_0 - \sigma_\tau \mathbf{z}_1, \\
\mathbf{z}_1 &= \alpha_\tau \mathbf{z}_\tau - \sigma_\tau \mathbf{v}_\tau, \qquad
\mathbf{z}_0 = \sigma_\tau \mathbf{z}_\tau + \alpha_\tau \mathbf{v}_\tau
\end{aligned} \tag{36-4}
$$

Here, $\mathbf{z}_\tau$ denotes the noisy latent state, $\mathbf{v}_\tau$ represents the unit-circle orthogonal velocity target, and $\alpha_\tau = \sin(\tfrac{\pi}{2}\tau)$ and $\sigma_\tau = \cos(\tfrac{\pi}{2}\tau)$ denote the cosine schedule coefficients.

Substituting the forward definitions into the inverse formula gives $\alpha_\tau\mathbf{z}_\tau - \sigma_\tau\mathbf{v}_\tau = (\alpha_\tau^2+\sigma_\tau^2)\mathbf{z}_1 + (\alpha_\tau\sigma_\tau - \sigma_\tau\alpha_\tau)\mathbf{z}_0 \equiv \mathbf{z}_1$. Because division disappears completely, any prediction error in $\mathbf{v}_\tau$ is multiplied only by the bounded factor $\sigma_\tau \le 1$, remaining smooth all the way to $\tau \to 0^+$.

Check this numerically using the Pythagorean pair $(\alpha_\tau, \sigma_\tau) = (0.6, 0.8)$ with clean signal $z_1 = 10$ and noise $z_0 = 5$. The noisy state is $z_\tau = 0.6 \times 10 + 0.8 \times 5 = 10$, and the velocity target is $v_\tau = 0.6 \times 5 - 0.8 \times 10 = -5$. Plugging both into the inverse formula recovers $0.6 \times 10 - 0.8 \times (-5) = 6 + 4 = 10 = z_1$. The table below combines exact schedule values with repository check `E08-02`:

| Flow Time $\tau$ | Instantaneous SNR (`dB`) | $\alpha_\tau / \sigma_\tau$ | $\epsilon$-Prediction Error Gain ($\sigma_\tau/\alpha_\tau$) | `v`-Prediction Error Gain ($\sigma_\tau$) |
|---:|---:|---|---:|---:|
| `0.01` | `-36.08` | `0.0157 / 0.9999` | **`63.66×` (near singularity)** | **`0.9999×`** |
| `0.05` | `-22.08` | `0.0785 / 0.9969` | **`12.71×` (measured `E08-02`)** | **`0.9969×`** |
| `0.50` | `0.00` | `0.7071 / 0.7071` | `1.00×` | `0.7071×` |
| `0.95` | `+22.08` | `0.9969 / 0.0785` | `0.08×` | `0.0785×` |

At $\tau = 0.05$, `v`-prediction is **`12.75×`** more robust to velocity errors than $\epsilon$-prediction, while exact inversion achieves machine precision ($< 10^{-12}$).

Although `v`-prediction removes the high-noise singularity, its circular trajectory still carries nonzero second-order curvature. Comparing it directly against the **OT-CFM straight trajectory** from Chapter 35 makes the remaining integration tax explicit:

$$
\ddot{\mathbf{z}}_\tau = -\left(\frac{\pi}{2}\right)^2 \mathbf{z}_\tau \neq \mathbf{0}, \qquad
\mathbf{z}_\tau^{\mathrm{OT}} = (1-\tau)\mathbf{z}_0 + \tau \mathbf{z}_1, \qquad
\ddot{\mathbf{z}}_\tau^{\mathrm{OT}} \equiv \mathbf{0} \tag{36-5}
$$

Here, $\ddot{\mathbf{z}}_\tau$ denotes the second-order acceleration along the circular path and $\mathbf{z}_\tau^{\mathrm{OT}}$ represents the straight linear interpolation path. Full marginal velocity proofs and Heun solvers live in Chapter 35 (kernel [`g39_otcfm_bimodal_euler_heun.py`](../codes/kernels/g39_otcfm_bimodal_euler_heun.py)). On broadband SFX (`E08-03`), 4-step Euler along the curved arc incurs a **`0.2895`** endpoint error (needing 16-step Midpoint to drop to `0.0014`), whereas the ideal straight path hits zero error in one step. Real conditioned networks still need `10–25` steps unless compressed to `1–4` steps via distillation ([Chapter 22](22_streaming-serving-quant-rollback.md)), which is why modern SFX and music systems standardize on continuous VAE + OT-CFM.

When two heterogeneous conditions $(\mathbf{c}_1, \mathbf{c}_2)$ drive synthesis together—such as video $\mathbf{c}_v$ and text $\mathbf{c}_t$—**Dual-CFG** applies a two-stage Bayesian chain decomposition outside the DiT block:

$$
\tilde{\mathbf{v}}_\theta(\mathbf{z}_\tau, \tau) = \mathbf{v}_\theta(\varnothing, \varnothing) + w_1\Bigl(\mathbf{v}_\theta(\mathbf{c}_1, \varnothing) - \mathbf{v}_\theta(\varnothing, \varnothing)\Bigr) + w_2\Bigl(\mathbf{v}_\theta(\mathbf{c}_1, \mathbf{c}_2) - \mathbf{v}_\theta(\mathbf{c}_1, \varnothing)\Bigr) \tag{36-6}
$$

Here, $\mathbf{v}_\theta(\varnothing, \varnothing)$ denotes the unconditional velocity and $w_1, w_2 \ge 0$ represent primary and secondary guidance scales. Setting $w_1 = w_2 = w_{\mathrm{cfg}}$ recovers standard single-scalar CFG exactly. Because the chain rule is non-commutative, **the stricter temporal anchor must occupy slot** $\mathbf{c}_1$. Dual-CFG costs three forward passes per step (`1.5×` standard CFG), and pushing both scales too high ejects latents outside the VAE manifold radius. In `E08-05` ($w_1 = 3$, radius `3.5`), $w_2 = 1$ stays clipping-free, $w_2 = 6$ oversaturates (`clip_dist = 2.808`), and $w_2 = 10$ spikes clipping distortion to `6.379`.

![Figure 36-3 (Fig. 40): Dual-CFG two-condition guidance Pareto contour map and matched three-step velocity vector decomposition](../figures_en/fig40_ch08_dual_cfg_pareto.png)

*Figure 36-3 (Fig. 40) maps the tuning danger zone. Single-scalar CFG along $w_v = w_t$ stalls at `(3.6, 3.6)`, while decoupling the two axes moves the optimum star to `(4.4, 2.7)`, sharpening visual timing without clipping high-frequency timbre. Keep $w_1 + w_2 \le 9$ in production (and $w_{\mathrm{cfg}} \le 7$ for single CFG).*

<a name="sec-36-1-3"></a>

### 36.1.3 Timing Conditioning, Masked ODE Inpainting, and REPA Semantic Guidance

Two 10-second clips can demand completely different envelopes: a standalone thunderclap needs a clean onset and decay, whereas the opening 10 seconds of a 240-second symphony should build gradually. Stable Audio (`arXiv:2402.04825`) disambiguates global placement by injecting explicit `seconds_start` and `seconds_total` embeddings. In `E08-04`, comparing `(0 s, 240 s)` for an intro against `(230 s, 240 s)` for an outro yields an embedding cosine similarity of only `0.30`, preventing segmented long-form generation from fading out prematurely at every chunk boundary.

For local DAW repair under a binary mask $\mathbf{m}_{\mathrm{bin}} \in \{0, 1\}^T$ (`1` to regenerate, `0` to preserve clean $\mathbf{z}_{\mathrm{known}}$), pasting crisp known frames directly beside heavily noised frames produces audible clicks at the seams. **Matched-noise masked ODE clamping** shrouds the preserved region in the exact same noise level at every flow time $\tau$, letting both sides clear together seamlessly at $\tau = 1$:

$$
\mathbf{z}_\tau^{\mathrm{clamp}} = \mathbf{m}_{\mathrm{bin}} \odot \mathbf{z}_\tau + (\mathbf{1} - \mathbf{m}_{\mathrm{bin}}) \odot \Bigl((1 - \tau)\mathbf{z}_0 + \tau \mathbf{z}_{\mathrm{known}}\Bigr) \tag{36-7}
$$

Here, $\mathbf{m}_{\mathrm{bin}}$ denotes the binary inpainting mask, $\mathbf{z}_\tau$ represents the evolving noisy latent, $\mathbf{z}_0$ denotes initial noise, and $\mathbf{z}_{\mathrm{known}}$ represents the preserved clean latent.

At $\tau = 1$, the factor $(1 - \tau)$ vanishes identically, restoring the preserved audio to $\mathbf{z}_{\mathrm{known}}$ at machine precision while global self-attention feeds surrounding harmony, room reverb, and noise floor into the repaired region (`E08-06`). When repairing phrases next to long reverb tails, widen the mask edges by `0.25–0.50 s` so wet decay transitions naturally without dry-wet seams.

Learning low-level denoising and high-level audio semantics simultaneously from random weights converges slowly. **Representation Alignment (`REPA`, Yu et al., `arXiv:2410.06940`)** attaches a lightweight projection head $h_\phi$ during training to align an early-to-mid DiT hidden layer $\mathbf{h}_t^{(l)}$ with a frozen self-supervised audio teacher $\mathbf{y}_t^*$ (such as MERT or ATST-Frame), then discards $h_\phi$ before deployment:

$$
\mathcal{L}_{\mathrm{REPA}} = -\frac{1}{T}\sum_{t=1}^{T} \frac{\big\langle h_\phi(\mathbf{h}_t^{(l)}),\; \mathbf{y}_t^* \big\rangle}{\big\|h_\phi(\mathbf{h}_t^{(l)})\big\|_2\,\big\|\mathbf{y}_t^*\big\|_2}, \qquad
\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{CFM}} + \lambda_{\mathrm{REPA}}\,\mathcal{L}_{\mathrm{REPA}} \tag{36-8}
$$

Here, $\mathcal{L}_{\mathrm{CFM}}$ denotes the main flow-matching loss, $\lambda_{\mathrm{REPA}} > 0$ represents the alignment weight, and $\mathbf{y}_t^*$ denotes the frozen self-supervised teacher feature. Writing $\mathbf{p}_t = h_\phi(\mathbf{h}_t^{(l)})$ and unit teacher $\hat{\mathbf{y}}_t^* = \mathbf{y}_t^*/\|\mathbf{y}_t^*\|_2$, the per-frame gradient reveals exact spherical orthogonality:

$$
\nabla_{\mathbf{p}_t}\mathcal{L}_{\mathrm{REPA}}^{(t)} = -\frac{1}{\|\mathbf{p}_t\|_2}\left(\mathbf{I} - \frac{\mathbf{p}_t \mathbf{p}_t^\top}{\|\mathbf{p}_t\|_2^2}\right)\hat{\mathbf{y}}_t^* \implies \big\langle \nabla_{\mathbf{p}_t}\mathcal{L}_{\mathrm{REPA}}^{(t)},\; \mathbf{p}_t \big\rangle \equiv 0 \tag{36-9}
$$

Here, $\mathbf{I} - \mathbf{p}_t\mathbf{p}_t^\top/\|\mathbf{p}_t\|_2^2$ denotes the tangent-plane projector orthogonal to $\mathbf{p}_t$. Because the gradient has zero radial component, `REPA` steers semantic direction without distorting feature norms. For student `(0, 1)` and teacher `(0.71, 0.71)`, the gradient `(-0.71, 0)` has zero dot product with the student (`E08-07` confirms finite-difference error `1.14e-11`, lifting cosine similarity from `0.042` to `0.5843` in 60 steps). Always attach `REPA` near `1/3` depth—never at the final layer, where teacher invariance blurs fine high-frequency transients.

![Figure 36-4 (Fig. 41): 2D vector-field comparison of OT-CFM straight paths versus curved diffusion truncation drift and REPA intermediate representation alignment acceleration](../figures_en/fig41_ch08_otcfm_vs_curved_dit.png)

*Figure 36-4 (Fig. 41) pairs the two acceleration levers: OT-CFM cuts inference steps (landing on target in 4 straight steps), while `REPA` cuts training steps via early-mid semantic alignment.*

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab03_flow_matching_ode.html?embed=1&amp;lang=en" data-sim-title="Lab 3 Interactive Workbench: OT-CFM Straight ODE Trajectories, Curved Paths, and High-CFG Overshoot">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Lab 3 Interactive Workbench: OT-CFM Straight ODE Trajectories, Curved Paths, and High-CFG Overshoot
      <span class="sim-embed-sub">Drag step-count and guidance sliders to compare straight flows, curved VP drift, and high-CFG metallic clipping counterexamples</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab03_flow_matching_ode.html?lang=en" target="_blank" rel="noopener">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

Open [Lab 3 Interactive Workbench](../assets/readme/lab/lab03_flow_matching_ode.html?lang=en) above to test two counterexamples firsthand: compare 4-step Euler overshoot on a curved VP path against straight OT-CFM convergence, then push CFG above `7.0` to hear high-frequency metallic clipping.

<a name="sec-36-1-4"></a>

### 36.1.4 Convergence of Broadband SFX and Full-Song Architecture Families

Open-source SFX and music generation has converged from discrete RVQ autoregression and 2D Mel U-Nets toward continuous stereo VAEs, 1D flow-matching DiTs, and hierarchical planning hybrids:

| Representative Model | Core Representation and Backbone | Key Strengths and Engineering Boundaries |
|---|---|---|
| **AudioLDM 2** (`arXiv:2308.05734`) | Mel 2D U-Net + unified AudioMAE acoustic conditioning | Landmark latent-diffusion SFX baseline; 2D frequency-shift assumption softens crisp transients |
| **Stable Audio Open / 2.5** (`arXiv:2407.14358` / `2505.08175`) | `44.1 kHz` stereo `21.5 Hz` VAE + 1D DiT (Small is `341M`) | Benchmark for `v`-prediction and timing conditioning; Small runs `<8 s` on edge Arm CPU |
| **TangoFlux** (`arXiv:2412.21037`) | Continuous VAE + OT-CFM 1D DiT + CLAP preference ranking | Fast few-step synthesis with strong multi-event alignment; audit VAE and data licenses before commercial use |
| **ThinkSound / MiDashengLM-Gen** (`arXiv:2506.21448` / `2608.11804`) | MLLM chain-of-thought acoustic script / backbone-driven per-token CFM | Reduces missed events beyond `3` overlaps; MiDashengLM-Gen unifies understanding and generation under Apache-2.0 |
| **MusicGen** (`arXiv:2306.05284`) | `32 kHz` EnCodec `50 Hz × 4` delay-pattern AR + chroma conditioning | Strong melodic controllability, but 4 minutes requires `48,000` steps and open-loop tempo drifts |
| **DiffRhythm 2 / ACE-Step 1.5** (`arXiv:2510.22950` / `2602.00744`) | `5 Hz` non-AR DiT / `5 Hz` planning LM + `12.5 Hz` chunked DiT | Targets 4-minute full vocal+accompaniment songs, balancing global form with local DAW inpainting |

![Figure 36-5 (8-ARCH-1): Four-route architectural comparison for full-song music and SFX generation across MusicGen, Stable Audio Open, DiffRhythm, and ACE-Step 1.5](../figures_en/svg/svg_arch_ch08_music_acestep_diffrhythm_musicgen.svg)

*Figure 36-5 (8-ARCH-1) aligns all four families on a shared `4-minute (240 s)` ruler, contrasting step compression from `48,000` discrete autoregressive steps down to `1,200` ultra-compressed steps and two-tier plan-plus-render hybrids.*

Walking through the four routes in Figure 36-5 clarifies their operating envelopes:

- **MusicGen**: Conditions `50 Hz × 4` delay-pattern 4-RVQ autoregression on T5 text and chroma melody, decoding through `32 kHz` EnCodec. A 4-minute track takes **`48,000` steps**, and without global beat anchors cumulative drift reaches `276 ms` by bar 96, making it best suited for short melodic continuations.
- **Stable Audio Open / 2.5**: Gates a `21.5 Hz` stereo 1D DiT (`5,160` steps, `9.3×` compression) with `seconds_start` and `seconds_total` embeddings over a `44.1 kHz` continuous VAE. It excels at broadband SFX and scoring, though scenes with more than `3` tightly overlapping events still benefit from explicit timestamp scripts.
- **DiffRhythm 2**: Feeds timestamped lyrics and style prompts into a **`5 Hz`** full-song non-autoregressive DiT (`1,200` steps, `40×` compression) for rapid end-to-end vocal+backing synthesis. The trade-off is onset frame collision on dense fast-tempo passages.
- **ACE-Step 1.5**: Splits synthesis into a `5 Hz` planning LM (setting BPM, key, and verse-chorus outline), a `12.5 Hz` chunked linear DiT (OT-CFM rendering with measured tempo drift `<= 12.3 ms`), and a `48 kHz` stereo VAE with `-14 LUFS` mastering, combining long-form control, DAW inpainting, and clean MIT licensing.

Watch out for one persistent community misconception: `Meta AudioBox` (`arXiv:2312.15821`) open-sourced only its reference-free aesthetic judge **Audiobox-Aesthetics** (`arXiv:2502.05139`), not its closed generative weights. Moreover, single-prompt SFX DiTs still drop or reorder events when more than `3` distinct sounds overlap tightly, requiring explicit timestamped or chain-of-thought scripts.

---

<a name="sec-36-2"></a>

## 36.2 Long-Form Song Structure, Tempo Drift Variance Decomposition, and Release Mastering

Extending synthesis to four-minute full songs shifts the engineering bottleneck from local texture to long-horizon coherence: holding musical key across hundreds of seconds, echoing verse-chorus-bridge structure, preserving lyric intelligibility, and locking vocals onto the drum grid. Music understanding and theory QA live in Volume 1 Chapter 4 and Volume 2 Chapters 10 and 15; here we focus on long-form control and release-ready mastering.

<a name="sec-36-2-1"></a>

### 36.2.1 Four-Minute Frame Budgets, Tempo Drift Variance, and Fast-Tempo Onset Collisions

Asking an open-loop autoregressive model to improvise a four-minute song is like asking a drummer to play 100 bars blindfolded without a metronome. Model bar $k$'s timing error as an i.i.d. random variable $\delta_k$ with constant tempo bias $\mu_{\mathrm{bias}}$ and random jitter variance $\sigma_{\mathrm{jit}}^2$. Across $b$ bars, cumulative drift $E_b = \sum_{k=1}^{b}\delta_k$ has mean $b\mu_{\mathrm{bias}}$ and variance $b\sigma_{\mathrm{jit}}^2$. Applying $\mathbb{E}[E_b^2] = (\mathbb{E}[E_b])^2 + \mathrm{Var}(E_b)$ alongside the sequence budget yields:

$$
L_{\mathrm{seq}} = D \cdot f_r \cdot Q_{\mathrm{eff}}, \qquad
\mathbb{E}\!\left[E_b^2\right] = b^2\,\mu_{\mathrm{bias}}^2 + b\,\sigma_{\mathrm{jit}}^2 \tag{36-10}
$$

Here, $L_{\mathrm{seq}}$ denotes total sequence steps, $D$ represents song duration (`s`), $f_r$ denotes latent frame rate (`Hz`), $Q_{\mathrm{eff}}$ represents effective codebook count, $b$ denotes bar index, and $\mu_{\mathrm{bias}}$ and $\sigma_{\mathrm{jit}}$ represent constant per-bar tempo bias and random jitter standard deviation (`ms`).

Notice the scaling asymmetry in the second equation: **systematic tempo bias grows quadratically** as $b^2$, while **random jitter grows only linearly** as $b$. As a sanity check, setting $\mu_{\mathrm{bias}} = 0$ collapses back to standard random-walk scaling $\sqrt{b}\,\sigma_{\mathrm{jit}}$. Plug in a `120 BPM` pop song (`500 ms` per beat, `2.0 s` per bar) with $\mu_{\mathrm{bias}} = 2.5\ \mathrm{ms}$ and $\sigma_{\mathrm{jit}} = 14\ \mathrm{ms}$. By bar `96`, bias alone accumulates `96 × 2.5 = 240 ms` (squared `57,600`), random variance adds `96 × 196 = 18,816`, and theoretical RMS drift hits $\sqrt{76{,}416} \approx \mathbf{276.4\ \mathrm{ms}}$—more than half a beat off the grid. Repository simulation `E08-08` confirms the hierarchy: unanchored open-loop drifts `262.61 ms`, 8-bar periodic anchors cut drift to `24.78 ms`, and a global-grid hybrid LM+DiT locks drift to **`12.33 ms`** (over `21×` tighter).

The table below compares step budgets across four acoustic representations for a **`4-minute (240 s)`** song (`E08-08`):

| Acoustic Representation Tier | Latent Frame Rate $f_r$ | Effective Codebooks $Q_{\mathrm{eff}}$ | 4-Minute Total Steps $L_{\mathrm{seq}}$ | Compression vs. Baseline |
|---|---:|---:|---:|---:|
| **Multi-codebook discrete stream** (MusicGen / EnCodec) | `50 Hz` | `4` | `48,000` | `1×` (baseline) |
| **Stereo continuous VAE** (Stable Audio 2) | `21.5 Hz` | `1` | `5,160` | `9.3×` |
| **Low-rate structural grid** (ACE-Step / HeartCodec) | `12.5 Hz` | `1` | `3,000` | `16×` |
| **Ultra-compressed music VAE** (DiffRhythm 2) | **`5 Hz`** | `1` | **`1,200`** | **`40×`** |

Aggressive frame compression carries a hard temporal ceiling. In `E08-09`, eight consecutive 32nd notes at `160 BPM` sit just `46.875 ms` apart. Quantized onto a `12.5 Hz` (`80 ms/frame`) grid, those eight onsets collapse into frame slots **`[0, 0, 1, 1, 2, 2, 3, 4]`**—occupying only `5` distinct slots for a **`37.5%` onset collision rate**. Flagship music systems therefore pair symbolic or macro-structural planning with continuous flow-matching rendering.

**Hear a zero-drift beat anchor first (Audio Pack v2 real reference; lower your volume before listening)**: Play [`music_120bpm_beat_real.wav`](../assets/audio/v2/scenes/music_120bpm_beat_real.wav), built from a real CC0 clay hand drum phase-locked to `120 BPM` (`500 ms` beat grid, 8 beats over `4.0 s`). Internalize that locked pulse: a `276 ms` open-loop drift at bar 96 lands every drum hit squarely between beats.

![Figure 36-6 (Fig. 42): Four-minute tonal and rhythmic coherence trajectories alongside the self-similarity matrix of structured chorus recurrence (mechanistic simulation)](../figures_en/fig42_ch08_music_longform_drift.png)

*Figure 36-6 (Fig. 42) contrasts open-loop decay down to `0.08` against global-grid planning holding `0.86–0.94` (left). On the right, shared chorus prototypes produce clear off-diagonal dark-blue blocks at `(C1, C2)` in the self-similarity matrix.*

<a name="sec-36-2-2"></a>

### 36.2.2 Hybrid LM-DiT Architectures and the Three-Stage Release Mastering Pipeline

Using the MIT-licensed **ACE-Step 1.5 / 1.5 XL** (`arXiv:2602.00744`, `<2 s/song`) as a concrete blueprint, modern vocal-plus-accompaniment generation has converged on a four-stage pipeline:

```text
[Lyrics + Style / Instrumentation Prompt]
  -> Step 1: Planning LM emits BPM, musical key, section outline, and 5 Hz structural tokens
  -> Step 2: Combine style prompts and aligned lyrics into a full-song global timing grid
  -> Step 3: Chunked 1D DiT runs OT-CFM over a 12.5 Hz latent grid (supports Eq. 36-7 inpainting)
  -> Step 4: 48 kHz stereo VAE decodes waveforms, followed by three-stage release mastering
```

Three open-source full-song paradigms trade planning depth, compression ratio, and license cleanliness as follows:

| Open-Source Paradigm | Representative Model | Planning and Rendering Split | Engineering Trade-Offs and Licensing |
|---|---|---|---|
| **Planning LM + Chunked DiT** | **ACE-Step 1.5 / 1.5 XL** (`arXiv:2602.00744`) | `5 Hz` planning LM + `12.5 Hz` chunked OT-CFM DiT | **Full MIT open source**, `<2 s/song`, native DAW local inpainting |
| **AR-NAR + Symbolic Score** | **YuE2** (`arXiv:2609.33757`) | Explicit symbolic score driving MoE synthesis | Strong fast-tempo rhythm and lyric diction; non-commercial research license |
| **Ultra-Compressed Latent DiT** | **DiffRhythm 2** (`arXiv:2510.22950`) | `5 Hz` 48 kHz VAE + non-autoregressive DiT | Only `1,200` steps with no manual alignment; fast-note collisions and non-commercial default style encoder |

Commercial full-song engines and live pricing reside in the [Ecosystem Dashboard Pricing Tab](../site_en/ecosystem.html#tab-pricing) and [HB-06 §2.1](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-2-1) rather than inside core prose. Even when a neural model outputs clean stereo waveforms, streaming platforms require **three release-grade mastering stages**:

1. **Stem balance and `200–500 Hz` masking cleanup**: Audit vocals, drums, bass, and harmony separately, applying gentle dynamic EQ cuts in the crowded `200–500 Hz` lower-mid band so backing instruments do not mask vocal intelligibility. Fix local mispronunciations or off-pitch phrases using masked ODE inpainting from Equation `(36-7)` rather than rerolling the whole track.
2. **Loudness normalization (`-14 LUFS`) and true-peak limiting (`-1.0 dBTP`)**: Normalize integrated loudness under ITU-R BS.1770-4 (see [Chapter 31 §31.2.1](31_eval-principles-anti-shortcuts.md#sec-31-2-1)) to the streaming reference **`-14 LUFS`**. Follow with a `4×` oversampled true-peak limiter capped at **`-1.0 dBTP`** so inter-sample reconstruction peaks under lossy AAC or Opus encoding never clip digitally. Remember one hard physical boundary: a post-hoc limiter cannot rescue drum transients already flattened by high-CFG overshoot during diffusion.
3. **Sub-bass mono summing (`<120 Hz` Mono Bass)**: Transform stereo $(L, R)$ into orthogonal Mid/Side channels $(M, S)$, zero out side energy below `120 Hz`, and invert back to release stereo:

$$
\begin{bmatrix} M(f) \\ S(f) \end{bmatrix} = \frac{1}{\sqrt{2}}\begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}\begin{bmatrix} L(f) \\ R(f) \end{bmatrix}, \qquad
\tilde{S}(f) = \begin{cases} 0, & |f| < 120\ \mathrm{Hz}, \\ S(f), & |f| \ge 120\ \mathrm{Hz}, \end{cases} \qquad
\begin{bmatrix} \tilde{L}(f) \\ \tilde{R}(f) \end{bmatrix} = \frac{1}{\sqrt{2}}\begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}\begin{bmatrix} M(f) \\ \tilde{S}(f) \end{bmatrix} \tag{36-11}
$$

Here, $L(f)$ and $R(f)$ denote the original stereo spectra, $M(f)$ and $S(f)$ represent Mid and Side spectra, and $\tilde{L}(f)$ and $\tilde{R}(f)$ denote the bass-centered release spectra. A quick check shows why this matters: an out-of-phase `60 Hz` kick ($L = +1, R = -1$) sounds wide on headphones yet cancels completely to $(L+R)/2 = 0$ on a single-speaker phone or PA system. Clearing `<120 Hz` side energy locks sub-bass strictly in phase while keeping stereo width intact above `120 Hz`.

| Release Mastering Stage | Target Parameter Gate | Production Failure Prevented | Irreversible Upstream Limit |
|---|---|---|---|
| **1. Stems and local inpainting** | `200–500 Hz` masking trim + Eq. `(36-7)` repair | Muddy vocals, local lyric glitches, or off-key bars | Cannot repair global tonal key drift |
| **2. Loudness and true peak** | Integrated **`-14 LUFS`**, true peak **`<= -1.0 dBTP`** | Platform volume penalty or codec inter-sample clipping | Cannot restore transients clipped by high CFG |
| **3. Sub-bass mono summing** | Zero side energy $\tilde{S}(f) = 0$ below `120 Hz` | Kick-drum phase cancellation on mono phones or PA | Setting cutoff too high (`>250 Hz`) narrows vocal width |

---

<a name="sec-36-3"></a>

## 36.3 Audiovisual Synchronization and Synchronized Video-to-Audio Foley

Adding silent video imposes a physical constraint far stricter than semantic alignment: **millisecond cross-modal phase locking**.

<a name="sec-36-3-1"></a>

### 36.3.1 Physical Causal Delay, Asymmetric Sync Windows, and Sub-Frame Cross-Correlation

When a hammer strikes an anvil ten meters away, reflected light reaches our eyes instantaneously while sound traveling at `343 m/s` arrives `29.2 ms` later. Human perception therefore tolerates slightly lagging audio comfortably, yet flags audio arriving before visible impact as an obvious causal violation. The **ITU-R BT.1359** tolerance window is intrinsically **asymmetric**. Defining audio lead as $\Delta_{\mathrm{AV}} = t_{\mathrm{video}} - t_{\mathrm{audio}}$ (**negative = audio lags, positive = audio leads**):

$$
-125\ \mathrm{ms} \;\le\; \Delta_{\mathrm{AV}} = t_{\mathrm{video}} - t_{\mathrm{audio}} \;\le\; +45\ \mathrm{ms} \tag{36-12}
$$

Here, $\Delta_{\mathrm{AV}}$ denotes the signed audiovisual offset and $t_{\mathrm{video}}, t_{\mathrm{audio}}$ represent the visual and acoustic onset timestamps of the same physical event. Close-up speech uses the tighter **EBU R37** window **`[-60, +40] ms`**, while distant ambient scenes relax to `[-185, +90] ms`. Consider a `25 Hz` (`40 ms/frame`) sequence: visual impact at frame 1 (`40 ms`) paired with Foley at frame 3 (`120 ms`) gives $\Delta_{\mathrm{AV}} = -80\ \mathrm{ms}$ (safe), whereas audio leading by `+80 ms > +45 ms` fails immediately. **Always report signed offsets rather than unsigned `|DeSync|`.**

To measure offsets automatically, resample the visual motion envelope $\tilde{v}[\ell]$ and audio onset envelope $\tilde{a}[\ell]$ onto a shared fine grid $f_r$ (such as `100 Hz`), subtract means, find the integer correlation peak $k^*$, and apply three-point parabolic interpolation for sub-frame refinement $\delta^*$:

$$
R[k] = \frac{\sum_{\ell} \tilde{v}[\ell]\,\tilde{a}[\ell + k]}{\|\tilde{\mathbf{v}}\|_2\,\|\tilde{\mathbf{a}}\|_2}, \qquad
\delta^* = \frac{R[k^* - 1] - R[k^* + 1]}{2\bigl(R[k^* - 1] - 2R[k^*] + R[k^* + 1]\bigr)}, \qquad
\hat{\Delta}_{\mathrm{AV}} = -\frac{k^* + \delta^*}{f_r} \times 1000\ \mathrm{ms} \tag{36-13}
$$

Here, $R[k]$ denotes normalized cross-correlation at lag $k$, $k^*$ represents the integer peak index, $\delta^*$ denotes the parabolic sub-frame correction, and $\hat{\Delta}_{\mathrm{AV}}$ represents the signed millisecond offset estimate. Plugging in `100 Hz` neighbors `0.80`, peak `0.95`, and `0.86` yields numerator `-0.06`, denominator `-0.48`, and $\delta^* = +0.125$ frames (sharpening resolution from `10 ms` to `1.25 ms`). Check `E08-10` achieves a worst-case error of **`0.0112 ms`** across six test offsets. For periodic drumbeats, restrict the search half-window below half a beat to avoid cycle-slip errors; for smooth rain or wind without sharp transients, switch to **Synchformer** (`arXiv:2401.16423`).

<a name="sec-36-3-2"></a>

### 36.3.2 Scaled-RoPE Dual-Clock Phase Locking and Streaming Audio Sink

Inside a multimodal Transformer, how do two streams running at different rates stay locked? Suppose a **video clock ticks `24` times per second while an audio clock ticks `25` times per second**. Sharing a raw RoPE angular frequency $\theta$ advances video to `48θ` and audio to `50θ` after just `2.0 s`, breaking cross-modal attention within seconds. **`Scaled-RoPE`** scales the faster audio stream's per-step rotation by the frame-rate ratio $r_v / r_a$ (`24/25 = 0.96`), canceling $r_a$ exactly so cross-modal dot products depend only on true physical time difference $t_a - t_v$:

$$
\theta_j^{(\mathrm{aud})} = \theta_j^{(\mathrm{vid})} \cdot \frac{r_v}{r_a}
\implies
\left\langle \mathbf{R}\!\left(\theta^{(\mathrm{vid})}\,r_v t_v\right)\mathbf{q}_{v,t_v},\; \mathbf{R}\!\left(\theta^{(\mathrm{aud})}\,r_a t_a\right)\mathbf{k}_{a,t_a} \right\rangle
= \mathbf{q}_{v,t_v}^\top\,\mathbf{R}\!\left(\theta^{(\mathrm{vid})}\,r_v (t_a - t_v)\right)\mathbf{k}_{a,t_a} \tag{36-14}
$$

Here, $\theta_j^{(\mathrm{vid})}$ and $\theta_j^{(\mathrm{aud})}$ denote the video and audio RoPE angular frequencies for dimension pair $j$, $r_v$ and $r_a$ represent latent frame rates, $\mathbf{R}(\cdot)$ denotes the 2D rotation matrix, and $\mathbf{q}_{v,t_v}, \mathbf{k}_{a,t_a}$ represent queries and keys at physical times $t_v$ and $t_a$. Checking `2.0 s`, scaled audio advances to `50 × 0.96θ = 48θ`, matching video exactly. In `E08-11`, unscaled RoPE drifts by `3.0705 rad` after `1.0 s`, whereas `Scaled-RoPE` holds phase error at machine precision ($< 10^{-12}\ \mathrm{rad}$) at both `1.0 s` and `3.5 s`.

Long streaming synthesis faces a second hazard: Softmax normalization forces silent frames to dump excess attention weight onto unrelated past tokens. **OmniForcing** (`arXiv:2603.11647`) prepends a zero-rotation, zero-value **Audio Sink** token to absorb idle probability mass. In `E08-11`, this sink absorbs **`74.08%`** of redundant attention mass and cuts crosstalk output norm from `2.0799` down to **`0.5390`**.

![Figure 36-7 (8-SVG-1): Cross-frame-rate audiovisual Scaled-RoPE phase locking and asymmetric ITU-R synchronization window](../figures_en/svg/svg_ch08_scaled_rope_av.svg)

*Figure 36-7 (8-SVG-1) stacks internal clock locking (`24 FPS` paired with `12.5 Hz` via a `1.92×` scale factor) above the external ITU-R and EBU R37 asymmetric tolerance windows (verify 3D clock grids interactively in [Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en)).*

![Figure 36-8 (Fig. 43): Asymmetric ITU-R BT.1359 and EBU R37 audiovisual sync windows and cross-modal onset correlation curve (mechanistic simulation)](../figures_en/fig43_ch08_av_sync_offset_curve.png)

*Figure 36-8 (Fig. 43) plots pass rates across the asymmetric sync windows alongside the cross-modal onset correlation peak.*

**Listen directly to `+120 ms` audiovisual desync (shared-gain WAV pairs; lower your volume first)**:

| Audition Audio File | Signed Offset Setting | What to Listen For |
|---|---|---|
| [`av_sync_0ms.wav`](../assets/audio/v2/scenes/av_sync_0ms.wav) (Audio Pack v2) | **`0 ms` zero offset** | Real CC0 clay hand drum locked tightly onto `0.40–2.90 s` (`500 ms` grid) |
| [`av_sync_plus120ms_desync.wav`](../assets/audio/v2/scenes/av_sync_plus120ms_desync.wav) (Audio Pack v2) | **`120 ms` audio lag** | Same drum shifted `120 ms` late, sitting right on the ITU-R `-125 ms` cliff |
| [`ch08_av_in_sync.wav`](../codes/chapters/ch08/audio/ch08_av_in_sync.wav) (tick + drum dual track) | **`-0.2 ms`** | `2.6 kHz` visual reference tick and hand drum fuse into four crisp single hits |
| [`ch08_av_desync_120ms.wav`](../codes/chapters/ch08/audio/ch08_av_desync_120ms.wav) (tick + drum dual track) | **`-120.3 ms`** | Drum trails the tick by `120 ms`, splitting immediately into a double "tick-boom" flam |

<a name="sec-36-3-3"></a>

### 36.3.3 V2A Foley Architectures and Physical Causal Constraints

| V2A Foley Representative | Visual Sync and Fusion Mechanism | Physical Causality and Engineering Boundaries |
|---|---|---|
| **MMAudio** (`arXiv:2412.15322`, 1.0B) | MM-DiT OT-CFM + `8 FPS` CLIP + `25 FPS` Synchformer + `Scaled-RoPE` | Open-source timing benchmark, `<2 s` on H100; MIT code but non-commercial default weights |
| **AudioX** (Multimodal Adaptive Fusion, MAF) | Unified Anything-to-Audio DiT fusing text, video, image, reference audio, and music | Supports cross-modal reference transfer; four-layer license contamination ([HB-06 L19](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3-3)) requires clean VAE and data retraining for commercial use |
| **ThinkSound** (`arXiv:2506.21448`, 1.3B) | MLLM chain-of-thought acoustic storyboard + interactive flow-matching DiT | Cuts dropped or swapped events in busy scenes; non-commercial research license |
| **HunyuanVideo-Foley** (`arXiv:2508.16930`) | `48 kHz` DAC-VAE + hybrid DiT + SigLIP-2 + ATST-Frame `REPA` | Crisp full-band high-frequency detail; verify regional and MAU license terms before deployment |
| **StemCue** (`arXiv:2612.17710`) | Frame-level active/silent stem control injected into V2A flow matching | Unlocks off-screen cues and precise multi-source start-stop editing |

Convincing cinematic Foley demands more than lining up the impact frame. Production acceptance should verify two **physical Foley constraints**:

1. **Material stiffness and attack slope**: Metal clangs and shattering ceramic spike into high frequencies within `<5 ms`, whereas heavy cloth rustling or footsteps in snow rise smoothly over `30–80 ms`. If attack slopes contradict visible material stiffness, clips sound pasted-on even at `0 ms` offset.
2. **Depth distance, air propagation, and direct-to-reverberant ratio (DRR)**: Outdoor impacts $d$ meters from the camera arrive naturally delayed by $d / 343\ \mathrm{s}$, while air absorption and early reflections lower high frequencies and DRR together. **MMAudio** decouples semantic scene identity (`8 FPS` CLIP) from millisecond contact timing (`25 FPS` Synchformer) inside a multimodal DiT, whereas **AudioX** maps video, text, images, and music references through shared MAF gates. Source-level walkthroughs live in [HB-02 §4.5](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md#sec-4-5).

---

<a name="sec-36-4"></a>

## 36.4 Native Joint Audiovisual Diffusion (JAVG) and Full Dissection of Meta SAM Audio 464d

<a name="sec-36-4-1"></a>

### 36.4.1 Native Joint Audiovisual Diffusion (JAVG): 54× Volume Imbalance and Architecture Comparison

Generating silent video first and dubbing audio afterward forces the video branch to draw lip closures and collisions "deaf," causing chronic lip-sync errors. **Native Joint Audiovisual Generation (JAVG)** denoises 3D video latent patches $\mathbf{z}^{(v)}$ and 1D audio latent frames $\mathbf{z}^{(a)}$ jointly inside one dual-tower DiT, locking cross-modal causality at every step.

Naive concatenation immediately hits a **`53.8×`** token-volume imbalance. A `2 s` clip at `24 FPS` compressed `8×` temporally with `448` spatial patches per latent frame contains `6 × 448 = 2,688` video tokens, while matching `25 Hz` audio holds just `50` frames. Under a naive global MSE loss, audio receives only `1.8%` of gradient energy and drowns under vision. JAVG therefore isolates dual-tower QKV projections and `AdaLN-Zero` modulations, decouples flow times $(\tau_v, \tau_a)$, locks physical clocks via Equation `(36-14)`, and normalizes per-modality losses with audio weight $\lambda_a$:

$$
\mathcal{L}_{\mathrm{JAVG}}(\theta) = \mathbb{E}_{\tau_v,\tau_a,\mathbf{z}_0,\mathbf{z}_1}\!\Big[\big\|\mathbf{v}_\theta^{(v)}\!\bigl(\mathbf{z}_{\tau_v}^{(v)}, \mathbf{z}_{\tau_a}^{(a)}, \tau_v, \tau_a, \mathbf{c}\bigr) - (\mathbf{z}_1^{(v)} - \mathbf{z}_0^{(v)})\big\|_2^2 + \lambda_a\,\big\|\mathbf{v}_\theta^{(a)}\!\bigl(\mathbf{z}_{\tau_v}^{(v)}, \mathbf{z}_{\tau_a}^{(a)}, \tau_v, \tau_a, \mathbf{c}\bigr) - (\mathbf{z}_1^{(a)} - \mathbf{z}_0^{(a)})\big\|_2^2\Big] \tag{36-15}
$$

Here, $\mathbf{v}_\theta^{(v)}$ and $\mathbf{v}_\theta^{(a)}$ denote video and audio velocity fields, $\tau_v$ and $\tau_a$ represent decoupled flow times, and $\lambda_a > 0$ denotes the audio loss balancing weight.

Decoupled flow times $(\tau_v, \tau_a)$ unlock three production modes from **one checkpoint without fine-tuning**. Marching $\tau_v = \tau_a$ from `0` to `1` runs native joint audiovisual generation. Pinning clean video at $\tau_v \equiv 1$ while integrating $\tau_a$ from `0` to `1` turns the model into a synchronized V2A Foley engine. Pinning clean dialogue at $\tau_a \equiv 1$ while evolving $\tau_v$ switches smoothly to audio-to-video (A2V), and setting $\lambda_a = 0$ reduces cleanly to silent video diffusion.

Multi-speaker lip alignment also emerges organically. All `448` spatial patches within one video frame share the same temporal coordinate $p_v = r_v t_v$ and differ only in spatial indices $(h, w)$. Once Equation `(36-14)` locks temporal phases across towers, audio frame $t_a$ naturally concentrates cross-attention onto whichever small patch of lips or colliding object moves at that exact instant, holding multi-person lip-sync without external face detectors or crop pipelines.

![Figure 36-9 (Fig. 114): Native joint audiovisual generation (JAVG) spanning heterogeneous latents, dual-tower phase-locked DiT under unified ITU-R BT.1359 signs, and offline versus streaming decoding](../figures_en/fig114_concept_joint_av_ltx2.png)

*Figure 36-9 (Fig. 114) maps the full native JAVG topology from heterogeneous latents and phase-locked dual-tower DiTs to offline high-quality and streaming low-latency deployment paths.*

| Native JAVG Representative | Core Backbone and Interaction Mechanism | Inference Mode and Engineering Boundaries |
|---|---|---|
| **LTX-2 / LTX-2.5** (`arXiv:2601.03233`) | `22B` unified asymmetric dual-tower AV DiT + shared `Scaled-RoPE` | Offline cinematic benchmark; community license imposes a USD 10M annual revenue commercial threshold |
| **OpenMOSS MOVA** | `32B` sparse MoE dual-tower joint audiovisual diffusion backbone | **Full Apache-2.0 open source** with no revenue cap and lighter active parameters |
| **OmniForcing** (`arXiv:2603.11647`) | Block-causal distillation + `Audio Sink` attention slot | Streaming path: `~25 FPS` on single GPU with `~0.7 s` first-block latency; guard against drift beyond `10 s` |

> **Cross-Modal Physical Failure Boundary**: **AV-Phys Bench** (`arXiv:2605.07061`) shows that hard camera cuts and abrupt multi-body impacts sharply degrade JAVG sync scores. Under counterfactual physical prompts—such as "a feather landing on cotton producing a hammer clang"—models still overwhelmingly obey visual priors over text.

<a name="sec-36-4-2"></a>

### 36.4.2 Full Dissection of Meta SAM Audio 464d: Channel Concatenation, 2.5 s Tensor Walkthrough, and 16-Step Midpoint ODE

Open-prompt audio separation evolved from discriminative complex masks (AudioSep, `arXiv:2308.05037`) through single-stem flow matching (FlowSep, `arXiv:2409.07614`) to **dual-stem joint flow matching (Meta SAM Audio, `arXiv:2512.18099`)**. This section is the book's single complete architectural dissection of SAM Audio.

Single-stem generative separators output only the target foreground, making it easy to drop faint reverb tails into a black hole or hallucinate missing sounds. **Meta SAM Audio** forces the DiT to evolve the **target stem** $\mathbf{z}_{\mathrm{tgt}}$ and **residual stem** $\mathbf{z}_{\mathrm{res}}$ simultaneously on one canvas. It strips discrete RVQ off DAC in favor of a continuous **`48 kHz / 25 Hz` DAC-VAE** (`1,920×` compression, `40 ms/frame`, `128d` per stem) and follows one clean wiring rule: **every `25 Hz` frame-aligned signal concatenates along channels, while variable-length text enters via per-layer Cross-Attention**, yielding a **`464d`** frame input:

| Input Feature | Encoder and Physical Alignment | Channel Width / Injection Path |
|---|---|---|
| **Dual-stem noisy state** $\mathbf{x}_\tau$ | Concatenated target (`128d`) + residual (`128d`) | `256d` · channel concatenation |
| **Original mixture** $\mathbf{z}_{\mathrm{mix}}$ | Frozen continuous `48 kHz / 25 Hz` DAC-VAE | `128d` · channel concatenation |
| **Visual target mask** $\mathbf{c}_{\mathrm{vis}}$ | SAM 2 + Meta PE resampled to `25 Hz` (zeros if audio-only) | `64d` · channel concatenation |
| **Time-span prompt** $\mathbf{c}_{\mathrm{span}}$ | Frame-level active/silent interval flags (`+` / `<sil>`) | `16d` · channel concatenation (total **`464d`** per frame) |
| **Natural language prompt** $\mathbf{c}_{\mathrm{text}}$ | Frozen T5-base variable-length semantic sequence | Dedicated Cross-Attention per DiT layer |

Training combines dual-stem flow matching with an early-mid sound event detection (AED/SED) auxiliary head to curb semantic drift:

$$
\begin{aligned}
\mathbf{x}_1 &= \bigl[\mathbf{z}_{\mathrm{tgt}} \;\|\; \mathbf{z}_{\mathrm{res}}\bigr] \in \mathbb{R}^{T \times 256}, \qquad
\mathbf{x}_\tau = (1 - \tau)\mathbf{x}_0 + \tau \mathbf{x}_1, \\
\mathcal{L}_{\mathrm{SAM\text{-}Audio}}(\theta) &= \mathbb{E}\!\Big[\big\|\mathbf{v}_\theta\bigl(\mathbf{x}_\tau, \tau \mid \mathbf{z}_{\mathrm{mix}}, \mathbf{c}_{\mathrm{text}}, \mathbf{c}_{\mathrm{vis}}, \mathbf{c}_{\mathrm{span}}\bigr) - (\mathbf{x}_1 - \mathbf{x}_0)\big\|_2^2\Big] + \lambda_{\mathrm{aux}}\,\mathcal{L}_{\mathrm{aux}}\!\bigl(\mathrm{MLP}_l(\mathbf{h}^{(l)}),\; \mathbf{f}_{\mathrm{AED}}\bigr)
\end{aligned} \tag{36-16}
$$

Here, $\mathbf{x}_1 \in \mathbb{R}^{T\times 256}$ denotes the clean dual-stem concatenation, $\mathbf{x}_0$ represents Gaussian noise, $\mathbf{v}_\theta$ denotes the DiT velocity field (`500M / 1B / 3B` open checkpoints), $\mathbf{f}_{\mathrm{AED}}$ represents early-mid event detection targets, and $\lambda_{\mathrm{aux}} > 0$ denotes the auxiliary weight.

The three prompt modalities complement one another sharply in real recordings. When two violinists play together on screen, the text `"violin"` alone is ambiguous; adding a `64d` SAM 2 mask over the left player locks onto bow-motion synchrony cleanly. In audio-only recordings where one voice weaves through three musical interludes, marking active windows via the `16d` span prompt `+` / `<sil>` locks the target timbre across the full clip.

At inference time, SAM Audio disables CFG and integrates with a **16-step second-order Midpoint ODE** ($h = 1/16$). Each step probes half a step with the initial slope, evaluates the midpoint slope, and takes one full step:

$$
\mathbf{k}_1 = \mathbf{v}_\theta\bigl(\mathbf{x}_{\tau_m},\; \tau_m \mid \mathcal{C}\bigr), \qquad
\mathbf{x}_{\mathrm{mid}} = \mathbf{x}_{\tau_m} + \frac{h}{2}\mathbf{k}_1, \qquad
\mathbf{x}_{\tau_{m+1}} = \mathbf{x}_{\tau_m} + h\,\mathbf{v}_\theta\!\left(\mathbf{x}_{\mathrm{mid}},\; \tau_m + \frac{h}{2} \;\Big|\; \mathcal{C}\right) \tag{36-17}
$$

Here, $\mathcal{C} = (\mathbf{z}_{\mathrm{mix}}, \mathbf{c}_{\mathrm{text}}, \mathbf{c}_{\mathrm{vis}}, \mathbf{c}_{\mathrm{span}})$ denotes the conditioning bundle, while $\mathbf{k}_1$ and $\mathbf{x}_{\mathrm{mid}}$ represent the initial slope and midpoint probe state. Each step requires two forward evaluations, so one candidate uses **`16 × 2 = 32 NFE`** and default `Best-of-8` reranking totals **`256 NFE`**. Check `E08-13` measures a 16-step Midpoint latent RMSE of **`0.000571`**—a **`37.8×`** reduction relative to 4-step Euler (`0.021608`).

![Figure 36-10 (Fig. 115): Meta SAM Audio tri-modal separation architecture tracing multimodal encoding, dual-stem flow matching, and dual-stem decoding with reranking](../figures_en/fig115_concept_sam_audio_dual_stem.png)

*Figure 36-10 (Fig. 115) flows left to right across tri-modal encoding, the `464d` dual-stem flow-matching DiT, dual waveform decoding, and SAJ + CLAP candidate reranking.*

Tracing the bundled mixture [`ch08_mixture_sum.wav`](../codes/chapters/ch08/audio/ch08_mixture_sum.wav) ($T_{\mathrm{sec}} = 2.5\ \mathrm{s}$, `120,000` samples at `48 kHz`, compressed `1,920×` to $T = \mathbf{63}$ frames, prompt `"solo grand piano"`) yields the complete **`2.5 s` layer-by-layer tensor walkthrough**:

| Stage | Input Tensor Shape | Core Operator and Output Shape (Batch `k = 8`) | Physical and Engineering Role |
|---|---|---|---|
| **1. DAC-VAE encode** | `(1, 1, 120000)` | Frozen continuous DAC-VAE $\to$ $\mathbf{z}_{\mathrm{mix}}$ **`(1, 63, 128)`** | Avoids discrete RVQ distortion; compresses every `40 ms` to `128d` |
| **2. Prompt encode** | Text + visual + span | T5 `(1, L_txt, 768)`; zero visual `(1, 63, 64)`; span `+` `(1, 63, 16)` | Prepares frame-aligned cues for concatenation and text for Cross-Attention |
| **3. `464d` assembly** | Dual noise `(8, 63, 256)` + cues | Last-dim concat `[x_tau \| z_mix \| c_vis \| c_span]` $\to$ **`(8, 63, 464)`** | `256+128+64+16=464`, locking strict `40 ms` frame alignment |
| **4. Entry proj + RoPE** | `(8, 63, 464)` | Linear projection to width $D$ + 1D RoPE $\to$ `(8, 63, D)` | Fuses mixture context with evolving dual stems on a temporal coordinate grid |
| **5. 16-step Midpoint DiT** | `(8, 63, D)` + T5 tokens | `AdaLN-Zero` self-attention + T5 Cross-Attention, Eq. `(36-17)` **`256 NFE`** | Dual stems compete for mixture energy, preventing weak piano tails from vanishing |
| **6. Split and decode** | Clean dual `(8, 63, 256)` | Split `2 × (8, 63, 128)` $\to$ DAC-VAE decodes 8 pairs `(8, 1, 120000)` | Reconstructs `48 kHz` broadband target and residual waveforms |
| **7. Rerank + conserve** | 8 candidate pairs | `SAJ + CLAP` selects best pair; Eq. `(36-19)` splits residual $\tfrac{1}{2}\mathbf{e}_{\mathrm{cons}}$ | Picks cleanest stem while guaranteeing exact sum-to-mixture reconstruction |

<a name="sec-36-4-3"></a>

### 36.4.3 Four-Number Proof of the SI-SDR Phase-Shift Trap, Mixture Conservation, and Best-of-k Inflection

**Scale-Invariant Signal-to-Distortion Ratio (SI-SDR)** removes any nonzero scalar gain $c \neq 0$ via orthogonal projection before computing the decibel ratio of parallel target energy to orthogonal error energy:

$$
\alpha^* = \frac{\langle \hat{\mathbf{s}}, \mathbf{s} \rangle}{\|\mathbf{s}\|_2^2}, \qquad
\mathrm{SI\text{-}SDR}(\mathbf{s}, \hat{\mathbf{s}}) = 10\log_{10}\frac{\|\alpha^*\mathbf{s}\|_2^2}{\|\hat{\mathbf{s}} - \alpha^*\mathbf{s}\|_2^2}, \qquad
\mathrm{SI\text{-}SDR}(\mathbf{s}, c\hat{\mathbf{s}}) = \mathrm{SI\text{-}SDR}(\mathbf{s}, \hat{\mathbf{s}})\quad (c \neq 0) \tag{36-18}
$$

Here, $\mathbf{s}$ and $\hat{\mathbf{s}}$ denote reference and estimated waveforms, $\alpha^*$ represents the optimal projection gain, and $c \neq 0$ denotes any nonzero volume scale.

In generative separation, Equation `(36-18)` hides two severe phase traps. The first is proved with **just four numbers**. Sample a `250 Hz` sine wave (period `4 ms`) every `1 ms` to get $\mathbf{s} = [1,\ 0,\ -1,\ 0]$. Suppose a generative separator reproduces flawless timbre yet lags by an imperceptible **`1 ms`** (one quarter-period), giving $\hat{\mathbf{s}} = [0,\ 1,\ 0,\ -1]$. Their inner product vanishes identically: $\langle\hat{\mathbf{s}},\mathbf{s}\rangle = 0\times 1 + 1\times 0 + 0\times(-1) + (-1)\times 0 = 0$. Hence $\alpha^* = 0$, and **SI-SDR collapses straight to** $-\infty\ \mathrm{dB}$. The second trap is pure polarity inversion ($c = -1$): squared norms stay identical so SI-SDR looks perfect, yet summing back into a mix cancels the target stem. Always check $\alpha^* > 0$ alongside reference-free perceptual judge **SAJ** (1–5 scale) and human blind **OVR**.

![Figure 36-11 (8-SVG-2): Orthogonal SI-SDR projection geometry and the 250 Hz quarter-cycle phase-shift zeroing trap](../figures_en/svg/svg_ch08_sisdr_phase_trap.svg)

*Figure 36-11 (8-SVG-2) shows gain-invariant projection angles on the left and illustrates on the right how a `1 ms` shift aligns `250 Hz` peaks with zero crossings, making the vectors orthogonal.*

When film post-production requires the two separated stems to sum back to the original mixture $\mathbf{x}_{\mathrm{mix}}$ with zero error, define the conservation gap $\mathbf{e}_{\mathrm{cons}} = \mathbf{x}_{\mathrm{mix}} - (\hat{\mathbf{s}}_{\mathrm{tgt}} + \hat{\mathbf{s}}_{\mathrm{res}})$. By the elementary inequality $a^2 + b^2 \ge \tfrac{1}{2}(a+b)^2$, **splitting the residual equally between both stems** enforces exact conservation with minimum total squared edit energy:

$$
\tilde{\mathbf{s}}_{\mathrm{tgt}} = \hat{\mathbf{s}}_{\mathrm{tgt}} + \frac{1}{2}\mathbf{e}_{\mathrm{cons}}, \qquad
\tilde{\mathbf{s}}_{\mathrm{res}} = \hat{\mathbf{s}}_{\mathrm{res}} + \frac{1}{2}\mathbf{e}_{\mathrm{cons}}
\implies
\tilde{\mathbf{s}}_{\mathrm{tgt}} + \tilde{\mathbf{s}}_{\mathrm{res}} \equiv \mathbf{x}_{\mathrm{mix}} \tag{36-19}
$$

Here, $\mathbf{e}_{\mathrm{cons}}$ denotes the mixture conservation residual and $\tilde{\mathbf{s}}_{\mathrm{tgt}}, \tilde{\mathbf{s}}_{\mathrm{res}}$ represent the projected mixture-conserving stems. Check one scalar point: for mixture `10`, estimated target `6`, and residual `2`, the gap is `+2`. Adding `+1` to each stem gives `7` and `3` at squared edit cost $1^2 + 1^2 = 2$, strictly beating dumping all `+2` into one stem (cost `4`). In `E08-14`, this projection slashes `9.85%` conservation error down to machine precision ($< 10^{-12}$) while maintaining `+15.61 dB` SI-SDRi—at the trade-off of feeding half of residual errors back into the target.

Finally, examine test-time parallel sampling across $k$ candidates (Best-of-$k$). With per-sample quality standard deviation $\sigma_Q$ and judge-to-human correlation $\rho \in [0, 1]$, expected quality gain obeys sub-linear extreme-value scaling ($\approx \sqrt{2\ln k}$):

$$
\Delta Q_{\mathrm{Bo}k} = \mathbb{E}\!\left[Q_{j^*} - \bar{Q}\right] \approx \rho\,\sigma_Q\,\mathbb{E}\!\left[\max_{1 \le j \le k} Z_j\right], \qquad Z_j \stackrel{\mathrm{i.i.d.}}{\sim} \mathcal{N}(0, 1) \tag{36-20}
$$

Here, $\Delta Q_{\mathrm{Bo}k}$ denotes expected Best-of-$k$ quality gain, $\rho$ represents judge-human correlation, $\sigma_Q$ denotes single-draw quality spread, and $Z_j$ are standard normal draws.

| Candidates $k$ | Total Forward Passes (`32k` NFE) | Extreme Factor $\mathbb{E}[\max Z_j]$ | `E08-16` Calibrated Gain | Cost-Efficiency Verdict |
|---:|---:|---:|---:|---|
| `1` | `32` | `0.00` | `0.00 dB` | Single-draw baseline; occasional background bleed |
| `2` | `64` | `0.56` | `+1.46 dB` | Steepest initial quality jump per compute unit |
| `4` | `128` | `1.03` | `+2.06 dB` | Solid gain at moderate offline compute |
| **`8` (inflection)** | **`256`** | **`1.42`** | **`+2.90 dB`** | **Default sweet spot balancing quality and cost** |
| `16` | `512` (`2×` compute) | `1.77` (`+0.35` only) | Diminishing returns | Doubles compute with barely audible blind-test lift |

Whenever rare ethnic instruments or heavy hall reverb break judge alignment ($\rho \to 0$), Equation `(36-20)` collapses to zero. In `E08-16`, burning `8×` compute under an uncorrelated judge yields just **`+0.29 dB`** and actively selects judge-gaming artifacts. In production, use **`k = 8`** (`256 NFE`) with Equation `(36-19)` for offline film post-production, drop to **`k = 2` or `4`** (`64–128 NFE`) for high-throughput batch processing, and switch directly to streaming arrays or discriminative front-ends for `<50 ms` live telephony instead of running multi-step flow-matching reranking on live calls.

![Figure 36-12 (Fig. 44): Meta SAM Audio six-domain text-prompted SAJ and subjective OVR scores alongside diminishing returns of test-time Best-of-k reranking](../figures_en/fig44_ch08_sam_audio_stem_snr.png)

*Figure 36-12 (Fig. 44) shows `SAM Audio` (`SAJ 4.52 / OVR 4.09`) outpacing `FlowSep` and `AudioSep` on the left, while marking the `k = 8 (256 NFE)` inflection on the right—drawing a crisp boundary between offline post-production and `<50 ms` live call denoising (covered in Chapter 37 and [Chapter 18 §18.2](18_full-duplex-16step-webrtc-svad.md#sec-18-2)).*

**Four-stem blind listening check (lower your volume first).** Note that the separated stem below is produced by a mixture-conserving soft-Wiener teaching proxy rather than neural SAM Audio weights; all four `16 kHz` WAVs come from CC0 Bach piano and clay hand drum exported at shared gain:

| Listening Order and Bundled WAV | Target `SI-SDR` | Perceptual and Conservation Checkpoints |
|---|---:|---|
| **1. Mixture input**: [`ch08_mixture_sum.wav`](../codes/chapters/ch08/audio/ch08_mixture_sum.wav) | `+1.6 dB` | Piano and hand drum mixed; drum transients mask piano harmonics |
| **2. Proxy separated**: [`ch08_sam_separated_target.wav`](../codes/chapters/ch08/audio/ch08_sam_separated_target.wav) | **`+16.7 dB`** | **SI-SDRi `+15.0 dB`**, residual crosstalk `0.4%`, exact zero Eq. `(36-19)` conservation error |
| **3. Target reference**: [`ch08_chord_target.wav`](../codes/chapters/ch08/audio/ch08_chord_target.wav) | Reference anchor | Clean Bach grand piano stem (target foreground) |
| **Extra. Background ref**: [`ch08_percussion_residual.wav`](../codes/chapters/ch08/audio/ch08_percussion_residual.wav) | Interferer ref | Clean African clay hand drum percussion stem (background residual) |

When validating generative separators in production, pair four complementary rulers following decoupled [language-queried separation perceptual evaluation](https://arxiv.org/html/2612.22063v1) principles so no single metric hides failures:

1. **Separate phase from timbre on referenced suites**: Report `SI-SDR / SI-SDRi`, positive-projection rate ($\alpha^* > 0$, catching inverted polarity), and multi-resolution STFT magnitude distance together so a `1 ms` group delay never falsely penalizes a clean generative stem.
2. **Track semantic alignment and conservation on unreferenced audits**: Report reference-free **SAJ**, prompt-matching **CLAPScore**, and relative conservation gap $\|\mathbf{e}_{\mathrm{cons}}\|_2 / \|\mathbf{x}_{\mathrm{mix}}\|_2$ separately—decoupling "clean separation" from "following the right prompt" (not cleanly extracting a phone ring when asked for a doorbell)—and gate major releases with human double-blind listening.

---

<a name="sec-36-5"></a>

## 36.5 Falsifiable Failure Boundaries and Core Chapter Exercises

<a name="sec-36-5-1"></a>

### 36.5.1 Summary of Falsifiable Failure Boundaries

| Mechanism Module | Operating Premise | One-Sentence Falsifiable Failure Boundary | Engineering Remedy / Alternative |
|---|---|---|---|
| **`AdaLN-Zero` + `v`-Pred / `REPA`** | 1D continuous VAE broadband SFX DiT | Bare $\boldsymbol{\gamma}$ deadlocks step 0; $\epsilon$-pred amplifies error `12.7×` at $\tau=0.05$; late-layer REPA blurs highs | Always write `1+γ`; use `v`-pred or OT-CFM; attach REPA near `1/3` depth and prune at inference |
| **Dual-CFG and global SFX** | `10–25` step dual-condition broadband synthesis | Single CFG $>7$ or $w_1+w_2>9$ clips highs; `>3` overlapping events trigger drops or swaps | Cap $w_1+w_2\le 9$ with stricter timing cue first; add timestamps or CoT scripts |
| **Long-form song and mastering** | 4-minute full stereo songs | Open-loop `2.5 ms/bar` bias drifts `276 ms` by bar 96; `12.5 Hz` collides `37.5%` on `160 BPM` 32nd notes | Pair planning LM or score with chunked DiT; master to `-14 LUFS`, `-1 dBTP`, `<120 Hz` mono bass |
| **V2A Foley and native JAVG** | Single-shot audiovisual synthesis | Unsigned `|DeSync|` misses `+80 ms` early audio; `54×` video tokens drown audio; anti-physics prompts bow to vision | Check signed ITU-R `[-125, +45] ms`; add `Scaled-RoPE`, $\lambda_a$, and Audio Sink |
| **Meta SAM Audio separation** | Offline multimodal stem separation | `1 ms` shift zeros `250 Hz` SI-SDR; `Best-of-8` (`256 NFE`) misses real-time; $\rho\to 0$ collapses reranking | Route live `<50 ms` denoising to arrays/streaming SE; add Eq. `(36-19)`, SAJ, and human blind checks |
| **Four-layer license hygiene** | Commercial deployment of open weights | MIT/Apache-2.0 code still fails commercial audit if bundling non-commercial VAE, style encoder, or BBC SFX data | Audit all four layers via [Ecosystem License Matrix](../site_en/ecosystem.html#tab-license) and [HB-06 L19](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3-3) |

<a name="sec-36-5-2"></a>

### 36.5.2 Core Chapter Exercises (E36-01 to E36-11, 11 Problems)

> Full step-by-step derivations, non-circular assertions, and zero-GPU runners live in the standalone exercise workbook and [`chapter08_experiments.py`](../codes/chapters/ch08/chapter08_experiments.py). Run `.venv/bin/python scripts/omni_lab.py toy 05` for an instant 10-second audible micro-toy demonstrating high-CFG metallic clipping.

<a id="q-e36-01"></a>

1. **`E36-01` (`AdaLN-Zero` deadlock proof and hand check)**: Using Equations `(36-1)`–`(36-3)`, prove why omitting `1 +` forces both $\partial\mathcal{L}/\partial\boldsymbol{\alpha}_1$ and $\partial\mathcal{L}/\partial\boldsymbol{\gamma}_1$ to zero at step 0. Compute $\mathbf{H}_1$ by hand for $\mathbf{x}=[2,6]^\top$, $\boldsymbol{\gamma}_1=[0.25,-0.25]^\top$, and $\boldsymbol{\beta}_1=[1,-1]^\top$, then verify against `E08-01`.

<a id="q-e36-02"></a>

2. **`E36-02` (Singularity-free `v`-prediction derivation)**: From $\alpha_\tau=\sin(\tfrac{\pi}{2}\tau)$ and $\sigma_\tau=\cos(\tfrac{\pi}{2}\tau)$, derive the division-free inverse in Equation `(36-4)` and compare error amplification factors of $\epsilon$-prediction versus `v`-prediction at $\tau=0.01$ (verify with `E08-02`).

<a id="q-e36-03"></a>

3. **`E36-03` (Dual-CFG reduction and clipping boundary)**: Prove from Equation `(36-6)` that $w_1 = w_2 = w_{\mathrm{cfg}}$ reduces exactly to single-scalar CFG. Construct video and text velocity shifts demonstrating non-commutativity, then locate the clipping threshold weight sum in `E08-05`.

<a id="q-e36-04"></a>

4. **`E36-04` (Matched-noise masked ODE and REPA tangent gradient)**: Using Equation `(36-7)`, explain why pasting clean $\mathbf{z}_{\mathrm{known}}$ directly at $\tau=0.3$ causes boundary pops. Derive Equation `(36-9)` from Equation `(36-8)` to prove $\langle\nabla_{\mathbf{p}}\mathcal{L}_{\mathrm{REPA}},\mathbf{p}\rangle=0$, and explain why `REPA` must not sit at the final DiT layer (verify with `E08-06` and `E08-07`).

<a id="q-e36-05"></a>

5. **`E36-05` (Four-minute step budget and 96-bar drift decomposition)**: Apply Equation `(36-10)` to calculate `240 s` step counts across all four frame-rate tiers. For $\mu_{\mathrm{bias}}=2.5\ \mathrm{ms}$ and $\sigma_{\mathrm{jit}}=14\ \mathrm{ms}$, compute theoretical RMS drift at bars `48` and `96` alongside the $\mu_{\mathrm{bias}}=0$ random-walk limit (verify with `E08-08`).

<a id="q-e36-06"></a>

6. **`E36-06` (Fast-BPM onset collisions and mono bass summing)**: Compute the onset collision rate of eight consecutive 32nd notes at `180 BPM` mapped onto `12.5 Hz` and `25 Hz` grids (verify with `E08-09`). Apply Equation `(36-11)` to an out-of-phase `60 Hz` kick ($L=+1, R=-1$) and verify mono-sum energy preservation.

<a id="q-e36-07"></a>

7. **`E36-07` (Asymmetric ITU-R window and sub-frame cross-correlation)**: If an evaluation script checks only $|\Delta_{\mathrm{AV}}|\le 100\ \mathrm{ms}$, use Equation `(36-12)` to identify which unacceptable failures slip through. Given `100 Hz` peak $k^*=2$ with $R[1]=0.78, R[2]=0.94, R[3]=0.88$, compute $\hat{\Delta}_{\mathrm{AV}}$ via Equation `(36-13)` (verify with `E08-10`).

<a id="q-e36-08"></a>

8. **`E36-08` (`Scaled-RoPE` phase locking and Audio Sink)**: For $r_v=24\ \mathrm{FPS}$ and $r_a=12.5\ \mathrm{Hz}$, find the audio frequency scale factor via Equation `(36-14)` and verify phase difference at $t_v=t_a=3.5\ \mathrm{s}$. Using `E08-11`, explain how a zero-value sink token cuts crosstalk norm without breaking Softmax normalization.

<a id="q-e36-09"></a>

9. **`E36-09` (JAVG token ratio and `SAM Audio 464d` tensor accounting)**: Compute the video-to-audio token ratio for a `4.0 s` `24 FPS` clip (`8×` temporal compression, `448` patches/frame) paired with `25 Hz` audio, and explain the role of $\lambda_a$ in Equation `(36-15)`. Following §36.4.2, write the `4.0 s` `SAM Audio 464d` input tensor shape and total NFE for `Best-of-4` (verify with `E08-13`).

<a id="q-e36-10"></a>

10. **`E36-10` (Four-number SI-SDR phase trap and conservation splitting)**: Mirroring §36.4.3, construct a four-point `500 Hz` sequence and compute the smallest delay in milliseconds that drives SI-SDR to zero. For mixture `12`, estimated target `5`, and residual `3`, compute the Equation `(36-19)` split and prove it minimizes total squared edit cost (verify with `E08-14`).

<a id="q-e36-11"></a>

11. **`E36-11` (`Best-of-k` inflection and live-call boundary)**: Using Equation `(36-20)` and the inflection table, compare marginal gains from `k=8` to `k=16` and contrast expected lift under $\rho=0.85$ versus $\rho=0.05$ (verify with `E08-16`). Explain why `<50 ms` live call denoising should not deploy `SAM Audio Best-of-8`.

> **Vol.6 Elective Handoff (to Chapter 37 · Spatial Arrays, Real-Time Avatars, and Embodied Safety E-Stop)**: This chapter closed broadband SFX, four-minute music mastering, V2A/JAVG phase locking, and offline `Meta SAM Audio 464d` stem separation. When systems enter physical rooms requiring `<50 ms` multi-microphone DOA, beamforming, 3D spatial audio, real-time avatars, and embodied robotic E-stop loops, continue to the next elective chapter.

---

## Further Reading and Primary References

1. **Broadband SFX Diffusion, Flow Matching, and Representation Alignment**: Liu et al. (2023), *AudioLDM 2* (`arXiv:2308.05734`); Evans et al. (2024), *Stable Audio* (`arXiv:2402.04825`, `arXiv:2407.14358`) and Novack et al. (2025), *Stable Audio Open Small* (`arXiv:2505.08175`); Yu et al. (2024), *REPA* (`arXiv:2410.06940`); Hung et al. (2024), *TangoFlux* (`arXiv:2412.21037`); Liu et al. (2025), *ThinkSound* (`arXiv:2506.21448`); Sun et al. (2026), *MiDashengLM-Gen* (`arXiv:2608.11804`); Vyas et al. (2023), *AudioBox* (`arXiv:2312.15821`) and Tjandra et al. (2025), *Audiobox-Aesthetics* (`arXiv:2502.05139`).
2. **Full-Song Music Generation and Long-Form Structure**: Copet et al. (2023), *MusicGen* (`arXiv:2306.05284`); Jiang et al. (2025), *DiffRhythm 2* (`arXiv:2510.22950`); Gong et al. (2026), *ACE-Step 1.5* (`arXiv:2602.00744`); Yuan et al. (2026), *YuE2* (`arXiv:2609.33757`).
3. **Audiovisual Synchronization, V2A Foley, and Native JAVG**: Iashin et al. (2024), *Synchformer* (`arXiv:2401.16423`); Cheng et al. (2024), *MMAudio* (`arXiv:2412.15322`); Shan et al. (2025), *HunyuanVideo-Foley* (`arXiv:2508.16930`); HaCohen et al. (2026), *LTX-2* (`arXiv:2601.03233`); Su et al. (2026), *OmniForcing* (`arXiv:2603.11647`); Cui et al. (2026), *AV-Phys Bench* (`arXiv:2605.07061`); *StemCue* (`arXiv:2612.17710`).
4. **Open-Prompt Separation and Dual-Stem Flow Matching**: Liu et al. (2023), *AudioSep* (`arXiv:2308.05037`); Yuan et al. (2024), *FlowSep* (`arXiv:2409.07614`); Shi et al. (2025), *SAM Audio* (`arXiv:2512.18099`); Language-Queried Audio Separation Perceptual Evaluation (`arXiv:2612.22063`).
