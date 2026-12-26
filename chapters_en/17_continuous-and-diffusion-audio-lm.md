# Chapter 17: Extension I — Tokenizer-Free Continuous & Discrete Diffusion LMs

🌐 [简体中文](../chapters/17_continuous-and-diffusion-audio-lm.md) ｜ **English**

> **Companion Handbooks & Interactive Labs**: Use [HB-01](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md) to compare discrete codebooks with continuous latent interfaces, and check [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md) for diffusion and flow-matching training recipes. Explore continuous OT-CFM flow trajectories and Euler step error in [Lab 3](../assets/readme/lab/lab03_flow_matching_ode.html?lang=en), test preference alignment variance in [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en), and launch this chapter's [Sim-14 Micro-Simulator](../assets/readme/lab/sim14_masked_diffusion_lm.html?lang=en) to experience absorbing-mask parallel unmasking, confidence remasking, and `1/τ` expected-loss balancing (Tab 1), alongside the $\sigma$-VAE dual-band Shannon bottleneck audit and 120-step rollout envelope (Tab 2).

Looking back across Chapters 3–8, nearly every mainstream speech and omni-modal foundation model rests on two tacit premises. First, continuous acoustic waves must pass through vector or scalar quantization into discrete tokens so language models can apply cross-entropy and `softmax`. Second, audio generation proceeds strictly left-to-right frame by frame via autoregressive decoding. Together, these two premises powered flagship systems such as Mimi, Moshi, CosyVoice, and Qwen3-Omni—yet they also impose structural ceilings on acoustic fidelity, long-horizon stability, parallel throughput, and in-place local editing.

As a frontier extension, this chapter dissects **Paradigm F** (introduced in Chapter 1) along two orthogonal axes. The first removes the discrete quantization bottleneck so language models directly predict continuous acoustic latent vectors, exemplified by **MELLE, Kyutai CALM / Pocket-TTS, AudioCALM, MingTok-Audio, Microsoft VibeVoice (and its streaming line Realtime-0.5B), and OpenBMB VoxCPM2**. The second replaces the causal autoregressive backbone with bidirectional **absorbing-mask discrete diffusion language models (MDM / dLLM)** and streaming **Block Diffusion**, represented by **DIFFA / DIFFA-2, LLaDA-TTS, OmniVoice, Chatterbox-Flash, Omni-Diffusion**, and the diffusion preference optimizer **VRPO**.

> **Prerequisites & Dual-Track Reading Guide (as of 2026-12-25)**: This chapter belongs to **Gate 3** and assumes familiarity with Chapter 0 Gaussian likelihoods and KL divergence, Chapter 3 RVQ/FSQ codecs, [Chapter 5 §5.2](05_tts-speech-generation.md#sec-5-2) continuous flow matching (OT-CFM) and masked TTS, Chapters 12–13 offline preference optimization (DPO), and Chapter 14 few-step flow distillation.
>
> - **Algorithm & Architecture Engineers (Core Spine)**: Read §17.1 → §17.2 (continuous latents, the $\sigma$-VAE dual-band Shannon corridor, LSD, and asymmetric VAE) → §17.3 (absorbing discrete diffusion, block diffusion, and VRPO) → §17.5; on a first pass you may skip `[★★ Advanced]` §17.4 and [Appendix C §23.2](23_appendix-advanced-math.md#sec-23-2).
> - **Frontier Researchers (Full Track)**: Read the entire chapter together with the continuous-time generator proof in [Appendix C §23.2](23_appendix-advanced-math.md#sec-23-2). All 14 zero-GPU pure-NumPy experiments live in [`chapter16_experiments.py`](../codes/chapters/ch16/chapter16_experiments.py), and 6 deterministic listening clips are exported by [`generate_ch16_audio.py`](../codes/chapters/ch16/examples/generate_ch16_audio.py).

### Chapter Highlights Quick Index (Topic → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures & Simulator | Experiments / Exercises |
|---|---|---|---|
| Discrete quantization ceiling & Paradigm F overview ([§17.1](#sec-17-1)) | Eq. (17-1) | Fig. 132 | [`E17-01`](#e17-01) |
| Tokenizer-free continuous latent AR & dual-band Shannon corridor ([§17.2](#sec-17-2)) | Eqs. (17-2)–(17-12) | Fig. 72, Sim-14 (Tab 2) | [`E17-02`](#e17-02)–[`E17-07`](#e17-07) |
| Absorbing-mask diffusion, streaming block diffusion & VRPO ([§17.3](#sec-17-3)) | Eqs. (17-13)–(17-23) | Fig. 17-SVG, Fig. 17-SVG-2, Sim-14 (Tab 1), Figs. 133, 73, 167, 74 | [`E17-08`](#e17-08)–[`E17-13`](#e17-13) |
| Continuous-time zero-gap absorbing ELBO & $\sigma$-VAE corridor bounds ([§17.4](#sec-17-4)) | Eqs. (17-24)–(17-27) | — | [`E17-14`](#e17-14) |

---

<a name="sec-17-1"></a>

## 17.1 Why Break Past Discrete Tokenizers: Quantization Ceilings, Multi-Codebook Costs, and Paradigm F

<a name="sec-17-1-1"></a>

### 17.1.1 Physical and Information-Theoretic Intuition: Three Structural Costs of Discrete Audio Tokenizers

Compressing a continuous acoustic waveform into discrete tokens resembles converting an oil painting into a finite-palette mosaic. When the tiles are tiny and the palette is vast, the image reads cleanly from afar. Once we slash frame rate and codebook depth to fit a language model's context budget, however, three structural costs built into discretization surface simultaneously:

- **Irreversible rate-distortion ceiling**: Any discrete codec running at frame rate $f_r$ with $Q$ codebooks (each of vocabulary size $V_q$) caps per-frame capacity at $\sum_{q=1}^{Q}\log_2 V_q$ bits. Ultra-low-bitrate single-codebook tokens (such as Chapter 3's $12.5\ \mathrm{Hz}$, $175\ \mathrm{bps}$ speech tokens) align well with text, yet strip away delicate breathiness, room reverberation, and high-frequency fricatives, forcing the vocoder to hallucinate missing acoustic detail.
- **Latency and memory-bandwidth walls from multi-codebook unrolling**: Scaling to $Q = 8$ or $Q = 16$ codebooks inflates a flattened 1D sequence by $Q\times$ and self-attention compute by $Q^2\times$. Applying Chapter 6's Delay Pattern introduces at least $(Q - 1)$ frames of structural lag, while attaching a Depth Transformer or MTP head chains tiny matrix loads per frame that stall on memory bandwidth at low batch sizes.
- **Semantic-acoustic tension and codebook collapse**: Discrete encoders rely on the Straight-Through Estimator (STE) to cross non-differentiable nearest-neighbor lookup, risking dead codes and gradient bias. Even with Mimi's Split-RVQ or FSQ's implicit grid, discretization chops smooth pitch and formant glides into hard index jumps.

The two-stream ledger below contrasts a discrete multi-codebook stream against a continuous latent stream (`E17-01`, `10 s` of `24 kHz` speech at `12.5 Hz`, `80 ms/frame`, `1,920×` compression, `125` frames total):

| Accounting Metric | 8-RVQ Discrete Stream (Mimi, $V_q=2{,}048$) | 32D Continuous Stream (CALM, `20 dB` SNR) |
|---|---|---|
| **Frame rate & hop** | `12.5 Hz` (`80 ms/frame`) | `12.5 Hz` (`80 ms/frame`) |
| **`10 s` backbone length** | `1,000` flattened tokens (`8×` longer) | **`125` frames** (1 backbone slot/frame) |
| **Delay-pattern lag** | $(8 - 1)\times 80 = \mathbf{560\ \mathrm{ms}}$ | **`0 ms`** (zero codebook lag) |
| **Per-frame capacity** | $8\times 11 = \mathbf{88\ \mathrm{bits/frame}}$ | **`106.53 bits/frame`** (Eq. 17-1) |
| **Effective bitrate** | `1,100.0 bps` | **`1,331.6 bps`** (`1.211×` discrete) |

Beginners often ask why a 32-dimensional `float32` vector—occupying `1,024` raw bits in memory—is budgeted by signal-to-noise ratio instead. Picture a micrometer ruler vibrating slightly in your hand: VAE noise injection, encoding error, and prediction uncertainty form an effective Gaussian noise floor that bounds distinguishable states via Shannon channel capacity. At `20 dB` SNR, first convert decibels into linear power ratio $\mathrm{SNR} = 10^{20/10} = 100$ (never plug `20` directly into the logarithm), yielding per-frame capacity and effective bitrate:

$$\begin{aligned}
C_{\mathrm{frame}} &= \frac{D}{2}\log_2\!\bigl(1 + \mathrm{SNR}\bigr) = 16 \times \log_2(101) \approx 106.53\ \mathrm{bits/frame}, \\
R_{\mathrm{cont}} &= f_r\,C_{\mathrm{frame}} \approx 1{,}331.6\ \mathrm{bps}
\end{aligned} \tag{17-1}$$

Here $D$ is the continuous latent dimension per frame (`32` here), $\mathrm{SNR}$ is the linear channel signal-to-noise ratio (`100`), $f_r$ is the latent frame rate (`12.5 Hz`), and $C_{\mathrm{frame}}, R_{\mathrm{cont}}$ are the effective per-frame and per-second information capacities. Why $\frac{D}{2}$ instead of $D$? Because Shannon's formula measures SNR as power (amplitude squared), each real-valued Gaussian dimension carries at most $\frac{1}{2}\log_2(1+\mathrm{SNR})$ bits per use, so $D$ independent dimensions multiply by $\frac{D}{2}$. Without lengthening the backbone sequence at all, a single `32`-dim continuous latent already delivers **`1.211×`** the capacity of an 8-codebook discrete stream.

> **Listen-First Box 17-A `[Real-Speech Derived]`: Continuous Real Speech vs. Coarse Quantization with Buzz (Shared Export Gain `1.0752`; Lower Volume First)**
>
> Both `2.56 s` clips are deterministically derived from the same real English male speech master (`en_male_clean.wav`). The second clip applies `12.5 Hz` 4-centroid coarse quantization every `80 ms` with a `3.6 kHz` low-pass cutoff, plus waveform rounding and `4.65 / 5.45 / 6.35 kHz` metallic buzz; under identical export gain, coarse quantization alone (with narrowband cutoff), buzz alone, and both combined yield log-mel RMSEs of `8.8679`, `4.2308`, and `4.4871`.
>
> | Audition Clip | Key Timestamps & Listening Focus | Log-Mel RMSE | Core Physical Mechanism |
> |---|---|---:|---|
> | [`ch16_ref_clean_phrase.wav`](../codes/chapters/ch16/audio/ch16_ref_clean_phrase.wav) | Full `0.00–2.56 s` real English male reference (`en_male_clean.wav`) | $0.0000$ | Clean real-speech reference: natural pitch contour and continuous spectrum |
> | [`ch16_discrete_low_bitrate_buzz.wav`](../codes/chapters/ch16/audio/ch16_discrete_low_bitrate_buzz.wav) | Focus on `0.58–2.02 s` coarse spectral steps & metallic buzz | $4.4871$ | `12.5 Hz` 4-centroid coarse collapse plus waveform rounding & `>4.2 kHz` buzz |

<a name="sec-17-1-2"></a>

### 17.1.2 Paradigm F Dual-Track Coordinates and Architectural Comparison

Breaking free from the dual dogma of "discrete tokens + left-to-right autoregression," Paradigm F evolved between 2024 and 2026 along two orthogonal tracks:

- **Track F-A (Tokenizer-Free Continuous Latent AR & Local Diffusion)**: Keeps a causal backbone for natural variable-length and streaming generation, removes VQ/RVQ discretization, and drives a continuous head from hidden state $\mathbf{h}_t$—spanning variational Gaussian heads (MELLE), 1-step Lagrangian flow-map heads (CALM / Pocket-TTS), per-token diffusion heads (SALAD / VibeVoice), and local patch flow-matching heads (DiTAR / AudioCALM / VoxCPM2).
- **Track F-B (Absorbing-Mask Discrete Diffusion & Block Diffusion)**: Replaces the unidirectional backbone with bidirectional self-attention, progressively replacing target tokens with an absorbing `[M]` state over forward mask time $\tau_{\mathrm{mask}} \in (0, 1]$, and unmasking in parallel over fixed steps or via block-causal KV caching for low-TTFA streaming (DIFFA-2, LLaDA-TTS, OmniVoice, Chatterbox-Flash, Omni-Diffusion).

| Dimension | Paradigms C/D (Discrete AR) | Paradigm E (Thinker–Talker) | Track F-A (Continuous Latent LM) | Track F-B (Absorbing Discrete Diffusion LM) |
|---|---|---|---|---|
| **Audio representation** | Single/multi-codebook RVQ / Split-RVQ | Continuous input + multi-codebook RVQ output | Continuous mel or AudioVAE / $\sigma$-VAE | Discrete speech/multimodal tokens + `[M]` |
| **Sequence modeling** | Left-to-right AR (Delay or Depth Net) | Thinker text + causal Talker | Causal backbone + per-frame/patch continuous head | Full bidirectional unmasking or causal **Block Diffusion** |
| **Quantization ceiling** | Hard-capped by bitrate and codebook count | Output still constrained by discrete codec | **No discrete VQ floor** (native up to `48 kHz`) | Discrete vocabulary floor; no depth-codebook unrolling |
| **Core engineering challenge** | Codebook collapse, depth memory wall, drift | Dual-KV scheduling and cross-system sync | **Continuous exposure bias**, multimodality blur, NFE | Streaming length constraint, ELBO variance, **VRPO** |
| **In-place editing** | Causal mask blind to right-side prosody | Re-synthesis required; hard to splice | Local flow can infill; backbone remains unidirectional | **Native zero-shot insert/delete/replace** (bidirectional) |
| **Representative systems** | GLM-4-Voice, Moshi, MiMo-Audio | Qwen3/3.5-Omni, MiniCPM-o 4.5 | MELLE, CALM/Pocket-TTS, VibeVoice, VoxCPM2 | DIFFA-2, LLaDA-TTS, OmniVoice, Omni-Diffusion |

![Figure 132: Paradigm F Tokenizer-Free Continuous Latent Dual-Architecture Comparison — Left: Kyutai CALM / Pocket-TTS (12.5 Hz Continuous Mimi-VAE + 1-Step LSD Flow-Map Head); Right: Microsoft VibeVoice (7.5 Hz Dual-Stream σ-VAE + 4-Layer Streaming Diffusion Head, Contrasted with Autoregressive MELLE)](../figures_en/fig132_concept_continuous_lm_calm_vibevoice.png)

Read **Figure 132** in three steps to see how continuous backbones divide work with their sampling heads:

- **Left panel `(a)` (Kyutai CALM / Pocket-TTS)**: A `24 kHz` waveform passes through an RVQ-free continuous Mimi-VAE (`12.5 Hz`) into a causal LM, followed by a 1-NFE LSD flow-map head jumping straight to $\hat{\mathbf{z}}_{t+1}$. The bottom insets contrast MSE averaging (which lands in the zero-density valley between two modes) against LSD compressing a 16-step curved ODE into a single chord.
- **Right panel `(b)` (Microsoft VibeVoice)**: A `7.5 Hz` semantic encoder and acoustic $\sigma$-VAE fuse into a Qwen2.5 backbone before a 4-layer per-token diffusion head samples each frame. The bottom-left bar chart compares frame counts for a `90 min` podcast: `50 Hz` (`270k`) and `12.5 Hz` (`67.5k`) overflow a `64K` context window, whereas `7.5 Hz` (`40.5k`) sits comfortably inside budget.
- **Bottom-right "$\sigma$-VAE Variance Floor" inset**: Here the vertical axis tracks encoder posterior standard deviation $\sigma_\phi$—a vanilla VAE collapses toward zero during training (red dashed curve), while $\sigma$-VAE pins it inside a stable teal band to prevent autoregressive drift (the inverse physical quantity of the upward-diverging prediction error curve in Figure 72(a)).

> **Failure Boundary**: Removing discrete tokens is not a universal free lunch. When an application requires ultra-low-bitrate transmission (`< 500 bps`) over poor networks or direct reuse of standard discrete `vLLM` sampling kernels, low-frame-rate discrete codecs (Chapter 3) remain easier to deploy. Without noise regularization, continuous autoregression also drifts out of manifold earlier than discrete sampling on long utterances.

---

<a name="sec-17-2"></a>

## 17.2 Tokenizer-Free Continuous Latent Audio LMs (MELLE, VibeVoice, CALM, VoxCPM2)

Once a language model predicts continuous vectors $\mathbf{z}_t \in \mathbb{R}^D$ directly, three mathematical obstacles hidden behind discrete vocabularies emerge immediately: **unimodal mean-regression blur and frame stagnation**, **open-loop continuous exposure bias**, and **multi-step sampling latency**. This section walks through four ascending solutions:

1. **MELLE (§17.2.1)**: Breaks frame stagnation using a variational diagonal Gaussian head and spectral flux loss, proving VQ-free continuous AR works.
2. **VibeVoice (§17.2.2)**: Tames long-horizon drift via the $\sigma$-VAE dual-band Shannon corridor and pairs it with a 4-layer per-token diffusion head for 90-minute podcasts.
3. **CALM / Pocket-TTS, AudioCALM, and MingTok-Audio (§17.2.3)**: Tears down the per-frame NFE wall with 1-step Lagrangian Self-Distillation (LSD)—reaching ~`6×` real-time on a laptop CPU—and extends continuous modeling to general audio and unified representations.
4. **VoxCPM2 (§17.2.4)**: Achieves native `48 kHz` studio output through an asymmetric `16 kHz → 48 kHz` AudioVAE V2 and semi-discrete FSQ local patch flow matching.

<a name="sec-17-2-1"></a>

### 17.2.1 Continuous Autoregressive Gaussian Likelihood and MELLE Variational Flux (`arXiv:2407.08551`)

Acoustic speech frames are inherently multimodal: the same syllable can be voiced brighter ($+1.0$) or darker ($-1.0$), while the midpoint $0.0$ is a zero-probability "dead valley." Deterministic MSE minimizes $\frac{1}{2}(\hat{z}-1)^2+\frac{1}{2}(\hat{z}+1)^2$ by outputting the average $0.0$, smearing formants into muffled audio (red cross in Figure 132a). Worse, adjacent `10 ms` mel frames are strongly autocorrelated, tempting the model to copy $\mathbf{y}_{t-1}$ onto step $t$ and freeze on an endless drone during open-loop decoding. **MELLE** (`arXiv:2407.08551`) models continuous mel frames in a single-stage causal Transformer, restoring diversity with a variational Gaussian head and breaking stagnation with a spectral flux loss.

#### Core Equation 1: MELLE Variational Gaussian Head, Target-Centered KL Prior, and Flux Composite Loss (`E17-02`)

Trace the single-frame data flow first to see where each loss attaches: `backbone h_t → variational head (μ_t, ln σ_t^2) → reparameterized latent z_t → pre-refinement mel γ_t → PostNet output ŷ_t`. Each loss has one clear job: $\mathcal{L}_{\mathrm{KL}}$ anchors $(\boldsymbol{\mu}_t,\boldsymbol{\sigma}_t)$, $\mathcal{L}_{\mathrm{flux}}$ pushes $\boldsymbol{\mu}_t$ past stagnation, $\mathcal{L}_{\mathrm{reg}}$ supervises both $\boldsymbol{\gamma}_t$ and $\hat{\mathbf{y}}_t$ for reconstruction accuracy, and $\mathcal{L}_{\mathrm{stop}}$ trains the end-of-speech gate:

$$\bigl[\boldsymbol{\mu}_t,\; \ln\boldsymbol{\sigma}_t^2\bigr] = \mathbf{W}_G \mathbf{h}_t + \mathbf{b}_G, \qquad \mathbf{z}_t = \boldsymbol{\mu}_t + \boldsymbol{\sigma}_t \odot \boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) \tag{17-2}$$

Here $\mathbf{h}_t \in \mathbb{R}^d$ is the causal backbone hidden state and $\mathbf{W}_G, \mathbf{b}_G$ project the diagonal Gaussian mean $\boldsymbol{\mu}_t$ and log-variance $\ln\boldsymbol{\sigma}_t^2$. Two classic mechanics sit here: predicting **log-variance** guarantees strictly positive variance after exponentiation even though linear outputs can be negative, and **reparameterization** ($\boldsymbol{\mu}_t + \boldsymbol{\sigma}_t \odot \boldsymbol{\epsilon}$) isolates randomness inside external noise $\boldsymbol{\epsilon}$ so gradients flow smoothly back into $\boldsymbol{\mu}_t$ and $\boldsymbol{\sigma}_t$. For predicted distribution $q_\theta(\mathbf{z}_t \mid \mathbf{h}_t) = \mathcal{N}(\boldsymbol{\mu}_t, \operatorname{diag}(\boldsymbol{\sigma}_t^2))$ and prior $p(\mathbf{z}_t) = \mathcal{N}(\mathbf{m}_p, \sigma_p^2\mathbf{I})$, per-frame negative log-likelihood and closed-form KL divergence are:

$$\begin{aligned}
\mathcal{L}_{\mathrm{NLL}}(\mathbf{z}_t) &= -\ln \prod_{d=1}^{D} \frac{1}{\sqrt{2\pi\sigma_{t,d}^2}}\exp\!\left(-\frac{(z_{t,d} - \mu_{t,d})^2}{2\sigma_{t,d}^2}\right) = \frac{1}{2}\sum_{d=1}^{D}\left(\ln(2\pi) + \ln\sigma_{t,d}^2 + \frac{(z_{t,d} - \mu_{t,d})^2}{\sigma_{t,d}^2}\right), \\
D_{\mathrm{KL}}\!\bigl(q_\theta \,\|\, p\bigr) &= \frac{1}{2}\sum_{d=1}^{D}\left(\ln\frac{\sigma_p^2}{\sigma_{t,d}^2} + \frac{\sigma_{t,d}^2 + (\mu_{t,d} - m_{p,d})^2}{\sigma_p^2} - 1\right)
\end{aligned} \tag{17-3}$$

Here $D$ is the feature dimension and $\mathbf{m}_p, \sigma_p$ are the prior center and standard deviation. Notice that MELLE drops $\mathcal{L}_{\mathrm{NLL}}$ from its final loss below—why? Directly optimizing adaptive-variance NLL lets the model cheat on hard frames by inflating $\sigma_{t,d}^2$ to shrink the error term, producing blurry mel spectra. Instead, MELLE uses dual-branch $L_1+L_2$ regression $\mathcal{L}_{\mathrm{reg}}$ for accuracy, centers the KL prior right on ground truth ($\mathbf{m}_p = \mathbf{y}_t^{\mathrm{gt}}, \sigma_p = 1$) to lock down variance, and adds a **negative** spectral flux term $\mathcal{L}_{\mathrm{flux}}$—minimizing negative distance actively rewards departing from the previous frame $\mathbf{y}_{t-1}^{\mathrm{gt}}$ to cure copy-paste stagnation while $\mathcal{L}_{\mathrm{reg}}$ pulls $\hat{\mathbf{y}}_t$ onto the current target:

$$\begin{aligned}
\mathcal{L}_{\mathrm{MELLE}} &= \mathcal{L}_{\mathrm{reg}} + \lambda_{\mathrm{KL}}\,\mathcal{L}_{\mathrm{KL}} + \lambda_{\mathrm{flux}}\,\mathcal{L}_{\mathrm{flux}} + \lambda_{\mathrm{stop}}\,\mathcal{L}_{\mathrm{stop}}, \\
\mathcal{L}_{\mathrm{reg}} &= \sum_{t=0}^{T-1}\Big[\bigl\|\boldsymbol{\gamma}_t - \mathbf{y}_t^{\mathrm{gt}}\bigr\|_1 + \bigl\|\boldsymbol{\gamma}_t - \mathbf{y}_t^{\mathrm{gt}}\bigr\|_2^2 + \bigl\|\hat{\mathbf{y}}_t - \mathbf{y}_t^{\mathrm{gt}}\bigr\|_1 + \bigl\|\hat{\mathbf{y}}_t - \mathbf{y}_t^{\mathrm{gt}}\bigr\|_2^2\Big], \\
\mathcal{L}_{\mathrm{KL}} &= \frac{1}{2}\sum_{t=0}^{T-1}\sum_{d=1}^{D}\Big(\sigma_{t,d}^2 + \bigl(\mu_{t,d} - y_{t,d}^{\mathrm{gt}}\bigr)^2 - 1 - \ln\sigma_{t,d}^2\Big), \\
\mathcal{L}_{\mathrm{flux}} &= -\sum_{t=1}^{T-1}\bigl\|\boldsymbol{\mu}_t - \mathbf{y}_{t-1}^{\mathrm{gt}}\bigr\|_1
\end{aligned} \tag{17-4}$$

| Symbol | Role | Plain Meaning | Dimension, Unit & Range |
|---|---|---|---|
| $\mathbf{y}_t^{\mathrm{gt}},\ \boldsymbol{\gamma}_t,\ \hat{\mathbf{y}}_t$ | Input/Output | Ground-truth mel frame $t$, pre-refinement prediction, and PostNet output | $\mathbb{R}^{D}$, $t \in \{0,\dots,T-1\}$ |
| $\boldsymbol{\mu}_t,\ \boldsymbol{\sigma}_t$ | State | Predicted diagonal Gaussian mean and per-dimension std | $\mathbb{R}^{D}$, $\sigma_{t,d} > 0$ |
| $\mathcal{L}_{\mathrm{KL}}$ | Objective | Closed-form KL against target-centered prior $\mathcal{N}(\mathbf{y}_t^{\mathrm{gt}}, \mathbf{I})$ | Scalar $\ge 0$; zero iff $\boldsymbol{\mu}_t=\mathbf{y}_t^{\mathrm{gt}}, \boldsymbol{\sigma}_t=\mathbf{1}$ |
| $\mathcal{L}_{\mathrm{flux}}$ | Objective | Negative $L_1$ spectral flux encouraging $\boldsymbol{\mu}_t$ to depart from $\mathbf{y}_{t-1}^{\mathrm{gt}}$ | Scalar $\le 0$; equals `0` under frame copying |
| $\lambda_{\mathrm{KL}}, \lambda_{\mathrm{flux}}, \lambda_{\mathrm{stop}}$ | Control | Weights for KL, flux, and binary cross-entropy stop-token loss $\mathcal{L}_{\mathrm{stop}}$ | Paper: `0.1 / 0.5 / 1.0` (`E17-02`: `0.01 / 0.5`) |

> **30-Second Hand Check**: (1) **4D Gaussian NLL coordinate table**: At $\sigma=0.5$ ($\sigma^2=0.25$), the per-dim constant is $\frac{1}{2}\ln(2\pi\times 0.25) = 0.2258\ \mathrm{nats}$; plugging into Eq. `(17-3)` gives:
>
> | Dim $d$ | Target $z_{t,d}$ | Mean $\mu_{t,d}$ | Squared Err $(z_{t,d}-\mu_{t,d})^2$ | Dim NLL (`nats`) |
> |---|---:|---:|---:|---:|
> | $d=1$ | `1.2` | `1.0` | `0.04` | `0.2258 + 0.0800 = 0.3058` |
> | $d=2$ | `-0.4` | `-0.5` | `0.01` | `0.2258 + 0.0200 = 0.2458` |
> | $d=3$ | `0.8` | `0.6` | `0.04` | `0.2258 + 0.0800 = 0.3058` |
> | $d=4$ | `-0.6` | `-0.3` | `0.09` | `0.2258 + 0.1800 = 0.4058` |
>
> All four sum to $\mathbf{1.2632\ \mathrm{nats}}$ (matching isotropic $2\ln(2\pi\times 0.25) + 0.18/0.50 = 0.9032 + 0.36$ with `0.0` error).
>
> (2) **Frame copying vs. dynamic tracking (`E17-02`, $24\times 16$ evolving spectrogram)**: Setting $\boldsymbol{\mu}_t=\mathbf{y}_t^{\mathrm{gt}}, \boldsymbol{\sigma}_t=\mathbf{1}$ gives KL `0.0` (zero mean lifts KL to `4.4604`); comparing both strategies:
>
> | Prediction Strategy | Per-Frame Mean $\mathcal{L}_{\mathrm{flux}}$ | Raw Sum Flux | `E17-02` Total Loss |
> |---|---:|---:|---:|
> | Copy previous frame ($\boldsymbol{\mu}_t = \mathbf{y}_{t-1}^{\mathrm{gt}}$) | `0.0000` | `0.0000` | **`8.2835`** |
> | Dynamic target tracking | **`-3.4561`** | `-79.4897` | **`0.6200`** |

<details data-pdf-mode="open-compact"><summary>Derivation &amp; Context: MELLE Degenerate Limits, Time-Normalization Convention, and Contemporary Lineage</summary>

1. **NLL limit and normalization convention**: When $\sigma_{t,d}\equiv\sigma$, Eq. `(17-3)` collapses cleanly to $\frac{D}{2}\ln(2\pi\sigma^2)+\|\mathbf{z}_t-\boldsymbol{\mu}_t\|_2^2/(2\sigma^2)$. Leaving adaptive variance unconstrained in raw NLL lets a model inflate variance on hard frames to dodge penalties, so MELLE pairs target-centered KL with $L_1+L_2$ mel regression. Writing Eq. `(17-4)`'s regression, KL, and flux sums as $R, K, F$, the teaching kernel `melle_composite_loss` takes per-frame and per-pair means $L_{\mathrm{demo}}=(R+\lambda_{\mathrm{KL}}K)/T + \lambda_{\mathrm{flux}}F/(T-1)$, scaling the relative flux weight by $T/(T-1)$ versus the raw sum.
2. **Contemporary continuous lineage**: **Hojo-TTS-Light V2** (`arXiv:2612.20795v1`) separates frozen VAE mean encoding, stop prediction, and flow matching; MELLE's successor **FELLE** (`arXiv:2502.11128`) upgrades the Gaussian head to coarse-to-fine per-token flow matching. Related continuous diffusion and patch-diffusion systems include **DiffVoice** (`2304.11750`), **DiTTo-TTS** (`2406.11427`), **SALAD** (`2410.16048`), **DiTAR** (`2502.03930`), and cross-modal **Transfusion** (`2408.11039`).

</details>

> **Failure Boundary**: A unimodal diagonal Gaussian head still smooths over strongly multimodal expressive prosody across speakers. Without a $\sigma$-VAE noise guardrail, open-loop continuous autoregression also suffers exposure-bias drift on long utterances.

<a name="sec-17-2-2"></a>

### 17.2.2 The $\sigma$-VAE Dual-Band Shannon Corridor, Next-Token Diffusion, and VibeVoice (`arXiv:2508.19205`)

A discrete language model always emits a valid codebook entry at every step. A continuous autoregressive model behaves like **photocopying a photocopy**: a `2%` off-manifold error at step $t$ is fed right back into step $t+1$, and if the closed-loop gain exceeds `1.0`, the latent leaves the decoder manifold within tens of seconds and erupts into metallic screeching. A standard VAE chasing low reconstruction error also shrinks its posterior variance toward zero (**left cliff: variance collapse**), shaving the valid manifold into a razor edge; injecting excessive noise instead zeroes out channel SNR so the decoder ignores the latent (**right cliff: posterior collapse**). Microsoft Research's **VibeVoice** (`arXiv:2508.19205`) introduces **$\sigma$-VAE** noise injection and a `7.5 Hz` dual-stream architecture to synthesize up to 90 minutes of multi-speaker audio inside a `64k` window.

#### Core Equation 2: $\sigma$-VAE Fixed-Scale Noise Injection, 7.5 Hz Stride Chain, and Dual-Band Shannon Corridor (`E17-03`, `E17-04`)

$$\mathbf{z}_t = \boldsymbol{\mu}_\phi(\mathbf{x})_t + |\sigma| \odot \boldsymbol{\epsilon}_t, \qquad \boldsymbol{\epsilon}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{64}) \tag{17-5}$$

Here $\boldsymbol{\mu}_\phi(\mathbf{x})_t \in \mathbb{R}^{64}$ is the acoustic encoder mean, and the global or frame-level scale $\sigma \sim \mathcal{N}(0, C_\sigma^2)$ strips the encoder of its ability to collapse variance. Taking $|\sigma|$ converts signed Gaussian draws into non-negative noise amplitudes multiplied element-wise onto $\boldsymbol{\epsilon}_t$ (written $\sigma_{\mathrm{inj}}$ in fixed-scale analysis).

Why does adding noise prevent drift instead of making the latent dirtier? Think of it as fitting a damper onto a runaway photocopier: training on jittery inputs teaches the predictor not to trust tiny previous-frame errors blindly, shrinking its one-step sensitivity by the Wiener ridge factor $\gamma$. Once the contracted closed-loop gain $\lambda_{\mathrm{cl}}$ falls below `1`, small errors decay automatically back toward the manifold (full inversion and Shannon ceiling $\sigma_{\max}$ appear in §17.4.2 Eqs. `(17-26)`–`(17-27)`):

$$\gamma(\sigma_{\mathrm{inj}}) = \frac{\sigma_z^2}{\sigma_z^2 + \sigma_{\mathrm{inj}}^2}, \qquad \lambda_{\mathrm{cl}} = \gamma(\sigma_{\mathrm{inj}})\,(a + \eta) < 1 \iff \sigma_{\mathrm{inj}} > \sigma_{\min} = \sigma_z\sqrt{\max(a + \eta - 1,\, 0)}$$

where $\sigma_z^2$ is per-dim signal variance, $a$ is the 1D stationary AR coefficient, $\eta$ is open-loop OOD feedback gain, and $\sigma_{\min}$ is the stability floor. To fit 90-minute podcasts into `64k` tokens, VibeVoice's mirror-symmetric acoustic encoder/decoder (~`340M` each) uses a six-stage stride chain `[8, 5, 5, 4, 2, 2]`:

$$R_{\mathrm{VibeVoice}} = 8 \times 5 \times 5 \times 4 \times 2 \times 2 = 3{,}200 \implies f_r = \frac{24{,}000\ \mathrm{Hz}}{3{,}200} = 7.5\ \mathrm{Hz} \tag{17-6}$$

Here $R_{\mathrm{VibeVoice}}$ is the total downsampling factor and $f_r = 7.5\ \mathrm{Hz}$ (`133.33 ms/frame`, only `40,500` frames for `90 min`). Combining §17.4.2's stability lower bound $\sigma_{\min}$ and Shannon capacity upper bound $\sigma_{\max}$ cleanly reconciles $\sigma = 0.35$ and $\sigma_{\max} = 0.172$ in `fig72(b)`:

| Corridor Regime & Channel Scope | Required Rate $R_{\min}$ | Stability Floor $\sigma_{\min}$ | Shannon Ceiling $\sigma_{\max}$ | Placement & Role of $\sigma_{\mathrm{inj}}=0.35$ |
|---|---:|---:|---:|---|
| **Single-stream `1 kbps` tight band** (acoustic carries all semantics + timbre) | `1,000 bps` | `0.1414` | **`0.172`** | Only `[0.1414, 0.172]` satisfies both stability and `1 kbps` |
| **Dual-stream `500 bps` residual band** (VibeVoice parallel semantic branch) | `500 bps` (acoustic residual) | `0.1414` | **`0.393`** | **$\sigma=0.35$ carries `562.9 bps`**, squarely inside **`[0.172, 0.393]`** |
| **Posterior-collapse blur zone** (excess noise swamps signal) | `< 500 bps` | — | `> 0.393` | At $\sigma=2.0$, capacity collapses to `0.0849 bits/dim` |

| Symbol | Role | Plain Meaning | Dimension, Unit & Range |
|---|---|---|---|
| $\boldsymbol{\mu}_\phi(\mathbf{x})_t,\ \mathbf{z}_t$ | Input/Output | Acoustic encoder mean and noise-injected latent vector | $\mathbb{R}^{64}$ at $f_r = 7.5\ \mathrm{Hz}$ |
| $\sigma_{\mathrm{inj}},\ \sigma_z^2$ | Control/State | Equivalent training noise-injection std and per-dim signal variance | Baseline $\sigma_z^2 = 0.50$ ($\sigma_z \approx 0.7071$) |
| $a,\ \eta$ | State/Control | 1D stationary AR transition coefficient and open-loop OOD feedback gain | Baseline $a = 0.96,\ \eta = 0.08$ ($a + \eta = 1.04$) |
| $\gamma(\sigma_{\mathrm{inj}}),\ \lambda_{\mathrm{cl}}$ | State | Wiener ridge shrinkage $\sigma_z^2/(\sigma_z^2+\sigma_{\mathrm{inj}}^2)$ and closed-loop spectral radius | Stability requires $\lvert \lambda_{\mathrm{cl}}\rvert  < 1$ |
| $\sigma_{\min},\ \sigma_{\max}$ | Target | Lyapunov stability lower bound and Shannon capacity upper bound | Floor `0.1414`; ceiling `0.172` (`1 kbps`) / `0.393` (`500 bps`) |

> **30-Second Hand Check**: With $a=0.96, \eta=0.08$ ($a+\eta=1.04$), $\sigma_z^2=0.50$, $D=64$, and $f_r=7.5\ \mathrm{Hz}$, the stability floor is $\sigma_{\min}=\sqrt{0.50\times 0.04}=\mathbf{0.1414}$. The table below compares four $\sigma_{\mathrm{inj}}$ regimes across ridge shrinkage, stability, and acoustic bitrate ($240\log_2(1+0.50/\sigma_{\mathrm{inj}}^2)$):
>
> | Noise Scale $\sigma_{\mathrm{inj}}$ | Shrinkage $\gamma$ | Closed-Loop $\lambda_{\mathrm{cl}}$ | 120-Step Rollout / `E17-03` RMS | Acoustic Bitrate | Regime Verdict |
> |---|---:|---:|---|---:|---|
> | `0.00` (no noise) | `1.0000` | `1.0400 > 1` | `110.7×` growth / RMS **`12.62`** | Unbounded | Left cliff: diverges |
> | `0.10` (under-noised) | `0.9804` | `1.0196 > 1` | `10.3×` growth / drifts | `1,361.4 bps` | Below `0.1414`; unstable |
> | **`0.35` (steady)** | **`0.8032`** | **`0.8353 < 1`** | RMS **`0.0944`** (`133.7×` lower) | **`562.9 bps`** | Dual band `[0.172, 0.393]` |
> | `2.00` (over-noised) | `0.1111` | `0.1156 < 1` | Bounded yet signal swamped | **`40.8 bps`** | Right cliff: collapse |

<details data-pdf-mode="open-compact"><summary>Derivation &amp; Proof: Wiener Ridge Shrinkage, 64k Duration Ledger, and Feedback Coupling Assumption</summary>

1. **Ridge shrinkage derivation**: With innovation variance $\sigma_u^2=(1-a^2)\sigma_z^2=0.0392$, minimizing $\mathcal{L}(w)=\mathbb{E}[(z_{t+1}-w(z_t+\epsilon))^2]=(a-w)^2\sigma_z^2+w^2\sigma_{\mathrm{inj}}^2+\sigma_u^2$ over $w$ yields $w^* = a\,\sigma_z^2/(\sigma_z^2+\sigma_{\mathrm{inj}}^2) = a\,\gamma(\sigma_{\mathrm{inj}})$. At $\sigma_{\mathrm{inj}}=0.35$, $w^*=0.77108$; even if OOD feedback $\eta$ does not shrink alongside $w^*$, the closed-loop gain $w^*+\eta\approx 0.85108$ still stays strictly below `1`.
2. **64k context duration ledger (`E17-04`)**: Reserving `20%` of `65,536` slots for text leaves `52,428` audio slots. VibeVoice at `7.5 Hz` reaches **`116.51 min`**, a `12.5 Hz` single stream reaches **`69.90 min`**, while flattened 8-codebook `50 Hz` EnCodec (`400 tok/s`) stalls at **`2.18 min`**—over a **`53×`** horizon gap.

</details>

> **Failure Boundary**: Raising $\sigma_{\mathrm{inj}}$ to `0.35` in a single-stream continuous encoder without a parallel semantic branch drops acoustic capacity to `562.9 bps`, causing slurred consonants and dropped words. Match $\sigma_{\mathrm{inj}}$ to the single-stream band `[0.1414, 0.172]` or the dual-stream residual band `[0.172, 0.393]` accordingly.

> **Listen-First Box 17-B `[Real-Speech Derived]`: Exposure-Bias Drift After `1.28 s` vs. $\sigma$-VAE Stability (Shared Gain `1.0752`)**
>
> Both clips share the same real English male speech master (`en_male_clean.wav`) and open-loop continuous AR initial step noise mapped onto the 25 Hz STFT grid (with soft clipping and distinct seeds; metrics below reflect the full processed pair).
>
> | Audition Clip | Key Timestamps & Perceptual Shift | First / Second-Half RMSE | Core Physical Mechanism |
> |---|---|---:|---|
> | [`ch16_cont_ar_drift_no_sigma.wav`](../codes/chapters/ch16/audio/ch16_cont_ar_drift_no_sigma.wav) | `0.00–1.28 s` intelligible → `1.28–2.56 s` formant drift & metallic artifacts | `1.1080` / **`3.4827`** | No $\sigma$-VAE ($\lambda_{\mathrm{cl}}=1.07$, full `2.5970`): photocopy error grows each frame |
> | [`ch16_cont_ar_sigma_vae_stable.wav`](../codes/chapters/ch16/audio/ch16_cont_ar_sigma_vae_stable.wav) | Locks original male voice throughout (compare late half `1.28–2.56 s`) | Full `0.2910` / 2nd half **`0.3161`** | $\sigma=0.40$ pulls $\lambda_{\mathrm{cl}}$ to `0.9224`, cutting late distortion **`11.02×`** |

![Figure 72: Continuous Latent AR Exposure-Bias Drift and σ-VAE Noise-Injection Stability Window — Left: No-Noise, Under-Noised, and σ=0.35 Steady Convergence (134× Error Reduction); Right: Unstable Zone, Single-Stream 1 kbps Tight Band, Dual-Stream 500 bps Residual Band, and Posterior-Collapse Zone](../figures_en/fig72_ch15_sigma_vae_posterior.png)

Read **Figure 72** from `(a)` to `(b)` to verify the dual-band corridor and error suppression:

- **Left panel `(a)` (log vertical axis; lower is more stable)**: Without $\sigma$-VAE ($\lambda_{\mathrm{cl}}=1.04$, red) or with insufficient noise ($\sigma=0.10 < 0.1414$, dashed yellow), error explodes exponentially over 120 steps, sending the red terminal RMS to **`12.62`** (exact `12.6183`). Setting $\sigma=0.35$ (solid teal, $\lambda_{\mathrm{cl}}=0.8353$) holds terminal RMS at **`0.0944`**—a **`133.7×`** reduction (rounded to `134×` in the plot).
- **Right panel `(b)` (dual-band Shannon corridor)**: The blue curve (left axis) plots spectral radius $\lambda_{\mathrm{cl}}(\sigma)$, crossing the `1.0` instability line at red dotted $\sigma_{\min}=0.1414$; purple (right axis) tracks reconstruction MSE. Dark teal **`[0.1414, 0.172]`** marks the single-stream `1 kbps` tight band, whereas light blue **`[0.172, 0.393]`** marks VibeVoice's dual-stream `500 bps` acoustic residual band—green dot $\sigma=0.35$ sits right inside it at `562.9 bps`, with lexical structure carried by the parallel `340M` semantic encoder. Beyond `0.393`, the beige zone signals posterior collapse.

#### Core Equation 3: VibeVoice Next-Token Diffusion Head (NTD)

To sample multimodal acoustic distributions from each backbone hidden state, VibeVoice sums its acoustic $\sigma$-VAE and bottleneck-free ASR semantic encoder (~`340M` each) into a Qwen2.5 (`1.5B / 7B`) backbone, then jointly trains a 4-layer lightweight diffusion head (~`123M` main, ~`40M` streaming) with DDPM noise-prediction loss. To avoid symbol collision with flow-matching time $\tau$ in §17.2.3, we denote DDPM diffusion time here as $\tau_{\mathrm{ddpm}}$:

$$\mathcal{L}_{\mathrm{NTD}}(\theta, \psi) = \mathbb{E}_{t,\, \tau_{\mathrm{ddpm}},\, \boldsymbol{\epsilon}}\!\left[\Big\|\boldsymbol{\epsilon}_\psi\!\bigl(\sqrt{\bar{\alpha}_{\tau_{\mathrm{ddpm}}}}\,\mathbf{z}_t + \sqrt{1 - \bar{\alpha}_{\tau_{\mathrm{ddpm}}}}\,\boldsymbol{\epsilon},\; \tau_{\mathrm{ddpm}},\; \mathbf{h}_t\bigr) - \boldsymbol{\epsilon}\Big\|_2^2\right] \tag{17-7}$$

Square-root weights preserve unit total variance ($\bar{\alpha}_{\tau_{\mathrm{ddpm}}} + (1-\bar{\alpha}_{\tau_{\mathrm{ddpm}}}) = 1$), while **AdaLN** (Adaptive Layer Normalization) uses $\mathbf{h}_t$ to dynamically modulate each diffusion block's scale and shift. Note the polarity: DDPM sets $\tau_{\mathrm{ddpm}}=0$ as clean and $\tau_{\mathrm{ddpm}}=1$ as pure noise (denoising $1\to 0$), opposite to §17.2.3's OT-CFM flow time $\tau: 0(\text{noise})\to 1(\text{clean})$.

| Symbol | Role | Plain Meaning | Dimension, Unit & Range |
|---|---|---|---|
| $\mathbf{z}_t,\ \mathbf{h}_t$ | Target/Cond | 64D continuous acoustic target at frame $t$ and Qwen2.5 context hidden state | $\mathbf{z}_t\in\mathbb{R}^{64}$, modulates head via AdaLN |
| $\tau_{\mathrm{ddpm}},\ \bar{\alpha}_{\tau_{\mathrm{ddpm}}}$ | Control | Continuous DDPM noise time (`0` clean, `1` pure noise) and cumulative SNR factor | $\tau_{\mathrm{ddpm}}\in[0, 1]$, $\bar{\alpha}_{\tau_{\mathrm{ddpm}}}$ falls `1 → 0` |
| $\boldsymbol{\epsilon},\ \boldsymbol{\epsilon}_\psi$ | Noise/Net | Standard Gaussian noise and 4-layer noise-prediction head with parameters $\psi$ | $\boldsymbol{\epsilon}\sim\mathcal{N}(\mathbf{0}, \mathbf{I}_{64})$, `123M` main / `40M` realtime |
| $\mathcal{L}_{\mathrm{NTD}}$ | Objective | Joint MSE noise-prediction objective over backbone $\theta$ and diffusion head $\psi$ | Paired with DPM-Solver + CFG at inference |

> **30-Second Hand Check**: At `7.5 Hz` (`133.33 ms/frame` budget), suppose one pass of the 4-layer diffusion head takes `1.8 ms`. Running 10 DPM-Solver steps with CFG (`20` NFE) costs `36.0 ms` in the head plus `15 ms` in the backbone = `51.0 ms/frame` ($\mathrm{RTF} = 51.0 / 133.33 \approx \mathbf{0.3825}$), comfortably real-time on GPU. On a single laptop CPU core, however, each forward pass runs an order of magnitude slower, causing multi-step NFE to blow past the `133.33 ms` real-time wall.

<details data-pdf-mode="open-compact"><summary>Repository Lineage Note: September 2025 Podcast Withdrawal and Pivot to Realtime-0.5B and VibeVoice-ASR</summary>

In September 2025, Microsoft withdrew the original long-form multi-speaker podcast repository and weights such as `VibeVoice-Large` after out-of-scope deepfake misuse emerged in the community. Development subsequently pivoted to two tighter, practical lines: **`VibeVoice-Realtime-0.5B`**, a single-speaker low-latency streaming model using interleaved windows and a compact diffusion head (~`300 ms` first-audio latency), and **`VibeVoice-ASR`** (`arXiv:2601.18184`), which reuses the `7.5 Hz` continuous latent representation for hour-scale multi-speaker transcription and diarization. Architecturally, the original technical report (`arXiv:2508.19205`) remains the textbook blueprint for $\sigma$-VAE stability and `7.5 Hz` dual-stream design.

</details>

> **Failure Boundary**: Original VibeVoice multi-speaker podcast weights were withdrawn in 2025-09 and cannot serve as a commercial base. Real-time interactive products should evaluate `VibeVoice-Realtime-0.5B` or the 1-step distilled architectures below, as multi-step NTD heads struggle to sustain $\mathrm{RTF} < 1$ on pure CPU at higher frame rates.

<a name="sec-17-2-3"></a>

### 17.2.3 Kyutai CALM / Pocket-TTS, AudioCALM, and MingTok-Audio (`2509.06926`, `2505.18825`, `2511.05516`)

Running 10–20 ODE steps per frame works easily on GPUs but hits an NFE wall on laptop CPUs. Kyutai's **CALM (Continuous Audio Language Models, `arXiv:2509.06926`)** and its 100M edge variant **Pocket-TTS** strip Split-RVQ out of Chapter 3's Mimi to form a continuous Mimi-VAE (`24 kHz → 12.5 Hz`, `32D` for speech; `25 Hz`, `128D` for music). Building on stochastic-interpolant flow-map theory (`2406.07507`) and **Lagrangian Self-Distillation (LSD, `arXiv:2505.18825`)**, CALM collapses a curved multi-step ODE into a **1-step MLP flow-map head**.

> **Acronym Disambiguation: Audio CALM / AudioCALM vs. Text Language Model CALM**
>
> At least three distinct literature lines share the `CALM` acronym—always distinguish them during model selection:
>
> - **Kyutai CALM (`arXiv:2509.06926`)**: This section's primary architecture—continuous Mimi-VAE plus a 1-step LSD flow-map head for speech and music, powering edge `Pocket-TTS` (gated CC-BY-4.0 weights).
> - **AudioCALM (`arXiv:2606.23080`, 2026)**: A continuous autoregressive framework for **general audio generation** (unifying speech, environmental SFX, and music) using a block-causal AR-Flow backbone, asymmetric modality MoE, and a lightweight flow-matching head to predict continuous audio latents end-to-end.
> - **Text LLM CALM**: Refers to pure-text Continuous Autoregressive Language Models (predicting continuous vector chunks to reduce decoding steps) as well as earlier Confident Adaptive Language Modeling (early-exit decoding), both outside audio latent codec modeling.

Real denoising paths curve like mountain switchbacks: 1-step Euler looks only at the initial steering angle and flies off the bend, whereas LSD learns the direct chord from start to target. A 2D spiral flow shows this overshoot cleanly (`E17-05`):

$$\mathbf{x}(\tau) = \mathbf{z}_t + (1 - \tau)\,\mathbf{R}(\omega\tau)\,(\mathbf{x}_0 - \mathbf{z}_t), \qquad \tau \in [0, 1] \tag{17-8}$$

Here $\mathbf{x}_0$ is the noise start ($\tau=0$), $\mathbf{z}_t$ is the clean target latent ($\tau=1$), and $\mathbf{R}(\omega\tau)$ is a 2D rotation matrix at angular rate $\omega$. Before fitting the 1-step flow head, CALM trains its RVQ-free continuous Mimi-VAE (keeping causal SEANet and embedded causal Transformer layers) with five losses to produce clean targets $\mathbf{z}_t$:

$$\mathcal{L}_{\mathrm{VAE}} = \lambda_t \mathcal{L}_t(\mathbf{x}, \hat{\mathbf{x}}) + \lambda_f \mathcal{L}_f(\mathbf{x}, \hat{\mathbf{x}}) + \lambda_{\mathrm{adv}}\mathcal{L}_{\mathrm{adv}}(\hat{\mathbf{x}}) + \lambda_{\mathrm{feat}}\mathcal{L}_{\mathrm{feat}}(\mathbf{x}, \hat{\mathbf{x}}) + \lambda_{\mathrm{KL}}\mathcal{L}_{\mathrm{KL}} \tag{17-9}$$

Here $\mathbf{x}, \hat{\mathbf{x}}$ are reference and reconstructed waveforms, with time-domain $\mathcal{L}_t$, multi-resolution spectral $\mathcal{L}_f$, adversarial Hinge $\mathcal{L}_{\mathrm{adv}}$, feature-matching $\mathcal{L}_{\mathrm{feat}}$, and light $\mathcal{L}_{\mathrm{KL}}$ balanced by $\lambda_t, \lambda_f, \lambda_{\mathrm{adv}}, \lambda_{\mathrm{feat}}, \lambda_{\mathrm{KL}}$. Connecting to [Chapter 14 §14.4](14_streaming-serving-edge.md#sec-14-4), unlike MeanFlow (which needs costly Jacobian-vector products, JVP, to differentiate along tangent vectors), **LSD** directly parameterizes a two-time flow map $f_\phi$ between any $(\tau_{\mathrm{src}}, \tau_{\mathrm{dst}})$ subject to two equations:

$$\begin{aligned}
f_\phi\!\Big(f_\phi(\mathbf{x}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{mid}}, \mathbf{h}_t),\; \tau_{\mathrm{mid}}, \tau_{\mathrm{dst}}, \mathbf{h}_t\Big) &= f_\phi(\mathbf{x}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}, \mathbf{h}_t), \\
\frac{\partial}{\partial \tau_{\mathrm{dst}}}\, f_\phi(\mathbf{x}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}, \mathbf{h}_t) &= \mathbf{b}_{\tau_{\mathrm{dst}}}\!\bigl(f_\phi(\mathbf{x}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}, \mathbf{h}_t),\; \mathbf{h}_t\bigr)
\end{aligned} \tag{17-10}$$

Here $\tau_{\mathrm{src}}, \tau_{\mathrm{mid}}, \tau_{\mathrm{dst}} \in [0, 1]$ are continuous flow times (`0` pure noise, `1` clean target) and $\mathbf{b}_{\tau_{\mathrm{dst}}}$ is the conditional velocity field. Line 1 enforces "connecting flights match direct flights" (semigroup consistency). **Why is line 2 essential?** Without it, a trivial all-zero network $f_\phi\equiv\mathbf{0}$ satisfies line 1 effortlessly; line 2 pins the endpoint tangent velocity onto the true flow field $\mathbf{b}_{\tau_{\mathrm{dst}}}$—differentiating a moving particle with respect to destination time is precisely the "Lagrangian" perspective from fluid mechanics. After self-distillation converges, inference draws one **temperature-scaled Gaussian prior** and outputs the continuous latent in 1 NFE:

$$\hat{\mathbf{z}}_t = f_\phi\bigl(\boldsymbol{\epsilon}',\; \tau_{\mathrm{src}} = 0,\; \tau_{\mathrm{dst}} = 1,\; \mathbf{h}_t\bigr), \qquad \boldsymbol{\epsilon}' \sim \mathcal{N}\!\bigl(\mathbf{0},\; T_{\mathrm{temp}}\,\mathbf{I}\bigr) \tag{17-11}$$

| Symbol | Role | Plain Meaning | Dimension, Unit & Range |
|---|---|---|---|
| $f_\phi(\cdot, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}, \mathbf{h}_t)$ | Network | Lightweight MLP two-time flow-map head with parameters $\phi$ | Inference fixes $\tau_{\mathrm{src}}=0 \to \tau_{\mathrm{dst}}=1$ (1 NFE) |
| $\mathbf{b}_{\tau_{\mathrm{dst}}}(\cdot, \mathbf{h}_t)$ | State | Instantaneous conditional velocity field at destination time | Recovers velocity exactly on boundary $\tau_{\mathrm{src}}=\tau_{\mathrm{dst}}$ |
| $\boldsymbol{\epsilon}',\ T_{\mathrm{temp}}$ | Control | Temperature-scaled Gaussian prior noise and temperature scalar | $T_{\mathrm{temp}} > 0$; `0.7` gently contracts sampling variance |
| $\hat{\mathbf{z}}_t$ | Target | Single-step generated continuous acoustic latent frame | Speech $\mathbb{R}^{32}$ (`12.5 Hz`); music $\mathbb{R}^{128}$ (`25 Hz`) |

> **30-Second Hand Check**: (1) **Spiral product-rule derivative**: Setting target $[0,0]^\top$, start $[1,0]^\top$, and $\omega=\pi/2$ gives $\mathbf{x}(\tau)=(1-\tau)[\cos(\omega\tau),\,\sin(\omega\tau)]^\top$. Differentiating by the product rule yields $\mathbf{x}'(\tau) = -[\cos(\omega\tau),\,\sin(\omega\tau)]^\top + (1-\tau)\omega[-\sin(\omega\tau),\,\cos(\omega\tau)]^\top$, so at $\tau=0$, $\mathbf{x}'(0)=[-1,0]^\top+[0,+\pi/2]^\top=[-1,+\pi/2]^\top$. One-step Euler flies to $[0, +1.57]^\top$ (error **`1.57`**), whereas LSD lands on $[0,0]^\top$ (`0.0` error).
>
> (2) **`12.5 Hz` (`80 ms/frame`) laptop CPU latency ledger (`E17-06`, `11.0 ms` backbone, `2.0 ms/pass` head)**:
>
> | Sampling Head | NFE/Frame | Backbone / Head Time | Total Frame Time | RTF (`80 ms` frame) | Real-Time Speed |
> |---|---:|---|---:|---:|---:|
> | 16-step CFG flow matching | `32` | `11.0 / 64.0 ms` | `75.0 ms` | `0.9375` | `1.07×` (near wall) |
> | **LSD 1-step flow map** | **`1`** | `11.0 / 2.0 ms` | **`13.0 ms`** | **`0.1625`** | **`6.154×`** (`5.769×` faster) |
>
> At $T_{\mathrm{temp}}=0.7$, prior standard deviation is $\sqrt{0.7}\approx\mathbf{0.8367}$.

Beyond CALM and AudioCALM, Ant Group's open-source **MingTok-Audio** (`arXiv:2511.05516`, Apache-2.0) explores a `50 Hz` VQ-free unified continuous audio representation. On Seed-TTS-Eval reconstruction it achieves EN PESQ `4.04` / ZH PESQ `4.21`, STOI `0.98`, and SIM `0.96`; plugged into TTS it reaches EN WER `1.54%` (`SIM-o 0.68`) and ZH CER `1.04%` (`SIM-o 0.75`), demonstrating that one continuous representation can serve both understanding and generation.

<details data-pdf-mode="open-compact"><summary>Derivation &amp; Proof: 4D Spiral Flow Accuracy Ladder (E17-05) and Zero-Temperature Limit</summary>

1. **4D spiral flow comparison (`E17-05`)**: On a curved $\omega=2.4\ \mathrm{rad}$ flow, 1-step Euler suffers **`8.0829`** error, 4-step Euler **`1.3596`**, 16-step Euler `0.0408`, and 16-step midpoint `0.0153`. Meanwhile, LSD records **`0.0`** semigroup error, **`1.41e-10`** central-difference Lagrangian PDE residual, and **`0.0`** single-step error.
2. **Zero-temperature limit**: Setting $\tau_{\mathrm{mid}}=\tau_{\mathrm{src}}$ in Eq. `(17-10)` yields the identity map. In Eq. `(17-11)`, for fixed $\mathbf{h}_t$ and continuous $f_\phi$, letting $T_{\mathrm{temp}}\to 0^+$ concentrates output in probability at the deterministic point $f_\phi(\mathbf{0}, 0, 1, \mathbf{h}_t)$—yet because a nonlinear flow map warps local Jacobian determinants, this point need not equal the conditional mode.

</details>

> **Failure Boundary**: LSD depends on stable teacher velocity fields or self-distillation coverage; under-trained step pairs can produce subtle metallic smoothing on out-of-distribution emotions or rare voices. Furthermore, a symmetric `24 kHz` Mimi-VAE still cannot emit native `48 kHz` studio full-band audio.

<a name="sec-17-2-4"></a>

### 17.2.4 OpenBMB VoxCPM2 (`arXiv:2606.06928`) and Same-Protocol Seed-TTS-Eval Comparison

Most open speech corpora and user microphones sample at `16 kHz` (`8 kHz` Nyquist bandwidth), while audiobooks and high-fidelity assistants expect `48 kHz` studio bandwidth (`24 kHz` Nyquist). OpenBMB and Tsinghua University's open-source **VoxCPM2** (`arXiv:2606.06928`, Apache-2.0) introduces an **asymmetric AudioVAE V2**: its causal encoder uses strides `[2, 5, 8, 8]` ($R_{\mathrm{enc}} = 640$) to map `16 kHz` audio into `25 Hz`, `64D` continuous latents, while its causal decoder uses 3× deeper strides `[8, 6, 5, 2, 2, 2]` ($R_{\mathrm{dec}} = 1{,}920$) to reconstruct native `48 kHz` waveforms directly (`E17-07`):

$$\rho_{\mathrm{asym}} = \frac{R_{\mathrm{dec}}}{R_{\mathrm{enc}}} = \frac{1{,}920}{640} = 3.0, \qquad \Delta f_{\mathrm{Nyquist}} = \frac{f_{s,\mathrm{out}} - f_{s,\mathrm{in}}}{2} = 24.0 - 8.0 = +16.0\ \mathrm{kHz} \tag{17-12}$$

Here $\rho_{\mathrm{asym}}$ is the asymmetric super-resolution factor and $\Delta f_{\mathrm{Nyquist}}$ is the one-sided Nyquist bandwidth gain. Why does a tokenizer-free continuous model insert a `512×9` semi-discrete FSQ bottleneck in the middle? Pure continuous vectors fed into deep language models easily drift off-script; VoxCPM2 uses semi-discrete FSQ first to distill a crisp semantic skeleton, then lets continuous `RALM + LocDiT` restore `48 kHz` timbre and breathiness.

For a `4 s` input, tensors flow as `16 kHz [64000]` → AudioVAE V2 `[100, 64]` → `LocEnc` packing $P=4$ frames into `[25, 256]` (`6.25 Hz`) → `TSLM` with 512D 9-level semi-discrete FSQ → `RALM` + `LocDiT` restoring `[100, 64]` → `48 kHz [192000]`. FSQ quantizes via $\mathbf{q}=\operatorname{round}(4\tanh(\mathbf{W}_{\mathrm{fsq}}\mathbf{h}))$: because $4\tanh(\cdot)\in(-4,4)$, rounding lands on `{-4, -3, -2, -1, 0, +1, +2, +3, +4}`—exactly **9 integer levels** (including `0`), giving $512\log_2 9 \approx \mathbf{1{,}623.0\ \mathrm{bits/patch}}$. Streaming `25` frames (`1 s`) emits `6` patches and buffers `1` frame, whereas chunked termination pads `3` frames into `7` patches and trims back to exact length.

| Module Stage | Verified Architecture Spec | Rate / Shape | Mathematical Role & Information Flow |
|---|---|---|---|
| **1. `LocEnc`** | Local patch size $P = 4$ continuous latent frames | `25 Hz → 6.25 Hz` (`160 ms/patch`) | Packs $4\times 64$ frames, shortening backbone sequence `4×` |
| **2. `TSLM` + Semi-Discrete FSQ** | MiniCPM-4 (28L, $d=2048$, LongRoPE 32k) + 512D 9-level FSQ | `6.25 Hz` interleaved with text | Filters pure semantic skeleton via integer grid `{-4..+4}` |
| **3. `RALM`** | 8-layer Transformer (deepened from 6L in 1.x) | `6.25 Hz` | Fuses FSQ semantic skeleton with past continuous patches for timbre/prosody |
| **4. `LocDiT`** | 12-layer DiT ($d = 1024$) | Emits $P = 4$ frames in $\mathbb{R}^{64}$ per patch | Log-normal time-sampled CFM (focuses training on mid-noise steps); Euler + CFG (~`2.0`) |

Following our book's eight-element evaluation protocol (see [Chapter 15 §15.4](15_evaluation-benchmarks-selection.md#sec-15-4) and [`HB-06 §2.3`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)), the table below compares verified public Seed-TTS-Eval numbers (`test-en` via `Whisper-large-v3`, `test-zh/hard` via `Paraformer-zh`, `SIM-o` as WavLM cosine against raw prompt):

| Model (Scale & Paradigm) | `test-en` WER (%) $\downarrow$ / `SIM-o` $\uparrow$ | `test-zh` CER (%) $\downarrow$ / `SIM-o` $\uparrow$ | `test-hard` CER (%) $\downarrow$ | Primary Source |
|---|---|---|---|---|
| **Human Reference (Ground Truth)** | `2.14` / `0.734` | `1.26` / `0.755` | — | Official Seed-TTS-Eval baseline |
| **VoxCPM2** (2.0B · 48 kHz asymmetric VAE + LocDiT) | `1.84` / **`0.753`** | `0.97` / **`0.795`** | `8.13` | `arXiv:2606.06928` |
| **MingTok-Audio-TTS** (50 Hz continuous unified) | `1.54` / `0.68` | `1.04` / `0.75` | — | `arXiv:2511.05516` Table 3 |
| **Chatterbox-Flash** (0.5B · PMI 8-step block diffusion) | `1.96` / `0.704` | — | — | `arXiv:2605.30748` Tables 1–2 |
| **VibeVoice-1.5B** (1.5B · 7.5 Hz $\sigma$-VAE + NTD) | `3.04` / `0.689` | `1.16` / `0.744` | — | `arXiv:2508.19205` Table 2 |
| **Qwen3-TTS-12Hz-1.7B** (1.7B · 12.5 Hz multi-codebook) | **`1.24`** / see cross-lingual | `0.77` / see cross-lingual | — | `arXiv:2601.15621` Table 5 |
| **CosyVoice 3-1.5B RL** (1.5B · discrete FSQ + flow RL) | `1.45` / `0.695` | **`0.71`** / `0.775` | **`5.66`** | `arXiv:2505.17589` Table 4 |
| **F5-TTS** (0.3B · non-AR OT-CFM DiT) | `1.83` / `0.647` | `1.56` / `0.741` | `8.67` | `arXiv:2601.15621` Table 5 |

> **Cross-Report Protocol & Failure Boundary**: Objective `WER / SIM-o` are proxy metrics subject to minor ASR text-normalization differences across repositories and never substitute for human blind listening. VoxCPM2 matches or surpasses human reference `SIM-o` (`0.795 / 0.753`) with native `48 kHz` output, yet asymmetric `16 → 48 kHz` upsampling is generative prior hallucination rather than physical bandwidth recovery—it cannot guarantee faithful reconstruction of out-of-distribution instrument overtones or industrial acoustic fingerprints.

---

<a name="sec-17-3"></a>

## 17.3 Absorbing-Mask Discrete Diffusion, Block Diffusion, and VRPO Alignment

Where §17.2 removes the "discrete token" premise, this section removes the "strictly left-to-right autoregressive" premise. Speech carries bidirectional dependencies—a rising sentence-final tone shifts early stress, and in-place word replacement must match coarticulation on both sides. Before deriving any equation, lock in one critical polarity rule:

> **Three-Way Time-Axis Polarity Warning: Keep This Chapter's Three Time Variables Distinct**
>
> - **§17.2.2 VibeVoice Continuous DDPM ($\tau_{\mathrm{ddpm}}$)**: $\tau_{\mathrm{ddpm}} = 0$ is clean and $\tau_{\mathrm{ddpm}} = 1$ is pure noise; **reverse denoising runs backward $\tau_{\mathrm{ddpm}}: 1 \to 0$**.
> - **Chapter 5 OT-CFM & §17.2.3 LSD Flow Matching ($\tau$)**: $\tau = 0$ is pure noise and $\tau = 1$ is clean data; **ODE inference advances forward $\tau: 0 \to 1$**.
> - **This Section's Absorbing-Mask Discrete Diffusion ($\tau_{\mathrm{mask}}$)**: $\tau_{\mathrm{mask}} = 0$ is clean tokens and $\tau_{\mathrm{mask}} = 1$ is all-`[M]`, with survival probability $\bar{\alpha}_{\tau_{\mathrm{mask}}}$ falling from `1` to `0`; **reverse unmasking runs backward $\tau_{\mathrm{mask}}: 1.0 \to 0.0$**, consistent with [Appendix A §21.4.3](21_appendix-symbols-math.md#sec-21-4-3) and [Appendix C §23.2](23_appendix-advanced-math.md#sec-23-2).

![Figure 17-SVG: Absorbing-Mask Diffusion 4-Token Blindfolded Fill-in-the-Blank Balance Scale and Reversed Time-Axis Comparison](../figures_en/svg/svg_ch17_masked_diff_balance.svg)

Read **Figure 17-SVG** across its top and bottom panels:

- **Top panel `(a)` (How the 4-token balance scale levels out)**: With per-token bare entropy $\ln 2 \approx 0.6931\ \mathrm{nats}$, the light-mask pan (`1` masked token at $\tau_{\mathrm{mask}}=0.25$, `"It will [M] today"`) incurs only `0.6931 nats` bare cross-entropy, which the ELBO weight $1/\tau_{\mathrm{mask}} = 4.0$ scales up to `2.7726 nats`. The heavy-mask pan (`3` masked tokens at $\tau_{\mathrm{mask}}=0.75$, `"It [M] [M] [M]"`) incurs `2.0794 nats`, which weight `1.3333` scales down to the exact same `2.7726 nats`—keeping the fulcrum perfectly level via $\tau_{\mathrm{mask}}\cdot(1/\tau_{\mathrm{mask}})\equiv 1$.
- **Bottom panel `(b)` (Why the two time axes run opposite)**: Discrete masked diffusion runs clean at $\tau_{\mathrm{mask}}=0$ to all-`[M]` at $\tau_{\mathrm{mask}}=1$, unmasking backward $\tau_{\mathrm{mask}}: 1 \to 0$; continuous OT-CFM runs pure Gaussian noise at $\tau=0$ to clean audio at $\tau=1$, integrating forward $\tau: 0 \to 1$ (linear vs. cosine schedules appear in **Figure 73(b)**).

Viewed across the broader foundation-model landscape, audio discrete diffusion is part of a wider non-autoregressive wave. In text and code, industrial discrete diffusion LMs (dLLMs)—including Inception Labs' **Mercury**, ByteDance's **Seed Diffusion**, and Google DeepMind's **Gemini Diffusion**—use block-parallel refinement to push throughput past a thousand tokens per second. In vision-language modeling, **LLaDA-V** applies bidirectional diffusion instruction tuning, while **D-AR** (Diffusion via Autoregressive Models) recasts diffusion steps back into standard autoregressive sequences. **DIFFA-2, LLaDA-TTS, OmniVoice, Chatterbox-Flash, and Omni-Diffusion** bring this parallel generation wave directly into speech and omni-modal audio.

<a name="sec-17-3-1"></a>

### 17.3.1 Absorbing `[MASK]` Forward Corruption, the Blindfolded-Cloze Balance, and Confidence Remasking

An autoregressive model speaks like a typewriter, forced to commit slot 1 through slot $L$ strictly in order. Absorbing-mask discrete diffusion works like a jigsaw puzzle or blindfolded cloze test: during training, random tokens are blacked out into absorbing state `[M]` according to $\tau_{\mathrm{mask}}$ (once masked, never unmasked forward) while a bidirectional Transformer predicts the originals from visible context. At inference, starting from an all-`[M]` canvas, one forward pass scores every masked slot in parallel, locks in the highest-confidence (or lowest-entropy) anchors first, and uses those newly revealed neighbors to resolve ambiguous transitions in later rounds.

#### Core Equation 4: Absorbing Forward Kernel and Continuous-Time Weighted ELBO Balance (`E17-08`; Proof in [Appendix C §23.2](23_appendix-advanced-math.md#sec-23-2))

Let clean discrete sequence $\mathbf{x}_0 = (x_{0,1}, \dots, x_{0,L}) \in \mathcal{V}^L$ sit over extended vocabulary $\mathcal{V}_{\mathrm{M}} = \mathcal{V}\cup\{[\mathrm{M}]\}$. The coordinate-wise independent absorbing forward marginal is:

$$q(\mathbf{x}_{\tau_{\mathrm{mask}}} \mid \mathbf{x}_0) = \prod_{i=1}^{L} q(x_{\tau_{\mathrm{mask}},i} \mid x_{0,i}), \qquad q(x_{\tau_{\mathrm{mask}},i} \mid x_{0,i}) = \bar{\alpha}_{\tau_{\mathrm{mask}}}\,\delta_{x_{\tau_{\mathrm{mask}},i},\, x_{0,i}} + (1 - \bar{\alpha}_{\tau_{\mathrm{mask}}})\,\delta_{x_{\tau_{\mathrm{mask}},i},\, [\mathrm{M}]} \tag{17-13}$$

Here $\bar{\alpha}_{\tau_{\mathrm{mask}}} \in [0, 1]$ is the original-token survival probability at time $\tau_{\mathrm{mask}}$ ($1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}$ is the mask probability) and $\delta_{a,b}$ is the Kronecker delta. For conditional generation, split the sequence into an unmasked prompt $\mathbf{p}_0$ and target response $\mathbf{r}_0 \in \mathcal{V}^{L'}$; the Rao-Blackwellized continuous-time negative ELBO derived in **MDLM** (`arXiv:2406.07524`, Apache-2.0)—whose linear case powers **LLaDA** (`arXiv:2502.09992`)—reduces to weighted masked cross-entropy:

$$\mathcal{L}_{\mathrm{MDM}}(\theta) = -\mathbb{E}_{\tau_{\mathrm{mask}} \sim \mathcal{U}(0,1],\, (\mathbf{p}_0, \mathbf{r}_0),\, \mathbf{r}_{\tau_{\mathrm{mask}}} \sim q(\cdot \mid \mathbf{r}_0)}\!\left[\frac{-\bar{\alpha}'_{\tau_{\mathrm{mask}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}}\sum_{i=1}^{L'} \mathbb{I}\!\bigl[r_{\tau_{\mathrm{mask}},i} = [\mathrm{M}]\bigr]\,\ln p_\theta\!\bigl(r_{0,i} \mid \mathbf{p}_0, \mathbf{r}_{\tau_{\mathrm{mask}}}\bigr)\right] \tag{17-14}$$

Physically, the weight $w(\tau_{\mathrm{mask}})=\frac{-\bar{\alpha}'_{\tau_{\mathrm{mask}}}}{1-\bar{\alpha}_{\tau_{\mathrm{mask}}}}$ divides the instantaneous unmasking rate ($-\bar{\alpha}'$) by the remaining masked fraction ($1-\bar{\alpha}$)—making it the exact **conditional hazard rate** that any still-masked slot reveals in the next instant.

| Symbol | Role | Plain Meaning | Dimension, Unit & Range |
|---|---|---|---|
| $\tau_{\mathrm{mask}},\ \bar{\alpha}_{\tau_{\mathrm{mask}}}$ | Control | Forward absorbing mask time (`0` clean, `1` all-`[M]`) and survival prob | $\tau_{\mathrm{mask}}\in(0,1]$; linear $1-\tau_{\mathrm{mask}}$, cosine $\cos(\frac{\pi}{2}\tau_{\mathrm{mask}})$ |
| $w(\tau_{\mathrm{mask}})$ | Control | Unmasking hazard weight $-\bar{\alpha}'_{\tau_{\mathrm{mask}}}/(1-\bar{\alpha}_{\tau_{\mathrm{mask}}})$ balancing the scale | Linear reduces to $1/\tau_{\mathrm{mask}}$: unmask rate over mask fraction |
| $\mathbf{p}_0,\ \mathbf{r}_0,\ \mathbf{r}_{\tau_{\mathrm{mask}}}$ | Input/Target | Frozen multimodal prompt, clean target, and corrupted sequence with `[M]` | Target length $L'$; mask indicator $\mathbb{I}[r_{\tau_{\mathrm{mask}},i}=[\mathrm{M}]]\in\{0,1\}$ |
| $p_\theta(r_{0,i}\mid\mathbf{p}_0,\mathbf{r}_{\tau_{\mathrm{mask}}})$ | Output | Bidirectional Transformer conditional probability for masked slot $i$ | Scalar $\in(0, 1]$; negative log gives cross-entropy in `nats` |

> **30-Second Hand Check**: Test the 4-word phrase `"It will rain today"` ($L'=4$, $p_\theta=0.5$, bare cross-entropy $-\ln 0.5 = 0.6931\ \mathrm{nats}$ per word), using cosine derivative $-\bar{\alpha}'_{\tau_{\mathrm{mask}}}=\frac{\pi}{2}\sin(\frac{\pi}{2}\tau_{\mathrm{mask}})$ (`E17-08`):
>
> | Schedule | $\tau_{\mathrm{mask}}$ | Mask Rate $1-\bar{\alpha}$ | Derivative $-\bar{\alpha}'$ | Weight $w(\tau_{\mathrm{mask}})$ | 4-Token Weighted Score |
> |---|---:|---:|---:|---:|---:|
> | Linear (light) | `0.25` | `0.2500` (1 word) | `1.0000` | `4.0000` | **`2.7726 nats`** |
> | Linear (heavy) | `0.75` | `0.7500` (3 words) | `1.0000` | `1.3333` | **`2.7726 nats`** |
> | Cosine (light) | `0.25` | `0.0761` | `0.6011` | **`7.8969`** | `1.6667 nats` |
> | Cosine (mid) | `0.50` | `0.2929` | `1.1107` | `3.7922` | `3.0796 nats` |
>
> Linear scheduling levels both ends at $4\ln 2 \approx \mathbf{2.7726\ \mathrm{nats}}$; cosine masks just `7.61%` at `0.25` with weight `7.8969`, reserving more compute for fine late refinement.

<details data-pdf-mode="open-compact"><summary>Derivation &amp; Proof: Negative-Idempotent Absorbing Generator Exponential and Link to Appendix C</summary>

1. **Absorbing matrix exponential**: The single-coordinate CTMC generator $\mathbf{Q}_{\tau_{\mathrm{mask}}} = \sigma(\tau_{\mathrm{mask}})\mathbf{Q}_{\mathrm{abs}}$ with $\mathbf{Q}_{\mathrm{abs}} = \mathbf{1}\mathbf{e}_{[\mathrm{M}]}^\top - \mathbf{I}$ satisfies $\mathbf{Q}_{\mathrm{abs}}^2 = -\mathbf{Q}_{\mathrm{abs}}$, so $\mathbf{Q}_{\mathrm{abs}}^k = (-1)^{k-1}\mathbf{Q}_{\mathrm{abs}}$ for all $k\ge 1$. Defining $\bar{\sigma}(\tau_{\mathrm{mask}})=\int_0^{\tau_{\mathrm{mask}}}\sigma(s)\,\mathrm{d}s$ and $\bar{\alpha}_{\tau_{\mathrm{mask}}}=e^{-\bar{\sigma}(\tau_{\mathrm{mask}})}$, the Taylor series closes immediately into $\mathbf{P}_{0\to\tau_{\mathrm{mask}}} = \bar{\alpha}_{\tau_{\mathrm{mask}}}\mathbf{I} + (1-\bar{\alpha}_{\tau_{\mathrm{mask}}})\mathbf{1}\mathbf{e}_{[\mathrm{M}]}^\top$, and $\mathbf{e}_{[\mathrm{M}]}^\top\mathbf{P}_{0\to\tau_{\mathrm{mask}}}=\mathbf{e}_{[\mathrm{M}]}^\top$ confirms `[M]` is an absorbing fixed point, yielding Eq. `(17-13)`.
2. **Continuous-time tightness proof**: Full measure-theoretic cancellation of boundary singularities and multi-coordinate zero-gap proofs appear in [Appendix C §23.2](23_appendix-advanced-math.md#sec-23-2) and §17.4.1 below.

</details>

> **Failure Boundary**: As uniform $\tau_{\mathrm{mask}}$ approaches `0`, weight $1/\tau_{\mathrm{mask}}$ causes the second moment of single-draw Monte Carlo estimators to diverge (see §17.3.3). Training and preference optimization therefore apply a small lower cutoff (e.g., `0.02`) or low-variance stratified sampling.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim14_masked_diffusion_lm.html?lang=en&embed=1" data-sim-title="Sim-14 Kernel Lab: Absorbing-Mask Unmasking, 1/τ Loss Balancing & σ-VAE Dual-Band Audit">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-14 Kernel Lab — Absorbing-Mask Unmasking, 1/τ Loss Balancing &amp; σ-VAE Dual-Band Audit
      <span class="sim-embed-sub">Load on demand · Tab 1 steps through absorbing-mask parallel unmasking and confidence remasking, letting you drag τ_mask to verify 1/τ expected-loss leveling (2.7726 nats); Tab 2 audits the σ-VAE single-stream 1 kbps tight band [0.1414, 0.172], dual-stream 500 bps residual band [0.172, 0.393], and 120-step rollout envelope</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Standalone Full-Screen Version**: [Micro-Simulator Sim-14: Absorbing-Mask Parallel Unmasking, 1/τ Loss Balancing & σ-VAE Dual-Band Audit](../assets/readme/lab/sim14_masked_diffusion_lm.html?lang=en) (zero-install offline browser app).

**Parallel Reverse Unmasking and Confidence/Negative-Entropy Remasking (ReMDM, `arXiv:2503.00307`)**. Inference begins from an all-masked canvas $\mathbf{x}_1$ over an $S$-step annealing schedule $1 = \tau_{\mathrm{mask},0} > \dots > \tau_{\mathrm{mask},S} = 0$. At step $s$, a single bidirectional forward pass predicts posteriors over all masked positions $\mathcal{M}_s$, ranks them by top confidence $c_i = p_\theta(\hat{x}_i \mid \mathbf{p}_0, \mathbf{x}_{\tau_{\mathrm{mask},s-1}})$ or negative Shannon entropy, and locks only the top $K_s$ slots (ReMDM further permits remasking low-confidence previously unmasked slots to self-correct):

$$H_i = -\sum_{v \in \mathcal{V}} p_\theta(v \mid \mathbf{p}_0, \mathbf{x}_{\tau_{\mathrm{mask},s-1}})\ln p_\theta(v \mid \mathbf{p}_0, \mathbf{x}_{\tau_{\mathrm{mask},s-1}}), \qquad \mathrm{Score}_i^{\mathrm{ent}} = -H_i \tag{17-15}$$

Here $H_i$ is the predictive Shannon entropy at masked slot $i$ (drawn from remaining masked set $\mathcal{M}_s$ at step time $\tau_{\mathrm{mask},s-1}$, committing top $K_s$ slots), and higher $\mathrm{Score}_i^{\mathrm{ent}}$ indicates greater certainty. On a binary choice, a confident `(0.90, 0.10)` slot has entropy $-0.90\ln 0.90 - 0.10\ln 0.10 \approx \mathbf{0.3251\ \mathrm{nats}}$ (score `-0.3251`), while an undecided `(0.50, 0.50)` slot has entropy $\ln 2 \approx \mathbf{0.6931\ \mathrm{nats}}$ (score `-0.6931`), so the confident slot unlocks first.

Why does unmasking too many slots at once cause audible seam glitches? Imagine two adjacent blanks `[M][M]` whose only valid answers are `"heavy rain"` or `"strong wind"`. Guessing both independently can combine `"heavy"` with `"wind"` or break prosody across the seam. Mathematically, approximating a joint distribution by a product of marginals incurs exact KL mismatch equal to conditional total correlation $\sum_{i\in\mathcal{U}}H(X_i\mid\mathbf{x}_{\bar{\mathcal{U}}}) - H(\mathbf{x}_{\mathcal{U}}\mid\mathbf{x}_{\bar{\mathcal{U}}})$—committing low-entropy anchors first minimizes this mutual-information coupling error.

![Figure 133: Three-Stage Evolution of Absorbing Discrete Diffusion — (1) DIFFA-2 Full-Sequence Parallel Unmasking (τ_mask: 1→0 over y_1..y_6) & VRPO Antithetic Sampling; (2) LLaDA-TTS Zero-Shot In-Place Editing with Frozen Left/Right Context; (3) Block Diffusion with Inter-Block Causal KV Caching and Intra-Block Bidirectional Denoising](../figures_en/fig133_concept_discrete_diffusion_diffa.png)

Read **Figure 133** top-to-bottom across its three lines: (1) the top band shows a 6-token sequence unmasking along $\tau_{\mathrm{mask}}: 1.0 \to 0.6 \to 0.2 \to 0.0$ by committing high-confidence anchors first ($y_2, y_5$, then $y_1, y_3, y_6$, and finally the hardest slot $y_4$ once both neighbors are known) paired with VRPO antithetic sampling; (2) the middle band freezes surrounding speech and bidirectionally infills 4 interior `[M]` tokens; (3) the bottom band breaks the streaming barrier via block-causal KV caching.

![Figure 73: Absorbing-Mask Discrete Diffusion Step-Count Phase Transition and Schedule Profiles — Left: Confidence, Negative-Entropy, and Random Unmasking Accuracy Across 1–16 Steps (Confidence Hits 99.1% at 4 Steps); Right: Linear vs. Cosine Survival Probability and ELBO Weight Profiles](../figures_en/fig73_ch15_masked_diffusion_steps.png)

Focus on two inflection points in **Figure 73**: in `(a)` (`E17-09`, 64-frame sequences averaged over 12 seeds), confidence unmasking climbs across $S = 1 \to 2 \to 4 \to 8 \to 16$ as **`47.79% → 72.40% → 99.09% → 99.61% → 100.00%`**, hitting its sharp phase transition at `4` steps (`99.09%` confidence vs. `72.40%` negative entropy vs. `67.06%` random). At `8` steps, confidence (`99.61%`) and negative entropy (`85.03%`) far surpass random unmasking (`69.01%`). Read `(b)` **right-to-left ($\tau_{\mathrm{mask}}: 1.0 \to 0.0$)** during reverse inference; the green left band ($\tau_{\mathrm{mask}}<0.25$) highlights the cosine schedule's extra refinement budget.

> **Listen-First Box 17-C `[Real-Speech Derived]`: 2-Step Parallel Seam Glitches vs. 8-Step Iterative Refinement (Shared Gain `1.0752`)**
>
> | Audition Clip (source `en_male_clean.wav`) | Key Timestamps & Listening Focus | Token / Transition Acc | Log-Mel RMSE | Core Physical Mechanism |
> |---|---|---:|---:|---|
> | [`ch16_discrete_diff_2step.wav`](../codes/chapters/ch16/audio/ch16_discrete_diff_2step.wav) | Focus on `0.58–2.02 s` abrupt timbre jumps & phase glitches | `56.25%` / `42.86%` | $1.8078$ | $S=2$ commits too many conditionally independent guesses without neighbor coordination |
> | [`ch16_discrete_diff_8step.wav`](../codes/chapters/ch16/audio/ch16_discrete_diff_8step.wav) | Compare `0.58–2.02 s` against Box 17-B `sigma_vae_stable` | **`100%`** / **`100%`** | **$0.0269$** | Seam-free 8-step recovery compresses RMSE to `0.0269`, substantially beating continuous $\sigma$-VAE's rollout residual (`0.2910`) |

<a name="sec-17-3-2"></a>

### 17.3.2 Streaming Block Diffusion KV Caching and Discrete Diffusion Flagships (DIFFA-2, LLaDA-TTS, OmniVoice, Chatterbox-Flash, Omni-Diffusion)

Full-sequence discrete diffusion faces two production barriers: bidirectional self-attention changes context at every step so **KV caching breaks completely**, and waiting for all $S_{\mathrm{full}}$ passes before emitting audio forces TTFA to scale with total utterance duration while preventing open-ended streaming. **Block Diffusion (BD3-LM, ICLR 2025, `arXiv:2503.09573`, Apache-2.0)** slices the sequence into $N_b$ fixed blocks of width $B_{\mathrm{blk}}$, enforcing **causal inter-block KV caching across finalized blocks while keeping parallel bidirectional unmasking ($S_{\mathrm{blk}}$ steps) inside the active block**—allowing streaming playback as soon as block 0 finishes.

#### Core Equation 5: Attention-Pair Complexity Across Full Diffusion, Block Diffusion, and Pure AR (`E17-11`)

All three formulas follow one simple recipe—**total attention pairs = steps × active Queries per step × visible Keys**: full diffusion recomputes every token against every token ($L_p+L$ each); block diffusion freezes past KV blocks so only the active block's $B_{\mathrm{blk}}$ Queries attend to $L_p+(b+1)B_{\mathrm{blk}}$ Keys; pure AR runs `1` Query against $L_p+t+1$ Keys:

$$\begin{aligned}
\mathcal{C}_{\mathrm{full}} &= S_{\mathrm{full}}\,(L_p + L)^2, \\
\mathcal{C}_{\mathrm{block}} &= \sum_{b=0}^{N_b - 1} S_{\mathrm{blk}}\,B_{\mathrm{blk}}\,\bigl(L_p + (b + 1)B_{\mathrm{blk}}\bigr), \\
\mathcal{C}_{\mathrm{AR}} &= \sum_{t=0}^{L - 1} \bigl(L_p + t + 1\bigr)
\end{aligned} \tag{17-16}$$

| Symbol | Role | Plain Meaning | Dimension, Unit & Range |
|---|---|---|---|
| $L_p,\ L$ | Input | Prompt length and target audio length ($L = N_b B_{\mathrm{blk}}$) | Positive integers (here $L_p=32, L=128$, ~`10.24 s`) |
| $B_{\mathrm{blk}},\ N_b$ | Control | Block width and block count ($b \in \{0,\dots,N_b-1\}$) | $B_{\mathrm{blk}}=1$ reduces to AR; $B_{\mathrm{blk}}=L$ to full diffusion |
| $S_{\mathrm{full}},\ S_{\mathrm{blk}}$ | Control | Full-sequence unmasking steps and intra-block unmasking steps | Here $S_{\mathrm{full}}=32,\ S_{\mathrm{blk}}=4$ |
| $\mathcal{C}_{\mathrm{full}}, \mathcal{C}_{\mathrm{block}}, \mathcal{C}_{\mathrm{AR}}$ | Target | Total attention-pair evaluations across full generation | Governs total compute and first-block TTFA reduction |

> **30-Second Hand Check**: For `10.24 s` of `12.5 Hz` speech ($L_p=32, L=128$) under `E17-11`'s latency model (`4 ms` base per pass + `0.0004 ms` per attention pair, giving $32[4+0.0004(32+L)^2]\ \mathrm{ms}$ for full diffusion):
>
> | Generation Paradigm | First-Block / Token Pairs | Full-Utterance Pairs | TTFA (`10.24 s`) |
> |---|---:|---:|---:|
> | Full diffusion ($S_{\mathrm{full}}=32$) | `819,200` (waits for all) | `819,200` | `455.68 ms` |
> | **Block diffusion ($B_{\mathrm{blk}}=16, S_{\mathrm{blk}}=4$)** | **`3,072`** (`267×` less) | **`53,248`** (`15.38×` less) | **`17.23 ms`** (**`26.45×`** faster) |
> | Pure causal AR (KV cache) | `33` | `12,352` | `4.01 ms` |
>
> On `30 s` audio, block diffusion holds TTFA flat at `17.23 ms` (**`130×`** faster than full diffusion).

![Figure 167: 8×8 Attention Masks, KV-Cache Reuse, and TTFA Comparison Across Autoregressive AR, Full-Sequence Discrete Diffusion (DIFFA-2), and Block Diffusion (Eq. 17-16)](../figures_en/fig167_concept_block_diffusion_kv_masks.png)

Read **Figure 167** to compare the three $8\times 8$ attention geometries: `(a)` strict lower-triangular causal masking reuses full KV caches but steps serially; `(b)` full bidirectional masking recomputes all keys and values every step, stalling TTFA; `(c)` block-staircase masking preserves causal KV reuse between blocks while unlocking parallel bidirectional denoising inside the active block.

<details data-pdf-mode="open-compact"><summary>Derivation &amp; Proof: Exact Autoregressive and Full-Diffusion Degenerate Limits of Block Diffusion</summary>

1. **Autoregressive limit**: Setting $B_{\mathrm{blk}}=1, S_{\mathrm{blk}}=1$ gives $N_b=L$, so the second line of Eq. `(17-16)` becomes $\sum_{b=0}^{L-1}(L_p+b+1) \equiv \mathcal{C}_{\mathrm{AR}}$; `E17-11` verifies `0.0` relative latency deviation against pure AR.
2. **Full-diffusion limit**: Setting $B_{\mathrm{blk}}=L, N_b=1, S_{\mathrm{blk}}=S_{\mathrm{full}}$, and $L_p=0$ reduces the second line to $S_{\mathrm{full}} L^2 \equiv \mathcal{C}_{\mathrm{full}}$; `E17-11` verifies `0.0` TTFA deviation against full-sequence diffusion.

</details>

> **Failure Boundary**: Shrinking blocks too far ($B_{\mathrm{blk}} \le 2$) causes intra-block multi-step overhead to exceed single-step AR cost, erasing parallel throughput gains. Streaming deployments must balance block length (`8–16` frames) against vocoder buffering.

Built on absorbing masking and block diffusion, five flagship branches matured across 2025–2026:

- **DIFFA / DIFFA-2 (`2507.18452` / `2601.23161`, audio understanding)**: Upgrades the frozen encoder from `Whisper-small` to `Whisper-Large-V3`, pairing a semantic linear projector and acoustic Q-Former into `LLaDA-8B`. DIFFA-2 runs a four-stage recipe (two-stage alignment + Eq. `(17-14)` LoRA SFT + **VRPO** preference optimization below).
- **LLaDA-TTS (`arXiv:2603.26364`, synthesis & zero-shot word editing)**: Adapts autoregressive CosyVoice 3 (`Qwen2-0.5B`) into full bidirectional attention over a `25 Hz` single-codebook FSQ ($3^8=6{,}561$ codes), unmasking in a fixed **$S=64$** steps regardless of utterance length. Internal word-audio alignment heads (`L16-H2 / L11-H5`) locate the target span, expand coarticulation margins ($C=5$ tokens on each side for replacement; $\Delta L_{\mathrm{edit}}=3$ for insertion/deletion), freeze exterior context, and redraw seamlessly (`E17-10` masks `[40, 52)` plus $C=5$ for `22` tokens, achieving `0` exterior edits and `100%` edited-span accuracy).
- **OmniVoice (`arXiv:2604.00688`, 600+ language single-stage discrete diffusion TTS)**: Developed by Next-gen Kaldi (`k2-fsa`), OmniVoice initializes from a pretrained LLM and bypasses two-stage "text → semantic → acoustic" cascades via **all-codebook random masking**, mapping text directly to multi-codebook acoustic tokens inside one discrete diffusion model. Trained on ~`581k` hours of open multilingual speech, it covers **600+ languages and dialects**, supporting 3–10 s zero-shot cloning and natural-language voice design with strong cross-lingual transfer to low-resource languages.
- **Chatterbox-Flash (`arXiv:2605.30748`, prior-calibrated streaming block diffusion)**: Succeeding the archived MIT Chatterbox project, Resemble AI's `0.5B` prior-calibrated 8-step streaming block-diffusion TTS (PMI) scores EN WER `1.96%` / `SIM-o 0.704` on Seed-TTS-Eval (streaming EN WER `1.73%`, UTMOS `4.09`), validating low-step block diffusion for commercial streaming.
- **Omni-Diffusion (`arXiv:2603.06577`, unified text-image-audio) & Diffusion ASR**: Omni-Diffusion adapts `Dream-7B-Instruct` over text BPE, visual `MAGViT-v2`, and speech `SenseVoiceSmall` / `GLM-4-Voice` tokens, scaling tail padding mask rates by $\gamma = 0.6$ during training to curb overfitting. Why penalize tail slots? Because full-sequence diffusion allocates a fixed-length canvas whose tail fills with easy-to-guess `[PAD]` tokens; without a position penalty, confidence ranking wastes early unmasking steps on blank `[PAD]` slots before sketching real speech. Our teaching kernel therefore applies a negative-entropy position penalty for zero-based indices $i \ge 100$ (`E17-10` delays the mean unmasking round of the last 40 tokens in $L=140$ from `4.725` to `7.900`):

$$\mathrm{Score}_i^{\mathrm{omni}} = -H_i - \mathbb{I}\!\bigl[i \ge 100\bigr]\,\gamma_p\,\frac{i}{L}, \qquad i \in \{0, \dots, L - 1\} \tag{17-17}$$

Here $\gamma_p = 0.5$ is the position penalty weight, $H_i$ is Eq. `(17-15)` Shannon entropy, and $L$ is sequence length. With $L=140$ and equal entropy $H_i = 0.50\ \mathrm{nats}$, mid-sequence slot $i=50$ ($<100$) keeps score **`-0.5000`**, whereas tail slot $i=126$ incurs $-0.5\times 126/140 = -0.4500$ for score **`-0.9500`**, deferring unmasking automatically. On the ASR side, **Whisper-LLaDA** (`2509.16622`) and uniform-replacement diffusion ASR (`2607.13013`) built atop the frozen 25.2B / 3.8B-active MoE backbone **DiffusionGemma** (`2608.00146`, ~`1,500 tok/s` on one H100) explore non-autoregressive transcription.

The summary table below consolidates the Paradigm F flagships owned by this chapter:

| System & Primary Source | Sample & Frame Rate | Latent / Token Space | Sequence Backbone | Generation / Decoding Mechanism |
|---|---|---|---|---|
| **MELLE** (`2407.08551`) | 16/24 kHz mel | Continuous mel (no VQ) | Causal Transformer | Diagonal Gaussian head + PostNet + spectral flux |
| **CALM / Pocket-TTS** (`2509.06926`) | 24 kHz → **12.5 Hz** speech | Continuous Mimi-VAE ($\mathbb{R}^{32}$) | Causal LM (Pocket ~100M) | **1-step MLP flow map (LSD)**; ~`6×` RT on CPU |
| **VibeVoice** (`2508.19205`; Realtime-0.5B) | 24 kHz → **7.5 Hz** (`3,200×`) | Dual **$\sigma$-VAE** + semantic ($\mathbb{R}^{64}$) | Qwen2.5 (1.5B/7B; 0.5B stream) | 4-layer **NTD** diffusion head (123M / 40M) + DPM-Solver |
| **VoxCPM2** (`2606.06928`) | **16 kHz in / 48 kHz out**; 6.25 Hz patch | **Asymmetric AudioVAE V2** + 512×9 FSQ | LocEnc → TSLM(28L) → RALM(8L) | 12L **LocDiT** patch flow matching + CFG |
| **DIFFA-2** (`2601.23161`) | 16 kHz input | Whisper-Large-V3 + dual adapters | **LLaDA-8B** bidirectional | Iterative text unmasking + **VRPO** alignment |
| **LLaDA-TTS / OmniVoice / Chatterbox-Flash** | 24 kHz speech output | Single FSQ / all-codebook mask / block tokens | Bidirectional / LLM / 0.5B block | 64-step edit / 600+ lang single-stage / 8-step block streaming |
| **Omni-Diffusion** (`2603.06577`) | 12.5 tok/s speech | SenseVoice + GLM-4-Voice + MAGViT-v2 | **Dream-7B-Instruct** bidirectional | Negative-entropy ranking + tail $\gamma=0.6$ scaling |

<a name="sec-17-3-3"></a>

### 17.3.3 VRPO: Antithetic ELBO Variance-Reduced Preference Optimization (`arXiv:2505.19223`)

> **Cross-Chapter Ownership Note**: DPO, SimPO, GRPO, and DiffRO for autoregressive and flow-matching models belong to [Chapters 12–13](12_multimodal-sft-and-preference.md#sec-12-3). Because bidirectional discrete diffusion lacks a closed-form log-likelihood, **VRPO**—introduced in **LLaDA 1.5** (`arXiv:2505.19223`) and adopted for audio by **DIFFA-2**—is analyzed here, with foundational proofs in [Appendix C §23.2](23_appendix-advanced-math.md#sec-23-2).

Why can't discrete diffusion reuse Chapter 12's standard DPO directly? Follow a four-link causal chain: (1) autoregressive LMs multiply exact token probabilities, whereas bidirectional diffusion has no closed-form log-likelihood; (2) we must estimate the win-lose margin $\hat{\Delta}$ via stochastic Monte Carlo ELBO draws; (3) feeding noisy estimates into DPO's upward-curving convex bowl $f(z)=-\ln\sigma(z)$ penalizes underestimates far more than it rewards overestimates, inflating expected loss via Jensen's inequality even when $\hat{\Delta}$ is unbiased; (4) cutting that bias without adding forward passes requires slashing estimator variance:

$$\mathbb{E}\!\bigl[-\ln\sigma(\beta_{\mathrm{DPO}}\,\hat{\Delta})\bigr] > -\ln\sigma\!\bigl(\beta_{\mathrm{DPO}}\,\mathbb{E}[\hat{\Delta}]\bigr) \tag{17-18}$$

Here $\beta_{\mathrm{DPO}} > 0$ is the preference inverse temperature and $\hat{\Delta}$ is an unbiased stochastic estimate of the win-lose margin. At true $\Delta=0$ ($\beta_{\mathrm{DPO}}=1$), true loss is $\ln 2 \approx \mathbf{0.6931}$; if $\hat{\Delta}$ bounces equally between $\pm 2$, expected loss is $\frac{1}{2}[\ln(1+e^{-2})+\ln(1+e^{2})] = \frac{1}{2}(0.1269+2.1269) = \mathbf{1.1269}$ (**`+62.6%`** Jensen inflation), bounded to second order by $\frac{1}{8}\beta_{\mathrm{DPO}}^2\mathrm{Var}(\hat{\Delta})$.

Following DPO notation, write prompt $\mathbf{x}$ and preferred/dispreferred responses $\mathbf{y}_w, \mathbf{y}_l$. The $N_{\mathrm{mc}}$-draw Monte Carlo ELBO estimate is:

$$\hat{\mathcal{B}}_{\pi_\theta}(\mathbf{y}) = \frac{1}{N_{\mathrm{mc}}}\sum_{k=1}^{N_{\mathrm{mc}}} w(\tau_{\mathrm{mask},k})\sum_{i=1}^{L} m_{k,i}\,\ln p_\theta\!\bigl(y_i \mid \mathbf{x}, \mathbf{y}_{\tau_{\mathrm{mask},k}}\bigr) \tag{17-19}$$

Here $N_{\mathrm{mc}}$ is the fixed forward budget, $w(\tau_{\mathrm{mask},k})=-\bar{\alpha}'_{\tau_{\mathrm{mask},k}}/(1-\bar{\alpha}_{\tau_{\mathrm{mask},k}})$ is the schedule weight, and $m_{k,i}=\mathbb{I}[y_{\tau_{\mathrm{mask},k},i}=[\mathrm{M}]]$. Defining margin $\hat{\Delta}_{\mathrm{ELBO}} = (\hat{\mathcal{B}}_{\pi_\theta}(\mathbf{y}_w)-\hat{\mathcal{B}}_{\pi_{\mathrm{ref}}}(\mathbf{y}_w)) - (\hat{\mathcal{B}}_{\pi_\theta}(\mathbf{y}_l)-\hat{\mathcal{B}}_{\pi_{\mathrm{ref}}}(\mathbf{y}_l))$ yields:

$$\mathcal{L}_{\mathrm{DPO\text{-}E}}(\theta) = -\ln \sigma\!\bigl(\beta_{\mathrm{DPO}}\,\hat{\Delta}_{\mathrm{ELBO}}\bigr) = \ln\!\bigl(1 + \exp(-\beta_{\mathrm{DPO}}\,\hat{\Delta}_{\mathrm{ELBO}})\bigr) \tag{17-20}$$

| Symbol | Role | Plain Meaning | Dimension, Unit & Range |
|---|---|---|---|
| $\mathbf{x},\ \mathbf{y}_w,\ \mathbf{y}_l$ | Input | Multimodal prompt plus preferred and dispreferred responses | Response length $L$, vocab size $V$ |
| $\hat{\mathcal{B}}_{\pi_\theta}(\mathbf{y}),\ N_{\mathrm{mc}}$ | State/Control | Policy $\pi_\theta$ Monte Carlo ELBO estimate and fixed forward budget | Positive integer $N_{\mathrm{mc}}$ (e.g., `8` passes) |
| $m_{k,i},\ \hat{\Delta}_{\mathrm{ELBO}}$ | State | Mask indicator (`0/1`) at draw $k$, slot $i$, and win-lose ELBO margin | Unmasked slots ($m_{k,i}=0$) get zero gradient |
| $\beta_{\mathrm{DPO}},\ u_{k,i,v}^{(w/l)}$ | Control/Output | Preference inverse temperature and policy logits on win/lose branches | $\beta_{\mathrm{DPO}}>0$ (`0.15` in `E17-12`) |

Differentiating Eq. `(17-20)` with respect to policy logits $u_{k,i,v}^{(w)}, u_{k,i,v}^{(l)}$ gives:

$$\begin{aligned}
\frac{\partial \mathcal{L}_{\mathrm{DPO\text{-}E}}}{\partial u_{k,i,v}^{(w)}} &= -\frac{\beta_{\mathrm{DPO}}\,\bigl(1 - \sigma(\beta_{\mathrm{DPO}}\hat{\Delta}_{\mathrm{ELBO}})\bigr)}{N_{\mathrm{mc}}}\,w(\tau_{\mathrm{mask},k})\,m_{k,i}^{(w)}\,\Bigl(\mathbb{I}[v = y_{w,i}] - p_\theta(v \mid \mathbf{x}, \mathbf{y}_{w,\tau_{\mathrm{mask},k}})\Bigr), \\
\frac{\partial \mathcal{L}_{\mathrm{DPO\text{-}E}}}{\partial u_{k,i,v}^{(l)}} &= +\frac{\beta_{\mathrm{DPO}}\,\bigl(1 - \sigma(\beta_{\mathrm{DPO}}\hat{\Delta}_{\mathrm{ELBO}})\bigr)}{N_{\mathrm{mc}}}\,w(\tau_{\mathrm{mask},k})\,m_{k,i}^{(l)}\,\Bigl(\mathbb{I}[v = y_{l,i}] - p_\theta(v \mid \mathbf{x}, \mathbf{y}_{l,\tau_{\mathrm{mask},k}})\Bigr)
\end{aligned} \tag{17-21}$$

Read Eq. `(17-21)` as three plain building blocks: (1) **global pull strength** $\frac{\beta_{\mathrm{DPO}}(1-\sigma(\beta_{\mathrm{DPO}}\hat{\Delta}_{\mathrm{ELBO}}))}{N_{\mathrm{mc}}}$, which shrinks as preferred beats dispreferred; (2) **mask gate & hazard weight** $w(\tau_{\mathrm{mask},k})m_{k,i}$, zeroing out unmasked slots; and (3) **softmax push-pull** $\mathbb{I}[v=y_i]-p_\theta(v\mid\dots)$, lifting preferred tokens (minus sign) while suppressing dispreferred ones (plus sign); `E17-12` matches central finite differences to **`8.79e-11`**.

Under fixed budget $N_{\mathrm{mc}} = n_{\tau_{\mathrm{mask}}}\,n_{\mathrm{mask}}$ over truncated interval $[\epsilon_{\tau_{\mathrm{mask}}}, 1]$ (`[0.02, 1]` in `E17-13` for finite second moments), **VRPO** cuts variance at zero extra compute using two pillars. Let $Z$ denote a single-pass random ELBO draw and $\bar{Z}_{n_{\tau_{\mathrm{mask}}}, n_{\mathrm{mask}}}$ the average over $n_{\tau_{\mathrm{mask}}}$ times and $n_{\mathrm{mask}}$ masks each. The Law of Total Variance gives Pillar 1:

$$\mathrm{Var}\!\bigl(\bar{Z}_{n_{\tau_{\mathrm{mask}}}, n_{\mathrm{mask}}}\bigr) = \frac{\mathrm{Var}_{\tau_{\mathrm{mask}}}\bigl(\mu(\tau_{\mathrm{mask}})\bigr)}{n_{\tau_{\mathrm{mask}}}} + \frac{\mathbb{E}_{\tau_{\mathrm{mask}}}\bigl[v(\tau_{\mathrm{mask}})\bigr]}{n_{\tau_{\mathrm{mask}}}\, n_{\mathrm{mask}}} = \frac{\mathrm{Var}_{\tau_{\mathrm{mask}}}\bigl(\mu(\tau_{\mathrm{mask}})\bigr)}{n_{\tau_{\mathrm{mask}}}} + \frac{\mathbb{E}_{\tau_{\mathrm{mask}}}\bigl[v(\tau_{\mathrm{mask}})\bigr]}{N_{\mathrm{mc}}} \tag{17-22}$$

Here $\mu(\tau_{\mathrm{mask}})=\mathbb{E}[Z\mid\tau_{\mathrm{mask}}]$ and $v(\tau_{\mathrm{mask}})=\mathrm{Var}(Z\mid\tau_{\mathrm{mask}})$. Think of estimating a school's average height with 8 measurements: measuring 8 students from 1 grade (`1×8`) reduces within-grade noise yet leaves between-grade error untouched, whereas measuring 1 student from 8 different grades (`8×1`) minimizes cross-grade variance. Since the second term is fixed by $N_{\mathrm{mc}}$, setting $n_{\mathrm{mask}}=1, n_{\tau_{\mathrm{mask}}}=N_{\mathrm{mc}}$ is strictly optimal.

Pillar 2 applies "seesaw" antithetic pairing across an even budget: pair each time with its reflection $\tau'_{\mathrm{mask},k} = 1 + \epsilon_{\tau_{\mathrm{mask}}} - \tau_{\mathrm{mask},k}$ (mapping left endpoint $\epsilon_{\tau_{\mathrm{mask}}}$ symmetrically onto `1`) and complementary uniforms $\mathbf{u}'_k = \mathbf{1} - \mathbf{u}_k$ (slot $i$ masks when $u_{k,i}<1-\bar{\alpha}_{\tau_{\mathrm{mask},k}}$, so $\mathbf{1}-\mathbf{u}_k$ masks complementary slots with light paired against heavy; matching [Appendix C Eq. `(23-22)`](23_appendix-advanced-math.md#sec-23-2-2)). Since equal-variance pairs obey $\mathrm{Var}\!\bigl(\frac{A+B}{2}\bigr)=\frac{1}{4}\bigl(\mathrm{Var}(A)+\mathrm{Var}(B)+2\,\mathrm{Cov}(A,B)\bigr)=\frac{1+\rho}{2}\mathrm{Var}(A)$, averaging $N_{\mathrm{mc}}/2$ independent pairs yields:

$$\begin{aligned}
\tilde{\mathcal{B}}_{\pi_\theta}(\mathbf{y}) &= \frac{1}{N_{\mathrm{mc}}}\sum_{k=1}^{N_{\mathrm{mc}}/2}\Bigl[\hat{\mathcal{B}}_1(\mathbf{y};\, \tau_{\mathrm{mask},k}, \mathbf{u}_k) + \hat{\mathcal{B}}_1(\mathbf{y};\, \tau'_{\mathrm{mask},k}, \mathbf{1}-\mathbf{u}_k)\Bigr], \\
\mathrm{Var}\!\bigl(\tilde{\mathcal{B}}\bigr) &= \frac{1 + \rho}{N_{\mathrm{mc}}}\,\mathrm{Var}\!\bigl(\hat{\mathcal{B}}_1\bigr) = (1 + \rho)\,\mathrm{Var}\!\bigl(\hat{\mathcal{B}}_{N_{\mathrm{mc}}}^{\mathrm{iid}}\bigr)
\end{aligned} \tag{17-23}$$

| Symbol | Role | Plain Meaning | Dimension, Unit & Range |
|---|---|---|---|
| $n_{\tau_{\mathrm{mask}}},\ n_{\mathrm{mask}}$ | Control | Distinct mask times sampled and mask draws per time | $n_{\tau_{\mathrm{mask}}}\,n_{\mathrm{mask}}=N_{\mathrm{mc}}$; optimal sets $n_{\mathrm{mask}}=1$ |
| $\hat{\mathcal{B}}_1(\mathbf{y};\tau_{\mathrm{mask}},\mathbf{u})$ | State | Single-pass ELBO estimate from time $\tau_{\mathrm{mask}}$ and uniform vector $\mathbf{u}$ | Shared identically between policy and reference |
| $\tau'_{\mathrm{mask},k},\ \mathbf{1}-\mathbf{u}_k$ | Control | Complementary antithetic time and mask uniforms (light paired with heavy) | Reduces variance strictly whenever pair correlation $\rho < 0$ |
| $\rho,\ \mathrm{Var}(\tilde{\mathcal{B}})$ | Target | Antithetic pair correlation and paired estimator variance ($(1+\rho)\times$ i.i.d.) | `E17-13` measures $\rho = -0.4769$ |

> **30-Second Hand Check**: On an ideal linear seesaw $X(\tau_{\mathrm{mask}})=1-\tau_{\mathrm{mask}}$, $\mathcal{U}[0,1]$ has single-draw variance `1/12`, so two i.i.d. draws average to variance `1/24 ≈ 0.0417`, while antithetic averaging $\frac{1}{2}[(1-\tau_{\mathrm{mask}})+\tau_{\mathrm{mask}}]\equiv 0.5$ zeroes variance out. At fixed budget $N_{\mathrm{mc}}=8$ (`E17-13`), three strategies compare as follows:
>
> | Strategy (Fixed $N_{\mathrm{mc}}=8$) | Pass Split | Pair Corr $\rho$ | ELBO Variance | Variance Cut | Jensen Bias |
> |---|---|---:|---:|---:|---:|
> | Naive allocation | `1 × 8` | `0` (i.i.d.) | `3.4186` | `1.00×` | `0.02284` |
> | VRPO optimal split | `8 × 1` | `0` (i.i.d.) | `0.9498` | **`3.60×`** | `0.00820` |
> | **VRPO antithetic pairing** | **4 pairs (8)** | **`-0.4769`** | **`0.5753`** | **`5.94×`** | **`0.00356`** (`6.4×` cut) |

![Figure 17-SVG-2 VRPO Jensen Convex Inflation and Antithetic Variance Reduction](../figures_en/svg/svg_ch17_vrpo_jensen_antithetic.svg)

**Two Questions to Read Figure 17-SVG-2**:

- **(1) How does the left convex bowl explain `+62.6%` loss inflation under zero-mean noise?** Because $f(z)=-\ln\sigma(z)$ curves upward, the chord connecting `-2` and `+2` sits at height `1.1269` well above the bowl floor `0.6931` at `0`; narrowing the noisy spread (cutting variance) pulls the chord midpoint down onto the true floor.
- **(2) How do the right 8-pass bars stack both variance-reduction pillars?** Moving from `1×8` to `8×1` removes cross-time variance first (`3.60×` drop), and pairing those 8 passes into 4 complementary light/heavy seesaw pairs ($\rho=-0.4769$) reaches `5.94×` total reduction at zero extra forward cost.

![Figure 74: Discrete Diffusion VRPO Antithetic Variance Reduction and Block Diffusion Streaming TTFA Compression — Left: Variance and Jensen Bias Under Fixed 8-Pass Budget Across Naive, Optimal Allocation, and Antithetic Pairing; Right: Block Diffusion 26.4× Faster at 10.24 s and 130× Faster at 30 s, Holding Flat Under the 200 ms Real-Time Line](../figures_en/fig74_ch15_vrpo_block_diffusion.png)

Read **Figure 74** across its training and inference levers: in `(a)`, solid teal bars (left axis) track variance while hatched red bars (right axis, $\times 10^{-3}$) track Jensen bias, showing `5.94×` variance reduction and `6.4×` bias reduction at the same 8 passes. In `(b)`, full-sequence diffusion climbs quadratically via $32[4+0.0004(32+L)^2]\ \mathrm{ms}$ (crossing the `200 ms` red line at `3.44 s`, reaching `214.07 ms` at `4 s`), whereas block diffusion stays flat at `17.2 ms`—`26.4×` faster (`26.45×` exact) at `10.24 s` and `130×` faster at `30 s`, approaching pure causal AR (`4.0 ms`).

<details data-pdf-mode="open-compact"><summary>Derivation &amp; Proof: Near-Zero Second-Moment Divergence and Non-Monotonic Antithetic Counterexample</summary>

1. **Need for near-zero truncation**: If masked per-token log-probability stays constant at $-\ln 2$, the linear schedule's conditional second moment scales as $(\ln 2)^2/\tau_{\mathrm{mask}}$, whose integral $\int_0^1 \mathrm{d}\tau_{\mathrm{mask}}/\tau_{\mathrm{mask}}$ diverges. All variance audits therefore operate over a truncated interval $[\epsilon_{\tau_{\mathrm{mask}}}, 1]$ (e.g., `[0.02, 1]`).
2. **Non-monotonic antithetic failure**: Antithetic pairing helps only when $\rho < 0$. On a function symmetric about `0.5`, such as $X(\tau_{\mathrm{mask}})=(\tau_{\mathrm{mask}}-0.5)^2$, complementary points evaluate identically ($\rho=+1$), doubling variance instead of reducing it.

</details>

> **Failure Boundary**: Full-sequence diffusion still requires predicting total length $L$, and using too few steps ($S\le 2$) triggers seam glitches. VRPO antithetic pairing requires negative correlation ($\rho < 0$) across complementary mask times—non-monotonic rewards must verify $\rho < 0$ empirically before enabling pairing.

<a name="sec-17-3-4"></a>

### 17.3.4 Cross-Track Applications: Speech Editing and Voice Conversion (Bridging Chapter 5 §5.4.2)

Local speech editing and zero-shot voice conversion (VC) draw from both continuous flow-matching fidelity and bidirectional discrete-diffusion infilling (bridging [Chapter 5 §5.4.2](05_tts-speech-generation.md#sec-5-4-2) and [Chapter 8 §8.4](08_music-sfx-av-generation.md#sec-8-4)). The table below summarizes eight representative systems (license details in [`HB-06 §3.3`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)):

| System & Source | Openness & License Note | Core Architecture & Edit/VC Mechanism | Engineering Role |
|---|---|---|---|
| **kNN-VC** (`2305.18975`) | `bshall/knn-vc` (**MIT**) | Training-free any-to-any VC: WavLM layer-6 $k$-NN frame replacement + HiFi-GAN | Permissive training-free baseline |
| **FluentEditor / 2** (`2309.11725` / `2410.03719`) | `Ai-S2-Lab/FluentEditor` | Text-guided editing with explicit multi-scale acoustic/prosody boundary smoothing | Suppresses pitch jumps at edit seams |
| **Audiobox** (`2312.15821`) | Meta (weights closed; aesthetic scorer CC-BY-4.0) | Unified flow matching for speech/SFX infilling from text + audio prompts | Pioneer of unified flow-matching audio editing |
| **Seed-VC** (`2411.09943`) | `Plachtaa/seed-vc` (**`GPL-3.0` copyleft `L23`**) | Whisper content + speaker embedding + DiT conditional flow matching | Low-latency zero-shot speech & singing VC |
| **Vevo** (`2502.07243`) | Amphion code **MIT**; weights inherit Emilia `CC-BY-NC-4.0` (`L05`) | Self-supervised information bottleneck decoupling content/style + cascaded flow | Unified zero-shot VC, accent & style transfer |
| **Step-Audio-EditX** (`2511.03601`) | **Apache-2.0** code & weights | 3B audio LLM + large-margin synthetic RL; style-embedding-free multi-turn edits | Iterative emotion, paralinguistic & pacing control |
| **Audio-Omni** (`2604.10708`) | arXiv preprint | Qwen2.5-Omni understanding + DiT diffusion generation for unified `AudioEdit` | Reasoning-driven general audio editing |
| **FlowEdit** (`2606.20518`) | arXiv preprint | Modern Hopfield associative memory attached to frozen flow-matching TTS | Training-free lifelong proper-noun fixes |

Selection map: pick **kNN-VC (MIT)** for a permissive zero-training VC baseline; **Step-Audio-EditX (Apache-2.0)** for multi-turn emotion and paralinguistic refinement; **LLaDA-TTS** or **FluentEditor2** for seamless in-place word replacement. Commercial adopters of **Vevo** must retrain on clean data to clear `L05`, and adopters of **Seed-VC** must respect `GPL-3.0` (`L23`).

---

<a name="sec-17-4"></a>

## 17.4 [★★ Advanced] Continuous-Time Zero-Gap Absorbing ELBO and $\sigma$-VAE Corridor Bounds

<a name="sec-17-4-1"></a>

### 17.4.1 Exact Tightness and Schedule Invariance of the Continuous-Time Absorbing ELBO (→ [Appendix C §23.2](23_appendix-advanced-math.md#sec-23-2))

On an $N$-step discrete absorbing chain ($\Delta\tau_{\mathrm{mask}}=1/N$), **SUBS parameterization** (two hard rules: assign zero probability to `[M]`, and copy every unmasked token with probability `1`) forces the reverse model to match the stay probability $1 - p_{\mathrm{unmask}}$ identically, canceling the stay term in binary KL. Letting $N\to\infty$ yields the continuous-time negative ELBO integral (general $L$-dimensional generator proof in [Appendix C §23.2](23_appendix-advanced-math.md#sec-23-2)):

$$\mathcal{L}_{\mathrm{ELBO}}^{\infty}(\theta) = \int_{0}^{1} \frac{-\bar{\alpha}'_{\tau_{\mathrm{mask}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}}\,\mathbb{E}_{q(\mathbf{x}_{\tau_{\mathrm{mask}}} \mid \mathbf{x}_0)}\!\left[\sum_{i=1}^{L} \mathbb{I}\!\bigl[x_{\tau_{\mathrm{mask}},i} = [\mathrm{M}]\bigr]\,\bigl(-\ln p_\theta(x_{0,i} \mid \mathbf{x}_{\tau_{\mathrm{mask}}})\bigr)\right]\mathrm{d}\tau_{\mathrm{mask}} \tag{17-24}$$

Here $p_\theta(x_{0,i}\mid\mathbf{x}_{\tau_{\mathrm{mask}}})$ is the denoiser probability on each masked token. For any strictly monotone schedule ($\bar{\alpha}_0=1,\ \bar{\alpha}_1=0$) and coupled two-token joint $p(x_1, x_2)$, list all four mask patterns of the Bayes-optimal denoiser $p^*$ explicitly (writing $\bar{\alpha}=\bar{\alpha}_{\tau_{\mathrm{mask}}}$):

| Two-Token Mask Event | Probability | Bayes-Optimal Loss | Expected Contribution |
|---|---|---|---|
| Both visible (`x_1, x_2`) | $\bar{\alpha}^2$ | `0` | `0` |
| Only $X_1$ masked (`[M], x_2`) | $(1-\bar{\alpha})\bar{\alpha}$ | $H(X_1\mid X_2)$ | $(1-\bar{\alpha})\bar{\alpha}\,H(X_1\mid X_2)$ |
| Only $X_2$ masked (`x_1, [M]`) | $\bar{\alpha}(1-\bar{\alpha})$ | $H(X_2\mid X_1)$ | $(1-\bar{\alpha})\bar{\alpha}\,H(X_2\mid X_1)$ |
| Both masked (`[M], [M]`) | $(1-\bar{\alpha})^2$ | $H(X_1)+H(X_2)$ | $(1-\bar{\alpha})^2\bigl(H(X_1)+H(X_2)\bigr)$ |

Summing the last three rows pulls out the exact common factor $(1-\bar{\alpha})$, canceling the $(1-\bar{\alpha}_{\tau_{\mathrm{mask}}})$ denominator in Eq. `(17-24)` cleanly; substituting $u = \bar{\alpha}_{\tau_{\mathrm{mask}}}$ eliminates the schedule altogether and recovers exact joint entropy with zero gap:

$$\begin{aligned}
&\mathcal{L}_{\mathrm{ELBO}}^{\infty}(p^*) \\
&\quad = \int_{0}^{1} (-\bar{\alpha}'_{\tau_{\mathrm{mask}}})\Bigl[\bar{\alpha}_{\tau_{\mathrm{mask}}}\bigl(H(X_1 \mid X_2) + H(X_2 \mid X_1)\bigr) \\
&\qquad\qquad\qquad + (1 - \bar{\alpha}_{\tau_{\mathrm{mask}}})\bigl(H(X_1) + H(X_2)\bigr)\Bigr]\mathrm{d}\tau_{\mathrm{mask}} \\
&\quad = \int_{0}^{1} \Bigl[u\bigl(H(X_1 \mid X_2) + H(X_2 \mid X_1)\bigr) \\
&\qquad\qquad + (1 - u)\bigl(H(X_1) + H(X_2)\bigr)\Bigr]\mathrm{d}u \\
&\quad = \frac{1}{2}\bigl(H(X_1 \mid X_2) + H(X_2 \mid X_1)\bigr) + \frac{1}{2}\bigl(H(X_1) + H(X_2)\bigr) \\
&\quad = \frac{1}{2}\bigl(H(X_1) + H(X_2 \mid X_1)\bigr) + \frac{1}{2}\bigl(H(X_2) + H(X_1 \mid X_2)\bigr) \\
&\quad = H(X_1, X_2)
\end{aligned} \tag{17-25}$$

Here $H(X_1, X_2)$ is exact joint entropy, $H(X_1), H(X_2)$ are marginals, and $H(X_1\mid X_2), H(X_2\mid X_1)$ are conditional entropies. If a factorized model ignores bidirectional context, the integral rises to $H(X_1)+H(X_2)=H(X_1,X_2)+I(X_1;X_2)$—the excess loss equals mutual information $I(X_1;X_2)$ identically. In `E17-14` (strongly coupled $4\times 4$ joint with entropy `2.044659 nats` and mutual information `0.521609 nats`, 400-point Gauss–Legendre quadrature), Bayes-optimal gaps are **`0.0`** (linear) and **`8.88e-16`** (cosine), while the factorized model hits **`2.566268 nats`** (excess matches $I(X_1;X_2)$ to **`0.0`**).

<details data-pdf-mode="open-compact"><summary>Derivation &amp; Proof: Exact Finite-Step Unmasking Probability vs. First-Order Overflow</summary>

On a finite discrete grid, the exact single-step unmasking probability for a masked slot is $p_{\mathrm{unmask}}(\tau_{\mathrm{mask}}, \Delta\tau_{\mathrm{mask}}) = (\bar{\alpha}_{\tau_{\mathrm{mask}}-\Delta\tau_{\mathrm{mask}}} - \bar{\alpha}_{\tau_{\mathrm{mask}}})/(1-\bar{\alpha}_{\tau_{\mathrm{mask}}})$, which matches $(-\bar{\alpha}'_{\tau_{\mathrm{mask}}}\Delta\tau_{\mathrm{mask}})/(1-\bar{\alpha}_{\tau_{\mathrm{mask}}})$ only asymptotically as $\Delta\tau_{\mathrm{mask}}\to 0$ at fixed positive time. On the final step $\tau_{\mathrm{mask}}=\Delta\tau_{\mathrm{mask}}=0.1$, all remaining slots must unmask (`1.0`), whereas the cosine first-order derivative approximation gives `1.99589`—exceeding `1.0`—so production samplers must use the exact finite difference.

</details>

<a name="sec-17-4-2"></a>

### 17.4.2 $\sigma$-VAE Lyapunov Stability Lower Bound and Dual-Band Shannon Upper Bounds

Under the isotropic stationary linear Gaussian process $\mathbf{z}_{t+1} = a\mathbf{z}_t + \mathbf{u}_t$ (per-dim variance $\sigma_z^2$) with coupled ridge-shrunk feedback $\lambda_{\mathrm{cl}} = \gamma(a+\eta)$, the error recursion $\mathbf{e}_{t+1} = \lambda_{\mathrm{cl}}\mathbf{e}_t + \boldsymbol{\xi}_t$ stays bounded iff $|\lambda_{\mathrm{cl}}| < 1$, giving the stability floor:

$$\frac{\sigma_z^2}{\sigma_z^2 + \sigma_{\mathrm{inj}}^2}(a + \eta) < 1 \iff \sigma_{\mathrm{inj}} > \sigma_{\min} \triangleq \sigma_z\sqrt{\max(a + \eta - 1,\; 0)} \tag{17-26}$$

Here $\sigma_{\min}$ is the minimum noise scale preventing open-loop divergence (`0.1414` in our baseline). The pure-noise steady floor is $\sqrt{\sigma_\xi^2/(1-\lambda_{\mathrm{cl}}^2)} = \mathbf{0.0637}$, while adding `0.15` ridge-shrinkage bias brings `E17-03`'s measured terminal RMS to `0.0944`. Simultaneously requiring a $D$-dimensional latent at rate $f_r$ to carry at least $R_{\min}$ (`bps`) via $f_r\cdot\frac{D}{2}\log_2(1+\sigma_z^2/\sigma_{\mathrm{inj}}^2) \ge R_{\min}$ yields the Shannon ceiling:

$$\sigma_{\mathrm{inj}} \le \sigma_{\max} \triangleq \frac{\sigma_z}{\sqrt{2^{2 R_{\min} / (D f_r)} - 1}} \tag{17-27}$$

Here $\sigma_{\max}$ prevents posterior collapse. Substituting $f_r = 7.5\ \mathrm{Hz}$ and $\sigma_z = \sqrt{0.5} \approx 0.7071$ compares three latent-dimension regimes:

| Architecture (Latent $D$) | Target Floor $R_{\min}$ | Exponent $2R_{\min}/(D f_r)$ | Ceiling $\sigma_{\max}$ | Corridor vs. $\sigma_{\min}=0.1414$ |
|---|---:|---:|---:|---|
| Single-stream ($D=64$) | `1,000 bps` | `4.167` | **`0.172`** | Tight band `[0.1414, 0.172]` open |
| Dual-stream ($D=64$) | `500 bps` | `2.083` | **`0.393`** | Wide band `[0.172, 0.393]` holds `0.35` (`562.9 bps`) |
| Narrow counterexample ($D=16$) | `1,000 bps` | `16.667` | **`0.0022`** | $\sigma_{\max}\ll\sigma_{\min}$; corridor closed |

---

<a name="sec-17-5"></a>

## 17.5 Failure-Boundary Summary, Audio Index, and 14 Zero-GPU Exercises (E17-01 – E17-14)

<a name="sec-17-5-1"></a>

### 17.5.1 Chapter Failure Boundaries and Paradigm Selection Matrix

| Mechanism & Flagships | Best-Fit Scenario | One-Sentence Falsifiable Failure Boundary | Engineering Mitigation |
|---|---|---|---|
| **Variational Gaussian AR (MELLE)** | Lightweight single-stage VQ-free short/medium TTS | Pure $L_2$ regression blurs formants and freezes frames; unimodal Gaussians miss multimodal prosody | Add spectral flux $\mathcal{L}_{\mathrm{flux}}$; upgrade long utterances to $\sigma$-VAE + diffusion head |
| **$\sigma$-VAE + NTD / LSD (VibeVoice, CALM/Pocket-TTS)** | Long dialogues or high-fidelity CPU edge streaming | Without $\sigma$-VAE, $\lambda_{\mathrm{cl}}>1$ diverges within tens of seconds; excess noise collapses capacity; multi-step heads fail CPU real-time | Pin $\sigma$ in `[0.1414, 0.172]` (single) or `[0.172, 0.393]` (dual); use 1-step LSD head on CPU |
| **Asymmetric 16→48 kHz VAE + Patch CFM (VoxCPM2)** | Studio `48 kHz` high-similarity zero-shot synthesis | Asymmetric upsampling hallucinates prior highs rather than restoring physical overtones or industrial signatures | Anchor semantics with `512×9` semi-discrete FSQ; keep native `48 kHz` inputs for metrology |
| **Absorbing Diffusion, Block Diffusion & VRPO (DIFFA-2, LLaDA-TTS, OmniVoice, Chatterbox-Flash)** | Zero-shot word editing, 600+ lang TTS, parallel audio QA | Full diffusion disables KV cache and ties TTFA to full length; $S\le 2$ creates seams; naive DPO-ELBO suffers high variance and Jensen bias | Stream via Block Diffusion ($B_{\mathrm{blk}}=16$); align with VRPO ($n_{\mathrm{mask}}=1$ + antithetic pairing) |

<details data-pdf-mode="open-compact"><summary>Audio Index: All 6 Deterministic 16 kHz / 2.56 s Zero-GPU Audition Clips (Shared Export Gain 1.0752)</summary>

All 6 clips are deterministically processed from the same real English male speech master (`en_male_clean.wav`) by [`generate_ch16_audio.py`](../codes/chapters/ch16/examples/generate_ch16_audio.py) (full metadata in [`MANIFEST.json`](../codes/chapters/ch16/audio/MANIFEST.json); never per-file peak-normalized; lower volume before listening):

| Clip File & Section | RMS / Peak (dBFS) | Log-Mel RMSE | Focus Timestamps & Core Diagnosis |
|---|---:|---:|---|
| [`ch16_ref_clean_phrase.wav`](../codes/chapters/ch16/audio/ch16_ref_clean_phrase.wav) (§17.1.1) | $-16.621$ / $-1.754$ | $0.0000$ | `0.00–2.56 s` clean real English male reference (`en_male_clean.wav`) |
| [`ch16_discrete_low_bitrate_buzz.wav`](../codes/chapters/ch16/audio/ch16_discrete_low_bitrate_buzz.wav) (§17.1.1) | $-14.394$ / $-1.412$ | $4.4871$ | `12.5 Hz` 4-centroid coarse collapse (coarse-only `8.8679`) plus HF metallic buzz |
| [`ch16_cont_ar_drift_no_sigma.wav`](../codes/chapters/ch16/audio/ch16_cont_ar_drift_no_sigma.wav) (§17.2.2) | $-17.669$ / $-4.397$ | $2.5970$ | First half `1.1080` → `1.28–2.56 s` second-half drift surges to **`3.4827`** |
| [`ch16_cont_ar_sigma_vae_stable.wav`](../codes/chapters/ch16/audio/ch16_cont_ar_sigma_vae_stable.wav) (§17.2.2) | $-16.943$ / $-3.495$ | $0.2910$ | `1.28–2.56 s` second-half RMSE held to **`0.3161`** (`11.02×` lower vs. no $\sigma$-VAE) |
| [`ch16_discrete_diff_2step.wav`](../codes/chapters/ch16/audio/ch16_discrete_diff_2step.wav) (§17.3.1) | $-18.127$ / $-3.399$ | $1.8078$ | `0.58–2.02 s` token acc `56.25%` (transition `42.86%`), harsh seam cuts |
| [`ch16_discrete_diff_8step.wav`](../codes/chapters/ch16/audio/ch16_discrete_diff_8step.wav) (§17.3.1) | $-16.638$ / $-1.754$ | **$0.0269$** | Acc climbs to **`100%`** (transition `100%`), clearly beating continuous $\sigma$-VAE (`0.2910`) |

</details>

<a id="sec-17-5-2"></a><a id="sec-17-5-3"></a>

<a name="sec-17-5-2"></a>

### 17.5.2 14 Zero-GPU Hands-On Exercises (4 Core + 10 Extended)

All 14 pure-NumPy zero-GPU exercises run via [`chapter16_experiments.py`](../codes/chapters/ch16/chapter16_experiments.py) backed by [`discrete_diffusion_toy.py`](../codes/chapters/ch16/core/discrete_diffusion_toy.py). From the repository root, the following commands reproduce every number and verify all 6 WAVs in under `0.3 s`:

```bash
.venv/bin/python -m codes.chapters.ch16.chapter16_experiments
.venv/bin/python -m codes.chapters.ch16.examples.generate_ch16_audio --check
```

| Exercise Tier | Recommended IDs | Core Training Objective |
|---|---|---|
| **Tier 1: Warm-Up** | [E17-01](#e17-01), [E17-04](#e17-04), [E17-07](#e17-07) | Discrete vs. continuous capacity, VibeVoice stride chain, VoxCPM2 asymmetric upsampling |
| **Tier 2: Core Hand Checks** | [E17-02](#e17-02), [E17-06](#e17-06), [E17-08](#e17-08), [E17-11](#e17-11) | MELLE Gaussian NLL & flux, Pocket-TTS RTF, absorbing weight leveling, block diffusion speedup |
| **Tier 3: Zero-GPU Simulation** | [E17-03](#e17-03), [E17-05](#e17-05), [E17-09](#e17-09), [E17-10](#e17-10) | $\sigma$-VAE dual corridor, LSD curvature error, unmasking transition & zero-shot editing |
| **Tier 4: ★ Alignment & Theory** | [E17-12](#e17-12), [E17-13](#e17-13), [E17-14](#e17-14) | VRPO finite-difference gradients, antithetic variance/bias cut, continuous ELBO zero-gap theorem |

#### 4 Core Required Exercises (`E17-03 / E17-08 / E17-11 / E17-13`)

<a id="e17-03"></a>

#### E17-03: `[Experiment · Zero-GPU]` Continuous AR Exposure-Bias Drift and $\sigma$-VAE Lyapunov Stability

**Prompt**: On `chapter16_experiments.py`'s `120`-step, `8D` sinusoidal latent rollout (40 trials, $\sigma_z^2 \approx 0.50, a=0.96, \eta=0.08$, step noise `0.035`): (1) compute by hand via Eqs. `(17-26)`–`(17-27)` the critical stability floor $\sigma_{\min}$, closed-loop eigenvalue $\lambda_{\mathrm{cl}}$ for $\sigma_{\mathrm{inj}}\in\{0.0, 0.35\}$, and the `1,000 bps` single-stream ceiling $\sigma_{\max}^{(1\mathrm{k})}$ vs. `500 bps` dual-stream ceiling $\sigma_{\max}^{(500)}$ at $D=64, f_r=7.5\ \mathrm{Hz}$; (2) run the script to verify terminal RMS and capacity at $\sigma_{\mathrm{inj}}\in\{0.0, 0.35, 2.0\}$.

<details><summary>Reference Solution</summary>

1. Hand calculation: $\sigma_{\min} = \sqrt{0.50\times 0.04} = \mathbf{0.1414}$; at $\sigma_{\mathrm{inj}}=0$, $\lambda_{\mathrm{cl}}=\mathbf{1.0400}$; at $\sigma_{\mathrm{inj}}=0.35$, $\gamma=0.8032 \implies \lambda_{\mathrm{cl}}=\mathbf{0.8353}<1$. By Eq. `(17-27)`, the single-stream `1,000 bps` ceiling is **`0.172`** and the dual-stream `500 bps` residual ceiling is **`0.393`**; $\sigma=0.35$ carries **`562.9 bps`**, squarely inside the dual-stream band.
2. Zero-GPU run: $\sigma=0.0$ diverges to terminal RMS **`12.6183`**; $\sigma=0.35$ holds steady at **`0.0944`** (`133.7×` lower; empirical latent SNR `5.932 dB`, slightly above the `0.0637` pure-noise floor due to ridge bias); $\sigma=2.0$ collapses capacity to **`0.0849 bits/dim`**. Do not confuse $\sigma_z^2=0.50$ with $\sigma_z=0.50$.

</details>

<a id="e17-08"></a>

#### E17-08: `[Core · Derivation & Experiment]` Absorbing Diffusion Linear vs. Cosine Schedules and Empirical Mask Rate

**Prompt**: Compare the linear schedule $\bar{\alpha}_{\tau_{\mathrm{mask}}}=1-\tau_{\mathrm{mask}}$ and cosine schedule $\bar{\alpha}_{\tau_{\mathrm{mask}}}=\cos(\frac{\pi}{2}\tau_{\mathrm{mask}})$ via Eqs. `(17-13)`–`(17-14)`: (1) compute by hand $w_{\mathrm{lin}}(0.25)$, cosine mask probability and $w_{\mathrm{cos}}(0.25)$, and cosine mask probability at $\tau_{\mathrm{mask}}=0.50$, and verify that the 4-word phrase `"It will rain today"` levels at **`2.7726 nats`** for both $\tau_{\mathrm{mask}}=0.25$ and $0.75$; (2) run the script over `20,000` token draws to check empirical mask rates at linear `0.40` and cosine `0.50`.

<details><summary>Reference Solution</summary>

1. Analytic hand check: $w_{\mathrm{lin}}(0.25)=1/0.25=\mathbf{4.0}$; cosine at `0.25` has mask rate $1-\cos(\pi/8)=\mathbf{0.0761}$ and derivative $\frac{\pi}{2}\sin(\pi/8)\approx 0.60111 \implies w_{\mathrm{cos}}(0.25)=\mathbf{7.8969}$; cosine at `0.50` has mask rate **`0.2929`**. For `"It will rain today"` at `0.6931 nats/word`, masking 1 word gives `0.6931 × 4.0 = 2.7726 nats` and masking 3 words gives `2.0794 × 1.3333 = 2.7726 nats`—leveling out identically.
2. Empirical draw check: linear `0.40` yields empirical mask rate **`0.4037`** (theory `0.4000`, deviation `1.07` standard errors); cosine `0.50` yields **`0.2946`** (theory `0.2929`, deviation `0.53` standard errors). Remember the chain-rule factor $\frac{\pi}{2}$ when differentiating the cosine schedule.

</details>

<a id="e17-11"></a>

#### E17-11: `[Core · Derivation & Experiment]` Streaming Block Diffusion KV-Cache Speedup and Dual-Limit Check

**Prompt**: At $L_p=32, L=128, f_r=12.5\ \mathrm{Hz}$ using Eq. `(17-16)`: (1) compute by hand the attention-pair ratio between full-sequence diffusion ($S_{\mathrm{full}}=32$) and block diffusion ($B_{\mathrm{blk}}=16, S_{\mathrm{blk}}=4$); (2) run the script to compare TTFA across all three paradigms and verify the $B=1, S_{\mathrm{blk}}=1$ and $B=L, L_p=0$ degenerate limits at $L=64$.

<details><summary>Reference Solution</summary>

1. Attention pairs: $\mathcal{C}_{\mathrm{full}} = 32\times 160^2 = \mathbf{819{,}200}$; summing 8 blocks gives $\sum_{b=0}^{7}(48+16b)=832$, multiplied by $64$ for $\mathcal{C}_{\mathrm{block}} = \mathbf{53{,}248}$—a **`15.38×`** compute reduction.
2. Script verification: TTFA drops from **`455.68 ms`** (full diffusion) to **`17.23 ms`** (block diffusion, **`26.45×`** faster, close to pure AR's **`4.01 ms`**); both degenerate limits match with exact relative error **`0.0`**.

</details>

<a id="e17-13"></a>

#### E17-13: `[Challenge ★ · Experiment]` VRPO Fixed-Budget Variance Reduction and Nonlinear Jensen Bias

**Prompt**: Run `E17-13` (seed `1513`, 240 trials) under fixed budget $N_{\mathrm{mc}}=n_{\tau_{\mathrm{mask}}}\times n_{\mathrm{mask}}=8$ with $L=16, \beta_{\mathrm{DPO}}=0.25$. Using Eqs. `(17-18)` and `(17-22)`–`(17-23)`, compare preference-margin variance, pair correlation $\rho$, and Jensen bias across naive `1×8`, VRPO optimal `8×1`, and VRPO antithetic pairing.

<details><summary>Reference Solution</summary>

1. Allocation shift (`1×8 → 8×1`): variance drops from **`3.4186`** to **`0.9498`** (`3.60×` lower) and Jensen bias drops from **`0.02284`** to **`0.00820`**.
2. Antithetic pairing: pair correlation **$\rho = -0.4769$** slashes variance further to **`0.5753`** (**`5.94×`** cumulative cut) and Jensen bias to **`0.00356`** (**`6.4×`** cut) using 4 complementary pairs—still `8` total forward passes with zero extra compute.

</details>

<details><summary>Extended Exercises: Capacity, MELLE, LSD, VoxCPM2, Editing & Zero-Gap ELBO (10 Problems)</summary>

> Covered IDs: `E17-01`, `E17-02`, `E17-04`, `E17-05`, `E17-06`, `E17-07`, `E17-09`, `E17-10`, `E17-12`, `E17-14`.

<a id="e17-01"></a>

#### E17-01: `[Warm-Up · Hand Calculation]` Discrete Multi-Codebook Overhead vs. Continuous Gaussian Latent Capacity

**Prompt**: For `10 s` of `24 kHz` speech at `12.5 Hz`, compare via Eq. `(17-1)` an 8-codebook discrete RVQ ($V_q=2{,}048$) against a 32D `20 dB` continuous Gaussian latent stream in compression ratio, bitrate, Delay Pattern lag, sequence length, and capacity ratio.

<details><summary>Reference Solution</summary>

Discrete stream: **`1,920×`** compression (`80 ms` frame, `125` frames), **`1,100.0 bps`**, **`560.0 ms`** Delay Pattern lag, and **`1,000`** flattened tokens. The 32D continuous stream needs only **`125`** frames, carries `106.53 bits/frame` (**`1,331.6 bps`**), and achieves a **`1.211×`** capacity ratio.

</details>

<a id="e17-02"></a>

#### E17-02: `[Core · Derivation & Experiment]` Diagonal Gaussian NLL Limit, Target-Centered KL, and MELLE Flux

**Prompt**: (1) Compute NLL and isotropic deviation for $\mathbf{z}_t=[1.2,-0.4,0.8,-0.6]^\top, \boldsymbol{\mu}_t=[1.0,-0.5,0.6,-0.3]^\top, \sigma=0.5$; (2) evaluate MELLE's target-centered KL against $\mathcal{N}(\mathbf{y}_t^{\mathrm{gt}}, \mathbf{I})$ at $\boldsymbol{\mu}_t=\mathbf{y}_t^{\mathrm{gt}}$ and $\boldsymbol{\mu}_t=\mathbf{0}$ ($\boldsymbol{\sigma}_t=\mathbf{1}$); (3) run `E17-02` ($24\times 16$ spectrogram, $\lambda_{\mathrm{KL}}=0.01, \lambda_{\mathrm{flux}}=0.5$) comparing frame-copying against dynamic tracking.

<details><summary>Reference Solution</summary>

1. 4D NLL is **`1.2632 nats`** with exact **`0.0`** deviation from the isotropic formula.
2. $\boldsymbol{\mu}_t=\mathbf{y}_t^{\mathrm{gt}}, \boldsymbol{\sigma}_t=\mathbf{1}$ gives exact KL **`0.0`**; $\boldsymbol{\mu}_t=\mathbf{0}, \boldsymbol{\sigma}_t=\mathbf{1}$ raises per-frame mean KL to **`4.4604`** (zero only if targets are all zero).
3. Stagnant copying yields $\mathcal{L}_{\mathrm{flux}}=\mathbf{0.0}$ and total loss **`8.2835`**; dynamic prediction lowers per-frame mean flux to **`-3.4561`** (sum scale `-79.4897`) and total loss to **`0.6200`**.

</details>

<a id="e17-04"></a>

#### E17-04: `[Warm-Up · Hand Calculation]` VibeVoice Stride Chain and 64k Context 90-Minute Horizon

**Prompt**: Using Eq. `(17-6)`, verify total compression, frame rate, frame duration, and 90-minute frame count for `24 kHz` strides `[8, 5, 5, 4, 2, 2]`. Reserving `20%` of `65,536` slots for text (`52,428` audio slots left), compare max minutes across `7.5 Hz`, `12.5 Hz` single-stream, and `50 Hz` flattened 8-RVQ.

<details><summary>Reference Solution</summary>

Total compression **`3,200×`**, frame rate **`7.5 Hz`**, frame duration **`133.333 ms`**, and **`40,500`** frames for 90 minutes. Max 64k durations are **`116.51 min`**, **`69.90 min`**, and **`2.18 min`** (over `53×` spread).

</details>

<a id="e17-05"></a>

#### E17-05: `[Experiment · Zero-GPU]` CALM / LSD 1-Step Flow Map vs. Multi-Step CFM ODE Solvers

**Prompt**: Run `E17-05` on the 4D spiral flow ($\omega=2.4\ \mathrm{rad}$) from Eqs. `(17-8)` and `(17-10)`, verifying LSD single-step error, semigroup consistency error, Lagrangian PDE residual at $\tau=0.45$, and CFM Euler (1/4/16 steps) vs. midpoint (4/16 steps).

<details><summary>Reference Solution</summary>

LSD achieves **`0.0`** single-step and semigroup error with **`1.41e-10`** central-difference PDE residual; CFM Euler 1/4/16-step errors are **`8.0829 / 1.3596 / 0.0408`**, and midpoint 4/16-step errors are **`0.2126 / 0.0153`**.

</details>

<a id="e17-06"></a>

#### E17-06: `[Core · Derivation & Experiment]` Pocket-TTS Temperature Prior, Latent CFG, and CPU Real-Time Factor

**Prompt**: Using Eq. `(17-11)` with $T_{\mathrm{temp}}=0.7, w_{\mathrm{cfg}}=2.0$, compute the prior std and check the CFG velocity norm at $\tau=0.25$. Under a `12.5 Hz` (`80 ms/frame`) CPU budget (`11.0 ms` backbone, `2.0 ms` per flow pass), compare 1-step LSD against 16-step CFG (32 NFE) in RTF, RTFx, and speedup.

<details><summary>Reference Solution</summary>

Prior std $\sqrt{0.7}=\mathbf{0.83666}$, CFG velocity norm **`14.0597`**. One-step LSD runs in `13.0 ms` ($\mathrm{RTF}=\mathbf{0.1625}$, **`6.154×` real-time**), versus `75.0 ms` ($\mathrm{RTF}=\mathbf{0.9375}$) for 16-step CFG—a **`5.769×`** end-to-end speedup.

</details>

<a id="e17-07"></a>

#### E17-07: `[Warm-Up · Hand Calculation]` VoxCPM2 Asymmetric 16→48 kHz AudioVAE V2 and Semi-Discrete FSQ Capacity

**Prompt**: Using Eq. `(17-12)` for `16 kHz` input, `48 kHz` output, encoder strides `[2, 5, 8, 8]`, decoder strides `[8, 6, 5, 2, 2, 2]`, patch size $P=4$, and 512D 9-level FSQ, verify downsampling/upsampling ratios, rates, Nyquist gain, and bits per patch.

<details><summary>Reference Solution</summary>

$R_{\mathrm{enc}}=\mathbf{640}$, $R_{\mathrm{dec}}=\mathbf{1{,}920}$, $\rho_{\mathrm{asym}}=\mathbf{3.0}$, Nyquist bandwidth gain **`+16.0 kHz`** (`8 → 24 kHz`), latent rate **`25.0 Hz`**, patch rate **`6.25 Hz`**, and FSQ capacity $512\log_2 9=\mathbf{1{,}623.0\ \mathrm{bits/patch}}$ with all **`9`** grid levels active.

</details>

<a id="e17-09"></a>

#### E17-09: `[Experiment · Zero-GPU]` Iterative Unmasking Step Curve and Confidence vs. Negative-Entropy vs. Random

**Prompt**: Run `E17-09` ($L=64, V=12$, 12-seed mean, cosine schedule) to record confidence unmasking accuracy across $S\in\{1, 2, 4, 8, 16\}$, and compare confidence, Eq. `(17-15)` negative entropy, and random unmasking at $S=8$.

<details><summary>Reference Solution</summary>

Confidence curve: $S=1$ **`0.4779`** (~`47.8%`), $S=2$ **`0.7240`**, $S=4$ **`0.9909`** (phase-transition knee), $S=8$ **`0.9961`**, $S=16$ **`1.0000`**. At 8 steps: confidence **`0.9961`** $>$ negative entropy **`0.8503`** $>$ random **`0.6901`**.

</details>

<a id="e17-10"></a>

#### E17-10: `[Experiment · Zero-GPU]` Omni-Diffusion Tail Position Penalty and LLaDA-TTS Zero-Shot Word Editing

**Prompt**: Run `E17-10`: (1) on $L=140$ with 10-step linear negative-entropy unmasking, compare mean unmasking round of the final 40 tokens without penalty vs. Eq. `(17-17)` at $\gamma_p=0.5$; (2) on $L=100$ replacing span `[40, 52)` with margin $C=5$, compute total masked tokens and verify exterior modifications and edited-span accuracy.

<details><summary>Reference Solution</summary>

(1) Final-40 mean unmasking round shifts from **`4.725`** to **`7.900`**; (2) masked span expands to `[35, 57)` (`22` tokens), yielding **`0`** exterior edits and **`1.0` (`100%`)** edited-span accuracy after 8 redraw steps.

</details>

<a id="e17-12"></a>

#### E17-12: `[Challenge ★ · Experiment]` VRPO Discrete-Diffusion DPO-ELBO Loss and Finite-Difference Gradient Check

**Prompt**: Run `E17-12` ($N_{\mathrm{mc}}=4, L=6, V=5, \beta_{\mathrm{DPO}}=0.15$, seed `1512`) and verify via Eqs. `(17-19)`–`(17-21)` the preference margin $\hat{\Delta}_{\mathrm{ELBO}}$, DPO-ELBO loss, and max gradient error against central finite differences at step $10^{-6}$.

<details><summary>Reference Solution</summary>

$\hat{\Delta}_{\mathrm{ELBO}}=\mathbf{-1.105607}$, hand check $\ln(1+e^{0.165841})=\mathbf{0.779502}$; analytic gradients across 3 preferred and 2 dispreferred logit coordinates match central finite differences to **`8.79e-11`**.

</details>

<a id="e17-14"></a>

#### E17-14: `[Challenge ★ · Derivation & Experiment]` Continuous-Time Zero-Gap Absorbing ELBO and Mutual Information Theorem

**Prompt**: Run `E17-14` (strongly coupled $4\times 4$ joint distribution, 400-point Gauss–Legendre quadrature) and verify via Eqs. `(17-24)`–`(17-25)` the joint entropy $H(X_1,X_2)$, mutual information $I(X_1;X_2)$, linear and cosine Bayes-optimal gaps, and factorized excess loss.

<details><summary>Reference Solution</summary>

Joint entropy **`2.044659 nats`**, mutual information **`0.521609 nats`**; Bayes-optimal gaps **`0.0`** (linear) and **`8.88e-16`** (cosine); factorized negative ELBO rises to **`2.566268 nats`**, matching mutual information with **`0.0`** error.

</details>

</details>

---

## Further Reading & Core References

1. **Tokenizer-Free Continuous Latent Audio LMs**: DiffVoice (`arXiv:2304.11750`); DiTTo-TTS (`arXiv:2406.11427`); MELLE (`arXiv:2407.08551`); Transfusion (`arXiv:2408.11039`); SALAD (`arXiv:2410.16048`); DiTAR (`arXiv:2502.03930`); FELLE (`arXiv:2502.11128`); Flow Map Matching & LSD (`arXiv:2406.07507`, NeurIPS 2025 `arXiv:2505.18825`); Microsoft VibeVoice (`arXiv:2508.19205`, podcast repo withdrawn 2025-09, pivoted to `VibeVoice-Realtime-0.5B` and `VibeVoice-ASR` `arXiv:2601.18184`); Kyutai CALM & Pocket-TTS (`arXiv:2509.06926`, ICLR 2026); MingTok-Audio (`arXiv:2511.05516`); Qwen3-TTS (`arXiv:2601.15621`); OpenBMB VoxCPM2 (`arXiv:2606.06928`); Hojo-TTS-Light V2 (`arXiv:2612.20795v1`); AudioCALM (`arXiv:2606.23080`, 2026, general-audio continuous AR framework distinct from text LLM CALM).
2. **Absorbing-Mask Discrete Diffusion, Block Diffusion, VRPO & Broader dLLMs**: MDLM (`arXiv:2406.07524`, NeurIPS 2024); LLaDA (`arXiv:2502.09992`); ReMDM (`arXiv:2503.00307`); Block Diffusion / BD3-LM (`arXiv:2503.09573`, ICLR 2025); LLaDA 1.5 / VRPO (`arXiv:2505.19223`); DIFFA (`arXiv:2507.18452`) & DIFFA-2 (`arXiv:2601.23161`); Whisper-LLaDA (`arXiv:2509.16622`); Omni-Diffusion (`arXiv:2603.06577`); LLaDA-TTS (`arXiv:2603.26364`); **OmniVoice** (`arXiv:2604.00688`, Next-gen Kaldi / k2-fsa 600+ language discrete diffusion TTS); **Chatterbox-Flash** (`arXiv:2605.30748`, Resemble AI 8-step block diffusion); DiffusionGemma (`arXiv:2608.00146`) & frozen-diffusion ASR (`arXiv:2607.13013`); industrial and multimodal dLLM landmarks: Mercury (Inception Labs), Seed Diffusion (ByteDance), Gemini Diffusion (Google DeepMind), LLaDA-V, and D-AR.
3. **Cross-Track Speech Editing & Voice Conversion**: kNN-VC (`arXiv:2305.18975`, MIT); FluentEditor / 2 (`arXiv:2309.11725`, `2410.03719`); Meta Audiobox (`arXiv:2312.15821`); Seed-VC (`arXiv:2411.09943`, GPL-3.0 `L23`); Vevo (`arXiv:2502.07243`, ICLR 2025, MIT code / Emilia CC-BY-NC-4.0 weights `L05`); Step-Audio-EditX (`arXiv:2511.03601`, Apache-2.0); Audio-Omni (`arXiv:2604.10708`); FlowEdit (`arXiv:2606.20518`).
