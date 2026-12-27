# Chapter 17: Extension I — Tokenizer-Free Continuous & Discrete Diffusion LMs

🌐 [简体中文](../chapters/17_continuous-and-diffusion-audio-lm.md) ｜ **English**

> **Volume II Positioning & Reading Guide**: This chapter belongs to **Volume II: Advanced Frontier Topics**, an independent elective module that does not block sequential reading of Volume I. Estimated deep-reading time is **45–60 minutes** (sources verified as of `2026-12-25`).
>
> - **Prerequisites**: Familiarity with neural audio codecs in [Chapter 3](03_neural-codecs-tokenizers.md), continuous flow-matching TTS in [Chapter 5 §5.2](05_tts-speech-generation.md#sec-5-2), and preference alignment plus streaming inference in [Chapters 12–14](12_multimodal-sft-and-preference.md).
> - **Reading Roadmap**: Focus on four core mechanisms—**continuous Shannon capacity** (§17.1), **$\sigma$-VAE stability corridors and 1-step flow-map distillation** (§17.2), **block-diffusion KV reuse and VRPO variance reduction** (§17.3), and **stability-bound derivations** (§17.4, skimmable on a first pass). Quarterly benchmark tables, flagship model rosters, and four-tier license audits live in the [Ecosystem & Compliance Atlas](../site_en/ecosystem.html#tab-sota) and [HB-06 §2.3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-2-3).
> - **Code, Audio & Interactive Labs**: The zero-GPU Python kernels and listening clips retain the legacy directory prefix `ch16` (entry [`chapter16_experiments.py`](../codes/chapters/ch16/chapter16_experiments.py), audio [`generate_ch16_audio.py`](../codes/chapters/ch16/examples/generate_ch16_audio.py)). Chapter exercises and the unified `omni_lab.py` CLI use `E17-01`–`E17-14`, paired with [Sim-14 Micro-Simulator](../assets/readme/lab/sim14_masked_diffusion_lm.html?lang=en) and [Lab 3](../assets/readme/lab/lab03_flow_matching_ode.html?lang=en).

Imagine finishing a 10-second voiceover only to catch a mispronounced word at second 4. An autoregressive speech language model behaves like a mechanical typewriter: it moves strictly left to right and cannot revise that single word in place while matching both the preceding and following prosody. Meanwhile, quantizing continuous speech into discrete tokens turns an oil painting into coarse mosaic tiles—too few codebooks introduce metallic buzz, whereas stacking eight layers inflates sequence length and memory latency. Building directly on continuous flow-matching synthesis from [Chapter 5 §5.2](05_tts-speech-generation.md#sec-5-2), this chapter dissects **Paradigm F** along two orthogonal axes:

- **Track F-A (Tokenizer-Free Continuous Latent LMs)**: Drop the discrete VQ/RVQ bottleneck so a causal backbone drives a continuous sampling head directly (MELLE, VibeVoice $\sigma$-VAE, CALM / Pocket-TTS 1-step flow maps, and VoxCPM2 asymmetric codecs).
- **Track F-B (Absorbing-Mask Discrete Diffusion & Block Diffusion)**: Replace left-to-right decoding with bidirectional parallel unmasking and inter-block causal KV caching (absorbing-state ELBO, BD3-LM block diffusion, and VRPO antithetic alignment).

### Core Symbols & Unified Time-Axis Convention

Continuous flow matching, DDPM denoising, and absorbing-mask diffusion often use opposing time directions across papers. To eliminate sign confusion, this chapter uses only **two unified flow-time variables**:

- **Forward generation time $\tau \in [0, 1]$**: $\tau = 0$ is pure Gaussian noise and $\tau = 1$ is the clean acoustic target. ODE and LSD flow-map inference march **forward along $\tau: 0 \to 1$**, matching OT-CFM in [Chapter 5 §5.2](05_tts-speech-generation.md#sec-5-2).
- **Reverse noise / mask time $\tau_{\mathrm{rev}} \in [0, 1]$**: $\tau_{\mathrm{rev}} = 0$ is clean data and $\tau_{\mathrm{rev}} = 1$ is pure Gaussian noise (DDPM) or all-masked `[M]` (discrete diffusion). Denoising and unmasking run **in reverse along $\tau_{\mathrm{rev}}: 1 \to 0$**, corresponding to $\tau_{\mathrm{ddpm}}$ and $\tau_{\mathrm{mask}}$ in figures and [Appendix C §23.2](23_appendix-advanced-math.md#sec-23-2).

| Symbol | Meaning & Engineering Intuition | First Seen |
|---|---|---|
| $C_{\mathrm{frame}},\ R_{\mathrm{cont}}$ | Effective Shannon capacity per continuous frame (`bits/frame`) and equivalent bitrate (`bps`) | §17.1.1 |
| $\boldsymbol{\mu}_t,\ \boldsymbol{\sigma}_t,\ \mathcal{L}_{\mathrm{flux}}$ | Variational Gaussian mean, standard deviation, and negative-$L_1$ spectral flux loss preventing frame freezing | §17.2.1 |
| $\sigma_{\mathrm{inj}},\ \lambda_{\mathrm{cl}},\ \sigma_{\min},\ \sigma_{\max}$ | $\sigma$-VAE injected noise scale, closed-loop error spectral radius ($\lvert\lambda_{\mathrm{cl}}\rvert < 1$ stable), and dual-band corridor bounds | §17.2.2 |
| $f_\phi(\cdot,\tau_{\mathrm{src}},\tau_{\mathrm{dst}},\mathbf{h}_t)$ | Two-time LSD flow-map head compressing a curved multi-step ODE into a 1-step chord | §17.2.3 |
| $\bar{\alpha}_{\tau_{\mathrm{rev}}},\ w(\tau_{\mathrm{rev}})$ | Token survival probability and continuous-time ELBO hazard weight under reverse mask time | §17.3.1 |
| $B_{\mathrm{blk}},\ S_{\mathrm{blk}}$ | Block-diffusion width and intra-block parallel unmasking steps (causal KV across blocks, bidirectional inside) | §17.3.2 |
| $N_{\mathrm{mc}},\ \rho$ | Fixed VRPO forward-pass budget and antithetic pair correlation ($\rho < 0$ yields net variance reduction) | §17.3.3 |

---

<a name="sec-17-1"></a>

## 17.1 Why Go Beyond Discrete Tokenizers: Continuous Capacity & Paradigm F

<a name="sec-17-1-1"></a>

### 17.1.1 Physical & Information-Theoretic Intuition: Three Costs of Discrete Tokenization

When codecs shrink frame rates and codebook counts to fit LLM context windows, discretization imposes three coupled penalties. First comes an **irreversible rate-distortion ceiling**: a frame rate $f_r$ with $Q$ codebooks of size $V_q$ caps per-frame capacity at $\sum_{q=1}^Q \log_2 V_q$ bits, stripping breathiness, room decay, and fine fricatives at ultra-low bitrates. Second is the **multi-codebook latency and bandwidth wall**: flattening 8–16 codebooks expands context by $Q\times$, delay patterns add $(Q-1)$ frames of structural lag, and serial depth transformers become memory-bandwidth bound at small batch sizes. Third is **straight-through estimator (STE) gradient bias and codebook collapse**, which turns smooth pitch and formant contours into staircase jumps.

Compare an 8-codebook discrete stream against a 32-dimensional continuous latent stream for `24 kHz` speech at `12.5 Hz` (`80 ms/frame`, `125` frames over `10 s`, verified in `E17-01`):

| Ledger Metric | 8-RVQ Discrete Stream (Mimi, $V_q = 2{,}048$) | 32-D Continuous Latent Stream (CALM, `20 dB` SNR) |
|---|---|---|
| **Backbone length for `10 s`** | `1,000` flattened tokens (`8×` expansion) | **`125` frames** (1 slot per frame) |
| **Delay-pattern inherent lag** | $(8 - 1) \times 80 = \mathbf{560\ \mathrm{ms}}$ | **`0 ms`** (no codebook cascade lag) |
| **Effective capacity per frame** | $8 \times 11 = \mathbf{88\ \mathrm{bits/frame}}$ | **`106.53 bits/frame`** (Eq. 17-1) |
| **Equivalent information rate** | `1,100.0 bps` | **`1,331.6 bps`** (`1.21×` the discrete stream) |

A 32-D `float32` vector occupies `1,024` raw storage bits, so why compute effective capacity via SNR? Because VAE noise injection, encoding distortion, and prediction uncertainty act as an effective Gaussian noise floor that limits distinguishable states per dimension. Converting `20 dB` to linear power ratio $\mathrm{SNR} = 10^{20/10} = 100$ and summing $\frac{1}{2}\log_2(1 + \mathrm{SNR})$ across $D$ real dimensions gives:

$$
\begin{aligned}
C_{\mathrm{frame}} &= \frac{D}{2}\log_2\!\bigl(1 + \mathrm{SNR}\bigr) = 16 \times \log_2(101) \approx 106.53\ \mathrm{bits/frame}, \\
R_{\mathrm{cont}} &= f_r\,C_{\mathrm{frame}} \approx 1{,}331.6\ \mathrm{bps}
\end{aligned} \tag{17-1}
$$

Here, $D = 32$ is the continuous latent dimension per frame, $\mathrm{SNR} = 100$ is the linear signal-to-noise power ratio, and $f_r = 12.5\ \mathrm{Hz}$ is the latent frame rate. A single continuous vector surpasses an 8-layer discrete stream in effective capacity without stretching backbone sequence length or paying delay-pattern lag.

> **Listen & Verify 17-A `[Real-Speech Master Derived]`: Clean Continuous Speech vs. Coarse-Quantized Metallic Buzz (shared gain `1.0752`; lower volume first)**
>
> Both `2.56 s` clips derive from the same real English male master (`en_male_clean.wav`). The degraded clip applies `12.5 Hz` (`80 ms`) 4-centroid coarse quantization, `3.6 kHz` narrowband truncation, amplitude rounding, and high-frequency buzz at `4.65 / 5.45 / 6.35 kHz` (quantization-only, buzz-only, and combined log-Mel RMSE are `8.87`, `4.23`, and `4.49`):
>
> | Audio Clip | Listening Focus & Timestamps | Log-Mel RMSE | Physical Diagnosis |
> |---|---|---:|---|
> | [`ch16_ref_clean_phrase.wav`](../codes/chapters/ch16/audio/ch16_ref_clean_phrase.wav) | `0.00–2.56 s` dry real male reference | `0.00` | Smooth $f_0$ glide and continuous spectral envelope |
> | [`ch16_discrete_low_bitrate_buzz.wav`](../codes/chapters/ch16/audio/ch16_discrete_low_bitrate_buzz.wav) | Focus on `0.58–2.02 s` timbre steps and metallic buzz | `4.49` | Coarse spectral collapse combined with high-band buzz |

<a name="sec-17-1-2"></a>

### 17.1.2 Paradigm F Coordinate System & Architectural Comparison

| Dimension | Paradigm C/D (Discrete AR) | Paradigm E (Thinker–Talker) | Track F-A (Continuous Latent LM) | Track F-B (Absorbing Discrete Diffusion LM) |
|---|---|---|---|---|
| **Audio representation** | Single/multi-codebook RVQ or Split-RVQ | Continuous input + multi-codebook output | Continuous Mel or AudioVAE / $\sigma$-VAE | Discrete tokens + `[M]` absorbing state |
| **Sequence decoding** | Left-to-right autoregressive | Thinker text + causal Talker | Causal backbone + per-frame/chunk continuous head | Bidirectional parallel unmasking or **block diffusion** |
| **Core bottlenecks** | Codebook collapse, depth memory traffic, drift | Dual-KV orchestration and alignment | **Continuous exposure bias**, multimodal blur, NFE | Streaming constraints, ELBO variance, and **VRPO** |
| **In-place editing** | Causal mask cannot see right-side prosody | Requires local re-synthesis | Local flow matching infills, backbone stays causal | **Native zero-shot seamless insert/delete/replace** |

![Figure 132: Paradigm F tokenizer-free continuous latent architectures comparing Kyutai CALM / Pocket-TTS (12.5 Hz continuous Mimi-VAE plus 1-step LSD flow-map head) against Microsoft VibeVoice (7.5 Hz dual-branch sigma-VAE plus 4-layer streaming diffusion head vs. autoregressive MELLE)](../figures_en/fig132_concept_continuous_lm_calm_vibevoice.png)

**Figure 132** contrasts the two flagship engineering recipes in Track F-A. In panel `(a)`, Kyutai CALM / Pocket-TTS removes Mimi's RVQ so `12.5 Hz` continuous latents feed a causal LM, while a 1-step LSD flow-map head jumps straight across the curved ODE trajectory and avoids MSE mode averaging. In panel `(b)`, Microsoft VibeVoice compresses a 90-minute podcast into `40.5k` frames at `7.5 Hz` (fitting comfortably inside a `64K` context window) and clamps encoder posterior std $\sigma_\phi$ inside a stable band via $\sigma$-VAE. Note that the inset tracks encoder posterior std, which moves inversely to the upward-diverging rollout error curve in Figure 72(a).

> **Failure Boundary**: If your workload demands `< 500 bps` ultra-low-bitrate transport over weak links or drop-in compatibility with standard `vLLM` discrete serving kernels, low-frame-rate discrete codecs (Chapter 3) remain more practical. Conversely, an unregularized continuous autoregressive model drifts earlier on long utterances than discrete sampling.

---

<a name="sec-17-2"></a>

## 17.2 Tokenizer-Free Continuous Latent Audio LMs (MELLE, $\sigma$-VAE, LSD & Asymmetric VAE)

Once a language model outputs continuous vectors $\mathbf{z}_t \in \mathbb{R}^D$ directly, three issues hidden by discrete vocabularies surface immediately: **unimodal mean blur with frame freezing**, **open-loop continuous exposure bias**, and **multi-step NFE latency**. The four mechanisms below resolve them in sequence.

> **VAE & ELBO 101 Stepping-Stone**: A Variational Autoencoder (VAE) does not compress speech into a single rigid point; it encodes each frame as a Gaussian distribution $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\sigma}^2)$ and reconstructs from sampled latents. Its Evidence Lower Bound (ELBO) pulls two ropes at once—reconstruction fidelity and posterior alignment with a Gaussian prior—preventing the latent manifold from collapsing into a zero-variance razor edge.

![Figure 17-ARCH-1: Full architectural map of tokenizer-free continuous latent autoregressive models and absorbing-mask discrete diffusion routes (MELLE / VibeVoice / CALM / VoxCPM2 / DIFFA-2 / BD3-LM)](../figures_en/svg/svg_arch_ch17_continuous_diffusion_full_map.svg)

**Figure 17-ARCH-1** organizes Paradigm F's six flagship systems into two orthogonal tracks across its top and bottom bands. The upper band traces four continuous-latent advances: MELLE breaks MSE blur with a variational Gaussian head and spectral flux loss; VibeVoice stabilizes `116.5 min` horizons with a `7.5 Hz` $\sigma$-VAE corridor; CALM and Pocket-TTS cross the laptop-CPU real-time line via 1-step Lagrangian Self-Distillation (LSD) flow maps; and VoxCPM2 achieves `16 -> 48 kHz` super-resolution with an asymmetric AudioVAE and local flow matching. The lower band tracks discrete diffusion from full-sequence bidirectional unmasking (DIFFA-2, reaching `99.1%` accuracy in 4 steps but breaking KV caching with `455.7 ms` first-packet latency) to block-causal caching (BD3-LM and LLaDA-TTS, unmasking in parallel inside each block while freezing inter-block KV states to cut TTFA to `17.2 ms`). Pick the upper continuous track for long-form high-fidelity or edge-CPU streaming synthesis, and the lower block-diffusion track for zero-shot in-place word editing and parallel speech understanding.

<a name="sec-17-2-1"></a>

### 17.2.1 Continuous Autoregressive Gaussian Likelihood & MELLE Spectral Flux (`arXiv:2407.08551`)

Acoustic speech frames are inherently multimodal. The same syllable can lean bright ($+1$) or dark ($-1$), so deterministic MSE regression outputs the midpoint `0` and smears formants into mush. Worse, adjacent `10 ms` Mel frames are highly autocorrelated, tempting the model to copy $\mathbf{y}_{t-1}^{\mathrm{gt}}$ verbatim and freeze on a prolonged vowel. **MELLE** (`arXiv:2407.08551`) follows the pipeline `backbone state h_t -> variational head (μ_t, ln σ_t^2) -> reparameterized sample z_t -> pre-refined γ_t -> PostNet ŷ_t`, restoring stochasticity with a diagonal Gaussian head that predicts log-variance to keep variance strictly positive:

$$
\bigl[\boldsymbol{\mu}_t,\; \ln\boldsymbol{\sigma}_t^2\bigr] = \mathbf{W}_G \mathbf{h}_t + \mathbf{b}_G, \qquad \mathbf{z}_t = \boldsymbol{\mu}_t + \boldsymbol{\sigma}_t \odot \boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) \tag{17-2}
$$

In this parameterization, $\mathbf{h}_t \in \mathbb{R}^d$ is the causal backbone hidden state, $\mathbf{W}_G$ and $\mathbf{b}_G$ project out mean $\boldsymbol{\mu}_t$ and log-variance $\ln\boldsymbol{\sigma}_t^2$, $\odot$ denotes elementwise multiplication, and $\boldsymbol{\epsilon}$ is standard Gaussian noise. Directly minimizing adaptive-variance negative log-likelihood $\mathcal{L}_{\mathrm{NLL}}$ lets the model inflate $\sigma_{t,d}^2$ on hard frames to dodge error penalties, blurring the spectrogram. MELLE instead pairs $L_1 + L_2$ regression with an analytic KL prior centered at the ground-truth frame $\mathcal{N}(\mathbf{y}_t^{\mathrm{gt}}, \mathbf{I})$, plus a negative **spectral flux loss** $\mathcal{L}_{\mathrm{flux}}$ that pushes each prediction away from the previous frame:

$$
\begin{aligned}
\mathcal{L}_{\mathrm{MELLE}} &= \mathcal{L}_{\mathrm{reg}} + \lambda_{\mathrm{KL}}\,\mathcal{L}_{\mathrm{KL}} + \lambda_{\mathrm{flux}}\,\mathcal{L}_{\mathrm{flux}} + \lambda_{\mathrm{stop}}\,\mathcal{L}_{\mathrm{stop}}, \\
\mathcal{L}_{\mathrm{reg}} &= \sum_{t=0}^{T-1}\Big[\bigl\|\boldsymbol{\gamma}_t - \mathbf{y}_t^{\mathrm{gt}}\bigr\|_1 + \bigl\|\boldsymbol{\gamma}_t - \mathbf{y}_t^{\mathrm{gt}}\bigr\|_2^2 + \bigl\|\hat{\mathbf{y}}_t - \mathbf{y}_t^{\mathrm{gt}}\bigr\|_1 + \bigl\|\hat{\mathbf{y}}_t - \mathbf{y}_t^{\mathrm{gt}}\bigr\|_2^2\Big], \\
\mathcal{L}_{\mathrm{KL}} &= \frac{1}{2}\sum_{t=0}^{T-1}\sum_{d=1}^{D}\Big(\sigma_{t,d}^2 + \bigl(\mu_{t,d} - y_{t,d}^{\mathrm{gt}}\bigr)^2 - 1 - \ln\sigma_{t,d}^2\Big), \\
\mathcal{L}_{\mathrm{flux}} &= -\sum_{t=1}^{T-1}\bigl\|\boldsymbol{\mu}_t - \mathbf{y}_{t-1}^{\mathrm{gt}}\bigr\|_1
\end{aligned} \tag{17-4}
$$

Here, $\mathbf{y}_t^{\mathrm{gt}}, \boldsymbol{\gamma}_t, \hat{\mathbf{y}}_t \in \mathbb{R}^D$ are the target Mel frame, pre-refined output, and PostNet output; $\mathcal{L}_{\mathrm{stop}}$ is binary cross-entropy for stop prediction; and $\lambda_{\mathrm{KL}}, \lambda_{\mathrm{flux}}, \lambda_{\mathrm{stop}}$ are balance weights (`0.1 / 0.5 / 1.0` in the paper). In `E17-02` (a $24 \times 16$ evolving spectral field), copying the previous frame yields `0.00` mean flux and a total loss of **`8.28`**, whereas tracking the true trajectory drives mean flux to **`-3.46`** and cuts total loss to **`0.62`**.

A quick 4-D numerical check confirms the mechanics. With $\sigma = 0.5$ (variance `0.25`, per-dimension constant $\frac{1}{2}\ln(2\pi \times 0.25) \approx 0.226\ \mathrm{nats}$) and squared residuals `0.04, 0.01, 0.04, 0.09`, the 4-D Gaussian NLL equals $4 \times 0.226 + 0.18 / 0.50 = \mathbf{1.26\ \mathrm{nats}}$. In Eq. `(17-4)`, setting $\boldsymbol{\mu}_t = \mathbf{y}_t^{\mathrm{gt}}$ and $\boldsymbol{\sigma}_t = \mathbf{1}$ zeros out the KL term exactly, whereas collapsing the mean to zero raises KL to `4.46`.

> **Failure Boundary**: A unimodal diagonal Gaussian head still smooths over expressive multimodal prosody. Without the $\sigma$-VAE noise guardrail introduced next, open-loop continuous rollouts drift rapidly on long sentences.

<a name="sec-17-2-2"></a>

### 17.2.2 $\sigma$-VAE Dual-Band Shannon Corridor & Next-Token Diffusion (VibeVoice, `arXiv:2508.19205`)

Continuous autoregressive rollout resembles **photocopying a photocopy**. If frame $t$ drifts `2%` off the acoustic manifold and feeds back into frame $t+1$ with a closed-loop gain above `1.0`, errors explode into metallic screeching within seconds. Standard VAEs compound the hazard by collapsing posterior variance near zero (**left cliff: variance collapse**), turning the valid manifold into a razor edge; injecting excessive noise instead drowns the signal (**right cliff: posterior collapse**). Microsoft Research's **VibeVoice** (`arXiv:2508.19205`) resolves this trade-off with a fixed-scale **$\sigma$-VAE** paired with a `7.5 Hz` dual-branch codec:

$$
\mathbf{z}_t = \boldsymbol{\mu}_\phi(\mathbf{x})_t + |\sigma| \odot \boldsymbol{\epsilon}_t, \qquad \boldsymbol{\epsilon}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{64}) \tag{17-5}
$$

In Eq. `(17-5)`, $\boldsymbol{\mu}_\phi(\mathbf{x})_t \in \mathbb{R}^{64}$ denotes the acoustic encoder mean and $|\sigma|$ takes the magnitude of a random scale $\sigma \sim \mathcal{N}(0, C_\sigma^2)$ (denoted by equivalent fixed injection scale $\sigma_{\mathrm{inj}}$ in analysis), stripping the encoder of any ability to shrink variance to zero. Training on noisy latents acts as a damper on the runaway photocopier: Wiener ridge shrinkage discounts the one-step transition by $\gamma(\sigma_{\mathrm{inj}}) = \sigma_z^2 / (\sigma_z^2 + \sigma_{\mathrm{inj}}^2)$. Whenever the closed-loop spectral radius $\lambda_{\mathrm{cl}} = \gamma(\sigma_{\mathrm{inj}})(a + \eta) < 1$ ($a$ is stationary dynamics, $\eta$ is out-of-distribution rollout gain; full bounds in §17.4.2), perturbations decay back onto the manifold.

A quick 3-step hand check shows this damping at work. Start from initial offset $e_0 = 1.00$ with unregularized open-loop step amplification $(a + \eta) = 1.1$. Without $\sigma$-VAE ($\gamma = 1.0$), errors compound as $1.10 \to 1.1^2 = 1.21 \to 1.1^3 = \mathbf{1.33}$ and diverge exponentially over long utterances. Injecting $\sigma$-VAE noise to set ridge shrinkage at $\gamma = 0.8$ reduces the closed-loop gain to $0.8 \times 1.1 = 0.88 < 1$, shrinking the 3-step error to $0.88 \to 0.88^2 = 0.774 \to (0.8 \times 1.1)^3 = \mathbf{0.68}$ and pulling the trajectory cleanly back toward the manifold center.

To pack 90-minute multi-speaker podcasts into a `64k` window, VibeVoice chains six downsampling strides `[8, 5, 5, 4, 2, 2]`:

$$
R_{\mathrm{VibeVoice}} = 8 \times 5 \times 5 \times 4 \times 2 \times 2 = 3{,}200 \implies f_r = \frac{24{,}000\ \mathrm{Hz}}{3{,}200} = 7.5\ \mathrm{Hz} \tag{17-6}
$$

Here, $R_{\mathrm{VibeVoice}} = 3{,}200$ is the total downsampling factor and $f_r = 7.5\ \mathrm{Hz}$ is the latent frame rate (`133.3 ms/frame`). Reserving `20%` of a `64k` window for text leaves `52,428` audio slots—enough for **`116.5 minutes`** of speech, a **`53×`** horizon gain over flattened `50 Hz` 8-codebook streams (`2.18 minutes`, `E17-04`). With $a = 0.96, \eta = 0.08, \sigma_z^2 = 0.50, D = 64, f_r = 7.5\ \mathrm{Hz}$, the stability floor is $\sigma_{\min} = \mathbf{0.1414}$. Combining it with the Shannon ceiling $\sigma_{\max}$ (§17.4.2) defines a precise **dual-band corridor** (`E17-03`):

| Injected Noise $\sigma_{\mathrm{inj}}$ | Ridge Shrinkage $\gamma$ | Spectral Radius $\lambda_{\mathrm{cl}}$ | 120-Step Error / Final RMS | Effective Acoustic Rate | Corridor Verdict |
|---|---:|---:|---|---:|---|
| `0.00` (no noise) | `1.000` | `1.040 > 1` | `111×` growth / RMS **`12.62`** | Unbounded by noise | Left cliff: exponential blowup |
| `0.10` (under-noised) | `0.980` | `1.020 > 1` | `10.3×` growth / still climbing | `1,361 bps` | Below `0.1414`; unstable |
| **`0.35` (stable band)** | **`0.803`** | **`0.835 < 1`** | RMS clamped to **`0.094`** (`134×` drop) | **`563 bps`** | Safely inside dual-branch `[0.172, 0.393]` |
| `2.00` (over-noised) | `0.111` | `0.116 < 1` | Error decays but signal buried | **`40.8 bps`** | Right cliff: posterior collapse |

> **Listen & Verify 17-B `[Real-Speech Master Derived]`: Drift Blowup Without $\sigma$-VAE vs. Locked Timbre Stability (shared gain `1.0752`)**
>
> Both clips derive from the real English male master (`en_male_clean.wav`). Focus on the second half (`1.28–2.56 s`):
>
> | Audio Clip | Audible Shift & Timestamps | 1st / 2nd Half RMSE | Physical Takeaway |
> |---|---|---:|---|
> | [`ch16_cont_ar_drift_no_sigma.wav`](../codes/chapters/ch16/audio/ch16_cont_ar_drift_no_sigma.wav) | After `1.28 s`, formants wander and metallic harshness erupts | `1.11` / **`3.48`** | Without $\sigma$-VAE ($\lambda_{\mathrm{cl}} = 1.07$), rollout errors compound |
> | [`ch16_cont_ar_sigma_vae_stable.wav`](../codes/chapters/ch16/audio/ch16_cont_ar_sigma_vae_stable.wav) | Original male timbre and intelligibility stay locked end-to-end | `0.29` / **`0.32`** | $\sigma = 0.40$ pulls $\lambda_{\mathrm{cl}}$ to `0.92`, cutting late-half distortion **`11.0×`** |

![Figure 72: Continuous latent autoregressive exposure-bias drift and sigma-VAE noise-injection stability corridor comparing unnoised, under-noised, and sigma=0.35 stable convergence (134x RMS reduction) alongside single-branch 1 kbps and dual-branch 500 bps bands](../figures_en/fig72_ch15_sigma_vae_posterior.png)

**Figure 72** visualizes why dual-branch factorization matters. In panel `(a)`, unnoised and under-noised rollouts diverge exponentially across 120 steps (final RMS `12.62`), whereas $\sigma = 0.35$ holds final RMS at `0.094` (**`134×`** lower). Panel `(b)` partitions the safe zone into two tiers: a pure single-branch acoustic codec must carry `1 kbps` alone, leaving only the tight green strip **`[0.1414, 0.172]`**; VibeVoice adds a parallel semantic encoder so the acoustic branch carries only `500 bps` of residual detail, widening the corridor to **`[0.172, 0.393]`** where $\sigma = 0.35$ (`563 bps`) sits comfortably. Test this interactively in [Sim-14 Tab 2](../assets/readme/lab/sim14_masked_diffusion_lm.html?lang=en).

To sample multimodal acoustic distributions from backbone state $\mathbf{h}_t$, VibeVoice attaches a 4-layer AdaLN diffusion head trained along reverse DDPM time $\tau_{\mathrm{rev}} \in [0, 1]$ (`0` clean, `1` pure noise; denoising runs $1 \to 0$):

$$
\mathcal{L}_{\mathrm{NTD}}(\theta, \psi) = \mathbb{E}_{t,\, \tau_{\mathrm{rev}},\, \boldsymbol{\epsilon}}\!\left[\Big\|\boldsymbol{\epsilon}_\psi\!\bigl(\sqrt{\bar{\alpha}_{\tau_{\mathrm{rev}}}}\,\mathbf{z}_t + \sqrt{1 - \bar{\alpha}_{\tau_{\mathrm{rev}}}}\,\boldsymbol{\epsilon},\; \tau_{\mathrm{rev}},\; \mathbf{h}_t\bigr) - \boldsymbol{\epsilon}\Big\|_2^2\right] \tag{17-7}
$$

In this loss, $\bar{\alpha}_{\tau_{\mathrm{rev}}}$ denotes the cumulative signal-retention schedule (with square roots preserving unit total variance) and $\boldsymbol{\epsilon}_\psi$ is the 4-layer diffusion head (`123M` main / `40M` streaming). At `7.5 Hz` (`133.3 ms/frame`), 10-step DPM-Solver with CFG takes `20` NFE and roughly `51 ms/frame` on GPU ($\mathrm{RTF} \approx 0.38$), yet multi-step NFE quickly breaches real-time limits on laptop CPUs.

> **Ecosystem Note & Failure Boundary**: The original multi-speaker VibeVoice podcast weights were retracted in September 2025 over misuse concerns; subsequent releases pivoted to single-speaker low-latency `VibeVoice-Realtime-0.5B` (~`300 ms` first audio) and `VibeVoice-ASR` (details in the [Ecosystem & Compliance Atlas](../site_en/ecosystem.html#tab-repos)). Pushing $\sigma_{\mathrm{inj}}$ to `0.35` on a single-branch codec without a parallel semantic stream starves channel capacity and causes dropped syllables and mushy consonants.

<a name="sec-17-2-3"></a>

### 17.2.3 1-Step Flow-Map Distillation: Kyutai CALM / Pocket-TTS & LSD (`2509.06926`, `2505.18825`)

Picture denoising from pure noise ($\tau = 0$) to a clean acoustic frame ($\tau = 1$) as driving down a switchback mountain road. Standard flow matching takes 16 careful segments—accurate, yet slow on CPUs. Forcing 1-step Euler drives straight off the summit tangent. **Lagrangian Self-Distillation (LSD, `arXiv:2505.18825`)** instead bores a **direct tunnel** from origin to destination so 1 step lands on target. Kyutai's **CALM** (`arXiv:2509.06926`) and 100M edge model **Pocket-TTS** replace Mimi's Split-RVQ with a continuous `12.5 Hz`, 32-D Mimi-VAE (trained with time-domain, multi-resolution spectral, adversarial hinge, feature-matching, and light KL losses) paired with a 1-step MLP flow-map head. Note the naming distinction between general-audio `AudioCALM` and text-only CALM in the [Ecosystem & Compliance Atlas](../site_en/ecosystem.html#tab-repos).

A 2-D spiral flow exposes the curvature trap cleanly (`E17-05`):

$$
\mathbf{x}(\tau) = \mathbf{z}_t + (1 - \tau)\,\mathbf{R}(\omega\tau)\,(\mathbf{x}_0 - \mathbf{z}_t), \qquad \tau \in [0, 1] \tag{17-8}
$$

Here, $\mathbf{x}_0$ is the noisy origin, $\mathbf{z}_t$ is the clean target, and $\mathbf{R}(\omega\tau)$ is a 2-D rotation matrix of angle $\omega\tau$. With target $[0, 0]^\top$, origin $[1, 0]^\top$, and $\omega = \pi/2$, the initial velocity is $\mathbf{x}'(0) = [-1, +\pi/2]^\top$; 1-step Euler flies along the tangent to $[0, +1.57]^\top$ with error `1.57`. On a tightly curved 4-D spiral ($\omega = 2.4\ \mathrm{rad}$), 1-step Euler error surges to `8.08`, whereas 16-step second-order midpoint drops to `0.015`.

Extending [Chapter 14 §14.4](14_streaming-serving-edge.md#sec-14-4), **LSD** avoids the memory-heavy Jacobian-vector products (JVPs) required by MeanFlow. It parameterizes a two-time flow map $f_\phi$ between any forward times $(\tau_{\mathrm{src}}, \tau_{\mathrm{dst}})$ obeying two constraints—semigroup composition ("a layover equals a direct flight") and a Lagrangian endpoint derivative tying terminal velocity to the instantaneous field $\mathbf{b}_{\tau_{\mathrm{dst}}}$ (ruling out trivial zero maps):

$$
\begin{aligned}
f_\phi\!\Big(f_\phi(\mathbf{x}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{mid}}, \mathbf{h}_t),\; \tau_{\mathrm{mid}}, \tau_{\mathrm{dst}}, \mathbf{h}_t\Big) &= f_\phi(\mathbf{x}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}, \mathbf{h}_t), \\
\frac{\partial}{\partial \tau_{\mathrm{dst}}}\, f_\phi(\mathbf{x}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}, \mathbf{h}_t) &= \mathbf{b}_{\tau_{\mathrm{dst}}}\!\bigl(f_\phi(\mathbf{x}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}, \mathbf{h}_t),\; \mathbf{h}_t\bigr)
\end{aligned} \tag{17-10}
$$

In Eq. `(17-10)`, $f_\phi$ denotes a lightweight MLP two-time flow-map head, $\tau_{\mathrm{src}}, \tau_{\mathrm{mid}}, \tau_{\mathrm{dst}} \in [0, 1]$ are forward flow times, $\mathbf{b}_{\tau_{\mathrm{dst}}}$ is the instantaneous velocity field at $\tau_{\mathrm{dst}}$, and $\mathbf{h}_t$ is the causal backbone conditioning state. At inference, one temperature-scaled Gaussian draw ($T_{\mathrm{temp}} = 0.7$ gives std $\approx 0.84$) produces the latent frame in **1 NFE**:

$$
\hat{\mathbf{z}}_t = f_\phi\bigl(\boldsymbol{\epsilon}',\; \tau_{\mathrm{src}} = 0,\; \tau_{\mathrm{dst}} = 1,\; \mathbf{h}_t\bigr), \qquad \boldsymbol{\epsilon}' \sim \mathcal{N}\!\bigl(\mathbf{0},\; T_{\mathrm{temp}}\,\mathbf{I}\bigr) \tag{17-11}
$$

Here, $\boldsymbol{\epsilon}'$ is temperature-scaled prior noise and $\hat{\mathbf{z}}_t$ is the single-step latent output ($\mathbb{R}^{32}$ for speech, $\mathbb{R}^{128}$ for music). On a laptop CPU ledger at `12.5 Hz` (`80 ms/frame`, `11.0 ms` backbone + `2.0 ms` per flow evaluation, `E17-06`), 16-step CFG flow matching (`32` NFE) costs `75.0 ms/frame` ($\mathrm{RTF} = 0.94$, hugging the real-time ceiling), while **1-step LSD** finishes in **`13.0 ms`** ($\mathrm{RTF} = 0.16$, **`6.15×` real-time**, a `5.77×` speedup). Along the same line, open-source `MingTok-Audio` (`arXiv:2511.05516`) shows that a `50 Hz` VQ-free continuous representation can serve both understanding and generation.

> **Failure Boundary**: LSD relies on thorough step-size coverage during self-distillation; under-sampled long jumps can slightly soften out-of-distribution emotion or rare timbres. Moreover, a symmetric `24 kHz` Mimi-VAE still cannot emit native `48 kHz` studio audio.

<a name="sec-17-2-4"></a>

### 17.2.4 Asymmetric AudioVAE & Semi-Discrete Local Flow Matching (VoxCPM2, `arXiv:2606.06928`)

Everyday microphones and training corpora mostly sit at `16 kHz` (`8 kHz` Nyquist bandwidth), while studio audiobooks expect native `48 kHz` (`24 kHz` bandwidth). **VoxCPM2** (`arXiv:2606.06928`, Apache-2.0) introduces **Asymmetric AudioVAE V2**: an encoder with strides `[2, 5, 8, 8]` ($R_{\mathrm{enc}} = 640$) compresses `16 kHz` audio into `25 Hz`, 64-D continuous frames, while a deeper decoder with strides `[8, 6, 5, 2, 2, 2]` ($R_{\mathrm{dec}} = 1{,}920$) reconstructs `48 kHz` waveforms directly (`E17-07`):

$$
\rho_{\mathrm{asym}} = \frac{R_{\mathrm{dec}}}{R_{\mathrm{enc}}} = \frac{1{,}920}{640} = 3.0, \qquad \Delta f_{\mathrm{Nyquist}} = \frac{f_{s,\mathrm{out}} - f_{s,\mathrm{in}}}{2} = 24.0 - 8.0 = +16.0\ \mathrm{kHz} \tag{17-12}
$$

Here, $\rho_{\mathrm{asym}}$ is the decoder-to-encoder super-resolution ratio and $\Delta f_{\mathrm{Nyquist}}$ is the net one-sided Nyquist bandwidth expansion. VoxCPM2 splits continuous and semi-discrete duties cleanly: `LocEnc` packs every `4` continuous frames into a `6.25 Hz` patch; the deep semantic trunk `TSLM` inserts a `512`-D 9-level semi-discrete FSQ layer (grid `{-4..+4}`, ~`1,623 bits/patch`) to lock a drift-resistant semantic skeleton; `RALM` and a 12-layer local flow-matching head `LocDiT` then restore continuous latents for `3×` decoding to `48 kHz`.

Quarterly `Seed-TTS-Eval` numbers and license terms comparing VoxCPM2, MingTok-Audio, VibeVoice, Qwen3-TTS, CosyVoice 3, and Chatterbox-Flash are maintained in the [Ecosystem & Compliance Atlas (`ecosystem.html#tab-sota`)](../site_en/ecosystem.html#tab-sota) and [HB-06 §2.3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-2-3). Keep its failure boundary in mind: asymmetric `16 -> 48 kHz` expansion is generative high-frequency prior completion—pleasing for human voices, but physically unverified for out-of-domain musical overtones or industrial acoustic signatures.

---

<a name="sec-17-3"></a>

## 17.3 Absorbing-Mask Discrete Diffusion, Block Diffusion KV Reuse & VRPO

If §17.2 removes the discrete-token premise, this section removes the strictly left-to-right autoregressive premise. Following our unified convention, reverse mask time is written $\tau_{\mathrm{rev}} \in (0, 1]$ (`0` clean, `1` all-`[M]`; parallel unmasking runs $1 \to 0$), opposite to forward flow time $\tau: 0 \to 1$.

![Figure 17-SVG-1: Absorbing-mask diffusion balance scale for a four-token masked phrase and forward vs. reverse time-axis alignment](../figures_en/svg/svg_ch17_masked_diff_balance.svg)

**Figure 17-SVG-1** unpacks absorbing discrete diffusion across three panels. Top-left panel `(a)` illustrates the `1/τ_rev` balance scale on a four-token phrase with per-token entropy $\ln 2 \approx 0.693\ \mathrm{nats}$: light masking ($\tau_{\mathrm{rev}} = 0.25$, 1 masked token) yields `0.693 × 4.0 = 2.773 nats`, matching heavy masking ($\tau_{\mathrm{rev}} = 0.75$, 3 masked tokens) at `2.079 × 1.333 = 2.773 nats`. Top-right panel `(b)` plots equal-area inverse conservation ($\tau_{\mathrm{rev}} \cdot (1/\tau_{\mathrm{rev}}) \equiv 1$) as linear mask count cancels the hyperbolic weight $w(\tau_{\mathrm{rev}}) = 1/\tau_{\mathrm{rev}}$. Bottom panel `(c)` contrasts reverse unmasking ($\tau_{\mathrm{rev}}: 1 \to 0$) against forward flow matching ($\tau: 0 \to 1$) with opposite noise-to-signal endpoints.

<a name="sec-17-3-1"></a>

### 17.3.1 Absorbing `[MASK]` Forward Process, `1/τ` Loss Balancing & Confidence Remasking

Absorbing discrete diffusion turns left-to-right typing into fill-in-the-blank editing. Each token independently survives with probability $\bar{\alpha}_{\tau_{\mathrm{rev}}} \in [0, 1]$ or permanently transitions into the absorbing mask token `[M]`:

$$
q(\mathbf{x}_{\tau_{\mathrm{rev}}} \mid \mathbf{x}_0) = \prod_{i=1}^{L} q(x_{\tau_{\mathrm{rev}},i} \mid x_{0,i}), \qquad q(x_{\tau_{\mathrm{rev}},i} \mid x_{0,i}) = \bar{\alpha}_{\tau_{\mathrm{rev}}}\,\delta_{x_{\tau_{\mathrm{rev}},i},\, x_{0,i}} + (1 - \bar{\alpha}_{\tau_{\mathrm{rev}}})\,\delta_{x_{\tau_{\mathrm{rev}},i},\, [\mathrm{M}]} \tag{17-13}
$$

In Eq. `(17-13)`, $\mathbf{x}_0 \in \mathcal{V}^L$ denotes the clean discrete sequence and $\delta_{a,b}$ is the Kronecker indicator. Denoting the fixed multimodal prompt as $\mathbf{p}_0$ and the target sequence as $\mathbf{r}_0 \in \mathcal{V}^{L'}$, **MDLM** (`arXiv:2406.07524`) simplifies the continuous-time negative ELBO into weighted masked cross-entropy (full measure-theoretic derivation in [Appendix C §23.2](23_appendix-advanced-math.md#sec-23-2)):

$$
\mathcal{L}_{\mathrm{MDM}}(\theta) = -\mathbb{E}_{\tau_{\mathrm{rev}} \sim \mathcal{U}(0,1],\, (\mathbf{p}_0, \mathbf{r}_0),\, \mathbf{r}_{\tau_{\mathrm{rev}}} \sim q(\cdot \mid \mathbf{r}_0)}\!\left[\frac{-\bar{\alpha}'_{\tau_{\mathrm{rev}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{rev}}}}\sum_{i=1}^{L'} \mathbb{I}\!\bigl[r_{\tau_{\mathrm{rev}},i} = [\mathrm{M}]\bigr]\,\ln p_\theta\!\bigl(r_{0,i} \mid \mathbf{p}_0, \mathbf{r}_{\tau_{\mathrm{rev}}}\bigr)\right] \tag{17-14}
$$

In this objective, the hazard weight $w(\tau_{\mathrm{rev}}) = \frac{-\bar{\alpha}'_{\tau_{\mathrm{rev}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{rev}}}}$ represents the instantaneous unmasking rate divided by the remaining masked fraction. Under a linear schedule $\bar{\alpha}_{\tau_{\mathrm{rev}}} = 1 - \tau_{\mathrm{rev}}$, we get $w(\tau_{\mathrm{rev}}) = 1/\tau_{\mathrm{rev}}$, equalizing expected loss across all mask ratios (`2.773 nats` across the four-token test in `E17-08`). Under a cosine schedule $\bar{\alpha}_{\tau_{\mathrm{rev}}} = \cos(\frac{\pi}{2}\tau_{\mathrm{rev}})$, light masking at $\tau_{\mathrm{rev}} = 0.25$ hides only `7.6%` of tokens yet assigns a heavy `7.90` weight, dedicating more gradient budget to final-stage refinement.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim14_masked_diffusion_lm.html?lang=en&embed=1" data-sim-title="Sim-14 Kernel Lab: Absorbing-Mask Unmasking, 1/τ Loss Balancing & σ-VAE Dual-Band Audit">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-14 Kernel Lab — Absorbing-Mask Parallel Unmasking, 1/τ Loss Balancing &amp; σ-VAE Dual-Band Audit
      <span class="sim-embed-sub">Load on demand · Tab 1 steps through absorbing-mask parallel unmasking and 1/τ balancing (2.773 nats); Tab 2 audits the σ-VAE single-branch band [0.1414, 0.172], dual-branch band [0.172, 0.393], and 120-step rollout</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Guided Experiment ([Open Sim-14 Fullscreen](../assets/readme/lab/sim14_masked_diffusion_lm.html?lang=en))**: Trigger the four counterexample buttons in order. `Case A` exposes seam mismatches when $S = 1$ unmasks coupled neighbors blindly; `Case B` shows raw cross-entropy shrinking at $\tau_{\mathrm{rev}} = 0.10$ and leveling out once multiplied by $1/\tau_{\mathrm{rev}} = 10$; `Case C` triggers drift at $\sigma = 0.10 < 0.1414$; `Case D` collapses the stability corridor completely at narrow dimension $D = 16$.

Reverse parallel unmasking starts from an all-`[M]` canvas and steps along $\tau_{\mathrm{rev}}: 1 \to 0$. Guessing tightly coupled neighbors simultaneously in one step breaks conditional independence—paying a KL penalty equal to their conditional total correlation (like sampling "rain" on slot 1 and "snow" on slot 2 independently). To avoid this, **ReMDM** (`arXiv:2503.00307`) ranks masked positions by maximum confidence or negative Shannon entropy, locking confident anchors first and optionally remasking low-confidence tokens:

$$
H_i = -\sum_{v \in \mathcal{V}} p_\theta(v \mid \mathbf{p}_0, \mathbf{x}_{\tau_{\mathrm{rev},s-1}})\ln p_\theta(v \mid \mathbf{p}_0, \mathbf{x}_{\tau_{\mathrm{rev},s-1}}), \qquad \mathrm{Score}_i^{\mathrm{ent}} = -H_i \tag{17-15}
$$

Here, $H_i$ is the predictive Shannon entropy at masked position $i$ (in `nats`). A confident slot with distribution `(0.90, 0.10)` has entropy `0.325 nats`, automatically outranking an uncertain `(0.50, 0.50)` slot at `0.693 nats`.

![Figure 133: Three-stage evolution of absorbing discrete diffusion from DIFFA-2 full-sequence unmasking with VRPO to LLaDA-TTS in-place infilling and block-causal KV diffusion](../figures_en/fig133_concept_discrete_diffusion_diffa.png)

![Figure 73: Absorbing-mask discrete diffusion step phase transition (confidence hitting 99.1% at 4 steps) and linear vs. cosine survival and ELBO hazard schedules](../figures_en/fig73_ch15_masked_diffusion_steps.png)

**Figure 133** and **Figure 73** pinpoint the convergence knee. Figure 133 traces the progression from full-sequence unmasking to frozen-context in-place infilling and block-causal KV caching. In Figure 73(a) (`E17-09`, 64-frame rollout), confidence-guided unmasking jumps from **`47.8% -> 72.4% -> 99.1% -> 99.6%`** across $S = 1 \to 2 \to 4 \to 8$ steps—hitting a sharp phase transition at `4` steps and far outperforming random unmasking (`69.0%` at 8 steps). Read Figure 73(b) **from right to left** along reverse unmasking: the green left edge highlights how the cosine schedule concentrates ELBO weight on late-stage refinement.

> **Listen & Verify 17-C `[Real-Speech Master Derived]`: 2-Step Seam Jumps vs. 8-Step Seamless Refinement (shared gain `1.0752`)**
>
> | Audio Clip (Master `en_male_clean.wav`) | Listening Focus & Timestamps | Token / Transition Acc. | Log-Mel RMSE | Physical Diagnosis |
> |---|---|---:|---:|---|
> | [`ch16_discrete_diff_2step.wav`](../codes/chapters/ch16/audio/ch16_discrete_diff_2step.wav) | Focus on `0.58–2.02 s` timbre jumps and phase cuts | `56.3%` / `42.9%` | `1.81` | $S = 2$ simultaneous guesses tear coupled neighbor frames |
> | [`ch16_discrete_diff_8step.wav`](../codes/chapters/ch16/audio/ch16_discrete_diff_8step.wav) | Compare against 17-B `sigma_vae_stable` | **`100%`** / **`100%`** | **`0.027`** | 8-step refinement matches ground truth cleanly, beating continuous rollout residual `0.29` |

#### Case-11: Four-Step Absorbing Masked Diffusion Walkthrough on an 8-Word Sentence & Six-Clip Audition

To make negative-entropy anchor locking from Eq. `(17-15)` concrete, trace four unmasking steps on the 8-word target sentence **`"Today at three we discuss the new plan"`** (slots 1–8) and contrast it with a `Step = 1` blind parallel guess:

| Unmasking Step ($\tau_{\mathrm{rev}}$) | Locking Strategy (Lowest Entropy $-H_i$) | Current 8-Slot Canvas | Physical & Semantic Diagnosis |
|---|---|---|---|
| **Step 0** (`1.00`) | Initial all-absorbing canvas | `[M] [M] [M] [M] [M] [M] [M] [M]` | All 8 slots blank; global bidirectional context not yet formed |
| **Step 1** (`0.75`) | Lock lowest-entropy boundary anchors `"Today"` (1), `"plan"` (8) | **`Today`** `[M] [M] [M] [M] [M] [M]` **`plan`** | Opening temporal anchor and closing object establish the outer frame |
| **Step 2** (`0.50`) | Unmask core subject-verb pair `"we"` (4), `"discuss"` (5) | `Today [M] [M]` **`we discuss`** `[M] [M] plan` | Predicate structure locks in, sharpening local time and modifier distributions |
| **Step 3** (`0.25`) | Commit syntactic glue `"at"` (2), `"the"` (6) | `Today` **`at`** `[M] we discuss` **`the`** `[M] plan` | Clause syntax aligns cleanly, leaving only two tightly coupled content slots |
| **Step 4** (`0.00`) | Resolve coupled details `"three"` (3), `"new"` (7) | **`Today at three we discuss the new plan`** | Seamless 4-step recovery matching the Figure 73(a) `4`-step `99.1%` knee |
| **Counterexample: `Step = 1`** | Independent parallel sampling of all 8 slots at once | `Today plan discuss at three the we new` (seam clash) | Conditional independence tears adjacent collocations and scrambles word order |

Auditioning all six same-master clips in sequence confirms every Paradigm F failure boundary by ear. Start from the clean reference [`ch16_ref_clean_phrase.wav`](../codes/chapters/ch16/audio/ch16_ref_clean_phrase.wav), then hear metallic buzz from coarse low-bitrate discrete quantization in [`ch16_discrete_low_bitrate_buzz.wav`](../codes/chapters/ch16/audio/ch16_discrete_low_bitrate_buzz.wav) (`RMSE = 4.49`). Next, compare runaway unregularized continuous drift in [`ch16_cont_ar_drift_no_sigma.wav`](../codes/chapters/ch16/audio/ch16_cont_ar_drift_no_sigma.wav) (second-half `3.48`) against $\sigma$-VAE locked timbre in [`ch16_cont_ar_sigma_vae_stable.wav`](../codes/chapters/ch16/audio/ch16_cont_ar_sigma_vae_stable.wav) (second-half `0.32`). Finally, hear 2-step discrete-diffusion seam tears in [`ch16_discrete_diff_2step.wav`](../codes/chapters/ch16/audio/ch16_discrete_diff_2step.wav) (`1.81`) converge to seamless 8-step recovery in [`ch16_discrete_diff_8step.wav`](../codes/chapters/ch16/audio/ch16_discrete_diff_8step.wav) (`0.027`).

<a name="sec-17-3-2"></a>

### 17.3.2 Block Diffusion Streaming KV Reuse (BD3-LM) & Production Archetypes

Full-sequence bidirectional diffusion suffers two production blockers: every token changes on every step—invalidating **KV caching**—and no audio streams until all $S_{\mathrm{full}}$ passes finish, causing TTFA to scale quadratically with length. In contrast, **Block Diffusion (BD3-LM, `arXiv:2503.09573`)** splits the sequence into $N_b$ blocks of width $B_{\mathrm{blk}}$: **blocks remain strictly causal with permanently cached KV states, while each active block runs bidirectional parallel unmasking for $S_{\mathrm{blk}}$ steps**. Audio streams the instant block 1 finishes.

Counting total attention pairs (`steps × queries × visible keys`) for prompt length $L_p$ and target length $L = N_b B_{\mathrm{blk}}$ (`E17-11`) compares all three regimes directly:

$$
\begin{aligned}
\mathcal{C}_{\mathrm{full}} &= S_{\mathrm{full}}\,(L_p + L)^2, \\
\mathcal{C}_{\mathrm{block}} &= \sum_{b=0}^{N_b - 1} S_{\mathrm{blk}}\,B_{\mathrm{blk}}\,\bigl(L_p + (b + 1)B_{\mathrm{blk}}\bigr), \\
\mathcal{C}_{\mathrm{AR}} &= \sum_{t=0}^{L - 1} \bigl(L_p + t + 1\bigr)
\end{aligned} \tag{17-16}
$$

Here, $L_p$ and $L$ are prompt and target lengths, $S_{\mathrm{full}}$ and $S_{\mathrm{blk}}$ are full-sequence and intra-block unmasking steps, and $\mathcal{C}_{\mathrm{full}}, \mathcal{C}_{\mathrm{block}}, \mathcal{C}_{\mathrm{AR}}$ are total attention pairs. Block diffusion unifies both endpoints cleanly: $B_{\mathrm{blk}} = 1, S_{\mathrm{blk}} = 1$ collapses to pure AR $\mathcal{C}_{\mathrm{AR}}$, while $B_{\mathrm{blk}} = L, L_p = 0$ recovers full-sequence diffusion $\mathcal{C}_{\mathrm{full}}$. For `10.24 s` of `12.5 Hz` speech ($L_p = 32, L = 128$, `4 ms` per-step overhead plus `0.0004 ms` per pair):

| Decoding Paradigm | First-Chunk / First-Token Pairs | Total Attention Pairs | First-Audio Latency TTFA (`10.24 s`) |
|---|---:|---:|---:|
| Full-sequence diffusion ($S_{\mathrm{full}} = 32$) | `819,200` (must finish utterance) | `819,200` | `455.7 ms` |
| **Block diffusion ($B_{\mathrm{blk}} = 16, S_{\mathrm{blk}} = 4$)** | **`3,072`** (`267×` fewer) | **`53,248`** (`15.4×` savings) | **`17.2 ms`** (**`26.45×`** faster) |
| Pure autoregressive AR (per-frame KV cache) | `33` | `12,352` | `4.0 ms` |

On a `30 s` utterance, block-diffusion TTFA remains locked at `17.2 ms`, reaching a **`130×`** speedup over full-sequence diffusion.

![Figure 167: 8x8 attention masks, KV-cache reuse, and first-packet latency comparing autoregressive AR, full-sequence discrete diffusion (DIFFA-2), and block diffusion (Eq. 17-16)](../figures_en/fig167_concept_block_diffusion_kv_masks.png)

**Figure 167** contrasts the geometry of the three $8 \times 8$ masks: lower-triangular causal AR reuses KV every step but decodes serially; full bidirectional diffusion recomputes the entire sequence every step; block-staircase masking locks past KV caches while preserving intra-block parallelism. For streaming vocoders, choose block widths around `8–16` frames (below $B_{\mathrm{blk}} \le 2$, multi-step overhead loses to plain AR).

Audio discrete diffusion splits into two main deployment niches (full flagship specs and general dLLM lineages live in the [Ecosystem & Compliance Atlas](../site_en/ecosystem.html#tab-repos)). For understanding and in-place editing, **DIFFA-2** (`2601.23161`) bridges Whisper-Large-V3 dual adapters into `LLaDA-8B` with VRPO alignment, while **LLaDA-TTS** (`2603.26364`) uses internal alignment heads plus coarticulation margins for zero-artifact word replacement (`E17-10`). For multilingual and low-latency synthesis, single-stage **OmniVoice** and 8-step streaming **Chatterbox-Flash** expand language coverage and responsiveness.

In unified omni-modal diffusion (such as **Omni-Diffusion**, `2603.06577`), fixed-length canvases end with easy-to-guess `[PAD]` tokens. Ranking purely by negative entropy wastes early steps filling trailing padding. Adding a linear tail penalty for positions $i \ge 100$ pushes padding to late steps (`E17-10` delays the mean unmasking round of the last 40 positions from `4.73` to `7.90` at $L = 140, \gamma_p = 0.5$):

$$
\mathrm{Score}_i^{\mathrm{omni}} = -H_i - \mathbb{I}\!\bigl[i \ge 100\bigr]\,\gamma_p\,\frac{i}{L}, \qquad i \in \{0, \dots, L - 1\} \tag{17-17}
$$

In Eq. `(17-17)`, $H_i$ denotes the Shannon entropy from Eq. `(17-15)`, $\gamma_p = 0.5$ is the tail penalty weight, and $L$ is total canvas length. At identical entropy $H_i = 0.50\ \mathrm{nats}$, a mid-sequence slot ($i = 50$) keeps score `-0.50`, whereas a tail padding slot ($i = 126$) drops to `-0.95`, reserving early steps for real speech structure.

<a name="sec-17-3-3"></a>

### 17.3.3 VRPO: Variance-Reduced Antithetic ELBO Preference Optimization (`arXiv:2505.19223`)

> **Cross-Chapter Scope**: DPO, GRPO, and DiffRO for autoregressive and flow-matching models live in [Chapters 12–13](12_multimodal-sft-and-preference.md#sec-12-3). Because bidirectional discrete diffusion lacks a closed-form log-likelihood, this subsection focuses on **VRPO** (introduced in **LLaDA 1.5**, `arXiv:2505.19223`, and adopted by **DIFFA-2**); complete proofs appear in [Appendix C §23.2](23_appendix-advanced-math.md#sec-23-2).

Standard DPO breaks on discrete diffusion because chain-rule log-probabilities do not exist. Estimating the preference margin $\hat{\Delta}$ via Monte Carlo ELBO introduces noise into the strictly convex DPO loss $f(z) = -\ln\sigma(z)$. Because underestimates incur much steeper penalties than overestimates reward, **Jensen's inequality** inflates expected loss even when $\hat{\Delta}$ is unbiased:

$$
\mathbb{E}\!\bigl[-\ln\sigma(\beta_{\mathrm{DPO}}\,\hat{\Delta})\bigr] > -\ln\sigma\!\bigl(\beta_{\mathrm{DPO}}\,\mathbb{E}[\hat{\Delta}]\bigr) \tag{17-18}
$$

Here, $\beta_{\mathrm{DPO}} > 0$ is the inverse-temperature preference scale. At true margin $\Delta = 0$ and $\beta_{\mathrm{DPO}} = 1$, exact loss is $\ln 2 \approx 0.693$; a symmetric $\pm 2$ estimation jitter inflates expected loss to `1.127` (**`+62.6%`** Jensen bias), with bias scaling as $\frac{1}{8}\beta_{\mathrm{DPO}}^2 \mathrm{Var}(\hat{\Delta})$.

Under a fixed budget of $N_{\mathrm{mc}}$ forward passes, let $\hat{\mathcal{B}}_{\pi_\theta}(\mathbf{y})$ be a policy ELBO estimate and define the preference ELBO margin $\hat{\Delta}_{\mathrm{ELBO}} = (\hat{\mathcal{B}}_{\pi_\theta}(\mathbf{y}_w) - \hat{\mathcal{B}}_{\pi_{\mathrm{ref}}}(\mathbf{y}_w)) - (\hat{\mathcal{B}}_{\pi_\theta}(\mathbf{y}_l) - \hat{\mathcal{B}}_{\pi_{\mathrm{ref}}}(\mathbf{y}_l))$ for winning and losing responses $(\mathbf{y}_w, \mathbf{y}_l)$:

$$
\mathcal{L}_{\mathrm{DPO\text{-}E}}(\theta) = -\ln \sigma\!\bigl(\beta_{\mathrm{DPO}}\,\hat{\Delta}_{\mathrm{ELBO}}\bigr) = \ln\!\bigl(1 + \exp(-\beta_{\mathrm{DPO}}\,\hat{\Delta}_{\mathrm{ELBO}})\bigr) \tag{17-20}
$$

In this objective, $\beta_{\mathrm{DPO}} > 0$ scales preference sharpness and $\hat{\Delta}_{\mathrm{ELBO}}$ denotes the policy-vs-reference ELBO margin. Unmasked tokens carry zero gradient; to stop the linear weight $1/\tau_{\mathrm{rev}}$ from exploding second moments near $\tau_{\mathrm{rev}} \to 0$, sampling is truncated to $[\epsilon_\tau, 1]$ (such as `[0.02, 1]`).

Without spending a single extra forward pass under fixed budget $N_{\mathrm{mc}} = n_{\tau_{\mathrm{rev}}}\,n_{\mathrm{mask}}$, **VRPO** cuts variance via two zero-compute pillars:

**Pillar 1 (Optimal Budget Allocation $n_{\mathrm{mask}} = 1$)**: Let $Z$ be a single-pass conditional ELBO. By the law of total variance, the second term is fixed by $N_{\mathrm{mc}}$, so maximizing distinct time steps ($n_{\tau_{\mathrm{rev}}} = N_{\mathrm{mc}}, n_{\mathrm{mask}} = 1$—measuring one student per grade instead of eight students in one grade) strictly minimizes variance:

$$
\mathrm{Var}\!\bigl(\bar{Z}_{n_{\tau_{\mathrm{rev}}}, n_{\mathrm{mask}}}\bigr) = \frac{\mathrm{Var}_{\tau_{\mathrm{rev}}}\bigl(\mu(\tau_{\mathrm{rev}})\bigr)}{n_{\tau_{\mathrm{rev}}}} + \frac{\mathbb{E}_{\tau_{\mathrm{rev}}}\bigl[v(\tau_{\mathrm{rev}})\bigr]}{N_{\mathrm{mc}}} \tag{17-22}
$$

Here, $\mu(\tau_{\mathrm{rev}}) = \mathbb{E}[Z \mid \tau_{\mathrm{rev}}]$ and $v(\tau_{\mathrm{rev}}) = \mathrm{Var}(Z \mid \tau_{\mathrm{rev}})$ are the conditional mean and variance at reverse time $\tau_{\mathrm{rev}}$.

**Pillar 2 (Antithetic Complementary Pairing)**: Group an even budget into mirrored pairs using complementary time $\tau'_{\mathrm{rev},k} = 1 + \epsilon_\tau - \tau_{\mathrm{rev},k}$ and complementary uniform draws $\mathbf{1} - \mathbf{u}_k$, sharing the exact pair seeds between policy and reference models. Whenever pair correlation $\rho < 0$, variance shrinks by an additional factor of $(1 + \rho)$:

$$
\begin{aligned}
\tilde{\mathcal{B}}_{\pi_\theta}(\mathbf{y}) &= \frac{1}{N_{\mathrm{mc}}}\sum_{k=1}^{N_{\mathrm{mc}}/2}\Bigl[\hat{\mathcal{B}}_1(\mathbf{y};\, \tau_{\mathrm{rev},k}, \mathbf{u}_k) + \hat{\mathcal{B}}_1(\mathbf{y};\, \tau'_{\mathrm{rev},k}, \mathbf{1}-\mathbf{u}_k)\Bigr], \\
\mathrm{Var}\!\bigl(\tilde{\mathcal{B}}\bigr) &= \frac{1 + \rho}{N_{\mathrm{mc}}}\,\mathrm{Var}\!\bigl(\hat{\mathcal{B}}_1\bigr) = (1 + \rho)\,\mathrm{Var}\!\bigl(\hat{\mathcal{B}}_{N_{\mathrm{mc}}}^{\mathrm{iid}}\bigr)
\end{aligned} \tag{17-23}
$$

In Eq. `(17-23)`, $\hat{\mathcal{B}}_1(\mathbf{y}; \tau_{\mathrm{rev}}, \mathbf{u})$ denotes a single-pass ELBO estimate, $\tilde{\mathcal{B}}_{\pi_\theta}$ is the antithetic mean estimate, and $\rho$ is the pair correlation coefficient.

Under a fixed budget of `8` forward passes (`E17-13`), the three sampling strategies separate dramatically:

| Sampling Strategy (Fixed $N_{\mathrm{mc}} = 8$) | Pass Split | Pair Correlation $\rho$ | ELBO Variance | Variance Reduction | DPO Jensen Bias |
|---|---|---:|---:|---:|---:|
| Naive allocation | `1 × 8` | `0` (i.i.d.) | `3.42` | `1.00×` | `0.023` |
| VRPO optimal split | `8 × 1` | `0` (i.i.d.) | `0.95` | **`3.60×`** | `0.0082` |
| **VRPO antithetic pairing** | **4 pairs (8 passes)** | **`-0.48`** | **`0.58`** | **`5.94×`** | **`0.0036`** (`6.4×` drop) |

![Figure 17-SVG-2: VRPO convex Jensen inflation bowl and antithetic complementary pairing variance reduction](../figures_en/svg/svg_ch17_vrpo_jensen_antithetic.svg)

![Figure 74: Discrete-diffusion VRPO antithetic variance reduction under 8 passes and block-diffusion streaming TTFA compression (26.45x faster at 10.24 s and 130x faster at 30 s)](../figures_en/fig74_ch15_vrpo_block_diffusion.png)

**Figure 17-SVG-2** and **Figure 74** bring the training and inference levers together. Narrowing the chord inside the convex DPO bowl cuts Jensen bias by `6.4×` and total variance by `5.94×`. On the serving side, full-sequence diffusion breaches the `200 ms` real-time ceiling by `3.44 s`, whereas block diffusion holds steady at `17.2 ms`—`26.45×` faster at `10.24 s` and `130×` faster at `30 s`.

> **Failure Boundary**: Antithetic pairing reduces variance only when the estimator varies monotonically with mask time ($\rho < 0$). If a reward behaves symmetrically around the midpoint (such as $(\tau_{\mathrm{rev}} - 0.5)^2$, giving $\rho = +1$), antithetic pairing doubles variance instead.

<a name="sec-17-3-4"></a>

### 17.3.4 Cross-Track Applications: Local Speech Editing & Voice Conversion (Bridging Ch. 5 §5.4.2)

Local speech editing and zero-shot voice conversion (VC) draw from both continuous flow-matching fidelity and bidirectional discrete infilling (bridging [Chapter 5 §5.4.2](05_tts-speech-generation.md#sec-5-4-2) and [Chapter 8 §8.4](08_music-sfx-av-generation.md#sec-8-4)). Practical selection divides along three boundaries: choose **kNN-VC** (MIT) for permissive, training-free VC; **Step-Audio-EditX** (Apache-2.0) for multi-turn emotion and paralinguistic refinement; and **LLaDA-TTS** or **FluentEditor2** for seamless in-place word replacement. Full comparisons and four-tier license audits covering Audiobox, Seed-VC (`GPL-3.0`), Vevo weights (`CC-BY-NC-4.0`), Audio-Omni, and FlowEdit live in the [Ecosystem & Compliance Atlas](../site_en/ecosystem.html#tab-license) and [HB-06 §3.3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3-3).

---

<a name="sec-17-4"></a>

## 17.4 [★★ Advanced Elective] Continuous-Time ELBO Tightness & $\sigma$-VAE Corridor Bounds

<a name="sec-17-4-1"></a>

### 17.4.1 Zero-Gap Continuous-Time Absorbing ELBO (Full Proof in [Appendix C §23.2](23_appendix-advanced-math.md#sec-23-2))

On an absorbing continuous-time Markov chain with **SUBS parameterization** (assigning zero probability to `[M]` and copying every unmasked token verbatim), taking step size $\Delta\tau_{\mathrm{rev}} \to 0$ yields a striking invariance theorem: **for any strictly monotonic schedule ($\bar{\alpha}_0 = 1, \bar{\alpha}_1 = 0$), the continuous-time negative ELBO of the Bayes-optimal denoiser $p^*$ is schedule-invariant and equals the exact joint sequence entropy $H(X_1, \dots, X_L)$ with zero gap**. Linear and cosine schedules therefore reshape training variance and sampling cadence without distorting the optimal objective. By contrast, a factorized model that ignores bidirectional context pays an excess loss equal to total mutual information (`E17-14` verifies a `0.522 nat` gap between joint entropy `2.045 nats` and independent marginals `2.566 nats`).

General $L$-dimensional generator exponentials, singularity cancellations, and multi-coordinate tightness proofs are consolidated in [Appendix C §23.2](23_appendix-advanced-math.md#sec-23-2). In finite-step sampling, compute unmasking probabilities with the exact finite difference $p_{\mathrm{unmask}} = (\bar{\alpha}_{\tau_{\mathrm{rev}} - \Delta\tau_{\mathrm{rev}}} - \bar{\alpha}_{\tau_{\mathrm{rev}}}) / (1 - \bar{\alpha}_{\tau_{\mathrm{rev}}})$ rather than a first-order derivative approximation, which can overflow `[0, 1]` on the final step.

<a name="sec-17-4-2"></a>

### 17.4.2 $\sigma$-VAE Lyapunov Stability Floor & Dual-Band Shannon Ceiling

Under isotropic stationary linear Gaussian dynamics $\mathbf{z}_{t+1} = a\mathbf{z}_t + \mathbf{u}_t$ (per-dimension variance $\sigma_z^2$) and Wiener ridge feedback $\lambda_{\mathrm{cl}} = \frac{\sigma_z^2}{\sigma_z^2 + \sigma_{\mathrm{inj}}^2}(a + \eta)$, open-loop rollout variance stays bounded if and only if $|\lambda_{\mathrm{cl}}| < 1$. Solving directly gives the **Lyapunov stability lower bound** $\sigma_{\min}$:

$$
\frac{\sigma_z^2}{\sigma_z^2 + \sigma_{\mathrm{inj}}^2}(a + \eta) < 1 \iff \sigma_{\mathrm{inj}} > \sigma_{\min} \triangleq \sigma_z\sqrt{\max(a + \eta - 1,\; 0)} \tag{17-26}
$$

Here, $\sigma_z$ is the per-dimension signal std, $a$ is the autoregressive transition coefficient, $\eta$ is the open-loop OOD gain, and $\sigma_{\min}$ is the minimum noise floor preventing drift (`0.1414` here). Conversely, requiring a $D$-dimensional channel at frame rate $f_r$ to carry at least $R_{\min}$ `bps` via $f_r \cdot \frac{D}{2}\log_2(1 + \sigma_z^2/\sigma_{\mathrm{inj}}^2) \ge R_{\min}$ gives the **Shannon capacity upper bound** $\sigma_{\max}$:

$$
\sigma_{\mathrm{inj}} \le \sigma_{\max} \triangleq \frac{\sigma_z}{\sqrt{2^{2 R_{\min} / (D f_r)} - 1}} \tag{17-27}
$$

In Eq. `(17-27)`, $\sigma_{\max}$ denotes the maximum noise scale before posterior collapse, $D$ is latent dimension, and $f_r$ is frame rate. Substituting $f_r = 7.5\ \mathrm{Hz}$, $\sigma_z = \sqrt{0.5} \approx 0.707$, and $\sigma_{\min} = 0.1414$ immediately reveals whether a safe operating window exists:

| Codec Configuration (Dim $D$) | Min Rate $R_{\min}$ | Shannon Ceiling $\sigma_{\max}$ | Corridor Status vs. $\sigma_{\min} = 0.1414$ |
|---|---:|---:|---|
| Single-branch full-band ($D = 64$) | `1,000 bps` | **`0.172`** | Tight corridor `[0.1414, 0.172]` exists |
| Dual-branch residual ($D = 64$) | `500 bps` | **`0.393`** | Wide corridor `[0.172, 0.393]` holds `0.35` (`563 bps`) |
| Narrow-latent counterexample ($D = 16$) | `1,000 bps` | **`0.0022`** | $\sigma_{\max} \ll \sigma_{\min}$; corridor closes completely |

---

<a name="sec-17-5"></a>

## 17.5 Failure-Boundary Ledger, Audio Index & Standalone Workbook

<a name="sec-17-5-1"></a>

### 17.5.1 Chapter-Wide Failure Boundaries & Selection Matrix

| Mechanism | Best-Fit Workload | Falsifiable Failure Boundary | Engineering Countermeasure |
|---|---|---|---|
| **Variational Gaussian AR (MELLE)** | Lightweight single-stage VQ-free short/medium TTS | Pure $L_2$ causes blur and frame freeze; unimodal head smooths rich prosody | Add spectral flux $\mathcal{L}_{\mathrm{flux}}$; upgrade long utterances to $\sigma$-VAE + diffusion head |
| **$\sigma$-VAE + NTD / LSD (VibeVoice, CALM)** | Long dialogues or CPU-friendly continuous streaming | Without $\sigma$-VAE, $\lambda_{\mathrm{cl}} > 1$ blows up within seconds; excess noise collapses info; multi-step NFE stalls CPUs | Size noise inside `[0.1414, 0.172]` or `[0.172, 0.393]`; switch edge heads to 1-step LSD |
| **Asymmetric 16→48 kHz VAE + Local Flow (VoxCPM2)** | Studio `48 kHz` zero-shot high-similarity TTS | High-band expansion is generative prior completion, unverified for scientific/instrument harmonics | Pair with semi-discrete FSQ for semantic stability; keep raw `48 kHz` input for metrology |
| **Absorbing Diffusion, Block Diffusion & VRPO** | Zero-shot word editing, multilingual & high-throughput decoding | Full-sequence diffusion breaks KV caching and spikes TTFA; $S \le 2$ causes seam artifacts; naive DPO-ELBO suffers Jensen bias | Use block diffusion ($B_{\mathrm{blk}} = 16$) for streaming; align with VRPO ($n_{\mathrm{mask}} = 1$ + antithetic pairs) |

<details data-pdf-mode="open-compact"><summary>Audio Index: All 6 Deterministic 16 kHz / 2.56 s Zero-GPU Clips (shared gain 1.0752)</summary>

All six clips are generated deterministically by [`generate_ch16_audio.py`](../codes/chapters/ch16/examples/generate_ch16_audio.py) from the same real English male speech master (`en_male_clean.wav`; metadata in [`MANIFEST.json`](../codes/chapters/ch16/audio/MANIFEST.json); lower volume before playback):

| Audio File (Section) | RMS / Peak (dBFS) | Log-Mel RMSE | Listening Focus & Diagnosis |
|---|---:|---:|---|
| [`ch16_ref_clean_phrase.wav`](../codes/chapters/ch16/audio/ch16_ref_clean_phrase.wav) (§17.1.1) | `-16.6` / `-1.8` | `0.00` | `0.00–2.56 s` clean real male reference |
| [`ch16_discrete_low_bitrate_buzz.wav`](../codes/chapters/ch16/audio/ch16_discrete_low_bitrate_buzz.wav) (§17.1.1) | `-14.4` / `-1.4` | `4.49` | `12.5 Hz` 4-centroid spectral collapse + metallic high-band buzz |
| [`ch16_cont_ar_drift_no_sigma.wav`](../codes/chapters/ch16/audio/ch16_cont_ar_drift_no_sigma.wav) (§17.2.2) | `-17.7` / `-4.4` | `2.60` | Late-half `1.28–2.56 s` drift climbs to **`3.48`** with harsh distortion |
| [`ch16_cont_ar_sigma_vae_stable.wav`](../codes/chapters/ch16/audio/ch16_cont_ar_sigma_vae_stable.wav) (§17.2.2) | `-16.9` / `-3.5` | `0.29` | Late-half RMSE clamped to **`0.32`** (`11.0×` drop vs. no $\sigma$-VAE) |
| [`ch16_discrete_diff_2step.wav`](../codes/chapters/ch16/audio/ch16_discrete_diff_2step.wav) (§17.3.1) | `-18.1` / `-3.4` | `1.81` | `56.3%` accuracy; audible seam jumps across `0.58–2.02 s` |
| [`ch16_discrete_diff_8step.wav`](../codes/chapters/ch16/audio/ch16_discrete_diff_8step.wav) (§17.3.1) | `-16.6` / `-1.8` | **`0.027`** | **`100%`** accuracy; seamless recovery beating continuous residual `0.29` |

</details>

<a name="sec-17-5-2"></a><a id="sec-17-5-3"></a>

### Hands-On Micro-Toy & Standalone Workbook (E17-01–E17-14, 14 Exercises)

> To keep the main text focused on core principles without inline solution spoilers, all **14 zero-GPU exercises (`E17-01–E17-14`)** live in Volume III.
>
- **10-Second Audible Failure Micro-Toy (Cross-Chapter Reused `toy05`)**: Run `.venv/bin/python scripts/omni_lab.py toy 05` to hear flow-matching and continuous trajectory overshoot under strong guidance firsthand (supports `--in your_voice.wav`; passing `--student` validates Chapter 8's `E08-05` dual-condition CFG stub, so run `check ch17` below for this chapter's own exercises).
- **Open Full Workbook & Solutions**: [Chapter 17: Extension I — Tokenizer-Free Continuous & Discrete Diffusion LMs Workbook (14 exercises)](../exercises_en/ex17_continuous-and-diffusion-audio-lm.md)
- **Auto-Grade Student Fill-Ins**: `.venv/bin/python scripts/omni_lab.py check E17-01` or `check ch17`

## Further Reading & Core References

1. **Continuous Latents & 1-Step Flow Maps**: MELLE (`arXiv:2407.08551`); Flow Map Matching & LSD (`arXiv:2406.07507`, `2505.18825`); Microsoft VibeVoice (`arXiv:2508.19205`, `2601.18184`); Kyutai CALM & Pocket-TTS (`arXiv:2509.06926`); MingTok-Audio (`arXiv:2511.05516`); OpenBMB VoxCPM2 (`arXiv:2606.06928`).
2. **Absorbing Discrete Diffusion, Block Diffusion & VRPO**: MDLM (`arXiv:2406.07524`); LLaDA (`arXiv:2502.09992`); ReMDM (`arXiv:2503.00307`); Block Diffusion / BD3-LM (`arXiv:2503.09573`); LLaDA 1.5 / VRPO (`arXiv:2505.19223`); DIFFA-2 (`arXiv:2601.23161`); LLaDA-TTS (`arXiv:2603.26364`); Omni-Diffusion (`arXiv:2603.06577`); OmniVoice (`arXiv:2604.00688`); Chatterbox-Flash (`arXiv:2605.30748`).
3. **Speech Editing, Voice Conversion & Ecosystem Ledger**: kNN-VC (`arXiv:2305.18975`); FluentEditor2 (`arXiv:2410.03719`); Step-Audio-EditX (`arXiv:2511.03601`); full quarterly benchmarks and four-tier license ledgers live in the [Ecosystem & Compliance Atlas](../site_en/ecosystem.html#tab-sota) and [HB-06 §3.3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3-3).
