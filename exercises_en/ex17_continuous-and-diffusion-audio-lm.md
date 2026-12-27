# Workbook: Chapter 17: Extension I — Tokenizer-Free Continuous & Discrete Diffusion LMs

🌐 [简体中文](../exercises/ex17_continuous-and-diffusion-audio-lm.md) ｜ **English**

> This companion workbook collects all **14** zero-GPU exercises and progressive solutions (`E17-01–E17-14`) for [Chapter 17: Extension I — Tokenizer-Free Continuous & Discrete Diffusion LMs](../chapters_en/17_continuous-and-diffusion-audio-lm.md) in Volume III alongside the main monograph.
>
> - **Back to chapter**: [Chapter 17: Extension I — Tokenizer-Free Continuous & Discrete Diffusion LMs](../chapters_en/17_continuous-and-diffusion-audio-lm.md)
> - **Check student stubs**: `.venv/bin/python scripts/omni_lab.py check ch17`
> - **List chapter runners**: `.venv/bin/python scripts/omni_lab.py run ch17 --list`

---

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

**Prompt**: Compare the linear schedule $\bar{\alpha}_{\tau_{\mathrm{mask}}}=1-\tau_{\mathrm{mask}}$ and cosine schedule $\bar{\alpha}_{\tau_{\mathrm{mask}}}=\cos(\frac{\pi}{2}\tau_{\mathrm{mask}})$ via Eqs. `(17-13)`–`(17-14)`. (1) Compute by hand $w_{\mathrm{lin}}(0.25)$, cosine mask probability and $w_{\mathrm{cos}}(0.25)$, and cosine mask probability at $\tau_{\mathrm{mask}}=0.50$. Verify that `"It will rain today"` levels at **`2.7726 nats`** for both $\tau_{\mathrm{mask}}=0.25$ and $0.75$. (2) Run the script over `20,000` token draws to check empirical mask rates at linear `0.40` and cosine `0.50`.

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

**Prompt**: Run `E17-12` ($N_{\mathrm{mc}}=4, L=6, V=5, \beta_{\mathrm{DPO}}=0.15$, seed `1512`) and verify via §17.3.3's VRPO antithetic-ELBO preference optimization and Eq. `(17-20)` ($\mathcal{L}_{\mathrm{VRPO}} = -\ln\sigma(\beta_{\mathrm{DPO}}\hat{\Delta}_{\mathrm{ELBO}})$) the preference margin $\hat{\Delta}_{\mathrm{ELBO}}$, DPO-ELBO loss, and max gradient error against central finite differences at step $10^{-6}$.

<details><summary>Reference Solution</summary>

$\hat{\Delta}_{\mathrm{ELBO}}=\mathbf{-1.105607}$, hand check $\ln(1+e^{0.165841})=\mathbf{0.779502}$; analytic gradients across 3 preferred and 2 dispreferred logit coordinates match central finite differences to **`8.79e-11`**.

</details>

<a id="e17-14"></a>

#### E17-14: `[Challenge ★ · Derivation & Experiment]` Continuous-Time Zero-Gap Absorbing ELBO and Mutual Information Theorem

**Prompt**: Run `E17-14` (strongly coupled $4\times 4$ joint distribution, 400-point Gauss–Legendre quadrature) and verify the results via §17.4.1 and [Appendix C §23.2](../chapters_en/23_appendix-advanced-math.md#sec-23-2). Under that theorem, the Bayes-optimal continuous-time absorbing negative ELBO equals the joint entropy $H(X_1,X_2)$, while a factorized model incurs excess loss equal to the mutual information $I(X_1;X_2)$. Report the joint entropy, mutual information, linear and cosine Bayes-optimal gaps, and factorized excess loss.

<details><summary>Reference Solution</summary>

Joint entropy **`2.044659 nats`**, mutual information **`0.521609 nats`**; both linear and cosine Bayes-optimal gaps vanish to machine precision (**`0.0`**); factorized negative ELBO rises to **`2.566268 nats`**, matching mutual information with **`0.0`** error.

</details>

</details>

---

> **If You Remember Only 3 Things & Next Chapter Navigation**
>
> 1. **Continuous Latents Rely on a Noise Corridor for Stability & One-Step Flow Maps for Speed**: Dropping discrete VQ is not free—$\sigma$-VAE must sit inside the corridor bounded by the Lyapunov stability floor and Shannon capacity ceiling to contain exposure bias, while LSD one-step flow maps remove the CPU NFE wall.
> 2. **Discrete Diffusion Unlocks In-Place Editing & Block Diffusion Unlocks Streaming First-Packet Speed**: Absorbing masked diffusion uses bidirectional attention and $w(\tau_{\mathrm{mask}})$ weighting for parallel unmasking and zero-shot word insertion/deletion, while block diffusion pairs inter-block causal KV caching with intra-block bidirectional denoising to pull first-packet latency down from hundreds of milliseconds to tens of milliseconds.
> 3. **Cut Estimator Variance Before Feeding Bidirectional Diffusion into DPO**: Plugging noisy ELBO estimates into a strictly convex DPO loss triggers Jensen inflation; VRPO maximizes distinct timesteps ($n_{\mathrm{mask}} = 1$) with antithetic pairs to cut variance nearly `6×` with zero extra forward passes.
>
> **Next Chapter Navigation**: If your stack handles far-field room reverberation, overlapped multi-talker capture, 3D spatial audio, or open-fit hearing-aid latency caps, continue to **[Chapter 18: Extension II — Spatial Audio, Mic-Array Bridge & Generative SE](../chapters_en/18_spatial-array-enhancement-bridge.md)**; or jump directly to **[Chapter 19 (Talking Avatars & Embodied Audio-VLA)](../chapters_en/19_embodied-av-avatars-gui-agents.md)** or **[Chapter 20 (Clinical, Neural & Scientific Acoustics)](../chapters_en/20_clinical-neuro-and-scientific-acoustics.md)**.

---
