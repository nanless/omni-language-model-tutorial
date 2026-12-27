# Workbook: Chapter 8: Music, SFX, Native Audio-Video Generation & Prompted Separation

🌐 [简体中文](../exercises/ex08_music-sfx-av-generation.md) ｜ **English**

> This companion workbook collects all **16** zero-GPU exercises and progressive solutions (`E08-01–E08-16`) for [Chapter 8: Music, SFX, Native Audio-Video Generation & Prompted Separation](../chapters_en/08_music-sfx-av-generation.md) in Volume III alongside the main monograph.
>
> - **Back to chapter**: [Chapter 8: Music, SFX, Native Audio-Video Generation & Prompted Separation](../chapters_en/08_music-sfx-av-generation.md)
> - **Check student stubs**: `.venv/bin/python scripts/omni_lab.py check ch08`
> - **List chapter runners**: `.venv/bin/python scripts/omni_lab.py run ch08 --list`

---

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
- **Key Step**: $\Delta\mathbf{v}_1=(0.6,0.4,0.0,-0.1)^\top$, $\Delta\mathbf{v}_2=(0.1,0.1,0.7,0.6)^\top$; collapse matches exact zero to machine precision, NFE multiplier **`1.5×`**.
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
- **Final Answer**: Relative conservation error drops from **`0.098479`** (`9.85%`) to machine precision (exact zero); target SI-SDR improves from `1.007 dB` to **`16.618 dB`** (**`SI-SDRi = +15.611 dB`**); always check $\alpha^*>0$ to catch $c=-1$ inversion.

</details>

<details>
<summary>Extended Exercises: Remaining 11 Hand Calculations and Zero-GPU Labs (E08-02 to E08-04, E08-06 to E08-07, E08-09, E08-11 to E08-13, E08-15 to E08-16)</summary>

<a id="e08-02"></a>

#### E08-02 `[Warm-Up · Paper]`: Exact $v$-Prediction Inversion & Ultra-Low-SNR Stability

Under $\alpha_\tau=\sin(\frac{\pi}{2}\tau)$, $\sigma_\tau=\cos(\frac{\pi}{2}\tau)$ for $\mathbf{z}_1=(1.2,-0.8,0.5,-1.5)^\top$ and $\boldsymbol{\epsilon}=(-0.4,0.9,-1.1,0.7)^\top$: (1) compute $\mathrm{SNR}(\tau)$ at $\tau\in\{0.05, 0.50, 0.95\}$; (2) compare $\epsilon$-pred vs. Eq. `(8-3)` $v$-pred error amplification at $\tau=0.05$.

- **Solution**: SNRs are **`-22.08 dB`**, **`0.0 dB`**, **`+22.08 dB`**; reconstruction matches to machine precision; at $\tau=0.05$, $\epsilon$-pred amplifies error `12.7062×` vs. $v$-pred's `0.9969×` (ratio $1/\alpha_\tau\approx 12.7455$).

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

- **Solution**: Scale $r_v/r_a\approx\mathbf{0.5805}$ drops `1.0 s` error from **`3.0705 rad`** to machine precision (both at `1.0 s` and `3.5 s`); Audio Sink absorbs **`74.08%`** excess attention, cutting noise norm from **`2.0799`** to **`0.5390`**.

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

> **If You Remember Only 3 Things & Next Chapter Navigation**
>
> 1. **Continuous VAE + 1D DiT + OT-CFM / REPA Unify Wideband Audio Generation**: AdaLN-Zero stabilizes deep diffusion transformers, $v$-prediction removes low-SNR singularities, OT-CFM compresses inference steps while REPA cuts training steps, and dual-condition guidance must stay within the $w_1 + w_2 \le 9$ clipping ceiling.
> 2. **Long-Form Music & AV Sync Require Structural Planning Plus Physical Clock Lock**: Open-loop autoregression amplifies tempo drift quadratically with bar count, requiring hybrid LM + DiT grids; native audiovisual synthesis locks physical seconds via Scaled-RoPE ($r_v / r_a$) and validates against the signed asymmetric ITU-R window $[-125, +45]\ \mathrm{ms}$.
> 3. **Dual-Track Conservative Separation Is an Offline High-Precision Route**: SAM Audio pairs `464d` frame-level concatenation with dual-track mixture-conservation projection and `Best-of-8` (`256 NFE`) reranking to boost perceptual separation, yet high offline NFE cannot satisfy `< 50 ms` live call budgets.
>
> **Next Chapter Navigation (Part II → Part III)**: This wraps up Part II ("Single-Stream Understanding & Synthesis, Multi-Stream Backbones, Audio Reasoning & General Audio Generation", Chapters 5–8). Next, enter **Part III: Real-Time Dialogue & Agent Systems** in **[Chapter 9: Full-Duplex Dialogue, Turn-Taking & Natural Interruption](../chapters_en/09_full-duplex-dialogue.md)**—shifting from offline audio quality to `200 ms` telephone-grade listening, speaking, backchanneling, and barge-in.

---
