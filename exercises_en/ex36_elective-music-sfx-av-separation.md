# Volume 7 Standalone Solutions · Chapter 36 · Music Generation, Foley SFX, and Multimodal Source Separation

🌐 [简体中文](../exercises/ex36_elective-music-sfx-av-separation.md) ｜ **English**

> This workbook provides standalone solutions for [Chapter 36: Broadband SFX, Long-Form Music, Audiovisual Sync, and Open-Prompt Separation](../chapters_en/36_elective-music-sfx-av-separation.md#q-e36-01), covering all **11** exercises (`E36-01`–`E36-11`). Every derivation aligns with `q-e36-01`–`q-e36-11` and `codes/chapters/ch08/chapter08_experiments.py`.
>
> - **Back to Chapter**: [Chapter 36 Main Text](../chapters_en/36_elective-music-sfx-av-separation.md) | **CLI Entry**: `python3 scripts/omni_lab.py run <cli_spec_id> --trace`

## Exercise Index and CLI Reproducibility Map

> **CLI Compatibility Mapping Note**: In the table below, all `E08-*` identifiers bound to `E36-01`–`E36-11` are legacy compatibility `cli_spec_id` values. Their CLI readings come from the reference regression suites registered in `schema/exercise_registry_v3.json` for backward compatibility, while every hand derivation matches `q-e36-01`–`q-e36-11` one-to-one.

| Exercise | Tier / Type | CLI ID | Chapter Anchor and Verification Core |
|---|---|---|---|
| [`E36-01`](#e36-01) | T3 · Proof / Hand Check | `E08-01` | [`q-e36-01`](../chapters_en/36_elective-music-sfx-av-separation.md#q-e36-01) `AdaLN-Zero` deadlock proof and hand check |
| [`E36-02`](#e36-02) | T3 · Singularity-Free | `E08-03` | [`q-e36-02`](../chapters_en/36_elective-music-sfx-av-separation.md#q-e36-02) Division-free `v`-prediction and flow curvature |
| [`E36-03`](#e36-03) | T1 · Contraction Bound | `E08-05` | [`q-e36-03`](../chapters_en/36_elective-music-sfx-av-separation.md#q-e36-03) Dual-CFG reduction, ordering, and clipping cliff |
| [`E36-04`](#e36-04) | T2 · Tangent Proof | `E08-08` | [`q-e36-04`](../chapters_en/36_elective-music-sfx-av-separation.md#q-e36-04) Matched-noise mask, REPA tangent, and drift |
| [`E36-05`](#e36-05) | T1 · Drift Split | `E08-09` | [`q-e36-05`](../chapters_en/36_elective-music-sfx-av-separation.md#q-e36-05) Four-minute step budget and 96-bar drift |
| [`E36-06`](#e36-06) | T2 · Collisions / Mono | `E08-10` | [`q-e36-06`](../chapters_en/36_elective-music-sfx-av-separation.md#q-e36-06) `180 BPM` collisions and `<120 Hz` mono sum |
| [`E36-07`](#e36-07) | T1 · Sub-Frame Fit | `E08-12` | [`q-e36-07`](../chapters_en/36_elective-music-sfx-av-separation.md#q-e36-07) Asymmetric ITU-R window, sub-frame, and FAD |
| [`E36-08`](#e36-08) | T2 · Phase Lock | `E08-13` | [`q-e36-08`](../chapters_en/36_elective-music-sfx-av-separation.md#q-e36-08) `Scaled-RoPE` phase lock and Audio Sink |
| [`E36-09`](#e36-09) | T4 · Tensor Audit | `E08-14` | [`q-e36-09`](../chapters_en/36_elective-music-sfx-av-separation.md#q-e36-09) JAVG `54×` imbalance and `SAM 464d` shape |
| [`E36-10`](#e36-10) | T1 · Conservation | `E08-15` | [`q-e36-10`](../chapters_en/36_elective-music-sfx-av-separation.md#q-e36-10) `500 Hz` phase zeroing and equal mix split |
| [`E36-11`](#e36-11) | T4 · System Trade-Off | `E08-16` | [`q-e36-11`](../chapters_en/36_elective-music-sfx-av-separation.md#q-e36-11) `Best-of-k` knee, mismatch, and live limit |

---

> **CLI Compatibility Note (`E36-01`–`E36-11`)**: The CLI compatibility readings for the 11 exercises below come from the reference regression suites bound in `schema/exercise_registry_v3.json` for backward compatibility, while every hand derivation matches `q-e36-01`–`q-e36-11` one-to-one.

<a id="e36-01"></a>

### E36-01 · AdaLN-Zero Deadlock Proof and Hand Calculation

- **Type**: T3 Proof and Hand Check | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E08-01 --trace` | **Chapter**: [`q-e36-01`](../chapters_en/36_elective-music-sfx-av-separation.md#q-e36-01)
- **Prompt**: Prove that writing bare $\boldsymbol{\gamma}_1$ zeroes both $\partial\mathcal{L}/\partial\boldsymbol{\alpha}_1$ and $\partial\mathcal{L}/\partial\boldsymbol{\gamma}_1$ at step 0; compute $\mathbf{H}_1$ for $\mathbf{x}=[2,6]^\top$, $\boldsymbol{\gamma}_1=[0.25,-0.25]^\top$, and $\boldsymbol{\beta}_1=[1,-1]^\top$, and check against `E08-01`.

$$\frac{\partial \mathcal{L}}{\partial \boldsymbol{\alpha}_1} = \frac{\partial \mathcal{L}}{\partial \mathbf{Y}} \odot \mathrm{Attn}(\mathbf{0}) = \mathbf{0}, \qquad \frac{\partial \mathcal{L}}{\partial \boldsymbol{\gamma}_1}\Big|_{\boldsymbol{\alpha}_1=\mathbf{0}} = \mathbf{0} \tag{S36-1}$$

Here, $\mathbf{Y}$ denotes the residual output, $\boldsymbol{\alpha}_1$ and $\boldsymbol{\gamma}_1$ denote zero-initialized residual gate and normalization scale vectors, and $\mathcal{L}$ is the training loss.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Deadlock and fix**: Writing bare $\boldsymbol{\gamma}_1 \odot \mathrm{LN}(\mathbf{X})$ yields all-zero activations at step 0, forcing $\mathrm{Attn}(\mathbf{0})=\mathbf{0}$ alongside $\boldsymbol{\alpha}_1=\mathbf{0}$ in a mutual zero-gradient deadlock. Rewriting the modulation as $(\mathbf{1}+\boldsymbol{\gamma}_1)\odot\mathrm{LN}(\mathbf{X})+\boldsymbol{\beta}_1$ keeps step-0 activations nonzero and immediately activates $\partial\mathcal{L}/\partial\boldsymbol{\alpha}_1$.
2. **Hand check**: Since $\mathrm{LN}([2,6]^\top)=[-1,+1]^\top$, we obtain $\mathbf{H}_1 = [1.25,0.75]^\top\odot[-1,1]^\top + [1,-1]^\top = \mathbf{[-0.25, -0.25]^\top}$.
3. **CLI compatibility reading (`E08-01`, reference regression suite)**: Identity mapping error is `0.0`, Jacobian error is `1.40e-10`, activation perturbation is `1.7913`, and first-step gate gradient is `0.4108`.

</details>

**Common Pitfall**: Hand-checking 2D `LayerNorm` requires population variance (dividing by $d=2$); using sample variance ($d-1$) yields the wrong normalized vector.

---

<a id="e36-02"></a>

### E36-02 · Singularity-Free v-Prediction Derivation and Flow Curvature

- **Type**: T3 Derivation | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E08-03 --trace` | **Chapter**: [`q-e36-02`](../chapters_en/36_elective-music-sfx-av-separation.md#q-e36-02)
- **Prompt**: From $\alpha_\tau=\sin(\tfrac{\pi}{2}\tau)$ and $\sigma_\tau=\cos(\tfrac{\pi}{2}\tau)$, derive the division-free inverse, compare error amplification of $\epsilon$-prediction versus `v`-prediction at $\tau=0.01$, and pair with `E08-03`.

$$\mathbf{z}_1 = \alpha_\tau\mathbf{z}_\tau - \sigma_\tau\mathbf{v}_\tau, \qquad \frac{\|\Delta\mathbf{z}_1^{(\epsilon)}\|}{\|\Delta\boldsymbol{\epsilon}\|} = \frac{\sigma_\tau}{\alpha_\tau}, \qquad \frac{\|\Delta\mathbf{z}_1^{(v)}\|}{\|\Delta\mathbf{v}\|} = \sigma_\tau \tag{S36-2}$$

Here, $\alpha_\tau$ and $\sigma_\tau$ denote trigonometric schedule coefficients, $\mathbf{z}_\tau$ and $\mathbf{z}_1$ denote noisy and clean latents, and $\Delta\boldsymbol{\epsilon}, \Delta\mathbf{v}$ denote unit prediction errors.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Singularity-free gain**: Because $\alpha_\tau^2+\sigma_\tau^2\equiv 1$, the rotation matrix inverse equals its transpose with no division. At $\tau=0.01$, $\alpha_{0.01}=\mathbf{0.015707}$ and $\sigma_{0.01}=\mathbf{0.999877}$: $\epsilon$-prediction amplifies error by **`63.66×`**, whereas `v`-prediction stays bounded at **`0.9999×`**.
2. **CLI compatibility reading (`E08-03`, reference regression suite)**: OT-CFM achieves tortuosity `1.0`, curvature `0.0`, and 1-step Euler error `0.0`; curved VP has curvature `0.4624`, 4-step Euler error `0.2895`, and 16-step midpoint error `0.00139`.

</details>

**Common Pitfall**: High-noise explosion under $\epsilon$-prediction stems from dividing by $\alpha_\tau$ when reconstructing the clean latent; shrinking the learning rate alone cannot cure it.

---

<a id="e36-03"></a>

### E36-03 · Dual-CFG Contraction, Ordering, and Clipping Boundary

- **Type**: T1 Algebraic Experiment | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E08-05 --trace` | **Chapter**: [`q-e36-03`](../chapters_en/36_elective-music-sfx-av-separation.md#q-e36-03)
- **Prompt**: Prove that $w_1=w_2=w_{\mathrm{cfg}}$ contracts exactly to scalar CFG; build a counterexample showing non-commutativity of condition order; locate the clipping weight-sum threshold in `E08-05`.

$$\tilde{\mathbf{v}}_\theta = \mathbf{v}(\varnothing,\varnothing) + w_{\mathrm{cfg}}\Bigl(\mathbf{v}(\mathbf{c}_1,\varnothing)-\mathbf{v}(\varnothing,\varnothing)+\mathbf{v}(\mathbf{c}_1,\mathbf{c}_2)-\mathbf{v}(\mathbf{c}_1,\varnothing)\Bigr) = \mathbf{v}(\varnothing,\varnothing) + w_{\mathrm{cfg}}\bigl(\mathbf{v}(\mathbf{c}_1,\mathbf{c}_2)-\mathbf{v}(\varnothing,\varnothing)\bigr) \tag{S36-3}$$

Here, $\mathbf{c}_1$ and $\mathbf{c}_2$ denote sequentially applied conditions, $w_{\mathrm{cfg}}$ is the shared guidance scalar, and $\tilde{\mathbf{v}}_\theta$ is the guided velocity.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Non-commutative counterexample**: Take $\mathbf{v}(\varnothing,\varnothing)=[0,0]^\top$, $\mathbf{v}(\mathbf{c}_{\mathrm{vid}},\varnothing)=[2,0]^\top$, $\mathbf{v}(\varnothing,\mathbf{c}_{\mathrm{txt}})=[1,1]^\top$, and $\mathbf{v}(\mathbf{c}_{\mathrm{vid}},\mathbf{c}_{\mathrm{txt}})=[3,2]^\top$ with weights $(4, 2)$. Video-first outputs **`[10, 4]`**, whereas text-first outputs **`[8, 6]`**, confirming that the temporal-anchor condition must come first.
2. **CLI compatibility reading (`E08-05`, reference regression suite)**: Telescoping error is $< 10^{-12}$, unguided recovery error is $< 10^{-12}$, and dual-condition NFE ratio is `1.5×`. Sweeping $w_2=1/3/6/10$ yields clipping distances `0.0 / 0.3360 / 2.8083 / 6.3790`, requiring $w_1+w_2 \le 9$.

</details>

**Common Pitfall**: Whenever $w_1 \neq w_2$, swapping condition order alters the amplification applied to shared components and degrades audiovisual hit timing.

---

<a id="e36-04"></a>

### E36-04 · Matched-Noise Masked ODE and REPA Tangent Gradient Proof

- **Type**: T2 Proof | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E08-08 --trace` | **Chapter**: [`q-e36-04`](../chapters_en/36_elective-music-sfx-av-separation.md#q-e36-04)
- **Prompt**: Explain why pasting clean $\mathbf{z}_{\mathrm{known}}$ at $\tau=0.3$ triggers boundary pops; derive Eq. `(36-9)` to prove $\langle\nabla_{\mathbf{p}}\mathcal{L}_{\mathrm{REPA}},\mathbf{p}\rangle=0$; explain why `REPA` should not sit at the final DiT layer.

$$\nabla_{\mathbf{p}}\mathcal{L}_{\mathrm{REPA}}^{(t)} = -\frac{1}{\|\mathbf{p}\|_2}\left(\mathbf{I} - \frac{\mathbf{p}\mathbf{p}^\top}{\|\mathbf{p}\|_2^2}\right)\hat{\mathbf{y}}_t^*, \qquad \bigl\langle\nabla_{\mathbf{p}}\mathcal{L}_{\mathrm{REPA}}^{(t)},\; \mathbf{p}\bigr\rangle \equiv 0 \tag{S36-4}$$

Here, $\mathbf{p}=h_\phi(\mathbf{h}_t^{(l)})$ denotes the projected latent vector, $\hat{\mathbf{y}}_t^*$ is the normalized teacher feature, and $\mathcal{L}_{\mathrm{REPA}}^{(t)}$ is the cosine alignment loss.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Matched-noise mechanism**: At $\tau=0.3$, generated regions carry `70%` noise; hard-pasting noise-free context creates an abrupt variance step that vocoders turn into boundary pops. Known context must be noised synchronously via $(1-\tau)\mathbf{z}_0 + \tau\mathbf{z}_{\mathrm{known}}$.
2. **Tangent orthogonality and layer choice**: Applying the quotient rule yields the tangent-space projector, whose inner product with $\mathbf{p}$ vanishes identically (purely directional update). Because semantic teachers lack sharp high-frequency transients, attaching `REPA` to the final DiT layer dulls transients; it belongs on early-to-middle (`1/3`) layers and is dropped at inference.
3. **CLI compatibility reading (`E08-08`, reference regression suite)**: Four-minute step totals across the four tiers are `48,000 / 5,160 / 3,000 / 1,200`; 96-bar open-loop drift is `276.43 ms` theoretical (`262.61 ms` measured), compressed to `12.33 ms` by hybrid chunked DiT.

</details>

**Common Pitfall**: The `REPA` projection head only accelerates training; always remove it at inference and never substitute it for perceptual listening evaluation.

---

<a id="e36-05"></a>

### E36-05 · Four-Minute Step Budget and 96-Bar Drift Decomposition

- **Type**: T1 Accounting | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E08-09 --trace` | **Chapter**: [`q-e36-05`](../chapters_en/36_elective-music-sfx-av-separation.md#q-e36-05)
- **Prompt**: Compute total steps for a `240 s` track across four frame-rate tiers; given $\mu_{\mathrm{bias}}=2.5\ \mathrm{ms}$ and $\sigma_{\mathrm{jit}}=14\ \mathrm{ms}$, compute theoretical RMS drift at bars `48` and `96` alongside the $\mu_{\mathrm{bias}}=0$ baseline.

$$L_{\mathrm{seq}} = D \cdot f_r \cdot Q_{\mathrm{eff}}, \qquad \mathrm{RMS}(E_b) = \sqrt{b^2\mu_{\mathrm{bias}}^2 + b\sigma_{\mathrm{jit}}^2} \tag{S36-5}$$

Here, $D=240\ \mathrm{s}$ denotes song duration, $f_r$ and $Q_{\mathrm{eff}}$ denote frame rate and effective codebook streams, $b$ is the bar index, and $\mu_{\mathrm{bias}}, \sigma_{\mathrm{jit}}$ denote per-bar bias and jitter.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Four-tier step budgets**: `MusicGen 50 Hz × 4` requires **`48,000`** steps, `Stable Audio 2 21.5 Hz` requires **`5,160`**, `HeartCodec 12.5 Hz` requires **`3,000`**, and `DiffRhythm 2 5 Hz` requires **`1,200`**.
2. **Bars `48` and `96` RMS drift**: At $b=48$, $\sqrt{120^2 + 48 \times 196} = \mathbf{154.30\ \mathrm{ms}}$ (`96.99 ms` unbiased). At $b=96$, $\sqrt{240^2 + 96 \times 196} = \mathbf{276.43\ \mathrm{ms}}$ (`137.17 ms` unbiased).
3. **CLI compatibility reading (`E08-09`, reference regression suite)**: At `160 BPM`, 32nd-note spacing is `46.875 ms`; 8 notes fall into `5` frames at `12.5 Hz` (`37.5%` collision rate), and symbolic major-triad semitone intervals match `[4, 7]` exactly.

</details>

**Common Pitfall**: Even a `2.5 ms` per-bar bias accumulates linearly with $b$ (variance growing as $b^2$), quickly overwhelming $\sqrt{b}$ random jitter in the second half of long songs.

---

<a id="e36-06"></a>

### E36-06 · High-BPM Onset Collisions and Low-Frequency Mono Summing

- **Type**: T2 Accounting | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E08-10 --trace` | **Chapter**: [`q-e36-06`](../chapters_en/36_elective-music-sfx-av-separation.md#q-e36-06)
- **Prompt**: Compute the collision rate of eight consecutive 32nd notes at `180 BPM` on `12.5 Hz` and `25 Hz` grids; apply `<120 Hz` mono summing to an out-of-phase `60 Hz` kick ($L=+1, R=-1$) and check energy loss.

$$\Delta t_{32} = \frac{60{,}000}{8\cdot\mathrm{BPM}}, \qquad \begin{bmatrix}M\\S\end{bmatrix} = \frac{1}{\sqrt{2}}\begin{bmatrix}1 & 1\\1 & -1\end{bmatrix}\begin{bmatrix}L\\R\end{bmatrix} \tag{S36-6}$$

Here, $\Delta t_{32}$ denotes 32nd-note spacing in milliseconds, $M$ and $S$ denote mid and side components, and $L, R$ denote left and right stereo channels.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Collision rate**: At `180 BPM`, $\Delta t_{32} = \mathbf{41.667\ \mathrm{ms}}$. On a `12.5 Hz` grid (`80 ms` bins), floor-binning as in `E08-09` places 8 notes into `4` bins (**`50.0%`** collision; nearest rounding uses `5` bins, or `37.5%`). On a `25 Hz` grid (`40 ms` bins), $41.667 > 40$ assigns all 8 notes to distinct frames (**`0.0%`** collision).
2. **Out-of-phase kick summing**: Original energy is $|L|^2+|R|^2=2$, transforming to $M=0$ and $S=\sqrt{2}$. High-passing the side channel below `120 Hz` ($\tilde{S}=0$) collapses energy to **`0`**, confirming complete cancellation on mono playback.
3. **CLI compatibility reading (`E08-10`, reference regression suite)**: Sub-frame audiovisual cross-correlation achieves max estimation error `0.0112 ms` and cleanly flags `-80 ms` and `+200 ms` violations.

</details>

**Common Pitfall**: Mono-summing below `120 Hz` cannot rescue a completely inverted kick; instead, it exposes and strips hazardous out-of-phase bass before release.

---

<a id="e36-07"></a>

### E36-07 · Asymmetric ITU-R Window and Parabolic Sub-Frame Cross-Correlation

- **Type**: T1 Interpolation | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E08-12 --trace` | **Chapter**: [`q-e36-07`](../chapters_en/36_elective-music-sfx-av-separation.md#q-e36-07)
- **Prompt**: Identify which failures slip past a symmetric $|\Delta_{\mathrm{AV}}|\le 100\ \mathrm{ms}$ check; given `100 Hz` readings $k^*=2$, $R[1]=0.78$, $R[2]=0.94$, and $R[3]=0.88$, compute the sub-frame offset $\hat{\Delta}_{\mathrm{AV}}$.

$$\delta^* = \frac{R[k^*-1]-R[k^*+1]}{2\bigl(R[k^*-1]-2R[k^*]+R[k^*+1]\bigr)}, \qquad \hat{\Delta}_{\mathrm{AV}} = (k^* + \delta^*)\Delta t \tag{S36-7}$$

Here, $k^*$ denotes the discrete peak index, $\delta^*$ is the sub-frame offset, $\Delta t$ is the grid step, and $\hat{\Delta}_{\mathrm{AV}}$ is the signed audiovisual offset.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Missed failures**: The ITU-R acceptance window is `[-125, +45] ms`. A symmetric threshold $|\Delta_{\mathrm{AV}}|\le 100\ \mathrm{ms}$ lets **`(+45, +100] ms` audio-early failures** slip through while falsely rejecting valid mildly lagging clips in `[-125, -100) ms`.
2. **Sub-frame calculation**: $\delta^* = (0.78-0.88)/[2(0.78-1.88+0.88)] = -0.10/(-0.44) = \mathbf{+0.2273}$ frames. Multiplying by `10 ms` gives $\hat{\Delta}_{\mathrm{AV}} = \mathbf{+22.27\ \mathrm{ms}}$, safely inside the window.
3. **CLI compatibility reading (`E08-12`, reference regression suite)**: Identical-distribution FAD is $< 10^{-12}$, shifted-sample FAD is `0.46`, and matched vs. mismatched CLAP cosines are `+0.9947 / -0.1940`.

</details>

**Common Pitfall**: Reporting unsigned `|DeSync|` hides unacceptable audio-early errors; always log signed offsets against the asymmetric perceptual window.

---

<a id="e36-08"></a>

### E36-08 · Scaled-RoPE Phase Locking and Audio Sink Crosstalk Suppression

- **Type**: T2 Derivation | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E08-13 --trace` | **Chapter**: [`q-e36-08`](../chapters_en/36_elective-music-sfx-av-separation.md#q-e36-08)
- **Prompt**: For $r_v=24\ \mathrm{FPS}$ and $r_a=12.5\ \mathrm{Hz}$, find the audio frequency scale factor and check phase difference at $t_v=t_a=3.5\ \mathrm{s}$; explain how a zero-value Audio Sink cuts crosstalk norm while preserving Softmax normalization.

$$\theta_j^{(\mathrm{aud})} = \theta_j^{(\mathrm{vid})}\,\frac{r_v}{r_a}, \qquad \Delta\varphi_j = \theta_j^{(\mathrm{vid})}\,r_v\,(t_v - t_a) \tag{S36-8}$$

Here, $r_v$ and $r_a$ denote video and audio frame rates, $\theta_j^{(\mathrm{vid})}$ and $\theta_j^{(\mathrm{aud})}$ denote the $j$-th rotary base frequencies, and $t_v, t_a$ denote physical timestamps.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Scaling and phase lock**: The scale factor is $r_v/r_a = 24/12.5 = \mathbf{1.92}$. At $3.5\ \mathrm{s}$, video index is `84` and audio index is `43.75`; scaling maps audio to $43.75 \times 1.92 = \mathbf{84.0}$, giving exact phase difference **`0.0 rad`**.
2. **Audio Sink mechanism**: Adding a fixed zero-value slot $\mathbf{v}_{\mathrm{sink}}=\mathbf{0}$ keeps $\exp(s_{\mathrm{sink}})$ in the Softmax denominator so weights still sum to `1`, while draining excess cross-modal attention mass during silence or black frames to suppress output norm.
3. **CLI compatibility reading (`E08-13`, reference regression suite)**: `SAM Audio` uses `1,920×` compression, `40 ms` frames, `[25, 256]` shape for `1 s`, and `0.0` unpack error; 16-step midpoint (`32 NFE`) achieves RMSE `0.000571`, reducing 4-step Euler error (`0.021608`) by `37.8×`.

</details>

**Common Pitfall**: Feeding raw frame indices from mismatched audio and video frame rates into shared RoPE desynchronizes the two clocks within seconds.

---

<a id="e36-09"></a>

### E36-09 · JAVG Token Imbalance and SAM Audio 464d Tensor Accounting

- **Type**: T4 Architecture Accounting | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E08-14 --trace` | **Chapter**: [`q-e36-09`](../chapters_en/36_elective-music-sfx-av-separation.md#q-e36-09)
- **Prompt**: Compute the token ratio for a `4.0 s` `24 FPS` clip (`8×` temporal compression, `448` patches per frame) paired with `25 Hz` audio and explain $\lambda_a$; write the `4.0 s` `SAM Audio 464d` input shape and total NFE for `Best-of-4`.

$$N_v = \frac{D f_v}{R_t}\,P_{\mathrm{spatial}}, \qquad N_a = D f_a, \qquad C_{\mathrm{in}} = 256 + 128 + 64 + 16 = 464 \tag{S36-9}$$

Here, $D=4\ \mathrm{s}$ denotes clip duration, $f_v$ and $f_a$ denote video and audio feature rates, $N_v$ and $N_a$ denote token counts, $R_t=8$ is temporal compression, $P_{\mathrm{spatial}}=448$ is patches per frame, and $C_{\mathrm{in}}$ is the concatenated `SAM Audio` channel width.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Token imbalance**: $N_v = (4 \times 24 / 8) \times 448 = \mathbf{5{,}376}$ and $N_a = 4 \times 25 = \mathbf{100}$, a ratio of **`53.76 : 1`**. Without $\lambda_a > 1$, audio contributes under `2%` of total gradient norm and gets drowned out by video.
2. **`SAM Audio` shape and NFE**: `4.0 s` at `25 Hz` produces `100` frames; concatenating dual noisy stems (`256d`), mixture (`128d`), visual mask (`64d`), and span prompt (`16d`) gives **`(100, 464)`**. A 16-step midpoint solver takes `32 NFE` per candidate, totaling **`128 NFE`** for `Best-of-4`.
3. **CLI compatibility reading (`E08-14`, reference regression suite)**: Scale-invariance error is `0.0 dB`, conservation projection lowers relative residual error from `0.0985` to $< 10^{-12}$, and target SI-SDR reaches `16.618 dB` (`+15.611 dB` gain).

</details>

**Common Pitfall**: Each midpoint step performs two forward passes, so `16` steps cost `32 NFE` per candidate rather than `16 × 4 = 64 NFE`.

---

<a id="e36-10"></a>

### E36-10 · Four-Number SI-SDR Phase Trap and Mixture Conservation

- **Type**: T1 Optimization Proof | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E08-15 --trace` | **Chapter**: [`q-e36-10`](../chapters_en/36_elective-music-sfx-av-separation.md#q-e36-10)
- **Prompt**: Construct a four-point `500 Hz` sequence to find the smallest delay that zeroes SI-SDR projection; given mixture `12`, target `5`, and residual `3`, compute the equal split and prove it minimizes total squared edit cost.

$$\delta_1^2 + \delta_2^2 = \frac{(\delta_1+\delta_2)^2 + (\delta_1-\delta_2)^2}{2} \ge \frac{e_{\mathrm{cons}}^2}{2} \iff \delta_1 = \delta_2 = \frac{e_{\mathrm{cons}}}{2} \tag{S36-10}$$

Here, $e_{\mathrm{cons}} = y - (\hat{s}_{\mathrm{tgt}}+\hat{s}_{\mathrm{res}})$ denotes the conservation residual, and $\delta_1, \delta_2$ denote corrections allocated to the two stems.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Four-point `500 Hz` phase trap**: One period lasts `2.0 ms`; sampling every `0.5 ms` yields $\mathbf{s}=[1,0,-1,0]$. A quarter-cycle shift of only **`0.5 ms`** produces $\hat{\mathbf{s}}=[0,1,0,-1]$, zeroing the inner product and collapsing SI-SDR to $-\infty\ \mathrm{dB}$.
2. **Optimality of equal splitting**: The gap is $e_{\mathrm{cons}} = 12 - 8 = \mathbf{4}$. Adding `2` to each stem yields target **`7`** and residual **`5`**, attaining the unique minimum squared edit cost $2^2+2^2 = \mathbf{8}$ in Eq. `(S36-10)`.
3. **CLI compatibility reading (`E08-15`, reference regression suite)**: `3 s` at `25 Hz` gives `75` frames with `30` active frames (`40%`), and four-stream concatenation equals `464d` exactly.

</details>

**Common Pitfall**: Generative source separation is highly sensitive to sub-millisecond phase shifts; always report multi-resolution STFT magnitude and perceptual metrics alongside SI-SDR.

---

<a id="e36-11"></a>

### E36-11 · Best-of-k Inflection, Judge Mismatch, and Real-Time Boundary

- **Type**: T4 System Selection | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E08-16 --trace` | **Chapter**: [`q-e36-11`](../chapters_en/36_elective-music-sfx-av-separation.md#q-e36-11)
- **Prompt**: Compare marginal gain from `k=8` to `k=16`, contrast true lift at $\rho=0.85$ versus `0.05`, and explain why `<50 ms` live calls should not deploy `SAM Audio Best-of-8`.

$$\Delta Q_{\mathrm{Bo}k} \approx \rho\,\sigma_Q\,\mathbb{E}\!\left[\max_{1 \le j \le k} Z_j\right], \qquad \frac{\Delta Q(0.85)}{\Delta Q(0.05)} = 17.0\times \tag{S36-11}$$

Here, $\rho$ denotes judge correlation with human perception, $\sigma_Q$ is single-draw quality standard deviation, and $Z_j \sim \mathcal{N}(0,1)$ are standard normal draws.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Inflection and judge mismatch**: Going from `k=1` to `k=8` lifts the extreme-value factor from `0` to **`1.42`** (`E08-16` reference regression suite measures `+2.902 dB`). Doubling compute to `k=16` (`512 NFE`) adds only **`+0.35`** (to `1.77`), sharply lowering efficiency. At $\sigma_Q=2\ \mathrm{dB}$ and `k=8`, $\rho=0.85$ yields **`+2.41 dB`**, whereas a mismatched judge at $\rho=0.05$ collapses to **`+0.14 dB`** (`17×` drop; the uncorrelated `E08-16` baseline measures just `+0.291 dB`).
2. **Unsuitable for live calls**: `Best-of-8` requires non-causal full-clip encoding, `256 NFE`, and reranking, violating both the `50 ms` latency budget and strict causality; live call enhancement requires causal array or low-latency front ends.

</details>

**Common Pitfall**: Scaling up `k` in an uncalibrated acoustic domain without checking judge correlation $\rho$ merely overfits judge bias without improving real listening quality.
