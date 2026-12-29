# Volume 7 Standalone Solutions · Appendix C · Gate-3 Advanced Mathematical Derivations

🌐 [简体中文](../exercises/ex38_appendix-advanced-math.md) ｜ **English**

> This workbook provides standalone solutions for [Appendix C: Advanced Mathematical Derivations and Six New Theorem Proofs](../chapters_en/40_appendix-advanced-math.md#q-e38-01). It preserves all **6** foundational Appendix C exercises (legacy `E23-01`–`E23-06`) and connects them to the six new theorems `C-N1`–`C-N6` (`E38-01`–`E38-06`).
>
> - **Back to Appendix**: [Appendix C Main Text](../chapters_en/40_appendix-advanced-math.md) | **CLI Entry**: `python3 scripts/omni_lab.py run <23.1..23.6> --trace` (accepts `23.1..23.6` or `E23-01..06`, invoking `codes/chapters/appendix_c/verify_gate3.py`)

## Exercise Index and CLI Reproducibility Map

> **CLI Compatibility Mapping Note**: In the table below, `23.1`–`23.6` bound to `E38-01`–`E38-06` are legacy compatibility `cli_spec_id` values. Their CLI readings come from the reference regression suites registered in `schema/exercise_registry_v3.json` for backward compatibility, while each hand derivation matches `q-e38-01`–`q-e38-06` one-to-one. In particular, `23.3`–`23.5` bound to `E38-03`–`E38-05` retain the legacy `appendix_c` ordering (verifying InfoNCE/FAD, FOA/Wigner-D, and queueing/CTMC baselines respectively) independently of the corresponding new hand derivations.

| Exercise | Tier / Type | CLI ID (Compatibility Alias) | Section and New Theorem | Verification Core |
|---|---|---|---|---|
| [`E38-01`](#e38-01) | T2 · Proof / Check | `23.1` (`E23-01`) | §C.1 / `C-N3` | Asymmetric PPO clip and three-policy truncated IS |
| [`E38-02`](#e38-02) | T3 · Limit / Numeric | `23.2` (`E23-02`) | §C.2 / `C-N4` / `C-N6` | Absorbing ELBO, VRPO, and bimodal OT-CFM |
| [`E38-03`](#e38-03) | T2 · Spectral / Proj | `23.3` (`E23-03`) | §C.3 / `C-N1` / `C-N2` / `C-N5` | Interleaved TMRoPE, DeltaNet, and SARSteer |
| [`E38-04`](#e38-04) | T3 · Info / Eval | `23.4` (`E23-04`) | §C.4 | InfoNCE ceiling, PSD FAD, and BT-Elo |
| [`E38-05`](#e38-05) | T4 · Spatial Group | `23.5` (`E23-05`) | §C.5 | FOA mirror inversion and Wigner-D rotation |
| [`E38-06`](#e38-06) | T4 · Queue / Quant | `23.6` (`E23-06`) | §C.6 | Kingman halving, Hessian KKT, and SmoothQuant |

---

> **CLI Compatibility Note (`E38-01`–`E38-06`)**: The CLI compatibility readings for the 6 exercises below come from the reference regression suites bound in `schema/exercise_registry_v3.json` for backward compatibility, while every worked derivation matches `q-e38-01`–`q-e38-06` one-to-one.

<a id="e38-01"></a>

### E38-01 · Asymmetric PPO Clipping and Three-Distribution Async Off-Policy IS (`C-N3`)

- **Type**: T2 Proof and Check | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run 23.1 --trace` (alias `E23-01`) | **Appendix**: [`q-e38-01`](../chapters_en/40_appendix-advanced-math.md#q-e38-01)
- **Prompt**: (1) For $\varepsilon_{\mathrm{clip}}=0.2$, $\hat{A}_t=+1.5$, and $\rho_t=0.65$, decide whether the gradient locks to zero. (2) For $\pi_{\mathrm{beh}}=[0.99,0.01]$, $\pi_{\mathrm{old}}=[0.95,0.05]$, $\pi_\theta=[0.90,0.10]$, and $g=[1,1]$, compute bias, variance, and MSE unclipped versus clipped at $C_{\mathrm{is}}=2.0$.

$$L_t^{\mathrm{CLIP}} = \min\!\Bigl(\rho_t\hat{A}_t,\; \operatorname{clip}(\rho_t, 1-\varepsilon_{\mathrm{clip}}, 1+\varepsilon_{\mathrm{clip}})\hat{A}_t\Bigr), \qquad \mathrm{MSE}(\hat{g}) = \mathrm{Var}(\hat{g}) + \mathrm{Bias}(\hat{g})^2 \tag{S38-1}$$

Here, $\rho_t$ and $\hat{A}_t$ denote policy ratio and advantage, $\varepsilon_{\mathrm{clip}}$ is the clipping radius, and $\hat{g}=\bar{\rho}g$ is the importance-sampled gradient estimator.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **PPO does not lock to zero**: Unclipped $0.65 \times 1.5 = \mathbf{0.975}$ is smaller than clipped $0.8 \times 1.5 = \mathbf{1.20}$, so $\min$ selects the unclipped branch and preserves the `+1.5` gradient to pull the under-weighted high-advantage action back up.
2. **Three-distribution truncated IS**: True expectation is `1.0`, true ratios are $\rho_{\mathrm{true}}=[10/11,\ 10.0]$, and truncated ratios are $\bar{\rho}=[10/11,\ 2.0]$. Unclipped mean is `1.0`, bias is **`0.0`**, and variance equals MSE at **`0.818182`**. Clipping gives mean `0.92`, bias **`-0.08`**, variance **`0.011782`**, and MSE **`0.018182`**—an exact **`45.0×`** MSE reduction.
3. **CLI compatibility reading (`23.1`, reference regression suite)**: DPO partition error is $< 10^{-12}$, $k_3$ KL reduces variance `62.5×` (`0.2510 → 0.0040`), GSPO linear variance drops `249.5×`, and DiffRO gradient error is `4.84e-11`.

</details>

**Common Pitfall**: Positive advantage locks the gradient to zero only when $\rho_t > 1+\varepsilon_{\mathrm{clip}}$; falling below the lower bound still retains a restoring gradient.

---

<a id="e38-02"></a>

### E38-02 · Absorbing ELBO, VRPO Jensen Convergence, and Bimodal OT-CFM (`C-N4` / `C-N6`)

- **Type**: T3 Limit and Numeric | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run 23.2 --trace` (alias `E23-02`) | **Appendix**: [`q-e38-02`](../chapters_en/40_appendix-advanced-math.md#q-e38-02)
- **Prompt**: (1) Under linear schedule $\bar{\alpha}_{\tau_{\mathrm{mask}}}=1-\tau_{\mathrm{mask}}$, prove why $1/\tau_{\mathrm{mask}}$ does not make the ELBO integral diverge. (2) Build an even-symmetric function confirming $\rho=+1$ and doubled variance. (3) For $\mu=\pm 2, \sigma_0=1, \sigma_1=0$, evaluate marginal velocity at $(\tau=0.5, x=0.5)$ and prove single-step Heun is exact on $x'=2\tau$.

$$\frac{-\bar{\alpha}'_{\tau_{\mathrm{mask}}}}{1-\bar{\alpha}_{\tau_{\mathrm{mask}}}}\,P\bigl(x_{\tau_{\mathrm{mask}},i}=\mathrm{[M]}\bigr) = \frac{1}{\tau_{\mathrm{mask}}}\cdot\tau_{\mathrm{mask}} \equiv 1, \qquad u_\tau(x) = \frac{\mu\tanh\!\bigl(\tau\mu x/(1-\tau)^2\bigr) - x}{1-\tau} \tag{S38-2}$$

Here, $\bar{\alpha}_{\tau_{\mathrm{mask}}}$ denotes the linear retention probability, $P(x_{\tau_{\mathrm{mask}},i}=\mathrm{[M]})$ is the marginal mask probability, $\mu$ is the bimodal mean, and $u_\tau(x)$ is the marginal velocity field.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Singularity cancellation and even symmetry**: Under linear scheduling, the marginal mask probability equals $\tau_{\mathrm{mask}}$ exactly, canceling the outer $1/\tau_{\mathrm{mask}}$ weight to constant **`1`** in expectation; uniformly bounded cross-entropy then guarantees a finite integral. Choosing $h(\tau_{\mathrm{rev}})=(\tau_{\mathrm{rev}}-0.5)^2$ satisfies $h(1-\tau_{\mathrm{rev}})\equiv h(\tau_{\mathrm{rev}})$, forcing $\rho=+1$ and **doubling (`2.0×`)** paired-mean variance relative to two independent draws.
2. **Bimodal velocity and exact Heun**: Substituting gives $(1-\tau)^2=0.25$ and argument `2.0`, so $m_{\mathrm{post}}=2\tanh(2)=\mathbf{1.9281}$ and $u_{0.5}(0.5)=(1.9281-0.5)/0.5=\mathbf{2.8561}$. On $x'=2\tau$, one Heun step ($h=1$) yields $k_1=0$ and $k_2=2$, giving $x_1^{\mathrm{Heun}}=\mathbf{1.0}$ with **`0.0`** error.
3. **CLI compatibility reading (`23.2`, reference regression suite)**: Idempotent-absorption error is `0.0`, matrix-exponential mismatch is $< 10^{-12}$, ELBO approximation error is `0.0012`, and VRPO cuts variance by **`12,475×`**.

</details>

**Common Pitfall**: Finiteness of the ELBO relies on cancellation in expectation; single-sample Monte Carlo training still needs a lower cutoff $\epsilon_\tau > 0$ to avoid infinite second moments.

---

> **CLI Compatibility Note (`E38-03`–`E38-05` Legacy Ordering)**: The `23.3`–`23.5` CLI compatibility readings below come from the reference regression suites bound in `schema/exercise_registry_v3.json` (preserving legacy `appendix_c` ordering for backward compatibility), while each worked derivation matches `q-e38-03`–`q-e38-05` one-to-one.

<a id="e38-03"></a>

### E38-03 · 3D Interleaved TMRoPE, DeltaNet Spectral Bound, and SARSteer (`C-N1` / `C-N2` / `C-N5`)

- **Type**: T2 Spectral and Projection | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run 23.3 --trace` (alias `E23-03`) | **Appendix**: [`q-e38-03`](../chapters_en/40_appendix-advanced-math.md#q-e38-03)
- **Prompt**: (1) At $\theta_{\mathrm{base}}=10^6, d_k=128$, compute the duration ratio between contiguous `[16,24,24]` (`25 Hz`) and interleaved `[24,20,20]` (`12.5 Hz`) and explain pure-audio fallback. (2) Judge stability for $\|\mathbf{k}_t\|_2=2, \alpha_t=1, \beta_t=1.5$. (3) Find optimal unit steering and norm retention for $\mathbf{Q}_{\mathrm{safe}}=[1,0,0]^\top, \mathbf{v}_{\mathrm{ref}}=[0.8,0.6,0]^\top$.

$$\frac{\lambda_{\max}^{\mathrm{inter}}}{\lambda_{\max}^{\mathrm{contig}}} = \theta_{\mathrm{base}}^{\frac{2(63-15)}{128}}\frac{\Delta t_{\mathrm{inter}}}{\Delta t_{\mathrm{contig}}}, \qquad \lambda_k = \alpha_t\bigl(1 - \beta_t\|\mathbf{k}_t\|_2^2\bigr), \qquad \mathbf{v}_\perp = \frac{(\mathbf{I}-\mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top)\mathbf{v}_{\mathrm{ref}}}{\|(\mathbf{I}-\mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top)\mathbf{v}_{\mathrm{ref}}\|_2} \tag{S38-3}$$

Here, $\lambda_{\max}$ denotes maximum alias-free period, $\theta_{\mathrm{base}}=10^6$ is the rotary base, $\Delta t$ is step duration, $\lambda_k$ is the key-direction transition eigenvalue, $\mathbf{k}_t$ is the key vector at step $t$, $\alpha_t$ and $\beta_t$ denote decay and erase factors, $\mathbf{Q}_{\mathrm{safe}}$ is the benign subspace basis, $\mathbf{v}_{\mathrm{ref}}$ is the raw refusal direction, and $\mathbf{v}_\perp$ is the projected optimal unit steering vector.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **TMRoPE duration ratio**: Contiguous slicing stops at temporal index $j=15$, yielding period $2\pi(10^6)^{15/64}\times 0.04=\mathbf{6.4046\ \mathrm{s}}$. Interleaved slicing reaches $j=63$ at `12.5 Hz` (`0.08 s`), extending the period to **`112.5168 h`**, a ratio of $10^{4.5}\times 2=\mathbf{6.3246\times 10^4\times}$. Pure audio shares identical coordinates across all three axes and collapses to full-capacity 1D RoPE, escaping the `6.40 s` limit.
2. **DeltaNet and SARSteer**: The transition eigenvalue is $\lambda_k = 1 \times (1 - 1.5 \times 4) = \mathbf{-5.0}$; since $|\lambda_k|=5>1$, the recurrence **diverges** without key unit-normalization. Orthogonal projection gives $\mathbf{P}_\perp\mathbf{v}_{\mathrm{ref}}=[0,0.6,0]^\top$, yielding optimal unit vector $\mathbf{v}_\perp=\mathbf{[0,1,0]^\top}$ and retained norm ratio **`0.60`** (`0.0` benign drift).
3. **CLI compatibility reading (`23.3`, reference regression suite)**: InfoNCE approaches the true `1.2819 nats` as $K=4/16/64$ (`0.7629 → 1.1210 → 1.2513`), and rank-deficient PSD-FAD yields finite real value `17.7858`.

</details>

**Common Pitfall**: DeltaNet's $\beta_t \in [0, 2]$ stability window holds only when $\|\mathbf{k}_t\|_2 = 1$; omitting $L_2$ key normalization still triggers divergence.

---

<a id="e38-04"></a>

### E38-04 · InfoNCE Ceiling, PSD FAD, and BT-Elo Debiasing

- **Type**: T3 Information and Eval | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run 23.4 --trace` (alias `E23-04`) | **Appendix**: [`q-e38-04`](../chapters_en/40_appendix-advanced-math.md#q-e38-04)
- **Prompt**: (1) For $I(A;T)=5.0\ \mathrm{nats}$ and $K=32$, find the InfoNCE ceiling and minimum $K_{\min}$. (2) Compute exact FAD for equal-mean $\boldsymbol{\Sigma}_r=\operatorname{diag}(4,1)$ and $\boldsymbol{\Sigma}_g=\operatorname{diag}(1,4)$. (3) Prove symmetric dual-order swapping cancels $\delta_{\mathrm{pos}}$.

$$\ln K - \mathcal{L}_{\mathrm{InfoNCE}} \le \ln K, \qquad \mathrm{FAD}_{\mathrm{diag}} = \sum_{k=1}^{d}\Bigl(\sqrt{\sigma_{r,k}^2}-\sqrt{\sigma_{g,k}^2}\Bigr)^2, \qquad \frac{\operatorname{logit} p^{\mathrm{fwd}} + \operatorname{logit} p^{\mathrm{rev}}}{2} = \beta_i - \beta_j \tag{S38-4}$$

Here, $K$ denotes candidate batch size, $\sigma_{r,k}^2$ and $\sigma_{g,k}^2$ denote diagonal variances, and $\beta_i, \beta_j$ denote true system skill scores.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **InfoNCE and FAD**: For $K=32$, the lower-bound ceiling is $\ln 32 = \mathbf{3.4657\ \mathrm{nats}}$; reaching `5.0 nats` requires at least $K_{\min} = \lceil e^5 \rceil = \mathbf{149}$ (necessary condition). Diagonal FAD equals $(2-1)^2 + (1-2)^2 = \mathbf{2.00}$ (equivalently $5+5-2(2+2)=2$).
2. **Dual-order debiasing and CLI compatibility reading (`23.4`, reference regression suite)**: Averaging forward log-odds $\beta_i-\beta_j+\delta_{\mathrm{pos}}$ with reversed log-odds $\beta_i-\beta_j-\delta_{\mathrm{pos}}$ cancels $\pm\delta_{\mathrm{pos}}$ identically. On the `23.4` reference regression suite, free-field FOA DOA error is $< 10^{-12}\ \mathrm{deg}$, Wigner-D equivariance error is $< 10^{-12}$, and mono-downmix intensity vanishes (`0.0`).

</details>

**Common Pitfall**: Averaging raw win probabilities fails to eliminate position bias under large skill gaps; always map to log-odds space before averaging.

---

<a id="e38-05"></a>

### E38-05 · FOA Non-Phase-Preserving Inversion and Wigner-D Rotational Conservation

- **Type**: T4 Spatial Group Theory | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run 23.5 --trace` (alias `E23-05`) | **Appendix**: [`q-e38-05`](../chapters_en/40_appendix-advanced-math.md#q-e38-05)
- **Prompt**: (1) If channel $X$ lags $W_{\mathrm{FOA}}$ by $120^\circ$, find the reconstructed direction and amplitude attenuation of a front source. (2) Verify output channels and energy conservation when the first-order Wigner-D matrix for a counterclockwise $90^\circ$ rotation about $+z$ acts on `[1,0,0,1]`.

$$\hat{I}_{a,x} = |S|^2\cos(\Delta\phi_x), \qquad \mathbf{D}^{(1)}\!\bigl(\mathbf{R}_z(90^\circ)\bigr) = \mathbf{P}_{\mathrm{ACN}}\mathbf{R}_z(90^\circ)\mathbf{P}_{\mathrm{ACN}}^\top = \begin{bmatrix}0 & 0 & 1 \\ 0 & 1 & 0 \\ -1 & 0 & 0\end{bmatrix} \tag{S38-5}$$

Here, $\Delta\phi_x$ denotes the $X$-channel phase lag, $\mathbf{P}_{\mathrm{ACN}}$ is the `[X,Y,Z] → [Y,Z,X]` permutation matrix, and $\mathbf{D}^{(1)}$ is the first-order spherical-harmonic rotation matrix.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Mirror inversion**: $\hat{I}_{a,x} = |S|^2\cos(120^\circ) = \mathbf{-\frac{1}{2}|S|^2 < 0}$. Active intensity flips sign and halves in magnitude, mirroring a front source ($+x$) directly to the **rear (`-x`)**.
2. **Wigner-D rotation and CLI compatibility reading (`23.5`, reference regression suite)**: AmbiX vector `[W,Y,Z,X] = [1,0,0,1]` has energy `2`. Applying $\operatorname{blkdiag}(1,\mathbf{D}^{(1)})$ maps dipole `[0,0,1]` to `[1,0,0]`, producing **`[1, 1, 0, 0]`** (pointing left along $+y$) with exact energy **`2`**. On the `23.5` reference regression suite at $\rho=0.8$, M/M/1 waits `80 ms` vs. M/D/1 `40 ms`, and CTMC probability conservation error is $< 10^{-12}$.

</details>

**Common Pitfall**: In AmbiX order, the second component is $Y$ and the fourth is $X$, so a $+90^\circ$ yaw gives `[1, 1, 0, 0]` rather than `[1, 0, 1, 0]`.

---

<a id="e38-06"></a>

### E38-06 · Kingman Deterministic Halving and Hessian KKT / SmoothQuant

- **Type**: T4 Queueing and Optimization | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run 23.6 --trace` (alias `E23-06`) | **Appendix**: [`q-e38-06`](../chapters_en/40_appendix-advanced-math.md#q-e38-06)
- **Prompt**: (1) For $\mathbb{E}[S]=20\ \mathrm{ms}, c_a^2=1, \rho_{\mathrm{util}}=0.75$, find the drop in mean wait $W_q$ when $c_s^2$ falls from `1` to `0`. (2) Compute extra bits needed when encoder Hessian sensitivity is `256×` higher. (3) For $M_X=64, M_W=1$, find optimal SmoothQuant scale $s_j^*$ and balanced peak.

$$W_q = \frac{\rho_{\mathrm{util}}}{1-\rho_{\mathrm{util}}}\cdot\frac{c_a^2+c_s^2}{2}\,\mathbb{E}[S], \qquad \Delta B^* = \frac{1}{2}\log_2\!\left(\frac{\rho_a}{\rho_b}\right), \qquad s_j^* = \sqrt{\frac{M_X}{M_W}} \tag{S38-6}$$

Here, $\rho_{\mathrm{util}}$ denotes utilization, $c_a^2$ and $c_s^2$ denote arrival and service squared coefficients of variation, $\rho_a/\rho_b$ is the Hessian sensitivity ratio, and $M_X, M_W$ denote activation and weight peaks.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Deterministic halving**: Utilization factor is `0.75 / 0.25 = 3`. Before optimization ($c_s^2=1$), $W_q = 3 \times 1 \times 20 = \mathbf{60.0\ \mathrm{ms}}$; with deterministic service ($c_s^2=0$), wait halves exactly to **`30.0 ms`** (saving `30.0 ms`, or `50.0%`).
2. **KKT allocation and SmoothQuant**: Sensitivity ratio $256 = 2^8$ gives $\Delta B^* = \frac{1}{2} \times 8 = \mathbf{+4.0\ \mathrm{bit}}$. Optimal migration scale is $s_j^* = \sqrt{64/1} = \mathbf{8.0}$, balancing both activation and weight peaks at **`8.0`**.
3. **CLI compatibility reading (`23.6`, reference regression suite)**: Hessian prediction relative error is `0.161%`, heavy-tailed 4-bit SQNR drops `11.23 dB`, and continuous KKT allocation `[5.8856, 7.8856, 11.8856]` cuts distortion **`20.42×`** below uniform 6-bit quantization.

</details>

**Common Pitfall**: Every `4×` increase in Hessian sensitivity warrants only `1` extra bit because of the `1/2` factor; omitting `1/2` miscomputes `+4 bit` as `+8 bit`.
