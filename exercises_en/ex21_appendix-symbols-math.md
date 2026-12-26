# Workbook: Appendix A: Global Notation, Tensor Axis Bridge, Glossary & Numerical Traps

🌐 [简体中文](../exercises/ex21_appendix-symbols-math.md) ｜ **English**

> Standalone zero-GPU exercises and step-by-step solutions for [Appendix A: Global Notation, Tensor Axis Bridge, Glossary & Numerical Traps](../chapters_en/21_appendix-symbols-math.md) (**15** exercises: `E21-01–E21-15`). In Edition 2.0, exercises are separated from the core text into Volume III.
>
> - **Back to chapter**: [Appendix A: Global Notation, Tensor Axis Bridge, Glossary & Numerical Traps](../chapters_en/21_appendix-symbols-math.md)
> - **Check student stubs**: `.venv/bin/python scripts/omni_lab.py check appendix_a`
> - **List chapter runners**: `.venv/bin/python scripts/omni_lab.py run appendix_a --list`

---

## 21.5 Fifteen Numerical and Engineering-Convention Trap Drills (E21-01–E21-15)

When translating equations into production code, the costliest bugs stem from **FP16 overflow, silence log underflow, scale mismatch, axis scrambling, sign flips, and evaluation drift**. Each drill below contrasts the broken baseline against the canonical fix and is deterministically verified by [`verify_appendix_a.py`](../codes/chapters/appendix_a/verify_appendix_a.py).

![Fig. 83 Error Magnitude Comparison Across 15 Recurring Audio and Omni Numerical/Convention Traps](../figures_en/fig83_appa_numerical_traps_error.png)

**Three-Step Guide to Fig. 83**:

1. **Read the three color tiers in Panel `(a)`**: Rust (`E21-01–05`) covers front-end math, quantization, and tensor layout (`NaN` crash, $10^{12}$ gradient, `68.4%` dead codes, `-2.2 dB`); gold (`E21-06–10`) covers flow matching, RTF, memory units, and `SIM` (`2×` chord overshoot `7.21`, `2500 ms` 10-s backlog); navy (`E21-11–15`) covers CTC, causal conv, RoPE, GQA, and WER (`100 pp` phantom swing).
2. **Trace the queue curves in Panel `(b)`**: In `E21-08`, hop duration is `80 ms`; dividing `100 ms` compute by the `320 ms` window reports a fake `0.31`, while true $\mathrm{RTF}_{\mathrm{hop}}=1.25$ builds $125\times 20=2500\ \mathrm{ms}$ backlog in `10 s`. Dropping step time to `64.8 ms` gives $\mathrm{RTF}_{\mathrm{hop}}=0.81$ and zero backlog (dashed green).
3. **Inspect the top-left inset (`E21-04`)**: Skipping pre-shift on even-level FSQ drops $1/4$ of levels per axis; scaling from `1D` to `6D`, dead-code rate follows $1-(3/4)^D$ and hits `68.4%` by `4D`.

As a **lookup appendix**, the 15 verification cards below (`E21-01`–`E21-15`) serve on-demand porting and benchmark audits. Run `.venv/bin/python scripts/omni_lab.py run appendix_a` (or `run E21-01 --trace` for a single card) to reproduce every value:

| Exercise Tier | IDs | Core Audit Themes & Cross-Chapter Links |
|---|---|---|
| **[T1 Warmup]** | [E21-01](#e21-01), [E21-09](#e21-09), [E21-11](#e21-11), [E21-15](#e21-15) | FP16 overflow, `GiB/GB` & `kbps`, CTC collapse order, WER normalization (links `E04-01` / `E15-01`) |
| **[T2 Derivation]** | [E21-04](#e21-04), [E21-06](#e21-06), [E21-07](#e21-07), [E21-08](#e21-08), [E21-10](#e21-10), [E21-12](#e21-12) | Even FSQ dead codes, OT-CFM sign, CFG conversion, hop RTF (links `E15-09`), `SIM-o/r`, causal conv |
| **[T3 Experiment]** | [E21-02](#e21-02), [E21-03](#e21-03), [E21-05](#e21-05), [E21-14](#e21-14) | Log-Mel silence grad, HTK vs. Slaney, `(B,Q,T)` `reshape` negative SNR, GQA `tile` corruption |
| **[T4 System]** | [E21-13](#e21-13) | Long-context RoPE base mismatch & high-frequency dephasing |

<a name="sec-21-5-1"></a>

### 21.5.1 Front-End Stability, Quantization & Tensor Axis Traps (E21-01–E21-05)

<a id="e21-01"></a>

#### E21-01: `[T1 Warmup]` Half-Precision Softmax Overflow & Log-Sum-Exp Stabilization

**Problem**: Given logits $\mathbf{z} = [2.0, 1.0, 0.0]^\top$, residual shifts produce $\mathbf{z} + 100$ (`float16`) and $\mathbf{z} + 1000$ (`float64`). Since `float16` tops out at $65{,}504$, find the safe exponent ceiling, the naive failure mode, and the stabilized probabilities and max absolute error after max-subtraction.

<details>
<summary>Hint</summary>

- **Key handle**: The `float16` exponent ceiling is $\ln 65504$; Softmax is exactly invariant to constant shifts.
- **Common pitfall**: Switching to `bfloat16` does not eliminate the need for max-shift—two-step `log(softmax)` still underflows on large logits.

</details>

<details>
<summary>Key Step</summary>

The critical exponent limit is $\ln 65504 \approx 11.0899$ for `float16` and $\ln(1.7977\times 10^{308}) \approx 709.78$ for `float64`; naive exponentiation overflows to `inf/inf = NaN` in both cases.

</details>

<details>
<summary>Final Answer</summary>

Subtract $m = \max_j z_j$ and reduce in high precision:

$$
\mathrm{softmax}(\mathbf{z})_i = \frac{e^{z_i - m}}{\sum_j e^{z_j - m}} \approx [0.665241,\; 0.244728,\; 0.090031].
$$

Stabilized evaluation achieves $0.0$ max error in both precisions. Likewise, single-precision two-step $\ln(\mathrm{softmax}(z)_i)$ hits normal underflow at $z_i - m < -87.34$ and rounds to `0` ($-\infty$) at $-103.97$ ($\ln 2^{-150}$), so always use fused $\operatorname{log\_softmax}(z)_i = (z_i - m) - \ln\sum_j e^{z_j - m}$.

```python
# Wrong: direct exp overflows float16 above 11.09 -> NaN
probs_bad = np.exp(z_fp16) / np.sum(np.exp(z_fp16))
# Right: upcast and subtract row max -> shift-invariant, 0.0 error
z64 = z_fp16.astype(np.float64); ex = np.exp(z64 - z64.max(axis=-1, keepdims=True))
probs_ok = ex / ex.sum(axis=-1, keepdims=True)
```

</details>

<a id="e21-02"></a>

#### E21-02: `[T3 Experiment]` Log-Mel Silence Underflow & Gradient Explosion

**Problem**: Given Mel frame energies $\mathbf{E} = [1.0, 0.25, 10^{-4}, 0.0]$ (final frame exact digital silence), compare (a) $\ln E$, (b) $\ln(E + 10^{-12})$, and (c) $\ln\max(E, 10^{-5})$ in silence log value, dynamic range, derivative at $E=0$, and $L_2$ CMVN distortion on the first 3 speech frames.

<details>
<summary>Hint</summary>

- **Key handle**: Contrast the exploding derivative $\frac{\mathrm{d}}{\mathrm{d}E}\ln(E+\varepsilon)=1/(E+\varepsilon)$ at $E=0$ with the zero derivative inside a clamped dead zone.
- **Common pitfall**: Assuming a tinier additive epsilon is cleaner—smaller epsilons distort utterance-level CMVN statistics more severely.

</details>

<details>
<summary>Key Step</summary>

Direct $\ln 0$ yields $-\infty$. The two protection schemes compare as follows:

| Protection Formula | Silence Log Value | Dynamic Range | Derivative at $E=0$ | Training Impact |
|---|---|---|---|---|
| Additive $\ln(E + 10^{-12})$ | $-27.6310\ \mathrm{nats}$ | $27.6310\ \mathrm{nats}$ | $1.0 \times 10^{12}$ | Skews mean/std; explodes backward grad |
| Clamped $\ln\max(E, 10^{-5})$ | $-11.5129\ \mathrm{nats}$ | $11.5129\ \mathrm{nats}$ | $0.0$ | Cuts range by `~2.4×`; zero silence grad |

</details>

<details>
<summary>Final Answer</summary>

Adding $10^{-12}$ shifts the CMVN-normalized speech frames by $0.825242$ ($L_2$ norm). Acoustic front-ends should clamp with `max(E, 1e-5)` for bounded dynamic range and zero silence gradient.

```python
# Wrong: log(0) -> -inf; +1e-12 explodes silence grad to 1e12 and skews CMVN
log_bad = np.log(mel_energy + 1e-12)
# Right: floor clamp bounds range and zeroes gradient in digital silence
log_ok = np.log(np.maximum(mel_energy, 1e-5))
```

</details>

<a id="e21-03"></a>

#### E21-03: `[T3 Experiment]` HTK vs. Slaney Mel Filterbank Mismatch

**Problem**: At $f_s = 16\ \mathrm{kHz}$, $N_{\mathrm{fft}} = 512$, and $B_{\mathrm{mel}} = 80$, compute HTK and area-normalized Slaney Log-Mel spectra on a synthetic voiced frame with three formants ($700 / 1{,}200 / 2{,}500\ \mathrm{Hz}$, $f_0 = 140\ \mathrm{Hz}$). Compare band-10 center frequency, max center-frequency gap, $F_1$ peak bin, and full-spectrum MAE.

<details>
<summary>Hint</summary>

- **Key handle**: By Eq. `(21-1)`, Slaney spaces bands linearly below $1\ \mathrm{kHz}$ and multiplies by $2/(f_r-f_l)$, shifting both peak indices and amplitudes.
- **Common pitfall**: Checking only `n_mels=80` and `n_fft=512` while overlooking `htk=False` and `norm="slaney"` defaults.

</details>

<details>
<summary>Key Step</summary>

Band 10 jumps from $285.65\ \mathrm{Hz}$ (HTK) to $409.63\ \mathrm{Hz}$ (Slaney); the largest center-frequency gap occurs at band 63, reaching $262.15\ \mathrm{Hz}$.

</details>

<details>
<summary>Final Answer</summary>

The $700\ \mathrm{Hz}$ $F_1$ peak shifts from band 21 to band 18, and combined with area normalization, the Log-Mel MAE hits $3.4452\ \mathrm{nats}$. Always pin both Mel scale and area-normalization flags to match upstream checkpoints.

</details>

<a id="e21-04"></a>

#### E21-04: `[T2 Derivation]` ★ Even-Level FSQ Naive Rounding & 68.36% Dead-Code Trap

**Problem**: On $z \in [-6, 6]$ for even-level $L = 4$ (half-width $h = 1.5$) FSQ, compare (a) $\operatorname{round}(1.5\tanh z)$, (b) $\operatorname{round}(2.0\tanh z)$, (c) pre-shift rounding, and (d) Mentzer offset in realized level count, 4D `[4,4,4,4]` dead-code rate, symmetry error, and $z=0$ output.

<details>
<summary>Hint</summary>

- **Key handle**: Because $\tanh(z)\in(-1,1)$, $1.5\tanh(z)$ never reaches $\pm 1.5$, yielding only 3 levels per axis and $(3/4)^D$ reachable states in $D$ dimensions (see Fig. 83(b) inset and Ch 3 §3.2.4).
- **Common pitfall**: Multiplying by $L/2 = 2.0$ instead yields 5 levels and overflows the vocabulary.

</details>

<details>
<summary>Key Step</summary>

Formula (a) emits only $\{-1, 0, +1\}$ (3 levels), shrinking 4D codes from $256$ to $81$ for a dead-code rate of:

$$
R_{\mathrm{dead}} = \left(1 - \frac{3^4}{4^4}\right)\times 100\% = \frac{175}{256}\times 100\% = 68.3594\%.
$$

</details>

<details>
<summary>Final Answer</summary>

Formula (b) overflows with 5 levels. Both Eq. `(21-2)` fixes hit exactly 4 levels: pre-shift rounding yields $0.0$ symmetry mean error on $\{-1.5,-0.5,+0.5,+1.5\}$, while Mentzer offset maps $z=0$ to $0.0$.

```python
# Wrong: rounding (-1.5, +1.5) gives only {-1, 0, +1} -> 68.36% 4D dead codes
q_bad = np.round(1.5 * np.tanh(z))
# Right: shift by h=1.5 to (0, 3) before rounding -> all 4 levels active
q_ok = np.clip(np.round(1.5 * np.tanh(z) + 1.5), 0, 3) - 1.5
```

</details>

<a id="e21-05"></a>

#### E21-05: `[T3 Experiment]` Silent Negative SNR from `reshape` Between `(B, Q, T)` and `(B, T, Q)`

**Problem**: Suppose `EnCodec/Mimi` outputs shape $(B, Q, T) = (2, 8, 8)$ ($Q=8$ RVQ levels decaying as $0.65^q$) while a downstream LM expects $(B, T, Q)$. Compare misusing `reshape` against `swapaxes` in token mismatch rate, reconstructed SNR, and round-trip error.

<details>
<summary>Hint</summary>

- **Key handle**: `reshape` never swaps strides; when $Q=T$, shapes match identically while mixing different timestamps into the same frame's codebook stack.
- **Common pitfall**: Writing unit tests with $Q=T=8$ that assert shapes only; always test $Q\ne T$ and assert element values.

</details>

<details>
<summary>Key Step</summary>

On the $(2, 8, 8)$ square boundary, `reshape` succeeds silently while scrambling `106 / 128` tokens (`82.81%` mismatch), collapsing reconstructed SNR to $-2.23\ \mathrm{dB}$.

</details>

<details>
<summary>Final Answer</summary>

Use `np.swapaxes(codes, 1, 2)` (or `transpose(0, 2, 1)`) to swap codebook and time axes explicitly with $0.0$ round-trip error.

```python
# Wrong: at Q=T=8, reshape passes silently with 82.81% mismatch and -2.23 dB SNR
bad_btq = codes_bqt.reshape(B, T, Q)
# Right: swapaxes explicitly exchanges Q and T with 0.0 round-trip error
ok_btq = np.swapaxes(codes_bqt, 1, 2)
```

</details>

<a name="sec-21-5-2"></a>

### 21.5.2 Flow Matching, CFG, Real-Time Factor, Memory Units & Speaker Benchmarks (E21-06–E21-10)

<a id="e21-06"></a>

#### E21-06: `[T2 Derivation]` Velocity Sign Flip Between OT-CFM $\tau:0\to 1$ and DDPM $s:1\to 0$

**Problem**: Given prior noise $\mathbf{x}_0 = [-1.0, 0.5]^\top$ and target feature $\mathbf{x}_1 = [2.0, -1.5]^\top$ (chord length $\|\mathbf{x}_1 - \mathbf{x}_0\|_2 = \sqrt{13} \approx 3.605551$), run a 4-step forward Euler loop ($\Delta\tau = 0.25$) using Eq. `(21-3)` and compare endpoint errors when passing forward velocity $\mathbf{x}_1 - \mathbf{x}_0$ vs. reverse velocity $\mathbf{x}_0 - \mathbf{x}_1$.

<details>
<summary>Hint</summary>

- **Key handle**: Along a constant-velocity line, forward integration reaches $\mathbf{x}_1$, while flipping the sign walks one full chord backward from $\mathbf{x}_0$ to $2\mathbf{x}_0 - \mathbf{x}_1$.
- **Common pitfall**: Plugging a reverse-time checkpoint into `x = x + dt * v` and tuning step sizes instead of checking the sign.

</details>

<details>
<summary>Key Step</summary>

Forward velocity lands exactly on $[2.0, -1.5]^\top$ (endpoint error $0.0$); reverse velocity overshoots to $2\mathbf{x}_0 - \mathbf{x}_1 = [-4.0, 2.5]^\top$.

</details>

<details>
<summary>Final Answer</summary>

The reversed endpoint misses the target by exactly twice the chord length: $2\sqrt{13} \approx 7.211103$. Always check which endpoint corresponds to $\tau=0$ before porting flow checkpoints.

```python
# Wrong: adding reverse velocity v_rev = x0 - x1 in a +dt loop overshoots by 2x chord
x_bad = x_bad + dt * v_rev
# Right: add (x1 - x0) for forward OT-CFM, or subtract v_rev when porting reverse models
x_ok = x_ok - dt * v_rev
```

</details>

<a id="e21-07"></a>

#### E21-07: `[T2 Derivation]` ★ Over-Guidance from CFG Form A ($w$) vs. Form B ($\alpha = w - 1$)

**Problem**: Let $\mathbf{v}_u = [0.4, -0.2]^\top$, $\mathbf{v}_c = [1.6, 0.8]^\top$, and target $w_{\mathrm{cfg}} = 3.0$. Form A is $\mathbf{v}_u + w(\mathbf{v}_c - \mathbf{v}_u)$; Form B is $\mathbf{v}_c + \alpha(\mathbf{v}_c - \mathbf{v}_u)$. Verify Eq. `(21-4)`, then find the effective weight and $L_2$ error when mistakenly passing `3.0` or passing `1.0` to disable guidance in Form B.

<details>
<summary>Hint</summary>

- **Key handle**: Rewriting $\mathbf{v}_c = \mathbf{v}_u + (\mathbf{v}_c - \mathbf{v}_u)$ shows $w_{\mathrm{eff}} = \alpha + 1$.
- **Common pitfall**: Passing `1.0` to disable CFG in Form B actually applies $2\times$ guidance; pass `0.0` instead.

</details>

<details>
<summary>Key Step</summary>

The difference vector is $\Delta\mathbf{v} = \mathbf{v}_c - \mathbf{v}_u = [1.2, 1.0]^\top$ with norm $\|\Delta\mathbf{v}\|_2 = \sqrt{2.44} \approx 1.562050$.

</details>

<details>
<summary>Final Answer</summary>

- **Canonical conversion**: Passing $\alpha = 2.0$ via Eq. `(21-4)` matches Form A at $[4.0, 2.8]^\top$ (norm $4.882622$) to machine precision.
- **Passing `3.0` directly**: Form B applies $w_{\mathrm{eff}} = 4.0$, inflating output to $[5.2, 3.8]^\top$ (norm $6.440497$) with $L_2$ error $1.562050$.
- **Attempting to disable with `1.0`**: Still applies $2\times$ guidance with the same $1.562050$ error.

```python
# Wrong: passing Form A w=3.0 into Form B silently applies w_eff=4.0
v_bad = v_c + w_target * (v_c - v_u)
# Right: convert via alpha = w - 1 (Eq. 21-4), matching Form A to 8.88e-16
v_ok = v_c + (w_target - 1.0) * (v_c - v_u)
```

</details>

<a id="e21-08"></a>

#### E21-08: `[T2 Derivation]` Dividing Streaming RTF by Window Length Instead of Hop Duration

**Problem**: A streaming module has window length $D_{\mathrm{win}} = 320\ \mathrm{ms}$, hop $D_{\mathrm{hop}} = 80\ \mathrm{ms}$, and step compute time $T_{\mathrm{comp}} = 100\ \mathrm{ms}$ (linking Chapter 15 `E15-09`). Using Eq. `(21-5)`, compare window-normalized vs. hop-normalized $\mathrm{RTF}/\mathrm{RTFx}$ and compute the queue backlog after $10\ \mathrm{s}$.

<details>
<summary>Hint</summary>

- **Key handle**: One new chunk arrives every $80\ \mathrm{ms}$ while compute takes $100\ \mathrm{ms}$, adding $20\ \mathrm{ms}$ of debt across 125 steps in 10 s (see Fig. 83(b)).
- **Common pitfall**: Reading $\mathrm{RTF}_{\mathrm{win}} = 0.3125$ as 3× real time ignores the `240 ms` overlap shared with the prior window.

</details>

<details>
<summary>Key Step</summary>

Dividing by window length reports an illusory $\mathrm{RTF}_{\mathrm{win}} = 100/320 = 0.3125$ ($\mathrm{RTFx}_{\mathrm{win}} = 3.20$).

</details>

<details>
<summary>Final Answer</summary>

By Rule `N7`, normalizing by new hop duration gives true $\mathrm{RTF}_{\mathrm{hop}} = 100/80 = 1.2500 > 1$ ($\mathrm{RTFx}_{\mathrm{hop}} = 0.80$). Over $10\ \mathrm{s}$, dead queue lag reaches:

$$
L_{\mathrm{queue}}(10\ \mathrm{s}) = (1.25 - 1.0) \times 10{,}000 = 2{,}500.0\ \mathrm{ms}.
$$

```python
# Wrong: dividing by 320 ms window reports fake RTF=0.3125 (3.2x real time)
rtf_bad = t_comp_ms / d_win_ms
# Right: dividing by 80 ms hop exposes RTF=1.25 > 1 (2500 ms backlog in 10 s)
rtf_ok = t_comp_ms / d_hop_ms
```

</details>

<a id="e21-09"></a>

#### E21-09: `[T1 Warmup]` Binary `MiB/GiB` vs. Decimal `MB/GB` Memory and Bitrate Errors

**Problem**: (1) Using Eq. `(21-6)`, find the relative gaps between `GiB/GB` and `MiB/MB`; compute the overflow deficit (in `MiB`) when placing a $23.0\ \mathrm{GiB}$ allocation into a decimal $24\ \mathrm{GB}$ pool, and convert $24.5\ \mathrm{GB}$ into `GiB`. (2) Convert `Mimi` `1.1 kbps` into `B/s` and find the inflation factor if misread as `1.1 KiB/s`.

<details>
<summary>Hint</summary>

- **Key handle**: $1\ \mathrm{GiB} = 1024^3 \approx 1.07374\times 10^9\ \mathrm{B}$; lowercase `b` is bits and uppercase `B` is bytes ($1\ \mathrm{B}=8\ \mathrm{b}$).
- **Common pitfall**: Treating `kbps` as `KiB/s` overestimates bandwidth by $8.192\times$.

</details>

<details>
<summary>Key Step</summary>

`GiB` exceeds `GB` by $7.3742\%$ and `MiB` exceeds `MB` by $4.8576\%$. Converting gives $24.5\ \mathrm{GB} \approx 22.8174\ \mathrm{GiB}$, while $23.0\ \mathrm{GiB} \approx 24.6961\ \mathrm{GB}$ overflows a decimal $24\ \mathrm{GB}$ pool by $-663.82\ \mathrm{MiB}$.

</details>

<details>
<summary>Final Answer</summary>

`1.1 kbps` equals $1.1\times 1000 / 8 = 137.50\ \mathrm{B/s}$; misreading it as $1.1\ \mathrm{KiB/s} = 1{,}126.4\ \mathrm{B/s}$ inflates bitrate budgets by $8.192\times$.

</details>

<a id="e21-10"></a>

#### E21-10: `[T2 Derivation]` ★ Speaker Similarity Inflation Between `SIM-o` and `SIM-r`

**Problem**: In a $192$-D speaker embedding space, raw timbre $\mathbf{e}_o$, orthogonal codec coloration $\alpha_{\mathrm{codec}}\mathbf{u}_c$ ($\alpha_{\mathrm{codec}}=0.55$), and orthogonal synthesis error $\beta_{\mathrm{syn}}\mathbf{u}_s$ ($\beta_{\mathrm{syn}}=0.40$) are mutually orthogonal. With reconstructed reference $\mathbf{e}_r \propto \mathbf{e}_o + \alpha_{\mathrm{codec}}\mathbf{u}_c$ and synthesized vector $\mathbf{e}_g \propto \mathbf{e}_o + \alpha_{\mathrm{codec}}\mathbf{u}_c + \beta_{\mathrm{syn}}\mathbf{u}_s$, compute $\mathrm{SIM\text{-}o}$, $\mathrm{SIM\text{-}r}$, and the inflation bias.

<details>
<summary>Hint</summary>

- **Key handle**: Mutual orthogonality reduces norms to Pythagoras and dot products to matching-basis coefficient products.
- **Common pitfall**: Comparing `SIM-r` from one paper against `SIM-o` from another rewards shared codec coloration $\alpha_{\mathrm{codec}}^2$.

</details>

<details>
<summary>Key Step</summary>

Closed-form evaluation gives:

$$
\mathrm{SIM\text{-}o} = \frac{1}{\sqrt{1 + 0.55^2 + 0.40^2}} \approx 0.826898, \qquad
\mathrm{SIM\text{-}r} = \sqrt{1 + 0.55^2}\,\mathrm{SIM\text{-}o} \approx 0.943715.
$$

</details>

<details>
<summary>Final Answer</summary>

Simulation matches the closed form to machine precision. Shared codec coloration inflates similarity by $+0.116817$; cross-model voice cloning comparisons must lock onto raw-audio $\mathrm{SIM\text{-}o}$.

</details>

<a name="sec-21-5-3"></a>

### 21.5.3 CTC Collapse, Causal Convolution, RoPE Base, GQA Broadcast & WER Traps (E21-11–E21-15)

<a id="e21-11"></a>

#### E21-11: `[T1 Warmup]` Reversed CTC Collapse Order Swallowing Double Letters

**Problem**: Given four CTC paths (`_` denotes $\varnothing$): `["a","a","_"]`, `["a","_","a"]`, `["h","e","l","l","_","l","o"]`, and `["b","o","_","o","k"]`, compare canonical collapse (merge repeats first, delete blanks second) against reversed order and count corrupted outputs.

<details>
<summary>Hint</summary>

- **Key handle**: Watch `_` inside `l, l, _, l` and `o, _, o`—merging first lets the blank separate identical consecutive letters.
- **Common pitfall**: Treating $\varnothing$ as ordinary silence and assuming deletion order does not matter.

</details>

<details>
<summary>Key Step</summary>

| Raw Alignment Path | Canonical Order (Merge, then Drop Blank) | Reversed Order (Drop Blank, then Merge) | Match? |
|---|---|---|---|
| `["a","a","_"]` | `"a"` | `"a"` | Yes |
| `["a","_","a"]` | `"aa"` | `"a"` | No (drops double) |
| `["h","e","l","l","_","l","o"]` | `"hello"` | `"helo"` | No (drops `l`) |
| `["b","o","_","o","k"]` | `"book"` | `"bok"` | No (drops `o`) |

</details>

<details>
<summary>Final Answer</summary>

Deleting blanks first causes identical neighbors to touch and merge, corrupting 3 out of 4 utterances. Custom CTC decoders must always deduplicate adjacent symbols before stripping blanks.

```python
# Wrong: drop blanks first -> ["b","o","_","o","k"] collapses to "bok"
no_b = [x for x in path if x != "_"]
bad = "".join(c for i, c in enumerate(no_b) if i == 0 or c != no_b[i - 1])
# Right: merge adjacent repeats first, then remove "_"
dedup = [c for i, c in enumerate(path) if i == 0 or c != path[i - 1]]
ok = "".join(c for c in dedup if c != "_")
```

</details>

<a id="e21-12"></a>

#### E21-12: `[T2 Derivation]` Seven-Sample Future Leakage from Symmetric Same-Padded 1D Convolutions

**Problem**: For three dilated 1D conv layers `(3,1)`, `(3,2)`, `(3,4)`, generate a length-40 standard normal input and three zero-mean std-`0.5` kernels with seed `2026`. Perturb $t_0+1$ by `+5.0` (impulse) or $t_0+1\dots$ end by `+5.0` (step) past $t_0=20$. Using Eq. `(21-9)`, compare leaked positions and peak amplitude for symmetric `same` vs. strict causal left padding on $t \le t_0$.

<details>
<summary>Hint</summary>

- **Key handle**: Each symmetric layer peeks $(k_l-1)d_l/2$ samples into the future, summing linearly across layers.
- **Common pitfall**: Using `padding="same"` in offline training breaks streaming chunk inference when future frames do not exist.

</details>

<details>
<summary>Key Step</summary>

Across three symmetric layers, cumulative future lookahead is $L_{\mathrm{right}} = 1 + 2 + 4 = 7$ samples.

</details>

<details>
<summary>Final Answer</summary>

Symmetric padding corrupts 7 past positions ($t\le t_0$) with peak leakage $1.410685$ (impulse) and $5.450844$ (step). Switching to Eq. `(21-9)` strict causal left padding $P_{\mathrm{left}}^{(l)}=(k_l-1)d_l$ and zero right padding cuts max future leakage to exactly $0.0$.

```python
# Wrong: symmetric padding peeks 7 future samples across three dilated layers
x_bad = np.pad(x, (pad // 2, pad // 2))
# Right: strict causal left padding P_left = (k - 1) * d -> 0.0 future leakage
x_ok = np.pad(x, ((k - 1) * d, 0))
```

</details>

<a id="e21-13"></a>

#### E21-13: `[T4 System]` ★ Long-Context RoPE Base Mismatch & High-Frequency Dephasing

**Problem**: In a $d=64$ head over a $25\ \mathrm{Hz}$ long stream ($m = 4{,}000$), set `q = np.random.default_rng(2026).normal(size=64) / 8` and `k = q.copy()`, rotating adjacent pairs to compute unscaled dot products. (1) Compare $\theta_{\mathrm{base}}=10^6$ vs. $10^4$ at lags `1,024` and `3,000`. (2) Compare matched vs. mismatched bases (query $10^6$, key $10^4$) for zero-lag dot-product difference between positions `100` and `500`.

<details>
<summary>Hint</summary>

- **Key handle**: Angular frequencies $\omega_i = \theta_{\mathrm{base}}^{-2i/d}$ make matched dot products depend only on $m-n$, whereas mismatched bases leave an absolute-position drift term $(\omega_i^{(q)}-\omega_i^{(k)})m$.
- **Common pitfall**: Testing only coordinate pair 0 (where $\omega_0=1$ always) hides base-mismatch bugs.

</details>

<details>
<summary>Key Step</summary>

| Relative Lag | Long-Context Base $\theta_{\mathrm{base}} = 10^6$ | Legacy Default $\theta_{\mathrm{base}} = 10^4$ | Physical Behavior |
|---|---|---|---|
| Lag $1{,}024$ steps | $+0.703245$ | $+0.382638$ | Fast high-frequency dephasing under low base |
| Lag $3{,}000$ steps | $+0.635807$ | $-0.164554$ | Long-range self-similarity flips negative |

</details>

<details>
<summary>Final Answer</summary>

Matched bases give $0.0$ zero-lag drift between positions `100` and `500`. Mismatched bases yield `0.568470` vs. `0.607666` (unrounded absolute drift $0.039195$). Serving engines must read and lock `rope_theta` verbatim from checkpoint configs.

</details>

<a id="e21-14"></a>

#### E21-14: `[T3 Experiment]` ★ GQA KV Head Expansion Corrupting 50% of Heads via `tile`

**Problem**: A GQA layer has $n_h = 8$ query heads and $n_{\mathrm{kv}} = 2$ KV heads (constant values $+1.0$ and $-3.0$). Compare `np.repeat` against misusing `np.tile` in head mapping order, corrupted head indices, query-head-1 output, and max absolute error.

<details>
<summary>Hint</summary>

- **Key handle**: Write out both 8-element index arrays: `repeat([0,1], 4)` groups contiguously while `tile([0,1], 4)` interleaves periodically.
- **Common pitfall**: Both produce identical shapes with zero runtime errors; unit tests must check per-head group alignment.

</details>

<details>
<summary>Key Step</summary>

`repeat` maps `[0,0,0,0,1,1,1,1]` (query head 1 gets `+1.0`); `tile` maps `[0,1,0,1,0,1,0,1]`, corrupting `{1,3,4,6}` (4/8 heads, 50%), flipping head 1 to `-3.0` with max absolute error `4.0`.

</details>

<details>
<summary>Final Answer</summary>

When exporting ONNX or coding custom kernels, always expand KV heads with `repeat` and assert per-head group indices explicitly.

```python
# Wrong: np.tile interleaves [0,1,0,1,0,1,0,1], silently corrupting 50% of heads
kv_bad = np.tile(kv_heads, (1, n_h // n_kv, 1, 1))
# Right: np.repeat duplicates contiguously [0,0,0,0,1,1,1,1]
kv_ok = np.repeat(kv_heads, n_h // n_kv, axis=1)
```

</details>

<a id="e21-15"></a>

#### E21-15: `[T1 Warmup]` Custom Regex vs. General Normalization: 100 pp Phantom WER Swing

**Problem**: Consider the phonetically equivalent English reference `"In 2026, Dr. Lee is going to buy the color kit for $20."` ($N=13$ words) and hypothesis `"in two thousand twenty six uh doctor lee is gonna buy the colour kit for twenty dollars"` (linking `E04-01` and `E15-01`). Compare raw scoring, basic punctuation/case stripping, a 7-rule bespoke regex, and Chapter 15's general `whisper_style_normalize` to show how protocol changes fabricate up to `100 pp` WER swings.

<details>
<summary>Hint</summary>

- **Key handle**: Tally casing, digits `2026`, title `Dr.`, contraction `gonna`, filler `uh`, spelling `colour`, and currency `$20`.
- **Common pitfall**: Combining WER numbers from different papers without pinning the exact text-normalizer version.

</details>

<details>
<summary>Key Step</summary>

| Text Normalization Pipeline | Sub / Del / Ins ($N$) | Measured WER | Error Driver |
|---|---|---|---|
| Raw word-by-word comparison | $S=9,\ D=0,\ I=4$ ($N=13$) | $100.00\%$ | Case, punctuation, digits, currency, titles, and UK/US spelling all fail |
| Lowercase & strip punctuation | $S=5,\ D=1,\ I=5$ ($N=13$) | $84.62\%$ | Still penalizes `2026`, `Dr.`, `$20`, `colour`, `gonna`, and `uh` |
| 7 bespoke regexes (counterexample only) | $S=0,\ D=0,\ I=0$ ($N=13$) | $0.00\%$ | Hardcodes dropping `uh` and expanding `gonna`/`Dr.`; invalid across corpora |
| Ch 15 general `whisper_style_normalize` | $S=2,\ D=1,\ I=1$ ($N=14$) | $28.57\%$ | Normalizes year, currency (`$20` becomes two words, $N=14$), and spelling; keeps `uh/gonna/Dr.` |

</details>

<details>
<summary>Final Answer</summary>

Relative to raw `100.00%`, bespoke regexes fabricate a `100.00 pp` phantom swing, and even general normalization shifts WER by `71.43 pp` (to `28.57%`). Cross-model WER tables must pin and disclose one shared normalizer without per-sentence hacks.

</details>

The summary ledger below collects all 15 deterministic trap verifications:

| Exercise ID | Trap Category | Broken Baseline Result | Canonical Fix Result | Related Chapters |
|---|---|---|---|---|
| `E21-01` | Softmax overflow | `fp16/fp64` both `NaN` (caps `11.09/709.78`) | Error `0.0`, `[0.6652, 0.2447, 0.0900]` | Ch 0 §0.1 |
| `E21-02` | Log-Mel silence underflow | `log(0)=-inf`; `+1e-12` grad `1e12` | `max(E,1e-5)` floor `-11.51`, grad `0.0` | Ch 0 §0.2, Ch 2 |
| `E21-03` | HTK vs. Slaney | Max center gap `262.15 Hz`, MAE `3.45 nats` | Lock scale & area norm; peaks align | Ch 0 §0.2, Ch 2 |
| `E21-04` | Even FSQ rounding | Only 3 levels (`68.36%` 4D dead) or 5 overflow | Pre-shift / Mentzer exact 4 levels, err `0.0` | Ch 3 §3.2 |
| `E21-05` | `(B,Q,T)` `reshape` | Silent mismatch `82.81%`, SNR `-2.23 dB` | `swapaxes(1, 2)` lossless round-trip (`0.0`) | Ch 3, Ch 6 |
| `E21-06` | OT-CFM sign flip | Overshoots by `7.2111` ($2\times$ chord) | Align $\tau:0\to 1$ direction, err `0.0` | Ch 5, Ch 8 |
| `E21-07` | CFG $w$ vs. $w-1$ | Implicitly applies $w=4$, err `1.5621` | Convert $\alpha=w-1$, exact match | Ch 5, Ch 8 |
| `E21-08` | Window vs. hop RTF | Illusory `0.3125` (`3.2×` real time) | True `1.2500`, `2500 ms` 10-s backlog | Ch 1, 14, 15 |
| `E21-09` | `GiB` vs. `GB` / `kbps` | `23 GiB` in `24 GB` overflows `-663.82 MiB`; `8.192×` | Binary for VRAM, decimal for bitrate | Ch 3, Ch 14 |
| `E21-10` | `SIM-o` vs. `SIM-r` | `SIM-r = 0.9437` inflated by `+0.1168` | Lock raw-audio reference `SIM-o = 0.8269` | Ch 3, 5, 15 |
| `E21-11` | CTC collapse order | Drops double letters (`"book"→"bok"`, `3/4` fail) | Merge repeats then drop blanks (`4/4` pass) | Ch 4 §4.1 |
| `E21-12` | Causal vs. same conv | Symmetric leaks 7 future steps, peak `1.4107` | Strict left pad, `0.0` future leakage | Ch 0 §0.2, Ch 2–3 |
| `E21-13` | RoPE base mismatch | Lag 3000 flips `-0.1646`; loses shift inv. | Lock $\theta_{\mathrm{base}}=10^6$, drift `0.0` | Ch 0 §0.2, Ch 6, 14 |
| `E21-14` | GQA `tile` vs. `repeat` | Corrupts 4/8 query heads, err `4.0` | `np.repeat` exact contiguous groups | Ch 0 §0.2, Ch 6, 14 |
| `E21-15` | WER normalization | Raw `100.0%` vs. basic `84.62%` | General `28.57%`; bespoke 7-rule `0.0%` | Ch 4, Ch 15 |

<a name="sec-21-5-4"></a>

### 21.5.4 Four Audio Evaluation Red Lines & Eight-Element Reporting Card

Every quantitative claim across papers and launch reviews must satisfy the book's **Four Audio Evaluation Red Lines** and **Eight-Element Reporting Checklist** (full rubric in [Chapter 15](../chapters_en/15_evaluation-benchmarks-selection.md)):

| Audit Item | Mandatory Acceptance Standard | Typical Disqualifying Counterexample |
|---|---|---|
| **Red Line 1: Panel Boundary** | Compare subjective scores only within one blind panel, CMOS, MUSHRA, or Bradley–Terry CI | Subtracting absolute MOS scores from different papers and listener panels |
| **Red Line 2: Proxy Boundary** | Treat UTMOS, FAD, and Whisper/LLM judges as trend proxies, never human blind-test substitutes | Claiming human parity from UTMOS gains or mixed `SIM-r` cloning scores |
| **Red Line 3: Streaming Real-Time** | Report lookahead frames, GPU SKU, concurrency, and hop-normalized $\mathrm{RTF}_{\mathrm{hop}}$ explicitly | Calling a $320\ \mathrm{ms}$-lookahead window-normalized $\mathrm{RTF}_{\mathrm{win}}$ strictly causal real time |
| **Red Line 4: Artifact Probes** | Audit emotion, lexical tones, and high-frequency fricatives after denoising, quantization, or low-bitrate coding | Shipping quantized audio models on clean WER or translation chrF alone while emotion collapses |
| **Eight-Element Completeness** | Disclose dataset split, acoustics, causality/lookahead, metric direction, matched baseline, aggregation, compute/latency, and primary source | Reporting a bare score while omitting normalizer version, sample rate, or confidence intervals |

Run either zero-GPU command from the repository root to verify all 15 trap assertions in under 0.1 s:

```bash
.venv/bin/python scripts/omni_lab.py run appendix_a
.venv/bin/python -m codes.chapters.appendix_a.verify_appendix_a --json
```
