# Volume 7 Standalone Solutions · Chapter 35 · Modern Acoustic Generation

🌐 [简体中文](../exercises/ex35_elective-modern-acoustic-generation.md) ｜ **English**

> This workbook provides standalone solutions for [Chapter 35: Modern Acoustic Generation](../chapters_en/35_elective-modern-acoustic-generation.md#q-e35-01), covering all **12** exercises (`E35-01`–`E35-12`). Every derivation matches the fresh numerical parameters in `q-e35-01`–`q-e35-12` and pairs with the `E05` / `E17` / `V3-E35` CLI benchmark kernels registered in `schema/exercise_registry_v3.json`.
>
> - **Back to Chapter**: [Chapter 35 Main Text](../chapters_en/35_elective-modern-acoustic-generation.md) | **CLI Entry**: `python3 scripts/omni_lab.py run <cli_spec_id> --trace`

## Exercise Index and CLI Reproducibility Map

> **CLI Compatibility Mapping Note**: In the table below, the `E05-*` and `E17-*` identifiers bound to `E35-01`–`E35-10` are legacy compatibility `cli_spec_id` values. Their CLI readings come from the reference regression suites registered in `schema/exercise_registry_v3.json` for backward compatibility, while each hand derivation matches `q-e35-01`–`q-e35-10` one-to-one. Exercises `E35-11` and `E35-12` execute the new `V3-E35-11` and `V3-E35-12` kernels directly.

| Exercise | Tier / Type | CLI ID | Chapter Anchor and Verification Core |
|---|---|---|---|
| [`E35-01`](#e35-01) | T2 · Hand Calculation | `E05-01` | [`q-e35-01`](../chapters_en/35_elective-modern-acoustic-generation.md#q-e35-01) Frame-rate prefix ledger and entropy / RAS |
| [`E35-02`](#e35-02) | T1 · Hand Calculation | `E05-04` | [`q-e35-02`](../chapters_en/35_elective-modern-acoustic-generation.md#q-e35-02) Step Shannon entropy, RAS, and TTFA |
| [`E35-03`](#e35-03) | T2 · Accounting | `E05-05` | [`q-e35-03`](../chapters_en/35_elective-modern-acoustic-generation.md#q-e35-03) Bidirectional startup TTFA and masked OT-CFM |
| [`E35-04`](#e35-04) | T3 · Derivation | `E05-07` | [`q-e35-04`](../chapters_en/35_elective-modern-acoustic-generation.md#q-e35-04) Bimodal `±6` velocity field and Sway density |
| [`E35-05`](#e35-05) | T3 · Order Check | `E05-08` | [`q-e35-05`](../chapters_en/35_elective-modern-acoustic-generation.md#q-e35-05) Equal-NFE Euler vs. Heun and CFG sweep |
| [`E35-06`](#e35-06) | T2 · Analysis | `E05-09` | [`q-e35-06`](../chapters_en/35_elective-modern-acoustic-generation.md#q-e35-06) Sway reversal interval and cosine unmasking |
| [`E35-07`](#e35-07) | T3 · Proof | `E17-03` | [`q-e35-07`](../chapters_en/35_elective-modern-acoustic-generation.md#q-e35-07) Dual-CFG cancellation law and latent drift |
| [`E35-08`](#e35-08) | T1 · Accounting | `E17-04` | [`q-e35-08`](../chapters_en/35_elective-modern-acoustic-generation.md#q-e35-08) Checkerboard divisibility, iSTFT, and stride chain |
| [`E35-09`](#e35-09) | T1 · Limit | `E17-07` | [`q-e35-09`](../chapters_en/35_elective-modern-acoustic-generation.md#q-e35-09) Few-step distillation, SDE singularity, and AudioVAE |
| [`E35-10`](#e35-10) | T2 · Bounding | `E17-08` | [`q-e35-10`](../chapters_en/35_elective-modern-acoustic-generation.md#q-e35-10) Noise stability corridor and mask schedule |
| [`E35-11`](#e35-11) | T3 · Experiment | `V3-E35-11` | [`q-e35-11`](../chapters_en/35_elective-modern-acoustic-generation.md#q-e35-11) Cosine weighting, BD3-LM, and `G39` check |
| [`E35-12`](#e35-12) | T3 · Experiment | `V3-E35-12` | [`q-e35-12`](../chapters_en/35_elective-modern-acoustic-generation.md#q-e35-12) VRPO Jensen bound and `G39` monotonicity / CFG |

---

> **CLI Compatibility Note (`E35-01`–`E35-10`)**: The CLI compatibility readings for the 10 exercises below come from the reference regression suites bound in `schema/exercise_registry_v3.json` for backward compatibility, while each worked derivation aligns one-to-one with `q-e35-01`–`q-e35-10` in the main text.

<a id="e35-01"></a>

### E35-01 · Zero-Shot Continuation Frame Rate and Global Prefix Ledger

- **Type**: T2 Hand Calculation | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E05-01 --trace` | **Chapter**: [`q-e35-01`](../chapters_en/35_elective-modern-acoustic-generation.md#q-e35-01)
- **Prompt**: Suppose reference text has `12` words, target text has `28` words, reference audio lasts `6 s`, and target audio lasts `5 s`. Compute total sequence length for `50 Hz` concatenation, `12.5 Hz` concatenation, and a `24`-step global speaker prefix, plus each option's quadratic-attention savings relative to `50 Hz`.

$$L_{\mathrm{cat}}(f_r) = L_{\mathrm{txt}}^{(p)} + L_{\mathrm{txt}}^{(y)} + (D_p + D_y)f_r, \qquad R_{\mathrm{save}} = 1 - (L_{\mathrm{new}}/L_{50})^2 \tag{S35-1}$$

Here, $L_{\mathrm{txt}}^{(p)}$ and $L_{\mathrm{txt}}^{(y)}$ denote reference and target word counts, $D_p$ and $D_y$ denote reference and target durations, $f_r$ is the acoustic frame rate, and $R_{\mathrm{save}}$ is the quadratic-attention savings ratio.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **`50 Hz` concatenation**: $12 + 28 + 11 \times 50 = \mathbf{590}$ steps (the reference prompt occupies `312` steps, or `52.88%`).
2. **`12.5 Hz` concatenation**: $40 + 11 \times 12.5 = \mathbf{177.5}$ steps (`178` rounded), yielding quadratic-attention savings of $1 - (177.5/590)^2 = \mathbf{90.95\%}$.
3. **`24`-step global speaker prefix**: Dropping both reference text and reference audio while pairing with `12.5 Hz` target audio gives $24 + 28 + 62.5 = \mathbf{114.5}$ steps, saving **`96.23%`** (keeping `50 Hz` target audio yields `302` steps, saving `73.80%`).
4. **CLI compatibility reading (`E05-01`, reference regression suite)**: For $V=16$, healthy step entropy is `1.3512 nats`, skip-word spike entropy is `2.7339 nats` (step `[4]`), and loop entropy drops to `0.2763 nats` (steps `[8..11]`); hard masking drives repeated-token probability from `0.7305` to `0.0`.

</details>

**Common Pitfall**: A global speaker prefix replaces both the reference audio and the reference transcript, and quadratic-attention savings depend on the squared length ratio rather than the linear ratio.

---

<a id="e35-02"></a>

### E35-02 · Step Shannon Entropy and RAS Joint Check

- **Type**: T1 Hand Calculation | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E05-04 --trace` | **Chapter**: [`q-e35-02`](../chapters_en/35_elective-modern-acoustic-generation.md#q-e35-02)
- **Prompt**: Let $V = 32$. If the top token holds `92%` probability and the remaining 31 share `8%` uniformly, compute $H_t$ and $\tilde{H}_t$. Given $z_1=6.2$, $z_2=4.4$, token `1` appearing `3` times in the window, $\lambda_{\mathrm{rep}}=1.5$, and $T_{\mathrm{temp}}=0.8$, compute $\tilde{p}_{t,2}/\tilde{p}_{t,1}$.

$$H_t = -p_{\max}\ln p_{\max} - (1-p_{\max})\ln\frac{1-p_{\max}}{V-1}, \qquad \frac{\tilde{p}_{t,2}}{\tilde{p}_{t,1}} = \exp\!\left(\frac{\tilde{z}_{t,2}-\tilde{z}_{t,1}}{T_{\mathrm{temp}}}\right) \tag{S35-2}$$

Here, $p_{\max}$ denotes the peak token probability, $V$ is the vocabulary size, $\tilde{z}_{t,1}$ and $\tilde{z}_{t,2}$ denote post-penalty logits, and $T_{\mathrm{temp}}$ is the sampling temperature.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Shannon entropy**: $H_t = -0.92\ln 0.92 - 0.08\ln(0.08/31) = \mathbf{0.5535\ \mathrm{nats}}$. Since $\ln 32 = 3.4657\ \mathrm{nats}$, normalized entropy is $\tilde{H}_t = \mathbf{0.1597}$ (`15.97%`), inside the low-entropy repetition-warning band.
2. **RAS soft penalty**: Penalizing token `1` yields $\tilde{z}_{t,1} = 6.2 - 1.5 \times 3 = \mathbf{1.7}$. The logit gap is $4.4 - 1.7 = 2.7$; dividing by $T_{\mathrm{temp}} = 0.8$ gives exponent `3.375`, so $\tilde{p}_{t,2}/\tilde{p}_{t,1} = e^{3.375} = \mathbf{29.224}$.
3. **CLI compatibility reading (`E05-04`, reference regression suite)**: Pedagogical TTFA values for `Qwen3-TTS-12Hz`, `FireRedTTS-2`, and `CosyVoice 2` are `97.0 / 140.0 / 150.0 ms`, reaching `10.93×` faster startup than offline NAR (`1,060.0 ms`).

</details>

**Common Pitfall**: RAS must subtract the repetition penalty before dividing by temperature $T_{\mathrm{temp}}$; reversing the order mis-scales the effective penalty by $1/T_{\mathrm{temp}}$.

---

<a id="e35-03"></a>

### E35-03 · Bidirectional Interleaved Startup vs. Punctuation-Chunked TTFA

- **Type**: T2 Accounting | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E05-05 --trace` | **Chapter**: [`q-e35-03`](../chapters_en/35_elective-modern-acoustic-generation.md#q-e35-03)
- **Prompt**: A `20 Hz` TTS engine takes `12 ms` per LM frame, uses `3` first-chunk frames plus `1` lookahead frame, `35 ms` decoding, and `10 ms` crossfade, driven by an upstream LLM at `30 tok/s`. Compare `TTFA` and steady-state $\mathrm{RTF}_{\mathrm{steady}}$ between `3`-token bidirectional streaming and `12`-token punctuation chunking.

$$\mathrm{TTFA} = 1000\,\frac{N_{\mathrm{txt}}^{\mathrm{wait}}}{R_{\mathrm{txt}}} + (N_{\mathrm{chunk}}+N_{\mathrm{la}})\,t_{\mathrm{LM}} + t_{\mathrm{dec}} + t_{\mathrm{ola}}, \qquad \mathrm{RTF}_{\mathrm{steady}} = \frac{f_r(t_{\mathrm{LM}} + t_{\mathrm{dec}}/N_{\mathrm{chunk}})}{1000} \tag{S35-3}$$

Here, $N_{\mathrm{txt}}^{\mathrm{wait}}$ denotes buffered startup tokens, $R_{\mathrm{txt}}$ is the upstream text rate, $N_{\mathrm{chunk}}$ and $N_{\mathrm{la}}$ denote chunk and lookahead frame counts, and $t_{\mathrm{LM}}, t_{\mathrm{dec}}, t_{\mathrm{ola}}$ denote stage latencies.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **TTFA comparison**: First-chunk LM time is $(3+1) \times 12 = 48\ \mathrm{ms}$, and decoding plus crossfade adds `45 ms`. Waiting `3` tokens takes `100 ms`, giving $\mathrm{TTFA}_{\mathrm{bi}} = \mathbf{193.0\ \mathrm{ms}}$; waiting `12` tokens for punctuation takes `400 ms`, giving $\mathrm{TTFA}_{\mathrm{punc}} = \mathbf{493.0\ \mathrm{ms}}$. Bidirectional streaming saves **`300.0 ms`** directly.
2. **Steady-state real-time factor**: Each `3`-frame chunk yields `150 ms` of new playable audio while consuming $3 \times 12 + 35 = 71\ \mathrm{ms}$ of compute, so $\mathrm{RTF}_{\mathrm{steady}} = 71/150 = \mathbf{0.4733} < 1$.
3. **CLI compatibility reading (`E05-05`, reference regression suite)**: Masked OT-CFM frame-2 interpolation is `[0.80001, 0.09997]`, loss is `0.024993`, prompt-frame perturbation delta is `0.0`, and finite-difference gradient error is `3.24e-12`.

</details>

**Common Pitfall**: Steady-state $\mathrm{RTF}_{\mathrm{steady}}$ must normalize by the newly playable audio duration per chunk rather than mixing one-time lookahead frames into the steady-state denominator.

---

<a id="e35-04"></a>

### E35-04 · 1D Bimodal `±6` Closed-Form Velocity Verification

- **Type**: T3 Derivation | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E05-07 --trace` | **Chapter**: [`q-e35-04`](../chapters_en/35_elective-modern-acoustic-generation.md#q-e35-04)
- **Prompt**: In Eq. `(35-7)`, set $\mu=6.0$, $\sigma_0=1.0$, and $\sigma_1=0$. Prove that $u_\tau(0)=0$, compute $m_{\mathrm{post}}$ and $u_{0.4}(0.5)$ at $(\tau=0.4, x=0.5)$, and explain why early integration nodes should be clustered tightly.

$$m_{\mathrm{post}}(x,\tau) = \mu\tanh\!\left(\frac{\tau\mu x}{(1-\tau)^2\sigma_0^2}\right), \qquad u_\tau(x) = \frac{m_{\mathrm{post}}(x,\tau) - x}{1 - \tau} \tag{S35-4}$$

Here, $m_{\mathrm{post}}$ denotes the posterior endpoint expectation given intermediate state $x$, $u_\tau(x)$ is the marginal velocity field, $\mu$ is the bimodal half-spacing, and $\sigma_0$ is the prior standard deviation.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Zero velocity at the origin**: At $x=0$, $\tanh(0)=0$ implies $m_{\mathrm{post}}(0,\tau)=0$ and hence $u_\tau(0) \equiv \mathbf{0}$; equal and opposite pulls from the two modes cancel exactly along the watershed.
2. **Numerical evaluation**: At $\tau=0.4$ and $x=0.5$, $\sigma_\tau^2 = 0.36$ and the argument is $0.4 \times 6 \times 0.5 / 0.36 = 10/3$. Thus $m_{\mathrm{post}} = 6\tanh(10/3) = \mathbf{5.9847}$ and $u_{0.4}(0.5) = (5.9847 - 0.5)/0.6 = \mathbf{9.1412}$. Because $\tanh$ exhibits sharp curvature in the early bifurcation zone, clustering early integration steps suppresses truncation error.
3. **CLI compatibility reading (`E05-07`, reference regression suite)**: An 8-step Sway schedule ($s=-1.0$) shrinks the first step from `0.125` to `0.01921`, doubles early-node share from `28.57%` to `57.14%`, and lowers integration error from `0.36503` to `0.33934` (a `7.04%` drop).

</details>

**Common Pitfall**: Straight conditional OT paths do not imply a constant marginal velocity field; trajectories bend sharply near early mode bifurcations.

---

<a id="e35-05"></a>

### E35-05 · Equal-NFE Euler vs. Heun on a Cubic Trajectory

- **Type**: T3 Order Check | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E05-08 --trace` | **Chapter**: [`q-e35-05`](../chapters_en/35_elective-modern-acoustic-generation.md#q-e35-05)
- **Prompt**: For $x'(\tau)=3\tau^2$ with $x(0)=0$ (exact endpoint `1.0`), compute by hand the endpoint and absolute error for `2` Euler steps versus `1` Heun step (both `2 NFE`), and connect the second-order advantage to `G39`.

$$x_{k+1}^{\mathrm{Eu}} = x_k + h\,f(\tau_k), \qquad x_{k+1}^{\mathrm{Heun}} = x_k + \frac{h}{2}\bigl(f(\tau_k) + f(\tau_k + h)\bigr) \tag{S35-5}$$

Here, $h$ denotes the step size, $f(\tau)=3\tau^2$ denotes the right-hand velocity function, and $x_k$ is the state at step $k$.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **`2` Euler steps ($h=0.5$)**: $x_1 = 0 + 0.5 \times 0 = 0$ and $x_2 = 0 + 0.5 \times 0.75 = \mathbf{0.375}$, giving an absolute error of **`0.625`**.
2. **`1` Heun step ($h=1.0$)**: $k_1 = f(0) = 0$ and $k_2 = f(1) = 3$, giving $x_1^{\mathrm{Heun}} = \frac{1}{2}(0+3) = \mathbf{1.500}$ and an absolute error of **`0.500 < 0.625`**. Heun attains $O(h^2)$ accuracy, integrates $x'=2\tau$ with exact zero error, and outperforms Euler across every NFE budget in `G39`.
3. **CLI compatibility reading (`E05-08`, reference regression suite)**: The CFG sweep reaches minimum error `0.0179` at $w_{\mathrm{cfg}}=2$ and rebounds to `0.4990` at $w_{\mathrm{cfg}}=8$ (`47.06%` clipping); the multi-condition benchmark outputs `[2.7, -2.2]`.

</details>

**Common Pitfall**: Solver comparisons must align equal **NFE** (number of network evaluations) rather than step counts, because Heun uses two evaluations per step.

---

<a id="e35-06"></a>

### E35-06 · Sway Grid Spacing and Out-of-Bounds Reversal Diagnosis

- **Type**: T2 Analysis | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E05-09 --trace` | **Chapter**: [`q-e35-06`](../chapters_en/35_elective-modern-acoustic-generation.md#q-e35-06)
- **Prompt**: For $N=4$, evaluate Eq. `(35-9)` at $u \in \{0, 0.25, 0.5, 0.75, 1\}$ for $s \in \{0, -0.8, 2.0\}$, compute all step sizes, and locate the illegal time-reversal interval for $s=2.0$.

$$f_{\mathrm{sway}}(u; s) = u + s\left(\cos\!\left(\frac{\pi}{2}u\right) - 1 + u\right), \qquad -1 \le s \le \frac{2}{\pi - 2} \approx 1.7519 \tag{S35-6}$$

Here, $u \in [0,1]$ denotes the uniform grid parameter, $s$ is the skew coefficient, and $f_{\mathrm{sway}}$ is the mapped integration timestamp.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

| $s$ | Mapped Timestamps $[t_0 \dots t_4]$ | Step Sizes $[\Delta t_1 \dots \Delta t_4]$ | Verdict |
|---:|---|---|---|
| `0.0` | `[0.000, 0.250, 0.500, 0.750, 1.000]` | `[0.250, 0.250, 0.250, 0.250]` | Valid uniform |
| `-0.8` | `[0.000, 0.111, 0.334, 0.644, 1.000]` | `[0.111, 0.223, 0.310, 0.356]` | Valid front-dense |
| `2.0` | `[0.000, 0.598, 0.914, 1.015, 1.000]` | `[0.598, 0.316, 0.101, -0.015]` | Terminal reversal |

1. **Reversal interval**: Because $s=2.0 > 1.7519$, the map overshoots to `1.0154` at $u=0.75$ and produces a negative step **`-0.0154`** over $u \in [0.75, 1.00]$.
2. **CLI compatibility reading (`E05-09`, reference regression suite)**: An 8-round cosine unmasking schedule yields mask counts `[100, 98, 92, 83, 71, 56, 38, 20, 0]`, revealing only `8` tokens in the first two rounds versus `38` in the final two.

</details>

**Common Pitfall**: Checking endpoints $f(0)=0$ and $f(1)=1$ alone misses time reversal; non-negative derivative across the entire interval ($s \in [-1, 1.7519]$) must be verified.

---

<a id="e35-07"></a>

### E35-07 · Dual-CFG Telescoping Cancellation Check

- **Type**: T3 Proof | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E17-03 --trace` | **Chapter**: [`q-e35-07`](../chapters_en/35_elective-modern-acoustic-generation.md#q-e35-07)
- **Prompt**: Given $\mathbf{v}(\varnothing,\varnothing)=[-0.5, 0.5]^\top$, $\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\varnothing)=[1.5, 1.5]^\top$, and $\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\mathbf{c}_{\mathrm{spk}})=[2.5, 4.0]^\top$, compute the guided velocity at $(2.0, 1.5)$ and prove that subtracting the unconditional velocity in the second term double-counts text guidance.

$$\tilde{\mathbf{v}}_{\mathrm{dual}} = \mathbf{v}(\varnothing,\varnothing) + w_{\mathrm{txt}}\bigl(\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\varnothing)-\mathbf{v}(\varnothing,\varnothing)\bigr) + w_{\mathrm{spk}}\bigl(\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\mathbf{c}_{\mathrm{spk}})-\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\varnothing)\bigr) \tag{S35-7}$$

Here, $w_{\mathrm{txt}}$ and $w_{\mathrm{spk}}$ denote independent text and speaker guidance weights, and $\tilde{\mathbf{v}}_{\mathrm{dual}}$ denotes the chained decoupled velocity.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Correct synthesis**: The text shift is $[2.0, 1.0]^\top$ and the speaker shift is $[1.0, 2.5]^\top$, yielding $\tilde{\mathbf{v}}_{\mathrm{dual}} = [-0.5, 0.5]^\top + 2[2, 1]^\top + 1.5[1, 2.5]^\top = \mathbf{[5.00, 6.25]^\top}$.
2. **Double-counting proof**: Subtracting $\mathbf{v}(\varnothing,\varnothing)$ in the second term adds an extra $w_{\mathrm{spk}}(\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\varnothing)-\mathbf{v}(\varnothing,\varnothing)) = [3.00, 1.50]^\top$, effectively inflating text weight to $w_{\mathrm{txt}}+w_{\mathrm{spk}}=3.5$ and driving the erroneous velocity to `[8.00, 7.75]`.
3. **CLI compatibility reading (`E17-03`, reference regression suite)**: Without $\sigma$-VAE, closed-loop gain `1.04` causes terminal RMS to diverge to `12.6183`; optimal noise injection drops gain to `0.8353` and stabilizes RMS at `0.0944`.

</details>

**Common Pitfall**: The speaker term in Dual-CFG must subtract the intermediate velocity $\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\varnothing)$ to preserve equal-weight telescoping cancellation.

---

<a id="e35-08"></a>

### E35-08 · Checkerboard Divisibility Rule and iSTFT Tail Buffer

- **Type**: T1 Accounting | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E17-04 --trace` | **Chapter**: [`q-e35-08`](../chapters_en/35_elective-modern-acoustic-generation.md#q-e35-08)
- **Prompt**: For $S=3$, compute overlap multiplicity $m[n]$ over `n=6..11` for $K=7$ versus $K=6$ and the artifact fundamental frequency at `24 kHz`; then compute the streaming iSTFT tail buffer in samples and milliseconds for $N_{\mathrm{fft}}=2{,}048$ and $H=512$.

$$m[n] = \sum_t \mathbb{I}(tS \le n < tS + K), \qquad f_{\mathrm{art}} = \frac{f_s}{S}, \qquad L_{\mathrm{tail}} = N_{\mathrm{fft}} - H \tag{S35-8}$$

Here, $S$ and $K$ denote stride and kernel width, $f_s$ is the sample rate, $f_{\mathrm{art}}$ is the artifact fundamental frequency, and $L_{\mathrm{tail}}$ is the streaming tail buffer length in samples.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Overlap multiplicity**: For $K=7$ ($3 \nmid 7$), $m[6..11] = \mathbf{[3, 2, 2, 3, 2, 2]}$, injecting a checkerboard hum at $f_{\mathrm{art}} = 24{,}000/3 = \mathbf{8{,}000\ \mathrm{Hz}}$ under `24 kHz` sampling. For $K=6$ ($3 \mid 6$), $m[6..11]$ stays constant at **`[2, 2, 2, 2, 2, 2]`**, removing the artifact.
2. **Tail buffer**: $L_{\mathrm{tail}} = 2{,}048 - 512 = \mathbf{1{,}536}$ samples, which equals **`64.0 ms`** at `24 kHz`.
3. **CLI compatibility reading (`E17-04`, reference regression suite)**: `VibeVoice` uses total stride `3,200×` and frame rate `7.5 Hz`, giving **`116.51 min`** of `64k`-context endurance (`40,500` frames for `90 min`).

</details>

**Common Pitfall**: A streaming iSTFT must carry a cross-chunk tail buffer of length $N_{\mathrm{fft}} - H$, not the hop size $H$; truncating the tail triggers chunk-boundary clicks.

---

<a id="e35-09"></a>

### E35-09 · Few-Step Distillation Trade-Offs and FlowTTS-GRPO Singular Limits

- **Type**: T1 Limit | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E17-07 --trace` | **Chapter**: [`q-e35-09`](../chapters_en/35_elective-modern-acoustic-generation.md#q-e35-09)
- **Prompt**: Contrast `IntMeanFlow` and `Kyutai LSD` on JVP memory overhead and teacher dependence; verify the $\tau_{\mathrm{rev}}\to 0^+$ drift limit of Eq. `(35-13)` under $\sigma_{\tau_{\mathrm{rev}}}=a\sqrt{\tau_{\mathrm{rev}}/(1-\tau_{\mathrm{rev}})}$ and explain why the final step still requires truncation.

$$\lim_{\tau_{\mathrm{rev}} \to 0^+} \frac{\sigma_{\tau_{\mathrm{rev}}}^2}{2\tau_{\mathrm{rev}}} = \lim_{\tau_{\mathrm{rev}} \to 0^+} \frac{a^2\tau_{\mathrm{rev}}}{2\tau_{\mathrm{rev}}(1-\tau_{\mathrm{rev}})} = \frac{a^2}{2} < \infty \tag{S35-9}$$

Here, $\sigma_{\tau_{\mathrm{rev}}}$ denotes the diffusion scale, $a > 0$ is the exploration coefficient, and $\tau_{\mathrm{rev}} \in (0, 1)$ is the reverse denoising time.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Few-step distillation contrast**: `IntMeanFlow` replaces explicit Jacobian-vector products (JVPs) with interval-averaged velocities and trains from scratch without a teacher. `Kyutai LSD` applies one-step Lagrangian self-distillation via internal flow consistency, likewise avoiding external teachers and JVP memory overhead for real-time CPU synthesis.
2. **Singular limit and terminal truncation**: Although the drift factor converges finitely to $a^2/2$ as $\tau_{\mathrm{rev}} \to 0^+$, the opposite endpoint $\tau_{\mathrm{rev}} \to 1^-$ still diverges as $1/(1-\tau_{\mathrm{rev}})$, and injecting stochastic noise on the last step overlays hiss onto unvoiced fricatives. Near-terminal steps therefore switch to deterministic ODE truncation.
3. **CLI compatibility reading (`E17-07`, reference regression suite)**: `VoxCPM2` uses asymmetric encoder/decoder strides `640 / 1,920` (`3.0×`), extends bandwidth by `+16.0 kHz` (`16 → 48 kHz`), and runs at a `6.25 Hz` LM patch rate.

</details>

**Common Pitfall**: Finite drift at $\tau_{\mathrm{rev}} \to 0^+$ does not eliminate singularities across the whole interval; both endpoints still require safe truncation windows.

---

<a id="e35-10"></a>

### E35-10 · Continuous-Latent Stability Lower Bound and Dual-Corridor Sizing

- **Type**: T2 Bounding | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E17-08 --trace` | **Chapter**: [`q-e35-10`](../chapters_en/35_elective-modern-acoustic-generation.md#q-e35-10)
- **Prompt**: Let $f_r=10\ \mathrm{Hz}$, $D=48$, $\sigma_z^2=0.64$, $a=0.95$, and $\eta=0.14$. Compute $\sigma_{\min}$ and $\sigma_{\max}$ for $R_{\min}=1{,}200\ \mathrm{bps}$ and `600 bps`, then judge whether each corridor stays open.

$$\sigma_{\min} = \sigma_z\sqrt{\max(a+\eta-1,0)}, \qquad \sigma_{\max}(R_{\min}) = \frac{\sigma_z}{\sqrt{2^{2 R_{\min}/(D f_r)} - 1}} \tag{S35-10}$$

Here, $\sigma_z = \sqrt{\sigma_z^2}$ denotes the latent standard deviation, $a$ and $\eta$ denote autoregressive persistence and perturbation gains, $D$ and $f_r$ denote dimension and frame rate, and $R_{\min}$ is the minimum bitrate floor.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Stability lower bound**: From $\sigma_z = \sqrt{0.64} = 0.8$, we get $\sigma_{\min} = 0.8\sqrt{0.09} = \mathbf{0.2400}$.
2. **Corridor feasibility**: At $R_{\min}=1{,}200\ \mathrm{bps}$, $2R_{\min}/(Df_r)=5$, giving $\sigma_{\max} = 0.8/\sqrt{31} = \mathbf{0.1437} < \sigma_{\min}$, so the **corridor is closed**. At $R_{\min}=600\ \mathrm{bps}$, the exponent is `2.5`, yielding $\sigma_{\max} = 0.8/\sqrt{2^{2.5}-1} = \mathbf{0.3707} > \sigma_{\min}$, so the **corridor opens** over `(0.2400, 0.3707]`.
3. **CLI compatibility reading (`E17-08`, reference regression suite)**: At $\tau_{\mathrm{rev}}=0.25$, linear scheduling gives weight `4.0`, whereas cosine scheduling yields mask rate `0.0761` and weight `7.8969`; empirical mask rate `0.4037` closely matches the theoretical `0.40`.

</details>

**Common Pitfall**: The prompt specifies variance $\sigma_z^2 = 0.64$; forgetting to take the square root leaves both bounds off by a factor of `0.8`.

---

<a id="e35-11"></a>

### E35-11 · Cosine Mask Weighting, BD3-LM Compression Ratio, and G39 Check

- **Type**: T3 Experiment | **CLI**: `python3 scripts/omni_lab.py run V3-E35-11 --trace` | **Chapter**: [`q-e35-11`](../chapters_en/35_elective-modern-acoustic-generation.md#q-e35-11)
- **Prompt**: Derive hazard weight $w(\tau_{\mathrm{rev}})$ for $\bar{\alpha}_{\tau_{\mathrm{rev}}}=\cos(\frac{\pi}{2}\tau_{\mathrm{rev}})$ and its ratio at `0.20 / 0.80`; compare attention pairs for $L_p=48, L=192$ under $S_{\mathrm{full}}=24$ vs. block diffusion ($B_{\mathrm{blk}}=12, S_{\mathrm{blk}}=4$); verify `G39` via `V3-E35-11`.

$$w(\tau_{\mathrm{rev}}) = \frac{-\bar{\alpha}'_{\tau_{\mathrm{rev}}}}{1-\bar{\alpha}_{\tau_{\mathrm{rev}}}} = \frac{\pi}{2}\cot\!\left(\frac{\pi}{4}\tau_{\mathrm{rev}}\right), \qquad \mathcal{C}_{\mathrm{block}} = \sum_{b=0}^{N_b-1} S_{\mathrm{blk}} B_{\mathrm{blk}}\bigl(L_p + (b+1)B_{\mathrm{blk}}\bigr) \tag{S35-11}$$

Here, $w(\tau_{\mathrm{rev}})$ denotes the ELBO time weight, $L_p$ and $L$ denote prompt and target lengths, $N_b = L/B_{\mathrm{blk}}$ is the block count, and $S_{\mathrm{blk}}$ is the per-block step count.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Cosine weighting**: $w(0.20) = \mathbf{9.9176}$ and $w(0.80) = \mathbf{2.1620}$, giving a ratio of **`4.5872`**.
2. **`BD3-LM` compression**: Full-sequence cost is $\mathcal{C}_{\mathrm{full}} = 24 \times 240^2 = \mathbf{1{,}382{,}400}$ pairs. Across $N_b=16$ blocks, block diffusion totals $\mathcal{C}_{\mathrm{block}} = 48 \times 16 \times 150 = \mathbf{115{,}200}$ pairs (**`12.00×`** total compression), with only `2,880` pairs for the first block (**`480.0×`** first-packet compression).
3. **`V3-E35-11` (`G39`) run**: `u0_at_zero = 0.0`; on $x'=2\tau$, single-step Euler error is `1.0` while Heun error is exact `0.0`. At equal NFE `4 / 8 / 16`, Euler MAE is `0.887393 / 0.429771 / 0.206576` versus Heun MAE **`0.349798 / 0.221044 / 0.081426`** (a consistent `1.94–2.54×` lead).

</details>

**Common Pitfall**: Counting attention pairs for block $b$ must include the prompt prefix $L_p$; omitting $L_p$ underestimates block-diffusion compute.

---

<a id="e35-12"></a>

### E35-12 · VRPO Jensen Bound, Even-Symmetric Failure, and G39 Monotonicity Check

- **Type**: T3 Experiment | **CLI**: `python3 scripts/omni_lab.py run V3-E35-12 --trace` | **Chapter**: [`q-e35-12`](../chapters_en/35_elective-modern-acoustic-generation.md#q-e35-12)
- **Prompt**: At $\Delta=0.5$ and $\beta_{\mathrm{DPO}}=0.5$, compare the Jensen upper bound for standard deviation `2.0` against a `4×` variance drop; construct an even-symmetric function proving $\rho=+1$ and doubled variance under mirrored pairing; verify `G39` Sway bounds and Dual-CFG limits via `V3-E35-12`.

$$\Delta_{\mathrm{Jensen}}^{\mathrm{UB}} = \frac{1}{8}\,\beta_{\mathrm{DPO}}^2\,\mathrm{Var}(\hat{\Delta}_{\mathrm{ELBO}}), \qquad \mathrm{Var}\!\left(\frac{h(U)+h(1-U)}{2}\right) = \frac{1+\rho}{2}\,\mathrm{Var}(h(U)) \tag{S35-12}$$

Here, $\beta_{\mathrm{DPO}}$ denotes the inverse-temperature preference scale, $\hat{\Delta}_{\mathrm{ELBO}}$ is the unbiased advantage estimator, $U \sim \mathrm{Uniform}(0,1)$, and $\rho$ is the antithetic correlation coefficient.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Jensen upper bound**: Exact loss is $\ln(1+e^{-0.25}) = \mathbf{0.5759}$. At standard deviation `2.0` ($\mathrm{Var}=4.0$), the bound is **`0.1250`** (`21.70%`). Cutting variance `4×` to `1.0` lowers the bound to **`0.03125`** (`5.43%`); cutting standard deviation `4×` to `0.5` ($\mathrm{Var}=0.25$) drops it to **`0.00781`** (`1.36%`).
2. **Even-symmetric failure**: Choose $h(\tau_{\mathrm{rev}}) = (\tau_{\mathrm{rev}} - 0.5)^2$. Because $h(1-\tau_{\mathrm{rev}})\equiv h(\tau_{\mathrm{rev}})$, we obtain $\rho = +1$, so the paired-mean variance returns to $\mathrm{Var}(h)$, exactly **doubling (`2.0×`)** relative to two independent draws with variance $\frac{1}{2}\mathrm{Var}(h)$.
3. **`V3-E35-12` (`G39`) run**: Valid Sway domain is `[-1.0, 1.751938]`, $f_{\mathrm{sway}}(0.5;-1)=\mathbf{0.292893}$ (zero error), `s=1.75` stays monotonic while `-1.2` and `1.80` breach bounds. All three Dual-CFG degenerate limits show `0.0` error, and the decoupled point `(1.5, 2.5)` outputs **`[7.0, 5.0]`**.

</details>

**Common Pitfall**: Antithetic variance reduction assumes a monotonic trend; on an even-symmetric target, mirrored pairing halves the effective independent sample size.
