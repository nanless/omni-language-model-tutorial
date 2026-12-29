# Standalone Solutions · Chapter 12 · Omni-Modal Backbone Internals

🌐 [简体中文](../exercises/ex12_omni-backbone-tmrope-deltanet.md) ｜ **English**

> This booklet belongs to *Vol. 7 · Standalone Exercise Solutions* and accompanies [Chapter 12 · Omni-Modal Backbone Internals](../chapters_en/12_omni-backbone-tmrope-deltanet.md). It covers all **12** zero-GPU exercises (`E12-01`–`E12-12`) with independent equation numbering (`S12-k`), all verified numerically via `omni_lab.py`.

| Exercise | Core Topic | Difficulty | CLI Route | Section |
| :--- | :--- | :---: | :--- | :--- |
| [`E12-01`](#e12-01) | Multi-stream autoregressive steps and first-frame latency | ★☆☆☆ | `E06-01` | §12.1 |
| [`E12-02`](#e12-02) | Generalized delay offsets vs. Moshi delay | ★☆☆☆ | `E06-02` | §12.1 |
| [`E12-03`](#e12-03) | Mutual-information lower bound under parallel independence | ★★☆☆ | `E06-03` | §12.1 |
| [`E12-04`](#e12-04) | 3D TMRoPE orthogonality and translation invariance | ★★★☆ | `E06-10` | §12.3 |
| [`E12-05`](#e12-05) | 40 ms clock alignment for 2 s audio-video chunks | ★★★☆ | `E06-11` | §12.3 |
| [`E12-06`](#e12-06) | Thinker, Talker, and AuT KV-cache VRAM ledger | ★★★☆ | `E06-12` | §12.2 |
| [`E12-07`](#e12-07) | Top-k MoE load-balancing loss bounds | ★★★★ | `E06-13` | §12.4 |
| [`E12-08`](#e12-08) | Gated DeltaNet overwrite and 256k memory savings | ★★★★ | `E06-16` | §12.5 |
| [`E12-09`](#e12-09) | BBPE vocabulary offsets and domain-masked Softmax | ★★☆☆ | `V3-E12-09` | §12.2 |
| [`E12-10`](#e12-10) | Interleaved TMRoPE wavelengths and multi-turn origins | ★★★☆ | `V3-E12-10` | §12.3 |
| [`E12-11`](#e12-11) | DeltaNet targeted overwrite and WY block equivalence | ★★★☆ | `V3-E12-11` | §12.5 |
| [`E12-12`](#e12-12) | Diagnosing 90:10 cross-modal MoE collapse | ★★★☆ | `V3-E12-12` | §12.4 |

### Chapter Review Questions ↔ Workbook CLI Solutions

| Chapter Anchor | Solution ID | Mapping and Notes |
| :---: | :---: | :--- |
| [`q-e12-01`](../chapters_en/12_omni-backbone-tmrope-deltanet.md#q-e12-01) | [`E12-01`](#e12-01) (related) | Independent front-end shape problem (`6.0 s` multi-rate inputs to Thinker); see end notes |
| [`q-e12-02`](../chapters_en/12_omni-backbone-tmrope-deltanet.md#q-e12-02) | [`E12-09`](#e12-09) | Same equation with alternate values (`(q=5, k=100)` and decoding `156,080`); see end notes |
| [`q-e12-03`](../chapters_en/12_omni-backbone-tmrope-deltanet.md#q-e12-03) | [`E12-06`](#e12-06) (related) | `head_dim = 128` 10-minute KV ledger and blind-division bias; see end notes |
| [`q-e12-04`](../chapters_en/12_omni-backbone-tmrope-deltanet.md#q-e12-04) | [`E12-04`](#e12-04) / [`E12-10`](#e12-10) | Direct match: contiguous `6.40 s` vs. interleaved `112.52 h / 108.19 h` and 1D collapse |
| [`q-e12-05`](../chapters_en/12_omni-backbone-tmrope-deltanet.md#q-e12-05) | [`E12-10`](#e12-10) | Injective multi-turn origin advance; `0.4 s` `16 × 16` collision coordinates in end notes |
| [`q-e12-06`](../chapters_en/12_omni-backbone-tmrope-deltanet.md#q-e12-06) | [`E12-12`](#e12-12) | Covers 90:10 collapse; why dynamic bias avoids task-gradient pollution in end notes |
| [`q-e12-07`](../chapters_en/12_omni-backbone-tmrope-deltanet.md#q-e12-07) | [`E12-08`](#e12-08) / [`E12-11`](#e12-11) | Covers DeltaNet overwrite; `96 MiB/stream` and `32`-stream total VRAM in end notes |
| [`q-e12-08`](../chapters_en/12_omni-backbone-tmrope-deltanet.md#q-e12-08) | [`E12-05`](#e12-05) / [`E12-08`](#e12-08) | Parameter sweep (`4.0 s` audio + `8` video frames across 9 stages); see end notes |

---

<a id="e12-01"></a>

### E12-01: Multi-Stream Autoregressive Steps, Attention Cost, and First-Frame Latency

**Type and Difficulty**: Hand Derivation and Verification · ★☆☆☆ (Tier 1) | **CLI**: `python3 scripts/omni_lab.py run E06-01 --trace`

**Problem**: Given $D = 8\ \mathrm{s}$, $f_r = 12.5\ \mathrm{Hz}$ ($T_a = 100$ frames), and $Q = 8$ codebooks, compute the global step count $S$, causal attention pair count (including the diagonal), and complete first-frame latency for Flatten, Parallel, Linear Delay ($\Delta_q = q - 1$), and RQ-Transformer ($\Delta_{\mathrm{ac}} = 1$).

$$
N_{\mathrm{pairs}}(S) = \frac{S(S+1)}{2}, \qquad L_{\mathrm{first}} = (1 + \Delta_Q)\,\Delta t \tag{S12-1}
$$

Here, $N_{\mathrm{pairs}}(S)$ denotes the causal attention pair count, $S$ denotes the global step count, $L_{\mathrm{first}}$ denotes the complete first-frame latency, $\Delta_Q$ denotes the final-codebook offset, and $\Delta t = 80.0\ \mathrm{ms}$ is the single-frame span.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Flatten runs $S = 800$ steps (`320,400` pairs, `80.0 ms`). Parallel and the RQ temporal backbone run $S = 100$ steps (`5,050` pairs, `80.0 ms` and `160.0 ms` respectively). Linear Delay takes $S = 107$ steps (`5,778` pairs, a `0.018034` or ~`1.80%` share of Flatten, at `640.0 ms` latency).

</details>

**Common Pitfall**: Computing Linear Delay first-frame latency as $7 \times 80 = 560\ \mathrm{ms}$ omits the initial step required to emit frame 0 itself.

---

<a id="e12-02"></a>

### E12-02: Intra-Frame Causality Under Generalized Delay Offsets vs. Moshi Delay

**Type and Difficulty**: Hand Derivation and Stub Check · ★☆☆☆ (Tier 1, stub `E06-02`) | **CLI**: `python3 scripts/omni_lab.py run E06-02 --trace` | **Stub Check**: `python3 scripts/omni_lab.py check E06-02 --lang en`

**Problem**: For $Q = 8$ and $f_r = 12.5\ \mathrm{Hz}$, verify the count of ordered intra-frame causal pairs and first-frame latencies at $\Delta_{\mathrm{ac}} \in \{1, 2\}$ for Linear Delay and Moshi Delay $\boldsymbol{\Delta} = (0, \Delta_{\mathrm{ac}}, \dots, \Delta_{\mathrm{ac}})$. Then write the Linear Delay grid shape for $T_a = 4, Q = 4$ and the frame indices at zero-based step $s = 3$.

$$
t + \Delta_{q_1} < t + \Delta_{q_2} \iff \Delta_{q_1} < \Delta_{q_2}, \qquad t_q(s) = s - \Delta_q \tag{S12-2}
$$

Here, $t$ denotes the frame index, $\Delta_q$ denotes the delay offset of codebook $q$, $s$ denotes the zero-based global step, and $t_q(s)$ denotes the frame index read by codebook $q$ at step $s$.

<details>
<summary>Worked Solution and Numerical Verification</summary>

With $Q = 8$, there are `28` ordered pairs. Linear Delay covers all `28` pairs (`640.0 ms`). Moshi's temporal backbone covers `7` pairs (the remaining `21` are resolved by its Depth Transformer), giving first-frame latencies of `160.0 ms` ($\Delta_{\mathrm{ac}} = 1$) and `240.0 ms` ($\Delta_{\mathrm{ac}} = 2$). For $T_a = 4, Q = 4$, the grid has shape `7 × 4`, and step `s = 3` carries frame indices `[3, 2, 1, 0]`.

</details>

**Common Pitfall**: Concluding that Moshi violates the chain rule ignores that its intra-frame Depth Transformer supplies the remaining 21 causal dependencies.

---

<a id="e12-03"></a>

### E12-03: Irreducible Mutual-Information Lower Bound Under Parallel Independence

**Type and Difficulty**: Information-Theoretic Calculation · ★★☆☆ (Tier 2) | **CLI**: `python3 scripts/omni_lab.py run E06-03 --trace`

**Problem**: Given $P(0,0) = P(1,1) = 0.45$ and $P(0,1) = P(1,0) = 0.05$, compute the joint entropy, exact perplexity, minimum parallel-head cross-entropy and perplexity, irreducible KL lower bound in bits, and perplexity inflation factor.

$$
\min_{Q_1, Q_2} H(P, Q_1 Q_2) - H(P) = D_{\mathrm{KL}}(P \,\|\, P_1 P_2) = I(C_1; C_2) \tag{S12-3}
$$

Here, $P$ denotes the true joint distribution, $Q_1, Q_2$ denote the parallel marginal predictions, $P_1, P_2$ denote the true marginals, and $I(C_1; C_2)$ denotes the mutual information between the two codebooks.

<details>
<summary>Worked Solution and Numerical Verification</summary>

The exact joint entropy is $H(P) = 1.018230\ \mathrm{nats}$ ($\mathrm{PPL} = 2.7683$). The minimum parallel cross-entropy is $2 \ln 2 = 1.386294\ \mathrm{nats}$ ($\mathrm{PPL} = 4.0000$). The irreducible KL lower bound is `0.368064 nats` = **`0.531004 bits`**, inflating perplexity by **`1.4449×`**.

</details>

**Common Pitfall**: Reporting natural-log `nats` directly as bits without dividing by $\ln 2 \approx 0.693147$.

---

<a id="e12-04"></a>

### E12-04: 3D TMRoPE `[16, 24, 24]` Orthogonality, 1D Collapse, and 3D Translation Invariance

**Type and Difficulty**: Rotation Matrix Analysis and Stub Check · ★★★☆ (Tier 3, stub `E06-10`) | **CLI**: `python3 scripts/omni_lab.py run E06-10 --trace` | **Stub Check**: `python3 scripts/omni_lab.py check E06-10 --lang en`

**Problem**: Apply `[16, 24, 24]` 3D rotations to a single-head vector of dimension $d_k = 128$. Verify the 1D RoPE(37) collapse error at `(37, 37, 37)`, the norm-preservation error, and the inner-product error after translating `(10, 2, 3)` and `(25, 5, 1)` jointly by `(+15, +4, +7)`.

$$
\bigl(\mathbf{R}(\mathbf{p}_1 + \boldsymbol{\delta})\mathbf{q}\bigr)^\top \bigl(\mathbf{R}(\mathbf{p}_2 + \boldsymbol{\delta})\mathbf{k}\bigr) = \mathbf{q}^\top \mathbf{R}(\mathbf{p}_2 - \mathbf{p}_1)\mathbf{k} \tag{S12-4}
$$

Here, $\mathbf{R}(\mathbf{p})$ denotes the 64 orthogonal $2 \times 2$ rotation blocks, $\mathbf{p}_1, \mathbf{p}_2$ denote 3D coordinates, $\boldsymbol{\delta}$ denotes a shared shift, and $\mathbf{q}, \mathbf{k}$ denote the query and key vectors.

<details>
<summary>Worked Solution and Numerical Verification</summary>

The `16 + 24 + 24 = 64` frequency pairs align exactly with 1D RoPE. At `(37, 37, 37)`, both the collapse error and the norm-preservation error are strictly **`0.0`**. Under the joint 3D shift, the inner-product error is $< 10^{-12}$, depending solely on the relative displacement `(15, 3, -2)`.

</details>

**Common Pitfall**: Treating the pair counts `[16, 24, 24]` as scalar dimension counts when slicing a `128`-dimensional head leaves the upper 64 dimensions unrotated.

---

<a id="e12-05"></a>

### E12-05: 40 ms Physical Clock Alignment for 2-Second Interleaved Audio-Video Chunks

**Type and Difficulty**: Temporal Index Accounting · ★★★☆ (Tier 3) | **CLI**: `python3 scripts/omni_lab.py run E06-11 --trace`

**Problem**: A `4.0 s` clip contains `25 Hz` audio and `2 fps`, `16 × 16` video packed in `2.0 s` video-first chunks on a `40.0 ms` clock tick. Find the total chunks and per-modality token counts, the clock tick and 1D index gap at $t_c = 1.0\ \mathrm{s}$, the peak 1D gap, and the maximum TMRoPE misalignment.

$$
p_t(t_c) = \left\lfloor \frac{t_c}{\Delta_{\mathrm{clk}}} \right\rfloor, \qquad \Delta_{\mathrm{1D}}(t_c) = i_{\mathrm{aud}}(t_c) - i_{\mathrm{vid}}(t_c) \tag{S12-5}
$$

Here, $p_t(t_c)$ denotes the physical clock tick at time $t_c$, $\Delta_{\mathrm{clk}} = 0.04\ \mathrm{s}$ is the clock step, $\Delta_{\mathrm{1D}}(t_c)$ denotes the 1D sequence index gap, and $i_{\mathrm{aud}}, i_{\mathrm{vid}}$ denote the flattened token indices.

<details>
<summary>Worked Solution and Numerical Verification</summary>

The clip forms `2` chunks containing `100` audio tokens and `2,048` video tokens (`1,024` video + `50` audio per chunk). At $t_c = 1.0\ \mathrm{s}$, the clock tick is $p_t = 25$ and the 1D gap is **`537`** positions. The peak 1D gap at chunk start is **`1,024`** positions, while TMRoPE misalignment stays strictly **`0`**.

</details>

**Common Pitfall**: Forgetting to multiply by the `2 fps` video frame rate miscalculates one `2 s` video block as `512` tokens instead of `1,024`.

---

<a id="e12-06"></a>

### E12-06: Dual-System Thinker, Talker, and Streaming Encoder KV VRAM Ledger

**Type and Difficulty**: Memory Capacity Accounting · ★★★☆ (Tier 3) | **CLI**: `python3 scripts/omni_lab.py run E06-12 --trace`

**Problem**: Consider a single-stream BF16 deployment of Thinker (`48L`, $n_{\mathrm{kv}} = 4, d_k = 128$, `16 tok/s`), Talker (`24L`, $n_{\mathrm{kv}} = 4, d_k = 128$, `8 tok/s`), and AuT (`32L`, $n_{\mathrm{kv}} = 16, d_k = 80$, fixed `100`-frame sliding window). Compute total KV memory at `1`, `10`, and `60 min` plus the 60-minute component shares.

$$
B_{\mathrm{tok}} = 2 L n_{\mathrm{kv}} d_k b, \qquad \mathrm{VRAM}_{\mathrm{KV}}(T) = \bigl(B_{\mathrm{tok}}^{\mathrm{th}} r_{\mathrm{th}} + B_{\mathrm{tok}}^{\mathrm{tk}} r_{\mathrm{tk}}\bigr) T + M_{\mathrm{enc}}^{\mathrm{win}} \tag{S12-6}
$$

Here, $B_{\mathrm{tok}}$ denotes KV bytes per token, $L, n_{\mathrm{kv}}, d_k$ denote layer count, KV heads, and head dimension, $b = 2\ \mathrm{B}$ is BF16 width, $r_{\mathrm{th}}, r_{\mathrm{tk}}$ denote token rates, $T$ is duration, and $M_{\mathrm{enc}}^{\mathrm{win}}$ denotes the constant encoder sliding-window cache.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Thinker costs `96 KiB/tok` and Talker costs `48 KiB/tok` (`112.5 MiB/min` combined), while AuT stays fixed at `15.62 MiB`. Total KV memory reaches **`128.12 MiB`** (`1 min`), **`1,140.62 MiB`** (`10 min`), and **`6.6071 GiB`** (`60 min`, split `79.82% / 19.95% / 0.23%`). Weights occupy `65.7514 GiB`, leaving `14.2486 GiB` free on an 80 GiB GPU.

</details>

**Common Pitfall**: Growing the streaming audio encoder's fixed sliding-window cache linearly over 60 minutes massively overstates front-end VRAM.

---

<a id="e12-07"></a>

### E12-07: Sparse Top-k MoE Router Forward Pass and Load-Balancing Loss Bounds

**Type and Difficulty**: Derivation and Counterexample Analysis · ★★★★ (Tier 4) | **CLI**: `python3 scripts/omni_lab.py run E06-13 --trace`

**Problem**: In a toy MoE with $E = 8, k = 1, N = 8$, verify $\mathcal{L}_{\mathrm{aux}}$ under uniform routing, its single-expert collapse ceiling, a counterexample below `1.0`, and the local renormalization sum error.

$$
\mathcal{L}_{\mathrm{aux}} = E \sum_{e=1}^{E} f_e P_e, \qquad \tilde{w}_{i,e} = \frac{p_{i,e}}{\sum_{j \in \mathcal{S}_i} p_{i,j}} \tag{S12-7}
$$

Here, $E$ denotes the total expert count, $f_e$ denotes the hard dispatch fraction, $P_e$ denotes the mean soft probability, $p_{i,e}$ denotes token $i$'s routing probability for expert $e$, $\mathcal{S}_i$ denotes the Top-$k$ expert set, and $\tilde{w}_{i,e}$ denotes the renormalized routing weight.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Uniform dispatch sets $f_e = P_e = 1/8$, yielding **`1.0`**. Single-expert collapse peaks at **`8.0`**. When the first 4 experts win narrowly against nearly flat soft probabilities, $\mathcal{L}_{\mathrm{aux}}$ drops to **`0.408`**. Renormalized Top-$k$ weights sum to `1.0` with strictly **`0.0`** error.

</details>

**Common Pitfall**: Treating `1.0` as the mathematical global lower bound of $\mathcal{L}_{\mathrm{aux}}$ overlooks how decoupling hard counts $f_e$ from soft means $P_e$ permits degenerate minima below `1.0`.

---

<a id="e12-08"></a>

### E12-08: Gated DeltaNet Overwrite Identity and 256k Hybrid Memory Savings

**Type and Difficulty**: Derivation and Stub Check · ★★★★ (Tier 4, stub `E06-16`) | **CLI**: `python3 scripts/omni_lab.py run E06-16 --trace` | **Stub Check**: `python3 scripts/omni_lab.py check E06-16 --lang en`

**Problem**: Verify equivalence of the two update forms at $\alpha_t = 0.9, \beta_t = 0.7$. Compare additive and DeltaNet readback errors when overwriting $\mathbf{v}_{\mathrm{old}} = [2, -1, 3, 0.5]^\top$ with $\mathbf{v}_{\mathrm{new}} = [-0.5, 4, 1, -2]^\top$ on unit key $\mathbf{k} = [0.6, 0.8, 0, 0]^\top$. Then compute the `256k` VRAM reduction for a 48-layer ($n_{\mathrm{kv}} = 4, d_k = 128$, BF16) `3:1` hybrid (`12L` GQA + `36L` FP32 state).

$$
\mathbf{S}_t = \alpha_t \mathbf{S}_{t-1}(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top = \alpha_t \mathbf{S}_{t-1} + \beta_t\bigl(\mathbf{v}_t - \alpha_t \mathbf{S}_{t-1}\mathbf{k}_t\bigr)\mathbf{k}_t^\top \tag{S12-8}
$$

Here, $\mathbf{S}_t$ denotes the step-$t$ linear state matrix, $\alpha_t$ and $\beta_t$ denote the decay gate and write rate, $\mathbf{k}_t$ and $\mathbf{v}_t$ denote the unit key and value vectors, and $\mathbf{I}$ is the identity matrix.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Both forms match to $< 10^{-12}$. Additive memory yields a **`3.774917`** readback error, whereas DeltaNet drives readback error to $< 10^{-12}$. Full 48-layer GQA takes **`24.0000 GiB`**, while the `3:1` hybrid takes **`6.0352 GiB`**—a **`74.85%`** reduction.

</details>

**Common Pitfall**: Forgetting that the 36 FP32 linear-state layers consume a fixed `36.00 MiB` regardless of the `256k` context length, or pricing FP32 states at 2 bytes instead of 4.

---

<a id="e12-09"></a>

### E12-09: BBPE Multimodal Vocabulary Offset Concatenation and Domain-Masked Softmax

**Type and Difficulty**: Discrete Indexing and Numerical Stability · ★★☆☆ (Tier 2) | **CLI**: `python3 scripts/omni_lab.py run V3-E12-09 --trace`

**Problem**: Given $V_{\mathrm{txt}} = 151{,}936$, $Q = 8$, and $V_a = 2{,}048$, compute the total vocabulary size, map `(q = 3, k = 42)` to its global ID and decode it back, and verify inactive-domain leakage plus active-domain probability mass under domain-masked Softmax.

$$
g(q, k) = V_{\mathrm{txt}} + q V_a + k, \qquad q = \left\lfloor \frac{g - V_{\mathrm{txt}}}{V_a} \right\rfloor, \qquad k = (g - V_{\mathrm{txt}}) \bmod V_a \tag{S12-9}
$$

Here, $g$ denotes the global token ID, $V_{\mathrm{txt}}$ denotes the text vocabulary base offset, $V_a$ denotes the per-codebook size, $q$ denotes the zero-based codebook index, and $k$ denotes the codeword index inside codebook $q$.

<details>
<summary>Worked Solution and Numerical Verification</summary>

The combined vocabulary size is **`168,320`**. Encoding gives `151,936 + 3 × 2,048 + 42 =` **`158,122`**, which decodes cleanly back to `["audio", 3, 42]`. Subtracting $z_{\max}$ strictly inside the active domain yields **`0.0`** maximum inactive-domain probability and **`1.0`** active-domain sum.

</details>

**Common Pitfall**: Computing $z_{\max}$ across the full vocabulary before masking inactive domains allows large inactive logits to underflow active exponentials to zero.

---

<a id="e12-10"></a>

### E12-10: Interleaved 3D TMRoPE Wavelength Scales and Injective Multi-Turn Origins

**Type and Difficulty**: Rotational Period Analysis · ★★★☆ (Tier 3) | **CLI**: `python3 scripts/omni_lab.py run V3-E12-10 --trace`

**Problem**: At $\theta_{\mathrm{base}} = 10^6$ and $d_k = 128$, compare the maximum temporal wavelength of contiguous `[16, 24, 24]` under Qwen2.5-Omni's **`25 Hz` (`0.04 s/tick`)** clock against interleaved `[24, 20, 20]` at **`12.5 Hz` (`0.08 s/tick`)** and **`13 Hz`**. Then compute the next-turn injective origin after maximum coordinates `(12, 8, 5)`.

$$
\lambda_i = 2\pi \theta_{\mathrm{base}}^{2i/d_k}, \qquad T_{\max} = \frac{\lambda_{i_{\max}}}{f_r}, \qquad p_0^{(\mathrm{next})} = 1 + \max_{(t,h,w)}\max(t, h, w) \tag{S12-10}
$$

Here, $\lambda_i$ denotes the step period of rotation pair $i$, $i_{\max}$ denotes the highest temporal pair index, $T_{\max}$ denotes the maximum wrap-free temporal span, $f_r$ denotes the clock tick rate, and $p_0^{(\mathrm{next})}$ denotes the shared next-turn origin across all three axes.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Contiguous `[16, 24, 24]` caps time at $i_{\max} = 15$ ($\lambda_{15} \approx 160.1149$ ticks), giving only **`6.4046 s`** at **`25 Hz`**. Interleaved `[24, 20, 20]` reaches $i_{\max} = 63$ ($\lambda_{63} \approx 5{,}063{,}255.79$ steps), spanning **`112.5168 h`** at **`12.5 Hz`** and **`108.1892 h`** at **`13 Hz`**. Because the prior three-axis maximum is `12`, the next-turn injective origin is **`13`**.

</details>

**Common Pitfall**: Advancing cross-turn origins with `1 + max(t)` instead of `1 + max(t, h, w)` causes high-resolution spatial indices to collide with next-turn text tokens.

---

<a id="e12-11"></a>

### E12-11: Gated DeltaNet Targeted Overwrite and Exact WY Chunk Equivalence

**Type and Difficulty**: State Update and Chunkwise Verification · ★★★☆ (Tier 3) | **CLI**: `python3 scripts/omni_lab.py run V3-E12-11 --trace`

**Problem**: Given $\mathbf{S}_0 = [10, 0]$, unit key $\mathbf{k} = [0.6, 0.8]^\top$, and target value $v = 10$ ($\alpha = \beta = 1$), compute $\mathbf{S}_1$ and readback $\mathbf{S}_1 \mathbf{k}$ by hand, then verify chunkwise WY equivalence against sequential recurrence.

$$
\mathbf{S}_1 = \mathbf{S}_0 + \bigl(v - \mathbf{S}_0 \mathbf{k}\bigr)\mathbf{k}^\top, \qquad \mathbf{S}_1 \mathbf{k} = \mathbf{S}_0 \mathbf{k} + (v - \mathbf{S}_0 \mathbf{k})\|\mathbf{k}\|_2^2 = v \tag{S12-11}
$$

Here, $\mathbf{S}_0$ and $\mathbf{S}_1$ denote the pre-update and post-update state vectors, $\mathbf{k}$ denotes the unit key, $v$ denotes the target scalar, and $\|\mathbf{k}\|_2^2 = 1$ guarantees exact single-step overwrite.

<details>
<summary>Worked Solution and Numerical Verification</summary>

The prior readout is $\mathbf{S}_0 \mathbf{k} = 6.0$ with residual $4.0$, giving $\mathbf{S}_1 = [10, 0] + 4.0[0.6, 0.8] =$ **`[12.4, 3.2]`** and exact readback **`10.0`**. Chunkwise WY execution matches sequential recurrence with both output and state errors $< 10^{-12}$.

</details>

**Common Pitfall**: Applying the Delta rule without $L_2$-normalizing keys yields $\|\mathbf{k}\|_2^2 \ne 1$, triggering state overshoot or oscillation.

---

<a id="e12-12"></a>

### E12-12: Dual Pathologies in Cross-Modal Sparse MoE Balancing (90:10 Collapse)

**Type and Difficulty**: Cross-Modal Routing Diagnosis · ★★★☆ (Tier 3) | **CLI**: `python3 scripts/omni_lab.py run V3-E12-12 --trace`

**Problem**: An $E = 4$ MoE layer processes `90` uniformly routed vision tokens and `10` text tokens collapsed onto expert 0 ($P_{\mathrm{txt}} = [0.90, 0.04, 0.03, 0.03]$). Compare the global balance loss against the separate vision and text sub-losses.

$$
\mathcal{L}_{\mathrm{global}} = E \sum_{e=1}^{E} f_e^{\mathrm{all}} P_e^{\mathrm{all}}, \qquad \mathcal{L}_{\mathrm{mod}} = \sum_{m \in \{\mathrm{vis},\, \mathrm{txt}\}} E \sum_{e=1}^{E} f_e^{(m)} P_e^{(m)} \tag{S12-12}
$$

Here, $\mathcal{L}_{\mathrm{global}}$ and $\mathcal{L}_{\mathrm{mod}}$ denote the pooled global and per-modality balance losses, $E$ denotes the expert count, $f_e^{\mathrm{all}}, P_e^{\mathrm{all}}$ denote mixed-batch statistics, and $f_e^{(m)}, P_e^{(m)}$ denote per-modality statistics.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Pooled statistics report $\mathcal{L}_{\mathrm{global}} =$ **`1.026`**, falsely signaling healthy balance. Splitting by modality yields **`1.0`** for vision but **`3.60`** for text (`3.5×` the global value; sum `4.60`), exposing severe text-routing collapse.

</details>

**Common Pitfall**: Monitoring only batch-wide balance loss without per-modality expert utilization hides routing deadlocks in minority text tokens.

---

## Supplementary Notes for End-of-Chapter Review Questions

<details>
<summary>Expand supplementary notes (parameter-sweep and standalone review hints)</summary>

- **`q-e12-01` (`6.0 s` multi-rate front-end shapes and dual baselines)**: A `6.0 s` audio clip produces `600` Mel frames at `100 Hz`. `Whisper-v3 (50 Hz) + 2×` outputs `150` steps (`25 Hz`), `AuT 8× / 16×` outputs `75` steps (`12.5 Hz`) and `37` or `38` steps (`6.25 Hz`), and `MiMo-Audio` (`25 Hz × 8-RVQ, P = 4`) packs `37` or `38` patches (`32` codewords each). Remember that `1,024×` compares against fully flattened `200 tok/s` ($32^2 = 1{,}024$), whereas the frame-level quadratic reduction over `25 Hz` is $P^2 = \mathbf{16\times}$.
- **`q-e12-02` (BBPE offset sweep)**: For $(q=5, k=100)$, the global ID is $151{,}936 + 5\times 2{,}048 + 100 = \mathbf{162{,}276}$. Subtracting the base from `156,080` gives `4,144 = 2 × 2,048 + 48`, decoding to **`("audio", q = 2, k = 48)`**. Always mask inactive domains before taking $z_{\max}$; otherwise huge inactive logits underflow every active exponential to `0/0`.
- **`q-e12-03` (`head_dim = 128` 10-minute KV ledger)**: Per-token KV costs $2\times 48\times 4\times 128\times 2\ \mathrm{B} = \mathbf{96\ \mathrm{KiB}}$. Ten minutes of pure audio (`7,500` tokens) takes **`703.125 MiB`**, while adding `2 fps × 256` video (`307,200` tokens) pushes total KV to **`28.8116 GiB`**. Blindly dividing `hidden_size/32 = 64` underestimates both unit and total VRAM by **`50%`** (matching `E14-11`).
- **`q-e12-05` (`0.4 s` `16 × 16` multi-turn collision counterexample)**: A `0.4 s` clip reaches max $t_{\mathrm{clk}} = 5$ (`12.5 Hz`) or `10` (`25 Hz`), whereas spatial coordinates $h, w \in \{0,\dots,15\}$ reach `15`. Starting the next turn at $1 + \max(t_{\mathrm{clk}})$ places the next 5 text tokens at `6..10` or `11..15`, colliding directly with prior video $h, w$ indices. Applying Equation `(12-11)` sets $1 + \max(t, h, w) = \mathbf{16}$ (`16..20`), keeping multi-turn coordinates strictly injective.
- **`q-e12-06` (Why aux-loss-free dynamic bias avoids gradient pollution)**: The dynamic bias $b_e$ enters only the Top-$k$ gating score $s_{i,e} + b_e$ to pick active experts, never the renormalized combination weights $\tilde{w}_{i,e}$. Because $b_e$ updates via a decoupled step rule outside main backpropagation, it prevents load balancing from competing with language-modeling gradients.
- **`q-e12-07` (`96 MiB/stream` SSOT check)**: A 32-layer `3:1` hybrid has `24` DeltaNet layers. Each BF16 state occupies $16\times 128\times 128\times 2\ \mathrm{B} = \mathbf{512\ \mathrm{KiB}}$ (`0.50 MiB`), so one 24-layer snapshot takes **`12.0 MiB`**, `8` ring snapshots per stream take **`96.0 MiB/stream`**, and 32 concurrent streams require only **`3.00 GiB`** total regardless of context length.
- **`q-e12-08` (9-stage sweep for `4.0 s` audio + `8` video frames)**: `L1` Mel is `(1, 128, 400)`; `L2` gives audio `(1, 50, 1280)` and video `(8, 64, 1280)`; `L3` projects to audio `(1, 50, 2048)` and video `(1, 512, 2048)`; `L4` packs `16` system + `50` audio + `512` video + `8` control tokens into **`(1, 586, 2048)`**. Under `L5` net-modality accounting, the `2.0 s` frame and audio frame `25` both lock onto $t_{\mathrm{clk}} = 16 + 25 = \mathbf{41}$. Full 48L GQA KV grows by `586 × 96 KiB ≈ 54.94 MiB`, dropping in `3:1` hybrid mode to `13.73 MiB` plus constant linear state.

</details>
