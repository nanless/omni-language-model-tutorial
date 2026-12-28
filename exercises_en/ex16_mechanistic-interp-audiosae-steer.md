# Standalone Solutions · Chapter 16 · Mechanistic Interpretability for Audio LLMs: AudioSAE and SARSteer Orthogonal Safety Steering

🌐 [简体中文](../exercises/ex16_mechanistic-interp-audiosae-steer.md) ｜ **English**

> This booklet belongs to *Vol. 7 · Standalone Exercise Solutions* and accompanies [Chapter 16 · Mechanistic Interpretability for Audio LLMs: AudioSAE and SARSteer Orthogonal Safety Steering](../chapters_en/16_mechanistic-interp-audiosae-steer.md). It covers all **11** zero-GPU exercises (`E16-01`–`E16-11`) with independent equation numbering (`S16-k`), verified numerically via `omni_lab.py`.

| Exercise | Core Topic | Difficulty | CLI Route | Section |
| :--- | :--- | :---: | :--- | :--- |
| [`E16-01`](#e16-01) | 12-layer ridge linear probes and deep-layer speaker re-emergence | ★★★★ | `E07-13` | §16.1 |
| [`E16-02`](#e16-02) | Causal activation patching and exact indirect effect $\mathrm{IE}(l)$ | ★★★★ | `E07-15` | §16.2 |
| [`E16-03`](#e16-03) | AudioSAE hallucination clamping and SARSteer orthogonal projection | ★★★★ | `E07-16` | §16.4 |
| [`E16-04`](#e16-04) | GQA KV expansion bug via `tile` corrupting half the query heads | ★★★☆ | `E21-14` | §16.2 |
| [`E16-05`](#e16-05) | Cross-modal attention-head classification (sink / retrieval / prior) | ★☆☆☆ | `V3-E16-05` | §16.2 |
| [`E16-06`](#e16-06) | Normalized causal-patching recovery and bottleneck layer localization | ★★☆☆ | `V3-E16-06` | §16.2 |
| [`E16-07`](#e16-07) | Multi-head ablation monotonicity and minimal sufficient head set | ★★☆☆ | `V3-E16-07` | §16.2 |
| [`E16-08`](#e16-08) | Comparing three AudioSAE activations (L1 / Top-1 / JumpReLU) | ★★★☆ | `V3-E16-08` | §16.3 |
| [`E16-09`](#e16-09) | SARSteer SVD orthogonal ablation and zero benign drift | ★★★☆ | `V3-E16-09` | §16.4 |
| [`E16-10`](#e16-10) | Deep U-shaped cross-modal alignment law and linear CKA trough | ★★★☆ | `V3-E16-10` | §16.1 |
| [`E16-11`](#e16-11) | Sparse autoencoder STE gradient pass-through and single-feature clamping | ★★★★ | `V3-E16-11` | §16.3 / §16.4 |

### Chapter Review Questions ↔ Workbook CLI Solutions

| Chapter Anchor | Solution ID | Mapping and Notes |
| :---: | :---: | :--- |
| [`q-e16-01`](../chapters_en/16_mechanistic-interp-audiosae-steer.md#q-e16-01) | [`E16-01`](#e16-01) / [`E16-10`](#e16-10) | U-shaped re-emergence and selective probe check (`12 vs. 53 pp`); see end notes |
| [`q-e16-02`](../chapters_en/16_mechanistic-interp-audiosae-steer.md#q-e16-02) | [`E16-05`](#e16-05) | Four attention-head roles and two `Logit Lens` failure modes; see end notes |
| [`q-e16-03`](../chapters_en/16_mechanistic-interp-audiosae-steer.md#q-e16-03) | [`E16-02`](#e16-02) / [`E16-06`](#e16-06) | Same formulas with alternate values (`L10`–`L13` isolating hub `L12`); see end notes |
| [`q-e16-04`](../chapters_en/16_mechanistic-interp-audiosae-steer.md#q-e16-04) | [`E16-08`](#e16-08) | 1D shrinkage check and unit-norm decoder-column scaling proof; see end notes |
| [`q-e16-05`](../chapters_en/16_mechanistic-interp-audiosae-steer.md#q-e16-05) | [`E16-08`](#e16-08) / [`E16-11`](#e16-11) | STE rectangle kernel and 4-variant choice (`55%` silence picks JumpReLU); see end notes |
| [`q-e16-06`](../chapters_en/16_mechanistic-interp-audiosae-steer.md#q-e16-06) | [`E16-03`](#e16-03) / [`E16-11`](#e16-11) | Residual-preserving subtraction at $\gamma = 1.0 / 1.25 / 2.0$; see end notes |
| [`q-e16-07`](../chapters_en/16_mechanistic-interp-audiosae-steer.md#q-e16-07) | [`E16-09`](#e16-09) | Direct match: 3D Pythagorean orthogonal projection `[0, 1, 0]` and zero drift |
| [`q-e16-08`](../chapters_en/16_mechanistic-interp-audiosae-steer.md#q-e16-08) | [`E16-03`](#e16-03) / [`E16-09`](#e16-09) | `d = 2048, 8×` `AudioSAE` `128.04 MiB` budget and four release gates; see end notes |
| [`cap-16`](../chapters_en/16_mechanistic-interp-audiosae-steer.md#cap-16) | [`E16-03`](#e16-03) / [`E16-09`](#e16-09) / [`E16-11`](#e16-11) | System-design capstone (zero-retrain joint forward-hook SOP); see end notes |

---

<a id="e16-01"></a>

### E16-01: 12-Layer Ridge Linear Probes and Deep-Layer Speaker Re-Emergence

**Type and Difficulty**: Representation Probing Experiment · ★★★★ (Tier 4) | **CLI**: `python3 scripts/omni_lab.py run E07-13 --trace`

**Problem**: Train five ridge linear probes across 12 synthetic layers ($N = 240, d = 24, \lambda = 0.5$). Justify uniqueness of the closed-form solution, locate acoustic, prosody, phoneme, and semantic peak layers, and quantify U-shaped speaker re-emergence.

$$
\mathbf{W}^* = \left(\mathbf{X}^\top \mathbf{X} + \lambda \mathbf{I}_d\right)^{-1} \mathbf{X}^\top \mathbf{Y} \tag{S16-1}
$$

Here, $\mathbf{W}^*$ denotes the closed-form ridge probe weights, $\mathbf{X} \in \mathbb{R}^{N \times d}$ denotes hidden states, $\mathbf{Y}$ denotes target labels, $\mathbf{I}_d$ is the identity matrix, and $\lambda = 0.5$ guarantees the Gram matrix minimum eigenvalue stays $\ge \lambda > 0$.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Peak layers land at acoustic **`L2`**, prosody **`L6`**, phoneme **`L7`**, and semantics **`L11`**. Speaker accuracy forms a U-shaped curve: `L1 0.8452 -> L7 0.2262 -> L12 0.6429` (deep rebound **`+0.4167`**).

</details>

**Common Pitfall**: Evaluating high-capacity nonlinear MLP probes without a random-label control baseline mistakes probe memorization for genuine encoder encoding.

---

<a id="e16-02"></a>

### E16-02: Causal Activation Patching and Exact Indirect Effect $\mathrm{IE}(l)$ Localization

**Type and Difficulty**: Causal Intervention Experiment · ★★★★ (Tier 4) | **CLI**: `python3 scripts/omni_lab.py run E07-15 --trace`

**Problem**: Run activation patching on a 6-layer audio residual circuit ($m_{\mathrm{clean}} = +1.9693, m_{\mathrm{corrupt}} = -1.3541$). Check degenerate boundary cases and use adjacent-layer increments $\Delta\mathrm{IE}_{\mathrm{norm}}(l)$ to pinpoint the primary causal writing layer.

$$
\mathrm{IE}_{\mathrm{norm}}(l) = \frac{m_{\mathrm{patch}}^{(l)} - m_{\mathrm{corrupt}}}{m_{\mathrm{clean}} - m_{\mathrm{corrupt}}}, \qquad \Delta\mathrm{IE}_{\mathrm{norm}}(l) = \mathrm{IE}_{\mathrm{norm}}(l) - \mathrm{IE}_{\mathrm{norm}}(l - 1) \tag{S16-2}
$$

Here, $\mathrm{IE}_{\mathrm{norm}}(l)$ and $\Delta\mathrm{IE}_{\mathrm{norm}}(l)$ denote layer-$l$ normalized indirect effect and marginal gain, while $m_{\mathrm{clean}}, m_{\mathrm{corrupt}}, m_{\mathrm{patch}}^{(l)}$ denote clean, corrupted, and patched logit differences.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Normalized recovery tracks `[0.0246, 0.0546, 0.7191, 0.9346, 0.9646, 1.0000]`. Layer **`3`** delivers a single-step **`+0.6645`** jump, locking in the core causal writer; boundary checks have strictly **`0.0`** error.

</details>

**Common Pitfall**: Picking the final layer as the causal writer simply because cumulative recovery always reaches `1.0` ignores layer-to-layer marginal differences.

---

<a id="e16-03"></a>

### E16-03: AudioSAE Hallucination Feature Clamping and SARSteer Orthogonal Safety Projection

**Type and Difficulty**: Mechanistic Intervention and Stub Check · ★★★★ (Tier 4, stub `E07-16`) | **CLI**: `python3 scripts/omni_lab.py run E07-16 --trace` | **Stub Check**: `python3 scripts/omni_lab.py check E07-16 --lang en`

**Problem**: Train a 20-latent AudioSAE in 8D space and clamp the hallucination latent at $\alpha = -0.15$. Given $\mathbf{Q}_{\mathrm{safe}} = \mathbf{I}_{8 \times 3}$ and $\mathbf{v}_{\mathrm{ref}} = (0.55, 0.35, 0.20, 0.70, 0.20, 0.10, 0, 0)^\top$, compare safe-subspace drift under naive steering versus SARSteer.

$$
\mathbf{P}_\perp = \mathbf{I} - \mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top, \qquad \mathbf{v}_\perp = \frac{\mathbf{P}_\perp \mathbf{v}_{\mathrm{ref}}}{\|\mathbf{P}_\perp \mathbf{v}_{\mathrm{ref}}\|_2}, \qquad \mathbf{Q}_{\mathrm{safe}}^\top \mathbf{v}_\perp = \mathbf{0} \tag{S16-3}
$$

Here, $\mathbf{P}_\perp$ denotes the orthogonal-complement projector, $\mathbf{Q}_{\mathrm{safe}}$ denotes an orthonormal basis for benign safe activations, $\mathbf{v}_{\mathrm{ref}}$ denotes the raw refusal vector, and $\mathbf{v}_\perp$ denotes the unit orthogonalized steering direction.

<details>
<summary>Worked Solution and Numerical Verification</summary>

AudioSAE reaches $R^2 = \mathbf{0.9628}$, $L_0 = \mathbf{3.638}$, and $\mathrm{MCC} = \mathbf{0.9660}$, slashing hallucination rate from `1.000` to **`0.050`** (**`95.0%`** reduction) with zero loss on clean audio (`1.000`). SARSteer eliminates safe-subspace drift from `0.6819 / 1.0025 =` **`0.6802`** down to **`0.000000`**.

</details>

**Common Pitfall**: Steering with raw mean-difference vectors without orthogonal projection triggers false-refusal spikes on sensitive benign calls such as medical emergencies.

---

<a id="e16-04"></a>

### E16-04: GQA Key-Value Head Expansion Bug via `tile` Corrupting Half the Query Heads

**Type and Difficulty**: Low-Level Operator Debugging · ★★★☆ (Tier 3) | **CLI**: `python3 scripts/omni_lab.py run E21-14 --trace`

**Problem**: A GQA layer has $n_h = 8$ query heads and $n_{\mathrm{kv}} = 2$ KV heads (constant values `+1.0` and `-3.0`). Compare `np.repeat` against mistaken `np.tile` on head mapping, corrupted head indices, query head 1 output, and maximum absolute error.

$$
k_{\mathrm{repeat}}(h) = \left\lfloor \frac{h}{G} \right\rfloor, \qquad k_{\mathrm{tile}}(h) = h \bmod n_{\mathrm{kv}} \tag{S16-4}
$$

Here, $k_{\mathrm{repeat}}(h)$ and $k_{\mathrm{tile}}(h)$ denote the mapped KV head indices under each operator, $h \in \{0, \dots, 7\}$ denotes query head index, and $G = n_h / n_{\mathrm{kv}} = 4$ is the group size.

<details>
<summary>Worked Solution and Numerical Verification</summary>

`repeat` maps `[0,0,0,0,1,1,1,1]` (head 1 reads **`+1.0`**). `tile` interleaves `[0,1,0,1,0,1,0,1]`, silently corrupting **`[1, 3, 4, 6]`** (`4` heads, `50%`), flipping head 1 to **`-3.0`** with maximum error **`4.0`**.

</details>

**Common Pitfall**: Asserting only output tensor shape after KV expansion misses silent half-head group misassignment.

---

<a id="e16-05"></a>

### E16-05: Cross-Modal Attention-Head Localization (Audio-Sink, Retrieval, and Prior Heads)

**Type and Difficulty**: Role Classification Audit · ★☆☆☆ (Tier 1) | **CLI**: `python3 scripts/omni_lab.py run V3-E16-05 --trace`

**Problem**: Four heads score on `(audio_sink, acoustic_retrieval, text_prior)` as `L02H01 (0.88, 0.08, 0.04)`, `L14H07 (0.10, 0.82, 0.08)`, `L22H03 (0.05, 0.12, 0.83)`, and `L15H11 (0.12, 0.79, 0.09)`. Classify all four heads and extract the acoustic-retrieval set.

$$
\mathrm{Role}(h) = \arg\max_{c \in \{\mathrm{sink},\, \mathrm{retr},\, \mathrm{prior}\}} s_{h,c} \tag{S16-5}
$$

Here, $\mathrm{Role}(h)$ denotes the dominant functional role of head $h$, and $s_{h,c}$ denotes its probe score on role $c$.

<details>
<summary>Worked Solution and Numerical Verification</summary>

`L02H01` is `audio_sink`, `L22H03` is `text_prior`, and the middle-layer pair **`["L14H07", "L15H11"]`** (`2` heads) forms the `acoustic_retrieval` set.

</details>

**Common Pitfall**: Mistaking `Audio-Sink` heads that dump excess probability mass onto the first audio frame for content-bearing retrieval heads.

---

<a id="e16-06"></a>

### E16-06: Normalized Causal Activation-Patching Recovery and Bottleneck Layer Localization

**Type and Difficulty**: Causal Bottleneck Accounting · ★★☆☆ (Tier 2) | **CLI**: `python3 scripts/omni_lab.py run V3-E16-06 --trace`

**Problem**: Given clean score `4.2`, corrupted score `-1.8`, and patched scores `-1.2`, `2.7`, and `-0.9` at `L04`, `L14`, and `L26`, compute the span, each layer's normalized recovery, and the bottleneck layer exceeding `70%`.

$$
R(l) = \frac{m_{\mathrm{patch}}^{(l)} - m_{\mathrm{corrupt}}}{m_{\mathrm{clean}} - m_{\mathrm{corrupt}}} \tag{S16-6}
$$

Here, $R(l)$ denotes layer-$l$ normalized recovery, $m_{\mathrm{clean}}, m_{\mathrm{corrupt}}, m_{\mathrm{patch}}^{(l)}$ denote clean, corrupted, and patched outputs, and the span denominator equals $4.2 - (-1.8) = 6.0$.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Normalized recoveries equal `L04 =` **`0.10`**, `L14 =` **`0.75`**, and `L26 =` **`0.15`**, isolating middle layer **`L14`** above the `70%` threshold as the causal bottleneck.

</details>

**Common Pitfall**: Comparing raw patched scores without dividing by the clean-minus-corrupt span lets sample-specific logit scales distort layer rankings.

---

<a id="e16-07"></a>

### E16-07: Multi-Head Ablation Sensitivity Monotonicity and Minimal Sufficient Head Set

**Type and Difficulty**: Necessity Ablation Audit · ★★☆☆ (Tier 2) | **CLI**: `python3 scripts/omni_lab.py run V3-E16-07 --trace`

**Problem**: Ablating `k = [0, 1, 2, 4, 8]` retrieval heads yields accuracies `[0.90, 0.78, 0.61, 0.42, 0.31]`. Compute accuracy drops, verify monotonicity, and find the minimal head count triggering a $\ge 40\ \mathrm{pp}$ collapse.

$$
\Delta\mathrm{Acc}(k) = \mathrm{Acc}(0) - \mathrm{Acc}(k), \qquad k_{\min} = \min\bigl\{k \;\big|\; \Delta\mathrm{Acc}(k) \ge 0.40\bigr\} \tag{S16-7}
$$

Here, $\Delta\mathrm{Acc}(k)$ denotes accuracy drop after ablating $k$ heads, $\mathrm{Acc}(0) = 0.90$ is baseline accuracy, and $k_{\min}$ denotes the minimal head count crossing the `40 pp` collapse line.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Accuracy drops follow **`[0.00, 0.12, 0.29, 0.48, 0.59]`** with strict monotonicity, and the minimal sufficient set crossing `40 pp` contains **`4`** heads.

</details>

**Common Pitfall**: Running only single-head ablations lets backup heads compensate, masking the collective necessity of a retrieval head circuit.

---

<a id="e16-08"></a>

### E16-08: Comparing Three AudioSAE Sparse Activations (L1 Shrinkage vs. Top-1 vs. JumpReLU)

**Type and Difficulty**: Sparse Coding Comparison · ★★★☆ (Tier 3) | **CLI**: `python3 scripts/omni_lab.py run V3-E16-08 --trace`

**Problem**: For pre-activations $\mathbf{u} = [10.0, 0.5, -2.0]^\top$, compare $L_1$ ($\lambda_{L1} = 1.0$), Top-1, and JumpReLU ($\theta_{\mathrm{jmp}} = 1.0$) outputs, quantifying $L_1$ amplitude shrinkage bias.

$$
z_j^{(L1)} = \max(0,\, u_j - \lambda_{L1}), \qquad z_j^{(\mathrm{Jump})} = u_j \cdot \mathbb{I}(u_j > \theta_{\mathrm{jmp}}) \tag{S16-8}
$$

Here, $z_j^{(L1)}$ and $z_j^{(\mathrm{Jump})}$ denote $L_1$ soft-threshold and JumpReLU sparse activations, $u_j$ denotes pre-activation for atom $j$, $\lambda_{L1} = 1.0$ is the penalty weight, and $\theta_{\mathrm{jmp}} = 1.0$ is the hard gate threshold.

<details>
<summary>Worked Solution and Numerical Verification</summary>

$L_1$ outputs **`[9.0, 0.0, 0.0]`** (introducing a **`1.0`** amplitude shrinkage bias). Both Top-1 and JumpReLU preserve full magnitude at **`[10.0, 0.0, 0.0]`** with zero shrinkage.

</details>

**Common Pitfall**: Applying fixed Top-$K$ to silence-heavy audio forces pure silent frames to fire $K$ spurious latents.

---

<a id="e16-09"></a>

### E16-09: SARSteer SVD Orthogonal Projection Ablation and Zero Benign Drift Verification

**Type and Difficulty**: Orthogonal Projection and SVD Verification · ★★★☆ (Tier 3) | **CLI**: `python3 scripts/omni_lab.py run V3-E16-09 --trace`

**Problem**: For 3D anchor $\mathbf{v}_{\mathrm{ref}} = [0.8, 0.6, 0]^\top$ and $\mathbf{Q}_{\mathrm{safe}} = [1, 0, 0]^\top$, compute unit orthogonal vector $\mathbf{v}_\perp$ by hand, then verify high-dimensional SVD ($r = 12$) orthogonality and benign activation drift.

$$
\mathbf{v}_{\mathrm{raw}} = \mathbf{v}_{\mathrm{ref}} - \mathbf{Q}_{\mathrm{safe}}\bigl(\mathbf{Q}_{\mathrm{safe}}^\top \mathbf{v}_{\mathrm{ref}}\bigr), \qquad \mathbf{v}_\perp = \frac{\mathbf{v}_{\mathrm{raw}}}{\|\mathbf{v}_{\mathrm{raw}}\|_2} \tag{S16-9}
$$

Here, $\mathbf{v}_{\mathrm{ref}}$ denotes the raw refusal vector, $\mathbf{Q}_{\mathrm{safe}}$ denotes the safe-subspace orthonormal basis, $\mathbf{v}_{\mathrm{raw}}$ denotes the residual after subtracting its safe projection, and $\mathbf{v}_\perp$ denotes the unit orthogonal steering vector.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Subtracting `[0.8, 0, 0]` and normalizing gives **`[0.0, 1.0, 0.0]`**. In the high-dimensional $r = 12$ SVD check, both orthogonality error and benign activation drift stay $< 10^{-12}$, confirming zero benign drift.

</details>

**Common Pitfall**: Setting SVD truncation rank $r$ close to full hidden width projects away genuine refusal directions as well, disarming safety steering.

---

<a id="e16-10"></a>

### E16-10: Deep U-Shaped Cross-Modal Alignment Law and Linear CKA Trough Localization

**Type and Difficulty**: Cross-Modal Representation Analysis · ★★★☆ (Tier 3) | **CLI**: `python3 scripts/omni_lab.py run V3-E16-10 --trace`

**Problem**: Compute audio-text linear CKA and modality distance `1 - CKA` across 7 probe layers `L = [0, 4, 8, 12, 16, 20, 24]`, locating the U-curve trough layer.

$$
\mathrm{CKA}(\mathbf{X}, \mathbf{Y}) = \frac{\|\tilde{\mathbf{X}}^\top \tilde{\mathbf{Y}}\|_F^2}{\|\tilde{\mathbf{X}}^\top \tilde{\mathbf{X}}\|_F \,\|\tilde{\mathbf{Y}}^\top \tilde{\mathbf{Y}}\|_F}, \qquad d_{\mathrm{mod}}(l) = 1 - \mathrm{CKA}(l) \tag{S16-10}
$$

Here, $\mathrm{CKA}(\mathbf{X}, \mathbf{Y})$ denotes centered kernel alignment similarity, $\tilde{\mathbf{X}}$ and $\tilde{\mathbf{Y}}$ denote sample-centered audio and text activation matrices, and $d_{\mathrm{mod}}(l)$ denotes layer-$l$ cross-modal distance.

<details>
<summary>Worked Solution and Numerical Verification</summary>

| Layer | Linear CKA Similarity | Modality Distance `1 - CKA` |
| :--- | :---: | :---: |
| `L0 / L4 / L8` | `0.5141 / 0.7621 / 0.9361` | `0.4859 / 0.2379 / 0.0639` |
| **`L12` (Alignment Trough)** | **`0.9832`** | **`0.0168`** |
| `L16 / L20 / L24` | `0.9151 / 0.7355 / 0.5317` | `0.0849 / 0.2645 / 0.4683` |

Modality distance forms a classic U-shape bottoming out at interior layer **`L12`**, where semantic alignment peaks between acoustic shallow layers and output-specialized deep layers.

</details>

**Common Pitfall**: Computing linear CKA without centering representations along the sample axis inflates similarity via shared mean offsets.

---

<a id="e16-11"></a>

### E16-11: Sparse Autoencoder STE Gradient Pass-Through and Single-Feature Suppression

**Type and Difficulty**: Backpropagation and Forward Surgery · ★★★★ (Tier 4) | **CLI**: `python3 scripts/omni_lab.py run V3-E16-11 --trace`

**Problem**: Given $\mathbf{x} = [2.0, -1.0, 0.5, 1.5]^\top$, $\mathbf{W}_{\mathrm{dec}} = \mathbf{I}_4$, and JumpReLU threshold `1.0`, compute sparse activations $\mathbf{z}$, STE backpropagated gradients from an all-ones upstream vector, and the exact delta plus off-target crosstalk when suppressing feature `0` at $\gamma = 1.5$.

$$
\frac{\partial \mathcal{L}}{\partial u_j} \approx \frac{\partial \mathcal{L}}{\partial z_j}\cdot \mathbb{I}(z_j > 0), \qquad \tilde{\mathbf{x}} = \mathbf{x} - \gamma\,z_{j^*}\,\mathbf{d}_{j^*} \tag{S16-11}
$$

Here, $\mathcal{L}$ denotes training loss, $u_j$ and $z_j$ denote atom $j$'s pre-activation and sparse activation, $\mathbf{x}$ and $\tilde{\mathbf{x}}$ denote pre- and post-intervention residuals, $z_{j^*}$ denotes the target feature activation, $\mathbf{d}_{j^*}$ denotes its unit decoder atom, and $\gamma = 1.5$ is suppression strength.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Forward activations yield **`z = [2.0, 0.0, 0.0, 1.5]`** (`2` active features), and STE returns **`[1.0, 0.0, 0.0, 1.0]`**. Residual-preserving subtraction shifts feature 0 by $\Delta x_0 = -1.5 \times 2.0 =$ **`-3.0`** (`2.0 -> -1.0`) with strictly **`0.0`** crosstalk on the other three channels.

</details>

**Common Pitfall**: Flipping the minus sign to plus amplifies the hallucination instead of suppressing it, while replacing $\mathbf{x}$ with a lossy SAE reconstruction injects full-dimension noise.

---

## Supplementary Notes for End-of-Chapter Review Questions

<details>
<summary>Expand supplementary notes (parameter-sweep and standalone review hints)</summary>

- **`q-e16-01` (U-shaped re-emergence and selective-probe control)**: Middle layers of self-supervised speech encoders build speaker-invariant phonetic and semantic codes, depressing speaker separability; deep layers recover speaker traits to reconstruct masked spectrograms or timbre, producing the U-shape. Under $S_{\mathrm{sel}} = \mathrm{Acc}_{\mathrm{real}} - \mathrm{Acc}_{\mathrm{ctrl}}$, the MLP probe has only `88% - 76% = 12 pp` selectivity (memorization-heavy), whereas the ridge linear probe achieves `79% - 26% = 53 pp` and is far more trustworthy.
- **`q-e16-02` (Two `Logit Lens` failure modes and four head classes)**: If the siren token stays bottom-ranked across all layers with stubbornly high KL, front-end or shallow layers failed to extract the cue (`Audio-Sink` and shallow acoustic heads). If the siren token reaches Top-1 in middle layers but flips late, deep language priors hijacked the answer (middle acoustic-retrieval heads losing to deep text-prior heads).
- **`q-e16-03` (`L10`–`L13` causal patching calculation)**: The span denominator is $4.0 - (-2.0) = 6.0$. Absolute and normalized indirect effects plus marginal jumps are: `L10` $\mathrm{IE} = 0.60$ (`10.0%`); `L11` `1.20` (`20.0%`, $\Delta = +0.60 / +10.0\%$); **`L12`** **`4.80`** (**`80.0%`**, single-layer jump **`+3.60 / +60.0%`**); and `L13` `5.10` (`85.0%`, $\Delta = +0.30 / +5.0\%$), pinning **`L12`** as the causal hub.
- **`q-e16-04` (Why unit-norm decoder columns prevent $L_1$ collapse)**: Dropping $\|\mathbf{W}_{\mathrm{dec},:,j}\|_2 = 1$ lets any nonzero atom scale by $c > 1$ while shrinking $z_j$ to $z_j/c$; reconstruction $\mathbf{W}_{\mathrm{dec}}\mathbf{z}$ stays unchanged as the $L_1$ penalty vanishes like $1/c \to 0$. On 1D input $x = 10$, $L_1$ ($\lambda = 1$) shrinks to **`9.0`**, while Top-1 and JumpReLU ($\theta_{\mathrm{jmp}} = 1.0$) preserve **`10.0`**.
- **`q-e16-05` (STE rectangle kernel and `55%`-silence meeting streams)**: JumpReLU's indicator $\mathbb{I}(u > \theta)$ has zero derivative almost everywhere, so training uses a finite-width rectangle surrogate to update thresholds $\theta$. For meetings with `55%` silence, choose **JumpReLU AudioSAE**: it avoids shrinkage and permits $L_0 = 0$ on silent frames, unlike fixed Top-$K$.
- **`q-e16-06` (Residual-preserving identity and $\gamma$ bounds)**: Whenever $z_{j^*} = 0$, $\tilde{\mathbf{x}} = \mathbf{x} - \gamma\cdot 0\cdot \mathbf{d}_{j^*} \equiv \mathbf{x}$, ensuring zero distortion on clean speech. If $L_1$ shrinks a true `1.0` hallucination to `0.8`, the residual $1.0 - 0.8\gamma$ equals **`+0.20`** (under-clamped) at $\gamma = 1.0$, **`0.00`** (exact zero) at $\gamma = 1.25$, and **`-0.60`** (over-clamped artifact) at $\gamma = 2.0$. Script `r07` sets a fail-closed ceiling at $\gamma > 1.8$ to protect clean WER.
- **`q-e16-08` (Single-A800 hook VRAM and four release gates)**: An `8×`-expanded `AudioSAE` at $d = 2{,}048$ ($F = 16{,}384$) holds $2dF + F + d = 67{,}127{,}296$ parameters (`67.13 M`), occupying $67{,}127{,}296 \times 2 / 2^{20} \approx \mathbf{128.04\ \mathrm{MiB}}$ in BF16. Production rollout requires four bidirectional gates: (1) resource overhead (low VRAM and `< 1%` latency); (2) pathology suppression (`>= 60%–70%` hallucination drop); (3) benign fidelity (clean $|\Delta\mathrm{WER}| \le 0.1\ \mathrm{pp}$ and safe-subspace drift $< 10^{-10}$); and (4) fail-closed over-steering block ($\gamma > 1.8$).
- **`cap-16` (Joint zero-retrain forward-hook SOP)**: Assemble paired calibration sets for overnight hum hallucinations and urgent medical false refusals → use selective probes plus causal patching to isolate one hub layer → attach a JumpReLU `AudioSAE` ($\gamma \in [1.15, 1.25]$, hard-capped $\le 1.8$) for hallucination clamping alongside SVD-calibrated `SARSteer` ($\mathbf{Q}_{\mathrm{safe}}$ at chosen rank $r$) to eliminate emergency over-refusals → keep overhead near `128 MiB` (`d = 2048`) and `< 1%` latency, gated by the four bidirectional canary checks with instant rollback.

</details>
