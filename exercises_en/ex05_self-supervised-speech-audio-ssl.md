# Companion Solutions · Chapter 5 · Eight Families of Self-Supervised Speech and General Audio Representation Learning

🌐 [简体中文](../exercises/ex05_self-supervised-speech-audio-ssl.md) ｜ **English**

> This standalone companion workbook (Volume VII) collects all **11** registered zero-GPU exercises (`E05-01`–`E05-11`) for [Chapter 5 · Eight Families of Self-Supervised Speech and General Audio Representation Learning](../chapters_en/05_self-supervised-speech-audio-ssl.md). It covers deterministic `k-means++` clustering, wav2vec 2.0 contrastive and diversity objectives, HuBERT layer-wise purity evolution, CIF conservation and adapter budgets, high-temperature Softmax and asymmetric KL divergence, BEST-RQ unit-sphere geometry, and Dasheng MAE plus EAT multi-clone distillation compute accounting. All numbered equations use the dedicated solution namespace `S5-k`.
>
> - **Back to main chapter**: [Chapter 5 · Eight Families of Self-Supervised Speech and General Audio Representation Learning](../chapters_en/05_self-supervised-speech-audio-ssl.md)
> - **Batch verification command**: `python3 scripts/omni_lab.py run <cli_spec_id> --trace`

## Core Equations and Exercise Quick Reference

These 11 exercises progress from offline clustering and contrastive objectives to masked prediction, layer-wise evolution, distillation temperature and KL asymmetry, random projection quantization, and high-mask MAE plus multi-clone distillation. We begin with the paired contrastive InfoNCE and batch-entropy codebook diversity losses:

$$
\mathcal{L}_m = -\ln\frac{\exp\bigl(\operatorname{sim}(\mathbf{c}_t,\mathbf{q}_t)/\kappa\bigr)}{\exp\bigl(\operatorname{sim}(\mathbf{c}_t,\mathbf{q}_t)/\kappa\bigr) + \sum_{j=1}^{N_{\mathrm{neg}}}\exp\bigl(\operatorname{sim}(\mathbf{c}_t,\tilde{\mathbf{q}}_j)/\kappa\bigr)}, \qquad
\mathcal{L}_d = 1 - \frac{\exp\bigl(H(\bar{\mathbf{p}})\bigr)}{V}
\tag{S5-1}
$$

Here, $\mathbf{c}_t$ denotes the masked-position context vector, $\mathbf{q}_t$ and $\tilde{\mathbf{q}}_j$ denote the positive and $N_{\mathrm{neg}}$ negative quantized vectors, $\kappa$ is the contrastive temperature, $H(\bar{\mathbf{p}}) = -\sum_{v=1}^{V}\bar{p}_v\ln\bar{p}_v$ is the Shannon entropy of the batch-averaged codebook distribution, and $V$ is the codebook size.

| Exercise | Tier and Type | Core Topic | CLI Replay ID |
|---|---|---|---|
| [`E05-01`](#e05-01) | `T3` Lab · Clustering | Deterministic k-means++ inertia monotonicity and vowel purity | `E02-09` |
| [`E05-02`](#e05-02) | `T3` Lab · Derivation | wav2vec 2.0 masked InfoNCE and orthogonal degenerate limit | `E02-10` |
| [`E05-03`](#e05-03) | `T3` Lab · Probe | HuBERT masked cross-entropy and early/mid/top layer purity | `E02-11` |
| [`E05-04`](#e05-04) | `T4` System · Trace | CIF adaptive silence skipping and exact weight conservation | `E02-14` |
| [`E05-05`](#e05-05) | `T4` System · Budget | 10-minute audio compute and KV-cache ledger across adapters | `E02-16` |
| [`E05-06`](#e05-06) | `T1` Warm-up · Derivation | Large-margin Softmax temperature scaling and fp16 overflow | `E00-02` |
| [`E05-07`](#e05-07) | `T1` Warm-up · Derivation | Forward vs. reverse KL divergence asymmetry on sharp targets | `E00-03` |
| [`E05-08`](#e05-08) | `T2` Derivation · Closed form | wav2vec 2.0 batch-entropy codebook diversity closed form | `V3-E05-08` |
| [`E05-09`](#e05-09) | `T2` Derivation · Geometry | BEST-RQ unit-sphere L2 cosine nearest-neighbor invariance | `V3-E05-09` |
| [`E05-10`](#e05-10) | `T3` Lab · Budget | Dasheng 64 × 4 1D patchification and 75% MAE speedup | `V3-E05-10` |
| [`E05-11`](#e05-11) | `T3` Lab · Budget | EAT M=16 multi-clone distillation teacher amortization | `V3-E05-11` |

### Chapter-End Thought Exercises ↔ Companion CLI Solutions

| Chapter Prompt | Core Topic in Main Text | Matching CLI Solution | Coverage Note |
|---|---|---|---|
| [`q-e05-01`](../chapters_en/05_self-supervised-speech-audio-ssl.md#q-e05-01) | Gumbel-Softmax diversity loss ($V=8$) and dead-code gradients | [`E05-08`](#e05-08) | CLI uses $V=4$; end notes recompute $V=8$ and derive gradients |
| [`q-e05-02`](../chapters_en/05_self-supervised-speech-audio-ssl.md#q-e05-02) | HuBERT low-temperature cosine head ($K=500$) and $\alpha=1$ | End notes below | Standalone from CLI (see also [`E05-03`](#e05-03)); exact math below |
| [`q-e05-03`](../chapters_en/05_self-supervised-speech-audio-ssl.md#q-e05-03) | WavLM overlap SNR scaling and GRPB gating bounds | End notes below | Standalone from CLI; max duration, $\gamma_{\mathrm{mix}}$, and gates below |
| [`q-e05-04`](../chapters_en/05_self-supervised-speech-audio-ssl.md#q-e05-04) | BEST-RQ unit-sphere geometry and unnormalized skew counterexample | [`E05-09`](#e05-09) | End notes detail the `+5.0` mean-shift skew failure |
| [`q-e05-05`](../chapters_en/05_self-supervised-speech-audio-ssl.md#q-e05-05) | `30 s` Dasheng 1D patches vs. BEATs and EAT $M \in \{1,4,16\}$ | [`E05-10`](#e05-10), [`E05-11`](#e05-11) | CLI uses `10 s`; end notes complete `30 s` and three $M$ tiers |
| [`q-e05-06`](../chapters_en/05_self-supervised-speech-audio-ssl.md#q-e05-06) | Edge dual frozen-encoder selection and layer-fusion design | End notes below | Standalone from CLI; encoder pairing and acceptance tests below |

---

<a id="e05-01"></a>

### E05-01: Deterministic `k-means++` Inertia Monotonicity and Four-Vowel Purity

- **Type / Difficulty**: Offline clustering lab (`T3` Lab)
- **Replay command**: `python3 scripts/omni_lab.py run E02-09 --trace`

**Problem**: Run `k-means++` initialization and Lloyd iteration ($K = 4$, seed `2026`) on an `80 × 40` four-vowel Log-Mel spectrogram. Verify iteration count to convergence, monotonic decrease of within-cluster sum-of-squares inertia, and majority-vote vowel cluster purity.

<details><summary>Show reference solution and numerical check</summary>

1. **Lloyd monotonicity guarantee**: The assignment step minimizes squared Euclidean distance for fixed centroids, and the update step replaces each centroid with its cluster mean to minimize within-cluster variance. Alternating both steps guarantees that inertia $J = \sum_i \|\mathbf{x}_i - \boldsymbol{\mu}_{c(i)}\|_2^2$ is strictly non-increasing.
2. **Numerical verification**: Convergence finishes in just `3` iterations, inertia drops monotonically from `19,467.87` to `7,392.66` (`monotone_nonincreasing = True`), and majority-vote purity against ground-truth vowels reaches `0.70` (`70%`). This reproduces HuBERT's first-iteration mechanism of extracting coarse phonetic pseudo-labels from classical acoustic features.

</details>

> **Common pitfall**: First-round `k-means` on raw MFCC or Mel spectra inevitably mixes speaker channel traits into clusters (~`70%` purity). HuBERT pushes phonetic purity near perfection only by re-clustering intermediate Transformer layers in iteration 2.

---

<a id="e05-02"></a>

### E05-02: wav2vec 2.0 Masked Contrastive InfoNCE and Orthogonal Degenerate Limit

- **Type / Difficulty**: Contrastive loss hand calculation and verification (`T3` Lab)
- **Replay command**: `python3 scripts/omni_lab.py run E02-10 --trace`

**Problem**: Using Eq. `(S5-1)` with $N_{\mathrm{neg}} = 3$ negatives and temperature $\kappa = 0.1$, compute the contrastive loss in `nats` for two configurations: (1) perfect alignment (positive cosine `1.0`, all `3` negatives `0.0`); (2) full orthogonality (all cosines `0.0`), verifying its deviation from the theoretical chance floor $\ln(1 + N_{\mathrm{neg}})$.

$$
\mathcal{L}_{\mathrm{align}} = -\ln\frac{e^{10}}{e^{10} + 3 e^0} = \ln(1 + 3 e^{-10}) \approx 0.000136\ \mathrm{nats}
\tag{S5-2}
$$

Here, $e^{-10} \approx 4.540 \times 10^{-5}$, so the positive numerator dominates and drives the loss near zero.

<details><summary>Show reference solution and numerical check</summary>

1. **Perfectly aligned configuration**: Dividing cosine similarities by $\kappa = 0.1$ produces logits `(10, 0, 0, 0)`; substituting into Eq. `(S5-1)` yields Eq. `(S5-2)`.
2. **Orthogonal degenerate limit**: All logits equal `0`, reducing the loss to $-\ln(1/4) = \ln 4 \approx 1.386294\ \mathrm{nats}$, matching $\ln(1 + N_{\mathrm{neg}})$ with exactly `0.0` error.

</details>

> **Common pitfall**: If wav2vec 2.0 contrastive loss stalls near $\ln(1 + N_{\mathrm{neg}})$, representations have collapsed to random guessing. Check learning-rate warmup, temperature scaling, and negative-sampling scope immediately.

---

<a id="e05-03"></a>

### E05-03: HuBERT Masked Cross-Entropy and Early/Mid/Top Layer Purity Evolution

- **Type / Difficulty**: Layer-wise representation probe (`T3` Lab)
- **Replay command**: `python3 scripts/omni_lab.py run E02-11 --trace`

**Problem**: Construct controlled orthogonal synthetic features ($T = 64$ frames, `4` phonemes × `4` speakers; early speaker weight `0.85`, mid phoneme weight `0.85`, top phoneme weight `0.65`). Evaluate HuBERT's low-temperature ($T_{\mathrm{hub}} = 0.1$) cosine masked cross-entropy over `32` masked even frames in the mid layer, and compare `K = 4` phoneme versus speaker cluster purity across early, mid, and top layers.

<details><summary>Show reference solution and numerical check</summary>

1. **Masked cross-entropy check**: Across the `32` masked mid-layer frames, context vectors align tightly with true phoneme prototypes; low temperature $T_{\mathrm{hub}} = 0.1$ amplifies cosine margins by `10×`, driving mean masked cross-entropy down to `0.0111 nats`.
2. **Three-tier layer evolution**:

| Network Depth | Phoneme Purity | Speaker Purity | Primary Representation Role |
|---|---|---|---|
| Early (`Early`) | `0.2500` | `1.0000` | Strongly preserves speaker timbre and channel cues |
| Middle (`Mid`) | `1.0000` | `0.2500` | Strips timbre variance; peaks in phonetic semantics |
| Top (`Top`) | `0.7969` | `0.390625` | Re-specializes toward local mask targets; purity dips |

</details>

> **Common pitfall**: Never extract only the final layer from a frozen SSL encoder. Speaker verification favors shallow-to-mid layers, ASR favors mid-to-upper layers, and a learnable weighted sum over all layers is the safest universal default.

---

<a id="e05-04"></a>

### E05-04: CIF Adaptive Silence Skipping and Exact Weight Conservation

- **Type / Difficulty**: Sequence-alignment hand trace (`T4` System)
- **Replay command**: `python3 scripts/omni_lab.py run E02-14 --trace`

**Problem**: Given a `T' = 10` frame CIF weight sequence $\boldsymbol{\alpha} = [0.05, 0.05, 0.05, 0.40, 0.50, 0.30, 0.05, 0.05, 0.60, 0.70]$ and firing threshold $\beta_{\mathrm{cif}} = 1.0$, trace the cumulative weight frame by frame to find total weight, emitted token count, trigger indices, tail remainder, and conservation error.

$$
\tilde{L}\,\beta_{\mathrm{cif}} + a_{\mathrm{rem}} = \sum_{t=0}^{T'-1} \alpha_t
\tag{S5-3}
$$

Here, $\tilde{L}$ denotes the number of emitted tokens and $a_{\mathrm{rem}} \in [0, \beta_{\mathrm{cif}})$ denotes the residual weight at the final frame.

<details><summary>Show reference solution and numerical check</summary>

1. **Accumulation and conservation law**: Whenever $a + \alpha_t \ge \beta_{\mathrm{cif}}$, CIF fires a token and carries the excess $\alpha_{t,2} = a + \alpha_t - \beta_{\mathrm{cif}}$ forward into the next integration step; at sequence end, total mass satisfies Eq. `(S5-3)`.
2. **Frame-by-frame trace**:
    - `t = 0–2` (low-weight silence): accumulates `0.05 -> 0.10 -> 0.15`.
    - `t = 3` (`+0.40`): reaches `0.55`.
    - `t = 4` (`+0.50`): hits `1.05 >= 1.0`, firing token 1 at index `4` with carryover `0.05`.
    - `t = 5–7` (`+0.30, +0.05, +0.05`): builds `0.35 -> 0.40 -> 0.45`.
    - `t = 8` (`+0.60`): hits `1.05 >= 1.0`, firing token 2 at index `8` with carryover `0.05`.
    - `t = 9` (`+0.70`): ends with residual `0.75`.
   Summary: total weight `2.75`, $\tilde{L} = 2$ emitted tokens at indices `[4, 8]`, tail remainder `0.75`, satisfying $2 \times 1.0 + 0.75 = 2.75$ with `0.0` conservation error.

</details>

> **Common pitfall**: Even a tiny positive weight bias during silence (such as `0.01` per frame) accumulates across `500` frames (`10 s`) to fire hallucinated tokens. Production CIF deployments must be paired with an upstream VAD gate.

---

<a id="e05-05"></a>

### E05-05: 10-Minute Audio Compute and KV-Cache Ledger Across Five Adapters

- **Type / Difficulty**: Long-audio system accounting (`T4` System)
- **Replay command**: `python3 scripts/omni_lab.py run E02-16 --trace`

**Problem**: A `10 min` (`600 s`) clip passes through a `50 Hz` SSL encoder alongside $L_{\mathrm{txt}} = 128$ text tokens into a `32`-layer GQA LLM ($H_{\mathrm{kv}} = 8, d_h = 128$, FP16, `128 KiB = 0.125 MiB` KV per token). Compare audio token counts, attention-pair reduction ratios, and backbone self-attention KV VRAM (`MiB`) across raw `50 Hz`, `4×` MLP (`12.5 Hz`), windowed Q-Former (`W=17, N_q=1`), and external gated cross-attention (`12.5 Hz`).

<details><summary>Show reference solution and numerical check</summary>

| Adapter Architecture | Audio Tokens | Backbone Length / Mechanism | Attention Cut | Self-Attn KV (`MiB`) |
|---|---|---|---|---|
| Raw `50 Hz` (baseline) | `30,000` | `30,128` (prefix self-attn) | `1.0×` | `3,766.0` |
| `4×` MLP (`12.5 Hz`) | `7,500` | `7,628` (prefix self-attn) | `15.6×` | `953.5` |
| Windowed Q-Former (`W=17`) | `1,765` | `1,893` (prefix self-attn) | `253.3×` | `236.6` |
| Gated XATTN (external `12.5 Hz`) | `7,500` (external) | Self `128` + Cross `128 × 7500` | `929.7×` | `16.0` |

Raw `50 Hz` requires $30{,}128^2 \approx 9.077 \times 10^8$ attention pairs and `3,766.0 MiB` of KV cache. Dropping to `12.5 Hz` via a `4×` MLP cuts KV to `953.5 MiB` and pairs by `15.6×`, while external gated XATTN pins self-attention KV to the pure-text footprint $128 \times 0.125 = 16.0\ \mathrm{MiB}$ and cuts total pairs by `929.7×`.

</details>

> **Common pitfall**: External cross-attention offers unmatched KV efficiency on ultra-long audio, but because audio tokens stay outside the text self-attention stream, deep multi-hop reasoning generally lags prefix-concatenated backbones.

---

<a id="e05-06"></a>

### E05-06: Large-Margin Softmax Temperature Scaling and `fp16` Overflow Guard

- **Type / Difficulty**: Numerical stability derivation (`T1` Warm-up)
- **Replay command**: `python3 scripts/omni_lab.py run E00-02 --trace`

**Problem**: Given three-class logits $\mathbf{z} = [4.0, 1.0, 0.0]^\top$ and ground truth $y = 0$, compute probability vector $\mathbf{p}$, cross-entropy $\mathcal{L}_{\mathrm{CE}}$, and perplexity $\mathrm{PPL}$ at $T_{\mathrm{temp}} = 1.0$ versus distillation temperature $T_{\mathrm{temp}} = 2.0$. Verify shift invariance under `+80.0`, and compare `float16` against `float32` when summing `70,000` ones.

$$
p_k(T_{\mathrm{temp}}) = \frac{\exp\bigl((z_k - m)/T_{\mathrm{temp}}\bigr)}{\sum_{j}\exp\bigl((z_j - m)/T_{\mathrm{temp}}\bigr)}, \qquad
\mathrm{PPL} = \exp(\mathcal{L}_{\mathrm{CE}}) = \frac{1}{p_y}
\tag{S5-4}
$$

Here, $T_{\mathrm{temp}} > 0$ denotes the distillation temperature and $p_y$ denotes the predicted probability of the true label.

<details><summary>Show reference solution and numerical check</summary>

1. **Shift-stabilized Softmax formula**: Subtracting $m = \max_k z_k = 4.0$ prevents exponential overflow before evaluating probabilities and perplexity via Eq. `(S5-4)`.
2. **Exact numerical verification**:
    - **Unit temperature ($T_{\mathrm{temp}} = 1.0$)**: shifted logits `[0, -3, -4]`, partition sum $Z_1 = 1 + e^{-3} + e^{-4} \approx 1.068103$, probabilities `[0.936240, 0.046613, 0.017148]`, cross-entropy `0.065884 nats`, `PPL = 1.068103`.
    - **High temperature ($T_{\mathrm{temp}} = 2.0$)**: scaled logits `[0, -1.5, -2.0]`, partition sum $Z_2 = 1 + e^{-1.5} + e^{-2} \approx 1.358465$, softened probabilities `[0.736125, 0.164252, 0.099624]`, cross-entropy `0.306356 nats`, `PPL = 1.358465`.
    - **Overflow and precision check**: shifting by `+80.0` in `float64` changes probabilities by strictly `0.0`. Summing `70,000` ones breaches the `65,504` ceiling of `float16` (`inf`, `fp16_sum_overflow = True`), whereas `float32` returns exactly `70,000.0`.

</details>

> **Common pitfall**: Higher teacher temperatures expose dark-knowledge runner-up probabilities during SSL distillation, but Softmax and long-sequence loss reductions must always execute in `float32` with max subtraction.

---

<a id="e05-07"></a>

### E05-07: Forward vs. Reverse KL Divergence Asymmetry on Sharp Distributions

- **Type / Difficulty**: Information-theory hand calculation (`T1` Warm-up)
- **Replay command**: `python3 scripts/omni_lab.py run E00-03 --trace`

**Problem**: Given a sharp target distribution $\mathbf{p} = [0.90, 0.10]^\top$ and a uniform approximation $\mathbf{q} = [0.50, 0.50]^\top$, compute forward divergence $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q})$ and reverse divergence $D_{\mathrm{KL}}(\mathbf{q}\parallel\mathbf{p})$ in `nats`.

$$
D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q}) = \sum_i p_i \ln\frac{p_i}{q_i}, \qquad
D_{\mathrm{KL}}(\mathbf{q}\parallel\mathbf{p}) = \sum_i q_i \ln\frac{q_i}{p_i}
\tag{S5-5}
$$

Here, forward KL weights log-ratios by the target $\mathbf{p}$, whereas reverse KL weights them by the approximation $\mathbf{q}$.

<details><summary>Show reference solution and numerical check</summary>

1. **Divergence evaluation**: Substitute $\mathbf{p} = [0.90, 0.10]^\top$ and $\mathbf{q} = [0.50, 0.50]^\top$ into Eq. `(S5-5)`.
2. **Numerical check**:
    - **Forward KL**: $0.90\ln(0.90/0.50) + 0.10\ln(0.10/0.50) = 0.90\ln 1.8 - 0.10\ln 5 \approx 0.368064\ \mathrm{nats}$.
    - **Reverse KL**: $0.50\ln(0.50/0.90) + 0.50\ln(0.50/0.10) = 0.50\ln(25/9) \approx 0.510826\ \mathrm{nats}$.
   The gap exceeds `0.14 nats`: forward KL is mean-seeking (covering all support), while reverse KL is mode-seeking (penalizing probability placed on low-density tails).

</details>

> **Common pitfall**: Swapping forward and reverse KL in distillation or RL policy regularization flips optimization dynamics completely—driving a student either to smear across modes or to collapse onto a single peak.

---

<a id="e05-08"></a>

### E05-08: wav2vec 2.0 Batch-Entropy Codebook Diversity Penalty Closed Form

- **Type / Difficulty**: Entropy closed-form derivation (`T2` Derivation)
- **Replay command**: `python3 scripts/omni_lab.py run V3-E05-08 --trace`

**Problem**: For a single codebook group ($G = 1, V = 4$), evaluate the diversity penalty $\mathcal{L}_d = 1 - \exp(H(\bar{\mathbf{p}})) / V$ from Eq. `(S5-1)` on three batch-averaged usage profiles: (1) uniform `[0.25, 0.25, 0.25, 0.25]`; (2) half-collapsed `[0.5, 0.5, 0.0, 0.0]`; (3) single-code collapse `[1.0, 0.0, 0.0, 0.0]`. Verify strict monotonicity with collapse severity.

<details><summary>Show reference solution and numerical check</summary>

1. **Perplexity ratio calculation**: Because $\exp(H(\bar{\mathbf{p}}))$ equals the effective number of active codewords (perplexity):
    - **Uniform**: $H = \ln 4 \Rightarrow \exp(H) = 4 \Rightarrow \mathcal{L}_d = 1 - 4/4 = 0.0$.
    - **Half-collapsed (`2` active codes)**: $H = \ln 2 \Rightarrow \exp(H) = 2 \Rightarrow \mathcal{L}_d = 1 - 2/4 = 0.5$.
    - **Single-code collapse (`1` active code)**: $H = 0 \Rightarrow \exp(H) = 1 \Rightarrow \mathcal{L}_d = 1 - 1/4 = 0.75$.
2. **Monotonicity verification**: $0.0 < 0.5 < 0.75$ rises strictly as utilization drops, applying stronger recovery pressure to dormant codes.

</details>

> **Common pitfall**: Always average probabilities across the batch to form $\bar{\mathbf{p}}$ before computing entropy. Taking average per-frame entropy penalizes sharp single-frame selections, whereas the goal is uniform global utilization across the batch.

---

<a id="e05-09"></a>

### E05-09: BEST-RQ Unit-Sphere $L_2$-Normalized Cosine Nearest-Neighbor Invariance

- **Type / Difficulty**: Geometric proof and lab (`T2` Derivation)
- **Replay command**: `python3 scripts/omni_lab.py run V3-E05-09 --trace`

**Problem**: Instantiate a frozen BEST-RQ random quantizer (`n_frames = 16, d_in = 12, d_proj = 8, V = 32`, seed `509`). Scale inputs by `10×` and `0.01×`, proving and verifying that unit-sphere $L_2$-normalized nearest-neighbor codeword assignments suffer strictly `0` index flips.

$$
\frac{(\lambda\mathbf{x})\mathbf{A}}{\|(\lambda\mathbf{x})\mathbf{A}\|_2} = \frac{\lambda(\mathbf{x}\mathbf{A})}{\lambda\|\mathbf{x}\mathbf{A}\|_2} = \hat{\mathbf{z}}, \qquad
\|\hat{\mathbf{z}} - \hat{\mathbf{c}}_v\|_2^2 = 2 - 2\,\hat{\mathbf{z}}^\top \hat{\mathbf{c}}_v
\tag{S5-6}
$$

Here, $\hat{\mathbf{z}}$ and $\hat{\mathbf{c}}_v$ denote the normalized projection vector and the $v$-th frozen unit codeword.

<details><summary>Show reference solution and numerical check</summary>

1. **Unit-sphere invariance proof**: For any positive scalar $\lambda > 0$, linear projection obeys $(\lambda\mathbf{x})\mathbf{A} = \lambda(\mathbf{x}\mathbf{A})$, so $L_2$ normalization cancels $\lambda$ identically as shown in Eq. `(S5-6)`. Minimizing Euclidean distance on the unit hypersphere is strictly equivalent to maximizing cosine similarity and is invariant to positive amplitude scaling.
2. **Experimental check**: The baseline first `8` quantized indices are `[9, 16, 27, 13, 9, 12, 3, 18]`. Both `10×` amplification and `0.01×` attenuation produce `0` mismatches across all `16` frames (`exact_scale_invariant = True`).

</details>

> **Common pitfall**: BEST-RQ is immune to multiplicative gain changes, but not to non-zero additive mean shifts. Skipping zero-mean, unit-variance normalization pushes all frames into one orthant and skews the frozen codebook heavily.

---

<a id="e05-10"></a>

### E05-10: Dasheng `64 × 4` 1D Patchification and `75%` MAE Visible-Frame Speedup

- **Type / Difficulty**: SSL pretraining compute budget (`T3` Lab)
- **Replay command**: `python3 scripts/omni_lab.py run V3-E05-10 --trace`

**Problem**: A `10.0 s` general-audio clip produces `1,000` frames of `64`-dim Mel spectra at `100 Hz`. Dasheng applies full-frequency `64 × 4` 1D temporal patching and `75%` MAE masking, passing only visible patches to the heavy encoder. Compute total patches, patch rate, visible count, masked count, and the theoretical quadratic self-attention speedup.

$$
\mathrm{Speedup}_{\mathrm{MAE}} = \left(\frac{N_{\mathrm{patch}}}{N_{\mathrm{vis}}}\right)^2 = \left(\frac{250}{62}\right)^2 \approx 16.2591\times
\tag{S5-7}
$$

Here, $N_{\mathrm{patch}}$ denotes full-sequence patches and $N_{\mathrm{vis}}$ denotes visible patches processed by the encoder.

<details><summary>Show reference solution and numerical check</summary>

1. **Patching and visibility accounting**:
    - Each `64 × 4` 1D patch packs all `64` frequency bins across `4` time frames, yielding $N_{\mathrm{patch}} = 1{,}000 / 4 = 250$ patches at `25.0 Hz`.
    - At `75%` masking, visible patches equal $N_{\mathrm{vis}} = \lfloor 250 \times (1 - 0.75) \rfloor = 62$, leaving `188` masked patches.
2. **Quadratic attention speedup**: By Eq. `(S5-7)`, retaining just one quarter of patches cuts quadratic encoder attention by over `16×`, making billion-parameter audio SSL practical.

</details>

> **Common pitfall**: High MAE masking is essential for representation quality, not just speed. Below `50%` masking, a lightweight decoder can cheat by interpolating adjacent visible patches, leaving the encoder semantically shallow.

---

<a id="e05-11"></a>

### E05-11: EAT `M = 16` Multi-Clone Distillation Teacher Amortization Budget

- **Type / Difficulty**: Distillation throughput modeling (`T3` Lab)
- **Replay command**: `python3 scripts/omni_lab.py run V3-E05-11 --trace`

**Problem**: In EAT self-distillation, one full-sequence EMA teacher forward pass costs `1.0` unit, while each student view at `80%` masking keeps `20%` visible patches (cost `0.20` per view). Compare single-view distillation ($M = 1$) against `Clone Factor` $M = 16$ in amortized teacher cost per student view and teacher share of total forward compute.

$$
c_{\mathrm{teacher/clone}}(M) = \frac{C_T}{M}, \qquad
\rho_T(M) = \frac{C_T}{C_T + M\,C_S}
\tag{S5-8}
$$

Here, $C_T = 1.0$ denotes one full-sequence teacher forward cost, $C_S = 0.20$ denotes one masked student-view forward cost, and $M$ is the number of student clones sharing a single teacher pass.

<details><summary>Show reference solution and numerical check</summary>

1. **Multi-clone amortization model**: Evaluate amortized teacher cost and teacher share via Eq. `(S5-8)` for $M = 1$ and $M = 16$.
2. **Numerical comparison and CLI check**:
    - **Single-view baseline ($M = 1$)**: teacher share is $1.0 / (1.0 + 0.20) = 0.833333$ (over `83%` of compute spent on gradient-free teacher inference).
    - **EAT multi-clone ($M = 16$)**: amortized teacher cost drops `16×` to $1/16 = 0.0625$ per view, and teacher share falls to $1.0 / (1.0 + 16 \times 0.20) = 1 / 4.2 \approx 0.238095$ (`23.81%`), redirecting over `76%` of compute to gradient-bearing student updates.

</details>

> **Common pitfall**: Multi-clone distillation sharply reduces gradient variance and teacher overhead, but all clones share one source utterance's global acoustics; large-batch training still needs enough distinct clips to preserve batch diversity.

---

## Chapter-End Thought-Exercise Notes

This section covers extended-parameter and standalone prompts from [Chapter 5 §5.6.2](../chapters_en/05_self-supervised-speech-audio-ssl.md#sec-5-6-2).

- **[`q-e05-01`](../chapters_en/05_self-supervised-speech-audio-ssl.md#q-e05-01) ($G=1, V=8$ Diversity Loss and Dead-Code Recovery Gradient)**:
  <details><summary>Show supplementary notes and arithmetic</summary>

  1. **Three usage distributions** (comparing chapter Eq. `5-1` negative entropy $\mathcal{L}_d = \frac{1}{V}\sum_v \bar{p}_v\ln\bar{p}_v = -H/V$ against Eq. `S5-1` perplexity form $1 - e^H/V$):
     - **Uniform** (`1/8` each): $H = \ln 8 \approx 2.0794\ \mathrm{nats}$; Eq. `(5-1)` gives `-0.2599`, Eq. `(S5-1)` gives `0.0000`.
     - **Half-dead** (`1/4` on four codes): $H = \ln 4 \approx 1.3863\ \mathrm{nats}$; Eq. `(5-1)` gives `-0.1733`, Eq. `(S5-1)` gives `0.5000`.
     - **Single-code collapse** (`[1, 0, ..., 0]`): $H = 0.0000\ \mathrm{nats}$; Eq. `(5-1)` gives `0.0000`, Eq. `(S5-1)` gives `0.8750`.
  2. **Dead-code gradient mechanism**: Differentiating Eq. `(5-1)` gives $\partial\mathcal{L}_d / \partial\bar{p}_v = (1 + \ln\bar{p}_v)/V$. As a dormant code approaches $\bar{p}_v \to 0^+$, $\ln\bar{p}_v \to -\infty$, so gradient descent ($-\partial\mathcal{L}_d / \partial\bar{p}_v \to +\infty$) exerts a powerful upward pull that revives unused codes.

  </details>

- **[`q-e05-02`](../chapters_en/05_self-supervised-speech-audio-ssl.md#q-e05-02) (HuBERT $K=500$ Low-Temperature Cosine Head and $\alpha = 1$ Rationale)**:
  <details><summary>Show supplementary notes and arithmetic</summary>

  1. **Two-temperature arithmetic**: With true-class cosine `+0.8` and `499` wrong classes at `0.0`:
     - **Unit temperature ($T_{\mathrm{hub}} = 1.0$)**: numerator $e^{0.8} \approx 2.2255$, probability $2.2255 / (2.2255 + 499) \approx \mathbf{0.004440}$, cross-entropy **`5.4171 nats`** (barely below random chance $\ln 500 = 6.2146$).
     - **Low temperature ($T_{\mathrm{hub}} = 0.1$)**: numerator $e^{8.0} \approx 2{,}980.96$, probability $2{,}980.96 / (2{,}980.96 + 499) \approx \mathbf{0.856607}$, cross-entropy **`0.1548 nats`**.

  2. **Why $\alpha = 0.5$ degrades representations**: Backpropagating cross-entropy on unmasked frames lets shallow layers copy local acoustic features straight to the classifier head, bypassing long-range contextual reasoning and weakening downstream speech semantics.

  </details>

- **[`q-e05-03`](../chapters_en/05_self-supervised-speech-audio-ssl.md#q-e05-03) (WavLM Overlap SNR Scaling and GRPB Gate Evaluation)**:
  <details><summary>Show supplementary notes and arithmetic</summary>

  1. **Overlap cap and amplitude scaling**: An `8 s` primary utterance requires overlap ratio $\rho_{\mathrm{ovl}} < 0.5$, capping legal interferer length strictly **`< 4.0 s`**. Targeting `3 dB` SNR requires $20\log_{10}(\mathrm{RMS}_{\mathrm{main}} / (\gamma_{\mathrm{mix}}\mathrm{RMS}_{\mathrm{int}})) = 3$, giving $\gamma_{\mathrm{mix}} = (0.20 / 0.10)\times 10^{-3/20} \approx \mathbf{1.4159}$.
  2. **GRPB three-state gate values**: Evaluating Eq. `(5-3)` with $d_{i-j} = -1.5, \omega_{\mathrm{grpb}} = -0.4$:
     - Both open `(1, 1)`: $\tilde{r} = (-0.4)(1)(-1.5) = +0.60$, $r^{\mathrm{gated}} = -1.5 + 1\times(-1.5) + 0 = \mathbf{-3.00}$.
     - Both closed `(0, 0)`: $\tilde{r} = 0$, $r^{\mathrm{gated}} = \mathbf{-1.50}$ (reverts to static bias).
     - Reset gate only `(0, 1)`: $\tilde{r} = +0.60$, $r^{\mathrm{gated}} = -1.5 + 0 + 1\times 0.60 = \mathbf{-0.90}$.

  </details>

- **[`q-e05-04`](../chapters_en/05_self-supervised-speech-audio-ssl.md#q-e05-04) (BEST-RQ Unnormalized `+5.0` Mean-Shift Counterexample)**:
  <details><summary>Show supplementary notes</summary>

  Although Eq. `(S5-6)` guarantees positive scale invariance, it is not invariant to additive offset $\mathbf{x} + 5\mathbf{1}$. Shifting `10,000` frames to mean `+5.0` and std `0.2` collapses projected unit vectors into a narrow cone around $\mathbf{A}\mathbf{1} / \|\mathbf{A}\mathbf{1}\|_2$, slashing active codebook coverage from nearly `100%` to a handful of hot codes and collapsing entropy. Always apply per-feature zero-mean, unit-variance normalization before BEST-RQ projection.

  </details>

- **[`q-e05-05`](../chapters_en/05_self-supervised-speech-audio-ssl.md#q-e05-05) (`30 s` Dasheng vs. BEATs Patch Counts and EAT Three-Tier Cloning)**:
  <details><summary>Show supplementary notes and arithmetic</summary>

  1. **Patch counts (`30 s = 3,000` frames at `100 Hz`)**: BEATs tiles `128 × 3,000` with `16 × 16` 2D patches, producing `8 × 187 = 1,496` patches (or `8 × 188 = 1,504` if padded to `3,008` frames). Dasheng tiles `64 × 4` full-band 1D patches for only $3{,}000 / 4 = \mathbf{750}$ patches (~`2×` fewer).
  2. **Dasheng speedup and EAT teacher share**: Keeping `25%` visible patches (`187`) yields $(750 / 187)^2 \approx \mathbf{16.09\times}$ quadratic attention reduction (ideal `16×`). In EAT at `80%` masking, teacher compute share $1 / (1 + 0.2 M)$ drops across $M = 1, 4, 16$ from **`83.33%`** to **`55.56%`** to **`23.81%`**.

  </details>

- **[`q-e05-06`](../chapters_en/05_self-supervised-speech-audio-ssl.md#q-e05-06) (Edge Dual Frozen-Encoder Architecture and Falsifiable Acceptance Tests)**:
  <details><summary>Show supplementary notes</summary>

  Pair **Branch 1: `WavLM`** (overlap-denoising pretraining covering far-field multi-speaker Mandarin ASR and speaker verification) with **Branch 2: `Dasheng` (or `EAT` / `OpenBEATs`)** (full-band general-audio pretraining covering fire alarms and breaking glass). Following §5.5.1 and Eq. `(5-9)`, attach `LayerNorm`-guarded learnable layer-fusion weights per task: speaker verification should concentrate on shallow `WavLM` layers (`1–4`), ASR on mid-upper layers (`7–10`), and safety alerts on full-band `Dasheng` features. Falsifiable acceptance test: under identical hardware and parameter budgets, replace learned layer fusion with top-layer-only extraction—if speaker verification EER degrades by `> 1.0` percentage point and alarm recall drops, the top-layer-only shortcut is falsified.

  </details>
