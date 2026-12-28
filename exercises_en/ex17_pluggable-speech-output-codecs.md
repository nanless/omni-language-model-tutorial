# Standalone Solutions · Chapter 17 · Pluggable Streaming Speech Output Interfaces and Neural Audio Codec Foundations

🌐 [简体中文](../exercises/ex17_pluggable-speech-output-codecs.md) ｜ **English**

> This workbook provides standalone solutions for [Chapter 17 · Pluggable Streaming Speech Output Interfaces and Neural Audio Codec Foundations](../chapters_en/17_pluggable-speech-output-codecs.md). It covers all **12** zero-GPU exercises (`E17-01`–`E17-12`) paired with the end-of-chapter questions [`q-e17-01`](../chapters_en/17_pluggable-speech-output-codecs.md#q-e17-01)–[`q-e17-08`](../chapters_en/17_pluggable-speech-output-codecs.md#q-e17-08), with full walkthroughs for the first two conceptual prompts in the closing notes. Companion kernels: [`chapter03_experiments.py`](../codes/chapters/ch03/chapter03_experiments.py), [`g24_vq_ste_ema_fsq.py`](../codes/kernels/g24_vq_ste_ema_fsq.py), [`g25_griffin_lim_phase.py`](../codes/kernels/g25_griffin_lim_phase.py), and [`vol3_v3_exercises.py`](../codes/kernels/exercises/vol3_v3_exercises.py).

| ID | Level & Type | CLI Repro ID | Chapter Prompt | Core Topic |
|---|---|---|---|---|
| [`E17-01`](#e17-01) | T1 · Simulation | `E03-01` | [`q-e17-03`](../chapters_en/17_pluggable-speech-output-codecs.md#q-e17-03) | MR-STFT phase shift vs. envelope distortion |
| [`E17-02`](#e17-02) | T1 · Hand + Sim | `E03-03` | [`q-e17-04`](../chapters_en/17_pluggable-speech-output-codecs.md#q-e17-04) | VQ-VAE STE & commitment gradient (with stub) |
| [`E17-03`](#e17-03) | T1 · Simulation | `E03-04` | [`q-e17-04`](../chapters_en/17_pluggable-speech-output-codecs.md#q-e17-04) | Codebook collapse & EMA dead-code revival |
| [`E17-04`](#e17-04) | T2 · Simulation | `E03-08` | — | 8-stage RVQ progression & axis bridge (with stub) |
| [`E17-05`](#e17-05) | T2 · Hand + Sim | `E03-09` | [`q-e17-05`](../chapters_en/17_pluggable-speech-output-codecs.md#q-e17-05) | FSQ, LFQ entropy & BSQ error bound |
| [`E17-06`](#e17-06) | T3 · Lab | `E03-10` | [`q-e17-06`](../chapters_en/17_pluggable-speech-output-codecs.md#q-e17-06) | Mimi receptive field, Split-RVQ & WavLM distillation |
| [`E17-07`](#e17-07) | T3 · Ledger | `E03-11` | [`q-e17-06`](../chapters_en/17_pluggable-speech-output-codecs.md#q-e17-06) | Mimi, Qwen & single-stream bitrates (with stub) |
| [`E17-08`](#e17-08) | T4 · Deriv + Sim | `E03-13` | [`q-e17-07`](../chapters_en/17_pluggable-speech-output-codecs.md#q-e17-07) | Transposed-conv checkerboard & Snake monotonicity |
| [`E17-09`](#e17-09) | T4 · Simulation | `E03-15` | [`q-e17-08`](../chapters_en/17_pluggable-speech-output-codecs.md#q-e17-08) | Hard chunk splicing vs. complementary Hann OLA |
| [`E17-10`](#e17-10) | T4 · Audit | `E03-16` | [`q-e17-08`](../chapters_en/17_pluggable-speech-output-codecs.md#q-e17-08) | Upsampling chains & TTFA budgets across four systems |
| [`E17-11`](#e17-11) | T3 · v3 Kernel | `V3-E17-11` | [`q-e17-05`](../chapters_en/17_pluggable-speech-output-codecs.md#q-e17-05) | `G24` FSQ bijection, EMA & Mimi/MOSS bitrates |
| [`E17-12`](#e17-12) | T3 · v3 Kernel | `V3-E17-12` | [`q-e17-07`](../chapters_en/17_pluggable-speech-output-codecs.md#q-e17-07) | `G25` Griffin-Lim & FGLA phase convergence |

---

<a id="e17-01"></a>

### E17-01 · Multi-Resolution STFT Loss Sensitivity to Phase Shift vs. Envelope Distortion

**Type & Difficulty**: `[T1 Warm-Up · Zero-GPU Simulation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E03-01 --trace` (maps to `§17.2.1` and [`q-e17-03`](../chapters_en/17_pluggable-speech-output-codecs.md#q-e17-03)).

Construct a `2,048`-sample dual-harmonic reference at `16 kHz`, $0.6\sin(2\pi\cdot 220 t)+0.3\sin(2\pi\cdot 880 t)$, and compare the identity signal, a pure phase shift (`+0.8` and `-1.1 rad`), and high-frequency envelope distortion (`0.12` at `1,200 Hz`) across window lengths `256/512/1,024` under spectral convergence and log-magnitude losses:

$$
\mathcal{L}_{\mathrm{sc}}(X,\hat{X}) = \frac{\lVert |X| - |\hat{X}| \rVert_F}{\lVert |X| \rVert_F}, \qquad \mathcal{L}_{\mathrm{mag}}(X,\hat{X}) = \frac{1}{N_{\mathrm{tf}}}\lVert \log(|X|+\varepsilon) - \log(|\hat{X}|+\varepsilon) \rVert_1 \tag{S17-1}
$$

Here, $X$ and $\hat{X}$ denote the reference and reconstructed complex spectrograms, $N_{\mathrm{tf}}$ denotes the total count of time-frequency bins, and $\varepsilon > 0$ prevents log-of-zero divergence.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Both loss terms depend solely on magnitude spectra. Pure phase shifts leave only a tiny residual from finite-window truncation, whereas envelope distortion drives both spectral convergence and log-magnitude loss sharply upward. In the companion prompt [`q-e17-03`](../chapters_en/17_pluggable-speech-output-codecs.md#q-e17-03), changing `[20, 2]` to `[20, 0.5]` yields a linear term near `0.075` while the log term jumps to `0.693`. Verified run assertions give `0.0` total loss for the identity signal, spectral convergence `0.0021` and total loss `0.3490` for pure phase shift, and spectral convergence `0.4814` (a `224.25×` ratio) with total loss `1.3313` under envelope distortion.

**Common Pitfall**: Zero magnitude loss never guarantees aligned phase; crisp phase reconstruction still requires adversarial discriminators.

</details>

<a id="e17-02"></a>

### E17-02 · VQ-VAE Straight-Through Estimator Equivalence and Commitment Gradient Check

**Type & Difficulty**: `[T1 Warm-Up · Hand & Simulation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E03-03 --trace` | **Stub Check**: `python3 scripts/omni_lab.py check E03-03 --lang en` (maps to `§17.2.2` and [`q-e17-04`](../chapters_en/17_pluggable-speech-output-codecs.md#q-e17-04)).

Given encoder states $\mathbf{Z}_e = \begin{bmatrix}1.2 & -0.7\\ -0.8 & 0.9\end{bmatrix}$, codebook $\mathbf{E} = \begin{bmatrix}1.0 & -1.0\\ -1.0 & 1.0\\ 0.0 & 0.0\end{bmatrix}$, and $\beta_{\mathrm{cmt}} = 0.25$, compute the nearest-neighbor indices, forward STE deviation, codebook loss, and commitment partial derivative with respect to $z_{e,0,0}$:

$$
\mathbf{Z}_q^{\mathrm{STE}} = \mathbf{Z}_e + \mathrm{sg}(\mathbf{Z}_q - \mathbf{Z}_e), \qquad \mathcal{L}_{\mathrm{vq}} = \frac{1}{TD}\lVert \mathrm{sg}[\mathbf{Z}_e] - \mathbf{Z}_q \rVert_F^2 + \frac{\beta_{\mathrm{cmt}}}{TD}\lVert \mathbf{Z}_e - \mathrm{sg}[\mathbf{Z}_q] \rVert_F^2 \tag{S17-2}
$$

Here, $\mathrm{sg}[\cdot]$ denotes the stop-gradient operator, $T = 2$ and $D = 2$ denote frame and channel counts, and $\mathbf{Z}_q$ denotes the framewise nearest-codeword matrix.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Frame 0 is closest to codeword `0` with squared error $0.2^2 + 0.3^2 = 0.13$, and frame 1 is closest to codeword `1` with squared error $0.2^2 + (-0.1)^2 = 0.05$. The nearest-neighbor indices are `[0, 1]`, and the forward STE discrepancy is exactly `0.0`. Averaging over all $TD = 4$ tensor elements yields codebook loss $(0.13 + 0.05) / 4 = 0.045$. The analytic partial derivative is $\frac{2\beta_{\mathrm{cmt}}}{TD}(1.2 - 1.0) = 0.025$, agreeing with centered finite differences to `2.75 × 10^-12`.

**Common Pitfall**: Omitting the full-tensor divisor $TD = 4$ or dropping the quadratic derivative factor `2` produces wrong gradient scaling.

</details>

<a id="e17-03"></a>

### E17-03 · Codebook Collapse and EMA Dead-Code Expiration Revival

**Type & Difficulty**: `[T1 Warm-Up · Zero-GPU Simulation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E03-04 --trace` (maps to `§17.2.2`).

Set $V = 32$ and $D = 4$, feed `160` zero-mean Gaussian frames (standard deviation `0.5`), and shift `28` codewords by `+6.0` to induce collapse. Run `4` rounds of EMA expiration revival under $\gamma = 0.8$ and $N_{\mathrm{dead}} = 1.5$, then compare codebook utilization and perplexity before and after repair.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Dead codewords stranded far from the data manifold carry zero assignment counts and can never drift back under ordinary backpropagation. EMA tracking detects entries whose smoothed usage falls below $N_{\mathrm{dead}}$ and reseeds them from live encoder frames in the current batch plus tiny jitter. Before revival, only `4/32` entries are active (utilization `0.125`, perplexity `3.595`). After `4` rounds totaling `33` revivals, utilization reaches `1.0` and perplexity climbs to `29.021`.

**Common Pitfall**: Raising $\beta_{\mathrm{cmt}}$ alone cannot rescue zero-hit dead entries; expiration revival or reparameterization is mandatory.

</details>

<a id="e17-04"></a>

### E17-04 · 8-Stage RVQ Residual SNR Progression, Truncation Equivalence, and Axis Bridge

**Type & Difficulty**: `[T2 Derivation · Zero-GPU Simulation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E03-08 --trace` | **Stub Check**: `python3 scripts/omni_lab.py check E03-08 --lang en` (maps to `§17.2.3`).

Fit an `8`-stage RVQ (`8` codewords per stage) to `128` frames of `8`-dimensional Gaussian latents. Record cumulative SNR (`dB`) at $Q \in \{1, 2, 4, 8\}$, verify MSE equivalence between `4`-stage truncation and stage `4` of the full `8`-stage fit, and transpose `(128, 8)` into codebook-first layout.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Each stage adds `3 bit` across an `8`-dimensional isotropic Gaussian, contributing roughly `2.26 dB` per level. Verified cumulative SNR values progress through `2.256 / 4.482 / 8.975 / 18.116 dB`. Because residual stages sum linearly without retroactive adjustment, truncating to the first `4` stages matches stage `4` of the full `8`-stage model identically (`truncation_q4_matches_full_stage4 = True`), and the transposed layout has shape `(8, 128)`.

**Common Pitfall**: When a chunk happens to be square ($T = Q = 8$), a plain shape check misses silent `(T, Q)` versus `(Q, T)` axis transpositions.

</details>

<a id="e17-05"></a>

### E17-05 · 8D FSQ, 6D LFQ Entropy, and 13D BSQ Error Bound

**Type & Difficulty**: `[T2 Derivation · Hand & Simulation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E03-09 --trace` (maps to `§17.2.3`).

Audit three codebook-free quantizers: (1) `[3]^8` and `[4]^8` vocabularies, `NeuCodec 50 Hz` bitrate and round-trip error, plus `[8,5,5,5]` (`25 Hz`) and `[7,5,5,5,5]` (`50 Hz`); (2) observed maximum squared error of 13D and 18D BSQ against the bound $2(1 - 1/\sqrt{L})$; and (3) uniform versus collapsed entropy loss for 6D LFQ.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

The grid cardinalities are `[3]^8 = 6,561` and `[4]^8 = 65,536` (`16 bit`), giving `NeuCodec 50 Hz` an exact bitrate of `800.0 bps` with `0.0` round-trip error. Meanwhile `[8,5,5,5]` yields `1,000` codes (`249.1446 bps`) and `[7,5,5,5,5]` yields `4,375` codes (`604.7534 bps`). Observed maximum BSQ squared errors remain well below their theoretical ceilings: `0.665195 < 1.445300` in 13D and `0.839749 < 1.528595` in 18D. For 6D LFQ, uniform entropy loss reaches `-3.618314`, far below the collapsed state (magnitude $< 10^{-12}$).

**Common Pitfall**: Dividing audio bitrates by binary `1,024` understates `kbps` by `2.4%`; audio transmission always uses decimal `1,000`.

</details>

<a id="e17-06"></a>

### E17-06 · Mimi Pre-Attention 10-Layer Receptive Field, Parallel Split-RVQ, and WavLM Distillation

**Type & Difficulty**: `[T3 Lab · Hand & Simulation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E03-10 --trace` (maps to `§17.3.2` and [`q-e17-06`](../chapters_en/17_pluggable-speech-output-codecs.md#q-e17-06)).

Using `08_kyutai_mimi_config.json`, compute `Mimi`'s pre-attention SEANet stride and receptive field at `24 kHz`, contrasting them against a simplified 5-layer stack and 10-layer `EnCodec`. Verify 64-frame parallel Split-RVQ reconstruction MSE, WavLM cosine distillation loss, and the true duration in seconds of `sliding_window = 250`.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Before attention, `Mimi` accumulates stride `960` (`25.0 Hz`) and a `4,280`-sample receptive field (`178.33 ms`). Because the 8-layer sliding-window Transformer runs on the `25 Hz` side, `sliding_window = 250` spans `250 / 25 = 10.0 s` rather than `20.0 s`; a final `2×` downsampling step then reaches `12.5 Hz` (total stride `1,920`). For comparison, the simplified 5-layer stack spans `4,944` samples, while `EnCodec` has stride `320` (`75 Hz`) and a `1,438`-sample receptive field (`59.9167 ms`). Verified Split-RVQ reconstruction MSE is `0.196548`, and WavLM cosine distillation loss is `0.208828`.

**Common Pitfall**: Dividing `sliding_window = 250` by the `12.5 Hz` output frame rate doubles the true attention history span.

</details>

<a id="e17-07"></a>

### E17-07 · Bitrate Accounting Across Mimi, Qwen, and Four Single-Stream Codecs

**Type & Difficulty**: `[T3 Ledger · Hand & Simulation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E03-11 --trace` | **Stub Check**: `python3 scripts/omni_lab.py check E03-11 --lang en` (maps to `§17.3.2`).

Using the decimal bitrate formula `(S17-3)`, compute bitrates for `Mimi` (`12.5 Hz`, $V = 2{,}048$) at `6/8/16/32` codebooks, `Qwen3-TTS-12Hz` (`16` codebooks), and four single-stream tokenizers:

$$
R_{\mathrm{bps}} = f_r \sum_{q=1}^{Q} \log_2 V_q \tag{S17-3}
$$

Here, $f_r$ denotes frame rate in `Hz`, $Q$ denotes the number of codebook layers, and $V_q$ denotes the vocabulary size of layer $q$.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Each `Mimi` codebook contributes $12.5 \times 11 = 137.5\ \mathrm{bps}$, so `6/8/16/32` codebooks require `0.825 / 1.10 / 2.20 / 4.40 kbps`. For `8/16/32` codebooks, byte rates are `137.5 / 275.0 / 550.0 B/s` and the single semantic stream occupies `12.5% / 6.25% / 3.125%` of total payload; `Qwen3-TTS-12Hz` matches `Mimi` 16-cb at `2,200.0 bps`. Theoretical payloads for the four single-stream codecs are `Single-Codec` `304.6875 bps`, `S3Tokenizer` `316.9925 bps` (`325.0 bps` fixed 13-bit), `FocalCodec` `162.5 bps`, and `TaDiCodec` `87.5 bps`.

**Common Pitfall**: Rounding `12.5 Hz` down to integer `12 Hz` introduces a `4%` bitrate error.

</details>

<a id="e17-08"></a>

### E17-08 · Transposed-Convolution Checkerboard Aliasing and BigVGAN Snake Monotonicity

**Type & Difficulty**: `[T4 Advanced · Derivation & Simulation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E03-13 --trace` (maps to `§17.4.2` and [`q-e17-07`](../chapters_en/17_pluggable-speech-output-codecs.md#q-e17-07)).

On a 1D transposed convolution with $N_{\mathrm{in}} = 8$ and $S = 2$, compare interior overlap counts $m[n]$ for $K = 5$ versus $K = 4$. Then evaluate `Snake` activation $f_\alpha(x) = x + \frac{1}{\alpha}\sin^2(\alpha x)$ at $\alpha = 2.0$ over `[-2, 2]` to verify origin value and non-negative derivative monotonicity.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Interior output samples receive uniform overlap without checkerboard ripple if and only if $S \mid K$. Simulation confirms that $K = 5, S = 2$ alternates between `[2.0, 3.0]`, whereas $K = 4, S = 2$ stays flat at `[2.0, 2.0]` (matching [`q-e17-07`](../chapters_en/17_pluggable-speech-output-codecs.md#q-e17-07), where $S = 4$ requires $K = 8$). The `Snake` derivative satisfies $f'_\alpha(x) = 1 + \sin(2\alpha x) \ge 0$ with $f_2(0) = 0.0$, so all `9` grid samples are strictly non-decreasing.

**Common Pitfall**: When debugging high-frequency metallic buzz, forgetting to check `(stride, kernel_size)` divisibility inside the vocoder hides the root cause.

</details>

<a id="e17-09"></a>

### E17-09 · Hard Chunk Splicing vs. Complementary Hann OLA Click Suppression

**Type & Difficulty**: `[T4 Advanced · Zero-GPU Simulation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E03-15 --trace` (maps to `§17.4.2` and [`q-e17-08`](../chapters_en/17_pluggable-speech-output-codecs.md#q-e17-08)).

Take four `40 ms`, `240 Hz` sine chunks at `16 kHz` with odd chunks phase-shifted by `0.75 rad`. Compare hard splicing against `8 ms` (`128`-sample) complementary Hann overlap-add (OLA) in terms of window-sum error, peak boundary step, and click-suppression ratio.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Complementary Hann windows satisfy $\sin^2 + \cos^2 \equiv 1$, yielding an exact `0.0` window-sum error. Hard splicing creates a peak boundary jump of `0.3435`, which OLA cuts down to `0.0677`—a `5.08×` click suppression. Engineers must weigh this smoothing against the $\rho/(1-\rho)$ redundant compute from overlap ratio $\rho$ (in [`q-e17-08`](../chapters_en/17_pluggable-speech-output-codecs.md#q-e17-08), $\rho = 0.40$ adds `66.7%` extra compute).

**Common Pitfall**: When adjacent chunks are nearly $180^\circ$ out of phase, linear cross-fading dips in amplitude at the midpoint; strictly causal ring buffers remain preferable for ultra-low latency.

</details>

<a id="e17-10"></a>

### E17-10 · Streaming Vocoder Upsampling Chains and First-Audio Budgets Across Four Systems

**Type & Difficulty**: `[T4 Advanced · Hand Audit]` | **CLI Repro**: `python3 scripts/omni_lab.py run E03-16 --trace` (maps to `§17.4.3` and [`q-e17-08`](../chapters_en/17_pluggable-speech-output-codecs.md#q-e17-08)).

Verify the total upsampling factors of `Code2Wav` `(8,5,4,3)` stacked with `(2,2)` and `Mimi` `(2,8,6,5,4)`, then audit end-to-end TTFA across `Qwen3-TTS-12Hz`, `Mimi + Moshi`, `CosyVoice 2`, and `Qwen2.5-Omni`'s sliding-window DiT.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Both stride chains multiply to `1,920`, which times `12.5 Hz` reconstructs `24 kHz` exactly. First-audio budgets separate cleanly into three tiers: `Qwen3-TTS-12Hz / Code2Wav` hits `97.0 ms` (`93 + 4 ms`); `Mimi + Moshi` and `CosyVoice 2` (3-token lookahead) both sit at an algorithmic floor of `160.0 ms`; and `Qwen2.5-Omni`'s sliding-window DiT (`48` frames of `50 Hz` Mel = `960 ms` plus `80 ms` ODE) totals `1,040.0 ms`.

**Common Pitfall**: Mistaking single-chunk GPU vocoder execution (`4 ms`) for end-to-end `TTFA` omits frame accumulation and upstream first-token wait.

</details>

<a id="e17-11"></a>

### E17-11 · VQ-STE, EMA Dead-Code Revival, FSQ Bijection, and Mimi/MOSS Bitrates

**Type & Difficulty**: `[T3 Lab · v3 Kernel Verification]` | **CLI Repro**: `python3 scripts/omni_lab.py run V3-E17-11 --trace` (`g24_vq_ste_ema_fsq.py`; maps to `§17.2.2` and [`q-e17-05`](../chapters_en/17_pluggable-speech-output-codecs.md#q-e17-05)).

Run `g24` together with Specimen `08_kyutai_mimi_config.json` to verify the FSQ mixed-radix bijection at `L = [5, 3], q = [1, 0]`, full coverage on even levels `L = [4, 4]`, EMA revival, 2-stage RVQ MSE, and Mimi/MOSS bitrates under the unified odd/even rule:

$$
q_j = \mathrm{round}\!\left(h_j \tanh(z_j) + \delta_j\right) - \delta_j, \qquad \mathrm{ID} = \sum_{j=0}^{d-1} \left(q_j + h_j\right)\prod_{m=j+1}^{d-1} L_m \tag{S17-4}
$$

Here, $L_j$ denotes the level count of dimension $j$, $h_j = (L_j - 1)/2$ denotes its half-width, $\delta_j$ equals `0.5` for even levels and `0` for odd levels, and $q_j$ denotes the centered lattice coordinate.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

For `L = [5, 3]`, half-widths are `[2, 1]` and shifted coordinates are `[3, 1]`, yielding `ID = 3 × 3 + 1 = 10` and decoding back to `[1.0, 0.0]`. Adding the half-integer shift $\delta_j = 0.5$ on even levels `L = [4, 4]` covers all `16/16` unique IDs, whereas omitting $\delta_j$ collapses coverage to only `9` cells. Verified assertions return `ema_revived_count = 4`, `rvq_stage_mse = [8.0, 0.0]`, `Mimi 8-RVQ = 1.1 kbps`, and `MOSS 32-RVQ = 4.0 kbps`.

**Common Pitfall**: Dropping the half-integer offset $\delta_j = 0.5$ on even FSQ levels shrinks the implicit vocabulary silently without raising any runtime error.

</details>

<a id="e17-12"></a>

### E17-12 · Griffin-Lim and FGLA Phase Recovery (3-4-5 Anchor and Dual-Tone Convergence)

**Type & Difficulty**: `[T3 Lab · v3 Kernel Verification]` | **CLI Repro**: `python3 scripts/omni_lab.py run V3-E17-12 --trace` (`g25_griffin_lim_phase.py`; maps to `§17.4.1` and [`q-e17-07`](../chapters_en/17_pluggable-speech-output-codecs.md#q-e17-07)).

Verify the 3-4-5 magnitude-projection anchor ($Z = 1.5 + 2.0\mathrm{j}, A = 5.0$), then compare 15 iterations of GLA against momentum-`0.99` FGLA on a `512`-sample `16 kHz` dual tone (`440 + 880 Hz`, $N_{\mathrm{fft}} = 256, H = 64$):

$$
\mathcal{P}_{A}(Z) = A \cdot \frac{Z}{|Z| + \varepsilon} \tag{S17-5}
$$

Here, $A \ge 0$ denotes the target magnitude, $Z \in \mathbb{C}$ denotes the current complex spectral bin, and $\varepsilon > 0$ stabilizes zero-magnitude bins.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Since $|1.5 + 2.0\mathrm{j}| = 2.5$, scaling by $5.0 / 2.5 = 2.0$ yields $3.0 + 4.0\mathrm{j}$ exactly (norm `5.0`; similarly, [`q-e17-07`](../chapters_en/17_pluggable-speech-output-codecs.md#q-e17-07) with $A = 10$ and $Z = 3 + 4\mathrm{j}$ gives $6 + 8\mathrm{j}$). On the dual-tone test, initial spectral convergence starts at `0.620413`; 15 GLA steps lower it to `0.154352`, while FGLA reaches `0.051227` (`fgla_beats_gla = True`).

**Common Pitfall**: Leaving silent bins with $|Z| = 0$ unprotected by $\varepsilon$ injects `NaN` values that corrupt the entire inverse STFT frame.

</details>

---

## Supplemental Notes on End-of-Chapter Prompts

- **[`q-e17-01`](../chapters_en/17_pluggable-speech-output-codecs.md#q-e17-01) (Thinker-Talker Decoupling and `R:W = 5:15` Throughput Bound)**: Backpropagating high-rate multi-codebook acoustic gradients straight into a language backbone distorts its semantic geometry and triggers a sharp Speech Tax on `VoiceBench`; Thinker-Talker decoupling isolates acoustic fitting downstream. By Eq. `(17-1)`, feeding a `25 Hz` acoustic stream at `R:W = 5:15` requires a steady-state Thinker rate of at least $r_{\mathrm{think}} \ge 25 \times (5/15) = 25/3 \approx \mathbf{8.33\ \mathrm{tok/s}}$. If backend congestion falls below that floor, playback may start quickly yet starve the acoustic buffer a few seconds later, producing periodic underrun stutters, blank silence gaps, or stretched robotic pauses.
- **[`q-e17-02`](../chapters_en/17_pluggable-speech-output-codecs.md#q-e17-02) (Dual-Stream Hygiene Masking and `g2pW` Candidate Masks)**: The forbidden formatting tokens `**`, `#`, and `` ` `` hold $P_{\mathcal{F}} = 50\%$ combined probability mass. Setting their logits to $-\infty$ via Eq. `(17-2)` leaves a valid probability pool of $1 - 0.50 = 0.50$, renormalizing `"plan"` to $30\% / 0.50 = \mathbf{60\%}$ and `"route"` to $20\% / 0.50 = \mathbf{40\%}$ while preserving their exact `3:2` ratio. Under Eq. `(17-3)`, `g2pW` confines normalization to the character's legal pronunciation set $\mathcal{C}(c_i)$ to block impossible readings. Likewise, speech hygiene masks belong solely on the forked vocal stream; masking `{}` on a single shared backbone stream breaks JSON tool calls immediately.
- **[`q-e17-08`](../chapters_en/17_pluggable-speech-output-codecs.md#q-e17-08) (Causal Ring Buffer and `TTFA <= 140 ms` Budget)**: Four causal dilated convolutions ($K_l = 3$, $d_l \in \{1, 2, 4, 8\}$) require $\sum_l (K_l - 1)d_l = 2 \times (1 + 2 + 4 + 8) = \mathbf{30}$ ring-buffer frames in total. Non-causal `40%` OLA imposes a compute multiplier of $1 / (1 - 0.40) \approx \mathbf{1.67\times}$ (`66.7%` overhead). Meeting `TTFA <= 140 ms` allocates `45 ms` for first-word semantic preparation, `55 ms` for the initial Talker block, `15 ms` for causal vocoding, and `20 ms` for network plus playout jitter—totaling `135 ms <= 140 ms`.
