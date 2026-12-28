# Companion Solutions · Chapter 22 · Omni-Modal Streaming Serving, Heterogeneous Quantization Gates, and Millisecond Rollback

🌐 [简体中文](../exercises/ex22_streaming-serving-quant-rollback.md) ｜ **English**

> This companion workbook belongs to Volume VII and collects pure step-by-step solutions for [Chapter 22](../chapters_en/22_streaming-serving-quant-rollback.md). It covers all **12** zero-GPU exercises (`E22-01`–`E22-12`) and maps item-by-item to the chapter-end prompts [`q-e22-01`](../chapters_en/22_streaming-serving-quant-rollback.md#q-e22-01)–[`q-e22-08`](../chapters_en/22_streaming-serving-quant-rollback.md#q-e22-08). Unified reproduction entry point: `python3 scripts/omni_lab.py run <CLI_ID> --trace`.

| ID | Difficulty and Type | CLI ID | Chapter Prompt | Core Skill |
|---|---|---|---|---|
| [`E22-01`](#e22-01) | T1 · Hand-Calc + Verify | `E14-01` | [`q-e22-01`](../chapters_en/22_streaming-serving-quant-rollback.md#q-e22-01) | Roofline arithmetic intensity and cross-hardware ridge points |
| [`E22-02`](#e22-02) | T2 · Hand-Calc + Verify | `E14-02` | [`q-e22-01`](../chapters_en/22_streaming-serving-quant-rollback.md#q-e22-01), [`q-e22-05`](../chapters_en/22_streaming-serving-quant-rollback.md#q-e22-05) | HBM3 bandwidth wall and single-GPU real-time concurrency cap |
| [`E22-03`](#e22-03) | T2 · Hand-Calc + Verify | `E14-03` | [`q-e22-05`](../chapters_en/22_streaming-serving-quant-rollback.md#q-e22-05) | Dual-stream Thinker–Talker binary VRAM ledger |
| [`E22-04`](#e22-04) | T1 · Hand-Calc + Stub | `E14-04` | [`q-e22-02`](../chapters_en/22_streaming-serving-quant-rollback.md#q-e22-02), [`q-e22-06`](../chapters_en/22_streaming-serving-quant-rollback.md#q-e22-06) | Hop-normalized RTF, latency snowball, and ASG speculative decoding |
| [`E22-05`](#e22-05) | T1 · Hand-Calc + Verify | `E14-05` | [`q-e22-03`](../chapters_en/22_streaming-serving-quant-rollback.md#q-e22-03) | Disaggregated serving speedup and cross-stage IPC bandwidth |
| [`E22-06`](#e22-06) | T2 · Hand-Calc + Verify | `E14-06` | [`q-e22-03`](../chapters_en/22_streaming-serving-quant-rollback.md#q-e22-03) | `VoxServe` 132-SM spatial partitioning and SLO throughput |
| [`E22-07`](#e22-07) | T3 · Sim + Stub | `E14-07` | [`q-e22-07`](../chapters_en/22_streaming-serving-quant-rollback.md#q-e22-07) | Uniform quantization and per-channel outlier rescue |
| [`E22-08`](#e22-08) | T3 · Sim + Hand-Calc | `E14-10` | [`q-e22-07`](../chapters_en/22_streaming-serving-quant-rollback.md#q-e22-07) | Vocoder INT4 `Snake` cliff and `T-Mimi` mixed precision |
| [`E22-09`](#e22-09) | T4 · Zero-GPU Opt | `E14-11` | [`q-e22-07`](../chapters_en/22_streaming-serving-quant-rollback.md#q-e22-07) | Hessian sensitivity and DP mixed-precision allocation |
| [`E22-10`](#e22-10) | T3 · Sim + Hand-Calc | `E14-17` | [`q-e22-08`](../chapters_en/22_streaming-serving-quant-rollback.md#q-e22-08) | Edge sliding-window KV eviction and RoPE suffix left-shift |
| [`E22-11`](#e22-11) | T3 · V3 Kernel | `V3-E22-11` | [`q-e22-04`](../chapters_en/22_streaming-serving-quant-rollback.md#q-e22-04) | `G30` safe online Softmax and zero-NaN empty-row guard |
| [`E22-12`](#e22-12) | T4 · V3 Kernel | `V3-E22-12` | [`q-e22-05`](../chapters_en/22_streaming-serving-quant-rollback.md#q-e22-05), [`q-e22-06`](../chapters_en/22_streaming-serving-quant-rollback.md#q-e22-06) | `G31/G32` DeltaNet snapshots and lossless speculative sampling |

<a id="e22-01"></a>

### E22-01 · Roofline Arithmetic Intensity and Cross-Hardware Ridge Points

`[T1 Warm-Up · Hand-Calc and Verify]` | `python3 scripts/omni_lab.py run E14-01 --trace`

**Problem**: Following [§22.1](../chapters_en/22_streaming-serving-quant-rollback.md#sec-22-1) Eqs. `(22-1)`–`(22-2)`, compute the ridge point $I^*$ for `1×A800-80GB` (BF16 `312 TFLOPS / 2.039 TB/s`), `H100 SXM` (FP16 `989` / FP8 `1979 TFLOPS`, `3.35 TB/s`), `RTX 4090`, and `M4 Max`. Then evaluate arithmetic intensity and utilization for a $4096 \times 4096$ FP16 linear layer at $M \in \{1, 32, 2048\}$.

$$
I^* = \frac{P_{\max}}{B_{\mathrm{HBM}}}, \qquad I(M) = \frac{M}{1 + 2 M / d} \tag{S22-1}
$$

Here, $P_{\max}$ denotes peak compute throughput, $B_{\mathrm{HBM}}$ denotes HBM memory bandwidth, $M = B \cdot S_{\mathrm{step}}$ denotes total tokens processed per step, and $d = 4096$ denotes the square matrix dimension.

<details><summary>Detailed Solution and Numerical Verification</summary>

1. **Ridge points**: `A800` BF16 sits at `153.02 FLOP/B`, while `H100` FP16/FP8 reaches **`295.22 / 590.75 FLOP/B`**. The script also checks `RTX 4090` at **`163.89 / 327.68 FLOP/B`** and `M4 Max` at **`59.34 FLOP/B`**.
2. **Arithmetic intensity**: At $M = 1$, intensity is **`0.9995 FLOP/B`**, leaving `H100` at `0.339%`, `4090` at **`0.61%`**, and `M4 Max` at **`1.684%`** utilization (memory-bound). At $M = 32$, intensity rises to **`31.508 FLOP/B`**. At $M = 2048$, it reaches **`1024.0 FLOP/B`** with **`100.0%`** utilization (compute-bound).

</details>

**Common Pitfall**: Do not omit weight reads and output writes when counting linear-layer memory traffic, or prefill intensity will be inflated by a factor of two.

<a id="e22-02"></a>

### E22-02 · Single-GPU Real-Time Concurrency Cap Under the HBM3 Bandwidth Wall

`[T2 Derivation · Hand-Calc and Verify]` | `python3 scripts/omni_lab.py run E14-02 --trace`

**Problem**: Consider a 32-layer, 8-KV-head, $d_k = 128$ backbone on a single H100 ($3.35\ \mathrm{TB/s}, \eta_{\mathrm{bw}} = 0.75$). Using Eqs. `(22-3)` and `(22-8)`, compute per-token FP16 KV size, single-stream step latency at $C = 1$, and bandwidth concurrency caps across three regimes: (1) 7.6B FP16 at `12.5 Hz`, 8K; (2) 3.3B MoE FP8 at `12.5 Hz`, 8K; (3) 7.6B FP16 dual-track at `50 Hz`, 60K.

$$
K_{\mathrm{tok}} = 2 L_{\mathrm{lyr}} n_{\mathrm{kv}} d_k b_{\mathrm{dtype}}, \qquad C_{\max}^{\mathrm{BW}} = \left\lfloor \frac{\eta_{\mathrm{bw}} B_{\mathrm{HBM}} / f_r - W_{\mathrm{bytes}}}{S \cdot K_{\mathrm{tok}}} \right\rfloor \tag{S22-2}
$$

Here, $L_{\mathrm{lyr}}$ denotes layer count, $n_{\mathrm{kv}}$ denotes KV head count, $b_{\mathrm{dtype}}$ denotes bytes per element, $W_{\mathrm{bytes}}$ denotes weight bytes read per step, $f_r$ denotes frame rate, and $S$ denotes context length.

<details><summary>Detailed Solution and Numerical Verification</summary>

1. Per-token KV cache occupies **`128.0 KiB`** in FP16 (`64.0 KiB` in FP8), and effective bandwidth is **`2512.5 GB/s`**.
2. Regime (1) takes **`6.477 ms`** per step with a **`173`-stream** cap. Regime (2) takes **`1.527 ms`** per step with a **`368`-stream** pure-bandwidth ceiling, though 80 GiB VRAM caps capacity first near `96` streams. Regime (3) combines a `20 ms` cadence with 60K context, collapsing the cap to **`4` streams**.

</details>

**Common Pitfall**: Always take the minimum of the bandwidth ceiling and the VRAM capacity ceiling rather than treating pure-bandwidth concurrency as deployable capacity.

<a id="e22-03"></a>

### E22-03 · Dual-Stream Thinker–Talker Binary VRAM Ledger

`[T2 Derivation · Hand-Calc and Verify]` | `python3 scripts/omni_lab.py run E14-03 --trace`

**Problem**: Audit a 9B edge stack in strict binary `MiB / GiB`. Keep the 8B Thinker in `Q4_K_M` (`0.56 B/param`, 36L/8KV/$d_k=128$/$S=8192$), while keeping the 0.35B Talker (20L/4KV/$d_k=64$/$S=2048$), 0.45B encoder, and 0.20B vocoder in FP16 with FP16 KV caches and `2560 MiB` runtime buffers. Also compute 10-minute token counts for `12.5 Hz` half/full-duplex and `50 Hz` half-duplex audio.

<details><summary>Detailed Solution and Numerical Verification</summary>

1. Thinker weights take `4.172 GiB` and the remaining FP16 modules take `1.863 GiB`, totaling **`6.035 GiB`**. The vocoder occupies only `0.373 GiB`, or **`6.17%`** of total weights.
2. Thinker KV takes **`1152.0 MiB`** (`0.0` error) and Talker KV takes **`40.0 MiB`**, yielding **`9.699 GiB`** total VRAM well inside a `12 GiB` budget. Ten-minute token counts equal **`7,500 / 15,000 / 30,000`**, respectively.

</details>

**Common Pitfall**: Never mix decimal $10^9\ \mathrm{B}$ with binary $2^{30}\ \mathrm{B}$ in memory ledgers, or your capacity estimate will drift by more than `7%`.

<a id="e22-04"></a>

### E22-04 · Hop-Normalized RTF, WAV-Header Trap, and ASG Speculative Decoding

`[T1 Warm-Up · Hand-Calc and Stub]` | `python3 scripts/omni_lab.py run E14-04 --trace` | Stub: `check E14-04`

**Problem**: A WAV header arrives at `14.0 ms`, while the first playable PCM frame arrives at `218.0 ms`. Eight $D_{\mathrm{hop}} = 80.0\ \mathrm{ms}$ chunks take `[62, 68, 66, 146, 62, 60, 60, 60] ms`. Using Eqs. `(22-4)` and `(22-11)`, compute silent-header gap, RTF, $\mathrm{Jitter}_{\mathrm{MAD}}$, late-chunk counts with zero and `45 ms` buffers, plus exact ($\bar{\alpha}_{\mathrm{acc}} = 0.35$) vs. ASG (`0.78`) speedups at $K = 4, \gamma_{\mathrm{cost}} = 0.12$.

$$
S_{\mathrm{spec}} = \frac{1 - \bar{\alpha}_{\mathrm{acc}}^{K + 1}}{(1 - \bar{\alpha}_{\mathrm{acc}})(1 + K\,\gamma_{\mathrm{cost}})} \tag{S22-3}
$$

Here, $\bar{\alpha}_{\mathrm{acc}}$ denotes mean token acceptance rate, $K$ denotes speculative draft horizon, and $\gamma_{\mathrm{cost}}$ denotes per-step draft cost relative to target verification.

<details><summary>Detailed Solution and Numerical Verification</summary>

1. The false silent gap is **`204.0 ms`**. Mean chunk time is `73.0 ms`, giving $\mathrm{RTF} = \mathbf{0.9125}$, $\mathrm{RTFx} = \mathbf{1.096\times}$, and $\mathrm{Jitter}_{\mathrm{MAD}} = \mathbf{20.408\ \mathrm{ms}}$. Zero buffering causes **`3` late chunks** (`1` audible stall lasting **`40.0 ms`**), whereas a `45 ms` jitter buffer eliminates all stalls.
2. With verification denominator `1.48`, exact matching yields **`1.034×`** speedup, while ASG grouped verification lifts speedup to **`2.185×`**.

</details>

**Common Pitfall**: Monitor streaming latency using `TTFA` for the first playable PCM frame instead of `TTFB` for a 44-byte WAV header.

<a id="e22-05"></a>

### E22-05 · Disaggregated Serving Speedup and Cross-Stage Hidden-State IPC Bandwidth

`[T1 Warm-Up · Hand-Calc and Verify]` | `python3 scripts/omni_lab.py run E14-05 --trace`

**Problem**: Verify the `vLLM-Omni` first-packet drop from `426,078` to `1,164 ms`, Qwen3-TTS speedup from `15,513` to `64 ms`, and `SGLang-Omni` RTFx at $\mathrm{RTF} = 0.0513$. Then apply [§22.2](../chapters_en/22_streaming-serving-quant-rollback.md#sec-22-2) Eq. `(22-5)` to compare FP16 hidden-state bandwidth against `int32` token IDs for 32 streams at `12.5 Hz`, 4096 dims, alongside a 64-stream `25 Hz`, 3584-dim BF16 reference.

<details><summary>Detailed Solution and Numerical Verification</summary>

1. First-packet latency drops by **`99.73%`**, TTS accelerates by **`242.39×`**, and `SGLang-Omni` achieves $\mathrm{RTFx} = \mathbf{19.49\times}$.
2. For 32 streams, hidden-state traffic reaches **`3.277 MB/s`** versus **`1.6 KB/s`** for token IDs—an exact **`2048.0×`** inflation. For 64 streams at `25 Hz` and 3584 BF16 dims, hidden traffic reaches `11.47 MB/s` (`1792.0×` inflation).

</details>

**Common Pitfall**: Passing continuous hidden states across disaggregated pools increases bandwidth by three orders of magnitude and demands shared memory or zero-copy RDMA.

<a id="e22-06"></a>

### E22-06 · `VoxServe` 132-SM Spatial Partitioning and SLO Throughput

`[T2 Derivation · Hand-Calc and Verify]` | `python3 scripts/omni_lab.py run E14-06 --trace`

**Problem**: In Eq. `(22-6)`, set $S_{\mathrm{tot}} = 132$, $R_{\mathrm{LM}}^0 = 58.8$, $\beta_{\mathrm{LM}} = 0.55$, $R_{\mathrm{cod}}^0 = 160.0$, $\beta_{\mathrm{cod}} = 0.82$, async/sync $\eta_{\mathrm{host}} = 1.0 / 0.78$, and $\eta_{\mathrm{urg}} = 0.97$ with 99%-SLO equal to `0.917×` the 90%-SLO rate. Compare async and sync throughputs across `132/0`, `116/16`, and `100/32` SM splits.

<details><summary>Detailed Solution and Numerical Verification</summary>

1. Unpartitioned `132/0` delivers **`42.00 / 30.24 req/s`**, whereas `116/16` starves the vocoder SMs and drops to **`27.50 req/s`**.
2. Async `100/32` achieves the optimum at **`48.56 / 44.53 req/s`**, raising 99%-SLO goodput by **`47.3%`** over `132/0`. A synchronous host loop introduces pipeline bubbles that cut throughput to **`37.87 / 34.73 req/s`**.

</details>

**Common Pitfall**: Spatial SM partitioning is bottlenecked by the slower stage; over-allocating SMs to the language backbone starves the vocoder and performs worse than serial execution.

<a id="e22-07"></a>

### E22-07 · Uniform Quantization and Per-Channel Outlier Rescue

`[T3 Experiment · Sim and Stub]` | `python3 scripts/omni_lab.py run E14-07 --trace` | Stub: `check E14-07`

**Problem**: Following [§22.4](../chapters_en/22_streaming-serving-quant-rollback.md#sec-22-4) Eq. `(22-12)` with seed `1207`, verify three benchmarks: (1) 4096-point sine wave under INT8 and INT4 versus $6.02 B + 1.76\ \mathrm{dB}$; (2) 2048-point ReLU activations under symmetric vs. asymmetric INT4; (3) weight matrix with a `12×` outlier channel under per-tensor vs. per-channel INT4.

$$
\Delta_{\mathrm{sym}} = \frac{\max \lvert \mathbf{X} \rvert}{2^{B-1} - 1}, \qquad \mathrm{SQNR}_{\mathrm{dB}} = 10 \log_{10}\frac{\lVert \mathbf{X} \rVert_F^2}{\lVert \mathbf{X} - \widehat{\mathbf{X}} \rVert_F^2} \tag{S22-4}
$$

Here, $B$ denotes quantization bit-width, $\Delta_{\mathrm{sym}}$ denotes the symmetric quantization step size, and $\widehat{\mathbf{X}}$ denotes the dequantized tensor.

<details><summary>Detailed Solution and Numerical Verification</summary>

1. For the sine wave, theoretical INT8 SQNR is **`49.93 dB`**, measured INT8 is **`49.95 dB`**, and measured INT4 is **`25.09 dB`**.
2. On ReLU activations, switching from symmetric `17.63 dB` to asymmetric INT4 lifts SQNR to **`24.31 dB`** (`+6.68 dB`). On outlier weights, moving from per-tensor `7.25 dB` to per-channel INT4 recovers **`18.92 dB`** (**`+11.66 dB`**).

</details>

**Common Pitfall**: Under per-tensor quantization, a single outlier channel stretches the scale enough to crush ordinary channels into the zero dead-zone, erasing high-frequency speech fricatives.

<a id="e22-08"></a>

### E22-08 · Full-INT4 Vocoder `Snake` Cliff and `T-Mimi` Mixed Precision

`[T3 Experiment · Sim and Hand-Calc]` | `python3 scripts/omni_lab.py run E14-10 --trace`

**Problem**: Using Eq. `(22-14)` on a vocoder with $\alpha_{\mathrm{snk}} = 5.0$, compare SI-SDR and $\ge 3.5\ \mathrm{kHz}$ spurious-energy ratio across inner-INT8 plus tail-FP32, full INT8, and full INT4. Also compute RTF and speedup for `T-Mimi` at `4.4 ms` per `80 ms` chunk against CNN-Mimi at `42.1 ms`.

<details><summary>Detailed Solution and Numerical Verification</summary>

1. Inner-INT8 with an FP32 tail achieves **`41.54 dB`** SI-SDR and **`-23.19 dB`** high-band spur ratio. Full INT8 dips to **`37.33 dB`**, while full INT4 collapses to **`12.45 dB`** SI-SDR with spurs surging to **`+6.37 dB`** (`+29.56 dB` degradation).
2. `T-Mimi` runs at $\mathrm{RTF} = \mathbf{0.055}$ (`18.2×` real time), delivering a **`9.57×`** speedup over CNN-Mimi.

</details>

**Common Pitfall**: Because the vocoder represents a tiny slice of total model weights, forcing it into full INT4 saves negligible VRAM while causing severe metallic distortion.

<a id="e22-09"></a>

### E22-09 · Second-Order Hessian Sensitivity and DP Mixed-Precision Allocation

`[T4 System · Zero-GPU Opt]` | `python3 scripts/omni_lab.py run E14-11 --trace`

**Problem**: Apply Eq. `(22-13)` to a 4-layer equal-size network with curvatures `[1, 2, 80, 2000]` under an average budget of `8.0 bit` and candidate bit-widths `{4, 8, 16}`. Find the optimal mixed-precision allocation and compare its total loss perturbation against uniform 8-bit quantization.

<details><summary>Detailed Solution and Numerical Verification</summary>

Among all 32 feasible schedules, **`[4, 4, 8, 16]`** is optimal with total perturbation **`0.408216`**. Uniform 8-bit incurs **`0.77091`**, so Hessian-guided DP cuts perturbation by **`1.89×`** at identical memory size.

</details>

**Common Pitfall**: Uniform 8-bit wastes bits on flat early layers while under-protecting tail layers whose curvature is three orders of magnitude steeper.

<a id="e22-10"></a>

### E22-10 · Edge Sliding-Window KV Hysteresis Eviction and RoPE Suffix Left-Shift

`[T3 Experiment · Sim and Hand-Calc]` | `python3 scripts/omni_lab.py run E14-17 --trace`

**Problem**: With permanent attention sinks $N_{\mathrm{keep}} = 256$ and watermarks `4000 / 3500`, stream 45 units of 100 tokens each. Compute eviction count, cumulative dropped tokens, and final $n_{\mathrm{past}}$. Then use seed `1217` and [§22.5](../chapters_en/22_streaming-serving-quant-rollback.md#sec-22-5) Eq. `(22-17)` to verify shift error versus omitted-shift distortion at $m = 3850, n = 3610, N_{\mathrm{disc}} = 600$.

<details><summary>Detailed Solution and Numerical Verification</summary>

1. Eviction triggers once at unit 38 and once at unit 44 (**`2` evictions** total, dropping **`1200`** tokens). After unit 45, the cache settles at $n_{\mathrm{past}} = \mathbf{3556}$.
2. Synchronized suffix left-shift holds inner-product error to $< 10^{-12}$, whereas omitting the inverse rotation creates a phase-gap distortion of **`2.6508`**.

</details>

**Common Pitfall**: Failing to apply the `-N_disc` inverse RoPE rotation to surviving keys corrupts relative distances and causes garbled output in long conversations.

<a id="e22-11"></a>

### E22-11 · FlashAttention Safe Online Softmax and All-`-inf` Zero-NaN Guard

`[T3 Experiment · V3 Kernel Run]` | `python3 scripts/omni_lab.py run V3-E22-11 --trace`

**Problem**: Following [§22.3](../chapters_en/22_streaming-serving-quant-rollback.md#sec-22-3) Eq. `(22-7)`, hand-compute the `block_size = 2` online Softmax recurrence table for $\mathbf{s} = [0, \ln 2, 0, \ln 4]$ and $\mathbf{v} = [10, 20, 30, 40]$. Run [`g30_flash_online_softmax.py`](../codes/kernels/g30_flash_online_softmax.py) to verify tiled parity and zero-NaN protection on all-`-inf` masked rows.

$$
m_{\mathrm{new}} = \max(m_{\mathrm{prev}}, m_{\mathrm{blk}}), \qquad \alpha_{\mathrm{scale}} = e^{m_{\mathrm{prev}} - m_{\mathrm{new}}}, \qquad \ell_{\mathrm{new}} = \alpha_{\mathrm{scale}} \ell_{\mathrm{prev}} + \sum_{j \in \mathcal{B}} e^{s_j - m_{\mathrm{new}}} \tag{S22-5}
$$

Here, $m_{\mathrm{prev}}$ and $m_{\mathrm{blk}}$ denote the running and current-block maxima, $\alpha_{\mathrm{scale}}$ denotes the rescaling factor, and $\ell_{\mathrm{new}}$ denotes the updated normalization denominator.

<details><summary>Detailed Solution and Numerical Verification</summary>

1. **Exact integer anchor**: Block 1 gives $m_1 = \ln 2$, $\ell_1 = 1.5$, and $\mathrm{acc}_1 = 25$. Block 2 gives $m_2 = \ln 4$ and $\alpha_{\mathrm{scale}} = 0.5$, updating $\ell_2 = 0.75 + 1.25 = 2.0$ and $\mathrm{acc}_2 = 12.5 + 47.5 = 60.0$ for an exact output of $60.0 / 2.0 = \mathbf{30.0}$ (`mental_math_abs_err = 0.0`).
2. **Tiled parity and empty-row guard**: On `(24, 16)` inputs, maximum deviation from full exact attention stays $< 10^{-12}$ (`flash_exact_parity = True`). With finiteness guards enabled, all-`-inf` masked rows report **`all_inf_row_nan_count = 0`** and `all_inf_row_norm = 0.0`.

</details>

**Common Pitfall**: Subtracting `m_prev - m_new` directly on an all-`-inf` causal row evaluates `(-inf) - (-inf)` into NaN; always guard with finiteness checks before subtracting.

<a id="e22-12"></a>

### E22-12 · Prefix KV, DeltaNet 8-Snapshot Rollback, and Lossless Speculative Marginal

`[T4 System · V3 Kernel Run]` | `python3 scripts/omni_lab.py run V3-E22-12 --trace`

**Problem**: Combine [`g31_paged_prefix_async_prefill.py`](../codes/kernels/g31_paged_prefix_async_prefill.py) and [`g32_speculative_exact_sample.py`](../codes/kernels/g32_speculative_exact_sample.py) to verify: (1) zero-leak Prefix KV release; (2) 8-snapshot VRAM for `24L DeltaNet` ($H = 16, d = 128$, BF16) and step-24-to-19 rollback error; (3) lossless speculative sampling for $p = [0.5, 0.3, 0.2]$ and $q = [0.2, 0.6, 0.2]$ via Eqs. `(22-8)`–`(22-11)`.

$$
\mathrm{VRAM}_{\mathrm{snap}} = N_{\mathrm{snap}} L_{\mathrm{lin}} H d^2 b_{\mathrm{dtype}}, \qquad P_{\mathrm{out}}(x) = \min(p(x), q(x)) + (1 - \bar{\alpha}_{\mathrm{acc}})\,p_{\mathrm{res}}(x) = p(x) \tag{S22-6}
$$

Here, $N_{\mathrm{snap}}$ denotes snapshots per stream, $L_{\mathrm{lin}}$ denotes linear-attention layer count, $H$ denotes head count, $d$ denotes state dimension, $b_{\mathrm{dtype}}$ denotes element byte width, $p$ and $q$ denote target and draft distributions, $\bar{\alpha}_{\mathrm{acc}}$ denotes mean acceptance rate, and $p_{\mathrm{res}}$ denotes the normalized residual distribution.

<details><summary>Detailed Solution and Numerical Verification</summary>

1. **Prefix and DeltaNet rollback**: The kernel confirms `prefix_cache_zero_leak = True`. Eight BF16 snapshots cost **`96.0 MiB`** per stream and **`3.00 GiB`** across 32 streams (`6.00 GiB` in FP32). Replaying 3 steps from the step-16 snapshot back to step 19 achieves **`deltanet_rollback_max_err = 0.0`**.
2. **Lossless speculative marginal**: Total acceptance is $\bar{\alpha}_{\mathrm{acc}} = \mathbf{0.7}$ with $p_{\mathrm{res}} = [1, 0, 0]$ and **`0.0`** marginal error. At $\gamma = 4$, expected output is **`2.7731`** tokens per verification round.

</details>

**Common Pitfall**: DeltaNet decay gates are non-invertible, requiring periodic state snapshots for rollback; after a draft rejection, resampling from $p_{\mathrm{res}}$ is essential to keep the output unbiased.

---

## Supplementary Notes for Chapter-End Prompts

- **[`q-e22-02`](../chapters_en/22_streaming-serving-quant-rollback.md#q-e22-02) (Latency Snowball and Minimum Jitter Buffer Increment)**: Eight `80 ms` chunks taking `[65, 70, 155, 62, 60, 58, 60, 60] ms` average `73.75 ms`, giving mean $\mathrm{RTF} = 73.75 / 80 = \mathbf{0.9219}$. With zero initial playback buffer, chunk `0` starts at `65 ms` and chunk $i$ has deadline $65 + 80i\ \mathrm{ms}$. Relative lateness across chunks is `[0, -10, +65, +47, +27, +5, -15, -35] ms`, so chunks `2`–`5` arrive late with peak overshoot **`+65 ms`**. Eliminating all stalls therefore requires at least **`65 ms`** of extra client jitter buffer.
- **[`q-e22-04`](../chapters_en/22_streaming-serving-quant-rollback.md#q-e22-04) (`G30` Parameter Variation Hand-Calc and Zero-`RuntimeWarning` Guard)**: For $\mathbf{s} = [0, \ln 2, \ln 2, \ln 8]$ and $\mathbf{v} = [12, 24, 36, 48]$ with `block_size = 2`, Block 1 gives $m_1 = \ln 2$, $\ell_1 = 0.5 + 1 = 1.5$, and $\mathrm{acc}_1 = 0.5 \times 12 + 24 = 30$. Block 2 gives $m_2 = \ln 8$ and $\alpha_{\mathrm{scale}} = e^{\ln 2 - \ln 8} = 0.25$, updating $\ell_2 = 0.25 \times 1.5 + 0.25 + 1 = 1.625$ (`13/8`) and $\mathrm{acc}_2 = 0.25 \times 30 + 0.25 \times 36 + 48 = 64.5$ (`129/2`), for exact output $64.5 / 1.625 = \mathbf{516 / 13 \approx 39.692}$. Before subtracting the maximum, [`g30_flash_online_softmax.py`](../codes/kernels/g30_flash_online_softmax.py) masks non-finite rows via `np.isfinite` and zeroes both scale and exponential terms, eliminating `RuntimeWarning` and `NaN` from `(-inf) - (-inf)`.
- **[`q-e22-05`](../chapters_en/22_streaming-serving-quant-rollback.md#q-e22-05) (`G31` 32-Stream Full-GQA vs. DeltaNet FP32 Snapshot Audit)**: A 32-layer, $n_{\mathrm{kv}} = 8, d_k = 128$, FP8 (`1 B`) model uses $2 \times 32 \times 8 \times 128 \times 1 = 64\ \mathrm{KiB}$ per token. Over `49,152` tokens, one stream takes exactly $49{,}152 \times 64\ \mathrm{KiB} / 2^{20} = \mathbf{3.000\ GiB}$ (`96.00 GiB` across 32 streams). For `24L DeltaNet` ($H = 16, d = 128$, BF16), 8 snapshots take **`96.00 MiB/stream`** (`3.00 GiB` across 32 streams), doubling in `FP32` (`4 B`) to **`192.00 MiB/stream`** (**`6.00 GiB`** total).
- **[`q-e22-06`](../chapters_en/22_streaming-serving-quant-rollback.md#q-e22-06) (Lossless Speculative Proof and Break-Even Acceptance Threshold)**: For $p = [0.6, 0.2, 0.2]$ and $q = [0.3, 0.5, 0.2]$, acceptance probabilities are $\alpha(x) = [1.0, 0.4, 1.0]$ with $\bar{\alpha}_{\mathrm{acc}} = \mathbf{0.7}$ and $p_{\mathrm{res}} = [1, 0, 0]$, confirming $P_{\mathrm{out}} = p$. At $\gamma = 4$ and $\gamma_{\mathrm{cost}} = 0.15$, solving $(1 + \bar{\alpha} + \bar{\alpha}^2 + \bar{\alpha}^3 + \bar{\alpha}^4) / 1.6 > 1$ yields the break-even threshold $\bar{\alpha}_{\mathrm{acc}} > \mathbf{0.380}$ (exact `0.37995`).
- **[`q-e22-08`](../chapters_en/22_streaming-serving-quant-rollback.md#q-e22-08) (Edge Toolchain Selection and RoPE Left-Shift Proof)**: For an `8 GiB` unified-memory laptop, use `llama.cpp / MLX` with a `Q4_K_M` Thinker and FP16 encoder and vocoder. For a flagship Android phone, use `ExecuTorch / ONNX Runtime Mobile` with a `W4A16` backbone and `FP16/INT8` vocoder to prevent metallic ringing. By rotation-matrix orthogonality $\mathbf{R}_a^\top \mathbf{R}_b = \mathbf{R}_{b-a}$, left-shifting surviving keys by $N_{\mathrm{disc}} = 600$ preserves relative distances and keeps attention dot products exact.
