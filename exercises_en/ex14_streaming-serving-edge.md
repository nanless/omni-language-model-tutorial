# Workbook: Chapter 14: Streaming Serving, Distillation, Quantization & Edge

🌐 [简体中文](../exercises/ex14_streaming-serving-edge.md) ｜ **English**

> This companion workbook collects all **18** zero-GPU exercises and progressive solutions (`E14-01–E14-18`) for [Chapter 14: Streaming Serving, Distillation, Quantization & Edge](../chapters_en/14_streaming-serving-edge.md) in Volume III alongside the main monograph.
>
> - **Back to chapter**: [Chapter 14: Streaming Serving, Distillation, Quantization & Edge](../chapters_en/14_streaming-serving-edge.md)
> - **Check student stubs**: `.venv/bin/python scripts/omni_lab.py check ch14`
> - **List chapter runners**: `.venv/bin/python scripts/omni_lab.py run ch14 --list`

---

### 14.6.3 18 Zero-GPU Exercises (E14-01–E14-18)

All 18 deterministic exercises reproduce offline via [`chapter13_experiments.py`](../codes/chapters/ch13/chapter13_experiments.py) in `< 0.5 s`:

```bash
.venv/bin/python -m codes.chapters.ch13.chapter13_experiments
.venv/bin/python -m codes.chapters.ch13.examples.generate_ch13_audio --check
```

The main text presents **5 essential first-pass skeleton exercises** (`E14-01`, `E14-04`, `E14-10`, `E14-12`, `E14-18`), while the remaining **13 extended exercises** sit in the collapsible drawer immediately below (all `E14-01..E14-18` anchors and reference numbers preserved).

<a id="e14-01"></a>

#### E14-01 `[Warm-up · Pencil & Paper]`: Prefill vs. Decode Roofline Arithmetic Intensity & H100 Ridge Point

H100 SXM provides $3.35\ \mathrm{TB/s}$ HBM3 bandwidth with $989\ \mathrm{TFLOPS}$ (FP16) and $1979\ \mathrm{TFLOPS}$ (FP8) dense peak compute. Using Eq. `(14-1)` and `(14-2)`, compute both hardware ridge points $I^*$, then evaluate a $4096 \times 4096$ FP16 linear layer ($b_w = b_a = 2\ \mathrm{B}$) across single-stream decode ($B = 1, S_{\mathrm{step}} = 1$), batched decode ($B = 32, S_{\mathrm{step}} = 1$), and prefill ($B = 1, S_{\mathrm{step}} = 2048$) for arithmetic intensity, Tensor Core utilization, and regime. The script also reports RTX 4090 (`163.89 FLOP/B`) and Apple M4 Max (`59.34 FLOP/B`).

<details>
<summary>Hint / Key Step / Final Answer</summary>

- **Hint**: For a square $d \times d$ layer with $b_w = b_a = 2$, Eq. `(14-2)` reduces to $I(M) = M / (1 + 2M/d)$.
- **Ridge points**: $I_{\mathrm{FP16}}^* = 989 / 3.35 = \mathbf{295.22\ \mathrm{FLOP/B}}$; $I_{\mathrm{FP8}}^* = 1979 / 3.35 = \mathbf{590.75\ \mathrm{FLOP/B}}$.
- **Final answer**: $M=1$ gives $I = \mathbf{0.9995\ \mathrm{FLOP/B}}$ (**`0.339%`** utilization, bandwidth-bound); $M=32$ gives $I = \mathbf{31.508\ \mathrm{FLOP/B}}$ (`10.67%`, still bandwidth-bound); $M=2048$ gives $I = \mathbf{1024.0\ \mathrm{FLOP/B}} > 295.22$ (**`100.0%`**, compute-bound). Common pitfall: omitting factor `2` for MACs or output activation writes.

</details>

<a id="e14-04"></a>

#### E14-04 `[Warm-up · Pencil & Paper]`: Hop-Normalized RTF, WAV Header Trap & ASG Speculative Speedup

A streaming service flushes a 44-byte WAV header at $14.0\ \mathrm{ms}$ while the first playable PCM frame arrives at $218.0\ \mathrm{ms}$. Eight subsequent chunks with hop $D_{\mathrm{hop}} = 80.0\ \mathrm{ms}$ take $[62, 68, 66, 146, 62, 60, 60, 60]\ \mathrm{ms}$. Using Eq. `(14-5)`, find the silent dead-air gap, mean RTF, RTFx, jitter MAD, and late-chunk / pause counts under `0 ms` and `45 ms` jitter buffers. Then use Eq. `(14-6)` with $K = 4,\ \gamma = 0.12$ to compare exact matching ($\alpha = 0.35$) versus ASG ($\alpha = 0.78$).

<details>
<summary>Hint / Key Step / Final Answer</summary>

- **WAV header & latency snowball**: Silent gap $218.0 - 14.0 = \mathbf{204.0\ \mathrm{ms}}$; mean `73.0 ms`, $\mathrm{RTF} = \mathbf{0.9125}$, $\mathrm{RTFx} = \mathbf{1.096\times}$, 7-gap mean `74.571 ms`, $\mathrm{Jitter}_{\mathrm{MAD}} = \mathbf{20.408\ \mathrm{ms}}$. At `0 ms` buffer, chunks 3–5 arrive `40 / 22 / 2 ms` past fixed deadlines (**`3`** late chunks; wait-and-shift player pauses **`1`** time for `40 ms`); a `45 ms` buffer zeroes both counts.
- **Speculative speedup**: Round cost $1 + 4\times 0.12 = 1.48$; exact match $\mathbb{E}[L_{\mathrm{acc}}]=(1-0.35^5)/0.65=1.530 \Rightarrow \mathbf{1.034\times}$; ASG $\mathbb{E}[L_{\mathrm{acc}}]=(1-0.78^5)/0.22=3.233 \Rightarrow \mathbf{2.185\times}$.

</details>

<a id="e14-10"></a>

#### E14-10 `[Zero-GPU Lab + Hand Calc]`: Subsystem 3 — Vocoder Full-INT4 Snake Cliff & `T-Mimi` Mixed Precision

Run `chapter13_experiments.py` for `E14-10` (`simulate_vocoder_quant_cliff`, $\alpha = 5.0$, Eq. `14-13`) comparing inner INT8 + tail FP32, full INT8, and full INT4 on SI-SDR and $\ge 3.5\ \mathrm{kHz}$ spur ratio. Also hand-compute Meta `T-Mimi`'s RTF and speedup on Galaxy S22 at `4.4 ms` per `80 ms` chunk (vs. CNN-Mimi's `42.1 ms`).

<details>
<summary>Hint / Key Step / Final Answer</summary>

- **Toy vocoder cliff**: Inner INT8 + tail FP32 reaches **`41.54 dB`** SI-SDR (spurs **`-23.19 dB`**); full INT8 drops to `37.33 dB`; full INT4 plunges to **`12.45 dB`** with spurs surging to **`+6.37 dB`** (`+29.56 dB` worse).
- **`T-Mimi` check**: $\mathrm{RTF} = 4.4 / 80.0 = \mathbf{0.055}$ (`18.2×` real-time), achieving $42.1 / 4.4 = \mathbf{9.57\times}$ speedup over CNN-Mimi.

</details>

<a id="e14-12"></a>

#### E14-12 `[★ Advanced · Zero-GPU Lab]`: Curved Spiral Flow ODE Truncation Error & `1.6-bit` Ternary Comparison

Run `chapter13_experiments.py` for `E14-12` on the 2D spiral field $\mathrm{d}(\mathbf{z} - \mathbf{z}_{\mathrm{tgt}})/\mathrm{d}\tau = (-\lambda \mathbf{I} + \omega \mathbf{J})(\mathbf{z} - \mathbf{z}_{\mathrm{tgt}})$ ($\omega = 2.4,\ \lambda = 1.6,\ \mathbf{z}_0 = [-1.2, 0.9]^\top,\ \mathbf{z}_{\mathrm{tgt}} = [1.0, 0.2]^\top$): compute the analytic $\tau=1$ endpoint and compare explicit Euler versus RK2 midpoint at 2 and 16 steps.

Extension hand-check: compare **`KittenTTS 2`** (1.7B parameters at `1.6-bit` ternary, packing 5 weights/byte = `0.20 B/param`, full package `~492 MB` decimal) against keeping the `0.20B` vocoder in **FP16** (`2.0 B/param`) inside `E14-03`'s 9B stack, explaining why backbones tolerate ternary compression while vocoders must hold FP16.

<details>
<summary>Hint / Key Step / Final Answer</summary>

- **Spiral ODE exact solution & error**: $e^{-1.6}\mathbf{R}(2.4)[-2.2, 0.7]^\top + [1.0, 0.2]^\top = \mathbf{[1.2321, -0.2042]^\top}$. Explicit Euler 2-step / 16-step errors are **`2.99541` / `0.13762`** (2-step amplification factor `1.217 > 1`); RK2 midpoint 2-step / 16-step errors drop to **`0.61617` / `0.007787`**.
- **`1.6-bit` ternary vs. vocoder FP16**: 1.7B ternary raw weight mass is $1.7\times 10^9 \times 0.20 = 3.40\times 10^8\ \mathrm{B} \approx \mathbf{324.2\ \mathrm{MiB}}$ (`~492 MB` decimal / `~469 MiB` packaged, `>6×` compression), whereas the 0.20B FP16 vocoder uses only $0.40\times 10^9 / 2^{30} = \mathbf{0.373\ \mathrm{GiB}}$ (**`6.17%`** of `6.035 GiB` total weights), cheaply avoiding Eq. `(14-13)`'s `Snake` buzz cliff.

</details>

<a id="e14-18"></a>

#### E14-18 `[Core · Pencil & Paper]`: Edge 3-Thread Async Pipeline, PLE 3 GiB Phone Cap & Cadence Calibration

Perform three edge omni system audits:

1. `llama.cpp-omni`'s 25 Hz Token2Wav sliding window uses `25` hop tokens plus `3` lookahead frames; compute total window length and algorithmic lookahead latency.
2. Mirroring **Gemma 3n E4B** (and the Apache-2.0 **Gemma 4 E4B** audio subset under PLE offloading), suppose PLE reduces an 8B model to `4.0B` active INT4 parameters ($0.5\ \mathrm{B/param}$), plus decimal `390 MB` ($3.9\times 10^8\ \mathrm{B}$) of audio/vision encoders and `512 MiB` runtime buffers; verify in strict binary `GiB` ($2^{30}\ \mathrm{B}$) whether it fits under the `3.0 GiB` phone ceiling.
3. With thread times LLM `240.0 ms`, TTS `140.0 ms`, and Token2Wav `110.0 ms`, compute serial time, 3-thread steady-state cadence, and throughput gain via Eq. `(14-22)`, and explain why steady-state cadence is not first-utterance `TTFA`.

<details>
<summary>Hint / Key Step / Final Answer</summary>

- **Token2Wav window**: Total $25 + 3 = \mathbf{28}$ tokens, hop `25`; at 25 Hz (`40.0 ms`/frame), 3-frame lookahead latency is $3 \times 40.0 = \mathbf{120.0\ \mathrm{ms}}$.
- **PLE 3 GiB phone cap**: $(4.0\times 10^9\times 0.5 + 3.9\times 10^8 + 512\times 2^{20}) / 2^{30} = 2.92687\times 10^9 / 1.07374\times 10^9 = \mathbf{2.726\ \mathrm{GiB}} < 3.0\ \mathrm{GiB}$, safely inside the smartphone budget.
- **3-thread async pipeline**: Serial total $240.0 + 140.0 + 110.0 = \mathbf{490.0\ \mathrm{ms}}$; steady-state cadence $\max(240, 140, 110) = \mathbf{240.0\ \mathrm{ms}}$; steady-state gain $490.0 / 240.0 = \mathbf{2.042\times}$. **Protocol note**: `240.0 ms` is steady-state inter-chunk cadence once filled; the first chunk still traverses all three stages sequentially.

</details>

<details>
<summary>Extended Exercises: Concurrency, VRAM, Quantization, Distillation, and Sliding KV (13 Problems)</summary>

> Covered IDs: `E14-02`, `E14-03`, `E14-05` to `E14-09`, `E14-11`, `E14-13` to `E14-17`.

<a id="e14-02"></a>

#### E14-02 `[Core · Pencil & Paper]`: Single-GPU Real-Time Concurrency Ceiling Under HBM3 Bandwidth

Deploy a 32-layer, 8-KV-head ($d_k=128$) backbone on 1×H100 ($3.35\ \mathrm{TB/s},\ \eta_{\mathrm{bw}}=0.75$). Compute per-token FP16 KV and evaluate $C=1$ step time plus $C_{\max}^{\mathrm{BW}}$ via Eq. `(14-3)` for 10-minute calls across: (1) 7.6B dense FP16, 12.5 Hz, 8K; (2) 3.3B active MoE FP8 (FP8 KV), 12.5 Hz, 8K; (3) 7.6B dense FP16, 50 Hz dual-track, 60K.

- **Reference answer**: Per-token KV is **`128.0 KiB`** (`64.0 KiB` FP8), effective BW `2512.5 GB/s`. (1) **`6.477 ms`**, cap **`173`** streams; (2) **`1.527 ms`**, cap **`368`** streams (80 GiB VRAM caps earlier at `~96`); (3) 20 ms budget `50.25 GB` collapses cap to **`4`** streams.

<a id="e14-03"></a>

#### E14-03 `[Core · Pencil & Paper]`: Dual-Stream Thinker–Talker Binary VRAM Ledger & Context Token Tax

Using Eq. `(14-4)` in binary `MiB / GiB`, audit single-stream RAM for a 9B edge stack: 8B Thinker `Q4_K_M` (`0.56 B/param`, 36L, 8 KV heads, $d_k=128, S=8192$), FP16 Talker 0.35B (20L, 4 KV heads, $d_k=64, S=2048$), FP16 encoder 0.45B, FP16 vocoder 0.20B, FP16 KV, and `2560 MiB` runtime buffers. Also count 10-minute tokens at 12.5 Hz half-duplex, 12.5 Hz full-duplex, and 50 Hz half-duplex.

- **Reference answer**: Thinker weights `4.172 GiB` + other FP16 `1.863 GiB` = **`6.035 GiB`** (vocoder `0.373 GiB` = **`6.17%`**); Thinker KV **`1152.0 MiB`** (`0.0` diff vs. Ch. 0/1), Talker KV **`40.0 MiB`**; total **`9.699 GiB`** (fits 12 GiB). 10-min tokens: **`7,500` / `15,000` / `30,000`**.

<a id="e14-05"></a>

#### E14-05 `[Warm-up · Pencil & Paper]`: Disaggregated Serving Speedup Check & Hidden-State IPC Inflation

Verify `vLLM-Omni`'s Qwen3-Omni TTFA cut from `426,078 ms` to `1,164 ms`, Qwen3-TTS speedup from HF `15,513 ms` to `64 ms`, and `SGLang-Omni` $\mathrm{RTFx}$ at $\mathrm{RTF} = 0.0513$; then compute 32-stream 12.5 Hz IPC bandwidth for 4096-D FP16 hidden states vs. 4 B IDs via Eq. `(14-7)`.

- **Reference answer**: TTFA cut **`99.73%`**, Qwen3-TTS speedup **`242.39×`**, `SGLang-Omni` $\mathrm{RTFx} = \mathbf{19.49\times}$; $\mathrm{BW}_{\mathrm{hid}} = \mathbf{3.277\ \mathrm{MB/s}}$ vs. $\mathrm{BW}_{\mathrm{id}} = \mathbf{1.6\ \mathrm{KB/s}}$, exact ratio **`2048.0×`**.

<a id="e14-06"></a>

#### E14-06 `[Core · Pencil & Paper]`: `VoxServe` 132-SM Spatial Partitioning & Three-Lane SLO Goodput

In Eq. `(14-8)`, set $S_{\mathrm{tot}}=132,\ R_{\mathrm{LM}}^0=58.8,\ \beta_{\mathrm{LM}}=0.55,\ R_{\mathrm{cod}}^0=160.0,\ \beta_{\mathrm{cod}}=0.82$, async $\eta_{\mathrm{host}}=1.0$ (sync `0.78`), 90% $\eta_{\mathrm{urg}}=0.97$, 99% at `0.917×` of 90%, and unpartitioned serial at `50.0 × 0.84` and `× 0.72`. Compare `132/0`, `116/16`, `100/32` async, and `100/32` sync.

- **Reference answer**: `132/0` yields **`42.00 / 30.24 req/s`**; `116/16` codec bottleneck drops to **`27.50 req/s`**; `100/32` async peaks at **`48.56 / 44.53 req/s`** (`+47.3%` p99 vs. unpartitioned); `100/32` sync drops to **`37.87 / 34.73 req/s`**.

<a id="e14-07"></a>

#### E14-07 `[Zero-GPU Lab]`: Symmetric/Asymmetric Uniform Quantization & Per-Channel Outlier Rescue

Run `E14-07` (seed `1207`, Eq. `14-9`–`14-11`): check 4096-point sine symmetric INT8/INT4 SQNR against $6.02B+1.76\ \mathrm{dB}$, 2048-point ReLU symmetric vs. asymmetric INT4, and a $32\times 64$ weight matrix with a `12×` outlier channel under per-tensor vs. per-channel INT4.

- **Reference answer**: 8-bit theory **`49.93 dB`**, measured **`49.95 dB`** (INT4 **`25.09 dB`**); ReLU INT4 symmetric `17.63 dB` → asymmetric **`24.31 dB`** (`+6.68 dB`); outlier matrix per-tensor `7.25 dB` → per-channel **`18.92 dB`** (`+11.66 dB`).

<a id="e14-08"></a>

#### E14-08 `[Zero-GPU Lab]`: Subsystem 1 — LLM Backbone "Lexical Blindspot" Simulator

Run `E14-08` (seed `1208`, `simulate_llm_lexical_blindspot`) on 500 32D latent samples with lexical axis `±2.40` and emotion subspace `±0.36`, comparing FP16, 6-bit, and 4-bit (toy extrapolation).

- **Reference answer**: FP16 lexical `100.0%`, emotion `89.0%`; 6-bit lexical delta `0.0 pp`, emotion **`-3.6 pp`**; 4-bit lexical still `0.0 pp`, emotion collapses **`-34.0 pp`**.

<a id="e14-09"></a>

#### E14-09 `[Zero-GPU Lab]`: Subsystem 2 — Audio Encoder `W4A8` vs. `W4A4` High-Frequency Fricative Degradation

Run `E14-09` (seed `1209`, `simulate_encoder_w4a8_vs_w4a4`) on 8 dB SNR 16 kHz speech containing 4.5–6.5 kHz voiceless fricatives, comparing `W4A8` vs. `W4A4` on activation SQNR, SI-SDR, and $\ge 3.5\ \mathrm{kHz}$ fricative error.

- **Reference answer**: `W4A8` achieves **`26.71 dB`** activation SQNR, **`26.57 dB`** SI-SDR, and **`-18.84 dB`** fricative error; `W4A4` collapses to **`8.59 dB`**, **`9.89 dB`**, and **`-2.06 dB`** (`+16.78 dB` worse).

<a id="e14-11"></a>

#### E14-11 `[★ Advanced · Zero-GPU Lab]`: Second-Order Hessian Sensitivity & DP Optimal Mixed Precision

Run `E14-11` (`hessian_mixed_precision_allocator`, Eq. `14-12`) on 4 equal-size layers with curvatures `[1, 2, 80, 2000]`, average budget $\bar{B} = 8.0$, and candidates `{4, 8, 16}` to find the DP optimum vs. uniform 8-bit.

- **Reference answer**: Across 32 feasible allocations, **`[4, 4, 8, 16]`** minimizes total perturbation to **`0.408216`** vs. uniform 8-bit's `0.77091` (**`1.89×`** lower distortion at identical memory).

<a id="e14-13"></a>

#### E14-13 `[★ Advanced · Lab + Hand Calc]`: MeanFlow PDE Identity, Shortcut Self-Consistency & 1-Step LSD Speedup

Run `E14-13` (Eq. `14-16`–`14-18`) verifying MeanFlow residual at $(\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) = (0.25, 0.75)$, Shortcut residual at $\delta=0.5$, and 1-step LSD / 2-step MeanFlow errors; also hand-compute streaming RTF at `3.2 ms/NFE` and `80.0 ms` hop for 16-step + $2\times$ CFG, 2-step distilled, and 1-step LSD.

- **Reference answer**: MeanFlow residual **`6.36e-11`**, Shortcut residual **`0.0`**, while 1-step LSD and 2-step MeanFlow match exact targets to machine precision. Streaming RTF: 16-step + CFG (32 NFE) **`1.280`** (non-real-time) → 2-step **`0.080`** (`16.0×`) → 1-step LSD **`0.040`** (**`32.0×`**).

<a id="e14-14"></a>

#### E14-14 `[★ Advanced · Lab + Hand Calc]`: `Triage` Pre-Prefill Closed-Form Linear Attention Pruning

Run `E14-14` (seed `1214`, `triage_closed_form_pruner`, Eq. `14-19`) on 12D features (300 calibration / 200 test), ridge $\lambda = 0.01$ (unpenalized intercept), keeping $\rho_{\mathrm{keep}} = 35.5\%$ (71/200 frames). Check test $R^2$, retained importance, reversed-label control, extended window from `22.0 min`, and quadratic attention FLOP reduction.

- **Reference answer**: Test $R^2 = \mathbf{0.809}$, retained importance **`79.38%`** (reversed control `-0.942` and `34.62%`); effective window $22.0 / 0.355 = \mathbf{61.97\ \mathrm{min}}$, quadratic attention reduction $1 - 0.355^2 = \mathbf{87.4\%}$.

<a id="e14-15"></a>

#### E14-15 `[★ Advanced · Zero-GPU Lab]`: `AudioTETRIS` Acoustic Geometric Transition Pruning vs. Uniform Striding

Run `E14-15` (seed `1215`, `audiotetris_transition_pruner`, Eq. `14-20`) on a 120-frame sequence containing 10 consonant bursts `[7, 16, 29, 43, 52, 67, 79, 88, 103, 113]` at `75.0%` pruning, comparing local transitions vs. uniform $4\times$ striding.

- **Reference answer**: Uniform $4\times$ striding hits only `16 / 52 / 88` (**`30.0%`** recall, `31.62%` energy); Eq. `(14-20)` achieves **`100.0%`** recall (10/10 bursts, **`88.09%`** energy).

<a id="e14-16"></a>

#### E14-16 `[★ Advanced · Hand Calc + Lab]`: `SPAR-K` Periodic Early Exit & Layerwise `AudioKV` Compression

Solve two parts using Eq. `(14-21)` and `(14-21b)` (`chapter13_experiments.py`). First, on a 32-layer model over 120 frames ($L_{\mathrm{exit}}=16,\ \delta_{\mathrm{sh}}=0.06,\ \lambda_{\mathrm{kv}}=0.94,\ \kappa_{\mathrm{ref}}=0.08$), compare naive continuous exit against periodic full refresh ($P=4$) on peak drift and compute savings. Second, for a 32L, 8-KV-head, $d_k=128, S=16384$ FP16 cache keeping `25%` on the first 12 layers and `60%` on the last 20 layers, compute compressed MiB and percent saved.

- **Reference answer**: (1) Naive exit climbs toward `1.0` (120-frame peak **`0.9994`**), while `SPAR-K` steady-state peak stays **`0.1815`** (**`5.51×`** lower) with **`37.5%`** layer compute saved; (2) full `2048.0 MiB` shrinks to `15` effective layers = **`960.0 MiB`** (**`53.12%`** saved).

<a id="e14-17"></a>

#### E14-17 `[Zero-GPU Lab + Hand Calc]`: `llama.cpp-omni` Sliding-Window KV Hysteresis Eviction & RoPE Suffix Shift

With $N_{\mathrm{keep}}=256$ and watermarks `4000 / 3500`, stream 45 100-token multimodal units and hand-compute eviction count, cumulative discarded tokens, and final $n_{\mathrm{past}}$; then run `E14-17` (seed `1217`, 64D vectors, $m=3850, n=3610, N_{\mathrm{disc}}=600$) to verify Eq. `(14-23)` shift error vs. unshifted distortion.

- **Reference answer**: Evictions fire at units 38 and 44 (**`2`** evictions, 6 units / `600` tokens each, cumulative **`1200`** discarded, offset `1200`), ending at $n_{\mathrm{past}} = \mathbf{3556}$; shifted dot product matches to machine precision, while unshifted phase-gap distortion reaches **`2.6508`**.

</details>

<a id="cap-14"></a>

#### CAP-14 `[System Design · Capstone]`: H100 & Edge `200 ms` Three-Pool Serving and Heterogeneous Quantization Architecture

> **Back to Core Theory**: Review [Chapter 14 §14.2 Stage Disaggregation & SM Partitioning](../chapters_en/14_streaming-serving-edge.md#sec-14-2) and [§14.3–§14.5 Heterogeneous Quantization & Edge Deployment](../chapters_en/14_streaming-serving-edge.md#sec-14-3) before completing the architecture trade-offs and sizing budget.

**Engineering Scenario**: Design a cloud-edge streaming inference architecture for a live voice assistant team serving two target runtimes. First, a **cloud production rack** built on single-GPU `80 GiB` H100 nodes (scaling to multi-GPU pools) must hold **`TTFA <= 200 ms`** at `B = 32` concurrent streams (`8K` audio context), measured at the first playable PCM sample with at least `15 GiB` of VRAM headroom per card. Second, an **offline edge fallback** on a `16 GiB` laptop (plus a `<= 3 GiB` flagship phone profile) must sustain unbounded full-duplex dialogue without metallic buzz, smeared sibilants, or long-turn attention collapse.

**Required Deliverables**:
1. Build a **7-stage `200 ms` first-packet time ledger** and a **`B = 32` bandwidth-and-VRAM dual-wall budget**. State the exact boundary between three-pool disaggregation (`vLLM-Omni / SGLang-Omni`) and single-GPU `VoxServe 100/32 SM` spatial partitioning, and justify zero-copy hidden-state transport across pools.
2. Specify a **three-subsystem heterogeneous quantization plan** across Thinker, audio encoder, and vocoder. Explain why keeping the vocoder in FP16/FP32 is economically tiny using outlier dead-zone math and `Snake` second-harmonic amplification, and place `IntMeanFlow` (`2–4 NFE`) plus `SPAR-K` periodic refresh inside the pipeline.
3. Design the on-device `llama.cpp-omni` three-thread async pipeline, `4000/3500` dual-watermark sliding eviction, and `-N_disc` RoPE backward rotation (including whole multimodal unit alignment), then list silicon fallback checkpoints against [HB-04 §3](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-3) and [HB-04 §5](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-5).

**Two Production Post-Mortems (Required)**:
- **Failure Drill A (Fake TTFA + Latency Snowball)**: After canary launch, HTTP dashboards report `TTFB = 14 ms` and mean `RTF = 0.88`, yet agents hear audible clicks every few seconds and p99 throughput collapses under a `116/16 SM` split. Identify every root cause and write verifiable remediation settings.
- **Failure Drill B (Blanket INT4 + Missing RoPE Shift)**: The mobile team compresses the entire 9B stack to per-tensor INT4 to save RAM. Twenty minutes into a call, sibilants dissolve into gritty hiss, vowels ring with metallic buzz, and responses turn incoherent. Diagnose both acoustic and attention failures and write a step-by-step fix checklist.

<details>
<summary>100-Point Self-Grading Rubric & Key Checkpoints (Expand to Verify)</summary>

| Grading Dimension | Max Points | Full-Credit Standard (Deduct for Missing Quantitative Evidence) |
|---|---:|---|
| **1. Dual-Wall Capacity & `200 ms` Ledger** | `25` | Closes all 7 stages to `200 ms` (client, SFU, encoder, Thinker, Talker, WOLA, downlink/PLC); computes $\min(C_{\max}^{\mathrm{BW}}, C_{\max}^{\mathrm{VRAM}})$ with strict binary `GiB` vs. decimal `GB/s` conversion; defines the three-pool vs. `100/32 SM` boundary and `2,048×` hidden-state SHM/NCCL transport. |
| **2. Heterogeneous Quantization & Speedup Stack** | `25` | Assigns Thinker (`FP8`/`Q4_K_M` + emotion probe), encoder (`W4A8`/dynamic INT8, banning `W4A4`), and vocoder (`FP16/FP32` or `T-Mimi` FP32 tail); explains `[100,2,1,1]` dead-zone zeroing and `Snake` second-harmonic amplification; integrates `IntMeanFlow` `2–4 NFE` and `SPAR-K` refresh. |
| **3. Edge Three-Thread & Sliding RoPE Design** | `25` | Maps LLM/TTS/T2W steady-state cadence and `break_event` barge-in; specifies pinned anchors, `4000/3500` hysteresis, whole-unit eviction, and surviving-key rotation $\mathbf{R}(-N_{\mathrm{disc}})$; includes Apple ANE, Hexagon, and Dimensity fallback plus thermal checks. |
| **4. Two Production Post-Mortems & Fixes** | `25` | **Drill A**: Pinpoints the 44-byte WAV header `TTFB` trap (switch to first playable PCM `TTFA`), single-spike latency snowballs (keep `RTF <= 0.70` + jitter buffer), and `116/16 SM` vocoder starvation (restore async `100/32 SM`); **Drill B**: Pinpoints vocoder INT4 `Snake` buzz, per-tensor outlier sibilant zeroing (switch to per-channel + FP32 tail), and missing RoPE shift flipping relative attention offsets. |

- **Self-assessment bands**: `90–100` ready to ship; `75–89` tighten memory unit conversions or quantitative remediation parameters; `< 75` review [Chapter 14 §14.2–§14.5](../chapters_en/14_streaming-serving-edge.md#sec-14-2) and recompute the dual ledger against [`ecosystem.html#tab-ops`](../site_en/ecosystem.html#tab-ops).

</details>

---

> **If You Remember Only 3 Things & Next Chapter Navigation**
>
> 1. **Decode Tracks Bandwidth, Concurrency Tracks the Tighter Wall & Real-Time Tracks Hop**: Single-stream autoregressive decoding is HBM bandwidth-bound (`< 1%` H100 compute utilization); cap concurrency at $\min(C_{\max}^{\mathrm{BW}}, C_{\max}^{\mathrm{VRAM}})$ using consistent decimal/binary units, and monitor first playable PCM (`TTFA`), hop-normalized `RTF`, and inter-chunk latency (`ICL`) to avoid the 44-byte WAV-header trap and latency snowballs.
> 2. **Never Quantize All Three Subsystems Uniformly**: Thinker tolerates `FP8`, `Q4_K_M`, or 1.6-bit ternary (verify emotion retention); the audio encoder needs `W4A8` or dynamic `INT8` to prevent 4–7 kHz sibilant smearing; and the tiny `1%–6%` vocoder stays in **FP16** (or `T-Mimi` FP32 tail) to avoid the `Snake` metallic-buzz cliff.
> 3. **Few-Step Flows, Dynamic Compute & Sliding KV Fit Omni Models on the Edge**: Use three-pool disaggregation or single-GPU `100/32 SM` partitioning in the cloud, `2–4 NFE` flow distillation with `SPAR-K` periodic full-depth refresh, and `4000/3500` dual-watermark sliding KV plus `-N_disc` RoPE backward rotation for unbounded on-device dialogue.
>
> **Next Chapter Navigation**: With streaming engines, heterogeneous quantization, and edge deployment in place, advance to **[Chapter 15: Datasets, Quantitative Benchmarks, Evaluation Red Lines & System Selection](../chapters_en/15_evaluation-benchmarks-selection.md)** to disarm cross-panel `0.83`-point MOS drift, `+68 pp` unilateral normalizer WER bugs, and hidden L3/L4 license vetoes.

---
