# Chapter 14: Streaming Inference Engines, Few-Step Distillation, Heterogeneous Quantization & Edge Deployment

🌐 [简体中文](../chapters/14_streaming-serving-edge.md) ｜ **English**

An H100 GPU rated at nearly a thousand TFLOPS often uses less than one percent of its matrix compute units during a single-stream real-time conversation with a 7B omni-modal speech model. Once concurrency rises, however, memory bandwidth and vocoder queuing jitter quickly push Time-to-First-Audio past the 200 ms threshold. Moving that model onto an edge device with uniform 4-bit quantization introduces harsh metallic buzzing in synthesized speech and quietly destroys emotion recognition even while text metrics appear flat.

This chapter opens Part V (Production Deployment & Acceptance)—**streaming inference engines, few-step distillation, heterogeneous quantization, and on-device deployment**. It answers five core engineering questions: why streaming decode hits the HBM bandwidth wall, how disaggregated serving and single-GPU SM spatial partitioning tame tail latency, why the three subsystems require heterogeneous quantization, how few-step flow-matching distillation and dynamic pruning reduce compute, and how edge runtimes sustain real-time interaction inside tight RAM via sliding-window KV eviction and RoPE suffix shifting.

> **Prerequisites & Dual-Track Reading Guide**: This chapter spans **Gate 1B + 2b + 3**. Readers should know PCM quantization SQNR, crest factor, KV-cache byte arithmetic, and 1D RoPE from [Chapter 0](00_math-foundations.md), the primary KV-VRAM ledger and hop-normalized RTF from [Chapter 1](01_problem-definition.md), OT-CFM straight-flow basics from [Chapter 5 §5.2](05_tts-speech-generation.md#sec-5-2), and neural codecs plus Thinker–Talker dual-system architectures from Chapters 3–4. Under our dual-track layout, the **core track** covers §14.1–§14.3 and §14.5–§14.6; on a first read you may skip `[★★ Advanced]` §14.4 (few-step flow-matching distillation and long-audio dynamic compute) and the second-order Hessian derivation at the end of §14.3.1. Full engine comparisons and edge SoC tables live in [`ecosystem.html`](../site_en/ecosystem.html) and Layer-2 Handbook [`HB-04`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md). The three pure-NumPy zero-GPU kernels are [`kv_cache_vram.py`](../codes/chapters/ch13/core/kv_cache_vram.py), [`hetero_quantization.py`](../codes/chapters/ch13/core/hetero_quantization.py), and [`consistency_pruning_toy.py`](../codes/chapters/ch13/core/consistency_pruning_toy.py); all 18 exercises run via [`chapter13_experiments.py`](../codes/chapters/ch13/chapter13_experiments.py), paired with the zero-install browser lab [**Lab 6: Heterogeneous Quantization Vocoder Audition & VRAM Concurrency Calculator**](../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en).

> **Beginner Four-Yardstick Quick-Scan Card (Establish These Four Rulers First; Full Specs in [Chapter 15](15_evaluation-benchmarks-selection.md))**
>
> - **(1) Speed Yardstick (`RTF` & `TTFA`)**: Streaming real-time factor $\mathrm{RTF} = T_{\mathrm{comp}} / D_{\mathrm{hop}}\ (\downarrow)$ normalizes by **new audio frame-hop duration** $D_{\mathrm{hop}}$ (the fresh slice of speech emitted each step; inverse $\mathrm{RTFx} = 1/\mathrm{RTF}\ (\uparrow)$). Time-to-First-Audio $\mathrm{TTFA}\ (\downarrow)$ counts until the first playable PCM (uncompressed raw waveform) frame arrives, not a premature 44-byte WAV header flush (an empty shipping box label with no audio inside yet, i.e., fake $\mathrm{TTFB}$).
> - **(2) Stability Yardstick (`ICL`, `Jitter`, & `Goodput`)**: Mean $\mathrm{RTF} < 1$ does not guarantee stutter-free playback. Track inter-chunk latency $\mathrm{ICL}_i\ (\downarrow)$, jitter $\mathrm{Jitter}\ (\downarrow)$, and zero-stall request rate under a $\mathrm{TTFA}$ cap, $\mathrm{Goodput}_{\mathrm{SLO}}\ (\uparrow)$.
> - **(3) Memory Yardstick (`N7` Unit Convention)**: VRAM, RAM, and KV cache strictly use binary `MiB` ($2^{20}\ \mathrm{B}$) and `GiB` ($2^{30}\ \mathrm{B}$); audio bitrates, download package sizes, and network throughput use decimal `bps/kbps`, `MB`, and `MB/s`.
> - **(4) Listening Yardstick (Evaluation Red Line #4)**: Before shipping quantized or few-step distilled models, never sign off on transcription WER or translation chrF alone—always probe paralinguistic emotion, high-frequency fricative fidelity, and scale-invariant signal-to-distortion ratio $\mathrm{SI\text{-}SDR}\ (\uparrow)$.

### Chapter Highlights Quick Index

| Chapter Highlight | Equations | Figures | Experiments / Exercises |
|---|---|---|---|
| Prefill/Decode Roofline, Dual-Stream KV, Latency Snowball & Speculative Decoding ([§14.1](#sec-14-1)) | Eq. (14-1)–Eq. (14-6) | Fig. 59, Fig. 14-SVG | [`E14-01`](#e14-01)–[`E14-04`](#e14-04) |
| Production Disaggregated Serving, Hidden-State IPC & Single-GPU SM Partitioning ([§14.2](#sec-14-2)) | Eq. (14-7)–Eq. (14-8) | Fig. 125, Fig. 60 | [`E14-05`](#e14-05), [`E14-06`](#e14-06) |
| 3-Subsystem Heterogeneous Quantization, 1.6-bit Ternary Size & BigVGAN Snake Cliff ([§14.3](#sec-14-3)) | Eq. (14-9)–Eq. (14-13) | Fig. 126, Fig. 61, Lab 6 | [`E14-07`](#e14-07)–[`E14-11`](#e14-11) |
| Few-Step Flow Distillation, SPAR-K Periodic Exit & Edge Sliding KV/RoPE Shift ([§14.4–§14.5](#sec-14-4)) | Eq. (14-14)–Eq. (14-23) | Fig. 62, Fig. 63, Fig. 127, Fig. 64 | [`E14-12`](#e14-12)–[`E14-18`](#e14-18) |

### Chapter Core Symbol Quick Reference

| Symbol | Meaning & Engineering Role | Unit / Range |
|---|---|---|
| $P_{\max},\; B_{\mathrm{HBM}},\; I,\; I^*$ | Hardware peak compute, HBM bandwidth, arithmetic intensity, and Roofline ridge point | `TFLOPS`, `TB/s`, `FLOP/B` |
| $M,\; B,\; S_{\mathrm{step}},\; C_{\max}$ | Step token rows $B \cdot S_{\mathrm{step}}$, concurrency, step length, and real-time concurrency cap | Positive integers, streams |
| $W_{\mathrm{bytes}},\; K_{\mathrm{tok}},\; \eta_{\mathrm{bw}}$ | Active weight bytes per step, full-layer KV bytes per token, and bandwidth efficiency | `B`, `KiB`, $(0, 1]$ |
| $D_{\mathrm{hop}},\; \mathrm{TTFA},\; \mathrm{ICL}_i$ | Audio frame hop duration, first playable PCM arrival latency, and inter-chunk arrival gap | `ms` |
| $\alpha,\; K,\; \gamma,\; S_{\mathrm{spec}}$ | Speculative per-step acceptance rate, draft length, draft-to-target cost ratio, and speedup | $[0, 1)$, positive integer, $>0$ |
| $\Delta_B,\; \mathrm{CF},\; \mathrm{SQNR}_{\mathrm{dB}}$ | $B$-bit uniform quantization step, signal crest factor, and signal-to-quantization-noise ratio | Real, dimensionless / `dB`, `dB` |
| $\alpha_{\mathrm{snk}}$ ($\alpha$ in Eq. 14-13) | BigVGAN `Snake` periodic activation frequency parameter | Positive real (typically $5.0$) |
| $P,\; \lambda_{\mathrm{kv}},\; \delta_{\mathrm{sh}},\; \kappa_{\mathrm{ref}}$ | `SPAR-K` refresh period, drift decay, shallow drift injection, and full-refresh reset factor | Positive integer, $(0, 1)$, $>0$ |
| $N_{\mathrm{keep}},\; N_{\mathrm{disc}},\; \mathbf{R}(\cdot)$ | Edge sliding-window pinned prefix, eviction count, and orthogonal RoPE rotation matrix | Token count, orthogonal matrix |

---

<a name="sec-14-1"></a>

## 14.1 Hardware Physics of Streaming Inference: Prefill/Decode Roofline, Dual-Stream KV Increments & Streaming Latency Snowball

Unlike text-only LLMs that execute one prefill followed by a single token-by-token autoregressive loop, an omni-modal speech model forms a **multi-rate stateful streaming compute graph**. Continuous waveforms enter a causal encoder at 16–24 kHz, merge with video and text tokens at 12.5–50 Hz inside a Thinker backbone, and then flow through a Talker acoustic backbone and a causal or flow-matching vocoder to synthesize 24 kHz waveforms chunk by chunk.

Reliable capacity planning for this pipeline begins with the hard physical limits of the hardware Roofline model and the memory ledger.

<a name="sec-14-1-1"></a>

### 14.1.1 Physical and Information-Theoretic Intuition: Why Streaming Audio Decode Stalls on the HBM Bandwidth Wall

Picture a datacenter GPU as a huge kitchen staffed by a hundred elite chefs. The matrix compute units (Tensor Cores) set how fast the chefs chop and cook, while High-Bandwidth Memory (HBM3) is the single corridor hauling ingredients from cold storage to the stoves. Every omni-modal turn passes through two completely different regimes.

During **Prefill**, the system bundles several seconds of finished user audio, video frames, and a long system prompt, computing thousands of tokens in one batch. Ingredients cross the corridor once to cook thousands of dishes, keeping every chef busy; raw compute is the bottleneck.

During **Streaming Decode**, the model must emit the next text or acoustic token every 40–80 ms to match speaker playback. For every single token generated, the GPU must stream billions of weights down the HBM corridor just to multiply them by one lonely vector. The chefs stand idle almost the entire time waiting for ingredients; swapping in a GPU with double the TFLOPS—without wider memory bandwidth—leaves single-stream audio speed virtually unchanged.

<a name="sec-14-1-2"></a>

### 14.1.2 Core Groups 1 & 2: Roofline Arithmetic Intensity, H100 `1%` Utilization Root Cause & Real-Time Concurrency Ceiling

**Arithmetic Intensity** $I$ has a straightforward definition: **how many floating-point operations are performed per byte transferred from memory**, measured in $\mathrm{FLOP/B}$. Warm up on a tiny $4 \times 4$ FP16 linear layer: the $16$ weights take $32\ \mathrm{B}$, each forward pass performs $2 M \times 4 \times 4 = 32M\ \mathrm{FLOP}$ of multiply-adds, and activation reads/writes move $2M(4+4) = 16M\ \mathrm{B}$. At single stream ($M=1$), $I = 32/(32+16) = \mathbf{0.67\ \mathrm{FLOP/B}}$; batching $M=32$ streams reads the weights only once, lifting intensity to $1024/544 \approx \mathbf{1.88\ \mathrm{FLOP/B}}$.

#### Core Equation 1: Roofline Dual Ceilings, Ridge Point & Linear-Projection Arithmetic Intensity (`E14-01`)

Real GPU speed is clamped by two ceilings at once: the compute ceiling $P_{\max}$ (the chefs' top chopping speed) and the supply ceiling $I \cdot B_{\mathrm{HBM}}$ (hauling $B_{\mathrm{HBM}}$ bytes per second while executing $I$ operations per byte). Attainable performance equals the lower of the two, and setting $I^* \cdot B_{\mathrm{HBM}} = P_{\max}$ solves their intersection ridge point $I^*$:

$$
P_{\mathrm{att}}(I) = \min\!\left(P_{\max},\; I \cdot B_{\mathrm{HBM}}\right), \qquad I^* = \frac{P_{\max}}{B_{\mathrm{HBM}}} \tag{14-1}
$$

> **Symbol quick-key**: $P_{\max}$ denotes peak hardware matrix compute (`FLOP/s`), $B_{\mathrm{HBM}}$ denotes peak HBM bandwidth (`B/s`), $I^*$ denotes the hardware ridge point where both ceilings intersect (`FLOP/B`), and $P_{\mathrm{att}}(I)$ denotes attainable compute at arithmetic intensity $I$.

For a linear projection $\mathbf{Y} = \mathbf{X}\mathbf{W}^\top$ with concurrency $B$ and per-step token count $S_{\mathrm{step}}$ (total step rows $M = B \cdot S_{\mathrm{step}}$), each multiply-add counts 1 multiply + 1 add (`2 FLOP`), giving $2 M d_{\mathrm{in}} d_{\mathrm{out}}$ total operations. Memory traffic sums three transfers—reading weights $b_w d_{\mathrm{in}} d_{\mathrm{out}}$, reading inputs $b_a M d_{\mathrm{in}}$, and writing outputs $b_a M d_{\mathrm{out}}$—and dividing numerator and denominator by $M d_{\mathrm{in}} d_{\mathrm{out}}$ yields exact arithmetic intensity:

$$
I(M, d_{\mathrm{in}}, d_{\mathrm{out}}) = \frac{2 M d_{\mathrm{in}} d_{\mathrm{out}}}{b_w d_{\mathrm{in}} d_{\mathrm{out}} + b_a M (d_{\mathrm{in}} + d_{\mathrm{out}})} = \frac{2}{\dfrac{b_w}{M} + b_a\!\left(\dfrac{1}{d_{\mathrm{out}}} + \dfrac{1}{d_{\mathrm{in}}}\right)} \tag{14-2}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit & Typical Range |
|---|---|---|---|
| $P_{\max},\; B_{\mathrm{HBM}}$ | Hardware | Peak dense matrix compute and peak HBM bandwidth | `FLOP/s` (H100 FP16 `989 TFLOPS`), `B/s` (`3.35 TB/s`) |
| $I^*,\; P_{\mathrm{att}}(I)$ | Target | Ridge point separating bandwidth/compute regimes and attainable compute | `FLOP/B` (H100 FP16 `295.22` / FP8 `590.75`), `FLOP/s` |
| $M = B \cdot S_{\mathrm{step}}$ | Input | Total tokens processed in parallel per GEMM step | Positive integer ($M=1$ decode, $M=2048$ prefill) |
| $d_{\mathrm{in}},\; d_{\mathrm{out}}$ | Architecture | Linear layer input and output hidden dimensions | Positive integers (typically `4096`) |
| $b_w,\; b_a$ | Precision | Byte width per weight parameter and per activation element | `B` (FP16 `2`, FP8 `1`, INT4 weights `0.5`) |

> **30-Second Regime Comparison Table (H100 SXM, FP16 Ridge $I_{\mathrm{FP16}}^* = 295.22\ \mathrm{FLOP/B}$, $4096\times 4096$ Square Layer, `E14-01`)**:

| Inference Regime | Step Rows $M$ | Intensity $I$ (`FLOP/B`) | Tensor Core Util. | Hardware Regime & Engineering Meaning |
|---|---:|---:|---:|---|
| **Single-Stream Decode** | `1` | **`0.9995`** | **`0.339%`** (`< 1%`) | Deep in bandwidth wall; `> 99.6%` compute idles on HBM reads |
| **Batched Decode** | `32` | **`31.508`** | `10.67%` | Amortizes weights `31.5×`, still bandwidth-bound |
| **Ridge Crossover** | **`345`** | **`295.22`** | `100.0%` | Exact crossover; identical $M^*$ for FP16 and FP8 |
| **Long-Audio Prefill** | `2048` | **`1024.0`** | **`100.0%`** | Fully inside compute plateau, saturating Tensor Cores |

<details data-pdf-mode="open-compact">
<summary>Algebraic Simplification and Ridge Solution: Why H100 FP16 and FP8 Share Crossover Batch Size 345</summary>

For a square layer $d_{\mathrm{in}} = d_{\mathrm{out}} = d = 4096$ with $b_w = b_a = b$, multiplying top and bottom of Eq. `(14-2)` by $M$ gives:

$$
I(M) = \frac{2}{\dfrac{b}{M} + \dfrac{2b}{d}} = \frac{2M}{b\,(1 + 2M/d)}
$$

- **FP16 critical batch ($b = 2$)**: This reduces to $I_{\mathrm{FP16}}(M) = \frac{M}{1 + 2M/4096}$. Setting $I_{\mathrm{FP16}}(M^*) = I_{\mathrm{FP16}}^* = 295.22$ gives $M^*(1 - 2\times 295.22/4096) = 295.22$, solving to $M^* = 295.22/0.85585 \approx \mathbf{344.9 \approx 345}$ (small-batch approximation ignoring activations: `295`).
- **FP8 cancellation insight ($b = 1$)**: Halving byte width doubles arithmetic intensity, $I_{\mathrm{FP8}}(M) = 2 I_{\mathrm{FP16}}(M)$, while H100 FP8 peak compute (`1979 TFLOPS`) simultaneously doubles the ridge point to $I_{\mathrm{FP8}}^* = 590.75 \approx 2 I_{\mathrm{FP16}}^*$. The factor of `2` cancels on both sides, keeping $M^* \approx \mathbf{345}$ unchanged.
- **Degenerate limits**: When $M \ll d$, $I \approx 2M/b_w$ (halving weight bytes immediately doubles intensity); as $M \to \infty$, intensity saturates at $I_\infty = d/b_a$.

</details>

#### Core Equation 2: Continuous Batching & HBM Real-Time Concurrency Cap (`E14-02`)

Extending to $C$ concurrent real-time voice streams hinges on one key distinction: **active weights $W_{\mathrm{bytes}} = P_{\mathrm{act}} b_w$ are shared across all streams and read from HBM only once per step (never multiplied by $C$), whereas each stream carries its own conversation history so KV cache $S \cdot K_{\mathrm{tok}}$ is exclusive and must multiply by $C$**. Keeping step transfer time within frame hop $1/f_r$ and solving for $C$ yields the pure bandwidth ceiling:

$$
t_{\mathrm{step}}(C) = \frac{W_{\mathrm{bytes}} + C \cdot S \cdot K_{\mathrm{tok}}}{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}} \le \frac{1}{f_r} \quad\Longrightarrow\quad C_{\max}^{\mathrm{BW}} = \left\lfloor \frac{\dfrac{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}}{f_r} - W_{\mathrm{bytes}}}{S \cdot K_{\mathrm{tok}}} \right\rfloor \tag{14-3}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit & Typical Range |
|---|---|---|---|
| $P_{\mathrm{act}},\; W_{\mathrm{bytes}} = P_{\mathrm{act}} b_w$ | State | Active parameters and active weight bytes read once per step | Params, `B` (dense reads all; MoE reads active experts) |
| $S,\; K_{\mathrm{tok}}$ | State | Per-stream context length and full-layer KV bytes per token | Tokens, `B` (32L, 8 KV heads, FP16 = `128 KiB`) |
| $\eta_{\mathrm{bw}},\; f_r$ | Control | Effective HBM bandwidth utilization and codec frame rate | $(0, 1]$ (default `0.75`), `Hz` (`12.5` or `50`) |
| $t_{\mathrm{step}}(C),\; C_{\max}^{\mathrm{BW}}$ | Target | Step transfer time at $C$ streams and underrun-free BW cap | `s` (must be $\le 1/f_r$), non-negative integer streams |

> **Degenerate Limit Check**: Whenever $W_{\mathrm{bytes}} \ge \eta_{\mathrm{bw}} B_{\mathrm{HBM}}/f_r$, clamp $C_{\max}^{\mathrm{BW}} = 0$ (for example, a 70B FP16 dense model at 50 Hz cannot sustain even 1 real-time stream).

![Figure 59: Omni streaming inference Prefill vs. Decode Roofline arithmetic intensity and HBM bandwidth concurrency ceilings](../figures_en/fig59_ch12_prefill_decode_roofline.png)

**Three Questions to Read Figure 59**: **(1) Why does batching to `B=32` still stay on the memory slope in panel `(a)`?** Relative to the FP16 ridge point $I^*=295$, single-stream decode markers sit deep inside the lower-left bandwidth wall; purple `B=32` raises throughput thirtyfold yet remains below the ridge, while only blue `Long-Audio Prefill` reaches the compute ceiling. **(2) Why does 50 Hz dual-track collapse to 4 streams in panel `(b)`?** Shrinking hop duration to `20 ms` while expanding dual-track context to 60K cuts the per-frame bandwidth budget by 4× and inflates per-stream KV by 7.3×, opening a near-100× gap between MoE FP8 12.5 Hz (`368` streams) and 50 Hz dual-track (`4` streams). **(3) How do you avoid being misled by `368` streams?** Capacity planning must always take $\min(C_{\max}^{\mathrm{BW}},\, C_{\max}^{\mathrm{VRAM}})$.

> **30-Second Dual-Ledger Check (`E14-02`)**: On one 80 GiB H100 ($\eta_{\mathrm{bw}}=0.75$, effective bandwidth $2512.5\ \mathrm{GB/s}$) running a 32-layer, 8-KV-head ($d_k=128$) backbone (`128.0 KiB`/tok FP16, `64.0 KiB`/tok FP8), audit a 10-minute session (pure 12.5 Hz half-duplex audio is `7,500` steps; the table uses `8K = 8,192` including prompts/text = `1.00 GiB`, and `60K = 60,000` for 50 Hz dual-track):

| Deployment Setup (10-min Call, 1×H100 80 GiB) | Active Weights $W_{\mathrm{bytes}}$ / Frame Budget | Per-Stream KV | BW Cap $C_{\max}^{\mathrm{BW}}$ | Est. 80 GiB Cap $C_{\max}^{\mathrm{VRAM}}$ | Active Bottleneck $\min$ |
|---|---|---|---:|---:|---|
| **7.6B Dense FP16 · 12.5 Hz** (8K) | `14.2 GiB` (`15.2 GB` dec.) / `201.0 GB` | `1.00 GiB` | **173 streams** | **~61 streams** | Hits **VRAM capacity** first |
| **3.3B Active MoE FP8 · 12.5 Hz** (8K) | `3.07 GiB` (`3.3 GB` dec.) active / `201.0 GB` | `0.50 GiB` | **368 streams** | **~96 streams** | Hits **VRAM capacity** first |
| **7.6B Dense FP16 · 50 Hz Dual** (60K) | `14.2 GiB` (`15.2 GB` dec.) / `50.25 GB` | `7.32 GiB` | **4 streams** | **~8 streams** | Hits **HBM bandwidth** first |

Note the binary-to-decimal unit conversion in Row 1: **`1.00 GiB = 1.0737 GB`**, so the remaining frame bandwidth `(201.0 - 15.2) / 1.0737 = 173.04` floors to exactly **`173` streams** (dividing mistakenly by `1.00` yields `185`). In Row 2, single-stream MoE takes only `1.527 ms` (versus `6.477 ms` for 7.6B dense), pushing the pure bandwidth ceiling to `368` streams. Yet all 30B FP8 experts stay resident in `27.9 GiB` of VRAM; after reserving 4 GiB of headroom, VRAM capacity caps concurrency at $\lfloor(80 - 27.9 - 4)/0.50\rfloor = \mathbf{96}$ streams, so VRAM capacity hits before HBM bandwidth.

> **Failure Boundary**: Eq. `(14-3)` ignores kernel-launch and host-scheduling overhead; without CUDA Graphs, small-batch Python launch bubbles truncate throughput early, and long-context multi-stream serving often hits VRAM capacity before HBM bandwidth.

<a name="sec-14-1-3"></a>

### 14.1.3 Core Group 3: Dual-Stream Thinker–Talker KV Cache & Disaggregated Memory Increment Ledger

The primary single-stream GQA KV-cache formula was derived in [Chapter 1 §1.2 Eq. (1-5)](01_problem-definition.md#sec-1-2) ($M_{\mathrm{KV}} = 2 L_{\mathrm{lyr}} B n_{\mathrm{kv}} d_k S b_{\mathrm{kv}}$, where 10 minutes of 12.5 Hz half-duplex audio takes ~`1 GiB` per stream). Omni-modal dual-system architectures (such as Qwen2.5/3-Omni and MiniCPM-o 4.5) add two **structural increments**: first, Thinker and Talker maintain separate KV caches with different layer counts, head counts, and context lengths alongside causal encoder ring buffers and vocoder workspaces; second, the four submodules use different quantization byte widths $b_{(\cdot)}$.

Under global conventions `N4` and `N7` (binary `MiB`/`GiB`), first separate total runtime VRAM for $B$ streams into six ledger components and the four-module heterogeneous weight sum:

$$
M_{\mathrm{total}} = M_{\mathrm{weights}} + M_{\mathrm{KV}}^{\mathrm{think}} + M_{\mathrm{KV}}^{\mathrm{talk}} + M_{\mathrm{enc}} + M_{\mathrm{voc}} + M_{\mathrm{ovh}}, \qquad M_{\mathrm{weights}} = \sum_{u \in \{\mathrm{think},\,\mathrm{talk},\,\mathrm{enc},\,\mathrm{voc}\}} P_u b_u
$$

> **Symbol quick-key**: $M_{\mathrm{total}}$ is total runtime VRAM, $M_{\mathrm{weights}}$ sums the four module weights ($P_u$ parameters times byte width $b_u$), and $M_{\mathrm{enc}}, M_{\mathrm{voc}}, M_{\mathrm{ovh}}$ cover encoder ring buffers, vocoder workspaces, and framework overhead. Notice `Q4_K_M` costs `0.56 B/param` rather than raw 4-bit `0.50 B/param` because the extra `0.06 B/param` stores per-group quantization scales and zero-point constants.

Next, evaluate each brain's KV cache independently, where placeholder superscript $^{(\cdot)}$ stands in turn for `think` and `talk` (`E14-03`):

$$
M_{\mathrm{KV}}^{(\cdot)} = 2\, L_{\mathrm{lyr}}^{(\cdot)}\, B\, n_{\mathrm{kv}}^{(\cdot)}\, d_k^{(\cdot)}\, S^{(\cdot)}\, b_{\mathrm{kv}} \tag{14-4}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit & Typical Range |
|---|---|---|---|
| $M_{\mathrm{total}},\; M_{\mathrm{weights}}$ | Target | Total runtime memory and 4-module heterogeneous weight total | Binary `GiB` ($2^{30}\ \mathrm{B}$) |
| $P_u,\; b_u$ | Arch / Prec | Parameter count and byte width for Thinker, Talker, encoder, vocoder | $b \in \{0.20\ (\text{1.6b}), 0.50\ (\text{INT4}), 0.56\ (\text{Q4-K-M}), 1.0, 2.0\}$ |
| $M_{\mathrm{KV}}^{(\cdot)}$ | State | Dual-brain KV caches with placeholder $^{(\cdot)}$ standing for `think` / `talk` | `MiB / GiB`, scales linearly $O(B \cdot S)$ with call duration |
| $L_{\mathrm{lyr}}^{(\cdot)},\; n_{\mathrm{kv}}^{(\cdot)},\; d_k^{(\cdot)}$ | Architecture | Layer count, KV head count, and per-head dimension per subsystem | Positive integers (Thinker `36 / 8 / 128`, Talker `20 / 4 / 64`) |
| $B,\; S^{(\cdot)},\; b_{\mathrm{kv}}$ | State / Prec | Concurrency, per-subsystem sequence length, and KV byte width (factor `2` for K+V) | Streams, tokens, `B` (FP16 `2`, FP8 `1`) |
| $M_{\mathrm{enc}},\; M_{\mathrm{voc}},\; M_{\mathrm{ovh}}$ | Buffers | Causal audio encoder activations, vocoder sliding workspace, runtime overhead | `MiB`, typically bounded $O(1)$ constants |

> **30-Second Itemized Ledger (9B Edge Omni Single-Stream $B=1$ VRAM Breakdown, `E14-03`)**:

| Memory Line Item | Scale & Configuration | Precision / Width | Usage (`GiB`) | Share & Engineering Meaning |
|---|---|---|---:|---|
| **1. Thinker Weights** | `8.0B` main backbone | `Q4_K_M` (`0.56 B/p`) | `4.172` | `69.1%` of weights / `43.0%` of total RAM |
| **2. Talker + Encoder Weights** | `0.35B + 0.45B` | `FP16` (`2.0 B/p`) | `1.490` | `24.7%` of weights; protects acoustic front-end |
| **3. Vocoder Weights** | `0.20B` waveform head | `FP16` (`2.0 B/p`) | **`0.373`** | Only **`6.17%`** of weights / **`3.8%`** of total |
| **4. Thinker KV Cache** | `36L × 8H × 128`, `S=8192` | `FP16` (`1152.0 MiB`) | `1.125` | `0.0` discrepancy vs. Ch. 0 and Ch. 1 |
| **5. Talker KV Cache** | `20L × 4H × 64`, `S=2048` | `FP16` (`40.0 MiB`) | `0.039` | Minimal short-window acoustic cache |
| **6. Workspaces & Runtime** | Bounded buffers + runtime | `2560 MiB` constant | `2.500` | Weights `6.035` + Total **`9.699 GiB`** |

The six items total **`9.699 GiB`**, fitting cleanly inside a `12 GiB` consumer device; seeing that the vocoder consumes just `6.17%` of total weights explains directly why §14.3 refuses to quantize it aggressively. For a 10-minute audio call, the context token tax is `7,500` (12.5 Hz half-duplex), `15,000` (12.5 Hz full-duplex), and `30,000` (50 Hz half-duplex).

> **Breaking the Linear Long-Call KV Wall**: Linking back to [Chapter 6 §6.4.3 Eq. (6-30)](06_multistream-omni-architectures.md#sec-6-4-3), 60 minutes of 12.5 Hz speech (45,000 tokens) in full GQA requires `5.493 GiB`. Switching to a **3:1 hybrid attention backbone** (8 GQA layers + 24 fixed-size **Gated DeltaNet** layers—a gated linear-state update layer whose fixed memory footprint does not grow with call duration) trims total state to ~**`1.38 GiB`** (`-75%`), though recurrent state cannot evict prefixes in place and requires checkpoints for rollback.

> **Failure Boundary**: Confusing decimal `GB` ($10^9$) with binary `GiB` ($2^{30}$) creates a `7.4%` accounting gap that triggers OOM right at the 12 GiB hardware ceiling; Eq. `(14-4)` also excludes peak temporary prefill activations from high-FPS video inputs.

<a name="sec-14-1-4"></a>

### 14.1.4 Core Groups 4 & 5: Streaming Chunk Latency Snowball & Codec Speculative Decoding Speedup

[Chapter 1 §1.4 Eq. (1-6)](01_problem-definition.md#sec-1-4) proved why streaming real-time factor $\mathrm{RTF}$ must normalize by new frame-hop duration $D_{\mathrm{hop}}$ rather than receptive-field window length $D_{\mathrm{win}}$ (dividing by window length systematically under-reports load). In production streaming servers, a subtler hazard lurks: **even when hop-normalized mean $\mathrm{RTF} < 1$, a single scheduling spike still rolls into a multi-chunk "latency snowball."**

#### Core Equation 4: Streaming Inter-Chunk Latency, Jitter & Zero-Stall Goodput (`E14-04`)

First state the hop-normalized mean real-time factor and inverse speed ratio:

$$
\mathrm{RTF} = \frac{\overline{T}_{\mathrm{comp}}}{D_{\mathrm{hop}}}, \qquad \mathrm{RTFx} = \frac{1}{\mathrm{RTF}}
$$

> **Symbol quick-key**: $\overline{T}_{\mathrm{comp}}$ is mean per-chunk compute time (`ms`), $D_{\mathrm{hop}}$ is new audio hop duration (`ms`), and $\mathrm{RTF}$ / $\mathrm{RTFx}$ are real-time factor and speed multiplier.

Next define inter-chunk arrival gaps from client timestamps $t_{\mathrm{arr}, i}$, jitter mean absolute deviation, and zero-stall goodput:

$$
\mathrm{ICL}_i = t_{\mathrm{arr}, i} - t_{\mathrm{arr}, i-1}, \qquad
\mathrm{Jitter}_{\mathrm{MAD}} = \frac{1}{N - 1}\sum_{i=2}^{N}\bigl|\mathrm{ICL}_i - \overline{\mathrm{ICL}}\bigr|, \qquad
\mathrm{Goodput}_{\mathrm{SLO}} = \frac{\#\{\mathrm{TTFA} \le T_{\mathrm{SLO}} \;\land\; \mathrm{stalls} = 0\}}{T_{\mathrm{window}}} \tag{14-5}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit & Typical Range |
|---|---|---|---|
| $\mathrm{ICL}_i,\; \overline{\mathrm{ICL}}$ | State | Gap between consecutive chunk arrivals and sample mean across $N-1$ gaps | `ms` (ideal steady value equals $D_{\mathrm{hop}}$) |
| $\mathrm{Jitter}_{\mathrm{MAD}}$ | State | Mean absolute deviation of arrival gaps around $\overline{\mathrm{ICL}}$ | `ms`, lower means smoother playback |
| $\mathrm{TTFA},\; T_{\mathrm{SLO}}$ | Target | First playable PCM arrival latency and SLO ceiling | `ms` (not premature 44 B WAV-header TTFB) |
| $\#\{\cdot\},\; \land$ | Operators | Set cardinality (count of qualifying requests) and logical AND ("both hold") | Non-negative integer, Boolean operator |
| $N,\; T_{\mathrm{window}},\; \mathrm{stalls}$ | Stats | Observed chunk count, measurement window, and stalls per request | Integer $\ge 2$, `s`, non-negative integer (`0` = stall-free) |
| $\mathrm{Goodput}_{\mathrm{SLO}}$ | Target | Request rate meeting both TTFA cap and zero-stall budget | `req/s` ($\uparrow$) |

> **30-Second Check (Dual Traps & 8-Chunk Snowball Timeline in `E14-04`)**: **(1) WAV Header Illusion**: A server flushes a 44-byte WAV header at `14.0 ms`, while the first playable PCM frame arrives at `218.0 ms`—hiding **`204.0 ms`** of silent dead air. **(2) Latency Snowball Under Mean $\mathrm{RTF} < 1$**: Eight 80 ms hop chunks take `[62, 68, 66, 146, 62, 60, 60, 60] ms` (mean `73.0 ms`, $\mathrm{RTF} = \mathbf{0.9125} < 1$, $\mathrm{RTFx} = 1.096\times$, $\mathrm{Jitter}_{\mathrm{MAD}} = \mathbf{20.408\ \mathrm{ms}}$). Chunk 0's arrival at `218 ms` anchors `TTFA` (already including upstream startup and its `62 ms` compute), and each later chunk appends its compute sequentially against fixed deadlines `218 + 80i ms`:

| Chunk $i$ | Compute (`ms`) | Arrival (`ms`) | Fixed Deadline | Fixed-Clock Delay | Wait-and-Shift Player Status |
|---:|---:|---:|---:|---:|---|
| `0` | `62` | `218` | `218` | `0 ms` | `TTFA` anchor; playback starts on time |
| `1` | `68` | `286` | `298` | Early `-12 ms` | Arrives on time |
| `2` | `66` | `352` | `378` | Early `-26 ms` | Arrives on time |
| `3` | **`146`** | **`498`** | `458` | **Late `+40 ms`** | **Pauses `1` time (`40 ms`); deadlines shift `+40 ms`** |
| `4` | `62` | `560` | `538` | **Late `+22 ms`** | Shifted deadline `578 ms` (early `-18 ms`, smooth) |
| `5` | `60` | `620` | `618` | **Late `+2 ms`** | Shifted deadline `658 ms` (early `-38 ms`, smooth) |
| `6` | `60` | `680` | `698` | Early `-18 ms` | Fixed-clock latency debt fully cleared |
| `7` | `60` | `740` | `778` | Early `-38 ms` | Steady on-time playback |

The timeline clarifies both stall metrics: under a fixed clock, chunks 3–5 arrive late (**3 late chunks**—even though chunk 4 takes only `62 ms`, it inherits chunk 3's backlog and arrives `+22 ms` late); a wait-and-shift player pauses **`1` time for `40 ms`**; adding a `45 ms` jitter buffer (5 ms margin) zeroes both stall counters.

![Figure 14-SVG: Streaming chunk latency snowball and BigVGAN Snake quantization amplification cliff](../figures_en/svg/svg_ch14_chunk_snake_cliff.svg)

**Three Questions to Read Figure 14-SVG**: **(1) Why does a 5% overload cause audio dropout in panel `(a)`?** At `D_hop = 80 ms`, sustained `RTF = 1.05` takes `84 ms`/chunk (`+4 ms` deficit per chunk, accumulating `+4/+8/+12/+16 ms` over the first four chunks) and breaches a full chunk deadline (`+80 ms`) by chunk `k = 20` (`1.6 s`). By contrast, `RTF = 0.70` takes `56 ms`/chunk with `24 ms` slack and zero backlog. Together with `E14-04` (mean `RTF = 0.9125` spike), they illustrate sustained overload versus transient jitter. **(2) Which quantization cliff does panel `(b)` preview?** BigVGAN `Snake(x), α=5` (Eq. `14-13`) amplifies INT4 phase-offset harmonics; the right-hand three-subsystem red-line card maps to Group A real-speech audition `SI-SDR 34.7→7.4 dB` (distinct from `E14-10`'s toy kernel `41.54→12.45 dB`) and `T-Mimi` 50k-step `PESQ −0.67`, confirming why vocoders must stay at FP16. **(3) What dual bottom lines do the two panels establish?** Keep temporal headroom at `RTF <= 0.70`, and guard waveform vocoder precision.

#### Core Equation 5: Codec Speculative Decoding Expected Accepted Tokens & Speedup (`E14-04`)

Think of speculative decoding as **"an apprentice drafting rapidly + a master reviewing at a glance."** A tiny draft model sketches $K$ candidate tokens cheaply (each costing $\gamma$ times one target step), and the target model reads its billions of weights from HBM once while idle Tensor Cores in the $B=1$ bandwidth regime ($I \approx 1 \ll 295$) verify all $K+1$ positions in parallel—taking roughly `1` target step for a total round cost of $1 + K\gamma$.

**Zero-Skip Derivation of Expected Accepted Length**: Let the target accept each step independently with rate $\alpha \in [0, 1)$, so $L_{\mathrm{acc}} \in \{1, 2, \dots, K+1\}$ (even if draft 1 fails, the target still emits 1 corrected token). Why does expectation equal the sum of tail probabilities? Check $K=2$ directly:

$$
\mathbb{E}\bigl[L_{\mathrm{acc}}\bigr] = 1\cdot\mathbb{P}(L=1) + 2\cdot\mathbb{P}(L=2) + 3\cdot\mathbb{P}(L=3) = \mathbb{P}(L\ge 1) + \mathbb{P}(L\ge 2) + \mathbb{P}(L\ge 3) = 1 + \alpha + \alpha^2
$$

> **Symbol quick-key**: Splitting $2\cdot\mathbb{P}(L=2)$ into two copies and $3\cdot\mathbb{P}(L=3)$ into three copies regroups by threshold, where $\mathbb{P}(L \ge j+1) = \mathbb{P}(L_{\mathrm{acc}} > j) = \alpha^j$ is the probability that the first $j$ drafts all pass.

Generalizing to arbitrary draft length $K$ and telescoping with ratio $\alpha$ (dividing by $1 + K\gamma$, one parallel target check plus $K$ serial draft steps) gives:

$$
\begin{aligned}
S_K &= \mathbb{E}\bigl[L_{\mathrm{acc}}\bigr] = \sum_{j=0}^{K}\mathbb{P}(L_{\mathrm{acc}} > j) = \sum_{j=0}^{K}\alpha^j = 1 + \alpha + \alpha^2 + \dots + \alpha^K, \\
(1 - \alpha)S_K &= S_K - \alpha S_K = 1 - \alpha^{K+1} \;\Longrightarrow\; \mathbb{E}\bigl[L_{\mathrm{acc}}\bigr] = \frac{1 - \alpha^{K+1}}{1 - \alpha}, \\
S_{\mathrm{spec}}(\alpha, K, \gamma) &= \frac{\mathbb{E}\bigl[L_{\mathrm{acc}}\bigr]}{1 + K\gamma} = \frac{1 - \alpha^{K+1}}{(1 - \alpha)(1 + K\gamma)}
\end{aligned} \tag{14-6}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit & Typical Range |
|---|---|---|---|
| $\alpha$ | Input | Per-step probability that target accepts a drafted token | Scalar $\in [0, 1)$ (exact match ~`0.35`, ASG ~`0.78`) |
| $K,\; \gamma$ | Control | Consecutive drafted tokens per round and draft/target step cost ratio | Positive integer (`4`), real $>0$ (`0.12`) |
| $\mathbb{E}[L_{\mathrm{acc}}]$ | Intermediate | Expected accepted tokens emitted per verification round | Real $\in [1, K+1]$ |
| $S_{\mathrm{spec}}$ | Target | Net speedup after subtracting $K\gamma$ drafting overhead | Dimensionless multiplier ($>1$ for net gain) |

> **Degenerate Limit Check**: At $\alpha = 0$ (all drafts rejected), $\mathbb{E}[L_{\mathrm{acc}}] = 1$ and speedup drops to $1/(1+K\gamma) < 1$ (a net slowdown). As $\alpha \to 1^-$ (perfect drafts), L'Hopital's rule yields $\mathbb{E}[L_{\mathrm{acc}}] \to K+1$ and $S_{\mathrm{spec}} \to (K+1)/(1+K\gamma)$.
>
> **30-Second Check (`E14-04`)**: With $K=4, \gamma=0.12$, per-round cost is $1 + 4\times 0.12 = 1.48$. On discrete acoustic codebooks, neighboring codewords sound nearly identical, so strict **exact index matching** achieves only $\alpha = 0.35$, giving $\mathbb{E}[L_{\mathrm{acc}}] = (1-0.35^5)/0.65 = 1.530$ and a tiny **`1.034×`** speedup. Grouping perceptually indistinguishable neighboring codewords via **PCG / Acoustic Similarity Groups (ASG)** (`arXiv:2511.13732`—accepting any draft falling in the same perceptual cluster) lifts acceptance to $\alpha = 0.78$, yielding $\mathbb{E}[L_{\mathrm{acc}}] = (1-0.78^5)/0.22 = 3.233$ and **`2.185×`** net speedup.

In 2026, speech speculative decoding also expanded into full-duplex listening and ASR: **`Speculative Listening`** (`arXiv:2611.06982`) exploits the empirical "silence hypothesis" (inbound audio leaves outputs unchanged in `95.3%` of chunks, with `88%` of divergences hitting the very first output token) to pre-draft during listen windows and verify losslessly upon audio arrival, achieving `2.6–2.8×` speedup on speech chunks, up to `23.4×` on tool-call chunks, and `-94.4%` maximum lag on `TickTock-Bench`. On the ASR side, feature-level drafting **`EAGLE-ASR`** (`arXiv:2610.13506`, up to `1.9×` on Whisper and `2.4×` on Conformer AED) joins `Whisper-Medusa`, `Distil-Whisper`, and `SpecASR`.

> **Failure Boundary**: Once concurrency $B$ approaches the hardware ridge point $M^*$ inside the compute-bound regime, verifying $K+1$ tokens in parallel is no longer free, and speculative speedup rapidly narrows or turns negative.

---

<a name="sec-14-2"></a>

## 14.2 Production Omni Streaming Serving Engines: Stage Disaggregation & GPU SM Spatial Partitioning

Running a single utterance in a synchronous PyTorch script is straightforward, but under multi-user concurrency the mismatched hardware profiles of Thinker (memory-bandwidth bound) versus audio encoders and flow-matching vocoders (compute/convolution bound) immediately collide. Production omni engines resolve this mismatch along two paths: **cross-GPU stage disaggregation** and **intra-GPU SM spatial partitioning**.

<a name="sec-14-2-1"></a>

### 14.2.1 Multi-Stage Heterogeneous Mismatch & Three Universal Serving Foundations

Before diverging in topology, modern speech serving stacks share three universal foundations:

1. **Prefix Caching + PagedAttention**: Eliminates KV-memory fragmentation like virtual-memory paging and hashes frequent system prompts, fixed personas, and zero-shot reference speaker features into resident cache (e.g., RadixAttention sharing historical KV via a prefix tree and `use_spk2info_cache`), cutting CosyVoice Triton single-stream P50 TTFA from ~`220 ms` to `185 ms`.
2. **CUDA Graph Capture for Fixed-Step Talker & Vocoder**: Records hundreds of sub-millisecond kernel launches into static execution graphs bucketed by batch size ($B \in \{1, 2, 4, 8, 16\}$), removing idle CPU launch gaps (launch bubbles) and $\mathrm{ICL}$ jitter.
3. **Async Micro-Chunk Handoff**: Removes full-sentence sync barriers (waiting for the entire utterance before forwarding), pushing every 1–$N$ acoustic frames asynchronously downstream as soon as they are produced.

<a name="sec-14-2-2"></a>

### 14.2.2 Cross-GPU Stage Disaggregation & Late-2026 Serving Engine Evolution

Cross-GPU disaggregation (including Prefill/Decode or PD disaggregation) works like **separating supermarket shoppers with heaped carts (`400 ms` prefill bursts) from express-lane shoppers buying one bottle (`80 ms` real-time decode chunks)** so one giant cart never clogs the express queue. By M/G/1 steady-state queuing theory (derived in [Appendix C §23.5](23_appendix-advanced-math.md#sec-23-5)), physically isolating high-variance prefill bursts from real-time vocoder pools eliminates cross-request head-of-line blocking.

However, disaggregated dual-system models (such as Qwen2.5/3-Omni) pass high-dimensional continuous hidden states $\mathbf{h}_t \in \mathbb{R}^{d_{\mathrm{think}}}$—carrying prosody and emphasis—rather than 4-byte `int32` token IDs ($\mathrm{BW}_{\mathrm{id}} = B \cdot f_r \cdot 4$) between Thinker and Talker. The cross-stage hidden-state bandwidth and expansion ratio over token IDs are (`E14-05`):

$$
\mathrm{BW}_{\mathrm{hid}} = B \cdot f_r \cdot d_{\mathrm{think}} \cdot b_h, \qquad \mathrm{BW}_{\mathrm{id}} = B \cdot f_r \cdot 4, \qquad \frac{\mathrm{BW}_{\mathrm{hid}}}{\mathrm{BW}_{\mathrm{id}}} = \frac{d_{\mathrm{think}} \cdot b_h}{4} \tag{14-7}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit & Typical Range |
|---|---|---|---|
| $B,\; f_r$ | Load | Concurrent active sessions and audio/text synchronization frame rate | Streams, `Hz` (e.g., `32` streams, `12.5 Hz`) |
| $d_{\mathrm{think}},\; b_h$ | Arch / Prec | Thinker output hidden dimension and byte width per element | Integer (`4096`), `B` (FP16 `2`) |
| $\mathrm{BW}_{\mathrm{hid}},\; \mathrm{BW}_{\mathrm{id}}$ | Target | Cross-stage bandwidth for continuous hidden states vs. 4 B `int32` token IDs | Decimal `MB/s` and `KB/s` |

> **30-Second Check (`E14-05`)**: For $d_{\mathrm{think}}=4096,\ b_h=2$, the bandwidth inflation factor is $4096 \times 2 / 4 = \mathbf{2048.0\times}$. At 32 streams and `12.5 Hz`, $\mathrm{BW}_{\mathrm{hid}} = 32 \times 12.5 \times 4096 \times 2 = \mathbf{3.277\ \mathrm{MB/s}}$ versus just **`1.6 KB/s`** for discrete IDs. At thousand-stream scale or with visual features, IPC reaches `GB/s`, so the data plane must use zero-copy shared memory (SHM), NVLink/NCCL, or high-speed remote RDMA (NIXL / Mooncake zero-copy transport layers) instead of JSON/HTTP serialization.

![Figure 125: Omni multi-stage disaggregated serving topology vs. VoxServe single-GPU H100 132-SM spatial partitioning](../figures_en/fig125_concept_disaggregated_serving.png)

**Three Questions to Read Figure 125**: **(1) Which latency does panel `(a)` actually solve? (Keep three protocols strictly separate; see [`docs/source-authority.md`](../docs/source-authority.md#english).)** Panel `(a)` illustrates multi-stream isolation separating `400 ms` long-audio prefills from `80 ms` vocoder frames to remove cross-request preemption (35–50 FP8 streams at ~`0.004–0.006 USD/min` marginal compute). Do not confuse this with single-stream chunking gains: on `1×A100` ($C=1$, `2500 in / 900 out`), `vLLM-Omni` cuts `Qwen3-Omni` TTFA from `426,078 ms` (un-chunked) to `1,164 ms` (`-99.73%`) via async micro-chunks and CUDA Graphs, while `64 ms` comes from a separate model, `Qwen3-TTS` on `1×H200`. **(2) How does panel `(b)` avoid multi-GPU IPC tax?** Models in the 1B–7B range partition one H100's `132` SMs into `100 SM` (LM) + `32 SM` (Codec) plus a full-GPU urgent lane. **(3) How do you choose?** Use 3-pool cross-GPU disaggregation for multi-10B dual-brain models and SM spatial partitioning for single-GPU 1B–7B models.

As of `2026-12-25`, production cloud and edge serving stacks have converged on four main tracks:

- **`vLLM-Omni` (v0.34 / v0.35rc)**: Apache-2.0, disaggregating `Thinker → Talker → Code2Wav/DiT` replica pools with duplex session-affinity routing; on `1×A100` it cuts Qwen3-Omni RTF from `2.08` to `0.21` (`0.74` at $C=10$), and on `1×H200` it achieves `64 ms` TTFA on Qwen3-TTS (`242.39×` faster than HF offline `15,513 ms`).
- **`SGLang-Omni v0.3.0` & `SGLang Diffusion`**: Released in `2026-12`, **`SGLang-Omni v0.3.0`** separates control and relay data planes (SHM / NCCL / NIXL / Mooncake) and completes **`tts_start` event synchronization plus barge-in session rollback** on `/v1/realtime`, hitting `RTF = 0.0513` (`19.49×` theoretical inverse, `19.65× RT` measured) on single-stream H200 CFM decoding with static CUDA Graphs. Companion **`SGLang Diffusion`** targets high-throughput continuous batching for diffusion/flow-matching audio-video and long-audio generation.
- **`TensorRT-LLM + Triton` & `NVIDIA TensorRT-Edge-LLM`**: In the cloud, Triton decoupled bidirectional gRPC and BLS (Triton's in-process zero-copy business-logic scripting) bridge TensorRT-LLM and vocoders (`~96 ms` on 4 s Whisper-v3-turbo chunks on H100; `~2,400× RTFx` on 8×H100 hardware-partitioned MIG slices). For Jetson Thor/Orin and automotive physical AI, **`NVIDIA TensorRT-Edge-LLM`** provides a lightweight pure-C++ edge runtime stripped of heavy datacenter dependencies.
- **Single-GPU Spatial Partitioning (`VoxServe`)** (`arXiv:2602.00269`): Built for high-density single-GPU SpeechLM serving, detailed next.

<a name="sec-14-2-3"></a>

### 14.2.3 Intra-GPU SM Spatial Partitioning: `VoxServe` Three-Lane Preemption & Capacity Model

Splitting a 1B–7B voice model across two H100s wastes silicon, whereas co-locating LM and Codec serially on one GPU causes head-of-line blocking. One H100 contains `132` Streaming Multiprocessors (SMs)—like `132` independent stoves side by side. **`VoxServe`** (`arXiv:2602.00269`) uses CUDA Green Contexts to partition them statically into an **LM lane (100 SMs)** and a **background Codec lane (32 SMs)** for normal spatial concurrency, overlaid with a full-GPU **urgent preemption lane (132 SMs)** that immediately expedites new-request first chunks or imminent playback deadlines.

Two physical intuitions unlock the capacity formula below: **(1) Why a power law $(S/S_{\mathrm{tot}})^\beta$ with $\beta_{\mathrm{LM}} < \beta_{\mathrm{cod}}$?** Per §14.1.2, the LM sits on the HBM bandwidth wall so losing a quarter of its SMs barely slows it down (`0.55`), whereas the compute-bound vocoder drops steeply when starved of SMs (`0.82`). **(2) Why $\min(\cdot, \cdot)$?** Every utterance traverses LM then Codec in series, so whole-GPU throughput obeys the slower bottleneck. The coupled capacity across $S_{\mathrm{LM}}, S_{\mathrm{cod}}$ ($S_{\mathrm{LM}} + S_{\mathrm{cod}} \le S_{\mathrm{tot}}$) is (`E14-06`):

$$
R_{\mathrm{cap}}(S_{\mathrm{LM}}, S_{\mathrm{cod}}) = \eta_{\mathrm{host}}\, \eta_{\mathrm{urg}} \cdot \min\!\left(R_{\mathrm{LM}}^0 \left(\frac{S_{\mathrm{LM}}}{S_{\mathrm{tot}}}\right)^{\beta_{\mathrm{LM}}},\; R_{\mathrm{cod}}^0 \left(\frac{S_{\mathrm{cod}}}{S_{\mathrm{tot}}}\right)^{\beta_{\mathrm{cod}}}\right) \tag{14-8}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit & Typical Range |
|---|---|---|---|
| $S_{\mathrm{LM}},\; S_{\mathrm{cod}},\; S_{\mathrm{tot}}$ | Control | SMs allocated to LM and Codec, plus total GPU SMs | Non-negative integers; H100 has $S_{\mathrm{tot}}=132$ |
| $R_{\mathrm{LM}}^0,\; R_{\mathrm{cod}}^0$ | Baseline | Full-GPU standalone throughput for each stage | `req/s` (`E14-06` uses `58.8 / 160.0`) |
| $\beta_{\mathrm{LM}},\; \beta_{\mathrm{cod}}$ | Scaling Exp | Sublinear throughput scaling exponent vs. SM share | Bandwidth-bound LM `0.55`; compute-bound Codec `0.82` |
| $\eta_{\mathrm{host}},\; \eta_{\mathrm{urg}}$ | Efficiency | Async host-loop efficiency and urgent-lane retention | Async `1.0` / sync `0.78`; preemption `0.97` |

> **30-Second Partition Comparison Table (Scissor Optimum in `E14-06`)**: Eq. `(14-8)` yields `90% SLO` throughput, and multiplying by the empirical tail-latency discount factor **`0.917`** yields `99% SLO` throughput (unpartitioned serial `132/0` multiplies baseline `50.0 req/s` by queuing factors `0.84 / 0.72` to get `42.00 / 30.24 req/s`):

| SM Partition & Host Setup | $R_{\mathrm{LM}}$ (`req/s`) | $R_{\mathrm{cod}}$ (`req/s`) | Active Bottleneck | `90% SLO` (`req/s`) | `99% SLO` (`req/s`) |
|---|---:|---:|---|---:|---:|
| **`132/0 SM` Unpartitioned Serial** | Shared serial | Shared serial | Head-of-line blocking | `42.00` | `30.24` |
| **`116/16 SM` Skewed (Async)** | `54.77` | `28.35` | Vocoder starved | `27.50` | `25.22` |
| **`100/32 SM` Balanced (Sync Host)** | `50.47` | `50.06` | Host sync bubbles (`×0.78`) | `37.87` | `34.73` |
| **`100/32 SM` Balanced (Async Opt.)** | `50.47` | `50.06` | Matched stages | **`48.56`** | **`44.53`** (`+47.3%`) |

**Degenerate Limit**: As either SM partition approaches zero, the $\min$ term vanishes and whole-system throughput drops to zero.

![Figure 60: VoxServe single-GPU H100 SM spatial partitioning (100/32 SM) and three-lane async scheduling 200 ms TTFA throughput comparison](../figures_en/fig60_ch12_voxserve_sm_partition.png)

**Three Questions to Read Figure 60**: **(1) Why does the inverted-V peak in panel `(a)` land at `100/32 SM`?** Gently falling LM capacity (blue dotted) intersects steeply rising Codec capacity (gold dotted) there; the left side starves the vocoder and the right side starves the LM. **(2) Why does the p99 gap widen so dramatically in panel `(b)`?** Under a `200 ms TTFA` zero-stall SLO, naive serial drops to `4 req/s` and general single-GPU `vLLM-Omni` / `SGLang-Omni` reach `10 / 12 req/s`, whereas `VoxServe` sustains **`44 req/s`** (**`3.67×`** above SGLang at 99% SLO). **(3) How does the paper align with Eq. `(14-8)`?** The paper's ablations (`42 req/s` without partitioning, `34` at `116/16`, `38/30` with sync host) match `E14-06` in exact rank order.

> **Failure Boundary**: Static SM partitioning leaves one side idle under bursty variable-length traffic; once weights plus KV exceed single-GPU VRAM, fall back to §14.2.2 cross-GPU disaggregation.

<a name="sec-14-2-4"></a>

### 14.2.4 Quick-Reference Summary of Five Leading Streaming Serving Engines

The table below anchors five representative serving tracks for architecture routing (do not rank directly across differing GPUs and workloads); complete historical benchmarks and templates live in [`ecosystem.html`](../site_en/ecosystem.html) and [`HB-04`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md).

| Serving Engine | Core Mechanism & 2026-12 Features | Representative Workload & Hardware | TTFA / RTF Anchor | Typical Use Case |
|---|---|---|---|---|
| **`vLLM-Omni`** (Apache-2.0) | 3-pool cross-GPU disaggregation + duplex affinity + staged CG | Qwen3-Omni (1×A100) / Qwen3-TTS (1×H200) | `1,164 ms` (RTF `0.21`) / `64 ms` (`0.16`) | Multi-GPU high-concurrency 10B+ omni serving |
| **`SGLang-Omni v0.3.0`** / **Diffusion** | Control/data split + **`tts_start` & barge-in rollback** + diffusion batching | CFM Talker / Higgs v3 (1×H200, `L16` restricted) | `<100–268 ms` / RTF `0.0513` (`19.65×`) | Full-duplex `/v1/realtime` & flow-matching audio |
| **`VoxServe`** (`2602.00269`) | Single-GPU `100/32 SM` spatial split + full-GPU urgent lane | Qwen3-TTS-1.7B (1×H100, `200 ms` SLO) | `<= 200 ms` / **`48 / 44 req/s`** (90/99%) | 1B–7B single-GPU strict tail-latency SLOs |
| **`TensorRT-LLM + Triton`** | C++/CUDA fused kernels + Decoupled gRPC + BLS zero-copy | Whisper-v3-turbo (H100) / CosyVoice 2 (4090) | `~96 ms` (8-MIG `2,400×`) / `185 ms` | Fixed-model enterprise ultra-low-latency clusters |
| **`NVIDIA TensorRT-Edge-LLM`** | Lightweight pure-C++ edge stack decoupled from datacenter frameworks | NVIDIA Jetson Thor / Orin & automotive physical AI | Native low-latency streaming audio/vision/action | Robotics, cockpit, and industrial edge devices |

---

<a name="sec-14-3"></a>

## 14.3 Three-Subsystem Heterogeneous Quantization Law: From Uniform & 1.6-bit Ternary to the Snake Cliff

An omni-modal model fuses three subsystems with sharply different mathematical manifolds: the **LLM backbone**, the **continuous audio encoder**, and the **neural codec decoder / vocoder**. Applying uniform 4-bit quantization blindly across all three hides severe damage behind stable text scores while ruining paralinguistic emotion, high-frequency fricatives, and natural speech waveforms.

<a name="sec-14-3-1"></a>

### 14.3.1 Core Group 6: Uniform Quantization, the `4.77 dB` Crest-Factor Law & 1.6-bit Ternary Size

Uniform quantization replaces a vernier caliper with a coarse wooden ruler: symmetric INT8 provides `255` levels, while INT4 leaves only `15` levels $\{-7, \dots, +7\}$. A 4-number check exposes the outlier-channel disaster immediately: for weights `[0.10, -0.30, 0.50, 6.00]`, per-tensor INT4 stretches step size to $\Delta = 6.00/7 \approx \mathbf{0.857}$, dequantizing to `[0.00, 0.00, 0.857, 6.00]` and zeroing out the first two normal weights. Switching to per-channel scaling shrinks the normal-channel step back to `0.071` and immediately restores fidelity.

#### Uniform Mapping, Unified SQNR–Crest-Factor Law & Ternary Weight Footprint (`E14-07`)

For bit width $B \ge 2$, **symmetric uniform quantization** sets $q_{\max} = 2^{B-1}-1$ and $\Delta_{\mathrm{sym}} = \max(\max|\mathbf{X}|/q_{\max}, 10^{-12})$, where $\lfloor\cdot\rceil$ rounds to the nearest integer and $\mathrm{clip}(v, a, b)$ clamps out-of-range values to $[a, b]$:

$$
\mathbf{Q} = \mathrm{clip}\!\left(\left\lfloor \frac{\mathbf{X}}{\Delta_{\mathrm{sym}}} \right\rceil,\; -q_{\max},\; q_{\max}\right), \qquad \widehat{\mathbf{X}} = \Delta_{\mathrm{sym}}\,\mathbf{Q} \tag{14-9}
$$

> **Symbol quick-key**: $\mathbf{X}$ and $\widehat{\mathbf{X}}$ are pre- and post-quantization real tensors, $\mathbf{Q}$ is the clipped signed integer tensor, $\Delta_{\mathrm{sym}}$ is the symmetric step size, and $q_{\max} = 2^{B-1}-1$ is the signed integer ceiling.

Why introduce **asymmetric affine quantization**? Non-negative activations such as ReLU leave every negative symmetric tick unused, wasting `1 full bit` (~`6 dB` SQNR). Asymmetric quantization adds an integer zero-point $z_p = \mathrm{clip}(\lfloor -x_{\min}/\Delta_{\mathrm{asym}}\rceil, 0, 2^B-1)$ with step $\Delta_{\mathrm{asym}} = (x_{\max}-x_{\min})/(2^B-1)$, spreading all `2^B` levels across the active interval $[x_{\min}, x_{\max}]$:

$$
\mathbf{Q} = \mathrm{clip}\!\left(\left\lfloor \frac{\mathbf{X}}{\Delta_{\mathrm{asym}}} \right\rceil + z_p,\; 0,\; 2^B - 1\right), \qquad \widehat{\mathbf{X}} = \Delta_{\mathrm{asym}}\,(\mathbf{Q} - z_p) \tag{14-10}
$$

> **Symbol quick-key**: $\Delta_{\mathrm{asym}}$ is the asymmetric step size, and $z_p$ is the integer zero-point mapping real zero into $[0, 2^B-1]$.

**Three-Line Derivation of the `4.77 dB` SQNR Law**: Treating rounding error $e = \widehat{x} - x$ as uniform on $[-\Delta_B/2, +\Delta_B/2]$, integrate its variance, substitute $\Delta_B \approx 2x_{\max}/2^B$ and crest factor $\mathrm{CF} = x_{\max}/\sigma_x$ (peak over RMS, $\mathrm{CF}_{\mathrm{dB}} = 20\log_{10}\mathrm{CF}$), and take $10\log_{10}$:

$$
\begin{aligned}
\mathbb{E}\bigl[e^2\bigr] &= \frac{1}{\Delta_B}\int_{-\Delta_B/2}^{\Delta_B/2} e^2\,\mathrm{d}e = \frac{\Delta_B^2}{12}, \\
\mathrm{SQNR} &= \frac{\sigma_x^2}{\Delta_B^2/12} = \frac{12\,\sigma_x^2}{4x_{\max}^2 / 2^{2B}} = \frac{3 \cdot 2^{2B}}{\mathrm{CF}^2}, \\
10\log_{10}(\mathrm{SQNR}) &= 10\log_{10}(3) + 20\log_{10}(2)\,B - 20\log_{10}(\mathrm{CF})
\end{aligned}
$$

> **Symbol quick-key**: Canceling variance denominator $12$ against half-range factor $4$ leaves $3$, where $10\log_{10}(3) \approx 4.7712\ \mathrm{dB}$ and $20\log_{10}(2) \approx 6.0206\ \mathrm{dB}$.

This gives the unified SQNR law aligned with [Chapter 0 §0.1.2](00_math-foundations.md#sec-0-1-2):

$$
\mathbb{E}\bigl[e^2\bigr] = \frac{\Delta_B^2}{12}, \qquad \mathrm{SQNR}_{\mathrm{dB}} = 10\log_{10}\!\left(\frac{\sum_j x_j^2}{\sum_j (\hat{x}_j - x_j)^2}\right) \approx 6.0206\,B + 4.7712 - \mathrm{CF}_{\mathrm{dB}} \tag{14-11}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit & Typical Range |
|---|---|---|---|
| $B,\; \Delta_B$ | Control | Quantization bit width and real-valued step size | Integer $\ge 2$, positive real |
| $q_{\max},\; z_p$ | Parameter | Symmetric integer bound and asymmetric integer zero point | Integers (INT4 symmetric $q_{\max}=7$) |
| $\mathrm{CF},\; \mathrm{CF}_{\mathrm{dB}}$ | Signal | Signal peak-to-RMS ratio (crest factor and decibel form) | Sine $\sqrt{2}$ (`3.01 dB`); speech `12–18 dB` |
| $4.7712\ \mathrm{dB}$ | Constant | $10\log_{10}(3) = 1.7609 + 3.0103$, combining variance factor $12$ and half-range | Constant `dB`; minus sine `3.01` yields `+1.76 dB` |
| $\mathrm{SQNR}_{\mathrm{dB}}$ | Target | Ratio of signal power to quantization noise power | `dB` ($\uparrow$), drops `6.02 dB` per lost bit |

> **30-Second Check (`E14-07` & `1.6-bit` Ternary Size)**:
>
> - **Sine-Wave Crest-Factor Alignment**: For a sine wave ($\mathrm{CF}_{\mathrm{dB}} = 3.0103\ \mathrm{dB}$), Eq. `(14-11)` predicts $6.0206\times 8 + 4.7712 - 3.0103 = \mathbf{49.93\ \mathrm{dB}}$ (`E14-07` measures **`49.95 dB`**, and **`25.09 dB`** for INT4). Asymmetric INT4 lifts non-negative ReLU activations from `17.63 dB` to **`24.31 dB`** (`+6.68 dB`); per-channel INT4 rescues a `12×`-outlier weight matrix from `7.25 dB` to **`18.92 dB`** (`+11.66 dB`).
> - **1.6-bit Ternary Size & `KittenTTS 2`**: Restricting weights to $\{-1, 0, +1\}$ yields entropy $\log_2 3 \approx \mathbf{1.585\ \mathrm{bit}}$ per weight. Five ternary weights span $3^5 = 243 \le 256$ states, fitting cleanly inside 1 byte (8 bits) for exactly $8/5 = \mathbf{1.60\ \mathrm{bit/param}}$ (`0.20 B/param`). For **`KittenTTS 2`** (1.7B parameters), pure ternary weight mass is $1.7\times 10^9 \times 0.20 = 3.40\times 10^8\ \mathrm{B} \approx \mathbf{324.2\ \mathrm{MiB}}$ (decimal `340 MB`); adding group scales, vocabulary, and high-fidelity acoustic heads brings the full package to **`~492 MB` decimal (`~469 MiB`)**—less than one-sixth of FP16 (`3.17 GiB`).

<details data-pdf-mode="open-compact">
<summary>Advanced Derivation: Second-Order Hessian Sensitivity, the 4x-Per-Bit Law, and DP Bit-Width Allocation (Eq. 14-12, E14-11)</summary>

Identical parameter perturbations $\Delta\mathbf{w} = \widehat{\mathbf{w}} - \mathbf{w}$ barely ripple a flat plain (redundant inner LLM layers) yet cause loss to spike on a sharp ridge (vocoder output layers driving 24 kHz waveforms). At a converged minimum, first-order slope vanishes ($\nabla\mathcal{L} \approx \mathbf{0}$); assuming independent zero-mean rounding errors cancels off-diagonal cross terms, reducing the second-order Taylor expansion (full proof in [Appendix C §23.6](23_appendix-advanced-math.md#sec-23-6)) to a diagonal curvature sum:

$$
\Delta\mathcal{L}(\mathbf{w}) \approx \frac{1}{2}\Delta\mathbf{w}^\top \mathbf{H}\,\Delta\mathbf{w} \approx \frac{1}{2}\sum_{j} H_{jj}\,(\Delta w_j)^2
$$

Allocating per-layer bit widths $\{B_l\}$ across all $L_{\mathrm{lyr}}$ layers under average budget $\bar{B}$ solves the constrained minimization:

$$
\min_{\{B_l\}} \sum_{l=1}^{L_{\mathrm{lyr}}} \Delta\mathcal{L}_l(B_l) \qquad \text{s.t.}\qquad \frac{\sum_{l=1}^{L_{\mathrm{lyr}}} N_l B_l}{\sum_{l=1}^{L_{\mathrm{lyr}}} N_l} \le \bar{B} \tag{14-12}
$$

| Symbol | Plain-English Meaning | Engineering Role |
|---|---|---|
| $\nabla\mathcal{L},\; \mathbf{H}$ | First-order loss gradient and second-order curvature (Hessian) matrix | $\nabla\mathcal{L}\approx\mathbf{0}$ at convergence; $\mathbf{H}$ governs sensitivity |
| $H_{jj},\; \bar{H}_l$ | Diagonal curvature of weight $j$ and mean curvature of layer $l$ | Larger curvature means sharper loss sensitivity to rounding |
| $\mathbf{J}_y^\top \mathbf{J}_y$ | Gauss–Newton curvature approximation via output Jacobian | Vocoder $1920\times$ upsampling amplifies it ~$10^3\times$ over LLM layers |
| $N_l,\; B_l,\; \bar{B}$ | Layer-$l$ parameter count, allocated bit width, and average bit budget | Knapsack item size, decision variable, and total budget |

**Two-Line Bridge to the 4×-Per-Bit Law**: Since quantization step size halves with each extra bit ($\Delta_{B_l} \propto 2^{-B_l}$), substituting into mean-squared rounding error gives:

$$
\mathbb{E}\bigl[(\Delta w)^2\bigr] = \frac{\Delta_{B_l}^2}{12} \propto \bigl(2^{-B_l}\bigr)^2 = 4^{-B_l} \quad\Longrightarrow\quad \Delta\mathcal{L}_l(B_l) \propto \bar{H}_l \cdot 4^{-B_l}
$$

Thus every extra bit cuts a layer's loss perturbation by `4×`. In `E14-11`, exact DP over four equal-size layers with curvatures `[1, 2, 80, 2000]` under budget $\bar{B}=8$ chooses **`[4, 4, 8, 16]`**, contrasting with uniform 8-bit as follows:

| Layer | Curvature $\bar{H}_l$ | Uniform `[8,8,8,8]` Loss | Mixed `[4,4,8,16]` Bits | Mixed Loss | Engineering Takeaway |
|---|---:|---:|---:|---:|---|
| **Layer 1** | `1` | `0.000428` | `4-bit` | `0.114545` | Flat layer donates `4 bits` with modest rise |
| **Layer 2** | `2` | `0.000753` | `4-bit` | `0.262216` | Flat layer donates `4 bits` to fund tail layer |
| **Layer 3** | `80` | `0.031446` | `8-bit` | `0.031446` | Retains mid-tier precision |
| **Layer 4** | **`2000`** | **`0.738283`** | **`16-bit`** | **`0.000010`** | Steep output layer gains `8 bits`, erasing main loss |
| **Total** | Avg `8 bit` | **`0.770910`** | Avg `8 bit` | **`0.408216`** | **Identical budget, `1.89×` lower total distortion** |

</details>

![Figure 126: Three-subsystem heterogeneous quantization sensitivity spectrum and safe precision boundaries](../figures_en/fig126_concept_hetero_quant_3subsystems.png)

**Three Questions to Read Figure 126**: **(1) Where does memory compression hit a wall from left to right?** The LLM backbone tolerates FP8/INT8 or W4A16, the audio encoder hits its red line at `W4A8` (activations must not drop to 4-bit), and the vocoder collapses under full 4-bit. **(2) Why can you never approve quantization from text scores alone?** Under 6-bit mixed precision, translation difference spans zero while emotion recognition drops significantly by `-3.71 pp`. **(3) Why is vocoder precision so cheap to protect?** It accounts for just `1%–6%` of a 9B omni stack yet guards the final 24 kHz waveform boundary.

<a name="sec-14-3-2"></a>

### 14.3.2 Subsystem 1: LLM Backbone "Lexical Blindspot" (`arXiv:2609.26823`) & Rotation/KV Compression

Geng et al. (`arXiv:2609.26823`, *Text Scores Do Not Establish Performance on Lexically Non-Diagnostic Speech Tasks*) documented the **lexical blindspot**: under mixed-precision quantization on Qwen2-Audio, **FLEURS speech translation (chrF)**—solvable primarily from lexical content—diverges sharply from prosody-dependent **RAVDESS speech emotion recognition (SER)**:

| Qwen2-Audio Mixed-Precision Setup | FLEURS $\Delta\mathrm{chrF}$ vs. FP16 (95% CI) | RAVDESS SER ($\uparrow$) | $\Delta\mathrm{SER}$ vs. FP16 (Cluster CI / $p$-value) | Matched-Budget Comparison |
|---|---|---|---|---|
| **FP16 Baseline** | `0` (ref) | `70.12%` | — | Full-precision reference |
| **6-bit Curated Allocation** | `-0.13` `[-0.41, 0.10]` | `66.41%` | **`-3.71 pp`** `[-6.05, -1.37]` (**$p=0.0148$**) | Below uniform `68.36%` and front-block `68.16%`; diff CI includes 0 |
| **7-bit Curated Allocation** | `-0.05` `[-0.33, 0.19]` | `68.95%` | `-1.17 pp` `[-2.73, 0.20]` ($p=0.2656$) | Below front-block `73.44%` and uniform `70.31%` |

The geometry is transparent: high-amplitude lexical directions (`±2.40`) sit far from decision boundaries and survive coarse rounding, whereas subtle paralinguistic emotion subspaces (`±0.36`) sit right beside the quantization dead zone. `E14-08` reproduces this split in a 32D latent toy model: at 6-bit, lexical accuracy stays `100.0%` while emotion drops **`-3.6 pp`**; extrapolating to 4-bit leaves lexical intact yet crashes emotion by **`-34.0 pp`**.

<details data-pdf-mode="open-compact">
<summary>Extended Mechanisms: Orthogonal Rotation Smoothing (QuaRot / SpinQuant) and KIVI Asymmetric 2-bit KV Compression</summary>

- **Orthogonal Rotation Smoothing**: Exploiting invariance $(\mathbf{X}\mathbf{Q}^\top)(\mathbf{Q}\mathbf{W}) = \mathbf{X}\mathbf{W}$ for $\mathbf{Q}\mathbf{Q}^\top = \mathbf{I}$, right-multiplying a spike `[10.0, 0.2]` by the $2\times 2$ Hadamard matrix $\mathbf{H}_2 = \frac{1}{\sqrt{2}}\begin{bmatrix}1 & 1 \\ 1 & -1\end{bmatrix}$ gives $[(10.0+0.2)/\sqrt{2},\; (10.0-0.2)/\sqrt{2}] = \mathbf{[7.212,\; 6.930]}$, flattening the spike immediately. **QuaRot** (`2404.00456`) uses randomized Hadamard rotations for Llama-2-70B `W4A4KV4` (PPL `3.32 → 3.79`), and **SpinQuant** (`2405.16406`) learns fusible rotations on the Stiefel manifold (the smooth surface of all orthogonal matrices) to lift Mistral-7B `W4A4KV4` 8-task mean from `52.4%` to `68.6%`. Rotation flattens outliers but still requires Red Line #4 paralinguistic probes.
- **KIVI Asymmetric 2-bit KV Compression** (`2402.02750`): Picture the KV cache as a 2D grid with rows = token steps and columns = feature channels. Key outliers form vertical stripes along fixed channels and must be **quantized per column (per-channel)** ($G=32$; quantizing per row blows relative error from `9.60` to `47.00`). Values have no fixed outlier columns—outliers scatter across individual time rows—and must be **quantized per row (per-token)** (quantizing per column jumps error from `3.55` to `49.89`). Keeping a recent $R=128$-step **FP16 residual window** cuts peak VRAM by `2.6×` and lifts throughput `2.35×–3.47×`.

</details>

<a name="sec-14-3-3"></a>

### 14.3.3 Subsystem 2: Audio Encoder Activation Red Line (`W4A8` vs. `W4A4`)

Audio encoders (Conformer, Whisper Encoder, AuT) directly ingest high-dynamic-range vowels alongside faint fricatives (/s/, /sh/, /f/ at 4–7 kHz) spanning tens of decibels. Plugging a noisy vowel-plus-fricative crest factor $\mathrm{CF}\approx 8$ (`18.06 dB`) into Eq. `(14-11)` forces INT4 activation SQNR down to $6.0206\times 4 + 4.7712 - 18.06 = \mathbf{10.79\ \mathrm{dB}}$ (~`10.8 dB`), closely matching `E14-09`'s measured `8.59 dB`.

Two published studies draw a crisp boundary: **(1) Conformer QAT** (quantization-aware training, simulating low-bit rounding during training, `arXiv:2203.15952` Table 1): on LibriSpeech `test-clean / test-other`, Conformer-L FP32 scores `2.0% / 4.4%`, `W4A8` holds steady at `2.1% / 4.4%`, while pushing activations to INT4 (`W4A4`) spikes WER to `3.1% / 8.2%` (`+3.8 pp`). **(2) Whisper-small PTQ** (post-training quantization without retraining, `arXiv:2511.08093` Table 2): versus FP32 (`3.48% / 11.88%`), dynamic INT8 cuts footprint `-57%` while holding `test-other` at `10.65%`, whereas naive 4-bit PTQ degrades `test-other` by `+1.61` to `+2.21 pp`.

`E14-09` replicates this gap on noisy 8 dB SNR fricatives: `W4A8` achieves **`26.71 dB`** activation SQNR, **`26.57 dB`** reconstruction SI-SDR, and **`-18.84 dB`** fricative error; switching to `W4A4` collapses them to **`8.59 dB`**, **`9.89 dB`**, and **`-2.06 dB`** (`+16.78 dB` degradation).

> **Live Audition Pair (Group B · Encoder `W4A8` vs. `W4A4`, 16 kHz / 2.56 s, derived from real Mandarin female speech `zh_female_clean.wav` at 8 dB SNR, shared gain `1.0008`; lower volume before listening)**
>
> - **Safe tier `W4A8`**: [ch13_encoder_w4a8_fricative_clean.wav](../codes/chapters/ch13/audio/ch13_encoder_w4a8_fricative_clean.wav) (SI-SDR `23.22 dB`, fricative error `-16.49 dB`)
> - **Collapsed tier `W4A4`**: [ch13_encoder_w4a4_fricative_degraded.wav](../codes/chapters/ch13/audio/ch13_encoder_w4a4_fricative_degraded.wav) (SI-SDR `7.12 dB`, fricative error `-0.99 dB`)
> - **Exact cue points**: Focus on the 4–7 kHz sibilant onsets and breathy consonant tails in the real Mandarin utterance—crisp sibilance under `W4A8` blurs into coarse quantization hiss under `W4A4`. Engineering rule: keep audio encoders at FP16/BF16, FP8, or dynamic INT8 (`W4A8` under QAT); avoid `W4A4`.

<a name="sec-14-3-4"></a>

### 14.3.4 Core Group 7: BigVGAN `Snake` Quantization Cliff & `T-Mimi` Mixed Precision

Neural codec decoders and vocoders (HiFi-GAN, BigVGAN, Mimi, Code2Wav) sit directly on the 24 kHz waveform output and form the most fragile link in the stack. **Why did BigVGAN invent the periodic `Snake` activation?** Natural speech consists of periodic pitch harmonics, whereas piecewise-linear ReLU struggles to extrapolate periodic waveforms smoothly; BigVGAN adds $\frac{1}{\alpha}\sin^2(\alpha x)$ to give the network a periodic inductive bias—yet the same periodicity amplifies quantization phase offsets into metallic buzzing.

Using the double-angle identity $\sin^2(\alpha x) = \frac{1-\cos(2\alpha x)}{2}$ yields the first and second derivatives cleanly (`E14-10`):

$$
\mathrm{Snake}_\alpha(x) = x + \frac{1}{\alpha}\sin^2(\alpha x), \qquad \frac{\mathrm{d}}{\mathrm{d}x}\mathrm{Snake}_\alpha(x) = 1 + \sin(2\alpha x) \in [0, 2], \qquad \frac{\mathrm{d}^2}{\mathrm{d}x^2}\mathrm{Snake}_\alpha(x) = 2\alpha\cos(2\alpha x) \tag{14-13}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit & Typical Range |
|---|---|---|---|
| $x,\; \delta x$ | Input / Noise | Vocoder pre-activation feature and quantization rounding offset | Real; full INT4 induces $\delta x \sim 0.05$ |
| $\alpha$ | Architecture | High-frequency periodic modulation parameter in `Snake` | Positive real (often $\alpha \ge 5.0$ in high-freq channels) |
| $1+\sin(2\alpha x)$ | First Gain | Local linear slope peaking at `2×` amplification | Dimensionless in $[0, 2]$ |
| $2\alpha\cos(2\alpha x)$ | Curvature | Second-order curvature scaling linearly with $\alpha$ | Real; second-harmonic distortion scales as $\alpha\,\delta x^2$ |

Expanding the quantization perturbation $x \to x + \delta x$ to second order reveals the exact source of metallic buzzing:

$$
\begin{aligned}
\mathrm{Snake}_\alpha(x + \delta x) - \mathrm{Snake}_\alpha(x)
&\approx \mathrm{Snake}'_\alpha(x)\,\delta x + \frac{1}{2}\mathrm{Snake}''_\alpha(x)\,(\delta x)^2 \\
&= \bigl(1 + \sin(2\alpha x)\bigr)\,\delta x + \alpha\cos(2\alpha x)\,(\delta x)^2
\end{aligned}
$$

> **Symbol quick-key**: The linear term modulates rounding noise $\delta x$ by $\sin(2\alpha x)$ directly into **second-harmonic** spurs, while the quadratic term $\alpha\cos(2\alpha x)(\delta x)^2$ scales linearly with frequency parameter $\alpha$.

> **30-Second Check & Degenerate Limit (`E14-10`)**: At $\alpha = 5.0$, even a small 4-bit offset $\delta x = 0.05$ shifts phase by $2\alpha\delta x = 0.50\ \mathrm{rad} \approx 28.6^\circ$, exciting strong second-harmonic metallic buzz via $\sin(2\alpha x)$ and $\alpha(\delta x)^2$. In `E14-10`'s toy vocoder, inner INT8 + tail FP32 preserves **`41.54 dB`** SI-SDR (high-frequency spurs `-23.19 dB`), full INT8 drops to `37.33 dB`, and full INT4 falls off a cliff to **`12.45 dB`** with spurs surging to **`+6.37 dB`** (`+29.56 dB` worse). See **Figure 14-SVG panel `(b)`** (`Snake(x), α=5`), alongside Group A real-speech audition `SI-SDR 34.7→7.4 dB` (distinct from `E14-10`'s toy kernel `41.54→12.45 dB`) and the `T-Mimi` 50k-step `PESQ −0.67` red-line card. **Degenerate Limit**: As $\alpha \to 0^+$, $\frac{1}{\alpha}\sin^2(\alpha x) \approx \alpha x^2 \to 0$, collapsing to identity with zero phase amplification.

Meta's **`T-Mimi`** (`arXiv:2601.20094`, 12 causal Transformer layers $T_{1\text{–}12}$ + linear waveform head $L$) confirms this exact hierarchy via layerwise QAT (full-training §4.2.2 vs. 50k-step Table 2 protocol boundaries documented in [`docs/source-authority.md`](../docs/source-authority.md#english)):

| T-Mimi Layerwise QAT Setup | Footprint `MiB` (decimal `MB`) | PESQ-WB ($\uparrow$) | STOI ($\uparrow$) | SI-SDR (dB) | Engineering Takeaway |
|---|---|---|---:|---:|---|
| **FP32 Full Precision (converged)** | `155.6` (`163.2`) | **`3.21`** | — | — | Unquantized 24 kHz ceiling |
| **Full 4-bit** (50k steps) | `19.5` (`20.4`) | **`2.32`** | `0.96` | `15.82` | Drops `-0.67` vs. matched-step mixed precision |
| **Full 8-bit** (50k steps) | `38.9` (`40.8`) | `2.74` | `0.97` | `18.42` | Quantizing the linear waveform head adds high-freq grit |
| **$T_{1\text{–}10}$ 8-bit + $T_{11\text{–}12}, L$ FP32** | **`65.5` (`68.7`, `-58%`)** | **`2.99` (50k) / `3.16` (conv.)** | `0.98` | `19.62` | Galaxy S22 `80 ms` chunk in **`4.4 ms`** (RTF `0.055`, `9.57×` faster) |

In parallel, **`BitTTS`** (`arXiv:2506.03515`) applies 1.58-bit ternary QAT to compress JETS from decimal `25.66 MB` to `4.39 MB` (MOS moves from `3.75` to `3.09`, still far ahead of a slim 32-bit model at `1.20`).

> **Live Audition Set (Group A · Vocoder Precision Cliff, 16 kHz / 2.56 s, derived from real English female speech `en_female_clean.wav`, shared gain `1.1357`; lower volume before listening)**
>
> - **FP32 Clean Reference**: [ch13_ref_fp32_speech.wav](../codes/chapters/ch13/audio/ch13_ref_fp32_speech.wav)
> - **Mixed Precision (Inner INT8 + Tail FP32)**: [ch13_vocoder_mixed_int8_fp32tail.wav](../codes/chapters/ch13/audio/ch13_vocoder_mixed_int8_fp32tail.wav) (SI-SDR `34.72 dB`, spurs `-21.28 dB`)
> - **Full INT4 Counterexample**: [ch13_vocoder_full_int4_buzz.wav](../codes/chapters/ch13/audio/ch13_vocoder_full_int4_buzz.wav) (SI-SDR `7.43 dB`, metallic buzz `+5.10 dB`; listen for persistent high-frequency metallic buzz across sustained vowels)

![Figure 61: Three-subsystem heterogeneous quantization ablations: LLM lexical blindspot, audio encoder W4A8/W4A4, and T-Mimi mixed precision](../figures_en/fig61_ch12_hetero_quant_tmimi.png)

**Three Questions to Read Figure 61**: **(1) How does panel `(a)` prove the lexical blindspot?** Under 6-bit curated allocation, translation delta `-0.13` spans zero while RAVDESS emotion drops significantly by `-3.71 pp`. **(2) What does panel `(b)` depict?** It illustrates how coarse encoder quantization amplifies WER degradation under noise, with signal-level distortion quantified in `E14-09` (always lock dataset and normalizer when auditing). **(3) Which two datasets share panel `(c)`?** The left axis plots `T-Mimi` 24 kHz PESQ-WB (converged `3.21 / 3.16` vs. 50k-step `2.74 / 2.32`), while the right axis plots `E14-10`'s 16 kHz toy-kernel SI-SDR (`41.54 / 37.33 / 12.45 dB`).

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en&embed=1" data-sim-title="Lab 6 Interactive Micro-Simulator: Heterogeneous Quantization Vocoder Audition & VRAM Concurrency Calculator">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 6 Heterogeneous Quantization Vocoder Audition &amp; VRAM Concurrency Calculator
      <span class="sim-embed-sub">Switch between 7B dense / 30B-A3B MoE, 3-subsystem precisions (including 1.6-bit ternary), and edge-cloud presets (KittenTTS 2 / TensorRT-Edge-LLM / SGLang-Omni v0.3.0 / NeuroPilot) in Tab 6A to verify single-H100 VRAM and concurrency caps, sweep heavy-tail kurtosis κ, and audition the full-INT4 vocoder metallic buzz counterexample (50k-step PESQ 2.99 vs. 2.32)</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Production 3-Subsystem Quantization Recipe & Failure Boundary**: **(1) Thinker backbone**: FP8/INT8 in cloud, W4A16 / `Q4_K_M` on edge (or 1.6-bit ternary under extreme footprint caps), always paired with paralinguistic probes for affective tasks. **(2) Talker & audio encoder**: stay at FP16/BF16, FP8, or dynamic INT8 (`W4A8` with QAT); avoid `W4A4`. **(3) Codec decoder & vocoder**: representing only `1%–6%` of stack weights, default to **FP16/FP32**, stepping down only on ultra-tight phones via `T-Mimi` (inner 8-bit QAT + final two layers and linear head in FP32).

---

<a name="sec-14-4"></a>

## 14.4 `[★★ Advanced]` Few-Step Flow-Matching Distillation & Long-Audio Dynamic Compute

Even after stage disaggregation and heterogeneous quantization, two compute mountains remain: multi-step flow matching with **CFG (classifier-free guidance, running both conditional and unconditional passes every step)** still burns `20–64` **NFE (number of function evaluations, i.e., full neural forward passes)** on generation TTFA, while 1 hour of `25–50 Hz` audio produces `90K–180K` tokens that overwhelm $O(S^2)$ prefill. This section covers **few-step flow-matching distillation (`1–4 NFE`)** and **time/depth dual-axis dynamic compute**: the main body covers physical mechanisms, benchmark anchors, and the closed-form `SPAR-K` steady-state derivation, while the five distillation equation families and time-axis pruning details fold into expandable drawers.

<a name="sec-14-4-1"></a>

### 14.4.1 Few-Step Flow-Matching Distillation (`1–4 NFE`): From Curved-Spiral Divergence to MeanFlow / LSD

Standard flow matching learns instantaneous tangent velocity $\mathbf{v}_\theta(\mathbf{z}_\tau, \tau)$. Forcing a curved velocity field into 2 Euler steps is like driving blindfolded along the tangent off a mountain hairpin: in `E14-12`'s 2D inward-spiraling toy flow (a curved velocity field spiraling toward a target with spin rate $\omega=2.4$ and decay $\lambda=1.6$; exact ODE in `E14-12`), 2-step Euler has a per-step amplification factor of `1.217 > 1` and terminal error **`2.99541`** (versus `0.007787` for 16-step midpoint). Directly learning average chord velocity or flow maps from $\tau_{\mathrm{src}}$ to $\tau_{\mathrm{dst}}$ (Consistency, Shortcut, MeanFlow, LSD) drives error to machine zero while folding CFG into a single pass.

> **Live Audition Set (Group C · Few-Step ODE Distillation, 16 kHz / 2.56 s, derived from real English female speech `en_female_clean.wav`, shared gain `1.1806`; lower volume before listening)**: 16-step midpoint reference [ch13_ode_16step_reference.wav](../codes/chapters/ch13/audio/ch13_ode_16step_reference.wav) | Naive 2-step Euler collapse [ch13_ode_2step_naive_euler_collapse.wav](../codes/chapters/ch13/audio/ch13_ode_2step_naive_euler_collapse.wav) (SI-SDR `-19.68 dB`, mean latent L2 error `4.3203`, severe overshoot and spectral muffling) | 2-step MeanFlow distilled [ch13_ode_2step_meanflow_clean.wav](../codes/chapters/ch13/audio/ch13_ode_2step_meanflow_clean.wav) (SI-SDR `18.88 dB`, mean latent L2 error `0.0`, clean recovery at `8×` fewer steps).

![Figure 62: Few-step flow-matching distillation quality retention across 1-32 NFE and streaming RTF / RTFx speedup](../figures_en/fig62_ch12_fewstep_distill_nfe.png)

**Three Questions to Read Figure 62**: **(1) Why does the undistilled red dotted curve plummet in panel `(a)`?** Standard OT-CFM + CFG requires `16–32 NFE` to cross the near-lossless line and collapses at `2 NFE`, whereas `IntMeanFlow` and `Kyutai LSD` hug the ceiling right inside the green `2–4 NFE` sweet spot. **(2) Why can 16-step CFM not run real-time in panel `(b)`?** Sixteen steps with CFG total `32 NFE`; at `3.2 ms/NFE`, compute takes `102.4 ms` against an `80 ms` hop (`RTF = 1.28 > 1`). Distilling to `2 NFE` and `1 NFE` drops RTF to `0.08` (`12.5×` real-time) and `0.04` (`25.0×` real-time, **`32.0×`** total speedup). **(3) Why prefer `2–4 NFE` over blindly chasing 1 step?** One-step models slightly dull broadband fricatives and dense soundscapes, while `2–4 NFE` already leaves `6×–12×` real-time headroom.

<details data-pdf-mode="open-compact">
<summary>Advanced Expansion: Five Few-Step Distillation Equation Families (Eq. 14-14 to Eq. 14-18) and Representative Systems</summary>

**Flow-Time Direction Convention**: This drawer follows forward flow time $\tau=0$ (pure noise) $\to \tau=1$ (target speech), obeying global symbols `N2` (start/end flow times $\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}$) and `N5` (CFG guidance strength $w_{\mathrm{cfg}} \ge 1$):

- **1. Consistency Models (CoMoSpeech `2305.06908` / FlashSpeech `2404.14700`)**: Map any point $\mathbf{z}_\tau$ on an ODE trajectory directly to the endpoint with boundary identity:
  $$
  f_\theta(\mathbf{z}_\tau, \tau) = f_\theta(\mathbf{z}_{\tau'}, \tau') \quad \forall\,\tau,\tau' \in [0, 1], \qquad f_\theta(\mathbf{z}_1, 1) = \mathbf{z}_1 \tag{14-14}
  $$
- **2. Rectified Flow Straightening & CFG Absorption (VoiceFlow `2309.05027` / ZipVoice `2506.13053`)**: Fold dual-branch teacher CFG into a single student pass (ZipVoice-Distill 4 NFE runs ~`23.7×` faster than 32-NFE F5-TTS on H20 and ~`30.56×` faster on single-thread Xeon):
  $$
  \mathbf{v}_{\mathrm{cfg}}(\mathbf{z}_\tau, \tau, \mathbf{c}) = w_{\mathrm{cfg}}\,\mathbf{v}_{\mathrm{teach}}(\mathbf{z}_\tau, \tau, \mathbf{c}) - (w_{\mathrm{cfg}} - 1)\,\mathbf{v}_{\mathrm{teach}}(\mathbf{z}_\tau, \tau, \varnothing) \tag{14-15}
  $$
- **3. Shortcut Models (`2410.12557`)**: Enforce the self-consistency rule that **"taking one large step $2\delta$ averages two consecutive half-steps $\delta$"** (exact flow residual `0.0` in `E14-13`):
  $$
  \mathbf{s}_\theta(\mathbf{z}_\tau, \tau, 2\delta) = \frac{1}{2}\Bigl[\mathbf{s}_\theta(\mathbf{z}_\tau, \tau, \delta) + \mathbf{s}_\theta\!\bigl(\mathbf{z}_\tau + \delta\,\mathbf{s}_\theta(\mathbf{z}_\tau, \tau, \delta),\; \tau + \delta,\; \delta\bigr)\Bigr] \tag{14-16}
  $$
- **4. MeanFlow Average-Velocity Identity (`2505.13447`)**: Check on 1D parabola $z(\tau)=\tau^2$ ($v(\tau)=2\tau$, average velocity $u = \tau_{\mathrm{src}}+\tau_{\mathrm{dst}}$), where $v(\tau_{\mathrm{src}}) + (\tau_{\mathrm{dst}}-\tau_{\mathrm{src}})\frac{\mathrm{d}u}{\mathrm{d}\tau_{\mathrm{src}}} = 2\tau_{\mathrm{src}} + (\tau_{\mathrm{dst}}-\tau_{\mathrm{src}}) = u$. In higher dimensions, take the total derivative of $(\tau_{\mathrm{dst}}-\tau_{\mathrm{src}})\mathbf{u} = \int_{\tau_{\mathrm{src}}}^{\tau_{\mathrm{dst}}}\mathbf{v}(\mathbf{z}_s,s)\mathrm{d}s$ with respect to the lower limit $\tau_{\mathrm{src}}$:
  - Product rule on the left yields $-\mathbf{u} + (\tau_{\mathrm{dst}}-\tau_{\mathrm{src}})\frac{\mathrm{d}\mathbf{u}}{\mathrm{d}\tau_{\mathrm{src}}}$;
  - Fundamental theorem of calculus on the right yields $-\mathbf{v}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}})$;
  - Rearranging and applying the chain rule $\frac{\mathrm{d}\mathbf{u}}{\mathrm{d}\tau_{\mathrm{src}}} = \frac{\partial \mathbf{u}}{\partial \mathbf{z}}\mathbf{v} + \frac{\partial \mathbf{u}}{\partial \tau_{\mathrm{src}}}$ (computing $\frac{\partial \mathbf{u}}{\partial \mathbf{z}}\mathbf{v}$ via **JVP, Jacobian–vector product** autodiff; `E14-13` residual `6.36e-11`) gives:
  $$
  \mathbf{u}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) = \mathbf{v}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}) + (\tau_{\mathrm{dst}} - \tau_{\mathrm{src}})\!\left(\frac{\partial \mathbf{u}}{\partial \mathbf{z}}\mathbf{v} + \frac{\partial \mathbf{u}}{\partial \tau_{\mathrm{src}}}\right) \tag{14-17}
  $$
- **5. JVP-Free Integral Mean Velocity (`IntMeanFlow` `2510.07979`)**: Averages teacher velocities directly across $[\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}]$, eliminating memory-heavy JVP backpropagation:
  $$
  \mathbf{u}_{\mathrm{int}}(\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) = \frac{1}{\tau_{\mathrm{dst}} - \tau_{\mathrm{src}}}\int_{\tau_{\mathrm{src}}}^{\tau_{\mathrm{dst}}}\mathbf{v}_{\mathrm{teach}}(\mathbf{z}_s, s)\,\mathrm{d}s
  $$
- **6. Lagrangian Self-Distillation (LSD `2505.18825`)**: Fits flow maps $\mathbf{X}_{\tau_{\mathrm{src}},\tau_{\mathrm{dst}}}$ without a teacher (`E14-13` 1-step error `2.29e-16`), powering Kyutai CALM / Pocket-TTS (`6×` real-time on dual-core M4 CPU):
  $$
  \frac{\partial}{\partial \tau_{\mathrm{dst}}}\mathbf{X}_{\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}}(\mathbf{z}_{\tau_{\mathrm{src}}}) = \mathbf{v}\!\left(\mathbf{X}_{\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}}(\mathbf{z}_{\tau_{\mathrm{src}}}),\, \tau_{\mathrm{dst}}\right) \tag{14-18}
  $$

**Nine-Symbol Quick Key for Eqs. `(14-14)`–`(14-18)`**:
- $\mathbf{z}_\tau$: latent audio state at flow time $\tau \in [0, 1]$; $f_\theta$: consistency endpoint-mapping network.
- $\mathbf{c} / \varnothing$: conditioning prompt (text/timbre) vs. null unconditional token; $\mathbf{v}_{\mathrm{teach}}$: multi-step teacher velocity field.
- $\mathbf{s}_\theta,\; \delta$: Shortcut step-conditioned average-velocity network and half-step size (merged into $2\delta$).
- $\mathbf{u}$: MeanFlow average velocity over $[\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}]$ (with JVP-free integral variant $\mathbf{u}_{\mathrm{int}}$).
- $\mathbf{X}_{\tau_{\mathrm{src}},\tau_{\mathrm{dst}}}$: Lagrangian flow-map operator advancing a state from $\tau_{\mathrm{src}}$ directly to $\tau_{\mathrm{dst}}$.

| Representative System | Reference | Core Mechanism | Target NFE | Representative Measured Result |
|---|---|---|---|---|
| **CoMoSpeech / FlashSpeech** | `2305.06908` / `2404.14700` | Consistency / latent consistency + adversarial | 1–2 steps | `20×–150×` speedup vs. diffusion baselines |
| **ZipVoice-Distill** | `2506.13053` | Vector-field + CFG distillation | 4 NFE | `23.7×` faster than 32-NFE F5-TTS on H20 |
| **DMD2 / DMOSpeech 2** | `2405.14867` / `2507.14988` | Distribution matching + GRPO duration tuning | 4 steps (6–14 + 2–3 teacher-guided) | Balances zero-shot naturalness and low step count |
| **IntMeanFlow / Latent MeanFlow** | `2510.07979` / `2606.18072` | JVP-free integral / 1-step latent vocoder | 1–3 steps | Up to `17×` RTF gain on 1-step latent vocoder |
| **CALM / Pocket-TTS** | `2509.06926` / `2505.18825` | Continuous VAE + small-MLP LSD | 1–few steps | 100M dual-core M4 CPU `6×` real-time, `~200 ms` TTFA |

</details>

<a name="sec-14-4-2"></a>

### 14.4.2 Core Group 8 (Part 1): Long-Audio Dynamic Pruning & Closed-Form `SPAR-K` Periodic Exit

Understanding-side acceleration attacks **time length $S$ (`Triage`, `AudioTETRIS`)** and **depth $L_{\mathrm{lyr}}$ plus shallow KV (`SPAR-K`, `AudioKV`)** orthogonally. The two time-axis pre-pruning equations fold below; here we derive `SPAR-K`'s exact periodic steady-state drift ceiling and `AudioKV`'s layerwise cache budget.

<details data-pdf-mode="open-compact">
<summary>Advanced Expansion: Time-Axis Closed-Form Pruning Triage (Eq. 14-19) and Geometric Transition Selection AudioTETRIS (Eq. 14-20)</summary>

- **`Triage` Pre-Prefill Closed-Form Ridge Pruning** (`arXiv:2609.38878`): Fits internal LLM attention importance $\mathbf{a}$ directly from audio encoder features $\mathbf{H}$ (with an unpenalized intercept column $\mathbf{1}$), pruning redundant frames at keep rate $\rho_{\mathrm{keep}}$ before prefill. **Why does attention cost drop quadratically?** Self-attention computes an $S \times S$ score matrix; shrinking length to $\rho_{\mathrm{keep}} S$ scales both height and width, leaving $\rho_{\mathrm{keep}}^2 S^2$ entries and saving $1 - \rho_{\mathrm{keep}}^2$. In the paper, this expands Qwen2.5-Omni-3B's effective window from `22 min` to `62 min`; toy simulation `E14-14` keeps `35.5%` of frames, giving a `61.97 min` effective window, **`87.4%`** prefill attention savings, and synthetic $R^2=0.809$:
  $$
  \mathbf{w}^* = \bigl(\mathbf{H}^\top \mathbf{H} + \lambda \mathbf{I}\bigr)^{-1}\mathbf{H}^\top \mathbf{a}, \qquad \hat{a}_t = \mathbf{h}_t^\top \mathbf{w}^*, \qquad \Delta \mathrm{FLOP}_{\mathrm{attn}} = 1 - \rho_{\mathrm{keep}}^2 \tag{14-19}
  $$

  | Symbol | Plain-English Meaning | Role & Typical Value |
  |---|---|---|
  | $\mathbf{H},\; \mathbf{h}_t$ | Audio encoder feature matrix and frame-$t$ feature vector | Input features (with intercept $\mathbf{1}$) |
  | $\mathbf{a},\; \hat{a}_t$ | Calibrated LLM attention importance and linear prediction | Target & pre-prefill keep score |
  | $\lambda,\; \mathbf{w}^*$ | Ridge penalty and closed-form linear weight vector | $\lambda=0.01$, fitted once offline |
  | $\rho_{\mathrm{keep}},\; \Delta \mathrm{FLOP}_{\mathrm{attn}}$ | Retained frame ratio and quadratic attention FLOP savings | `0.355` $\to$ saves `87.4%` |

- **`AudioTETRIS` Acoustic Geometric Transition Pruning** (`arXiv:2610.13600`): Steady vowels barely change across adjacent frames (e.g., scalar frames `[1, 1, 1]` give middle transition $|1-1|+|1-1|=0$), whereas brief consonant bursts spike local feature transitions $g_t$ (`[1, 5, 1]` gives $|5-1|+|1-5|=8$). At `75%` pruning in `E14-15`, uniform $4\times$ striding recalls only `30.0%` of consonant bursts (`31.62%` transition energy), whereas Eq. `(14-20)` recalls **`100.0%`** (`88.09%` energy):
  $$
  g_t = \bigl\|\mathbf{h}_t - \mathbf{h}_{t-1}\bigr\|_2 + \bigl\|\mathbf{h}_{t+1} - \mathbf{h}_t\bigr\|_2 \tag{14-20}
  $$

</details>

#### `SPAR-K` Scheduled Periodic Alternating Early Exit (Eq. 14-21) & `AudioKV` Layerwise Cache (Eq. 14-21b, `E14-16`)

If autoregressive speech generation copies text models by exiting early at shallow layer $L_{\mathrm{exit}}$ on every step, each tiny shallow truncation error enters the KV cache and propagates into future frames until acoustic drift snowballs. **`SPAR-K`** (`arXiv:2603.09215`) alternates periodically: for every $P$ frames, the first $P-1$ frames exit at $L_{\mathrm{exit}}$, and frame $P$ runs all $L_{\mathrm{lyr}}$ layers to reset drift by factor $\kappa_{\mathrm{ref}}$:

$$
e_t = \begin{cases}
\kappa_{\mathrm{ref}}\, e_{t-1}, & t \equiv 0 \pmod{P} \quad (\text{full refresh}), \\
\lambda_{\mathrm{kv}}\, e_{t-1} + \delta_{\mathrm{sh}}, & \text{otherwise} \quad (\text{exit at } L_{\mathrm{exit}}),
\end{cases}
\qquad
e_{\mathrm{peak}}^* = \frac{\delta_{\mathrm{sh}}\bigl(1 - \lambda_{\mathrm{kv}}^{P-1}\bigr)}{(1 - \lambda_{\mathrm{kv}})\bigl(1 - \kappa_{\mathrm{ref}}\lambda_{\mathrm{kv}}^{P-1}\bigr)} \tag{14-21}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit & Typical Range |
|---|---|---|---|
| $e_t,\; e_{\mathrm{peak}}^*$ | State / Target | Accumulated acoustic drift at frame $t$ and periodic steady-state peak | Non-negative dimensionless |
| $P,\; L_{\mathrm{exit}}$ | Control | Full-depth refresh period and shallow exit layer index | Positive integers (`E14-16`: $P=4, L_{\mathrm{exit}}=16/32$) |
| $\lambda_{\mathrm{kv}},\; \delta_{\mathrm{sh}}$ | Dynamics | Per-step drift decay rate and shallow-exit drift injection | $\lambda_{\mathrm{kv}}\in(0,1)$ (`0.94`), $\delta_{\mathrm{sh}}>0$ (`0.06`) |
| $\kappa_{\mathrm{ref}}$ | Control | Residual drift retention factor after full-depth refresh | $(0, 1)$ (`0.08`; smaller means cleaner reset) |

> **Zero-Skip `SPAR-K` Steady-State Derivation & Frame-by-Frame Trace**: Let $e_0^*$ be steady-state drift immediately after a full refresh. Writing the first two shallow steps explicitly gives $e_1 = \lambda_{\mathrm{kv}} e_0^* + \delta_{\mathrm{sh}}$ and $e_2 = \lambda_{\mathrm{kv}}^2 e_0^* + \delta_{\mathrm{sh}}(1 + \lambda_{\mathrm{kv}})$; after $P-1$ steps, geometric summation yields pre-refresh peak $e_{\mathrm{peak}}^* = \lambda_{\mathrm{kv}}^{P-1} e_0^* + \delta_{\mathrm{sh}}\frac{1-\lambda_{\mathrm{kv}}^{P-1}}{1-\lambda_{\mathrm{kv}}}$. Step $P$ resets the next cycle to $e_0^* = \kappa_{\mathrm{ref}} e_{\mathrm{peak}}^*$; substituting back and collecting $(1 - \kappa_{\mathrm{ref}}\lambda_{\mathrm{kv}}^{P-1}) e_{\mathrm{peak}}^* = \delta_{\mathrm{sh}}\frac{1-\lambda_{\mathrm{kv}}^{P-1}}{1-\lambda_{\mathrm{kv}}}$ produces the right-hand side of Eq. `(14-21)`.
>
> - **Degenerate Limits**: Without refresh ($P \to \infty$), $\lambda_{\mathrm{kv}}^{P-1} \to 0$ and drift approaches the continuous-exit fixed point $e_\infty = \delta_{\mathrm{sh}}/(1-\lambda_{\mathrm{kv}}) = 0.06/0.06 = \mathbf{1.0}$. Under exact reset ($\kappa_{\mathrm{ref}} = 0$), the second denominator factor reduces to `1`.
> - **Numerical Check (`E14-16` First 9 Frames)**: Plugging $\lambda_{\mathrm{kv}}=0.94,\ \delta_{\mathrm{sh}}=0.06,\ \kappa_{\mathrm{ref}}=0.08,\ P=4$ gives $e_{\mathrm{peak}}^* = (1-0.94^3)/(1-0.08\times 0.94^3) = \mathbf{0.1815}$ (**`5.51×`** below naive continuous exit's 120-frame peak `0.9994`) while saving $(3/4)\times(16/32) = \mathbf{37.5\%}$ of layer evaluations. Starting from $e_0=0$, the sawtooth trace unfolds cleanly:

| Frame $t$ | Mode | Recurrence Step | Drift $e_t$ |
|---:|---|---|---:|
| `0` | Init | Initial zero drift | `0.0000` |
| `1` | Shallow exit | $0.94 \times 0 + 0.06$ | `0.0600` |
| `2` | Shallow exit | $0.94 \times 0.0600 + 0.06$ | `0.1164` |
| `3` | Shallow exit | $0.94 \times 0.1164 + 0.06$ | `0.1694` |
| **`4`** | **Full refresh** | **$0.08 \times 0.1694$ (snaps near zero)** | **`0.0136`** |
| `5` | Shallow exit | $0.94 \times 0.0136 + 0.06$ | `0.0727` |
| `6` | Shallow exit | $0.94 \times 0.0727 + 0.06$ | `0.1284` |
| `7` | Shallow exit | $0.94 \times 0.1284 + 0.06$ | `0.1807` |
| **`8`** | **Full refresh** | **$0.08 \times 0.1807$ (resets again)** | **`0.0145`** |

Orthogonal to depth exit, **`AudioKV`** (`arXiv:2604.06694`) assigns distinct KV retention ratios across shallow layers (local acoustic window) and deep layers (long-range semantics):

$$
\frac{M_{\mathrm{AudioKV}}}{M_{\mathrm{full}}} = \frac{L_{\mathrm{sh}}\rho_{\mathrm{sh}} + (L_{\mathrm{lyr}} - L_{\mathrm{sh}})\rho_{\mathrm{dp}}}{L_{\mathrm{lyr}}} \tag{14-21b}
$$

> **Symbol quick-key**: $M_{\mathrm{AudioKV}}/M_{\mathrm{full}}$ is compressed-to-full KV ratio; $L_{\mathrm{lyr}}$ and $L_{\mathrm{sh}}$ are total and shallow-group layer counts; $\rho_{\mathrm{sh}}, \rho_{\mathrm{dp}} \in (0, 1]$ are shallow and deep retention ratios. In `E14-16` (32 layers, 8 KV heads, 16K context FP16 full cache `2048.0 MiB`, keeping `25%` on layers 1–12 and `60%` on layers 13–32), effective depth shrinks to `15` layers, compressing cache to **`960.0 MiB`** (**`53.12%`** saved).

![Figure 63: Time-axis dynamic token pruning (AudioTETRIS / Triage) vs. depth-axis periodic early exit (SPAR-K)](../figures_en/fig63_ch12_dynamic_token_pruning.png)

**Three Questions to Read Figure 63**: **(1) Why do curves diverge sharply at 75% pruning in panel `(a)`?** Starting from `76.5%`, uniform downsampling plunges to `48.2%` (`-28.3 pp`), whereas `Triage` (`73.9%`) and `AudioTETRIS` (`74.8%`) preserve salient acoustic frames. **(2) How do you read the sawtooth in panel `(b)`?** Over 120 frames (`9.6 s` at 12.5 Hz), naive exit climbs toward `0.999`, whereas `SPAR-K` resets every 4 frames, capping drift at `0.1815` while cutting layer executions by `37.5%`. **(3) Can all three axes compose?** Yes—time pruning trims $S$, depth exit trims $L_{\mathrm{lyr}}$, and `AudioKV` compresses shallow cache orthogonally.

> **Failure Boundary**: `Triage` is query-agnostic and can drop faint background cues asked about later (use `AudioScorer` or `A-PACK` when query-conditioned); `SPAR-K` layer reductions do not translate 1:1 into wall-clock speedup, and simulated drift never replaces human listening tests.

---

<a name="sec-14-5"></a>

## 14.5 On-Device & Edge Omni Deployment: Sliding RoPE Shift, 2026-12 Runtimes & Heterogeneous SoC Realities

Packing real-time omni-modal voice interaction into laptops, smartphones, automotive cockpits, and browser tabs trades 80 GiB HBM3 nodes for 4–16 GiB unified RAM and a few watts of thermal budget. This section derives edge sliding-window KV with RoPE suffix shifting and surveys edge runtimes and five SoC platforms as of `2026-12-25`.

<a name="sec-14-5-1"></a>

### 14.5.1 Core Group 8 (Part 2): `llama.cpp-omni` 3-Thread Pipeline & Sliding-Window KV + RoPE Suffix Shifting

Open-source edge anchor **`llama.cpp-omni`** (extending upstream `llama.cpp`'s `libmtmd`; C++ walkthrough in [`HB-04`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md)) splits a 9B omni stack into **five independent GGUF artifacts (VPM vision, APM audio, LLM backbone, TTS acoustic LM, Projector) plus standalone Token2Wav** (25 Hz sliding window with 25 main tokens + 3 lookahead frames = `120.0 ms` algorithmic lookahead), naturally implementing three-subsystem heterogeneous quantization.

The runtime overlaps `llm_thread`, `tts_thread`, and `t2w_thread` asynchronously with an atomic `break_event` signal for instant barge-in. Like an assembly line where the very first car takes `490 ms` across all three stations, once full the line rolls out a new car every `240 ms`—set by the slowest station. Serial latency, steady-state cadence, and throughput gain satisfy (`E14-18`):

$$
T_{\mathrm{serial}} = T_{\mathrm{LLM}} + T_{\mathrm{TTS}} + T_{\mathrm{T2W}}, \qquad T_{\mathrm{pipe}} = \max\!\bigl(T_{\mathrm{LLM}},\, T_{\mathrm{TTS}},\, T_{\mathrm{T2W}}\bigr), \qquad G_{\mathrm{pipe}} = \frac{T_{\mathrm{serial}}}{T_{\mathrm{pipe}}} \tag{14-22}
$$

> **Symbol quick-key**: $T_{\mathrm{LLM}}, T_{\mathrm{TTS}}, T_{\mathrm{T2W}}$ are per-stage latencies (`ms`), $T_{\mathrm{serial}}$ is serial sum, $T_{\mathrm{pipe}}$ is steady-state bottleneck cadence, and $G_{\mathrm{pipe}}$ is steady-state throughput gain (note $T_{\mathrm{pipe}}$ measures steady-state cadence, not first-utterance `TTFA`). Substituting `240 / 140 / 110 ms` yields $T_{\mathrm{serial}} = 490.0\ \mathrm{ms}$, $T_{\mathrm{pipe}} = 240.0\ \mathrm{ms}$, and $G_{\mathrm{pipe}} = \mathbf{2.042\times}$. Offloading VPM to the CoreML ANE (Apple Neural Engine) on Apple M4 Max keeps the 9B system `< 12 GiB` RAM with `< 650 ms` on-device response (`< 550 ms` on RTX 4090).

#### Hysteresis Sliding-Window KV Eviction & RoPE Suffix Left-Shift Invariance (8-Slot Table + Proof, `E14-17`)

Why not use a single `4000`-token ceiling and evict 1 token back to `3999` on every step? Doing so would trigger expensive whole-buffer copies and RoPE rotations on every single token. Borrowing **thermostat hysteresis (cooling on at `26°C`, off at `24°C`)**, edge runtimes use **dual-watermark hysteresis eviction**: permanently pin the first $N_{\mathrm{keep}}$ system/voice anchors, and whenever $n_{\mathrm{past}} > H_{\mathrm{hi}}$ (`4000`), evict whole oldest non-system units totaling $N_{\mathrm{disc}}$ tokens down below $H_{\mathrm{lo}}$ (`3500`), opening a `500`-token quiet band.

An **8-slot mapping table** shows why surviving keys must shift RoPE angles after eviction (pins at `[0, 1]`, evicting `[2, 3, 4]` so $N_{\mathrm{disc}}=3$, next query moves from $m=8$ to $m'=5$, tracking surviving key $n=6$):

| Phase | Physical Slots `[0..4]` Contents | Query Pos $m$ | Surviving Key $n$ | Rel. Dist $m - n$ | Physical Effect |
|---|---|---:|---:|---:|---|
| **1. Before eviction** | `[0,1,2,3,4,5,6,7]` (8 full) | `8` | `6` | **`+2`** (past) | Normal relative phase |
| **2. Evicted, unshifted** | `[0,1,5,6,7]` (angles stale) | `5` | `6` (old) | **`-1`** (future!) | Attention phase collapses |
| **3. Left-shifted `-3`** | `[0,1,5,6,7]` (all shifted) | `5` | `3` (new) | **`+2`** (restored) | Exact dot-product parity |

By the orthogonal rotation group identity $\mathbf{R}(\theta_1)^\top\mathbf{R}(\theta_2) = \mathbf{R}(\theta_2 - \theta_1)$ from [Chapter 0 §0.2.5](00_math-foundations.md#sec-0-2-5), applying inverse rotation $\mathbf{R}(-N_{\mathrm{disc}})$ to surviving keys (`llama_memory_seq_add(..., -N_disc)`) preserves exact attention dot products:

$$
\begin{aligned}
\bigl\langle \mathbf{R}(m - N_{\mathrm{disc}})\mathbf{q},\; \mathbf{R}(n - N_{\mathrm{disc}})\mathbf{k} \bigr\rangle
&= \mathbf{q}^\top \mathbf{R}(m - N_{\mathrm{disc}})^\top \mathbf{R}(n - N_{\mathrm{disc}})\,\mathbf{k} \\
&= \mathbf{q}^\top \mathbf{R}\bigl((n - N_{\mathrm{disc}}) - (m - N_{\mathrm{disc}})\bigr)\mathbf{k} \\
&= \mathbf{q}^\top \mathbf{R}(n - m)\,\mathbf{k} = \bigl\langle \mathbf{R}(m)\mathbf{q},\; \mathbf{R}(n)\mathbf{k} \bigr\rangle
\end{aligned} \tag{14-23}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit & Typical Range |
|---|---|---|---|
| $\mathbf{q},\; \mathbf{k}$ | Input | Current query vector and surviving historical key vector | $\mathbb{R}^{d_k}$ (`E14-17` uses $d_k = 64$) |
| $m,\; n$ | Position | Global pre-eviction positions of query and surviving key | Non-negative integers ($m=3850,\ n=3610$) |
| $N_{\mathrm{disc}}$ | Control | Total expired tokens evicted in the current sliding step | Positive integer (`E14-17` evicts `600` whole-unit) |
| $\mathbf{R}(\cdot)$ | Operator | Block-diagonal 2D orthogonal RoPE rotation matrix | $\mathbb{R}^{d_k \times d_k}$, $\mathbf{R}^\top\mathbf{R}=\mathbf{I}$ |

> **30-Second Milestone Table & Degenerate Limit (`E14-17`, 45-Unit Dual-Watermark Trace)**: With pinned prefix $N_{\mathrm{keep}}=256$ and watermarks `4000 / 3500`, streaming 45 one-second multimodal units (`100` tokens each) hits five milestones:

| Milestone | Post-Append $n_{\mathrm{past}}$ | Exceeds `4000`? | Whole-Unit Eviction | Post-Action $n_{\mathrm{past}}$ | Cumulative Discarded |
|---|---:|---|---|---:|---:|
| **Init anchors** (Unit 0) | `256` | No | Pin system & voice anchors | `256` | `0` |
| **Unit 37** | `3956` | No | Approaching ceiling, steady append | `3956` | `0` |
| **Unit 38 (Trigger #1)** | **`4056`** | **Yes** | Evict 6 units (`-600`) + RoPE shift | **`3456`** | `600` |
| **Unit 44 (Trigger #2)** | **`4056`** | **Yes** | Evict 6 units (`-600`) + RoPE shift | **`3456`** | `1200` |
| **Unit 45 (Final)** | `3556` | No | Steady inside hysteresis band | **`3556`** | **`1200`** |

At $m=3850, n=3610, N_{\mathrm{disc}}=600$, suffix shifting preserves dot-product error at **`4.09e-13`** (machine zero), whereas omitting the shift explodes phase-gap distortion to **`2.6508`**. **Degenerate Limit**: At $N_{\mathrm{disc}}=0$ the transform is identity; as $H_{\mathrm{lo}} \to H_{\mathrm{hi}}$, hysteresis disappears and every step triggers memory copies.

![Figure 127: llama.cpp-omni three-thread asynchronous pipeline Gantt chart and 4000/3500 dual-watermark sliding KV with RoPE coordinate shifting](../figures_en/fig127_concept_llamacpp_omni_sliding_kv.png)

**Three Questions to Read Figure 127**: **(1) How does panel `(a)` compress `490 ms` down to `240 ms`?** LLM (`240 ms`), TTS (`140 ms`), and Token2Wav (`110 ms`) overlap across queues so steady-state cadence equals the slowest stage (`2.042×` throughput). **(2) Why are all three pieces in panel `(b)` mandatory?** Anchors preserve persona, dual watermarks prevent copy thrashing, and RoPE shifting maintains continuous relative phase (schematic shows `64/500`; `E14-17` whole-unit arithmetic uses `256/600`). **(3) Why keep edge TTS/vocoder weights at high precision?** Mirroring Figure 126, tiny acoustic modules must stay in FP16 to protect waveform quality.

> **Failure Boundary**: RoPE suffix shifting only preserves relative geometry inside the surviving window; evicted facts (unless stored in pinned anchors or external memory) cannot be recovered, and multimodal M-RoPE / TMRoPE must shift temporal indices in lockstep.

<a name="sec-14-5-2"></a>

### 14.5.2 Late-2026 On-Device Runtime Stack & Ultra-Compact Audio Anchors

As of `2026-12-25`, edge speech and omni deployment spans four tiers—cross-vendor desktop GPUs, native mobile NPUs, browser WebGPU, and ultra-compact models (full 20+ model matrix in [`ecosystem.html`](../site_en/ecosystem.html) and [`HB-04`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md)):

- **Cross-Platform Speech Runtime Upgrades**: **`whisper.cpp v1.8.3`** (MIT) accelerates its cross-vendor **Vulkan backend (up to `12×` measured speedup)**, enabling fast offline transcription on AMD/Intel iGPUs without CUDA; **`sherpa-onnx v2.0.x`** (Apache-2.0) unifies offline streaming ASR (Zipformer/SenseVoice/Parakeet), TTS (Kokoro/Matcha), diarization, and Silero VAD across 12+ language bindings; **`ExecuTorch`** (BSD-3-Clause) exports Whisper, Gemma 3n, Voxtral, Parakeet, and compact TTS directly to XNNPACK, CoreML, Qualcomm QNN, and Vulkan; **`LiteRT-LM`** (`0.20.2` fixing Apple Silicon Metal subgraph buffer overflows) and browser-side **`LiteRT-LM.js`** (Apache-2.0, WebGPU) cover mobile and zero-server privacy web inference.
- **Native Smartphone Multimodal Anchors**: **Gemma 3n** (E2B/E4B) uses **PLE (Per-Layer Embedding offloading, streaming huge vocabulary tables from flash/host RAM on demand so they never crowd active accelerator RAM)** to hold active RAM within `1.5–3.0 GiB` (`E14-18` audits E4B at `2.726 GiB`); fully **Apache-2.0** **Gemma 4** (`arXiv:2607.02770`) requires verifying modality boundaries—only `E2B`, `E4B`, and `12B Unified` support native audio, whereas `26B-A4B / 31B` are vision-text only.
- **Ultra-Compact Edge Voice Anchors**: **`KittenTTS 2`** applies `1.6-bit` ternary quantization to shrink a 1.7B TTS model to **`~492 MB` decimal (`~469 MiB`)** total package (16 languages, 115 voices); **`Gradium Phonon`** (`2026-12-15`) scales `4.5M/6.8M/13M` acoustic models plus a `2.7M` codec to 15 languages in as little as **`11.5 MB` decimal (`~11.0 MiB`)** total download; complementary anchors include **Kokoro-82M** (Apache-2.0, runs in WebGPU), **Kyutai Pocket-TTS** (100M, dual-core M4 CPU `6×` real-time, `~200 ms` TTFA), **Moonshine Tiny** (27M, `~50 ms` TTFT), and **SenseVoice-Small** (234M).

> **Edge Four-Layer Commercial License Quick Check (Full `L01–L29` Audit in [Chapter 15 §15.5](15_evaluation-benchmarks-selection.md#sec-15-5), [`HB-06`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md), & [`2026-12.json`](../reports/snapshots/2026-12.json))**: `Higgs Audio v2/v3` (`L16`) weights carry NC/MAU limits; `KittenTTS 2` (Stellon Labs Community License, `< 1M USD` revenue) and `Supertonic-3` (Open RAIL-M) have open code with restricted weights (`L22`); `Kyutai Pocket-TTS` is gated `CC-BY-4.0` (commercially clean with attribution); `Liquid AI LFM2/3-Audio` (`L15`) and `Stable Audio Open Small` (`L17`) cap free commercial revenue at `10M USD` and `1M USD`. Zero-risk commercial baselines favor the `Gemma 4` audio subset, `Kokoro-82M`, `NeuTTS Air`, and `sherpa-onnx` paired with Apache-2.0/MIT weights.

<a name="sec-14-5-3"></a>

### 14.5.3 Five Representative Edge SoC Platforms & First-Line Guardrails

Edge deployment succeeds or fails on operator-to-microarchitecture fit. The table below summarizes five leading edge targets and their primary pitfalls (full operator matrix in [`ecosystem.html`](../site_en/ecosystem.html) and [`HB-04`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md)):

| Edge SoC Platform | 2026-12 Primary Runtimes | Audio / Omni Strengths | Real Bottleneck & First Guardrail |
|---|---|---|---|
| **Apple Silicon** (M/A-Series) | `llama.cpp-omni`, `mlx-audio`, CoreML, `whisper.cpp` | Zero-copy unified RAM; ultra-low-power ANE (Apple Neural Engine) always-on VAD / ViT offload | **ANE 4-bit fallback**: ANE favors FP16/INT8; INT4 silently falls back to Metal GPU |
| **Qualcomm Hexagon NPU** (Snapdragon) | **`QHexRT`**, **`VoiceAI-HexKL`**, QNN SDK (Qualcomm Neural Network API), ExecuTorch QNN | `QHexRT` keeps full stacks resident on NPU with zero CPU fallback; `VoiceAI-HexKL` tunes low-latency speech kernels | Classic QNN often lacks native STFT/Mel ops (split CPU front-end); enforce static tensor alignment |
| **MediaTek Dimensity APU** | **`MediaTek NeuroPilot`**, LiteRT, ExecuTorch | Completes flagship Android APU coverage with energy-efficient INT8 / W4A16 scheduling | Spectral pre-processing can fall back to CPU and trigger cross-domain copies; audit per-op placement and thermal throttling (heat-induced clock slowdowns) |
| **NVIDIA Jetson Orin / Thor** | **`NVIDIA TensorRT-Edge-LLM`**, JetPack, TRT-LLM | Shares cloud CUDA/TensorRT stack with dynamic shapes and on-GPU spectrograms | `7–60 W` TDP; Orin Nano `8 GiB` caps at `<= 4B`, while 9B omni needs AGX Orin `32/64 GiB` |
| **Cross-Vendor PC / Browser / Edge CPU** | **`whisper.cpp v1.8.3`** (Vulkan `12×`), **`sherpa-onnx v2.0.x`**, **`LiteRT-LM.js`** | CUDA-free iGPU speedups, 12+ embedded bindings, and zero-server WebGPU privacy | Browser tabs hit `1–2 GiB` quotas and cold downloads; pair IndexedDB caching with `AudioWorklet` (dedicated low-latency browser audio thread) |

![Figure 64: Edge and on-device omni RAM vs. latency landscape and llama.cpp-omni dual-watermark sliding KV sawtooth control](../figures_en/fig64_ch12_edge_llamacpp_ram_latency.png)

**Three Questions to Read Figure 64**: **(1) Which three device thresholds do the vertical dashed lines mark in panel `(a)`?** Inside the `4 GiB` phone line sit `T-Mimi` (`65.5 MiB / 4.4 ms`), `Pocket-TTS` (`0.25 GiB / 200 ms`), and `Gemma 3n / 4` (`2.2–3.1 GiB / 260–290 ms`; Ch. 15 lightweight E2B chunk protocol `49–55 ms`). To the right of `Orin Nano 8 GiB` and `16 GiB` desktop sits 9B full-duplex `llama.cpp-omni` (`9.8–10.6 GiB`, `520–620 ms`). **(2) What does panel `(b)`'s sawtooth demonstrate?** Without eviction (red dashed), context shoots past 10K into OOM; green solid cycles between `4000 → 3500` via RoPE left-shifting for unbounded sessions. **(3) Why do trigger times differ between speech-only and audio-video?** Panel `(b)` uses speech-only `~17 tok/s` (first eviction at `220 s`), whereas `E14-17` feeds `100 tok/s` multimodal units (first eviction at `38 s`) under the exact same mechanism.

Turnkey cloud FP8 and edge quantization recipes live in Layer-2 Capstone Handbook [**HB-07 Workshop 2 §3.4**](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md).

<a id="omni-mini-9a"></a>

> **Omni-Mini Zero-GPU Track Station 9a / 9 (Day 13 · Hop-Normalized Streaming RTF & 3-Subsystem Heterogeneous Quantization Budget)**
> Continuing from [Station 8b](13_audio-reinforcement-learning.md#omni-mini-8b), pair interactive [Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en) with pure-NumPy verification of hop-normalized RTF and three-subsystem quantization SQNR (package `ch13`).
>
> - **Reference verification**: `python3 -m codes.chapters.ch13.chapter13_experiments --exercise E14-04` and `--exercise E14-07`
> - **Zero-leakage fill-in**: Complete `todo_e13_04_hop_normalized_rtf` and `todo_e13_07_hetero_quant_sqnr` in `codes/chapters/ch13/student/stubs.py`, then run `--mode student --check-student`.
> - **Next station**: Proceed to capstone finale [Chapter 15 · Station 9b](15_evaluation-benchmarks-selection.md#omni-mini-9b) for evaluation red-line verification and four-layer license sign-off.

---

<a name="sec-14-6"></a>

## 14.6 Failure Boundaries, 8 Audition Clips & 18 Zero-GPU Exercises (E14-01–E14-18)

<a name="sec-14-6-1"></a>

### 14.6.1 Chapter-Wide Mechanism Failure-Boundary Summary

| Mechanism Module | Valid Operating Regime | Falsifiable One-Sentence Failure Boundary | Engineering Remedy |
|---|---|---|---|
| **Roofline BW Cap & Mean RTF** | Steady load with CUDA Graphs and VRAM headroom | Mean `RTF = 0.91 < 1` still triggers 3 late chunks on one spike; `TTFB` hides `204 ms` behind a 44 B WAV header | Monitor p95/p99 `TTFA`, `ICL`, and zero-stall `Goodput`; plan via $\min(C_{\max}^{\mathrm{BW}}, C_{\max}^{\mathrm{VRAM}})$ |
| **Serial Co-Location or Skewed SM Split** | Very low concurrency ($C = 1\text{–}2$) benchmarks | Serial co-location halves p99 under head-of-line blocking; `116/16 SM` starves the vocoder | Use `vLLM-Omni`/`SGLang-Omni v0.3.0` cross-GPU pools for 10B+, or `VoxServe` `100/32 SM` + urgent lane on 1 GPU |
| **Uniform Low-Bit & Text-Only Checks** | Text metrics probing only lexical subspaces | 6-bit LLM drops emotion `-3.71 pp`; encoder `W4A4` worsens fricatives `+16.78 dB`; full INT4 vocoder falls to `2.32 PESQ` | Enforce the 3-subsystem quantization recipe and probe emotion, lexical tone, and fricatives before launch |
| **Aggressive 1-Step & Naive Early Exit** | Straight-trajectory short steady utterances | Undistilled 2-step Euler flies off curved flows; unrefreshed early exit drives KV drift toward `1.0` | Target `2–4 NFE` MeanFlow/LSD in production; pair early exit with `SPAR-K` periodic full-depth refresh |
| **Unshifted Sliding KV & Blind NPU Export** | Single-turn short queries or pure-CPU runs | Evicting KV without $-N_{\mathrm{disc}}$ RoPE shift creates `2.65` phase distortion; blind INT4/STFT on ANE/QNN/APU falls back silently | Use `4000/3500` hysteresis + synced RoPE shift; audit per-op placement and split spectral front-ends cleanly |

<a name="sec-14-6-2"></a>

### 14.6.2 Complete Inventory of 8 Deterministic Zero-GPU Audition Clips (Shared-Gain Verified)

All 8 mono 16 kHz WAV clips (2.56 s each) are deterministically processed by [`generate_ch13_audio.py`](../codes/chapters/ch13/examples/generate_ch13_audio.py) from real human speech sources (Groups A/C: `en_female_clean.wav`; Group B: `zh_female_clean.wav`) with group-shared export gains and checksums locked in [`MANIFEST.json`](../codes/chapters/ch13/audio/MANIFEST.json). Lower volume before listening:

| Group & Section | Audition Clip Link (16 kHz / 2.56 s) | RMS / Peak (dBFS) | Key Metrics & Perceptual Cue |
|---|---|---|---|
| **Group A · §14.3.4** (gain `1.1357`) | [ch13_ref_fp32_speech.wav](../codes/chapters/ch13/audio/ch13_ref_fp32_speech.wav) | `-17.713` / `-1.748` | FP32 real English female baseline (`en_female_clean.wav`); crisp harmonics & sibilants |
| **Group A · §14.3.4** (gain `1.1357`) | [ch13_vocoder_mixed_int8_fp32tail.wav](../codes/chapters/ch13/audio/ch13_vocoder_mixed_int8_fp32tail.wav) | `-17.707` / `-1.711` | Inner INT8 + tail FP32; SI-SDR `34.72 dB`, spurs `-21.28 dB` |
| **Group A · §14.3.4** (gain `1.1357`) | [ch13_vocoder_full_int4_buzz.wav](../codes/chapters/ch13/audio/ch13_vocoder_full_int4_buzz.wav) | `-17.685` / `-1.412` | Full INT4 vocoder: SI-SDR `7.43 dB`, high-freq metallic buzz `+5.10 dB` |
| **Group B · §14.3.3** (gain `1.0008`) | [ch13_encoder_w4a8_fricative_clean.wav](../codes/chapters/ch13/audio/ch13_encoder_w4a8_fricative_clean.wav) | `-18.123` / `-1.495` | Encoder `W4A8` (`zh_female_clean.wav`, 8 dB SNR): SI-SDR `23.22 dB`, fricative err `-16.49 dB` |
| **Group B · §14.3.3** (gain `1.0008`) | [ch13_encoder_w4a4_fricative_degraded.wav](../codes/chapters/ch13/audio/ch13_encoder_w4a4_fricative_degraded.wav) | `-18.635` / `-1.412` | Encoder `W4A4`: SI-SDR `7.12 dB`, fricative err `-0.99 dB`, sibilants blur to hiss |
| **Group C · §14.4.1** (gain `1.1806`) | [ch13_ode_16step_reference.wav](../codes/chapters/ch13/audio/ch13_ode_16step_reference.wav) | `-16.442` / `-2.422` | 16-step midpoint ODE real-speech reference (`en_female_clean.wav`) |
| **Group C · §14.4.1** (gain `1.1806`) | [ch13_ode_2step_naive_euler_collapse.wav](../codes/chapters/ch13/audio/ch13_ode_2step_naive_euler_collapse.wav) | `-30.189` / `-10.823` | Naive 2-step Euler: SI-SDR `-19.68 dB` (latent L2 err `4.3203`), overshoot muffling |
| **Group C · §14.4.1** (gain `1.1806`) | [ch13_ode_2step_meanflow_clean.wav](../codes/chapters/ch13/audio/ch13_ode_2step_meanflow_clean.wav) | `-15.632` / `-1.412` | 2-step MeanFlow: SI-SDR `18.88 dB` (latent L2 err `0.0`), clean `8×` step cut |

<a name="sec-14-6-3"></a>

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

Using Eq. `(14-4)` in binary `MiB / GiB`, audit single-stream RAM for a 9B edge stack: 8B Thinker `Q4_K_M` (`0.56 B/param`, 36L, 8 KV heads, $d_k=128, S=8192$), FP16 Talker 0.35B (20L, 4 KV heads, $d_k=64, S=2048$), FP16 encoder 0.45B, FP16 vocoder 0.20B, FP16 KV, and `2560 MiB` runtime buffers; also count 10-minute tokens at 12.5 Hz half-duplex, 12.5 Hz full-duplex, and 50 Hz half-duplex.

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

- **Reference answer**: MeanFlow residual **`6.36e-11`**, Shortcut residual **`0.0`**, 1-step LSD error **`2.29e-16`**, 2-step MeanFlow **`5.55e-17`**. Streaming RTF: 16-step + CFG (32 NFE) **`1.280`** (non-real-time) → 2-step **`0.080`** (`16.0×`) → 1-step LSD **`0.040`** (**`32.0×`**).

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

Using Eq. `(14-21)` and `(14-21b)` (`chapter13_experiments.py`): (1) on a 32-layer model over 120 frames ($L_{\mathrm{exit}}=16,\ \delta_{\mathrm{sh}}=0.06,\ \lambda_{\mathrm{kv}}=0.94,\ \kappa_{\mathrm{ref}}=0.08$), compare naive continuous exit vs. periodic full refresh ($P=4$) on peak drift and compute savings; (2) for a 32L, 8-KV-head, $d_k=128, S=16384$ FP16 cache keeping `25%` on the first 12 layers and `60%` on the last 20 layers, find compressed MiB and percent saved.

- **Reference answer**: (1) Naive exit climbs toward `1.0` (120-frame peak **`0.9994`**), while `SPAR-K` steady-state peak stays **`0.1815`** (**`5.51×`** lower) with **`37.5%`** layer compute saved; (2) full `2048.0 MiB` shrinks to `15` effective layers = **`960.0 MiB`** (**`53.12%`** saved).

<a id="e14-17"></a>

#### E14-17 `[Zero-GPU Lab + Hand Calc]`: `llama.cpp-omni` Sliding-Window KV Hysteresis Eviction & RoPE Suffix Shift

With $N_{\mathrm{keep}}=256$ and watermarks `4000 / 3500`, stream 45 100-token multimodal units and hand-compute eviction count, cumulative discarded tokens, and final $n_{\mathrm{past}}$; then run `E14-17` (seed `1217`, 64D vectors, $m=3850, n=3610, N_{\mathrm{disc}}=600$) to verify Eq. `(14-23)` shift error vs. unshifted distortion.

- **Reference answer**: Evictions fire at units 38 and 44 (**`2`** evictions, 6 units / `600` tokens each, cumulative **`1200`** discarded, offset `1200`), ending at $n_{\mathrm{past}} = \mathbf{3556}$; shifted dot-product error **`4.09e-13`**, unshifted phase-gap distortion **`2.6508`**.

</details>

> **Next Chapter Navigation**: With streaming engines, heterogeneous quantization, and edge deployment in place, advance to **[Chapter 15: Datasets, Quantitative Leaderboards, Evaluation Red Lines & System Selection](15_evaluation-benchmarks-selection.md)** to enforce the four audio evaluation red lines and four-layer commercial license sign-off.

---

## Further Reading & Primary References

1. Williams, S., Waterman, A., & Patterson, D. (2009). *Roofline: An Insightful Visual Performance Model for Multicore Architectures*. Communications of the ACM, 52(4), 65–76.
2. Kwon, W., Li, Z., Zhuang, S., et al. (2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention* (vLLM). SOSP 2023, `arXiv:2309.06180`.
3. Zheng, L., Yin, L., Xie, Z., et al. (2024). *SGLang: Efficient Execution of Structured Language Model Programs* (RadixAttention). NeurIPS 2024, `arXiv:2312.07104`.
4. vLLM-Omni Team (2025–2026). *vLLM-Omni: A Framework for Efficient Multi-Modal & Any-to-Any Model Inference* (`github.com/vllm-project/vllm-omni`).
5. SGLang-Omni Team (2025–2026). *SGLang-Omni v0.3.0 & SGLang Diffusion: Disaggregated Serving for Speech & Omni Models* (`github.com/sgl-project/sglang-omni`).
6. Kamahori, K., Kadekodi, R., Ghai, G., et al. (2026). *VoxServe: Streaming-Centric Serving System for Speech Language Models*. `arXiv:2602.00269`.
7. Xu, J., Guo, Z., He, J., et al. (2025). *Qwen2.5-Omni Technical Report* (TMRoPE & Sliding-Window DiT). `arXiv:2503.20215`.
8. Qwen Team (2025–2026). *Qwen3-Omni Technical Report* (`arXiv:2509.17765`); *Qwen3-TTS Technical Report* (`arXiv:2601.15621`).
9. Défossez, A., Mazaré, L., Orsini, M., et al. (2024). *Moshi: A Speech-Text Foundation Model for Real-Time Dialogue* (Mimi & DepFormer). `arXiv:2410.00037`.
10. Ding, S., Meadowlark, P., He, Y., et al. (2022). *4-Bit Conformer with Native Quantization Aware Training for Speech Recognition*. Interspeech 2022, `arXiv:2203.15952`.
11. Söhler, A., Irigoyen, J., & Kirkedal, A. S. (2025). *Quantizing Whisper-small: How design choices affect ASR performance*. `arXiv:2511.08093`.
12. Geng, M., et al. (2026). *Text Scores Do Not Establish Performance on Lexically Non-Diagnostic Speech Tasks: A Qwen2-Audio Quantization Case Study*. `arXiv:2609.26823`.
13. Wu, H., Do, B. V., Suda, N., et al. (Meta, 2026). *T-Mimi: A Transformer-based Mimi Decoder for Real-Time On-Phone TTS*. ICASSP 2026, `arXiv:2601.20094`.
14. Kawamura, M., et al. (LY Corp., 2025). *BitTTS: Highly Compact Text-to-Speech Using 1.58-Bit Quantization and Weight Indexing*. Interspeech 2025, `arXiv:2506.03515`.
15. Lee, S.-g., Ping, W., Ginsburg, B., Catanzaro, B., & Yoon, S. (2023). *BigVGAN: A Universal Neural Vocoder with Large-Scale Training* (Snake Activation). ICLR 2023, `arXiv:2206.04658`.
16. Ashkboos, S., et al. (2024). *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs* (NeurIPS 2024, `arXiv:2404.00456`); Liu, Z., et al. (2025). *SpinQuant* (ICLR 2025, `arXiv:2405.16406`); Liu, Z., et al. (2024). *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache* (ICML 2024, `arXiv:2402.02750`).
17. Ye, Z., et al. (2023). *CoMoSpeech* (`arXiv:2305.06908`); Guo, Y., et al. (2023). *VoiceFlow* (`arXiv:2309.05027`); Ye, Z., et al. (2024). *FlashSpeech* (`arXiv:2404.14700`).
18. Frans, K., Hafner, D., Levine, S., & Abbeel, P. (2024). *One Step Diffusion via Shortcut Models*. ICLR 2025, `arXiv:2410.12557`.
19. Geng, Z., Deng, M., Bai, X., Kolter, J. Z., & He, K. (2025). *Mean Flows for One-Step Generative Modeling* (MeanFlow). `arXiv:2505.13447`.
20. Boffi, N. M., Albergo, M. S., & Vanden-Eijnden, E. (2025). *How to build a consistency model: Learning flow maps via self-distillation* (LSD). NeurIPS 2025, `arXiv:2505.18825`.
21. Rouard, S., Zeghidour, N., & Défossez, A. (Kyutai, 2025). *Continuous Audio Language Models (CALM) & Pocket-TTS*. ICLR 2026, `arXiv:2509.06926`.
22. Zhu, H., et al. (Xiaomi / k2-fsa, 2025). *ZipVoice: Fast and High-Quality Zero-Shot Text-to-Speech with Flow Matching*. `arXiv:2506.13053`.
23. Wang, W., et al. (2025). *IntMeanFlow* (`arXiv:2510.07979`); Lian, S., et al. (2026). *dots.tts* (`arXiv:2606.07080`); Dai, Z., et al. (2026). *One-Step Token-to-Waveform Generation with MeanFlow in Latent Space* (`arXiv:2606.18072`).
24. Park, K., Li, Y., Qiu, L., et al. (2026). *Audio Token Attention Is Predictable Before the Language Model Runs* (Triage). `arXiv:2609.38878`.
25. Sajid, S., Vettoruzzo, A., & Vanschoren, J. (2026). *AudioTETRIS* (`arXiv:2610.13600`); Farag, M. & Yang, B. (2026). *AudioScorer* (`arXiv:2610.26258`); Lee, K., et al. (2026). *A-PACK* (`arXiv:2608.08794`).
26. Huang, H.-Y., Chiang, C.-H., & Lee, H.-y. (2026). *SPAR-K: Scheduled Periodic Alternating Early Exit for Spoken Language Models* (`arXiv:2603.09215`); Wang, Y., et al. (2026). *AudioKV* (`arXiv:2604.06694`).
27. Yanuka, M., et al. (Apple & Tel Aviv Univ., 2025/2026). *Principled Coarse-Grained Acceptance for Speculative Decoding in Speech* (ICASSP 2026, `arXiv:2511.13732`); Bian, Y., et al. (2026). *Speculative Listening* (`arXiv:2611.06982`); Zhang, S., et al. (2026). *EAGLE-ASR* (`arXiv:2610.13506`).
28. Google DeepMind (2025–2026). *Gemma 3n*, *Gemma 4 Technical Report* (`arXiv:2607.02770`, Apache-2.0) & *LiteRT-LM / LiteRT-LM.js*.
29. OpenBMB Team (2026). *MiniCPM-o 4.5 & llama.cpp-omni On-Device Full-Duplex Runtime* (`github.com/OpenBMB/MiniCPM-o`).
30. Yin, T., et al. (2024). *DMD2* (`arXiv:2405.14867`); Li, Y. A., et al. (2024/2025). *DMOSpeech* (`arXiv:2410.11097`) & *DMOSpeech 2* (`arXiv:2507.14988`).
31. 2026-12 edge inference & ultra-compact model references (as of `2026-12-25`): NVIDIA *TensorRT-Edge-LLM*; MediaTek *NeuroPilot*; Qualcomm *QHexRT / VoiceAI-HexKL*; `ggml-org/whisper.cpp` v1.8.3; `k2-fsa/sherpa-onnx` v2.0.x; PyTorch *ExecuTorch* Audio; Stellon Labs *KittenTTS 2*; Gradium *Phonon* (15 languages, `11.5 MB` total on-device package).
