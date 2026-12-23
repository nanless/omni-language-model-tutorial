# Chapter 14: Streaming Serving, Distillation, Quantization & Edge

🌐 [简体中文](../chapters/14_streaming-serving-edge.md) ｜ **English**

An H100 GPU rated at nearly a thousand TFLOPS often uses less than one percent of its matrix compute units during a single-stream real-time conversation with a 7B omni speech model. Yet once concurrency rises, memory bandwidth and vocoder queuing jitter quickly push Time-to-First-Audio past the 200 ms human interaction threshold.

Moving that same model onto a laptop or smartphone exposes the opposite trap. Blanket 4-bit quantization trims memory usage, yet synthesized speech immediately develops harsh metallic buzzing, and paralinguistic emotion recognition quietly collapses even when text metrics look completely unchanged.

Chapters 1–13 (fourteen chapters including Chapter 0's bedrock) covered representations, backbones, core tasks, full-duplex dialogue and Voice Agent systems, audio data pretraining, and preference SFT plus audio RL. This chapter closes Part IV with systems deployment: **streaming inference engines, few-step distillation, heterogeneous quantization, and on-device deployment**.

We address five foundational engineering questions that govern online throughput, latency, and edge usability. First, why does streaming audio decoding hit the HBM bandwidth wall rather than the compute wall, and how do disaggregated engines and intra-GPU SM spatial partitioning tame tail latency?

Second, why do omni models obey a three-subsystem heterogeneous quantization law? Finally, how do few-step flow distillation, dynamic pruning, and edge runtimes with sliding KV windows and RoPE suffix shifting sustain real-time dialogue within 12 GiB of RAM?

> **Prerequisites & Dual-Track Reading Guide**: This chapter spans **Gate 1B + 2b + 3**. Readers should know Chapter 0's PCM quantization SQNR, KV-cache byte arithmetic, and 1D RoPE, plus OT-CFM straight-flow basics from [Chapter 5 §5.2](05_tts-speech-generation.md#sec-5-2) and Chapters 3–4's neural codecs and Thinker–Talker dual-system architectures. Under our dual-track layout, the **core track** covers §14.1–§14.3 and §14.5–§14.6; on a first pass you may skip the `[★★ Advanced]` sections (§14.4 on few-step flow-matching distillation and long-audio dynamic compute, plus second-order Hessian sensitivity at the end of §14.3.1). The three pure-NumPy, zero-GPU kernels reside in [`kv_cache_vram.py`](../codes/chapters/ch13/core/kv_cache_vram.py), [`hetero_quantization.py`](../codes/chapters/ch13/core/hetero_quantization.py), and [`consistency_pruning_toy.py`](../codes/chapters/ch13/core/consistency_pruning_toy.py), with all 18 exercises in [`chapter13_experiments.py`](../codes/chapters/ch13/chapter13_experiments.py).
>
> **🧪 Interactive Companion Lab (Recommended While Reading)**: This chapter pairs directly with the zero-install offline browser lab [**Lab 6: Heterogeneous Quantization Vocoder Audition & VRAM Concurrency Calculator**](../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en). Select a model and subsystem precisions in tab 6A. Read VRAM use and estimated concurrency as outputs. Lower the volume before trying the INT4 vocoder.

> **Beginner Four-Yardstick Quick-Scan Card (Establish These Four Rulers First; Full Specs in Chapter 15)**
>
> - **① Speed Yardstick (`RTF` & `TTFA`)**: Streaming Real-Time Factor $\mathrm{RTF} = T_{\mathrm{comp}} / D_{\mathrm{hop}}\ (\downarrow)$ normalizes by **new frame-hop duration** $D_{\mathrm{hop}}$ (inverse $\mathrm{RTFx} = 1/\mathrm{RTF}\ (\uparrow)$). Time-to-First-Audio $\mathrm{TTFA}\ (\downarrow)$ counts until the first playable PCM sample arrives—not a premature 44-byte WAV header flush ($\mathrm{TTFB}$).
> - **② Stability Yardstick (`ICL`, `Jitter`, & `Goodput`)**: Mean $\mathrm{RTF} < 1$ does not guarantee stutter-free playback. Track inter-chunk latency $\mathrm{ICL}_i\ (\downarrow)$, jitter $\mathrm{Jitter}\ (\downarrow)$, and sustainable zero-stall request rate under a $\mathrm{TTFA}$ cap, $\mathrm{Goodput}_{\mathrm{SLO}}\ (\uparrow)$.
> - **③ Memory Yardstick (`N7` Unit Convention)**: VRAM, RAM, and KV cache strictly use binary `MiB` ($2^{20}\ \mathrm{B}$) and `GiB` ($2^{30}\ \mathrm{B}$); audio bitrates and network throughput use decimal `bps/kbps` and `MB/s`.
> - **④ Listening Yardstick (Evaluation Red Line #4)**: Before shipping quantized or few-step distilled models, never rely on WER or chrF alone—always verify paralinguistic emotion, high-frequency fricative fidelity, and scale-invariant signal-to-distortion ratio $\mathrm{SI\text{-}SDR}\ (\uparrow)$.

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures | Experiments / Exercises |
|---|---|---|---|
| Prefill/Decode Roofline, Dual-Stream KV & Underrun Bounds ([§14.1](#sec-14-1)) | Eq. (14-1)–Eq. (14-6) | Fig. 59 | [`E14-01`](#e14-01)–[`E14-04`](#e14-04) |
| Disaggregated Omni Serving & GPU SM Spatial Partitioning ([§14.2](#sec-14-2)) | Eq. (14-7)–Eq. (14-8) | Fig. 125, Fig. 60 | [`E14-05`](#e14-05), [`E14-06`](#e14-06) |
| 3-Subsystem Heterogeneous Quantization & Lexical Blindspot ([§14.3](#sec-14-3)) | Eq. (14-9)–Eq. (14-13) | Fig. 126, Fig. 61 | [`E14-07`](#e14-07)–[`E14-11`](#e14-11) |
| Few-Step MeanFlow Distillation & Edge Sliding-KV RoPE Shift ([§14.4–§14.5](#sec-14-4)) | Eq. (14-14)–Eq. (14-23) | Fig. 62, Fig. 63, Fig. 127, Fig. 64 | [`E14-12`](#e14-12)–[`E14-18`](#e14-18) |

---

<a name="sec-14-1"></a>

## 14.1 Hardware Physics of Streaming Inference: Prefill/Decode Roofline, Dual-Stream KV Cache, and Disaggregated Memory Accounting

Unlike text-only LLMs that run a single prefill followed by one token-by-token autoregressive loop, an omni speech model forms a **multi-rate stateful streaming compute graph**. Continuous audio enters a causal encoder at 16–24 kHz, merges with video and text tokens at 12.5–50 Hz inside a Thinker backbone, and then flows through a Talker acoustic backbone and causal or flow-matching vocoder to synthesize 24 kHz waveforms chunk by chunk.

Sound capacity planning for this pipeline starts with the hard physical boundaries of the hardware Roofline model and the GPU memory ledger.

<a name="sec-14-1-1"></a>

### 14.1.1 Physical and Information-Theoretic Intuition: Why Streaming Audio Decoding Hits the HBM Bandwidth Wall

Picture a modern datacenter GPU as a vast kitchen staffed by a hundred elite chefs. The matrix compute units (Tensor Cores) represent how fast the chefs chop and sear, while High-Bandwidth Memory (HBM3) is the single corridor hauling ingredients from cold storage to the stoves. An omni conversation passes through two sharply different regimes.

During **Prefill**, the system bundles several seconds of finished user speech, video frames, and a long system prompt, processing thousands of tokens in one pass. Ingredients travel down the corridor once to prepare thousands of dishes, keeping every chef busy; compute throughput is the bottleneck.

During **Streaming Decode**, the model must emit the next text or acoustic token every 40–80 ms to match speaker playback. For every single token generated, the GPU must stream billions of weights down the HBM corridor just to multiply them by one lonely vector.

The chefs spend almost the entire time idle waiting for ingredients. Swapping in a GPU with double the TFLOPS—without wider memory bandwidth—barely changes single-stream audio generation speed.

<a name="sec-14-1-2"></a>

### 14.1.2 Roofline Arithmetic Intensity and the H100 Concurrency Ceiling

Starting from memory-bandwidth intuition and two minimal hand-worked examples, we derive linear-layer arithmetic intensity during Prefill and Decode, then establish the real-time streaming concurrency ceiling on a single H100 GPU.

**Arithmetic Intensity** $I$ measures floating-point operations performed per byte of memory traffic, in units of $\mathrm{FLOP/B}$. Consider public specifications for an NVIDIA H100 SXM GPU: dense FP16/BF16 peak compute $P_{\max} = 989\ \mathrm{TFLOPS}$ and peak HBM3 bandwidth $B_{\mathrm{HBM}} = 3.35\ \mathrm{TB/s}$. Their ratio defines the hardware **Ridge Point** $I^*$:

$$I_{\mathrm{FP16}}^* = \frac{989 \times 10^{12}\ \mathrm{FLOP/s}}{3.35 \times 10^{12}\ \mathrm{B/s}} \approx \mathbf{295.22\ \mathrm{FLOP/B}}$$

Switching to FP8 matrix multiplication doubles peak compute to $1979\ \mathrm{TFLOPS}$ while HBM bandwidth stays at $3.35\ \mathrm{TB/s}$, pushing the ridge point higher to $I_{\mathrm{FP8}}^* \approx \mathbf{590.75\ \mathrm{FLOP/B}}$. Each byte fetched from HBM must fuel at least ~295 FP16 operations to avoid starving the Tensor Cores.

**Warm up mentally on a tiny $4 \times 4$ FP16 linear layer**: The $4 \times 4 = 16$ weights occupy $32\ \mathrm{B}$. Each forward pass performs $2M \times 4 \times 4 = 32M\ \mathrm{FLOP}$ of multiply-adds while moving $2M \times (4 + 4) = 16M\ \mathrm{B}$ of input/output activations.

For single-stream decode ($M = 1$), the GPU runs $32\ \mathrm{FLOP}$ yet transfers $32 + 16 = 48\ \mathrm{B}$, giving $I = 32/48 = \mathbf{0.67\ \mathrm{FLOP/B}}$. Batching $M = 32$ streams reads the weights only once, lifting compute to $1024\ \mathrm{FLOP}$ over $544\ \mathrm{B}$ ($I \approx \mathbf{1.88\ \mathrm{FLOP/B}}$).

Now scale up to a real Transformer linear layer $\mathbf{Y} = \mathbf{X}\mathbf{W}^\top$ with $d_{\mathrm{in}} = d_{\mathrm{out}} = 4096$ in FP16 ($b_w = b_a = 2\ \mathrm{B}$ per element):

1. **Single-stream decode ($M = B \cdot S_{\mathrm{step}} = 1$)**: Multiply-add FLOPs total $2 \times 1 \times 4096^2 = 33{,}554{,}432\ \mathrm{FLOP}$. Memory traffic reads $2 \times 4096^2 = 33{,}554{,}432\ \mathrm{B}$ of weights plus $2 \times 1 \times 8192 = 16{,}384\ \mathrm{B}$ of input/output activations. Dividing gives $I = 2048 / 2049 \approx \mathbf{0.9995\ \mathrm{FLOP/B}}$, achieving just $0.9995 / 295.22 \approx \mathbf{0.339\%}$ compute utilization.
2. **Batched concurrent decode ($B = 32,\ S_{\mathrm{step}} = 1 \Rightarrow M = 32$)**: Weights are fetched once and amortized across 32 sessions. Dividing numerator and denominator by $2 \times 4096^2$ makes the fraction transparent:
   $$I(32) = \frac{2 \times 32 \times 4096^2}{2 \times 4096^2 + 2 \times 32 \times 8192} = \frac{32}{1 + 64/4096} = \frac{32}{1.015625} \approx \mathbf{31.508\ \mathrm{FLOP/B}}$$
   Arithmetic intensity jumps nearly $31.5\times$ over single-stream decode, yet remains far below $295.22\ \mathrm{FLOP/B}$ inside the memory-bound regime ($10.67\%$ Tensor Core utilization).
3. **Long-audio prefill ($B = 1,\ S_{\mathrm{step}} = 2048 \Rightarrow M = 2048$)**: Compute reaches $2 \times 2048 \times 4096^2$ FLOPs against $2 \times 4096^2 + 2 \times 2048 \times 8192 = 4 \times 4096^2$ bytes moved. Arithmetic intensity jumps to $\mathbf{1024.0\ \mathrm{FLOP/B}} > 295.22\ \mathrm{FLOP/B}$, hitting **100%** compute-bound operation.


Given peak hardware compute $P_{\max}$ ($\mathrm{FLOP/s}$) and effective memory bandwidth $B_{\mathrm{HBM}}$ ($\mathrm{B/s}$), the classic Roofline model bounds attainable performance at arithmetic intensity $I$:

$$I^* = \frac{P_{\max}}{B_{\mathrm{HBM}}}, \qquad P_{\mathrm{att}}(I) = \min\!\left(P_{\max},\; I \cdot B_{\mathrm{HBM}}\right) \tag{14-1}$$

Let batch size be $B$, per-step token count be $S_{\mathrm{step}}$, and total step rows be $M = B \cdot S_{\mathrm{step}}$. For a linear projection $\mathbf{Y} = \mathbf{X}\mathbf{W}^\top$, the input matrix is $M \times d_{\mathrm{in}}$ and the weight matrix is $d_{\mathrm{out}} \times d_{\mathrm{in}}$.

One matrix multiplication executes $M d_{\mathrm{in}} d_{\mathrm{out}}$ multiplications and an equal number of additions, giving $F = 2 M d_{\mathrm{in}} d_{\mathrm{out}}$ FLOPs. Total memory traffic sums weight reads with input and output activation reads/writes, yielding the exact arithmetic intensity:

$$I(M, d_{\mathrm{in}}, d_{\mathrm{out}}) = \frac{2 M d_{\mathrm{in}} d_{\mathrm{out}}}{b_w d_{\mathrm{in}} d_{\mathrm{out}} + b_a M (d_{\mathrm{in}} + d_{\mathrm{out}})} = \frac{2}{\dfrac{b_w}{M} + b_a\!\left(\dfrac{1}{d_{\mathrm{out}}} + \dfrac{1}{d_{\mathrm{in}}}\right)} \tag{14-2}$$

**Degenerate Limit Checks**: First, when $M \ll \min(d_{\mathrm{in}}, d_{\mathrm{out}})$ (the small-batch streaming decode regime), the first denominator term dominates and $I \approx 2M / b_w$. Compressing weights from FP16 to FP8 or INT4 immediately doubles or quadruples arithmetic intensity, roughly halving or quartering single-step decode latency.

Second, as $M \to \infty$ (long-sequence prefill or huge batches), $b_w / M \to 0$, and arithmetic intensity converges to an asymptotic ceiling governed solely by hidden width: $I_\infty = \frac{2 d_{\mathrm{in}} d_{\mathrm{out}}}{b_a(d_{\mathrm{in}} + d_{\mathrm{out}})}$ (which simplifies to $d / b_a$ for square layers).

Setting Eq. `(14-2)` equal to $I^*$ for a square $d \times d$ layer yields the crossover batch $M^* = \frac{b_w I^*}{2(1 - b_a I^*/d)}$. On H100 FP16 ($d=4096, b_w=b_a=2$), this gives $M^* = I^*/(1 - 2I^*/d) \approx \mathbf{345}$ (small-batch estimate $b_w I^*/2 \approx 295$). Moving to full FP8 ($b_w = b_a = 1$) halves both $b_w$ and $b_a$ while doubling $I^*$, keeping exact $M^*$ nearly constant around **`345`** (small-batch estimate ~`295`) while halving memory-bound step latency.

Now extend this bandwidth model to multi-stream real-time voice serving. Let active parameters per step be $P_{\mathrm{act}}$ at byte width $b_w$, so active weight bytes are $W_{\mathrm{bytes}} = P_{\mathrm{act}} b_w$. Each stream holds context length $S$, with $K_{\mathrm{tok}}$ bytes of full-layer KV cache per token.

Under $C$ concurrent synchronized streams, each audio frame (frame rate $f_r$, hop duration $D_{\mathrm{hop}} = 1/f_r$) reads weights once plus $C \cdot S \cdot K_{\mathrm{tok}}$ bytes of KV cache. With effective bandwidth efficiency $\eta_{\mathrm{bw}} \in (0, 1]$ (typically $0.70\text{–}0.80$ in practice), per-step time and real-time concurrency satisfy:

$$t_{\mathrm{step}}(C) = \frac{W_{\mathrm{bytes}} + C \cdot S \cdot K_{\mathrm{tok}}}{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}} \le \frac{1}{f_r} \quad\Longrightarrow\quad C_{\max} = \left\lfloor \frac{\dfrac{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}}{f_r} - W_{\mathrm{bytes}}}{S \cdot K_{\mathrm{tok}}} \right\rfloor \tag{14-3}$$

The numerator of Eq. `(14-3)` reveals **three decisive levers** for online voice serving: lowering codec frame rate $f_r$ (dropping from $50\ \mathrm{Hz}$ to $12.5\ \mathrm{Hz}$ quadruples the per-frame transfer budget), shrinking active weights $W_{\mathrm{bytes}}$ (via MoE sparsity or FP8 quantization), and cutting $K_{\mathrm{tok}}$ via GQA and FP8 KV caching.

**Degenerate Limit Check**: Whenever active weights alone reach or exceed the per-frame transfer budget ($W_{\mathrm{bytes}} \ge \eta_{\mathrm{bw}} B_{\mathrm{HBM}}/f_r$), Eq. `(14-3)` is clamped to $C_{\max} = 0$. For instance, a 70B FP16 model ($140\ \mathrm{GB}$) at $50\ \mathrm{Hz}$ exceeds H100's $50.25\ \mathrm{GB}$ 20-ms budget and stalls even at $C=1$.

**Dual-Ledger Audit: Bandwidth Cap vs. VRAM Capacity (`E14-02`)**. Consider a 32-layer, 8-KV-head ($d_k = 128$) backbone where per-token KV occupies $128\ \mathrm{KiB}$ in FP16 and $64\ \mathrm{KiB}$ in FP8. On one 80 GiB H100 ($\eta_{\mathrm{bw}} = 0.75$, effective bandwidth $2512.5\ \mathrm{GB/s}$), we audit a 10-minute session ($7{,}500$ audio tokens at $12.5\ \mathrm{Hz}$, $S = 8{,}192$ with prompts):

| Deployment Setup (10-min Call, 1×H100 80 GiB) | Active Weights $W_{\mathrm{bytes}}$ | Frame BW Budget $\eta_{\mathrm{bw}} B_{\mathrm{HBM}}/f_r$ | Per-Stream KV | BW Ceiling $C_{\max}^{\mathrm{BW}}$ | Est. 80 GiB Cap $C_{\max}^{\mathrm{VRAM}}$ | Active Bottleneck $\min(\mathrm{BW},\mathrm{VRAM})$ |
|---|---|---|---|---:|---:|---|
| **7.6B Dense FP16 · 12.5 Hz** (8K) | $14.2\ \mathrm{GiB}$ ($15.2\ \mathrm{GB}$) | $201.0\ \mathrm{GB}$ ($187.2\ \mathrm{GiB}$) | $1.00\ \mathrm{GiB}$ | **173 streams** | **~61 streams** | Hits **VRAM capacity** first |
| **3.3B Active MoE FP8 · 12.5 Hz** (8K) | $3.07\ \mathrm{GiB}$ ($3.3\ \mathrm{GB}$) active | $201.0\ \mathrm{GB}$ ($187.2\ \mathrm{GiB}$) | $0.50\ \mathrm{GiB}$ | **368 streams** | **~96 streams** | Hits **VRAM capacity** first |
| **7.6B Dense FP16 · 50 Hz Dual** (60K) | $14.2\ \mathrm{GiB}$ ($15.2\ \mathrm{GB}$) | $50.25\ \mathrm{GB}$ ($46.8\ \mathrm{GiB}$) | $7.32\ \mathrm{GiB}$ | **4 streams** | **~8 streams** | Hits **HBM bandwidth** first |

This dual ledger clears up a classic beginner trap around "368 concurrent streams." Eq. `(14-3)`'s `173` and `368` figures are pure bandwidth ceilings (single-stream step latencies `6.477 ms` and `1.527 ms`), governed by active weights $P_{\mathrm{act}} b_w$. VRAM capacity instead depends on total resident weights $P_{\mathrm{tot}} b_w$: in Row 2, all 30B FP8 MoE experts occupy $\approx 27.9\ \mathrm{GiB}$ in VRAM even though each step streams only $3.07\ \mathrm{GiB}$, capping capacity at $C_{\max}^{\mathrm{VRAM}} = \lfloor(80 - 27.9 - 4)/0.50\rfloor = \mathbf{96}$ streams.

Conversely, reverting to $50\ \mathrm{Hz}$ dual-track full-duplex audio slashes the bandwidth ceiling off a cliff to just **4 streams**. That sharp drop explains why Chapter 3's $12.5\ \mathrm{Hz}$ and $6.25\ \mathrm{Hz}$ low-frame-rate codecs are a commercial lifeline for omni deployment.


![Figure 59: Prefill vs. Decode Roofline Arithmetic Intensity and HBM Bandwidth Concurrency Ceiling for Omni Streaming Inference](../figures_en/fig59_ch12_prefill_decode_roofline.png)

Read **Figure 59** in three steps—single-layer bottleneck on the left, concurrency ceiling on the right, then cross-check VRAM capacity:

1. **Panel `(a)` H100 SXM5 Roofline**: Divided at the FP16 knee $I^* = 295$, the left warm-shaded slope is the HBM memory-bound wall and the right green plateau is the compute-bound ceiling (`989 TFLOP/s` FP16 solid, `1979 TFLOP/s` FP8 dashed). Both $B=1$ FP16 decode (red) and $B=1$ FP8 decode (brown) sit deep inside the memory wall; `Continuous Batching B = 32` (purple) lifts throughput nearly thirtyfold yet still stops left of $I^*=295$; only `Long-Audio Prefill` (blue) enters compute saturation.
2. **Panel `(b)` Bandwidth concurrency curves**: As single-session duration grows from 1 to 15 minutes, per-stream KV expands linearly and max concurrency falls. At 10 minutes, `MoE 3.3B Active + 12.5 Hz FP8` (green solid) reaches **368 streams**, `Dense 7.6B + 12.5 Hz FP16` (blue dashed) reaches **173 streams**, and `Dense 7.6B + 50 Hz dual FP16` (red solid) plunges to **4 streams** (stepping down in integer floors).
3. **Production sizing takeaway**: Never treat panel `(b)`'s `368` bandwidth ceiling as the usable capacity of one 80 GiB H100—always size clusters to $\min(C_{\max}^{\mathrm{BW}},\, C_{\max}^{\mathrm{VRAM}})$ as in the dual ledger above.

> **Failure Boundary**: Eq. `(14-3)` assumes negligible kernel-launch and host-scheduling overhead and yields only the *bandwidth* ceiling. Without CUDA Graphs, small-batch Python launch latency clips throughput early; moreover, high-concurrency long-context workloads often hit VRAM capacity $M_{\mathrm{VRAM}}$ before bandwidth. Production sizing must evaluate $\min(C_{\max}^{\mathrm{BW}},\, C_{\max}^{\mathrm{VRAM}})$.

<a name="sec-14-1-3"></a>

### 14.1.3 Dual-Stream Thinker–Talker GQA KV Cache and Audio Context Memory Ledger

Production omni systems (such as Qwen2.5-Omni `arXiv:2503.20215`, Qwen3-Omni, and MiniCPM-o 4.5 from Chapter 6) do not maintain a single KV cache. Instead, they concurrently hold four heterogeneous stateful buffers: causal audio encoder ring/window caches, the global Thinker multimodal KV cache, the Talker acoustic autoregressive KV cache, and the streaming vocoder's latent sliding workspace.

| Cache / State Component | Stored Content | Scaling with Call Duration | Key Production Serving Implication |
|---|---|---|---|
| **Audio Encoder State** | Causal Conv1D tail buffer $(K-1)d$ + chunked window KV (e.g., AuT / Mimi) | $O(1)$ constant or bounded sliding window | Must persist per WebSocket / WebRTC session across turns |
| **Thinker KV Cache** | Interleaved text + audio + video multi-layer multi-head K/V tensors | $O(B \cdot S_{\mathrm{think}})$ linear growth | Largest memory consumer; long calls require GQA, PagedAttention, and sliding eviction |
| **Talker KV Cache** | Acoustic codebook autoregressive backbone (12.5–50 Hz) K/V tensors | $O(B \cdot S_{\mathrm{talk}})$ linear growth | Narrower hidden width but stepped every 20–80 ms; heavily dependent on CUDA Graphs |
| **Depth / MTP State** | Intra-frame $Q$-layer residual codebook micro-step state (DepFormer / MTP) | $O(Q)$ reset every frame | Tiny memory footprint, yet sits on the innermost per-frame latency critical path |

How can an architecture break this linear $O(B \cdot S_{\mathrm{think}})$ KV memory wall during 30–60 minute conversations? Closing the loop with [Eq. (6-30) and Figure 152 in Chapter 6 §6.4.3](06_multistream-omni-architectures.md#sec-6-4-3), a 32-layer, 8-KV-head ($d_k=128$) FP16 backbone uses $128\ \mathrm{KiB/tok}$, so 60 minutes of 12.5 Hz speech ($45{,}000$ tokens) requires $128\ \mathrm{KiB} \times 45{,}000 = \mathbf{5.493\ \mathrm{GiB}}$ under full GQA.

A **3:1 hybrid attention backbone** retains 8 GQA layers ($5.493 / 4 = \mathbf{1.373\ \mathrm{GiB}}$) plus 24 fixed $O(d_k d_v)$ Gated DeltaNet state matrices ($\approx 0.01\text{–}0.02\ \mathrm{GiB}$), totaling $\approx \mathbf{1.38\ \mathrm{GiB}}$ (**-75%**) and quadrupling single-GPU $C_{\max}^{\mathrm{VRAM}}$. **Failure boundary**: verbatim long-range recall still relies on the 1/4 GQA layers (growing linearly at 1/4 slope), and recurrent DeltaNet states cannot be prefix-evicted in place like sliding-window KV (§14.5.1) without state checkpointing.

Following global notation `N4` (dual-system superscripts $^{\mathrm{think}}, ^{\mathrm{talk}}$) and `N7` (strict binary `MiB`/`GiB`), total VRAM for $B$ concurrent sessions expands into six exact terms:

$$\begin{aligned}
M_{\mathrm{total}} &= M_{\mathrm{weights}} + M_{\mathrm{KV}}^{\mathrm{think}} + M_{\mathrm{KV}}^{\mathrm{talk}} + M_{\mathrm{enc}} + M_{\mathrm{voc}} + M_{\mathrm{ovh}}, \\
M_{\mathrm{weights}} &= P_{\mathrm{think}} b_{\mathrm{think}} + P_{\mathrm{talk}} b_{\mathrm{talk}} + P_{\mathrm{enc}} b_{\mathrm{enc}} + P_{\mathrm{voc}} b_{\mathrm{voc}}, \\
M_{\mathrm{KV}}^{(\cdot)} &= 2\, L_{\mathrm{lyr}}^{(\cdot)}\, B\, n_{\mathrm{kv}}^{(\cdot)}\, d_k^{(\cdot)}\, S^{(\cdot)}\, b_{\mathrm{kv}}
\end{aligned} \tag{14-4}$$

Here $b_{(\cdot)} \in \{0.5\ (\mathrm{INT4}),\, 0.56\ (\mathrm{Q4\_K\_M}),\, 1.0\ (\mathrm{FP8/INT8}),\, 2.0\ (\mathrm{FP16/BF16})\}$ denotes bytes per parameter.

**Paper-and-Pencil Ledger: 9B On-Device Omni Deployment (corresponding to `E14-03`)**. Take a 9B omni architecture modeled on MiniCPM-o 4.5 at single stream $B = 1$, keeping $S^{\mathrm{think}} = 8{,}192$ Thinker tokens, $S^{\mathrm{talk}} = 2{,}048$ Talker tokens, and FP16 KV ($b_{\mathrm{kv}} = 2$):

1. **Heterogeneous weights**: An 8B Thinker in `Q4_K_M` ($0.56\ \mathrm{B/param}$) occupies $4.172\ \mathrm{GiB}$ ($4.48\ \mathrm{GB}$ decimal), while the 0.35B Talker, 0.45B encoder, and 0.20B vocoder remain in FP16 ($2.0\ \mathrm{B/param}$) for $1.863\ \mathrm{GiB}$ ($2.00\ \mathrm{GB}$ decimal) combined. Total weights equal $6.48 \times 10^9\ \mathrm{B} = \mathbf{6.035\ \mathrm{GiB}}$. Notice the vocoder ($0.373\ \mathrm{GiB}$) accounts for just **6.17%** of all weight bytes—the direct economic rationale behind §14.3's rule against compressing vocoder precision.
2. **Thinker GQA KV cache** (36 layers, 8 KV heads, $d_k = 128$): $2 \times 36 \times 1 \times 8 \times 128 \times 8192 \times 2 = 1{,}207{,}959{,}552\ \mathrm{B} = \mathbf{1152.0\ \mathrm{MiB}}$ (exact agreement, $0.0$ error, with the Chapter 0 KV-cache formula).
3. **Talker KV cache** (20 layers, 4 KV heads, $d_k = 64$): $2 \times 20 \times 1 \times 4 \times 64 \times 2048 \times 2 = 41{,}943{,}040\ \mathrm{B} = \mathbf{40.0\ \mathrm{MiB}}$.
4. **Encoder activations + vocoder workspace + runtime context overhead**: $512 + 512 + 1536 = 2560\ \mathrm{MiB} = \mathbf{2.500\ \mathrm{GiB}}$.
5. **Total runtime memory**: $6.035 + 1.125 + 0.039 + 2.500 = \mathbf{9.699\ \mathrm{GiB}}$. This aligns closely with community measurements of 9–11 GiB on 12 GiB consumer GPUs and 16 GiB unified-memory Macs.

Regarding audio's own "context tax," `E14-03` also quantifies 10-minute token accumulation: single-stream $12.5\ \mathrm{Hz}$ adds **7,500** audio tokens, full-duplex dual-track caching doubles that to **15,000** tokens, and reverting to a $50\ \mathrm{Hz}$ codec inflates even half-duplex 10-minute audio to **30,000** tokens.

> **🧪 Verify the VRAM Ledger in Lab 6**: Toggle subsystem precisions in [**Lab 6 Tab 6A**](../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en) to cross-check the `9.699 GiB` ledger above.

<a name="sec-14-1-4"></a>

### 14.1.4 Real-Time Factor, First-Audio Latency Traps, and Codec-Level Speculative Decoding

Three streaming metrics are frequently confused or dressed up in production benchmarks. Let chunk $i$ take compute time $T_{\mathrm{comp}, i}$, advance playable audio by hop duration $D_{\mathrm{hop}}$, arrive at the client at time $t_{\mathrm{arr}, i}$, and deliver the first audible PCM frame at $\mathrm{TTFA}$:

$$\begin{aligned}
\mathrm{RTF} &= \frac{\overline{T}_{\mathrm{comp}}}{D_{\mathrm{hop}}}, \qquad \mathrm{RTFx} = \frac{1}{\mathrm{RTF}}, \qquad \mathrm{ICL}_i = t_{\mathrm{arr}, i} - t_{\mathrm{arr}, i-1}, \\
\mathrm{Jitter}_{\mathrm{MAD}} &= \frac{1}{N - 1}\sum_{i=2}^{N}\bigl|\mathrm{ICL}_i - \overline{\mathrm{ICL}}\bigr|, \qquad
\mathrm{Goodput}_{\mathrm{SLO}} = \frac{\#\{\mathrm{TTFA} \le T_{\mathrm{SLO}} \;\land\; \mathrm{stalls} = 0\}}{T_{\mathrm{window}}}
\end{aligned} \tag{14-5}$$

Why must streaming RTF divide by new hop duration $D_{\mathrm{hop}}$ rather than total receptive-field window $D_{\mathrm{win}}$? Every $D_{\mathrm{hop}}$ of wall time, one new hop arrives and triggers a full forward pass over the $D_{\mathrm{win}}$ window, consuming $T_{\mathrm{comp}}/D_{\mathrm{hop}}$ GPU-seconds per audio-second regardless of $D_{\mathrm{win}}$. Queue stability ($\lambda < \mu$) therefore requires $T_{\mathrm{comp}} < D_{\mathrm{hop}}$, whereas dividing by $D_{\mathrm{win}}$ understates real-time load by $D_{\mathrm{win}}/D_{\mathrm{hop}}$ (see [Chapter 15 Red Line 3](15_evaluation-benchmarks-selection.md#sec-15-2-2)).

Experiment `E14-04` exposes two pervasive engineering illusions:

1. **The 44-byte WAV header TTFB illusion**: A streaming HTTP endpoint flushes its 44-byte RIFF/WAV header `14.0 ms` after receiving the request, making dashboard $\mathrm{TTFB}$ look blazing fast. Yet the first playable PCM frame does not arrive until `218.0 ms`, hiding a **`204.0 ms`** silent gap inside the real $\mathrm{TTFA}$.
2. **Why average $\mathrm{RTF} < 1$ can still leave 3 consecutive chunks late against the original clock**: For 80 ms hop audio, suppose chunk 0 arrives and plays at `218 ms`, the speaker demands each next chunk every 80 ms, and compute times for 8 chunks are `[62, 68, 66, 146, 62, 60, 60, 60] ms`. Although mean time is $73.0\ \mathrm{ms}$ ($\mathrm{RTF} = \mathbf{0.9125} < 1$, $\mathrm{RTFx} = 1.096\times$), watch how one `146 ms` spike on chunk 3 snowballs across the next two chunks:

| Chunk $i$ | Compute Time | Arrival $t_{\mathrm{arr}, i}$ | Zero-Buffer Playback Deadline | Early / Late Delta | Playback Status |
|---:|---:|---:|---:|---:|---|
| 0 | 62 ms | `218 ms` (TTFA) | `218 ms` | `0 ms` | Starts on time |
| 1 | 68 ms | `286 ms` | `298 ms` | `-12 ms` (headroom) | Smooth |
| 2 | 66 ms | `352 ms` | `378 ms` | `-26 ms` (headroom) | Smooth |
| **3** | **146 ms** | **`498 ms`** | `458 ms` | **`+40 ms` (late)** | **Late block #1** |
| **4** | 62 ms | **`560 ms`** | `538 ms` | **`+22 ms` (late)** | **Late block #2 (repays 18 ms)** |
| **5** | 60 ms | **`620 ms`** | `618 ms` | **`+2 ms` (late)** | **Late block #3 (repays 20 ms)** |
| 6 | 60 ms | `680 ms` | `698 ms` | `-18 ms` (caught up) | Smooth again |
| 7 | 60 ms | `740 ms` | `778 ms` | `-38 ms` (caught up) | Smooth again |

Against the original clock, chunks 3–5 are late by 40, 22 and 2 ms. A player that shifts later deadlines when it pauses stops once for 40 ms. A 40 ms buffer just suffices. At 45 ms both counts are zero with 5 ms to spare.

Beyond Chapter 6's delay patterns, Depth Transformers, and Multi-Token Prediction (MTP), 2025–2026 decoding acceleration expanded to **Codec-Level Speculative Decoding**. Beginners often ask: why does verifying $K+1$ draft tokens in parallel cost roughly `1` target step instead of `K+1` steps?

The answer returns straight to §14.1.2's Roofline model: in the $B=1$ memory-bound regime ($I \approx 1 \ll 295$), raising parallel verification rows from $M=1$ to $M=5$ ($K=4$) still streams weights from HBM only once. Idle Tensor Cores compute all five passes almost for free—trading spare compute for fewer serial steps.

Suppose a lightweight draft model proposes $K$ tokens at relative per-step cost $\gamma$ (e.g., $\gamma = 0.12$), and parallel target verification accepts each step with geometric rate $\alpha \in [0, 1)$. Expected accepted tokens and effective speedup are:

$$\mathbb{E}\bigl[L_{\mathrm{acc}}\bigr] = \sum_{j=0}^{K}\alpha^j = \frac{1 - \alpha^{K+1}}{1 - \alpha}, \qquad S_{\mathrm{spec}}(\alpha, K, \gamma) = \frac{\mathbb{E}\bigl[L_{\mathrm{acc}}\bigr]}{1 + K\gamma} \tag{14-6}$$

On discrete acoustic codebooks, text-style **exact index matching** suffers dismal acceptance ($\alpha \approx 0.30\text{–}0.40$). Dozens of neighboring acoustic codewords sound perceptually indistinguishable to human ears, so strict verification rejects perfectly valid neighbor drafts.

Across 2025–2026, speech speculative decoding advanced along three complementary tracks—**acoustic codecs, full-duplex listening, and ASR**:

- **Perceptual and retrieval codec drafting**: Yanuka et al. (Apple & Tel Aviv Univ., ICASSP 2026, `arXiv:2511.13732`) introduce **Principled Coarse-Grained acceptance (PCG)** over **Acoustic Similarity Groups (ASG)**, splitting each token’s mass across overlapping groups in embedding space to preserve the group-level distribution. Lee et al. (CUHK, ICASSP 2026) introduce **Retrieval-Based Speculative Decoding for Autoregressive Speech Synthesis**, drafting candidate continuations from an acoustic retrieval store rather than relying on coarse-to-fine cross-depth guessing. In `E14-04` ($K = 4, \gamma = 0.12$), assume acceptance rates of $\alpha = 0.35$ for exact matching and $\alpha = 0.78$ for ASG. The cost model predicts a `1.034×` speedup for exact matching and `3.23` expected tokens per verification for ASG, giving an estimated **`2.185×`** speedup.
- **Full-duplex silence pre-drafting — `Speculative Listening` (Bian et al., CUHK-SZ / Amphion, `arXiv:2611.06982`)**: Chunk-interleaved full-duplex SLMs leave GPUs idle while awaiting incoming audio chunks. Auditing real vs. simulated-silence continuations uncovered the **"Silence Hypothesis"**: incoming audio leaves the target output unchanged in **`95.3%`** of chunks, and when divergence happens, **`88%`** occurs immediately at the **very first output token**. Pre-drafting during idle listen windows assuming silence—paired with a runner-up first-token branch in a cross-chunk hypothesis pool and exact lossless verification upon audio arrival—delivers **`2.6–2.8×`** speak-chunk speedup, up to **`23.4×`** tool-call-chunk speedup, **`-73%`** decoding delay (down to `74–241 ms`), and **`-94.4%`** max real-time lag on `TickTock-Bench` with zero retraining. The agreement numerator includes voiced chunks whose outputs survive silence substitution. They do not count as silent inputs. Speedup depends on overlap with waiting, verification cost and chunk type.
- **ASR speculative decoding stack**: **`EAGLE-ASR`** (`arXiv:2610.13506`) adds a feature-level `Speech-Draft` head conditioned on acoustic encoder features and target decoder hidden states with lossless speedups of up to **`1.9×`** on Whisper and **`2.4×`** on Conformer AED. **`Whisper-Medusa`** (`arXiv:2409.15869`) drafts multiple tokens in parallel via auxiliary heads, **`Distil-Whisper`** (`arXiv:2311.00430`) serves as a standard lightweight draft model, and **`SpecASR`** (`arXiv:2507.18181`) adapts draft length dynamically for LLM-based ASR.

---

<a name="sec-14-2"></a>

## 14.2 Production Omni Streaming Serving Engines: Stage Disaggregation and Spatial GPU SM Partitioning

Running a single-utterance synchronous PyTorch script in a lab is straightforward. Under multi-user concurrency, however, the conflicting hardware profiles of the Thinker, Talker, and vocoder collide immediately. Across 2025–2026, production omni serving achieved order-of-magnitude gains along two architectural paths: **cross-GPU multi-stage disaggregation** and **intra-GPU spatial SM partitioning**.

<a name="sec-14-2-1"></a>

### 14.2.1 Multi-Stage Heterogeneous Compute Mismatch and Three Universal Serving Foundations

Packing Thinker, Talker, audio encoder, and vocoder into one synchronous loop creates severe resource contention. Thinker decoding is HBM-bandwidth-bound, whereas audio encoders and flow-matching DiT or causal convolutional vocoders are dense compute- or convolution-bound. Without execution separation, one long-audio prefill or multi-step vocoder diffusion loop stalls every active conversation's Talker packets behind it, triggering p99 latency spikes.

Before diverging on topology, modern speech and omni serving engines build on three universal system foundations:

1. **Voice-Prompt and System Prefix Caching (Prefix Caching + PagedAttention)**: Zero-shot voice-cloning TTS and fixed-persona Voice Agents prepend identical system prompts and reference-audio features on every turn. **PagedAttention** works like OS virtual-memory paging, slicing contiguous KV allocations into fixed pages to eliminate fragmentation; prefix hashing (RadixAttention and `use_spk2info_cache`) then pins hot persona KV pages and speaker embeddings in VRAM, trimming CosyVoice Triton single-stream P50 latency from ~`220 ms` to `185 ms`.
2. **CUDA Graph Capture for Fixed-Step Talker & Vocoder**: Small-batch Talkers invoke 20–36 layers dozens of times per second, forcing the CPU to dispatch hundreds of tiny kernels every millisecond. A **CUDA Graph** pre-records that entire sequence like a musical score so the CPU waves its baton once per step, wiping out launch bubbles and $\mathrm{ICL}$ jitter. Engines capture static graphs across batch buckets ($B \in \{1, 2, 4, 8, 16\}$) and pair them with custom Triton kernels for variable-length tail chunks.
3. **Async Micro-Chunk Handoff**: Eliminate sentence-level barriers that wait for the Thinker to finish an entire sentence before waking the Talker, or wait for all acoustic tokens before invoking the vocoder. Instead, asynchronously dispatch downstream micro-chunks every 1–$N$ acoustic frames.

<a name="sec-14-2-2"></a>

### 14.2.2 Cross-GPU Stage Disaggregation: `vLLM-Omni`, `SGLang-Omni`, and `TRT-LLM + Triton`

Cross-GPU disaggregation splits an omni pipeline into independently scaled stage pools, matching each stage to its ideal parallelism and GPU count, while introducing an inter-stage transport problem text-only engines never faced.

By Little's Law and M/G/1 queuing stability (see [Appendix C §23.5](23_appendix-advanced-math.md#sec-23-5) for the general G/G/1 derivation), each stage pool must satisfy $N_s\mu_s > \lambda$, with queuing delay growing with $\frac{\rho_s}{1-\rho_s}$ and the service-time squared coefficient of variation $C_v^2$. Physically isolating high-variance `400 ms` Prefill bursts from `80 ms` Vocoder pools is therefore the queuing foundation for controlling p99 jitter.

In decoupled dual-system models like Qwen2.5/3-Omni (Chapter 6), the Thinker sends the Talker **high-dimensional continuous hidden states** $\mathbf{h}_t \in \mathbb{R}^{d_{\mathrm{think}}}$ carrying prosody, emphasis, and emotion. At batch size $B$, sync rate $f_r$, width $d_{\mathrm{think}}$, and byte width $b_h$, hidden-state bandwidth relative to a baseline of 4-byte integer token IDs is:

$$\mathrm{BW}_{\mathrm{hid}} = B \cdot f_r \cdot d_{\mathrm{think}} \cdot b_h, \qquad \frac{\mathrm{BW}_{\mathrm{hid}}}{\mathrm{BW}_{\mathrm{id}}} = \frac{d_{\mathrm{think}} \cdot b_h}{4} \tag{14-7}$$

For $d_{\mathrm{think}} = 4096$ in FP16 ($b_h = 2$), `E14-05` verifies an exact **`2048.0×`** inflation factor. At 32 streams and $12.5\ \mathrm{Hz}$, hidden-state traffic reaches `3.277 MB/s` versus `1.6 KB/s` for token IDs. At thousand-stream scale—or when transferring multimodal visual features—traffic hits GB/s, demanding zero-copy shared memory (SHM), NVLink/NCCL, or RDMA (NIXL / Mooncake) data planes instead of JSON/HTTP serialization.

![Figure 125: Multi-Stage Disaggregated Omni Serving and VoxServe Single-H100 132-SM Spatial Partitioning Topology](../figures_en/fig125_concept_disaggregated_serving.png)

Read **Figure 125** in three steps—cross-GPU disaggregation on top, single-GPU silicon partitioning below, then the sizing fork:

1. **Top panel `(a)` Cross-request HoL isolation and 3-stage disaggregation** (keep two orthogonal mechanisms distinct; see [`docs/source-authority.md`](../docs/source-authority.md#english)): The top timeline illustrates **multi-request colocation HoL blocking**—a newly arriving `400 ms` long-audio prefill monopolizes the GPU and stalls in-flight `80 ms` real-time vocoder frames behind it; disaggregating into `Stage 1 Thinker Pool`, `Stage 2 Talker Pool`, and `Stage 3 Code2Wav` physically isolates prefill bursts from `80 ms` codec deadlines (bringing 35–50 stream FP8 marginal compute to `$0.004–$0.006/min`). Do not conflate this multi-stream HoL mechanism with **single-concurrency async chunking gains**: on `1×A100` ($C=1$, `2500 in / 900 out`), `vLLM-Omni` cuts `Qwen3-Omni` TTFA from `426,078 ms` (`426.08 s`—its own non-streaming baseline that waited for full 900-step completion) to `1,164 ms` (`1.16 s`) via async micro-chunk handoff and per-stage CUDA Graphs, whereas `64 ms` TTFA belongs to a separate model, `Qwen3-TTS` on `1×H200` ($C=1$, vs. `15,513 ms` offline HF).
2. **Bottom panel `(b)` Preview of single-GPU SM partitioning**: When 1B–7B models fit on one card, the H100's `132` hardware SMs (`4 × 33` grid) are partitioned into `100 SMs` (LM Lane) and `32 SMs` (Codec/Vocoder), topped by a full-GPU `132-SM` urgent fast lane. Strict `99% SLO` throughput jumps `3.67×` from `12 req/s` (`No isolation` / `SGLang-Omni`) to `44 req/s` (detailed in §14.2.3).
3. **Clear architecture fork**: Multi-tens-of-billions dual-brain clusters use top panel `(a)` cross-GPU disaggregation; single-GPU 1B–7B speech models use bottom panel `(b)` intra-GPU SM spatial partitioning.

Figure 125(a) splits one request into stages. With multiple servers, which replica gets the next chunk? [vLLM-Omni 0.34.0](https://github.com/vllm-project/vllm-omni/releases/tag/v0.34.0) can place duplex stage replicas on separate nodes while keeping each session assigned to the same group of replicas. Compare the following three approaches.

1. **Core `vLLM` and `vLLM-Omni`** (`vllm-project/vllm`, `arXiv:2309.06180`; `vllm-project/vllm-omni`): Core `vLLM` (Apache-2.0) serves single-stage audio-understanding and ASR models natively—including Whisper, Qwen2-Audio, Voxtral, Ultravox, and audio-capable Gemma 4 tiers—via PagedAttention. **`vLLM-Omni`** extends it by explicitly disaggregating generative pipelines into three independent replica pools (**Thinker → Talker → Code2Wav / DiT Vocoder**) coordinated by `OmniRouter` and zero-copy `OmniConnector` micro-chunk transport, supporting Qwen3-Omni, Qwen2.5-Omni, MiniCPM-o 4.5, Qwen3-TTS (`arXiv:2601.15621`), CosyVoice 3, and Fish Speech. On an official 1×A100 long-context stress test (`2500 in / 900 out`) for Qwen3-Omni, stacked batching, CUDA Graphs, and async chunking slashed TTFA from `vLLM-Omni`'s unoptimized non-streaming **`426,078 ms` (426 s) to `1,164 ms` (`99.73%` drop)** and cut RTF from `2.08` to **`0.21`** ($C=10$ RTF `0.74`), versus `336.10 s → 934 ms` against offline HF Transformers; on 1×H200 running Qwen3-TTS, TTFA fell from HF offline `15,513 ms` to **`64 ms`** (RTF `0.16`, **`242.39×`** speedup).
2. **`SGLang-Omni`** (built on `SGLang` `arXiv:2312.07104`, `sgl-project/sglang-omni`): Separates the stack vertically into a **Control Plane** and a **Relay Data Plane** (supporting SHM / NCCL / NIXL / Mooncake IPC), uniting RadixAttention prefix reuse with WebSocket `/v1/realtime` full-duplex barge-in cancellation primitives. Using static CUDA Graph capture for flow-matching (CFM) acoustic decoders on H200 / RTX 5090 single streams, it drives RTF down to **`0.0513`** (inverse `19.49×`, official end-to-end measurement `19.65× RT`) and lifts throughput `2.93×` over eager execution.
3. **`TensorRT-LLM + Triton Inference Server`**: An enterprise C++/CUDA compiled stack combining Triton's **Decoupled bidirectional gRPC mode** and **Business Logic Scripting (BLS)** to chain TensorRT-LLM and TensorRT vocoders zero-copy in VRAM, paired with In-Flight Batching. On ASR, Whisper-large-v3-turbo processes 4 s chunks in ~`96 ms` on 1×H100 (RTF `0.024`, flat latency across 1–8 streams) and reaches **`~2,400× RTFx`** aggregated across 8×H100 MIG instances. On TTS, CosyVoice 2 on RTX 4090 / L20 achieves ~`4×` LLM speedup over HF PyTorch, posting average RTFs of `0.114 / 0.188 / 0.291 / 0.398` at 1/2/4/6 concurrent streams.

<a name="sec-14-2-3"></a>

### 14.2.3 Intra-GPU Spatial SM Partitioning: `VoxServe` Three-Lane Preemptive Scheduling and Throughput Model

Cross-GPU disaggregation excels for multi-tens-of-billions clusters. For 1B–7B speech models like Qwen3-TTS-1.7B, splitting the LM and lightweight vocoder onto two H100s wastes compute and adds inter-GPU latency. Yet running both serially on one GPU triggers severe **Head-of-Line (HoL) Blocking**: bursty vocoder batches delay new requests' initial LM steps, while long LM batches push active audio streams past their 80 ms chunk deadlines.

Picture the hardware in plain terms: one H100 die contains **132 independent Streaming Multiprocessors (SMs)**—like 132 separate stoves lined up in one kitchen. By default, a single kernel claims all 132 stoves, forcing any other workload to wait outside in line.

**`VoxServe`** (`arXiv:2602.00269`) uses CUDA Green Contexts in its default single-H100 setup to divide those 132 stoves spatially into two persistent zones—an **LM Lane (100 SMs)** and a **Background Codec Lane (32 SMs)**—overlaid with a **Full-GPU Urgent Lane (132 SMs)** (recall Figure 125 `(b)`):

- **Steady-state spatial overlap**: The LM lane continuously batches speech-token decoding across 100 SMs while the background Codec lane concurrently synthesizes ready acoustic chunks into PCM across 32 SMs, without blocking one another's queues.
- **Urgent full-GPU preemption**: Whenever two high-risk tasks arrive—(1) a new request's **first audio chunk (the TTFA critical path)**, or (2) a **deadline-imminent chunk** nearing client buffer exhaustion—the urgent lane immediately preempts all 132 SMs to protect p99 tail latency.

A coupled partition-capacity model captures how each workload scales sublinearly with its SM allocation $S_{\mathrm{LM}}, S_{\mathrm{cod}}$ ($S_{\mathrm{LM}} + S_{\mathrm{cod}} \le S_{\mathrm{tot}}$):

$$R_{\mathrm{cap}}(S_{\mathrm{LM}}, S_{\mathrm{cod}}) = \eta_{\mathrm{host}}\, \eta_{\mathrm{urg}} \cdot \min\!\left(R_{\mathrm{LM}}^0 \left(\frac{S_{\mathrm{LM}}}{S_{\mathrm{tot}}}\right)^{\beta_{\mathrm{LM}}},\; R_{\mathrm{cod}}^0 \left(\frac{S_{\mathrm{cod}}}{S_{\mathrm{tot}}}\right)^{\beta_{\mathrm{cod}}}\right) \tag{14-8}$$

**Why is $\beta_{\mathrm{LM}} \approx 0.55$ noticeably smaller than $\beta_{\mathrm{cod}} \approx 0.82$?** This connects directly back to §14.1.2's Roofline physics: LM decode is HBM-bandwidth-bound, so taking away a quarter of its SMs barely slows weight streaming ($\beta_{\mathrm{LM}} = 0.55$). Neural vocoder rendering is compute-bound, so halving its SMs nearly halves throughput ($\beta_{\mathrm{cod}} = 0.82$).

**Hand-worked check of the sweet spot**: Substituting `E14-06` parameters $R_{\mathrm{LM}}^0 = 58.8$, $R_{\mathrm{cod}}^0 = 160.0$, $\eta_{\mathrm{host}} = 1.0$, and $\eta_{\mathrm{urg}} = 0.97$ compares two splits directly:

- **Imbalanced `116/16 SM` split**: LM capacity hits $58.8 \times (116/132)^{0.55} = 54.77\ \mathrm{req/s}$, but the 16-SM vocoder plunges to $160.0 \times (16/132)^{0.82} = 28.35\ \mathrm{req/s}$; multiplying the bottleneck by $0.97$ caps the whole GPU at **`27.50 req/s`** (codec starvation).
- **Balanced `100/32 SM` split**: LM capacity eases to $58.8 \times (100/132)^{0.55} = 50.47\ \mathrm{req/s}$ while vocoder capacity climbs to $160.0 \times (32/132)^{0.82} = 50.06\ \mathrm{req/s}$. Both lanes meet at `~50 req/s`, giving **`48.56 req/s`** at 90% SLO and $48.56 \times 0.917 = \mathbf{44.53\ \mathrm{req/s}}$ at 99% SLO.

The scissor-crossing optimum occurs where the two partition curves intersect: $R_{\mathrm{LM}}^0(S_{\mathrm{LM}}/S_{\mathrm{tot}})^{\beta_{\mathrm{LM}}} = R_{\mathrm{cod}}^0\bigl((S_{\mathrm{tot}}-S_{\mathrm{LM}})/S_{\mathrm{tot}}\bigr)^{\beta_{\mathrm{cod}}}$. In the degenerate limits $S_{\mathrm{cod}} \to 0$ or $S_{\mathrm{LM}} \to 0$, the starved partition drives $R_{\mathrm{cap}} \to 0$.

> **Failure Boundary**: Static SM partitioning leaves one partition under-utilized under bursty or variable-length traffic, and cannot serve models whose weights plus KV cache exceed single-GPU VRAM, where §14.2.2 cross-GPU disaggregation remains required.

![Figure 60: VoxServe Single-H100 Spatial SM Partitioning (100/32 SM) and Three-Lane Async Scheduling Throughput under a 200 ms TTFA SLO](../figures_en/fig60_ch12_voxserve_sm_partition.png)

Read **Figure 60** in three steps—find the scissor optimum on the left, compare engine p99 resilience on the right, then align hardware vs. analytical conventions:

1. **Panel `(a)` V-shaped peak**: The horizontal axis sweeps vocoder SMs $S_{\mathrm{cod}}$. Blue dotted LM capacity falls gently as gold dotted Codec capacity rises steeply; they cross cleanly at `100/32 SM`, lifting joint goodput (green solid 90%, red dashed 99%) to its global peak (`48 / 44 req/s`). Left of the peak lies `Vocoder Starvation (116/16 SM)`; right lies `LM Compute-Bound (66/66 SM)`.
2. **Panel `(b)` 90% vs. 99% SLO comparison**: Under a strict `200 ms TTFA` zero-stall SLO, `Naive serial (132/0 blocking)` crashes to `4 req/s` at p99, while general disaggregated engines `vLLM-Omni` and `SGLang-Omni` sustain `10` and `12 req/s` on a single card. `VoxServe (100/32 SM)` reaches **`44 req/s`** at 99% SLO (`1.5×` over `SGLang-Omni` at 90%, **`3.67×`** at 99%).
3. **Paper hardware measurements vs. `E14-06` model**: Panel `(b)`'s leftmost `11 / 4 req/s` bar reflects an unoptimized naive serial baseline. Inside `VoxServe`'s own ablation (retaining async scheduling while disabling SM split), `arXiv:2602.00269` measures `42 req/s` @ 90% (`116/16` drops to `34`; sync host drops to `38 / 30`), matching `E14-06`'s Eq. `(14-8)` ranking (`42.00 / 30.24`, `27.50`, `48.56 / 44.53`, and `37.87 / 34.73 req/s`).

<a name="sec-14-2-4"></a>

### 14.2.4 Quick-Reference Metrics Across Four Production Streaming Serving Engines

Check the model, hardware, concurrency and starting event for time to first audio. These historical results use different workloads. Use them to shortlist engines for a matched trial. They cannot rank versions or engines directly. [HB-04](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md) covers deployment.

| Serving Engine & Topology | Tested Model & Hardware | First-Audio TTFA ($\downarrow$) | Measured RTF ($\downarrow$) | Throughput & Core Relative Gain |
|---|---|---|---|---|
| **`vLLM-Omni`** (3-stage async stream) | Qwen3-Omni · 1×A100 ($C=1/10$) | **1,164 ms** ($C=1$) | **0.21** ($C=1$) / **0.74** ($C=10$) | Cuts unoptimized non-streaming `426,078 ms` by **-99.73%** (vs. HF `336.10 s → 934 ms`) |
| **`vLLM-Omni`** (async chunk + CG) | Qwen3-TTS · 1×H200 ($C=1$) | **64 ms** | **0.16** (`6.25×`) | E2E `941 ms`; **`242.39×`** faster TTFA than HF offline `15,513 ms` |
| **`SGLang-Omni`** (Ctrl/Data split) | CFM Talker / Higgs v3$^*$ · 1×H200 | **<100–268 ms** | **0.0513** (**`19.65× RT`**) | `2.987 req/s` ($C=1$); **`2.93×`** throughput vs. eager |
| **`VoxServe`** (100/32 SM 3-lane) | Qwen3-TTS-1.7B · 1×H100 (`2602.00269`) | **$\le 200\ \mathrm{ms}$** (SLO) | Real-time zero-stall | **`48 / 44 req/s`** (90%/99% SLO); **`3.67×`** vs. SGLang 99% |
| **`TRT-LLM + Triton`** (Decoupled) | Whisper-v3-turbo · 1×/8×H100 MIG | **~96 ms** (4 s chunk) | **~0.024** (8-MIG **`~2,400×`**) | Flat latency at $C=1\text{–}8$ (`94–99 ms`); In-Flight prevents queuing |
| **`TRT-LLM + Triton`** (BLS) | CosyVoice 2 · 1×RTX 4090 / L20 | **185 ms** (cached) | **0.114–0.398** ($C=1\text{–}6$) | **`4×`** faster LLM vs. HF; `spk2info` cache trims TTFA |

> **Testing duplex sessions.** See L16 in HB-06 for Higgs Audio v3 weight restrictions. When consulting the [Haru-4B and Ming-3.0 support matrix](https://github.com/vllm-project/vllm-omni/releases/tag/v0.34.0), distinguish full-duplex dialogue, streaming synthesis and recognition. For a duplex model, interleave two sessions and interrupt only one. Check history, cache ownership and the played prefix in each session before measuring time to first audio and the fraction of late follow-up chunks.

---

<a name="sec-14-3"></a>

## 14.3 The Three-Subsystem Heterogeneous Quantization Law: From Uniform Quantization Math to the Lexical Blindspot and the Vocoder Cliff

When compressing omni models for fewer GPUs or edge memory, engineers routinely import text-LLM intuition and apply blanket 4-bit quantization across the entire checkpoint. Yet an omni model stitches together **three mathematically distinct subsystems**—the LLM backbone, the continuous audio encoder, and the neural codec/vocoder—whose tolerances to quantization noise differ by orders of magnitude.

<a name="sec-14-3-1"></a>

### 14.3.1 Uniform Quantization Math: Symmetric/Asymmetric Mapping and Per-Tensor vs. Per-Channel SQNR

Let us first ground the arithmetic and outlier-channel intuition of uniform integer quantization (INT8 / INT4).

Uniform quantization replaces a vernier caliper with a coarse wooden ruler. A signed $B$-bit integer provides only $2^B$ discrete ticks—255 symmetric levels for INT8, but merely **15** symmetric levels including zero $\{-7, \dots, +7\}$ for INT4.

If an entire weight matrix shares one ruler (**per-tensor quantization**), a single outlier channel with $12\times$ larger magnitude stretches the scale by $12\times$, collapsing normal channels into $\{-1, 0, +1\}$.

**Spot the outlier disaster by hand on four numbers**: Take four weights `[0.10, -0.30, 0.50, 6.00]` under symmetric INT4 ($q_{\max} = 7$). Sharing one ruler stretches the step to $\Delta = 6.00 / 7 \approx \mathbf{0.857}$:

- Quantizing and dequantizing returns `[0.00, 0.00, 0.857, 6.00]`—two of the three normal weights collapse to zero and the third suffers `71%` error.
- Giving each channel its own scale (**per-channel quantization**) shrinks the normal channel's step back to $0.50 / 7 \approx 0.071$, restoring precision at the tiny cost of one FP16 scale per channel.

In `E14-07` on a $(32, 64)$ weight matrix (channel 0 scaled by $12\times$), INT4 per-tensor SQNR crashes to **`7.25 dB`**, while per-channel scaling recovers **`18.92 dB`**—a **`+11.66 dB`** gain.

Asymmetric distributions show a parallel effect. Post-ReLU activations live strictly in $[0, x_{\max}]$, so symmetric quantization wastes half its bins on impossible negative values, forfeiting 1 full bit (~$6\ \mathrm{dB}$ SQNR). Asymmetric affine quantization adds a zero-point $z_p$ to pack all $2^B$ levels onto $[x_{\min}, x_{\max}]$. On ReLU activations in `E14-07`, asymmetric INT4 reaches **`24.31 dB`**, beating symmetric INT4 (`17.63 dB`) by **`6.68 dB`**.

#### Uniform Quantization Error, Degenerate Limits, and `[★★ Advanced]` Second-Order Hessian Sensitivity

For a real tensor $\mathbf{X}$ and bit-width $B \ge 2$, **symmetric uniform quantization** sets $q_{\max} = 2^{B-1} - 1$ and step size $\Delta_{\mathrm{sym}} = \max(|\mathbf{X}|) / q_{\max}$. The implementation floors the step size at $10^{-12}$ so an all-zero tensor does not cause division by zero.

$$\mathbf{Q} = \mathrm{clip}\!\left(\left\lfloor \frac{\mathbf{X}}{\Delta_{\mathrm{sym}}} \right\rceil,\; -q_{\max},\; q_{\max}\right), \qquad \widehat{\mathbf{X}} = \Delta_{\mathrm{sym}}\,\mathbf{Q} \tag{14-9}$$

**Asymmetric affine quantization** maps $[x_{\min}, x_{\max}]$ onto $[0, 2^B - 1]$ using step $\Delta_{\mathrm{asym}} = (x_{\max} - x_{\min}) / (2^B - 1)$ and integer zero-point $z_p = \mathrm{clip}(\lfloor -x_{\min} / \Delta_{\mathrm{asym}} \rceil, 0, 2^B - 1)$. Include zero in every tensor or channel range by taking the smaller of zero and the observed minimum and the larger of zero and the maximum. For all-zero groups use scale 1 and offset 0. Round to nearest (ties to even) before adding the offset.

$$\mathbf{Q} = \mathrm{clip}\!\left(\left\lfloor \frac{\mathbf{X}}{\Delta_{\mathrm{asym}}} \right\rceil + z_p,\; 0,\; 2^B - 1\right), \qquad \widehat{\mathbf{X}} = \Delta_{\mathrm{asym}}\,(\mathbf{Q} - z_p) \tag{14-10}$$

Assuming rounding error $e = \widehat{x} - x$ is approximately uniform over $[-\Delta_B/2, +\Delta_B/2]$, mean-squared quantization noise and per-channel SQNR satisfy (echoing Chapter 0's PCM formula $6.02B + 1.76\ \mathrm{dB}$):

$$\mathbb{E}\bigl[e^2\bigr] = \frac{1}{\Delta_B}\int_{-\Delta_B/2}^{\Delta_B/2} u^2\,\mathrm{d}u = \frac{\Delta_B^2}{12}, \qquad \mathrm{SQNR}_{\mathrm{dB}} = 10\log_{10}\!\left(\frac{\sum_j x_j^2}{\sum_j (\hat{x}_j - x_j)^2}\right) \tag{14-11}$$

**Degenerate Limit Checks**: First, for a full-scale sine wave (variance $1/2$, peak-to-peak $2$), $\Delta_B \approx 2 / 2^B$, yielding $\mathrm{SQNR}_{\mathrm{dB}} = 10\log_{10}(6 \cdot 4^B / 4) \approx 6.02B + 1.76\ \mathrm{dB}$. In `E14-07`, 8-bit sine-wave SQNR measures **`49.95 dB`**—within `0.02 dB` of Chapter 0's theoretical PCM SQNR formula (`49.93 dB` at 8-bit)—and drops by ~`24.8 dB` across 4 fewer bits (`25.09 dB` at 4-bit).

Second, when data are strictly zero-symmetric ($x_{\min} = -x_{\max}$), the asymmetric zero-point $z_p \approx 2^{B-1}$ differs from symmetric mapping by just one code point, so both schemes converge.

**`[★★ Advanced]` Second-Order Hessian Sensitivity and the "4×-Per-Bit Law" (full derivation in Appendix C §23.6)**. An identical weight perturbation $\Delta \mathbf{w} = \widehat{\mathbf{w}} - \mathbf{w}$ barely ripples across a flat prairie (a redundant middle LLM layer), yet causes severe loss on a knife-edge ridge (a final vocoder layer outputting 24 kHz waveforms). Expanding loss $\mathcal{L}$ near convergence ($\nabla \mathcal{L} \approx \mathbf{0}$), diagonal Hessian entry $H_{jj}$ quantifies how steep each ridge is:

$$\Delta\mathcal{L}(\mathbf{w}) \approx \frac{1}{2}\Delta\mathbf{w}^\top \mathbf{H}\,\Delta\mathbf{w} \approx \frac{1}{2}\sum_{j} H_{jj}\,(\Delta w_j)^2, \qquad \min_{\{B_l\}} \sum_{l=1}^{L_{\mathrm{lyr}}} \Delta\mathcal{L}_l(B_l) \quad \text{s.t.}\quad \frac{\sum_{l=1}^{L_{\mathrm{lyr}}} N_l B_l}{\sum_{l=1}^{L_{\mathrm{lyr}}} N_l} \le \bar{B} \tag{14-12}$$

Substituting Eq. `(14-11)` into Eq. `(14-12)` gives the layer perturbation bridge $\Delta\mathcal{L}_l(B_l) \approx \frac{1}{2}\bigl(\sum_{j\in l} H_{jj}\bigr)\frac{\Delta_{l,B_l}^2}{12} \propto \bar{H}_l 4^{-B_l}$, revealing the **"4×-per-bit law"**: each extra bit halves $\Delta_B$ and slashes MSE $\Delta_B^2/12$ by **`4×`**. Borrowing 4 bits from a flat inner layer (curvature `1`) for a steep waveform head (curvature `2000`) cuts that head's error by $256\times$—or $65{,}536\times$ across 8 bits.

This explains the three-subsystem gap: Thinker W4A16 enjoys wide discrete softmax margins and FP16 activations (small lexical $H_{jj}$), whereas a vocoder directly minimizes raw PCM and spectral loss, so its Gauss–Newton curvature $\mathbf{H} \approx \mathbf{J}_y^\top \mathbf{J}_y$—amplified by $1920\times$ upsampling and periodic activations—reaches $10^3\times$ higher $H_{jj}$.

In `E14-11`, exact dynamic programming over four layers with curvatures `[1, 2, 80, 2000]` under budget $\bar{B} = 8\ \mathrm{bits}$ selects **`[4, 4, 8, 16]`**, cutting total loss perturbation by **`1.89×`** versus uniform 8-bit (`0.4082` vs. `0.7709`)—the first-principles law behind omni heterogeneous quantization.

#### Three-Subsystem Global Blueprint Preview (Reading Figure 126)

![Figure 126: Conceptual Sensitivity Spectrum and Safe Precision Boundaries Across the Three Omni Subsystems](../figures_en/fig126_concept_hetero_quant_3subsystems.png)

Before diving into each subsystem, read **Figure 126** in three steps—precision gradient on top, three dashed red cliffs down the middle, and the Red Line #4 sign-off rule below:

1. **Top precision gradient**: Moving left to right compresses precision from `FP32 Baseline → BF16/FP16 → FP8/INT8 → W4A8/6-bit → Full W4A4/INT4`, trading memory savings for coarser quantization steps.
2. **Test the three subsystems separately.** In this 6-bit backbone example, the confidence interval for the text score difference includes zero, while the emotion interval excludes it. Probe noise and fricatives at the encoder. Match training steps when comparing decoder precision. At 50k steps, T-Mimi scores `2.32` PESQ at 4 bits and `2.74` at 8 bits throughout. Restoring the last two layers and waveform projection to FP32 gives `2.99`.
3. **Bottom release law**: Quantization sign-off must verify emotion (`SER`), lexical tone $f_0$, and 4–8 kHz fricatives—never ASR WER alone.

<a name="sec-14-3-2"></a>

### 14.3.2 Subsystem I: The LLM Backbone and the Lexical Blindspot Phenomenon (`arXiv:2609.26823`)

Text LLMs have massive parameter redundancy and discrete argmax outputs, so FP8/INT8 is nearly lossless and AWQ/GPTQ W4 or GGUF `Q4_K_M` usually adds little perplexity. Yet a landmark 2026 empirical study showed that porting this assumption directly to audio LLMs walks straight into a deceptive blind spot.

In *Text Scores Do Not Establish Performance on Lexically Non-Diagnostic Speech Tasks: A Qwen2-Audio Quantization Case Study* (Geng et al., `arXiv:2609.26823`—a failure mode we term the **lexical blindspot**), the authors applied mixed-precision quantization to **Qwen2-Audio** while simultaneously tracking two tasks: **FLEURS speech translation (chrF)**, which depends mostly on lexical content, and **RAVDESS speaker-independent speech emotion recognition (SER accuracy)**, which depends on subtle prosody and acoustic micro-variations:

| Qwen2-Audio Mixed-Precision Setting | FLEURS Translation $\Delta\mathrm{chrF}$ vs. FP16 (95% CI) | RAVDESS Emotion Accuracy ($\uparrow$) | $\Delta\mathrm{SER}$ vs. FP16 (Speaker-Clustered CI / $p$-value) | Matched-Bit-Budget Takeaway |
|---|---|---|---|---|
| **FP16 baseline** | 0 (reference) | 70.12% | — | Full-precision reference |
| **6-bit curated allocation** | **-0.13** `[-0.41, 0.10]` | 66.41% | **-3.71 pp** `[-6.05, -1.37]` (**$p=0.0148$, significant**) | Curated 66.41% trails uniform 68.36% and front-block 68.16%, but both same-budget intervals include zero |
| **7-bit curated allocation** | **-0.05** `[-0.33, 0.19]` | 68.95% | **-1.17 pp** `[-2.73, 0.20]` ($p=0.2656$) | Curated 68.95% trails front-block 73.44% and uniform 70.31%; only the front-block contrast `[-6.45, -2.54]` excludes zero |

Here "front-block" is the same-budget control that assigns 8-bit precision to modules in model order, and "uniform" is the stratified-uniform control that assigns 8-bit by visiting block midpoints recursively across depth; both stay within `0.0018 bit` of the curated allocation's average precision.

Do not misread a 6-bit interval that includes zero as evidence that quantization *improves* translation: both the 6-bit and 7-bit FLEURS $\Delta\mathrm{chrF}$ intervals straddle zero, so text scores neither prove lossless quantization nor explain the significant RAVDESS drop at 6 bits. The paper's same-budget controls further show that the curated allocation is not the highest-observed-accuracy configuration at either budget; the controls therefore cannot establish that the selected module placement is optimal.

**Grasp the lexical blindspot geometrically in 2D**: Picture each speech representation as two orthogonal coordinates—a wide horizontal axis encoding lexical identity ($x_{\mathrm{lex}} = \pm 2.40$) and a faint vertical axis encoding emotion ($x_{\mathrm{emo}} = \pm 0.36$). When coarse quantization widens step size to $\Delta = 0.50$ (deadzone $[-0.25, +0.25]$) alongside weight noise:

- Horizontal $\pm 2.40$ sits nearly five steps from the $x = 0$ decision boundary, so its sign **never flips** (`0.0 pp` lexical drop).
- Vertical $\pm 0.36$ sits right beside the deadzone edge, getting crushed to `0` or sign-flipped so emotion classification collapses immediately.

Experiment `E14-08` reproduces this split in a 32-dim space: at 6 bits lexical accuracy stays at `100.0%` (`0.0 pp` drop) while emotion accuracy drops **`-3.6 pp`**; pushing the toy step size to 4 bits—an extrapolation beyond the paper's 6/7-bit scope—widens the emotion drop to **`-34.0 pp`**. Per **Audio Evaluation Red Line #4**, signing off any quantized speech or omni LLM requires mandatory paralinguistic probes (emotion, sarcasm, lexical tone) alongside ASR WER and translation chrF.

**Orthogonal Outlier Rotation Intuition (`QuaRot` and `SpinQuant`)**: Compressing both LLM backbone weights and activations to 4 bits (`W4A4KV4`) normally fails because a few fixed hidden channels carry persistent activation outliers tens of times larger than the mean, blowing up symmetric step sizes. Once diagonal RMSNorm scales are absorbed into adjacent linear weights, any orthogonal matrix $\mathbf{Q}$ ($\mathbf{Q}\mathbf{Q}^\top = \mathbf{I}$) preserves inner products identically:

$$(\mathbf{X}\mathbf{Q}^\top)(\mathbf{Q}\mathbf{W}) = \mathbf{X}\mathbf{W}, \qquad \mathbf{H}_2 = \frac{1}{\sqrt{2}}\begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}$$

A $2\times 2$ Walsh–Hadamard check makes the outlier-spreading mechanism concrete: an activation vector $\mathbf{x} = [10.0,\ 0.2]$ has peak magnitude $\|\mathbf{x}\|_\infty = 10.0$, forcing a coarse quantization grid that crushes $0.2$ toward zero; multiplying by $\mathbf{H}_2$ yields $\mathbf{x}\mathbf{H}_2 = \frac{1}{\sqrt{2}}[10.2,\ 9.8] \approx [7.212,\ 6.930]$, spreading energy evenly and cutting peak range by $\approx \sqrt{2}$ (generalizing across $d$ channels in $\mathcal{O}(d\log_2 d)$ via fast Walsh–Hadamard transforms).

**QuaRot** (Ashkboos et al., NeurIPS 2024, `arXiv:2404.00456v2`) fuses randomized Hadamard rotations offline into residual-stream weights while keeping $1.5$ online Hadamard transforms per layer (including head-wise post-RoPE $Q/K$ rotation), unlocking outlier-free `W4A4KV4` on Llama-2-70B (WikiText-2 PPL `3.32 → 3.79`, 6-task zero-shot `77.07% → 75.98%`).

**SpinQuant** (Liu et al., ICLR 2025, `arXiv:2405.16406v4`) observes that random Hadamard seeds still swing `W4A4` accuracy by up to `6–13` points, and instead optimizes offline mergeable rotations $(\mathbf{R}_1, \mathbf{R}_2)$ on the Stiefel manifold via Cayley SGD while leaving online $(\mathbf{R}_3, \mathbf{R}_4)$ as fast Hadamard—boosting Mistral-7B `W4A4KV4` 8-task accuracy from `52.4%` under random Hadamard to **`68.6%`**. For omni audio backbones, however, rotation only prevents outlier clipping; 4-bit rounding noise still perturbs low-energy prosodic subspaces, so Red Line #4 probes remain mandatory before release.

**Asymmetric 2-Bit KV Cache Compression (`KIVI`)**: When minute-long speech or multi-turn duplex sessions make KV cache the memory bottleneck, **KIVI** (Liu et al., ICML 2024, `arXiv:2402.02750v2`) shows that Key and Value caches exhibit opposite outlier geometries and require **asymmetric quantization axes plus a local FP16 residual window**:

| KV Cache Component | Outlier & Attention-Mixing Geometry | KIVI 2-Bit Axis & Default Granularity | Mismatched-Axis Failure Control (Llama-2-13B / 7B) |
|---|---|---|---|
| **Key Cache ($\mathbf{X}_K$)** | A few **fixed channels** carry persistent large outliers across all tokens | **Per-Channel**: group every $G = 32$ tokens within each fixed channel | Quantizing Key per-token lets outlier channels corrupt normal dimensions, inflating score error `9.60 → 47.00` and dropping CoQA `63.53 → 52.93` |
| **Value Cache ($\mathbf{X}_V$)** | No fixed channel outliers; sparse softmax row-mixing $[\mathbf{A}\mathbf{X}_V]_{i*}$ must isolate errors per token | **Per-Token**: group every $G = 32$ channels within each individual token | Quantizing Value per-channel lets low-weight tokens corrupt attended rows, inflating output error `3.55 → 49.89` and collapsing CoQA / TruthfulQA to `2.88 / 0.74` |
| **Local Residual Window ($\mathbf{X}_{K_r}, \mathbf{X}_{V_r}$)** | Most recent acoustic and reasoning tokens carry peak local sensitivity | **Full-Precision FP16 Buffer**: cap $R = 128$ tokens (flushed in chunks, averaging $R/2$ Key and $R$ Value tokens in FP16) | Removing the FP16 window drops Llama-2-7B GSM8K `12.74 → 5.76` (vs. FP16 `13.50`); full KIVI-2 cuts peak memory **`2.6×`** and speeds throughput **`2.35×–3.47×`** |

<a name="sec-14-3-3"></a>

### 14.3.3 Subsystem II: Activation Quantization Boundaries of Audio Encoders (Conformer and Whisper Evidence)

Audio encoders (Conformer, Whisper Encoder, Qwen3-Omni AuT) ingest continuous log-Mel spectrograms whose internal activations span tens of dB between loud vowels and faint high-frequency fricatives (`/s/`, `/sh/`, `/f/` at 4–7 kHz), exhibiting high distribution kurtosis $\kappa$ (occasional sharp energy spikes).

Defining the peak-to-RMS crest factor $\mathrm{CF} = x_{\max}/\sigma_x$ and substituting $\Delta_B \approx 2x_{\max}/2^B$ into Eq. `(14-11)` gives the activation SQNR law $\mathrm{SQNR}_{\mathrm{dB}} \approx 6.02B + 4.77 - 20\log_{10}(\mathrm{CF})$. A sinusoid ($\mathrm{CF}=\sqrt{2}$) yields $+1.76\ \mathrm{dB}$, whereas a noisy vowel-to-fricative frame ($\mathrm{CF}\approx 8$) incurs a $-18.06\ \mathrm{dB}$ penalty, plunging INT4 activation SQNR to $\approx 10.8\ \mathrm{dB}$—matching `E14-09`'s `8.59 dB` versus `26.71 dB` for `W4A8`.

Two primary ablation studies pin down the encoder's safe quantization envelope:

1. **Conformer QAT ablation (Ding et al., Google, `arXiv:2203.15952`, Table 1).** On LibriSpeech `test-clean / test-other`, the Conformer-L FP32 baseline has `2.0% / 4.4%` WER. INT4 weights and INT8 activations (`W4A8 / I4WI8A`) give `2.1% / 4.4%`, a 0.1 percentage point increase on the clean split only. With INT4 activations (`W4A4 / I4WA`), WER reaches `3.1% / 8.2%`, up **3.8 percentage points** on `test-other`. Conformer-S rises from `6.1%` to `12.1%` on that split.
2. **Whisper-small PTQ ablation (Söhler et al., `arXiv:2511.08093`, Table 2)**: Against the FP32 baseline (`3.48% test-clean / 11.88% test-other`), GPU **dynamic INT8** (Optimum-Quanto) cuts model size by `-57%` while keeping `test-other` at **`10.65%`** (avoiding static PTQ drift at LayerNorm/Softmax). Coarse 4-bit schemes (GPU bitsandbytes NF4 and CPU HQQ INT4) trim ~70% size but raise noisy `test-other` WER by **`+1.61` to `+2.21 pp`** (to `13.49% / 14.09%`).

Experiment `E14-09` replicates this boundary on $8\ \mathrm{dB}$-SNR synthetic speech containing 4.5–6.5 kHz fricatives. Under `W4A8`, encoder activation SQNR stays at **`26.71 dB`**, reconstructed SI-SDR reaches **`26.57 dB`**, and fricative-band error remains low at **`-18.84 dB`**.

Switching to `W4A4` collapses faint fricatives inside 15 symmetric activation levels from −7 to +7: activation SQNR plunges to **`8.59 dB`**, reconstructed SI-SDR drops to **`9.89 dB`**, and fricative distortion surges `+16.78 dB` to **`-2.06 dB`**.

> **🎧 In-Place Listening Comparison (Group B · Encoder `W4A8` vs. `W4A4` Fricatives, 16 kHz, Shared Gain `0.9892`)**
>
> - **Safe `W4A8`**: [ch13_encoder_w4a8_fricative_clean.wav](../codes/chapters/ch13/audio/ch13_encoder_w4a8_fricative_clean.wav) (SI-SDR before the playback taper **`24.03 dB`**, kernel `26.57 dB`; fricative error `-15.94 dB`)
> - **Collapsed `W4A4`**: [ch13_encoder_w4a4_fricative_degraded.wav](../codes/chapters/ch13/audio/ch13_encoder_w4a4_fricative_degraded.wav) (SI-SDR plunges to **`8.86 dB`**, fricative error worsens to **`-1.01 dB`**)
> - **Exact Listening Anchors**: Across five noisy (`8 dB` SNR) syllables, focus on the three 95 ms high-frequency fricative onsets at **`0.08–0.18 s`** (5.8 kHz `/s/`), **`1.08–1.18 s`** (5.9 kHz), and **`2.10–2.20 s`** (5.6 kHz)—crisp sibilants under `W4A8` smear into gritty grain noise under `W4A4`.

The practical rule is clear: **keep audio encoders in FP16/BF16, FP8, or dynamic INT8 (`W4A8` with QAT is viable), and avoid `W4A4` or uncalibrated coarse 4-bit PTQ**.

<a name="sec-14-3-4"></a>

### 14.3.4 Subsystem III: The Neural Codec and Vocoder Cliff (Meta `T-Mimi` and `BitTTS`)

The most fragile subsystem of all is the **neural audio codec decoder and vocoder** (HiFi-GAN, BigVGAN, Mimi, Code2Wav) emitting raw 24 kHz waveform samples. Blanket INT4 quantization of the vocoder—even though it represents just 1%–6% of total omni model weights—triggers catastrophic metallic buzzing from four compounding causes:

1. **15-level symmetric discretization erases upper harmonics**: Vocoders have narrow channels without an LLM's billion-parameter redundancy; INT4 leaves only $\{-7, \dots, +7\}$ levels including zero, zeroing small weights that shape upper overtone envelopes.
2. **Transposed-convolution polyphase imbalance and checkerboard aliasing**: Upsampling from $12.5\ \mathrm{Hz}$ to $24{,}000\ \mathrm{Hz}$ ($1920\times$) relies on delicate even/odd polyphase kernel cancellation; 4-bit rounding breaks symmetry and injects periodic checkerboard aliasing near Nyquist.
3. **Phase-error amplification in `Snake` periodic activations**: Modern high-fidelity vocoders like BigVGAN (`arXiv:2206.04658`) model vocal-fold periodicity with:
   $$\mathrm{Snake}_\alpha(x) = x + \frac{1}{\alpha}\sin^2(\alpha x), \qquad \frac{\mathrm{d}}{\mathrm{d}x}\mathrm{Snake}_\alpha(x) = 1 + \sin(2\alpha x) \in [0, 2] \tag{14-13}$$
   Check the amplification numerically: when $\alpha = 5$, even a tiny 4-bit rounding shift $\delta x = 0.05$ rotates the argument by $2\alpha\,\delta x = 0.5\ \mathrm{rad}$ (nearly $30^\circ$), modulating $\sin(2\alpha x)$ into harsh second-harmonic spurs and metallic whistling. Its second derivative $\frac{\mathrm{d}^2}{\mathrm{d}x^2}\mathrm{Snake}_\alpha(x) = 2\alpha\cos(2\alpha x)$ grows linearly with $\alpha$, exciting second-harmonic spurs proportional to $\alpha\,\delta x^2$ via the quadratic Taylor term.
4. **GAN thin-manifold derailment**: Generators shaped by multi-period and multi-resolution discriminators inhabit an ultra-thin natural-waveform manifold; 4-bit PTQ perturbations knock outputs off-manifold into broadband hiss or hard clipping.

Meta’s **T-Mimi** (Wu et al., `arXiv:2601.20094`) uses 12 causal Transformer layers ($T_1 \dots T_{12}$) and a linear waveform projection $L$. The authors measured reconstruction on 100 random speech samples. [Table 2](https://arxiv.org/pdf/2601.20094v1#page=4) compares quantization settings at 50k steps. The end of §4.2.2 reports PESQ after full training. Table 3 reports phone latency and storage. The sampling seed is unspecified, so restrict comparisons to this sample. See the [measurement notes](../docs/source-authority.md#english).

| T-Mimi Layer-Wise QAT Configuration | Model Size (MiB / Paper MB) | PESQ-WB ($\uparrow$) | STOI ($\uparrow$) | SI-SDR (dB, $\uparrow$) | Key Engineering Insight |
|---|---|---|---|---|---|
| **Full-precision baseline (FP32, converged)** | 155.6 (163.2) | **3.21** | — | — | Unquantized reference after full training |
| **$T_{1\text{–}12}$ 4-bit + $L$ 4-bit** (50k steps) | 19.5 (20.4) | **2.32** | 0.96 | 15.82 | At 50k steps, 0.42 below all 8-bit and 0.67 below the selected mixed configuration |
| **$T_{1\text{–}12}$ 8-bit + $L$ 8-bit** (50k steps) | 38.9 (40.8) | 2.74 | 0.97 | 18.42 | All 8-bit control at 50k steps |
| **$T_{1\text{–}12}$ 8-bit + $L$ FP32** (50k steps) | 48.0 (50.3) | 2.81 | 0.98 | 18.30 | Restoring head $L$ alone recovers +0.07 PESQ |
| **$T_{1\text{–}11}$ 8-bit + $T_{12}$ FP32 + $L$ FP32** (50k steps) | 56.5 (59.2) | 2.96 | 0.98 | 19.87 | Restoring $T_{12}$ jumps +0.15 PESQ & +1.57 dB SI-SDR |
| **$T_{1\text{–}10}$ 8-bit + $T_{11\text{–}12}$ FP32 + $L$ FP32** (final pick) | **65.5 (68.7, -58%)** | **2.99** (50k) / **3.16** (conv.) | 0.98 (50k) | 19.62 (50k) | After full training, 58% smaller and 0.05 PESQ below FP32. Final STOI and SI-SDR unreported |
| **$T_{1\text{–}9}$ 8-bit + $T_{10\text{–}12}$ FP32 + $L$ FP32** (50k steps) | 74.6 (78.2) | 3.04 | 0.98 | 20.10 | Diminishing returns beyond the final two layers |

**How much audio can the decoder produce per second?** On a Samsung Galaxy S22, T-Mimi averages `4.4 ms` for an `80 ms` chunk, giving $\mathrm{RTF}=4.4/80=0.055$. CNN-Mimi takes `42.1 ms` with window 5 and `18.0 ms` with window 2. Relative to window 5, the speed ratio is $42.1/4.4\approx9.57$. These are mean chunk decoding times. They exclude earlier steps on the path to first audio.

Section 4.2.3 notes that the CNN-Mimi baseline lacked the same quantization-aware training because of library limitations. Architecture, precision and implementation can all affect this speed ratio. To isolate the operator change, match precision, input duration, thread count and device temperature before timing both variants.

Kawamura et al. applied 1.58-bit ternary QAT and weight indexing to a modified JETS system in **`BitTTS`** (`arXiv:2506.03515`, Table 1). Quantizing both the acoustic model and vocoder reduced storage from `25.66 MB` to **`4.39 MB`**, about 83%. In the same naturalness test, MOS fell from $3.75 \pm 0.09$ to $3.09 \pm 0.11$. A separate 32-bit model with fewer channels occupied `12.78 MB` and scored $1.20 \pm 0.04$.

> **🎧 In-Place Listening Comparison (Group A · 2.56 s Multi-Syllable Synthetic Speech WAV, 16 kHz, Shared Gain `1.0482` — Distinct Signal Scope from Paper 24 kHz Utterances and `E14-10` 0.512 s Toy Kernel)**
>
> - **Clean FP32 Reference**: [ch13_ref_fp32_speech.wav](../codes/chapters/ch13/audio/ch13_ref_fp32_speech.wav) (crisp fundamental harmonics and 4.3–5.7 kHz fricatives)
> - **Simulated hybrid (Inner INT8 + Tail FP32)**: [ch13_vocoder_mixed_int8_fp32tail.wav](../codes/chapters/ch13/audio/ch13_vocoder_mixed_int8_fp32tail.wav) (SI-SDR **`38.63 dB`**, HF spurs `-10.66 dB`)
> - **Naive Full-INT4 Vocoder (Counterexample)**: [ch13_vocoder_full_int4_buzz.wav](../codes/chapters/ch13/audio/ch13_vocoder_full_int4_buzz.wav) (SI-SDR plunges to **`10.10 dB`**, HF spurs surge to **`+17.87 dB`**)
> - **Listening test.** Compare the fricative onsets at `0.08–0.18 s` and `1.10–1.20 s`, then listen to the vowel `/o/` at `2.12–2.48 s`. Buzzing that persists through the vowel cannot all come from the original fricatives. All three clips are synthetic probes.
> - **Reproduce the comparison.** In [Lab 6 panel A](../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en), choose the 7B model with the backbone and encoder at INT8. Switch only the vocoder from mixed precision to INT4. Compare estimated concurrency and PESQ at 50k steps. The PESQ difference should be `2.99 − 2.32 = 0.67`.

![Figure 61: Three-Subsystem Heterogeneous Quantization Ablations — LLM Lexical Blindspot, Audio Encoder W4A8/W4A4, and T-Mimi Layer-Wise Mixed-Precision Comparison](../figures_en/fig61_ch12_hetero_quant_tmimi.png)

Read **Figure 61** left to right across the three subsystems—LLM blind spot, encoder activation wall, and dual-axis vocoder cliff:

1. **Panel `(a)` LLM lexical blind spot**: Read the bars against the table above: the 6-bit curated allocation has FLEURS $\Delta\mathrm{chrF}$ `-0.13` and the 7-bit allocation `-0.05`, with both 95% intervals crossing zero, while RAVDESS emotion falls **`-3.71 pp`** at 6 bits (interval excludes zero) and `-1.17 pp` at 7 bits (interval includes zero). Text scores cannot substitute for an emotion probe.
2. **Panel (b) illustrates an encoder sensitivity pattern.** Follow one acoustic condition across precisions and look for regions where coarser quantization might amplify noise effects. `E14-09` computes quantization errors and fricative changes on a synthetic signal. It cannot supply these WER curves. Measure WER with the same transcribed utterances, decoding settings and normalization rules.
3. **Panel (c)** compares 24 kHz PESQ-WB within each stage. FP32 and mixed precision score 3.21 and 3.16 at convergence. All-INT8 and all-INT4 score 2.74 and 2.32 at 50k steps. The right axis shows only three simulated `E14-10` SI-SDR values (16 kHz, 8192 samples), 41.54, 37.33 and 12.45 dB. The FP32 self-comparison is omitted.

This yields our book-wide **Three-Subsystem Heterogeneous Quantization Production Law**:

1. **Thinker LLM Backbone**: Prefer **FP8 / INT8** in the cloud and **AWQ / GPTQ INT4 / `Q4_K_M`** on device, but always run paralinguistic probes whenever emotion or prosody matters.
2. **Talker & Audio Encoder**: Keep **FP16 / BF16 / FP8 / dynamic INT8** (`W4A8` via QAT is acceptable); avoid `W4A4` to protect high-frequency fricatives.
3. **Neural Codec Decoder & Vocoder**: Since they represent only `1%–6%` of omni weights, **default to FP16 / FP32 in production**. Only under tight smartphone RAM budgets adopt the `T-Mimi` pattern (inner 8-bit QAT with the final two layers and linear head locked to FP32).

---

<a name="sec-14-4"></a>

## 14.4 `[★★ Advanced]` Few-Step Flow-Matching Distillation and Dynamic Compute for Long Audio

Even after stage disaggregation and heterogeneous quantization, two major compute walls remain. On the generation side, flow-matching and diffusion acoustic models often need 10–32 integration steps (20–64 network evaluations with CFG), inflating TTFA. On the understanding side, 25–50 Hz long audio reaches 90,000–180,000 tokens per hour, overwhelming $O(S^2)$ prefill compute and KV VRAM.

This section dissects 2025–2026 breakthroughs in **few-step flow-matching distillation (1–4 NFE)** and **dynamic long-audio compute (pruning, merging, and periodic early exit)**.

<a name="sec-14-4-1"></a>

### 14.4.1 Few-Step Flow-Matching and Consistency Distillation (1–4 NFE): Consistency, Shortcut, MeanFlow, and LSD

Following global notation `N2`, continuous flow time is denoted $\tau \in [0, 1]$ ($\tau = 0$ is Gaussian prior $\mathbf{z}_0$, $\tau = 1$ is target latent $\mathbf{z}_1$), with source/destination flow endpoints $\tau_{\mathrm{src}}, \tau_{\mathrm{dst}} \in [0, 1]$, strictly distinct from discrete acoustic frame index $t$.


Chapter 8 showed that standard flow matching learns the **instantaneous tangent velocity** $\mathbf{v}_\theta(\mathbf{z}_\tau, \tau) = \frac{\mathrm{d}\mathbf{z}_\tau}{\mathrm{d}\tau}$ at each point along a trajectory. Imagine the path from noise to a clean Mel spectrogram as a winding mountain road. An Euler solver acts like a blindfolded driver flooring the accelerator straight along the car's current heading.

With tiny steps (16–32 steps), the car hugs the curves up to the summit. Forcing two huge straight jumps launches the car off the cliff—audibly heard as shifted formants and hollow, muffled distortion.

**Few-step distillation shares one unifying principle**: instead of predicting only instantaneous heading, train the network to predict the **average chord velocity from $\tau_{\mathrm{src}}$ straight to $\tau_{\mathrm{dst}}$** or the **direct two-time flow map**.

Experiments `E14-12` and `E14-13` illustrate this on a 2D analytic spiral flow starting at $\mathbf{z}_0 = [-1.2, 0.9]^\top$ around attractor $\mathbf{z}_{\mathrm{tgt}} = [1.0, 0.2]^\top$ ($\omega = 2.4$, radial decay $1.6$, exact endpoint $\mathbf{z}_1^* = [1.2321, -0.2042]^\top$). Terminal Euclidean errors compare as follows:

- **2-step naive Euler**: Error explodes to **`2.99541`**, flying completely off-manifold.
- **16-step Euler / 2-step midpoint (RK2)**: Errors drop to `0.13762` and `0.61617`, with 16-step RK2 hitting `0.007787`—at the cost of 16–32 forward passes.
- **1-step LSD flow map / 2-step MeanFlow average velocity**: Errors drop to **`2.29e-16`** and **`5.55e-17`** (double-precision machine zero) while simultaneously absorbing CFG's $2\times$ pass tax.

Why does 2-step Euler error (`2.99541`) exceed the initial radius (`2.31`)? On this spiral ODE with eigenvalues $-\lambda \pm \mathrm{j}\omega$ ($\lambda=1.6, \omega=2.4$), an exact half-step ($h=0.5$) contracts by $e^{-0.8}=0.449$, whereas Euler's step amplification factor $|1 + h(-\lambda + \mathrm{j}\omega)| = \sqrt{(1-0.8)^2 + 1.2^2} = \mathbf{1.217 > 1}$ expands radius by $1.48\times$ over two steps versus exact $0.202\times$ contraction. Refined steps ($N=16, h=1/16$, factor $0.912 < 1$) restore contraction.

> **🎧 In-Place Listening Comparison (Group C · Few-Step ODE Distillation, 16 kHz, Shared Gain `0.5254`)**
>
> - **16-Step Midpoint ODE Reference**: [ch13_ode_16step_reference.wav](../codes/chapters/ch13/audio/ch13_ode_16step_reference.wav) (crisp formant trajectories across five syllables)
> - **Naive 2-Step Euler (Undistilled Counterexample)**: [ch13_ode_2step_naive_euler_collapse.wav](../codes/chapters/ch13/audio/ch13_ode_2step_naive_euler_collapse.wav) (latent error `4.3203`, SI-SDR collapses to **`-2.74 dB`**)
> - **2-Step MeanFlow / Consistency Distilled**: [ch13_ode_2step_meanflow_clean.wav](../codes/chapters/ch13/audio/ch13_ode_2step_meanflow_clean.wav) (latent error **`0.0`**, SI-SDR **`43.26 dB`**, $8\times$ fewer steps)
> - **Exact Listening Anchors**: Five syllables span `0.08–2.41 s` (`~0.48 s` each). Compare vowel openness on syllables 1 and 3 (`0.08–0.49 s` and `1.04–1.45 s`)—naive 2-step Euler sounds muffled behind a thick blanket, whereas 2-step MeanFlow virtually overlaps the 16-step reference.

#### Unified Derivation of Five Few-Step Distillation Families

Few-step audio flow and diffusion distillation across 2023–2026 forms a five-step progression: consistency mapping → flow straightening with CFG elimination → step-doubling Shortcut → average chord velocity MeanFlow → teacher-free flow-map LSD:

1. **Consistency Models**: Systems such as CoMoSpeech (`2305.06908`) and FlashSpeech (`2404.14700`) learn a self-consistent map $f_\theta(\mathbf{z}_\tau, \tau)$ taking any point along a probability-flow ODE trajectory straight to its endpoint, enforcing cross-time invariance and boundary identity:
   $$f_\theta(\mathbf{z}_\tau, \tau) = f_\theta(\mathbf{z}_{\tau'}, \tau') \quad \forall\,\tau,\tau' \in [0, 1], \qquad f_\theta(\mathbf{z}_1, 1) = \mathbf{z}_1 \tag{14-14}$$
   In practice, boundary identity is enforced via $f_\theta(\mathbf{z}_\tau,\tau) = c_{\mathrm{skip}}(\tau)\mathbf{z}_\tau + c_{\mathrm{out}}(\tau)F_\theta(\mathbf{z}_\tau,\tau)$ with $c_{\mathrm{skip}}(1)=1, c_{\mathrm{out}}(1)=0$, trained against an exponential moving average (EMA) target $\theta^-$. FlashSpeech pairs latent consistency training with adversarial losses to compress zero-shot TTS to **1–2 steps** (~$20\times$ faster than diffusion baselines).
2. **Rectified Flow Straightening & CFG-Elimination Distillation (e.g., VoiceFlow `2309.05027`, ZipVoice `2506.13053`)**: First reflow pairs $(\mathbf{z}_0, \mathbf{z}_1)$ straighten curved paths; then a single-pass student $\mathbf{v}_\phi(\mathbf{z}_\tau, \tau, \mathbf{c}, w_{\mathrm{cfg}})$ distills the teacher's two-pass classifier-free-guided velocity using Rule N5 Form A ($w_{\mathrm{cfg}} \ge 1$, with $w_{\mathrm{cfg}} = 1$ giving unguided conditional flow):
   $$\mathbf{v}_{\mathrm{cfg}}(\mathbf{z}_\tau, \tau, \mathbf{c}) = w_{\mathrm{cfg}}\,\mathbf{v}_{\mathrm{teach}}(\mathbf{z}_\tau, \tau, \mathbf{c}) - (w_{\mathrm{cfg}} - 1)\,\mathbf{v}_{\mathrm{teach}}(\mathbf{z}_\tau, \tau, \varnothing) \tag{14-15}$$
   [ZipVoice Table II](https://arxiv.org/html/2506.13053v3) uses a 3 s prompt to synthesize 10 s of speech. Divide the RTF of F5-TTS (32 NFE) by that of 123M ZipVoice-Distill (4 NFE). On an NVIDIA H20 this gives $0.2958/0.0125\approx23.7$ times. On one Xeon Platinum 8457C thread, the table gives $37.284/1.2202\approx30.56$ times. The accompanying prose reports 32.6 times. We use the tabulated values.
3. **Shortcut Models (Frans et al., `arXiv:2410.12557`)**: Condition the velocity field on both current flow time $\tau$ and step size $\delta$, written $\mathbf{s}_\theta(\mathbf{z}_\tau, \tau, \delta)$. As $\delta \to 0$, it reduces to instantaneous flow matching $\mathbf{v}_\theta$; for finite $\delta > 0$, it enforces a clean **binary step-doubling self-consistency**—the average velocity over $2\delta$ must equal the mean of the velocities on two consecutive $\delta$ steps:
   $$\mathbf{s}_\theta(\mathbf{z}_\tau, \tau, 2\delta) = \frac{1}{2}\Bigl[\mathbf{s}_\theta(\mathbf{z}_\tau, \tau, \delta) + \mathbf{s}_\theta\!\bigl(\mathbf{z}_\tau + \delta\,\mathbf{s}_\theta(\mathbf{z}_\tau, \tau, \delta),\; \tau + \delta,\; \delta\bigr)\Bigr] \tag{14-16}$$
   Experiment `E14-13` verifies an exact residual of **`0.0`** on the analytic flow.
4. **MeanFlow Average-Velocity Identity (Geng et al., `arXiv:2505.13447`)**: Before touching high-dimensional Jacobian-vector products (JVP), **verify the MeanFlow identity by hand on a 1D parabola**: let $z(\tau) = \tau^2$ with instantaneous velocity $v(\tau) = 2\tau$. The exact chord velocity from $\tau_{\mathrm{src}}$ to $\tau_{\mathrm{dst}}$ is $u = (\tau_{\mathrm{dst}}^2 - \tau_{\mathrm{src}}^2)/(\tau_{\mathrm{dst}} - \tau_{\mathrm{src}}) = \tau_{\mathrm{src}} + \tau_{\mathrm{dst}}$, whose total derivative with respect to $\tau_{\mathrm{src}}$ is $\mathrm{d}u/\mathrm{d}\tau_{\mathrm{src}} = 1$. Substituting into the right-hand side yields $v(\tau_{\mathrm{src}}) + (\tau_{\mathrm{dst}} - \tau_{\mathrm{src}})\cdot 1 = 2\tau_{\mathrm{src}} + (\tau_{\mathrm{dst}} - \tau_{\mathrm{src}}) = \tau_{\mathrm{src}} + \tau_{\mathrm{dst}} = u$, matching identically.
   Generalizing under Rule N2 ($\tau = 0$ noise $\to \tau = 1$ data, $\tau_{\mathrm{src}} \le \tau_{\mathrm{dst}}$), define the average velocity anchored at the **lower endpoint** $\mathbf{z}_{\tau_{\mathrm{src}}}$ as $\mathbf{u}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) \triangleq \frac{1}{\tau_{\mathrm{dst}} - \tau_{\mathrm{src}}}\int_{\tau_{\mathrm{src}}}^{\tau_{\mathrm{dst}}}\mathbf{v}(\mathbf{z}_s, s)\,\mathrm{d}s$. Multiplying by $(\tau_{\mathrm{dst}} - \tau_{\mathrm{src}})$ and differentiating totally with respect to $\tau_{\mathrm{src}}$ along the forward flow—product rule on the left, lower-limit Fundamental Theorem of Calculus on the right—yields:
   $$\begin{aligned}
   &{-}\mathbf{u}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) + (\tau_{\mathrm{dst}} - \tau_{\mathrm{src}})\,\frac{\mathrm{d}}{\mathrm{d}\tau_{\mathrm{src}}}\mathbf{u}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) \\
   &\qquad = -\mathbf{v}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}), \\
   &\Longrightarrow\quad \mathbf{u}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) \\
   &\qquad = \mathbf{v}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}) + (\tau_{\mathrm{dst}} - \tau_{\mathrm{src}})\!\left(\frac{\partial \mathbf{u}}{\partial \mathbf{z}}\mathbf{v} + \frac{\partial \mathbf{u}}{\partial \tau_{\mathrm{src}}}\right)
   \end{aligned} \tag{14-17}$$
   Here the spatial term $\frac{\partial\mathbf{u}}{\partial\mathbf{z}}\mathbf{v}$ follows from the ODE characteristic chain rule $\frac{\mathrm{d}\mathbf{z}_{\tau_{\mathrm{src}}}}{\mathrm{d}\tau_{\mathrm{src}}} = \mathbf{v}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}})$. Training applies a stop-gradient $\mathrm{sg}$ to the right-hand target via $\mathcal{L}_{\mathrm{MF}} = \|\mathbf{u}_\theta - \mathrm{sg}[\mathbf{v} + (\tau_{\mathrm{dst}}-\tau_{\mathrm{src}})\{\frac{\partial\mathbf{u}_\theta}{\partial\mathbf{z}}\mathbf{v} + \frac{\partial\mathbf{u}_\theta}{\partial\tau_{\mathrm{src}}}\}]\|_2^2$ so gradients never backpropagate through the JVP. **Degenerate Limit Check**: As $\tau_{\mathrm{dst}} \to \tau_{\mathrm{src}}$, the product term vanishes and Eq. `(14-17)` reduces to instantaneous flow matching $\mathbf{u} = \mathbf{v}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}})$. At inference, one forward step from noise $\mathbf{z}_0$ gives exact data generation $\mathbf{z}_1 = \mathbf{z}_0 + \mathbf{u}_\theta(\mathbf{z}_0, 0, 1)$; under the original paper's reverse upper-endpoint convention, differentiating with respect to $\tau_{\mathrm{dst}}$ flips the sign to `-` and generates backward via $\mathbf{z}_0 = \mathbf{z}_1 - \mathbf{u}_\theta(\mathbf{z}_1, 0, 1)$. Experiment `E14-13` confirms Eq. `(14-17)` via centered differences with residual **`6.36e-11`**.
5. **Average velocity and flow maps.** The spatial Jacobian-vector product $\frac{\partial \mathbf{u}}{\partial \mathbf{z}}\mathbf{v}$ in Eq. `(14-17)` costs memory. `IntMeanFlow` (`2510.07979`) avoids JVPs by integrating teacher velocities. Latent MeanFlow (`2606.18072`) uses JVPs during training and improves one-step waveform RTF by up to `17×` over multistep baselines. The 2B autoregressive `dots.tts` (`2606.07080`) uses CFG-aware MeanFlow distillation. Lagrangian self-distillation (LSD, Boffi et al., `arXiv:2505.18825`) avoids pretrained teachers and spatial derivatives but still differentiates the flow map $\mathbf{X}_{\tau_{\mathrm{src}},\tau_{\mathrm{dst}}}$ with respect to destination time.
   $$\begin{aligned}
   \mathbf{u}_{\mathrm{int}}(\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) &= \frac{1}{\tau_{\mathrm{dst}} - \tau_{\mathrm{src}}}\int_{\tau_{\mathrm{src}}}^{\tau_{\mathrm{dst}}}\mathbf{v}_{\mathrm{teach}}(\mathbf{z}_s, s)\,\mathrm{d}s, \\
   \frac{\partial}{\partial \tau_{\mathrm{dst}}}\mathbf{X}_{\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}}(\mathbf{z}_{\tau_{\mathrm{src}}}) &= \mathbf{v}\!\left(\mathbf{X}_{\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}}(\mathbf{z}_{\tau_{\mathrm{src}}}),\, \tau_{\mathrm{dst}}\right)
   \end{aligned} \tag{14-18}$$
   Kyutai's **CALM** (`arXiv:2509.06926`) and 100M **Pocket-TTS** use LSD to reach **`6×` real time** on 2 M4 CPU cores (detailed in Chapter 17). Related families—`Consistency FM` (`2407.02398`), `Align Your Flow` (`2506.14603`), and distribution matching `DMD2 / DMOSpeech 1 & 2` (`2405.14867`, `2507.14988`)—are summarized below (full configs and scripts in [HB-04](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md)).

| Representative System | Verified Source | Core Few-Step Distillation Mechanism | Target Steps (NFE) | Reported Speedup / Latency |
|---|---|---|---|---|
| **CoMoSpeech / FlashSpeech** | `2305.06908` / `2404.14700` | Consistency distillation / Latent Consistency + adversarial loss | 1–2 steps | `20×–150×` faster than diffusion baselines |
| **Consistency FM / Align Your Flow** | `2407.02398` / `2506.14603` | Straight-flow velocity consistency & continuous-time flow-map distillation | 1–4 steps | Unifies straight flows and continuous-time flow maps |
| **ZipVoice-Distill** | `arXiv:2506.13053` | Zipformer velocity field and CFG distillation | 4 NFE | Against F5-TTS at 32 NFE, about 23.7× on H20 or 30.56× on one Xeon thread (Table II) |
| **DMD2 → DMOSpeech 1 / 2** | `2405.14867` / `2507.14988` | Distribution matching distillation, with GRPO for duration in the second model | 4 student steps normally | [Teacher-guided DMOSpeech 2](https://arxiv.org/html/2507.14988v1) uses about 6–14 teacher steps followed by 2–3 student steps. Time both stages. |
| **IntMeanFlow / Latent MeanFlow** | `2510.07979` / `2606.18072` | JVP-free integral velocity / 1-step codec-latent MeanFlow | **1–3 steps** | IntMeanFlow avoids JVPs. Latent MeanFlow improves RTF by up to **`17×`** over multistep baselines. |
| **CALM / Pocket-TTS** | `2509.06926` / `2505.18825` | Continuous VAE + compact MLP Lagrangian Self-Distillation (LSD) | **1–few steps** | 100M model hits **`6×` real time** and ~`200 ms` TTFA on 2 M4 CPU cores |


![Figure 62: Few-Step Flow-Matching Distillation Quality Retention (1–32 NFE) and Streaming RTF / RTFx Speedup Comparison](../figures_en/fig62_ch12_fewstep_distill_nfe.png)

Read **Figure 62** in three steps—quality retention on the left, real-time threshold on the right, then lock onto the 2–4 NFE production sweet spot:

1. **Panel `(a)` Quality retention (`↖ Fewer steps + high quality`)**: Red dotted `Standard OT-CFM + CFG` needs `16–32 NFE` to cross the near-transparent line (`UTMOS ≈ 4.05` proxy reference) and collapses near ~2.6 at `2 NFE`. By contrast, `IntMeanFlow / Latent MeanFlow` (blue) and `Kyutai LSD` (green) sit right above the near-transparent line inside the green `Production Sweet Spot (2–4 NFE)` with $8\times$ fewer passes.
2. **Panel `(b)` Streaming RTF ledger (`E14-13`, `3.2 ms/NFE ÷ 80 ms hop`)**: The pink region above dashed `RTF = 1.0` is the **non-real-time zone**. Rightmost red bar `16 steps + CFG = 32 NFE` takes `102.4 ms`, yielding $\mathrm{RTF} = \mathbf{1.28} > 1$ (`0.8×` real time, guaranteed stalls). Compressing to `4 NFE` reaches `0.16` (`6.2×`), `2 NFE` reaches **`0.08`** (`12.5×`), and `1 NFE` drops to **`0.04`** (`25.0×`, **`32.0×`** faster than 32 NFE).
3. **Joint trade-off**: Panel `(a)` shows slight 1-NFE softening on complex scenes while panel `(b)` shows `2–4 NFE` already delivers `6×–12×` real-time headroom, making **`2–4 NFE`** the practical production sweet spot.

> **Failure Boundary**: Single-step distillation is sensitive to teacher trajectory curvature and high-frequency stochastic texture. In dense background soundscapes, broadband fricatives, or multi-speaker scenes, 1-step outputs can sound dull or overly smooth; production systems often choose **2–4 steps (2–4 NFE)** as the quality-latency sweet spot.

<a name="sec-14-4-2"></a>

### 14.4.2 Dynamic Token Pruning and Periodic Early Exit for Long Audio: `Triage`, `AudioTETRIS`, `SPAR-K`, and `AudioKV`

Long-form understanding, meeting transcription, and full-duplex video calls contain long stretches of silence, sustained vowels, and stationary background noise. Even at 25–50 Hz, one hour of audio produces 90,000–180,000 tokens, overwhelming $O(S^2)$ prefill latency and KV VRAM. In 2026, researchers attacked this bottleneck along two orthogonal axes—the **temporal axis** (cutting sequence length $S$ before prefill and inside decoder layers) and the **depth axis** (pruning active layers $L_{\mathrm{lyr}}$ and shallow KV caches):

1. **Pre-LLM closed-form linear pruning — `Triage` (Park et al., `arXiv:2609.38878`)**: Remarkably, each audio token's aggregated cross-layer attention importance $a_t$ inside the LLM can be predicted accurately by a linear probe on the audio encoder's output vector $\mathbf{h}_t$ *before the LLM even runs*. Fitting one closed-form ridge regression on a tiny unlabeled calibration set drops redundant tokens prior to prefill at keep ratio $\rho_{\mathrm{keep}}$:
    $$\mathbf{w}^* = \bigl(\mathbf{H}^\top \mathbf{H} + \lambda \mathbf{I}\bigr)^{-1}\mathbf{H}^\top \mathbf{a}, \qquad \hat{a}_t = \mathbf{h}_t^\top \mathbf{w}^*, \qquad \Delta \mathrm{FLOP}_{\mathrm{attn}} = 1 - \rho_{\mathrm{keep}}^2 \tag{14-19}$$
    **Reported result.** Triage reports an increase from 22 to 62 minutes for Qwen2.5-Omni-3B. In implementation, $\mathbf{H}$ is augmented with an unpenalized intercept column $[\mathbf{H}, \mathbf{1}]$.

    **Teaching simulation.** `E14-14` retains 79.38% of synthetic importance. At fixed token capacity the estimated window is 22/0.355≈61.97 minutes.

2. **Audio transitions and pruning.** `AudioTETRIS` (`arXiv:2610.13600`) uses changes between adjacent encoder states as an acoustic prior, combines it with decoder attention and selects tokens progressively. Uniform sampling can miss brief consonant bursts. To isolate that risk, Eq. `(14-20)` uses only the sum of distances to the two neighboring frames.
   $$g_t = \bigl\|\mathbf{h}_t - \mathbf{h}_{t-1}\bigr\|_2 + \bigl\|\mathbf{h}_{t+1} - \mathbf{h}_t\bigr\|_2 \tag{14-20}$$
   In Table 1, dropping 75% of Qwen2-Audio-7B audio tokens raises LibriSpeech WER from 4.61% to 8.50% and IEMOCAP accuracy from 55.11% to 55.34%. In a separate simulation of ten bursts across 120 frames (`E14-15`), uniform fourfold striding recovers 30.0% of bursts and 31.62% of transition energy. Keeping the same token count with Eq. `(14-20)` recovers 100.0% and 88.09%, respectively. Query-aware pruning (`AudioScorer` `2610.26258`), regime-aware merge-pruning (`RAMP`), and audiovisual deferred pruning (`A-PACK` `2608.08794`) are detailed in [HB-04](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md).
3. **Early exit and cache budgets.** `SPAR-K` (`arXiv:2603.09215`) exits most speech positions at layer $L_{\mathrm{exit}}$ and runs all $L_{\mathrm{lyr}}$ layers every $P$ positions to limit distribution shift. `AudioKV` (`arXiv:2604.06694`) prioritizes heads identified by ASR alignment statistics and smooths importance scores spectrally. The following equation models early-exit drift and cache size. Its right side simplifies per-head allocation to two retention rates, $\rho_{\mathrm{sh}}$ for shallow layers and $\rho_{\mathrm{dp}}$ for deep layers.
   $$e_t = \begin{cases}
   \kappa_{\mathrm{ref}}\, e_{t-1}, & t \equiv 0 \pmod{P} \text{ (full refresh)}, \\
   \lambda_{\mathrm{kv}}\, e_{t-1} + \delta_{\mathrm{sh}}, & \text{otherwise (exit at } L_{\mathrm{exit}}\text{)},
   \end{cases} \qquad
   \frac{M_{\mathrm{AudioKV}}}{M_{\mathrm{full}}} = \frac{L_{\mathrm{sh}}\rho_{\mathrm{sh}} + (L_{\mathrm{lyr}} - L_{\mathrm{sh}})\rho_{\mathrm{dp}}}{L_{\mathrm{lyr}}} \tag{14-21}$$
   Here $\lambda_{\mathrm{kv}}$ is the per-step drift decay factor, $\delta_{\mathrm{sh}}$ is the shallow-exit drift injection per step, $\kappa_{\mathrm{ref}}$ is the full-refresh residual retention factor, and $L_{\mathrm{sh}}$ is the shallow-layer count. Experiment `E14-16` sets $\lambda_{\mathrm{kv}} = 0.94$, $\delta_{\mathrm{sh}} = 0.06$, and $\kappa_{\mathrm{ref}} = 0.08$ (satisfying $\delta_{\mathrm{sh}}/(1 - \lambda_{\mathrm{kv}}) = 1.0$) and simulates 120 streaming frames on a 32-layer backbone ($L_{\mathrm{exit}} = 16, P = 4$). Naive continuous early exit drifts up to **`0.9994`**, whereas `SPAR-K`'s periodic refresh clamps peak drift to **`0.1815`** (**`5.51×`** lower) while still saving **`37.5%`** layer compute. Pairing this with the two-group budget (25% retention in the first $L_{\mathrm{sh}} = 12$ layers, 60% in the last 20) shrinks a 16K KV cache from `2048.0 MiB` to **`960.0 MiB`** (**`53.12%`** saved).

   Summing the geometric recurrence across $P - 1$ shallow steps before each full refresh gives the exact closed-form peak drift $e_{\mathrm{peak}} = \frac{\delta_{\mathrm{sh}}(1 - \lambda_{\mathrm{kv}}^{P-1})}{(1 - \lambda_{\mathrm{kv}})(1 - \kappa_{\mathrm{ref}}\lambda_{\mathrm{kv}}^{P-1})} = \frac{1 - 0.94^3}{1 - 0.08\times 0.94^3} = \mathbf{0.18147} \approx 0.1815$, far below naive continuous early exit's fixed point $\delta_{\mathrm{sh}}/(1 - \lambda_{\mathrm{kv}}) = 1.0$.

![Figure 63: Temporal Dynamic Token Pruning (AudioTETRIS / Triage) vs. Depth-Axis Periodic Early Exit (SPAR-K)](../figures_en/fig63_ch12_dynamic_token_pruning.png)

Read **Figure 63** in three steps—temporal pruning divergence on the left, depth-axis sawtooth stability on the right, then orthogonal composition:

1. **Figure 63(a)** compares illustrative proxy accuracies at 75% pruning. All curves start at 76.5%. Uniform sampling reaches 48.2% (down 28.3 percentage points), Triage 73.9% (down 2.6 points) and AudioTETRIS 74.8% (down 1.7 points).
2. **Periodic early exit in panel (b).** The `E14-16` recurrence simulates 120 frames, or 9.6 seconds at 12.5 Hz. Continuous early exit reaches roughly `0.999` drift. Running all 32 layers once every $P=4$ frames limits the simulated peak to `0.1815` and saves `37.5%` of layer executions. The savings do not directly predict wall time, and drift scores cannot replace listening tests.
3. **Orthogonal stacking**: Temporal pruning cuts sequence length $S$, depth-axis `SPAR-K` cuts active layers $L_{\mathrm{lyr}}$, and `AudioKV` trims historical KV memory—combining cleanly across understanding and streaming generation.

> **Failure Boundary**: `Triage` is query-agnostic and can prematurely drop quiet background cues referenced by later prompts, where query-aware `AudioScorer` or deferred `A-PACK` pruning is needed. Meanwhile, `AudioTETRIS` transition scores $g_t$ can over-retain impulsive non-speech clicks while starving smooth tonal $f_0$ glides.

---

<a name="sec-14-5"></a>

## 14.5 On-Device and Edge Omni Deployment: Runtime Stacks, Sliding KV Shifts, and Heterogeneous Silicon Realities

Bringing real-time omni voice interaction to laptops, phones, automotive cabins, or browser tabs leaves behind 80 GiB HBM3 racks for 4–16 GiB unified memory, no discrete GPU, and few-watt mobile thermal envelopes.

This section examines on-device omni runtime architecture (using `llama.cpp-omni` as a concrete reference), surveys the edge framework ecosystem, and unpacks real deployment pitfalls on Apple Silicon, Qualcomm Hexagon, and NVIDIA Jetson.

<a name="sec-14-5-1"></a>

### 14.5.1 Dissecting `llama.cpp-omni`: Five-GGUF Splitting, Three-Thread Async Pipelining, and Sliding KV + RoPE Shifting

OpenBMB's **`llama.cpp-omni`** is a pure C++/ggml full-duplex edge omni runtime extending upstream `llama.cpp` (whose core ships the unified **`libmtmd`** audio/vision adapter and `llama-tts` for standard multimodal inference) for MiniCPM-o 4.5. A line-by-line C++ walkthrough of `tools/omni/` lives in Research Handbook [**HB-04**](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md); here we focus on its generalizable architecture and core mathematics:

1. **Five-GGUF modular splitting + standalone Token2Wav**: The monolithic PyTorch checkpoint splits into five independently quantized and scheduled GGUF modules—**VPM** (`SigLIP2` vision encoder + Resampler), **APM** (`Whisper-medium` audio encoder + 16 kHz streaming Mel front-end + audio projector), **LLM** (`Qwen3-8B` backbone selectable as `Q8_0` or `Q4_K_M`), **TTS** (20-layer 768-dim acoustic LM kept in FP16), and **Projector** (2-layer `4096 → 768 → 768` hidden-state bridge MLP). Waveform synthesis runs in a pure C++/ggml CosyVoice2 **Token2Wav** engine combining causal CFM DiT and HiFT over a **28-token sliding window**—25 main tokens plus 3 lookahead tokens, equal to `120.0 ms` algorithmic lookahead at 25 Hz—to emit 24 kHz PCM, directly realizing §14.3's heterogeneous quantization law.
2. **Three-thread asynchronous pipeline**: Three parallel threads decouple execution—`llm_thread` ingests real-time AV embeddings and streams text plus hidden states, `tts_thread` reads projected states and batches every 25 acoustic tokens, and `t2w_thread` asynchronously synthesizes 25-token chunks into waveforms, linked via a mutex/condition-variable thread-safe `text_queue` and an atomic `break_event` barge-in signal. With per-turn stage times $T_{\mathrm{LLM}}, T_{\mathrm{TTS}}, T_{\mathrm{T2W}}$, serial latency and pipelined throughput gain satisfy:
   $$T_{\mathrm{serial}} = T_{\mathrm{LLM}} + T_{\mathrm{TTS}} + T_{\mathrm{T2W}}, \qquad T_{\mathrm{pipe}} = \max\!\bigl(T_{\mathrm{LLM}},\, T_{\mathrm{TTS}},\, T_{\mathrm{T2W}}\bigr), \qquad G_{\mathrm{pipe}} = \frac{T_{\mathrm{serial}}}{T_{\mathrm{pipe}}} \tag{14-22}$$
3. **CoreML Apple Neural Engine (ANE) heterogeneous offload**: On macOS and iOS, the FP16 visual VPM + Resampler compiles to `.mlmodelc` and runs on the low-power ANE, leaving bandwidth-hungry LLM, TTS, and Token2Wav workloads on the Metal GPU in parallel. Measured end-to-end latency for the full 9B omni stack stays **`< 650 ms` on Apple M4 Max** and **`< 550 ms` on RTX 4090**. On a single RTX 4090, INT4 lifts MiniCPM-o 4.5 LLM throughput from `154.3 tok/s` (BF16) to `212.3 tok/s` while keeping full runtime RAM under `12 GiB`.

#### Sliding-Window KV Eviction Hysteresis and RoPE Suffix Position Shifting (8-Slot Walkthrough + Exact Proof)

During multi-ten-minute on-device full-duplex calls, unbounded KV growth quickly exhausts consumer RAM. Conversely, evicting one token on every incoming step triggers constant cache compaction jitter. `llama.cpp-omni` resolves this with **dual-watermark hysteresis eviction + unit-level pruning + RoPE suffix left-shifting**: permanently pin the first $N_{\mathrm{keep}}$ system-prompt and voice-anchor tokens, and whenever $n_{\mathrm{past}} > H_{\mathrm{hi}} = 4000$, drop whole oldest 1-second units ($N_{\mathrm{disc}}$ tokens total) until $n_{\mathrm{past}} \le H_{\mathrm{lo}} = 3500$.

**See why RoPE suffix left-shifting is mandatory on an 8-slot mini-cache**: Pin system anchors `[0, 1]` ($N_{\mathrm{keep}} = 2$) with slots `[0..7]` occupied. Evict the oldest 3 non-system tokens `[2, 3, 4]` ($N_{\mathrm{disc}} = 3$), compact surviving suffix `[5, 6, 7]` into physical slots `[2, 3, 4]`, and append incoming query `m = 8` at compacted index `m' = 8 - 3 = 5`:

| Cache State Comparison | Original Tokens in Slots `[0..4]` | RoPE Index Carried by Token `6` | Relative Distance (`m'` vs. Token `6`) | Geometric Consequence |
|---|---|---|---|---|
| **Before eviction (8 slots)** | `0, 1, 2, 3, 4, 5, 6, 7` | `n = 6` (query `m = 8`) | `m - n = 8 - 6 = +2` | Valid causal past, 2 steps back |
| **Unshifted RoPE (bug)** | `0, 1, 5, 6, 7` | **Stuck at old `n = 6`** | **`m' - n = 5 - 6 = -1`** | **Sign flips to "future" — phase collapse** |
| **Suffix left-shift `-3` (correct)** | `0, 1, 5, 6, 7` | **Shifted to `n' = 6 - 3 = 3`** | **`m' - n' = 5 - 3 = +2`** | **Exact relative distance preserved** |

Turning that 8-slot table into an exact proof: by 2D rotation orthogonality $\mathbf{R}(\theta_1)^\top \mathbf{R}(\theta_2) = \mathbf{R}(\theta_2 - \theta_1)$ (Chapter 0 §0.2.5), left-multiplying every surviving suffix key by inverse rotation $\mathbf{R}(-N_{\mathrm{disc}})$ via `llama_memory_seq_add(..., -N_disc)` (legacy alias `kv_cache_seq_add`) preserves exact attention dot products between shifted query $m' = m - N_{\mathrm{disc}}$ and shifted key $n' = n - N_{\mathrm{disc}}$:

$$\begin{aligned}
\bigl\langle \mathbf{R}(m - N_{\mathrm{disc}})\mathbf{q},\; \mathbf{R}(n - N_{\mathrm{disc}})\mathbf{k} \bigr\rangle
&= \mathbf{q}^\top \mathbf{R}(m - N_{\mathrm{disc}})^\top \mathbf{R}(n - N_{\mathrm{disc}})\,\mathbf{k} \\
&= \mathbf{q}^\top \mathbf{R}\bigl((n - N_{\mathrm{disc}}) - (m - N_{\mathrm{disc}})\bigr)\mathbf{k} \\
&= \mathbf{q}^\top \mathbf{R}(n - m)\,\mathbf{k} = \bigl\langle \mathbf{R}(m)\mathbf{q},\; \mathbf{R}(n)\mathbf{k} \bigr\rangle
\end{aligned} \tag{14-23}$$

**Numerical Verification (`E14-17`)**: Feeding 45 real-time 1-second multimodal units (100 tokens each) into a sliding window ($N_{\mathrm{keep}} = 256, H_{\mathrm{hi}} = 4000, H_{\mathrm{lo}} = 3500$) triggers exactly **2 hysteresis evictions**, discards `1200` expired tokens, and settles at $n_{\mathrm{past}} = \mathbf{3556}$ safely inside the window.

Testing 64-dim random vectors at $m = 3850, n = 3610, N_{\mathrm{disc}} = 600$ confirms that Eq. `(14-23)` suffix left-shifting preserves dot products to **`4.09e-13`** (machine precision). Omitting the shift creates a **`2.6508`** phase-hole distortion, triggering babbling or repetition loops in long calls.

![Figure 127: llama.cpp-omni Three-Thread Async Pipeline Gantt Chart and 4000/3500 Dual-Watermark Sliding KV + RoPE Position Shift](../figures_en/fig127_concept_llamacpp_omni_sliding_kv.png)

Read **Figure 127** in three steps—pipelined cadence on the left, dual-watermark RoPE shift on the right, and heterogeneous bit-widths cross-linked to Figure 126:

1. **Panel `(a)` 3-thread async pipeline & overlapped Gantt**: Top boxes chain `Thread 1 LLM Backbone (240 ms) → Q1 Text → Thread 2 TTS Talker (140 ms) → Q2 Codes → Thread 3 Token2Wav (110 ms)`. Overlapping turns trims serial `490 ms` latency down to steady-state `max = 240 ms` cadence—a **`2.042×`** speedup (`E14-18`), sustaining `< 650 ms` TTFA on M4 Max and `< 550 ms` on RTX 4090 (Figure 127 illustrates mixed-bit `LLM Q4_K_M / Talker Q8 / Vocoder F16`, whereas `llama.cpp-omni`'s default TTS stays FP16; see Figure 126).
2. **Panel `(b)` `4000 / 3500` dual-watermark KV + RoPE shift**: Upon hitting high watermark `4000 tokens`, the engine pins `Sink Anchors [0..63]`, evicts oldest window `[64..563]` (`500` slots), and applies `llama_memory_seq_add(..., -500)` to surviving suffix `[564..3999]`, restoring seamless positions `[64..3499]` plus `+500` free slots. Here `64 / 500` is illustrative, whereas `E14-17` uses $N_{\mathrm{keep}}=256$ and whole-unit `600`-token evictions.
3. **Core design rule**: Hysteresis prevents per-token copying, sink anchors preserve persona, and RoPE left-shifting preserves continuous relative phase—all three are required.

<a name="sec-14-5-2"></a>

### 14.5.2 Mobile, Desktop, and Browser On-Device Selection Decision Card & Ecosystem Anchors

Faced with twenty-plus edge frameworks and compact models, beginners naturally ask: **"Given a MacBook, smartphone, embedded board, or web browser, which stack should I pick first?"** Start with the four-row hardware decision card below (complete framework tables, build flags, and 20+ model specs are archived in [**HB-04**](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md)):

| Target Edge Hardware | Primary On-Device Runtime Stack | Active RAM Ceiling | #1 Engineering Trap to Avoid |
|---|---|---|---|
| **MacBook / Apple Silicon** (16–64 GiB unified RAM) | `llama.cpp-omni` (Metal+ANE), `mlx-audio`, `moshi-mlx`, `whisper.cpp` | 4–12 GiB (9B duplex `<12 GiB`) | **ANE 4-bit fallback**: Apple Neural Engine prefers FP16/INT8; INT4 silently drops back to GPU |
| **Android / iOS phones** | **LiteRT-LM**, **ExecuTorch**, **MNN**, `sherpa-onnx` | Profile by chip, available memory, model and context length | Check where STFT, Mel projection and the backbone actually run. Include device transfers |
| **Raspberry Pi / Jetson Orin / Edge** | `sherpa-onnx` (CPU/edge NPU), `TRT-LLM` (Jetson Orin) | 0.25–8 GiB (Orin Nano `≤4B`) | **Power + VRAM squeeze**: 8 GiB Orin Nano cannot fit 9B omni; drop to `≤4B` quantized |
| **Pure Browser Tab (Zero-Server Privacy)** | **Transformers.js + ONNX Runtime Web + WebGPU** (WASM fallback) | `≤1–2 GiB` (browser tab quota) | **Cold-start weight fetch**: Cache Q8 ONNX models locally in IndexedDB |

Even a single release can ship different artifacts. [LiteRT-LM 0.20.2](https://github.com/google-ai-edge/LiteRT-LM/releases/tag/v0.20.2) fixed a Metal shader compilation issue for Gemma 4 on Apple Silicon in open-source builds. Some prebuilt packages already included the fix in 0.20.1. Record the device, backend and installation source. Check operator placement before interpreting latency.

- **Smartphone native multimodal benchmarks**: **Gemma 3n** (E2B/E4B) uses MatFormer and Per-Layer Embedding (PLE) offload to stay in `1.5–3.0 GiB` active RAM (`E14-18` audits E4B at `2.726 GiB`); fully **Apache-2.0 Gemma 4** (`arXiv:2607.02770`) has a vital modality boundary—only `E2B`, `E4B`, and `12B Unified` support native audio (`26B-A4B / 31B` are vision+text only).
- **Ultra-lightweight offline TTS anchors**: **Kokoro-82M** (Apache-2.0, runs 24 kHz in browser WebGPU), **Kyutai Pocket-TTS** (100M continuous CALM+LSD, `6×` real time / `~200 ms` TTFA on 2 M4 CPU cores), **Supertonic-3** (`2503.23108`, 99M G2P-free flow matching, `167×` real time on M4 Pro), and **KittenTTS v2** (7M Pico in `38–48 MiB`).
- **Ultra-lightweight offline ASR & SFX anchors**: **Moonshine Tiny** (27M, ditching Whisper's 30 s zero-padding for `~50 ms` TTFT), **SenseVoice-Small** (234M, `299×–382× RTFx` on Apple ANE/GPU), **Parakeet-TDT-0.6B** (160 ms streaming), plus mobile sound generators **Stable Audio Open Small** (341M) and **Liquid AI LFM2/3-Audio**.
- **Cross-platform voice toolkits**: **`whisper.cpp`**, **`faster-whisper`** (CTranslate2 INT8), **`sherpa-onnx`** (12+ language bindings and edge NPUs), and **Alibaba MNN** (running Qwen2.5/3-Omni natively on smartphones).

> **Four-Layer Edge & Serving Commercial License Warnings (Full `L01–L25` Audit in [Chapter 15 §15.5](15_evaluation-benchmarks-selection.md#sec-15-5) & [`HB-06 §3.3`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md))**
>
> - **`Higgs Audio v2 / v3` (`L16`)**: v2 Community License caps commercial use at `≤100k` AAU alongside Llama 3 terms; v3 weights are Research & Non-Commercial (with an attribution-only Creator Use Grant), so commercial APIs or embedded products require a paid license.
> - **`KittenTTS v2` & `Supertonic-3` (`L22`)**: Despite Apache-2.0 and MIT code, `KittenTTS v2` weights carry the **Stellon Labs Community License** and `Supertonic-3` weights carry use-restricted **BigScience Open RAIL-M**.
> - **`Kyutai Pocket-TTS` (`L22` / `L13`)**: MIT code with **gated `CC-BY-4.0`** weights—requires `HF_TOKEN` acceptance and attribution, yet remains commercially usable (not NC).
> - **`Liquid AI LFM2 / 3-Audio` (`L15`) & `Stable Audio Open Small` (`L17`)**: Both enforce strict revenue ceilings—`LFM Open License v1.0` allows free commercial use only up to **`≤$10M USD`** annual revenue, while Stability AI Community License caps free commercial use at **`<$1M ARR`**.

<a name="sec-14-5-3"></a>

### 14.5.3 Heterogeneous Edge Silicon Deployment Realities and Engineering Constraints

Edge deployment succeeds or fails on hardware-algorithm alignment. The table below summarizes real bottlenecks and mitigations across the three primary edge accelerator platforms:

| Edge Hardware Platform | Primary Software Stack | Core Audio / Omni Strengths | Real Bottlenecks & Frequent Engineering Traps |
|---|---|---|---|
| **Apple Silicon** (M/A-series Metal + ANE) | `MLX`, `llama.cpp` (Metal), CoreML, Rust Candle | Zero-copy unified memory removes inter-stage transfer stalls; ultra-low-power ANE excels at always-on VAD / ASR / ViT offload | **ANE 4-bit fallback trap**: Apple Neural Engine strongly prefers FP16 / INT8, so **INT4 weights often silently fall back to Metal GPU**; CoreML requires static or bucketed shapes |
| **Qualcomm Hexagon NPU** (Snapdragon mobile/PC) | Qualcomm QNN SDK (HTP), LiteRT, ExecuTorch QNN Delegate | HMX matrix engine delivers high efficiency (TOPS/W) for INT8 and W8A16 Conformer/USM encoders and quantized LLM decode | **Missing DSP front-end ops**: STFT and Mel filterbanks often lack native NPU kernels and must heterogeneously fall back to CPU; omni pipelines need manual subgraph partitioning and static shape alignment |
| **NVIDIA Jetson Orin** (Nano / NX / AGX) | JetPack, TensorRT, TensorRT-LLM, Triton | Cloud-identical CUDA / TensorRT toolchain supporting dynamic shapes, FP16/INT8/FP8, and on-GPU spectral front-ends | High power envelope (7–60 W vs. 2–5 W phone NPU); Orin Nano 8 GiB caps models at $\le 4\mathrm{B}$ quantized (e.g., Gemma 3n E4B), while full 7B–9B omni needs AGX Orin (32/64 GiB) |

![Figure 64: On-Device and Edge Omni Deployment Memory vs. Latency Landscape and llama.cpp-omni Dual-Watermark Sliding KV Sawtooth Control](../figures_en/fig64_ch12_edge_llamacpp_ram_latency.png)

Read **Figure 64** in three steps—pick your hardware tier on the left, track sawtooth KV stability on the right, then align token-rate assumptions across chapters:

1. **Panel `(a)` Memory vs. latency landscape (`↙ Lighter & faster`)**: Three vertical walls mark real device limits (`Mobile 4 GiB Line`, `Orin Nano 8 GiB`, `Edge 16 GiB Line`). Bottom-left sits `T-Mimi` (`0.064 GiB` / `65.5 MiB`, `4.4 ms` on S22 CPU) and `Pocket-TTS` (`0.25 GiB`, `200 ms`); mid-tier `2.2–3.1 GiB` holds smartphone omni `Gemma 3n` (`260 ms` end-to-end) and `Gemma 4` (`290 ms`; note Chapter 15's scenario table cites single-chunk E2B `49–55 ms` latency); right-hand `9.8–10.6 GiB` anchors desktop 9B duplex `llama.cpp-omni` (`RTX 4090 520 ms` / `M4 Max 620 ms`).
2. **Panel `(b)` `llama.cpp-omni` dual-watermark sawtooth control**: Over 600 s (10 minutes) of continuous call, red dashed un-evicted KV rockets past `10,000 tokens` to OOM. Green solid dual-watermark control evicts `500` slots and left-shifts RoPE every time resident KV hits **`4000 tok`**, dropping cleanly to **`3500 tok`** for indefinite sessions.
3. **Token-rate scope note**: Panel `(b)` simulates audio-only streaming (~`17 tok/s`, first eviction around `220 s`). When `E14-17` streams full 1-second multimodal units (64 vision + 25 audio + 11 text = `100 tok/s`), the identical `4000 → 3500` sawtooth triggers after just `38 s`—same mechanism, $6\times$ tighter period.

For runnable end-to-end quantized serving recipes—covering `vLLM-Omni` FP8 with Prometheus TTFA alerts, `SGLang-Omni` RadixAttention FP8, `llama.cpp-omni` 5-GGUF, and `sherpa-onnx` CPU fallback—proceed to Layer-2 Capstone [**Handbook 07 (HB-07), Workshop 2 §3.4**](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md).

<a id="omni-mini-9a"></a>

> **🔧 Omni-Mini Zero-GPU Station 9a / 9 (Day 13 · Hop-Normalized Streaming RTF & Heterogeneous Quantization)**
> Building on [Station 8b](13_audio-reinforcement-learning.md#omni-mini-8b), budget VRAM and bit-widths in [Browser Lab 06](../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en), then enforce hop-normalized streaming `RTF` ($T_{\mathrm{step}} / D_{\mathrm{hop}}$) and three-subsystem SQNR protections (`ch13`).
>
> - **Verify reference oracle**: `python3 -m codes.chapters.ch13.chapter13_experiments --exercise E14-04` and `--exercise E14-07`
> - **Zero-leakage student workspace**: Complete `todo_e13_04_hop_normalized_rtf` and `todo_e13_07_hetero_quant_sqnr` in `codes/chapters/ch13/student/stubs.py`, then check with `--mode student --check-student`.
> - **Final stop**: Proceed to [Chapter 15 · Station 9b](15_evaluation-benchmarks-selection.md#omni-mini-9b) for evaluation red-line verification and four-layer commercial license sign-off.

---

<a name="sec-14-6"></a>

## 14.6 Failure Boundaries, 8 Deterministic Listening Audios, and 18 Zero-GPU Exercises (E14-01 – E14-18)

<a name="sec-14-6-1"></a>

### 14.6.1 Chapter-Wide Failure-Boundary Ledger

The table below condenses each engineering module in this chapter into a one-sentence falsifiable failure boundary and its concrete engineering remedy:

| Mechanism Module | Valid Operating Premise | One-Sentence Falsifiable Failure Boundary | Engineering Remedy / Alternative |
|---|---|---|---|
| **Roofline BW Cap & Mean $\overline{\mathrm{RTF}}$ Gate** | Steady-state load with CUDA Graphs enabled and headroom in VRAM | Average $\mathrm{RTF} < 1$ (e.g., `0.91`) still triggers consecutive playback stalls on a single scheduling spike; tracking $\mathrm{TTFB}$ alone is fooled by 44-byte WAV headers by hundreds of ms | Enforce p95/p99 $\mathrm{TTFA}$, $\mathrm{ICL}$ jitter, and zero-stall $\mathrm{Goodput}_{\mathrm{SLO}}$ gates, sizing to $\min(C_{\max}^{\mathrm{BW}}, C_{\max}^{\mathrm{VRAM}})$ |
| **Serial Single-GPU Co-Location or Imbalanced SM Split** | Ultra-low concurrency ($C = 1\text{–}2$) lab tests | Serial LM + vocoder sharing halves p99 goodput under HoL blocking at high concurrency; starving the Codec partition (e.g., `116/16 SM`) triggers vocoder starvation | Use `vLLM-Omni` / `SGLang-Omni` cross-GPU disaggregation for large clusters; use `VoxServe` balanced SM splits (e.g., `100/32 SM`) + full-GPU urgent preemption on single GPUs |
| **Uniform low precision with text-only acceptance** | Text tests probe only part of the system | Emotion accuracy fell by `3.71` percentage points in the 6-bit backbone experiment. At 50k steps, all 4-bit and mixed T-Mimi scored `2.32` and `2.99` PESQ | Test paralinguistics, tone, fricatives and waveform distortion. Match training stages before comparing decoders |
| **Aggressive 1-Step Distillation & Naive Early Exit** | Straight flows and short steady-state utterances | Undistilled 2-step Euler flies off curved flows; unrefreshed text-style early exit snowballs autoregressive speech KV drift | Target the 2–4 NFE sweet spot with MeanFlow / `IntMeanFlow` / Shortcut / LSD; pair early exit with `SPAR-K` periodic full refresh and `Triage` / `AudioTETRIS` pruning |
| **Unshifted Sliding KV & Blind ANE 4-bit Offload** | Very short single-turn prompts or pure CPU/Metal runs | Evicting old KV blocks without $-N_{\mathrm{disc}}$ suffix shifting creates a RoPE phase hole causing repetition collapse; INT4 workloads assigned to Apple ANE can silently fall back to the GPU | Use `4000/3500` hysteresis eviction + synchronized RoPE suffix left-shift; keep ANE offloads in FP16/INT8 and explicitly partition STFT/Mel off Qualcomm NPU |

<a name="sec-14-6-2"></a>

### 14.6.2 Master Inventory of Eight Deterministic Zero-GPU Listening Audios (Shared-Gain Verified)

All 8 deterministic 16 kHz mono WAV files (2.56 s each) are embedded in place within their principle subsections (§14.3.3, §14.3.4, §14.4.1) and synthesized by [`generate_ch13_audio.py`](../codes/chapters/ch13/examples/generate_ch13_audio.py) using pure-NumPy kernels. Each comparison group shares one fixed export gain with SHA-256 digests locked in [`MANIFEST.json`](../codes/chapters/ch13/audio/MANIFEST.json). **Lower your device volume before listening**:

| Group & In-Text Section | Listening Audio Link (16 kHz / 2.56 s) | RMS / Peak (dBFS) | One-Line Audible Cue & Core Metrics |
|---|---|---|---|
| **Group A · §14.3.4** (gain `1.0482`) | [ch13_ref_fp32_speech.wav](../codes/chapters/ch13/audio/ch13_ref_fp32_speech.wav) | $-14.836$ / $-2.445$ | Clean FP32 baseline: crisp harmonics & 4.3–5.7 kHz fricatives |
| **Group A · §14.3.4** (gain `1.0482`) | [ch13_vocoder_mixed_int8_fp32tail.wav](../codes/chapters/ch13/audio/ch13_vocoder_mixed_int8_fp32tail.wav) | $-14.824$ / $-2.414$ | Simulated INT8 with FP32 tail, SI-SDR `38.63 dB` |
| **Group A · §14.3.4** (gain `1.0482`) | [ch13_vocoder_full_int4_buzz.wav](../codes/chapters/ch13/audio/ch13_vocoder_full_int4_buzz.wav) | $-14.534$ / $-1.412$ | Full-INT4 vocoder: SI-SDR `10.10 dB`, metallic buzz `+17.87 dB` |
| **Group B · §14.3.3** (gain `0.9892`) | [ch13_encoder_w4a8_fricative_clean.wav](../codes/chapters/ch13/audio/ch13_encoder_w4a8_fricative_clean.wav) | $-15.586$ / $-1.625$ | Encoder `W4A8` (8 dB SNR): SI-SDR `24.03 dB`, clear fricatives |
| **Group B · §14.3.3** (gain `0.9892`) | [ch13_encoder_w4a4_fricative_degraded.wav](../codes/chapters/ch13/audio/ch13_encoder_w4a4_fricative_degraded.wav) | $-15.809$ / $-1.412$ | Encoder `W4A4`: SI-SDR `8.86 dB`, smeared grainy sibilants |
| **Group C · §14.4.1** (gain `0.5254`) | [ch13_ode_16step_reference.wav](../codes/chapters/ch13/audio/ch13_ode_16step_reference.wav) | $-15.437$ / $-4.804$ | 16-step midpoint ODE reference: clean 5-syllable formants |
| **Group C · §14.4.1** (gain `0.5254`) | [ch13_ode_2step_naive_euler_collapse.wav](../codes/chapters/ch13/audio/ch13_ode_2step_naive_euler_collapse.wav) | $-11.355$ / $-1.412$ | Naive 2-step Euler: SI-SDR `-2.74 dB`, muffled collapsed tone |
| **Group C · §14.4.1** (gain `0.5254`) | [ch13_ode_2step_meanflow_clean.wav](../codes/chapters/ch13/audio/ch13_ode_2step_meanflow_clean.wav) | $-15.424$ / $-4.829$ | 2-step MeanFlow: SI-SDR `43.26 dB`, clean in $8\times$ fewer steps |

<a name="sec-14-6-3"></a>

### 14.6.3 Eighteen Zero-GPU Exercises (E14-01 – E14-18)

All 18 deterministic pure-NumPy, zero-GPU exercises run through [`chapter13_experiments.py`](../codes/chapters/ch13/chapter13_experiments.py). Execute the commands below from the repository root to verify all 18 numerical checks and all 8 WAV digests in under `0.5 s`:

```bash
.venv/bin/python -m codes.chapters.ch13.chapter13_experiments --lang en
.venv/bin/python -m codes.chapters.ch13.examples.generate_ch13_audio --check
```

To support progressive self-study while preserving stable cross-chapter anchor IDs, follow the **four-tier exercise roadmap** below (expand the intuition hint first, work the math or run the script, then check the worked solution):

| Exercise Tier | Recommended IDs | Format & Core Learning Goal |
|---|---|---|
| **① Warm-Up Intuition** | [E14-01](#e14-01), [E14-04](#e14-04), [E14-05](#e14-05) | Build paper-and-pencil intuition for Roofline knees, WAV header traps, stall snowballs, and IPC inflation |
| **② Core Paper & Pencil** | [E14-02](#e14-02), [E14-03](#e14-03), [E14-06](#e14-06), [E14-18](#e14-18) | Audit HBM concurrency walls, binary dual-stream VRAM ledgers, VoxServe SM splits, and the 3 GiB edge cap |
| **③ Zero-GPU Counterexamples** | [E14-07](#e14-07), [E14-08](#e14-08), [E14-09](#e14-09), [E14-10](#e14-10), [E14-17](#e14-17) | Reproduce outlier channels, LLM lexical blindspot, encoder W4A4 fricative loss, vocoder INT4 cliff, and RoPE phase holes |
| **④ ★ Advanced & Systems** | [E14-11](#e14-11)–[E14-16](#e14-16) | Master `[★★]` Hessian mixed-precision DP, curved-flow MeanFlow/LSD, Triage/AudioTETRIS, and SPAR-K/AudioKV |

<a id="e14-01"></a>

#### E14-01 `[Warm-Up · Paper & Pencil]`: Prefill vs. Decode Roofline Intensity and H100 Ridge Points

An H100 SXM provides $3.35\ \mathrm{TB/s}$ HBM3 bandwidth with $989\ \mathrm{TFLOPS}$ dense FP16 and $1979\ \mathrm{TFLOPS}$ FP8 peak compute. Using Eqs. `(14-1)` and `(14-2)`, compute both hardware ridge points $I^*$, then evaluate arithmetic intensity, Tensor Core utilization, and regime for a $4096 \times 4096$ FP16 linear projection ($b_w = b_a = 2\ \mathrm{B}$) under single-stream decode ($B=1, S_{\mathrm{step}}=1$), batched decode ($B=32, S_{\mathrm{step}}=1$), and prefill ($B=1, S_{\mathrm{step}}=2048$).

The default companion uses an RTX 4090 and an M4 Max. Keep the same layer shape, but substitute the two H100 peak rates and HBM bandwidth above when computing the ridge points for this exercise.

<details>
<summary>💡 Hint</summary>

1. For ridge point $I^*$, divide peak TFLOPS by TB/s directly—both $10^{12}$ factors cancel cleanly.
2. For a square $d \times d$ layer with $b_w = b_a = 2$, Eq. `(14-2)` simplifies to $I(M) = \frac{M}{1 + 2M/d}$; substitute $M = 1, 32, 2048$ directly.

</details>

<details>
<summary>🔑 Key Step</summary>

- FP16 ridge point: $I_{\mathrm{FP16}}^* = 989 / 3.35 = \mathbf{295.22\ \mathrm{FLOP/B}}$.
- FP8 ridge point: $I_{\mathrm{FP8}}^* = 1979 / 3.35 = \mathbf{590.75\ \mathrm{FLOP/B}}$.

</details>

<details>
<summary>✅ Final Answer</summary>

**Substitute $I(M) = M / (1 + 2M/4096)$ and Utilization $\min(1, I / I_{\mathrm{FP16}}^*)$**:

- $M = 1$: $I = 1 / (1 + 2/4096) = 2048/2049 = \mathbf{0.9995\ \mathrm{FLOP/B}}$, utilization $0.9995 / 295.22 = \mathbf{0.339\%}$ (deeply memory-bound).
- $M = 32$: $I = 32 / (1 + 64/4096) = 32 / 1.015625 = \mathbf{31.508\ \mathrm{FLOP/B}}$, utilization $31.508 / 295.22 = \mathbf{10.67\%}$ (still memory-bound).
- $M = 2048$: $I = 2048 / (1 + 4096/4096) = \mathbf{1024.0\ \mathrm{FLOP/B}} > 295.22$, utilization $\mathbf{100.0\%}$ (fully compute-bound).

**⚠️ Common Pitfall**: Forgetting that matrix multiplication performs both multiplies and adds ($2 M d_{\mathrm{in}} d_{\mathrm{out}}$ FLOPs), or omitting output activation writes (both $\mathbf{X}$ and $\mathbf{Y}$ move $2Md$ elements).

</details>

<a id="e14-02"></a>

#### E14-02 `[Core · Paper & Pencil]`: HBM3 Bandwidth Concurrency Ceiling on a Single H100

A 32-layer, 8-KV-head ($d_k = 128$) voice backbone runs on one H100 ($3.35\ \mathrm{TB/s}$, effective bandwidth efficiency $\eta_{\mathrm{bw}} = 0.75$). Compute per-token FP16 KV memory, then apply Eq. `(14-3)` over 10-minute audio sessions to calculate $C=1$ step time and pure-bandwidth concurrency cap $C_{\max}^{\mathrm{BW}}$ for:

1. 7.6B dense FP16 ($b_w = 2\ \mathrm{B}$) at $12.5\ \mathrm{Hz}$ ($S = 8192$ tokens);
2. 3.3B active MoE FP8 ($b_w = 1\ \mathrm{B}$, FP8 KV) at $12.5\ \mathrm{Hz}$ ($S = 8192$ tokens);
3. 7.6B dense FP16 under $50\ \mathrm{Hz}$ full-duplex dual-track audio ($S = 60{,}000$ tokens).

<details>
<summary>💡 Hint</summary>

1. Per-token KV across all layers is $2\ (\mathrm{K+V}) \times L \times n_{\mathrm{kv}} \times d_k \times b_{\mathrm{kv}}$; effective HBM bandwidth is $3.35 \times 10^{12} \times 0.75 = 2.5125 \times 10^{12}\ \mathrm{B/s}$.
2. Hop duration is $80\ \mathrm{ms}$ at $12.5\ \mathrm{Hz}$ vs. $20\ \mathrm{ms}$ at $50\ \mathrm{Hz}$; subtract $W_{\mathrm{bytes}}$ from per-step transfer budget $\eta_{\mathrm{bw}} B_{\mathrm{HBM}} / f_r$ and divide by per-stream KV.

</details>

<details>
<summary>🔑 Key Step</summary>

- FP16 per-token KV: $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\ \mathrm{B} = \mathbf{128.0\ \mathrm{KiB}}$ (FP8 halves to $64.0\ \mathrm{KiB}$).
- Effective bandwidth: $B_{\mathrm{eff}} = 3.35 \times 10^{12} \times 0.75 = 2.5125 \times 10^{12}\ \mathrm{B/s}$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Scenario 1 (7.6B FP16 · 12.5 Hz · 8K)**: $W = 15.2\times 10^9\ \mathrm{B}$, stream KV $= 8192\times 131{,}072 = 1.07374\times 10^9\ \mathrm{B}$ ($1.0\ \mathrm{GiB}$). $C=1$ step time $(15.2 + 1.07374)/2512.5 = \mathbf{6.477\ \mathrm{ms}}$; $80\ \mathrm{ms}$ budget is $201.0\times 10^9\ \mathrm{B}$, yielding $C_{\max}^{\mathrm{BW}} = \lfloor(201.0 - 15.2)/1.07374\rfloor = \mathbf{173}$ streams.
- **Scenario 2 (3.3B MoE FP8 · 12.5 Hz · 8K)**: $W = 3.3\times 10^9\ \mathrm{B}$, FP8 stream KV $= 0.53687\times 10^9\ \mathrm{B}$. $C=1$ step time $(3.3 + 0.53687)/2512.5 = \mathbf{1.527\ \mathrm{ms}}$; $C_{\max}^{\mathrm{BW}} = \lfloor(201.0 - 3.3)/0.53687\rfloor = \mathbf{368}$ streams.
- **Scenario 3 (7.6B FP16 · 50 Hz Dual · 60K)**: Stream KV $= 60{,}000\times 131{,}072 = 7.8643\times 10^9\ \mathrm{B}$ ($7.32\ \mathrm{GiB}$); $20\ \mathrm{ms}$ budget is $50.25\times 10^9\ \mathrm{B}$, yielding $C_{\max}^{\mathrm{BW}} = \lfloor(50.25 - 15.2)/7.8643\rfloor = \mathbf{4}$ streams.

**⚠️ Common Pitfall**: Treating `368 streams` as the actual 80 GiB H100 capacity—production sizing must also compute $C_{\max}^{\mathrm{VRAM}}$ and take the smaller bound (§14.1.2 dual ledger).

</details>

<a id="e14-03"></a>

#### E14-03 `[Core · Paper & Pencil]`: Dual-Stream Thinker–Talker Binary Memory Ledger and Context Tax

Using Eq. `(14-4)` strictly in binary `MiB`/`GiB` ($1\ \mathrm{GiB} = 2^{30}\ \mathrm{B}$), audit a single-stream ($B=1$) 9B on-device omni stack: 8B `Q4_K_M` Thinker ($0.56\ \mathrm{B/param}$) plus FP16 Talker (0.35B), Encoder (0.45B), and Vocoder (0.20B) ($2.0\ \mathrm{B/param}$).

Dual-stream KV holds Thinker 36L / 8 KV / $d_k=128$ / $S=8192$ and Talker 20L / 4 KV / $d_k=64$ / $S=2048$ (both FP16), plus $2560\ \mathrm{MiB}$ runtime buffers. Also verify 10-minute audio token counts at $12.5\ \mathrm{Hz}$ simplex, $12.5\ \mathrm{Hz}$ full-duplex, and $50\ \mathrm{Hz}$ simplex.

<details>
<summary>💡 Hint</summary>

1. Multiply decimal parameter counts ($1\mathrm{B} = 10^9$) by bytes/param, then divide by $2^{30} = 1{,}073{,}741{,}824$ to convert into binary `GiB`.
2. Full-duplex dual-track caching stores both user input and system output streams, doubling audio token accumulation.

</details>

<details>
<summary>🔑 Key Step</summary>

- Thinker: $8.0\times 10^9 \times 0.56 / 2^{30} = 4.48\times 10^9 / 2^{30} = \mathbf{4.172\ \mathrm{GiB}}$.
- Talker + Encoder + Vocoder: $(0.35 + 0.45 + 0.20)\times 10^9 \times 2.0 / 2^{30} = \mathbf{1.863\ \mathrm{GiB}}$; the vocoder ($0.373\ \mathrm{GiB}$) is only **`6.17%`** of total weights ($6.035\ \mathrm{GiB}$).

</details>

<details>
<summary>✅ Final Answer</summary>

- Thinker KV: $2 \times 36 \times 8 \times 128 \times 8192 \times 2 / 2^{20} = \mathbf{1152.0\ \mathrm{MiB}}$ ($1.125\ \mathrm{GiB}$, exact $0.0$ error vs. Chapter 0).
- Talker KV: $2 \times 20 \times 4 \times 64 \times 2048 \times 2 / 2^{20} = \mathbf{40.0\ \mathrm{MiB}}$ ($0.039\ \mathrm{GiB}$).
- Total runtime VRAM: $6.035 + 1.125 + 0.039 + 2560/1024 = \mathbf{9.699\ \mathrm{GiB}}$, comfortably inside a 12 GiB device budget.

$12.5\ \mathrm{Hz}$ simplex $\mathbf{7500}$, $12.5\ \mathrm{Hz}$ full-duplex $\mathbf{15000}$, and $50\ \mathrm{Hz}$ simplex $\mathbf{30000}$.

**⚠️ Common Pitfall**: Mixing decimal `GB` ($10^9$) with binary `GiB` ($2^{30}$) introduces a `7.4%` accounting error—enough to misjudge OOM near a 12 GiB card boundary.

</details>

<a id="e14-04"></a>

#### E14-04 `[Warm-Up · Paper & Pencil]`: Hop-Normalized RTF, WAV Header Trap, and ASG Speculative Decoding

A streaming server flushes a 44-byte WAV header at $14.0\ \mathrm{ms}$ while the first playable PCM sample arrives at $218.0\ \mathrm{ms}$; eight consecutive $D_{\mathrm{hop}} = 80.0\ \mathrm{ms}$ chunks take $[62, 68, 66, 146, 62, 60, 60, 60]\ \mathrm{ms}$. Using Eq. `(14-5)`, compute the header-trap silent gap, mean RTF, RTFx, jitter MAD, and stall counts under $0\ \mathrm{ms}$ vs. $45\ \mathrm{ms}$ jitter buffers.

Also evaluate Eq. `(14-6)` for draft length $K = 4$ and relative draft cost $\gamma = 0.12$ at exact token acceptance ($\alpha = 0.35$) vs. ASG perceptual acceptance ($\alpha = 0.78$).

<details>
<summary>💡 Hint</summary>

1. Accumulate chunk arrival times $t_{\mathrm{arr}, i}$ starting from $t_{\mathrm{arr}, 0} = 218\ \mathrm{ms}$, and compare against playback deadlines $218 + 80i + J_{\mathrm{buf}}$ to count late blocks.
2. Inter-chunk latencies $\mathrm{ICL}_i$ equal the compute times of chunks 1–7 (`[68, 66, 146, 62, 60, 60, 60]`); compute their mean and mean absolute deviation (MAD).

</details>

<details>
<summary>🔑 Key Step</summary>

- Silent header-trap gap: $\mathrm{TTFA} - \mathrm{TTFB} = 218.0 - 14.0 = \mathbf{204.0\ \mathrm{ms}}$.
- Mean chunk compute: $(62+68+66+146+62+60+60+60)/8 = 73.0\ \mathrm{ms}$, giving $\mathrm{RTF} = 73.0/80.0 = \mathbf{0.9125}$ and $\mathrm{RTFx} = \mathbf{1.096\times}$.
- Across the 7 intervals, $\overline{\mathrm{ICL}} = 522/7 = 74.571\ \mathrm{ms}$ and $\mathrm{Jitter}_{\mathrm{MAD}} = \mathbf{20.408\ \mathrm{ms}}$.
- Against the original clock, chunks 3–5 are late by 40, 22 and 2 ms. A player that shifts later deadlines when it pauses stops once for 40 ms. A 40 ms buffer just suffices. At 45 ms both counts are zero with 5 ms to spare.

</details>

<details>
<summary>✅ Final Answer</summary>

Verification cost is $1 + 4 \times 0.12 = 1.48$.

- Exact match ($\alpha = 0.35$): $\mathbb{E}[L_{\mathrm{acc}}] = (1 - 0.35^5)/0.65 = 1.531 \Rightarrow \mathbf{1.034\times}$ speedup.
- ASG perceptual match ($\alpha = 0.78$): $\mathbb{E}[L_{\mathrm{acc}}] = (1 - 0.78^5)/0.22 = 3.233 \Rightarrow \mathbf{2.185\times}$ speedup.

**⚠️ Common Pitfall**: Assuming `max_lateness = 40 ms` implies only `1` stall—chunks 4 and 5 also miss their deadlines while paying down chunk 3's `40 ms` debt.

</details>

<a id="e14-05"></a>

#### E14-05 `[Warm-Up · Paper & Pencil]`: Disaggregated Serving Speedups and Hidden-State IPC Bandwidth

Verify three published serving numbers: `vLLM-Omni` reducing 1×A100 Qwen3-Omni stress-test TTFA from its own unoptimized non-streaming baseline $426{,}078\ \mathrm{ms}$ to $1{,}164\ \mathrm{ms}$, accelerating 1×H200 Qwen3-TTS from offline HF $15{,}513\ \mathrm{ms}$ to $64\ \mathrm{ms}$, and `SGLang-Omni` CUDA-Graph CFM at $\mathrm{RTF} = 0.0513$. Next, apply Eq. `(14-7)` at $B = 32$ streams and $12.5\ \mathrm{Hz}$ to compare IPC bandwidth for 4096-dim FP16 hidden states ($b_h = 2$) vs. 4-byte int32 token IDs.

<details>
<summary>💡 Hint</summary>

1. The hidden-state-to-token-ID bandwidth ratio cancels both $B$ and $f_r$, equaling simply $d_{\mathrm{think}} \cdot b_h / 4$.

</details>

<details>
<summary>🔑 Key Step</summary>

- `vLLM-Omni` Qwen3-Omni TTFA drop: $1 - 1164/426{,}078 = \mathbf{99.73\%}$; Qwen3-TTS speedup: $15{,}513 / 64 = \mathbf{242.39\times}$.
- `SGLang-Omni` inverse real-time factor: $\mathrm{RTFx} = 1 / 0.0513 = \mathbf{19.49\times}$.

</details>

<details>
<summary>✅ Final Answer</summary>

$$\mathrm{BW}_{\mathrm{hid}} = 32 \times 12.5 \times 4096 \times 2 = \mathbf{3.277\ \mathrm{MB/s}}, \qquad \mathrm{BW}_{\mathrm{tok}} = 32 \times 12.5 \times 4 = \mathbf{1.6\ \mathrm{KB/s}}$$

Continuous FP16 hidden states inflate IPC traffic by exactly $4096 \times 2 / 4 = \mathbf{2048.0\times}$ over discrete token IDs.

**⚠️ Common Pitfall**: Dividing network throughput by $1024^2$ instead of $10^6$—by global rule `N7`, bus and network bandwidths strictly use decimal `MB/s` and `KB/s`.

</details>

<a id="e14-06"></a>

#### E14-06 `[Core · Paper & Pencil]`: `VoxServe` Single-GPU 132-SM Spatial Partitioning and Three-Lane SLO Goodput

On a single $S_{\mathrm{tot}} = 132$ SM H100 running SpeechLM plus a neural vocoder, evaluate the `E14-06` analytical model (Eq. `(14-8)`): $R_{\mathrm{LM}}^0 = 58.8\ \mathrm{req/s}$ ($\beta_{\mathrm{LM}} = 0.55$) and $R_{\mathrm{cod}}^0 = 160.0\ \mathrm{req/s}$ ($\beta_{\mathrm{cod}} = 0.82$).

Set host factor $\eta_{\mathrm{host}} = 1.0$ (async) or $0.78$ (sync); under urgent preemption use $\eta_{\mathrm{urg}} = 0.97$ for 90% SLO and multiply by $0.917$ for 99% SLO. Unpartitioned serial (`132/0`) takes baseline $50.0\ \mathrm{req/s} \times 0.84$ at 90% and $\times 0.72$ at 99%. Hand-compute and compare `132/0`, `116/16`, `100/32` (async), and `100/32` (sync).

<details>
<summary>💡 Hint</summary>

1. Compute LM capacity $58.8(S_{\mathrm{LM}}/132)^{0.55}$ and Codec capacity $160.0(S_{\mathrm{cod}}/132)^{0.82}$ separately, take their **minimum** (pipeline bottleneck), then multiply by $\eta_{\mathrm{host}}\cdot \eta_{\mathrm{urg}}$.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Unpartitioned serial (`132/0`)**: $90\% = 50.0 \times 0.84 = \mathbf{42.00\ \mathrm{req/s}}$; $99\% = 42.00 \times 0.72 = \mathbf{30.24\ \mathrm{req/s}}$ (HoL blocking hits p99 hard).
- **Imbalanced split (`116/16`)**: $R_{\mathrm{LM}} = 58.8(116/132)^{0.55} = 54.77$, $R_{\mathrm{cod}} = 160.0(16/132)^{0.82} = 28.35$ (bottleneck); $90\% = 28.35 \times 0.97 = \mathbf{27.50\ \mathrm{req/s}}$ (vocoder starvation).
- **Balanced + async host (`100/32`)**: $R_{\mathrm{LM}} = 50.47$, $R_{\mathrm{cod}} = 50.06$; $90\% = 50.06 \times 0.97 = \mathbf{48.56\ \mathrm{req/s}}$; $99\% = 48.56 \times 0.917 = \mathbf{44.53\ \mathrm{req/s}}$.
- **Balanced + sync host (`100/32`)**: Scaling by $\eta_{\mathrm{host}} = 0.78$ drops goodput to $90\% = \mathbf{37.87\ \mathrm{req/s}}$ and $99\% = \mathbf{34.73\ \mathrm{req/s}}$ (`22%` host-sync loss).

</details>

<details>
<summary>✅ Final Answer</summary>

Balanced partitioning lifts 99% SLO goodput by `47.3%` over unpartitioned serial, matching `arXiv:2602.00269`'s H100 measurement ordering (`48 / 44` balanced, `42` unpartitioned, `34` starved `116/16`, `38 / 30` sync host).

**⚠️ Common Pitfall**: Adding the two partition capacities instead of taking $\min$—serial stage dependency forces the slower partition to cap system goodput.

</details>

<a id="e14-07"></a>

#### E14-07 `[Zero-GPU Lab]`: Symmetric/Asymmetric Uniform Quantization and Per-Channel Outlier Rescue

Run `.venv/bin/python -m codes.chapters.ch13.chapter13_experiments --lang en` to reproduce `E14-07` (seed `1207`) per Eqs. `(14-9)`–`(14-11)` and hand-check the first sinusoid law:

1. Symmetric INT8 and INT4 SQNR on a 4096-sample sinusoid $\sin(7t)$ vs. theory $6.02 B + 1.76\ \mathrm{dB}$;
2. Symmetric vs. asymmetric INT4 SQNR on 2048 positive-skewed ReLU activations $\max(0, \mathcal{N}(0.5, 1))$;
3. Per-tensor vs. per-channel INT4 SQNR on a $32 \times 64$ weight matrix ($\mathcal{N}(0, 0.25^2)$ with channel 0 scaled $12\times$).

<details>
<summary>💡 Hint</summary>

1. Theory predicts $6.02 \times 8 + 1.76 \approx 49.92\ \mathrm{dB}$; dropping 1 bit costs ~$6.02\ \mathrm{dB}$, so dropping 4 bits costs ~$24.1\ \mathrm{dB}$.
2. On non-negative ReLU activations, asymmetric mapping reclaims 1 full wasted bit (~`+6 dB`).

</details>

<details>
<summary>🔑 Key Step</summary>

- 8-bit theory: $6.0206 \times 8 + 1.7609 = \mathbf{49.93\ \mathrm{dB}}$; measured symmetric INT8 is **`49.95 dB`** (`0.02 dB` delta), and symmetric INT4 measures **`25.09 dB`** (~`24.8 dB` drop across 4 bits).

</details>

<details>
<summary>✅ Final Answer</summary>

- **ReLU activations (INT4)**: Symmetric `17.63 dB` → asymmetric affine **`24.31 dB`** (**`+6.68 dB`** gain, matching the ~`6 dB` reclaimed bit).
- **Outlier weights (INT4)**: Per-tensor shared scale collapses to **`7.25 dB`** → per-channel scaling recovers **`18.92 dB`** (**`+11.66 dB`** rescue).

**⚠️ Common Pitfall**: Applying symmetric quantization to non-negative ReLU or Softmax $[0,1]$ tensors, throwing away half the integer codes.

</details>

<a id="e14-08"></a>

#### E14-08 `[Zero-GPU Lab]`: Subsystem I — The LLM Backbone Lexical Blindspot Simulator

Run `chapter13_experiments.py` to reproduce `E14-08` (seed `1208`, `simulate_llm_lexical_blindspot`): construct 500 samples in a 32-dim space where lexical signals lie along high-amplitude axes ($\pm 2.40$), paralinguistic emotion lies in an orthogonal low-energy subspace ($\pm 0.36$), and weights contain two outlier lexical columns (`arXiv:2609.26823`). Compare FP16, 6-bit, and 4-bit coarse quantization on lexical accuracy and emotion accuracy drop. The 6-bit case matches the paper's experiment; the 4-bit case is a toy extrapolation beyond the paper's 6/7-bit scope.

<details>
<summary>💡 Hint</summary>

1. Compare amplitudes to step size $\Delta$: the lexical margin is `2.40 / 0.36 ≈ 6.7×` wider (~`44×` in power), so quantization noise crosses emotion boundaries long before lexical boundaries.

</details>

<details>
<summary>🔑 Key Step</summary>

| Quantization Bit-Width | Lexical Accuracy | Lexical Drop | Paralinguistic Emotion Change |
|---|---:|---:|---:|
| **FP16 baseline** | $100.0\%$ | $0.0\ \mathrm{pp}$ | Baseline $89.0\%$ |
| **6-bit quantized** | $100.0\%$ | $0.0\ \mathrm{pp}$ | Drops **$-3.6\ \mathrm{pp}$** |
| **4-bit quantized** | $100.0\%$ | $0.0\ \mathrm{pp}$ | Collapses **$-34.0\ \mathrm{pp}$** |

</details>

<details>
<summary>✅ Final Answer</summary>

**Mechanism**: Neither 6-bit nor 4-bit step noise can push $\pm 2.40$ lexical coordinates across the zero hyperplane (`0.0 pp` drop), while $\pm 0.36$ emotion subspaces are swamped at 4-bit—losing over one-third of classification accuracy.

**⚠️ Common Pitfall**: Signing off a 4-bit speech LLM solely on LibriSpeech WER or FLEURS chrF while emotional prosody and sarcasm detection have silently failed.

</details>

<a id="e14-09"></a>

#### E14-09 `[Zero-GPU Lab]`: Subsystem II — Audio Encoder `W4A8` vs. `W4A4` High-Frequency Fricative Degradation

Run `chapter13_experiments.py` to reproduce `E14-09` (seed `1209`, `simulate_encoder_w4a8_vs_w4a4`): pass 16 kHz speech containing $4.5$–$6.5\ \mathrm{kHz}$ voiceless fricatives mixed at $8.0\ \mathrm{dB}$ SNR through a 32-point orthonormal encoder. Compare per-channel 4-bit weights with 8-bit activations (`W4A8`) vs. 4-bit activations (`W4A4`) on activation SQNR, reconstructed SI-SDR, and $\ge 3.5\ \mathrm{kHz}$ fricative relative error ($\mathrm{dB}$).

<details>
<summary>💡 Hint</summary>

1. Loud vowels exceed weak fricatives by over 10 dB; squeezing activations into 15 symmetric 4-bit levels dedicates dynamic range to vowels and buries faint fricatives in the noise floor.

</details>

<details>
<summary>🔑 Key Step</summary>

| Audio Encoder Quantization | Activation SQNR ($\uparrow$) | Reconstructed SI-SDR ($\uparrow$) | High-Freq Fricative Error ($\downarrow$) |
|---|---:|---:|---:|
| **`W4A8` (8-bit activations)** | **$26.71\ \mathrm{dB}$** | **$26.57\ \mathrm{dB}$** | **$-18.84\ \mathrm{dB}$** |
| **`W4A4` (4-bit activations)** | $8.59\ \mathrm{dB}$ | $9.89\ \mathrm{dB}$ | $-2.06\ \mathrm{dB}$ |

</details>

<details>
<summary>✅ Final Answer</summary>

**Quantitative Shift**: Dropping activations from 8-bit to 4-bit slashes activation SQNR by `18.12 dB`, crashes SI-SDR by `16.68 dB`, and worsens fricative distortion by **`+16.78 dB`** (matching Listening Group B in §14.3.3).

**⚠️ Common Pitfall**: Enabling full INT4 activations after seeing minimal loss on clean lab speech—consonants disintegrate immediately under realistic `8 dB` background noise.

</details>

<a id="e14-10"></a>

#### E14-10 `[Zero-GPU Lab + Hand Check]`: Subsystem III — Neural Vocoder Full-INT4 Snake Cliff and `T-Mimi` Mixed Precision

Run `chapter13_experiments.py` to reproduce `E14-10` (`simulate_vocoder_quant_cliff`): on a two-channel polyphase upsampling + periodic `Snake` ($\alpha = 5.0$, Eq. `(14-13)`) toy vocoder, compare SI-SDR and $\ge 3.5\ \mathrm{kHz}$ high-frequency buzz across inner INT8 + FP32 tail, uniform INT8, and uniform INT4. Also hand-compute Meta `T-Mimi`'s Galaxy S22 RTF and speedup for $4.4\ \mathrm{ms}$ vs. CNN-Mimi's $42.1\ \mathrm{ms}$ per $80\ \mathrm{ms}$ frame.

<details>
<summary>💡 Hint</summary>

1. Hand-check hardware speed directly: $\mathrm{RTF} = T_{\mathrm{comp}} / D_{\mathrm{hop}} = 4.4 / 80.0$ and speedup $= 42.1 / 4.4$.
2. Inspect `Snake`'s derivative $1 + \sin(2\alpha x)$: phase rounding right before waveform output excites loud high-frequency metallic whistles.

</details>

<details>
<summary>🔑 Key Step</summary>

| Vocoder Precision Policy | Reconstructed SI-SDR ($\uparrow$) | HF Buzz Ratio ($\downarrow$) | Audible Result (Group A) |
|---|---:|---:|---|
| **Inner INT8 + FP32 tail** | **$41.54\ \mathrm{dB}$** | **$-23.19\ \mathrm{dB}$** | Transparent high fidelity |
| **Uniform all-INT8** | $37.33\ \mathrm{dB}$ | — | Mild high-band loss (`-4.21 dB`) |
| **Uniform all-INT4** | $12.45\ \mathrm{dB}$ | **$+6.37\ \mathrm{dB}$** | Metallic spurs overpower speech (`+29.56 dB`) |

</details>

<details>
<summary>✅ Final Answer</summary>

- Real-Time Factor: $\mathrm{RTF} = 4.4 / 80.0 = \mathbf{0.055}$ (~`18.2×` real time).
- Speedup vs. convolutional CNN-Mimi: $42.1 / 4.4 = \mathbf{9.57\times}$.

**⚠️ Common Pitfall**: Dropping the FP32 tail because uniform INT8's `37.33 dB` looks "good enough"—on real 24 kHz sibilants and breathiness, keeping just the final two layers in FP32 recovers `+0.25–+0.42 PESQ` for tiny memory cost.

</details>

<a id="e14-11"></a>

#### E14-11 `[★ Advanced · Zero-GPU Lab]`: Second-Order Hessian Sensitivity and Optimal DP Mixed-Precision Allocation

Run `chapter13_experiments.py` to reproduce `E14-11` (`hessian_mixed_precision_allocator`): a four-layer network (128 params/layer) has diagonal Hessian curvatures $[1, 2, 80, 2000]$ spanning $2000\times$. Under average budget $\bar{B} = 8.0\ \mathrm{bits}$ (sum $\le 32$) and candidate widths $\{4, 8, 16\}$, solve Eq. `(14-12)` via exact dynamic programming and compare total loss perturbation against uniform 8-bit.

<details>
<summary>💡 Hint</summary>

1. Four widths must sum to $\le 32$, and each extra bit cuts layer MSE by $4\times$ (8 extra bits cut MSE by $4^8 = 65{,}536\times$). Upgrading layer 4 (curvature `2000`) from 8 to 16 bits costs 8 bits—funded cleanly by trimming 4 bits each from layers 1 and 2 (curvatures `1` and `2`).

</details>

<details>
<summary>🔑 Key Step</summary>

Of 81 assignments, 32 fit the budget. With 16 bits in the last layer, the first three layers can use `4/4/8, 4/8/4, 8/4/4, 4/4/4`. The losses are 0.408216, 9.890205, 10.037552 and 10.151668 respectively. The first three spend the full budget. The first minimizes loss. Uniform 8-bit is second overall.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Optimal mixed precision `[4, 4, 8, 16]`**: Total second-order loss perturbation equals **`0.408216`**.
- **Uniform 8-bit `[8, 8, 8, 8]`**: Total loss perturbation equals **`0.77091`**.
- At identical model size, Hessian DP lowers perturbation by $0.77091 / 0.408216 = \mathbf{1.89\times}$.

**⚠️ Common Pitfall**: Allocating bits linearly in proportion to curvature—quantization noise decays **exponentially** as $4^{-B}$, justifying heavy bit concentration on high-curvature output layers.

</details>

<a id="e14-12"></a>

#### E14-12 `[★ Advanced · Zero-GPU Lab]`: Curved Spiral Flow ODE Truncation Error (Euler vs. Midpoint)

Run `chapter13_experiments.py` to reproduce `E14-12`: examine the 2D spiral ODE $\mathrm{d}(\mathbf{z} - \mathbf{z}_{\mathrm{tgt}})/\mathrm{d}\tau = (-\lambda\mathbf{I} + \omega\mathbf{J})(\mathbf{z} - \mathbf{z}_{\mathrm{tgt}})$, where $\mathbf{J}$ is the $90^\circ$ skew-symmetric rotation matrix.

With $\omega = 2.4$, $\lambda = 1.6$, $\mathbf{z}_0 = [-1.2, 0.9]^\top$, and $\mathbf{z}_{\mathrm{tgt}} = [1.0, 0.2]^\top$, hand-check the exact $\tau = 1$ endpoint, then compare terminal Euclidean errors of 2-step and 16-step explicit Euler vs. Midpoint (RK2).

<details>
<summary>💡 Hint</summary>

1. Offset $\mathbf{d}_0 = \mathbf{z}_0 - \mathbf{z}_{\mathrm{tgt}} = [-2.2, 0.7]^\top$ shrinks exponentially by $e^{-\lambda\tau}$ while rotating counterclockwise by $\omega\tau$, so $\mathbf{z}(1) = e^{-1.6}\mathbf{R}(2.4)\mathbf{d}_0 + \mathbf{z}_{\mathrm{tgt}}$.

</details>

<details>
<summary>🔑 Key Step</summary>

$e^{-1.6} \approx 0.201897$, $\cos 2.4 \approx -0.73739$, $\sin 2.4 \approx 0.67546$. Rotating $\mathbf{d}_0 = [-2.2, 0.7]^\top$, scaling, and adding $[1.0, 0.2]^\top$ gives $\mathbf{z}(1) = \mathbf{[1.2321, -0.2042]^\top}$.

</details>

<details>
<summary>✅ Final Answer</summary>

| ODE Integrator | 2-Step Error | 16-Step Error | Order & Physical Behavior |
|---|---:|---:|---|
| **Explicit Euler** | **$2.99541$** | $0.13762$ | $O(1/N)$; 2 steps fly off tangent |
| **Midpoint (RK2)** | $0.61617$ | **$0.007787$** | $O(1/N^2)$; tight 16-step fit |

**⚠️ Common Pitfall**: Setting `steps = 2` on an undistilled diffusion or flow-matching checkpoint to save compute—curved velocity fields guarantee catastrophic tangent overshoot.

</details>

<a id="e14-13"></a>

#### E14-13 `[★ Advanced · Lab + Hand Check]`: MeanFlow PDE Identity, Shortcut Consistency, and 1-Step LSD Speedup

Run `chapter13_experiments.py` to reproduce `E14-13`: continuing `E14-12`'s spiral flow, verify MeanFlow's PDE identity `(13-17)` over $(\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) = (0.25, 0.75)$, Shortcut binary self-consistency `(13-16)` at $\delta = 0.5$, and terminal errors for 1-step LSD `(13-18)` and 2-step MeanFlow.

Then **hand-calculate** RTF and speedup at $3.2\ \mathrm{ms}$ per forward pass and $80.0\ \mathrm{ms}$ hop for 16-step + $2\times$ CFG, 2-step distilled, and 1-step LSD.

<details>
<summary>💡 Hint</summary>

1. Use $\mathrm{RTF} = (\mathrm{NFE} \times 3.2)/80.0$; remember 16-step CFG performs both conditional and unconditional forward passes per step ($16 \times 2 = 32$ NFE).
2. Distilled students absorb CFG into a single pass, so 2-step distillation costs exactly `2 NFE`.

</details>

<details>
<summary>🔑 Key Step</summary>

MeanFlow PDE residual is **`6.36e-11`** (centered-difference floor), Shortcut consistency error is exact **`0.0`**, 1-step LSD terminal error is **`2.29e-16`**, and 2-step MeanFlow error is **`5.55e-17`**.

</details>

<details>
<summary>✅ Final Answer</summary>

**Streaming RTF Hand Audit** ($80.0\ \mathrm{ms}$ hop, $3.2\ \mathrm{ms/NFE}$):

| Solver / Distillation Regime | Total NFEs | Chunk Time | Hop RTF ($\downarrow$) | Speedup vs. 16-Step CFG |
|---|---:|---:|---:|---:|
| **16-step OT-CFM + $2\times$ CFG** | $32$ | $102.4\ \mathrm{ms}$ | **$1.280$** (non-RT) | $1.0\times$ |
| **2-step MeanFlow / Shortcut (no CFG)** | $2$ | $6.4\ \mathrm{ms}$ | **$0.080$** | **$16.0\times$** |
| **1-step LSD / Latent MeanFlow** | $1$ | $3.2\ \mathrm{ms}$ | **$0.040$** | **$32.0\times$** |

**⚠️ Common Pitfall**: Forgetting CFG's $2\times$ pass multiplier and miscomputing 16-step CFG as `16 × 3.2 = 51.2 ms` (falsely believing it runs in real time).

</details>

<a id="e14-14"></a>

#### E14-14 `[★ Advanced · Lab + Hand Check]`: `Triage` Pre-Prefill Closed-Form Linear Attention Pruning

Run `chapter13_experiments.py` to reproduce `E14-14` (`triage_closed_form_pruner`): fit closed-form ridge regression `(13-19)` ($\lambda = 0.01$) from 12-dim encoder states (300 calibration, 200 test frames) to synthetic importance scores, retaining only the top $\rho_{\mathrm{keep}} = 35.5\%$ before LLM prefill (baseline window $22.0\ \mathrm{min}$). Check test $R^2$ and retained attention mass, then **hand-calculate** the expanded audio window and quadratic prefill attention FLOP reduction.

<details>
<summary>💡 Hint</summary>

1. Effective window scales inversely with keep ratio ($T_{\mathrm{new}} = T_0 / \rho_{\mathrm{keep}}$), while quadratic self-attention scales with length squared (FLOP savings $= 1 - \rho_{\mathrm{keep}}^2$).

</details>

<details>
<summary>🔑 Key Step</summary>

With seed 1214, draw 12 independent standard normal features. Use synthetic labels $\max(0.05,0.8+1.8x_1-1.1x_2+0.9x_3+0.6x_4+0.15Z)$ with independent standard normal $Z$. Leave the intercept unpenalized. Keeping 71 of 200 frames gives $R^2=0.809$ and retains 79.38% of synthetic mass. Reversing only test labels yields −0.942 and 34.62% with unchanged predictions.

</details>

<details>
<summary>✅ Final Answer</summary>

- Expanded audio window: $22.0 / 0.355 = \mathbf{61.97\ \mathrm{min}}$ (~`2.82×` wider).
- Quadratic prefill self-attention reduction: $1 - 0.355^2 = 1 - 0.1260 = \mathbf{87.4\%}$.

**⚠️ Common Pitfall**: Computing self-attention savings linearly as $1 - 0.355 = 64.5\%$ instead of quadratically ($O(S^2)$).

</details>

<a id="e14-15"></a>

#### E14-15 `[★ Advanced · Zero-GPU Lab]`: `AudioTETRIS` Geometric Transition Pruning vs. Uniform Striding

Run `chapter13_experiments.py` to reproduce `E14-15` (seed `1215`, `audiotetris_transition_pruner`): construct a 120-frame, 8-dim sequence of steady vowel plateaus interrupted by 10 irregularly placed single-frame consonant bursts at indices `[7, 16, 29, 43, 52, 67, 79, 88, 103, 113]`. At $75.0\%$ token elimination (30 frames kept), compare Eq. `(14-20)`'s local geometric jump $g_t = \|\mathbf{h}_t - \mathbf{h}_{t-1}\|_2 + \|\mathbf{h}_{t+1} - \mathbf{h}_t\|_2$ against uniform $4\times$ striding on consonant recall and transition-energy retention.

<details>
<summary>💡 Hint</summary>

1. Uniform $4\times$ striding selects indices `0, 4, 8, 12, ...` (multiples of 4); among the 10 burst indices, only `16, 52, 88` are multiples of 4, fixing recall immediately at `3/10 = 30.0%`.

</details>

<details>
<summary>🔑 Key Step</summary>

| Pruning Strategy at $75\%$ Elimination | Consonant-Burst Recall ($\uparrow$) | Transition Energy Retained ($\uparrow$) |
|---|---:|---:|
| **Local transitions in Eq. (14-20)** | **$100.0\%$** (10/10) | **$88.09\%$** |
| **Uniform $4\times$ striding** | $30.0\%$ (only 16/52/88) | $31.62\%$ |

</details>

<details>
<summary>✅ Final Answer</summary>

**Mechanism**: Adjacent steady vowel frames nearly coincide ($g_t \approx 0$), whereas brief consonant bursts produce sharp spikes in $g_t$, so local transition scoring recovers seven more bursts than uniform striding. The 70 percentage point gain in recall belongs to this example. It does not measure the full `AudioTETRIS` algorithm.

**⚠️ Common Pitfall**: Porting uniform ViT frame subsampling to speech—unlike slow-changing video, intelligibility-critical consonant bursts last only 20–40 ms and are easily stepped over.

</details>

<a id="e14-16"></a>

#### E14-16 `[★ Advanced · Paper & Lab]`: `SPAR-K` Periodic Early Exit and a Layered Cache Compression Example

Evaluate both dynamic mechanisms in Eq. `(14-21)` (cross-check via `chapter13_experiments.py`):

1. Over 120 streaming frames on a 32-layer model exiting at layer $L_{\mathrm{exit}} = 16$ (shallow drift $\delta_{\mathrm{sh}} = 0.06$, coupling $\lambda_{\mathrm{kv}} = 0.94$, refresh reset $\kappa_{\mathrm{ref}} = 0.08$), compare continuous early exit after a full-depth first frame against `SPAR-K` full-depth refresh every $P = 4$ frames on peak drift and layer compute saved;
2. Consider a 32-layer FP16 cache with 8 KV heads, $d_k = 128$ and $S = 16384$. Approximate per-head allocation with two budgets. Keep $25\%$ in the first 12 layers and $60\%$ in the remaining 20. Calculate the resulting memory usage and percentage saved.

<details>
<summary>💡 Hint</summary>

1. Continuous shallow exit follows $e_t = 0.94 e_{t-1} + 0.06$, converging monotonically to fixed point $e_\infty = 0.06/(1 - 0.94) = 1.0$.
2. `SPAR-K` runs half depth on 3 of every 4 frames, saving $(3/4)\times(16/32)$. The two-group model retains $12\times 0.25 + 20\times 0.60$ effective layers.

</details>

<details>
<summary>🔑 Key Step</summary>

- Naive continuous exit approaches fixed point $1.0$, hitting peak drift **`0.9994`** over 120 frames.
- `SPAR-K` ($P = 4$) multiplies drift by $0.08$ every fourth frame, clamping peak drift at **`0.1815`** (**`5.51×`** lower) while saving $(3/4)\times(16/32) = \mathbf{37.5\%}$ of layer compute.

</details>

<details>
<summary>✅ Final Answer</summary>

- One 16K FP16 layer occupies $2\times 8\times 128\times 16{,}384\times 2 / 2^{20} = 64.0\ \mathrm{MiB}$; 32 full layers total $\mathbf{2048.0\ \mathrm{MiB}}$.
- Effective kept layers: $12\times 0.25 + 20\times 0.60 = 15$ → compressed cache is $15 \times 64 = \mathbf{960.0\ \mathrm{MiB}}$, saving $(32 - 15)/32 = \mathbf{53.12\%}$.

**⚠️ Common Pitfall**: Inverting the shallow/deep ratio—shallow audio layers need only local acoustic windows, whereas deep layers carry long-range semantics and speaker identity.

</details>

<a id="e14-17"></a>

#### E14-17 `[Zero-GPU Lab + Hand Check]`: `llama.cpp-omni` Sliding-Window KV Hysteresis and RoPE Suffix Shift Invariance

Configure `llama.cpp-omni` with $N_{\mathrm{keep}} = 256$ pinned system tokens, high watermark $4000$, and low watermark $3500$. Stream 45 one-second multimodal units ($100$ tokens each: 64 vision + 25 audio + 11 text/control) and **hand-trace** eviction count, discarded tokens, position offset, and final $n_{\mathrm{past}}$. Then run `chapter13_experiments.py` (64-dim random vectors, seed `1217`) to check Eq. `(14-23)` RoPE dot-product invariance at $(m=3850, n=3610)$ left-shifted by $-600$ vs. unshifted phase-hole error.

<details>
<summary>💡 Hint</summary>

1. Starting at $n_{\mathrm{past}} = 256$, solve $256 + 100k > 4000$ to locate the first eviction ($k = 38$, reaching `4056`), then count how many 100-token units must pop to drop to $\le 3500$.

</details>

<details>
<summary>🔑 Key Step</summary>

- Starting at $n_{\mathrm{past}} = 256$, unit **38** hits $256 + 3800 = 4056 > 4000$ → Eviction 1 pops the 6 oldest non-system units (`600` tokens) to $3456 \le 3500$.
- Six units later (unit **44**), length again hits $3456 + 600 = 4056 > 4000$ → Eviction 2 pops `600` tokens back to `3456`.
- After unit **45**, final $n_{\mathrm{past}} = 3456 + 100 = \mathbf{3556}$. Totals: **`2` evictions**, **`1200` discarded tokens**, and position offset **`1200`**.

</details>

<details>
<summary>✅ Final Answer</summary>

Left-shifting both query and surviving keys by $-600$ yields dot-product error **`4.09e-13`** (machine precision); omitting key shifting causes a **`2.6508`** phase-hole distortion.

**⚠️ Common Pitfall**: Assuming eviction drops only `500` tokens—$4056 - 500 = 3556 > 3500$ still exceeds the low watermark, so whole-unit eviction must pop 6 units (`600` tokens) down to `3456`.

</details>

<a id="e14-18"></a>

#### E14-18 `[Core · Paper & Pencil]`: Edge Multi-Module Async Pipelining and Sub-3 GiB RAM Audit

Complete three on-device omni systems calculations by hand:

1. Token2Wav's $25\ \mathrm{Hz}$ sliding window pairs 25 stride tokens with 3 lookahead tokens; find total window length and algorithmic lookahead latency;
2. Gemma 3n E4B uses Per-Layer Embedding (PLE) offload to hold 4B active INT4 parameters ($0.5\ \mathrm{B/param}$), decimal `390 MB` ($3.9\times 10^8\ \mathrm{B}$) audio/vision encoders, and `512 MiB` runtime buffers; audit binary active RAM (`GiB`) against the $3.0\ \mathrm{GiB}$ smartphone cap;
3. For per-turn stage times of $240.0\ \mathrm{ms}$ (LLM), $140.0\ \mathrm{ms}$ (TTS), and $110.0\ \mathrm{ms}$ (Token2Wav), apply Eq. `(14-22)` to find serial latency, three-thread bottleneck cadence, and steady-state throughput gain.

<details>
<summary>💡 Hint</summary>

1. At $25\ \mathrm{Hz}$, each token lasts $1000 / 25 = 40\ \mathrm{ms}$.
2. Convert every term in part 2 to raw bytes first before dividing by $2^{30}$: `4.0e9 × 0.5 + 3.9e8 + 512 × 2^20`.

</details>

<details>
<summary>🔑 Key Step</summary>

Total window is $25 + 3 = \mathbf{28}$ tokens (stride $25$); at $25\ \mathrm{Hz}$ ($40\ \mathrm{ms/tok}$), 3 lookahead tokens add $3 \times 40.0 = \mathbf{120.0\ \mathrm{ms}}$ of fixed algorithmic latency.

</details>

<details>
<summary>✅ Final Answer</summary>

$$\frac{4.0 \times 10^9 \times 0.5 + 3.9 \times 10^8 + 512 \times 2^{20}}{2^{30}} = \frac{2.92687 \times 10^9}{1.07374 \times 10^9} = \mathbf{2.726\ \mathrm{GiB}} < 3.0\ \mathrm{GiB}$$

This stays safely beneath the $3.0\ \mathrm{GiB}$ mobile ceiling.

Serial execution takes $240.0 + 140.0 + 110.0 = \mathbf{490.0\ \mathrm{ms}}$; overlapping three threads caps steady-state cadence at $\max(240.0, 140.0, 110.0) = \mathbf{240.0\ \mathrm{ms}}$, giving a $490.0 / 240.0 = \mathbf{2.042\times}$ throughput gain.

**⚠️ Common Pitfall**: Confusing steady-state pipeline cadence (`240 ms`) with first-packet TTFA—the very first chunk of a turn still traverses all three stages sequentially.

</details>

---

## Further Reading & Primary References

1. Williams, S., Waterman, A., & Patterson, D. (2009). *Roofline: An Insightful Visual Performance Model for Multicore Architectures*. Communications of the ACM, 52(4), 65–76.
2. Kwon, W., Li, Z., Zhuang, S., et al. (2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention* (vLLM). SOSP 2023, `arXiv:2309.06180`.
3. Zheng, L., Yin, L., Xie, Z., et al. (2024). *SGLang: Efficient Execution of Structured Language Model Programs* (RadixAttention). NeurIPS 2024, `arXiv:2312.07104`.
4. vLLM-Omni Team (2025–2026). *vLLM-Omni: A Framework for Efficient Multi-Modal & Any-to-Any Model Inference* (`github.com/vllm-project/vllm-omni`).
5. SGLang-Omni Team (2025–2026). *SGLang-Omni: Disaggregated Control/Data Plane Serving for Speech & Omni Models* (`github.com/sgl-project/sglang-omni`).
6. Kamahori, K., Kadekodi, R., Ghai, G., et al. (2026). *VoxServe: Streaming-Centric Serving System for Speech Language Models*. `arXiv:2602.00269`.
7. Xu, J., Guo, Z., He, J., et al. (2025). *Qwen2.5-Omni Technical Report* (TMRoPE & Sliding-Window DiT). `arXiv:2503.20215`.
8. Qwen Team (2025). *Qwen3-Omni Technical Report* (AuT 12.5 Hz & Code2Wav). `arXiv:2509.17765`; *Qwen3-TTS Technical Report* (2026), `arXiv:2601.15621`.
9. Défossez, A., Mazaré, L., Orsini, M., et al. (2024). *Moshi: A Speech-Text Foundation Model for Real-Time Dialogue* (Mimi & DepFormer). `arXiv:2410.00037`.
10. Ding, S., Meadowlark, P., He, Y., et al. (2022). *4-Bit Conformer with Native Quantization Aware Training for Speech Recognition*. Interspeech 2022, `arXiv:2203.15952`.
11. Söhler, A., Irigoyen, J., & Kirkedal, A. S. (2025). *Quantizing Whisper-small: How design choices affect ASR performance*. `arXiv:2511.08093`.
12. Geng, M., et al. (2026). *Text Scores Do Not Establish Performance on Lexically Non-Diagnostic Speech Tasks: A Qwen2-Audio Quantization Case Study*. `arXiv:2609.26823`.
13. Wu, H., Do, B. V., Suda, N., et al. (Meta, 2026). *T-Mimi: A Transformer-based Mimi Decoder for Real-Time On-Phone TTS*. ICASSP 2026, `arXiv:2601.20094`.
14. Kawamura, M., et al. (LY Corp., 2025). *BitTTS: Highly Compact Text-to-Speech Using 1.58-Bit Quantization and Weight Indexing*. Interspeech 2025, `arXiv:2506.03515`.
15. Lee, S.-g., Ping, W., Ginsburg, B., Catanzaro, B., & Yoon, S. (2023). *BigVGAN: A Universal Neural Vocoder with Large-Scale Training* (Snake Activation). ICLR 2023, `arXiv:2206.04658`.
16. Ye, Z., et al. (2023). *CoMoSpeech: One-Step Speech and Singing Voice Synthesis via Consistency Model*. ACM MM 2023, `arXiv:2305.06908`; Guo, Y., et al. (2023). *VoiceFlow: Efficient Text-to-Speech with Rectified Flow Matching*, `arXiv:2309.05027`.
17. Ye, Z., Ju, Z., Liu, H., et al. (2024). *FlashSpeech: Efficient Zero-Shot Speech Synthesis*. ACM MM 2024, `arXiv:2404.14700`.
18. Frans, K., Hafner, D., Levine, S., & Abbeel, P. (2024). *One Step Diffusion via Shortcut Models*. ICLR 2025, `arXiv:2410.12557`.
19. Geng, Z., Deng, M., Bai, X., Kolter, J. Z., & He, K. (2025). *Mean Flows for One-Step Generative Modeling* (MeanFlow). `arXiv:2505.13447`.
20. Boffi, N. M., Albergo, M. S., & Vanden-Eijnden, E. (2025). *How to build a consistency model: Learning flow maps via self-distillation* (LSD). NeurIPS 2025, `arXiv:2505.18825`.
21. Rouard, S., Zeghidour, N., & Défossez, A. (Kyutai, 2025). *Continuous Audio Language Models (CALM) & Pocket-TTS*. ICLR 2026, `arXiv:2509.06926`.
22. Zhu, H., et al. (Xiaomi / k2-fsa, 2025). *ZipVoice: Fast and High-Quality Zero-Shot Text-to-Speech with Flow Matching*. `arXiv:2506.13053`.
23. Wang, W., Cao, R., Guo, Y., et al. (2025). *IntMeanFlow: Few-step Speech Generation with Integral Velocity Distillation*. `arXiv:2510.07979`; Lian, S., Li, C., Li, B., et al. (2026). *dots.tts Technical Report*, `arXiv:2606.07080`; Dai, Z., Zhang, G., Ye, Z., et al. (2026). *One-Step Token-to-Waveform Generation with MeanFlow in Latent Space*, `arXiv:2606.18072`.
24. Park, K., Li, Y., Qiu, L., et al. (2026). *Audio Token Attention Is Predictable Before the Language Model Runs* (Triage). `arXiv:2609.38878`.
25. Sajid, S., Vettoruzzo, A., & Vanschoren, J. (2026). *AudioTETRIS: Token Elimination via Transitional Importance Signals for Efficient Audio LLMs*. `arXiv:2610.13600`; Farag, M. & Yang, B. (2026). *AudioScorer*, `arXiv:2610.26258`; Lee, K., Kim, H., Kim, Y., et al. (2026). *Deferred Audio Pruning with Local Audio-Visual Dynamics (A-PACK)*, `arXiv:2608.08794`.
26. Huang, H.-Y., Chiang, C.-H., & Lee, H.-y. (2026). *SPAR-K: Scheduled Periodic Alternating Early Exit for Spoken Language Models*. `arXiv:2603.09215`; Wang, Y., He, P., Gui, X., et al. (2026). *AudioKV: KV Cache Eviction in Efficient Large Audio Language Models*, `arXiv:2604.06694`.
27. Yanuka, M., Dixon, P., Finkelshtein, E., et al. (Apple & Tel Aviv Univ., 2025/2026). *Principled Coarse-Grained Acceptance for Speculative Decoding in Speech* (PCG/ASG). ICASSP 2026, `arXiv:2511.13732`; Lee, A. C.-M., Cheng, W.-S., & Chan, C. C.-K. (CUHK, 2026). *Retrieval-Based Speculative Decoding for Autoregressive Speech Synthesis*. ICASSP 2026.
28. Google DeepMind (2025–2026). *Gemma 3n (MatFormer & Per-Layer Embeddings)* & *Gemma 4 Technical Report* (`arXiv:2607.02770`, Apache-2.0).
29. OpenBMB Team (2026). *MiniCPM-o 4.5 & llama.cpp-omni On-Device Full-Duplex Runtime* (`github.com/OpenBMB/MiniCPM-o`, `llama.cpp-omni`).
30. Bian, Y., Zhang, Y., Wang, Y., et al. (2026). *Decode Before You Hear: Speculative Listening for Chunk-Interleaved Full-Duplex Speech Language Models*. `arXiv:2611.06982`.
31. Zhang, S., Yue, X., Chen, Y., et al. (2026). *Lossless Inference Acceleration for ASR via EAGLE-Style Speculative Decoding* (EAGLE-ASR). `arXiv:2610.13506`; Segal-Feldman, Y., Shamsian, A., Navon, A., et al. (2024). *Whisper in Medusa's Ear* (Whisper-Medusa), `arXiv:2409.15869`; Gandhi, S., von Platen, P., & Rush, A. M. (2023). *Distil-Whisper*, `arXiv:2311.00430`; Wei, L., Zhong, S., Xu, S., et al. (2025). *SpecASR*, `arXiv:2507.18181`.
32. Yang, L., Zhang, Z., Zhang, Z., et al. (2024). *Consistency Flow Matching: Defining Straight Flows with Velocity Consistency*. `arXiv:2407.02398`; Sabour, A., Fidler, S., & Kreis, K. (NVIDIA, 2025). *Align Your Flow: Scaling Continuous-Time Flow Map Distillation*, `arXiv:2506.14603`; Yin, T., Gharbi, M., Park, T., et al. (2024). *Improved Distribution Matching Distillation for Fast Image Synthesis* (DMD2), `arXiv:2405.14867`; Li, Y. A., et al. (2024/2025). *DMOSpeech* (`arXiv:2410.11097`) & *DMOSpeech 2* (`arXiv:2507.14988`).
33. Kim, H., Yang, J., Yu, Y., et al. (2025). *SupertonicTTS: Towards Highly Efficient and Streamlined Text-to-Speech System*. `arXiv:2503.23108`; Li, E., Larsen, A. B. L., Zhang, C., et al. (2025). *Apple Intelligence Foundation Language Models: Tech Report 2025*, `arXiv:2507.13575`.
