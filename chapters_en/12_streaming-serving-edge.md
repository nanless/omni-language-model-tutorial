# Chapter 12: Streaming Inference Engines, Few-Step Distillation, Heterogeneous Quantization, and On-Device Deployment

🌐 [简体中文](../chapters/12_streaming-serving-edge.md) ｜ **English**

An H100 GPU rated at nearly a thousand TFLOPS often uses less than one percent of its matrix compute units during a single-stream real-time conversation with a 7B omni speech model. Yet once concurrency rises, memory bandwidth and vocoder queuing jitter quickly push Time-to-First-Audio past the 200 ms human interaction threshold.

Moving that same model onto a laptop or smartphone exposes the opposite trap. Blanket 4-bit quantization trims memory usage, yet synthesized speech immediately develops harsh metallic buzzing, and paralinguistic emotion recognition quietly collapses even when text metrics look completely unchanged.

The preceding eleven chapters covered representations, architectures, core tasks, full-duplex dialogue, Voice Agent engineering, and reinforcement learning. This chapter moves into Part III's systems deployment core: **streaming inference engines, few-step distillation, heterogeneous quantization, and on-device deployment**.

We address five foundational engineering questions that govern online throughput, latency, and edge usability. First, why does streaming audio decoding hit the HBM bandwidth wall rather than the compute wall, and how do disaggregated engines and intra-GPU SM spatial partitioning tame tail latency?

Second, why do omni models obey a three-subsystem heterogeneous quantization law? Finally, how do few-step flow distillation, dynamic pruning, and edge runtimes with sliding KV windows and RoPE suffix shifting sustain real-time dialogue within 12 GiB of RAM?

> **Prerequisites & Dual-Track Reading Guide**: This chapter spans **Gate 1B + 2b + 3**. Readers should know Chapter 0's PCM quantization SQNR, KV-cache byte arithmetic, 1D RoPE, and OT-CFM straight-flow basics, plus Chapters 3–4's neural codecs and Thinker–Talker dual-system architectures. Under our dual-track layout, the **core track** covers §12.1–§12.3 and §12.5–§12.6; on a first pass you may skip the `[★★ Advanced]` sections (§12.4 on few-step flow-matching distillation and long-audio dynamic compute, plus second-order Hessian sensitivity at the end of §12.3.1). The three pure-NumPy, zero-GPU kernels reside in [`kv_cache_vram.py`](../codes/chapters/ch12/core/kv_cache_vram.py), [`hetero_quantization.py`](../codes/chapters/ch12/core/hetero_quantization.py), and [`consistency_pruning_toy.py`](../codes/chapters/ch12/core/consistency_pruning_toy.py), with all 18 exercises in [`chapter12_experiments.py`](../codes/chapters/ch12/chapter12_experiments.py).

> **Minimal Operational Metrics Box (Streaming Serving & Compression Protocols; full evaluation specification in Chapter 13)**
>
> - **Real-Time Factor & Inverse Real-Time Factor** $\mathrm{RTF} = T_{\mathrm{comp}} / D_{\mathrm{hop}}\ (\downarrow)$, $\mathrm{RTFx} = 1/\mathrm{RTF}\ (\uparrow)$: Per Audio Evaluation Red Line #3 and global notation `N7`, streaming $\mathrm{RTF}$ must normalize by the **new hop duration** $D_{\mathrm{hop}}$, not the overlapping window length. Achieving $\mathrm{RTF} < 1$ only indicates faster-than-real-time *averages* and does not guarantee stall-free playback.
> - **Time-to-First-Audio** $\mathrm{TTFA} / \mathrm{TTFP}\ (\downarrow)$ vs. **Time-to-First-Byte** $\mathrm{TTFB}\ (\downarrow)$: $\mathrm{TTFA}$ measures from request dispatch until the first playable PCM sample arrives. Many servers immediately flush a 44-byte WAV header, making $\mathrm{TTFB}$ look hundreds of milliseconds faster while the speaker remains silent.
> - **Inter-Chunk Latency & Jitter** $\mathrm{ICL}_i\ (\downarrow)$, $\mathrm{Jitter}\ (\downarrow)$, and **SLO Goodput** $\mathrm{Goodput}_{\mathrm{SLO}}\ (\uparrow)$: The sustainable single-node request rate (req/s) meeting both a strict $\mathrm{TTFA}$ cap and zero playback stalls.
> - **Memory vs. Bitrate Unit Red Line (`N7`)**: VRAM, RAM, and KV cache strictly use binary units `MiB` ($2^{20}\ \mathrm{B}$) and `GiB` ($2^{30}\ \mathrm{B}$); audio bitrates and network throughput use decimal `bps/kbps` and `MB/s`.
> - **Artifact Probe Red Line (Evaluation Red Line #4)**: Before shipping any quantized or few-step distilled model, always verify paralinguistic emotion accuracy, high-frequency fricative fidelity, and scale-invariant signal-to-distortion ratio $\mathrm{SI\text{-}SDR}\ (\uparrow)$—never rely on ASR WER or translation chrF alone.

---

<a name="sec-12-1"></a>

## 12.1 Hardware Physics of Streaming Inference: Prefill/Decode Roofline, Dual-Stream KV Cache, and Disaggregated Memory Accounting

Unlike text-only LLMs that run a single prefill followed by one token-by-token autoregressive loop, an omni speech model forms a **multi-rate stateful streaming compute graph**. Continuous audio enters a causal encoder at 16–24 kHz, merges with video and text tokens at 12.5–50 Hz inside a Thinker backbone, and then flows through a Talker acoustic backbone and causal or flow-matching vocoder to synthesize 24 kHz waveforms chunk by chunk.

Sound capacity planning for this pipeline starts with the hard physical boundaries of the hardware Roofline model and the GPU memory ledger.

<a name="sec-12-1-1"></a>

### 12.1.1 Physical and Information-Theoretic Intuition: Why Streaming Audio Decoding Hits the HBM Bandwidth Wall

Picture a modern datacenter GPU as a vast kitchen staffed by a hundred elite chefs. The matrix compute units (Tensor Cores) represent how fast the chefs chop and sear, while High-Bandwidth Memory (HBM3) is the single corridor hauling ingredients from cold storage to the stoves. An omni conversation passes through two sharply different regimes.

During **Prefill**, the system bundles several seconds of finished user speech, video frames, and a long system prompt, processing thousands of tokens in one pass. Ingredients travel down the corridor once to prepare thousands of dishes, keeping every chef busy; compute throughput is the bottleneck.

During **Streaming Decode**, the model must emit the next text or acoustic token every 40–80 ms to match speaker playback. For every single token generated, the GPU must stream billions of weights down the HBM corridor just to multiply them by one lonely vector.

The chefs spend almost the entire time idle waiting for ingredients. Swapping in a GPU with double the TFLOPS—without wider memory bandwidth—barely changes single-stream audio generation speed.

<a name="sec-12-1-2"></a>

### 12.1.2 Roofline Arithmetic Intensity and the H100 Concurrency Ceiling: Five-Step Derivation

Following our five-step derivation protocol, we now derive linear-layer arithmetic intensity during Prefill and Decode, then establish the real-time streaming concurrency ceiling on a single H100 GPU.

#### Steps 1 & 2: Physical Intuition and Minimal Hand-Worked Toy Examples

**Arithmetic Intensity** $I$ measures floating-point operations performed per byte of memory traffic, in units of $\mathrm{FLOP/B}$. Consider public specifications for an NVIDIA H100 SXM GPU: dense FP16/BF16 peak compute $P_{\max} = 989\ \mathrm{TFLOPS}$ and peak HBM3 bandwidth $B_{\mathrm{HBM}} = 3.35\ \mathrm{TB/s}$. Their ratio defines the hardware **Ridge Point** $I^*$:

$$I_{\mathrm{FP16}}^* = \frac{989 \times 10^{12}\ \mathrm{FLOP/s}}{3.35 \times 10^{12}\ \mathrm{B/s}} \approx \mathbf{295.22\ \mathrm{FLOP/B}}$$

Switching to FP8 matrix multiplication doubles peak compute to $1979\ \mathrm{TFLOPS}$ while HBM bandwidth stays at $3.35\ \mathrm{TB/s}$, pushing the ridge point higher to $I_{\mathrm{FP8}}^* \approx \mathbf{590.75\ \mathrm{FLOP/B}}$. Each byte fetched from HBM must fuel at least ~295 FP16 operations to avoid starving the Tensor Cores.

Now work through a standard Transformer linear layer $\mathbf{Y} = \mathbf{X}\mathbf{W}^\top$ with $d_{\mathrm{in}} = d_{\mathrm{out}} = 4096$, using FP16 weights and activations ($b_w = b_a = 2\ \mathrm{B}$ per element):

1. **Single-stream decode ($M = B \cdot S_{\mathrm{step}} = 1$)**: Multiply-add FLOPs total $2 \times 1 \times 4096^2 = 33{,}554{,}432\ \mathrm{FLOP}$. Memory traffic reads $2 \times 4096^2 = 33{,}554{,}432\ \mathrm{B}$ of weights plus $2 \times 1 \times 8192 = 16{,}384\ \mathrm{B}$ of input/output activations. Dividing gives $I = 2048 / 2049 \approx \mathbf{0.9995\ \mathrm{FLOP/B}}$—under four-thousandths of the H100 ridge point, yielding just $0.9995 / 295.22 \approx \mathbf{0.339\%}$ compute utilization.
2. **Batched concurrent decode ($B = 32,\ S_{\mathrm{step}} = 1 \Rightarrow M = 32$)**: Weights are fetched once and amortized across 32 sessions. Arithmetic intensity rises to $\mathbf{31.508\ \mathrm{FLOP/B}}$, yet still sits far below $295.22\ \mathrm{FLOP/B}$ inside the memory-bandwidth-bound region.
3. **Long-audio prefill ($B = 1,\ S_{\mathrm{step}} = 2048 \Rightarrow M = 2048$)**: Compute reaches $2 \times 2048 \times 4096^2$ FLOPs against $2 \times 4096^2 + 2 \times 2048 \times 8192 = 4 \times 4096^2$ bytes moved. Arithmetic intensity jumps to $\mathbf{1024.0\ \mathrm{FLOP/B}} > 295.22\ \mathrm{FLOP/B}$, hitting **100%** compute-bound operation.

#### Step 3: Zero-Skip Mathematical Derivation and Degenerate Limit Checks

Given peak hardware compute $P_{\max}$ ($\mathrm{FLOP/s}$) and effective memory bandwidth $B_{\mathrm{HBM}}$ ($\mathrm{B/s}$), the classic Roofline model bounds attainable performance at arithmetic intensity $I$:

$$I^* = \frac{P_{\max}}{B_{\mathrm{HBM}}}, \qquad P_{\mathrm{att}}(I) = \min\!\left(P_{\max},\; I \cdot B_{\mathrm{HBM}}\right) \tag{12-1}$$

Let batch size be $B$, per-step token count be $S_{\mathrm{step}}$, and total step rows be $M = B \cdot S_{\mathrm{step}}$. For a linear projection $\mathbf{Y} = \mathbf{X}\mathbf{W}^\top$, the input matrix is $M \times d_{\mathrm{in}}$ and the weight matrix is $d_{\mathrm{out}} \times d_{\mathrm{in}}$.

One matrix multiplication executes $M d_{\mathrm{in}} d_{\mathrm{out}}$ multiplications and an equal number of additions, giving $F = 2 M d_{\mathrm{in}} d_{\mathrm{out}}$ FLOPs. Total memory traffic sums weight reads with input and output activation reads/writes, yielding the exact arithmetic intensity:

$$I(M, d_{\mathrm{in}}, d_{\mathrm{out}}) = \frac{2 M d_{\mathrm{in}} d_{\mathrm{out}}}{b_w d_{\mathrm{in}} d_{\mathrm{out}} + b_a M (d_{\mathrm{in}} + d_{\mathrm{out}})} = \frac{2}{\dfrac{b_w}{M} + b_a\!\left(\dfrac{1}{d_{\mathrm{out}}} + \dfrac{1}{d_{\mathrm{in}}}\right)} \tag{12-2}$$

**Degenerate Limit Checks**: First, when $M \ll \min(d_{\mathrm{in}}, d_{\mathrm{out}})$ (the small-batch streaming decode regime), the first denominator term dominates and $I \approx 2M / b_w$. Compressing weights from FP16 to FP8 or INT4 immediately doubles or quadruples arithmetic intensity, roughly halving or quartering single-step decode latency.

Second, as $M \to \infty$ (long-sequence prefill or huge batches), $b_w / M \to 0$, and arithmetic intensity converges to an asymptotic ceiling governed solely by hidden width: $I_\infty = \frac{2 d_{\mathrm{in}} d_{\mathrm{out}}}{b_a(d_{\mathrm{in}} + d_{\mathrm{out}})}$ (which simplifies to $d / b_a$ for square layers).

Now extend this bandwidth model to multi-stream real-time voice serving. Let active parameters per step be $P_{\mathrm{act}}$ at byte width $b_w$, so active weight bytes are $W_{\mathrm{bytes}} = P_{\mathrm{act}} b_w$. Each stream holds context length $S$, with $K_{\mathrm{tok}}$ bytes of full-layer KV cache per token.

Under $C$ concurrent synchronized streams, each audio frame (frame rate $f_r$, hop duration $D_{\mathrm{hop}} = 1/f_r$) reads weights once plus $C \cdot S \cdot K_{\mathrm{tok}}$ bytes of KV cache. With effective bandwidth efficiency $\eta_{\mathrm{bw}} \in (0, 1]$ (typically $0.70\text{–}0.80$ in practice), per-step time and real-time concurrency satisfy:

$$t_{\mathrm{step}}(C) = \frac{W_{\mathrm{bytes}} + C \cdot S \cdot K_{\mathrm{tok}}}{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}} \le \frac{1}{f_r} \quad\Longrightarrow\quad C_{\max} = \left\lfloor \frac{\dfrac{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}}{f_r} - W_{\mathrm{bytes}}}{S \cdot K_{\mathrm{tok}}} \right\rfloor \tag{12-3}$$

The numerator of Eq. `(12-3)` reveals **three decisive levers** for online voice serving: lowering codec frame rate $f_r$ (dropping from $50\ \mathrm{Hz}$ to $12.5\ \mathrm{Hz}$ quadruples the per-frame transfer budget), shrinking active weights $W_{\mathrm{bytes}}$ (via MoE sparsity or FP8 quantization), and cutting $K_{\mathrm{tok}}$ via GQA and FP8 KV caching.

In experiment `E12-02`, we evaluate a 32-layer backbone with 8 KV heads and head dimension 128 ($128\ \mathrm{KiB}$ per token in FP16 KV) on 1×H100 ($\eta_{\mathrm{bw}} = 0.75$) for a 10-minute audio session ($7{,}500$ audio tokens at $12.5\ \mathrm{Hz}$, taken as $S = 8{,}192$ with system prompts):

- **7.6B dense FP16 model** (Moshi `arXiv:2410.00037` scale): Single-step latency is $6.477\ \mathrm{ms}$, yielding a bandwidth ceiling of **173 streams** within the $80\ \mathrm{ms}$ frame budget. Remember this ignores the 80 GiB VRAM capacity cap on KV residency; production planning must take the minimum of bandwidth and capacity ceilings.
- **3.3B active MoE FP8 model** (Qwen3-Omni-30B-A3B `arXiv:2509.17765` active scale with FP8 KV): Single-step latency drops to $1.527\ \mathrm{ms}$, raising the theoretical bandwidth ceiling to **368 streams**.
- **50 Hz dual-track full-duplex long-audio counterexample** (10 minutes across listen + speak tracks reaches $S = 60{,}000$ tokens with only a $20\ \mathrm{ms}$ hop): A single stream's KV cache consumes $7.32\ \mathrm{GiB}$, crashing the H100 bandwidth ceiling to just **4 streams**. This explains why Chapter 3's $12.5\ \mathrm{Hz}$ and $6.25\ \mathrm{Hz}$ low-frame-rate codecs are a commercial make-or-break foundation.

#### Steps 4 & 5: Visual Guide and Failure Boundaries

![Figure 59: Prefill vs. Decode Roofline Arithmetic Intensity and HBM Bandwidth Concurrency Ceiling for Omni Streaming Inference](../figures_en/fig59_ch12_prefill_decode_roofline.png)

When reading **Figure 59**, focus on the two elbows on the log-log plot. The slanted slope on the left is the HBM bandwidth wall, and the flat plateau on the right is the Tensor Core compute wall. Single-stream decode ($B = 1$) sits deep in the bottom-left memory wall; only continuous batching, low-bit weight quantization, and low-frame-rate codecs push the operating point rightward toward the ridge point.

> **Failure Boundary**: Eq. `(12-3)` assumes negligible kernel-launch and host-scheduling overhead and yields only the *bandwidth* ceiling. Without CUDA Graphs, small-batch Python launch latency clips throughput early; moreover, high-concurrency long-context workloads often hit VRAM capacity $M_{\mathrm{VRAM}}$ before bandwidth. Production sizing must evaluate $\min(C_{\max}^{\mathrm{BW}},\, C_{\max}^{\mathrm{VRAM}})$.

<a name="sec-12-1-3"></a>

### 12.1.3 Dual-Stream Thinker–Talker GQA KV Cache and Audio Context Memory Ledger

Production omni systems (such as Qwen2.5-Omni `arXiv:2503.20215`, Qwen3-Omni, and MiniCPM-o 4.5 from Chapter 4) do not maintain a single KV cache. Instead, they concurrently hold four heterogeneous stateful buffers: causal audio encoder ring/window caches, the global Thinker multimodal KV cache, the Talker acoustic autoregressive KV cache, and the streaming vocoder's latent sliding workspace.

| Cache / State Component | Stored Content | Scaling with Call Duration | Key Production Serving Implication |
|---|---|---|---|
| **Audio Encoder State** | Causal Conv1D tail buffer $(K-1)d$ + chunked window KV (e.g., AuT / Mimi) | $O(1)$ constant or bounded sliding window | Must persist per WebSocket / WebRTC session across turns |
| **Thinker KV Cache** | Interleaved text + audio + video multi-layer multi-head K/V tensors | $O(B \cdot S_{\mathrm{think}})$ linear growth | Largest memory consumer; long calls require GQA, PagedAttention, and sliding eviction |
| **Talker KV Cache** | Acoustic codebook autoregressive backbone (12.5–50 Hz) K/V tensors | $O(B \cdot S_{\mathrm{talk}})$ linear growth | Narrower hidden width but stepped every 20–80 ms; heavily dependent on CUDA Graphs |
| **Depth / MTP State** | Intra-frame $Q$-layer residual codebook micro-step state (DepFormer / MTP) | $O(Q)$ reset every frame | Tiny memory footprint, yet sits on the innermost per-frame latency critical path |

Following global notation `N4` (dual-system superscripts $^{\mathrm{think}}, ^{\mathrm{talk}}$) and `N7` (strict binary `MiB`/`GiB`), total VRAM for $B$ concurrent sessions expands into six exact terms:

$$\begin{aligned}
M_{\mathrm{total}} &= M_{\mathrm{weights}} + M_{\mathrm{KV}}^{\mathrm{think}} + M_{\mathrm{KV}}^{\mathrm{talk}} + M_{\mathrm{enc}} + M_{\mathrm{voc}} + M_{\mathrm{ovh}}, \\
M_{\mathrm{weights}} &= P_{\mathrm{think}} b_{\mathrm{think}} + P_{\mathrm{talk}} b_{\mathrm{talk}} + P_{\mathrm{enc}} b_{\mathrm{enc}} + P_{\mathrm{voc}} b_{\mathrm{voc}}, \\
M_{\mathrm{KV}}^{(\cdot)} &= 2\, L_{\mathrm{lyr}}^{(\cdot)}\, B\, n_{\mathrm{kv}}^{(\cdot)}\, d_k^{(\cdot)}\, S^{(\cdot)}\, b_{\mathrm{kv}}
\end{aligned} \tag{12-4}$$

Here $b_{(\cdot)} \in \{0.5\ (\mathrm{INT4}),\, 0.56\ (\mathrm{Q4\_K\_M}),\, 1.0\ (\mathrm{FP8/INT8}),\, 2.0\ (\mathrm{FP16/BF16})\}$ denotes bytes per parameter.

**Paper-and-Pencil Ledger: 9B On-Device Omni Deployment (corresponding to `E12-03`)**. Take a 9B omni architecture modeled on MiniCPM-o 4.5 at single stream $B = 1$, keeping $S^{\mathrm{think}} = 8{,}192$ Thinker tokens, $S^{\mathrm{talk}} = 2{,}048$ Talker tokens, and FP16 KV ($b_{\mathrm{kv}} = 2$):

1. **Heterogeneous weights**: An 8B Thinker in `Q4_K_M` ($0.56\ \mathrm{B/param}$) occupies $4.172\ \mathrm{GiB}$ ($4.48\ \mathrm{GB}$ decimal), while the 0.35B Talker, 0.45B encoder, and 0.20B vocoder remain in FP16 ($2.0\ \mathrm{B/param}$) for $1.863\ \mathrm{GiB}$ ($2.00\ \mathrm{GB}$ decimal) combined. Total weights equal $6.48 \times 10^9\ \mathrm{B} = \mathbf{6.035\ \mathrm{GiB}}$. Notice the vocoder ($0.373\ \mathrm{GiB}$) accounts for just **6.17%** of all weight bytes—the direct economic rationale behind §12.3's rule against compressing vocoder precision.
2. **Thinker GQA KV cache** (36 layers, 8 KV heads, $d_k = 128$): $2 \times 36 \times 1 \times 8 \times 128 \times 8192 \times 2 = 1{,}207{,}959{,}552\ \mathrm{B} = \mathbf{1152.0\ \mathrm{MiB}}$ (exact agreement, $0.0$ error, with the Chapter 0 KV-cache formula).
3. **Talker KV cache** (20 layers, 4 KV heads, $d_k = 64$): $2 \times 20 \times 1 \times 4 \times 64 \times 2048 \times 2 = 41{,}943{,}040\ \mathrm{B} = \mathbf{40.0\ \mathrm{MiB}}$.
4. **Encoder activations + vocoder workspace + runtime context overhead**: $512 + 512 + 1536 = 2560\ \mathrm{MiB} = \mathbf{2.500\ \mathrm{GiB}}$.
5. **Total runtime memory**: $6.035 + 1.125 + 0.039 + 2.500 = \mathbf{9.699\ \mathrm{GiB}}$. This aligns closely with community measurements of 9–11 GiB on 12 GiB consumer GPUs and 16 GiB unified-memory Macs.

Regarding audio's own "context tax," `E12-03` also quantifies 10-minute token accumulation: single-stream $12.5\ \mathrm{Hz}$ adds **7,500** audio tokens, full-duplex dual-track caching doubles that to **15,000** tokens, and reverting to a $50\ \mathrm{Hz}$ codec inflates even half-duplex 10-minute audio to **30,000** tokens.

<a name="sec-12-1-4"></a>

### 12.1.4 Real-Time Factor, First-Audio Latency Traps, and Codec-Level Speculative Decoding

Three streaming metrics are frequently confused or dressed up in production benchmarks. Let chunk $i$ take compute time $T_{\mathrm{comp}, i}$, advance playable audio by hop duration $D_{\mathrm{hop}}$, arrive at the client at time $t_{\mathrm{arr}, i}$, and deliver the first audible PCM frame at $\mathrm{TTFA}$:

$$\begin{aligned}
\mathrm{RTF} &= \frac{\overline{T}_{\mathrm{comp}}}{D_{\mathrm{hop}}}, \qquad \mathrm{RTFx} = \frac{1}{\mathrm{RTF}}, \qquad \mathrm{ICL}_i = t_{\mathrm{arr}, i} - t_{\mathrm{arr}, i-1}, \\
\mathrm{Jitter}_{\mathrm{MAD}} &= \frac{1}{N - 1}\sum_{i=2}^{N}\bigl|\mathrm{ICL}_i - \overline{\mathrm{ICL}}\bigr|, \qquad
\mathrm{Goodput}_{\mathrm{SLO}} = \frac{\#\{\mathrm{TTFA} \le T_{\mathrm{SLO}} \;\land\; \mathrm{stalls} = 0\}}{T_{\mathrm{window}}}
\end{aligned} \tag{12-5}$$

Experiment `E12-04` exposes two pervasive engineering illusions:

1. **The 44-byte WAV header TTFB illusion**: A streaming HTTP endpoint flushes its 44-byte RIFF/WAV header `14.0 ms` after receiving the request, making dashboard $\mathrm{TTFB}$ look blazing fast. Yet the first playable PCM frame does not arrive until `218.0 ms`, hiding a **`204.0 ms`** silent gap inside the real $\mathrm{TTFA}$.
2. **Stalling even when average $\mathrm{RTF} < 1$**: For 80 ms hop chunks with compute times `[62, 68, 66, 146, 62, 60, 60, 60] ms`, mean $\mathrm{RTF} = \mathbf{0.9125} < 1$ ($\mathrm{RTFx} = 1.096\times$) appears faster than real time. Yet a single `146 ms` GPU scheduling spike on chunk 4 (0-based index 3; $\mathrm{Jitter}_{\mathrm{MAD}} = 20.408\ \mathrm{ms}$) triggers **3 consecutive late stalls** (max lateness `40.0 ms`) under zero jitter buffering. Eliminating stalls requires at least a `45 ms` pre-roll jitter buffer, adding `45 ms` directly onto user-perceived latency.

Beyond Chapter 4's delay patterns, Depth Transformers, and Multi-Token Prediction (MTP, which emits multiple frames or RVQ layers per backbone pass to amortize HBM weight reads), 2025–2026 decoding acceleration extended to **Codec-Level Speculative Decoding**. Suppose a lightweight draft model proposes $K$ tokens at relative per-step cost $\gamma$ (e.g., $\gamma = 0.12$), and parallel target verification accepts each step with geometric rate $\alpha \in [0, 1)$. Expected accepted tokens and effective speedup are:

$$\mathbb{E}\bigl[L_{\mathrm{acc}}\bigr] = \sum_{j=0}^{K}\alpha^j = \frac{1 - \alpha^{K+1}}{1 - \alpha}, \qquad S_{\mathrm{spec}}(\alpha, K, \gamma) = \frac{\mathbb{E}\bigl[L_{\mathrm{acc}}\bigr]}{1 + K\gamma} \tag{12-6}$$

On discrete acoustic codebooks, text-style **exact index matching** suffers dismal acceptance ($\alpha \approx 0.30\text{–}0.40$). Dozens of neighboring acoustic codewords sound perceptually indistinguishable to human ears, so strict verification rejects perfectly valid neighbor drafts.

Across 2025–2026, speech speculative decoding advanced along three complementary tracks—**acoustic codecs, full-duplex listening, and ASR**:

- **Perceptual and retrieval codec drafting**: Yanuka et al. (Apple & Tel Aviv Univ., ICASSP 2026, `arXiv:2511.13732`) introduce **Principled Coarse-Grained acceptance (PCG)** over **Acoustic Similarity Groups (ASG)**, clustering perceptually equivalent codewords with group-level distribution guarantees. Lee et al. (CUHK, ICASSP 2026) introduce **Retrieval-Based Speculative Decoding for Autoregressive Speech Synthesis**, drafting candidate continuations from an acoustic retrieval store rather than relying on coarse-to-fine cross-depth guessing. In `E12-04` ($K = 4, \gamma = 0.12$), exact matching at $\alpha = 0.35$ yields only `1.034×` speedup, whereas lifting acceptance to $\alpha = 0.78$ via ASG emits `3.23` expected tokens per verification—reaching **`2.185×`** real speedup.
- **Full-duplex silence pre-drafting — `Speculative Listening` (Bian et al., CUHK-SZ / Amphion, `arXiv:2611.06982`)**: Chunk-interleaved full-duplex SLMs leave GPUs idle while awaiting incoming audio chunks. Auditing real vs. simulated-silence continuations uncovered the **"Silence Hypothesis"**: incoming audio leaves the target output unchanged in **`95.3%`** of chunks, and when divergence happens, **`88%`** occurs immediately at the **very first output token**. Pre-drafting during idle listen windows assuming silence—paired with a runner-up first-token branch in a cross-chunk hypothesis pool and exact lossless verification upon audio arrival—delivers **`2.6–2.8×`** speak-chunk speedup, up to **`23.4×`** tool-call-chunk speedup, **`-73%`** decoding delay (down to `74–241 ms`), and **`-94.4%`** max real-time lag on `TickTock-Bench` with zero retraining.
- **ASR speculative decoding stack**: **`EAGLE-ASR`** (`arXiv:2610.13506`) adds a feature-level `Speech-Draft` head conditioned on acoustic encoder features and target decoder hidden states for lossless **`1.9×–2.4×`** Whisper/Conformer speedup. **`Whisper-Medusa`** (`arXiv:2409.15869`) drafts multiple tokens in parallel via auxiliary heads, **`Distil-Whisper`** (`arXiv:2311.00430`) serves as a standard lightweight draft model, and **`SpecASR`** (`arXiv:2507.18181`) adapts draft length dynamically for LLM-based ASR.

---

<a name="sec-12-2"></a>

## 12.2 Production Omni Streaming Serving Engines: Stage Disaggregation and Spatial GPU SM Partitioning

Running a single-utterance synchronous PyTorch script in a lab is straightforward. Under multi-user concurrency, however, the conflicting hardware profiles of the Thinker, Talker, and vocoder collide immediately. Across 2025–2026, production omni serving achieved order-of-magnitude gains along two architectural paths: **cross-GPU multi-stage disaggregation** and **intra-GPU spatial SM partitioning**.

<a name="sec-12-2-1"></a>

### 12.2.1 Multi-Stage Heterogeneous Compute Mismatch and Three Universal Serving Foundations

Packing Thinker, Talker, audio encoder, and vocoder into one synchronous loop creates severe resource contention. Thinker decoding is HBM-bandwidth-bound, whereas audio encoders and flow-matching DiT or causal convolutional vocoders are dense compute- or convolution-bound. Without execution separation, one long-audio prefill or multi-step vocoder diffusion loop stalls every active conversation's Talker packets behind it, triggering p99 latency spikes.

Before diverging on topology, modern speech and omni serving engines build on three universal system foundations:

1. **Voice-Prompt and System Prefix Caching**: Zero-shot voice-cloning TTS and fixed-persona Voice Agents prepend identical system prompts and reference-audio features on every turn. Using prefix hashing (such as RadixAttention and `use_spk2info_cache`), engines pin hot persona KV blocks and speaker embeddings in paged VRAM, skipping redundant encoding and prefill. On CosyVoice Triton single-stream benchmarks, this trims P50 first-chunk latency from ~`220 ms` to `185 ms`.
2. **CUDA Graph Capture for Fixed-Step Talker & Vocoder**: Small-batch Talkers invoke 20–36 layers dozens of times per second. Under eager PyTorch execution, CPU kernel-launch overhead often exceeds GPU compute itself, causing severe $\mathrm{ICL}$ jitter. Pre-capturing static CUDA Graphs across batch-size buckets ($B \in \{1, 2, 4, 8, 16\}$) collapses an entire decode step into one host launch. Note one practical boundary: variable-length tail chunks or padding in streaming vocoders break static graphs, so engines pair CUDA Graphs for fixed main chunks with custom Triton kernels for variable tail chunks.
3. **Async Micro-Chunk Handoff**: Eliminate sentence-level barriers that wait for the Thinker to finish an entire sentence before waking the Talker, or wait for all acoustic tokens before invoking the vocoder. Instead, asynchronously dispatch downstream micro-chunks every 1–$N$ acoustic frames.

<a name="sec-12-2-2"></a>

### 12.2.2 Cross-GPU Stage Disaggregation: `vLLM-Omni`, `SGLang-Omni`, and `TRT-LLM + Triton`

Cross-GPU disaggregation splits an omni pipeline into independently scaled stage pools, matching each stage to its ideal parallelism and GPU count. Yet it introduces an inter-stage transport problem text-only engines never faced.

In decoupled dual-system models like Qwen2.5/3-Omni (Chapter 4), the Thinker passes the Talker not 4-byte integer token IDs, but **high-dimensional continuous hidden states** $\mathbf{h}_t \in \mathbb{R}^{d_{\mathrm{think}}}$ carrying prosody, emphasis, and emotion. At batch size $B$, sync rate $f_r$, width $d_{\mathrm{think}}$, and byte width $b_h$, hidden-state bandwidth relative to discrete token-ID bandwidth is:

$$\mathrm{BW}_{\mathrm{hid}} = B \cdot f_r \cdot d_{\mathrm{think}} \cdot b_h, \qquad \frac{\mathrm{BW}_{\mathrm{hid}}}{\mathrm{BW}_{\mathrm{id}}} = \frac{d_{\mathrm{think}} \cdot b_h}{4} \tag{12-7}$$

For $d_{\mathrm{think}} = 4096$ in FP16 ($b_h = 2$), `E12-05` verifies an exact **`2048.0×`** inflation factor. At 32 streams and $12.5\ \mathrm{Hz}$, hidden-state traffic reaches `3.277 MB/s` versus `1.6 KB/s` for token IDs. At thousand-stream scale—or when transferring multimodal visual features—traffic hits GB/s, demanding zero-copy shared memory (SHM), NVLink/NCCL, or RDMA (NIXL / Mooncake) data planes instead of JSON/HTTP serialization.

![Figure 125: Conceptual Topology of Multi-Stage Disaggregated Omni Serving (Thinker–Talker–Code2Wav Async Tensor Plane and Prefix Caching)](../figures_en/fig125_concept_disaggregated_serving.png)

Guided by **Figure 125**, three cross-GPU production engines anchor today's open-source and enterprise ecosystem:

1. **Core `vLLM` and `vLLM-Omni`** (`vllm-project/vllm`, `arXiv:2309.06180`; `vllm-project/vllm-omni`): Core `vLLM` (Apache-2.0) serves single-stage audio-understanding and ASR models natively—including Whisper, Qwen2-Audio, Voxtral, Ultravox, and audio-capable Gemma 4 tiers—via PagedAttention. **`vLLM-Omni`** extends it by explicitly disaggregating generative pipelines into three independent replica pools (**Thinker → Talker → Code2Wav / DiT Vocoder**) coordinated by `OmniRouter` and zero-copy `OmniConnector` micro-chunk transport, supporting Qwen3-Omni, Qwen2.5-Omni, MiniCPM-o 4.5, Qwen3-TTS (`arXiv:2601.15621`), CosyVoice 3, and Fish Speech. On an official NVIDIA A100 single-stream benchmark for Qwen3-Omni, it slashed TTFA from Hugging Face Transformers' **`426,078 ms` (426 s) to `1,164 ms` (`99.73%` drop)** and cut RTF from `2.08` to **`0.21`** while keeping 10-stream concurrency at RTF `0.74 < 1`; on H100/H200 running Qwen3-TTS, TTFA fell to **`64 ms`** (RTF `0.16`, **`242.39×`** speedup).
2. **`SGLang-Omni`** (built on `SGLang` `arXiv:2312.07104`, `sgl-project/sglang-omni`): Separates the stack vertically into a **Control Plane** and a **Relay Data Plane** (supporting SHM / NCCL / NIXL / Mooncake IPC), uniting RadixAttention prefix reuse with WebSocket `/v1/realtime` full-duplex barge-in cancellation primitives. Using static CUDA Graph capture for flow-matching (CFM) acoustic decoders on H200 / RTX 5090 single streams, it drives RTF down to **`0.0513`** (inverse `19.49×`, official end-to-end measurement `19.65× RT`) and lifts throughput `2.93×` over eager execution.
3. **`TensorRT-LLM + Triton Inference Server`**: An enterprise C++/CUDA compiled stack combining Triton's **Decoupled bidirectional gRPC mode** and **Business Logic Scripting (BLS)** to chain TensorRT-LLM and TensorRT vocoders zero-copy in VRAM, paired with In-Flight Batching. On ASR, Whisper-large-v3-turbo processes 4 s chunks in ~`96 ms` on 1×H100 (RTF `0.024`, flat latency across 1–8 streams) and reaches **`~2,400× RTFx`** aggregated across 8×H100 MIG instances. On TTS, CosyVoice 2 on RTX 4090 / L20 achieves ~`4×` LLM speedup over HF PyTorch, posting average RTFs of `0.114 / 0.188 / 0.291 / 0.398` at 1/2/4/6 concurrent streams.

<a name="sec-12-2-3"></a>

### 12.2.3 Intra-GPU Spatial SM Partitioning: `VoxServe` Three-Lane Preemptive Scheduling and Throughput Model

Cross-GPU disaggregation excels for multi-tens-of-billions clusters. For 1B–7B speech models like Qwen3-TTS-1.7B, splitting the LM and lightweight vocoder onto two H100s wastes compute and adds inter-GPU latency. Yet running both serially on one GPU triggers severe **Head-of-Line (HoL) Blocking**: bursty vocoder batches delay new requests' initial LM steps, while long LM batches push active audio streams past their 80 ms chunk deadlines.

**`VoxServe`** (`arXiv:2602.00269`) introduces a single-GPU solution: **spatial GPU Streaming Multiprocessor (SM) partitioning with three-lane urgency-aware scheduling**. On a 132-SM NVIDIA H100, VoxServe uses CUDA Green Contexts (or MPS SM partitions) to split the chip spatially into a persistent **LM Lane (100 SMs)** and a **Background Codec Lane (32 SMs)**, while preserving a **Full-GPU Urgent Lane (132 SMs)**:

- **Steady-state spatial overlap**: The LM lane continuously batches speech-token decoding across 100 SMs while the background Codec lane concurrently synthesizes ready acoustic chunks into PCM across 32 SMs, without blocking one another's queues.
- **Urgent full-GPU preemption**: Whenever two high-risk tasks arrive—(1) a new request's **first audio chunk (the TTFA critical path)**, or (2) a **deadline-imminent chunk** nearing client buffer exhaustion—the urgent lane immediately preempts all 132 SMs to protect p99 tail latency.

A coupled partition-capacity model captures how each workload scales sublinearly with its SM allocation $S_{\mathrm{LM}}, S_{\mathrm{cod}}$ ($S_{\mathrm{LM}} + S_{\mathrm{cod}} \le S_{\mathrm{tot}}$). Because LM decoding is bandwidth-leaning ($\beta_{\mathrm{LM}} \approx 0.55$) while the vocoder is compute-leaning ($\beta_{\mathrm{cod}} \approx 0.82$), steady-state goodput is bottlenecked by the slower partition:

$$R_{\mathrm{cap}}(S_{\mathrm{LM}}, S_{\mathrm{cod}}) = \eta_{\mathrm{host}}\, \eta_{\mathrm{urg}} \cdot \min\!\left(R_{\mathrm{LM}}^0 \left(\frac{S_{\mathrm{LM}}}{S_{\mathrm{tot}}}\right)^{\beta_{\mathrm{LM}}},\; R_{\mathrm{cod}}^0 \left(\frac{S_{\mathrm{cod}}}{S_{\mathrm{tot}}}\right)^{\beta_{\mathrm{cod}}}\right) \tag{12-8}$$

Eq. `(12-8)` reveals why SM partitioning has a unique optimum. Starving the codec partition (e.g., `116/16 SM`) forces $R_{\mathrm{cod}}$ into **codec starvation**, stranding surplus LM capacity; omitting partitioning altogether (`132/0 SM` serial sharing) maximizes peak burst compute but collapses p99 goodput under HoL blocking.

![Figure 60: VoxServe Single-H100 Spatial SM Partitioning (100/32 SM) and Three-Lane Async Scheduling Throughput under a 200 ms TTFA SLO](../figures_en/fig60_ch12_voxserve_sm_partition.png)

Guided by **Figure 60**, we explicitly separate `arXiv:2602.00269`'s **hardware measurements** (1×H100 running Qwen3-TTS-1.7B on LibriTTS under a `200 ms TTFA` zero-stall SLO) from `E12-06`'s **local analytical toy model**:

- **Balanced `VoxServe` (`100/32 SM` + async three-lane)**: In the paper's H100 measurements, balanced partitioning sustains **`48 req/s`** at 90% SLO attainment and **`44 req/s`** at strict **99% SLO**, beating `SGLang-Omni` (`32 / 12 req/s`) by **`1.5×`** and **`3.67×`** and Nari Labs (`18 req/s` @ 99%) by `2.44×`; our local Eq. `(12-8)` toy model predicts `48.56 / 44.53 req/s`.
- **Ablations confirm the bottleneck law**: In the paper's hardware ablations, disabling SM partitioning drops 90% goodput to `42 req/s`, imbalanced `116/16 SM` falls to `34 req/s` under codec SM starvation, and a synchronous host loop drops throughput to `38 req/s` (90%) / `30 req/s` (99%). Our local toy model `E12-06` reproduces the same ordering and bottleneck regimes: `42.00 / 30.24 req/s` unpartitioned serial, `27.50 req/s` under `116/16 SM` codec starvation, and `37.87 / 34.73 req/s` with a synchronous host loop.

<a name="sec-12-2-4"></a>

### 12.2.4 Eight-Element Comparison of Four Production Streaming Serving Engines

The table below compiles primary measurements across all four production engines using our eight-element reporting protocol for direct architecture comparison:

| Serving Engine | Model & Task | Hardware SKU & Topology | Concurrency / Arrival Protocol | First-Audio Latency TTFA ($\downarrow$) | Measured RTF ($\downarrow$) / RTFx ($\uparrow$) | Throughput / End-to-End Result | Controlled Baseline Comparison | Primary Source |
|---|---|---|---|---|---|---|---|---|
| **`vLLM-Omni`** (Multi-stage async micro-chunks) | Qwen3-Omni (3-stage omni) | 1× NVIDIA A100 | $C = 1$ / $C = 10$ | **1,164 ms** ($C=1$); 16,482 ms ($C=10$) | **0.21** ($C=1$); **0.74** ($C=10$) | E2E 41.2 s ($C=1$); 104.9 s ($C=10$) | HF Transformers A100 $C=1$: TTFA 426,078 ms (**-99.73%**), RTF 2.08 | vLLM-Omni Official Docs & Blog |
| **`vLLM-Omni`** (CUDA Graph) | Qwen3-TTS (TTS stage) | 1× H100 / H200 | $C = 1$ | **64 ms** | **0.16** (6.25×) | E2E **941 ms** | HF eager $C=1$: TTFA 15,513 ms (**242× faster**), RTF 2.64 | vLLM-Omni Official Docs & Blog |
| **`SGLang-Omni`** (Control/Data split) | Streaming CFM Talker / Higgs Audio v3 (`L16` weight trap) | 1× H200 / RTX 5090 | $C = 1$ (and Qwen3-Omni 2-GPU $B=16$) | **<100–268 ms** (2.03× vs. eager) | **0.0513** (**19.65× RT**); Qwen3-Omni p50 0.39–0.55 | 2.987 req/s ($C=1$) | PyTorch eager baseline: RTF 0.1458 (6.92×), 1.018 req/s | SGLang-Omni Engineering Report |
| **`VoxServe`** (100/32 SM three-lane) | Qwen3-TTS-1.7B (LibriTTS) | 1× NVIDIA H100 (132 SMs) | Poisson arrival (200 ms zero-stall SLO) | $\le \mathbf{200\ \mathrm{ms}}$ (SLO cap) | Real-time zero-stall | **48 req/s** (90%) / **44 req/s** (99%) | SGLang-Omni: 32 / 12 req/s (**1.5×–3.67×**) | `arXiv:2602.00269` |
| **`TRT-LLM + Triton`** (Decoupled + BLS) | Whisper-large-v3-turbo (ASR) | 1× H100 & 8× H100 MIG | $C=1\text{–}8$ / 8-MIG aggregate | ~96 ms (4 s audio chunk) | **RTF ~0.024**; 8-MIG aggregate **~2,400× RTFx** | Flat latency at $C=1\text{–}8$ (94–99 ms) | Without In-Flight Batching, queues spike past $C=10$ | NVIDIA TRT-LLM / Triton Benchmarks |
| **`TRT-LLM + Triton`** (CosyVoice 2) | CosyVoice 2 (0.5B LLM + CFM) | 1× RTX 4090 / L20 | $C = 1 / 2 / 4 / 6$ | p50: 334.9 / 414.2 / 634.2 / 965.1 ms | **0.114 / 0.188 / 0.291 / 0.398** | ~**4×** LLM speedup over HF | Enabling `use_spk2info_cache` cuts $C=1$ to ~185 ms | FunAudioLLM CosyVoice Repo |

---

<a name="sec-12-3"></a>

## 12.3 The Three-Subsystem Heterogeneous Quantization Law: From Uniform Quantization Math to the Lexical Blindspot and the Vocoder Cliff

When compressing omni models for fewer GPUs or edge memory, engineers routinely import text-LLM intuition and apply blanket 4-bit quantization across the entire checkpoint. Yet an omni model stitches together **three mathematically distinct subsystems**—the LLM backbone, the continuous audio encoder, and the neural codec/vocoder—whose tolerances to quantization noise differ by orders of magnitude.

<a name="sec-12-3-1"></a>

### 12.3.1 Uniform Quantization Math: Symmetric/Asymmetric Mapping and Per-Tensor vs. Per-Channel SQNR

Let us first ground uniform integer quantization (INT8 / INT4) using our five-step derivation framework.

#### Steps 1 & 2: Physical Intuition and Outlier-Channel Hand-Worked Examples

Uniform quantization replaces a vernier caliper with a coarse wooden ruler. A signed $B$-bit integer provides only $2^B$ discrete ticks—255 symmetric levels for INT8, but merely **15** non-zero symmetric levels $\{-7, \dots, +7\}$ for INT4.

If an entire weight matrix shares one ruler (**per-tensor quantization**), a single outlier channel with $12\times$ larger magnitude stretches the scale by $12\times$. The other 31 normal channels collapse into $\{-1, 0, +1\}$, wiping out fine detail.

Giving each output channel its own scale (**per-channel quantization**) costs just 32 extra FP16 scalars while letting outlier and normal channels use matched rulers. In `E12-07` on a $(32, 64)$ weight matrix (channel 0 scaled by $12\times$), INT4 per-tensor SQNR crashes to **`7.25 dB`**, while per-channel scaling recovers **`18.92 dB`**—a **`+11.66 dB`** gain.

Asymmetric distributions show a parallel effect. Post-ReLU activations live strictly in $[0, x_{\max}]$, so symmetric quantization wastes half its bins on impossible negative values, forfeiting 1 full bit (~$6\ \mathrm{dB}$ SQNR). Asymmetric affine quantization adds a zero-point $z_p$ to pack all $2^B$ levels onto $[x_{\min}, x_{\max}]$. On ReLU activations in `E12-07`, asymmetric INT4 reaches **`24.31 dB`**, beating symmetric INT4 (`17.63 dB`) by **`6.68 dB`**.

#### Step 3: Zero-Skip Derivation, Degenerate Limits, and `[★★ Advanced]` Second-Order Hessian Sensitivity

For a real tensor $\mathbf{X}$ and bit-width $B \ge 2$, **symmetric uniform quantization** sets $q_{\max} = 2^{B-1} - 1$ and step size $\Delta_{\mathrm{sym}} = \max(|\mathbf{X}|) / q_{\max}$:

$$\mathbf{Q} = \mathrm{clip}\!\left(\left\lfloor \frac{\mathbf{X}}{\Delta_{\mathrm{sym}}} \right\rceil,\; -q_{\max},\; q_{\max}\right), \qquad \widehat{\mathbf{X}} = \Delta_{\mathrm{sym}}\,\mathbf{Q} \tag{12-9}$$

**Asymmetric affine quantization** maps $[x_{\min}, x_{\max}]$ onto $[0, 2^B - 1]$ using step $\Delta_{\mathrm{asym}} = (x_{\max} - x_{\min}) / (2^B - 1)$ and integer zero-point $z_p = \mathrm{clip}(\lfloor -x_{\min} / \Delta_{\mathrm{asym}} \rceil, 0, 2^B - 1)$:

$$\mathbf{Q} = \mathrm{clip}\!\left(\left\lfloor \frac{\mathbf{X}}{\Delta_{\mathrm{asym}}} \right\rceil + z_p,\; 0,\; 2^B - 1\right), \qquad \widehat{\mathbf{X}} = \Delta_{\mathrm{asym}}\,(\mathbf{Q} - z_p) \tag{12-10}$$

Assuming rounding error $e = \widehat{x} - x$ is approximately uniform over $[-\Delta_B/2, +\Delta_B/2]$, mean-squared quantization noise and per-channel SQNR satisfy (echoing Chapter 0's PCM formula $6.02B + 1.76\ \mathrm{dB}$):

$$\mathbb{E}\bigl[e^2\bigr] = \frac{1}{\Delta_B}\int_{-\Delta_B/2}^{\Delta_B/2} u^2\,\mathrm{d}u = \frac{\Delta_B^2}{12}, \qquad \mathrm{SQNR}_{\mathrm{dB}} = 10\log_{10}\!\left(\frac{\sum_j x_j^2}{\sum_j (\hat{x}_j - x_j)^2}\right) \tag{12-11}$$

**Degenerate Limit Checks**: First, for a full-scale sine wave (variance $1/2$, peak-to-peak $2$), $\Delta_B \approx 2 / 2^B$, yielding $\mathrm{SQNR}_{\mathrm{dB}} = 10\log_{10}(6 \cdot 4^B / 4) \approx 6.02B + 1.76\ \mathrm{dB}$. In `E12-07`, 8-bit sine-wave SQNR measures **`49.95 dB`**—within `0.02 dB` of Chapter 0's theoretical PCM SQNR formula (`49.93 dB` at 8-bit)—and drops by ~`24.8 dB` across 4 fewer bits (`25.09 dB` at 4-bit).

Second, when data are strictly zero-symmetric ($x_{\min} = -x_{\max}$), the asymmetric zero-point $z_p \approx 2^{B-1}$ differs from symmetric mapping by just one code point, so both schemes converge.

**`[★★ Advanced]` Second-Order Hessian Sensitivity and Mixed-Precision Allocation (full derivation in Appendix C §21.6)**. Identical weight perturbations $\Delta \mathbf{w} = \widehat{\mathbf{w}} - \mathbf{w}$ have vastly different consequences in a redundant middle LLM layer versus a final vocoder layer outputting 24 kHz samples. Expanding task loss $\mathcal{L}$ to second order near convergence ($\nabla \mathcal{L} \approx \mathbf{0}$) with diagonal Hessian $\mathbf{H} = \nabla^2 \mathcal{L}$ gives:

$$\Delta\mathcal{L}(\mathbf{w}) \approx \frac{1}{2}\Delta\mathbf{w}^\top \mathbf{H}\,\Delta\mathbf{w} \approx \frac{1}{2}\sum_{j} H_{jj}\,(\Delta w_j)^2, \qquad \min_{\{B_\ell\}} \sum_{\ell=1}^{L_{\mathrm{lyr}}} \Delta\mathcal{L}_\ell(B_\ell) \quad \text{s.t.}\quad \frac{\sum_{\ell=1}^{L_{\mathrm{lyr}}} N_\ell B_\ell}{\sum_{\ell=1}^{L_{\mathrm{lyr}}} N_\ell} \le \bar{B} \tag{12-12}$$

Experiment `E12-11` solves Eq. `(12-12)` as an exact multiple-choice knapsack via dynamic programming. For a four-layer network whose Hessian curvatures span three orders of magnitude (`[1, 2, 80, 2000]`) under an average budget $\bar{B} = 8\ \mathrm{bit}$, the exact optimum allocates **`[4, 4, 8, 16]`**—compressing inner layers to 4-bit while elevating the final layer to 16-bit, cutting total loss perturbation by **`1.89×`** over uniform 8-bit (`0.4082` vs. `0.7709`). This math directly underpins Meta `T-Mimi`'s layer-wise mixed precision below.

<a name="sec-12-3-2"></a>

### 12.3.2 Subsystem I: The LLM Backbone and the Lexical Blindspot Phenomenon (`arXiv:2609.26823`)

Text LLMs have massive parameter redundancy and discrete argmax outputs, so FP8/INT8 is nearly lossless and AWQ/GPTQ W4 or GGUF `Q4_K_M` usually adds little perplexity. Yet a landmark 2026 empirical study showed that porting this assumption directly to audio LLMs walks straight into a deceptive blind spot.

In *Text Scores Do Not Establish Performance on Lexically Non-Diagnostic Speech Tasks: A Qwen2-Audio Quantization Case Study* (Geng et al., `arXiv:2609.26823`—a failure mode we term the **lexical blindspot**), the authors applied mixed-precision quantization to **Qwen2-Audio** while simultaneously tracking two tasks: **FLEURS speech translation (chrF)**, which depends mostly on lexical content, and **RAVDESS speaker-independent speech emotion recognition (SER accuracy)**, which depends on subtle prosody and acoustic micro-variations:

| Qwen2-Audio Mixed-Precision Setting | FLEURS Translation $\Delta\mathrm{chrF}$ vs. FP16 (95% CI) | RAVDESS Emotion Accuracy ($\uparrow$) | $\Delta\mathrm{SER}$ vs. FP16 (Speaker-Clustered CI / $p$-value) | Matched-Bit-Budget Takeaway |
|---|---|---|---|---|
| **7-bit curated allocation** | **+3.28** `[2.08, 4.59]` | 68.95% | **-1.17 pp** `[-2.73, 0.20]` ($p=0.2656$, n.s.) | Outperforms uniform 7-bit (65.62%) |
| **6-bit curated allocation** | **+2.36** `[1.04, 3.62]` | 66.41% | **-3.91 pp** `[-6.05, -1.95]` (**$p=0.0148$, significant**) | Text score rises while emotion already collapses |
| **~4.08-bit matched budget (all schemes)** | Transcription & translation remain stable | Severe degradation | **~ -10.0 pp** (observed across all tested 4-bit schemes) | Paralinguistic & prosodic subspace breaks down |

Experiment `E12-08` reproduces the geometry behind this paradox. Inside an audio LLM's latent space, discrete lexical classes occupy high-amplitude, wide-margin principal directions, so 6-bit or even 4-bit noise cannot push embeddings across lexical boundaries (`E12-08` holds lexical accuracy at `100.0%` with `0.0 pp` drop).

Subtle intonation, breathiness, and affective cues, however, inhabit lower-energy subspaces orthogonal to lexical axes. Even 6-bit step sizes drown those cues (`E12-08` emotion accuracy falls **`-3.6 pp`** at 6-bit and plummets **`-34.0 pp`** at 4-bit).

![Figure 126: Conceptual Sensitivity Spectrum and Safe Precision Boundaries Across the Three Omni Subsystems](../figures_en/fig126_concept_hetero_quant_3subsystems.png)

Consequently, per **Audio Evaluation Red Line #4**, accepting any quantized speech or omni LLM requires mandatory paralinguistic probes (emotion, sarcasm, lexical tone) alongside ASR WER and BLEU/chrF—otherwise teams ship models with rising text scores and flat, emotionally deaf speech understanding.

<a name="sec-12-3-3"></a>

### 12.3.3 Subsystem II: Activation Quantization Boundaries of Audio Encoders (Conformer and Whisper Evidence)

Audio encoders (Conformer, Whisper Encoder, Qwen3-Omni AuT) ingest continuous log-Mel spectrograms whose internal activations span tens of dB between loud vowels and faint high-frequency fricative transients (`/s/`, `/sh/`, `/f/` at 4–7 kHz).

Two primary ablation studies pin down the encoder's safe quantization envelope:

1. **Conformer QAT ablation (Ding et al., Google Research, `arXiv:2203.15952`, Table 1)**: On LibriSpeech, **Conformer-L** (FP32 baseline `2.0% test-clean / 4.6% test-other`) holds exact **`2.0% / 4.6%`** zero-loss WER when weights are INT4 and activations stay **INT8 (`W4A8 / I4WI8A`)**. Dropping activations to **INT4 (`W4A4 / I4WA`)** spikes `test-other` WER by **`+3.6 pp`** to **`8.2%`**, and small-capacity **Conformer-S** doubles its error (`6.1% → 12.1%`, `+6.0 pp`).
2. **Whisper-small PTQ ablation (Söhler et al., `arXiv:2511.08093`, Table 2)**: Against the FP32 baseline (`3.48% test-clean / 11.88% test-other`), GPU **dynamic INT8** (Optimum-Quanto) cuts model size by `-57%` while keeping `test-other` at **`10.65%`** (avoiding static PTQ drift at LayerNorm/Softmax). Coarse 4-bit schemes (GPU bitsandbytes NF4 and CPU HQQ INT4) trim ~70% size but raise noisy `test-other` WER by **`+1.61` to `+2.21 pp`** (to `13.49% / 14.09%`).

Experiment `E12-09` replicates this boundary on $8\ \mathrm{dB}$-SNR synthetic speech containing 4.5–6.5 kHz fricatives. Under `W4A8`, encoder activation SQNR stays at **`26.71 dB`**, reconstructed SI-SDR reaches **`26.57 dB`**, and fricative-band error remains low at **`-18.84 dB`**.

Switching to `W4A4` collapses faint fricatives inside 16 coarse activation levels: activation SQNR plunges to **`8.59 dB`**, reconstructed SI-SDR drops to **`9.89 dB`**, and fricative distortion surges `+16.78 dB` to **`-2.06 dB`**. The practical rule is clear: **keep audio encoders in FP16/BF16, FP8, or dynamic INT8 (`W4A8` with QAT is viable), and avoid `W4A4` or uncalibrated coarse 4-bit PTQ**.

<a name="sec-12-3-4"></a>

### 12.3.4 Subsystem III: The Neural Codec and Vocoder Cliff (Meta `T-Mimi` and `BitTTS`)

The most fragile subsystem of all is the **neural audio codec decoder and vocoder** (HiFi-GAN, BigVGAN, Mimi, Code2Wav) emitting raw 24 kHz waveform samples. Blanket INT4 quantization of the vocoder—even though it represents just 1%–6% of total omni model weights—triggers catastrophic metallic buzzing from four compounding causes:

1. **16-level discretization erases upper harmonics**: Vocoders have narrow channels without an LLM's billion-parameter redundancy; INT4 leaves only $\{-7, \dots, +7\}$ non-zero levels, zeroing small weights that shape upper overtone envelopes.
2. **Transposed-convolution polyphase imbalance and checkerboard aliasing**: Upsampling from $12.5\ \mathrm{Hz}$ to $24{,}000\ \mathrm{Hz}$ ($1920\times$) relies on delicate even/odd polyphase kernel cancellation; 4-bit rounding breaks symmetry and injects periodic checkerboard aliasing near Nyquist.
3. **Phase-error amplification in `Snake` periodic activations**: Modern high-fidelity vocoders like BigVGAN (`arXiv:2206.04658`) model vocal-fold periodicity with:
   $$\mathrm{Snake}_\alpha(x) = x + \frac{1}{\alpha}\sin^2(\alpha x), \qquad \frac{\mathrm{d}}{\mathrm{d}x}\mathrm{Snake}_\alpha(x) = 1 + \sin(2\alpha x) \in [0, 2] \tag{12-13}$$
   Where high-frequency parameter $\alpha$ is large, tiny 4-bit input shifts $\delta x$ modulated by $\sin(2\alpha x)$ excite harsh nonlinear second-harmonic spurs and metallic whistling.
4. **GAN thin-manifold derailment**: Generators shaped by multi-period and multi-resolution discriminators inhabit an ultra-thin natural-waveform manifold; 4-bit PTQ perturbations knock outputs off-manifold into broadband hiss or hard clipping.

Meta's ICASSP 2026 **`T-Mimi`** (Wu et al., `arXiv:2601.20094`, Table 2) supplies gold-standard layer-wise QAT evidence for codec decoders. Replacing Mimi's convolutional decoder with a 12-layer causal Transformer ($T_1 \dots T_{12}$) plus a final linear waveform projection head $L$, they progressively restored FP32 from the output inward (50k-step ablations and converged result):

| T-Mimi Layer-Wise QAT Configuration | Model Size (MiB / Paper MB) | PESQ-WB ($\uparrow$) | STOI ($\uparrow$) | SI-SDR (dB, $\uparrow$) | Key Engineering Insight |
|---|---|---|---|---|---|
| **Full-precision baseline (FP32, converged)** | 155.6 (163.2) | **3.21** | — | — | Unquantized upper bound |
| **$T_{1\text{–}12}$ 4-bit + $L$ 4-bit** (50k steps) | 19.5 (20.4) | **2.32** | 0.96 | 15.82 | **Full 4-bit triggers a -0.89 PESQ cliff** |
| **$T_{1\text{–}12}$ 8-bit + $L$ 8-bit** (50k steps) | 38.9 (40.8) | 2.74 | 0.97 | 18.42 | Uniform 8-bit still loses noticeable quality |
| **$T_{1\text{–}12}$ 8-bit + $L$ FP32** (50k steps) | 48.0 (50.3) | 2.81 | 0.98 | 18.30 | Restoring head $L$ alone recovers +0.07 PESQ |
| **$T_{1\text{–}11}$ 8-bit + $T_{12}$ FP32 + $L$ FP32** (50k steps) | 56.5 (59.2) | 2.96 | 0.98 | 19.87 | Restoring $T_{12}$ jumps +0.15 PESQ & +1.57 dB SI-SDR |
| **$T_{1\text{–}10}$ 8-bit + $T_{11\text{–}12}$ FP32 + $L$ FP32** (final pick) | **65.5 (68.7, -58%)** | **2.99** (50k) / **3.16** (conv.) | **0.98** | 19.62 | **Pareto optimum: -58% size for just -0.05 PESQ** |
| **$T_{1\text{–}9}$ 8-bit + $T_{10\text{–}12}$ FP32 + $L$ FP32** (50k steps) | 74.6 (78.2) | 3.04 | 0.98 | 20.10 | Diminishing returns beyond the final two layers |

Beyond near-lossless audio, this `T-Mimi` setup (`65.5 MiB` = `0.0640 GiB` binary) decodes an `80 ms` chunk on a **Samsung Galaxy S22 phone CPU (XNNPACK)** in just **`4.4 ms`** ($\mathrm{RTF} = \mathbf{0.055}$, ~`18.2×` real time)—a **`9.6×`** speedup (`E12-10` computes `9.57×`) over original CNN-Mimi (`42.1 ms`).

Echoing this floor, Kawamura et al. (Interspeech 2025) explored 1.58-bit ternary QAT for end-to-end JETS + HiFi-GAN in **`BitTTS`** (`arXiv:2506.03515`). While cutting size `83%` to **`4.19 MiB`** (`4.39 MB` decimal), human blind MOS still fell from $3.75 \pm 0.09$ (FP32) to `3.09–3.34` (whereas a size-matched narrow FP32 model collapsed to `~1.20`), reaffirming the perceptual floor on low-bit waveform layers.

![Figure 63: Three-Subsystem Heterogeneous Quantization Ablations — LLM Lexical Blindspot, Conformer W4A8/W4A4, and T-Mimi Layer-Wise Mixed-Precision PESQ](../figures_en/fig63_ch12_hetero_quant_tmimi.png)

Experiment `E12-10` reproduces **Figure 63**'s cliff in pure NumPy on a polyphase upsampler with Snake activations: inner INT8 plus an FP32 tail achieves **`41.54 dB`** SI-SDR and **`-23.19 dB`** high-frequency spurs; uniform INT8 drops `4.21 dB` to **`37.33 dB`**; full INT4 collapses to **`12.45 dB`** while metallic spurs jump `+29.56 dB` to **`+6.37 dB`**.

This yields our book-wide **Three-Subsystem Heterogeneous Quantization Production Law**:

1. **Thinker LLM Backbone**: Prefer **FP8 / INT8** in the cloud and **AWQ / GPTQ INT4 / `Q4_K_M`** on device, but always run paralinguistic probes whenever emotion or prosody matters.
2. **Talker & Audio Encoder**: Keep **FP16 / BF16 / FP8 / dynamic INT8** (`W4A8` via QAT is acceptable); avoid `W4A4` to protect high-frequency fricatives.
3. **Neural Codec Decoder & Vocoder**: Since they represent only `1%–6%` of omni weights, **default to FP16 / FP32 in production**. Only under tight smartphone RAM budgets adopt the `T-Mimi` pattern (inner 8-bit QAT with the final two layers and linear head locked to FP32).

---

<a name="sec-12-4"></a>

## 12.4 `[★★ Advanced]` Few-Step Flow-Matching Distillation and Dynamic Compute for Long Audio

Even after stage disaggregation and heterogeneous quantization, two major compute walls remain. On the generation side, flow-matching and diffusion acoustic models often need 10–32 integration steps (20–64 network evaluations with CFG), inflating TTFA. On the understanding side, 25–50 Hz long audio reaches 90,000–180,000 tokens per hour, overwhelming $O(S^2)$ prefill compute and KV VRAM.

This section dissects 2025–2026 breakthroughs in **few-step flow-matching distillation (1–4 NFE)** and **dynamic long-audio compute (pruning, merging, and periodic early exit)**.

<a name="sec-12-4-1"></a>

### 12.4.1 Few-Step Flow-Matching and Consistency Distillation (1–4 NFE): Consistency, Shortcut, MeanFlow, and LSD

Following global notation `N2`, continuous flow time is denoted $\tau \in [0, 1]$ ($\tau = 0$ is Gaussian prior $\mathbf{z}_0$, $\tau = 1$ is target latent $\mathbf{z}_1$), with source/destination flow endpoints $\tau_{\mathrm{src}}, \tau_{\mathrm{dst}} \in [0, 1]$, strictly distinct from discrete acoustic frame index $t$.

#### Steps 1 & 2: Physical Intuition and 2D Curved-Flow Hand-Worked Comparison

Chapter 8 showed that standard flow matching learns the **instantaneous tangent velocity** $\mathbf{v}_\theta(\mathbf{z}_\tau, \tau) = \frac{\mathrm{d}\mathbf{z}_\tau}{\mathrm{d}\tau}$ at each point along a trajectory. Imagine the path from noise to a clean Mel spectrogram as a winding mountain road. An Euler solver acts like a blindfolded driver flooring the accelerator straight along the car's current heading.

With tiny steps (16–32 steps), the car hugs the curves up to the summit. Forcing two huge straight jumps launches the car off the cliff—audibly heard as shifted formants and hollow, muffled distortion.

**Few-step distillation shares one unifying principle**: instead of predicting only instantaneous heading, train the network to predict the **average chord velocity from $\tau_{\mathrm{src}}$ straight to $\tau_{\mathrm{dst}}$** or the **direct two-time flow map**.

Experiments `E12-12` and `E12-13` illustrate this on a 2D analytic spiral flow starting at $\mathbf{z}_0 = [-1.2, 0.9]^\top$ around attractor $\mathbf{z}_{\mathrm{tgt}} = [1.0, 0.2]^\top$ ($\omega = 2.4$, radial decay $1.6$, exact endpoint $\mathbf{z}_1^* = [1.2321, -0.2042]^\top$). Terminal Euclidean errors compare as follows:

- **2-step naive Euler**: Error explodes to **`2.99541`**, flying completely off-manifold (audible as collapsed spectral envelopes in Listening Group C below).
- **16-step Euler / 2-step midpoint (RK2)**: Errors drop to `0.13762` and `0.61617`, with 16-step RK2 hitting `0.007787`—at the cost of 16–32 forward passes.
- **1-step LSD flow map / 2-step MeanFlow average velocity**: Errors drop to **`2.29e-16`** and **`5.55e-17`** (double-precision machine zero) while simultaneously absorbing CFG's $2\times$ pass tax.

#### Step 3: Zero-Skip Unified Derivation of Five Few-Step Distillation Families

Few-step audio flow and diffusion distillation across 2023–2026 converges into five closely connected mathematical families:

1. **Consistency Models**: Systems such as CoMoSpeech (`2305.06908`) and FlashSpeech (`2404.14700`) learn a self-consistent map $f_\theta(\mathbf{z}_\tau, \tau)$ taking any point along a probability-flow ODE trajectory straight to its endpoint, enforcing cross-time invariance and boundary identity:
   $$f_\theta(\mathbf{z}_\tau, \tau) = f_\theta(\mathbf{z}_{\tau'}, \tau') \quad \forall\,\tau,\tau' \in [0, 1], \qquad f_\theta(\mathbf{z}_1, 1) = \mathbf{z}_1 \tag{12-14}$$
   FlashSpeech pairs latent consistency training with adversarial losses to compress zero-shot TTS to **1–2 steps** (~$20\times$ faster than diffusion baselines).
2. **Rectified Flow Straightening & CFG-Elimination Distillation (e.g., VoiceFlow `2309.05027`, ZipVoice `2506.13053`)**: First reflow pairs $(\mathbf{z}_0, \mathbf{z}_1)$ straighten curved paths; then a single-pass student $\mathbf{v}_\phi(\mathbf{z}_\tau, \tau, \mathbf{c}, w_{\mathrm{cfg}})$ distills the teacher's two-pass classifier-free-guided velocity using Rule N5 Form A ($w_{\mathrm{cfg}} \ge 1$, with $w_{\mathrm{cfg}} = 1$ giving unguided conditional flow):
   $$\mathbf{v}_{\mathrm{cfg}}(\mathbf{z}_\tau, \tau, \mathbf{c}) = w_{\mathrm{cfg}}\,\mathbf{v}_{\mathrm{teach}}(\mathbf{z}_\tau, \tau, \mathbf{c}) - (w_{\mathrm{cfg}} - 1)\,\mathbf{v}_{\mathrm{teach}}(\mathbf{z}_\tau, \tau, \varnothing) \tag{12-15}$$
   Paired with a compact Zipformer backbone, **ZipVoice-Distill** eliminates the $2\times$ CFG tax and reaches up to **$30\times$ speedup** over DiT flow-matching baselines.
3. **Shortcut Models (Frans et al., `arXiv:2410.12557`)**: Condition the velocity field on both current flow time $\tau$ and step size $\delta$, written $\mathbf{s}_\theta(\mathbf{z}_\tau, \tau, \delta)$. As $\delta \to 0$, it reduces to instantaneous flow matching $\mathbf{v}_\theta$; for finite $\delta > 0$, it enforces a clean **binary step-doubling self-consistency**—one stride of $2\delta$ must equal the average of two $\delta$ strides:
   $$\mathbf{s}_\theta(\mathbf{z}_\tau, \tau, 2\delta) = \frac{1}{2}\Bigl[\mathbf{s}_\theta(\mathbf{z}_\tau, \tau, \delta) + \mathbf{s}_\theta\!\bigl(\mathbf{z}_\tau + \delta\,\mathbf{s}_\theta(\mathbf{z}_\tau, \tau, \delta),\; \tau + \delta,\; \delta\bigr)\Bigr] \tag{12-16}$$
   Experiment `E12-13` verifies an exact residual of **`0.0`** on the analytic flow.
4. **MeanFlow Average-Velocity Identity (Geng et al., `arXiv:2505.13447`)**: Under our Rule N2 forward flow ($\tau = 0$ noise $\to \tau = 1$ data, $\tau_{\mathrm{src}} \le \tau_{\mathrm{dst}}$), define the exact average velocity anchored at the **lower endpoint** $\mathbf{z}_{\tau_{\mathrm{src}}}$ as $\mathbf{u}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) \triangleq \frac{1}{\tau_{\mathrm{dst}} - \tau_{\mathrm{src}}}\int_{\tau_{\mathrm{src}}}^{\tau_{\mathrm{dst}}}\mathbf{v}(\mathbf{z}_s, s)\,\mathrm{d}s$. Multiply by $(\tau_{\mathrm{dst}} - \tau_{\mathrm{src}})$ and take the total derivative along the forward flow with respect to the lower endpoint $\tau_{\mathrm{src}}$—applying the product rule on the left and the Fundamental Theorem of Calculus (lower limit) on the right:
   $$\begin{aligned}
   &{-}\mathbf{u}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) + (\tau_{\mathrm{dst}} - \tau_{\mathrm{src}})\,\frac{\mathrm{d}}{\mathrm{d}\tau_{\mathrm{src}}}\mathbf{u}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) \\
   &\qquad = -\mathbf{v}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}), \\
   &\Longrightarrow\quad \mathbf{u}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) \\
   &\qquad = \mathbf{v}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}) + (\tau_{\mathrm{dst}} - \tau_{\mathrm{src}})\!\left(\frac{\partial \mathbf{u}}{\partial \mathbf{z}}\mathbf{v} + \frac{\partial \mathbf{u}}{\partial \tau_{\mathrm{src}}}\right)
   \end{aligned} \tag{12-17}$$
   **Degenerate Limit Check**: As $\tau_{\mathrm{dst}} \to \tau_{\mathrm{src}}$, the product term vanishes and Eq. `(12-17)` reduces to instantaneous flow matching $\mathbf{u} = \mathbf{v}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}})$. At inference, one forward step from noise $\mathbf{z}_0$ gives exact data generation $\mathbf{z}_1 = \mathbf{z}_0 + \mathbf{u}_\theta(\mathbf{z}_0, 0, 1)$; under the original paper's reverse upper-endpoint convention, differentiating with respect to $\tau_{\mathrm{dst}}$ flips the sign to `-` and generates backward via $\mathbf{z}_0 = \mathbf{z}_1 - \mathbf{u}_\theta(\mathbf{z}_1, 0, 1)$. Experiment `E12-13` confirms Eq. `(12-17)` via centered differences with residual **`6.36e-11`**.
5. **JVP-Free Integral MeanFlow (`IntMeanFlow` `2510.07979`), Continuous Flow Maps (`Align Your Flow` `2506.14603`), & Lagrangian Self-Distillation (`LSD` `2505.18825`)**: Computing the Jacobian-vector product $\frac{\partial \mathbf{u}}{\partial \mathbf{z}}\mathbf{v}$ in Eq. `(12-17)` on large speech networks can spike VRAM and destabilize training. **`IntMeanFlow`** replaces JVP with lightweight numerical sub-interval integration of a teacher velocity field (1-NFE token→spec, 3-NFE text→spec), **`Latent MeanFlow`** (`arXiv:2606.18072`) moves MeanFlow into codec latent space for **1-step token-to-waveform generation (`17×` RTF speedup)**, and **`dots.tts`** (`arXiv:2606.07080`) brings CFG-aware MeanFlow into 2B continuous autoregressive TTS. In parallel, **Consistency Flow Matching** (`arXiv:2407.02398`) enforces velocity consistency along straight flows, NVIDIA's **Align Your Flow** (`arXiv:2506.14603`) scales continuous-time flow-map distillation, and Boffi et al. (*How to build a consistency model: Learning flow maps via self-distillation*, NeurIPS 2025, `arXiv:2505.18825`) formulate teacher-free **Lagrangian Self-Distillation (LSD)** constraining the two-time flow map $\mathbf{X}_{\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}}(\mathbf{z}_{\tau_{\mathrm{src}}}) = \mathbf{z}_{\tau_{\mathrm{dst}}}$ via:
   $$\begin{aligned}
   \mathbf{u}_{\mathrm{int}}(\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) &= \frac{1}{\tau_{\mathrm{dst}} - \tau_{\mathrm{src}}}\int_{\tau_{\mathrm{src}}}^{\tau_{\mathrm{dst}}}\mathbf{v}_{\mathrm{teach}}(\mathbf{z}_s, s)\,\mathrm{d}s, \\
   \frac{\partial}{\partial \tau_{\mathrm{dst}}}\mathbf{X}_{\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}}(\mathbf{z}_{\tau_{\mathrm{src}}}) &= \mathbf{v}\!\left(\mathbf{X}_{\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}}(\mathbf{z}_{\tau_{\mathrm{src}}}),\, \tau_{\mathrm{dst}}\right)
   \end{aligned} \tag{12-18}$$
   Kyutai's **CALM** (`arXiv:2509.06926`) and 100M **Pocket-TTS** attach a compact MLP LSD head atop a continuous VAE to hit **`6×` real time** and ~`200 ms` TTFA on 2 M4 CPU cores (detailed in Chapter 15). Complementarily, **`DMD2`** (Yin et al., `arXiv:2405.14867`, improved Distribution Matching Distillation without expensive regression pairs) powers **`DMOSpeech`** (`arXiv:2410.11097`) and **`DMOSpeech 2`** (`arXiv:2507.14988`, adding GRPO duration RL) to surpass multi-step diffusion TTS teachers in just 2–4 steps.

The table below compares seven representative 2023–2026 few-step audio flow, consistency, and distribution-matching distillation families:

| Representative System | Verified Source | Core Few-Step Distillation Mechanism | Target Steps (NFE) | Reported Speedup / Latency |
|---|---|---|---|---|
| **CoMoSpeech** | `arXiv:2305.06908` | Consistency distillation for diffusion TTS | 1 step | ~`150×` faster than diffusion baseline |
| **FlashSpeech** | `arXiv:2404.14700` | Latent Consistency Model (LCM) + adversarial loss | 1–2 steps | ~`20×` faster than zero-shot diffusion TTS |
| **Consistency FM / Align Your Flow** | `2407.02398` / `2506.14603` | Straight-flow velocity consistency & continuous-time flow-map distillation | 1–4 steps | Unifies straight flows and continuous-time flow maps |
| **ZipVoice-Distill** | `arXiv:2506.13053` | Zipformer velocity field + CFG-elimination distillation | 4–8 steps (single-pass) | Eliminates $2\times$ CFG tax; up to **`30×`** faster than DiT CFM |
| **DMD2 → DMOSpeech 1 / 2** | `2405.14867` / `2410.11097` / `2507.14988` | Distribution matching distillation + metric opt / GRPO duration | 2–4 steps | Few-step zero-shot TTS surpassing multi-step diffusion teachers |
| **IntMeanFlow / Latent MeanFlow** | `2510.07979` / `2606.18072` | JVP-free integral velocity / 1-step codec-latent MeanFlow | **1–3 steps** | Avoids JVP VRAM spikes; **`17×` RTF speedup** token-to-waveform |
| **CALM / Pocket-TTS** | `2509.06926` / `2505.18825` | Continuous VAE + compact MLP Lagrangian Self-Distillation (LSD) | **1–few steps** | 100M model hits **`6×` real time** and ~`200 ms` TTFA on 2 M4 CPU cores |

#### Steps 4 & 5: Visual Guide, RTFx Accounting, and Failure Boundaries

![Figure 61: Trajectory Truncation Error and RTFx Speedup Across NFE for OT-CFM vs. Shortcut / MeanFlow / LSD](../figures_en/fig61_ch12_fewstep_distill_nfe.png)

Looking at **Figure 61** and `E12-13` (assuming `3.2 ms` per forward pass and an `80 ms` chunk hop): classic 16-step OT-CFM with CFG (32 NFE) needs `102.4 ms` per chunk, giving $\mathrm{RTF} = \mathbf{1.28} > 1$ (non-real-time). Cutting to 4-step CFG-free distillation drops RTF to `0.16`.

Two-step IntMeanFlow or Shortcut reaches **`RTF = 0.08`** (`12.5×` real time), and 1-step Latent MeanFlow or LSD drops all the way to **`RTF = 0.04`** (`25.0×` real time—a **`32.0×`** speedup over 16-step CFG).

> **Failure Boundary**: Single-step distillation is sensitive to teacher trajectory curvature and high-frequency stochastic texture. In dense background soundscapes, broadband fricatives, or multi-speaker scenes, 1-step outputs can sound dull or overly smooth; production systems often choose **2–4 steps (2–4 NFE)** as the quality-latency sweet spot.

<a name="sec-12-4-2"></a>

### 12.4.2 Dynamic Token Pruning and Periodic Early Exit for Long Audio: `Triage`, `AudioTETRIS`, `SPAR-K`, and `AudioKV`

Long-form understanding, meeting transcription, and full-duplex video calls contain long stretches of silence, sustained vowels, and stationary background noise. Even at 25–50 Hz, one hour of audio produces 90,000–180,000 tokens, overwhelming $O(S^2)$ prefill latency and KV VRAM. In 2026, researchers attacked this bottleneck across four complementary fronts—before prefill, inside decoder layers, across network depth, and across KV layers:

1. **Pre-LLM closed-form linear pruning — `Triage` (Park et al., `arXiv:2609.38878`)**: Remarkably, each audio token's aggregated cross-layer attention importance $a_t$ inside the LLM can be predicted accurately by a linear probe on the audio encoder's output vector $\mathbf{h}_t$ *before the LLM even runs*. Fitting one closed-form ridge regression on a tiny unlabeled calibration set drops redundant tokens prior to prefill:
   $$\mathbf{w}^* = \bigl(\mathbf{H}^\top \mathbf{H} + \lambda \mathbf{I}\bigr)^{-1}\mathbf{H}^\top \mathbf{a}, \qquad \hat{a}_t = \mathbf{h}_t^\top \mathbf{w}^*, \qquad \Delta \mathrm{FLOP}_{\mathrm{attn}} = 1 - \rho_{\mathrm{keep}}^2 \tag{12-19}$$
   In evaluation, `Triage` expanded **Qwen2.5-Omni-3B**'s effective audio window from **22 minutes to 62 minutes** (~$2.8\times$). Experiment `E12-14` reproduces this closed-form probe at keep ratio $\rho_{\mathrm{keep}} = 0.355$: test $R^2 = \mathbf{0.809}$, capturing **`79.38%`** of true attention mass (near the `79.63%` oracle ceiling), extending the window from `22.0 min` to **`61.97 min`**, and cutting quadratic prefill attention FLOPs by **`87.4%`**.
2. **Acoustic geometric transition pruning — `AudioTETRIS` (`arXiv:2610.13600`)**: Uniform frame striding or text-style attention pruning discards speech's highest-information events—brief 20–40 ms **consonant bursts and phoneme transitions**. `AudioTETRIS` scores each encoder frame by its first-order geometric transition norm as a training-free acoustic prior, progressively pruning flat steady-state frames inside the decoder:
   $$g_t = \bigl\|\mathbf{h}_t - \mathbf{h}_{t-1}\bigr\|_2 + \bigl\|\mathbf{h}_{t+1} - \mathbf{h}_t\bigr\|_2 \tag{12-20}$$
   On **Qwen2-Audio-7B** and **Phi-4-Multimodal**, pruning **`75%`** of audio tokens keeps accuracy close to the full baseline. On a 120-frame sequence with sustained vowels and 10 brief consonant bursts (`E12-15`, 75% pruned), uniform $4\times$ striding recalls only **`30.0%`** of bursts (`31.62%` transition energy), whereas `AudioTETRIS` achieves **`100.0%`** burst recall (**`88.09%`** energy). Relatedly, `RAMP` (*Regime-Aware Merge-Prune*, Findings of EMNLP 2026) combines bipartite $L_2$ encoder merging with post-projector centroid pruning for Audio Flamingo 3; `AudioScorer` (`2610.26258`) performs query-aware gradient-saliency pruning; and `A-PACK` (`2608.08794`) delays audio pruning in audiovisual omni models using local audiovisual synergy.
3. **Scheduled periodic early exit — `SPAR-K` (`arXiv:2603.09215`) & hierarchical KV budgeting — `AudioKV` (`arXiv:2604.06694`)**: Naively porting text early-exit to autoregressive speech triggers snowballing **acoustic KV drift** because skipped upper layers leave missing or stale KV entries for future frames. `SPAR-K` instead applies modality-aware **periodic alternating early exit**: most acoustic frames exit at intermediate layer $L_{\mathrm{exit}}$, while every $P$-th frame executes full depth $L_{\mathrm{lyr}}$ to refresh and recalibrate KV state. Complementarily, **`AudioKV`** exploits strong local redundancy in shallow audio layers versus global semantics in deep layers, pruning shallow layers aggressively ($\rho_{\mathrm{sh}}$) while preserving deep layers ($\rho_{\mathrm{dp}}$):
   $$e_t = \begin{cases}
   \kappa_{\mathrm{ref}}\, e_{t-1}, & t \equiv 0 \pmod{P} \text{ (full refresh)}, \\
   \lambda_{\mathrm{kv}}\, e_{t-1} + \delta_{\mathrm{sh}}, & \text{otherwise (exit at } L_{\mathrm{exit}}\text{)},
   \end{cases} \qquad
   \frac{M_{\mathrm{AudioKV}}}{M_{\mathrm{full}}} = \frac{L_{\mathrm{sh}}\rho_{\mathrm{sh}} + (L_{\mathrm{lyr}} - L_{\mathrm{sh}})\rho_{\mathrm{dp}}}{L_{\mathrm{lyr}}} \tag{12-21}$$
   Experiment `E12-16` simulates 120 streaming frames on a 32-layer backbone ($L_{\mathrm{exit}} = 16, P = 4$). Naive continuous early exit drifts up to **`0.9994`**, whereas `SPAR-K`'s periodic refresh clamps peak drift to **`0.1815`** (**`5.51×`** lower) while still saving **`37.5%`** layer compute. Pairing this with `AudioKV` (25% retention in the first 12 layers, 60% in the last 20) shrinks a 16K KV cache from `2048.0 MiB` to **`960.0 MiB`** (**`53.12%`** saved).

![Figure 62: Compute Reduction vs. Accuracy Curves for Dynamic Long-Audio Pruning (Triage / AudioTETRIS) and Periodic Early Exit (SPAR-K)](../figures_en/fig62_ch12_dynamic_token_pruning.png)

**Figure 62** illustrates three orthogonal compression axes: `Triage` and `AudioTETRIS` trim temporal redundancy along sequence length $S$, `SPAR-K` trims depth redundancy along layer count $L_{\mathrm{lyr}}$, and `AudioKV` compresses cross-layer historical memory.

---

<a name="sec-12-5"></a>

## 12.5 On-Device and Edge Omni Deployment: Runtime Stacks, Sliding KV Shifts, and Heterogeneous Silicon Realities

Bringing real-time omni voice interaction to laptops, phones, automotive cabins, or browser tabs leaves behind 80 GiB HBM3 racks for 4–16 GiB unified memory, no discrete GPU, and few-watt mobile thermal envelopes.

This section examines on-device omni runtime architecture (using `llama.cpp-omni` as a concrete reference), surveys the edge framework ecosystem, and unpacks real deployment pitfalls on Apple Silicon, Qualcomm Hexagon, and NVIDIA Jetson.

<a name="sec-12-5-1"></a>

### 12.5.1 Dissecting `llama.cpp-omni`: Five-GGUF Splitting, Three-Thread Async Pipelining, and Sliding KV + RoPE Shifting

OpenBMB's **`llama.cpp-omni`** is a pure C++/ggml full-duplex edge omni runtime extending upstream `llama.cpp` (whose core ships the unified **`libmtmd`** audio/vision adapter and `llama-tts` for standard multimodal inference) for MiniCPM-o 4.5. A line-by-line C++ walkthrough of `tools/omni/` lives in Research Handbook **HB-04**; here we focus on its generalizable architecture and core mathematics:

1. **Five-GGUF modular splitting + standalone Token2Wav**: The monolithic PyTorch checkpoint is surgically split into five independently quantized and scheduled GGUF modules: (1) **VPM** (SigLIP2 vision encoder + Resampler), (2) **APM** (Whisper-medium audio encoder + 16 kHz streaming Mel front-end + audio projector), (3) **LLM** (Qwen3-8B backbone, independently selectable as `Q8_0` or `Q4_K_M`), (4) **TTS** (20-layer 768-dim acoustic LM, kept FP16), and (5) **Projector** (2-layer `4096 → 768 → 768` hidden-state bridge MLP). Waveform synthesis runs in a pure C++/ggml CosyVoice2 **Token2Wav** engine (causal CFM DiT + HiFT) using a **28-token sliding window (25 main tokens + 3 lookahead tokens, equal to `120.0 ms` algorithmic lookahead at 25 Hz)** to emit 24 kHz PCM. This modular layout directly implements §12.3's heterogeneous quantization law.
2. **Three-thread asynchronous pipeline**: Three parallel threads decouple execution—`llm_thread` ingests real-time AV embeddings and streams text plus hidden states, `tts_thread` reads projected states and batches every 25 acoustic tokens, and `t2w_thread` asynchronously synthesizes 25-token chunks into waveforms, linked via thread-safe `text_queue` and an atomic `break_event` barge-in signal. With per-turn stage times $T_{\mathrm{LLM}}, T_{\mathrm{TTS}}, T_{\mathrm{T2W}}$, serial latency and pipelined throughput gain satisfy:
   $$T_{\mathrm{serial}} = T_{\mathrm{LLM}} + T_{\mathrm{TTS}} + T_{\mathrm{T2W}}, \qquad T_{\mathrm{pipe}} = \max\!\bigl(T_{\mathrm{LLM}},\, T_{\mathrm{TTS}},\, T_{\mathrm{T2W}}\bigr), \qquad G_{\mathrm{pipe}} = \frac{T_{\mathrm{serial}}}{T_{\mathrm{pipe}}} \tag{12-22}$$
3. **CoreML Apple Neural Engine (ANE) heterogeneous offload**: On macOS and iOS, the FP16 visual VPM + Resampler compiles to `.mlmodelc` and runs on the low-power ANE, leaving bandwidth-hungry LLM, TTS, and Token2Wav workloads on the Metal GPU in parallel. Measured end-to-end latency for the full 9B omni stack stays **`< 650 ms` on Apple M4 Max** and **`< 550 ms` on RTX 4090**. On a single RTX 4090, INT4 lifts MiniCPM-o 4.5 LLM throughput from `154.3 tok/s` (BF16) to `212.3 tok/s` while keeping full runtime RAM under `12 GiB`.

#### Sliding-Window KV Eviction Hysteresis and RoPE Suffix Position Shifting (Core Derivation)

During multi-ten-minute on-device full-duplex calls, unbounded KV growth quickly exhausts consumer RAM. Conversely, evicting one token on every incoming step forces constant cache compaction and audio jitter. `llama.cpp-omni` resolves this with **dual-watermark hysteresis eviction + unit-level pruning + RoPE suffix left-shifting**:

- Permanently pin the leading $N_{\mathrm{keep}}$ system-prompt and speaker-anchor tokens.
- Set a **high watermark $H_{\mathrm{hi}} = 4000$** and **low watermark $H_{\mathrm{lo}} = 3500$**. Whenever cache length $n_{\mathrm{past}} > H_{\mathrm{hi}}$, evict whole oldest 1-second multimodal units after the pinned prefix (dropping $N_{\mathrm{disc}}$ tokens total) until $n_{\mathrm{past}} \le H_{\mathrm{lo}}$.
- **Critical geometric step — RoPE suffix shifting**: Simply erasing slots $[N_{\mathrm{keep}}, N_{\mathrm{keep}} + N_{\mathrm{disc}})$ is broken. Surviving historical keys $\mathbf{k}_n$ were cached *after* multiplying by original rotation $\mathbf{R}(n)$ ($n \ge N_{\mathrm{keep}} + N_{\mathrm{disc}}$). If incoming queries rotate by compacted index $m' = m - N_{\mathrm{disc}}$ via $\mathbf{R}(m')$ while surviving keys keep old angles $n$, their inner product suffers a phantom **$N_{\mathrm{disc}}$-token RoPE phase hole**.

Using 2D rotation orthogonality $\mathbf{R}(\theta_1)^\top \mathbf{R}(\theta_2) = \mathbf{R}(\theta_2 - \theta_1)$ (Chapter 0 §0.2.5), left-multiplying every surviving suffix key by inverse rotation $\mathbf{R}(-N_{\mathrm{disc}})$ (the `llama.cpp` position shift by $-N_{\mathrm{disc}}$) preserves exact relative-position inner products between shifted query $m' = m - N_{\mathrm{disc}}$ and shifted key $n' = n - N_{\mathrm{disc}}$:

$$\begin{aligned}
\bigl\langle \mathbf{R}(m - N_{\mathrm{disc}})\mathbf{q},\; \mathbf{R}(n - N_{\mathrm{disc}})\mathbf{k} \bigr\rangle
&= \mathbf{q}^\top \mathbf{R}(m - N_{\mathrm{disc}})^\top \mathbf{R}(n - N_{\mathrm{disc}})\,\mathbf{k} \\
&= \mathbf{q}^\top \mathbf{R}\bigl((n - N_{\mathrm{disc}}) - (m - N_{\mathrm{disc}})\bigr)\mathbf{k} \\
&= \mathbf{q}^\top \mathbf{R}(n - m)\,\mathbf{k} = \bigl\langle \mathbf{R}(m)\mathbf{q},\; \mathbf{R}(n)\mathbf{k} \bigr\rangle
\end{aligned} \tag{12-23}$$

**Degenerate Limit and Numerical Verification (`E12-17`)**: Feeding 45 real-time 1-second multimodal units (100 tokens each) into a sliding window ($N_{\mathrm{keep}} = 256, H_{\mathrm{hi}} = 4000, H_{\mathrm{lo}} = 3500$) triggers exactly **2 hysteresis evictions**, discards `1200` expired tokens, and stabilizes at $n_{\mathrm{past}} = \mathbf{3556}$ while tracking a global offset of `1200`.

Testing 64-dim random query/key dot products via Chapter 0's 1D RoPE rotation at $m = 3850, n = 3610, N_{\mathrm{disc}} = 600$ confirms that suffix shifting per Eq. `(12-23)` preserves inner products within **`4.09e-13`**. Omitting the shift induces a **`2.6508`** phase-hole error—rapidly causing babbling or repetition loops in long conversations.

![Figure 127: Conceptual Diagram of llama.cpp-omni Five-GGUF Split, Three-Thread Async Queues, and 4000/3500 Sliding KV + RoPE Suffix Shifting](../figures_en/fig127_concept_llamacpp_omni_sliding_kv.png)

Read **Figure 127** left to right: five-GGUF heterogeneous quantization, three-thread decoupled queues, and `4000/3500` watermark RoPE shifting work together to enable indefinite full-duplex dialogue on consumer devices. In `E12-18`, for per-turn stage times of `240 ms` (LLM), `140 ms` (TTS), and `110 ms` (Token2Wav), serial execution takes `490 ms`, whereas three-thread pipelining per Eq. `(12-22)` overlaps stages down to the `240 ms` bottleneck—a **`2.042×`** steady-state speedup.

<a name="sec-12-5-2"></a>

### 12.5.2 Mobile, Desktop, and Browser On-Device Ecosystem Landscape

Beyond `llama.cpp-omni`, the 2025–2026 edge speech and omni deployment stack spans smartphones, desktops, embedded boards, and web browsers:

1. **Google Gemma 3n & Gemma 4 + LiteRT (formerly TFLite)**: Smartphone multimodal benchmarks. **Gemma 3n** (E2B: ~5B total / 2B active; E4B: ~8B total / 4B active) integrates a USM audio encoder (~`372 MiB`, `390 MB` decimal) and MobileNet-v5 vision branch, using **MatFormer** elastic sub-networks and **Per-Layer Embeddings (PLE) CPU RAM offload** to run offline in **`1.5–3.0 GiB` active RAM** (`E12-18` accounts `2.726 GiB` for E4B). On flagship Android phones (LiteRT-LM INT4), text TTFT reaches `8.3 ms` (TPU) / `25.9–27.1 ms` (GPU/CPU) with `49–350 ms` end-to-end latency. The 2026 successor **Gemma 4** (`arXiv:2607.02770`) moved to **Apache-2.0**, with one critical modality boundary: **only `E2B`, `E4B`, and `12B Unified` support native audio** (`26B-A4B` and `31B` are vision+text only). For ANE efficiency comparisons, **Apple AFM 2025** (`arXiv:2507.13575`) documents cross-layer KV sharing and 2-bit QAT on ~3B on-device text+vision models (note that `2507.13575` does not disclose a native end-to-end speech codec).
2. **`whisper.cpp`, `llama.cpp` (`libmtmd`), `faster-whisper`, and `mlx-audio`**: Four workhorse runtimes spanning laptops, edge servers, and Apple Silicon. **`whisper.cpp`** (MIT) runs quantized Whisper in zero-dependency C/C++ across CPU, Metal, CUDA, and CoreML; upstream **`llama.cpp` (`libmtmd`)** (MIT) unifies C/C++ audio/image adapters with GGUF decoding; **`faster-whisper`** (MIT) leverages CTranslate2 INT8 batching as the default high-throughput Whisper server/edge engine. On Apple Silicon, unified memory removes CPU↔GPU copy stalls for **`mlx-audio`** (unified local STT/TTS/S2S), Kyutai's native **`moshi-mlx`** (`moshiko-mlx-q4`), and GIL-free **Rust Candle**, running real-time full-duplex Moshi locally on MacBook Pro M3.
3. **`sherpa-onnx` (cross-platform zero-GPU voice Swiss Army knife)**: Built on C++ ONNX Runtime with 12+ language bindings, covering Zipformer / Whisper / SenseVoice / Parakeet streaming ASR, VITS / Piper / Kokoro TTS, Silero VAD, and speaker diarization across Android, iOS, HarmonyOS, Raspberry Pi, RISC-V, and Ascend/Rockchip/Axera edge NPUs.
4. **ExecuTorch, Alibaba MNN, and WebGPU / Transformers.js**:
   - **ExecuTorch** (PyTorch's official edge runtime targeting XNNPACK / CoreML / Vulkan / Qualcomm QNN) ships official mobile runners for Whisper, Gemma 3n, Voxtral, and Parakeet.
   - **Alibaba MNN** (`MNN-LLM / MNN-Chat`) runs Qwen2.5-Omni (3B/7B), Qwen3-Omni, Qwen2-Audio, CosyVoice, and offline digital-human TaoAvatar natively on Android/iOS.
   - **Transformers.js + ONNX Runtime Web + WebGPU** compiles Q8/INT8 ONNX models to browser WebGPU compute shaders (falling back to WASM), combining Web Audio API and IndexedDB caching for zero-server, privacy-preserving browser voice—running 24 kHz **Kokoro-82M** TTS and KV-cached **Moonshine** streaming ASR directly inside a tab.
5. **Ultra-lightweight edge voice, omni, and audio-generation anchors**: Compact specialists shine on tight hardware. For TTS: **Kokoro-82M** (Apache-2.0, StyleTTS2 + iSTFTNet, A100 RTF `~0.03`), **Supertonic-3** (`arXiv:2503.23108`, 99M G2P-free flow matching, **`167×`** real time on M4 Pro), **Kyutai Pocket-TTS** (100M continuous CALM+LSD, **`6×`** real time / `~200 ms` TTFA on 2 M4 CPU cores), and **KittenTTS v2** (7M Pico running real time on one mobile CPU core in `38–48 MiB` RAM). For ASR: **Moonshine Tiny** (27M, ditching Whisper's 30 s zero-padding for `~50 ms` edge TTFT and `5×` less compute on 10 s clips), **SenseVoice-Small** (234M non-AR, **`299×–382× RTFx`** on Apple ANE/GPU), and **Parakeet-TDT-0.6B** (160 ms streaming). Edge audio generation and compact omni stacks further include **Stable Audio Open Small** (341M Arm-optimized mobile audio generator) and **Liquid AI LFM2 / LFM3-Audio** (hybrid low-latency edge audio models).

> **Four-Layer Edge & Serving Commercial License Warnings (Full `L01–L25` Audit in [Chapter 13 §13.5](13_evaluation-benchmarks-selection.md#sec-13-5))**
>
> - **`Higgs Audio v2 / v3` (`L16`)**: v2 Community License caps commercial use at `≤100k` AAU alongside Llama 3 terms; v3 weights are Research & Non-Commercial (with an attribution-only Creator Use Grant), so commercial APIs or embedded products require a paid license.
> - **`KittenTTS v2` & `Supertonic-3` (`L22`)**: Despite Apache-2.0 and MIT code, `KittenTTS v2` weights carry the **Stellon Labs Community License** and `Supertonic-3` weights carry use-restricted **BigScience Open RAIL-M**.
> - **`Kyutai Pocket-TTS` (`L22` / `L13`)**: MIT code with **gated `CC-BY-4.0`** weights—requires `HF_TOKEN` acceptance and attribution, yet remains commercially usable (not NC).
> - **`Liquid AI LFM2 / 3-Audio` (`L15`) & `Stable Audio Open Small` (`L17`)**: Both enforce strict revenue ceilings—`LFM Open License v1.0` allows free commercial use only up to **`≤$10M USD`** annual revenue, while Stability AI Community License caps free commercial use at **`<$1M ARR`**.

<a name="sec-12-5-3"></a>

### 12.5.3 Heterogeneous Edge Silicon Deployment Realities and Engineering Constraints

Edge deployment succeeds or fails on hardware-algorithm alignment. The table below summarizes real bottlenecks and mitigations across the three primary edge accelerator platforms:

| Edge Hardware Platform | Primary Software Stack | Core Audio / Omni Strengths | Real Bottlenecks & Frequent Engineering Traps |
|---|---|---|---|
| **Apple Silicon** (M/A-series Metal + ANE) | `MLX`, `llama.cpp` (Metal), CoreML, Rust Candle | Zero-copy unified memory removes inter-stage transfer stalls; ultra-low-power ANE excels at always-on VAD / ASR / ViT offload | **ANE 4-bit fallback trap**: Apple Neural Engine strongly prefers FP16 / INT8, so **INT4 weights often silently fall back to Metal GPU**; CoreML requires static or bucketed shapes |
| **Qualcomm Hexagon NPU** (Snapdragon mobile/PC) | Qualcomm QNN SDK (HTP), LiteRT, ExecuTorch QNN Delegate | HMX matrix engine delivers high efficiency (TOPS/W) for INT8 and W8A16 Conformer/USM encoders and quantized LLM decode | **Missing DSP front-end ops**: STFT and Mel filterbanks often lack native NPU kernels and must heterogeneously fall back to CPU; omni pipelines need manual subgraph partitioning and static shape alignment |
| **NVIDIA Jetson Orin** (Nano / NX / AGX) | JetPack, TensorRT, TensorRT-LLM, Triton | Cloud-identical CUDA / TensorRT toolchain supporting dynamic shapes, FP16/INT8/FP8, and on-GPU spectral front-ends | High power envelope (7–60 W vs. 2–5 W phone NPU); Orin Nano 8 GiB caps models at $\le 4\mathrm{B}$ quantized (e.g., Gemma 3n E4B), while full 7B–9B omni needs AGX Orin (32/64 GiB) |

![Figure 64: On-Device and Edge Omni Deployment Landscape — Memory Footprint vs. First-Audio Latency (llama.cpp-omni, Gemma 3n LiteRT, Moshi MLX, T-Mimi)](../figures_en/fig64_ch12_edge_llamacpp_ram_latency.png)

Use **Figure 64** to anchor product hardware tiers along memory (horizontal) and TTFA (vertical): spanning from the `65.5 MiB` (`0.0640 GiB`; `68.7 MB` decimal) `T-Mimi` mobile codec and 1.5–3 GiB `Gemma 3n LiteRT` up to 9–11 GiB `llama.cpp-omni` 9B full-duplex.

For runnable end-to-end quantized serving recipes—covering `vLLM-Omni` FP8 with Prometheus TTFA alerts, `SGLang-Omni` RadixAttention FP8, `llama.cpp-omni` 5-GGUF, and `sherpa-onnx` CPU fallback—proceed to Layer-2 Capstone [**Handbook 07 (HB-07), Workshop 2 §3.4**](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md).

---

<a name="sec-12-6"></a>

## 12.6 Failure Boundaries, 8 Deterministic Listening Audios, and 18 Zero-GPU Exercises (E12-01 – E12-18)

<a name="sec-12-6-1"></a>

### 12.6.1 Chapter-Wide Failure-Boundary Ledger

The table below condenses each engineering module in this chapter into a one-sentence falsifiable failure boundary and its concrete engineering remedy:

| Mechanism Module | Valid Operating Premise | One-Sentence Falsifiable Failure Boundary | Engineering Remedy / Alternative |
|---|---|---|---|
| **Roofline BW Cap & Mean $\overline{\mathrm{RTF}}$ Gate** | Steady-state load with CUDA Graphs enabled and headroom in VRAM | Average $\mathrm{RTF} < 1$ (e.g., `0.91`) still triggers consecutive playback stalls on a single scheduling spike; tracking $\mathrm{TTFB}$ alone is fooled by 44-byte WAV headers by hundreds of ms | Enforce p95/p99 $\mathrm{TTFA}$, $\mathrm{ICL}$ jitter, and zero-stall $\mathrm{Goodput}_{\mathrm{SLO}}$ gates, sizing to $\min(C_{\max}^{\mathrm{BW}}, C_{\max}^{\mathrm{VRAM}})$ |
| **Serial Single-GPU Co-Location or Imbalanced SM Split** | Ultra-low concurrency ($C = 1\text{–}2$) lab tests | Serial LM + vocoder sharing halves p99 goodput under HoL blocking at high concurrency; starving the Codec partition (e.g., `116/16 SM`) triggers vocoder starvation | Use `vLLM-Omni` / `SGLang-Omni` cross-GPU disaggregation for large clusters; use `VoxServe` balanced SM splits (e.g., `100/32 SM`) + full-GPU urgent preemption on single GPUs |
| **Uniform Full-Model INT4 & Text-Only Acceptance** | Text-only QA LLMs with no waveform synthesis | The LLM hits the lexical blindspot at 6-bit (text rises while emotion drops `-3.91 pp`); encoder `W4A4` destroys fricatives; full-INT4 vocoders drop PESQ from `3.21` to `2.32` with metallic buzz | Enforce the three-subsystem law: LLM quantized with paralinguistic probes; encoder in FP16/INT8/`W4A8`; vocoder in FP16/FP32 or `T-Mimi` (last 2 layers + head FP32) |
| **Aggressive 1-Step Distillation & Naive Early Exit** | Straight flows and short steady-state utterances | Undistilled 2-step Euler flies off curved flows; unrefreshed text-style early exit snowballs autoregressive speech KV drift | Target the 2–4 NFE sweet spot with MeanFlow / `IntMeanFlow` / Shortcut / LSD; pair early exit with `SPAR-K` periodic full refresh and `Triage` / `AudioTETRIS` pruning |
| **Unshifted Sliding KV & Blind ANE 4-bit Offload** | Very short single-turn prompts or pure CPU/Metal runs | Evicting old KV blocks without $-N_{\mathrm{disc}}$ suffix shifting creates a RoPE phase hole causing repetition collapse; Apple ANE silently falls back to GPU on INT4 weights | Use `4000/3500` hysteresis eviction + synchronized RoPE suffix left-shift; keep ANE offloads in FP16/INT8 and explicitly partition STFT/Mel off Qualcomm NPU |

<a name="sec-12-6-2"></a>

### 12.6.2 Eight Deterministic Zero-GPU Listening Audios (Quantization Cliff, Encoder Fricatives, and Few-Step Distillation)

The 8 deterministic 16 kHz mono WAV files below are synthesized by [`generate_ch12_audio.py`](../codes/chapters/ch12/examples/generate_ch12_audio.py) using this chapter's three pure-NumPy kernels. Each experiment group shares one explicit export gain (avoiding per-file peak normalization so level and distortion differences stay audible), with SHA-256 hashes locked in [`MANIFEST.json`](../codes/chapters/ch12/audio/MANIFEST.json). **Lower your playback volume first**, and listen to each group's reference clip before comparing variants:

| Experiment Group & Shared Gain | Listening Audio Link (2.56 s, 16 kHz Mono) | RMS / Peak Level (dBFS) | Objective Diagnostics & Key Audible Phenomena |
|---|---|---|---|
| **Group A · Vocoder Quantization Cliff** (shared gain `1.0482`) | [ch12_ref_fp32_speech.wav](../codes/chapters/ch12/audio/ch12_ref_fp32_speech.wav) | $-14.836$ / $-2.445$ | Clean FP32 reference speech: crisp fundamental harmonics and clean 4.3–5.7 kHz fricatives |
| **Group A · Vocoder Quantization Cliff** (shared gain `1.0482`) | [ch12_vocoder_mixed_int8_fp32tail.wav](../codes/chapters/ch12/audio/ch12_vocoder_mixed_int8_fp32tail.wav) | $-14.824$ / $-2.414$ | `T-Mimi` mixed precision (inner INT8 + waveform-adjacent FP32 tail): SI-SDR **`38.63 dB`**, HF spurs `-10.66 dB`, smooth and natural |
| **Group A · Vocoder Quantization Cliff** (shared gain `1.0482`) | [ch12_vocoder_full_int4_buzz.wav](../codes/chapters/ch12/audio/ch12_vocoder_full_int4_buzz.wav) | $-14.534$ / $-1.412$ | Naive full-INT4 vocoder (Snake periodic activation + polyphase upsampling): SI-SDR plunges to **`10.10 dB`**, HF spurs surge to **`+17.87 dB`**, harsh metallic buzz |
| **Group B · Encoder Fricative Degradation** (shared gain `0.9892`) | [ch12_encoder_w4a8_fricative_clean.wav](../codes/chapters/ch12/audio/ch12_encoder_w4a8_fricative_clean.wav) | $-15.580$ / $-1.625$ | Audio encoder `W4A8` (8 dB SNR noisy fricative): SI-SDR **`24.03 dB`**, fricative-band error `-15.94 dB`, clear sibilant contour |
| **Group B · Encoder Fricative Degradation** (shared gain `0.9892`) | [ch12_encoder_w4a4_fricative_degraded.wav](../codes/chapters/ch12/audio/ch12_encoder_w4a4_fricative_degraded.wav) | $-15.807$ / $-1.412$ | Audio encoder `W4A4` (4-bit activation clipping): SI-SDR falls to **`8.86 dB`**, fricative error worsens to **`-1.01 dB`**, smeared grainy sibilants |
| **Group C · Few-Step ODE Distillation** (shared gain `0.5254`) | [ch12_ode_16step_reference.wav](../codes/chapters/ch12/audio/ch12_ode_16step_reference.wav) | $-15.437$ / $-4.804$ | 16-step curved-flow midpoint ODE reference: accurate formant transitions at highest compute cost |
| **Group C · Few-Step ODE Distillation** (shared gain `0.5254`) | [ch12_ode_2step_naive_euler_collapse.wav](../codes/chapters/ch12/audio/ch12_ode_2step_naive_euler_collapse.wav) | $-11.355$ / $-1.412$ | Naive 2-step Euler (undistilled): mean latent error `4.3203`, SI-SDR vs. 16-step collapses to **`-2.74 dB`**, severely warped muffled timbre |
| **Group C · Few-Step ODE Distillation** (shared gain `0.5254`) | [ch12_ode_2step_meanflow_clean.wav](../codes/chapters/ch12/audio/ch12_ode_2step_meanflow_clean.wav) | $-15.424$ / $-4.829$ | 2-step MeanFlow / consistency distilled solver: latent error **`0.0`**, SI-SDR vs. 16-step reaches **`43.26 dB`**, pure fidelity in $8\times$ fewer steps |

<a name="sec-12-6-3"></a>

### 12.6.3 Eighteen Zero-GPU Exercises (E12-01 – E12-18)

All 18 deterministic pure-NumPy, zero-GPU exercises run through [`chapter12_experiments.py`](../codes/chapters/ch12/chapter12_experiments.py). Execute the commands below from the repository root to verify all 18 numerical checks and all 8 WAV digests in under `0.5 s` (~`0.04 s` measured):

```bash
.venv/bin/python -m codes.chapters.ch12.chapter12_experiments
.venv/bin/python -m codes.chapters.ch12.examples.generate_ch12_audio --check
```

All 18 exercises mirror the chapter's dual-track structure and are grouped into two difficulty tiers:

| Exercise Tier | IDs | Prerequisite & Scope |
|---|---|---|
| **Core & Foundational Exercises** | `E12-01`–`E12-10`, `E12-17`–`E12-18` | Covers Roofline physics, dual-stream VRAM ledgers, disaggregated serving & SM partitioning, the three-subsystem quantization law, and edge sliding-window KV/pipelining (§12.1–§12.3, §12.5) |
| **★ Advanced & Frontier Exercises** | `E12-11`–`E12-16` | Pairs with `[★★ Advanced]` second-order Hessian mixed-precision DP (§12.3.1), few-step flow distillation (MeanFlow/Shortcut/LSD), and long-audio dynamic pruning/early exit (§12.4) |

<a id="e12-01"></a>

#### E12-01: Prefill vs. Decode Roofline Intensity and H100 Ridge Points

An H100 SXM offers $3.35\ \mathrm{TB/s}$ HBM3 bandwidth with $989\ \mathrm{TFLOPS}$ dense FP16 and $1979\ \mathrm{TFLOPS}$ FP8 peak compute. Using Eqs. `(12-1)` and `(12-2)`, compute both hardware ridge points $I^*$, then evaluate arithmetic intensity, Tensor Core utilization, and regime for a $4096 \times 4096$ FP16 linear projection under single-stream decode ($B=1, T=1$), batched decode ($B=32, T=1$), and prefill ($B=1, S=2048$).

**Reference Answer**: Applying Eq. `(12-1)` $I^* = P_{\max} / B_{\mathrm{HBM}}$ yields:

- **FP16 ridge point**: $989 / 3.35 = 295.22\ \mathrm{FLOP/B}$.
- **FP8 ridge point**: $1979 / 3.35 = 590.75\ \mathrm{FLOP/B}$.

For a $4096 \times 4096$ FP16 projection ($b_w = b_a = 2\ \mathrm{B}$), Eq. `(12-2)` simplifies to $I(M) = M / (1 + 2M/4096)$:

| Workload Regime | Tokens $M$ | Arithmetic Intensity ($\mathrm{FLOP/B}$) | Tensor Core Util | Hardware Regime |
|---|---:|---:|---:|---|
| **Single-stream decode ($B=1, T=1$)** | $1$ | $0.9995$ | $0.339\%$ | Deeply memory-bound |
| **Batched decode ($B=32, T=1$)** | $32$ | $31.508$ | $10.67\%$ | Still memory-bound |
| **Prefill ($B=1, S=2048$)** | $2048$ | $1024.0$ | $100.0\%$ | Fully compute-bound |

**Engineering Takeaway**: Single-stream voice decode uses under $0.4\%$ of an H100's compute; scaling throughput demands continuous batching and lower-bit weight compression to relieve HBM bandwidth.

<a id="e12-02"></a>

#### E12-02: HBM3 Bandwidth Concurrency Ceiling on a Single H100

A 32-layer, 8-KV-head ($d_k = 128$) backbone runs on one H100 ($3.35\ \mathrm{TB/s}$, effective bandwidth utilization $\eta_{\mathrm{bw}} = 0.75$). Compute per-token FP16 KV memory, then apply Eq. `(12-3)` over 10-minute audio conversations to determine single-stream ($C=1$) step time and real-time concurrency ceiling $C_{\max}$ for:

1. 7.6B dense FP16 at $12.5\ \mathrm{Hz}$ ($S = 8192$ tokens);
2. 3.3B active MoE FP8 with FP8 KV at $12.5\ \mathrm{Hz}$ ($S = 8192$ tokens);
3. 7.6B dense FP16 under $50\ \mathrm{Hz}$ full-duplex dual-track audio ($S = 60,000$ tokens).

**Reference Answer**: FP16 KV cache per token across all layers equals $2 \times 32 \times 8 \times 128 \times 2 = 131,072\ \mathrm{B} = 128.0\ \mathrm{KiB}$ ($64.0\ \mathrm{KiB}$ in FP8). Effective HBM bandwidth is $3.35 \times 1000 \times 0.75 = 2512.5\ \mathrm{GB/s}$. Evaluating Eq. `(12-3)` gives:

| Model & Stream Profile | $C=1$ Step Time | Frame Budget | Max Real-Time Streams $C_{\max}$ |
|---|---:|---:|---:|
| **7.6B dense FP16 · $12.5\ \mathrm{Hz}$ (8K)** | $6.477\ \mathrm{ms}$ | $80.0\ \mathrm{ms}$ | $173$ streams |
| **3.3B active MoE FP8 · $12.5\ \mathrm{Hz}$ (8K)** | $1.527\ \mathrm{ms}$ | $80.0\ \mathrm{ms}$ | $368$ streams |
| **7.6B dense FP16 · $50\ \mathrm{Hz}$ duplex (60K)** | — | $20.0\ \mathrm{ms}$ | **$4$ streams** |

Pushing audio frame rate to $50\ \mathrm{Hz}$ full-duplex explodes per-stream KV to $7.32\ \mathrm{GiB}$ while cutting the step budget to $20\ \mathrm{ms}$, collapsing capacity to just $4$ streams.

**Engineering Takeaway**: Low-rate audio codecs ($12.5\ \mathrm{Hz}$), sparse MoE activation, and FP8 KV compression together multiply single-GPU voice concurrency by nearly two orders of magnitude.

<a id="e12-03"></a>

#### E12-03: Dual-Stream Thinker–Talker Binary Memory Ledger and Context Tax

Audit an edge 9B omni stack in binary `MiB`/`GiB` using Eq. `(12-4)`: 8B `Q4_K_M` Thinker ($0.56\ \mathrm{B/param}$) plus FP16 Talker (0.35B), Encoder (0.45B), and Vocoder (0.20B); Thinker KV at 36L/8 KV/$d_k=128$/$S=8192$ and Talker KV at 20L/4 KV/$d_k=64$/$S=2048$ (both FP16), plus $2560\ \mathrm{MiB}$ runtime buffers. Also verify 10-minute audio token counts at $12.5\ \mathrm{Hz}$ simplex, $12.5\ \mathrm{Hz}$ duplex, and $50\ \mathrm{Hz}$ simplex.

**Reference Answer**: Summing weights, dual-stream KV caches, and runtime buffers yields:

- **Total weights**: Thinker $4.172\ \mathrm{GiB}$ ($4.48\ \mathrm{GB}$ decimal) plus the three FP16 modules $1.863\ \mathrm{GiB}$ ($2.00\ \mathrm{GB}$ decimal) equals $6.035\ \mathrm{GiB}$ ($6.48\ \mathrm{GB}$ decimal); the vocoder ($0.373\ \mathrm{GiB}$) represents just $6.17\%$ of total weight memory.
- **Dual-stream KV**: Thinker KV equals $1152.0\ \mathrm{MiB}$ (exact agreement, $0.0$ error, with the Chapter 0 KV-cache formula) and Talker KV equals $40.0\ \mathrm{MiB}$.
- **Total runtime memory**: $6.035 + 1.164 + 2.500 = 9.699\ \mathrm{GiB}$, fitting comfortably inside $12\ \mathrm{GiB}$ edge unified memory.

Over 10 minutes ($600\ \mathrm{s}$), audio consumes $7500$ tokens at $12.5\ \mathrm{Hz}$ simplex, $15000$ at $12.5\ \mathrm{Hz}$ full-duplex, and $30000$ at $50\ \mathrm{Hz}$ simplex.

**Engineering Takeaway**: Because the vocoder occupies only $\approx 6\%$ of total omni weight bytes yet governs acoustic fidelity, edge memory savings belong in the Thinker and KV cache, not the vocoder.

<a id="e12-04"></a>

#### E12-04: Hop-Normalized RTF, WAV Header Trap, and ASG Speculative Decoding

A streaming server flushes a 44-byte WAV header at $14.0\ \mathrm{ms}$ while the first playable PCM sample arrives at $218.0\ \mathrm{ms}$; eight consecutive $D_{\mathrm{hop}} = 80.0\ \mathrm{ms}$ chunks take $[62, 68, 66, 146, 62, 60, 60, 60]\ \mathrm{ms}$ to synthesize. Using Eq. `(12-5)`, compute the header-trap gap, mean RTF, RTFx, jitter MAD, and stall counts with $0\ \mathrm{ms}$ vs. $45\ \mathrm{ms}$ jitter buffering. Also evaluate Eq. `(12-6)` for $K = 4, \gamma = 0.12$ at exact acceptance ($\alpha = 0.35$) vs. ASG perceptual acceptance ($\alpha = 0.78$).

**Reference Answer**: Immediate WAV header flushing makes $\mathrm{TTFB} = 14.0\ \mathrm{ms}$ appear $204.0\ \mathrm{ms}$ faster than true $\mathrm{TTFA} = 218.0\ \mathrm{ms}$ while the speaker sits silent.

Across the eight chunks (mean $73.0\ \mathrm{ms}$), hop-normalized $\mathrm{RTF} = 73.0 / 80.0 = 0.9125$ ($\mathrm{RTFx} = 1.096$) with jitter MAD $20.408\ \mathrm{ms}$. Despite $\mathrm{RTF} < 1$, the $146\ \mathrm{ms}$ spike on chunk 4 causes **$3$ stalls** at zero jitter buffer (max lateness $40.0\ \mathrm{ms}$); a $45\ \mathrm{ms}$ buffer eliminates all stalls ($0$).

By Eq. `(12-6)` (verification step cost $1 + 4\times 0.12 = 1.48$):

- **Exact token match ($\alpha = 0.35$)**: Expected accepted tokens $(1 - 0.35^5)/0.65 = 1.531$ yield only $1.531 / 1.48 = 1.034\times$ speedup.
- **ASG perceptual match ($\alpha = 0.78$)**: Expected accepted tokens $(1 - 0.78^5)/0.22 = 3.233$ lift effective speedup to $3.233 / 1.48 = 2.185\times$.

**Engineering Takeaway**: Benchmark streaming audio on true PCM arrival plus bounded jitter stalls, and use perceptual equivalence classes (ASG) to unlock $>2\times$ speculative codec acceleration.

<a id="e12-05"></a>

#### E12-05: Disaggregated Serving Speedups and Hidden-State IPC Bandwidth

Verify three published disaggregated serving ratios: `vLLM-Omni` cutting A100 Qwen3-Omni TTFA from $426,078\ \mathrm{ms}$ to $1,164\ \mathrm{ms}$, speeding up H200 Qwen3-TTS from $15,513\ \mathrm{ms}$ to $64\ \mathrm{ms}$, and `SGLang-Omni` CUDA-Graph CFM achieving $\mathrm{RTF} = 0.0513$. Then apply Eq. `(12-7)` at $B = 32$ streams and $12.5\ \mathrm{Hz}$ to compare inter-stage IPC bandwidth for 4096-dim FP16 hidden states vs. 4-byte int32 token IDs.

**Reference Answer**: Decoupling heterogeneous Thinker, Talker, and vocoder pools removes severe queuing stalls:

- **`vLLM-Omni` TTFA gains**: Qwen3-Omni TTFA drops by $1 - 1164/426078 = 99.73\%$; Qwen3-TTS accelerates by $15513 / 64 = 242.39\times$.
- **`SGLang-Omni` RTFx**: $1 / 0.0513 = 19.49\times$ faster than real time.

For inter-stage communication, Eq. `(12-7)` gives:

$$
\mathrm{BW}_{\mathrm{hid}} = 32 \times 12.5 \times 4096 \times 2 = 3.277\ \mathrm{MB/s}, \qquad
\mathrm{BW}_{\mathrm{tok}} = 32 \times 12.5 \times 4 = 1.6\ \mathrm{KB/s}.
$$

Continuous FP16 hidden states inflate IPC traffic by exactly $4096 \times 2 / 4 = 2048.0\times$ over discrete token IDs.

**Engineering Takeaway**: Disaggregated serving yields massive TTFA gains, but shipping continuous hidden states across nodes magnifies IPC bandwidth by $2048\times$, necessitating shared GPU memory or RDMA transport.

<a id="e12-06"></a>

#### E12-06: `VoxServe` 132-SM Spatial Partitioning and Three-Lane SLO Goodput

On a single 132-SM H100 running SpeechLM decode ($\beta_{\mathrm{LM}} = 0.55$) alongside a streaming codec ($\beta_{\mathrm{cod}} = 0.82$) under a $200\ \mathrm{ms}$ TTFA SLO, evaluate Eq. `(12-8)` across four configurations at $90\%$ and $99\%$ SLO compliance: unpartitioned serial (`132/0`), imbalanced (`116/16`), balanced with async host loop (`100/32`), and balanced with synchronous host loop (`100/32`).

**Reference Answer**: Evaluating the local Eq. `(12-8)` analytical toy model separates single-GPU SLO goodput sharply across partitioning and host-scheduling choices:

| Single-GPU SM Split & Host Loop | $90\%$ SLO Goodput (Model) | $99\%$ SLO Goodput (Model) | Primary Bottleneck |
|---|---:|---:|---|
| **Unpartitioned serial (`132/0`)** | $42.00\ \mathrm{req/s}$ | $30.24\ \mathrm{req/s}$ | Serialization HoL degrades `P99` |
| **Imbalanced split (`116/16`)** | $27.50\ \mathrm{req/s}$ | — | Codec SM partition starved |
| **Balanced + async host (`100/32`)** | **$48.56\ \mathrm{req/s}$** | **$44.53\ \mathrm{req/s}$** | Spatial overlap + urgent lane |
| **Balanced + sync host (`100/32`)** | $37.87\ \mathrm{req/s}$ | $34.73\ \mathrm{req/s}$ | Sync host bubbles cost $22\%$ |

Under this analytical toy model, balanced `100/32 SM` partitioning with three-lane urgency preemption and an async host loop boosts strict $99\%$ SLO goodput by $47.3\%$ over serialized execution. For reference, `arXiv:2602.00269`'s H100 hardware measurements are `48 / 44` (balanced), `42` (unpartitioned), `34` (`116/16` starved), and `38 / 30 req/s` (sync host), matching the exact same ranking and bottleneck regime.

**Engineering Takeaway**: Reserving roughly one quarter of GPU SMs for compute-bound audio decoding while eliminating host-sync stalls unlocks dramatic `P99` goodput gains on single-GPU servers.

<a id="e12-07"></a>

#### E12-07: Uniform Quantization and Per-Channel Outlier Rescue

Verify three foundational quantization laws using Eqs. `(12-9)`–`(12-11)`:

1. Symmetric INT8 and INT4 SQNR on a 4096-sample sinusoid compared against Chapter 0's theoretical PCM law $6.02 B + 1.76\ \mathrm{dB}$;
2. Symmetric vs. asymmetric INT4 SQNR on 2048 positive-skewed ReLU activations;
3. Per-tensor vs. per-channel INT4 SQNR on a $32 \times 64$ weight matrix containing one $12\times$ outlier channel.

**Reference Answer**: The three benchmarks establish clear precision margins:

- **Sinusoid SQNR law**: Symmetric INT8 measures $49.95\ \mathrm{dB}$, matching theoretical $49.93\ \mathrm{dB}$ closely; dropping to INT4 reduces SQNR to $25.09\ \mathrm{dB}$.
- **Asymmetric ReLU advantage**: Symmetric quantization wastes half its bins on unused negative values; asymmetric INT4 lifts ReLU SQNR from $17.63\ \mathrm{dB}$ to $24.31\ \mathrm{dB}$ ($+6.68\ \mathrm{dB}$).
- **Per-channel outlier rescue**: One $12\times$ channel inflates per-tensor step size globally, crushing SQNR to $7.25\ \mathrm{dB}$; per-channel scaling restores $18.92\ \mathrm{dB}$—a **$+11.66\ \mathrm{dB}$** gain.

**Engineering Takeaway**: Per-channel weight scaling and asymmetric affine activation mapping are non-negotiable baselines whenever quantizing neural audio models below 8 bits.

<a id="e12-08"></a>

#### E12-08: Subsystem I — The LLM Lexical Blindspot Simulator

Evaluate 500 samples in a 32-dim backbone space combining wide-margin lexical axes (amplitude $2.40$) with subtle orthogonal paralinguistic emotion axes (amplitude $0.36$) plus two outlier lexical weight columns (`arXiv:2609.26823`). Compare FP16, 6-bit, and 4-bit coarse quantization on lexical accuracy and paralinguistic emotion drop.

**Reference Answer**: Coarse quantization noise overwhelms low-energy prosodic subspaces long before wide-margin lexical boundaries shift:

| Precision | Lexical Accuracy | Lexical Drop | Paralinguistic Emotion Change |
|---|---:|---:|---:|
| **FP16 baseline** | $100.0\%$ | $0.0\ \mathrm{pp}$ | Baseline $89.0\%$ |
| **6-bit quantized** | $100.0\%$ | $0.0\ \mathrm{pp}$ | Drops **$-3.6\ \mathrm{pp}$** |
| **4-bit quantized** | $100.0\%$ | $0.0\ \mathrm{pp}$ | Collapses **$-34.0\ \mathrm{pp}$** |

At 4-bit, lexical benchmarks look completely unharmed ($0.0\ \mathrm{pp}$ drop) even as emotion recognition loses over a third of its accuracy.

**Engineering Takeaway**: Never sign off a quantized omni LLM using text perplexity or ASR WER alone; always pair lexical suites with emotion, irony, and prosody probes.

<a id="e12-09"></a>

#### E12-09: Subsystem II — Audio Encoder `W4A8` vs. `W4A4` Fricative Degradation

Run a 32-point orthonormal speech encoder over 16 kHz speech with $4.5$–$6.5\ \mathrm{kHz}$ fricatives mixed with noise at $8.0\ \mathrm{dB}$ SNR. Compare 4-bit per-channel weights paired with 8-bit activations (`W4A8`) against 4-bit activations (`W4A4`) on activation SQNR, reconstructed SI-SDR, and high-frequency fricative error ($> 3.5\ \mathrm{kHz}$).

**Reference Answer**: High-energy vowel peaks stretch global activation step sizes, so 4-bit's 16 coarse levels obliterate low-energy voiceless fricatives:

| Encoder Quantization | Activation SQNR ($\uparrow$) | Reconstructed SI-SDR ($\uparrow$) | Fricative Error ($\downarrow$) |
|---|---:|---:|---:|
| **`W4A8` (8-bit activations)** | $26.71\ \mathrm{dB}$ | $26.57\ \mathrm{dB}$ | $-18.84\ \mathrm{dB}$ |
| **`W4A4` (4-bit activations)** | $8.59\ \mathrm{dB}$ | $9.89\ \mathrm{dB}$ | $-2.06\ \mathrm{dB}$ |

Dropping activations from 8-bit to 4-bit sheds $18.12\ \mathrm{dB}$ of activation SQNR, collapses SI-SDR by $16.68\ \mathrm{dB}$, and worsens fricative-band error by **$+16.78\ \mathrm{dB}$**.

**Engineering Takeaway**: Under the second subsystem law, audio encoders tolerate 4-bit per-channel weights (`W4A8`), yet must keep activations at 8-bit to protect noisy-speech consonant fidelity.

<a id="e12-10"></a>

#### E12-10: Subsystem III — Vocoder Full-INT4 Snake Cliff vs. `T-Mimi`

On a polyphase upsampling + periodic `Snake` ($\alpha = 5.0$, Eq. `(12-13)`) toy vocoder, compare three bit configurations on SI-SDR and high-frequency buzz ($> 3.5\ \mathrm{kHz}$): inner INT8 + FP32 tail, uniform INT8, and uniform INT4. Also verify Meta `T-Mimi`'s Galaxy S22 RTF and speedup over CNN-Mimi ($4.4\ \mathrm{ms}$ vs. $42.1\ \mathrm{ms}$ per $80\ \mathrm{ms}$ frame).

**Reference Answer**: By Eq. `(12-13)`, periodic `Snake` sensitivity plus broken polyphase cancellation turns coarse tail quantization into loud high-frequency metallic buzz:

| Vocoder Precision Policy | Reconstructed SI-SDR ($\uparrow$) | HF Buzz Ratio ($\downarrow$) | Perceptual Quality |
|---|---:|---:|---|
| **Inner INT8 + FP32 tail** | **$41.54\ \mathrm{dB}$** | **$-23.19\ \mathrm{dB}$** | Transparent high fidelity |
| **All-INT8 uniform** | $37.33\ \mathrm{dB}$ | — | Mild high-band drop ($-4.21\ \mathrm{dB}$ vs. FP32 tail) |
| **All-INT4 uniform** | $12.45\ \mathrm{dB}$ | **$+6.37\ \mathrm{dB}$** | Metallic buzz exceeds signal |

On a Galaxy S22, quantization-friendly `T-Mimi` runs at $\mathrm{RTF} = 4.4 / 80.0 = 0.055$—a $42.1 / 4.4 = 9.57\times$ speedup over CNN-Mimi.

**Engineering Takeaway**: Shield waveform-adjacent vocoder tail layers at FP16/FP32, or switch to quantization-aware Transformer decoders like `T-Mimi` for edge streaming.

<a id="e12-11"></a>

#### E12-11: ★ Second-Order Hessian Sensitivity and Optimal DP Bit Allocation

Consider four equal-sized layers ($128$ parameters each) with diagonal Hessian curvatures $[1, 2, 80, 2000]$ spanning a $2000\times$ sensitivity range from inner blocks to the waveform head. Under an $8.0$-bit average budget over candidate widths $\{4, 8, 16\}$, solve the exact multiple-choice knapsack minimizing Eq. `(12-12)` and compare total loss perturbation against uniform 8-bit quantization.

**Reference Answer**: Second-order Taylor loss $\Delta\mathcal{L}_l \approx \frac{1}{2}\sum_j H_{l,jj}(\Delta w_{l,j})^2$ penalizes rounding in the final layer $2000\times$ more severely than in layer 1. Exact dynamic programming selects **`[4, 4, 8, 16]`** (exact average $8.0\ \mathrm{bits}$):

- **Hessian DP `[4, 4, 8, 16]`**: Total loss perturbation equals **$0.408216$**.
- **Uniform 8-bit `[8, 8, 8, 8]`**: Total loss perturbation reaches **$0.77091$**.

At identical average memory size, curvature-aware allocation cuts total loss perturbation by **$1.89\times$**.

**Engineering Takeaway**: Heterogeneous quantization follows directly from second-order curvature—reallocate bits away from flat inner blocks to safeguard steep waveform-adjacent heads.

<a id="e12-12"></a>

#### E12-12: ★ Curved Spiral Flow ODE — Euler Collapse vs. Midpoint Accuracy

For the 2D spiral ODE $\mathrm{d}(\mathbf{z} - \mathbf{z}_{\mathrm{tgt}})/\mathrm{d}\tau = (-\lambda\mathbf{I} + \omega\mathbf{J})(\mathbf{z} - \mathbf{z}_{\mathrm{tgt}})$ with $\omega = 2.4, \lambda = 1.6$, $\mathbf{z}_0 = [-1.2, 0.9]$, and $\mathbf{z}_{\mathrm{tgt}} = [1.0, 0.2]$, compute the exact $\tau = 1$ endpoint and compare terminal Euclidean errors of 2-step and 16-step explicit Euler vs. Midpoint (RK2) solvers.

**Reference Answer**: The exact analytical map $\mathbf{z}(1) = \mathbf{z}_{\mathrm{tgt}} + e^{-1.6}\mathbf{R}(2.4)(\mathbf{z}_0 - \mathbf{z}_{\mathrm{tgt}})$ terminates at $[1.2321, -0.2042]$. Terminal solver errors are:

| ODE Integrator | 2-Step Error | 16-Step Error | Convergence Order |
|---|---:|---:|---|
| **Explicit Euler** | $2.99541$ | $0.13762$ | $O(1/N)$; severe 2-step overshoot |
| **Midpoint (RK2)** | $0.61617$ | $0.007787$ | $O(1/N^2)$; tight 16-step fit |

On strongly curved flows, naively slashing an undistilled solver to 2 steps flings trajectories far off manifold (error $\approx 3.0$), producing muffled, collapsed audio.

**Engineering Takeaway**: Achieving 1–2 step audio generation requires straightening trajectories or learning interval-averaged velocities via distillation, not merely truncating ODE step counts.

<a id="e12-13"></a>

#### E12-13: ★ MeanFlow PDE Identity, Shortcut Consistency, and 1-Step LSD RTFx

Continuing `E12-12`'s spiral flow, verify the forward lower-endpoint MeanFlow PDE identity (Eq. `(12-17)`) over $(\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) = (0.25, 0.75)$, Shortcut binary self-consistency (Eq. `(12-16)`) at $\delta = 0.5$, and terminal errors for 1-step LSD (Eq. `(12-18)`) and 2-step MeanFlow. Finally, with $3.2\ \mathrm{ms}$ per NFE and an $80.0\ \mathrm{ms}$ hop, compare RTF and speedup across 16-step CFG, 2-step distilled, and 1-step LSD regimes.

**Reference Answer**: Directly modeling finite-interval average velocities removes discretization curvature error down to floating-point limits:

- **MeanFlow PDE residual**: $6.36 \times 10^{-11}$.
- **Shortcut binary consistency error**: Strictly **$0.0$**.
- **Terminal jump errors**: 1-step LSD achieves $2.29 \times 10^{-16}$, and 2-step MeanFlow achieves $5.55 \times 10^{-17}$.

Streaming chunk throughput ($80.0\ \mathrm{ms}$ hop, $3.2\ \mathrm{ms}$/NFE):

| Flow / Distillation Regime | Total NFEs | Chunk Latency | Hop RTF ($\downarrow$) | Speedup vs. 16-Step CFG |
|---|---:|---:|---:|---:|
| **16-step OT-CFM + $2\times$ CFG** | $32$ | $102.4\ \mathrm{ms}$ | $1.280$ (slower than real time) | $1.0\times$ |
| **2-step MeanFlow / Shortcut (no CFG)** | $2$ | $6.4\ \mathrm{ms}$ | $0.080$ | $16.0\times$ |
| **1-step LSD / Latent MeanFlow** | $1$ | $3.2\ \mathrm{ms}$ | **$0.040$** | **$32.0\times$** |

**Engineering Takeaway**: Combining CFG elimination with MeanFlow/LSD distillation converts an unusable $\mathrm{RTF} = 1.28$ acoustic solver into a $32\times$ faster $\mathrm{RTF} = 0.04$ real-time generator.

<a id="e12-14"></a>

#### E12-14: ★ `Triage` Pre-Prefill Closed-Form Linear Attention Pruning

Fit Eq. `(12-19)` closed-form ridge regression ($\lambda = 0.01$) mapping 12-dim encoder states (300 calibration frames) to aggregated LLM attention scores, then prune 200 test frames to the top $35.5\%$ before LLM prefill (baseline window $22.0\ \mathrm{min}$). Compute test $R^2$, retained attention mass vs. oracle, expanded audio window, and quadratic prefill attention FLOP reduction.

**Reference Answer**: Linear attention prediction from encoder outputs closely tracks the post-hoc oracle:

- **Predictive accuracy**: Out-of-sample $R^2 = 0.809$.
- **Attention mass captured**: Keeping $35.5\%$ of frames retains **$79.38\%$** of true attention mass—within $0.25$ points of the $79.63\%$ oracle ceiling.
- **Window & compute gain**: Effective audio context expands from $22.0$ to $22.0 / 0.355 = 61.97\ \mathrm{min}$, while quadratic prefill attention FLOPs fall by $1 - 0.355^2 = 87.4\%$.

**Engineering Takeaway**: Because encoder states already predict downstream LLM attention linearly, `Triage` prunes redundant frames before prefill even starts, nearly tripling usable audio length.

<a id="e12-15"></a>

#### E12-15: ★ `AudioTETRIS` Geometric Transition Pruning vs. Uniform Striding

On a 120-frame, 8-dim encoder sequence consisting of steady-state vowel plateaus punctuated by 10 irregularly spaced single-frame consonant bursts, eliminate $75.0\%$ of tokens ($25\%$ retention = 30 frames). Compare Eq. `(12-20)`'s local transition signal $g_t = \|\mathbf{h}_t - \mathbf{h}_{t-1}\|_2 + \|\mathbf{h}_{t+1} - \mathbf{h}_t\|_2$ against uniform $4\times$ striding on consonant-burst recall and transition-energy retention.

**Reference Answer**: Steady vowels yield near-zero neighbor differences while consonant bursts spike sharply in $g_t$; fixed striding routinely steps right over brief non-periodic consonants:

| Pruning Method at $75\%$ Elimination | Consonant-Burst Recall ($\uparrow$) | Transition Energy Retained ($\uparrow$) |
|---|---:|---:|
| **`AudioTETRIS` transition pruning** | **$100.0\%$** | **$88.09\%$** |
| **Uniform $4\times$ striding** | $30.0\%$ | $31.62\%$ |

Transition-guided pruning captures all 10 consonant bursts ($+70$ points over striding) and retains nearly $90\%$ of total acoustic transition energy.

**Engineering Takeaway**: Speech information concentrates at phonetic boundaries; zero-parameter transition pruning preserves consonant intelligibility even when discarding three-quarters of audio tokens.

<a id="e12-16"></a>

#### E12-16: ★ `SPAR-K` Periodic Early Exit and `AudioKV` Layered Compression

Evaluate both dynamic-compute mechanisms in Eq. `(12-21)`:

1. Over 120 streaming frames on a 32-layer model exiting at layer 16 (shallow drift $0.06$, coupling $0.94$, refresh reset $0.08$), compare naive continuous early exit against `SPAR-K` full-depth refresh every 4 frames on peak drift and compute savings;
2. For a 32-layer, 8-KV-head ($d_k = 128$, $S = 16384$, FP16) cache, compute `AudioKV` compressed memory when 12 shallow layers retain $25\%$ and 20 deep layers retain $60\%$.

**Reference Answer**:

- **`SPAR-K` periodic early exit**: Continuous shallow exit accumulates autoregressive KV drift up to $0.9994$; running full depth every 4 frames cuts peak drift **$5.51\times$** down to **$0.1815$** while saving $(3/4)\times(16/32) = 37.5\%$ of layer compute.
- **`AudioKV` layered compression**: Full 16K FP16 KV occupies $32 \times 64 = 2048.0\ \mathrm{MiB}$. Keeping $12\times 0.25 + 20\times 0.60 = 15$ effective layers trims cache to **$960.0\ \mathrm{MiB}$**, saving **$53.12\%$** VRAM.

**Engineering Takeaway**: Combining periodic full-depth state recalibration with shallow-heavy, deep-light KV eviction cuts both compute and memory without sacrificing long-form speech coherence.

<a id="e12-17"></a>

#### E12-17: `llama.cpp-omni` Sliding-Window KV Hysteresis and RoPE Shift Invariance

Configure `llama.cpp-omni` with 256 preserved system tokens, high-water mark $4000$, and low-water mark $3500$. Stream 45 one-second multimodal units ($100$ tokens each: 64 vision + 25 audio + 11 text/control) and determine eviction count, total discarded tokens, position offset, and final occupied length $n_{\mathrm{past}}$. Next, test 64-dim RoPE vectors at positions $(3850, 3610)$ shifted left by $-600$ via Eq. `(12-23)`, contrasting shifted invariance error against the unshifted phase-hole error.

**Reference Answer**: Starting from $n_{\mathrm{past}} = 256$ and adding $100$ tokens per unit:

- Unit 38 hits $4056 > 4000$, triggering eviction 1: six oldest non-system units ($600$ tokens) are dropped back to $3456 \le 3500$.
- Unit 44 again reaches $4056 > 4000$, triggering eviction 2 ($600$ more tokens dropped to $3456$); unit 45 ends at $n_{\mathrm{past}} = 3556$. In total, **$2$ evictions** discard **$1200$ tokens** with position offset **$1200$**.

By Eq. `(12-23)`, shifting both surviving query and key positions by $-600$ preserves their RoPE inner product to **$4.09 \times 10^{-13}$**; omitting the key shift introduces a phantom $600$-step gap and a massive **$2.6508$** dot-product distortion.

**Engineering Takeaway**: Hysteresis eviction avoids per-frame memory thrashing, while uniform RoPE suffix shifting preserves exact relative attention phase during infinite-duration edge sessions.

<a id="e12-18"></a>

#### E12-18: Edge Multi-Module Pipelining and Sub-3 GiB Memory Budgeting

Audit three edge deployment constraints:

1. Token2Wav's $25\ \mathrm{Hz}$ sliding window uses 25 stride tokens plus 3 lookahead tokens; compute total window size and algorithmic lookahead latency;
2. Gemma 3n E4B uses Per-Layer Embedding (PLE) offload to hold 4B active INT4 parameters ($0.5\ \mathrm{B/param}$) alongside $372\ \mathrm{MiB}$ ($390\ \mathrm{MB}$ decimal) encoders and $512\ \mathrm{MiB}$ runtime buffers; verify whether active binary RAM stays under $3.0\ \mathrm{GiB}$;
3. Given per-turn stage times of $240.0\ \mathrm{ms}$ (LLM), $140.0\ \mathrm{ms}$ (TTS), and $110.0\ \mathrm{ms}$ (Token2Wav), compute serialized turn latency, three-thread pipelined bottleneck cadence, and throughput gain via Eq. `(12-22)`.

**Reference Answer**: All three edge budgets check out quantitatively:

- **Token2Wav lookahead**: Total window equals $25 + 3 = 28$ tokens (stride $25$). At $25\ \mathrm{Hz}$ ($40\ \mathrm{ms/tok}$), 3 lookahead tokens add $3 \times 40.0 = 120.0\ \mathrm{ms}$ of algorithmic latency.
- **Gemma 3n E4B active RAM**: $(4.0\times 10^9 \times 0.5 + 3.9\times 10^8 + 512\times 2^{20}) / 2^{30} = 2.726\ \mathrm{GiB}$, safely inside the $3.0\ \mathrm{GiB}$ smartphone budget.
- **Three-thread pipelining (Eq. `(12-22)`)**: Serialized execution takes $240.0 + 140.0 + 110.0 = 490.0\ \mathrm{ms}$, whereas overlapping three threads caps steady-state cadence at $\max(240.0, 140.0, 110.0) = 240.0\ \mathrm{ms}$—a **$2.042\times$** throughput gain.

**Engineering Takeaway**: Smooth on-device omni interaction relies jointly on active-parameter offloading to stay under mobile RAM limits and asynchronous multi-thread pipelining to mask vocoder latency.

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
