# Chapter 14 · Streaming Inference Engines, Few-Step Distillation, Heterogeneous Quantization & Edge Deployment

🌐 [简体中文](../chapters/14_streaming-serving-edge.md) ｜ **English**

> **Estimated reading time**: Core track (§14.1–§14.3, §14.5) takes ~**45 min**; including few-step distillation, dynamic pruning (§14.4), and hands-on labs takes ~**75 min**.
>
> **Skip-to-Audio-Delta (for LLM engineers)**: Your text-serving toolkit—vLLM, PagedAttention, continuous batching, and CUDA Graphs—carries over directly. Shipping speech and omni models, however, introduces four audio-specific traps that quietly wreck latency or sound quality:
>
> 1. **Different latency accounting**: Streaming real-time factor (`RTF`) must divide compute time by the **new-audio hop duration** $D_{\mathrm{hop}}$, never the sliding window length. Measure `TTFA` at the first playable PCM sample, not an early 44-byte WAV header.
> 2. **Cross-stage GPU contention**: The language backbone is memory-bandwidth bound while the vocoder is compute bound. Running both serially on one GPU stalls tails unless you partition SMs or split pools across GPUs.
> 3. **Uniform 4-bit quantization ruins audio**: The vocoder holds only `1%–6%` of total weights, yet compressing it to INT4 injects harsh metallic buzz. Production stacks require three-subsystem heterogeneous precision.
> 4. **Edge sliding windows must shift RoPE**: Evicting old KV entries without shifting surviving keys backward scrambles relative attention phases and collapses long conversations.

Moving an aligned multimodal model from [Chapter 12](12_multimodal-sft-and-preference.md) and [Chapter 13](13_audio-reinforcement-learning.md) into server racks and smartphones is a sequence of hard physical bottlenecks. This chapter tells that story as a **production optimization diary from a single H100 down to a phone**:

- **Step 0 (Single stream hits the bandwidth wall, [§14.1](#sec-14-1))**: Running a 7B omni model at batch size 1 on a 1,000-TFLOPS H100 uses only **`0.3%`** of its matrix compute.
- **Step 1 (Batching + FP8 hits the `96`-stream VRAM wall, [§14.1.2–§14.1.4](#sec-14-1-2))**: Switching to FP8 and MoE raises the bandwidth ceiling to `368` streams, yet VRAM runs out at **`96` streams**, while a single scheduling spike triggers a multi-chunk audio-stall snowball.
- **Step 2 (Pool disaggregation and SM partitioning tame p99, [§14.2](#sec-14-2))**: Separating Thinker, Talker, and vocoder pools—or slicing one H100's `132` SMs into a `100/32` split plus a full-GPU urgent lane—lifts zero-stall `200 ms` throughput from `4 req/s` to `44 req/s`.
- **Step 3 (Phone INT4 buzz → heterogeneous quantization law, [§14.3](#sec-14-3))**: Blanket 4-bit quantization fills vocoded speech with metallic buzz and smears crisp sibilants into static. Keeping the backbone compressed, encoder activations at 8-bit, and the vocoder at FP16/FP32 restores clean audio, while few-step distillation ([§14.4](#sec-14-4)) and RoPE-shifted sliding KV caches ([§14.5](#sec-14-5)) fit infinite-turn dialogue into tight mobile RAM.

Zero-GPU NumPy kernels live in [`kv_cache_vram.py`](../codes/chapters/ch13/core/kv_cache_vram.py), [`hetero_quantization.py`](../codes/chapters/ch13/core/hetero_quantization.py), and [`consistency_pruning_toy.py`](../codes/chapters/ch13/core/consistency_pruning_toy.py). Explore them interactively in [**Lab 6: Heterogeneous Quantization Audition & VRAM Concurrency Calculator**](../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en), or browse versioned engine benchmarks in [`ecosystem.html#tab-ops`](../site_en/ecosystem.html#tab-ops) and handbook [`HB-04 §5`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-5).

### Core Notation Quick Reference

| Symbol | Engineering Role | Unit / Typical Range |
|---|---|---|
| $P_{\max},\; B_{\mathrm{HBM}},\; I,\; I^*$ | Peak hardware compute, HBM bandwidth, arithmetic intensity, and Roofline ridge point | `TFLOPS`, `TB/s`, `FLOP/B` |
| $M,\; B,\; S_{\mathrm{step}},\; C_{\max}$ | Step tokens $B\cdot S_{\mathrm{step}}$, concurrency, step length, and real-time stream cap | positive integers, streams |
| $W_{\mathrm{bytes}},\; K_{\mathrm{tok}},\; \eta_{\mathrm{bw}}$ | Active weights read per step, full-model KV bytes per token, effective bandwidth ratio | `B`, `KiB`, $(0,1]$ |
| $D_{\mathrm{hop}},\; \mathrm{TTFA},\; \mathrm{ICL}_i$ | Audio hop duration, time to first playable PCM audio, and inter-chunk arrival interval | `ms` |
| $\alpha,\; K,\; \gamma,\; S_{\mathrm{spec}}$ | Speculative accept rate, draft length, draft cost ratio, and net speedup | $[0,1)$, int, $>0$ |
| $\Delta_B,\; \mathrm{CF},\; \mathrm{SQNR}_{\mathrm{dB}}$ | $B$-bit uniform step size, signal crest factor, and quantization SNR | real, `dB`, `dB` |
| $\alpha_{\mathrm{snk}}$ | BigVGAN `Snake` periodic activation frequency (distinct from accept rate $\alpha$) | positive real (often `5.0`) |
| $P,\; \lambda_{\mathrm{kv}},\; \delta_{\mathrm{sh}},\; \kappa_{\mathrm{ref}}$ | `SPAR-K` refresh period, drift decay, shallow error injection, and full-depth reset | int, $(0,1)$, $>0$ |
| $N_{\mathrm{keep}},\; N_{\mathrm{disc}},\; \mathbf{R}(\cdot)$ | Pinned prefix tokens, evicted chunk size, and orthogonal RoPE rotation matrix | tokens, orthogonal matrix |

---

<a name="sec-14-1"></a>

## 14.1 Step 0 → Step 1: From `0.3%` H100 Utilization to the `96`-Stream VRAM Wall

Text LLMs run a simple single-rate loop: one prefill pass followed by token-by-token decode. Streaming omni speech models instead run a multi-rate stateful graph. Continuous 16–24 kHz audio enters a causal encoder, feeds Thinker and Talker backbones at 12.5–50 Hz, and exits a chunked vocoder back into 24 kHz PCM. First-day deployment usually starts with a shock: why does a flagship GPU sit almost completely idle on a live single-user voice call?

<a name="sec-14-1-1"></a>

### 14.1.1 Step 0 Reality Check: Why Single-Stream Decode Uses Only `0.3%`

Picture an H100 as a huge commercial kitchen. Its Tensor Cores are chefs chopping at roughly **`1,000 TFLOPS`**, while HBM3 memory is the single hallway delivering ingredients from the freezer at **`3.3 TB/s`**. How many arithmetic operations must the kitchen perform per byte fetched so the chefs never wait? One round-number division gives the hardware ridge point $I^*$:

$$
I^* \approx \frac{1{,}000\ \mathrm{TFLOPS}}{3.3\ \mathrm{TB/s}} \approx 300\ \mathrm{FLOP/B}
$$

Here $I^*$ is the crossover between memory-bound and compute-bound execution. Every byte carried from HBM needs at least `300` FLOPs to saturate the Tensor Cores. Now look at single-stream voice decoding ($B = 1$): each FP16 weight occupies `2` bytes and participates in just one multiply-add (`2` FLOPs), yielding an arithmetic intensity of **`2 / 2 = 1 FLOP/B`**.

Dividing achieved intensity by the ridge point gives **`1 / 300 ≈ 0.3%`**. Over `99.6%` of the H100's compute sits idle waiting on memory transfers during single-stream decode. By contrast, when a user finishes speaking and enters **prefill**, thousands of tokens reuse each weight fetch, pushing intensity past `1,000 FLOP/B` into full compute saturation.

<a name="sec-14-1-2"></a>

### 14.1.2 The Roofline Equation and Step 1: Batching + FP8 Hits the `96`-Stream VRAM Wall

Formalizing the kitchen estimate gives the Roofline ceiling $P_{\mathrm{att}}(I)$ bounded by peak compute $P_{\max}$ and bandwidth supply $I \cdot B_{\mathrm{HBM}}$ (`E14-01`):

$$
P_{\mathrm{att}}(I) = \min\!\left(P_{\max},\; I \cdot B_{\mathrm{HBM}}\right), \qquad I^* = \frac{P_{\max}}{B_{\mathrm{HBM}}} \tag{14-1}
$$

where $P_{\max}$ is peak hardware FLOPS, $B_{\mathrm{HBM}}$ is peak memory bandwidth, $I$ is arithmetic intensity, and $I^*$ is the ridge point. For a linear layer $\mathbf{Y} = \mathbf{X}\mathbf{W}^\top$ processing $M = B \cdot S_{\mathrm{step}}$ tokens, total compute is $2 M d_{\mathrm{in}} d_{\mathrm{out}}$. Total memory traffic reads weights ($b_w d_{\mathrm{in}} d_{\mathrm{out}}$) and reads/writes activations ($b_a M(d_{\mathrm{in}}+d_{\mathrm{out}})$). Dividing numerator and denominator by $M d_{\mathrm{in}} d_{\mathrm{out}}$ yields:

$$
I(M, d_{\mathrm{in}}, d_{\mathrm{out}}) = \frac{2 M d_{\mathrm{in}} d_{\mathrm{out}}}{b_w d_{\mathrm{in}} d_{\mathrm{out}} + b_a M (d_{\mathrm{in}} + d_{\mathrm{out}})} = \frac{2}{\dfrac{b_w}{M} + b_a\!\left(\dfrac{1}{d_{\mathrm{out}}} + \dfrac{1}{d_{\mathrm{in}}}\right)} \tag{14-2}
$$

where $d_{\mathrm{in}}$ and $d_{\mathrm{out}}$ are layer dimensions, and $b_w, b_a$ are bytes per weight and activation (`2 B` for FP16, `1 B` for FP8). On an H100 SXM (`989 TFLOPS` FP16, `3.35 TB/s` HBM3, exact ridge $I_{\mathrm{FP16}}^* = 295.2\ \mathrm{FLOP/B}$) with a $4096 \times 4096$ projection, $M = 1$ yields `1.0 FLOP/B` (**`0.34%`** utilization). Batching to $M = 32$ reuses weights across 32 users and lifts intensity to `31.5 FLOP/B` (`10.7%`), still well below the ridge. Compute saturation only arrives at **$M^* \approx 345$** (FP8 doubles both peak compute and intensity, leaving the critical batch size near `345`).

That motivates **Step 1: raise concurrency and move to FP8 + MoE**. Concurrency accounting tracks two separate costs. **Active weights $W_{\mathrm{bytes}} = P_{\mathrm{act}} b_w$ are shared across all streams and read once per step, whereas each stream's KV cache $S \cdot K_{\mathrm{tok}}$ scales linearly with stream count $C$.** Staying real-time at codec frame rate $f_r$ (hop $D_{\mathrm{hop}} = 1/f_r$) requires every step to finish within one hop (`E14-02`):

$$
t_{\mathrm{step}}(C) = \frac{W_{\mathrm{bytes}} + C \cdot S \cdot K_{\mathrm{tok}}}{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}} \le \frac{1}{f_r} \quad\Longrightarrow\quad C_{\max}^{\mathrm{BW}} = \left\lfloor \frac{\dfrac{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}}{f_r} - W_{\mathrm{bytes}}}{S \cdot K_{\mathrm{tok}}} \right\rfloor \tag{14-3}
$$

where $\eta_{\mathrm{bw}}$ is achievable bandwidth efficiency (typically `0.75`, giving `2,512.5 GB/s` on H100) and $K_{\mathrm{tok}}$ is full-model KV bytes per token (`128 KiB` in FP16 or `64 KiB` in FP8 for 32 layers, 8 KV heads, $d_k = 128$). Keep unit bases consistent under rule `N7`: memory uses binary `GiB` while bandwidth uses decimal `GB/s` (`1.00 GiB = 1.074 GB`), so mixing bases inflates capacity estimates by `7.4%`. Below is the 10-minute session budget on one `80 GiB` H100 (`8K` context at 12.5 Hz simplex; `60K` context at 50 Hz dual-track):

| Step 1 Configuration (10-min call, 1× H100 `80 GiB`) | Active Weights / Hop Budget | Per-Stream KV | Bandwidth Cap $C_{\max}^{\mathrm{BW}}$ | `80 GiB` VRAM Cap $C_{\max}^{\mathrm{VRAM}}$ | Active Bottleneck |
|---|---|---|---:|---:|---|
| **7.6B Dense FP16 · 12.5 Hz** (`8K`) | `14.2 GiB` / `201 GB` | `1.00 GiB` | `173` streams | **`61` streams** | Hits **VRAM wall** first |
| **30B-A3B MoE FP8 · 12.5 Hz** (`8K`) | `3.1 GiB` active / `201 GB` | `0.50 GiB` | **`368` streams** | **`96` streams** | All experts take `27.9 GiB`; hits **VRAM wall** |
| **7.6B Dense FP16 · 50 Hz Dual-Track** (`60K`) | `14.2 GiB` / `50.3 GB` | `7.32 GiB` | **`4` streams** | `8` streams | `4×` tighter hop & `7.3×` KV; hits **HBM wall** |

Step 1 delivers a sharp lesson. Moving to 3.3B-active MoE + FP8 cuts single-stream step time from `6.5 ms` to `1.5 ms` and lifts the bandwidth cap to `368` streams. However, all 30B expert weights must still stay resident in VRAM (`27.9 GiB`). Leaving `4 GiB` for runtime buffers caps KV capacity at $\lfloor(80 - 27.9 - 4)/0.50\rfloor = \mathbf{96}$ streams. Production sizing must always take the smaller of both walls: $\min(C_{\max}^{\mathrm{BW}},\, C_{\max}^{\mathrm{VRAM}})$.

![Figure 59: Roofline arithmetic intensity for omni Prefill vs. Decode and HBM bandwidth concurrency ceilings](../figures_en/fig59_ch12_prefill_decode_roofline.png)

**Reading Figure 59**: In panel `(a)`, single-stream decode sits deep on the bandwidth slope, `B=32` gains thirty-fold yet stays left of the ridge, and only long-audio prefill reaches the compute roof. In panel `(b)`, 12.5 Hz MoE FP8 reaches `368` bandwidth-limited streams while 50 Hz dual-track collapses to `4`, showing why lowering frame rate comes before tuning batch size.

<a name="sec-14-1-3"></a>

### 14.1.3 Dual-System Thinker–Talker Memory Ledger: The Vocoder Is Only `6%`

The baseline GQA KV formula appears in [Chapter 1 §1.2 Eq. (1-5)](01_problem-definition.md#sec-1-2). Dual-brain omni models such as Qwen3-Omni and MiniCPM-o 4.5 add two wrinkles: Thinker and Talker maintain separate KV caches with distinct layer counts and sequence lengths, while each subsystem runs at its own weight precision $b_u$. Total footprint is $M_{\mathrm{total}} = \sum_u P_u b_u + M_{\mathrm{KV}}^{\mathrm{think}} + M_{\mathrm{KV}}^{\mathrm{talk}} + M_{\mathrm{enc}} + M_{\mathrm{voc}} + M_{\mathrm{ovh}}$, where both KV caches share the same form (`E14-03`):

$$
M_{\mathrm{KV}}^{(\cdot)} = 2\, L_{\mathrm{lyr}}^{(\cdot)}\, B\, n_{\mathrm{kv}}^{(\cdot)}\, d_k^{(\cdot)}\, S^{(\cdot)}\, b_{\mathrm{kv}} \tag{14-4}
$$

Here superscript $^{(\cdot)}$ indexes `think` or `talk`, the factor `2` counts K and V tensors, $L_{\mathrm{lyr}}^{(\cdot)}, n_{\mathrm{kv}}^{(\cdot)}, d_k^{(\cdot)}, S^{(\cdot)}$ are layer count, KV heads, head dimension, and sequence length, and $b_{\mathrm{kv}}$ is bytes per KV element. Auditing a **9B single-stream edge omni deployment** (8.0B Thinker in `Q4_K_M`, which takes `0.56 B/param` after group scales, plus FP16 audio modules) exposes the true memory breakdown:

| Memory Item (9B Edge Single-Stream, $B = 1$) | Parameters / Shape | Precision | Footprint (`GiB`) | Engineering Takeaway |
|---|---|---|---:|---|
| **Thinker backbone weights** | `8.0B` | `Q4_K_M` (`0.56 B/p`) | `4.17` | `69.1%` of weights; main compression lever |
| **Talker + audio encoder weights** | `0.35B + 0.45B` | `FP16` | `1.49` | Preserves acoustic frontend and prosody planning |
| **Vocoder weights** | `0.20B` | `FP16` | **`0.37`** | Only **`6.2%`** of weights / **`3.8%`** of total RAM |
| **Thinker + Talker KV caches** | `36L/8H/8K` + `20L/4H/2K` | `FP16` | `1.16` | Thinker dominates (`1.125 GiB`) |
| **Encoder/vocoder workspaces & runtime** | Fixed sliding buffers | — | `2.50` | Weights `6.04 GiB`; total active RAM **`9.70 GiB`** |

This ledger foreshadows Step 3's golden rule. Leaving the entire vocoder in FP16 costs just `0.37 GiB`—under `4%` of total RAM. Compressing it to INT4 saves negligible memory while ruining audio fidelity. Over a 60-minute call (`45,000` tokens at 12.5 Hz), pure GQA KV grows to `5.5 GiB`. Switching to the **3:1 hybrid attention** from [Chapter 6 §6.4.3](06_multistream-omni-architectures.md#sec-6-4-3) (8 GQA layers plus 24 fixed-size Gated DeltaNet recurrent states) cuts total state back to **`1.38 GiB`** (`-75%`), though barge-in rollbacks require saving recurrent checkpoints.

<a name="sec-14-1-4"></a>

### 14.1.4 Dashboard Traps and Latency Snowballs: Why Mean `RTF = 0.91` Still Stutters

Even within concurrency caps and with mean `RTF < 1`, users still report audible clicks and dropouts. Two telemetry traps cause most of these incidents (`E14-04`):

1. **The 44-byte WAV header illusion**: A server flushes a 44-byte WAV header at `14 ms`, so HTTP monitoring celebrates `TTFB = 14 ms`. Yet the first playable PCM frame arrives at `218 ms`, leaving **`204 ms`** of dead air in the user's ear. Production SLOs must measure **`TTFA`** at the first playable PCM sample.
2. **Latency snowballs under sub-1.0 mean RTF**: For hop $D_{\mathrm{hop}} = 80\ \mathrm{ms}$, track inter-chunk latency $\mathrm{ICL}_i$, jitter MAD $\mathrm{Jitter}_{\mathrm{MAD}}$, and zero-stall SLO goodput $\mathrm{Goodput}_{\mathrm{SLO}}$:

$$
\mathrm{ICL}_i = t_{\mathrm{arr}, i} - t_{\mathrm{arr}, i-1}, \qquad
\mathrm{Jitter}_{\mathrm{MAD}} = \frac{1}{N - 1}\sum_{i=2}^{N}\bigl|\mathrm{ICL}_i - \overline{\mathrm{ICL}}\bigr|, \qquad
\mathrm{Goodput}_{\mathrm{SLO}} = \frac{\#\{\mathrm{TTFA} \le T_{\mathrm{SLO}} \;\land\; \mathrm{stalls} = 0\}}{T_{\mathrm{window}}} \tag{14-5}
$$

where $t_{\mathrm{arr}, i}$ is arrival time of chunk $i$, $\overline{\mathrm{ICL}}$ is the mean inter-chunk interval, $T_{\mathrm{SLO}}$ is the TTFA deadline, and $T_{\mathrm{window}}$ is the measurement window. Consider an 8-chunk trace `[62, 68, 66, 146, 62, 60, 60, 60] ms` against an `80 ms` hop. Its average is `73 ms`, so mean **`RTF = 0.91 < 1`** looks safe on a dashboard. Yet chunk 3's single `146 ms` scheduling spike arrives `+40 ms` late, stalls playback, and drags healthy chunk 4 (`+22 ms`) and chunk 5 (`+2 ms`) into lateness before chunk 6 clears the backlog. Adding a `45 ms` client jitter buffer absorbs that spike, at the direct cost of `+45 ms` TTFA.

```text
Timeline (ms): 218    298    378    458    538    618    698    778  <-- Play deadlines (every 80 ms)
Chunks 0..2  : [====] [====] [====]                                  <-- Steady-state early arrival
Chunk 3(146) :                  [=========!!SPIKE!!=> 498ms (+40ms stall)]
Chunk 4 (62) :                             [====> 560ms (on-budget, still +22ms late)]
Chunk 5 (60) :                                    [====> 620ms (still +2ms late)]
Chunks 6..7  :                                           [====] [====] (debt cleared)
```

![Figure 14-SVG-1: Streaming chunk latency snowball and BigVGAN Snake quantization amplification cliff](../figures_en/svg/svg_ch14_chunk_snake_cliff.svg)

**Reading Figure 14-SVG-1**: Panel `(a)` shows how even mild sustained overload (`RTF = 1.05`) adds `4 ms` of debt per chunk and drains an `80 ms` buffer by chunk 20, forcing production teams to keep `RTF <= 0.70` headroom. Panel `(b)` previews Step 3's vocoder `Snake` error cliff, anchoring both time-axis and waveform-axis shipping floors.

In the low-batch bandwidth-bound regime ($I \approx 1 \ll 300$), **speech speculative decoding** puts idle Tensor Cores to work. A tiny draft model guesses $K$ steps ahead (each costing fraction $\gamma$ of a target step), and the main model verifies all $K+1$ positions in a single weight fetch. For independent per-step acceptance rate $\alpha \in [0, 1)$, expected accepted length and net speedup are (`E14-04`):

$$
\begin{aligned}
S_K &= \mathbb{E}\bigl[L_{\mathrm{acc}}\bigr] = \sum_{j=0}^{K}\mathbb{P}(L_{\mathrm{acc}} > j) = \sum_{j=0}^{K}\alpha^j = 1 + \alpha + \alpha^2 + \dots + \alpha^K, \\
(1 - \alpha)S_K &= S_K - \alpha S_K = 1 - \alpha^{K+1} \;\Longrightarrow\; \mathbb{E}\bigl[L_{\mathrm{acc}}\bigr] = \frac{1 - \alpha^{K+1}}{1 - \alpha}, \\
S_{\mathrm{spec}}(\alpha, K, \gamma) &= \frac{\mathbb{E}\bigl[L_{\mathrm{acc}}\bigr]}{1 + K\gamma} = \frac{1 - \alpha^{K+1}}{(1 - \alpha)(1 + K\gamma)}
\end{aligned} \tag{14-6}
$$

where $L_{\mathrm{acc}}$ is accepted steps per round, $\alpha$ is step acceptance rate, $K$ is draft horizon, and $\gamma$ is draft-to-target step time ratio. Because neighboring audio codec entries sound nearly identical, strict token matching stalls at $\alpha = 0.35$, giving only **`1.03×`** speedup at $K=4, \gamma=0.12$. Grouping perceptually equivalent codes into **Acoustic Similarity Groups (ASG, PCG `arXiv:2511.13732`)** raises acceptance to $\alpha = 0.78$ and lifts net speedup to **`2.18×`**. Recent extensions add **`Speculative Listening`** (`arXiv:2611.06982`, drafting ahead during silence for `2.6–2.8×` speedup with `95.3%` zero-rewrite silence chunks) and feature-level **`EAGLE-ASR`** (`arXiv:2610.13506`, `1.9×` faster Whisper). Once high concurrency crosses into the compute-bound regime, parallel verification stops being free and speculative gains vanish.

---

<a name="sec-14-2"></a>

## 14.2 Step 2: Stage Disaggregation and Single-GPU SM Partitioning to Tame p99

Step 1 raised average throughput, yet p99 tail latency exploded under load. The reason is architectural mismatch inside one queue: Thinker decode is bandwidth-bound while long-audio prefill and flow-matching vocoders are compute-bound. Sharing one serial queue lets a single `400 ms` prefill park across the express checkout lane, blocking dozens of `80 ms` vocoder chunks behind it.

<a name="sec-14-2-1"></a>

### 14.2.1 Three Universal Serving Foundations

> **PagedAttention / Continuous Batching / Chunked Prefill 101 Stepping-Stone**
>
> - **PagedAttention**: Splits variable-length key-value caches into fixed-size memory pages, eliminating VRAM fragmentation across concurrent calls.
> - **Continuous Batching**: Releases each finished utterance immediately and admits a waiting request on the next step, rather than stalling for the longest sentence in a batch.
> - **Chunked Prefill**: Slices long incoming audio into micro-chunks interleaved with active decode steps, breaking head-of-line (HoL) blocking.

Before splitting GPUs or SMs, every production voice engine builds on three shared foundations:

1. **Paged KV and prefix caching (PagedAttention / RadixAttention)**: Keep system prompts, personas, and zero-shot speaker prompts pinned in reusable prefix blocks (trimming CosyVoice single-stream P50 first chunk from `220 ms` to `185 ms`).
2. **CUDA Graph capture**: Record hundreds of tiny Talker and vocoder kernel launches per millisecond into bucketed static graphs to eliminate CPU dispatch bubbles.
3. **Asynchronous micro-chunk handoff**: Remove sentence-level barriers and push acoustic tokens downstream every few frames.

![Figure 14-ARCH-1: Cloud omni streaming serving dual paradigms (vLLM-Omni / SGLang-Omni / TRT-LLM three-pool disaggregation vs. VoxServe 132-SM three-lane partitioning)](../figures_en/svg/svg_arch_ch14_serving_vllm_sglang_voxserve.svg)

**1-2-1 Architecture Breakdown (Figure 14-ARCH-1)**: This diagram contrasts the two cloud topologies that meet a strict `TTFA <= 200 ms` budget. Paradigm A (`vLLM-Omni / SGLang-Omni / TRT-LLM`) places the encoder, Thinker, and Talker/vocoder into three isolated GPU replica pools connected by zero-copy shared memory (SHM), NCCL, or RDMA with barge-in rollback, making it the default for multi-node 10B+ clusters. Paradigm B (`VoxServe`) uses CUDA Green Contexts inside one `80 GiB` H100 to carve `132` SMs into a `100-SM` LM lane and a `32-SM` codec lane, topped by a `132-SM` urgent preemption lane that lifts p99 throughput from `4` to `44 req/s`. Choose single-GPU SM partitioning whenever a 1B–7B model fits comfortably in VRAM, switch to three-pool disaggregation once weights plus KV outgrow one GPU, and always measure `TTFA` at the first playable PCM sample.

<a name="sec-14-2-2"></a>

### 14.2.2 Multi-GPU Three-Pool Disaggregation and the `2,048×` Hidden-State Wall

For large dual-brain models like Qwen3-Omni, **stage disaggregation** splits `Thinker`, `Talker`, and `Code2Wav/DiT` into independent GPU replica pools. Like separating full shopping carts from express checkout, this removes cross-request head-of-line blocking (see M/G/1 queueing derivation in [Appendix C §23.5](23_appendix-advanced-math.md#sec-23-5)).

Disaggregation immediately exposes a transport wall. Text microservices only forward 4-byte integer token IDs, whereas Thinker passes high-dimensional continuous hidden states $\mathbf{h}_t \in \mathbb{R}^{d_{\mathrm{think}}}$ carrying prosody and emphasis to Talker. Their bandwidth ratio is (`E14-05`):

$$
\mathrm{BW}_{\mathrm{hid}} = B \cdot f_r \cdot d_{\mathrm{think}} \cdot b_h, \qquad \mathrm{BW}_{\mathrm{id}} = B \cdot f_r \cdot 4, \qquad \frac{\mathrm{BW}_{\mathrm{hid}}}{\mathrm{BW}_{\mathrm{id}}} = \frac{d_{\mathrm{think}} \cdot b_h}{4} \tag{14-7}
$$

where $B$ is concurrent streams, $f_r$ is frame rate, $d_{\mathrm{think}}$ is Thinker hidden dimension, and $b_h$ is bytes per hidden element. At $d_{\mathrm{think}} = 4096$ in FP16 ($b_h = 2\ \mathrm{B}$), transport traffic jumps by **`2,048×`**. Thirty-two `12.5 Hz` streams need only `1.6 KB/s` for IDs, but `3.3 MB/s` for continuous states—and thousand-stream clusters or added vision features reach `GB/s` scale. Cross-stage data planes therefore rely on **zero-copy shared memory (SHM), NVLink/NCCL, or RDMA (NIXL / Mooncake)** rather than JSON over HTTP.

![Figure 125: Disaggregated multi-stage omni serving vs. VoxServe single-H100 132-SM spatial partitioning](../figures_en/fig125_concept_disaggregated_serving.png)

**Reading Figure 125**: Panel `(a)` isolates long prefill from real-time vocoding across three pools (35–50 FP8 streams run at roughly `0.004–0.006 USD/min` compute cost). Never mix multi-GPU concurrency isolation with single-stream chunking gains: on `1×A100`, `vLLM-Omni` cuts single-stream `Qwen3-Omni` first audio from offline `426 s` to `1,164 ms` (`RTF 0.21`) via micro-chunking and CUDA Graphs, whereas the `64 ms` anchor comes from standalone `Qwen3-TTS` on `1×H200`. Panel `(b)` shows the single-GPU answer for 1B–7B models where inter-GPU hops add needless overhead.

<a name="sec-14-2-3"></a>

### 14.2.3 Single-GPU SM Spatial Partitioning: `VoxServe` Three-Lane Preemption

One H100 holds `132` Streaming Multiprocessors (SMs)—like `132` parallel burners. To exploit that hardware, **`VoxServe`** (`arXiv:2602.00269`) uses CUDA Green Contexts to split one GPU into a `100-SM` **LM lane** and a `32-SM` **background codec lane**. A third **urgent preemption lane across all `132 SMs`** then handles fresh first chunks and near-deadline audio.

Because the LM is bandwidth-bound (weak SM scaling exponent $\beta_{\mathrm{LM}} = 0.55$) while the vocoder is compute-bound (stronger exponent $\beta_{\mathrm{cod}} = 0.82$), coupled pipeline capacity follows a bottleneck power law (`E14-06`):

$$
R_{\mathrm{cap}}(S_{\mathrm{LM}}, S_{\mathrm{cod}}) = \eta_{\mathrm{host}}\, \eta_{\mathrm{urg}} \cdot \min\!\left(R_{\mathrm{LM}}^0 \left(\frac{S_{\mathrm{LM}}}{S_{\mathrm{tot}}}\right)^{\beta_{\mathrm{LM}}},\; R_{\mathrm{cod}}^0 \left(\frac{S_{\mathrm{cod}}}{S_{\mathrm{tot}}}\right)^{\beta_{\mathrm{cod}}}\right) \tag{14-8}
$$

where $S_{\mathrm{LM}} + S_{\mathrm{cod}} = S_{\mathrm{tot}} = 132$, $R_{\mathrm{LM}}^0$ and $R_{\mathrm{cod}}^0$ are full-GPU stage capacities, and $\eta_{\mathrm{host}}, \eta_{\mathrm{urg}}$ capture host scheduling efficiency and urgent-lane overhead. Under the `E14-06` baseline ($R_{\mathrm{LM}}^0 = 58.8$, $R_{\mathrm{cod}}^0 = 160\ \mathrm{req/s}$, $\eta_{\mathrm{urg}} = 0.97$), the two curves intersect right at `100/32 SMs`:

| Single-H100 SM Split & Host Mode | $R_{\mathrm{LM}}$ / $R_{\mathrm{cod}}$ (`req/s`) | Bottleneck Diagnosis | `90% SLO` Throughput | `99% SLO` Throughput |
|---|---|---|---:|---:|
| **`132/0 SM` Unpartitioned Serial** | Shared serial queue | Cross-request head-of-line stalls | `42.0 req/s` | `30.2 req/s` |
| **`116/16 SM` Imbalanced Split** | `54.8 / 28.4` | Vocoder starved | `27.5 req/s` | `25.2 req/s` |
| **`100/32 SM` (Synchronous Host)** | `50.5 / 50.1` | Host dispatch bubbles (`×0.78`) | `37.9 req/s` | `34.7 req/s` |
| **`100/32 SM` (Async Optimal)** | `50.5 / 50.1` | Exact two-stage balance | **`48.6 req/s`** | **`44.5 req/s`** (`+47%`) |

![Figure 60: VoxServe single-H100 SM spatial partitioning (100/32 SMs) and 200 ms TTFA throughput comparison](../figures_en/fig60_ch12_voxserve_sm_partition.png)

**Reading Figure 60**: Panel `(a)` peaks sharply at `100/32 SMs` where LM and codec rates match. Under a strict zero-stall `200 ms TTFA` SLO in panel `(b)`, naive serial serving falls to `4 req/s`, general single-GPU engines reach `10–12 req/s`, and `VoxServe` sustains **`44 req/s`** (`3.7×` over general engines). Note on Figure 125: the schematic card in Figure 125's bottom-right corner cites a simplified `34 req/s` figure for an imbalanced `116/16 SM` split, whereas the table above and `E14-06` apply Eq. `(14-8)` with full sublinear exponents and preemption overhead to get **`27.5 / 25.2 req/s`** (`90% / 99% SLO`); both confirm severe vocoder starvation under `116/16`. Once model weights plus KV exceed one GPU, fall back to §14.2.2 multi-GPU disaggregation.

<a name="sec-14-2-4"></a>

### 14.2.4 Production Streaming Serving Architecture Matrix

Cloud and edge serving engines have converged into four clear architectural tracks. Full version tables live in [`ecosystem.html#tab-ops`](../site_en/ecosystem.html#tab-ops) and [`HB-04 §5.1`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-5-1); never rank across rows with different hardware or models:

| Serving Track & Flagship Engine | Core Mechanism | Representative Measured Anchor | Best-Fit Workload |
|---|---|---|---|
| **Multi-GPU 3-Pool (`vLLM-Omni`)** | Separate `Thinker → Talker → Code2Wav` pools + duplex affinity | `1×A100` Qwen3-Omni `1,164 ms` (`RTF 0.21`); `1×H200` Qwen3-TTS `64 ms` | Large multi-node high-concurrency omni |
| **Control/Data Split (`SGLang-Omni` / `Diffusion`)** | Decoupled control plane + SHM/NCCL/RDMA + `/v1/realtime` rollback | `1×H200` single-stream CFM `RTF = 0.051` (`19.7×` real-time) | Full-duplex voice agents & flow matching |
| **Single-GPU SM Split (`VoxServe`)** | CUDA Green Contexts `100/32 SMs` + `132-SM` urgent lane | `1×H100` Qwen3-TTS-1.7B `<=200 ms` at **`44 req/s`** (p99) | 1B–7B models under strict tail SLO |
| **C++ Fusion (`TensorRT-LLM + Triton` / `TRT-Edge-LLM`)** | Decoupled gRPC + zero-copy BLS; pure C++ edge runtime | H100 Whisper `~96 ms` (`2,400×` on 8-MIG); Jetson Thor/Orin | Fixed private-cloud & automotive/robot edge |

> **Case-06 · Full `200 ms` First-Packet Call: 7-Stage Latency & H100 `80 GiB` @ `B=32` VRAM Dual-Ledger Walkthrough**
>
> Trace one live full-duplex call from end-of-user-speech to the first playable PCM sample in the headset across seven sequential stages. We track both the **time ledger (closing at exactly `200 ms`)** and the **VRAM ledger on one `80 GiB` H100 running 30B-A3B MoE FP8 at `B=32` streams and `8K` context (`58.6 GiB / 80 GiB`)**, pairing each bottleneck with a real audition probe:
>
> | Pipeline Stage (Sequential) | First-Packet Latency | Cumulative Time | `B=32` VRAM / Buffer Ledger (H100 `80 GiB`) | Distortion Boundary & Audition Probe |
> |---|---:|---:|---|---|
> | **1. Client capture & Opus framing** | `20 ms` | `20 ms` | On-device ring PCM buffer (`0 GiB` GPU) | `20 ms` hop; source probe [`broadcast_sibilant_en.wav`](../assets/audio/v2/scenes/broadcast_sibilant_en.wav) |
> | **2. SFU forwarding & uplink** | `28 ms` | `48 ms` | Stateless media gateway (Selective Forwarding Unit) | Keep traffic on regional low-jitter UDP without TCP retries |
> | **3. Streaming audio encoder** | `28 ms` | `76 ms` | FP16 weights `0.9 GiB` + sliding features `1.4 GiB` | Hold activations at `W4A8/FP8`; ban `W4A4` to protect sibilants |
> | **4. Thinker first decode step** | `38 ms` | `114 ms` | Full FP8 experts `27.9 GiB` + 32-stream FP8 KV `16.0 GiB` | PagedAttention + Chunked Prefill break head-of-line stalls |
> | **5. Talker first acoustic block** | `38 ms` | `152 ms` | FP16 weights `0.9 GiB` + acoustic KV `2.1 GiB` | 2-step distillation prevents overshoot: [`ch13_ode_2step_naive_euler_collapse.wav`](../codes/chapters/ch13/audio/ch13_ode_2step_naive_euler_collapse.wav) vs. [`ch13_ode_2step_meanflow_clean.wav`](../codes/chapters/ch13/audio/ch13_ode_2step_meanflow_clean.wav) |
> | **6. WOLA vocoder synthesis** | `12 ms` | `164 ms` | FP16 weights `0.4 GiB` + CUDA Graph workspace `5.0 GiB` | Weighted Overlap-Add (WOLA) stays FP16/FP32: [`ch13_vocoder_full_int4_buzz.wav`](../codes/chapters/ch13/audio/ch13_vocoder_full_int4_buzz.wav) vs. [`ch13_vocoder_mixed_int8_fp32tail.wav`](../codes/chapters/ch13/audio/ch13_vocoder_mixed_int8_fp32tail.wav) |
> | **7. Downlink, jitter buffer & PLC** | `36 ms` | **`200 ms`** | Framework & comm reserve `4.0 GiB`; total **`58.6 GiB`** | Zero-fill vs. linear Packet Loss Concealment (PLC) at 5% loss: [`ch12_loss5_zerofill.wav`](../codes/chapters/ch12/audio/ch12_loss5_zerofill.wav) vs. [`ch12_loss5_linear_plc.wav`](../codes/chapters/ch12/audio/ch12_loss5_linear_plc.wav) |
>
> **Dual-ledger check**: On the time axis, `20 + 28 + 28 + 38 + 38 + 12 + 36 = 200 ms` leaves zero slack, so any single `25 ms` slip breaches the SLO. On the memory axis, `27.9 + 0.9 + 0.9 + 0.4 + 16.0 + 1.4 + 2.1 + 5.0 + 4.0 = 58.6 GiB` leaves `21.4 GiB` of headroom on an `80 GiB` card, proving that keeping the vocoder in FP16 (`0.4 GiB`, `< 0.7%`) is virtually free compared to risking INT4 metallic buzz.

---

<a name="sec-14-3"></a>

## 14.3 Step 3: The Mobile Full-INT4 Buzz Trap → Heterogeneous Quantization Law

With cloud p99 safely under `200 ms`, the diary hits its nastiest surprise in **Step 3**: moving the 9B omni stack onto phones and laptops. Applying standard text-LLM 4-bit quantization uniformly across the entire model barely nudges WER—until you put on headphones. Synthesized vowels ring with harsh high-frequency metallic buzz, crisp `/s/` and `/sh/` sibilants dissolve into gritty static, and vocal emotion flattens out.

The root cause is simple. An omni model is not a uniform block of matrix multiplies; it combines **an LLM backbone, a continuous audio encoder, and a neural codec/vocoder** with drastically different numerical sensitivities.

<a name="sec-14-3-1"></a>

### 14.3.1 Quantization SNR (`6B + 5 - CF`), 1.6-Bit Packing & "Meadow vs. Cliff Edge"

Uniform quantization replaces a vernier caliper with a coarse wooden ruler. INT8 offers `255` symmetric ticks, whereas INT4 leaves just `15` levels $\{-7,\dots,+7\}$. A single outlier in `[0.1, -0.3, 0.5, 6.0]` stretches a tensor-wide step to `0.86`, zeroing out normal weights and dropping local SNR to `1.9 dB`; per-channel scaling fixes that immediately. For bit-width $B \ge 2$, symmetric quantization and asymmetric affine quantization (ideal for non-negative ReLU activations) are (`E14-07`):

$$
\mathbf{Q} = \mathrm{clip}\!\left(\left\lfloor \frac{\mathbf{X}}{\Delta_{\mathrm{sym}}} \right\rceil,\; -q_{\max},\; q_{\max}\right), \qquad \widehat{\mathbf{X}} = \Delta_{\mathrm{sym}}\,\mathbf{Q} \tag{14-9}
$$

$$
\mathbf{Q} = \mathrm{clip}\!\left(\left\lfloor \frac{\mathbf{X}}{\Delta_{\mathrm{asym}}} \right\rceil + z_p,\; 0,\; 2^B - 1\right), \qquad \widehat{\mathbf{X}} = \Delta_{\mathrm{asym}}\,(\mathbf{Q} - z_p) \tag{14-10}
$$

where $q_{\max} = 2^{B-1} - 1$, $\Delta_{\mathrm{sym}} = \max|\mathbf{X}| / q_{\max}$, and asymmetric mode maps $[x_{\min}, x_{\max}]$ across all $2^B$ levels via zero-point $z_p$, gaining one full bit (`~6 dB`, lifting `E14-07` ReLU SNR from `17.6 dB` to `24.3 dB`).

Skip memorizing four-decimal constants or re-integrating Chapter 0's uniform noise floor. On the production floor, one five-second rule estimates quantization signal-to-noise ratio (**`6B + 5 - CF`**, matching [Chapter 0 §0.1.2](00_math-foundations.md#sec-0-1-2)):

$$
\mathbb{E}\bigl[e^2\bigr] = \frac{\Delta_B^2}{12}, \qquad \mathrm{SQNR}_{\mathrm{dB}} = 10\log_{10}\!\left(\frac{\sum_j x_j^2}{\sum_j (\hat{x}_j - x_j)^2}\right) \approx 6\,B + 5 - \mathrm{CF}_{\mathrm{dB}} \tag{14-11}
$$

where $\Delta_B$ is the quantization step, $e$ is rounding error, and $\mathrm{CF}_{\mathrm{dB}}$ is the signal crest factor (peak-to-RMS ratio). This single formula explains why speech hates low bits. A smooth **sine wave** has $\mathrm{CF}_{\mathrm{dB}} \approx 3\ \mathrm{dB}$, earning $48 + 5 - 3 = \mathbf{50\ \mathrm{dB}}$ at 8-bit. **Real speech** spikes on loud vowels and whispers on fricatives, pushing $\mathrm{CF}_{\mathrm{dB}}$ to **`12–18 dB`**. Plugging INT4 ($B=4$) into `6B + 5 - CF` leaves just $24 + 5 - 18 = \mathbf{11\ \mathrm{dB}}$—burying delicate sibilants and breath cues inside rounding noise.

For ultra-compact backbones, **1.6-bit ternary quantization** uses neat base-3 packing. Restricting each weight to $\{-1, 0, +1\}$ gives $3^5 = 243 \le 256$ combinations for five weights, fitting losslessly into `1` byte (`8 bits`) at $8/5 = \mathbf{1.6\ \mathrm{bits/param}}$ (`0.20 B/param`). Thus 1.7B `KittenTTS 2` needs only `324 MiB` of raw ternary weights and `~469 MiB` (`492 MB`) packaged with group scales and high-precision acoustic heads—under one-sixth of FP16 (`3.17 GiB`).

**Why should bits never be split evenly across layers? Think "flat meadow vs. cliff edge."**

Picture the loss surface as terrain. Redundant inner LLM layers sit on a **wide, flat meadow**: a half-step of rounding error barely changes elevation. Output layers of a 24 kHz vocoder stand on a **sheer cliff edge**—amplified by $1920\times$ upsampling with thousand-fold higher curvature—where the same half-step sends audio tumbling off a precipice. Second-order curvature (diagonal Hessian $\bar{H}_l$, derived in [Appendix C §23.6](23_appendix-advanced-math.md#sec-23-6)) shows that every extra bit quarters quantization distortion ($\Delta\mathcal{L}_l \propto \bar{H}_l \cdot 4^{-B_l}$). Under a fixed average bit budget $\bar{B}$, optimal allocation always drains bits from flat meadow layers to protect cliff-edge layers (in `E14-11`, keeping an `8-bit` average while shifting `[8,8,8,8]` to `[4,4,8,16]` cuts total distortion by `1.89×`):

$$
\min_{\{B_l\}} \sum_{l=1}^{L_{\mathrm{lyr}}} \Delta\mathcal{L}_l(B_l) \qquad \text{s.t.}\qquad \frac{\sum_{l=1}^{L_{\mathrm{lyr}}} N_l B_l}{\sum_{l=1}^{L_{\mathrm{lyr}}} N_l} \le \bar{B} \tag{14-12}
$$

where $N_l$ and $B_l$ are parameter count and bit-width of layer $l$, and $\Delta\mathcal{L}_l(B_l)$ is its induced loss increase.

![Figure 126: Three-subsystem heterogeneous quantization sensitivity spectrum and safe precision boundaries](../figures_en/fig126_concept_hetero_quant_3subsystems.png)

**Reading Figure 126**: The top precision bars mark three hard boundaries. Thinker backbones safely drop to FP8 or `W4A16`, audio encoders stop at `W4A8` (no 4-bit activations), and vocoders—despite holding only `1%–6%` of weights—must stay in FP16/FP32.

<a name="sec-14-3-2"></a>

### 14.3.2 Subsystem 1: The LLM Backbone's Lexical Blind Spot & Rotation/KV Compression

Even the resilient LLM backbone hides a **lexical blind spot** (Geng et al., `arXiv:2609.26823`). Under 6-bit mixed quantization of Qwen2-Audio, FLEURS speech translation barely moves (`-0.13 chrF`, 95% CI spans zero), because lexical cues sit far from decision boundaries. On prosody-dependent RAVDESS emotion recognition, however, accuracy drops from `70.1%` to `66.4%` (**`-3.71 pp`**, $p = 0.015$), and `E14-08` shows a `-34 pp` collapse at 4-bit. Subtle vocal cues live right next to the quantization dead zone.

Two techniques stabilize aggressive backbone compression. First, **orthogonal outlier rotation**: **QuaRot** (`2404.00456`) applies a Hadamard transform that flattens a spiky channel `[10.0, 0.2]` into `[7.2, 6.9]`; **SpinQuant** (`2405.16406`) learns fusible orthogonal rotations that lift Mistral-7B `W4A4KV4` average accuracy from `52.4%` to `68.6%`. Second, **KIVI asymmetric 2-bit KV compression** (`2402.02750`) quantizes Keys per-channel (matching vertical channel outliers) and Values per-token (matching sparse time-step spikes) while keeping a 128-token FP16 residual window for `2.6×` peak memory savings. Neither method automatically rescues paralinguistics, so emotion probes remain mandatory before launch.

<a name="sec-14-3-3"></a>

### 14.3.3 Subsystem 2: The Audio Encoder Activation Line (`W4A8` vs. `W4A4`)

Continuous audio encoders (Whisper Encoder, Conformer, AuT) process loud vowels alongside faint 4–7 kHz voiceless fricatives (`/s/`, `/sh/`, `/f/`). Plugging $\mathrm{CF} \approx 18\ \mathrm{dB}$ into Eq. `(14-11)` predicts ~`11 dB` SNR for INT4 activations—too coarse to preserve crisp sibilants. Conformer-L QAT (`arXiv:2203.15952`) confirms this cliff on LibriSpeech `test-other`: FP32 sits at `4.4%` WER, `W4A8` holds steady at **`4.4%`**, yet pushing activations to INT4 (`W4A4`) spikes WER to **`8.2%`** (`+3.8 pp`). Whisper-small PTQ (`arXiv:2511.08093`) similarly finds dynamic INT8 lossless at `-57%` size while coarse 4-bit degrades noisy speech.

> **Audio Pack v2 Sibilant Stress Source + Group B Audition (`W4A8` vs. `W4A4`; lower volume first)**
>
> - **English high-frequency sibilant probe (Audio Pack v2)**: [`broadcast_sibilant_en.wav`](../assets/audio/v2/scenes/broadcast_sibilant_en.wav) (`16 kHz / 4.67 s`, reading *"Sixty-six crisp silver scissors swiftly slice silky satin sheets across the studio."*, with **`22.7%`** of total energy in `4–8 kHz`). Feed it directly into `toy 10` below to stress-test fricative survival.
> - **Encoder `W4A8` safe tier**: [ch13_encoder_w4a8_fricative_clean.wav](../codes/chapters/ch13/audio/ch13_encoder_w4a8_fricative_clean.wav) (derived from real female speech at 8 dB SNR, shared gain `1.0008`, SI-SDR `23.2 dB`, fricative error `-16.5 dB`).
> - **Encoder `W4A4` collapse**: [ch13_encoder_w4a4_fricative_degraded.wav](../codes/chapters/ch13/audio/ch13_encoder_w4a4_fricative_degraded.wav) (SI-SDR plunges to `7.1 dB`, fricative error spikes to `-1.0 dB`, turning sharp sibilants into gritty hiss).

<a name="sec-14-3-4"></a>

### 14.3.4 Subsystem 3: The Vocoder `Snake` Amplification Cliff & Three-Subsystem Law

Step 3's metallic buzz comes straight from the vocoder tail. To preserve periodic speech harmonics, BigVGAN-class vocoders add a periodic activation `Snake` with frequency parameter $\alpha_{\mathrm{snk}}$ (`E14-10`):

$$
\mathrm{Snake}_{\alpha_{\mathrm{snk}}}(x) = x + \frac{1}{\alpha_{\mathrm{snk}}}\sin^2(\alpha_{\mathrm{snk}} x), \qquad \frac{\mathrm{d}}{\mathrm{d}x}\mathrm{Snake}_{\alpha_{\mathrm{snk}}}(x) = 1 + \sin(2\alpha_{\mathrm{snk}} x) \in [0, 2], \qquad \frac{\mathrm{d}^2}{\mathrm{d}x^2}\mathrm{Snake}_{\alpha_{\mathrm{snk}}}(x) = 2\alpha_{\mathrm{snk}}\cos(2\alpha_{\mathrm{snk}} x) \tag{14-13}
$$

where $x$ is pre-activation amplitude and $\alpha_{\mathrm{snk}} > 0$ sets harmonic frequency. Expanding a small quantization error $\delta x$ to second order gives $(1 + \sin 2\alpha_{\mathrm{snk}} x)\,\delta x + \alpha_{\mathrm{snk}}\cos(2\alpha_{\mathrm{snk}} x)\,(\delta x)^2$. High-frequency channels ($\alpha_{\mathrm{snk}} = 5.0$) turn a tiny `0.05` INT4 rounding error into a $28.6^\circ$ phase shift: slope peaks nearly **double** error amplitude, while curvature peaks inject `25%` second-harmonic distortion spurs that upsample into piercing metallic buzz.

> **10-Second Mental Math: Why One Outlier Zeroes Out Fricative Channels Under Per-Tensor 4-Bit**
>
> Suppose four acoustic hidden channels hold `[70, 2, 1, 1]`, where channel 0 carries a loud vowel outlier and channels 1–3 carry faint voiceless fricatives. Under symmetric **per-tensor 4-bit** quantization (`[-7, +7]`, dividing strictly by `7`), the shared step stretches to $\Delta = 70 / 7 = \mathbf{10}$ (dead-zone radius $\Delta/2 = 5$). Rounding yields `round(70/10) = +7` followed by `0, 0, 0`—dequantizing to **`[70, 0, 0, 0]`** and wiping all three fricative channels into zero. Switching to **per-channel 4-bit** gives each channel its own scale (`70/7, 2/7, 1/7, 1/7`), mapping every entry to `+7` and recovering **`[70, 2, 1, 1]`** without losing a single sibilant cue.

Meta's **`T-Mimi`** (`arXiv:2601.20094`, 12 causal Transformer layers plus a linear waveform head) proves the mobile sweet spot under matched QAT (converged full-precision PESQ-WB reference `3.21`):

| T-Mimi Layer-Wise QAT Setup | Size (`MiB`) | PESQ-WB ($\uparrow$) | SI-SDR (`dB`) | Mobile Deployment Verdict |
|---|---:|---:|---:|---|
| **Full 4-bit** (50k steps) | `19.5` | **`2.32`** | `15.8` | Drops `-0.67` vs. matched mixed precision; audible metallic buzz |
| **Full 8-bit** (50k steps) | `38.9` | `2.74` | `18.4` | Quantized waveform head leaves high-frequency roughness |
| **$T_{1\text{–}10}$ 8-bit + last 2 layers & head FP32** | **`65.5`** (`-58%`) | **`2.99` (50k) / `3.16` (conv.)** | **`19.6`** | `4.4 ms` per `80 ms` chunk on Galaxy S22 (`RTF 0.055`) |

> **Live Audition (Group A · Vocoder Cliff + 10-Second `toy 10` Probe; lower volume first)**
>
> Derived from `en_female_clean.wav` at shared gain `1.1357`: listen to the [FP32 reference](../codes/chapters/ch13/audio/ch13_ref_fp32_speech.wav), switch to [mixed precision (inner INT8 + tail FP32, SI-SDR `34.7 dB`)](../codes/chapters/ch13/audio/ch13_vocoder_mixed_int8_fp32tail.wav), then click the [full-INT4 counterexample (SI-SDR `7.4 dB`, metallic buzz `+5.1 dB`)](../codes/chapters/ch13/audio/ch13_vocoder_full_int4_buzz.wav) to hear buzz ring across every sustained vowel. Reproduce the sibilant collapse yourself in ten seconds:
>
> ```bash
> .venv/bin/python scripts/omni_lab.py toy 10 --in assets/audio/v2/scenes/broadcast_sibilant_en.wav
> ```

![Figure 61: Three-subsystem quantization ablations: LLM lexical blind spot, encoder W4A8/W4A4, and T-Mimi layer-wise QAT](../figures_en/fig61_ch12_hetero_quant_tmimi.png)

**Reading Figure 61**: Panel `(a)` confirms flat translation alongside a `-3.71 pp` emotion drop under 6-bit backbone compression. Panel `(b)` shows coarse encoder quantization amplifying noisy WER, and panel `(c)` aligns `T-Mimi` 24 kHz PESQ with `E14-10` 16 kHz SI-SDR to lock in the payoff of FP32 tail protection.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en&embed=1" data-sim-title="Lab 6 Interactive Micro-Simulator: Heterogeneous Quantization Vocoder Audition & VRAM Concurrency Calculator">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 6 Heterogeneous Quantization Audition &amp; VRAM Concurrency Calculator
      <span class="sim-embed-sub">Switch between 7B dense and 30B-A3B MoE across three-subsystem precisions (including 1.6-bit ternary) in Tab 6A to check H100 VRAM/bandwidth ceilings and audition the full-INT4 metallic buzz counterexample (PESQ 2.99 vs. 2.32)</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Three-Subsystem Heterogeneous Quantization Law (Step 3 Rulebook)**
>
> 1. **Thinker backbone**: Cloud FP8/INT8; edge `W4A16` or `Q4_K_M` (1.6-bit ternary for ultra-small targets). Always run an emotion probe before release.
> 2. **Talker & audio encoder**: Hold FP16/BF16, FP8, or dynamic INT8 (`W4A8` with QAT). Never use `W4A4`.
> 3. **Codec decoder & vocoder**: Only `1%–6%` of weights; default to **FP16/FP32**. Under extreme phone RAM limits, use `T-Mimi` (8-bit inner QAT + FP32 last two layers and waveform head).

---

<a name="sec-14-4"></a>

## 14.4 `[★★ Advanced Track]` Few-Step Flow Distillation & Long-Audio Dynamic Compute

After disaggregation and heterogeneous quantization, two compute mountains remain. Generation-side flow matching with CFG (two passes per step) often burns `20–64 NFE`, while 1-hour understanding produces `90K–180K` tokens that overwhelm $O(S^2)$ prefill.

<a name="sec-14-4-1"></a>

### 14.4.1 Few-Step Flow Distillation (`1–4 NFE`): Straightening Mountain Switchbacks

Standard flow matching learns instantaneous tangent velocity. Cutting a curved velocity field down to 2 Euler steps is like driving blindfolded off a hairpin mountain turn: on `E14-12`'s 2D spiral field, 2-step Euler ends at error `3.00` (versus `0.008` for 16-step midpoint). Three distillation families straighten trajectories and absorb CFG into a single pass. First, **Shortcut** models enforce that one step of size $2\delta$ matches two steps of $\delta$. Next, **MeanFlow** directly predicts average chord velocity over $[\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}]$, while `IntMeanFlow` drops costly JVP backprop via integral averages. Finally, **Lagrangian Self-Distillation (LSD)** skips a separate teacher altogether, enabling 100M `Kyutai Pocket-TTS` to run at `6×` real-time on two M4 CPU cores.

> **Live Audition (Group C · Few-Step ODE Distillation, shared gain `1.1806`; lower volume first)**: Compare the [16-step midpoint reference](../codes/chapters/ch13/audio/ch13_ode_16step_reference.wav), the [naive 2-step Euler collapse](../codes/chapters/ch13/audio/ch13_ode_2step_naive_euler_collapse.wav) (SI-SDR `-19.7 dB`, muffled overshoot), and [2-step MeanFlow distillation](../codes/chapters/ch13/audio/ch13_ode_2step_meanflow_clean.wav) (SI-SDR `+18.9 dB`, crisp quality at `8×` fewer steps).

![Figure 62: Few-step flow distillation quality across 1–32 NFE and streaming RTF / RTFx speedup](../figures_en/fig62_ch12_fewstep_distill_nfe.png)

**Reading Figure 62**: In panel `(a)`, undistilled OT-CFM + CFG falls off a cliff at `2 NFE`, whereas `IntMeanFlow` and `Kyutai LSD` hug the ceiling across the **`2–4 NFE` sweet spot**. In panel `(b)`, 16-step CFG (`32 NFE`) takes `102.4 ms`, breaching an `80 ms` hop (`RTF = 1.28`), while `2 NFE` cuts it to `RTF = 0.08` (`12.5×` real-time). Prefer `2–4 NFE` over 1-step in production to avoid slight wideband fricative dullness.

<details data-pdf-mode="open-compact">
<summary>Advanced Expansion: Five Few-Step Distillation Families (Forward Flow Time τ = 0 Noise → 1 Speech, Eqs. 14-14 to 14-18)</summary>

All equations follow [Chapter 5 §5.2](05_tts-speech-generation.md#sec-5-2)'s forward flow time $\tau = 0 \to 1$ and global notation `N2/N5`:

- **1. Consistency Models (CoMoSpeech `2305.06908` / FlashSpeech `2404.14700`)**: Map any trajectory point directly to the endpoint with boundary identity:
  $$
  f_\theta(\mathbf{z}_\tau, \tau) = f_\theta(\mathbf{z}_{\tau'}, \tau') \quad \forall\,\tau,\tau' \in [0, 1], \qquad f_\theta(\mathbf{z}_1, 1) = \mathbf{z}_1 \tag{14-14}
  $$
  where $\mathbf{z}_\tau$ is the noisy latent at flow time $\tau$ and $f_\theta$ is the consistency map.
- **2. Rectified Flow + CFG Absorption (VoiceFlow `2309.05027` / ZipVoice `2506.13053`)**: ZipVoice-Distill at 4 NFE runs `23.7×` faster than 32-NFE F5-TTS on H20:
  $$
  \mathbf{v}_{\mathrm{cfg}}(\mathbf{z}_\tau, \tau, \mathbf{c}) = w_{\mathrm{cfg}}\,\mathbf{v}_{\mathrm{teach}}(\mathbf{z}_\tau, \tau, \mathbf{c}) - (w_{\mathrm{cfg}} - 1)\,\mathbf{v}_{\mathrm{teach}}(\mathbf{z}_\tau, \tau, \varnothing) \tag{14-15}
  $$
  where $w_{\mathrm{cfg}}$ is guidance scale, $\mathbf{c}$ is conditioning, and $\mathbf{v}_{\mathrm{teach}}$ is the teacher velocity field.
- **3. Shortcut Models (`2410.12557`)**: One step of $2\delta$ equals the average velocity of two half-steps of $\delta$:
  $$
  \mathbf{s}_\theta(\mathbf{z}_\tau, \tau, 2\delta) = \frac{1}{2}\Bigl[\mathbf{s}_\theta(\mathbf{z}_\tau, \tau, \delta) + \mathbf{s}_\theta\!\bigl(\mathbf{z}_\tau + \delta\,\mathbf{s}_\theta(\mathbf{z}_\tau, \tau, \delta),\; \tau + \delta,\; \delta\bigr)\Bigr] \tag{14-16}
  $$
  where $\mathbf{s}_\theta$ predicts step-conditioned average velocity over step size $\delta$.
- **4. MeanFlow Interval Identity (`2505.13447`) & JVP-Free `IntMeanFlow` (`2510.07979`)**: Differentiating $(\tau_{\mathrm{dst}} - \tau_{\mathrm{src}})\mathbf{u} = \int_{\tau_{\mathrm{src}}}^{\tau_{\mathrm{dst}}}\mathbf{v}\,\mathrm{d}s$ with respect to $\tau_{\mathrm{src}}$ yields:
  $$
  \mathbf{u}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) = \mathbf{v}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}) + (\tau_{\mathrm{dst}} - \tau_{\mathrm{src}})\!\left(\frac{\partial \mathbf{u}}{\partial \mathbf{z}}\mathbf{v} + \frac{\partial \mathbf{u}}{\partial \tau_{\mathrm{src}}}\right) \tag{14-17}
  $$
  where $\mathbf{u}$ is mean velocity across $[\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}]$ and $\mathbf{v}$ is instantaneous velocity.
- **5. Lagrangian Self-Distillation (LSD `2505.18825`)**: Fits end-to-end flow map $\mathbf{X}_{\tau_{\mathrm{src}},\tau_{\mathrm{dst}}}$ without a separate teacher, powering `CALM / Pocket-TTS` (`2509.06926`):
  $$
  \frac{\partial}{\partial \tau_{\mathrm{dst}}}\mathbf{X}_{\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}}(\mathbf{z}_{\tau_{\mathrm{src}}}) = \mathbf{v}\!\left(\mathbf{X}_{\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}}(\mathbf{z}_{\tau_{\mathrm{src}}}),\, \tau_{\mathrm{dst}}\right) \tag{14-18}
  $$
  where $\mathbf{X}_{\tau_{\mathrm{src}},\tau_{\mathrm{dst}}}$ transports a state directly from $\tau_{\mathrm{src}}$ to $\tau_{\mathrm{dst}}$.

</details>

<a name="sec-14-4-2"></a>

### 14.4.2 Long-Audio Dynamic Pruning & `SPAR-K` Periodic Refresh

Long-audio acceleration operates along three orthogonal axes: **time** (dropping redundant frames via `Triage` and `AudioTETRIS`), **depth** (periodic early exit via `SPAR-K`), and **cache** (layer-aware KV budgets via `AudioKV`).

<details data-pdf-mode="open-compact">
<summary>Advanced Expansion: Time-Axis Pre-Pruning Triage (Eq. 14-19) & Consonant-Burst AudioTETRIS (Eq. 14-20)</summary>

- **`Triage` Closed-Form Ridge Pre-Pruning (`arXiv:2609.38878`)**: Regresses LLM attention importance $\mathbf{a}$ from audio encoder features $\mathbf{H}$ before prefill. Keeping fraction $\rho_{\mathrm{keep}}$ of frames removes $1 - \rho_{\mathrm{keep}}^2$ of quadratic attention FLOPs (keeping `35.5%` saves **`87.4%`** attention compute and stretches Qwen2.5-Omni-3B from `22 min` to `62 min`, `E14-14`):
  $$
  \mathbf{w}^* = \bigl(\mathbf{H}^\top \mathbf{H} + \lambda \mathbf{I}\bigr)^{-1}\mathbf{H}^\top \mathbf{a}, \qquad \hat{a}_t = \mathbf{h}_t^\top \mathbf{w}^*, \qquad \Delta \mathrm{FLOP}_{\mathrm{attn}} = 1 - \rho_{\mathrm{keep}}^2 \tag{14-19}
  $$
  where $\lambda$ is ridge regularization and $\hat{a}_t$ scores frame $t$.
- **`AudioTETRIS` Geometric Jump Selection (`arXiv:2610.13600`)**: Steady vowels change slowly while consonant bursts spike local feature jumps $g_t$. Dropping `75%` of frames uniformly recalls only `30%` of consonant bursts, whereas ranking by $g_t$ recalls **`100%`** (`E14-15`):
  $$
  g_t = \bigl\|\mathbf{h}_t - \mathbf{h}_{t-1}\bigr\|_2 + \bigl\|\mathbf{h}_{t+1} - \mathbf{h}_t\bigr\|_2 \tag{14-20}
  $$
  where $\mathbf{h}_t$ is the encoder frame vector at step $t$.

</details>

In autoregressive audio generation, naive shallow early exiting feeds truncated features back into the KV cache, causing acoustic drift to snowball. **`SPAR-K`** (`arXiv:2603.09215`) breaks that feedback loop with a **periodic full-depth refresh**. Every $P$-th frame executes all layers and resets drift via $e_t = \kappa_{\mathrm{ref}} e_{t-1}$. The remaining $P - 1$ frames exit early at shallow layer $L_{\mathrm{exit}}$ and accumulate drift as $e_t = \lambda_{\mathrm{kv}} e_{t-1} + \delta_{\mathrm{sh}}$. Solving the cycle gives the exact steady-state peak drift (`E14-16`):

$$
e_{\mathrm{peak}}^* = \frac{\delta_{\mathrm{sh}}\bigl(1 - \lambda_{\mathrm{kv}}^{P-1}\bigr)}{(1 - \lambda_{\mathrm{kv}})\bigl(1 - \kappa_{\mathrm{ref}}\lambda_{\mathrm{kv}}^{P-1}\bigr)} \tag{14-21}
$$

where $P$ is the refresh period, $\lambda_{\mathrm{kv}} \in (0,1)$ is per-step drift retention, $\delta_{\mathrm{sh}}$ is shallow error injection, and $\kappa_{\mathrm{ref}}$ is the full-depth reset factor. Without refreshes ($P \to \infty$), drift climbs to $\delta_{\mathrm{sh}} / (1 - \lambda_{\mathrm{kv}}) = 1.0$. Refreshing every $P = 4$ frames ($\lambda_{\mathrm{kv}} = 0.94, \delta_{\mathrm{sh}} = 0.06, \kappa_{\mathrm{ref}} = 0.08$) resets drift from `0.18` back to `0.014` every fourth step, cutting peak error by **`5.5×`** while saving **`37.5%`** of layer compute.

Pairing depth pruning with **`AudioKV`** (`arXiv:2604.06694`, which retains narrow local windows in shallow acoustic layers and longer context in deep semantic layers) keeps `25%` KV in the first 12 layers and `60%` in the last 20 layers of a 32-layer model, cutting total KV memory by **`53.1%`** (`2,048 → 960 MiB`):

$$
\frac{M_{\mathrm{AudioKV}}}{M_{\mathrm{full}}} = \frac{L_{\mathrm{sh}}\rho_{\mathrm{sh}} + (L_{\mathrm{lyr}} - L_{\mathrm{sh}})\rho_{\mathrm{dp}}}{L_{\mathrm{lyr}}} \tag{14-21b}
$$

where $L_{\mathrm{sh}}$ and $L_{\mathrm{lyr}}$ are shallow and total layer counts, and $\rho_{\mathrm{sh}}, \rho_{\mathrm{dp}}$ are their KV retention fractions.

![Figure 63: Time-axis dynamic token pruning (AudioTETRIS / Triage) vs. depth-axis periodic refresh (SPAR-K)](../figures_en/fig63_ch12_dynamic_token_pruning.png)

**Reading Figure 63**: Dropping 75% of frames in panel `(a)` costs uniform subsampling `-28.3 pp`, whereas `Triage` and `AudioTETRIS` preserve key acoustic bursts. In panel `(b)`, naive early exit climbs toward `1.0`, while `SPAR-K`'s sawtooth refresh locks drift below `0.18`. Because `Triage` prunes query-agnostically, switch to `AudioScorer` or `A-PACK` when users ask follow-ups about faint background sounds.

---

<a name="sec-14-5"></a>

## 14.5 Edge Deployment: Three-Thread Pipelining, Sliding-Window RoPE Shift & Silicon Pitfalls

Fitting real-time omni dialogue into 4–16 GiB RAM and a few watts on phones or laptops raises two final engineering hurdles: infinite-turn calls must never OOM, and audio operators must not silently fall back from NPUs to CPU.

<a name="sec-14-5-1"></a>

### 14.5.1 `llama.cpp-omni` Three-Thread Pipeline & Dual-Watermark RoPE Shift

**`llama.cpp-omni`** splits a 9B omni stack into five separate GGUF modules (vision, audio, LLM backbone, TTS acoustic LM, bridge) plus a standalone vocoder—implementing §14.3's heterogeneous precision by construction. At runtime, `llm_thread`, `tts_thread`, and `t2w_thread` run as an asynchronous three-stage assembly line coordinated by a barge-in `break_event`. While the first chunk traverses all three stages serially ($T_{\mathrm{serial}} = 240 + 140 + 110 = 490\ \mathrm{ms}$), steady-state output paces at the single slowest stage $T_{\mathrm{pipe}} = 240\ \mathrm{ms}$, doubling throughput (`2.04×`, `E14-18`):

$$
T_{\mathrm{serial}} = T_{\mathrm{LLM}} + T_{\mathrm{TTS}} + T_{\mathrm{T2W}}, \qquad T_{\mathrm{pipe}} = \max\!\bigl(T_{\mathrm{LLM}},\, T_{\mathrm{TTS}},\, T_{\mathrm{T2W}}\bigr), \qquad G_{\mathrm{pipe}} = \frac{T_{\mathrm{serial}}}{T_{\mathrm{pipe}}} \tag{14-22}
$$

where $T_{\mathrm{LLM}}, T_{\mathrm{TTS}}, T_{\mathrm{T2W}}$ are per-chunk stage latencies and $G_{\mathrm{pipe}}$ is steady-state pipeline speedup.

To cap memory over hour-long calls without copying tensors on every token, edge runtimes use **dual-watermark hysteresis eviction** (like a thermostat turning on at `26°C` and off at `24°C`). The first $N_{\mathrm{keep}}$ system and voice-anchor tokens stay pinned forever. Whenever context crosses `4,000` tokens, the engine evicts one whole multimodal block (e.g. $N_{\mathrm{disc}} = 600$) back below `3,500`.

Evicting keys introduces a lethal trap: **forgetting to shift surviving keys' RoPE angles**. Imagine 8 slots `[0..7]` with anchors `[0, 1]`. Evicting `[2, 3, 4]` ($N_{\mathrm{disc}} = 3$) pulls the next query from position `8` to `5`. If surviving key `6` moves in memory without rotating its phase, its relative offset flips from `+2` to `-1` (turning past into future) and collapses attention. Multiplying every surviving key by inverse rotation $\mathbf{R}(-N_{\mathrm{disc}})$ restores exact relative dot products by rotation-group orthogonality ([Chapter 0 §0.2.5](00_math-foundations.md#sec-0-2-5); omitting the shift causes `2.65` dot-product distortion in `E14-17`, whereas shifting recovers exact parity):

$$
\begin{aligned}
\bigl\langle \mathbf{R}(m - N_{\mathrm{disc}})\mathbf{q},\; \mathbf{R}(n - N_{\mathrm{disc}})\mathbf{k} \bigr\rangle
&= \mathbf{q}^\top \mathbf{R}(m - N_{\mathrm{disc}})^\top \mathbf{R}(n - N_{\mathrm{disc}})\,\mathbf{k} \\
&= \mathbf{q}^\top \mathbf{R}\bigl((n - N_{\mathrm{disc}}) - (m - N_{\mathrm{disc}})\bigr)\mathbf{k} \\
&= \mathbf{q}^\top \mathbf{R}(n - m)\,\mathbf{k} = \bigl\langle \mathbf{R}(m)\mathbf{q},\; \mathbf{R}(n)\mathbf{k} \bigr\rangle
\end{aligned} \tag{14-23}
$$

where $m$ and $n$ are original query and key positions, $\mathbf{q}, \mathbf{k}$ are unrotated projections, and $\mathbf{R}(\cdot)$ is the orthogonal RoPE block-diagonal matrix.

![Figure 127: llama.cpp-omni three-thread asynchronous pipeline Gantt chart and 4000/3500 dual-watermark sliding KV with RoPE coordinate shifting](../figures_en/fig127_concept_llamacpp_omni_sliding_kv.png)

**Reading Figure 127**: Panel `(a)` shows three concurrent threads pacing steady output to `240 ms`. Panel `(b)` pairs pinned anchors, `4000/3500` hysteresis eviction, and backward RoPE shifts to support unbounded calls. Note on eviction granularity: Figure 127(b) shows an idealized token-level shift of `-500` (`4000 → 3500`, `llama_memory_seq_add(..., -500)`), whereas live multimodal runs and `E14-17` evict on whole `100-token` audio-visual unit boundaries (6 units, $N_{\mathrm{disc}}=600$) so no multimodal frame is cut in half. For M-RoPE or TMRoPE, shift the time axis synchronously, and persist evicted facts to external memory if long-term recall matters.

<a name="sec-14-5-2"></a>

### 14.5.2 Three Edge Deployment Tracks & Ultra-Compact Anchors

Edge deployments split cleanly into three RAM tiers (full runtime versions, size snapshots, and commercial checks live in [`ecosystem.html#tab-ops`](../site_en/ecosystem.html#tab-ops) and [`HB-04 §3`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-3)):

- **Cross-platform offline & browser runtimes**: `whisper.cpp` (cross-vendor Vulkan iGPU acceleration), `sherpa-onnx` (Apache-2.0 offline ASR/TTS/VAD), `ExecuTorch` (direct XNNPACK/CoreML/QNN/Vulkan), and WebGPU-backed `LiteRT-LM.js` for zero-server private browser inference.
- **Mobile PLE-offloaded multimodal models**: **Gemma 3n** (`E2B/E4B`) streams huge vocabulary embedding tables from storage to hold active RAM within `1.5–3.0 GiB`. **Gemma 4** (`arXiv:2607.02770`) ships fully under **Apache-2.0**, though only `E2B`, `E4B`, and `12B Unified` include native audio.
- **10–500 MiB ultra-compact speech anchors**: `KittenTTS 2` (1.6-bit ternary package `~469 MiB` / `492 MB`), `Gradium Phonon` (15 languages down to `11.5 MB` / `~11 MiB`), `Kokoro-82M` (Apache-2.0 WebGPU), `Kyutai Pocket-TTS` (`100M`, `6×` real-time on dual-core M4), `Moonshine Tiny` (`27M`), and `SenseVoice-Small` (`234M`). Always audit commercial eligibility under Chapter 15 §15.5 before shipping revenue-capped or NC models such as `Higgs Audio`, `KittenTTS 2`, or `LFM2-Audio`.

**1-2-1 Compact Reference Card · Six Core Quantization, Distillation & Edge Stacks** (cloud quantization and distillation recipes sit in [`HB-04 §5 · ARCH-45`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-5); the 15k-line C++ `llama.cpp-omni` dissection lives in [`HB-04 §3 · ARCH-41`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-3)):

| Technology Stack | One-Line Core Mechanism | Key Engineering Boundaries & Anchors | Primary Recipe Link |
|---|---|---|---|
| **`QuaRot`** | Applies online Hadamard orthogonal rotations to flatten activation outliers | Stabilizes 4-bit LLM backbones; still requires emotion and sibilant probes | [`HB-04 §5`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-5) (`ARCH-45`) |
| **`SPAR-K`** | Forces a full-depth pass every $P$ frames to reset shallow early-exit drift | $P=4$ cuts peak drift `5.5×` and saves `37.5%` layer compute; stacks with `AudioKV` | [`HB-04 §5`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-5) (`ARCH-45`) |
| **`IntMeanFlow`** | Replaces JVP backprop with interval-averaged velocity for flow distillation | Hits `RTF = 0.08` (`12.5×` real-time) at `2–4 NFE`; 1-step can dull sibilants | [`HB-04 §5`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-5) (`ARCH-45`) |
| **`ExecuTorch`** | Exports PyTorch directly to XNNPACK, CoreML, QNN, and Vulkan backends | Fits `<= 3 GiB` phones and `T-Mimi` mixed precision; verify static shapes | [`HB-04 §3`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-3) (`ARCH-41`) |
| **`mlx-audio`** | Native zero-copy unified-memory audio-video runtime for Apple Silicon | Runs quantized 9B stacks without host-device copies; watch ANE FP16/INT8 bias | [`HB-04 §3`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-3) (`ARCH-41`) |
| **`LiteRT` / `LiteRT-LM.js`** | Lightweight Android NPU and browser WebGPU multimodal runtime | Keeps Gemma 3n/4 PLE within `1.5–3.0 GiB`; browsers enforce `1–2 GiB` quotas | [`HB-04 §3`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-3) (`ARCH-41`) |

<a name="sec-14-5-3"></a>

### 14.5.3 First Pitfall Across Five Edge Silicon Platforms

| Edge Silicon Platform | Primary Runtime Stack | Core Strength | First Pitfall to Watch |
|---|---|---|---|
| **Apple Silicon** (M / A series) | `llama.cpp-omni`, `mlx-audio`, CoreML | Zero-copy unified memory; ultra-low-power ANE | **ANE favors FP16/INT8**: INT4 often silently falls back to Metal GPU |
| **Qualcomm Hexagon NPU** | `QHexRT`, `VoiceAI-HexKL`, QNN / ExecuTorch | Full-stack NPU residency with zero CPU round-trips | Legacy QNN lacks native STFT/Mel ops; verify static shape alignment |
| **MediaTek Dimensity APU** | `MediaTek NeuroPilot`, LiteRT, ExecuTorch | High-efficiency INT8 / `W4A16` flagship scheduling | Spectral preprocessing falls back to CPU; profile per-op placement & thermals |
| **NVIDIA Jetson Orin / Thor** | `NVIDIA TensorRT-Edge-LLM`, TRT-LLM | Cloud-identical CUDA ecosystem; GPU-native STFT | Orin Nano `8 GiB` caps around `<= 4B`; 9B omni needs `32/64 GiB` |
| **Cross-Vendor PC / Browser / CPU** | `whisper.cpp`, `sherpa-onnx`, `LiteRT-LM.js` | CUDA-free portability & local browser privacy | Browser quotas (`1–2 GiB`) require IndexedDB caching + `AudioWorklet` |

![Figure 64: Edge and on-device multimodal RAM footprint vs. latency and llama.cpp-omni 4000/3500 sliding-window KV sawtooth](../figures_en/fig64_ch12_edge_llamacpp_ram_latency.png)

**Reading Figure 64**: Panel `(a)` places `T-Mimi` (`65.5 MiB / 4.4 ms`), `Pocket-TTS` (`0.25 GiB / 200 ms`), and `Gemma 3n/4` (`2.2–3.1 GiB`) cleanly inside the `4 GiB` mobile line. Near the `16 GiB` laptop tier sits 9B full-duplex `llama.cpp-omni` (`MiniCPM-o 4.5`: `~6.5 GiB` 4-bit weights, `9.8–10.6 GiB` / `10–12 GiB` active dual-brain KV, fitting `16 GiB` edge devices). Panel `(b)` contrasts un-evicted OOM runaway against the `4000 → 3500` sawtooth loop. End-to-end cloud-to-edge recipes also appear in [`HB-07` Workshop 4](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md#ws-04).

<a id="omni-mini-9a"></a>

> **Omni-Mini Zero-GPU Checkpoint 9a / 9 (Hop-Normalized RTF & 3-Subsystem Quantization Budget)**
>
> Continuing from [Checkpoint 8b](13_audio-reinforcement-learning.md#omni-mini-8b), lock in hop-normalized RTF and heterogeneous quantization SNR in pure NumPy (package `ch13`) alongside `toy 10`:
>
> - **Verify reference**: `.venv/bin/python -m codes.chapters.ch13.chapter13_experiments --exercise E14-04` and `--exercise E14-07`.
> - **Implement student stubs**: Complete `todo_e13_04_hop_normalized_rtf` and `todo_e13_07_hetero_quant_sqnr` in `codes/chapters/ch13/student/stubs.py`, then run `--mode student --check-student`.
> - **Next checkpoint**: Proceed to the finale at [Chapter 15 · Checkpoint 9b](15_evaluation-benchmarks-selection.md#omni-mini-9b) for evaluation guardrails and four-layer license sign-off.

---

<a name="sec-14-6"></a>

## 14.6 Deployment Decision Card, Audition Ledger & Workbook

<a name="sec-14-6-1"></a>

### 14.6.1 One-Page Cloud & Edge Deployment Decision Card

| Target Scenario | Primary Engine / Stack | 3-Subsystem Precision | Primary Stability Lever | First Pre-Launch Check |
|---|---|---|---|---|
| **Cloud High-Concurrency Omni** | `vLLM-Omni` / `SGLang-Omni` | Thinker `FP8` + Encoder `FP8/BF16` + Vocoder `FP16` | 3-pool disaggregation + SHM/NCCL + 3:1 hybrid attention | Cap at $\min(\text{BW}, \text{VRAM})$; block 44 B WAV header `TTFB` |
| **Cloud 1B–7B Strict-SLO GPU** | `VoxServe` | Backbone `FP8/INT8` + Vocoder `FP16` | `100/32 SM` split + `132-SM` urgent lane | Remove sync host bubbles; monitor p99 `ICL` & zero-stall `Goodput` |
| **Laptop / Desktop 9B Duplex** | `llama.cpp-omni` (5 GGUFs) | Thinker `Q4_K_M` + Talker/Encoder/Vocoder `FP16` | 3-thread async pipeline + `4000/3500` KV + RoPE shift | Verify `-N_disc` shift; check ANE INT4 fallback |
| **Phone / Automotive `<= 3 GiB`** | `ExecuTorch` / `LiteRT-LM` / `TRT-Edge-LLM` | Backbone `INT4/PLE` + Encoder `W4A8/INT8` + `T-Mimi` tail `FP32` | `2–4 NFE` MeanFlow/LSD + CPU spectral frontend | Thermal throttle soak + emotion probe + `broadcast_sibilant_en.wav` |

<a name="sec-14-6-2"></a>

### 14.6.2 Audition Audio Inventory (Shared-Gain Verified)

Eight `16 kHz / 2.56 s` comparison WAVs are deterministically rendered from real voice masters by [`generate_ch13_audio.py`](../codes/chapters/ch13/examples/generate_ch13_audio.py) under strict per-group shared export gain (see [`MANIFEST.json`](../codes/chapters/ch13/audio/MANIFEST.json)), paired with the Audio Pack v2 English sibilant probe. Lower volume before listening:

| Section & Group | Audition Audio Links | Quantitative Reading & Listening Focus |
|---|---|---|
| **Audio Pack v2 · §14.3.3** | [`broadcast_sibilant_en.wav`](../assets/audio/v2/scenes/broadcast_sibilant_en.wav) | `4.67 s` dense English `/s/-/sh/` probe (`22.7%` energy in `4–8 kHz`) for `toy 10 --in` |
| **Group A · Vocoder (gain `1.1357`)** | [FP32 Ref](../codes/chapters/ch13/audio/ch13_ref_fp32_speech.wav) / [Inner INT8 + Tail FP32](../codes/chapters/ch13/audio/ch13_vocoder_mixed_int8_fp32tail.wav) / [Full INT4 Buzz](../codes/chapters/ch13/audio/ch13_vocoder_full_int4_buzz.wav) | SI-SDR `34.7 → 7.4 dB`; full INT4 injects persistent metallic buzz on vowels |
| **Group B · Encoder (gain `1.0008`)** | [`W4A8` Safe](../codes/chapters/ch13/audio/ch13_encoder_w4a8_fricative_clean.wav) / [`W4A4` Collapse](../codes/chapters/ch13/audio/ch13_encoder_w4a4_fricative_degraded.wav) | 8 dB noisy SI-SDR `23.2 → 7.1 dB`; `W4A4` smears crisp sibilants into static |
| **Group C · ODE Distill (gain `1.1806`)** | [16-Step Ref](../codes/chapters/ch13/audio/ch13_ode_16step_reference.wav) / [2-Step Euler Collapse](../codes/chapters/ch13/audio/ch13_ode_2step_naive_euler_collapse.wav) / [2-Step MeanFlow](../codes/chapters/ch13/audio/ch13_ode_2step_meanflow_clean.wav) | SI-SDR `-19.7 → +18.9 dB`; crisp synthesis at `8×` fewer steps |

### Hands-On Micro-Toys & Standalone Workbook (E14-01–E14-18, 18 Exercises, including CAP-14)

> To keep the core chapter focused on intuition and principles without spoiling solutions inline, all **18 zero-GPU exercises (`E14-01–E14-18`)** and the standalone system design capstone **`CAP-14`** live in Volume III.
>
- **10-Second Audible Failure Micro-Toy (`toy 10`)**: Run `.venv/bin/python scripts/omni_lab.py toy 10 --in assets/audio/v2/scenes/broadcast_sibilant_en.wav` to hear vocoder INT4 metallic buzz vs. mixed-precision sibilant clarity (supports `--student`).
- **End-to-End Offline Gate (Workshop 4)**: Run `.venv/bin/python workshops/04_streaming_edge_and_safety/src/run_edge_gate.py --mode cpu-offline` to verify hop-normalized RTF, `24 GiB` FP8 budgets, and Chapter 16 safety gates in one pass.
- **Open full workbook & solutions**: [Chapter 14: Streaming Serving, Distillation, Quantization & Edge Workbook (18 exercises, including CAP-14)](../exercises_en/ex14_streaming-serving-edge.md) · [CAP-14 System Design Capstone](../exercises_en/ex14_streaming-serving-edge.md#cap-14)
- **Verify student implementation**: `.venv/bin/python scripts/omni_lab.py check E14-01` or `check ch14`

> **Chapter 14 Three-Sentence Handoff**
>
> 1. Taking the aligned models of Chapters 12–13 into production, this chapter walked a complete omni stack from `0.3%` single-stream H100 utilization down to mobile edge silicon.
> 2. Hold fast to three shipping laws: size concurrency by $\min(\text{BW}, \text{VRAM})$, physically isolate compute-bound and bandwidth-bound stages to tame p99, and never quantize the tiny `1%–6%` vocoder down to full INT4.
> 3. Your engine now runs fast within tight RAM—next, how do you prove its benchmark scores are not inflated by normalizer bugs, codec coloration, or non-commercial data? Turn to [Chapter 15](15_evaluation-benchmarks-selection.md) for five real evaluation post-mortems.

## Further Reading & Primary References

1. Williams, S., Waterman, A., & Patterson, D. (2009). *Roofline: An Insightful Visual Performance Model for Multicore Architectures*. CACM, 52(4).
2. Kwon, W. et al. (2023). *PagedAttention (vLLM)* (`arXiv:2309.06180`); Zheng, L. et al. (2024). *RadixAttention (SGLang)* (`arXiv:2312.07104`).
3. Kamahori, K. et al. (2026). *VoxServe: Streaming-Centric Serving System for Speech Language Models* (`arXiv:2602.00269`).
4. Qwen Team (2025–2026). *Qwen2.5-Omni* (`arXiv:2503.20215`), *Qwen3-Omni* (`arXiv:2509.17765`), & *Qwen3-TTS* (`arXiv:2601.15621`).
5. Lee, S.-g. et al. (2023). *BigVGAN* (`arXiv:2206.04658`); Wu, H. et al. (Meta, 2026). *T-Mimi* (`arXiv:2601.20094`).
6. Ding, S. et al. (2022). *4-Bit Conformer QAT* (`arXiv:2203.15952`); Söhler, A. et al. (2025). *Quantizing Whisper-small* (`arXiv:2511.08093`); Geng, M. et al. (2026). *Qwen2-Audio Quantization Case Study* (`arXiv:2609.26823`).
7. Ashkboos, S. et al. (2024). *QuaRot* (`arXiv:2404.00456`); Liu, Z. et al. (2024/2025). *KIVI* (`arXiv:2402.02750`) & *SpinQuant* (`arXiv:2405.16406`).
8. Frans, K. et al. (2024). *Shortcut Models* (`arXiv:2410.12557`); Geng, Z. et al. (2025). *MeanFlow* (`arXiv:2505.13447`); Wang, W. et al. (2025). *IntMeanFlow* (`arXiv:2510.07979`); Boffi, N. M. et al. (2025). *LSD* (`arXiv:2505.18825`); Rouard, S. et al. (2025). *CALM & Pocket-TTS* (`arXiv:2509.06926`).
9. Park, K. et al. (2026). *Triage* (`arXiv:2609.38878`); Sajid, S. et al. (2026). *AudioTETRIS* (`arXiv:2610.13600`); Huang, H.-Y. et al. (2026). *SPAR-K* (`arXiv:2603.09215`); Wang, Y. et al. (2026). *AudioKV* (`arXiv:2604.06694`).
10. Yanuka, M. et al. (2025). *PCG Speculative Decoding in Speech* (`arXiv:2511.13732`); Bian, Y. et al. (2026). *Speculative Listening* (`arXiv:2611.06982`); Zhang, S. et al. (2026). *EAGLE-ASR* (`arXiv:2610.13506`).
11. Google DeepMind (2025–2026). *Gemma 3n* & *Gemma 4 Technical Report* (`arXiv:2607.02770`); OpenBMB (2026). *MiniCPM-o 4.5 & llama.cpp-omni*.
