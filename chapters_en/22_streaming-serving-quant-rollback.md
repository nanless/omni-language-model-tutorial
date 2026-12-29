# Chapter 22 · Omni-Modal Streaming Serving, Heterogeneous Quantization Gates, and Millisecond Rollback

🌐 [简体中文](../chapters/22_streaming-serving-quant-rollback.md) ｜ **English**

> **Vol.3 Serving-Engine Role and Reading Roadmap**: Variance attribution in the previous chapter exposed a decisive systems fact: `83.0%` of real-time voice tail-latency jitter originates inside audio encoding, endpoint finalization, and Thinker first-token inference. This chapter lifts the hood on GPU and edge serving engines. We start with the Step 0 Roofline memory wall, hardware microarchitecture quantization routing, and the dual-closed `Case-06 200 ms` budget (§22.1), then dissect `E → P → D` three-stage physical disaggregation across three flagship serving engines (§22.2). Next, we verify core engine kernels `G30 / G31 / G32` and `< 15 ms` five-step atomic barge-in rollback (§22.3). We finish with three-subsystem heterogeneous quantization laws and four mandatory audio probe gates (§22.4), followed by six edge deployment toolchains and sliding-window RoPE shifts (§22.5).
>
> - **Dual-Track Routing (`Skip-to-Delta`)**: Systems engineers already well-versed in text vLLM, SGLang, and PagedAttention can skim §22.1.1 and the online Softmax refresher in §22.3.1, jumping straight to `E → P → D` disaggregation (§22.2), deterministic `int16` audio content-hash prefix caching and 24-layer DeltaNet ring-snapshot rollback (§22.3.2), and the four audio quantization probe gates (§22.4.2). Readers from a modeling background should read sequentially to understand why `sm_80 / sm_89 / sm_120` require strict microarchitecture-specific precision routing and why vocoders break under blanket INT4.
> - **Prerequisite Self-Check (3 Questions)**: (1) Why can the recurrent linear state in a 32-layer `3:1` hybrid trunk (24L Gated DeltaNet + 8L full GQA) not simply be sliced backward like a KV cache ([Vol.2 Chapter 12 §12.5](12_omni-backbone-tmrope-deltanet.md))? (2) How does the client playback cursor `played_ms` propagate into the serving engine ([Vol.3 Chapter 21 §21.3](21_voice-agents-frameworks-edge-cases.md))? (3) Why must a 44-byte WAV header arrival timestamp never be reported as first-audio latency `TTFA`?
> - **Time Budget**: Roofline, three-stage disaggregation, and four probes **25 min** | Full kernel derivations and VRAM accounting **75 min** | Running `G30`–`G32`, `toy10`, `toy18`, Lab 6, and Sim 19 **35 min**.
> - **Kernels and Interactive Workbenches**: Three pure-NumPy engine kernels—[`g30_flash_online_softmax.py`](../codes/kernels/g30_flash_online_softmax.py), [`g31_paged_prefix_async_prefill.py`](../codes/kernels/g31_paged_prefix_async_prefill.py), and [`g32_speculative_exact_sample.py`](../codes/kernels/g32_speculative_exact_sample.py)—paired with micro-toys `toy10` and `toy18`, [Lab 6: Heterogeneous Quantization, VRAM, and Spatial Sound Field](../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en), and [Sim 19: Serving Latency Budget and Outlier Quantization Sandbox](../assets/readme/lab/sim19_serving_rl_step_sandbox.html?lang=en).

On a single `80 GiB` GPU serving node, 31 full-duplex `80 ms` voice calls are gliding smoothly, every audio block arriving on beat with flat telemetry lines. Suddenly, caller 32 submits a `120 s` voice memo over the same speech endpoint. No `CUDA OOM` or timeout fires in the logs—yet over the next half-second, all 31 live calls stutter simultaneously as end-to-end `P99` spikes by `185 ms`! Across the hall, another team compresses a 9B omni-modal stack for consumer GPUs and phones by applying blanket 4-bit text-LLM quantization. Word error rate barely budges, yet putting on headphones exposes a harsh metallic buzz riding every vowel and turns voiceless sibilants into muddy hiss.

Those two field incidents capture the exact divide between omni-modal serving and text-LLM serving: **an omni-modal engine executes a multi-rate, stateful, hard-deadline heterogeneous graph whose three subsystems span three orders of magnitude in numerical sensitivity**. Recall from Chapter 21 that `llm_ttft (47.1%) + asr_finalize (19.2%) + vad_eot (16.7%) = 83.0%` of tail-latency variance lives inside the inference stack. Taking a single `1×A800-80GB (sm_80)` as our native single-GPU baseline while preserving multi-GPU scale-out, this chapter walks five tiers—Roofline walls and precision routing, `E → P → D` disaggregation, `G30 / G31 / G32` kernels with five-step rollback, heterogeneous quantization with four mandatory probes, and six edge toolchains—to drive 32-stream `P99` latency from `996 ms` down to `245 ms` and lock engine-side barge-in rollback under **`< 15 ms`**.

> **Minimal Operational Metrics Box (Full Definitions and Four Audio Evaluation Rules in the Vol.5 Evaluation Chapter)**
>
> - **Never Conflate Single-Stream Latency with Multi-Stream SLA**: The `234 ms` first-packet audio latency in the `Qwen3-Omni` technical report (`arXiv:2509.17765`, Table 2: Thinker `72 ms` + Talker `88 ms` + Code2Wav `57 ms` + `14 + 3 ms` scheduling) holds strictly for **audio-only, single-concurrency (`C = 1`)** runs. At `C = 4 / 6`, latency rises to `728 / 1,172 ms`, and video adds separate visual encoding and prefill cost.
> - **Binary Memory vs Decimal Bandwidth Units (`N7`)**: Report weights and KV caches in binary `KiB / MiB / GiB`, and HBM bandwidth in decimal `GB/s / TB/s` (`1.00 GiB = 1.074 GB`). Mixing bases inflates calculated concurrency caps by a phantom `7.4%`.
> - **Hop-Normalized `RTF` and Zero-Stall `Goodput`**: Normalize streaming `RTF` strictly by newly arrived hop duration (e.g., `80 ms`), not full window size. Measure `TTFA` at the first playable PCM frame, never at a pre-flushed 44-byte WAV header.

### Core Chapter Notation Quick Reference

| Symbol | Meaning and Engineering Intuition | First Appears |
|---|---|---|
| $P_{\max},\ B_{\mathrm{HBM}},\ I,\ I^*$ | Peak GPU compute, HBM memory bandwidth, arithmetic intensity, and Roofline ridge point | §22.1.1 |
| $W_{\mathrm{bytes}},\ K_{\mathrm{tok}},\ C_{\max}^{\mathrm{BW}},\ C_{\max}^{\mathrm{VRAM}}$ | Active weights per step, KV bytes per token, bandwidth concurrency cap, and VRAM cap | §22.1.2 |
| $\mathrm{ICL}_i,\ \mathrm{Jitter}_{\mathrm{MAD}},\ \mathrm{Goodput}_{\mathrm{SLO}}$ | Inter-chunk arrival gap, jitter mean absolute deviation, and zero-stall SLO goodput | §22.1.2 |
| $\mathrm{BW}_{\mathrm{hid}},\ \mathrm{BW}_{\mathrm{id}},\ R_{\mathrm{cap}}$ | Cross-stage continuous hidden bandwidth, discrete ID bandwidth, and partitioned SM throughput | §22.2.1 |
| $m_{\mathrm{new}},\ \ell_{\mathrm{new}},\ \alpha_{\mathrm{scale}},\ \mathbf{a}$ | FlashAttention online Softmax running max, normalizer, rescale factor, and accumulator | §22.3.1 |
| $\mathbf{S}_t,\ \alpha_t,\ \beta_t,\ K_{\mathrm{snap}},\ t_{\mathrm{snap}}$ | Gated DeltaNet recurrent state, forget gate, write step, ring snapshot count, and restore step | §22.3.2 |
| $\alpha(x),\ \bar{\alpha}_{\mathrm{acc}},\ p_{\mathrm{res}},\ \gamma$ | Speculative decoding acceptance rate, expected total acceptance, residual distribution, and draft length | §22.3.3 |
| $\Delta_{\mathrm{sym}},\ \mathrm{CF}_{\mathrm{dB}},\ \alpha_{\mathrm{snk}},\ e_{\mathrm{peak}}^*$ | Symmetric quantization step, signal crest factor, `Snake` frequency parameter, and `SPAR-K` steady drift | §22.4.1 |

---

<a name="sec-22-1"></a>

## 22.1 Step 0 Roofline Arithmetic Intensity, Microarchitecture Precision Routing, and `Case-06 200 ms` Budgets

The first day a team puts an omni-modal model onto a data-center GPU, two counterintuitive walls collide. On a single live voice stream, expensive Tensor Cores sit nearly idle. Yet raising concurrency quickly slams into VRAM capacity ceilings and latency snowballs long before compute saturates. This section builds the exact physical accounting from Step 0 idle hardware to the dual-closed `Case-06 200 ms` budget.

<a name="sec-22-1-1"></a>

### 22.1.1 Step 0 Reality Check: Compute-Bound Prefill vs Memory-Bound Decode

Picture a data-center GPU as an industrial kitchen. Tensor Cores are master chefs chopping at peak throughput $P_{\max}$, while High-Bandwidth Memory (HBM) is the single hallway delivering weights and activations from cold storage at bandwidth $B_{\mathrm{HBM}}$. How many floating-point operations must each fetched byte trigger to keep the chefs busy? Their ratio defines the hardware Roofline ridge point $I^*$:

$$
P_{\mathrm{att}}(I) = \min\!\left(P_{\max},\; I \cdot B_{\mathrm{HBM}}\right), \qquad I^* = \frac{P_{\max}}{B_{\mathrm{HBM}}} \tag{22-1}
$$

Here, $P_{\max}$ denotes peak hardware throughput (`312 TFLOPS` BF16/FP16 on `1×A800-80GB sm_80`, `989 TFLOPS` on `H100 SXM`), $B_{\mathrm{HBM}}$ is peak memory bandwidth (`2.039 TB/s` on `A800`, `3.35 TB/s` on `H100 SXM`), $I$ is kernel arithmetic intensity (`FLOP/B`), $I^*$ is the ridge point meeting compute and bandwidth ceilings, and $P_{\mathrm{att}}(I)$ represents attainable throughput. Mental benchmarks for two flagship GPUs follow at once: `A800-80GB` (BF16) sits near **`153 FLOP/B`**, and `H100 SXM` (FP16) sits near **`295 FLOP/B`**.

Now compute true arithmetic intensity for a linear projection $\mathbf{Y} = \mathbf{X}\mathbf{W}^\top$ over effective step count $M = B \cdot S_{\mathrm{step}}$ ($B$ concurrent streams times $S_{\mathrm{step}}$ tokens per stream). Multiply-accumulate work equals $2 M d_{\mathrm{in}} d_{\mathrm{out}}$, while memory traffic sums weight reads $b_w d_{\mathrm{in}} d_{\mathrm{out}}$ plus activation I/O $b_a M(d_{\mathrm{in}} + d_{\mathrm{out}})$. Dividing numerator and denominator by $M d_{\mathrm{in}} d_{\mathrm{out}}$ gives:

$$
I(M, d_{\mathrm{in}}, d_{\mathrm{out}}) = \frac{2 M d_{\mathrm{in}} d_{\mathrm{out}}}{b_w d_{\mathrm{in}} d_{\mathrm{out}} + b_a M (d_{\mathrm{in}} + d_{\mathrm{out}})} = \frac{2}{\dfrac{b_w}{M} + b_a\!\left(\dfrac{1}{d_{\mathrm{out}}} + \dfrac{1}{d_{\mathrm{in}}}\right)} \tag{22-2}
$$

Here, $d_{\mathrm{in}}$ and $d_{\mathrm{out}}$ denote input and output hidden dimensions, and $b_w$ and $b_a$ represent weight and activation byte widths (`2 B` for BF16/FP16, `1 B` for FP8, `0.5 B` for W4A16 weights). Plugging in a $4096 \times 4096$ projection contrasts two opposite operating regimes:
- **Single-Stream Autoregressive Decode ($M = 1$, BF16/FP16 $b_w = b_a = 2\ \mathrm{B}$)**: Arithmetic intensity is just **`1.0 FLOP/B`**! That represents **`0.34%`** (roughly `0.3%`) utilization against `H100`'s `295 FLOP/B` ridge and only **`0.65%`** on `1×A800-80GB` (`153 FLOP/B`). Over `99%` of Tensor Cores sit idle waiting on HBM—strictly **memory-bandwidth bound**;
- **Long-Audio Prefill ($M = 1{,}024$ tokens in parallel)**: One weight fetch amortizes across `1,024` frames, lifting arithmetic intensity to **`683 FLOP/B`**—well past both `A800` and `H100` ridges on the **compute-bound** plateau.

<a name="sec-22-1-2"></a>

### 22.1.2 Dual-Wall Concurrency Equation, the `96`-Stream VRAM Wall, and the Latency Snowball Illusion

To lift decode utilization, Step 1 raises concurrency $C$ and trims weight bit-width. Yet at a fixed streaming frame rate $f_r$ (hop $D_{\mathrm{hop}} = 1/f_r$, such as `80 ms` at `12.5 Hz`), streaming active weights $W_{\mathrm{bytes}}$ plus $C$ independent KV caches $C \cdot S \cdot K_{\mathrm{tok}}$ must beat the single-frame deadline:

$$
t_{\mathrm{step}}(C) = \frac{W_{\mathrm{bytes}} + C \cdot S \cdot K_{\mathrm{tok}}}{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}} \le \frac{1}{f_r} \quad\Longrightarrow\quad C_{\max}^{\mathrm{BW}} = \left\lfloor \frac{\dfrac{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}}{f_r} - W_{\mathrm{bytes}}}{S \cdot K_{\mathrm{tok}}} \right\rfloor \tag{22-3}
$$

Here, $\eta_{\mathrm{bw}} \in (0, 1]$ denotes effective HBM bandwidth efficiency (typically `0.75`: `~1,529 GB/s` on `A800`, `~2,512.5 GB/s` on `H100`), $S$ is per-stream context length, $K_{\mathrm{tok}}$ is all-layer KV bytes per token, and $C_{\max}^{\mathrm{BW}}$ is the bandwidth-limited concurrency cap. Real serving capacity is always bounded by the tighter of the two walls: $\min\bigl(C_{\max}^{\mathrm{BW}},\, C_{\max}^{\mathrm{VRAM}}\bigr)$. Below we audit 10-minute audio calls on a single `80 GiB` GPU (`8K` context at `12.5 Hz` half-duplex vs `60K` at `50 Hz` dual-stream):

| Deployment Profile (10-Min Call, Single `80 GiB` GPU) | Active Weights / Frame Budget | KV / Stream | BW Cap $C_{\max}^{\mathrm{BW}}$ | VRAM Cap $C_{\max}^{\mathrm{VRAM}}$ | Binding Bottleneck |
|---|---|---|---:|---:|---|
| **7.6B Dense BF16 · `12.5 Hz` (`A800 sm_80`)** | `14.2 GiB` / `122 GB` | `1.00 GiB` | `100` | **`61`** | Hits **VRAM capacity wall** first |
| **7.6B Dense FP16 · `12.5 Hz` (`H100 sm_90`)** | `14.2 GiB` / `201 GB` | `1.00 GiB` | `173` | **`61`** | Hits **VRAM capacity wall** first |
| **30B-A3B MoE FP8 · `12.5 Hz` (`H100 sm_90`)** | `3.1 GiB` active / `201 GB` | `0.50 GiB` | **`368`** | **`96`** | All experts hold `27.9 GiB`; hits **`96`-stream VRAM wall** |
| **7.6B Dense FP16 · `50 Hz` Dual (`H100 sm_90`)** | `14.2 GiB` / `50.3 GB` | `7.32 GiB` | **`4`** | `8` | Frame budget cut `4×`, KV up `7.3×`; hits **HBM BW wall** |

![Figure 22-1: Omni-modal Prefill vs Decode Roofline arithmetic intensity and dual-wall concurrency limits](../figures_en/fig59_ch12_prefill_decode_roofline.png)

*Figure 22-1 (left) plots single-stream decode deep on the memory-bound slope, 32-stream batching still left of the ridge, and long-audio prefill on the compute roof; (right) shows `12.5 Hz` sparse MoE reaching a `368`-stream bandwidth cap yet stalling at `96` streams on `80 GiB` VRAM, while `50 Hz` dual-stream crashes into bandwidth at `4` streams.*

Even below concurrency caps—when dashboards brag about average `RTF < 1`—live calls still suffer audible dropouts due to two illusions. First is the **44-byte WAV header illusion**: flushing a WAV header at `14 ms` makes HTTP `TTFB` look instant while hiding `204 ms` of dead air before the first playable PCM block arrives at `218 ms`. Second is the **mean `RTF = 0.91` latency snowball**. Define inter-chunk arrival gap $\mathrm{ICL}_i$, jitter mean absolute deviation $\mathrm{Jitter}_{\mathrm{MAD}}$, and strict zero-stall goodput $\mathrm{Goodput}_{\mathrm{SLO}}$:

$$
\mathrm{ICL}_i = t_{\mathrm{arr}, i} - t_{\mathrm{arr}, i-1}, \qquad
\mathrm{Jitter}_{\mathrm{MAD}} = \frac{1}{N - 1}\sum_{i=2}^{N}\bigl|\mathrm{ICL}_i - \overline{\mathrm{ICL}}\bigr|, \qquad
\mathrm{Goodput}_{\mathrm{SLO}} = \frac{\#\{\mathrm{TTFA} \le T_{\mathrm{SLO}} \;\land\; \mathrm{stalls} = 0\}}{T_{\mathrm{window}}} \tag{22-4}
$$

Here, $t_{\mathrm{arr},i}$ denotes arrival time of playable PCM chunk $i$, $\overline{\mathrm{ICL}}$ is mean arrival gap, $N$ is chunk count, $T_{\mathrm{SLO}}$ is the first-audio SLA ceiling, and $T_{\mathrm{window}}$ represents the measurement window. Consider eight `0`-indexed `80 ms` chunks taking `[62, 68, 66, 146, 62, 60, 60, 60] ms` (starting playback immediately upon chunk `0` at `62 ms` with zero extra buffer): mean compute is `73 ms` (`RTF = 0.91 < 1`), yet one `146 ms` spike on chunk 3 stalls chunk 3 by `+40 ms` and drags on-time chunks 4 (`62 ms`) and 5 (`60 ms`) late by `+22 ms` and `+2 ms`. Production fleets must budget steady `RTF <= 0.70` and gate releases on $\mathrm{Goodput}_{\mathrm{SLO}}$ rather than mean throughput.

![Figure 22-2: Streaming chunk latency snowball accumulation and BigVGAN Snake quantization amplification cliff](../figures_en/svg/svg_ch14_chunk_snake_cliff.svg)

*Figure 22-2 (top) traces mild overload (`RTF = 1.05`) accruing `4 ms` of debt per chunk until breaching an `80 ms` jitter buffer at chunk 20; (bottom) previews §22.4's periodic vocoder activation cliff.*

<a name="sec-22-1-3"></a>

### 22.1.3 Microarchitecture Quantization Routing Law and Dual-Closed `Case-06 200 ms` Budget

Across single-GPU `1×A800-80GB` dev hosts, cloud clusters, and edge workstations, **never reuse one quantization wheel across GPU microarchitectures or force unsupported low-precision hardware instructions**. Tensor Core instruction sets dictate one clean precision routing table:

| GPU Architecture and Representative SKU | Compute Capability | Recommended Inference Precision and Quantization | Non-Negotiable Hardware and Driver Red Lines |
|---|---|---|---|
| **Ampere (`A800-80GB / A100`)** | **`sm_80`** | **`BF16`** or **`W4A16 / W8A16 Marlin`** (quantized weights, FP16/BF16 activations) | **Never enable native FP8 Tensor Cores** (no native instruction triggers slow software dequant); **never install `cu130` wheels on CUDA 12.4 hosts** |
| **Ada / Hopper (`RTX 4090 / L4 / H100`)** | **`sm_89 / sm_90`** | Hardware-native **`FP8 (E4M3)`** weights and FP8 KV Cache | Pin sensitive vocoder and encoder Norm layers to FP16/FP32 white-lists against overflow |
| **Blackwell (`RTX Pro 5000 / B200`)** | **`sm_120 / sm_100`** | Hardware-native **`NVFP4`** (micro-scaled 4-bit float) and FP8 | Encoders and vocoders must still clear all four §22.4.2 audio probe gates before compression |

In a `9B` edge single-stream budget, Thinker (`8.0B Q4_K_M`, `4.17 GiB`) accounts for `69.1%` of weights, Talker plus encoder in FP16 hold `1.49 GiB`, and keeping the entire `0.20B` vocoder in FP16 costs just **`0.37 GiB`** (`< 3.8%` of `9.70 GiB` total RAM). Likewise, for high-concurrency cloud serving, `Case-06` closes both the **7-stage serial `200 ms` first-audio budget** and the **single-GPU `80 GiB` @ `B = 32` VRAM ledger** (30B-A3B MoE FP8, `8K` context):

| `Case-06` Serial Stage | Stage Latency | Cumulative | `B = 32` VRAM Ledger (`80 GiB` GPU) | Distortion Boundary and Companion Audio Probe |
|---|---:|---:|---|---|
| **1. Client Capture and Opus Framing** | `20 ms` | `20 ms` | Client PCM ring buffer (`0 GiB` GPU) | `20 ms` hop; Mandarin sibilant master [`broadcast_sibilant_zh.wav`](../assets/audio/v2/scenes/broadcast_sibilant_zh.wav) |
| **2. SFU Relay and Gateway Uplink** | `28 ms` | `48 ms` | Stateless gateway relay | Same-region low-jitter UDP ingress; block TCP retransmits |
| **3. Streaming Audio Encoder** | `28 ms` | `76 ms` | FP16 weights `0.9 GiB` + ring `1.4 GiB` | Keep activations `W4A8 / FP8 / BF16`; never drop to `W4A4` |
| **4. Thinker First-Token Decode** | `38 ms` | `114 ms` | All-expert FP8 `27.9 GiB` + 32-stream KV `16.0 GiB` | `BF16 / W4A16 Marlin` on `sm_80`, `FP8` on `sm_89/90`; enable Chunked Prefill |
| **5. Talker First Acoustic Chunk** | `38 ms` | `152 ms` | FP16 weights `0.9 GiB` + acoustic KV `2.1 GiB` | 2-step contrast: [`ch13_ode_2step_naive_euler_collapse.wav`](../codes/chapters/ch13/audio/ch13_ode_2step_naive_euler_collapse.wav) vs [`ch13_ode_2step_meanflow_clean.wav`](../codes/chapters/ch13/audio/ch13_ode_2step_meanflow_clean.wav) |
| **6. WOLA Vocoder Synthesis** | `12 ms` | `164 ms` | FP16 weights **`0.4 GiB`** + CUDA Graph `5.0 GiB` | FP16 uses `< 0.7%` VRAM: [`ch13_vocoder_full_int4_buzz.wav`](../codes/chapters/ch13/audio/ch13_vocoder_full_int4_buzz.wav) vs [`ch13_vocoder_mixed_int8_fp32tail.wav`](../codes/chapters/ch13/audio/ch13_vocoder_mixed_int8_fp32tail.wav) |
| **7. Downlink, Jitter Buffer, and PLC** | `36 ms` | **`200 ms`** | Comm headroom `4.0 GiB`; total **`58.6 GiB`** | 5% loss contrast: [`ch12_loss5_zerofill.wav`](../codes/chapters/ch12/audio/ch12_loss5_zerofill.wav) vs [`ch12_loss5_linear_plc.wav`](../codes/chapters/ch12/audio/ch12_loss5_linear_plc.wav) |

**Dual-Budget Closure**: Latency sums cleanly to `20 + 28 + 28 + 38 + 38 + 12 + 36 = 200 ms` with zero slack; VRAM sums to `27.9 + 0.9 + 0.9 + 0.4 + 16.0 + 1.4 + 2.1 + 5.0 + 4.0 = 58.6 GiB`, preserving `21.4 GiB` of peak headroom on an `80 GiB` GPU and proving that pinning the vocoder to FP16 (`0.4 GiB`) costs almost nothing. On a single `1×A800-80GB (sm_80)`, switching Thinker to `W4A16 Marlin` (`~15.5 GiB` all experts plus FP16 KV) fits comfortably inside the same `80 GiB` envelope.

---

<a name="sec-22-2"></a>

## 22.2 `E → P → D` Three-Stage Physical Disaggregation and Three Flagship Engines

With Roofline accounting clear, let us resolve the opening outage where caller 32's `120 s` voice memo stalled 31 live calls by `185 ms`. Text serving already popularized **P-D disaggregation (Prefill-Decode separation)**, but omni-modal audio adds a compute-heavy convolutional and chunk-attention **Encode stage (`E`)**. Packing Audio Encoder, long-audio Prefill, and hard-deadline Decode into one GPU queue forces freight trucks, shopping carts, and ambulances onto a single lane.

<a name="sec-22-2-1"></a>

### 22.2.1 Why Omni-Modal Serving Upgrades `P-D` to `E → P → D` Plus an Encoder Ring State Pool

A `120 s` memo produces `1,500` frames at `12.5 Hz` (or `3,000` at `25 Hz`). Without physically disaggregating or spatially isolating **Encode (`E`)** and **Prefill (`P`)** from **Decode (`D`)**, two head-of-line collisions shatter all 31 active `80 ms` calls: first, encoder convolutions and chunk self-attention monopolize SMs; second, dumping `1,500` audio tokens into Thinker Prefill locks the card for `180+ ms`.

Crucially, **stage `E` must never degrade into stateless hard slicing**. Every streaming audio encoder needs a constant-size $O(1)$ **Ring State Pool** in GPU memory holding two buffers per stream: causal convolution histories of exact width $(k_m - 1)\cdot d_{\mathrm{dil},m}$, plus streaming Conformer/AuT local context `(left_chunks, chunk_size, right_lookahead)`. Controlled ablation quantifies the payoff: stateless `200 ms` hard slicing degrades WER from `4.8%` to **`13.6%`**, whereas a `(left=16, chunk=4, right=2)` ring state pool restores **`5.1%`** WER at just **`18.0 MiB`** per stream (**`0.56 GiB`** total for 32 concurrent calls).

Yet splitting `E → P → D` (and downstream `Talker / Code2Wav`) across GPU pools exposes a new inter-pool bandwidth wall. Text microservices exchange `4 B` integer token IDs, whereas omni-modal stages pass high-dimensional continuous hidden states $\mathbf{h}_t \in \mathbb{R}^{d_{\mathrm{think}}}$ carrying prosody and tone. Their bandwidth ratio is:

$$
\mathrm{BW}_{\mathrm{hid}} = B \cdot f_r \cdot d_{\mathrm{think}} \cdot b_h, \qquad
\mathrm{BW}_{\mathrm{id}} = B \cdot f_r \cdot 4, \qquad
\frac{\mathrm{BW}_{\mathrm{hid}}}{\mathrm{BW}_{\mathrm{id}}} = \frac{d_{\mathrm{think}} \cdot b_h}{4} \tag{22-5}
$$

Here, $B$ denotes concurrency, $f_r$ is frame rate, $d_{\mathrm{think}}$ is hidden dimension, $b_h$ is bytes per element, and $\mathrm{BW}_{\mathrm{hid}}$ and $\mathrm{BW}_{\mathrm{id}}$ represent continuous-hidden and 4-byte discrete-ID transfer bandwidths. At $d_{\mathrm{think}} = 4096$ in BF16/FP16 ($b_h = 2\ \mathrm{B}$), traffic inflates **`2,048×`**! Inter-stage data planes must therefore avoid HTTP/JSON serialization and run over **intra-node zero-copy shared memory (SHM), NVLink/NCCL, or inter-node RDMA (Mooncake / NIXL)**.

![Figure 22-3: Omni-modal three-stage disaggregated serving against head-of-line blocking and VoxServe single-GPU H100 132-SM partitioning](../figures_en/fig125_concept_disaggregated_serving.png)

*Figure 22-3 illustrates two physical isolation paths against head-of-line blocking: the top panel shows three-stage pool disaggregation connected over `SHM/NCCL`, while the bottom panel maps single-GPU H100 CUDA Green Contexts splitting 132 SMs into `100/32` lanes under a full-GPU urgent lane.*

<a name="sec-22-2-2"></a>

### 22.2.2 Deep Dive into `vLLM-Omni`, `SGLang`, `vox-serve`, and Five-Lever `996 → 245 ms` Convergence

Three flagship omni-modal serving engines tame `E → P → D` tail latency along complementary axes—**multi-stage worker pools**, **global radix prefix trees**, and **single-GPU SM spatial partitioning**:

![Figure 22-4: Dual cloud serving paradigms — vLLM-Omni / SGLang-Omni three-pool disaggregation vs VoxServe single-GPU 132-SM three-lane partitioning](../figures_en/svg/svg_arch_ch14_serving_vllm_sglang_voxserve.svg)

*Figure 22-4 contrasts cross-GPU three-pool disaggregation (Paradigm A) against single-GPU CUDA Green Contexts spatial partitioning (Paradigm B): multi-node 10B+ fleets decouple pools over SHM/NCCL, while single-card 1B–7B strict-SLO deployments carve hardware SM lanes.*

1. **`vLLM-Omni` (Multi-Stage `OmniStage` Disaggregation)**: Decouples `Stage 0 (Audio/Vision Encoder)`, `Stage 1 (Thinker P/D)`, and `Stage 2 (Talker/Code2Wav)` into independently scaled process pools wired by `OmniConnector` (SHM/NCCL). Pool `E` runs dynamic micro-batching while `P/D` pairs PagedAttention (`arXiv:2309.06180`) with asynchronous Chunked Prefill (`max_num_batched_tokens = 512`), slicing a `120 s` voice memo so the other 31 streams add only `+18 ms` per beat with zero stalls.
2. **`SGLang` / `SGLang-Omni` (`RadixAttention` Prefix Tree + Control/Data Split)**: Indexes shared prefix KV globally in a RadixTree (`arXiv:2312.07104`), naturally reusing pinned system prompts, Top-5 tool schemas, zero-shot voice prompts, and async MCP return prefixes. Paired with `/v1/realtime` control separation and native `session_id` rollback, it achieves `RTF = 0.051` (`19.7×` real time) for single-stream flow matching on `1×H200`.
3. **`vox-serve` (`arXiv:2602.00269`, Single-GPU SM Partitioning + Deadline Preemption)**: Built for 1B–7B speech models fitting on one GPU, it uses CUDA Green Contexts / MPS to carve dedicated LM ($S_{\mathrm{LM}}$ SMs) and vocoder ($S_{\mathrm{cod}}$ SMs) lanes beneath a full-GPU ($S_{\mathrm{tot}}$) urgent preemption lane that fires `break_event` whenever any stream's playout reserve drops below `160 ms`. Because the LM is bandwidth-skewed ($\beta_{\mathrm{LM}} = 0.55$) while the vocoder is compute-heavy ($\beta_{\mathrm{cod}} = 0.82$), coupled throughput follows a bottleneck law:
   $$
   R_{\mathrm{cap}}(S_{\mathrm{LM}}, S_{\mathrm{cod}}) = \eta_{\mathrm{host}}\, \eta_{\mathrm{urg}} \cdot \min\!\left(R_{\mathrm{LM}}^0 \left(\frac{S_{\mathrm{LM}}}{S_{\mathrm{tot}}}\right)^{\beta_{\mathrm{LM}}},\; R_{\mathrm{cod}}^0 \left(\frac{S_{\mathrm{cod}}}{S_{\mathrm{tot}}}\right)^{\beta_{\mathrm{cod}}}\right) \tag{22-6}
   $$
   Here, $S_{\mathrm{LM}}$ and $S_{\mathrm{cod}}$ denote SMs assigned to LM and vocoder (`H100` total $S_{\mathrm{tot}} = 132$), $R_{\mathrm{LM}}^0$ and $R_{\mathrm{cod}}^0$ are full-GPU baseline throughputs, and $\eta_{\mathrm{host}}$ and $\eta_{\mathrm{urg}}$ represent host async dispatch efficiency and urgent-preemption reserve factor.

![Figure 22-5: VoxServe single-GPU 132-SM scissor-intersection optimum (100/32 SM) and 200 ms TTFA tail-latency throughput comparison](../figures_en/fig60_ch12_voxserve_sm_partition.png)

*Figure 22-5 (left) locates the optimal partition peak at `100/32 SM` (`44.5 req/s` at `99% SLO`, up `+47%` over unpartitioned `30.2 req/s`); (right) lifts strict `200 ms TTFA` zero-stall goodput from `10–12 req/s` on generic engines to `44 req/s`.*

Linking `E → P → D` with Chapter 21's orchestrator drives 32-stream end-to-end `P99` down in four steps across **five levers**. Starting from the **`996 ms`** baseline, Levers 1–2 (`Local Agreement-2` stable prefixes plus `max_num_batched_tokens = 512` Chunked Prefill) cut latency to **`640 ms`**. Levers 3–4 add `Session Affinity` sticky routing (lifting prefix hits from `0%` to `94%+`), Top-5 dynamic tool pruning (shrinking cold prefixes from `6,000` to `800 tok`), and pinned `xgrammar` to reach **`410 ms`**. Finally, Lever 5 combines `EagerEOT` overlap, slack-time $T_{\mathrm{slack}} = T_{\mathrm{SLO}} - t_{\mathrm{elapsed}}$ preemption, and `E → P → D` / SM partitioning to converge at **`245 ms`**.

| Flagship Serving Engine | `E → P → D` Disaggregation and Scheduling | Key Strengths and Empirical Anchors | Primary Deployment Fit |
|---|---|---|---|
| **`vLLM-Omni`** | `OmniStage` heterogeneous pools + `OmniConnector` (SHM/NCCL) + Chunked Prefill | `1×A100` `Qwen3-Omni` first audio `1,164 ms` (`RTF 0.21`); `1×H200` `Qwen3-TTS` `64 ms` | Multi-node 10B+ fleets needing independent `E/P/D` elastic scaling |
| **`SGLang` / `SGLang-Omni`** | `RadixAttention` global prefix tree + control/data split + native `session_id` rollback | High reuse of multi-turn prefixes and MCP callbacks; single-stream CFM `RTF = 0.051` | Long multi-turn calls, heavy MCP tool traffic, and full-duplex |
| **`vox-serve`** | Single-GPU CUDA Green Contexts `100/32 SM` split + deadline preemption | `1×H100` `Qwen3-TTS-1.7B` holds **`44 req/s`** within `<= 200 ms` (`p99`) | Single-GPU 1B–7B strict tail-SLO and full-duplex beat protection |
| **`TensorRT-LLM` + `Triton`** | Decoupled gRPC + BLS zero-copy fusion + CUDA IO Binding | H100 Whisper `~96 ms`; unified C++ stack down to Jetson Orin/Thor | Fixed-model private clouds and automotive/embodied edge nodes |

---

<a name="sec-22-3"></a>

## 22.3 Three Core Engine Kernels Verified and `< 15 ms` Five-Step Atomic Rollback

Underneath `vLLM-Omni`, `SGLang`, and `vox-serve`, three mathematical kernels dictate memory footprint, tail stability, and interruption recovery: **`G30` FlashAttention Safe Online Softmax**, **`G31` audio content-hash Prefix Caching with PagedAttention and five-step rollback**, and **`G32` exact lossless speculative decoding**. Below we pair zero-skip derivations with quick mental checks and exact pure-NumPy verification.

<a name="sec-22-3-1"></a>

### 22.3.1 `G30` FlashAttention Safe Online Softmax: Tiled Recurrence and Exact Integer `30` Check

Ten minutes of `25 Hz` audio span $T = 15{,}000$ frames. Materializing the full score matrix $\mathbf{S} = \mathbf{Q}\mathbf{K}^\top / \sqrt{d_k} \in \mathbb{R}^{T \times T}$ in HBM burns `450 MiB` per FP16 head (`14.4 GiB` across 32 heads) and chokes memory bandwidth. **FlashAttention** (Dao et al., 2022/2023) tiles keys and values into fast on-chip SRAM, using **Safe Online Softmax** to update running maximum $m$, normalizer $\ell$, and unnormalized output accumulator $\mathbf{a}$ in a single pass without ever materializing $T \times T$:

$$
\begin{aligned}
m_{\mathrm{new}} &= \max(m_{\mathrm{prev}},\, m_{\mathrm{blk}}), \qquad
\alpha_{\mathrm{scale}} = \exp(m_{\mathrm{prev}} - m_{\mathrm{new}}), \qquad
\tilde{\mathbf{p}}_{\mathrm{blk}} = \exp(\mathbf{s}_{\mathrm{blk}} - m_{\mathrm{new}}), \\
\ell_{\mathrm{new}} &= \alpha_{\mathrm{scale}}\,\ell_{\mathrm{prev}} + \sum_{j \in \mathrm{blk}} \tilde{p}_j, \qquad
\mathbf{a}_{\mathrm{new}} = \alpha_{\mathrm{scale}}\,\mathbf{a}_{\mathrm{prev}} + \tilde{\mathbf{p}}_{\mathrm{blk}} \mathbf{V}_{\mathrm{blk}}, \qquad
\mathbf{o} = \frac{\mathbf{a}_{\mathrm{final}}}{\ell_{\mathrm{final}}}
\end{aligned} \tag{22-7}
$$

Here, $m_{\mathrm{prev}}$, $\ell_{\mathrm{prev}}$, and $\mathbf{a}_{\mathrm{prev}}$ denote the running maximum, denominator, and unnormalized numerator from prior tiles; $m_{\mathrm{blk}} = \max(\mathbf{s}_{\mathrm{blk}})$ is the current tile maximum; $\alpha_{\mathrm{scale}} \in (0, 1]$ rescales prior statistics to the new baseline; $\tilde{\mathbf{p}}_{\mathrm{blk}}$ represents shifted tile weights; $\mathbf{V}_{\mathrm{blk}}$ is the tile value matrix; and $\mathbf{o}$ is the exact final attention output.

**Why does single-pass rescaling stay exact without rereading old tiles?** Multiplying $\alpha_{\mathrm{scale}}$ into an earlier tile's exponentials cancels the old shift cleanly: $\alpha_{\mathrm{scale}} \cdot \exp(\mathbf{s}^{(1)} - m_{\mathrm{prev}}) = \exp(m_{\mathrm{prev}} - m_{\mathrm{new}})\exp(\mathbf{s}^{(1)} - m_{\mathrm{prev}}) = \exp(\mathbf{s}^{(1)} - m_{\mathrm{new}})$, instantly rebasing all history to $m_{\mathrm{new}}$.

**Exact Integer `30` Hand Check (Matched Verbatim in `G30`)**: Take four scores $\mathbf{s} = [0, \ln 2, 0, \ln 4]$ (integer exponentials `[1, 2, 1, 4]`, sum `8`) and values $\mathbf{v} = [10, 20, 30, 40]$. Global attention is $(1 \times 10 + 2 \times 20 + 1 \times 30 + 4 \times 40) / 8 = 240 / 8 = \mathbf{30}$. Streaming in two tiles of `block_size = 2`:

1. **Tile 1** ($\mathbf{s}^{(1)} = [0, \ln 2]$, $\mathbf{v}^{(1)} = [10, 20]$): $m_1 = \ln 2$, weights $[1/2, 1]$, $\ell_1 = 3/2$, $a_1 = (1/2) \times 10 + 1 \times 20 = 25$.
2. **Tile 2** ($\mathbf{s}^{(2)} = [0, \ln 4]$, $\mathbf{v}^{(2)} = [30, 40]$): $m_2 = \max(\ln 2, \ln 4) = \ln 4$, rescale $\alpha_{\mathrm{scale}} = e^{\ln 2 - \ln 4} = 1/2$, tile weights $[1/4, 1]$ (sum $5/4$).
3. **Merge**: $\ell_2 = (1/2)(3/2) + 5/4 = \mathbf{2}$, $a_2 = (1/2)(25) + \bigl((1/4)(30) + 40\bigr) = 12.5 + 47.5 = \mathbf{60}$, yielding $o = 60 / 2 = \mathbf{30}$.

**Zero-GPU Kernel Verification ([`codes/kernels/g30_flash_online_softmax.py`](../codes/kernels/g30_flash_online_softmax.py))**: Running `run_demo()` checks the integer `30` walkthrough, 2D tiled forward equivalence, and the production `NaN` trap of **all-`-inf` masked rows**. In streaming causal or sliding windows, a query row may be completely masked; naive `(-inf) - (-inf)` triggers IEEE-754 `NaN` and `RuntimeWarning`, which `G30` guards cleanly via `np.isfinite(m_prev)` and `safe_m_new`.

| `G30` Verified Check | Test Configuration | Measured Output | Gate Verdict |
|---|---|---|---|
| **Exact Integer `30` Check** | `s=[0, ln2, 0, ln4], v=[10,20,30,40], block_size=2` | Output **`30.0`**, abs error **`0.0`** | Matches closed-form math |
| **2D Tiled Flash vs Full Ref** | `(N_q=24, N_k=32, d_k=16, d_v=16)`, `block_q=6, block_k=7` | Max abs error $< 10^{-12}$ (float64 machine precision, ~2 `ulp`) | Exact double-precision equivalence |
| **All-`-inf` Masked Row Guard** | Row 0 masked to `-np.inf`, rows 1..23 causal | Row 0 norm **`0.0`**, `NaN = 0`, `Inf = 0` | Zero `RuntimeWarning`, immune to empty windows |

<a name="sec-22-3-2"></a>

### 22.3.2 `G31` Audio Content-Hash Prefix Caching, Three-Tier Frozen Slots, and Five-Step Atomic Rollback

Text prefix caching simply hashes integer token IDs. Porting that directly to speech hits a hidden wall: **resampling or floating-point STFT exhibits `1e-6` rounding drift across batch sizes and CUDA reduction orders—hashing raw `float32` waveforms or encoder hidden tensors drops Prefix Cache hit rates straight to `0%`!**

![Figure 22-SVG-1: Three-stage E→P→D disaggregation, deterministic int16 audio content-hash prefix caching, and five-step atomic barge-in rollback](../figures_en/svg/svg_v3_v3_09_epd_prefix_rollback.svg)

*Figure 22-SVG-1 unifies the full serving data and state loop: left, `E → P → D` pool separation; right, deterministic `BLAKE3` `int16` audio prefix hashing, the `< 15 ms` five-step atomic barge-in state machine, and the 32-stream VRAM comparison (`96.00 GiB` vs `27.0 GiB`).*

Production systems fix this through **two-layer deterministic anchoring**. First, canonicalize ingress audio to deterministic **`int16` PCM** (or discrete codec token IDs) sliced into `block_size = 16` audio-token physical blocks, computing chained **`BLAKE3` / `SHA-256`** hashes `hash_i = H(hash_{i-1} | modality | payload_bytes)`. Shared system prompts reuse one physical page (refcount `+1`), while audio differing by a single sample allocates distinct physical pages with zero cross-session bleed. Second, resolve the tension between transcript down-conversion and cache thrashing using **three-tier frozen slots**. In **Tier 1** (`Pinned Anchor`), keep the non-evictable system prompt, Attention Sink, and Top-5 tools. In **Tier 2** (`Frozen Compacted Summary Block`), hold a read-only block enjoying `100%` prefix hits that bulk-compacts `12.5×` only when the tail breaches a high watermark like `3,500 tok`. Finally, **Tier 3** (`Live Audio Tail`) retains the last 2–3 high-fidelity audio turns for prosody and instant rollback.

Long-call VRAM accounting must align byte-for-byte with our book-wide SSOT in [Vol.2 Chapter 12 §12.5](12_omni-backbone-tmrope-deltanet.md). Standard full-attention KV memory equals:

$$
\mathrm{VRAM}_{\mathrm{KV}} = 2 \cdot L_{\mathrm{lyr}} \cdot n_{\mathrm{kv}} \cdot d_k \cdot b_{\mathrm{dtype}} \cdot T \cdot B_{\mathrm{batch}} \tag{22-8}
$$

Here, $L_{\mathrm{lyr}}$ denotes attention layer count, $n_{\mathrm{kv}}$ is KV heads per layer, $d_k$ is head dimension, $b_{\mathrm{dtype}}$ is element byte width (`1 B` FP8, `2 B` BF16/FP16), $T$ is sequence length per stream, and $B_{\mathrm{batch}}$ is concurrency. Meanwhile, in a modern `3:1` hybrid trunk (`32` layers = `24` Gated DeltaNet + `8` full GQA), each recurrent linear layer updates a fixed-size state matrix via forget decay and targeted write:

$$
\mathbf{S}_t = \alpha_t\,\mathbf{S}_{t-1}\!\bigl(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\bigr) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top \in \mathbb{R}^{d_v \times d_k} \tag{22-9}
$$

Here, $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ denotes the step-$t$ recurrent state matrix, $\alpha_t \in (0, 1)$ is the forget decay gate, $\beta_t \in (0, 1)$ is the write step size, and $\mathbf{k}_t \in \mathbb{R}^{d_k}$ and $\mathbf{v}_t \in \mathbb{R}^{d_v}$ are normalized key and value vectors. Because forget decay $\alpha_t$ and oblique projection $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ are numerically non-invertible, barge-in cannot slice $\mathbf{S}_t$ backward like a KV cache—requiring a ring buffer of $K_{\mathrm{snap}} = 8$ state snapshots spaced every `500 ms` across a `4.0 s` rollback window.

The table below closes the exact **32-stream, 60-minute call** VRAM ledger across full GQA, three-tier frozen slots, and the `3:1` hybrid architecture:

| Memory Item and Explicit Assumptions (`32` Streams, `60 min` Call) | Per Stream | `32`-Stream Total | Baseline Comparison and Systems Impact |
|---|---:|---:|---|
| **Audio Encoder Ring State Pool** (`left=16, chunk=4, right=2`) | `18.0 MiB` | **`0.56 GiB`** | Strictly $O(1)$; rescues hard-sliced WER from `13.6%` to `5.1%` |
| **Full GQA Raw Audio-Only KV** (`8B: 32L, n_kv=8, d_k=128, FP8=64 KiB/tok`, `45,000 tok`) | `2.747 GiB` | **`87.89 GiB`** | Audio alone breaches an `80 GiB` single-GPU OOM wall |
| **Full GQA Raw Audio+Text Total KV** (`45,000` audio + `4,152` text/sys = **`49,152 tok`**) | **`3.000 GiB`** | **`96.00 GiB`** | Exact SSOT baseline (`49,152 × 64 KiB = 3.000 GiB`) |
| **Three-Tier Frozen-Slot Compacted KV** (`Pinned + Frozen Summary + Live Tail`) | `0.38 GiB` | **`12.16 GiB`** | **`7.89×`** compression vs `96.00 GiB` (`7.23×` vs audio-only) |
| **24L DeltaNet `8` Ring Snapshots (`H=16, d=128, BF16`)** | **`96.00 MiB`** | **`3.00 GiB`** | Matches Vol.2 Chapter 12 SSOT (`H=8 BF16`: `1.50 GiB`; `H=16 FP32`: `6.00 GiB`) |
| **`3:1` Hybrid Uncompacted Total** (`8L` Full GQA `24.00 GiB` + `24L` DeltaNet `8` snaps `3.00 GiB`) | **`0.844 GiB`** | **`27.00 GiB`** | **`3.56×`** reduction vs `96.00 GiB` full GQA (closes Figure 22-SVG-1); adding 3-tier slots trims further to **`~6.04 GiB`** |
| **Dynamic Top-5 Tool Prefix + Talker KV / WOLA Workspace** | — | **`2.11 GiB`** | Shared tool prefix `0.05 GiB` + Talker/WOLA `2.06 GiB` |

When the client reports barge-in cursor `played_ms` (mapped to exact token index $t_{\mathrm{target}}$), the engine executes a **five-step atomic barge-in rollback (`< 15 ms` total recovery)**:

1. **Step 1 (Abort Active Batch Slot)**: `abort(req_id)` removes the request from continuous batching and locks rollback target $t_{\mathrm{target}}$.
2. **Step 2 (Truncate PagedAttention Tail and RadixTree Refcounts)**: Free every full physical KV page past $t_{\mathrm{target}}$ back to the free pool (trimming `slot_len` on any partial tail page) and decrement RadixTree reference counts.
3. **Step 3 (Select Nearest DeltaNet Snapshot)**: Pick the latest ring-buffer snapshot satisfying $t_{\mathrm{snap}} \le t_{\mathrm{target}}$.
4. **Step 4 (Replay Short Residual Gap Only)**: Load $\mathbf{S}_{t_{\mathrm{snap}}}$ and replay only steps $t_{\mathrm{snap}}+1 \dots t_{\mathrm{target}}$ (`< 500 ms` of tokens), avoiding a `4.8 s` full recompute of 60 minutes of history.
5. **Step 5 (Evict Stale Snapshots and Fade WOLA)**: Discard snapshots beyond $t_{\mathrm{target}}$, flush the Thinker→Talker ring, apply a `5–10 ms` cosine fade on the vocoder, and immediately resume the new user turn.

**Dual Verification via Kernel `G31` and Micro-Toy `toy18` ([`g31_paged_prefix_async_prefill.py`](../codes/kernels/g31_paged_prefix_async_prefill.py) + [`toy18_deltanet_rollback_and_transport.py`](../codes/toys/toy18_deltanet_rollback_and_transport.py))**:

| Verified Module and Command | Test Setup | Measured Exact Output | Gate Verdict |
|---|---|---|---|
| **`G31` Audio Content-Hash Prefix Cache** | Two sessions share system prompt + `int16` audio differing on last sample (`[10,20,30,40]` vs `[10,20,30,99]`) | System page shared (peak refcount **`2`**), audio pages strictly isolated, leaked pages after release **`0`** | Prefix reuse with zero cross-session bleed |
| **`G31` Async Chunked Prefill Mix** | Live decode hits sudden `192`-tok audio prefill (step budget `64`, chunk cap `48`) | `4` of `10` steps interleaved; max live decode step gap strictly **`1`** | Zero beat stalls during bursts |
| **`G31` DeltaNet 5-Step Rollback** | Length `T=24`, snapshot stride `4`, rollback to `t_target=19` | Restores `t_snap=16`, replays just **`3`** steps; state and output error vs fresh run **`0.0`** | Mathematically lossless; linear speedup with call length |
| **`toy18` No-Snapshot Zombie Echo** | `toy18 --verify` and `--break no_snapshot` | Snapshot 5-step replay error **`0.0`**; un-snapshotted dirty residual **`1.414`** (zombie echo); **`96.0 MiB/stream`** (`3.00 GiB` @ 32) | Exact byte parity with Vol.2 Chapter 12 SSOT and `G31` |

<a name="sec-22-3-3"></a>

### 22.3.3 `G32` Exact Lossless Speculative Decoding Rejection-Sampling Proof

Return to §22.1.1's memory wall: low-concurrency decode moves tens of GiB of weights to emit one token, whereas verifying $\gamma + 1$ positions in parallel takes nearly the same wall time. Both **speculative decoding** (Leviathan et al., 2023; Chen et al., 2023) and built-in **MTP (Multi-Token Prediction)** heads let a lightweight draft model $q$ propose $\gamma$ steps that target model $p$ verifies in one batch. How does **rejection sampling** guarantee that the final output distribution is 100% mathematically identical to running $p$ alone?

For each drafted token $x \sim q(\cdot)$, accept with probability $\alpha(x) = \min\bigl(1,\, p(x) / q(x)\bigr)$; upon rejection, resample from the normalized positive residual $p_{\mathrm{res}}(x) \propto \max\bigl(0,\, p(x) - q(x)\bigr)$. Total acceptance rate is $\bar{\alpha}_{\mathrm{acc}} = \sum_v q(v)\alpha(v) = \sum_v \min\bigl(q(v), p(v)\bigr)$, so total rejection probability equals the residual partition function $Z_{\mathrm{res}} = \sum_v \max\bigl(0, p(v) - q(v)\bigr) = 1 - \bar{\alpha}_{\mathrm{acc}}$. For every token $x$ in the vocabulary, the marginal output probability collapses cleanly to $p(x)$:

$$
\begin{aligned}
P_{\mathrm{out}}(x) &= \underbrace{q(x)\,\min\!\left(1,\, \frac{p(x)}{q(x)}\right)}_{\text{accepted directly}} + \underbrace{\bigl(1 - \bar{\alpha}_{\mathrm{acc}}\bigr)\,\frac{\max\!\bigl(0,\, p(x) - q(x)\bigr)}{1 - \bar{\alpha}_{\mathrm{acc}}}}_{\text{rejected and resampled from } p_{\mathrm{res}}} \\
&= \min\!\bigl(q(x),\, p(x)\bigr) + \max\!\bigl(0,\, p(x) - q(x)\bigr) \equiv p(x)
\end{aligned} \tag{22-10}
$$

Here, $p(x)$ and $q(x)$ denote target and draft probabilities for token $x$, $\bar{\alpha}_{\mathrm{acc}}$ is expected per-step acceptance rate, and $P_{\mathrm{out}}(x)$ represents the exact marginal output distribution after rejection and residual resampling. Edge cases check cleanly: when $q(x) = 0$, the first term vanishes and the second recovers $p(x)$ (implementations guard `q > 0` before division); when $p \equiv q$, rejection vanishes. Across a $\gamma$-step draft block with per-step acceptance $\bar{\alpha}_{\mathrm{acc}} \in [0, 1)$ and relative draft cost $\gamma_{\mathrm{cost}}$, expected emitted tokens and net speedup are:

$$
\mathbb{E}[L_{\mathrm{emit}}] = \sum_{j=0}^{\gamma} \bar{\alpha}_{\mathrm{acc}}^j = \frac{1 - \bar{\alpha}_{\mathrm{acc}}^{\gamma + 1}}{1 - \bar{\alpha}_{\mathrm{acc}}}, \qquad
S_{\mathrm{spec}} = \frac{1 - \bar{\alpha}_{\mathrm{acc}}^{\gamma + 1}}{(1 - \bar{\alpha}_{\mathrm{acc}})(1 + \gamma\,\gamma_{\mathrm{cost}})} \tag{22-11}
$$

Here, $\gamma$ denotes draft lookahead steps, $\mathbb{E}[L_{\mathrm{emit}}]$ is expected tokens emitted per verification pass (including the bonus or resampled token), $\gamma_{\mathrm{cost}}$ is draft step latency relative to the target model, and $S_{\mathrm{spec}}$ represents net speedup.

**3-Token Hand Check and `G32` Kernel Verification ([`codes/kernels/g32_speculative_exact_sample.py`](../codes/kernels/g32_speculative_exact_sample.py))**: Let target $p = [0.5, 0.3, 0.2]$ and draft $q = [0.2, 0.6, 0.2]$:
- Token acceptance rates: $\alpha = [\min(1, 0.5/0.2),\ \min(1, 0.3/0.6),\ \min(1, 0.2/0.2)] = [1.0,\ 0.5,\ 1.0]$;
- Direct acceptance $\min(q, p) = [0.2, 0.3, 0.2]$, giving $\bar{\alpha}_{\mathrm{acc}} = \mathbf{0.7}$ and rejection probability `0.3`;
- Positive residual $\max(0, p - q) = [0.3, 0.0, 0.0]$, normalizing to $p_{\mathrm{res}} = \mathbf{[1.0, 0.0, 0.0]}$;
- Final marginal: $[0.2, 0.3, 0.2] + 0.3 \times [1.0, 0.0, 0.0] = \mathbf{[0.5, 0.3, 0.2]} \equiv p$.

Running `g32_speculative_exact_sample.py::run_demo()` confirms exact **`0.0`** analytic error against $p$; `4,000` Monte Carlo draws yield empirical frequencies `[0.493, 0.30725, 0.19975]` (acceptance `0.704`, max deviation `0.00725`), and Eq. `(22-11)` predicts **`2.7731`** emitted tokens per pass at $\gamma = 4, \bar{\alpha}_{\mathrm{acc}} = 0.7$. On discrete speech codebooks, exact index matching stalls near `0.35` acceptance (`1.03×` net); grouping perceptually equivalent codes via **Acoustic Similarity Groups (ASG, `arXiv:2511.13732`)** raises acceptance to `0.78` and net speedup to **`2.18×`**. Related extensions include **`Speculative Listening`** (`arXiv:2611.06982`, skipping `95.3%` of silence rewrites and speeding speech blocks `2.6–2.8×`) and feature-level **`EAGLE-ASR`** (`arXiv:2610.13506`, `1.9×` faster Whisper).

> **Failure Boundary**: Once high concurrency pushes decoding past the compute ridge ($M > M^*$) or domain/dialect drift drags acceptance below $\bar{\alpha}_{\mathrm{acc}} < 0.4$, extra verification FLOPs slow down fleet throughput. Production schedulers must toggle speculation dynamically from live batch size and sliding acceptance rate.

---

<a name="sec-22-4"></a>

## 22.4 Three-Subsystem Heterogeneous Quantization Laws and Four Mandatory Audio Probe Gates

Now we solve our second opening mystery: why blanket 4-bit quantization barely moves word error rate yet floods vowels with metallic buzz and smears fricatives into noise. This section derives the numerical laws governing three-subsystem heterogeneous quantization and establishes **four mandatory audio degradation probes** that every quantized or exported artifact must pass before release.

<a name="sec-22-4-1"></a>

### 22.4.1 The `6B + 5 - CF` Mental Law, Hessian Allocation, and the `Snake` Activation Cliff

Uniform quantization replaces a vernier caliper with a coarse wooden ruler: INT8 gives `255` symmetric levels, while INT4 leaves just `15` ($\{-7, \dots, +7\}$). For bit-width $B \ge 2$, symmetric quantization, asymmetric affine quantization (for one-sided ReLU activations), and signal-to-quantization-noise ratio follow:

$$
\begin{aligned}
\widehat{\mathbf{X}}_{\mathrm{sym}} &= \Delta_{\mathrm{sym}}\,\mathrm{clip}\!\left(\left\lfloor \frac{\mathbf{X}}{\Delta_{\mathrm{sym}}} \right\rceil, -q_{\max}, q_{\max}\right), \qquad
\widehat{\mathbf{X}}_{\mathrm{asym}} = \Delta_{\mathrm{asym}}\!\left[\mathrm{clip}\!\left(\left\lfloor \frac{\mathbf{X}}{\Delta_{\mathrm{asym}}} \right\rceil + z_p, 0, 2^B - 1\right) - z_p\right], \\
\mathrm{SQNR}_{\mathrm{dB}} &= 10\log_{10}\!\left(\frac{\sum_j x_j^2}{\sum_j (\hat{x}_j - x_j)^2}\right) \approx 6.02\,B + 4.77 - \mathrm{CF}_{\mathrm{dB}}
\end{aligned} \tag{22-12}
$$

Here, $\Delta_{\mathrm{sym}} = \max|\mathbf{X}| / (2^{B-1} - 1)$ and $\Delta_{\mathrm{asym}} = (x_{\max} - x_{\min}) / (2^B - 1)$ denote symmetric and asymmetric step sizes, $z_p$ is integer zero-point, $\mathrm{SQNR}_{\mathrm{dB}}$ is quantization signal-to-noise ratio, and $\mathrm{CF}_{\mathrm{dB}}$ represents signal crest factor (remembered as the quick engineering rule of thumb `6B + 5 - CF`). That five-second rule explains why speech resists low bits: a sine wave ($\mathrm{CF}_{\mathrm{dB}} \approx 3\ \mathrm{dB}$) reaches $48 + 5 - 3 = \mathbf{50\ \mathrm{dB}}$ at 8-bit (`toy10` measures `49.95 dB` vs `49.92 dB` theory), whereas real speech mixes loud vowels with faint fricatives ($\mathrm{CF}_{\mathrm{dB}} = \mathbf{12\text{–}18\ \mathrm{dB}}$), crashing INT4 ($B = 4$) to $24 + 5 - 18 = \mathbf{11\ \mathrm{dB}}$!

Equally decisive is loss curvature (Hessian trace $\bar{H}_l$), which varies by a thousandfold across modules: redundant middle LLM layers resemble flat pasture, while final vocoder blocks driving $1920\times$ upsampling to a `24 kHz` waveform stand on a sheer cliff. Since every added bit cuts quantization variance by `4×` ($\Delta\mathcal{L}_l \propto \bar{H}_l \cdot 4^{-B_l}$), optimal allocation under average bit budget $\bar{B}$ always shifts bits from flat LLM layers to cliff-edge vocoder tails (replacing uniform `[8,8,8,8]` with `[4,4,8,16]` at the same 8-bit average cuts total distortion `1.89×`):

$$
\min_{\{B_l\}} \sum_{l=1}^{L_{\mathrm{lyr}}} \Delta\mathcal{L}_l(B_l) \qquad \text{s.t.}\qquad \frac{\sum_{l=1}^{L_{\mathrm{lyr}}} N_l B_l}{\sum_{l=1}^{L_{\mathrm{lyr}}} N_l} \le \bar{B} \tag{22-13}
$$

Here, $L_{\mathrm{lyr}}$ denotes total layer count, $N_l$ and $B_l$ are layer-$l$ parameter count and bit-width, $\Delta\mathcal{L}_l(B_l)$ is quantization loss perturbation, and $\bar{B}$ represents the global average bit budget.

![Figure 22-SVG-2: GPU microarchitecture Roofline quantization routing, three-subsystem sensitivity cliffs, and four mandatory audio quantization probe gates](../figures_en/svg/svg_v3_v3_10_quant_4probes_roofline.svg)

*Figure 22-SVG-2 consolidates microarchitecture precision routing (`sm_80 / sm_89 / sm_120`), three-subsystem sensitivity boundaries, and the four mandatory audio quantization probes into one release gate diagram.*

Inspecting all three subsystems confirms order-of-magnitude differences in quantization tolerance:

**Subsystem 1 · Thinker Language Backbone (Resilient, Yet Prone to a "Semantic Blind Spot")**: Use `BF16 / W4A16 Marlin` (`sm_80`) or `FP8` (`sm_89/90`) in the cloud, and `Q4_K_M` or `1.6-bit` ternary packing on edge (`5` ternary weights in $\{-1,0,+1\}$ have $3^5 = 243 \le 256$ states per byte, shrinking `KittenTTS 2` 1.7B to `~492 MB`). Outlier smoothing via **QuaRot** (`arXiv:2404.00456`), **SpinQuant** (`arXiv:2405.16406`), and **KIVI** (`arXiv:2402.02750`) 2-bit asymmetric KV compression helps further. Yet guard against the **semantic blind spot** (`arXiv:2609.26823`): under 6-bit mixed quantization on `Qwen2-Audio`, FLEURS translation slips just `-0.13 chrF` while RAVDESS emotion accuracy drops **`-3.71 pp`** (`70.1% → 66.4%`).

**Subsystem 2 · Audio Encoder (Hard Activation Floor at `W4A8`; Never Drop to `W4A4`)**: Conformer-L QAT (`arXiv:2203.15952`) holds LibriSpeech `test-other` steady at **`4.4%`** under both FP32 and `W4A8`, yet cutting activations to INT4 (`W4A4`) blows WER up to **`8.2%`** (`+3.8 pp`). Whisper-small PTQ (`arXiv:2511.08093`) similarly shows lossless `-57%` dynamic INT8 savings but severe noise degradation under coarse 4-bit (listen to Group B: [safe W4A8](../codes/chapters/ch13/audio/ch13_encoder_w4a8_fricative_clean.wav) at `23.2 dB` SI-SDR vs [collapsed W4A4](../codes/chapters/ch13/audio/ch13_encoder_w4a4_fricative_degraded.wav) at `7.1 dB`).

**Subsystem 3 · Codec Decoder and Vocoder (`Snake` Activation Cliff; Never Apply Blanket INT4)**: Vocoders like BigVGAN (`arXiv:2206.04658`) stack periodic `Snake` activations atop an identity path to reconstruct harmonic voice partials:

$$
\mathrm{Snake}_{\alpha_{\mathrm{snk}}}(x) = x + \frac{1}{\alpha_{\mathrm{snk}}}\sin^2(\alpha_{\mathrm{snk}} x), \qquad
\frac{\mathrm{d}}{\mathrm{d}x}\mathrm{Snake}_{\alpha_{\mathrm{snk}}}(x) = 1 + \sin(2\alpha_{\mathrm{snk}} x), \qquad
\frac{\mathrm{d}^2}{\mathrm{d}x^2}\mathrm{Snake}_{\alpha_{\mathrm{snk}}}(x) = 2\alpha_{\mathrm{snk}}\cos(2\alpha_{\mathrm{snk}} x) \tag{22-14}
$$

Here, $x$ denotes the scalar activation and $\alpha_{\mathrm{snk}} > 0$ represents the periodic frequency parameter. On high-frequency channels ($\alpha_{\mathrm{snk}} = 5.0$), a tiny `0.05` 4-bit rounding error passes through curvature $2\alpha_{\mathrm{snk}}$ to double local slope and inject spurious second-harmonic energy at `25%` of the error amplitude—emerging after upsampling as shrill metallic buzz.

Meta's **`T-Mimi`** (`arXiv:2601.20094`) layer-wise QAT pins down the sole safe edge recipe against a full-precision PESQ-WB reference of `3.21`. Blanket 4-bit (`19.5 MiB`) crashes PESQ to **`2.32`** (`15.8 dB` SI-SDR), and blanket 8-bit (`38.9 MiB`) reaches `2.74`. Quantizing the first 10 layers to 8-bit while **protecting the final two blocks and waveform head in FP32** (`65.5 MiB`, `-58%` size) recovers **`2.99`** (50k) / **`3.16`** (converged) PESQ and **`19.6 dB`** SI-SDR, executing an `80 ms` chunk in **`4.4 ms`** (`RTF = 0.055`) on a Galaxy S22.

![Figure 22-6: Shared-precision heterogeneous quantization safe zones across three omni-modal subsystems and measured degradation](../figures_en/fig126_concept_hetero_quant_3subsystems.png)

*Figure 22-6 aligns the safe quantization bounds of the Thinker trunk, audio encoder, and vocoder on a shared precision axis, pairing them on the right with T-Mimi final-two-layer FP32 PESQ recovery and the LLM 6-bit emotion blind spot (`-3.71 pp` on RAVDESS).*

![Figure 22-7: Three-subsystem heterogeneous quantization ablations — LLM semantic blind spot, encoder W4A8 vs W4A4, and T-Mimi final-two-layer protection](../figures_en/fig61_ch12_hetero_quant_tmimi.png)

*Figure 22-7 verifies all three laws side by side: guard LLM emotion sensitivity, hold encoders at 8-bit activations, and keep the tiny `1%–6%`-weight vocoder in FP16/FP32 or T-Mimi tail protection.*

<a name="sec-22-4-2"></a>

### 22.4.2 Four Mandatory Audio Quantization Degradation Probe Gates (Paired with `toy10`)

Text quantization ships once perplexity holds steady. Gating audio models on WER alone blindly ships flat Mandarin tones, smeared fricatives, buzz in silence, and flattened emotion. Every quantized, exported (ONNX/TRT/GGUF/MLX/NPU), or distilled speech model must pass **four mandatory audio quantization probe gates**:

| Mandatory Probe Gate | Physical Mechanism and Master Asset | Hard Release Acceptance Threshold | Verification and Listening Anchor |
|---|---|---|---|
| **Probe 1 · Tone $f_0$ Drift and Long-Stream Parity** | Tonal pitch contours are acutely sensitive to low-frequency phase and state drift | Four-tone $f_0$ RMSE rise **`<= 5 Hz`**; `60 s` streaming export vs FP32 cosine **`>= 0.999`** and end/start error ratio `< 2×` | Catches silent ONNX/TRT streaming cache drift and flattened tones |
| **Probe 2 · High-Band Fricative `/s/ /sh/ /x/` Distortion** | `4–8 kHz` sibilants carry low energy and fall into coarse step dead zones; master [`broadcast_sibilant_zh.wav`](../assets/audio/v2/scenes/broadcast_sibilant_zh.wav) (`35.7%` energy in `4–8 kHz`) | Code-switched `MER` rise **`<= +0.3 pp`**; vocoder/Talker `4–8 kHz` roll-off error **`<= 1.5 dB`** | Group B encoder `W4A8` vs `W4A4` and `toy10` high-band audit |
| **Probe 3 · Silence Buzz and Outlier Dead-Zone Probe** | Outlier vowel channels blow up per-tensor step size, zeroing weak channels and exciting `Snake` buzz | `> 2.8 kHz` fricative zero-out rate **`< 5%`**; silence spurious floor rise **`<= 2.0 dB`**; zero audible metallic hum | Group A vocoder listening (`34.7 vs 7.4 dB` SI-SDR) + **`toy10` run** |
| **Probe 4 · Paralinguistic Decay and 15-Min Thermal Gate** | Prosody cues sit near quantization boundaries ("semantic blind spot"); mobile NPUs throttle under heat | Sarcasm/emotion drop **`<= 1.0 pp`**; speaker `ΔEER <= +0.10 pp`; `15 min` edge soak `P95 RTF < 0.85` with zero leaks | Prevents `Qwen2-Audio` `-3.71 pp` emotion loss and thermal stalls |

**Exact Reproducible `toy10_int4_vocoder_buzz.py` Verification**: Running `.venv/bin/python codes/toys/toy10_int4_vocoder_buzz.py --verify` and `--break per_tensor_int4` directly against the Mandarin dense-sibilant master `broadcast_sibilant_zh.wav` produces two exact checkpoints:

- **Mathematical Self-Check (`--verify`)**: Symmetric INT8 on a sine wave measures **`49.95 dB`** SQNR (within `< 0.05 dB` of Eq. `22-12`'s `49.92 dB` prediction). On a matrix with `15×` outlier channels, per-channel INT4 beats per-tensor INT4 by **`+9.62 dB`**, whereas per-tensor INT4 wipes **`99.8%`** of weak channels to zero.
- **Real Sibilant Speech Master Stress Test (`--break per_tensor_int4`)**: Per-tensor INT4 drops broadband SQNR to `11.7 dB` and drives the **`> 2.8 kHz` fricative zero-out rate to `93.2%`** (high-band SQNR crashes to **`+9.2 dB`**). Per-channel INT4 lifts broadband SQNR to `18.7 dB` (`+17.7 dB` above `2.8 kHz`), and adding FP32 high-band tail protection catapults `> 2.8 kHz` SQNR to **`+40.5 dB`**, eliminating metallic buzz and sibilant mud completely.

Audition Group A real-voice derivatives (lower volume first): [FP32 reference](../codes/chapters/ch13/audio/ch13_ref_fp32_speech.wav) → [inner INT8 + FP32 tail](../codes/chapters/ch13/audio/ch13_vocoder_mixed_int8_fp32tail.wav) → [blanket INT4 buzz failure](../codes/chapters/ch13/audio/ch13_vocoder_full_int4_buzz.wav).

<a name="sec-22-4-3"></a>

### 22.4.3 `[★★ Advanced Reading]` Few-Step Flow-Matching Distillation and `SPAR-K` Periodic Refresh

Beyond quantization, two orthogonal levers accelerate generation and long-audio understanding. On the generation side, **few-step flow-matching distillation**—including `Shortcut` (`arXiv:2410.12557`), `MeanFlow` (`arXiv:2505.13447`), and JVP-free `IntMeanFlow` (`arXiv:2510.07979`)—straightens curved ODE trajectories, cutting `16–32 NFE` down to a **`2–4 NFE` sweet spot** and slashing `RTF` from overloaded `1.28` to `0.08` (`12.5×` real time).

A teacher-free alternative is Lagrangian Self-Distillation `LSD` (`arXiv:2505.18825`), powering 100M-parameter `Kyutai Pocket-TTS` (`arXiv:2509.06926`) at `6×` real time on two edge CPU cores. Audition Group C: [16-step reference](../codes/chapters/ch13/audio/ch13_ode_16step_reference.wav) vs [2-step naive Euler collapse `-19.7 dB`](../codes/chapters/ch13/audio/ch13_ode_2step_naive_euler_collapse.wav) vs [2-step MeanFlow distilled `+18.9 dB`](../codes/chapters/ch13/audio/ch13_ode_2step_meanflow_clean.wav).

![Figure 22-8: Few-step flow-matching distillation quality curves across 1–32 NFE and streaming RTF budgets at an 80 ms hop](../figures_en/fig62_ch12_fewstep_distill_nfe.png)

*Figure 22-8 (left) compares proxy UTMOS curves across standard OT-CFM and three few-step distillation routes from 1 to 32 NFE, highlighting the `2–4 NFE` sweet spot; (right) plots streaming RTF at `3.2 ms/NFE` on an `80 ms` hop, showing `32 NFE` (`RTF = 1.28`) crossing the real-time ceiling.*

On the long-audio understanding side, dynamic pruning works along three axes. Temporal pre-pruning uses `Triage` (`arXiv:2609.38878`) and the consonant-transition selector `AudioTETRIS` (`arXiv:2610.13600`). Cache pruning via layered `AudioKV` (`arXiv:2604.06694`) retains `25%` across the first 12 layers and `60%` across the last 20 to save **`53.1%`** KV VRAM. Depth early-exit via **`SPAR-K`** (`arXiv:2603.09215`) defeats state drift through periodic full-depth refresh.

`SPAR-K` executes a full-depth pass every $P$ frames—resetting accumulated drift by factor $\kappa_{\mathrm{ref}}$—while the intervening $P - 1$ early-exit frames accumulate step error $\delta_{\mathrm{sh}}$ at decay rate $\lambda_{\mathrm{kv}}$, yielding closed-form steady-state peak drift:

$$
e_{\mathrm{peak}}^* = \frac{\delta_{\mathrm{sh}}\bigl(1 - \lambda_{\mathrm{kv}}^{P-1}\bigr)}{(1 - \lambda_{\mathrm{kv}})\bigl(1 - \kappa_{\mathrm{ref}}\lambda_{\mathrm{kv}}^{P-1}\bigr)} \tag{22-15}
$$

Here, $e_{\mathrm{peak}}^*$ denotes periodic steady-state peak drift, $P$ is the full-depth refresh period, $\lambda_{\mathrm{kv}}$ is per-step KV drift decay, $\delta_{\mathrm{sh}}$ is shallow-exit step error, and $\kappa_{\mathrm{ref}}$ represents the full-depth reset factor. At $\lambda_{\mathrm{kv}} = 0.94, \delta_{\mathrm{sh}} = 0.06, \kappa_{\mathrm{ref}} = 0.08$, skipping refreshes lets drift climb to `1.0`, whereas refreshing every $P = 4$ frames caps peak drift at `0.18` (**`5.5×`** lower) while saving **`37.5%`** of layer compute.

![Figure 22-9: Temporal dynamic audio-token pruning curves and depth-axis SPAR-K periodic full-depth refresh against state drift](../figures_en/fig63_ch12_dynamic_token_pruning.png)

*Figure 22-9 (left) contrasts temporal token pruning against uniform downsampling on a long-audio proxy, where `AudioTETRIS` and `Triage` lose only `1.7 pp` and `2.6 pp` at 75% pruning; (right) shows depth-axis `SPAR-K` ($P = 4$) cutting peak early-exit drift by `5.51×` while saving `37.5%` of layer compute.*

<details data-pdf-mode="open-compact">
<summary>[Math Deep Dive] Tier 3: Few-Step Flow-Matching Identities (IntMeanFlow / LSD) and AudioKV Layered Retention</summary>

1. **MeanFlow Average-Velocity Identity (Forward Flow $\tau = 0 \to 1$)**: Differentiating $(\tau_{\mathrm{dst}} - \tau_{\mathrm{src}})\mathbf{u} = \int_{\tau_{\mathrm{src}}}^{\tau_{\mathrm{dst}}}\mathbf{v}\,\mathrm{d}s$ with respect to start time $\tau_{\mathrm{src}}$ yields $\mathbf{u}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) = \mathbf{v}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}) + (\tau_{\mathrm{dst}} - \tau_{\mathrm{src}})\bigl(\frac{\partial \mathbf{u}}{\partial \mathbf{z}}\mathbf{v} + \frac{\partial \mathbf{u}}{\partial \tau_{\mathrm{src}}}\bigr)$. `IntMeanFlow` replaces expensive JVP backpropagation with finite-difference integral velocity, while `LSD` enforces endpoint self-consistency directly on the flow map via $\partial_{\tau_{\mathrm{dst}}}\mathbf{X}_{\tau_{\mathrm{src}},\tau_{\mathrm{dst}}} = \mathbf{v}(\mathbf{X}_{\tau_{\mathrm{src}},\tau_{\mathrm{dst}}}, \tau_{\mathrm{dst}})$.
2. **`AudioKV` Layered Memory Ratio**: $\frac{M_{\mathrm{AudioKV}}}{M_{\mathrm{full}}} = \frac{L_{\mathrm{sh}}\rho_{\mathrm{sh}} + (L_{\mathrm{lyr}} - L_{\mathrm{sh}})\rho_{\mathrm{dp}}}{L_{\mathrm{lyr}}}$. Plugging in $L_{\mathrm{lyr}} = 32, L_{\mathrm{sh}} = 12, \rho_{\mathrm{sh}} = 0.25, \rho_{\mathrm{dp}} = 0.60$ gives `(3 + 12)/32 = 46.875%` (`53.1%` net KV savings).

</details>

---

<a name="sec-22-5"></a>

## 22.5 Comparison of Six Edge Deployment Toolchains, Sliding-Window RoPE Shift, and Interactive Labs

Once omni-modal models leave the data center for laptops, tablets, smartphones, and automotive SoCs (`3–32 GiB` memory, single- to low-double-digit watts), success hinges on runtime toolchain choice, explicit streaming state export, bounded-memory infinite calls, and preventing silent NPU-to-CPU fallbacks.

<a name="sec-22-5-1"></a>

### 22.5.1 Landscape Comparison of Six Production Edge Deployment Toolchains

The table below benchmarks the **six primary edge inference toolchains**, detailing hardware fit, graph export gates, and audio-specific failure traps (complete export scripts and build flags reside in Layer-2 [HB-04 §3 & §5](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-3)):

| Edge Deployment Toolchain | Target Hardware and Representative Models | Export and Graph-Optimization Gate | Quantization Mix and Top Pitfall |
|---|---|---|---|
| **1. `llama.cpp` / `whisper.cpp`** *(`llama.cpp-omni`)* | PC / Mac / single GPU (`MiniCPM-o 4.5`, `Qwen2.5-Omni`, Whisper) | Five-module split GGUF + 3-thread async pipeline + `llama_memory_seq_add(-N_disc)` | Thinker `Q4_K_M / Q6_K`, **pin Audio Encoder and Vocoder at `F16 / Q8_0`**; missing RoPE shift scrambles output after `40 s` |
| **2. `ONNX Runtime`** *(CPU / DirectML / CoreML)* | Laptop CPUs, lightweight servers (`Silero/TEN-VAD`, `Zipformer`, `ReDimNet2`, `Smart-Turn v3`) | **Explicit streaming state I/O** (no hidden member state) + real-valued STFT matmuls + pinned thread count | Dynamic INT8 / QDQ for encoders; enforce streaming-vs-offline `max_abs_diff < 1e-4` |
| **3. `ExecuTorch`** *(PyTorch-native edge)* | Mobile / embedded `<= 3 GiB` (`T-Mimi`, compact speech models) | Static PyTorch graph export directly to XNNPACK / CoreML / QNN / Vulkan delegates | Supports `T-Mimi` final-2-layer FP32 hybrid precision; verify static shapes to stop spectral ops falling back to CPU |
| **4. `MLX` *(Apple Silicon)*** *(`mlx-audio`)* | Apple Silicon Macs (M1–M4 unified memory `16–128 GiB`) | Zero-copy unified memory + fused Metal kernels + startup shader warm-up (eliminates `2 s` cold lag) | `tok/s ≈ 0.75 × BW / Active_GiB`; trunk `4-bit group=64`, keep acoustic front-end/codec in `FP16` (ANE prefers FP16/INT8) |
| **5. `LiteRT / NNAPI`** *(incl. `LiteRT-LM` / mobile)* | Flagship Android SoCs (Snapdragon Hexagon / Dimensity APU) and WebGPU (`Gemma 3n/4`, `Moonshine`) | Static NPU delegate offload + `PLE` externalized embeddings (`1.5–3.0 GiB` RAM) + `> 42°C` thermal fallback | Mobile `W4A8 / W4A16`; guard NPU lookup tables against silence-frame overflow pops; respect `1–2 GiB` WebGPU caps |
| **6. `TensorRT-LLM` / `TRT-Edge-LLM`** | NVIDIA `A800 sm_80` / `L4 sm_89` / Jetson Orin and Thor | `OptimizationProfile(min, opt, max)` triples + **CUDA IO Binding** (removes `20 ms` copy tax) | No native FP8 on `sm_80`; FP32 white-list for `LayerNorm / GroupNorm / Pow`; speaker cosine `>= 0.9995` |

<a name="sec-22-5-2"></a>

### 22.5.2 `llama.cpp-omni` Three-Thread Pipeline and Dual-Watermark Sliding-Window RoPE Shift

On-device 9B full-duplex runtimes like `llama.cpp-omni` run a **three-thread asynchronous pipeline** (`llm_thread` ∥ `tts_thread` ∥ `t2w_thread` coupled via `break_event`), collapsing steady-state beat latency from the serial sum to the slowest single stage:

$$
T_{\mathrm{serial}} = T_{\mathrm{LLM}} + T_{\mathrm{TTS}} + T_{\mathrm{T2W}}, \qquad
T_{\mathrm{pipe}} = \max\!\bigl(T_{\mathrm{LLM}},\, T_{\mathrm{TTS}},\, T_{\mathrm{T2W}}\bigr), \qquad
G_{\mathrm{pipe}} = \frac{T_{\mathrm{serial}}}{T_{\mathrm{pipe}}} \tag{22-16}
$$

Here, $T_{\mathrm{LLM}}$, $T_{\mathrm{TTS}}$, and $T_{\mathrm{T2W}}$ denote per-chunk times for backbone, acoustic LM, and vocoder; $T_{\mathrm{serial}}$ and $T_{\mathrm{pipe}}$ are serial and pipelined beat latencies; and $G_{\mathrm{pipe}}$ represents pipeline throughput speedup (for `240 + 140 + 110 = 490 ms`, pipelining holds a `240 ms` beat for a `2.04×` gain).

To sustain infinite edge calls without OOM, the runtime applies **dual-watermark hysteresis eviction**: pin the leading $N_{\mathrm{keep}}$ system and voice anchors permanently; once context exceeds high watermark `4,000`, evict an entire oldest multimodal block $N_{\mathrm{disc}} = 600$ to fall below `3,500`. After eviction, **every surviving key must be left-multiplied by inverse RoPE rotation $\mathbf{R}(-N_{\mathrm{disc}})$** (via `llama_memory_seq_add(..., -N_disc)`), exploiting orthogonal rotation invariance to preserve exact relative distances:

$$
\begin{aligned}
\bigl\langle \mathbf{R}(m - N_{\mathrm{disc}})\mathbf{q},\; \mathbf{R}(n - N_{\mathrm{disc}})\mathbf{k} \bigr\rangle
&= \mathbf{q}^\top \mathbf{R}(m - N_{\mathrm{disc}})^\top \mathbf{R}(n - N_{\mathrm{disc}})\,\mathbf{k} \\
&= \mathbf{q}^\top \mathbf{R}(n - m)\,\mathbf{k} = \bigl\langle \mathbf{R}(m)\mathbf{q},\; \mathbf{R}(n)\mathbf{k} \bigr\rangle
\end{aligned} \tag{22-17}
$$

Here, $\mathbf{q}$ and $\mathbf{k}$ denote query and key vectors, $m$ and $n$ are pre-eviction positions, $N_{\mathrm{disc}}$ is the evicted token count, and $\mathbf{R}(\cdot)$ represents the orthogonal RoPE rotation matrix. Shifting KV slots in memory without applying inverse rotation inverts relative distances and scrambles attention within tens of seconds.

![Figure 22-10: llama.cpp-omni three-thread asynchronous pipeline Gantt chart and 4000/3500 dual-watermark sliding KV with RoPE shift](../figures_en/fig127_concept_llamacpp_omni_sliding_kv.png)

*Figure 22-10 (left) traces the three-thread `LLM / Talker / Token2Wav` asynchronous pipeline compressing steady-state beat latency from `490 ms` serial to `240 ms`; (right) illustrates high-watermark (`4,000`) eviction while pinning Sink anchors and applying inverse RoPE shifts via `llama_memory_seq_add`.*

![Figure 22-11: Edge omni-modal RAM and latency landscape alongside llama.cpp-omni 4000/3500 dual-watermark sliding-window KV sawtooth](../figures_en/fig64_ch12_edge_llamacpp_ram_latency.png)

*Figure 22-11 (left) maps models against the `4 GiB` phone ceiling (`T-Mimi 65.5 MiB`, `Pocket-TTS 0.25 GiB`, `Gemma 3n/4 2.2–3.1 GiB`) and `16 GiB` desktop line (`~9.8–10.6 GiB` for 9B edge full-duplex); (right) contrasts runaway OOM against the bounded `4000 → 3500` sawtooth.*

<a name="sec-22-5-3"></a>

### 22.5.3 Interactive Micro-Simulator Workbenches: Lab 6 and Sim 19

Both offline bilingual workbenches below are bundled with the repository so you can verify VRAM walls, vocoder buzz, and the `200 ms` latency budget directly in your browser:

1. **Lab 6 ([lab06_quantization_vram_spatial.html](../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en))**: Opens on **`TAB 6A`** (Three-Subsystem Heterogeneous Quantization, VRAM, and Heavy-Tail Kurtosis $\kappa$). Click **"Example A · INT4 vocoder and simulated buzz (6A)"** to hear metallic buzz directly, toggle kurtosis presets `α=1 Gaussian (κ≈3)`, `α=7 Heavy-Tail (Fig 87)`, and `α=12 Extreme (κ≈77)`, and switch across four edge-cloud presets (`KittenTTS 2`, `TensorRT-Edge-LLM`, `SGLang-Omni v0.3.0`, and `MediaTek NeuroPilot`). Switch to `TAB 6B` to explore 4-channel FOA spatial audio.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab06_quantization_vram_spatial.html?embed=1&amp;lang=en" data-sim-title="Lab 6 Interactive Micro-Simulator: Three-Subsystem Heterogeneous Quantization, VRAM, and Heavy-Tail Kurtosis">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 6 Three-Subsystem Heterogeneous Quantization, VRAM, and Heavy-Tail Kurtosis (default TAB 6A)
      <span class="sim-embed-sub">Click "Example A · INT4 vocoder and simulated buzz (6A)" to audition collapse, then toggle kurtosis κ and four edge-cloud presets live</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en" target="_blank" rel="noopener">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

2. **Sim 19 ([sim19_serving_rl_step_sandbox.html](../assets/readme/lab/sim19_serving_rl_step_sandbox.html?lang=en))**: Opens on the **Serving** module with four one-click presets—**`Preset 1: Low-Latency 188 ms + FP8-E4M3`**, **`Preset 2: Case-06 Exact 200 ms Closure`** (matching this chapter's Case-06), **`Preset 3: High Concurrency B=96 + W4A16-AWQ`**, and **`Preset 4: BF16 + B=72 Hits 80 GiB VRAM Wall`**—plus 7-stage latency sliders, precision selectors (`BF16` / `FP8-E4M3` / `W4A16-AWQ` / `Naive-INT4`), outlier and concurrency sliders, and two counterexamples: **`Counterexample A: 7-Stage Overload 268 ms (Breaches 200 ms)`** and **`Counterexample B: Naive-INT4 + 6% Outliers (Dead-Zone Collapse)`** (the second tab hosts the Vol.4 GRPO composite-judge sandbox).

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim19_serving_rl_step_sandbox.html?embed=1&amp;lang=en" data-sim-title="Sim 19 Interactive Micro-Simulator: 200 ms Serving Latency Budget and Outlier Quantization Sandbox">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim 19 200 ms Serving Latency Budget, Outlier Quantization, and VRAM Wall Sandbox
      <span class="sim-embed-sub">Switch between Case-06 200 ms closure, B=96 W4A16 protection, and BF16 B=72 VRAM wall presets, or drag all 7 latency and outlier sliders</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/sim19_serving_rl_step_sandbox.html?lang=en" target="_blank" rel="noopener">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a name="sec-22-6"></a>

## 22.6 Failure Boundary Summary, Kernel Reproducibility Playbook, and Core Exercises

<a name="sec-22-6-1"></a>

### 22.6.1 Quick Reference of Falsifiable Failure Boundaries

| Core Mechanism | One-Sentence Falsifiable Failure Boundary | Engineering Remediation or Fallback |
|---|---|---|
| **Mean `RTF` or WAV-Header `TTFB`** | Mean `RTF = 0.91` still triggers a 3-chunk snowball after one spike; a 44 B WAV header hides `204 ms` silence | Measure playable PCM `TTFA`, target `RTF <= 0.70`, and gate on $\mathrm{Goodput}_{\mathrm{SLO}}$ |
| **Forcing Native FP8 / `cu130` on `sm_80`** | Ampere `A800/A100` lacks native FP8 Tensor Cores, causing dequant slowdowns or wheel ABI crashes | Use `BF16` or `W4A16/W8A16 Marlin` on `sm_80`, `FP8` on `sm_89/90`, and `NVFP4` on `sm_120` |
| **Stateless Audio Encoder Slicing** | Stateless `200 ms` hard slicing degrades WER from `4.8%` to `13.6%` | Pin an `18.0 MiB/stream` causal-conv and sliding-window ring pool (`0.56 GiB` @ 32 streams) |
| **Hashing Float Hidden Tensors** | `1e-6` resampling/STFT float drift collapses audio Prefix Cache hit rate to `0%` | Canonicalize ingress to deterministic `int16` PCM and chain `BLAKE3 / SHA-256` block hashes |
| **Rolling Back DeltaNet Without Snapshots** | Non-invertible forget decay forces a `4.8 s` full recompute on a 60-min call barge-in | Save 8 ring snapshots every `500 ms` (`96.0 MiB/stream`, `3.00 GiB` @ 32); 5-step rollback `< 15 ms` |
| **Speculation in Compute-Bound Regime** | Past concurrency $M^*$ or below $\bar{\alpha}_{\mathrm{acc}} < 0.4$, extra verification FLOPs hurt throughput | Gate speculation dynamically on batch size and acceptance; pair audio codes with ASG grouping |
| **Blanket Per-Tensor INT4 Across Stack** | Drives `> 2.8 kHz` sibilant zero-out to `93.2%` and excites `Snake` metallic vocoder buzz | Enforce three-subsystem heterogeneous precision + all four §22.4.2 mandatory probe gates |
| **Sliding Eviction Without RoPE Shift** | Unshifted surviving keys invert relative distances and scramble edge output after `40 s` | Always pair eviction with `llama_memory_seq_add(..., -N_disc)` inverse rotation (Eq. `22-17`) |

<a name="sec-22-6-2"></a>

### 22.6.2 Zero-GPU Kernel and Micro-Toy Reproducibility Playbook and Exercises (E22-01 to E22-08)

> **One-Line CPU Verification (Runs in Seconds and Matches Every Chapter Number)**:
>
> ```bash
> # 1. Run G30 (online Softmax exact 30 + all -inf guard), G31 (prefix hash / Chunked Prefill / DeltaNet rollback), G32 (lossless speculative sampling)
> .venv/bin/python -c "import json; from codes.kernels import g30_flash_online_softmax as g30, g31_paged_prefix_async_prefill as g31, g32_speculative_exact_sample as g32; print(json.dumps([g30.run_demo(), g31.run_demo(), g32.run_demo()], indent=2))"
>
> # 2. Run Toy 10 (sibilant per-tensor INT4 93.2% zero-out vs FP32 tail +40.5 dB) and Toy 18 (DeltaNet 8-snapshot 96 MiB/stream vs no-snapshot zombie echo)
> .venv/bin/python codes/toys/toy10_int4_vocoder_buzz.py --verify && .venv/bin/python codes/toys/toy10_int4_vocoder_buzz.py --break per_tensor_int4
> .venv/bin/python codes/toys/toy18_deltanet_rollback_and_transport.py --verify && .venv/bin/python codes/toys/toy18_deltanet_rollback_and_transport.py --break no_snapshot
> ```
>
> Complete step-by-step solutions and non-circular verification assertions are published separately in Vol.7 standalone workbook `ex22`.

<div id="q-e22-01"></div>

1. **`E22-01` (`A800 sm_80` vs `H100` Roofline Ridge and Dual-Wall Caps)**: Using Eqs. `(22-1)`–`(22-3)`, compute arithmetic intensity and utilization on `1×A800-80GB` (`312 TFLOPS / 2.039 TB/s` BF16) and `H100 SXM` at $M = 1, 32, 256$, and identify the binding wall for `30B-A3B MoE` under `A800 W4A16 Marlin`.

<div id="q-e22-02"></div>

2. **`E22-02` (Latency Snowball and `Goodput_SLO`)**: Given eight `80 ms` chunks taking `[65, 70, 155, 62, 60, 58, 60, 60] ms`, calculate mean `RTF`, per-chunk lateness past playback deadline, and the minimum extra client jitter buffer required to achieve zero stalls.

<div id="q-e22-03"></div>

3. **`E22-03` (`E → P → D` Hidden Bandwidth Wall and `VoxServe` Partitioning)**: Use Eq. `(22-5)` to compute cross-pool hidden-state bandwidth for `64` streams at `25 Hz`, $d_{\mathrm{think}} = 3584$, BF16; then explain via Eq. `(22-6)` why an imbalanced `116/16 SM` split degrades full-GPU throughput.

<div id="q-e22-04"></div>

4. **`E22-04` (`G30` Safe Online Softmax and Empty-Row Protection)**: Hand-compute the `block_size = 2` online Softmax recurrence table for $\mathbf{s} = [0, \ln 2, \ln 2, \ln 8]$ and $\mathbf{v} = [12, 24, 36, 48]$, and explain how [`g30_flash_online_softmax.py`](../codes/kernels/g30_flash_online_softmax.py) eliminates `RuntimeWarning` on all-`-inf` masked rows.

<div id="q-e22-05"></div>

5. **`E22-05` (`G31` `96.00 GiB` Full-GQA vs `3.00 GiB` DeltaNet Snapshot Accounting)**: Verify via Eq. `(22-8)` that `32L, n_kv=8, d_k=128, FP8` over `49,152 tok` equals exactly `3.000 GiB` per stream; confirm why 8 snapshots of `24L DeltaNet, H=16, d=128, BF16` equal `96.00 MiB/stream` (`3.00 GiB` @ 32), and recompute the total in `FP32`.

<div id="q-e22-06"></div>

6. **`E22-06` (`G32` Exact Speculative Decoding Proof and Break-Even Acceptance)**: For $p = [0.6, 0.2, 0.2]$ and $q = [0.3, 0.5, 0.2]$, compute $\alpha(x)$, $\bar{\alpha}_{\mathrm{acc}}$, and $p_{\mathrm{res}}$ to verify Eq. `(22-10)`; then find the minimum acceptance rate satisfying $S_{\mathrm{spec}} > 1$ when $\gamma = 4$ and $\gamma_{\mathrm{cost}} = 0.15$.

<div id="q-e22-07"></div>

7. **`E22-07` (Three-Subsystem Heterogeneous Quantization and Four Probes)**: Explain via Eqs. `(22-12)` and `(22-14)` why real speech ($\mathrm{CF} = 16\ \mathrm{dB}$) and `Snake` ($\alpha_{\mathrm{snk}} = 5$) break under per-tensor INT4, and compare high-band SQNR across `toy10`'s three quantization tiers.

<div id="q-e22-08"></div>

8. **`E22-08` (Six Edge Toolchains and RoPE Shift Invariance)**: Select edge deployment toolchains and per-subsystem precision mixes for an `8 GiB` unified-memory laptop and a flagship Android smartphone, and prove via Eq. `(22-17)` why shifting surviving keys by $-N_{\mathrm{disc}} = -600$ preserves exact attention scores.

> **Vol.3 Closing Handoff → Vol.4 (Pretraining, Post-Training, and Audio Reinforcement Learning)**: Vol.3 has now closed the complete real-time interactive engineering loop—from pluggable streaming vocal interfaces, acoustic physics, and weak-network transport, through full-duplex architectures and enterprise voice agents, down to disaggregated cloud-edge serving and millisecond rollback. Starting in Vol.4 Chapter 23, we open the training stack: million-hour multimodal data engineering, omni-modal pretraining, preference alignment, and audio reinforcement learning.

---

## Further Reading and Primary References

1. **Roofline Modeling, FlashAttention, and Serving Foundations**: Williams, S., Waterman, A., & Patterson, D. (2009), *Roofline: An Insightful Visual Performance Model for Multicore Architectures* (CACM); Dao, T. et al. (2022/2023), *FlashAttention & FlashAttention-2*; Kwon, W. et al. (2023), *PagedAttention (vLLM)* (`arXiv:2309.06180`); Zheng, L. et al. (2024), *RadixAttention (SGLang)* (`arXiv:2312.07104`); Kamahori, K. et al. (2026), *VoxServe: Streaming-Centric Serving System for Speech Language Models* (`arXiv:2602.00269`).
2. **Speculative Decoding and Hybrid Linear-Attention Rollback**: Leviathan, Y. et al. (2023), *Fast Inference from Transformers via Speculative Decoding* (ICML 2023); Chen, C. et al. (2023), *Accelerating Large Language Model Decoding with Speculative Sampling*; Yanuka, M. et al. (2025), *PCG Speculative Decoding in Speech* (`arXiv:2511.13732`); Bian, Y. et al. (2026), *Speculative Listening* (`arXiv:2611.06982`); Zhang, S. et al. (2026), *EAGLE-ASR* (`arXiv:2610.13506`); Yang, S. et al. (2025), *Gated Delta Networks* (`arXiv:2412.06464`).
3. **Three-Subsystem Heterogeneous Quantization, Smoothing, and Vocoder Protection**: Lee, S.-g. et al. (2023), *BigVGAN* (`arXiv:2206.04658`); Wu, H. et al. (Meta, 2026), *T-Mimi* (`arXiv:2601.20094`); Ding, S. et al. (2022), *4-Bit Conformer QAT* (`arXiv:2203.15952`); Söhler, A. et al. (2025), *Quantizing Whisper-small* (`arXiv:2511.08093`); Geng, M. et al. (2026), *Qwen2-Audio Quantization Case Study* (`arXiv:2609.26823`); Ashkboos, S. et al. (2024), *QuaRot* (`arXiv:2404.00456`); Liu, Z. et al. (2024/2025), *KIVI* (`arXiv:2402.02750`) & *SpinQuant* (`arXiv:2405.16406`).
4. **Few-Step Flow Distillation and Dynamic Long-Audio Pruning**: Frans, K. et al. (2024), *Shortcut Models* (`arXiv:2410.12557`); Geng, Z. et al. (2025), *MeanFlow* (`arXiv:2505.13447`); Wang, W. et al. (2025), *IntMeanFlow* (`arXiv:2510.07979`); Boffi, N. M. et al. (2025), *LSD* (`arXiv:2505.18825`); Rouard, S. et al. (2025), *CALM & Pocket-TTS* (`arXiv:2509.06926`); Park, K. et al. (2026), *Triage* (`arXiv:2609.38878`); Sajid, S. et al. (2026), *AudioTETRIS* (`arXiv:2610.13600`); Huang, H.-Y. et al. (2026), *SPAR-K* (`arXiv:2603.09215`); Wang, Y. et al. (2026), *AudioKV* (`arXiv:2604.06694`).
5. **Representative Omni-Modal Models and Edge Runtimes**: Qwen Team (2025–2026), *Qwen2.5-Omni* (`arXiv:2503.20215`), *Qwen3-Omni* (`arXiv:2509.17765`) & *Qwen3-TTS* (`arXiv:2601.15621`); Google DeepMind (2026), *Gemma 4 Technical Report* (`arXiv:2607.02770`); OpenBMB (2026), *MiniCPM-o 4.5* (`arXiv:2604.27393`) & `llama.cpp-omni`.
