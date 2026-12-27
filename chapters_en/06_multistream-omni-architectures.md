# Chapter 6: Multi-Stream Autoregressive & Unified Omni-Modal Backbone Architectures

🌐 [简体中文](../chapters/06_multistream-omni-architectures.md) ｜ **English**

> **Estimated Reading Time**: ~48 minutes (~20 minutes for the core track) | **Prerequisites**: [Chapter 0](00_math-foundations.md) (GQA, KV cache, 1D RoPE), [Chapter 3](03_neural-codecs-tokenizers.md) (multi-layer RVQ and causal vocoders), and Chapters 4–5 fundamentals.
>
> **Skip-to-Audio-Delta (Fast Track for LLM Engineers)**
>
> - **Safe to skim (isomorphic to text LLMs)**: Standard Top-$k$ MoE routing mechanics, baseline GQA, and cross-entropy autoregressive training loops.
> - **Genuinely new omni-modal engineering barriers in this chapter**:
>   - A four-axis first-principles showdown between **Native Early Fusion / Interleaved Attention** and **Adapter Bridging** (opening section).
>   - The **impossible triangle** of multi-layer RVQ scheduling—sequence steps, intra-frame causality, and first-frame latency—solved via Delay Pattern, RQ-Transformer, and 5L MTP (§6.1).
>   - **Unified-vocabulary Softmax competition (the voice tax)** versus **Thinker–Talker dual-brain decoupling** (§6.2–§6.3).
>   - **3D TMRoPE physical wall-clock alignment** (eliminating audio-visual index drift) and **3:1 Gated DeltaNet hybrid backbones** (capping 256k long-dialogue VRAM, §6.3–§6.4).

Picture a live audio-visual conversation. The camera streams two video frames per second, the microphone streams dozens of acoustic tokens per second, and human speech flows at just three to four text tokens per second. The model must watch, listen, and reply within two or three hundred milliseconds—without sacrificing its mathematical or coding ability just to learn how to speak.

The first five chapters assembled every single-module building block: Chapters 2–3 compressed waveforms into continuous features and multi-layer Residual Vector Quantization (RVQ) codebooks, [Chapter 4](04_asr-translation-speaker.md) mastered single-stream listening, and [Chapter 5](05_tts-speech-generation.md) mastered single-stream speaking. This chapter merges listening and speaking into one unified brain. We begin with a first-principles showdown between native early fusion and adapter bridging, then tackle multi-stream scheduling (§6.1), single-stream vocabulary contention (§6.2), dual-brain decoupling and 3D wall-clocks (§6.3), sparse MoE and constant-memory linear recurrence (§6.4), and commercial/open selection with single-GPU VRAM math (§6.5–§6.6). Full 268-repo licenses, commercial pricing, and sunset logs live in [`ecosystem.html#tab-sota`](../site_en/ecosystem.html#tab-sota) and [`HB-02 §2`](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md#sec-2).

---

<a name="sec-6-0"></a>

## 6.0 First-Principles Showdown: Native Early Fusion / Interleaved Attention vs. Adapter Bridging (Encoder–Projector–LLM)

Before wiring a multi-stream backbone, an omni-modal architect faces one foundational fork. **Should a single early-fusion backbone ingest interleaved audio, vision, and text streams directly from Layer 1 (such as Chameleon and Gemma 4 12B Unified)? Or should dedicated encoders and lightweight projectors bridge into a mature text LLM (such as Qwen3-Omni, MiniCPM-o 4.5, and Gemma 4 E2B/E4B)?** This is not an aesthetic debate; four first-principles constraints govern the tradeoff:

1. **Modality Gradient Impedance Mismatch**: Audio arrives at far higher frame rates than text, with completely different gradient magnitudes and local autocorrelation across continuous spectrograms or high-frequency residual codebooks. Injecting raw acoustic gradients straight into shared Layer-1 weights triggers attention-logit explosion and vocabulary drift, demanding `QK-Norm`, `z-loss`, and cross-modal gradient balancing (§6.2.4). Adapter bridging uses dedicated encoders and downsampling projectors as an acoustic shock absorber, filtering noise and compressing frame rates to `6.25–12.5 Hz` for stable convergence.
2. **Pretraining Sample Efficiency & Forgetting Cost**: Adapter bridging stands directly on trillion-token text LLMs. It converges with hundreds of thousands to a million hours of alignment audio, supports staged backbone freezing, and keeps the voice tax minimal through dual-brain isolation. Native early fusion requires massive interleaved audio-vision-text pretraining from the very start, raising cold-start compute by an order of magnitude and risking severe coding or math regressions without heavy text replay.
3. **Low-Level Cross-Modal Attention Ceiling**: Adapter bridging compresses sound and images into high-level semantic vectors before entering the LLM. Fine-grained shallow cues—millisecond lip-plosive alignment or spatial separation of overlapping speakers—suffer irreversible bottleneck loss inside the projector. Native early fusion lets audio, visual, and text patches attend to each other inside the same matrix from Layer 1, offering a higher theoretical ceiling on tight synchronization and subtle paralinguistic conflict.
4. **Modular Hot-Swapping & Heterogeneous Quantization**: Adapter bridging and dual-brain decoupling let teams upgrade front-ends or vocoders independently (swapping Whisper for native AuT, or DiT for Code2Wav) without retraining the reasoning brain. At serving time, engineers can apply **heterogeneous quantization**—keeping sensitive acoustic front-ends and the Talker in BF16/FP16 while running the massive Thinker in `W4A16` or `FP8`. Native early fusion couples every modality inside shared weights, where low-bit quantization error resonates across modalities and module upgrades ripple through the whole stack.

| Decision Axis | Native Early Fusion / Interleaved Attention | Adapter Bridging (Encoder–Projector–LLM / Dual-Brain) |
|---|---|---|
| **Representative Systems** | Chameleon, `Gemma 4 12B Unified` | Qwen3/3.5-Omni, MiniCPM-o 4.5, `Gemma 4 E2B/E4B` |
| **Gradient Stability** | Severe modality impedance mismatch; requires `QK-Norm` + `z-loss` | Encoders and projectors buffer gradients naturally for smooth convergence |
| **Sample Efficiency & Voice Tax** | Needs early massive mixed pretraining + heavy text replay; high cost | Reuses mature text backbones; converges at 100k-hour scale with low voice tax |
| **Shallow Cross-Modal Ceiling** | Full cross-modal attention from Layer 1; higher fine-grained AV ceiling | Front-end bottleneck compresses low-level cues; relies on high-fidelity bypasses |
| **Maintenance & Hetero Quant** | Tightly coupled weights; quantization noise propagates across modalities | Hot-swappable modules; supports BF16 front-end + W4A16/FP8 backbone serving |

With that fork drawn clearly, we follow the engineering arc step by step: multi-codebook scheduling (§6.1), single-stream vocabulary contention (§6.2), dual-brain decoupling and 3D clocks (§6.3), and sparse MoE plus hybrid linear attention (§6.4).

---

<a name="sec-6-1"></a>

## 6.1 Multi-Stream Autoregressive Factorization: Flatten, Parallel, Delay Pattern & RQ-Transformer

After Chapter 3's RVQ encoding, every audio frame is a stacked chord of $Q$ codebook layers—like a $Q$-piece chamber ensemble where the lead player (`CB1`) lays down the semantic and pitch skeleton while `CB2..CBQ` fill in harmonic overtones. For $D$ seconds of audio at frame rate $f_r$, we write the $T_a \times Q$ discrete grid as $\mathbf{C} = (c_{t,q})$ with layer vocabulary $V_q$ (using 1-based `CB1..CBQ` and logical axis `(B, T_a, Q)`; transpose the last two axes when interfacing with EnCodec/Mimi `(B, Q, T_a)`):

$$
c_{t,q} \in \{1,\dots,V_q\} \quad (t = 1,\dots,T_a,\; q = 1,\dots,Q), \qquad T_a = \lfloor f_r D \rfloor \tag{6-1}
$$

Here $c_{t,q}$ denotes the discrete speech code at frame $t$ and layer $q$, $V_q$ is that layer's vocabulary size, and $T_a$ is the total frame count set by frame rate $f_r$ and duration $D$. MusicGen (`arXiv:2306.05284`) unifies single-stage multi-codebook layouts through a **pattern map** $\mathcal{P}$: at each autoregressive step $s \in \{1,\dots,S\}$, $\mathcal{P}(s)$ specifies the subset of $(t,q)$ coordinates predicted in parallel:

$$
\begin{aligned}
P(\mathbf{C}) = \prod_{s=1}^{S} \prod_{(t,q)\in\mathcal{P}(s)}
  P_{\theta}\!\left(c_{t,q} \;\middle|\; \mathbf{C}_{\mathcal{P}(<s)}\right)
\end{aligned} \tag{6-2}
$$

Here $\mathcal{P}(s)$ denotes the coordinate subset emitted jointly at step $s$, $\mathbf{C}_{\mathcal{P}(<s)}$ holds all previously emitted tokens, and $\theta$ represents the autoregressive parameters.

<a name="sec-6-1-1"></a>

### 6.1.1 Physical Intuition: The Impossible Triangle of Steps, Intra-Frame Coupling & First-Frame Latency

Following the $Q$-piece ensemble analogy, the four classic layouts trade off along a crisp triangle:

- **Flatten**: The $Q$ players perform one note at a time in sequence. Pitch and harmony stay airtight, but sequence length multiplies by $Q$ and quadratic self-attention explodes by $Q^2$.
- **Parallel**: All $Q$ players wear earplugs and play simultaneously. Step count is minimal, but blind independence causes mismatched overtones.
- **Delay Pattern**: Player $q$ enters $q - 1$ beats after the lead. Every layer hears all coarser layers of the same frame while adding only $Q - 1$ tail steps, at the cost of waiting $Q - 1$ extra beats for the first complete chord.
- **RQ-Transformer**: A large temporal conductor sets each beat's state, then a tiny high-speed depth ladder chains `CB1→CBQ` within that beat—preserving short global length and low first-frame delay.

<a name="sec-6-1-2"></a>

### 6.1.2 Minimal Hand-Worked Example: $T_a=4,\ Q=4$ Staircase Grid & Visual Map

Take $T_a=4$ frames and $Q=4$ codebooks (`12.5 Hz`, `80 ms/frame`). Flatten takes `4 × 4 = 16` steps, Parallel takes `4` steps, and linear delay $\Delta_q = q - 1 \in \{0,1,2,3\}$ takes `4 + 3 = 7` steps. At each step, the four prior embeddings in column 2 sum elementwise into one $d_{\mathrm{llm}}$-dimensional backbone vector, and four parallel heads predict frame $t = s - \Delta_q$ (`—` marks `<PAD>`):

| Step $s$ | Input Sum $\mathbf{x}_s^{\mathrm{in}}$ (4-way sum) | `CB1` ($\Delta_1=0$) | `CB2` ($\Delta_2=1$) | `CB3` ($\Delta_3=2$) | `CB4` ($\Delta_4=3$) | Complete Frame Ready |
|---|---|---|---|---|---|---|
| $s=1$ | $(\mathrm{BOS}, \mathrm{PAD}, \mathrm{PAD}, \mathrm{PAD})$ | $t=1$ | — | — | — | None |
| $s=2$ | $(c_{1,1}, \mathrm{BOS}, \mathrm{PAD}, \mathrm{PAD})$ | $t=2$ | $t=1$ | — | — | None |
| $s=3$ | $(c_{2,1}, c_{1,2}, \mathrm{BOS}, \mathrm{PAD})$ | $t=3$ | $t=2$ | $t=1$ | — | None |
| $s=4$ | $(c_{3,1}, c_{2,2}, c_{1,3}, \mathrm{BOS})$ | $t=4$ | $t=3$ | $t=2$ | $t=1$ | **`t=1` ready** |
| $s=5$ | $(c_{4,1}, c_{3,2}, c_{2,3}, c_{1,4})$ | — | $t=4$ | $t=3$ | $t=2$ | $t=2$ ready |
| $s=6$ | $(\mathrm{PAD}, c_{4,2}, c_{3,3}, c_{2,4})$ | — | — | $t=4$ | $t=3$ | $t=3$ ready |
| $s=7$ | $(\mathrm{PAD}, \mathrm{PAD}, c_{4,3}, c_{3,4})$ | — | — | — | $t=4$ | $t=4$ ready |

![Figure 6-SVG-1: Multi-codebook scheduling—4×4 Delay Pattern staircase alignment versus Thinker–Talker dual-brain decoupling](../figures_en/svg/svg_ch06_multistream_delay.svg)

Figure 6-SVG-1 shows the 4-row staircase right-shift on the left (the bottom-left dashed triangle marks the $Q-1=3$ frame startup wait until step 4 completes frame 1) and previews §6.3's Thinker–Talker decoupling on the right, where a one-way feature bypass isolates acoustic gradients. Figure 101 then overlays Flatten, Parallel, Delay, and RQ-Transformer on the same 4-frame grid.

![Figure 101: Topology comparison of Flatten, Parallel, Delay Pattern, and RQ-Transformer on a 1-based CB1..CB4 4-frame grid](../figures_en/fig101_concept_four_ar_patterns.png)

In Figure 101, Flatten stretches length to 16 steps (`16×` attention), Parallel cuts length to 4 steps at the expense of intra-frame causality, Delay restores diagonal causality (red arrows) while pushing frame 1 to the green dashed line at $s=4$, and RQ-Transformer chains `CB1→CB4` inside each beat via a depth ladder.

<a name="sec-6-1-3"></a>

### 6.1.3 Causality Conditions, RQ Factorization & Bandwidth Bottlenecks

#### 1. Flatten Complexity & Generalized Delay Pattern

Flatten unrolls every frame and layer into a chain of length $S_{\mathrm{flat}} = Q T_a$, inflating causal lower-triangular self-attention entries quadratically in $Q$:

$$
\begin{aligned}
P_{\mathrm{flat}}(\mathbf{C})
  &= \prod_{t=1}^{T_a} \prod_{q=1}^{Q}
     P_{\theta}\!\left(c_{t,q} \;\middle|\; \mathbf{C}_{<t},\, c_{t,1:q-1}\right), \\
N_{\mathrm{attn}}^{\mathrm{flat}}
  &= \frac{Q T_a(Q T_a + 1)}{2}
\end{aligned} \tag{6-3}
$$

Here $Q$ is the number of codebook layers, $T_a$ is total audio frame count, and $N_{\mathrm{attn}}^{\mathrm{flat}}$ counts all lower-triangular causal attention entries after flattening.

<details data-pdf-mode="open-compact">
<summary>Proof Drawer: Irreducible Mutual-Information Floor of Parallel Independence (Eq. 6-4; E06-03)</summary>

Approximating a coupled joint distribution $P(c_{t,1}, c_{t,2})$ with an independent product $Q_1(c_{t,1})Q_2(c_{t,2})$ incurs an irreducible KL penalty equal to their mutual information—much like picking left and right shoes blindfolded mismatches half the pairs:

$$
\begin{aligned}
&D_{\mathrm{KL}}\!\left(P(c_{t,1},c_{t,2}) \,\|\, Q_1(c_{t,1})Q_2(c_{t,2})\right) \\
&\quad = \sum_{c_1, c_2} P(c_1,c_2)
  \log \left[\frac{P(c_1,c_2)}{P(c_1)P(c_2)}
  \cdot \frac{P(c_1)}{Q_1(c_1)} \cdot \frac{P(c_2)}{Q_2(c_2)}\right] \\
&\quad = I(c_{t,1};\, c_{t,2})
  + D_{\mathrm{KL}}\!\left(P(c_{t,1}) \,\|\, Q_1(c_{t,1})\right) \\
&\qquad + D_{\mathrm{KL}}\!\left(P(c_{t,2}) \,\|\, Q_2(c_{t,2})\right)
  \ge I(c_{t,1};\, c_{t,2})
\end{aligned} \tag{6-4}
$$

In `E06-03`'s $2\times 2$ coupled table (`0.45` matched, `0.05` mismatched), the best independent parallel head worsens perplexity from `2.77` to `4.00`, leaking `5×` higher harmonic mismatch probability.

</details>

Assigning each codebook $q$ a non-negative delay $\Delta_q$ emits $(t,q)$ at step $s = t + \Delta_q$. Total steps and first-frame completion latency follow directly (frame 1 runs from step 1 to step $1 + \max_q \Delta_q$, hence the `+1` in the numerator):

$$
\begin{aligned}
S_{\mathrm{delay}} &= T_a + \max_{1 \le q \le Q}\Delta_q, \\
L_{\mathrm{delay}} &= \frac{1 + \max_{1 \le q \le Q}\Delta_q}{f_r}
\end{aligned} \tag{6-5}
$$

Here $\Delta_q$ is the non-negative step offset of layer $q$, $S_{\mathrm{delay}}$ is total step count, and $L_{\mathrm{delay}}$ is theoretical first-frame completion latency across all $Q$ layers. Ensuring that finer layer $c_{t,q}$ sees every coarser layer $c_{t,q'}$ ($q' < q$) of the same frame holds if and only if delays strictly increase (gaps $\ge 2$ also grant lookahead into future coarse tokens):

$$
\Delta_{q'} < \Delta_q \quad \forall\, 1 \le q' < q \le Q \tag{6-6}
$$

Here every coarser layer index $q' < q$ receives a strictly smaller offset $\Delta_{q'} < \Delta_q$, locking intra-frame coarse-to-fine causality. The minimal integer solution is MusicGen's linear delay $\Delta_q = q - 1$. At each step, the $Q$ embeddings $\mathbf{E}_q(c_{s-q,q})$ from the prior step sum into $\mathbf{x}_s^{\mathrm{in}} \in \mathbb{R}^{d_{\mathrm{llm}}}$, and $Q$ heads predict $c_{s-q+1,q}$ in parallel:

$$
\begin{aligned}
P_{\mathrm{delay}}(\mathbf{C})
  &= \prod_{s=1}^{T_a + Q - 1} \prod_{q=1}^{Q}
     P_{\theta}\!\left(c_{s-q+1,\,q} \;\middle|\; \mathbf{C}_{\mathcal{P}(<s)}\right), \\
\mathbf{x}_s^{\mathrm{in}}
  &= \sum_{q=1}^{Q} \mathbf{E}_q\!\left(c_{s-q,\,q}\right)
     \in \mathbb{R}^{d_{\mathrm{llm}}}
\end{aligned} \tag{6-7}
$$

Here $\mathbf{E}_q(\cdot)$ is the embedding table of codebook $q$ and $\mathbf{x}_s^{\mathrm{in}}$ is the elementwise-summed backbone input at step $s$. **Quick integer sanity check**: Take `8 s` of audio at `12.5 Hz` (`80 ms/frame`, `100` frames) with $Q = 8$ codebooks (`E06-01`). Flatten demands `100 × 8 = 800` steps. Linear delay needs just `100 + 7 = 107` steps—cutting sequence length by nearly `8×` and attention work to `1.8%`—but forces a `(1 + 7) × 80 = 640 ms` wait for the first complete frame, shattering the `300 ms` live-conversation ceiling.

#### 2. RQ-Transformer (Temporal–Depth Hierarchy)

To pull that `640 ms` startup back inside real-time limits, **Moshi** (`arXiv:2410.00037`; full-duplex state machine in Chapter 9) sums 17 streams per beat (previous inner-monologue text $W_{t-1}$, 8 system codebooks, and 8 user codebooks) into a 7B temporal backbone to obtain $\mathbf{h}_t$. A lightweight 6-layer Depth Transformer ($d_{\mathrm{dep}}=1024$, reset every frame with zero cross-frame KV) then chains `CB1→CB8` within the same beat, using only a fixed acoustic delay $\Delta_{\mathrm{ac}} \in \{1, 2\}$ frames on residual layers ($\tilde{c}_{t,q}=c_{t-\Delta_{\mathrm{ac}},q}$ for $q \ge 2$):

$$
\begin{aligned}
\mathbf{e}_t^{\mathrm{in}}
  &= \mathbf{E}_{\mathrm{txt}}(W_{t-1})
     + \sum_{q=1}^{Q} \mathbf{E}_q^{(\mathrm{sys})}\!
       \left(\tilde{c}_{t-1,q}^{(\mathrm{sys})}\right) \\
  &\quad + \sum_{q=1}^{Q} \mathbf{E}_q^{(\mathrm{usr})}\!
       \left(\tilde{c}_{t-1,q}^{(\mathrm{usr})}\right), \\
\mathbf{h}_t &= \mathrm{TempTransformer}\!\left(\mathbf{e}_{1:t}^{\mathrm{in}}\right)
\end{aligned} \tag{6-8}
$$

Here $\mathbf{E}_{\mathrm{txt}}$, $\mathbf{E}_q^{(\mathrm{sys})}$, and $\mathbf{E}_q^{(\mathrm{usr})}$ are the inner-monologue, system-speech, and user-audio embedding tables, and $\mathbf{h}_t$ is the temporal backbone state at beat $t$.

$$
\begin{aligned}
P\!\left(W_t, \tilde{\mathbf{c}}_t^{(\mathrm{sys})} \;\middle|\; \mathbf{h}_t\right)
  &= P_{\mathrm{temp}}\!\left(W_t \;\middle|\; \mathbf{h}_t\right) \\
  &\quad \cdot \prod_{q=1}^{Q} P_{\mathrm{dep}}^{(q)}\!
     \left(\tilde{c}_{t,q}^{(\mathrm{sys})} \;\middle|\; \mathbf{h}_t,\, W_t,\, \tilde{c}_{t,1:q-1}^{(\mathrm{sys})}\right)
\end{aligned} \tag{6-9}
$$

Here $P_{\mathrm{temp}}$ emits the current inner-monologue text token $W_t$, while the depth sub-network $P_{\mathrm{dep}}^{(q)}$ predicts system residual codebooks $\tilde{c}_{t,q}^{(\mathrm{sys})}$ sequentially within the same beat.

$$
L_{\mathrm{RQ}} = \frac{1 + \Delta_{\mathrm{ac}}}{f_r} \tag{6-10}
$$

Here $\Delta_{\mathrm{ac}}$ is the acoustic residual frame offset relative to the semantic stream, $f_r$ is codec frame rate, and $L_{\mathrm{RQ}}$ is complete first-frame playback latency.

**Quick integer sanity check**: At `12.5 Hz` (`80 ms/frame`) with $\Delta_{\mathrm{ac}} = 1$, beat 1 outputs frame 1's semantic code and beat 2 outputs all seven residual layers—cutting first-frame delay to `(1 + 1) × 80 = 160 ms`, saving `480 ms` over linear delay. The hidden engineering cost is Depth-Transformer weight movement (`E06-04`): Moshi gives each of the 8 micro-steps separate linear projections (`~604 M` total), streaming `1.21 GB` (decimal) of BF16 weights every `80 ms` (`15.1 GB/s` bandwidth per user). **MoshiVis** (`2503.15633`) further attaches ~206M gated cross-attention layers to add vision onto a frozen Moshi core.

#### 3. Early Parallel-Decoupled Real-Time Voice Pioneers: LLaMA-Omni 1/2 & Mini-Omni 1/2

Before multi-stream systems scaled into Thinker–Talker dual brains (§6.3) and native full duplex (Chapter 9), two lightweight open prototypes—**LLaMA-Omni 1 / 2** and **Mini-Omni 1 / 2**—first proved that an LLM can think in text and speak in parallel without waiting for full sentences (Figure 6-ARCH-1):

![Figure 6-ARCH-1: Parallel-decoupled real-time voice dialogue pioneers (LLaMA-Omni 1/2 / Mini-Omni 1/2)](../figures_en/svg/svg_arch_ch06_llama_omni_mini_omni.svg)

*Figure 6-ARCH-1 dissects two early real-time speech pioneers: `LLaMA-Omni 1/2` (top) drives a streaming CTC or AR speech decoder from backbone hidden states, while `Mini-Omni 1/2` (bottom) runs batch-parallel text plus 7 delayed SNAC streams and adds CLIP vision and `stop omni` commands in v2.*

**Parallel-Decoupled Pioneers 1-2-1 Architecture Dissection**:

- **One evolutionary thread**: Neither prototype waits for a full text sentence before invoking TTS; both spin up speech decoding from the very first text token, cutting open real-time TTFA down to `~226 ms`.
- **Two decisive contrasts**: First, **speech-branch topology**. `LLaMA-Omni 1/2` injects a frozen Whisper encoder and `5×`-downsampling Adaptor into Llama-3.1, feeding step hidden states $\mathbf{H}$ into a separate speech decoder (non-autoregressive CTC over HuBERT units in v1; streaming AR speech decoder in v2). `Mini-Omni 1/2` instead runs "think-while-speaking" batch-parallel decoding on `Qwen2-0.5B`, stepping one text track alongside seven staggered SNAC acoustic codebooks. Second, **multimodal scope and interruption**. `LLaMA-Omni 1/2` targets speech-only turns without native command barge-in, whereas `Mini-Omni 2` integrates CLIP vision and introduces a `stop omni` command trigger.
- **One historical boundary**: Both prototypes validated low-latency text-guided parallel speech, yet remained limited to half-duplex turns or keyword-triggered stops—paving the way for §6.2's unified/split heads, §6.3's Thinker–Talker decoupling, and Chapter 9's native full duplex.

| Factorization ($T_a=100, Q=8, 12.5\ \mathrm{Hz}$) | Global Steps $S$ | Attention Share | Intra-Frame Causal | First-Frame Delay | Primary Bottleneck |
|---|---|---|---|---|---|
| **Flatten** | $800$ | $100.0\%$ | Yes | $80\ \mathrm{ms}$ (8 backbone passes) | $Q\times$ length and $Q^2\times$ attention explosion |
| **Parallel** | $100$ | $1.58\%$ | **No** | $80\ \mathrm{ms}$ | Independence causes harmonic cracking |
| **Linear Delay (MusicGen)** | $107$ | $1.80\%$ | Yes | $640\ \mathrm{ms}$ | First-frame wait grows linearly with $Q$ |
| **RQ-Transformer (Moshi)** | $100$ (+micro) | $1.58\%$ | Yes | $160\ \mathrm{ms}$ ($\Delta_{\mathrm{ac}}=1$) | 8 untied projection banks create bandwidth hotspot |
| **Temporal-Frequency Patching ($P=4$)** | $25$ | $0.10\%$ | Yes (in-patch) | $320\ \mathrm{ms}$ (`160 ms` at 25 Hz) | Must buffer $P$ frames before first patch (§6.4.4) |

<a name="sec-6-1-4"></a>

### 6.1.4 Quantitative Plot, Interactive Simulator & `toy06` Misalignment Audition

![Figure 20: Backbone step growth and attention FLOPs versus first-frame latency across four multi-stream AR patterns](../figures_en/fig20_ch04_delay_pattern_steps.png)

Figure 20 projects these tradeoffs to a 60-second utterance: Flatten climbs to `6,000` steps and `64×` quadratic cost, Moshi RQ anchors `(160 ms, 1.0×)`, and the red callout warns that bottom-left Parallel is a false winner that breaks intra-frame causality (truly viable low-latency designs pair §6.3's Talker with intra-frame MTP).

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab02_delay_pattern_tmrope.html?embed=1&lang=en" data-sim-title="Lab 2 Interactive Lab: Multi-Stream Delay Pattern & 3D TMRoPE Alignment">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Lab 2 Interactive Lab: Multi-Stream Delay Pattern &amp; 3D TMRoPE Alignment
      <span class="sim-embed-sub">Switch Flatten / Parallel / Delay / RQ-Transformer and compare Qwen2.5 (40 ms) vs. Qwen3 (80 ms) 3D clock grids</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Launch Interactive Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en">Open fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Lab 2 Hands-On Guide** ([offline fullscreen link](../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en)): Step through all four layouts to track first-frame readiness, toggle the `10 min · 75 Hz × 8 Flatten` counterexample to see `360,000` steps overflow an 80 GiB GPU, and compare Qwen2.5 (`40 ms`) with Qwen3 (`80 ms`) 3D clocks.

> **10-Second Audible-Collapse Micro-Toy (`omni-lab toy 06`) + Misalignment Audition (shared gain `1.0`)**: An off-by-one bug in Delay Pattern index $s - \Delta_q$ lags high-frequency residuals by one frame, splitting crisp speech into smeared metallic echo! Run `.venv/bin/python scripts/omni_lab.py toy 06` (supports `--in your_voice.wav` and `--student`) to generate aligned vs. misaligned clips from your own voice, or audition the two 2.56 s real Mandarin clips below from [`generate_ch04_audio.py`](../codes/chapters/ch04/examples/generate_ch04_audio.py) (lower volume first):

| Audio Clip (2.56 s, 16 kHz, shared gain `1.0`) | RMS / Peak (dBFS) | Cross-Band Lag / Zero-Lag Corr | Perceptual Difference |
|---|---|---|---|
| [`ch04_multistream_aligned.wav`](../codes/chapters/ch04/audio/ch04_multistream_aligned.wav) | $-15.93$ / $-1.41$ | `0.0 ms` / **`0.4474`** | `CB1` and `CB2..8` lock cleanly; plosives and upper harmonics fuse naturally |
| [`ch04_multistream_misaligned.wav`](../codes/chapters/ch04/audio/ch04_multistream_misaligned.wav) | $-16.08$ / $-1.91$ | `+80.0 ms` / **`-0.0534`** | High-frequency residuals arrive 1 frame (`80 ms`) late; correlation flips negative with hollow metallic ghosting |

<a name="sec-6-1-5"></a>

### 6.1.5 Failure Boundary

When $Q \ge 16$ at `12.5 Hz`, linear delay forces a first-frame wait of at least `1.28 s`—far past the `300 ms` live-dialogue limit—requiring a Depth sub-network (RQ / MTP) or a lower-rate single codebook.

---

<a name="sec-6-2"></a>

## 6.2 Single-Stream & Interleaved Speech–Text Autoregression: GLM-4-Voice, Step-Audio & Kimi-Audio

An alternative paradigm compresses speech into one or two codebooks and merges them into a unified vocabulary $\mathcal{V}_{\mathrm{uni}} = \mathcal{V}_{\mathrm{txt}} \cup \mathcal{V}_{\mathrm{aud}} \cup \mathcal{V}_{\mathrm{ctrl}}$ ($\mathcal{V}_{\mathrm{ctrl}}$ holds modality-switch tokens), trained with a single projection head $\mathbf{W}_{\mathrm{uni}}$ under standard cross-entropy (early transitional prototypes are archived in [`ecosystem.html#tab-repos`](../site_en/ecosystem.html#tab-repos)):

$$
\begin{aligned}
\mathcal{L}_{\mathrm{AR}}(\theta)
  &= -\sum_{m=1}^{N} \log P_{\theta}\!\left(u_m \;\middle|\; u_{<m}\right), \\
P_{\theta}\!\left(u_m \;\middle|\; u_{<m}\right)
  &= \operatorname{softmax}\!\left(\mathbf{W}_{\mathrm{uni}} \mathbf{h}_m\right)_{u_m}
\end{aligned} \tag{6-11}
$$

Here $u_m \in \mathcal{V}_{\mathrm{uni}}$ is the $m$-th unified token, $\mathbf{h}_m$ is the backbone hidden state, and $\mathbf{W}_{\mathrm{uni}}$ is the shared cross-modal projection head. This family branched across four milestones: **GLM-4-Voice** (`13:26` text-lead interleaving), **Step-Audio / Step-Audio 2** (`2:3` dual-rate alignment and native tool retrieval), **Kimi-Audio** (continuous+discrete input sum with decoupled output heads), and **MiMo-Audio** (`4×8` temporal-frequency patching, §6.4.4).

![Figure 6-ARCH-2: Unified-backbone interleaved and separate-head omni architectures (GLM-4-Voice / Step-Audio 2 / Kimi-Audio / MiMo-Audio)](../figures_en/svg/svg_arch_ch06_glm4voice_stepaudio2_kimiaudio.svg)

*Figure 6-ARCH-2 compares four unified-backbone designs side by side: unified-vocabulary text-lead interleaving (`GLM-4-Voice`, `Step-Audio 2`), continuous-plus-discrete framewise summation with separate output heads (`Kimi-Audio`), and `4×8` temporal-frequency patch folding (`MiMo-Audio`).*

**Four Unified-Backbone Flagships 1-2-1 Architecture Dissection**:

- **One evolutionary thread**: All four architectures seek to fit speech and text inside one shared backbone while balancing sequence cost, acoustic fidelity, and zero voice tax.
- **Two decisive contrasts**: First, **fixed vs. harmonic unified interleaving (`GLM-4-Voice` / `Step-Audio 2`)**. `GLM-4-Voice` compresses Whisper states into a `12.5 Hz` single VQ stream (`175 bps`), uses `13:26` text-lead interleaving to begin playback after 10 speech tokens, and relies on streaming CosyVoice for timbre. `Step-Audio` uses `2:3` harmonic alignment (`120 ms` period) to preserve dialect and singing prosody, before `Step-Audio 2` downsamples to `12.5 Hz` with native tool and retrieval calls. Second, **structural decoupling (`Kimi-Audio`) vs. patch compression (`MiMo-Audio`)**. `Kimi-Audio` sums discrete semantic and continuous Whisper features framewise without adding steps and splits output into separate text/audio heads to kill Softmax contention; `MiMo-Audio` folds `4` frames × `8` codebooks into one macro-step (§6.4.4) to slash long-sequence attention cost.
- **One selection boundary**: Unified interleaving is simplest to wire but requires guarding against Softmax contention and low-bitrate loss; choose `Kimi-Audio` split heads for rich ambient audio tasks, or `MiMo-Audio` patching for long-context audio in-context learning.

<a name="sec-6-2-1"></a>

### 6.2.1 GLM-4-Voice: `12.5 Hz` Single Codebook & `13:26` Text-Lead Interleaving

**GLM-4-Voice** (`arXiv:2412.02612`, GLM-4-9B) inserts a single VQ bottleneck ($V_a = 16{,}384 \Rightarrow 14\ \mathrm{bits}$) into a Whisper encoder at `12.5 Hz`, achieving a bitrate of just **`175 bps`** while delegating timbre synthesis to a streaming CosyVoice decoder:

$$
R_{\mathrm{GLM}} = f_r \log_2 V_a = 12.5 \times 14 = 175\ \mathrm{bps} \tag{6-12}
$$

Here $f_r = 12.5\ \mathrm{Hz}$ is the single-codebook frame rate, $V_a = 16{,}384$ is codebook capacity, and $R_{\mathrm{GLM}}$ is the semantic bitrate. Because natural speech produces 3–5 words per second against 12.5 audio frames, a `1:2` (`13:26`) ratio keeps text slightly ahead as a teleprompter, enabling playback as soon as the first 10 audio tokens arrive at step `23` (`E06-06`):

$$
\begin{aligned}
\mathbf{u}_{\mathrm{out}} = \big[
  &w_1,\dots,w_{13},\; a_1,\dots,a_{26}, \\
  &w_{14},\dots,w_{26},\; a_{27},\dots,a_{52},\;\dots\big]
\end{aligned} \tag{6-13}
$$

Here $w_i$ denotes leading text tokens and $a_j$ denotes trailing `12.5 Hz` speech tokens, interleaved cyclically at 13 text tokens per 26 speech tokens.

![Figure 146: Comparison of pure audio single-stream AR, GLM-4-Voice fixed 13:26 text–audio interleaving, and adaptive dynamic interleaving](../figures_en/fig146_concept_interleaved_ar_strip.png)

Figure 146 contrasts semantic drift in pure speech-only streams against the startup boundary of `13:26` interleaving; later systems such as Step-Audio 2 and Qwen3.5 ARIA upgrade this to adaptive dynamic interleaving.

<a name="sec-6-2-2"></a>

### 6.2.2 Step-Audio: `2:3` Dual-Rate Harmonic Alignment

To preserve singing and dialect prosody, **Step-Audio** (`arXiv:2502.11946`) interleaves a $50/3 \approx 16.7\ \mathrm{Hz}$ linguistic codebook (`10 bits`) with a `25 Hz` semantic codebook (`12 bits`) at a `2:3` ratio. Both streams hit an exact **`120 ms`** least common period—guaranteeing zero drift over multi-minute outputs at `467 bps` / `41.7 tok/s` (`E06-07`):

$$
\begin{aligned}
\Delta T_{\mathrm{sem}} &= \frac{2}{50/3\ \mathrm{Hz}} = 0.12\ \mathrm{s}, \\
\Delta T_{\mathrm{ac}} &= \frac{3}{25\ \mathrm{Hz}} = 0.12\ \mathrm{s}
\end{aligned} \tag{6-14}
$$

Here $\Delta T_{\mathrm{sem}}$ and $\Delta T_{\mathrm{ac}}$ are the physical periods of 2 linguistic tokens and 3 semantic tokens, matching identically to prevent cumulative drift. Later **Step-Audio 2** downsampled to `12.5 Hz` with tool calling, and **StepAudio 3 Realtime** (`2609.14005`) extended to think-while-speaking full duplex.

<a name="sec-6-2-3"></a>

### 6.2.3 Kimi-Audio: Continuous + Discrete Input Sum & Separate Parallel Output Heads

Pure discrete tokens lose ambient nuance, whereas pure continuous features hinder autoregressive generation. **Kimi-Audio** (`arXiv:2504.18425`, Qwen2.5-7B base, ~9.8B total) adopts an asymmetric design: at the input, `12.5 Hz` discrete semantic embeddings $\mathbf{E}_{\mathrm{sem}}(c_t^{\mathrm{sem}})$ sum framewise with projected continuous Whisper features $\mathbf{W}_{\mathrm{ac}}\mathbf{h}_t^{\mathrm{Whisper}}$ without lengthening the sequence; at the output, separate text and audio heads eliminate softmax coupling:

$$
\begin{aligned}
\mathbf{x}_t^{\mathrm{in}}
  = \mathbf{E}_{\mathrm{sem}}\!\left(c_t^{\mathrm{sem}}\right)
  + \mathbf{W}_{\mathrm{ac}} \mathbf{h}_t^{\mathrm{Whisper}}
  \in \mathbb{R}^{d_{\mathrm{llm}}}
\end{aligned} \tag{6-15}
$$

Here $\mathbf{E}_{\mathrm{sem}}$ is the discrete semantic embedding table, $\mathbf{h}_t^{\mathrm{Whisper}}$ is the continuous acoustic state, and $\mathbf{W}_{\mathrm{ac}}$ projects it to backbone width. The three representatives compare as follows:

| Dimension | GLM-4-Voice (`2412.02612`) | Step-Audio (`2502.11946`) | Kimi-Audio (`2504.18425`) |
|---|---|---|---|
| **Base / Input** | GLM-4-9B · `12.5 Hz` single VQ | Step-1 130B · `16.7+25 Hz` dual VQ | Qwen2.5-7B (~9.8B) · `12.5 Hz` discrete + Whisper |
| **Output / Heads** | `175 bps` · unified vocab (`13:26`) | `467 bps` · unified vocab (`2:3`) | `12.5 Hz` semantic · **separate parallel heads** |

<a name="sec-6-2-4"></a>

### 6.2.4 Unified-Vocab Softmax Contention vs. Separate Parallel Heads

Picture the Softmax denominator as a shared vote pool combining text mass $Z_{\mathrm{txt}} = \sum_{v\in\mathcal{V}_{\mathrm{txt}}} e^{\ell_v}$ and audio mass $Z_{\mathrm{aud}} = \sum_{u\in\mathcal{V}_{\mathrm{aud}}} e^{\ell_u}$. Even when the ground truth is a text token $y^* \in \mathcal{V}_{\mathrm{txt}}$, a unified head divides by $Z_{\mathrm{txt}} + Z_{\mathrm{aud}}$. Subtracting the separate-head loss $\mathcal{L}_{\mathrm{sep}}$ from the unified loss $\mathcal{L}_{\mathrm{uni}}$ proves that total audio probability leakage $P_{\mathrm{leak}}^{\mathrm{aud}}$ equals the exact sum of leaked backward gradients:

$$
\begin{aligned}
\mathcal{L}_{\mathrm{uni}} - \mathcal{L}_{\mathrm{sep}}
  &= \log\!\left(\frac{Z_{\mathrm{txt}} + Z_{\mathrm{aud}}}{Z_{\mathrm{txt}}}\right)
   = -\log\!\left(1 - P_{\mathrm{leak}}^{\mathrm{aud}}\right), \\
\sum_{u \in \mathcal{V}_{\mathrm{aud}}}
  \left|\frac{\partial \mathcal{L}_{\mathrm{uni}}}{\partial \ell_u}\right|
  &= P_{\mathrm{leak}}^{\mathrm{aud}}
   \triangleq \frac{Z_{\mathrm{aud}}}{Z_{\mathrm{txt}} + Z_{\mathrm{aud}}}
\end{aligned} \tag{6-16}
$$

Here $Z_{\mathrm{txt}}$ and $Z_{\mathrm{aud}}$ are the exponential partition sums over text and audio vocabularies, and $P_{\mathrm{leak}}^{\mathrm{aud}}$ is both the audio mass share and total leaked gradient. **Quick integer sanity check**: Suppose healthy pools sit at $Z_{\mathrm{txt}} = 20$ and $Z_{\mathrm{aud}} = 10$, so audio takes `10/30 = 33%` of the mass. If audio logits drift upward by just `+2` ($e^2 \approx 7.4\times$), $Z_{\mathrm{aud}}$ balloons to `74` and the total pool hits `94`. Audio now steals nearly **`80%`** of the mass, inflating text loss by $\ln(94/20) \approx 1.55\ \mathrm{nats}$ (`6.24×` loss jump in `E06-08`, while separate heads stay unaffected). That is why unified early-fusion models like Chameleon (`2405.09818`) require **`QK-Norm`** (capping dot-product growth) and **`z-loss`** ($\lambda_z \log^2 Z_{\mathrm{uni}}$ anchoring the partition function), whereas separate parallel heads sever denominator competition structurally.

<a name="sec-6-2-5"></a>

### 6.2.5 Failure Boundary

When audio frame rates far outpace text without heavy text replay, unified-vocabulary contention triggers noticeable text degradation (the voice tax). Ultra-low-bitrate single codebooks (`175 bps`) also fail to faithfully reconstruct overlapped voices and rich musical textures.

---

<a name="sec-6-3"></a>

## 6.3 Decoupled Thinker–Talker Dual Systems & 3D Time-Aligned RoPE (TMRoPE)

Unified single-stream vocabularies risk the voice tax, while classic ASR $\to$ LLM $\to$ TTS cascades strip away tone at the text bottleneck. Dual-brain decoupling paired with a 3D physical wall-clock resolves both how a speaking cerebellum inherits prosody and how mismatched audio-visual frame rates stay synchronized.

<a name="sec-6-3-1"></a>

### 6.3.1 Thinker–Talker Dual-Brain Bridge & Talker+MTP Pipeline

The **Thinker** (parameters $\theta_T$, width $d_T$) acts as the multimodal reasoning cortex, autoregressively generating text $w_i$ from aligned inputs $\mathbf{Z}_{\mathrm{omni}}$:

$$
\begin{aligned}
\mathbf{h}_i^{\mathrm{think}}
  &= \mathrm{Thinker}_{\theta_T}\!\left(\mathbf{Z}_{\mathrm{omni}},\, w_{<i}\right)
     \in \mathbb{R}^{d_T}, \\
P_{\mathrm{think}}\!\left(w_i \;\middle|\; w_{<i}, \mathbf{Z}_{\mathrm{omni}}\right)
  &= \operatorname{softmax}\!\left(\mathbf{W}_{\mathrm{txt}} \mathbf{h}_i^{\mathrm{think}}\right)_{w_i}
\end{aligned} \tag{6-17}
$$

Here $\mathbf{Z}_{\mathrm{omni}}$ denotes aligned multimodal input features, $\mathbf{h}_i^{\mathrm{think}}$ is the Thinker hidden state at step $i$, and $\mathbf{W}_{\mathrm{txt}}$ is the text-only classification head. The **Talker** (parameters $\theta_S$, width $d_S$) acts as a dedicated vocal cerebellum. Its bridge $\phi_{\mathrm{bridge}}$ evolved across two generations. **Qwen2.5-Omni** (`2503.20215`) passed Thinker top-layer states $\mathbf{h}_i^{\mathrm{think}}$ alongside text embeddings. [Qwen3-Omni](https://arxiv.org/html/2509.17765v1) (`2509.17765`) instead connects streaming discrete text $w_i$ directly with low-level multimodal front-end features $\mathbf{Z}_{\mathrm{mm}}$—preserving fine acoustic texture before top-layer reasoning washes it out while letting Chapter 5's Pre-TTS text hygiene run cleanly between the two brains:

$$
\begin{aligned}
\mathbf{c}_i
  = \phi_{\mathrm{bridge}}\!\Big(
    \mathbf{h}_i^{\mathrm{think}}\ \text{or}\ \mathbf{Z}_{\mathrm{mm}},\;
    \mathbf{E}_{\mathrm{txt}}(w_i)
  \Big) \in \mathbb{R}^{d_S}
\end{aligned} \tag{6-18}
$$

Here $\phi_{\mathrm{bridge}}$ merges text token embedding $\mathbf{E}_{\mathrm{txt}}(w_i)$ with continuous multimodal hidden or front-end states into the Talker conditioning vector $\mathbf{c}_i$. Matching the Qwen3-Omni codebase, we adopt **`0-based CB0 = primary semantic code`** and **`CB1..15 = 15 acoustic residual layers`**. Driven by a streaming read cursor $\pi(t)$, the Talker predicts `CB0`, and a fast 5-layer **MTP (Multi-Token Prediction)** sub-network chains all 15 residual layers sequentially inside the same frame (notice $\prod_{q=1}^{Q-1}$ below—causal inside the frame, never blind parallel):

$$
\begin{aligned}
P_{\mathrm{talk}}\!\left(\mathbf{a}_{1:T_a} \;\middle|\; \mathbf{c}_{1:L_y}\right)
  &= \prod_{t=1}^{T_a}
     P_{\theta_S}\!\left(a_{t,0} \;\middle|\; \mathbf{a}_{<t},\, \mathbf{c}_{\le \pi(t)}\right) \\
  &\quad \cdot \prod_{q=1}^{Q-1}
     P_{\theta_{\mathrm{MTP}}}\!\left(a_{t,q} \;\middle|\; \mathbf{h}_t^{\mathrm{talk}},\, a_{t,<q}\right)
\end{aligned} \tag{6-19}
$$

Here $\pi(t)$ is the streaming text cursor, $a_{t,0}$ is primary semantic code `CB0`, $\mathbf{h}_t^{\mathrm{talk}}$ is the Talker hidden state at frame $t$, and $\theta_{\mathrm{MTP}}$ holds the 5-layer residual predictor weights.

**Two 15-second dual-brain sanity checks**: First, under linear mixing $\mathbf{c}_i = \alpha\mathbf{h}_i^{\mathrm{think}} + (1-\alpha)\mathbf{e}_{\mathrm{txt}}$ (`E06-09`), sincere versus sarcastic *"Oh great, you really nailed it!"* sits `2` units apart in hidden space. A pure-text cascade ($\alpha=0$) collapses that gap to **`0`**, whereas a direct bypass ($\alpha=0.5$) preserves a gap of **`1`** while `detach()` blocks vocal gradients from corrupting the Thinker. Audition Audio Pack v2 [`sarcasm_en_ironic.wav`](../assets/audio/v2/scenes/sarcasm_en_ironic.wav) (`3.40 s`, `-18.0 dBFS`, deadpan low cadence at `109 Hz` median $f_0$ with a `380 ms` pause; lower volume first) to hear exactly what a text-only bottleneck erases. Second, because the Thinker emits text faster than the Talker speaks, the queue buffers 3–4 words ahead: if the user barges in at `240 ms`, the Thinker thinks it reached word `5` while the speaker finished only word `2`, requiring verified playback write-back (Chapters 9–10).

![Figure 6-ARCH-3: Three-generation Thinker–Talker evolution from Qwen2.5-Omni to Qwen3.5-Omni](../figures_en/svg/svg_arch_ch06_qwen_omni_evolution_25_to_35.svg)

*Figure 6-ARCH-3 traces three Thinker–Talker generations (`Qwen2.5` → `Qwen3` → `Qwen3.5-Omni`) across AV front-end frame rates and TMRoPE clocks, Thinker scaling from dense GQA to sparse MoE and `3:1` Gated DeltaNet + Engram, and Talker acceleration from sliding-window DiT to MTP + Code2Wav with `detach()`/ARIA control.*

**Three-Generation Thinker–Talker 1-2-1 Architecture Dissection**:

- **One evolutionary thread**: All three generations co-evolve along three levers—lower front-end frame rates with longer clock reach, sparser Thinker backbones with bounded long-window VRAM, and diffusion-free millisecond Talker decoding.
- **Two decisive leaps**: First, **breaking the front-end and KV-memory wall**. Acoustic input rates drop from `25 Hz` (Whisper + `40 ms` contiguous TMRoPE) to `12.5 Hz` (AuT + `80 ms` interleaved TMRoPE spanning `47 min`) and `6.25 Hz` (`160 ms` frames + `256K` window, later extended with FOA Spatial AuT in 3.8). Meanwhile, the Thinker leaps from 7B dense GQA to `30.5B-A3.3B` sparse MoE (8 of 128 experts, 11% active) and `3:1` Gated DeltaNet cutting KV cache by `75%` alongside Engram static lookup memory. Second, **bridge isolation and Talker acceleration**. Bridging shifts from top-layer hidden states to discrete tokens plus low-level bypasses with `detach()` gradient isolation and ARIA dynamic interleaving, while synthesis drops from `~1,040 ms` TTFA (50 Hz sliding-window DiT + BigVGAN) to `234 ms` (`CB0` + 5L MTP + causal-conv Code2Wav) with barge-in cutoff write-back.
- **One selection boundary**: Pick `Qwen3-Omni-30B-A3B` (Apache-2.0) for open single-card 80 GiB self-hosting; rely on `3:1` hybrid linear backbones or closed long-context APIs for multi-hour continuous audiovisual sessions.

![Figure 102: Qwen3-Omni sparse MoE Thinker–Talker dataflow with direct discrete text and low-level multimodal feature routing](../figures_en/fig102_concept_thinker_talker_qwen3.png)

Figure 102 traces Qwen3-Omni end to end: AuT (`12.5 Hz`) and the Qwen3-VL vision encoder (initialized from SigLIP2-So400m, `~543M`) enter the Thinker (`30.5B-A3.3B`) over `80 ms` interleaved TM-RoPE, then route discrete text (dashed blue) and front-end features (solid green) into Talker (`3B-A0.3B`) → 5L MTP → causal-conv Code2Wav for `24 kHz` audio (`234 ms` cold-start TTFA in official Table 2). Other open dual-brain milestones include **Freeze-Omni** and **LLaMA-Omni 2** (staged backbone freezing), **Fun-Audio-Chat** (Apache-2.0) and **MGM-Omni** (long-audio dual resolution), plus edge 9B active duplex **MiniCPM-o 4.5** (SigLIP 2 + Whisper-medium + Qwen3-8B + CosyVoice2, Apache-2.0).

<a name="sec-6-3-2"></a>

### 6.3.2 3D Time-Aligned Rotary Position Embedding (TMRoPE)

Standard 1D RoPE only counts sequence indices. A 2-second video clip (`2 fps, 16×16`) takes `1,024` tokens while synchronous `25 Hz` audio takes `50` tokens; placing video before audio tears simultaneous frames `500+` positions apart. **3D TMRoPE** partitions $d_h=128$ dimensions (64 rotary pairs at frequencies $\theta_j = B_{\mathrm{rope}}^{-2j/d_h},\; B_{\mathrm{rope}}=10^4$) across three dials—time, height, and width (e.g., Qwen2.5 `[16, 24, 24]`)—tied to one shared physical wall-clock tick $\Delta t_{\mathrm{tick}}$:

$$
\begin{aligned}
\mathbf{R}_{\Theta}(\mathbf{p}) = \operatorname{diag}\!\Big(
&\mathbf{R}_{\Theta^{(t)}}(p_t)_{[32\ \mathrm{dims}]},\;
\mathbf{R}_{\Theta^{(h)}}(p_h)_{[48\ \mathrm{dims}]}, \\
&\mathbf{R}_{\Theta^{(w)}}(p_w)_{[48\ \mathrm{dims}]}\Big) \in \mathbb{R}^{128 \times 128}
\end{aligned} \tag{6-20}
$$

Here $\mathbf{R}_{\Theta^{(t)}}$, $\mathbf{R}_{\Theta^{(h)}}$, and $\mathbf{R}_{\Theta^{(w)}}$ are the block-diagonal rotation matrices for time, height, and width, combining into a 128-dimensional per-head transform. All three modalities assign 3D coordinates $\mathbf{p} = (p_t, p_h, p_w)$ against the shared clock (offset by $p_0$ after system prompts to prevent collisions):

$$
\begin{aligned}
\mathbf{p}_{\mathrm{txt}}(n) &= (n,\; n,\; n), \\
\mathbf{p}_{\mathrm{aud}}(t_{\mathrm{c}})
  &= \big(p_t(t_{\mathrm{c}}),\; p_t(t_{\mathrm{c}}),\; p_t(t_{\mathrm{c}})\big), \\
p_t(t_{\mathrm{c}})
  &= \left\lfloor \frac{t_{\mathrm{c}}}{\Delta t_{\mathrm{tick}}} \right\rfloor + p_0, \\
\mathbf{p}_{\mathrm{vid}}(t_{\mathrm{c}}, r, c) &= \big(p_t(t_{\mathrm{c}}),\; r,\; c\big)
\end{aligned} \tag{6-21}
$$

Here $t_{\mathrm{c}}$ is the physical timestamp, $\Delta t_{\mathrm{tick}}$ is the shared wall-clock tick, $p_0$ is the audiovisual starting offset, and $(r, c)$ indexes the video patch grid. **Quick integer sanity check**: With a `40 ms` tick, $t_c = 1.0\ \mathrm{s}$ maps to $p_t = 1000/40 = \mathbf{25}$. Audio gets `(25, 25, 25)` while video patch `(row 4, col 8)` gets `(25, 4, 8)`. Under the 3D relative inner product (Eq. 6-22 below), their temporal offset is $\Delta p_t = 25 - 25 = \mathbf{0}$, reducing the time block to the identity matrix with zero phase drift—whereas 1D RoPE rips them `537` positions apart (`E06-11`).

**Worked 3D TMRoPE `(t, h, w)` Table (8 Text Tokens + 2 s of 2 fps Video + 50 Audio Frames at 25 Hz, 40 ms Tick)**. Eight leading prompt tokens occupy `(0,0,0)` through `(7,7,7)`, setting $p_0 = 8$. Four video frames land at $t_c \in \{0.0, 0.5, 1.0, 1.5\}\ \mathrm{s}$ (assume a $4\times 4$ patch grid, $r,c \in \{0..3\}$), while 50 audio frames advance every `40 ms` for $k = 0..49$. Audition the CC0 ceramic djembe 0 ms sync track [`av_sync_0ms.wav`](../assets/audio/v2/scenes/av_sync_0ms.wav) (`3.60 s`, `-18.0 dBFS`, drum hits every `500 ms` locked to the `2 fps` visual grid; lower volume first):

| Physical Time $t_c$ | Clock Tick $p_t = \lfloor t_c/0.04 \rfloor + 8$ | Text Track `(t, h, w)` | Video Track (2 fps, 4 frames, $r,c \in \{0..3\}$) | Audio Track (25 Hz, 50 frames, $k=0..49$) | AV Time Delta $\Delta p_t$ |
|---|---:|---|---|---|---:|
| Prefix prompt | `0–7` | `(0,0,0)`–`(7,7,7)` (8 tokens) | — | — | — |
| `0.00 s` (Frame 0) | **`8`** | — | Frame 0: `(8, r, c)` | Frame $k=0$: `(8, 8, 8)` | **`0`** |
| `0.50 s` (Frame 1) | **`20`** | — | Frame 1: `(20, r, c)` | Frame $k=12$: `(20, 20, 20)` | **`0`** |
| `1.00 s` (Frame 2) | **`33`** | — | Frame 2: `(33, r, c)` | Frame $k=25$: `(33, 33, 33)` | **`0`** |
| `1.50 s` (Frame 3) | **`45`** | — | Frame 3: `(45, r, c)` | Frame $k=37$: `(45, 45, 45)` | **`0`** |
| `1.96 s` (Last audio) | `57` | — | (Next video at `2.00 s`) | Frame $k=49$: `(57, 57, 57)` | Audio reaches `57` |

Whether each frame splits into 16 or 256 patches, concurrent video patches and audio frames lock onto the exact same clock tick ($\Delta p_t = 0$), ending 1D index tearing while $(r, c)$ preserves 2D spatial layout inside every frame.

Two design choices matter deeply. First, **why give audio `(p_t, p_t, p_t)` instead of `(p_t, 0, 0)`?** Zeroing height and width wastes 75% of rotary capacity; marching along the diagonal lets pure audio degenerate cleanly to full-capacity 1D RoPE while preserving $\Delta p_t = 0$ with video. Second, **why did Qwen2.5's contiguous `[16, 24, 24]` wrap around after just `2.18 s`, whereas Qwen3's round-robin interleaved `[24, 20, 20]` spans over `47 min`?** Contiguous slicing gave all 16 fastest "second hands" to time (slowest period `54.4` ticks $\times 40\ \mathrm{ms} \approx 2.18\ \mathrm{s}$). Round-robin dealing spreads the slowest "hour hands" across all three axes, locking `80 ms` ticks 1:1 with `12.5 Hz` AuT without 2-second chunks and stretching temporal wavelength over a thousandfold. Meanwhile, `floor` quantization error `[0, 40) ms` stays neatly inside the broadcast AV-sync tolerance window (EBU R37 `[-60, +40] ms`).

<details data-pdf-mode="open-compact">
<summary>Proof Drawer: 3D TMRoPE 1D Degeneration and Relative Shift Invariance (Eq. 6-22; E06-10)</summary>

Splitting query and key by axis into $\mathbf{q}=(\mathbf{q}^{(t)},\mathbf{q}^{(h)},\mathbf{q}^{(w)})$ and $\mathbf{k}=(\mathbf{k}^{(t)},\mathbf{k}^{(h)},\mathbf{k}^{(w)})$, 2D orthogonal rotation addition $\mathbf{R}_2(\phi)^\top \mathbf{R}_2(\psi) = \mathbf{R}_2(\psi - \phi)$ gives:

$$
\begin{aligned}
&\left\langle \mathbf{R}_{\Theta}(\mathbf{p}_q)\mathbf{q},\;
   \mathbf{R}_{\Theta}(\mathbf{p}_k)\mathbf{k} \right\rangle \\
&\quad = \sum_{a \in \{t,h,w\}}
  \left(\mathbf{q}^{(a)}\right)^\top
  \mathbf{R}_{\Theta^{(a)}}(p_{q,a})^\top
  \mathbf{R}_{\Theta^{(a)}}(p_{k,a}) \mathbf{k}^{(a)} \\
&\quad = \sum_{a \in \{t,h,w\}}
  \left(\mathbf{q}^{(a)}\right)^\top
  \mathbf{R}_{\Theta^{(a)}}\!\left(p_{k,a} - p_{q,a}\right) \mathbf{k}^{(a)}
\end{aligned} \tag{6-22}
$$

The inner product depends solely on $\mathbf{p}_k - \mathbf{p}_q$, and pure text `(n, n, n)` recovers exact 1D RoPE (`E06-10`).

</details>

![Figure 21: Qwen2.5-Omni 3D TMRoPE 40 ms four-track clock alignment and contiguous 16-24-24 wavelength spectrum](../figures_en/fig21_ch04_tmrope_40ms_timeline.png)

![Figure 103: 3D TMRoPE coordinate cube, 2-second interleaving protocol, and 1D index tearing comparison](../figures_en/fig103_concept_tmrope_3d_cube.png)

Figures 21 and 103 connect geometry to frequency allocation: text and audio advance along the diagonal while video slices cut vertically through the shared time axis, and the wavelength spectrum exposes how contiguous versus interleaved slicing reshapes temporal reach.

<a name="sec-6-3-3"></a>

### 6.3.3 Dual-System KV-Cache Budget: Why Hybrid Linear Attention Becomes Mandatory

A decoupled dual system hosts three KV states simultaneously—Thinker ($T$), Talker ($S$), and sliding-window encoder ($E$). For batch size $B$ and element width $b$ (`2 B` in BF16), total KV cache bytes are:

$$
\begin{aligned}
M_{\mathrm{KV}}^{\mathrm{omni}}
&= 2 L_T B H_{\mathrm{kv}}^{(T)} S_{\mathrm{think}} d_h^{(T)} b
+ 2 L_S B H_{\mathrm{kv}}^{(S)} S_{\mathrm{talk}} d_h^{(S)} b \\
&\quad + 2 L_E B H_{\mathrm{kv}}^{(E)} S_{\mathrm{win}} d_h^{(E)} b
\end{aligned} \tag{6-23}
$$

Here $L, H_{\mathrm{kv}}, S, d_h$ denote layer count, KV head count, active context length, and head dimension for Thinker ($T$), Talker ($S$), and sliding-window encoder ($E$).

**Quick VRAM ledger (`E06-12`)**: A 48-layer Thinker ($H_{\mathrm{kv}}=4,\; d_h=128$) consumes `96 KiB/token`. One hour of audio-only dialogue (`16 tok/s`) totals **`6.61 GiB`** across all three caches (the sliding encoder stays flat at `15.6 MiB`). Add `2 fps` video (64 tokens/frame = `+128 tok/s`) and the Thinker write rate jumps **`9×`** (`16 → 144 tok/s`), hitting **`8.15 GiB`** in just 10 minutes per stream—8 concurrent sessions instantly overflow a single GPU, motivating §6.4.3's constant-size linear state.

<a name="sec-6-3-4"></a>

### 6.3.4 Failure Boundary

Decoupled brains create an acoustic feedback blind spot: without writing Talker barge-in cutoffs back to the Thinker, the reasoning brain loses track of what the user actually heard (Chapters 9–10). A fixed `40 ms` tick also cannot resolve sub-frame plosive transients.

---

<a name="sec-6-4"></a>

## 6.4 Sparse MoE, Gated DeltaNet Constant-Memory State & the Open Omni Ecosystem

<a name="sec-6-4-1"></a>

### 6.4.1 Sparse Top-$k$ MoE Routing, Active-Parameter Math & Engram Lookup Offloading

Splitting a massive dense FFN into $E$ specialist experts lets a router $\mathbf{W}_r$ activate only the top-$k$ subset $\mathcal{S}_k(\mathbf{x}_i)$, renormalizing their weights locally (each SwiGLU expert holds $3 d d_{\mathrm{ff}}$ parameters):

$$
\begin{aligned}
\tilde{g}_{i,e}
  &= \frac{p_{i,e}}{\sum_{j \in \mathcal{S}_k(\mathbf{x}_i)} p_{i,j}}, \\
\mathbf{y}_i
  &= \sum_{e \in \mathcal{S}_k(\mathbf{x}_i)}
     \tilde{g}_{i,e}\,\mathrm{FFN}_e(\mathbf{x}_i)
\end{aligned} \tag{6-24}
$$

Here $p_{i,e}$ is the router probability for expert $e$, $\mathcal{S}_k(\mathbf{x}_i)$ is the selected top-$k$ expert set, and $\tilde{g}_{i,e}$ is the renormalized gating weight. To prevent router collapse onto a few popular experts, the Switch load-balancing loss pairs hard dispatch fraction $f_e$ with differentiable mean probability $P_e$ (`1` at uniform balance, rising toward $E$ on collapse, `E06-13`), yielding ideal FFN active ratio and speedup:

$$
f_e = \frac{1}{k N}\sum_{i=1}^{N}\mathbb{I}\!\left[e \in \mathcal{S}_k(\mathbf{x}_i)\right], \quad
P_e = \frac{1}{N}\sum_{i=1}^{N} p_{i,e}, \quad
\mathcal{L}_{\mathrm{aux}} = E \sum_{e=1}^{E} f_e P_e \tag{6-25}
$$

Here $f_e$ is the batch fraction of $N$ tokens routed to expert $e$, $P_e$ is its mean router probability, and $\mathcal{L}_{\mathrm{aux}}$ is the load-balancing penalty.

$$
\rho_{\mathrm{FFN}} = \frac{k}{E}, \qquad \mathrm{Speedup}_{\mathrm{FFN}} = \frac{E}{k} \tag{6-26}
$$

Here $k$ and $E$ denote active experts per token and total experts, giving theoretical FFN active ratio $\rho_{\mathrm{FFN}}$ and speedup $\mathrm{Speedup}_{\mathrm{FFN}}$.

**Flagship active-parameter math & Engram lookup tables**: `Qwen3-Omni Thinker` (48L, $E=128$, Top-8, `E06-14`) totals `30.5B` parameters with just **`3.35B`** active per step (`11.0%`, `16×` ideal FFN speedup). `Qwen3.8-Omni-Flash` pairs a `125B` backbone (**`~6.0B`** active) with **`51.2B` of Engram static lookup memory**—matching frequent entity N-grams via multi-hash $O(1)$ table lookups gated into the residual stream with zero dense matmuls, pushing active compute down to **`3.41%`** of stored parameters.

![Figure 23: Total versus active parameters and static VRAM versus active compute across dense and sparse MoE omni flagships](../figures_en/fig23_ch04_moe_active_params.png)

Figure 23 shows sparse MoE entering the low-latency sweet spot while flagging two serving constraints. First, all expert weights must still reside in VRAM (`Qwen3-Omni`'s ~`35.3B` full package takes `65.75 GiB` in BF16). Second, at batch size $B$, the expected fraction of experts touched at least once is $1 - (1 - k/E)^B$: for $E=128,\; k=8$, batch $B=1$ loads just `6.25%` of experts, but $B=64$ surges to **`98.4%`**, collapsing into nearly full-model weight reads.

<a name="sec-6-4-2"></a>

### 6.4.2 Four Generations of Qwen-Omni: Dense to MoE + Gated DeltaNet + Engram

Across four generations, Qwen-Omni dismantled front-end, backbone, and vocoder bottlenecks in turn: replacing Whisper with 20M-hour native **AuT**, swapping sliding-window DiT for sparse MoE + 5L MTP + **Code2Wav** (single-step $1{,}920\times$ causal conv, [Chapter 3 §3.5.4](03_neural-codecs-tokenizers.md#sec-3-5-4)), and advancing to a `3:1` hybrid linear backbone and 1M-window micro-block sparse attention (**QSA**):

| Dimension | Qwen2.5-Omni (`2503.20215`) | Qwen3-Omni (`2509.17765`) | Qwen3.5-Omni (`2604.15804`) | Qwen3.8-Omni-Flash (`2609.25611`) |
|---|---|---|---|---|
| **Availability** | 7B Apache-2.0 / 3B NC | Open Apache-2.0 (incl. Captioner) | Closed API (public tech report) | Closed API (`flash` / `flash-realtime`) |
| **Scale** | 7B dense (~11B total) | 30.5B-A3.3B (~35.3B total) | Hybrid MoE, 256K context | **`125B` / `~6B` active + `51.2B` Engram** |
| **AV Front-End** | Whisper (25 Hz) + ViT | AuT (12.5 Hz) + Qwen3-VL ViT (SigLIP2-So400m init, ~543M) | AuT **6.25 Hz (160 ms)** | General AuT + FOA Spatial AuT |
| **Backbone & Vocoder** | Full GQA · 40 ms $\to$ DiT | MoE · 80 ms interleaved $\to$ Code2Wav | 3:1 Gated DeltaNet + ARIA | **Gated DeltaNet + QSA** + 1M window |

<a name="sec-6-4-3"></a>

### 6.4.3 `[★★ Advanced]` Gated DeltaNet Constant-Size State Blackboard & ARIA

Standard Softmax attention grows like a notebook adding pages forever. Dropping the Softmax exponential lets matrix associativity rewrite scalar dot products $(\mathbf{k}_\tau^\top\mathbf{q}_t)$ as a fixed-size outer-product state matrix $\mathbf{S}_t = \sum_{\tau \le t}\mathbf{v}_\tau\mathbf{k}_\tau^\top \in \mathbb{R}^{d_v \times d_k}$, completely decoupling memory from sequence length:

$$
\begin{aligned}
\mathbf{o}_t
  &= \sum_{\tau \le t} \mathbf{v}_\tau (\mathbf{k}_\tau^\top \mathbf{q}_t) \\
  &= \left(\sum_{\tau \le t} \mathbf{v}_\tau \mathbf{k}_\tau^\top\right)\mathbf{q}_t
   = \mathbf{S}_t \mathbf{q}_t
\end{aligned} \tag{6-27}
$$

Here $\mathbf{k}_\tau, \mathbf{v}_\tau, \mathbf{q}_t$ are key, value, and query vectors, $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ is the constant-size accumulated state matrix, and $\mathbf{o}_t$ is the linear-attention output. Naive write-only accumulation smears repeated updates to the same address. **Gated DeltaNet** (`arXiv:2412.06464`) adds a global decay gate $\alpha_t \in [0, 1]$ and a targeted erase-and-write step $\beta_t \in [0, 1]$ along unit-norm key $\mathbf{k}_t$ ($\Vert\mathbf{k}_t\Vert_2 = 1$ prevents sign-flip blowup), overwriting in place by the delta between the new value and the decayed readout:

$$
\begin{aligned}
\mathbf{S}_t
  &= \underbrace{\alpha_t\mathbf{S}_{t-1}}_{\mathrm{global\ decay}}
   + \underbrace{\beta_t\big(\mathbf{v}_t - \alpha_t(\mathbf{S}_{t-1}\mathbf{k}_t)\big)
     \mathbf{k}_t^\top}_{\mathrm{delta\ overwrite\ along\ }\mathbf{k}_t} \\
  &= \mathbf{S}_{t-1}\!\Big(\alpha_t(\mathbf{I}-\beta_t\mathbf{k}_t\mathbf{k}_t^\top)\Big)
   + \beta_t\mathbf{v}_t\mathbf{k}_t^\top,
   \qquad \mathbf{o}_t = \mathbf{S}_t\mathbf{q}_t
\end{aligned} \tag{6-28}
$$

Here $\alpha_t$ controls global state decay and $\beta_t$ sets the erase-and-write step size along unit address key $\mathbf{k}_t$ toward new value $\mathbf{v}_t$. **Quick integer sanity check**: Start with a $2\times 2$ state $\mathbf{S}_{t-1} = \begin{bmatrix}2 & -1 \\ 4 & 3\end{bmatrix}$, where slot 1 stores "Beijing" `[2, 4]` and slot 2 stores "tomorrow" `[-1, 3]`. Now update slot 1 ($\mathbf{k}_t=[1,0]^\top$) to "Shanghai" $\mathbf{v}_t=[5, -2]^\top$. Additive accumulation blurs slot 1 into `[7, 2]`. With $\alpha=\beta=1$, Gated DeltaNet adds the delta `[5, -2] - [2, 4] = [3, -6]`, overwriting slot 1 cleanly to **`[5, -2]`** while orthogonal slot 2 stays untouched at **`[-1, 3]`** (`E06-16`).

<details data-pdf-mode="open-compact">
<summary>Proof Drawer: Delta-Rule Expansion and Orthogonal Key Isolation (Eq. 6-29)</summary>

Expanding Eq. (6-28) separates global decay, targeted erasure, and new writes; right-multiplying by $\mathbf{k}_t$ confirms why unit norm $\|\mathbf{k}_t\|_2 = 1$ is essential:

$$
\begin{aligned}
\mathbf{S}_t
  &= \underbrace{\alpha_t \mathbf{S}_{t-1}}_{\mathrm{global\ decay}}
   - \underbrace{\alpha_t \beta_t (\mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top}_{\mathrm{erase\ }\mathbf{k}_t}
   + \underbrace{\beta_t \mathbf{v}_t \mathbf{k}_t^\top}_{\mathrm{write\ new}}, \\
\mathbf{S}_t \mathbf{k}_t
  &= \alpha_t (\mathbf{S}_{t-1}\mathbf{k}_t)\!\left(1 - \beta_t \|\mathbf{k}_t\|_2^2\right)
   + \beta_t \|\mathbf{k}_t\|_2^2\,\mathbf{v}_t
\end{aligned} \tag{6-29}
$$

When $\alpha_t=\beta_t=1$ and $\|\mathbf{k}_t\|_2=1$, the old readout cancels identically; for any orthogonal key $\mathbf{k}_t^\top \mathbf{k}_\perp = 0$, $\mathbf{S}_t \mathbf{k}_\perp = \alpha_t \mathbf{S}_{t-1}\mathbf{k}_\perp$ with zero crosstalk.

</details>

**Why is a `3:1` hybrid ratio indispensable?** A $d_k$-dimensional space holds at most $d_k$ mutually orthogonal slots. Once a long dialogue exceeds $d_k$ topics, oblique key collisions become geometrically unavoidable. **Qwen3.5-Omni** and **ZONOS3** therefore stack **3 Gated DeltaNet layers + 1 full Softmax GQA layer** every 4 layers—using 75% linear layers to cap memory and 25% full attention for exact needle-in-a-haystack recall:

$$
\begin{aligned}
M_{\mathrm{KV}}^{\mathrm{hyb}}(S)
  &= \frac{1}{4} \cdot 2 L B H_{\mathrm{kv}} S d_h b \\
  &\quad + \frac{3}{4} \cdot L B H_{\mathrm{lin}} d_v d_k b_{\mathrm{state}}
\end{aligned} \tag{6-30}
$$

Here $L, B, S$ denote total layers, batch size, and sequence length, $H_{\mathrm{kv}}$ and $H_{\mathrm{lin}}$ count full-attention and linear heads, and $b, b_{\mathrm{state}}$ are element byte widths. On a 48-layer backbone (`2 KiB/tok` per GQA layer, fixed `1 MiB` per FP32 DeltaNet layer), linear layers break even past **`512` tokens** (`~32 s`). At `256k` context, per-stream state plunges from **`24.0 GiB`** (full GQA) to **`6.04 GiB`** (all 36 linear layers total just `36 MiB`, a **`74.9%`** saving, `E06-16`).

![Figure 6-SVG-2: Gated DeltaNet constant-memory state overwrite and 3:1 hybrid backbone stack](../figures_en/svg/svg_ch06_gated_deltanet.svg)

![Figure 152: 3:1 Gated DeltaNet plus full-attention hybrid topology and constant-state update recurrence](../figures_en/fig152_concept_hybrid_deltanet_kv_budget.png)

![Figure 22: 8-stream long-dialogue VRAM growth comparing MHA, dual full GQA, Moshi 4-min window, and 3:1 hybrid linear attention with 30-min breakdown](../figures_en/fig22_ch04_dual_kv_memory.png)

Figures 6-SVG-2, 152, and 22 close the loop under 8-stream concurrency: dual full GQA breaches `24 GiB` at minute 24, whereas the `3:1` hybrid runs a full 60 minutes under `15 GiB` (cutting 30-minute memory from `29.33 GiB` to `7.54 GiB`).

Fixed `1:2` interleaving races ahead on dense digits and piles up long tails on slow speech. To fix this, [Qwen3.5-Omni's ARIA](https://arxiv.org/html/2604.15804v1#S2.SS4) checks at each step whether emitting one more speech frame stays below the global audio-to-text ratio $R_{\mathrm{global}}$. If so, it emits speech; otherwise it emits text (`E06-17` eliminates digit overshoot and trims slow trailing audio from `47` frames to `5`):

$$
\begin{aligned}
\frac{N_{\mathrm{sp}}(\mathrm{prefix}) + 1}{N_{\mathrm{txt}}(\mathrm{prefix})}
  \le \frac{N_{\mathrm{sp}}^{\mathrm{total}}}{N_{\mathrm{txt}}^{\mathrm{total}}}
  = R_{\mathrm{global}}
\end{aligned} \tag{6-31}
$$

Here $N_{\mathrm{sp}}(\mathrm{prefix})$ and $N_{\mathrm{txt}}(\mathrm{prefix})$ count speech and text tokens emitted so far, and $R_{\mathrm{global}}$ is the target global speech-to-text ratio.

Separately, [Qwen3.8-Omni-Flash](https://arxiv.org/html/2609.25611v1#S2.SS1) adds a dedicated **Spatial AuT** encoder that ingests First-Order Ambisonics (FOA) to preserve directional phase cues ([Chapter 18 `E18-08`](../exercises_en/ex18_spatial-array-enhancement-bridge.md#e18-08)).

<a name="sec-6-4-4"></a>

### 6.4.4 `[★★ Advanced]` Temporal-Frequency Patching Principles

When codec frame rates exceed `12.5 Hz` with deep codebooks (such as `25 Hz × 8` layers = `200 tok/s`), a third general primitive complements Delay Patterns and Depth ladders: **Temporal-Frequency Patching**. A lightweight patch encoder merges $P$ consecutive frames across $Q$ codebook layers—$P \times Q$ tokens at once—into **one macro time step** for the main LLM; during generation, a causal patch decoder expands each backbone hidden state back into all $P \times Q$ discrete codes.

**Quick integer sanity check**: Take $P=4$ frames and $Q=8$ layers (as in **MiMo-Audio**, `arXiv:2512.23808`, Apache-2.0, compressing `25 Hz × 8` into `6.25 Hz` macro-steps matching text density). Relative to Flatten, sequence length shrinks by $P \times Q = \mathbf{32\times}$ and quadratic self-attention plummets by $32^2 = \mathbf{1{,}024\times}$ (`E06-05`), enabling >100M-hour pretraining that unlocks weight-free **Audio In-Context Learning (Audio ICL)**. The structural tradeoff is equally clear: buffering $P$ frames imposes a hard startup floor (`160 ms` at `25 Hz`), making patching ill-suited for `< 100 ms` rapid barge-in.

<details data-pdf-mode="open-compact">
<summary>Proof Drawer: Two-Level Temporal-Frequency Patching Decomposition (Eq. 6-32; MiMo-Audio P=4, Q=8)</summary>

$$
\begin{aligned}
\mathbf{u}_m
  &= \mathbf{W}_{\mathrm{up}}\,\operatorname{Pool}\!\Big(
     \mathrm{PatchEnc}_{6\mathrm{L}}\!\big(\{\mathbf{E}_q(c_{4m+p,\,q})\}\big)
     \Big) \in \mathbb{R}^{d_{\mathrm{llm}}}, \\
P\!\left(\mathbf{C}_m \;\middle|\; \mathbf{h}_m\right)
  &= \prod_{p=0}^{3}\prod_{q=1}^{8}
     P_{\mathrm{PatchDec}}\!\left(c_{4m+p,\,q} \;\middle|\;
     \mathbf{h}_m,\, \mathbf{C}_{m,\mathrm{causal}}\right)
\end{aligned} \tag{6-32}
$$

The patch encoder $\mathrm{PatchEnc}$ fuses all 32 tokens inside patch $m$ and projects via $\mathbf{W}_{\mathrm{up}}$ to $d_{\mathrm{llm}}$; during decoding, $\mathrm{PatchDec}$ reconstructs every code causally conditioned on $\mathbf{h}_m$ and the intra-patch prefix $\mathbf{C}_{m,\mathrm{causal}}$.

</details>

<a name="sec-6-4-5"></a>

### 6.4.5 Open Omni-Modal Workhorse Map (Explicit Architectural Split)

The table below summarizes active open workhorses across edge-modular, live-duplex, and sparse cloud MoE tiers—explicitly separating dedicated-encoder bridges from encoder-free early fusion (edge modular lineage `ARCH-36` and full 268-repo licenses live in [`HB-02 §5`](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md#sec-5) and [`ecosystem.html#tab-license`](../site_en/ecosystem.html#tab-license)):

| Open Workhorse | License / Scale | Architectural Signature (Encoder vs. Early Fusion) | Output Modalities |
|---|---|---|---|
| **Gemma 4 E2B / E4B** | Apache-2.0 · E2B/E4B | Dedicated Conformer audio encoder ($\le 30\ \mathrm{s}$) | Text |
| **Gemma 4 12B Unified** | Apache-2.0 · 12B | Encoder-free **native early fusion** (`26B/31B` lack audio) | Text |
| **MiniCPM-o 4.5** | Apache-2.0 · 9B | SigLIP 2 + Whisper + Qwen3-8B + CosyVoice2 full duplex | Text + speech |
| **Phi-4-Multimodal** / **LFM3-Omni-2B** | MIT / LFM Open · 5.6B / 2B | Multimodal LoRA + `12.5 Hz` / gated short-conv + GQA | Text / text+audio |
| **Sophon-Realtime v2** | Apache-2.0 · 27B + 2B | Shared weights for turns, thinking, and reply (`2612.12517`) | Text + speech |
| **Zyphra ZONOS3-Small** | Apache-2.0 · 61B/3.9B | 48L Gated DeltaNet + Global Attn + `44.1 kHz` ZAC 1 | Text + audio + tools |
| **Qwen3-Omni-30B-A3B** | Apache-2.0 · 30.5B/3.3B | Thinker–Talker MoE + 5L MTP + Code2Wav (incl. Captioner) | Text + speech |
| **Ming-3.0-audio-flash / LongCat-Flash-Omni** | MIT / CC BY · 126B / 560B-A27B | Cross-modal balanced MoE / zero-compute shortcut MoE | Text + speech |

> **Architecture Pitfall Note**: Open weights for Meta Llama 4 (`109B / 400B-A17B`) support early-fusion vision–text only and contain **no native audio** (Meta moved live voice to closed Muse); audio-understanding specialists like `MiDashengLM` belong to Chapter 7.

<a name="sec-6-4-6"></a>

### 6.4.6 Failure Boundary

Sparse MoE single-GPU serving must still hold all expert weights in VRAM (see §6.5.2), and high concurrency ($B \ge 64$) triggers near-total expert reads. Temporal-frequency patching ($P=4$) enforces a `160 ms` buffering floor unsuitable for ultra-fast turn-taking.

---

<a name="sec-6-5"></a>

## 6.5 Commercial Patterns, Single-GPU VRAM Redlines & Feasible-Region Selection

<a name="sec-6-5-1"></a>

### 6.5.1 Two Stable Commercial Patterns & the Frontier Landscape

Beyond vendor version churn and shifting tariffs, commercial real-time AV platforms converged on two durable laws. First, **foreground fast voice decouples from asynchronous background tasks**, separating time-to-first-syllable from heavy reasoning or tool execution. Second, **billing and runtimes converge on high-hit implicit caching and flat per-second pricing**, paired with native proactive audiovisual duplex. As of `2026-12-25`, active cloud leaders include Google `gemini-live-1/duplex-1`, OpenAI `gpt-live-1.2`, Meta `Muse Realtime Voice`, Alibaba `Qwen3.8-Omni-Flash-Realtime`, Amazon `Nova 2.5 Sonic`, xAI `Grok Voice 3.0`, and Mistral `Voxtral 3.1`. Detailed pricing tables across all eight providers, API limits, and sunset records live centrally in [`ecosystem.html#tab-pricing`](../site_en/ecosystem.html#tab-pricing) and [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json).

<!-- ECOSYSTEM_SLICE: ch06 max=5 -->

![Figure 24: 2026-12 open versus closed omni flagship landscape across spoken interaction and audiovisual sync benchmarks](../figures_en/fig24_ch04_omni_model_landscape.png)

Figure 24 (teal circles open, blue triangles closed; top-right is better) draws a clear selection boundary. On pure voice interaction (left), open `Qwen3-Omni-30B-Think` reaches `88.8` on `VoiceBench` close to closed leaders—though the dashed arrow warns that over-thinking drops intuitive accuracy (`Instruct 77.5% → Think 75.4%`). On live spatiotemporal AV sync (right), closed flagships still lead, while 9B edge `MiniCPM-o 4.5` already clears `80%` on `Daily-Omni`.

<a name="sec-6-5-2"></a>

### 6.5.2 Feasible-Region Selection & the 80 GiB Single-GPU VRAM Trap

Sound selection starts by intersecting four hard constraints (`E06-18`): VRAM $V(m)$, startup latency $L_{\mathrm{TTFA}}(m)$, maximum audio horizon $H_{\mathrm{aud}}(m)$, and commercial four-layer license compliance $\mathrm{Lic}(m) \models \mathcal{C}_{\mathrm{biz}}$:

$$
\begin{aligned}
\mathcal{F}(\mathrm{req}) = \Big\{ m \in \mathcal{M} \;\Big|\;
  &V(m) \le V_{\max} \;\wedge\; L_{\mathrm{TTFA}}(m) \le L_{\max} \\
  &\wedge\; H_{\mathrm{aud}}(m) \ge H_{\min}
   \;\wedge\; \mathrm{Lic}(m) \models \mathcal{C}_{\mathrm{biz}} \Big\}
\end{aligned} \tag{6-33}
$$

Here $\mathcal{M}$ is the candidate model pool, $V_{\max}, L_{\max}, H_{\min}$ are hard single-GPU VRAM, latency, and duration limits, and $\mathcal{C}_{\mathrm{biz}}$ denotes four-layer commercial license compliance.

**15-second 80 GiB VRAM check (never size memory by active parameters!)**: Sparse MoE activates few parameters per token, yet **every expert weight must sit in VRAM before inference starts**. Take `ZONOS3-Small` (`61B` total, only `3.9B` active). At 2 bytes per parameter in BF16, raw weights consume $61 \times 10^9 \times 2 / 2^{30} \approx \mathbf{113.6\ \mathrm{GiB}}$—**it does not fit on an 80 GiB GPU at all**. Single-GPU deployment must quantize strictly by hardware architecture:

- **`A800 / A100 (sm_80)`**: Lacks native FP8 hardware support. Fitting `ZONOS3-Small` onto one 80 GiB card requires **`W4A16` or `W8A16` Marlin** quantization (`W4A16` weights take `~31 GiB` leaving ample KV room; `W8A16` takes `~57 GiB` leaving `~23 GiB`).
- **`H100 / H200 (sm_90)`**: Supports native **`FP8`** with `80 GiB+` VRAM, trimming `ZONOS3-Small` raw weights to **`~57 GiB`** for clean single-card hosting.
- **`RTX 4090 (sm_89)`**: Also supports native **`FP8`**, yet ships with only `24 GiB` VRAM—**too small for `~57 GiB` `ZONOS3-Small` on one card**, requiring multi-GPU sharding or stepping down to a `Mini`-tier model.
- **`Qwen3-Omni-30B-A3B`**: Full package (~`35.3B`) needs **`65.75 GiB`** in BF16. It runs unquantized on one 80 GiB GPU, but leaves only `14.25 GiB` for KV and runtime—high concurrency still calls for backbone quantization ([Chapter 14](14_streaming-serving-edge.md)).

| Deployment Profile | Hard Constraints | Recommended Route & Models | Single-GPU VRAM & Architecture Pitfalls |
|---|---|---|---|
| **Offline Edge Omni** | 4-bit weights `~6.5 GiB`, active dual-brain KV `~10–12 GiB` (`16 GiB` edge), open audio out | **MiniCPM-o 4.5** (Apache-2.0, 9B) | Avoid research-only Qwen2.5-Omni-3B |
| **Private Low-Latency Agent** | 1× 80 GiB GPU, TTFA $\le 250\ \mathrm{ms}$, open | **Qwen3-Omni-30B-A3B** / **ZONOS3-Small** | Qwen3 BF16 is `~65.75 GiB`; **`ZONOS3-Small` (`61B`) needs `~113.6 GiB` in BF16 and overflows 80 GiB**—use **`W4A16/W8A16` Marlin** on `A800 sm_80` (no native FP8), or **`FP8 (~57 GiB)`** on `H100/H200` (`RTX 4090` has only `24 GiB`, needing multi-GPU or `Mini`) |
| **Multi-Hour Meetings (>2h)** | Continuous audio $\ge 10\ \mathrm{h}$, 256K–1M | **Qwen3.5 / 3.8-Omni API** / **gemini-live-1** | Verify implicit cache hit rates and data residency rules |
| **Edge Short-Clip ASR/QA** | VRAM $\le 8\ \mathrm{GiB}$, audio $\le 30\ \mathrm{s}$, text only | **Gemma 4 E2B/E4B**, **Phi-4-MM** | Distinguish `E2B/E4B` (Conformer encoder, $\le 30\ \mathrm{s}$) from `12B Unified` (encoder-free early fusion); `26B/31B` and Llama 4 lack audio |

<a name="sec-6-5-3"></a>

### 6.5.3 Failure Boundary

Closed omni APIs eliminate multi-GPU operations, yet strict data-residency policies, custom microphone-array front-ends (Chapter 18), and sudden vendor-sunset risk require maintaining an open self-hosted fallback path.

<a id="omni-mini-5"></a>

> **Omni-Mini Zero-GPU Station 5 / 9 (Day 7 · Multi-Stream Brain Fusion)**: Continuing from [Chapter 5 Station 4](05_tts-speech-generation.md#omni-mini-4), complete `todo_e04_02_delay_grid_and_causality` and `todo_e04_10_tmrope_3d_rotate` in `codes/chapters/ch04/student/stubs.py`, verify via `python3 -m codes.chapters.ch04.chapter04_experiments --exercise E06-02` and `--mode student --check-student`, then head to [Chapter 9 Station 6](09_full-duplex-dialogue.md#omni-mini-6).

---

<a name="sec-6-6"></a>

## 6.6 Failure-Boundary Summary & Standalone Workbook (E06-01 – E06-18)

<a name="sec-6-6-1"></a>

### 6.6.1 Chapter-Wide Mechanism Failure-Boundary Matrix

| Mechanism Module | Valid Regime | Falsifiable One-Line Failure Boundary | Engineering Alternative |
|---|---|---|---|
| **Early Fusion vs. Adapter** | High compute budget seeking shallow AV sync | Missing `QK-Norm`/`z-loss` and text replay triggers gradient instability and heavy voice tax | Adapter bridging or Thinker–Talker dual-brain decoupling |
| **Linear Delay $\Delta_q=q-1$** | Shallow codebooks ($Q \le 4$) | At $Q \ge 16$ and `12.5 Hz`, first-frame delay reaches $\ge 1.28\ \mathrm{s}$ | Switch to Depth sub-net (RQ / 5L MTP) or patching |
| **Thinker–Talker + TMRoPE** | Live AV with barge-in write-back | Missing truncation write-back blinds Thinker; `40 ms` ticks blur plosive transients | Add barge-in write-back (Ch. 9–10) or finer ticks |
| **MoE + 3:1 Gated DeltaNet** | Low concurrency or 256k+ context | `61B` BF16 (`~113.6 GiB`) overflows 80 GiB; $B\ge 64$ saturates loads; `> d_k` keys collide | Use `W4A16/W8A16` Marlin on `A800` + keep 25% full GQA |
| **Fixed `1:2` Interleaving** | Uniform speaking cadence | Races ahead on dense digits; dumps long trailing tails on slow speech | Switch to ARIA adaptive prefix ratio |

> **Baton Pass (`Ch 6 → Ch 7`)**: You now have the complete unified omni backbone—multi-stream scheduling, 3D wall-clock synchronization, and constant-memory hybrid recurrence (for the live `Omni-Mini` hands-on track, you may jump straight to [Chapter 9 Station 6](09_full-duplex-dialogue.md#omni-mini-6) for full-duplex barge-in). Along the core conceptual path, feeding audio into a unified brain is only half the battle. [Chapter 7: General Audio Understanding, Paralinguistic Emotion & Acoustic Reasoning](07_audio-understanding-reasoning.md) confronts three hidden perceptual traps: why global pooling erases event order, why literal text hijacks sarcasm detection, and why longer `<think>` chains make acoustic reasoning less accurate.

### Hands-On Micro-Toy & Standalone Workbook (E06-01 – E06-18, 18 Exercises, including CAP-06)

> To keep the main text focused on core principles without spoiling answers inline, all **18 zero-GPU exercises (`E06-01 – E06-18`)** and the standalone system design capstone **`CAP-06`** live in Volume III.
>
- **10-Second Audible-Collapse Micro-Toy (`toy06`)**: Run `.venv/bin/python scripts/omni_lab.py toy 06` to audition multi-stream Delay Pattern ghosting firsthand (supports `--in your_voice.wav` and `--student`).
- **Open full workbook & step-by-step solutions**: [Chapter 6: Multi-Stream Autoregressive & Unified Omni Architectures Workbook (18 exercises, including CAP-06)](../exercises_en/ex06_multistream-omni-architectures.md) · [CAP-06 System Design Capstone](../exercises_en/ex06_multistream-omni-architectures.md#cap-06)
- **Check student implementation**: `.venv/bin/python scripts/omni_lab.py check E06-01` or `check ch06`

## Further Reading & Core References

1. **Multi-Stream Factorization & Early Fusion**: Copet et al. (2023), *MusicGen* (`arXiv:2306.05284`); Défossez et al. (2024), *Moshi* (`arXiv:2410.00037`); Royer et al. (2025), *MoshiVis* (`arXiv:2503.15633`); Chameleon Team (2024), *Chameleon* (`arXiv:2405.09818`).
2. **Single-Stream Interleaving & Decoupled Heads**: Zeng et al. (2024), *GLM-4-Voice* (`arXiv:2412.02612`); Huang et al. (2025), *Step-Audio* (`arXiv:2502.11946`); Wu et al. (2025), *Step-Audio 2* (`arXiv:2507.16632`); Lin et al. (2026), *StepAudio 3 Realtime* (`arXiv:2609.14005`); KimiTeam (2025), *Kimi-Audio* (`arXiv:2504.18425`).
3. **Thinker–Talker, TMRoPE & Edge Duplex**: Wang et al. (2024), *Qwen2-VL (M-RoPE)* (`arXiv:2409.12191`); Wang et al. (2024), *Freeze-Omni* (`arXiv:2411.00774`); Xu et al. (2025), *Qwen2.5-Omni* (`arXiv:2503.20215`); Fang et al. (2025), *LLaMA-Omni2* (`arXiv:2505.02625`); Xu et al. (2025), *Qwen3-Omni* (`arXiv:2509.17765`); Wang et al. (2025), *MGM-Omni* (`arXiv:2509.25131`); Tongyi Fun Team (2025), *Fun-Audio-Chat* (`arXiv:2512.20156`); Cui et al. (2026), *MiniCPM-o 4.5* (`arXiv:2604.27393`).
4. **Sparse MoE, Gated DeltaNet & Open Frontier**: Yang, Kautz & Hatamizadeh (2024), *Gated Delta Networks* (`arXiv:2412.06464`); Microsoft (2025), *Phi-4-Mini* (`arXiv:2503.01743`); Inclusion AI (2025), *Ming-Flash-Omni* (`arXiv:2510.24821`); Meituan LongCat Team (2025), *LongCat-Flash-Omni* (`arXiv:2511.00279`); Xiaomi MiMo Core Team (2025), *MiMo-Audio* (`arXiv:2512.23808`); Qwen Team (2026), *Qwen3.5-Omni* (`arXiv:2604.15804`); Gemma Team (2026), *Gemma 4* (`arXiv:2607.02770`); Qwen Team (2026), *Qwen3.8-Omni* (`arXiv:2609.25611`); Sophon Team (2026), *Sophon-Realtime v2* (`arXiv:2612.12517`); Zyphra (2026-12-22), *ZONOS3-Small / Mini* (Apache-2.0 Release).
