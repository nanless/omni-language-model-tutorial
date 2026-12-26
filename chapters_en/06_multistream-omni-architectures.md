# Chapter 6: Multi-Stream Autoregressive & Unified Omni-Modal Backbone Architectures

🌐 [简体中文](../chapters/06_multistream-omni-architectures.md) ｜ **English**

Picture a live audio-visual conversation: the camera streams two video frames per second, the microphone streams dozens of acoustic tokens per second, yet human speech flows at just three to four text tokens per second. The model must watch, listen, and reply within two or three hundred milliseconds without sacrificing its mathematical or coding intelligence when learning to speak.

The first five chapters assembled every single-module building block: Chapters 2–3 compressed waveforms into continuous features and multi-layer Residual Vector Quantization (RVQ) codebooks, [Chapter 4](04_asr-translation-speaker.md) mastered single-stream listening, and [Chapter 5](05_tts-speech-generation.md) mastered single-stream speaking. This chapter fuses listening and speaking into one unified brain, dissecting four core engineering problems: arranging multi-layer codebooks without harmonic detuning, eliminating vocabulary softmax competition in single-stream interleaving, preventing the voice tax and audio-visual desync via Thinker–Talker decoupling and a 3D wall-clock (`3D TMRoPE`), and holding VRAM constant over hour-long conversations using sparse MoE and fixed-size magnetic blackboards (Gated DeltaNet).

> **Prerequisites & Reading Guide**: Readers should know Chapter 0 (GQA, KV cache, 1D RoPE), [Chapter 3](03_neural-codecs-tokenizers.md) (multi-layer RVQ and causal vocoders), and Chapters 4–5 basics. Read §6.1–§6.4.2 and §6.5–§6.6 on a first pass, then expand `[★★ Advanced]` subsections and proof drawers. Zero-GPU verification scripts live in [`chapter04_experiments.py`](../codes/chapters/ch04/chapter04_experiments.py) (accepting `E06-01..E06-18` and legacy aliases `E04-01..E04-18`); source licenses and serving stacks live in [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md) and [HB-04](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md), with aligned/misaligned audio in [`MANIFEST.json`](../codes/chapters/ch04/audio/MANIFEST.json).

### Core Notation Quick Reference

| Symbol | Meaning & Engineering Role | Dimension / Units / Indexing |
|---|---|---|
| $T_a,\ Q,\ f_r$ | Audio frame count, RVQ codebook depth, frame rate | $t\in\{1,\dots,T_a\}$; §6.1 uses 1-based `CB1..CBQ`, Talker uses 0-based `CB0..15`; logical axis `(B, T_a, Q)`, batch size $B$ |
| $\Delta_q,\ \Delta_{\mathrm{ac}}$ | Delay offset of codebook $q$, Moshi acoustic delay | Non-negative integer frames; MusicGen $\Delta_q=q-1$, Moshi $\Delta_{\mathrm{ac}}\in\{1,2\}$ |
| $Z_{\mathrm{txt}},\ Z_{\mathrm{aud}},\ P_{\mathrm{leak}}^{\mathrm{aud}}$ | Text/audio partition functions, audio probability leakage | Scalars, $P_{\mathrm{leak}}^{\mathrm{aud}} = Z_{\mathrm{aud}}/(Z_{\mathrm{txt}}+Z_{\mathrm{aud}})\in(0,1)$ |
| $\mathbf{h}_i^{\mathrm{think}},\ \mathbf{Z}_{\mathrm{mm}},\ \pi(t)$ | Thinker state, direct multimodal features, read cursor | $\mathbf{h}_i^{\mathrm{think}}\in\mathbb{R}^{d_T}$, monotonic non-decreasing integer map $\pi(t)$ |
| $\mathbf{p},\ \Delta t_{\mathrm{tick}},\ \mathbf{R}_{\Theta}$ | 3D TMRoPE coords, wall-clock tick, block rotation | $\mathbf{p}=(p_t,p_h,p_w)$, $\Delta t_{\mathrm{tick}}\in\{40,80,160\}\ \mathrm{ms}$, $\mathbf{R}_{\Theta}\in\mathbb{R}^{d_h\times d_h}$ |
| $E,\ k,\ f_e,\ P_e$ | Total MoE experts, active count, dispatch share, mean prob | $1\le k\le E$, $\sum_e f_e=\sum_e P_e=1$ |
| $\mathbf{S}_t,\ \mathbf{k}_t,\ \mathbf{v}_t,\ \alpha_t,\ \beta_t$ | Gated DeltaNet blackboard, unit key, value, decay/write gates | $\mathbf{S}_t\in\mathbb{R}^{d_v\times d_k}$ (FP32 fixed), $\Vert \mathbf{k}_t\Vert _2=1$, $\alpha_t,\beta_t\in[0,1]$ |

---

<a name="sec-6-1"></a>

## 6.1 Multi-Stream Autoregressive Factorization: Flatten, Parallel, Delay Pattern & RQ-Transformer

> **Intuition Anchor (Chamber Ensemble Picture)**: After Chapter 3's Residual Vector Quantization (RVQ), every audio frame is no longer a single token—it is a stacked chord of $Q$ codebook layers. Picture those $Q$ layers as a $Q$-piece chamber ensemble: the lead player (`CB1`) lays down each beat's semantic and pitch skeleton, while players `CB2..CBQ` layer finer harmonic overtones right on top.

For a $D$-second clip at frame rate $f_r$, write the 2D discrete codebook grid $\mathbf{C}$ directly as entries $c_{t,q}$ at frame $t\in\{1,\dots,T_a\}$ and codebook layer $q\in\{1,\dots,Q\}$:

$$
c_{t,q} \in \{1,\dots,V_q\} \quad (t = 1,\dots,T_a,\; q = 1,\dots,Q), \qquad T_a = \lfloor f_r D \rfloor \tag{6-1}
$$

> **Symbol Gloss**: $\mathbf{C} = (c_{t,q})$ is the $T_a \times Q$ discrete codebook grid; $T_a = \lfloor f_r D \rfloor$ is frame count; $Q$ is codebook depth indexed 1-based $q\in\{1,\dots,Q\}$ (`CB1..CBQ`) in this section; $V_q$ is layer-$q$ vocabulary size. Following Appendix A (`N9`), derivations use `(B, T_a, Q)` (batch size $B$); transpose the last two axes when interfacing with `(B, Q, T_a)` repos such as EnCodec, Mimi, or MusicGen.

Given this $T_a \times Q$ grid, which cells should the language model predict together at each step? MusicGen (`arXiv:2306.05284`) introduces a **Pattern Map** $\mathcal{P}$: at each autoregressive step $s \in \{1,\dots,S\}$, $\mathcal{P}(s)$ is simply the checklist of $(t,q)$ coordinates predicted simultaneously (a subset of the 2D grid), unifying single-stage multi-codebook schedules:

$$
\begin{aligned}
P(\mathbf{C}) = \prod_{s=1}^{S} \prod_{(t,q)\in\mathcal{P}(s)}
  P_{\theta}\!\left(c_{t,q} \;\middle|\; \mathbf{C}_{\mathcal{P}(<s)}\right)
\end{aligned} \tag{6-2}
$$

> **Symbol Gloss**: $S$ is total backbone AR steps; $\mathcal{P}(s)$ is the checklist of $(t,q)$ cells predicted in parallel at step $s$; $c_{t,q}$ is the code at frame $t$, layer $q$; $\mathbf{C}_{\mathcal{P}(<s)}$ denotes all tokens generated in steps $1\dots s-1$.

<a name="sec-6-1-1"></a>

### 6.1.1 Physical Intuition: The Step-Count, Intra-Frame Coupling & Startup-Latency Trilemma

With the $Q$-piece chamber ensemble in mind, the trade-offs across the four classic schedules become immediate:

- **Flatten**: Musicians take turns one by one—impeccable pitch agreement, yet sequence length inflates $Q\times$ and global self-attention blows up by $Q^2$.
- **Parallel**: All $Q$ players wear earplugs and play simultaneously—shortest possible sequence, yet blind to each other on the same beat, causing harmonic clashes.
- **Delay Pattern**: Player $q$ enters $q-1$ beats after the leader—preserving causal listening across layers with just $Q-1$ trailing steps, at the cost of waiting $Q-1$ beats for the first complete chord.
- **RQ-Transformer**: One large conductor (Temporal backbone) sets each beat, while a tiny rapid relay (Depth sub-network) sweeps `CB1→CBQ` inside the same beat, delivering both short backbone steps and fast first-frame readiness.

<a name="sec-6-1-2"></a>

### 6.1.2 Minimal Hand-Worked Toy Grid: $T_a=4,\ Q=4$ Staircase & Diagram Check

Consider $T_a=4$ frames, $Q=4$ codebooks (`CB1..CB4`), and $f_r=12.5\ \mathrm{Hz}$ (`80 ms`/frame): Flatten needs $S_{\mathrm{flat}}=16$ steps (`136` attention pairs), Parallel needs $S_{\mathrm{par}}=4$ steps (`10` pairs, `7.35%` of Flatten), and linear delay $\Delta_q=q-1\in\{0,1,2,3\}$ takes $S_{\mathrm{delay}}=4+4-1=7$ steps predicting frame $t=s-\Delta_q$ (`—` denotes `<PAD>`):

| AR Step $s$ | `CB1` ($\Delta_1=0$) | `CB2` ($\Delta_2=1$) | `CB3` ($\Delta_3=2$) | `CB4` ($\Delta_4=3$) | Newly Completed Frame |
|---|---|---|---|---|---|
| $s=1$ | $t=1$ | — | — | — | None (coarse only) |
| $s=2$ | $t=2$ | $t=1$ | — | — | None |
| $s=3$ | $t=3$ | $t=2$ | $t=1$ | — | None |
| $s=4$ | $t=4$ | $t=3$ | $t=2$ | $t=1$ | **`t=1` complete** |
| $s=5$ | — | $t=4$ | $t=3$ | $t=2$ | $t=2$ complete |
| $s=6$ | — | — | $t=4$ | $t=3$ | $t=3$ complete |
| $s=7$ | — | — | — | $t=4$ | $t=4$ complete |

**How do 4 emitted tokens feed back into one Transformer?** Sum their 4 embedding vectors elementwise into one $d_{\mathrm{llm}}$-dimensional vector: step $s=2$ feeds $\mathbf{E}_1(c_{1,1}) + \mathbf{E}_2(\text{BOS}) + \mathbf{E}_3(\text{PAD}) + \mathbf{E}_4(\text{PAD})$, and 4 parallel heads jointly predict $c_{2,1}$ and $c_{1,2}$ (`CB2` already sees $c_{1,1}$); at $s=4$, `(4,1), (3,2), (2,3), (1,4)` emit together, completing frame 1.

![Figure 6-SVG-1: Multi-Codebook Scheduling Comparison: 4×4 Delay Pattern Staircase vs. Thinker–Talker Decoupling](../figures_en/svg/svg_ch06_multistream_delay.svg)

**Three Questions to Read the Vector Diagram Above**:

1. **What does left panel `(a)` show?** Rows `CB1` through `CB4` stagger right by 1 slot each (horizontal axis `t=1..7` in the diagram corresponds to AR step `s=1..7` in the text, and row labels `d=0..3` correspond to offsets $\Delta_1..\Delta_4$); the solid column `t=4` ($s=4$) marks simultaneous emission `[a(4,1), a(3,2), a(2,3), a(1,4)]`, compressing $4T$ steps into $T+3$ while gray dashed `PAD` cells expose the $Q-1=3$ frame startup lag.
2. **How does right panel `(b)` relate to `(a)`?** Panel `(a)` schedules multiple streams inside one backbone via staggering; panel `(b)` previews §6.3 Thinker–Talker decoupling—the Thinker handles reasoning and feeds conditioning along the teal arrow to a lightweight Talker (Qwen2.5-Omni passes hidden states $\mathbf{h}_t$ and text; Qwen3-Omni evolves to direct front-end features $\mathbf{Z}_{\mathrm{mm}}$ and discrete text), isolating acoustic gradients.
3. **What design trade-off does this capture?** Single-backbone staggering optimizes structural simplicity; dual-brain decoupling protects text reasoning and enables disaggregated serving.

Next, Figure 101 compares all four topologies—Flatten, Parallel, Delay, and RQ-Transformer—on the same 1-based `CB1..CB4` grid:

![Figure 101: Topology Comparison of Flatten, Parallel, Delay Pattern & RQ-Transformer on a 1-Based CB1..CB4 Four-Frame Grid](../figures_en/fig101_concept_four_ar_patterns.png)

**Three Steps to Read Figure 101**: (1) Top row contrasts Flatten (16-step chain, $16\times$ attention cost) against Parallel (4 steps, blind within columns causing harmonic clashes). (2) Bottom-left ③ routes red causal arrows from `(1,1)` at `s=1` to `(1,2)` at `s=2`, reaching full frame 1 at the green dashed `s=4` line. (3) Bottom-right ④ steps the large backbone once per frame (`h_1..h_4`) while the compact Depth ladder sweeps `CB1→CB4` inside each step.

<a name="sec-6-1-3"></a>

### 6.1.3 Delay Causality Condition, RQ Decomposition & Bandwidth Limits

#### 1. Flatten Complexity & Generalized Delay Pattern

Flatten assigns $s=(t-1)Q+q$ into one long chain of length $S_{\mathrm{flat}}=QT_a$. Causal self-attention forms a lower triangle (step 1 attends to 1 token, step 2 to 2, ..., step $S$ to $S$), so summing the arithmetic series $1+2+\dots+S = S(S+1)/2$ counts every causal attention pair:

$$
\begin{aligned}
P_{\mathrm{flat}}(\mathbf{C})
  &= \prod_{t=1}^{T_a} \prod_{q=1}^{Q}
     P_{\theta}\!\left(c_{t,q} \;\middle|\; \mathbf{C}_{<t},\, c_{t,1:q-1}\right), \\
N_{\mathrm{attn}}^{\mathrm{flat}}
  &= \frac{Q T_a(Q T_a + 1)}{2}
\end{aligned} \tag{6-3}
$$

> **Symbol Gloss**: $\mathbf{C}_{<t}$ is all previous frames; $c_{t,1:q-1}$ are coarser layers on frame $t$; $N_{\mathrm{attn}}^{\mathrm{flat}}$ counts lower-triangular causal attention pairs (diagonal included), scaling as $Q^2$.

<details data-pdf-mode="open-compact">
<summary>Derivation Proof: Irreducible Mutual-Information Lower Bound of Parallel Independence (Eq. 6-4 & 2×2 Check)</summary>

Why must blind same-frame parallel guessing detune harmonics? Picture a pair of shoes that always match (both black or both white): if two blindfolded people guess left and right independently, even with exact 50/50 marginals they will produce mismatched pairs half the time—that unavoidable extra uncertainty is **mutual information** $I(c_{t,1}; c_{t,2})$.

Approximating joint distribution $P(c_{t,1}, c_{t,2})$ with a factorized product $Q_1(c_{t,1})Q_2(c_{t,2})$ yields an exact mutual-information KL floor:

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

Conditioned on shared history $H$, minimum excess cross-entropy equals conditional mutual information $I(C_1;C_2\mid H)$. Compare `E06-03`'s $2\times 2$ coupled table below (perplexity $\mathrm{PPL} = e^H$ measures equivalent uniform branching):

| Coarse $c_1$ / Fine $c_2$ | True Joint $P(c_1, c_2)$ | Marginal Product $P(c_1)P(c_2)$ | Blind Parallel Distortion |
|---|---:|---:|---|
| `(0, 0)` or `(1, 1)` (matched) | `0.45` each (`0.90` total) | `0.25` each (`0.50` total) | Severely under-weights matched pairs |
| `(0, 1)` or `(1, 0)` (clashed) | `0.05` each (`0.10` total) | `0.25` each (`0.50` total) | Leaks `5×` excess probability into clashes |

True joint entropy is `1.018230 nats` ($\mathrm{PPL}=e^{1.018230}=2.7683$), while the best parallel head pays $\ln 4 \approx 1.386294\ \mathrm{nats}$ ($\mathrm{PPL}=4.0000$)—an irreducible penalty of `0.368064 nats` (`0.5310 bits`). When history determines both codes ($C_1=C_2=H$), excess cost drops to zero; perceptual impact still requires listening or WAV verification.

</details>

Assigning non-negative integer offset $\Delta_q$ to layer $q$ (emitting $(t,q)$ at step $s=t+\Delta_q$), total steps and theoretical first-frame completion delay depend on the largest offset. Notice the numerator is **$1 + \max_q \Delta_q$** rather than $\max_q \Delta_q$: layer 1 of frame 1 starts on step 1, and the lagging deepest layer finishes on step $1 + \max_q \Delta_q$, spanning $1 + \max_q \Delta_q$ full frame periods inclusively:

$$
\begin{aligned}
S_{\mathrm{delay}} &= T_a + \max_{1 \le q \le Q}\Delta_q, \\
L_{\mathrm{delay}} &= \frac{1 + \max_{1 \le q \le Q}\Delta_q}{f_r}
\end{aligned} \tag{6-5}
$$

> **Symbol Gloss**: $S_{\mathrm{delay}}$ is total AR steps; $L_{\mathrm{delay}}$ is theoretical wait (`s`) until all $Q$ layers of frame 1 are ready; $\max_q \Delta_q$ is the rightmost layer offset.

Predicting $c_{t,q}$ causally conditioned on every coarser same-frame layer $c_{t,q'}$ ($q'<q$) holds if and only if offsets strictly increase:

$$
\Delta_{q'} < \Delta_q \quad \forall\, 1 \le q' < q \le Q \tag{6-6}
$$

> **Symbol Gloss**: $\Delta_{q'}$ and $\Delta_q$ are offsets of coarse layer $q'$ and fine layer $q$; whenever $\Delta_q-\Delta_{q'}\ge 2$, finer layers receive $\Delta_q-\Delta_{q'}-1$ frames of free coarse lookahead—for example, with $\Delta_1=0,\ \Delta_2=2$, predicting frame-1 fine code `(1,2)` at step $s=3$ already sees future frame-2 coarse code `(2,1)` emitted at step $s=2$.

The minimal integer solution is MusicGen's linear delay $\Delta_q = q-1$. Concretely, for $Q=4$ at step $s=4$, the **input** sums embeddings of previously emitted `(3,1),(2,2),(1,3),(BOS)` to **predict** `(4,1),(3,2),(2,3),(1,4)`—explaining why the two lines below differ by 1 in frame index:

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

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\Delta_q$ | Control | Frame lag of codebook $q$ relative to codebook 1 | Non-negative integer ($q-1$ linear delay; $0$ parallel) |
| $S_{\mathrm{delay}},\ L_{\mathrm{delay}}$ | Target | Total backbone steps and theoretical first-frame wait | $T_a+Q-1$ steps; $(1+\max_q\Delta_q)/f_r$ seconds |
| $d_{\mathrm{llm}}$ | Structure | Hidden width of the backbone Transformer | Positive integer |
| $\mathbf{E}_q(\cdot)$ | Input | Dedicated embedding lookup table for codebook $q$ | Output $\in\mathbb{R}^{d_{\mathrm{llm}}}$; out-of-range maps to `<BOS>`/`<PAD>` |
| $\mathbf{x}_s^{\mathrm{in}}$ | State | Summed $Q$-layer input vector fed at step $s$ | $\in\mathbb{R}^{d_{\mathrm{llm}}}$; previous $c_{s-q,q}$ predicts current $c_{s-q+1,q}$ |

> **30-Second Hand Calculation**: Set $D=8\ \mathrm{s},\ f_r=12.5\ \mathrm{Hz}$ (`80 ms`/frame, $T_a=100$), and $Q=8$ (`E06-01`). Flatten needs $800$ steps (`800×801/2 = 320,400` attention pairs); linear delay needs $100+7=107$ steps (`107×108/2 = 5,778` pairs, just **`1.80%`** of Flatten), yet waits $(1+7)\times 80 = \mathbf{640\ \mathrm{ms}}$ for frame 1. Limit check: $\Delta_q\equiv 0$ recovers Parallel; $Q=1$ makes all three identical.

#### 2. RQ-Transformer (Temporal–Depth Hierarchy)

To cut $Q=8$'s `640 ms` startup lag, **Moshi** (`arXiv:2410.00037`; full-duplex state machine in Chapter 9) runs **full-duplex listen-while-speaking**, ingesting both its own 8 system codes and the user's 8 incoming microphone codes every beat. Because pure-audio generation easily drifts off topic, Moshi adds a time-aligned **Inner Monologue** text token $W_t$—silently prompting itself with the current word before summing all 17 embeddings (1 text + 8 system + 8 user) into the Temporal backbone:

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

> **Symbol Gloss**: $\mathbf{e}_t^{\mathrm{in}}$ sums 17 embeddings from frame $t-1$ (1 text + 8 system + 8 user codes); $\mathbf{h}_t\in\mathbb{R}^{d_{\mathrm{temp}}}$ is the 7B Temporal Transformer's hidden state of width $d_{\mathrm{temp}}$; tilde $\tilde{c}$ denotes acoustic-delayed tokens ($\tilde{c}_{t,1}=c_{t,1}$ for semantics and $\tilde{c}_{t,q}=c_{t-\Delta_{\mathrm{ac}},\,q}$ for $q\ge 2$, `<PAD>` out of range).

$$
\begin{aligned}
P\!\left(W_t, \tilde{\mathbf{c}}_t^{(\mathrm{sys})} \;\middle|\; \mathbf{h}_t\right)
  &= P_{\mathrm{temp}}\!\left(W_t \;\middle|\; \mathbf{h}_t\right) \\
  &\quad \cdot \prod_{q=1}^{Q} P_{\mathrm{dep}}^{(q)}\!
     \left(\tilde{c}_{t,q}^{(\mathrm{sys})} \;\middle|\; \mathbf{h}_t,\, W_t,\, \tilde{c}_{t,1:q-1}^{(\mathrm{sys})}\right)
\end{aligned} \tag{6-9}
$$

> **Symbol Gloss**: $W_t$ is the inner-monologue text token predicted by $P_{\mathrm{temp}}$; the Depth sub-network generates only system tokens $\tilde{\mathbf{c}}_t^{(\mathrm{sys})}$ (user audio enters solely via Eq. 6-8); $P_{\mathrm{dep}}^{(q)}$ is a 6-layer Depth Transformer ($d_{\mathrm{dep}}=1024$ with per-step separate projections) that sweeps `CB1→CB8` inside one frame and immediately discards its cache—hence **zero cross-frame KV cache**.

$$
L_{\mathrm{RQ}} = \frac{1 + \Delta_{\mathrm{ac}}}{f_r} \tag{6-10}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\tilde{c}_{t,q}^{(\mathrm{sys})},\ \tilde{c}_{t,q}^{(\mathrm{usr})}$ | Target / Input | Acoustic-delayed system reply and user input discrete codes | Integers; $\tilde{c}_{t,1}=c_{t,1}$, $\tilde{c}_{t,q}=c_{t-\Delta_{\mathrm{ac}},q}$ for $q\ge 2$ |
| $d_{\mathrm{temp}},\ d_{\mathrm{dep}}$ | Structure | Temporal backbone and Depth sub-network hidden widths | Positive integers; Moshi sets $d_{\mathrm{dep}}=1024$ |
| $\Delta_{\mathrm{ac}}$ | Control | Frame lag applied solely to acoustic residual layers | Non-negative integer; Moshi uses $1$ or $2$ |
| $L_{\mathrm{RQ}}$ | Target | Theoretical wait until all $Q$ layers of frame 1 are ready | Seconds (`s`), $(1+\Delta_{\mathrm{ac}})/f_r$ |

> **30-Second Hand Calculation & Depth Bandwidth Ledger**: At $f_r=12.5\ \mathrm{Hz}$ and $\Delta_{\mathrm{ac}}=1$, beat $t=3$ (`240 ms`) computes $\mathbf{h}_3$ and $W_3$, then runs 8 Depth micro-steps emitting $c_{3,1}$ and $c_{2,2:8}$—completing frame 1 in $(1+1)\times 80 = \mathbf{160\ \mathrm{ms}}$ (`480 ms` faster than linear delay). Memory bandwidth becomes the bottleneck (`E06-04`): one 6-layer set is $6\times 12\times 1024^2 \approx \mathbf{75.50\ \mathrm{M}}$ params, and giving each codebook step its own linear weights multiplies reads by $8\times$:

| Depth Weight Design (6 Layers, $d_{\mathrm{dep}}=1024$) | Parameters | BF16 Read per `80 ms` Frame | Single-Stream Bandwidth |
|---|---:|---:|---:|
| **Shared weights (reused across 8 steps)** | `75.50 M` | `0.151 GB` (`0.141 GiB`) | `1.89 GB/s` |
| **8 separate weight sets (Moshi actual)** | **`603.98 M`** | **`1.208 GB` (`1.125 GiB`)** | **`15.10 GB/s`** (`1.208 / 0.08`) |

Notably, **MoshiVis** (`2503.15633`) adds vision to frozen Moshi via a ~206M gated cross-attention adapter.

| Factorization ($T_a=100, Q=8, 12.5\ \mathrm{Hz}$) | Backbone Steps $S$ | Attn Pair Share | Intra-Frame Causal | First-Frame Delay | Core Bottleneck |
|---|---|---|---|---|---|
| **Flatten** | $800$ | $100.0\%$ | Yes | $80\ \mathrm{ms}$ (8 backbone steps) | $Q\times$ length, $Q^2\times$ attention |
| **Parallel** | $100$ | $1.58\%$ | **No** | $80\ \mathrm{ms}$ | Harmonic cracking from independence |
| **Linear Delay (MusicGen)** | $107$ | $1.80\%$ | Yes | $640\ \mathrm{ms}$ | Startup delay grows linearly with $Q$ |
| **RQ-Transformer (Moshi)** | $100$ (+Depth steps) | $1.58\%$ | Yes | $160\ \mathrm{ms}$ ($\Delta_{\mathrm{ac}}=1$) | 8-set Depth weight memory bandwidth |
| **Patch Encoding (MiMo $P=4$)** | $25$ | $0.10\%$ | Yes (in-patch) | $320\ \mathrm{ms}$ ($160\ \mathrm{ms}$ at 25 Hz) | Must buffer $P$ frames per patch |

<a name="sec-6-1-4"></a>

### 6.1.4 Quantitative Plots, Interactive Simulator & Multi-Stream Alignment Audio

![Figure 20: Backbone Step Scaling Across Four Multi-Stream AR Patterns and Attention-FLOPs vs. First-Frame Latency Trade-off](../figures_en/fig20_ch04_delay_pattern_steps.png)

**Three Steps to Read Figure 20**: (1) In panel `(a)`, Flatten surges to `6,000` steps at `60 s`, whereas Delay (`757`) and Moshi (`750`) compress length `7.9×`. (2) Panel `(b)` plots quadratic attention vs. startup latency: Flatten sits atop `(80 ms, 64.0×)`, while Moshi RQ lands at `(160 ms, 1.0×)`. (3) The red callout warns that bottom-left Parallel cheats by severing intra-frame coupling; the truly viable bottom-left design is conditional Qwen3 Talker+MTP (Multi-Token Prediction, §6.3).

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en&embed=1" data-sim-title="Lab 2 / Sim-06 Interactive Lab: Multi-Stream Delay Pattern & TMRoPE Time Alignment">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Lab 2 / Sim-06 Interactive Lab: Multi-Stream Delay Pattern &amp; TMRoPE Time Alignment
      <span class="sim-embed-sub">Switch between Flatten / Parallel / Delay / RQ-Transformer and compare Qwen2.5 (40 ms) vs. Qwen3 (80 ms) 3D wall-clock grids</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en">Open Full-Screen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Offline Direct Link**: [Browser Lab 2: Multi-Stream Delay Pattern & TMRoPE Interactive Demo](../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en) (zero-install offline execution).

> **Listening Comparison**: Misaligning codebook layers by just 1 frame ruins intelligibility. Run [`generate_ch04_audio.py`](../codes/chapters/ch04/examples/generate_ch04_audio.py) (shared gain `1.0`, [MANIFEST.json](../codes/chapters/ch04/audio/MANIFEST.json)) for two $2.56\ \mathrm{s}$ real Mandarin female + male speech clips (`zh_female_clean.wav + zh_male_clean.wav`, syllable onsets `0.04 / 0.64 / 1.32 / 1.92 s`; lower volume before playback):

| Audio Clip (2.56 s, 16 kHz, Shared Gain `1.0`) | RMS / Peak (dBFS) | Cross-Band Lag / Zero-Lag Corr | Perceptual Difference |
|---|---|---|---|
| [`ch04_multistream_aligned.wav`](../codes/chapters/ch04/audio/ch04_multistream_aligned.wav) | $-15.93$ / $-1.41$ | `0.0 ms` / **`0.4474`** | `CB1` and `CB2..8` lock tightly; Mandarin female/male plosives and upper harmonics fuse naturally |
| [`ch04_multistream_misaligned.wav`](../codes/chapters/ch04/audio/ch04_multistream_misaligned.wav) | $-16.08$ / $-1.91$ | `+80.0 ms` / **`-0.0534`** | High-frequency residuals arrive 1 frame (`80 ms`) late, flipping zero-lag correlation negative with ghostly double-attack echo |

<a name="sec-6-1-5"></a>

### 6.1.5 Failure Boundary

> **Failure Boundary**: At $Q \ge 16$ and $f_r=12.5\ \mathrm{Hz}$, linear delay forces at least `1.28 s` of startup wait—far past the `~300 ms` interactive threshold—requiring a Depth/MTP sub-network or a low-rate single codebook with a streaming vocoder.

---

<a name="sec-6-2"></a>

## 6.2 Single-Stream & Interleaved Speech–Text AR: GLM-4-Voice, Step-Audio & Kimi-Audio

An alternative track compresses audio into one or two codebooks and merges them into a unified vocabulary $\mathcal{V}_{\mathrm{uni}}=\mathcal{V}_{\mathrm{txt}}\cup\mathcal{V}_{\mathrm{aud}}\cup\mathcal{V}_{\mathrm{ctrl}}$ (where $\mathcal{V}_{\mathrm{ctrl}}$ holds modality switches like `<|audio_start|>`), optimizing one causal cross-entropy objective:

$$
\begin{aligned}
\mathcal{L}_{\mathrm{AR}}(\theta)
  &= -\sum_{m=1}^{N} \log P_{\theta}\!\left(u_m \;\middle|\; u_{<m}\right), \\
P_{\theta}\!\left(u_m \;\middle|\; u_{<m}\right)
  &= \operatorname{softmax}\!\left(\mathbf{W}_{\mathrm{uni}} \mathbf{h}_m\right)_{u_m}
\end{aligned} \tag{6-11}
$$

> **Symbol Gloss**: $\mathbf{u}=(u_1,\dots,u_N)$ is the interleaved sequence; $\mathbf{h}_m\in\mathbb{R}^{d_{\mathrm{llm}}}$ is step-$m$ hidden state; $\mathbf{W}_{\mathrm{uni}}$ projects across all modalities jointly.

This lineage evolved across three generations: **GLM-4-Voice** (`13:26` text-prompted interleaving) $\to$ **Step-Audio** (`2:3` dual-rate codebooks) $\to$ **Kimi-Audio** (continuous+discrete inputs and separate output heads to cure vocabulary competition).

<details>
<summary>Further Reading: Early Unified Discrete Prototypes (Unified-IO 2 / SpeechGPT / AnyGPT / MOSS-Speech)</summary>

Early Unified-IO 2, SpeechGPT, and AnyGPT proved unified discrete modeling but typically generated full text answers before speaking, incurring high TTFA; MOSS-Speech and SpeechGPT 2.0 later explored direct speech output and shorter text lookaheads.

</details>

<a name="sec-6-2-1"></a>

### 6.2.1 GLM-4-Voice: `12.5 Hz` Single Codebook & `13:26` Teleprompter Interleaving

**GLM-4-Voice** (`arXiv:2412.02612`, built on GLM-4-9B) inserts single-stage VQ ($V_a=16{,}384 \Rightarrow 14\ \mathrm{bits}$) inside Whisper at `12.5 Hz` for just `175 bps`—over 700× smaller than `128,000 bps` MP3 (speaker timbre is restored by a streaming CosyVoice vocoder):

$$
R_{\mathrm{GLM}} = f_r \log_2 V_a = 12.5 \times 14 = 175\ \mathrm{bps} \tag{6-12}
$$

> **Symbol Gloss**: $R_{\mathrm{GLM}}$ is decimal single-codebook bitrate (`bps`), equal to frame rate $f_r$ times $\log_2 V_a$ bits/token.

Natural speech runs at ~3–5 words/s vs. `12.5 Hz` audio (`~1:2.5`); picking a slightly faster `1:2` schedule (`13:26`) keeps text just ahead as a live teleprompter without inflating startup wait:

$$
\begin{aligned}
\mathbf{u}_{\mathrm{out}} = \big[
  &w_1,\dots,w_{13},\; a_1,\dots,a_{26}, \\
  &w_{14},\dots,w_{26},\; a_{27},\dots,a_{52},\;\dots\big]
\end{aligned} \tag{6-13}
$$

> **Symbol Gloss**: $w_i$ are text tokens (`13`/block) and $a_t$ are `12.5 Hz` audio tokens (`26`/block = `2.08 s`); playback starts as soon as the first 10 audio tokens arrive (global step $13+10=23$, `800 ms` buffer, `E06-06`).

![Figure 146: Pure-Audio Single-Stream AR vs. GLM-4-Voice Fixed 13:26 Text–Audio Interleaving & Dynamic Interleaving](../figures_en/fig146_concept_interleaved_ar_strip.png)

**Three Steps to Read Figure 146**: (1) Top pure-audio stream `(a)` lacks explicit text anchors and drifts logically on long turns. (2) Bottom `(b)` emits 13 text tokens `T1..T13` before crossing the red TTFA line—blue arcs anchor speech to text while green arcs carry prosodic history forward. (3) Fixed `13:26` belongs to GLM-4-Voice; Step-Audio 2 and Qwen3.5 ARIA advance to adaptive dynamic interleaving.

<a name="sec-6-2-2"></a>

### 6.2.2 Step-Audio: `2:3` Dual-Rate Harmonic Alignment

To preserve singing and dialect prosody, **Step-Audio** (`arXiv:2502.11946`) interleaves a $50/3\approx 16.7\ \mathrm{Hz}$ linguistic codebook ($V=1{,}024,\ 10\ \mathrm{bits}$, subscript $\mathrm{sem}$) with a $25\ \mathrm{Hz}$ semantic codebook ($V=4{,}096,\ 12\ \mathrm{bits}$, subscript $\mathrm{ac}$) in a `2:3` ratio—picking $50/3\ \mathrm{Hz}$ deliberately so both blocks share an exact `120 ms` period with zero drift:

$$
\begin{aligned}
\Delta T_{\mathrm{sem}} &= \frac{2}{50/3\ \mathrm{Hz}} = 0.12\ \mathrm{s}, \\
\Delta T_{\mathrm{ac}} &= \frac{3}{25\ \mathrm{Hz}} = 0.12\ \mathrm{s}
\end{aligned} \tag{6-14}
$$

> **Symbol Gloss**: Both block periods $\Delta T_{\mathrm{sem}}, \Delta T_{\mathrm{ac}}$ equal `120 ms` exactly (zero drift); combined bitrate is $(50/3)\times 10 + 25\times 12 = \mathbf{466.67\ \mathrm{bps}}$ (nominal `467 bps`) at `41.7 tok/s` (`E06-07`). **Step-Audio 2** later downsampled adapters to `12.5 Hz` with tool calling, and **StepAudio 3 Realtime** (`2609.14005`) expanded to a five-model think-while-speaking full-duplex family.

<a name="sec-6-2-3"></a>

### 6.2.3 Kimi-Audio: Additive Continuous+Discrete Input & Decoupled Dual Heads

Discrete codes lose ambient detail, while continuous features resist autoregressive generation. **Kimi-Audio** (`arXiv:2504.18425`, Qwen2.5-7B base, ~9.8B total) combines the best of both worlds: summing `12.5 Hz` discrete semantic embeddings with continuous Whisper features at input, while splitting output into separate text and audio heads:

$$
\begin{aligned}
\mathbf{x}_t^{\mathrm{in}}
  = \mathbf{E}_{\mathrm{sem}}\!\left(c_t^{\mathrm{sem}}\right)
  + \mathbf{W}_{\mathrm{ac}} \mathbf{h}_t^{\mathrm{Whisper}}
  \in \mathbb{R}^{d_{\mathrm{llm}}}
\end{aligned} \tag{6-15}
$$

> **Symbol Gloss**: $c_t^{\mathrm{sem}}$ is frame-$t$ discrete semantic code and $\mathbf{h}_t^{\mathrm{Whisper}}$ is continuous Whisper acoustics projected by $\mathbf{W}_{\mathrm{ac}}$ into $\mathbb{R}^{d_{\mathrm{llm}}}$, combining semantic structure with ambient audio fidelity. Concretely, at one `12.5 Hz` (`80 ms`) step, an integer semantic code such as `42` looks up a `3,584`-d float vector (Qwen2.5-7B hidden width), while the `1,280`-d continuous Whisper vector is linearly projected via $\mathbf{W}_{\mathrm{ac}}$ to the same `3,584`-d width and added elementwise into one frame vector without lengthening the sequence.

| Dimension | GLM-4-Voice (`2412.02612`) | Step-Audio (`2502.11946`) | Kimi-Audio (`2504.18425`) |
|---|---|---|---|
| **Backbone** | GLM-4-9B | Step-1 130B | Qwen2.5-7B (~9.8B total) |
| **Input Representation** | 12.5 Hz single-codebook VQ | 16.7 + 25 Hz dual-codebook VQ | **12.5 Hz discrete semantic + continuous Whisper** |
| **Output Rate** | 12.5 Hz, 175 bps | 41.7 tok/s, 467 bps (`2:3`) | 12.5 Hz discrete semantic tokens |
| **Output Head** | Unified vocab interleaved (`13:26`) | Unified vocab interleaved (`2:3`) | **Separate parallel text + audio heads** |

<a name="sec-6-2-4"></a>

### 6.2.4 Unified-Vocabulary Softmax Competition vs. Separate Parallel Heads

> **Intuition Anchor**: Think of the softmax denominator as an **exponential vote pool**—text tokens hold $Z_{\mathrm{txt}} = \sum_{v\in\mathcal{V}_{\mathrm{txt}}} e^{\ell_v}$ votes and audio tokens hold $Z_{\mathrm{aud}} = \sum_{u\in\mathcal{V}_{\mathrm{aud}}} e^{\ell_u}$ votes. In a unified head, even a pure text step pools both vocabularies into $Z_{\mathrm{uni}} = Z_{\mathrm{txt}} + Z_{\mathrm{aud}}$, so any upward drift in audio logits steals probability straight from text.

When predicting text target $y^*\in\mathcal{V}_{\mathrm{txt}}$, subtract separate-head loss $\mathcal{L}_{\mathrm{sep}} = -\ell_{y^*} + \log Z_{\mathrm{txt}}$ from unified loss $\mathcal{L}_{\mathrm{uni}} = -\ell_{y^*} + \log(Z_{\mathrm{txt}} + Z_{\mathrm{aud}})$ and differentiate with respect to any audio logit $\ell_u$:

$$
\mathcal{L}_{\mathrm{uni}} - \mathcal{L}_{\mathrm{sep}} = \log(Z_{\mathrm{txt}} + Z_{\mathrm{aud}}) - \log Z_{\mathrm{txt}}, \qquad \frac{\partial \mathcal{L}_{\mathrm{uni}}}{\partial \ell_u} = \frac{e^{\ell_u}}{Z_{\mathrm{txt}} + Z_{\mathrm{aud}}} = P_{\mathrm{uni}}(u)
$$

where $-\ell_{y^*}$ cancels out and each non-target audio logit receives a gradient equal to the probability $P_{\mathrm{uni}}(u)$ it siphoned from the shared pool. Summing leaked audio probabilities into $P_{\mathrm{leak}}^{\mathrm{aud}}$ yields the exact competition identities:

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

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $Z_{\mathrm{txt}},\ Z_{\mathrm{aud}}$ | State | Text and audio exponential vote pools $\sum e^\ell$ | Positive real scalars |
| $\mathcal{L}_{\mathrm{uni}},\ \mathcal{L}_{\mathrm{sep}}$ | Target | Cross-entropy loss of unified vs. separate text head | `nats`; always $\mathcal{L}_{\mathrm{uni}} > \mathcal{L}_{\mathrm{sep}}$ |
| $P_{\mathrm{leak}}^{\mathrm{aud}}$ | State | Total probability mass leaked to audio tokens (equals leaked grad norm) | Dimensionless $\in(0,1)$ |
| $\ell_u$ | Control | Pre-softmax logit of audio token $u$ | Real scalar |

> **30-Second Hand Calculation**: On `E06-08`—text logits `[2.5, 1.0, 0.2, -0.5]` ($Z_{\mathrm{txt}}\approx 16.7287$), audio logits `[1.2, 0.8, 0.5, 0.1, -0.2, -0.6]` (baseline $Z_{\mathrm{aud}}\approx 9.6671$)—shifting audio logits up by `+2.0` multiplies $Z_{\mathrm{aud}}$ by $e^2 \approx 7.3891$ to `71.431`, draining text mass:

| Audio Logit Drift Regime | Audio Pool $Z_{\mathrm{aud}}$ | Leaked Audio Mass $P_{\mathrm{leak}}^{\mathrm{aud}}$ | Separate Text Loss | Unified Text Loss (Ratio) |
|---|---:|---:|---:|---:|
| **Zero drift (baseline)** | `9.667` | `36.62%` | `0.3171 nats` | `0.7732 nats` (`2.44×`) |
| **Uniform `+2.0` drift** | **`71.431`** | **`81.02%`** | **`0.3171 nats`** (immune) | **`1.9791 nats` (`6.24×`)** |

Accordingly, early-fusion unified heads (Chameleon, `2405.09818`) require two stabilizers—**`QK-Norm`** (normalizing queries and keys before dot products to stop logit growth) and **`z-loss`** (penalizing $\lambda_z\log^2 Z_{\mathrm{uni}}$ to pin the total pool near 1)—whereas Kimi-Audio's separate parallel heads eliminate denominator coupling structurally.

<a name="sec-6-2-5"></a>

### 6.2.5 Failure Boundary

> **Failure Boundary**: When high-rate audio tokens vastly outnumber text in a unified vocabulary without heavy text replay, partition competition induces text degradation (voice tax); ultra-low-bitrate single codebooks (`175 bps`) also cannot faithfully preserve overlapped speech, instruments, or rich ambient acoustics.

---

<a name="sec-6-3"></a>

## 6.3 Decoupled Thinker–Talker Dual Systems & 3D Time-Aligned RoPE (TMRoPE)

Unified vocabularies invite voice tax, yet reverting to classic `ASR → LLM → TTS` cascades erases paralinguistic cues and ambient sounds at the text bottleneck. Dual-brain decoupling plus a 3D wall-clock solves both "how the vocal cerebellum reads tone" and "how mismatched audio/video rates lock onto one timeline."

<a name="sec-6-3-1"></a>

### 6.3.1 Thinker–Talker Bridging & the Talker+MTP Pipeline

> **Intuition Anchor**: The Thinker is the multimodal reasoning cortex; the Talker is the vocal cerebellum that turns thoughts into speech. Unlike a text cascade, the Talker reads a side-channel carrying paralinguistic hidden states or raw audiovisual features alongside text.

Given aligned multimodal input $\mathbf{Z}_{\mathrm{omni}}$, the Thinker autoregressively generates text reasoning and replies:

$$
\begin{aligned}
\mathbf{h}_i^{\mathrm{think}}
  &= \mathrm{Thinker}_{\theta_T}\!\left(\mathbf{Z}_{\mathrm{omni}},\, w_{<i}\right)
     \in \mathbb{R}^{d_T}, \\
P_{\mathrm{think}}\!\left(w_i \;\middle|\; w_{<i}, \mathbf{Z}_{\mathrm{omni}}\right)
  &= \operatorname{softmax}\!\left(\mathbf{W}_{\mathrm{txt}} \mathbf{h}_i^{\mathrm{think}}\right)_{w_i}
\end{aligned} \tag{6-17}
$$

> **Symbol Gloss**: $\mathbf{Z}_{\mathrm{omni}}$ is aligned multimodal input; $\theta_T, d_T$ are Thinker parameters and width; $\mathbf{h}_i^{\mathrm{think}}\in\mathbb{R}^{d_T}$ is step-$i$ top state; $\mathbf{W}_{\mathrm{txt}}\in\mathbb{R}^{|\mathcal{V}_{\mathrm{txt}}|\times d_T}$ projects to discrete text token $w_i$.

Acoustic conditioning evolved across two generations: **Qwen2.5-Omni** (`2503.20215`) passed top Thinker hidden states $\mathbf{h}_i^{\mathrm{think}}$ plus text embeddings to the Talker; [Qwen3-Omni](https://arxiv.org/html/2509.17765v1) (`2509.17765`) switched to streaming discrete text $w_i$ plus direct front-end multimodal features $\mathbf{Z}_{\mathrm{mm}}$. This brings two major benefits: (1) top-layer states wash out subtle acoustic detail after dozens of reasoning layers, whereas raw front-end features preserve tone and ambience intact; (2) passing discrete text lets production pipelines insert Chapter 5's Pre-TTS hygiene or rewrite layer before speaking:

$$
\begin{aligned}
\mathbf{c}_i
  = \phi_{\mathrm{bridge}}\!\Big(
    \mathbf{h}_i^{\mathrm{think}}\ \text{or}\ \mathbf{Z}_{\mathrm{mm}},\;
    \mathbf{E}_{\mathrm{txt}}(w_i)
  \Big) \in \mathbb{R}^{d_S}
\end{aligned} \tag{6-18}
$$

> **Symbol Gloss**: $\mathbf{c}_i\in\mathbb{R}^{d_S}$ is step-$i$ acoustic conditioning fused by $\phi_{\mathrm{bridge}}$ into Talker width $d_S$; $\mathbf{Z}_{\mathrm{mm}}$ is direct front-end multimodal context.

At each audio frame $t$, the Talker reads available conditions up to monotonic cursor $\pi(t)$ (e.g., `t=1..3 → word 1`, `t=4..6 → word 2`) to predict primary code `CB0` (switching here to 0-based `CB0..15`, matching 1-based `CB1..CBQ` in §6.1). A compact 5-layer **Multi-Token Prediction (MTP) sub-network** then completes residuals `CB1..15` inside the same frame—despite borrowing the LLM "MTP" name, in Talker it runs as a lightweight sequential autoregressive mini-stack (see the product $\prod_{q=1}^{Q-1}$ below), not blind parallel prediction:

$$
\begin{aligned}
P_{\mathrm{talk}}\!\left(\mathbf{a}_{1:T_a} \;\middle|\; \mathbf{c}_{1:L_y}\right)
  &= \prod_{t=1}^{T_a}
     P_{\theta_S}\!\left(a_{t,0} \;\middle|\; \mathbf{a}_{<t},\, \mathbf{c}_{\le \pi(t)}\right) \\
  &\quad \cdot \prod_{q=1}^{Q-1}
     P_{\theta_{\mathrm{MTP}}}\!\left(a_{t,q} \;\middle|\; \mathbf{h}_t^{\mathrm{talk}},\, a_{t,<q}\right)
\end{aligned} \tag{6-19}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\mathbf{h}_i^{\mathrm{think}},\ \mathbf{Z}_{\mathrm{mm}}$ | Input | Top Thinker hidden state or direct front-end audiovisual features | $\mathbf{h}_i^{\mathrm{think}}\in\mathbb{R}^{d_T}$, Thinker width $d_T$ |
| $L_y,\ \mathbf{c}_i,\ \pi(t)$ | State / Control | Output text length, step-$i$ conditioning, and streaming read cursor | $L_y\in\mathbb{Z}_{>0}$; $\mathbf{c}_i\in\mathbb{R}^{d_S}$; e.g., `t=1..3 → word 1` |
| $\mathbf{h}_t^{\mathrm{talk}}$ | State | Talker frame-$t$ hidden state feeding the in-frame MTP sub-network | $\mathbf{h}_t^{\mathrm{talk}}\in\mathbb{R}^{d_S}$, Talker width $d_S$ |
| $\theta_T,\ \theta_S,\ \theta_{\mathrm{MTP}}$ | Params | Separate parameter groups for Thinker, Talker, and 5-layer MTP | Enables gradient isolation and disaggregated serving |
| $a_{t,0},\ a_{t,1:Q-1}$ | Target | Primary Talker code `CB0` and 5L-MTP sequential residuals `CB1..15` | 0-based discrete integer codes |

> **30-Second Hand Calculation**: Instantiate Eq. (6-18) as $\mathbf{c}_i=\alpha\mathbf{h}_i^{\mathrm{think}}+(1-\alpha)\mathbf{e}_{\mathrm{txt}}$ (`E06-09`). Two replies share identical text *"Great job"*, yet sincere vs. sarcastic Thinker states are $[0.8, 0.6, 0.4, 0.2]^\top$ and $[-0.8, -0.6, 0.4, 0.2]^\top$ (distance $\sqrt{1.6^2+1.2^2} = \mathbf{2.0}$). At $\alpha=0$ (text cascade), Talker conditioning distance collapses to **`0.0`**; at $\alpha=0.5$, it preserves **`1.0`**. Zero gradient flow $\nabla_{\theta_T}\mathcal{L}_{\mathrm{talk}}=\mathbf{0}$ holds only when every differentiable bridge back to Thinker is cut via `stop_gradient` / `detach()`, and text capability must still be re-benchmarked.

![Figure 102: Qwen3-Omni Sparse MoE Thinker–Talker Omni Architecture with Direct Discrete Text & Multimodal Feature Bridges](../figures_en/fig102_concept_thinker_talker_qwen3.png)

**Three Steps to Read Figure 102**: (1) Audio enters **AuT (~0.6B)** ($8\times$ strided to `12.5 Hz`) and video enters **Qwen3-VL (~543M)**, merging via interleaved `TM-RoPE [24,20,20] · 80 ms` into **Thinker (30.5B-A3.3B MoE)**. (2) Blue dashed arrows stream discrete words $w_i$ while green solid arrows pipe raw front-end features $\mathbf{Z}_{\mathrm{mm}}$. (3) **Talker (3B-A0.3B)** $\to$ **5L MTP (~80M)** $\to$ **Code2Wav (~200M causal conv)** renders `24 kHz` waveforms in one shot, with [Report Table 2](https://arxiv.org/html/2509.17765v1#S2.T2) estimating `234 ms` single-stream cold TTFA (`728 ms` at 4 streams, excluding client jitter buffer).

Open-source dual-brain engineering split into three main tracks (earlier transitional prototypes `VITA-1.5 / Ola / OpenOmni` archived in [`ecosystem.html`](../site_en/ecosystem.html)):

| Open-Source Engineering Track | Representative Models & Licenses | Key Architectural Differentiator |
|---|---|---|
| **Stage-frozen LLM backbone** | **Freeze-Omni** (`2411.00774`), **LLaMA-Omni 2** (`2505.02625`) | Freezes LLM weights in Stage II, training streaming speech modules only |
| **Dual-rate & long-audio decoupling** | **Fun-Audio-Chat** (`2512.20156`, Apache-2.0), **MGM-Omni** (`2509.25131`) | Dual frame rates bridge rate mismatch; MGM handles `>1 h` input / `>10 min` output |
| **Compact edge full-duplex** | **MiniCPM-o 4.5** (`2604.27393`, Apache-2.0, 9B) | **SigLIP 2 + Whisper-medium + Qwen3-8B + CosyVoice2** for proactive edge duplex |

<a name="sec-6-3-2"></a>

### 6.3.2 3D Time-Aligned Rotary Position Embedding (TMRoPE)

> **Intuition Anchor (64 Clock Hands Split Across Three Dials)**: First recall 1D RoPE—it pairs $d_h=128$ dimensions into **64 spinning clock hands** running at different speeds, where fast "second hands" resolve adjacent words and slow "hour hands" track long-range spans. Plain 1D RoPE only counts sequence indices, so packing `1,024` video tokens (`2 s, 2 fps, 16×16`) before `50` audio tokens (`25 Hz`) tears simultaneous sight and sound apart by hundreds of indices. **3D TMRoPE** deals those 64 clock hands across three dials (time, height, width) on one shared wall-clock so simultaneous audio and video share the exact same time tick $p_t$.

Split head dimension $d_h=128$ (64 2D rotation hands) into time, height, and width blocks (Qwen2.5 `[16, 24, 24]` example):

$$
\begin{aligned}
\mathbf{R}_{\Theta}(\mathbf{p}) = \operatorname{diag}\!\Big(
&\mathbf{R}_{\Theta^{(t)}}(p_t)_{[32\ \mathrm{dims}]},\;
\mathbf{R}_{\Theta^{(h)}}(p_h)_{[48\ \mathrm{dims}]}, \\
&\mathbf{R}_{\Theta^{(w)}}(p_w)_{[48\ \mathrm{dims}]}\Big) \in \mathbb{R}^{128 \times 128}
\end{aligned} \tag{6-20}
$$

> **Symbol Gloss**: $\mathbf{R}_{\Theta}(\mathbf{p})$ is a block-diagonal orthogonal rotation matrix (16 time pairs = 32 dims, 24 height = 48 dims, 24 width = 48 dims; $\mathbf{R}^\top\mathbf{R}=\mathbf{I}$); $\Theta = (\Theta^{(t)}, \Theta^{(h)}, \Theta^{(w)})$ holds geometric angular frequencies $\theta_j = B_{\mathrm{rope}}^{-2j/d_h}$ ($j\in\{0,\dots,63\}$) with RoPE base $B_{\mathrm{rope}} = 10^4$.

All three modalities receive 3D coordinates driven by a unified physical tick $\Delta t_{\mathrm{tick}}$ (offset $p_0$ continues cleanly after prior system prompt tokens so AV coordinates never collide with preceding text):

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

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\mathbf{p}=(p_t,p_h,p_w)$ | Input | 3D physical space-time token coordinates (time, row, col) | Non-negative integer triple |
| $\Theta,\ \Theta^{(t)},\ \Theta^{(h)},\ \Theta^{(w)}$ | Control | Full and per-axis RoPE angular frequency sets | $\mathrm{rad/step}$, base $B_{\mathrm{rope}}=10^4$ |
| $B_{\mathrm{rope}}$ | Control | RoPE base determining longest rotational wavelength | Positive constant, default $10^4$ |
| $n,\ r,\ c$ | Input | Text index and 2D video patch row/column indices | Non-negative integers |
| $\Delta t_{\mathrm{tick}}$ | Control | Physical wall-clock duration per tick | Qwen2.5 `40 ms`, Qwen3 `80 ms`, Qwen3.5 `160 ms` |
| $t_{\mathrm{c}},\ p_0$ | Input | Physical event timestamp (`s`) and prior prompt offset | $t_{\mathrm{c}}\ge 0$, $p_0\in\mathbb{Z}_{\ge 0}$ (avoids text collisions) |

> **30-Second Hand Calculation**: (1) **4D toy rotation**: $\mathbf{q}=[1,0,1,0]^\top$ with $\theta_t=\pi/2,\ \theta_h=\pi/4$ at $(p_t=1,p_h=2)$ turns time by $\phi_t = 90^\circ$ and height by $\phi_h = 90^\circ$; multiplying each pair by $\begin{bmatrix}0 & -1 \\ 1 & 0\end{bmatrix}\begin{bmatrix}1 \\ 0\end{bmatrix} = \begin{bmatrix}0 \\ 1\end{bmatrix}$ yields $[0,1,0,1]^\top$ with zero cross-talk. (2) **4-second AV interleaving (`E06-11`)**: each 2 s chunk packs 1,024 video then 50 audio tokens; at $t_{\mathrm{c}}=1.0\ \mathrm{s}$, 1D indexing puts video at `#512` and audio at `1024+25 = #1049` (a **`537`-token gap**, `1,024` at chunk start), whereas `40 ms` 3D TMRoPE assigns both $p_t = \mathbf{25}$ ($\Delta p_t = 0$).

**Two Key Design Questions**:

- **Why set audio to `(p_t, p_t, p_t)` instead of `(p_t, 0, 0)`?** Zeroing the spatial axes wastes 75% of rotary capacity and cripples long-range pure-audio resolution, whereas placing audio on the diagonal recovers full-capacity 1D RoPE for audio-only attention while locking $\Delta p_t=0$ against video.
- **Why does contiguous `[16,24,24]` wrap in `2.18 s` while interleaved `[24,20,20]` spans `>47 min`?** The answer is **second-hand vs. hour-hand card dealing**. Ordered from fastest to slowest ($j=0\dots 63$), hand $j$ completes one full turn every $2\pi/\theta_j = 2\pi\cdot 10000^{2j/128}$ ticks. Contiguous `[16,24,24]` gave all 16 fastest "second hands" ($j=0\dots 15$) to time and all slow hands to image height/width, capping time's slowest hand ($j=15$) at $2\pi\cdot 10000^{30/128}\approx \mathbf{54.4}$ ticks (`2.18 s` at `40 ms`/tick) before wrapping around! **Qwen3-Omni** deals fast, medium, and slow hands round-robin across `(t, h, w)` (**interleaved `[24,20,20]`** on an `80 ms` clock, locking 1:1 with `12.5 Hz` AuT and removing 2 s hard chunks), handing time the slowest "hour hands" for wavelengths spanning **`>47 min`**. Meanwhile, `floor` quantization error stays in $[0,\Delta t_{\mathrm{tick}})$, matching broadcast EBU R37 ($[-60,+40]\ \mathrm{ms}$) and ITU-R BT.1359-1 ($[-125,+45]\ \mathrm{ms}$) on the positive side at `40 ms`.

<details data-pdf-mode="open-compact">
<summary>Derivation Proof: 3D TMRoPE 1D Degeneration & 3D Shift Invariance (Eq. 6-22)</summary>

Let $\mathbf{R}_2(\phi)=\begin{bmatrix}\cos\phi & -\sin\phi \\ \sin\phi & \cos\phi\end{bmatrix}$ be the 2D rotation matrix and partition $\mathbf{q}=(\mathbf{q}^{(t)},\mathbf{q}^{(h)},\mathbf{q}^{(w)})$ and $\mathbf{k}=(\mathbf{k}^{(t)},\mathbf{k}^{(h)},\mathbf{k}^{(w)})$. Using $\mathbf{R}_2(\phi)^\top \mathbf{R}_2(\psi) = \mathbf{R}_2(\psi - \phi)$ block by block:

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

The dot product depends strictly on relative offset $\mathbf{p}_k-\mathbf{p}_q$. Pure text `(37,37,37)` matches 1D RoPE with `0.0` error, and joint 3D shift `(+15,+4,+7)` preserves double-precision inner products to `7.11e-15` (`E06-10`).

</details>

![Figure 21: Qwen2.5-Omni Baseline 3D TMRoPE 40 ms Four-Track Alignment & mrope_section 16-24-24 Wavelength Spectrum](../figures_en/fig21_ch04_tmrope_40ms_timeline.png)

**Three Steps to Read Figure 21**: (1) Panel `(a)` aligns four tracks on a `40 ms` clock (`25 Hz` steps by 1, `12.5 Hz` by 2; Qwen3's `80 ms` steps 1:1 without 2 s chunking; half-ticks `1.5/3.5 s` floor to `37/87`, labeled nearest-even `38/88` on the plot). (2) Panel `(b)` shows contiguous `[16,24,24]` trapping time in high frequencies, while interleaved `[24,20,20]` spans the full low-frequency tail. (3) Compare Figure 103 below for the 3D coordinate cube.

![Figure 103: 3D TMRoPE Coordinate Cube, 2-Second Interleaving Protocol & 1D Index-Gap Comparison](../figures_en/fig103_concept_tmrope_3d_cube.png)

**Three Steps to Read Figure 103**: (1) Panel `(a)` sends text and audio along the purple diagonal while video frames slice perpendicularly across time. (2) Top/middle of `(b)` show the `32+48+48` split and `2 s` interleaving layout. (3) The yellow callout contrasts `537`-token 1D drift at $t=1.0\ \mathrm{s}$ against $\Delta p_t=0$ under 3D TMRoPE.

<a name="sec-6-3-3"></a>

### 6.3.3 Dual-System KV Cache Memory Budget: Why Hybrid Linear Attention Becomes Inevitable

Decoupled dual systems maintain three simultaneous state caches. In BF16 ($b=2\ \mathrm{B}$), total KV bytes (binary $\mathrm{MiB}=2^{20}\ \mathrm{B},\ \mathrm{GiB}=2^{30}\ \mathrm{B}$) equal:

$$
\begin{aligned}
M_{\mathrm{KV}}^{\mathrm{omni}}
&= 2 L_T B H_{\mathrm{kv}}^{(T)} S_{\mathrm{think}} d_h^{(T)} b
+ 2 L_S B H_{\mathrm{kv}}^{(S)} S_{\mathrm{talk}} d_h^{(S)} b \\
&\quad + 2 L_E B H_{\mathrm{kv}}^{(E)} S_{\mathrm{win}} d_h^{(E)} b
\end{aligned} \tag{6-23}
$$

> **Symbol Gloss**: Factor $2$ accounts for K and V; $L, H_{\mathrm{kv}}, d_h$ are layer count, KV heads, and head dim for Thinker ($T$), Talker ($S$), and sliding-window encoder ($E$); $B$ is concurrency; $S_{\mathrm{think}}, S_{\mathrm{talk}}$ are accumulated context lengths (tokens), whereas encoder window $S_{\mathrm{win}}$ stays $O(1)$; $b$ is bytes per element (`2 B` in BF16).

For `E06-12`'s single-stream BF16 audio session, the dual-system KV ledger breaks down cleanly:

| Module (Layers / KV Heads / Head Dim) | Size / Token | Write Rate | `1 min` VRAM | `10 min` VRAM | `60 min` VRAM (Share) |
|---|---:|---:|---:|---:|---:|
| **Thinker (48L, $H_{\mathrm{kv}}=4, d_h=128$)** | `96 KiB` | `16 tok/s` | `90.00 MiB` | `900.00 MiB` | `5,400.00 MiB` (`79.82%`) |
| **Talker (24L, $H_{\mathrm{kv}}=4, d_h=128$)** | `48 KiB` | `8 tok/s` (50% duty) | `22.50 MiB` | `225.00 MiB` | `1,350.00 MiB` (`19.95%`) |
| **AuT Encoder (32L, 8 s cap = 100 fr)** | Capped window | Constant $O(1)$ | `15.62 MiB` | `15.62 MiB` | `15.62 MiB` (`0.23%`) |
| **Single-Stream Audio Total** | — | — | **`128.12 MiB`** | **`1,140.62 MiB`** | **`6.6071 GiB` (`100%`)** |

Adding `2 fps` video (`64 tok/frame`, i.e., $+128\ \mathrm{tok/s}$) jumps Thinker from `16` to `144 tok/s`—multiplying its rate by $(16 + 128)/16 = \mathbf{9\times}$ (`8,100 MiB` for Thinker alone in 10 min; **`8.15 GiB`** total per stream). Eight concurrent AV streams shatter a 24 GiB GPU immediately, motivating §6.4.3's fixed-size magnetic blackboard.

<a name="sec-6-3-4"></a>

### 6.3.4 Failure Boundary

> **Failure Boundary**: Decoupled dual systems suffer an acoustic feedback blind spot—if Talker's barge-in truncation point is not written back to Thinker history, the cortex does not know which word the user actually heard (Chapters 9–10); a `40 ms` clock also blurs sub-frame plosive transients.

---

<a name="sec-6-4"></a>

## 6.4 Sparse MoE, Gated DeltaNet Fixed Blackboards & Open Omni Ecosystem

<a name="sec-6-4-1"></a>

### 6.4.1 Sparse Top-$k$ MoE Routing, Active-Param Arithmetic & Engram Lookup Separation

> **Intuition Anchor**: Instead of waking an entire 100B-parameter library on every token, split the feed-forward network into $E$ specialist groups and wake only the top $k$ per step; better yet, offload high-frequency static facts into an $O(1)$ lookup memory (Engram) that skips matrix multiplication entirely.

Compute router probabilities $\mathbf{p}_i=\operatorname{softmax}(\mathbf{W}_r\mathbf{x}_i)$ for hidden state $\mathbf{x}_i\in\mathbb{R}^d$, select top-$k$ set $\mathcal{S}_k(\mathbf{x}_i)$, and **locally renormalize** (keeping only top-$k$ probabilities leaves a sum below 1; dividing by their sum prevents output amplitude shrinkage):

$$
\begin{aligned}
\tilde{g}_{i,e}
  &= \frac{p_{i,e}}{\sum_{j \in \mathcal{S}_k(\mathbf{x}_i)} p_{i,j}}, \\
\mathbf{y}_i
  &= \sum_{e \in \mathcal{S}_k(\mathbf{x}_i)}
     \tilde{g}_{i,e}\,\mathrm{FFN}_e(\mathbf{x}_i)
\end{aligned} \tag{6-24}
$$

> **Symbol Gloss**: $\mathbf{W}_r\in\mathbb{R}^{E\times d}$ is the router projection, $d$ is hidden width, $p_{i,e}$ is expert $e$'s routing probability, $\tilde{g}_{i,e}$ are locally renormalized weights summing to $1$, $\mathbf{y}_i\in\mathbb{R}^d$ is layer output, and $\mathrm{FFN}_e$ is expert $e$ (SwiGLU Gate/Up/Down takes $3 d d_{\mathrm{ff}}$ params per expert).

Without load balancing, routers collapse onto a few popular experts while starving the rest. **Why does Switch loss multiply non-differentiable hard dispatch share $f_e$ by differentiable soft mean probability $P_e$?** Headcount fraction $f_e$ cannot pass gradients by itself, so it acts as a crowding weight on differentiable $P_e$—the busier an expert gets, the harder gradients push its soft probability down; multiplying by $E$ pins perfectly uniform routing ($f_e = P_e = 1/E$) to exactly $E\cdot E\cdot(1/E)^2 = 1$:

$$
f_e = \frac{1}{k N}\sum_{i=1}^{N}\mathbb{I}\!\left[e \in \mathcal{S}_k(\mathbf{x}_i)\right], \quad
P_e = \frac{1}{N}\sum_{i=1}^{N} p_{i,e}, \quad
\mathcal{L}_{\mathrm{aux}} = E \sum_{e=1}^{E} f_e P_e \tag{6-25}
$$

> **Symbol Gloss**: $\mathbb{I}[\cdot]\in\{0,1\}$ is the indicator function; $f_e$ is hard dispatch fraction (non-differentiable crowding weight) and $P_e$ is mean soft probability (carries gradients). Uniform routing gives $\mathcal{L}_{\mathrm{aux}}=1$ and single-expert collapse nears $E$; because $f_e$ and $P_e$ are distinct vectors, slight wins with misaligned probabilities can dip their inner product below $1/E$ (counterexample `<1` in `E06-13`).

$$
\rho_{\mathrm{FFN}} = \frac{k}{E}, \qquad \mathrm{Speedup}_{\mathrm{FFN}} = \frac{E}{k} \tag{6-26}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\mathbf{W}_r,\ \mathbf{y}_i$ | Params / Target | Router projection matrix and MoE output vector | $\mathbf{W}_r\in\mathbb{R}^{E\times d}$, $\mathbf{y}_i\in\mathbb{R}^d$ |
| $d,\ d_{\mathrm{ff}}$ | Structure | Hidden width and per-expert FFN intermediate width | Positive integers (Qwen3-Omni Thinker: $2048,\ 768$) |
| $p_{i,e},\ \mathbb{I}[\cdot]$ | State | Expert-$e$ router probability and indicator function | $p_{i,e}\in(0,1)$, $\mathbb{I}[\cdot]\in\{0,1\}$ |
| $E,\ k$ | Control | Total experts per layer and active experts per token | Integers, $1\le k\le E$ |
| $\rho_{\mathrm{FFN}}$ | Target | Active FFN ratio (overall speedup capped by Amdahl's law: dense attention/LM-head stays unshrunk) | Dimensionless $k/E$ |
| $\mathrm{Speedup}_{\mathrm{FFN}}$ | Target | Ideal FFN compute speedup over same-total-size dense FFN | Multiplier $E/k$ |

> **30-Second Hand Calculation & Parameter Ledger**: (1) Top-2 over `[0.50, 0.30, 0.15, 0.05]` renormalizes experts 0 and 1 to `0.625` and `0.375`. (2) Compare Qwen3-Omni Thinker (48L, $d=2048, E=128$, Top-8, $d_{\mathrm{ff}}=768$, `4.72 M`/expert, `E06-14`) against Qwen3.8-Omni-Flash (`51.2 B` Engram uses $O(1)$ lookup with zero dense matmuls):

| Flagship Trunk | Trunk / External Lookup Params | Active Compute Params | Trunk Active / Stored Active | Ideal FFN Speedup |
|---|---:|---:|---:|---:|
| **Qwen3-Omni Thinker** | `30.53 B` / `0` | **`3.35 B`** | `10.97%` / `10.97%` | `16.0×` (`128/8`) |
| **Qwen3.8-Omni-Flash** | `125.0 B` / **`51.2 B` Engram** | **`~6.0 B`** | `4.80%` / **`3.41%`** (of `176.2 B`) | Lookup adds 0 matmuls |

**How does Engram external lookup work?** For static factual recall like entity names or dates, Engram hashes local contiguous N-gram token windows through multiple hash functions into integer table indices, fetches static memory vectors in $O(1)$, and gates them back into the residual stream—decoupling static memory capacity from per-step matrix-multiply FLOPs.

![Figure 23: Total vs. Active Parameters of Dense & Sparse MoE Omni Flagships and Static VRAM vs. Active-Param Scatter](../figures_en/fig23_ch04_moe_active_params.png)

**Three Steps to Read Figure 23**: (1) Panel `(a)` contrasts 100%-active dense models against `5%–15%`-active sparse MoE. (2) Panel `(b)` places sparse MoE in the lower-right sweet spot (high capacity, low decode latency). (3) Two hardware red lines: full Qwen3-Omni-Instruct (`~35.3B`) needs `~65.75 GiB` in BF16, leaving only `14.25 GiB` on an 80 GiB GPU for KV and runtime; and under batch size $B$, a single sample misses a given expert with probability $1-k/E$, all $B$ independent samples miss it with probability $(1-k/E)^B$, so the expected fraction touched at least once is **$1-(1-k/E)^B$**—at $E=128,k=8$, $B=1$ touches `6.25%` while $B=64$ hits **`98.4%`**, saturating memory bandwidth anyway.

<a name="sec-6-4-2"></a>

### 6.4.2 Four Generations of Qwen-Omni: From Dense to MoE + Gated DeltaNet + Engram

From Qwen2.5 to Qwen3, three bottlenecks fell in order: (1) native **AuT (~0.6B, 12.5 Hz)** trained on 20M hours replaced Whisper (dynamic `1–8 s` windows, `>40 min` understanding); (2) full-MoE Thinker (30.5B-A3.3B) + Talker (3B-A0.3B) + 5L MTP, alongside open Apache-2.0 **`Qwen3-Omni-30B-A3B-Captioner`**; (3) zero-lookahead causal conv **Code2Wav (~200M)** upsampling $1{,}920\times$ straight to `24 kHz`, replacing sliding DiT's `48`-token (`960 ms`) wait (upsampling chain and latency in [Chapter 3 §3.5.4](03_neural-codecs-tokenizers.md#sec-3-5-4) and [`E03-16`](03_neural-codecs-tokenizers.md#e03-16)).

| Dimension | Qwen2.5-Omni (`2503.20215`) | Qwen3-Omni (`2509.17765`) | Qwen3.5-Omni (`2604.15804`) | Qwen3.8-Omni-Flash (`2609.25611`) |
|---|---|---|---|---|
| **Openness & Endpoints** | 7B Apache-2.0 / 3B NC | Open (Apache-2.0, incl. Captioner) | Closed API (public report) | Closed API: text `flash` / `2026-12-23` voice `flash-realtime` |
| **Scale** | 7B dense (~11B total) | 30.5B-A3.3B (~35.3B total) | Hybrid MoE, 256K context | **`125B` trunk / `~6B` active (`4.80%`) + `51.2B` Engram** |
| **AV Front-End** | Whisper (25 Hz) + Qwen-ViT | AuT (12.5 Hz) + Qwen3-VL (543M) | AuT **6.25 Hz (160 ms)** | General AuT + FOA Spatial AuT |
| **Backbone & Vocoder** | Full GQA · 40 ms $\to$ DiT | MoE · 80 ms interleaved $\to$ Code2Wav | 3:1 Gated DeltaNet + ARIA | **Gated DeltaNet + QSA** + 1M window |

> **Table Acronyms**: **QSA (Qwen Sparse Attention)** upgrades the full-attention layers in the hybrid stack with a lightweight micro-block indexer that dynamically picks the most relevant context blocks before exact attention, scaling multimodal context cleanly to 1M tokens; **FOA (First-Order Ambisonics)** is a 4-channel spatial soundfield format detailed below and in Chapter 18.

<a name="sec-6-4-3"></a>

### 6.4.3 `[★★ Advanced]` Gated DeltaNet Fixed-Size Magnetic Blackboard & ARIA

> **Intuition Anchor**: Standard Softmax attention is a notebook that appends pages forever—an hour-long 256K session swamps VRAM with tens of GiB of past pages. Gated DeltaNet uses a **fixed-size magnetic blackboard** $\mathbf{S}_t$: when new data arrives, it reads the old value at address key $\mathbf{k}_t$, computes the delta "new minus old", and overwrites in place so VRAM never grows with duration.

**Step 1: One-line associativity trick (scalar inner product vs. matrix outer product)**. Standard attention's $\exp(\mathbf{k}_\tau^\top \mathbf{q}_t)$ traps $\mathbf{k}_\tau$ and $\mathbf{q}_t$ inside a nonlinear exponential so parentheses cannot move. Drop softmax, and associativity shifts the parentheses left—notice the two dimensions carefully: $(\mathbf{k}_\tau^\top \mathbf{q}_t)$ is a row-times-column **scalar inner product** (1 real number), whereas $(\mathbf{v}_\tau \mathbf{k}_\tau^\top)$ is a column-times-row **$d_v\times d_k$ matrix outer product** accumulated into fixed-size matrix $\mathbf{S}_t$:

$$
\begin{aligned}
\mathbf{o}_t
  &= \sum_{\tau \le t} \mathbf{v}_\tau (\mathbf{k}_\tau^\top \mathbf{q}_t) \\
  &= \left(\sum_{\tau \le t} \mathbf{v}_\tau \mathbf{k}_\tau^\top\right)\mathbf{q}_t
   = \mathbf{S}_t \mathbf{q}_t
\end{aligned} \tag{6-27}
$$

> **Symbol Gloss**: $\tau\in\{1,\dots,t\}$ indexes past steps; $\mathbf{q}_t, \mathbf{k}_\tau\in\mathbb{R}^{d_k}$ are query and key; $\mathbf{v}_\tau\in\mathbb{R}^{d_v}$ is value; $\mathbf{o}_t\in\mathbb{R}^{d_v}$ is output; $\mathbf{k}_\tau^\top\mathbf{q}_t\in\mathbb{R}$ is a scalar inner product while $\mathbf{v}_\tau\mathbf{k}_\tau^\top\in\mathbb{R}^{d_v\times d_k}$ is a matrix outer product, locking state storage at constant $O(d_v d_k)$.

**Step 2: From intuitive delta overwrite to the paper's matrix form**. Pure additive accumulation $\mathbf{S}_t=\mathbf{S}_{t-1}+\mathbf{v}_t\mathbf{k}_t^\top$ never erases, smearing repeated writes to the same key into crosstalk. **Gated DeltaNet** (`arXiv:2412.06464`) adds a global decay gate $\alpha_t$ and a targeted erase-write step $\beta_t$:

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

Line 1 shows the intuitive two-step rule—fade the whole board by $\alpha_t$, then read old content at $\mathbf{k}_t$ and apply the delta overwrite—and line 2 factors it into the original matrix update. Two vital details beginners always ask:

- **Why subtract $\alpha_t(\mathbf{S}_{t-1}\mathbf{k}_t)$ instead of raw $\mathbf{S}_{t-1}\mathbf{k}_t$?** Because the first term already faded the entire board into $\alpha_t\mathbf{S}_{t-1}$; the stale entry currently sitting in slot $\mathbf{k}_t$ is the decayed value $\alpha_t(\mathbf{S}_{t-1}\mathbf{k}_t)$, so subtracting it zeroes the old content cleanly at $\beta_t=1$.
- **Why enforce unit-norm keys $\|\mathbf{k}_t\|_2 = 1$?** Inspect the retention factor $1 - \beta_t\|\mathbf{k}_t\|_2^2$ in Eq. (6-29) below: only when $\|\mathbf{k}_t\|_2 = 1$ and $\beta_t\in[0,1]$ does old content damp smoothly to zero; if $\|\mathbf{k}_t\|_2 > 1$, the factor can turn below $-1$, flipping and amplifying old values into numerical blow-up.

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\mathbf{S}_{t-1},\ \mathbf{S}_t$ | State | Previous and updated fixed-size magnetic blackboard | $\in\mathbb{R}^{d_v\times d_k}$, kept in FP32 fixed VRAM |
| $\mathbf{k}_t$ | Input | $L_2$-normalized slot address key (prevents coefficient blow-up) | Unit vector $\in\mathbb{R}^{d_k}$, $\Vert \mathbf{k}_t\Vert _2 = 1$ |
| $\mathbf{v}_t$ | Input | New value vector written to slot $\mathbf{k}_t$ | Vector $\in\mathbb{R}^{d_v}$ |
| $\mathbf{q}_t,\ \mathbf{o}_t$ | Input / Target | Current query key and read-out value vector | $\mathbf{q}_t\in\mathbb{R}^{d_k}$, $\mathbf{o}_t\in\mathbb{R}^{d_v}$ |
| $\alpha_t,\ \beta_t$ | Control | Global retention gate and targeted overwrite strength | Scalars $\in[0, 1]$ predicted dynamically |
| $\mathbf{S}_{t-1}\mathbf{k}_t$ | State | Old value read from board at address $\mathbf{k}_t$ | Vector $\in\mathbb{R}^{d_v}$ |
| $\mathbf{I}$ | State | Identity matrix protecting slots orthogonal to $\mathbf{k}_t$ | $\in\mathbb{R}^{d_k\times d_k}$ |

> **30-Second Hand Calculation**: Start with $2\times 2$ board $\mathbf{S}_{t-1}=\begin{bmatrix}2 & -1 \\ 4 & 3\end{bmatrix}$—slot 1 ($\mathbf{e}_1=[1,0]^\top$) holds `"Beijing"` `[2, 4]`, slot 2 ($\mathbf{e}_2=[0,1]^\top$) holds `"tomorrow"` `[-1, 3]`. Overwrite slot 1 ($\mathbf{k}_t=[1,0]^\top$) with `"Shanghai"` $\mathbf{v}_t=[5, -2]^\top$ (`E06-16`):

| Update Step | Full Overwrite ($\alpha=1.0,\ \beta=1.0$) | Soft Update ($\alpha=0.9,\ \beta=0.5$) | Naive Additive (No Erase) |
|---|---|---|---|
| **1. Decayed old slot 1** | `[2.0, 4.0]` | `0.9×[2, 4] = [1.8, 3.6]` | `[2.0, 4.0]` (no decay) |
| **2. Delta write term** | `1.0×([5,-2]-[2,4]) = [3.0, -6.0]` | `0.5×([5,-2]-[1.8,3.6]) = [1.6, -2.8]` | Directly adds `[5.0, -2.0]` |
| **3. New slot 1 (Shanghai)** | **`[5.0, -2.0]`** (exact) | **`[3.4, 0.8]`** (blended) | **`[7.0, 2.0]`** (smeared crosstalk) |
| **4. New slot 2 (tomorrow)** | **`[-1.0, 3.0]`** (zero crosstalk) | **`[-0.9, 2.7]`** (global fade only) | `[-1.0, 3.0]` |

<details data-pdf-mode="open-compact">
<summary>Derivation Proof: Distributivity Equivalence of Delta Rule & Orthogonal Key Isolation (Eq. 6-29)</summary>

Expanding the second line of Eq. (6-28) separates global decay, targeted erasure, and new write:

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

Factoring $\beta_t(\cdot)\mathbf{k}_t^\top$ recovers the intuitive delta form (max element difference $2.22\times 10^{-16}$). At $\|\mathbf{k}_t\|_2=1$ and $\alpha_t=\beta_t=1$, old content vanishes completely (`E06-16`'s 4D example slashes readback error from additive attention's $\|\mathbf{v}_{\mathrm{old}}\|_2=\sqrt{14.25}\approx 3.7749$ to $1.11\times 10^{-16}$); any orthogonal key $\mathbf{k}_t^\top\mathbf{k}_\perp=0$ satisfies $\mathbf{S}_t\mathbf{k}_\perp=\alpha_t\mathbf{S}_{t-1}\mathbf{k}_\perp$ with zero crosstalk.

</details>

**Geometric capacity failure boundary: why Qwen3.5-Omni mandates a 3:1 hybrid backbone**: In $\mathbb{R}^{d_k}$, at most $d_k$ unit keys can be mutually orthogonal. Querying the $2\times 2$ board above with oblique key $\mathbf{k}'=[0.6,0.8]^\top$ ($(\mathbf{k}')^\top\mathbf{e}_1 = 0.6 \ne 0$) reads $\mathbf{S}_{t-1}\mathbf{k}' = [2\times 0.6 + (-1)\times 0.8,\; 4\times 0.6 + 3\times 0.8]^\top = \mathbf{[0.4,\, 4.8]^\top}$ before overwriting slot 1 and $\mathbf{S}_t\mathbf{k}' = [5\times 0.6 + (-1)\times 0.8,\; (-2)\times 0.6 + 3\times 0.8]^\top = \mathbf{[2.2,\, 1.2]^\top}$ afterward (collateral error `[1.8, -3.6]`). Once a long dialogue exceeds $d_k$ topics, oblique collisions are unavoidable; therefore **Qwen3.5-Omni** and **ZONOS3** stack **3 Gated DeltaNet layers + 1 full Softmax GQA layer** per 4-layer block—75% linear layers lock memory, 25% full attention guarantees needle-in-a-haystack recall.

![Figure 6-SVG-2: Gated DeltaNet Fixed-Size Magnetic Blackboard In-Place Overwrite & 3:1 Hybrid Backbone Stack](../figures_en/svg/svg_ch06_gated_deltanet.svg)

**Three Questions to Read the Vector Diagram Above**:

1. **What does left panel `(a)` depict?** Three teal $O(1)$ Gated DeltaNet layers sit beneath one purple $O(T)$ full-GQA layer in a repeating `3:1` block.
2. **How do steps ①→②→③ in `(b)` match the hand check?** ① Old board holds `[2,4]` and `[-1,3]`; ② reading along `k_t=[1,0]^T` computes delta `[3,-6]`; ③ green updated board writes `[5,-2]` cleanly into slot 1 with zero slot-2 crosstalk.
3. **What does the bottom red warning prove?** Additive attention smears into `[7,2]`, and exceeding $d_k$ orthogonal slots forces the 25% full-GQA layers to handle exact long-range retrieval.

The exact total state-memory budget of a 3:1 hybrid backbone is:

$$
\begin{aligned}
M_{\mathrm{KV}}^{\mathrm{hyb}}(S)
  &= \frac{1}{4} \cdot 2 L B H_{\mathrm{kv}} S d_h b \\
  &\quad + \frac{3}{4} \cdot L B H_{\mathrm{lin}} d_v d_k b_{\mathrm{state}}
\end{aligned} \tag{6-30}
$$

> **Symbol Gloss**: Term 1 is $1/4$ full-GQA layers (BF16, $b=2\ \mathrm{B}$) growing linearly in $S$; term 2 is $3/4$ linear layers (FP32, $b_{\mathrm{state}}=4\ \mathrm{B}$, $H_{\mathrm{lin}}$ heads) locked at constant VRAM.

> **30-Second Hand Calculation**: On a 48-layer model ($H_{\mathrm{kv}}=4, d_h=128$, BF16; 36 linear layers $H_{\mathrm{lin}}=16, d_k=d_v=128$, FP32, `E06-16`), one GQA layer costs `2 KiB/tok` while one DeltaNet layer costs a fixed `1,024 KiB` (`1.00 MiB`), giving break-even equation $2\ \mathrm{KiB}\cdot S^* = 1{,}024\ \mathrm{KiB} \Rightarrow S^* = \mathbf{512\ \mathrm{tokens}}$ (`~32 s`). At `256k` context, the single-stream VRAM ledger is:

| 48-Layer Backbone (`256k` Context, 1 Stream) | Full-Attn KV (BF16) | Linear State (FP32) | Total State VRAM | Saving vs. Full GQA |
|---|---:|---:|---:|---:|
| **Full 48-Layer GQA** | `24.0000 GiB` | `0.0000 GiB` | **`24.0000 GiB`** | `0.00%` (baseline) |
| **3:1 Hybrid (12 GQA + 36 DeltaNet)** | `6.0000 GiB` | `0.0352 GiB` (`36 MiB`) | **`6.0352 GiB`** | **`74.85%`** |

Compare the mechanism topology (Figure 152) and production 8-stream long-dialogue VRAM scaling (Figure 22):

![Figure 152: 3:1 Gated DeltaNet + Full-Attention Hybrid Backbone Topology & Fixed-State Overwrite Recursion](../figures_en/fig152_concept_hybrid_deltanet_kv_budget.png)

**Three Steps to Read Figure 152**: (1) Panel `(a)` lays out the repeating "3 green linear + 1 blue full attention" block. (2) Panel `(b)` visualizes Eqs. (6-28)–(6-29) in-place update $\mathbf{S}_{t-1}\to\mathbf{S}_t$ vs. $O(T)$ append growth. (3) Inside a `24 GiB` state budget at 256k context, full GQA runs 1 stream while 3:1 hybrid fits $\lfloor 24/6.0352\rfloor=3$ streams.

![Figure 22: 8-Stream Long-Dialogue VRAM Growth Across MHA, Dual Full-GQA, Moshi 4-Min Window & 3:1 Hybrid DeltaNet](../figures_en/fig22_ch04_dual_kv_memory.png)

**Three Steps to Read Figure 22** ($C=8$ streams, BF16): (1) Panel `(a)` shows dual full GQA breaching `24 GiB` at **~24 min**, while green `3:1 DeltaNet+GQA` stays under `15 GiB` through **60 min**. (2) Gold Moshi caps at `11.72 GiB` only by discarding history past 4 min. (3) Panel `(b)` cuts 30-min total VRAM from **`29.33 GiB`** down to **`7.54 GiB`**.

**ARIA adaptive interleaving & spatial hearing**: To stop fixed `1:2` interleaving from racing ahead on dense digits or piling long speech tails on slow phrasing, [Qwen3.5-Omni's ARIA](https://arxiv.org/html/2604.15804v1#S2.SS4) runs a **one-step lookahead test**—the **`+ 1`** in the numerator asks: "if we emit one more audio frame right now, will the prefix audio-to-text ratio exceed the global ratio $R_{\mathrm{global}}$?" If not, emit audio; otherwise emit text first:

$$
\begin{aligned}
\frac{N_{\mathrm{sp}}(\mathrm{prefix}) + 1}{N_{\mathrm{txt}}(\mathrm{prefix})}
  \le \frac{N_{\mathrm{sp}}^{\mathrm{total}}}{N_{\mathrm{txt}}^{\mathrm{total}}}
  = R_{\mathrm{global}}
\end{aligned} \tag{6-31}
$$

> **Symbol Gloss**: $N_{\mathrm{sp}}(\mathrm{prefix}), N_{\mathrm{txt}}(\mathrm{prefix})$ are emitted audio frames and text tokens so far; $R_{\mathrm{global}}$ is total audio-to-text ratio. For 3 words / 4 frames ($R_{\mathrm{global}}=4/3$), integer test $3(N_{\mathrm{sp}}+1)\le 4N_{\mathrm{txt}}$ traces all 7 steps cleanly (`E06-17` cuts digit overshoot to `0.0` and slow-speech trailing frames from `47` to `5`):

| Step | Current $(N_{\mathrm{txt}}, N_{\mathrm{sp}})$ | Test $3(N_{\mathrm{sp}}+1) \le 4 N_{\mathrm{txt}}$ | Emitted Token |
|---:|:---:|---|:---:|
| `1` | `(0, 0)` | $3 \le 0$ (False) | Text **`T1`** |
| `2` | `(1, 0)` | $3 \le 4$ (True) | Audio **`A1`** |
| `3` | `(1, 1)` | $6 \le 4$ (False) | Text **`T2`** |
| `4` | `(2, 1)` | $6 \le 8$ (True) | Audio **`A2`** |
| `5` | `(2, 2)` | $9 \le 8$ (False) | Text **`T3`** |
| `6` | `(3, 2)` | $9 \le 12$ (True) | Audio **`A3`** |
| `7` | `(3, 3)` | $12 \le 12$ (True) | Audio **`A4`** |

Meanwhile, [Qwen3.8-Omni-Flash](https://arxiv.org/html/2609.25611v1#S2.SS1) adds a **Spatial AuT** reading First-Order Ambisonics (FOA) complex STFTs for directional phase ([Chapter 18 `E18-08`](18_spatial-array-enhancement-bridge.md#e18-08)).

<a name="sec-6-4-4"></a>

### 6.4.4 `[★★ Advanced]` MiMo-Audio: 4× Patch Encoding & Emergent Audio ICL

Xiaomi **MiMo-Audio** (`arXiv:2512.23808`, Apache-2.0) uses a 6-layer Patch Encoder ($P=4$) to compress `25 Hz × 8` RVQ (`200 tok/s`; tokenizer trained with 20 layers `[1024,1024,128×18]`, first 8 fed into 7B) down to **`6.25 Hz`** (`160 ms`/patch) matching text density. Packing $P=4$ frames $\times Q=8$ layers (`32` codes) into one step shrinks length $32\times$ vs. Flatten and cuts quadratic self-attention by $(P\times Q)^2 = 32^2 = \mathbf{1{,}024\times}$ (`E06-05`), unlocking emergent **audio in-context learning (Audio ICL**—imitating a new audio task from a few in-prompt examples without updating weights) across >100M hours of pretraining (followed by `MiMo-V2-Omni / V2.5`):

<details data-pdf-mode="open-compact">
<summary>Derivation Proof: MiMo-Audio Two-Stage Patch Encoder & Patch Decoder Factorization (Eq. 6-32)</summary>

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

> **Symbol Gloss**: $c_{4m+p,q}$ is the discrete code at frame $p\in\{0,1,2,3\}$ and layer $q\in\{1,\dots,8\}$ inside patch $m$; $\mathrm{PatchEnc}_{6\mathrm{L}}$ and $\operatorname{Pool}$ fuse all 32 code embeddings before projection $\mathbf{W}_{\mathrm{up}}$ maps them into backbone width $d_{\mathrm{llm}}$ as $\mathbf{u}_m$. At generation, the 16-layer causal $\mathrm{PatchDec}$ conditions on backbone state $\mathbf{h}_m$ and already-emitted intra-patch prefix $\mathbf{C}_{m,\mathrm{causal}}$ to reconstruct all 32 codes.

</details>

<a name="sec-6-4-5"></a>

### 6.4.5 2026-12 Open-Weight Omni Backbone Landscape

Active open-weight pillars as of `2026-12-25` span compact edge, real-time duplex, and sparse cloud MoE (including Apache-2.0 **`Sophon-Realtime v2`** and `2026-12-22` **`ZONOS3-Small`**; full 268-repo catalog in [`ecosystem.html`](../site_en/ecosystem.html)):

| Open Flagship (Track) | License | Total / Active Params | Key Architectural Traits | Output Modalities |
|---|---|---|---|---|
| **Gemma 4** (Edge) | Apache-2.0 | `E2B / E4B / 12B` | Elastic encoder (audio $\le 30\ \mathrm{s}$); `26B-A4B / 31B` have no audio | Text |
| **MiniCPM-o 4.5** (Edge Duplex) | Apache-2.0 | 9B dense | **SigLIP 2 + Whisper-medium + Qwen3-8B + CosyVoice2**, proactive duplex | Text + stream audio |
| **Phi-4-Multimodal** (Edge) | MIT | ~5.6B (128K) | Frozen trunk + multimodal LoRA + 12.5 Hz audio front-end | Text |
| **LFM3-Omni-2B** (Edge) | LFM Open (rev-capped) | 2B | Gated short-conv + GQA hybrid with custom codec | Text + audio |
| **Sophon-Realtime v2** (Open Live) | **Apache-2.0** | 27B unified + 2B speech head | Shared 27B weights manage turn-taking, thinking & reply (`2612.12517`), pausing before speech | Text + live audio |
| **Zyphra ZONOS3-Small** (`2026-12-22`) | **Apache-2.0** | **61B / 3.9B active** | 48L **Gated DeltaNet + Global Attn** + 44.1 kHz ZAC 1 unifying TTS+ASR+Omni (plus `800M/100M` `Mini`) | Text + audio + tools |
| **Qwen3-Omni-30B-A3B** (Workhorse) | Apache-2.0 | 30.5B / 3.3B active | Thinker–Talker MoE + 5L MTP + Code2Wav (incl. `Captioner`) | Text + stream audio |
| **Ming-3.0-audio-flash / 2.0** (Cloud MoE) | MIT / CC BY | 126B / 100B-A6.1B | Modality-balanced sparse MoE unifying speech, music & image | Text + audio/music + image |
| **LongCat-Flash-Omni** (Cloud MoE) | MIT | 560B / 27B active | Zero-compute experts & shortcut MoE reducing cross-node latency | Text + stream audio |

> **Pitfall Note (Why Meta Llama 4 Is Absent Here)**: Open Meta Llama 4 weights (109B/400B-A17B) support early-fusion text-and-vision only and **contain no native audio**. Static 2D vision does not transfer trivially to 1D causal speech clocks, prosody entanglement, and full-duplex barge-in. As of `2026-12-25`, no Llama 5 audio exists—Meta's real-time voice brand shifted to **Muse** (§6.5). Earlier prototypes (`mini-omni2 / Baichuan-Omni-1.5 / M2-Omni / OpenOmni / Ola / VITA-1.5`) and understanding-only `MiDashengLM` (Chapter 7) are cataloged in [`ecosystem.html`](../site_en/ecosystem.html).

<a name="sec-6-4-6"></a>

### 6.4.6 Failure Boundary

> **Failure Boundary**: Single-GPU BF16 serving of sparse MoE still requires VRAM for all experts, and high batch concurrency ($B\ge 64$) touches nearly every expert per step; MiMo-Audio's $P=4$ patching at `25 Hz` imposes an irreducible `160 ms` buffering floor unsuitable for `<100 ms` interactions.

---

<a name="sec-6-5"></a>

## 6.5 Closed Commercial Omni Frontier (2026-12-25 Snapshot) & Selection Boundaries

<a name="sec-6-5-1"></a>

### 6.5.1 Two Structural Laws & Active 2026-12-25 Commercial API Snapshot

Across vendors, live audio-visual APIs follow two durable laws: (1) **decoupling fast foreground voice from asynchronous background reasoning/tools** (measuring time-to-first-speech separately from complex task completion), and (2) **pricing via 95% implicit caching or per-second dual-schedule billing** paired with proactive audiovisual duplex. Active APIs as of **`2026-12-25`** (cost calculators and sunset archives in Chapter 10 and [`ecosystem.html`](../site_en/ecosystem.html)):

| Commercial Platform / Active Model (2026-12-25) | Core Paradigm & Interaction | Published Pricing & Architectural Scope |
|---|---|---|
| **Google `gemini-live-1` & `gemini-live-duplex-1`** (`2026-12-16`) | Live Interactions `v1beta` (WebRTC/WS); default live vs. native AV full-duplex | `gemini-live-1` with **95% implicit cache** (`1 FPS` video `$0.015/min`, 70+ langs, 2,000+ voices); `duplex-1` per-second: audio `$0.09/min`, AV `$0.105/min`, idle `$0.02/min` + background thinking tokens |
| **OpenAI `gpt-live-1.2`** (`2026-12-18`) & `gpt-realtime-2.1` | `gpt-live-1.2` adds **native full-duplex live video & screen sharing** + async delegation | Per-second billing: audio `$0.05/min`, AV `$0.07/min`, idle `$0.02/min`; note `gpt-live-1.2 Quip` is consumer-only in ChatGPT with no developer API |
| **Meta `Muse Realtime Voice`** (`2026-12-17`) | Rebranded from Llama to Muse; Meta's first developer native S2S live API | Fluent foreground voice + async background delegation at `$0.02/min` |
| **Alibaba `Qwen3.8-Omni-Flash` / `Realtime`** (`2026-12-23`) | `125B-A6B + 51.2B Engram`, Gated DeltaNet + QSA, 1M window | Separate non-realtime text `qwen3.8-omni-flash` vs. `2026-12-23` live voice `qwen3.8-omni-flash-realtime` (with [Qwen-Live-Harness](https://github.com/QwenLM/Qwen-Live-Harness)) |
| **Amazon `Nova 2.5 Sonic`** | Event-driven bidirectional S2S (256K) | Async tool calling + anti-hallucination for numbers & addresses |
| **xAI `Grok Voice 3.0`** | Bidirectional WebSocket voice agent (20+ languages) | Active `3.0` at `$0.08/min` + `$0.004/msg` text injection; legacy `grok-voice-think-fast-1.0` deprecated |
| **Mistral `Voxtral 3.1` Stack** (`2026-12-21`) | Four-part enterprise live voice suite (replacing Oct Voxtral 3) | `Realtime 3.1` (`<500 ms` + EOT, `$0.008/min`) + `Mini TTS 3.1` (`$13/1M` chars) + `Transcribe / Small 3.1` |
| **ByteDance `SeedRealtime`** | Native audiovisual full-duplex, proactive speech | **Consumer Doubao App only**; no public Volcengine developer API as of `2026-12-25` |

Clear status boundaries for two frequently asked vendors (as of `2026-12-25`):

- **Anthropic Claude**: Mid-December upgrades expanded consumer and Claude Code "Talk to Claude" voice mode across 50–60 languages, yet as of `2026-12-25` the public Messages API **still has no native audio I/O endpoint** and consumer voice remains cascaded.
- **DeepSeek**: Launched standalone official ASR/TTS utility APIs in November, yet as of `2026-12-25` **has no native DeepSeek-Omni multimodal backbone**.
- **Retired & non-public exclusions**: Sunset Hume EVI, legacy Gemini 2.0/2.5/3.1 Previews, and private Apple AFM are omitted from the active table and archived in [`ecosystem.html`](../site_en/ecosystem.html).

<!-- ECOSYSTEM_SLICE: ch06 max=5 -->

Four benchmarks anchor Figure 24 (full definitions in Chapter 15): `MMAU` tests general auditory reasoning, `VoiceBench` tests spoken interaction robustness, `WorldSense` tests real audiovisual QA, and `Daily-Omni` tests fine-grained AV temporal sync.

![Figure 24: 2026-12 Open vs. Closed Omni Flagships Across Audio Interaction and Audio-Visual Synchronization Benchmarks](../figures_en/fig24_ch04_omni_model_landscape.png)

**Three Steps to Read Figure 24** (**`↗ upper-right is better`** in both panels): (1) In panel `(a)`, open **`Qwen3-Omni-30B-Think`** reaches `88.8` on `VoiceBench` near closed leaders while revealing an over-thinking trade-off on intuitive `MMAU` items (`Instruct 77.5% → Think 75.4%`). (2) In panel `(b)`, 9B edge `MiniCPM-o 4.5` passes `80%` on Daily-Omni, though fine AV temporal sync remains led by closed flagships. (3) Self-host open weights (`Qwen3-Omni`, `MiniCPM-o 4.5`, `ZONOS3-Small`) for voice-first apps, and benchmark frontier cloud APIs for complex live AV reasoning.

<a name="sec-6-5-2"></a>

### 6.5.2 Engineering Feasible-Region Selection

Filter model candidates by intersecting hard production constraints first (`E06-18`):

$$
\begin{aligned}
\mathcal{F}(\mathrm{req}) = \Big\{ m \in \mathcal{M} \;\Big|\;
  &V(m) \le V_{\max} \;\wedge\; L_{\mathrm{TTFA}}(m) \le L_{\max} \\
  &\wedge\; H_{\mathrm{aud}}(m) \ge H_{\min}
   \;\wedge\; \mathrm{Lic}(m) \models \mathcal{C}_{\mathrm{biz}} \Big\}
\end{aligned} \tag{6-33}
$$

> **Symbol Gloss**: $\mathcal{M}$ is the candidate pool; $V(m), L_{\mathrm{TTFA}}(m), H_{\mathrm{aud}}(m)$ are measured VRAM (`GiB`), startup latency (`ms`), and max continuous audio (`h`); $\wedge$ reads "and" (all four constraints must hold simultaneously), while $\models$ reads "satisfies compliance", so $\mathrm{Lic}(m)\models\mathcal{C}_{\mathrm{biz}}$ verifies four-layer commercial licensing ([`SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json)).

| Deployment Profile | Hard Constraints | Recommended Track & Models | Selection Pitfall |
|---|---|---|---|
| **Offline Edge Omni** | RAM $\le 12\ \mathrm{GiB}$, open commercial, voice out | **MiniCPM-o 4.5** (Apache-2.0, 9B) | Avoid research-only Qwen2.5-Omni-3B |
| **Private Low-Latency Agent** | 80 GiB GPU, TTFA $\le 250\ \mathrm{ms}$, open commercial | **Qwen3-Omni-30B-A3B** / **ZONOS3-Small** | Qwen3 full BF16 weights take `~65.75 GiB`, leaving `14.25 GiB` for KV |
| **Multi-Hour Meetings (>2h)** | Continuous audio $\ge 10\ \mathrm{h}$, 256K–1M | **Qwen3.5 / 3.8-Omni API** / **gemini-live-1** | Verify cache hit ratio and data residency |
| **Edge Short-Clip ASR/QA** | VRAM $\le 8\ \mathrm{GiB}$, audio $\le 30\ \mathrm{s}$, text only | **Gemma 4 E2B/E4B**, **Phi-4-MM** | Gemma 4 caps audio at 30 s; 26B/31B & Llama 4 lack audio |

<a name="sec-6-5-3"></a>

### 6.5.3 Failure Boundary

> **Failure Boundary**: Closed omni APIs eliminate multi-GPU operations, yet strict data-residency policies, custom mic-array front-ends (Chapter 18), and sudden vendor-sunset risk (exemplified by Hume EVI shutdown) require keeping an open self-hosted fallback path.

<a id="omni-mini-5"></a>

> **Omni-Mini Zero-GPU Station 5 / 9 (Day 7 · Multi-Stream Brain Fusion)**: Continuing from [Chapter 5 Station 4](05_tts-speech-generation.md#omni-mini-4), complete `todo_e04_02_delay_grid_and_causality` and `todo_e04_10_tmrope_3d_rotate` in `codes/chapters/ch04/student/stubs.py`, verify via `python3 -m codes.chapters.ch04.chapter04_experiments --exercise E06-02` and `--mode student --check-student`, then proceed to [Chapter 9 Station 6](09_full-duplex-dialogue.md#omni-mini-6).

---

<a name="sec-6-6"></a>

## 6.6 Failure-Boundary Summary & 18 Zero-GPU Exercises (E06-01 – E06-18)

<a name="sec-6-6-1"></a>

### 6.6.1 Chapter-Wide Mechanism Failure-Boundary Matrix

| Mechanism Module | Valid Regime | Falsifiable One-Line Failure Boundary | Engineering Alternative |
|---|---|---|---|
| **Linear Delay $\Delta_q=q-1$** | Shallow codebooks ($Q \le 4$) | At $Q \ge 16$ and `12.5 Hz`, first-frame delay is $\ge 1.28\ \mathrm{s}$ | Use Depth sub-network (RQ / 5L MTP) |
| **Unified-Vocab Interleaving** | Heavy text replay + norm stability | High audio-to-text ratio without QK-Norm/z-loss triggers voice tax | Separate parallel heads or Thinker–Talker |
| **Thinker–Talker & TMRoPE** | Live AV with truncation write-back | Missing barge-in write-back blinds Thinker; `40 ms` blurs transients | Add barge-in write-back (Ch. 9–10) or finer ticks |
| **MoE & 3:1 Gated DeltaNet** | Low concurrency or 256k+ context | All experts occupy VRAM; $B\ge 64$ saturates loads; `> d_k` keys collide | Keep 25% full GQA + hetero quant (Ch. 14) |
| **Fixed `1:2` Interleaving** | Uniform speaking cadence | Races ahead on dense digits; dumps long trailing tail on slow speech | Switch to ARIA adaptive prefix ratio |

<a name="sec-6-6-2"></a>

### 6.6.2 Zero-GPU Exercises (5 Core Inline + 13 Extended in Drawer)

All 18 deterministic pure-NumPy implementations live in [`chapter04_experiments.py`](../codes/chapters/ch04/chapter04_experiments.py) (kernels: `delay_pattern.py`, `rope_tmrope.py`, `attention_kv_cache.py`):

```bash
.venv/bin/python -m codes.chapters.ch04.chapter04_experiments
.venv/bin/python -m codes.chapters.ch04.examples.generate_ch04_audio --check
```

Below are the **5 core exercises** (`E06-01`, `E06-08`, `E06-11`, `E06-14`, `E06-16`), with the remaining 13 extended exercises inside the collapsible drawer.

<a id="e06-01"></a>

#### E06-01: Step Count, Attention Cost & First-Frame Delay Across Four Multi-Stream Patterns

**Problem** `[Hand Calc + Verify]`: Given $D = 8\ \mathrm{s}$, $f_r = 12.5\ \mathrm{Hz}$ ($T_a = 100$ frames), and $Q = 8$ codebooks, use Eqs. (6-3), (6-5), and (6-10) to compute for Flatten, Parallel, MusicGen linear delay ($\Delta_q = q-1$), and RQ-Transformer ($\Delta_{\mathrm{ac}} = 1$): (1) global steps $S$; (2) causal attention pairs and linear-delay share; (3) complete first-frame latency.

<details>
<summary>Hint</summary>

Each frame is `80 ms`; causal pairs including diagonal equal $S(S+1)/2$; linear delay waits $(1+\Delta_Q)=8$ frames, not $7$.

</details>

<details>
<summary>Key Step</summary>

Flatten takes $800$ steps; Parallel and RQ Temporal take $100$ steps; linear delay takes $107$ steps.

</details>

<details>
<summary>Final Answer</summary>

Causal attention pairs: Flatten `320,400`, linear delay `5,778` (ratio `0.018034`, `~1.80%`). First-frame latency: Flatten & Parallel `80.0 ms`, linear delay `640.0 ms`, RQ-Transformer `160.0 ms` (matches CLI `worked_example`).

</details>

<a id="e06-08"></a>

#### E06-08: Unified-Vocabulary Softmax Competition & Cross-Modal Gradient Leakage

**Problem** `[Hand Calc + Verify]`: Given text logits `[2.5, 1.0, 0.2, -0.5]` (target index 0) and audio logits `[1.2, 0.8, 0.5, 0.1, -0.2, -0.6]`, use Eq. (6-16) to compare separate vs. unified heads on text loss and audio probability leakage under (1) zero drift and (2) `+2.0` uniform upward audio logit drift.

<details>
<summary>Hint</summary>

Shifting audio logits by `+2.0` multiplies $Z_A$ by $e^2 \approx 7.3891$; extra loss equals $-\ln(1 - P_{\mathrm{leak}}^{\mathrm{aud}})$.

</details>

<details>
<summary>Key Step</summary>

$Z_T \approx 16.728709$; separate-head loss remains fixed at `0.317126 nats` (`0.0` drift change).

</details>

<details>
<summary>Final Answer</summary>

Without drift, audio leaks `36.62%` (`0.366236`) and unified loss is `0.773205 nats`; after `+2.0` drift, leakage jumps to `81.02%` (`0.810245`) and text loss surges to `1.979147 nats` (`6.24×` separate head; matches CLI `worked_example`).

</details>

<a id="e06-11"></a>

#### E06-11: 40 ms Wall-Clock Alignment for 2-Second Interleaved AV Chunks

**Problem** `[Hand Calc + Verify]`: A `4.0 s` AV clip has `25 Hz` audio and `2 fps`, $16\times 16$ video interleaved in `2.0 s` chunks (video before audio) on a `40.0 ms` TMRoPE clock. Using Eq. (6-21), find (1) chunk count and audio/video token counts; (2) TMRoPE tick and 1D index gap at $t_{\mathrm{c}}=1.0\ \mathrm{s}$; (3) peak 1D gap and max TMRoPE offset.

<details>
<summary>Hint</summary>

Each `2 s` chunk holds `1,024` video tokens plus `50` audio tokens; at $t_{\mathrm{c}}=1.0\ \mathrm{s}$, video starts at `#512` and audio sits at `1024+25`.

</details>

<details>
<summary>Key Step</summary>

Total `2` chunks, `100` audio tokens, and `2,048` video tokens.

</details>

<details>
<summary>Final Answer</summary>

At $t_{\mathrm{c}}=1.0\ \mathrm{s}$, tick $p_t=25$ and 1D gap is `537` tokens; peak chunk-start 1D gap is `1,024` tokens, while max TMRoPE time offset is strictly `0`.

</details>

<a id="e06-14"></a>

#### E06-14: ★ Compute-Active vs. Lookup-Memory Params: Qwen3-Omni MoE & Qwen3.8-Omni-Flash 51.2B Engram Ledger

**Problem** `[Hand Calc + Verify]`: Using Eq. (6-26) and §6.4.1–§6.4.2: (1) compute total params, active compute params, and FFN speedup for Qwen3-Omni Thinker (48L, $d=2048, E=128$, Top-8, SwiGLU $d_{\mathrm{ff}}=768, H_q=32, H_{\mathrm{kv}}=4, d_h=128$, untied $V=151{,}936$); (2) compare trunk active ratios across five flagship MoEs; (3) break down **Qwen3.8-Omni-Flash** (`125B` trunk / `~6.0B` active + **`51.2B` external Engram lookup params**) into BF16 static VRAM (`GiB`) and active-to-total-stored ratio.

<details>
<summary>Hint</summary>

SwiGLU uses $3 d d_{\mathrm{ff}}$ per expert; untied embeddings take $2Vd$; $1\ \mathrm{GiB}=2^{30}\ \mathrm{B}$, BF16 = `2 B/param`; Engram does $O(1)$ lookup without dense matmuls.

</details>

<details>
<summary>Key Step</summary>

Qwen3-Omni single expert is `4.719 M`, total **`30.53 B`**, active **`3.35 B`**, FFN speedup $E/k = \mathbf{16.0\times}$.

</details>

<details>
<summary>Final Answer</summary>

- **Five flagship trunk active ratios (CLI-compatible)**: Qwen3-Omni Thinker `10.82%` (formula exact `10.97%`), Talker `10.00%`, Ming-Flash-Omni-2.0 `6.10%`, **Qwen3.8-Omni-Flash `4.80%`** (`6.0/125.0`), LongCat-Flash-Omni `4.82%`.
- **Qwen3.8-Omni-Flash 51.2B Engram ledger**: total stored params `176.2 B`; BF16 VRAM splits into `232.83 GiB` (trunk) + `95.37 GiB` (Engram) = `328.20 GiB`; per-step matmuls touch only `~6.0 B` (**`3.41%`** of stored params), expanding static knowledge at $O(1)$ lookup cost.

</details>

<a id="e06-16"></a>

#### E06-16: ★ Gated DeltaNet Single-Step Overwrite Identity & 256k Hybrid VRAM Reduction

**Problem** `[Hand Calc + Code Check]`: Using Eqs. (6-28)–(6-30): (1) verify equivalence error of both update forms at $\alpha_t=0.9, \beta_t=0.7$; (2) write $\mathbf{v}_{\mathrm{old}}=[2,-1,3,0.5]^\top$ then overwrite $\mathbf{v}_{\mathrm{new}}=[-0.5,4,1,-2]^\top$ at unit key $\mathbf{k}=[0.6,0.8,0,0]^\top$ ($\alpha_t=\beta_t=1$), comparing additive vs. DeltaNet readback error; (3) compute 256k VRAM savings of 3:1 hybrid (12 BF16 GQA layers $H_{\mathrm{kv}}=4, d_h=128$ + 36 FP32 linear layers $H_{\mathrm{lin}}=16, d_k=d_v=128$) vs. 48-layer full GQA.

<details>
<summary>Hint</summary>

Additive linear attention leaves exact residual $\|\mathbf{v}_{\mathrm{old}}\|_2$; 36 FP32 linear layers take `36.00 MiB ≈ 0.0352 GiB`.

</details>

<details>
<summary>Key Step</summary>

Max identity error is $2.22\times 10^{-16}$; 48-layer full GQA at 256k consumes `24.0000 GiB`.

</details>

<details>
<summary>Final Answer</summary>

Additive readback error is `3.774917` vs. Gated DeltaNet's $1.11\times 10^{-16}$; 3:1 hybrid uses **`6.0352 GiB`**, saving **`74.85%`**.

</details>

<details>
<summary>Extended Exercises: Remaining 13 Zero-GPU Labs (E06-02 to E06-07, E06-09 to E06-10, E06-12 to E06-13, E06-15, E06-17 to E06-18)</summary>

<a id="e06-02"></a>

#### E06-02: Generalized Delay Offset $\Delta_q$ Causality & Moshi Acoustic Delay

**Problem** `[Hand Calc + Verify]`: At $Q = 8, f_r = 12.5\ \mathrm{Hz}$: (1) count intra-frame causal pairs satisfied under Eq. (6-6) by MusicGen $\Delta_q=q-1$ vs. Moshi $\boldsymbol{\Delta}=(0,\Delta_{\mathrm{ac}},\dots,\Delta_{\mathrm{ac}})$; (2) compute first-frame delay for MusicGen and Moshi ($\Delta_{\mathrm{ac}}=1, 2$); (3) give grid shape and 0-based step `s=3` (1-based `s=4`) frame indices for $T_a=4, Q=4$ linear delay.

<details>
<summary>Hint</summary>

$Q=8$ has $\binom{8}{2}=28$ ordered pairs; apply $t=s-\Delta_q$ at 0-based `s=3`.

</details>

<details>
<summary>Key Step</summary>

MusicGen covers all 28 pairs; Moshi temporal steps cover 7 semantic-to-acoustic pairs while Depth covers the other 21.

</details>

<details>
<summary>Final Answer</summary>

First-frame delay: MusicGen `640.0 ms`, Moshi $\Delta_{\mathrm{ac}}=1$ `160.0 ms`, $\Delta_{\mathrm{ac}}=2$ `240.0 ms`; grid shape `7×4`, 0-based `s=3` frames `(3, 2, 1, 0)` (1-based `(4, 3, 2, 1)`).

</details>

<a id="e06-03"></a>

#### E06-03: Irreducible Mutual-Information Lower Bound of Parallel Independence

**Problem** `[Hand Calc + Verify]`: For $P(0,0)=P(1,1)=0.45,\ P(0,1)=P(1,0)=0.05$, compute via Eq. (6-4): (1) joint entropy and exact coupled PPL; (2) optimal parallel cross-entropy and PPL; (3) irreducible KL floor (bits) and PPL inflation factor.

<details>
<summary>Hint</summary>

Both marginals are `(0.5, 0.5)`; divide nats by $\ln 2 \approx 0.693147$ for bits.

</details>

<details>
<summary>Key Step</summary>

Joint entropy `1.018230 nats` (`PPL=2.7683`); parallel minimum `1.386294 nats` (`PPL=4.0000`).

</details>

<details>
<summary>Final Answer</summary>

Irreducible KL equals mutual information `0.368064 nats` (`0.531004 bits`), inflating PPL by `1.4449×`.

</details>

<a id="e06-04"></a>

#### E06-04: RQ-Transformer Chain-Rule Verification & Independent Depth Weight Inflation

**Problem** `[Zero-GPU Lab]`: (1) Run the toy Temporal–Depth stack ($d_{\mathrm{temp}}=8, d_{\mathrm{dep}}=4, V_{\mathrm{txt}}=6, V_{\mathrm{aud}}=4, Q=4$, target `(1,0,3,2)`) to verify Eq. (6-9) chain-rule error; (2) estimate parameters for 6-layer $d=1024$ (`12 d^2`/layer) Depth Transformer shared vs. 8 independent sets.

<details>
<summary>Hint</summary>

Separate per-step weights multiply both parameter count and per-frame weight reads by $8\times$.

</details>

<details>
<summary>Key Step</summary>

Joint frame log-prob `-6.825390` with `0.0` chain-rule error.

</details>

<details>
<summary>Final Answer</summary>

Single 6-layer set is `75.50 M` params; 8 independent sets swell to `603.98 M`.

</details>

<a id="e06-05"></a>

#### E06-05: MiMo-Audio $P=4$ Patch Compression & Quadratic Attention Speedup

**Problem** `[Hand Calc + Verify]`: Feed `8.0 s`, `25 Hz`, $Q=8$ audio into a $P=4$ patch encoder (proj dim `24`, Eq. 6-32). Find (1) input rate, patch rate, and patch duration; (2) patch count, codes/patch, and output shape; (3) quadratic attention speedup vs. frame-level and Flatten.

<details>
<summary>Hint</summary>

Total frames = `200`; quadratic speedups are $P^2$ and $(PQ)^2$.

</details>

<details>
<summary>Key Step</summary>

Input `200 tok/s` compresses to `6.25 Hz` (`160.0 ms`/patch).

</details>

<details>
<summary>Final Answer</summary>

`50` patches, `32` codes/patch, shape `50×24`; quadratic speedup `16.0×` vs. frame-level and `1,024.0×` vs. Flatten.

</details>

<a id="e06-06"></a>

#### E06-06: GLM-4-Voice `13:26` Interleaving & 175 bps Startup Buffer

**Problem** `[Hand Calc + Verify]`: For `12.5 Hz`, $V_a=16{,}384$ single codebook with `13:26` interleaving (26 text + 52 audio), use Eqs. (6-12)–(6-13) to compute (1) bits/token and bitrate; (2) total steps; (3) global step of the 10th audio token and startup audio buffer.

<details>
<summary>Hint</summary>

$16{,}384=2^{14}$; block 1 emits 13 text tokens before audio begins.

</details>

<details>
<summary>Key Step</summary>

`14 bits`/token, `175.0 bps`, total length `78` steps.

</details>

<details>
<summary>Final Answer</summary>

The 10th audio token lands at step `23`, buffering `800.0 ms` (far below the `2,080.0 ms` full chunk).

</details>

<a id="e06-07"></a>

#### E06-07: Step-Audio `2:3` Dual-Codebook Harmonic Alignment & Total Bitrate

**Problem** `[Hand Calc + Verify]`: Under Eq. (6-14), compute for linguistic (`50/3 Hz`, $V=1{,}024$) and semantic (`25 Hz`, $V=4{,}096$) streams: (1) block periods and drift; (2) nominal `16.7 Hz` combined token rate; (3) exact and nominal total bitrate.

<details>
<summary>Hint</summary>

$1{,}024=2^{10}$ and $4{,}096=2^{12}$.

</details>

<details>
<summary>Key Step</summary>

Both streams share an exact `120.0 ms` block period (`0.0 ms` drift).

</details>

<details>
<summary>Final Answer</summary>

Combined rate `41.7 tok/s`; exact bitrate `466.67 bps`, nominal `467.0 bps`.

</details>

<a id="e06-09"></a>

#### E06-09: Thinker–Talker Continuous Bridge vs. Hard Text Bottleneck

**Problem** `[Hand Calc + Verify]`: Shared $\mathbf{e}_{\mathrm{txt}}=[1.0, 0.5, -0.5, 0.2]^\top$ with Thinker states $[0.8, 0.6, 0.4, 0.2]^\top$ and $[-0.8, -0.6, 0.4, 0.2]^\top$. Under linear Eq. (6-18), compute raw distance and bridged distance at $\alpha=0,\ 0.5$.

<details>
<summary>Hint</summary>

Identical text embeddings cancel in subtraction, leaving $\alpha\|\mathbf{h}_1-\mathbf{h}_2\|_2$.

</details>

<details>
<summary>Key Step</summary>

Raw Thinker distance equals `2.0`.

</details>

<details>
<summary>Final Answer</summary>

At $\alpha=0$, conditioning collapses to `0.0`; at $\alpha=0.5$, it retains exact distance `1.0`.

</details>

<a id="e06-10"></a>

#### E06-10: 3D TMRoPE `[16, 24, 24]` Orthogonality, 1D Degeneration & 3D Shift Invariance

**Problem** `[Zero-GPU Lab]`: Apply Eqs. (6-20)–(6-22) to $d_h=128$ vectors and verify (1) `(37,37,37)` vs. 1D RoPE(37) error; (2) norm preservation error; (3) dot-product error after shifting `(10,2,3)` and `(25,5,1)` jointly by `(+15,+4,+7)`.

<details>
<summary>Hint</summary>

`[16,24,24]` specifies 64 orthogonal 2D rotations (128 dims).

</details>

<details>
<summary>Key Step</summary>

1D degeneration and norm errors are strictly `0.0`.

</details>

<details>
<summary>Final Answer</summary>

Joint 3D shift preserves double-precision inner product to `7.11e-15`.

</details>

<a id="e06-12"></a>

#### E06-12: Dual-System Thinker + Talker + Streaming Encoder KV Ledger

**Problem** `[Hand Calc + Verify]`: Single BF16 stream with Thinker (48L, $H_{\mathrm{kv}}=4, d_h=128, 16\ \mathrm{tok/s}$), Talker (24L, $H_{\mathrm{kv}}=4, d_h=128, 8\ \mathrm{tok/s}$), and AuT (32L, $H_{\mathrm{kv}}=16, d_h=80$, `8 s` window). Compute Eq. (6-23) KV totals at `1 / 10 / 60 min` and 60-min shares.

<details>
<summary>Hint</summary>

Bytes/token $= 2 L H_{\mathrm{kv}} d_h b$; encoder window caps at 100 frames (`15.62 MiB`).

</details>

<details>
<summary>Key Step</summary>

`1 min` totals `128.12 MiB`; `10 min` totals `1,140.62 MiB`.

</details>

<details>
<summary>Final Answer</summary>

`60 min` reaches `6.6071 GiB` (Thinker `79.82%`, Talker `19.95%`, encoder `0.23%`).

</details>

<a id="e06-13"></a>

#### E06-13: ★ Sparse Top-$k$ MoE Router Forward & Load-Balancing Loss Bounds

**Problem** `[Hand Calc + Verify]`: On a toy $E=8, k=1, N=8$ MoE using Eqs. (6-24)–(6-25), verify (1) uniform routing $\mathcal{L}_{\mathrm{aux}}$; (2) single-expert collapse ceiling; (3) local weight-sum conservation error.

<details>
<summary>Hint</summary>

Separate hard dispatch counts $f_e$ from soft mean probabilities $P_e$.

</details>

<details>
<summary>Key Step</summary>

Uniform dispatch gives `1.0`; a 4-expert slight-win counterexample can dip to `0.408`.

</details>

<details>
<summary>Final Answer</summary>

Single-expert collapse approaches `8.0`; weight-sum conservation error is strictly `0.0`.

</details>

<a id="e06-15"></a>

#### E06-15: ★ Strictly Causal Code2Wav Upsampling vs. Sliding DiT Lookahead Wait

**Problem** `[Hand Calc + Verify]`: (1) Following [Chapter 3 §3.5.4](03_neural-codecs-tokenizers.md#sec-3-5-4), compute Code2Wav's total factor, output sample rate, and first-frame latency for `12.5 Hz` through `[8,5,4,3]` and `[2,2]`; (2) compare receptive field and first-chunk wait for sliding DiT (block 24, 2 lookback, 1 lookahead, `50 Hz`).

<details>
<summary>Hint</summary>

Sliding DiT spans 4 blocks and waits for current + 1 lookahead = 2 blocks before playback.

</details>

<details>
<summary>Key Step</summary>

Code2Wav upsamples `1,920×` to `24,000.0 Hz`, playing after `80.0 ms`.

</details>

<details>
<summary>Final Answer</summary>

Sliding DiT spans 4 blocks and waits `48` tokens (`960.0 ms`) for the first chunk.

</details>

<a id="e06-17"></a>

#### E06-17: ★ ARIA Adaptive Interleaving vs. Fixed `1:2` Robustness

**Problem** `[Hand Calc + Verify]`: On a digit-dense stream (40 text / 50 audio, $R=1.25$) and slow expressive stream (20 text / 85 audio, $R=4.25$), compare Eq. (6-31) ARIA vs. fixed `1:2` on peak overshoot and trailing audio tail.

<details>
<summary>Hint</summary>

ARIA emits audio only while $(N_{\mathrm{sp}}+1)/N_{\mathrm{txt}}\le R_{\mathrm{global}}$.

</details>

<details>
<summary>Key Step</summary>

On the digit stream, ARIA overshoot is `0.0` vs. fixed `1:2`'s `+0.75`.

</details>

<details>
<summary>Final Answer</summary>

On the slow stream, fixed `1:2` piles `47` trailing frames while ARIA leaves only `5`.

</details>

<a id="e06-18"></a>

#### E06-18: ★ Multi-Constraint Omni Architecture Selection Audit

**Problem** `[Hand Calc + System Audit]`: Filter the candidate table below via Eq. (6-33) to find the unique feasible model for each of four deployment profiles:

| Candidate Model | VRAM $V$ (GiB) | TTFA (ms) | Max Audio $H_{\mathrm{aud}}$ (h) | Commercial Open | Voice Out |
|---|---:|---:|---:|:---:|:---:|
| **MiniCPM-o-4.5** | $10.5$ | $320$ | $0.50$ | Yes | Yes |
| **Qwen3-Omni-30B-A3B** | $64.0$ | $234$ | $0.67$ | Yes | Yes |
| **Qwen3.5-Omni-Flash-API** | $0.0$ (cloud) | $235$ | $10.00$ | No (closed) | Yes |
| **Gemma-4-E4B** | $6.5$ | $200$ | $0.0083$ | Yes | No |
| **Qwen2.5-Omni-3B** | $7.5$ | $650$ | $0.50$ | No (research) | Yes |

Profiles: (1) edge laptop ($\le 12\ \mathrm{GiB},\ \le 500\ \mathrm{ms},\ \ge 0.1\ \mathrm{h}$, open commercial + voice); (2) single-GPU private ($\le 80\ \mathrm{GiB},\ \le 250\ \mathrm{ms},\ \ge 0.5\ \mathrm{h}$, open commercial + voice); (3) 10-hour analysis (API allowed, $\le 1000\ \mathrm{ms},\ \ge 10\ \mathrm{h}$, voice); (4) edge short-clip ASR ($\le 8\ \mathrm{GiB},\ \le 400\ \mathrm{ms},\ \ge 0.005\ \mathrm{h}$, open commercial + text only).

<details>
<summary>Hint</summary>

Filter sequentially by license, modality, VRAM, latency, and duration; `Qwen2.5-Omni-3B` fails both latency and research-only license.

</details>

<details>
<summary>Key Step</summary>

Profile 1 leaves only `MiniCPM-o-4.5`; Profile 2 leaves only `Qwen3-Omni-30B-A3B`.

</details>

<details>
<summary>Final Answer</summary>

Unique feasible models: (1) **MiniCPM-o-4.5**; (2) **Qwen3-Omni-30B-A3B**; (3) **Qwen3.5-Omni-Flash-API**; (4) **Gemma-4-E4B**.

</details>

</details>

---

## Further Reading & Core References

1. **Multi-Stream Factorization & Early Unified Models**: Copet et al. (2023), *MusicGen* (`arXiv:2306.05284`); Défossez et al. (2024), *Moshi* (`arXiv:2410.00037`); Royer et al. (2025), *MoshiVis* (`arXiv:2503.15633`); Chameleon Team (2024), *Chameleon* (`arXiv:2405.09818`); Zhang et al. (2023), *SpeechGPT* (`arXiv:2305.11000`); Lu et al. (2023), *Unified-IO 2* (`arXiv:2312.17172`); Zhan et al. (2024), *AnyGPT* (`arXiv:2402.12226`).
2. **Single-Stream Interleaving & Decoupled Heads**: Zeng et al. (2024), *GLM-4-Voice* (`arXiv:2412.02612`); Huang et al. (2025), *Step-Audio* (`arXiv:2502.11946`); Wu et al. (2025), *Step-Audio 2* (`arXiv:2507.16632`); Lin et al. (2026), *StepAudio 3 Realtime* (`arXiv:2609.14005`); KimiTeam (2025), *Kimi-Audio* (`arXiv:2504.18425`); Zhao et al. (2025), *MOSS-Speech* (`arXiv:2510.00499`).
3. **Thinker–Talker, TMRoPE & Edge Duplex**: Wang et al. (2024), *Qwen2-VL (M-RoPE)* (`arXiv:2409.12191`); Wang et al. (2024), *Freeze-Omni* (`arXiv:2411.00774`); Xu et al. (2025), *Qwen2.5-Omni* (`arXiv:2503.20215`); Fang et al. (2025), *LLaMA-Omni2* (`arXiv:2505.02625`); Xu et al. (2025), *Qwen3-Omni* (`arXiv:2509.17765`); Wang et al. (2025), *MGM-Omni* (`arXiv:2509.25131`); Tongyi Fun Team (2025), *Fun-Audio-Chat* (`arXiv:2512.20156`); Cui et al. (2026), *MiniCPM-o 4.5* (`arXiv:2604.27393`).
4. **Sparse MoE, Gated DeltaNet & 2026 Open Frontier**: Yang, Kautz & Hatamizadeh (2024), *Gated Delta Networks* (`arXiv:2412.06464`); Microsoft (2025), *Phi-4-Mini* (`arXiv:2503.01743`); Inclusion AI (2025), *Ming-Flash-Omni* (`arXiv:2510.24821`); Meituan LongCat Team (2025), *LongCat-Flash-Omni* (`arXiv:2511.00279`); Xiaomi MiMo Core Team (2025), *MiMo-Audio* (`arXiv:2512.23808`); Qwen Team (2026), *Qwen3.5-Omni* (`arXiv:2604.15804`); Gemma Team (2026), *Gemma 4* (`arXiv:2607.02770`); Qwen Team (2026), *Qwen3.8-Omni* (`arXiv:2609.25611`); Sophon Team (2026), *Sophon-Realtime v2* (`arXiv:2612.12517`); Zyphra (2026-12-22), *ZONOS3-Small / Mini* (Apache-2.0 Release).
5. **Commercial API Official Specs (Cutoff 2026-12-25)**: Google AI Developers (`gemini-live-1` & `gemini-live-duplex-1`, 2026-12-16); OpenAI Developers (`gpt-live-1.2`, 2026-12-18 & `gpt-realtime-2.1`); Meta AI (`Muse Realtime Voice 1.0`, 2026-12-17; Llama 4 has no native audio); Alibaba Model Studio (`qwen3.8-omni-flash-realtime`, 2026-12-23); Mistral AI (`Voxtral 3.1`, 2026-12-21); Anthropic Claude Voice & DeepSeek ASR/TTS official documentation.
