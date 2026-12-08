# Chapter 4: Multi-Stream Autoregressive & Omni Architectures

🌐 [简体中文](../chapters/04_multistream-omni-architectures.md) ｜ **English**

Picture a live audio-video conversation. A camera delivers two visual frames per second, a microphone streams dozens of acoustic tokens per second, and the user speaks at roughly three to four text tokens per second. The system must grasp tone of voice and visual context, respond within two to three hundred milliseconds with both reasoned text and natural speech, and never sacrifice text reasoning just because it learned to talk.

Chapters 2 and 3 showed how waveforms are compressed into continuous features or discrete codebooks. This chapter closes Part I with **multi-stream autoregressive and omni-modal backbone architectures**, addressing four decisive structural questions: how multi-codebook streams factorize, why single-stream interleaving creates vocabulary competition, how decoupled Thinker-Talker systems with 3D Time-Aligned Multimodal RoPE (TMRoPE) eliminate the "speech tax" and audio-visual drift, and how modern open and commercial flagships balance sparse Mixture-of-Experts (MoE), hybrid linear attention, and ultra-long contexts.

> **Prerequisite Gate & Dual-Track Reading Guide**: This chapter corresponds to **Gate 2b**, assuming Chapter 0 (attention/GQA, KV cache, 1D RoPE, RVQ/FSQ) and Chapters 1–3. The text follows a dual-track layout: the **core track** covers every essential engineering mechanism, while first-pass readers may skip subsections marked `[★★ Advanced]` (Qwen3.5/3.8-Omni hybrid linear attention and MiMo-Audio patch-encoded emergence). All pure-NumPy zero-GPU verification code resides in [`chapter04_experiments.py`](../codes/chapters/ch04/chapter04_experiments.py).

---

<a name="sec-4-1"></a>

## 4.1 Multi-Stream Autoregressive Factorization: Flattening, Parallel, Delay Pattern, and RQ-Transformer

After encoding with Residual Vector Quantization (RVQ) or Split-RVQ (Chapter 3), an audio clip of duration $D$ seconds is no longer a 1D token chain like text, but a 2D discrete matrix:

$$\mathbf{C} \in \prod_{q=1}^{Q}\{1,\dots,V_q\}^{T_a}, \qquad T_a = \lfloor f_r D \rfloor \tag{4-1}$$

Here $t \in \{1,\dots,T_a\}$ indexes discrete frames at frame rate $f_r$ (e.g., $12.5\ \mathrm{Hz}$ or $25\ \mathrm{Hz}$), $q \in \{1,\dots,Q\}$ indexes coarse-to-fine codebooks ($q=1$ carrying semantics or coarse structure and deeper layers adding residuals), and $V_q$ is codebook $q$'s vocabulary size.

To describe all single-stage multi-codebook autoregressive schemes uniformly, Copet et al. in MusicGen (`arXiv:2306.05284`) introduced a **Pattern Map** $\mathcal{P}:\{1,\dots,S\} \to 2^{\{1,\dots,T_a\}\times\{1,\dots,Q\}}$, specifying which $(t,q)$ coordinates are predicted in parallel at step $s$:

$$P(\mathbf{C}) = \prod_{s=1}^{S} \prod_{(t,q)\in\mathcal{P}(s)} P_{\theta}\!\left(c_{t,q} \;\middle|\; \mathbf{C}_{\mathcal{P}(<s)}\right) \tag{4-2}$$

Eq. (4-2) exposes the core tension of multi-stream modeling. Predicting one code per step preserves exact dependencies but inflates sequence length $Q$-fold. Predicting all $Q$ codes of a frame simultaneously minimizes step count, yet assumes conditional independence across codebooks within a frame, causing severe acoustic distortion. Below we dissect flattening, parallel prediction, delay patterns, and RQ-Transformer step by step.

<a name="sec-4-1-1"></a>

### 4.1.1 Physical and Information-Theoretic Intuition: The Step-Coupling-Latency Trilemma

Imagine the $Q$ RVQ codebooks as a $Q$-piece chamber ensemble. The principal player ($q=1$) sets the pitch and semantic skeleton at each beat, while players $q=2,\dots,Q$ weave in residual harmonics based on what the principal just played.

Having players perform strictly one after another (**Flattening**) keeps every harmony exact, yet stretches total length $Q$-fold. Having all $Q$ players wear earplugs and play simultaneously (**Parallel**) maximizes tempo, yet breaks harmonic alignment.

Staggering player $q$ to enter $q-1$ beats behind the principal (**Delay Pattern**) preserves strict coarse-to-fine causality while barely extending total steps—costing only a $(Q-1)$-beat wait before the first complete chord finishes. Finally, pairing one master conductor (**Temporal Transformer**) with an ultra-fast micro-relay (**Depth Transformer**) inside each beat (**RQ-Transformer**) slashes both global steps and first-frame latency simultaneously.

<a name="sec-4-1-2"></a>

### 4.1.2 Minimal Hand-Worked Example: $T_a=4,\ Q=4$ Grid and Dual-Codebook Mutual Information Gap

Consider a miniature speech clip with $T_a=4$ frames and $Q=4$ codebooks at $f_r=12.5\ \mathrm{Hz}$ ($80\ \mathrm{ms}$/frame):

1. **Flattening**: Unrolls $(t,q)$ in raster order $(1,1),(1,2),(1,3),(1,4),(2,1),\dots,(4,4)$ for $S_{\mathrm{flat}} = 4 \times 4 = 16$ steps and $16 \times 17 / 2 = 136$ causal attention pairs.
2. **Parallel**: Emits one entire column per step for $S_{\mathrm{par}} = 4$ steps and $4 \times 5 / 2 = 10$ attention pairs ($7.35\%$ of flattening).
3. **Linear Delay Pattern (MusicGen Delay)**: Shifts codebook $q$ by $\Delta_q = q - 1 \in \{0,1,2,3\}$ for $S_{\mathrm{delay}} = 4 + 4 - 1 = 7$ steps. Original frame indices $t = s - \Delta_q$ (with `—` marking pad slots) align as follows:

| AR Step $s$ | CB $q=1\ (\Delta_1=0)$ | CB $q=2\ (\Delta_2=1)$ | CB $q=3\ (\Delta_3=2)$ | CB $q=4\ (\Delta_4=3)$ | Newly Completed Frame |
|---|---|---|---|---|---|
| $s=1$ | $t=1$ | — | — | — | None (coarse only) |
| $s=2$ | $t=2$ | $t=1$ | — | — | None |
| $s=3$ | $t=3$ | $t=2$ | $t=1$ | — | None |
| $s=4$ | $t=4$ | $t=3$ | $t=2$ | $t=1$ | **$t=1$ complete** |
| $s=5$ | — | $t=4$ | $t=3$ | $t=2$ | $t=2$ complete |
| $s=6$ | — | — | $t=4$ | $t=3$ | $t=3$ complete |
| $s=7$ | — | — | — | $t=4$ | $t=4$ complete |

Inspect row $s=4$: the model predicts $(t=4, q=1)$, $(t=3, q=2)$, $(t=2, q=3)$, and $(t=1, q=4)$. When predicting $c_{1,4}$, its coarser siblings $c_{1,1}, c_{1,2}, c_{1,3}$ already sit in history from steps $s=1,2,3$. However, the decoder must wait until $s=4$ to collect all four codes of frame 1, adding $Q-1 = 3$ frames of latency.

Now quantify the exact penalty of parallel independence on a $2\times 2$ toy distribution (`E04-03`). Let intra-frame codes $c_1, c_2 \in \{0,1\}$ have strongly coupled joint probabilities $P(0,0)=0.45,\ P(0,1)=0.05,\ P(1,0)=0.05,\ P(1,1)=0.45$, with uniform marginals $P(c_1=0)=P(c_1=1)=0.5$ and $P(c_2=0)=P(c_2=1)=0.5$.

- **Exact coupled factorization** (flattening, delay, or RQ-Transformer): Fits $P(c_1)P(c_2\mid c_1)$ exactly, attaining minimum cross-entropy equal to joint entropy:
  $$H(c_1, c_2) = -2\times 0.45\ln 0.45 - 2\times 0.05\ln 0.05 \approx 1.018230\ \mathrm{nats}$$
  with joint perplexity $\mathrm{PPL}_{\mathrm{exact}} = e^{1.018230} \approx 2.7683$.
- **Parallel independent factorization**: Regardless of parameter count, the optimal parallel head can only output the marginal product $P_{\mathrm{par}}(c_1,c_2) = 0.5\times 0.5 = 0.25$. Minimum cross-entropy rises to $\ln 4 \approx 1.386294\ \mathrm{nats}$ ($\mathrm{PPL}_{\mathrm{par}} = 4.0000$), imposing an irreducible penalty of $1.386294 - 1.018230 = 0.368064\ \mathrm{nats}$ ($0.5310\ \mathrm{bits}$).

<a name="sec-4-1-3"></a>

### 4.1.3 Zero-Skip Mathematical Derivation and Degenerate-Limit Checks

We now derive exact factorizations, the mutual-information lower bound on parallel bias, and the causality criterion for generalized delay patterns.

#### 1. Flattening vs. Parallel Factorization and the Mutual-Information Lower Bound

In flattening, step index $s = (t-1)Q + q$ spans $S_{\mathrm{flat}} = Q T_a$ steps with joint probability:

$$P_{\mathrm{flat}}(\mathbf{C}) = \prod_{t=1}^{T_a} \prod_{q=1}^{Q} P_{\theta}\!\left(c_{t,q} \;\middle|\; \mathbf{C}_{<t},\, c_{t,1:q-1}\right), \qquad N_{\mathrm{attn}}^{\mathrm{flat}} = \frac{Q T_a(Q T_a + 1)}{2} \tag{4-3}$$

For $T_a \gg 1$, global self-attention scales by $Q^2$ (~$64\times$ at $Q=8$). Under parallel decoding $P_{\mathrm{par}}(\mathbf{C}) = \prod_{t=1}^{T_a}\prod_{q=1}^{Q} Q_{\theta}^{(q)}(c_{t,q} \mid \mathbf{C}_{<t})$, let the true conditional intra-frame joint distribution for $Q=2$ (generalizing directly to total correlation for $Q>2$) be $P(c_{t,1}, c_{t,2})$. Expanding the KL divergence of any factorized head $Q_1(c_{t,1})Q_2(c_{t,2})$ step by step:

$$\begin{aligned}
&D_{\mathrm{KL}}\!\left(P(c_{t,1},c_{t,2}) \,\|\, Q_1(c_{t,1})Q_2(c_{t,2})\right) \\
&\quad = \sum_{c_1, c_2} P(c_1,c_2) \log \frac{P(c_1,c_2)}{Q_1(c_1)Q_2(c_2)} \\
&\quad = \sum_{c_1, c_2} P(c_1,c_2) \log \left[ \frac{P(c_1,c_2)}{P(c_1)P(c_2)} \cdot \frac{P(c_1)}{Q_1(c_1)} \cdot \frac{P(c_2)}{Q_2(c_2)} \right] \\
&\quad = \sum_{c_1, c_2} P(c_1,c_2) \log \frac{P(c_1,c_2)}{P(c_1)P(c_2)} + \sum_{c_1} P(c_1)\log\frac{P(c_1)}{Q_1(c_1)} \\
&\qquad + \sum_{c_2} P(c_2)\log\frac{P(c_2)}{Q_2(c_2)} \\
&\quad = I(c_{t,1};\, c_{t,2}) + D_{\mathrm{KL}}\!\left(P(c_{t,1}) \,\|\, Q_1(c_{t,1})\right) + D_{\mathrm{KL}}\!\left(P(c_{t,2}) \,\|\, Q_2(c_{t,2})\right) \\
&\quad \ge I(c_{t,1};\, c_{t,2})
\end{aligned} \tag{4-4}$$

**Degenerate-limit check**: Because both marginal KL terms are non-negative, equality holds iff $Q_1=P(c_{t,1})$ and $Q_2=P(c_{t,2})$, proving a **capacity-independent lower bound** $I(c_{t,1};c_{t,2})$. When $c_{t,1}$ and $c_{t,2}$ are statistically independent, $I=0$ and the gap vanishes. When they are tightly coupled in RVQ residual space, scaling a parallel Transformer to arbitrary size still leaves permanent perplexity inflation and metallic artifacts.

#### 2. Generalized Delay Offsets $\Delta_q$: Causality Criterion and Step Arithmetic

Assign each codebook $q \in \{1,\dots,Q\}$ an integer offset $\Delta_q \in \mathbb{Z}_{\ge 0}$ so code $(t,q)$ is generated at global step $s = t + \Delta_q$. Total steps and algorithmic first-frame completion latency are:

$$S_{\mathrm{delay}} = T_a + \max_{1 \le q \le Q}\Delta_q, \qquad L_{\mathrm{delay}} = \frac{1 + \max_{1 \le q \le Q}\Delta_q}{f_r} \tag{4-5}$$

For any intra-frame pair $q' < q$, generating $c_{t,q}$ at step $s = t + \Delta_q$ can condition on coarser code $c_{t,q'}$ (generated at $s' = t + \Delta_{q'}$) if and only if $s' < s$, i.e., strict monotonicity:

$$\Delta_{q'} < \Delta_q \quad \forall\, 1 \le q' < q \le Q \tag{4-6}$$

The minimal integer solution to Eq. (4-6) is MusicGen's linear delay $\Delta_q = q - 1$, giving $S_{\mathrm{delay}} = T_a + Q - 1$ with joint probability and step-wise summed input embedding:

$$\begin{aligned}
P_{\mathrm{delay}}(\mathbf{C}) &= \prod_{s=1}^{T_a + Q - 1} \prod_{q=1}^{Q} P_{\theta}\!\left(c_{s-q+1,\,q} \;\middle|\; \{c_{s'-q'+1,\,q'}\}_{s' < s,\, 1 \le q' \le Q}\right), \\
\mathbf{x}_s^{\mathrm{in}} &= \sum_{q=1}^{Q} \mathbf{E}_q\!\left(c_{s-q,\,q}\right) \in \mathbb{R}^{d_{\mathrm{llm}}}
\end{aligned} \tag{4-7}$$

Out-of-bounds indices $s-q \notin [1, T_a]$ map to dedicated BOS/pad embeddings; from trunk state $\mathbf{h}_s$, $Q$ parallel linear heads $\mathbf{W}_q \in \mathbb{R}^{V_q \times d_{\mathrm{llm}}}$ emit per-codebook logits simultaneously.

**Degenerate-limit check**: Setting $\Delta_q \equiv 0$ collapses Eq. (4-5) and Eq. (4-7) to parallel decoding ($S = T_a$, zero intra-frame causal coverage); setting $Q=1$ merges flattening, parallel, and delay into standard 1D autoregression ($S = T_a$).

On the 8-second utterance of `E04-01` ($f_r = 12.5\ \mathrm{Hz},\ T_a = 100,\ Q = 8$), flattening takes $800$ steps whereas linear delay takes only $107$ steps—just $1.80\%$ of flattening's attention pairs ($55.4\times$ cheaper)—at the cost of raising frame-1 completion latency from $80\ \mathrm{ms}$ to $640\ \mathrm{ms}$.

#### 3. RQ-Transformer (Temporal-Depth Hierarchy) and Acoustic Delay $\Delta_{\mathrm{ac}}$

A $640\ \mathrm{ms}$ wait at $Q=8$ is still too slow for live full-duplex conversation. Moshi (`arXiv:2410.00037`; full-duplex state machine covered in Chapter 9) uses an **RQ-Transformer** splitting temporal and intra-frame depth modeling across two nested Transformers while aligning **Inner Monologue** text tokens $W_t$ at every time step $t$:

1. **Temporal Transformer (once per frame)**: Sums embeddings from all streams at step $t-1$ (text, system audio, user audio) into a large backbone (Moshi's 32-layer, $d_{\mathrm{temp}}=4096$, 7B Helium):
   $$\mathbf{e}_t^{\mathrm{in}} = \mathbf{E}_{\mathrm{txt}}(W_{t-1}) + \sum_{q=1}^{Q} \mathbf{E}_q^{(\mathrm{sys})}(\tilde{c}_{t-1,q}^{(\mathrm{sys})}) + \sum_{q=1}^{Q} \mathbf{E}_q^{(\mathrm{usr})}(\tilde{c}_{t-1,q}^{(\mathrm{usr})}), \qquad \mathbf{h}_t = \mathrm{TempTransformer}(\mathbf{e}_{1:t}^{\mathrm{in}}) \tag{4-8}$$
2. **Depth Transformer ($Q$ micro-steps inside frame $t$)**: First predicts Inner Monologue token $W_t$ from $\mathbf{h}_t$, then runs a compact 6-layer depth network ($d_{\mathrm{dep}}=1024$, with depth-specific weights $\mathbf{W}^{(q)}$) to generate each codebook autoregressively within the same frame:
   $$P\!\left(W_t, \tilde{\mathbf{c}}_t \;\middle|\; \mathbf{h}_t\right) = P_{\mathrm{temp}}\!\left(W_t \;\middle|\; \mathbf{h}_t\right) \prod_{q=1}^{Q} P_{\mathrm{dep}}^{(q)}\!\left(\tilde{c}_{t,q} \;\middle|\; \mathbf{h}_t,\, W_t,\, \tilde{c}_{t,1:q-1}\right) \tag{4-9}$$

To ease the tension of deciding both semantics ($q=1$) and fine acoustics ($q \ge 2$) in the exact same instant, Moshi adds a small **Acoustic Delay** $\Delta_{\mathrm{ac}}$ inside the depth module, shifting all $q \ge 2$ uniformly by $\Delta_{\mathrm{ac}}$ frames ($\boldsymbol{\Delta} = (0, \Delta_{\mathrm{ac}}, \Delta_{\mathrm{ac}}, \dots, \Delta_{\mathrm{ac}})$) for a theoretical latency of:

$$L_{\mathrm{RQ}} = \frac{1 + \Delta_{\mathrm{ac}}}{f_r} \tag{4-10}$$

At $f_r = 12.5\ \mathrm{Hz}$ with fine-tuned $\Delta_{\mathrm{ac}} = 1$, $L_{\mathrm{RQ}} = 2 \times 80 = 160\ \mathrm{ms}$ (versus $240\ \mathrm{ms}$ during $\Delta_{\mathrm{ac}}=2$ pre-training, `E04-02`), cutting $480\ \mathrm{ms}$ off $Q=8$ linear delay.

This speed carries a memory-bandwidth price (`E04-04`): giving each depth step separate weights inflates a shared 6-layer network from ~75.5M parameters to ~604.0M across 8 independent slots, turning Depth execution into a bandwidth bottleneck at batch size 1. Extending this backbone to vision, **MoshiVis** (`arXiv:2503.15633`) bridges frozen 7B Moshi with a frozen 400M PaliGemma2 SigLIP encoder through ~206M gated cross-attention adapters for full-duplex visual dialogue.

The table below compares all four factorizations alongside MiMo-Audio's patch grouping at $T_a=100,\ Q=8,\ f_r=12.5\ \mathrm{Hz}$ (`E04-01` & `E04-05`):

| Factorization Scheme | Global Steps $S$ | Attn Pairs vs. Flatten | Strict Intra-Frame Causality | Theoretical Frame-1 Latency | Primary Engineering Bottleneck |
|---|---|---|---|---|---|
| **Flatten** | $Q T_a = 800$ | $100.0\%$ | Yes | $80\ \mathrm{ms}$ ($Q$ trunk passes) | $Q\times$ length, $Q^2\times$ attention compute |
| **Parallel** | $T_a = 100$ | $1.58\%$ | **No** (bias $\ge I$) | $80\ \mathrm{ms}$ | Intra-frame independence degrades fidelity |
| **Linear Delay (MusicGen)** | $T_a + Q - 1 = 107$ | $1.80\%$ | Yes | $Q / f_r = 640\ \mathrm{ms}$ | First-frame latency scales linearly with $Q$ |
| **RQ-Transformer (Moshi)** | $T_a = 100$ (+ depth micro-steps) | $1.58\%$ | Yes | $(1+\Delta_{\mathrm{ac}})/f_r = 160\ \mathrm{ms}$ | High depth-weight bandwidth; rigid frame clock |
| **Patch Grouping (MiMo $P=4$)** | $\lceil T_a / P \rceil = 25$ | $0.10\%$ | Yes (in Patch Decoder) | $P / f_r = 320\ \mathrm{ms}$ ($160\ \mathrm{ms}$ at 25 Hz) | Must buffer $P$ frames before emitting first patch |

<a name="sec-4-1-4"></a>

### 4.1.4 Companion Figure Guide

Compare the quantitative curves and structural diagrams side by side:

![Figure 20: Global steps, attention overhead, and first-frame latency across four multi-stream autoregressive factorizations](../figures_en/fig20_ch04_delay_pattern_steps.png)

![Figure 101: Conceptual topology comparison of Flattening, Parallel, Delay Pattern, and RQ-Transformer](../figures_en/fig101_concept_four_ar_patterns.png)

- In **Figure 20**, watch how flattening's quadratic slope drives long-audio compute into a ceiling while delay patterns and RQ-Transformer hug the parallel lower bound. Then switch to the latency panel to see linear delay climb proportionally with $Q$ while RQ-Transformer ($\Delta_{\mathrm{ac}}=1$) holds flat at $160\ \mathrm{ms}$.
- In **Figure 101**, trace the dependency arrows: flattening unrolls the 2D grid into one long snake; parallel breaks vertical intra-frame links; delay patterns tilt vertical links into diagonal causal steps; and RQ-Transformer builds a fast vertical micro-relay inside every time slice.

<a name="sec-4-1-5"></a>

### 4.1.5 Failure Boundary

> **Section Failure Boundary**: When codebook depth reaches $Q \ge 16$ at $f_r = 12.5\ \mathrm{Hz}$, classic linear delay pushes first-frame completion past $1.28\ \mathrm{s}$, breaking the ~300 ms conversational turn threshold. Systems must then adopt a depth subnetwork (RQ-Transformer / MTP) or offload acoustic detail to a low-rate single codebook plus streaming flow-matching decoder.

---

<a name="sec-4-2"></a>

## 4.2 Single-Stream and Interleaved Speech-Text Autoregression: GLM-4-Voice, Step-Audio, and Kimi-Audio

Multi-codebook factorization solves how one Transformer generates rich RVQ grids. A bold competing paradigm asks: if we compress speech into a **single codebook (or minimal codebook pair)**, can we merge audio tokens straight into a text LLM's vocabulary and treat listening, thinking, and speaking as a single unified causal language model?

Let $\mathcal{V}_{\mathrm{txt}}$, $\mathcal{V}_{\mathrm{aud}}$, and $\mathcal{V}_{\mathrm{ctrl}}$ denote text BPE, discrete audio, and control vocabularies, forming $\mathcal{V}_{\mathrm{uni}} = \mathcal{V}_{\mathrm{txt}} \cup \mathcal{V}_{\mathrm{aud}} \cup \mathcal{V}_{\mathrm{ctrl}}$. A single-stream backbone optimizes standard next-token negative log-likelihood over unified sequence $\mathbf{u} = (u_1,\dots,u_N) \in \mathcal{V}_{\mathrm{uni}}^N$:

$$\mathcal{L}_{\mathrm{AR}}(\theta) = -\sum_{m=1}^{N} \log P_{\theta}\!\left(u_m \;\middle|\; u_{<m}\right), \qquad P_{\theta}\!\left(u_m \;\middle|\; u_{<m}\right) = \operatorname{softmax}\!\left(\mathbf{W}_{\mathrm{uni}} \mathbf{h}_m\right)_{u_m} \tag{4-11}$$

Early prototypes such as **Unified-IO 2** (`arXiv:2312.17172`, the first from-scratch autoregressive Transformer spanning vision, language, audio, and action), **SpeechGPT** (`arXiv:2305.11000`), and **AnyGPT** (`arXiv:2402.12226`) typically switched modalities turn by turn, causing multi-second first-packet latency.

Later, OpenMOSS's **SpeechGPT 2.0-preview** reached sub-200 ms latency via a $750\ \mathrm{bps}$ streaming codec and Codec Patchify, while **MOSS-Speech** (`arXiv:2510.00499`, Apache-2.0) introduced modality-based layer splitting for text-free S2S. Along this progression, **GLM-4-Voice**, **Step-Audio**, and **Kimi-Audio** matured single-stream architectures via interleaving ratios, dual-codebook cadence locking, and hybrid continuous inputs.

<a name="sec-4-2-1"></a>

### 4.2.1 GLM-4-Voice: 12.5 Hz Ultra-Low-Bitrate Single Codebook and 13:26 Interleaving

Zhipu AI's **GLM-4-Voice** (`arXiv:2412.02612`, official repo `zai-org/GLM-4-Voice`) tackles streaming latency and alignment through two tightly coupled choices:

1. **Ultra-low-bitrate single-codebook tokenizer**: Inserts one VQ bottleneck inside a Whisper encoder with vocabulary $V_a = 16{,}384$ ($\log_2 16{,}384 = 14\ \mathrm{bits}$/token) at $f_r = 12.5\ \mathrm{Hz}$ ($80\ \mathrm{ms}$/frame), yielding a total bitrate of just:
   $$R_{\mathrm{GLM}} = f_r \log_2 V_a = 12.5 \times 14 = 175\ \mathrm{bps} \tag{4-12}$$
   Using a single codebook avoids §4.1's multi-codebook expansion entirely; because $175\ \mathrm{bps}$ captures strong semantics and basic prosody only, a CosyVoice-derived streaming flow-matching decoder restores fine timbre and acoustic texture downstream.
2. **Strict `13:26` text-speech interleaving**: Continually pretrained from GLM-4-9B on ~1T mixed tokens, decoding alternates **13 text tokens followed immediately by 26 speech tokens** (an exact $1:2$ ratio):
   $$\mathbf{u}_{\mathrm{out}} = \big[\underbrace{w_1,\dots,w_{13}}_{13\ \text{text}},\; \underbrace{a_1,\dots,a_{26}}_{26\ \text{speech}\ (2.08\ \mathrm{s})},\; w_{14},\dots,w_{26},\; a_{27},\dots,a_{52},\;\dots\big] \tag{4-13}$$
   Each text block leads its speech block as an implicit script. The streaming vocoder begins emitting audio after receiving just the first **10 speech tokens** ($800\ \mathrm{ms}$ of audio, arriving at generation step $23$, `E04-06`) without waiting for sentence completion.

<a name="sec-4-2-2"></a>

### 4.2.2 Step-Audio: 2:3 Cadence Alignment Across 16.7 Hz and 25 Hz Dual Codebooks

Although GLM-4-Voice's $175\ \mathrm{bps}$ bottleneck is compact, a single discrete stream struggles with singing, rap, and nuanced emotional expression. StepFun's **Step-Audio** (`arXiv:2502.11946`, 130B unified speech-text LLM + 3B TTS decoder) keeps a single-stream transformer while introducing **dual-rate codebook interleaving**:

- **Linguistic / semantic codebook**: Frame rate $f_{\mathrm{sem}} \approx 16.7\ \mathrm{Hz}$ (exact harmonic rate $50/3\ \mathrm{Hz}$), vocabulary $V_{\mathrm{sem}} = 1{,}024$ ($10\ \mathrm{bits}$);
- **Acoustic codebook**: Frame rate $f_{\mathrm{ac}} = 25\ \mathrm{Hz}$, vocabulary $V_{\mathrm{ac}} = 4{,}096$ ($12\ \mathrm{bits}$).

Why lock the interleaving ratio to exactly **`2:3`**? Check the physical block duration of both streams (`E04-07`):

$$\Delta T_{\mathrm{sem}} = \frac{2}{50/3\ \mathrm{Hz}} = 0.12\ \mathrm{s}, \qquad \Delta T_{\mathrm{ac}} = \frac{3}{25\ \mathrm{Hz}} = 0.12\ \mathrm{s} \tag{4-14}$$

Every $120\ \mathrm{ms}$ aligns exactly to $2$ semantic tokens and $3$ acoustic tokens with zero temporal drift. Combined audio token rate is $16.7 + 25 = 41.7\ \mathrm{tokens/s}$ at $(50/3)\times 10 + 25\times 12 \approx 466.7\ \mathrm{bps}$ ($467\ \mathrm{bps}$ at nominal $16.7\ \mathrm{Hz}$).

This gives Step-Audio-Chat strong singing and dialect expressiveness, yet exposes the cost of single-stream flattening: $41.7\ \mathrm{tokens/s}$ is ~14$\times$ denser than text, rapidly exhausting context in long conversations.

Subsequent generations converged cleanly: **Step-Audio-AQAA** (`arXiv:2506.08967`) added end-to-end spoken QA with DPO, **Step-Audio 2** (`arXiv:2507.16632`) pivoted to an 8B latent acoustic encoder with tool calling, and **StepAudio 3 Realtime** (`arXiv:2609.14005`) introduced a parallel private Think-While-Speaking duplex loop (`98.9` Full-Duplex Bench, `56.0%` $\tau$-Voice); Step-Audio-R1's reasoning is covered in Chapters 7 and 11.

<a name="sec-4-2-3"></a>

### 4.2.3 Kimi-Audio: Hybrid Continuous+Discrete Inputs and Dual Parallel Output Heads

Both GLM-4-Voice and Step-Audio discretize incoming audio at the front-end; once quantization drops ambient scenes, background music, or subtle sighs, the backbone can never recover them. Moonshot AI's **Kimi-Audio** (`arXiv:2504.18425`, built on Qwen2.5-7B, ~9.8B total parameters) introduces an **asymmetric input-output architecture**:

1. **Hybrid Continuous + Discrete Input Fusion**: For every $12.5\ \mathrm{Hz}$ frame, Kimi-Audio extracts both a discrete semantic VQ token $c_t^{\mathrm{sem}}$ and a continuous Whisper acoustic vector $\mathbf{h}_t^{\mathrm{Whisper}}$, projecting and summing them frame by frame:
   $$\mathbf{x}_t^{\mathrm{in}} = \mathbf{E}_{\mathrm{sem}}\!\left(c_t^{\mathrm{sem}}\right) + \mathbf{W}_{\mathrm{ac}} \mathbf{h}_t^{\mathrm{Whisper}} \in \mathbb{R}^{d_{\mathrm{llm}}} \tag{4-15}$$
   This combines discrete semantic-text alignment with a continuous bypass preserving environmental sounds, music, and paralinguistics.
2. **Parallel Text and Audio Heads**: Rather than crowding text and audio into one shared softmax, the top of the trunk forks into separate text ($\mathbf{W}_{\mathrm{txt}}$) and audio semantic ($\mathbf{W}_{\mathrm{aud}}$) projection heads, feeding a chunk-wise streaming flow-matching detokenizer.

The table below contrasts the core design trade-offs across all three flagships:

| Dimension | GLM-4-Voice (`2412.02612`) | Step-Audio (`2502.11946`) | Kimi-Audio (`2504.18425`) |
|---|---|---|---|
| **Language Backbone** | GLM-4-9B (1T-token continual PT) | Step-1 130B | Qwen2.5-7B (~9.8B total) |
| **Input Representation** | 12.5 Hz single-codebook VQ | 16.7+25 Hz dual-codebook VQ | **12.5 Hz discrete semantic + continuous Whisper** |
| **Audio Output Rate** | 12.5 Hz, $V=16384$, 175 bps | 41.7 tok/s, 467 bps (2:3 interleave) | 12.5 Hz discrete semantic tokens |
| **Output Head Structure** | Unified vocab interleave (`13:26`) | Unified vocab interleave (`2:3`) | **Separate parallel text + audio heads** |
| **Waveform Decoder** | Streaming CosyVoice FM (10-tok start) | Flow matching + neural vocoder | Chunk-wise streaming flow-matching detokenizer |
| **Strength & Limitation** | Ultra-low bitrate; fine detail relies on vocoder | Rich singing & prosody; $14\times$ sequence bloat | Unifies audio understanding & chat; lacks native vision |

<a name="sec-4-2-4"></a>

### 4.2.4 Unified-Vocab Softmax Competition vs. Separate Parallel Heads: Derivation and Hand Example

Kimi-Audio's split output heads address a recurring numerical instability in multimodal LLMs: **Unified-Vocabulary Softmax Partition-Function Competition**.

#### 1. Intuition and Hand-Worked Toy Example

In a unified vocabulary, even when the current step must emit a text token, the softmax denominator still sums exponentials over the entire audio vocabulary. Take target text token $y^* = 0$, text logits $\boldsymbol{\ell}_{\mathrm{txt}} = [2.5, 1.0, 0.2, -0.5]^\top$, and audio logits $\boldsymbol{\ell}_{\mathrm{aud}} = [1.2, 0.8, 0.5, 0.1, -0.2, -0.6]^\top$ (`E04-08`):

- **Separate parallel heads**: Text softmax sums only over $\boldsymbol{\ell}_{\mathrm{txt}}$, giving $Z_{\mathrm{txt}} = e^{2.5}+e^{1.0}+e^{0.2}+e^{-0.5} \approx 16.720$, $p_{\mathrm{sep}}(y^*) \approx 0.7282$, and $\mathcal{L}_{\mathrm{sep}} \approx 0.3171\ \mathrm{nats}$. Drift in the audio head leaves $\mathcal{L}_{\mathrm{sep}}$ completely untouched.
- **Unified vocabulary head**: The denominator becomes $Z_{\mathrm{uni}} = Z_{\mathrm{txt}} + Z_{\mathrm{aud}}$ with baseline $Z_{\mathrm{aud}} \approx 9.662$. Text probability mass shrinks to $16.720 / (16.720+9.662) = 63.38\%$ ($36.62\%$ leaks to audio tokens), lifting loss to $\mathcal{L}_{\mathrm{uni}} \approx 0.7732\ \mathrm{nats}$. If dense audio gradients push audio logits up by $+2.0$, $Z_{\mathrm{aud}}$ inflates by $e^2 \approx 7.39\times$, leakage surges to $81.02\%$, and text loss jumps to $1.9791\ \mathrm{nats}$.

#### 2. Zero-Skip Exact Derivation and Gradient Coupling

Write $Z_{\mathrm{uni}} = Z_{\mathrm{txt}} + Z_{\mathrm{aud}}$, where $Z_{\mathrm{txt}} = \sum_{v \in \mathcal{V}_{\mathrm{txt}}} e^{\ell_v}$ and $Z_{\mathrm{aud}} = \sum_{u \in \mathcal{V}_{\mathrm{aud}}} e^{\ell_u}$. For text target $y^* \in \mathcal{V}_{\mathrm{txt}}$, the excess loss and backward gradient spilling into audio logits are exact:

$$\begin{aligned}
\mathcal{L}_{\mathrm{uni}} - \mathcal{L}_{\mathrm{sep}}
&= \left(-\ell_{y^*} + \log(Z_{\mathrm{txt}} + Z_{\mathrm{aud}})\right) - \left(-\ell_{y^*} + \log Z_{\mathrm{txt}}\right) \\
&= \log\!\left(\frac{Z_{\mathrm{txt}} + Z_{\mathrm{aud}}}{Z_{\mathrm{txt}}}\right)
= -\log\!\left(1 - P_{\mathrm{leak}}^{\mathrm{aud}}\right), \qquad
P_{\mathrm{leak}}^{\mathrm{aud}} \triangleq \frac{Z_{\mathrm{aud}}}{Z_{\mathrm{txt}} + Z_{\mathrm{aud}}} \\
\frac{\partial \mathcal{L}_{\mathrm{uni}}}{\partial \ell_u}
&= \frac{e^{\ell_u}}{Z_{\mathrm{txt}} + Z_{\mathrm{aud}}} = P_{\mathrm{uni}}(u) > 0 \quad \forall\, u \in \mathcal{V}_{\mathrm{aud}}, \qquad
\sum_{u \in \mathcal{V}_{\mathrm{aud}}} \left|\frac{\partial \mathcal{L}_{\mathrm{uni}}}{\partial \ell_u}\right| = P_{\mathrm{leak}}^{\mathrm{aud}}
\end{aligned} \tag{4-16}$$

**Degenerate limit and engineering takeaway**: As $Z_{\mathrm{aud}} / Z_{\mathrm{txt}} \to 0$, $P_{\mathrm{leak}}^{\mathrm{aud}} \to 0$ and the unified head approaches separate heads. Yet during mixed-modal training, high audio frame rates drive hidden-norm drift that pits $Z_{\mathrm{aud}}$ against $Z_{\mathrm{txt}}$, causing gradient oscillation and text forgetting.

This explains why Chameleon (`arXiv:2405.09818`) required **QK-Norm** and **z-loss** ($\lambda_z \log^2 Z_{\mathrm{uni}}$) for stabilization, and why single-stream models rely heavily on massive text replay. Separate parallel heads sever partition competition naturally and permit per-modality sampling temperatures, trading off explicit modality scheduling.

<a name="sec-4-2-5"></a>

### 4.2.5 Failure Boundary

> **Section Failure Boundary**: When audio frame rate exceeds text rate by more than $4\times$ inside a unified-vocabulary single-stream model without massive text replay (or QK-Norm and z-loss stabilization), partition-function competition reliably triggers text-reasoning degradation (the "speech tax"). Meanwhile, ultra-low single-codebook bitrates (e.g., $175\ \mathrm{bps}$) cannot faithfully represent overlapping speakers, musical textures, or complex ambient scenes.

---

<a name="sec-4-3"></a>

## 4.3 Decoupled Thinker-Talker Dual Systems and 3D Time-Aligned RoPE (TMRoPE)

Section 4.2 showed that packing high-rate audio tokens into one shared softmax invites partition competition and text degradation. Falling back to classical cascades (ASR $\to$ text LLM $\to$ TTS), however, destroys tone, sarcasm, and ambient cues at the discrete text bottleneck while stacking over a second of serial latency.

Production omni-modal systems converged on **Decoupled Thinker-Talker Dual Systems (Paradigm E)** paired with **3D Time-Aligned Multimodal RoPE (TMRoPE)**. Decoupling lets the "brain" (Thinker) and "vocal tract" (Talker) specialize across a continuous hidden-state bridge—nearly eliminating the speech tax—while TMRoPE anchors text, audio, and video onto one physical wall-clock axis to eliminate 1D audio-visual misalignment.

<a name="sec-4-3-1"></a>

### 4.3.1 Dual-Track Bridge (Hidden States + Text Tokens): Why Thinker-Talker Is Not a Cascade

Let $\mathbf{Z}_{\mathrm{omni}}$ denote encoded, time-aligned multimodal context (text, continuous audio, images, and video patches). The Thinker ($\theta_T$) reasons and emits text tokens autoregressively like a standard multimodal LLM:

$$\mathbf{h}_i^{\mathrm{think}} = \mathrm{Thinker}_{\theta_T}\!\left(\mathbf{Z}_{\mathrm{omni}},\, w_{<i}\right) \in \mathbb{R}^{d_T}, \qquad P_{\mathrm{think}}\!\left(w_i \;\middle|\; w_{<i}, \mathbf{Z}_{\mathrm{omni}}\right) = \operatorname{softmax}\!\left(\mathbf{W}_{\mathrm{txt}} \mathbf{h}_i^{\mathrm{think}}\right)_{w_i} \tag{4-17}$$

The decisive difference lies in the **dual-track bridge** linking Thinker to Talker. A cascade passes only discrete sampled tokens $w_i$ to TTS, whereas Thinker-Talker (Qwen2.5-Omni, Qwen3-Omni) streams both Thinker's continuous top hidden state $\mathbf{h}_i^{\mathrm{think}}$ and the sampled token embedding $\mathbf{E}_{\mathrm{txt}}(w_i)$ into the Talker space:

$$\mathbf{c}_i = \phi_{\mathrm{bridge}}\!\left(\mathbf{h}_i^{\mathrm{think}},\, \mathbf{E}_{\mathrm{txt}}(w_i)\right) \in \mathbb{R}^{d_S} \tag{4-18}$$

In `E04-09`'s linear-gating check $\mathbf{c}_i = \alpha \mathbf{W}_h \mathbf{h}_i^{\mathrm{think}} + (1-\alpha)\mathbf{W}_e \mathbf{E}_{\mathrm{txt}}(w_i)$, two responses emit identical text `"Great job"` (shared $\mathbf{e}_{\mathrm{same}}$) with opposite Thinker affect states: sincere $\mathbf{h}_1=[0.8,0.6,0.4,0.2]^\top$ vs. sarcastic $\mathbf{h}_2=[-0.8,-0.6,0.4,0.2]^\top$ (distance $2.0$).

Setting $\alpha=0$ (pure text cascade) collapses the downstream conditioning gap to $0.0$, erasing paralinguistic intent completely. Enabling the continuous bridge ($\alpha=0.5$) immediately preserves a crisp separation of $1.0$ at the Talker input.

Receiving streaming conditioning $\mathbf{c}_{\le \pi(t)}$ (where $\pi(t)$ maps audio steps to arriving text steps), the Talker ($\theta_S$) runs concurrently at rate $f_r$ (e.g., $12.5\ \mathrm{Hz}$) to emit multi-codebook frames $\mathbf{a}_t = (a_{t,0}, a_{t,1}, \dots, a_{t,Q-1})$ (using Qwen3-Omni's 0-indexed primary codebook convention; see Appendix A for cross-repo indexing):

$$P_{\mathrm{talk}}\!\left(\mathbf{a}_{1:T_a} \;\middle|\; \mathbf{c}_{1:L_y}\right) = \prod_{t=1}^{T_a} \underbrace{P_{\theta_S}\!\left(a_{t,0} \;\middle|\; \mathbf{a}_{<t},\, \mathbf{c}_{\le \pi(t)}\right)}_{\mathrm{Talker\ AR:\ CB\ 0}} \cdot \underbrace{\prod_{q=1}^{Q-1} P_{\theta_{\mathrm{MTP}}}\!\left(a_{t,q} \;\middle|\; \mathbf{h}_t^{\mathrm{talk}},\, a_{t,<q}\right)}_{\mathrm{MTP:\ residual\ CBs\ }1\dots Q-1} \tag{4-19}$$

This decoupled and progressive-alignment paradigm inspired diverse open omni-modal variants:

- **Frozen-trunk and dual-resolution decoupling**: **Freeze-Omni** (`arXiv:2411.00774`) freezes Thinker weights entirely ($\nabla_{\theta_T}\mathcal{L} = \mathbf{0}$) for zero text forgetting; **LLaMA-Omni 2** (`arXiv:2505.02625`) attaches a gated read/write streaming decoder; Alibaba Tongyi's **Fun-Audio-Chat** (`arXiv:2512.20156`, Apache-2.0, 8B / 30B-A3B / Duplex) resolves speech-text rate mismatch via Dual-Resolution Speech Representation and Core-Cocktail training (`83.21%` VoiceBench at 8B; `77.9%` MMAU at 30B-A3B); and **MGM-Omni** (`arXiv:2509.25131`) uses a decoupled brain-mouth dual track scaling past 1-hour audio with chunk-based zero-shot cloning.
- **Progressive alignment and edge TDM**: **VITA-1.5** (`arXiv:2501.01957`), **Ola** (`arXiv:2502.04328`), and **OpenOmni** (`arXiv:2501.04561`, adding emotional DPO streaming decoding) stage cross-modal alignment to curb gradient shock. On edge devices, keep the two **MiniCPM-o** generations distinct: **MiniCPM-o 2.6** (8B) combines SigLIP-400M + Whisper-medium + Qwen2.5-7B + ChatTTS-200M, whereas **MiniCPM-o 4.5** (`arXiv:2604.27393`, 9B) upgrades to SigLIP 2 + Whisper-medium + Qwen3-8B + a ~0.3B CosyVoice2 head for Omni-Flow full-duplex interaction (Chapter 9).

![Figure 102: Qwen3-Omni decoupled Thinker-Talker dual system and continuous hidden-state bridge topology](../figures_en/fig102_concept_thinker_talker_qwen3.png)

In **Figure 102**, trace the central dual-track bridge closely. The upper text track keeps spoken content strictly faithful to reasoned output, while the lower continuous hidden track injects emotion, pacing, and prosodic intent straight into the Talker without letting acoustic gradients corrupt Thinker's text weights.

<a name="sec-4-3-2"></a>

### 4.3.2 3D Time-Aligned Multimodal RoPE (TMRoPE) and 40 ms Chunk Interleaving

When a Thinker ingests text, audio, and video together, standard 1D RoPE hits a fundamental **physical time-misalignment barrier**.

#### 1. Physical Intuition: Why 1D RoPE Tears Audio-Visual Synchronization Apart

Standard 1D RoPE rotates tokens strictly by sequence counter $m = 0,1,2,\dots$, so attention scores depend only on index offset $m - n$. Yet modalities differ wildly in token density: $2\ \mathrm{s}$ of $25\ \mathrm{Hz}$ audio uses only $50$ tokens, while $2\ \mathrm{fps}$, $16\times 16$-patch video over the same $2\ \mathrm{s}$ uses $4 \times 256 = 1{,}024$ tokens. Under 1D indexing, lip frames and speech at the exact same moment $t_{\mathrm{c}} = 1.0\ \mathrm{s}$ sit hundreds of positions apart, and any change in frame rate or resolution invalidates learned offsets.

**M-RoPE** (Qwen2-VL, `arXiv:2409.12191`) took the first step by splitting each attention head into temporal, height, and width subspaces, yet still counted time by video frame index rather than wall-clock seconds. **Qwen2.5-Omni** (`arXiv:2503.20215`) advanced this into **TMRoPE (Time-Aligned Multimodal RoPE)**, locking the temporal axis directly to a shared **physical clock tick** (default $\Delta t_{\mathrm{tick}} = 40\ \mathrm{ms}$) and interleaving audio-video chunks every $2\ \mathrm{s}$.

#### 2. Minimal Hand-Worked Example: 4-Second Audio-Video Alignment on a 40 ms Clock

Take a $4\ \mathrm{s}$ clip with $25\ \mathrm{Hz}$ audio (one token per $40\ \mathrm{ms}$, $100$ tokens total) and $2\ \mathrm{fps}$ video (8 frames at $0.0, 0.5, \dots, 3.5\ \mathrm{s}$, each $16\times 16 = 256$ patches, $2{,}048$ tokens total), chunked into two $2\ \mathrm{s}$ windows placing video before audio (`E04-11`):

- **Chunk 0 ($[0, 2)\ \mathrm{s}$)**: 4 video frames (1D indices $0\sim 1023$) followed by 50 audio tokens (1D indices $1024\sim 1073$).
- **Checking alignment at $t_{\mathrm{c}} = 1.0\ \mathrm{s}$**:
  - **1D RoPE view**: Video frame 2 ($t_{\mathrm{c}} = 1.0\ \mathrm{s}$) top-left patch `(0,0)` sits at index $512$, while audio token 25 ($t_{\mathrm{c}} = 1.0\ \mathrm{s}$) sits at index $1024 + 25 = 1049$—a **537-token gap** (reaching **1,024 tokens** at $t_{\mathrm{c}} = 0.0\ \mathrm{s}$).
  - **3D TMRoPE view**: Quantizing at $40\ \mathrm{ms}$ assigns both modalities time coordinate $\lfloor 1000 / 40 \rfloor = 25$: video patch `(25, 0, 0)` and audio `(25, 25, 25)` have an exact relative time offset of **$25 - 25 = 0$**.

#### 3. Zero-Skip Exact Derivation: `[16, 24, 24]` Split Rotation and Dual-Property Proof

For head dimension $d_h$ ($d_h = 128$ in Qwen2.5-Omni-7B, giving $64$ 2D rotation pairs), define geometric frequencies $\theta_j = B_{\mathrm{rope}}^{-2j/d_h}$ ($j = 0,\dots,d_h/2 - 1$) with base $B_{\mathrm{rope}} = 10000$ (or extended long-context base).

TMRoPE partitions the $64$ pairs via `mrope_section = [16, 24, 24]` into three orthogonal subspaces—16 temporal pairs (32 dims), 24 height pairs (48 dims), and 24 width pairs (48 dims)—forming a block-diagonal orthogonal rotation for $\mathbf{p} = (p_t, p_h, p_w)$:

$$\mathbf{R}_{\Theta}(\mathbf{p}) = \operatorname{diag}\!\Big(\underbrace{\mathbf{R}_{\Theta^{(t)}}(p_t)}_{32\ \mathrm{dims}},\; \underbrace{\mathbf{R}_{\Theta^{(h)}}(p_h)}_{48\ \mathrm{dims}},\; \underbrace{\mathbf{R}_{\Theta^{(w)}}(p_w)}_{48\ \mathrm{dims}}\Big) \in \mathbb{R}^{128 \times 128} \tag{4-20}$$

Each $2\times 2$ block is a planar rotation $\mathbf{R}_2(\phi) = \begin{pmatrix}\cos\phi & -\sin\phi \\ \sin\phi & \cos\phi\end{pmatrix}$ with angles $\phi_j = p_t \theta_j$ ($0 \le j < 16$), $\phi_j = p_h \theta_j$ ($16 \le j < 40$), and $\phi_j = p_w \theta_j$ ($40 \le j < 64$). Modality 3D coordinates are assigned uniformly on the shared clock ($\Delta t_{\mathrm{tick}} = 40\ \mathrm{ms}$, preceding offset $p_0$):

$$\begin{aligned}
\mathbf{p}_{\mathrm{txt}}(n) &= (n,\; n,\; n), \\
\mathbf{p}_{\mathrm{aud}}(t_{\mathrm{c}}) &= \big(p_t(t_{\mathrm{c}}),\; p_t(t_{\mathrm{c}}),\; p_t(t_{\mathrm{c}})\big), \qquad p_t(t_{\mathrm{c}}) = \left\lfloor \frac{t_{\mathrm{c}}}{\Delta t_{\mathrm{tick}}} \right\rfloor + p_0, \\
\mathbf{p}_{\mathrm{vid}}(t_{\mathrm{c}}, r, c) &= \big(p_t(t_{\mathrm{c}}),\; r,\; c\big)
\end{aligned} \tag{4-21}$$

Splitting $\mathbf{q} = [\mathbf{q}^{(t)};\mathbf{q}^{(h)};\mathbf{q}^{(w)}]$ and $\mathbf{k} = [\mathbf{k}^{(t)};\mathbf{k}^{(h)};\mathbf{k}^{(w)}]$ and using $\mathbf{R}_2(\phi)^\top \mathbf{R}_2(\psi) = \mathbf{R}_2(\psi - \phi)$ yields the rotated dot product directly:

$$\begin{aligned}
\left\langle \mathbf{R}_{\Theta}(\mathbf{p}_q)\mathbf{q},\; \mathbf{R}_{\Theta}(\mathbf{p}_k)\mathbf{k} \right\rangle
&= \mathbf{q}^\top \mathbf{R}_{\Theta}(\mathbf{p}_q)^\top \mathbf{R}_{\Theta}(\mathbf{p}_k) \mathbf{k} \\
&= \sum_{a \in \{t,h,w\}} \left(\mathbf{q}^{(a)}\right)^\top \mathbf{R}_{\Theta^{(a)}}(p_{q,a})^\top \mathbf{R}_{\Theta^{(a)}}(p_{k,a}) \mathbf{k}^{(a)} \\
&= \sum_{a \in \{t,h,w\}} \left(\mathbf{q}^{(a)}\right)^\top \mathbf{R}_{\Theta^{(a)}}\!\left(p_{k,a} - p_{q,a}\right) \mathbf{k}^{(a)}
\end{aligned} \tag{4-22}$$

**Degenerate limits and numerical checks (`E04-10`)**:

1. **Exact text-RoPE reduction**: For text coordinates $\mathbf{p}_{\mathrm{txt}}(n) = (n, n, n)$, all three subspaces share coordinate $n$, so Eq. (4-20) matches standard 1D RoPE across every frequency pair with exact $0.0$ error—preserving pretrained text LLM positional priors intact.
2. **3D relative translation invariance**: Shifting both query and key by any $(\delta_t, \delta_h, \delta_w)$ leaves every difference $(p_{k,a} - p_{q,a})$ unchanged while preserving Euclidean norm $\|\mathbf{R}_\Theta(\mathbf{p})\mathbf{q}\|_2 = \|\mathbf{q}\|_2$ (`E04-10` dot-product shift error $7.1\times 10^{-15}$).
3. **Physical frequency allocation and broadcast sync (ITU-R BT.1359)**: Assigning the 16 highest-frequency pairs to time resolves millisecond audio-lip offsets crisply while bounded 2D grids $(r, c)$ use the 48 spatial pairs. Under broadcast standard **ITU-R BT.1359-1 / EBU R37** using Chapter 8 §8.3's lag convention $\Delta_{\mathrm{AV}} = t_{\mathrm{aud}} - t_{\mathrm{vid}}$ (opposite in sign to Chapter 17 §17.2's $\Delta_{\mathrm{sync}}$), detectability spans $[-45, +125]\ \mathrm{ms}$ and tight lip-sync spans $[-40, +60]\ \mathrm{ms}$—placing TMRoPE's $40\ \mathrm{ms}$ tick right at the strict audio-early margin.

![Figure 21: 1D RoPE vs. 3D TMRoPE 40 ms wall-clock 2-second chunk interleaving comparison](../figures_en/fig21_ch04_tmrope_40ms_timeline.png)

![Figure 103: 3D TMRoPE space-time coordinate cube and 16-24-24 rotation subspace decomposition](../figures_en/fig103_concept_tmrope_3d_cube.png)

In **Figure 21** and **Figure 103**, observe how 1D sequence indexing pushes synchronized audio and video far apart within a $2\ \mathrm{s}$ chunk, whereas snapping onto the $40\ \mathrm{ms}$ clock zeroes temporal skew instantly. Figure 103 places text diagonal $(n,n,n)$, audio diagonal $(p_t,p_t,p_t)$, and video slices $(p_t,r,c)$ inside one shared 3D cube so every temporal cross-section aligns naturally.

<a name="sec-4-3-3"></a>

### 4.3.3 Dual-System KV Cache Memory Budget: Thinker + Talker + Streaming Encoder

Decoupling eliminates the speech tax, yet requires serving engines to maintain three simultaneous caches: **Thinker KV**, **Talker KV**, and a **bounded streaming-encoder sliding-window KV**. Applying Chapter 0's GQA KV formula gives total per-session bytes:

$$M_{\mathrm{KV}}^{\mathrm{omni}} = \underbrace{2 L_T B H_{\mathrm{kv}}^{(T)} S_{\mathrm{think}} d_h^{(T)} b}_{\mathrm{Thinker\ KV}} + \underbrace{2 L_S B H_{\mathrm{kv}}^{(S)} S_{\mathrm{talk}} d_h^{(S)} b}_{\mathrm{Talker\ KV}} + \underbrace{2 L_E B H_{\mathrm{kv}}^{(E)} S_{\mathrm{win}} d_h^{(E)} b}_{\mathrm{Encoder\ window\ KV,\ }O(1)} \tag{4-23}$$

Here $b$ is bytes per element ($b=2$ in BF16), using binary units $\mathrm{MiB} = 2^{20}\ \mathrm{B}$ and $\mathrm{GiB} = 2^{30}\ \mathrm{B}$ (`N7`). Suppose a $D$-second voice session feeds $12.5\ \mathrm{Hz}$ audio plus $3.5\ \mathrm{tokens/s}$ text ($16\ \mathrm{tokens/s}$) into Thinker, caches $8\ \mathrm{tokens/s}$ in Talker at $50\%$ duty cycle, and bounds the encoder window to $8\ \mathrm{s}$ ($S_{\mathrm{win}} = 100$ frames).

Plugging in a Qwen3-Omni-scale geometry ($B=1$, BF16)—Thinker $48\mathrm{L},\ H_{\mathrm{kv}}=4,\ d_h=128$; Talker $24\mathrm{L},\ H_{\mathrm{kv}}=4,\ d_h=128$; Encoder $32\mathrm{L},\ H_{\mathrm{kv}}=16,\ d_h=80$—`E04-12` yields:

| Session Duration | Thinker Seq / Memory | Talker Seq / Memory | Encoder Window / Memory | Total 3-Subsystem Memory | Thinker Share |
|---|---|---|---|---|---|
| **1 min (60 s)** | 960 / 90.00 MiB | 480 / 22.50 MiB | 100 / 15.62 MiB | **128.12 MiB** | 70.24% |
| **10 min (600 s)** | 9,600 / 900.00 MiB | 4,800 / 225.00 MiB | 100 / 15.62 MiB | **1,140.62 MiB (1.11 GiB)** | 78.90% |
| **60 min (3600 s)** | 57,600 / 5.2734 GiB | 28,800 / 1.3184 GiB | 100 / 15.62 MiB | **6.6071 GiB** | 79.82% |

Adding a $2\ \mathrm{fps}$ video stream (e.g., 64 visual tokens/frame = 128 tokens/s) accelerates Thinker token growth by $9\times$, pushing a single 10-minute audio-video session to roughly $8.15\ \mathrm{GiB}$ ($9 \times 900 + 225 + 15.62\ \mathrm{MiB}$). This directly motivates Qwen3.5-Omni's 3:1 hybrid linear attention in §4.4 (serving-time cache pruning is covered in Chapter 12).

![Figure 22: Dual-system KV cache growth for Thinker, Talker, and bounded streaming encoder over session duration](../figures_en/fig22_ch04_dual_kv_memory.png)

In **Figure 22**, note the three slopes: the bounded streaming encoder stays flat along the bottom axis ($15.62\ \mathrm{MiB}$), Talker grows at one quarter of Thinker's rate, and Thinker rapidly dominates total memory once video streams are enabled.

<a name="sec-4-3-4"></a>

### 4.3.4 Failure Boundary

> **Section Failure Boundary**: Decoupled Thinker-Talker systems suffer from **Acoustic-Feedback Blindness**—if Thinker's history stores only its own generated text without writing back Talker's actual cut-off point during user barge-in or expressive playback, Thinker cannot know which word it actually spoke before interruption. Moreover, fixed $40\ \mathrm{ms}$ TMRoPE ticks cannot resolve sub-frame transients shorter than $40\ \mathrm{ms}$ (such as plosive releases or tight lip-sync offsets).

---

<a name="sec-4-4"></a>

## 4.4 Open-Source Omni Flagships: Qwen2.5/3/3.5/3.8-Omni, MiMo-Audio, and Gemma 4

Open omni-modal backbones underwent a structural compute shift from dense Transformers to **Sparse Mixture-of-Experts (Sparse MoE)** and **hybrid linear attention**. An omni model must house multilingual world knowledge, fine visual perception, and low-latency streaming speech in one package; dense 30B–500B parameters blow past real-time memory-bandwidth limits, whereas Sparse MoE decouples total capacity from per-step compute. Before dissecting the Qwen-Omni family, anchor two core backbone primitives.

> **Prerequisite Micro-Bridge: Sparse Top-$k$ MoE Routing and Gated DeltaNet Intuition**. Before reading Eq. (4-24) through Eq. (4-30), keep two levers in mind. **Sparse MoE** replaces one dense FFN with $E$ parallel experts and activates only the top-$k$ per token via a lightweight router, separating total capacity from per-step FLOPs while auxiliary load balancing prevents expert collapse. **Gated DeltaNet** compresses history into a fixed associative matrix $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ using a decay gate $\alpha_t$ and targeted key-erase step $\beta_t$, cutting 256k KV memory by ~75% in 3:1 hybrids with full Softmax GQA.

<a name="sec-4-4-1"></a>

### 4.4.1 Sparse Top-$k$ MoE Router: Formulation, Load Balancing, and Active-Parameter Arithmetic

#### 1. Physical Intuition and Hand-Worked Toy Example

Sparse MoE replaces each monolithic dense FFN with $E$ smaller parallel "expert" FFNs gated by a lightweight linear router $\mathbf{W}_r \in \mathbb{R}^{E \times d}$. Each token activates only its top-$k$ scoring experts ($k \ll E$), leaving $E-k$ experts idle and allowing text, audio, and vision tokens to specialize naturally without capacity interference.

Check an $E=8,\ k=1$ load-balancing boundary example (`E04-13`). When 8 tokens split uniformly across all 8 experts ($f_e = 1/8$, mean router probability $P_e = 1/8$), auxiliary load-balancing loss equals $\mathcal{L}_{\mathrm{aux}} = 8 \sum_{e=1}^8 (1/8)(1/8) = 1.0$. Under complete **expert collapse** (every token routed with probability $1$ to expert 0: $f_0=1, P_0=1$, all others $0$), loss jumps to $\mathcal{L}_{\mathrm{aux}} = 8 \times (1\times 1) = 8.0$.

#### 2. Zero-Skip Derivation and Bounds Proof

Given token hidden state $\mathbf{x}_i \in \mathbb{R}^d$, the router computes probabilities $\mathbf{p}_i = \operatorname{softmax}(\mathbf{W}_r \mathbf{x}_i) \in \Delta^{E-1}$, selects top-$k$ indices $\mathcal{S}_k(\mathbf{x}_i)$, renormalizes their weights, and sums the selected experts:

$$\tilde{g}_{i,e} = \frac{p_{i,e}}{\sum_{j \in \mathcal{S}_k(\mathbf{x}_i)} p_{i,j}} \quad (e \in \mathcal{S}_k(\mathbf{x}_i)), \qquad \mathbf{y}_i = \sum_{e \in \mathcal{S}_k(\mathbf{x}_i)} \tilde{g}_{i,e}\,\mathrm{FFN}_e(\mathbf{x}_i) \tag{4-24}$$

To prevent routing collapse onto a few popular experts, Switch/GShard statistics track discrete dispatch fraction $f_e$ and mean continuous routing probability $P_e$ over batch size $N$, forming the differentiable auxiliary loss:

$$\begin{aligned}
f_e &= \frac{1}{k N}\sum_{i=1}^{N}\mathbb{I}\!\left[e \in \mathcal{S}_k(\mathbf{x}_i)\right], \qquad
P_e = \frac{1}{N}\sum_{i=1}^{N} p_{i,e}, \qquad
\sum_{e=1}^{E} f_e = \sum_{e=1}^{E} P_e = 1, \\
\mathcal{L}_{\mathrm{aux}} &= E \sum_{e=1}^{E} f_e P_e
\end{aligned} \tag{4-25}$$

**Bounds and degenerate check**: Under uniform balance ($f_e = P_e = 1/E$), $\mathcal{L}_{\mathrm{aux}} = E \cdot E \cdot (1/E^2) = 1$. Since $0 \le f_e, P_e \le 1$, $\sum_e f_e P_e \le (\max_e f_e)\sum_e P_e \le 1$ proves the exact upper bound $\mathcal{L}_{\mathrm{aux}} \le E$, attained under single-expert collapse. Without shared experts, per-token FFN compute sparsity is:

$$\rho_{\mathrm{FFN}} = \frac{k}{E}, \qquad \mathrm{Speedup}_{\mathrm{FFN}} = \frac{E}{k} \tag{4-26}$$

Plugging **Qwen3-Omni Thinker**'s public specs into `E04-14`—48 layers, $d=2048$, $E=128$ SwiGLU experts, Top-8 active, per-expert $d_{\mathrm{ff}}=768$, 32 Q heads, 4 KV heads ($d_h=128$)—yields **$30.53\ \mathrm{B}$** total and **$3.35\ \mathrm{B}$** active parameters ($1/16$ FFN sparsity), matching the official `30.5B total / 3.3B active` figure to two decimals.

<a name="sec-4-4-2"></a>

### 4.4.2 Qwen2.5-Omni to Qwen3-Omni: From Sliding-Window DiT to All-MoE Causal 234 ms Decoding

Alibaba's Qwen-Omni line illustrates a two-generation architectural leap:

1. **Qwen2.5-Omni (`arXiv:2503.20215`, March 2025)**: Established the Thinker-Talker + TMRoPE template using a Whisper-large-v3-derived 25 Hz audio encoder (2 s block attention), a dense Qwen2.5-7B Thinker with a 24-layer ($d=896$) Talker, and a **22-layer sliding-window flow-matching DiT** + modified BigVGAN. Its DiT uses `block_size = 24`, attending over 2 lookback blocks, the current block, and 1 lookahead block (4 blocks total), defaulting in open-source code to 10 Euler steps (default steps undisclosed in the paper).
   - **License Warning**: Qwen2.5-Omni carries a **split license**—7B is Apache-2.0 (commercial), whereas 3B is Qwen Research License (non-commercial) and should not be deployed in commercial production.
2. **Qwen3-Omni (`arXiv:2509.17765`, September 2025, full Apache-2.0)**: Rebuilt the front-end, dual backbones, and vocoder from scratch to reach **234 ms** theoretical cold-start first-packet latency (~211 ms audio-only, ~507 ms audio-video; sub-module millisecond breakdown undisclosed):
   - **AuT (Audio Transformer, ~0.6B)**: Replaces ASR-biased Whisper, pre-trained from scratch on **20 million hours** of supervised audio; 100 Hz 128-Mel inputs pass through **$8\times$ Conv2D downsampling** to **$12.5\ \mathrm{Hz}$** with **1 s–8 s dynamic block-window attention** supporting up to 40-minute streaming cache (exact layer count/width undisclosed).
   - **All-MoE Thinker + MoE Talker + 5-Layer MTP (~35.3B full bundle)**: Thinker scales to **30.5B (3.3B active)** MoE; Talker upgrades to **3B-A0.3B** MoE predicting primary codebook $a_{t,0}$ at $12.5\ \mathrm{Hz}$, while a **5-layer MTP head (~80M)** fills the remaining 15 RVQ layers per frame (16 layers total, $V_q=2048$). Note for VRAM planning: `30.5B` covers Thinker alone, whereas the full `Instruct` bundle (Thinker + Talker + AuT + ViT + MTP + Code2Wav) totals **~35.3B parameters** (~70+ GiB BF16 weights before KV cache).
   - **Code2Wav Strictly Causal Conv Vocoder (~200M)**: Replaces Qwen2.5-Omni's multi-step sliding-window DiT (which had to buffer 48 tokens before frame 1, `E04-15`) with a zero-lookahead causal ConvNet (`hidden_size=1024`) upsampling directly to $24\ \mathrm{kHz}$:
     $$U_{\mathrm{total}} = (8 \times 5 \times 4 \times 3) \times (2 \times 2) = 480 \times 4 = 1{,}920 \implies 12.5\ \mathrm{Hz} \times 1{,}920 = 24{,}000\ \mathrm{Hz} \tag{4-27}$$
     As soon as MTP emits the first 16-codebook frame, Code2Wav renders the opening $80\ \mathrm{ms}$ of audio with zero future lookahead.

| Dimension | Qwen2.5-Omni (`2503.20215`) | Qwen3-Omni (`2509.17765`) | Qwen3.5-Omni (`2604.15804`) | Qwen3.8-Omni-Flash (`2609.25611`) |
|---|---|---|---|---|
| **Weight Availability** | 7B Apache-2.0 / 3B NC | Open (Apache-2.0) | Closed API (public tech report) | Closed API (open harness) |
| **Parameter Scale** | 7B dense (~11B w/ Talker) | Thinker **30.5B-A3.3B** / Talker 3B-A0.3B (**~35.3B** full bundle) | **Hundreds-of-B MoE** (exact undisclosed) | Inherits Qwen3.8-Flash-Next **~125B / 6B active** layout (omni total unitemized) |
| **Audio Front-End** | Whisper-large-v3 (25 Hz) | AuT ~0.6B (20M hrs, 12.5 Hz) | AuT + multi-cb (>10 hr audio) | Native multi-channel + spatial AV |
| **Backbone Attention** | Full Softmax GQA + TMRoPE | Full Softmax GQA MoE + TMRoPE | **3:1 Hybrid** (DeltaNet + GQA) | Sparse MoE (native **1M** context) |
| **Vocoder & Alignment** | Sliding DiT (LB=2/LA=1) + BigVGAN | 5L MTP + **Code2Wav causal Conv (234 ms)** | Hybrid MoE Talker + **ARIA** alignment | Low-latency streaming + agentic tools |
| **RL Alignment** | SFT / RLHF (details undisclosed) | **GSPO sequence-level RL** (→ Ch. 11) | GSPO-family RL (undisclosed, → Ch. 11) | Multimodal agentic RL (→ Ch. 11) |

<a name="sec-4-4-3"></a>

### 4.4.3 [★★ Advanced] Qwen3.5-Omni and Qwen3.8-Omni-Flash: 3:1 Gated DeltaNet Hybrid Attention and ARIA

> **Clarification & Reading Note**: Qwen3.5-Omni (`arXiv:2604.15804`) is a **hundreds-of-billions-parameter** closed commercial API family (Plus/Flash/Light tiers; exact total/active counts undisclosed) and must not be confused with open-weight `30B-A3B` Qwen3-Omni. Although weights for Qwen3.5-Omni and Qwen3.8-Omni-Flash are closed, their technical reports detail two key mechanisms for 256k–1M multimodal contexts (>10 hours of audio): **3:1 Gated DeltaNet hybrid attention** and **ARIA adaptive interleaving**.

#### 1. Gated DeltaNet Linear State Recurrence (Five-Step Dissection)

In §4.3.3, a 48-layer full Softmax GQA model at 256k context consumed **$24.00\ \mathrm{GiB}$** of KV cache for a single session (`E04-16`), overflowing a 24 GiB GPU before loading weights. Qwen3.5-Omni adopts a **3:1 hybrid attention ratio** in both Thinker and Talker: every four layers pair **3 Gated DeltaNet linear-attention layers** (`arXiv:2412.06464`) with **1 full Softmax GQA layer**.

- **Physical intuition**: Plain additive linear attention accumulates $\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ onto a fixed matrix like a whiteboard that is never wiped—after 100,000 tokens, overlapping entries blur into interference noise. Gated DeltaNet adds two data-driven valves—a **global decay gate $\alpha_t \in (0,1)$** and a **targeted erase/write step $\beta_t \in (0,1)$**—erasing residual value along key $\mathbf{k}_t$ before writing the new value.
- **Minimal hand-worked example (`E04-16`)**: Take unit-norm key $\mathbf{k} = [0.6, 0.8, 0, 0]^\top$ ($\|\mathbf{k}\|_2=1$). Step 1 writes $\mathbf{v}_{\mathrm{old}} = [2, -1, 3, 0.5]^\top$; Step 2 overwrites the **same key** with $\mathbf{v}_{\mathrm{new}} = [-0.5, 4, 1, -2]^\top$ and queries with $\mathbf{q} = \mathbf{k}$:
  - Plain additive linear attention returns $\mathbf{o}_{\mathrm{add}} = (\mathbf{v}_{\mathrm{old}}\mathbf{k}^\top + \mathbf{v}_{\mathrm{new}}\mathbf{k}^\top)\mathbf{k} = \mathbf{v}_{\mathrm{old}} + \mathbf{v}_{\mathrm{new}} = [1.5, 3, 4, -1.5]^\top$, suffering interference error $\|\mathbf{o}_{\mathrm{add}} - \mathbf{v}_{\mathrm{new}}\|_2 = \|\mathbf{v}_{\mathrm{old}}\|_2 \approx \mathbf{3.7749}$.
  - Gated DeltaNet at $\alpha_t = 1, \beta_t = 1$ erases $\mathbf{v}_{\mathrm{old}}$ cleanly and reads back $\mathbf{o}_{\mathrm{delta}} = \mathbf{v}_{\mathrm{new}}$ with zero overwrite error (measured $1.1\times 10^{-16}$).
- **Zero-skip derivation and orthogonal check**: With per-head associative state $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$, the state update and readout are:
  $$\mathbf{S}_t = \mathbf{S}_{t-1}\!\Big(\alpha_t\big(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\big)\Big) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top, \qquad \mathbf{o}_t = \mathbf{S}_t \mathbf{q}_t \tag{4-28}$$
  Expanding the product directly reveals **global decay $-$ targeted erase $+$ new write** and confirms exact unit-key overwrite:
  $$\begin{aligned}
  \mathbf{S}_t
  &= \underbrace{\alpha_t \mathbf{S}_{t-1}}_{\mathrm{global\ decay}} - \underbrace{\alpha_t \beta_t (\mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top}_{\mathrm{erase\ old\ value\ along\ }\mathbf{k}_t} + \underbrace{\beta_t \mathbf{v}_t \mathbf{k}_t^\top}_{\mathrm{write\ new\ value}}, \\
  \mathbf{S}_t \mathbf{k}_t
  &= \alpha_t (\mathbf{S}_{t-1}\mathbf{k}_t)\!\left(1 - \beta_t \|\mathbf{k}_t\|_2^2\right) + \beta_t \|\mathbf{k}_t\|_2^2\,\mathbf{v}_t
  \;\xrightarrow{\|\mathbf{k}_t\|_2=1,\; \alpha_t=\beta_t=1}\; \mathbf{v}_t
  \end{aligned} \tag{4-29}$$
  **Degenerate check**: For any orthogonal key $\mathbf{k}_{\perp}$ ($\mathbf{k}_t^\top \mathbf{k}_{\perp} = 0$), $(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)\mathbf{k}_{\perp} = \mathbf{k}_{\perp}$, so overwriting $\mathbf{k}_t$ never disturbs orthogonal memories. Training parallelizes across chunks via WY Householder decomposition, while inference runs in constant $O(d_k d_v)$ per step.
- **3:1 hybrid memory budget**: Converting 36 of 48 layers to Gated DeltaNet stores only fixed FP32 states $H_{\mathrm{lin}} d_v d_k \cdot 4\ \mathrm{B}$, leaving only 12 layers with sequence-growing KV caches:
  $$M_{\mathrm{KV}}^{\mathrm{hyb}}(S) = \frac{1}{4} \cdot 2 L B H_{\mathrm{kv}} S d_h b + \frac{3}{4} \cdot L B H_{\mathrm{lin}} d_v d_k b_{\mathrm{state}} \tag{4-30}$$
  At 256k context (`E04-16`), full GQA requires **$24.0000\ \mathrm{GiB}$**, whereas 3:1 hybrid attention—including all 36 constant FP32 states (~36 MiB)—needs only **$6.0352\ \mathrm{GiB}$**, a **$74.85\%$** memory cut.

#### 2. ARIA: Adaptive Rate Interleave Alignment

Text token density varies dramatically across languages and content: digits, code, and fragmented BPE scripts produce dense text tokens, while slow expressive speech produces dense audio frames. Under a rigid `1:2` interleave like GLM-4-Voice, Talker outruns text on digit strings (causing premature hallucination) and piles up long unaligned audio tails during slow delivery. **ARIA** (Qwen3.5-Omni, `arXiv:2604.15804`) schedules each step using one monotonic prefix-rate inequality:

$$\frac{N_{\mathrm{sp}}(\mathrm{prefix}) + 1}{N_{\mathrm{txt}}(\mathrm{prefix})} \le \frac{N_{\mathrm{sp}}^{\mathrm{total}}}{N_{\mathrm{txt}}^{\mathrm{total}}} = R_{\mathrm{global}} \tag{4-31}$$

Whenever emitting another speech frame keeps the prefix ratio within global rate $R_{\mathrm{global}}$, Talker advances audio; otherwise text advances first. `E04-17` tests both extremes: on a digit-dense stream (40 text / 50 speech, $R_{\mathrm{global}}=1.25$), fixed `1:2` suffers **$+0.75$** audio overshoot versus **$0.0$** for ARIA; on a slow expressive stream (20 text / 85 speech, $R_{\mathrm{global}}=4.25$), fixed `1:2` leaves a **47-frame** un-interleaved tail versus only **5 frames** under ARIA.

Following Qwen3.5-Omni, **Qwen3.8-Omni-Flash** (`arXiv:2609.25611`, September 2026) inherits the `Qwen3.8-Flash-Next` **~125B total / ~6B active** sparse MoE layout (the report does not separately itemize omni-extended total parameters) with native **1M-token multimodal context**. It embeds spatial audio-visual localization and long-horizon video-editing planning directly inside the trunk alongside open orchestration frameworks `Qwen-Live-Harness` and `Qwen-MM-Plugins`.

<a name="sec-4-4-4"></a>

### 4.4.4 [★★ Advanced] MiMo-Audio: 20-RVQ Tokenization, 4x Patch Encoding, and Emergent Audio ICL

Xiaomi's **MiMo-Audio** (`arXiv:2512.23808`, December 2025, Apache-2.0) takes a strikingly different path from Thinker-Talker, demonstrating that **rate equalization + 100M+ hour pre-training scale** alone unlocks **Emergent In-Context Learning (ICL)** in audio language models.

#### 1. Clearing Up the 20-RVQ vs. 8-RVQ Confusion

Checking the paper and official checkpoints separates two frequently conflated numbers:

- **`MiMo-Audio-Tokenizer` (1.2B pure Transformer)**: Convolution-free 32-layer encoder and 32-layer decoder ($d_{\mathrm{model}}=1280$, 20 heads) outputting **$25\ \mathrm{Hz}$** ($40\ \mathrm{ms}$/frame) on $24\ \mathrm{kHz}$ audio. Internally it trains with **20-layer asymmetric RVQ**: layers 1–2 use size $1{,}024$ (semantics + coarse acoustics) and layers 3–20 use size $128$ (fine residuals), written $[1024, 1024, 128 \times 18]$.
- **`MiMo-Audio-7B` modeling interface**: The LM consumes only the **first 8 RVQ layers**, yielding a raw rate of $25\ \mathrm{Hz} \times 8 = 200\ \mathrm{tokens/s}$.

#### 2. Patch Encoder ($P=4$) and Rate-Equalization Math

At 200 tokens/s (~50$\times$ text speed), a 7B context window can barely fit a few "input audio $\to$ target audio" few-shot demonstrations. MiMo-Audio builds a three-stage **Patch Encoder (6 layers, $d_{\mathrm{local}}=1024$) — 7B Qwen2 Backbone — Patch Decoder (16 layers)** pipeline, grouping $P = 4$ consecutive $25\ \mathrm{Hz}$ frames ($4 \times 8 = 32$ codes) into one continuous patch vector at **$6.25\ \mathrm{Hz}$** ($160\ \mathrm{ms}$/patch):

$$\begin{aligned}
\mathbf{u}_m &= \mathbf{W}_{\mathrm{up}}\,\operatorname{Pool}\!\left(\mathrm{PatchEnc}_{6\mathrm{L}}\!\left(\{\mathbf{E}_q(c_{4m+p,\,q})\}_{p=0..3,\,q=1..8}\right)\right) \in \mathbb{R}^{d_{\mathrm{llm}}}, \\
P\!\left(\mathbf{C}_m \;\middle|\; \mathbf{h}_m\right) &= \prod_{p=0}^{3}\prod_{q=1}^{8} P_{\mathrm{PatchDec}}\!\left(c_{4m+p,\,q} \;\middle|\; \mathbf{h}_m,\, \mathbf{C}_{m,\mathrm{causal}}\right)
\end{aligned} \tag{4-32}$$

As `E04-05` verifies, $P=4$ grouping cuts quadratic trunk attention by $P^2 = \mathbf{16\times}$ relative to frame-level $25\ \mathrm{Hz}$ and $(PQ)^2 = \mathbf{1{,}024\times}$ relative to full flattening ($200\ \mathrm{Hz}$).

Equally vital, **$6.25\ \mathrm{Hz}$ sits on the same order of magnitude as text BPE (~3–6 tokens/s)**. Pre-trained on over **100 million hours** of diverse audio and interleaved multimodal data, the 7B backbone spontaneously develops audio analogy circuits—performing zero-fine-tuning voice conversion, speech editing, and style transfer purely from few-shot prompts.

<a name="sec-4-4-5"></a>

### 4.4.5 Broader Open Omni Ecosystem and Why Llama 4 Open Weights Omit Native Audio

Beyond Qwen-Omni and MiMo-Audio, open ecosystems expanded rapidly across on-device compact models, unified generation, and giant sparse MoEs:

| Model Family | Paper / License | Total / Active Params | Audio & Multimodal Architecture Highlights | Output Modalities |
|---|---|---|---|---|
| **Gemma 4** (Google) | `2607.02770` · **Apache-2.0** | `E2B` / `E4B` / `12B Unified` (**audio-capable subset ONLY**); `26B-A4B` / `31B` (**NO audio**) | Edge MatFormer + PLE; `E2B`/`E4B` pack a **~305M** continuous audio encoder and **12B Unified** is encoder-free; **`26B-A4B` and `31B` do NOT support audio input** (vision+text only) | Text (with adjustable thinking mode) |
| **Fun-Audio-Chat** (Alibaba Tongyi) | `2512.20156` · **Apache-2.0** | `8B` / `30B-A3B` / `Duplex` | Dual-Resolution Speech Representation + Core-Cocktail training unifying S2S chat & audio QA (8B VoiceBench `83.21%`) | Text + streaming speech |
| **MiDashengLM** (Xiaomi) | `2508.03983` · **Apache-2.0** | `7B` (public reproducible data) | Dasheng general-audio encoder + `ACAVCaps` unifying speech, SFX, and music (MMAU `74.90%`) | Text (understanding & reasoning) |
| **Liquid AI LFM2 / 2.5 / 3-Audio** | `2511.23404` · **LFM Open v1.0 (free commercial `≤ $10M` revenue, `L15`)** | `1.5B` (LFM2/2.5) / `2B` (LFM3) | Edge hybrid gated-short-conv + GQA interleaved S2S; LFM2 pairs FastConformer+Mimi, LFM3 adds causal encoder + 74M `LiquidCodec` | Text + interleaved speech |
| **Ming-Omni & Ming-Flash-Omni / 2.0** (Ant Group) | `2506.09344` & `2510.24821` · MIT / CC BY 4.0 | **100B–104B / ~6.1B active** | Ling-Flash sparse MoE + **Dual-Balanced cross-modal routing**; unifies speech, SFX, music, and image generation/editing | Text + speech/audio/music + image |
| **LongCat-Flash-Omni** (Meituan) | `2511.00279` · **MIT** | **560B / 27B active** | **Shortcut-connected MoE (ScMoE) + zero-compute experts** for low-latency real-time streaming voice reconstruction | Text + streaming speech |
| **Baichuan-Omni-1.5** (Baichuan) | `2501.15368` · **Apache-2.0 + Community License (`<1M DAU` cap, NOT unconditional Apache-2.0)** | `11B`-class omni | $12.5\ \mathrm{Hz}$ 8-layer RVQ unified speech-vision-text backbone; verify DAU ceiling before commercial rollout | Text + speech |
| **Phi-4-Multimodal** (Microsoft) | `2503.01743` · **MIT** | **~5.6B** (128K context) | Frozen Phi-4-Mini trunk + **Mixture-of-LoRAs** + 24-layer Conformer encoder ($12.5\ \mathrm{Hz}$) | Text |
| **Llama 4 Scout / Maverick** (Meta, control) | [Meta Official Blog](https://ai.meta.com/blog/llama-4-multimodal-intelligence/) (2025-04) · Llama 4 Community | 109B-A17B / 400B-A17B | Early-fusion vision-text MoE; **official open weights have NO native public audio S2S I/O** | Text + code (no native audio) |

![Figure 23: Total parameters, active parameters, and edge/cloud deployment bands across 2025–2026 omni-modal MoE flagships](../figures_en/fig23_ch04_moe_active_params.png)

**Figure 23** highlights a clear structural convergence: total parameters span two orders of magnitude (1.5B–5B up to 560B), yet per-step active parameters cluster tightly in the **2B–27B** streaming-decodable band. Meanwhile, **Meta Llama 4**—alongside vision-text models **Chameleon** (`2405.09818`) and **Emu3** (`2409.18869`)—omitted native audio from open weights because porting static 2D vision architectures to live audio hits three hard walls:

1. **Strict 1D causal clock**: Images are static grids observed bidirectionally offline; live speech ticks causally every $40\sim 80\ \mathrm{ms}$.
2. **Semantic-acoustic duality**: Text tokens are purely discrete symbols; speech intertwines discrete words with continuous pitch, timbre, and room reverberation.
3. **Full-duplex turn-taking dynamics**: Vision-text chat alternates cleanly in turns; voice dialogue requires speaking while listening, tolerating backchannels, and yielding instantly on barge-in (Chapter 9).

<a name="sec-4-4-6"></a>

### 4.4.6 Failure Boundary

> **Section Failure Boundary**: Although Sparse MoE cuts per-step compute to $5\%\sim 11\%$, single-stream local inference still holds **all total weights** in VRAM—the full `Qwen3-Omni-30B-A3B` Instruct bundle (~35.3B) takes ~70+ GiB in BF16 (tight on one 80 GiB GPU without FP8 or disaggregation) and `560B-A27B` requires multi-GPU clusters—while router jitter creates high variance for token-level RL (requiring Chapter 11's sequence-level GSPO). Likewise, MiMo-Audio's $P=4$ patch encoding imposes an intrinsic $160\ \mathrm{ms}$ buffering delay, ruling out sub-100 ms sub-patch full-duplex reactions.

---

<a name="sec-4-5"></a>

## 4.5 Closed Commercial Omni Frontiers (2026-12 Snapshot) and Architectural Selection Boundaries

> **Snapshot Isolation Notice (2026-12 Snapshot)**: This section summarizes closed commercial omni-modal and real-time voice systems as of **December 7, 2026**. Because commercial API names, throughput, and pricing shift quarterly, this section focuses strictly on durable **architectural divergences and convergences**; detailed leaderboards and per-minute cost analyses reside in Chapters 13 and 10 alongside dated repository snapshots.

<a name="sec-4-5-1"></a>

### 4.5.1 Commercial Evolution and Three Converging System Paradigms (2026-12 Snapshot)

Native commercial voice intelligence opened in 2024 with OpenAI's **GPT-4o** (System Card `arXiv:2410.21276`, defining native omni safety and voice-cloning risk benchmarks) and Google's **Gemini 1.5** (`arXiv:2403.05530`, unlocking up to 19 hours of native audio inside a 1M–2M MoE window).

**Gemini 2.5** (`arXiv:2507.06261`) then added LLM-native speech token generation with prompt-controlled prosody. By December 2026, flagship commercial platforms had converged into three engineering archetypes:

| Commercial Platform / Flagship | Release Date (Snapshot) | Input / Output Modalities | Context & Latency Protocol | Core Architectural Characteristics |
|---|---|---|---|---|
| **OpenAI `gpt-realtime-2.1` & `gpt-live-1.1`** (after GPT-4o `2410.21276`) | 2026-07-06 (2.1); **2026-11-19** (live-1.1) | `2.1`: audio/text/image → audio/text/tools; `live-1.1`: full-duplex audio ↔ audio (+transcript) | `2.1`: 128K; `live-1.1`: **exact ms latency undisclosed in official docs**, WebRTC standby wake | **Decoupled two-tier full-duplex archetype**: real-time duplex media front-end (with lightweight `Quip` tier & 5–60 s WebRTC Standby cost saving) + async deep-reasoning/tool backend |
| **Google `Gemini 3.8 Live` & `Gemini 4 Live`** (after 1.5 `2403.05530` / 2.5 `2507.06261`) | 2026-09-15 (3.8 Live); **2026-12-02** (4 Live) | Text, image, audio, live video → text, native audio, tools | 131K in / 65K out; Gemini 4 Live officially reports **0.39 s TTFA** | **Unified "think-while-speaking" live endpoint**: adjustable `thinking_level` async reasoning (3.8 Live adds Extended Thinking) + **Proactive Video** triggers |
| **Alibaba `Qwen3.5-Omni` & `Qwen3.8-Omni-Flash`** | 2026-03 (3.5); 2026-09-22 (3.8-Flash) | Text, image, video, multi-channel/spatial audio → streaming text, speech, tools | 3.5: 256K (>10 hr audio); 3.8-Flash: **1M tokens** | **Ultra-long-context sparse MoE agent archetype**: 3:1 hybrid attention & MoE co-training, paired with open `Qwen-Live-Harness` & `Qwen-MM-Plugins` |
| **Amazon `Nova 2.5 Sonic`** (succeeding Nova 2 Sonic) | 2025-12 (2.0); **2026-10-05** (2.5) | Speech, text → 7-language expressive speech, text, async tools | Expands to **256K context** (AWS Bedrock, unchanged `$3/$12` audio pricing) | Unified speech-encoder + LLM + speech-renderer bidirectional streaming S2S with non-blocking async tool calling and alphanumeric/address hallucination control |
| **xAI `Grok Voice`** (`Grok Voice 3.0` / `think-fast`) | 2025–2026 iterative | 20+ languages bidirectional speech ↔ speech + tools | Real-time WebSocket S2S (`$0.08/min` direct API audio input) | Native bidirectional WebSocket voice agent featuring interruption handling and fast thinking voice mode (`grok-voice-think-fast-1.0`) |
| **Mistral `Voxtral 3` Commercial Stack** | **2026-10-20** | 50+ lang streaming speech/text → 35+ lang controllable speech + tools | Enterprise WebRTC/SIP real-time SDK | Hybrid stack uniting Transcribe 3 (diarization + context biasing), Mini TTS 3, and Voice Agent SDK (semantic VAD/EOT) |
| **ByteDance `SeedRealtime`** | **2026-08-05** (commercial launch, no public arXiv) | Continuous audio + live video + text → streaming speech + text | Low-latency real-time streaming (exact ms undisclosed) | Native **audio-visual full-duplex** (evolved from *Seeduplex*): simultaneous seeing/listening/speaking, visual homophone disambiguation, proactive unprompted speech |
| **Apple `AFM` Closed Boundary** (`2507.13575`) | 2025-07 report; 2026 updates | Compact on-device + Private Cloud Compute server | On-device KV-sharing quantization + server PT-MoE (**no public downloadable audio weights**) | Closed device-cloud ecosystem; Apple's open speech research publishes **SpeLangy** (`arXiv:2510.20860`, 3.8B data-centric interleaved pretraining) and **SALAD** (`arXiv:2510.13632`, cross-modal distillation preventing text forgetting) |
| **Hume AI `EVI 2/3` & `Octave` (Historical Note)** | 2024-09 to 2025-07; **permanently shut down 2026-11-13** | Speech, prosody, text → empathic speech, text | Historical reference (public EVI & TTS APIs retired) | Early pioneer in end-to-end emotional-prosody S2S and zero-shot empathic voices; **historical reference only—exclude from active selection** |

Two enduring architectural laws emerge beyond any single vendor lifecycle:

1. **Asynchronous decoupling between "fast mouth" and "deep brain" is mandatory**: A single backbone locked to an $80\ \mathrm{ms}$ frame clock struggles on complex math or multi-step tool chains (Chapter 1's VERA low-latency plateau). Whether implemented inside one endpoint via background `thinking_level` (`gemini-4-live`) or split into separate billing/scheduling tiers (`gpt-live-1.1`), **dual-speed compute** breaks the zero-sum trade-off between low latency and high intelligence.
2. **Interaction shifts from passive turn-taking to proactive audio-visual triggering**: `gemini-4-live`'s Proactive Video, `SeedRealtime`'s unprompted speaking, and open-source MiniCPM-o 4.5's 1 Hz proactive gating show that omni assistants continuously monitor vision and ambient sound to decide *when* to speak—not merely waiting for user end-of-turn (five-state duplex machines in Chapter 9).

![Figure 24: Architectural landscape and capability boundaries of open-source and closed commercial omni-modal LMs (2024–2026)](../figures_en/fig24_ch04_omni_model_landscape.png)

In **Figure 24**, locate each architecture along horizontal streaming/full-duplex agility and vertical multimodal context/reasoning depth. Sparse MoE plus async-thinking models occupy the upper right, edge models and understanding-only adapters span the lower-left to mid-left, and retired services (Hume EVI) appear in light dashed gray as a concrete reminder of commercial vendor lock-in risk.

<a name="sec-4-5-2"></a>

### 4.5.2 Engineering Selection Boundaries and Multi-Constraint Feasibility Filtering

Before comparing leaderboard scores, engineers should filter candidates with an explicit **hard-constraint feasibility predicate** (`E04-18`):

$$\mathcal{F}(\mathrm{req}) = \Big\{ m \in \mathcal{M} \;\Big|\; V(m) \le V_{\max} \;\wedge\; L_{\mathrm{TTFA}}(m) \le L_{\max} \;\wedge\; H_{\mathrm{aud}}(m) \ge H_{\min} \;\wedge\; \mathrm{Lic}(m) \models \mathcal{C}_{\mathrm{biz}} \Big\} \tag{4-33}$$

Its four gates enforce **memory ceiling $V_{\max}$**, **first-audio latency budget $L_{\max}$**, **minimum continuous audio horizon $H_{\min}$**, and **four-layer license compliance $\mathcal{C}_{\mathrm{biz}}$** across code, weights, data, and dependencies (see [`SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json)). Four representative profiles illustrate how these gates narrow real choices:

| Deployment Profile | Hard Constraints | Recommended Route & Models | Common Selection Pitfall |
|---|---|---|---|
| **On-device offline omni assistant** | Memory $<12\ \mathrm{GiB}$, commercial open weights, speech output | Compact single-trunk TDM + light speech head (e.g., **MiniCPM-o 4.5**, Apache-2.0, 9B) | Avoid Qwen2.5-Omni-3B for commercial apps (only 7B is Apache-2.0; 3B is non-commercial research) |
| **Private low-latency contact center** | Single 80 GiB GPU (H100/H200), TTFA $<250\ \mathrm{ms}$, commercial open | All-MoE Thinker-Talker + causal Conv (e.g., **Qwen3-Omni-30B-A3B**, Apache-2.0, 234 ms) | Full Instruct bundle is ~`35.3B` (~70+ GiB BF16 weights); single 80 GiB GPU requires FP8 quantization or two-GPU disaggregation |
| **Multi-hour meeting / video QA (>2 hr)** | Continuous audio $\ge 10\ \mathrm{h}$, 256K–1M context | Hybrid linear-attention MoE cloud API (**Qwen3.5-Omni / 3.8-Omni-Flash**) or dynamic pruning (Ch. 12) | A public technical report does not imply open weights—Qwen3.5/3.8-Omni are closed APIs |
| **On-device audio understanding → text/tools** | Memory $<8\ \mathrm{GiB}$, text/tool output only | Compact continuous encoder + MatFormer / LoRA (**Gemma 4 E2B/E4B/12B Unified** Apache-2.0; **Phi-4-Multimodal** MIT) | Gemma 4 **`26B-A4B` and `31B` do NOT support audio**; Audio Flamingo 3 is non-commercial; Llama 4 open weights lack native audio |

<a name="sec-4-5-3"></a>

### 4.5.3 Failure Boundary

> **Section Failure Boundary**: Closed commercial omni APIs eliminate multi-GPU serving complexity, yet carry non-transferable supply-chain risk whenever workloads demand strict on-premise data residency, custom acoustic front-ends (such as direct microphone-array beamforming in Chapter 14), or insulation from single-vendor pricing changes and service shutdowns (illustrated by Hume AI's permanent November 2026 API retirement).

---

<a name="sec-4-6"></a>

## 4.6 Failure Boundaries and 18 Exercises (E04-01 to E04-18)

<a name="sec-4-6-1"></a>

### 4.6.1 Chapter Master Ledger of Falsifiable Failure Boundaries

Review these five falsifiable engineering boundaries before running the exercises:

| Mechanism | Valid Regime | One-Sentence Falsifiable Failure Boundary | Engineering Remedy / Alternative |
|---|---|---|---|
| **Linear delay pattern $\Delta_q=q-1$** | Offline or moderate-latency multi-cb ($Q \le 4$) | At $Q \ge 16$ and $f_r=12.5\ \mathrm{Hz}$, frame-1 latency hits $\ge 1.28\ \mathrm{s}$, exceeding the 300 ms live-dialogue budget | Switch to a depth subnetwork (RQ-Transformer / 5-layer MTP) |
| **Unified-vocab single-stream interleave** | Heavy text replay + strong normalization | When audio rate vastly exceeds text without QK-Norm/z-loss, partition competition causes text loss drift and speech tax | Split parallel output heads (Kimi-Audio) or decouple Thinker-Talker |
| **Thinker-Talker + 40 ms TMRoPE** | Half-duplex or state-synced live AV | Without writing Talker barge-in cutoffs back to Thinker, acoustic-feedback blindness occurs; 40 ms ticks miss sub-frame transients | Add interruption state write-back (Ch. 9–10) or finer clock ticks |
| **Sparse Top-$k$ MoE + 3:1 DeltaNet** | High-concurrency serving or 256k+ context | Single-stream local serving still holds all total weights in VRAM; linear state recall degrades on overloaded key collisions vs. Softmax | Keep 1/4 full-attention refresh layers + heterogeneous quantization (Ch. 12) |
| **Fixed-ratio interleaving (e.g., 1:2)** | Uniform text/speech density read speech | Digit/code bursts trigger speech overshoot; slow expressive speech leaves long un-interleaved audio tails | Adopt ARIA monotonic prefix-rate adaptive interleaving |

<a name="sec-4-6-2"></a>

### 4.6.2 Eighteen Zero-GPU Exercises (E04-01 to E04-18)

All 18 deterministic pure-NumPy exercises are invoked from [`chapter04_experiments.py`](../codes/chapters/ch04/chapter04_experiments.py) using kernels [`delay_pattern.py`](../codes/chapters/ch04/core/delay_pattern.py), [`rope_tmrope.py`](../codes/chapters/ch04/core/rope_tmrope.py), and [`attention_kv_cache.py`](../codes/chapters/ch04/core/attention_kv_cache.py). Run from the repository root to verify all 18 outputs in under $0.05\ \mathrm{s}$:

```bash
.venv/bin/python -m codes.chapters.ch04.chapter04_experiments
```

The table below organizes all $18$ exercises into two tiers aligned with the chapter sections:

| Tier | Exercise IDs | Core Topics | Sections |
|---|---|---|---|
| **Core & Foundational Exercises** | [E04-01](#e04-01)–[E04-12](#e04-12) | Multi-stream factorization, delay/patch coding, interleaving, softmax competition, bridges, TMRoPE & dual-system KV | §§4.1–4.3 |
| **★ Advanced & Frontier Exercises** | [E04-13](#e04-13)–[E04-18](#e04-18) | Sparse MoE routing & scaling, causal Code2Wav, Gated DeltaNet hybrid cache, ARIA & selection audit | §§4.4–4.5 |

<a id="e04-01"></a>

#### E04-01: Step Counts, Attention Overhead, and First-Frame Lag Across Four Factorizations

**Problem**: Consider an $8\ \mathrm{s}$ discrete audio stream at $f_r = 12.5\ \mathrm{Hz}$ ($T_a = 100$ frames) with $Q = 8$ codebooks. Using Eq. (4-3), Eq. (4-5), and Eq. (4-10), compare Flatten, Parallel, MusicGen Linear Delay ($\Delta_q = q - 1$), and RQ-Transformer ($\Delta_{\mathrm{ac}} = 1$) on: (1) global autoregressive steps $S$; (2) causal attention pairs and linear-delay ratio relative to Flatten; (3) theoretical frame-1 completion latency.

**Reference Answer**: Each frame spans $1/f_r = 80.0\ \mathrm{ms}$. Evaluating each metric in turn gives:

- **Global step count**: Flatten needs $S_{\mathrm{flat}} = Q T_a = 800$ steps. Parallel and RQ-Transformer run $S = T_a = 100$ global steps, while linear delay requires $S_{\mathrm{delay}} = T_a + Q - 1 = 107$ steps.
- **Causal attention pairs**: Flatten evaluates $800 \times 801 / 2 = 320{,}400$ pairs versus $107 \times 108 / 2 = 5{,}778$ for linear delay—a ratio of $0.018034$ ($1.80\%$, or $55.45\times$ cheaper).
- **Frame-1 completion lag**: Flatten and Parallel complete frame 1 in $80.0\ \mathrm{ms}$; linear delay waits until codebook $Q$ arrives ($8 \times 80.0 = 640.0\ \mathrm{ms}$); RQ-Transformer completes in $(1 + \Delta_{\mathrm{ac}})/f_r = 160.0\ \mathrm{ms}$.

Engineering takeaway: Linear delay cuts quadratic attention to $1.80\%$ of flattening, yet its $640.0\ \mathrm{ms}$ lag breaks the $300\ \mathrm{ms}$ live-dialogue budget. RQ-Transformer keeps latency at $160.0\ \mathrm{ms}$ via local depth decoding.

<a id="e04-02"></a>

#### E04-02: Generalized Delay Causality $\Delta_q$ and Moshi Acoustic Delay Comparison

**Problem**: Let $Q = 8$ at $f_r = 12.5\ \mathrm{Hz}$. (1) Using Eq. (4-6) ($\Delta_{q'} < \Delta_q$), count intra-frame causal pairs covered by temporal steps under MusicGen linear delay $\Delta_q = q - 1$ versus Moshi acoustic delay $\boldsymbol{\Delta} = (0, \Delta_{\mathrm{ac}}, \dots, \Delta_{\mathrm{ac}})$. (2) Compute frame-1 lag for MusicGen and Moshi at $\Delta_{\mathrm{ac}} = 1$ and $\Delta_{\mathrm{ac}} = 2$. (3) On a $T_a = 4, Q = 4$ toy linear-delay schedule, state the grid shape and frame indices emitted at zero-based step $s = 3$.

**Reference Answer**: Out of $\binom{8}{2} = 28$ ordered intra-frame codebook pairs:

- **Intra-frame coverage**: MusicGen strictly increases across $q$, covering all $28$ pairs temporally. Moshi satisfies $0 < \Delta_{\mathrm{ac}}$ only between semantic codebook $0$ and the $7$ acoustic codebooks, leaving the remaining $21$ acoustic pairs to the Depth Transformer.
- **Frame-1 completion lag**: Applying $(1 + \max_q \Delta_q)/f_r$ yields $640.0\ \mathrm{ms}$ for MusicGen, $160.0\ \mathrm{ms}$ for Moshi ($\Delta_{\mathrm{ac}} = 1$), and $240.0\ \mathrm{ms}$ for Moshi ($\Delta_{\mathrm{ac}} = 2$), adding $80.0\ \mathrm{ms}$ per extra acoustic delay frame.
- **Toy grid check**: Total steps equal $4 + 3 = 7$ (shape $7 \times 4$). At step $s = 3$, $t = s - \Delta_q$ emits frame indices $(3, 2, 1, 0)$, completing frame $0$.

Engineering takeaway: Moshi caps temporal delay at $\Delta_{\mathrm{ac}} \in \{1, 2\}$ for a fixed low-latency semantic lookahead, delegating fine acoustic coupling to the local depth decoder.

<a id="e04-03"></a>

#### E04-03: Irreducible Mutual-Information Lower Bound of Parallel Decoding

**Problem**: Consider a strongly coupled 2-codebook joint distribution $P(0, 0) = P(1, 1) = 0.45$ and $P(0, 1) = P(1, 0) = 0.05$. Compute: (1) joint entropy $H(c_1, c_2)$ and exact-factorization perplexity; (2) optimal parallel cross-entropy under $P(c_1)P(c_2)$ and its perplexity; (3) the irreducible KL divergence in bits (Eq. (4-4)) and the perplexity inflation ratio.

**Reference Answer**: Both marginals equal $(0.5, 0.5)$, so the factorized product assigns $0.25$ to every cell:

- **Exact coupled bound**: $H(c_1, c_2) = -2(0.45\ln 0.45 + 0.05\ln 0.05) = 1.018230\ \mathrm{nats}$, giving exact perplexity $\exp(1.018230) = 2.7683$.
- **Parallel independent bound**: Minimum cross-entropy equals $H(c_1) + H(c_2) = 2\ln 2 = 1.386294\ \mathrm{nats}$, giving perplexity $\exp(2\ln 2) = 4.0000$.
- **Mutual-information floor**: The irreducible KL equals $I(c_1; c_2) = 0.368064\ \mathrm{nats}$, or $0.368064 / \ln 2 = 0.531004\ \mathrm{bits}$, inflating perplexity by $4.0000 / 2.7683 = 1.4449\times$.

Engineering takeaway: Whenever residual codebooks share strong mutual information, no amount of backbone scaling allows a parallel head to beat the $I(c_1; c_2)$ error floor, explaining metallic phase artifacts.

<a id="e04-04"></a>

#### E04-04: RQ-Transformer Chain Rule and Depth-Specific Weight Inflation

**Problem**: (1) On a miniature Temporal + Depth backbone ($d_{\mathrm{temp}} = 8, d_{\mathrm{dep}} = 4, V_{\mathrm{txt}} = 6, V_{\mathrm{aud}} = 4, Q = 4$), verify that the Inner Monologue text log-probability plus four conditional codebook log-probabilities equals the exact joint frame log-probability (Eq. (4-9)). (2) For a 6-layer Depth Transformer ($d = 1024$, $\approx 12 d^2$ parameters per layer), compare shared weights against $K = 8$ depth-specialized weight sets.

**Reference Answer**: Evaluating Eq. (4-9) on target text token $2$ and audio codes $(1, 0, 3, 2)$ yields:

- **Exact chain-rule check**: Summing the text log-probability and the four sequential depth log-probabilities equals $-6.825390$ with factorization error $0.0$, confirming lossless two-stage modeling.
- **Parameter footprint**: One shared 6-layer stack holds $6 \times 12 \times 1024^2 = 75{,}497{,}472 \approx 75.50\ \mathrm{M}$ parameters. Specializing weights across $8$ depth slots multiplies this $8\times$ to $603.98\ \mathrm{M}$ parameters.

Engineering takeaway: Depth-specific weights eliminate inter-codebook interference at identical per-step FLOPs, yet increase autoregressive weight-streaming memory bandwidth by $8\times$.

<a id="e04-05"></a>

#### E04-05: MiMo-Audio $P = 4$ Patch Compression and Quadratic Attention Speedup

**Problem**: An $8.0\ \mathrm{s}$ audio stream tokenized at $25\ \mathrm{Hz} \times 8$ RVQ codebooks feeds a MiMo-Audio patch encoder with patch size $P = 4$ and projection width $d_{\mathrm{llm}} = 24$. Compute: (1) input token rate, LLM patch rate, and patch duration; (2) patch count, codes per patch, and output tensor shape; (3) quadratic attention reductions relative to frame-level and flattened decoding.

**Reference Answer**: Eight seconds at $25\ \mathrm{Hz}$ produce $T = 200$ frames:

- **Rate and duration**: Input rate is $25 \times 8 = 200\ \mathrm{tokens/s}$. Grouping $P = 4$ frames lowers the LLM rate to $6.25\ \mathrm{Hz}$ with a $4 / 25 = 160.0\ \mathrm{ms}$ patch span.
- **Output geometry**: The $200$ frames form $200 / 4 = 50$ patches, each packing $4 \times 8 = 32$ codes into an output tensor of shape $50 \times 24$.
- **Attention reduction**: Quadratic self-attention drops by $P^2 = 16.0\times$ versus frame-level decoding and $(P Q)^2 = 32^2 = 1{,}024.0\times$ versus full flattening.

Engineering takeaway: Patch grouping aligns audio sequence density with text token speed ($6.25\ \mathrm{Hz}$), expanding effective context at the cost of a one-patch ($160.0\ \mathrm{ms}$) startup buffer.

<a id="e04-06"></a>

#### E04-06: GLM-4-Voice `13:26` Interleaving and 175 bps Playback Buffer

**Problem**: GLM-4-Voice uses a single $12.5\ \mathrm{Hz}$ codebook ($V_a = 16{,}384$) with fixed `13:26` text-to-speech interleaving. Given $26$ text tokens and $52$ speech tokens, apply Eq. (4-12) and Eq. (4-13) to find: (1) bits per speech token and exact bitrate; (2) total interleaved sequence length; (3) the global step index of the 10th speech token and the audio playback buffer spanned by $10$ tokens.

**Reference Answer**: Evaluating bit budget and interleaving positions directly:

- **Bitrate**: Each token encodes $\log_2 16{,}384 = 14\ \mathrm{bits}$, yielding $R_{\mathrm{GLM}} = 12.5 \times 14 = 175.0\ \mathrm{bps}$.
- **Interleaved position**: Twenty-six text and $52$ speech tokens form two full `13:26` blocks of total length $78$. Because $13$ text tokens precede the first speech chunk, the 10th speech token arrives at global step $13 + 10 = 23$.
- **Audio buffer**: Ten speech tokens span $10 / 12.5 = 800.0\ \mathrm{ms}$ of audio, enough to absorb generation jitter without waiting for the entire 26-token chunk.

Engineering takeaway: Ultra-low-bitrate single-codebook interleaving preserves text-first planning while letting streaming playback begin after a modest 10-token speech buffer.

<a id="e04-07"></a>

#### E04-07: Step-Audio `2:3` Dual-Codebook Harmonic Alignment and Bitrate Audit

**Problem**: Step-Audio interleaves a semantic codebook ($V_{\mathrm{sem}} = 1{,}024$) and an acoustic codebook ($25\ \mathrm{Hz}, V_{\mathrm{ac}} = 4{,}096$) in a `2:3` ratio. Using Eq. (4-14): (1) verify exact block duration and mismatch at the harmonic rate $50/3\ \mathrm{Hz}$; (2) compute the combined token rate at the nominal rounded rate $16.7\ \mathrm{Hz}$; (3) compare total bitrates under both rates.

**Reference Answer**: Semantic and acoustic tokens carry $\log_2 1{,}024 = 10\ \mathrm{bits}$ and $\log_2 4{,}096 = 12\ \mathrm{bits}$ respectively:

- **Zero harmonic skew**: Block durations equal $2 / (50/3) = 120.0\ \mathrm{ms}$ and $3 / 25 = 120.0\ \mathrm{ms}$, giving an exact $0.0\ \mathrm{ms}$ mismatch.
- **Combined rate**: At the paper's nominal $16.7\ \mathrm{Hz}$, total sequence throughput is $16.7 + 25.0 = 41.7\ \mathrm{tokens/s}$.
- **Total bitrate**: Exact harmonic framing totals $(50/3)\times 10 + 25 \times 12 = 466.67\ \mathrm{bps}$; the rounded $16.7\ \mathrm{Hz}$ figure gives $467.0\ \mathrm{bps}$.

Engineering takeaway: Choosing rates whose least common period matches the `2:3` block ($120.0\ \mathrm{ms}$) eliminates cumulative drift between semantic and acoustic streams over long utterances.

<a id="e04-08"></a>

#### E04-08: Unified-Vocabulary Softmax Competition and Cross-Modal Gradient Leakage

**Problem**: Given text logits $[2.5, 1.0, 0.2, -0.5]$ (target index $0$) and audio logits $[1.2, 0.8, 0.5, 0.1, -0.2, -0.6]$, compare separate parallel heads against a unified softmax vocabulary at zero drift and under a $+2.0$ upward shift in audio logits. Verify Eq. (4-16) and separate-head invariance.

**Reference Answer**: The text partition function is $Z_T = e^{2.5} + e^{1.0} + e^{0.2} + e^{-0.5} \approx 16.7294$:

- **Separate head invariance**: Text NLL stays fixed at $\mathcal{L}_{\mathrm{sep}} = 0.317126\ \mathrm{nats}$, with $0.0$ drift error regardless of audio-logit scaling.
- **Unified head at zero drift**: Audio tokens siphon $P_{\mathrm{leak}}^{\mathrm{aud}} = 0.366236$ of probability mass, raising text NLL via Eq. (4-16) to $0.317126 - \ln(1 - 0.366236) = 0.773205\ \mathrm{nats}$.
- **Unified head at $+2.0$ audio drift**: Audio leakage jumps to $0.810245$ and text NLL surges to $1.979147\ \mathrm{nats}$ ($6.24\times$ the separate-head loss), injecting matching cross-modal gradient noise into audio weights.

Engineering takeaway: Shared partition functions expose text prediction to high-rate audio logit drift ("speech tax"), motivating QK-Norm, $z$-loss, or decoupled modality heads.

<a id="e04-09"></a>

#### E04-09: Thinker–Talker Continuous Hidden-State Bridge Versus Hard Text Cascade

**Problem**: Two utterances share an identical text embedding $\mathbf{e}_{\mathrm{txt}} = [1.0, 0.5, -0.5, 0.2]^\top$, while the Thinker encodes opposite affects $\mathbf{h}_1 = [0.8, 0.6, 0.4, 0.2]^\top$ (sincere) and $\mathbf{h}_2 = [-0.8, -0.6, 0.4, 0.2]^\top$ (sarcastic). Under the bridge $\mathbf{c}_i = \alpha \mathbf{h}_i + (1 - \alpha)\mathbf{e}_{\mathrm{txt}}$ (Eq. (4-18)), compute the raw Thinker $L_2$ separation and compare $\alpha = 0$ against $\alpha = 0.5$.

**Reference Answer**: The Thinker state difference is $\mathbf{h}_1 - \mathbf{h}_2 = [1.6, 1.2, 0.0, 0.0]^\top$:

- **Raw Thinker separation**: $\|\mathbf{h}_1 - \mathbf{h}_2\|_2 = \sqrt{1.6^2 + 1.2^2} = 2.0$.
- **Hard text cascade ($\alpha = 0$)**: Both utterances map to $\mathbf{e}_{\mathrm{txt}}$, collapsing separation to $0.0$ and erasing all paralinguistic cues at the discrete token boundary.
- **Continuous bridge ($\alpha = 0.5$)**: $\mathbf{c}_1 - \mathbf{c}_2 = 0.5(\mathbf{h}_1 - \mathbf{h}_2)$, preserving an $L_2$ separation of $1.0$.

Engineering takeaway: Passing continuous Thinker hidden states alongside lexical embeddings lets sarcasm, emphasis, and affect cross into acoustic synthesis without discrete-text information loss.

<a id="e04-10"></a>

#### E04-10: 3D TMRoPE `[16, 24, 24]` Orthogonality, 1D Reduction, and Shift Invariance

**Problem**: Apply 3D TMRoPE split rotation `[16, 24, 24]` (Eq. (4-20) to Eq. (4-22)) to $128$-dimensional vectors $\mathbf{q}$ and $\mathbf{k}$. Verify: (1) maximum absolute error between text coordinate $(37, 37, 37)$ and standard 1D RoPE at position $37$; (2) Euclidean norm preservation; (3) dot-product invariance when shifting $\mathbf{p}_q = (10, 2, 3)$ and $\mathbf{p}_k = (25, 5, 1)$ jointly by $(+15, +4, +7)$.

**Reference Answer**: Partitioning $64$ frequency pairs as $16 + 24 + 24$ spans all $128$ dimensions cleanly:

- **Exact 1D reduction**: Setting $p_t = p_h = p_w = 37$ rotates all $64$ pairs by $37\theta_j$, matching 1D RoPE with $0.0$ maximum error.
- **Orthogonality**: Every $2\times 2$ block is a Givens rotation, preserving vector norm with $0.0$ error.
- **3D relative shift invariance**: The inner product depends solely on $\mathbf{p}_k - \mathbf{p}_q = (15, 3, -2)$. Jointly shifting both coordinates yields a dot-product difference of $7.11 \times 10^{-15}$ (IEEE-754 rounding floor).

Engineering takeaway: Exact degeneration to 1D RoPE allows omni backbones to inherit pretrained text-LLM checkpoints without distorting long-context extrapolation geometry.

<a id="e04-11"></a>

#### E04-11: 40 ms Wall-Clock 2-Second Chronological AV Chunk Alignment

**Problem**: Schedule $4.0\ \mathrm{s}$ of $25\ \mathrm{Hz}$ audio and $2\ \mathrm{fps}$, $16\times 16$ patch video in chronological $2.0\ \mathrm{s}$ blocks (video before audio per block) using a $40.0\ \mathrm{ms}$ TMRoPE clock. Compute: (1) block count, audio tokens, and video tokens; (2) the TMRoPE tick and 1D index gap between co-occurring audio and video at $t_{\mathrm{c}} = 1.0\ \mathrm{s}$; (3) maximum 1D gap and maximum TMRoPE tick skew across the clip.

**Reference Answer**: Accounting for every token inside the two $2.0\ \mathrm{s}$ windows:

- **Token counts**: Four seconds form $2$ blocks containing $100$ audio tokens and $8 \times 256 = 2{,}048$ video tokens ($1{,}024$ video + $50$ audio per block).
- **Alignment at $t_{\mathrm{c}} = 1.0\ \mathrm{s}$**: Wall-clock tick is $p_t = \lfloor 1{,}000 / 40 \rfloor = 25$. Video frame $2$ starts at 1D index $512$, while its paired audio frame sits at $1{,}024 + 25 = 1{,}049$, creating a $537$-token 1D gap.
- **Clip-wide extrema**: The 1D index gap peaks at $1{,}024$ tokens at block boundaries, whereas TMRoPE temporal tick skew remains exactly $0$.

Engineering takeaway: Dense visual patches push simultaneous audio and video over a thousand 1D indices apart; anchoring $p_t$ to a $40\ \mathrm{ms}$ physical clock locks both modalities back together.

<a id="e04-12"></a>

#### E04-12: Dual-System Thinker + Talker + Streaming Encoder KV Cache Ledger

**Problem**: Under BF16 ($2\ \mathrm{B/elem}$, batch $1$), a Thinker ($48$ layers, $H_{\mathrm{kv}} = 4, d_h = 128$) consumes $12.5\ \mathrm{Hz}$ audio plus $3.5\ \mathrm{Hz}$ text, a Talker ($24$ layers, $H_{\mathrm{kv}} = 4, d_h = 128$) speaks at $50\%$ duty cycle, and an AuT encoder ($32$ layers, $H_{\mathrm{kv}} = 16, d_h = 80$) keeps an $8.0\ \mathrm{s}$ sliding window. Using Eq. (4-23), compute total KV memory at $1$, $10$, and $60\ \mathrm{min}$, plus subsystem shares at $60\ \mathrm{min}$.

**Reference Answer**: Per-token costs are $98{,}304\ \mathrm{B/tok}$ for Thinker ($16\ \mathrm{tok/s}$) and $49{,}152\ \mathrm{B/tok}$ for Talker ($8\ \mathrm{tok/s}$). The encoder caps at $100$ tokens ($8\ \mathrm{s} \times 12.5\ \mathrm{Hz}$), fixing its cache at $15.62\ \mathrm{MiB}$:

- **$1\ \mathrm{min}$**: $90.00 + 22.50 + 15.62 = 128.12\ \mathrm{MiB}$.
- **$10\ \mathrm{min}$**: $900.00 + 225.00 + 15.62 = 1{,}140.62\ \mathrm{MiB}$.
- **$60\ \mathrm{min}$**: $5{,}400.00 + 1{,}350.00 + 15.625 = 6{,}765.625\ \mathrm{MiB} = 6.6071\ \mathrm{GiB}$, split $79.82\%$ Thinker, $19.95\%$ Talker, and just $0.23\%$ encoder.

Engineering takeaway: Because the streaming encoder uses $O(1)$ sliding memory, Thinker KV growth dominates long sessions, making hybrid linear-attention upgrades in the Thinker the top VRAM lever.

<a id="e04-13"></a>

#### E04-13: ★ Sparse Top-$k$ MoE Router Forward Pass and Load-Balancing Bounds

**Problem**: On a toy sparse MoE layer with $E = 8$ experts, $k = 1$, and $N = 8$ tokens, apply Eq. (4-24) and Eq. (4-25) to evaluate: (1) Switch auxiliary load-balancing loss $\mathcal{L}_{\mathrm{aux}}$ under perfectly uniform routing ($f_e = P_e = 1/8$); (2) $\mathcal{L}_{\mathrm{aux}}$ under total collapse onto expert $0$ ($f_0 = P_0 = 1$); (3) maximum error of normalized Top-$k$ gate sums relative to $1.0$.

**Reference Answer**: Substituting directly into $\mathcal{L}_{\mathrm{aux}} = E \sum_{e=1}^{E} f_e P_e$:

- **Balanced lower bound**: Uniform dispatch yields $\mathcal{L}_{\mathrm{aux}} = 8 \times 8 \times (1/64) = 1.000000$, matching the exact Cauchy–Schwarz minimum of $1.0$.
- **Collapsed upper bound**: Routing all tokens and probability mass to expert $0$ gives $\mathcal{L}_{\mathrm{aux}} = 8 \times 1 \times 1 = 8.000000$, reaching the upper bound $E$.
- **Gate conservation**: Local Top-$k$ renormalization in Eq. (4-24) satisfies $\sum_{e \in \mathcal{S}_k} \tilde{g}_{i,e} = 1$ with $0.0$ maximum error.

Engineering takeaway: The auxiliary loss establishes uniform routing as the unique global minimum at $1.0$, keeping high-rate audio tokens from monopolizing experts during multimodal pretraining.

<a id="e04-14"></a>

#### E04-14: ★ Open Omni MoE Parameter Budgets and Sparse FFN Speedup

**Problem**: Using Qwen3-Omni Thinker dimensions ($48$ layers, $d = 2048$, $E = 128$, Top-$8$, SwiGLU $d_{\mathrm{ff}} = 768$, $H_q = 32, H_{\mathrm{kv}} = 4, d_h = 128$, untied vocab $151{,}936$), compute total parameters, active parameters, and theoretical FFN speedup (Eq. (4-26)). Compare active parameter ratios across five flagship omni MoE systems.

**Reference Answer**: Each SwiGLU expert holds $3 \times 2048 \times 768 = 4.719\ \mathrm{M}$ parameters ($603.98\ \mathrm{M}$ across $128$ experts per layer vs. $37.75\ \mathrm{M}$ active for Top-$8$). Adding per-layer attention/routing ($\approx 19.14\ \mathrm{M}$) and untied embeddings ($622.33\ \mathrm{M}$) gives:

- **Qwen3-Omni Thinker budget**: Total parameters equal $30.53\ \mathrm{B}$, active parameters equal $3.35\ \mathrm{B}$, and FFN compute speedup over an iso-parameter dense model is $E / k = 128 / 8 = 16.0\times$.
- **Flagship active ratios**: Qwen3-Omni Thinker $10.82\%$, Talker $10.00\%$, Ming-Flash-Omni-2.0 $6.10\%$, Qwen3.8-Omni-Flash $4.80\%$, and LongCat-Flash-Omni $4.82\%$.

Engineering takeaway: Modern omni backbones keep active ratios between $4.8\%$ and $10.8\%$, delivering small-model decode compute while retaining tens to hundreds of billions of modality-specialized weights.

<a id="e04-15"></a>

#### E04-15: ★ Causal Code2Wav Upsampling Versus Sliding-Window DiT Lookahead

**Problem**: (1) Verify the total upsampling factor, output sample rate, and minimum first-frame startup latency of Qwen3-Omni's causal Code2Wav decoder mapping $12.5\ \mathrm{Hz}$ tokens through `[8, 5, 4, 3]` and `[2, 2]` stages (Eq. (4-27)). (2) Contrast this with Qwen2.5-Omni's sliding-window DiT (block size $24$, lookback $2$ blocks, lookahead $1$ block, evaluated at $50\ \mathrm{Hz}$).

**Reference Answer**: Computing the algorithmic buffering floor of both vocoders:

- **Causal Code2Wav**: Total upsampling equals $(8 \times 5 \times 4 \times 3) \times (2 \times 2) = 1{,}920\times$, converting $12.5\ \mathrm{Hz}$ to exact $24{,}000.0\ \mathrm{Hz}$. Strict causality allows playback after $1$ frame ($80.0\ \mathrm{ms}$).
- **Sliding-window DiT**: Receptive field spans $2 + 1 + 1 = 4$ blocks. Emitting the first chunk requires buffering the current block plus $1$ lookahead block ($48$ tokens), forcing a $960.0\ \mathrm{ms}$ wait at $50\ \mathrm{Hz}$.

Engineering takeaway: Replacing lookahead diffusion vocoders with strictly causal convolutional upsamplers trims algorithmic startup buffering by an order of magnitude, unlocking sub-$250\ \mathrm{ms}$ duplex speech.

<a id="e04-16"></a>

#### E04-16: ★ Gated DeltaNet Overwrite Identity and 256k Hybrid VRAM Savings

**Problem**: (1) At $\alpha_t = 0.9, \beta_t = 0.7$, verify equivalence between compact Eq. (4-28) and the three-term decay–erase–write expansion Eq. (4-29). (2) Overwrite unit key $\mathbf{k} = [0.6, 0.8, 0, 0]^\top$ from $\mathbf{v}_{\mathrm{old}} = [2, -1, 3, 0.5]^\top$ to $\mathbf{v}_{\mathrm{new}} = [-0.5, 4, 1, -2]^\top$ ($\alpha_t = \beta_t = 1$), comparing additive linear attention against Gated DeltaNet. (3) Using Eq. (4-30), compute single-stream 256k ($262{,}144$) VRAM for 48-layer full GQA versus a 3:1 hybrid architecture.

**Reference Answer**: Checking both update algebra and long-context memory scaling:

- **Update identity**: Compact and decomposed forms agree to $2.22 \times 10^{-16}$ (double-precision machine epsilon).
- **Overwrite accuracy**: Additive linear attention sums old and new values, suffering crosstalk $\|\mathbf{v}_{\mathrm{old}}\|_2 = \sqrt{14.25} = 3.774917$. Gated DeltaNet erases $\mathbf{v}_{\mathrm{old}}\mathbf{k}^\top$ before writing, leaving $1.11 \times 10^{-16}$ error.
- **256k memory savings**: Pure 48-layer GQA ($H_{\mathrm{kv}} = 4, d_h = 128$, BF16) takes $24.0000\ \mathrm{GiB}$. A 3:1 hybrid ($12$ full layers $= 6.0000\ \mathrm{GiB}$ plus $36$ FP32 DeltaNet layers of $16\times 128\times 128$ state $= 0.0352\ \mathrm{GiB}$) totals $6.0352\ \mathrm{GiB}$, saving $74.85\%$.

Engineering takeaway: The Delta erase-then-write rule suppresses linear-attention memory collisions, and 3:1 hybridization removes three quarters of single-stream KV cache at 256k context.

<a id="e04-17"></a>

#### E04-17: ★ ARIA Adaptive Interleaving Versus Fixed `1:2` Robustness

**Problem**: Compare Eq. (4-31) ARIA scheduling against fixed `1:2` interleaving across two extreme rate regimes: (1) digit-dense speech ($40$ text tokens, $50$ speech frames, $R_{\mathrm{global}} = 1.25$); (2) slow expressive speech ($20$ text tokens, $85$ speech frames, $R_{\mathrm{global}} = 4.25$). Measure speech-prefix overshoot in Regime 1 and trailing un-interleaved audio frames in Regime 2.

**Reference Answer**: Enforcing $(N_{\mathrm{sp}} + 1)/N_{\mathrm{txt}} \le R_{\mathrm{global}}$ step by step:

- **Digit-dense regime ($R_{\mathrm{global}} = 1.25$)**: ARIA satisfies the monotonic prefix invariant throughout with $0.0$ overshoot. Fixed `1:2` immediately jumps to $2.0$ speech frames per text token, overshooting by $+0.75$.
- **Slow expressive regime ($R_{\mathrm{global}} = 4.25$)**: Fixed `1:2` drains all $20$ text tokens after only $38$ speech frames, stranding a $47$-frame un-interleaved audio tail. ARIA paces emission evenly, cutting the tail to $5$ frames.

Engineering takeaway: Fixed interleaving breaks on both dense digits and slow prosody; ARIA's prefix-ratio bound automatically adapts to speaking rate without manual schedule tuning.

<a id="e04-18"></a>

#### E04-18: ★ Multi-Constraint Omni Architecture Selection Audit

**Problem**: Apply Eq. (4-33) across five candidate models (`MiniCPM-o-4.5`, `Qwen3-Omni-30B-A3B`, `Qwen3.5-Omni-API`, `Gemma-4-E4B`, `Qwen2.5-Omni-3B`) for four deployment profiles: (1) 12 GiB laptop ($\le 500\ \mathrm{ms}$, $\ge 0.1\ \mathrm{h}$, commercial open weights, audio out); (2) 80 GiB low-latency self-host ($\le 250\ \mathrm{ms}$, $\ge 0.5\ \mathrm{h}$, commercial open, audio out); (3) 10-hour long-audio API ($\le 1000\ \mathrm{ms}$, audio out); (4) 8 GiB edge audio-to-text ($\le 400\ \mathrm{ms}$, commercial open, text out).

**Reference Answer**: Intersecting VRAM, TTFA, duration, licensing, and output-modality constraints selects one exact match per profile:

- **Edge laptop (12 GiB)**: **MiniCPM-o-4.5** ($10.5\ \mathrm{GiB}, 320\ \mathrm{ms}$). Although `Qwen2.5-Omni-3B` fits in $7.5\ \mathrm{GiB}$, it fails both latency ($650 > 500\ \mathrm{ms}$) and commercial licensing.
- **Self-hosted low-latency production**: **Qwen3-Omni-30B-A3B** ($64\ \mathrm{GiB}, 234\ \mathrm{ms}, 0.67\ \mathrm{h}$).
- **10-hour long-audio analysis**: **Qwen3.5-Omni-API**, the sole candidate covering $10.0\ \mathrm{h}$ continuous audio.
- **Edge audio-to-text**: **Gemma-4-E4B** ($6.5\ \mathrm{GiB}, 200\ \mathrm{ms}$).

Engineering takeaway: Production selection is a hard-constraint feasibility intersection, not a leaderboard sort—licensing and tail-latency caps frequently disqualify nominally compact weights.

---

## Primary References and Further Reading

1. **Multi-Stream Factorization & Early Unified Models**: Copet, J., Kreuk, F., Gat, I., et al. (2023). *Simple and Controllable Music Generation* (MusicGen). `arXiv:2306.05284`; Zhang, D., Li, S., Zhang, X., et al. (2023). *SpeechGPT*. `arXiv:2305.11000`; Lu, J., Clark, C., Lee, S., et al. (2023). *Unified-IO 2: Scaling Autoregressive Multimodal Models with Vision, Language, Audio, and Action*. `arXiv:2312.17172`; Zhan, J., Dai, J., Ye, J., et al. (2024). *AnyGPT*. `arXiv:2402.12226`; Chameleon Team (2024). *Chameleon: Mixed-Modal Early-Fusion Foundation Models*. `arXiv:2405.09818`; Wang, X., Zhang, X., Luo, Z., et al. (2024). *Emu3: Next-Token Prediction is All You Need*. `arXiv:2409.18869`; Défossez, A., Mazaré, L., Orsini, M., et al. (2024). *Moshi*. `arXiv:2410.00037`; Royer, A., Böhle, M., de Marmiesse, G., et al. (2025). *Vision-Speech Models (MoshiVis)*. `arXiv:2503.15633`.
2. **Single-Stream Interleaving, Hybrid Heads & Speech Alignment**: Zeng, A., Du, Z., Liu, M., et al. (2024). *GLM-4-Voice*. `arXiv:2412.02612`; Huang, A., Wu, B., Wang, B., et al. (2025). *Step-Audio*. `arXiv:2502.11946`; Huang, A., Li, B., Wang, B., et al. (2025). *Step-Audio-AQAA*. `arXiv:2506.08967`; Wu, B., Yan, C., Hu, C., et al. (2025). *Step-Audio 2 Technical Report*. `arXiv:2507.16632`; Lin, B., Zhao, B., Zhang, B., et al. (2026). *StepAudio 3 Realtime Technical Report*. `arXiv:2609.14005`; KimiTeam, Ding, D., Ju, Z., et al. (2025). *Kimi-Audio Technical Report*. `arXiv:2504.18425`; Zhao, X., Xu, Z., Cheng, Q., et al. (2025). *MOSS-Speech*. `arXiv:2510.00499`.
3. **Thinker-Talker, TMRoPE & Progressive Alignment**: Wang, P., Bai, S., Tan, S., et al. (2024). *Qwen2-VL (M-RoPE)*. `arXiv:2409.12191`; Wang, X., Li, Y., Fu, C., et al. (2024). *Freeze-Omni*. `arXiv:2411.00774`; Fu, C., Lin, H., Wang, X., et al. (2025). *VITA-1.5*. `arXiv:2501.01957`; Luo, R., Lin, T.-E., Zhang, H., et al. (2025). *OpenOmni*. `arXiv:2501.04561`; Liu, Z., Dong, Y., Wang, J., et al. (2025). *Ola*. `arXiv:2502.04328`; Xu, J., Guo, Z., He, J., et al. (2025). *Qwen2.5-Omni Technical Report*. `arXiv:2503.20215`; Fang, Q., Zhou, Y., Guo, S., et al. (2025). *LLaMA-Omni2*. `arXiv:2505.02625`; Wang, C., Zhong, Z., Peng, B., et al. (2025). *MGM-Omni*. `arXiv:2509.25131`; Xu, J., Guo, Z., Hu, H., et al. (2025). *Qwen3-Omni Technical Report*. `arXiv:2509.17765`; Tongyi Fun Team, Chen, Q., Cheng, L., et al. (2025). *Fun-Audio-Chat Technical Report*. `arXiv:2512.20156`; Cui, J., Xu, B., Wang, C., et al. (2026). *MiniCPM-o 4.5: Towards Real-Time Full-Duplex Omni-Modal Interaction*. `arXiv:2604.27393`.
4. **Sparse MoE, Gated DeltaNet & Open Omni Ecosystem**: Yang, S., Kautz, J., & Hatamizadeh, A. (2024). *Gated Delta Networks: Improving Mamba2 with Delta Rule*. `arXiv:2412.06464`; Li, Y., Liu, J., Zhang, T., et al. (2025). *Baichuan-Omni-1.5 Technical Report*. `arXiv:2501.15368`; Microsoft, Abouelenin, A., et al. (2025). *Phi-4-Mini Technical Report*. `arXiv:2503.01743`; Inclusion AI, Gong, B., Zou, C., et al. (2025). *Ming-Omni*. `arXiv:2506.09344`; Dinkel, H., Li, G., Liu, J., et al. (2025). *MiDashengLM*. `arXiv:2508.03983`; Inclusion AI, Ma, B., et al. (2025). *Ming-Flash-Omni*. `arXiv:2510.24821`; Meituan LongCat Team, Wang, B., et al. (2025). *LongCat-Flash-Omni Technical Report*. `arXiv:2511.00279`; Amini, A., Banaszak, A., Benoit, H., et al. (2025). *LFM2 Technical Report*. `arXiv:2511.23404`; Xiaomi MiMo Core Team, Zhang, D., Wang, G., et al. (2025). *MiMo-Audio*. `arXiv:2512.23808`; Qwen Team (2026). *Qwen3.5-Omni Technical Report*. `arXiv:2604.15804`; Gemma Team, Abd, S. E., Aggarwal, V., et al. (2026). *Gemma 4 Technical Report*. `arXiv:2607.02770`; Qwen Team (2026). *Qwen3.8-Omni: Towards Native Omni-Modal Agents*. `arXiv:2609.25611`; Meta AI (2025). *The Llama 4 Herd: The Beginning of a New Era of Natively Multimodal AI Innovation* (official release blog; open weights exclude native audio: `https://ai.meta.com/blog/llama-4-multimodal-intelligence/`).
5. **Closed Commercial Frontier, Broadcast Sync & Speech Alignment**: Gemini Team, Georgiev, P., Lei, V. I., et al. (2024). *Gemini 1.5*. `arXiv:2403.05530`; OpenAI, Hurst, A., et al. (2024). *GPT-4o System Card*. `arXiv:2410.21276`; Comanici, G., Bieber, E., Schaekermann, M., et al. (2025). *Gemini 2.5*. `arXiv:2507.06261`; Li, E., Larsen, A. B. L., Zhang, C., et al. (2025). *Apple Intelligence Foundation Language Models: Tech Report 2025*. `arXiv:2507.13575`; Cuervo, S., Seto, S., de Seyssel, M., et al. (2025). *Closing the Gap Between Text and Speech Understanding in LLMs (SALAD)*. `arXiv:2510.13632`; Udandarao, V., Lu, Z., Chang, X., et al. (2025). *Data-Centric Lessons To Improve Speech-Language Pretraining (SpeLangy)*. `arXiv:2510.20860`; ITU-R Recommendation BT.1359-1 (1998) & EBU Recommendation R37 (2007).
