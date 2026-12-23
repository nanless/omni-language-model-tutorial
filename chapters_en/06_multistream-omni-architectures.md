# Chapter 6: Multi-Stream Autoregressive & Unified Omni Architectures

🌐 [简体中文](../chapters/06_multistream-omni-architectures.md) ｜ **English**

Picture a live audio-video conversation. A camera streams two visual frames per second, a microphone streams dozens of acoustic tokens per second, and the user speaks at roughly three to four text tokens per second. The model must read tone of voice and visual context, reply within two to three hundred milliseconds with reasoned text and natural speech, and never lose text intelligence just because it learned to talk.

Chapters 2 through 5 have placed every single-modality building block in your hands: Chapters 2–3 compressed raw waveforms into SSL features and multi-codebook RVQ tokens, [Chapter 4](04_asr-translation-speaker.md) solved single-stream listening (Whisper / SenseVoice continuous encoders, CTC/AED, and LLM-ASR), and [Chapter 5](05_tts-speech-generation.md) solved single-stream speaking (CosyVoice / Step-Audio discrete token streams and 1D `OT-CFM` flow-matching decoders). Now we fuse listening and speaking into one brain—**multi-stream autoregressive and unified omni-modal backbones**—tackling four structural questions: how multi-codebook streams factorize across time and depth, why single-stream speech-text interleaving triggers vocabulary softmax competition, how decoupled Thinker–Talker dual systems with `3D TMRoPE` eliminate both the "speech intelligence tax" and audio-visual drift, and how 2025–2026 open and commercial flagships balance sparse MoE, hybrid linear attention, and long contexts.

> **Prerequisites & Hands-On Resources**: Complete Chapter 0 (GQA, KV cache, 1D RoPE), [Chapter 3](03_neural-codecs-tokenizers.md) (RVQ matrices), and the single-stream ASR & TTS foundations in [Chapter 4](04_asr-translation-speaker.md) and [Chapter 5](05_tts-speech-generation.md) first so every Whisper front-end, CosyVoice / Step-Audio chunked flow-matching decoder, and causal Code2Wav upsampler in this chapter builds on familiar ground. First-pass readers may skip subsections marked `[★★ Advanced]`. Pure-NumPy zero-GPU verification lives in frozen package [`chapter04_experiments.py`](../codes/chapters/ch04/chapter04_experiments.py) (accepting both canonical IDs `E06-01..E06-18` and legacy aliases `E04-01..E04-18`), interactive visualizations in **[Lab 2: Multi-Stream Delay Pattern & 3D TMRoPE](../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en)**, and codebook-alignment listening clips in [`MANIFEST.json`](../codes/chapters/ch04/audio/MANIFEST.json).
>
> **Dual-Track Reading Roadmap (Core First, Frontier Second)**:
>
> - **🌱 First-Pass Core**: §6.1–§6.4.2, §6.5–§6.6 (multi-codebook factorization, single-stream interleaving, Thinker–Talker + 3D TMRoPE, and sparse MoE).
> - **🔬 Second-Pass Advanced & Frontier**: §6.4.3 `[★★]` 3:1 Gated DeltaNet & ARIA, §6.4.4 `[★★]` MiMo-Audio, and collapsible early-exploration notes.

> **Companion Handbooks & Browser Labs**: Consult [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md) for Thinker–Talker and omni flagship source anatomy plus four-layer licenses, [HB-04](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md) for streaming multi-stream inference and `MiniCPM-o 4.5` / `llama.cpp-omni` runtime stacks, and [Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en) to step through Flatten, Parallel, Delay Pattern, and the 3D `TMRoPE` clock grid.

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures | Experiments / Exercises |
|---|---|---|---|
| Multi-Stream AR: Flatten, Parallel, Delay & RQ-Transformer ([§6.1](#sec-6-1)) | Eq. (6-1)–Eq. (6-10) | Fig. 20, Fig. 101 | [`E06-01`](#e06-01)–[`E06-05`](#e06-05) |
| Interleaved Speech-Text AR, Inner Monologue & Softmax Leak ([§6.2](#sec-6-2)) | Eq. (6-11)–Eq. (6-16) | Fig. 146 | [`E06-06`](#e06-06)–[`E06-08`](#e06-08) |
| Thinker–Talker Decoupling & 3D Time-Aligned TMRoPE ([§6.3](#sec-6-3)) | Eq. (6-17)–Eq. (6-23) | Fig. 102, Fig. 21, Fig. 103 | [`E06-09`](#e06-09)–[`E06-12`](#e06-12) |
| Sparse MoE, Gated DeltaNet & Flagship Omni Trade-Offs ([§6.4–§6.5](#sec-6-4)) | Eq. (6-24)–Eq. (6-33) | Fig. 152, Fig. 22, Fig. 23, Fig. 24 | [`E06-13`](#e06-13)–[`E06-18`](#e06-18) |

---

<a name="sec-6-1"></a>

## 6.1 Multi-Stream Autoregressive Factorization: Flattening, Parallel, Delay Pattern, and RQ-Transformer

After RVQ or Split-RVQ encoding (Chapter 3), a $D$-second audio clip is no longer a 1D chain like text, but a 2D discrete integer matrix:

$$\mathbf{C} \in \prod_{q=1}^{Q}\{1,\dots,V_q\}^{T_a}, \qquad T_a = \lfloor f_r D \rfloor \tag{6-1}$$

Throughout this section we use **1-based codebook and frame indices** matching Figure 101 identically: $t \in \{1,\dots,T_a\}$ indexes frames at rate $f_r$, while $q \in \{1,\dots,Q\}$ (`CB1..CBQ`) indexes coarse-to-fine codebooks (`CB1` carries semantics or coarse structure; $V_q$ is vocabulary size). Under Appendix A's cross-repo axis rule (`N9`), derivations order batched code grids logically as `(B, T_a, Q)`, whereas PyTorch codecs such as EnCodec, Mimi, and MusicGen store them channel-first as `(B, Q, T_a)`—transpose the last two axes when translating equations to code.

To unify all single-stage multi-codebook autoregressive schemes, Copet et al. in MusicGen (`arXiv:2306.05284`) define a **Pattern Map** $\mathcal{P}:\{1,\dots,S\} \to 2^{\{1,\dots,T_a\}\times\{1,\dots,Q\}}$ specifying which $(t,q)$ cells are predicted together at step $s$:

$$P(\mathbf{C}) = \prod_{s=1}^{S} \prod_{(t,q)\in\mathcal{P}(s)} P_{\theta}\!\left(c_{t,q} \;\middle|\; \mathbf{C}_{\mathcal{P}(<s)}\right) \tag{6-2}$$

Eq. (6-2) exposes the core tension of multi-stream modeling: emitting one code per step preserves exact dependencies yet stretches length $Q$-fold; emitting all $Q$ codes together maximizes speed yet assumes intra-frame independence, potentially affecting harmonic detail. Below we dissect flattening, parallel, delay pattern, and RQ-Transformer in turn.

<a name="sec-6-1-1"></a>

### 6.1.1 Physical and Information-Theoretic Intuition: The Step-Coupling-Latency Trilemma

Think of the $Q$ RVQ codebooks (`CB1..CBQ`) as a $Q$-piece chamber ensemble: the principal player (`CB1`) sets pitch and semantics on each beat, while players `CB2..CBQ` add residual harmonics.

- **Flatten**: Musicians play strictly one after another—every harmony aligns, yet length stretches $Q\times$ and attention blows up by $Q^2$;
- **Parallel**: All $Q$ players wear earplugs and play simultaneously—fastest tempo, guaranteed harmonic clashes;
- **Delay Pattern**: Player `CBq` enters $q - 1$ beats after `CB1`—preserving coarse-to-fine causality at near-minimal steps, at the cost of waiting $Q - 1$ beats for the first full chord;
- **RQ-Transformer**: A master conductor (Temporal trunk) sets each beat while a rapid micro-relay (Depth trunk) fires `CB1→CBQ` within the beat, keeping both global steps and first-frame latency low.

<a name="sec-6-1-2"></a>

### 6.1.2 Minimal Hand-Worked Example: $T_a=4,\ Q=4$ (`CB1..CB4`) Grid and Dual-Codebook Mutual Information Gap

Let us hand-work a miniature clip matching Figure 101 cell for cell: $T_a = 4$ frames, $Q = 4$ codebooks (`CB1..CB4`), and $f_r = 12.5\ \mathrm{Hz}$ ($80\ \mathrm{ms}$/frame):

1. **Flatten**: Unrolls raster order $(1,1),(1,2),(1,3),(1,4),(2,1),\dots,(4,4)$ into $S_{\mathrm{flat}} = 4 \times 4 = 16$ steps and $16 \times 17 / 2 = 136$ causal attention pairs.
2. **Parallel**: Emits one full column per step for $S_{\mathrm{par}} = 4$ steps and $4 \times 5 / 2 = 10$ attention pairs ($7.35\%$ of flattening).
3. **Linear Delay Pattern (MusicGen Delay)**: Shifts codebook $q$ by $\Delta_q = q - 1 \in \{0, 1, 2, 3\}$ for $S_{\mathrm{delay}} = 4 + 4 - 1 = 7$ steps (`s = 1..7`), predicting frame $t = s - \Delta_q$ (`—` marks `<PAD>` slots):

| AR Step $s$ | `CB1` ($\Delta_1=0$) | `CB2` ($\Delta_2=1$) | `CB3` ($\Delta_3=2$) | `CB4` ($\Delta_4=3$) | Newly Completed Frame |
|---|---|---|---|---|---|
| $s=1$ | $t=1$ | — | — | — | None (coarse only) |
| $s=2$ | $t=2$ | $t=1$ | — | — | None |
| $s=3$ | $t=3$ | $t=2$ | $t=1$ | — | None |
| $s=4$ | $t=4$ | $t=3$ | $t=2$ | $t=1$ | **`t=1` complete** |
| $s=5$ | — | $t=4$ | $t=3$ | $t=2$ | $t=2$ complete |
| $s=6$ | — | — | $t=4$ | $t=3$ | $t=3$ complete |
| $s=7$ | — | — | — | $t=4$ | $t=4$ complete |

**How do 4 emitted codes feed back into one Transformer at the next step?** Trace the summed input embedding across rows:

- Step $s=1$ input: $\mathbf{x}_1^{\mathrm{in}} = \mathbf{E}_1(\text{BOS}) + \mathbf{E}_2(\text{PAD}) + \mathbf{E}_3(\text{PAD}) + \mathbf{E}_4(\text{PAD})$ $\xrightarrow{\text{trunk + 4 heads}}$ emits $c_{1,1}$;
- Step $s=2$ input: $\mathbf{x}_2^{\mathrm{in}} = \mathbf{E}_1(c_{1,1}) + \mathbf{E}_2(\text{BOS}) + \mathbf{E}_3(\text{PAD}) + \mathbf{E}_4(\text{PAD})$ $\to$ emits $c_{2,1}$ and $c_{1,2}$ (note that `CB2` now sees $c_{1,1}$!);
- Step $s=4$ input: summing $\mathbf{E}_1(c_{3,1}) + \mathbf{E}_2(c_{2,2}) + \mathbf{E}_3(c_{1,3}) + \mathbf{E}_4(\text{BOS})$ into **one $d_{\mathrm{llm}}$ vector** lets 4 parallel heads emit `(4,1), (3,2), (2,3), (1,4)`—completing all 4 layers of `t=1`!

Now quantify the exact penalty of parallel independence on a $2 \times 2$ toy distribution (`E06-03`). Let intra-frame `CB1, CB2` $\in \{0, 1\}$ have joint probabilities $P(0,0) = P(1,1) = 0.45$ and $P(0,1) = P(1,0) = 0.05$, with uniform marginals $(0.5, 0.5)$:

- **Exact coupled factorization** (Flatten, Delay, or RQ-Transformer): Fits $P(c_1)P(c_2\mid c_1)$ exactly, attaining joint entropy $H(c_1, c_2) = -2(0.45\ln 0.45 + 0.05\ln 0.05) \approx 1.018230\ \mathrm{nats}$ and perplexity $\mathrm{PPL}_{\mathrm{exact}} \approx 2.7683$.
- **Parallel independent factorization**: Regardless of capacity, the best parallel head emits $0.25$ everywhere, hitting minimum cross-entropy $\ln 4 \approx 1.386294\ \mathrm{nats}$ ($\mathrm{PPL} = 4.0000$)—an irreducible penalty of $0.368064\ \mathrm{nats}$ ($0.5310\ \mathrm{bits}$).

<a name="sec-6-1-3"></a>

### 6.1.3 Zero-Skip Mathematical Derivation and Degenerate-Limit Checks

Below we derive exact factorizations, the mutual-information floor on parallel heads, and the causality criterion for generalized delay patterns.

#### 1. Flattening, Parallel Decoding, and the Mutual-Information Floor

Flattening sets $s = (t-1)Q + q$ for $S_{\mathrm{flat}} = Q T_a$ total steps:

$$P_{\mathrm{flat}}(\mathbf{C}) = \prod_{t=1}^{T_a} \prod_{q=1}^{Q} P_{\theta}\!\left(c_{t,q} \;\middle|\; \mathbf{C}_{<t},\, c_{t,1:q-1}\right), \qquad N_{\mathrm{attn}}^{\mathrm{flat}} = \frac{Q T_a(Q T_a + 1)}{2} \tag{6-3}$$

For $T_a \gg 1$, global self-attention grows by $Q^2$ ($64\times$ at $Q=8$). Under parallel decoding $Q_1(c_{t,1})Q_2(c_{t,2})$, expanding the KL divergence from true joint distribution $P(c_{t,1}, c_{t,2})$ yields:

$$\begin{aligned}
&D_{\mathrm{KL}}\!\left(P(c_{t,1},c_{t,2}) \,\|\, Q_1(c_{t,1})Q_2(c_{t,2})\right) \\
&\quad = \sum_{c_1, c_2} P(c_1,c_2) \log \frac{P(c_1,c_2)}{Q_1(c_1)Q_2(c_2)} \\
&\quad = \sum_{c_1, c_2} P(c_1,c_2) \log \left[ \frac{P(c_1,c_2)}{P(c_1)P(c_2)} \cdot \frac{P(c_1)}{Q_1(c_1)} \cdot \frac{P(c_2)}{Q_2(c_2)} \right] \\
&\quad = \sum_{c_1, c_2} P(c_1,c_2) \log \frac{P(c_1,c_2)}{P(c_1)P(c_2)} + \sum_{c_1} P(c_1)\log\frac{P(c_1)}{Q_1(c_1)} \\
&\qquad + \sum_{c_2} P(c_2)\log\frac{P(c_2)}{Q_2(c_2)} \\
&\quad = I(c_{t,1};\, c_{t,2}) + D_{\mathrm{KL}}\!\left(P(c_{t,1}) \,\|\, Q_1(c_{t,1})\right) + D_{\mathrm{KL}}\!\left(P(c_{t,2}) \,\|\, Q_2(c_{t,2})\right) \\
&\quad \ge I(c_{t,1};\, c_{t,2})
\end{aligned} \tag{6-4}$$

For a fixed shared history $H=h$, the two marginal KL terms vanish when the heads match the conditional marginals. Averaging the remaining gap over histories gives $I(C_1;C_2\mid H)=\sum_h P(h)I(C_1;C_2\mid H=h)$. The table above treats history as constant.

For a counterexample, let $H$ be a fair bit and $C_1=C_2=H$. Marginal mutual information is $\ln 2$, yet both heads know their outputs given $H$, so the conditional penalty is zero. A positive penalty measures extra cross-entropy. Audible artifacts require a separate listening test.

#### 2. Generalized Delay Offsets $\Delta_q$: Causality Criterion and Step Arithmetic

Assigning offset $\Delta_q \in \mathbb{Z}_{\ge 0}$ to codebook $q$ generates $(t, q)$ at step $s = t + \Delta_q$. Because frames end at $t = T_a$, the last emitted cell sits at $S_{\mathrm{delay}} = \max_{t,q}(t + \Delta_q) = T_a + \max_q \Delta_q$; likewise, frame $t = 1$ finishes its slowest layer at $s = 1 + \max_q \Delta_q$, giving total steps and frame-1 completion latency:

$$S_{\mathrm{delay}} = T_a + \max_{1 \le q \le Q}\Delta_q, \qquad L_{\mathrm{delay}} = \frac{1 + \max_{1 \le q \le Q}\Delta_q}{f_r} \tag{6-5}$$

Predicting $c_{t,q}$ can condition on coarser layer $c_{t,q'}$ ($q' < q$) if and only if offsets increase strictly:

$$\Delta_{q'} < \Delta_q \quad \forall\, 1 \le q' < q \le Q \tag{6-6}$$

Inspecting the causal cone reveals a free lookahead bonus: at step $s = t + \Delta_q$, causal history $\{s' < s\}$ includes every pair $(t', q')$ with $t' + \Delta_{q'} < t + \Delta_q$, i.e., $t' \le t + (\Delta_q - \Delta_{q'}) - 1$. Whenever $\Delta_q - \Delta_{q'} \ge 2$, a finer layer predicting frame $t$ sees not only same-frame $c_{t,q'}$ but also **future-frame coarse codes** up to $t' = t + (\Delta_q - \Delta_{q'}) - 1 > t$—for instance, under linear delay, `CB4` at frame $t$ already sees `CB1` through frame $t + 2$ at zero extra step cost.

The minimal integer solution is MusicGen's linear delay $\Delta_q = q - 1$, giving $S_{\mathrm{delay}} = T_a + Q - 1$, joint probability, and summed step input:

$$\begin{aligned}
P_{\mathrm{delay}}(\mathbf{C}) &= \prod_{s=1}^{T_a + Q - 1} \prod_{q=1}^{Q} P_{\theta}\!\left(c_{s-q+1,\,q} \;\middle|\; \{c_{s'-q'+1,\,q'}\}_{s' < s,\, 1 \le q' \le Q}\right), \\
\mathbf{x}_s^{\mathrm{in}} &= \sum_{q=1}^{Q} \mathbf{E}_q\!\left(c_{s-q,\,q}\right) \in \mathbb{R}^{d_{\mathrm{llm}}}
\end{aligned} \tag{6-7}$$

Out-of-bounds indices map to `<BOS>` / `<PAD>` embeddings. Degenerate check: $\Delta_q \equiv 0$ reduces to Parallel; $Q = 1$ merges all three into 1D autoregression. In `E06-01` ($8\ \mathrm{s}, 12.5\ \mathrm{Hz}, T_a=100, Q=8$), delay needs only $107$ steps vs. $800$ for Flatten ($1.80\%$ attention pairs), yet pushes frame-1 latency to $640\ \mathrm{ms}$.

#### 3. RQ-Transformer (Temporal–Depth Hierarchy) and Acoustic Delay $\Delta_{\mathrm{ac}}$

Waiting $640\ \mathrm{ms}$ at $Q = 8$ is too sluggish for full-duplex dialogue. **Moshi** (`arXiv:2410.00037`; duplex state machines in Chapter 9) splits temporal and intra-frame depth modeling across an **RQ-Transformer** paired with time-aligned **Inner Monologue** text tokens $W_t$:

1. **Temporal Transformer (once per frame)**: Sums all $17$ previous-frame embeddings (1 text + 8 system + 8 user codes) into a 7B trunk:
   $$\mathbf{e}_t^{\mathrm{in}} = \mathbf{E}_{\mathrm{txt}}(W_{t-1}) + \sum_{q=1}^{Q} \mathbf{E}_q^{(\mathrm{sys})}(\tilde{c}_{t-1,q}^{(\mathrm{sys})}) + \sum_{q=1}^{Q} \mathbf{E}_q^{(\mathrm{usr})}(\tilde{c}_{t-1,q}^{(\mathrm{usr})}), \qquad \mathbf{h}_t = \mathrm{TempTransformer}(\mathbf{e}_{1:t}^{\mathrm{in}}) \tag{6-8}$$
2. **Depth Transformer ($Q$ micro-steps per frame)**: Predicts Inner Monologue $W_t$ from $\mathbf{h}_t$, then runs a compact 6-layer depth network ($d_{\mathrm{dep}} = 1024$, separate weights $\mathbf{W}^{(q)}$ per depth slot) to decode all codebooks autoregressively:
   $$P\!\left(W_t, \tilde{\mathbf{c}}_t \;\middle|\; \mathbf{h}_t\right) = P_{\mathrm{temp}}\!\left(W_t \;\middle|\; \mathbf{h}_t\right) \prod_{q=1}^{Q} P_{\mathrm{dep}}^{(q)}\!\left(\tilde{c}_{t,q} \;\middle|\; \mathbf{h}_t,\, W_t,\, \tilde{c}_{t,1:q-1}\right) \tag{6-9}$$

To ease deciding semantics and acoustics in the same instant, Moshi adds a small **Acoustic Delay** $\Delta_{\mathrm{ac}} \in \{1, 2\}$ shifting `CB2..CB8` uniformly:

$$L_{\mathrm{RQ}} = \frac{1 + \Delta_{\mathrm{ac}}}{f_r} \tag{6-10}$$

**Complete single-frame walkthrough at $t = 3$ ($\Delta_{\mathrm{ac}} = 1$)**: When beat $t = 3$ ($240\ \mathrm{ms}$) arrives, summing all $17$ prior embeddings feeds $1$ vector into the 7B Temporal Transformer to produce $\mathbf{h}_3$, which predicts Inner Monologue token $W_3$.

Next, the 6-layer Depth Transformer executes $8$ rapid micro-steps inside the frame—emitting **frame 3's semantic code $c_{3,1}$ (`CB1`)**, followed by **frame 2's acoustic residuals $c_{2,2..8}$ (`CB2..CB8`)**. First-frame latency drops to $L_{\mathrm{RQ}} = (1 + 1) \times 80 = \mathbf{160\ \mathrm{ms}}$ ($480\ \mathrm{ms}$ faster than linear delay). Keep this motif in mind: §6.3.1's **Qwen3-Omni 5-layer MTP head** is a direct descendant of Moshi's Depth Transformer!

Because the Depth Transformer runs fresh $Q$-micro-step causal attention strictly inside frame $t$ and discards its tiny $Q$-token state at frame end, it carries **zero cross-frame KV cache** ($O(1)$ across utterance length). Its true bottleneck is **weight-streaming bandwidth physics** (`E06-04`): 8 depth-specific weight sets expand a shared 6-layer stack from $75.50\ \mathrm{M}$ to $603.98\ \mathrm{M}$ parameters. In BF16 ($2\ \mathrm{B}$/param), reading $1.208\ \mathrm{GB}$ ($1.125\ \mathrm{GiB}$) every $80\ \mathrm{ms}$ frame consumes $1.208 \times 12.5 = \mathbf{15.1\ \mathrm{GB/s}}$ ($14.06\ \mathrm{GiB/s}$) per stream before touching the 7B Temporal trunk. Extending Moshi to vision, **MoshiVis** (`2503.15633`) freezes the PaliGemma image encoder and Moshi backbone, fusing vision via ~206M gated cross-attention adapters.

The table below compares all five multi-codebook schemes at $T_a = 100,\ Q = 8,\ f_r = 12.5\ \mathrm{Hz}$ (`E06-01`, `E06-05`):

| Factorization Scheme | Global Steps $S$ | Attn Pair Share | Intra-Frame Causal | Theoretical Frame-1 Lag | Primary Engineering Bottleneck |
|---|---|---|---|---|---|
| **Flatten** | $800$ | $100.0\%$ | Yes | $80\ \mathrm{ms}$ ($8$ trunk passes) | $Q\times$ length, $Q^2\times$ attention |
| **Parallel** | $100$ | $1.58\%$ | **No** | $80\ \mathrm{ms}$ | Intra-frame independence fractures harmonics |
| **Linear Delay (MusicGen)** | $107$ | $1.80\%$ | Yes | $640\ \mathrm{ms}$ | Frame-1 latency grows linearly with $Q$ |
| **RQ-Transformer (Moshi)** | $100$ (+ depth steps) | $1.58\%$ | Yes | $160\ \mathrm{ms}$ ($\Delta_{\mathrm{ac}}=1$) | 8-slot depth weight bandwidth hotspot |
| **Patch Grouping (MiMo $P=4$)** | $25$ | $0.10\%$ | Yes (in patch) | $320\ \mathrm{ms}$ ($160\ \mathrm{ms}$ @ 25 Hz) | Must buffer $P$ frames for first patch |

Mapped back to §6.1.1's step–coupling–latency trilemma, all five schemes above navigate a 2D multi-codebook grid (patch grouping is detailed in §6.4.4). Section 6.2 introduces a fifth engineering axis—**single-stream speech–text interleaving**—which sidesteps the multi-codebook trilemma by compressing audio to 1–2 codebooks and trading codebook depth for serialized text–audio sequence length.

<a name="sec-6-1-4"></a>

### 6.1.4 Companion Figures, Multi-Stream Listening Comparison, and Lab 2 Guide

Interactive tip: open **[Lab 2: Delay Pattern & 3D TMRoPE](../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en)** to toggle Flatten / Parallel / Delay schedules live and watch the frame-1 completion line move with $Q$.

![Figure 20: Linear backbone step growth and attention FLOPs vs. first-frame latency trade-off across four multi-stream autoregressive patterns](../figures_en/fig20_ch04_delay_pattern_steps.png)

**Three Steps to Read Figure 20**:

1. **Check linear step scaling in panel (a) ($12.5\ \mathrm{Hz}, Q=8$)**: Both axes are linear—at $60\ \mathrm{s}$, red Flatten shoots to **`6,000` steps**, while Delay (`757`) and Parallel/Moshi (`750`) differ by just $Q - 1 = 7$ steps and visually overlap along the bottom (**`7.9×`** fewer steps).
2. **Read panel (b)'s fixed-$Q=8$ ($10\ \mathrm{s}$) scatter plot**: Log-scaled y-axis tracks quadratic attention FLOPs—Flatten sits high at `(80 ms, 64.0×)`, MusicGen Delay drops FLOPs to `1.1×` at `640 ms`, and Moshi RQ ($\Delta=1$) lands at `(160 ms, 1.0×)`.
3. **Heed the open-ring "false champion" warning at lower-left**: `Qwen3 Talker+MTP` (§6.3) and `Parallel` overlap at `(80 ms, 1.0×)` (marked with an open ring), yet the red warning box flags that **Parallel breaks cross-codebook conditioning and degrades audio quality**—only intra-frame conditional MTP / Depth decoding genuinely occupies that sweet spot!

![Figure 101: Topology comparison of Flattening, Parallel, Delay Pattern, and RQ-Transformer on a 1-based CB1..CB4 four-frame grid](../figures_en/fig101_concept_four_ar_patterns.png)

**Three Steps to Read Figure 101** (unified **1-based `CB1..CB4`, `t=1..4`, `s=1..7`** matching §6.1.2):

1. **Compare top panels ① Flatten vs. ② Parallel**: Flatten unrolls 16 cells into a 16-step snake (`×16` FLOPs); Parallel cuts to 4 steps, yet `CB2..CB4` never see `CB1` within the column, causing harmonic clashes.
2. **Trace ③ Delay Pattern's red arrow and dashed green line**: After `s = 1` emits `1,1`, the red arrow carries conditioning to `1,2` at `s = 2` (`CB2` sees `CB1`!); frame 1 finally completes at the **`s = 4` dashed green line**.
3. **Inspect ④ RQ-Transformer**: The heavy backbone advances once per beat (`h_1..h_4`), while a tiny vertical Depth ladder fires `CB1→CB4` inside the beat—combining a short trunk with low latency.

#### Companion Listening Comparison (2 Shared-Gain Synthesized WAVs): Codebook Alignment vs. 1-Frame Shift (`+80 ms`)

How jarring is a single-frame codebook alignment bug or parallel harmonic mismatch? Running [`generate_ch04_audio.py`](../codes/chapters/ch04/examples/generate_ch04_audio.py) (seed `202604`, shared gain `0.851236`, full metadata in [MANIFEST.json](../codes/chapters/ch04/audio/MANIFEST.json)) renders two $2.56\ \mathrm{s}$ four-syllable `/pa-ti-ke-so/` clips with onsets at **`0.16 s`, `0.76 s`, `1.36 s`, and `1.96 s`** (**lower your volume before playback**):

| Audio Clip (2.56 s, 16 kHz, shared gain `0.851236`) | RMS / Peak (dBFS) | Cross-Band Lag / Zero-Lag Corr | Key Timestamps & Perceptual Contrast |
|---|---|---|---|
| [`ch04_multistream_aligned.wav`](../codes/chapters/ch04/audio/ch04_multistream_aligned.wav) | $-15.38$ / $-3.69$ | `0.0 ms` / **`0.8071`** | `0.16 / 0.76 / 1.36 / 1.96 s`: `CB1` and `CB2..8` lock tight; crisp bursts and focused harmonics |
| [`ch04_multistream_misaligned.wav`](../codes/chapters/ch04/audio/ch04_multistream_misaligned.wav) | $-15.76$ / $-1.41$ | `+80.0 ms` / **`0.6007`** | Same four onsets: `CB2..8` harmonics and bursts arrive 1 frame (80 ms) late—eerie "double-echo" smearing |

> **Auditory Takeaway**: Inside a $12.5\ \mathrm{Hz}$ codec, an off-by-one delay-index bug (misaligning `s - Δ_q` or forgetting to re-align `CB2..8` to `CB1`) drops cross-band zero-lag correlation from `0.8071` to `0.6007` and trails every consonant with an $80\ \mathrm{ms}$ ghost echo! That is why verifying §6.1.2's schedule cell by cell matters in production.

<a name="sec-6-1-5"></a>

### 6.1.5 Failure Boundary

> **Section Failure Boundary**: At $Q \ge 16$ codebooks and $f_r = 12.5\ \mathrm{Hz}$, classic linear delay pushes frame-1 completion to at least $1.28\ \mathrm{s}$, breaking the ~$300\ \mathrm{ms}$ live-conversation threshold; switch to a depth subnetwork (RQ-Transformer / MTP) or a low-rate single codebook with a streaming decoder.

---

<a name="sec-6-2"></a>

## 6.2 Single-Stream and Interleaved Speech-Text Autoregression: GLM-4-Voice, Step-Audio, and Kimi-Audio

A minimalist alternative asks: if we compress speech into a **single codebook (or small pair)**, can we merge audio IDs directly into a text LLM vocabulary and unify listening, thinking, and speaking inside one standard causal Transformer?

Forming $\mathcal{V}_{\mathrm{uni}} = \mathcal{V}_{\mathrm{txt}} \cup \mathcal{V}_{\mathrm{aud}} \cup \mathcal{V}_{\mathrm{ctrl}}$, a single-stream model optimizes standard next-token cross-entropy over sequence $\mathbf{u} = (u_1,\dots,u_N)$:

$$\mathcal{L}_{\mathrm{AR}}(\theta) = -\sum_{m=1}^{N} \log P_{\theta}\!\left(u_m \;\middle|\; u_{<m}\right), \qquad P_{\theta}\!\left(u_m \;\middle|\; u_{<m}\right) = \operatorname{softmax}\!\left(\mathbf{W}_{\mathrm{uni}} \mathbf{h}_m\right)_{u_m} \tag{6-11}$$

For an architectural and license comparison of early discrete multimodal models, see [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md); the historical survey note below is folded for second-pass reading.

<details>
<summary>📚 Further Reading: Early Discrete Unified Representations (Unified-IO 2 / SpeechGPT / AnyGPT)</summary>

**Unified-IO 2** (`2312.17172`) encodes modalities in a shared space. **SpeechGPT** (`2305.11000`) and **AnyGPT** (`2402.12226`) use discrete speech representations. If a system completes a text response before generating speech, the first audio packet must wait for that response. **MOSS-Speech** (`2510.00499`) explores direct speech generation. Alongside **SpeechGPT 2.0**, consider the following three designs.

</details>
**GLM-4-Voice (short `13:26` interleave cuts onset lag) $\to$ Step-Audio (`2:3` dual codebooks restore singing prosody) $\to$ Kimi-Audio (continuous+discrete input + split dual heads end softmax competition)**.

<a name="sec-6-2-1"></a>

### 6.2.1 GLM-4-Voice: 12.5 Hz Ultra-Low-Bitrate Single Codebook and 13:26 Interleaving

Zhipu AI's **GLM-4-Voice** (`arXiv:2412.02612`, `zai-org/GLM-4-Voice`) launched practical single-stream voice chat via two crisp choices:

1. **Ultra-low-bitrate single codebook**: Inserts one VQ bottleneck inside Whisper ($V_a = 16{,}384 \Rightarrow 14\ \mathrm{bits}$) at $12.5\ \mathrm{Hz}$, yielding just:
   $$R_{\mathrm{GLM}} = f_r \log_2 V_a = 12.5 \times 14 = 175\ \mathrm{bps} \tag{6-12}$$
   This bypasses multi-codebook scheduling completely, leaving fine timbre to a downstream streaming CosyVoice flow-matching decoder.
2. **Exact `13:26` text–speech interleaving**: Continually pretrained from GLM-4-9B, output strictly alternates **13 text tokens followed by 26 speech tokens** ($1:2$ ratio):
   $$\mathbf{u}_{\mathrm{out}} = \big[\underbrace{w_1,\dots,w_{13}}_{13\ \text{text}},\; \underbrace{a_1,\dots,a_{26}}_{26\ \text{speech}\ (2.08\ \mathrm{s})},\; w_{14},\dots,w_{26},\; a_{27},\dots,a_{52},\;\dots\big] \tag{6-13}$$
   **Why `1:2` instead of natural speaking ratio `1:3.5`?** Over-budgeting text slightly guarantees that **text always runs ahead of speech like a teleprompter**! Once text finishes `<EOS>`, remaining tail audio emits continuously; playback starts after buffering just 10 speech tokens (at global step 23, `E06-06`).

![Figure 146: Comparison of audio-only single-stream autoregression versus GLM-4-Voice fixed 13:26 text-speech interleaving and dynamic interleaving](../figures_en/fig146_concept_interleaved_ar_strip.png)

**Three Steps to Read Figure 146**:

1. **Spot the audio-only pain point in panel (a)**: Emitting pure acoustic tokens `A1 A2 ... A52` with no explicit text anchor invites logical drift, arithmetic errors, and mispronounced names on long answers.
2. **Trace GLM-4-Voice's fixed `13:26` ribbon and red dashed TTFA playback line in panel (b)**: The model rapidly drafts 13 text tokens `T1..T13`, crosses the red dashed TTFA boundary to begin streaming speech (starting playback after the first 10 audio tokens), and emits 26 speech tokens `A1..A26` ($2.08\ \mathrm{s}$). The blue arc anchors speech to the preceding 13 text tokens, while the green arc lets `T14..T26` attend back to past acoustic prosody.
3. **Notice the purple unified KV pointer and schedule attribution**: Text and speech share **one causal attention chain and unified KV cache append pointer**; note that the fixed `13:26` chunk schedule belongs specifically to **GLM-4-Voice** (`arXiv:2412.02612`), whereas **Step-Audio-2** and **Qwen3.5 ARIA** evolve toward semantic-adaptive dynamic interleaving.

<a name="sec-6-2-2"></a>

### 6.2.2 Step-Audio: 2:3 Cadence Alignment Across 16.7 Hz and 25 Hz Dual Codebooks

**Single-codebook prosody bottleneck**: A $175\ \mathrm{bps}$ single codebook struggles with singing, rap, and rich dialectal prosody. **Step-Audio** (`arXiv:2502.11946`, 130B backbone + 3B TTS) keeps a single stream using **dual-rate `2:3` interleaving**: a $50/3 \approx 16.7\ \mathrm{Hz}$ linguistic codebook ($V = 1{,}024, 10\ \mathrm{bits}$) paired with a $25\ \mathrm{Hz}$ semantic codebook ($V = 4{,}096, 12\ \mathrm{bits}$). In Eq. (6-14) and `E06-07` the subscripts $\mathrm{sem}$ and $\mathrm{ac}$ refer to the first and second streams, respectively. Compare their block durations in that order.

$$\Delta T_{\mathrm{sem}} = \frac{2}{50/3\ \mathrm{Hz}} = 0.12\ \mathrm{s}, \qquad \Delta T_{\mathrm{ac}} = \frac{3}{25\ \mathrm{Hz}} = 0.12\ \mathrm{s} \tag{6-14}$$

Every $120\ \mathrm{ms}$ aligns $2$ linguistic and $3$ semantic tokens at roughly $467\ \mathrm{bps}$. The combined rate is $41.7\ \mathrm{tok/s}$, about $14\times$ the example text rate. **Step-Audio-AQAA** (`2506.08967`) retains two codebooks. **Step-Audio 2** (`2507.16632`) downsamples the encoder’s 25 Hz features to 12.5 Hz in an adapter before the LLM and supports tool calls. **StepAudio 3 Realtime** (`2609.14005`) supports full-duplex interaction and concurrent reasoning during speech. See Chapters 7 and 13 for Step-Audio-R1.

<a name="sec-6-2-3"></a>

### 6.2.3 Kimi-Audio: Hybrid Continuous+Discrete Inputs and Dual Parallel Output Heads

**Input quantization loss and shared-softmax competition**: Quantizing inputs drops ambient cues and sighs permanently, while sharing one softmax causes cross-modal competition. **Kimi-Audio** (`arXiv:2504.18425`, Qwen2.5-7B base, ~9.8B total) performs an asymmetric upgrade:

1. **Continuous + discrete input fusion**: Every $12.5\ \mathrm{Hz}$ frame sums a discrete semantic VQ embedding with a projected continuous Whisper vector, keeping both semantic alignment and ambient fidelity:
   $$\mathbf{x}_t^{\mathrm{in}} = \mathbf{E}_{\mathrm{sem}}\!\left(c_t^{\mathrm{sem}}\right) + \mathbf{W}_{\mathrm{ac}} \mathbf{h}_t^{\mathrm{Whisper}} \in \mathbb{R}^{d_{\mathrm{llm}}} \tag{6-15}$$
2. **Dual parallel output heads**: The top of the trunk splits into separate text ($\mathbf{W}_{\mathrm{txt}}$) and audio semantic ($\mathbf{W}_{\mathrm{aud}}$) heads advancing in lockstep (emitting `<PAD>` on text when silent), feeding a chunk-wise streaming flow-matching detokenizer.

The table below contrasts all three single-stream and quasi-single-stream architectures:

| Dimension | GLM-4-Voice (`2412.02612`) | Step-Audio (`2502.11946`) | Kimi-Audio (`2504.18425`) |
|---|---|---|---|
| **Backbone** | GLM-4-9B (1T-token CPT) | Step-1 130B | Qwen2.5-7B (~9.8B total) |
| **Input Acoustics** | 12.5 Hz single-cb VQ | 16.7 + 25 Hz dual-cb VQ | **12.5 Hz discrete + continuous Whisper** |
| **Audio Output Rate** | 12.5 Hz, $V=16384$, 175 bps | 41.7 tok/s, 467 bps (2:3) | 12.5 Hz discrete semantic tokens |
| **Output Heads** | Unified vocab (`13:26`) | Unified vocab (`2:3`) | **Split parallel text + audio heads** |
| **Strength / Limit** | Ultra-low bitrate; relies on vocoder | Strong singing; $14\times$ bloat | Unifies QA + chat; no native vision |

<a name="sec-6-2-4"></a>

### 6.2.4 Unified-Vocab Softmax Competition vs. Separate Parallel Heads: Derivation and Hand Example

Kimi-Audio's split heads cure one of multimodal training's sneakiest numerical bugs: **Unified-Vocabulary Softmax Partition-Function Competition**.

#### 1. Intuition and Hand Example (`E06-08`)

In a unified vocabulary, even when emitting text, the softmax denominator $Z_{\mathrm{uni}}$ sums exponentials over every audio token. Take target text token $y^* = 0$, text logits `[2.5, 1.0, 0.2, -0.5]`, and audio logits `[1.2, 0.8, 0.5, 0.1, -0.2, -0.6]`:

- **Separate parallel heads**: Only sums $Z_{\mathrm{txt}} \approx 16.728709$, giving $p_{\mathrm{sep}}(y^*) \approx 0.7282$ and $\mathcal{L}_{\mathrm{sep}} \approx \mathbf{0.3171\ \mathrm{nats}}$—completely immune to audio logit drift.
- **Unified vocab head**: Adding $Z_{\mathrm{aud}} \approx 9.667092$ leaks $36.62\%$ mass to audio and lifts loss to $\mathbf{0.7732\ \mathrm{nats}}$. If dense audio gradients push audio logits up $+2.0$, $Z_{\mathrm{aud}}$ multiplies by $e^2 \approx 7.39\times$, audio steals **$81.02\%$** mass, and text loss spikes to **$1.9791\ \mathrm{nats}$**!

#### 2. Zero-Skip Derivation and `z-loss` Stabilization

Writing $Z_{\mathrm{uni}} = Z_{\mathrm{txt}} + Z_{\mathrm{aud}}$ for text target $y^* \in \mathcal{V}_{\mathrm{txt}}$, the excess loss and cross-modal gradient leakage into audio logits are exact:

$$\begin{aligned}
\mathcal{L}_{\mathrm{uni}} - \mathcal{L}_{\mathrm{sep}}
&= \left(-\ell_{y^*} + \log(Z_{\mathrm{txt}} + Z_{\mathrm{aud}})\right) - \left(-\ell_{y^*} + \log Z_{\mathrm{txt}}\right) \\
&= \log\!\left(\frac{Z_{\mathrm{txt}} + Z_{\mathrm{aud}}}{Z_{\mathrm{txt}}}\right)
= -\log\!\left(1 - P_{\mathrm{leak}}^{\mathrm{aud}}\right), \qquad
P_{\mathrm{leak}}^{\mathrm{aud}} \triangleq \frac{Z_{\mathrm{aud}}}{Z_{\mathrm{txt}} + Z_{\mathrm{aud}}} \\
\frac{\partial \mathcal{L}_{\mathrm{uni}}}{\partial \ell_u}
&= \frac{e^{\ell_u}}{Z_{\mathrm{txt}} + Z_{\mathrm{aud}}} = P_{\mathrm{uni}}(u) > 0 \quad \forall\, u \in \mathcal{V}_{\mathrm{aud}}, \qquad
\sum_{u \in \mathcal{V}_{\mathrm{aud}}} \left|\frac{\partial \mathcal{L}_{\mathrm{uni}}}{\partial \ell_u}\right| = P_{\mathrm{leak}}^{\mathrm{aud}}
\end{aligned} \tag{6-16}$$

**Why did Chameleon (`2405.09818`) add `QK-Norm` and `z-loss`?** The former normalizes queries and keys inside attention. Adding $+50$ to every output logit leaves softmax probabilities unchanged but increases $\log Z_{\mathrm{uni}}$ by $50$. Probabilities alone cannot constrain this common shift. The **`z-loss`** term $\lambda_z \log^2 Z_{\mathrm{uni}}$ penalizes deviations from $0$ without enforcing equality. Separate heads allow text and speech to use independent normalization and sampling temperatures.

<a name="sec-6-2-5"></a>

### 6.2.5 Failure Boundary

> **Section Failure Boundary**: In a unified vocabulary, if the audio frame rate exceeds $4$ times the text token rate and text replay is scarce, compare text perplexity before and after training to check whether partition competition coincides with text degradation ("speech tax"). The multiplier describes the example rate gap. Ultra-low single codebooks (e.g., $175\ \mathrm{bps}$) fail on overlapping speech, music, and rich ambient scenes.

---

<a name="sec-6-3"></a>

## 6.3 Decoupled Thinker–Talker Dual Systems and 3D Time-Aligned RoPE (TMRoPE)

Section 6.2 exposed single-stream trade-offs: sharing one softmax invites the speech tax, yet classical cascades (ASR $\to$ LLM $\to$ TTS) strip tone, sarcasm, and ambient cues at the discrete text interface.

Two questions guide this section on **Thinker–Talker systems** and **time-aligned multimodal rotary position encoding (TMRoPE)**. Which cues from the user's voice reach the speech generator alongside the reply text? How does a model tell whether events in two streams with different sampling rates occurred together? Trace the feature paths for the first question and check the units of the time coordinates for the second.

<a name="sec-6-3-1"></a>

### 6.3.1 From Dual-Track Hidden Bridge to Direct Multimodal Conditioning: Why Thinker–Talker Is Not a Cascade

Given time-aligned multimodal context $\mathbf{Z}_{\mathrm{omni}}$, Thinker ($\theta_T$) autoregressively reasons and generates text just like a standard multimodal LLM:

$$\mathbf{h}_i^{\mathrm{think}} = \mathrm{Thinker}_{\theta_T}\!\left(\mathbf{Z}_{\mathrm{omni}},\, w_{<i}\right) \in \mathbb{R}^{d_T}, \qquad P_{\mathrm{think}}\!\left(w_i \;\middle|\; w_{<i}, \mathbf{Z}_{\mathrm{omni}}\right) = \operatorname{softmax}\!\left(\mathbf{W}_{\mathrm{txt}} \mathbf{h}_i^{\mathrm{think}}\right)_{w_i} \tag{6-17}$$

The decisive split from a cascade is **sub-textual acoustic conditioning**, which evolved cleanly across three generations. **Qwen2.5-Omni** (`arXiv:2503.20215`) feeds both Thinker's top **continuous hidden state $\mathbf{h}_i^{\mathrm{think}}$** and **discrete text embedding $\mathbf{E}_{\mathrm{txt}}(w_i)$** into Talker (Eq. 6-18).

The [Qwen3-Omni report, §§2.1 and 2.4](https://arxiv.org/html/2509.17765v1) separates text from audiovisual conditioning. Talker reads streamed text tokens $w_i$, text history and multimodal features $\mathbf{Z}_{\mathrm{mm}}$, dropping the dependency on Thinker's high-level text states. In [Qwen3.5-Omni, §§2.2–2.4](https://arxiv.org/html/2604.15804v1), $6.25\ \mathrm{Hz}$ describes the **AuT input encoder**, with $160\ \mathrm{ms}$ between temporal positions. ARIA separately schedules the interleaving of text and speech units at the output. We can represent the bridge as

$$\mathbf{c}_i = \phi_{\mathrm{bridge}}\!\left(\mathbf{h}_i^{\mathrm{think}}\ \text{or}\ \mathbf{Z}_{\mathrm{mm}},\, \mathbf{E}_{\mathrm{txt}}(w_i)\right) \in \mathbb{R}^{d_S} \tag{6-18}$$

Instantiating Eq. (6-18) as a convex linear bridge $\mathbf{c}_i = \alpha \mathbf{W}_h \mathbf{h}_i^{\mathrm{think}} + (1 - \alpha)\mathbf{W}_e \mathbf{E}_{\mathrm{txt}}(w_i)$ with mixing weight $\alpha \in [0, 1]$ (where $\mathbf{W}_h, \mathbf{W}_e$ project into $\mathbb{R}^{d_S}$, or identity when dimensions match), `E06-09` illustrates the stakes. Two replies share identical wording `"Great job"` ($\mathbf{e}_{\mathrm{same}}$), yet sincere vs. sarcastic Thinker states $\mathbf{h}_1 = [0.8, 0.6, 0.4, 0.2]^\top$ and $\mathbf{h}_2 = [-0.8, -0.6, 0.4, 0.2]^\top$ sit distance $2.0$ apart. Setting $\alpha = 0$ (hard text cascade) collapses Talker separation to **`0.0`**, wiping out sarcasm; enabling the continuous bridge ($\alpha = 0.5$) preserves a crisp **`1.0`** affect separation.

Hold the words fixed and mask $\mathbf{Z}_{\mathrm{mm}}$ to test whether Talker uses prosodic cues. [Qwen3-Omni](https://arxiv.org/html/2509.17765v1) permits edits to the reply before synthesis while retaining audiovisual conditioning. Removing the high-level text path $\mathbf{h}_i^{\mathrm{think}}$ leaves a separate question about gradients. To infer $\nabla_{\theta_T}\mathcal{L}_{\mathrm{talk}} = \mathbf{0}$ from the architecture, check that every differentiable path from speech loss to Thinker parameters is blocked. Test text retention separately on matched tasks.

**Formalizing the streaming cursor $\pi(t)$**: Let $\pi:\{1,\dots,T_a\} \to \{1,\dots,L_y\}$ be the monotonic non-decreasing cursor mapping each acoustic frame $t$ to the latest text condition available to Talker ($1 \le \pi(1) \le \dots \le \pi(T_a) \le L_y$). Assume playback consumes about $3\text{–}4$ text tokens/s vs. $12.5\ \mathrm{Hz}$ audio, $\pi(t)$ advances by $1$ roughly every $3\text{–}4$ frames. Thinker may generate text faster than playback consumes it. Talker attends strictly causally to arrived conditions $\mathbf{c}_{\le \pi(t)}$ to predict `CB0` (Qwen3-Omni 0-based $a_{t,0}$), while a lightweight 5-layer **MTP sub-net** fills residuals `CB1..15` inside the frame—a direct descendant of §6.1.3's Moshi Depth Transformer:

$$P_{\mathrm{talk}}\!\left(\mathbf{a}_{1:T_a} \;\middle|\; \mathbf{c}_{1:L_y}\right) = \prod_{t=1}^{T_a} \underbrace{P_{\theta_S}\!\left(a_{t,0} \;\middle|\; \mathbf{a}_{<t},\, \mathbf{c}_{\le \pi(t)}\right)}_{\mathrm{Talker\ AR:\ CB\ 0}} \cdot \underbrace{\prod_{q=1}^{Q-1} P_{\theta_{\mathrm{MTP}}}\!\left(a_{t,q} \;\middle|\; \mathbf{h}_t^{\mathrm{talk}},\, a_{t,<q}\right)}_{\mathrm{MTP:\ residual\ CBs\ }1\dots Q-1} \tag{6-19}$$

![Figure 102: Qwen3-Omni sparse MoE Thinker-Talker omni architecture with discrete text plus direct bottom multimodal conditioning](../figures_en/fig102_concept_thinker_talker_qwen3.png)

**Three Steps to Read Figure 102**:

1. **Follow the three left-hand front-ends**: ①a Audio enters **AuT (~0.6B)** ($8\times$ Conv2D $\to 12.5\ \mathrm{Hz}$), ①b Vision uses the **Qwen3-VL vision encoder (~543M)** initialized from SigLIP2-So400m (replacing Qwen2.5-Omni's Qwen-ViT), and ①c Text uses diagonal BPE coordinates; all three merge through ② **interleaved TM-RoPE `[24, 20, 20]` · `80 ms`** (dropping fixed 2 s chunking) into ③ **Thinker (30.5B-A3.3B Sparse MoE, 128 experts Top-8)**, which can emit text directly.
2. **Inspect Qwen3-Omni's decoupled bridge**: Upper dashed blue passes **only discrete text tokens $w_i$** from Thinker (severing Qwen2.5-Omni's top text hidden-state link), while lower solid green routes **bottom multimodal audio-visual features $\mathbf{Z}_{\mathrm{mm}}$** directly into Talker for prosody and acoustic grounding. These arrows show data flow. Check the gradient paths separately.
3. **Trace the right-hand speech pipeline**: ④ **Talker (3B-A0.3B MoE)** predicts `CB0` at $12.5\ \mathrm{Hz}$ $\to$ ⑤ **5L Light MTP (~80M)** fills `CB1..15` in 15 micro-steps ($2.2\ \mathrm{kbps}$) $\to$ ⑥ **Code2Wav (~200M causal conv)** upsamples $1{,}920\times$ with zero lookahead to 24 kHz. [Table 2](https://arxiv.org/html/2509.17765v1#S2.T2) estimates a cold-start audio first packet in milliseconds at `72 + 88 + 57 + 14 + 3 = 234` for one stream and `728 ms` for four concurrent streams. Client playout buffering is separate.

Alongside progressively aligned **VITA-1.5** (`2501.01957`), **Ola** (`2502.04328`), and **OpenOmni** (`2501.04561`), open Thinker–Talker variants cluster into three patterns:

| Open-Source Variant Pattern | Representative Models & Licenses | Key Differentiator |
|---|---|---|
| **Freezing the backbone by stage** | **Freeze-Omni** (`2411.00774`), **LLaMA-Omni 2** (`2505.02625`) | LLaMA-Omni 2 trains the language backbone in I(a) and freezes it ($\nabla_{\theta_T}\mathcal{L}=\mathbf{0}$) in Stage II while fitting streaming speech components |
| **Dual-res & long-audio split** | **Fun-Audio-Chat** (`2512.20156`, Apache-2.0), **MGM-Omni** (`2509.25131`) | The former uses two speech rates. The latter reports understanding over one hour of input and generating over ten minutes of speech |
| **Compact on-device duplex** | **MiniCPM-o 4.5** (`2604.27393`, 9B) | SigLIP 2 + Qwen3-8B + CosyVoice2 head for edge full-duplex |

Note: **MiniCPM-o 2.6** (8B: SigLIP-400M + Qwen2.5-7B + ChatTTS) and **4.5** (9B) are distinct generations; keep them separate when selecting weights (Omni-Flow duplex in Chapter 9).

<a name="sec-6-3-2"></a>

### 6.3.2 3D Time-Aligned Multimodal RoPE (TMRoPE): From Qwen2.5 `40 ms` to Qwen3 `80 ms` Interleaved Clocks

When Thinker ingests text, audio, and video together, standard 1D RoPE hits a **physical time-misalignment wall**.

#### 1. Physical Intuition and 4-Second Hand Example (`E06-11`, Qwen2.5-Omni `40 ms` Baseline)

Standard 1D RoPE rotates strictly by sequence index $m = 0, 1, 2, \dots$. Yet $2\ \mathrm{s}$ of $25\ \mathrm{Hz}$ audio takes only $50$ tokens, while $2\ \mathrm{fps}$, $16\times 16$ video takes $4 \times 256 = 1{,}024$ tokens! In Qwen2.5-Omni's $4\ \mathrm{s}$ stream split into two $2\ \mathrm{s}$ chunks (1,024 video followed by 50 audio per chunk), check wall-clock instant $t_{\mathrm{c}} = 1.0\ \mathrm{s}$:

- **1D RoPE view**: Video frame 2's top-left patch lands at index **`#512`**, while co-occurring audio token 25 lands at **`#1049`** ($1024 + 25$)—ripping simultaneous sight and sound **`537` tokens apart** (`1,024` apart at $t_{\mathrm{c}} = 0$)!
- **3D TMRoPE evolution**: **Qwen2.5-Omni** (`2503.20215`, contiguous `[16, 24, 24]`) locks time onto a **`40 ms` clock** $p_t = \lfloor t_{\mathrm{c}} / 40\ \mathrm{ms} \rfloor$ (`p_t = 25` for both at $t_{\mathrm{c}} = 1.0\ \mathrm{s}$, skew `0`); **Qwen3-Omni** (`2509.17765` §2.2–2.3) upgrades to **frequency-interleaved `[24, 20, 20]`** at **`80 ms` per temporal unit** (matching $12.5\ \mathrm{Hz}$ AuT 1:1 without fixed $2\ \mathrm{s}$ chunks); and **Qwen3.5-Omni** (`2604.15804`) steps down to $6.25\ \mathrm{Hz}$ (**`160 ms`**).

#### 2. Tiny 4D Rotation Check and `[16, 24, 24]` Split Derivation

Check a tiny 4D vector $\mathbf{q} = [1, 0, 1, 0]^\top$ split into 2D time + 2D space with frequencies $\theta_t = \frac{\pi}{2}, \theta_h = \frac{\pi}{4}$ at $\mathbf{p} = (p_t=1, p_h=2)$: the first pair rotates by $p_t \theta_t = 90^\circ$ ($[1,0] \to [0,1]$) and the second pair independently rotates by $p_h \theta_h = 90^\circ$ ($[1,0] \to [0,1]$), with zero cross-talk!

Scaling to $d_h = 128$ ($64$ rotation pairs, $\theta_j = B_{\mathrm{rope}}^{-2j/d_h}$), `mrope_section = [16, 24, 24]` splits 16 time pairs (32 dims), 24 height pairs (48 dims), and 24 width pairs (48 dims):

$$\mathbf{R}_{\Theta}(\mathbf{p}) = \operatorname{diag}\!\Big(\underbrace{\mathbf{R}_{\Theta^{(t)}}(p_t)}_{32\ \mathrm{dims}},\; \underbrace{\mathbf{R}_{\Theta^{(h)}}(p_h)}_{48\ \mathrm{dims}},\; \underbrace{\mathbf{R}_{\Theta^{(w)}}(p_w)}_{48\ \mathrm{dims}}\Big) \in \mathbb{R}^{128 \times 128} \tag{6-20}$$

All modalities assign 3D coordinates on the shared `40 ms` clock (preceding offset $p_0$):

$$\begin{aligned}
\mathbf{p}_{\mathrm{txt}}(n) &= (n,\; n,\; n), \\
\mathbf{p}_{\mathrm{aud}}(t_{\mathrm{c}}) &= \big(p_t(t_{\mathrm{c}}),\; p_t(t_{\mathrm{c}}),\; p_t(t_{\mathrm{c}})\big), \qquad p_t(t_{\mathrm{c}}) = \left\lfloor \frac{t_{\mathrm{c}}}{\Delta t_{\mathrm{tick}}} \right\rfloor + p_0, \\
\mathbf{p}_{\mathrm{vid}}(t_{\mathrm{c}}, r, c) &= \big(p_t(t_{\mathrm{c}}),\; r,\; c\big)
\end{aligned} \tag{6-21}$$

> **Essential Q&A: Audio has no height or width—why assign diagonal `(p_t, p_t, p_t)` instead of `(p_t, 0, 0)`?**
>
> Setting `(p_t, 0, 0)` zeroes the 48 spatial pairs, wasting **75%** of rotational capacity and degrading long-audio positional resolution. Tracing the 3D diagonal `(p_t, p_t, p_t)` wins twice: (1) pure audio reduces identically to **full-capacity 1D RoPE**, inheriting pretrained long-context geometry; (2) dot products against video `(p_t, r, c)` still achieve exact $\Delta p_t = 0$ across the **16 highest-frequency temporal pairs** governing lip-sync!

Applying $\mathbf{R}_2(\phi)^\top \mathbf{R}_2(\psi) = \mathbf{R}_2(\psi - \phi)$ proves exact 1D reduction and 3D shift invariance (`E06-10` shift error $7.1 \times 10^{-15}$):

$$\begin{aligned}
\left\langle \mathbf{R}_{\Theta}(\mathbf{p}_q)\mathbf{q},\; \mathbf{R}_{\Theta}(\mathbf{p}_k)\mathbf{k} \right\rangle
&= \mathbf{q}^\top \mathbf{R}_{\Theta}(\mathbf{p}_q)^\top \mathbf{R}_{\Theta}(\mathbf{p}_k) \mathbf{k} \\
&= \sum_{a \in \{t,h,w\}} \left(\mathbf{q}^{(a)}\right)^\top \mathbf{R}_{\Theta^{(a)}}(p_{q,a})^\top \mathbf{R}_{\Theta^{(a)}}(p_{k,a}) \mathbf{k}^{(a)} \\
&= \sum_{a \in \{t,h,w\}} \left(\mathbf{q}^{(a)}\right)^\top \mathbf{R}_{\Theta^{(a)}}\!\left(p_{k,a} - p_{q,a}\right) \mathbf{k}^{(a)}
\end{aligned} \tag{6-22}$$

A concrete wavelength calculation explains why Qwen3-Omni moved from contiguous `[16, 24, 24]` to interleaved `[24, 20, 20]`. At $B_{\mathrm{rope}} = 10{,}000$ and $d_h = 128$ (Figure 21(b)), contiguous `[16, 24, 24]` confines time to the highest-frequency pairs $j = 0\dots 15$. Its slowest temporal pair $j = 15$ has $\theta_{15} = 10{,}000^{-30/128} \approx 0.1155\ \mathrm{rad/tick}$, yielding a maximum wavelength of just $\lambda_{15} = 2\pi / \theta_{15} \approx \mathbf{54.4\ \mathrm{ticks}}$—only **$2.18\ \mathrm{s}$** at `40 ms/tick` before wrapping cyclically. Interleaved `[24, 20, 20]` spreads 24 temporal pairs all the way to the low-frequency tail ($j \approx 60\text{–}63$, $\lambda_j > 3.5 \times 10^4\ \mathrm{ticks}$ even at $B_{\mathrm{rope}}=10^4$, spanning over $47\ \mathrm{min}$ at `80 ms/tick`), uniting millisecond lip-sync with long-context order.

Meanwhile, Eq. (6-21)'s causal floor rule creates a one-sided discretization error $t_{\mathrm{c}} - \lfloor t_{\mathrm{c}} / \Delta t_{\mathrm{tick}} \rfloor \Delta t_{\mathrm{tick}} \in [0, \Delta t_{\mathrm{tick}})$, bounded strictly in **$[0, 40)\ \mathrm{ms}$** on Qwen2.5-Omni's `40 ms` clock. Under broadcast standards **ITU-R BT.1359-1** ($[-125, +45]\ \mathrm{ms}$) and **EBU R37** (close-up window $[-60, +40]\ \mathrm{ms}$, audio-lead positive $\Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$; Chapters 8 and 19), `40 ms` matches the $+40\ \mathrm{ms}$ edge in magnitude; still, this bounds positional discretization only, and true end-to-end AV offset requires direct measurement. Qwen3-Omni's `80 ms` tick locks 1:1 onto $12.5\ \mathrm{Hz}$ AuT frames ($\Delta p_t = 1$). Open **[Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en)** to toggle live between the `Qwen2.5-Omni (40 ms)` and `Qwen3-Omni (80 ms)` presets!

![Figure 21: Qwen2.5-Omni baseline four-track 40 ms wall-clock alignment in 3D TMRoPE and mrope_section 16-24-24 rotational wavelength spectrum](../figures_en/fig21_ch04_tmrope_40ms_timeline.png)

**Three Steps to Read Figure 21 (Qwen2.5-Omni `40 ms` Baseline vs. Qwen3 `80 ms`)**:

1. **Trace all four tracks on the `40 ms` baseline clock in panel (a)**: $p_t \in [0, 100)$ spans $0\text{–}4.0\ \mathrm{s}$ across Qwen2.5-Omni's two $2\ \mathrm{s}$ chunks, stepping $25\ \mathrm{Hz}$ audio by $\Delta p_t = 1$ and $12.5\ \mathrm{Hz}$ reference audio by $\Delta p_t = 2$ (simplifying to $\Delta p_t = 1$ without $2\ \mathrm{s}$ chunks under Qwen3-Omni's native `80 ms` clock). Note on half-ticks: for $2\ \mathrm{fps}$ frames at $1.5\ \mathrm{s}$ ($37.5$ ticks) and $3.5\ \mathrm{s}$ ($87.5$ ticks), Eq. (6-21)'s causal `floor` yields `37/87`, whereas Figure 21(a) plots IEEE nearest-tick round-to-even at `38/88`.
2. **Inspect the log wavelength curve in panel (b)**: In Qwen2.5-Omni's contiguous `[16, 24, 24]` split, the first 16 pairs (red, time $T$) claim the highest frequencies while pairs 16–63 cover spatial $H, W$; Qwen3-Omni interleaves `[24, 20, 20]` across all frequencies so time gains long-context extrapolation too.
3. **Pair with Figure 103(b)'s bottom strip**: Figure 21(a) displays aligned 40 ms ticks, while Figure 103(b) contrasts $t = 1.0\ \mathrm{s}$ under 1D indexing (`#512` vs. `#1049`, `537`-token gap) against physical-clock alignment ($\Delta p_t = 0$).

![Figure 103: 3D TMRoPE coordinate cube, 2-second chunk interleaving protocol, and 1D sequence-index misalignment contrast](../figures_en/fig103_concept_tmrope_3d_cube.png)

**Three Steps to Read Figure 103**:

1. **Read the 3D cube in panel (a)**: Text $(n,n,n)$ and audio $(p_t,p_t,p_t)$ march along the same purple diagonal, while video frames `#1` $(p_t=1)$ and `#2` $(p_t=4)$ form 2D planes slicing perpendicularly across time.
2. **Read panel (b)'s top and middle bands**: The top band confirms the 128D head splits `32 + 48 + 48`; the middle band illustrates the streaming `2 s` interleave protocol sharing $p_t \in [0, 50)$ across paired audio-video blocks.
3. **Check the yellow callout at bottom right**: Shows how $t = 1.0\ \mathrm{s}$'s `537`-token 1D gap snaps instantly to $\Delta p_t = 0$ on the `40 ms` clock.

<a name="sec-6-3-3"></a>

### 6.3.3 Dual-System KV Cache Memory Budget: Thinker + Talker + Streaming Encoder

Decoupling eliminates the speech tax, yet serving engines must hold three states simultaneously. In BF16 ($b = 2\ \mathrm{B}$, binary $\mathrm{MiB} = 2^{20}\ \mathrm{B}$, $\mathrm{GiB} = 2^{30}\ \mathrm{B}$), total single-session bytes are:

$$M_{\mathrm{KV}}^{\mathrm{omni}} = \underbrace{2 L_T B H_{\mathrm{kv}}^{(T)} S_{\mathrm{think}} d_h^{(T)} b}_{\mathrm{Thinker\ KV}} + \underbrace{2 L_S B H_{\mathrm{kv}}^{(S)} S_{\mathrm{talk}} d_h^{(S)} b}_{\mathrm{Talker\ KV}} + \underbrace{2 L_E B H_{\mathrm{kv}}^{(E)} S_{\mathrm{win}} d_h^{(E)} b}_{\mathrm{Encoder\ window\ KV,\ }O(1)} \tag{6-23}$$

Evaluating Eq. (6-23) factor by factor for a $B = 1$, BF16 ($b = 2\ \mathrm{B}$) Qwen3-Omni-scale layout: Thinker ($48\mathrm{L}, H_{\mathrm{kv}}=4, d_h=128$) costs $2\ (\mathrm{K/V}) \times 48 \times 4 \times 128 \times 2\ \mathrm{B} = 98{,}304\ \mathrm{B} = \mathbf{96\ \mathrm{KiB/tok}}$. Consuming $12.5\ \mathrm{Hz}$ audio plus $3.5\ \mathrm{Hz}$ text ($16\ \mathrm{tok/s}$) accumulates $960\ \mathrm{tok/min}$, or $960 \times 96\ \mathrm{KiB} = \mathbf{90.00\ \mathrm{MiB/min}}$.

Talker ($24\mathrm{L}, H_{\mathrm{kv}}=4, d_h=128$) has half the layers ($48\ \mathrm{KiB/tok}$); in two-way dialogue the assistant speaks at roughly a **$50\%$ duty cycle**, averaging $0.5 \times 16 = \mathbf{8\ \mathrm{tok/s}}$ ($480\ \mathrm{tok/min} \Rightarrow \mathbf{22.50\ \mathrm{MiB/min}}$). The AuT encoder ($32\mathrm{L}, H_{\mathrm{kv}}=16, d_h=80$) costs $160\ \mathrm{KiB/frame}$ but caps at its $8\ \mathrm{s}$ sliding window ($100$ frames), locking at $16{,}000\ \mathrm{KiB} = 15.625\ \mathrm{MiB}$ (shown rounded to `15.62 MiB`). `E06-12` yields:

| Single-Session Duration ($B=1$) | Thinker Seq / VRAM | Talker Seq / VRAM | Encoder Window / VRAM | 3-Subsystem Total | Thinker Share |
|---|---|---|---|---|---|
| **1 min (60 s)** | 960 / 90.00 MiB | 480 / 22.50 MiB | 100 / 15.62 MiB | **128.12 MiB** | 70.24% |
| **10 min (600 s)** | 9,600 / 900.00 MiB | 4,800 / 225.00 MiB | 100 / 15.62 MiB | **1,140.62 MiB (1.11 GiB)** | 78.90% |
| **60 min (3600 s)** | 57,600 / 5.2734 GiB | 28,800 / 1.3184 GiB | 100 / 15.62 MiB | **6.6071 GiB** | 79.82% |

**Video-stream warning**: The table covers audio alone! Adding $2\ \mathrm{fps}$ video (64 visual tokens/frame $\Rightarrow +128\ \mathrm{tok/s}$) jumps Thinker from $16$ to $144\ \mathrm{tok/s}$ (an exact **$9\times$** surge), inflating 10-minute Thinker KV to $9 \times 900 = 8{,}100\ \mathrm{MiB}$; adding Talker ($225\ \mathrm{MiB}$) and the encoder ($15.625\ \mathrm{MiB}$) totals $8{,}340.625\ \mathrm{MiB} \approx \mathbf{8.15\ \mathrm{GiB}}$ (overflowing a 24 GiB GPU at 8 concurrent streams). That directly motivates §6.4.3's **3:1 Gated DeltaNet hybrid linear attention** (Figures 152 and 22).

<a name="sec-6-3-4"></a>

### 6.3.4 Failure Boundary

> **Section Failure Boundary**: Decoupled Thinker–Talker systems suffer from **acoustic-feedback blindness**—unless Talker's actual cut-off point on user barge-in is written back into Thinker history, the brain will not know which word it finished speaking; likewise, a fixed `40 ms` clock cannot resolve sub-frame plosive transients.

---

<a name="sec-6-4"></a>

## 6.4 Open-Source Omni Flagships: Qwen2.5/3/3.5/3.8-Omni, MiMo-Audio, and Gemma 4

Open omni-modal backbones shifted decisively from dense Transformers to **Sparse Mixture-of-Experts (Sparse MoE)** and **hybrid linear attention**—decoupling tens-to-hundreds-of-billions knowledge capacity from sub-100 ms streaming decode bandwidth.

> **Prerequisite Micro-Bridge: Sparse Top-$k$ MoE and Gated DeltaNet Intuition**. **Sparse MoE** replaces one dense FFN with $E$ smaller experts, waking only the top-$k$ per token via a lightweight router while auxiliary load balancing prevents collapse. **Gated DeltaNet** compresses history into a fixed matrix $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ with decay gate $\alpha_t$ and targeted overwrite step $\beta_t$, cutting long-audio KV memory by ~75% in a `3:1` hybrid with full Softmax GQA.

<a name="sec-6-4-1"></a>

### 6.4.1 Sparse Top-$k$ MoE Router: Formulation, Load Balancing, and Active-Parameter Arithmetic

#### 1. Tiny 4-Expert Top-2 Walkthrough and Three-Matrix SwiGLU Intuition

Take a layer with $E = 4$ experts activating Top-2, where one token's router softmax outputs $\mathbf{p} = [0.50, 0.30, 0.15, 0.05]$:

- **Pick Top-2**: Wake experts 0 ($0.50$) and 1 ($0.30$); experts 2 and 3 stay idle at zero FLOPs;
- **Renormalize locally**: $\tilde{g}_0 = \frac{0.50}{0.50 + 0.30} = 0.625$ and $\tilde{g}_1 = \frac{0.30}{0.80} = 0.375$ (summing strictly to $1.0$);
- **Weighted sum**: $\mathbf{y} = 0.625\,\mathrm{FFN}_0(\mathbf{x}) + 0.375\,\mathrm{FFN}_1(\mathbf{x})$.

Modern experts use **SwiGLU** $\mathrm{FFN}(\mathbf{x}) = \mathbf{W}_{\mathrm{down}}\!\left(\mathrm{SiLU}(\mathbf{W}_{\mathrm{gate}}\mathbf{x}) \odot (\mathbf{W}_{\mathrm{up}}\mathbf{x})\right)$—with **three matrices** (Gate, Up, Down), one expert holds exact **$3 \times d \times d_{\mathrm{ff}}$** parameters ($4.72\ \mathrm{M}$ in `E06-14`).

In `E06-13`, each of eight tokens picks one expert. If each of the eight experts receives one token, the auxiliary loss is $1$. If all tokens pick expert 0, let $P_0$ denote its mean routing probability before local renormalization. Then $\mathcal{L}_{\mathrm{aux}}=8P_0$. For example, $P_0=0.20$ gives a loss of $1.60$. The loss approaches $8$ only as $P_0\to1$.

#### 2. Exact Routing Formulation and Sparse FFN Speedup

For token $\mathbf{x}_i \in \mathbb{R}^d$, compute $\mathbf{p}_i = \operatorname{softmax}(\mathbf{W}_r \mathbf{x}_i)$, pick top-$k$ set $\mathcal{S}_k(\mathbf{x}_i)$, renormalize, and sum:

$$\tilde{g}_{i,e} = \frac{p_{i,e}}{\sum_{j \in \mathcal{S}_k(\mathbf{x}_i)} p_{i,j}} \quad (e \in \mathcal{S}_k(\mathbf{x}_i)), \qquad \mathbf{y}_i = \sum_{e \in \mathcal{S}_k(\mathbf{x}_i)} \tilde{g}_{i,e}\,\mathrm{FFN}_e(\mathbf{x}_i) \tag{6-24}$$

Over $N$ tokens, dispatch fraction $f_e$ and mean routing probability $P_e$ form the Switch/GShard auxiliary load-balancing loss:

$$\begin{aligned}
f_e &= \frac{1}{k N}\sum_{i=1}^{N}\mathbb{I}\!\left[e \in \mathcal{S}_k(\mathbf{x}_i)\right], \qquad
P_e = \frac{1}{N}\sum_{i=1}^{N} p_{i,e}, \qquad
\sum_{e=1}^{E} f_e = \sum_{e=1}^{E} P_e = 1, \\
\mathcal{L}_{\mathrm{aux}} &= E \sum_{e=1}^{E} f_e P_e
\end{aligned} \tag{6-25}$$

Uniform dispatch gives a reference value of 1. Each expert is selected at most once per token, so $f_e\le 1/k$ and $\mathcal{L}_{\mathrm{aux}}\le(E/k)\sum_eP_e=E/k$. For $k=1$, concentrating all probability on one expert approaches $E$.

The identity $\mathbf f^\top\mathbf P=\|\mathbf f\|_2^2$ holds exactly when $\mathbf f^\top(\mathbf P-\mathbf f)=0$. Under that condition, Cauchy–Schwarz gives $E\|\mathbf f\|_2^2\ge(\sum_e f_e)^2=1$. Equality of the two vectors is sufficient. In general, a frequently selected expert can win by a small margin and have low average probability. See E06-13 for a value below 1.

Holding the dispatch fixed, write $z_{i,j}$ for router logits. Substituting $\partial p_{i,e}/\partial z_{i,j}=p_{i,e}(\mathbb I[e=j]-p_{i,j})$ into Eq. (6-25) gives $\partial\mathcal L_{\mathrm{aux}}/\partial z_{i,j}=(E/N)p_{i,j}(f_j-\sum_e f_e p_{i,e})$. At a routing tie the selected set may change. Without shared experts, the ideal FFN compute ratio is

$$\rho_{\mathrm{FFN}} = \frac{k}{E}, \qquad \mathrm{Speedup}_{\mathrm{FFN}} = \frac{E}{k} \tag{6-26}$$

For **Qwen3-Omni Thinker** (48 layers, $d=2048, E=128$, Top-8, $d_{\mathrm{ff}}=768$, `E06-14`), this yields **$30.53\ \mathrm{B}$** total and **$3.35\ \mathrm{B}$** active parameters ($1/16$ FFN sparsity), closely matching official figures. Autoregressive decoding requires roughly **$2 N_{\mathrm{active}}$ FLOPs per token** for linear projections, tying step latency to active rather than total weights. By **Amdahl's law**, however, ~`1.54 B` attention, router, and untied embedding parameters stay dense, so end-to-end active share is $3.35 / 30.53 \approx \mathbf{10.97\%}$ (~$9.1\times$ overall reduction rather than the $16\times$ FFN-only ceiling).

<a name="sec-6-4-2"></a>

### 6.4.2 Qwen2.5-Omni to Qwen3-Omni: Two Generations Breaking Three Engineering Bottlenecks

Upgrading from **Qwen2.5-Omni** (`2503.20215`, 7B dense Apache-2.0; note 3B is non-commercial) to **Qwen3-Omni** (`2509.17765`, full Apache-2.0, **`234 ms`** theoretical cold-start TTFA) systematically cleared three real-time bottlenecks:

1. **Bottleneck 1 (Whisper 30 s padding & ASR bias) $\to$ Native 12.5 Hz AuT (~0.6B)**: Pretrained from scratch on 20M hours of mixed audio, $8\times$ Conv2D emits $12.5\ \mathrm{Hz}$. [Section 2.2](https://arxiv.org/html/2509.17765v1#S2.SS2) gives $1\text{–}8\ \mathrm{s}$ dynamic attention windows. The separate figure of over 40 minutes describes audio input duration.
2. **Bottleneck 2 (Dense decode bandwidth) $\to$ All-MoE Thinker (30.5B-A3.3B) + Talker (3B-A0.3B) + 5L MTP**: Note for VRAM budgeting that `30.5B` counts Thinker alone; the full `Instruct` bundle (Thinker + Talker + AuT + ViT + MTP + Code2Wav) totals **`~35.3B`** (`65.75 GiB` in BF16).
3. **Bottleneck 3 (Sliding DiT 48-token wait & 10-step ODE) $\to$ Causal Code2Wav (~200M)**: Replaces Qwen2.5-Omni's 22-layer sliding DiT with a single-pass zero-lookahead causal conv upsampler straight to 24 kHz (see [Chapter 3 §3.5.4](03_neural-codecs-tokenizers.md#sec-3-5-4) for the authoritative causal vocoder upsampling and streaming latency breakdown):
   $$U_{\mathrm{total}} = (8 \times 5 \times 4 \times 3) \times (2 \times 2) = 480 \times 4 = 1{,}920 \implies 12.5\ \mathrm{Hz} \times 1{,}920 = 24{,}000\ \mathrm{Hz} \tag{6-27}$$

| Dimension | Qwen2.5-Omni (`2503.20215`) | Qwen3-Omni (`2509.17765`) | Qwen3.5-Omni (`2604.15804`) | Qwen3.8-Omni-Flash (`2609.25611`) |
|---|---|---|---|---|
| **Weights / License** | 7B Apache-2.0 / 3B NC | Open (Apache-2.0) | Closed API (public report) | Closed API (open Harness) |
| **Parameter Scale** | 7B dense (~11B bundle) | 30.5B-A3.3B (~35.3B full) | Hybrid MoE, full count unspecified | Qwen3.8-Next backbone, full count unspecified |
| **AV Front-Ends** | Whisper(25Hz) + Qwen-ViT | AuT(12.5Hz) + **Qwen3-VL vision encoder (~543M)** | 4×Conv2D **6.25 Hz(160ms)** | Native multi-ch spatial AV |
| **Backbone & Clock** | Full GQA · 40ms `[16,24,24]` | MoE · **80ms interl. `[24,20,20]`** | Hybrid attention · 160 ms | Gated DeltaNet + sparse attention |
| **Bridge & Vocoder** | Hidden+text $\to$ DiT+BigVGAN | **Text+MM only** $\to$ **Code2Wav** | Single-stream **ARIA** | Low-latency + agentic plan |
| **Post-Training RL** | SFT / RLHF | **GSPO sequence RL** (Ch. 13) | GSPO-family RL | Multimodal agentic RL |

<a name="sec-6-4-3"></a>

### 6.4.3 `[★★ Advanced]` Qwen3.5-Omni and Qwen3.8-Omni-Flash: 3:1 Gated DeltaNet Hybrid Attention and ARIA

> **Count input positions before budgeting cache.** [Qwen3.5-Omni](https://arxiv.org/html/2604.15804v1#S2) reports a 256K context and audio understanding beyond 10 hours. At 6.25 Hz, 10 hours already consume 225,000 temporal positions. Timestamps, video and text also take space. [Qwen3.8-Omni-Flash](https://arxiv.org/html/2609.25611v1#S2.SS1) used 256K during pretraining and extended the window to 1M after post-training. The 3:1 layer ratio below illustrates a memory calculation. Budget each deployment from its own configuration.

#### 1. One-Line Associativity Trick and Gated DeltaNet In-Place Overwrite

**How does attention shrink into a constant $O(1)$ matrix?** Drop the Softmax exponential and apply matrix-multiplication **associativity**:

$$\mathbf{o}_t = \sum_{\tau \le t} \mathbf{v}_\tau (\mathbf{k}_\tau^\top \mathbf{q}_t) = \left(\sum_{\tau \le t} \mathbf{v}_\tau \mathbf{k}_\tau^\top\right)\mathbf{q}_t = \mathbf{S}_t \mathbf{q}_t \tag{6-27a}$$

With the associativity regrouping in Eq. (6-27a), computing $\mathbf{k}^\top \mathbf{q}$ first forces storing all past KV pairs ($O(S)$ memory blow-up); accumulating $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ instead locks memory at constant $O(d^2)$!

Plain additive updates $\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t\mathbf{k}_t^\top$ accumulate both old and new values when writing repeatedly to the same key. **Gated DeltaNet** (`2412.06464`) applies global decay $\alpha_t$ and controls the update along the current key with $\beta_t$. We include both endpoints of $[0,1]$ in the examples. Inference stores $O(d_k d_v)$ state per head.

$$\mathbf{S}_t = \mathbf{S}_{t-1}\!\Big(\alpha_t\big(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\big)\Big) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top, \qquad \mathbf{o}_t = \mathbf{S}_t \mathbf{q}_t \tag{6-28}$$

Expanding gives global decay, erasure along the key, and a new write. If $\mathbf{k}_t^\top\mathbf{k}_\perp=0$, multiplying the last two terms on the right by $\mathbf{k}_\perp$ gives zero. Thus $\mathbf{S}_t\mathbf{k}_\perp=\alpha_t\mathbf{S}_{t-1}\mathbf{k}_\perp$ still reflects global decay. Now read along the current key:

$$\begin{aligned}
\mathbf{S}_t
&= \underbrace{\alpha_t \mathbf{S}_{t-1}}_{\mathrm{global\ decay}} - \underbrace{\alpha_t \beta_t (\mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top}_{\mathrm{erase\ old\ value\ along\ }\mathbf{k}_t} + \underbrace{\beta_t \mathbf{v}_t \mathbf{k}_t^\top}_{\mathrm{write\ new\ value}}, \\
\mathbf{S}_t \mathbf{k}_t
&= \alpha_t (\mathbf{S}_{t-1}\mathbf{k}_t)\!\left(1 - \beta_t \|\mathbf{k}_t\|_2^2\right) + \beta_t \|\mathbf{k}_t\|_2^2\,\mathbf{v}_t
\;\xrightarrow{\|\mathbf{k}_t\|_2=1,\; \alpha_t=\beta_t=1}\; \mathbf{v}_t
\end{aligned} \tag{6-29}$$

For a unit key, the old value has coefficient $\alpha_t(1-\beta_t)$. In part 1 of `E06-16`, $\alpha_t=0.9$ and $\beta_t=0.7$ give weights $0.27$ on the old value and $0.7$ on the new one. In part 2, $\alpha_t=\beta_t=1$ eliminates the old value and reduces the additive readout error of `3.7749` to $1.1\times10^{-16}$.

**2D $2\times 2$ Rank-1 "Directional Blackboard Eraser" Worked Example (bridging Fig. 152b)**: Picture $\mathbf{S}_{t-1} \in \mathbb{R}^{2\times 2}$ as a two-column blackboard where unit key $\mathbf{e}_1 = [1, 0]^\top$ owns column 1 and orthogonal unit key $\mathbf{e}_2 = [0, 1]^\top$ owns column 2. Suppose at step $t-1$, slot 1 stores $\mathbf{v}_1^{\mathrm{old}} = [2.0, 4.0]^\top$ ("departure city = Beijing") and slot 2 stores $\mathbf{v}_2^{\mathrm{old}} = [-1.0, 3.0]^\top$ ("date = tomorrow"), so $\mathbf{S}_{t-1} = \mathbf{v}_1^{\mathrm{old}}\mathbf{e}_1^\top + \mathbf{v}_2^{\mathrm{old}}\mathbf{e}_2^\top$ has columns $[2.0, 4.0]^\top$ and $[-1.0, 3.0]^\top$.

Now the user corrects only slot 1 ($\mathbf{k}_t = \mathbf{e}_1 = [1, 0]^\top$) to $\mathbf{v}_t = [5.0, -2.0]^\top$ ("change departure city to Shanghai"). The projection matrix $\mathbf{I} - \beta_t \mathbf{k}_t\mathbf{k}_t^\top = \operatorname{diag}(1-\beta_t, 1)$ acts exclusively on column 1 while multiplying column 2 by $1$ (row 3 uses $\alpha_t=0.9, \beta_t=0.5$ as a 2D warm-up distinct from 4D `E06-16`):

| Update Rule | Gate Settings | Slot 1 Readout $\mathbf{S}_t\mathbf{e}_1$ | Orthogonal Slot 2 $\mathbf{S}_t\mathbf{e}_2$ | Geometric Effect & Trade-Off |
|---|---|---|---|---|
| **Naive Additive Linear Attn** | No erase ($\mathbf{S}_{t-1}+\mathbf{v}_t\mathbf{k}_t^\top$) | $[7.0, 2.0]^\top$ | $[-1.0, 3.0]^\top$ | Old and new values sum into crosstalk ("Beijing+Shanghai") |
| **Gated DeltaNet Full Overwrite** | $\alpha_t=1.0, \beta_t=1.0$ | $[5.0, -2.0]^\top$ | $[-1.0, 3.0]^\top$ | Right-multiplying by $\operatorname{diag}(0,1)$ zeroes column 1 before writing; zero residual, slot 2 untouched |
| **Gated Blended Overwrite** | $\alpha_t=0.9, \beta_t=0.5$ | $[3.4, 0.8]^\top$ | $[-0.9, 2.7]^\top$ | Old-value weight $\alpha_t(1-\beta_t)=0.45$; slot 1 is $0.45[2,4]^\top+0.5[5,-2]^\top$, slot 2 decays to $0.9[-1,3]^\top$ |
| **Non-Orthogonal Key Limit** | $\alpha_t=1.0, \beta_t=1.0$, query $\mathbf{k}'=[0.6,0.8]^\top$ | — | — | Original $0.6[2,4]^\top+0.8[-1,3]^\top=[0.4,4.8]^\top$ shifts to $[2.2,1.2]^\top$; collateral drift $\Delta=[1.8,-3.6]^\top$ |

Row 4 exposes the geometric ceiling of pure linear attention: a $d_k$-dimensional key space holds at most $d_k$ mutually orthogonal unit keys. Once a long conversation packs more than $d_k$ topics, new key $\mathbf{k}_t$ overlaps neighboring key $\mathbf{k}'$ ($\cos\phi = \mathbf{k}_t^\top\mathbf{k}' \neq 0$), so erasing along $\mathbf{k}_t$ unavoidably perturbs $\mathbf{k}'$. That is why Qwen3.5-Omni keeps 1 full Softmax GQA layer per 4 layers (Eq. (6-30) and Fig. 152a) for exact needle-in-a-haystack retrieval.

Arranging every 4 layers as **3 Gated DeltaNet layers + 1 full Softmax GQA layer** combines constant-memory compression with periodic exact cross-span lookup:

$$M_{\mathrm{KV}}^{\mathrm{hyb}}(S) = \frac{1}{4} \cdot 2 L B H_{\mathrm{kv}} S d_h b + \frac{3}{4} \cdot L B H_{\mathrm{lin}} d_v d_k b_{\mathrm{state}} \tag{6-30}$$

At 256k context (`E06-16`), 48-layer full GQA takes `24.00 GiB`, whereas a 3:1 hybrid—including all 36 fixed FP32 states (`36.00 MiB` $\approx 0.0352\ \mathrm{GiB}$)—needs only **`6.0352 GiB`**, saving **`74.85%`**! Checking the single-layer **break-even length** sharpens the trade-off: one BF16 GQA layer costs $2 \times 4 \times 128 \times 2\ \mathrm{B} = \mathbf{2\ \mathrm{KiB/tok}}$, whereas one FP32 DeltaNet layer holds a fixed $16 \times 128^2 \times 4\ \mathrm{B} = \mathbf{1.00\ \mathrm{MiB}}$, crossing over at $S^* = 1.00\ \mathrm{MiB} / (2\ \mathrm{KiB/tok}) = \mathbf{512\ \mathrm{tokens}}$ (~$32\ \mathrm{s}$ at $16\ \mathrm{tok/s}$)—short turns slightly favor GQA, while longer streams converge monotonically toward $75\%$ savings.

![Figure 152: 3:1 Gated DeltaNet and full-attention hybrid backbone topology with constant-memory state-update recurrence](../figures_en/fig152_concept_hybrid_deltanet_kv_budget.png)

**Three Steps to Read Figure 152**:

1. **Inspect the "3 green + 1 blue" block in panel (a)**: Layers 1–3 run Gated DeltaNet with constant $O(1)$ matrix state $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$, while Layer 4 keeps full Softmax GQA for periodic global exact retrieval, offsetting linear-state key collisions.
2. **Trace panel (b)'s constant-memory state-update recurrence (Eq. `4-28`–`4-29`)**: The upper card decays $\mathbf{S}_{t-1} \in \mathbb{R}^{d_v \times d_k}$ by $\alpha_t$ and adds the residual delta correction $\beta_t(\mathbf{v}_t - \alpha_t\mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$ in place to produce same-size $\mathbf{S}_t$; the lower card contrasts this against full attention appending a new $(k_t, v_t)$ column every step ($O(T)$ growth)—see Figure 22 below for quantitative 60-minute VRAM curves and breakdowns.
3. **Estimate concurrency from the state budget**. Per-session state falls to nearly one quarter, but the session count rounds down. In the 48-layer example from `E06-16`, a dedicated `24 GiB` state budget fits $1$ full GQA session or $\lfloor24/6.0352\rfloor=3$ hybrid sessions. Model weights, activations, compute and scheduling also constrain concurrency in deployment.

Zooming out to **$C = 8$ concurrent omni calls**, compare full attention, sliding windows, and 3:1 hybrid attention against a 24 GiB VRAM ceiling:

![Figure 22: Dual-stream KV memory scaling for MHA, dual full GQA, Moshi 4-min sliding cap, and 3:1 hybrid linear attention at C = 8 concurrent streams plus 30-min breakdown](../figures_en/fig22_ch04_dual_kv_memory.png)

**Three Steps to Read Figure 22** ($C = 8$ concurrent streams, BF16):

1. **Track the horizontal red dashed `24 GiB` limit in panel (a)**: Brick-red dotted MHA overflows within minutes; solid blue dual full GQA crosses 24 GiB near **24 minutes**; only dashed green `3:1 DeltaNet+GQA` runs a full **60 minutes** safely below `15 GiB`.
2. **Compare gold dash-dot Moshi sliding window (3,000 frames)**: Caps memory at `11.72 GiB` after 4 minutes—by permanently discarding all history older than 4 minutes—whereas the 3:1 hybrid retains full-session state.
3. **Check the 30-minute breakdown in panel (b)**: Dual full GQA reaches **`29.33 GiB`** (blue Thinker + hatched Talker); switching to 3:1 hybrid slashes total memory to **`7.54 GiB`** (with the green $O(1)$ DeltaNet state barely a thin sliver at top), beating even Moshi's history-dropping cap (`11.72 GiB`).

#### 2. ARIA Adaptive Rate Interleave Alignment and 7-Step Hand Trace

Fixed `1:2` interleaving can exhaust speech frames early on numbers or leave a long tail on slow speech. [ARIA in Qwen3.5-Omni](https://arxiv.org/html/2604.15804v1#S2.SS4) caps each prefix's cumulative speech-to-text token ratio at the whole item's ratio. The example knows both totals and tests whether another speech token fits after at least one text token. An online system with unknown final lengths also needs a way to estimate the ratio.

$$\frac{N_{\mathrm{sp}}(\mathrm{prefix}) + 1}{N_{\mathrm{txt}}(\mathrm{prefix})} \le \frac{N_{\mathrm{sp}}^{\mathrm{total}}}{N_{\mathrm{txt}}^{\mathrm{total}}} = R_{\mathrm{global}} \tag{6-31}$$

**Seven-step hand trace**. With $3$ text tokens (`T1, T2, T3`) and $4$ audio frames (`A1..A4`), the global ratio is $R_{\mathrm{global}}=4/3$. Emit `T1` first. Then test $3(N_{\mathrm{sp}}+1)\le 4N_{\mathrm{txt}}$ with integers. Emit audio if true and text otherwise. Truncating the threshold to $1.333$ would reject the final frame.

- After `T1`, the successive tests give `3 ≤ 4` for `A1`, `6 > 4` for `T2`, `6 ≤ 8` for `A2`, `9 > 8` for `T3` and `9 ≤ 12` for `A3`. The final test `12 ≤ 12` admits `A4` by equality. The sequence is **`T1 → A1 → T2 → A2 → T3 → A3 → A4`**. In the two examples in `E06-17`, digit-stream overshoot peaks at `0.0` and the slow speech tail falls from `47` to `5` frames.

Identical words can come from the left or right. [Qwen3.8-Omni-Flash](https://arxiv.org/html/2609.25611v1#S2.SS1) uses general AuT at 6.25 Hz for audio content. A parallel Spatial AuT reads real and imaginary components of the short-time Fourier spectra of first-order ambisonic (FOA) channels, retaining interchannel amplitude and phase relationships. Mix the channels down to mono first and the same directional evidence is lost. Test the effect in [Chapter 18](18_spatial-array-enhancement-bridge.md#e18-08).

<a name="sec-6-4-4"></a>

### 6.4.4 `[★★ Advanced]` MiMo-Audio: 20-RVQ, 4× Patch Encoding, and Emergent Audio ICL

Xiaomi's **MiMo-Audio** (`arXiv:2512.23808`, Apache-2.0) proves a striking alternative: **compress audio down to text-token density and pre-train past 100M hours to unlock Emergent Audio In-Context Learning (ICL)**.

Separate two often-confused specs: `MiMo-Audio-Tokenizer` (1.2B pure Transformer, $25\ \mathrm{Hz}$) trains with 20-layer asymmetric RVQ `[1024, 1024, 128×18]`, while **`MiMo-Audio-7B` uses only the first 8 layers** ($25 \times 8 = 200\ \mathrm{tok/s}$).

**1-second tensor trace**: At $200\ \mathrm{tok/s}$ (~$50\times$ text speed), MiMo-Audio's **6-layer Patch Encoder ($P = 4$)** packs 4 consecutive frames ($4 \times 8 = 32$ codes) into one vector—turning `200` codes/s into **`6.25` patches/s ($160\ \mathrm{ms}$/patch)** matching text BPE density ($3\text{–}6\ \mathrm{tok/s}$), cutting flattened attention by $(PQ)^2 = \mathbf{1{,}024\times}$ (`E06-05`), and decoding via a 16-layer Patch Decoder:

$$\begin{aligned}
\mathbf{u}_m &= \mathbf{W}_{\mathrm{up}}\,\operatorname{Pool}\!\left(\mathrm{PatchEnc}_{6\mathrm{L}}\!\left(\{\mathbf{E}_q(c_{4m+p,\,q})\}_{p=0..3,\,q=1..8}\right)\right) \in \mathbb{R}^{d_{\mathrm{llm}}}, \\
P\!\left(\mathbf{C}_m \;\middle|\; \mathbf{h}_m\right) &= \prod_{p=0}^{3}\prod_{q=1}^{8} P_{\mathrm{PatchDec}}\!\left(c_{4m+p,\,q} \;\middle|\; \mathbf{h}_m,\, \mathbf{C}_{m,\mathrm{causal}}\right)
\end{aligned} \tag{6-32}$$

<a name="sec-6-4-5"></a>

### 6.4.5 Broader Open Omni Ecosystem and Why Llama 4 Open Weights Omit Native Audio

Organized across **compact edge, cloud sparse MoE, and vision-only control**, the slimmed matrix below maps the open ecosystem:

| Model Family (Track) | License | Total / Active Params | Key Architectural Highlight | Output Modalities |
|---|---|---|---|---|
| **Gemma 4** (Edge) | Apache-2.0 | `E2B/E4B/12B` audio-enabled (tri-modal) | Elastic MatFormer (12B encoder-free, $\le 30\ \mathrm{s}$ clips); `26B-A4B/31B` have no audio | Text (tunable thinking) |
| **Phi-4-Multimodal** (Edge) | MIT | ~5.6B (128K) | Frozen trunk + MoLoRA + 12.5 Hz encoder | Text |
| **LFM2 / 2.5 / 3-Audio** (Edge) | LFM Open (rev. cap) | 1.5B / 2B | Hybrid gated-short-conv + GQA; in-house codec | Text + speech |
| **Fun-Audio-Chat** (Mid/Large) | Apache-2.0 | 8B / 30B-A3B | Dual-resolution speech + Core-Cocktail mix | Text + streaming speech |
| **MiDashengLM** (Understanding) | Apache-2.0 | 7B | Dasheng general-audio encoder, open data | Text (QA & reasoning) |
| **Baichuan-Omni-1.5** (Mid) | Apache + DAU cap | 11B-class | 12.5 Hz 8-layer RVQ unified AV-text | Text + speech |
| **Ming-Flash-Omni 2.0** (Cloud MoE) | MIT / CC BY | 100B / 6.1B active | Dual-balanced sparse MoE for audio + image | Text + audio/music + img |
| **LongCat-Flash-Omni** (Cloud MoE) | MIT | 560B / 27B active | Shortcut MoE + zero-compute experts | Text + streaming speech |
| **Llama 4** (Vision control) | Llama 4 Community | 109B / 400B-A17B | Early-fusion vision-text MoE, **no native audio** | Text + code |

![Figure 23: Total vs. active parameters and static BF16 weight VRAM vs. active-parameter trade-off across dense and sparse MoE omni models](../figures_en/fig23_ch04_moe_active_params.png)

**Three Steps to Read Figure 23** (check panel (b)'s axes carefully!):

1. **Read total vs. active bars in panel (a)**: The lower four dense models (Moshi 7.7B to Qwen2.5-Omni 11B) have equal gray and blue bars (100% active); the upper four sparse MoEs wake only **`5%–15%`** per step (`LongCat` 27B/560B, `Qwen3` Thinker 3.3B/30.5B).
2. **Read panel (b)'s axes and lower-right sweet spot**: **x-axis is BF16 static weight VRAM (proportional to total params)**; **y-axis is active params per decode step (governing latency)**! Red dense circles sit trapped along the diagonal, while green sparse MoE diamonds leap into **`↘ Lower-right (high capacity + low decode latency)`**.
3. **Budget for the whole package and batch saturation.** Figure 23(b) counts 30.5 billion Thinker parameters, about 57 GiB at BF16. The 35.3 billion parameters of the full bundle use $35.3\times10^9\times2=70.6\times10^9$ bytes, or 65.75 GiB. An 80 GiB card leaves 14.25 GiB for KV caches, activations and runtime allocations. Extra usage of 10 GiB fits, while 16 GiB exceeds capacity. Both figures are hypothetical. Measure peak overhead at the target number of concurrent sessions.

Note also that Figure 23(b)'s weight-bandwidth advantage concentrates at **small interactive batch sizes**. Under uniform routing across $B$ concurrent tokens, the expected share of distinct experts touched obeys the union probability $1 - (1 - k/E)^B$: for $E = 128, k = 8$, touched experts jump from **`6.25%`** ($8$ experts) at $B = 1$ to **`64.4%`** (~$82$ experts) at $B = 16$ and **`98.4%`** (~$126$ experts) at $B = 64$. Large-batch serving thus streams nearly all expert weights and benefits primarily from lower per-token FLOPs.

Why did **Meta Llama 4** (alongside **Chameleon** and **Emu3**) omit native audio from open weights? Porting 2D vision architectures to live speech faces three structural mismatches: (1) a **strict 1D causal clock** ticking every 40–80 ms; (2) **intertwined discrete semantics and continuous prosody**; and (3) **full-duplex simultaneous listen-and-speak dynamics** (Chapter 9).

<a name="sec-6-4-6"></a>

### 6.4.6 Failure Boundary

> **Section Failure Boundary**: Even with sparse routing, keeping all BF16 weights on one device requires VRAM for the full model, and peak allocations (weights, KV, and runtime) must be measured at target concurrency. Routing jitter can also amplify token-level training variance, discussed in Chapters 12–13. In addition, MiMo-Audio buffers $4$ frames at $25\ \mathrm{Hz}$ ($160\ \mathrm{ms}$), which cannot meet a `< 100 ms` interactive latency budget.

---

<a name="sec-6-5"></a>

## 6.5 Closed Commercial Omni Frontiers (2026-12 Snapshot) and Architectural Selection Boundaries

> **Snapshot Isolation Notice (2026-12 Snapshot)**: Commercial API names and pricing shift quarterly. This section extracts **two enduring architectural laws** first, then indexes leading commercial stacks concisely (full leaderboards and cost tables live in Chapters 10 and 15).

<a name="sec-6-5-1"></a>

### 6.5.1 Two Enduring Architectural Laws and Commercial Frontier Snapshot (2026-12)

When reading reports on **GPT-4o** (`2410.21276`), **Gemini 1.5 / 2.5** (`2403.05530`, `2507.06261`) and newer voice assistants, separate the decision to speak from the decision to state a conclusion.

1. **How long after first sound does the first reliable answer arrive?** [Sophon-Realtime v2](https://arxiv.org/html/2612.12517v1) (`2612.12517v1`, §§2–3) shares 27B weights across turn detection, reasoning and clause generation, with a separate 2B speech model. It drafts the next clause as queued speech runs low and withholds numbers or verdicts pending reasoning. For “How much do I still owe?”, time the first explanation and the first correct amount separately. The report notes that names can still slip out in the first clause.
2. **From passive turn-taking to proactive audio-visual triggering**: `Gemini 4 Live`'s Proactive Video, `SeedRealtime`'s unprompted speaking, and open `MiniCPM-o 4.5`'s proactive gating show assistants continuously watching video and ambient sound to decide *when* to speak (five-state duplex machines in Chapter 9).

The table groups product interfaces as of December 2026. According to [ChatGPT Voice documentation](https://help.openai.com/en/articles/20001274-chatgpt-voice), the Advanced and Standard options retired on December 11. GPT-Live is the default, with the variant depending on the plan. Check the API model separately when reproducing an application's behavior.

| Commercial Stack / Flagship (2026-12) | Core Archetype | Modalities & Context | Key Architecture & Public Specs |
|---|---|---|---|
| **OpenAI** | [GPT-Realtime-2.1](https://developers.openai.com/api/docs/models/gpt-realtime-2.1) and [GPT-Live](https://developers.openai.com/api/docs/guides/live) | Realtime supports speech-to-speech and tools | Live listens while speaking and delegates work to a separate backend. Decide separately whether an interruption cancels a task |
| **Google [Gemini 4 Live](https://ai.google.dev/gemini-api/docs/models/gemini-4-live)** | Configurable reasoning depth | Audio, video, image and text inputs | Fast mode allows blocking and nonblocking calls. Deeper thinking requires nonblocking tools and interaction status tracking |
| **Alibaba `Qwen3.5` / `3.8-Omni-Flash`** | Ultra-long hybrid MoE agent | Spatial AV, 256K–1M | [Qwen-Live-Harness](https://github.com/QwenLM/Qwen-Live-Harness) provides orchestration |
| **Amazon `Nova 2.5 Sonic`** | Event-driven bidirectional S2S | Speech/text, 256K | Async tools + alphanumeric hallucination guard |
| **xAI `Grok Voice 3.0`** | Bidirectional WebSocket agent | 20+ lang voice + tools | Built-in barge-in & `think-fast` mode |
| **Mistral `Voxtral 3` Stack** | Hybrid enterprise voice stack | 50+ lang streaming | Transcribe 3 + Mini TTS 3 + semantic VAD |
| **ByteDance `SeedRealtime`** | Native AV full-duplex | Live AV + text stream | Simultaneous see/listen/speak & proactive speech |
| **Apple `AFM` (`2507.13575`)** | Closed device-cloud | Edge + Private Cloud | No public audio weights; research SpeLangy/SALAD |
| **Hume AI `EVI 2/3` (Retired)** | Historical empathic pioneer | Shut down 2026-11 | Historical reference & vendor-lock-in case study |

Before reading the dual-panel landscape below, note what each benchmark tests (full protocols in Chapter 15):

- **`MMAU`**: Large-scale general audio reasoning accuracy across speech, music, and environmental sound;
- **`VoiceBench`**: Spoken interaction composite score (0–100) testing instruction following and noise robustness;
- **`WorldSense`**: Real-world audio-visual joint question-answering accuracy;
- **`Daily-Omni`**: Fine-grained audio-visual temporal alignment accuracy ("did sound and sight occur on the exact same beat?").

![Figure 24: Dual-panel 2026-12 landscape of open-weight and closed commercial omni models across audio comprehension/chat and synchronized AV alignment](../figures_en/fig24_ch04_omni_model_landscape.png)

**Three Steps to Read Figure 24** (both panels follow **`↗ Upper-right is better`**):

1. **Read panel (a) `MMAU × VoiceBench` (audio comprehension & spoken chat)**: Closed `Qwen3.5-Omni-Plus` leads top-right, trailed by `Gemini 3.1 Pro` and `Qwen3.5-Omni-Flash`. Open-weight **`Qwen3-Omni-30B-Think`** reaches `88.8` on `VoiceBench`—nearly matching closed **`Gemini 2.5 Pro`** (`89.6`)—while trading off direct `MMAU` perception from `Instruct` (`77.5%`) to `Think` (`75.4%`; `77.6% / 89.5` belong to closed `Qwen3-Omni-Flash`).
2. **Read panel (b) `WorldSense × Daily-Omni` (synchronized AV alignment)**: The upper-right frontier connects `Qwen3.5-Omni-Plus` and `Gemini 3.1 Pro`. Compact 9B open `MiniCPM-o 4.5` impresses past `80%` on `Daily-Omni`, yet open weights overall still trail top closed APIs on fine AV temporal alignment.
3. **Draw the selection takeaway**: For voice comprehension and spoken dialogue, self-hosted open weights (`Qwen3-Omni` / `MiniCPM-o 4.5`) already deliver outstanding ROI; for complex real-time AV spatiotemporal reasoning, frontier closed APIs retain a generational lead.

<a name="sec-6-5-2"></a>

### 6.5.2 Engineering Selection Boundaries and Multi-Constraint Feasibility Filtering

Filter candidate architectures first using an explicit **hard-constraint feasibility predicate** (`E06-18`):

$$\mathcal{F}(\mathrm{req}) = \Big\{ m \in \mathcal{M} \;\Big|\; V(m) \le V_{\max} \;\wedge\; L_{\mathrm{TTFA}}(m) \le L_{\max} \;\wedge\; H_{\mathrm{aud}}(m) \ge H_{\min} \;\wedge\; \mathrm{Lic}(m) \models \mathcal{C}_{\mathrm{biz}} \Big\} \tag{6-33}$$

Its four gates audit VRAM ceiling $V_{\max}$, first-audio latency $L_{\max}$, continuous audio duration $H_{\min}$, and commercial license compliance $\mathcal{C}_{\mathrm{biz}}$ (registry in [`SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json)):

| Deployment Profile | Hard Constraints | Recommended Route & Models | Common Selection Pitfall |
|---|---|---|---|
| **On-device offline omni** | VRAM $<12\ \mathrm{GiB}$, commercial open, speech out | **MiniCPM-o 4.5** (Apache-2.0, 9B) | Avoid research-only Qwen2.5-Omni-3B |
| **Private low-latency voice** | 80 GiB GPU, TTFA $<250\ \mathrm{ms}$, commercial open | **Qwen3-Omni-30B-A3B** (Apache-2.0) | BF16 weights 65.75 GiB. Measure KV and runtime peak separately. Consider FP8 or sharding if combined overhead exceeds 14.25 GiB. |
| **Multi-hour AV QA (>2 h)** | Continuous audio $\ge 10\ \mathrm{h}$, 256K–1M | **Qwen3.5 / 3.8-Omni API** or pruning | Qwen3.5/3.8 are closed APIs with no public weights |
| **On-device short-clip audio-to-text** | VRAM $<8\ \mathrm{GiB}$, clip $\le 30\ \mathrm{s}$, text output only | **Gemma 4 E2B/E4B**, **Phi-4-MM** | Gemma 4 caps clips at 30 s; 26B/31B and Llama 4 lack audio |

<a name="sec-6-5-3"></a>

### 6.5.3 Failure Boundary

> **Section Failure Boundary**: Closed commercial omni APIs remove multi-GPU ops overhead, yet impose non-transferable supply-chain risk whenever workloads require on-premise data residency, custom microphone-array front-ends (Chapter 18), or insulation from vendor pricing changes and service shutdowns (such as Hume AI's permanent November 2026 shutdown).

<a id="omni-mini-5"></a>

> **🔧 Omni-Mini Zero-GPU Station 5 / 9 (Day 7 · Multi-Stream Fusion: Delay Pattern & 3D TMRoPE)**
> Building on [Stations 2–4](05_tts-speech-generation.md#omni-mini-4), inspect staggered multi-codebook scheduling in [Browser Lab 02](../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en), then code causal `Delay Pattern` indexing and 3D time-aligned RoPE (`ch04`).
>
> - **Verify reference oracle**: `python3 -m codes.chapters.ch04.chapter04_experiments --exercise E06-02`
> - **Zero-leakage student workspace**: Implement `todo_e04_02_delay_grid_and_causality` and `todo_e04_10_tmrope_3d_rotate` in `codes/chapters/ch04/student/stubs.py`, then check via `--mode student --check-student`.
> - **Next stop**: Advance to [Chapter 9 · Station 6](09_full-duplex-dialogue.md#omni-mini-6) to equip your multi-stream backbone with real-time full-duplex turn-taking.

---

<a name="sec-6-6"></a>

## 6.6 Failure Boundaries and 18 Exercises (E06-01 to E06-18)

<a name="sec-6-6-1"></a>

### 6.6.1 Chapter Master Ledger of Falsifiable Failure Boundaries

Audit these five falsifiable engineering boundaries before diving into the exercises:

| Mechanism | Valid Regime | One-Sentence Falsifiable Failure Boundary | Engineering Remedy / Alternative |
|---|---|---|---|
| **Linear delay $\Delta_q=q-1$** | Offline or moderate-lag multi-cb ($Q \le 4$) | At $Q \ge 16$ and $f_r=12.5\ \mathrm{Hz}$, frame-1 latency hits $\ge 1.28\ \mathrm{s}$, breaking the 300 ms live-chat budget | Switch to a depth subnetwork (RQ-Transformer / 5L MTP) |
| **Unified-vocab interleave** | Heavy text replay + strong normalization | When audio rate vastly outstrips text without QK-Norm/z-loss, partition competition causes text drift and speech tax | Split parallel heads (Kimi-Audio) or decouple Thinker–Talker |
| **Thinker–Talker + 40 ms TMRoPE** | Half-duplex or state-synced live AV | Not writing Talker barge-in cutoffs back to Thinker causes feedback blindness; 40 ms ticks miss sub-frame transients | Add interruption write-back (Ch. 9–10) or finer clock ticks |
| **Sparse Top-$k$ MoE + 3:1 DeltaNet** | High-concurrency serving or 256k+ context | Single-GPU serving still holds all BF16 weights; expert fetches saturate by $B \ge 64$; linear state weakens under key collisions; MiMo patch buffering sets a $160\ \mathrm{ms}$ floor | Keep 1/4 full-attention refresh layers + quantization (Ch. 14) |
| **Fixed-ratio interleave (1:2)** | Uniform-rate read speech | Digit/code bursts cause speech overshoot; slow expressive delivery strands long audio tails | Adopt ARIA monotonic prefix-rate interleaving |

<a name="sec-6-6-2"></a>

### 6.6.2 Eighteen Zero-GPU Exercises (E06-01 to E06-18)

All 18 deterministic pure-NumPy exercises run from [`chapter04_experiments.py`](../codes/chapters/ch04/chapter04_experiments.py) using kernels [`delay_pattern.py`](../codes/chapters/ch04/core/delay_pattern.py), [`rope_tmrope.py`](../codes/chapters/ch04/core/rope_tmrope.py), and [`attention_kv_cache.py`](../codes/chapters/ch04/core/attention_kv_cache.py). Run from the repository root to verify all 18 outputs ($<0.05\ \mathrm{s}$) and check both listening WAVs:

```bash
.venv/bin/python -m codes.chapters.ch04.chapter04_experiments --lang en
.venv/bin/python -m codes.chapters.ch04.examples.generate_ch04_audio --check
```

Follow this **4-tier progressive roadmap** from warmups to frontier audits—feel free to drag sliders alongside **[Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en)** while verifying:

| Study Tier | Recommended Exercises | Core Training Goal | Suggested Approach |
|---|---|---|---|
| **Tier 1 · Multi-Stream & Delay Warmup** | [E06-01](#e06-01), [E06-02](#e06-02), [E06-05](#e06-05), [E06-06](#e06-06) | Step counts, $Q$-frame lag, patch speedup & `13:26` startup buffer | Hand math first, verify in Lab 2 |
| **Tier 2 · Core Probability & Alignment** | [E06-03](#e06-03), [E06-07](#e06-07), [E06-08](#e06-08), [E06-09](#e06-09) | MI lower bound, harmonic zero-drift, softmax leakage & continuous bridge | Hand math + script check |
| **Tier 3 · Depth Nets & 3D Clocks** | [E06-04](#e06-04), [E06-10](#e06-10), [E06-11](#e06-11), [E06-12](#e06-12) | RQ chain rule, 3D TMRoPE norm/shift invariance & dual-system KV ledger | Code check + Figures 21 & 103 |
| **Tier 4 · Frontier Sparsity & Selection** | [E06-13](#e06-13)–[E06-18](#e06-18) | Top-$k$ MoE, Code2Wav, DeltaNet overwrite/VRAM, ARIA & selection audit | System math + constraint audit |

> **10-Second Warmup**: Suppose a $12.5\ \mathrm{Hz}$ audio stream has $Q = 8$ codebooks ($80\ \mathrm{ms}$/frame) staggered 1 frame apart into a staircase. When frame 1 finally finishes all 8 codebooks, have $8$ frames elapsed or $7$? Carry that intuition into `E06-01`!

<a id="e06-01"></a>

#### E06-01: Step Counts, Attention Overhead, and First-Frame Lag Across Four Factorizations

**Problem** `[hand math + check]`: Given an $8\ \mathrm{s}$ audio stream at $f_r = 12.5\ \mathrm{Hz}$ ($T_a = 100$ frames) with $Q = 8$ codebooks, apply Eqs. (6-3), (6-5), and (6-10) to compare Flatten, Parallel, MusicGen Linear Delay ($\Delta_q = q - 1$), and RQ-Transformer ($\Delta_{\mathrm{ac}} = 1$) on:

1. Global autoregressive steps $S$;
2. Causal attention pairs, plus linear delay's share relative to Flatten;
3. Theoretical latency until all $Q$ codebooks of frame 1 are ready.

<details>
<summary>💡 Hint</summary>

- **Step rules**: Single-frame duration is $1/f_r = 80\ \mathrm{ms}$; Flatten takes $Q T_a$, Parallel and RQ take $T_a$, and linear delay takes $T_a + Q - 1$.
- **Common pitfall 1**: Causal attention pairs including the diagonal equal $S(S+1)/2$, not $S^2/2$.
- **Common pitfall 2**: Although the largest offset is $\Delta_Q = Q - 1 = 7$, frame 1 itself occupies step 1, so completion takes $(1 + \Delta_Q) = Q = 8$ frames—not $7$.

</details>

<details>
<summary>🔑 Key Step</summary>

With frame period $1/f_r = 80.0\ \mathrm{ms}$:

- **Global steps**: Flatten $S_{\mathrm{flat}} = 800$; Parallel and RQ-Transformer $S = 100$; linear delay $S_{\mathrm{delay}} = 107$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Causal attention pairs**: Flatten $800 \times 801 / 2 = 320{,}400$ vs. linear delay $107 \times 108 / 2 = 5{,}778$—just $0.018034$ ($1.80\%$, $55.45\times$ cheaper).
- **Frame-1 completion latency**: Flatten and Parallel $80.0\ \mathrm{ms}$; linear delay $8 \times 80.0 = 640.0\ \mathrm{ms}$; RQ-Transformer $(1 + \Delta_{\mathrm{ac}})/f_r = 160.0\ \mathrm{ms}$.
- The CLI reports this case under `worked_example`. The remaining fields describe the larger scheduling example.

</details>

<a id="e06-02"></a>

#### E06-02: Generalized Delay Causality $\Delta_q$ and Moshi Acoustic Delay Comparison

**Problem** `[hand math + check]`: Let $Q = 8$ and $f_r = 12.5\ \mathrm{Hz}$.

1. Using Eq. (6-6) ($\Delta_{q'} < \Delta_q$), count how many intra-frame causal pairs are covered by temporal steps under MusicGen linear delay $\Delta_q = q - 1$ vs. Moshi acoustic delay $\boldsymbol{\Delta} = (0, \Delta_{\mathrm{ac}}, \dots, \Delta_{\mathrm{ac}})$;
2. Compute frame-1 latency for MusicGen and Moshi at $\Delta_{\mathrm{ac}} = 1$ and $\Delta_{\mathrm{ac}} = 2$;
3. On a $T_a = 4, Q = 4$ linear-delay toy grid, give the grid shape and frame indices emitted at step 4 (Python 0-based $s = 3$; Figure 101 1-based $s = 4$).

<details>
<summary>💡 Hint</summary>

- **Ordered pairs**: $Q = 8$ codebooks form $\binom{8}{2} = 28$ ordered pairs $(q', q)$ ($q' < q$). In Moshi, all acoustic layers share equal offset, so temporal steps cover only semantic-to-acoustic pairs.
- **Common pitfall (0-based vs. 1-based)**: Figure 101 and §6.1.2 use 1-based steps $s = 1\dots 7$, emitting 1-based frames $(4, 3, 2, 1)$ at $s = 4$; Python uses 0-based $s = 0\dots 6$, emitting 0-based frames $(3, 2, 1, 0)$ at $s = 3$—both mark the exact same frame-1 completion step!

</details>

<details>
<summary>🔑 Key Step</summary>

Out of $\binom{8}{2} = 28$ ordered pairs:

- **Causal coverage**: MusicGen increases strictly and covers all $28$ pairs temporally; Moshi satisfies $0 < \Delta_{\mathrm{ac}}$ only for the $7$ pairs between semantic `CB1` and acoustic `CB2..CB8`, delegating the other $21$ pairs to the Depth Transformer.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Frame-1 latency**: By $(1 + \max_q \Delta_q)/f_r$, MusicGen needs $640.0\ \mathrm{ms}$, while Moshi needs $160.0\ \mathrm{ms}$ ($\Delta_{\mathrm{ac}} = 1$) or $240.0\ \mathrm{ms}$ ($\Delta_{\mathrm{ac}} = 2$).
- **Toy grid**: Total steps $S = 7$ (shape $7 \times 4$); 0-based $s = 3$ emits $(3, 2, 1, 0)$ (matching Figure 101's 1-based $s = 4$ emitting $(4, 3, 2, 1)$), completing the first frame.

</details>

<a id="e06-03"></a>

#### E06-03: Irreducible Mutual-Information Lower Bound of Parallel Decoding

**Problem** `[hand math + check]`: Given coupled dual-codebook joint probabilities $P(0, 0) = P(1, 1) = 0.45$ and $P(0, 1) = P(1, 0) = 0.05$, compute:

1. Joint entropy $H(c_1, c_2)$ and optimal coupled-model perplexity;
2. Minimum cross-entropy and perplexity of an independent parallel head $P(c_1)P(c_2)$;
3. The irreducible KL lower bound in bits (Eq. 6-4) and perplexity inflation factor.

<details>
<summary>💡 Hint</summary>

- **Marginals first**: Summing rows and columns gives uniform marginals $(0.5, 0.5)$ for both codebooks.
- **Common pitfall (nats vs. bits)**: Compute perplexity via $\exp(H_{\mathrm{nats}})$ in natural logs, then divide KL nats by $\ln 2 \approx 0.693147$ when reporting bits.

</details>

<details>
<summary>🔑 Key Step</summary>

Both marginals equal $(0.5, 0.5)$, assigning $0.25$ to every cell under independence:

- **Exact coupled bound**: $H(c_1, c_2) = -2(0.45\ln 0.45 + 0.05\ln 0.05) = 1.018230\ \mathrm{nats}$, $\mathrm{PPL} = \exp(1.018230) = 2.7683$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Parallel independent bound**: Minimum cross-entropy $H(c_1) + H(c_2) = 2\ln 2 = 1.386294\ \mathrm{nats}$, $\mathrm{PPL} = 4.0000$.
- **Mutual-information floor**: Irreducible KL $= I(c_1; c_2) = 0.368064\ \mathrm{nats} = 0.531004\ \mathrm{bits}$, inflating perplexity by $4.0000 / 2.7683 = 1.4449\times$.

</details>

<a id="e06-04"></a>

#### E06-04: RQ-Transformer Chain Rule and Depth-Specific Weight Inflation

**Problem** `[zero-GPU code experiment]`:

1. Run `chapter04_experiments.py`'s miniature Temporal–Depth stack ($d_{\mathrm{temp}} = 8, d_{\mathrm{dep}} = 4, V_{\mathrm{txt}} = 6, V_{\mathrm{aud}} = 4, Q = 4$, target codes `(1, 0, 3, 2)`) to verify Eq. (6-9)'s chain-rule sum equals joint frame log-probability;
2. Hand-compute parameters for a 6-layer, $d = 1024$ Depth Transformer ($\approx 12 d^2$ params/layer) comparing shared weights vs. $K = 8$ depth-specific weight sets.

<details>
<summary>💡 Hint</summary>

- **Part (1) intuition**: Eq. (6-9) is the exact log probability chain rule $\ln P(a, b, c) = \ln P(a) + \ln P(b|a) + \ln P(c|a, b)$, so factorization error must be strictly $0.0$.
- **Part (2) pitfall**: $12 d^2$ counts attention ($4 d^2$) + standard FFN ($8 d^2$). Multiply by 6 layers and 8 slots; note that per-step FLOPs stay unchanged while decode weight-streaming bandwidth multiplies by $8\times$.

</details>

<details>
<summary>🔑 Key Step</summary>

Evaluating the seeded network on target codes `(1, 0, 3, 2)`:

- **Exact chain rule**: Summing text and 4 sequential depth log-probabilities equals $-6.825390$ with factorization error exact $0.0$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Weight inflation**: One shared 6-layer stack holds $6 \times 12 \times 1024^2 = 75{,}497{,}472 \approx 75.50\ \mathrm{M}$ parameters; 8 independent depth slots multiply this $8\times$ to $603.98\ \mathrm{M}$.

</details>

<a id="e06-05"></a>

#### E06-05: MiMo-Audio $P = 4$ Patch Compression and Quadratic Attention Speedup

**Problem** `[hand math + check]`: An $8.0\ \mathrm{s}$, $25\ \mathrm{Hz}$, $Q = 8$ RVQ audio stream feeds a MiMo-Audio patch encoder ($P = 4$ frames/patch, $d_{\mathrm{llm}} = 24$). Compute:

1. Input token rate, LLM patch rate, and patch duration;
2. Total patch count, codes per patch, and output tensor shape;
3. Quadratic self-attention reduction vs. frame-level and flattened layouts.

<details>
<summary>💡 Hint</summary>

- **Frame count first**: $T = 8.0 \times 25 = 200$ frames; divide by $P = 4$ for patch count.
- **Common pitfall**: Quadratic attention scales with length squared—shortening by $P$ cuts compute by $P^2$, while comparing to flattened $T \times Q$ cuts compute by $(P Q)^2$!

</details>

<details>
<summary>🔑 Key Step</summary>

Eight seconds at $25\ \mathrm{Hz}$ produce $T = 200$ frames:

- **Rates and duration**: Input rate $25 \times 8 = 200\ \mathrm{tok/s}$; $P = 4$ lowers LLM rate to $6.25\ \mathrm{Hz}$ ($160.0\ \mathrm{ms}$/patch).

</details>

<details>
<summary>✅ Final Answer</summary>

- **Geometry**: $200 / 4 = 50$ patches, each holding $4 \times 8 = 32$ codes, output shape $50 \times 24$.
- **Attention speedup**: Reduces quadratic cost by $P^2 = 16.0\times$ vs. frame-level and $(P Q)^2 = 32^2 = 1{,}024.0\times$ vs. full flattening.

</details>

<a id="e06-06"></a>

#### E06-06: GLM-4-Voice `13:26` Interleaving and 175 bps Playback Buffer

**Problem** `[hand math + check]`: GLM-4-Voice uses a single $12.5\ \mathrm{Hz}$ codebook ($V_a = 16{,}384$) with `13:26` text-to-speech interleaving. Given $26$ text tokens and $52$ speech tokens, use Eqs. (6-12)–(6-13) to compute:

1. Bits per speech token and exact bitrate;
2. Total interleaved sequence length;
3. Global step index of the 10th speech token and audio duration buffered by 10 tokens.

<details>
<summary>💡 Hint</summary>

- **Power of two**: $16{,}384 = 2^{14}$, so each speech token carries $14\ \mathrm{bits}$.
- **Common pitfall**: Per Figure 146(b), the first $13$ steps emit text before any audio begins, so the 10th speech token sits at global step $13 + 10 = 23$—not step $10$.

</details>

<details>
<summary>🔑 Key Step</summary>

Evaluating bitrate and schedule positions:

- **Bitrate**: $\log_2 16{,}384 = 14\ \mathrm{bits/tok} \implies R_{\mathrm{GLM}} = 12.5 \times 14 = 175.0\ \mathrm{bps}$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Interleaved position**: Two complete `13:26` rounds span $26 + 52 = 78$ steps; the 10th speech token arrives at global step $13 + 10 = 23$.
- **Playback buffer**: Ten tokens at $12.5\ \mathrm{Hz}$ cover $10 / 12.5 = 800.0\ \mathrm{ms}$ of audio.

</details>

<a id="e06-07"></a>

#### E06-07: Step-Audio `2:3` Dual-Codebook Harmonic Alignment and Bitrate Audit

**Problem** `[hand math + check]`. Step-Audio interleaves the linguistic codebook ($V_{\mathrm{sem}} = 1{,}024$) and semantic codebook ($25\ \mathrm{Hz}, V_{\mathrm{ac}} = 4{,}096$) in a `2:3` cadence. Use the subscript convention of Eq. (6-14).

1. Verify block duration and temporal skew at the exact harmonic rate $50/3\ \mathrm{Hz}$;
2. Compute combined token rate at the rounded nominal rate $16.7\ \mathrm{Hz}$;
3. Compute total bitrates under both exact and nominal rates.

<details>
<summary>💡 Hint</summary>

- **Synchronization**. Two linguistic tokens take $2 / f_{\mathrm{sem}}$ seconds and three semantic tokens take $3 / f_{\mathrm{ac}}$ seconds. Equating these durations gives $f_{\mathrm{sem}} = 50/3\ \mathrm{Hz}$.
- **Common pitfall**: Do not swap vocabulary bit widths—$1{,}024 = 2^{10}$ ($10\ \mathrm{bits}$) and $4{,}096 = 2^{12}$ ($12\ \mathrm{bits}$).

</details>

<details>
<summary>🔑 Key Step</summary>

Each linguistic token uses $10\ \mathrm{bits}$ and each semantic token uses $12\ \mathrm{bits}$.

- **Zero harmonic skew**. The linguistic block takes $\Delta T_{\mathrm{sem}} = 2 / (50/3) = 120.0\ \mathrm{ms}$ and the semantic block takes $\Delta T_{\mathrm{ac}} = 3 / 25 = 120.0\ \mathrm{ms}$, a difference of $0.0\ \mathrm{ms}$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Combined rate**: $16.7 + 25.0 = 41.7\ \mathrm{tok/s}$ at nominal rate.
- **Total bitrate**: Exact $(50/3)\times 10 + 25\times 12 = 466.67\ \mathrm{bps}$; nominal $16.7\times 10 + 25\times 12 = 467.0\ \mathrm{bps}$.

</details>

<a id="e06-08"></a>

#### E06-08: Unified-Vocabulary Softmax Competition and Cross-Modal Gradient Leakage

**Problem** `[hand math + check]`: Given text logits $[2.5, 1.0, 0.2, -0.5]$ (target index $0$) and audio logits $[1.2, 0.8, 0.5, 0.1, -0.2, -0.6]$, compare separate parallel heads against a unified vocabulary and verify Eq. (6-16) under:

1. Zero audio-logit drift;
2. A uniform $+2.0$ upward shift in audio logits.

<details>
<summary>💡 Hint</summary>

- **Two-part sum**: Compute $Z_T = \sum e^{\ell_T}$ and $Z_A = \sum e^{\ell_A}$; shifting audio logits by $+2.0$ simply multiplies $Z_A$ by $e^2 \approx 7.3891$!
- **Common pitfall**: Even though text logits never move, enlarging denominator $Z_T + Z_A$ adds exact penalty $\ln(1 + Z_A / Z_T) = -\ln(1 - P_{\mathrm{leak}}^{\mathrm{aud}})$.

</details>

<details>
<summary>🔑 Key Step</summary>

Computing $Z_T = e^{2.5} + e^{1.0} + e^{0.2} + e^{-0.5} \approx 16.728709$:

- **Separate-head invariance**: Text loss stays pinned at $\mathcal{L}_{\mathrm{sep}} = 0.317126\ \mathrm{nats}$ ($0.0$ drift).

</details>

<details>
<summary>✅ Final Answer</summary>

- **Unified baseline (zero drift)**: Audio siphons $P_{\mathrm{leak}}^{\mathrm{aud}} = 0.366236$, raising text NLL to $0.317126 - \ln(1 - 0.366236) = 0.773205\ \mathrm{nats}$.
- **Audio drift $+2.0$**: Audio leakage jumps to $0.810245$, inflating text NLL to $1.979147\ \mathrm{nats}$ ($6.24\times$ separate loss) while injecting matching gradient interference into audio logits.
- See `worked_example` for these logits. Other fields use three text logits and four audio logits.

</details>

<a id="e06-09"></a>

#### E06-09: Thinker–Talker Continuous Hidden-State Bridge Versus Hard Text Cascade

**Problem** `[hand math + check]`: Two responses share text embedding $\mathbf{e}_{\mathrm{txt}} = [1.0, 0.5, -0.5, 0.2]^\top$ while Thinker encodes opposite affects $\mathbf{h}_1 = [0.8, 0.6, 0.4, 0.2]^\top$ and $\mathbf{h}_2 = [-0.8, -0.6, 0.4, 0.2]^\top$.

Under $\mathbf{c}_i = \alpha \mathbf{h}_i + (1 - \alpha)\mathbf{e}_{\mathrm{txt}}$ (Eq. 6-18), find raw Thinker separation and compare $\alpha = 0$ (hard text cascade) against $\alpha = 0.5$ (continuous bridge).

<details>
<summary>💡 Hint</summary>

- **Subtraction cancels text**: In $\|\mathbf{c}_1 - \mathbf{c}_2\|_2$, identical $(1 - \alpha)\mathbf{e}_{\mathrm{txt}}$ terms cancel, leaving $\alpha \|\mathbf{h}_1 - \mathbf{h}_2\|_2$.
- **Common pitfall**: $(1.6, 1.2)$ is $0.4 \times (4, 3)$—take the square root to get $2.0$, not $4.0$.

</details>

<details>
<summary>🔑 Key Step</summary>

Difference vector is $\mathbf{h}_1 - \mathbf{h}_2 = [1.6, 1.2, 0.0, 0.0]^\top$:

- **Raw Thinker gap**: $\|\mathbf{h}_1 - \mathbf{h}_2\|_2 = \sqrt{1.6^2 + 1.2^2} = 2.0$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Hard cascade ($\alpha = 0$)**: $\mathbf{c}_1 = \mathbf{c}_2 = \mathbf{e}_{\mathrm{txt}}$, collapsing separation to $0.0$ and erasing affect.
- **Continuous bridge ($\alpha = 0.5$)**: Preserves exact separation $0.5 \times 2.0 = 1.0$.

</details>

<a id="e06-10"></a>

#### E06-10: 3D TMRoPE `[16, 24, 24]` Orthogonality, 1D Reduction, and Shift Invariance

**Problem** `[zero-GPU code experiment]`: Apply `[16, 24, 24]` 3D TMRoPE (Eqs. 6-20–6-22) to 128D vectors $\mathbf{q}, \mathbf{k}$. Verify:

1. Max absolute error between text coordinate $(37, 37, 37)$ and standard 1D RoPE at position $37$;
2. Euclidean norm change before vs. after rotation;
3. Dot-product drift after shifting $\mathbf{p}_q = (10, 2, 3)$ and $\mathbf{p}_k = (25, 5, 1)$ jointly by $(+15, +4, +7)$.

<details>
<summary>💡 Hint</summary>

- **Geometry**: Each $2 \times 2$ Givens block is orthogonal ($\mathbf{R}^\top\mathbf{R} = \mathbf{I}$) and obeys $\mathbf{R}(\theta_1)^\top \mathbf{R}(\theta_2) = \mathbf{R}(\theta_2 - \theta_1)$, conserving lengths and relative angles.
- **Common pitfall**: `[16, 24, 24]` counts **2D rotation pairs** ($64$ pairs $= 128$ dims), not 64 dimensions!

</details>

<details>
<summary>🔑 Key Step</summary>

The $16 + 24 + 24 = 64$ pairs span all $128$ dimensions:

- **1D exact reduction**: At $p_t = p_h = p_w = 37$, all 64 pairs match 1D RoPE with $0.0$ max error.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Orthogonality**: Norm error is exact $0.0$.
- **3D relative shift invariance**: Dot product depends only on $\Delta\mathbf{p} = (15, 3, -2)$, giving double-precision shift drift $7.11 \times 10^{-15}$.

</details>

<a id="e06-11"></a>

#### E06-11: 40 ms Wall-Clock 2-Second Chronological AV Chunk Alignment

**Problem** `[hand math + check]`: Interleave $4.0\ \mathrm{s}$ of $25\ \mathrm{Hz}$ audio and $2\ \mathrm{fps}$, $16\times 16$-patch video in $2.0\ \mathrm{s}$ chunks (video before audio per chunk) on a $40.0\ \mathrm{ms}$ TMRoPE clock. Find:

1. Chunk count, audio tokens, and video tokens;
2. TMRoPE tick and 1D index gap at $t_{\mathrm{c}} = 1.0\ \mathrm{s}$;
3. Clip-wide maximum 1D gap and maximum TMRoPE tick skew.

<details>
<summary>💡 Hint</summary>

- **Check Figure 103(b)**: One $2\ \mathrm{s}$ chunk holds $2 \times 2 \times 256 = 1{,}024$ video tokens and $2 \times 25 = 50$ audio tokens.
- **Common pitfall**: At $t_{\mathrm{c}} = 1.0\ \mathrm{s}$, 0-based video frame 2 starts at index $2 \times 256 = 512$, while audio token 25 sits *after* all $1{,}024$ video tokens at $1{,}024 + 25 = 1{,}049$!

</details>

<details>
<summary>🔑 Key Step</summary>

Counting tokens across the two $2.0\ \mathrm{s}$ windows:

- **Counts**: $2$ chunks, $100$ audio tokens, and $8 \times 256 = 2{,}048$ video tokens ($1{,}024$ video + $50$ audio per chunk).

</details>

<details>
<summary>✅ Final Answer</summary>

- **At $t_{\mathrm{c}} = 1.0\ \mathrm{s}$**: $p_t = \lfloor 1{,}000 / 40 \rfloor = 25$; video starts at 1D index $512$ vs. audio at $1{,}049$, a $537$-token 1D gap.
- **Extrema**: Max 1D gap peaks at $1{,}024$ tokens (chunk boundaries), while max TMRoPE temporal skew is strictly $0$.

</details>

<a id="e06-12"></a>

#### E06-12: Dual-System Thinker + Talker + Streaming Encoder KV Cache Ledger

**Problem** `[hand math + check]`: For a single BF16 ($b = 2\ \mathrm{B}$) session:

- **Thinker**: $48$ layers, $H_{\mathrm{kv}}=4, d_h=128$, consuming $12.5\ \mathrm{Hz}$ audio + $3.5\ \mathrm{Hz}$ text ($16\ \mathrm{tok/s}$);
- **Talker**: $24$ layers, $H_{\mathrm{kv}}=4, d_h=128$, speaking at $50\%$ duty cycle ($8\ \mathrm{tok/s}$ average);
- **AuT Encoder**: $32$ layers, $H_{\mathrm{kv}}=16, d_h=80$, fixed $8.0\ \mathrm{s}$ sliding window.

Using Eq. (6-23), compute total KV memory at $1$, $10$, and $60\ \mathrm{min}$, plus subsystem shares at $60\ \mathrm{min}$.

<details>
<summary>💡 Hint</summary>

- **Per-token bytes**: Factor $2$ in Eq. (6-23) accounts for both **K and V**: bytes/token $= 2 L H_{\mathrm{kv}} d_h b$.
- **Common pitfall 1 (capped window)**: The AuT encoder caps at $8 \times 12.5 = 100$ frames, locking its cache at a constant $15.62\ \mathrm{MiB}$ regardless of call length.
- **Common pitfall 2 (binary units)**: Use $1\ \mathrm{MiB} = 1{,}024^2\ \mathrm{B}$ and $1\ \mathrm{GiB} = 1{,}024\ \mathrm{MiB}$.

</details>

<details>
<summary>🔑 Key Step</summary>

Per-token costs are $98{,}304\ \mathrm{B/tok}$ (Thinker), $49{,}152\ \mathrm{B/tok}$ (Talker), and $163{,}840\ \mathrm{B/tok}$ capped at 100 frames $= 15.62\ \mathrm{MiB}$ (Encoder):

- **$1\ \mathrm{min}$**: $90.00 + 22.50 + 15.62 = 128.12\ \mathrm{MiB}$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **$10\ \mathrm{min}$**: $900.00 + 225.00 + 15.62 = 1{,}140.62\ \mathrm{MiB}$.
- **$60\ \mathrm{min}$**: $6{,}765.625\ \mathrm{MiB} = 6.6071\ \mathrm{GiB}$, split $79.82\%$ Thinker, $19.95\%$ Talker, and $0.23\%$ Encoder.

</details>

<a id="e06-13"></a>

#### E06-13: ★ Sparse Top-$k$ MoE Router Forward Pass and Load-Balancing Bounds

**Problem** `[hand math + check]`: On an $E = 8, k = 1, N = 8$ toy MoE layer, use Eqs. (6-24)–(6-25) to find:

1. Auxiliary loss $\mathcal{L}_{\mathrm{aux}}$ under uniform routing ($f_e = P_e = 1/8$);
2. Upper bound of $\mathcal{L}_{\mathrm{aux}}$ under full collapse onto expert 0 ($f_0 = P_0 = 1$);
3. Max conservation error of renormalized Top-$k$ gates relative to $1.0$.

<details>
<summary>💡 Hint</summary>

- **Uniform reference.** With $f_e=P_e=1/8$, Eq. (6-25) sums eight identical products. For a different distribution, check the dot product before applying a sum-of-squares bound.
- **Common pitfall**: $f_e$ is the non-differentiable hard dispatch fraction while $P_e$ is the differentiable mean softmax probability carrying gradients back to the router.

</details>

<details>
<summary>🔑 Key Step</summary>

Evaluating $\mathcal{L}_{\mathrm{aux}} = E \sum_{e=1}^{E} f_e P_e$:

- **Uniform routing** gives $8\times8\times(1/64)=1$. As a counterexample, rotate the winner among the first four experts. Each row assigns 0.2025 to the winner, 0.0005 to each of the other three and 0.199 to each of the last four. The first four have $f_e=0.25$ and $P_e=(0.2025+3\times0.0005)/4=0.051$. The loss is $8\times4\times0.25\times0.051=0.408$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Single-expert limit** gives $8\times1\times1=8$. The winning logit's derivative is $(8/N)p(1-p)$ for fixed dispatch to this expert. It tends to zero as $p\to1$.
- **Gate conservation**: Local renormalization in Eq. (6-24) satisfies $\sum \tilde{g}_{i,e} = 1$ with $0.0$ error.

</details>

<a id="e06-14"></a>

#### E06-14: ★ Open Omni MoE Parameter Budgets and Sparse FFN Speedup

**Problem** `[hand math + check]`: For Qwen3-Omni Thinker ($48$ layers, $d = 2048, E = 128$, Top-$8$, SwiGLU $d_{\mathrm{ff}} = 768, H_q = 32, H_{\mathrm{kv}} = 4, d_h = 128$, untied vocab $V = 151{,}936$), compute total parameters, active parameters, and FFN speedup (Eq. 6-26), and compare active ratios across five flagship omni MoEs (§6.4.2, §6.4.5, Figure 23).

<details>
<summary>💡 Hint</summary>

- **Three pieces**: Each SwiGLU expert has $3 d d_{\mathrm{ff}}$ params ($\times 128$ total vs. $\times 8$ active), plus per-layer attention ($2 d H_q d_h + 2 d H_{\mathrm{kv}} d_h$) & router ($d E$), plus untied embeddings ($2 V d$).
- **Common pitfall 1**: SwiGLU uses **three** matrices (Gate/Up/Down), not two!
- **Common pitfall 2**: Untied vocab counts both input embedding and LM Head ($\times 2$).

</details>

<details>
<summary>🔑 Key Step</summary>

Each expert holds $3 \times 2048 \times 768 = 4.719\ \mathrm{M}$ ($603.98\ \mathrm{M}$ total vs. $37.75\ \mathrm{M}$ active per layer); adding per-layer attention/router (~$19.14\ \mathrm{M}$) and untied embeddings ($622.33\ \mathrm{M}$):

- **Qwen3-Omni Thinker**: Total $30.53\ \mathrm{B}$, active $3.35\ \mathrm{B}$, FFN speedup $E / k = 128 / 8 = 16.0\times$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Flagship active shares**: Using officially published rounded specs (e.g., Qwen3-Omni Thinker $3.3\ \mathrm{B} / 30.5\ \mathrm{B}$), active shares are Qwen3-Omni Thinker $10.82\%$ (vs. $10.97\%$ from the formula totals $3.35\ \mathrm{B} / 30.53\ \mathrm{B}$ above), Talker $10.00\%$, Ming-Flash-Omni-2.0 $6.10\%$, Qwen3.8-Omni-Flash $4.80\%$, and LongCat-Flash-Omni $4.82\%$.

</details>

<a id="e06-15"></a>

#### E06-15: ★ Causal Code2Wav Upsampling Versus Sliding-Window DiT Lookahead

**Problem** `[hand math + check]`:

1. Verify total upsampling, output sample rate, and minimum onset delay of Qwen3-Omni's causal Code2Wav mapping $12.5\ \mathrm{Hz}$ through `[8, 5, 4, 3]` and `[2, 2]` (Eq. 6-27);
2. Compare against Qwen2.5-Omni's sliding-window DiT (block $24$, lookback $2$ blocks, lookahead $1$ block, evaluated at $50\ \mathrm{Hz}$): receptive-field blocks, first-chunk token wait, and algorithmic delay.

<details>
<summary>💡 Hint</summary>

- **Cross-chapter link**: Builds on [Chapter 3 §3.5.4](03_neural-codecs-tokenizers.md#sec-3-5-4)'s streaming vocoder latency breakdown and [`E03-16`](03_neural-codecs-tokenizers.md#e03-16)'s causal conv onset check (including Qwen2.5-Omni DiT's `repeats=2` expansion from $25\ \mathrm{Hz}$ to $50\ \mathrm{Hz}$ mel frames), contrasting them directly against full-duplex DiT lookahead wait.
- **Common pitfall**: Receptive field spans `lookback + current + lookahead = 2 + 1 + 1 = 4` blocks, yet **onset wait** only buffers `current + lookahead = 1 + 1 = 2` blocks (past lookback blocks are already generated!).

</details>

<details>
<summary>🔑 Key Step</summary>

Evaluating both vocoders' algorithmic startup floors:

- **Causal Code2Wav**: Total upsampling $(8 \times 5 \times 4 \times 3) \times (2 \times 2) = 1{,}920\times \implies 12.5 \times 1{,}920 = 24{,}000.0\ \mathrm{Hz}$; strict causality starts after 1 frame ($80.0\ \mathrm{ms}$).

</details>

<details>
<summary>✅ Final Answer</summary>

- **Sliding-window DiT**: Receptive field spans $4$ blocks; first chunk must buffer $24 \times 2 = 48$ tokens, incurring $960.0\ \mathrm{ms}$ algorithmic wait at $50\ \mathrm{Hz}$.

</details>

<a id="e06-16"></a>

#### E06-16: ★ Gated DeltaNet Overwrite Identity and 256k Hybrid VRAM Savings

**Problem** `[hand math + code check]`: Perform three Gated DeltaNet checks:

1. At $\alpha_t = 0.9, \beta_t = 0.7$, check equivalence between compact Eq. (6-28) and three-term Eq. (6-29);
2. Overwrite unit key $\mathbf{k} = [0.6, 0.8, 0, 0]^\top$ from $\mathbf{v}_{\mathrm{old}} = [2, -1, 3, 0.5]^\top$ to $\mathbf{v}_{\mathrm{new}} = [-0.5, 4, 1, -2]^\top$ ($\alpha_t = \beta_t = 1$), comparing additive linear attention vs. DeltaNet readout error;
3. Using Eq. (6-30), compute single-stream 256k ($262{,}144$) VRAM savings of a 48-layer 3:1 hybrid (12 GQA + 36 FP32 linear layers, $H_k=16, d_k=d_v=128$) vs. 48-layer full GQA ($H_{\mathrm{kv}}=4, d_h=128$, BF16).

<details>
<summary>💡 Hint</summary>

- **Part (2) mental math**: Since $\mathbf{k}^\top\mathbf{k} = 0.6^2 + 0.8^2 = 1$, additive attention reads back $(\mathbf{v}_{\mathrm{old}} + \mathbf{v}_{\mathrm{new}})$, leaving error exactly $\|\mathbf{v}_{\mathrm{old}}\|_2$!
- **Part (3) pitfall**: The 36 linear states are stored in **FP32 ($4\ \mathrm{B}$)** with constant size $36 \times 16 \times 128 \times 128 \times 4\ \mathrm{B} = \mathbf{36.00\ \mathrm{MiB}} \approx 0.0352\ \mathrm{GiB}$, negligible compared to 256k KV so savings approach $36/48 = 75\%$.

</details>

<details>
<summary>🔑 Key Step</summary>

Verifying algebra and long-context memory:

- **Exact equivalence**: Compact and expanded forms agree within $2.22 \times 10^{-16}$ (machine zero).

</details>

<details>
<summary>✅ Final Answer</summary>

- **Overwrite precision**: Additive linear attention suffers crosstalk $\|\mathbf{v}_{\mathrm{old}}\|_2 = \sqrt{14.25} = 3.774917$. At $\alpha_t=\beta_t=1$, Gated DeltaNet erases $\mathbf{v}_{\mathrm{old}}\mathbf{k}^\top$ first and drops error to $1.11 \times 10^{-16}$.
- **256k VRAM ledger**: Full 48-layer GQA takes $24.0000\ \mathrm{GiB}$; 3:1 hybrid takes $6.0000\ \mathrm{GiB}$ (12 full layers) + $0.0352\ \mathrm{GiB}$ (`36.00 MiB`, 36 FP32 states) $= 6.0352\ \mathrm{GiB}$, saving $74.85\%$.

</details>

<a id="e06-17"></a>

#### E06-17: ★ ARIA Adaptive Interleaving Versus Fixed `1:2` Robustness

**Problem** `[hand math + check]`: Compare Eq. (6-31) ARIA scheduling against fixed `1:2` interleaving across a digit-dense stream ($40$ text / $50$ speech, $R_{\mathrm{global}} = 1.25$) and a slow expressive stream ($20$ text / $85$ speech, $R_{\mathrm{global}} = 4.25$):

1. Prefix-rate overshoot on the digit-dense stream (max prefix ratio minus $R_{\mathrm{global}}$);
2. Trailing un-interleaved audio frames on the slow expressive stream.

<details>
<summary>💡 Hint</summary>

- **Overshoot intuition**: Fixed `1:2` emits 2 speech frames immediately after text token 1 (ratio $2/1 = 2.0 > 1.25$), while ARIA checks $(N_{\mathrm{sp}} + 1)/N_{\mathrm{txt}} \le 1.25$ before every speech step so overshoot is impossible.
- **Slow-tail count**: Fixed `1:2` drains $19 \times 2 = 38$ frames before text token 20, stranding $85 - 38 = 47$ tail frames; ARIA emits $\lfloor 19 \times 4.25 \rfloor = 80$ frames by text token 19, leaving just $5$!

</details>

<details>
<summary>🔑 Key Step</summary>

Enforcing $(N_{\mathrm{sp}} + 1)/N_{\mathrm{txt}} \le R_{\mathrm{global}}$ step by step:

- **Digit-dense ($R_{\mathrm{global}} = 1.25$)**: ARIA holds $0.0$ overshoot; fixed `1:2` jumps to $2.0$ on step 1, overshooting by $+0.75$ frames/token.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Slow expressive ($R_{\mathrm{global}} = 4.25$)**: Fixed `1:2` strands $47$ un-interleaved tail frames, whereas ARIA paces evenly and leaves only $5$.

</details>

<a id="e06-18"></a>

#### E06-18: ★ Multi-Constraint Omni Architecture Selection Audit

**Problem** `[hand math + system audit]`. Apply Eq. (6-33) to four deployment profiles. The five rows below use assumed values for the exercise. For deployment, verify memory use and first-audio latency on the target hardware at the intended concurrency, then check the exact model version and license.

| Candidate Model | VRAM $V$ (GiB) | TTFA (ms) | Max Audio $H_{\mathrm{aud}}$ (h) | Commercial Open | Audio Out |
|---|---:|---:|---:|:---:|:---:|
| **MiniCPM-o-4.5** | $10.5$ | $320$ | $0.50$ | Yes | Yes |
| **Qwen3-Omni-30B-A3B** | $64.0$ | $234$ | $0.67$ | Yes | Yes |
| **Qwen3.5-Omni-Flash-API** | $0.0$ (cloud) | $235$ | $10.00$ | No (closed) | Yes |
| **Gemma-4-E4B** | $6.5$ | $200$ | $0.0083$ | Yes | No |
| **Qwen2.5-Omni-3B** | $7.5$ | $650$ | $0.50$ | No (research) | Yes |

Four target profiles:

- **Profile 1 (Edge laptop)**: VRAM $\le 12\ \mathrm{GiB}$, TTFA $\le 500\ \mathrm{ms}$, audio $\ge 0.1\ \mathrm{h}$, commercial open weights, speech output;
- **Profile 2 (Single-GPU self-host)**: VRAM $\le 80\ \mathrm{GiB}$, TTFA $\le 250\ \mathrm{ms}$, audio $\ge 0.5\ \mathrm{h}$, commercial open weights, speech output;
- **Profile 3 (10-hour analysis)**: Cloud API permitted, TTFA $\le 1000\ \mathrm{ms}$, audio $\ge 10\ \mathrm{h}$, speech output;
- **Profile 4 (Edge short-command audio-to-text)**: VRAM $\le 8\ \mathrm{GiB}$, TTFA $\le 400\ \mathrm{ms}$, clip $\ge 0.005\ \mathrm{h}$ ($18\ \mathrm{s}$), commercial open weights, text output only.

<details>
<summary>💡 Hint</summary>

- **Sequential veto check**: Filter through "license $\to$ audio out $\to$ VRAM $\to$ TTFA $\to$ duration" in order instead of grabbing the smallest parameter count.
- **Common pitfall**: In Profile 1, `Qwen2.5-Omni-3B` looks tempting at $7.5\ \mathrm{GiB}$, yet fails *both* TTFA ($650 > 500\ \mathrm{ms}$) and commercial licensing!

</details>

<details>
<summary>🔑 Key Step</summary>

Intersecting all five constraints leaves one exact match per profile:

- **Edge laptop (12 GiB)**: **MiniCPM-o-4.5** ($10.5\ \mathrm{GiB}, 320\ \mathrm{ms}$); `Qwen2.5-Omni-3B` is double-vetoed by $650\ \mathrm{ms}$ TTFA and non-commercial license.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Single-GPU low-latency**: **Qwen3-Omni-30B-A3B** (hypothetical quantized footprint $64\ \mathrm{GiB}, 234\ \mathrm{ms}, 0.67\ \mathrm{h}$).
- **10-hour analysis**: **Qwen3.5-Omni-Flash-API** ($235\ \mathrm{ms}$ TTFA), the sole candidate reaching $10.0\ \mathrm{h}$.
- **Edge short-command audio-to-text**: **Gemma-4-E4B** ($6.5\ \mathrm{GiB}, 200\ \mathrm{ms}$, $30\ \mathrm{s} \approx 0.0083\ \mathrm{h}$ clip ceiling).

</details>

---

## Primary References and Further Reading

1. **Multi-Stream Factorization & Early Unified Models**: Copet, J., Kreuk, F., Gat, I., et al. (2023). *Simple and Controllable Music Generation* (MusicGen). `arXiv:2306.05284`; Zhang, D., Li, S., Zhang, X., et al. (2023). *SpeechGPT*. `arXiv:2305.11000`; Lu, J., Clark, C., Lee, S., et al. (2023). *Unified-IO 2: Scaling Autoregressive Multimodal Models with Vision, Language, Audio, and Action*. `arXiv:2312.17172`; Zhan, J., Dai, J., Ye, J., et al. (2024). *AnyGPT*. `arXiv:2402.12226`; Chameleon Team (2024). *Chameleon: Mixed-Modal Early-Fusion Foundation Models*. `arXiv:2405.09818`; Wang, X., Zhang, X., Luo, Z., et al. (2024). *Emu3: Next-Token Prediction is All You Need*. `arXiv:2409.18869`; Défossez, A., Mazaré, L., Orsini, M., et al. (2024). *Moshi*. `arXiv:2410.00037`; Royer, A., Böhle, M., de Marmiesse, G., et al. (2025). *Vision-Speech Models (MoshiVis)*. `arXiv:2503.15633`.
2. **Single-Stream Interleaving, Hybrid Heads & Speech Alignment**: Zeng, A., Du, Z., Liu, M., et al. (2024). *GLM-4-Voice*. `arXiv:2412.02612`; Huang, A., Wu, B., Wang, B., et al. (2025). *Step-Audio*. `arXiv:2502.11946`; Huang, A., Li, B., Wang, B., et al. (2025). *Step-Audio-AQAA*. `arXiv:2506.08967`; Wu, B., Yan, C., Hu, C., et al. (2025). *Step-Audio 2 Technical Report*. `arXiv:2507.16632`; Lin, B., Zhao, B., Zhang, B., et al. (2026). *StepAudio 3 Realtime Technical Report*. `arXiv:2609.14005`; KimiTeam, Ding, D., Ju, Z., et al. (2025). *Kimi-Audio Technical Report*. `arXiv:2504.18425`; Zhao, X., Xu, Z., Cheng, Q., et al. (2025). *MOSS-Speech*. `arXiv:2510.00499`.
3. **Thinker-Talker, TMRoPE & Progressive Alignment**: Wang, P., Bai, S., Tan, S., et al. (2024). *Qwen2-VL (M-RoPE)*. `arXiv:2409.12191`; Wang, X., Li, Y., Fu, C., et al. (2024). *Freeze-Omni*. `arXiv:2411.00774`; Fu, C., Lin, H., Wang, X., et al. (2025). *VITA-1.5*. `arXiv:2501.01957`; Luo, R., Lin, T.-E., Zhang, H., et al. (2025). *OpenOmni*. `arXiv:2501.04561`; Liu, Z., Dong, Y., Wang, J., et al. (2025). *Ola*. `arXiv:2502.04328`; Xu, J., Guo, Z., He, J., et al. (2025). *Qwen2.5-Omni Technical Report*. `arXiv:2503.20215`; Fang, Q., Zhou, Y., Guo, S., et al. (2025). *LLaMA-Omni2*. `arXiv:2505.02625`; Wang, C., Zhong, Z., Peng, B., et al. (2025). *MGM-Omni*. `arXiv:2509.25131`; Xu, J., Guo, Z., Hu, H., et al. (2025). *Qwen3-Omni Technical Report*. `arXiv:2509.17765`; Tongyi Fun Team, Chen, Q., Cheng, L., et al. (2025). *Fun-Audio-Chat Technical Report*. `arXiv:2512.20156`; Cui, J., Xu, B., Wang, C., et al. (2026). *MiniCPM-o 4.5: Towards Real-Time Full-Duplex Omni-Modal Interaction*. `arXiv:2604.27393`.
4. **Sparse MoE, Gated DeltaNet & Open Omni Ecosystem**: Yang, S., Kautz, J., & Hatamizadeh, A. (2024). *Gated Delta Networks: Improving Mamba2 with Delta Rule*. `arXiv:2412.06464`; Li, Y., Liu, J., Zhang, T., et al. (2025). *Baichuan-Omni-1.5 Technical Report*. `arXiv:2501.15368`; Microsoft, Abouelenin, A., et al. (2025). *Phi-4-Mini Technical Report*. `arXiv:2503.01743`; Inclusion AI, Gong, B., Zou, C., et al. (2025). *Ming-Omni*. `arXiv:2506.09344`; Dinkel, H., Li, G., Liu, J., et al. (2025). *MiDashengLM*. `arXiv:2508.03983`; Inclusion AI, Ma, B., et al. (2025). *Ming-Flash-Omni*. `arXiv:2510.24821`; Meituan LongCat Team, Wang, B., et al. (2025). *LongCat-Flash-Omni Technical Report*. `arXiv:2511.00279`; Amini, A., Banaszak, A., Benoit, H., et al. (2025). *LFM2 Technical Report*. `arXiv:2511.23404`; Xiaomi MiMo Core Team, Zhang, D., Wang, G., et al. (2025). *MiMo-Audio*. `arXiv:2512.23808`; Qwen Team (2026). *Qwen3.5-Omni Technical Report*. `arXiv:2604.15804`; Gemma Team, Abd, S. E., Aggarwal, V., et al. (2026). *Gemma 4 Technical Report*. `arXiv:2607.02770`; Qwen Team (2026). *Qwen3.8-Omni: Towards Native Omni-Modal Agents*. `arXiv:2609.25611`; Meta AI (2025). *The Llama 4 Herd: The Beginning of a New Era of Natively Multimodal AI Innovation* (official release blog; open weights exclude native audio: `https://ai.meta.com/blog/llama-4-multimodal-intelligence/`).
5. **Closed Commercial Frontier, Broadcast Sync & Speech Alignment**: Gemini Team, Georgiev, P., Lei, V. I., et al. (2024). *Gemini 1.5*. `arXiv:2403.05530`; OpenAI, Hurst, A., et al. (2024). *GPT-4o System Card*. `arXiv:2410.21276`; Comanici, G., Bieber, E., Schaekermann, M., et al. (2025). *Gemini 2.5*. `arXiv:2507.06261`; Li, E., Larsen, A. B. L., Zhang, C., et al. (2025). *Apple Intelligence Foundation Language Models: Tech Report 2025*. `arXiv:2507.13575`; Cuervo, S., Seto, S., de Seyssel, M., et al. (2025). *Closing the Gap Between Text and Speech Understanding in LLMs (SALAD)*. `arXiv:2510.13632`; Udandarao, V., Lu, Z., Chang, X., et al. (2025). *Data-Centric Lessons To Improve Speech-Language Pretraining (SpeLangy)*. `arXiv:2510.20860`; ITU-R Recommendation BT.1359-1 (1998) & EBU Recommendation R37 (2007).
