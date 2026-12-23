# Chapter 4: ASR, Post-ASR Text, Simultaneous Translation & Speaker Intelligence

🌐 [简体中文](../chapters/04_asr-translation-speaker.md) ｜ **English**

Building on Part I (Chapters 0–3)—signal math foundations, the rate-mismatch problem definition, continuous acoustic front-ends (Log-Mel and SSL encoders), and discrete neural codecs—we now enter Part II: **Single-Stream Listen & Speak to Unified Omni Backbone**. Rather than confronting multi-codebook omni architectures cold, we follow a natural pedagogical progression: **first how a single stream listens (Chapter 4: ASR), next how a single stream speaks (Chapter 5: TTS & Flow Matching), and finally how listening and speaking fuse into a multi-stream omni backbone (Chapter 6)**. This chapter tackles the three pillars of speech understanding: automatic speech recognition (ASR), simultaneous speech translation (S2TT / S2ST), and speaker intelligence (verification, diarization, and overlapped transcription).

Turning waveforms into production-ready text demands far more than acoustic modeling alone. Silence-induced caption hallucinations, missed rare brand names, flickering streaming hypotheses, inverse text normalization (ITN) errors on numeric idioms, and speaker track swaps during overlapped speech are the real bottlenecks that decide whether a speech system survives production deployment.

> **Chapter Roadmap ("From Point to Plane")**: This chapter traces the live speech-understanding signal chain across four stages—`§4.1 Hear the Words` (from CTC/RNN-T lattices to LLM-ASR) → `§4.2 Stabilize Streaming` (chunked endpointing, hotwords, silence hallucination defenses, and the post-ASR text layer) → `§4.3 Translate Live` (Wait-$k$/LAAL, adaptive read/write, and isochronic dubbing) → `§4.4 Track Who Spoke` (speaker verification, diarization, and overlapped transcription).

> **Prerequisites & Dual-Track Reading Guide**: This chapter belongs to **Gate 2b** and requires only [Chapters 0–2](02_acoustic-frontends-ssl.md) ([Chapter 3](03_neural-codecs-tokenizers.md) discrete codecs are optional for §§4.1–4.2). [§4.1.1](#sec-4-1-1) derives 1D CTC dynamic programming from scratch.
>
> - 🌱 **First-Pass Core Track (Track A Fast Path to Chapter 5)**: §4.1.1–§4.1.4 (CTC → RNN-T → Whisper AED → LLM-ASR paradigms and WER/CER edit distance) and §4.2.2 / §4.2.4 / §4.2.5 (hotword biasing, Post-ASR ITN—the exact inverse of Chapter 5's Pre-TTS G2P hygiene—and code-switching). Beginners can proceed directly to [Chapter 5 (TTS)](05_tts-speech-generation.md) right after §§4.1–4.2.
> - 🔬 **Second-Pass Optional & Advanced Track `[★★]`**: **§4.3 `[★★ Advanced]` Simultaneous Translation & Isochronic Dubbing** (Wait-$k$/LAAL/AlignAtt), **§4.4 `[★★ Advanced]` Speaker Verification & Diarization** (ECAPA-TDNN/PIT/DER/SOT), plus §4.1.5 open-source lineage and §4.2.1 / §4.2.3 `[★★]` + [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md).
>
> All pure-NumPy, zero-GPU kernels remain in frozen package [`ctc_rnnt_beam.py`](../codes/chapters/ch05/core/ctc_rnnt_beam.py) and [`s2st_waitk_diarize.py`](../codes/chapters/ch05/core/s2st_waitk_diarize.py); [`chapter05_experiments.py`](../codes/chapters/ch05/chapter05_experiments.py) accepts both canonical IDs `E04-01..E04-20` and legacy aliases `E05-01..E05-20`.

> **Companion Handbooks & Browser Labs**: Pair this chapter with [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md) for streaming ASR encoder and decoder source anatomy; explore [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) to see how acoustic frame compression affects tonal cue preservation, and [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) to test endpointing hangover versus live streaming speech turnaround latency.

> **Minimal Operational Metric Box #2 (Quick Lookup; Full Tables & Pitfalls in Chapter 15)**
>
> - **Word / Character Error Rate (used immediately in §§4.1–4.2)**: $\mathrm{WER} = (N_S + N_D + N_I)/N\ (\downarrow)$ and $\mathrm{CER}\ (\downarrow)$, defined from substitutions, deletions, and insertions divided by reference length $N$ (kept distinct from Chapter 3 discriminator $\mathcal{D}_\phi$). Cross-model comparisons require identical casing, punctuation, and disfluency normalizers (`→ Chapter 15`).
> - **Translation quality and lag (§4.3)**. $\mathrm{BLEU}\ (\uparrow)$ and $\mathrm{ASR\text{-}BLEU}\ (\uparrow)$ measure overlap with reference translations. $\mathrm{AL}/\mathrm{LAAL}\ (\downarrow)$ measure lag relative to a constant-rate schedule. LAAL adjusts for length bias and can still be negative.
> - **Multi-Talker Diarization & Transcription (expanded in §4.4)**: $\mathrm{DER} = (D_{\mathrm{miss}} + D_{\mathrm{fa}} + D_{\mathrm{conf}})/D_{\mathrm{ref}}\ (\downarrow)$ splits missed speech, false alarm, and speaker confusion durations; $\mathrm{cpWER}\ (\downarrow)$ minimizes edit distance over speaker permutations, while time-constrained $\mathrm{tcpWER}\ (\downarrow)$ adds a temporal collar $\Delta$ to block cross-time coincidences.

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures | Experiments / Exercises |
|---|---|---|---|
| CTC Lattice, RNN-T, TDT Frame-Skipping & LLM-ASR ([§4.1](#sec-4-1)) | Eq. (4-1)–Eq. (4-9) | Fig. 144, Fig. 25, Fig. 104, Fig. 26 | [`E04-01`](#e04-01)–[`E04-05`](#e04-05) |
| Chunked Streaming, Hotwords, Hallucination & Code-Switching ([§4.2](#sec-4-2)) | Eq. (4-10)–Eq. (4-17) | Fig. 27, Fig. 28, Fig. 105, Fig. 80b | [`E04-06`](#e04-06)–[`E04-11`](#e04-11), [`E04-19`](#e04-19), [`E04-20`](#e04-20) |
| Simultaneous Translation Policies & Isochronous Dubbing ([§4.3](#sec-4-3)) | Eq. (4-18)–Eq. (4-20) | Fig. 29 | [`E04-12`](#e04-12)–[`E04-14`](#e04-14) |
| Speaker Verification Margin, Diarization DER & PIT/SOT ([§4.4](#sec-4-4)) | Eq. (4-21)–Eq. (4-25) | Fig. 106 | [`E04-15`](#e04-15)–[`E04-18`](#e04-18) |

---

<a name="sec-4-1"></a>

## 4.1 Evolution of ASR Paradigms: CTC, RNN-T Lattice, AED, and LLM-ASR

Automatic speech recognition maps a length-$T$ acoustic feature sequence $\mathbf{X} = (\mathbf{x}_1, \dots, \mathbf{x}_T)$ to a length-$U$ token sequence $\mathbf{y} = (y_1, \dots, y_U)$ over a vocabulary $\mathcal{V}$ of characters, ideographs, or BPE subwords. From classical end-to-end models to 2025–2026 speech foundation models, industry systems have converged on four paradigms: **CTC**, **RNN-T / TDT**, **AED**, and **Encoder–Projector–LLM**.

A clear way to separate these four families is along two axes: strict temporal monotonicity and internal language modeling capacity. CTC and transducers (RNN-T / TDT) lock acoustic frames and text onto a monotonic lattice, whereas AED and LLM-ASR trade that hard monotonicity for global attention, rich semantic error correction, and instruction following.

<a name="sec-4-1-1"></a>

### 4.1.1 CTC Blank Collapsing, Greedy Mismatch, and Prefix Beam Search

Before writing alignment equations, inspect Figure 144 on the 5-frame word `"book"` to lock in the golden rule of the **Connectionist Temporal Classification (CTC)** collapse operator $\mathcal{B}$: blank $\varnothing$ (drawn as `"_"` in Figure 144) is not ordinary silence, but a mandatory separator distinguishing a held vowel from genuine doubled letters.

![Figure 144: CTC blank-collapsing rule and 5-frame trellis path tracing ("book" vs. "bok")](../figures_en/fig144_concept_ctc_trellis_collapse.png)

- **Correct collapse order (merge adjacent repeats $\to$ drop blank $\varnothing$)**: the green path `["b","o","∅","o","k"]` in Figure 144 has no adjacent duplicates, so dropping `∅` cleanly yields **`"book"`**; without a separating blank, `["b","o","o","k"]` merges adjacent `"o"`s into **`"bok"`**.
- **Fatal order trap (drop blank $\to$ merge repeats)**: deleting `∅` first makes the two `"o"`s collide and collapse into `"bok"`, destroying every doubled letter or repeated syllable.

Given $T$ encoder states $\mathbf{H} = \mathrm{Enc}(\mathbf{X})$, CTC assumes conditionally independent frame emissions and uses forward–backward dynamic programming over the blank-interleaved sequence $\mathbf{y}' = (\varnothing, y_1, \varnothing, \dots, y_U, \varnothing)$ (length $2U+1$) to sum all valid paths collapsing to $\mathbf{y}$ in $O(T\cdot U)$ time:

$$\begin{aligned}
P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) &= \sum_{\boldsymbol{\pi} \in \mathcal{B}^{-1}(\mathbf{y})} \prod_{t=1}^{T} P(\pi_t \mid \mathbf{h}_t) = \exp\!\bigl(\alpha_T(2U)\bigr) + \exp\!\bigl(\alpha_T(2U+1)\bigr), \\
\alpha_t(s) &= \ln P(y'_s \mid \mathbf{h}_t) + \ln \sum_{r \in \mathcal{N}(s)} \exp\!\bigl(\alpha_{t-1}(r)\bigr), \qquad \mathcal{N}(s) = \begin{cases} \{s, s-1, s-2\}, & s \ge 3 \wedge y'_s \ne \varnothing \wedge y'_s \ne y'_{s-2}, \\ \{s, s-1\}, & \text{otherwise}, \end{cases} \\
\frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{t,k}} &= P(k \mid \mathbf{h}_t) - \sum_{s:\, y'_s = k} \gamma_t(s), \qquad \gamma_t(s) = \exp\!\bigl(\alpha_t(s) + \beta_t(s) - \ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X})\bigr).
\end{aligned} \tag{4-1}$$

Here $\mathcal{L}_{\mathrm{CTC}} = -\ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X})$, with forward initialization $\alpha_1(1)=\ln P(\varnothing\mid\mathbf{h}_1)$, $\alpha_1(2)=\ln P(y_1\mid\mathbf{h}_1)$, and $-\infty$ elsewhere; see [Chapter 5 Eq. (5-23)](05_tts-speech-generation.md#sec-5-4-4) for the symmetric log-domain backward recursion $\beta_t(s)$ (defined there with 0-based indexing and excluding the current-frame emission, so $\gamma_t(s)$ sums $\alpha_t(s)+\beta_t(s)$ directly). The skip-2 move $s-2\to s$ requires $s\ge 3 \wedge y'_s\ne\varnothing \wedge y'_s\ne y'_{s-2}$ because skipping the blank between two identical symbols like `"o","o"` in `"book"` would illegally collapse them.

At frame $t$, all valid alignments partition disjointly across extended states $s\in\{1,\dots,2U+1\}$, so summing $\gamma_t(s)$ over every occurrence of symbol $k$—such as blank $\varnothing$ appearing $U+1$ times or repeated `'o'` in `"book"`—yields the exact posterior $Q_t(k)$ that frame $t$ emits $k$. On `[0.55, 0.45]` for $\mathbf{y}=(\mathrm{a})$, paths emitting `'a'` at $t=1$ sum to $0.2475+0.2025=0.4500$, giving $Q_1(\mathrm{a})=0.4500/0.6975\approx 0.6452$, $\partial\mathcal{L}_{\mathrm{CTC}}/\partial z_{1,\mathrm{a}}=-0.1952$, and $\partial\mathcal{L}_{\mathrm{CTC}}/\partial z_{1,\varnothing}=+0.1952$. Degenerate limits: $k\notin\mathbf{y}'\Rightarrow Q_t(k)=0$, and $T=U=1$ reduces to cross-entropy gradient $P(k\mid\mathbf{h}_1)-\mathbb{I}[k=y_1]$.

At inference time, **greedy decoding** picks the highest-probability symbol at each frame and applies $\mathcal{B}$, yielding the single best path $\arg\max_{\boldsymbol{\pi}} P(\boldsymbol{\pi} \mid \mathbf{X})$ rather than the highest-marginal transcript $\arg\max_{\mathbf{y}} P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X})$. In the 2-frame counterexample of `E04-02`, with vocabulary $\{\varnothing, \mathrm{a}\}$ and per-frame probabilities $[0.55, 0.45]$:

- **Greedy decoding**: selects the single top path $(\varnothing, \varnothing)$ with probability $0.55^2 = 0.3025$, collapsing to the empty string `""`.
- **Prefix beam search**: merges all three paths collapsing to `"a"`—namely $(\varnothing,\mathrm{a})$, $(\mathrm{a},\varnothing)$, and $(\mathrm{a},\mathrm{a})$—for a total marginal probability of $0.2475 + 0.2475 + 0.2025 = 0.6975$, more than double the empty string.

Why must **prefix beam search** split every candidate prefix $\ell$ into two probability tracks? Two alignments spelling `"a"` behave differently on the next `"a"`: a path ending in blank (probability $P_{\mathrm{b}}(\ell, t)$) extends `"a"` into `"aa"`, whereas a path ending in non-blank (probability $P_{\mathrm{nb}}(\ell, t)$) merges and stays at `"a"`. Letting $P(\ell, t) = P_{\mathrm{b}}(\ell, t) + P_{\mathrm{nb}}(\ell, t)$, with $\ell_{\mathrm{end}}$ the last character of $\ell$ and $\ell \oplus k$ appending $k$, yields:

$$\begin{aligned}
P_{\mathrm{b}}(\ell, t) &= P(\ell, t-1)\, P(\varnothing \mid \mathbf{h}_t), \\
P_{\mathrm{nb}}(\ell, t) &\mathrel{+}= P_{\mathrm{nb}}(\ell, t-1)\, P(\ell_{\mathrm{end}} \mid \mathbf{h}_t), \\
P_{\mathrm{nb}}(\ell \oplus k, t) &\mathrel{+}= \begin{cases}
P_{\mathrm{b}}(\ell, t-1)\, P(k \mid \mathbf{h}_t), & \text{if } k = \ell_{\mathrm{end}}, \\
P(\ell, t-1)\, P(k \mid \mathbf{h}_t), & \text{if } k \ne \ell_{\mathrm{end}}.
\end{cases}
\end{aligned} \tag{4-2}$$

Plugging the 2-frame counterexample `[0.55, 0.45]` step by step into Eq. (4-2) makes both tracks transparent (starting at $t=0$ with only `""` having $P_{\mathrm{b}}=1, P_{\mathrm{nb}}=0$):

| Step $t$ | Prefix $\ell$ | Blank-Ending $P_{\mathrm{b}}(\ell, t)$ | Non-Blank-Ending $P_{\mathrm{nb}}(\ell, t)$ | Total Marginal $P(\ell, t)$ |
|---|---|---|---|---|
| $t=1$ | `""` | $1 \times 0.55 = 0.5500$ | $0$ | $0.5500$ |
| $t=1$ | `"a"` | $0$ | $1 \times 0.45 = 0.4500$ | $0.4500$ |
| $t=2$ | `""` | $0.55 \times 0.55 = 0.3025$ | $0$ | $0.3025$ |
| $t=2$ | `"a"` | $0.45 \times 0.55 = 0.2475$ | $0.55\times 0.45 + 0.45\times 0.45 = 0.4500$ | **$0.6975$** |
| $t=2$ | `"aa"` | $0$ | $P_{\mathrm{b}}(\text{"a"},1)\times 0.45 = 0$ | $0.0000$ |

The bottom row highlights Eq. (4-2)'s precision: `"aa"` gets zero mass at $t=2$ because `"a"` at $t=1$ has not yet passed through a blank ($P_{\mathrm{b}}(\text{"a"}, 1)=0$). Instead, the new `"a"` merges back into `"a"` via the second line, lifting its total marginal probability to `0.6975`. Each frame starts with zero-initialized buckets $P_{\mathrm{b}}(\cdot,t)=P_{\mathrm{nb}}(\cdot,t)=0$ before $+=$ merges distinct precursors—such as `""` extending with `"a"` and `"a"` repeating `"a"`—into $P_{\mathrm{nb}}(\text{"a"}, 2)$. Practical decoders accumulate in log space with `logaddexp` to avoid underflow beyond $T>500$; overly narrow beams can prune high-marginal transcripts whose probability mass is split across unmerged paths.

In `E04-02`, running Eq. (4-2) with a sufficiently wide beam on the 3-frame CTC anchor matrix matches the `ctc_forward_logprob` reference in [`math_foundations.py`](../codes/chapters/ch00/core/math_foundations.py) to machine precision (error $5.55 \times 10^{-17}$). Still, no beam width can fix CTC's two structural limits: framewise conditional independence prevents an internal language model, and emitting at most one token per frame enforces $U \le T$.

<a name="sec-4-1-2"></a>

### 4.1.2 From 1D CTC to the 2D $(t,u)$ RNN-T Lattice

To break both CTC's conditional-independence assumption and its hard $U \le T$ length constraint, Graves (`arXiv:1211.3711`) introduced the **RNN-Transducer (RNN-T)**. Starting from 2D chessboard intuition and minimal hand-worked lattices, we derive its 2D alignment dynamic-programming equations below.

If 1D CTC is a conveyor belt moving strictly right along time, RNN-T is a 2D chessboard whose horizontal axis indexes acoustic frames $t$ and whose vertical axis indexes emitted text symbols $u$. At each grid cell, only two moves are legal: emitting blank $\varnothing$ means "this frame is finished, advance right to the next frame" ($t \to t+1$), while emitting a real token $y_{u+1}$ means "write one more token from the current frame and step up" ($u \to u+1$).

Because the model can step upward multiple times at a single acoustic frame, fast speech with more tokens than frames poses no obstacle. Equally important, every vertical step conditions on the entire text history already written.


Consider a minimal 2D lattice with $T=2$ frames and target $\mathbf{y}=(\mathrm{a})$ ($U=1$), indexed by $t=1,\dots,T$ and $u=0,\dots,U$. Starting at $(1,0)$, every valid alignment must take $T-1=1$ right step and $U=1$ up step to reach $(2,1)$, then emit a final terminating blank $\varnothing$ to exit the last frame. There are $\binom{T+U-1}{U} = \binom{2}{1} = 2$ valid paths:

1. **Path 1 (emit first, advance second)**: $(1,0)\xrightarrow{\mathrm{a}}(1,1)\xrightarrow{\varnothing}(2,1)\xrightarrow{\varnothing}\mathrm{END}$, with probability $P(\mathrm{a}\mid 1,0) P(\varnothing\mid 1,1) P(\varnothing\mid 2,1)$.
2. **Path 2 (advance first, emit second)**: $(1,0)\xrightarrow{\varnothing}(2,0)\xrightarrow{\mathrm{a}}(2,1)\xrightarrow{\varnothing}\mathrm{END}$, with probability $P(\varnothing\mid 1,0) P(\mathrm{a}\mid 2,0) P(\varnothing\mid 2,1)$.

Setting concrete values $P(\mathrm{a}\mid 1,0)=0.6,\ P(\varnothing\mid 1,0)=0.4$, $P(\varnothing\mid 1,1)=0.7$, $P(\mathrm{a}\mid 2,0)=0.5$, and $P(\varnothing\mid 2,1)=0.8$ gives the forward table below:

| Lattice Coordinate $(t,u)$ | Horizontal Incoming (from $t-1,u$ via $\varnothing$) | Vertical Incoming (from $t,u-1$ via $y_u$) | Forward Variable $\alpha(t,u)$ |
|---|---|---|---|
| $(1,0)$ | Initial state | — | $1.000$ |
| $(1,1)$ | — | $1.000 \times 0.6 = 0.600$ | $0.600$ |
| $(2,0)$ | $1.000 \times 0.4 = 0.400$ | — | $0.400$ |
| $(2,1)$ | $0.600 \times 0.7 = 0.420$ | $0.400 \times 0.5 = 0.200$ | $0.620$ |

Multiplying $\alpha(2,1)$ by the terminating blank $P(\varnothing\mid 2,1)=0.8$ yields $P_{\mathrm{RNN\text{-}T}}(\mathrm{a}\mid \mathbf{X}) = 0.620 \times 0.8 = \mathbf{0.496}$. This matches the direct sum of both paths, $0.6\times 0.7\times 0.8 + 0.4\times 0.5\times 0.8 = \mathbf{0.496}$, to the last digit.

In `E04-03`, we cross-check the forward DP against brute-force enumeration on both a $T=3, U=2$ lattice ($\binom{4}{2}=6$ paths) and a $T=2, U=3$ lattice ($U>T$, $4$ valid paths), obtaining a maximum log-probability discrepancy below $8.88 \times 10^{-16}$.


Following global notation rule `N1`, let $t \in \{1,\dots,T\}$ index acoustic frames and $u \in \{0,\dots,U\}$ index emitted text prefixes. RNN-T coordinates three neural components:

1. **Transcription Network (Acoustic Encoder)**: maps acoustic features to hidden vectors $\mathbf{h}_t = \mathrm{Enc}(\mathbf{X})_t \in \mathbb{R}^d$.
2. **Prediction Network (Autoregressive Internal LM)**: encodes only non-blank text history into $\mathbf{g}_u = \mathrm{Pred}(\langle\mathrm{bos}\rangle, y_1, \dots, y_u) \in \mathbb{R}^d$. Skipping blanks decouples time $T$ from text length $U+1$, letting $\mathrm{Enc}$ run in $O(T)$ and $\mathrm{Pred}$ in $O(U)$ before broadcasting into the $(T, U+1)$ grid instead of $O(TU)$ serial recurrent passes.
3. **Joint Network**: fuses acoustic and linguistic states at every 2D cell $(t,u)$ through a nonlinearity $\phi$ (typically $\tanh$ or $\mathrm{ReLU}$) and projects onto the augmented vocabulary $\mathcal{V}' = \mathcal{V} \cup \{\varnothing\}$:

$$\mathbf{z}_{t,u} = \mathbf{W}_{\mathrm{out}}\,\phi\!\left(\mathbf{W}_{\mathrm{enc}}\mathbf{h}_t + \mathbf{W}_{\mathrm{pred}}\mathbf{g}_u + \mathbf{b}\right), \qquad P(k \mid t, u) = \mathrm{softmax}(\mathbf{z}_{t,u})_k \tag{4-3}$$

Write $y(t,u) \triangleq P(y_{u+1} \mid t,u)$ for emitting the next target token at $(t,u)$ and $\varnothing(t,u) \triangleq P(\varnothing \mid t,u)$ for emitting blank. Define the forward variable $\alpha(t,u)$ as the total probability of all valid prefix paths reaching $(t,u)$ before emitting at $(t,u)$. Because the incoming step must come either from $(t-1,u)$ via a blank transition or from $(t,u-1)$ via a label transition, these two disjoint events give:

$$\begin{aligned}
\alpha(1, 0) &= 1, \\
\alpha(t, u) &= \alpha(t-1, u)\,\varnothing(t-1, u) + \alpha(t, u-1)\,y(t, u-1), \qquad (t,u) \ne (1,0), \\
P_{\mathrm{RNN\text{-}T}}(\mathbf{y} \mid \mathbf{X}) &= \alpha(T, U)\,\varnothing(T, U), \qquad \mathcal{L}_{\mathrm{RNN\text{-}T}} = -\ln P_{\mathrm{RNN\text{-}T}}(\mathbf{y} \mid \mathbf{X}).
\end{aligned} \tag{4-4}$$

Here out-of-bounds entries satisfy $\alpha(0,u) = 0$ and $\alpha(t,-1) = 0$. Analogously, define the backward variable $\beta(t,u)$ as the total probability of completing the remaining alignment from $(t,u)$ to termination:

$$\begin{aligned}
\beta(T, U) &= \varnothing(T, U), \\
\beta(t, u) &= \beta(t+1, u)\,\varnothing(t, u) + \beta(t, u+1)\,y(t, u), \\
\frac{\partial \mathcal{L}_{\mathrm{RNN\text{-}T}}}{\partial P(k \mid t, u)} &= -\frac{\alpha(t, u)}{P_{\mathrm{RNN\text{-}T}}(\mathbf{y} \mid \mathbf{X})}
\begin{cases}
\beta(t+1, u), & k = \varnothing, \\
\beta(t, u+1), & k = y_{u+1}, \\
0, & \text{otherwise}.
\end{cases}
\end{aligned} \tag{4-5}$$

**Backward boundary conditions and logit gradients**: Eq. (4-5) requires the terminal boundaries $\beta(T+1, U)=1$, $\beta(T+1, u<U)=0$, and $\beta(t, U+1)=0$; treating all out-of-bounds entries as zero would falsely zero out $\partial\mathcal{L}_{\mathrm{RNN\text{-}T}}/\partial\varnothing(T,U)$ instead of giving $-\alpha(T,U)/P_{\mathrm{RNN\text{-}T}}$. Applying the softmax Jacobian bridges Eq. (4-5) to logits: $\partial\mathcal{L}_{\mathrm{RNN\text{-}T}}/\partial z_{t,u,k} = P(k\mid t,u)\bigl[\gamma(t,u)-\xi_k(t,u)\bigr]$, where cell occupancy $\gamma(t,u)=\alpha(t,u)\beta(t,u)/P_{\mathrm{RNN\text{-}T}}$, $\xi_k(t,u)=\alpha(t,u)\beta(\text{next})/P_{\mathrm{RNN\text{-}T}}$ on legal transitions $k\in\{\varnothing, y_{u+1}\}$ (zero otherwise), and $P(k\mid t,u)\xi_k(t,u)$ is that edge's posterior occupancy. Implementations run $\alpha,\beta$ in log space via `logaddexp` to prevent underflow.

**Indexing and symbol mapping note**: Main-text equations follow global convention `N1` with 1-based time indices $t\in\{1,\dots,T\}$ and blank symbol $\varnothing$. In **Figure 105(a)** and the NumPy kernel `E04-03`, array indexing switches to 0-based $t\in\{0,\dots,T-1\}$ (endpoint $(T-1,U)$) and blank symbol $\varepsilon$—a pure coordinate shift by $1$ with identical mathematics.

**Degenerate-limit checks**: First, in the **fast-speech limit $U > T$**, CTC has zero valid paths, whereas Eq. (4-4) still admits exactly $\binom{T+U-1}{U} > 0$ valid alignments (`E04-03` verifies $4$ paths for $T=2, U=3$). Second, in the **empty-label limit $U=0$**, all vertical edges vanish and Eq. (4-4) reduces to the all-blank product $\prod_{t=1}^{T}\varnothing(t,0)$, matching 1D CTC.

Third, check **memory complexity**: the joint network materializes a 4D tensor of shape $(B, T, U+1, |\mathcal{V}'|)$. For $T=500, U=100, |\mathcal{V}'|=4096$, a single FP32 sample consumes roughly $800\ \mathrm{MiB}$. Production training therefore relies on `k2 / Pruned RNN-T`, evaluating the joint network only inside a narrow alignment band to cut VRAM by more than $10\times$.


Looking ahead to **Figure 105(a)**, every valid alignment traces a staircase path from bottom-left to top-right: horizontal segments consume acoustic frames, while vertical segments emit text tokens.

> **Failure Boundary**: Under extreme noise or out-of-distribution silence, standard greedy RNN-T decoding can trap itself in an infinite vertical loop emitting non-blank tokens on a single frame $t$. Production decoders must enforce a per-frame emission cap (such as `max_symbols_per_step = 5`) to force frame advancement.

<a name="sec-4-1-3"></a>

### 4.1.3 Token-and-Duration Transducer (TDT) Frame-Skipping Acceleration

Standard RNN-T staircases hide substantial wasted compute. Across a $12.5\ \mathrm{Hz}$ or $25\ \mathrm{Hz}$ acoustic sequence, most steps merely emit blank $\varnothing$ to inch the time pointer across long vowels or pauses. Because every single step invokes the joint network, decoding $T$ frames and $U$ tokens requires at least $T + U$ joint evaluations.

A 6-frame, 3-token trace makes frame-skipping concrete. On the 0-based lattice $t=0\dots 5,\ u=0\dots 3$ in **Figure 105(a)** emitting `"How / are / you"` (annotated with token-duration arcs `(How, d=1) → (are, d=2) → (you, d=2)`), standard RNN-T steps along the rust staircase through blanks for `8` moves, whereas **Token-and-Duration Transducer (TDT)** (Xu et al., `arXiv:2304.06795`) jumps directly across `(0,0) → (1,1) → (3,2) → (5,3)` in **`3` diagonal arcs**.

Mathematically, TDT factorizes the joint head into two conditionally independent distributions: a token distribution $P_{\mathrm{tok}}(v \mid t, u)$ and a discrete frame-skip duration distribution $P_{\mathrm{dur}}(d \mid t, u)$ over $d \in \{0, 1, \dots, D_{\max}\}$ (typically $D_{\max}=4$):

$$P(v, d \mid t, u) = P_{\mathrm{tok}}(v \mid t, u)\cdot P_{\mathrm{dur}}(d \mid t, u) \tag{4-6}$$

Transition rules generalize cleanly: emitting a non-blank token $v$ with duration $d \ge 0$ jumps diagonally to $(t + d, u + 1)$, whereas emitting blank $\varnothing$ enforces $d \ge 1$ (preventing zero-advance loops). Blank durations are renormalized over $d\ge 1$ as $P_{\mathrm{dur}}^{(\varnothing)}(d \mid t, u) = P_{\mathrm{dur}}(d \mid t, u) / (1 - P_{\mathrm{dur}}(0 \mid t, u))$ (or via a separate softmax over $d \ge 1$) before jumping horizontally to $(t + d, u)$. The forward recursion sums over all valid step sizes:

$$\begin{aligned}
\alpha_{\mathrm{TDT}}(t, u) &= \sum_{d=1}^{D_{\max}} \alpha_{\mathrm{TDT}}(t-d, u)\, P_{\mathrm{tok}}(\varnothing \mid t-d, u)\, P_{\mathrm{dur}}^{(\varnothing)}(d \mid t-d, u) \\
&\quad + \sum_{d=0}^{D_{\max}} \alpha_{\mathrm{TDT}}(t-d, u-1)\, P_{\mathrm{tok}}(y_u \mid t-d, u-1)\, P_{\mathrm{dur}}(d \mid t-d, u-1)
\end{aligned} \tag{4-7}$$

Eq. (4-7) initializes with $\alpha_{\mathrm{TDT}}(1,0)=1$ and zero out of bounds, terminating at the absorbing frame $T+1$ (0-based frame $T$ in `tdt_forward_logprob`): $P_{\mathrm{TDT}}(\mathbf{y}\mid\mathbf{X})=\alpha_{\mathrm{TDT}}(T+1, U)$. Paths enter that absorbing state either via a blank jump $d\ge 1$ from $(t,U)$ or a final non-blank jump from $(t,U-1)$ with $d=T+1-t\ge 1$, so the 3-arc trace reaching `(5,3)` on $t=0\dots 5$ in Figure 105(a) still needs one exit move—or `d=3` on the final token—to absorb into $t=6$.

**Degenerate-limit check**. Give blanks their own duration distribution. If the non-blank head puts all mass at zero, conditioning it on positive duration would divide by zero. Setting $D_{\max}=1$ with $P_{\mathrm{dur}}(d=0)=1$ for non-blank emissions and $P_{\mathrm{dur}}^{(\varnothing)}(d=1)=1$ for blank emissions collapses Eq. (4-7) term-for-term back to standard RNN-T Eq. (4-4).

In `E04-04`, this exact reduction yields `0.0` error. On a $T=100$-frame, $16$-token utterance, standard RNN-T needs $116$ joint evaluations, whereas $D_{\max}=4$ TDT needs only **$33$**—a $71.55\%$ reduction and **$3.515\times$** speedup—while producing word timestamps natively. This mechanism is the mathematical engine behind NVIDIA **Parakeet-TDT**'s leading throughput. However, over-predicted duration $d$ can leap past short function-word onsets and cause deletions, so production TDT caps $D_{\max}=4$ with fast-emission regularization.

<a name="sec-4-1-4"></a>

### 4.1.4 AED, Whisper Anatomy, and Encoder–Projector–LLM Architectures

Unlike monotonic CTC and RNN-T models, **Attention Encoder–Decoder (AED)** architectures generate the target text autoregressively via global cross-attention over encoder states:

$$P_{\mathrm{AED}}(\mathbf{y} \mid \mathbf{X}) = \prod_{u=1}^{U} P\!\left(y_u \;\middle|\; \mathbf{y}_{<u},\, \mathbf{H}\right), \qquad \mathcal{L}_{\mathrm{AED}} = -\sum_{u=1}^{U} \ln P\!\left(y_u \;\middle|\; \mathbf{y}_{<u},\, \mathbf{H}\right) \tag{4-8}$$

Acoustic encoders evolved across two generations: **Conformer** (Gulati et al., `arXiv:2005.08100`) sandwiches multi-head self-attention and depthwise separable convolutions inside Macaron $0.5\times$ feed-forward blocks to capture both global context and local phonetic structure. **FastConformer** (Rekesh et al., `arXiv:2305.05084`) increases front-end striding to $8\times$, compressing $100\ \mathrm{Hz}$ Mel frames to $12.5\ \mathrm{Hz}$ (roughly $2.8\times$ faster encoding) with optional local window attention for multi-hour audio.

Production systems also widely adopt **Hybrid CTC/AED joint training**, $\mathcal{L} = \lambda\mathcal{L}_{\mathrm{CTC}} + (1-\lambda)\mathcal{L}_{\mathrm{AED}}$ (commonly $\lambda \approx 0.3$), using the auxiliary CTC loss to enforce monotonic encoder representations and stabilize attention convergence.

**Deep Dive: Whisper AED Decoding (`arXiv:2212.04356`)**. OpenAI Whisper uses a standard Transformer encoder–decoder trained on 680k hours (expanded to 5M hours in v3) of weakly supervised multilingual audio. Three signature engineering choices govern its runtime behavior:

1. **Fixed 30-second Mel window**: 16 kHz audio is converted into 80-bin (128-bin in v3) log-Mel spectrograms ($10\ \mathrm{ms}$ hop, $3{,}000$ frames), downsampled by two strided convolutions to $50\ \mathrm{Hz}$ ($1{,}500$ frames), and combined with fixed 30-second absolute positional encodings.
2. **Multitask control-token prefix**: the decoder prefixes `<|startoftranscript|><|lang|><|transcribe/translate|><|notimestamps|>` to switch between language ID, transcription, English translation, and 20 ms quantized timestamp prediction.
3. **Inference defense heuristics**: lacking hard monotonic constraints, Whisper relies on a **compression-ratio threshold** (`zlib/gzip` byte ratio—for instance, looping `"Thank you for watching"` 20 times surges past `8.0`, well above `2.4`), a **no-speech probability threshold** (`no_speech_prob`), and **temperature fallback**. When an anomaly triggers, the decoder resamples along $0.0 \to 0.2 \to \dots \to 1.0$.

**Open data and recipes.** The CMU and ESPnet **OWSM** models use public corpora. The full **`OWSM v3.1`** (Peng et al., `arXiv:2401.16658`) uses E-Branchformer and trains on 180,000 hours across 151 languages. **`OWSM-CTC`** (`arXiv:2402.12654`) avoids autoregressive error feedback with an encoder-only CTC architecture. Check for repetitions and recognition errors even with CTC. **`OWSM v4`** (`arXiv:2506.00338`) cleans language labels and audio–text alignment in YODAS before combining it with earlier corpora.

![Figure 25: Matched-protocol Mandarin ASR CER comparison and long-silence hallucination VAD gating effect](../figures_en/fig25_ch05_ctc_vs_aed_wer.png)

**Three-Step Guide to Figure 25**:

1. **Start with panel `(a)` matched-protocol CER**: Architectures progress from CTC and NAR-CIF to AED and Enc–LLM (lower is better). On far-field reverberant `WenetSpeech-meeting` (hatched rust bars), multilingual `Whisper-v3` hits `18.9%`, whereas specialized `FireRed-LLM` cuts error **4×** down to `4.7%`.
2. **Inspect panel `(b)` long-silence hallucination risk**: Past the `10 s` vertical line of continuous silence or noise floor, un-gated AED (solid rust curve) loses its acoustic anchor and climbs past `80%`, while un-gated Enc–LLM (dashed amber) approaches `50%`.
3. **Check the safe floor at the bottom of panel `(b)`**: `FireRedVAD Gate + Enc–LLM` (blue dash-dot) and `Frame-Sync CTC / RNN-T` (green dotted) **nearly overlap along the bottom**, staying strictly inside the `< 3%` safe band—confirming that front-end VAD gating and monotonic frame-synchronous decoding both block silence hallucinations.

Recent speech recognition has moved further into the **Encoder–Projector–LLM** paradigm. Before the loss equation, trace a **5-second, 16 kHz utterance** through the full tensor-shape pipeline (matching **Figure 104** below):

$$\underbrace{[B,\, 80{,}000]}_{\text{5 s raw waveform}} \xrightarrow{\text{80-Mel, }10\ \mathrm{ms}} \underbrace{[B,\, 500,\, 80]}_{100\ \mathrm{Hz}} \xrightarrow{\text{Encoder }2\times\text{ conv}} \underbrace{[B,\, 250,\, 1280]}_{50\ \mathrm{Hz}} \xrightarrow{4\times\text{ stack + MLP}} \underbrace{[B,\, 63,\, d]}_{12.5\ \mathrm{Hz}}$$

Four compression steps shrink $80{,}000$ audio samples into just $63$ vectors ($80\ \mathrm{ms}$ per step, padding the final two frames into step 63)—roughly matching the $15\text{–}20$ spoken words in a 5-second clip—which prepend directly to the LLM and train with standard language-model cross-entropy:

$$\mathcal{L}_{\mathrm{LLM\text{-}ASR}} = -\sum_{u=1}^{U} \ln P_{\theta}\!\left(y_u \;\middle|\; \mathbf{p}_{\mathrm{ctx}},\, \mathrm{Proj}_\psi(\mathrm{Enc}_\phi(\mathbf{X})),\, \mathbf{y}_{<u}\right) \tag{4-9}$$

**SLAM-ASR** (`arXiv:2402.08846`, framework `arXiv:2601.09385`) freezes both the speech encoder and the LLM. After frame stacking, it trains only a projector with a ReLU between two linear layers. **Seed-ASR** (`arXiv:2407.04675`) stacks four frames from a self-supervised Conformer with about 2B parameters before passing them to an LLM. Against contemporary large ASR models on public tests, it reports relative reductions of $10\%\text{–}40\%$ in Chinese character error rate and English word error rate.

In `E04-05`, a rate-budget audit on 30-second audio illustrates the compression: $100\ \mathrm{Hz}$ Mel frames drop via $2\times$ convolution to $50\ \mathrm{Hz}$ ($1{,}500$ frames), and then via a $4\times$ or $8\times$ adapter to $12.5\ \mathrm{Hz}$ ($375$ tokens) or $6.25\ \mathrm{Hz}$ ($188$ tokens).

![Figure 104: Encoder-Adaptor-LLM ASR pipeline showing 5-second subsampling, three adapter topologies, and hotword ITN](../figures_en/fig104_concept_llm_asr_pipeline.png)

**Three-Step Guide to Figure 104**:

1. **Trace top stages `① → ③` for tensor subsampling**: A 5-second 16 kHz waveform passes `FireRedVAD` gating and 80-Mel extraction (`[B, 500, 80]`), drops via a 50 Hz encoder (`Whisper / SenseVoice / FastConformer`) to `[B, 250, 1280]` (`Qwen3-ASR`'s `180M/300M` Audio Transformer, AuT, instead subsamples `8×` directly to `12.5 Hz`), and shrinks in stage `③` to `[B, 63, d]`. Stage `③` compares three adapters: **A** Linear Stack + MLP (concatenating 4 adjacent frames), **B** Window Q-Former (`0.33 s` window $\times 1$ query $\to \sim 3\ \mathrm{Hz}$, `2310.13289`), and **C** 2-layer Transformer adapter.
2. **Follow stages `④ → ⑤` for contextual decoding and ITN**: Stage `④` concatenates `[Prompt | Hotword | Audio]` into a frozen or LoRA-tuned LLM, emitting `"two zero two six releases Qwen3"`. Stage `⑤` applies `REQUIRE-ITN` (`twenty twenty-six → 2026`), protects `FORBID-ITN` spans (keeping `"One Two Three"` intact), and runs punctuation plus hallucination suppression.
3. **Check both bottom engineering sidecars**: On the bottom left, an encoder-attached **auxiliary CTC branch** $\mathcal{L}=(1-\lambda)\mathcal{L}_{\mathrm{CE}}+\lambda\mathcal{L}_{\mathrm{CTC}}$ accelerates alignment and yields frame timestamps; on the bottom right, three streaming session modes trade off **native streaming** (`≈ 100 ms`), **windowed (fixed)**, and **accumulated (full)** accuracy.

Beyond 30-second windows, however, AED and LLM-ASR still face boundary word slicing and timestamp drift, addressed by three major production aligners:

| Long-Form & Forced Alignment System | Primary Source | Long-Audio Chunking (Multi-Hour) | Word-Level Timestamp Mechanism | Strengths & Boundaries |
|---|---|---|---|---|
| **WhisperX** | Bain et al., `arXiv:2303.00747` | Neural VAD splits and merges on natural pauses ($\le 30\ \mathrm{s}$), enabling batched inference (~$12\times$ speedup) | Discards native Whisper timestamps; aligns via external `wav2vec 2.0` phoneme model + DTW | Sharp word boundaries, but requires a per-language phoneme model |
| **NeMo Forced Aligner (NFA)** | Rastorgueva et al., Interspeech 2023 | `FastConformer-CTC` with local sliding-window attention scaling linearly past 1 hour | Decoupled Viterbi forced alignment over frame-level CTC logits for word/utterance bounds | Monotonic guarantee and industrial stability; requires matching CTC model |
| **Qwen3-ForcedAligner-0.6B** | Alibaba Qwen, `arXiv:2601.21337` | Native 3–5 min window; longer audio uses sequential chunking with offset tracking | **Non-autoregressive LLM slot filling**: inserts timestamp slots into text and predicts all bounds in one forward pass | No autoregressive drift; supports 11 languages and batched engine acceleration |

<a name="sec-4-1-5"></a>

### 4.1.5 2025–2026 Industrial and Open-Source Frontier Landscape (Protocol Split & Anchors)

Figure 26 and `E04-05` use six models from [Table 3 of the original eight-set study](https://arxiv.org/html/2510.06961v1). The [Qwen3-ASR-1.7B-hf card](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) reports `5.59%` on seven sets in June 2026. Keep this value out of both the eight-set ranking and the December nine-set ranking. See [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md), [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md), and [Chapter 15 §15.4](15_evaluation-benchmarks-selection.md#sec-15-4).

**Does an accurate transcript guarantee well-timed subtitles?** [Cohere Transcribe 2, §2.2](https://arxiv.org/html/2612.19230v1) (`arXiv:2612.19230v1`) first aligns a transcript on an 80 ms grid with an auxiliary CTC head. An optional boundary head refines starts and ends on a 10 ms grid. Chinese and Japanese use token-level timestamps. Grid spacing specifies where a boundary can fall. Compare predictions with annotated boundaries to measure error. The WER column below evaluates text. Check hardware and evaluation sets before comparing throughput.

| Model Anchor (Scale) | Architecture Route | Suite and WER (% $\downarrow$) | Throughput $\mathrm{RTFx}$ | License & Positioning |
|---|---|---|---|---|
| **Cohere Transcribe 2** (2B) | FastConformer + lightweight AED | 9-Set: **4.97** | $8{,}718\times$ (H200) | Apache-2.0, 14 languages. See the note for Nano |
| **Granite 5.0 TurboCTC** (470M) | Pyramidal Conformer + CTC | 9-Set: 7.41 | **$21{,}435\times$** (H200) | Apache-2.0; ultra-fast non-AR (`2609.20104`) |
| **Qwen3-ASR-1.7B** | AuT Encoder + Qwen3 | 9-Set: 6.15 | $836\times$ (H200) | Apache-2.0, 30 languages and 22 Chinese dialects (`2601.21337`) |
| **Canary-Qwen-2.5B** | FastConformer + Qwen3 | 8-Set: **5.63** | $418.28\times$ (A100) | CC-BY-4.0; legacy 8-Set frontier (`L04`) |
| **Granite-Speech-3.3-8B** | Conformer + 8B LLM | 8-Set: 5.74 | $145.42\times$ (A100) | Apache-2.0; legacy 8B LLM baseline (`2505.08699`) |
| **Parakeet-TDT-0.6B v2** | FastConformer + TDT | 8-Set: **6.05** | $3{,}386.02\times$ (A100) | CC-BY-4.0; frame-skipping example (`2304.06795`) |
| **Whisper-large-v3** (1.55B) | 32-Enc 32-Dec AED | 8-Set: 7.44 | $145.51\times$ (A100) | MIT; classic 99-language baseline (`2212.04356`) |

> December single-H200 throughput figures in the table pool only the seven public sets of the revised suite. `Cohere Transcribe 2` Nano (450M) reaches $20{,}472\times$ (9-Set `5.77%`). `Granite 5.0 TurboCTC` also reports `5.72%` on its paper 7-Set (`2609.20104` Table 3). `Parakeet-TDT v3` and `Canary-1B-v2` (`2509.14128`) support 25 languages. **Granary** (`2505.13404`) processed roughly one million hours of raw data and retained about 638,000 hours of pseudo-labeled ASR data. Under the same H200 seven-public-set snapshot, Parakeet v3 reaches `14,320×`. For split definitions see `HB-06` and [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json).

> **License Code Quick Card**: For definitions and commercial-use boundaries of four-layer license codes such as `L04` and `L21` in this chapter, see the [Chapter 1 §1.4.5 Four-Layer License Quick Card](01_problem-definition.md#sec-1-4-5).

Rather than memorizing dozens of checkpoints, start by grouping the ecosystem into four production specialties—Chinese & Eastern dialects, massively multilingual coverage, edge low-latency & hour-scale meetings, and commercial cloud anchors; for the full open-weight lineage and source anatomy, see [HB-02 ASR, TTS & Omni-Modal Model Source Handbook](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md).

<details>
<summary>📚 Further Reading: ASR Model Lineage & Paper Index Across Four Production Specialties (expand)</summary>

- **Chinese & Eastern dialect specialists**: **FireRedASR2S** (`arXiv:2603.10420`, Apache-2.0, full stack with `FireRedVAD/LID/Punc`) achieves `2.89%` average CER across four Mandarin suites. **SenseVoice** (`2407.04051`) also handles emotion recognition and audio event detection. **Fun-ASR** (`2509.12508`) targets streaming ASR, code-switching and hotword customization. **Dolphin** (`2503.20212`, 40 Eastern languages) and **GLM-ASR-Nano-2512** (low-volume whispered speech) round out the tier.
- **Massively multilingual coverage**: **Meta Omnilingual ASR** (`arXiv:2511.09690`, Apache-2.0) scales wav2vec 2.0 pretraining to 7B parameters across **1,600+ languages** with in-context few-shot onboarding.
- **Edge low-latency & hour-scale meetings**: **Moonshine v1/v2** (`2410.15608` / `2602.12241`, sliding-window streaming in v2, MIT by default except for some legacy non-English offline weights), **X-ASR Zipformer** (CPU `sherpa-onnx` dynamic `160–1920 ms` chunks), **Voxtral / Voxtral Realtime** (`2507.13264` / `2602.11298`, Apache-2.0, 40-min context and sub-second streaming), and **VibeVoice-ASR** (`2601.18184`, MIT, 7.5 Hz single-pass hour-scale meetings, see Chapter 17).
- **Commercial cloud anchors**: **ElevenLabs Scribe v3** (90+ languages, including clinical `Live Medical`; see Chapter 20) and **Google Chirp 3** (multilingual transcription and diarization).

</details>

![Figure 26: Open ASR Legacy 8-Set accuracy rank and accuracy-throughput Pareto frontier](../figures_en/fig26_ch05_open_asr_frontier.png)

**Three-Step Guide to Figure 26** (matched protocol with `E04-05`):

1. **Compare the six bars in panel (a).** Lower WER is better. Canary-Qwen-2.5B leads this subset at `5.63%`, followed by Granite Speech 3.3 8B (`5.74%`) and Phi 4 Multimodal Instruct (`6.02%`). The gap between Canary and Whisper-large-v3 (`7.44%`) is 1.81 percentage points.
2. **Check the trade-off in panel (b).** The WER axis is inverted. Moving right on the log RTFx axis means faster batch processing. Canary (`418.28×`) and Parakeet v2 (`3,386.02×`) form the frontier for these six models. Parakeet v2 processes about 23.27 times as much audio per second as Whisper-large-v3 (`145.51×`).
3. **Read the protocol note.** The [Open ASR v1.18.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) table reports nine-set WER of `4.97%` for Cohere Transcribe 2. Cohere (`8,718×`) and Granite TurboCTC (`21,435×`) follow the single-H200 protocol noted beneath the table above; keep them separate from earlier A100 records.

---

<a name="sec-4-2"></a>

## 4.2 Streaming Transcription, Hotword Biasing, Hallucination Suppression, and the Post-ASR Text Layer

Offline transcription is judged by average error rate, whereas live captions and Voice Agents live or die by time-to-first-token, endpointing, rare-entity recall, and filtering silence hallucinations or dirty text. Following the signal path of a real streaming pipeline, this section unpacks four defenses: chunked encoding and endpointing, contextual hotword biasing, silence-hallucination suppression, and the post-ASR text interface.

<a name="sec-4-2-1"></a>

### 4.2.1 [★★ Advanced] Streaming RNN-T $(t,u)$, Chunk-Causal LLM-ASR, and 3-Rule Endpointing

Standard Encoder–Projector–LLM pipelines are inherently offline: bidirectional encoder self-attention waits for the entire utterance before prefilling the LLM. Breaking this barrier requires co-designing three coupled streaming components:

1. **Chunk-causal encoding and state caching**: Use fixed-duration causal chunks (e.g. $160\text{–}1{,}280\ \mathrm{ms}$) and a bounded history window. Reusing encoder KV caches then keeps attention cost linear in the number of chunks, $O(T)$. **CUSIDE** (`arXiv:2203.16758`) recursively simulates right context at chunk boundaries to compensate for limited lookahead. **SpeechLLM-XL** (`arXiv:2410.03752`) uses CTC forced alignment to interleave `(audio chunk, aligned text)` for long-form streaming. **NIM4-ASR** (`arXiv:2604.18105`) reuses cross-chunk intermediate activations to reduce LLM streaming prefill latency.
2. **Continuous Integrate-and-Fire (CIF) and CTC-guided alignment**: To bridge framewise audio and tokenwise decoding, **CIF** (Dong & Xu, `arXiv:1905.11235`, the alignment engine behind Paraformer) predicts a scalar weight $\alpha_t = \sigma(\mathbf{w}^\top\mathbf{h}_t)\in(0,1)$ per frame and accumulates it along time, firing one output whenever the running sum crosses $\beta_{\mathrm{cif}} = 1.0$.

   A 5-frame toy trace reveals the **fire-and-carry** rule immediately: take $\alpha = [0.4,\, 0.4,\, 0.5,\, 0.4,\, 0.3]$ (sum $2.0$, matching 2 tokens). Frames 1–2 accumulate $0.4 + 0.4 = 0.8$; frame 3 adds $0.5$ to reach $1.3 \ge 1.0$, immediately splitting off $1.0 - 0.8 = 0.2$ to complete token 1 ($\tilde{\alpha}_{:,1}=[0.4, 0.4, 0.2, 0, 0]$).

   The leftover $0.5 - 0.2 = 0.3$ from frame 3 carries forward into token 2, where frames 4–5 add $0.3 + 0.4 + 0.3 = 1.0$ to fire token 2 ($\tilde{\alpha}_{:,2}=[0, 0, 0.3, 0.4, 0.3]$). This yields the CIF weighted aggregation and quantity loss:

    $$\mathbf{c}_i = \sum_{t} \tilde{\alpha}_{t,i}\,\mathbf{h}_t, \qquad \sum_{t} \tilde{\alpha}_{t,i} = 1, \qquad \mathcal{L}_{\mathrm{qua}} = \left|\sum_{t=1}^{T} \alpha_t - U\right| \tag{4-10}$$

3. **Emission policies and streaming modes.** Early emission can cause caption flicker, while waiting increases latency. A read/write policy can use **Monotonic Chunkwise Attention (MoChA, `arXiv:2601.22779`)** to segment speech dynamically. **F-DSM** (`arXiv:2610.04333`) separates waiting probability from text prediction. **X2Streaming-ASR** (`arXiv:2609.08672`) learns when to commit at each position and leaves committed text unchanged. Test native token streaming, fixed non-overlapping windows and cumulative re-decoding with confirmed prefixes separately. When comparing first-token latency and final error rates, specify whether end-of-utterance revisions are allowed.

Streaming ASR also needs an explicit rule deciding when an utterance has ended, avoiding infinite hangs or mid-pause cutoffs. In pure-CPU edge transducers (such as `sherpa-onnx` Zipformer), battle-tested **3-Rule Endpointing** is written directly as a Boolean predicate (verified in `E04-06`):

$$\mathrm{End}(s_{\mathrm{trail}}, h_{\mathrm{sp}}, d_{\mathrm{utt}}) =
\mathbb{I}\!\left[d_{\mathrm{utt}} \ge D_{\mathrm{ep},3}\right] \;\vee\;
\mathbb{I}\!\left[\neg h_{\mathrm{sp}} \wedge s_{\mathrm{trail}} \ge D_{\mathrm{ep},1}\right] \;\vee\;
\mathbb{I}\!\left[h_{\mathrm{sp}} \wedge s_{\mathrm{trail}} \ge D_{\mathrm{ep},2}\right] \tag{4-11}$$

Using typical conversational thresholds $D_{\mathrm{ep},1} = 1.8\ \mathrm{s}$, $D_{\mathrm{ep},2} = 0.45\ \mathrm{s}$, and $D_{\mathrm{ep},3} = 12.0\ \mathrm{s}$, four live dialogue states map cleanly to Eq. (4-11):

| Live Dialogue Moment | Speech Decoded $h_{\mathrm{sp}}$ | Trailing Silence $s_{\mathrm{trail}}$ | Utterance Length $d_{\mathrm{utt}}$ | Decision & Engineering Purpose |
|---|---|---|---|---|
| Silence after false wake-up | No | $1.85\ \mathrm{s}$ | $1.85\ \mathrm{s}$ | **Triggers Rule 1**: prevents idle microphone hang |
| Natural mid-sentence breath | Yes | $0.30\ \mathrm{s}$ | $2.40\ \mathrm{s}$ | **Keep listening**: avoids slicing sentence mid-thought |
| Pause after short utterance | Yes | $0.50\ \mathrm{s}$ | $2.60\ \mathrm{s}$ | **Triggers Rule 2**: commits `[final]` with low latency |
| Continuous 12 s monologue | Yes | $0.05\ \mathrm{s}$ | $12.10\ \mathrm{s}$ | **Triggers Rule 3**: flushes buffer before overflow |

![Figure 27: Streaming chunk latency vs. recognition accuracy and RNN-T vs. TDT frame-skipping step counts](../figures_en/fig27_ch05_rnnt_streaming_latency.png)

**Three-Step Guide to Figure 27**:

1. **Inspect panel `(a)` chunk lookahead vs. error rate**: On multi-chunk `X-ASR-zh-en` (160M Zipformer), the shaded region marks the `160–480 ms` low-latency live zone. Widening lookahead from `160 ms` to `Offline` gently improves clean `LibriSpeech clean` (green, `3.49% → 2.56%`) but cuts reverberant `WenetSpeech meeting` (rust, `10.47% → 7.06%`) dramatically—showing far-field noise relies heavily on right context.
2. **Compare panel `(b)` RNN-T vs. TDT decoder evaluations**: At `25 Hz` encoder rate plus `3.5 tok/s`, standard RNN-T (solid rust) exceeds `850` Joiner evaluations on a 30-second clip. TDT frame-skipping nearly halves steps at $d_{\max}=2$ (dashed blue), and $d_{\max}=4$ (`Parakeet-TDT` style, green dash-dot) **cuts Joiner steps by `≈ 59%`** by jumping across silence and steady vowels.
3. **Apply Audio Evaluation Red Line #3**: Any "real-time streaming" claim must disclose algorithmic lookahead chunk size (e.g., `160 ms` vs. `960 ms`), trailing endpoint threshold, and hardware plus concurrency.

<a name="sec-4-2-2"></a>

### 4.2.2 Contextual Hotword Biasing: Prompt Dilution, Trie Shallow Fusion, and TCPGen

General-purpose ASR struggles on long-tail proper nouns—contact names, generic drug names, code identifiers, and enterprise product lines. Production systems follow three main contextual-biasing tracks (plus streaming CTC word spotting) depending on list size and backbone architecture:

1. **LLM contextual prompting**: Inserting hotwords directly into the system prompt (as in Seed-ASR and Fun-ASR) requires zero architecture changes and resolves homophones via context. Beyond $100\text{–}500$ hotwords, however, attention dilutes sharply, inflating time-to-first-token and triggering **spurious hotword hallucinations**.
2. **Trie-constrained pointers and shallow fusion.** **CLAS** (`arXiv:1808.02480`) attends separately to biasing phrases. **TCPGen** (Sun et al., `arXiv:2109.00627`, graph extension `arXiv:2207.00857`) builds a subword trie. Equation (8) in the paper includes an out-of-list option and discounts its probability mass to obtain the effective pointer weight. Here $p_{\mathrm{gen}} \in [0,1]$ denotes the complementary weight on the base distribution $P_{\mathrm{base}}$. Normalize the pointer probabilities over valid continuations to obtain $P_{\mathrm{ptr}}$. Use the base model alone if no valid mass remains.

    $$P(y_u \mid \mathbf{y}_{<u}, \mathbf{X}, \mathcal{T}) = \left(1 - p_{\mathrm{gen}}\right) P_{\mathrm{ptr}}(y_u \mid \mathbf{y}_{<u}, \mathcal{T}) + p_{\mathrm{gen}}\, P_{\mathrm{base}}(y_u \mid \mathbf{y}_{<u}, \mathbf{X}) \tag{4-12}$$

    Picture Eq. (4-12) as a two-valve mixing faucet: when $p_{\mathrm{gen}}=0.4$, base probability is $0.15$, and Trie pointer probability is $0.95$, blending at a $4:6$ ratio yields $0.6\times 0.95 + 0.4\times 0.15 = 0.63$—boosting the hotword while preserving exact probability normalization.

    In pure CTC or RNN-T prefix beam search, the zero-parameter lightweight counterpart is **Trie shallow fusion with failure rollback**. Advancing through a Trie prefix adds $+\beta_{\mathrm{hw}}$ per token, but leaving the Trie or ending an utterance with an incomplete prefix must **immediately refund all prepaid bonuses**. Comparing hotword `"par"` against non-hotword `"pan"` at $\beta_{\mathrm{hw}}=0.5$ illustrates the rule:

    ```text
    Hotword Trie : root ──p(+0.5)──▶ pa(+0.5) ──r(+0.5)──▶ [par hit! keep +1.5]
    Rollback case: root ──p(+0.5)──▶ pa(+0.5) ──n(exits!)─▶ refund -1.0 → net bonus 0.0
    ```

    Experiment `E04-07` exposes the double-edged weight trade-off on a 3-frame toy case:

    - **Moderate bias $\beta_{\mathrm{hw}}=0.5$**: rescues hotword `"par"` (tokens `[1, 2, 3]`) under ambiguous acoustics while preserving zero false triggers on clearly spoken non-hotword `"bar"` (tokens `[4, 2, 3]`).
    - **Excessive bias $\beta_{\mathrm{hw}}=2.0$**: the cumulative $3 \times 2.0 = 6.0$ bonus overwhelms the acoustic log-likelihood gap $\ln(0.89/0.04) \approx 3.10$, overwriting a clear `"bar"` with false positive `"par"`.

3. **Hotword retrieval and calibration for large vocabularies.** Kong et al. (`arXiv:2512.21828`) retrieve the top $K$ candidates with GLCLAP and place them in the prompt. Their method, labeled GRPO, rewards both hotword matching and overall transcription accuracy. Chapter 13 and Appendix C `§23.1` cover reinforcement learning. **Streaming CTC word spotting** (`arXiv:2605.18222`) instead carries unfinished keyword paths across chunks and commits only stable segments. It works with CTC or RNN-T decoding.

<a name="sec-4-2-3"></a>

### 4.2.3 [★★ Advanced] Silence Hallucination Mechanisms, Attention Probes, and Hallucination Space Projection

In **Careless Whisper** (`arXiv:2402.08021`, ACM FAccT 2024), Koenecke et al. transcribed AphasiaBank recordings from speakers with aphasia and a control group. Across the sample, about $1\%$ of Whisper transcripts contained phrases or sentences absent from the recording. The researchers classified about $38\%$ of the hallucinations as explicitly harmful, including false associations and claims of authority. Hallucinations were more common for speakers whose recordings contained a larger share of non-vocal time.

Three checks can help diagnose hallucinations on non-speech. First, when acoustic evidence is weak, check whether the decoder relies heavily on previously generated text. Second, **Calm-Whisper** (Wang et al., `arXiv:2505.12969`) masked indices 1, 6 and 11 among 20 decoder self-attention head indices in Whisper-large-v3. The UrbanSound8K hallucination rate fell from $99.97\%$ to $24.10\%$, while LibriSpeech test-clean WER rose from $2.12\%$ to $3.57\%$. Third, if silence produces nearly identical frames, check whether **induction heads** continue patterns such as `[A][B]…[A] → predict [B]`.

Production and research defenses form three escalating layers:

1. **Front-end VAD gating and targeted head tuning**: Place a lightweight neural VAD (Silero VAD, FSMN-VAD, or FireRedVAD) ahead of every AED or LLM-ASR model to excise long silence, and disable cross-window history (`condition_on_previous_text=False`) on noisy segments. When single-model deployment is required, Calm-Whisper freezes over $99\%$ of weights and fine-tunes only those 3 aberrant self-attention heads on balanced non-speech data, suppressing silence hallucinations with minimal impact on normal WER.
2. **Inference-time attention probes and noise confidence calibration**: Waldendorf et al. (Findings ACL 2026) construct lightweight decoding probes from live cross-attention weights—specifically the attention mass on audio keys ($\mathrm{AUDIORATIO}$) and the normalized audio-attention entropy ($\mathrm{AUDIOENTROPY}$):

    $$\begin{aligned}
    \mathrm{AUDIORATIO} &= \sum_{j \in \mathcal{A}} w_j, \qquad \tilde{p}_j = \frac{w_j}{\mathrm{AUDIORATIO}}, \\
    \mathrm{AUDIOENTROPY}_{\mathrm{norm}} &= -\frac{1}{\ln |\mathcal{A}|}\sum_{j \in \mathcal{A}} \tilde{p}_j \ln \tilde{p}_j
    \end{aligned} \tag{4-13}$$

    During valid speech, attention focuses sharply on matching audio frames (`E04-08`: $\mathrm{AUDIORATIO}=0.84$, normalized entropy $0.7076$). Once silence hallucination begins, attention flees audio and flattens uniformly across audio keys ($\mathrm{AUDIORATIO}$ plunges to $0.12$, normalized entropy hits $1.0000$), letting the probe abort or re-decode in real time. Because end-to-end ASR also outputs overconfident $>0.7$ probabilities on wrong tokens at low SNR, selective temperature scaling is needed to curb expected calibration error (ECE; see **Figure 28(b)** below) before downstream agents trust misrecognized tokens.

3. **Training-free representation intervention — Hallucination Space Projection**: Build 2D geometric intuition first—if the $x$-axis is the "silence hallucination direction" $\mathbf{u}=(1,0)^\top$ and the $y$-axis is "true speech," projecting $\mathbf{h}=(3, 4)^\top$ via $\mathbf{h} - (\mathbf{u}^\top\mathbf{h})\mathbf{u} = (3,4)^\top - (3,0)^\top = (0,4)^\top$ erases the hallucination shadow while leaving the speech component untouched. In Whisper (`arXiv:2609.04561`), split non-speech calibration examples by whether they trigger hallucinations or yield correct empty transcripts. Subtract paired decoder states at a selected layer to form a difference matrix $\mathbf{H}_{\mathrm{cal}} \in \mathbb{R}^{N_{\mathrm{cal}} \times d}$, extract top-$r$ right singular vectors via SVD into an orthonormal basis $\mathbf{U} \in \mathbb{R}^{d \times r}$ ($\mathbf{U}^\top \mathbf{U} = \mathbf{I}_r$), and set projection strength to 1 for the following orthogonal projection.

$$\mathbf{P}_{\perp} = \mathbf{I}_d - \mathbf{U}\mathbf{U}^\top, \qquad \mathbf{h}' = \mathbf{P}_{\perp}\mathbf{h} = \mathbf{h} - \mathbf{U}\!\left(\mathbf{U}^\top\mathbf{h}\right) \tag{4-14}$$

**Orthogonal-projection self-check**: Using $\mathbf{U}^\top\mathbf{U}=\mathbf{I}_r$, direct expansion verifies idempotence $\mathbf{P}_\perp^2 = \mathbf{I}_d - 2\mathbf{U}\mathbf{U}^\top + \mathbf{U}(\mathbf{U}^\top\mathbf{U})\mathbf{U}^\top = \mathbf{P}_\perp$ and exact nulling $\mathbf{U}^\top\mathbf{h}' = \mathbf{U}^\top\mathbf{h} - (\mathbf{U}^\top\mathbf{U})\mathbf{U}^\top\mathbf{h} = \mathbf{0}$.

On the paper’s non-speech benchmarks, always-on and gated projection reduced the mean hallucination rate by **$92.21\%$** and **$88.05\%$** relative, respectively. Gating still raised LibriSpeech WER by 0.33–4.39 percentage points. A separate study steers audio encoder representations with sparse autoencoders (`arXiv:2606.07473`, see Chapter 7). In `E04-08` the two components are orthogonal by construction, so projection reduces hallucination-subspace energy from $2.4620$ to `0.0` and preserves **$100.0\%$** of speech energy.

**[Synthetic Mechanistic Audio]** Three deterministic listening clips synthesized by [`generate_ch05_audio.py`](../codes/chapters/ch05/examples/generate_ch05_audio.py) accompany this section, sharing a single export gain of `0.9308` without per-file peak normalization (lower playback volume before listening):

| Listening Clip (2.56 s, 16 kHz mono, shared gain 0.9308) | RMS / Peak (dBFS) | Exact Timestamp Listening Cues (Headphones Recommended) |
|---|---|---|
| [ch05_clean_speech_sim.wav](../codes/chapters/ch05/audio/ch05_clean_speech_sim.wav) | $-16.08$ / $-3.12$ | `0.10–2.46 s`: hear 5 clean low-pitch syllables ($f_0\approx 122\ \mathrm{Hz}$); notice crisp `25 ms` unvoiced plosive onsets and clean inter-syllable silences |
| [ch05_noisy_snr5_sim.wav](../codes/chapters/ch05/audio/ch05_noisy_snr5_sim.wav) | $-14.86$ / $-1.41$ | Whole-clip $+5.0\ \mathrm{dB}$ SNR band-limited noise floor; focus on `0.52–0.58 s` and `0.98–1.12 s` where noise fills gaps and masks soft consonant bursts |
| [ch05_silence_halluc_trigger.wav](../codes/chapters/ch05/audio/ch05_silence_halluc_trigger.wav) | $-22.89$ / $-3.05$ | Short phrase at `0.08–0.56 s`, followed by **`0.56–2.56 s` (2.0 s)** of faint 60/120 Hz mains hum (0.70–2.56 s RMS `-49.31 dBFS`), reproducing the un-gated AED hallucination zone |

> **Recompute SNR.** Subtract the clean waveform from the noisy one to recover the noise. The full 2.56 s gives 5.00 dB. Pooling only the syllable windows at 0.10–0.52, 0.58–0.98, 1.12–1.56, 1.64–2.04 and 2.12–2.46 s gives about 6.00 dB. The faint hum in the third clip tests a possible failure condition. Verify any transcription errors with an actual recognizer.

**Real-Voice Coarticulation and Reduction Listening Baseline (LibriVox, Public Domain Mark 1.0)**

> Lower headphone volume to a comfortable level before listening. These two real-speech excerpts from LibriVox `sestinas_1808_librivox` ([`001`](https://archive.org/download/sestinas_1808_librivox/sestinas_001_various_64kb.mp3) and [`002`](https://archive.org/download/sestinas_1808_librivox/sestinas_002_various_64kb.mp3)) (see [`MANIFEST.json`](../assets/audio/real_voice/MANIFEST.json)) contrast with the synthetic mechanistic probes above, illustrating natural coarticulation, unstressed function-word reduction, and breath pauses that challenge CTC greedy decoding versus language-model context.

| Real-Voice Clip (2.4 s, 16 kHz mono) | Source Offset & License | Acoustic Listening Cues | ASR Decoding Challenge |
|---|---|---|---|
| [rv_001_80.wav](../assets/audio/real_voice/rv_001_80.wav) | `sestinas_001`, offset `80 s` (PD Mark 1.0) | Natural coarticulation, consonant weakening, and breath pauses | Unconstrained CTC greedy decoding is prone to boundary merging or deletions |
| [rv_002_20.wav](../assets/audio/real_voice/rv_002_20.wav) | `sestinas_002`, offset `20 s` (PD Mark 1.0) | Reduced unstressed function words and tempo variation | Relies on language-model priors and wider attention context to disambiguate homophones |

<a name="sec-4-2-4"></a>

### 4.2.4 The Post-ASR Text Layer: DF-ASR Semantics-Aware ITN, Punctuation Restoration, and LCP Stabilizers

Many production Voice Agent failures arise not inside the acoustic model, but across the **post-ASR text interface** linking ASR to downstream LLMs. This thin layer shoulders three critical duties:

1. **Semantics-aware Inverse Text Normalization (ITN) and forbidden-span protection**: Acoustic models emit spoken words (`"December seventh, twenty twenty-six, three thirty p.m."`, `"twenty twenty-six dollars"`, `"three point one four"`), whereas tool calls, billing lookups, and captions require written forms (`"2026-12-07 3:30 PM"`, `"$2026"`, `"3.14"`). Traditional WFST engines (WeTextProcessing, NeMo Sparrowhawk) are fast and auditable but struggle with contextual ambiguity. **DF-ASR** (Zhang et al., `arXiv:2609.02901`) formalizes the **`REQUIRE-ITN` vs. `FORBID-ITN` protocol**: objective dates, currencies, percentages, and decimals must convert, whereas idioms (`"one in a million"`, `"back to square one"`), approximate phrases (`"three to five people"`), and quoted titles (`"One Two Three"` in **Figure 104**, or spoken `"twenty twenty-six"` in a brand/title span) must stay verbatim. Without `FORBID-ITN` gating, a naive numeral converter corrupts `"three to five people"` into `"35 people"` (`0%` protection, `3` errors in `E04-11`), whereas guarded ITN hits **`100%`** on both metrics. For streaming pipelines, Read-Tag-Write neural ITN (`arXiv:2610.19492`) performs incremental formatting on the fly.
2. **Streaming partial-hypothesis stabilizer**. In a queue $\mathcal Q_t$ of at most $W$ partials, $\mathrm{cnt}_W$ counts exact occurrences of each complete string. A string with at least $m_{\mathrm{vote}}$ votes can extend the committed prefix even before the window fills. Only a full window contributes its longest common prefix (LCP), computed character by character including spaces. Choose the longest extension, breaking ties by vote count and then by recency. At $W=m_{\mathrm{vote}}=2$ this gives LocalAgreement-2.

    $$\mathbf{c}_t = \arg\max_{\mathbf{p} \in \mathcal{C}_t,\, \mathbf{c}_{t-1} \preceq \mathbf{p}} |\mathbf{p}|, \qquad \mathcal{C}_t = \left\{\mathbf{c}_{t-1}\right\} \cup \left\{\mathbf{s} : \mathrm{cnt}_W(\mathbf{s}) \ge m_{\mathrm{vote}}\right\} \cup \left\{\mathrm{LCP}(\mathcal{Q}_t) : |\mathcal Q_t|=W\right\} \tag{4-15}$$

    Here $\preceq$ denotes the prefix relation. Tracing 5 steps of live flicker under `LocalAgreement-2` ($W=2, m_{\mathrm{vote}}=2$) shows why the committed zone never steps backward:

    | Step $t$ | Raw Hypothesis $\mathbf{h}_t$ | Sliding Queue $\mathcal{Q}_t$ ($W=2$) | $\mathrm{LCP}(\mathcal{Q}_t)$ | Committed Prefix $\mathbf{c}_t$ | Editable UI Preview Tail |
    |---|---|---|---|---|---|
    | 1 | `today` | `[today]` | Queue not full | `""` | `today` |
    | 2 | `today the` | `[today, today the]` | `today` | **`today`** | `the` |
    | 3 | `today tea` (flicker!) | `[today the, today tea]` | `today t` | **`today t`** | `ea` |
    | 4 | `today the wea` | `[today tea, today the wea]` | `today t` | **`today t`** | `he wea` |
    | 5 | `today the weather` | `[today the wea, today the weather]` | `today the wea` | **`today the wea`** | `ther` |

    Defining step erasure $e_t = |\mathbf{h}_{t-1}| - |\mathrm{LCP}(\mathbf{h}_{t-1}, \mathbf{h}_t)|$ and flicker rate $\frac{1}{T-1}\sum_{t=2}^{T}\mathbb{I}[e_t>0]$, running the $W=4, m_{\mathrm{vote}}=2$ stabilizer in `E04-09` drops raw flicker ($4$ rollbacks, $7$ erased characters) to `0`. Confirmation lag is bounded by $(W-1)\Delta t_{\mathrm{hop}}$ and shrinks whenever $m_{\mathrm{vote}}$ triggers early. Notice rows 3–5 above (`"today t"`, `"today the wea"`): raw character-level LCP can commit broken word fragments, so production space-delimited scripts snap char-LCP back to the preceding whitespace boundary before committing (word-level LocalAgreement-$n$).

3. **Punctuation restoration, verbatim fidelity, and chunk-seam stutter cleaning**: Spontaneous speech requires lightweight punctuation restoration for downstream sentence splitting and tool calls. For clinical dictation and pronunciation audits needing verbatim fillers and disfluencies, **CrisperWhisper** (`arXiv:2408.16589`; v2.0 `arXiv:2607.18934`) provides sharp verbatim timestamps—note its **four-layer license split (`L21`)**: **MIT** code versus **Non-Commercial Research** weights. Meanwhile, chunk-boundary seams often emit duplicated syllables (e.g., `"To-to-day-day"` → `"Today"` in **Figure 105(b)**); in CJK streaming pipelines, a `SAFE_REDUPLICATION_CHARS` allowlist collapses illegal seam stutters while preserving valid reduplicated terms (such as kinship and verb-reduplication forms in `E04-10`).

> **Cross-Chapter Bridge (ASR Forced Alignment → Chapter 5 §5.4.4 `CAPT / CTC-GOP`)**: The CTC forward–backward lattice and forced-alignment machinery established in §§4.1–4.2 also power **Computer-Assisted Pronunciation Training (CAPT)**. The complete derivation of segmentation-free **`GOP-SF`** (`arXiv:2507.16838`) and exercise `E05-17` live in [Chapter 5 §5.4.4](05_tts-speech-generation.md#sec-5-4-4) for immediate follow-up.

![Figure 28: Streaming partial-hypothesis stabilizer flicker-lag trade-off and noisy ASR confidence calibration reliability curves](../figures_en/fig28_ch05_post_asr_stabilizer.png)

**Three-Step Guide to Figure 28**:

1. **Read panel `(a)` dual-axis flicker vs. display lag**: The left rust axis plots prefix rollback flicker (lower is steadier), and the right blue axis plots mean display lag (lower is faster). Raw output (`W=1`) suffers `24.3%` flicker at `0 ms` lag; 2-frame LCP (`W=2, k=2`) slashes flicker to `5.2%` (`57 ms` lag), while `sherpa-mic` (`W=4, k=2`) reaches `3.0%` flicker at just `50 ms` lag.
2. **Inspect panel `(b)` noisy ASR overconfidence**: The x-axis bins ASR token confidence $\hat{p}$, the y-axis shows empirical accuracy, and the gray diagonal $y=x$ represents perfect calibration. Uncalibrated noisy ASR (solid rust, **`ECE = 0.110`**) sags far below the diagonal—at `0.85` reported confidence, true accuracy is only `~0.65`, creating the shaded overconfidence gap that triggers erroneous tool calls.
3. **Verify the green calibration gain**: Applying selective temperature scaling snaps the curve back onto $y=x$, dropping **`ECE` from `0.110` to `0.008`** (over $13\times$ reduction) so downstream voice agents can reliably threshold clarification prompts versus tool execution.

![Figure 105: 2D RNN-T lattice vs. TDT frame-skipping and streaming partial stabilizer with 3-rule endpointing](../figures_en/fig105_concept_rnnt_lattice_stabilizer.png)

**Three-Step Guide to Figure 105**:

1. **Read panel `(a)` 0-based 2D lattice (`t=0..5, u=0..3`)**: The rust staircase shows standard RNN-T stepping one blank $\varepsilon$ at a time (`8` steps total) to emit `"How / are / you"`. The teal curves show TDT jointly predicting token and duration—`(How, d=1) → (are, d=2) → (you, d=2)`—reaching `(5, 3)` in **`3` arcs** for a $2\text{–}5\times$ speedup.
2. **Follow stages `① → ②` in panel `(b)`**: Stage `①` passes `100 ms` Zipformer beam outputs (`paths=8`) through a 4-frame queue `[todayy, today, today, today]` to suppress single-frame flicker via Vote/LCP. Stage `②` runs the stutter cleaner (`To-to-day-day → Today`) while guarding valid reduplications on the `SAFE_REDUPLICATION` allowlist (`bye-bye / ha-ha / no-no`).
3. **Check stage `③` 3-rule endpoint trigger at bottom right**: Mirroring Eq. (4-11), Rule 1 (no-word silence $\ge 1.8\ \mathrm{s}$), Rule 2 (post-word silence $\ge 0.45\ \mathrm{s}$), and Rule 3 (max duration $\ge 12.0\ \mathrm{s}$) commit `[final]` and reset buffers cleanly (VAD, hallucination suppression, and ITN appear in **Figure 104**).

---

<a name="sec-4-2-5"></a>

### 4.2.5 Intra-Sentential Code-Switching, BPE Fertility, and Mixed-Error Alignment

In bilingual Mandarin–English conversation and global multilingual deployment, ASR and post-ASR pipelines face two coupled failure modes: **BPE token fertility imbalance** and **monolingual LM prior hijacking**. Let language $L$ average $\Phi_L$ subwords per content word at natural speaking rate $r_w$ (words/s) under audio token frame rate $f_r$ ($\mathrm{Hz}$), and let a clause of $N_{\mathrm{tot}}$ tokens ($u_{\mathrm{ind}}$ language-neutral digits/punctuation, $w_l$ words in language $l$) be scored by its **audio-to-text token ratio** $\rho_{\mathrm{a/t}}(L)$ and **Code-Mixing Index (CMI)**:

$$\rho_{\mathrm{a/t}}(L) = \frac{f_r}{r_w\,\Phi_L}, \qquad \mathrm{CMI} = 100 \times \left(1 - \frac{\max_{l} w_l}{N_{\mathrm{tot}} - u_{\mathrm{ind}}}\right) \tag{4-16}$$

At $f_r = 12.5\ \mathrm{Hz}$ and $r_w = 3.0\ \mathrm{words/s}$ (Exercise `E04-19`), English ($\Phi = 1.25$) gives $\rho_{\mathrm{a/t}} = 3.3333$; an 8-word ZH–EN clause with 5 Mandarin and 3 English words ($\mathrm{CMI} = 37.5\%$, $\Phi = 1.95$) drops to $2.1368$; and diacritic-heavy Yorùbá ($\Phi = 3.80$, $3.04\times$ English fertility) plunges to $1.0965$, breaking fixed English interleaving schedules. Degenerate CMI limits are $0\%$ for monolingual utterances, $50\%$ for balanced bilingual clauses, and $100(1-1/K)\%$ for balanced $K$-language clauses.

During autoregressive decoding, when a speaker embeds `sync` ($\ln P_{\mathrm{ac}} = -1.20$ vs. Mandarin homophone $-2.60$, so $\Delta_{\mathrm{ac}}=+1.40$), locking a monolingual Mandarin Language Identification (LID) prior ($\ln P_{\mathrm{LM}} = -5.40$ vs. $-1.40$, $\Delta_{\mathrm{LM}}=-4.00$) yields fusion margin $\Delta s(\gamma) = \Delta_{\mathrm{ac}} + \gamma\Delta_{\mathrm{LM}} = 1.40 - 4.00\gamma$. The margin flips at $\gamma_{\mathrm{crit}} = 1.40/4.00 = 0.35$, so $\gamma = 0.65$ drives English ($-4.71$) below the homophone ($-3.51$).

**Language Alignment Loss (LAL)** attaches a frame-level language head $\hat{l}_{t(u)}$ that restores $\Delta_{\mathrm{LM}}=+0.30>0$ (keeping $\Delta s(\gamma)>0$ for all $\gamma\ge 0$), though a 1–2 frame LID lag can still miss monosyllabic loans like `"PR"` or `"bug"`. Evaluation pairs LAL with character-plus-word **Mixed Error Rate (MER)** and **Semantics-Aware Error Rate (SAER, `arXiv:2506.00087`)**:

$$s_{\mathrm{LAL}}(y_u) = \ln P_{\mathrm{ac}}(y_u \mid \mathbf{X}) + \gamma \ln P_{\mathrm{LM}}\!\bigl(y_u \mid \mathbf{y}_{<u},\ \hat{l}_{t(u)}\bigr), \qquad \mathrm{MER} = \frac{N_{S,\mathrm{zh+en}} + N_{D,\mathrm{zh+en}} + N_{I,\mathrm{zh+en}}}{N_{\mathrm{char,zh}} + N_{\mathrm{word,en}}} \tag{4-17}$$

![Figure 80b: 12.5 Hz audio-to-BPE token length ratios across three languages and LAL code-switching acoustic alignment margin flip](../figures_en/fig80b_ch18_codeswitch_bpe_lal.png)

In Figure 80b, panel `(a)` shows Yorùbá's $3.04\times$ BPE fragmentation compressing the audio-to-text ratio threefold and tripling text decode steps, while panel `(b)` shows frame-level LAL flipping the English-over-homophone margin from $-1.20$ (pink error zone) to **$+1.595$** ($+2.795$ net gain) without altering the static BPE vocabulary. Exercise `E04-20` audits Eq. (4-17) MER vs. whitespace WER; Track B peers on tonal $f_0$ and cross-lingual dubbing live in [Ch. 3 §3.3.4](03_neural-codecs-tokenizers.md#sec-3-3-4) and [§4.3](#sec-4-3). Key 2023–2026 multilingual, dialect, and code-switching anchors are summarized below:

| Model or Benchmark Suite | Source & Year | Language & CS Coverage | Core Mechanism & Engineering Role |
|---|---|---|---|
| **Meta MMS / Omnilingual ASR** | `2305.13516` / `2511.09690` | **1,100+ → 1,600+ languages** | SSL backbone + lightweight adapters; `omniASR` scales open-weight ASR past 1,600 languages |
| **SenseVoice / Qwen3-ASR** | `2407.04051` / `2601.21337` | 50+ languages & major Chinese dialects | Non-autoregressive joint ASR+SER+AED; Qwen3-ASR covers Cantonese, Sichuanese, Wu & Min |
| **ASCEND / CS-Dialogue / SwitchLingua** | `2112.06223` / `2502.18913` / `2506.00087` | Spontaneous Mandarin–English and multilingual switching | ASCEND and CS-Dialogue contain 10.62 and 104 hours of dialogue respectively. SwitchLingua covers 12 languages in text and introduces `SAER` to combine semantic and form errors |
| **FLEURS / AfriSpeech-MultiBench / IndicVoices-R / MERaLiON** | `2205.12446` / `2511.14255` / `2409.05356` / `2412.09818` | Languages and regional accents | Parallel speech in 102 languages, African-accented English benchmarks, TTS training data in 22 Indian languages and a multilingual speech–text model for Singapore, respectively |


<a name="sec-4-3"></a>

## 4.3 [★★ Advanced] Speech Translation, Simultaneous Interpretation & Isochronic Dubbing: SeamlessM4T, AlignAtt, Hibiki & Seed-LiveInterpret 2.0

Cross-lingual real-time communication translates source speech into target text (**S2TT**) or directly synthesizes target speech (**S2ST**) while the speaker is still mid-sentence (**simultaneous interpretation**). This section develops simultaneous read/write policies, flagship S2ST systems, isochronic dubbing, and cross-lingual timbre fidelity, connecting [tonal collapse in §3.3.4](03_neural-codecs-tokenizers.md#sec-3-3-4) to [code-switching in §4.2.5](#sec-4-2-5).

<a name="sec-4-3-1"></a>

### 4.3.1 Cascade Bottlenecks and the Evolution of End-to-End Discrete-Unit & Delayed-Stream Paradigms

Classical speech translation cascades three independent stages (`ASR → Machine Translation (MT) → TTS`). Although modular and able to leverage top text LLMs, cascades suffer from three structural bottlenecks:

1. **Irreversible error propagation**: once front-end ASR drops a negation or corrupts a proper noun, downstream text MT cannot recover the truth from the waveform.
2. **Paralinguistic erasure**: the text-only bottleneck strips speaker timbre, pacing, emphasis, sarcastic intonation, and pause rhythm.
3. **Compounded triple buffering**: ASR endpoint wait, MT sentence reordering, and TTS playback buffering add sequentially, pushing end-to-end lag past $3\text{–}5\ \mathrm{s}$.

To break these cascade limits, end-to-end research evolved along two primary tracks. The first is the **UnitY2 direct discrete-unit paradigm**, exemplified by Meta **SeamlessM4T v2**: it encodes source speech, decodes target text as a semantic anchor, and then predicts discrete speech units via a non-autoregressive text-to-unit decoder driving a vocoder.

The second approach uses **multistream autoregression**. Following Google’s **AudioPaLM** (`arXiv:2306.12925`), Kyutai’s **Hibiki** (`arXiv:2502.03382`) processes source speech, translated text and target speech in a shared backbone. In the schematic timeline below, the two-frame offset of 160 ms is between Mimi’s acoustic codebooks and its first codebook. Translation also requires source context. Table 2 reports length-adaptive average lagging of 3.4 seconds on the French-to-English CVSS-C test set.

```text
3-Stage Cascade: [====== Wait full ASR (1.5 s) ======]──▶[MT (0.8 s)]──▶[TTS start (0.9 s)]  Total lag 3–5 s
Hibiki Streams : Source audio [a1][a2][a3][a4][a5]... (80 ms/step)
                 Target text      [t1][t2][t3][t4]... (delayed offset)
                 Target audio         [y1][y2][y3]... (2-frame inter-codebook offset = 160 ms, undone before decoding)
```

<a name="sec-4-3-2"></a>

### 4.3.2 [★★ Advanced] Wait-$k$ Policy, the AL Negative-Lagging Loophole, and Exact LAAL Derivation

At every micro-step, a simultaneous interpreter makes a binary choice: **READ** another source speech chunk for greater certainty, or **WRITE** the next target token to curb latency. Below we derive the canonical fixed **Wait-$k$** policy and the industry latency metrics **AL / LAAL**.

Picture a simultaneous interpreter shadowing a keynote speaker: after waiting for the first $k$ source chunks, the interpreter alternates writing one target word and reading one source chunk. That is **Wait-$k$**. Word order across languages, however, rarely aligns—Japanese, German, and Korean place key verbs at the end of a clause (SOV), whereas English and Mandarin place them near the start (SVO).

If $k$ is too small, the interpreter must speak before hearing the verb and ends up guessing; if $k$ is too large, listeners wait seconds in silence. Scoring latency fairly across models with different output lengths is equally subtle: a flawed metric lets a verbose (over-generating) or truncated (under-generating) system game a negative lag score.


First examine the word-order blind spot (`E04-12`). Take a 6-chunk Japanese SOV-to-English SVO example: the romanized SOV source `1:Watashi-wa / 2:kinou / 3:kouen-de / 4:tomodachi-to / 5:eiga-o / 6:mimashita` puts its main verb `mimashita` ("watched") at **chunk 6**, whereas the English SVO target `1:I / 2:watched / 3:a movie / 4:with my friend / 5:at the park / 6:yesterday` must emit `watched` at **step 2**. With $320\ \mathrm{ms}$ chunks and Wait-$k$ prefix $g(t) = \min(t + k - 1, |\mathbf{X}|)$:

- At $k=1$: $g(2) = 2 < 6$ (has heard only "I yesterday"—blind verb anticipation).
- At $k=3$: $g(2) = 4 < 6$ (still blind to the clause-final verb at chunk 6).
- Only at $k=5$ does $g(2) = 6$ reveal `mimashita`, driving first-word latency up to $5 \times 320 = \mathbf{1{,}600\ \mathrm{ms}}$.

Next verify the `AL` loophole by hand (`E04-13`). Let source duration be $|\mathbf{X}| = 10\ \mathrm{s}$ and reference translation length be $|\mathbf{y}^*| = 10$ words, so the ideal reference rate is $\gamma_{\mathrm{ref}} = |\mathbf{y}^*|/|\mathbf{X}| = 1.0\ \mathrm{word/s}$:

1. **Over-generation loophole (breaks $\mathrm{AL}_{\mathrm{ref}}$)**: A verbose model outputs $|\mathbf{y}| = 20$ words uniformly every $0.5\ \mathrm{s}$, giving $d(t) = 0.5t$ ($t_{\mathrm{cut}} = 20$). Scored with $\gamma_{\mathrm{ref}}=1.0$, $\mathrm{AL}_{\mathrm{ref}} = \frac{1}{20}\sum_{t=1}^{20}(0.5t - (t-1)) = 1 - 0.5 \times 10.5 = \mathbf{-4.25\ \mathrm{s}}$, absurdly rewarding rambling.
2. **Under-generation loophole (breaks $\mathrm{AL}_{\mathrm{hyp}}$)**: A lazy model truncates at $|\mathbf{y}| = 5$ words with $d(t) = [1,2,3,4,5]\ \mathrm{s}$ ($t_{\mathrm{cut}} = 5$). Scored with hypothesis rate $\gamma_{\mathrm{hyp}} = 5/10 = 0.5\ \mathrm{word/s}$, $\mathrm{AL}_{\mathrm{hyp}} = \frac{1}{5}\sum_{t=1}^{5}(t - 2(t-1)) = \frac{1}{5}(1+0-1-2-3) = \mathbf{-1.00\ \mathrm{s}}$, rewarding omission instead.
3. **LAAL in these two examples**: Setting $\gamma^* = \max(|\mathbf{y}|, |\mathbf{y}^*|) / |\mathbf{X}|$ gives $\gamma^* = 20/10 = 2.0$ for over-generation, yielding $\mathrm{LAAL} = \frac{1}{20}\sum_{t=1}^{20}(0.5t - 0.5(t-1)) = \mathbf{+0.50\ \mathrm{s}}$; and $\gamma^* = 10/10 = 1.0$ for under-generation, yielding $\mathrm{LAAL} = \frac{1}{5}\sum_{t=1}^{5}(t - (t-1)) = \mathbf{+1.00\ \mathrm{s}}$. Both examples now yield positive lag.


**Wait-$k$ / STACL** (Ma et al., `arXiv:1810.08398`) limits each prediction to a source prefix. Later work trains one model across multiple $k$ values (`arXiv:2005.08595`). DaP (`arXiv:2310.14853`) freezes the translation model and bases read/write decisions on how future input might shift the translation distribution. Following STACL and SimulEval notation, this subsection uses $t$ for target word index, whereas `§4.3.3` uses $(i,j)$ for target word and source frame.

$$g_{\mathrm{wait}\text{-}k}(t) = \min\!\left(t + k - 1,\; |\mathbf{X}|\right), \qquad P(\mathbf{y} \mid \mathbf{X}) = \prod_{t=1}^{|\mathbf{y}|} P\!\left(y_t \;\middle|\; \mathbf{y}_{<t},\, \mathbf{x}_{\le g(t)}\right) \tag{4-18}$$

For any simultaneous policy, let $d(t)$ be the cumulative source audio duration (or chunks) read when emitting target token $t$, and define the cutoff step $t_{\mathrm{cut}}(|\mathbf{X}|) = \min\{t \in \{1,\dots,|\mathbf{y}|\} : d(t) \ge |\mathbf{X}|\}$ (or $|\mathbf{y}|$ if never reached). Truncating once $d(t)\ge|\mathbf{X}|$ is essential because beyond $t_{\mathrm{cut}}$, $d(t)$ stays flat at $|\mathbf{X}|$ while $(t-1)/\gamma^*$ grows linearly, which would reward dumping words after speech ends. **Length-Adaptive Average Lagging (LAAL)** (Papi et al., `arXiv:2206.05807`) computes the target rate from the larger of hypothesis and reference lengths:

$$\begin{aligned}
\gamma^* &= \frac{\max\!\left(|\mathbf{y}|,\, |\mathbf{y}^*|\right)}{|\mathbf{X}|}, \\
\mathrm{LAAL}(\mathbf{X}, \mathbf{y}, \mathbf{y}^*) &= \frac{1}{t_{\mathrm{cut}}(|\mathbf{X}|)} \sum_{t=1}^{t_{\mathrm{cut}}(|\mathbf{X}|)} \left( d(t) - \frac{t - 1}{\gamma^*} \right).
\end{aligned} \tag{4-19}$$

**Algebraic loophole proof and degenerate limit**: Suppose a model emits $m=|\mathbf{y}|$ words at uniform rate $r$ with $d(t)=t/r$ for $t=1,\dots,m$ and $d(m)\le |\mathbf{X}|$, where $r=\gamma_{\mathrm{hyp}}$ models full-span over-generation and $r=\gamma_{\mathrm{ref}}$ models early-stopped under-generation. Summing yields $\mathrm{AL}(\gamma)=\frac{m+1}{2r}-\frac{m-1}{2\gamma}$, which turns negative whenever $\gamma < \frac{m-1}{m+1}r$—capturing both $\mathrm{AL}_{\mathrm{ref}}<0$ under over-generation and $\mathrm{AL}_{\mathrm{hyp}}<0$ under under-generation. Because $\gamma^*=\max(\gamma_{\mathrm{hyp}},\gamma_{\mathrm{ref}})\ge r$ in both regimes, $\mathrm{LAAL}\ge 1/r>0$ holds for these two schedules; when $|\mathbf{y}| = |\mathbf{y}^*|$, $\gamma^* = \gamma_{\mathrm{hyp}} = \gamma_{\mathrm{ref}}$ and all three metrics coincide.

For equal-length Wait-$k$ with $|\mathbf{X}|=|\mathbf{y}|=|\mathbf{y}^*|=10$ and $k=3$, the first $t_{\mathrm{cut}}=8$ terms are $d(t)-(t-1)=(t+2)-(t-1)=3$. All three metrics equal 3.0 (`E04-13`). **What if words come in bursts?** For five seconds of source speech and five words each in the output and reference, emit four words at second 1 and the last at second 5. At one word per second, the differences are $[1,0,-1,-2,1]$ seconds. All three averages equal $-1/5=-0.2$ seconds. The output leads the uniform schedule.

<a name="sec-4-3-3"></a>

### 4.3.3 [★★ Advanced] Adaptive Policies (AlignAtt / MMA / EMMA) and Standard Evaluation Suites

Because fixed Wait-$k$ cannot balance latency and anticipation across divergent word orders, adaptive policies inspect live source–target alignment before deciding whether to wait or speak. Research has converged along two complementary tracks: training-free attention-guided policies and fine-tuned differentiable monotonic attention.

1. **Training-Free Attention-Guided Policy — AlignAtt (Papi, Turchi, & Negri, `arXiv:2305.11408`)**: Rather than retraining offline speech-translation models from scratch, **AlignAtt** reads the cross-attention weights $\bar{\alpha}_{i,j}$ (averaged over alignment-sensitive heads/layers) of an off-the-shelf AED model (such as Whisper or SeamlessM4T in `SimulSeamless`, `arXiv:2406.14177`) across buffered audio frames $1 \dots J$. It locates the peak attended frame $j^* = \arg\max_{1 \le j \le J} \bar{\alpha}_{i,j}$: if $j^*$ falls inside the last $f$ unfinished audio frames, the policy emits `READ` to await right context; otherwise it emits `WRITE`:

    $$\mathrm{Policy}_{\mathrm{AlignAtt}}(i, J;\, f) = \begin{cases}
    \mathrm{READ}, & \text{if } J - \arg\max_{1 \le j \le J} \bar{\alpha}_{i,j} < f, \\
    \mathrm{WRITE}, & \text{otherwise}.
    \end{cases}$$

    Two lines of arithmetic make the rule clear: fix boundary window $f = 2$ frames. When $J = 6$ frames have arrived and peak attention sits at $j^* = 5$, $6 - 5 = 1 < 2$ (the target token still leans on the incoming syllable), so the policy chooses **`READ`**. After two more frames ($J = 8$) with peak still anchored at $j^* = 5$, $8 - 5 = 3 \ge 2$ confirms acoustic evidence is settled and immediately fires **`WRITE`**. Tuning $f$ sweeps the full latency–quality Pareto curve from one offline checkpoint at zero retraining cost.

2. **Fine-Tuned Differentiable Monotonic Attention — MMA and EMMA**: When simultaneous fine-tuning is feasible, **Monotonic Multihead Attention (MMA)** (Ma et al., `arXiv:1909.12406`) predicts a Bernoulli stop probability $p_{i,j} = \sigma(\mathrm{Energy}(\mathbf{s}_{i-1}, \mathbf{h}_j)) \in [0,1]$ per head: at target step $i$ and source step $j$, the head chooses `WRITE` with probability $p_{i,j}$ or `READ`s step $j+1$ with probability $1-p_{i,j}$.

Expected alignment weights $\alpha_{i,j}$ obey a monotonic Markov recursion. Here the auxiliary variable $q_{i,j} \triangleq \alpha_{i,j} / p_{i,j}$ has an intuitive physical meaning: the total probability of arriving at cell $(i,j)$ before deciding whether to stop. Only two paths reach $(i,j)$—either the prior target token already stopped in column $j$ ($\alpha_{i-1,j}$), or the current step arrived at $(i,j-1)$ and slid right without stopping ($(1 - p_{i,j-1})\,q_{i,j-1}$)—giving an **exact recursion free of $0/0$ singularities**:

$$\begin{aligned}
q_{i,1} &= \alpha_{i-1, 1}, \qquad q_{i,j} = \left(1 - p_{i, j-1}\right) q_{i, j-1} + \alpha_{i-1, j} \quad (j \ge 2), \\
\alpha_{i,j} &= p_{i,j}\, q_{i,j}, \qquad \sum_{j=1}^{|\mathbf{X}|} \alpha_{i,j} \le 1.
\end{aligned} \tag{4-20}$$

Tracing Row 1 of `E04-14` ($p_{1,:}=[0,\, 0.8,\, 0.5,\, 0.9]$) left to right verifies zero-entry stability: $q_{1,1}=1 \Rightarrow \alpha_{1,1}=0$ (skipped cleanly without dividing by zero), $q_{1,2}=(1-0)\cdot 1=1 \Rightarrow \alpha_{1,2}=0.8$, the remaining $0.2$ slides to $\alpha_{1,3}=0.1$, and $0.1$ slides to $\alpha_{1,4}=0.09$ (row sum $0.99$). **EMMA (Efficient Monotonic Multihead Attention)** (Ma et al., `arXiv:2312.04515`) supplies an unbiased, low-variance estimator that smoothly fine-tunes offline models into Meta SeamlessStreaming.

**Standard Simultaneous Evaluation Harnesses and Multilingual Benchmarks**. Fair cross-paper comparisons require shared streaming harnesses and canonical datasets:

- **SimulEval (`arXiv:2007.16193`, MIT)** evaluates simultaneous translation. A client executes a read/write policy. The server sends source input, receives translations and reports metrics such as `BLEU`, `AL` and **Differentiable Average Lagging (DAL)**. When comparing StreamSpeech, SeamlessStreaming and Hibiki, check how each system transcribes translated speech for `ASR-BLEU`, which timestamps enter `LAAL` and which evaluation version it uses.
- **CoVoST 2 (`arXiv:2007.10310`) and CVSS (`arXiv:2201.03713`).** `CoVoST 2` builds on Common Voice for speech-to-text translation from 21 languages into English and from English into 15. Both versions of `CVSS` share 1,153 hours of source speech in 21 languages. The synthesized English targets comprise 719 hours in one canonical voice for `CVSS-C` and 784 hours with source voice transfer for `CVSS-T`.
- **FLEURS (`arXiv:2205.12446`) and FLEURS-R (`arXiv:2408.06227`).** `FLEURS-R` restores the recordings with Miipher and retains parallel speech in 102 languages for tasks including low-resource speech synthesis.
- **BLASER 2.0 (Dale & Costa-jussà, ACL Anthology `2024.findings-emnlp.943`)**: Early S2ST relied on **ASR-BLEU**, which compounds ASR normalization noise and ignores voice quality. Meta **BLASER 2.0** scores source and target speech directly inside **SONAR** (~200 text languages and dozens of speech languages), supporting both reference-based and **reference-free quality estimation (QE)** without intermediate ASR.

![Figure 29: Wait-k AL length loophole, LAAL analytical correction, and fixed vs. adaptive monotonic read/write Pareto frontier](../figures_en/fig29_ch05_s2st_waitk_lagging.png)

**Three-Step Guide to Figure 29**:

1. **Inspect panel `(a)` for the `AL` length loophole**: The x-axis sweeps fixed Wait-$k$ lookahead (`0.32 s` per chunk), and the y-axis plots mean lag (seconds). When output is truncated ($|Y|=0.7|X|$), dashed red `AL_hyp` plunges below `0 s` at $k=1,2$ (`AL loophole: Short hyp < 0 s!`), whereas verbose output ($|Y|=1.3|X|$, dotted gold) inflates lag systematically.
2. **Follow the green diamonds**. The short translation has 14 words and the reference has 20. Equation (4-19) uses 20. With one word emitted per source chunk after the initial wait, the short translation’s LAAL matches the equal-length AL. For bursts, recompute each difference.
3. **Read the illustrative frontier in panel (b)**. Moving left reduces LAAL and moving up raises BLEU. A vertical slice near 1.5 seconds shows the advantage assigned to the adaptive policy in this illustration. To compare systems, match the language direction, test set, tokenization and latency clock.

<a name="sec-4-3-4"></a>

### 4.3.4 Flagship Anatomy: SeamlessM4T, StreamSpeech, Hibiki, and Seed-LiveInterpret 2.0

Source transcripts are used in two main ways. Du et al. (`arXiv:2409.19510`) train successively on ASR, speech-aided machine translation and joint transcription and translation. Hu et al. (`arXiv:2409.11538`) use **chain-of-thought speech translation (`CoT-ST`)** prompting. They first transcribe the source and then prompt the model with both the transcript and encoded speech. This improves mean BLEU by 2.4 points over speech-only prompting across six tasks. The table compares open and industrial S2TT/S2ST systems (see licensing in [`SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json)).

| Representative System | Primary Source | Coverage & Tasks | Core Architecture & Key Innovation |
|---|---|---|---|
| **AudioPaLM** | Google, `arXiv:2306.12925` | Multilingual S2TT / S2ST / ASR / TTS | Unifies PaLM-2 and AudioLM in a shared discrete vocabulary; text-LLM initialization unlocks zero-shot S2ST and voice transfer |
| **SeamlessM4T v1 / v2** | Meta FAIR, `2308.11596` / `2312.05187` | ~100 speech input / ~35 speech output languages | v1 uses **UnitY** to generate text, then predicts speech units autoregressively. v2 uses **UnitY2** with non-autoregressive T2U followed by HiFi-GAN. CC-BY-NC-4.0 weights |
| **SeamlessStreaming & Expressive** | Meta FAIR, `arXiv:2312.05187` | ~100-lang simultaneous / expressive S2ST | Embeds **EMMA** (`2312.04515`) into UnitY2 for dynamic read/write; pairs **Prosody UnitY2 + PRETSSEL** to transfer pace, pauses, and timbre |
| **Canary-1B-v2** | NVIDIA, `arXiv:2509.14128` | 25 European languages ASR + AST | 1B FastConformer + Transformer trained on **Granary** (`2505.13404`) plus additional data including human annotations; **CC-BY-4.0** commercial-OK |
| **StreamSpeech** | ICT CAS, `arXiv:2406.03049` | Streaming ASR + simultaneous S2TT & S2ST | Multi-task two-stage joint learning of translation content and read/write policies, synchronously emitting source text, target text, and target units |
| **Kyutai Hibiki** | Kyutai, `arXiv:2502.03382` | Real-time voice-preserving S2ST | **Delayed Streams Modeling (DSM)**: a single Transformer steps source audio, target-text CoT, and target audio at $80\ \mathrm{ms}$ Mimi frames on edge hardware |
| **Hibiki-Zero** | Kyutai, [`arXiv:2602.11072`](https://arxiv.org/abs/2602.11072v2) | Five simultaneous translation tasks into English | Sentence-aligned training teaches translation. GRPO then reduces lag while preserving translation quality, without word alignments. Evaluate voice transfer separately. See Chapter 13 for training |
| **Seed-LiveInterpret 2.0** | ByteDance, `arXiv:2507.17527` | ZH↔EN duplex voice-cloned SI | Combines large-scale pretraining with reinforcement learning. The abstract reports a roughly 70% reduction in average cloned-speech latency from nearly 10 s to about 3 s, with human-rated correctness above 70% in complex scenarios. Table 1 reports RealSI end-to-end Speech-to-Speech Length-Adaptive Average Lagging (FLAL) of 2.71 s for ZH→EN and 2.34 s for EN→ZH |

Tan et al. (`arXiv:2610.35042`) named their method **SimPOTrans** in version 1 and **SimEvolve** in version 2. It uses two stages of reinforcement learning to adapt offline speech translation models to simultaneous translation. The earlier name is distinct from the text preference optimization method SimPO.

<a name="sec-4-3-5"></a>

### 4.3.5 Isochronic Dubbing, Cross-Lingual Accent Leakage, and the Tonal-Language Bridge

When speech translation enters film localization, live video dubbing, and multilingual avatars, semantic fidelity and low latency are no longer enough. Production pipelines must solve two hard acoustic constraints: **duration-matched isochronic dubbing** and **cross-lingual voice preservation without accent bleed**.

**1. Isochronic Dubbing and Duration-Ratio Control**. In video dubbing, if translated speech duration $D_{\mathrm{tgt}}$ diverges from the on-screen actor's speaking window $D_{\mathrm{src}}$, viewers immediately spot lip-motion mismatch even when wording is accurate. Literature on **Isochrony-Aware NMT** (`arXiv:2112.08548`), **Isometric MT** (`arXiv:2112.08682`), and joint translation–timing optimization (`arXiv:2302.12979`) addresses different timing constraints. Isometric MT measures text length in characters, while isochrony-aware translation considers pauses and corresponding speech segment durations. Here we model dubbing timing with the following duration-ratio tolerance interval:

$$\rho_{\mathrm{iso}} = \frac{D_{\mathrm{tgt}}}{D_{\mathrm{src}}} \in [1 - \delta_{\mathrm{iso}},\; 1 + \delta_{\mathrm{iso}}], \qquad \delta_{\mathrm{iso}} \approx 0.10$$

Take English-to-German dubbing as a concrete case: `"No smoking"` takes just 3 syllables ($D_{\mathrm{src}}\approx 0.7\ \mathrm{s}$), whereas literal German `"Rauchen verboten"` expands to 5 syllables ($D_{\mathrm{tgt}}\approx 1.2\ \mathrm{s}$), blowing the ratio up to $\rho_{\mathrm{iso}}=1.71$.

Hitting the $\pm 10\%$ window coordinates three stages. First, translation models condition on **verbosity control tokens** so expansive languages pick tighter phrasing. Second, pause projection aligns phrasing to internal visual pauses exceeding $300\ \mathrm{ms}$. Third, synthesis invokes explicit duration-controlled TTS (such as IndexTTS 2 in Chapter 5 `§5.1.2` and lip-sync pipelines in Chapter 19), keeping residual tempo warping natural without pitch distortion.

**2. Cross-Lingual Zero-Shot Cloning and Accent Leakage**. An English rendition of a Mandarin prompt can preserve the speaker’s voice but misplace stress. Changing the reference may improve rhythm while shifting timbre. [S2ST-VoiceEval](https://huggingface.co/liangwenrui/S2ST-VoiceEval) scores speaker similarity between source and translated speech. Hold two renditions fixed, then repeat the comparison using a target-language recording of the same speaker. If the ranking reverses, report both conditions and ask bilingual listeners to judge timbre and accent separately.

Production S2ST and dubbing pipelines resolve this tension through **content–prosody–timbre factorization** (Meta `PRETSSEL` alongside Chapter 5 `§5.4.1` `FACodec` and `Vevo`, `arXiv:2502.07243`). In Vevo, a style reference guides autoregressive generation of content-style tokens. A timbre reference then guides a flow-matching model to generate acoustic representations. For cross-lingual dubbing, evaluate the target accent and source timbre separately.

> **Tone and code-switching**. If Mandarin tones sound alike, inspect low-bitrate $f_0$ contours using [Chapter 3 §3.3.4](03_neural-codecs-tokenizers.md#sec-3-3-4). If errors cluster at Mandarin–English switches, examine BPE expansion and frame-level LAL alignment in [§4.2.5](#sec-4-2-5). Try exercises `E03-19`–`E03-20` and `E04-19`–`E04-20`.

---

<a name="sec-4-4"></a>

## 4.4 [★★ Advanced] Speaker Verification, Speaker Diarization, and Overlapped Speech Recognition

Real meetings, call centers, and in-cabin assistants rarely feature a single isolated speaker. Answering "who is speaking," "during which seconds each person spoke," and "what each person said during simultaneous crosstalk" unites speaker verification (SV), diarization, and multi-talker overlapped ASR.

<a name="sec-4-4-1"></a>

### 4.4.1 Speaker Verification: ECAPA-TDNN, WavLM, and AAM-Softmax Hyperspherical Margins

Given an enrollment utterance $\mathbf{X}_{\mathrm{enr}}$ and a test utterance $\mathbf{X}_{\mathrm{test}}$, speaker verification extracts fixed-dimensional embeddings $\mathbf{e}_1, \mathbf{e}_2 \in \mathbb{R}^D$ and compares their cosine similarity $s = \mathbf{e}_1^\top\mathbf{e}_2 / (\|\mathbf{e}_1\|_2\|\mathbf{e}_2\|_2)$. Core backbones and open stacks include:

- **ECAPA-TDNN** (Desplanques et al., `arXiv:2005.07143`): combines 1D Res2Net multi-scale convolutions, Squeeze-and-Excitation (SE) channel attention, and attentive statistics pooling (weighted mean and standard deviation); an enduring lightweight backbone for verification and TTS speaker conditioning.
- **WavLM** (Chen et al., `arXiv:2110.13900`): pretrained with simulated noise and overlapped-speech denoising; fine-tuned WavLM is the standard high-accuracy verifier and referee encoder behind the TTS similarity metric `SIM-o`.
- **WeSpeaker** (Wang et al., `arXiv:2210.17016`): production PyTorch toolkit offering pretrained ResNet34/293, ECAPA-TDNN, and CAM++ checkpoints plus VoxCeleb and CN-Celeb recipes.

Why does ordinary Softmax fail open-set speaker verification? Standard cross-entropy stops as soon as known training speakers are barely separated, leaving wide intra-speaker scatter; live authentication, however, must separate unseen voices by squeezing every utterance from the same person into a tight hyperspherical cluster.

To enforce this margin, **Additive Angular Margin Softmax (AAM-Softmax / ArcFace)** (Deng et al., `arXiv:1801.07698`) $L_2$-normalizes embeddings $\mathbf{e}_i$ and class weights $\mathbf{w}_j$ onto the unit hypersphere; defining $\theta_{i,j} = \arccos(\hat{\mathbf{w}}_j^\top \hat{\mathbf{e}}_i)$, the loss adds an explicit angular penalty $m > 0$ (radians) to the true class $y_i$ with radius scale $s > 0$:

$$\mathcal{L}_{\mathrm{AAM}} = -\frac{1}{N}\sum_{i=1}^{N} \ln \frac{\exp\!\left(s\cos(\theta_{i, y_i} + m)\right)}{\exp\!\left(s\cos(\theta_{i, y_i} + m)\right) + \sum_{j \ne y_i} \exp\!\left(s\cos\theta_{i, j}\right)} \tag{4-21}$$

**Geometric intuition and degenerate-limit check**: Because $\cos(\cdot)$ decreases strictly on $[0, \pi]$, $\theta_{i,y_i} + m \le \pi$ guarantees $\cos(\theta_{i,y_i} + m) < \cos\theta_{i,y_i}$, compacting intra-speaker clusters on the unit hypersphere. When $\theta_{i,y_i}+m > \pi$, $\cos(\theta+m)$ turns increasing, so implementations (`s2st_waitk_diarize.py`) substitute the linear monotonic fallback $\cos\theta_{i,y_i} - m\sin(\pi-m)$ across $[0,\pi]$; setting $m = 0$ recovers scaled cosine Softmax exactly.

In `E04-15`, placing the true prototype at $0^\circ$, sample at $35^\circ$, and nearest impostor at $75^\circ$ ($40^\circ$ gap, $s=16$) gives $m=0$ loss $0.355948$ (exact `0.0` error against analytic cosine cross-entropy). Adding $m=0.2\ \mathrm{rad}$ (~$11.46^\circ$) raises loss to **$1.490109$**, forcing the encoder to tighten same-speaker angles.

Offline verification is governed by **Equal Error Rate (EER)** and **Minimum Detection Cost Function (minDCF)**. For decision threshold $\theta$, let $\mathcal{P}_{\mathrm{fa}}(\theta)$ be the false-acceptance rate on impostors (score $\ge \theta$) and $\mathcal{P}_{\mathrm{fr}}(\theta)$ the false-rejection rate on genuine trials (score $< \theta$):

$$\mathrm{EER} = \mathcal{P}_{\mathrm{fa}}(\theta^*) = \mathcal{P}_{\mathrm{fr}}(\theta^*), \qquad \mathrm{minDCF} = \min_{\theta}\Big[ C_{\mathrm{miss}}\, P_{\mathrm{tgt}}\, \mathcal{P}_{\mathrm{fr}}(\theta) + C_{\mathrm{fa}}\,(1 - P_{\mathrm{tgt}})\,\mathcal{P}_{\mathrm{fa}}(\theta) \Big] \tag{4-22}$$

In high-security banking voice authentication, the genuine prior $P_{\mathrm{tgt}}$ is often set to $0.01$, and accepting an impostor ($C_{\mathrm{fa}}$) is far costlier than prompting a retry ($C_{\mathrm{miss}}$), making `minDCF` more informative than `EER`. Cross-system evaluations report normalized $\mathrm{minDCF}_{\mathrm{norm}} = \mathrm{minDCF}/\min(C_{\mathrm{miss}}P_{\mathrm{tgt}}, C_{\mathrm{fa}}(1-P_{\mathrm{tgt}}))$ (used in `E04-15`), so a trivial always-reject or always-accept rule scores $1.0$.

<a name="sec-4-4-2"></a>

### 4.4.2 [★★ Advanced] Four Generations of Speaker Diarization and Permutation-Invariant Training (PIT)

Speaker diarization answers "who spoke when." Before tracing four architectural generations, anchor every method on one **4-second two-speaker barge-in clip** (matching the top bar of **Figure 106** below): at `0.0 s` Speaker A says `"Meeting tomorrow at 10 AM..."`, at `1.2 s` Speaker B cuts in with `"Yeah, bring the budget"`—creating a clean **overlap across `[1.2, 2.5] s`**—and at `3.0 s` Speaker A replies `"Sure, no problem"`. All four generations tackle how to label these overlapping tracks:

1. **Generation 1: End-to-End Neural Diarization & PIT (EEND / SA-EEND, `1909.05952`, `1909.06247`)**: Models diarization as $T \times S$ framewise binary classification, handling overlaps natively and adding Encoder-Decoder Attractors (EDA) for variable speaker counts. Because tracks A and B have no canonical order—swapping outputs is equally valid—fixed-order cross-entropy feeds destructive gradients to an accurate model. **Permutation-Invariant Training (PIT)** minimizes loss over all $S!$ permutations $\pi \in \mathfrak{S}_S$ (just 2 pairings for $S=2$):

    $$\mathcal{L}_{\mathrm{PIT}}(\hat{\mathbf{Y}}, \mathbf{Y}) = \min_{\pi \in \mathfrak{S}_S} \frac{1}{TS} \sum_{t=1}^{T}\sum_{s=1}^{S} \mathrm{BCE}\!\left(\hat{y}_{t, \pi(s)},\; y_{t, s}\right) \tag{4-23}$$

    In `E04-16`, swapping two accurate channels inflates fixed-order BCE to **$1.915142$**, whereas PIT locks onto permutation `[1, 0]` and restores **$0.083382$**. Because Eq. (4-23) decomposes additively over speaker pairs, the Hungarian algorithm cuts exact permutation search from $O(S!)$ to $O(S^3)$, yet pure EEND still suffers cross-window stitching ambiguity on long meetings.

    **4-Frame Two-Speaker Overlap PIT $2!=2$ Permutation Worked Table (matching the 4 s meeting timeline & Fig. 106)**

    Discretize the 4 s meeting into $T=4$ one-second macro-frames ($t=1,2,3,4\ \mathrm{s}$) for $S=2$ speakers: `A` speaks solo in $0\text{–}1\ \mathrm{s}$ and overlaps with `B` in $1\text{–}2\ \mathrm{s}$; `B` speaks solo in $2\text{–}3\ \mathrm{s}$; and $3\text{–}4\ \mathrm{s}$ is silence. Suppose the network separates both voices cleanly, **except Track 1 emits `B` and Track 2 emits `A`**:

    | Frame $t$ & Ground-Truth Event | Target $(y_A, y_B)$ | Output $(\hat{y}_1, \hat{y}_2)$ | Identity $\pi_{\mathrm{id}}=(1\to A, 2\to B)$ Frame BCE | Swap $\pi_{\mathrm{swap}}=(1\to B, 2\to A)$ Frame BCE |
    | :--- | :---: | :---: | :--- | :--- |
    | $t=1$ ($0\text{–}1\ \mathrm{s}$, solo A) | $(1, 0)$ | $(0.1, 0.9)$ | $-\ln 0.1 + (-\ln 0.1) = 2.3026 + 2.3026 = \mathbf{4.6052}$ | $-\ln 0.9 + (-\ln 0.9) = 0.1054 + 0.1054 = \mathbf{0.2107}$ |
    | $t=2$ ($1\text{–}2\ \mathrm{s}$, A+B overlap) | $(1, 1)$ | $(0.9, 0.9)$ | $-\ln 0.9 + (-\ln 0.9) = 0.1054 + 0.1054 = \mathbf{0.2107}$ | $-\ln 0.9 + (-\ln 0.9) = 0.1054 + 0.1054 = \mathbf{0.2107}$ |
    | $t=3$ ($2\text{–}3\ \mathrm{s}$, solo B) | $(0, 1)$ | $(0.9, 0.1)$ | $-\ln 0.1 + (-\ln 0.1) = 2.3026 + 2.3026 = \mathbf{4.6052}$ | $-\ln 0.9 + (-\ln 0.9) = 0.1054 + 0.1054 = \mathbf{0.2107}$ |
    | $t=4$ ($3\text{–}4\ \mathrm{s}$, silence) | $(0, 0)$ | $(0.1, 0.1)$ | $-\ln 0.9 + (-\ln 0.9) = 0.1054 + 0.1054 = \mathbf{0.2107}$ | $-\ln 0.9 + (-\ln 0.9) = 0.1054 + 0.1054 = \mathbf{0.2107}$ |
    | **Total (mean over $TS=8$ entries)** | — | — | Sum $9.6318$, mean $\mathcal{L}(\pi_{\mathrm{id}}) = \mathbf{1.2040}$ | Sum $0.8429$, mean $\mathcal{L}(\pi_{\mathrm{swap}}) = \mathbf{0.1054}$ ($\mathbf{11.4\times}$ lower) |

    Overlap frame $t=2$ and silence frame $t=4$ yield identical BCE under both permutations; the single-speaker frames $t=1$ and $t=3$ drive the optimal assignment. Accumulating per-frame BCE for every track-speaker pair $(i, s)$ across all $T$ frames forms the $2\times 2$ pairwise cost matrix $\mathbf{C}_{i,s}$ (here $C_{1,A}=C_{2,B}=4.8159$ and $C_{1,B}=C_{2,A}=0.4214$), turning minimum-cost permutation selection into a linear assignment problem solvable by the Hungarian algorithm in $O(S^3)$ rather than $S!$. By contrast, Gen-3 **Sortformer** eliminates permutations altogether by pinning `Speaker 1 := earliest onset` (forcing Track 1 at $t=1$ to be `A`).

2. **Generation 2. Local powerset segmentation and cross-window clustering**. Each frame selects one speaker subset. With $S$ speakers and at most $K_{\max}$ active, there are $\sum_{k=0}^{K_{\max}}\binom{S}{k}$ classes including silence. Two speakers yield silence, A, B and both. [DiariZen §II](https://arxiv.org/html/2409.09408v3) (`arXiv:2409.09408`) uses four speakers with two active at most, giving $1+4+6=11$ classes. WavLM Base+ and four Conformer blocks segment windows. Constrained agglomerative hierarchical clustering (AHC) keeps same-window speakers apart. The [early pyannote.audio paper](https://arxiv.org/abs/1911.01255v1) describes the modules. The [4.0 release notes](https://github.com/pyannote/pyannote-audio/releases/tag/4.0.0) document the switch from AHC to variational Bayesian HMM clustering (VBx) in `community-1`.
3. **Generation 3: Arrival-Time Deterministic Ordering (NVIDIA Sortformer)**: Instead of enumerating $S!$ permutations, offline **Sortformer v1** (`arXiv:2409.06656`) assigns IDs deterministically by **first-speech arrival time**—in our 4-second clip, Speaker A (`0.0 s`) permanently owns `Track 1` and Speaker B (`1.2 s`) owns `Track 2`—supervised via **Sort Loss**. Online **`Streaming Sortformer v2 / v2.1`** (`arXiv:2507.18446`) adds an arrival-order cache (AOSC + FIFO), surpassing `200× RTFx` and feeding streaming Parakeet ASR. **License check (`L04`)**: only legacy offline v1 used `CC-BY-NC-4.0`; **`v2` (`CC-BY-4.0`)** and **`v2.1` (`NVIDIA Open Model License`)** are **commercial-OK**.
4. **Generation 4: LLM-Collaborative Diarization, Hour-Scale Single-Pass ASR & TS-ASR**: **DiarizationLM** (`arXiv:2401.03506`) applies **Transcript-Preserving Speaker Transfer (TPST)** via an LLM to fix speaker boundaries without changing words; **SpeakerLM** (`arXiv:2508.06372`) and **VibeVoice-ASR** (`arXiv:2601.18184`, MIT, $7.5\ \mathrm{Hz}$ continuous tokenizer) unify long-form diarization and ASR; **Target-Speaker ASR (TS-ASR)** injects an enrolled voiceprint to transcribe only the target voice amid crosstalk.

<a name="sec-4-4-3"></a>

### 4.4.3 Overlapped Speech Serialized Output Training (SOT) and Multi-Talker Evaluation

Roughly $10\%\text{–}20\%$ of meeting and telephone conversation time involves overlapped talkers. Classical PIT separation networks are capped at a fixed head count $S$, and isolated channels cannot exploit conversational continuity—such as Speaker B directly answering Speaker A's question.

**Serialized Output Training (SOT)** (Kanda et al., `arXiv:2003.12687`) offers an elegant single-stream solution: without altering decoder topology or capping speaker counts, it orders all utterances strictly by **onset timestamp** $t_{\mathrm{start}}^{(1)} \le t_{\mathrm{start}}^{(2)} \le \dots \le t_{\mathrm{start}}^{(M)}$ separated by a speaker-change token $\langle\mathrm{sc}\rangle$.

On our 4-second meeting clip, dual-track crosstalk flattens cleanly into `A: Meeting tomorrow at 10 AM... <sc> B: Yeah, bring the budget <sc> A: Sure, no problem <eos>`, written generally as:

$$\mathbf{y}_{\mathrm{SOT}} = \Big( y_1^{(1)}, \dots, y_{L_1}^{(1)},\; \langle\mathrm{sc}\rangle,\; y_1^{(2)}, \dots, y_{L_2}^{(2)},\; \langle\mathrm{sc}\rangle, \dots,\; y_{L_M}^{(M)},\; \langle\mathrm{eos}\rangle \Big) \tag{4-24}$$

Recasting multi-talker overlap into single-stream conditional sequence prediction lets an autoregressive decoder share cross-speaker context and plug directly into speech-LLM pipelines (see [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md) for open-source implementations).

<details>
<summary>📚 Further Reading: LLM-SOT Evolution & Multi-Talker Serialization Papers (expand)</summary>

Trained with standard cross-entropy, the decoder attends directly to Speaker 1's transcript while transcribing overlapped Speaker 2. This paradigm integrates naturally with speech LLMs: **LLM-SOT** (`arXiv:2408.17431`) outperforms the cited AED baselines on the AMI evaluation set and simulated LibriMix; **SA-SOT** (`arXiv:2403.02010`) adds token-level speaker similarity matrices for rapid turn exchanges; **SOP** (`arXiv:2509.04488`) extracts serialized prompts and improves recognition in two- and three-talker LibriMix tests; and role-labeled SOT (`arXiv:2506.10349`) upgrades anonymous $\langle\mathrm{sc}\rangle$ to explicit tags like `[Doctor]` and `[Patient]`.

</details>

![Figure 106: Multi-talker ASR and diarization paradigms comparing PIT permutation matching, SOT serialization, and Sortformer onset ordering](../figures_en/fig106_concept_sot_pit_diarization.png)

**Three-Step Guide to Figure 106**:

1. **Start at the dual-track mixed input bar**: Track A (`0.0 s` and `3.0 s`) and Track B (`1.2 s` barge-in) collide inside the red dashed **`Overlap [1.2, 2.5] s`** box.
2. **Compare the three solutions left to right**: `① PIT` emits parallel heads and searches permutations $\pi$, capping speaker count $S$ and risking cross-window ID swaps; `② SOT` orders utterances by onset time with `<sc>` separators (`A: Tomorrow... <sc> B: Budget... <sc> A: OK`), fitting multi-talker LLM-ASR with unbounded $S$; `③ Sortformer / Powerset` fixes `Track 1 = First (A)` and `Track 2 = Second (B)` by arrival order while predicting mutually exclusive powerset states `{A} | {A,B} | {B} | {A}`.
3. **Audit outputs with both metrics below**: Both diarization and single-stream SOT must pass `DER` and time-constrained `tcpWER` together to catch missed overlaps and cross-turn timestamp drift.

**Multi-talker evaluation and hidden loopholes (MeetEval, `arXiv:2307.11394`; survey `arXiv:2508.02112`)**. Verify the exact definitions and failure modes of three standard metrics:

$$\begin{aligned}
\mathrm{DER} &= \frac{D_{\mathrm{miss}} + D_{\mathrm{fa}} + D_{\mathrm{conf}}}{D_{\mathrm{ref}}}, \\
\mathrm{cpWER} &= \frac{\min_{\pi} \sum_{r} \mathrm{ED}\!\left(R_r,\, H_{\pi(r)}\right)}{\sum_{r} |R_r|}, \qquad
c_{\mathrm{tcp}}(i,j) = \begin{cases}
\mathbb{I}[w_i \ne \hat{w}_j], & |t_i - \hat{t}_j| \le \Delta, \\
\infty, & |t_i - \hat{t}_j| > \Delta.
\end{cases}
\end{aligned} \tag{4-25}$$

Under the optimal 1-to-1 speaker mapping, let $n_{\mathrm{ref},t}$, $n_{\mathrm{hyp},t}$, and $n_{\mathrm{corr},t}$ denote reference, hypothesized, and matched active speaker counts at frame $t$ (hop $\Delta t$). Then $D_{\mathrm{miss}}=\sum_t\max(n_{\mathrm{ref},t}-n_{\mathrm{hyp},t},0)\Delta t$, $D_{\mathrm{fa}}=\sum_t\max(n_{\mathrm{hyp},t}-n_{\mathrm{ref},t},0)\Delta t$, $D_{\mathrm{conf}}=\sum_t(\min(n_{\mathrm{ref},t},n_{\mathrm{hyp},t})-n_{\mathrm{corr},t})\Delta t$, and $D_{\mathrm{ref}}=\sum_t n_{\mathrm{ref},t}\Delta t$, so heavy false alarms can push DER above $100\%$. When $S_{\mathrm{hyp}}\ne S_{\mathrm{ref}}$, `cpWER` pads empty transcripts to $S_{\max}=\max(S_{\mathrm{ref}}, S_{\mathrm{hyp}})$ before taking $\min_\pi$.

1. **Unbreakable overlap DER floor for single-speaker clustering (`E04-17`)**: In a $100$-frame meeting where Speaker A talks for the first $60$ frames and Speaker B for the last $60$ frames, $20$ central frames overlap (total reference speech $120$ frames). Even with zero confusion outside overlap, assigning at most one speaker per frame misses all $20$ overlap frames, locking in an unavoidable $\mathrm{DER} = 20 / 120 = \mathbf{16.67\%}$ floor; overlap-capable Powerset EEND reaches `0.0%` DER even under permuted tracks.
2. **Cross-time coincidence loophole in `cpWER`, fixed by `tcpWER` (`E04-18`)**: Because `cpWER` concatenates all words of a speaker across an entire meeting without timestamps, missing `"yes"` at $1.0\ \mathrm{s}$ while hallucinating `"yes"` at $24.5\ \mathrm{s}$ accidentally matches both words for a deceptive **`0.0%`** error rate. **Time-constrained `tcpWER`** imposes a temporal collar $\Delta$ (commonly $5.0\ \mathrm{s}$) forbidding matches beyond $\Delta$, immediately exposing the true **`50.0%`** error on the exact same transcript.

**[Synthetic Mechanistic Audio]** Three deterministic listening clips (shared export gain `1.1333`; lower playback volume first) let you audition voiceprint contrast and two-talker overlap without a GPU:

| Listening Clip (2.56 s, 16 kHz mono, shared gain 1.1333) | RMS / Peak (dBFS) | Exact Timestamp Listening Cues & Voiceprint Metrics |
|---|---|---|
| [ch05_speaker_a_ref.wav](../codes/chapters/ch05/audio/ch05_speaker_a_ref.wav) | $-14.74$ / $-1.41$ | `0.12–2.42 s`: 4 low-pitched syllables ($f_0\approx 122\ \mathrm{Hz}$, formant scale $0.95\times$); Mel-envelope cosine with clean utterance A reaches `0.9973` |
| [ch05_speaker_b_ref.wav](../codes/chapters/ch05/audio/ch05_speaker_b_ref.wav) | $-14.66$ / $-1.41$ | `0.14–2.40 s`: bright higher-pitched speaker ($f_0\approx 232\ \mathrm{Hz}$, formants shifted $1.24\times$); cross-speaker cosine against A drops to `0.6359` |
| [ch05_overlap_two_talkers.wav](../codes/chapters/ch05/audio/ch05_overlap_two_talkers.wav) | $-16.24$ / $-2.69$ | `0.08–0.92 s` Speaker A solo; **`0.92–1.62 s` (0.70 s span)** Speaker B barges in, creating a dual-formant mix; `1.62–2.46 s` Speaker B solo |

> **Listening cue.** The overlap spans 0.92–1.62 s. A pauses at 1.10–1.14 s and B at 1.40–1.44 s, leaving about 0.62 s of simultaneous speech. A single-label system must miss one speaker on those double-talk frames.

<a id="omni-mini-3"></a>

> **🔧 Omni-Mini Zero-GPU Station 3 / 9 (Day 5 · Single-Stream Listening: CTC Prefix Marginals)**
> Building on [Station 2](03_neural-codecs-tokenizers.md#omni-mini-2), bridge frame-level acoustic posteriors to collapsed transcripts in pure NumPy (internal package frozen as `ch05` with native `E04-*` CLI aliases).
>
> - **Verify reference oracle**: `python3 -m codes.chapters.ch05.chapter05_experiments --exercise E04-02`
> - **Zero-leakage student workspace**: Implement `todo_e05_02_ctc_prefix_marginal` in `codes/chapters/ch05/student/stubs.py` and verify repeat-before-blank marginalization via `--mode student --check-student`.
> - **Next stop**: Move to [Chapter 5 · Station 4](05_tts-speech-generation.md#omni-mini-4) to build single-stream speech synthesis with 1D OT-CFM flow matching.

---

<a name="sec-4-5"></a>

## 4.5 Failure Boundaries and 20 Exercises (E04-01 to E04-20)

<a name="sec-4-5-1"></a>

### 4.5.1 Master Table of Core Mechanism Failure Boundaries

The table below distills falsifiable one-sentence failure boundaries and engineering remedies across all four modules of this chapter for design reviews and incident triage:

| Mechanism Module | Operating Premise | Falsifiable One-Sentence Failure Boundary | Engineering Remedy / Alternative |
|---|---|---|---|
| **CTC Greedy Decoding** | Minimal compute with sharply peaked posteriors | In the two-frame example in E04-02, greedy decoding returns the empty string, whose marginal probability is $0.3025$. The marginal probability of `a` is $0.6975$, over twice that of the empty string | Enable prefix beam search (Eq. (4-2)) or switch to RNN-T / TDT |
| **RNN-T / TDT Transducers** | Monotonic ASR needing native timestamps and top throughput | Without a per-frame emission cap, extreme noise traps decoding in vertical infinite loops; lacks cross-sentence world knowledge and open instruction following | Enforce `max_symbols_per_step`; use Hybrid CTC+LLM for complex context |
| **Hotword Prompting & Shallow Fusion** | Small-to-medium lists ($<500$) or acoustic pre-filtering | Stuffing $>500$ hotwords into prompts dilutes attention; excessive shallow-fusion weight overrides acoustic log-likelihood gaps and triggers false positives | Trie rollback, TCPGen, GLCLAP retrieval + GRPO, or CTC acoustic spotting |
| **Un-Gated AED / LLM-ASR** | Deployed with front-end VAD and silence calibration | Continuous silence noise $>1.5\ \mathrm{s}$ drives cross-attention off audio (`AUDIORATIO` $< 0.2$), triggering caption boilerplate or induction-head loops | Front-end neural VAD + disable noisy history + Calm-Whisper or Hallucination Space Projection |
| **Naive Rule ITN & Raw Streaming Captions** | Numeric readouts or offline batch jobs only | Missing `FORBID-ITN` corrupts idioms and approximate counts into digits; missing LCP stabilizer and reduplication whitelist cause flicker or delete valid doubles | Adopt `REQUIRE/FORBID-ITN`, monotonic LCP commit, and reduplication whitelist |
| **Fixed Wait-$k$, Dubbing & Standard AL** | Similar word-order language pairs and matched lengths | In SOV-to-SVO translation, a small $k$ may force the system to predict the verb before hearing it; `AL_ref/AL_hyp` output spurious negative lags under length shifts; unconstrained dubbing causes lip desync or accent bleed | Switch to AlignAtt, EMMA, Hibiki-Zero, or Seed-LiveInterpret 2.0 with isochronic length control and timbre factorization; evaluate via `SimulEval`, `LAAL`, and `BLASER 2.0` |
| **Single-speaker clustering and timeless cpWER** | Strictly alternating short dialogues | With two-way overlap included in scoring, one output speaker misses at least one speaker-second per overlapping second. In `E04-17`, $20\%$ wall-clock overlap gives a $16.67\%$ DER floor. Timeless `cpWER` may miss cross-time hallucinations | Preserve overlap with local powerset segmentation. Link windows with constrained AHC in the DiariZen paper or VBx in pyannote `community-1`. Use `tcpWER` to check time tolerance |

<a name="sec-4-5-2"></a>

### 4.5.2 20 Zero-GPU Exercises (E04-01 to E04-20)

All 20 exercises run as deterministic, pure-NumPy, zero-GPU scripts. Core kernels reside in [`ctc_rnnt_beam.py`](../codes/chapters/ch05/core/ctc_rnnt_beam.py) and [`s2st_waitk_diarize.py`](../codes/chapters/ch05/core/s2st_waitk_diarize.py), the unified runner is [`chapter05_experiments.py`](../codes/chapters/ch05/chapter05_experiments.py), and all 6 listening clips are generated by [`generate_ch05_audio.py`](../codes/chapters/ch05/examples/generate_ch05_audio.py). Run the following from the repository root to verify all 20 numerical results and 6 audio assets in under $0.5\ \mathrm{s}$:

```bash
.venv/bin/python -m codes.chapters.ch05.chapter05_experiments --lang en
.venv/bin/python -m codes.chapters.ch05.examples.generate_ch05_audio --check --lang en
```

The table below organizes all $20$ exercises into a **4-tier progressive roadmap**; beginners should start with Tier 1 warm-ups and advance layer by layer:

| Learning Tier | Exercise IDs | Core Skills & Tags | Sections |
|---|---|---|---|
| **Tier 1: Warm-Up Intuition & Metrics** | [E04-01](#e04-01), [E04-05](#e04-05), [E04-06](#e04-06), [E04-10](#e04-10) | `[Warm-Up]` WER/CER normalization, rate budgets, 3-rule endpointing & stutter allowlists | §§4.1–4.2 |
| **Tier 2: Core Hand Calculations** | [E04-02](#e04-02), [E04-04](#e04-04), [E04-07](#e04-07), [E04-11](#e04-11) | `[Core Calculation]` CTC greedy mismatch, TDT frame-skipping, TCPGen hotwords & `FORBID-ITN` | §§4.1–4.2 |
| **Tier 3: Streaming & Zero-GPU Labs** | [E04-03](#e04-03), [E04-08](#e04-08), [E04-09](#e04-09), [E04-19](#e04-19), [E04-20](#e04-20) | `[Zero-GPU Lab]` RNN-T lattice DP, silence SVD projection, LCP flicker removal & CS BPE/LAL/MER | §§4.1–4.2 |
| **Tier 4: ★ Advanced & System Synthesis** | [E04-12](#e04-12)–[E04-18](#e04-18) | `[Advanced Synthesis]` Wait-$k$/LAAL/EMMA, AAM-Softmax, PIT/DER & SOT/tcpWER | §§4.3–4.4 |

<a id="e04-01"></a>

#### E04-01: `[Warm-Up]` Exact WER/CER Edit Distance and the Text Normalization Trap

**Problem**. Compare `Hello, uh, it costs twenty dollars today.` against `hello it costs twenty dollars today`. Count substitutions, deletions and insertions and compute WER before and after lowercasing and removing punctuation and the filler `uh`. For Mandarin character-level CER, treat each romanized tonal syllable token as one character: compare reference `["jin1", "tian1", "xia4", "wu3", "san1", "dian3", "kai1", "hui4", "."]` ("meeting at three this afternoon") against hypothesis `["jin1", "tian1", "xia4", "wu3", "si4", "dian3", "kai1", "hui2", "."]`, which substitutes character 5 (`san1` "three" -> `si4` "four") and character 8 (`hui4` "meeting" -> tonal minimal pair `hui2` "return"). Strip the trailing period token `"."` from both sequences and compute CER.

<details>
<summary>💡 Hint</summary>

- **Intuition**: With normalization off, split strictly on whitespace and keep casing plus attached punctuation—`"Hello,"` and `"hello"` count as different words.
- **Common Pitfall**: Do not include the sentence-final period in the 8-character CER denominator $N$; compare with the multi-normalizer traps in Chapter 15 `E15-01`.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Unnormalized English)**: Splitting on spaces yields 7 reference words: `["Hello,", "uh,", "it", "costs", "twenty", "dollars", "today."]`. Aligning word by word gives `Hello, → hello` (1 sub), missing `uh,` (1 del), and `today. → today` (1 sub): $(N_S, N_D, N_I) = (2, 1, 0)$ and $\mathrm{WER} = 3/7 = \mathbf{42.86\%}$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (Normalized English)**: Lowercasing and removing punctuation plus filler `"uh"` yields identical 6-word sequences `["hello", "it", "costs", "twenty", "dollars", "today"]`, giving $0$ edits and $\mathrm{WER} = \mathbf{0.0\%}$.
- **Step 3 (Mandarin CER)**: After stripping `"."`, the 8-character reference incurs two substitutions (`san1 -> si4` and tonal error `hui4 -> hui2`), so $N_S=2, N_D=0, N_I=0$ and exact $\mathrm{CER} = 2/8 = \mathbf{25.0\%}$.
- See `worked_example` for the given sentences. The extension adds currency and spelling changes.

</details>

<a id="e04-02"></a>

#### E04-02: `[Core Calculation]` CTC Greedy Mismatch Counterexample and Forward DP Cross-Check

**Problem**: Over vocabulary $\{\varnothing, \mathrm{a}\}$: (1) on a 2-frame sequence emitting $[0.55, 0.45]$ per frame, compute CTC greedy decoding versus Eq. (4-2) prefix beam search top output and marginal probability; (2) on the 3-frame CTC anchor matrix ($[0.5, 0.5]$, $[0.4, 0.6]$, $[0.7, 0.3]$), calculate the exact marginal probability of `"a"` by hand and check wide-beam agreement with `ctc_forward_logprob`.

<details>
<summary>💡 Hint</summary>

- **Intuition**: Among the $2^3 = 8$ paths in part (2), subtracting the two paths that do **not** collapse to `"a"` is faster than summing six paths.
- **Common Pitfall**: Remember that $(\mathrm{a}, \varnothing, \mathrm{a})$ collapses to **`"aa"`**, not `"a"`, because the intervening blank separates the two `"a"`s (recall the `"book"` vs. `"bok"` rule in `§4.1.1` and Figure 144).

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (2-frame greedy vs. prefix beam)**: Both frames favor $\varnothing$ ($0.55$), so greedy picks $(\varnothing, \varnothing)$ with probability $0.55^2 = \mathbf{0.3025}$ and outputs `""`. Prefix beam merges $(\varnothing,\mathrm{a})$ ($0.2475$), $(\mathrm{a},\varnothing)$ ($0.2475$), and $(\mathrm{a},\mathrm{a})$ ($0.2025$) into `"a"` for marginal probability **`0.6975`**.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (3-frame exact marginal)**: Total probability over all 8 paths is $1$. Only all-blank $(\varnothing,\varnothing,\varnothing)$ ($0.5\times 0.4\times 0.7 = 0.14$) and doubled $(\mathrm{a},\varnothing,\mathrm{a})$ ($0.5\times 0.4\times 0.3 = 0.06$) fail to collapse to `"a"`, leaving $P_{\mathrm{CTC}}(\text{"a"}) = 1 - 0.14 - 0.06 = \mathbf{0.80}$.
- **Step 3 (Numerical cross-check)**: Wide-beam prefix search matches `ctc_forward_logprob` in `ch00/core/math_foundations.py` to $5.55 \times 10^{-17}$ (machine epsilon).

</details>

<a id="e04-03"></a>

#### E04-03: `[Zero-GPU Lab]` 2D $(t, u)$ RNN-T Forward Lattice DP and $U > T$ Feasibility

**Problem**: Using Eqs. (4-3) and (4-4) on vocabulary $V = 3$ (`0=blank, 1=a, 2=b`), where `chapter05_experiments` draws $(3, 3, 3)$ and $(2, 4, 3)$ joint log-probability tensors with fixed seed `503`: (1) derive the exact monotonic path count for $T = 3, U = 2$ (target `[1, 2]`) and compare forward DP against brute-force enumeration; (2) for CTC-impossible $T = 2, U = 3$ (target `[1, 2, 1]`), derive the valid path count and verify DP exactness.

<details>
<summary>💡 Hint</summary>

- **Intuition**: Moving from $(0,0)$ to $(T-1, U)$ (1-based $(1,0)\to(T,U)$) requires exactly $T-1$ right blank moves and $U$ upward token moves, followed by one fixed terminating blank.
- **Common Pitfall**: The number of freely ordered steps is $(T-1)+U$, not $T+U$, because the final terminating blank always occurs after reaching $(T-1,U)$.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Combinatorial path count)**: Choosing which $U$ of the $(T-1)+U$ moves go upward yields exactly $\binom{T + U - 1}{U}$ valid monotonic alignments.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 ($T = 3, U = 2$ verification)**: Substituting gives $\binom{4}{2} = \mathbf{6}$ paths. On the seed-`503` tensor, forward DP gives total probability `0.01083917`, matching brute-force enumeration to $8.88 \times 10^{-16}$ in log-probability.
- **Step 3 ($T = 2, U = 3$ verification)**: CTC allows zero paths when $U > T$, but RNN-T permits multiple vertical emissions on one frame, yielding $\binom{4}{3} = \mathbf{4}$ valid paths with exact `0.0` DP-versus-enumeration discrepancy.

</details>

<a id="e04-04"></a>

#### E04-04: `[Core Calculation]` TDT Frame-Skipping Speedup and Exact RNN-T Degenerate Limit

**Problem**: (1) Verify from Eqs. (4-6) and (4-7) that setting $D_{\max} = 1$, non-blank $d = 0$, and blank $d = 1$ reduces TDT log-likelihood identically to RNN-T. (2) On a $T = 100$-frame ($8.0\ \mathrm{s}$ at $12.5\ \mathrm{Hz}$) utterance with $U = 16$ tokens (each starting at $t = 6i+2$ and spanning $4$ frames, separated by $2$ silent frames plus $4$ trailing silent frames), compare joint evaluations, reduction percentage, and speedup across RNN-T, TDT ($D_{\max}=1$), and TDT ($D_{\max}=4$).

<details>
<summary>💡 Hint</summary>

- **Intuition**: Count $D_{\max}=4$ moves segment by segment: 1 leading blank jump ($d=2$), 16 diagonal word jumps ($d=4$), 15 inter-word blank jumps ($d=2$), and 1 trailing blank jump ($d=4$).
- **Common Pitfall**: Do not forget the 2 leading silent frames before token 0 and the 4 trailing silent frames after token 15; also remember blanks forbid $d=0$.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Exact RNN-T limit)**: Setting $D_{\max}=1$ with $P_{\mathrm{dur}}(0)=1$ and $P_{\mathrm{dur}}^{(\varnothing)}(1)=1$ leaves only $\alpha(t-1,u)\varnothing(t-1,u) + \alpha(t,u-1)y(t,u-1)$ in Eq. (4-7), matching Eq. (4-4) with exact **`0.0`** error.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (RNN-T and $D_{\max}=1$ counts)**: Standard RNN-T runs $T + U = 100 + 16 = \mathbf{116}$ Joiner evaluations; $D_{\max}=1$ advances 1 frame during each token emission, dropping to $116 - 16 = \mathbf{100}$.
- **Step 3 ($D_{\max}=4$ speedup)**: Sixteen 4-frame tokens take $16$ diagonal jumps ($d=4$), while 1 leading and 15 inter-word gaps take 16 two-frame blank jumps. The last word spans $[92,96)$, leaving one four-frame jump and $17$ blank jumps in total. Total evaluations drop to $16 + 17 = \mathbf{33}$—a **`71.55%`** reduction and **`3.515×`** speedup.
- See `worked_example` for these 100 frames and the remaining fields for the 150-frame extension.

</details>

<a id="e04-05"></a>

#### E04-05: `[Warm-Up]` Encoder–Projector–LLM Rate Budget and Open ASR Pareto Frontier

**Problem**: Complete two rate and model-selection audits:

- (1) Track a $100.0\ \mathrm{Hz}$ Mel spectrogram through $2\times$ convolutional downsampling and a $4\times$ or $8\times$ adapter, computing the LLM input token budget for $30\ \mathrm{s}$ of audio (Eq. (4-9));
- (2) Among the six timed Open ASR Legacy 8-Set `(WER%, RTFx)` models—`Canary-Qwen-2.5B (5.63, 418.28)`, `Granite-Speech-3.3-8B (5.74, 145.42)`, `Parakeet-TDT-0.6B-v2 (6.05, 3386.02)`, `Parakeet-TDT-0.6B-v3 (6.32, 3332.74)`, `Whisper-large-v3 (7.44, 145.51)`, and `Phi-4-Multimodal-Instruct (6.02, 151.1)`—identify the Pareto frontier and compute Parakeet v2's speedup over Whisper-large-v3.

<details>
<summary>💡 Hint</summary>

- **Intuition**: Model A Pareto-dominates model B when A achieves both lower-or-equal WER and higher-or-equal $\mathrm{RTFx}$ with at least one strict advantage—visually, the upper-right boundary of Figure 26(b).
- **Common pitfall.** Granite Speech 3.3 8B (`5.74%`, `145.42×`) beats Parakeet v2 on WER. But Canary (`5.63%`, `418.28×`) beats Granite on both objectives, so Granite drops out.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Rate cascade and 30 s budget)**: Frame rates drop as $100.0 \xrightarrow{\div 2} 50.0 \xrightarrow{\div 4} \mathbf{12.5\ \mathrm{Hz}}$ or $50.0 \xrightarrow{\div 8} \mathbf{6.25\ \mathrm{Hz}}$. A $30\ \mathrm{s}$ clip occupies $30 \times 12.5 = \mathbf{375}$ tokens at $12.5\ \mathrm{Hz}$ and $30 \times 6.25 = 187.5 \approx \mathbf{188}$ tokens at $6.25\ \mathrm{Hz}$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (Pareto frontier)**. Canary-Qwen-2.5B dominates Granite Speech 3.3 8B, Phi 4 Multimodal Instruct and Whisper-large-v3. Parakeet v2 dominates v3. The two remaining models are **Canary-Qwen-2.5B** and **Parakeet-TDT-0.6B-v2**.
- **Step 3 (Throughput ratio)**: $3{,}386.02 / 145.51 = \mathbf{23.27\times}$.

</details>

<a id="e04-06"></a>

#### E04-06: `[Warm-Up]` Streaming Three-Rule Endpointing and X-ASR Multi-Chunk Trade-Off

**Problem**: Set Eq. (4-11) endpointing thresholds to $D_{\mathrm{ep},1} = 1.8\ \mathrm{s}$, $D_{\mathrm{ep},2} = 0.45\ \mathrm{s}$, and $D_{\mathrm{ep},3} = 12.0\ \mathrm{s}$:

- (1) Classify four states (endpoint yes/no and triggered rule): A. no speech, trailing silence $1.85\ \mathrm{s}$, total $1.85\ \mathrm{s}$; B. speech decoded, pause $0.30\ \mathrm{s}$, total $2.40\ \mathrm{s}$; C. speech decoded, trailing silence $0.50\ \mathrm{s}$, total $2.60\ \mathrm{s}$; D. speech decoded, trailing silence $0.05\ \mathrm{s}$, total $12.10\ \mathrm{s}$;
- (2) Given X-ASR LibriSpeech-other WER of `8.75%` at `160 ms` chunks versus `6.77%` at `960 ms` chunks, compute the absolute WER reduction.

<details>
<summary>💡 Hint</summary>

- **Intuition**: Check the hard duration ceiling Rule 3 ($d_{\mathrm{utt}} \ge 12.0$) first, then branch on $h_{\mathrm{sp}}$ to test Rule 1 (no speech) or Rule 2 (after speech).
- **Common Pitfall**: State B ($0.30\ \mathrm{s}$ pause after speech) is a normal mid-sentence breath below $0.45\ \mathrm{s}$ and must **not** trigger an endpoint.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Four-state classification)**:
  - A: $h_{\mathrm{sp}}=\text{False},\ s_{\mathrm{trail}}=1.85 \ge 1.8 \Rightarrow$ endpoint via **Rule 1**;
  - B: $h_{\mathrm{sp}}=\text{True},\ s_{\mathrm{trail}}=0.30 < 0.45,\ d_{\mathrm{utt}} < 12.0 \Rightarrow$ **stay open**;
  - C: $h_{\mathrm{sp}}=\text{True},\ s_{\mathrm{trail}}=0.50 \ge 0.45 \Rightarrow$ endpoint via **Rule 2**;
  - D: $d_{\mathrm{utt}}=12.10 \ge 12.0 \Rightarrow$ endpoint via **Rule 3**.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (X-ASR chunk gain)**: $8.75\% - 6.77\% = \mathbf{1.98}$ percentage points.

</details>

<a id="e04-07"></a>

#### E04-07: `[Core Calculation]` Hotword Trie Shallow-Fusion Rescue, Over-Biasing, and TCPGen Gating

**Problem**: Over vocabulary $\{0:\varnothing, 1:\mathrm{p}, 2:\mathrm{a}, 3:\mathrm{r}, 4:\mathrm{b}\}$ with target hotword `"par"` (`[1, 2, 3]`):

- (1) On an ambiguous clip (frame 0: `'b'=0.48`, `'p'=0.38`; frames 1–2: `'a','r'=0.84`) and a clear non-hotword clip (`'b'=0.89`, `'p'=0.04`; frames 1–2: `'a','r'=0.92`), compare the frame-0 acoustic log-odds against the 3-step Trie bonus $3\beta_{\mathrm{hw}}$ to determine decoded outputs at $\beta_{\mathrm{hw}} \in \{0.0, 0.5, 2.0\}$;
- (2) For Eq. (4-12) TCPGen gating with $p_{\mathrm{gen}} = 0.4$, $P_{\mathrm{base}} = [0.05, 0.15, 0.10, 0.10, 0.60]$, and $P_{\mathrm{ptr}} = [0, 0.95, 0.05, 0, 0]$, compute $P(\mathrm{p})$ and verify normalization.

<details>
<summary>💡 Hint</summary>

- **Intuition**: `"bar"` and `"par"` score identically on frames 1–2 (`'a','r'`), so the winner depends strictly on whether the full-word bonus $3\beta_{\mathrm{hw}}$ exceeds the frame-0 acoustic log-ratio $\ln(P(\text{b})/P(\text{p}))$.
- **Common Pitfall**: Walking all 3 letters of `"par"` awards $+\beta_{\mathrm{hw}}$ at each step, totaling **$3\beta_{\mathrm{hw}}$**, not a single $\beta_{\mathrm{hw}}$.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Acoustic log-likelihood gaps)**: Ambiguous clip: $\ln(0.48/0.38) \approx \mathbf{0.2336}$; clear `"bar"` clip: $\ln(0.89/0.04) \approx \mathbf{3.1023}$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (Comparing three $\beta_{\mathrm{hw}}$ settings)**:
  - $\beta_{\mathrm{hw}} = 0.0$ (bonus $0.0$): ambiguous clip outputs `[4, 2, 3]` (`"bar"`);
  - $\beta_{\mathrm{hw}} = 0.5$ (bonus $3 \times 0.5 = 1.5$): $1.5 > 0.2336$ rescues **`[1, 2, 3]` (`"par"`)**, while $1.5 < 3.1023$ keeps clear `"bar"` safe with **zero false triggers**;
  - $\beta_{\mathrm{hw}} = 2.0$ (bonus $3 \times 2.0 = 6.0$): $6.0 > 3.1023$ overrides strong acoustics and flips clear `"bar"` into false-positive **`[1, 2, 3]`**.
- **Step 3 (TCPGen interpolation)**: $P(\mathrm{p}) = (1 - 0.4)\times 0.95 + 0.4\times 0.15 = 0.57 + 0.06 = \mathbf{0.63}$; full vocabulary distribution $[0.02, 0.63, 0.07, 0.04, 0.24]$ sums strictly to **`1.0`**.

</details>

<a id="e04-08"></a>

#### E04-08: `[Zero-GPU Lab]` Silence Hallucination Attention Probes and Orthogonal Space Projection

**Problem**: (1) Across $5$ audio keys and $3$ text keys, a speech frame puts weights $[0.04, 0.10, 0.52, 0.14, 0.04]$ on the audio keys, whereas a silence frame collapses uniformly to $0.024$ on each of the 5 audio keys; compute `AUDIORATIO` and normalized audio entropy by hand via Eq. (4-13). (2) In `chapter05_experiments` (fixed seed `508`), 8D decoder states put non-speech drift in dims $0\text{–}1$ and genuine speech in dims $2\text{–}7$; run rank-2 Eq. (4-14) projection and report hallucination energy before/after plus orthogonal speech retention.

<details>
<summary>💡 Hint</summary>

- **Intuition**: Sum the 5 audio weights to get `AUDIORATIO`, divide each weight by that sum for conditional distribution $\tilde{p}_j$, and normalize entropy by $\ln 5$.
- **Common Pitfall**: Normalize entropy by $\ln |\mathcal{A}| = \ln 5 \approx 1.6094$ (audio keys only), not $\ln 8$ (all keys)!

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Speech-frame probe)**: $\mathrm{AUDIORATIO} = 0.04+0.10+0.52+0.14+0.04 = \mathbf{0.84}$. Conditional distribution $\tilde{\mathbf{p}} = [0.0476, 0.1190, 0.6190, 0.1667, 0.0476]$ has entropy $H \approx 1.1388\ \mathrm{nats}$, giving normalized entropy $1.1388 / 1.6094 = \mathbf{0.7076}$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (Silence-frame probe)**: $\mathrm{AUDIORATIO} = 5\times 0.024 = \mathbf{0.12}$. Conditional weights are uniform $[0.2, 0.2, 0.2, 0.2, 0.2]$ with entropy $\ln 5$, pinning normalized entropy at **`1.0000`**.
- **Step 3 (Rank-2 SVD projection)**: With $\mathbf{U}$ spanning dims $0\text{–}1$ and speech living in orthogonal dims $2\text{–}7$, $\mathbf{P}_\perp = \mathbf{I}_8 - \mathbf{U}\mathbf{U}^\top$ slashes seed-`508` hallucination subspace energy from **`2.4620`** to exact **`0.0`** while retaining **`100.0%`** of genuine speech energy.

</details>

<a id="e04-09"></a>

#### E04-09: `[Zero-GPU Lab]` Streaming LCP Partial-Hypothesis Stabilizer and Flicker Elimination

**Problem**: Feed the 11-step jittery English partial stream `["so", "son", "some", "soon", "soon ", "soon we", "soon be", "soon we go", "soon we go ", "soon we go out", "soon we go out!"]` (isomorphic in rollback and erasure structure to the 11-step Mandarin trace in `chapter05_experiments`) into the Eq. (4-15) stabilizer ($W = 4, m_{\mathrm{vote}} = 2$). Count raw versus committed rollbacks, total erased characters, and the final monotonic committed prefix.

<details>
<summary>💡 Hint</summary>

- **Intuition**: Whenever step $s_t$ does not start with $s_{t-1}$, count $1$ rollback and $|s_{t-1}| - |\mathrm{LCP}(s_{t-1}, s_t)|$ erased characters.
- **Common Pitfall**: Each transient mistake (like `"son" → "some" → "soon"`) triggers **2** rollbacks—one into the typo and a second back out of it.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Raw stream flicker audit)**:
  1. `"son" → "some"`: LCP=`"so"`, erases `1` char (`n`);
  2. `"some" → "soon"`: LCP=`"so"`, erases `2` chars (`me`);
  3. `"soon we" → "soon be"`: LCP=`"soon "`, erases `2` chars (`we`);
  4. `"soon be" → "soon we go"`: LCP=`"soon "`, erases `2` chars (`be`).
  Total raw flicker equals **`4` rollbacks** and $1+2+2+2 = \mathbf{7}$ erased characters (identical to the 11-step Mandarin trace in `chapter05_experiments`).

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 ($W=4, m_{\mathrm{vote}}=2$ stabilizer trace)**: At step 4, full-window LCP commits `"so"`; at step 8, window `["soon ", "soon we", "soon be", "soon we go"]` advances LCP to `"soon "`; at step 11, window `["soon we go", ..., "soon we go out!"]` advances committed output to **`"soon we go"`** (leaving `" out!"` in the editable preview tail).
- **Step 3 (Monotonic verification)**: Committed output incurs **`0` rollbacks** and **`0` erased characters** (strictly monotonic).

</details>

<a id="e04-10"></a>

#### E04-10: `[Warm-Up]` Chunk-Boundary Stutter Sanitizer and Valid Reduplication Allowlist

**Problem**: A chunked Mandarin streaming decoder emits seam stutters—triple *wǒ* ("I"), double *chá* ("check"), double *diàn* ("computer"), and triple *kàn* ("look")—mixed with six valid reduplicated words (*xiǎngxiang* "think over", *kànkan* "take a look", *bàba* "dad", *māma* "mom", *mànmàn* "slowly", *xièxie* "thanks"), paralleling `"To-to-day-day → Today"` in **Figure 105(b)**. Apply `SAFE_REDUPLICATION_CHARS`: collapse any contiguous repeat $\ge 2$ to length $2$ if whitelisted, else length $1$. Verify stutter removal and allowlist preservation.

<details>
<summary>💡 Hint</summary>

- **Intuition**: Mark every contiguous repeated-token run of length $\ge 2$, then clamp non-whitelisted runs to $1$ and whitelisted runs to $2$.
- **Common Pitfall**: Whitelisted characters are **still clamped**—a triple stutter like *kàn-kàn-kàn* must trim down to legal double *kànkan*, not stay length 3.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Non-whitelisted stutters → length 1)**: *wǒ*, *chá*, and *diàn* are outside `SAFE_REDUPLICATION_CHARS`, collapsing triple *wǒ* → single *wǒ*, double *chá* → single *chá*, and double *diàn* → single *diàn*.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (Whitelisted runs → length 2)**: *xiǎng*, *kàn*, *bà*, *mā*, *màn*, and *xiè* are whitelisted, trimming triple *kàn* → valid double *kànkan* while leaving *xiǎngxiang*, *bàba*, *māma*, *mànmàn*, and *xièxie* intact.
- **Step 3 (Audit summary)**: Running `sanitize_cjk_reduplication` in `chapter05_experiments` eliminates all **`4`** seam stutters while preserving all **`6`** valid reduplications (`100%` allowlist recall).

</details>

<a id="e04-11"></a>

#### E04-11: `[Core Calculation]` Post-ASR Semantics-Aware ITN (`REQUIRE-ITN` vs. `FORBID-ITN`)

**Problem**: Audit guarded versus naive ITN across two spoken English utterances (isomorphic in counts to the Mandarin DF-ASR benchmark audited by `chapter05_experiments`):

- Utterance 1: `"December seventh, twenty twenty-six at three thirty p.m., three to five people spent three hundred fifty dollars."` (`REQUIRE-ITN`: `["2026-12-07", "3:30 PM", "$350"]`; `FORBID-ITN`: `["three to five people"]`);
- Utterance 2: `"That one in a million bug cut WER by twelve point five percent before we went back to square one."` (`REQUIRE-ITN`: `["12.5%"]`; `FORBID-ITN`: `["one in a million", "back to square one"]`).

Compare guarded versus naive converters on `REQUIRE-ITN` accuracy, `FORBID-ITN` protection rate, naive over-conversion count, and Utterance 1 output.

<details>
<summary>💡 Hint</summary>

- **Intuition**: Lock every `FORBID-ITN` span behind a unique placeholder first, normalize remaining objective numerals, and then restore the protected spans verbatim.
- **Common Pitfall**: Without `FORBID-ITN` gating, a naive numeral engine corrupts all 3 protected spans (`"35 people"`, `"1 in 1,000,000"`, `"back to square 1"`), dropping protection to `0%`.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Guarded ITN audit)**: All $4$ `REQUIRE-ITN` spans convert cleanly (`"2026-12-07"`, `"3:30 PM"`, `"$350"`, `"12.5%"` → **`100%`** accuracy), and all $3$ `FORBID-ITN` spans survive untouched (**`100%`** protection).

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (Utterance 1 comparison)**: Guarded output reads `"2026-12-07 at 3:30 PM, three to five people spent $350."`; naive output corrupts the approximate count into `"2026-12-07 at 3:30 PM, 35 people spent $350."`.
- **Step 3 (Naive failure tally)**: All $3$ protected spans fail, dropping `FORBID-ITN` protection to **`0%`** with **`3`** over-normalization errors (matching `itn_require_forbid_audit` in `chapter05_experiments`).

</details>

<a id="e04-12"></a>

#### E04-12: `[Advanced Synthesis]` ★ Wait-$k$ Schedule and SOV-to-SVO Verb Blind-Spot Arithmetic

**Problem**: Translate a 6-chunk romanized Japanese SOV source—`1:Watashi-wa / 2:kinou / 3:kouen-de / 4:tomodachi-to / 5:eiga-o / 6:mimashita` (main verb at chunk $6$, $320.0\ \mathrm{ms}$ per chunk)—into a 6-word English SVO target (main verb at target step $2$). Using Eq. (4-18) ($g(t) = \min(t + k - 1, |\mathbf{X}|)$), compute visible source prefix length at $t = 2$, verb visibility for $k \in \{1, 3, 5\}$, and first-word latency at $k = 5$.

<details>
<summary>💡 Hint</summary>

- **Intuition**: Substitute $t=2$ and $|\mathbf{X}|=6$ into $g(2)=\min(k+1, 6)$ and test whether the visible prefix reaches chunk $6$.
- **Common Pitfall**: Emitting target word 1 requires waiting for $g(1)=k$ full source chunks, so first-word lag is $k \times 320\ \mathrm{ms}$, not $(k-1)\times 320\ \mathrm{ms}$.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Low-$k$ verb blind spot)**:
  - $k = 1 \Rightarrow g(2) = \min(2, 6) = \mathbf{2} < 6$ (verb unseen);
  - $k = 3 \Rightarrow g(2) = \min(4, 6) = \mathbf{4} < 6$ (verb still unseen).
  Both force blind verb anticipation at step 2.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (High-$k$ visibility and latency cost)**: At $k = 5$, $g(2) = \min(6, 6) = \mathbf{6} \ge 6$ finally exposes the clause-final verb, but pushes initial latency up to $5 \times 320.0 = \mathbf{1{,}600.0\ \mathrm{ms}}$.

</details>

<a id="e04-13"></a>

#### E04-13: `[Advanced Synthesis]` ★ `AL_hyp`, `AL_ref`, `LAAL` and an Early-Burst Counterexample

**Problem**: Let source duration be $|\mathbf{X}| = 10.0\ \mathrm{s}$ and reference translation length $|\mathbf{y}^*| = 10$. Evaluate $\mathrm{AL}_{\mathrm{hyp}}$, $\mathrm{AL}_{\mathrm{ref}}$, and $\mathrm{LAAL}$ (Eq. (4-19)) by hand for: (1) over-generation ($|\mathbf{y}| = 20$, $d(t) = 0.5 t$); (2) under-generation ($|\mathbf{y}| = 5$, $d(t) = t$); (3) matched-length Wait-3 ($|\mathbf{y}| = 10$, $d(t) = \min(t + 2, 10)$).

<details>
<summary>💡 Hint</summary>

- **Intuition**: Compute the three slopes $\gamma_{\mathrm{hyp}} = |\mathbf{y}|/|\mathbf{X}|$, $\gamma_{\mathrm{ref}} = |\mathbf{y}^*|/|\mathbf{X}|$, and $\gamma^* = \max(|\mathbf{y}|, |\mathbf{y}^*|)/|\mathbf{X}|$, find cutoff $t_{\mathrm{cut}}$, and average the arithmetic series.
- **Common Pitfall**: In part (3), Wait-3 first reaches $d(t) = 10$ at $t=8$ ($8+2=10$), so **$t_{\mathrm{cut}} = 8$**, not $10$; using $10$ falsely averages in trailing capped terms.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Over-generation $|\mathbf{y}|=20,\ d(t)=0.5t,\ t_{\mathrm{cut}}=20$)**: $\gamma_{\mathrm{ref}}=1.0,\ \gamma_{\mathrm{hyp}}=\gamma^*=2.0$.
  - $\mathrm{AL}_{\mathrm{ref}} = \frac{1}{20}\sum_{t=1}^{20}(0.5t - (t-1)) = 1 - 0.5\times 10.5 = \mathbf{-4.25\ \mathrm{s}}$ (spurious negative lag);
  - $\mathrm{LAAL} = \mathrm{AL}_{\mathrm{hyp}} = \frac{1}{20}\sum_{t=1}^{20}(0.5t - 0.5(t-1)) = \mathbf{+0.50\ \mathrm{s}}$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (Under-generation $|\mathbf{y}|=5,\ d(t)=t,\ t_{\mathrm{cut}}=5$)**: $\gamma_{\mathrm{hyp}}=0.5,\ \gamma_{\mathrm{ref}}=\gamma^*=1.0$.
  - $\mathrm{AL}_{\mathrm{hyp}} = \frac{1}{5}\sum_{t=1}^{5}(t - 2(t-1)) = \frac{1}{5}(1+0-1-2-3) = \mathbf{-1.00\ \mathrm{s}}$ (spurious negative lag);
  - $\mathrm{LAAL} = \mathrm{AL}_{\mathrm{ref}} = \frac{1}{5}\sum_{t=1}^{5}(t - (t-1)) = \mathbf{+1.00\ \mathrm{s}}$.
- **Step 3 (Matched Wait-3, $t_{\mathrm{cut}}=8$)**: All three slopes equal $1.0$, and $d(t)-(t-1) \equiv 3$ for $t=1\dots 8$, so all three metrics coincide at **`3.0 s`**. Use `--trace` for the five-second example in §4.3.2. Emitting four words at second 1 and the last at second 5 gives `−0.2 s` for all three metrics. Length correction preserves the lead over the uniform schedule.

</details>

<a id="e04-14"></a>

#### E04-14: `[Advanced Synthesis]` ★ Singularity-Free EMMA Monotonic Attention and Hibiki Delayed Streams

**Problem**: (1) Given a $3 \times 4$ Bernoulli stop-probability matrix $\mathbf{p}$ with exact zeros—rows $[0, 0.8, 0.5, 0.9]$, $[0, 0.2, 0.7, 0.9]$, and $[0, 0, 0.3, 0.95]$ (initialized at $\alpha_{0,:}=[1, 0, 0, 0]$)—run singularity-free Eq. (4-20) to find each row's total stop probability $Z_i$ and conditional expected source position $\mathbb{E}[j \mid \text{stopped}]$ (1-based). (2) Compute the Mimi frame duration at $12.5\ \mathrm{Hz}$ and Hibiki's structural shift for $\Delta_{\mathrm{ac}} = 2$ frames.

<details>
<summary>💡 Hint</summary>

- **Intuition**: Fill each row left to right via $q_{i,1}=\alpha_{i-1,1}$, $q_{i,j}=(1-p_{i,j-1})q_{i,j-1}+\alpha_{i-1,j}$, and $\alpha_{i,j}=p_{i,j}q_{i,j}$—never dividing by $p_{i,j}$.
- **Common Pitfall**: Condition the expected source index on stopping by dividing by $Z_i = \sum_j \alpha_{i,j} \le 1$, i.e., $\sum_j j\,\alpha_{i,j} / Z_i$, rather than using the unnormalized sum!

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Row 1 hand trace)**: $q_{1,:}=[1,\, 1,\, 0.2,\, 0.1] \Rightarrow \alpha_{1,:}=[0,\, 0.8,\, 0.1,\, 0.09]$, giving $Z_1 = \mathbf{0.99}$ and $\mathbb{E}[j \mid \text{stopped}] = (2\times 0.8 + 3\times 0.1 + 4\times 0.09)/0.99 = \mathbf{2.2828}$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (Rows 2 and 3)**:
  - Row 2: $q_{2,:}=[0,\, 0.8,\, 0.74,\, 0.312] \Rightarrow \alpha_{2,:}=[0,\, 0.16,\, 0.518,\, 0.2808]$, $Z_2 = \mathbf{0.9588}$, expected position **`3.1260`**;
  - Row 3: $q_{3,:}=[0,\, 0.16,\, 0.678,\, 0.7554] \Rightarrow \alpha_{3,:}=[0,\, 0,\, 0.2034,\, 0.71763]$, $Z_3 = \mathbf{0.92103}$, expected position **`3.7792`** (strictly monotonic).
- **Step 3 (Hibiki delayed offset)**: Each $12.5\ \mathrm{Hz}$ Mimi frame spans $1{,}000 / 12.5 = \mathbf{80.0\ \mathrm{ms}}$, so $\Delta_{\mathrm{ac}} = 2$ frames adds $2\times 80.0 = \mathbf{160.0\ \mathrm{ms}}$ structural lead.

</details>

<a id="e04-15"></a>

#### E04-15: `[Advanced Synthesis]` ★ Cosine Verification, AAM-Softmax Angular Margin, and EER/minDCF

**Problem**: Place three speaker prototypes on the unit circle at $0^\circ, 75^\circ, 180^\circ$, with a class-$0$ embedding at $35^\circ$ and scale $s = 16.0$:

- (1) Using Eq. (4-21), calculate self-cosine similarity and AAM-Softmax loss at $m = 0$ versus $m = 0.2\ \mathrm{rad}$ (~$11.459^\circ$) plus the net loss jump;
- (2) `[Zero-GPU Lab]` On the seed-`515` scores in `chapter05_experiments` ($200$ target draws from clipped $\mathcal{N}(0.72, 0.10^2)$, $400$ impostor draws from clipped $\mathcal{N}(0.28, 0.12^2)$, $P_{\mathrm{tgt}} = 0.01, C_{\mathrm{miss}}=C_{\mathrm{fa}}=1$), find exact EER, threshold, and normalized $\mathrm{minDCF}$ via Eq. (4-22).

<details>
<summary>💡 Hint</summary>

- **Intuition**: Angles to the three prototypes are $\theta_0 = 35^\circ$, $\theta_1 = |75^\circ - 35^\circ| = 40^\circ$, and $\theta_2 = 145^\circ$; multiply their cosines by $16$ and evaluate cross-entropy.
- **Common Pitfall**: Margin $m = 0.2$ is in **radians**, not degrees—convert $0.2 \times 180/\pi \approx 11.459^\circ$ before adding to $35^\circ$ ($46.459^\circ$), and remember $\cos 145^\circ < 0$.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Self-cosine and $m=0$ loss)**: Self-cosine is $\cos 35^\circ = \mathbf{0.819152}$; impostor cosines are $\cos 40^\circ = 0.766044$ and $\cos 145^\circ = -0.819152$. Scaling by $16$ yields logits $[13.1064,\, 12.2567,\, -13.1064]$ and $\mathcal{L}(m=0) = \ln(1 + e^{-0.8497} + e^{-26.2129}) = \mathbf{0.355948}$ (`0.0` error vs. cosine Softmax).

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (Adding $m = 0.2\ \mathrm{rad}$)**: Target angle widens to $46.459^\circ$, dropping its logit to $16\cos 46.459^\circ = 11.0217$—below the impostor's $12.2567$! Loss surges to $\ln(1 + e^{1.2350}) = \mathbf{1.490109}$ (unrounded net delta **`+1.134160`**; subtracting the 6-digit rounded values gives `1.134161`), tightening intra-class angles.
- **Step 3 (EER and normalized minDCF)**: Sweeping thresholds on seed `515` gives exact **`EER = 2.5%`** (threshold `0.5069`) and normalized **`minDCF = 0.29`** (divided by default cost $\min(P_{\mathrm{tgt}}, 1-P_{\mathrm{tgt}})=0.01$).

</details>

<a id="e04-16"></a>

#### E04-16: `[Advanced Synthesis]` ★ Two-Speaker PIT Loss Versus Fixed-Order Channel Collapse

**Problem**: On an 8-frame two-speaker clip (Speaker 0 active on frames $0\text{–}4$, Speaker 1 on frames $3\text{–}7$, overlapping on frames $3\text{–}4$), a separator predicts exact frame activities ($0.92$ active, $0.08$ silent) but swaps channels $0$ and $1$. Using Eq. (4-23), compute fixed-order BCE, PIT minimum-permutation BCE, optimal permutation, and their loss difference by hand.

<details>
<summary>💡 Hint</summary>

- **Intuition**: Every cell in the $8\times 2 = 16$ matrix is either aligned ($-\ln 0.92$) or inverted ($-\ln 0.08$); count each cell type and average.
- **Common Pitfall**: During the 2 overlap frames (frames 3 and 4), both targets equal `1`, so those $2\times 2 = 4$ cells **still match** even with swapped channels; only $12$ cells disagree.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Per-cell BCE constants)**: Matched cell: $-\ln(0.92) = 0.083382$; inverted cell: $-\ln(0.08) = 2.525729$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (Fixed-order $\pi=(0,1)$ collapse)**: Across $16$ cells, $4$ match (overlap frames 3–4) and $12$ invert, inflating mean BCE to $(4\times 0.083382 + 12\times 2.525729)/16 = \mathbf{1.915142}$.
- **Step 3 (PIT optimum $\pi=[1, 0]$)**: Swapping channels aligns all $16$ cells, yielding exact $-\ln(0.92) = \mathbf{0.083382}$—removing a **`1.831760`** label-ambiguity penalty.

</details>

<a id="e04-17"></a>

#### E04-17: `[Advanced Synthesis]` ★ Three-Term DER Decomposition and Single-Speaker Overlap Floor

**Problem**: In a 100-frame ($1.0\ \mathrm{s}$) two-speaker meeting, Speaker 0 speaks for $60$ frames ($0\text{–}59$) and Speaker 1 for $60$ frames ($40\text{–}99$), creating $20$ overlapped frames. Compute by hand: (1) missed rate, confusion rate, false-alarm rate, and total DER for ideal single-speaker clustering ($0\text{–}49$ to Spk 0, $50\text{–}99$ to Spk 1); (2) total DER for overlap-capable Powerset EEND even with swapped tracks.

<details>
<summary>💡 Hint</summary>

- **Intuition**: The DER denominator $D_{\mathrm{ref}}$ is the **sum of individual speaker durations** ($60 + 60 = 120$ frames), not the $100$-frame clip duration.
- **Common Pitfall**: Dividing $20$ missed overlap frames by $100$ gives an incorrect `20.0%`; Eq. (4-25) strictly gives $20/120 = 16.67\%$.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Reference speaker-time)**: $D_{\mathrm{ref}} = 60 + 60 = \mathbf{120}$ speaker-frames.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (Single-speaker clustering breakdown)**: Frames $0\text{–}39$ and $60\text{–}99$ are exact ($0$ confusion, $0$ false alarm). On frames $40\text{–}59$, two talkers overlap while single-speaker assignment picks one valid talker ($0$ confusion) and necessarily misses the other ($D_{\mathrm{miss}} = 20$). Missed rate is $20/120 = \mathbf{16.67\%}$, confusion `0.0%`, false alarm `0.0%`, locking total DER at an unbreakable **`16.67%`** floor.
- **Step 3 (Powerset EEND)**: Jointly emitting overlap state `{A, B}` achieves `0.0%` on all three error terms after optimal one-to-one speaker mapping, yielding **`0.0%`** DER despite channel permutation.

</details>

<a id="e04-18"></a>

#### E04-18: `[Advanced Synthesis]` ★ SOT Chronological Serialization and `cpWER` vs. `tcpWER` Audit

**Problem**: Complete two multi-talker sequence and evaluation audits:

- (1) Serialize unsorted turns `(2.1 s, B, "sure okay")`, `(0.5 s, A, "hello please start")`, and `(4.0 s, A, "thanks")` via Eq. (4-24);
- (2) In reference transcripts, A says `"yes"` at $1.0\ \mathrm{s}$ and `"done"` at $25.0\ \mathrm{s}$, while B says `"start now"` at $10.0\ \mathrm{s}$ and $11.0\ \mathrm{s}$. A hypothesis outputs S1 `"yes"` at $24.5\ \mathrm{s}$ and `"done"` at $25.5\ \mathrm{s}$, plus S2 `"start now"` at $10.1\ \mathrm{s}$ and $11.2\ \mathrm{s}$. Compare `cpWER` and $\Delta = 5.0\ \mathrm{s}$ `tcpWER` (Eq. (4-25)).

<details>
<summary>💡 Hint</summary>

- **Intuition**: Check A's `"yes"` timestamp gap: $|24.5 - 1.0| = 23.5\ \mathrm{s} > 5.0\ \mathrm{s}$, so `tcpWER` forbids matching or substituting it and charges **1 deletion + 1 insertion**.
- **Common Pitfall**: Do not count an out-of-collar word as 1 substitution—Eq. (4-25) sets $c_{\mathrm{tcp}} = \infty$ past $\Delta$, forcing **2** edit operations (delete + insert).

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (SOT onset ordering)**: Sorting by $0.5 < 2.1 < 4.0\ \mathrm{s}$ and inserting `<sc>` plus `<eos>` gives **`"hello please start <sc> sure okay <sc> thanks <eos>"`**.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (`cpWER` loophole)**: Mapping `S1 → A, S2 → B` matches timeless streams `A: ["yes", "done"]` and `B: ["start", "now"]` identically, reporting a deceptive **`cpWER = 0.0%`**.
- **Step 3 (`tcpWER` collar audit)**: Across $4$ reference words, `"done"` ($0.5 \le 5$), `"start"` ($0.1 \le 5$), and `"now"` ($0.2 \le 5$) pass, while `"yes"` ($23.5\ \mathrm{s} > 5.0\ \mathrm{s}$) is blocked—incurring $1$ deletion $+ 1$ insertion = **`2` edits** and exposing **`tcpWER = 2/4 = 50.0%`**.

</details>

<a id="e04-19"></a>

#### E04-19: `[Zero-GPU Lab]` Code-Switching (ZH–EN) BPE Fertility Inflation, CMI, and Frame-Level LAL Margin Flip

**Problem** (zero-GPU hand calculation & coding lab): A $4.0\ \mathrm{s}$ utterance of $12$ content words is encoded at $12.5\ \mathrm{Hz}$ ($50$ audio tokens) under BPE fertilities $\Phi = 1.25$ (English), $1.95$ (ZH–EN), and $3.80$ (Yorùbá). (1) Using Eq. (4-16), compute Yorùbá's fertility multiplier vs. English, all three audio-to-text ratios, and the $\mathrm{CMI}$ of an 8-word ZH–EN clause (5 ZH, 3 EN). (2) For an embedded English word `sync` ($\ln P_{\mathrm{ac}} = -1.2$ vs. Mandarin homophone $-2.6$, $\gamma = 0.65$), compare monolingual Mandarin priors ($-5.4$ vs. $-1.4$) against frame-level LAL ($-2.1$ vs. $-2.4$).

<details>
<summary>💡 Hint</summary>

- **Intuition**: Divide $50$ audio frames by $12\Phi_L$; evaluate $s(\text{EN}) - s(\text{ZH})$ under Eq. (4-17).
- **Common Pitfall**: Do not assume frame-level LAL shortens BPE tokenization—LAL dynamically rebalances decoding language priors without altering the static BPE vocabulary.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Fertility & CMI**: Yorùbá inflates subwords **$3.04\times$**, dropping $\rho_{\mathrm{a/t}}$ from **`3.3333`** (EN) to **`2.1368`** (ZH–EN) and **`1.0965`** (Yorùbá); 5-ZH / 3-EN gives $\mathrm{CMI} = \mathbf{37.5\%}$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **LAL margin flip**: monolingual priors yield **`-1.200`** (homophone overwrite), whereas frame-level LAL flips the margin to **`+1.595`** (**`+2.795`** net gain, preserving clean code-switching).

</details>

<a id="e04-20"></a>

#### E04-20: `[Zero-GPU Lab]` Auditing Mixed Error Rate (MER) vs. Whitespace WER Distortion on ZH–EN Code-Switching

**Problem** (zero-GPU hand calculation & coding lab): Consider a ZH–EN utterance whose reference text contains $7$ unspaced Mandarin characters (written in romanized single-character notation `C1..C7` = `qing·bang·wo` / `zhe·fen` / `bao·gao`) and $2$ English words: `"qing·bang·wo review zhe·fen latency bao·gao"` ($7$ CJK characters $+$ $2$ English words $= 9$ MER units, with spaces appearing only around Latin words). An unaligned recognizer overwrites `review` with two Mandarin homophone characters `rui·wei` without spaces, outputting `"qing·bang·wo·rui·wei·zhe·fen latency bao·gao"`. Compare (1) standard **MER** under Eq. (4-17) (tokenizing CJK per character and English per word) against (2) naive whitespace **WER** (which treats `"qing·bang·wo review zhe·fen latency bao·gao"` as $5$ space-delimited chunks and `"qing·bang·wo·rui·wei·zhe·fen latency bao·gao"` as $3$ chunks).

<details>
<summary>💡 Hint</summary>

- **Intuition**: Under MER, the $9$-unit reference `["qing","bang","wo","review","zhe","fen","latency","bao","gao"]` vs. $10$-unit hypothesis `["qing","bang","wo","rui","wei","zhe","fen","latency","bao","gao"]` incurs $N_{S,\mathrm{zh+en}}=1$ substitution (`review → rui`), $N_{I,\mathrm{zh+en}}=1$ insertion (`wei`), and $N_{D,\mathrm{zh+en}}=0$ deletions.
- **Common Pitfall**: Do not evaluate CJK–English code-switching with naive whitespace WER—unspaced characters glue onto the overwritten span, penalizing adjacent correctly recognized characters and severely inflating error rates.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Standard Mixed Error Rate (MER)**: edit distance $2$ over $9$ units gives $\mathrm{MER} = 2 / 9 = \mathbf{22.22\%}$, proportional to missing one embedded English term.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Naive whitespace WER inflation**: $3$ space-delimited chunks `"qing·bang·wo"`, `"review"`, `"zhe·fen"` collapse into one unspaced string `"qing·bang·wo·rui·wei·zhe·fen"` ($1$ substitution $+$ $2$ deletions $= 3$ errors over $5$ chunks), inflating error to $\mathrm{WER} = 3 / 5 = \mathbf{60.00\%}$ ($2.7\times$ distortion). Bilingual benchmarks must always tokenize CJK per character and Latin script per word via **MER**.

</details>

---

## Further Reading and Primary References

1. Graves, A., Fernández, S., Gomez, F., & Schmidhuber, J. (2006). *Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks*. ICML 2006.
2. Graves, A. (2012). *Sequence Transduction with Recurrent Neural Networks* (RNN-T). `arXiv:1211.3711`.
3. Xu, H., Jia, F., Majumdar, S., et al. (2023). *Efficient Sequence Transduction by Jointly Predicting Tokens and Durations* (TDT). `arXiv:2304.06795`.
4. Gulati, A., Qin, J., Chiu, C.-C., et al. (2020). *Conformer: Convolution-augmented Transformer for Speech Recognition*. `arXiv:2005.08100`.
5. Rekesh, D., Koluguri, N. R., Kriman, S., et al. (2023). *Fast Conformer with Linearly Scalable Attention for Efficient Speech Recognition*. `arXiv:2305.05084`.
6. Radford, A., Kim, J. W., Xu, T., et al. (2022). *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper). `arXiv:2212.04356`.
7. Ma, Z., Yang, G., Yang, Y., et al. (2024). *An Embarrassingly Simple Approach for LLM with Strong ASR Capacity* (SLAM-ASR). `arXiv:2402.08846`.
8. Bai, Y., Chen, J., Chen, J., et al. (2024). *Seed-ASR: Understanding Diverse Speech and Contexts with LLM-based Speech Recognition*. `arXiv:2407.04675`.
9. An, K., Chen, Q., Deng, C., et al. (2024). *FunAudioLLM: Voice Understanding and Generation Foundation Models for Natural Interaction Between Humans and LLMs* (SenseVoice). `arXiv:2407.04051`.
10. Xu, K.-T., Xie, F.-L., Tang, X., & Hu, Y. (2025). *FireRedASR: Open-Source Industrial-Grade Mandarin Speech Recognition Models from Encoder-Decoder to LLM Integration* (`arXiv:2501.14350`); Xu, K., Jia, Y., Huang, K., et al. (2026). *FireRedASR2S: A State-of-the-Art Industrial-Grade All-in-One Automatic Speech Recognition System* (`arXiv:2603.10420`).
11. Sekoyan, M., Koluguri, N. R., Tadevosyan, N., et al. (2025). *Canary-1B-v2 & Parakeet-TDT-0.6B-v3: Efficient and High-Performance Models for Multilingual ASR and AST* (`arXiv:2509.14128`); Koluguri, N. R., Sekoyan, M., Zelenfroynd, G., et al. (2025). *Granary: Speech Recognition and Translation Dataset in 25 European Languages* (`arXiv:2505.13404`).
12. Kingsbury, B., Saon, G., Suzuki, M., et al. (2026). *Design of the IBM Granite 5.0 TurboCTC ASR Model* (`arXiv:2609.20104`); Saon, G., Dekel, A., Brooks, A., et al. (2025). *Granite-speech: open-source speech-aware LLMs with strong English ASR capabilities* (`arXiv:2505.08699`).
13. An, K., Chen, Y., Chen, Z., et al. (Alibaba Tongyi Lab) (2025). *Fun-ASR Technical Report* (`arXiv:2509.12508`); Shi, X., Wang, X., Guo, Z., et al. (Qwen Team) (2026). *Qwen3-ASR Technical Report* (incl. Qwen3-ForcedAligner-0.6B, `arXiv:2601.21337`).
14. Peng, Y., Tian, J., Chen, W., et al. (2024–2025). *OWSM v3.1* (`arXiv:2401.16658`), *OWSM-CTC* (`arXiv:2402.12654`), & *OWSM v4* (`arXiv:2506.00338`); Meng, Y., Li, J., Lin, G., et al. (2025). *Dolphin: A Large-Scale Automatic Speech Recognition Model for Eastern Languages* (`arXiv:2503.20212`).
15. Omnilingual ASR Team, Keren, G., Kozhevnikov, A., et al. (2025). *Omnilingual ASR: Open-Source Multilingual Speech Recognition for 1600+ Languages* (`arXiv:2511.09690`); Liu, A. H., Ehrenberg, A., Lo, A., et al. (2025–2026). *Voxtral* (`arXiv:2507.13264`) & *Voxtral Realtime* (`arXiv:2602.11298`).
16. Jeffries, N., King, E., Kudlur, M., et al. (2024–2026). *Moonshine* (`arXiv:2410.15608`) & *Moonshine v2: Ergodic Streaming Encoder ASR for Latency-Critical Speech Applications* (`arXiv:2602.12241`); Peng, Z., Yu, J., Chang, Y., et al. (2026). *VIBEVOICE-ASR Technical Report* (`arXiv:2601.18184`).
17. Bain, M., Huh, J., Han, T., & Zisserman, A. (2023). *WhisperX: Time-Accurate Speech Transcription of Long-Form Audio* (`arXiv:2303.00747`); Wagner, L., Thallinger, B., & Zusag, M. (2024–2026). *CrisperWhisper* (`arXiv:2408.16589`) & *Transcription Policy as a Latent Variable* (`arXiv:2607.18934`).
18. Dong, L., & Xu, B. (2020). *CIF: Continuous Integrate-and-Fire for End-to-End Speech Recognition* (`arXiv:1905.11235`); Jia, J., Keren, G., Zhou, W., et al. (2024). *Efficient Streaming LLM for Speech Recognition* (SpeechLLM-XL, `arXiv:2410.03752`); Lin, Z., Fu, K., Wen, R., et al. (2026). *X2Streaming-ASR: wait when uncertain, emit when ready for streaming ASR* (`arXiv:2609.08672`).
19. Sun, G., Zhang, C., & Woodland, P. C. (2021). *Tree-Constrained Pointer Generator for End-to-End Contextual Speech Recognition* (TCPGen, `arXiv:2109.00627`); Kong, Y., Hou, J., Tang, J., et al. (2025). *Contextual Biasing for LLM-Based ASR with Hotword Retrieval and Reinforcement Learning* (`arXiv:2512.21828`).
20. Koenecke, A., Choi, A. S. G., Mei, K. X., et al. (2024). *Careless Whisper: Speech-to-Text Hallucination Harms*. ACM FAccT 2024, `arXiv:2402.08021`; Wang, Y., Alhmoud, A., Alsahly, S., et al. (2025). *Calm-Whisper: Reduce Whisper Hallucination On Non-Speech By Calming Crazy Heads Down*. Interspeech 2025, `arXiv:2505.12969`.
21. Abbasihafshejani, M., & Jadliwala, M. (2026). *Reducing Hallucinated Transcripts in Whisper via Hallucination Space Projection* (`arXiv:2609.04561`); Zhang, F., Fu, L., Zhou, W., et al. (2026). *Dual-Form ASR: Semantics-Aware Inverse Text Normalization for Chinese Speech Recognition* (DF-ASR, `arXiv:2609.02901`).
22. Ma, M., Huang, L., Xiong, H., et al. (2019). *STACL: Simultaneous Translation with Implicit Anticipation and Controllable Latency using Prefix-to-Prefix Framework* (Wait-$k$, `arXiv:1810.08398`); Papi, S., Gaido, M., Negri, M., & Turchi, M. (2022). *Over-Generation Cannot Be Rewarded: Length-Adaptive Average Lagging for Simultaneous Speech Translation* (LAAL, `arXiv:2206.05807`).
23. Papi, S., Turchi, M., & Negri, M. (2023). *AlignAtt: Using Attention-based Audio-Translation Alignments as a Guide for Simultaneous Speech Translation* (`arXiv:2305.11408`); Papi, S., Gaido, M., Negri, M., & Bentivogli, L. (2024). *SimulSeamless* (`arXiv:2406.14177`).
24. Ma, X., Pino, J., Cross, J., et al. (2020–2023). *Monotonic Multihead Attention* (MMA, `arXiv:1909.12406`) & *Efficient Monotonic Multihead Attention* (EMMA, `arXiv:2312.04515`); Ma, X., Dousti, M. J., Wang, C., et al. (2020). *SimulEval: An Evaluation Toolkit for Simultaneous Translation* (`arXiv:2007.16193`).
25. Wang, C., Wu, A., & Pino, J. (2020). *CoVoST 2 and Massively Multilingual Speech-to-Text Translation* (`arXiv:2007.10310`); Jia, Y., Ramanovich, M. T., Wang, Q., et al. (2022). *CVSS Corpus and Massively Multilingual Speech-to-Speech Translation* (`arXiv:2201.03713`); Conneau, A., Ma, M., et al. (2022–2024). *FLEURS* (`arXiv:2205.12446`) & *FLEURS-R* (`arXiv:2408.06227`).
26. Seamless Communication (Meta FAIR) (2023). *SeamlessM4T: Massively Multilingual & Multimodal Machine Translation* (`arXiv:2308.11596`); *Seamless: Multilingual Expressive and Streaming Speech Translation* (`arXiv:2312.05187`); Dale, D., & Costa-jussà, M. R. (2024). *BLASER 2.0: A Metric for Speech-to-Speech Translation*, Findings of EMNLP 2024, ACL Anthology `2024.findings-emnlp.943`.
27. Zhang, S., Fang, Q., Guo, S., et al. (2024). *StreamSpeech: Simultaneous Speech-to-Speech Translation with Multi-task Learning*. ACL 2024, `arXiv:2406.03049`; Du, Y., Pan, Y., Ma, Z., et al. (2024). *Making LLMs Better Many-to-Many Speech-to-Text Translators with Curriculum Learning* (v1: *CoT-ST: Enhancing LLM-based Speech Translation with Multimodal Chain-of-Thought*, `arXiv:2409.19510`); Hu, K., Chen, Z., Yang, C.-H. H., et al. (2024). *Chain-of-Thought Prompting for Speech Translation* (`arXiv:2409.11538`).
28. Labiausse, T., Mazaré, L., Grave, E., et al. (2025). *High-Fidelity Simultaneous Speech-To-Speech Translation* (Kyutai Hibiki, `arXiv:2502.03382`); Labiausse, T., Fabre, R., Estève, Y., et al. (2026). *Simultaneous Speech-to-Speech Translation Without Aligned Data* (Hibiki-Zero, `arXiv:2602.11072`).
29. Cheng, S., Bao, Y., Huang, Z., et al. (2025). *Seed LiveInterpret 2.0: End-to-end Simultaneous Speech-to-speech Translation with Your Voice* (`arXiv:2507.17527`); Tan, H., Ouchi, H., & Sakti, S. (2026). *SimPOTrans: Self-Adaptation for Offline-to-Simultaneous Speech Translation via Reinforcement Learning* (`arXiv:2610.35042`).
30. Tam, D., Lakew, S. M., Virkar, Y., Mathur, P., & Federico, M. (2021). *Isochrony-Aware Neural Machine Translation for Automatic Dubbing* (`arXiv:2112.08548`); Lakew, S. M., et al. (2021). *Isometric MT* (`arXiv:2112.08682`); Chronopoulou, A., Thompson, B., Mathur, P., et al. (2023). *Jointly Optimizing Translations and Speech Timing to Improve Isochrony in Automatic Dubbing* (`arXiv:2302.12979`).
31. Deng, J., Guo, J., Xue, N., & Zafeiriou, S. (2019). *ArcFace: Additive Angular Margin Loss for Deep Face Recognition* (AAM-Softmax). `arXiv:1801.07698`.
32. Desplanques, B., Thienpondt, J., & Demuynck, K. (2020). *ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation in TDNN Based Speaker Verification*. `arXiv:2005.07143`.
33. Chen, S., Wang, C., Chen, Z., et al. (2022). *WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing*. `arXiv:2110.13900`.
34. Wang, H., Liang, C., Wang, S., et al. (2023). *WeSpeaker: A Research and Production Oriented Speaker Embedding Learning Toolkit*. `arXiv:2210.17016`.
35. Fujita, Y., Kanda, N., Horiguchi, S., et al. (2019). *End-to-End Neural Speaker Diarization with Permutation-Free Objectives* (EEND, `arXiv:1909.05952`) & *End-to-End Neural Speaker Diarization with Self-attention* (SA-EEND, `arXiv:1909.06247`).
36. Bredin, H., Yin, R., Coria, J. M., et al. (2020). *pyannote.audio: neural building blocks for speaker diarization* (`arXiv:1911.01255`); Han, J., Landini, F., Rohdin, J., et al. (2025). *Leveraging Self-Supervised Learning for Speaker Diarization* (DiariZen, ICASSP 2025, `arXiv:2409.09408`).
37. Park, T. J., Medennikov, I., Dhawan, K., et al. (2024). *Sortformer: A Novel Approach for Permutation-Resolved Speaker Supervision in Speech-to-Text Systems* (`arXiv:2409.06656`); Medennikov, I., Park, T. J., Wang, W., et al. (2025). *Streaming Sortformer: Speaker Cache-Based Online Speaker Diarization with Arrival-Time Ordering* (`arXiv:2507.18446`).
38. Wang, Q., Huang, Y., Zhao, G., et al. (2024). *DiarizationLM: Language Models as Post-Processors for Speaker Diarization* (`arXiv:2401.03506`); Yin, H., Chen, Y., Deng, C., et al. (2025). *SpeakerLM: End-to-End Versatile Speaker Diarization and Recognition with Multimodal Large Language Models* (`arXiv:2508.06372`).
39. Kanda, N., Gaur, Y., Wang, X., Meng, Z., & Yoshioka, T. (2020). *Serialized Output Training for End-to-End Overlapped Speech Recognition* (SOT). `arXiv:2003.12687`.
40. von Neumann, T., Boeddeker, C., Kinoshita, K., et al. (2023). *MeetEval: A Toolkit for Computation of Word Error Rates for Meeting Transcription Systems*. `arXiv:2307.11394`.
41. Ma, Z., Yang, G., Chen, W., et al. (2026). *SLAM-LLM: A Modular, Open-Source Multimodal Large Language Model Framework and Best Practice for Speech, Language, Audio and Music Processing*. `arXiv:2601.09385`.
42. An, K., Zheng, H., Ou, Z., et al. (2022). *CUSIDE: Chunking, Simulating Future Context and Decoding for Streaming ASR*. `arXiv:2203.16758`.
43. Xie, Y., Song, J., Qiu, G., et al. (2026). *NIM4-ASR: Towards Efficient, Robust, and Customizable Real-Time LLM-Based ASR*. `arXiv:2604.18105`.
44. Wan, G., Zhang, W., Zhang, J.-X., et al. (2026). *Streaming Speech Recognition with Decoder-Only Large Language Models and Latency Optimization*. `arXiv:2601.22779`.
45. Takagi, T., Washizaki, K., Kojima, A., et al. (2026). *Factorized Delayed Streams Modeling for LLM-based Streaming ASR*. `arXiv:2610.04333`.
46. Pundak, G., Sainath, T. N., Prabhavalkar, R., et al. (2018). *Deep context: end-to-end contextual speech recognition*. `arXiv:1808.02480`.
47. Sun, G., Zhang, C., & Woodland, P. C. (2022). *Tree-constrained Pointer Generator with Graph Neural Network Encodings for Contextual Speech Recognition*. `arXiv:2207.00857`.
48. Tsai, K.-C., Lo, T.-H., Sun, Y.-T., & Chen, B. (2026). *Contextual Biasing for Streaming ASR via CTC-based Word Spotting*. `arXiv:2605.18222`.
49. Aparin, G., Popov, V., Sadekova, T., & Yermekova, A. (2026). *Whisper Hallucination Detection and Mitigation via Hidden Representation Steering and Sparse AutoEncoders*. `arXiv:2606.07473`.
50. Hoang, K. A., Le, K., Nguyen, B., et al. (2026). *Towards Efficient Simultaneous Inverse Text Normalization with Pretrained Text-to-Text Language Model and Read-Tag-Write Policy*. `arXiv:2610.19492`.
51. Cao, X., Fan, Z., Svendsen, T., & Salvi, G. (2025). *Segmentation-free Goodness of Pronunciation*. `arXiv:2507.16838`.
52. Rubenstein, P. K., Asawaroengchai, C., Nguyen, D. D., et al. (2023). *AudioPaLM: A Large Language Model That Can Speak and Listen*. `arXiv:2306.12925`.
53. Elbayad, M., Besacier, L., & Verbeek, J. (2020). *Efficient Wait-k Models for Simultaneous Machine Translation*. `arXiv:2005.08595`.
54. Zhao, L., Fan, K., Luo, W., et al. (2023). *Adaptive Policy with Wait-$k$ Model for Simultaneous Translation*. `arXiv:2310.14853`.
55. Zhang, X., Zhang, X., Peng, K., et al. (2025). *Vevo: Controllable Zero-Shot Voice Imitation with Self-Supervised Disentanglement*. `arXiv:2502.07243`.
56. Fan, Z., Dong, L., Zhang, J., et al. (2024). *SA-SOT: Speaker-Aware Serialized Output Training for Multi-Talker ASR*. `arXiv:2403.02010`.
57. Shi, M., Jin, Z., Xu, Y., et al. (2024). *Advancing Multi-talker ASR Performance with Large Language Models*. `arXiv:2408.17431`.
58. Xu, A., Feng, T., & Narayanan, S. (2025). *Joint ASR and Speaker Role Tagging with Serialized Output Training*. `arXiv:2506.10349`.
59. Shi, H., Fujita, Y., Mizumoto, T., et al. (2025). *Serialized Output Prompting for Large Language Model-based Multi-Talker Speech Recognition*. `arXiv:2509.04488`.
60. von Neumann, T., Boeddeker, C., Delcroix, M., & Haeb-Umbach, R. (2025). *Word Error Rate Definitions and Algorithms for Long-Form Multi-talker Speech Recognition*. `arXiv:2508.02112`.
61. **Code-Switching & Massively Multilingual ASR**: Lovenia, H. et al. (2021), *ASCEND* (`arXiv:2112.06223`); Pratap, V. et al. (2023), *Meta MMS* (`arXiv:2305.13516`); Zhou, J. et al. (2025), *CS-Dialogue* (`arXiv:2502.18913`); Xie, P. et al. (2025), *SwitchLingua* (`arXiv:2506.00087`).
