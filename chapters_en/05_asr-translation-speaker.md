# Chapter 5: ASR, Post-ASR Text, Simultaneous Translation & Speaker Intelligence

🌐 [简体中文](../chapters/05_asr-translation-speaker.md) ｜ **English**

Building on the acoustic front-ends, self-supervised representations, neural codecs, and multi-stream omni backbones from Part I, we now enter Part II: **Core Tasks**. This chapter examines the three pillars of understanding human speech: automatic speech recognition (ASR), simultaneous speech translation (S2TT / S2ST), and speaker intelligence (verification, diarization, and overlapped speech transcription).

Turning waveforms into production-ready text demands far more than acoustic modeling alone. Silence-induced caption hallucinations, missed rare brand names, flickering streaming hypotheses, inverse text normalization (ITN) errors on numeric idioms, and speaker track swaps during overlapped speech are the real bottlenecks that decide whether a speech system survives production deployment.

> **Prerequisites & Dual-Track Reading Guide**: This chapter belongs to **Gate 2b** and assumes familiarity with 1D CTC from Chapter 0 (`§0.4.1`) and the foundations in Chapters 1–4. The text follows a dual-track layout: the **core track** covers ASR paradigms, the post-ASR text layer, simultaneous translation architectures, and speaker system selection; on a first pass, readers may skip subsections marked `[★★ Advanced]`. All pure-NumPy, zero-GPU kernels live in [`ctc_rnnt_beam.py`](../codes/chapters/ch05/core/ctc_rnnt_beam.py) and [`s2st_waitk_diarize.py`](../codes/chapters/ch05/core/s2st_waitk_diarize.py), with 18 exercises in [`chapter05_experiments.py`](../codes/chapters/ch05/chapter05_experiments.py).

> **Minimal Operational Metric Box #2 (ASR, Translation, and Multi-Talker Evaluation; full tables and pitfalls in Chapter 13)**
> - **Word / Character Error Rate** $\mathrm{WER} = (N_S + N_D + N_I)/N\ (\downarrow)$ and $\mathrm{CER}\ (\downarrow)$: substitutions $N_S$, deletions $N_D$, and insertions $N_I$ divided by reference length $N$ (kept notationally distinct from the Chapter 3 discriminator $\mathcal{D}_\phi$). **Evaluation red line**: casing, punctuation, disfluency, and number normalization can shift $\mathrm{WER}$ by tens of percentage points on the exact same hypothesis; cross-paper comparisons require identical normalizers (`-> Chapter 13`).
> - **Translation Quality & Simultaneous Latency** $\mathrm{BLEU}\ (\uparrow)$ / $\mathrm{ASR\text{-}BLEU}\ (\uparrow)$, $\mathrm{AL}/\mathrm{LAAL}\ (\downarrow)$: $\mathrm{BLEU}$ measures $n$-gram overlap; $\mathrm{AL}/\mathrm{LAAL}$ measure average lagging relative to an ideal constant-rate policy in word steps or milliseconds (`LAAL` closes the negative-lagging loophole under under- and over-generation; `-> Chapter 13`).
> - **Diarization Error Rate** $\mathrm{DER} = (D_{\mathrm{miss}} + D_{\mathrm{fa}} + D_{\mathrm{conf}})/D_{\mathrm{ref}}\ (\downarrow)$: missed speech, false alarm, and speaker confusion durations as a fraction of reference speech duration under the optimal one-to-one speaker mapping (`-> Chapter 13`).
> - **Concatenated Minimum-Permutation WER** $\mathrm{cpWER}\ (\downarrow)$ and **Time-Constrained** $\mathrm{tcpWER}\ (\downarrow)$: minimum edit distance across all speaker permutations after concatenating each speaker's utterances; `tcpWER` adds a temporal tolerance gate $\Delta$ to block accidental cross-time matches (`-> Chapter 13`).

---

<a name="sec-5-1"></a>

## 5.1 Evolution of ASR Paradigms: CTC, RNN-T Lattice, AED, and LLM-ASR

Automatic speech recognition maps a length-$T$ acoustic feature sequence $\mathbf{X} = (\mathbf{x}_1, \dots, \mathbf{x}_T)$ to a length-$U$ token sequence $\mathbf{y} = (y_1, \dots, y_U)$ over a vocabulary $\mathcal{V}$ of characters, ideographs, or BPE subwords. From classical end-to-end models to 2025–2026 speech foundation models, industry systems have converged on four paradigms: **CTC**, **RNN-T / TDT**, **AED**, and **Encoder–Projector–LLM**.

A clear way to separate these four families is along two axes: strict temporal monotonicity and internal language modeling capacity. CTC and transducers (RNN-T / TDT) lock acoustic frames and text onto a monotonic lattice, whereas AED and LLM-ASR trade that hard monotonicity for global attention, rich semantic error correction, and instruction following.

<a name="sec-5-1-1"></a>

### 5.1.1 CTC Greedy Mismatch and Prefix Beam Search (Building on Chapter 0)

Chapter 0 (`§0.4.1`) derived the 1D forward dynamic program and exact gradients of CTC over the blank-interleaved sequence $\mathbf{y}' = (\varnothing, y_1, \varnothing, \dots, y_U, \varnothing)$. Recall its core conditional-independence assumption: given encoder states $\mathbf{H} = \mathrm{Enc}(\mathbf{X})$, CTC treats frame emissions as conditionally independent and sums over all alignments collapsing to $\mathbf{y}$:

$$P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) = \sum_{\boldsymbol{\pi} \in \mathcal{B}^{-1}(\mathbf{y})} \prod_{t=1}^{T} P(\pi_t \mid \mathbf{h}_t) \tag{5-1}$$

At inference time, **greedy decoding** picks the highest-probability symbol at each frame and applies the collapse operator $\mathcal{B}$. That yields the single best alignment $\arg\max_{\boldsymbol{\pi}} P(\boldsymbol{\pi} \mid \mathbf{X})$ rather than the highest-marginal-probability transcript $\arg\max_{\mathbf{y}} P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X})$. In the 2-frame counterexample of `E05-02`, with vocabulary $\{\varnothing, \mathrm{a}\}$ and per-frame probabilities $[0.55, 0.45]$:

- **Greedy decoding**: selects the single top path $(\varnothing, \varnothing)$ with probability $0.55^2 = 0.3025$, collapsing to the empty string `""`.
- **Prefix beam search**: merges all three paths collapsing to `"a"`—namely $(\varnothing,\mathrm{a})$, $(\mathrm{a},\varnothing)$, and $(\mathrm{a},\mathrm{a})$—for a total marginal probability of $0.2475 + 0.2475 + 0.2025 = 0.6975$, more than double the empty string.

**Prefix beam search** tracks two separate probability tracks for every candidate prefix $\ell$: $P_{\mathrm{b}}(\ell, t)$ for alignments ending in blank and $P_{\mathrm{nb}}(\ell, t)$ for alignments ending in a non-blank token, with total probability $P(\ell, t) = P_{\mathrm{b}}(\ell, t) + P_{\mathrm{nb}}(\ell, t)$. The recursion distinguishes merging a repeated symbol without an intervening blank from emitting a true doubled symbol after a blank:

$$\begin{aligned}
P_{\mathrm{b}}(\ell, t) &= P(\ell, t-1)\, P(\varnothing \mid \mathbf{h}_t), \\
P_{\mathrm{nb}}(\ell, t) &\mathrel{+}= P_{\mathrm{nb}}(\ell, t-1)\, P(\ell_{\mathrm{end}} \mid \mathbf{h}_t), \\
P_{\mathrm{nb}}(\ell \oplus k, t) &\mathrel{+}= \begin{cases}
P_{\mathrm{b}}(\ell, t-1)\, P(k \mid \mathbf{h}_t), & \text{if } k = \ell_{\mathrm{end}}, \\
P(\ell, t-1)\, P(k \mid \mathbf{h}_t), & \text{if } k \ne \ell_{\mathrm{end}}.
\end{cases}
\end{aligned} \tag{5-2}$$

In `E05-02`, running Eq. `(5-2)` with a sufficiently wide beam on the 3-frame anchor example from Chapter 0 matches `ctc_forward_logprob` in [`math_foundations.py`](../codes/chapters/ch00/core/math_foundations.py) to machine precision (error $5.55 \times 10^{-17}$). Still, no beam width can fix CTC's two structural limits: framewise conditional independence prevents an internal language model, and emitting at most one token per frame enforces $U \le T$.

<a name="sec-5-1-2"></a>

### 5.1.2 From 1D CTC to the 2D $(t,u)$ RNN-T Lattice: Complete Five-Step Derivation

To break both CTC's conditional-independence assumption and its hard $U \le T$ length constraint, Graves (`arXiv:1211.3711`) introduced the **RNN-Transducer (RNN-T)**. We unpack its 2D alignment lattice through our five-step derivation protocol.

#### Step 1: Physical and Information-Theoretic Intuition

If 1D CTC is a conveyor belt moving strictly right along time, RNN-T is a 2D chessboard whose horizontal axis indexes acoustic frames $t$ and whose vertical axis indexes emitted text symbols $u$. At each grid cell, only two moves are legal: emitting blank $\varnothing$ means "this frame is finished, advance right to the next frame" ($t \to t+1$), while emitting a real token $y_{u+1}$ means "write one more token from the current frame and step up" ($u \to u+1$).

Because the model can step upward multiple times at a single acoustic frame, fast speech with more tokens than frames poses no obstacle. Equally important, every vertical step conditions on the entire text history already written.

#### Step 2: Minimal Hand-Calculated Toy Examples ($T=2,\ U=1$ and $T=3,\ U=2$)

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

In `E05-03`, we cross-check the forward DP against brute-force enumeration on both a $T=3, U=2$ lattice ($\binom{4}{2}=6$ paths) and a $T=2, U=3$ lattice ($U>T$, $4$ valid paths), obtaining a maximum log-probability discrepancy below $8.88 \times 10^{-16}$.

#### Step 3: Zero-Skip Mathematical Derivation and Degenerate-Limit Checks

Following global notation rule `N1`, let $t \in \{1,\dots,T\}$ index acoustic frames and $u \in \{0,\dots,U\}$ index emitted text prefixes. RNN-T coordinates three neural components:

1. **Transcription Network (Acoustic Encoder)**: maps acoustic features to hidden vectors $\mathbf{h}_t = \mathrm{Enc}(\mathbf{X})_t \in \mathbb{R}^d$.
2. **Prediction Network (Autoregressive Internal LM)**: encodes only non-blank text history into $\mathbf{g}_u = \mathrm{Pred}(\langle\mathrm{bos}\rangle, y_1, \dots, y_u) \in \mathbb{R}^d$.
3. **Joint Network**: fuses acoustic and linguistic states at every 2D cell $(t,u)$ through a nonlinearity $\phi$ (typically $\tanh$ or $\mathrm{ReLU}$) and projects onto the augmented vocabulary $\mathcal{V}' = \mathcal{V} \cup \{\varnothing\}$:

$$\mathbf{z}_{t,u} = \mathbf{W}_{\mathrm{out}}\,\phi\!\left(\mathbf{W}_{\mathrm{enc}}\mathbf{h}_t + \mathbf{W}_{\mathrm{pred}}\mathbf{g}_u + \mathbf{b}\right), \qquad P(k \mid t, u) = \mathrm{softmax}(\mathbf{z}_{t,u})_k \tag{5-3}$$

Write $y(t,u) \triangleq P(y_{u+1} \mid t,u)$ for emitting the next target token at $(t,u)$ and $\varnothing(t,u) \triangleq P(\varnothing \mid t,u)$ for emitting blank. Define the forward variable $\alpha(t,u)$ as the total probability of all valid prefix paths reaching $(t,u)$ before emitting at $(t,u)$. Because the incoming step must come either from $(t-1,u)$ via a blank transition or from $(t,u-1)$ via a label transition, these two disjoint events give:

$$\begin{aligned}
\alpha(1, 0) &= 1, \\
\alpha(t, u) &= \alpha(t-1, u)\,\varnothing(t-1, u) + \alpha(t, u-1)\,y(t, u-1), \qquad (t,u) \ne (1,0), \\
P_{\mathrm{RNN\text{-}T}}(\mathbf{y} \mid \mathbf{X}) &= \alpha(T, U)\,\varnothing(T, U), \qquad \mathcal{L}_{\mathrm{RNN\text{-}T}} = -\ln P_{\mathrm{RNN\text{-}T}}(\mathbf{y} \mid \mathbf{X}).
\end{aligned} \tag{5-4}$$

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
\end{aligned} \tag{5-5}$$

**Degenerate-limit checks**: First, in the **fast-speech limit $U > T$**, CTC has zero valid paths, whereas Eq. `(5-4)` still admits exactly $\binom{T+U-1}{U} > 0$ valid alignments (`E05-03` verifies $4$ paths for $T=2, U=3$). Second, in the **empty-label limit $U=0$**, all vertical edges vanish and Eq. `(5-4)` reduces to the all-blank product $\prod_{t=1}^{T}\varnothing(t,0)$, matching 1D CTC.

Third, check **memory complexity**: the joint network materializes a 4D tensor of shape $(B, T, U+1, |\mathcal{V}'|)$. For $T=500, U=100, |\mathcal{V}'|=4096$, a single FP32 sample consumes roughly $800\ \mathrm{MiB}$. Production training therefore relies on `k2 / Pruned RNN-T`, evaluating the joint network only inside a narrow alignment band to cut VRAM by more than $10\times$.

#### Steps 4 and 5: Visual Guide and Failure Boundary

Looking ahead to **Figure 105**, every valid alignment traces a staircase path from bottom-left to top-right: horizontal segments consume acoustic frames, while vertical segments emit text tokens.

> **Failure Boundary**: Under extreme noise or out-of-distribution silence, standard greedy RNN-T decoding can trap itself in an infinite vertical loop emitting non-blank tokens on a single frame $t$. Production decoders must enforce a per-frame emission cap (such as `max_symbols_per_step = 5`) to force frame advancement.

<a name="sec-5-1-3"></a>

### 5.1.3 Token-and-Duration Transducer (TDT) Frame-Skipping Acceleration

Standard RNN-T staircases hide substantial wasted compute. Across a $12.5\ \mathrm{Hz}$ or $25\ \mathrm{Hz}$ acoustic sequence, most steps merely emit blank $\varnothing$ to inch the time pointer across long vowels or pauses. Because every single step invokes the joint network, decoding $T$ frames and $U$ tokens requires at least $T + U$ joint evaluations.

The **Token-and-Duration Transducer (TDT)** (Xu et al., `arXiv:2304.06795`) factorizes the joint head into two conditionally independent distributions: a token distribution $P_{\mathrm{tok}}(v \mid t, u)$ and a discrete frame-skip duration distribution $P_{\mathrm{dur}}(d \mid t, u)$ over $d \in \{0, 1, \dots, D_{\max}\}$ (typically $D_{\max}=4$):

$$P(v, d \mid t, u) = P_{\mathrm{tok}}(v \mid t, u)\cdot P_{\mathrm{dur}}(d \mid t, u) \tag{5-6}$$

Transition rules generalize cleanly: emitting a non-blank token $v$ with duration $d \ge 0$ jumps diagonally to $(t + d, u + 1)$, whereas emitting blank $\varnothing$ enforces $d \ge 1$ (preventing zero-advance loops) and jumps horizontally to $(t + d, u)$. The forward recursion sums over all valid jump lengths:

$$\begin{aligned}
\alpha_{\mathrm{TDT}}(t, u) &= \sum_{d=1}^{D_{\max}} \alpha_{\mathrm{TDT}}(t-d, u)\, P_{\mathrm{tok}}(\varnothing \mid t-d, u)\, P_{\mathrm{dur}}^{(\varnothing)}(d \mid t-d, u) \\
&\quad + \sum_{d=0}^{D_{\max}} \alpha_{\mathrm{TDT}}(t-d, u-1)\, P_{\mathrm{tok}}(y_u \mid t-d, u-1)\, P_{\mathrm{dur}}(d \mid t-d, u-1)
\end{aligned} \tag{5-7}$$

**Degenerate-limit check**: Setting $D_{\max}=1$ with $P_{\mathrm{dur}}(d=0)=1$ for non-blank emissions and $P_{\mathrm{dur}}^{(\varnothing)}(d=1)=1$ for blank emissions collapses Eq. `(5-7)` term-for-term back to standard RNN-T Eq. `(5-4)`.

In `E05-04`, this exact reduction yields `0.0` error. On a $T=100$-frame, $16$-token utterance, standard RNN-T needs $116$ joint evaluations, whereas $D_{\max}=4$ TDT needs only **$33$**—a $71.55\%$ reduction and **$3.515\times$** speedup—while producing word timestamps natively. This mechanism is the mathematical engine behind NVIDIA **Parakeet-TDT**'s leading throughput.

<a name="sec-5-1-4"></a>

### 5.1.4 AED, Whisper Anatomy, and Encoder–Projector–LLM Architectures

Unlike monotonic CTC and RNN-T models, **Attention Encoder–Decoder (AED)** architectures generate the target text autoregressively via global cross-attention over encoder states:

$$P_{\mathrm{AED}}(\mathbf{y} \mid \mathbf{X}) = \prod_{u=1}^{U} P\!\left(y_u \;\middle|\; \mathbf{y}_{<u},\, \mathbf{H}\right), \qquad \mathcal{L}_{\mathrm{AED}} = -\sum_{u=1}^{U} \ln P\!\left(y_u \;\middle|\; \mathbf{y}_{<u},\, \mathbf{H}\right) \tag{5-8}$$

Acoustic encoders evolved across two generations: **Conformer** (Gulati et al., `arXiv:2005.08100`) sandwiches multi-head self-attention and depthwise separable convolutions inside Macaron feed-forward blocks to capture both global context and local phonetic structure. **FastConformer** (Rekesh et al., `arXiv:2305.05084`) increases front-end striding to $8\times$ (roughly $2.8\times$ faster encoding) and supports local window attention for multi-hour audio.

Production systems also widely adopt **Hybrid CTC/AED joint training**, $\mathcal{L} = \lambda\mathcal{L}_{\mathrm{CTC}} + (1-\lambda)\mathcal{L}_{\mathrm{AED}}$ (commonly $\lambda \approx 0.3$), using the auxiliary CTC loss to enforce monotonic encoder representations and stabilize attention convergence.

**SSOT Anatomy: Whisper AED Decoding (`arXiv:2212.04356`)**. OpenAI Whisper uses a standard Transformer encoder–decoder trained on 680k hours (expanded to 5M hours in v3) of weakly supervised multilingual audio. Three signature engineering choices govern its runtime behavior:

1. **Fixed 30-second Mel window**: 16 kHz audio is converted into 80-bin (128-bin in v3) log-Mel spectrograms ($10\ \mathrm{ms}$ hop, $3{,}000$ frames), downsampled by two strided convolutions to $50\ \mathrm{Hz}$ ($1{,}500$ frames), and combined with fixed 30-second absolute positional encodings.
2. **Multitask control-token prefix**: the decoder prefixes `<|startoftranscript|><|lang|><|transcribe/translate|><|notimestamps|>` to switch between language ID, transcription, English translation, and 20 ms quantized timestamp prediction.
3. **Inference defense heuristics**: lacking hard monotonic constraints, Whisper relies on a **compression-ratio threshold** (catching repetition loops), a **no-speech probability threshold** (`no_speech_prob`), and **temperature fallback**. When greedy decoding triggers high compression or low average log-probability, the decoder resamples along a schedule $0.0 \to 0.2 \to \dots \to 1.0$.

![Figure 25: Comparison of WER and alignment mechanisms across ASR paradigms under clean and noisy conditions](../figures_en/fig25_ch05_ctc_vs_aed_wer.png)

**Figure 25** summarizes the accuracy and robustness landscape across CTC, RNN-T/TDT, AED, and LLM-ASR. Recent speech recognition has advanced further into the **Encoder–Projector–LLM** paradigm: a pretrained speech encoder $\mathrm{Enc}_\phi$ extracts $25\text{--}50\ \mathrm{Hz}$ continuous features, a temporal downsampling projector $\mathrm{Proj}_\psi$ compresses sequence length into an LLM prefix, and the system trains with standard language-model cross-entropy:

$$\mathcal{L}_{\mathrm{LLM\text{-}ASR}} = -\sum_{u=1}^{U} \ln P_{\theta}\!\left(y_u \;\middle|\; \mathbf{p}_{\mathrm{ctx}},\, \mathrm{Proj}_\psi(\mathrm{Enc}_\phi(\mathbf{X})),\, \mathbf{y}_{<u}\right) \tag{5-9}$$

**SLAM-ASR** (`arXiv:2402.08846`; framework `arXiv:2601.09385`) showed that freezing both the speech encoder and the LLM while training only a frame-stacking linear projector delivers strong English ASR. **Seed-ASR** (`arXiv:2407.04675`) connects a 2B self-supervised Conformer via $4\times$ frame stacking ($40\ \mathrm{ms} \to 160\ \mathrm{ms}$) to an LLM, achieving $10\%\text{--}40\%$ relative WER reduction and native contextual hotword comprehension.

In `E05-05`, a rate-budget audit on 30-second audio illustrates the compression: $100\ \mathrm{Hz}$ Mel frames drop via $2\times$ convolution to $50\ \mathrm{Hz}$ ($1{,}500$ frames), and then via a $4\times$ or $8\times$ adapter to $12.5\ \mathrm{Hz}$ ($375$ tokens) or $6.25\ \mathrm{Hz}$ ($188$ tokens), matching typical human speech rates of roughly $3\text{--}4\ \mathrm{tokens/s}$.

![Figure 104: Encoder-Projector-LLM ASR pipeline and comparison of four projector topologies](../figures_en/fig104_concept_llm_asr_pipeline.png)

**Figure 104** contrasts how classic adapters packaged in `FunASR`—frame-stacking MLPs, 64-query sliding Q-Formers, and 2-layer downsampling Transformers—bridge the acoustic-to-LLM rate mismatch. Beyond 30-second windows, however, AED and LLM-ASR still face boundary word slicing and timestamp drift, addressed by three major production aligners:

| Long-Form & Forced Alignment System | Primary Source | Long-Audio Chunking (Multi-Hour) | Word-Level Timestamp Mechanism | Strengths & Boundaries |
|---|---|---|---|---|
| **WhisperX** | Bain et al., `arXiv:2303.00747` | Neural VAD splits and merges on natural pauses ($\le 30\ \mathrm{s}$), enabling batched inference (~$12\times$ speedup) | Discards native Whisper timestamps; aligns via external `wav2vec 2.0` phoneme model + DTW | Sharp word boundaries, but requires a per-language phoneme model |
| **NeMo Forced Aligner (NFA)** | Rastorgueva et al., Interspeech 2023 | `FastConformer-CTC` with local sliding-window attention scaling linearly past 1 hour | Decoupled Viterbi forced alignment over frame-level CTC logits for word/utterance bounds | Monotonic guarantee and industrial stability; requires matching CTC model |
| **Qwen3-ForcedAligner-0.6B** | Alibaba Qwen, `arXiv:2601.21337` | Native 3–5 min window; longer audio uses sequential chunking with offset tracking | **Non-autoregressive LLM slot filling**: inserts timestamp slots into text and predicts all bounds in one forward pass | No autoregressive drift; supports 11 languages and batched engine acceleration |

<a name="sec-5-1-5"></a>

### 5.1.5 2025–2026 Industrial and Open-Source Frontier Landscape (SSOT)

Before making architectural choices, examine the unified quantitative snapshot as of **December 2026**. Following our eight-element reporting discipline, English WER is the 8-dataset Hugging Face Open ASR Leaderboard macro-average (AMI, Earnings22, GigaSpeech, LibriSpeech-clean/other, SPGISpeech, TEDLIUM, VoxPopuli) under the Whisper English normalizer. Throughput is reported as inverse real-time factor $\mathrm{RTF}_x = T_{\mathrm{audio}} / T_{\mathrm{compute}}$ on a single-GPU benchmark (higher is faster).

| Model & Scale | Architecture (Encoder / Decoder) | Open ASR EN Avg WER (% $\downarrow$) | Throughput $\mathrm{RTF}_x$ ($\uparrow$) | Chinese Benchmarks & Engineering Highlights (Primary Source) |
|---|---|---|---|---|
| **Qwen3-ASR-1.7B** (and 0.6B) | AuT Encoder / Qwen3 LLM | **5.59** ($4.95\text{--}5.75$ by norm) | $2{,}000\times$ (0.6B @ concurrency 128) | 30 languages + 22 Chinese dialects; AISHELL-2 CER **2.71%**, SpeechIO **2.88%**, singing ASR (`arXiv:2601.21337`) |
| **Canary-Qwen-2.5B** | FastConformer / Qwen3-1.7B | **5.63** | $418.28\times$ | Dual-mode SALM architecture; native punctuation/casing (PnC) and QA/summary switching (NVIDIA NeMo / HF) |
| **Granite-Speech-3.3-8B** | Conformer / Granite LLM | $5.85$ | $31\times$ | Strong 8B LLM decoding accuracy, but high VRAM footprint limits throughput (Open ASR Leaderboard) |
| **Parakeet-TDT-0.6B v2 / v3** | FastConformer / **TDT Transducer** | **6.05** (v2) / $6.32$ (v3) | **$3{,}386.02\times$** (v2) / $3{,}332.74\times$ | Pure non-LLM transducer trained on 1M-hour Granary corpus (`2505.11581`); v3 covers 25 European languages with zero hallucination loops and native word timestamps (`arXiv:2509.14128`) |
| **Phi-4-Multimodal** (5.6B) | Conformer / Phi-4 MoLoRA | $6.14$ | — | MIT license; modality-specific LoRA routing unifies speech, vision, and text (`arXiv:2503.01743`) |
| **Whisper-large-v3 / turbo** | 32-Enc 32-Dec / 32-Enc 4-Dec AED | $7.44$ / $7.83$ | $145.51\times$ / $200\times$ | 99-language weak-supervision baseline; trails specialized models on AISHELL-1 (5.14%) and meetings (18.87%) (`2212.04356`) |

Across Chinese, multilingual, and on-device streaming ecosystems, four additional open-source families hold distinct engineering roles worth single-source dissection:

1. **FireRedASR (AED 1.1B & LLM 8.3B, `arXiv:2501.14350`)**: Dual-line models from Xiaohongshu FireRedTeam. Across AISHELL-1/2 and WenetSpeech-net/meeting, `FireRedASR-LLM` (Conformer + adapter + Qwen2-7B-Instruct) achieves **3.05%** average CER (`0.76 / 2.15 / 4.60 / 4.67`), while the $7.5\times$ smaller `FireRedASR-AED` still reaches **3.18%** (and `FireRedASR2-LLM` drops further to **2.89%**), excelling on Mandarin-English code-switching and song lyrics.
2. **SenseVoice (`arXiv:2407.04051`)**: Alibaba Tongyi Lab's non-autoregressive rich-transcription model. It extracts 16 kHz 80-dim Mel features with Low Frame Rate stacking (`lfr_m=7, lfr_n=6`, exact $60\ \mathrm{ms}$ stride / **$16.67\ \mathrm{Hz}$**) into a SANM encoder, jointly emitting transcript, language ID (LID), emotion (SER), and audio events (laughter/applause) in one pass; 234M `SenseVoice-Small` runs $5\times\text{--}15\times$ faster than Whisper-Large (median throughput $299\times\text{--}382\times$).
3. **Fun-ASR / FunASR-Nano (`arXiv:2509.12508`)**: A compact ~800M low-hallucination industrial LLM-ASR pairing a SenseVoice/SANM encoder, 2-layer Transformer adapter, and Qwen-0.6B while **retaining an auxiliary CTC head** for forced alignment and acoustic hotword spotting, paired with RL fine-tuning to curb hotword false alarms (RL algorithm derivations live in Chapter 11 and Appendix C `§21.1`).
4. **X-ASR Zipformer Unified Streaming Transducer**: Built on `icefall / k2` and exportable to pure-CPU `sherpa-onnx`, this bilingual Zipformer Transducer uses **multi-chunk unified training** on roughly 1M hours of Mandarin-English audio so one checkpoint supports `160 / 480 / 960 / 1920 ms` streaming chunks, offline decoding, and built-in punctuation/casing. Relaxing chunk size from `160 ms` to `960 ms` lowers greedy LibriSpeech `clean/other` WER from `3.49% / 8.75%` to `2.87% / 6.77%`, and WenetSpeech `net/meeting` CER from `8.72% / 10.47%` to `6.97% / 8.40%`.

![Figure 27: 2025–2026 open-source ASR frontier comparing WER against throughput on the Pareto boundary](../figures_en/fig27_ch05_open_asr_frontier.png)

Inspecting **Figure 27** alongside `E05-05` highlights a sobering engineering law: **pure LLM-ASR has not replaced classical transducers across every axis**. Among throughput-benchmarked open models, `Canary-Qwen-2.5B` (5.63% WER @ 418×) and `Parakeet-TDT-0.6B v2` (6.05% WER @ 3,386×, **$23.27\times$** faster than Whisper-v3) jointly define the Pareto frontier—the former excels at world knowledge and context, the latter at extreme throughput, native timestamps, and zero silence loops.

---

<a name="sec-5-2"></a>

## 5.2 Streaming Transcription, Hotword Biasing, Hallucination Suppression, and the Post-ASR Text Layer

Offline transcription is judged by average error rate, whereas live captions and Voice Agents live or die by time-to-first-token, endpointing, rare-entity recall, and filtering silence hallucinations or dirty text. Following the signal path of a real streaming pipeline, this section unpacks four defenses: chunked encoding and endpointing, contextual hotword biasing, silence-hallucination suppression, and the post-ASR text interface.

<a name="sec-5-2-1"></a>

### 5.2.1 [★★ Advanced] Streaming RNN-T $(t,u)$, Chunk-Causal LLM-ASR, and 3-Rule Endpointing

Standard Encoder–Projector–LLM pipelines are inherently offline: bidirectional encoder self-attention waits for the entire utterance before prefilling the LLM. Breaking this barrier requires co-designing three coupled streaming components:

1. **Chunk-causal encoding and state caching**: Replacing bidirectional attention with fixed-duration causal chunks (typically $160\text{--}1{,}280\ \mathrm{ms}$) and reusing encoder KV caches keeps compute linear $O(T)$. **CUSIDE** (`arXiv:2203.16758`) recursively simulates right context at chunk boundaries to recover lookahead loss; **SpeechLLM-XL** (`arXiv:2410.03752`) uses CTC forced alignment to interleave `(audio chunk, aligned text)` for unbounded streaming; **NIM4-ASR** (`arXiv:2604.18105`) reuses cross-chunk intermediate activations to reduce LLM streaming prefill latency.
2. **Continuous Integrate-and-Fire (CIF) and CTC-guided alignment**: To bridge framewise audio and tokenwise decoding, **CIF** (Dong & Xu, `arXiv:1905.11235`, the alignment engine behind Paraformer) predicts a scalar weight $\alpha_t = \sigma(\mathbf{w}^\top\mathbf{h}_t)\in(0,1)$ per frame, accumulates weights until crossing $\beta = 1.0$ to fire an integrated acoustic vector, and matches token count via a quantity loss $\mathcal{L}_{\mathrm{qua}}$:

$$\mathbf{c}_i = \sum_{t} \tilde{\alpha}_{t,i}\,\mathbf{h}_t, \qquad \sum_{t} \tilde{\alpha}_{t,i} = 1, \qquad \mathcal{L}_{\mathrm{qua}} = \left|\sum_{t=1}^{T} \alpha_t - U\right| \tag{5-10}$$

3. **Token emission policies (Read/Write) and streaming session modes**: Emitting too early causes severe caption flicker, whereas emitting too late inflates latency. Recent advances include monotonic chunkwise policies with minimum-latency regularization for decoder-only LLMs (**MoChA**, `arXiv:2601.22779`), factorized delayed streams separating time-filler tokens from lexical predictions (**F-DSM**, `arXiv:2610.04333`), and confidence-gated commit policies for full-duplex agents (**X2Streaming-ASR**, `arXiv:2610.07823`). Production wrappers (such as `Qwen3-ASR` edge streaming) expose three session modes: **native token streaming** (~$100\ \mathrm{ms}$ latency, occasional boundary glitches), **fixed non-overlapping windows**, and **cumulative re-decoding with confirmed prefixes** (highest accuracy, paired with VAD silence skipping and end-of-utterance full refinement).

Streaming ASR also needs an explicit rule deciding when an utterance has ended, avoiding infinite hangs or mid-pause cutoffs. In pure-CPU edge transducers (such as `sherpa-onnx` Zipformer), battle-tested **3-Rule Endpointing** is written directly as a Boolean predicate (verified in `E05-06`):

$$\mathrm{End}(s_{\mathrm{trail}}, h_{\mathrm{sp}}, d_{\mathrm{utt}}) =
\mathbb{I}\!\left[d_{\mathrm{utt}} \ge \tau_3\right] \;\vee\;
\mathbb{I}\!\left[\neg h_{\mathrm{sp}} \wedge s_{\mathrm{trail}} \ge \tau_1\right] \;\vee\;
\mathbb{I}\!\left[h_{\mathrm{sp}} \wedge s_{\mathrm{trail}} \ge \tau_2\right] \tag{5-11}$$

Typical conversational thresholds are Rule 1 $\tau_1 = 1.8\ \mathrm{s}$ (initial-silence timeout when no speech has been decoded, preventing false-wake hangs), Rule 2 $\tau_2 = 0.45\ \mathrm{s}$ (trailing-silence commit after speech, tolerating $0.30\ \mathrm{s}$ breath pauses), and Rule 3 $\tau_3 = 12.0\ \mathrm{s}$ (hard utterance cap ensuring continuous monologues flush caches periodically).

![Figure 26: Streaming transducer and chunked encoder latency-WER trade-offs and 3-rule endpointing](../figures_en/fig26_ch05_rnnt_streaming_latency.png)

When reading **Figure 26**, keep Audio Evaluation Red Line #3 in mind: any claim of "real-time streaming" must disclose the **algorithmic lookahead chunk size** (e.g., `160 ms` vs. `960 ms`), **trailing endpoint threshold**, and **hardware model plus concurrency**.

<a name="sec-5-2-2"></a>

### 5.2.2 Contextual Hotword Biasing: Prompt Dilution, Trie Shallow Fusion, and TCPGen

General-purpose ASR struggles on long-tail proper nouns—contact names, generic drug names, code identifiers, and enterprise product lines. Production systems follow four contextual-biasing tracks depending on list size and backbone architecture:

1. **LLM contextual prompting**: Inserting hotwords directly into the system prompt (as in Seed-ASR and Fun-ASR) requires zero architecture changes and resolves homophones via context. Beyond $100\text{--}500$ hotwords, however, attention dilutes sharply, inflating time-to-first-token and triggering **spurious hotword hallucinations**.
2. **Trie-constrained pointers and shallow fusion (TCPGen / Trie Shallow Fusion)**: **CLAS** (`arXiv:1808.02480`) builds a dedicated cross-attention memory bank for biasing phrases. **TCPGen** (Sun et al., `arXiv:2109.00627`; graph-neural extension `arXiv:2207.00857`) organizes all hotwords into a subword prefix tree (Trie), computes a pointer distribution $P_{\mathrm{ptr}}$ over valid Trie continuations at each step, and interpolates it with the base model $P_{\mathrm{base}}$ via a learned gate $p_{\mathrm{gen}} \in [0,1]$:

$$P(y_u \mid \mathbf{y}_{<u}, \mathbf{X}, \mathcal{T}) = \left(1 - p_{\mathrm{gen}}\right) P_{\mathrm{ptr}}(y_u \mid \mathbf{y}_{<u}, \mathcal{T}) + p_{\mathrm{gen}}\, P_{\mathrm{base}}(y_u \mid \mathbf{y}_{<u}, \mathbf{X}) \tag{5-12}$$

In pure CTC or RNN-T prefix beam search, the zero-parameter lightweight counterpart is **Trie shallow fusion with failure rollback**. Advancing through a Trie prefix adds $+\beta_{\mathrm{hw}}$ per token, but leaving the Trie or ending an utterance with an incomplete prefix must **immediately deduct all prepaid bonuses** so half-matched prefixes do not corrupt beam ranking. Experiment `E05-07` exposes the double-edged weight trade-off on a 3-frame toy case:

- **Moderate bias $\beta_{\mathrm{hw}}=0.5$**: rescues hotword `"par"` (tokens `[1, 2, 3]`) under ambiguous acoustics while preserving zero false triggers on clearly spoken non-hotword `"bar"` (tokens `[4, 2, 3]`).
- **Excessive bias $\beta_{\mathrm{hw}}=2.0$**: the cumulative $3 \times 2.0 = 6.0$ bonus overwhelms the acoustic log-likelihood gap $\ln(0.89/0.04) \approx 3.10$, overwriting a clear `"bar"` with false positive `"par"`.

3. **Large-catalog cross-modal retrieval + RL calibration**: For enterprise lexicons exceeding ten thousand entries, **Hotword Retrieval + GRPO** (Kong et al., `arXiv:2512.21828`) first retrieves Top-$K$ audio-relevant candidates via a cross-modal retriever (GLCLAP) before prompting, then uses RL to reward true hits and penalize false alarms (GRPO details live in Chapter 11 and Appendix C `§21.1`). A complementary approach uses an auxiliary **CTC acoustic spotting head** (`arXiv:2605.18222`, Fun-ASR) to filter acoustically supported hotwords at frame level before invoking the LLM.

<a name="sec-5-2-3"></a>

### 5.2.3 [★★ Advanced] Silence Hallucination Mechanisms, Attention Probes, and Hallucination Space Projection

In **Careless Whisper** (`arXiv:2402.08021`, ACM FAccT 2024), Koenecke et al. exposed a sobering failure mode: during long pauses, low-SNR noise, or slow aphasic speech, roughly $1\%$ of Whisper transcripts contain fabricated phrases (such as recurring video-caption boilerplate `"Thank you for watching, please subscribe"`), and about $38\%$ of those hallucinations invent medications, violence, or offensive content.

Mechanistic studies pinpoint three root causes. First is **language-prior takeover**: once acoustic energy drops to the noise floor, decoder attention shifts from audio keys to self-generated text, degenerating into open-ended continuation. Second, **Calm-Whisper** (Wang et al., `arXiv:2505.12969`) found that just **3 of 20 decoder self-attention heads** drive over $75\%$ of non-speech hallucinations. Third, in SpeechLLMs, silence collapses into nearly identical repeated acoustic frames that trigger **induction heads** into infinite repetition loops.

Production and research defenses form three escalating layers:

1. **Front-end VAD gating and targeted head tuning**: Place a lightweight neural VAD (Silero VAD, FSMN-VAD, or FireRedVAD) ahead of every AED or LLM-ASR model to excise long silence, and disable cross-window history (`condition_on_previous_text=False`) on noisy segments. When single-model deployment is required, Calm-Whisper freezes over $99\%$ of weights and fine-tunes only those 3 aberrant self-attention heads on balanced non-speech data, suppressing silence hallucinations with minimal impact on normal WER.
2. **Inference-time attention probes and noise confidence calibration**: Waldendorf et al. (Findings ACL 2026) construct lightweight decoding probes from live cross-attention weights—specifically the attention mass on audio keys ($\mathrm{AUDIORATIO}$) and the normalized audio-attention entropy ($\mathrm{AUDIOENTROPY}$):

$$\mathrm{AUDIORATIO} = \sum_{j \in \mathcal{A}} w_j, \qquad \tilde{p}_j = \frac{w_j}{\mathrm{AUDIORATIO}}, \qquad \mathrm{AUDIOENTROPY}_{\mathrm{norm}} = -\frac{1}{\ln |\mathcal{A}|}\sum_{j \in \mathcal{A}} \tilde{p}_j \ln \tilde{p}_j \tag{5-13}$$

During valid speech, attention focuses sharply on matching audio frames (`E05-08`: $\mathrm{AUDIORATIO}=0.84$, normalized entropy $0.7076$). Once silence hallucination begins, attention flees audio and flattens uniformly across audio keys ($\mathrm{AUDIORATIO}$ plunges to $0.12$, normalized entropy hits $1.0000$), letting the probe abort or re-decode in real time. Because end-to-end ASR also outputs overconfident $>0.7$ probabilities on wrong tokens at low SNR, selective post-calibration is needed to reduce expected calibration error (`arXiv:2509.04499`).

3. **Training-free representation intervention — Hallucination Space Projection**: Recent work (`arXiv:2609.04561`) leaves model weights untouched. It collects a small calibration set of pure silence and background noise, extracts decoder hidden states $\mathbf{H}_{\mathrm{cal}} \in \mathbb{R}^{N_{\mathrm{cal}} \times d}$, takes the top $r$ right singular vectors via SVD as an orthonormal basis $\mathbf{U} \in \mathbb{R}^{d \times r}$ ($\mathbf{U}^\top \mathbf{U} = \mathbf{I}_r$), and projects each inference hidden state onto its orthogonal complement:

$$\mathbf{P}_{\perp} = \mathbf{I}_d - \mathbf{U}\mathbf{U}^\top, \qquad \mathbf{h}' = \mathbf{P}_{\perp}\mathbf{h} = \mathbf{h} - \mathbf{U}\!\left(\mathbf{U}^\top\mathbf{h}\right) \tag{5-14}$$

**Orthogonal-projection self-check**: Using $\mathbf{U}^\top\mathbf{U}=\mathbf{I}_r$, direct expansion verifies idempotence $\mathbf{P}_\perp^2 = \mathbf{I}_d - 2\mathbf{U}\mathbf{U}^\top + \mathbf{U}(\mathbf{U}^\top\mathbf{U})\mathbf{U}^\top = \mathbf{P}_\perp$ and exact nulling $\mathbf{U}^\top\mathbf{h}' = \mathbf{U}^\top\mathbf{h} - (\mathbf{U}^\top\mathbf{U})\mathbf{U}^\top\mathbf{h} = \mathbf{0}$.

Without fine-tuning, this projection cuts Whisper silence hallucinations by **$88\%\text{--}92\%$** relative, complementing sparse autoencoder (SAE) steering (`arXiv:2606.07473`, dissected in Chapter 7). In `E05-08`, projection zeros out hallucination-subspace energy from $2.4620$ to `0.0` while preserving **$100.0\%$** of orthogonal speech-signal energy.

Three deterministic listening clips synthesized by [`generate_ch05_audio.py`](../codes/chapters/ch05/examples/generate_ch05_audio.py) accompany this section, sharing a single export gain of `0.9316` without per-file peak normalization (lower playback volume before listening):

| Listening Clip (2.56 s, 16 kHz mono, shared gain 0.9316) | RMS Level (dBFS) | Peak Level (dBFS) | Acoustic Phenomenon & Mechanism |
|---|---|---|---|
| [ch05_clean_speech_sim.wav](../codes/chapters/ch05/audio/ch05_clean_speech_sim.wav) | $-16.068$ | $-3.114$ | Clean speech reference: Speaker A ($f_0\approx 122\ \mathrm{Hz}$) five-syllable formants and unvoiced plosives |
| [ch05_noisy_snr5_sim.wav](../codes/chapters/ch05/audio/ch05_noisy_snr5_sim.wav) | $-14.854$ | $-1.412$ | Exact $+5.0\ \mathrm{dB}$ SNR band-limited babble noise: illustrates phoneme masking and confidence drift |
| [ch05_silence_halluc_trigger.wav](../codes/chapters/ch05/audio/ch05_silence_halluc_trigger.wav) | $-22.884$ | $-3.046$ | Silence hallucination probe: 0.55 s phrase followed by ~1.95 s low-level mains hum (tail $-49.27\ \mathrm{dBFS}$) triggering un-gated AED attention collapse |

<a name="sec-5-2-4"></a>

### 5.2.4 The Post-ASR Text Layer: DF-ASR Semantics-Aware ITN, Punctuation Restoration, and LCP Stabilizers

Many production Voice Agent failures arise not inside the acoustic model, but across the **post-ASR text interface** linking ASR to downstream LLMs. This thin layer shoulders three critical duties:

1. **Semantics-aware Inverse Text Normalization (ITN) and forbidden-span protection**: Acoustic models emit spoken forms (e.g., Mandarin *èr-líng-èr-liù nián shí-èr yuè qī rì xiàwǔ sān diǎn bàn*, "December seventh, twenty twenty-six, three thirty p.m."), whereas tool calls, billing lookups, and captions need written forms (`"2026-12-07 3:30 PM"`). Traditional WFST rule engines (WeTextProcessing, NeMo Sparrowhawk) are fast and auditable but struggle with semantic ambiguity. **DF-ASR** (Zhang et al., `arXiv:2609.02901`) jointly supervises spoken and written dual forms with sequence-level `ITN-MWER` loss and formalizes the **`REQUIRE-ITN` vs. `FORBID-ITN` protocol**: dates, currencies, percentages, and times must be formatted, whereas idioms (*yīxīn-yīyì*, "wholeheartedly"), approximate counts (*sān-wǔ gè rén*, "three to five people"), and fixed expressions (*wànyī*, "just in case") must be protected from numeral conversion. In `E05-11`, a naive numeral converter corrupts `"sān-wǔ gè rén huāle sānbǎi wǔshí yuán"` into `"35 people spent 350 yuan"` (3 over-conversion errors, `0%` protection), whereas `FORBID-ITN` gating reaches **`100%`** on both required formatting and forbidden-span protection. For real-time pipelines, Read-Tag-Write streaming neural ITN (`arXiv:2610.19492`) replaces hand-crafted FSTs with lightweight incremental text models.
2. **Streaming partial-hypothesis stabilizer (LCP + majority voting)**: Streaming ASR emits intermediate hypotheses every $100\ \mathrm{ms}$ whose trailing words flicker (e.g., `"today the wea -> today the sweet-air -> today the weather"`). Feeding raw flicker into downstream LLMs or TTS causes duplicate triggers. Production systems maintain a sliding window $\mathcal{Q}_t$ of length $W$ (e.g., $W=4$) and advance a **strictly monotonic committed prefix** $\mathbf{c}_t$ only when a candidate repeats at least $m_{\mathrm{vote}}$ times (e.g., 2) or when the window's **Longest Common Prefix (LCP)** extends $\mathbf{c}_{t-1}$:

$$\mathbf{c}_t = \arg\max_{\mathbf{p} \in \mathcal{C}_t,\, \mathbf{c}_{t-1} \preceq \mathbf{p}} |\mathbf{p}|, \qquad \mathcal{C}_t = \left\{\mathbf{c}_{t-1}\right\} \cup \left\{\mathbf{s} : \mathrm{cnt}_W(\mathbf{s}) \ge m_{\mathrm{vote}}\right\} \cup \left\{\mathrm{LCP}(\mathcal{Q}_t)\right\} \tag{5-15}$$

Here $\preceq$ denotes the prefix relation. In `E05-09`, running this stabilizer over an 11-step jittery Mandarin stream (which natively exhibits $4$ rollbacks and $7$ erased characters) reduces rollbacks and erased characters to exactly `0`—strictly monotonic—while isolating unstable tails inside the UI preview area.

3. **Punctuation restoration and CJK chunk-boundary stutter cleaning**: Spontaneous speech contains pauses, self-repairs, and rising questions that still require lightweight punctuation models so downstream sentence splitting and tool-argument parsing do not break. Moreover, chunked transducers and token-streaming LLM-ASR often emit single-character stutters across chunk seams (e.g., *wǒ-wǒ-wǒ xiǎng-xiǎng chá-chá diàn-diànnǎo*, "I-I-I want-to-think check-check com-computer"). Blindly collapsing all repeated characters destroys valid Mandarin reduplications like *bàba* ("dad"), *māma* ("mom"), *mànmàn* ("slowly"), *kànkan* ("take a look"), *xiǎngxiang* ("think a bit"), and *xièxie* ("thanks"). Maintaining a `SAFE_REDUPLICATION_CHARS` whitelist—collapsing runs of length $\ge 3$ and non-whitelisted doubles while passing whitelisted legal doubles—lets `E05-10` restore the clean utterance (*wǒ xiǎngxiang chá diànnǎo, kànkan bàba māma mànmàn zǒu, xièxie!*) with zero collateral damage.

![Figure 28: Quantitative evaluation of the streaming LCP stabilizer, reduplication cleaner, and DF-ASR FORBID-ITN protection](../figures_en/fig28_ch05_post_asr_stabilizer.png)

![Figure 105: 2D RNN-T lattice paths, TDT frame-skip transitions, and streaming LCP post-processing architecture](../figures_en/fig105_concept_rnnt_lattice_stabilizer.png)

Together, **Figure 28** and **Figure 105** close the loop across Sections 5.1 and 5.2: an acoustic encoder emits real-time hypotheses via TDT jumps over the 2D $(t,u)$ lattice, and downstream VAD, hallucination-space projection, 3-rule endpointing, LCP monotonic commit, and `REQUIRE/FORBID-ITN` filtering transform that raw stream into clean, stable, billable text for the LLM.

---

<a name="sec-5-3"></a>

## 5.3 Speech Translation and Simultaneous Interpretation (SSOT: SeamlessM4T & Hibiki)

Cross-lingual real-time communication requires translating source speech into target text (**S2TT**) or directly synthesizing target speech (**S2ST**), starting output while the speaker is still mid-sentence (**simultaneous interpretation**). This section serves as the book's single source of truth (SSOT) for speech translation and simultaneous interpretation architectures.

<a name="sec-5-3-1"></a>

### 5.3.1 Cascade Bottlenecks and the Evolution of End-to-End Discrete-Unit & Delayed-Stream Paradigms

Classical speech translation cascades three independent stages (`ASR -> Machine Translation (MT) -> TTS`). Although modular and able to leverage top text LLMs, cascades suffer from three structural bottlenecks:

1. **Irreversible error propagation**: once front-end ASR drops a negation or corrupts a proper noun, downstream text MT cannot recover the truth from the waveform.
2. **Paralinguistic erasure**: the text-only bottleneck strips speaker timbre, pacing, emphasis, sarcastic intonation, and pause rhythm.
3. **Compounded triple buffering**: ASR endpoint wait, MT sentence reordering, and TTS playback buffering add sequentially, pushing end-to-end lag past $3\text{--}5\ \mathrm{s}$.

To break these cascade limits, end-to-end research evolved along two primary tracks. The first is the **UnitY2 direct discrete-unit paradigm**, exemplified by Meta **SeamlessM4T**: it encodes source speech, decodes target text as a semantic anchor, and then predicts discrete speech units via a non-autoregressive text-to-unit decoder driving a vocoder.

The second is the **multi-stream autoregressive delayed-stream paradigm**, pioneered by Google **AudioPaLM** (`arXiv:2306.12925`) and matured by Kyutai **Hibiki** (`arXiv:2502.03382`). It schedules source speech, a target-text chain of thought, and target Mimi audio codebooks inside one Transformer backbone, preserving source timbre and emotion end-to-end at sub-second latency.

<a name="sec-5-3-2"></a>

### 5.3.2 [★★ Advanced] Wait-$k$ Policy, the AL Negative-Lagging Loophole, and Exact LAAL Derivation

At every micro-step, a simultaneous interpreter makes a binary choice: **READ** another source speech chunk for greater certainty, or **WRITE** the next target token to curb latency. Below we derive the canonical fixed **Wait-$k$** policy and the industry latency metrics **AL / LAAL** via our five-step method.

#### Step 1: Physical and Information-Theoretic Intuition

Picture a simultaneous interpreter shadowing a keynote speaker: after waiting for the first $k$ source chunks, the interpreter alternates writing one target word and reading one source chunk. That is **Wait-$k$**. Word order across languages, however, rarely aligns—Japanese, German, and Korean place key verbs at the end of a clause (SOV), whereas English and Mandarin place them near the start (SVO).

If $k$ is too small, the interpreter must speak before hearing the verb and ends up guessing; if $k$ is too large, listeners wait seconds in silence. Scoring latency fairly across models with different output lengths is equally subtle: a flawed metric lets a verbose (over-generating) or truncated (under-generating) system game a negative lag score.

#### Step 2: Minimal Hand-Calculated Toy Examples (Verb Blind Spot & AL Negative-Lagging Loophole)

First examine the word-order blind spot (`E05-12`). Suppose a 6-word SOV source sentence (e.g., Japanese) places its main verb at position $6$, while the SVO target must output that verb at step $2$, with each chunk spanning $320\ \mathrm{ms}$. Under Wait-$k$, target step $t$ sees source prefix $g(t) = \min(t + k - 1, |\mathbf{X}|)$:

- At $k=1$: $g(2) = 2 < 6$ (blind verb anticipation).
- At $k=3$: $g(2) = 4 < 6$ (still blind to the clause-final verb at step 6).
- Only at $k=5$ does $g(2) = 6$ reveal the verb, driving first-word latency up to $5 \times 320 = \mathbf{1{,}600\ \mathrm{ms}}$.

Next verify the `AL` loophole by hand (`E05-13`). Let source duration be $|\mathbf{X}| = 10\ \mathrm{s}$ and reference translation length be $|\mathbf{y}^*| = 10$ words, so the ideal reference rate is $\gamma_{\mathrm{ref}} = |\mathbf{y}^*|/|\mathbf{X}| = 1.0\ \mathrm{word/s}$:

1. **Over-generation loophole (breaks $\mathrm{AL}_{\mathrm{ref}}$)**: A verbose model outputs $|\mathbf{y}| = 20$ words uniformly every $0.5\ \mathrm{s}$, giving $d(t) = 0.5t$ ($\tau = 20$). Scored with $\gamma_{\mathrm{ref}}=1.0$, $\mathrm{AL}_{\mathrm{ref}} = \frac{1}{20}\sum_{t=1}^{20}(0.5t - (t-1)) = 1 - 0.5 \times 10.5 = \mathbf{-4.25\ \mathrm{s}}$, absurdly rewarding rambling.
2. **Under-generation loophole (breaks $\mathrm{AL}_{\mathrm{hyp}}$)**: A lazy model truncates at $|\mathbf{y}| = 5$ words with $d(t) = [1,2,3,4,5]\ \mathrm{s}$ ($\tau = 5$). Scored with hypothesis rate $\gamma_{\mathrm{hyp}} = 5/10 = 0.5\ \mathrm{word/s}$, $\mathrm{AL}_{\mathrm{hyp}} = \frac{1}{5}\sum_{t=1}^{5}(t - 2(t-1)) = \frac{1}{5}(1+0-1-2-3) = \mathbf{-1.00\ \mathrm{s}}$, rewarding omission instead.
3. **LAAL closes both loopholes**: Setting $\gamma^* = \max(|\mathbf{y}|, |\mathbf{y}^*|) / |\mathbf{X}|$ gives $\gamma^* = 20/10 = 2.0$ for over-generation, yielding $\mathrm{LAAL} = \frac{1}{20}\sum_{t=1}^{20}(0.5t - 0.5(t-1)) = \mathbf{+0.50\ \mathrm{s}}$; and $\gamma^* = 10/10 = 1.0$ for under-generation, yielding $\mathrm{LAAL} = \frac{1}{5}\sum_{t=1}^{5}(t - (t-1)) = \mathbf{+1.00\ \mathrm{s}}$. Both exploits vanish simultaneously.

#### Step 3: Zero-Skip Formulation and Degenerate-Limit Check

**Wait-$k$ / STACL** (Ma et al., `arXiv:1810.08398`), extended to multi-$k$ streaming (`arXiv:2005.08595`) and speech-token alignment (`arXiv:2310.14853`), encodes the causal read-write schedule directly into conditional probabilities:

$$g_{\mathrm{wait}\text{-}k}(t) = \min\!\left(t + k - 1,\; |\mathbf{X}|\right), \qquad P(\mathbf{y} \mid \mathbf{X}) = \prod_{t=1}^{|\mathbf{y}|} P\!\left(y_t \;\middle|\; \mathbf{y}_{<t},\, \mathbf{x}_{\le g(t)}\right) \tag{5-16}$$

For any simultaneous policy, let $d(t)$ be the cumulative source audio duration (or chunks) read when emitting target token $t$, and define the cutoff step $\tau(|\mathbf{X}|) = \min\{t \in \{1,\dots,|\mathbf{y}|\} : d(t) \ge |\mathbf{X}|\}$ (or $|\mathbf{y}|$ if never reached). **Length-Adaptive Average Lagging (LAAL)** (Papi et al., `arXiv:2206.05807`) compares $d(t)$ against the ideal zero-lag diagonal $(t-1)/\gamma^*$ anchored to the larger of hypothesis and reference lengths:

$$\begin{aligned}
\gamma^* &= \frac{\max\!\left(|\mathbf{y}|,\, |\mathbf{y}^*|\right)}{|\mathbf{X}|}, \\
\mathrm{LAAL}(\mathbf{X}, \mathbf{y}, \mathbf{y}^*) &= \frac{1}{\tau(|\mathbf{X}|)} \sum_{t=1}^{\tau(|\mathbf{X}|)} \left( d(t) - \frac{t - 1}{\gamma^*} \right).
\end{aligned} \tag{5-17}$$

**Degenerate-limit check**: When hypothesis and reference lengths match ($|\mathbf{y}| = |\mathbf{y}^*|$), $\gamma^* = \gamma_{\mathrm{hyp}} = \gamma_{\mathrm{ref}}$ and all three metrics coincide.

For equal-length Wait-$k$ ($|\mathbf{X}|=|\mathbf{y}|=|\mathbf{y}^*|=10, k=3$), the first $\tau = 8$ steps satisfy $d(t) = t + 2$, so every term $d(t) - (t-1) \equiv 3$, giving $\mathrm{AL}_{\mathrm{hyp}} = \mathrm{AL}_{\mathrm{ref}} = \mathrm{LAAL} = 3.0$ (`E05-13`) and recovering the exact lag constant $k$.

<a name="sec-5-3-3"></a>

### 5.3.3 [★★ Advanced] Adaptive Monotonic Attention (MMA / EMMA) and BLASER 2.0 Semantic Evaluation

Because fixed Wait-$k$ cannot balance latency and anticipation across divergent word orders, adaptive policies let the model decide when to stop reading. **Monotonic Multihead Attention (MMA)** (Ma et al., `arXiv:1909.12406`) predicts a Bernoulli stop probability $p_{i,j} = \sigma(\mathrm{Energy}(\mathbf{s}_{i-1}, \mathbf{h}_j)) \in [0,1]$ per head: at target step $i$ and source step $j$, the head chooses `WRITE` with probability $p_{i,j}$ or `READ`s step $j+1$ with probability $1-p_{i,j}$.

Expected alignment weights $\alpha_{i,j}$ obey a monotonic Markov recursion: stopping at $(i,j)$ happens either by arriving from $(i-1,j)$ and stopping immediately, or by advancing past $(i,j-1)$ without stopping. Defining the arrival probability $q_{i,j} \triangleq \alpha_{i,j} / p_{i,j}$ yields an **exact equivalent recursion free of $0/0$ singularities**:

$$\begin{aligned}
q_{i,1} &= \alpha_{i-1, 1}, \qquad q_{i,j} = \left(1 - p_{i, j-1}\right) q_{i, j-1} + \alpha_{i-1, j} \quad (j \ge 2), \\
\alpha_{i,j} &= p_{i,j}\, q_{i,j}, \qquad \sum_{j=1}^{|\mathbf{X}|} \alpha_{i,j} \le 1.
\end{aligned} \tag{5-18}$$

Substituting $q_{i,j-1} = \alpha_{i,j-1}/p_{i,j-1}$ recovers the textbook identity $\alpha_{i,j} = p_{i,j}((1-p_{i,j-1})\alpha_{i,j-1}/p_{i,j-1} + \alpha_{i-1,j})$, while Eq. `(5-18)` never divides by zero when $p_{i,j-1} = 0$ (`E05-14` explicitly tests zero entries and confirms monotonically advancing expected read positions). **EMMA (Efficient Monotonic Multihead Attention)** (Ma et al., `arXiv:2312.04515`) supplies an unbiased, low-variance alignment estimator that smoothly fine-tunes offline translation models into simultaneous engines, powering Meta SeamlessStreaming.

For translation quality, early S2ST relied on **ASR-BLEU**—transcribing synthesized target speech with Whisper before computing BLEU—which compounds ASR normalization noise and ignores voice quality. Meta **BLASER 2.0** (`arXiv:2401.16247`, EMNLP 2024) operates directly inside **SONAR**, a shared multilingual semantic embedding space spanning ~200 text languages and dozens of speech languages, supporting both reference-based and **reference-free quality estimation (QE)** without a brittle intermediate ASR stage.

![Figure 29: Wait-k simultaneous translation latency-quality Pareto curve and AL vs. LAAL length loopholes](../figures_en/fig29_ch05_s2st_waitk_lagging.png)

<a name="sec-5-3-4"></a>

### 5.3.4 SSOT Flagship Anatomy: The SeamlessM4T Family, StreamSpeech, Hibiki, and Hibiki-Zero

The table below consolidates the landmark open speech-translation and simultaneous-interpretation systems (all primary sources verified; licensing boundaries audited in [`SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json)):

| Representative System | Primary Source | Coverage & Tasks | Core Architecture & Key Innovation |
|---|---|---|---|
| **AudioPaLM** | Google, `arXiv:2306.12925` | Multilingual S2TT / S2ST / ASR / TTS | Unifies PaLM-2 and AudioLM in a shared discrete vocabulary; text-LLM initialization unlocks zero-shot S2ST and voice transfer |
| **SeamlessM4T v1 / v2** | Meta FAIR, `2308.11596` / `2312.05187` | ~100 speech input / ~35 speech output languages | **UnitY2**: w2v-BERT 2.0 encoder + text decoder + **non-autoregressive T2U unit decoder** + HiFi-GAN; CC-BY-NC-4.0 weights |
| **SeamlessStreaming** | Meta FAIR, `arXiv:2312.05187` | ~100-language simultaneous S2TT / S2ST | Embeds **EMMA** (`2312.04515`) into UnitY2 to learn dynamic streaming read/write boundaries instead of fixed Wait-$k$ |
| **SeamlessExpressive** | Meta FAIR, `arXiv:2312.05187` | Expressive voice-preserving S2ST | Combines **Prosody UnitY2** with **PRETSSEL** cross-lingual expressive unit-to-speech synthesis to transfer pace, pauses, emotion, and timbre |
| **StreamSpeech** | ICT CAS, `arXiv:2406.03049` | Streaming ASR + simultaneous S2TT & S2ST | Multi-task two-stage joint learning of translation content and read/write policies, synchronously emitting source text, target text, and target units |
| **Hibiki** | Kyutai, `arXiv:2502.03382` | Real-time voice-preserving S2ST | **Delayed Streams Modeling**: a single Transformer steps source audio, target-text CoT, and target audio together at $80\ \mathrm{ms}$ Mimi frames on consumer/edge hardware |
| **Hibiki-Zero** | Kyutai, `arXiv:2602.11072` | Alignment-free real-time S2ST | **Eliminates brittle word-level forced alignment**: trains on utterance-level offline S2ST, then uses GRPO RL so optimal quality-lag-timbre policies emerge automatically (RL derivations in Chapter 11 & Appendix C `§21.1`) |

One naming distinction warrants care: **SimPOTrans** (Tan et al., `arXiv:2610.35042`) adapts offline models to simultaneous speech translation through a **two-stage RL policy-optimization framework** (`Sim` = Simultaneous, `PO` = Policy Optimization); it is distinct from the text preference method SimPO.

> **Failure Boundary**: Fixed Wait-$k$ cannot simultaneously sustain sub-second latency and low anticipation hallucination across wide word-order gaps (such as SOV-to-SVO pairs like Japanese/German/Korean to English/Mandarin). Likewise, end-to-end voice-preserving S2ST (Hibiki, SeamlessExpressive) suffers cross-lingual timbre drift or accent bleed when source audio contains overlapped speakers or loud background music.

---

<a name="sec-5-4"></a>

## 5.4 Speaker Verification, Speaker Diarization, and Overlapped Speech Recognition

Real meetings, call centers, and in-cabin assistants rarely feature a single isolated speaker. Answering "who is speaking," "during which seconds each person spoke," and "what each person said during simultaneous crosstalk" unites speaker verification (SV), diarization, and multi-talker overlapped ASR.

<a name="sec-5-4-1"></a>

### 5.4.1 Speaker Verification: ECAPA-TDNN, WavLM, and AAM-Softmax Hyperspherical Margins

Given an enrollment utterance $\mathbf{X}_{\mathrm{enr}}$ and a test utterance $\mathbf{X}_{\mathrm{test}}$, speaker verification extracts fixed-dimensional embeddings $\mathbf{e}_1, \mathbf{e}_2 \in \mathbb{R}^D$ and compares their cosine similarity $s = \mathbf{e}_1^\top\mathbf{e}_2 / (\|\mathbf{e}_1\|_2\|\mathbf{e}_2\|_2)$. Core backbones and open stacks include:

- **ECAPA-TDNN** (Desplanques et al., `arXiv:2005.07143`): combines 1D Res2Net multi-scale convolutions, Squeeze-and-Excitation (SE) channel attention, and attentive statistics pooling (weighted mean and standard deviation); an enduring lightweight backbone for verification and TTS speaker conditioning.
- **WavLM** (Chen et al., `arXiv:2110.13900`): pretrained with simulated noise and overlapped-speech denoising; fine-tuned WavLM is the standard high-accuracy verifier and referee encoder behind the TTS similarity metric `SIM-o`.
- **WeSpeaker** (Wang et al., `arXiv:2210.17016`): production PyTorch toolkit offering pretrained ResNet34/293, ECAPA-TDNN, and CAM++ checkpoints plus VoxCeleb and CN-Celeb recipes.

Cross-channel speaker discriminability hinges on upgrading standard cross-entropy to **Additive Angular Margin Softmax (AAM-Softmax / ArcFace)** (Deng et al., `arXiv:1801.07698`). Both embeddings $\mathbf{e}_i$ and class weights $\mathbf{w}_j$ are $L_2$-normalized onto the unit hypersphere; defining $\theta_{i,j} = \arccos(\hat{\mathbf{w}}_j^\top \hat{\mathbf{e}}_i)$, the loss adds an angular penalty $m > 0$ (radians) to the true class $y_i$ with radius scale $s > 0$:

$$\mathcal{L}_{\mathrm{AAM}} = -\frac{1}{N}\sum_{i=1}^{N} \ln \frac{\exp\!\left(s\cos(\theta_{i, y_i} + m)\right)}{\exp\!\left(s\cos(\theta_{i, y_i} + m)\right) + \sum_{j \ne y_i} \exp\!\left(s\cos\theta_{i, j}\right)} \tag{5-19}$$

**Geometric intuition and degenerate-limit check**: Because $\cos(\cdot)$ decreases strictly on $[0, \pi]$, $\theta_{i,y_i} + m \le \pi$ guarantees $\cos(\theta_{i,y_i} + m) < \cos\theta_{i,y_i}$. On the unit hypersphere, every sample must sit at least $m$ radians closer to its true speaker prototype than to any impostor, compacting intra-speaker clusters; setting $m = 0$ recovers scaled cosine Softmax exactly.

In `E05-15`, placing the true prototype at $0^\circ$, sample at $35^\circ$, and nearest impostor at $75^\circ$ ($40^\circ$ gap, $s=16$) gives $m=0$ loss $0.355948$ (exact `0.0` error against analytic cosine cross-entropy). Adding $m=0.2\ \mathrm{rad}$ (~$11.46^\circ$) raises loss to **$1.490109$**, forcing the encoder to tighten same-speaker angles.

Offline verification is governed by **Equal Error Rate (EER)** and **Minimum Detection Cost Function (minDCF)**. For decision threshold $\theta$, let $\mathcal{P}_{\mathrm{fa}}(\theta)$ be the false-acceptance rate on impostors (score $\ge \theta$) and $\mathcal{P}_{\mathrm{fr}}(\theta)$ the false-rejection rate on genuine trials (score $< \theta$):

$$\mathrm{EER} = \mathcal{P}_{\mathrm{fa}}(\theta^*) = \mathcal{P}_{\mathrm{fr}}(\theta^*), \qquad \mathrm{minDCF} = \min_{\theta}\Big[ C_{\mathrm{miss}}\, P_{\mathrm{tgt}}\, \mathcal{P}_{\mathrm{fr}}(\theta) + C_{\mathrm{fa}}\,(1 - P_{\mathrm{tgt}})\,\mathcal{P}_{\mathrm{fa}}(\theta) \Big] \tag{5-20}$$

In high-security banking voice authentication, the genuine prior $P_{\mathrm{tgt}}$ is often set to $0.01$, and accepting an impostor ($C_{\mathrm{fa}}$) is far costlier than prompting a retry ($C_{\mathrm{miss}}$). Consequently, `minDCF` characterizes low-false-alarm operating points far more faithfully than `EER`.

<a name="sec-5-4-2"></a>

### 5.4.2 [★★ Advanced] Four Generations of Speaker Diarization and Permutation-Invariant Training (PIT)

Speaker diarization answers "who spoke when." Over the past seven years, the field progressed through four architectural generations:

1. **Generation 1: End-to-End Neural Diarization (EEND / EEND-EDA, `arXiv:1909.06249`)**: Frames diarization as $T \times S$ framewise multi-label binary classification, natively handling overlaps while using Encoder–Decoder Attractors (EDA) for variable speaker counts. Because speaker tracks have no canonical ordering—swapping Speaker A and Speaker B is equally valid—fixed-order cross-entropy causes oscillating gradients. **Permutation-Invariant Training (PIT)** minimizes loss over all $S!$ speaker permutations $\pi \in \mathfrak{S}_S$:

$$\mathcal{L}_{\mathrm{PIT}}(\hat{\mathbf{Y}}, \mathbf{Y}) = \min_{\pi \in \mathfrak{S}_S} \frac{1}{TS} \sum_{t=1}^{T}\sum_{s=1}^{S} \mathrm{BCE}\!\left(\hat{y}_{t, \pi(s)},\; y_{t, s}\right) \tag{5-21}$$

In the 2-speaker overlap example of `E05-16`, when predictions are accurate except for swapped channels, fixed-order BCE explodes to **$1.915142$**, whereas PIT automatically locks onto permutation `[1, 0]` and reduces loss to **$0.083382$**, eliminating label ambiguity. Pure EEND still degrades on meetings exceeding $5\text{--}10$ minutes due to global attention and attractor drift.

2. **Generation 2: Local Powerset EEND + Global VBx Clustering (pyannote & DiariZen)**: **pyannote.audio 3.1 / `community-1`** (`arXiv:1911.01262`) runs sliding-window **Powerset Segmentation**—encoding silence, single speakers, and pairwise overlaps as mutually exclusive classes—extracts local speaker embeddings, and stitches multi-hour tracks globally via **Variational Bayes HMM clustering (VBx)**. Open frontier **DiariZen** (`arXiv:2604.21507`) pairs structured-pruned WavLM-Large with Conformer powerset segmentation and VBx to set new open benchmarks on far-field overlapped meetings.
3. **Generation 3: Arrival-Time Deterministic Ordering (NVIDIA Sortformer, `arXiv:2409.06656`)**: To eliminate PIT's $S!$ overhead and cross-window streaming label switches, Sortformer orders all speaker tracks deterministically by **first-utterance arrival time** using **Sort Loss**, enabling end-to-end training without permutation search. `Streaming Sortformer v2` runs above $200\times$ RTF and injects speaker kernels directly into streaming Parakeet ASR for joint ASR-diarization (note that Sortformer weights carry a **CC-BY-NC-4.0** non-commercial license).
4. **Generation 4: LLM-Collaborative Diarization & Target-Speaker ASR**: **DiarizationLM** (`arXiv:2401.03506`) applies a fine-tuned text LLM for **Transcript-Preserving Speaker Transfer (TPST)**, fixing diarization boundaries via dialogue coherence without altering ASR words. **SpeakerLM** (`arXiv:2508.06372`) unifies enrollment, diarization, and transcription inside one multimodal LLM. In parallel, **Target-Speaker ASR (TS-ASR)** injects an enrolled voiceprint into a transducer or SpeechLLM to transcribe only the target speaker amid crosstalk.

<a name="sec-5-4-3"></a>

### 5.4.3 Overlapped Speech Serialized Output Training (SOT) and Multi-Talker Evaluation

Roughly $10\%\text{--}20\%$ of meeting and telephone conversation time involves overlapped talkers. Classical PIT separation networks are capped at a fixed head count $S$, and isolated channels cannot exploit conversational continuity—such as Speaker B directly answering Speaker A's question.

**Serialized Output Training (SOT)** (Kanda et al., `arXiv:2003.12687`) offers an elegant sequence-level solution: without modifying decoder topology or capping speaker counts, it orders all utterances strictly by **start timestamp** $t_{\mathrm{start}}^{(1)} \le t_{\mathrm{start}}^{(2)} \le \dots \le t_{\mathrm{start}}^{(M)}$ into one autoregressive target separated by a speaker-change token $\langle\mathrm{sc}\rangle$:

$$\mathbf{y}_{\mathrm{SOT}} = \Big( y_1^{(1)}, \dots, y_{L_1}^{(1)},\; \langle\mathrm{sc}\rangle,\; y_1^{(2)}, \dots, y_{L_2}^{(2)},\; \langle\mathrm{sc}\rangle, \dots,\; y_{L_M}^{(M)},\; \langle\mathrm{eos}\rangle \Big) \tag{5-22}$$

Trained with standard cross-entropy, the decoder attends directly to Speaker 1's transcript while transcribing overlapped Speaker 2. This paradigm integrates naturally with speech LLMs: **LLM-SOT** (`arXiv:2408.17431`) leverages LLM dialogue coherence on AMI and LibriMix; **SA-SOT** (`arXiv:2403.02010`) adds token-level speaker similarity matrices for rapid turn exchanges; **SOP** (`arXiv:2509.04488`) extracts serialized prompts for dense 3+ talker overlaps; and role-labeled SOT (`arXiv:2506.10349`) upgrades anonymous $\langle\mathrm{sc}\rangle$ to explicit tags like `[Doctor]` and `[Patient]`.

![Figure 106: Comparison of multi-talker PIT permutation matching, Powerset clustering, and SOT serialized output training](../figures_en/fig106_concept_sot_pit_diarization.png)

**Multi-talker evaluation and hidden loopholes (MeetEval, `arXiv:2307.11394`; survey `arXiv:2508.02112`)**. Alongside **Figure 106**, verify the exact definitions and failure modes of three standard metrics:

$$\begin{aligned}
\mathrm{DER} &= \frac{D_{\mathrm{miss}} + D_{\mathrm{fa}} + D_{\mathrm{conf}}}{D_{\mathrm{ref}}}, \\
\mathrm{cpWER} &= \frac{\min_{\pi} \sum_{r} \mathrm{ED}\!\left(R_r,\, H_{\pi(r)}\right)}{\sum_{r} |R_r|}, \qquad
c_{\mathrm{tcp}}(i,j) = \begin{cases}
\mathbb{I}[w_i \ne \hat{w}_j], & |t_i - \hat{t}_j| \le \Delta, \\
\infty, & |t_i - \hat{t}_j| > \Delta.
\end{cases}
\end{aligned} \tag{5-23}$$

1. **Unbreakable overlap DER floor for single-speaker clustering (`E05-17`)**: In a $100$-frame meeting where Speaker A talks for the first $60$ frames and Speaker B for the last $60$ frames, $20$ central frames overlap (total reference speech $120$ frames). Even with zero confusion outside overlap, assigning at most one speaker per frame misses all $20$ overlap frames, locking in an unavoidable $\mathrm{DER} = 20 / 120 = \mathbf{16.67\%}$ floor; overlap-capable Powerset EEND reaches `0.0%` DER even under permuted tracks.
2. **Cross-time coincidence loophole in `cpWER`, fixed by `tcpWER` (`E05-18`)**: Because `cpWER` concatenates all words of a speaker across an entire meeting without timestamps, missing `"yes"` at $1.0\ \mathrm{s}$ while hallucinating `"yes"` at $24.5\ \mathrm{s}$ accidentally matches both words for a deceptive **`0.0%`** error rate! **Time-constrained `tcpWER`** imposes a temporal collar $\Delta$ (commonly $5.0\ \mathrm{s}$) forbidding matches beyond $\Delta$, immediately exposing the true **`50.0%`** error on the exact same transcript.

Three deterministic listening clips (shared export gain `1.1333`; lower playback volume first) let you audition voiceprint contrast and two-talker overlap without a GPU:

| Listening Clip (2.56 s, 16 kHz mono, shared gain 1.1333) | RMS Level (dBFS) | Peak Level (dBFS) | Voiceprint & Overlap Diagnostics |
|---|---|---|---|
| [ch05_speaker_a_ref.wav](../codes/chapters/ch05/audio/ch05_speaker_a_ref.wav) | $-14.736$ | $-1.412$ | Speaker A enrollment (low $f_0\approx 122\ \mathrm{Hz}$, formant scale $0.95\times$); Mel-envelope cosine with clean utterance A reaches `0.9973` |
| [ch05_speaker_b_ref.wav](../codes/chapters/ch05/audio/ch05_speaker_b_ref.wav) | $-14.661$ | $-1.412$ | Speaker B enrollment (high $f_0\approx 232\ \mathrm{Hz}$, formant scale $1.24\times$); cross-speaker cosine against A drops to `0.6359` |
| [ch05_overlap_two_talkers.wav](../codes/chapters/ch05/audio/ch05_overlap_two_talkers.wav) | $-16.242$ | $-2.687$ | Two-talker cocktail-party mix: A active on $[0.08, 1.62]\ \mathrm{s}$, B on $[0.92, 2.46]\ \mathrm{s}$, creating a $0.70\ \mathrm{s}$ central overlap |

---

<a name="sec-5-5"></a>

## 5.5 Failure Boundaries and 18 Exercises (E05-01 to E05-18)

<a name="sec-5-5-1"></a>

### 5.5.1 Master Table of Core Mechanism Failure Boundaries

The table below distills falsifiable one-sentence failure boundaries and engineering remedies across all four modules of this chapter for design reviews and incident triage:

| Mechanism Module | Operating Premise | Falsifiable One-Sentence Failure Boundary | Engineering Remedy / Alternative |
|---|---|---|---|
| **CTC Greedy Decoding** | Minimal compute with sharply peaked posteriors | When non-blank mass splits across paths while per-frame blank barely exceeds $0.5$, greedy decoding misses tokens whose prefix-beam marginal is $>2\times$ higher | Enable prefix beam search (Eq. `5-2`) or switch to RNN-T / TDT |
| **RNN-T / TDT Transducers** | Monotonic ASR needing native timestamps and top throughput | Without a per-frame emission cap, extreme noise traps decoding in vertical infinite loops; lacks cross-sentence world knowledge and open instruction following | Enforce `max_symbols_per_step`; use Hybrid CTC+LLM for complex context |
| **Hotword Prompting & Shallow Fusion** | Small-to-medium lists ($<500$) or acoustic pre-filtering | Stuffing $>500$ hotwords into prompts dilutes attention; excessive shallow-fusion weight overrides acoustic log-likelihood gaps and triggers false positives | Trie rollback, TCPGen, GLCLAP retrieval + GRPO, or CTC acoustic spotting |
| **Un-Gated AED / LLM-ASR** | Deployed with front-end VAD and silence calibration | Continuous silence noise $>1.5\ \mathrm{s}$ drives cross-attention off audio (`AUDIORATIO` $< 0.2$), triggering caption boilerplate or induction-head loops | Front-end neural VAD + disable noisy history + Calm-Whisper or Hallucination Space Projection |
| **Naive Rule ITN & Raw Streaming Captions** | Numeric readouts or offline batch jobs only | Missing `FORBID-ITN` corrupts idioms and approximate counts into digits; missing LCP stabilizer and reduplication whitelist cause flicker or delete valid doubles | Adopt `REQUIRE/FORBID-ITN`, monotonic LCP commit, and reduplication whitelist |
| **Fixed Wait-$k$ & Standard AL** | Similar word-order language pairs and matched lengths | Low $k$ on SOV-to-SVO pairs forces blind verb guessing; `AL_ref` and `AL_hyp` output spurious negative lags under over- or under-generation | Switch to EMMA or Hibiki-Zero delayed streams; report `LAAL` and `BLASER 2.0` |
| **Single-Speaker Clustering & Timeless `cpWER`** | Strictly alternating, zero-overlap short dialogues | Any $r\%$ meeting overlap imposes an unbreakable $r\%$ missed-speech DER floor; timeless `cpWER` scores cross-time hallucinations as `0%` error | Use Powerset EEND + VBx / Sortformer / SOT, audited with time-constrained `tcpWER` |

<a name="sec-5-5-2"></a>

### 5.5.2 18 Zero-GPU Exercises (E05-01 to E05-18)

All 18 exercises run as deterministic, pure-NumPy, zero-GPU scripts. Core kernels reside in [`ctc_rnnt_beam.py`](../codes/chapters/ch05/core/ctc_rnnt_beam.py) and [`s2st_waitk_diarize.py`](../codes/chapters/ch05/core/s2st_waitk_diarize.py), the unified runner is [`chapter05_experiments.py`](../codes/chapters/ch05/chapter05_experiments.py), and all 6 listening clips are generated by [`generate_ch05_audio.py`](../codes/chapters/ch05/examples/generate_ch05_audio.py). Run the following from the repository root to verify all 18 numerical results and 6 audio assets in under $0.5\ \mathrm{s}$:

```bash
.venv/bin/python -m codes.chapters.ch05.chapter05_experiments
.venv/bin/python -m codes.chapters.ch05.examples.generate_ch05_audio --check
```

1. **`E05-01` Exact WER/CER Edit Distance & Text Normalization Trap**: Toggle normalization on an English utterance with punctuation and fillers, confirming WER drops from `42.86%` ($N_S=2, N_D=1, N_I=0$) to `0.0%` on the exact same hypothesis; also compute exact CER (`25.0%`) for 2 substitutions in an 8-character Mandarin utterance.
2. **`E05-02` CTC Greedy Mismatch Counterexample & Chapter 0 DP Cross-Check**: Reproduce the 2-frame `[0.55, 0.45]` mismatch where greedy emits `""` (`0.3025`) while prefix beam merges three paths into `[1]` (`0.6975`); confirm wide-beam alignment with `ch00.ctc_forward_logprob` on the Chapter 0 3-frame anchor (probability `0.8`, error $5.55 \times 10^{-17}$).
3. **`E05-03` 2D $(t,u)$ RNN-T Forward Lattice DP vs. Brute-Force Enumeration**: Verify forward DP against all $\binom{4}{2}=6$ paths on a $T=3, U=2$ lattice (error $8.88 \times 10^{-16}$) and on the CTC-impossible $T=2, U=3$ case ($U > T$, $4$ valid paths, error `0.0`).
4. **`E05-04` TDT Frame-Skip Speedup & Exact RNN-T Degenerate Limit**: Confirm `0.0` log-likelihood error when $D_{\max}=1$ (blank $d=1$, non-blank $d=0$) reduces TDT to RNN-T; verify joint evaluations on a 100-frame, 16-token utterance drop from $116$ to $33$ (`71.55%` reduction, `3.515×` speedup).
5. **`E05-05` Encoder–Projector–LLM Rate Budget & Open ASR Pareto Frontier**: Audit $100\ \mathrm{Hz}$ Mel compression through $2\times$ convolution and $4\times / 8\times$ adapters to $12.5\ \mathrm{Hz}$ ($375$ tokens / 30 s) and $6.25\ \mathrm{Hz}$ ($188$ tokens); verify `Canary-Qwen-2.5B` and `Parakeet-TDT-0.6B-v2` form the Pareto frontier, with Parakeet `23.27×` faster than Whisper-v3.
6. **`E05-06` Streaming 3-Rule Endpointing & X-ASR Multi-Chunk Trade-Off**: Test Rule 1 (initial silence `1.85 s` triggers), intra-sentence pause (`0.30 s` does not cut), Rule 2 (trailing silence `0.50 s` triggers), and Rule 3 (`12.10 s` forced cap); confirm relaxing X-ASR chunks from `160 ms` to `960 ms` cuts LibriSpeech-other WER by `1.98` percentage points.
7. **`E05-07` Trie Shallow-Fusion Rescue vs. Over-Biasing False Trigger**: On the `"bar/par"` benchmark, verify $\beta_{\mathrm{hw}}=0.5$ rescues hotword `[1,2,3]` under ambiguity while keeping clear `[4,2,3]` intact, whereas $\beta_{\mathrm{hw}}=2.0$ triggers a false override; verify TCPGen gate $p_{\mathrm{gen}}=0.4$ yields hotword probability `0.63` with exact normalization `1.0`.
8. **`E05-08` Silence Hallucination Attention Probes & Orthogonal Space Projection**: Contrast speech vs. silence collapse on `AUDIORATIO` (`0.84` vs. `0.12`) and normalized entropy (`0.7076` vs. `1.0`); apply $\mathbf{P}_\perp = \mathbf{I} - \mathbf{U}\mathbf{U}^\top$ to an 8D state with 2D hallucination drift, zeroing hallucination energy from `2.462` to `0.0` at `100.0%` speech retention.
9. **`E05-09` Streaming LCP Partial-Hypothesis Stabilizer & Flicker Elimination**: Feed an 11-step jittery hypothesis stream (4 rollbacks, 7 erased characters) into a `window_size=4, min_votes=2` stabilizer, confirming `0` committed rollbacks, `0` erased characters, and monotonic convergence to the clean 8-character Mandarin prefix (*jīntiān tiānqì bùcuò, wǒ*).
10. **`E05-10` CJK Chunk-Boundary Reduplication Cleaner & Legal Whitelist**: Process a stuttered Mandarin string containing both chunk-seam stutters and 6 valid reduplicated words (*xiǎngxiang*, *kànkan*, *bàba*, *māma*, *mànmàn*, *xièxie*), verifying all stutters vanish while every whitelisted double survives intact.
11. **`E05-11` Post-ASR Semantics-Aware ITN (`REQUIRE-ITN` vs. `FORBID-ITN`)**: Compare protected vs. naive numeral conversion across dates, times, currency, percentages, and Mandarin protected idioms/approximations (*sān-wǔ gè rén*, *yīxīn-yīyì*, *wànyī*), verifying naive conversion makes 3 over-conversion errors while protected gating hits `100%` on both metrics.
12. **`E05-12` Wait-$k$ Schedule & SOV-to-SVO Verb Blind-Spot Arithmetic**: Trace $k \in \{1, 3, 5\}$ on a 6-word SOV sentence, confirming visible source prefixes at target step 2 are $2, 4, 6$—forcing blind verb guessing for $k=1, 3$, while $k=5$ reveals the verb at a `1600.0 ms` first-word lag.
13. **`E05-13` `AL_hyp` & `AL_ref` Negative-Lagging Loopholes vs. `LAAL` Two-Sided Fix**: On $|\mathbf{X}|=10\ \mathrm{s}, |\mathbf{y}^*|=10$, verify over-generation ($|\mathbf{y}|=20$) yields `AL_ref = -4.25 s` vs. `LAAL = +0.50 s`, under-generation ($|\mathbf{y}|=5$) yields `AL_hyp = -1.00 s` vs. `LAAL = +1.00 s`, and equal-length Wait-3 yields exact equality (`3.0 s`).
14. **`E05-14` Singularity-Free EMMA Monotonic Attention & Hibiki Delayed Streams**: Run Eq. `(5-18)` on a transition matrix containing exact zero stop probabilities, confirming row sums $\le 1$ (`[0.99, 0.9588, 0.92103]`) and strictly advancing expected source positions (`[2.2828, 3.126, 3.7792]`); verify Hibiki's $\tau_a=2$ offset at $12.5\ \mathrm{Hz}$ Mimi equals `160.0 ms`.
15. **`E05-15` Cosine Speaker Verification, AAM-Softmax Margin & EER/minDCF**: Verify $m=0$ matches cosine Softmax with `0.0` error (loss `0.355948`), while $m=0.2\ \mathrm{rad}$ raises loss to `1.490109` (`+1.13416`); compute exact `EER = 2.5%` (threshold `0.5069`) and normalized `minDCF = 0.29` on synthetic target/impostor scores.
16. **`E05-16` Two-Speaker PIT Loss vs. Fixed-Order Collapse**: On accurately predicted but channel-swapped overlapped tracks, contrast fixed-order BCE (`1.915142`) with minimum-permutation PIT BCE (`0.083382`, locking onto `[1, 0]`), quantifying the `1.83176` ambiguity gap.
17. **`E05-17` Three-Term DER Decomposition & Single-Speaker Overlap Floor**: On a 2-speaker meeting with $20\%$ overlapped frames, verify single-speaker clustering hits an unavoidable `16.67%` missed-speech DER floor even with zero confusion, while Powerset EEND reaches `0.0%` DER despite track permutation.
18. **`E05-18` SOT Start-Time Serialization & `cpWER` vs. `tcpWER` Collar Audit**: Verify unsorted 3-turn inputs serialize strictly to `"hello please start <sc> sure okay <sc> thanks <eos>"`; on a $23.5\ \mathrm{s}$ cross-time coincidence case, confirm `cpWER` misreports `0.0%` while $5.0\ \mathrm{s}$-collar `tcpWER` catches the `50.0%` error (2 edits).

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
10. Xu, K.-T., Xie, F.-L., Tang, X., & Hu, Y. (2025). *FireRedASR: Open-Source Industrial-Grade Mandarin Speech Recognition Models from Encoder-Decoder to LLM Integration*. `arXiv:2501.14350`.
11. NVIDIA NeMo Team (2025). *Parakeet-TDT-0.6B-v3 & Granary: Speech Recognition and Translation Dataset in 25 European Languages*. `arXiv:2509.14128`; `arXiv:2505.11581`.
12. Alibaba Tongyi Lab (2025). *Fun-ASR Technical Report*. `arXiv:2509.12508`.
13. Qwen Team (2026). *Qwen3-ASR Technical Report* (incl. Qwen3-ForcedAligner-0.6B). `arXiv:2601.21337`.
14. Bain, M., Huh, J., Han, T., & Zisserman, A. (2023). *WhisperX: Time-Accurate Speech Transcription of Long-Form Audio*. `arXiv:2303.00747`.
15. Dong, L., & Xu, B. (2020). *CIF: Continuous Integrate-and-Fire for End-to-End Speech Recognition*. `arXiv:1905.11235`.
16. Jia, Y., et al. (2024). *SpeechLLM-XL: Scaling Streaming Speech Recognition with Decoder-Only LLMs*. `arXiv:2410.03752`.
17. Sun, G., Zhang, C., & Woodland, P. C. (2021). *Tree-Constrained Pointer Generator for End-to-End Contextual Speech Recognition* (TCPGen). `arXiv:2109.00627`.
18. Kong, et al. (2025). *Hotword Retrieval + GRPO Contextual Biasing for LLM-ASR*. `arXiv:2512.21828`.
19. Koenecke, A., Choi, A. S. G., Mei, K. X., et al. (2024). *Careless Whisper: Speech-to-Text Hallucination Harms*. ACM FAccT 2024, `arXiv:2402.08021`.
20. Wang, et al. (2025). *Calm-Whisper: Reduce Whisper Hallucination on Non-Speech by Calming Crazy Heads*. Interspeech 2025, `arXiv:2505.12969`.
21. *Reducing Hallucinated Transcripts in Whisper via Hallucination Space Projection* (2026). `arXiv:2609.04561`.
22. Zhang, et al. (2026). *DF-ASR: Dual-Form ASR with Semantics-Aware Inverse Text Normalization for Chinese Speech Recognition*. `arXiv:2609.02901`.
23. Ma, M., Huang, L., Xiong, H., et al. (2019). *STACL: Simultaneous Translation with Implicit Anticipation and Controllable Latency using Prefix-to-Prefix Framework* (Wait-$k$). `arXiv:1810.08398`.
24. Papi, S., Gaido, M., Negri, M., & Turchi, M. (2022). *Over-Generation Cannot Be Rewarded: Length-Adaptive Average Lagging for Simultaneous Speech Translation* (LAAL). `arXiv:2206.05807`.
25. Ma, X., Pino, J., Cross, J., et al. (2020). *Monotonic Multihead Attention* (MMA). `arXiv:1909.12406`; *Efficient Monotonic Multihead Attention* (EMMA, 2023). `arXiv:2312.04515`.
26. Seamless Communication (Meta FAIR) (2023). *SeamlessM4T: Massively Multilingual & Multimodal Machine Translation* (`arXiv:2308.11596`); *Seamless: Multilingual Expressive and Streaming Speech Translation* (`arXiv:2312.05187`); *BLASER 2.0* (`arXiv:2401.16247`).
27. Zhang, S., Fang, Q., Guo, S., et al. (2024). *StreamSpeech: Simultaneous Speech-to-Speech Translation with Multi-task Learning*. ACL 2024, `arXiv:2406.03049`.
28. Labiausse, T., Mazaré, L., Grave, E., et al. (2025). *High-Fidelity Simultaneous Speech-To-Speech Translation* (Kyutai Hibiki). `arXiv:2502.03382`.
29. Kyutai Labs (2026). *Hibiki-Zero: Alignment-Free Simultaneous Speech-to-Speech Translation via Reinforcement Learning*. `arXiv:2602.11072`.
30. Tan, et al. (2026). *SimPOTrans: Self-Adaptation for Offline-to-Simultaneous Speech Translation via RL*. `arXiv:2610.35042`.
31. Deng, J., Guo, J., Xue, N., & Zafeiriou, S. (2019). *ArcFace: Additive Angular Margin Loss for Deep Face Recognition* (AAM-Softmax). `arXiv:1801.07698`.
32. Desplanques, B., Thienpondt, J., & Demuynck, K. (2020). *ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation in TDNN Based Speaker Verification*. `arXiv:2005.07143`.
33. Chen, S., Wang, C., Chen, Z., et al. (2022). *WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing*. `arXiv:2110.13900`.
34. Wang, H., Liang, C., Wang, S., et al. (2023). *WeSpeaker: A Research and Production Oriented Speaker Embedding Learning Toolkit*. `arXiv:2210.17016`.
35. Fujita, Y., Kanda, N., Horiguchi, S., et al. (2019). *End-to-End Neural Speaker Diarization with Permutation-Free Objectives* (EEND). `arXiv:1909.06249`.
36. Bredin, H., Yin, R., Coria, J. M., et al. (2020). *pyannote.audio: Neural Building Blocks for Speaker Diarization*. `arXiv:1911.01262`; Han, J., et al. (2026). *DiariZen*. `arXiv:2604.21507`.
37. Park, T. J., et al. (2024). *Sortformer: Seamless Integration of Speaker Diarization and ASR by Bridging Timestamp Tokens and Speaker Tokens*. `arXiv:2409.06656`.
38. Wang, Q., Huang, Y., Zhao, G., et al. (2024). *DiarizationLM: Language Models as Post-Processors for Speaker Diarization*. `arXiv:2401.03506`; *SpeakerLM* (2025). `arXiv:2508.06372`.
39. Kanda, N., Gaur, Y., Wang, X., Meng, Z., & Yoshioka, T. (2020). *Serialized Output Training for End-to-End Overlapped Speech Recognition* (SOT). `arXiv:2003.12687`.
40. von Neumann, T., Boeddeker, C., Kinoshita, K., et al. (2023). *MeetEval: A Toolkit for Computation of Word Error Rates for Meeting Transcription Systems*. `arXiv:2307.11394`.
