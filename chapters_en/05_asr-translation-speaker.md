# Chapter 5: ASR, Post-ASR Text, Simultaneous Translation & Speaker Intelligence

🌐 [简体中文](../chapters/05_asr-translation-speaker.md) ｜ **English**

Building on the acoustic front-ends, self-supervised representations, neural codecs, and multi-stream omni backbones from Part I, we now enter Part II: **Core Tasks**. This chapter examines the three pillars of understanding human speech: automatic speech recognition (ASR), simultaneous speech translation (S2TT / S2ST), and speaker intelligence (verification, diarization, and overlapped speech transcription).

Turning waveforms into production-ready text demands far more than acoustic modeling alone. Silence-induced caption hallucinations, missed rare brand names, flickering streaming hypotheses, inverse text normalization (ITN) errors on numeric idioms, and speaker track swaps during overlapped speech are the real bottlenecks that decide whether a speech system survives production deployment.

> **Prerequisites & Dual-Track Reading Guide**: This chapter belongs to **Gate 2b** and assumes familiarity with 1D CTC from Chapter 0 (`§0.4.1`) and the foundations in Chapters 1–4. The text follows a dual-track layout: the **core track** covers ASR paradigms, the post-ASR text layer, simultaneous translation architectures, and speaker system selection; on a first pass, readers may skip subsections marked `[★★ Advanced]`. All pure-NumPy, zero-GPU kernels live in [`ctc_rnnt_beam.py`](../codes/chapters/ch05/core/ctc_rnnt_beam.py) and [`s2st_waitk_diarize.py`](../codes/chapters/ch05/core/s2st_waitk_diarize.py), with 18 exercises in [`chapter05_experiments.py`](../codes/chapters/ch05/chapter05_experiments.py).

> **Minimal Operational Metric Box #2 (ASR, Translation, and Multi-Talker Evaluation; full tables and pitfalls in Chapter 13)**
>
> - **Word / Character Error Rate** $\mathrm{WER} = (N_S + N_D + N_I)/N\ (\downarrow)$ and $\mathrm{CER}\ (\downarrow)$: substitutions $N_S$, deletions $N_D$, and insertions $N_I$ divided by reference length $N$ (kept notationally distinct from the Chapter 3 discriminator $\mathcal{D}_\phi$). **Evaluation red line**: casing, punctuation, disfluency, and number normalization can shift $\mathrm{WER}$ by tens of percentage points on the exact same hypothesis; cross-paper comparisons require identical normalizers (`→ Chapter 13`).
> - **Translation Quality & Simultaneous Latency** $\mathrm{BLEU}\ (\uparrow)$ / $\mathrm{ASR\text{-}BLEU}\ (\uparrow)$, $\mathrm{AL}/\mathrm{LAAL}\ (\downarrow)$: $\mathrm{BLEU}$ measures $n$-gram overlap; $\mathrm{AL}/\mathrm{LAAL}$ measure average lagging relative to an ideal constant-rate policy in word steps or milliseconds (`LAAL` closes the negative-lagging loophole under under- and over-generation; `→ Chapter 13`).
> - **Diarization Error Rate** $\mathrm{DER} = (D_{\mathrm{miss}} + D_{\mathrm{fa}} + D_{\mathrm{conf}})/D_{\mathrm{ref}}\ (\downarrow)$: missed speech, false alarm, and speaker confusion durations as a fraction of reference speech duration under the optimal one-to-one speaker mapping (`→ Chapter 13`).
> - **Concatenated Minimum-Permutation WER** $\mathrm{cpWER}\ (\downarrow)$ and **Time-Constrained** $\mathrm{tcpWER}\ (\downarrow)$: minimum edit distance across all speaker permutations after concatenating each speaker's utterances; `tcpWER` adds a temporal tolerance gate $\Delta$ to block accidental cross-time matches (`→ Chapter 13`).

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

In `E05-02`, running Eq. (5-2) with a sufficiently wide beam on the 3-frame anchor example from Chapter 0 matches `ctc_forward_logprob` in [`math_foundations.py`](../codes/chapters/ch00/core/math_foundations.py) to machine precision (error $5.55 \times 10^{-17}$). Still, no beam width can fix CTC's two structural limits: framewise conditional independence prevents an internal language model, and emitting at most one token per frame enforces $U \le T$.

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

**Degenerate-limit checks**: First, in the **fast-speech limit $U > T$**, CTC has zero valid paths, whereas Eq. (5-4) still admits exactly $\binom{T+U-1}{U} > 0$ valid alignments (`E05-03` verifies $4$ paths for $T=2, U=3$). Second, in the **empty-label limit $U=0$**, all vertical edges vanish and Eq. (5-4) reduces to the all-blank product $\prod_{t=1}^{T}\varnothing(t,0)$, matching 1D CTC.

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

**Degenerate-limit check**: Setting $D_{\max}=1$ with $P_{\mathrm{dur}}(d=0)=1$ for non-blank emissions and $P_{\mathrm{dur}}^{(\varnothing)}(d=1)=1$ for blank emissions collapses Eq. (5-7) term-for-term back to standard RNN-T Eq. (5-4).

In `E05-04`, this exact reduction yields `0.0` error. On a $T=100$-frame, $16$-token utterance, standard RNN-T needs $116$ joint evaluations, whereas $D_{\max}=4$ TDT needs only **$33$**—a $71.55\%$ reduction and **$3.515\times$** speedup—while producing word timestamps natively. This mechanism is the mathematical engine behind NVIDIA **Parakeet-TDT**'s leading throughput.

<a name="sec-5-1-4"></a>

### 5.1.4 AED, Whisper Anatomy, and Encoder–Projector–LLM Architectures

Unlike monotonic CTC and RNN-T models, **Attention Encoder–Decoder (AED)** architectures generate the target text autoregressively via global cross-attention over encoder states:

$$P_{\mathrm{AED}}(\mathbf{y} \mid \mathbf{X}) = \prod_{u=1}^{U} P\!\left(y_u \;\middle|\; \mathbf{y}_{<u},\, \mathbf{H}\right), \qquad \mathcal{L}_{\mathrm{AED}} = -\sum_{u=1}^{U} \ln P\!\left(y_u \;\middle|\; \mathbf{y}_{<u},\, \mathbf{H}\right) \tag{5-8}$$

Acoustic encoders evolved across two generations: **Conformer** (Gulati et al., `arXiv:2005.08100`) sandwiches multi-head self-attention and depthwise separable convolutions inside Macaron feed-forward blocks to capture both global context and local phonetic structure. **FastConformer** (Rekesh et al., `arXiv:2305.05084`) increases front-end striding to $8\times$ (roughly $2.8\times$ faster encoding) and supports local window attention for multi-hour audio.

Production systems also widely adopt **Hybrid CTC/AED joint training**, $\mathcal{L} = \lambda\mathcal{L}_{\mathrm{CTC}} + (1-\lambda)\mathcal{L}_{\mathrm{AED}}$ (commonly $\lambda \approx 0.3$), using the auxiliary CTC loss to enforce monotonic encoder representations and stabilize attention convergence.

**Deep Dive: Whisper AED Decoding (`arXiv:2212.04356`)**. OpenAI Whisper uses a standard Transformer encoder–decoder trained on 680k hours (expanded to 5M hours in v3) of weakly supervised multilingual audio. Three signature engineering choices govern its runtime behavior:

1. **Fixed 30-second Mel window**: 16 kHz audio is converted into 80-bin (128-bin in v3) log-Mel spectrograms ($10\ \mathrm{ms}$ hop, $3{,}000$ frames), downsampled by two strided convolutions to $50\ \mathrm{Hz}$ ($1{,}500$ frames), and combined with fixed 30-second absolute positional encodings.
2. **Multitask control-token prefix**: the decoder prefixes `<|startoftranscript|><|lang|><|transcribe/translate|><|notimestamps|>` to switch between language ID, transcription, English translation, and 20 ms quantized timestamp prediction.
3. **Inference defense heuristics**: lacking hard monotonic constraints, Whisper relies on a **compression-ratio threshold** (catching repetition loops), a **no-speech probability threshold** (`no_speech_prob`), and **temperature fallback**. When greedy decoding triggers high compression or low average log-probability, the decoder resamples along a schedule $0.0 \to 0.2 \to \dots \to 1.0$.

**Open-Data, Open-Recipe Counterpart: CMU OWSM Family**. Because Whisper's training corpus remains opaque, Carnegie Mellon University and ESPnet released the fully transparent **OWSM** series (Apache-2.0): **`OWSM v3.1`** (Peng et al., `arXiv:2401.16658`) adopts E-Branchformer across 180k hours and 151 languages; **`OWSM-CTC`** (`arXiv:2402.12654`) uses an encoder-only non-autoregressive CTC architecture to suppress decoder hallucination loops; and **`OWSM v4`** (`arXiv:2506.00338`) scales further using cleaned YODAS web corpora.

![Figure 25: Comparison of WER and alignment mechanisms across ASR paradigms under clean and noisy conditions](../figures_en/fig25_ch05_ctc_vs_aed_wer.png)

**Figure 25** summarizes the accuracy and robustness landscape across CTC, RNN-T/TDT, AED, and LLM-ASR. Recent speech recognition has advanced further into the **Encoder–Projector–LLM** paradigm: a pretrained speech encoder $\mathrm{Enc}_\phi$ extracts $25\text{–}50\ \mathrm{Hz}$ continuous features, a temporal downsampling projector $\mathrm{Proj}_\psi$ compresses sequence length into an LLM prefix, and the system trains with standard language-model cross-entropy:

$$\mathcal{L}_{\mathrm{LLM\text{-}ASR}} = -\sum_{u=1}^{U} \ln P_{\theta}\!\left(y_u \;\middle|\; \mathbf{p}_{\mathrm{ctx}},\, \mathrm{Proj}_\psi(\mathrm{Enc}_\phi(\mathbf{X})),\, \mathbf{y}_{<u}\right) \tag{5-9}$$

**SLAM-ASR** (`arXiv:2402.08846`; framework `arXiv:2601.09385`) showed that freezing both the speech encoder and the LLM while training only a frame-stacking linear projector delivers strong English ASR. **Seed-ASR** (`arXiv:2407.04675`) connects a 2B self-supervised Conformer via $4\times$ frame stacking ($40\ \mathrm{ms} \to 160\ \mathrm{ms}$) to an LLM, achieving $10\%\text{–}40\%$ relative WER reduction and native contextual hotword comprehension.

In `E05-05`, a rate-budget audit on 30-second audio illustrates the compression: $100\ \mathrm{Hz}$ Mel frames drop via $2\times$ convolution to $50\ \mathrm{Hz}$ ($1{,}500$ frames), and then via a $4\times$ or $8\times$ adapter to $12.5\ \mathrm{Hz}$ ($375$ tokens) or $6.25\ \mathrm{Hz}$ ($188$ tokens), matching typical human speech rates of roughly $3\text{–}4\ \mathrm{tokens/s}$.

![Figure 104: Encoder-Projector-LLM ASR pipeline and comparison of three adapter topologies](../figures_en/fig104_concept_llm_asr_pipeline.png)

**Figure 104** contrasts how classic adapters packaged in `FunASR`—frame-stacking MLPs, 64-query sliding Q-Formers, and 2-layer downsampling Transformers—bridge the acoustic-to-LLM rate mismatch. Beyond 30-second windows, however, AED and LLM-ASR still face boundary word slicing and timestamp drift, addressed by three major production aligners:

| Long-Form & Forced Alignment System | Primary Source | Long-Audio Chunking (Multi-Hour) | Word-Level Timestamp Mechanism | Strengths & Boundaries |
|---|---|---|---|---|
| **WhisperX** | Bain et al., `arXiv:2303.00747` | Neural VAD splits and merges on natural pauses ($\le 30\ \mathrm{s}$), enabling batched inference (~$12\times$ speedup) | Discards native Whisper timestamps; aligns via external `wav2vec 2.0` phoneme model + DTW | Sharp word boundaries, but requires a per-language phoneme model |
| **NeMo Forced Aligner (NFA)** | Rastorgueva et al., Interspeech 2023 | `FastConformer-CTC` with local sliding-window attention scaling linearly past 1 hour | Decoupled Viterbi forced alignment over frame-level CTC logits for word/utterance bounds | Monotonic guarantee and industrial stability; requires matching CTC model |
| **Qwen3-ForcedAligner-0.6B** | Alibaba Qwen, `arXiv:2601.21337` | Native 3–5 min window; longer audio uses sequential chunking with offset tracking | **Non-autoregressive LLM slot filling**: inserts timestamp slots into text and predicts all bounds in one forward pass | No autoregressive drift; supports 11 languages and batched engine acceleration |

<a name="sec-5-1-5"></a>

### 5.1.5 2025–2026 Industrial and Open-Source Frontier Landscape (Protocol Split & Anchors)

Before making architectural choices, separate the **two Open ASR Leaderboard evaluation protocols** active as of **December 2026**. Never mix scores across suites; full per-dataset tables live in [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json), [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md), and [Chapter 13 §13.4](13_evaluation-benchmarks-selection.md#sec-13-4):

- **Legacy 8-Dataset Suite**: AMI, Earnings22, GigaSpeech, LibriSpeech-clean/other, SPGISpeech, TED-LIUM v3, and VoxPopuli (matching Figure 27 and `E05-05` historical baselines).
- **Revised 2026 9-Dataset Suite (v1.18.0 with noisy URGENT24)**: retires saturated LibriSpeech and adds far-field noisy **URGENT24** plus 2 private splits (7 public + 2 private), with $\mathrm{RTFx} = T_{\mathrm{audio}} / T_{\mathrm{compute}}$ timed on $1\times$ H200. Adding URGENT24 shifts identical models upward by $+0.5\text{–}1.8$ pp (e.g., `Qwen3-ASR-1.7B` moves from `5.59%` to `6.15%`, and `Parakeet-TDT v3` from `6.32%` to `6.95%`).

The table below distills 2026 Pareto anchors across all four ASR paradigms alongside verified commercial licensing (omitting per-dataset dumps already housed in `HB-06`):

| Frontier Anchor & Scale | Architecture (Encoder / Decoder) | Protocol & EN Avg WER (% $\downarrow$) | Throughput $\mathrm{RTFx}$ ($\uparrow$) | License & Engineering Highlights (Primary Source) |
|---|---|---|---|---|
| **Cohere Transcribe 2** (2B / Nano 450M) | FastConformer / Lightweight Transformer Dec | **2026 9-Set**: **4.97** (7-pub **4.39**); Nano 5.77 / 5.22 | $8{,}718\times$ / **$20{,}472\times$** (H200) | **Apache-2.0**; 14 enterprise langs, native word timestamps, auto-LID, toggleable verbatim/clean modes (CohereLabs HF) |
| **IBM Granite Speech 5.0 TurboCTC** (470M) | Pyramidal Conformer / **Non-AR CTC** | **Paper 7-Set**: **5.51** (Oct 7-lang) / 5.72; **9-Set**: 7.41 (EN-v1) | **$13{,}715\times$** / **$21{,}435\times$** (H200) | **Apache-2.0**; block-diagonal self-attention + self-conditioning, surpassing legacy `Granite-3.3-8B` (`2505.08699` 31×) at $17\times$ fewer params (`arXiv:2609.20104`) |
| **Qwen3-ASR-1.7B** (and 0.6B) | AuT Encoder / Qwen3 LLM | **Legacy 8-Set**: **5.59**; **9-Set**: 6.15 | $836\times$ (H200); 0.6B $2{,}000\times$ (C=128) | **Apache-2.0**; 30 languages + 22 Chinese dialects; AISHELL-2 CER **2.71%**, SpeechIO **2.88%**, singing ASR (`arXiv:2601.21337`) |
| **Canary-Qwen-2.5B** & **Canary-1B-v2** | FastConformer / Qwen3 or AED | **Legacy 8-Set**: **5.63** (2.5B) | $418.28\times$ (2.5B) | Both **CC-BY-4.0** commercial-OK (`L04`); `Canary-1B-v2` trained on 1M-hr **Granary** (`arXiv:2505.13404`) covers 25 European langs ASR+AST (`arXiv:2509.14128`) |
| **Parakeet-TDT-0.6B v2 / v3** | FastConformer / **TDT Transducer** | **Legacy 8-Set**: **6.05** (v2) / 6.32 (v3); **9-Set**: 6.95 (v3) | $3{,}386\times$ (A100) / **$14{,}320\times$** (H200 v3) | **CC-BY-4.0** commercial-OK; zero hallucination loops, native word timestamps; v3 spans 25 EU langs via **Granary** (`2505.13404`, `arXiv:2509.14128`) |
| **Whisper-large-v3 / turbo** | Conv1D + 32-Enc 32-Dec / 4-Dec AED | **Legacy 8-Set**: 7.44 / 7.83; **9-Set**: 8.24 | $145.51\times$ (old) / $471\times$ (H200) | **MIT** 99-language baseline; trails specialized models on AISHELL-1 (5.14%) and meetings (18.87%) (`2212.04356`) |

Beyond the English Pareto curve, seven specialized ecosystems define 2025–2026 Chinese, massively multilingual, edge-streaming, and long-form ASR:

1. **FireRedASR2S (`arXiv:2603.10420`, Apache-2.0)**: Upgrades the original `FireRedASR` (`arXiv:2501.14350`, AED 1.1B 3.18% / LLM 8.3B 3.05%) into an all-in-one industrial suite unifying `FireRedASR2-LLM` (**2.89%** 4-set Mandarin CER, **11.55%** across 19 dialects, plus singing ASR), `FireRedVAD` (0.6M), `FireRedLID` (100+ langs), and `FireRedPunc`.
2. **SenseVoice (`arXiv:2407.04051`) & Fun-ASR (`arXiv:2509.12508`)**: `SenseVoice` applies Low Frame Rate stacking (`lfr_m=7, lfr_n=6`, $60\ \mathrm{ms}$ stride / **$16.67\ \mathrm{Hz}$**) to a SANM encoder emitting transcript, LID, emotion, and audio events in one pass. `Fun-ASR / FunASR-Nano` (~800M) pairs SANM + a 2-layer adapter + Qwen-0.6B while retaining an auxiliary CTC head for alignment and hotword spotting, refined with RL (see Chapter 11).
3. **Dolphin ASR (`arXiv:2503.20212`, Apache-2.0) & GLM-ASR-Nano-2512**: `Dolphin` covers 40 Eastern languages and 22 Chinese dialects (212k hours) via an E-Branchformer encoder and two-level language/dialect prefix tokens unifying ASR/VAD/LID. `GLM-ASR-Nano-2512` targets low-volume whispered and dialectal Mandarin with native vLLM acceleration.
4. **Meta Omnilingual ASR (`arXiv:2511.09690`, Apache-2.0)**: Scales wav2vec 2.0 SSL pretraining up to **7B** parameters with an LLM-inspired encoder–decoder across **1,600+ languages** (including 500+ previously unsupported tongues), enabling zero- and few-shot in-context language onboarding.
5. **Mistral Voxtral (`arXiv:2507.13264`) & Voxtral Realtime (`arXiv:2602.11298`, Apache-2.0)**: `Voxtral` (Mini 3B / Small 24B) handles 40-minute audio understanding and transcription; `Voxtral Realtime` adopts a causal encoder, **Ada RMS-Norm delay conditioning**, and Delayed Streams Modeling (DSM) for sub-second streaming ASR (its commercial `Voxtral Transcribe 3` hits `5.89%` on the 9-set suite).
6. **Edge Streaming & Hour-Scale Specialists — Moonshine v1/v2, X-ASR, and VibeVoice-ASR**: **Moonshine v1** (`arXiv:2410.15608`) uses RoPE variable-length encoding to avoid Whisper's 30 s zero-padding overhead, and **Moonshine v2** (`arXiv:2602.12241`, MIT for EN/streaming) adds an *Ergodic Streaming Encoder* decoupling TTFT from utterance length. **X-ASR Zipformer** uses multi-chunk training for CPU `sherpa-onnx` (`160`→`960 ms` drops LibriSpeech-other WER from `8.75%` to `6.77%`). **Microsoft VibeVoice-ASR** (`arXiv:2601.18184`, MIT) leverages a $7.5\ \mathrm{Hz}$ continuous tokenizer for single-pass hour-scale speaker-attributed transcription without chunking (see Chapter 15).
7. **Commercial Cloud Anchors — ElevenLabs Scribe v3 & Google Chirp 3**: `Scribe v3` covers 90+ languages (`5.38%` 7-pub / `9.18%` URGENT24, `$0.20–$0.38/hr`) with word timestamps, diarization, and a dedicated clinical **`Scribe v3 Live Medical`** tier (see Chapter 18); `Chirp 3` pairs cloud multilingual ASR/diarization with 10 s instant custom voice cloning.

![Figure 27: 2025–2026 open-source ASR frontier comparing WER against throughput on the Pareto boundary](../figures_en/fig27_ch05_open_asr_frontier.png)

Read **Figure 27** and `E05-05` with both evaluation generations in mind. On the legacy 8-dataset 6-model baseline, `Canary-Qwen-2.5B` (5.63% @ 418×) and `Parakeet-TDT-0.6B v2` (6.05% @ 3,386×, **$23.27\times$** faster than Whisper-v3) formed the Pareto boundary. Under late-2026 architectures and protocols, **non-AR TurboCTC (`Granite 5.0`, `21,435×`)** and **compact FastConformer decoding (`Cohere Transcribe 2`, `4.97%`)** confirm the same law: pure LLM decoders have not displaced specialized acoustic decoders across accuracy and speed.

---

<a name="sec-5-2"></a>

## 5.2 Streaming Transcription, Hotword Biasing, Hallucination Suppression, and the Post-ASR Text Layer

Offline transcription is judged by average error rate, whereas live captions and Voice Agents live or die by time-to-first-token, endpointing, rare-entity recall, and filtering silence hallucinations or dirty text. Following the signal path of a real streaming pipeline, this section unpacks four defenses: chunked encoding and endpointing, contextual hotword biasing, silence-hallucination suppression, and the post-ASR text interface.

<a name="sec-5-2-1"></a>

### 5.2.1 [★★ Advanced] Streaming RNN-T $(t,u)$, Chunk-Causal LLM-ASR, and 3-Rule Endpointing

Standard Encoder–Projector–LLM pipelines are inherently offline: bidirectional encoder self-attention waits for the entire utterance before prefilling the LLM. Breaking this barrier requires co-designing three coupled streaming components:

1. **Chunk-causal encoding and state caching**: Replacing bidirectional attention with fixed-duration causal chunks (typically $160\text{–}1{,}280\ \mathrm{ms}$) and reusing encoder KV caches keeps compute linear $O(T)$. **CUSIDE** (`arXiv:2203.16758`) recursively simulates right context at chunk boundaries to recover lookahead loss; **SpeechLLM-XL** (`arXiv:2410.03752`) uses CTC forced alignment to interleave `(audio chunk, aligned text)` for unbounded streaming; **NIM4-ASR** (`arXiv:2604.18105`) reuses cross-chunk intermediate activations to reduce LLM streaming prefill latency.
2. **Continuous Integrate-and-Fire (CIF) and CTC-guided alignment**: To bridge framewise audio and tokenwise decoding, **CIF** (Dong & Xu, `arXiv:1905.11235`, the alignment engine behind Paraformer) predicts a scalar weight $\alpha_t = \sigma(\mathbf{w}^\top\mathbf{h}_t)\in(0,1)$ per frame, accumulates weights until crossing $\beta_{\mathrm{cif}} = 1.0$ to fire an integrated acoustic vector, and matches token count via a quantity loss $\mathcal{L}_{\mathrm{qua}}$:

$$\mathbf{c}_i = \sum_{t} \tilde{\alpha}_{t,i}\,\mathbf{h}_t, \qquad \sum_{t} \tilde{\alpha}_{t,i} = 1, \qquad \mathcal{L}_{\mathrm{qua}} = \left|\sum_{t=1}^{T} \alpha_t - U\right| \tag{5-10}$$

3. **Token emission policies (Read/Write) and streaming session modes**: Emitting too early causes severe caption flicker, whereas emitting too late inflates latency. Recent advances include monotonic chunkwise policies with minimum-latency regularization for decoder-only LLMs (**MoChA**, `arXiv:2601.22779`), factorized delayed streams separating time-filler tokens from lexical predictions (**F-DSM**, `arXiv:2610.04333`, complementing `Voxtral Realtime` `arXiv:2602.11298`), and confidence-gated commit policies for full-duplex agents (**X2Streaming-ASR**, `arXiv:2609.08672`). Production wrappers (such as `Qwen3-ASR` edge streaming and `Moonshine v2` `arXiv:2602.12241`) expose three session modes: **native token streaming** (~$100\ \mathrm{ms}$ latency, occasional boundary glitches), **fixed non-overlapping windows**, and **cumulative re-decoding with confirmed prefixes** (highest accuracy, paired with VAD silence skipping and end-of-utterance full refinement).

Streaming ASR also needs an explicit rule deciding when an utterance has ended, avoiding infinite hangs or mid-pause cutoffs. In pure-CPU edge transducers (such as `sherpa-onnx` Zipformer), battle-tested **3-Rule Endpointing** is written directly as a Boolean predicate (verified in `E05-06`):

$$\mathrm{End}(s_{\mathrm{trail}}, h_{\mathrm{sp}}, d_{\mathrm{utt}}) =
\mathbb{I}\!\left[d_{\mathrm{utt}} \ge D_{\mathrm{ep},3}\right] \;\vee\;
\mathbb{I}\!\left[\neg h_{\mathrm{sp}} \wedge s_{\mathrm{trail}} \ge D_{\mathrm{ep},1}\right] \;\vee\;
\mathbb{I}\!\left[h_{\mathrm{sp}} \wedge s_{\mathrm{trail}} \ge D_{\mathrm{ep},2}\right] \tag{5-11}$$

Typical conversational thresholds are Rule 1 $D_{\mathrm{ep},1} = 1.8\ \mathrm{s}$ (initial-silence timeout when no speech has been decoded, preventing false-wake hangs), Rule 2 $D_{\mathrm{ep},2} = 0.45\ \mathrm{s}$ (trailing-silence commit after speech, tolerating $0.30\ \mathrm{s}$ breath pauses), and Rule 3 $D_{\mathrm{ep},3} = 12.0\ \mathrm{s}$ (hard utterance cap ensuring continuous monologues flush caches periodically).

![Figure 26: Streaming transducer and chunked encoder latency-WER trade-offs and 3-rule endpointing](../figures_en/fig26_ch05_rnnt_streaming_latency.png)

When reading **Figure 26**, keep Audio Evaluation Red Line #3 in mind: any claim of "real-time streaming" must disclose the **algorithmic lookahead chunk size** (e.g., `160 ms` vs. `960 ms`), **trailing endpoint threshold**, and **hardware model plus concurrency**.

<a name="sec-5-2-2"></a>

### 5.2.2 Contextual Hotword Biasing: Prompt Dilution, Trie Shallow Fusion, and TCPGen

General-purpose ASR struggles on long-tail proper nouns—contact names, generic drug names, code identifiers, and enterprise product lines. Production systems follow four contextual-biasing tracks depending on list size and backbone architecture:

1. **LLM contextual prompting**: Inserting hotwords directly into the system prompt (as in Seed-ASR and Fun-ASR) requires zero architecture changes and resolves homophones via context. Beyond $100\text{–}500$ hotwords, however, attention dilutes sharply, inflating time-to-first-token and triggering **spurious hotword hallucinations**.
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

$$\begin{aligned}
\mathrm{AUDIORATIO} &= \sum_{j \in \mathcal{A}} w_j, \qquad \tilde{p}_j = \frac{w_j}{\mathrm{AUDIORATIO}}, \\
\mathrm{AUDIOENTROPY}_{\mathrm{norm}} &= -\frac{1}{\ln |\mathcal{A}|}\sum_{j \in \mathcal{A}} \tilde{p}_j \ln \tilde{p}_j
\end{aligned} \tag{5-13}$$

During valid speech, attention focuses sharply on matching audio frames (`E05-08`: $\mathrm{AUDIORATIO}=0.84$, normalized entropy $0.7076$). Once silence hallucination begins, attention flees audio and flattens uniformly across audio keys ($\mathrm{AUDIORATIO}$ plunges to $0.12$, normalized entropy hits $1.0000$), letting the probe abort or re-decode in real time. Because end-to-end ASR also outputs overconfident $>0.7$ probabilities on wrong tokens at low SNR, temperature scaling or selective post-calibration is needed to curb expected calibration error (ECE) before downstream dialogue agents trust misrecognized tokens.

3. **Training-free representation intervention — Hallucination Space Projection**: Recent work (`arXiv:2609.04561`) leaves model weights untouched. It collects a small calibration set of pure silence and background noise, extracts decoder hidden states $\mathbf{H}_{\mathrm{cal}} \in \mathbb{R}^{N_{\mathrm{cal}} \times d}$, takes the top $r$ right singular vectors via SVD as an orthonormal basis $\mathbf{U} \in \mathbb{R}^{d \times r}$ ($\mathbf{U}^\top \mathbf{U} = \mathbf{I}_r$), and projects each inference hidden state onto its orthogonal complement:

$$\mathbf{P}_{\perp} = \mathbf{I}_d - \mathbf{U}\mathbf{U}^\top, \qquad \mathbf{h}' = \mathbf{P}_{\perp}\mathbf{h} = \mathbf{h} - \mathbf{U}\!\left(\mathbf{U}^\top\mathbf{h}\right) \tag{5-14}$$

**Orthogonal-projection self-check**: Using $\mathbf{U}^\top\mathbf{U}=\mathbf{I}_r$, direct expansion verifies idempotence $\mathbf{P}_\perp^2 = \mathbf{I}_d - 2\mathbf{U}\mathbf{U}^\top + \mathbf{U}(\mathbf{U}^\top\mathbf{U})\mathbf{U}^\top = \mathbf{P}_\perp$ and exact nulling $\mathbf{U}^\top\mathbf{h}' = \mathbf{U}^\top\mathbf{h} - (\mathbf{U}^\top\mathbf{U})\mathbf{U}^\top\mathbf{h} = \mathbf{0}$.

Without fine-tuning, this projection cuts Whisper silence hallucinations by **$88\%\text{–}92\%$** relative, complementing sparse autoencoder (SAE) steering (`arXiv:2606.07473`, dissected in Chapter 7). In `E05-08`, projection zeros out hallucination-subspace energy from $2.4620$ to `0.0` while preserving **$100.0\%$** of orthogonal speech-signal energy.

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
2. **Streaming partial-hypothesis stabilizer (LCP + majority voting)**: Streaming ASR emits intermediate hypotheses every $100\ \mathrm{ms}$ whose trailing words flicker (e.g., `"today the wea → today the sweet-air → today the weather"`). Feeding raw flicker into downstream LLMs or TTS causes duplicate triggers. Production systems maintain a sliding window $\mathcal{Q}_t$ of length $W$ (e.g., $W=4$) and advance a **strictly monotonic committed prefix** $\mathbf{c}_t$ only when a candidate repeats at least $m_{\mathrm{vote}}$ times (e.g., 2) or when the window's **Longest Common Prefix (LCP)** extends $\mathbf{c}_{t-1}$:

$$\mathbf{c}_t = \arg\max_{\mathbf{p} \in \mathcal{C}_t,\, \mathbf{c}_{t-1} \preceq \mathbf{p}} |\mathbf{p}|, \qquad \mathcal{C}_t = \left\{\mathbf{c}_{t-1}\right\} \cup \left\{\mathbf{s} : \mathrm{cnt}_W(\mathbf{s}) \ge m_{\mathrm{vote}}\right\} \cup \left\{\mathrm{LCP}(\mathcal{Q}_t)\right\} \tag{5-15}$$

Here $\preceq$ denotes the prefix relation. In `E05-09`, running this stabilizer over an 11-step jittery Mandarin stream (which natively exhibits $4$ rollbacks and $7$ erased characters) reduces rollbacks and erased characters to exactly `0`—strictly monotonic—while isolating unstable tails inside the UI preview area.

3. **Punctuation restoration, verbatim disfluency fidelity, and CJK stutter cleaning**: Spontaneous speech contains pauses, self-repairs, and rising questions that still need lightweight punctuation restoration for downstream sentence splitting and tool parsing. For clinical dictation, interviews, and pronunciation audits that must retain fillers and stutters verbatim, **CrisperWhisper** (`arXiv:2408.16589`; v2.0 `arXiv:2607.18934` models verbatim vs. clean policy as a latent variable) delivers sharp word-level timestamps—note its **four-layer license split (`L21`)**: **MIT** code versus **Nyra Health Non-Commercial Research** weights. Meanwhile, for CJK chunk-boundary stutters (*wǒ-wǒ-wǒ xiǎng-xiǎng chá-chá diàn-diànnǎo*), a `SAFE_REDUPLICATION_CHARS` whitelist collapses runs $\ge 3$ and illegal doubles while preserving valid reduplications (*bàba*, *māma*, *mànmàn*, *kànkan*, *xiǎngxiang*, *xièxie*), verified in `E05-10`.

> **Cross-Chapter Bridge (ASR Forced Alignment → Chapter 6 §6.4.4 `CAPT / CTC-GOP`)**: The CTC forward–backward lattice and forced-alignment machinery established in §§5.1–5.2 power not only timestamps and hotword spotting, but also **Computer-Assisted Pronunciation Training (CAPT)**. Because pronunciation scoring operates at the closed-loop ASR↔TTS boundary—auditing both human learners and synthesized articulation—the full derivation of segmentation-free **`GOP-SF`** (`arXiv:2507.16838`) and exercise `E06-17` live in [Chapter 6 §6.4.4](06_tts-speech-generation.md#sec-6-4-4) for direct comparison right after this section.

![Figure 28: Quantitative evaluation of the streaming LCP stabilizer, reduplication cleaner, and DF-ASR FORBID-ITN protection](../figures_en/fig28_ch05_post_asr_stabilizer.png)

![Figure 105: 2D RNN-T lattice paths, TDT frame-skip transitions, and streaming LCP post-processing architecture](../figures_en/fig105_concept_rnnt_lattice_stabilizer.png)

Together, **Figure 28** and **Figure 105** close the loop across Sections 5.1 and 5.2: an acoustic encoder emits real-time hypotheses via TDT jumps over the 2D $(t,u)$ lattice, and downstream VAD, hallucination-space projection, 3-rule endpointing, LCP monotonic commit, and `REQUIRE/FORBID-ITN` filtering transform that raw stream into clean, stable, billable text for the LLM.

---

<a name="sec-5-3"></a>

## 5.3 Speech Translation, Simultaneous Interpretation & Isochronic Dubbing: SeamlessM4T, AlignAtt, Hibiki & Seed-LiveInterpret 2.0

Cross-lingual real-time communication translates source speech into target text (**S2TT**) or directly synthesizes target speech (**S2ST**) while the speaker is still mid-sentence (**simultaneous interpretation**). This section develops simultaneous read/write policies, flagship S2ST systems, isochronic dubbing, and cross-lingual timbre fidelity, bridging directly to Chapter 18 §18.1 on tonal collapse and code-switching.

<a name="sec-5-3-1"></a>

### 5.3.1 Cascade Bottlenecks and the Evolution of End-to-End Discrete-Unit & Delayed-Stream Paradigms

Classical speech translation cascades three independent stages (`ASR → Machine Translation (MT) → TTS`). Although modular and able to leverage top text LLMs, cascades suffer from three structural bottlenecks:

1. **Irreversible error propagation**: once front-end ASR drops a negation or corrupts a proper noun, downstream text MT cannot recover the truth from the waveform.
2. **Paralinguistic erasure**: the text-only bottleneck strips speaker timbre, pacing, emphasis, sarcastic intonation, and pause rhythm.
3. **Compounded triple buffering**: ASR endpoint wait, MT sentence reordering, and TTS playback buffering add sequentially, pushing end-to-end lag past $3\text{–}5\ \mathrm{s}$.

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

1. **Over-generation loophole (breaks $\mathrm{AL}_{\mathrm{ref}}$)**: A verbose model outputs $|\mathbf{y}| = 20$ words uniformly every $0.5\ \mathrm{s}$, giving $d(t) = 0.5t$ ($t_{\mathrm{cut}} = 20$). Scored with $\gamma_{\mathrm{ref}}=1.0$, $\mathrm{AL}_{\mathrm{ref}} = \frac{1}{20}\sum_{t=1}^{20}(0.5t - (t-1)) = 1 - 0.5 \times 10.5 = \mathbf{-4.25\ \mathrm{s}}$, absurdly rewarding rambling.
2. **Under-generation loophole (breaks $\mathrm{AL}_{\mathrm{hyp}}$)**: A lazy model truncates at $|\mathbf{y}| = 5$ words with $d(t) = [1,2,3,4,5]\ \mathrm{s}$ ($t_{\mathrm{cut}} = 5$). Scored with hypothesis rate $\gamma_{\mathrm{hyp}} = 5/10 = 0.5\ \mathrm{word/s}$, $\mathrm{AL}_{\mathrm{hyp}} = \frac{1}{5}\sum_{t=1}^{5}(t - 2(t-1)) = \frac{1}{5}(1+0-1-2-3) = \mathbf{-1.00\ \mathrm{s}}$, rewarding omission instead.
3. **LAAL closes both loopholes**: Setting $\gamma^* = \max(|\mathbf{y}|, |\mathbf{y}^*|) / |\mathbf{X}|$ gives $\gamma^* = 20/10 = 2.0$ for over-generation, yielding $\mathrm{LAAL} = \frac{1}{20}\sum_{t=1}^{20}(0.5t - 0.5(t-1)) = \mathbf{+0.50\ \mathrm{s}}$; and $\gamma^* = 10/10 = 1.0$ for under-generation, yielding $\mathrm{LAAL} = \frac{1}{5}\sum_{t=1}^{5}(t - (t-1)) = \mathbf{+1.00\ \mathrm{s}}$. Both exploits vanish simultaneously.

#### Step 3: Zero-Skip Formulation and Degenerate-Limit Check

**Wait-$k$ / STACL** (Ma et al., `arXiv:1810.08398`), extended to multi-$k$ streaming (`arXiv:2005.08595`) and speech-token alignment (`arXiv:2310.14853`), encodes the causal read-write schedule directly into conditional probabilities:

$$g_{\mathrm{wait}\text{-}k}(t) = \min\!\left(t + k - 1,\; |\mathbf{X}|\right), \qquad P(\mathbf{y} \mid \mathbf{X}) = \prod_{t=1}^{|\mathbf{y}|} P\!\left(y_t \;\middle|\; \mathbf{y}_{<t},\, \mathbf{x}_{\le g(t)}\right) \tag{5-16}$$

For any simultaneous policy, let $d(t)$ be the cumulative source audio duration (or chunks) read when emitting target token $t$, and define the cutoff step $t_{\mathrm{cut}}(|\mathbf{X}|) = \min\{t \in \{1,\dots,|\mathbf{y}|\} : d(t) \ge |\mathbf{X}|\}$ (or $|\mathbf{y}|$ if never reached). **Length-Adaptive Average Lagging (LAAL)** (Papi et al., `arXiv:2206.05807`) compares $d(t)$ against the ideal zero-lag diagonal $(t-1)/\gamma^*$ anchored to the larger of hypothesis and reference lengths:

$$\begin{aligned}
\gamma^* &= \frac{\max\!\left(|\mathbf{y}|,\, |\mathbf{y}^*|\right)}{|\mathbf{X}|}, \\
\mathrm{LAAL}(\mathbf{X}, \mathbf{y}, \mathbf{y}^*) &= \frac{1}{t_{\mathrm{cut}}(|\mathbf{X}|)} \sum_{t=1}^{t_{\mathrm{cut}}(|\mathbf{X}|)} \left( d(t) - \frac{t - 1}{\gamma^*} \right).
\end{aligned} \tag{5-17}$$

**Degenerate-limit check**: When hypothesis and reference lengths match ($|\mathbf{y}| = |\mathbf{y}^*|$), $\gamma^* = \gamma_{\mathrm{hyp}} = \gamma_{\mathrm{ref}}$ and all three metrics coincide.

For equal-length Wait-$k$ ($|\mathbf{X}|=|\mathbf{y}|=|\mathbf{y}^*|=10, k=3$), the first $t_{\mathrm{cut}} = 8$ steps satisfy $d(t) = t + 2$, so every term $d(t) - (t-1) \equiv 3$, giving $\mathrm{AL}_{\mathrm{hyp}} = \mathrm{AL}_{\mathrm{ref}} = \mathrm{LAAL} = 3.0$ (`E05-13`) and recovering the exact lag constant $k$.

<a name="sec-5-3-3"></a>

### 5.3.3 [★★ Advanced] Adaptive Policies (AlignAtt / MMA / EMMA) and Standard Evaluation Suites

Because fixed Wait-$k$ cannot balance latency and anticipation across divergent word orders, adaptive policies inspect live source–target alignment before deciding whether to wait or speak. Research has converged along two complementary tracks: training-free attention-guided policies and fine-tuned differentiable monotonic attention.

1. **Training-Free Attention-Guided Policy — AlignAtt (Papi, Turchi, & Negri, `arXiv:2305.11408`)**: Rather than retraining offline speech-translation models from scratch, **AlignAtt** reads the cross-attention weights $\bar{\alpha}_{i,j}$ (averaged over alignment-sensitive heads/layers) of an off-the-shelf AED model (such as Whisper or SeamlessM4T in `SimulSeamless`, `arXiv:2406.14177`) across buffered audio frames $1 \dots J$. It locates the peak attended frame $j^* = \arg\max_{1 \le j \le J} \bar{\alpha}_{i,j}$: if $j^*$ falls inside the last $f$ unfinished audio frames, the policy emits `READ` to await right context; otherwise it emits `WRITE`:

$$\mathrm{Policy}_{\mathrm{AlignAtt}}(i, J;\, f) = \begin{cases}
\mathrm{READ}, & \text{if } J - \arg\max_{1 \le j \le J} \bar{\alpha}_{i,j} < f, \\
\mathrm{WRITE}, & \text{otherwise}.
\end{cases}$$

Compared with fixed Wait-$k$ (blind to word-order gaps), AlignAtt sweeps the entire latency–quality Pareto frontier from a single offline checkpoint by tuning $f$ at zero training cost. Its main boundary is encoder chunking drift under extreme sub-second lag budgets.

2. **Fine-Tuned Differentiable Monotonic Attention — MMA and EMMA**: When simultaneous fine-tuning is feasible, **Monotonic Multihead Attention (MMA)** (Ma et al., `arXiv:1909.12406`) predicts a Bernoulli stop probability $p_{i,j} = \sigma(\mathrm{Energy}(\mathbf{s}_{i-1}, \mathbf{h}_j)) \in [0,1]$ per head: at target step $i$ and source step $j$, the head chooses `WRITE` with probability $p_{i,j}$ or `READ`s step $j+1$ with probability $1-p_{i,j}$.

Expected alignment weights $\alpha_{i,j}$ obey a monotonic Markov recursion: stopping at $(i,j)$ occurs either by arriving from $(i-1,j)$ and stopping immediately, or by advancing past $(i,j-1)$ without stopping. Defining the arrival probability $q_{i,j} \triangleq \alpha_{i,j} / p_{i,j}$ yields an **exact equivalent recursion free of $0/0$ singularities**:

$$\begin{aligned}
q_{i,1} &= \alpha_{i-1, 1}, \qquad q_{i,j} = \left(1 - p_{i, j-1}\right) q_{i, j-1} + \alpha_{i-1, j} \quad (j \ge 2), \\
\alpha_{i,j} &= p_{i,j}\, q_{i,j}, \qquad \sum_{j=1}^{|\mathbf{X}|} \alpha_{i,j} \le 1.
\end{aligned} \tag{5-18}$$

Substituting $q_{i,j-1} = \alpha_{i,j-1}/p_{i,j-1}$ recovers the textbook identity $\alpha_{i,j} = p_{i,j}((1-p_{i,j-1})\alpha_{i,j-1}/p_{i,j-1} + \alpha_{i-1,j})$, while Eq. (5-18) never divides by zero when $p_{i,j-1} = 0$ (`E05-14` explicitly tests zero entries and confirms monotonically advancing expected read positions). **EMMA (Efficient Monotonic Multihead Attention)** (Ma et al., `arXiv:2312.04515`) supplies an unbiased, low-variance alignment estimator that smoothly fine-tunes offline translation models into simultaneous engines, powering Meta SeamlessStreaming.

**Standard Simultaneous Evaluation Harnesses and Multilingual Benchmarks**. Fair cross-paper comparisons require shared streaming harnesses and canonical datasets:

- **SimulEval (`arXiv:2007.16193`, MIT)**: Meta's standard client–agent evaluation harness computing `BLEU` / `ASR-BLEU` alongside `AL`, `LAAL`, and `DAL`, shared across StreamSpeech, SeamlessStreaming, and Hibiki.
- **CoVoST 2 (`arXiv:2007.10310`) & CVSS (`arXiv:2201.03713`)**: `CoVoST 2` builds a massively multilingual S2TT benchmark (21 languages to English and English to 15) over Common Voice; `CVSS` provides ~1,900 hours of direct S2ST targets (21 languages to English), split into single-voice `CVSS-C` and source-voice-transferred `CVSS-T`.
- **FLEURS (`arXiv:2205.12446`) & FLEURS-R (`arXiv:2408.06227`)**: A 102-language parallel speech benchmark; `FLEURS-R` applies high-fidelity restoration to remove recording noise and bandwidth inconsistencies for generative S2ST evaluation.
- **BLASER 2.0 (Dale & Costa-jussà, ACL Anthology `2024.findings-emnlp.943`)**: Early S2ST relied on **ASR-BLEU**, which compounds ASR normalization noise and ignores voice quality. Meta **BLASER 2.0** scores source and target speech directly inside **SONAR** (~200 text languages and dozens of speech languages), supporting both reference-based and **reference-free quality estimation (QE)** without intermediate ASR.

![Figure 29: Wait-k simultaneous translation latency-quality Pareto curve and AL vs. LAAL length loopholes](../figures_en/fig29_ch05_s2st_waitk_lagging.png)

<a name="sec-5-3-4"></a>

### 5.3.4 Flagship Anatomy: SeamlessM4T, StreamSpeech, Hibiki, and Seed-LiveInterpret 2.0

Alongside encoder–decoder transducers, **Chain-of-Thought Speech Translation (`CoT-ST`)** (Du et al., `arXiv:2409.19510`; Hu et al., `arXiv:2409.11538`) shows that instructing speech LLMs to emit source transcriptions or intermediate semantic drafts before target translations sharply cuts omissions on complex clauses. The table below consolidates flagship open and industrial S2TT/S2ST systems (licensing audited in [`SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json)):

| Representative System | Primary Source | Coverage & Tasks | Core Architecture & Key Innovation |
|---|---|---|---|
| **AudioPaLM** | Google, `arXiv:2306.12925` | Multilingual S2TT / S2ST / ASR / TTS | Unifies PaLM-2 and AudioLM in a shared discrete vocabulary; text-LLM initialization unlocks zero-shot S2ST and voice transfer |
| **SeamlessM4T v1 / v2** | Meta FAIR, `2308.11596` / `2312.05187` | ~100 speech input / ~35 speech output languages | **UnitY2**: w2v-BERT 2.0 encoder + text decoder + **non-autoregressive T2U unit decoder** + HiFi-GAN; CC-BY-NC-4.0 weights |
| **SeamlessStreaming & Expressive** | Meta FAIR, `arXiv:2312.05187` | ~100-lang simultaneous / expressive S2ST | Embeds **EMMA** (`2312.04515`) into UnitY2 for dynamic read/write; pairs **Prosody UnitY2 + PRETSSEL** to transfer pace, pauses, and timbre |
| **Canary-1B-v2** | NVIDIA, `arXiv:2509.14128` | 25 European languages ASR + AST | 1B FastConformer + Transformer trained on 1M-hour **Granary** (`2505.13404`); **CC-BY-4.0** commercial-OK |
| **StreamSpeech** | ICT CAS, `arXiv:2406.03049` | Streaming ASR + simultaneous S2TT & S2ST | Multi-task two-stage joint learning of translation content and read/write policies, synchronously emitting source text, target text, and target units |
| **Kyutai Hibiki** | Kyutai, `arXiv:2502.03382` | Real-time voice-preserving S2ST | **Delayed Streams Modeling (DSM)**: a single Transformer steps source audio, target-text CoT, and target audio at $80\ \mathrm{ms}$ Mimi frames on edge hardware |
| **Hibiki-Zero** | Kyutai, `arXiv:2602.11072` | Alignment-free real-time S2ST | **Eliminates brittle word-level forced alignment**: trains on utterance-level offline S2ST, then uses GRPO RL so optimal quality–lag–timbre policies emerge (RL in Ch. 11) |
| **Seed-LiveInterpret 2.0** | ByteDance, `arXiv:2507.17527` | ZH↔EN full-duplex voice-cloned SI | End-to-end full-duplex MLLM with **two-stage process + outcome RL** (chunk-latency process rewards + global translation rewards); cuts lag ~70% from ~10 s cascades to **~3 s** (RealSI FLAL ~2.37 s) at >70–74% human-validated accuracy |

One naming distinction warrants care: **SimPOTrans** (Tan et al., `arXiv:2610.35042`) adapts offline models to simultaneous speech translation through a **two-stage RL policy-optimization framework** (`Sim` = Simultaneous, `PO` = Policy Optimization); it is distinct from the text preference method SimPO.

<a name="sec-5-3-5"></a>

### 5.3.5 Isochronic Dubbing, Cross-Lingual Accent Leakage, and the Tonal-Language Bridge

When speech translation enters film localization, live video dubbing, and multilingual avatars, semantic fidelity and low latency are no longer enough. Production pipelines must solve two hard acoustic constraints: **duration-matched isochronic dubbing** and **cross-lingual voice preservation without accent bleed**.

**1. Isochronic Dubbing and Duration-Ratio Control**. In video dubbing, if translated speech duration $D_{\mathrm{tgt}}$ diverges from the on-screen actor's speaking window $D_{\mathrm{src}}$, viewers immediately spot lip-motion mismatch even when wording is accurate. Literature on **Isochrony-Aware NMT** (`arXiv:2112.08548`), **Isometric MT** (`arXiv:2112.08682`), and joint translation–timing optimization (`arXiv:2302.12979`) constrains both segment duration and internal breath pauses:

$$\rho_{\mathrm{iso}} = \frac{D_{\mathrm{tgt}}}{D_{\mathrm{src}}} \in [1 - \delta_{\mathrm{iso}},\; 1 + \delta_{\mathrm{iso}}], \qquad \delta_{\mathrm{iso}} \approx 0.10$$

Hitting this $\pm 10\%$ window coordinates three stages. First, translation models condition on **verbosity control tokens** or length-constrained beam reranking so syllabically expansive languages (such as German or Spanish) choose tighter phrasing. Second, pause projection aligns target phrasing to internal visual pauses exceeding $300\ \mathrm{ms}$. Third, synthesis invokes explicit duration-controlled TTS (such as IndexTTS 2 in Chapter 6 `§6.1.2` and lip-sync pipelines in Chapter 17), keeping residual tempo warping natural without pitch distortion.

**2. Cross-Lingual Zero-Shot Cloning and Accent Leakage**. Conditioning an English S2ST or TTS model on a Mandarin reference clip creates an inherent tug-of-war. Strong acoustic prompt conditioning leaks source-language syllable timing and lexical-tone pitch contours into English (**accent leakage**). Conversely, suppressing source prosody too aggressively erodes vocal-tract resonance cues, causing **cross-lingual timbre drift** where the output sounds like a different speaker.

Production S2ST and dubbing pipelines resolve this tension through **content–prosody–timbre factorization** (Meta `PRETSSEL` alongside Chapter 6 `§6.4.1` `FACodec` and `Vevo`, `arXiv:2502.07243`). Stripping language-bound prosodic contours in latent space and injecting only language-agnostic speaker timbre into a native target-language prosody decoder—reinforced by cross-lingual speaker contrastive losses—preserves both authentic target accent and recognizable speaker identity.

> **[Track B Mandatory Core Bridge] Tonal $f_0$ Collapse & Code-Switching → [Chapter 18 §18.1](18_multilingual-clinical-bioacoustics.md#sec-18-1)**
>
> Tonal languages—including Mandarin, Cantonese, Vietnamese, Thai, and Yoruba—encode lexical meaning directly inside millisecond-scale $f_0$ pitch contours rather than prosody alone. Aggressive ASR downsampling adapters, ultra-low-bitrate codecs, and cross-lingual S2ST models routinely trigger **tonal collapse**, while **intrasentential code-switching** compounds errors via monolingual priors and imbalanced subword tokenization.
>
> To preserve stable asset anchors across the book, exact tonal distortion derivations, code-switching boundary audits, and zero-GPU listening labs `E18-01`–`E18-04` remain anchored in [Chapter 18 §18.1](18_multilingual-clinical-bioacoustics.md#sec-18-1), now **promoted into Track B mandatory core reading**. Readers on the multilingual production track should jump there directly after finishing this section.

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

1. **Generation 1: End-to-End Neural Diarization (EEND / SA-EEND, `1909.05952`, `1909.06247`)**: Frames diarization as $T \times S$ framewise multi-label binary classification, natively handling overlaps while using Encoder–Decoder Attractors (EDA) for variable speaker counts. Because speaker tracks have no canonical ordering—swapping Speaker A and Speaker B is equally valid—fixed-order cross-entropy causes oscillating gradients. **Permutation-Invariant Training (PIT)** minimizes loss over all $S!$ speaker permutations $\pi \in \mathfrak{S}_S$:

$$\mathcal{L}_{\mathrm{PIT}}(\hat{\mathbf{Y}}, \mathbf{Y}) = \min_{\pi \in \mathfrak{S}_S} \frac{1}{TS} \sum_{t=1}^{T}\sum_{s=1}^{S} \mathrm{BCE}\!\left(\hat{y}_{t, \pi(s)},\; y_{t, s}\right) \tag{5-21}$$

In the 2-speaker overlap example of `E05-16`, when predictions are accurate except for swapped channels, fixed-order BCE explodes to **$1.915142$**, whereas PIT automatically locks onto permutation `[1, 0]` and reduces loss to **$0.083382$**, eliminating label ambiguity. Pure EEND still degrades on meetings exceeding $5\text{–}10$ minutes due to global attention and attractor drift.

2. **Generation 2: Local Powerset EEND + Global VBx Clustering (pyannote & DiariZen)**: **pyannote.audio 3.1 / `community-1`** (Bredin et al., `arXiv:1911.01255`) runs sliding-window **Powerset Segmentation**—encoding silence, single speakers, and pairwise overlaps as mutually exclusive classes—extracts local speaker embeddings, and stitches multi-hour tracks globally via **Variational Bayes HMM clustering (VBx)**. Separate gating from non-commercial restrictions: `pyannote` 3.1 weights are **MIT** and `community-1` weights are **CC-BY-4.0**; Hugging Face token gating reflects user-condition acceptance, and both are **commercial-OK** (`L13`). Open frontier **DiariZen** (Han et al., ICASSP 2025, `arXiv:2409.09408`) pairs structured-pruned WavLM-Large with Conformer powerset segmentation and VBx to set top open scores on far-field overlapped meetings.
3. **Generation 3: Arrival-Time Deterministic Ordering (NVIDIA Sortformer & Streaming Sortformer v2/v2.1)**: To eliminate PIT's $S!$ overhead and cross-window streaming label switches, offline **Sortformer v1** (Park et al., `arXiv:2409.06656`) orders speaker tracks deterministically by **first-utterance arrival time** using **Sort Loss** without permutation search. Online **`Streaming Sortformer v2 / v2.1`** (Medennikov, Park et al., `arXiv:2507.18446`) adds an arrival-order speaker cache (AOSC + FIFO), running past $200\times\ \mathrm{RTFx}$ and injecting speaker kernels directly into streaming Parakeet ASR. **Critical license correction (`L04`)**: only legacy offline Sortformer v1 carried `CC-BY-NC-4.0`; **`Streaming Sortformer v2` is `CC-BY-4.0`** and **`v2.1` uses the `NVIDIA Open Model License`**, making both **commercial-OK**.
4. **Generation 4: LLM-Collaborative Diarization, Hour-Scale Single-Pass ASR & TS-ASR**: **DiarizationLM** (`arXiv:2401.03506`) applies a fine-tuned text LLM for **Transcript-Preserving Speaker Transfer (TPST)**, fixing diarization boundaries via dialogue coherence without altering ASR words. **SpeakerLM** (`arXiv:2508.06372`) and **VibeVoice-ASR** (`arXiv:2601.18184`, MIT) respectively use multimodal LLMs and a $7.5\ \mathrm{Hz}$ continuous tokenizer for unified long-form diarization and transcription. In parallel, **Target-Speaker ASR (TS-ASR)** injects an enrolled voiceprint into a transducer or SpeechLLM to transcribe only the target speaker amid crosstalk.

<a name="sec-5-4-3"></a>

### 5.4.3 Overlapped Speech Serialized Output Training (SOT) and Multi-Talker Evaluation

Roughly $10\%\text{–}20\%$ of meeting and telephone conversation time involves overlapped talkers. Classical PIT separation networks are capped at a fixed head count $S$, and isolated channels cannot exploit conversational continuity—such as Speaker B directly answering Speaker A's question.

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
2. **Cross-time coincidence loophole in `cpWER`, fixed by `tcpWER` (`E05-18`)**: Because `cpWER` concatenates all words of a speaker across an entire meeting without timestamps, missing `"yes"` at $1.0\ \mathrm{s}$ while hallucinating `"yes"` at $24.5\ \mathrm{s}$ accidentally matches both words for a deceptive **`0.0%`** error rate. **Time-constrained `tcpWER`** imposes a temporal collar $\Delta$ (commonly $5.0\ \mathrm{s}$) forbidding matches beyond $\Delta$, immediately exposing the true **`50.0%`** error on the exact same transcript.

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
| **CTC Greedy Decoding** | Minimal compute with sharply peaked posteriors | When non-blank mass splits across paths while per-frame blank barely exceeds $0.5$, greedy decoding misses tokens whose prefix-beam marginal is $>2\times$ higher | Enable prefix beam search (Eq. (5-2)) or switch to RNN-T / TDT |
| **RNN-T / TDT Transducers** | Monotonic ASR needing native timestamps and top throughput | Without a per-frame emission cap, extreme noise traps decoding in vertical infinite loops; lacks cross-sentence world knowledge and open instruction following | Enforce `max_symbols_per_step`; use Hybrid CTC+LLM for complex context |
| **Hotword Prompting & Shallow Fusion** | Small-to-medium lists ($<500$) or acoustic pre-filtering | Stuffing $>500$ hotwords into prompts dilutes attention; excessive shallow-fusion weight overrides acoustic log-likelihood gaps and triggers false positives | Trie rollback, TCPGen, GLCLAP retrieval + GRPO, or CTC acoustic spotting |
| **Un-Gated AED / LLM-ASR** | Deployed with front-end VAD and silence calibration | Continuous silence noise $>1.5\ \mathrm{s}$ drives cross-attention off audio (`AUDIORATIO` $< 0.2$), triggering caption boilerplate or induction-head loops | Front-end neural VAD + disable noisy history + Calm-Whisper or Hallucination Space Projection |
| **Naive Rule ITN & Raw Streaming Captions** | Numeric readouts or offline batch jobs only | Missing `FORBID-ITN` corrupts idioms and approximate counts into digits; missing LCP stabilizer and reduplication whitelist cause flicker or delete valid doubles | Adopt `REQUIRE/FORBID-ITN`, monotonic LCP commit, and reduplication whitelist |
| **Fixed Wait-$k$, Dubbing & Standard AL** | Similar word-order language pairs and matched lengths | Low $k$ on SOV-to-SVO pairs forces blind verb guessing; `AL_ref/AL_hyp` output spurious negative lags under length shifts; unconstrained dubbing causes lip desync or accent bleed | Switch to AlignAtt, EMMA, Hibiki-Zero, or Seed-LiveInterpret 2.0 with isochronic length control and timbre factorization; evaluate via `SimulEval`, `LAAL`, and `BLASER 2.0` |
| **Single-Speaker Clustering & Timeless `cpWER`** | Strictly alternating, zero-overlap short dialogues | When overlapped speech accounts for $r\%$ of total reference speaker-time $D_{\mathrm{ref}}$, single-speaker clustering hits an unbreakable $r\%$ missed-speech DER floor (e.g., $20\%$ wall-clock overlap yields $16.67\%$ in `E05-17`); timeless `cpWER` scores cross-time hallucinations as `0%` error | Use Powerset EEND + VBx (`pyannote` / `DiariZen`), commercial-OK `Streaming Sortformer v2/v2.1`, or SOT, audited with time-constrained `tcpWER` |

<a name="sec-5-5-2"></a>

### 5.5.2 18 Zero-GPU Exercises (E05-01 to E05-18)

All 18 exercises run as deterministic, pure-NumPy, zero-GPU scripts. Core kernels reside in [`ctc_rnnt_beam.py`](../codes/chapters/ch05/core/ctc_rnnt_beam.py) and [`s2st_waitk_diarize.py`](../codes/chapters/ch05/core/s2st_waitk_diarize.py), the unified runner is [`chapter05_experiments.py`](../codes/chapters/ch05/chapter05_experiments.py), and all 6 listening clips are generated by [`generate_ch05_audio.py`](../codes/chapters/ch05/examples/generate_ch05_audio.py). Run the following from the repository root to verify all 18 numerical results and 6 audio assets in under $0.5\ \mathrm{s}$:

```bash
.venv/bin/python -m codes.chapters.ch05.chapter05_experiments
.venv/bin/python -m codes.chapters.ch05.examples.generate_ch05_audio --check
```

The table below organizes all $18$ exercises into two tiers aligned with the chapter sections:

| Tier | Exercise IDs | Core Topics | Sections |
|---|---|---|---|
| **Core & Foundational Exercises** | [E05-01](#e05-01)–[E05-11](#e05-11) | WER/CER normalization, CTC/RNN-T/TDT decoding, rate budgets, endpointing, hotwords, hallucination projection & post-ASR text | §§5.1–5.2 |
| **★ Advanced & Frontier Exercises** | [E05-12](#e05-12)–[E05-18](#e05-18) | Wait-$k$ blind spot, LAAL fix, EMMA & Hibiki, AAM-Softmax/EER, PIT, DER overlap floor & SOT/tcpWER | §§5.3–5.4 |

<a id="e05-01"></a>

#### E05-01: Exact WER/CER Edit Distance and the Text Normalization Trap

**Problem**: Compare English reference `"Hello, uh, it costs twenty dollars today."` against hypothesis `"hello it costs twenty dollars today"`, plus an 8-character Mandarin utterance where two characters are substituted (*sān* to *sì* and *huì* to *huí*). Compute: (1) English $(N_S, N_D, N_I)$ and WER with normalization off versus on; (2) exact punctuation-stripped Mandarin CER.

**Reference Answer**: Applying the edit-distance definition from Metric Box #2:

- **Unnormalized English**: The 7-word reference incurs $2$ substitutions (`"Hello,"` vs. `"hello"`, `"today."` vs. `"today"`) and $1$ deletion (`"uh,"`), giving $(N_S, N_D, N_I) = (2, 1, 0)$ and $\mathrm{WER} = 3/7 = 42.86\%$.
- **Normalized English**: Lowercasing and stripping punctuation plus the filler `"uh"` yields an exact word-for-word match, dropping $\mathrm{WER}$ to $0.0\%$.
- **Mandarin CER**: Two character substitutions across $8$ characters ($N_S = 2, N_D = 0, N_I = 0$) give exact $\mathrm{CER} = 2/8 = 25.0\%$.

Engineering takeaway: Normalization choices alone can swing WER by over $40$ percentage points on the exact same transcript; cross-paper benchmarks require identical normalizers.

<a id="e05-02"></a>

#### E05-02: CTC Greedy Mismatch Counterexample and Chapter 0 DP Cross-Check

**Problem**: Over vocabulary $\{\varnothing, \mathrm{a}\}$: (1) on a 2-frame sequence emitting $[0.55, 0.45]$ per frame, contrast greedy decoding with Eq. (5-2) prefix beam search; (2) on the Chapter 0 3-frame anchor ($[0.5, 0.5]$, $[0.4, 0.6]$, $[0.7, 0.3]$), compute the exact marginal probability of `"a"` and verify wide-beam agreement with forward DP.

**Reference Answer**: Summing over alignments that collapse to each candidate text:

- **2-frame greedy mismatch**: Greedy picks $(\varnothing, \varnothing)$ with probability $0.55^2 = 0.3025$ and collapses to `""`. Prefix beam merges $(\varnothing,\mathrm{a})$, $(\mathrm{a},\varnothing)$, and $(\mathrm{a},\mathrm{a})$ into `"a"` (`[1]`) with marginal probability $0.2475 + 0.2475 + 0.2025 = 0.6975$, over twice the empty string.
- **3-frame anchor check**: Of all $8$ alignments, only $(\varnothing,\varnothing,\varnothing)$ ($0.14$) and $(\mathrm{a},\varnothing,\mathrm{a})$ ($0.06$) fail to collapse to `"a"`, leaving exact marginal probability $1 - 0.20 = 0.80$. Wide-beam matches Chapter 0 forward DP to $5.55 \times 10^{-17}$.

Engineering takeaway: When blank barely exceeds $0.5$ while character mass splits across adjacent frames, greedy decoding systematically drops tokens that prefix beam rescues by marginalization.

<a id="e05-03"></a>

#### E05-03: 2D $(t, u)$ RNN-T Forward Lattice DP and $U > T$ Feasibility

**Problem**: Using Eqs. (5-3) and (5-4) on a vocabulary of size $V = 3$: (1) for $T = 3, U = 2$ (target `[1, 2]`), count monotonic paths and compare forward DP against brute-force enumeration; (2) for the CTC-impossible $T = 2, U = 3$ case (target `[1, 2, 1]`), count valid paths and check DP exactness.

**Reference Answer**: Moving from $(0, 0)$ to $(T - 1, U)$ takes $T - 1$ horizontal blank moves and $U$ vertical emissions, yielding $\binom{T + U - 1}{U}$ monotonic alignments:

- **$T = 3, U = 2$ lattice**: All $\binom{4}{2} = 6$ paths yield total probability $0.01083917$, with DP matching brute-force log-probability to $8.88 \times 10^{-16}$.
- **$U > T$ feasibility**: Because RNN-T permits multiple vertical label emissions on a single acoustic frame, $T = 2, U = 3$ admits $\binom{4}{3} = 4$ valid paths, with $0.0$ DP-versus-enumeration discrepancy.

Engineering takeaway: Removing CTC's one-token-per-frame ceiling lets transducers model high-compression acoustic encoders cleanly even when target tokens outnumber audio frames.

<a id="e05-04"></a>

#### E05-04: TDT Frame-Skipping Speedup and Exact RNN-T Degenerate Limit

**Problem**: (1) Verify via Eqs. (5-6) and (5-7) that constraining $D_{\max} = 1$ with non-blank $d = 0$ and blank $d = 1$ reduces TDT log-likelihood identically to RNN-T. (2) On a $100$-frame ($8.0\ \mathrm{s}$ at $12.5\ \mathrm{Hz}$) utterance with $16$ tokens spanning $4$ frames each, compare joint evaluations across RNN-T, TDT ($D_{\max} = 1$), and TDT ($D_{\max} = 4$).

**Reference Answer**: Checking both the degenerate identity and decode step counts:

- **Exact RNN-T limit**: Forcing $d = 0$ on non-blank tokens and $d = 1$ on blanks recovers the exact RNN-T lattice with $0.0$ log-likelihood error.
- **Skipping speedup**: Standard RNN-T runs $T + U = 116$ joint evaluations. TDT ($D_{\max} = 1$) advances one frame upon emission ($100$ evaluations). Allowing $D_{\max} = 4$ jumps across multi-frame tokens and blanks in $33$ evaluations—a $71.55\%$ reduction and $3.515\times$ speedup.

Engineering takeaway: Jointly predicting token duration eliminates redundant per-frame joint-network passes, explaining the extreme serving throughput of TDT architectures like Parakeet-TDT.

<a id="e05-05"></a>

#### E05-05: Encoder–Projector–LLM Rate Budget and Open ASR Pareto Frontier

**Problem**: (1) Trace a $100.0\ \mathrm{Hz}$ Mel spectrogram through $2\times$ convolutional downsampling and $4\times$ or $8\times$ adapters, computing LLM token counts for a $30\ \mathrm{s}$ clip (Eq. (5-9)). (2) Identify the WER-versus-$\mathrm{RTFx}$ Pareto frontier among the six timed Open ASR Leaderboard models and compute Parakeet-TDT-0.6B-v2's speedup over Whisper-large-v3.

**Reference Answer**: Computing the frame-rate cascade and dominance relations:

- **Token rate budget**: Rates step down as $100.0\ \mathrm{Hz} \to 50.0\ \mathrm{Hz} \to 12.5\ \mathrm{Hz}$ or $6.25\ \mathrm{Hz}$. Thirty seconds of speech occupy $30 \times 12.5 = 375$ LLM tokens at $12.5\ \mathrm{Hz}$ and $30 \times 6.25 = 187.5 \approx 188$ tokens at $6.25\ \mathrm{Hz}$.
- **Pareto frontier**: Exactly two timed systems are non-dominated—**Canary-Qwen-2.5B** ($5.63\%$ WER, $\mathrm{RTFx} = 418.28$) and **Parakeet-TDT-0.6B-v2** ($6.05\%$ WER, $\mathrm{RTFx} = 3{,}386.02$).
- **Throughput gain**: Parakeet runs $3{,}386.02 / 145.51 = 23.27\times$ faster than Whisper-large-v3.

Engineering takeaway: Aggressive adapter compression makes LLM-ASR practical for top accuracy, whereas TDT transducers still own the ultra-high-throughput end of the Pareto curve.

<a id="e05-06"></a>

#### E05-06: Streaming Three-Rule Endpointing and X-ASR Multi-Chunk Trade-Off

**Problem**: With Eq. (5-11) thresholds $D_{\mathrm{ep},1} = 1.8\ \mathrm{s}$, $D_{\mathrm{ep},2} = 0.45\ \mathrm{s}$, and $D_{\mathrm{ep},3} = 12.0\ \mathrm{s}$: (1) classify four states—$1.85\ \mathrm{s}$ initial silence (no speech), $0.30\ \mathrm{s}$ mid-utterance pause, $0.50\ \mathrm{s}$ trailing silence after speech, and $12.10\ \mathrm{s}$ total duration ($0.05\ \mathrm{s}$ silence). (2) Compute X-ASR's LibriSpeech-other WER reduction when widening chunks from $160\ \mathrm{ms}$ to $960\ \mathrm{ms}$.

**Reference Answer**: Evaluating the endpointing hierarchy (max duration cap, initial silence, trailing silence):

- **Endpoint decisions**: Initial silence ($1.85 \ge 1.8\ \mathrm{s}$) triggers **Rule 1**; a $0.30\ \mathrm{s}$ mid-sentence pause stays **open** (no cut); trailing silence ($0.50 \ge 0.45\ \mathrm{s}$) triggers **Rule 2**; hitting $12.10 \ge 12.0\ \mathrm{s}$ triggers **Rule 3** hard cutoff.
- **Chunk latency trade-off**: Expanding X-ASR chunks from $160\ \mathrm{ms}$ ($8.75\%$ WER) to $960\ \mathrm{ms}$ ($6.77\%$ WER) cuts LibriSpeech-other WER by $1.98$ percentage points.

Engineering takeaway: Keeping $D_{\mathrm{ep},2}$ above natural breath pauses prevents premature turn cuts, while the Rule 3 duration cap bounds memory and downstream response latency on monologues.

<a id="e05-07"></a>

#### E05-07: Hotword Trie Shallow-Fusion Rescue, Over-Biasing, and TCPGen Gating

**Problem**: Over vocabulary $\{0:\varnothing, 1:\mathrm{p}, 2:\mathrm{a}, 3:\mathrm{r}, 4:\mathrm{b}\}$ with hotword `"par"` (`[1, 2, 3]`): (1) test $\beta_{\mathrm{hw}} \in \{0.0, 0.5, 2.0\}$ on an ambiguous clip (frame 0: `'b'=0.48`, `'p'=0.38`) and a clear `"bar"` clip (`'b'=0.89`, `'p'=0.04`). (2) Evaluate Eq. (5-12) TCPGen interpolation at $p_{\mathrm{gen}} = 0.4$, $P_{\mathrm{base}}(\mathrm{p}) = 0.15$, and $P_{\mathrm{ptr}}(\mathrm{p}) = 0.95$.

**Reference Answer**: Weighing acoustic log-likelihood gaps against trie biasing bonuses:

- **Shallow-fusion operating window**: At $\beta_{\mathrm{hw}} = 0$, the ambiguous clip outputs `[4, 2, 3]` (`"bar"`). Moderate biasing ($\beta_{\mathrm{hw}} = 0.5$) rescues `[1, 2, 3]` on the ambiguous clip while keeping the clear non-hotword clip intact at `[4, 2, 3]`. Over-biasing ($\beta_{\mathrm{hw}} = 2.0$) overrides the strong $\ln(0.89/0.04) \approx 3.10$ acoustic margin, causing a false-positive flip to `[1, 2, 3]`.
- **TCPGen interpolation**: $P(\mathrm{p}) = 0.6 \times 0.95 + 0.4 \times 0.15 = 0.63$, with vocabulary probabilities summing strictly to $1.0$.

Engineering takeaway: Fixed shallow-fusion bonuses trade recall against false triggers; learned pointer gates like TCPGen boost hotwords dynamically only when acoustic context aligns with the trie.

<a id="e05-08"></a>

#### E05-08: Silence Hallucination Attention Probes and Orthogonal Space Projection

**Problem**: (1) Over $5$ audio keys and $3$ text keys, compare a speech frame (audio weights $[0.04, 0.10, 0.52, 0.14, 0.04]$) against silence collapse (uniform $0.024$ across all $5$ audio keys) using Eq. (5-13). (2) Apply rank-$2$ orthogonal projection (Eq. (5-14)) to 8D decoder states whose hallucination drift occupies dims $0\text{–}1$ and genuine speech occupies dims $2\text{–}7$.

**Reference Answer**: Evaluating both attention diagnostics and the projection operator $\mathbf{P}_\perp = \mathbf{I}_8 - \mathbf{U}\mathbf{U}^\top$:

- **Attention drift probes**: Speech concentrates on audio with `AUDIORATIO` $= 0.84$ and normalized entropy $0.7076$. Silence drops `AUDIORATIO` to $0.12$ while flattening audio attention to maximum normalized entropy $1.0$.
- **Subspace suppression**: Projecting orthogonal to the calibrated non-speech SVD basis cuts hallucination subspace energy from $2.462$ to exact $0.0$, retaining $100.0\%$ of orthogonal genuine speech energy.

Engineering takeaway: Silence hallucinations stem from attention escaping audio into a low-rank drift subspace; training-free orthogonal projection excises that drift without degrading speech representations.

<a id="e05-09"></a>

#### E05-09: Streaming LCP Partial-Hypothesis Stabilizer and Flicker Elimination

**Problem**: Feed an 11-step jittery streaming Mandarin transcript (targeting *jīntiān tiānqì bùcuò, wǒmen chūfā ba* with two transient homophone glitches) into the Eq. (5-15) stabilizer (window $W = 4$, minimum votes $m_{\mathrm{vote}} = 2$). Compare raw versus committed rollbacks, erased characters, and the final monotonic committed prefix.

**Reference Answer**: Measuring consecutive prefix revisions before and after stabilization:

- **Raw stream flicker**: Unfiltered partials trigger $4$ rollbacks and $7$ erased characters, visibly jittering captions and destabilizing downstream dialogue turn triggers.
- **Monotonic committed output**: Committing only prefixes backed by $\ge 2$ votes or full-window LCP reduces committed rollbacks and backspaces to exact $0$, converging monotonically to the clean 8-character prefix (*jīntiān tiānqì bùcuò, wǒ*).

Engineering takeaway: Splitting live ASR output into an immutable monotonic prefix and an editable tail removes caption flicker at negligible latency cost.

<a id="e05-10"></a>

#### E05-10: CJK Chunk-Boundary Stutter Sanitizer and Valid Reduplication Whitelist

**Problem**: A chunked Mandarin streaming decoder emits an utterance combining seam stutters (triple *wǒ*, double *chá*, double *diàn*, triple *kàn*) with six valid reduplicated words (*xiǎngxiang*, *kànkan*, *bàba*, *māma*, *mànmàn*, *xièxie*). Apply the rule that collapses any repeated CJK run $\ge 2$ to length $2$ if whitelisted and $1$ otherwise, and verify both stutter removal and whitelist preservation.

**Reference Answer**: Scanning every contiguous character run against the reduplication whitelist:

- **Stutter removal**: Non-whitelisted characters (*wǒ*, *chá*, *diàn*) collapse strictly to length $1$, while triple *kàn* (whitelisted) trims cleanly to valid double *kànkan*.
- **Whitelist preservation**: All $6$ legal reduplications (*xiǎngxiang*, *kànkan*, *bàba*, *māma*, *mànmàn*, *xièxie*) survive intact while every chunk-seam stutter vanishes.

Engineering takeaway: Blindly deduplicating adjacent characters corrupts kinship terms and idiomatic reduplications; whitelist-aware collapsing is essential in production CJK streaming post-processing.

<a id="e05-11"></a>

#### E05-11: Post-ASR Semantics-Aware ITN (`REQUIRE-ITN` vs. `FORBID-ITN`)

**Problem**: Audit guarded versus naive Chinese ITN across two utterances covering four `REQUIRE-ITN` targets (date `2026-12-07`, clock `3:30`, currency `350`, percentage `12.5%`) and three `FORBID-ITN` spans (approximate *sān-wǔ gè rén* "three to five people", idiom *yīxīn-yīyì* "wholeheartedly", and *wànyī* "just in case"). Compare both metrics and naive over-conversion errors.

**Reference Answer**: Masking protected spans prior to numeral formatting prevents semantic corruption:

- **Guarded ITN**: Achieves $100\%$ (`1.0`) `REQUIRE-ITN` accuracy and $100\%$ (`1.0`) `FORBID-ITN` preservation, formatting objective numerals cleanly while preserving all three idiomatic/approximate spans.
- **Naive numeral replacement**: Disabling span protection drops `FORBID-ITN` preservation to $0.0\%$ and produces $3$ over-normalization errors—turning "three to five people" (*sān-wǔ*) into literal "35 people".

Engineering takeaway: ITN benchmarks must track `REQUIRE-ITN` and `FORBID-ITN` jointly, since raw numeric accuracy hides high-severity idiom corruption.

<a id="e05-12"></a>

#### E05-12: ★ Wait-$k$ Schedule and SOV-to-SVO Verb Blind-Spot Arithmetic

**Problem**: Translate a 6-word SOV source (main verb at position $6$, $320.0\ \mathrm{ms}$ per chunk) into a 6-word SVO target (verb at target step $2$). Using Eq. (5-16) ($g(t) = \min(t + k - 1, |\mathbf{X}|)$), evaluate $k \in \{1, 3, 5\}$ for visible source prefix at $t = 2$, verb visibility, and first-token lag at $k = 5$.

**Reference Answer**: Substituting $t = 2$ and $|\mathbf{X}| = 6$ into the Wait-$k$ policy:

- **Low-$k$ verb blind spot**: At $k = 1$, $g(2) = 2 < 6$; at $k = 3$, $g(2) = 4 < 6$. Neither policy has heard the clause-final verb when forced to emit the English verb, inducing anticipatory hallucination.
- **High-$k$ lag penalty**: Seeing source word $6$ requires $k = 5$ ($g(2) = 6$), pushing first-token lag to $5 \times 320.0 = 1{,}600.0\ \mathrm{ms}$.

Engineering takeaway: Word-order divergence creates a structural latency floor that traps fixed Wait-$k$ between premature guessing and excessive delay, motivating adaptive policies.

<a id="e05-13"></a>

#### E05-13: ★ `AL_hyp` and `AL_ref` Negative-Lagging Loopholes Versus `LAAL`

**Problem**: Let $|\mathbf{X}| = 10.0\ \mathrm{s}$ and $|\mathbf{y}^*| = 10$. Evaluate $\mathrm{AL}_{\mathrm{hyp}}$, $\mathrm{AL}_{\mathrm{ref}}$, and $\mathrm{LAAL}$ (Eq. (5-17)) under: (1) over-generation ($|\mathbf{y}| = 20$, $d(t) = 0.5 t$); (2) under-generation ($|\mathbf{y}| = 5$, $d(t) = t$); (3) equal-length Wait-3 ($|\mathbf{y}| = 10$, $d(t) = \min(t + 2, 10)$).

**Reference Answer**: The three metrics differ only in ideal pacing slope, with $\mathrm{LAAL}$ setting $\gamma^* = \max(|\mathbf{y}|, |\mathbf{y}^*|) / |\mathbf{X}|$:

- **Over-generation ($|\mathbf{y}| = 20$)**: Using $\gamma_{\mathrm{ref}} = 1.0$ yields a spurious $\mathrm{AL}_{\mathrm{ref}} = -4.25\ \mathrm{s}$; $\mathrm{LAAL}$ raises $\gamma^* = 2.0$ and recovers $+0.50\ \mathrm{s}$.
- **Under-generation ($|\mathbf{y}| = 5$)**: Using $\gamma_{\mathrm{hyp}} = 0.5$ yields a spurious $\mathrm{AL}_{\mathrm{hyp}} = -1.00\ \mathrm{s}$; $\mathrm{LAAL}$ holds $\gamma^* = 1.0$ and recovers $+1.00\ \mathrm{s}$.
- **Matched-length Wait-3**: When $|\mathbf{y}| = |\mathbf{y}^*| = 10$, all three slopes coincide and every metric returns exact $3.0\ \mathrm{s}$.

Engineering takeaway: Classical AL allows length manipulation to fabricate negative latency; `LAAL` closes both over- and under-generation loopholes simultaneously.

<a id="e05-14"></a>

#### E05-14: ★ Singularity-Free EMMA Monotonic Attention and Hibiki Delayed Streams

**Problem**: (1) Run Eq. (5-18) EMMA expected monotonic attention on a $3 \times 4$ stop-probability matrix containing exact zeros (rows $[0, 0.8, 0.5, 0.9]$, $[0, 0.2, 0.7, 0.9]$, $[0, 0, 0.3, 0.95]$), reporting row probability sums and expected source positions. (2) Compute the Mimi frame duration at $12.5\ \mathrm{Hz}$ and Hibiki's structural shift for $\Delta_{\mathrm{ac}} = 2$ frames.

**Reference Answer**: Reformulating the recursion via $q_{i,j}$ eliminates $0/0$ division at exact zero entries:

- **EMMA stability and monotonicity**: Row sums equal $[0.99, 0.9588, 0.92103]$ (all $\le 1$), and expected source positions advance strictly monotonically as $[2.2828, 3.1260, 3.7792]$.
- **Hibiki delayed offset**: Each $12.5\ \mathrm{Hz}$ Mimi frame spans $80.0\ \mathrm{ms}$, so a $\Delta_{\mathrm{ac}} = 2$ text-to-audio shift adds $160.0\ \mathrm{ms}$ of algorithmic buffer.

Engineering takeaway: Singularity-free EMMA stabilizes differentiable monotonic alignment, while Hibiki's delayed streams turn simultaneous S2ST into clean constant-lag joint generation.

<a id="e05-15"></a>

#### E05-15: ★ Cosine Verification, AAM-Softmax Angular Margin, and EER/minDCF

**Problem**: Place three speaker prototypes on the unit circle at $0^\circ, 75^\circ, 180^\circ$ with a class-$0$ sample at $35^\circ$ and scale $s = 16.0$. (1) Using Eq. (5-19), compute self-cosine similarity and AAM-Softmax loss at $m = 0$ versus $m = 0.2\ \mathrm{rad}$. (2) On synthetic cosine scores ($200$ target, $400$ impostor, $P_{\mathrm{tgt}} = 0.01$), find exact EER, its threshold, and normalized $\mathrm{minDCF}$ (Eq. (5-20)).

**Reference Answer**: Checking angular margin penalty and operating-point metrics:

- **AAM-Softmax margin**: Self-cosine equals $\cos 35^\circ = 0.819152$. At $m = 0$, loss matches scaled cosine Softmax with $0.0$ error ($0.355948$). Adding $m = 0.2\ \mathrm{rad}$ widens the target angle to $46.46^\circ$ and lifts loss to $1.490109$ (net delta $+1.13416$).
- **Verification metrics**: Threshold sweep finds exact $\mathrm{EER} = 2.5\%$ at threshold $0.5069$, and normalized $\mathrm{minDCF} = 0.29$ under $P_{\mathrm{tgt}} = 0.01$.

Engineering takeaway: EER captures balanced trade-offs, whereas low-prior security deployments require low normalized $\mathrm{minDCF}$ to guard against costly false accepts.

<a id="e05-16"></a>

#### E05-16: ★ Two-Speaker PIT Loss Versus Fixed-Order Channel Collapse

**Problem**: On an 8-frame two-speaker clip (Speaker 0 on frames $0\text{–}4$, Speaker 1 on frames $3\text{–}7$, overlapping on $3\text{–}4$), a network predicts exact frame activity ($0.92$ active, $0.08$ silent) with channels $0$ and $1$ swapped. Using Eq. (5-21), compare fixed-order BCE against minimum-permutation PIT BCE and find the optimal permutation and loss gap.

**Reference Answer**: Evaluating mean binary cross-entropy across both speaker permutations:

- **Fixed-order collapse**: Keeping the original channel order disagrees on $12$ of $16$ time-speaker cells, inflating BCE to $1.915142$ and sending destructive gradients to an accurate separator.
- **PIT optimum**: Selecting permutation `[1, 0]` aligns all $16$ cells perfectly, dropping BCE to exact $-\ln(0.92) = 0.083382$ and removing a $1.83176$ label-ambiguity penalty.

Engineering takeaway: Without PIT, multi-talker networks average across ambiguous output channels and collapse; PIT decouples speech separation from arbitrary speaker indexing.

<a id="e05-17"></a>

#### E05-17: ★ Three-Term DER Decomposition and Single-Speaker Overlap Floor

**Problem**: In a 100-frame ($1.0\ \mathrm{s}$) two-speaker meeting, Speaker 0 speaks for $60$ frames ($0\text{–}59$) and Speaker 1 for $60$ frames ($40\text{–}99$), yielding $20$ overlapped frames. Compute: (1) missed rate, confusion rate, and total DER for optimal single-speaker clustering ($0\text{–}49$ to Spk 0, $50\text{–}99$ to Spk 1); (2) total DER for overlap-capable Powerset EEND even with swapped tracks.

**Reference Answer**: Total reference speech equals $60 + 60 = 120$ speaker-frames:

- **Single-speaker overlap floor**: Even with $0.0\%$ speaker confusion and $0.0\%$ false alarm, assigning at most one speaker on overlapped frames $40\text{–}59$ misses $20$ speaker-frames, imposing an unbreakable $\mathrm{DER} = 20 / 120 = 16.67\%$ floor.
- **Powerset EEND**: Predicting joint overlap states natively reaches $0.0\%$ DER under optimal one-to-one mapping despite permuted channels.

Engineering takeaway: Better speaker embeddings cannot lower the missed-speech floor of single-speaker clustering on overlapped meetings; overlap-native diarization is structurally required.

<a id="e05-18"></a>

#### E05-18: ★ SOT Chronological Serialization and `cpWER` vs. `tcpWER` Audit

**Problem**: (1) Serialize unsorted turns `(2.1 s, B, "sure okay")`, `(0.5 s, A, "hello please start")`, and `(4.0 s, A, "thanks")` via Eq. (5-22). (2) Speaker A speaks `"yes"` at $1.0\ \mathrm{s}$ and `"done"` at $25.0\ \mathrm{s}$ (with B speaking `"start now"` at $10\text{–}11\ \mathrm{s}$), while a hypothesis places `"yes"` at $24.5\ \mathrm{s}$. Compare `cpWER` and $5.0\ \mathrm{s}$-collar `tcpWER` (Eq. (5-23)).

**Reference Answer**: Ordering turns by onset time and running time-gated permutation WER:

- **SOT sequence**: Sorting by $0.5 < 2.1 < 4.0\ \mathrm{s}$ yields `"hello please start <sc> sure okay <sc> thanks <eos>"`.
- **`cpWER` vs. `tcpWER`**: Across $4$ reference words, timeless `cpWER` aligns `"yes"` across a $23.5\ \mathrm{s}$ gap and falsely reports $0.0\%$. Enforcing a $5.0\ \mathrm{s}$ temporal collar blocks that match, charging $1$ deletion plus $1$ insertion ($2$ edits) for a true $\mathrm{tcpWER}$ of $2 / 4 = 50.0\%$.

Engineering takeaway: Timeless `cpWER` hides severe timestamp drift and cross-turn hallucinations as zero error; multi-talker ASR evaluation must enforce time-constrained `tcpWER`.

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
