# Chapter 4: ASR, Post-ASR Text Layer, Simultaneous Translation & Speaker Intelligence

🌐 [简体中文](../chapters/04_asr-translation-speaker.md) ｜ **English**

> **Prerequisites & Dual-Track Reading Guide**: This chapter belongs to **Gate 2b**, building on [Chapters 0–2](02_acoustic-frontends-ssl.md) (signals, attention, and acoustic front-ends; [Chapter 3](03_neural-codecs-tokenizers.md) discrete codecs are optional for §4.1–§4.2). It first masters single-stream listening, then bridges into single-stream speaking ([Chapter 5](05_tts-speech-generation.md)) and multi-stream omni backbones ([Chapter 6](06_multistream-omni-architectures.md)).
>
> - **First-Pass Core Track (Track A Direct to Chapter 5)**: §4.1.1–§4.1.4 (CTC, RNN-T, TDT, AED, and LLM-ASR recognition paradigms) plus §4.2.2, §4.2.4, and §4.2.5 (hotword biasing, Post-ASR ITN—the inverse of Chapter 5 G2P—and code-switching).
> - **Optional Advanced Track `[★★]`**: §4.2.1, §4.2.3, §4.3 (simultaneous translation and isochronic dubbing), §4.4 (speaker verification and diarization), plus the full open-source lineage in [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md) and [`ecosystem.html`](../site_en/ecosystem.html).
> - **Code & Lab Integration**: The frozen zero-GPU kernels live in [`ctc_rnnt_beam.py`](../codes/chapters/ch05/core/ctc_rnnt_beam.py) and [`s2st_waitk_diarize.py`](../codes/chapters/ch05/core/s2st_waitk_diarize.py), driven via [`chapter05_experiments.py`](../codes/chapters/ch05/chapter05_experiments.py) accepting `E04-01..E04-20`, alongside [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) and [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en).

Turning real human speech into production-ready text demands far more than raw acoustic accuracy. Silence-induced caption hallucinations, missed rare terms, flickering streaming transcripts, inverse text normalization bugs on numeric idioms, and speaker swaps during overlapped speech are the real bottlenecks that make or break deployment. Following the live signal chain, this chapter clears four stages in order: `§4.1 Hear the Words` → `§4.2 Stabilize Streaming` → `§4.3 Translate Live` → `§4.4 Track Who Spoke`.

> **Minimal Operational Metrics Box #2 (Quick Reference; full tables and pitfalls in [Chapter 15](15_evaluation-benchmarks-selection.md))**
>
> - **Word / Character Error Rate (§4.1–4.2)**: $\mathrm{WER} = (N_S + N_D + N_I)/N\ (\downarrow)$ and $\mathrm{CER}\ (\downarrow)$ divide substitution, deletion, and insertion counts by reference length $N$ (distinct from Chapter 3's discriminator $\mathcal{D}_\phi$). Cross-model comparisons must lock identical casing, punctuation, and filler normalization scripts.
> - **Translation Quality & Simultaneous Lagging (§4.3)**: $\mathrm{BLEU}\ (\uparrow)$, $\mathrm{ASR\text{-}BLEU}\ (\uparrow)$, and text-free semantic score `BLASER 2.0` measure translation fidelity; $\mathrm{AL}/\mathrm{LAAL}\ (\downarrow)$ measure lag against an ideal constant-pace reference.
> - **Speaker Verification & Diarization (§4.4)**: $\mathrm{EER}\ (\downarrow)$ and $\mathrm{minDCF}\ (\downarrow)$ evaluate verification; $\mathrm{DER} = (D_{\mathrm{miss}} + D_{\mathrm{fa}} + D_{\mathrm{conf}})/D_{\mathrm{ref}}\ (\downarrow)$ splits missed speech, false alarm, and confusion duration; $\mathrm{cpWER}\ (\downarrow)$ and time-constrained $\mathrm{tcpWER}\ (\downarrow)$ audit multi-talker transcripts.

### Chapter Symbols & Content Roadmap

| Chapter Thread | Core Equations | Figures & Simulators | Core Exercises |
|---|---|---|---|
| **§4.1 Recognition Paradigms**: CTC forward-backward, RNN-T/TDT lattice, AED & LLM-ASR ([§4.1](#sec-4-1)) | Eq. (4-1) – Eq. (4-5) | Fig. 144, Fig. 4-SVG-1, Fig. 4-SVG-2, Sim-04, Fig. 25, Fig. 104, Fig. 26 | [`E04-02`](#e04-02), [`E04-04`](#e04-04), [`E04-05`](#e04-05) (full set `01..05`) |
| **§4.2 Streaming & Text Layer**: CIF/endpointing, TCPGen, hallucination projection, LCP & code-switching ([§4.2](#sec-4-2)) | Eq. (4-6) – Eq. (4-10) | Fig. 27, Fig. 28, Fig. 105, Fig. 80b | `E04-06..11`, `E04-19..20` |
| **§4.3 Simultaneous Translation**: Wait-$k$/LAAL, AlignAtt/EMMA & isochronic dubbing ([§4.3](#sec-4-3)) | Eq. (4-11) – Eq. (4-12) | Fig. 29 | `E04-12..14` |
| **§4.4 Speaker Intelligence**: AAM-Softmax, 4-gen diarization, PIT/SOT & DER/tcpWER ([§4.4](#sec-4-4)) | Eq. (4-13) – Eq. (4-15) | Fig. 106 | [`E04-15`](#e04-15), [`E04-17`](#e04-17) (full set `15..18`) |

---

<a name="sec-4-1"></a>

## 4.1 Evolution of ASR Paradigms: CTC, RNN-T Lattice, AED & LLM-ASR

Automatic speech recognition (ASR) maps a length-$T$ acoustic feature sequence $\mathbf{X} = (\mathbf{x}_1, \dots, \mathbf{x}_T)$ into a length-$U$ text token sequence $\mathbf{y} = (y_1, \dots, y_U)$ over a vocabulary $\mathcal{V}$ of characters or BPE subwords. Production systems split along two axes—strict time monotonicity and internal language modeling strength—into four families: frame-synchronous **CTC**, 2D-lattice **RNN-T / TDT**, global-attention **AED**, and LLM-coupled **Encoder–Projector–LLM**.

<a name="sec-4-1-1"></a>

### 4.1.1 CTC Blank Collapse, Exact Forward–Backward Recursion & Prefix Beam Search

Why can't speech recognition work like image classification, predicting one letter per audio frame? Consider a 1-second clip sliced into `50` acoustic frames where the speaker only says `"cat"`. Training data provides the audio plus the text `"cat"`, yet **nobody annotates frame-level boundaries** telling you that `'c'` spans frames 1–14, `'a'` spans frames 15–36, and `'t'` spans frames 37–50. Brute-force enumeration of all valid ways to slice `50` frames across `3` characters already produces over a thousand alignments, and full sentences explode combinatorially.

**Connectionist Temporal Classification (CTC)** solves missing boundaries elegantly. It adds a dedicated blank symbol $\varnothing$ (drawn as `"_"` in the figure), predicts a probability distribution over $\mathcal{V} \cup \{\varnothing\}$ at every frame independently, and defines a deterministic collapse operator $\mathcal{B}$ that reduces any length-$T$ frame path into final text. Rather than guessing one single alignment, CTC **sums the probabilities of every valid frame path that collapses to the target transcript** and computes exact gradients in $O(TU)$ time via dynamic programming (DP).

![Figure 144: CTC blank-collapse rule and 5-frame trellis path trace ("book" vs. "bok")](../figures_en/fig144_concept_ctc_trellis_collapse.png)

**Three Questions to Read Figure 144**: (1) **What is the true role of blank $\varnothing$?** Rather than ordinary silence, it is a mandatory separator distinguishing one sustained vowel from genuine double letters. (2) **Why is the collapse order irreversible?** You must **merge adjacent duplicates first, then delete blanks $\varnothing$**: the green path `["b","o","∅","o","k"]` preserves the middle `∅` to recover `"book"`, whereas deleting `∅` first collapses it into `"bok"`. (3) **Why does the red path fail?** Without an intervening blank, `["b","o","o","k"]` merges both `"o"` symbols into a single `"o"`.

![Figure 4-SVG-1 CTC Extended-Sequence Transitions and Forbidden Double-Letter Skips](../figures_en/svg/svg_ch04_ctc_trellis_rules.svg)

**Three Questions to Read Figure 4-SVG-1**: (1) **Why does the extended track have $S=2U+1$ slots?** Inserting a blank before, between, and after every character yields `∅, y1, ∅, ..., yU, ∅`, giving sustained vowels, silence, and double letters legal parking spots. (2) **Why do some two-step jumps get solid green arrows (`G1`/`G4`) while others get red crosses?** Distinct letters (such as `'b'` to `'o'`) may leap across the intervening blank, whereas identical letters (the two `'o'`s in `"book"`) or transitions into a blank strictly forbid two-step jumps. (3) **Why do start and end boundaries each span two states?** Frame 1 must begin at the leading blank or first letter ($s=1$ or $2$), and frame $T$ must sum paths ending on the final letter ($S-1$) or trailing blank ($S$).

To make CTC dynamic programming transparent from first principles, let us walk through **four progressive steps**—using intuitive linear probabilities in Steps 1–3 before switching to the log-domain equation computers actually run in Step 4.

**Step 1: The $S = 2U + 1$ Extended Track and Start/End Rules**. Given length-$T$ encoder states $\mathbf{H} = (\mathbf{h}_1, \dots, \mathbf{h}_T)$ and a length-$U$ target $\mathbf{y} = (y_1,\dots,y_U)$, interleave blanks before, between, and after every character to build the length-$S = 2U + 1$ extended track using 1-based time $t \in \{1,\dots,T\}$ and state $s \in \{1,\dots,S\}$ (`N1`):

```text
State index s :   1     2     3     4     5    ...   2U    2U+1
Extended y'   : [ ∅ ] [ y1 ] [ ∅ ] [ y2 ] [ ∅ ] ... [ yU ] [ ∅ ]
                  ^     ^                             ^     ^
             lead blank  1st char (start: 1 or 2)  last char  end blank (sum)
```

Here the leading blank ($s=1$) absorbs initial silence or breath, interior blanks separate repeated letters, and the trailing blank ($s=2U+1$) absorbs trailing silence. Frame 1 can only start at $s=1$ (silent so far) or $s=2$ (speaking $y_1$ immediately), never skipping $y_1$ to jump straight to $y_2$. At the final frame $t=T$, a valid utterance ends either on the last character ($S-1$) or on the trailing blank ($S$), so total probability sums both terminal states.

**Step 2: Three-Way Transitions and Two "No-Skip" Rules (Linear Forward DP)**. Let $p_{t,k} = P(k \mid \mathbf{h}_t)$ be frame $t$'s emission probability and $\tilde{\alpha}_t(s)$ be the sum of all valid prefix paths reaching state $s$ at frame $t$ (including frame-$t$ emission). Valid predecessors $\mathcal{N}_{\mathrm{fwd}}(s)$ from frame $t-1$ offer at most three moves:

$$
\tilde{\alpha}_t(s) = p_{t, y'_s}\sum_{r \in \mathcal{N}_{\mathrm{fwd}}(s)} \tilde{\alpha}_{t-1}(r), \qquad
\mathcal{N}_{\mathrm{fwd}}(s) = \begin{cases}
\{s,\, s-1,\, s-2\}, & s \ge 3 \wedge y'_s \ne \varnothing \wedge y'_s \ne y'_{s-2}, \\
\{s,\, s-1\} \cap \{1,\dots,S\}, & \text{otherwise}
\end{cases}
$$

Here each predecessor carries a concrete physical meaning: $s$ means **stay put** (sustaining a character or silence), $s-1$ means **step one slot** (entering or leaving a blank), and $s-2$ means **leap across a blank** directly to the next character. Two "no-skip" rules forbid jumping two slots: (1) if the current slot is blank ($y'_s = \varnothing$), jumping from $s-2$ would leap over and delete a real letter; (2) if adjacent letters match ($y'_s = y'_{s-2}$, like the two `'o'`s in `"book"`), skipping the middle blank would fuse them into `"bok"`.

**Step 3: Backward Variable $\tilde{\beta}_t(s)$ and Soft-Alignment Occupancy $\gamma_t(s)$**. Training asks: across all valid paths spelling the target, what fraction passes through state $s$ at frame $t$? We sweep backward with $\tilde{\beta}_t(s)$, defined as the total probability of finishing frames $t+1\dots T$ from state $s$—**intentionally excluding frame $t$'s emission**:

$$
\tilde{\beta}_t(s) = \sum_{r \in \mathcal{N}_{\mathrm{bwd}}(s)} \tilde{\beta}_{t+1}(r)\, p_{t+1, y'_r}, \qquad
\gamma_t(s) = \frac{\tilde{\alpha}_t(s)\,\tilde{\beta}_t(s)}{P_{\mathrm{CTC}}(\mathbf{y}\mid\mathbf{X})}
$$

Why does $\tilde{\beta}_t(s)$ deliberately omit frame $t$? Picture summing route weights from Beijing through Zhengzhou to Shanghai: forward $\tilde{\alpha}$ already pays the Zhengzhou station ticket, so backward $\tilde{\beta}$ counts only the onward leg after leaving Zhengzhou, ensuring the product $\tilde{\alpha}_t(s)\tilde{\beta}_t(s)$ never charges the Zhengzhou ticket twice. Dividing by total valid probability $P_{\mathrm{CTC}} = \tilde{\alpha}_T(S-1) + \tilde{\alpha}_T(S)$ yields $\gamma_t(s)$, the **soft-alignment target share** voted by all valid paths at frame $t$ (summing to $1$ across $s$).

Here $\mathcal{N}_{\mathrm{bwd}}(s)$ mirrors the forward rule: it includes $s+2$ only when $s \le S-2$, $y'_{s+2} \ne \varnothing$, and $y'_{s+2} \ne y'_s$, and takes $\{s, s+1\} \cap \{1,\dots,S\}$ otherwise (specifically, $\mathcal{N}_{\mathrm{fwd}}(1)=\{1\}$ and $\mathcal{N}_{\mathrm{bwd}}(S)=\{S\}$ at the endpoints).

**Step 4: Why Computers Use Log-Space `logsumexp` and the Gradient Intuition**. Multiplying dozens of frame probabilities smaller than $1$ quickly underflows floating-point precision to `0.000000`. Implementations work in log space with $\ell_{t,k} = \ln P(k \mid \mathbf{h}_t)$, $\alpha_t(s) = \ln \tilde{\alpha}_t(s)$, and $\beta_t(s) = \ln \tilde{\beta}_t(s)$, where multiplication becomes addition and addition becomes $\mathrm{logsumexp}(a,b) = \ln(e^a + e^b)$ (**addition in log space**). Remember two boundary conversions: **probability `1` becomes $\ln 1 = 0$, and probability `0` (unreachable states) becomes $\ln 0 = -\infty$**, explaining why terminal $\beta_T(S-1)=\beta_T(S)=0$ while all other terminal states equal $-\infty$. Combining all four steps produces the full log-domain recursion:

#### Core Equation 1: 1-Based CTC Forward–Backward Recursion and State-Occupancy Gradient

$$
\begin{aligned}
\ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) &= \mathrm{logsumexp}\!\bigl(\alpha_T(S-1),\; \alpha_T(S)\bigr), \\
\alpha_t(s) &= \ell_{t, y'_s} + \mathrm{logsumexp}_{r \in \mathcal{N}_{\mathrm{fwd}}(s)}\!\bigl(\alpha_{t-1}(r)\bigr), \\
\beta_t(s) &= \mathrm{logsumexp}_{r \in \mathcal{N}_{\mathrm{bwd}}(s)}\!\bigl(\beta_{t+1}(r) + \ell_{t+1, y'_r}\bigr), \\
\gamma_t(s) &= \exp\!\bigl(\alpha_t(s) + \beta_t(s) - \ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X})\bigr), \qquad
\frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{t,k}} = P(k \mid \mathbf{h}_t) - \sum_{s:\, y'_s = k} \gamma_t(s)
\end{aligned} \tag{4-1}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\mathbf{y}',\; S$ | Input | Blank-interleaved extended label sequence and its length | Length $S = 2U + 1$, 1-based index $s \in \{1,\dots,S\}$ |
| $z_{t,k}$ | Input | Pre-softmax logit for symbol $k \in \mathcal{V} \cup \{\varnothing\}$ at frame $t$ | Real scalar $\in \mathbb{R}$, $P(k \mid \mathbf{h}_t) = \mathrm{softmax}(\mathbf{z}_t)_k$ |
| $\ell_{t,k}$ | Input | Log-emission probability of symbol $k \in \mathcal{V} \cup \{\varnothing\}$ at frame $t$ | Scalar $\le 0$, $\ell_{t,k} = \ln P(k \mid \mathbf{h}_t)$ |
| $\alpha_t(s)$ | State | Total log-probability of all valid prefix paths reaching state $s$ at frame $t$ (including frame-$t$ emission) | Scalar $\le 0$; init $\alpha_1(1)=\ell_{1,\varnothing},\ \alpha_1(2)=\ell_{1,y_1}$, others $-\infty$ |
| $\beta_t(s)$ | State | Total log-probability from state $s$ at frame $t$ through frames $t+1\dots T$ (excluding frame-$t$ emission) | Scalar $\le 0$; terminal $\beta_T(S-1)=\beta_T(S)=0$, others $-\infty$ (since $\ln 1=0,\ \ln 0=-\infty$) |
| $\mathcal{N}_{\mathrm{fwd}}(s),\ \mathcal{N}_{\mathrm{bwd}}(s)$ | Control | Valid predecessor / successor state sets allowing 2-step jumps across blanks | Intersected with $\{1,\dots,S\}$ ($\mathcal{N}_{\mathrm{fwd}}(1)=\{1\},\ \mathcal{N}_{\mathrm{bwd}}(S)=\{S\}$); includes $s-2$ if $s \ge 3 \wedge y'_s \ne \varnothing \wedge y'_s \ne y'_{s-2}$ (backward mirrors with $s \le S-2$ and $s+2$); out-of-bounds states are unreachable (`0` in linear space, $-\infty$ in log space) |
| $\gamma_t(s),\ \mathcal{L}_{\mathrm{CTC}}$ | Target | Exact soft-alignment occupancy of state $s$ at frame $t$ and NLL loss $-\ln P_{\mathrm{CTC}}$ | $\sum_{s=1}^S \gamma_t(s) = 1$; $\mathcal{L}_{\mathrm{CTC}} \ge 0$ |

The gradient on the last line of Eq. (4-1) has a remarkably simple meaning: $\frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{t,k}} = P(k \mid \mathbf{h}_t) - \sum_{s:\, y'_s = k} \gamma_t(s)$ is simply **"(model's current guess) minus (soft target share voted by all valid paths)"**. If the model guesses too high, the positive gradient pushes that logit down; if it guesses too low, the negative gradient pulls it up. This is the exact same rule as ordinary cross-entropy (`predicted prob − 0/1 label`), only replacing rigid `0/1` targets with soft DP occupancies $\sum \gamma_t(s)$.

> **30-Second Hand Calculation (Two Tables Make Every Number Explicit)**: Take vocabulary $\{\varnothing, \mathrm{a}\}$, target $\mathbf{y}=(\mathrm{a})$ ($\mathbf{y}' = (\varnothing, \mathrm{a}, \varnothing)$, $S=3$), and two frames with identical probabilities $P(\varnothing)=0.55,\ P(\mathrm{a})=0.45$. First enumerate all $2^2 = 4$ paths directly, then check every cell of the linear-space forward/backward DP table:

**Table 4-1a: Exhaustive Enumeration of All 4 Two-Frame Paths**

| Frame Path $(t=1,\, t=2)$ | Collapsed Text $\mathcal{B}(\boldsymbol{\pi})$ | Path Probability | Counts Toward `"a"`? |
|---|---|---|---|
| $(\varnothing,\; \varnothing)$ | `""` (empty) | $0.55 \times 0.55 = 0.3025$ | No (greedy picks this, wrongly) |
| $(\varnothing,\; \mathrm{a})$ | `"a"` | $0.55 \times 0.45 = 0.2475$ | Yes |
| $(\mathrm{a},\; \varnothing)$ | `"a"` | $0.45 \times 0.55 = 0.2475$ | Yes |
| $(\mathrm{a},\; \mathrm{a})$ | `"a"` | $0.45 \times 0.45 = 0.2025$ | Yes |
| **Total for `"a"`** | **`"a"`** | **$0.2475 + 0.2475 + 0.2025 = \mathbf{0.6975}$** | **Matches DP below exactly** |

**Table 4-1b: Cell-by-Cell Linear-Domain Forward, Backward, and Occupancy Table**

| Extended State $s$ | $t=1$ Forward $\tilde{\alpha}_1$ | $t=2$ Forward $\tilde{\alpha}_2$ | $t=2$ Backward $\tilde{\beta}_2$ | $t=1$ Backward $\tilde{\beta}_1$ | $t=1$ Occupancy $\gamma_1(s)$ |
|---|---|---|---|---|---|
| $s=1\ (\varnothing)$ | $0.55$ | $0.55 \times 0.55 = 0.3025$ | $0$ | $0\cdot 0.55 + 1\cdot 0.45 = 0.45$ | $\frac{0.55 \times 0.45}{0.6975} \approx \mathbf{0.3548}$ |
| $s=2\ (\mathrm{a})$ | $0.45$ | $(0.55+0.45)\times 0.45 = \mathbf{0.4500}$ | $1$ | $1\cdot 0.45 + 1\cdot 0.55 = 1.00$ | $\frac{0.45 \times 1.00}{0.6975} \approx \mathbf{0.6452}$ |
| $s=3\ (\varnothing)$ | $0$ (invalid start) | $(0.45+0)\times 0.55 = \mathbf{0.2475}$ | $1$ | $1\cdot 0.55 = 0.55$ | $\frac{0 \times 0.55}{0.6975} = \mathbf{0.0000}$ |

Summing the two terminal states gives $P_{\mathrm{CTC}}(\text{"a"}) = 0.4500 + 0.2475 = \mathbf{0.6975}$, and the three frame-1 occupancies sum to $0.3548 + 0.6452 + 0 = 1.0000$. Plugging into the gradient gives $\partial \mathcal{L}_{\mathrm{CTC}} / \partial z_{1,\mathrm{a}} = 0.45 - 0.6452 = \mathbf{-0.1952}$ (pushing `'a'` up) and $\partial \mathcal{L}_{\mathrm{CTC}} / \partial z_{1,\varnothing} = 0.55 - 0.3548 = \mathbf{+0.1952}$ (pushing blank down).

<details data-pdf-mode="open-compact"><summary>Derivation Proof: 1-Based Backward Skip Condition, Occupancy Normalization & Cross-Entropy Limit</summary>

1. **Why $\beta_t(s)$ excludes frame-$t$ emission**: Forward $\alpha_t(s)$ already multiplies in $\ell_{t,y'_s}$. Defining $\beta_t(s)$ strictly over frames $t+1\dots T$ lets us add $\alpha_t(s) + \beta_t(s)$ directly without double-counting frame $t$. Explicitly, the backward neighborhood mirrors the forward rule:
   $$\mathcal{N}_{\mathrm{bwd}}(s) = \begin{cases}\{s, s+1, s+2\}, & s \le S-2 \wedge y'_{s+2} \ne \varnothing \wedge y'_{s+2} \ne y'_s, \\ \{s, s+1\} \cap \{1,\dots,S\}, & \text{otherwise}.\end{cases}$$
   When $y'_{s+2} = y'_s$ (as with the two `'o'` letters in `"book"`), skipping the intervening blank is forbidden so the two letters never merge into `"bok"`. This symmetric 1-based recursion is self-contained here; Chapter 5 §5.4.3 directly reuses it in 0-based array indexing for segmentation-free pronunciation scoring (`GOP-SF`).
2. **Degenerate limit check**: Any symbol $k \notin \mathbf{y}'$ satisfies $\sum_{s:y'_s=k}\gamma_t(s) = 0$. When $T = U = 1$, only the single path $(y_1)$ exists, and Eq. (4-1) reduces to standard single-frame cross-entropy gradient $P(k\mid \mathbf{h}_1) - \mathbb{I}[k=y_1]$.

</details>

> **Failure Boundary**: CTC assumes conditional independence across frames, lacks an internal language model, and emits at most one non-blank symbol per frame, strictly requiring $U \le T$ (even tighter with repeated letters, e.g., `"aa"` needs at least 3 frames). Fast speech that violates $U \le T$ (i.e., $U > T$) drives valid path count to zero.

At inference time, framewise **greedy decoding** picks only the single brightest path $\arg\max_{\boldsymbol{\pi}} P(\boldsymbol{\pi}\mid\mathbf{X})$ rather than the text with highest marginal probability. As Table 4-1a shows (`E04-02`), greedy picks $(\varnothing,\varnothing)$ at $0.3025$ (empty string `""`), missing three paths collapsing to `"a"` with total marginal probability **`0.6975`**.

**Prefix Beam Search** merges equivalent paths frame by frame, but it must split every candidate prefix $\ell$ into **two tracks**: paths ending in blank $P_{\mathrm{b}}(\ell, t)$ and paths ending in non-blank $P_{\mathrm{nb}}(\ell, t)$ (with total $P(\ell, t) = P_{\mathrm{b}}(\ell, t) + P_{\mathrm{nb}}(\ell, t)$). Why are two tracks mandatory? Suppose our prefix is `"a"` and the next frame emits `'a'` again. If the previous frame ended in blank (like `a ∅`), the new `'a'` appends to form **`"aa"`**; if the previous frame was already `'a'` (like `∅ a`), the new `'a'` merges away and the text **stays `"a"`**. Without remembering whether the last frame was blank, you cannot tell whether to merge or append. Below, $\ell \oplus k$ denotes **string concatenation** (e.g., `"a" ⊕ "b" = "ab"`), and $\mathrel{+}=$ accumulates probability from all paths feeding the same target prefix:

$$
\begin{aligned}
P_{\mathrm{b}}(\ell, t) &= P(\ell, t-1)\, P(\varnothing \mid \mathbf{h}_t), \\
P_{\mathrm{nb}}(\ell, t) &\mathrel{+}= P_{\mathrm{nb}}(\ell, t-1)\, P(\ell_{\mathrm{end}} \mid \mathbf{h}_t), \\
P_{\mathrm{nb}}(\ell \oplus k, t) &\mathrel{+}= \begin{cases}
P_{\mathrm{b}}(\ell, t-1)\, P(k \mid \mathbf{h}_t), & \text{if } k = \ell_{\mathrm{end}}, \\
P(\ell, t-1)\, P(k \mid \mathbf{h}_t), & \text{if } k \ne \ell_{\mathrm{end}}
\end{cases}
\end{aligned} \tag{4-2}
$$

> **Symbol Gloss**: Here $\ell$ is a candidate text prefix, $\ell_{\mathrm{end}}$ is its trailing character, and $\ell \oplus k$ concatenates non-blank symbol $k \in \mathcal{V}$ onto $\ell$. Line 1 absorbs a blank into $P_{\mathrm{b}}$; line 2 merges a repeated trailing character back into $P_{\mathrm{nb}}(\ell, t)$; line 3 extends $\ell$ by $k$ (requiring a prior blank if $k=\ell_{\mathrm{end}}$, or accepting both tracks otherwise). Zero the frame-$t$ buckets before accumulating with $+=$ (or use `logaddexp` in log space).

Tracing the 2-frame counterexample `[0.55, 0.45]` through Eq. (4-2) in tabular form makes the dual-track update transparent:

| Step $t$ | Prefix $\ell$ | Blank-Ending $P_{\mathrm{b}}(\ell, t)$ | Non-Blank-Ending $P_{\mathrm{nb}}(\ell, t)$ | Total $P(\ell, t)$ |
|---|---|---|---|---|
| $t=0$ (init) | `""` | $1.0000$ | $0.0000$ | $1.0000$ |
| $t=1$ | `""` | $1.0\times 0.55 = 0.5500$ | $0.0000$ | $0.5500$ |
| $t=1$ | `"a"` | $0.0000$ | $1.0\times 0.45 = 0.4500$ | $0.4500$ |
| $t=2$ | `""` | $0.55\times 0.55 = 0.3025$ | $0.0000$ | $0.3025$ |
| $t=2$ | `"a"` | $0.45\times 0.55 = 0.2475$ | $0.55\times 0.45 + 0.45\times 0.45 = 0.4500$ | **`0.6975`** |
| $t=2$ | `"aa"` | $0.0000$ | $P_{\mathrm{b}}(\text{"a"},1)\times 0.45 = 0\times 0.45 = 0.0000$ | $0.0000$ |

On the 3-frame anchor in `E04-02`, wide prefix beam search matches exact forward DP to within `5.55 × 10⁻¹⁷`.

<a name="sec-4-1-2"></a>

### 4.1.2 From 1D CTC to the 2D $(t, u)$ RNN-T Lattice

To break both CTC's frame-independence assumption and its $U \le T$ length ceiling, Graves (`arXiv:1211.3711`) introduced the **RNN Transducer (RNN-T)**. Picture 1D CTC as a one-way conveyor belt that always steps right; RNN-T turns alignment into a 2D chessboard indexed horizontally by acoustic frame $t \in \{1,\dots,T\}$ and vertically by emitted text count $u \in \{0,\dots,U\}$. Each move either emits blank $\varnothing$ to advance one acoustic frame ($t \to t+1$) or emits a real token $y_{u+1}$ to step upward ($u \to u+1$). Emitting multiple tokens on the same frame removes the $U \le T$ limit while conditioning every token on all text generated so far.

![Figure 4-SVG-2: CTC Path Collapse vs. 2D RNN-T and TDT Lattice Transitions](../figures_en/svg/svg_ch04_ctc_rnnt_grid.svg)

**Three Questions to Read Figure 4-SVG-2**: (1) **How do stepping rules differ across panels `(a)/(b)/(c)`?** Panel `(a)` 1D CTC consumes exactly one frame per step ($T$ steps total), while panel `(b)` 2D RNN-T walks right on blanks ($t\to t+1$) and upward on tokens ($u\to u+1$) for $T+U$ steps. (2) **Why does RNN-T survive $U > T$ where CTC fails?** Because panel `(b)` allows multiple vertical emissions inside one acoustic frame, yielding $\binom{T+U-1}{U}$ valid paths. (3) **What do panel `(c)`'s diagonal arcs save?** TDT jointly predicts a frame-skip duration $d$, jumping along `(y1, d=2) → (y2, d=1) → (y3, d=1)` in `3` diagonal moves instead of panel `(b)`'s `7` intra-lattice edges (`8` steps including the exit blank), cutting `4` blank steps for a `2–5×` speedup (see Fig. 105 in §4.2.4 for streaming stabilization).

> **Three-Section Convention Alert (Avoid Mixing Forward Variables)**: Across §4.1.1 CTC, §4.1.2 RNN-T, and §4.1.3 TDT, the forward variable $\alpha$ shifts its boundary convention subtly. Keep this compact reference handy:
>
> | Paradigm | Forward Symbol | Includes Current-Cell Emission? | Terminal Likelihood & Why |
> |---|---|---|---|
> | **CTC (§4.1.1)** | $\alpha_t(s)$ | **Yes** (includes frame $t$) | Combine $\alpha_T(S-1)$ and $\alpha_T(S)$ (`logsumexp` in log space / sum $\tilde{\alpha}$ in linear space; end on last letter or trailing blank) |
> | **RNN-T (§4.1.2)** | $\alpha(t, u)$ | **No** (arrived at $(t,u)$ before acting) | $\alpha(T, U)\,\varnothing(T, U)$ (all words emitted; must emit final blank to consume frame $T$) |
> | **TDT (§4.1.3)** | $\alpha_{\mathrm{TDT}}(t, u)$ | **No** (arrived at $(t,u)$ before acting) | $\alpha_{\mathrm{TDT}}(T+1, U)$ (multi-frame skips can leap past $T$ straight onto virtual end $T+1$) |

RNN-T decouples into three cooperating modules. The **Transcription Network** reads audio once in $O(T)$ steps to emit acoustic vectors $\mathbf{h}_t = \mathrm{Enc}(\mathbf{X})_t$. The **Prediction Network** reads only non-blank text history in $O(U)$ steps to emit language states $\mathbf{g}_u = \mathrm{Pred}(\langle\mathrm{bos}\rangle, y_1,\dots,y_u)$. The **Joint Network (Joiner)** then pairs every $(t,u)$ combination like a 2D multiplication table, adding projected acoustic and text vectors to score $\mathcal{V}' = \mathcal{V} \cup \{\varnothing\}$:

$$
\mathbf{z}_{t,u} = \mathbf{W}_{\mathrm{out}}\,\phi\!\left(\mathbf{W}_{\mathrm{enc}}\mathbf{h}_t + \mathbf{W}_{\mathrm{pred}}\mathbf{g}_u + \mathbf{b}\right), \qquad
P(k \mid t, u) = \mathrm{softmax}(\mathbf{z}_{t,u})_k
$$

Here $\mathbf{W}_{\mathrm{enc}}, \mathbf{W}_{\mathrm{pred}}, \mathbf{W}_{\mathrm{out}}, \mathbf{b}$ are Joiner projections and bias, and $\phi$ is $\tanh$ or $\mathrm{ReLU}$. Writing $\varnothing(t,u) = P(\varnothing\mid t,u)$ for stepping right and $y(t,u) = P(y_{u+1}\mid t,u)$ for stepping up, 2D forward DP simply adds incoming paths from the left cell and the cell below. Reaching the top-right cell $(T,U)$ means all $U$ symbols are written while frame $T$ is not yet consumed, so we multiply by the exit blank $\varnothing(T,U)$ to finish:

#### Core Equation 2: RNN-T Joint Network and 2D $(t, u)$ Forward Dynamic Programming (`E04-03`)

$$
\begin{aligned}
\mathbf{z}_{t,u} &= \mathbf{W}_{\mathrm{out}}\,\phi\!\left(\mathbf{W}_{\mathrm{enc}}\mathbf{h}_t + \mathbf{W}_{\mathrm{pred}}\mathbf{g}_u + \mathbf{b}\right), \qquad P(k \mid t, u) = \mathrm{softmax}(\mathbf{z}_{t,u})_k, \\
\alpha(t, u) &= \alpha(t-1, u)\,\varnothing(t-1, u) + \alpha(t, u-1)\,y(t, u-1), \qquad \alpha(1, 0) = 1, \\
P_{\mathrm{RNN\text{-}T}}(\mathbf{y} \mid \mathbf{X}) &= \alpha(T, U)\,\varnothing(T, U), \qquad \mathcal{L}_{\mathrm{RNN\text{-}T}} = -\ln P_{\mathrm{RNN\text{-}T}}(\mathbf{y} \mid \mathbf{X})
\end{aligned} \tag{4-3}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\mathbf{h}_t,\ \mathbf{g}_u$ | Input | Frame-$t$ acoustic vector and $u$-token prediction-network state | $\mathbb{R}^{d}$, $t \in \{1,\dots,T\}$, $u \in \{0,\dots,U\}$ |
| $\mathbf{W}_{\mathrm{enc}}, \mathbf{W}_{\mathrm{pred}}, \mathbf{W}_{\mathrm{out}}, \mathbf{b}$ | Control | Joiner projection matrices and bias; $\phi$ is $\tanh$ or $\mathrm{ReLU}$ | Output logits $\mathbf{z}_{t,u} \in \mathbb{R}^{\lvert\mathcal{V}\rvert+1}$ |
| $\varnothing(t,u),\ y(t,u)$ | State | Probabilities at cell $(t,u)$ of emitting blank $P(\varnothing\mid t,u)$ or next symbol $P(y_{u+1}\mid t,u)$ | Scalars $\in (0, 1)$, summing to $1$ with other tokens |
| $\alpha(t, u)$ | State | Total probability of all valid paths reaching $(t,u)$ before emitting at $(t,u)$ | Boundary $\alpha(0,u)=\alpha(t,-1)=0$ |
| $P_{\mathrm{RNN\text{-}T}},\ \mathcal{L}_{\mathrm{RNN\text{-}T}}$ | Target | Sequence marginal likelihood (times final exit blank $\varnothing(T,U)$) and training NLL | $P \in (0,1]$, $\mathcal{L} \ge 0$ |

> **30-Second Hand Calculation ($2\times 2$ Chessboard Table)**: Take $T=2$ frames and $\mathbf{y}=(\mathrm{a})$ ($U=1$) with $P(\mathrm{a}\mid 1,0)=0.6$, $P(\varnothing\mid 1,0)=0.4$, $P(\varnothing\mid 1,1)=0.7$, $P(\mathrm{a}\mid 2,0)=0.5$, and $P(\varnothing\mid 2,1)=0.8$. Fill each lattice cell from $(1,0)$ (`E04-03` uses 0-based array indices $t \in \{0,\dots,T-1\}$, shifted by $1$ from prose):

| Lattice Cell $(t, u)$ | Physical Meaning | Incoming Transition Calculation | Forward Value $\alpha(t, u)$ |
|---|---|---|---|
| $(1, 0)$ | Frame 1, no text yet (start) | Start cell initialized to $1$ | $\mathbf{1.000}$ |
| $(1, 1)$ | Frame 1, `"a"` emitted | Up from $(1,0)$ via `'a'`: $1.000 \times 0.6$ | $\mathbf{0.600}$ |
| $(2, 0)$ | Frame 2, no text yet | Right from $(1,0)$ via $\varnothing$: $1.000 \times 0.4$ | $\mathbf{0.400}$ |
| $(2, 1)$ | Frame 2, `"a"` emitted (merge) | Left $0.600\times 0.7$ + Below $0.400\times 0.5 = 0.420 + 0.200$ | $\mathbf{0.620}$ |
| **Exit Step** | **Emit final blank $\varnothing(2,1)=0.8$** | **$0.620 \times 0.8$** | **`0.496`** |

Cross-check by enumerating both valid paths directly: path 1 (`a → ∅ → ∅`) has probability $0.6\times 0.7\times 0.8 = 0.336$, and path 2 (`∅ → a → ∅`) has probability $0.4\times 0.5\times 0.8 = 0.160$, summing to $0.336 + 0.160 = \mathbf{0.496}$ to every digit.

<details data-pdf-mode="open-compact"><summary>Derivation Proof: RNN-T Backward Variables, Exact Gradients, Degenerate Limits & Pruned Memory</summary>

1. **Backward recursion and exact gradients**: Define $\beta(t,u)$ as total probability from $(t,u)$ to termination, with $\beta(T,U)=\varnothing(T,U)$ and boundary $\beta(T+1,U)=1$, $\beta(T+1,u<U)=0$, $\beta(t,U+1)=0$:
   $$\beta(t, u) = \beta(t+1, u)\,\varnothing(t, u) + \beta(t, u+1)\,y(t, u)$$
   With occupancy $\gamma(t,u)=\alpha(t,u)\beta(t,u)/P_{\mathrm{RNN\text{-}T}}$, backpropagating through softmax gives $\partial\mathcal{L}_{\mathrm{RNN\text{-}T}}/\partial z_{t,u,k} = P(k\mid t,u)\bigl[\gamma(t,u)-\xi_k(t,u)\bigr]$, where $\xi_k(t,u)=\alpha(t,u)\beta(\text{next})/P_{\mathrm{RNN\text{-}T}}$ is non-zero only on legal outgoing edges $k\in\{\varnothing, y_{u+1}\}$; here $\xi_k$ omits the common factor $P(k\mid t,u)$, so factoring it outside the brackets is strictly equivalent to the standard form $P(k\mid t,u)\gamma(t,u) - \alpha(t,u)P(k\mid t,u)\beta(\text{next})/P_{\mathrm{RNN\text{-}T}}$ (computed with `logaddexp` in training).
2. **Degenerate limit check**: Even when $U > T$, the legal path count stays strictly positive at $\binom{T+U-1}{U}$ (`E04-03` verifies $4$ paths for $T=2, U=3$ with `0.0` DP-vs-brute-force error); for $U=0$, likelihood reduces to $\prod_{t=1}^{T}\varnothing(t,0)$.
3. **Memory footprint**: Materializing the 4D tensor $(B, T, U+1, |\mathcal{V}'|)$ for $T=500, U=100, |\mathcal{V}'|=4096$ consumes roughly `800 MiB` per FP32 sample. Production systems use `k2 / Pruned RNN-T` to evaluate the joiner only inside a narrow alignment band, cutting VRAM by over $10\times$.

</details>

> **Failure Boundary**: Under heavy noise or out-of-distribution silence, naive RNN-T greedy decoding can trap itself emitting endless non-blank tokens on a single frame $t$. Production decoders must cap vertical emissions per frame (e.g., `max_symbols_per_step = 5`) to force time advancement.

<a name="sec-4-1-3"></a>

### 4.1.3 Token-and-Duration Transducer (TDT) Frame-Skipping Acceleration

Inspecting a standard RNN-T staircase reveals glaring waste: at `12.5 Hz` or `25 Hz`, most joiner evaluations emit blank $\varnothing$ just to step frame-by-frame across steady vowels or silence, requiring at least $T + U$ joiner calls per utterance. **Token-and-Duration Transducer (TDT)** (Xu et al., `arXiv:2304.06795`) predicts both a token and how many acoustic frames it spans, leaping diagonally across steady regions—the mathematical engine behind NVIDIA **Parakeet-TDT**'s high throughput.

Three design ideas unlock Eq. (4-4) immediately. First, **two-dice factorization**: instead of forming a giant Cartesian product of vocabulary times durations ($5\times$ larger output head), TDT predicts "which symbol" ($P_{\mathrm{tok}}$) and "how many frames to jump" ($P_{\mathrm{dur}}$) with two independent heads of size $|\mathcal{V}'| + (D_{\max}+1)$ and multiplies them. Second, **blanks forbid $d=0$**: emitting nothing while advancing zero frames creates an infinite stall, so $P_{\mathrm{dur}}^{(\varnothing)}$ normalizes over $d \ge 1$ only. Third, **termination sits at virtual column $T+1$**: a multi-frame skip from $T-2$ with $d=3$ leaps straight past frame $T$ onto the end-of-audio boundary $T+1$. Finally, the backward indices $(t-d, u)$ and $(t-d, u-1)$ simply look left and down-left from $(t,u)$ to collect every cell that can land on $(t,u)$ in one jump.

#### Core Equation 3: Factorized TDT Duration Distribution and Frame-Skipping Forward Recursion (`E04-04`)

$$
\begin{aligned}
P(v, d \mid t, u) &= P_{\mathrm{tok}}(v \mid t, u)\cdot P_{\mathrm{dur}}(d \mid t, u), \qquad d \in \{0, 1, \dots, D_{\max}\}, \\
\alpha_{\mathrm{TDT}}(t, u) &= \sum_{d=1}^{D_{\max}} \alpha_{\mathrm{TDT}}(t-d, u)\, P_{\mathrm{tok}}(\varnothing \mid t-d, u)\, P_{\mathrm{dur}}^{(\varnothing)}(d \mid t-d, u) \\
&\quad + \sum_{d=0}^{D_{\max}} \alpha_{\mathrm{TDT}}(t-d, u-1)\, P_{\mathrm{tok}}(y_u \mid t-d, u-1)\, P_{\mathrm{dur}}(d \mid t-d, u-1)
\end{aligned} \tag{4-4}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $v,\ d$ | Target | Emitted symbol (token or blank $\varnothing$) and number of acoustic frames skipped | $v \in \mathcal{V} \cup \{\varnothing\}$; skip $d \in \{0,\dots,D_{\max}\}$ |
| $D_{\max}$ | Control | Maximum acoustic frames allowed in a single jump | Positive integer, typically $D_{\max} = 4$ |
| $P_{\mathrm{tok}},\ P_{\mathrm{dur}}$ | State | Two conditionally independent joiner heads for token and non-blank duration | Separate softmax distributions |
| $P_{\mathrm{dur}}^{(\varnothing)}(d\mid t,u)$ | Control | Dedicated duration head for blanks (forbids $d=0$ to prevent infinite loops) | Independent softmax over $d \in \{1,\dots,D_{\max}\}$ |
| $\alpha_{\mathrm{TDT}}(t,u)$ | State | Frame-skipping forward variable, $\alpha_{\mathrm{TDT}}(1,0)=1$, summed over valid source frames $1 \le t - d \le T$ (skipping $d=0$ at virtual end $t=T+1$) | $P_{\mathrm{TDT}}(\mathbf{y}\mid\mathbf{X}) = \alpha_{\mathrm{TDT}}(T+1, U)$ |

> **30-Second Hand Calculation**: Take the `E04-04` utterance of $T=100$ frames (`8.0 s` at `12.5 Hz`) and $U=16$ tokens: each word spans `4` frames, separated by `15` two-frame silences, with `2` leading and `4` trailing silence frames. Comparing Joiner call counts across RNN-T and TDT shows why skipping pays off (while producing word timestamps for free):

| Decoder Configuration | Non-Blank Steps | Blank Steps | Total Joiner Calls | Relative Speedup |
|---|---|---|---|---|
| Standard RNN-T ($d_{\mathrm{tok}}=0,\ d_\varnothing=1$) | $16$ (in-place emits) | $100$ (one per frame) | **$116$** | $1.000\times$ |
| TDT ($D_{\max}=1$, tokens advance 1 frame) | $16$ (each advances 1) | $84$ (16 blanks saved) | **$100$** | $1.160\times$ |
| TDT ($D_{\max}=4$, 4-frame word jumps) | $16$ (16 jumps of $d=4$) | $17$ (1 lead + 15 gaps + 1 trail) | **$33$** (**`-71.55%`**) | **`3.515×`** |

<details data-pdf-mode="open-compact"><summary>Derivation Proof: Exact Degenerate Reduction from TDT to Standard RNN-T</summary>

The blank duration distribution must normalize independently over $d \ge 1$ rather than dividing by $1 - P_{\mathrm{dur}}(0)$, which would divide by zero if non-blank tokens concentrate all mass on $d=0$. Setting $D_{\max}=1$ with $P_{\mathrm{dur}}(d=0)=1$ for tokens and $P_{\mathrm{dur}}^{(\varnothing)}(d=1)=1$ for blanks collapses the two sums in Eq. (4-4) to $d=1$ and $d=0$, recovering standard RNN-T Eq. (4-3) identically (`E04-04` verifies exact `0.0` log-likelihood discrepancy).

</details>

> **Failure Boundary**: If the duration head overestimates skip length $d$ during rapid speech and jumps over a short function word's onset, it causes deletion errors. Production TDT systems cap $D_{\max} = 4$ and pair it with fast-emission regularization.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim04_ctc_rnnt_lattice.html?lang=en&embed=1" data-sim-title="Sim-04 Kernel Lab: CTC Path Collapse & 2D RNN-T / TDT Lattice DP">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-04 Kernel Lab — CTC Path Collapse &amp; 2D RNN-T / TDT Lattice DP
      <span class="sim-embed-sub">Load on demand · Switch between SEE / BOOK / 2-frame greedy counterexample and 2D (t, u) lattices to inspect blank separation, log-domain DP, vertical RNN-T emissions, and TDT frame skipping</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a href="../assets/readme/lab/sim04_ctc_rnnt_lattice.html?lang=en" target="_blank" rel="noopener">Open in new tab</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Standalone Full-Screen Version**: [Micro-Simulator Sim-04: CTC Path Collapse & RNN-T / TDT 2D Lattice Lab](../assets/readme/lab/sim04_ctc_rnnt_lattice.html?lang=en) (zero-install offline execution).

<a name="sec-4-1-4"></a>

### 4.1.4 AED, Hybrid CTC/AED Joint Decoding & Encoder–Projector–LLM Architectures

Unlike strictly monotonic CTC and RNN-T, an **Attention Encoder–Decoder (AED)** listens to the entire utterance before writing: for every output symbol, global cross-attention scans the full recording again. **Encoder–Projector–LLM (LLM-ASR)** goes one step further, using a lightweight projector to translate compressed acoustic frames into "pseudo-text embeddings" appended after a prompt so an LLM continues generating text as if reading a document—inheriting strong spelling correction, punctuation, and instruction following.

Acoustic backbones progressed across two milestones: **Conformer** (`arXiv:2005.08100`) sandwiches multi-head self-attention and depthwise separable convolution (splitting channel mixing from local time filtering to save parameters) between two half-step $0.5\times$ feed-forward blocks; **FastConformer** (`arXiv:2305.05084`) applies $8\times$ striding at entry to compress `100 Hz` Mel frames to `12.5 Hz` (`~2.8×` faster) and scales linearly to multi-hour audio via local window attention.

To keep autoregressive attention from drifting on long audio, production pipelines use **Hybrid CTC/AED training and Joint Decoding**. Modern LLM-ASR instead connects the encoder through a frame-stacking MLP, sliding Q-Former (a small set of learned queries distilling each local audio window into a few vectors), or 2-layer Transformer. First consider standalone AED cross-entropy, where $\mathbf{y}_{<u} = (y_1,\dots,y_{u-1})$ denotes the $u-1$ symbols already written:

$$
\mathcal{L}_{\mathrm{AED}} = -\sum_{u=1}^{U} \ln P\!\left(y_u \;\middle|\; \mathbf{y}_{<u},\, \mathbf{H}\right)
$$

Here $\mathbf{H}$ is the encoded acoustic sequence. Adding a monotonic CTC guardrail gives $\mathcal{L}_{\mathrm{hybrid}}$, while projecting audio frames behind a text prompt $\mathbf{p}_{\mathrm{ctx}}$ for an LLM yields $\mathcal{L}_{\mathrm{LLM\text{-}ASR}}$:

#### Core Equation 4: AED Cross-Attention, Hybrid CTC/AED & LLM-ASR Loss (`E04-05`)

$$
\begin{aligned}
\mathcal{L}_{\mathrm{AED}} &= -\sum_{u=1}^{U} \ln P\!\left(y_u \;\middle|\; \mathbf{y}_{<u},\, \mathbf{H}\right), \qquad
\mathcal{L}_{\mathrm{hybrid}} = \lambda\,\mathcal{L}_{\mathrm{CTC}} + (1-\lambda)\,\mathcal{L}_{\mathrm{AED}}, \\
\mathcal{L}_{\mathrm{LLM\text{-}ASR}} &= -\sum_{u=1}^{U} \ln P_{\theta}\!\left(y_u \;\middle|\; \mathbf{p}_{\mathrm{ctx}},\, \mathrm{Proj}_\psi(\mathrm{Enc}_\phi(\mathbf{X})),\, \mathbf{y}_{<u}\right)
\end{aligned} \tag{4-5}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\mathbf{H} = \mathrm{Enc}_\phi(\mathbf{X})$ | Input | Downsampled feature sequence from the acoustic encoder | $(B, T', d_{\mathrm{enc}})$, typical rate $12.5\text{–}50\ \mathrm{Hz}$ |
| $\mathbf{y}_{<u}$ | Input | Previously generated output tokens $y_1$ through $y_{u-1}$ | Autoregressive text prefix |
| $\lambda$ | Control | CTC weight in hybrid training and joint decoding (monotonic guardrail) | Scalar $\in [0, 1]$, typically $\lambda \approx 0.3$ |
| $\mathbf{p}_{\mathrm{ctx}}$ | Input | Task prompt, language cue, or domain hotword embedding prefix | Text token embedding sequence |
| $\mathrm{Proj}_\psi(\cdot)$ | Control | Modality adapter further downsampling and projecting into LLM embedding space | Typical $4\times$ or $8\times$ frame-stack MLP / Q-Former |
| $P_\theta(y_u\mid \cdot)$ | Target | LLM autoregressive token distribution for output position $u$ | Cross-entropy loss $\mathcal{L}_{\mathrm{LLM\text{-}ASR}} \ge 0$ |

> **30-Second Hand Calculation**: Trace a **5-second, 16 kHz** speech clip (`[B, 80,000]` samples) through Figure 104: `10 ms`-hop 80-Mel extraction produces `[B, 500, 80]` (`100 Hz`) → encoder `2×` striding yields `[B, 250, 1280]` (`50 Hz`) → `4×` frame-stacking MLP compresses to **`[B, 63, d]`** (`12.5 Hz`, `80 ms`/step, padding the trailing 2 frames), matching the `15–20` characters spoken in 5 seconds. Applying the same rate ledger to a **30-second** clip (`E04-05`): `50 Hz` (`1,500` frames) shrinks under `4×` adaptation to `12.5 Hz` (**`375` tokens**) and under `8×` adaptation to `6.25 Hz` (**`188` tokens**).

<details data-pdf-mode="open-compact"><summary>Derivation & Anatomy: Whisper Defense Heuristics, Hybrid Joint Decoding & Long-Form Forced Alignment</summary>

1. **Whisper AED engineering anatomy (`arXiv:2212.04356`)**: Fixed 30-second Mel windows (`3,000` frames at `100 Hz` downsampled via two convolutions to `1,500` frames at `50 Hz`) drive multitask control prefixes `<|startoftranscript|><|lang|><|transcribe/translate|><|notimestamps|>`. Lacking monotonic constraints, inference relies on a **compression-ratio guard** (`zlib` ratio `> 2.4` flags repetition loops), a **no-speech threshold** `no_speech_prob`, and **$0.0 \to 0.2 \to \dots \to 1.0$ temperature fallback**.
2. **Hybrid Joint Decoding**: Beam search linearly combines log-scores as $\lambda \ln P_{\mathrm{CTC}}(\mathbf{y}_{1:u}\mid\mathbf{X}) + (1-\lambda)\ln P_{\mathrm{AED}}(\mathbf{y}_{1:u}\mid\mathbf{X})$, using CTC prefix scores to suppress skipped clauses or loops. **SLAM-ASR** (`2402.08846`) proved that freezing both encoder and LLM while training only a frame-stack projector yields strong ASR; **Seed-ASR** (`2407.04675`) paired a ~2B SSL Conformer to cut error by $10\%\text{–}40\%$ over contemporaneous baselines.
3. **Long-form (>30 s) chunking and word timestamps**: **WhisperX** (`2303.00747`) segments audio with neural VAD and aligns words via `wav2vec 2.0` phoneme DTW; **NeMo Forced Aligner (NFA)** runs decoupled Viterbi alignment over sliding `FastConformer-CTC`; **Qwen3-ForcedAligner-0.6B** (`2601.21337`) fills every word's start/end timestamp slots in parallel with a non-autoregressive LLM for 3–5 minute drift-free alignment.

</details>

> **Failure Boundary**: Unconstrained AED and ungated LLM-ASR lack frame-synchronous monotonicity. Across `> 10 s` of silence or steady background noise, cross-attention loses acoustic grounding and hallucinates on `> 50%–80%` of clips (Figure 25b), while clips beyond 30 s suffer boundary clipping and timestamp drift.

![Figure 25: Chinese-Specialized ASR Same-Protocol CER Comparison and VAD Gating Effect on Silence Hallucinations](../figures_en/fig25_ch05_ctc_vs_aed_wer.png)

**Three Questions to Read Figure 25**: (1) **What gap does panel `(a)` reveal?** On reverberant `WenetSpeech-meeting`, general-purpose `Whisper-v3` hits `18.9%` CER, whereas Mandarin-specialized `FireRed-LLM` achieves `4.7%` (a $4\times$ error cut). (2) **Why do rates spike past the `10 s` dashed line in panel `(b)`?** Unprotected AED and Enc–LLM lose acoustic anchors during silence, sending hallucination rates past `50%–80%`. (3) **What do the bottom lines prove?** `FireRedVAD-gated Enc–LLM` and frame-synchronous `CTC / RNN-T` remain locked below `3%` throughout.

![Figure 104: End-to-End Encoder-Adaptor-LLM ASR Pipeline: 5-Second Tensor Downsampling, Three Adapter Families & Hotword/ITN Layer](../figures_en/fig104_concept_llm_asr_pipeline.png)

**Three Questions to Read Figure 104**: (1) **How do stages `① → ③` compress 80,000 samples into 63 steps?** Audio flows through VAD gating, 80-Mel (`100 Hz`), continuous encoding (`50 Hz`; `Qwen3-ASR`'s AuT encoder downsamples `8×` internally to `12.5 Hz`), and one of three adapters (frame-stack MLP, sliding Q-Former, or 2-layer Transformer). (2) **How do `④ → ⑤` complete decoding and post-processing?** Prompt, hotwords, and audio tokens enter the LLM, followed by `REQUIRE/FORBID-ITN` and punctuation. (3) **What do the bottom auxiliary tracks do?** An auxiliary CTC branch stabilizes convergence and emits timestamps, while the bottom-right compares native streaming, fixed windows, and cumulative re-decoding.

<a name="sec-4-1-5"></a>

### 4.1.5 Active 2026-12-25 ASR Pillars & Benchmark Protocol Isolation

Comparing ASR leaderboards requires separating **three incompatible evaluation protocols** (authoritative records in [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json) and [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)): (1) **Dec 2026 9-Set (Open ASR v1.18.0)** adds noisy URGENT24 plus 2 private sets, with throughput timed on single-H200 across the 7 public sets; (2) **Legacy 8-Set** (`arXiv:2510.06961v1` Table 3, single A100, matching Figure 26 and `E04-05`); and (3) **Mid-2026 7-Set (without TED-LIUM)**, where [`Qwen3-ASR-1.7B-hf`](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) reports **`5.59%`**—never mix these three averages.

Timestamp grid resolution is also distinct from transcript WER. [Cohere Transcribe 2 §2.2](https://arxiv.org/html/2612.19230v1) (`arXiv:2612.19230v1`) runs coarse alignment on an `80 ms` auxiliary CTC grid before refining endpoints on an optional `10 ms` boundary head; grid step size bounds quantization only, whereas true boundary error requires human-annotated verification. The table below summarizes active open-weight pillars and legacy A100 anchors as of **`2026-12-25`** (license tags `L04 / L12` defined in [Chapter 1 §1.4.5](01_problem-definition.md#sec-1-4-5)):

| Active Model Pillar (Params) | Architecture | Benchmark Suite & WER (% $\downarrow$) | Throughput $\mathrm{RTFx}$ | License & Positioning |
|---|---|---|---|---|
| **Cohere Transcribe 2** (2B) | FastConformer + light AED | 9-Set: **4.97** (7-public `4.39`) | $8{,}718\times$ (H200) | Apache-2.0; 14-language accuracy anchor (Nano 450M: `5.77%` / $20{,}472\times$) |
| **NVIDIA Nemotron 3.5 Transcribe** (30B-A4B MoE) | Long-context encoder + sparse MoE | 9-Set: **6.13** (7-public `5.51`) | $473\times$ (H200) | OpenMDW-1.1 (`L12`); 1-hour context, 40-lang ASR + 31-lang AST + diarization |
| **Qwen3-ASR-1.7B** | AuT 12.5 Hz + Qwen3 LLM | 9-Set: **6.15** (2026-06 7-Set `5.59`) | $836\times$ (H200) | Apache-2.0; 30 languages + 22 Chinese dialects, paired with `ForcedAligner-0.6B` (`2601.21337`) |
| **Granite 5.0 TurboCTC** (470M) | Pyramid Conformer + NAR CTC | 9-Set EN-v1: 7.41 (paper 7-Set `5.72`) | **$21{,}435\times$** (H200) | Apache-2.0; ultra-fast non-autoregressive throughput leader (`2609.20104`) |
| **Parakeet-TDT-0.6B v3** | FastConformer + TDT | 9-Set: 6.95 (8-Set `6.32`) | $14{,}320\times$ (H200) | CC-BY-4.0 (`L04`); 25 European languages; edge streaming pairs `Parakeet-Realtime-EOU-120M` |
| **FireRedASR2S** (LLM stack) | Encoder + LLM + VAD/LID/Punc | ZH 4-Set avg CER: **2.89** | — | Apache-2.0; Mandarin & 19-dialect full production stack (`2603.10420`) |
| **Canary-Qwen-2.5B** (8-Set anchor) | FastConformer + Qwen3 | 8-Set: **5.63** (A100 frontier) | $418.28\times$ (A100) | CC-BY-4.0; compared with `Granite-3.3-8B` (`5.74%`/`145.42×`) & `Phi-4` (`6.02%`/`151.1×`) |
| **Whisper-large-v3** (1.55B baseline) | 32-enc / 32-dec AED | 8-Set: 7.44 / 9-Set: 8.24 | $145.51\times$ (A100) | MIT; 99-language classic open baseline (`2212.04356`) |

**Active Commercial Cloud APIs & Late-2026 Research Signals** (full multilingual splits and retired endpoints archived in [`ecosystem.html`](../site_en/ecosystem.html)):

- **Active cloud transcription APIs (2026-12-25)**: **OpenAI `gpt-transcribe`** is priced at `$0.0045/min`, alongside low-latency streaming `gpt-live-transcribe` (`$0.017/min`); legacy `whisper-1` and `gpt-4o-transcribe` are scheduled for sunset on `2027-02-26` and omitted from the active table. **Google `gemini-transcribe-1`** and streaming `gemini-transcribe-live-1` launched on `2026-12-10`; **Mistral `Voxtral 3.1`** launched on `2026-12-21` with `Mini 3.1` (`$0.0035/min`), `Small 3.1` (`$0.004/min`), and `<500 ms` built-in EOT `Realtime 3.1` (`$0.008/min`), alongside **Microsoft `MAI-Transcribe-2.5`** and **ElevenLabs `Scribe v3`** (90+ languages, `$0.20–$0.38/audio hour`).
- **Late-December 2026 preprint trends**: **`Search-ASR`** (`arXiv:2612.38649`) uses reinforcement learning so speech models autonomously retrieve external knowledge to cut long-tail entity errors; **`dots.scribe`** (`arXiv:2612.37240`) introduces interleaved decimal timestamps for end-to-end speaker-attributed ASR (SA-ASR).

<details><summary>Further Reading: Transitional Checkpoints, Ultra-Multilingual Bases & Full Catalog Index</summary>

- **Open-data baselines and transitional checkpoints**: CMU **OWSM v3.1 / CTC / v4** (`2401.16658`, `2402.12654`, `2506.00338`) provide fully open training recipes; `Granite-Speech-3.3-8B` (`2505.08699`) and `Parakeet-TDT-0.6B v2` (8-Set `6.05%` / `3,386.02×`) remain A100 reference anchors; `SenseVoice` (`2407.04051`), `Fun-ASR` (`2509.12508`), `Dolphin` (`2503.20212`), and `GLM-ASR-Nano-2512` cover emotion/event tagging, Eastern languages, and low-volume whispers.
- **Massively multilingual and long-meeting edge**: **Meta Omnilingual ASR** (`2511.09690`, Apache-2.0, 7B across `1,600+` languages); **Moonshine v1/v2** (`2410.15608`, `2602.12241`, sliding-window edge streaming); **X-ASR Zipformer** (CPU-only `sherpa-onnx` dynamic chunks `160–1,920 ms`); **VibeVoice-ASR** (`2601.18184`, MIT, 7.5 Hz single-pass hour-scale meetings, see Chapter 17).
- Full 268-repo license tracking, December multilingual breakdowns, and retired API timelines live in [`ecosystem.html`](../site_en/ecosystem.html) and [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md).

</details>

![Figure 26: Open-Source ASR Legacy 8-Set Accuracy Ranking and Accuracy–Throughput Pareto Frontier](../figures_en/fig26_ch05_open_asr_frontier.png)

**Three Questions to Read Figure 26** (strictly aligned with Legacy 8-Set A100 and `E04-05`): (1) **Who leads accuracy in panel `(a)`?** Among the six models, `Canary-Qwen-2.5B` leads at `5.63%`, ahead of `Granite-Speech-3.3-8B` (`5.74%`) and `Phi-4-Multimodal-Instruct` (`6.02%`), beating `Whisper-large-v3` (`7.44%`) by `1.81` percentage points. (2) **Which two models survive on panel `(b)`'s Pareto frontier?** `Canary-Qwen-2.5B` (`418.28×`) dominates Granite, Phi-4, and Whisper on both accuracy and speed, while `Parakeet-TDT-0.6B v2` (`3,386.02×`, `23.27×` Whisper) dominates v3, forming a two-point frontier. (3) **Why does the gray callout isolate newer models?** `Cohere Transcribe 2` (9-Set `4.97%` / `8,718×` H200) and `Granite 5.0 TurboCTC` (`21,435×` H200) use different test suites and H200 hardware, so they must not be mixed onto the A100 8-Set axes.

---

<a name="sec-4-2"></a>

## 4.2 Streaming Transcription, Hotword Biasing, Hallucination Suppression & Post-ASR Text

Offline transcription optimizes average WER, whereas live captions and Voice Agents live or die on first-token latency, accurate endpointing, rare-term recall, and defenses against silence hallucinations and dirty text. This section dissects five sequential production guardrails along the streaming pipeline.

<a name="sec-4-2-1"></a>

### 4.2.1 `[★★ Advanced]` Chunked Causal Streaming, CIF Alignment & Three-Rule Endpointing

Standard Encoder–Projector–LLM pipelines wait until an utterance finishes before running bidirectional attention. Real-time streaming adapts three mechanisms:

- **Chunked causal encoding and delayed emission**: Replace bidirectional self-attention with `160–1,280 ms` causal chunk attention reusing KV caches (`CUSIDE` `2203.16758`, `SpeechLLM-XL` `2410.03752`, and cross-chunk activation reuse `NIM4-ASR` `2604.18105`), paired with `MoChA` (`2601.22779`), `F-DSM` (`2610.04333`), or `X2Streaming-ASR` (`2609.08672`) to trade first-word speed against caption stability.
- **CIF integration-and-fire (pouring variable frames into fixed-size buckets)**: Think of **Continuous Integrate-and-Fire (CIF)** (`1905.11235`, core of Paraformer) as pouring water frame by frame into a bucket of capacity `1.0`. Each frame $\mathbf{h}_t$ predicts its own drop size $\alpha_t \in (0, 1)$; once the level crosses `1.0`, the exact amount needed to top off `1.0` completes token $i$'s weighted feature vector $\mathbf{c}_i$, and the overflow spills into the next token's bucket:

$$
\mathbf{c}_i = \sum_{t} \tilde{\alpha}_{t,i}\,\mathbf{h}_t, \qquad \sum_{t} \tilde{\alpha}_{t,i} = 1, \qquad \mathcal{L}_{\mathrm{qua}} = \left|\sum_{t=1}^{T}\alpha_t - U\right|
$$

Here $\alpha_t = \sigma(\mathbf{w}^\top\mathbf{h}_t) \in (0,1)$ is frame $t$'s raw weight, $\tilde{\alpha}_{t,i}$ is the split normalized weight assigned to token $i$, $\mathbf{c}_i \in \mathbb{R}^d$ is token $i$'s acoustic vector, and quantity loss $\mathcal{L}_{\mathrm{qua}}$ matches total weight to true length $U$. Watch how weights `[0.4, 0.4, 0.5, 0.4, 0.3]` fill two token buckets:

| Frame $t$ | Raw Weight $\alpha_t$ | Running Level | Share for Token 1 $\tilde{\alpha}_{t,1}$ | Share for Token 2 $\tilde{\alpha}_{t,2}$ | Overflow Carried |
|---|---|---|---|---|---|
| $t=1$ | $0.4$ | $0.4$ (filling) | $0.4$ | $0$ | $0$ |
| $t=2$ | $0.4$ | $0.8$ (filling) | $0.4$ | $0$ | $0$ |
| $t=3$ | $0.5$ | $1.3$ (**fires Token 1**) | **$0.2$** (reaches `1.0`) | **$0.3$** (overflow) | $0.3$ |
| $t=4$ | $0.4$ | $0.3 + 0.4 = 0.7$ | $0$ | $0.4$ | $0$ |
| $t=5$ | $0.3$ | $0.7 + 0.3 = 1.0$ (**fires Token 2**) | $0$ | **$0.3$** (reaches `1.0`) | $0$ |

- **Three-rule endpointing (deciding when the speaker finished)**: Separate from CIF aggregation, CPU-only edge transducers use explicit **three-rule endpointing** (whereas **`Parakeet-Realtime-EOU-120M`** internalizes end-of-utterance EOU detection inside the acoustic model). Triggering any one of the three referee rules commits `[final]` immediately:

| Rule | Trigger Scenario | Plain-English Condition | Typical Threshold (`E04-06`) | Failure Prevented |
|---|---|---|---|---|
| **Rule 1** | False wake with silence | No speech yet ($\neg h_{\mathrm{sp}}$) and silence $s_{\mathrm{trail}} \ge D_{\mathrm{ep},1}$ | $D_{\mathrm{ep},1} = 1.80\ \mathrm{s}$ | Stops waiting forever (`1.85 s` exits) |
| **Rule 2** | Natural pause after speech | Speech emitted ($h_{\mathrm{sp}}$) and silence $s_{\mathrm{trail}} \ge D_{\mathrm{ep},2}$ | $D_{\mathrm{ep},2} = 0.45\ \mathrm{s}$ | Keeps `0.30 s` breath open; commits `0.50 s` |
| **Rule 3** | Unbroken long monologue | Total utterance length $d_{\mathrm{utt}} \ge D_{\mathrm{ep},3}$ | $D_{\mathrm{ep},3} = 12.0\ \mathrm{s}$ | Flushes `12.10 s` before buffer overflow |

Combining all three conditions with logical OR ($\vee$), AND ($\wedge$), NOT ($\neg$), and indicator $\mathbb{I}[\cdot]$ gives the compact Boolean trigger:

$$
\mathrm{End}(s_{\mathrm{trail}}, h_{\mathrm{sp}}, d_{\mathrm{utt}}) =
\mathbb{I}\!\left[d_{\mathrm{utt}} \ge D_{\mathrm{ep},3}\right] \;\vee\;
\mathbb{I}\!\left[\neg h_{\mathrm{sp}} \wedge s_{\mathrm{trail}} \ge D_{\mathrm{ep},1}\right] \;\vee\;
\mathbb{I}\!\left[h_{\mathrm{sp}} \wedge s_{\mathrm{trail}} \ge D_{\mathrm{ep},2}\right] \tag{4-6}
$$

> **Symbol Gloss**: Here $s_{\mathrm{trail}}$ is trailing silence duration (`s`), $h_{\mathrm{sp}} \in \{\text{True},\text{False}\}$ flags whether speech has emitted, $d_{\mathrm{utt}}$ is cumulative utterance length (`s`), and $D_{\mathrm{ep},1/2/3}$ are the no-speech timeout, post-speech silence, and hard max-utterance thresholds (all in `s`).

![Figure 27: Streaming Chunk Latency–Accuracy Trade-off and RNN-T vs. TDT Frame-Skipping Step Counts](../figures_en/fig27_ch05_rnnt_streaming_latency.png)

**Three Questions to Read Figure 27**: (1) **Which acoustic condition depends most on lookahead chunk size in panel `(a)`?** Relaxing `X-ASR-zh-en` (160M Zipformer) from `160 ms` to offline lowers clean `LibriSpeech clean` modestly (`3.49% → 2.56%`), whereas far-field `WenetSpeech meeting` plunges from `10.47%` to `7.06%`. (2) **How many joiner steps does frame skipping save in panel `(b)`?** On 30 s audio at `25 Hz` and `3.5 tok/s`, standard RNN-T exceeds `850` joiner calls, while TDT ($d_{\max}=4$) slashes calls by `~59%`. (3) **What reporting red line governs real-time numbers?** Always report chunk lookahead, trailing-silence threshold, hardware SKU, and concurrency together.

<a name="sec-4-2-2"></a>

### 4.2.2 Contextual Hotword Biasing: Prompt Dilution, Trie Shallow Fusion & TCPGen

General ASR stumbles on contact names, new drugs, and product codenames. Stuffing hotwords into an LLM prompt requires zero architecture edits, yet exceeding `100–500` entries dilutes attention, slows first-token latency, and triggers false-positive substitutions. **Tree-Constrained Pointer Generator (TCPGen)** (Sun et al., `arXiv:2109.00627`) compiles hotwords into a **subword prefix tree (Trie)** $\mathcal{T}$: hotwords like `"par"` and `"park"` share the branch `p → a → r`, so once `p` is spoken, only the valid successor `a` lights up in the Trie and receives probability mass from $P_{\mathrm{ptr}}$. A learned gate $p_{\mathrm{gen}}$ then acts like a mixing faucet blending this Trie pointer distribution with the base ASR distribution (building on `CLAS` `1808.02480`).

#### Core Equation 5: TCPGen Trie-Pointer Mixture Distribution (`E04-07`)

$$
P(y_u \mid \mathbf{y}_{<u}, \mathbf{X}, \mathcal{T}) = \left(1 - p_{\mathrm{gen}}\right) P_{\mathrm{ptr}}(y_u \mid \mathbf{y}_{<u}, \mathcal{T}) + p_{\mathrm{gen}}\, P_{\mathrm{base}}(y_u \mid \mathbf{y}_{<u}, \mathbf{X}) \tag{4-7}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\mathcal{T}$ | Input | Subword prefix tree (Trie) compiled from the domain hotword list | Tree lighting up only valid next subwords for current prefix |
| $p_{\mathrm{gen}}$ | Control | Base-model mixing gate (complement of in-Trie pointer mass) | Scalar $\in [0, 1]$; larger trusts base ASR more |
| $P_{\mathrm{ptr}}(\cdot\mid \mathbf{y}_{<u},\mathcal{T})$ | State | Normalized Trie pointer distribution (reverts to base when no Trie match) | Distribution non-zero only on lit Trie branches |
| $P_{\mathrm{base}}(\cdot\mid \mathbf{y}_{<u},\mathbf{X})$ | Input | Base ASR vocabulary probability distribution | Distribution over full vocabulary $\mathcal{V}$ |
| $P(y_u\mid \cdot)$ | Target | Biased final decoding probability distribution, strictly normalized | Distribution with $\sum_{v} P(v) = 1$ |

> **30-Second Hand Calculation (TCPGen vs. Parameter-Free Trie Shallow Fusion)**:
>
> 1. **TCPGen mixture**: On `E04-07`'s 5-symbol vocabulary `{0:∅, 1:p, 2:a, 3:r, 4:b}` with gate $p_{\mathrm{gen}} = 0.4$, base probabilities `[0.05, 0.15, 0.10, 0.10, 0.60]`, and pointer probabilities `[0, 0.95, 0.05, 0, 0]`, Eq. (4-7) yields $P(\text{p}) = (1 - 0.4)\times 0.95 + 0.4\times 0.15 = 0.57 + 0.06 = \mathbf{0.63}$, overtaking base error `'b'` at $0.4\times 0.60 = 0.24$, while `[0.02, 0.63, 0.07, 0.04, 0.24]` sums strictly to **`1.0`**.
> 2. **Trie shallow fusion with failure rollback**: Without retraining, CTC/RNN-T adds a log-score bonus $\beta_{\mathrm{hw}}$ per matched Trie symbol ($s(y_u) = \ln P_{\mathrm{base}}(y_u) + \beta_{\mathrm{hw}}$) and refunds credits whenever a path exits the Trie. Matching the 3-letter hotword `"par"` adds $3\beta_{\mathrm{hw}}$ against the acoustic log-ratio $\ln(P_{\text{b}}/P_{\text{p}})$: setting $\beta_{\mathrm{hw}}=0.5$ (total boost `1.5`) exceeds the ambiguous-onset gap $\ln(0.48/0.38) \approx 0.2336$ to rescue `"par"`, yet stays below clean `"bar"`'s gap $\ln(0.89/0.04) \approx 3.1023$ for zero false positives. Raising $\beta_{\mathrm{hw}}=2.0$ (total `6.0 > 3.1023`) corrupts clean `"bar"` into `"par"`.

<details data-pdf-mode="open-compact"><summary>Further Reading: Large-List Retrieval Biasing, RL Calibration & Streaming CTC Spotting</summary>

1. **Graph-encoded Tries and thousand-word retrieval**: `TCPGen-GNN` (`2207.00857`) injects graph embeddings into Trie nodes for deeper lookahead. When hotword lists scale to thousands of entries, Kong et al. (`2512.21828`) first retrieve audio-relevant top-$K$ candidates via cross-modal `GLCLAP`, then optimize hotword recall and general WER jointly with GRPO (Chapter 13).
2. **Streaming CTC word spotting**: `arXiv:2605.18222` carries unfinished keyword paths across streaming chunks and commits only stabilized spans, attaching cleanly to CTC or RNN-T decoders.

</details>

> **Failure Boundary**: Stuffing `> 500` hotwords into prompts dilutes attention; shallow-fusion bonuses whose cumulative score exceeds the acoustic log-likelihood margin of ordinary words overwrite clean non-hotwords into false positives.

<a name="sec-4-2-3"></a>

### 4.2.3 `[★★ Advanced]` Silence Hallucination Mechanism, Attention Probes & Hallucination-Space Projection

**Careless Whisper** (`arXiv:2402.08021`, ACM FAccT 2024) audited Whisper on recordings with extended pauses and found fabricated phrases in roughly `1%` of transcripts, about `38%` of which contained explicitly harmful content. **Calm-Whisper** (`arXiv:2505.12969`) localized 3 anomalous decoder self-attention heads (heads 1, 6, and 11 out of 20 in Whisper-large-v3): muting all three cut UrbanSound8K silence hallucinations from `99.97%` to `24.10%` (lifting LibriSpeech `test-clean` WER from `2.12%` to `3.57%`, whereas balanced fine-tuning of those 3 heads preserves normal accuracy).

Beyond front-end neural VAD (Silero / FSMN-VAD / FireRedVAD) and disabling history carryover across noisy chunks, inference can deploy two distinct mathematical shields: first an **attention alarm (probe)** detecting when the decoder stops listening to audio, and second a **hidden-state scalpel (orthogonal projection)** removing confabulation directions.

- **Shield 1 — Attention Probe (Waldendorf et al., Findings ACL 2026)**: During normal transcription, the decoder places over `80%` of its attention tightly on the 1–2 active audio frames (high audio ratio, low entropy). During silence hallucination, it stops attending to audio (`AUDIORATIO` plunges to `0.12`) and spreads its leftover attention uniformly across all frames, saturating normalized entropy at `1.0`:

$$
\mathrm{AUDIORATIO} = \sum_{j \in \mathcal{A}} w_j, \qquad
\mathrm{AUDIOENTROPY}_{\mathrm{norm}} = -\frac{1}{\ln |\mathcal{A}|}\sum_{j \in \mathcal{A}} \frac{w_j}{\mathrm{AUDIORATIO}} \ln \frac{w_j}{\mathrm{AUDIORATIO}}
$$

Here $\mathcal{A}$ is the set of decoder-visible audio key indices and $w_j$ is the attention weight on frame $j$.

- **Shield 2 — Orthogonal Complement "Shadow Subtraction" (`arXiv:2609.04561`)**: Offline, collect hidden states on pure-silence calibration clips and extract their dominant hallucination axes as an orthonormal basis $\mathbf{U}$. At inference time, compute any hidden state $\mathbf{h}$'s shadow along those hallucination axes, $\mathbf{U}(\mathbf{U}^\top\mathbf{h})$, and subtract that shadow from $\mathbf{h}$. The remaining vector $\mathbf{h}'$ sits at $90^\circ$ to the hallucination subspace ($\mathbf{U}^\top\mathbf{h}'=\mathbf{0}$), zeroing drift while leaving orthogonal speech intact. Together, both shields form Eq. (4-8):

$$
\begin{aligned}
\mathrm{AUDIORATIO} &= \sum_{j \in \mathcal{A}} w_j, \qquad
\mathrm{AUDIOENTROPY}_{\mathrm{norm}} = -\frac{1}{\ln |\mathcal{A}|}\sum_{j \in \mathcal{A}} \frac{w_j}{\mathrm{AUDIORATIO}} \ln \frac{w_j}{\mathrm{AUDIORATIO}}, \\
\mathbf{P}_{\perp} &= \mathbf{I}_d - \mathbf{U}\mathbf{U}^\top, \qquad \mathbf{h}' = \mathbf{P}_{\perp}\mathbf{h} = \mathbf{h} - \mathbf{U}\!\left(\mathbf{U}^\top\mathbf{h}\right)
\end{aligned} \tag{4-8}
$$

> **Symbol Gloss**: Here $\mathcal{A}$ indexes decoder-visible audio keys with weights $w_j$; $\mathbf{U} \in \mathbb{R}^{d \times r}$ ($\mathbf{U}^\top\mathbf{U}=\mathbf{I}_r$) holds the $r$ orthonormal hallucination axes extracted via SVD on non-speech calibration differences; $\mathbf{P}_\perp$ is the shadow-subtracting projector (repeating it changes nothing, $\mathbf{P}_\perp^2=\mathbf{P}_\perp$, and $\mathbf{U}^\top\mathbf{h}'=\mathbf{0}$); and $\mathbf{h},\mathbf{h}' \in \mathbb{R}^d$ are pre- and post-intervention decoder states.

In `E04-08`, normal speech frames maintain $\mathrm{AUDIORATIO}=0.84$ and normalized entropy `0.7076`, whereas collapsed silence drops $\mathrm{AUDIORATIO}$ to `0.12` and saturates entropy at `1.0000`. Across non-speech benchmarks, full and gated projection cut average hallucination rates by `92.21%` and `88.05%` relative. Gated projection still costs `0.33–4.39` percentage points of WER on LibriSpeech, while sparse-autoencoder steering (`2606.07473`) offers a related route covered in Chapter 7. On `E04-08`'s orthogonal construction, rank-2 projection zeros hallucination energy from `2.4620` to `0.0` while retaining `100.0%` of orthogonal speech energy.

**Listening Comparison (Real Recorded Masters + LibriVox Baselines; lower volume before playback)**: The first 3 clips are exported by [`generate_ch05_audio.py`](../codes/chapters/ch05/examples/generate_ch05_audio.py) from real English male speech (`en_male_clean.wav`) and real cafe babble (`env_cafe_babble_real.wav`) at shared gain `1.0047` (`5.00 dB` whole-clip / `6.00 dB` active-window SNR); the final 2 clips are real LibriVox `sestinas_1808_librivox` speech (Public Domain Mark 1.0, see [`MANIFEST.json`](../assets/audio/real_voice/MANIFEST.json)):

| Audio Clip (16 kHz Mono) | Level / Source License | Listening Focus & Acoustic Challenge |
|---|---|---|
| [ch05_clean_speech_sim.wav](../codes/chapters/ch05/audio/ch05_clean_speech_sim.wav) | $-17.10$ / $-2.46\ \mathrm{dBFS}$ (real male speech, gain `1.0047`) | `0.10–2.46 s` across 5 clean active speech windows ($f_0\approx 122\ \mathrm{Hz}$) with crisp consonant onsets and clean gaps |
| [ch05_noisy_snr5_sim.wav](../codes/chapters/ch05/audio/ch05_noisy_snr5_sim.wav) | $-15.89$ / $-1.41\ \mathrm{dBFS}$ (real speech + cafe babble, $+5.00\ \mathrm{dB}$ SNR) | Notice real multi-talker cafe babble filling gaps and masking weak consonant onsets and upper formants |
| [ch05_silence_halluc_trigger.wav](../codes/chapters/ch05/audio/ch05_silence_halluc_trigger.wav) | $-20.84$ / $-2.47\ \mathrm{dBFS}$ (real short speech + silence trigger) | Real speech only during `0.08–0.56 s`, followed by `2.00 s` of `-46.69 dBFS` low-pass cafe room floor simulating AED anchor loss |
| [rv_001_80.wav](../assets/audio/real_voice/rv_001_80.wav) | `sestinas_001` offset `80 s` (PD Mark 1.0) | Natural coarticulation, consonant lenition, and breath pauses testing LM-free CTC greedy limits |
| [rv_002_20.wav](../assets/audio/real_voice/rv_002_20.wav) | `sestinas_002` offset `20 s` (PD Mark 1.0) | Reduced unstressed function words and tempo shifts needing contextual LM disambiguation |

![Figure 28: Streaming Partial-Result Stabilizer Flicker–Lag Trade-off and Noisy ASR Confidence Calibration](../figures_en/fig28_ch05_post_asr_stabilizer.png)

**Three Questions to Read Figure 28**: (1) **Why does the stabilizer add almost no latency in panel `(a)`?** Without stabilization (`W=1`), flicker reaches `24.3%`; `W=4, k=2` (`sherpa-asr-mic` settings) slashes flicker to `3.0%` at just `50 ms` mean lag. (2) **What hazard does the red shading in panel `(b)` expose?** Uncalibrated noisy ASR is sharply overconfident (`ECE = 0.110`), hitting only `~0.65` true accuracy when reporting `0.85` confidence—inviting misfired downstream agent tool calls. (3) **How much does the green curve recover?** Selective temperature calibration shrinks `ECE` over `13×` to `0.008`, hugging the diagonal $y = x$.

<a name="sec-4-2-4"></a>

### 4.2.4 Post-ASR Text Layer: LCP Stabilizer, DF-ASR Semantics-Aware ITN & Stutter Cleaning

Between raw ASR output and a downstream LLM sits a thin but decisive **Post-ASR Text Layer**. Acting as the exact inverse of Chapter 5 §5.3's Pre-TTS text front-end (G2P), it turns jittery spoken hypotheses into monotonic, readable, semantically safe written text.

As streaming hypotheses refresh every frame, newly displayed words frequently flip backward (**caption flicker**). Production pipelines insert a **Longest Common Prefix (LCP) Stabilizer (LocalAgreement-$n$)** splitting captions into two zones: an immutable left **committed prefix $\mathbf{c}_t$** that never rolls back, and a mutable right preview tail. In plain English, the rule has three simple steps: (1) gather three candidate sets—keep the previous commit $\mathbf{c}_{t-1}$, accept any full string appearing at least $m_{\mathrm{vote}}$ times in the window, or take the longest common opening of a full $W$-step window; (2) discard any candidate that would rewrite $\mathbf{c}_{t-1}$ (here $\mathbf{c}_{t-1} \preceq \mathbf{p}$ simply means "$\mathbf{p}$ starts with $\mathbf{c}_{t-1}$"); (3) lock in the longest surviving candidate.

#### Core Equation 6: Monotonic Streaming LCP Partial-Hypothesis Stabilizer (`E04-09`)

$$
\mathbf{c}_t = \arg\max_{\mathbf{p} \in \mathcal{C}_t,\; \mathbf{c}_{t-1} \preceq \mathbf{p}} |\mathbf{p}|, \qquad
\mathcal{C}_t = \left\{\mathbf{c}_{t-1}\right\} \cup \left\{\mathbf{s} : \mathrm{cnt}_W(\mathbf{s}) \ge m_{\mathrm{vote}}\right\} \cup \left\{\mathrm{LCP}(\mathcal{Q}_t) : |\mathcal{Q}_t| = W\right\} \tag{4-9}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\mathcal{Q}_t,\ W$ | Input | Sliding queue of the latest $W$ raw streaming hypotheses and its window size | Length $\le W$, typically $W \in \{2, 4\}$ |
| $\mathrm{cnt}_W(\mathbf{s}),\ m_{\mathrm{vote}}$ | Control | Exact count of hypothesis $\mathbf{s}$ in $\mathcal{Q}_t$ and early-commit vote threshold | Integers, $1 \le m_{\mathrm{vote}} \le W$; $W=m_{\mathrm{vote}}=2$ is `LocalAgreement-2` |
| $\mathrm{LCP}(\mathcal{Q}_t)$ | State | Character-aligned longest common prefix of all strings in $\mathcal{Q}_t$ (counting spaces) | String, eligible only when window is full ($\lvert\mathcal{Q}_t\rvert=W$) |
| $\mathbf{c}_{t-1} \preceq \mathbf{p}$ | Control | Prefix-extension check (meaning "$\mathbf{p}$ must begin with old commit $\mathbf{c}_{t-1}$") | Guarantees exactly `0` rollbacks in the committed zone |
| $\mathbf{c}_t$ | Target | Newly locked committed prefix at step $t$ (ties broken by votes, then recency) | Monotonic string; lag capped at $(W-1)\Delta t_{\mathrm{hop}}$ ($\Delta t_{\mathrm{hop}}$ is refresh interval in `s`) |

> **30-Second Hand Calculation (5-Step Evolution Table)**: Run `LocalAgreement-2` ($W=2, m_{\mathrm{vote}}=2$) over a 5-step jittery English trace (isomorphic to `E04-09`, where $W=4, m_{\mathrm{vote}}=2$ removes all `4` raw rollbacks and `7` erased characters):

| Step $t$ | Raw Hypothesis | Window $\mathcal{Q}_t$ ($W=2$) | Common Prefix $\mathrm{LCP}$ | Committed $\mathbf{c}_t$ | Preview Tail |
|---|---|---|---|---|---|
| $t=1$ | `"to"` | `["to"]` (incomplete) | — | `""` | `"to"` |
| $t=2$ | `"tod"` | `["to", "tod"]` | `"to"` | **`"to"`** (advances) | `"d"` |
| $t=3$ | `"totay"` (jitter) | `["tod", "totay"]` | `"to"` | **`"to"`** (**0 rollback**) | `"tay"` |
| $t=4$ | `"today"` (recovers) | `["totay", "today"]` | `"to"` | **`"to"`** | `"day"` |
| $t=5$ | `"today i"` | `["today", "today i"]` | `"today"` | **`"today"`** (advances) | `" i"` |

<details data-pdf-mode="open-compact"><summary>Engineering Details: DF-ASR Semantics-Aware ITN, Verbatim Fidelity & Reduplication Allowlist (E04-10, E04-11)</summary>

1. **Semantics-aware Inverse Text Normalization (ITN) and `FORBID-ITN` guardrails**: Classical WFST normalizers (WeTextProcessing / NeMo Sparrowhawk) corrupt idioms and approximations. **DF-ASR** (`2609.02901`) splits `REQUIRE-ITN` (dates, currency, percentages, clock times) from `FORBID-ITN` idioms (e.g., Mandarin *sān-wǔ gè rén* "three to five people", *yīxīn-yīyì* "wholeheartedly", *wànyī* "just in case"). In `E04-11`, a naive converter corrupts "three to five people" into `"35 people"` and breaks all 3 `FORBID-ITN` idioms, whereas placeholder guardrails score `100%` on both protocols. Streaming incremental ITN via Read-Tag-Write is detailed in `2610.19492`.
2. **Verbatim disfluency fidelity and stutter sanitization**: Clinical dictation and pronunciation grading need intact fillers and stutters; **CrisperWhisper** (`2408.16589`; v2.0 `2607.18934`) provides verbatim timestamps (note `L21`: MIT code, standard weights non-commercial). To remove chunk-seam stutters without deleting legitimate Mandarin reduplications (*bàba* "dad", *māma* "mom", *mànmàn* "slowly", *kànkan* "look", *xièxie* "thanks"), `SAFE_REDUPLICATION_CHARS` clamps whitelisted runs to length 2 and all other repeats to length 1 (`E04-10`).
3. **Cross-chapter bridge**: The CTC forward–backward lattice from §4.1 directly powers [Chapter 5 §5.4.3](05_tts-speech-generation.md#sec-5-4-3)'s segmentation-free pronunciation scorer `GOP-SF` (`2507.16838`, `E05-17`).

</details>

> **Failure Boundary**: For space-delimited scripts like English, character-level LCP can commit half-typed words (such as `"today t"`), so production systems snap back to the preceding whitespace boundary (word-level LocalAgreement). Missing `FORBID-ITN` guardrails or reduplication allowlists systematically corrupt idioms and valid doubled words.

![Figure 105: 2D RNN-T vs. TDT Frame-Skipping Lattice, Streaming Anti-Flicker Stabilizer & Three-Rule Endpointing Architecture](../figures_en/fig105_concept_rnnt_lattice_stabilizer.png)

**Three Questions to Read Figure 105**: (1) **How does panel `(a)` confirm §4.1.2–4.1.3?** On the 0-based 3-token lattice, brick-red RNN-T climbs an `8`-step staircase, whereas teal TDT jumps across frames in `3` diagonal arcs `(tok1,d=1)→(tok2,d=2)→(tok3,d=2)` plus 1 exit absorption frame. (2) **How do stages `① → ②` clean dirty streaming text?** A 4-frame LCP window smooths single-frame jitter before the stutter sanitizer removes chunk-seam repeats while preserving whitelisted reduplications. (3) **How does stage `③` map to Eq. (4-6)?** Reaching `1.8 s` no-speech, `0.45 s` post-speech silence, or `12.0 s` max length immediately commits `[final]`.

<a name="sec-4-2-5"></a>

### 4.2.5 Intra-Sentential Code-Switching, BPE Fertility Inflation & Mixed Error Rate

Bilingual speech (e.g., Mandarin–English *"we will sync this PR's timeline tomorrow"*) and low-resource multilingual systems face two structural traps: **static BPE fertility $\Phi_L$ inflation**—meaning **how many subword pieces one word gets shattered into on average** (English averages `1.25` pieces per word, while low-resource Yorùbá gets split into `3.80` pieces, collapsing the audio-to-text ratio)—and **monolingual LM prior hijacking**, where a matrix-language LM forces embedded English words into phonetically similar homophones.

Four independent rulers measure and fix intra-sentential switching distortion; let us unpack them in pairs before summarizing in Eq. (4-10).

- **Rulers 1–2 — Audio-to-text ratio $\rho_{\mathrm{a/t}}(L)$ and Code-Mixing Index (`CMI`)**: The ratio divides audio frame rate $f_r$ by subword rate $r_w\Phi_L$ to track stream balance, while `CMI` measures the percentage of words outside the dominant language (`0%` for monolingual, `50%` for an even bilingual split):

$$
\rho_{\mathrm{a/t}}(L) = \frac{f_r}{r_w\,\Phi_L}, \qquad
\mathrm{CMI} = 100 \times \left(1 - \frac{\max_{l} w_l}{N_{\mathrm{tot}} - u_{\mathrm{ind}}}\right)
$$

Here $f_r$ is audio frame rate (`Hz`), $r_w$ is speaking rate (words/s), $\Phi_L$ is mean subwords per word, $N_{\mathrm{tot}}$ is total tokens, $u_{\mathrm{ind}}$ is punctuation/digits, and $w_l$ is word count in language $l$.

- **Rulers 3–4 — Language-Alignment Loss (`LAL`) fusion and Mixed Error Rate (`MER`)**: Conditioning the LM on a frame-level language tag $\hat{l}_{t(u)}$ relaxes monolingual penalties on embedded words, while `MER` scores CJK per character and English per word so unspaced CJK characters never glue onto English tokens. Together, all four definitions compose Eq. (4-10):

$$
\begin{aligned}
\rho_{\mathrm{a/t}}(L) &= \frac{f_r}{r_w\,\Phi_L}, \qquad
\mathrm{CMI} = 100 \times \left(1 - \frac{\max_{l} w_l}{N_{\mathrm{tot}} - u_{\mathrm{ind}}}\right), \\
s_{\mathrm{LAL}}(y_u) &= \ln P_{\mathrm{ac}}(y_u \mid \mathbf{X}) + \gamma \ln P_{\mathrm{LM}}\!\bigl(y_u \mid \mathbf{y}_{<u},\ \hat{l}_{t(u)}\bigr), \qquad
\mathrm{MER} = \frac{N_{S,\mathrm{zh+en}} + N_{D,\mathrm{zh+en}} + N_{I,\mathrm{zh+en}}}{N_{\mathrm{char,zh}} + N_{\mathrm{word,en}}}
\end{aligned} \tag{4-10}
$$

> **Symbol Gloss**: Here $f_r$ is discrete audio frame rate (`Hz`), $r_w$ is speaking rate (words/s), and $\Phi_L$ is mean BPE subwords per word in language $L$; $N_{\mathrm{tot}}$ is total tokens, $u_{\mathrm{ind}}$ is punctuation/digit count, and $w_l$ is word count in language $l$; $P_{\mathrm{ac}}(y_u\mid\mathbf{X})$ and $P_{\mathrm{LM}}(y_u\mid\mathbf{y}_{<u},\hat{l}_{t(u)})$ are acoustic and language-conditioned LM probabilities, $t(u)$ is the aligned acoustic frame of token $u$, $\hat{l}_{t(u)}$ is its predicted language tag, and $\gamma \ge 0$ is LM fusion weight; $N_{\mathrm{char,zh}}$ and $N_{\mathrm{word,en}}$ count reference CJK characters and English words.

In `E04-19` ($f_r = 12.5\ \mathrm{Hz},\ r_w = 3.0$ words/s), Yorùbá ($\Phi=3.80$) inflates `3.04×` over English ($\Phi=1.25$), compressing $\rho_{\mathrm{a/t}}$ from `3.3333` down to `1.0965` (a 5-ZH / 3-EN sentence has $\mathrm{CMI}=37.5\%$ and $\rho_{\mathrm{a/t}}=2.1368$). Plugging embedded `"sync"` (acoustic `-1.20`) vs. a Mandarin homophone (acoustic `-2.60`) into $s_{\mathrm{LAL}}$ at $\gamma = 0.65$ shows the exact flip:

- **Locked monolingual Mandarin prior (`-5.40` vs. `-1.40`)**: `"sync"` scores $-1.20 + 0.65\times(-5.40) = \mathbf{-4.710}$ while the homophone scores $-2.60 + 0.65\times(-1.40) = \mathbf{-3.510}$, leaving a losing margin of $-4.710 - (-3.510) = \mathbf{-1.200}$ (homophone overwrite).
- **With frame-level LAL (`-2.10` vs. `-2.40`)**: `"sync"` scores $-1.20 + 0.65\times(-2.10) = \mathbf{-2.565}$ against $-2.60 + 0.65\times(-2.40) = \mathbf{-4.160}$, flipping the margin to **`+1.595`** (`+2.795` gain) so `"sync"` wins cleanly.

During evaluation (`E04-20`), scoring an unspaced CJK–English mix (`"qing·bang·wo review zhe·fen latency bao·gao"`, 7 CJK chars + 2 English words) with naive whitespace WER glues adjacent characters onto the single misrecognized word, inflating true **`MER = 22.22%`** nearly `2.7×` to **`WER = 60.00%`**.

![Figure 80b: Three-Language 12.5 Hz Audio-to-BPE Token Ratios and LAL Acoustic Language-Alignment Margin Flip](../figures_en/fig80b_ch18_codeswitch_bpe_lal.png)

**Three Questions to Read Figure 80b**: (1) **What structural risk does panel `(a)` expose?** Yorùbá's `3.04×` BPE fragmentation cuts the audio-to-text ratio by two-thirds, breaking multimodal interleaving ratios tuned on English. (2) **How does frame-level LAL rescue the English word in panel `(b)`?** Without LAL, the `-1.20` margin falls into the red homophone-corruption zone; relaxing the prior with a frame-level language head flips it to `+1.595`. (3) **Where does it still fail?** On single-syllable loanwords like `"PR"` or `"bug"`, a 1–2 frame LID lag can miss the switch boundary. Code-switching corpora and benchmarks include `ASCEND` (`2112.06223`), `CS-Dialogue` (`2502.18913`), `SwitchLingua / SAER` (`2506.00087`), and `FLEURS` (`2205.12446`); full tables live in [`ecosystem.html`](../site_en/ecosystem.html).

---

<a name="sec-4-3"></a>

## 4.3 `[★★ Advanced]` Speech Translation, Simultaneous Interpretation & Isochronic Dubbing

Cross-lingual live communication translates source speech into target text (**S2TT**) or target speech (**S2ST**) before the speaker finishes (**simultaneous translation**). Classic three-stage cascades (`ASR → MT → TTS`) compound irrecoverable errors, strip speaker timbre and prosody, and stack three buffers into `3–5 s` of lag. Modern end-to-end systems split into two tracks: **UnitY2 discrete-unit models** (Meta `SeamlessM4T v2 / SeamlessStreaming`) and **multi-stream delayed AR models** (Kyutai `Hibiki`, advancing source audio, target text, and a 2-frame = `160 ms` delayed target audio stream inside one `80 ms` Mimi backbone).

<a name="sec-4-3-1"></a>

### 4.3.1 Cascade Bottleneck vs. End-to-End Multi-Stream Timeline

```text
3-Stage Cascade : [===== Wait full ASR (1.5s) =====]-->[MT (0.8s)]-->[TTS start (0.9s)]  Total lag 3-5 s
Multi-Stream ST : Source audio  [a1][a2][a3][a4][a5]... (80 ms/step)
                  Target text       [t1][t2][t3][t4]... (translate on the fly)
                  Target audio          [y1][y2][y3]... (2-frame = 160 ms offset, voice-preserving)
```

<a name="sec-4-3-2"></a>

### 4.3.2 Wait-$k$ Policy, the Negative-AL Loophole & Exact LAAL Derivation

Every simultaneous step faces a binary decision: keep listening (`READ`) for certainty or speak now (`WRITE`) to curb latency. **Wait-$k$** (`arXiv:1810.08398`) listens to $k$ source chunks first, then alternates one `WRITE` per `READ`, so emitting target word $t$ sees at most $g_{\mathrm{wait}\text{-}k}(t) = \min(t+k-1, |\mathbf{X}|)$ source chunks. Across word-order inversions like SOV (Japanese, German, Korean; verb last) to SVO (English, Chinese; verb early), small $k$ triggers a verb blind spot while large $k$ inflates first-word delay.

Measuring "how many seconds behind" fairly is just as subtle. Picture an **ideal metronome interpreter** speaking from $0\ \mathrm{s}$ at steady pace $\gamma^*$: word $t$ arrives at exactly $(t-1)/\gamma^*$ (`0 s` for word 1, $1/\gamma^*$ for word 2), so $d(t) - (t-1)/\gamma^*$ measures how many extra seconds the real model waited. Two guards prevent gaming: first, **stop the clock at $t_{\mathrm{cut}}(|\mathbf{X}|)$** once the source finishes, because dumping remaining words while $d(t)$ stays frozen at $|\mathbf{X}|$ would artificially drag average lag downward; second, classic `AL` uses only one length to set $\gamma$, letting verbose over-generation or terse under-generation score negative lag. **Length-Adaptive Average Lagging (LAAL)** (Papi et al., `arXiv:2206.05807`) uses $\max(|\mathbf{y}|, |\mathbf{y}^*|)$ to seal this loophole.

#### Core Equation 7: Wait-$k$ Schedule and Length-Adaptive Average Lagging LAAL (`E04-12`, `E04-13`)

$$
\begin{aligned}
g_{\mathrm{wait}\text{-}k}(t) &= \min\!\left(t + k - 1,\; |\mathbf{X}|\right), \qquad
P(\mathbf{y} \mid \mathbf{X}) = \prod_{t=1}^{|\mathbf{y}|} P\!\left(y_t \;\middle|\; \mathbf{y}_{<t},\, \mathbf{x}_{\le g(t)}\right), \\
\gamma^* &= \frac{\max\!\left(|\mathbf{y}|,\, |\mathbf{y}^*|\right)}{|\mathbf{X}|}, \qquad
\mathrm{LAAL}(\mathbf{X}, \mathbf{y}, \mathbf{y}^*) = \frac{1}{t_{\mathrm{cut}}(|\mathbf{X}|)} \sum_{t=1}^{t_{\mathrm{cut}}(|\mathbf{X}|)} \left( d(t) - \frac{t - 1}{\gamma^*} \right)
\end{aligned} \tag{4-11}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $k,\ g(t)$ | Control | Initial wait steps $k$ and source prefix length read when emitting target word $t$ | Positive integers; $g(1)=k$, capped at $\lvert\mathbf{X}\rvert$ |
| $d(t)$ | State | Cumulative source speech consumed when emitting target word $t$ | Seconds (`s`) or chunks, non-decreasing |
| $\lvert\mathbf{y}\rvert,\ \lvert\mathbf{y}^*\rvert,\ \lvert\mathbf{X}\rvert$ | Input | Hypothesis length, reference length, and source duration | Words/subwords, words/subwords, `s` or chunks |
| $\gamma^*,\ (t-1)/\gamma^*$ | Control | Adaptive metronome pace and ideal interpreter timestamp for word $t$ | $\gamma^* = \max(\gamma_{\mathrm{hyp}}, \gamma_{\mathrm{ref}})$ (words/s); time in `s` |
| $t_{\mathrm{cut}}(\lvert\mathbf{X}\rvert)$ | Control | Clock-stop step $\min\{t : d(t) \ge \lvert\mathbf{X}\rvert\}$ when source finishes (blocks end-dump gaming) | Positive integer; defaults to $\lvert\mathbf{y}\rvert$ if unread |
| $\mathrm{LAAL}$ | Target | Mean lag relative to an adaptive constant-pace interpreter (lower is faster) | Seconds (`s`); pair with `BLEU` / `BLASER 2.0` |

> **30-Second Hand Calculation**: First check the word-order blind spot (`E04-12`): a 6-chunk Japanese SOV utterance (`320 ms`/chunk, verb in chunk `6`) translated into English SVO (verb needed at step `2`) obeys $g(2)=\min(k+1, 6)$. At $k=1$ or $3$, only `2` or `4` chunks are visible (blind spot); $k=5$ finally exposes chunk `6`, pushing first-word lag to $5\times 320 = \mathbf{1{,}600\ \mathrm{ms}}$. Next compare classic `AL` vs. `LAAL` across three behaviors (`E04-13`, $|\mathbf{X}|=10\ \mathrm{s}$, $|\mathbf{y}^*|=10$):

| Model Behavior ($\lvert\mathbf{X}\rvert=10\ \mathrm{s},\ \lvert\mathbf{y}^*\rvert=10$) | Classic `AL` | Corrected `LAAL` | Why Classic `AL` Was Fooled |
|---|---|---|---|
| Over-generation ($\lvert\mathbf{y}\rvert=20,\ d(t)=0.5t$) | $\mathrm{AL}_{\mathrm{ref}} = \mathbf{-4.25\ \mathrm{s}}$ | **`+0.50 s`** ($\gamma^*=2.0$) | Reference slope `1.0` lags behind `2.0` words/s output, driving differences negative |
| Under-generation ($\lvert\mathbf{y}\rvert=5,\ d(t)=t$) | $\mathrm{AL}_{\mathrm{hyp}} = \mathbf{-1.00\ \mathrm{s}}$ | **`+1.00 s`** ($\gamma^*=1.0$) | Hypothesis slope `0.5` halves the metronome pace, making the model look "early" |
| Equal-length Wait-3 ($\lvert\mathbf{y}\rvert=10,\ t_{\mathrm{cut}}=8$) | **`+3.00 s`** | **`+3.00 s`** ($\gamma^*=1.0$) | Equal lengths make all three definitions coincide exactly |

<details data-pdf-mode="open-compact"><summary>Derivation Proof: Closed-Form Uniform-Emission Loophole & Burst-Emission Negative LAAL Counterexample</summary>

For a model emitting $m=|\mathbf{y}|$ words uniformly at rate $r$ ($d(t)=t/r$), arithmetic summation yields $\mathrm{AL}(\gamma)=\frac{m+1}{2r}-\frac{m-1}{2\gamma}$. Whenever the assumed slope satisfies $\gamma < \frac{m-1}{m+1}r$, classic AL turns negative. Enforcing $\gamma^* = \max(\gamma_{\mathrm{hyp}}, \gamma_{\mathrm{ref}}) \ge r$ seals uniform over-/under-generation gaming so $\mathrm{LAAL} \ge 1/r > 0$. Still, LAAL is not strictly positive in general: in a **burst-emission counterexample** (`5 s` source, `5` hypothesis and `5` reference words), emitting 4 words at `t = 1 s` and the 5th at `5 s` yields per-word lags `[1, 0, -1, -2, 1]` s, averaging **`-0.2 s`** (reflecting genuine early guessing ahead of constant pace).

</details>

> **Failure Boundary**: Fixed Wait-$k$ cannot adapt across language pairs or varying reordering spans. Even with LAAL closing length gaming, burst guessing can yield negative lag, so latency must always be evaluated jointly with translation quality.

<a name="sec-4-3-3"></a>

### 4.3.3 Adaptive Read/Write Policies (AlignAtt / EMMA) & Evaluation Protocol

Instead of waiting a fixed $k$ chunks, adaptive policies inspect acoustic alignment before deciding when to speak, following two main routes.

First, **training-free AlignAtt (`2305.11408`, `SimulSeamless` `2406.14177`)** reads averaged AED cross-attention weights $\bar{\alpha}_{i,j}$ and locates the peak frame $j^* = \arg\max_{1\le j\le J}\bar{\alpha}_{i,j}$. Keep `READ`ing whenever $J - j^* < f$ (attention still hugs the trailing $f$-frame edge); once $J - j^* \ge f$, immediately `WRITE`. Sweeping $f$ traces the entire quality–latency frontier from one frozen checkpoint.

Second, **differentiable monotonic fine-tuning MMA / EMMA (`1909.12406`, `2312.04515`)** works like **sliding a finger left-to-right across source frames**. For target word $i$, at each source frame $j$ a coin-flip stop probability $p_{i,j} \in [0, 1]$ decides whether to pause and `WRITE` (or keep sliding right with probability $1 - p_{i,j}$). The finger can arrive at cell $(i,j)$ (probability $q_{i,j}$) along just two routes: **sliding in from the left without stopping** $(1-p_{i,j-1})q_{i,j-1}$, or **dropping straight down after finishing word $i-1$ in column $j$** ($\alpha_{i-1,j}$). Multiplying arrival $q_{i,j}$ by stopping $p_{i,j}$ gives the final alignment weight $\alpha_{i,j} = p_{i,j}q_{i,j}$. Because this pure multiply-add recursion removes all division, EMMA eliminates the `0/0` singularities of original MMA (`SeamlessStreaming`'s core engine):

$$
\begin{aligned}
\alpha_{0,1} &= 1, \qquad \alpha_{0,j} = 0\quad (j \ge 2), \\
q_{i,1} &= \alpha_{i-1, 1}, \qquad
q_{i,j} = \left(1 - p_{i, j-1}\right) q_{i, j-1} + \alpha_{i-1, j}\quad (j \ge 2), \qquad
\alpha_{i,j} = p_{i,j}\, q_{i,j}
\end{aligned} \tag{4-12}
$$

> **Symbol Gloss**: Here $i$ and $j$ index target words and source frames (boundary $\alpha_{0,1}=1,\ \alpha_{0,j}=0$ for $j \ge 2$ parks the finger at frame 1 before word 1); $p_{i,j} \in [0,1]$ is the stop probability of `WRITE`-ing word $i$ at frame $j$; $q_{i,j}$ is the probability of arriving at $(i,j)$ before deciding; and $\alpha_{i,j}$ is expected alignment weight ($\sum_j \alpha_{i,j} \le 1$).

Fill in `E04-14`'s first row $p_{1,:}=[0, 0.8, 0.5, 0.9]$ from $\alpha_{0,:}=[1,0,0,0]$ cell by cell (zero divisions, zero `0/0` risk):

| Source Frame $j$ | Stop Prob $p_{1,j}$ | Arrival Prob $q_{1,j} = (1-p_{1,j-1})q_{1,j-1} + \alpha_{0,j}$ | Alignment Weight $\alpha_{1,j} = p_{1,j}\,q_{1,j}$ |
|---|---|---|---|
| $j=1$ | $0.0$ | $q_{1,1} = \alpha_{0,1} = \mathbf{1.00}$ | $0.0 \times 1.00 = \mathbf{0.00}$ |
| $j=2$ | $0.8$ | $(1 - 0.0)\times 1.00 + 0 = \mathbf{1.00}$ | $0.8 \times 1.00 = \mathbf{0.80}$ |
| $j=3$ | $0.5$ | $(1 - 0.8)\times 1.00 + 0 = \mathbf{0.20}$ | $0.5 \times 0.20 = \mathbf{0.10}$ |
| $j=4$ | $0.9$ | $(1 - 0.5)\times 0.20 + 0 = \mathbf{0.10}$ | $0.9 \times 0.10 = \mathbf{0.09}$ |

Row weights sum to $0 + 0.80 + 0.10 + 0.09 = \mathbf{0.99}$, leaving `0.01` residual mass for sliding past the last frame without stopping.

Standard evaluation runs via **SimulEval** (`2007.16193`) reporting `BLEU / AL / DAL / LAAL`, backed by parallel corpora **CoVoST 2** (`2007.10310`) and **CVSS-C/T** (`2201.03713`).

Across multilingual benchmarks such as **FLEURS / FLEURS-R** (`2205.12446`, `2408.06227`) and direct S2ST evaluations, **BLASER 2.0** (ACL `2024.findings-emnlp.943`) scores cross-lingual semantic equivalence directly inside the SONAR embedding space, eliminating cascading ASR-transcription noise.

![Figure 29: Wait-k AL Length Loophole, LAAL Correction & Adaptive Monotonic Read/Write Quality–Latency Frontier](../figures_en/fig29_ch05_s2st_waitk_lagging.png)

**Three Questions to Read Figure 29**: (1) **What loophole does the red box in panel `(a)` expose?** When translations run short ($|Y|=0.7|X|$), classic `AL_hyp` plunges below `0 s` at $k=1,2$, while over-generation systematically inflates it. (2) **How does the green diamond curve fix it?** Normalizing by $\max(|Y|,|Y^*|)$, LAAL pulls short translations back onto the true positive lag curve of equal-length outputs. (3) **What trade-off does panel `(b)` illustrate?** Near `1.5 s` LAAL, adaptive read/write policies gain substantial BLEU at identical lag (cross-system checks must lock language direction, tokenization, and timing protocol).

<a name="sec-4-3-4"></a>

### 4.3.4 Active 2026-12-25 Simultaneous Translation Pillars

As of `2026-12-25`, simultaneous speech translation has converged onto open sparse-MoE / delayed-stream backbones alongside low-lag commercial services (transitional variants and multilingual breakdowns archived in [`ecosystem.html`](../site_en/ecosystem.html)):

| Flagship Pillar | Provenance & Status | Architecture & Key Properties |
|---|---|---|
| **Tencent `Hy-SimulMT-30B-A3B`** | Apache-2.0 (`2026-10`; `Hy-ASR 3.0` `12-14`) | Open 30B-total / 3B-active sparse MoE for real-time S2S simultaneous interpretation |
| **`Qwen3.8-LiveTranslate`** | Alibaba Cloud active service (`2026`) | Low-latency streaming AV translation service paired with the Qwen omni real-time stack |
| **Google `gemini-4-live-translate`** | GA commercial API (`2026-12-02`) | Dedicated live interpretation model separated from conversational `gemini-4-live` |
| **Kyutai `Hibiki` / `Hibiki-Zero`** | `2502.03382` / `2602.11072` | 80 ms Mimi delayed multi-stream (FR→EN CVSS-C LAAL `3.4 s`); Zero uses GRPO without word alignment |
| **`Seed-LiveInterpret 2.0`** | ByteDance, `2507.17527` | ZH–EN full-duplex voice-preserving S2ST; RealSI end-to-end FLAL `2.71 s` (ZH→EN) / `2.34 s` (EN→ZH) |
| **Meta `SeamlessM4T v2` / `SeamlessStreaming`** | `2312.05187` (CC-BY-NC-4.0) | UnitY2 non-autoregressive discrete units + EMMA adaptive read/write (~100 in / 35 out languages) |

<details><summary>Further Reading: CoT-ST, Historical Baselines & RL Adaptation</summary>

- **Transcribe-then-translate chain of thought**: `CoT-ST` (`2409.11538`, `2409.19510`) emits source text first and re-attends to acoustics for `+2.4 BLEU` average gain across 6 tasks; `AudioPaLM` (`2306.12925`), `StreamSpeech` (`2406.03049`), and `Canary-1B-v2` (`2509.14128`, CC-BY-4.0, 25 European languages) mark key milestones; `SimPOTrans / SimEvolve` (`2610.35042`) adapts offline ST into simultaneous mode via two-stage RL (distinct from preference loss SimPO).

</details>

<a name="sec-4-3-5"></a>

### 4.3.5 Isochronic Dubbing & Cross-Lingual Timbre Fidelity

Film dubbing requires target speech duration $D_{\mathrm{tgt}}$ to fit the original mouth-open window $D_{\mathrm{src}}$, constraining the **isochrony ratio** $\rho_{\mathrm{iso}} = D_{\mathrm{tgt}} / D_{\mathrm{src}} \in [0.90, 1.10]$ (`2112.08548`, `2112.08682`, `2302.12979`). Translating English `"No smoking"` (`0.7 s`) literally into German `"Rauchen verboten"` expands to `1.2 s` ($\rho_{\mathrm{iso}}=1.71$), demanding three-layer coordination: translator length-control tokens, alignment of `> 300 ms` pause slots, and explicit synthesizer duration control (Chapter 5 `IndexTTS 2`, Chapter 19 lip sync). Cross-lingual zero-shot cloning also risks **accent leakage** (synthesizing English from a Mandarin prompt with misplaced stress), addressed by content–prosody–timbre disentanglement (`PRETSSEL`, `FACodec`, `Vevo` `2502.07243`) and bilingual listening evaluation via [S2ST-VoiceEval](https://huggingface.co/liangwenrui/S2ST-VoiceEval). For Mandarin tone distortion and ZH–EN switching, revisit [Chapter 3 §3.3.4](03_neural-codecs-tokenizers.md#sec-3-3-4) and [§4.2.5](#sec-4-2-5).

---

<a name="sec-4-4"></a>

## 4.4 `[★★ Advanced]` Speaker Verification, Diarization & Overlapped Speech Recognition

Meetings and contact centers need more than clean transcripts: they ask whether the caller matches an enrolled voice (**Speaker Verification, SV**), who spoke during which timestamps (**Speaker Diarization**), and what each talker said during simultaneous crosstalk (**Multi-Talker ASR**).

<a name="sec-4-4-1"></a>

### 4.4.1 Speaker Verification: ReDimNet2, ECAPA-TDNN & AAM-Softmax Hypersphere Margins

Speaker verification encodes enrollment and test clips into fixed vectors $\mathbf{e}_1, \mathbf{e}_2 \in \mathbb{R}^D$ and scores cosine similarity $s = \mathbf{e}_1^\top\mathbf{e}_2 / (\|\mathbf{e}_1\|_2\|\mathbf{e}_2\|_2)$. Four backbones anchor 2026 voiceprint systems: **`ReDimNet2` / `ReDimNet2+`** (Palabra AI, `arXiv:2603.11841`, MIT, variable-length backbone reaching **`0.287% EER`** on VoxCeleb1-O), lightweight perennial **ECAPA-TDNN** (`2005.07143`, 1D Res2Net + SE + attentive statistics pooling), noise/overlap-resilient SSL backbone **WavLM** (`2110.13900`, also the TTS `SIM-o` judge), and the open toolkit **WeSpeaker** (`2210.17016`).

Why is plain Softmax inadequate for open-set verification? Standard Softmax stops optimizing once training speakers become linearly separable, leaving wide intra-speaker scatter when unseen callers arrive. **Additive Angular Margin Softmax (AAM-Softmax / ArcFace)** (`arXiv:1801.07698`) compresses every speaker into a tight angular cluster through three geometric steps:

1. **Normalize onto the unit hypersphere**: Scale every embedding and class prototype to length `1`, discarding loudness and duration norms so only the directional angle $\theta_{i,j}$ matters.
2. **Add an angular penalty $m$ to the true class**: Since $\cos(\cdot)$ decreases on $[0, \pi]$, artificially widening the true angle by $m$ (`~0.2 rad` $\approx 11.5^\circ$) makes the test harder—the network must pull same-speaker clips $11.5^\circ$ tighter to pass.
3. **Multiply by radius scale $s$**: Raw cosines lie inside $[-1, +1]$; without scaling by $s \in [16, 32]$, Softmax outputs stay too flat for gradients to push clusters apart.

$$
\mathcal{L}_{\mathrm{AAM}} = -\frac{1}{N}\sum_{i=1}^{N} \ln \frac{\exp\!\left(s\cos(\theta_{i, y_i} + m)\right)}{\exp\!\left(s\cos(\theta_{i, y_i} + m)\right) + \sum_{j \ne y_i} \exp\!\left(s\cos\theta_{i, j}\right)}
$$

Here $\theta_{i,j}$ is the angle between sample $i$ and prototype $j$, $m > 0$ is the angular margin penalty, and $s > 0$ is the hypersphere scale. At deployment time, a sliding cosine threshold $\eta$ trades off **false accept rate $\mathcal{P}_{\mathrm{fa}}(\eta)$** against **false reject rate $\mathcal{P}_{\mathrm{fr}}(\eta)$**: their crossover defines **Equal Error Rate (EER)**, while weighting both errors by operational costs yields **`minDCF`**. Training loss and test metrics are collected together in Eq. (4-13):

#### Core Equation 8: AAM-Softmax Angular Margin Loss and EER / minDCF Evaluation (`E04-15`)

$$
\begin{aligned}
\mathcal{L}_{\mathrm{AAM}} &= -\frac{1}{N}\sum_{i=1}^{N} \ln \frac{\exp\!\left(s\cos(\theta_{i, y_i} + m)\right)}{\exp\!\left(s\cos(\theta_{i, y_i} + m)\right) + \sum_{j \ne y_i} \exp\!\left(s\cos\theta_{i, j}\right)}, \\
\mathrm{EER} &= \mathcal{P}_{\mathrm{fa}}(\eta^*) = \mathcal{P}_{\mathrm{fr}}(\eta^*), \qquad
\mathrm{minDCF} = \min_{\eta}\Big[ C_{\mathrm{miss}}\, P_{\mathrm{tgt}}\, \mathcal{P}_{\mathrm{fr}}(\eta) + C_{\mathrm{fa}}\,(1 - P_{\mathrm{tgt}})\,\mathcal{P}_{\mathrm{fa}}(\eta) \Big]
\end{aligned} \tag{4-13}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $N,\ y_i$ | Input | Batch size and true speaker class index of sample $i$ | Integer $N \ge 1$; $y_i$ indexes true speaker prototype |
| $\theta_{i,j}$ | State | Angle between unit embedding $\hat{\mathbf{e}}_i$ and class-$j$ prototype $\hat{\mathbf{w}}_j$ | Radians $\in [0, \pi]$, $\theta_{i,j}=\arccos(\hat{\mathbf{w}}_j^\top\hat{\mathbf{e}}_i)$ |
| $m,\ s$ | Control | Additive angular margin penalty and hypersphere radius scale | $m > 0$ (`~0.2 rad` $\approx 11.46^\circ$), $s > 0$ (`16–32`) |
| $\eta,\ \eta^*,\ \mathcal{P}_{\mathrm{fa}}(\eta),\ \mathcal{P}_{\mathrm{fr}}(\eta)$ | State | Cosine accept threshold (equal-error point $\eta^*$), false-accept & false-reject rates | $\eta,\eta^* \in [-1, 1]$; rates $\in [0, 1]$, crossing gives $\mathrm{EER}$ |
| $P_{\mathrm{tgt}},\ C_{\mathrm{miss}},\ C_{\mathrm{fa}}$ | Control | Target prior probability and miss / false-alarm cost weights | Banking often sets $P_{\mathrm{tgt}}=0.01$; normalized $\mathrm{minDCF}_{\mathrm{norm}}$ has trivial baseline `1.0` |
| $\mathcal{L}_{\mathrm{AAM}}$ | Target | Training loss enforcing tight intra-class and wide inter-class margins | Scalar $\ge 0$; $m=0$ reduces to scaled cosine Softmax |

> **30-Second Hand Calculation**: Following `E04-15`, place three unit-circle prototypes at `0° / 75° / 180°` and a class-0 embedding at `35°` ($s=16$). Its true cosine is $\cos 35^\circ = \mathbf{0.819152}$, with impostor angles `40°` and `145°`. At $m=0$, logits are `[13.1064, 12.2567, -13.1064]` and loss is only **`0.355948`**. Adding $m = 0.2\ \mathrm{rad}$ (`11.459°`) increases the true angle to `46.459°`, dropping its logit to `11.0219` (below the impostor's `12.2567`) and jumping loss to **`1.490109`** (unrounded delta **`+1.134160`**), forcing tighter clustering. Sweeping thresholds over `E04-15`'s 600 test scores yields **`EER = 2.5%`** ($\eta^* = 0.5069$) and normalized **`minDCF = 0.29`**.

<details data-pdf-mode="open-compact"><summary>Derivation Proof: Monotonic Tail Guard for θ + m above π and Normalized minDCF</summary>

Because $\cos(\cdot)$ turns upward past $\pi$, implementations (`s2st_waitk_diarize.py`) substitute the piecewise-linear monotonic tail $\cos\theta_{i,y_i} - m\sin(\pi - m)$ whenever $\theta_{i,y_i} + m > \pi$. To compare systems on a uniform scale, divide raw DCF by the trivial baseline $\min(C_{\mathrm{miss}}P_{\mathrm{tgt}}, C_{\mathrm{fa}}(1 - P_{\mathrm{tgt}}))$ so an always-reject or always-accept classifier scores exactly `1.0`.

</details>

> **Failure Boundary**: High-security verification cannot rely on EER alone, which hides tail leakage in the ultra-low-FAR regime ($\mathcal{P}_{\mathrm{fa}} < 10^{-3}$)—always co-constrain `minDCF`. Short clips (`< 1.5 s`) and cross-channel reverberation also inflate angular variance, calling for variable-length architectures like `ReDimNet2`.

<a name="sec-4-4-2"></a>

### 4.4.2 Four Generations of Diarization, PIT Disambiguation & SOT Serialization

Anchor every multi-talker paradigm to one **4-second two-talker meeting** (top of Figure 106): Speaker A starts at `0.0 s`, Speaker B barges in at `1.2 s`, both overlap across **`[1.2, 2.5] s`**, and A finishes at `3.0 s`. Because output tracks carry no intrinsic names, swapping A and B globally is equally valid—yet a fixed-channel cross-entropy loss would punish a perfectly separated swapped prediction with massive wrong gradients.

Two classic solutions remove this ambiguity: **Permutation-Invariant Training (PIT)** (EEND `1909.05952`, `1909.06247`) collects all $S!$ ways to relabel the output tracks into the permutation set $\mathfrak{S}_S$, evaluates binary cross-entropy (`BCE`: small penalty when right, heavy penalty when wrong) for each assignment, and picks the minimum. **Serialized Output Training (SOT)** (`2003.12687`) abandons fixed tracks altogether, sorting utterances by **onset time** $t_{\mathrm{start}}^{(1)} \le \dots \le t_{\mathrm{start}}^{(M)}$ into one flat chain delimited by a speaker-change token $\langle\mathrm{sc}\rangle$ for standard autoregressive decoders or LLMs.

#### Core Equation 9: Permutation-Invariant Training (PIT) and Serialized Output Training (SOT) (`E04-16`, `E04-18`)

$$
\begin{aligned}
\mathcal{L}_{\mathrm{PIT}}(\hat{\mathbf{Y}}, \mathbf{Y}) &= \min_{\pi \in \mathfrak{S}_S} \frac{1}{TS} \sum_{t=1}^{T}\sum_{s=1}^{S} \mathrm{BCE}\!\left(\hat{y}_{t, \pi(s)},\; y_{t, s}\right), \\
\mathbf{y}_{\mathrm{SOT}} &= \Big( y_1^{(1)}, \dots, y_{L_1}^{(1)},\; \langle\mathrm{sc}\rangle,\; y_1^{(2)}, \dots, y_{L_2}^{(2)},\; \langle\mathrm{sc}\rangle, \dots,\; y_{L_M}^{(M)},\; \langle\mathrm{eos}\rangle \Big)
\end{aligned} \tag{4-14}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\hat{\mathbf{Y}},\ \mathbf{Y}$ | Input | $T$-frame $\times S$-track predicted activity probabilities and binary labels | $\hat{y}_{t,s}\in(0,1)$, $y_{t,s}\in\{0,1\}$ |
| $\pi \in \mathfrak{S}_S$ | Control | All $S!$ ways to relabel the $S$ output tracks to true speakers | Optimal $\pi^*$ solved in $O(S^3)$ via Hungarian algorithm |
| $\mathrm{BCE}(\hat{y}, y),\ \mathcal{L}_{\mathrm{PIT}}$ | Target | Binary cross-entropy ($-y\ln\hat{y}-(1-y)\ln(1-\hat{y})$) and min-permutation mean loss | Scalar $\ge 0$ |
| $y_{1\dots L_m}^{(m)}$ | Target | Transcript of the $m$-th utterance ordered by onset time (no speaker cap) | Token sequence of length $L_m$ |
| $\langle\mathrm{sc}\rangle,\ \langle\mathrm{eos}\rangle$ | Control | Speaker-change delimiter and end-of-sequence token | Special tokens inside LLM-ASR vocabulary |

> **30-Second Hand Calculation (4-Frame Two-Track Table)**: Discretize the 4 s meeting into $T=4$ frames and $S=2$ talkers where the model separates cleanly (`0.9 / 0.1`) but swaps tracks (note $-\ln 0.9 \approx 0.1054$, $-\ln 0.1 \approx 2.3026$):

| Frame $t$ | True Activity $(y_{t,A}, y_{t,B})$ | Swapped Prediction (Trk 1, Trk 2) | Identity $\pi_{\mathrm{id}}$ (2-Track BCE Sum) | Swapped $\pi_{\mathrm{swap}}$ (2-Track BCE Sum) |
|---|---|---|---|---|
| $t=1$ (A solo) | $(1,\; 0)$ | $(0.1,\; 0.9)$ | $2\times 2.3026 = 4.6052$ | $2\times 0.1054 = 0.2107$ |
| $t=2$ (overlap) | $(1,\; 1)$ | $(0.9,\; 0.9)$ | $2\times 0.1054 = 0.2107$ | $2\times 0.1054 = 0.2107$ |
| $t=3$ (B solo) | $(0,\; 1)$ | $(0.9,\; 0.1)$ | $2\times 2.3026 = 4.6052$ | $2\times 0.1054 = 0.2107$ |
| $t=4$ (silence) | $(0,\; 0)$ | $(0.1,\; 0.1)$ | $2\times 0.1054 = 0.2107$ | $2\times 0.1054 = 0.2107$ |
| **8-Entry Mean** | — | — | **`1.2040`** (misguided penalty) | **`0.1054`** (**`11.4×`** lower) |

`E04-16`'s 8-frame case drops similarly from `1.915142` to `0.083382`. Under Eq. (4-14) SOT, the same 4 s clip flattens to `"A speaks <sc> B barges in <sc> A replies <eos>"`.

<details data-pdf-mode="open-compact"><summary>Further Reading: Four Generations of Diarization (incl. Nemotron 3 Diarization) & LLM-SOT Variants</summary>

1. **Four diarization generations**:
   - **Gen 1 — EEND / PIT** (`1909.05952`, `1909.06247`): Framewise multi-label activity handles overlap with $O(S^3)$ Hungarian matching, but long-meeting window stitching suffers identity swaps.
   - **Gen 2 — Local powerset segmentation + cross-window clustering**: Each frame selects one mutually exclusive speaker subset. `DiariZen` (`2409.09408`) models 4 talkers with up to 2-way overlap (`1+4+6=11` classes) plus constrained AHC; `pyannote.audio 4.0 community-1` shifts from AHC to variational Bayesian VBx clustering (verify gated commercial license `L13`).
   - **Gen 3 — Arrival-time deterministic ordering**: **NVIDIA `Sortformer`** (`2409.06656`) and **`Streaming Sortformer v2 / v2.1`** (`2507.18446`, `>200× RTFx`, v2 CC-BY-4.0 / v2.1 NVIDIA Open Model License) assign track IDs by first speaking onset, removing $S!$ permutations altogether; **`NVIDIA Nemotron 3 Diarization`** (2026) couples with `Nemotron 3.5 Transcribe` for hour-scale real-time meetings.
   - **Gen 4 — LLM-coupled & Target-Speaker ASR (TS-ASR)**: `DiarizationLM` (`2401.03506`), `SpeakerLM` (`2508.06372`), and `VibeVoice-ASR` (`2601.18184`) unify diarization and ASR; TS-ASR injects an enrolled voiceprint to transcribe only the target speaker amid crosstalk.
2. **LLM-SOT extensions**: `LLM-SOT` (`2408.17431`), speaker-embedding `SA-SOT` (`2403.02010`), serialized prompting `SOP` (`2509.04488`), and role tags `[Doctor]/[Patient]` (`2506.10349`); full catalog in [`ecosystem.html`](../site_en/ecosystem.html).

</details>

> **Failure Boundary**: PIT locks a fixed speaker count $S$ and drifts across long windows; SOT's onset-time sorting delays trailing segments of heavily interleaved monologues, requiring arrival-ordered streaming diarization (`Sortformer` / `Nemotron 3 Diarization`).

![Figure 106: Three Multi-Talker Overlap Paradigms: PIT Permutation-Invariant, SOT Serialized Output & Sortformer Arrival Ordering](../figures_en/fig106_concept_sot_pit_diarization.png)

**Three Questions to Read Figure 106**: (1) **Where does crosstalk occur at top?** Tracks A and B overlap inside the red dashed `[1.2, 2.5] s` window. (2) **How do the three paradigms differ?** `PIT` searches permutations with a fixed channel count, `SOT` flattens turns by onset time with `<sc>` tokens for LLMs, and `Sortformer / Powerset` locks `Track 1 = A, Track 2 = B` by first arrival while encoding overlap as mutually exclusive powerset classes. (3) **How do we audit output integrity?** Every system must pass both `DER` and time-constrained `tcpWER` below.

<a name="sec-4-4-3"></a>

### 4.4.3 Multi-Talker Metrics: DER Overlap Floor & `cpWER` vs. `tcpWER` Time-Collar Audit

Multi-talker meetings (typically `10%–20%` overlapped duration) are audited with **MeetEval** (`2307.11394`; survey `2508.02112`) via three distinct rulers:

- **Diarization Error Rate (`DER`)**: Adds missed speech $D_{\mathrm{miss}}$, false alarm $D_{\mathrm{fa}}$, and speaker confusion $D_{\mathrm{conf}}$, divided by total per-speaker speech duration $D_{\mathrm{ref}}$. Because the denominator is speech time rather than wall-clock length, `DER` can exceed `100%`: if a `10 s` clip contains only `2 s` of speech and the model hallucinates `8 s` of false alarms, `DER = 8 / 2 = 400%`.
- **Concatenated Minimum-Permutation WER (`cpWER`)**: Joins each speaker's words into one stream and finds the lowest word error rate across speaker permutations, ignoring timestamps completely.
- **Time-Constrained `tcpWER`**: Locks word alignment with a time collar $\Delta$ (commonly `5.0 s`)—any pair farther apart than $\Delta$ gets alignment cost $c_{\mathrm{tcp}}(i,j) = \infty$, banning forced matches and recording 1 deletion + 1 insertion instead. Together they form Eq. (4-15):

$$
\begin{aligned}
\mathrm{DER} &= \frac{D_{\mathrm{miss}} + D_{\mathrm{fa}} + D_{\mathrm{conf}}}{D_{\mathrm{ref}}}, \\
\mathrm{cpWER} &= \frac{\min_{\pi} \sum_{r} \mathrm{ED}\!\left(R_r,\, H_{\pi(r)}\right)}{\sum_{r} |R_r|}, \qquad
c_{\mathrm{tcp}}(i,j) = \begin{cases}
\mathbb{I}[w_i \ne \hat{w}_j], & |t_i - \hat{t}_j| \le \Delta, \\
\infty, & |t_i - \hat{t}_j| > \Delta
\end{cases}
\end{aligned} \tag{4-15}
$$

> **Symbol Gloss**: Here $D_{\mathrm{miss}}, D_{\mathrm{fa}}, D_{\mathrm{conf}}$ are missed speech, false-alarm, and speaker-confusion durations under optimal 1-to-1 speaker mapping; denominator $D_{\mathrm{ref}} = \sum_t n_{\mathrm{ref},t}\Delta t$ sums each active speaker's duration; $R_r, H_{\pi(r)}$ are concatenated word streams for speaker $r$ and matched hypothesis track (padded with empty strings to $\max(S_{\mathrm{ref}}, S_{\mathrm{hyp}})$), with word edit distance $\mathrm{ED}(\cdot,\cdot)$; $w_i, \hat{w}_j$ and $t_i, \hat{t}_j$ are reference/hypothesis words and timestamps (`s`); $c_{\mathrm{tcp}}(i,j)$ sets infinite cost past tolerance collar $\Delta$ (commonly `5.0 s`) to block displaced matches.

Two evaluation pitfalls immediately stand out. First, in `E04-17`'s `100`-frame meeting where A and B each speak `60` frames with `20` overlapped frames (`20%` clock overlap), $D_{\mathrm{ref}} = 120$ speaker-frames. Single-speaker clustering assigns at most one speaker per frame, inevitably missing `20` frames for an unbreakable **`DER = 20/120 = 16.67%`** floor even with zero non-overlap errors, whereas Powerset EEND reaches `0.0%`. Second, `E04-18` exposes time-blind `cpWER`: if A says `"yes"` at `1.0 s` (missed) and the model hallucinates `"yes"` at `24.5 s`, `cpWER` reports a bogus `0.0%`, while $\Delta = 5.0\ \mathrm{s}$ `tcpWER` flags 1 deletion + 1 insertion to expose the true **`50.0%`** error.

**Voiceprint & Two-Talker Overlap Real-Speech Listening Set** (real English male `en_male_clean.wav` + real English female `en_female_clean.wav`, shared gain `0.9957`; lower volume first). Speaker intervals overlap across `0.92–1.62 s` (`0.70 s` span, `0.62 s` of true simultaneous speech after brief pauses):

| Audio Clip (2.56 s, 16 kHz Mono, Gain `0.9957`) | RMS / Peak (dBFS) | Listening Cue & Voiceprint Metrics |
|---|---|---|
| [ch05_speaker_a_ref.wav](../codes/chapters/ch05/audio/ch05_speaker_a_ref.wav) | $-18.56$ / $-2.54$ | Real Speaker A enrollment (`en_male_clean.wav`, distinct excerpt, $f_0\approx 122\ \mathrm{Hz}$); spectral cosine **`0.9621`** vs. clean clip A |
| [ch05_speaker_b_ref.wav](../codes/chapters/ch05/audio/ch05_speaker_b_ref.wav) | $-18.93$ / $-2.54$ | Real Speaker B enrollment (`en_female_clean.wav`, $f_0\approx 200\ \mathrm{Hz}$); cosine **`0.5724`** vs. clean A (**`0.5352`** vs. ref A) |
| [ch05_overlap_two_talkers.wav](../codes/chapters/ch05/audio/ch05_overlap_two_talkers.wav) | $-18.51$ / $-1.41$ | Real two-talker mix: `0.08–0.92 s` A only, `0.92–1.62 s` barge-in overlap, `1.62–2.46 s` B only |

<a id="omni-mini-3"></a>

> **Simulator & Code Continuity — Omni-Mini Zero-GPU Station 3 / 9 (Day 5 · Single-Stream Listening)**: Continuing from [Chapter 3 Station 2](03_neural-codecs-tokenizers.md#omni-mini-2), first explore CTC blank collapse and 2D lattices in §4.1.3 Sim-04, then run `.venv/bin/python -m codes.chapters.ch05.chapter05_experiments --exercise E04-02` and complete `todo_e05_02_ctc_prefix_marginal` in `codes/chapters/ch05/student/stubs.py` (verify via `--mode student --check-student`). Next stop: [Chapter 5 Station 4](05_tts-speech-generation.md#omni-mini-4) for 1D flow-matching speech generation.

---

<a name="sec-4-5"></a>

## 4.5 Failure Boundaries & Tiered Exercises (E04-01 – E04-20)

<a name="sec-4-5-1"></a>

### 4.5.1 Chapter-Wide Mechanism Failure-Boundary Matrix

| Mechanism Module | Falsifiable One-Line Failure Boundary | Engineering Remedy / Alternative |
|---|---|---|
| **CTC Greedy Decoding** | Outputs empty string (`0.3025`) on `E04-02` `[0.55, 0.45]` 2-frame case, missing `"a"` at `0.6975` | Enable Eq. (4-2) prefix beam search, or switch to RNN-T / TDT |
| **RNN-T / TDT** | Loops vertically in noise without `max_symbols_per_step`; oversized TDT skips drop short words | Cap vertical emits, set `D_max = 4`; use Hybrid CTC+LLM for rich semantics |
| **Hotword Prompt & Shallow Fusion** | `> 500` prompt entries dilute attention; cumulative fusion bonus above acoustic margin triggers FPs | Trie failure rollback, TCPGen (Eq. 4-7), GLCLAP retrieval, or `Search-ASR` |
| **Ungated AED / LLM-ASR** | Loses acoustic anchor (`AUDIORATIO < 0.2`) past `10 s` silence, hallucinating `> 50%–80%` | Cascade neural VAD + disable noisy history + Calm-Whisper / subspace projection |
| **Naive ITN & Raw Captions** | Lacking `FORBID-ITN` corrupts idioms; missing LCP & allowlist causes flicker or strips valid doubles | Enforce `REQUIRE/FORBID-ITN`, LCP (Eq. 4-9), and reduplication allowlist |
| **Fixed Wait-$k$ & Classic AL** | SOV→SVO verb blind spot; classic `AL` gamed negative; cross-lingual clone leaks accent | Use AlignAtt/EMMA/`Hy-SimulMT`/`Hibiki` with `SimulEval + LAAL + BLASER 2.0` |
| **Single-Talker Clustering & `cpWER`** | `20%` clock overlap hits `16.67%` DER floor; time-blind `cpWER` passes displaced hallucinations | Use powerset segmentation, `Sortformer`/`Nemotron 3 Diarization`, and `tcpWER` |

<a name="sec-4-5-2"></a>

### 4.5.2 20 Zero-GPU Exercises: 5 Core + 15 Extended (E04-01 – E04-20)

All 20 deterministic exercises reproduce in pure NumPy on CPU in `< 0.5 s`:

```bash
.venv/bin/python -m codes.chapters.ch05.chapter05_experiments
.venv/bin/python -m codes.chapters.ch05.examples.generate_ch05_audio --check
```

Below are the **5 skeleton core exercises** for a first pass, followed by a collapsible drawer holding the remaining 15 tiered exercises (preserving all 20 anchor IDs `E04-01..E04-20`).

<a id="e04-02"></a>

#### E04-02 (Core 1): CTC Greedy Mismatch Counterexample & Forward DP Cross-Check

**Problem**: Given vocabulary $\{\varnothing, \mathrm{a}\}$: (1) on two frames with identical probabilities `[0.55, 0.45]`, compute greedy output vs. Eq. (4-2) prefix beam search optimal string and marginal probability; (2) on the 3-frame anchor `[0.5, 0.5]`, `[0.4, 0.6]`, `[0.7, 0.3]`, hand-compute the marginal probability collapsing to `"a"` and verify error.

<details><summary>Hint</summary>

Across the $2^3 = 8$ three-frame paths, subtracting the two paths that do not collapse to `"a"`—all-blank $(\varnothing,\varnothing,\varnothing)$ and blank-separated $(\mathrm{a},\varnothing,\mathrm{a})$—is fastest.

</details>
<details><summary>Key Step</summary>

On 2 frames, greedy picks $(\varnothing,\varnothing)$ at `0.3025` (empty string), while prefix beam search sums $(\varnothing,\mathrm{a}), (\mathrm{a},\varnothing), (\mathrm{a},\mathrm{a})$ to $0.2475 + 0.2475 + 0.2025 = \mathbf{0.6975}$.

</details>
<details><summary>Final Answer</summary>

On the 3-frame anchor, all-blank has probability `0.14` and `"aa"` has `0.06`, giving $P_{\mathrm{CTC}}(\text{"a"}) = 1 - 0.14 - 0.06 = \mathbf{0.80}$ (`5.55 × 10⁻¹⁷` error vs. `ctc_forward_logprob`).

</details>

<a id="e04-04"></a>

#### E04-04 (Core 2): TDT Frame-Skipping Speedup & Exact RNN-T Degenerate Limit

**Problem**: (1) Verify Eq. (4-4)'s exact deviation from Eq. (4-3) RNN-T when $D_{\max}=1$ with non-blanks forced to $d=0$ and blanks forced to $d=1$; (2) for $T=100$ frames (`12.5 Hz`) and $U=16$ tokens (each starting at $6i+2$ spanning 4 frames, 2-frame inter-word silences, 4-frame trailing silence), compare joiner evaluation counts and speedups across RNN-T, $D_{\max}=1$, and $D_{\max}=4$.

<details><summary>Hint</summary>

Tally `D_max = 4` steps segment by segment: 16 four-frame words take 1 diagonal jump each, plus blank skips over the 2 leading frames, 15 two-frame gaps, and 4 trailing frames.

</details>
<details><summary>Key Step</summary>

The degenerate limit matches Eq. (4-3) identically (`0.0` error); standard RNN-T takes $100 + 16 = \mathbf{116}$ evaluations, and $D_{\max}=1$ drops to **`100`** by saving 16 blank steps.

</details>
<details><summary>Final Answer</summary>

$D_{\max}=4$ requires `16` non-blank skips + `17` blank skips = **`33`** evaluations, a **`71.55%`** reduction and $116/33 = \mathbf{3.515\times}$ speedup (`worked_example` in script covers the 100-frame case; additional fields preserve the 150-frame extension).

</details>

<a id="e04-05"></a>

#### E04-05 (Core 3): Encoder–Projector–LLM Rate Ledger & Open ASR Pareto Frontier

**Problem**: (1) Using Eq. (4-5), track frame rate and 30-second token counts from `100.0 Hz` Mel through `2×` convolution and `4×` / `8×` adapters; (2) on six Legacy 8-Set A100 models `(WER%, RTFx)`—`Canary-Qwen-2.5B (5.63, 418.28)`, `Granite-Speech-3.3-8B (5.74, 145.42)`, `Phi-4-Multimodal-Instruct (6.02, 151.1)`, `Parakeet-TDT-0.6B-v2 (6.05, 3386.02)`, `Parakeet-TDT-0.6B-v3 (6.32, 3332.74)`, `Whisper-large-v3 (7.44, 145.51)`—find the Pareto frontier, compute Parakeet v2's speedup over Whisper-v3, and explain why `Qwen3-ASR-1.7B-hf`'s `5.59%` (2026-06 7-Set without TED-LIUM) must remain isolated.

<details><summary>Hint</summary>

`Canary-Qwen-2.5B` beats `Granite-3.3-8B`, `Phi-4`, and `Whisper-v3` on both WER and RTFx; `Parakeet v2` strictly dominates `v3`.

</details>
<details><summary>Key Step</summary>

Frame rates step `100.0 → 50.0 → 12.5 Hz` (**`375`** tokens per 30 s) or `6.25 Hz` (**`188`** tokens per 30 s).

</details>
<details><summary>Final Answer</summary>

The Legacy 8-Set Pareto frontier holds only **`Canary-Qwen-2.5B`** and **`Parakeet-TDT-0.6B-v2`**; Parakeet v2 is $3{,}386.02 / 145.51 = \mathbf{23.27\times}$ faster than Whisper-v3; `Qwen3-ASR-1.7B-hf`'s `5.59%` omits TED-LIUM and lacks matching A100 RTFx, so it cannot be merged with 8-Set or 9-Set (`6.15%` @ `836×` H200).

</details>

<a id="e04-15"></a>

#### E04-15 (Core 4): Speaker Cosine Verification, AAM-Softmax Margin & EER/minDCF

**Problem**: Place three unit-circle prototypes at `0° / 75° / 180°` with a class-0 embedding at `35°` ($s=16.0$): (1) using Eq. (4-13), hand-compute true cosine, losses at $m=0$ and $m=0.2\ \mathrm{rad}$, and their delta; (2) on seed `515` (200 positive / 400 negative scores, $P_{\mathrm{tgt}}=0.01, C_{\mathrm{miss}}=C_{\mathrm{fa}}=1$), verify exact EER, cosine threshold $\eta^*$, and normalized `minDCF`.

<details><summary>Hint</summary>

Convert $m = 0.2\ \mathrm{rad}$ (~`11.459°`) before adding to `35°` (`46.459°`); normalize `minDCF` by dividing by the default cost `0.01`.

</details>
<details><summary>Key Step</summary>

True cosine is $\cos 35^\circ = \mathbf{0.819152}$; $m=0$ gives **`0.355948`** (`0.0` reduction error); at $m=0.2\ \mathrm{rad}$, the target logit drops to `11.0219`, below the impostor's `12.2567`.

</details>
<details><summary>Final Answer</summary>

With angular margin, loss jumps to **`1.490109`** (unrounded gain **`+1.134160`**); full threshold sweep on seed `515` yields **`EER = 2.5%`** ($\eta^* = 0.5069$) and normalized **`minDCF = 0.29`** (compare active backbone `ReDimNet2` at `0.287% EER` on VoxCeleb1-O).

</details>

<a id="e04-17"></a>

#### E04-17 (Core 5): DER Three-Term Decomposition & Unbreakable Single-Talker Overlap Floor

**Problem** (paper-and-pencil): In a `100`-frame (`1.0 s`) two-talker clip, speaker 0 is active on frames `0–59` (60 frames) and speaker 1 on `40–99` (60 frames), overlapping across `20` frames (`20%` clock overlap). Using Eq. (4-15), compare all three error components and total DER for ideal single-speaker clustering vs. channel-swapped Powerset EEND.

<details><summary>Hint</summary>

The DER denominator $D_{\mathrm{ref}}$ sums per-speaker speech durations (`60 + 60 = 120` frames), not clip wall-clock length (`100` frames).

</details>
<details><summary>Key Step</summary>

Single-speaker clustering inevitably misses 1 talker on every one of the `20` overlap frames ($D_{\mathrm{miss}} = 20$), with zero confusion and zero false alarms elsewhere.

</details>
<details><summary>Final Answer</summary>

Single-speaker clustering suffers $20/120 = \mathbf{16.67\%}$ miss rate, `0.0%` confusion, and `0.0%` false alarm—an unbreakable **`16.67%`** DER floor—whereas Powerset EEND achieves **`0.0%`** DER after optimal speaker mapping.

</details>

<details><summary>Extended Exercises: Remaining 15 Tiered Hand Calculations & Zero-GPU Labs (E04-01, 03, 06–14, 16, 18–20)</summary>

<a id="e04-01"></a>

#### E04-01: Exact WER/CER Edit Distance & Text Normalization Trap

**Problem**: Compare English reference `"Hello, uh, it costs twenty dollars today."` against `"hello it costs twenty dollars today"`, and 8-character romanized Mandarin reference `["jin1","tian1","xia4","wu3","san1","dian3","kai1","hui4","."]` ("meeting at 3 PM today") against `["jin1","tian1","xia4","wu3","si4","dian3","kai1","hui2","."]` (2 substituted syllables). Compute unnormalized/normalized English WER and punctuation-stripped Mandarin CER.

<details><summary>Final Answer</summary>

Without normalization, 7 whitespace words yield $N_S=2, N_D=1, N_I=0 \Rightarrow$ **`WER = 42.86%`**; after lowercasing and removing punctuation plus `"uh"`, all 6 words match (**`0.0%`**); stripping the period leaves 8 Mandarin characters with 2 errors (**`CER = 25.0%`**; matches script `worked_example`).

</details>

<a id="e04-03"></a>

#### E04-03: 2D $(t, u)$ RNN-T Forward Lattice DP & $U > T$ Feasibility

**Problem**: Under Eq. (4-3) with vocabulary $V=3$ (seed `503`), derive and verify total valid monotonic paths and DP-vs-brute-force error for $T=3, U=2$ and $T=2, U=3$ ($U>T$).

<details><summary>Final Answer</summary>

Valid paths equal $\binom{T+U-1}{U}$: $T=3, U=2$ has **`6`** paths (probability `0.01083917`, log error `8.88 × 10⁻¹⁶`); $T=2, U=3$ has **`4`** paths (impossible under CTC yet exact under RNN-T, error `0.0`).

</details>

<a id="e04-06"></a>

#### E04-06: Three-Rule Streaming Endpointing & X-ASR Chunk Trade-off

**Problem**: With $D_{\mathrm{ep},1}=1.8\ \mathrm{s}, D_{\mathrm{ep},2}=0.45\ \mathrm{s}, D_{\mathrm{ep},3}=12.0\ \mathrm{s}$ in Eq. (4-6), classify states A (no speech, `1.85 s` silence), B (speech emitted, `0.30 s` pause), C (speech emitted, `0.50 s` silence), and D (speech emitted, `12.10 s` total); compute X-ASR's absolute LibriSpeech-other WER drop from `160 ms` (`8.75%`) to `960 ms` (`6.77%`).

<details><summary>Final Answer</summary>

A triggers Rule 1, B stays open, C triggers Rule 2, and D triggers Rule 3; X-ASR drops `8.75% - 6.77% = 1.98` percentage points.

</details>

<a id="e04-07"></a>

#### E04-07: Hotword Trie Shallow-Fusion Rescue, Over-Biasing FP & TCPGen Gate

**Problem**: Vocabulary `{0:∅, 1:p, 2:a, 3:r, 4:b}`, hotword `"par"` (`[1,2,3]`): (1) compare $\beta_{\mathrm{hw}} \in \{0.0, 0.5, 2.0\}$ on ambiguous onset (`'b'` `0.48` vs. `'p'` `0.38`) and clean `"bar"` (`0.89` vs. `0.04`); (2) under Eq. (4-7) with $p_{\mathrm{gen}}=0.4$, base `[0.05, 0.15, 0.10, 0.10, 0.60]`, and pointer `[0, 0.95, 0.05, 0, 0]`, compute `P(p)`.

<details><summary>Final Answer</summary>

First-frame acoustic log gaps are `0.2336` and `3.1023`; $\beta_{\mathrm{hw}}=0.5$ (boost `1.5`) rescues ambiguous `"par"` with zero FP on clean `"bar"`, whereas $\beta_{\mathrm{hw}}=2.0$ (boost `6.0`) corrupts `"bar"`; TCPGen yields **`P(p) = 0.63`** and `[0.02, 0.63, 0.07, 0.04, 0.24]` summing to `1.0`.

</details>

<a id="e04-08"></a>

#### E04-08: Silence-Hallucination Attention Probe & Orthogonal Subspace Projection

**Problem**: (1) Compute `AUDIORATIO` and normalized audio entropy under Eq. (4-8) for 5 normal audio keys `[0.04, 0.10, 0.52, 0.14, 0.04]` vs. uniform silence `0.024`; (2) on seed `508` (8D state: first 2 dims non-speech drift, last 6 dims speech), compute hallucination energy and speech retention before/after rank-2 projection.

<details><summary>Final Answer</summary>

Normal frame gives `AUDIORATIO = 0.84` and entropy `0.7076`; silence drops to `0.12` and saturates entropy at `1.0000`; rank-2 projection zeros hallucination energy from `2.4620` to `0.0` with `100.0%` orthogonal speech retention.

</details>

<a id="e04-09"></a>

#### E04-09: Streaming LCP Stabilizer & Caption Flicker Elimination

**Problem**: Run Eq. (4-9) ($W=4, m_{\mathrm{vote}}=2$) on the 11-step jittery trace in `chapter05_experiments` (isomorphic to `["so", "son", "some", "soon", "soon ", "soon we", "soon be", "soon we go", "soon we go ", "soon we go out", "soon we go out!"]`) and compare raw vs. stabilized rollback counts and erased characters.

<details><summary>Final Answer</summary>

The raw stream suffers **`4` rollbacks** and **`7` erased characters**; the stabilizer commits monotonically with **`0` rollbacks** and **`0` erasures**.

</details>

<a id="e04-10"></a>

#### E04-10: Chunk-Boundary Stutter Sanitizer & Reduplication Allowlist

**Problem**: Given allowlist `SAFE_REDUPLICATION_CHARS` (covering Mandarin *xiǎng* "think", *kàn* "look", *bà* "dad", *mā* "mom", *màn* "slow", *xiè* "thanks"), sanitize the chunk-stuttered Mandarin utterance in `chapter05_experiments` (triple *wǒ*, double *chá*, double *diàn*, triple *kàn* alongside six valid reduplications) by clamping whitelisted runs to 2 and others to 1.

<details><summary>Final Answer</summary>

All `6` valid reduplications are preserved, triple *kàn* trims to legal double *kànkan*, and all `4` chunk-seam stutters are removed cleanly.

</details>

<a id="e04-11"></a>

#### E04-11: Post-ASR Semantics-Aware ITN (`REQUIRE-ITN` vs. `FORBID-ITN`)

**Problem**: Audit guarded vs. naive ITN on two utterances matching `chapter05_experiments`. They contain `4` `REQUIRE-ITN` items (date, clock time, currency, percentage) and `3` `FORBID-ITN` numeric idioms ("three to five people", "wholeheartedly", and "just in case"). Compare accuracy on both splits.

<details><summary>Final Answer</summary>

Guarded ITN reaches **`100%`** on both `REQUIRE-ITN` (4/4) and `FORBID-ITN` (3/3), converting `"2026-12-07 / 3:30 PM / 350"` while protecting `"three to five people"`; naive ITN collapses to **`0%`** on `FORBID-ITN` with **`3`** over-conversion errors.

</details>

<a id="e04-12"></a>

#### E04-12: Wait-$k$ Schedule & SOV→SVO Verb Blind-Spot Arithmetic

**Problem**: Translate a 6-chunk Japanese SOV utterance (verb in chunk 6, `320.0 ms`/chunk) into SVO (verb at step 2). Under Eq. (4-11), find visible source prefixes at step 2 for $k \in \{1, 3, 5\}$ and first-word lag at $k=5$.

<details><summary>Final Answer</summary>

$k=1, 3$ give $g(2)=2, 4 < 6$ (verb blind spot); $k=5$ yields $g(2)=6$, clearing the blind spot at a first-word delay of **`1,600.0 ms`**.

</details>

<a id="e04-13"></a>

#### E04-13: `AL_hyp`, `AL_ref`, `LAAL` Correction & Burst-Emission Counterexample

**Problem** (paper-and-pencil): With $|\mathbf{X}|=10.0\ \mathrm{s}$ and $|\mathbf{y}^*|=10$, compute all three metrics under Eq. (4-11) for (1) over-generation $|\mathbf{y}|=20, d(t)=0.5t$, (2) under-generation $|\mathbf{y}|=5, d(t)=t$, and (3) equal-length Wait-3 ($|\mathbf{y}|=10, d(t)=\min(t+2,10)$).

<details><summary>Final Answer</summary>

(1) $\mathrm{AL}_{\mathrm{ref}}=-4.25\ \mathrm{s}$, $\mathrm{LAAL}=\mathrm{AL}_{\mathrm{hyp}}=+0.50\ \mathrm{s}$; (2) $\mathrm{AL}_{\mathrm{hyp}}=-1.00\ \mathrm{s}$, $\mathrm{LAAL}=\mathrm{AL}_{\mathrm{ref}}=+1.00\ \mathrm{s}$; (3) $t_{\mathrm{cut}}=8$, all three equal **`3.0 s`** (and `-0.2 s` for the 5 s burst-emission counterexample).

</details>

<a id="e04-14"></a>

#### E04-14: Singularity-Free EMMA Monotonic Attention & Hibiki Delay-Stream Timing

**Problem**: (1) Starting from $\alpha_{0,1}=1,\ \alpha_{0,j}=0\ (j \ge 2)$, run Eq. (4-12) on the $3 \times 4$ matrix $\mathbf{p}$ with rows `[0,0.8,0.5,0.9]`, `[0,0.2,0.7,0.9]`, and `[0,0,0.3,0.95]` to find row sums and conditional expected positions; (2) compute `12.5 Hz` Mimi frame step and $\Delta_{\mathrm{ac}}=2$ offset.

<details><summary>Final Answer</summary>

Row sums are `0.99`, `0.9588`, and `0.92103`, with expected source positions advancing monotonically `2.2828 → 3.1260 → 3.7792`; Mimi steps at `80.0 ms`, giving a 2-frame offset of **`160.0 ms`**.

</details>

<a id="e04-16"></a>

#### E04-16: Two-Talker PIT Loss vs. Fixed-Order Collapse

**Problem** (paper-and-pencil): In an 8-frame clip where speaker 0 is active on `0–4` and speaker 1 on `3–7` (overlap on frames 3, 4), a model predicts accurately (`0.92 / 0.08`) with swapped tracks. Compute fixed-order vs. PIT loss under Eq. (4-14).

<details><summary>Final Answer</summary>

Fixed ordering mismatches 12 of 16 cells for BCE **`1.915142`**; PIT selects permutation `[1, 0]` to drop loss to **`0.083382`**, a gap of **`1.831760`**.

</details>

<a id="e04-18"></a>

#### E04-18: SOT Onset Serialization & `cpWER` vs. `tcpWER` Tolerance Audit

**Problem**: (1) Serialize `(2.1 s, B, "sure okay")`, `(0.5 s, A, "hello please start")`, and `(4.0 s, A, "thanks")` via Eq. (4-14); (2) reference A speaks `"yes"` at `1.0 s` and `"done"` at `25.0 s`, B speaks `"start now"` at `10.0/11.0 s`, while hypothesis S1 outputs `"yes"/"done"` at `24.5/25.5 s` and S2 outputs `"start now"` at `10.1/11.2 s`. Compare `cpWER` and $\Delta=5.0\ \mathrm{s}$ `tcpWER` under Eq. (4-15).

<details><summary>Final Answer</summary>

SOT yields `"hello please start <sc> sure okay <sc> thanks <eos>"`; `cpWER` falsely scores **`0.0%`**, while `tcpWER` rejects the `23.5 s`-displaced `"yes"` (1 deletion + 1 insertion) to report **`50.0%`**.

</details>

<a id="e04-19"></a>

#### E04-19: ZH–EN Code-Switching BPE Fertility, CMI & Frame-Level LAL Margin Flip

**Problem**: For `4.0 s` of 12-word speech at `12.5 Hz` (50 frames) with $\Phi = 1.25, 1.95, 3.80$ for English, ZH–EN, and Yorùbá: (1) compute Yorùbá's inflation ratio, all three $\rho_{\mathrm{a/t}}$ values, and `CMI` for a 5-ZH / 3-EN utterance under Eq. (4-10); (2) for embedded `"sync"` (acoustic `-1.2` vs. homophone `-2.6`, $\gamma=0.65$), compare monolingual Mandarin prior (`-5.4` vs. `-1.4`) against LAL (`-2.1` vs. `-2.4`).

<details><summary>Final Answer</summary>

Yorùbá inflates **`3.04×`**, ratios are `3.3333 / 2.1368 / 1.0965`, and `CMI = 37.5%`; total score margin flips from **`-1.200`** under the monolingual prior to **`+1.595`** with LAL (`+2.795` gain).

</details>

<a id="e04-20"></a>

#### E04-20: Intra-Sentential ZH–EN Mixed Error Rate (MER) vs. Whitespace WER Distortion

**Problem**: Compare standard Eq. (4-10) MER against naive whitespace WER on reference `"qing·bang·wo review zhe·fen latency bao·gao"` (7 unspaced CJK characters + 2 English words) vs. hypothesis `"qing·bang·wo·rui·wei·zhe·fen latency bao·gao"` (where `review` becomes two unspaced homophone characters `rui·wei`).

<details><summary>Final Answer</summary>

Standard MER counts 1 substitution + 1 insertion (`review → rui + wei`), giving **`MER = 2/9 = 22.22%`**; naive whitespace splitting glues adjacent characters together, inflating error `2.7×` to **`WER = 3/5 = 60.00%`**.

</details>

</details>

---

## Further Reading & Core References

1. **CTC, RNN-T & TDT**: Graves, A. et al. (2006), *CTC* (ICML 2006); Graves, A. (2012), *RNN-T* (`arXiv:1211.3711`); Xu, H. et al. (2023), *TDT* (`arXiv:2304.06795`).
2. **Encoders, AED & LLM-ASR Pillars**: Conformer (`arXiv:2005.08100`); FastConformer (`arXiv:2305.05084`); Whisper (`arXiv:2212.04356`); SLAM-ASR (`arXiv:2402.08846`); Seed-ASR (`arXiv:2407.04675`); FireRedASR / FireRedASR2S (`arXiv:2501.14350`, `2603.10420`); Canary-1B-v2 & Parakeet-TDT v3 (`arXiv:2509.14128`); Qwen3-ASR & ForcedAligner (`arXiv:2601.21337`); Granite Speech 3.3 / 5.0 TurboCTC (`arXiv:2505.08699`, `2609.20104`); Cohere Transcribe 2 (`arXiv:2612.19230`); Search-ASR (`arXiv:2612.38649`); dots.scribe (`arXiv:2612.37240`).
3. **Multilingual, Edge & Long-Form Alignment**: OWSM v3.1 / CTC / v4 (`arXiv:2401.16658`, `2402.12654`, `2506.00338`); SenseVoice (`arXiv:2407.04051`); Fun-ASR (`arXiv:2509.12508`); Omnilingual ASR (`arXiv:2511.09690`); Moonshine v1/v2 (`arXiv:2410.15608`, `2602.12241`); VibeVoice-ASR (`arXiv:2601.18184`); WhisperX (`arXiv:2303.00747`).
4. **Streaming, Hotword Biasing, Hallucinations & Post-ASR Text**: CIF (`arXiv:1905.11235`); CUSIDE (`arXiv:2203.16758`); SpeechLLM-XL (`arXiv:2410.03752`); NIM4-ASR (`arXiv:2604.18105`); X2Streaming-ASR (`arXiv:2609.08672`); F-DSM (`arXiv:2610.04333`); CLAS (`arXiv:1808.02480`); TCPGen (`arXiv:2109.00627`, `2207.00857`); GLCLAP+RL Biasing (`arXiv:2512.21828`); CTC Word Spotting (`arXiv:2605.18222`); Careless Whisper (`arXiv:2402.08021`); Calm-Whisper (`arXiv:2505.12969`); Hallucination Space Projection (`arXiv:2609.04561`); DF-ASR ITN (`arXiv:2609.02901`); Simultaneous ITN (`arXiv:2610.19492`); CrisperWhisper (`arXiv:2408.16589`, `2607.18934`).
5. **Code-Switching, Simultaneous Translation & Isochronic Dubbing**: ASCEND (`arXiv:2112.06223`); CS-Dialogue (`arXiv:2502.18913`); SwitchLingua / SAER (`arXiv:2506.00087`); Wait-$k$ (`arXiv:1810.08398`); LAAL (`arXiv:2206.05807`); AlignAtt (`arXiv:2305.11408`); SimulSeamless (`arXiv:2406.14177`); MMA / EMMA (`arXiv:1909.12406`, `2312.04515`); SimulEval (`arXiv:2007.16193`); CoVoST 2 (`arXiv:2007.10310`); CVSS (`arXiv:2201.03713`); FLEURS / FLEURS-R (`arXiv:2205.12446`, `2408.06227`); SeamlessM4T / Streaming (`arXiv:2308.11596`, `2312.05187`); BLASER 2.0 (ACL `2024.findings-emnlp.943`); StreamSpeech (`arXiv:2406.03049`); CoT-ST (`arXiv:2409.11538`, `2409.19510`); Hibiki / Hibiki-Zero (`arXiv:2502.03382`, `2602.11072`); Seed-LiveInterpret 2.0 (`arXiv:2507.17527`); SimPOTrans / SimEvolve (`arXiv:2610.35042`); Isochrony Dubbing (`arXiv:2112.08548`, `2112.08682`, `2302.12979`); Vevo (`arXiv:2502.07243`).
6. **Speaker Verification, Diarization & Multi-Talker ASR**: AAM-Softmax (`arXiv:1801.07698`); ECAPA-TDNN (`arXiv:2005.07143`); WavLM (`arXiv:2110.13900`); WeSpeaker (`arXiv:2210.17016`); ReDimNet2 (`arXiv:2603.11841`); EEND / SA-EEND (`arXiv:1909.05952`, `1909.06247`); pyannote.audio (`arXiv:1911.01255`); DiariZen (`arXiv:2409.09408`); Sortformer & Streaming Sortformer (`arXiv:2409.06656`, `2507.18446`); DiarizationLM (`arXiv:2401.03506`); SpeakerLM (`arXiv:2508.06372`); SOT (`arXiv:2003.12687`); SA-SOT / LLM-SOT / SOP (`arXiv:2403.02010`, `2408.17431`, `2506.10349`, `2509.04488`); MeetEval & Multi-talker WER (`arXiv:2307.11394`, `2508.02112`).
