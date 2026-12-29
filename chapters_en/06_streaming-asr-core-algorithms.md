# Chapter 6 · Streaming ASR Core Algorithms and Decoding Engines

🌐 [简体中文](../chapters/06_streaming-asr-core-algorithms.md) ｜ **English**

> **Estimated Reading Time**: **50–60 minutes** for a full first-principles study; **22 minutes** via the fast-track diff below if you already know autoregressive text decoding.
>
> **Fast-Track Diff for LLM Engineers**: If you already understand text Transformer decoding, five algorithmic building blocks separate speech recognition from plain text generation. First, **differentiable alignment without frame-level labels** (§6.2, `G09`) explains why CTC `<blank>` is a separator rather than silence and derives exact logit gradients via log-domain forward-backward recursion. Second, **why frame-wise greedy decoding drops words and why naive LM fusion causes prior clashes** (§6.3, `G10–G11`) covers dual-track prefix beam search and Internal Language Model Estimation (ILME) with over-subtraction alarms. Third, **why standard 4D RNN-T eats `10.91 GiB` of VRAM at `V = 5,000`, and how Pruned RNN-T and TDT cut memory and skip frames** (§6.4, `G12`). Fourth, **why pure autoregressive AED loops on long silence, and how Whisper's 30-second seek state machine blocks infinite loops and context poisoning** (§6.5, `G13`).
>
> **Prerequisites and Hands-On Entry**: This chapter builds on self-supervised audio representations from [Chapter 5](05_self-supervised-speech-audio-ssl.md) and earlier time-frequency front-ends, covering five pure-NumPy zero-GPU teaching kernels (`codes/kernels/g09_ctc_forward_backward.py` through `g13_whisper_seek_window.py`). Run `.venv/bin/python scripts/omni_lab.py toy 04` for a 10-second live demonstration of CTC greedy word drops and silence hallucinations, and expand the embedded simulator [Sim-04 (RNN-T / TDT Lattice tab)](../assets/readme/lab/sim04_ctc_rnnt_lattice.html?embed=1&tab=rnnt&lang=en) in §6.4.3.

When continuous audio streams into a speech recognizer at `50` or `25` frames per second, the decoder confronts a hard **many-to-one variable-length alignment problem**. Ten seconds of audio yield `500` acoustic frames but often transcribe to only `25` words or subwords, and training corpora provide utterance-level transcripts without millisecond boundaries for each token. Following the arc from classical hybrid pipelines to modern streaming engines, this chapter develops the exact math, memory budgets, and anti-deadlock state machines of all five core ASR decoding algorithms.

> **Minimal Operational Metric Box**: Base ASR accuracy is measured by word error rate (`WER ↓`) and character error rate (`CER ↓`), defined as substitutions $N_S$ plus deletions $N_D$ plus insertions $N_I$ divided by reference length. Cross-model comparisons must lock one shared text-normalization script covering punctuation, casing, and number expansion. Streaming deployments also report **first-token and final-token latency (`ms ↓`)**, hop-normalized real-time factor **`RTF ↓`** (or batch throughput **`RTFx ↑`**), and **silence hallucination rate (`% ↓`)** on `> 10 s` noise segments.

---

<a name="sec-6-1"></a>

## 6.1 From Classical Hybrid ASR to the End-to-End Alignment Revolution

Before deep end-to-end systems reshaped speech recognition, production engines ran for nearly thirty years on the **Classical Hybrid Architecture (GMM-HMM / DNN-HMM)**. Using Bayes' theorem, it factored the task of finding the most probable word string $\mathbf{y}$ given acoustic sequence $\mathbf{X}$ into three independent components:

1. **Acoustic Model** $P(\mathbf{X} \mid \mathbf{s})$: A Gaussian Mixture Model (GMM) or deep neural network estimating frame likelihoods for three-state Hidden Markov Model (HMM) phonetic states.
2. **Pronunciation Lexicon** $L$: A hand-curated linguistic dictionary mapping every word to sequences of context-dependent phonemes (such as English triphones).
3. **Language Model** $P(\mathbf{y})$: Typically a statistical $n$-gram model scoring word-sequence fluency.

To combine all three heterogeneous modules efficiently at decode time, classical engines such as Kaldi relied on **Weighted Finite-State Transducers (WFSTs)**. They composed the HMM topology $H$, context-dependency map $C$, lexicon $L$, and grammar $G$ offline, determinized and minimized them into one static decoding graph $\mathcal{G}_{\mathrm{dec}} = \min(\det(H \circ C \circ L \circ G))$. Shortest-path search on this graph runs over the **Tropical Semiring** $(\mathbb{R} \cup \{+\infty\},\; \oplus = \min,\; \otimes = +,\; \bar{0} = +\infty,\; \bar{1} = 0)$, turning probability multiplication into negative-log cost addition ($\otimes$) and Viterbi selection across rival paths into taking the minimum ($\oplus$):

$$
\hat{\mathbf{y}} = \arg\max_{\mathbf{y}} P(\mathbf{X} \mid \mathbf{y})\, P(\mathbf{y})
= \arg\min_{\mathbf{y}} \left( -\ln P(\mathbf{X} \mid \mathbf{y}) - \lambda_{\mathrm{lm}}\ln P(\mathbf{y}) \right), \qquad
w(\pi_1 \cup \pi_2) = w(\pi_1) \oplus w(\pi_2) = \min\!\bigl(w(\pi_1),\, w(\pi_2)\bigr) \tag{6-1}
$$

> **Symbol Glossary and Quick Tropical Semiring Check**: Here, $w(\pi) = \sum_{e \in \pi} w(e)$ sums negative-log arc weights along path $\pi$ (lower cost means higher probability), $\lambda_{\mathrm{lm}}$ scales language-model weight, multiplicative identity $\bar{1} = 0$ corresponds to probability `1`, and additive identity $\bar{0} = +\infty$ corresponds to probability `0`. Given two paths to the same word with arc costs `(1.2, 0.8)` and `(0.5, 2.0)`, applying $\otimes$ gives path totals `2.0` and `2.5`, and $\oplus$ picks the winning Viterbi cost **`2.0`**.

The table below summarizes each stage in the $H \circ C \circ L \circ G$ cascade and why maintaining it became heavy:

| Cascade Stage | Input Symbol Domain | Output Symbol Domain | Core Engineering Role and Scaling Bottleneck |
|---|---|---|---|
| **$H$ (HMM Topology)** | Acoustic 3-state IDs (`s_1, s_2, s_3`) | Context-dependent triphones | Absorbs speaking-rate elasticity via self-loop transitions |
| **$C$ (Context Map)** | Context-dependent triphones | Monophones | Models co-articulation shifts from neighboring phonemes |
| **$L$ (Lexicon)** | Monophone strings | Whole vocabulary words | Requires linguists to maintain heteronyms and loanwords manually |
| **$G$ (LM Grammar)** | Word sequences ($n$-gram arcs) | Word sequences (neg-log costs) | Static 4-gram large-vocabulary graphs routinely exceed several `GiB` |

Although WFST decoding is blazingly fast and supports clean lexicon hot-swapping, hybrid pipelines carry three heavy burdens. Each module optimizes a separate objective relying on multi-stage GMM forced-alignment bootstrapping; maintaining phonetic lexicons across hundreds of languages is costly; and static $HCLG$ graphs blow up in memory when paired with large vocabularies or long-context neural language models.

The end-to-end alignment revolution collapses these fragmented pieces into one differentiable computation graph so text-loss gradients flow straight into the acoustic encoder. Answering **"how to align variable-length audio automatically while staying monotonic and hallucination-free on long silence"** yielded four dominant end-to-end engines: **frame-synchronous CTC**, **2D-lattice RNN-T / TDT**, **global-attention AED / hybrid CTC-AED**, and **Encoder–Projector–LLM**. The next four sections build each engine alongside kernels `G09–G13`.

---

<a name="sec-6-2"></a>

## 6.2 `G09` CTC Collapse Operator, Log-Domain Forward-Backward, and Analytical Gradients

**Connectionist Temporal Classification (CTC, Graves et al., 2006)** is the first pillar of end-to-end ASR. Because frame-to-character boundaries are unknown, CTC has the encoder emit a vocabulary distribution at every frame and defines a deterministic **many-to-one collapse operator $\mathcal{B}(\boldsymbol{\pi})$**, maximizing the exact marginal probability summed over every frame path that collapses to target string $\mathbf{y}$.

<a name="sec-6-2-1"></a>

### 6.2.1 Strict Semantics of `<blank>` and the Order-Sensitive Two-Step Collapse Operator

Newcomers routinely mistake the CTC blank token **`<blank>`** (denoted $\varnothing$) for a silence frame or a word space. Correct that misconception immediately: **`<blank>` is never silence; its exact role is "emit no new character at this frame, and separate consecutive identical characters when needed."**

The classic **5-frame `"book"` counterexample** proves why `<blank>` is mandatory. Suppose a speaker pronounces `"book"` across `5` acoustic frames. Because one phoneme spans several consecutive frames (such as `b - b - o - k - k`), collapsing must merge adjacent duplicates. Without a separator token, however, both `b - o - o - k - k` and `b - o - o - o - k` merge the twin `'o'` frames irreversibly into **`"bok"`**.

![Figure 144: CTC blank collapse rules and 5-frame trellis path trace comparing "book" vs. "bok"](../figures_en/fig144_concept_ctc_trellis_collapse.png)

*Figure 144 illustrates 5-frame path collapse: the green path inserts `<blank>` ($\varnothing$) between the two `'o'` frames to preserve `"book"`, whereas the red path omits it and collapses irreversibly to `"bok"`.*

CTC therefore augments the base vocabulary $\mathcal{V}$ with one special symbol `<blank>` (size $|\mathcal{V}| + 1$) and defines a strictly **order-sensitive two-step collapse operator $\mathcal{B}(\boldsymbol{\pi})$**:

1. **Step 1 (Deduplicate Adjacent Repeats)**: Compress any consecutive run of identical symbols in $\boldsymbol{\pi} = (\pi_1, \dots, \pi_T)$ into one copy, keeping `<blank>` intact as a wall.
2. **Step 2 (Remove `<blank>`)**: Delete all `<blank>` tokens to produce the final transcript $\mathbf{y}$.

Verify three paths matching `codes/kernels/g09_ctc_forward_backward.py::ctc_collapse`: `[a, a, <blank>, a]` deduplicates to `[a, <blank>, a]` and strips blanks to **`[a, a]`**; `[<blank>, a, a, <blank>]` becomes **`[a]`**; `[<blank>, <blank>, <blank>]` collapses to **`[]`**. Reversing the two steps would wrongly crush `[a, a, <blank>, a]` down to `[a]`.

This immediately yields the **CTC Minimum-Frame Theorem**: for a target string $\mathbf{y}$ of length $U$ containing $R = \sum_{u=2}^{U} \mathbb{I}[y_u = y_{u-1}]$ adjacent repeated characters, a valid alignment exists if and only if $T \ge T_{\min}(\mathbf{y}) = U + R$ (each duplicate pair demands at least one separating `<blank>` frame). Excessive encoder subsampling causing $T < U + R$ empties the valid path set and drives CTC loss to $+\infty$.

<a name="sec-6-2-2"></a>

### 6.2.2 Extended State Track, Log-Domain Forward-Backward Recursion, and Exact Logit Gradients

Enumerating all $V^T$ frame paths is intractable. CTC avoids enumeration by inserting `<blank>` before, after, and between every target token in $\mathbf{y} = (y_1, \dots, y_U)$, forming an **extended state track** of length $S = 2U + 1$: $\mathbf{y}' = [\varnothing, y_1, \varnothing, y_2, \varnothing, \dots, y_U, \varnothing]$ (0-based `0..S-1` in code; 1-based $s \in \{1, \dots, S\}$ in equations). Advancing one frame permits at most three monotonic transitions:

- **Stay** ($s \to s$): extend the current phoneme or keep emitting `<blank>`.
- **Step by one** ($s-1 \to s$): enter the next real token from blank, or exit to blank.
- **Skip blank by two** ($s-2 \to s$): **valid only when $s \ge 3$, state $s$ is non-blank ($y'_s \ne \varnothing$), and $y'_s \ne y'_{s-2}$**—when two consecutive target characters match (as in `"book"`), the two-step skip is blocked, forcing the path through the intervening `<blank>`.

![Figure 6-SVG-1: Valid and forbidden transitions on the CTC extended state track](../figures_en/svg/svg_ch04_ctc_trellis_rules.svg)

*Figure 6-SVG-1 maps the three transition types on the CTC extended track, marking forbidden two-step skips across `<blank>` or repeated characters to enforce $\mathcal{B}(\boldsymbol{\pi})$ topologically.*

To prevent floating-point underflow across long utterances, dynamic programming runs strictly in log space via `logsumexp`. Let $\ell_{t,k} = \ln P_{t,k} = \ln \operatorname{Softmax}(\mathbf{z}_t)_k$ be the log-probability of symbol $k$ at frame $t$. Define the **emission-inclusive** log forward variable $\alpha_t(s)$ (sum over valid prefixes up to frame $t$ ending at state $s$) and the **emission-exclusive** log backward variable $\beta_t(s)$ (sum over valid suffixes from frame $t+1$ through $T$ starting after state $s$):

$$
\begin{aligned}
\alpha_1(1) &= \ell_{1, \varnothing}, \qquad \alpha_1(2) = \ell_{1, y_1}, \qquad \alpha_1(s) = -\infty \;\; (s \ge 3), \\
\alpha_t(s) &= \ell_{t, y'_s} + \mathrm{logsumexp}_{r \in \mathcal{N}_{\mathrm{fwd}}(s)}\!\bigl(\alpha_{t-1}(r)\bigr), \qquad
\ln Z = \ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) = \mathrm{logsumexp}\!\bigl(\alpha_T(S-1),\; \alpha_T(S)\bigr), \\
\beta_T(S) &= 0, \qquad \beta_T(S-1) = 0, \qquad \beta_T(s) = -\infty \;\; (s \le S-2), \\
\beta_t(s) &= \mathrm{logsumexp}_{r \in \mathcal{N}_{\mathrm{bwd}}(s)}\!\bigl(\beta_{t+1}(r) + \ell_{t+1, y'_r}\bigr)
\end{aligned} \tag{6-2}
$$

> **Symbol Glossary**: Here, $\mathcal{N}_{\mathrm{fwd}}(s)$ holds legal predecessors of state $s$ (`{s, s-1, s-2}` when skipping is legal, otherwise `{s, s-1}` clipped to `{1..S}`), and $\mathcal{N}_{\mathrm{bwd}}(s)$ holds legal successors symmetrically. Because $\alpha_t(s)$ includes the frame-$t$ emission $\ell_{t, y'_s}$ while $\beta_t(s)$ excludes it, their sum $\alpha_t(s) + \beta_t(s)$ covers every full path through $(t, s)$ without double-counting.

State occupancy posterior is therefore $\gamma_t^{\mathrm{state}}(s) = \exp\bigl(\alpha_t(s) + \beta_t(s) - \ln Z\bigr)$, and summing over all states mapped to token $k$ yields frame symbol posterior $\gamma_{t,k}$. Differentiating $\mathcal{L}_{\mathrm{CTC}} = -\ln Z$ with respect to raw logit $z_{t,k}$ via $\partial \ln Z / \partial \ell_{t,k} = \gamma_{t,k}$, the Softmax Jacobian $\partial \ell_{t,j} / \partial z_{t,k} = \delta_{jk} - P_{t,k}$, and $\sum_j \gamma_{t,j} = 1$ yields the remarkably clean **analytical gradient**:

$$
\gamma_{t, k} = \sum_{s:\, y'_s = k} \exp\!\bigl(\alpha_t(s) + \beta_t(s) - \ln Z\bigr), \qquad
\frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{t, k}} = -\sum_{j=1}^{V} \gamma_{t,j}\bigl(\delta_{jk} - P_{t,k}\bigr) = P_{t, k} - \gamma_{t, k} \tag{6-3}
$$

> **Symbol Glossary**: Here, $P_{t,k} = \operatorname{Softmax}(\mathbf{z}_t)_k$ is the model's current prediction at frame $t$, and $\gamma_{t,k}$ is the dynamic-programming soft alignment target ($\sum_{k=1}^V \gamma_{t,k} = 1$). The gradient mirrors ordinary cross-entropy: **predicted probability minus soft alignment occupancy**, pushing predictions down when too high and up when too low.

<a name="sec-6-2-3"></a>

### 6.2.3 Worked 3-Frame Hand Calculation and Peaky Behavior (Kernel `G09`)

Walk through `codes/kernels/g09_ctc_forward_backward.py::run_demo` by hand. Set $T = 3$ frames (0-based $t \in \{0, 1, 2\}$), vocabulary $V = 2$ (`0: <blank>`, `1: 'a'`), and all-zero logits so $P_{t, \varnothing} = P_{t, \mathrm{a}} = \mathbf{0.5}$ uniformly. For target $\mathbf{y} = [\mathrm{a}]$, the extended track is $\mathbf{y}' = [\varnothing, \mathrm{a}, \varnothing]$ ($S = 3$):

1. **Exact Marginal Likelihood $Z$**: Across $2^3 = 8$ equally probable paths (each $0.5^3 = 1/8$), only two fail to collapse to `[a]`: `(_, _, _)` gives `[]` and `(a, _, a)` gives `[a, a]`. All **`6` remaining paths** are valid: `(_, _, a)`, `(_, a, _)`, `(a, _, _)`, `(_, a, a)`, `(a, a, _)`, and `(a, a, a)`. Thus **$Z = 6/8 = 3/4 = \mathbf{0.75}$** and $\mathcal{L}_{\mathrm{CTC}} = -\ln(3/4) \approx \mathbf{0.2877}$.
2. **Frame Posteriors $\gamma_{t, \mathrm{a}}$ and Gradients**: Count how many of those `6` valid paths emit `'a'` at each frame:
    - **Frame $t = 0$**: `3` valid paths emit `'a'` (`(a, _, _)`, `(a, a, _)`, `(a, a, a)`), so $\gamma_0(\mathrm{a}) = 3/6 = \mathbf{1/2}$ and gradient $P_0(\mathrm{a}) - \gamma_0(\mathrm{a}) = \mathbf{0}$.
    - **Frame $t = 1$**: **`4` valid paths** emit `'a'` (`(_, a, _)`, `(_, a, a)`, `(a, a, _)`, `(a, a, a)`), giving **$\gamma_1(\mathrm{a}) = 4/6 = \mathbf{2/3} \approx 0.6667$** ($\gamma_1(\varnothing) = 1/3$) and exact gradient **$1/2 - 2/3 = \mathbf{-1/6} \approx -0.1667$** (`+1/6` on blank).
    - **Frame $t = 2$**: Symmetric to $t = 0$, with `3` paths giving $\gamma_2(\mathrm{a}) = \mathbf{1/2}$ and gradient **`0`**.

Translating Eq. `(6-2)` into 0-based linear probabilities ($\tilde{\alpha}_t(s) = e^{\alpha_t(s)}$, $\tilde{\beta}_t(s) = e^{\beta_t(s)}$) verifies every cell of the $3 \times 3$ dynamic-programming table:

| Extended State $s$ | $t=0$ ($\tilde{\alpha} \;/\; \tilde{\beta} \;\to\; \gamma^{\mathrm{state}}$) | $t=1$ ($\tilde{\alpha} \;/\; \tilde{\beta} \;\to\; \gamma^{\mathrm{state}}$) | $t=2$ ($\tilde{\alpha} \;/\; \tilde{\beta} \;\to\; \gamma^{\mathrm{state}}$) |
|---|---|---|---|
| $s=0\ (\varnothing)$ | $1/2 \;/\; 3/4 \;\to\; \mathbf{1/2}$ | $1/4 \;/\; 1/2 \;\to\; \mathbf{1/6}$ | $1/8 \;/\; 0 \;\to\; \mathbf{0}$ |
| $s=1\ (\mathrm{a})$ | $1/2 \;/\; 3/4 \;\to\; \mathbf{1/2}$ | $1/2 \;/\; 1 \;\to\; \mathbf{2/3}$ | $3/8 \;/\; 1 \;\to\; \mathbf{1/2}$ |
| $s=2\ (\varnothing)$ | $0 \;/\; 1/4 \;\to\; \mathbf{0}$ | $1/4 \;/\; 1/2 \;\to\; \mathbf{1/6}$ | $3/8 \;/\; 1 \;\to\; \mathbf{1/2}$ |

At $t = 2$, summing the two legal end states ($s=1, 2$) yields $Z = 3/8 + 3/8 = \mathbf{3/4}$. At $t = 1$, adding both blank states ($s=0, 2$) yields $\gamma_1(\varnothing) = 1/6 + 1/6 = \mathbf{1/3}$ alongside $\gamma_1(\mathrm{a}) = \mathbf{2/3}$, matching `g09_ctc_forward_backward.py` to float64 machine precision ($< 10^{-12}$).

Notice what this tiny calculation uncovers: **even with three completely identical uniform frames, CTC puts 100% of its positive push (`-1/6`) onto the single center frame $t = 1$ while leaving both edge frames at zero gradient**. Over full training, this self-reinforcing dynamic creates CTC's famous **Peaky Behavior**: converged models emit near-`1.0` `<blank>` on almost every frame and fire razor-sharp single-frame spikes for each character.

Peaky behavior cuts both ways. Decoders can skip high-confidence `<blank>` frames for huge speedups, yet **CTC spike timestamps must never be treated as physical phoneme start/end times** (spikes often lag onset by tens of milliseconds, so precise word alignment needs a dedicated forced aligner). Moreover, CTC's conditional independence assumption across frames leaves it without an explicit language model, making it prone to homophone errors. Run `.venv/bin/python codes/kernels/g09_ctc_forward_backward.py` or `.venv/bin/python scripts/omni_lab.py toy 04` to inspect these failure modes live.

---

<a name="sec-6-3"></a>

## 6.3 `G10` CTC Prefix Beam Search and `G11` External LM Shallow Fusion with ILME

During training, CTC sums probability mass across all equivalent paths. Taking naive **frame-wise greedy decoding** (`argmax` per frame then collapse) at inference swaps the marginal sum for a single best path, frequently dropping words or outputting empty strings. This section derives exact path-merging **CTC Prefix Beam Search (`G10`)** and resolves the prior clash in external language-model fusion via **ILME (`G11`)**.

<a name="sec-6-3-1"></a>

### 6.3.1 `G10` Dual-Track Prefix Beam Search and the 2-Frame Greedy Collapse Counterexample

Inspect the classic **2-frame counterexample** built into `codes/kernels/g10_ctc_prefix_beam.py::run_demo`. Over $T = 2$ frames and vocabulary `{"<blank>", "a", "b"}`, both frames emit `[0.50, 0.40, 0.10]`:

- **Greedy Decoding**: Picks `<blank>` (`0.50`) on each frame to form `(<blank>, <blank>)` with single-path probability $0.50 \times 0.50 = \mathbf{0.25}$, wrongly outputting an **empty string `""`**.
- **Exact Marginal Sum**: Three valid paths collapse to `"a"`—`(<blank>, a)` (`0.20`), `(a, <blank>)` (`0.20`), and `(a, a)` (`0.16`)—summing to **`0.56`**, more than double the empty-string probability `0.25`.

Standard text beam search fails on CTC because one collapsed prefix $\ell$ (like `"a"`) can end step $t-1$ in two distinct tail states: ending in `<blank>` (`a, <blank>`) versus ending in non-blank `'a'` (`<blank>, a` or `a, a`). When frame $t$ emits `'a'` again, **the blank-ended track must extend to `"aa"`, whereas the non-blank track must merge back into `"a"`**.

**CTC Prefix Beam Search (Hannun et al., 2014)** therefore tracks two probabilities per candidate prefix $\ell$: blank-ending $P_{\mathrm{b}}(\ell, t)$ and non-blank-ending $P_{\mathrm{nb}}(\ell, t)$, with total acoustic probability $P_{\mathrm{tot}}(\ell, t) = P_{\mathrm{b}}(\ell, t) + P_{\mathrm{nb}}(\ell, t)$ (accumulated via `logaddexp` in log space). At frame $t$, every beam entry $\ell$ (final token $\ell_{\mathrm{end}}$) updates cleanly along three branches:

$$
\begin{aligned}
P_{\mathrm{b}}(\ell, t) &\mathrel{+}= P_{\mathrm{tot}}(\ell, t-1)\, P_{t, \varnothing}, \\
P_{\mathrm{nb}}(\ell, t) &\mathrel{+}= P_{\mathrm{nb}}(\ell, t-1)\, P_{t, \ell_{\mathrm{end}}} \quad (\ell \ne \varepsilon), \\
P_{\mathrm{nb}}(\ell \oplus c, t) &\mathrel{+}= \begin{cases}
P_{\mathrm{b}}(\ell, t-1)\, P_{t, c}, & c = \ell_{\mathrm{end}}, \\
P_{\mathrm{tot}}(\ell, t-1)\, P_{t, c}, & c \ne \ell_{\mathrm{end}}
\end{cases}
\end{aligned} \tag{6-4}
$$

> **Symbol Glossary**: Here, $\varepsilon$ is the empty prefix ($P_{\mathrm{b}}(\varepsilon, 0) = 1,\; P_{\mathrm{nb}}(\varepsilon, 0) = 0$), $\ell \oplus c$ appends non-blank token $c$, and $\mathrel{+}=$ adds probabilities whenever distinct predecessors reach the same prefix and tail state. When attaching an external LM score $\ln P_{\mathrm{LM}}(\ell)$ and length bonus $\beta_{\mathrm{len}}|\ell|$, **combined score $S(\ell, t) = \ln P_{\mathrm{tot}}(\ell, t) + \alpha_{\mathrm{lm}}\ln P_{\mathrm{LM}}(\ell) + \beta_{\mathrm{len}}|\ell|$ must only rank and prune Top-$B$ beams—never write it back into `(log_p_blank, log_p_non_blank)`**, or the LM score compounds repeatedly at every frame and explodes.

Tracing Eq. `(6-4)` on `[0.50, 0.40, 0.10]`: at $t = 1$, `""` has $P_{\mathrm{b}} = 0.50$ and `"a"` has $P_{\mathrm{nb}} = 0.40$. At $t = 2$, `"a"` accumulates $P_{\mathrm{b}} = 0.40 \times 0.50 = 0.20$ and $P_{\mathrm{nb}} = 0.50 \times 0.40 + 0.40 \times 0.40 = 0.36$, totaling **`0.56`** exactly.

**3-Step Homophone Pruning Walkthrough (`B = 2`)**. Consider Mandarin homophones sharing the syllable `ta` (`he: 0.45`, `she: 0.40`, `collapse: 0.15`) at $t=1$, followed by `_: 0.80, he: 0.10, she: 0.10` at $t=2$, and `buys: 0.70, buries: 0.20, _: 0.10` at $t=3$, with a lightweight LM penalizing the nonsense pair `"collapse-buries"` by `0.1`:

```text
t=1 expand: "he"(0.45) | "she"(0.40) | "collapse"(0.15)
            --> B=2 prune: keep "he"(0.45), "she"(0.40); drop "collapse"
                |            |
t=2 absorb: "he":  P_b = 0.45*0.80 = 0.360, P_nb = 0.45*0.10 = 0.045 --> total 0.405
            "she": P_b = 0.40*0.80 = 0.320, P_nb = 0.40*0.10 = 0.040 --> total 0.360
                |            |
t=3 extend: "he buys"(0.2835) | "she buys"(0.2520) | "he buries"(0.0810)
            --> B=2 final: "he buys" / "she buys" win; rare "collapse" already pruned
```

This trace illustrates two practical rules: at $t=2$, both `"he,_"` and `"he,he"` merge cleanly into `"he"` without wasting beam slots; yet if noise pushes the true first character outside the Top-$B$ beam, no downstream LM can rescue it, so production Chinese streaming CTC typically runs with beam width $B \in [8, 16]$.

![Figure 105: 2D RNN-T lattice, TDT frame-skipping transitions, streaming stabilizer, and three-rule endpointer architecture](../figures_en/fig105_concept_rnnt_lattice_stabilizer.png)

*Figure 105 connects monotonic lattice decoding with a streaming anti-flicker stabilizer and three-rule endpointer into an end-to-end live captioning pipeline.*

<a name="sec-6-3-2"></a>

### 6.3.2 `G11` External LM Shallow Fusion and Internal Language Model Estimation (ILME)

In vertical domains like clinical notes, finance, or personal contact lists, general end-to-end ASR (especially RNN-T and AED with internal predictors) routinely mishears rare domain terms as common homophones. The standard fix is **Shallow Fusion**: adding an external target-domain LM score $\lambda_{\mathrm{ext}} \ln P_{\mathrm{ELM}}(\mathbf{y})$ during beam search.

In practice, shallow fusion often exhibits a frustrating deadlock: small weights fail to rescue domain terms, while larger weights corrupt ordinary sentences. Bayes' rule exposes why. An end-to-end ASR model outputs a posterior that already bakes in its source training corpus's **Internal Language Model (ILM)** prior: $P_{\mathrm{ASR}}(\mathbf{y} \mid \mathbf{X}) \propto P(\mathbf{X} \mid \mathbf{y})\, P_{\mathrm{ILM}}(\mathbf{y})$. Adding $\ln P_{\mathrm{ELM}}(\mathbf{y})$ directly forces the source prior and target prior to tug in opposite directions.

**Internal Language Model Estimation (ILME, Meng et al., 2021)** restores Bayesian consistency by subtracting the estimated source prior $\ln P_{\mathrm{ILM}}(\mathbf{y})$ first (approximating pure acoustic likelihood) before adding the target LM:

$$
\begin{aligned}
\ln P_{\mathrm{target}}(\mathbf{y} \mid \mathbf{X}) &\propto \underbrace{\ln P_{\mathrm{ASR}}(\mathbf{y} \mid \mathbf{X}) - \lambda_{\mathrm{ilm}} \ln P_{\mathrm{ILM}}(\mathbf{y})}_{\mathrm{approx.\ acoustic\ score}} + \lambda_{\mathrm{ext}} \ln P_{\mathrm{ELM}}(\mathbf{y}) + \beta_{\mathrm{len}}\,|\mathbf{y}|, \\
\ln P_{\mathrm{ILM}}(\mathbf{y}) &\approx \sum_{u=1}^{|\mathbf{y}|} \ln P_{\mathrm{dec}}\!\bigl(y_u \;\big|\; \mathbf{y}_{<u},\; \mathbf{h}_{\mathrm{enc}} = \mathbf{0}\bigr)
\end{aligned} \tag{6-5}
$$

> **Symbol Glossary**: Here, $\ln P_{\mathrm{ASR}}(\mathbf{y} \mid \mathbf{X})$ is the raw end-to-end ASR log-score, $\ln P_{\mathrm{ILM}}(\mathbf{y})$ is estimated by zeroing out the encoder output ($\mathbf{h}_{\mathrm{enc}} = \mathbf{0}$, implemented in `codes/kernels/g11_shallow_fusion_ilme.py::estimate_zero_encoder_ilm`) so only the predictor/decoder runs, $\lambda_{\mathrm{ilm}} \ge 0$ scales internal prior subtraction, $\lambda_{\mathrm{ext}} \ge 0$ scales external LM weight, and $\beta_{\mathrm{len}}$ adjusts length.

**Three-Regime Homophone Walkthrough and the Over-Subtraction Alarm**. Compare three equal-length hypotheses ($\beta_{\mathrm{len}} = 0$): `y1` is a frequent general-domain homophone, `y2` is the spoken target-domain term, and `y3` is a nonsensical hallucination string with terrible acoustic fit and tiny source ILM prior (`-10.0`):

| Hypothesis | $\ln P_{\mathrm{ASR}}$ | $\ln P_{\mathrm{ILM}}$ | $\ln P_{\mathrm{ELM}}$ | Regime 1: Shallow (`0.0 / 0.5`) | Regime 2: Balanced ILME (`0.5 / 0.5`) | Regime 3: Over-Subtract (`1.0 / 0.5`) |
|---|---:|---:|---:|---:|---:|---:|
| **`y1` Common Word** | `-1.5` | `-1.0` | `-5.0` | **`-4.0`** (tie) | `-3.5` | `-3.0` |
| **`y2` Target Term** | `-3.5` | `-5.0` | `-1.0` | **`-4.0`** (tie) | **`-1.5`** (**winner**) | `+1.0` |
| **`y3` Rare Hallucination** | `-5.0` | `-10.0` | `-4.0` | `-7.0` | `-2.0` | **`+3.0`** (**alarm**) |

Inspect all three regimes carefully:

- **Regime 1 (Pure Shallow Fusion, $\lambda_{\mathrm{ilm}} = 0.0, \lambda_{\mathrm{ext}} = 0.5$)**: Both `y1` (`-1.5 - 2.5 = -4.0`) and `y2` (`-3.5 - 0.5 = -4.0`) tie dead even because `y1` enjoys a hidden `2.0`-point source-prior subsidy.
- **Regime 2 (Balanced ILME, $\lambda_{\mathrm{ilm}} = 0.5, \lambda_{\mathrm{ext}} = 0.5$)**: Removing source bias drops `y1` to `-3.5` and lifts `y2` to **`-1.5`**, winning cleanly by `2.0` points while `y3` stays buried at `-2.0`.
- **Regime 3 (Over-Subtraction Failure, $\lambda_{\mathrm{ilm}} = 1.0, \lambda_{\mathrm{ext}} = 0.5$)**: Whenever $\lambda_{\mathrm{ilm}} > \lambda_{\mathrm{ext}}$, the net prior weight turns negative (`-0.5`), **rewarding absurd low-prior gibberish**. The `-1.0 × (-10.0) = +10.0` bonus launches `y3` to **`+3.0`**, overtaking `y2` (`+1.0`).

Accordingly, `codes/kernels/g11_shallow_fusion_ilme.py::check_over_subtraction_alarm` enforces **`lam_ilm > lam_ext`** as a hard safety alarm (triggered in its built-in medical demo at `lam_ilm=0.8 > lam_ext=0.2` via `OVER_SUBTRACTION_ALARM`). Production tuning typically keeps $\lambda_{\mathrm{ilm}} \in [0.2, 0.5]$ and strictly obeys $\lambda_{\mathrm{ilm}} \le \lambda_{\mathrm{ext}}$.

![Figure 28: Streaming partial-result stabilizer flicker-vs-lag trade-off and noisy ASR confidence calibration reliability curve](../figures_en/fig28_ch05_post_asr_stabilizer.png)

*Figure 28 shows how a streaming Longest-Common-Prefix stabilizer cuts caption flicker from `24.3%` to `3.0%` at minimal lag (left), while temperature scaling slashes noisy ASR expected calibration error (`ECE = 0.110`) by `13×` before downstream rescoring or agent tool calls (right).*

---

<a name="sec-6-4"></a>

## 6.4 `G12` RNN-T 4D Joiner, Pruned RNN-T (`S=5`), and TDT Frame-Skipping Decoding

Despite CTC's speed, conditional independence and the hard $U \le T$ length constraint limit its accuracy on dense subword vocabularies. Real-time edge ASR (on-device dictation, automotive voice, live meeting captions) relies instead on the **Transducer family**, which couples an acoustic encoder and autoregressive predictor across a 2D $(t, u)$ lattice—evolving from **RNN-T** to **Pruned RNN-T** and frame-skipping **TDT**.

<a name="sec-6-4-1"></a>

### 6.4.1 RNN-T 2D Forward Lattice, Probability Flow Conservation, and the 4D Joiner Memory Wall

An **RNN-Transducer (RNN-T, `arXiv:1211.3711`)** consists of three parts: a **Transcription Network (Encoder)** emitting $\mathbf{h}_t$ ($t = 1, \dots, T$), a lightweight **Prediction Network (Predictor)** tracking previously emitted non-blank tokens in state $\mathbf{g}_u$ ($u = 0, \dots, U$), and a **Joint Network (Joiner)** that broadcasts and adds $\mathbf{h}_t$ and $\mathbf{g}_u$, applies a nonlinearity, and projects to the augmented vocabulary (including `<blank>`).

![Figure 6-SVG-2: Side-by-side comparison of 1D CTC path collapse, 2D RNN-T lattice flow, and TDT diagonal frame-skipping](../figures_en/svg/svg_v3_v1_07_ctc_rnnt_tdt_lattice.svg)

*Figure 6-SVG-2 contrasts 1D CTC collapse, 2D RNN-T horizontal-blank/vertical-label transitions, and TDT diagonal skips that jump across steady frames.*

![Figure 6-SVG-3: Detailed ASR alignment geometry evolution across 1D CTC blank separation, 2D RNN-T orthogonal steps, and TDT diagonal frame skips](../figures_en/svg/svg_ch04_ctc_rnnt_grid.svg)

*Figure 6-SVG-3 traces concrete paths across all three topologies. The left panel contrasts valid blank-separated `"book"` against collapsed `"bok"` under 1D CTC ($T$ steps), while the center panel shows 2D RNN-T restricted to single horizontal blank or vertical label moves ($T + U$ steps). The right panel shows TDT jointly predicting duration $d$ to leap diagonally across steady vowels and silence, cutting the same alignment from 7 steps down to 3.*

On the 2D $(t, u)$ grid starting at $(1, 0)$, moving right emits `<blank>` and advances time ($t \to t+1$, probability $\varnothing(t, u)$), while moving up emits target token $y_{u+1}$ on the same frame ($u \to u+1$, probability $y(t, u)$). Multiple upward steps per frame lift CTC's $U \le T$ restriction completely. Unlike CTC, **RNN-T's forward variable $\alpha(t, u)$ measures probability arriving at node $(t, u)$ before emitting from it**, so reaching $(T, U)$ still requires one final exit blank $\varnothing(T, U)$:

$$
\begin{aligned}
\mathbf{z}_{t, u} &= \mathbf{W}_{\mathrm{out}}\,\phi\!\bigl(\mathbf{W}_{\mathrm{enc}}\mathbf{h}_t + \mathbf{W}_{\mathrm{pred}}\mathbf{g}_u + \mathbf{b}\bigr), \qquad
P(k \mid t, u) = \operatorname{Softmax}(\mathbf{z}_{t, u})_k, \\
\alpha(t, u) &= \alpha(t-1, u)\,\varnothing(t-1, u) + \alpha(t, u-1)\,y(t, u-1), \qquad \alpha(1, 0) = 1, \\
P_{\mathrm{RNN\text{-}T}}(\mathbf{y} \mid \mathbf{X}) &= \alpha(T, U)\,\varnothing(T, U), \qquad
1 = P_{\mathrm{RNN\text{-}T}} + \underbrace{\sum_{u=0}^{U-1}\alpha(T, u)\,\varnothing(T, u)}_{P_{\mathrm{incomp}}} + \underbrace{\sum_{t=1}^{T}\sum_{u=0}^{U}\alpha(t, u)\,r_{\mathrm{leak}}(t, u)}_{P_{\mathrm{leak}}}
\end{aligned} \tag{6-6}
$$

> **Symbol Glossary and Quick $2 \times 2$ Flow Conservation Check**: Here, $\phi$ is $\tanh$ or ReLU, out-of-bounds $\alpha$ terms are `0`, and the last equation is the **lattice probability-flow conservation law** checked by `codes/kernels/g12_pruned_rnnt_tdt.py::rnnt_forward_lattice`. Incomplete exit flow $P_{\mathrm{incomp}}$ exits the final frame before finishing all targets, while off-track leakage $P_{\mathrm{leak}}$ emits wrong symbols ($r_{\mathrm{leak}}(t, u) = 1 - \varnothing(t, u) - y(t, u)$, or $1 - \varnothing(t, U)$ at $u = U$).
>
> Check a $T = 2, U = 1$ grid with exact edge probabilities:
>
> ```text
> u=1 ("a") :  (1,1) [a=0.6] -- blank: 0.5 --> (2,1) [a=0.5] -- exit blank: 0.8 --> target 0.40
>                 ^  (leak 0.5)                   ^  (leak 0.2)
>               a: 0.6                          a: 0.5
>                 |                               |
> u=0 ("")  :  (1,0) [a=1.0] -- blank: 0.4 --> (2,0) [a=0.4] -- incomp blank: 0.2 --> 0.08
>                    (leak 0.0)                      (leak 0.3)
>                 t=1 (Frame 1)                   t=2 (Frame 2)
> ```
>
> Adding all three outflows: completed target $P_{\mathrm{RNN\text{-}T}} = (0.6 \times 0.5 + 0.4 \times 0.5) \times 0.8 = \mathbf{0.40}$; incomplete exit $P_{\mathrm{incomp}} = 0.4 \times 0.2 = \mathbf{0.08}$; leakage $P_{\mathrm{leak}} = 1.0(0) + 0.6(0.5) + 0.4(0.3) + 0.5(0.2) = \mathbf{0.52}$. Sum: $0.40 + 0.08 + 0.52 = \mathbf{1.00}$ exactly. At inference, always cap vertical emissions per frame (e.g., `max_symbols_per_step = 5`) to prevent infinite emission loops on noise.

**Exact Binary `GiB` Accounting for the 4D Joiner Memory Wall**. Inference evaluates only one grid cell $(t, u)$ at a time, making streaming RNN-T tiny. **Training**, however, must materialize a **4D Logit Tensor** of shape `(B, T, U + 1, V)` to compute exact loss and gradients in parallel (`1 GiB = 1024^3 = 1,073,741,824 B`, FP32 `4 B` per element):

- **Typical English Subword Setup** ($B = 32, T = 300, U = 60 \Rightarrow U+1 = 61, V = 1{,}024$):
  - Total elements $= 32 \times 300 \times 61 \times 1{,}024 = \mathbf{599{,}654{,}400}$.
  - Forward 4D logits alone consume $599{,}654{,}400 \times 4 / 1024^3 \approx \mathbf{2.23\ \mathrm{GiB}}$.
  - Including backward Log-Softmax activations and gradients (`>= 3×`), one linear Joiner layer blows past **`> 6.70 GiB`**.
- **Chinese / Multilingual 5,000-Token Setup** (same batch, $V = 5{,}000$):
  - Forward logits surge to $32 \times 300 \times 61 \times 5{,}000 \times 4 / 1024^3 \approx \mathbf{10.91\ \mathrm{GiB}}$, pushing peak training memory above **`32.7 GiB`** for the Joiner alone and crashing even high-memory GPUs.

<a name="sec-6-4-2"></a>

### 6.4.2 Pruned RNN-T (`S = 5`): Pruning 95% Zero-Probability Space for a `12.2×` Memory Cut

The breakthrough sits plainly visible in paper figure **PF-26** below. Plotting alignment posteriors across a real $300 \times 61$ lattice reveals extreme sparsity: **over `95%` of cells carry near-zero probability (deep purple); virtually all probability mass hugs a narrow diagonal ribbon less than `5` tokens wide at every frame.**

![Figure PF-26: Original Pruned RNN-T 2D (t, u) alignment posterior heatmaps showing extreme diagonal sparsity](../figures/papers/tier1/PF-26.png)

*Figure PF-26 (adapted from Kuang et al., `arXiv:2206.13236`). Vertical axis is label step $u$; horizontal axis is frame $t$. Compared to diffuse early training `(a)`, converged posteriors `(b)` collapse tightly along a narrow diagonal band, justifying evaluating the full Joiner strictly inside a width-$S=5$ band.*

**Pruned RNN-T** (Kuang et al., `arXiv:2206.13236`, standard in k2 / icefall) exploits this sparsity with a **two-stage pruned training pass**:

1. **Lightweight Scout (`Simple Linear Joiner`)**: Project $\mathbf{h}_t$ and $\mathbf{g}_u$ separately to vocabulary size without a nonlinear hidden layer, broadcast-add to obtain rough transitions, and run cheap forward-backward to get coarse posteriors $\gamma_{\mathrm{simple}}(t, u) = \alpha_{\mathrm{simple}}(t, u)\,\beta_{\mathrm{simple}}(t, u)$.
2. **Monotonic Narrow Band (`S = 5`) Full Joiner**: At each frame $t$, find a monotonic non-decreasing starting offset $s_{\mathrm{begin}}[t]$ (covering start `(0, 0)`, end `(T-1, U)`, and adjacent-frame overlap) so the fixed width-**`S = 5`** window $[s_{\mathrm{begin}}[t],\; s_{\mathrm{begin}}[t] + S - 1]$ captures maximum posterior mass, then evaluate the full nonlinear Joiner strictly over `(B, T, S, V)`:

$$
s_{\mathrm{begin}}[t] = \arg\max_{s \in [0,\; U+1-S]} \sum_{u = s}^{s + S - 1} \gamma_{\mathrm{simple}}(t, u) \quad \text{s.t. } s_{\mathrm{begin}}[t-1] \le s_{\mathrm{begin}}[t], \qquad
\mathcal{L}_{\mathrm{pruned}} = \mathcal{L}_{\mathrm{RNN\text{-}T}}^{(\mathrm{band}\ S)} + \lambda_{\mathrm{sim}}\,\mathcal{L}_{\mathrm{simple}} \tag{6-7}
$$

> **Symbol Glossary and `12.2×` Memory Cut**: Here, $S$ is the per-frame label band width (default `S = 5`), and $\lambda_{\mathrm{sim}}$ (`0.5`) weights the auxiliary scout loss so it keeps tracking the diagonal. At $U + 1 = 61$, Joiner cells and memory plunge by $(U + 1) / S = 61 / 5 = \mathbf{12.2\times}$: forward memory falls from `2.23 GiB` to **`0.183 GiB`**, and at `V = 5,000` from `10.91 GiB` down to **`0.894 GiB`**, multiplying throughput with virtually zero WER loss.

One subtle topological invariant must hold: **adjacent bands must remain monotonic and overlapping**. Selecting each frame's peak window independently risks jumping by more than $S$ between $t-1$ and $t$, severing horizontal `<blank>` edges and zeroing total path likelihood. Kernels `compute_pruned_rnnt_bounds` and `pruned_rnnt_forward` in `codes/kernels/g12_pruned_rnnt_tdt.py` enforce monotonic connectivity and verify on a $T=10, U=7, S=5$ demo that cutting evaluated nodes from `80` to `50` (`62.5%` compute) preserves nearly all target posterior mass.

<a name="sec-6-4-3"></a>

### 6.4.3 TDT Frame-Skipping Decoding and Renormalizing `<blank>` Without `d = 0` Against Infinite Loops

Pruned RNN-T cures training memory, yet standard RNN-T still wastes inference cycles stepping frame by frame through hundreds of steady vowel and silence frames emitting `<blank>`.

**Token-and-Duration Transducer (TDT, Xu et al., `arXiv:2304.06795`)** splits the Joiner output into two conditionally independent heads: a **token head $P_{\mathrm{tok}}(v \mid t, u)$** and a **duration head $P_{\mathrm{dur}}(d \mid t, u)$** over skip steps $d \in \{0, 1, \dots, D_{\max}\}$ (typically $D_{\max} = 4$). Each step emits a token (or `<blank>`) and predicts how many frames to jump forward diagonally across steady acoustics.

TDT carries one strict mathematical prohibition: **whenever `<blank>` is emitted, duration $d = 0$ must be masked out and remaining durations $d \in \{1, \dots, D_{\max}\}$ renormalized.** Allowing `<blank>` with $d = 0$ leaves both time $t \leftarrow t + 0$ and text $u \leftarrow u + 0$ unchanged, locking greedy decoding in an instant infinite loop at `(t, u)`. Non-blank tokens may still pick $d = 0$ (emitting multiple subwords on one frame, guarded by `max_symbols_per_step`):

$$
\begin{aligned}
P_{\mathrm{dur}}^{(\varnothing)}(d \mid t, u) &= \frac{\mathbb{I}[d \ge 1]\, w_{\mathrm{dur}}(d \mid t, u)}{\sum_{d'=1}^{D_{\max}} w_{\mathrm{dur}}(d' \mid t, u)}, \qquad
P(v, d \mid t, u) = P_{\mathrm{tok}}(v \mid t, u)\cdot P_{\mathrm{dur}}^{(v)}(d \mid t, u), \\
\alpha_{\mathrm{TDT}}(t, u) &= \sum_{d=1}^{D_{\max}} \alpha_{\mathrm{TDT}}(t-d, u)\,P(\varnothing, d \mid t-d, u) + \sum_{d=0}^{D_{\max}} \alpha_{\mathrm{TDT}}(t-d, u-1)\,P(y_u, d \mid t-d, u-1)
\end{aligned} \tag{6-8}
$$

> **Symbol Glossary and Quick `[4, 3, 1]` Check (Kernel `G12`)**: Here, $w_{\mathrm{dur}}(d \mid t, u) > 0$ are unnormalized positive duration weights ($\exp(\text{logit}_d)$), termination lands at virtual node $\alpha_{\mathrm{TDT}}(T + 1, U)$, and fixing $D_{\max} = 1$ with $d = 0$ for non-blank and $d = 1$ for blank recovers standard RNN-T identically.
>
> Check `codes/kernels/g12_pruned_rnnt_tdt.py::tdt_duration_distribution` for $D_{\max} = 2$ and raw weights **`[4, 3, 1]`** (sum `8`):
>
> - **Non-blank token**: keeps $d = 0$, normalizing to **`[4/8, 3/8, 1/8] = [0.500, 0.375, 0.125]`** (argmax picks $d = 0$, staying to emit again).
> - **`<blank>` token**: zeros out $d = 0$ to `[0, 3, 1]` (sum `4`), renormalizing to **`[0, 3/4, 1/4] = [0.00, 0.75, 0.25]`** (argmax automatically shifts to **`d = 1`**, advancing time and blocking infinite loops).

On a `100`-frame, `16`-word clip, standard RNN-T runs `16 + 100 = 116` Joiner calls, while TDT ($D_{\max} = 4$) skips roughly `4` frames per word and strides across silence in `~33` steps—cutting over `70%` of Joiner work, accelerating decoding **`2×–5×`**, and producing word-level spans naturally.

![Figure 27: Streaming chunk latency-vs-WER trade-off and RNN-T vs. TDT Joiner step-count reduction](../figures_en/fig27_ch05_rnnt_streaming_latency.png)

*Figure 27 plots chunked streaming lookahead vs. accuracy on clean and far-field meetings (left) and quantifies TDT's ($D_{\max}=4$) sharp reduction in Joiner steps relative to standard RNN-T (right).*

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim04_ctc_rnnt_lattice.html?embed=1&amp;tab=rnnt&amp;lang=en" data-sim-title="Sim-04 Kernel Lab: CTC Path Collapse and RNN-T / TDT 2D Lattice Dynamic Programming">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Interactive Micro-Simulator: Sim-04 Kernel Lab — CTC Collapse and RNN-T / TDT 2D Lattice Skipping
      <span class="sim-embed-sub">Load on demand · Switch live between CTC collapse, RNN-T flow conservation, and TDT diagonal jumps; pair with omni_lab.py toy 04</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Simulator</button>
      <a href="../assets/readme/lab/sim04_ctc_rnnt_lattice.html?tab=rnnt&amp;lang=en" target="_blank" rel="noopener">Open in New Window</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a name="sec-6-5"></a>

## 6.5 AED, Hybrid CTC/AED, CIF, and `G13` Whisper 30 s Sliding-Window State Machine

Frame-synchronous CTC and 2D-lattice transducers excel at monotonic streaming and silence immunity, yet **Attention Encoder-Decoders (AED)** and **Encoder–Projector–LLM** pipelines still command unmatched semantic error correction under heavy accents, background noise, and multilingual code-switching. This section covers hybrid CTC/AED, non-autoregressive CIF, and kernel `G13`'s full dissection of Whisper's production 30-second sliding-window seek engine.

<a name="sec-6-5-1"></a>

### 6.5.1 Hybrid CTC/AED Joint Scoring, CIF Soft Alignment, and Streaming Chunk Backbones

Pure AED (such as vanilla Listen-Attend-Spell or unguarded Whisper) suffers one structural vulnerability: **no hard monotonic time guardrail**. Cross-attention can jump backward freely; across `> 10 s` of ambient noise or music, the decoder loses acoustic grounding and degenerates into a text-only LM looping frequent training boilerplate (such as *"Thank you for watching"* or *"Subtitles by ..."*).

![Figure 25: Same-protocol Chinese ASR CER comparison and VAD gating impact on long-silence hallucinations](../figures_en/fig25_ch05_ctc_vs_aed_wer.png)

*Figure 25 compares far-field Chinese meeting CER (left) and shows unguarded AED/LLM-ASR silence hallucination rates surging to `50%–80%` past `10 s` of silence, whereas VAD gating or monotonic CTC/RNN-T keeps hallucinations below `3%` (right).*

Production stacks (Watanabe et al., 2017; WeNet, ESPnet, Paraformer) get the best of both worlds through **Hybrid CTC/AED**: encoder output $\mathbf{H} = \mathrm{Enc}_\phi(\mathbf{X})$ feeds both a monotonic CTC head and an autoregressive AED head with weight $\lambda \in [0.2, 0.3]$ during training and rescoring:

$$
\mathcal{L}_{\mathrm{hybrid}} = \lambda\,\mathcal{L}_{\mathrm{CTC}}(\mathbf{H}, \mathbf{y}) + (1 - \lambda)\,\mathcal{L}_{\mathrm{AED}}(\mathbf{H}, \mathbf{y}), \qquad
S_{\mathrm{hybrid}}(\mathbf{y} \mid \mathbf{H}) = \lambda\ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{H}) + (1 - \lambda)\ln P_{\mathrm{AED}}(\mathbf{y} \mid \mathbf{H}) \tag{6-9}
$$

> **Symbol Glossary and Quick Anti-Loop Check**: Here, $\mathcal{L}_{\mathrm{AED}} = -\sum_{u=1}^U \ln P(y_u \mid \mathbf{y}_{<u}, \mathbf{H})$ is autoregressive cross-entropy. Suppose a looping hallucination achieves a higher AED log-score `-1.0` (vs. `-2.0` for the true transcript) by attending to the same audio repeatedly, but collapses to `-10.0` under monotonic CTC (vs. `-1.0` for the truth). At $\lambda = 0.3$, the true transcript scores $0.3(-1.0) + 0.7(-2.0) = \mathbf{-1.7}$, crushing the loop at $0.3(-10.0) + 0.7(-1.0) = \mathbf{-3.7}$.

For ultra-low-latency non-autoregressive dictation (such as Paraformer), **Continuous Integrate-and-Fire (CIF, `arXiv:1905.11235`)** offers monotonic soft alignment: each frame predicts weight $\alpha_t \in (0, 1)$ pouring into a cup of threshold $\beta_{\mathrm{cif}} = 1.0$. Whenever accumulated weight reaches `1.0`, the frame splits into $\alpha_{t,1}$ filling the cup to fire a token-level vector $\mathbf{c}_u$ in parallel and remainder $\alpha_{t,2}$ rolling into the next cup:

$$
\text{if } a + \alpha_t \ge \beta_{\mathrm{cif}}:\quad
\alpha_{t,1} = \beta_{\mathrm{cif}} - a, \quad \alpha_{t,2} = \alpha_t - \alpha_{t,1}, \quad
\mathbf{c}_u = \frac{1}{\beta_{\mathrm{cif}}}\bigl(\mathbf{c}_{\mathrm{acc}} + \alpha_{t,1}\mathbf{h}_t\bigr), \quad
a \leftarrow \alpha_{t,2}, \quad \mathbf{c}_{\mathrm{acc}} \leftarrow \alpha_{t,2}\mathbf{h}_t \tag{6-10}
$$

> **Symbol Glossary and Quick 5-Frame Cup Check**: Here, $a$ and $\mathbf{c}_{\mathrm{acc}}$ track accumulated weight and features (starting at `0`), conserving $\tilde{U}\beta_{\mathrm{cif}} + a_{\mathrm{rem}} = \sum_{t=1}^T \alpha_t$. Scaling threshold `1.0` by `10×` to `10` with weights `[4, 4, 5, 4, 3]` (sum `20`): frames 1–2 reach `8`; frame 3 adds `5` to hit **`13 ≥ 10`**, firing token 1 with `2` and carrying `3`; frame 4 reaches `7`, and frame 5 adds `3` to hit `10` exactly, firing token 2 with zero remainder (`2` tokens total). Always pair CIF with front-end VAD so tiny positive bias during long silence cannot accumulate into ghost characters.

To stream these encoders cleanly, modern stacks replace bidirectional Conformer (`arXiv:2005.08100`) with `8×`-subsampled **FastConformer** (`arXiv:2305.05084`), maintaining high throughput at `12.5` frames per second.

Across streaming chunks, encoders persist convolutional and attention caches—as in **Stateful Conformer** (`arXiv:2312.17279`) and simulated-future-context **CUSIDE** (`arXiv:2203.16758`)—locking first-token latency to a single ~100 ms chunk without recomputing history. Live decoders also embed an explicit **Three-Rule Endpointer**, committing `[final]` whenever any of three conditions fires ($\vee$):

$$
\mathrm{End}(s_{\mathrm{trail}}, h_{\mathrm{sp}}, d_{\mathrm{utt}}) =
\mathbb{I}\!\bigl[d_{\mathrm{utt}} \ge D_{\mathrm{ep},3}\bigr] \;\vee\;
\mathbb{I}\!\bigl[\neg h_{\mathrm{sp}} \wedge s_{\mathrm{trail}} \ge D_{\mathrm{ep},1}\bigr] \;\vee\;
\mathbb{I}\!\bigl[h_{\mathrm{sp}} \wedge s_{\mathrm{trail}} \ge D_{\mathrm{ep},2}\bigr] \tag{6-11}
$$

> **Symbol Glossary and Threshold Roles**: Here, $s_{\mathrm{trail}}$ is trailing silence duration, $h_{\mathrm{sp}}$ flags whether at least one real token has been emitted, and $d_{\mathrm{utt}}$ is elapsed utterance duration. Typical production settings pick Rule 1 ($D_{\mathrm{ep},1} = 1.80\ \mathrm{s}$ pre-speech silence) to abort false wakeups, Rule 2 ($D_{\mathrm{ep},2} = 0.45\ \mathrm{s}$ post-speech silence) to tolerate `0.30 s` mid-sentence breaths while finalizing promptly, and Rule 3 ($D_{\mathrm{ep},3} = 12.0\ \mathrm{s}$ max utterance) to bound chunk caches during monologues.

![Figure 104: End-to-end Encoder-Adaptor-LLM ASR pipeline showing 5-second tensor compression, three adapters, and hotword ITN](../figures_en/fig104_concept_llm_asr_pipeline.png)

*Figure 104 traces `5 s` of `16 kHz` speech (`80,000` samples) through VAD, Mel spectrogram, encoder, and projector down to `63` LLM tokens paired with auxiliary CTC timestamps and post-ASR ITN.*

The **Encoder–Projector–LLM** paradigm (pioneered by **SLAM-ASR** `arXiv:2402.08846` and **Seed-ASR** `arXiv:2407.04675`) feeds `12.5 Hz` audio embeddings straight into an LLM prefix, leveraging world knowledge to fix rare homophones and thick accents.

Recent open-source work pushes streaming chunk alignment into LLMs via **SpeechLLM-XL** (`arXiv:2410.03752`) and **NIM4-ASR** (`arXiv:2604.18105`), while multilingual and Chinese dialect bases converge on Qwen3-ASR and FireRedASR2S (Table 6-2).

Post-ASR production defenses—including trie-based hotword biasing (**TCPGen** `arXiv:2109.00627`), silence-attention hallucination projection (`arXiv:2609.04561`), context-aware `DF-ASR ITN` distinguishing ranges like *"three to five people"* from dates, and verbatim clinical transcription—are covered in the text-hygiene and multi-speaker chapters that follow.

![Figure 6-ARCH-1: Architectural comparison across four open-source ASR generations (Whisper, Parakeet-TDT, Granite TurboCTC, and Qwen3-ASR)](../figures_en/svg/svg_arch_ch04_whisper_parakeet_qwen3asr.svg)

*Figure 6-ARCH-1 compares four flagship open-source ASR generations across data flow, frame-rate compression, and anti-hallucination guardrails—from 30 s autoregressive blocks to frame-skipping transducers, single-pass TurboCTC, and `12.5 Hz` LLM-ASR.*

<a name="sec-6-5-2"></a>

### 6.5.2 `G13` Whisper 30 s Sliding Timestamps, Seek State Machine, and Three-Gate Temperature Fallback

**Whisper** (`arXiv:2212.04356`) locks its encoder input to a **`30 s` Mel window** (`N_FRAMES = 3,000` frames at `100 Hz`, subsampled `2×` to `1,500` steps) and reserves discrete timestamp tokens `<|0.00|>` through `<|30.00|>` at `0.02 s` (`2`-frame) resolution. Transcribing hour-long meetings seamlessly without slicing sentences in half, looping forever, or letting one bad window poison the rest requires the **Seek State Machine + Three-Gate Temperature Fallback** modeled in kernel **`codes/kernels/g13_whisper_seek_window.py`**.

**Guardrail 1: Three Quality Gates and Temperature Ladder**. Each 30-second window starts at greedy decoding $T_{\mathrm{dec}} = 0.0$ and steps up the ladder $(0.0,\; 0.2,\; 0.4,\; 0.6,\; 0.8,\; 1.0)$ whenever any of three quality gates fires:

$$
\begin{aligned}
\mathrm{CR}(\text{text}) &= \frac{\operatorname{len}(\text{UTF-8}(\text{text}))}{\operatorname{len}(\text{zlib}(\text{UTF-8}(\text{text})))} > 2.4, \qquad
\mathrm{avg\_lp} = \frac{1}{L}\sum_{u=1}^{L} \ln P(y_u \mid \mathbf{y}_{<u}, \mathbf{H}) < -1.0, \qquad
p_{\mathrm{no\_speech}} > 0.6, \\
\text{Action} &= \begin{cases}
\text{skip-silence}, & p_{\mathrm{no\_speech}} > 0.6 \;\land\; \mathrm{avg\_lp} < -1.0, \\
\text{fallback-temp}, & \mathrm{CR} > 2.4 \;\lor\; \mathrm{avg\_lp} < -1.0, \\
\text{accept}, & \text{otherwise}
\end{cases}
\end{aligned} \tag{6-12}
$$

> **Symbol Glossary**: Here, $\mathrm{CR}$ is the `zlib` compression ratio (natural prose runs `1.0–1.8`; repetitive loops compress tightly and spike past `2.4`), $\mathrm{avg\_lp}$ is mean token log-probability (below `-1.0` means average confidence under $e^{-1} \approx 36.8\%$), and $p_{\mathrm{no\_speech}}$ is the first-step `<|nospeech|>` probability.

**Guardrail 2: Exact Trace of Three Production Stress Scenarios (Matching Kernel `G13`)**:

1. **Scenario A (42 s Half-Sentence Re-Alignment, `seek = 2650`)**: Consider a `42.0 s` recording (`4,200` frames). Window 1 (`seek = 0`, `0.00–30.00 s`) emits closed timestamped segments ending at `26.50 s`, followed by a single unclosed trailing timestamp `<|26.50|>` and a mid-sentence fragment cut off at `30.00 s`. Blindly advancing `seek += 3000` would shred that sentence. The seek machine spots the trailing single timestamp `26.50 s` (`26.50 × 100 = 2650` frames), discards the fragment, and advances to **`seek = 2650`** so Window 2 transcribes the remaining `15.50 s` (`2650 → 4200`) cleanly.
2. **Scenario B (12× Repetition Loop Triggering `CR` Fallback and Prompt Cut-Off)**: Suppose greedy decoding ($T_{\mathrm{dec}} = 0.0$) loops one phrase **12 times**. A `240`-byte looped string compressing to `40` bytes yields **`CR = 6.0 > 2.4`**; on `g13_whisper_seek_window.py`'s 12× English `"Thank you for watching. "` demo, `CR` spikes to **`7.78`**. Gate 1 triggers stepped temperature retries (`0.0 → 0.2 → 0.4 → 0.6`) to break out of the greedy cycle. Crucially, to **block context poisoning**, whenever fallback reaches $T_{\mathrm{dec}} \ge 0.5$ (or recovers from `CR > 2.4`), the state machine forces **`condition_on_previous_text = False`** for the next window so noisy sampled text never contaminates the remaining hour of audio.
3. **Scenario C (No Closed Segments and `<|0.00|>` Force-Advance Against $\Delta\mathrm{seek} = 0$ Deadlock)**: Under severe noise, a window may emit plain text without timestamps or one lone `<|0.00|>` with zero closed pairs, yielding $\Delta\mathrm{seek} = 0$. Without a guard, `while seek < total_frames` hangs forever at `seek = 0` burning GPU time. The state machine therefore forces a full-window advance $\Delta\mathrm{seek} = \min(3000,\; N_{\mathrm{total}} - \mathrm{seek})$ whenever no closed segment exists or $\Delta\mathrm{seek} \le 0$, guaranteeing `delta_seek > 0` strictly. For millisecond word boundaries, follow transcription with **WhisperX** (`arXiv:2303.00747`) or `Qwen3-ForcedAligner` (`arXiv:2601.21337`).

The table below logs exact outputs from `codes/kernels/g13_whisper_seek_window.py::run_demo` across all three scenarios:

| Stress Scenario | `seek_before` → `seek_after` | $\Delta\mathrm{seek}$ (frames) | Final Temp $T_{\mathrm{dec}}$ | Next-Window Prompt | Guardrail Mechanism |
|---|---|---:|---:|---|---|
| **Scenario A · 42 s Win 1** | `0` → **`2650`** | `2,650` | `0.0` | `True` (keep) | Rewinds to trailing single timestamp `<\|26.50\|>` |
| **Scenario A · 42 s Win 2** | `2650` → `4200` | `1,550` | `0.0` | `True` (finish) | Covers final `15.50 s` cleanly without split words |
| **Scenario B · 12× Loop** | 4 temp attempts | Per closed seg | **`0.6`** (fallback) | **`False` (cut)** | `CR = 7.78 > 2.4` raises temp and blocks context poisoning |
| **Scenario C · No Closed Seg** | `0` → **`3000`** | **`3,000`** (forced) | Per gates | Per gates | Blocks `<\|0.00\|>` $\Delta\mathrm{seek} = 0$ infinite loop |

<a name="sec-6-5-3"></a>

### 6.5.3 Four Recognition Paradigms and Locked-Benchmark Open-Source ASR Pillars

Tables 6-1 and 6-2 summarize all four end-to-end paradigms alongside flagship open-source ASR pillars under **strictly isolated benchmark and hardware protocols** (never mixing H200 9-Set scores with Legacy A100 8-Set scores):

**Table 6-1: Comparison of the Four End-to-End ASR Decoding Paradigms**

| Paradigm | Time Alignment | Length Limit and Built-In LM | Silence Hallucination Risk | Typical Throughput and Latency Role |
|---|---|---|---|---|
| **CTC** (`G09–G10`) | 1D frame-synchronous collapse | Requires $T \ge U + R$; frame-independent | Very low (`< 3%`) | Ultra-fast single-pass batch ASR and auxiliary alignment head |
| **RNN-T** (`G12`) | 2D $(t, u)$ monotonic lattice | No length cap; built-in predictor | Very low (cap symbols/frame) | Ultra-low-latency on-device streaming ASR |
| **TDT** (`G12`) | 2D lattice + duration skips $d$ | No length cap; `2–5×` fewer Joiner steps | Very low (ban `d=0` on blank) | High-throughput streaming/offline ASR with word timestamps |
| **AED / LLM-ASR** (`G13`) | Global cross-attn / prefix concat | No hard monotonic constraint; richest LM | High (needs VAD + 3 gates) | High-accuracy multilingual, dialect, and prompted transcription |

**Table 6-2: Open-Source ASR Flagship Pillars Under Locked Benchmark and Hardware Protocols**

| Open-Source Pillar (Params and Ref) | Engine Route | Locked WER / CER (% $\downarrow$) | Throughput $\mathrm{RTFx}$ | License and Typical Role |
|---|---|---|---|---|
| **Cohere Transcribe 2** (2B, `2612.19230`) | FastConformer + light AED | H200 9-Set: **4.97** (7-Set `4.39`) | $8{,}718\times$ (H200) | Apache-2.0; 14-language high-accuracy pillar |
| **Qwen3-ASR-1.7B** (`2601.21337`) | AuT 12.5 Hz + LLM | H200 9-Set: **6.15** (Dec 7-Set `5.75`; Mid-2026 7-Set `5.59`) | $836\times$ (H200) | Apache-2.0; 30 languages + 22 dialects contextual ASR |
| **Granite 5.0 TurboCTC** (470M, `2609.20104`) | Pyramid Conformer + CTC | H200 9-Set EN-v1: `7.41` | **$21{,}435\times$** (H200) | Apache-2.0; single-pass non-autoregressive speed leader |
| **Parakeet-TDT-0.6B v3** (`2509.14128`) | FastConformer + TDT | H200 9-Set: `6.95` (7-Set `6.38`; Legacy A100 8-Set `6.32`) | $14{,}320\times$ (H200) | CC-BY-4.0; 25 European languages frame-skipping streaming |
| **FireRedASR2S** (`2603.10420`) | Encoder + LLM + VAD/Punc | 4-Set Chinese avg CER: **2.89** | — | Apache-2.0; full-stack Mandarin + 19 Chinese dialects |
| **Whisper-large-v3** (1.55B, `2212.04356`) | 30 s fixed-window AED | Legacy A100 8-Set: `7.44` (H200 9-Set `8.24`) | **`145.5×`** (A100) | MIT; 99-language multilingual transcription baseline |
| **SenseVoice** (`2407.04051`) | Non-autoregressive SAN-M + CTC | 50+ languages multi-task (ASR/emotion/events) | `~70 ms / 10 s` (ms-class / utt) | Code **MIT** (FunASR weights license); fast multi-task baseline |

![Figure 26: Open-source ASR Legacy 8-Set accuracy ranking and accuracy-vs-throughput Pareto frontier](../figures_en/fig26_ch05_open_asr_frontier.png)

*Figure 26 plots the Legacy 8-Set A100 accuracy-throughput Pareto frontier (upper-right is better) while isolating newer H200 9-Set pillars in a separate gray callout box so distinct test suites are never mixed.*

---

<a name="sec-6-6"></a>

## 6.6 Failure-Boundary Summary, Chapter Exercises, and Further Reading

<a name="sec-6-6-1"></a>

### 6.6.1 Chapter Failure-Boundary Summary

| Mechanism (Kernel) | Falsifiable Failure Boundary | Engineering Remedy / Alternative |
|---|---|---|
| **CTC Min Frames and Spikes (`G09`)** | When $T < U + R$, valid alignments vanish and loss hits $+\infty$; single-frame spikes lag physical word edges | Keep subsampling low enough for $T \gg U + R$; use ForcedAligner for exact word boundaries |
| **CTC Greedy Decoding (`G10`)** | On 2-frame `[0.50, 0.40, 0.10]`, greedy emits `""` (`0.25`) instead of marginal `"a"` (`0.56`) | Use dual-track `(p_blank, p_non_blank)` prefix beam search; apply LM only during pruning |
| **Shallow Fusion and ILME (`G11`)** | Pure shallow fusion ties at `-4.0` under source bias; over-subtraction ($\lambda_{\mathrm{ilm}} > \lambda_{\mathrm{ext}}$) lets `y3` jump to `+3.0` | Enforce $\lambda_{\mathrm{ilm}} \le \lambda_{\mathrm{ext}}$ and keep `OVER_SUBTRACTION_ALARM` enabled |
| **4D RNN-T and TDT (`G12`)** | Full 4D Joiner eats `10.91 GiB` forward at `V=5,000`; unmasked `d=0` on TDT `<blank>` loops forever | Train with Pruned RNN-T (`S=5`, `12.2×` cut); zero `d=0` and renormalize on TDT `<blank>` |
| **Whisper 30 s Seek (`G13`)** | Blind `3,000`-frame steps cut sentences; missing closed segments deadlock at $\Delta\mathrm{seek}=0$; hot fallback poisons context | Rewind on trailing single timestamp, force-advance if $\Delta\mathrm{seek} \le 0$, cut prompt when $T_{\mathrm{dec}} \ge 0.5$ or `CR > 2.4` |
| **Unguarded AED / CIF** | Silence `> 10 s` drives AED hallucinations to `50%–80%`; positive CIF bias accumulates into ghost tokens | Gate front-end with neural VAD; add hybrid CTC/AED ($\lambda = 0.3$) and three-rule endpointing |

> **Handoff to [Chapter 7 · Flagship ASR Architectures and Frontier Evolution](07_flagship-asr-architectures.md)**: We have now built all five core streaming ASR mathematical engines—CTC collapse and dual-track prefix beam search, Bayesian ILME prior subtraction, Pruned RNN-T and TDT frame skipping, and Whisper's 30-second anti-loop seek machine. Next comes the systems question: how do flagship open-source models assemble these algorithms into production checkpoints? Chapter 7 dissects real architectures and `config.json` specs across Whisper, Parakeet-TDT, SenseVoice, Granite-5.0-TurboCTC, FireRedASR2S, Qwen3-ASR, and Voxtral-Realtime, before Chapters 8–9 tackle hotword biasing, forced alignment, text hygiene, simultaneous speech translation, speaker diarization, and target speaker extraction.

<a name="sec-6-6-2"></a>

### 6.6.2 Hands-On Exercises (E06-01 to E06-06)

1. <a id="q-e06-01"></a>**`[E06-01 · ★ Basic Calculation]` CTC Collapse, Minimum Frames, and 3-Frame Gradient Check (`G09`)**: Determine the minimum CTC frame count $T_{\min}$ for `"letter"`. Then modify `codes/kernels/g09_ctc_forward_backward.py` so `T = 3` frames emit `[0.6, 0.4]` over `{"<blank>", "a"}`; list all 6 valid paths by hand to compute $Z$, middle-frame posterior $\gamma_1(\mathrm{a})$, and exact gradient $\partial \mathcal{L}_{\mathrm{CTC}} / \partial z_{1, \mathrm{a}}$, matching the kernel to `< 1e-12`.
2. <a id="q-e06-02"></a>**`[E06-02 · ★ Basic Verification]` Dual-Track CTC Prefix Beam and LM Double-Counting Bug (`G10`)**: Trace `(p_blank, p_non_blank)` for `"a"` and `"aa"` over 3 frames in `codes/kernels/g10_ctc_prefix_beam.py`. Next, deliberately inject the external LM score into the acoustic recursion states rather than only into pruning, and explain the resulting distortion between short and long prefixes.
3. <a id="q-e06-03"></a>**`[E06-03 · ★★ Intermediate Derivation]` ILME Safety Window and Critical Over-Subtraction Threshold (`G11`)**: Using `y1 / y2 / y3` from §6.3.2 with fixed $\lambda_{\mathrm{ext}} = 0.5$, solve analytically for the minimum $\lambda_{\mathrm{ilm}}$ where target term `y2` beats `y1` and the critical threshold $\lambda_{\mathrm{ilm}}^*$ where hallucination `y3` overtakes `y2`. Verify the safe interval with `codes/kernels/g11_shallow_fusion_ilme.py::rescore_hypotheses`.
4. <a id="q-e06-04"></a>**`[E06-04 · ★★ Intermediate Accounting]` 4D RNN-T Memory, Pruned Connectivity, and TDT Renormalization (`G12`)**: Compute forward 4D Joiner memory in strict binary `GiB` for $B = 64, T = 400, U = 80, V = 4{,}096$ in BF16 (`2 B`) along with the `S = 5` Pruned RNN-T compression ratio. Then compute exact non-blank and `<blank>` skip distributions for TDT weights `[5, 2, 2, 1]` ($D_{\max} = 3$), and run `codes/kernels/g12_pruned_rnnt_tdt.py` to verify flow conservation error `< 1e-12`.
5. <a id="q-e06-05"></a>**`[E06-05 · ★★ Intermediate Verification]` Three-Scenario Whisper 30 s Seek Stress Test (`G13`)**: Call `codes/kernels/g13_whisper_seek_window.py::run_longform_seek_simulation` on a synthetic `75 s` recording with a `<|24.80|>` split in Window 1, a 10× repetition loop (`CR > 2.4`) in Window 2, and a noisy segment with no closed timestamps in Window 3. Record `seek_before`, `seek_after`, `selected_temperature`, and `condition_after` per window, confirming zero $\Delta\mathrm{seek} = 0$ deadlocks.
6. <a id="q-e06-06"></a>**`[E06-06 · ★★★ System Design]` Dual-Mode Real-Time Caption and Offline Bilingual ASR Architecture**: An online education platform needs live captions under `300 ms` first-token latency with zero silence hallucinations, plus 1-hour offline Chinese-English lecture transcripts with word-level timestamps. Using Tables 6-1 and 6-2 and the five core kernels, design both paths—specifying backbones, decoders, anti-hallucination guardrails, and evaluation protocols.

## Further Reading and Core References

1. **Hybrid ASR and CTC Foundations**: Mohri, M. et al. (2008), *Speech Recognition with Weighted Finite-State Transducers* (Springer Handbook); Graves, A. et al. (2006), *Connectionist Temporal Classification* (ICML 2006); Hannun, A. et al. (2014), *First-Pass Large Vocabulary Continuous Speech Recognition using Bi-Directional Recurrent DNNs* (CTC Prefix Beam Search).
2. **External LM Fusion, ILME, and Hotword Biasing**: Meng, Z. et al. (2021), *Internal Language Model Estimation for Domain-Adaptive End-to-End Speech Recognition* (SLT 2021); Sun, G. et al. (2021), *TCPGen* ([arXiv:2109.00627](https://arxiv.org/abs/2109.00627)).
3. **RNN-T, Pruned RNN-T, and TDT**: Graves, A. (2012), *Sequence Transduction with Recurrent Neural Networks* ([arXiv:1211.3711](https://arxiv.org/abs/1211.3711)); Kuang, F. et al. (2022), *Pruned RNN-T for fast, memory-efficient ASR training* ([arXiv:2206.13236](https://arxiv.org/abs/2206.13236)); Xu, H. et al. (2023), *TDT* ([arXiv:2304.06795](https://arxiv.org/abs/2304.06795)).
4. **Hybrid CTC/AED, CIF, and Streaming Chunk Encoders**: Watanabe, S. et al. (2017), *Hybrid CTC/Attention Architecture for End-to-End Speech Recognition* (IEEE JSTSP); Dong, L. & Xu, B. (2020), *CIF* ([arXiv:1905.11235](https://arxiv.org/abs/1905.11235)); Gulati, A. et al. (2020), *Conformer* ([arXiv:2005.08100](https://arxiv.org/abs/2005.08100)); Rekesh, D. et al. (2023), *FastConformer* ([arXiv:2305.05084](https://arxiv.org/abs/2305.05084)); *Stateful Conformer* ([arXiv:2312.17279](https://arxiv.org/abs/2312.17279)); *CUSIDE* ([arXiv:2203.16758](https://arxiv.org/abs/2203.16758)); *SpeechLLM-XL* ([arXiv:2410.03752](https://arxiv.org/abs/2410.03752)); *NIM4-ASR* ([arXiv:2604.18105](https://arxiv.org/abs/2604.18105)).
5. **Whisper, Hallucination Defenses, and Open-Source ASR Pillars**: Radford, A. et al. (2022), *Whisper* ([arXiv:2212.04356](https://arxiv.org/abs/2212.04356)); Bain, M. et al. (2023), *WhisperX* ([arXiv:2303.00747](https://arxiv.org/abs/2303.00747)); *Careless Whisper* ([arXiv:2402.08021](https://arxiv.org/abs/2402.08021)); *Calm-Whisper* ([arXiv:2505.12969](https://arxiv.org/abs/2505.12969)); *Hallucination Space Projection* ([arXiv:2609.04561](https://arxiv.org/abs/2609.04561)); *DF-ASR ITN* ([arXiv:2609.02901](https://arxiv.org/abs/2609.02901)); *CrisperWhisper* ([arXiv:2408.16589](https://arxiv.org/abs/2408.16589)); *SLAM-ASR* ([arXiv:2402.08846](https://arxiv.org/abs/2402.08846)); *Seed-ASR* ([arXiv:2407.04675](https://arxiv.org/abs/2407.04675)); *FunAudioLLM / SenseVoice* ([arXiv:2407.04051](https://arxiv.org/abs/2407.04051)); *Parakeet-TDT v3* ([arXiv:2509.14128](https://arxiv.org/abs/2509.14128)); *Qwen3-ASR* ([arXiv:2601.21337](https://arxiv.org/abs/2601.21337)); *FireRedASR2S* ([arXiv:2603.10420](https://arxiv.org/abs/2603.10420)); *Granite 5.0 TurboCTC* ([arXiv:2609.20104](https://arxiv.org/abs/2609.20104)); *Cohere Transcribe 2* ([arXiv:2612.19230](https://arxiv.org/abs/2612.19230)).
