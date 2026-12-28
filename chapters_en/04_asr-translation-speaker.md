# Chapter 4: ASR, Post-ASR Text Layer, Simultaneous Translation & Speaker Intelligence

🌐 [简体中文](../chapters/04_asr-translation-speaker.md) ｜ **English**

> **Estimated Reading Time**: About **45–55 minutes** for a full read from scratch, or **20 minutes** via the fast-track delta below if you already know Transformers.
>
> **Skip-to-Audio-Delta for Text-LLM Engineers**: If you already work with autoregressive text decoding, four mechanisms here have no pure-text counterpart. First, **CTC blanks and 2D RNN-T/TDT lattices** (§4.1): speech lacks frame-aligned labels, and pure autoregressive decoders hallucinate endless loops over silence without monotonic guardrails. Second, **the streaming engineering layer around ASR** (§4.2): LCP anti-flicker, hotword tries, orthogonal hallucination projection, and `FORBID-ITN`. Third, **simultaneous lag metrics that resist length gaming** (§4.3: `LAAL` and adaptive monotonic read/write). Fourth, **cocktail-party target speaker extraction** (§4.4.4): voiceprint-enrolled PSE, lip-guided zero-enrollment AV-TSE, and dual-stage silence gating against waveform hallucination.
>
> **Prerequisites & Hands-On Entry**: This chapter builds on [Chapters 0–2](02_acoustic-frontends-ssl.md) ([Chapter 3](03_neural-codecs-tokenizers.md) discrete codecs are optional for §4.1–§4.2). Run the 10-second micro-toy `.venv/bin/python scripts/omni_lab.py toy 04` (backed by Audio Pack v2 [`hero_en_cafe_clean_3200ms.wav`](../assets/audio/v2/hero/hero_en_cafe_clean_3200ms.wav) to compare CTC greedy collapse and silence repetition hallucinations), or open [Sim-04](../assets/readme/lab/sim04_ctc_rnnt_lattice.html?lang=en) and [`ecosystem.html#tab-sota`](../site_en/ecosystem.html#tab-sota). Zero-GPU exercises start at `.venv/bin/python scripts/omni_lab.py run E04-02 --trace`.

Picture a noisy international call: cafe chatter overlaps two people interrupting each other, speakers mix languages and numbers mid-sentence, and live captions cannot invent *"Thank you for watching"* during pauses, flicker back and forth on screen, or mangle idioms like *"three or four people"* into *"34 people"*. Following the real signal path, this chapter clears four single-stream listening stages: `§4.1 Hear the Words` (four ASR paradigms), `§4.2 Stabilize the Stream` (endpointing, hotwords, anti-hallucination, and post-ASR text), `§4.3 Translate Live` (simultaneous interpretation), and `§4.4 Know Who Speaks` (speaker verification, diarization, overlapped ASR, and cocktail-party target speaker extraction).

> **Minimal Operational Metric Box (full protocols in [Chapter 15](15_evaluation-benchmarks-selection.md))**: `WER / CER ↓` divides substitutions plus deletions plus insertions by reference length (always lock the exact text normalizer across models). Simultaneous translation pairs `BLEU / BLASER 2.0 ↑` with lag `LAAL ↓`. Speaker verification tracks equal error rate `EER ↓` and weighted cost `minDCF ↓`. Multi-talker meetings rely on diarization error rate `DER ↓` (miss + false alarm + confusion over total speech) and time-collared `tcpWER ↓`.

---

<a name="sec-4-1"></a>

## 4.1 ASR Paradigm Evolution: CTC, RNN-T Lattices, AED & LLM-ASR

Automatic Speech Recognition (ASR) maps $T$ acoustic frames $\mathbf{X} = (\mathbf{x}_1,\dots,\mathbf{x}_T)$ to $U$ text symbols $\mathbf{y} = (y_1,\dots,y_U)$ from vocabulary $\mathcal{V}$. Depending on monotonic alignment and language-model strength, production systems split into four paradigms: frame-synchronous **CTC**, 2D-lattice **RNN-T / TDT**, global-attention **AED**, and **Encoder–Projector–LLM**.

<a name="sec-4-1-1"></a>

### 4.1.1 CTC: From the 5-Frame "book" Wall to Forward DP & Prefix Beam Search

**Step 1: Hitting the 5-frame `"book"` wall—the sole reason blank `_` exists.** Suppose 1 second of audio splits into `5` frames for the spoken word `"book"`, yet training data gives only the audio and the transcript `"book"` with no frame boundaries. Because a stretched letter spans multiple frames (like `b - b - o - k`), our collapse rule must **merge adjacent duplicate characters**. Immediately we hit a brick wall: whether the model emits `b - o - o - k - k` or `b - o - o - o - k`, merging adjacent `'o'`s crushes both into **`"bok"`**!

To allow stretched sounds while still spelling real double letters, **Connectionist Temporal Classification (CTC)** adds one special separator to the vocabulary—the **blank token `_`** (written $\varnothing$ in equations; it is a boundary symbol, not ordinary silence)—and locks an irreversible two-step collapse operator $\mathcal{B}$: **(1) merge adjacent identical symbols first; (2) delete every blank `_` second**. Look at Figure 144: in `b - o - _ - o - k`, the blank keeps the two `'o'`s apart during step 1, then vanishes in step 2 to spell **`"book"`**. Reversing the two steps collapses straight back into `"bok"`.

![Figure 144: CTC blank-collapse rules and 5-frame trellis path tracing for "book" vs. "bok"](../figures_en/fig144_concept_ctc_trellis_collapse.png)

*Figure 144 traces the 5-frame collapse law: the green path inserts blank `∅` between the two `'o'`s to emit `"book"`, while the red path omits it so both `'o'`s fuse into `"bok"`.*

**Step 2: A 3-frame pure-integer probability table—summing every legal path in 15 seconds.** Because training never tells us which single alignment is ground truth, CTC takes a clean marginal approach: **sum the probabilities of every frame path that collapses to the target string**. Test a tiny `3`-frame model over vocabulary `{"_", "a"}` where every frame scores `_` as **`6`** (probability `0.6`) and `a` as **`4`** (probability `0.4`). All $2^3 = 8$ paths have integer numerators summing to $10^3 = \mathbf{1{,}000}$:

| Frame Path $(t=1, 2, 3)$ | Collapsed Output $\mathcal{B}(\boldsymbol{\pi})$ | Integer Score (out of `1,000`) | Takeaway |
|---|---|---:|---|
| `(_, _, _)` | `""` (empty) | $6 \times 6 \times 6 = \mathbf{216}$ | **Single highest path—greedy wrongly outputs empty!** |
| `(a, _, a)` | `"aa"` | $4 \times 6 \times 4 = \mathbf{96}$ | Blank separates double `'a'` |
| `(_, _, a)` / `(_, a, _)` / `(a, _, _)` (3 paths) | `"a"` | $3 \times (6 \times 6 \times 4) = \mathbf{432}$ | `144` each |
| `(_, a, a)` / `(a, a, _)` (2 paths) | `"a"` | $2 \times (6 \times 4 \times 4) = \mathbf{192}$ | `96` each |
| `(a, a, a)` (1 path) | `"a"` | $4 \times 4 \times 4 = \mathbf{64}$ | Three `'a'`s collapse into one |
| **Sum of all 6 `"a"` paths** | **`"a"`** | **$432 + 192 + 64 = \mathbf{688}$** | **Total probability `68.8%`—over `3×` greedy's `21.6%`!** |

Check the conservation sum: $216 + 96 + 688 = \mathbf{1{,}000}$ exactly. This 15-second table also exposes **greedy decoding's blind spot**: picking the argmax per frame sees only the single path `(_, _, _)` (`21.6%`) and misses the `68.8%` probability mass pooled across six distinct paths spelling `"a"`. Run `.venv/bin/python scripts/omni_lab.py toy 04` to watch a 5-frame greedy decoder drop a word that prefix marginalization cleanly rescues.

**Step 3: Growing forward dynamic programming straight out of that sum.** Three frames have only 8 paths, but 50 frames have $2^{50}$. Notice we never need to remember *which* historical path arrived at a position. Pad the target string with blanks between and around every symbol to build an extended track `[∅, y1, ∅, ..., yU, ∅]` of length $S = 2U + 1$ (1-based index $s \in \{1,\dots,S\}$). At every frame, **simply sum the scores of legal predecessor cells on the track and multiply by the current frame's score**.

![Figure 4-SVG-1: Legal and forbidden skip-transition rules on the extended CTC trellis](../figures_en/svg/svg_ch04_ctc_trellis_rules.svg)

*Figure 4-SVG-1 illustrates the extended-track transitions: each step can stay on $s$, advance one slot from $s-1$, or leap across a blank from $s-2$. Skipping two slots is forbidden (red cross) whenever the current slot is blank or matches the symbol two slots back (like the two `'o'`s in `"book"`).*

Fill a 3-row table for our 3-frame `"a"` track (`[∅, a, ∅]`, $S = 3$, per-frame scores `_ = 6, a = 4`) and verify it matches brute-force enumeration digit for digit:

| Extended State $s$ | $t=1$ (two legal starts) | $t=2$ (sum of legal predecessors × frame score) | $t=3$ (sum of legal predecessors × frame score) |
|---|---:|---:|---:|
| $s=1\ (\varnothing)$ | `6` | $6 \times 6 = \mathbf{36}$ | $36 \times 6 = \mathbf{216}$ (empty path) |
| $s=2\ (\mathrm{a})$ | `4` | $(6 + 4) \times 4 = \mathbf{40}$ | $(36 + 40) \times 4 = \mathbf{304}$ |
| $s=3\ (\varnothing)$ | `0` (unreachable at start) | $(4 + 0) \times 6 = \mathbf{24}$ | $(40 + 24) \times 6 = \mathbf{384}$ |

Summing the two legal final states (last character $s=2$ or trailing blank $s=3$) gives $304 + 384 = \mathbf{688}$—matching the 6-path brute-force sum **`688`** identically while cutting work from exponential to $O(TU)$.

To prevent floating-point underflow over long utterances, computers move products into log space ($\ell_{t,k} = \ln P(k \mid \mathbf{h}_t)$, $\alpha_t(s) = \ln \tilde{\alpha}_t(s)$), replace sums with `logsumexp`, and run a symmetric backward pass $\beta_t(s)$ excluding frame-$t$ emission ($\beta_T(S-1) = \beta_T(S) = 0$ since $\ln 1 = 0$). Combining both passes gives the complete CTC objective and gradient:

$$
\begin{aligned}
\ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) &= \mathrm{logsumexp}\!\bigl(\alpha_T(S-1),\; \alpha_T(S)\bigr), \\
\alpha_t(s) &= \ell_{t, y'_s} + \mathrm{logsumexp}_{r \in \mathcal{N}_{\mathrm{fwd}}(s)}\!\bigl(\alpha_{t-1}(r)\bigr), \\
\beta_t(s) &= \mathrm{logsumexp}_{r \in \mathcal{N}_{\mathrm{bwd}}(s)}\!\bigl(\beta_{t+1}(r) + \ell_{t+1, y'_r}\bigr), \\
\gamma_t(s) &= \exp\!\bigl(\alpha_t(s) + \beta_t(s) - \ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X})\bigr), \qquad
\frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{t,k}} = P(k \mid \mathbf{h}_t) - \sum_{s:\, y'_s = k} \gamma_t(s)
\end{aligned} \tag{4-1}
$$

Here $\mathbf{y}'$ is the length-$S = 2U+1$ blank-padded sequence, $\mathcal{N}_{\mathrm{fwd}}(s)$ includes $s-2$ only when $s \ge 3 \wedge y'_s \ne \varnothing \wedge y'_s \ne y'_{s-2}$ (otherwise $\{s, s-1\} \cap \{1,\dots,S\}$, with $\mathcal{N}_{\mathrm{bwd}}(s)$ symmetric), and $\gamma_t(s)$ is the soft alignment posterior voted by all valid paths (summing to `1` per frame). The gradient intuition is remarkably clean: **predicted probability minus the DP-computed soft target share for symbol $k$**—identical to single-frame cross-entropy with hard `0/1` targets replaced by soft path totals.

At inference, avoiding greedy collapse requires **Prefix Beam Search**, merging equivalent collapsed prefixes at every frame. Crucially, each candidate prefix $\ell$ must split into two tracks—**ending in blank $P_{\mathrm{b}}(\ell, t)$** and **ending in non-blank $P_{\mathrm{nb}}(\ell, t)$** (total $P(\ell, t) = P_{\mathrm{b}} + P_{\mathrm{nb}}$). Only by tracking whether the previous frame was blank do we know whether a repeated character merges in place (non-blank tail) or appends a double letter (blank tail):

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

Here $\ell_{\mathrm{end}}$ is the last character of prefix $\ell$ and $\ell \oplus k$ appends $k$ (the empty prefix skips line 2 and always takes the $k \ne \ell_{\mathrm{end}}$ branch). On our `[6, 4]` integer table, at $t=1$ empty `""` holds blank-tail `6` and `"a"` holds non-blank-tail `4`. At $t=2$, `"a"` collects blank-tail $4 \times 6 = 24$ (path `a,_`) plus non-blank-tail $6 \times 4 + 4 \times 4 = 40$ (`_,a` and `a,a`), totaling **`64 / 100`**—already far ahead of empty `""` at `36 / 100`. Wide-beam prefix search matches exact forward DP on `E04-02`.

**Beam Width $B=2$ 3-Step Prefix Pruning Tree (Homophone Race)**: With dense homophones, prefix beam search retains only the top-$B$ total-probability prefixes at each frame and prunes all others immediately. Consider spoken `"to buy"` with per-frame core posteriors at $t=1$ (`two:0.45, to:0.40, too:0.15`), $t=2$ (`_:0.80, two:0.10, to:0.10`), and $t=3$ (`buy:0.70, by:0.20, _:0.10`). A lightweight language model leaves `"to buy"` and `"two buy"` unpenalized while multiplying rare `"too by"` by `0.1`:

```text
t=1 expand: "two"(0.45) | "to"(0.40) | "too"(0.15)
            --> B=2 prune: keep "two"(0.45), "to"(0.40); drop "too"
                 |             |
t=2 absorb: "two": P_b=0.36 + P_nb=0.045 = 0.405
            "to" : P_b=0.32 + P_nb=0.040 = 0.360   (blank & hold merge into the same prefix)
                 |             |
t=3 append: "two buy"(0.2835) | "to buy"(0.2520) | "two by"(0.0810)
            --> B=2 final: keep "two buy"/"to buy"
```

This 3-step tree highlights two engineering principles. First, at $t=2$, paths `"two,_"` and `"two,two"` merge into one prefix `"two"`, stopping equivalent alignments from crowding out the beam. Second, low-probability `"too"` is pruned at $t=1$ so `"too by"` is never expanded at $t=3$. However, if noisy acoustics knock the true first word outside top-$B$ at $t=1$, no downstream LM can rescue it later—which is why production homophone-rich ASR sets $B \in [8, 16]$.

<a name="sec-4-1-2"></a>

### 4.1.2 From 1D CTC to the 2D $(t, u)$ RNN-T Lattice

CTC carries two structural limits: conditional independence across frames (no internal language model) and the hard ceiling $U \le T$. **RNN-Transducer (RNN-T, `arXiv:1211.3711`)** upgrades the 1D conveyor belt into a 2D chessboard spanning acoustic frames $t \in \{1,\dots,T\}$ horizontally and emitted symbols $u \in \{0,\dots,U\}$ vertically. Each step either emits a blank to advance right ($t \to t+1$) or emits a real symbol to climb upward ($u \to u+1$). Multiple vertical emissions per frame lift the $U \le T$ ceiling, while a prediction network $\mathbf{g}_u$ conditions every decision on prior emitted text.

![Figure 4-SVG-2: Comparison of 1D CTC path collapse, 2D RNN-T lattice, and TDT diagonal frame-skipping](../figures_en/svg/svg_ch04_ctc_rnnt_grid.svg)

*Figure 4-SVG-2 compares `(a)` 1D CTC (fixed $T$ steps), `(b)` 2D RNN-T (horizontal blanks, vertical emits lifting $U \le T$), and `(c)` TDT diagonal jumps (jointly predicting frame skip $d$ to leap across steady-state blanks).*

RNN-T's **Joiner** combines encoder state $\mathbf{h}_t$ and text state $\mathbf{g}_u$ to produce blank probability $\varnothing(t, u)$ and next-symbol probability $y(t, u)$. Note a subtle indexing convention across §4.1: **CTC's $\alpha_t(s)$ includes emission at cell $(t, s)$, whereas RNN-T's $\alpha(t, u)$ and TDT's $\alpha_{\mathrm{TDT}}(t, u)$ exclude emission at $(t, u)$**. Thus RNN-T reaches the top-right corner $(T, U)$ and multiplies once more by the final exit blank $\varnothing(T, U)$:

$$
\begin{aligned}
\mathbf{z}_{t,u} &= \mathbf{W}_{\mathrm{out}}\,\phi\!\left(\mathbf{W}_{\mathrm{enc}}\mathbf{h}_t + \mathbf{W}_{\mathrm{pred}}\mathbf{g}_u + \mathbf{b}\right), \qquad P(k \mid t, u) = \mathrm{softmax}(\mathbf{z}_{t,u})_k, \\
\alpha(t, u) &= \alpha(t-1, u)\,\varnothing(t-1, u) + \alpha(t, u-1)\,y(t, u-1), \qquad \alpha(1, 0) = 1, \\
P_{\mathrm{RNN\text{-}T}}(\mathbf{y} \mid \mathbf{X}) &= \alpha(T, U)\,\varnothing(T, U), \qquad \mathcal{L}_{\mathrm{RNN\text{-}T}} = -\ln P_{\mathrm{RNN\text{-}T}}(\mathbf{y} \mid \mathbf{X})
\end{aligned} \tag{4-3}
$$

Here $\phi$ is $\tanh$ or ReLU and out-of-bounds terms are `0` (production implementations accumulate in log space and use `Pruned RNN-T` to cut memory by `10×`). Walk through a $2 \times 2$ lattice (`T=2, U=1`, `E04-03`) starting from bottom-left `(1, 0) = 1.0`:

```text
u=1 ("a") :  (1,1) [0.6] ── ∅: 0.5 ──> (2,1) [0.5] ── exit ∅: 0.8 ──> Final 0.40
                ^                         ^
              a: 0.6                    a: 0.5
                |                         |
u=0 ("")  :  (1,0) [1.0] ── ∅: 0.4 ──> (2,0) [0.4]
                t=1 (frame 1)             t=2 (frame 2)
```

Top-right `(2, 1)` collects $0.6 \times 0.5 = 0.3$ from the left plus $0.4 \times 0.5 = 0.2$ from below for **`0.5`**. Multiplying by exit blank `0.8` gives **`0.40`** (exact sum of up-then-right `0.24` and right-then-up `0.16`). Always cap vertical emissions per frame (e.g., `max_symbols_per_step = 5`) so noisy audio cannot trigger an infinite vertical loop.

<a name="sec-4-1-3"></a>

### 4.1.3 Token-and-Duration Transducer (TDT) Frame-Skipping Acceleration

Standard RNN-T wastes most Joiner evaluations emitting blanks across sustained vowels and silence. **TDT (`arXiv:2304.06795`)** splits the Joiner output into two conditionally independent heads—token $P_{\mathrm{tok}}$ and duration $P_{\mathrm{dur}}$—predicting how many frames $d \in \{0,\dots,D_{\max}\}$ to jump rightward alongside each emission (forbidding $d=0$ on blanks to prevent self-loops). Placing termination at virtual boundary column $T+1$ recovers Eq. `(4-3)` exactly when $D_{\max}=1$ with $d=0$ forced for non-blanks and $d=1$ for blanks:

$$
\begin{aligned}
P(v, d \mid t, u) &= P_{\mathrm{tok}}(v \mid t, u)\cdot P_{\mathrm{dur}}(d \mid t, u), \qquad d \in \{0, 1, \dots, D_{\max}\}, \\
\alpha_{\mathrm{TDT}}(t, u) &= \sum_{d=1}^{D_{\max}} \alpha_{\mathrm{TDT}}(t-d, u)\, P_{\mathrm{tok}}(\varnothing \mid t-d, u)\, P_{\mathrm{dur}}^{(\varnothing)}(d \mid t-d, u) \\
&\quad + \sum_{d=0}^{D_{\max}} \alpha_{\mathrm{TDT}}(t-d, u-1)\, P_{\mathrm{tok}}(y_u \mid t-d, u-1)\, P_{\mathrm{dur}}(d \mid t-d, u-1)
\end{aligned} \tag{4-4}
$$

Here $D_{\max}$ is typically `4` in production, and $P_{\mathrm{TDT}} = \alpha_{\mathrm{TDT}}(T+1, U)$ (`E04-04`). Check both a 4-cell skip lattice and a 100-frame speedup:

- **4-cell skip lattice ($T=2, U=1, D_{\max}=2$)**: With uniform `0.5` probability on $d \in \{1, 2\}$ and the same symbol probabilities as above, starting at `(1, 0) = 1` gives `(2, 0) = 1 × 0.4 × 0.5 = 0.20` and diagonal 1-frame jump `(2, 1) = 1 × 0.6 × 0.5 = 0.30`. Three paths reach virtual end `(3, 1)`: direct `d=2` jump (`1 × 0.6 × 0.5 = 0.30`), emit-then-blank (`0.30 × 0.8 × 0.5 = 0.12`), and blank-then-emit (`0.20 × 0.5 × 0.5 = 0.05`), summing to **`0.47`**.
- **100-frame speedup**: On `100` frames with `16` words (`4` frames per word, `2` frames silence between words), standard RNN-T runs `16 + 100 = 116` Joiner calls. TDT ($D_{\max}=4$) leaps across each word in 1 diagonal step and clears silence in 17 steps—just **`33` calls** (`71.6%` fewer, **`3.5×` faster**) while yielding word-level timestamps for free.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim04_ctc_rnnt_lattice.html?lang=en&embed=1" data-sim-title="Sim-04 Kernel Lab: CTC Path Collapse & 2D RNN-T / TDT Lattice DP">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-04 Kernel Lab — CTC Path Collapse &amp; 2D RNN-T / TDT Lattice DP
      <span class="sim-embed-sub">Load on demand · Switch between BOOK blank separation, greedy counterexample, and 2D (t, u) lattices to verify forward DP, vertical RNN-T emits, and TDT frame skipping</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a href="../assets/readme/lab/sim04_ctc_rnnt_lattice.html?lang=en" target="_blank" rel="noopener">Open in new tab</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-4-1-4"></a>

### 4.1.4 AED, Hybrid CTC/AED Decoding & Encoder–Projector–LLM

**Attention Encoder-Decoders (AED)** attend globally across the entire clip. For example, **Whisper** (`arXiv:2212.04356`) encodes fixed `30 s` Mel windows with multitask prompt tokens, guarding against loops via `zlib` compression ratio `> 2.4`, `no_speech_prob`, and temperature fallback. By contrast, **Encoder–Projector–LLM (LLM-ASR)** models (**SLAM-ASR** `2402.08846`, **Seed-ASR** `2407.04675`, **Qwen3-ASR** `2601.21337`) prepend `12.5 Hz` projected acoustic embeddings after text prompt $\mathbf{p}_{\mathrm{ctx}}$ to inherit LLM world knowledge. Because pure autoregressive decoding lacks a monotonic anchor and can drift or repeat on long audio, production stacks add an auxiliary CTC branch with weight $\lambda \approx 0.3$:

$$
\begin{aligned}
\mathcal{L}_{\mathrm{AED}} &= -\sum_{u=1}^{U} \ln P\!\left(y_u \;\middle|\; \mathbf{y}_{<u},\, \mathbf{H}\right), \qquad
\mathcal{L}_{\mathrm{hybrid}} = \lambda\,\mathcal{L}_{\mathrm{CTC}} + (1-\lambda)\,\mathcal{L}_{\mathrm{AED}}, \\
\mathcal{L}_{\mathrm{LLM\text{-}ASR}} &= -\sum_{u=1}^{U} \ln P_{\theta}\!\left(y_u \;\middle|\; \mathbf{p}_{\mathrm{ctx}},\, \mathrm{Proj}_\psi(\mathrm{Enc}_\phi(\mathbf{X})),\, \mathbf{y}_{<u}\right)
\end{aligned} \tag{4-5}
$$

Here $\mathbf{H} = \mathrm{Enc}_\phi(\mathbf{X})$ is the Conformer, FastConformer, or AuT encoder output and $\mathbf{y}_{<u}$ is previously emitted text (`E04-05`). Suppose a looping hallucination scores `-1` under AED (beating the true transcript at `-2`), yet lacks acoustic frames so its CTC log-score plunges to `-10` (true transcript `-1`). Hybrid scoring with $\lambda = 0.3$ gives the true transcript $0.3(-1) + 0.7(-2) = \mathbf{-1.7}$, decisively beating the loop at $0.3(-10) + 0.7(-1) = \mathbf{-3.7}$. For word timestamps beyond 30 seconds, cascade WhisperX (`2303.00747`) or non-autoregressive `Qwen3-ForcedAligner-0.6B` (`2601.21337`).

![Figure 25: Matched-protocol Chinese ASR CER comparison and VAD gating of long-silence hallucinations](../figures_en/fig25_ch05_ctc_vs_aed_wer.png)

*Figure 25 (left) compares far-field meeting CER (`FireRed-LLM` `4.7%` vs. general `Whisper-v3` `18.9%`). On the right, ungated AED and LLM-ASR hallucinations surge past `50%–80%` beyond `10 s` of silence, whereas VAD-gated and frame-synchronous CTC/RNN-T models hold below `3%`.*

![Figure 104: End-to-end Encoder-Adaptor-LLM ASR pipeline on a 5 s 16 kHz utterance](../figures_en/fig104_concept_llm_asr_pipeline.png)

*Figure 104 traces a `5 s · 16 kHz` (`80,000` samples) clip through VAD, Log-Mel, encoder, and projector down to `63` LLM steps, flanked by auxiliary CTC timestamps and post-ASR ITN.*

| ASR Paradigm | Alignment Mechanism | Length Ceiling & Internal LM | Silence Hallucination Risk & Role |
|---|---|---|---|
| **CTC** | Frame-synchronous monotonic collapse | Requires $U \le T$; conditionally independent | Very low; ultra-fast non-autoregressive & alignment head |
| **RNN-T** | 2D $(t, u)$ monotonic lattice | Removes $U \le T$; built-in prediction net | Very low (cap vertical emits); on-device streaming |
| **TDT** | 2D lattice + duration skip $d$ | Removes $U \le T$; `2–5×` fewer Joiner steps | Very low; high-throughput streaming with native timestamps |
| **AED / LLM-ASR** | Global attention / prefix fusion | No hard monotonic wall; strongest context LM | High on long silence without VAD; multilingual instruction ASR |

![Figure 4-ARCH-1: Four-generation ASR architecture panorama (Whisper / Parakeet-TDT / Granite TurboCTC / Qwen3-ASR)](../figures_en/svg/svg_arch_ch04_whisper_parakeet_qwen3asr.svg)

*Figure 4-ARCH-1 dissects dataflow, frame-rate compression, and anti-hallucination guards across four ASR flagships: from 30-second full-chunk autoregressive dictation to frame-skipping transducers, single-pass parallel CTC, and 12.5 Hz LLM-ASR with forced alignment and silence gating.*

**Four-Generation Flagship 1-2-1 Architecture Dissection**:

- **One evolutionary thread**: All four models advance toward higher acoustic compression and cleaner separation between monotonic alignment and contextual correction. They progress from 50 Hz full-chunk encoder-decoders to 12.5 Hz frame-skipping transducers, single-pass non-autoregressive CTC, and native LLM projectors.
- **Two decisive contrasts**: First, **full-chunk AED vs. frame-skipping and parallel NAR**. `Whisper` zero-pads clips to 30 s (`(B, 1500, 1280)`) for out-of-the-box multilingual zero-shot transcription, yet slows short utterances and relies on three heuristics against silence loops. `Parakeet-TDT` pairs 8×-downsampled FastConformer (`12.5 Hz`) with diagonal skips $d\in\{0..4\}$ to hit `14,320×` throughput with native word timestamps. `Granite 5.0 TurboCTC` emits all frame posteriors in one parallel pyramid-Conformer pass, reaching `21,435×` throughput with `< 3%` silence hallucinations (similarly, non-autoregressive multi-task **SenseVoice** runs transcription, LID, and emotion/event recognition in one ~10 ms pass). Second, **cross-modal projectors and closed-loop LLM-ASR**. `Qwen3-ASR` feeds a `12.5 Hz` AuT encoder through frame-stacked linear projection into an LLM (whereas **Q-Former** compresses long audio into fixed sliding-window queries with higher compression but softer timing; see [`HB-02 §2.2`](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md#sec-2-2)). Contextual correction across 30 languages and 22 dialects lowers 9-Set WER to `6.15%`, while `Qwen3-ForcedAligner-0.6B`, VAD, and LCP lock down timestamps and hallucinations.
- **One selection boundary**: Choose `Granite 5.0 TurboCTC` or `Parakeet-TDT` for ultra-fast batch transcription, and choose `Qwen3-ASR` with mandatory VAD silence gating for noisy multilingual or dialectal speech. Always keep A100 8-Set and H200 9-Set benchmarks strictly separate.

<a name="sec-4-1-5"></a>

### 4.1.5 Active Open-Source ASR Pillars (Locked Benchmark Protocols)

Never mix ASR numbers across different test suites or GPUs. The table below isolates active open-source pillars alongside classic A100 anchors (commercial API pricing, 7/8/9-set quarterly matrices, and reproduction recipes live in [`ecosystem.html#tab-sota`](../site_en/ecosystem.html#tab-sota) and [`HB-02 §4`](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md#sec-4)):

| Active Open-Source Pillar (Size) | Architecture | Protocol & WER / CER (`%` $\downarrow$) | Throughput $\mathrm{RTFx}$ | License & Role |
|---|---|---|---|---|
| **Cohere Transcribe 2** (2B) | FastConformer + light AED | 9-Set: **4.97** (7-Set `4.39`) | $8{,}718\times$ (H200) | Apache-2.0; 14-language accuracy leader |
| **Nemotron 3.5 Transcribe** (30B-A4B) | Long-window enc + MoE | 9-Set: **6.13** (7-Set `5.51`) | $473\times$ (H200) | OpenMDW-1.1; 1 h multitask context |
| **Qwen3-ASR-1.7B** | AuT 12.5 Hz + Qwen3 | 9-Set: **6.15** (7-Set `5.59`) | $836\times$ (H200) | Apache-2.0; 30 languages + 22 dialects |
| **Granite 5.0 TurboCTC** (470M) | Pyramid Conformer + CTC | 9-Set EN-v1: 7.41 | **$21{,}435\times$** (H200) | Apache-2.0; non-autoregressive speed leader |
| **Parakeet-TDT-0.6B v3** | FastConformer + TDT | 9-Set: 6.95 (8-Set `6.32`) | $14{,}320\times$ (H200) | CC-BY-4.0; 25 European languages streaming |
| **FireRedASR2S** (LLM stack) | Encoder + LLM + VAD/Punc | 4-Set ZH avg CER: **2.89** | — | Apache-2.0; Mandarin & 19 dialects |
| **Canary-Qwen-2.5B** (8-Set anchor) | FastConformer + Qwen3 | 8-Set: **5.63** (A100) | $418\times$ (A100) | CC-BY-4.0; vs. `Whisper-v3` (`7.44%`) |

![Figure 26: Open-source ASR Legacy 8-Set accuracy ranking and accuracy-throughput Pareto frontier](../figures_en/fig26_ch05_open_asr_frontier.png)

*Figure 26 (Legacy 8-Set on A100; top-right is better) places `Canary-Qwen-2.5B` (`5.63% / 418×`) and `Parakeet-TDT-0.6B v2` (`6.05% / 3,386×`, roughly `23×` faster than Whisper) on the Pareto frontier, while isolating newer H200 9-Set models in the gray callout to avoid cross-hardware conflation.*

---

<a name="sec-4-2"></a>

## 4.2 Streaming Transcription, Hotword Biasing, Anti-Hallucination & Post-ASR Text

Live captions and voice agents live or die on first-token speed, clean turn boundaries, hotword recall, silence immunity, and hygienic downstream text—not offline WER alone.

<a name="sec-4-2-1"></a>

### 4.2.1 `[★★ Advanced]` Chunked Causal Streaming, CIF Alignment & Three-Rule Endpointing

Streaming upgrades replace bidirectional attention with `160–1,280 ms` causal chunks reusing cross-chunk KV caches (`CUSIDE`, `SpeechLLM-XL`, `NIM4-ASR`). Non-autoregressive streaming encoders like Paraformer group frames into characters with [Chapter 2 §2.4.3](02_acoustic-frontends-ssl.md#sec-2-4-3)'s **CIF water cup**, while committing `[final]` turn boundaries relies on an explicit **three-rule endpointer** (or an acoustic EOU head such as `Parakeet-Realtime-EOU-120M`)—firing as soon as any rule triggers ($\vee$):

$$
\mathrm{End}(s_{\mathrm{trail}}, h_{\mathrm{sp}}, d_{\mathrm{utt}}) =
\mathbb{I}\!\left[d_{\mathrm{utt}} \ge D_{\mathrm{ep},3}\right] \;\vee\;
\mathbb{I}\!\left[\neg h_{\mathrm{sp}} \wedge s_{\mathrm{trail}} \ge D_{\mathrm{ep},1}\right] \;\vee\;
\mathbb{I}\!\left[h_{\mathrm{sp}} \wedge s_{\mathrm{trail}} \ge D_{\mathrm{ep},2}\right] \tag{4-6}
$$

Here $s_{\mathrm{trail}}$ is current trailing silence, $h_{\mathrm{sp}}$ flags whether any speech has been emitted yet, and $d_{\mathrm{utt}}$ is total utterance duration (`E04-06`):

| Rule | Trigger Scenario | Condition & Typical Threshold (`E04-06`) | Streaming Failure Prevented |
|---|---|---|---|
| **Rule 1** | False wake, nobody speaks | No speech yet ($\neg h_{\mathrm{sp}}$) and trailing silence $\ge 1.80\ \mathrm{s}$ | Breaks empty-wait deadlock immediately |
| **Rule 2** | Speaker finishes a sentence | Speech emitted ($h_{\mathrm{sp}}$) and trailing silence $\ge 0.45\ \mathrm{s}$ | Ignores `0.30 s` breath pauses, commits cleanly on stop |
| **Rule 3** | Unbroken long monologue | Total utterance duration $\ge 12.0\ \mathrm{s}$ | Prevents unbounded streaming buffer growth |

In the paired **CIF water-cup check** (scaled `10×` to cup capacity `10` for $\beta_{\mathrm{cif}} = 1.0$), five frames with weights `[4, 4, 5, 4, 3]` fill to `8` over frames 1–2. Frame 3 pours `5` to hit `13 ≥ 10`, emitting token 1 with overflow `3`. Frame 4 reaches `7`, and frame 5 hits exact `10` to emit token 2—converting total mass `20` into exactly `2` tokens.

![Figure 27: Streaming chunk-latency vs. accuracy trade-off and RNN-T vs. TDT Joiner step savings](../figures_en/fig27_ch05_rnnt_streaming_latency.png)

*Figure 27 (left) shows far-field meetings reacting far more sharply to chunk size than clean speech (relaxing `160 ms` to offline cuts meeting CER from `10.5%` to `7.1%`); on the right, $d_{\max}=4$ TDT cuts Joiner evaluations by `59%` on 30 s audio.*

<a name="sec-4-2-2"></a>

### 4.2.2 Contextual Hotword Biasing: Prompt Dilution, Trie Shallow Fusion & TCPGen

Stuffing `> 100–500` hotwords into an LLM prompt dilutes attention and triggers false positives. **Tree-Constrained Pointer Generator (TCPGen, `arXiv:2109.00627`)** compiles hotwords into a subword prefix trie $\mathcal{T}$. Whenever decoding sits on an active trie node, a pointer distribution $P_{\mathrm{ptr}}$ scores only valid next branches and blends with the base acoustic distribution via a learned gate $p_{\mathrm{gen}}$ (for massive catalogs, first retrieve top-$K$ hotwords via cross-modal search):

$$
P(y_u \mid \mathbf{y}_{<u}, \mathbf{X}, \mathcal{T}) = \left(1 - p_{\mathrm{gen}}\right) P_{\mathrm{ptr}}(y_u \mid \mathbf{y}_{<u}, \mathcal{T}) + p_{\mathrm{gen}}\, P_{\mathrm{base}}(y_u \mid \mathbf{y}_{<u}, \mathbf{X}) \tag{4-7}
$$

Here $p_{\mathrm{gen}} \in [0, 1]$ controls trust in base probabilities $P_{\mathrm{base}}$ (falling back cleanly to $P_{\mathrm{base}}$ when no trie branch matches, `E04-07`). With $p_{\mathrm{gen}} = 0.5$, if the base model scores a hotword at `0.2` against a distractor at `0.6` while the pointer gives the hotword `0.8`, the blended hotword rises to $0.5(0.8) + 0.5(0.2) = \mathbf{0.5}$, overtaking the distractor at $0.5(0.6) = \mathbf{0.3}$. In zero-retraining trie shallow fusion, add per-step bonus $\beta_{\mathrm{hw}}$ (and refund accumulated bonuses on trie exit), keeping total bonus above ambiguous acoustic gaps yet below clean ordinary-word margins.

<a name="sec-4-2-3"></a>

### 4.2.3 `[★★ Advanced]` Silence Hallucinations, Attention Probes & Subspace Projection

**Careless Whisper** (`arXiv:2402.08021`) and **Calm-Whisper** (`arXiv:2505.12969`) trace AED silence hallucinations to a handful of rogue decoder heads. Beyond cascading neural VAD (Silero / FireRedVAD) and disabling noisy history carry-over, two orthogonal inference defenses stop drift mathematically. First, an **attention alarm** monitors total audio attention weight $\mathrm{AUDIORATIO}$ and normalized entropy: normal dictation locks sharply onto local frames (high weight, low entropy), whereas silence drift drops audio weight toward `0.12` and spikes entropy to `1.0`. Second, **orthogonal-complement projection** (`arXiv:2609.04561`) extracts an orthonormal hallucination basis $\mathbf{U}$ offline on pure silence, then subtracts each live hidden state's shadow $\mathbf{U}(\mathbf{U}^\top \mathbf{h})$ along $\mathbf{U}$:

$$
\begin{aligned}
\mathrm{AUDIORATIO} &= \sum_{j \in \mathcal{A}} w_j, \qquad
\mathrm{AUDIOENTROPY}_{\mathrm{norm}} = -\frac{1}{\ln |\mathcal{A}|}\sum_{j \in \mathcal{A}} \frac{w_j}{\mathrm{AUDIORATIO}} \ln \frac{w_j}{\mathrm{AUDIORATIO}}, \\
\mathbf{P}_{\perp} &= \mathbf{I}_d - \mathbf{U}\mathbf{U}^\top, \qquad \mathbf{h}' = \mathbf{P}_{\perp}\mathbf{h} = \mathbf{h} - \mathbf{U}\!\left(\mathbf{U}^\top\mathbf{h}\right)
\end{aligned} \tag{4-8}
$$

Here $\mathcal{A}$ indexes audio keys, $w_j$ are attention weights, and $\mathbf{U}^\top \mathbf{U} = \mathbf{I}_r$ spans the silence hallucination subspace (`E04-08`). On a 2D integer vector where horizontal axis $\mathbf{u} = (1, 0)^\top$ marks hallucination and the vertical axis carries speech, state $\mathbf{h} = (3, 4)^\top$ loses its horizontal shadow $(3, 0)^\top$ to yield exact $\mathbf{h}' = \mathbf{(0, 4)^\top}$—zero hallucination, intact speech.

**Listening Lab (Real Speech + Audio Pack v2 Cafe Noise; lower volume first)**: Compare Audio Pack v2 [`hero_en_cafe_clean_3200ms.wav`](../assets/audio/v2/hero/hero_en_cafe_clean_3200ms.wav) with [`hero_cafe_mix_snr5db.wav`](../assets/audio/v2/hero/hero_cafe_mix_snr5db.wav), then audition five ASR stress clips below (first three share gain `1.005`; last two are LibriVox real speech [`MANIFEST.json`](../assets/audio/real_voice/MANIFEST.json)):

| Audio Clip (`16 kHz` mono) | Level / Source | Listening Focus |
|---|---|---|
| [ch05_clean_speech_sim.wav](../codes/chapters/ch05/audio/ch05_clean_speech_sim.wav) | $-17.1$ / $-2.5\ \mathrm{dBFS}$ (real male voice) | `0.10–2.46 s`: five clean speech bursts and quiet gaps |
| [ch05_noisy_snr5_sim.wav](../codes/chapters/ch05/audio/ch05_noisy_snr5_sim.wav) | $-15.9$ / $-1.4\ \mathrm{dBFS}$ (`+5 dB` cafe) | Multi-talker babble masks soft consonant onsets and upper formants |
| [ch05_silence_halluc_trigger.wav](../codes/chapters/ch05/audio/ch05_silence_halluc_trigger.wav) | $-20.8$ / $-2.5\ \mathrm{dBFS}$ (short speech + noise tail) | `0.56–2.56 s`: `2.0 s` low-level floor triggering AED anchor loss |
| [rv_001_80.wav](../assets/audio/real_voice/rv_001_80.wav) / [rv_002_20.wav](../assets/audio/real_voice/rv_002_20.wav) | LibriVox PD Mark 1.0 real reading | Natural coarticulation, reductions, and breath pauses testing LM-free CTC |

![Figure 28: Streaming partial stabilizer flicker-latency trade-off and noisy ASR confidence calibration](../figures_en/fig28_ch05_post_asr_stabilizer.png)

*Figure 28 (left) shows a `W=4, k=2` stabilizer slashing caption flicker from `24.3%` to `3.0%` for just `50 ms` of lag; on the right, temperature scaling cuts noisy ASR overconfidence `13×` (`ECE` from `0.110` to `0.008`), preventing downstream agents from firing tools on bad hears.*

<a name="sec-4-2-4"></a>

### 4.2.4 Post-ASR Text Layer: LCP Stabilizer, Semantics-Aware ITN & Stutter Cleaning

Between ASR and the downstream LLM sits the **Post-ASR Text Layer**—the exact inverse of [Chapter 5 §5.3](05_tts-speech-generation.md#sec-5-3)'s Pre-TTS text front-end. To stop live captions from flickering backward, a **Longest Common Prefix (LCP) stabilizer (LocalAgreement-$n$)** locks a strictly monotonic committed prefix $\mathbf{c}_t$ ($\mathbf{c}_{t-1} \preceq \mathbf{p}$) while letting the right-hand preview tail revise freely:

$$
\mathbf{c}_t = \arg\max_{\mathbf{p} \in \mathcal{C}_t,\; \mathbf{c}_{t-1} \preceq \mathbf{p}} |\mathbf{p}|, \qquad
\mathcal{C}_t = \left\{\mathbf{c}_{t-1}\right\} \cup \left\{\mathbf{s} : \mathrm{cnt}_W(\mathbf{s}) \ge m_{\mathrm{vote}}\right\} \cup \left\{\mathrm{LCP}(\mathcal{Q}_t) : |\mathcal{Q}_t| = W\right\} \tag{4-9}
$$

Here $\mathcal{Q}_t$ holds the trailing $W$ partial hypotheses and $m_{\mathrm{vote}}$ sets early-commit quorum (trim back to word-space boundaries in English so partial words never commit mid-syllable, `E04-09`). Trace `LocalAgreement-2` ($W = m_{\mathrm{vote}} = 2$) across 5 steps to see how committed text stays rock-solid when step 3 jitters:

| Step $t$ | Raw Partial Hypothesis | Window Queue $\mathcal{Q}_t$ ($W=2$) | Common Prefix $\mathrm{LCP}$ | Committed $\mathbf{c}_t$ | Preview Tail |
|---|---|---|---|---|---|
| $t=1$ | `today` | `[today]` (filling) | — | `""` | `today` |
| $t=2$ | `today is` | `[today, today is]` | `today` | **`today`** (advance) | `is` |
| $t=3$ | `today in` (jitter) | `[today is, today in]` | `today` | **`today`** (**zero rollback**) | `in` |
| $t=4$ | `today is` (recovers) | `[today in, today is]` | `today` | **`today`** | `is` |
| $t=5$ | `today is sunny` | `[today is, today is sunny]` | `today is` | **`today is`** (advance) | `sunny` |

Two hygiene guards follow immediately. **DF-ASR semantics-aware ITN** (`2609.02901`, `E04-11`) separates `REQUIRE-ITN` (dates, currency, measurements) from `FORBID-ITN` so fixed idioms (*"three or four people"*, *"one in a million"*, or Chinese approximate phrases) are never corrupted into raw digits like *"34 people"*. A **reduplication cleaner** (`E04-10`) pairs a `SAFE_REDUPLICATION_CHARS` allowlist (keeping legitimate doubles like *"bye-bye"* or kinship pairs capped at two) while collapsing illegal streaming stutters to one (for clinical verbatim fillers, see `CrisperWhisper` `2408.16589`).

![Figure 105: 2D RNN-T/TDT lattice coupled with 4-frame LCP stabilizer, stutter cleaner, and 3-rule endpointer](../figures_en/fig105_concept_rnnt_lattice_stabilizer.png)

*Figure 105 links the RNN-T/TDT lattice on the left with the 4-frame LCP stabilizer, stutter filter, and three-rule endpointer (Eq. 4-6) on the right into one closed streaming pipeline.*

<a name="sec-4-2-5"></a>

### 4.2.5 Intra-Sentential Code-Switching, BPE Fertility & Mixed Error Rate

Mixing languages inside one sentence (*"Let's sync on this PR tomorrow"* interleaved with Mandarin clauses) triggers two failures: inflated BPE fertility $\Phi_L$ (subwords per word) in low-resource languages skews audio-to-text length ratios, while monolingual LM priors overwrite embedded foreign words with phonetic homophones. Four diagnostics quantify and fix this: audio-text ratio $\rho_{\mathrm{a/t}}$, code-mixing index `CMI`, frame-level language-aligned scoring $s_{\mathrm{LAL}}$ (attaching a frame LID head to relax monolingual penalties), and **Mixed Error Rate (`MER`)** counting CJK characters and English words uniformly so whitespace-only WER cannot inflate errors:

$$
\begin{aligned}
\rho_{\mathrm{a/t}}(L) &= \frac{f_r}{r_w\,\Phi_L}, \qquad
\mathrm{CMI} = 100 \times \left(1 - \frac{\max_{l} w_l}{N_{\mathrm{tot}} - u_{\mathrm{ind}}}\right), \\
s_{\mathrm{LAL}}(y_u) &= \ln P_{\mathrm{ac}}(y_u \mid \mathbf{X}) + \gamma \ln P_{\mathrm{LM}}\!\bigl(y_u \mid \mathbf{y}_{<u},\ \hat{l}_{t(u)}\bigr), \qquad
\mathrm{MER} = \frac{N_{S,\mathrm{zh+en}} + N_{D,\mathrm{zh+en}} + N_{I,\mathrm{zh+en}}}{N_{\mathrm{char,zh}} + N_{\mathrm{word,en}}}
\end{aligned} \tag{4-10}
$$

Here $r_w$ is speaking rate (words/s), $w_l$ counts tokens in language $l$, $u_{\mathrm{ind}}$ excludes punctuation/digits, and $\hat{l}_{t(u)}$ is the frame-level LID prediction (`E04-19`, `E04-20`). In a 10-word bilingual sentence with 6 matrix and 4 embedded words, $\mathrm{CMI} = 100(1 - 6/10) = \mathbf{40\%}$. On an embedded English term `sync`, a locked monolingual prior trails a homophone by `-1.20`, yet adding frame-level LAL flips the margin to **`+1.60`**; scoring unspaced CJK+English with whitespace WER inflates a true `MER = 22.2%` to a bogus `60.0%`.

![Figure 80b: Audio-to-BPE length ratios across three languages and LAL margin flip on code-switched tokens](../figures_en/fig80b_ch18_codeswitch_bpe_lal.png)

*Figure 80b shows Yoruba's `3.04×` BPE fertility squeezing audio-text ratio on the left, and frame-level LAL flipping an embedded English token from negative to positive margin on the right.*

---

<a name="sec-4-3"></a>

## 4.3 `[★★ Advanced]` Speech Translation & Simultaneous Interpretation

<a name="sec-4-3-1"></a>

### 4.3.1 Cascade Bottlenecks vs. End-to-End Multi-Stream Simultaneous Translation

Translating speech live into text (S2TT) or speech (S2ST) through a classic `ASR → MT → TTS` cascade chains `3–5 s` of delay and erases original voice timbre. Modern simultaneous interpretation converges on two end-to-end paradigms: **non-autoregressive discrete units** (Meta `SeamlessStreaming`) and **multi-stream delayed autoregression** (Kyutai `Hibiki`, stepping source audio, target text, and 2-frame-staggered target speech in one `80 ms` backbone):

```text
3-Stage Cascade:
  [=== Wait for ASR (1.5s) ===]──>[MT (0.8s)]──>[TTS start (0.9s)]   Total lag 3-5 s
Multi-Stream E2E:
  Source audio   [a1][a2][a3][a4]... (80 ms/step)
  Target text       [t1][t2][t3]... (translate while listening)
  Target speech         [y1][y2]... (2-frame offset = 160 ms, preserves voice timbre)
```

<a name="sec-4-3-2"></a>

### 4.3.2 Wait-$k$ Policy & Length-Adaptive Average Lagging (LAAL)

The classic fixed policy **Wait-$k$** (`arXiv:1810.08398`) listens to $k$ source chunks, then alternates emitting 1 target word per new chunk—struggling on SOV-to-SVO pairs (Japanese/German to English/Chinese) where the verb waits at sentence end. Measuring lag subtracts an ideal constant-rate interpreter $(t-1)/\gamma^*$ from actual emission time $d(t)$ and stops the clock at $t_{\mathrm{cut}}(|\mathbf{X}|)$ when source reading finishes (preventing end-of-sentence dumps from hiding delay). Classic `AL` can be gamed into absurd negative lags by over- or under-generating; **LAAL** (`arXiv:2206.05807`) seals that loophole by setting slope $\gamma^*$ from the longer of hypothesis and reference:

$$
\begin{aligned}
g_{\mathrm{wait}\text{-}k}(t) &= \min\!\left(t + k - 1,\; |\mathbf{X}|\right), \qquad
P(\mathbf{y} \mid \mathbf{X}) = \prod_{t=1}^{|\mathbf{y}|} P\!\left(y_t \;\middle|\; \mathbf{y}_{<t},\, \mathbf{x}_{\le g(t)}\right), \\
\gamma^* &= \frac{\max\!\left(|\mathbf{y}|,\, |\mathbf{y}^*|\right)}{|\mathbf{X}|}, \qquad
\mathrm{LAAL}(\mathbf{X}, \mathbf{y}, \mathbf{y}^*) = \frac{1}{t_{\mathrm{cut}}(|\mathbf{X}|)} \sum_{t=1}^{t_{\mathrm{cut}}(|\mathbf{X}|)} \left( d(t) - \frac{t - 1}{\gamma^*} \right)
\end{aligned} \tag{4-11}
$$

Here $|\mathbf{X}|, |\mathbf{y}|, |\mathbf{y}^*|$ are source duration, hypothesis length, and reference length (`E04-12`, `E04-13`). Both classic `AL` slope definitions leak: hypothesis-based $\mathrm{AL}_{\mathrm{hyp}}$ drops below `0 s` on short hypotheses, whereas reference-based $\mathrm{AL}_{\mathrm{ref}}$ reports **`-4.25 s`** when over-generating `20` words at `0.5 s` each on a `10 s` source (`10`-word reference). `LAAL` seals both sides via $\gamma^* = \max(|\mathbf{y}|, |\mathbf{y}^*|)/|\mathbf{X}|$, setting $\gamma^* = 20/10 = 2$ words/s and exposing the real **`+0.50 s`** positive lag.

**German SOV → English SVO 6-Step Walkthrough: Wait-1 Wrong-Verb Guess vs. AlignAtt / EMMA Dynamic Wait**. Split a German verb-final clause into 6 chunks: `"Ich | gestern | im Café | einen Kaffee | getrunken | habe"` (literal order: `I | yesterday | in-the cafe | a coffee | drunk | have`). The main verb `getrunken` arrives only at chunk 5, whereas natural English SVO places the verb right after the subject: *"Yesterday at the cafe, I **drank** a coffee."* Trace how both policies diverge step by step:

| Step | Incoming German Chunk (SOV) | Fixed Wait-1 Action & Emitted English | AlignAtt / EMMA Adaptive Action & Emitted English | Engineering Consequence |
|---|---|---|---|---|
| 1 | `Ich` | `WRITE` → `I` ($k=1$: emits one word per chunk read) | `READ` (attention stays pinned on trailing edge) | Wait-1 emits at once; adaptive policy waits one more step |
| 2 | `gestern` | `WRITE` → `I yesterday` | `WRITE` → `Yesterday,` (time frame stable) | Both on track |
| 3 | `im Café` | `WRITE` → `I yesterday at the cafe` | `WRITE` → `Yesterday at the cafe, I` (locative locked) | Both on track |
| 4 | `einen Kaffee` | `WRITE` → `…**ordered**` (only 4 chunks seen; **wrong-verb guess!**) | **`READ` (hold 1 chunk)** (object arrived, verb attention still stuck at tail) | **Wait-1 is forced to guess the verb from this step on and commits it permanently** |
| 5 | `getrunken` | `WRITE` → `…a coffee` (cannot retract `"ordered"`) | `WRITE` → `…**drank a coffee**` (flushes true verb + object at once) | **AlignAtt/EMMA clears the verb blind spot** |
| 6 | `habe` | `WRITE` → period (mistranslation locked in) | `WRITE` → period (zero semantic error) | Waiting 1 extra chunk preserves full meaning |

Fixed Wait-$k$ traps cross-order language pairs in a no-win tradeoff. Small $k$ forces blind verb guesses, while large $k$ wastes latency on monotonic clauses. Adaptive policies emit immediately when alignment stabilizes and pause one chunk whenever a verb waits at clause end. For parameter redlines and live troubleshooting of `SeamlessStreaming` and `Hibiki` (`ARCH-34`), see [`HB-02 §3`](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md#sec-3).

<a name="sec-4-3-3"></a>

### 4.3.3 Adaptive Read/Write (AlignAtt / EMMA) & Evaluation Protocol

Adaptive policies skip blind waiting. **AlignAtt** (`2305.11408`) inspects cross-attention peak frame $j^*$ on an offline AED with zero retraining—issuing `WRITE` whenever $J - j^* \ge f$ and `READ` otherwise. **EMMA** (`2312.04515`, inside `SeamlessStreaming`) removes MMA's `0/0` singularity via pure multiply-add recursion, updating arrival probability $q_{i,j}$ and expected alignment $\alpha_{i,j}$ from stop probability $p_{i,j}$:

$$
\begin{aligned}
\alpha_{0,1} &= 1, \qquad \alpha_{0,j} = 0\quad (j \ge 2), \\
q_{i,1} &= \alpha_{i-1, 1}, \qquad
q_{i,j} = \left(1 - p_{i, j-1}\right) q_{i, j-1} + \alpha_{i-1, j}\quad (j \ge 2), \qquad
\alpha_{i,j} = p_{i,j}\, q_{i,j}
\end{aligned} \tag{4-12}
$$

Here arriving at $(i, j)$ comes either from sliding right past $(i, j-1)$ without stopping or dropping down from the previous word at $(i-1, j)$, then multiplying by stop probability $p_{i,j}$ (`E04-14`). Production benchmarking combines `SimulEval` (`2007.16193`), `LAAL`, and text-free semantic score `BLASER 2.0` across `CoVoST 2`, `CVSS`, and `FLEURS-R`.

![Figure 29: Negative-AL loophole, LAAL correction, and adaptive read/write quality-latency frontier](../figures_en/fig29_ch05_s2st_waitk_lagging.png)

*Figure 29 (left) shows short hypotheses pushing hypothesis-scaled `AL_hyp` below `0 s` (while reference-scaled `AL_ref` drops to `-4.25 s` on 20-word over-generation), and `LAAL` sealing both sides to restore positive lag. On the right, adaptive policies lift translation quality sharply at the same `~1.5 s` latency.*

<a name="sec-4-3-4"></a>

### 4.3.4 Active Simultaneous Translation Pillars

Production simultaneous systems center on sparse MoE (`Hy-SimulMT-30B-A3B`), delayed multi-stream duplexing (`Hibiki` / `Hibiki-Zero`, `Seed-LiveInterpret 2.0`), and discrete-unit architectures (`SeamlessStreaming`). Full commercial service tables and language matrices live in [`ecosystem.html#tab-repos`](../site_en/ecosystem.html#tab-repos), while simultaneous tuning redlines and `ARCH-34` live in [`HB-02 §3`](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md#sec-3).

<a name="sec-4-3-5"></a>

### 4.3.5 Isochronic Dubbing & Cross-Lingual Timbre Fidelity

Film dubbing enforces lip-open duration ratio $\rho_{\mathrm{iso}} = D_{\mathrm{tgt}} / D_{\mathrm{src}} \in [0.90, 1.10]$ by pairing length-controlled translation, pause-slot alignment, and speaking-rate control (connecting to [Chapter 5](05_tts-speech-generation.md) and [Chapter 19](19_embodied-av-avatars-gui-agents.md)). Preventing source-accent leakage during cross-lingual voice cloning requires disentangling content, prosody, and timbre (e.g., `Vevo` `2502.07243`) and running blind listening tests that score speaker similarity and target-language accent separately.

---

<a name="sec-4-4"></a>

## 4.4 `[★★ Advanced]` Speaker Verification, Diarization & Target Speaker Extraction

Real meetings and edge devices go beyond words to answer four escalating questions: is this the enrolled user (**Speaker Verification, SV**), who spoke when (**Diarization**), what did overlapping talkers each say (**Multi-Talker ASR**), and **how do we pull out only the target talker in a cocktail party without hallucinating speech when they stay quiet (TSE / PSE / AV-TSE)**? Figure 4-ARCH-2 maps the end-to-end closed loop first. Stage 1 anchors identity via voiceprints or 25 fps lip motion, Stage 2 runs streaming diarization and target extraction in parallel, and Stage 3 uses four-state occlusion hold plus dual-stage silence gating to feed clean target audio into ASR without bystander hallucinations.

![Figure 4-ARCH-2: Three-stage speaker intelligence closed-loop architecture (ReDimNet2 / ECAPA-TDNN / DiariZen / Sortformer / PSE)](../figures_en/svg/svg_arch_ch04_speaker_redimnet_sortformer_tse.svg)

*Figure 4-ARCH-2 chains three speaker-intelligence stages: Stage 1 locks identity with `ReDimNet2`/`ECAPA-TDNN` or lip ASD, Stage 2 tracks turns via `DiariZen`/`Streaming Sortformer` and extracts target spectra via PSE/AV-TSE, and Stage 3 enforces four-state hold and `-40 dB` closed-mouth gating against hallucination.*

<a name="sec-4-4-1"></a>

### 4.4.1 Speaker Verification: ReDimNet2, ECAPA-TDNN & AAM-Softmax (ArcFace) Hypersphere Margins

Speaker verification maps enrollment and test clips to unit embeddings $\hat{\mathbf{e}}_1, \hat{\mathbf{e}}_2$ scored by cosine similarity. Core backbones include variable-length **`ReDimNet2`** (`arXiv:2603.11841`, MIT, `0.287% EER` on VoxCeleb1-O), lightweight **ECAPA-TDNN** (`2005.07143`), noise-robust **WavLM**, and the **WeSpeaker** toolkit. To pack one speaker's utterances tightly on the unit hypersphere, **AAM-Softmax (ArcFace, Additive Angular Margin Softmax, `arXiv:1801.07698`)** adds an angular penalty $m$ (e.g., `0.2 rad` $\approx 11.5^\circ$) to the true class angle and scales logits by radius $s \in [16, 32]$. Deployment evaluates equal error rate `EER` and cost-weighted `minDCF` across threshold $\eta$:

$$
\begin{aligned}
\mathcal{L}_{\mathrm{AAM}} &= -\frac{1}{N}\sum_{i=1}^{N} \ln \frac{\exp\!\left(s\cos(\theta_{i, y_i} + m)\right)}{\exp\!\left(s\cos(\theta_{i, y_i} + m)\right) + \sum_{j \ne y_i} \exp\!\left(s\cos\theta_{i, j}\right)}, \\
\mathrm{EER} &= \mathcal{P}_{\mathrm{fa}}(\eta^*) = \mathcal{P}_{\mathrm{fr}}(\eta^*), \qquad
\mathrm{minDCF} = \min_{\eta}\Big[ C_{\mathrm{miss}}\, P_{\mathrm{tgt}}\, \mathcal{P}_{\mathrm{fr}}(\eta) + C_{\mathrm{fa}}\,(1 - P_{\mathrm{tgt}})\,\mathcal{P}_{\mathrm{fa}}(\eta) \Big]
\end{aligned} \tag{4-13}
$$

Here $\theta_{i,j} = \arccos(\hat{\mathbf{w}}_j^\top \hat{\mathbf{e}}_i)$ is the angle between sample and class prototype (switching to a monotonic linear tail if $\theta + m > \pi$), $\mathcal{P}_{\mathrm{fa}}$ and $\mathcal{P}_{\mathrm{fr}}$ are false-accept and false-reject rates, and $P_{\mathrm{tgt}}$ is target prior (`0.01` in high-security authentication, making `minDCF` vital to guard the low-FA tail). In `E04-15`, adding $m = 0.2\ \mathrm{rad}$ raises loss at the same angle from `0.36` to `1.49`, tightening intra-class clusters; sweeping 600 test trials gives `EER = 2.5%` and `minDCF = 0.29`.

![Figure 4-SVG-3: AAM-Softmax 2D unit-circle angular margin vs. standard zero-margin Softmax](../figures_en/svg/svg_ch04_aam_softmax_hypersphere.svg)

*Figure 4-SVG-3 illustrates how additive angular margin $+m$ carves a red safety buffer on the unit circle, compressing same-speaker recordings into narrow angular sectors.*

<a name="sec-4-4-2"></a>

### 4.4.2 Diarization Evolution, PIT Disambiguation & SOT Serialization

When two people talk over each other, output channels have no fixed names. To resolve this ambiguity, **Permutation-Invariant Training (PIT, `1909.05952`)** evaluates all $S!$ speaker-to-channel assignments and picks minimum binary cross-entropy (reduced to $O(S^3)$ via the Hungarian algorithm). Alternatively, **Serialized Output Training (SOT, `2003.12687`)** drops fixed tracks altogether, sorting utterances by onset time into one sequence separated by a speaker-change token $\langle\mathrm{sc}\rangle$ for direct LLM-ASR ingestion:

$$
\begin{aligned}
\mathcal{L}_{\mathrm{PIT}}(\hat{\mathbf{Y}}, \mathbf{Y}) &= \min_{\pi \in \mathfrak{S}_S} \frac{1}{TS} \sum_{t=1}^{T}\sum_{s=1}^{S} \mathrm{BCE}\!\left(\hat{y}_{t, \pi(s)},\; y_{t, s}\right), \\
\mathbf{y}_{\mathrm{SOT}} &= \Big( y_1^{(1)}, \dots, y_{L_1}^{(1)},\; \langle\mathrm{sc}\rangle,\; y_1^{(2)}, \dots, y_{L_2}^{(2)},\; \langle\mathrm{sc}\rangle, \dots,\; y_{L_M}^{(M)},\; \langle\mathrm{eos}\rangle \Big)
\end{aligned} \tag{4-14}
$$

Here $\hat{\mathbf{Y}}, \mathbf{Y} \in \mathbb{R}^{T \times S}$ are predicted and ground-truth activity matrices and $\pi \in \mathfrak{S}_S$ permutes speakers (`E04-16`). Modern streaming diarization has progressed from EEND to local powerset clustering (`DiariZen`, `pyannote 4.0`) and **arrival-time deterministic sorting** (NVIDIA `Streaming Sortformer` `2507.18446`, `Nemotron 3 Diarization`), eliminating $S!$ permutations and long-window track swaps.

![Figure 106: Three overlapped speech paradigms: PIT, SOT serialization, and arrival-sorted Sortformer/Powerset](../figures_en/fig106_concept_sot_pit_diarization.png)

*Figure 106 contrasts PIT (fixed channel count via permutation search), SOT (onset-ordered serialization for LLM-ASR), and Sortformer/Powerset (arrival-order speaker IDs with mutually exclusive overlap classes) on a 4-second barge-in clip.*

<a name="sec-4-4-3"></a>

### 4.4.3 Multi-Talker Metrics: DER Overlap Floor & `cpWER` vs. `tcpWER`

Multi-talker evaluation (`MeetEval` `2307.11394`) rests on three metrics: `DER` (whose denominator sums all individual speaker durations, allowing `> 100%` under heavy false alarms), time-blind concatenated minimum-permutation `cpWER`, and time-collared **`tcpWER`** which forbids pairing words separated by more than tolerance $\Delta$ (commonly `5.0 s`):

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

Here $D_{\mathrm{miss}}, D_{\mathrm{fa}}, D_{\mathrm{conf}}, D_{\mathrm{ref}}$ are miss, false-alarm, confusion, and reference durations; $\mathrm{ED}$ is edit distance; and $t_i, \hat{t}_j$ are word timestamps. Watch two common evaluation traps (`E04-17`, `E04-18`). First, **overlap floor**: when two talkers speak `60` frames each with `20` frames overlapping ($D_{\mathrm{ref}} = 120$), single-speaker clustering labels at most one talker per frame, locking an unbeatable **`DER = 20/120 = 16.7%`** floor. Second, **displaced hallucination**: if speaker A drops `"yes"` at `1 s` and hallucinates `"yes"` at `25 s`, `cpWER` reports a false `0%`, while `tcpWER` ($\Delta = 5\ \mathrm{s}$) flags 1 deletion plus 1 insertion for the true `50%` error.

**Overlapped Real-Speech Audition** (shared gain `0.996`; lower volume first): listen in sequence to male enrollment [ch05_speaker_a_ref.wav](../codes/chapters/ch05/audio/ch05_speaker_a_ref.wav), female enrollment [ch05_speaker_b_ref.wav](../codes/chapters/ch05/audio/ch05_speaker_b_ref.wav), and their `0.92–1.62 s` overlap [ch05_overlap_two_talkers.wav](../codes/chapters/ch05/audio/ch05_overlap_two_talkers.wav) (also try Audio Pack v2 stereo barge-in [`duplex_bargein_yield_stereo.wav`](../assets/audio/v2/scenes/duplex_bargein_yield_stereo.wav)).

<a name="sec-4-4-4"></a>

### 4.4.4 Cocktail-Party Target Speaker Extraction (TSE / PSE / AV-TSE) & Anti-Hallucination

Diarization and SOT transcribe *everyone* in a meeting. Smart earbuds, classroom AI tablets, in-car assistants, and robots usually need the exact opposite: **isolate only the single target person talking to the device while crushing bystanders, television audio, and side conversations**. That is the job of **Target Speaker Extraction (TSE)**, **Personalized Speech Enhancement (PSE)**, and **Audio-Visual Target Speaker Extraction (AV-TSE)**. Unlike blind source separation, TSE eliminates permutation ambiguity and always emits one target stream—yet production deployment must clear three hard engineering gates.

**Gate 1: Injecting a 3–5 s voiceprint embedding into a streaming backbone.** Record `3–5 s` of clean enrollment audio (or the wake-word turn), compress it into a target embedding $\mathbf{e}_{\mathrm{tgt}}$ via a §4.4.1 encoder (`ReDimNet2`, `ECAPA-TDNN`, or `WavLM`), and condition hidden frames $\mathbf{h}_t$ through one of three mechanisms:

1. **Feature-Wise Linear Modulation (FiLM)**: Map $\mathbf{e}_{\mathrm{tgt}}$ into per-channel scale and bias vectors and apply elementwise modulation $\tilde{\mathbf{h}}_t = \boldsymbol{\gamma}(\mathbf{e}_{\mathrm{tgt}}) \odot \mathbf{h}_t + \boldsymbol{\beta}(\mathbf{e}_{\mathrm{tgt}})$. Compute overhead is near zero and strict causality holds natively, making FiLM ideal for CPU-only edge CNNs and state-space models (SpeakerBeam / VoiceFilter / SpEx).
2. **Frame-Level Cross-Attention**: Preserve the enrollment clip as a frame-level key/value sequence ($\mathbf{K}_{\mathrm{enr}}, \mathbf{V}_{\mathrm{enr}}$) rather than pooling into one vector. Each incoming mixture frame queries the closest enrollment vowel and formant habits dynamically, mitigating timbre drift across long and short utterances at the cost of per-layer cross-attention compute.
3. **Block-Causal KV Conditioning**: For streaming Transformer or UDiT enhancement backbones, precompute enrollment frames into a read-only static prefix KV cache pinned to the left of the timeline. As each new mixture chunk arrives, block-causal self-attention reuses that prefix with zero recomputation while advancing the rolling chunk cache—combining deep attention separation with strict single-chunk latency.

| Conditioning Mechanism | Compute & Memory Profile | Strictly Causal Streaming Fit | Target Backbone & Use Case |
|---|---|---|---|
| **FiLM Affine Modulation** | Elementwise multiply-add, negligible cost | Native strict causality (zero prefix cost) | Lightweight CNN / SSM on CPU earbuds and edge boxes |
| **Frame-Level Cross-Attention** | Per-layer attention against enrollment sequence | Causal (enrollment pre-encoded offline) | Captures fine vowel habits, resists duration timbre drift |
| **Block-Causal KV Conditioning** | Static read-only enrollment KV prefix | Strict block causality (zero prefix recompute) | Streaming Transformer / UDiT high-fidelity PSE |

**Gate 2: Audio-only PSE vs. zero-enrollment lip-guided AV-TSE (ASD + occlusion hold).** Audio-only PSE hits two real-world walls: walk-up visitors or new students have no pre-recorded voiceprint, and two same-gender speakers with close timbres can cause cosine similarity to hop onto the wrong person. Camera-equipped edge devices (AI tutoring tablets, smart glasses, embodied robots) therefore adopt **zero-enrollment lip-guided AV-TSE**:

- **Active Speaker Detection (ASD) locks identity without enrollment**: A lightweight face detector plus lip-region encoder aligns visual motion with incoming audio to determine whose lips move in sync with the active waveform—locking onto the on-camera target with zero prior voiceprint.
- **Post-lock occlusion hold prevents dropouts when looking down**: In real classrooms and meetings, speakers glance down at notes, turn sideways, or rest a hand near their chin. Hard frame-by-frame lip gating chops speech into choppy Morse code. Production AV-TSE instead runs a **four-state streaming state machine** paired with an **online acoustic prototype**:

```text
 [1] Unlocked ────(a)────> [2] Visual Lock ────(b)────> [3] Occlusion Hold
 (mute output)               │  ▲                           │         │
      ▲                      │  └────────────(c)────────────┘         │
      │                      │(d)                                     │(e)
      │                      ▼                                        │
      └────(f)────── [4] Silence Release < ───────────────────────────┘
                      (ramp gain smoothly to 0, killing bystander over-extraction)

(a) lips and audio in sync (high ASD): update online voiceprint prototype e_online
(b) face occluded / look-down / side profile: seamlessly extract via e_online
(c) face returns and lips re-sync
(d) confirmed lips closed (two-stage mouth-closed gate)
(e) timeout with no lip sync and timbre mismatch
(f) gain at zero: back to Unlocked
```

Once in `[2] Visual Lock`, the engine extracts target speech while updating an online speaker prototype $\mathbf{e}_{\mathrm{online}}$ from high-confidence frames. If the face vanishes or turns away, state `[3] Occlusion Hold` seamlessly hands extraction to $\mathbf{e}_{\mathrm{online}}$ so sentences finish unbroken. Once the target clearly closes their mouth—or occlusion times out with an acoustic mismatch—state `[4] Silence Release` ramps gain smoothly to zero so bystanders never leak into ASR.

**Gate 3: Non-target speaker rejection & target-silence gating against waveform hallucination.** In a cocktail party, one failure is far more dangerous than a missed word: **when the target stays silent and only bystanders or a TV are talking, a separator trained solely on two-talker overlaps often morphs the bystander's voice into the target's timbre (over-extraction / waveform hallucination)**. Feeding fabricated target speech into downstream ASR or a voice agent executes someone else's command! Production deployment locks down three defenses:

1. **Promote target-silent interference to a first-class benchmark**: Standard `SI-SDR` on active overlaps completely hides over-extraction. Build a dedicated **non-target rejection suite** (target silent + active interfering talkers or TV) graded by **residual energy suppression (`> 25–35 dB` target)** and **zero downstream ASR false wakes**.
2. **Train with target-silent negatives + deploy dual-stage silence gating**: Mix "interferer only, all-zero target" clips directly into training batches so the network learns to output legal silence. At runtime, add lightweight **dual-stage silence gating** (target voiceprint confidence + VAD for PSE; dual-stage closed-mouth ASD for AV-TSE) that smoothly drives gain to zero whenever the target is inactive.
3. **Layer with spatial arrays and ASR anti-hallucination**: On multi-mic hardware, apply [Chapter 18 §18.1.2](18_spatial-array-enhancement-bridge.md#sec-18-1-2) ("array first, codec second") spatial beamforming first, feed the cleaned beam into PSE or AV-TSE, and guard downstream ASR with §4.2.3 VAD and subspace projection.

Verify the gain math in pure integers across two channels—channel 1 carrying target speech (amplitude `10`) and channel 2 carrying a bystander (amplitude `10`). When the target speaks, FiLM applies $\boldsymbol{\gamma} = [2, 0], \boldsymbol{\beta} = [0, 0]$, boosting the target to **`20`** and zeroing the bystander to **`0`**. When the target stays silent, suppose over-extraction leaks amplitude `2` from the bystander (only `14 dB` below `10`, still loud enough to trigger false ASR). Engaging the dual-stage silence gate ($g_{\mathrm{gate}} = 0.05$) crushes residual amplitude down to **`0.1`**, achieving **`40 dB` deep suppression** and zero ASR hallucination.

| Approach | Prerequisites | Cocktail-Party Strength | Primary Failure Mode & Required Guard |
|---|---|---|---|
| **Audio-Only PSE (Enrolled)** | `3–5 s` enrollment clip | No camera needed, low edge compute, FiLM / block-causal KV | Same-gender timbre swap & target-silent over-extraction → silent negatives + voiceprint gate |
| **Zero-Enrollment AV-TSE** | Front camera + lip view | Zero enrollment, immune to similar timbres, locks on-camera talker | Dropouts on look-down/occlusion → 4-state occlusion hold + dual-stage closed-mouth gate |
| **Diarization / SOT** | None (keeps all talkers) | Full multi-party transcript & timestamps for meeting minutes | Does not isolate one clean audio stream → audit jointly with `DER` and `tcpWER` |

<a id="omni-mini-3"></a>

> **Micro-Simulator · Omni-Mini Milestone 3 / 9 (Day 5 · Single-Stream ASR)**: Continuing from [Chapter 3 Milestone 2](03_neural-codecs-tokenizers.md#omni-mini-2), test CTC and 2D lattices in §4.1.3's Sim-04, then run `.venv/bin/python scripts/omni_lab.py run E04-02` and complete `codes/chapters/ch05/student/stubs.py::todo_e05_02_ctc_prefix_marginal`. Next stop: [Chapter 5 Milestone 4](05_tts-speech-generation.md#omni-mini-4) to build 1D flow-matching synthesis.

---

<a name="sec-4-5"></a>

## 4.5 Failure-Boundary Ledger & Workbook

<a name="sec-4-5-1"></a>

### 4.5.1 Chapter Failure-Boundary Ledger

| Mechanism | Falsifiable Failure Boundary | Engineering Remedy / Alternative |
|---|---|---|
| **CTC Greedy Decoding** | Outputs empty string (`21.6%`) on the 3-frame `[6, 4]` matrix, missing `"a"` at `68.8%` marginal probability | Use Eq. `(4-2)` prefix beam search, or switch to RNN-T / TDT |
| **RNN-T / TDT** | Enters infinite vertical emit loops in noise without a cap; oversized TDT skips drop short function words | Enforce `max_symbols_per_step` and `D_max = 4`; use Hybrid for heavy semantics |
| **Hotword Biasing** | `> 500` prompt entries dilute attention; shallow-fusion bonuses exceeding normal acoustic margins trigger FPs | Trie exit rollback, TCPGen (Eq. 4-7), or top-$K$ retrieval recall |
| **Ungated AED / LLM-ASR** | Loses acoustic anchor (`AUDIORATIO < 0.2`) past `10 s` silence, hallucinating `> 50%–80%` | Cascade neural VAD + disable noisy carry-over + Calm-Whisper / Eq. `(4-8)` projection |
| **Post-ASR Text Layer** | Missing `FORBID-ITN` corrupts idioms; missing LCP or allowlist causes flicker or strips valid doubles | Enforce `REQUIRE/FORBID-ITN`, LCP (Eq. 4-9), and reduplication allowlist |
| **Simul-ST & Multi-Talker Eval** | Classic `AL` games negative; single-talker clustering hits `16.7%` DER floor at `20%` overlap | Standardize on `LAAL + BLASER 2.0`, arrival-sorted diarization, and `tcpWER` |
| **TSE / PSE / AV-TSE** | Overlap-only training morphs bystanders into target voice during target silence; unbuffered AV drops on look-down | Mix target-silent negatives + dual-stage silence gating + 4-state occlusion hold |

> **Baton → Chapter 5**: We have now completed the full single-stream listening stack—from the 5-frame `"book"` blank puzzle to flicker-free post-ASR text and hallucination-proof cocktail-party speaker extraction. Transcription is a many-to-one mapping that collapses acoustic variety into one text string; our next milestone flips the arrow completely. [Chapter 5 · Speech Synthesis, Zero-Shot Cloning, Flow Matching & Conversational TTS](05_tts-speech-generation.md) tackles the expressive one-to-many inverse problem—turning plain text plus a 3-second prompt into natural, low-latency, non-skipping human speech, paired with a Pre-TTS text layer strictly inverse to this chapter's post-ASR guardrails.

### Hands-On Micro-Toys & Standalone Workbook (E04-01–E04-20, 20 Exercises, including CAP-04)

> To keep the core chapter focused on intuition and principles without spoiling solutions inline, all **20 zero-GPU exercises (`E04-01–E04-20`)** and the standalone system design capstone **`CAP-04`** live in Volume III.
>
- **10-Second Audible Collapse Micro-Toy (`toy04`)**: Run `.venv/bin/python scripts/omni_lab.py toy 04` to compare CTC greedy collapse against forward-DP marginalization and silence repetition hallucinations (supports `--in your_voice.wav` and `--student`).
- **Open full workbook & solutions**: [Chapter 4: ASR, Post-ASR Text, Simultaneous Translation & Speaker Intelligence Workbook (20 exercises, including CAP-04)](../exercises_en/ex04_asr-translation-speaker.md) · [CAP-04 System Design Capstone](../exercises_en/ex04_asr-translation-speaker.md#cap-04)
- **Verify student implementation**: `.venv/bin/python scripts/omni_lab.py check E04-01` or `check ch04`

## Further Reading & Core References

1. **CTC, RNN-T & TDT**: Graves, A. et al. (2006), *CTC* (ICML 2006); Graves, A. (2012), *RNN-T* (`arXiv:1211.3711`); Xu, H. et al. (2023), *TDT* (`arXiv:2304.06795`).
2. **Encoders, AED & Active ASR Pillars**: Conformer (`arXiv:2005.08100`); FastConformer (`arXiv:2305.05084`); Whisper (`arXiv:2212.04356`); WhisperX (`arXiv:2303.00747`); SLAM-ASR (`arXiv:2402.08846`); Seed-ASR (`arXiv:2407.04675`); FireRedASR2S (`arXiv:2603.10420`); Parakeet-TDT v3 (`arXiv:2509.14128`); Qwen3-ASR & ForcedAligner (`arXiv:2601.21337`); Granite 5.0 TurboCTC (`arXiv:2609.20104`); Cohere Transcribe 2 (`arXiv:2612.19230`).
3. **Streaming, Hotword Biasing, Hallucinations & Post-ASR Text**: CIF (`arXiv:1905.11235`); CUSIDE (`arXiv:2203.16758`); SpeechLLM-XL (`arXiv:2410.03752`); NIM4-ASR (`arXiv:2604.18105`); TCPGen (`arXiv:2109.00627`); Careless Whisper (`arXiv:2402.08021`); Calm-Whisper (`arXiv:2505.12969`); Hallucination Space Projection (`arXiv:2609.04561`); DF-ASR ITN (`arXiv:2609.02901`); CrisperWhisper (`arXiv:2408.16589`).
4. **Code-Switching & Simultaneous Translation**: Wait-$k$ (`arXiv:1810.08398`); LAAL (`arXiv:2206.05807`); AlignAtt (`arXiv:2305.11408`); EMMA (`arXiv:2312.04515`); SimulEval (`arXiv:2007.16193`); CoVoST 2 (`arXiv:2007.10310`); CVSS (`arXiv:2201.03713`); FLEURS / FLEURS-R (`arXiv:2205.12446`, `2408.06227`); SeamlessStreaming (`arXiv:2312.05187`); BLASER 2.0 (ACL `2024.findings-emnlp.943`); Hibiki / Hibiki-Zero (`arXiv:2502.03382`, `2602.11072`); Seed-LiveInterpret 2.0 (`arXiv:2507.17527`); Vevo (`arXiv:2502.07243`).
5. **Speaker Verification, Diarization & Multi-Talker Evaluation**: AAM-Softmax (`arXiv:1801.07698`); ECAPA-TDNN (`arXiv:2005.07143`); WavLM (`arXiv:2110.13900`); WeSpeaker (`arXiv:2210.17016`); ReDimNet2 (`arXiv:2603.11841`); EEND (`arXiv:1909.05952`); DiariZen (`arXiv:2409.09408`); Sortformer & Streaming Sortformer (`arXiv:2409.06656`, `2507.18446`); SOT (`arXiv:2003.12687`); MeetEval (`arXiv:2307.11394`).
