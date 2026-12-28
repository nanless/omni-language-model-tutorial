# Companion Workbook · Chapter 8 · ASR Engineering, Word-Level Forced Alignment, Failure Diagnostics, and Simultaneous Speech Translation

🌐 [简体中文](../exercises/ex08_asr-engineering-alignment-and-st.md) ｜ **English**

> This standalone solutions workbook (Volume VII) accompanies [Chapter 8 · ASR Engineering, Word-Level Forced Alignment, Failure Diagnostics, and Simultaneous Speech Translation](../chapters_en/08_asr-engineering-alignment-and-st.md). It covers all **12 registered zero-GPU exercises** (`E08-01`–`E08-12`, spanning hotwords, simultaneous translation, CTC alignment, WER normalization, Mimi receptive fields, and 5 v3 checks). Exercise `E08-03` also includes a student stub verifier (`python3 scripts/omni_lab.py check E04-13 --lang en`), and all figures are verified in pure NumPy against the `G14` and `G15` kernels.

## Quick Reference for All 12 Exercises

| Exercise | Tier | CLI Runner ID | Student Stub Check | Core Concept |
| :---: | :---: | :--- | :--- | :--- |
| [`E08-01`](#e08-01) | T2 | `E04-07` | — | Hotword shallow-fusion rescue, over-biasing, and TCPGen |
| [`E08-02`](#e08-02) | T4 | `E04-12` | — | Wait-$k$ schedule and SOV-to-SVO verb blind spot |
| [`E08-03`](#e08-03) | T4 | `E04-13` | `omni_lab.py check E04-13 --lang en` | `AL_hyp / AL_ref / LAAL` and batch-burst counterexample |
| [`E08-04`](#e08-04) | T4 | `E04-14` | — | Singularity-free EMMA attention and Hibiki delay streams |
| [`E08-05`](#e08-05) | T1 | `E21-11` | — | Reversed CTC blank collapse erasing double letters |
| [`E08-06`](#e08-06) | T1 | `E21-15` | — | Text-normalization switches causing `100 pp` phantom WER |
| [`E08-07`](#e08-07) | T2 | `E00-07` | — | Mimi `25 Hz` 10-layer SEANet exact receptive field |
| [`E08-08`](#e08-08) | T1 | `V3-E08-08` | — | 14-mode ASR failure taxonomy and count conservation |
| [`E08-09`](#e08-09) | T2 | `V3-E08-09` | — | ITN 11-digit conservation safety guard |
| [`E08-10`](#e08-10) | T3 | `V3-E08-10` | — | TCPGen trie biasing and `<OOB>` mass conservation |
| [`E08-11`](#e08-11) | T3 | `V3-E08-11` | — | CTC-Viterbi forbidden `<blank>` skip verification |
| [`E08-12`](#e08-12) | T4 | `V3-E08-12` | — | Closed-form Wait-$k$ `AL` for simultaneous translation |

### Bidirectional Map: End-of-Chapter Questions and Workbook CLI Solutions

| Chapter Question | Core Topic in Chapter 8 | Mapped CLI Solution | Coverage Note |
| :--- | :--- | :--- | :--- |
| [`q-e08-01`](../chapters_en/08_asr-engineering-alignment-and-st.md#q-e08-01) | `G15` 4-frame `"ab"` and `"aa"` CTC Viterbi by hand | [`E08-11`](#e08-11) | Notes below verify tied optimal `"ab"` paths and `-7.0` `"aa"` score |
| [`q-e08-02`](../chapters_en/08_asr-engineering-alignment-and-st.md#q-e08-02) | `G14` TCPGen `<OOB>` return over a 3-token base | [`E08-10`](#e08-10) | CLI uses 2 tokens; notes below solve $P_{\mathrm{base}}=[0.10, 0.20, 0.70]$ |
| [`q-e08-03`](../chapters_en/08_asr-engineering-alignment-and-st.md#q-e08-03) | STM/CTM column bug and confidence rescoring trigger | See supplementary notes below | Standalone audit of `240 ms` overlap and rescoring trigger |
| [`q-e08-04`](../chapters_en/08_asr-engineering-alignment-and-st.md#q-e08-04) | Three post-ASR text hygiene traps | See supplementary notes below | Standalone walkthrough (related to `E06-08 / E07-02`) |
| [`q-e08-05`](../chapters_en/08_asr-engineering-alignment-and-st.md#q-e08-05) | Targeted 14-mode production failure triage | [`E08-08`](#e08-08) | Notes below map alerts to §8.3 Cases `1 / 4 / 12` |
| [`q-e08-06`](../chapters_en/08_asr-engineering-alignment-and-st.md#q-e08-06) | `8 s` German-to-English `LAAL` and commercial comparison | [`E08-03`](#e08-03), [`E08-12`](#e08-12) | CLI uses `10 s`; notes below compute `8 s` Systems A/B and licenses |

---

<a id="e08-01"></a>

### E08-01: Hotword Trie Shallow-Fusion Rescue, Over-Biasing, and TCPGen Gating

**Type**: T2 Derivation · Exact Algorithm | **CLI**: `python3 scripts/omni_lab.py run E04-07 --trace`

**Problem**: Over vocabulary `{0:∅, 1:p, 2:a, 3:r, 4:b}` with hotword `"par"` (`[1,2,3]`): (1) compare outputs across $\beta_{\mathrm{hw}} \in \{0.0, 0.5, 2.0\}$ on an ambiguous clip (first-frame `'b'` `0.48` vs. `'p'` `0.38`) and a crisp `"bar"` (`0.89` vs. `0.04`); (2) with $p_{\mathrm{gen}} = 0.4$, base `[0.05, 0.15, 0.10, 0.10, 0.60]`, and pointer `[0, 0.95, 0.05, 0, 0]`, compute the fused distribution and $P(\mathrm{p})$.

$$
P_{\mathrm{final}}(w) = p_{\mathrm{gen}} P_{\mathrm{base}}(w) + (1 - p_{\mathrm{gen}}) P_{\mathrm{ptr}}(w) \tag{S8-1}
$$

Here, $P_{\mathrm{base}}(w)$ and $P_{\mathrm{ptr}}(w)$ denote the base-model and pointer-branch distributions, and $p_{\mathrm{gen}} \in [0, 1]$ is the base mixing weight.

<details><summary>Worked Solution and Numerical Verification</summary>

First-frame acoustic log-odds margins are `0.2336` and `3.1023` respectively. Setting $\beta_{\mathrm{hw}} = 0.5$ (`+1.5` over 3 symbols) rescues ambiguous `"par"` with zero false triggers on crisp `"bar"`; raising $\beta_{\mathrm{hw}} = 2.0$ (`+6.0 > 3.1023`) hijacks crisp `"bar"` into `"par"`. TCPGen yields **`P(p) = 0.4 × 0.15 + 0.6 × 0.95 = 0.63`** and full distribution `[0.02, 0.63, 0.07, 0.04, 0.24]`, summing exactly to **`1.0`**.

</details>

**Common Pitfall**: Fixed-weight shallow fusion has no shut-off valve; once cumulative bias exceeds the acoustic log-odds of common words, ordinary vocabulary is hijacked into rare hotwords.

---

<a id="e08-02"></a>

### E08-02: Wait-$k$ Schedule and SOV-to-SVO Verb Blind-Spot Arithmetic

**Type**: T4 System · Exact Algorithm | **CLI**: `python3 scripts/omni_lab.py run E04-12 --trace`

**Problem**: A 6-chunk Japanese SOV utterance (clause-final verb in chunk 6, chunk size `320.0 ms`) translates to an SVO target requiring the verb at step `2`. Using $g(t) = \min(k+t-1, |\mathbf{X}|)$, find the visible source prefix at $t = 2$ for $k \in \{1, 3, 5\}$ and the first-word waiting delay at $k = 5$.

<details><summary>Worked Solution and Numerical Verification</summary>

For $k = 1$ and $k = 3$, $g(2) = 2$ and $4 < 6$, leaving both schedules blind to the source verb. Only $k = 5$ reaches $g(2) = 6$ to eliminate the blind spot, but it forces first-word waiting latency up to $5 \times 320.0 = \mathbf{1{,}600.0\ \mathrm{ms}}$.

</details>

**Common Pitfall**: Static Wait-$k$ cannot satisfy low initial latency and long-range verb reordering simultaneously; production systems adopt adaptive read/write policies such as `AlignAtt` or `EMMA`.

---

<a id="e08-03"></a>

### E08-03: `AL_hyp`, `AL_ref`, and `LAAL` Length Correction Plus Batch-Burst Counterexample

**Type**: T4 System · Exact Algorithm | **CLI**: `python3 scripts/omni_lab.py run E04-13 --trace` | **Stub Check**: `python3 scripts/omni_lab.py check E04-13 --lang en`

**Problem**: Given source duration $|\mathbf{X}| = 10.0\ \mathrm{s}$ and reference length $|\mathbf{y}^*| = 10$, evaluate all three lagging metrics for: (1) over-generation $|\mathbf{y}| = 20, d(t) = 0.5t$; (2) under-generation $|\mathbf{y}| = 5, d(t) = t$; (3) equal-length Wait-3 ($|\mathbf{y}| = 10, d(t) = \min(t+2, 10)$); and (4) the `5 s` batch-burst counterexample.

$$
\mathrm{LAAL} = \frac{1}{\tau}\sum_{t=1}^{\tau}\left(d(t) - \frac{t-1}{\gamma_{\mathrm{laal}}}\right), \qquad \gamma_{\mathrm{laal}} = \frac{\max(|\mathbf{y}|, |\mathbf{y}^*|)}{|\mathbf{X}|} \tag{S8-2}
$$

Here, $d(t)$ denotes the emission timestamp of target word $t$, $\tau$ is the cutoff step where $d(t) \ge |\mathbf{X}|$ first holds, and $\gamma_{\mathrm{laal}}$ divides the larger of hypothesis and reference lengths by source duration.

<details><summary>Worked Solution and Numerical Verification</summary>

(1) Over-generation: legacy $\mathrm{AL}_{\mathrm{ref}} = -4.25\ \mathrm{s}$ falsely rewards padding, whereas $\mathrm{LAAL} = \mathrm{AL}_{\mathrm{hyp}} = \mathbf{+0.50\ \mathrm{s}}$. (2) Under-generation: $\mathrm{AL}_{\mathrm{hyp}} = -1.00\ \mathrm{s}$, while $\mathrm{LAAL} = \mathrm{AL}_{\mathrm{ref}} = \mathbf{+1.00\ \mathrm{s}}$. (3) Equal-length Wait-3 ($t_{\mathrm{cut}} = 8$): all three agree at **`+3.00 s`**. (4) In the `5 s` batch-burst counterexample, all three still score `-0.20 s`.

</details>

**Common Pitfall**: Legacy `AL_ref` rewards verbose filler generation with negative latency; even with `LAAL`, pair mean lag with tail-latency percentiles to catch bursty batch dumps.

---

<a id="e08-04"></a>

### E08-04: Singularity-Free EMMA Monotonic Attention and Hibiki Delay Streams

**Type**: T4 System · Exact Algorithm | **CLI**: `python3 scripts/omni_lab.py run E04-14 --trace`

**Problem**: (1) Starting from $\alpha_{0,1} = 1$ and $\alpha_{0,j} = 0\ (j \ge 2)$, run EMMA recurrence over zero-containing step-probability matrix $\mathbf{p}$ with rows `[0, 0.8, 0.5, 0.9]`, `[0, 0.2, 0.7, 0.9]`, and `[0, 0, 0.3, 0.95]` to compute row sums and conditional expected source positions. (2) Find the `12.5 Hz` Mimi frame duration and the $\Delta_{\mathrm{ac}} = 2$ frame offset.

$$
\alpha_{i,j} = p_{i,j}\sum_{k=1}^{j} \alpha_{i-1,k}\prod_{m=k}^{j-1}(1 - p_{i,m}) \tag{S8-3}
$$

Here, $p_{i,j}$ denotes the emission probability at source index $j$ for target step $i$, and $\alpha_{i,j}$ is the division-free expected monotonic attention weight.

<details><summary>Worked Solution and Numerical Verification</summary>

Row probability sums are **`0.99`**, **`0.9588`**, and **`0.92103`** with zero `NaN` singularities, and conditional expected source positions advance monotonically along **`2.2828 → 3.1260 → 3.7792`**. At `12.5 Hz`, each Mimi frame spans **`80.0 ms`**, so a 2-frame acoustic delay equals **`160.0 ms`**.

</details>

**Common Pitfall**: Earlier MMA recurrences divide by $p_{i,j-1}$ and immediately trigger `0/0` `NaN` explosions on zero-probability columns; production implementations must use division-free EMMA.

---

<a id="e08-05"></a>

### E08-05: Reversed CTC Blank-Collapse Order Erasing Double Letters

**Type**: T1 Warm-Up · Exact Algorithm | **CLI**: `python3 scripts/omni_lab.py run E21-11 --trace`

**Problem**: Decode four CTC paths (`_` denotes $\varnothing$): `["a","a","_"]`, `["a","_","a"]`, `["h","e","l","l","_","l","o"]`, and `["b","o","_","o","k"]`, contrasting canonical order (merge consecutive duplicates first, then remove blanks) against the reversed order.

<details><summary>Worked Solution and Numerical Verification</summary>

Canonical CTC collapse produces `"a"`, `"aa"`, `"hello"`, and `"book"` (`4/4` exact). Removing blanks before deduplication destroys every double-letter barrier, misdecoding `"a"`, `"a"`, `"helo"`, and `"bok"`—failing **`3`** of `4` paths.

</details>

**Common Pitfall**: The CTC blank $\varnothing$ acts as a separator between identical adjacent symbols rather than ordinary silence; post-processing must deduplicate first and drop blanks second.

---

<a id="e08-06"></a>

### E08-06: Text-Normalization Switches Creating `100 pp` Phantom WER Swings

**Type**: T1 Warm-Up · Exact Algorithm | **CLI**: `python3 scripts/omni_lab.py run E21-15 --trace`

**Problem**: Compare four normalization tiers on the `E21-15` pair: reference `"In 2026, Dr. Lee is going to buy the color kit for USD 20."` (stored in the runner with the single currency-token form of twenty dollars so raw word count is $N = 13$) versus transcript `"in two thousand twenty six uh doctor lee is gonna buy the colour kit for twenty dollars"`.

<details><summary>Worked Solution and Numerical Verification</summary>

Exact raw matching scores **`100.00%`** (`S=9, D=0, I=4`); basic lowercasing and punctuation stripping drops WER to **`84.62%`**; generic `whisper_style_normalize` lowers it to **`28.57%`** (expanding the single currency token into two words `twenty dollars`, shifting $N$ to `14` and creating a **`71.43 pp`** swing); finally, 7 custom per-sentence regexes (an anti-pattern) push WER artificially to **`0.00%`** (a **`100.00 pp`** swing).

</details>

**Common Pitfall**: Cross-model WER tables that do not pin an identical normalizer version can fabricate tens to `100` percentage points of illusory gain purely from regex differences.

---

<a id="e08-07"></a>

### E08-07: Mimi `25 Hz` 10-Layer SEANet Receptive Field and `12.5 Hz` Total Stride

**Type**: T2 Derivation · Exact Algorithm | **CLI**: `python3 scripts/omni_lab.py run E00-07 --trace`

**Problem**: Mimi (`24 kHz`) stacks 10 causal SEANet convolutions `[(7,1), (3,1), (8,4), (3,1), (10,5), (3,1), (12,6), (3,1), (16,8), (3,1)]`, followed by a `(4, 2)` tail layer reaching `12.5 Hz`. Compute pre-tail stride $S_{\mathrm{pre}}$, convolutional receptive field $R_{\mathrm{pre}}$, and total stride $S_{\mathrm{tot}}$.

$$
R_l = R_{l-1} + (k_l - 1) S_{l-1}, \qquad S_l = S_{l-1}\,s_l \tag{S8-4}
$$

Here, $R_0 = S_0 = 1$, $k_l$ and $s_l$ denote kernel width and stride at layer $l$, $R_l$ is the cumulative sample receptive field, and $S_l$ is cumulative stride.

<details><summary>Worked Solution and Numerical Verification</summary>

Pre-tail stride is $S_{\mathrm{pre}} = 4 \times 5 \times 6 \times 8 = \mathbf{960}$ (`25.0 Hz`). Receptive field reaches `560` samples after layer 8, adds `1,800` samples at layer 9 (`2,360`), and adds `2 × 960 = 1,920` samples at layer 10 `(3, 1)` for a total of $R_{\mathrm{pre}} = \mathbf{4{,}280}$ samples (**`178.3333 ms`**). Including the final stride-2 layer gives $S_{\mathrm{tot}} = 960 \times 2 = \mathbf{1{,}920}$ (**`12.5 Hz`**).

</details>

**Common Pitfall**: Deep stride-1 residual or tail convolutions multiply by a large accumulated stride (`960`) and contribute nearly half the receptive field; never drop them during hand checks.

---

<a id="e08-08"></a>

### E08-08: 14-Mode Systematic ASR Failure Taxonomy and Count Conservation

**Type**: T1 Warm-Up · Failure Triage | **CLI**: `python3 scripts/omni_lab.py run V3-E08-08 --trace`

**Problem**: Classify the 6 diagnostic cases in `V3-E08-08` (homophone substitution, 2 OOV proper nouns, number formatting, silence hallucination loop, and onset truncation) under the 14-mode ASR taxonomy, verifying count conservation, active error modes, and top mode.

<details><summary>Worked Solution and Numerical Verification</summary>

The 14 canonical modes span `homophone_sub / entity_oov / number_format / code_switch / word_boundary_merge / word_boundary_split / onset_truncation / tail_deletion / hallucination_loop / background_bleed / crosstalk_overlap / accent_shift / punctuation_drift / disfluency_drop`. Running the classifier confirms `total_classified = 6 == 6` (`conservation_exact = True`), `5` active modes, and dominant mode **`entity_oov`** (`2` occurrences).

</details>

**Common Pitfall**: Retraining an entire ASR model before running conserved error triage turns front-end VAD or hotword-trie fixes (`hallucination_loop`, `entity_oov`) into expensive wasted cycles.

---

<a id="e08-09"></a>

### E08-09: Inverse Text Normalization 11-Digit Conservation Safety Guard

**Type**: T2 Derivation · Safety Guard | **CLI**: `python3 scripts/omni_lab.py run V3-E08-09 --trace`

**Problem**: For the spoken 11-digit phone number `"one three eight zero zero one three eight zero zero zero"`, verify lossless ITN formatting and check that the digit-conservation guard blocks a corrupted 10-digit string missing the trailing zero.

<details><summary>Worked Solution and Numerical Verification</summary>

Lossless ITN outputs the 11-digit string **`"13800138000"`** (`expected_digit_count = 11`), which passes verification (`safe_itn_passed = True`). When a generative ITN step drops the final zero to produce 10 digits, the guard rejects it immediately (`corrupt_itn_rejected = True`).

</details>

**Common Pitfall**: Letting an unconstrained generative LLM format phone numbers, currency, or OTP codes silently drops repeated zeros; always place a deterministic digit-sequence conservation guard downstream.

---

<a id="e08-10"></a>

### E08-10: TCPGen Prefix-Trie Biasing and `<OOB>` Escape-Gate Conservation

**Type**: T3 Experiment · Exact Algorithm | **CLI**: `python3 scripts/omni_lab.py run V3-E08-10 --trace`

**Problem**: At $P_{\mathrm{base}} = [0.1, 0.9]$, $p_{\mathrm{gen}} = 0.5$, $p_{\mathrm{oob}} = 0.1$, and $p_{\mathrm{ptr}}(\mathrm{hot}) = 0.8$, compute $P_{\mathrm{final}}(\mathrm{hot})$ and verify exact normalization to `1.0`. Confirm `argmax` switching in kernel `G14` across active-hotword and `<OOB>`-escape regimes.

$$
P_{\mathrm{final}}(w) = \left(1 - p_{\mathrm{gen}} + p_{\mathrm{gen}}\,p_{\mathrm{oob}}\right)P_{\mathrm{base}}(w) + p_{\mathrm{gen}}\,P_{\mathrm{ptr}}(w) \tag{S8-5}
$$

Here, $p_{\mathrm{gen}}$ denotes the pointer-branch entry weight and $p_{\mathrm{oob}}$ is the out-of-biasing escape probability whose mass $p_{\mathrm{gen}}\,p_{\mathrm{oob}}$ flows losslessly back into $P_{\mathrm{base}}(w)$.

<details><summary>Worked Solution and Numerical Verification</summary>

Effective base weight is `1 - 0.5 + 0.05 = 0.55`, giving $P_{\mathrm{final}}(\mathrm{hot}) = 0.55 \times 0.1 + 0.5 \times 0.8 = \mathbf{0.455}$ and residual mass `0.545` (exact sum **`1.0`**). In `G14`, an active hotword flips `argmax` from `5` to `1`, whereas `<OOB>` escape preserves base `argmax = 5` (sum `1.0`), preventing false triggers.

</details>

**Common Pitfall**: Returning $p_{\mathrm{oob}}$ without multiplying by $p_{\mathrm{gen}}$ causes the final distribution to sum below `1.0` and systematically skews beam-search log-probabilities.

---

<a id="e08-11"></a>

### E08-11: CTC-Viterbi Forced Alignment Forbidden `<blank>` Skip (`'aa'` vs. `'ab'`)

**Type**: T3 Experiment · Exact Algorithm | **CLI**: `python3 scripts/omni_lab.py run V3-E08-11 --trace`

**Problem**: Using kernel `G15`, verify the optimal 4-frame CTC-Viterbi state path, token sequence, and total score for repeated target `'aa'`, and compare the state-`2` (`<blank>`) transition rule between repeated `'aa'` and distinct `'ab'`.

$$
\delta_t(s) = \ell_t(z_s) + \max_{s' \in \mathcal{P}(s)} \delta_{t-1}(s'), \qquad \mathcal{P}(s) = \begin{cases} \{s, s-1\}, & z_s = \varnothing \text{ or } z_s = z_{s-2} \\ \{s, s-1, s-2\}, & \text{otherwise} \end{cases} \tag{S8-6}
$$

Here, $\delta_t(s)$ denotes the best cumulative log-score at frame $t$ and expanded state $s$, $\ell_t(z_s)$ is the emission log-probability, and $\mathcal{P}(s)$ bans skipping the intermediate blank whenever $z_s = z_{s-2}$.

<details><summary>Worked Solution and Numerical Verification</summary>

For 4-frame `'aa'`, the optimal state path is `aa_state_path = [0, 1, 2, 3]` with token sequence `[0, 1, 0, 1]` and total score **`-4.0`** (state `0` cleanly absorbs leading silence). On the compressed 3-frame check, `'aa'` must visit the blank and scores **`-7.0`**, while distinct `'ab'` skips state `2` and scores **`-3.0`** (`distinct_allows_blank_skip = True`).

</details>

**Common Pitfall**: Omitting the $z_s = z_{s-2}$ skip ban collapses double letters into a single token, while plain DTW absorbs leading silence into the first word's timestamp span.

---

<a id="e08-12"></a>

### E08-12: Closed-Form Wait-$k$ Average Lagging (`AL`) for Simultaneous Speech Translation

**Type**: T4 System · Closed-Form Calculation | **CLI**: `python3 scripts/omni_lab.py run V3-E08-12 --trace`

**Problem**: For equal-length sequences $|\mathbf{X}| = |\mathbf{y}| = 10$ ($r = 1.0$) under Wait-$k$ policy $g(t) = \min(k + t - 1, 10)$, compute exact Average Lagging `AL` at $k \in \{1, 3, 5\}$.

$$
\mathrm{AL}(g) = \frac{1}{\tau}\sum_{t=1}^{\tau}\left(g(t) - \frac{t - 1}{r}\right), \qquad \tau = \min\left\{t \ge 1 : g(t) \ge |\mathbf{X}|\right\} \tag{S8-7}
$$

Here, $r = |\mathbf{y}| / |\mathbf{X}|$ denotes the target-to-source length ratio, and $\tau$ is the cutoff step when the source is first fully read.

<details><summary>Worked Solution and Numerical Verification</summary>

With $r = 1.0$ and $1 \le k \le 10$, every step $1 \le t \le \tau = 11 - k$ satisfies $g(t) - (t - 1) = k$, so `AL` equals $k$ identically: `al_wait_1 = 1.0`, `al_wait_3 = 3.0`, and `al_wait_5 = 5.0` steps, increasing strictly monotonically.

</details>

**Common Pitfall**: Averaging past the cutoff step $\tau$ once the entire source has been read artificially dilutes measured lagging.

---

## Supplementary Notes on End-of-Chapter Questions

This section completes step-by-step arithmetic and triage keys for all 6 end-of-chapter problems in [Chapter 8 §8.5](../chapters_en/08_asr-engineering-alignment-and-st.md#sec-8-5).

- **[`q-e08-01`](../chapters_en/08_asr-engineering-alignment-and-st.md#q-e08-01) (`G15` 4-Frame `"ab"` and `"aa"` CTC Viterbi by Hand)**:
  <details><summary>Expand Supplementary Solution and Arithmetic</summary>

  1. **Target `"ab"`** (expanded states `[0:<blank>, 1:a, 2:<blank>, 3:b, 4:<blank>]`): distinct tokens allow jumping from state `1` to state `3`, so `[0, 1, 3, 3]` (spans `a:[1,1], b:[2,3]`) and `[0, 1, 1, 3]` (spans `a:[1,2], b:[3,3]`) tie at total score `-1 - 1 - 1 - 1 = -4.0` (`G15` selects `[0, 1, 3, 3]`).
  2. **Target `"aa"`** (with `t=3` set to `[-4, -1, -4]`): identical letters cannot skip state `2` (`<blank>`), forcing frame `t=2` through `<blank>` (`-4`). The unique optimal path is **`[0, 1, 2, 3]`** (tokens `[0, 1, 0, 1]`), total score **`-7.0`**, with exact spans `a1:[1,1]` and `a2:[3,3]`. Plain monotonic DTW lacks a leading blank state and pulls `t=0` silence into the first token span.

  </details>

- **[`q-e08-02`](../chapters_en/08_asr-engineering-alignment-and-st.md#q-e08-02) (`G14` TCPGen Three-Token `<OOB>` Mass-Return Check)**:
  <details><summary>Expand Supplementary Solution and Arithmetic</summary>

  Given $P_{\mathrm{base}} = [0.10, 0.20, 0.70]$, $\mathcal{Y}_{\mathrm{valid}} = \{1\}$, and $p_{\mathrm{ptr\_gate}} = 0.50$:

  - **Case (1) (token `1` at `0.90`, `<OOB>` at `0.10`)**: $P_{\mathrm{gen}} = 1 - 0.50 + 0.50 \times 0.10 = \mathbf{0.55}$; scaled pointer $\tilde{P}_{\mathrm{ptr}} = [0.00, 0.45, 0.00]$; final distribution $P_{\mathrm{final}} = 0.55 \times [0.10, 0.20, 0.70] + [0, 0.45, 0] = \mathbf{[0.055,\; 0.560,\; 0.385]}$ (sum `1.000`; hotword `1` wins).

  - **Case (2) (token `1` at `0.04`, `<OOB>` at `0.96`)**: $P_{\mathrm{gen}} = 1 - 0.50 + 0.50 \times 0.96 = \mathbf{0.98}$; $\tilde{P}_{\mathrm{ptr}} = [0.00, 0.02, 0.00]$; $P_{\mathrm{final}} = \mathbf{[0.098,\; 0.216,\; 0.686]}$ (sum `1.000`; base token `2` stays dominant, safely preventing over-biasing).

  </details>

- **[`q-e08-03`](../chapters_en/08_asr-engineering-alignment-and-st.md#q-e08-03) (STM/CTM Column Parsing Bug and Rescoring Trigger)**:
  <details><summary>Expand Supplementary Solution and Arithmetic</summary>

  1. **True end times and overlap**: CTM columns 3 and 4 store `(Begin_Time, Duration)`. Entry `thousand` spans `[356.810, 357.120]` s and `yeah` spans `[356.860, 357.100]` s. Their intersection is `[356.860, 357.100]`, giving an exact overlap of **`240 ms`** (with confidences simultaneously dipping to `0.38` and `0.41`).
  2. **Failure mode and trigger**: Treating column 4 (`0.310 / 0.240`) as an end timestamp produces negative intervals (`end < begin`) and breaks MeetEval `tcpWER` collar alignment. Trigger second-pass rescoring or multi-talker separation whenever `word_confidence < 0.45` and `overlap_ms > 0`.

  </details>

- **[`q-e08-04`](../chapters_en/08_asr-engineering-alignment-and-st.md#q-e08-04) (Three Post-ASR Hygiene Traps)**:
  <details><summary>Expand Supplementary Solution</summary>

  1. **Window $W = 2$ LCP stabilizer trace**: Frame 1 has an incomplete window, leaving committed `""` and preview `"book tomorrow"`. Frame 2 computes the longest common prefix of `"book tomorrow"` and `"book tomorow after"` as `"book tomor"`, committing **`"book tomor"`** with preview `"ow after"` (word-aligned mode holds at **`"book"`** with preview `"tomorow after"`). Frame 3 pairs `"book tomorow after"` with `"book tomorrow afternoon"`, keeping the committed prefix fixed with zero rollback and flashing the final suffix at utterance end.
  2. **DF-ASR ITN split**: Approximate quantifier `"three to five"` must follow **`FORBID-ITN`** (preventing conversion to `"35"`), whereas exact clock time `"ten AM"` follows **`REQUIRE-ITN`** (`"10:00 AM"`).
  3. **Orthographic error rate**: `"No, transfer fifty thousand to Zhang Wei"` and `"Do not transfer fifty thousand to Zhang Wei"` (or punctuation-only reversals such as `"No, transfer..."` vs. `"No transfer..."`) carry opposite financial intent yet score **`0.00%`** under punctuation-stripped normalized WER, making dual reporting with orthographic error rate mandatory.

  </details>

- **[`q-e08-05`](../chapters_en/08_asr-engineering-alignment-and-st.md#q-e08-05) (Targeted 14-Mode Failure Triage)**:
  <details><summary>Expand Supplementary Solution</summary>

  Mapping each alert to §8.3: (1) **Case 1 (silent sample-rate mismatch and narrowband cutoff)**—`8 kHz` telephony loses fricatives above `3.4 kHz`; fix with polyphase anti-aliased `8 kHz -> 16 kHz` upsampling and telephony fine-tuning. (2) **Case 4 (long-silence autoregressive hallucination loop)**—un-gated `15 s` hold silence causes attention drift; fix by fronting `FireRedVAD / Silero-VAD` and enabling compression-ratio gating. (3) **Case 12 (over-weighted hotword hijacking common near-homophones)**—static shallow fusion overwhelms *"premium"*; fix by switching to `<OOB>`-gated `G14` TCPGen or dynamic Top-$K$ retrieval backed by a near-homophone regression gate.

  </details>

- **[`q-e08-06`](../chapters_en/08_asr-engineering-alignment-and-st.md#q-e08-06) (`8 s` German-to-English `LAAL` Arithmetic and Commercial Trade-Offs)**:
  <details><summary>Expand Supplementary Solution and Arithmetic</summary>

  With source $|\mathbf{X}| = 8\ \mathrm{s}$ and reference $|\mathbf{y}^*| = 8$ (reference slope $\gamma_{\mathrm{ref}} = 1.0$ word/s):

  1. **System A (over-generation $|\mathbf{y}| = 16, d(t) = 0.5t, \tau = 16$)**: legacy $\mathrm{AL}_{\mathrm{ref}} = \frac{1}{16}\sum_{t=1}^{16}(0.5t - (t-1)) = \mathbf{-3.25\ \mathrm{s}}$ (illusory negative lag). `LAAL` sets $\gamma_{\mathrm{laal}} = \max(16, 8)/8 = 2.0$, giving $\mathrm{LAAL} = \frac{1}{16}\sum_{t=1}^{16}(0.5t - 0.5(t-1)) = \mathbf{+0.50\ \mathrm{s}}$ and stopping speculative padding.

  2. **System B (verb-reordering wait $|\mathbf{y}| = 8, d = [5,5,6,6,7,7,8,8]$)**: first arrival at `8 s` occurs at $\tau = 7$, with $\gamma_{\mathrm{ref}} = \gamma_{\mathrm{laal}} = 1.0$, yielding $\mathrm{AL}_{\mathrm{ref}} = \mathrm{LAAL} = \frac{1}{7}[(5-0)+(5-1)+(6-2)+(6-3)+(7-4)+(7-5)+(8-6)] = 23/7 \approx \mathbf{+3.2857\ \mathrm{s}}$.

  3. **Commercial deployment trade-offs**: `SeamlessStreaming` delivers end-to-end S2ST with EMMA monotonic attention for verb reordering, but its weights carry **`CC-BY-NC-4.0`** and require separate commercial licensing. `Hy-SimulMT-30B-A3B` is commercially permissive under **`Apache-2.0`**, yet outputs text only—requiring a cascaded streaming TTS stage and additional first-packet latency budget.

  </details>
