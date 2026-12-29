# Companion Solutions · Chapter 6 · Streaming ASR Core Algorithms and Decoding Engines

🌐 [简体中文](../exercises/ex06_streaming-asr-core-algorithms.md) ｜ **English**

> This standalone companion workbook (Volume VII) collects all **12** registered zero-GPU exercises (`E06-01`–`E06-12`) for [Chapter 6 · Streaming ASR Core Algorithms and Decoding Engines](../chapters_en/06_streaming-asr-core-algorithms.md). All numbered equations use the dedicated solution prefix `S6-k`.
>
> - **Back to main chapter**: [Chapter 6 · Streaming ASR Core Algorithms and Decoding Engines](../chapters_en/06_streaming-asr-core-algorithms.md)
> - **Batch verification command**: `python3 scripts/omni_lab.py run <cli_spec_id> --trace` (`E06-02` also includes a student check via `omni_lab.py check E04-02 --lang en`)

## Core Equations and Exercise Quick Reference

These 12 exercises cover the mathematical engines powering modern streaming and offline ASR. We begin with the analytical CTC gradient and the Bayesian ILME rescoring equation shared across multiple problems:

$$
\frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{t,k}} = p_{t,k} - \gamma_t(k), \qquad
S_{\mathrm{ILME}}(\mathbf{y}\mid \mathbf{x}) = \ln P_{\mathrm{ASR}}(\mathbf{y}\mid \mathbf{x}) - \lambda_{\mathrm{ilm}}\ln P_{\mathrm{ILM}}(\mathbf{y}) + \lambda_{\mathrm{ext}}\ln P_{\mathrm{LM}}(\mathbf{y})
\tag{S6-1}
$$

Here, $p_{t,k}$ denotes the Softmax emission probability of class $k$ at frame $t$, $\gamma_t(k)$ denotes the forward-backward posterior occupancy probability, and $\lambda_{\mathrm{ilm}}$ and $\lambda_{\mathrm{ext}}$ denote the internal-LM subtraction and external-LM fusion weights, subject to the safety guardrail $\lambda_{\mathrm{ilm}} \le \lambda_{\mathrm{ext}}$.

| Exercise | Tier and Type | Core Topic | CLI Replay ID | Student Check |
|---|---|---|---|---|
| [`E06-01`](#e06-01) | `T1` Warm-up · Eval | Raw WER normalization trap and Mandarin CER edit distance | `E04-01` | — |
| [`E06-02`](#e06-02) | `T2` Derivation · Counterexample | CTC greedy mismatch counterexample and forward DP check | `E04-02` | `omni_lab.py check E04-02 --lang en` |
| [`E06-03`](#e06-03) | `T3` Lab · Derivation | 2D `(t, u)` RNN-T forward lattice DP and `U > T` feasibility | `E04-03` | — |
| [`E06-04`](#e06-04) | `T2` Derivation · Speedup | TDT frame-skipping speedup and exact RNN-T degenerate limit | `E04-04` | — |
| [`E06-05`](#e06-05) | `T1` Warm-up · Frontier | Encoder–Projector–LLM rate ledger and Pareto frontier | `E04-05` | — |
| [`E06-06`](#e06-06) | `T1` Warm-up · Streaming | Three-rule streaming endpointing and X-ASR chunk trade-off | `E04-06` | — |
| [`E06-07`](#e06-07) | `T3` Lab · Mitigation | Silence-hallucination attention probe and orthogonal projection | `E04-08` | — |
| [`E06-08`](#e06-08) | `T3` Lab · Streaming | Streaming LCP partial-hypothesis stabilizer and flicker removal | `E04-09` | — |
| [`E06-09`](#e06-09) | `T2` Derivation · Kernel | Log-domain CTC forward-backward gradient and prefix beam | `V3-E06-09` | — |
| [`E06-10`](#e06-10) | `T3` Lab · Kernel | Shallow fusion, ILME subtraction, and over-subtraction alarm | `V3-E06-10` | — |
| [`E06-11`](#e06-11) | `T3` Lab · Kernel | Pruned RNN-T and TDT `<blank>` zero-duration renormalization | `V3-E06-11` | — |
| [`E06-12`](#e06-12) | `T4` System · Kernel | Whisper 30 s seek state machine and three-gate fallback | `V3-E06-12` | — |

### Chapter-End Thought Exercises ↔ Companion CLI Solutions

| Chapter Prompt | Core Topic in Main Text | Matching CLI Solution | Coverage Note |
|---|---|---|---|
| [`q-e06-01`](../chapters_en/06_streaming-asr-core-algorithms.md#q-e06-01) | `"letter"` minimum frames and `[0.6, 0.4]` 3-frame CTC gradient | [`E06-09`](#e06-09) | CLI uses `[0.5, 0.5]`; end notes recompute `[0.6, 0.4]` exactly |
| [`q-e06-02`](../chapters_en/06_streaming-asr-core-algorithms.md#q-e06-02) | `G10` dual-track prefix beam trace and LM double-counting bug | [`E06-02`](#e06-02), [`E06-09`](#e06-09) | End notes explain acoustic-state LM distortion |
| [`q-e06-03`](../chapters_en/06_streaming-asr-core-algorithms.md#q-e06-03) | `G11` ILME critical over-subtraction threshold derivation | [`E06-10`](#e06-10) | End notes solve safe window `(0, 0.50]` and threshold `0.60` |
| [`q-e06-04`](../chapters_en/06_streaming-asr-core-algorithms.md#q-e06-04) | `G12` 4D Joiner VRAM and TDT `[5, 2, 2, 1]` renormalization | [`E06-11`](#e06-11) | CLI uses `[4, 3, 1]`; end notes compute VRAM and `[5,2,2,1]` |
| [`q-e06-05`](../chapters_en/06_streaming-asr-core-algorithms.md#q-e06-05) | `G13` Whisper `75 s` sliding-window three-scenario stress test | [`E06-12`](#e06-12) | CLI uses `42 s`; end notes log the `75 s` three-window trace |
| [`q-e06-06`](../chapters_en/06_streaming-asr-core-algorithms.md#q-e06-06) | Dual-mode real-time caption and offline bilingual ASR design | End notes below | Standalone from CLI; dual-path architecture and metrics below |

---

<a id="e06-01"></a>

### E06-01: Over-100% Raw WER Normalization Trap and Mandarin CER Edit Distance

- **Type / Difficulty**: Edit-distance evaluation check (`T1` Warm-up)
- **Replay command**: `python3 scripts/omni_lab.py run E04-01 --trace`

**Problem**: (1) On the baseline pair, compute unnormalized and normalized WER for `"Hello, uh, it costs twenty dollars today."` against `"hello it costs twenty dollars today"`, plus punctuation-stripped CER on the `8`-character Mandarin sentence `"jin1 tian1 xia4 wu3 san1 dian3 kai1 hui4."` ("meeting at 3 PM today") against `"jin1 tian1 xia4 wu3 si4 dian3 kai1 hui2."` (`2` substituted characters). (2) On the script's full currency/abbreviation/spelling case, verify raw WER exceeding `100%`, ITN-only WER, filler-stripped `0.0%` WER, and the `10`-character Mandarin CER check.

$$
\mathrm{WER} = \frac{N_S + N_D + N_I}{N_{\mathrm{ref}}} \times 100\%
\tag{S6-2}
$$

Here, $N_S$, $N_D$, and $N_I$ denote substitutions, deletions, and insertions, while $N_{\mathrm{ref}}$ is the reference word count (or character count for Mandarin CER).

<details><summary>Show reference solution and numerical check</summary>

1. **Levenshtein edit-rate convention**: Evaluate WER and CER via Eq. `(S6-2)`. Because insertions are unbounded relative to $N_{\mathrm{ref}}$, raw WER can exceed `100%`.
2. **Numerical verification across both cases**:
    - **Baseline example**: unnormalized whitespace tokenization counts `7` reference words with $N_S=2, N_D=1, N_I=0$, yielding `WER = 3/7 = 42.86%`. Lowercasing and stripping punctuation plus `"uh"` matches all `6` words (`0.0%`). Stripping the period leaves `8` Mandarin characters with `2` substitutions (`CER = 25.0%`).
    - **Full normalization trap**: with currency, abbreviations, and US/UK spelling differences, raw scoring yields $N_S=6, N_D=0, N_I=3$ (`WER = 112.5%`). Turning on ITN alone drops WER to `10.0%`, and adding filler removal plus spelling normalization zeroes WER (`0.0%`). The `10`-character Mandarin pair has $N_S = 2$ (`CER = 20.0%`).

</details>

> **Common pitfall**: Never compare published WER numbers across papers without verifying identical text normalizers (such as the Whisper Normalizer). Punctuation, number formatting, and disfluency conventions alone can create massive apparent gaps on identical audio.

---

<a id="e06-02"></a>

### E06-02: CTC Greedy Mismatch Counterexample and Forward DP Cross-Check

- **Type / Difficulty**: Alignment probability derivation (`T2` Derivation)
- **Replay command**: `python3 scripts/omni_lab.py run E04-02 --trace` | **Student check**: `python3 scripts/omni_lab.py check E04-02 --lang en`

**Problem**: Over vocabulary $\{\varnothing, \mathrm{a}\}$: (1) on two frames each emitting `[0.55, 0.45]`, compare greedy decoding against prefix beam search output and marginal probability; (2) on the `3`-frame anchor `[0.5, 0.5]`, `[0.4, 0.6]`, `[0.7, 0.3]`, compute the exact marginal probability collapsing to `"a"` by hand and compare against forward DP.

$$
P_{\mathrm{CTC}}(\text{"a"}) = 1 - 0.14 - 0.06 = 0.80
\tag{S6-3}
$$

Here, the two subtracted terms account for every valid alignment not collapsing to `"a"`.

<details><summary>Show reference solution and numerical check</summary>

1. **Two-frame greedy mismatch counterexample**:
    - **Greedy decoding**: selects $\varnothing$ independently on both frames, yielding path $(\varnothing, \varnothing)$ (empty string) with probability $0.55^2 = 0.3025$.
    - **Prefix beam marginalization**: sums all `3` paths collapsing to `"a"`—$(\varnothing,\mathrm{a}), (\mathrm{a},\varnothing), (\mathrm{a},\mathrm{a})$—to obtain $0.2475 + 0.2475 + 0.2025 = 0.6975$, beating the empty string by over `2.3×`.
2. **Three-frame anchor hand calculation**: Out of `8` total paths, only all-blank $(\varnothing,\varnothing,\varnothing)$ (probability $0.5 \times 0.4 \times 0.7 = 0.14$) and separated $(\mathrm{a},\varnothing,\mathrm{a})$ (probability $0.5 \times 0.4 \times 0.3 = 0.06$) fail to collapse to `"a"`, yielding Eq. `(S6-3)`. The result matches log-domain forward DP to $< 10^{-12}$ (`float64` machine zero).

</details>

> **Common pitfall**: CTC's many-to-one collapse merges multiple alignment paths into one transcript. Frame-wise greedy decoding inspects only the single heaviest alignment path, frequently dropping tokens whenever blank probability edges just above `0.5`.

---

<a id="e06-03"></a>

### E06-03: 2D `(t, u)` RNN-T Forward Lattice DP and `U > T` Feasibility Check

- **Type / Difficulty**: 2D dynamic programming verification (`T3` Lab)
- **Replay command**: `python3 scripts/omni_lab.py run E04-03 --trace`

**Problem**: With vocabulary $V = 3$ (seed `503`), derive and verify total valid monotonic RNN-T paths on the `(t, u)` lattice for $(T=3, U=2)$ and $(T=2, U=3)$ (where output labels outnumber acoustic frames, $U > T$), and measure forward DP versus brute-force enumeration error.

$$
N_{\mathrm{RNNT}}(T, U) = \binom{T + U - 1}{U}
\tag{S6-4}
$$

Here, $T$ denotes acoustic frame count and $U$ denotes target text token count.

<details><summary>Show reference solution and numerical check</summary>

1. **Monotonic lattice path count**: Emitting a non-blank label steps vertically $u \to u + 1$ without consuming a frame, while emitting `<blank>` steps horizontally $t \to t + 1$. Ending with a final blank at frame $T$ requires arranging $U$ upward steps and $T - 1$ rightward steps, giving the path count in Eq. `(S6-4)`.
2. **Numerical verification**:
    - `T = 3, U = 2`: $\binom{4}{2} = 6$ valid paths, forward DP total probability `0.01083917`, matching brute-force enumeration to $< 10^{-12}$ (`float64` machine precision).
    - `T = 2, U = 3` ($U > T$): CTC has strictly `0` valid paths since $T < U$, whereas RNN-T permits multiple emissions per frame, yielding $\binom{4}{3} = 4$ valid paths with `0.0` DP error.

</details>

> **Common pitfall**: Multi-emission per frame is why transducers handle rapid speech cleanly even on aggressive `12.5 Hz` or `6.25 Hz` encoders, whereas pure CTC hits a hard frame-count floor whenever $U > T$.

---

<a id="e06-04"></a>

### E06-04: TDT Frame-Skipping Speedup and Exact RNN-T Degenerate Limit

- **Type / Difficulty**: Decoding acceleration derivation (`T2` Derivation)
- **Replay command**: `python3 scripts/omni_lab.py run E04-04 --trace`

**Problem**: (1) Verify TDT's exact deviation from standard RNN-T when $D_{\max} = 1$ with non-blanks fixed to $d = 0$ and blanks fixed to $d = 1$. (2) On a `100`-frame (`12.5 Hz`) utterance containing `16` words (each `4` frames long, `2`-frame inter-word silences, `2` leading and `4` trailing silence frames), compare Joiner evaluation counts and speedups across RNN-T, TDT $D_{\max} = 1$, and TDT $D_{\max} = 4$.

<details><summary>Show reference solution and numerical check</summary>

1. **Exact degenerate limit**: Pinning non-blanks to $d = 0$ and blanks to $d = 1$ makes TDT transitions algebraically identical to RNN-T, giving `0.0` numerical discrepancy.
2. **Segment-by-segment Joiner evaluation count (`100` frames, `16` words)**:
    - **Standard RNN-T**: consumes `100` blank steps plus `16` non-blank steps = `116` Joiner calls.
    - **TDT ($D_{\max} = 1$)**: each non-blank token advances `1` frame directly, saving `16` blank steps for `100` calls.
    - **TDT ($D_{\max} = 4$)**: each of the `16` four-frame words takes `1` diagonal $d = 4$ jump; silences take `1` leading (`2`-frame) + `15` inter-word (`2`-frame) + `1` trailing (`4`-frame) = `17` blank skips, totaling just `33` calls—a `71.55%` reduction and $116 / 33 = 3.515\times$ speedup (on the script's `150`-frame extension, $D_{\max} = 3$ similarly cuts `170` calls to `64`, a `2.656×` speedup).

</details>

> **Common pitfall**: TDT accelerates decoding with negligible WER loss by predicting token duration jointly and jumping across redundant interior frames, shifting decoding cost from $O(T + U)$ toward $O(U + N_{\mathrm{sil}})$.

---

<a id="e06-05"></a>

### E06-05: Encoder–Projector–LLM Rate Ledger and Open ASR Pareto Frontier

- **Type / Difficulty**: Accuracy-versus-throughput budget (`T1` Warm-up)
- **Replay command**: `python3 scripts/omni_lab.py run E04-05 --trace`

**Problem**: (1) Trace frame rates and `30 s` audio token counts from `100.0 Hz` Mel through `2×` conv and `4×` or `8×` projector adapters. (2) Extract the Pareto frontier from six Legacy 8-Set A100 candidates `(WER%, RTFx)`—`Canary-Qwen-2.5B (5.63, 418.28)`, `Granite-Speech-3.3-8B (5.74, 145.42)`, `Phi-4-Multimodal-Instruct (6.02, 151.1)`, `Parakeet-TDT-0.6B-v2 (6.05, 3386.02)`, `Parakeet-TDT-0.6B-v3 (6.32, 3332.74)`, and `Whisper-large-v3 (7.44, 145.51)`—and compute Parakeet v2's speedup over Whisper-v3.

<details><summary>Show reference solution and numerical check</summary>

1. **Rate ledger**: `100.0 Hz -> 50.0 Hz -> 12.5 Hz` produces `375` audio tokens per `30 s`; an `8×` adapter reaches `6.25 Hz`, producing `188` audio tokens per `30 s`.
2. **Pareto frontier extraction**:
    - `Canary-Qwen-2.5B (5.63%, 418.28×)` strictly dominates `Granite-Speech-3.3-8B`, `Phi-4-Multimodal-Instruct`, and `Whisper-large-v3` on both accuracy and throughput.
    - `Parakeet-TDT-0.6B-v2 (6.05%, 3386.02×)` dominates `v3` and leads `Canary-Qwen-2.5B` by over `8×` in throughput.
    - Only **`Canary-Qwen-2.5B`** and **`Parakeet-TDT-0.6B-v2`** sit on the Legacy 8-Set Pareto frontier; Parakeet v2 runs $3{,}386.02 / 145.51 = 23.27\times$ faster than Whisper-large-v3.

</details>

> **Common pitfall**: Always lock dataset subset, GPU SKU, and batch size before comparing public leaderboard scores. Models missing subsets or benchmarked on different GPUs must stay isolated from the 8-Set A100 frontier.

---

<a id="e06-06"></a>

### E06-06: Three-Rule Streaming Endpointing and X-ASR Chunk Latency–Accuracy Trade-Off

- **Type / Difficulty**: Endpoint rule classification (`T1` Warm-up)
- **Replay command**: `python3 scripts/omni_lab.py run E04-06 --trace`

**Problem**: Configure three-rule streaming endpointing with Rule 1 (no speech emitted yet) $D_{\mathrm{ep},1} = 1.8\ \mathrm{s}$, Rule 2 (speech emitted) $D_{\mathrm{ep},2} = 0.45\ \mathrm{s}$, and Rule 3 (maximum utterance cap) $D_{\mathrm{ep},3} = 12.0\ \mathrm{s}$. Classify states A (no speech, `1.85 s` silence), B (speech emitted, `0.30 s` pause), C (speech emitted, `0.50 s` silence), and D (speech emitted, `12.10 s` total), and compute X-ASR's absolute LibriSpeech-other WER drop from `160 ms` (`8.75%`) to `960 ms` (`6.77%`).

<details><summary>Show reference solution and numerical check</summary>

1. **Four-state classification**:
    - **State A** (no speech, `1.85 s > 1.8 s`): triggers Rule 1 endpoint (prevents hanging on an empty mic).
    - **State B** (speech emitted, `0.30 s < 0.45 s`): stays open (tolerates natural breath pauses).
    - **State C** (speech emitted, `0.50 s > 0.45 s`): triggers Rule 2 endpoint (commits utterance promptly).
    - **State D** (speech emitted, `12.10 s > 12.0 s`): triggers Rule 3 forced split (caps state and memory growth).
2. **Chunk-width trade-off**: Expanding the streaming chunk from `160 ms` to `960 ms` (`+800 ms` algorithmic window) reduces LibriSpeech-other WER from `8.75%` to `6.77%`, an absolute reduction of `1.98` percentage points.

</details>

> **Common pitfall**: Keep Rule 1 (patient initial wait before the user begins speaking) decoupled from Rule 2 (snappy post-speech finalization); shrinking Rule 1 cuts users off right after they tap the microphone.

---

<a id="e06-07"></a>

### E06-07: Silence-Hallucination Attention Probe and Orthogonal Subspace Projection

- **Type / Difficulty**: Hallucination mechanism and linear-algebra mitigation (`T3` Lab)
- **Replay command**: `python3 scripts/omni_lab.py run E04-08 --trace`

**Problem**: (1) Given cross-attention weights over `5` audio keys—`[0.04, 0.10, 0.52, 0.14, 0.04]` on normal speech versus uniform `0.024` during silence—compute `AUDIORATIO` and normalized audio entropy. (2) Under seed `508` with an `8`-dim decoder state (first `2` dims non-speech drift, last `6` dims true speech), measure hallucination energy and speech retention before and after rank-`2` orthogonal projection.

<details><summary>Show reference solution and numerical check</summary>

1. **Attention-probe check**:
    - **Normal speech frame**: `AUDIORATIO` equals $0.04 + 0.10 + 0.52 + 0.14 + 0.04 = 0.84$, focused sharply on key 3 with low normalized entropy (`0.7076`).
    - **Silence hallucination frame**: `AUDIORATIO` collapses to $5 \times 0.024 = 0.12$ as attention flees to text priors, while conditional audio weights flatten completely to maximum normalized entropy `1.0000`.
2. **Orthogonal complement projection**: Applying $\mathbf{P}_\perp = \mathbf{I} - \mathbf{U}_h \mathbf{U}_h^\top$ (where $\mathbf{U}_h$ spans the rank-`2` hallucination subspace) zeroes drift energy from `2.4620` down to `0.0`. Because speech lies in the orthogonal `6`-dim complement, speech energy retention stays at `100.0%`.

</details>

> **Common pitfall**: When cross-attention simultaneously loses audio mass (`AUDIORATIO` plunges) and flattens into high-entropy uniformity, the decoder has gone acoustically deaf and is hallucinating from its text prior—making this pair a strong online circuit breaker.

---

<a id="e06-08"></a>

### E06-08: Streaming LCP Partial-Hypothesis Stabilizer and Caption Flicker Removal

- **Type / Difficulty**: Streaming post-processing lab (`T3` Lab)
- **Replay command**: `python3 scripts/omni_lab.py run E04-09 --trace`

**Problem**: Run the LCP stabilizer ($W = 4, m_{\mathrm{vote}} = 2$) on the `11`-step streaming Mandarin caption trace in `chapter05_experiments` (romanized as `["jin-tian", "jin-tian-tian", "jin-tian-tian2-qi", "jin-tian-tian-qi", "jin-tian-tian-qi-bu", "jin-tian-tian-qi-bu-cuo", "jin-tian-tian-qi-bu4-cuo", "jin-tian-tian-qi-bu-cuo, wo", "jin-tian-tian-qi-bu-cuo, wo-men", "jin-tian-tian-qi-bu-cuo, wo-men-chu-fa", "jin-tian-tian-qi-bu-cuo, wo-men-chu-fa-ba"]`, meaning "Today the weather is nice, let's head out"). Compare raw stream versus stabilized rollback counts and erased characters.

<details><summary>Show reference solution and numerical check</summary>

1. **Raw stream diagnosis**: Step 2's stuttered prefix is rewritten to a wrong homophone at step 3, corrected at step 4, then flickers again to a typo at step 7 before recovering at step 8. Across the `11` steps, raw output suffers `4` rollbacks and `7` erased characters, causing distracting UI flicker.
2. **LCP stabilizer verification**: Committing a prefix only after consecutive window agreement locks the stable text monotonically through the `8`-character prefix (`"jin-tian-tian-qi-bu-cuo, wo"`), yielding strictly `0` committed rollbacks and `0` erased characters while leaving the unconfirmed tail in a tentative buffer.

</details>

> **Common pitfall**: Always split live caption rendering into a solid committed prefix (LCP-locked, zero rollback) and a muted tentative suffix (low latency, locally editable) so viewers get instant feedback without jarring text rewrites.

---

<a id="e06-09"></a>

### E06-09: Log-Domain CTC Forward-Backward Analytical Gradient and Prefix Beam Counterexample

- **Type / Difficulty**: Algorithm kernel verification (`T2` Derivation)
- **Replay command**: `python3 scripts/omni_lab.py run V3-E06-09 --trace`

**Problem**: (1) On the worked example in `codes/kernels/g09_ctc_forward_backward.py` ($T = 3$ frames, uniform `[0.5, 0.5]` over `{"<blank>", "a"}`, target `"a"`), list all `6` valid paths by hand to compute total probability $Z$, middle-frame posterior $\gamma_1(\mathrm{a})$, and Eq. `(S6-1)` gradient $\partial\mathcal{L}_{\mathrm{CTC}} / \partial z_{1,\mathrm{a}}$. (2) Verify the `2`-frame `[0.50, 0.40, 0.10]` counterexample in `g10_ctc_prefix_beam.py` comparing greedy empty output against dual-track beam probability `0.56`.

$$
\frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{1,\mathrm{a}}} = p_{1,\mathrm{a}} - \gamma_1(\mathrm{a}) = \frac{1}{2} - \frac{2}{3} = -\frac{1}{6} \approx -0.166667
\tag{S6-5}
$$

Here, $p_{1,\mathrm{a}} = 1/2$ is the middle-frame emission probability of `"a"`, $\gamma_1(\mathrm{a}) = 2/3$ is its posterior occupancy, and the negative gradient pushes the network to raise the logit of `"a"` at the middle frame.

<details><summary>Show reference solution and numerical check</summary>

1. **Three-frame uniform CTC analytical gradient**: All $2^3 = 8$ paths carry probability $1/8$. Excluding $(\varnothing,\varnothing,\varnothing)$ and $(\mathrm{a},\varnothing,\mathrm{a})$ leaves `6` valid paths:
    - Total valid probability: $Z = 6 / 8 = 0.75$.
    - Four valid paths emit `"a"` at $t = 1$—$(\varnothing,\mathrm{a},\varnothing), (\varnothing,\mathrm{a},\mathrm{a}), (\mathrm{a},\mathrm{a},\varnothing), (\mathrm{a},\mathrm{a},\mathrm{a})$—giving $\gamma_1(\mathrm{a}) = 4 / 6 = 2/3 \approx 0.666667$.
    - Substituting into Eq. `(S6-1)` yields the analytical gradient `-1/6 ≈ -0.166667` in Eq. `(S6-5)`, matching the kernel to $< 10^{-12}$ (`float64` machine zero).
2. **Dual-track prefix beam counterexample**: On `[0.50, 0.40, 0.10]` over `2` frames, greedy search returns empty `[]` (`0.25`), while dual-track prefix beam merges $(\varnothing,\mathrm{a}), (\mathrm{a},\varnothing), (\mathrm{a},\mathrm{a})$ to select `"a"` (index `[1]`) with probability $0.20 + 0.20 + 0.16 = 0.56$.

</details>

> **Common pitfall**: Dual-track CTC prefix beam search must maintain separate `(p_blank, p_non_blank)` tracks for every prefix; merging them corrupts repeated-character collapsing versus blank-separated doubling.

---

<a id="e06-10"></a>

### E06-10: External LM Shallow Fusion, ILME Subtraction, and Over-Subtraction Alarm

- **Type / Difficulty**: Decoding rescoring lab (`T3` Lab)
- **Replay command**: `python3 scripts/omni_lab.py run V3-E06-10 --trace`

**Problem**: On the three-candidate scenario in `codes/kernels/g11_shallow_fusion_ilme.py` (high-frequency generic `y1`, target-domain term `y2`, rare hallucination `y3`), compare pure ASR, balanced ILME ($\lambda_{\mathrm{ilm}} = 0.4, \lambda_{\mathrm{ext}} = 0.5$), and over-subtraction ($\lambda_{\mathrm{ilm}} = 0.8, \lambda_{\mathrm{ext}} = 0.2$) in winning hypothesis, scores, and alarm status.

<details><summary>Show reference solution and numerical check</summary>

1. **Three-regime scoring via Eq. `(S6-1)`**:
    - **Pure ASR (`0, 0`)**: source-domain internal LM bias lifts generic `y1` above target term `y2`.
    - **Balanced ILME ($\lambda_{\mathrm{ilm}} = 0.4 \le \lambda_{\mathrm{ext}} = 0.5$)**: scores evaluate to `y2 = -1.55`, `y1 = -4.10`, and `y3 = -5.00`. Target term `y2` wins cleanly by `+2.55` while hallucination `y3` remains last.
    - **Over-subtraction ($\lambda_{\mathrm{ilm}} = 0.8 > \lambda_{\mathrm{ext}} = 0.2$)**: subtracting an oversized weight from `y3`'s deeply negative source prior creates a huge positive bonus, propelling `y3` to `+1.40` (first place) and tripping `over_sub_alarm = True`.

</details>

> **Common pitfall**: Setting $\lambda_{\mathrm{ilm}} > \lambda_{\mathrm{ext}}$ actively rewards gibberish strings that the source language model deems absurd. Enforce $\lambda_{\mathrm{ilm}} \le \lambda_{\mathrm{ext}}$ as a hard configuration assertion.

---

<a id="e06-11"></a>

### E06-11: Pruned RNN-T Pruning and TDT `<blank>` Forbidding `d = 0` Renormalization

- **Type / Difficulty**: Transducer memory and frame-skip check (`T3` Lab)
- **Replay command**: `python3 scripts/omni_lab.py run V3-E06-11 --trace`

**Problem**: (1) Given unnormalized TDT duration weights `[4, 3, 1]` over $d \in \{0, 1, 2\}$, compute valid duration distributions for non-blank tokens and for `<blank>`. (2) On `codes/kernels/g12_pruned_rnnt_tdt.py`, verify Pruned RNN-T ($S = 5$) active Joiner fraction, retained probability mass, and TDT Joiner steps saved.

$$
P(d \mid y \ne \varnothing) = \frac{w_d}{\sum_{j=0}^{D_{\max}} w_j}, \qquad
P(d \mid y = \varnothing) = \begin{cases} 0, & d = 0 \\ \dfrac{w_d}{\sum_{j=1}^{D_{\max}} w_j}, & d \ge 1 \end{cases}
\tag{S6-6}
$$

Here, $w_d$ denotes the positive exponentiated weight for duration step $d$.

<details><summary>Show reference solution and numerical check</summary>

1. **TDT conditional renormalization**: Allowing $d = 0$ on `<blank>` leaves $(t, u)$ stationary and creates an infinite decoding loop, so `<blank>` must mask $d = 0$ and renormalize per Eq. `(S6-6)`. For `[4, 3, 1]`:
    - **Non-blank distribution**: total `8`, yielding `[4/8, 3/8, 1/8] = [0.5, 0.375, 0.125]`.
    - **`<blank>` renormalization**: masking $w_0 = 4$ leaves sum `3 + 1 = 4`, yielding `[0.0, 0.75, 0.25]` (`tdt_blank_forbids_d0 = True`).
2. **Pruned RNN-T and skip check**: Narrow-band pruning ($S = 5$) evaluates only `50` core Joiner nodes (`0.625` of the toy lattice, cutting large-vocabulary training VRAM by `> 10×`) while preserving `72.97%` of core path probability mass; TDT skipping saves `4` additional Joiner evaluations on the demo.

</details>

> **Common pitfall**: Forgetting to mask $d = 0$ and renormalize on `<blank>` leaves a latent infinite-loop bug—the moment inference samples `(blank, 0)`, the worker thread hangs forever.

---

<a id="e06-12"></a>

### E06-12: Whisper 30 s Seek State Machine and Three-Gate Anti-Hallucination Fallback

- **Type / Difficulty**: Long-form state-machine stress test (`T4` System)
- **Replay command**: `python3 scripts/omni_lab.py run V3-E06-12 --trace`

**Problem**: Run the three canonical long-form scenarios in `codes/kernels/g13_whisper_seek_window.py`: (1) a `42 s` recording cut mid-clause at `<|26.50|>` in Window 1—verify the next `seek` frame and total windows; (2) a `12×` repetition loop triggering compression ratio `CR > 2.4`—verify temperature fallback steps and previous-text cutoff; (3) a noise window with zero closed timestamps—verify the anti-deadlock advance in frames.

<details><summary>Show reference solution and numerical check</summary>

1. **Three-scenario state-machine verification**:
    - **Mid-clause rewind (`42 s`)**: Window 1 closes its last complete timestamp at `<|26.50|>`, advancing `seek` to `2,650` frames at `100 Hz` (rewinding `3.5 s` to re-decode the split clause cleanly) and finishing in `2` total windows.
    - **Repetition fallback and context cutoff**: The `12×` loop yields zlib compression ratio `CR = 7.7838 > 2.4`, stepping through `4` temperature fallback rounds and triggering `condition_cutoff_triggered = True` so `condition_on_previous_text` is severed before toxic loops bleed into the next window.
    - **Zero-displacement deadlock guard**: On an all-noise window with no closed timestamps, advancing by `last_timestamp = 0` would stall at $\Delta\mathrm{seek} = 0$. The guard forces a full `3,000`-frame (`30 s`) jump, guaranteeing bounded termination.

</details>

> **Common pitfall**: Whenever high compression ratio or low log-probability triggers temperature fallback in long-form Whisper decoding, immediately disable previous-text conditioning for the following window; otherwise residual loop text poisons tens of minutes of downstream transcript.

---

## Chapter-End Thought-Exercise Notes

This section covers extended-parameter and standalone prompts from [Chapter 6 §6.6.2](../chapters_en/06_streaming-asr-core-algorithms.md#sec-6-6-2).

- **[`q-e06-01`](../chapters_en/06_streaming-asr-core-algorithms.md#q-e06-01) (`"letter"` Minimum Frames and `[0.6, 0.4]` 3-Frame CTC Gradient)**:
  <details><summary>Show supplementary notes and arithmetic</summary>

  1. **Minimum frame count**: `"letter"` has `6` characters and `1` adjacent duplicate pair `"tt"` requiring at least `1` intervening `<blank>`, so $T_{\min} = 6 + 1 = \mathbf{7}$ frames.
  2. **Exact gradient at `[0.6, 0.4]`**: Excluding all-blank ($0.6^3 = 0.216$) and $(\mathrm{a},\varnothing,\mathrm{a})$ ($0.4\times 0.6\times 0.4 = 0.096$) gives $Z = 1 - 0.216 - 0.096 = \mathbf{0.688}$. The `4` valid paths emitting `"a"` at `t = 1` sum to `0.4 × (0.6 + 0.4)^2 = 0.400`, so $\gamma_1(\mathrm{a}) = 0.400 / 0.688 \approx \mathbf{0.581395}$ and $\partial\mathcal{L}_{\mathrm{CTC}} / \partial z_{1,\mathrm{a}} = 0.4 - 0.581395 = \mathbf{-0.181395}$.

  </details>

- **[`q-e06-02`](../chapters_en/06_streaming-asr-core-algorithms.md#q-e06-02) (Dual-Track Prefix Beam LM Double-Counting Bug)**:
  <details><summary>Show supplementary notes</summary>

  External LM log-probabilities must enter **only once per newly appended token** (or only during beam pruning). Injecting LM scores directly into the per-frame `(p_blank, p_non_blank)` acoustic recursion multiplies the negative LM log-score repeatedly on every self-loop and blank frame, penalizing longer hypotheses quadratically by frame count and biasing decoding toward clipped or empty outputs.

  </details>

- **[`q-e06-03`](../chapters_en/06_streaming-asr-core-algorithms.md#q-e06-03) (Analytical ILME Safety Window and Critical Over-Subtraction Threshold)**:
  <details><summary>Show supplementary notes and arithmetic</summary>

  Using the §6.3.2 table with fixed $\lambda_{\mathrm{ext}} = 0.5$, the three scores as functions of $\lambda_{\mathrm{ilm}}$ are $S(y_1) = -4.0 + 1.0\,\lambda_{\mathrm{ilm}}$, $S(y_2) = -4.0 + 5.0\,\lambda_{\mathrm{ilm}}$, and $S(y_3) = -7.0 + 10.0\,\lambda_{\mathrm{ilm}}$:

  - Solving $S(y_2) > S(y_1)$ gives $4\,\lambda_{\mathrm{ilm}} > 0 \Rightarrow \lambda_{\mathrm{ilm}} > 0$ (any positive subtraction breaks the tie).
  - Solving $S(y_3) = S(y_2)$ gives $-7.0 + 10\,\lambda_{\mathrm{ilm}} = -4.0 + 5\,\lambda_{\mathrm{ilm}} \Rightarrow \lambda_{\mathrm{ilm}}^* = \mathbf{0.60}$.

  Combining this with the hard guardrail $\lambda_{\mathrm{ilm}} \le \lambda_{\mathrm{ext}} = 0.50$ restricts the safe operating interval to $(0,\; 0.50]$, comfortably below the `0.60` collapse point.

  </details>

- **[`q-e06-04`](../chapters_en/06_streaming-asr-core-algorithms.md#q-e06-04) (4D Joiner Memory and TDT `[5, 2, 2, 1]` Renormalization)**:
  <details><summary>Show supplementary notes and arithmetic</summary>

  1. **BF16 VRAM and pruned ratio**: Full 4D Joiner storage is $64 \times 400 \times 80 \times 4{,}096 \times 2\ \mathrm{B} = 16{,}777{,}216{,}000\ \mathrm{B} = \mathbf{15.625\ \mathrm{GiB}}$. Pruned RNN-T ($S = 5$) narrows the label axis from `80` to `5`, achieving an exact **`16.0×`** cut down to **`0.9766 GiB`**.
  2. **TDT `[5, 2, 2, 1]` distributions**: Non-blank weights sum to `10`, giving **`[0.50, 0.20, 0.20, 0.10]`**. Masking $d = 0$ on `<blank>` leaves sum `5`, renormalizing to **`[0.00, 0.40, 0.40, 0.20]`**.

  </details>

- **[`q-e06-05`](../chapters_en/06_streaming-asr-core-algorithms.md#q-e06-05) (Whisper `75 s` Three-Scenario Sliding-Window State Log)**:
  <details><summary>Show supplementary notes and arithmetic</summary>

  - **Window 1 (`seek = 0`)**: last closed timestamp `<|24.80|>` sets `seek_after = 2,480` (`5.2 s` rewind preventing mid-clause cut), `selected_temperature = 0.0`, and `condition_after = True`.
  - **Window 2 (`seek = 2,480`)**: `10×` repetition exceeds `CR > 2.4`, escalating `selected_temperature >= 0.4` and flipping `condition_after = False` to block cross-window loop poisoning.
  - **Window 3 (noise, zero closed timestamps)**: anti-deadlock guard advances a full `3,000` frames to `seek_after = 7,500`, strictly enforcing $\Delta\mathrm{seek} > 0$.

  </details>

- **[`q-e06-06`](../chapters_en/06_streaming-asr-core-algorithms.md#q-e06-06) (Dual-Mode Real-Time Caption and Offline Bilingual ASR Architecture)**:
  <details><summary>Show supplementary notes</summary>

  - **Real-time caption path (`< 300 ms`, zero silence hallucinations)**: Pair a strict causal `Cache-Aware FastConformer` or streaming `Zipformer` with **TDT / Pruned RNN-T** ($C_{\mathrm{right}} = 0$, chunk `160–240 ms`), gated upstream by `FireRedVAD` or `Silero-VAD` four-state hysteresis and smoothed downstream by an LCP partial stabilizer. Acceptance targets: `P95 first-token latency < 300 ms` and silence hallucination rate `< 1%`.
  - **1-hour offline Chinese-English lecture path**: Segment on natural pauses (`15–25 s`) via VAD, transcribe with **`Qwen3-ASR-1.7B`** or **`Cohere Transcribe 2`** (with bilingual context correction), and align millisecond word boundaries via **`G15` CTC-Viterbi ForcedAligner**. Evaluate jointly with mixed-script **`MER`** (Chinese characters plus English words) and word-boundary offset error.

  </details>
