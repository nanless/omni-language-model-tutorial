# Workbook: Chapter 4: ASR, Post-ASR Text, Simultaneous Translation & Speaker Intelligence

🌐 [简体中文](../exercises/ex04_asr-translation-speaker.md) ｜ **English**

> This companion workbook collects all **20** zero-GPU exercises and progressive solutions (`E04-01–E04-20`) for [Chapter 4: ASR, Post-ASR Text, Simultaneous Translation & Speaker Intelligence](../chapters_en/04_asr-translation-speaker.md) in Volume III alongside the main monograph.
>
> - **Back to chapter**: [Chapter 4: ASR, Post-ASR Text, Simultaneous Translation & Speaker Intelligence](../chapters_en/04_asr-translation-speaker.md)
> - **Check student stubs**: `.venv/bin/python scripts/omni_lab.py check ch04`
> - **List chapter runners**: `.venv/bin/python scripts/omni_lab.py run ch04 --list`

---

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

On the 3-frame anchor, all-blank has probability `0.14` and `"aa"` has `0.06`, giving $P_{\mathrm{CTC}}(\text{"a"}) = 1 - 0.14 - 0.06 = \mathbf{0.80}$ (matching `ctc_forward_logprob` to machine precision).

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

Valid paths equal $\binom{T+U-1}{U}$: $T=3, U=2$ has **`6`** paths (probability `0.01083917`, matching exact log-prob to machine precision); $T=2, U=3$ has **`4`** paths (impossible under CTC yet exact under RNN-T, error `0.0`).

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

**Problem**: Consider `4.0 s` of 12-word speech at `12.5 Hz` (50 frames) with $\Phi = 1.25, 1.95, 3.80$ for English, ZH–EN, and Yorùbá. (1) Compute Yorùbá's inflation ratio, all three $\rho_{\mathrm{a/t}}$ values, and `CMI` for a 5-ZH / 3-EN utterance under Eq. (4-10). (2) For embedded `"sync"` (acoustic `-1.2` vs. homophone `-2.6`, $\gamma=0.65$), compare the monolingual Mandarin prior (`-5.4` vs. `-1.4`) against LAL (`-2.1` vs. `-2.4`).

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

<a id="cap-04"></a>

## System Design Capstone (CAP-04): Multilingual Live ASR, Simultaneous Translation & Diarization Architecture

> **Back to Core Theory**: Review [Chapter 4 §4.2 Streaming ASR & Post-ASR Text](../chapters_en/04_asr-translation-speaker.md#sec-4-2) and [§4.3–§4.4 Simultaneous Translation & Diarization](../chapters_en/04_asr-translation-speaker.md#sec-4-3) before completing the architecture trade-offs and sizing budget.

> **Scope Note**: This is a standalone open-ended system-design capstone (separate from numbered exercises `E04-01–E04-20`). It integrates streaming ASR, post-ASR text hygiene, adaptive simultaneous interpretation, and multi-talker diarization or target extraction from Chapter 4.

### Scenario & Hard Constraints

A multinational enterprise must deploy an on-premises live captioning and bilingual simultaneous interpretation service for `60-minute` meetings with `8` speakers (mixing Chinese, English, and German, with `15%–20%` two-party overlap and `500` proprietary product hotwords):

- **Hardware & License Budget**: A single `1×A800-80GB` server must host `16` concurrent meeting streams using commercially permissive open-source components throughout (verify licenses in [`ecosystem.html#tab-license`](../site_en/ecosystem.html#tab-license)).
- **Latency Ceiling**: Steady-state source-language caption display latency must stay `<= 450 ms` with zero committed-caption rollback, and German-to-English/Chinese simultaneous interpretation must hold `LAAL <= 1.8 s`.
- **Quality & Anti-Hallucination Redlines**: Silence segments longer than `15 s` must keep hallucination rates `< 2%`. Two-party barge-in spans must avoid the single-speaker clustering overlap floor and be audited jointly via `DER`, `tcpWER` ($\Delta = 5.0\ \mathrm{s}$), and `MER` (for code-switching).

### Deliverables

1. **End-to-End Architecture & Budget Breakdown**: Draw the complete pipeline from `16 kHz` mixed audio through neural VAD, streaming diarization (`Streaming Sortformer` or `DiariZen`), dual-track streaming ASR (`Parakeet-TDT` or `Qwen3-ASR` with a `TCPGen` hotword prefix trie), the post-ASR text layer (LCP stabilizer, reduplication allowlist, and `REQUIRE/FORBID-ITN`), and adaptive simultaneous translation (`AlignAtt` / `EMMA` or `Hibiki`). Assign a per-stage latency budget (`ms`) and VRAM plan.
2. **Two Production Incident Postmortems (Root Cause & Quantitative Fix)**:
   - **Incident A (Silence Hallucination Flood + Idiom Corruption)**: During a `25 s` mid-meeting pause, captions repeatedly spam *"Thank you for watching, please subscribe."* When discussion resumes, *"roughly three or four people attended"* is rewritten as *"roughly 34 people attended."* Diagnose both faults via §4.2.3–§4.2.4 and specify a layered fix.
   - **Incident B (German Verb-Final Mistranslation + Missed Overlapped Speaker)**: A German speaker utters a verb-final clause based on `"Ich habe gestern im Café einen Kaffee getrunken"`, and the interpreter commits `"ordered"` before `"getrunken"` arrives. During a `12 s` bilingual barge-in, post-meeting `cpWER` looks clean even though human reviewers catch a missing talker. Explain both causes via `LAAL`, `AlignAtt/EMMA`, and `tcpWER`, then redesign the pipeline.

<details><summary>100-Point System Design Rubric & Reference Architecture</summary>

```text
[16 kHz Meeting Stream] -> [Neural VAD Silence Gate] -+-> [Streaming Sortformer / DiariZen
                                                      |    Arrival-Order Diarization]
                                                      |             |
                                                      |             v
                                                      |    [Timestamp Alignment (speaker IDs)]
                                                      |             | (merged with ASR word times)
                                                      +-> [Streaming TDT / 12.5 Hz LLM-ASR
                                                           + TCPGen Hotword Trie]
                                                                    |        v
        [Post-ASR Text: LCP(W=4,m=2) + Stutter Filter + DF-ITN] -> [Stable Captions]
                                                                    |
                                                                    v
        [AlignAtt / EMMA Adaptive Simul-ST (LAAL <= 1.8 s)] ------> [Live Translation]
```

| Grading Dimension | Points | Full-Credit Criteria |
|---|---:|---|
| **1. End-to-End Topology & Component Choices** | `25` | Chains VAD, arrival-sorted/powerset diarization (avoiding the `16.7%` single-talker overlap floor), streaming ASR + prefix-trie hotwords (never stuffing 500 terms into prompts), post-ASR text hygiene, and adaptive Simul-ST under commercial licenses (see [`HB-02 §3`](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md#sec-3)). |
| **2. Latency & VRAM Quantitative Budget** | `25` | Breaks down every stage (e.g., `160–240 ms` chunk + `60 ms` acoustic/decode + `50–80 ms` LCP quorum lag + `40 ms` transport/UI $\le 450\ \mathrm{ms}$); budgets `16` concurrent streams on `80 GiB` with KV headroom; evaluates Simul-ST strictly via `LAAL` (`<= 1.8 s`) rather than gameable `AL`. |
| **3. Incident A Analysis (Silence Drift & Over-ITN)** | `20` | Identifies acoustic anchor loss on ungated AED/LLM-ASR past `10 s` silence (`AUDIORATIO < 0.2`, entropy near `1.0`), pairing neural VAD, disabled noisy carry-over, and attention probes or Eq. (4-8) subspace projection; enforces `REQUIRE-ITN / FORBID-ITN` to protect idioms from digit corruption. |
| **4. Incident B Analysis (SOV Blind Spot & Overlap Audit)** | `20` | Shows why small-$k$ `Wait-k` blindly guesses verbs on German SOV clauses and switches to `AlignAtt`/`EMMA` dynamic waiting; explains why time-blind `cpWER` hides displaced hallucinations and upgrades auditing to `tcpWER` ($\Delta = 5\ \mathrm{s}$), powerset diarization, and bilingual `MER`. |
| **5. Evaluation & Operational Governance** | `10` | Locks one shared text normalizer across models, refuses to mix `8-Set` and `9-Set` scores, and maintains a clean-speech regression suite to guard against hotword false positives. |

</details>

---

> **If You Remember Only 3 Things & Next Chapter Navigation**
>
> 1. **Decoding Alignment & Silence Hallucination Guardrails**: Run CTC prefix beam search to sum equivalent alignments instead of greedy empty-string collapse (Eq. `4-2`), and bound per-step emissions and skips in RNN-T/TDT. Pair ungated AED or LLM-ASR with neural VAD, disabled noisy carry-over, and subspace projection (Eq. `4-8`) to stop silent repetition loops.
> 2. **Post-ASR Text Layer & Safe Hotword Biasing**: Freeze streaming hypotheses with longest-common-prefix `LCP` stabilization to prevent flicker (Eq. `4-9`), and enforce `REQUIRE-ITN` / `FORBID-ITN` rules so idioms never corrupt into digits. Use trie-backed rollback or top-$K$ retrieval for hotwords rather than stuffing hundreds of terms into prompts.
> 3. **Simultaneous Translation & Multi-Speaker Evaluation Floor**: Measure simultaneous lag with cheat-resistant `LAAL` plus `BLASER 2.0`, and adopt `AlignAtt` or `EMMA` for SOV verb waiting. Replace single-speaker clustering with powerset diarization, time-constrained `tcpWER`, and bilingual `MER`, while training target extraction with target-silent negatives to block phantom speech.
>
> **Next Chapter Navigation**: You have now completed the single-stream listening pipeline across ASR, post-ASR text processing, simultaneous translation, and target speaker extraction. Transcription solves a many-to-one mapping from waveforms to text; next, reverse direction in **[Chapter 5: Text-to-Speech, Zero-Shot Cloning, Flow Matching & Conversational Synthesis](../chapters_en/05_tts-speech-generation.md)** to turn text and a 3-second reference clip into low-latency, expressive, stutter-free speech.

---
