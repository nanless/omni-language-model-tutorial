# Vol. 7 · Chapter 31 Standalone Solutions: Evaluation Principles, Four Red Lines, and Anti-Shortcut Methods

🌐 [简体中文](../exercises/ex31_eval-principles-anti-shortcuts.md) ｜ **English**

> This standalone workbook provides reference solutions for [Chapter 31](../chapters_en/31_eval-principles-anti-shortcuts.md), covering all **11** exercises (`E31-01`–`E31-11`). It inherits legacy `E15-01`–`E15-07`, adds `G38` signal-kernel and `AR-01..08` audits, and aligns with chapter items `q-e31-01`–`q-e31-11`; the system-design capstone lives in [CAP-14](capstones.md#cap-14). Every exercise reproduces independently via `python3 scripts/omni_lab.py run <cli_spec_id> --trace`.

| ID | Tier | CLI Repro ID | Core Problem and Anti-Shortcut Mechanism | Chapter Link / Lineage |
| :---: | :---: | :---: | :--- | :--- |
| [`E31-01`](#e31-01) | `T1 Warm-Up` | `E15-01` | Minimum edit-distance WER / CER and loop hallucination | [`q-e31-06`](../chapters_en/31_eval-principles-anti-shortcuts.md#q-e31-06) / `E15-01` |
| [`E31-02`](#e31-02) | `T3 Experiment` | `E15-02` | Five Whisper normalizer traps and one-sided bias | [`q-e31-07`](../chapters_en/31_eval-principles-anti-shortcuts.md#q-e31-07) / `E15-02` |
| [`E31-03`](#e31-03) | `T1 Warm-Up` | `E15-03` | Mixed-language MER and hop-based `RTF_hop` budget | [`q-e31-03`](../chapters_en/31_eval-principles-anti-shortcuts.md#q-e31-03) / `E15-03` |
| [`E31-04`](#e31-04) | `T2 Derivation` | `E15-04` | Multi-speaker meeting `cpWER` minimum permutation | Legacy `E15-04` |
| [`E31-05`](#e31-05) | `T3 Experiment` | `E15-05` | Red Line 1: cross-panel MOS drift vs. paired CMOS | [`q-e31-02`](../chapters_en/31_eval-principles-anti-shortcuts.md#q-e31-02) / `E15-05` |
| [`E31-06`](#e31-06) | `T2 Derivation` | `E15-06` | Red Line 2A: `SIM-o` vs. `SIM-r` coloration inversion | [`q-e31-05`](../chapters_en/31_eval-principles-anti-shortcuts.md#q-e31-05) / `E15-06` |
| [`E31-07`](#e31-07) | `T3 Experiment` | `E15-07` | Red Line 2B: DEAF blind spot and AudioJudge order bias | Legacy `E15-07` |
| [`E31-08`](#e31-08) | `T3 Experiment` | `V3-E31-08` | `G38` `SI-SDR` (`6.0206 dB`) and scale orthogonality | [`q-e31-04`](../chapters_en/31_eval-principles-anti-shortcuts.md#q-e31-04) |
| [`E31-09`](#e31-09) | `T3 Experiment` | `V3-E31-09` | `G38` short-time `STOI` and gated `LUFS` silence trim | [`q-e31-04`](../chapters_en/31_eval-principles-anti-shortcuts.md#q-e31-04) |
| [`E31-10`](#e31-10) | `T2 Derivation` | `V3-E31-10` | `G38` `AR-01` audio-masking gate and deconfounding | [`q-e31-01`](../chapters_en/31_eval-principles-anti-shortcuts.md#q-e31-01) / [`q-e31-08`](../chapters_en/31_eval-principles-anti-shortcuts.md#q-e31-08) |
| [`E31-11`](#e31-11) | `T4 System` | `V3-E31-11` | `AR-01..08` eight-gate batch check and MVP audit | [`q-e31-09`](../chapters_en/31_eval-principles-anti-shortcuts.md#q-e31-09) / [`q-e31-10`](../chapters_en/31_eval-principles-anti-shortcuts.md#q-e31-10) / [`q-e31-11`](../chapters_en/31_eval-principles-anti-shortcuts.md#q-e31-11) |

---

<a id="e31-01"></a>

### E31-01 · Minimum Edit-Distance WER / CER and Unbounded Silence-Loop Hallucination

`[T1 Warm-Up · Hand + Fill-In]` | Legacy `E15-01` | Linked to [`q-e31-06`](../chapters_en/31_eval-principles-anti-shortcuts.md#q-e31-06) | Repro: `python3 scripts/omni_lab.py run E15-01 --trace`

**Prompt**: Compute the conservation counts and WER on the 8-word English pair. Find the WER when `"thank you"` loops 4 times after 2 reference words, compute CER on the 7-character Mandarin pair, and prove the exact condition for $\mathrm{WER} > 100\%$.

$$
N_C + N_S + N_D = N_{\mathrm{ref}}, \qquad
N_C + N_S + N_I = M_{\mathrm{hyp}}, \qquad
\mathrm{WER} = \frac{N_S + N_D + N_I}{N_{\mathrm{ref}}} \tag{S31-1}
$$

Here, $N_C, N_S, N_D, N_I$ denote correct, substitution, deletion, and insertion counts, while $N_{\mathrm{ref}}$ and $M_{\mathrm{hyp}}$ denote reference and hypothesis word counts.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **English and Mandarin pairs**: The English pair has `6` matches ($N_C = 6$), `1` substitution, `1` deletion, and `1` insertion, verifying $6 + 1 + 1 = 8$ and $\mathrm{WER} = 3 / 8 = \mathbf{37.50\%}$. On the 7-character Mandarin weather pair (*jin1 tian1 tian1 qi4 fei1 chang2 hao3* vs. *jin1 tian1 qi4 fei1 chang2 de0 hao3*), `1` deletion and `1` insertion give $\mathrm{CER} = 2 / 7 = \mathbf{28.57\%}$.
2. **Exceeding `100%` under loops**: Inserting 8 words after a 2-word reference yields $\mathrm{WER} = 8 / 2 = \mathbf{400.0\%}$. Substituting $N_S + N_D = N_{\mathrm{ref}} - N_C$ yields $\mathrm{WER} = 1 + (N_I - N_C) / N_{\mathrm{ref}}$, so $\mathrm{WER} > 100\%$ if and only if $N_I > N_C$.
3. **Chapter `q-e31-06` 6-word pair**: Aligning `["turn","on","living","room","warm","lights"]` with `["turn","off","living","warm","white","lights"]` gives `turn=C`, `on->off=S`, `living=C`, `room->empty=D`, `warm=C`, `empty->white=I`, and `lights=C`. Thus $N_C = 4, N_S = 1, N_D = 1, N_I = 1$, satisfying $4 + 1 + 1 = 6 = N$ and $4 + 1 + 1 = 6 = M$ with $\mathrm{WER} = 3 / 6 = \mathbf{50.0\%}$.

</details>

**One-Line Pitfall**: WER has no `100%` ceiling, so silence-loop insertions can push one utterance into the hundreds of percent and wreck the dataset micro-average.

---

<a id="e31-02"></a>

### E31-02 · Five Whisper Text-Normalizer Traps and Asymmetric Mismatch Bias

`[T3 Experiment · Zero-GPU Run]` | Legacy `E15-02` | Linked to [`q-e31-07`](../chapters_en/31_eval-principles-anti-shortcuts.md#q-e31-07) | Repro: `python3 scripts/omni_lab.py run E15-02 --trace`

**Prompt**: On 5 sentence pairs containing only 1 real error (`Boston -> Austin`), compare raw, basic, two-sided Whisper, and hypothesis-only normalization WER, then explain why idempotence is mandatory.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Four-tier results**: Raw WER starts at **`62.50%`**, basic lowercasing and punctuation removal drops it to **`44.12%`**, two-sided Whisper normalization converges to $1 / 33 = \mathbf{3.03\%}$, and hypothesis-only normalization explodes to **`71.88%`**.
2. **Bias and idempotence**: Raw versus two-sided differs by **`+59.47 pp`**, while asymmetric cleaning injects **`+68.84 pp`** of phantom error. Normalizers must run symmetrically on both sides and satisfy idempotence $f(f(x)) = f(x)$ so repeated passes never drift.
3. **Chapter `q-e31-07` (`Sim-12` preset 2 `numCurrency` and non-idempotent counterexample)**: With all switches off, metrics read `WER = 100.00%` (`1/1`), `CER = 62.07%` (`18/29`), and `MER = 133.33%` (`16/12`). Enabling `sw_numNorm + sw_stripPunct + sw_cjkSpaceSplit` isolates `Boston -> Austin`, dropping scores to `WER = 10.00%` (`1/10`), `CER = 9.38%` (`3/32`), and `MER = 7.69%` (`1/13`). Turning on `sw_asymmetric` explodes them to `WER = 1000.00%` (`+990.00 pp`), `CER = 41.38%` (`+32.00 pp`), and `MER = 25.00%` (`+17.31 pp`). A non-idempotent regex like `re.sub(r"a", "aa", s)` doubles every `a` on each pass ($f(\text{"a"}) = \text{"aa"} \ne f(f(\text{"a"})) = \text{"aaaa"}$), corrupting multi-stage reproducibility.

</details>

**One-Line Pitfall**: Comparing ASR error rates across papers without locking one symmetric, idempotent normalizer lets formatting differences dwarf real model gains.

---

<a id="e31-03"></a>

### E31-03 · Code-Switched MER vs. Unsafe Whitespace WER, Raw CER, and `RTF_hop` Latency

`[T1 Warm-Up · Hand Calculation]` | Legacy `E15-03` | Linked to [`q-e31-03`](../chapters_en/31_eval-principles-anti-shortcuts.md#q-e31-03) | Repro: `python3 scripts/omni_lab.py run E15-03 --trace`

**Prompt**: Compare whitespace WER, raw CER, and standard MER on an equivalent-meaning punctuation pair and a single English-word substitution (*"qing3 da3 kai1 Whisper mo2 xing2"* vs. *"qing3 da3 kai1 WavLM mo2 xing2"*). Then hand-compute $\mathrm{RTF}_{\mathrm{hop}}$, backlog per second, and $L_{\mathrm{algo}}$ for `q-e31-03` (`400 ms` window, `100 ms` hop, `2` lookahead frames, `115 ms` step time at `8` streams).

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Equivalent punctuation pair**: Whitespace WER inflates to `2 / 5 = 40.00%` and punctuation-keeping CER reads `3 / 33 = 9.09%`, whereas standard MER (per Han character, per English word) accurately scores **`0 / 16 = 0.00%`**.
2. **Single English-word substitution**: Whitespace WER gives `1 / 3 = 33.33%`, while character-level CER penalizes every Latin letter and jumps to **`6 / 12 = 50.00%`**. Standard MER cleanly records **`1 / 6 = 16.67%`**.
3. **Chapter `q-e31-03` (Red Line 3 `RTF_hop` and double violation)**: By Eq. `(31-3)` and Eq. `(31-4)`, hop-normalized $\mathrm{RTF}_{\mathrm{hop}} = 115 / 100 = \mathbf{1.15} > 1$, so the model misses real-time by `15 ms` per `100 ms` hop (`150 ms` net backlog every second). The algorithmic latency floor is $L_{\mathrm{algo}} = D_{\mathrm{hop}}(1 + L_{\mathrm{la}}) = 100 \times (1 + 2) = \mathbf{300\ ms}$. Calling it "strictly causal and real-time" commits a double violation: (1) it uses `2` future lookahead frames ($L_{\mathrm{la}} = 2 > 0$), violating strict causality; (2) at `8`-way concurrency $\mathrm{RTF}_{\mathrm{hop}} = 1.15 > 1$ guarantees unbounded queuing, and only dividing by the `400 ms` sliding window yields the misleading `RTF_win = 115 / 400 = 0.2875`.

</details>

**One-Line Pitfall**: Scoring mixed Mandarin-English speech with raw character CER makes one English word error weigh as heavily as 6–10 wrong Han characters.

---

<a id="e31-04"></a>

### E31-04 · Minimum-Permutation Search for Multi-Speaker Meeting `cpWER`

`[T2 Derivation · Hand + Experiment]` | Legacy `E15-04` | Repro: `python3 scripts/omni_lab.py run E15-04 --trace`

**Prompt**: In a 3-speaker, 25-word meeting where predicted labels swap `spk_A/B` and speaker `A` has 1 wrong word (`faster -> lower`), compare unpermuted WER against `cpWER` minimized over all $3!$ speaker permutations.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Unpermuted distortion**: Scoring directly against arbitrary cluster IDs produces an inflated error rate of **`72.00%`** (`18 / 25`).
2. **Optimal permutation**: The best assignment `(spk_A -> spk_1, spk_B -> spk_0, spk_C -> spk_2)` leaves only 1 substitution (`S = 1, D = 0, I = 0`), yielding **`cpWER = 4.00%`** (`1 / 25`).

</details>

**One-Line Pitfall**: Diarization cluster IDs carry no intrinsic order; skipping global minimum-permutation matching penalizes accurate separation as catastrophic failure.

---

<a id="e31-05"></a>

### E31-05 · Red Line 1: Cross-Panel MOS Anchor Drift vs. Same-Panel Paired CMOS

`[T3 Experiment · Simulation + Statistics]` | Legacy `E15-05` | Linked to [`q-e31-02`](../chapters_en/31_eval-principles-anti-shortcuts.md#q-e31-02) | Repro: `python3 scripts/omni_lab.py run E15-05 --trace`

**Prompt**: Compare System 2's absolute MOS shift between weak and strong panels against same-panel paired CMOS. Show why rater bias $b_u$ cancels, and compute Wilcoxon rank sums for `[+1.0, +0.5, +1.5, -0.5, +2.0, +1.0]`.

$$
d_u = y_{u,A} - y_{u,B} = (\mu_A - \mu_B) + (\varepsilon_{u,A} - \varepsilon_{u,B}) \tag{S31-2}
$$

Here, $y_{u,A}$ and $y_{u,B}$ denote rater $u$'s scores for systems $A$ and $B$, $\mu_A$ and $\mu_B$ denote true means, $\varepsilon$ denotes random noise, and rater harshness bias $b_u$ cancels exactly upon subtraction.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Cross-panel drift**: System 2 scores **`3.818`** in the weak panel but drops to **`2.989`** in the strong panel—an artificial drift of **`+0.830` points**. Same-panel paired CMOS measures **`+1.345 ± 0.091`** (95% CI).
2. **Chapter `q-e31-02` hand check**: Ranking absolute values with ties gives `0.5(1.5)`, `-0.5(1.5)`, `1.0(3.5)`, `1.0(3.5)`, `1.5(5)`, and `2.0(6)`. Summing signed ranks yields $W^+ = \mathbf{19.5}$, $W^- = \mathbf{1.5}$, and mean $\bar{d} = \mathbf{+0.9167}$.

</details>

**One-Line Pitfall**: Absolute MOS scores from different papers sit on different anchor panels, so subtracting `0.2` MOS points across papers has zero statistical validity.

---

<a id="e31-06"></a>

### E31-06 · Red Line 2A: `SIM-o` vs. `SIM-r` Coloration Inflation and Cross-Codec Rank Inversion

`[T2 Derivation · Theory + Simulation]` | Legacy `E15-06` | Linked to [`q-e31-05`](../chapters_en/31_eval-principles-anti-shortcuts.md#q-e31-05) | Repro: `python3 scripts/omni_lab.py run E15-06 --trace`

**Prompt**: Compare analytical and 64-D simulated `SIM-o` / `SIM-r` for clean Codec A ($\beta_{\mathrm{col}} = 0.10$) and strongly colored Codec B ($\beta_{\mathrm{col}} = 0.68$), then verify the `toy14` parameters for `q-e31-05`.

$$
\mathrm{SIM\text{-}o} = \frac{\gamma}{\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}}, \qquad
\mathrm{SIM\text{-}r} = \frac{\alpha\gamma + \beta_{\mathrm{col}}^2}{\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}\,\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}} \tag{S31-3}
$$

Here, $\alpha$ and $\gamma$ denote preserved speaker identity in reconstructed and synthesized audio, $\eta$ denotes synthesis noise, and $\beta_{\mathrm{col}}$ denotes shared codec coloration.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Theory and 64-D simulation**: Codec A yields analytical `0.7886 / 0.7948` and simulated **`0.7867 / 0.7911`**. Codec B yields analytical `0.6024 / 0.8641` (analytical inflation **`+0.2617`**) and simulated **`0.6019 / 0.8609`**.
2. **Cause of inversion**: The numerator of `SIM-r` adds $+\beta_{\mathrm{col}}^2 = 0.4624$, letting the more distorted Codec B overtake Codec A (`rank_inverted_under_sim_r = True`).
3. **Chapter `q-e31-05` (`toy14` plug-in and `--verify`)**: System A ($\alpha = 0.92, \gamma = 0.72, \eta = 0.55, \beta_{\mathrm{col}} = 0.15$) gives $\mathrm{SIM\text{-}o}_A = \mathbf{0.7840}$ and $\mathrm{SIM\text{-}r}_A = \mathbf{0.8001}$. System B ($\alpha = 0.68, \gamma = 0.58, \eta = 0.55, \beta_{\mathrm{col}} = 0.75$) gives $\mathrm{SIM\text{-}o}_B = \mathbf{0.5292}$ and $\mathrm{SIM\text{-}r}_B = \mathbf{0.8623}$. Running `toy14_eval_trap_norm_simr.py --verify` confirms all three traps: asymmetric `asymWER = 100%` vs. symmetric `sym = 0%`, loop `loopWER = 200%`, and `SIM-r` inversion (`B = 0.862 > A = 0.800`) corrected by `SIM-o` (`A = 0.784 > B = 0.529`).

</details>

**One-Line Pitfall**: Cross-codec and cross-paper speaker cloning comparisons must report original-reference **`SIM-o`**; `SIM-r` is valid only for ablations sharing one identical codec.

---

<a id="e31-07"></a>

### E31-07 · Red Line 2B: DEAF Acoustic Blindness and AudioJudge Order-Flip Bias

`[T3 Experiment · Mechanism Simulation]` | Legacy `E15-07` | Repro: `python3 scripts/omni_lab.py run E15-07 --trace`

**Prompt**: Across 200 audio-text conflict probes and pairwise LLM-judge evaluations, quantify acoustic fidelity, text-hijack rate, first-position win rate, and bidirectional swap-consistent accuracy.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **DEAF text hijacking**: On conflict probes, acoustic fidelity falls to **`16.0%`** while text priors hijack **`84.0%`** of decisions.
2. **Bidirectional swap debiasing**: One-way judging picks the first slot **`74.0%`** of the time with **`71.0%`** raw accuracy. Running both `(A, B)` and `(B, A)` exposes a **`52.0%`** order-flip rate, and filtering to the swap-consistent subset raises accuracy to **`100.0%`**.

</details>

**One-Line Pitfall**: Calling an audio LLM judge in one direction without `(A, B)/(B, A)` swapping hands the first-listed system an unearned advantage exceeding `20 pp`.

---

<a id="e31-08"></a>

### E31-08 · `G38` Scale-Invariant `SI-SDR` (`6.0206 dB`) and `10×` Scale Orthogonality Proof

`[T3 Experiment · Derivation + Verify]` | Linked to [`q-e31-04`](../chapters_en/31_eval-principles-anti-shortcuts.md#q-e31-04) | Repro: `python3 scripts/omni_lab.py run V3-E31-08 --trace`

**Prompt**: For $\mathbf{s} = [2, 0]^\top$ and $\hat{\mathbf{s}} = [4, 2]^\top$, hand-compute the projection factor $\alpha_{\mathrm{proj}}$, `SI-SDR`, and residual orthogonality, then verify scale invariance under $10\hat{\mathbf{s}}$.

$$
\alpha_{\mathrm{proj}} = \frac{\langle \hat{\mathbf{s}}, \mathbf{s} \rangle}{\|\mathbf{s}\|_2^2}, \qquad
\mathbf{e}_{\mathrm{noise}} = \hat{\mathbf{s}} - \alpha_{\mathrm{proj}}\mathbf{s}, \qquad
\mathrm{SI\text{-}SDR} = 10\log_{10}\frac{\|\alpha_{\mathrm{proj}}\mathbf{s}\|_2^2}{\|\mathbf{e}_{\mathrm{noise}}\|_2^2} \tag{S31-4}
$$

Here, $\mathbf{s}$ and $\hat{\mathbf{s}}$ denote reference and estimated waveforms, $\alpha_{\mathrm{proj}}$ denotes the optimal scalar projection factor, and $\mathbf{e}_{\mathrm{noise}}$ denotes the orthogonal error residual.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Exact solution**: $\alpha_{\mathrm{proj}} = 8 / 4 = \mathbf{2.0}$, $\mathbf{s}_{\mathrm{target}} = [4, 0]^\top$, and $\mathbf{e}_{\mathrm{noise}} = [0, 2]^\top$, with orthogonal inner product **`0.0`** and $\mathrm{SI\text{-}SDR} = 10\log_{10} 4 = \mathbf{6.020600\ dB}$.
2. **Scale invariance**: Scaling by $10\hat{\mathbf{s}}$ multiplies both numerator and denominator by $100$ and cancels cleanly, leaving floating-point drift $< 10^{-12}\ \mathrm{dB}$ (`invariance_verified = True`).

</details>

**One-Line Pitfall**: `SI-SDR` removes global gain sensitivity, yet remains highly sensitive to sample-level timing shifts, so waveforms must be aligned before scoring.

---

<a id="e31-09"></a>

### E31-09 · `G38` Short-Time `STOI` Proxy and BS.1770-4 Relative-Gated `LUFS`

`[T3 Experiment · Signal Kernel]` | Linked to [`q-e31-04`](../chapters_en/31_eval-principles-anti-shortcuts.md#q-e31-04) | Repro: `python3 scripts/omni_lab.py run V3-E31-09 --trace`

**Prompt**: Compare clean versus noisy short-time `STOI` proxy scores, then verify how BS.1770-4 relative gating stops appended `-30 dB` silence from pulling loudness down.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **`STOI` proxy**: Clean self-comparison scores **`1.0000`**, while adding noise at $\sigma = 0.15$ drops the score to **`0.4733`** (exact `0.473286`).
2. **`LUFS` gating**: The active speech segment measures **`-16.9701 LUFS`**. After appending `-30 dB` silence, those blocks clear the `-70 LUFS` absolute gate but fall below the `-10 LU` relative gate. Discarding **`5`** quiet blocks keeps gated loudness at **`-17.8707 LUFS`** (drift **`0.901 dB`**), whereas ungated RMS drops to **`-19.9759 LUFS`** (drift **`3.006 dB`**).

</details>

**One-Line Pitfall**: Ungated RMS loudness normalization boosts clips with long pauses by over `3 dB`, breaking fairness in blind A/B listening tests.

---

<a id="e31-10"></a>

### E31-10 · `G38` `AR-01` Audio-Masking Gate and Within-Class Orthogonal Deconfounding

`[T2 Derivation · Gating + Deconfounding]` | Linked to [`q-e31-01`](../chapters_en/31_eval-principles-anti-shortcuts.md#q-e31-01) / [`q-e31-08`](../chapters_en/31_eval-principles-anti-shortcuts.md#q-e31-08) | Repro: `python3 scripts/omni_lab.py run V3-E31-10 --trace`

**Prompt**: Evaluate three models under `AR-01` ($\Delta_{\min} = 0.10$, blind ceiling `0.60`), and summarize the six audit questions in `q-e31-01` plus within-class orthogonal deconfounding $\mathbf{P}_\perp$ in `q-e31-08`.

$$
\Delta_{\mathrm{audio}} = \mathrm{Acc}_{\mathrm{audio}} - \mathrm{Acc}_{\mathrm{blind}}, \qquad
\mathrm{Gate}_{\mathrm{AR\text{-}01}} = \mathbb{I}\!\left(\Delta_{\mathrm{audio}} \ge 0.10 \;\land\; \mathrm{Acc}_{\mathrm{blind}} \le 0.60\right) \tag{S31-5}
$$

Here, $\mathrm{Acc}_{\mathrm{audio}}$ and $\mathrm{Acc}_{\mathrm{blind}}$ denote accuracy with real audio versus silence, and $\Delta_{\mathrm{audio}}$ denotes net acoustic gain.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Three-model verdict**: The audio-grounded model (`0.84 vs. 0.32`) gains **`+0.52`** and passes. The text-shortcut model (`0.84 vs. 0.79`) gains only **`+0.05`** and is blocked. The boundary model (`0.75 vs. 0.65`) exceeds the `0.60` blind ceiling and is still blocked (`high_blind_blocked = True`).
2. **Linked `q-e31-01, 08`**: Challenge `MMAU` version and audio-masking deltas, `SIM-o/r`, `RTF_hop`, hardware SKU, CIs, and matched-protocol baselines. Subtracting within-class embeddings isolates pure device offset $[0, 3]^\top$ so $\mathbf{P}_\perp$ preserves the target signal, whereas subtracting a global cross-class mean destroys class separation.

</details>

**One-Line Pitfall**: `AR-01` must enforce both a minimum acoustic gain and a maximum blind ceiling so text-leaked datasets with `> 60%` blind accuracy never sneak past gating.

---

<a id="e31-11"></a>

### E31-11 · `AR-01..08` Eight-Gate Anti-Shortcut Batch Audit and MVP Release Review

`[T4 System · Full-Gate Closure]` | Linked to [`q-e31-09`](../chapters_en/31_eval-principles-anti-shortcuts.md#q-e31-09) / [`q-e31-10`](../chapters_en/31_eval-principles-anti-shortcuts.md#q-e31-10) / [`q-e31-11`](../chapters_en/31_eval-principles-anti-shortcuts.md#q-e31-11) | Repro: `python3 scripts/omni_lab.py run V3-E31-11 --trace`

**Prompt**: Batch-verify all eight `AR-01..08` gates plus the `Yes-Rate = 0.71` veto. Then adjudicate `q-e31-09` (`85% / 34% / 64% / 78%`), compute the Elo sample size and $\mathrm{Pass}^4$ bias in `q-e31-10`, and outline the 25-clip MVP fix in `q-e31-11`.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Eight-gate audit**: All **`8 / 8`** `AR-01..08` checks pass, including zero hardcoded scores across all 60 recipes in `benchmarks_cli.json`. The counterexample `Yes-Rate = 0.71` (bias `0.21 > 0.20`) triggers the `AR-04` red card (`True`).
2. **Chapter `q-e31-09` (`AR-01 / AR-02 / AR-04` ruling)**: (1) `AR-01`: net gain $\Delta_{\mathrm{audio}} = 85\% - 64\% = +21\ \mathrm{pp} \ge 10\ \mathrm{pp}$, yet blind accuracy **`64% > 60%`** breaches the ceiling and triggers an `AR-01` veto for text leakage. (2) `AR-02`: conditional retention $P(\mathrm{Multi} \mid \mathrm{Single}) = 34\% / 85\% = \mathbf{40.0\%}$, exposing a `60.0%` collapse from single-hop to multi-hop reasoning. (3) `AR-04`: affirmative bias $\lvert 78\% - 50\% \rvert = \mathbf{28\ \mathrm{pp}} > 20\ \mathrm{pp}$ triggers an `AR-04` veto. Overall release decision: **immediate veto (`BLOCK`)**.
3. **Linked `q-e31-10..11`**: Resolving a `15`-point Elo gap requires $n \ge (681 / 15)^2 \approx \mathbf{2{,}061}$ matches. For two tasks at `0.90` and `0.50`, true $\mathrm{Pass}^4 = \mathbf{0.3593}$, whereas taking the fourth power of the mean yields **`0.2401`** (`11.92 pp` underestimate). Gaining 1 clip out of 25 carries no statistical power; expand within two days to a `150–300`-clip four-stratum read-only MVP benchmark.

</details>

**One-Line Pitfall**: Approving a release because a model wins one extra clip on a 25-sample test set mistakes sampling noise for engineering progress.
