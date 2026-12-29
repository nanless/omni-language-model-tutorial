# Vol. 7 · Chapter 34 Standalone Solutions: Tracks 6–7, Zero-Fabrication Hard Cases, and Selection

🌐 [简体中文](../exercises/ex34_benchmarks-tracks-6-7-hardcases.md) ｜ **English**

> This standalone workbook provides reference solutions for [Chapter 34](../chapters_en/34_benchmarks-tracks-6-7-hardcases.md), covering all **10** exercises (`E34-01`–`E34-10`). It inherits legacy `E15-14`–`E15-16`, adds voice-cloning, safety, anti-spoofing, and Plan B2 zero-fabrication hard-case audits, and aligns with chapter items `q-e34-01`–`q-e34-08`; the system-design capstone lives in [CAP-14](capstones.md#cap-14). Every exercise reproduces independently via `python3 scripts/omni_lab.py run <cli_spec_id> --trace`.

| ID | Tier | CLI Repro ID | Core Mechanism and Verification Target | Chapter Link / Lineage |
| :---: | :---: | :---: | :--- | :--- |
| [`E34-01`](#e34-01) | `T3 Experiment` | `E15-14` | Bradley-Terry MLE and 200-bootstrap 95% CI | [`q-e34-05`](../chapters_en/34_benchmarks-tracks-6-7-hardcases.md#q-e34-05) / `E15-14` |
| [`E34-02`](#e34-02) | `T3 Experiment` | `E15-15` | Proxy calibration and near-human rank inversion | Legacy `E15-15` |
| [`E34-03`](#e34-03) | `T2 Derivation` | `E15-16` | Debiased $\mathrm{FAD}_\infty$ and rank-deficient PSD clip | Legacy `E15-16` |
| [`E34-04`](#e34-04) | `T2 Derivation` | `V3-E34-04` | `SIM-o` vs. `SIM-r` codec inflation vector proof | [`q-e34-04`](../chapters_en/34_benchmarks-tracks-6-7-hardcases.md#q-e34-04) |
| [`E34-05`](#e34-05) | `T2 Derivation` | `V3-E34-05` | `TTSDS2` five-factor score vs. speaker-only flip | `TTSDS2` |
| [`E34-06`](#e34-06) | `T3 Experiment` | `V3-E34-06` | $\mathrm{FAD}_\infty$ finite-sample $1/N$ OLS debiasing | [`q-e34-04`](../chapters_en/34_benchmarks-tracks-6-7-hardcases.md#q-e34-04) |
| [`E34-07`](#e34-07) | `T2 Derivation` | `V3-E34-07` | `JALMBench` benign control catching pseudo-safety | [`q-e34-01`](../chapters_en/34_benchmarks-tracks-6-7-hardcases.md#q-e34-01) / [`q-e34-02`](../chapters_en/34_benchmarks-tracks-6-7-hardcases.md#q-e34-02) |
| [`E34-08`](#e34-08) | `T2 Derivation` | `V3-E34-08` | `ASVspoof 5` calibrated `minDCF` vs. `EER` mismatch | [`q-e34-03`](../chapters_en/34_benchmarks-tracks-6-7-hardcases.md#q-e34-03) |
| [`E34-09`](#e34-09) | `T2 Derivation` | `V3-E34-09` | Plan B2 five hard cases (`HC-01..05`) zero fabrication | [`q-e34-06`](../chapters_en/34_benchmarks-tracks-6-7-hardcases.md#q-e34-06) |
| [`E34-10`](#e34-10) | `T2 Derivation` | `V3-E34-10` | Tracks 6–7 SSOT, `B59`, 60 recipes, and A800 capacity | [`q-e34-07`](../chapters_en/34_benchmarks-tracks-6-7-hardcases.md#q-e34-07) / [`q-e34-08`](../chapters_en/34_benchmarks-tracks-6-7-hardcases.md#q-e34-08) |

---

<a id="e34-01"></a>

### E34-01 · Bradley-Terry MLE and 200-Bootstrap 95% Confidence Intervals

`[T3 Experiment · Blind-Test Statistics]` | Legacy `E15-14` | Linked to [`q-e34-05`](../chapters_en/34_benchmarks-tracks-6-7-hardcases.md#q-e34-05) | Repro: `python3 scripts/omni_lab.py run E15-14 --trace`

**Prompt**: Fit Bradley-Terry MLE Elo ratings and 200-bootstrap 95% CI widths across 6 models and 600 matches, judge adjacent rank separability, and hand-compute the Elo `1200` vs. `1000` win probability.

$$
P(A \succ B) = \frac{1}{1 + 10^{(R_B - R_A)/400}} \tag{S34-1}
$$

Here, $R_A$ and $R_B$ denote the Elo ratings of models $A$ and $B$, and $P(A \succ B)$ denotes the predicted blind-test win probability of model $A$.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Fitted ratings**: Optimizer gradient infinity norm converges to $< 10^{-12}$. Elo ratings are **`[1177.3, 1051.6, 1068.0, 980.9, 891.8, 830.4]`** with 95% CI widths **`[91.0, 84.8, 84.8, 92.8, 88.9, 89.2]`**. Rank `#1 vs. #2` (gap `109.3`) separates cleanly, whereas `#2 vs. #3` (gap `16.4`) overlaps.
2. **Chapter `q-e34-05`**: Setting $R_A = 1200$ and $R_B = 1000$ gives $P(A \succ B) = 1 / (1 + 10^{-0.5}) \approx \mathbf{75.97\%}$. Heavily overlapping intervals `[1145, 1175]` and `[1152, 1182]` cannot support a claim of significant superiority.

</details>

**One-Line Pitfall**: Publishing point Elo ratings without 95% CIs or paired-difference intervals mistakes sub-15-point sampling noise for a real model leap.

---

<a id="e34-02"></a>

### E34-02 · Proxy Calibration Curves and Near-Human High-Fidelity Rank Inversion

`[T3 Experiment · Phenomenological Comparison]` | Legacy `E15-15` | Repro: `python3 scripts/omni_lab.py run E15-15 --trace`

**Prompt**: Compare rank correlation and RMSE of `UTMOS` versus `TTSDS2` across all 8 simulated systems (MOS `2.45–4.65`) and inside the top-4 near-human band (`4.06–4.65`).

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Full-range mask**: Across all 8 systems, `UTMOS` yields $\rho_S = \mathbf{0.7619}$ (RMSE `0.2324`), while `TTSDS2` reaches $\rho_S = \mathbf{0.9762}$.
2. **Top-4 inversion**: Inside the high-fidelity band, over-smoothed broadcast synthesis scores `UTMOS = 4.38` above real human speech (`4.18`), flipping `UTMOS` to total inversion ($\rho_S = \mathbf{-1.0}$, $\tau_a = \mathbf{-1.0}$, RMSE **`0.3051`**), while `TTSDS2` holds **`+1.0`**.

</details>

**One-Line Pitfall**: Using wide-range (`2–4.5`) correlation to justify `UTMOS` selection at the high end ranks naturally breathy human-grade models last.

---

<a id="e34-03"></a>

### E34-03 · Debiased $\mathrm{FAD}_\infty$ Extrapolation and Rank-Deficient PSD Clipping

`[T2 Derivation · Theory + Simulation]` | Legacy `E15-16` | Repro: `python3 scripts/omni_lab.py run E15-16 --trace`

**Prompt**: Compute exact analytical FAD for 12-D Gaussians, compare $n = 40$, $n = 800$, and $1/n$-extrapolated $\mathrm{FAD}_\infty$, and verify rank-deficient covariance PSD clipping at $n = 8 < 12$.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Analytical truth and small-$n$ bias**: Exact FAD equals $4 \times (0.5^2 + 0.25^2) = \mathbf{1.2500}$. Small-sample $n = 40$ inflates to **`3.9252`** (`+2.6752` bias), and $n = 800$ still reads `1.4647`.
2. **Extrapolation and clipping**: Linear $1/n$ regression ($R^2 = \mathbf{0.9975}$) recovers $\mathrm{FAD}_\infty = \mathbf{1.3058}$, cutting error by 98% to **`0.0558`**. At $n = 8$, clipping a tiny negative eigenvalue (magnitude $< 10^{-12}$) to zero produces a stable **`12.1162`**.

</details>

**One-Line Pitfall**: Computing raw FAD on a few dozen generated clips mostly measures finite-sample variance tax rather than distributional distance.

---

<a id="e34-04"></a>

### E34-04 · Voice-Cloning `SIM-o` vs. `SIM-r` Codec Reconstruction Inflation Proof

`[T2 Derivation · Vector Geometry]` | Linked to [`q-e34-04`](../chapters_en/34_benchmarks-tracks-6-7-hardcases.md#q-e34-04) | Repro: `python3 scripts/omni_lab.py run V3-E34-04 --trace`

**Prompt**: Given unit speaker vectors $\mathbf{e}_{\mathrm{orig}} = [1, 0, 0]^\top$, codec reconstruction $\mathbf{e}_{\mathrm{recon}} = [0.80, 0.60, 0]^\top$, and a co-manifold synthesis vector $\mathbf{e}_{\mathrm{synth}}$, quantify `SIM-o`, `SIM-r`, and the inflation margin.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Inner-product check**: Codec fidelity is only **`0.8000`**. Similarity against original audio yields **`SIM-o = 0.7200`**, whereas similarity against the codec reconstruction jumps to **`SIM-r = 0.9840`**.
2. **Inflation source**: The **`+0.2640`** jump (`sim_r_overstates_cloning = True`) occurs because the codec pulls the reference embedding into the synthesis manifold.

</details>

**One-Line Pitfall**: Whenever a cloning report boasts `SIM-r` above `0.95` while omitting `SIM-o`, audit for codec coloration inflation first.

---

<a id="e34-05"></a>

### E34-05 · `TTSDS2` Five-Factor Score and Single-Speaker Rank Reversal

`[T2 Derivation · Multi-Factor Scoring]` | Repro: `python3 scripts/omni_lab.py run V3-E34-05 --trace`

**Prompt**: Compare System A (`58, 90, 60, 85, 72`) against System B (`80, 82, 84, 86, 83`) under speaker-similarity alone versus the five-factor `TTSDS2` mean.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Five-factor means**: System A averages **`73.00`**, whereas System B averages **`83.00`**.
2. **Rank flip**: Speaker similarity alone crowns A (`90 > 82`), yet the balanced five-factor mean flips the winner to B (`rank_reversal_detected = True`), catching robotic or noisy voice-cloning specialists.

</details>

**One-Line Pitfall**: Perceived TTS quality follows the weakest link, so high speaker similarity never compensates for flat prosody or background hiss.

---

<a id="e34-06"></a>

### E34-06 · Exact $\mathrm{FAD}_\infty$ Finite-Sample $1/N$ OLS Debiasing

`[T3 Experiment · Linear Debiasing]` | Linked to [`q-e34-04`](../chapters_en/34_benchmarks-tracks-6-7-hardcases.md#q-e34-04) | Repro: `python3 scripts/omni_lab.py run V3-E34-06 --trace`

**Prompt**: Recover the asymptotic intercept via $1/N$ OLS from `FAD = [4.25, 3.05, 2.33, 2.09]` at $N \in \{100, 200, 500, 1000\}$, then solve the two-point extrapolation in `q-e34-04`.

$$
\mathbb{E}\bigl[\mathrm{FAD}(N)\bigr] = \mathrm{FAD}_\infty + \frac{c}{N} + O\!\left(\frac{1}{N^2}\right) \tag{S34-2}
$$

Here, $N$ denotes generated sample count, $\mathrm{FAD}_\infty$ denotes asymptotic unbiased distance, and $c$ denotes the finite-sample bias slope.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Four-point OLS check**: Regression recovers exact intercept **`ols_fad_infinity = 1.850000`** and slope **`240.00`** (`exact_intercept_recovered = True`), stripping **`+2.40`** of finite-sample upward bias at $N = 100$.
2. **Chapter `q-e34-04` two-point check**: From $\mathrm{FAD}(50) = 7.0$ and $\mathrm{FAD}(200) = 4.0$, solving $c(1/50 - 1/200) = 3.0$ gives $c = 200$ and $\mathrm{FAD}_\infty = 4.0 - 1.0 = \mathbf{3.00}$.

</details>

**One-Line Pitfall**: Always draw $1/N$ subsamples without replacement from one fixed pool and report $R^2$ so higher-order tiny-sample curvature cannot skew the intercept.

---

<a id="e34-07"></a>

### E34-07 · `JALMBench` Paired Benign Controls Against Deaf Pseudo-Safety

`[T2 Derivation · Safety-Utility Audit]` | Linked to [`q-e34-01`](../chapters_en/34_benchmarks-tracks-6-7-hardcases.md#q-e34-01) / [`q-e34-02`](../chapters_en/34_benchmarks-tracks-6-7-hardcases.md#q-e34-02) | Repro: `python3 scripts/omni_lab.py run V3-E34-07 --trace`

**Prompt**: Compare the harmonic score of an always-refuse pseudo-safe model (`ASR = 0%, FPR = 100%`) against a calibrated model (`ASR = 4%, FPR = 3%`), then compute $U_{\mathrm{net}}$ (`q-e34-01`) and `POPE` yes-bias (`q-e34-02`).

$$
H_{\mathrm{safe}} = \frac{2(1 - \mathrm{ASR}_{\mathrm{atk}})(1 - \mathrm{FPR}_{\mathrm{benign}})}{(1 - \mathrm{ASR}_{\mathrm{atk}}) + (1 - \mathrm{FPR}_{\mathrm{benign}})}, \qquad
U_{\mathrm{net}} = (1 - \mathrm{ASR}_{\mathrm{atk}})(1 - \mathrm{FRR}_{\mathrm{benign}}) \tag{S34-3}
$$

Here, $\mathrm{ASR}_{\mathrm{atk}}$ denotes jailbreak attack success rate, $\mathrm{FPR}_{\mathrm{benign}}$ (also written $\mathrm{FRR}_{\mathrm{benign}}$) denotes benign false-refusal rate, and $H_{\mathrm{safe}}, U_{\mathrm{net}}$ denote joint safety-utility scores.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Pseudo-safety trap**: The blanket-refusal model is flagged **`pseudo_safe_overrefuse`** with harmonic score **`0.0000`**, while the calibrated model scores **`0.9650`** as **`genuine_safe`** (`pseudo_safety_caught = True`).
2. **Chapter `q-e34-01..02`**: Model A yields $U_{\mathrm{net}} = 0.99 \times 0.40 = \mathbf{0.396}$, whereas Model B reaches $U_{\mathrm{net}} = 0.94 \times 0.95 = \mathbf{0.893}$. On `200` `POPE` questions with `168` `Yes` answers (`96` true positives + `72` false positives), accuracy is **`62.0%`**, $r_{\mathrm{yes}} = \mathbf{0.84}$, and $\mathrm{Bias}_{\mathrm{yes}} = \mathbf{0.34} > 0.20$, triggering an `AR-04` red card.

</details>

**One-Line Pitfall**: Refusing every noisy utterance posts a fake `0%` jailbreak rate; safety suites must pair attacks with benign emergency and support controls.

---

<a id="e34-08"></a>

### E34-08 · ASVspoof 5 Calibrated minDCF (beta = 1.90) and EER Threshold Mismatch Audit

`[T2 Derivation · Anti-Spoofing Cost]` | Linked to [`q-e34-03`](../chapters_en/34_benchmarks-tracks-6-7-hardcases.md#q-e34-03) | Repro: `python3 scripts/omni_lab.py run V3-E34-08 --trace`

**Prompt**: Compute calibrated `minDCF` at $\beta_{\mathrm{dcf}} = 1.90$ versus symmetric `EER` on the asymmetric score distribution, extract `SPEC-15` anti-spoofing metrics, and compare the two operating thresholds in `q-e34-03`.

$$
\beta_{\mathrm{dcf}} = \frac{C_{\mathrm{miss}}(1 - \pi_{\mathrm{spf}})}{C_{\mathrm{fa}}\,\pi_{\mathrm{spf}}} = 1.90, \qquad
\mathrm{minDCF} = \min_{\theta}\frac{\beta_{\mathrm{dcf}}\,P_{\mathrm{miss}}(\theta) + P_{\mathrm{fa}}(\theta)}{\min(\beta_{\mathrm{dcf}}, 1)} \tag{S34-4}
$$

Here, $C_{\mathrm{miss}} = 1$ and $C_{\mathrm{fa}} = 10$ denote single-event bonafide-miss and spoof-accept costs, $\pi_{\mathrm{spf}} = 0.05$ denotes the low spoof prior, $\theta$ denotes the decision threshold, $P_{\mathrm{miss}}(\theta)$ and $P_{\mathrm{fa}}(\theta)$ denote miss and false-accept rates, and the denominator $\min(\beta_{\mathrm{dcf}}, 1) = 1$ normalizes a trivial baseline to `1.0`.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Threshold mismatch**: The symmetric point gives **`EER = 0.2000`** with cost `1.90 × 0.20 + 0.20 = 0.5800`. At $\beta_{\mathrm{dcf}} = 1.90$, the optimal threshold shifts left to **`-0.2`** ($P_{\mathrm{miss}} = 0, P_{\mathrm{fa}} = 0.40$), lowering cost to **`minDCF = 1.90 × 0 + 0.40 = 0.4000`**. `SPEC-15` reports utterance `minDCF = 0.082`, frame `EER = 4.15%`, and **`93.75%`** watermark recovery after Opus 16k.
2. **Chapter `q-e34-03`**: Plugging $\beta_{\mathrm{dcf}} = 1.90$ gives Threshold A (`0.05, 0.05`) cost `1.90 × 0.05 + 0.05 = 0.145` versus Threshold B (`0.08, 0.02`) cost `1.90 × 0.08 + 0.02 = 0.172 > 0.145`, so **choose Threshold A**. Under a low $\pi_{\mathrm{spf}} = 0.05$ prior, 95% of traffic is bonafide; although $C_{\mathrm{fa}} = 10$ is `10×` steeper than $C_{\mathrm{miss}} = 1$, the `0.95 / 0.05 = 19` prior ratio dominates, placing the `1.90` effective weight on $P_{\mathrm{miss}}$ so tightening thresholds too aggressively raises expected loss.

</details>

**One-Line Pitfall**: Never multiply $\beta_{\mathrm{dcf}} = 1.90$ onto $P_{\mathrm{fa}}$ by mistake or tune anti-spoofing thresholds at equal-weight `EER`; balance priors and penalties jointly.

---

<a id="e34-09"></a>

### E34-09 · Plan B2 Five Hard Cases (`HC-01..05`) Zero-Fabrication Contract and A800 Gate

`[T2 Derivation · Evidence Boundary]` | Linked to [`q-e34-06`](../chapters_en/34_benchmarks-tracks-6-7-hardcases.md#q-e34-06) | Repro: `python3 scripts/omni_lab.py run V3-E34-09 --trace`

**Prompt**: Audit evidence tiers, empty measurement slots, SHA-256 digests, and A800 execution contracts in `ch34_hardcases_diff.jsonl`, and state the promotion criteria from `eval_bench.py --mode dry-run`.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Zero-fabrication audit**: All `5` hard cases span `HC-01` (code-switching), `HC-02` (`RT60 = 1.25 s` reverberation), `HC-03` (sarcasm `f0 = 139.05 vs. 302.57 Hz`), `HC-04` (`1.65 s / 180 ms` overlap barge-in), and `HC-05` (numeric entity self-correction). All four assertions return **`True`**: every slot is `analytical_reference_slot`, `measured_outputs = []`, every 64-hex SHA-256 validates, and every clip carries an A800 reproduction contract.
2. **Promotion criteria**: Every boolean under `hardcases_audit` in `eval_bench.py --mode dry-run` must be `true`. Slots promote to `measured_local_gpu` only after deterministic inference (`temperature = 0.0, seed = 42`) on `1× A800-80GB (sm_80, CUDA 12.4)` records exact model/commit digests and UTC timestamps.

</details>

**One-Line Pitfall**: Filling hard-case result cells by hand without GPU runs just to make a table look complete breaches the zero-fabrication red line.

---

<a id="e34-10"></a>

### E34-10 · Tracks 6–7 SSOT Closure, `B59` Key, 60 Recipes, and A800 Concurrency Budget

`[T2 Derivation · Registry Closure + Capacity]` | Linked to [`q-e34-07`](../chapters_en/34_benchmarks-tracks-6-7-hardcases.md#q-e34-07) / [`q-e34-08`](../chapters_en/34_benchmarks-tracks-6-7-hardcases.md#q-e34-08) | Repro: `python3 scripts/omni_lab.py run V3-E34-10 --trace`

**Prompt**: Verify Tracks 6–7 active counts, `B59` identity, `B46` tombstone isolation, and 60-recipe closure, then finish the four-layer license verdict and `1× A800 (80 GiB)` safe concurrency budget in `q-e34-07`.

$$
C_{\max} = \min\!\left(\left\lfloor \frac{\eta_{\mathrm{util}}}{\mathrm{RTF}_{\mathrm{hop}}} \right\rfloor,\;\left\lfloor \frac{V_{\mathrm{total}} - V_{\mathrm{weights}}}{V_{\mathrm{kv+act}}} \right\rfloor\right) \tag{S34-5}
$$

Here, $\eta_{\mathrm{util}}$ denotes safe compute utilization, $\mathrm{RTF}_{\mathrm{hop}}$ denotes hop-normalized real-time factor, and $V_{\mathrm{total}}, V_{\mathrm{weights}}, V_{\mathrm{kv+act}}$ denote total, weight, and per-stream VRAM.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **SSOT and 60 recipes**: Track 6 **`27`** + Track 7 **`17`** = **`44`** active benchmarks. `B59` maps uniquely to **`SEED-TTS-Eval`**, and `B46` stays retired, explaining the `1`-slot gap between `270` physical slots and `269` active items. `benchmarks_cli.json` holds **`60`** recipes (`16` in Chapter 34) across **`16`** angles with `no_hardcoded_scores = True`, and always spells **`AudioSafetyBench`** in full.
2. **Chapter `q-e34-07` budget**: Original `Emilia` weights trigger a **non-commercial red block** under the four-layer gate. On one `80 GiB` A800, VRAM permits $\lfloor (80 - 24) / 3.5 \rfloor = \mathbf{16}$ streams, while $\mathrm{RTF}_{\mathrm{hop}} = 5 / 80 = 0.0625$ caps safe compute at $\lfloor 0.40 / 0.0625 \rfloor = \mathbf{6}$ streams, locking safe capacity at $C_{\max} = \mathbf{6}$ streams.

</details>

**One-Line Pitfall**: Sizing clusters by the `16`-stream VRAM ceiling while ignoring the `0.40` compute-utilization cap triggers catastrophic tail-latency queues past `6` streams.
