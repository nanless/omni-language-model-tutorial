# Workbook: Chapter 15: Datasets, Benchmarks, Evaluation Red Lines & Selection

🌐 [简体中文](../exercises/ex15_evaluation-benchmarks-selection.md) ｜ **English**

> This companion workbook collects all **16** zero-GPU exercises and progressive solutions (`E15-01–E15-16`) for [Chapter 15: Datasets, Benchmarks, Evaluation Red Lines & Selection](../chapters_en/15_evaluation-benchmarks-selection.md) in Volume III alongside the main monograph.
>
> - **Back to chapter**: [Chapter 15: Datasets, Benchmarks, Evaluation Red Lines & Selection](../chapters_en/15_evaluation-benchmarks-selection.md)
> - **Check student stubs**: `.venv/bin/python scripts/omni_lab.py check ch15`
> - **List chapter runners**: `.venv/bin/python scripts/omni_lab.py run ch15 --list`

---

### 15.8.2 16 Zero-GPU Hands-On Exercises (`E15-01`–`E15-16`)

Run all 16 deterministic experiments (`seed=2026`, `codes/chapters/ch14/core/`) on CPU in ~`0.2 s` from the repository root:

```bash
.venv/bin/python -m codes.chapters.ch14.chapter14_experiments
```

Below are **5 essential core exercises** (covering edit distance, normalization, `SIM-r` inversion, 4-layer licensing, and Pareto selection), followed by the remaining **11 extended exercises** inside a collapsible drawer.

<a id="e15-01"></a>

#### E15-01 `[Warm-up · Pencil & Paper]`: Minimum Edit Distance WER / CER & Silence-Loop Upper Bound

*Cross-chapter spiral link: connects [Chapter 4 E04-01](ex04_asr-translation-speaker.md#e04-01) and [Appendix A E21-15](ex21_appendix-symbols-math.md#e21-15).*

Using Eq. `(15-2)`–`(15-4)`, compare reference `"we test clean speech models on real data"` against `"we build clean speech on real audio data"` to find $N_{\mathrm{ref}}, N_C, N_S, N_D, N_I$, and WER. Then compute WER when 4 loops of `"thank you"` follow `"hello world"`, plus CER on a 7-character Mandarin reference (*jintian tianqi feichang hao*) with 1 deleted and 1 inserted character.

<details><summary>Hint</summary>

Check conservation $N_C + N_S + N_D = N_{\mathrm{ref}}$ first; 4 loops of `"thank you"` add 8 insertions over a 2-word denominator, showing WER has no `100%` cap.

</details>
<details><summary>Key Step</summary>

Exact matches are `we, clean, speech, on, real, data` ($N_C = 6$), with `test → build` ($N_S = 1$), dropped `models` ($N_D = 1$), and inserted `audio` ($N_I = 1$), giving $\mathrm{WER} = 3/8 = \mathbf{0.3750\ (37.50\%)}$.

</details>
<details><summary>Final Answer</summary>

- English sentence: $N_{\mathrm{ref}}=8,\ N_C=6,\ N_S=1,\ N_D=1,\ N_I=1,\ \mathrm{WER}=\mathbf{37.50\%}$.
- Silence loop: $N_{\mathrm{ref}}=2,\ N_I=8 \implies \mathrm{WER}=8/2=\mathbf{4.00\ (400\%)}$.
- 7-character Mandarin pair: 1 deletion ($N_D=1$) + 1 insertion ($N_I=1$) $\implies \mathrm{CER}=2/7\approx\mathbf{0.2857\ (28.57\%)}$.

</details>

<a id="e15-02"></a>

#### E15-02 `[Core · Zero-GPU Lab]`: Five Whisper Normalizer Traps & Asymmetric Mismatch Bias

Run `E15-02` on §15.3.2's 5 English pairs (33 normalized words; only `Boston → Austin` is a true error), comparing raw unnormalized, basic lowercase/strip, bilateral Whisper, and hypothesis-only Whisper micro-WER.

<details><summary>Hint</summary>

Bilateral Whisper normalization must hit $1/33 = 3.03\%$; normalizing only the hypothesis misaligns casing, punctuation, and numerals everywhere.

</details>
<details><summary>Final Answer</summary>

Raw **`62.50%`** → basic strip **`44.12%`** → bilateral Whisper **`3.03%`** → asymmetric hypothesis-only **`71.88%`**. Raw vs. bilateral gap **`59.47 pp`**; asymmetric vs. bilateral gap **`68.84 pp`** (`68.85 pp` from rounded numbers; Fig. 65a).

</details>

<a id="e15-06"></a>

#### E15-06 `[Core · Hand Calc + Lab]`: Red Line 2A — `SIM-o` vs. `SIM-r` Coloration Inflation & Rank Inversion

Using Eq. `(15-6)`–`(15-7)`, hand-compute theoretical `SIM-o`, `SIM-r`, and $\Delta_{\mathrm{SIM}}$ for codec A ($\alpha=0.95, \gamma=0.78, \eta=0.60, \beta_{\mathrm{col}}=0.10$) and colored codec B ($\alpha=0.72, \gamma=0.66, \eta=0.55, \beta_{\mathrm{col}}=0.68$), then run `E15-06` (64D noisy $\sigma=0.06$, 120 utterances) to compare empirical means.

<details><summary>Hint</summary>

Watch the $+\beta_{\mathrm{col}}^2$ term in `SIM-r`: for B, $\beta_{\mathrm{col}}^2 = 0.4624$ nearly rivals the true speaker term $\alpha\gamma = 0.4752$.

</details>
<details><summary>Final Answer</summary>

- Analytic: A gets `SIM-o = 0.7886`, `SIM-r = 0.7948`; B gets `SIM-o = 0.6024`, `SIM-r = 0.8641` (bias **`+0.2617`**).
- 64D empirical: A `0.7867 / 0.7911`, B `0.6019 / 0.8609`—**rank flips under `SIM-r` (wrongly putting B > A)**.

</details>

<a id="e15-10"></a>

#### E15-10 `[Core · Hand Calc + Lab]`: Four-Layer Commercial License Gate Audit

Under policy "commercial cloud on Pipecat, `2M USD` annual revenue," audit 8 stacks via Eq. `(15-9)` and §15.5 for `PASS / BLOCK`: `Qwen2.5-Omni-7B`, `Qwen2.5-Omni-3B`, `F5-TTS`, `Qwen3-TTS-12Hz + AudioSeal`, `livekit-turn-detector + silero-vad`, `pipecat-smart-turn-v3 + silero-vad`, `LivePortrait`, and `NeMo-Parakeet-TDT-0.6B-v2 + NeMo-Sortformer (v1)`.

<details><summary>Final Answer</summary>

Triggers **`5` `BLOCK`** and **`3` `PASS`**: blocked are `Qwen2.5-Omni-3B` (L2 NC), `F5-TTS` (L2+L3 Emilia NC), `livekit-turn-detector` on Pipecat (L2/L4 runtime lock), `LivePortrait` (L4 InsightFace NC), and offline `Sortformer v1` (L2 NC; upgrading to `v2/v2.1` passes); passed are `Qwen2.5-Omni-7B`, `Qwen3-TTS-12Hz + AudioSeal`, and `pipecat-smart-turn-v3 + silero-vad`.

</details>

<a id="e15-12"></a>

#### E15-12 `[Core · Hand Calc + Lab]`: Hard-Constraint Pareto Selection — Live Support (S1) & Offline Mobile (S2)

Apply Eq. `(15-10)` to both 6-candidate exercise pools (synthetic teaching figures, not cross-product rankings):

- **Scenario S1** (commercial, TTFA $\le 400\ \mathrm{ms}$, cost $\le 0.08\ \mathrm{USD/min}$, task $\ge 70$; optimize latency $\downarrow$, cost $\downarrow$, task $\uparrow$): (1) `gemini-live-1` (comm, 390 ms, 0.029, 79.6); (2) `gpt-live-1.1` (comm, 320 ms, 0.058, 81.7); (3) `gpt-realtime-2.1-uncached` (comm, 340 ms, 0.152, 76.0); (4) `SelfHost-vLLM-Omni-FP8` (comm, 234 ms, 0.006, 74.0); (5) `Cascaded-PSTN` (comm, 580 ms, 0.040, 78.0); (6) `Freeze-Omni-Local` (NC, 280 ms, 0.010, 68.0).
- **Scenario S2** (commercial, offline, RAM $\le 3.0\ \mathrm{GiB}$, chunk $\le 100\ \mathrm{ms}$; optimize RAM $\downarrow$, chunk $\downarrow$, quality $\uparrow$): (1) `Gemma-3n-E2B-LiteRT` (comm/off, 2.0 GiB, 49 ms, 82); (2) `Gemma-4-Edge-INT4` (comm/off, 2.6 GiB, 55 ms, 86); (3) `Sherpa-Parakeet+Kokoro82M` (comm/off, 0.9 GiB, 28 ms, 78); (4) `MiniCPM-o-4.5-Q4` (comm/off, 6.5 GiB, 85 ms, 89); (5) `Qwen2.5-Omni-3B-Mobile` (NC/off, 2.4 GiB, 60 ms, 80); (6) `Cloud-Gemini-Live` (comm/cloud, 0.1 GiB, 390 ms, 92).

<details><summary>Final Answer</summary>

- **S1**: Gate drops **`3`** (`gpt-realtime-2.1-uncached` over cost, `Cascaded-PSTN` over latency, `Freeze-Omni-Local` NC & under task); remaining 3 are mutually non-dominated: $\mathcal{P}^* = \{\text{gemini-live-1},\ \text{gpt-live-1.1},\ \text{SelfHost-vLLM-Omni-FP8}\}$.
- **S2**: Gate drops **`3`** (`MiniCPM-o-4.5-Q4` over `3.0 GiB`, `Qwen2.5-Omni-3B-Mobile` NC, `Cloud-Gemini-Live` non-offline & over latency); remaining 3 form an ascending ladder (`Sherpa 0.9G/78` → `Gemma-3n 2.0G/82` → `Gemma-4 2.6G/86`), all on $\mathcal{P}^*$.

</details>

<details><summary>Extended Exercises: Remaining 11 Audit, Selection, and Statistical Experiments (E15-03 to 05, 07 to 09, 11, 13 to 16)</summary>

<a id="e15-03"></a>

#### E15-03 `[Warm-up · Pencil & Paper]`: Code-Switched MER vs. Unsafe Whitespace WER & Raw CER

Compare a semantically identical Mandarin–English pair (*"we run a Python Transformer model today, great result"* differing only in `Python`/`python` casing and punctuation) under unsafe whitespace WER, raw CER, and standard MER. Next, hand-compute whitespace WER, pure CER, and MER for substituting `Whisper → WavLM` inside the 6-unit code-switched phrase *"please open the Whisper model"* (3 Han chars + `Whisper` + 2 Han chars).

<details><summary>Final Answer</summary>

Equivalent pair: whitespace WER `2/5 = 40.00%`, raw case/punctuation CER `3/33 = 9.09%`, standard MER `0/16 = 0.00%`. Single English word substitution: whitespace WER `1/3 = 33.33%`, pure CER `6/12 = 50.00%`, standard MER `1/6 = 16.67%`.

</details>

<a id="e15-04"></a>

#### E15-04 `[Core · Hand Calc + Lab]`: Multi-Speaker Meeting cpWER Minimum-Permutation Search

In a 3-speaker, 25-word meeting (`spk_A` 10 words, `spk_B` 10, `spk_C` 5), predictions place `spk_B` on `spk_0`, `spk_A` (with 1 error `faster → lower`) on `spk_1`, and `spk_C` on `spk_2`. Compare unpermuted WER against `cpWER` via Eq. `(15-5)`.

<details><summary>Final Answer</summary>

Unpermuted alignment yields **`72.00%`** (18/25); optimal permutation $\pi^*: (\mathrm{A}\to 1,\ \mathrm{B}\to 0,\ \mathrm{C}\to 2)$ gives $N_S=1, N_D=0, N_I=0$, recovering exact $\mathrm{cpWER} = 1/25 = \mathbf{4.00\%}$.

</details>

<a id="e15-05"></a>

#### E15-05 `[Zero-GPU Lab]`: Red Line 1 — Cross-Panel MOS Anchor Drift vs. Within-Panel Paired CMOS

Run `E15-05` (seed `2026`): 5 systems with true quality `[1.8, 2.5, 3.6, 4.3, 4.7]`, placing system #2 in weak panel `{0, 1, 2}` vs. strong panel `{2, 3, 4}` (30 raters each). Compare cross-panel absolute MOS drift vs. strong-panel paired CMOS (#4 minus #2).

<details><summary>Final Answer</summary>

System #2 scores **`3.818`** in the weak panel and **`2.989`** in the strong panel (**`+0.830`** phantom gap); within-panel paired CMOS yields mean **`+1.345`** with 95% CI half-width **`±0.091`**.

</details>

<a id="e15-07"></a>

#### E15-07 `[Zero-GPU Lab]`: Red Line 2B — DEAF Acoustic Blindspot & AudioJudge Position-Flip Bias

Run `E15-07` (seed `2026`, 200 pairs) under DEAF acoustic-text conflict (text weight `0.68`) and pairwise first-position bias (`0.42`). Measure acoustic loyalty, text hijacking, one-way first-choice rate/accuracy, swap flip rate, and consistent-subset accuracy.

<details><summary>Final Answer</summary>

DEAF acoustic loyalty is only **`16.0%`** (text hijacking **`84.0%`**); one-way first-choice rate is **`74.0%`** (raw accuracy **`71.0%`**), swap flip rate hits **`52.0%`**, and order-consistent accuracy climbs to **`100.0%`**.

</details>

<a id="e15-08"></a>

#### E15-08 `[Warm-up · Pencil & Paper]`: Repeated-Trial Reliability $\mathrm{pass}^k$ & Parameter-Filling Denominator Scope

Via Eq. `(15-8)`, compute $\mathrm{pass}^4$ for single-call rates `0.85`, `0.796`, and `0.38` plus $\mathrm{pass}^8$ for the second; given three task-family argument-filling scores `1.25%`, `0%`, `0.29%`, compute the macro mean and explain why single-tool selection `99.75%` cannot derive conditional accuracy.

<details><summary>Final Answer</summary>

$\mathrm{pass}^4$ equals **`52.20%`**, $0.796^4 =$ **`40.15%`** ($\mathrm{pass}^8 =$ **`16.12%`**), and **`2.09%`**; macro mean `0.5133%`; cross-family mean and single-tool selection have different denominators—conditional accuracy must be measured directly on the same tool-selected queries.

</details>

<a id="e15-09"></a>

#### E15-09 `[Warm-up · Pencil & Paper]`: Red Line 3 — Lookahead Causality & Hop-Normalized RTF Audit

*Cross-chapter spiral link: connects [Appendix A E21-08](ex21_appendix-symbols-math.md#e21-08).*

With hop $D_{\mathrm{hop}}=80\ \mathrm{ms}$, window $D_{\mathrm{win}}=320\ \mathrm{ms}$, single-stream time `65 ms`, lookahead $L_{\mathrm{la}}=2$ frames, and $T(C)=65(1+0.08(C-1))$, compute real $\mathrm{RTF}_{\mathrm{hop}}$, algorithmic latency, and fake $\mathrm{RTF}_{\mathrm{win}}$ at $C=1$ and $C=6$ via Eq. `(15-1)`, comparing with zero-lookahead 4.4 ms `T-Mimi`.

<details><summary>Final Answer</summary>

At $C=1$: $\mathrm{RTF}_{\mathrm{hop}} = \mathbf{0.8125}$, $L_{\mathrm{algo}} = \mathbf{240.0\ \mathrm{ms}}$ (non-causal). At $C=6$: $T(6)=91.0\ \mathrm{ms}$, real $\mathrm{RTF}_{\mathrm{hop}} = \mathbf{1.1375} > 1$ (backlogs), fake $\mathrm{RTF}_{\mathrm{win}} = \mathbf{0.2844}$ (4× under-reported). Strictly causal `T-Mimi` hits **`0.055`**.

</details>

<a id="e15-11"></a>

#### E15-11 `[Core · Hand Calc + Lab]`: License Policy Boundary Sweeps — Edge, Revenue Caps & Strict OSI

Audit four policy flips: (1) commercial offline edge `TEN-VAD` vs. `silero-vad`; (2) `LTX-2` (including 2026-08 `LTX-2.5`, same `<10M USD` consolidated revenue cap) at `3M USD` vs. `25M USD`; (3) strict OSI `Gemma 3n` vs. `Gemma 4`; (4) `livekit-turn-detector` back inside LiveKit Agents.

<details><summary>Final Answer</summary>

(1) Edge `TEN-VAD` **`BLOCK`**, `silero-vad` **`PASS`**; (2) `LTX-2` (and `LTX-2.5`) **`WARN`** at `3M USD`, flipping to **`BLOCK`** at `25M USD`; (3) strict OSI **`BLOCK`** on `Gemma 3n` (AUP), **`PASS`** on `Gemma 4` audio subset; (4) `livekit-turn-detector` relaxes to **`WARN`** inside LiveKit.

</details>

<a id="e15-13"></a>

#### E15-13 `[Core · Hand Calc + Lab]`: Hard-Constraint Pareto Selection — Commercial TTS (S3) & Private Meeting ASR (S4)

Apply Eq. `(15-10)` to distinguish gate eliminations, `pending` quarantines, dominated options, and Pareto frontier $\mathcal{P}^*$:

- **Scenario S3** (commercial, EN $\le 2.20\%$, ZH $\le 1.30\%$; optimize EN $\downarrow$, ZH $\downarrow$, TTFA $\downarrow$): (1) `Qwen3-TTS-12Hz-1.7B` (comm, 1.24%, 0.77%, 101 ms); (2) `CosyVoice-3-RL` (comm, 1.45%, 0.71%, 150 ms); (3) `48 kHz continuous flow-matching candidate` (`VoxCPM2-48kHz` in script; comm, 1.84%, 0.97%, 180 ms); (4) `F5-TTS-Emilia` (NC, 1.83%, 1.56%, 320 ms); (5) `Voxtral-4B-TTS` (NC, 1.60%, 1.10%, 140 ms); (6) `CosyVoice-2` (comm, 2.57%, 1.45%, 150 ms).
- **Scenario S4** (commercial, on-prem, 8-set WER $\le 7.50\%$; optimize WER $\downarrow$, RTFx $\uparrow$): (1) `Qwen3-ASR-1.7B+Pyannote-MIT` (comm/local, 8-set WER & RTFx pending); (2) `Canary-Qwen-2.5B+Pyannote-MIT` (comm/local, 5.63%, 418.28×); (3) `Parakeet-TDT-0.6B-v2+Pyannote-MIT` (comm/local, 6.05%, 3386.02×); (4) `Whisper-large-v3+Pyannote-MIT` (comm/local, 7.44%, 145.51×); (5) `Parakeet-v2+Sortformer-NC` (NC/local, 6.05%, 2800×); (6) `GPT-4o-Transcribe-Cloud` (comm/cloud, 5.80%, 500×).

<details><summary>Final Answer</summary>

- **S3**: Gate drops **`3`** (`F5-TTS-Emilia`, `Voxtral-4B-TTS`, `CosyVoice-2`); #3 is dominated in all 3 dimensions, leaving **`Qwen3-TTS-12Hz-1.7B` and `CosyVoice-3-RL`** on $\mathcal{P}^*$ (#3 enters only if 48 kHz is added as a 4th dimension).
- **S4**: Gate drops **`2`** (cloud & NC); `Qwen3-ASR` moves to `pending`; `Whisper-large-v3` is dominated, leaving **`Canary-Qwen-2.5B` (lowest WER `5.63%`) and `Parakeet-TDT-0.6B v2`**.

</details>

<a id="e15-14"></a>

#### E15-14 `[★ Advanced · Zero-GPU Lab]`: Bradley–Terry MLE & 200-Resample Bootstrap 95% CIs

Run `E15-14` (seed `2026`, 6 models, 600 matches, true $\boldsymbol{\beta}=[1.10, 0.42, 0.35, -0.15, -0.62, -1.10]$) via Eqs. `(15-11)`, `(15-12)`, and `(15-15)` to check Newton gradient infinity norm, Elo scores, 200-bootstrap 95% CI widths, and #1/#2 vs. #2/#3 separation.

<details><summary>Final Answer</summary>

Gradient infinity norm converges to zero (machine precision); Elos **`[1177.3, 1051.6, 1068.0, 980.9, 891.8, 830.4]`**; 95% CI widths `[91.0, 84.8, 84.8, 92.8, 88.9, 89.2]`. #1 vs. #2 (`109.3` gap) separate cleanly, whereas #2 vs. #3 (`16.4` gap) overlap—judge exact pair significance via the paired-difference 95% CI.

</details>

<a id="e15-15"></a>

#### E15-15 `[★ Advanced · Zero-GPU Lab]`: Proxy Calibration Curves & Near-Human Ceiling Rank Inversion

Run `E15-15` across 8 systems (simulated MOS `2.45–4.65`) and their Top-4 subset (`4.06–4.65`) to compare Spearman $\rho_S$, Kendall $\tau_a$, and UTMOS linear calibration RMSE for UTMOS vs. TTSDS2.

<details><summary>Final Answer</summary>

All 8 systems: UTMOS $\rho_S = \mathbf{0.7619}$ (RMSE `0.2324`), `TTSDS2` $\rho_S = \mathbf{0.9762}$. Top-4 zone: oversmoothed synthesis scores `4.38` above human `4.18`, inverting UTMOS to $\rho_S = \mathbf{-1.0}$ and $\tau_a = \mathbf{-1.0}$ (RMSE **`0.3051`**), while `TTSDS2` holds $\rho_S = \mathbf{+1.0}$.

</details>

<a id="e15-16"></a>

#### E15-16 `[★ Advanced · Hand Calc + Lab]`: Bias-Reduced $\mathrm{FAD}_\infty$ Extrapolation & Rank-Deficient PSD Clipping

In 12D Gaussians with reference $\mathcal{N}(\mathbf{0}, \mathbf{I}_{12})$ and generated distribution shifted by $\Delta\mu=0.5$, $\sigma_g=1.25$ on the first 4 dimensions, hand-compute true FAD via Eq. `(15-16)`–`(15-17)`, then run `E15-16` comparing $n=40$, $n=800$, $1/n$-extrapolated $\mathrm{FAD}_\infty$, and rank-deficient $n=8<12$.

<details><summary>Final Answer</summary>

Analytic truth $\mathrm{FAD}_{\mathrm{true}} = 4 \times (0.5^2 + (1-1.25)^2) = \mathbf{1.2500}$; naive $n=40$ inflates to **`3.9252`** (`+2.6752` bias), $n=800$ sits at `1.4647`; linear extrapolation ($R^2=\mathbf{0.9975}$) recovers $\mathrm{FAD}_\infty = \mathbf{1.3058}$ (`98%` error cut to **`0.0558`**); rank-deficient $n=8$ clips the tiny negative machine-precision eigenvalue cleanly to zero, yielding **`12.1162`**.

</details>

</details>

<a id="cap-15"></a>

#### CAP-15 `[System Design · Capstone]`: Anti-Contamination, Bias-Resistant & Four-Layer Licensed Audio Evaluation Platform

> **Back to Core Theory**: Review [Chapter 15 §15.2 Evaluation Red Lines](../chapters_en/15_evaluation-benchmarks-selection.md#sec-15-2) and [§15.5 Four-Layer License Auditing & Pareto Selection](../chapters_en/15_evaluation-benchmarks-selection.md#sec-15-5) before completing the architecture trade-offs and sizing budget.

**Engineering Scenario**: Architect an automated release-evaluation and model-selection gate for a commercial speech and omni organization shipping three product lines—**multilingual enterprise meeting ASR**, **commercial zero-shot dubbing TTS**, and a **real-time full-duplex support agent**. Your platform must form an auditable loop from dataset admission and hybrid human-plus-auto judging through four-layer license CI scanning to 3D Pareto selection.

**Required Deliverables**:
1. Design a dataset admission pipeline covering all five contamination checks, **speaker/device/site triple-isolation splits**, **within-class orthogonal deconfounding** $\mathbf{P}_\perp$, and a shared export-gain rule for audition groups.
2. Design the hybrid judging core: lock bilateral idempotent normalization (raw + normalized scores, code-switched MER, Paired Bootstrap), cross-model `SIM-o` paired with same-panel CMOS/MUSHRA, order-swapped AudioJudge, `fadtk` $\mathrm{FAD}_\infty$ extrapolation, and Bradley–Terry 95% CI sample-size gates.
3. Design a fail-closed four-layer license CI gate (code × weights × training-data lineage × hidden runtime dependencies & revenue caps) plus a two-stage "hard-constraint filter → 3D Perceptual × Semantic × Interactive Latency Pareto frontier" selector aligned with [HB-06 §1](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-1), [HB-06 §3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3), and [`ecosystem.html#tab-license`](../site_en/ecosystem.html#tab-license).

**Two Production Post-Mortems (Required)**:
- **Failure Drill A (High-Scoring Canary Fails Human Listening)**: A zero-shot TTS candidate tops internal auto-eval with `SIM-r = 0.86`, ranks #1 on `UTMOS = 4.38`, and beats the incumbent on naive FAD over 40 test clips—yet canary listeners complain of timbre distortion and flat robotic prosody. Diagnose the mathematical root cause behind all three broken proxies and redesign the gate.
- **Failure Drill B (`0.00%` Phantom Perfection & MIT License Veto)**: A banking voice assistant logs `WER = 0.00%` on internal ASR tests and ships an upstream TTS repo carrying a root MIT `LICENSE`, yet risk and legal teams jointly halt launch. Explain both the zero-error meaning reversal and how an MIT repo gets vetoed, then write concrete CI blocking rules.

<details>
<summary>100-Point Self-Grading Rubric & Key Checkpoints (Expand to Verify)</summary>

| Grading Dimension | Max Points | Full-Credit Standard (Deduct for Missing Quantitative Evidence) |
|---|---:|---|
| **1. Anti-Contamination, Triple-Isolation & Deconfounding** | `25` | Implements all five contamination checks (including text-only zero-audio ablation and frozen link snapshots); enforces disjoint speaker/device/site splits; writes within-class $\mathbf{P}_\perp$ and explains why global device-mean subtraction fails; mandates shared export gain per comparison group. |
| **2. Bias-Resistant Metrics & Statistical Power** | `25` | Locks bilateral idempotent normalization + raw/normalized dual scores + MER/cpWER/tcpWER + Paired Bootstrap; replaces cross-model `SIM-r` with `SIM-o`; retires solo UTMOS in the near-human zone for same-panel CMOS/MUSHRA + `TTSDS2`; enforces order-swapped judges, $1/n$ $\mathrm{FAD}_\infty$ with $R^2$, and the `~1,160`-vote floor per 20 Elo. |
| **3. Four-Layer License CI & 3D Pareto Selection** | `25` | Enforces fail-closed $R_{\mathrm{sys}} = \max_{m,l} r_{m,l}(\mathcal{P})$ vetoing missing evidence; distinguishes the three clean false-alarm cases (`Sortformer v2`, `pyannote/Pocket-TTS`, `Emilia-YODAS`); filters hard constraints (including hop-normalized $\mathrm{RTF}_{\mathrm{hop}}$) before computing the 3D non-dominated frontier with no linear weighting or guessed missing scores. |
| **4. Two Production Post-Mortems & CI Blocking Rules** | `25` | **Drill A**: Identifies `SIM-r`'s $+\beta_{\mathrm{col}}^2$ coloration bonus, near-human UTMOS oversmoothing inversion ($\rho_S = -1.0$), and $n=40$ naive FAD's `>200%` sampling-variance tax, proposing valid replacements; **Drill B**: Identifies punctuation stripping equating *"No, wire five hundred"* with *"No wire, five hundred"* (requiring raw punctuation + ITN gates plus bilateral matching) and L3 original `Emilia` NC / L4 hidden NC dependencies piercing the MIT shell. |

- **Self-assessment bands**: `90–100` ready to ship; `75–89` tighten statistical power floors or transitive L1–L4 dependency tracing; `< 75` review [Chapter 15 §15.2–§15.7](../chapters_en/15_evaluation-benchmarks-selection.md#sec-15-2) and run `omni_lab.py toy 14` to reproduce each evaluation trap.

</details>

---

> **If You Remember Only 3 Things & Next Chapter Navigation**
>
> 1. **Hold the Four Evaluation Red Lines & Eight-Element Protocol**: Never stitch absolute MOS across panels (use same-panel CMOS/MUSHRA with 95% CI); never treat UTMOS, `SIM-r`, or single-order LLM judges as ground truth; never substitute sliding-window width for hop-normalized `RTF_hop`; and never let bare WER hide quantized emotion or sibilant loss.
> 2. **Verify Metric Math Before Signing Off**: Lock bilateral idempotent normalization, code-switched MER, and Paired Bootstrap for ASR; report `cpWER/tcpWER` on meetings; use `SIM-o` across cloning models; and extrapolate $\mathrm{FAD}_\infty$ via $1/n$ regression to remove small-sample variance tax.
> 3. **Run Four-Layer Fail-Closed License Veto Before Pareto Selection**: Audit `L1 code × L2 weights × L3 data lineage × L4 hidden dependencies` for every component (block on unknown provenance), eliminate infeasible candidates on hard constraints, and select on the non-dominated 3D Pareto frontier rather than ad-hoc linear weights.
>
> **Next Chapter Navigation**: Passing accuracy and license gates still leaves one final release boundary—**voice deepfake fraud, speaker-biometric privacy violations, acoustic prompt injection, and regulatory watermarking compliance (`GB 45438-2025` and EU AI Act Art. 50)**. Proceed to **[Chapter 16: Audio Safety Jailbreaks, Partial Forgery Localization, Neural Watermarking & Privacy Governance](../chapters_en/16_safety-watermarking-privacy.md)** to close the last production moat.

---
