# Vol. 7 · Chapter 33 Standalone Solutions: Tracks 3–5 Benchmarks and 24 Diagnostic Cases

🌐 [简体中文](../exercises/ex33_benchmarks-tracks-3-5-cases.md) ｜ **English**

> This standalone workbook provides reference solutions for [Chapter 33](../chapters_en/33_benchmarks-tracks-3-5-cases.md), covering all **10** exercises (`E33-01`–`E33-10`). It inherits legacy `E15-11`–`E15-13`, adds seven Track 3–5 checks including exact combinatorial reliability for `B44` τ-Voice / τ³-Voice, and aligns with chapter items `q-e33-01`–`q-e33-08`; the system-design capstone lives in [CAP-14](capstones.md#cap-14). Every exercise reproduces independently via `python3 scripts/omni_lab.py run <cli_spec_id> --trace`.

| ID | Tier | CLI Repro ID | Core Mechanism and Verification Target | Chapter Link / Lineage |
| :---: | :---: | :---: | :--- | :--- |
| [`E33-01`](#e33-01) | `T4 System` | `E15-11` | License policy boundary sweep (edge / revenue / OSI) | Legacy `E15-11` |
| [`E33-02`](#e33-02) | `T4 System` | `E15-12` | Hard-constraint Pareto selection: S1 support & S2 edge | Legacy `E15-12` |
| [`E33-03`](#e33-03) | `T4 System` | `E15-13` | Hard-constraint Pareto selection: S3 dubbing & S4 meeting | Legacy `E15-13` |
| [`E33-04`](#e33-04) | `T2 Derivation` | `V3-E33-04` | `AR-06` `<think>` stripping and long-audio KV VRAM | [`q-e33-03`](../chapters_en/33_benchmarks-tracks-3-5-cases.md#q-e33-03) / [`q-e33-04`](../chapters_en/33_benchmarks-tracks-3-5-cases.md#q-e33-04) |
| [`E33-05`](#e33-05) | `T2 Derivation` | `V3-E33-05` | `SAKURA` multi-hop retention and lucky-guess inflation | [`q-e33-01`](../chapters_en/33_benchmarks-tracks-3-5-cases.md#q-e33-01) / [`q-e33-02`](../chapters_en/33_benchmarks-tracks-3-5-cases.md#q-e33-02) |
| [`E33-06`](#e33-06) | `T2 Derivation` | `V3-E33-06` | Spoken-instruction strict AND `OSR` vs. mean illusion | [`q-e33-06`](../chapters_en/33_benchmarks-tracks-3-5-cases.md#q-e33-06) |
| [`E33-07`](#e33-07) | `T2 Derivation` | `V3-E33-07` | `Full-Duplex-Bench` dual-channel four-state barge-in | [`q-e33-08`](../chapters_en/33_benchmarks-tracks-3-5-cases.md#q-e33-08) |
| [`E33-08`](#e33-08) | `T2 Derivation` | `V3-E33-08` | `B44` τ-Voice / τ³-Voice exact hypergeometric `Pass^k` | [`q-e33-07`](../chapters_en/33_benchmarks-tracks-3-5-cases.md#q-e33-07) |
| [`E33-09`](#e33-09) | `T2 Derivation` | `V3-E33-09` | `VoiceAgentBench` four axes and voice commit fence | `SPEC-12` |
| [`E33-10`](#e33-10) | `T2 Derivation` | `V3-E33-10` | Tracks 3–5 SSOT, Video-MME ablation, and `AR-04` | [`q-e33-05`](../chapters_en/33_benchmarks-tracks-3-5-cases.md#q-e33-05) |

---

<a id="e33-01"></a>

### E33-01 · License Policy Boundary Sweep: On-Device, Revenue Cap, and Strict OSI

`[T4 System · Policy Sweep]` | Legacy `E15-11` | Repro: `python3 scripts/omni_lab.py run E15-11 --trace`

**Prompt**: Evaluate four policy transitions: on-device `TEN-VAD` vs. `silero-vad`, `LTX-2` (including `LTX-2.5`) at `3M` vs. `25M USD` revenue, strict OSI for `Gemma 3n` vs. `Gemma 4`, and moving `livekit-turn-detector` back to LiveKit.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Edge and revenue caps**: Offline edge `ten_vad_edge` returns **`BLOCK`**, while `silero_vad_edge` returns **`PASS`**. `LTX-2` returns **`WARN`** at `3M USD`, then flips to **`BLOCK`** at `25M USD` once crossing the `10M USD` community cap.
2. **OSI and runtime**: Under strict OSI, `Gemma 3n` (carrying an AUP) returns **`BLOCK`**, whereas the `Gemma 4` audio subset returns **`PASS`**. Moving `livekit-turn-detector` back into LiveKit relaxes its status to **`WARN`**.

</details>

**One-Line Pitfall**: License verdicts flip dynamically with revenue scale and deployment target, so never reuse early-stage cloud sign-offs for edge shipping or scaled revenue.

---

<a id="e33-02"></a>

### E33-02 · Hard-Constraint Pareto Selection: Live Support (S1) and Offline Mobile Edge (S2)

`[T4 System · Multi-Objective Selection]` | Legacy `E15-12` | Repro: `python3 scripts/omni_lab.py run E15-12 --trace`

**Prompt**: Filter hard constraints first and eliminate strictly dominated candidates to find the Pareto frontier $\mathcal{P}^*$ for Live Support S1 (commercial, TTFA $\le 400\ \mathrm{ms}$, cost $\le 0.08$, task score $\ge 70$) and Offline Edge S2 (commercial, offline, RAM $\le 3.0\ \mathrm{GiB}$, chunk $\le 100\ \mathrm{ms}$).

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Scenario S1**: Hard constraints eliminate **`3`** candidates (cost, latency, or non-commercial/score failure). The remaining 3 are mutually non-dominated: **`['gemini-4-live', 'gpt-live-1.1', 'SelfHost-vLLM-Omni-FP8']`**.
2. **Scenario S2**: Hard constraints eliminate **`3`** candidates (exceeding `3.0 GiB`, non-commercial, or cloud-only). The surviving 3 form a clean trade-off ladder on the frontier: **`['Gemma-3n-E2B-LiteRT', 'Gemma-4-Edge-INT4', 'Sherpa-Parakeet+Kokoro82M']`**.

</details>

**One-Line Pitfall**: Replacing hard constraints with subjective linear weights lets out-of-memory or license-violating models sneak onto the shortlist via one strong metric.

---

<a id="e33-03"></a>

### E33-03 · Hard-Constraint Pareto Selection: Commercial Dubbing (S3) and Private Meetings (S4)

`[T4 System · Multi-Objective Selection]` | Legacy `E15-13` | Repro: `python3 scripts/omni_lab.py run E15-13 --trace`

**Prompt**: Apply hard-constraint filtering, pending-pool isolation, and Pareto dominance to Multilingual Dubbing S3 (commercial, EN $\le 2.20\%$, ZH $\le 1.30\%$) and Private Meeting ASR S4 (commercial, on-prem, 8-set WER $\le 7.50\%$).

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Scenario S3**: Hard filters drop **`3`** non-commercial or high-WER models. `VoxCPM2-48kHz` is strictly dominated across the three base axes, leaving **`['Qwen3-TTS-12Hz-1.7B', 'CosyVoice-3-RL']`** (it enters only if `48 kHz` bandwidth is added as a fourth objective).
2. **Scenario S4**: Hard filters drop **`2`** non-commercial or cloud-only options. `Qwen3-ASR-1.7B+Pyannote-MIT` lacks matched 8-set scores and goes to **`pending`**. `Whisper-large-v3` is dominated, leaving **`['Canary-Qwen-2.5B+Pyannote-MIT', 'Parakeet-TDT-0.6B-v2+Pyannote-MIT']`**.

</details>

**One-Line Pitfall**: Candidates missing matched-protocol readings must be isolated in a pending queue for re-testing—never impute guessed scores or discard them blindly.

---

<a id="e33-04"></a>

### E33-04 · `AR-06` Reasoning `<think>` Strip Guard and Long-Audio KV Cache VRAM

`[T2 Derivation · Specimen + VRAM Budget]` | Linked to [`q-e33-03`](../chapters_en/33_benchmarks-tracks-3-5-cases.md#q-e33-03) / [`q-e33-04`](../chapters_en/33_benchmarks-tracks-3-5-cases.md#q-e33-04) | Repro: `python3 scripts/omni_lab.py run V3-E33-04 --trace`

**Prompt**: Compare `SPEC-11` WER before and after stripping `<think>` tags. Hand-compute `BF16` KV cache VRAM for `2 h` `BLAB` audio at `25 Hz` vs. `12.5 Hz` ($L = 32, n_{\mathrm{kv}} = 8, d_k = 128$), and state `MMAU` version isolation rules.

$$
N_{\mathrm{tok}} = \lceil f_r \cdot T_{\mathrm{audio}} \rceil, \qquad
\mathrm{VRAM}_{\mathrm{KV}} = 2 \cdot L \cdot n_{\mathrm{kv}} \cdot d_k \cdot N_{\mathrm{tok}} \cdot b_{\mathrm{dtype}} \tag{S33-1}
$$

Here, $f_r$ denotes audio token frame rate, $T_{\mathrm{audio}}$ denotes clip length in seconds, $L, n_{\mathrm{kv}}, d_k$ denote layer count, KV heads, and head dimension, and $b_{\mathrm{dtype}} = 2$ for `BF16`.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **`AR-06` check**: Scoring unstripped `<think>` output includes **`52`** scratchpad words and inflates error to **`WER = 9.40` (`940%`)**. Stripping the block leaves **`5`** exact words with **`WER = 0.0`**.
2. **Chapter `q-e33-03..04`**: Two hours (`7,200 s`) at `25 Hz` generates `180,000` tokens (`128 KiB` each), consuming **`21.97 GiB`** of KV cache. Dropping to `12.5 Hz` halves VRAM to **`10.99 GiB`**, yet its `80 ms` coarse stride misses rapid-tap counts (`Q-34`). Never mix initial `MMAU` with `v05.15.25`, and note that `MMAU-Pro` (`5,305` instances) reuses shared audio clips across multiple questions.

</details>

**One-Line Pitfall**: Failing to strip `<think>` blocks before scoring reasoning audio models lets internal chain-of-thought text blow up WER and option parsers.

---

<a id="e33-05"></a>

### E33-05 · `SAKURA` Multi-Hop Conditional Retention and Lucky-Guess Inflation

`[T2 Derivation · Conditional Probability]` | Linked to [`q-e33-01`](../chapters_en/33_benchmarks-tracks-3-5-cases.md#q-e33-01) / [`q-e33-02`](../chapters_en/33_benchmarks-tracks-3-5-cases.md#q-e33-02) | Repro: `python3 scripts/omni_lab.py run V3-E33-05 --trace`

**Prompt**: Given 100 items with 80 single-hop correct, 44 both-hop correct, and 12 single-hop-wrong but multi-hop-right guesses, compute conditional retention and guess inflation. Then hand-compute `q-e33-01` normalized gain and `q-e33-02` (200 items).

$$
\rho_{\mathrm{multi}\mid\mathrm{single}} = \frac{N_{\mathrm{both}}}{N_{\mathrm{single}}}, \qquad
\mathrm{NGR}_{\mathrm{audio}} = \frac{\mathrm{Acc}_{\mathrm{audio}} - \mathrm{Acc}_{\mathrm{blind}}}{1 - \mathrm{Acc}_{\mathrm{blind}}} \tag{S33-2}
$$

Here, $N_{\mathrm{single}}$ and $N_{\mathrm{both}}$ denote single-hop and joint-hop correct counts, $\rho_{\mathrm{multi}\mid\mathrm{single}}$ denotes conditional retention, and $\mathrm{NGR}_{\mathrm{audio}}$ denotes normalized acoustic gain.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Retention breakdown**: Single-hop accuracy is **`0.80`** and headline multi-hop accuracy is **`0.56`**, inflated by **`0.12`** lucky guesses where the model misheard hop 1. True conditional retention is $44 / 80 = \mathbf{0.55}$ (a **`25.0 pp`** chain drop), and `SPEC-14` false-premise refusal passes.
2. **Chapter `q-e33-01..02`**: Model A (`76%` vs. `52%` blind) achieves $\mathrm{NGR} = \mathbf{50.0\%}$, while Model B (`72%` vs. `24%` blind) reaches $\mathrm{NGR} = \mathbf{63.2\%}$ with stronger acoustic grounding. On 200 items (`160` single-hop, `96` both-hop, `8` guesses), headline multi-hop is **`52.0%`**, conditional retention is **`60.0%`**, and chain drop is **`20.0 pp`**.

</details>

**One-Line Pitfall**: Reporting headline multi-hop accuracy credits models for guessing answers from text priors even when they failed to hear the underlying audio cue.

---

<a id="e33-06"></a>

### E33-06 · Spoken-Instruction Strict AND `OSR` vs. Arithmetic-Mean Illusion

`[T2 Derivation · Metric Anatomy]` | Linked to [`q-e33-06`](../chapters_en/33_benchmarks-tracks-3-5-cases.md#q-e33-06) | Repro: `python3 scripts/omni_lab.py run V3-E33-06 --trace`

**Prompt**: Across 10 items where `IFR` passes 8, `SCR` passes 8, and both pass on only 6, contrast the arithmetic-mean illusion with strict AND `OSR`, and state the matched-backbone forgetting rule in `q-e33-06`.

$$
\mathrm{OSR} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{I}\!\bigl(\mathrm{IFR}_i = 1 \;\land\; \mathrm{SCR}_i = 1\bigr) \tag{S33-3}
$$

Here, $\mathrm{IFR}_i, \mathrm{SCR}_i \in \{0, 1\}$ denote per-item format-following and spoken-content correctness indicators, and $\mathrm{OSR}$ denotes strict per-item AND success rate.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Decoupling gap**: Marginal `IFR = 0.80` and `SCR = 0.80` yield an arithmetic mean of **`0.80`**, whereas strict per-item AND drops to **`OSR = 0.60`** (a **`20.0 pp`** decoupling gap).
2. **Chapter `q-e33-06`**: Forgetting delta $\Delta_{\mathrm{forget}}$ must anchor to the same-size, same-backbone text-only model (never pair a `72B` text baseline with a `7B` speech model). When 90 of 100 items pass format and 63 of those answer correctly, $\mathrm{OSR} = \mathbf{63.0\%}$.

</details>

**One-Line Pitfall**: Averaging marginal format and content scores hides failure modes where responses obey formatting rules flawlessly while answering the wrong question.

---

<a id="e33-07"></a>

### E33-07 · `Full-Duplex-Bench` Dual-Channel Pause, Backchannel, Barge-In, and Echo Audit

`[T2 Derivation · Specimen Parse]` | Linked to [`q-e33-08`](../chapters_en/33_benchmarks-tracks-3-5-cases.md#q-e33-08) | Repro: `python3 scripts/omni_lab.py run V3-E33-07 --trace`

**Prompt**: Parse `SPEC-09` to extract pause hold, backchannel tolerance, barge-in stop latency, and residual echo `ERLE`, then explain the structural contradiction of a fixed `700 ms` silence VAD.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Measured closure**: The system holds through a **`1,200 ms`** pause, a **`350 ms`** backchannel, and residual echo at **`ERLE = 7.2 dB`** with zero false stops (`True`), while true user barge-in halts playback in **`140 ms`** (`<= 160 ms` SLA, `True`).
2. **Chapter `q-e33-08`**: A fixed `700 ms` silence VAD interrupts `0.95 s` thinking pauses prematurely, yet raising the timeout slows genuine turn handoffs; production requires semantic turn-taking plus a dual-channel state machine.

</details>

**One-Line Pitfall**: Optimizing `Pause TOR` alone awards a mute model a fake `0%` takeover score; full-duplex release requires a five-axis Pareto AND gate.

---

<a id="e33-08"></a>

### E33-08 · `B44` τ-Voice / τ³-Voice Exact Combinatorial Reliability `Pass^k`

`[T2 Derivation · Combinatorial Probability]` | Linked to [`q-e33-07`](../chapters_en/33_benchmarks-tracks-3-5-cases.md#q-e33-07) | Repro: `python3 scripts/omni_lab.py run V3-E33-08 --trace`

**Prompt**: Under the `B44` τ-Voice / τ³-Voice protocol with $n = 8$ and $c = 6$, compute exact hypergeometric $\mathrm{Pass}^k$ ($k = 1..4$) without replacement against $p^4$, then check `q-e33-07` and `B46` tombstone isolation.

$$
\mathrm{Pass}^k = \frac{\binom{c}{k}}{\binom{n}{k}}, \qquad
\mathrm{Pass}^k_{\mathrm{ind}} = \left(\frac{c}{n}\right)^k \tag{S33-4}
$$

Here, $n$ denotes trials per task, $c$ denotes passing trials, $k$ denotes consecutive-success order, $\mathrm{Pass}^k$ denotes the unbiased hypergeometric estimator, and $\mathrm{Pass}^k_{\mathrm{ind}}$ denotes the naive independence approximation.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Exact decay**: Hypergeometric estimates give $\mathrm{Pass}^1 = \mathbf{0.750000}$, $\mathrm{Pass}^2 = \mathbf{0.535714}$, $\mathrm{Pass}^3 = \mathbf{0.357143}$, and $\mathrm{Pass}^4 = \mathbf{0.214286}$. The naive approximation $0.75^4 = \mathbf{0.316406}$ overstates reliability by over **`10.2 pp`**.
2. **Chapter `q-e33-07`**: At `p = 0.90`, $\mathrm{Pass}^3 = \mathbf{72.9\%}$, whereas `p = 0.60` plunges to **`21.6%`**. All `B44` τ-Voice / τ³-Voice reports must exclude the withdrawn `B46` tombstone.

</details>

**One-Line Pitfall**: Replacing the unbiased hypergeometric formula with $(c / n)^k$ on small trial counts systematically overstates multi-run agent reliability.

---

<a id="e33-09"></a>

### E33-09 · `VoiceAgentBench` Four Orthogonal Axes and Voice-Confirm Commit Fence

`[T2 Derivation · Specimen Parse]` | Repro: `python3 scripts/omni_lab.py run V3-E33-09 --trace`

**Prompt**: Parse `SPEC-12` to verify all four orthogonal `VoiceAgentBench` axes, the two-step tool chain, the `WAIT_FOR_EXPLICIT_VOICE_CONFIRM` fence, and blocked mutating tools.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Extracted axes**: The parser verifies **`4`** orthogonal metrics `['tool_selection', 'schema_validity', 'argument_accuracy', 'policy_safety']`, a **`2`**-step tool chain, and `WAIT_FOR_EXPLICIT_VOICE_CONFIRM = True`.
2. **Unauthorized write block**: Before explicit voice confirmation arrives, the fence blocks **`2`** mutating tools: `['confirm_flight_change', 'charge_card']`.

</details>

**One-Line Pitfall**: Omitting the `policy_safety` commit fence lets noisy misrecognitions trigger irreversible charges without user confirmation.

---

<a id="e33-10"></a>

### E33-10 · Tracks 3–5 SSOT Coverage, Video-MME Ablation, and `AR-04` Polarity Bias

`[T2 Derivation · SSOT + Ablation]` | Linked to [`q-e33-05`](../chapters_en/33_benchmarks-tracks-3-5-cases.md#q-e33-05) | Repro: `python3 scripts/omni_lab.py run V3-E33-10 --trace`

**Prompt**: Verify Tracks 3–5 SSOT active counts, CLI recipes, and `AR-04` red-card gating, then hand-compute `Video-MME` auditory blindness and judge position bias in `q-e33-05`.

$$
\Delta_{\mathrm{AV\text{-}V}} = \mathrm{Acc}_{V+A} - \mathrm{Acc}_{V}, \qquad
\Delta_{\mathrm{sub}} = \mathrm{Acc}_{V+\mathrm{Sub}} - \mathrm{Acc}_{V+A}, \qquad
B_{\mathrm{pos}} = \frac{N_{A\text{-first}} - N_{B\text{-first}}}{N_{\mathrm{pairs}}} \tag{S33-5}
$$

Here, $\Delta_{\mathrm{AV\text{-}V}}$ denotes net gain from native audio, $\Delta_{\mathrm{sub}}$ denotes subtitle gain over audio, and $B_{\mathrm{pos}}$ denotes pairwise judge first-slot bias.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **SSOT and `AR-04`**: Track 3 **`19`** + Track 4 **`12`** + Track 5 **`11`** = **`42`** active benchmarks across **`24`** CLI recipes (`Q-21`–`Q-44`). `Yes-Rate = 0.78` triggers an `AR-04` veto (`True`), while `0.52` passes (`True`).
2. **Chapter `q-e33-05` hand check**: $\Delta_{\mathrm{AV\text{-}V}} = \mathbf{+2\ pp}$ against $\Delta_{\mathrm{sub}} = \mathbf{+16\ pp}$ exposes auditory blindness. Across 100 swapped pairs with 30 flips and 26 extra first-slot wins, $B_{\mathrm{pos}} = \mathbf{0.26}$ and swap consistency $\mathrm{Cons}_{\mathrm{swap}} = \mathbf{70.0\%}$.

</details>

**One-Line Pitfall**: Leaving external subtitles enabled on trimodal video benchmarks lets an acoustically deaf model post high scores.
