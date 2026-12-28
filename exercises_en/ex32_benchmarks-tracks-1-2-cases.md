# Vol. 7 · Chapter 32 Standalone Solutions: Tracks 1–2 Benchmarks and 20 Diagnostic Cases

🌐 [简体中文](../exercises/ex32_benchmarks-tracks-1-2-cases.md) ｜ **English**

> This standalone workbook provides reference solutions for [Chapter 32](../chapters_en/32_benchmarks-tracks-1-2-cases.md), covering all **10** exercises (`E32-01`–`E32-10`). It inherits legacy `E15-08`–`E15-10`, adds seven Track 1–2 checks including joint hotword `B-WER` and unbiased `U-WER`, and aligns with chapter items `q-e32-01`–`q-e32-10`; the system-design capstone lives in [CAP-14](capstones.md#cap-14). Every exercise reproduces independently via `python3 scripts/omni_lab.py run <cli_spec_id> --trace`.

| ID | Tier | CLI Repro ID | Core Benchmark and Verification Target | Chapter Link / Lineage |
| :---: | :---: | :---: | :--- | :--- |
| [`E32-01`](#e32-01) | `T1 Warm-Up` | `E15-08` | Multi-trial reliability $\mathrm{Pass}^k$ and slot denominator | Legacy `E15-08` |
| [`E32-02`](#e32-02) | `T1 Warm-Up` | `E15-09` | Red Line 3: streaming lookahead and hop `RTF_hop` | Legacy `E15-09` |
| [`E32-03`](#e32-03) | `T4 System` | `E15-10` | Four-layer commercial license gate (8-stack audit) | [`q-e32-03`](../chapters_en/32_benchmarks-tracks-1-2-cases.md#q-e32-03) / `E15-10` |
| [`E32-04`](#e32-04) | `T2 Derivation` | `V3-E32-04` | Open ASR normalization and false `0%` punctuation flip | [`q-e32-01`](../chapters_en/32_benchmarks-tracks-1-2-cases.md#q-e32-01) |
| [`E32-05`](#e32-05) | `T2 Derivation` | `V3-E32-05` | Mandarin-English code-switch `MER` vs. whitespace WER | [`q-e32-07`](../chapters_en/32_benchmarks-tracks-1-2-cases.md#q-e32-07) |
| [`E32-06`](#e32-06) | `T2 Derivation` | `V3-E32-06` | Hotword `B-WER` vs. unbiased `U-WER` false biasing | [`q-e32-02`](../chapters_en/32_benchmarks-tracks-1-2-cases.md#q-e32-02) |
| [`E32-07`](#e32-07) | `T3 Experiment` | `V3-E32-07` | Full-permutation meeting `cpWER`, `collar`, and `DER` | [`q-e32-04`](../chapters_en/32_benchmarks-tracks-1-2-cases.md#q-e32-04) / [`q-e32-09`](../chapters_en/32_benchmarks-tracks-1-2-cases.md#q-e32-09) |
| [`E32-08`](#e32-08) | `T2 Derivation` | `V3-E32-08` | Streaming translation `AL` latency and SOV reordering | [`q-e32-08`](../chapters_en/32_benchmarks-tracks-1-2-cases.md#q-e32-08) |
| [`E32-09`](#e32-09) | `T2 Derivation` | `V3-E32-09` | Music JAMS `C->D` transposition and `3/4` anti-prior | [`q-e32-06`](../chapters_en/32_benchmarks-tracks-1-2-cases.md#q-e32-06) |
| [`E32-10`](#e32-10) | `T2 Derivation` | `V3-E32-10` | Tracks 1–2 SSOT closure, $G_{\mathrm{av}}$, and `dWER` | [`q-e32-05`](../chapters_en/32_benchmarks-tracks-1-2-cases.md#q-e32-05) / [`q-e32-10`](../chapters_en/32_benchmarks-tracks-1-2-cases.md#q-e32-10) |

---

<a id="e32-01"></a>

### E32-01 · Repeated-Task Reliability and Argument-Filling Denominator Scope

`[T1 Warm-Up · Hand Calculation]` | Legacy `E15-08` | Repro: `python3 scripts/omni_lab.py run E15-08 --trace`

**Prompt**: Compute $\mathrm{Pass}^4$ for `0.85`, `0.796` (plus its $\mathrm{Pass}^8$), and `0.38`. Compute the macro-average of three slot-filling accuracies (`1.25%`, `0%`, `0.29%`), and illustrate Jensen's inequality using `p = [1, 0]`.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Compound decay and macro-average**: $\mathrm{Pass}^4$ equals **`52.20%`**, **`40.15%`** (with $\mathrm{Pass}^8 = \mathbf{16.12\%}$), and **`2.09%`**. The three-task argument-filling macro-average is **`0.5133%`**.
2. **Denominator and counterexample**: Single-tool selection (`99.75%`) and cross-task slot filling use incompatible denominators and cannot be divided directly. For `p = [1, 0]`, exact $\mathrm{Pass}^4 = \mathbf{0.5000}$, while averaging first and raising to the fourth power gives only **`0.0625`**.

</details>

**One-Line Pitfall**: An `80%` single-trial success rate halves to `40%` over four consecutive steps, so production SLAs must budget compounded reliability.

---

<a id="e32-02"></a>

### E32-02 · Red Line 3: Streaming Lookahead Causality and Hop-Normalized `RTF` Audit

`[T1 Warm-Up · Hand + Latency Budget]` | Legacy `E15-09` | Repro: `python3 scripts/omni_lab.py run E15-09 --trace`

**Prompt**: With `80 ms` hop, `320 ms` window, `2` lookahead frames, and step time $T(C) = 65(1 + 0.08(C - 1))$, compute true $\mathrm{RTF}_{\mathrm{hop}}$, $L_{\mathrm{algo}}$, and misleading $\mathrm{RTF}_{\mathrm{win}}$ at $C = 1$ and $C = 6$, comparing against zero-lookahead `T-Mimi`.

$$
\mathrm{RTF}_{\mathrm{hop}}(C) = \frac{T(C)}{D_{\mathrm{hop}}}, \qquad
L_{\mathrm{algo}} = D_{\mathrm{hop}}\,(1 + L_{\mathrm{la}}) \tag{S32-1}
$$

Here, $T(C)$ denotes per-step compute time at $C$ concurrent streams, $D_{\mathrm{hop}}$ denotes incremental hop duration, $L_{\mathrm{la}}$ denotes lookahead frames, and $L_{\mathrm{algo}}$ denotes the algorithmic latency floor.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Single vs. 6 streams**: At $C = 1$, $\mathrm{RTF}_{\mathrm{hop}} = \mathbf{0.8125}$ and $L_{\mathrm{algo}} = \mathbf{240.0\ ms}$ (non-causal). At $C = 6$, $T(6) = 91\ \mathrm{ms}$, so true $\mathrm{RTF}_{\mathrm{hop}} = \mathbf{1.1375} > 1$ (guaranteed backlog), whereas dividing by the `320 ms` window yields a deceptive $\mathrm{RTF}_{\mathrm{win}} = \mathbf{0.2844}$ that understates load by `4×`.
2. **Causal baseline**: Zero-lookahead `T-Mimi` achieves **`0.0550`** with an algorithmic latency floor of **`80.0 ms`**.

</details>

**One-Line Pitfall**: Dividing step latency by the full overlapping window disguises a queue-overflowing model as four-times real-time; always normalize by the incremental hop.

---

<a id="e32-03"></a>

### E32-03 · Four-Layer Open-Source License Commercial Gate Audit

`[T4 System · Compliance Audit]` | Legacy `E15-10` | Linked to [`q-e32-03`](../chapters_en/32_benchmarks-tracks-1-2-cases.md#q-e32-03) | Repro: `python3 scripts/omni_lab.py run E15-10 --trace`

**Prompt**: Audit 8 open-source stacks under a "commercial + cloud Pipecat + `2M USD` annual revenue" policy, and classify the commercial boundaries of the 5 Chinese benchmarks in `q-e32-03`.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Eight-stack audit**: Result is **`5 BLOCK / 3 PASS`**. Blocked: `Qwen2.5-Omni-3B` (L2 NC), `F5-TTS` (L2+L3 original `Emilia` NC), `livekit-turn-detector` under Pipecat (LiveKit-only clause), `LivePortrait` (L4 InsightFace NC), and legacy `Sortformer v1` (L2 NC; clean upon upgrading to `v2`). Passed: `Qwen2.5-Omni-7B`, `Qwen3-TTS-12Hz + AudioSeal`, and `pipecat-smart-turn-v3 + silero-vad`.
2. **Chapter `q-e32-03` five benchmarks**: `WenetSpeech Eval` and `WSYue-Eval` carry non-commercial red restrictions barring proprietary commercial training. `AISHELL-4/5` use `CC BY-SA 4.0` with share-alike duties, whereas `WenetSpeech-Wu-Bench` carries green `Apache-2.0`.

</details>

**One-Line Pitfall**: A root-level `MIT` code badge never waives non-commercial weight inheritance or hidden dependency restrictions; any red flag across the four layers blocks release.

---

<a id="e32-04"></a>

### E32-04 · Open ASR Symmetric Normalization and False `0%` Punctuation-Reversal WER

`[T2 Derivation · Specimen Parse]` | Linked to [`q-e32-01`](../chapters_en/32_benchmarks-tracks-1-2-cases.md#q-e32-01) | Repro: `python3 scripts/omni_lab.py run V3-E32-04 --trace`

**Prompt**: Compare punctuation-stripped normalized CER against verbatim orthographic CER on the `SPEC-17` semantic-reversal pair, and dissect the Open ASR cross-version ranking error in `q-e32-01`.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **`SPEC-17` check**: Stripping punctuation reduces edit distance to **`0`**, fabricating a false **`0.0%`** normalized CER that hides semantic inversion. Verbatim orthographic scoring keeps edit distance **`1`**, exposing **`7.14%`** (`0.071429`) real error (`normalization_hides_reversal = True`).
2. **Chapter `q-e32-01` forensics**: On the same `Whisper-large-v3` anchor, classic 8-set and revised 9-set scores differ naturally by **`+0.80 pp`**. Subtracting Model A's `6.05%` (8-set) from Model B's `6.15%` (9-set) to claim a `0.10 pp` win mixes incompatible columns and omits significance testing; both models must be re-tested on the unified 9-set suite.

</details>

**One-Line Pitfall**: Punctuation-stripping normalization erases comma shifts that invert meaning (such as `"Do not, transfer 500"` vs. `"Do not transfer, 500"`), so finance and clinical ASR must also report orthographic error.

---

<a id="e32-05"></a>

### E32-05 · Mandarin-English Code-Switch `MER` Calculation and Transliteration Triage

`[T2 Derivation · Metric Audit]` | Linked to [`q-e32-07`](../chapters_en/32_benchmarks-tracks-1-2-cases.md#q-e32-07) | Repro: `python3 scripts/omni_lab.py run V3-E32-05 --trace`

**Prompt**: Compare standard `MER` against whitespace WER on the mixed Mandarin-English pair—reference *"wo3 gang1 gang1 kai1 shi3 record zhe4 duan4 benchmark ce4 shi4"* versus hypothesis *"wo3 gang1 gang1 kai1 shi3 recorded zhe4 duan4 benchmark ce4[homophone] shi4"*—and list the first fixes for `q-e32-07`.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Metric comparison**: Splitting Han text by character and English by word yields **`11`** mixed units with edit distance **`2`** (`record -> recorded` plus 1 Han homophone error), giving **`MER = 18.18%`** (`0.181818`). Naive whitespace splitting creates only **`5`** chunks and distorts the error rate to **`WER = 40.00%`**.
2. **Chapter `q-e32-07` fixes**: Fix `Q-01` insertion spikes with VAD silence gating and repetition penalties. Fix `Q-03` enhancement boosting `DNSMOS` while hurting `WER` via observation adding or joint fine-tuning. Fix `Q-06` phonetic Han transliteration of English words by balancing bilingual subword vocabularies and adding intra-sentential switch data.

</details>

**One-Line Pitfall**: Tokenizing mixed Mandarin-English speech on whitespace lets a single wrong character mark an entire contiguous Han clause incorrect.

---

<a id="e32-06"></a>

### E32-06 · Hotword `B-WER` vs. Unbiased `U-WER` Over-Triggering Audit

`[T2 Derivation · Specimen + Hand Check]` | Linked to [`q-e32-02`](../chapters_en/32_benchmarks-tracks-1-2-cases.md#q-e32-02) | Repro: `python3 scripts/omni_lab.py run V3-E32-06 --trace`

**Prompt**: Verify positive hotword confidence gains and normal-word hijacking drops in `SPEC-17`. Then hand-compute `B-WER`, `U-WER`, and `FBR` for `q-e32-02` (100 words: 20 hotwords with 2 errors, 80 regular words with 8 errors including 5 false-bias rewrites).

$$
\mathrm{B\text{-}WER} = \frac{E_{\mathrm{bias}}}{N_{\mathrm{bias}}}, \qquad
\mathrm{U\text{-}WER} = \frac{E_{\mathrm{unbias}}}{N_{\mathrm{unbias}}}, \qquad
\mathrm{FBR} = \frac{E_{\mathrm{false\text{-}bias}}}{N_{\mathrm{unbias}}} \tag{S32-2}
$$

Here, $E_{\mathrm{bias}}$ and $N_{\mathrm{bias}}$ denote hotword errors and totals, $E_{\mathrm{unbias}}$ and $N_{\mathrm{unbias}}$ denote regular-word errors and totals, and $E_{\mathrm{false\text{-}bias}}$ denotes regular words wrongly rewritten into hotwords.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **`SPEC-17` check**: Three target entities gain **`[+0.50, +0.54, +0.49]`** confidence (mean **`+0.51`**), yet a hijacked common word drops from **`0.92`** to **`0.79`** (`false_bias_detected = True`).
2. **Chapter `q-e32-02` hand check**: Hotword **`B-WER = 2 / 20 = 10.0%`**, regular **`U-WER = 8 / 80 = 10.0%`**, and false-bias rate **`FBR = 5 / 80 = 6.25%`**. Over 60% of regular-word errors stem from aggressive biasing, so block deployment, lower bias weight, and add an acoustic confidence gate.

</details>

**One-Line Pitfall**: Reporting `B-WER` gains while hiding `U-WER` and `FBR` rewards systems that hallucinate entity names over ordinary speech.

---

<a id="e32-07"></a>

### E32-07 · Full-Permutation Meeting `cpWER`, `collar` Sensitivity, and `DER`

`[T3 Experiment · Permutation + Tolerance]` | Linked to [`q-e32-04`](../chapters_en/32_benchmarks-tracks-1-2-cases.md#q-e32-04) / [`q-e32-09`](../chapters_en/32_benchmarks-tracks-1-2-cases.md#q-e32-09) | Repro: `python3 scripts/omni_lab.py run V3-E32-07 --trace`

**Prompt**: Compare unpaired WER, optimal `cpWER`, and a `0.35 s` shift under `collar = 0 s / 5 s` on the 2-speaker 4-word case. Hand-compute the `DER` floor in `q-e32-04` and assemble the unified `Q-13 / Q-14 / Q-15` `meeteval` checklist in `q-e32-09`.

$$
\mathrm{DER} = \frac{T_{\mathrm{MS}} + T_{\mathrm{FA}} + T_{\mathrm{SC}}}{T_{\mathrm{speech}}} \tag{S32-3}
$$

Here, $T_{\mathrm{MS}}$, $T_{\mathrm{FA}}$, and $T_{\mathrm{SC}}$ denote missed speech, false alarm, and speaker confusion durations, while $T_{\mathrm{speech}}$ denotes total active speaker time with overlaps counted per active speaker.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Experiment check**: Unpaired scoring yields **`100.0%`**, while optimal permutation **`[1, 0]`** yields **`cpWER = 25.0%`** (`1 / 4`). The `0.35 s` timing offset fails at `collar = 0 s` and passes at `5 s`.
2. **Chapter `q-e32-04` hand check**: Active speech totals $T_{\mathrm{speech}} = 50 + 30 + 2 \times 10 = \mathbf{100.0\ s}$. A single-label system misses Speaker B throughout the 10 s overlap ($T_{\mathrm{MS}} = 10\ \mathrm{s}$), imposing a minimum **`DER = 10.0%`** at `0.0 s` collar.
3. **Chapter `q-e32-09` meeting checklist**: (1) **`Q-13` (CHiME-8 DASR)**: far-field multi-mic arrays (single vs. multi-channel strictly split), primary `tcpWER (%)` alongside `cpWER / DER`, `5 s` collar, command `meeteval-wer tcpwer -r {DATA_DIR}/chime8_ref.stm -h {PRED_DIR}/chime8_hyp.stm --collar 5`. (2) **`Q-14` (AliMeeting & AISHELL-4)**: `8`-channel far-field circular array (single-mic vs. 8-mic beamforming split), primary `cpCER (%)` plus `Overlap Region CER` and `DER`, command `meeteval-wer cpwer -r {DATA_DIR}/alimeeting_ref.stm -h {PRED_DIR}/alimeeting_hyp.stm`. (3) **`Q-15` (DIHARD III `eval_full_0collar`)**: single-channel `11`-domain heavy-overlap audio, primary `DER (%)` with `JER` and `Miss/FA/Confusion`, locked `0.0 s` collar with overlaps scored, command `meeteval-der md_eval_22 -r {DATA_DIR}/dihard3_ref.rttm -h {PRED_DIR}/dihard3_hyp.rttm --collar 0.0`. Clean single-channel non-overlap scores hide far-field reverberation false alarms and `15–25 pp` overlap error spikes.

</details>

**One-Line Pitfall**: Loosening collars to `0.25 s` and dropping overlap regions lowers `DER` artificially by `10–15 pp`; lock `0.0 s` collar with overlaps and explicit channel counts.

---

<a id="e32-08"></a>

### E32-08 · Streaming Simultaneous Translation `AL` Latency and SOV Reordering Delay

`[T2 Derivation · Specimen Parse]` | Linked to [`q-e32-08`](../chapters_en/32_benchmarks-tracks-1-2-cases.md#q-e32-08) | Repro: `python3 scripts/omni_lab.py run V3-E32-08 --trace`

**Prompt**: Verify `lag_ms = emit_ms - start_ms` for every cue in `SPEC-08` WebVTT, compare mean streaming lag against offline subtitle length and SOV clause delay, and state the `RealSI` and `SAP` reporting rules.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **`SPEC-08` check**: All `7` subtitle cues close the lag identity cleanly (`True`). Mean streaming lag is **`1,577.14 ms`**, faster than the offline mean duration **`2,201.43 ms`**, while German/Japanese SOV clauses raise average lag to **`1,880.00 ms`**.
2. **Chapter `q-e32-08` boundaries**: `RealSI` must pair `BLEU/COMET` with `AL/LAAL` on a quality-latency curve. `SAP` dysarthric speech evaluation must bucket `Severity-Tier WER` and relax VAD silence thresholds.

</details>

**One-Line Pitfall**: Reporting simultaneous translation quality without an `AL/LAAL` latency axis lets offline wait-for-end-of-sentence models game the leaderboard.

---

<a id="e32-09"></a>

### E32-09 · Music JAMS `C->D` Transposition (`+2` Semitones) and `3/4` Anti-Prior Audit

`[T2 Derivation · Specimen Parse]` | Linked to [`q-e32-06`](../chapters_en/32_benchmarks-tracks-1-2-cases.md#q-e32-06) | Repro: `python3 scripts/omni_lab.py run V3-E32-09 --trace`

**Prompt**: Verify `SPEC-19` key modulation, MIDI semitone shift, and `3/4` meter. Then resolve the three Track 2 disambiguations and hand-compute $E_{\mathrm{ground}}$ in `q-e32-06`.

$$
S_{\mathrm{macro}} = \frac{1}{T}\sum_{t=1}^{T} S_t, \qquad
E_{\mathrm{ground}} = \frac{1}{T}\sum_{t=1}^{T} \max\!\bigl(0,\; S_t^{\mathrm{audio}} - S_t^{\mathrm{blind}}\bigr) \tag{S32-4}
$$

Here, $S_t^{\mathrm{audio}}$ and $S_t^{\mathrm{blind}}$ denote real-audio and blind accuracy on subtask $t$, while $E_{\mathrm{ground}}$ denotes mean positive acoustic grounding gain.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **`SPEC-19` check**: Key shifts `C:major -> D:major` (`8` chords, `120.0 BPM`) with MIDI triad transposition **`[+2, +2, +2]`** and **`3/4`** meter (`is_waltz_3_4_meter = True`).
2. **Chapter `q-e32-06` check**: Distinguish `B04 MMSU` from the `VoiceBench` subset, `B19 SD-Eval` test (`8.76 h`) from train (`1,052.72 h`), and `B66 MuChoMusic` tracks (`644`) from questions (`1,187`). With four subtasks at `70%` audio accuracy and `[25%, 25%, 65%, 75%]` blind accuracy, $S_{\mathrm{macro}} = \mathbf{70.0\%}$ yet $E_{\mathrm{ground}} = (45 + 45 + 5 + 0) / 4 = \mathbf{23.75\ pp}$, revealing text guessing on the last two tasks.

</details>

**One-Line Pitfall**: Because `4/4` time dominates pop music, test sets lacking `3/4` meters and key modulations let prior-guessing models look artificially strong.

---

<a id="e32-10"></a>

### E32-10 · Tracks 1–2 SSOT Closure, Audio-Visual Gain $G_{\mathrm{av}}$, and Codec `dWER`

`[T2 Derivation · SSOT + Hand Check]` | Linked to [`q-e32-05`](../chapters_en/32_benchmarks-tracks-1-2-cases.md#q-e32-05) / [`q-e32-10`](../chapters_en/32_benchmarks-tracks-1-2-cases.md#q-e32-10) | Repro: `python3 scripts/omni_lab.py run V3-E32-10 --trace`

**Prompt**: Audit Tracks 1–2 active benchmark counts and CLI recipes, explain `CN-Celeb.E` cross-genre EER inflation and `minDCF` in `q-e32-05` part 1, and hand-compute $G_{\mathrm{av}}$ (`q-e32-05` part 2) plus codec `dWER` (`q-e32-10`).

$$
G_{\mathrm{av}}(\mathrm{SNR}) = \frac{\mathrm{WER}_{\mathrm{ASR}} - \mathrm{WER}_{\mathrm{AVSR}}}{\mathrm{WER}_{\mathrm{ASR}}}, \qquad
\mathrm{dWER} = \mathrm{WER}(\hat{\mathbf{x}}_{\mathrm{codec}}) - \mathrm{WER}(\mathbf{x}_{\mathrm{orig}}) \tag{S32-5}
$$

Here, $\mathrm{WER}_{\mathrm{ASR}}$ and $\mathrm{WER}_{\mathrm{AVSR}}$ denote matched-SNR audio-only and audio-visual word error rates, while $\hat{\mathbf{x}}_{\mathrm{codec}}$ and $\mathbf{x}_{\mathrm{orig}}$ denote codec-reconstructed and original waveforms.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **SSOT closure**: Track 1 has **`26`** active benchmarks and Track 2 has **`13`**, totaling **`39`** items with **`20`** CLI recipes (`Q-01`–`Q-20`) and `no_hardcoded_scores = True`.
2. **Chapter `q-e32-05` part 1 (cross-genre voiceprint and `minDCF`)**: `VoxCeleb1-O` stays within same-genre celebrity interviews, whereas `CN-Celeb.E` enrolls calm interviews and tests across `11` genres (singing, gaming streams, talk shows, dubbing, vlogs) that pull $f_0$ and vocal-tract formants apart, raising EER by `3–5×`. Under Eq. `(32-4)` with low target prior (such as $P_{\mathrm{tar}} = 0.01$) and steep false-accept cost, `minDCF` encodes prior and asymmetric penalties explicitly, separating models with identical EER by over `2×` to match real financial risk.
3. **Hand checks (`q-e32-05` part 2 and `q-e32-10`)**: At `0 dB`, cutting error from `40.0%` ASR to `16.0%` AVSR gives $G_{\mathrm{av}} = \mathbf{60.0\%}$. Reference ASR rising from `2.4%` to `3.9%` gives $\mathrm{dWER} = \mathbf{+1.5\ pp}$, yet release still requires `SIM-o`, `TTSDS2` (whose `0.67` figure is mean correlation with human ratings), and `ICR` to catch tone flattening and sibilant loss.

</details>

**One-Line Pitfall**: Shipping an ultra-low-bitrate codec on `dWER <= 1.5 pp` alone overlooks speaker drift and muffled high frequencies.
