# Standalone Solutions · Chapter 29 · Speech Recognition, Chinese Dialects, Multi-Speaker, and Audiovisual Corpora with 9 Industrial Annotation Formats

🌐 [简体中文](../exercises/ex29_corpora-asr-dialects-speaker.md) ｜ **English**

> Standalone pure-solution workbook for [Chapter 29](../chapters_en/29_corpora-asr-dialects-speaker.md) (*Volume VII*), collecting all **10** exercises (`E29-01` through `E29-10`) and covering end-of-chapter checks `q-e29-01` through `q-e29-05`. Unified reproduction command: `python3 scripts/omni_lab.py run <cli_spec_id> --trace`.

| Exercise | CLI Spec | Type and Difficulty | Core Topic and Chapter Cross-Reference |
|---|---|---|---|
| [E29-01](#e29-01) | `E20-03` | `[T3 Lab]` | Device-confound orthogonal deconfounding and corpus licensing/leakage · [`q-e29-05`](../chapters_en/29_corpora-asr-dialects-speaker.md#q-e29-05) |
| [E29-02](#e29-02) | `E20-07` | `[T2 Derivation]` | SPARC (50 Hz) vs. Sylber 2.0 (4.5 Hz) bitrate ledger |
| [E29-03](#e29-03) | `V3-E29-03` | `[T2 Derivation]` | SPEC-01 Kaldi four-file streaming pipes and `LC_ALL=C` sorting |
| [E29-04](#e29-04) | `V3-E29-04` | `[T2 Derivation]` | SPEC-02 Lhotse relative offsets and MixedCut · [`q-e29-01`](../chapters_en/29_corpora-asr-dialects-speaker.md#q-e29-01) |
| [E29-05](#e29-05) | `V3-E29-05` | `[T2 Derivation]` | SPEC-03 Praat TextGrid contiguous tiers and ARPAbet stress · [`q-e29-02`](../chapters_en/29_corpora-asr-dialects-speaker.md#q-e29-02) |
| [E29-06](#e29-06) | `V3-E29-06` | `[T2 Derivation]` | SPEC-04 NIST 10-column RTTM sweep-line overlap · [`q-e29-02`](../chapters_en/29_corpora-asr-dialects-speaker.md#q-e29-02) |
| [E29-07](#e29-07) | `V3-E29-07` | `[T2 Derivation]` | SPEC-05 STM/CTM column semantics and SPEC-18 SOT turns · [`q-e29-02`](../chapters_en/29_corpora-asr-dialects-speaker.md#q-e29-02) / [`q-e29-04`](../chapters_en/29_corpora-asr-dialects-speaker.md#q-e29-04) |
| [E29-08](#e29-08) | `V3-E29-08` | `[T2 Derivation]` | SPEC-06 AVA-Speech four-class VAD and 20 ms frame hop · [`q-e29-04`](../chapters_en/29_corpora-asr-dialects-speaker.md#q-e29-04) |
| [E29-09](#e29-09) | `V3-E29-09` | `[T2 Derivation]` | SPEC-08 WebVTT decimal milliseconds and SPEC-09 duplex stop-speech |
| [E29-10](#e29-10) | `V3-E29-10` | `[T3 Lab]` | Five-stage yield waterfall, hotword B-WER, and regular-word U-WER · [`q-e29-01`](../chapters_en/29_corpora-asr-dialects-speaker.md#q-e29-01) / [`q-e29-03`](../chapters_en/29_corpora-asr-dialects-speaker.md#q-e29-03) |

<a id="e29-01"></a>

### E29-01: `[T3 Lab · Zero-GPU Simulation]` Clinical Recording-Device Confounding and Orthogonal Deconfounding

- **CLI**: `python3 scripts/omni_lab.py run E20-03 --trace`
- **Problem**: In a 400-train / 400-test acoustic simulation where recording device correlates `0.90` with the positive label (shift `3.2`), compare a naive ridge classifier against within-class orthogonal projection on random, balanced, and reversed hospital splits; then classify `q-e29-05` commercial compliance and `validated.tsv` leakage risk.

$$
\mathbf{u}_{\mathrm{dev}} = \frac{\boldsymbol{\mu}_{y,d=1} - \boldsymbol{\mu}_{y,d=0}}{\lVert \boldsymbol{\mu}_{y,d=1} - \boldsymbol{\mu}_{y,d=0} \rVert_2},
\qquad
\mathbf{x}_{\perp} = \bigl(\mathbf{I} - \mathbf{u}_{\mathrm{dev}}\mathbf{u}_{\mathrm{dev}}^{\top}\bigr)\mathbf{x}
\tag{S29-1}
$$

Here, $\boldsymbol{\mu}_{y,d}$ denotes the within-class mean for class $y$ on device $d$, $\mathbf{u}_{\mathrm{dev}}$ denotes the normalized within-class device axis, and $\mathbf{x}_\perp$ denotes the deconfounded feature vector.

<details><summary>Reference Solution and Numerical Verification</summary>

1. The naive ridge classifier hits an inflated `0.8646` AUC on a random split (`0.9850` device leakage) yet drops to `0.4786` on a balanced hospital split and collapses to `0.1067` on a reversed split. Within-class orthogonal projection cuts device leakage to `0.5763` and lifts balanced and reversed AUCs to `0.5879` and `0.5559`.
2. `q-e29-05`: `LibriHeavy` and `AISHELL-1` clear commercial intake directly; for `VoxPopuli`, strip CC BY-NC weights and retrain from CC0 raw audio only; physically isolate `WenetSpeech` plus its Wu and Chuan subsets under non-commercial terms. Because `Common Voice` `validated.tsv` mixes identical speakers across splits, use the official `train.tsv / dev.tsv / test.tsv` files instead.

</details>

- **Common Pitfall**: Subtracting a global cross-class mean erases the true class signal; always estimate the device axis within each class.

<a id="e29-02"></a>

### E29-02: `[T2 Derivation · Bitrate Ledger]` SPARC (50 Hz) vs. Sylber 2.0 (4.5 Hz) 60-Second Sequence Length and Information-Rate Ledger

- **CLI**: `python3 scripts/omni_lab.py run E20-07 --trace`
- **Problem**: Compare token count, compression ratio, and bitrate over `60 s` of speech across `50 Hz` HuBERT (`9 bits/frame`), `50 Hz` SPARC (`14ch` and `17ch` at `8 bits` each), `12.5 Hz` Mimi (`1.10 kbps`), and `4.5 Hz` Sylber 2.0 (`12 bits/unit`).

<details><summary>Reference Solution and Numerical Verification</summary>

1. Both `50 Hz` HuBERT and SPARC emit `3,000` steps at `450.0 bps` and `5,600.0 bps` (`6,800.0 bps` for `17ch`). `12.5 Hz` Mimi uses `750` steps (`4.00×`, `1,100.0 bps`), while `4.5 Hz` Sylber 2.0 needs only `270` syllabic units—an **`11.11×`** compression over `50 Hz` at **`54.0 bps`**.
2. Scaled to a 10-minute podcast, syllabic units take only `2,700` steps vs. `30,000` frame steps, sharply reducing quadratic attention cost.

</details>

- **Common Pitfall**: Distinguish 14-channel standard SPARC (`5,600 bps`) from 17-channel extended SPARC (`6,800 bps`).

<a id="e29-03"></a>

### E29-03: `[T2 Derivation · Specimen Check]` SPEC-01 Kaldi Four-File Streaming Pipes, `LC_ALL=C` Sorting, and Duration Closure

- **CLI**: `python3 scripts/omni_lab.py run V3-E29-03 --trace`
- **Problem**: Parse `SPEC-01` to count streaming pipe `|` entries in `wav.scp`, verify `LC_ALL=C` ordering and `spk_id` prefix alignment in `utt2spk`, and check maximum duration discrepancy and total duration between `segments` and `utt2dur`.

<details><summary>Reference Solution and Numerical Verification</summary>

1. `wav.scp` holds `4` recordings, `3` of which terminate with `|` for on-the-fly streaming resampling; all `6` segments satisfy `LC_ALL=C` ascending order and matching `spk_id` prefixes.
2. Maximum discrepancy between `segments` spans and `utt2dur` is **`0.0 s`**, with total segment duration **`24.01 s`**.

</details>

- **Common Pitfall**: Omitting `LC_ALL=C` when sorting under a UTF-8 locale causes Kaldi directory validation to fail immediately.

<a id="e29-04"></a>

### E29-04: `[T2 Derivation · Specimen Check]` SPEC-02 Lhotse `CutSet` Relative Offsets and `MixedCut` Zero-Disk-Bloat Check

- **CLI**: `python3 scripts/omni_lab.py run V3-E29-04 --trace`
- **Problem**: Parse `SPEC-02` to verify `MonoCut` and `MixedCut` counts, confirm relative offsets `supervisions[0].start == 0.0 s`, check extra disk bytes and mixing SNR of `MixedCut`, and explain the multi-SNR mixing benefit in `q-e29-01`.

<details><summary>Reference Solution and Numerical Verification</summary>

1. The manifest contains `4` cuts (`3` mono plus `1` mixed), every mono supervision starts at relative offset `0.0 s`, and `MixedCut` adds **`0` bytes** of disk bloat at **`12.0 dB`** mixing SNR.
2. `q-e29-01`: pre-materializing `3` `MUSAN` noise levels quadruples disk usage and freezes noise alignment, whereas `MixedCut` mixes lazily in memory with zero duplication and random epoch offsets.

</details>

- **Common Pitfall**: Copying an absolute recording start time into `supervisions[0].start` slices misaligned silent audio.

<a id="e29-05"></a>

### E29-05: `[T2 Derivation · Specimen Check]` SPEC-03 Praat `TextGrid` Seamless Tier Contiguity and ARPAbet Stress Audit

- **CLI**: `python3 scripts/omni_lab.py run V3-E29-05 --trace`
- **Problem**: Parse `SPEC-03` to count `words` and `phones` intervals, measure maximum boundary gap, tally ARPAbet stress markers, and fix the `xmax = 0.480` vs. `xmin = 0.485` defect in `q-e29-02` item 3.

<details><summary>Reference Solution and Numerical Verification</summary>

1. The two tiers contain `8` `words` intervals and `25` `phones` intervals, both with `0.0 s` maximum gap; stress counts show `5` primary-stress `1` phones and `4` unstressed `0` phones.
2. Item 3 of `q-e29-02` introduces a `5 ms` hole violating IntervalTier contiguity; align the shared boundary or insert an explicit empty-string `""` silence interval.

</details>

- **Common Pitfall**: IntervalTier boundaries must abut with zero gap; even a `5 ms` discontinuity breaks forced-alignment parsers.

<a id="e29-06"></a>

### E29-06: `[T2 Derivation · Specimen Check]` SPEC-04 NIST 10-Column `RTTM` Validation and Exact Sweep-Line Overlap Duration

- **CLI**: `python3 scripts/omni_lab.py run V3-E29-06 --trace`
- **Problem**: Validate 10-column `SPEAKER` rows in `SPEC-04` and use a sweep line to compute concurrent overlap duration across all 4 meetings; then contrast `sox trim 354.750 2.380` against `ffmpeg -to` column semantics in `q-e29-02` item 1.

$$
T_{\mathrm{ov}} = \sum_{k:\, c_k \ge 2} \bigl(\tau_{k+1} - \tau_k\bigr),
\qquad
\mathrm{DER} = \frac{T_{\mathrm{miss}} + T_{\mathrm{fa}} + T_{\mathrm{conf}}}{T_{\mathrm{ref}}}
\tag{S29-2}
$$

Here, $\tau_k$ denotes sorted event timestamps, $c_k$ denotes concurrent active speaker count over $[\tau_k, \tau_{k+1}]$, and $T_{\mathrm{miss}}, T_{\mathrm{fa}}, T_{\mathrm{conf}}, T_{\mathrm{ref}}$ denote missed speech, false alarm, speaker confusion, and total reference duration.

<details><summary>Reference Solution and Numerical Verification</summary>

1. All `30` lines pass 10-column validation across 4 meetings: `AMI_EN2002a = 6.48 s`, `AMI_ES2004a = 2.23 s`, `ALIMEETING_R8001_M8004 = 5.90 s`, and `DIHARD3_DH_DEV_0018 = 2.54 s`, totaling **`17.15 s`**.
2. `q-e29-02` item 1: RTTM column 5 (`2.380`) is duration rather than end timestamp; `sox trim` expects duration as its second argument so it works coincidentally, whereas `ffmpeg` requires `-t 2.380` or `-to 357.130`.

</details>

- **Common Pitfall**: Compute overlap duration with a sweep line over $c_k \ge 2$; summing pairwise overlaps double-counts three-speaker talk.

<a id="e29-07"></a>

### E29-07: `[T2 Derivation · Specimen Check]` SPEC-05 `STM/CTM` Column Semantics and SPEC-18 `SOT <sc>` Serialized Turn Comparison

- **CLI**: `python3 scripts/omni_lab.py run V3-E29-07 --trace`
- **Problem**: Verify `STM` (`begin, end`) vs. `CTM` (`begin, dur`) column semantics in `SPEC-05`, identify low-confidence overlap words (`< 0.50`), count serialized turns in `SPEC-18` `SOT <sc>`, and answer `q-e29-02` item 2 plus the `q-e29-04` re-attachment case.

<details><summary>Reference Solution and Numerical Verification</summary>

1. `SPEC-05` contains `3` `STM` segments (all `end > begin`) and `18` `CTM` words (all `dur < begin`), with `2` low-confidence overlap words (`['thousand', 'yeah']`, minimum `0.38`); `SOT <sc>` serializes `3` turns.
2. Feeding `CTM` column 4 as an end time into `MeetEval` inverts word spans and corrupts `tcpWER`; `SOT <sc>` preserves coherent turn text without word interleaving, yet word-level highlighting or speaker playback requires re-attaching `RTTM`.

</details>

- **Common Pitfall**: `STM` encodes `(begin, end)` whereas `CTM` and `RTTM` encode `(begin, duration)`; swapping them invalidates meeting evaluation.

<a id="e29-08"></a>

### E29-08: `[T2 Derivation · Specimen Check]` SPEC-06 `AVA-Speech` Four-Class VAD Duration Breakdown and 20 ms Frame-Hop Indexing

- **CLI**: `python3 scripts/omni_lab.py run V3-E29-08 --trace`
- **Problem**: Parse `SPEC-06` to tally all four VAD classes and total speech duration, find the `20 ms`-hop frame index of `5,670 ms`, and convert `q-e29-04` span `911.82–915.26 s` (relative to `900.00 s`) into integer start and end frames.

$$
f_{\mathrm{start}} = \left\lfloor \frac{t_{\mathrm{start,ms}}}{h_{\mathrm{ms}}} \right\rfloor,
\qquad
f_{\mathrm{end}} = \left\lfloor \frac{t_{\mathrm{end,ms}}}{h_{\mathrm{ms}}} \right\rfloor
\tag{S29-3}
$$

Here, $t_{\mathrm{start,ms}}$ and $t_{\mathrm{end,ms}}$ denote relative start and end times in milliseconds, $h_{\mathrm{ms}} = 20\ \mathrm{ms}$ denotes frame hop, and $f_{\mathrm{start}}, f_{\mathrm{end}}$ denote discrete frame indices.

<details><summary>Reference Solution and Numerical Verification</summary>

1. Across `7` segments covering `4` classes (`22.44 s` total), speech totals `15.89 s` (`SPEECH_WITH_MUSIC = 8.03 s`, `CLEAN_SPEECH = 4.42 s`, `SPEECH_WITH_NOISE = 3.44 s`), and `NO_SPEECH = 6.55 s`.
2. At `5,670 ms`, $\lfloor 5670 / 20 \rfloor = \mathbf{283}$; for `q-e29-04`, relative times `11,820–15,260 ms` map to start frame **`591`** and end frame **`763`**.

</details>

- **Common Pitfall**: Forgetting to subtract the `900.00 s` clip origin pushes every frame index far out of bounds.

<a id="e29-09"></a>

### E29-09: `[T2 Derivation · Specimen Check]` SPEC-08 Simultaneous-Translation `WebVTT` Decimal Milliseconds and SPEC-09 Four-State Duplex Stop-Speech Check

- **CLI**: `python3 scripts/omni_lab.py run V3-E29-09 --trace`
- **Problem**: Verify cue count, SRT-comma violation count, and simultaneous translation lag in `SPEC-08`, then verify how many of the 4 event types in `SPEC-09` trigger stop-speech and whether barge-in confirmation meets the `<= 160 ms` SLA.

<details><summary>Reference Solution and Numerical Verification</summary>

1. `SPEC-08` holds `7` valid decimal-millisecond cues with `0` SRT-comma violations, mean translation lag **`1,577.14 ms`**, and maximum lag `2,290 ms`.
2. Among the 4 event classes in `SPEC-09`, only `1` (`user_barge_in`) triggers stop-speech, while thinking pauses and `uh-huh` backchannels leave output intact; barge-in confirmation completes in **`140 ms <= 160 ms`**.

</details>

- **Common Pitfall**: WebVTT requires a period `.` before milliseconds; substituting an SRT comma `,` causes compliant players to drop cues silently.

<a id="e29-10"></a>

### E29-10: `[T3 Lab · Zero-GPU Audit]` Five-Stage Cleaning Yield Waterfall η_eff and Hotword B-WER vs. Regular-Word U-WER Trade-Off Audit

- **CLI**: `python3 scripts/omni_lab.py run V3-E29-10 --trace`
- **Problem**: (1) Compute $\eta_{\mathrm{eff}}$ and effective hours out of `100,000 h` for five retention stages `0.72 / 0.90 / 0.85 / 0.80 / 0.95`, and parse `SPEC-17` for pre- vs. post-biasing hotword `B-WER` and regular-word `U-WER`. (2) Solve `q-e29-01` (four-stage retention on `4,000 h`) and `q-e29-03` code-switching `MER` plus comma-driven reversal risk.

$$
\eta_{\mathrm{eff}} = \prod_{k=1}^{K}\eta_k,
\qquad
\mathrm{B\text{-}WER} = \frac{E_{\mathrm{hot}}}{N_{\mathrm{hot}}},
\qquad
\mathrm{U\text{-}WER} = \frac{E_{\mathrm{unbiased}}}{N_{\mathrm{unbiased}}}
\tag{S29-4}
$$

Here, $\eta_k$ denotes stage-$k$ retention yield, $E_{\mathrm{hot}}$ and $N_{\mathrm{hot}}$ denote biased hotword errors and total hotwords, and $E_{\mathrm{unbiased}}$ and $N_{\mathrm{unbiased}}$ denote unbiased regular-word errors and total regular words.

$$
\mathrm{MER} = \frac{N_S + N_D + N_I}{N_{\mathrm{ref,zh}} + N_{\mathrm{ref,en}}}
\tag{S29-5}
$$

Here, $N_S, N_D, N_I$ denote hybrid-token substitutions, deletions, and insertions, while $N_{\mathrm{ref,zh}}$ and $N_{\mathrm{ref,en}}$ denote reference Chinese character and English word counts.

<details><summary>Reference Solution and Numerical Verification</summary>

1. Multiplying all five stages yields $\eta_{\mathrm{eff}} = \mathbf{0.418608}$, leaving **`41,860.8 h`** from `100,000 h`. In `q-e29-01`, `0.75 × 0.60 × 0.40 × 0.50 = 0.0900`, shrinking `4,000 h` to **`360.0 h`**.
2. In `SPEC-17` (`boost = 4.5`), fixing all `3` target hotwords drops hotword **`B-WER`** from `1.00` to **`0.00`**, yet hijacking the regular phrase *zhang-zui* ("open-mouth") into hotword *Zhang Wei* (`1` over-trigger) raises regular-word **`U-WER`** from `0.000` to **`0.1667`** (`1/6`); enforce an explicit `FBR` cap to stop hijacking.
3. `q-e29-03`: on an 11-unit mixed reference (`9` Chinese characters plus `2` English words), transliterating `baseline` into 3 phonetic syllables (*bei-si-lai*) incurs 3 edits, yielding `MER = 3 / 11 = 27.27%` (or `3 / 10 = 30.00%` on the 10-unit prompt variant). Dropping one comma turns *"Bu yao, gei Zhang Wei zhuan"* ("No, transfer to Zhang Wei") into *"Bu yao gei Zhang Wei zhuan"* ("Do not transfer to Zhang Wei") while normalized WER hides it at `0.00%`; always co-report orthographic punctuation and ITN metrics.

</details>

- **Common Pitfall**: Never swap biased hotword error `B-WER` with unbiased regular-word error `U-WER`; production gates must constrain both jointly.
