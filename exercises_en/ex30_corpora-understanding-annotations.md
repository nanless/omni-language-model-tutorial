# Vol. 7 · Chapter 30 Standalone Solutions: Soundscapes, Music, Full-Duplex, and 12 Industrial Annotation Formats

🌐 [简体中文](../exercises/ex30_corpora-understanding-annotations.md) ｜ **English**

> This standalone workbook provides reference solutions for [Chapter 30](../chapters_en/30_corpora-understanding-annotations.md), covering all **10** exercises (`E30-01`–`E30-10`) alongside the hand-check items `q-e30-01`–`q-e30-05` at the end of the chapter. The volume's system-design capstone lives in [CAP-14](capstones.md#cap-14). Every exercise reproduces independently via `python3 scripts/omni_lab.py run <cli_spec_id> --trace`.

| ID | Tier | CLI Repro ID | Core Specimen or Contract | Chapter Link / Lineage |
| :---: | :---: | :---: | :--- | :--- |
| [`E30-01`](#e30-01) | `T1 Warm-Up` | `E21-09` | `MiB/GiB` vs. `MB/GB` and bitrate conversion | Legacy `E21-09` |
| [`E30-02`](#e30-02) | `T2 Derivation` | `V3-E30-02` | `SPEC-07` AudioSet Strong polyphonic concurrency | `SPEC-07` |
| [`E30-03`](#e30-03) | `T2 Derivation` | `V3-E30-03` | `SPEC-10` `12.5 Hz` slots and Megatron packing | [`q-e30-01`](../chapters_en/30_corpora-understanding-annotations.md#q-e30-01) |
| [`E30-04`](#e30-04) | `T2 Derivation` | `V3-E30-04` | `SPEC-11` Thinker `-100` masking and EOS | [`q-e30-01`](../chapters_en/30_corpora-understanding-annotations.md#q-e30-01) |
| [`E30-05`](#e30-05) | `T2 Derivation` | `V3-E30-05` | `SPEC-12` MCP masking, `played_ms`, and SAGA | [`q-e30-03`](../chapters_en/30_corpora-understanding-annotations.md#q-e30-03) |
| [`E30-06`](#e30-06) | `T2 Derivation` | `V3-E30-06` | `SPEC-13` counterfactual DPO and `SPEC-14` `tIoU` | [`q-e30-02`](../chapters_en/30_corpora-understanding-annotations.md#q-e30-02) |
| [`E30-07`](#e30-07) | `T2 Derivation` | `V3-E30-07` | `SPEC-15` PartialSpoof and `SPEC-16` RTC guard | [`q-e30-03`](../chapters_en/30_corpora-understanding-annotations.md#q-e30-03) |
| [`E30-08`](#e30-08) | `T2 Derivation` | `V3-E30-08` | `SPEC-19` JAMS music and `SPEC-20` lip-sync | `SPEC-19..20` |
| [`E30-09`](#e30-09) | `T2 Derivation` | `V3-E30-09` | `SPEC-21` W3C SSML 1.1 and 21-specimen closure | [`q-e30-05`](../chapters_en/30_corpora-understanding-annotations.md#q-e30-05) |
| [`E30-10`](#e30-10) | `T2 Derivation` | `V3-E30-10` | `144` corpora + `125` benchmarks + `B46` closure | [`q-e30-04..05`](../chapters_en/30_corpora-understanding-annotations.md#q-e30-04) |

---

<a id="e30-01"></a>

### E30-01 · Binary `MiB/GiB` vs. Decimal `MB/GB` Memory and Bitrate Misbudgeting

`[T1 Warm-Up · Hand + Verify]` | Legacy `E21-09` | Repro: `python3 scripts/omni_lab.py run E21-09 --trace`

**Prompt**: Compute the percentage gap between `GiB/GB` and `MiB/MB`. Convert `24.5 GB` to `GiB`, compute the overflow deficit in `MiB` when placing `23.0 GiB` of VRAM into a decimal `24 GB` pool, and find the true byte rate of `1.1 kbps` plus the inflation factor if mistaken for `1.1 KiB/s`.

$$
1\ \mathrm{GiB} = 1024^3\ \mathrm{B}, \qquad R_{\mathrm{B/s}} = \frac{R_{\mathrm{kbps}} \times 1000}{8} \tag{S30-1}
$$

Here, $\mathrm{GiB}$ denotes binary gibibytes compared against decimal $1\ \mathrm{GB} = 10^9\ \mathrm{B}$, $R_{\mathrm{kbps}}$ denotes bitrate in kilobits per second, and $R_{\mathrm{B/s}}$ denotes the corresponding byte rate.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Ratio gap and VRAM overflow**: One `GiB` exceeds one `GB` by **`7.3742%`**, and one `MiB` exceeds one `MB` by **`4.8576%`**. Decimal `24.5 GB` equals **`22.8174 GiB`**. Allocating `23.0 GiB` requires **`24.6961 GB`**, triggering a **`-663.82 MiB`** deficit inside a decimal `24 GB` pool.
2. **Bitrate budget**: A stream at `1.1 kbps` consumes $1100 / 8 = \mathbf{137.50\ B/s}$. Treating it as `1.1 KiB/s` (`1,126.4 B/s`) inflates the bandwidth budget by **`8.192×`**.

</details>

**One-Line Pitfall**: GPU memory is always allocated in binary `GiB` and lowercase `b` denotes bits, so confusing `GB` or `kbps` with `KiB/s` hides a `7.37%` memory deficit and an `8.192×` bandwidth error.

---

<a id="e30-02"></a>

### E30-02 · `SPEC-07` AudioSet Strong Polyphonic Event Concurrency Audit

`[T2 Derivation · Specimen Parse]` | Repro: `python3 scripts/omni_lab.py run V3-E30-02 --trace`

**Prompt**: Parse `07_audioset_strong.tsv` to count event rows, audio clips, and unique class MIDs, then run a sweep-line algorithm to compute peak concurrent polyphony.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Sweep-line concurrency**: Split each event interval $[s_i, e_i]$ into a `+1` start event and a `-1` end event, sort by timestamp, and track the running maximum of active sources as peak polyphony.
2. **Measured result**: The specimen contains **`45`** event rows, **`9`** audio clips, and **`29`** unique class MIDs, with **`peak_polyphony = 4`** (`is_polyphonic = True`).

</details>

**One-Line Pitfall**: Training strongly labeled polyphonic soundscapes with single-label `CrossEntropy` suppresses concurrent events; always use per-class `BCEWithLogitsLoss`.

---

<a id="e30-03"></a>

### E30-03 · `SPEC-10` `12.5 Hz` Slot Identity and Megatron Variable-Length Packing Audit

`[T2 Derivation · Specimen + Compute Budget]` | Linked to [`q-e30-01`](../chapters_en/30_corpora-understanding-annotations.md#q-e30-01) | Repro: `python3 scripts/omni_lab.py run V3-E30-03 --trace`

**Prompt**: Verify the audio slot count for `SPEC-10` sample 0 (`4.8 s, 12.5 Hz`) and its `cu_seqlens` padding savings. Then hand-compute the audio slots and $\rho_{\mathrm{waste}}$ for chapter item `q-e30-01` (`6.4 s, 12.5 Hz`, batch lengths `[120, 320, 160, 200]`).

$$
N_{\mathrm{aud}} = \left\lfloor d_{\mathrm{sec}} \cdot f_r \right\rfloor, \qquad
\rho_{\mathrm{waste}} = 1 - \frac{\sum_{i=1}^{M} L_i}{M \cdot \max_{1 \le i \le M} L_i} \tag{S30-2}
$$

Here, $d_{\mathrm{sec}}$ denotes clip duration in seconds, $f_r$ denotes encoder frame rate in `Hz`, $M$ denotes batch size, $L_i$ denotes sample length, and $\rho_{\mathrm{waste}}$ denotes static zero-padding waste.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **`SPEC-10` check**: Sample 0 occupies $\lfloor 4.8 \times 12.5 \rfloor = \mathbf{60}$ exact audio slots. Packed `cu_seqlens = [0, 104, 352, 544, 760]` spans `760` total tokens (`utilization_ratio = 1.0`), saves **`23.39%`** over static padding, and enables both `reset_attention_mask` and `reset_position_ids`.
2. **Chapter `q-e30-01` hand check**: A `6.4 s` clip produces $\lfloor 6.4 \times 12.5 \rfloor = \mathbf{80}$ audio tokens. Total active length is `800` against `4 × 320 = 1,280` padded tokens, giving $\rho_{\mathrm{waste}} = 1 - 800 / 1280 = \mathbf{37.50\%}$.

</details>

**One-Line Pitfall**: Variable-length packing without both `reset_attention_mask` and `reset_position_ids` leaks prior-clip audio into later samples via causal attention and continuous RoPE.

---

<a id="e30-04"></a>

### E30-04 · `SPEC-11` Thinker Audio-CoT `labels=-100` Masking and Terminal EOS Supervision

`[T2 Derivation · Specimen Parse]` | Linked to [`q-e30-01`](../chapters_en/30_corpora-understanding-annotations.md#q-e30-01) | Repro: `python3 scripts/omni_lab.py run V3-E30-04 --trace`

**Prompt**: Audit `SPEC-11` span contiguity, supervised versus ignored token counts, audio-placeholder masking, and terminal EOS supervision. Explain the failure modes caused by misconfiguring either mask.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Measured result**: All **`7`** spans align without gaps (`spans_contiguous = True`) across **`242`** total tokens, comprising **`80`** supervised tokens and **`162`** ignored tokens. All **`95`** `user_audio_tokens` are masked (`audio_masked = True`), and the final stop token stays supervised (`eos_supervised = True`).
2. **Two failure modes**: Leaving audio placeholders unmasked forces the language head to predict dummy placeholder IDs and destabilizes gradients. Masking the terminal `<|im_end|>` token with `-100` destroys stop probability, causing endless repetition until `max_new_tokens`.

</details>

**One-Line Pitfall**: Every SFT data unit test must assert both full `-100` masking on user audio slots and active supervision on the assistant's terminal EOS token.

---

<a id="e30-05"></a>

### E30-05 · `SPEC-12` Voice MCP Tool Masking, `played_ms` Truncation, and SAGA Compensation

`[T2 Derivation · Specimen Parse]` | Linked to [`q-e30-03`](../chapters_en/30_corpora-understanding-annotations.md#q-e30-03) | Repro: `python3 scripts/omni_lab.py run V3-E30-05 --trace`

**Prompt**: Parse `SPEC-12` to verify `role=tool` masking, spoken self-correction of the booking PNR, `played_ms` barge-in truncation ratio, and SAGA epoch-advancing compensation.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Masking and self-correction**: Setting `label_mask = -100` on `tool_response` prevents the model from memorizing API payloads. The model discards the slip of the tongue and extracts **`PNR = K7N42P`** (`self_correction_resolved = True`).
2. **Truncation and SAGA**: Barge-in occurs at **`played_ms = 2840 ms`** out of `6420 ms` (played fraction **`0.4424`**), so dialogue history must truncate to spoken text only. SAGA advances `epoch` from **`4`** to **`5`** with an `idempotency_key` to roll back writes, and trace 4 validates all **`4`** `VoiceAgentBench` dimensions.

</details>

**One-Line Pitfall**: Writing unplayed post-barge-in text into conversation history convinces the model that the user heard it, corrupting downstream state.

---

<a id="e30-06"></a>

### E30-06 · `SPEC-13` Counterfactual Audio-Masking DPO and `SPEC-14` RLVR `tIoU` with Dr.GRPO

`[T2 Derivation · Specimen + Hand Check]` | Linked to [`q-e30-02`](../chapters_en/30_corpora-understanding-annotations.md#q-e30-02) | Repro: `python3 scripts/omni_lab.py run V3-E30-06 --trace`

**Prompt**: Verify `SPEC-13` audio-masking gate counts, recompute `SPEC-14` BLAB `tIoU` and Dr.GRPO advantages independently, and hand-compute chapter item `q-e30-02` for DPO filtering, applause `tIoU`, and net reward $R_{\mathrm{net}}$.

$$
\Delta \ell_{\mathrm{ac}} = \log p_\theta(y^+ \mid \mathbf{X}_{\mathrm{aud}}) - \log p_\theta(y^+ \mid \mathbf{0}) \ge \tau_{\mathrm{gate}}, \qquad
\mathrm{tIoU} = \frac{\max\!\bigl(0,\; \min(\hat{b}, b) - \max(\hat{a}, a)\bigr)}{(\hat{b} - \hat{a}) + (b - a) - I_{\mathrm{inter}}} \tag{S30-3}
$$

Here, $\Delta \ell_{\mathrm{ac}}$ denotes the positive-response log-probability gap between real and zeroed audio, $\tau_{\mathrm{gate}}$ denotes the acceptance threshold, $[a, b]$ and $[\hat{a}, \hat{b}]$ denote reference and predicted intervals, and $I_{\mathrm{inter}}$ denotes overlap duration.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **`SPEC-13/14` check**: `SPEC-13` keeps **`2`** grounded pairs and rejects **`1`** text shortcut. Independent recomputation on `SPEC-14` BLAB reproduces **`tIoU = 0.8429`** (`rlvr_blab_tiou_consistent = True`), and unnormalized Dr.GRPO yields advantages **`[0.5, -0.5, -0.5, 0.5]`**.
2. **Chapter `q-e30-02` hand check**: Sample A yields $\Delta \ell_{\mathrm{ac}} = -14.2 - (-19.8) = \mathbf{+5.6} \ge 3.5$ (kept), while Sample B yields $-6.4 - (-7.9) = \mathbf{+1.5} < 3.5$ (rejected). Intervals `[120, 128]` and `[122, 130]` share `6 s` over a `10 s` union, giving $\mathrm{tIoU} = \mathbf{0.60}$ and $R_{\mathrm{net}} = 0.85 - 0.60 = \mathbf{0.25}$.

</details>

**One-Line Pitfall**: DPO without counterfactual audio masking lets text priors inflate preference margins, while RLVR without a negative hallucination penalty encourages listing nonexistent sounds.

---

<a id="e30-07"></a>

### E30-07 · `SPEC-15` PartialSpoof and `SPEC-16` WebRTC Millisecond Telemetry Against False Barge-In

`[T2 Derivation · Specimen Parse]` | Linked to [`q-e30-03`](../chapters_en/30_corpora-understanding-annotations.md#q-e30-03) | Repro: `python3 scripts/omni_lab.py run V3-E30-07 --trace`

**Prompt**: Audit `SPEC-16` wall-clock monotonicity, `AEC3 ERLE` degradation under a jitter spike, false barge-in suppression, true barge-in queue flushes and packet drops, and `SPEC-15` frame-level EER.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **WebRTC false barge-in guard**: All `10` event timestamps are strictly monotonic (`True`). When jitter spikes to `180 ms`, `AEC3 ERLE` drops to **`6.1 dB`**, yet `echo_guard_suppressed` blocks the residual echo (`bargein_triggered = False`).
2. **True barge-in flush and anti-spoofing**: True user barge-in flushes **`6`** pipeline queues and drops **`7`** stale-epoch packets to prevent zombie playback. `SPEC-15` PartialSpoof reports a frame-level EER of **`4.15%`**.

</details>

**One-Line Pitfall**: Energy-only VAD mistakes the system's own residual echo for user barge-in whenever network jitter breaks AEC convergence.

---

<a id="e30-08"></a>

### E30-08 · `SPEC-19` Music JAMS Namespaces and `SPEC-20` AVSR `25 fps` Lip-Sync Audit

`[T2 Derivation · Specimen Parse]` | Repro: `python3 scripts/omni_lab.py run V3-E30-08 --trace`

**Prompt**: Verify the four JAMS namespaces and key transposition semitones in `SPEC-19`, then check `16 kHz / 25 fps` audio samples per frame and the `+240 ms` AV sync violation alert in `SPEC-20`.

$$
N_{\mathrm{spf}} = \frac{f_s}{\mathrm{FPS}}, \qquad
\mathrm{sync\_violation} = \mathbb{I}\!\left[\Delta t_{\mathrm{av}} < -45\ \mathrm{ms} \;\lor\; \Delta t_{\mathrm{av}} > +125\ \mathrm{ms}\right] \tag{S30-4}
$$

Here, $f_s$ denotes audio sample rate, $\mathrm{FPS}$ denotes video frame rate, $N_{\mathrm{spf}}$ denotes audio samples per video frame, and $\Delta t_{\mathrm{av}}$ denotes audio-visual timing offset.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **JAMS check**: `SPEC-19` contains **`4`** namespaces `['key_mode', 'chord', 'beat', 'tempo']` with a key modulation of **`+2`** semitones.
2. **AVSR check**: `16,000 / 25 = 640` samples per frame (`avsr_sync_identity_ok = True`). The misaligned track at **`+240 ms`** breaches the `[-45, +125] ms` tolerance window and triggers `avsr_conflict_flagged = True`.

</details>

**One-Line Pitfall**: Mixing lip-sync video drifted beyond `+125 ms` into training turns the visual stream into structured noise that degrades speech recognition under real noise.

---

<a id="e30-09"></a>

### E30-09 · `SPEC-21` W3C SSML 1.1 Polyphone Disambiguation and 21-Specimen Byte Closure

`[T2 Derivation · Specimen + XML]` | Linked to [`q-e30-05`](../chapters_en/30_corpora-understanding-annotations.md#q-e30-05) | Repro: `python3 scripts/omni_lab.py run V3-E30-09 --trace`

**Prompt**: Count `<say-as>`, `<phoneme>`, and `<break>` tags plus `hang2/xing2` disambiguation in `SPEC-21`, verify 21-file byte closure in `SPECIMENS_MANIFEST.json`, and write the W3C SSML hot-fix snippet for chapter item `q-e30-05`.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Specimen closure**: `SPEC-21` contains `say-as = 4`, `phoneme = 5`, and `break = 8` spanning four pause tiers **`[40, 120, 260, 500] ms`**, confirming `hang2/xing2` disambiguation (`True`). All `21` specimens match `SPECIMENS_MANIFEST.json` with **`0`** byte drift.
2. **Chapter `q-e30-05` SSML hot-fix**: For the `2026-05-12` Mandarin broadcast sentence (*"yin2 hang2 hang2 zhang3 xuan1 bu4 xin1 xing2 dong4 fang1 an4 ke3 xing2"*), wrap the date in `<say-as interpret-as="date" format="ymd">2026-05-12</say-as>` and tag each polyphone with `alphabet="x-pinyin"` for *yin2 hang2* (`hang2`), *hang2 zhang3* (`hang2 zhang3`), *xing2 dong4* (`xing2 dong4`), and *ke3 xing2* (`xing2`).

</details>

**One-Line Pitfall**: Fix production proper nouns and polyphones through the TTS front-end SSML rule layer first rather than blindly retraining the backbone.

---

<a id="e30-10"></a>

### E30-10 · `144` Corpora + `125` Active Benchmarks + `B46` Tombstone SSOT Closure

`[T2 Derivation · SSOT Audit]` | Linked to [`q-e30-04..05`](../chapters_en/30_corpora-understanding-annotations.md#q-e30-04) | Repro: `python3 scripts/omni_lab.py run V3-E30-10 --trace`

**Prompt**: Verify active corpora, benchmarks, tombstone counts, and traffic-light splits in `datasets_benchmarks_ssot.json`, then resolve the nested summation, cross-fold leakage, and non-commercial taint traps in `q-e30-04` and `q-e30-05`.

$$
N_{\mathrm{active}} = N_{\mathrm{corpora}} + N_{\mathrm{bench}} = 144 + 125 = 269, \qquad
N_{\mathrm{slots}} = N_{\mathrm{active}} + N_{\mathrm{tombstone}} = 270 \tag{S30-5}
$$

Here, $N_{\mathrm{corpora}}$ denotes active corpora, $N_{\mathrm{bench}}$ denotes active benchmarks, and $N_{\mathrm{tombstone}} = 1$ denotes the withdrawn `B46` tombstone entry.

<details><summary>Detailed Solution and Numerical Check</summary>

1. **Exact SSOT closure**: Six corpus tracks sum `39 + 29 + 34 + 26 + 13 + 3 = 144` with traffic lights **`green = 35`**, **`yellow = 60`**, and **`red = 49`**. Active benchmarks total **`125`** plus **`1`** tombstone (`B46`), confirming `closure_verified = True`.
2. **Chapter `q-e30-04..05` corrections**: `WenetSpeech4TTS` top tiers are nested subsets and cannot be summed. `LibriTTS / -R / -P` share the same source audio and cannot be summed to `1,755 h`. Original `Emilia` carries non-commercial terms and `CANDOR` bars voice cloning, so commercial runs must use `Emilia-YODAS`. Enforce 10-fold splits on `UrbanSound8K`, 5-fold speaker-disjoint splits on `IEMOCAP`, and reject `UTMOS +0.05` decisions inside the `4.1–4.3` near-human band (`BVCC/SOMOS`).

</details>

**One-Line Pitfall**: Summing nested tiers or restored sibling corpora inflates hours several-fold, while a single non-commercial corpus or same-speaker split invalidates the entire release.
