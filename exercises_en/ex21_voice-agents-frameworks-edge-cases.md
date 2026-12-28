# Standalone Solutions · Chapter 21 · Real-Time Voice Agent Architecture, Production Edge Cases, and System Selection

🌐 [简体中文](../exercises/ex21_voice-agents-frameworks-edge-cases.md) ｜ **English**

> This workbook provides standalone solutions for [Chapter 21 · Real-Time Voice Agent Architecture, Production Edge Cases, and System Selection](../chapters_en/21_voice-agents-frameworks-edge-cases.md). It covers all **12** zero-GPU exercises (`E21-01`–`E21-12`), paired item-by-item with the end-of-chapter prompts [`q-e21-01`](../chapters_en/21_voice-agents-frameworks-edge-cases.md#q-e21-01)–[`q-e21-08`](../chapters_en/21_voice-agents-frameworks-edge-cases.md#q-e21-08) (with standalone prompts and critical parameter boundaries detailed in the closing notes). Companion kernels: [`chapter12_experiments.py`](../codes/chapters/ch12/chapter12_experiments.py), [`g29_xgrammar_fsm_mask.py`](../codes/kernels/g29_xgrammar_fsm_mask.py), and [`vol3_v3_exercises.py`](../codes/kernels/exercises/vol3_v3_exercises.py).

| ID | Level & Type | CLI Repro ID | Chapter Prompt | Core Topic |
|---|---|---|---|---|
| [`E21-01`](#e21-01) | T2 · Simulation | `E10-08` | — | Chromium Bug 687574 echo & NLMS convergence transient |
| [`E21-02`](#e21-02) | T3 · Hand Calc | `E10-09` | [`q-e21-06`](../chapters_en/21_voice-agents-frameworks-edge-cases.md#q-e21-06) | Faster-than-real-time phantom context & rollback (with stub) |
| [`E21-03`](#e21-03) | T3 · Simulation | `E10-10` | [`q-e21-05`](../chapters_en/21_voice-agents-frameworks-edge-cases.md#q-e21-05) | Async non-blocking tool 3-policy FSM & timeout filler |
| [`E21-04`](#e21-04) | T4 · Hand Calc | `E10-11` | [`q-e21-04`](../chapters_en/21_voice-agents-frameworks-edge-cases.md#q-e21-04) | Gander 3 primitives & `TaskLedger` generation fence |
| [`E21-05`](#e21-05) | T1 · Hand Calc | `E10-12` | — | Cascade per-minute cost & barge-in TTS waste tax |
| [`E21-06`](#e21-06) | T3 · Ledger | `E10-13` | [`q-e21-07`](../chapters_en/21_voice-agents-frameworks-edge-cases.md#q-e21-07) | S2S quadratic billing, cache bust & dual-tier metering |
| [`E21-07`](#e21-07) | T3 · Ledger + Sim | `E10-14` | [`q-e21-07`](../chapters_en/21_voice-agents-frameworks-edge-cases.md#q-e21-07) | Uncached compounding, sliding-window cap & video tax |
| [`E21-08`](#e21-08) | T3 · Hand Calc | `E10-15` | [`q-e21-07`](../chapters_en/21_voice-agents-frameworks-edge-cases.md#q-e21-07) | Self-hosted H100 bandwidth ceiling & breakeven curve |
| [`E21-09`](#e21-09) | T4 · Hand + Sim | `E10-16` | [`q-e21-02`](../chapters_en/21_voice-agents-frameworks-edge-cases.md#q-e21-02) | `<100 ms` persistent memory speculative prefetch |
| [`E21-10`](#e21-10) | T4 · Hand + Sim | `E10-17` | [`q-e21-08`](../chapters_en/21_voice-agents-frameworks-edge-cases.md#q-e21-08) | 4-tier voice QA coverage & confusion matrix |
| [`E21-11`](#e21-11) | T3 · v3 Kernel | `V3-E21-11` | [`q-e21-03`](../chapters_en/21_voice-agents-frameworks-edge-cases.md#q-e21-03) | `G29` `xgrammar` dual-set constrained JSON |
| [`E21-12`](#e21-12) | T4 · v3 Kernel | `V3-E21-12` | [`q-e21-06`](../chapters_en/21_voice-agents-frameworks-edge-cases.md#q-e21-06) | `G29` 6-queue `epoch` flush & `played_ms` truncation |

---

<a id="e21-01"></a>

### E21-01 · Chromium Bug 687574 Echo Self-Interruption and NLMS Convergence Transient

**Type & Difficulty**: `[T2 Derivation · Zero-GPU Simulation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E10-08 --trace` (maps to `§21.3.3`).

Under `1.0 s` of far-end playback, `24 ms` echo delay, `0.40` echo gain, and `0.045` RMS VAD threshold, compare false barge-in rates at `0 dB` (AEC3 bypassed) versus `22 dB` AEC3. Then measure initial versus final `250 ms` ERLE of a 48-tap NLMS filter (step size `0.18`) on a `4 kHz` channel.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Bypassing the system AEC3 reference pushes pure-echo false barge-ins to `53.19%`, whereas restoring `22 dB` AEC3 eliminates them to `0.0%`. During NLMS adaptation, ERLE starts at only `8.94 dB` over the opening `250 ms` cold transient and converges to `29.11 dB` over the final `250 ms`.

**Common Pitfall**: Raising the VAD threshold to hide a browser WebAudio AEC bypass suppresses quiet legitimate user speech at the same time.

</details>

<a id="e21-02"></a>

### E21-02 · Faster-Than-Real-Time Phantom Context and Millisecond Barge-In Rollback

**Type & Difficulty**: `[T3 Ledger · Hand Calculation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E10-09 --trace` (includes stub `E10-09`; maps to `§21.3.2`).

A `24`-word confirmation totals `110` non-space characters (`34` across the first `6` words) at a uniform `333.3 ms` per word, emitting Twilio `mark` events every `4` words with $\mathrm{RTF} = 0.15$. For a barge-in at `2,150.0 ms` played, compute total duration, synthesis time, unplayed backlog, retained words under `50%` coverage versus `mark`, and character waste ratio.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Total utterance length is `7,999.2 ms`, synthesis completes in `1,199.9 ms`, and unplayed backlog reaches `5,849.2 ms`. Under $\theta_{\mathrm{cov}} = 50\%$, word `6` finishes at `1,999.8 ms` (kept) while word `7` plays only `45.1%` (dropped), retaining `6` words (untruncated history would be `75.0%` phantom). Under Twilio `mark`, only `m0` (words `1–4`) has returned, conservatively keeping `4` words; character waste ratio equals $(110 - 34) / 34 = 223.53\%$.

**Common Pitfall**: Letting background summarization flush before the `played_ms` commit fence permanently writes unspoken confirmation codes into memory.

</details>

<a id="e21-03"></a>

### E21-03 · Asynchronous Non-Blocking Tool Scheduling: Three-Policy FSM and Timeout Fillers

**Type & Difficulty**: `[T3 Ledger · Zero-GPU Simulation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E10-10 --trace` (maps to `§21.2.2`).

During speech ending at `3,000 ms`, launch four concurrent calls: `c_crm` (`0 ms`, `SILENT`, returns `450 ms`), `c_flight` (`100 ms`, `WHEN_IDLE`, returns `900 ms`), `c_fraud` (`200 ms`, `INTERRUPT`, returns `1,100 ms`), and `c_slow` (`1,200 ms`, `WHEN_IDLE`, timeout `1,500 ms`). Trace system actions at `2,800 ms` and `3,000 ms`.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

At `450 ms`, `c_crm` merges silently into state; at `900 ms`, `c_flight` queues until end-of-utterance flush at `3,000 ms`; at `1,100 ms`, `c_fraud` preempts playback immediately; and at `2,800 ms`, only `c_slow` (elapsed `1,600 >= 1,500 ms`) emits a timeout holding filler.

**Common Pitfall**: Tagging routine read lookups as `INTERRUPT` repeatedly cuts off critical spoken explanations.

</details>

<a id="e21-04"></a>

### E21-04 · Gander Brain-Cerebellum Primitives and TaskLedger Generation Fence

**Type & Difficulty**: `[T4 Advanced · Hand Calculation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E10-11 --trace` (maps to `§21.1.4` and [`q-e21-04`](../chapters_en/21_voice-agents-frameworks-edge-cases.md#q-e21-04)).

Main task `flight_search` ($g = 1$) invokes `task_send(fork)` followed by `task_send(main)`. Evaluate Eq. `(S21-1)` on callbacks with $r = 1$ and $r = 2$, and tally counts plus total text tokens across the `10`-second Cerebellum trace (`listen:0, speak:8, speak:4, listen:0, interrupt:0, speak:12, listen:0, speak:6, listen:0, speak:9`):

$$
\mathcal{A}(r, b_{\mathrm{fork}}, g) = \mathbb{I}\!\big[(b_{\mathrm{fork}} = 1) \lor (r = g)\big] \tag{S21-1}
$$

Here, $r$ denotes the callback generation, $g$ denotes the active main-task generation, $b_{\mathrm{fork}} \in \{0,1\}$ flags read-only forks, and $\mathcal{A} = 1$ admits the result.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

`fork` leaves $g = 1$ unchanged while `main` bumps $g = 2$; hence late main packet $r = 1$ is fenced (`stale_generation_fenced`) and $r = 2$ passes. The `10`-beat trace records `4` `listen`, `5` `speak`, and `1` `interrupt` steps with `39` total text tokens (`7.8` mean tokens per `speak`) and `1` forked tool call. In [`q-e21-04`](../chapters_en/21_voice-agents-frameworks-edge-cases.md#q-e21-04), setting the main task to `cancelled` still allows previously forked read-only queries to return.

**Common Pitfall**: Generation fences cannot undo already-committed financial writes; combine them with idempotency keys, a `500 ms` grace window, and SAGA compensation.

</details>

<a id="e21-05"></a>

### E21-05 · Cascade Voice Agent Per-Minute Cost Breakdown and Barge-In TTS Waste Tax

**Type & Difficulty**: `[T1 Warm-Up · Hand Calculation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E10-12 --trace` (maps to `§21.4.2`).

On a `5`-minute, `10`-turn call (`1,000` prompt tokens, `100` incremental tokens, `50` output tokens per turn, `40%` speech activity, `850 chars/min`), compute per-minute cost for an economy WebRTC tier (`20%` waste) and a standard PSTN tier (`20%` vs. `35%` waste).

<details><summary>Detailed Solution and Verified Numerical Check</summary>

The economy WebRTC stack costs `0.0188 USD/min`, with TTS taking `64.9%` and the LLM only `1.62%`. The standard PSTN stack costs `0.0357 USD/min` at `20%` waste (TTS `45.7%`, LLM `1.00%`), rising to `0.0377 USD/min` under `35%` high-barge-in waste.

**Common Pitfall**: Over-optimizing a `1%` LLM bill while ignoring pre-synthesized TTS waste that accounts for half of total spend and scales directly with barge-ins.

</details>

<a id="e21-06"></a>

### E21-06 · Native S2S Quadratic Context Billing, Cache Busting, and Dual-Tier Metering

**Type & Difficulty**: `[T3 Ledger · Hand & Audit]` | **CLI Repro**: `python3 scripts/omni_lab.py run E10-13 --trace` (maps to `§21.4.2` and [`q-e21-07`](../chapters_en/21_voice-agents-frameworks-edge-cases.md#q-e21-07)).

Over a `5`-minute call (`1,200` audio input tokens, `2,400` audio output tokens; rates `32 / 0.40 / 64 USD/1M`), compare `10`-turn cached versus busted runs, `25`-turn fragmented cache busts, `mini` cached pricing, and dual-tier per-second metering (plus a `10`-minute, `20`-turn comparison). Cumulative replayed prefix tokens satisfy:

$$
N_{\mathrm{hist}}(K) = \frac{K(K - 1)}{2}\,\Delta N_{\mathrm{turn}} \tag{S21-2}
$$

Here, $K$ denotes dialogue turn count, $\Delta N_{\mathrm{turn}}$ denotes new context tokens added per turn, and $N_{\mathrm{hist}}(K)$ denotes cumulative replayed prefix tokens.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Over `10` turns (`16,200` replayed tokens), cache hits cost `0.0431 USD/min`, whereas cache busts jump to `0.1520 USD/min` (`3.52×`). Fragmenting into `25` busted turns (`43,200` replayed tokens) surges to `0.3368 USD/min` (`7.81×`). Meanwhile `mini` cached sits at `0.0134 USD/min`, and dual-tier per-second pure-audio full stack totals `0.0580 USD/min`. On the `20`-turn benchmark, uncached single-tier costs `0.0540 USD/min` versus dual-tier cached `0.0563` and uncached `0.0755 USD/min`.

**Common Pitfall**: Injecting a live per-second timestamp at the front of the system prompt breaks prefix hashing on every turn and triples unit cost.

</details>

<a id="e21-07"></a>

### E21-07 · Uncached S2S Compounding Growth, Sliding-Window Throttling, and Video Tax

**Type & Difficulty**: `[T3 Ledger · Calculation & Simulation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E10-14 --trace` (maps to `§21.4.2`).

Under an uncached baseline (`3/12` audio and `0.75/4.50 USD/1M` text; every `30 s` turn adds `750` audio input, `300` audio output, and `80` text output tokens), evaluate `10`-turn and `40`-turn costs, `25,000 → 8,000` sliding-window compression, and a `1 FPS` video surcharge.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Uncached per-minute cost follows `0.01392 + 0.00315(K - 1)` USD: `0.0423 USD/min` at `10` turns (`0.02904` with a tight window) and `0.1368 USD/min` at `40` turns. Sliding-window compression cuts `40`-turn spend back to `0.0930 USD/min` (`31.98%` saved), while `1 FPS` video adds `+0.0231 USD/min`.

**Common Pitfall**: Extrapolating a `3`-minute demo rate linearly to `20`-minute support calls overlooks quadratic uncached prefix growth.

</details>

<a id="e21-08"></a>

### E21-08 · Self-Hosted H100 HBM Bandwidth Ceiling and Monthly Volume Breakeven Curve

**Type & Difficulty**: `[T3 Ledger · Hand Calculation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E10-15 --trace` (maps to `§21.4.2` and [`q-e21-07`](../chapters_en/21_voice-agents-frameworks-edge-cases.md#q-e21-07)).

With H100 rental `3.50 USD/hr`, effective HBM bandwidth `3.35 TB/s × 65%`, `35%` diurnal utilization, dual-GPU HA floor `5,110 USD/mo`, and ops `15,000 USD/mo`, compute `14.7 GB` FP16 weight-read latency, pure compute rates for FP16 (`4.5` streams) versus FP8 (`42` streams), and monthly breakeven volume $M^*$:

$$
M^* = \frac{F_{\mathrm{ops}} + F_{\mathrm{HA}}}{c_{\mathrm{API}} - c_{\mathrm{var}}} \tag{S21-3}
$$

Here, $F_{\mathrm{ops}}$ and $F_{\mathrm{HA}}$ denote fixed monthly operations and dual-GPU availability costs, while $c_{\mathrm{API}}$ and $c_{\mathrm{var}}$ denote hosted API and self-hosted variable per-minute rates; whenever $c_{\mathrm{API}} \le c_{\mathrm{var}}$, $M^* = +\infty$.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Reading `14.7 GB` takes `6.75 ms` per decode step. FP16 compute alone costs `0.0370 USD/min`—already above the `0.035` and `0.020 USD/min` API tiers (structural loss)—whereas FP8 drops compute to `0.0040 USD/min`. At `50,000 min/mo`, the dual-GPU HA floor alone equals `0.1022 USD/min`. Against API rates of `0.060 / 0.035 / 0.020 USD/min`, primary breakeven volumes stand at `346,915 / 609,981 / 1,119,197 min/mo`.

**Common Pitfall**: Pricing a self-hosted GPU at `100%` utilization on a single node omits both `35%` diurnal troughs and dual-node HA floors.

</details>

<a id="e21-09"></a>

### E21-09 · Sub-100 ms Persistent Memory via Partial-STT Speculative Prefetch

**Type & Difficulty**: `[T4 Advanced · Hand & Simulation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E10-16 --trace` (maps to `§21.5`).

Graph retrieval has median `155.0 ms` ($\sigma_{\ln} = 0.25$). Speculative prefetch starts `450 ms` early and serves cache hits from RAM in `1.0 ms`. Compute deterministic approximations, exact log-normal expectations, and `4,000`-turn simulation metrics at `50%` and `85%` hit rates.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Deterministic approximations give `78.0 ms` at `50%` hit rate and `24.1 ms` at `85%`. Exact log-normal expectations yield `80.46 ms` (`51.99%` under `100 ms`) and `24.84 ms` (`85.60%` under `100 ms`). Across `4,000` simulated turns at `85%` hit rate, `P50 = 1.0 ms`, mean equals `24.2 ms`, and `85.95%` meet the `< 100 ms` budget.

**Common Pitfall**: Waiting for final EOT before querying the graph database forces `155+ ms` of synchronous I/O directly onto the first-audio critical path.

</details>

<a id="e21-10"></a>

### E21-10 · 4-Tier Voice QA Pyramid Coverage and Backchannel/Barge-In Confusion Matrix

**Type & Difficulty**: `[T4 Advanced · Hand & Simulation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E10-17 --trace` (maps to `§21.5`).

Audit cumulative defect coverage across the 4-tier QA pyramid, then compare thresholds `0.35 / 0.55 / 0.80` on `200` backchannel samples $\mathcal{N}(0.32, 0.14^2)$ and `200` true barge-in samples $\mathcal{N}(0.76, 0.12^2)$.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Cumulative coverage climbs step-by-step from `25.0% → 50.0% → 75.0% → 100.0%`. Threshold `0.35` falsely stops `45.0%` of backchannels, while `0.80` misses `60.0%` of real barge-ins. The balanced operating point `0.55` holds false stops to `5.0%` while achieving `96.5%` true barge-in recall.

**Common Pitfall**: Shipping from L1 text-only unit tests misses both client buffer blind spots and acoustic speakerphone echo failures.

</details>

<a id="e21-11"></a>

### E21-11 · xgrammar CI/CD Dual-Set FSM Bitmask Constrained JSON Decoding

**Type & Difficulty**: `[T3 Lab · v3 Kernel Verification]` | **CLI Repro**: `python3 scripts/omni_lab.py run V3-E21-11 --trace` (`g29_xgrammar_fsm_mask.py`; maps to `§21.2.1` and [`q-e21-03`](../chapters_en/21_voice-agents-frameworks-edge-cases.md#q-e21-03)).

Run `g29` across `8` constrained JSON decoding rounds under `+15.0` adversarial logit bias, auditing syntax validity and online context-dependent (CD) check overhead:

$$
\tilde{\ell}_v = \begin{cases} \ell_v, & v \in \mathcal{V}_{\mathrm{CI}}(s) \cup \mathcal{V}_{\mathrm{CD}}(s, \mathcal{H}) \\ -\infty, & \text{otherwise} \end{cases} \tag{S21-4}
$$

Here, $\ell_v$ denotes the raw token logit, $\mathcal{V}_{\mathrm{CI}}(s)$ denotes the precompiled offline state bitmask, and $\mathcal{V}_{\mathrm{CD}}(s, \mathcal{H})$ denotes the online predicate set conditioned on emitted keys $\mathcal{H}$.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Deterministic syntax states like `EXPECT_COLON` run purely on zero-overhead offline CI bitmasks, whereas `EXPECT_KEY` and `AFTER_VAL` invoke online CD predicates (`min_fields = 5` exceeds the 4 schema keys and raises `ValueError` to prevent deadlock). Verified runs achieve `8/8` valid JSON (`valid_rate = 1.0`) while keeping online CD checks to just `0.051339` (`5.13% < 10%`).

**Common Pitfall**: Compiling complex schema FSMs lazily on the first live user turn injects `80–200 ms` spikes; always precompile and cache masks at startup.

</details>

<a id="e21-12"></a>

### E21-12 · Voice Agent 6-Queue Epoch Flush and played_ms Context Truncation

**Type & Difficulty**: `[T4 Advanced · v3 Kernel Verification]` | **CLI Repro**: `python3 scripts/omni_lab.py run V3-E21-12 --trace` (`g29_xgrammar_fsm_mask.py` and `vol3_v3_exercises.py`; maps to `§21.3.1` and [`q-e21-06`](../chapters_en/21_voice-agents-frameworks-edge-cases.md#q-e21-06)).

Simulate lock-free filtering across all 6 queues (`q_asr / q_llm / q_tool / q_tts / q_vocoder / q_playout`) at `active_epoch = 2`, then run `g29`'s 5-word timeline at `played_ms = 520 ms, theta_cov = 0.5` and at the [`q-e21-06`](../chapters_en/21_voice-agents-frameworks-edge-cases.md#q-e21-06) boundary case `played_ms = 770 ms, theta_cov = 0.5`.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Tagging every packet with a unified `epoch_id` eliminates per-queue locking races and zombie tail packets. Among all 6 queues, the sole queue that must never silently discard entries on barge-in is **`q_tool`** for already-dispatched irreversible writes; its handle must remain intact for idempotency keys and SAGA rollback. Verified filtering drops all `9` stale `gen = 1` packets (`100.0%` drop, `0` leaks) while preserving all `6` fresh `gen = 2` packets.

On the `g29` 5-word timeline, `520 ms` retains `["Sure", "turning", "down"]` and drops `["bedroom", "lights"]`. At the [`q-e21-06`](../chapters_en/21_voice-agents-frameworks-edge-cases.md#q-e21-06) critical boundary **`played_ms = 770 ms, theta_cov = 0.5`**, `"bedroom"` spans `[620, 920] ms`, giving coverage $(770 - 620) / 300 = \mathbf{0.50} \ge 0.5$ right on threshold—so **4 words `["Sure", "turning", "down", "bedroom"]`** are retained and only **`["lights"]`** is dropped.

**Common Pitfall**: Clearing only the frontend playout queue without incrementing end-to-end `epoch_id` lets in-flight backend tail frames spill back into the speaker.

</details>

---

## Supplemental Notes on End-of-Chapter Prompts

- **[`q-e21-01`](../chapters_en/21_voice-agents-frameworks-edge-cases.md#q-e21-01) (6-Hop Tail Collision and Positive Covariance Shift)**: Under independent per-hop `P95` ($\alpha = 0.05$), Eq. `(21-1)` gives a combined tail-hit probability of $1 - 0.95^6 \approx \mathbf{26.49\%}$. If two hops share a congested gateway with positive covariance, tail events cluster together—slightly lowering the union probability that at least one hop is slow, while markedly amplifying total variance and extreme `P99` latency spikes because both hops stall simultaneously.
- **[`q-e21-02`](../chapters_en/21_voice-agents-frameworks-edge-cases.md#q-e21-02) (Speculative Prefill Boundary Ledger)**: Substituting $L_{\mathrm{TTFT}} = 220\ \mathrm{ms}$, $T_{\mathrm{lead}} = 180\ \mathrm{ms}$, and $r_{\mathrm{spec}} = 0.70$ into Eq. `(21-3)` caps per-hit savings at `180 ms`. At $p_{\mathrm{res}} = 0.10$, net savings equal **`162.0 ms`** at **`1.07×`** compute; at $p_{\mathrm{res}} = 0.40$, savings fall to **`108.0 ms`** at **`1.28×`** compute. Because EOT is not yet final during speculation, the user can still continue or pivot, so irreversible write tools (database mutations, SMS, payments) must stay strictly disabled.
- **[`q-e21-05`](../chapters_en/21_voice-agents-frameworks-edge-cases.md#q-e21-05) (`500 ms` Grace-Window Overhead and SAGA Compensation)**: With $T_{\mathrm{filler}} = 320\ \mathrm{ms} < T_{\mathrm{grace}} = 500\ \mathrm{ms}$, Eq. `(21-8)` yields $\max(0, 500 - 320) = \mathbf{180\ \mathrm{ms}}$ of user-perceived extra wait. For a "charged-but-unticketed" partial commit, transition the SAGA ledger as `IN_FLIGHT → PARTIAL_CHARGED` (hold order mutex, forbid silent drop) → `COMPENSATING` (invoke refund/void endpoint via idempotency key) → `COMPENSATED`, escalating to `MANUAL_RECONCILE` if refund retries exhaust.
- **[`q-e21-07`](../chapters_en/21_voice-agents-frameworks-edge-cases.md#q-e21-07) ($O(K^2)$ Cache-Bust Multiplier and Structural Loss Floor)**: Taking $p_{\mathrm{cac}} = 0.1 p_{\mathrm{in}}$, $K = 20$, and $\delta_{\mathrm{in}} = \delta_{\mathrm{out}}$ in Eq. `(21-14)`, the input-cost factor surges from $20 + 190 \times 2 \times 0.1 = 58$ at $\xi = 0$ to $20 + 380 = 400$ at $\xi = 1$—a **`6.90×`** jump (`400 / 58`). By Eq. `(21-16)`, whenever per-GPU concurrency drops so low that $c_{\mathrm{comp}} + c_{\mathrm{trans}} \ge c_{\mathrm{API}}$, the denominator turns non-positive and breakeven diverges to $M^* = +\infty$.
- **[`q-e21-08`](../chapters_en/21_voice-agents-frameworks-edge-cases.md#q-e21-08) (Medical Follow-Up Selection and Three Launch Gates)**: Among the four architectures in `§21.6`, choose **Option 2: privately hosted half-duplex native speech-understanding model** (Thinker plus pluggable streaming TTS). With no financial write transactions, Option 2 preserves frail or anxious elderly prosody lost by cascade text funnels, avoids end-to-end Speech Tax, and deploys cleanly on-premise. Three mandatory launch gates: (1) local-only audio/record hosting with zero egress and HIPAA encryption; (2) elderly-dialect and slow-speech turn-taking checks (relaxed adaptive EOT, passing false-cutoff rate, zero speakerphone self-interruption); and (3) clinical safety guardrails plus human handoff (zero hallucinated dosing promises and instant nurse escalation on red-flag symptoms).
