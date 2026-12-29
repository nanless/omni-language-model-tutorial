# Standalone Solutions · Chapter 19 · Full-Duplex Dialogue Architectures (Part I): Parallel Dual-Stream, Time-Division Multiplexing, and Codec-Free Continuous Streams

🌐 [简体中文](../exercises/ex19_full-duplex-parallel-tdm-continuous.md) ｜ **English**

> This workbook provides standalone solutions for [Chapter 19 · Full-Duplex Dialogue Architectures (Part I): Parallel Dual-Stream, Time-Division Multiplexing, and Codec-Free Continuous Streams](../chapters_en/19_full-duplex-parallel-tdm-continuous.md). It covers all **11** zero-GPU exercises (`E19-01`–`E19-11`), connecting seamlessly with the end-of-chapter prompts [`q-e19-01`](../chapters_en/19_full-duplex-parallel-tdm-continuous.md#q-e19-01)–[`q-e19-04`](../chapters_en/19_full-duplex-parallel-tdm-continuous.md#q-e19-04). Companion kernels: [`chapter11_experiments.py`](../codes/chapters/ch11/chapter11_experiments.py), [`g28_moshi_dual_stream_step.py`](../codes/kernels/g28_moshi_dual_stream_step.py), and [`vol3_v3_exercises.py`](../codes/kernels/exercises/vol3_v3_exercises.py).

| ID | Level & Type | CLI Repro ID | Chapter Prompt | Core Topic |
|---|---|---|---|---|
| [`E19-01`](#e19-01) | T2 · Hand Calc | `E09-08` | — | Faster-than-real-time phantom context & playout cut |
| [`E19-02`](#e19-02) | T1 · Hand Calc | `E09-09` | — | L0–L2 full-duplex latency-floor ledger |
| [`E19-03`](#e19-03) | T3 · Hand + Sim | `E09-10` | [`q-e19-01`](../chapters_en/19_full-duplex-parallel-tdm-continuous.md#q-e19-01) | Moshi `12.5 Hz` delay offset & chain factorization |
| [`E19-04`](#e19-04) | T4 · Simulation | `E09-11` | — | PersonaPlex permanent KV pinning vs. FIFO eviction |
| [`E19-05`](#e19-05) | T4 · Simulation | `E09-12` | [`q-e19-04`](../chapters_en/19_full-duplex-parallel-tdm-continuous.md#q-e19-04) | PersonaPlex `440 Hz` sentinel spectral separation |
| [`E19-06`](#e19-06) | T3 · Hand Calc | `E09-13` | [`q-e19-02`](../chapters_en/19_full-duplex-parallel-tdm-continuous.md#q-e19-02) | MiniCPM-o 4.5 `1 Hz` TDM & KV ledger |
| [`E19-07`](#e19-07) | T3 · Hand Calc | `E09-14` | [`q-e19-03`](../chapters_en/19_full-duplex-parallel-tdm-continuous.md#q-e19-03) | SyncLLM lookahead & WAN RTT underrun bound |
| [`E19-08`](#e19-08) | T3 · Lab | `E09-15` | — | Freeze-Omni zero-grad head & VoiceChat filler masking |
| [`E19-09`](#e19-09) | T3 · Eval Audit | `E09-16` | — | Full-Duplex-Bench metrics & Pareto frontier |
| [`E19-10`](#e19-10) | T3 · v3 Kernel | `V3-E19-10` | [`q-e19-01`](../chapters_en/19_full-duplex-parallel-tdm-continuous.md#q-e19-01) | `G28` Moshi 17-stream orthogonal sum & 3-beat grid |
| [`E19-11`](#e19-11) | T4 · v3 Budget | `V3-E19-11` | — | `1 Hz` TDM vs. `12.5 Hz` dual-stream barge-in budget |

---

<a id="e19-01"></a>

### E19-01 · Faster-Than-Real-Time Phantom Context Trap and Playout-Aligned Rollback

**Type & Difficulty**: `[T2 Derivation · Hand Calculation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E09-08 --trace`.

Streaming TTS synthesizes an `18`-word, `8,000.0 ms` utterance at $\mathrm{RTF} = 0.15$. The first `5` words finish at `1,980 ms` (`"Your flight to Chicago departs"`), and the `6`th word midpoint lies at `2,090 ms`. The user barges in at $t_{\mathrm{barge}} = 2{,}000.0\ \mathrm{ms}$ with buffer flush $t_{\mathrm{flush}} = 80.0\ \mathrm{ms}$. Using the midpoint-heard rule, compute synthesis wall time, cutoff time, retained versus dropped word counts, and avoided pollution share.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Synthesis finishes in $8{,}000.0 \times 0.15 = 1{,}200.0\ \mathrm{ms}$, which is `800 ms` before the barge-in arrives. Actual playback halts at $t_{\mathrm{end}} = 2{,}080.0\ \mathrm{ms}$, so the first `5` words stay in history while words `6` through `18` (`2,090 > 2,080 ms`, `13` words total) are truncated. Verified calculation confirms `72.22%` (`0.7222`) context pollution avoided.

**Common Pitfall**: Committing dialogue history when the server emits the final audio packet ignores seconds of unplayed speech still queued in client buffers.

</details>

<a id="e19-02"></a>

### E19-02 · End-to-End Latency Floor Ledger Across L0–L3 Full-Duplex Architectures

**Type & Difficulty**: `[T1 Warm-Up · Hand Calculation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E09-09 --trace`.

Sum the per-hop budgets for typical L0 (`20+35+180+140+180+60+120+50`), speculative L0 (`20+25+90+60+95+30+65+40`), L1 sidecar (`80+120+110+60`), and L2 `Moshi` (`12.5 Hz`, $\Delta_a = 1$, plus `40.0 ms` system overhead), then compute L2's budgeted speedup over typical L0.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Verified totals yield `785.0 ms` for typical L0, `425.0 ms` for speculative L0, `370.0 ms` for L1 sidecar, and `160.0 ms` theoretical / `200.0 ms` engineered budget for L2 `Moshi`. The resulting budgeted speedup is $785.0 / 200.0 = 3.925\times$ (reported by CLI as `3.92×`).

**Common Pitfall**: Comparing `Moshi`'s theoretical `160 ms` floor directly against measured L0 latency that includes network and runtime overhead distorts cross-architecture benchmarking.

</details>

<a id="e19-03"></a>

### E19-03 · Moshi 12.5 Hz Dual-Stream RQ-Transformer Delay Offset and Chain Factorization

**Type & Difficulty**: `[T3 Lab · Hand & Simulation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E09-10 --trace` (maps to `§19.1.2` and [`q-e19-01`](../chapters_en/19_full-duplex-parallel-tdm-continuous.md#q-e19-01)).

For `Moshi` ($f_r = 12.5\ \mathrm{Hz}, Q = 8, V = 2{,}048$), compute algorithmic latency at $\Delta_a \in \{1, 2\}$, single-channel bitrate, total concurrent stream count, and the single-beat chain-rule residual:

$$
T_{\mathrm{algo}} = \frac{1 + \Delta_a}{f_r}, \qquad \log P(\mathbf{y}_t \mid \mathbf{h}_t) = \log P(w_t \mid \mathbf{h}_t) + \sum_{q=1}^{Q} \log P(a_{t,q} \mid \mathbf{h}_t, w_t, a_{t,<q}) \tag{S19-1}
$$

Here, $f_r$ denotes the synchronous frame rate, $\Delta_a$ denotes acoustic lag in beats, $\mathbf{h}_t$ denotes the temporal-trunk hidden state, $w_t$ denotes the inner-monologue text token, and $a_{t,q}$ denotes the $q$-th acoustic codebook token.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Algorithmic latency equals `160.0 ms` for $\Delta_a = 1$ and `240.0 ms` for $\Delta_a = 2$. Single-channel bitrate is `1.1 kbps` (`1,100 bps`), and total parallel streams equal $1 + 2Q = 17$ (expanding to $Q = 12$ in [`q-e19-01`](../chapters_en/19_full-duplex-parallel-tdm-continuous.md#q-e19-01) raises total streams to `25`, shrinking self-attention area by $625\times$ while leaving the first-frame floor unchanged). In simulation, text log-probability `-5.86064941` plus the 8-codebook sum `-21.88616320` equals joint `-27.74681261` with `0.0` residual.

**Common Pitfall**: Forgetting that accumulating the initial input frame consumes `1` full beat leads to miscalculating $\Delta_a = 1$ as `80 ms`.

</details>

<a id="e19-04"></a>

### E19-04 · PersonaPlex Permanent KV Pinning vs. FIFO Sliding-Window Eviction

**Type & Difficulty**: `[T4 Advanced · Zero-GPU Simulation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E09-11 --trace` (maps to `§19.2.1`).

With sliding window $W = 64$, system prefix $S_p = 16$, and $d_k = 32$ (seed `911`), compare FIFO eviction against permanent KV pinning at steps $t \in \{24, 63, 80, 239\}$ using prompt attention mass and persona cosine similarity.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Inside the initial window ($t = 24, 63$), both policies behave identically (prompt attention `0.718616 / 0.302610`, cosine `0.978935 / 0.870378`). Past the boundary, FIFO evicts prefix slots over `t = 64..79`, collapsing prompt attention to `0.0` and persona cosine to `-0.121553 / 0.014141` at $t = 80, 239$. Permanent KV pinning preserves attention at `0.323659 / 0.271385` and cosine at `0.865233 / 0.877110`.

**Common Pitfall**: Over-pinning a massive prefix starves live conversational working memory (pinning `56` of `64` slots leaves only `8` live frames); store long-horizon facts externally instead.

</details>

<a id="e19-05"></a>

### E19-05 · Spectral Separation of PersonaPlex's 440 Hz User-Track Sentinel Tone

**Type & Difficulty**: `[T4 Advanced · Zero-GPU Simulation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E09-12 --trace` (maps to `§19.2.1` and [`q-e19-04`](../chapters_en/19_full-duplex-parallel-tdm-continuous.md#q-e19-04)).

Over `0.32 s` at `16 kHz`, compare a `440 Hz` pure sine sentinel, Gaussian noise floor ($\sigma = 0.003$), and `130 Hz` harmonic speech on narrowband concentration $C_{440}$, spectral flatness $\mathrm{SF}$, and false jump-in probability, explaining why silence must never fill the user track during role prefill.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

The `440 Hz` sentinel achieves $C_{440} = 0.999999$ and $\mathrm{SF} = 0.0$, holding false jump-in probability down to `0.000611`. Gaussian silence proxy drops to $C_{440} = 0.003730$ with $\mathrm{SF} = 0.574560$ and spikes jump-in probability to `0.845765`, while `130 Hz` harmonic speech gives $C_{440} = 0.000272$ and $\mathrm{SF} = 0.033996$. Because a dual-channel backbone interprets sustained user silence as a floor handoff, a distinct single-frequency sentinel is required during prefill.

**Common Pitfall**: Treating all-zero silence as a neutral placeholder on the user track triggers distribution drift and premature opening chatter in production.

</details>

<a id="e19-06"></a>

### E19-06 · MiniCPM-o 4.5 Omni-Flow 1 Hz Proactive TDM Token and KV Ledger

**Type & Difficulty**: `[T3 Ledger · Hand Calculation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E09-13 --trace` (maps to `§19.3.2` and [`q-e19-02`](../chapters_en/19_full-duplex-parallel-tdm-continuous.md#q-e19-02)).

Each 1-second perception bundle carries `64 + 10 + 2 = 76` tokens plus `1` gating token; `SPEAK` units add `5` text tokens to the trunk and asynchronously emit `25` FSQ tokens downstream. Tally trunk KV and FSQ counts for the 6-second trace `[LISTEN, LISTEN, SPEAK, SPEAK, LISTEN, SPEAK]`, plus per-minute growth at `50%` duty cycle.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Each `LISTEN` beat uses `77` KV tokens and each `SPEAK` beat uses `82` KV tokens, totaling `477` trunk KV tokens and `75` FSQ tokens over `6 s`. At `50%` speaking duty cycle, trunk KV grows at `79.5 tok/s` (`4,770.0 token/min`). In [`q-e19-02`](../chapters_en/19_full-duplex-parallel-tdm-continuous.md#q-e19-02), lowering raw silence probability from `0.75` to `0.50` solves $0.75\gamma_{\mathrm{lst}} / (0.75\gamma_{\mathrm{lst}} + 0.25) = 0.50$, giving $\gamma_{\mathrm{lst}} = 1/3$.

**Common Pitfall**: Adding the `25` asynchronous downstream FSQ tokens into trunk LLM KV-cache growth inflates memory forecasts erroneously.

</details>

<a id="e19-07"></a>

### E19-07 · SyncLLM Synchronous Chunk Lookahead and Zero-Underrun WAN RTT Bound

**Type & Difficulty**: `[T3 Ledger · Hand Calculation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E09-14 --trace` (maps to `§19.4.2` and [`q-e19-03`](../chapters_en/19_full-duplex-parallel-tdm-continuous.md#q-e19-03)).

Given chunk length $T_c = 200.0\ \mathrm{ms}$ and server compute $T_{\mathrm{infer}} = 45.0\ \mathrm{ms}$, compute $\mathrm{RTT}_{\max}$ for $L_a \in \{1, 2\}$ and underrun duration under a `420.0 ms` transoceanic RTT:

$$
L_a \cdot T_c \ge \frac{\mathrm{RTT}}{2} + T_{\mathrm{infer}} \implies \mathrm{RTT}_{\max}(L_a) = 2\,(L_a T_c - T_{\mathrm{infer}}) \tag{S19-2}
$$

Here, $L_a$ denotes lookahead chunk count, $T_c$ denotes chunk duration, $T_{\mathrm{infer}}$ denotes server per-chunk inference time, and $\mathrm{RTT}_{\max}$ denotes the maximum zero-underrun round-trip time.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

At $L_a = 1$, $\mathrm{RTT}_{\max} = 310.0\ \mathrm{ms}$, causing `55.0 ms` of underrun at `420 ms` RTT. Increasing to $L_a = 2$ raises $\mathrm{RTT}_{\max}$ to `710.0 ms` and eliminates underruns (`0.0 ms`). Similarly, [`q-e19-03`](../chapters_en/19_full-duplex-parallel-tdm-continuous.md#q-e19-03) at `540 ms` RTT with $T_c = 160\ \mathrm{ms}$ and $T_{\mathrm{infer}} = 40\ \mathrm{ms}$ yields minimum integer $L_a = 2$, adding `320 ms` of barge-in inertia.

**Common Pitfall**: Dropping the factor of `1/2` on RTT doubles the estimated lookahead requirement unnecessarily.

</details>

<a id="e19-08"></a>

### E19-08 · Freeze-Omni L1 Zero-Backbone-Gradient State Head and VoiceChat Parallel Filler Masking

**Type & Difficulty**: `[T3 Lab · Hand & Simulation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E09-15 --trace` (bridges into `§20.1.1`).

Verify `Freeze-Omni`'s 3-state head predictions alongside its language-backbone gradient norm. Then compare serial execution against parallel filler masking for $T_{\mathrm{tool}} = 1{,}400.0\ \mathrm{ms}$, $T_{\mathrm{TTFP}} = 180.0\ \mathrm{ms}$, and $T_{\mathrm{hold}} = 1{,}100.0\ \mathrm{ms}$.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Verified execution confirms exact predictions `CONTINUE_LISTEN / START_SPEAK / STOP_SPEAK_BARGEIN` with backbone gradient norm identically `0.0` (zero Speech Tax). Serial waiting exposes `1,580.0 ms` of dead air, whereas parallel filler playback trims perceived silence to `480.0 ms`—a `69.62%` reduction.

**Common Pitfall**: Parallel fillers mask subjective silence without accelerating backend database queries; callbacks still require generation fencing against mid-wait user pivots.

</details>

<a id="e19-09"></a>

### E19-09 · Full-Duplex-Bench Metric Accounting and Flagship Pareto Frontier Audit

**Type & Difficulty**: `[T3 Lab · Evaluation Audit]` | **CLI Repro**: `python3 scripts/omni_lab.py run E09-16 --trace`.

Compute full-duplex metrics across `10` recorded turns (`2/10` pause jump-ins, `1/10` backchannel jump-in, histograms $P/Q$, `9/10` smooth takeovers at `0.2022 s`, `10/10` barge-ins at `0.37 s`, and `9/10` v1.5 continuations), then extract the `(Pause TOR, smooth latency)` Pareto frontier.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Verified metrics give `Pause TOR = 0.20`, `BC TOR = 0.10`, `BC JSD = 0.0029` (`0.0` for identical distributions), `Smooth TOR = 0.90` (`0.2022 s`), `Interrupt TOR = 1.00` (`0.3700 s`), and `90.0%` continuation rate. The non-dominated frontier consists of `PersonaPlex-7B` and `NemotronLabs-VoiceChat-11B`.

**Common Pitfall**: Selecting a model solely for `Interrupt TOR = 1.00` hides hair-trigger sensitivity that degrades `Pause TOR` and `BC TOR`.

</details>

<a id="e19-10"></a>

### E19-10 · Moshi 80 ms 17-Stream Orthogonal Embedding Sum and 3-Beat Alignment (160 ms)

**Type & Difficulty**: `[T3 Lab · v3 Kernel Verification]` | **CLI Repro**: `python3 scripts/omni_lab.py run V3-E19-10 --trace` (`g28_moshi_dual_stream_step.py`; maps to `§19.1.2`–`§19.1.3`).

Run `g28` to verify first-frame readiness for $Q = 4, \Delta_a = 1$, maximum cross-stream inner product across 17 orthogonal subspaces, and depth-compute savings from skipping user-side depth steps:

$$
\mathbf{e}_t = \sum_{s=1}^{17} \mathbf{U}_s \mathbf{v}_{t,s}, \qquad \mathbf{U}_a^\top \mathbf{U}_b = \mathbf{0}\quad (\forall a \ne b) \tag{S19-3}
$$

Here, $\mathbf{v}_{t,s}$ denotes the beat-$t$ embedding of stream $s$, $\mathbf{U}_s$ denotes its orthogonal projection matrix, and $\mathbf{e}_t$ denotes the summed horizontal-trunk input.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Orthogonal superposition collapses each `80 ms` slice into `1` trunk step with zero cross-stream interference. Verified assertions confirm `160.0 ms` first-frame readiness (exact round-trip invertibility), maximum cross-stream inner product within machine precision ($< 10^{-12}$), and depth-step reduction from `16` to `8`—saving exactly `50.0%` of Depth Transformer compute.

**Common Pitfall**: Skipping user-side Depth steps does not deafen the model; user embeddings still enter the horizontal trunk, and only redundant user-token generation steps are skipped.

</details>

<a id="e19-11"></a>

### E19-11 · 1 Hz TDM Interleaved Duplex vs. 12.5 Hz Parallel Dual-Stream Barge-In Budget

**Type & Difficulty**: `[T4 Advanced · v3 Budget Comparison]` | **CLI Repro**: `python3 scripts/omni_lab.py run V3-E19-11 --trace` (`vol3_v3_exercises.py`; maps to `§19.1` and `§19.3`).

Compare pure `1 Hz` TDM (`1,000.0 ms` slot width) against `12.5 Hz` parallel dual-stream (`80.0 ms × 2` beats for detection plus flush) on average barge-in wait, worst-case barge-in wait, and worst-case speedup.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Under uniform arrival, pure `1 Hz` TDM averages `500.0 ms` wait and hits `1,000.0 ms` in the worst case. A `2`-beat parallel dual-stream loop responds in `160.0 ms`, delivering an exact worst-case speedup of $1{,}000.0 / 160.0 = 6.25\times$. This gap explains why `MiniCPM-o 4.5` pairs its `1 Hz` trunk with a sub-second emergency-stop fast path.

**Common Pitfall**: Equating the `1 Hz` semantic cadence with end-to-end stop latency overlooks the sub-second acoustic fast path that halts playback early.

</details>
