# Workbook: Chapter 10: End-to-End Voice Agent Engineering & Economics

🌐 [简体中文](../exercises/ex10_voice-agent-engineering.md) ｜ **English**

> This companion workbook collects all **18** zero-GPU exercises and progressive solutions (`E10-01–E10-18`) for [Chapter 10: End-to-End Voice Agent Engineering & Economics](../chapters_en/10_voice-agent-engineering.md) in Volume III alongside the main monograph.
>
> - **Back to chapter**: [Chapter 10: End-to-End Voice Agent Engineering & Economics](../chapters_en/10_voice-agent-engineering.md)
> - **Check student stubs**: `.venv/bin/python scripts/omni_lab.py check ch10`
> - **List chapter runners**: `.venv/bin/python scripts/omni_lab.py run ch10 --list`

---

### 10.6.2 18 Zero-GPU Exercises (E10-01–E10-18)

All 18 exercises run in pure NumPy without a GPU ([`latency_simulator.py`](../codes/chapters/ch12/core/latency_simulator.py), [`turn_rollback_memory.py`](../codes/chapters/ch12/core/turn_rollback_memory.py)). From the repository root, run the following commands to reproduce every number in `<0.5 s` and verify byte-exact equality of all 6 WAV demos:

```bash
.venv/bin/python -m codes.chapters.ch12.chapter12_experiments
.venv/bin/python -m codes.chapters.ch12.examples.generate_ch12_audio --check
```

The main text highlights 5 core production exercises (latency tail amplification, phantom rollback, and three-track cost / break-even); the remaining 13 tiered exercises are tucked inside the expandable drawer below.

| Four-Tier Study Track | Exercise Range | Core Engineering Objectives |
|---|---|---|
| **Tier 1 · Intuition Warm-Up** | `E10-01`, `E10-03`, `E10-06`, `E10-12` | Paradigm latency floors, speculative chunking gains, `3.4 kHz` brick wall, cascade cost shares |
| **Tier 2 · Transport & Front-End Math** | `E10-02`, `E10-04`, `E10-05`, `E10-07`, `E10-08` | Right-skewed tail amplification, WebRTC vs. TCP HoL, causal PLC, $\mu$-law companding, NLMS AEC |
| **Tier 3 · Rollback & Three-Track Billing** | `E10-09`, `E10-10`, `E10-13`–`E10-15` | Millisecond phantom rollback, async tool scheduling, three-generation crossover, H100 break-even |
| **Tier 4 ★ · Dual-Brain & QA Forensics** | `E10-11`, `E10-16`–`E10-18` | Gander `TaskLedger` fencing, sub-100 ms speculative memory, 4-tier voice QA, stereo forensics |

<a id="e10-02"></a>

#### E10-02: `[T2 Derivation · Paper + Zero-GPU Sim]` V2V Critical-Path Right-Skewed Tail Amplification & SLA Compliance

**Problem** (Pen-and-paper + zero-GPU simulation): An 8-hop typical cascade has per-hop $(f_i, m_i, \sigma_i)$ equal to $(20,10,0.25)$, $(20,20,0.30)$, $(90,70,0.35)$, $(60,75,0.35)$, $(90,100,0.40)$, $(25,30,0.30)$, $(60,60,0.35)$, and $(30,25,0.30)$ (`ms`). Using Eqs. `(10-3)`–`(10-5)`, compute the closed-form expected total latency and tail-hit probability, then run 6,000 Monte Carlo trials comparing typical cascade, 7-hop optimized cascade, and 4-hop Native S2S on `P50 / P95 / P99` and SLA pass rates.

<details><summary>Hint & Reference Solution</summary>

1. **Analytical mean & tail-hit probability**: Summing $f_i + m_i \exp(\sigma_i^2/2)$ yields $\mathbb{E}[L_{\mathrm{V2V}}] = \mathbf{810.0\ \mathrm{ms}}$ (`25.0 ms` above summed medians `785.0 ms`, matching simulated `809.5 ms`). With a 5% per-hop tail, 8-hop tail-hit probability is $1 - 0.95^8 = \mathbf{33.66\%}$, dropping to `18.55%` for 4-hop Native S2S.
2. **Quantiles across architectures**: Typical cascade gives `P50 = 802.8 ms`, **`P95 = 927.6 ms`** (`1.182×` summed medians), `P99 = 995.8 ms`, and only **`48.25%`** compliance under `<= 800 ms`. Optimized 7-hop cascade reaches `P95 = 421.4 ms`; 4-hop Native S2S reaches `P50 = 297.8 ms`, `P95 = 343.9 ms`, and **`100.0%`** compliance under `<= 500 ms`.

</details>

<a id="e10-09"></a>

#### E10-09: `[T3 Cost & Rollback · Paper]` Phantom Context from Faster-Than-Real-Time Synthesis & Millisecond Rollback

**Problem** (Pen-and-paper): A 24-word confirmation spans `110` non-space characters (`34` in the first 6 words) at `333.3 ms/word`, with one Twilio `mark` every 4 words and $\mathrm{RTF} = 0.15$. The user interrupts at $t_{\mathrm{play}} = 2{,}150.0\ \mathrm{ms}$, freezing the cursor and confirmed marks. Using Eqs. `(10-10)`–`(10-11)`, compute total duration, wall-clock synthesis time, unplayed buffer, naive phantom-word ratio, retained words under both rollback rules, and single-turn TTS waste ratio.

<details><summary>Hint & Reference Solution</summary>

Total utterance length is `7,999.2 ms`, synthesized in `1,199.9 ms`, leaving `5,849.2 ms` buffered at barge-in. At $\theta_{\mathrm{cov}} = 50\%$, word 6 ends at `1,999.8 ms` (kept) and word 7 plays `45.1% < 50%` (trimmed), retaining **`6` words** (without truncation, `18/24 = 75.0%` remain phantom words). Under Twilio `mark`, only `m0` (words 1–4, ending `1,333.2 ms`) acknowledged, retaining **`4` words**. Single-turn character waste is $(110 - 34)/34 = \mathbf{223.53\%}$.

</details>

<a id="e10-13"></a>

#### E10-13: `[T3 Cost & Rollback · Paper + Script]` Native S2S Quadratic Context Billing, Cache-Miss Spike & Dual-Layer Comparison

**Problem** (Pen-and-paper + script verification): Using `gpt-realtime-2.1` list rates (audio in/cached/out `USD 32 / USD 0.40 / USD 64` per 1M tokens; text `USD 4 / USD 0.40 / USD 24`; system prompt `1,000` tokens) and Eqs. `(10-14)`–`(10-15)`, evaluate a 5-minute standard call (`1,200` fresh input audio, `2,400` output audio, and `40` output text tokens per turn). (1) Find 10-turn cached vs. cache-miss per-minute cost and multiplier. (2) Recompute after slicing the same audio into 25 cache-miss turns. (3) Compare against `mini` cached (`USD 10 / USD 0.30 / USD 20`) and `gpt-live-1.1 / 1.2` dual-layer billing (audio front-end `USD 0.050/min` + assumed cached backend `USD 0.008/min`; `gpt-live-1.2` audiovisual front-end `USD 0.070/min`).

<details><summary>Hint & Reference Solution</summary>

1. **10-turn hit vs. miss**: Re-sent history totals `16,200` audio tokens. Cached total is `USD 0.21568` (**`USD 0.0431/min`**); cache-miss total is `USD 0.7600` (**`USD 0.1520/min`**, a **`3.52×`** jump).
2. **25-turn fragmented miss**: Re-sent history jumps to `300 × 144 = 43,200` tokens, totaling `USD 1.6840` (**`USD 0.3368/min`**, `7.81×` the 10-turn cached baseline).
3. **Economy & per-second dual-layer lines**: `mini` cached costs **`USD 0.0134/min`**; `gpt-live-1.1 / 1.2` audio-only full stack runs **`USD 0.0580/min`** (`~USD 0.0780/min` audiovisual for `gpt-live-1.2`). In the script's 10-minute 20-turn check (`1,500` initial prompt, `150` output/turn), uncached `gemini-live-1` is `USD 0.0540/min`, while `gpt-live` runs `USD 0.0563/min` with cached backend and `USD 0.0755/min` uncached.

</details>

<a id="e10-14"></a>

#### E10-14: `[T3 Cost & Rollback · Paper + Zero-GPU Sim]` Three-Generation Full-Duplex Crossover Audit — Uncached Capping, 95% Implicit Cache & Per-Second Flat Rate

**Problem** (Pen-and-paper + zero-GPU simulation): (1) Audit uncached S2S baselines (`gemini-3.8-live` / uncached `gemini-live-1` / `Nova 2.5 Sonic`, audio `USD 3 / USD 12`, text `USD 0.75 / USD 4.50`) on 30-second turns (`750` fresh input audio, `300` output audio, `80` output text tokens/turn, `1,000`-token system prompt). Compute per-minute cost for 10 turns, 40 uncapped turns, 40 turns with `25,000 → 8,000` sliding-window capping (Eq. `(10-16)`), and 10 turns with `1 FPS` low-res video (`70 tok/frame`, `USD 1.00/1M`). (2) Using the `2026-12-25` snapshot, compare `gemini-live-1` (95% implicit cache) against linear per-second endpoints (`Meta Muse USD 0.02/min`, `gpt-live-1.2 USD 0.05/0.07/min`, `Grok Voice 3.0 USD 0.08/min`, `gemini-live-duplex-1 USD 0.09/0.105/min`). Find the exact turns where uncached billing overtakes `USD 0.058/min` (`gpt-live-1.2` audio full stack) and `USD 0.09/min` (`gemini-live-duplex-1`).

<details><summary>Hint & Reference Solution</summary>

1. **Script verification (uncached & capping)**: Uncompressed per-minute closed form is `USD 0.01392 + 0.00315 × (K - 1)`. That yields **`USD 0.0423/min`** at 10 turns (`USD 0.02904/min` under tight `5,200→3,100` capping) and **`USD 0.1368/min`** at 40 turns. Enabling `25,000 → 8,000` capping cuts history from `819,000` to `527,450` tokens and reduces cost to **`USD 0.0930/min`** (**`31.98%`** saved). Adding 1 FPS video over 10 turns adds **`+USD 0.0231/min`** (`115,500` video tokens).
2. **Three-generation crossovers**: (a) Uncached billing overtakes `USD 0.058/min` at $K > 1 + (0.058 - 0.01392)/0.00315 \approx \mathbf{15}$ turns (`7.5 min`) and overtakes `USD 0.090/min` past $K > \mathbf{25.2}$ (turn 26, `13 min`). (b) With `gemini-live-1`'s **95% implicit cache**, per-turn history slope collapses to `0.00315 × 0.05 = USD 0.0001575/min`, putting 40-turn calls near `0.01392 + 39 × 0.0001575 ≈ USD 0.0201/min`—matching `Meta Muse` (`USD 0.02/min`) and eliminating long-session crossover risk.

</details>

<a id="e10-15"></a>

#### E10-15: `[T3 Cost & Rollback · Paper]` Self-Hosted H100 HBM Ceiling, Dual-Convention Break-Even & Permanent-Loss Boundary

**Problem** (Pen-and-paper): Consider an H100 80 GiB SXM at `USD 3.50/hr`, peak bandwidth `3.35 TB/s` (`65%` effective), `35%` diurnal utilization, `USD 15,000/mo` ops overhead, and `USD 0.006/min` FP8 variable cost. Using Eqs. `(10-17)`–`(10-18)`, compute three budgets: (1) single-step read floor for `13.69 GiB` (`14.7 GB` decimal) FP16 weights. (2) Pure compute rates for FP16 continuous duplex (`4.5` streams) vs. FP8 `vLLM-Omni` (`42` streams), the `50,000 min/mo` dual-GPU HA hardware floor, and why FP16 hits the permanent-loss boundary. (3) Break-even monthly volume $M^*$ under both `dual_h100_ha_floor` (`USD 5,110/mo` floor) and `h_ha_0` (zero redundancy) against `USD 0.060 / 0.035 / 0.020/min`.

<details><summary>Hint & Reference Solution</summary>

1. **Weight read & pure compute**: Weight read is $14.7 / (3.35 \times 1000 \times 0.65) \times 1000 = \mathbf{6.75\ \mathrm{ms}}$. FP16 pure compute is **`USD 0.0370/min`** (plus transport, it exceeds both `USD 0.035` and `USD 0.020/min`, hitting $c_{\mathrm{API}} \le c_{\mathrm{comp}} + c_{\mathrm{trans}}$ **permanent loss** with no finite break-even); FP8 pure compute is **`USD 0.0040/min`**; at `50,000 min/mo`, dual-GPU HA hardware alone costs `5,110 / 50,000 = USD 0.1022/min`.
2. **Dual-convention break-even volumes**:
   - **`dual_h100_ha_floor` primary** ($\lceil 20{,}110 / (c_{\mathrm{API}} - c_{\mathrm{trans}}) \rceil$): `USD 0.060/min` → **`346,915`**, `USD 0.035/min` → **`609,981`**, `USD 0.020/min` → **`1,119,197 min/mo`**;
   - **`h_ha_0` zero-redundancy** ($15{,}000 / (c_{\mathrm{API}} - 0.006)$): `USD 0.060/min` → **`278k` (`277,778`)**, `USD 0.035/min` → **`517k` (`517,241`)**, `USD 0.020/min` → **`1,071k` (`1,071,429`) `min/mo`**.

</details>

<details><summary>Extended Exercises: Remaining 13 Tiered Zero-GPU Exercises & Reference Solutions (E10-01, 03–08, 10–12, 16–18)</summary>

<a id="e10-01"></a>

#### E10-01: `[T1 Warm-Up · Paper]` Median Latency Decomposition Across Three Voice Agent Paradigms

**Problem**: Given per-hop $(f_i, m_i)$ for the 8-hop typical cascade, 7-hop optimized cascade, and 4-hop Native S2S (parameters in Chapter 10 §10.2.2 and script), use Eq. `(10-3)` to sum medians for each architecture and find the percentage reduction of Native S2S over typical cascade.

<details><summary>Reference Solution</summary>

Typical cascade **`785.0 ms`**, optimized cascade **`370.0 ms`**, Native S2S **`295.0 ms`**; relative reduction $1 - 295/785 = \mathbf{62.42\%}$.

</details>

<a id="e10-03"></a>

#### E10-03: `[T1 Warm-Up · Paper]` Speculative Pre-Generation & First-Clause Streaming Chunking Gains

**Problem**: With baseline `680 ms`, $\mathrm{TTFT} = 190\ \mathrm{ms}$, $T_{\mathrm{lead}} = 160\ \mathrm{ms}$, and $r_{\mathrm{spec}} = 0.65$, use Eq. `(10-6)` to compute expected time saved and compute multipliers at $p_{\mathrm{res}} = 10\%, 25\%$; use Eq. `(10-7)` to compare 4-word first-clause vs. 14-word full-sentence first audio ($r_{\mathrm{LLM}} = 35$, $\mathrm{TTFB} = 100\ \mathrm{ms}$, $\mathrm{RTF} = 0.15$, $r_{\mathrm{spk}} = 2.6$) and verify seamless handoff.

<details><summary>Reference Solution</summary>

At `10%` false alarm, savings are **`144.0 ms`** (`1.065×`); at `25%`, **`120.0 ms`** (`1.1625×`). Four-word chunking hits first audio at **`214.3 ms`** vs. `500.0 ms` full sentence (**`285.7 ms`** faster), and the `1,538.5 ms` playback window comfortably exceeds the `862.6 ms` needed for the remaining 10 words.

</details>

<a id="e10-04"></a>

#### E10-04: `[T2 Derivation · Zero-GPU Sim]` Packet-Loss Avalanche — WebRTC (UDP) vs. WebSocket (TCP Head-of-Line Blocking)

**Problem**: Simulate 1,500 `20 ms` frames with `40 ms` one-way delay, `8 ms` jitter, `40 ms` UDP jitter buffer, and `200 ms` initial TCP RTO; compare `P95 / P99` and playout freezes (gaps `> 50 ms`) at `2%` and `5%` loss.

<details><summary>Reference Solution</summary>

WebRTC (UDP) locks `P95` at **`80.0 ms`**. TCP jumps to `P95 = 208.0 ms` (`2.60×`) at `2%` loss, and **`P95 = 248.0 ms`** (**`3.10×`**), `P99 = 353.6 ms`, with **`61` freezes** in 30 s at `5%` loss.

</details>

<a id="e10-05"></a>

#### E10-05: `[T2 Derivation · Zero-GPU Sim]` Zero-Fill vs. Causal Linear PLC Under 5% Burst Loss on 20 ms Opus Frames

**Problem**: Apply 5% burst loss (6 frames) to 128 frames of 16 kHz synthetic speech; use Eq. `(10-8)` to compare zero-fill versus causal linear PLC on SNR, LSD, and boundary-click MSE.

<details><summary>Reference Solution</summary>

Zero-fill gives SNR `13.50 dB` and LSD `0.79 dB`; causal linear PLC raises SNR to **`14.50 dB`** (`+1.00 dB`), cuts LSD to **`0.46 dB`**, and slashes boundary-click MSE by **`75.46%`** (**`98.26%`** on companion real-speech WAV).

</details>

<a id="e10-06"></a>

#### E10-06: `[T1 Warm-Up · Zero-GPU Sim]` Voiceless Fricative Destruction Under Bluetooth HFP/SCO & PSTN 3.4 kHz Narrowband

**Problem**: Measure original `[3.8, 7.6] kHz` fricative energy share on the 16 kHz probe signal, then compare fricative retention and attenuation after 7 kHz mSBC versus `3.4 kHz` PSTN/CVSD filtering.

<details><summary>Reference Solution</summary>

Original fricative share is **`18.86%`**; 7 kHz mSBC retains **`100.0%`**; `3.4 kHz` PSTN/CVSD drops retention to **`0.0%`** (`-112.76 dB` at the $10^{-12}$ floor).

</details>

<a id="e10-07"></a>

#### E10-07: `[T2 Derivation · Paper + Zero-GPU Sim]` Dynamic Range Comparison — ITU-T G.711 $\mu$-law vs. 8-Bit Linear PCM

**Problem**: Using Eq. `(10-9)` on an 8 kHz, 440 Hz sine wave at `-6.0 dBFS` (`0.50`) and `-32.0 dBFS` (`0.025`), compare SQNR between 8-bit linear PCM and $\mu$-law ($\mu = 255$).

<details><summary>Reference Solution</summary>

At `-6 dBFS`: linear `43.60 dB` vs. $\mu$-law `38.96 dB` (`-4.64 dB`). At `-32 dBFS`: linear `18.74 dB` vs. $\mu$-law **`36.23 dB`** (a **`+17.48 dB`** net gain).

</details>

<a id="e10-08"></a>

#### E10-08: `[T2 Derivation · Zero-GPU Sim]` Chromium Bug 687574 Echo Self-Barge-In & NLMS Cold-Start Convergence

**Problem**: Over 1 s of far-end playback with `24 ms` direct echo delay, `0.40` gain, and `0.045` RMS VAD threshold, compare false-barge-in rate at `0 dB` vs. `22 dB` ERLE; run Eq. `(10-12)` (step `0.18`) on a 4 kHz, 48-tap 3-path channel comparing first vs. final `250 ms` ERLE.

<details><summary>Reference Solution</summary>

Missing reference yields **`53.19%`** false barge-in, dropping to **`0.0%`** with `22 dB` AEC3. NLMS averages `8.94 dB` over the first `250 ms` and converges to **`29.11 dB`** over the final `250 ms`.

</details>

<a id="e10-10"></a>

#### E10-10: `[T3 Cost & Rollback · Zero-GPU Sim]` Three-Policy Async Non-Blocking Tool State Machine & Timeout Fillers

**Problem**: During playback, launch `c_crm` (`0 ms`, `SILENT`, returns `450 ms`), `c_flight` (`100 ms`, `WHEN_IDLE`, returns `900 ms`), `c_fraud` (`200 ms`, `INTERRUPT`, returns `1100 ms`), and `c_slow` (`1200 ms`, `WHEN_IDLE`, timeout `1500 ms`); trace all actions through sentence end at `3000 ms`.

<details><summary>Reference Solution</summary>

At `450 ms`, `c_crm` writes silently to context; at `900 ms`, `c_flight` queues; at `1100 ms`, `c_fraud` preempts immediately; at `2800 ms`, only `c_slow` (`1600 ms >= 1500 ms`) triggers a filler; at `3000 ms`, `c_flight` flushes and speaks.

</details>

<a id="e10-11"></a>

#### E10-11: `[T4 Advanced · Paper]` Gander Cerebellum–Cerebrum Three Primitives & `TaskLedger` Generation Fencing

**Problem** (Pen-and-paper): Create `flight_search` ($g = 1$), then issue `task_send(fork)` followed by `task_send(main)`. Use §10.1.3's 4-line `TaskLedger` generation fence (`fork` callbacks pass directly; `main` callbacks pass iff $r = g$, otherwise drop) to adjudicate late main callback $r = 1$ vs. fresh $r = 2$; then use Eq. `(10-1)` to tally a 10-second trace (`listen:0, speak:8, speak:4, listen:0, interrupt:0, speak:12, listen:0, speak:6, listen:0, speak:9`) and compute $N_{\mathrm{tot}}$.

<details><summary>Reference Solution</summary>

`fork` leaves $g = 1$, while `main` bumps $g = 2$; hence $r = 1 \implies \mathcal{A} = 0$ (blocked) and $r = 2 \implies \mathcal{A} = 1$ (admitted). Across 10 chunks: 4 `listen`, 5 `speak`, 1 `interrupt`, $N_{\mathrm{tot}} = \mathbf{39}$, averaging `7.8` tokens per `speak`.

</details>

<a id="e10-12"></a>

#### E10-12: `[T1 Warm-Up · Paper]` Cascaded Voice Agent Per-Minute Cost Breakdown & High-Barge-In TTS Tax

**Problem**: On the 5-minute, 10-turn baseline (`1,000`-token system prompt, `100` increment, `50` output/turn, `40%` talking, `850 chars/min`), use Eq. `(10-13)` to compute per-minute cost for Economy WebRTC (`20%` waste) and Standard PSTN (`20%` and `35%` waste).

<details><summary>Reference Solution</summary>

Economy WebRTC totals **`USD 0.0188/min`** (TTS `64.9%`, LLM `1.62%`). Standard PSTN at `20%` waste totals **`USD 0.0357/min`** (TTS `45.7%`, LLM `1.00%`), rising to **`USD 0.0377/min`** at `35%` waste.

</details>

<a id="e10-16"></a>

#### E10-16: `[T4 Advanced · Paper + Zero-GPU Sim]` `<100 ms` Persistent Memory & Partial-STT Speculative Prefetch Hit-Rate Model

**Problem**: Given graph lookup median `155 ms` ($\sigma_{\ln} = 0.25$), `450 ms` speculative prefetch lead, and `1 ms` RAM read, use Eq. `(10-19)` to compute deterministic approximations, exact log-normal expectations, and 4,000-turn simulation results at `50%` and `85%` hit rates.

<details><summary>Reference Solution</summary>

Deterministic approximation gives **`78.0 ms`** (`50%`) and **`24.1 ms`** (`85%`). Exact log-normal means are `80.46 ms` (`51.99%` under `100 ms`) and `24.84 ms` (`85.60%`); with seed 1016 over 4,000 turns at `85%`, median is `1.0 ms`, mean **`24.2 ms`**, and compliance **`85.95%`**.

</details>

<a id="e10-17"></a>

#### E10-17: `[T4 Advanced · Paper + Zero-GPU Sim]` 4-Tier Voice QA Pyramid Coverage & Backchannel/Barge-In Confusion Matrix

**Problem** (Pen-and-paper + zero-GPU simulation): Compute cumulative 4-tier coverage, and evaluate Eq. `(10-20)` at thresholds `0.35 / 0.55 / 0.80` on 200 backchannel scores $\mathcal{N}(0.32, 0.14^2)$ and 200 barge-in scores $\mathcal{N}(0.76, 0.12^2)$.

<details><summary>Reference Solution</summary>

Coverage climbs `25.0% → 50.0% → 75.0% → 100.0%`. Threshold `0.35` incurs `45.0%` false stops, `0.80` misses `60.0%` of barge-ins, and balanced **`0.55`** holds false stops to **`5.0%`** with **`96.5%`** barge-in recall.

</details>

<a id="e10-18"></a>

#### E10-18: `[T4 Advanced · Paper + Zero-GPU Sim]` Edge Dual-Channel Stereo Forensics & Independent Energy Referee Clock

**Problem** (Pen-and-paper + zero-GPU simulation): Given a 3.0 s stereo clip (16 kHz, `10 ms` hop, `0.03` RMS threshold) with user turn 1 `[0.20, 0.90] s`, agent turn 1 `[1.46, 2.32] s`, user barge-in `[2.10, 2.75] s`, and server OTel reporting `450 ms`, use Eq. `(10-21)` to compute true V2V, server blind spot, and barge-in stop latency.

<details><summary>Reference Solution</summary>

True V2V is **`560.0 ms`**, server OTel hidden buffer blind spot is $\Delta_{\mathrm{blind}} = \mathbf{110.0\ \mathrm{ms}}$, and both true barge-in stop latency and double-talk overlap equal **`220.0 ms`**.

</details>

</details>

---

<a id="cap-10"></a>

### CAP-10: `[System Design]` End-to-End Cafe Full-Duplex Voice Agent with Playback Rollback & Idempotent MCP

> **Back to Core Theory**: Review [Chapter 10 §10.1–§10.3 Orchestration, Playback Rollback & AEC](../chapters_en/10_voice-agent-engineering.md#sec-10-1) and [§10.4 Three-Track Cost Economics](../chapters_en/10_voice-agent-engineering.md#sec-10-4) before completing the architecture trade-offs and sizing budget.

**Scenario & Hard Constraints**: Design a production full-duplex airline-rebooking Voice Agent across three client profiles: cafe Wi-Fi (`5%` packet loss), laptop speakerphone, and Bluetooth earbuds. The system must handle `2.5 s` flight-search queries and irreversible ticket-issuance writes at `100k min/mo` (`5 min` / `10 turns` per call), meeting `P95 <= 500 ms` with zero phantom confirmation codes and zero duplicate charges.

**Deliverables**:
1. **Edge Media & Orchestration**: Choose the last-mile transport protocol, orchestration stack (LiveKit, Pipecat, TEN, or Unmute), and first-audio overlap tactics (`EagerEOT` plus short first-chunk TTS). Quantify tail-latency risk for an 8-hop cascade versus optimized or native paths.
2. **Three-Way Transaction & Idempotent MCP**: Diagram the serialized `EOT -> Lock & Flush -> played_ms Commit Barrier -> Downcast Summary & KV Eviction` loop. Specify the `turn_id` / `TaskLedger` generation fence, two-tier fillers, and write-tool idempotency keys.
3. **Three-Track Cost & Breakeven Analysis**: At `100k min/mo`, compare Token + Cache, linear per-second billing, and dual-H100 HA self-hosting (cross-check [ecosystem.html Tab 2](../site_en/ecosystem.html#tab-pricing) and [HB-04 §7](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-7)), and state a clear build-vs-buy verdict.

**Two Failure Drills (Required)**:
- **Failure Drill A (Barge-In + Compaction + Stale Callback Triple Race)**: On `turn_id = 14`, the agent pre-generates a 22-char confirmation containing a 6-digit code. At `played_ms = 2,420 ms` (after character 8), the caller cuts in to reschedule while background sliding-window compaction triggers and a stale `turn_id = 14` lookup returns late. Identify both unguarded data incidents and write the step-by-step fix.
- **Failure Drill B (Speakerphone Self-Loop + Bluetooth Digit Blur)**: On laptop speakers, the agent cuts itself off mid-sentence repeatedly; on Bluetooth earbuds, *"fifteen"* and *"sixteen"* misrecognize repeatedly. Pinpoint both physical root causes and give end-to-end remediations.

<details><summary>Grading Rubric & Reference Blueprint (100-Point Rubric)</summary>

| Dimension | Points | Full-Credit Core Criteria | Major Deduction Red Lines |
|---|---:|---|---|
| **1. Transport & Tail Budget** | 20 pts | Mandate WebRTC (UDP `20 ms` Opus + PLC/DRED, alert on TURN-over-TCP fallback); quantify 8-hop $1 - 0.95^8 = 33.7\%$ tail hit and `llm_ttft` (`47%` of variance); pair read-only `EagerEOT` with 4-word first-chunk TTS | Pick WebSocket (TCP) on wireless last mile, or sum hop medians to claim `P95` compliance (`>= 10` pts off) |
| **2. Three-Way Rollback & Idempotent MCP** | 25 pts | Enforce `EOT Lock -> played_ms word truncation -> Commit Barrier -> post-barrier summary & KV eviction`; bump `turn_id` on main edits while allowing `is_fork` read-only sidecars; gate irreversible writes with approval, idempotency keys, and `0.35 s / 2.0 s` fillers | Allow write tools during speculative prefill, or summarize unplayed buffers before the Commit Barrier (`>= 15` pts off) |
| **3. Failure Drill A Triage** | 15 pts | Name both incidents: phantom confirmation code baked into permanent summary and stale `turn_id = 14` callback speaking over the new turn; specify halt-and-lock, truncate from char 9 onward, and bump `turn_id` to `15` to drop stale packets | Omit the compaction write lock, or flush only client playback without trimming server history (`>= 8` pts off) |
| **4. Failure Drill B Triage** | 15 pts | Pinpoint Chromium Bug 687574 (`AudioWorklet` wired straight to `destination` severs AEC3; route via native WebRTC tracks or `MediaStreamAudioDestinationNode` to an unmuted `<audio>` element) and Bluetooth HFP CVSD `3.4 kHz` fricative wall (negotiate LC3-SWB + RFC 4733 DTMF / explicit digit readback) | Suggest raising VAD thresholds to hide echo loops, or using backend super-resolution to hallucinate lost fricatives (`>= 8` pts off) |
| **5. Three-Track Ledger & QA Loop** | 25 pts | Show `100k min/mo` sits far below the dual-H100 HA breakeven (`~350k–670k+ min/mo`) and reject early self-hosting; freeze static system prefixes against `3.5×` cache-bust spikes; wire 4-tier voice QA and edge stereo forensics ([HB-07 Workshop 1](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md#ws-01)) | Use bare hourly GPU rent to recommend immediate FP16 self-hosting, or omit dual-channel stereo forensics (`>= 12` pts off) |

</details>

---

> **If You Remember Only 3 Things & Next Chapter Navigation**
>
> 1. **Last-Mile Transport & Multi-Hop Tails Dominate Perceived Responsiveness**: Run wireless last-mile audio over WebRTC (UDP + Opus PLC/DRED) to avoid TCP head-of-line blocking; right-skewed 8-hop cascades inflate `P95/P99` tails sharply, so verify live latency with edge dual-channel stereo recordings rather than server-only logs.
> 2. **Played-ms Rollback, Generation Fences & Client AEC Are Non-Negotiable**: Faster-than-real-time synthesis requires trimming unheard phantom words by client playback clocks; asynchronous tool queries need two-tier fillers and `TaskLedger` generation fences; browser speakerphones must avoid Chromium Bug 687574 to keep `ERLE >= 25 dB`.
> 3. **Close the Three-Track Cost Ledger Before Self-Hosting**: Cascade bills concentrate in TTS and telephony relays, token-billed stacks spike `3.52×` whenever dynamic prefixes bust prompt caches, and dual-H100 HA self-hosting only pays off once FP8 decoupling reaches ~42 streams and volume crosses `347k–1,119k min/mo`.
>
> **Next Chapter Navigation (Major Inflection: Perimeter Engineering Hits Ceiling → Building the Foundation Model)**: Part III (Chapters 9–10) pushes transport, client recovery, and unit economics around off-the-shelf models to their physical ceiling. To push latency, paralinguistic naturalness, and unit cost further, open the hood in Part IV ("Data Engineering, Pretraining & Alignment") with **[Chapter 11: Audio Data Engineering, Dataset Curation, and Multimodal Pretraining](../chapters_en/11_data-engineering-and-multimodal-pretraining.md)**.

---
