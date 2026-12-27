# Workbook: Chapter 9: Full-Duplex Dialogue, Turn-Taking & Interruption

🌐 [简体中文](../exercises/ex09_full-duplex-dialogue.md) ｜ **English**

> This companion workbook collects all **18** zero-GPU exercises and progressive solutions (`E09-01–E09-18`) for [Chapter 9: Full-Duplex Dialogue, Turn-Taking & Interruption](../chapters_en/09_full-duplex-dialogue.md) in Volume III alongside the main monograph.
>
> - **Back to chapter**: [Chapter 9: Full-Duplex Dialogue, Turn-Taking & Interruption](../chapters_en/09_full-duplex-dialogue.md)
> - **Check student stubs**: `.venv/bin/python scripts/omni_lab.py check ch09`
> - **List chapter runners**: `.venv/bin/python scripts/omni_lab.py run ch09 --list`

---

### 9.5.3 Eighteen Zero-GPU Exercises (E09-01 to E09-18)

All 18 chapter exercises run in pure NumPy on CPU via [`duplex_state_machine.py`](../codes/chapters/ch11/core/duplex_state_machine.py) and [`vad_eot_hangover.py`](../codes/chapters/ch11/core/vad_eot_hangover.py). From the repository root, verify every numerical answer and all 10 stereo audio clips in under `0.5 s`:

```bash
.venv/bin/python -m codes.chapters.ch11.chapter11_experiments
.venv/bin/python -m codes.chapters.ch11.examples.generate_ch11_audio --check
```

The main text presents **5 core mandatory exercises** covering the hangover tax, speculative pre-generation, the five-state FSM, AEC rescue, and phantom-context rollback (`E09-04`, `E09-07`, and `E09-08` embed self-contained physical equations so you do not need Chapter 10 first). The remaining **13 extended and advanced exercises** sit in the collapsible drawer below:

| Four-Tier Study Path | Exercise Distribution | Core Skill Focus |
|---|---|---|
| **Tier 1 · Intuition Warm-Up** | `E09-02`, `E09-04` (main); `E09-01`, `E09-09` (extended) | 200 ms TRP cadence, VAD hangover tax, speculative EOT, L0–L2 latency floors |
| **Tier 2 · Core Gating** | `E09-05`, `E09-08` (main); `E09-03`, `E09-06` (extended) | Five-state FSM, phantom truncation, adaptive EOT, four-way overlap gating |
| **Tier 3 · Architecture Simulation** | `E09-07` (main); `E09-10`, `E09-13`–`E09-16` (extended) | NLMS AEC (`~30 dB` ERLE), Moshi, TDM, SyncLLM, and FDB frontier |
| **Tier 4 ★ · Frontier & Licensing** | `E09-11`, `E09-12`, `E09-17`, `E09-18` (extended) | KV pinning & `440 Hz` sentinel, CTMC matrix exponential, 256-state VAP, licensing |

<a id="e09-02"></a>

#### E09-02: `[Core · Pen-and-Paper + Zero-GPU]` Acoustic VAD Schmitt Hysteresis & Hangover Latency Tax

A `61`-frame speech probability trace (frame hop $H_{\mathrm{ms}} = 20\ \mathrm{ms}$) contains valid speech, an `80 ms` (4-frame) plosive closure drop, resumed speech, a `240 ms` (12-frame) mid-sentence hesitation, closing speech, and `300 ms` final silence. Run `vad_hysteresis_hangover` (high threshold `0.65`, low threshold `0.35`, onset `2` frames) for $N_{\mathrm{hang}} \in \{1, 5, 13\}$, count triggered endpoints, and compute the hangover tax via Eq. (9-6).

<details>
<summary>Hint / Key Step / Final Answer</summary>

- **Hint**: Hangover frames must **strictly exceed** gap length so the countdown never hits zero mid-gap (plosive spans 4 frames; hesitation spans 12 frames).
- **Final Answer**: (1) $N_{\mathrm{hang}} = 1 \implies \Delta_{\mathrm{hang}} = \mathbf{20.0\ \mathrm{ms}}$, splitting into **`3`** fragments; (2) $N_{\mathrm{hang}} = 5 \implies \mathbf{100.0\ \mathrm{ms}}$, bridging the plosive yet still splitting into **`2`** segments at hesitation; (3) $N_{\mathrm{hang}} = 13 \implies \mathbf{260.0\ \mathrm{ms}}$, yielding **`1`** intact utterance at a fixed `260.0 ms` end-of-turn tax (a common mistake is picking $N_{\mathrm{hang}}=12$, which hits `0` on the 12th silent frame and still misfires).

</details>

<a id="e09-04"></a>

#### E09-04: `[Core · Pen-and-Paper]` Speculative Pre-Generation (`EagerEndOfTurn`) Latency Savings & Compute Ledger

A streaming EOT detector launches speculative LLM generation $\Delta_{\mathrm{eager}} = 180.0\ \mathrm{ms}$ before final confirmation, with LLM time-to-first-token $T_{\mathrm{TTFT}} = 200.0\ \mathrm{ms}$. If the user continues speaking, $N_{\mathrm{spec}} = 12$ speculative tokens are discarded (out of a regular $N_{\mathrm{turn}} = 60$-token reply). Using these two self-contained formulas (full server analysis in Chapter 10 §10.2.3):

- Expected latency saved: $\mathbb{E}[\Delta T_{\mathrm{save}}] = p_{\mathrm{hit}}\min\!\big(\Delta_{\mathrm{eager}},\, T_{\mathrm{TTFT}}\big)$;
- Expected wasted compute share: $W_{\mathrm{spec}} = (1 - p_{\mathrm{hit}})\cdot (N_{\mathrm{spec}} / N_{\mathrm{turn}})$.

Compute both quantities at hit rates $p_{\mathrm{hit}} = 0.78$ and $p_{\mathrm{hit}} = 0.50$.

<details>
<summary>Hint / Key Step / Final Answer</summary>

- **Key Step**: Single-hit hidden latency caps at $\min(180.0, 200.0) = 180.0\ \mathrm{ms}$; single-miss discard fraction is $12/60 = 20.0\%$.
- **Final Answer**: At $p_{\mathrm{hit}} = 0.78$, savings reach **`140.4 ms`** (over `140 ms` perceived speedup) for just **`4.4%`** wasted compute; at $p_{\mathrm{hit}} = 0.50$, savings drop to **`90.0 ms`** with **`10.0%`** waste. A common trap when $\Delta_{\mathrm{eager}} > T_{\mathrm{TTFT}}$ is forgetting the $\min$ cap and overstating savings.

</details>

<a id="e09-05"></a>

#### E09-05: `[Core · Pen-and-Paper + Zero-GPU]` Lu et al. Five-State Full-Duplex FSM vs. Naive Two-State VAD

Run `run_duplex_fsm_trace` over `22` ticks ($t = 0\dots 21$, `80 ms`/frame) containing a `320 ms` hesitation ($p_{\mathrm{eot}} = 0.20$), complete turn handoff ($p_{\mathrm{eot}} = 0.88$), a `240 ms` soft backchannel during playback ($p^{\mathrm{int}} = 0.18$), and sustained firm barge-in ($p^{\mathrm{int}} = 0.85$, confirmation $K_{\mathrm{int}} = 2$). Compare errors between the Eqs. (9-3)–(9-4) five-state FSM and a naive two-state VAD.

<details>
<summary>Hint / Key Step / Final Answer</summary>

- **Final Answer**: The five-state FSM exercises `IDLE / LISTEN / WAIT / SPEAK / DUAL`, achieving **`0` hesitation cut-ins** ($c^{\mathrm{wait}}=4 < 8$), **`1` uninterrupted backchannel pass-through** ($c^{\mathrm{ov}}=3 \le 6,\ c^{\mathrm{int}}=0$), and **`1` decisive yield + rollback** at $t=20$ ($c^{\mathrm{int}}=2$). The naive 2-state VAD commits **`2` hesitation cut-in frames** and **`1` false backchannel halt**. Dropping `bargein_confirm_frames` to `1` saves `80 ms` but exposes playback to single-frame noise false halts.

</details>

<a id="e09-07"></a>

#### E09-07: `[Core · Zero-GPU Simulation]` Loudspeaker Echo Self-Interruption Loop & NLMS AEC Rescue

On a `16 kHz`, `1.60 s` multipath room model (seed `907`, direct delay `18` samples, gain `0.42`, plus two reflections; far-end speech `[0.05, 1.55] s`, near-end true barge-in at `1.05 s`), run `simulate_echo_self_interruption` with a `48`-tap DTD-frozen NLMS canceller ($\mu_{\mathrm{step}} = 0.60,\ \varepsilon = 10^{-4}$). Using these two self-contained formulas (client cold-start analysis in Chapter 10 §10.3.3):

- Residual and NLMS update: $e[n] = d[n] - \mathbf{w}^\top[n]\mathbf{x}[n]$, $\mathbf{w}[n+1] = \mathbf{w}[n] + \frac{\mu_{\mathrm{step}}}{\|\mathbf{x}[n]\|_2^2 + \varepsilon} e[n]\mathbf{x}[n]$ (freeze $\mathbf{w}$ under double-talk);
- Pure-echo attenuation: $\mathrm{ERLE} = 10\log_{10}\!\big(\mathbb{E}[d^2[n]] / \mathbb{E}[e^2[n]]\big)$;
- Symbols: $d[n]$ is near-end microphone sample, $\mathbf{x}[n]\in\mathbb{R}^L$ is far-end reference vector ($L=48$ taps), $\mathbf{w}[n]\in\mathbb{R}^L$ is adaptive filter weight vector, and $e[n]$ is residual output.

Compare false self-interruption frames across pure echo `[0.35, 1.00] s`, ERLE, and retained true barge-in frames (`20 ms` hop, VAD threshold `0.60`) with AEC off vs. on.

<details>
<summary>Hint / Key Step / Final Answer</summary>

- **Hint**: The filter must converge fast during pure echo, then freeze immediately via DTD at `1.05 s` so near-end user speech is not cancelled as error.
- **Final Answer**: Without AEC, pure echo triggers **`32` false self-interruption frames**. With DTD-NLMS AEC enabled, pure echo reaches **`27.76 dB` ERLE**, false self-interruptions drop to **`0` frames**, and **`15` true barge-in frames** are preserved cleanly across `[1.09, 1.42] s`.

</details>

<a id="e09-08"></a>

#### E09-08: `[Core · Pen-and-Paper]` Faster-Than-Real-Time Phantom Context & Played-Time Rollback

Streaming TTS at $\mathrm{RTF} = 0.15$ synthesizes an `18`-word English reply lasting $T_{\mathrm{audio}} = 8{,}000.0\ \mathrm{ms}$; the first `5` words finish by `1,980 ms`, while word `6` has midpoint `2,090 ms`. The user interrupts at $t_{\mathrm{barge}} = 2{,}000.0\ \mathrm{ms}$ with queue flush latency $t_{\mathrm{flush}} = 80.0\ \mathrm{ms}$. Using these two self-contained rules (client protocol details in [Chapter 10 §10.3.2](../chapters_en/10_voice-agent-engineering.md#sec-10-3-2)):

- Synthesis wall time and actual playback cutoff: $T_{\mathrm{wall}} = T_{\mathrm{audio}} \cdot \mathrm{RTF}$, $t_{\mathrm{end}} = t_{\mathrm{barge}} + t_{\mathrm{flush}}$;
- Word-midpoint heard rule: keep word span $[t_m^{\mathrm{start}}, t_m^{\mathrm{end}}]$ if $\frac{1}{2}(t_m^{\mathrm{start}} + t_m^{\mathrm{end}}) \le t_{\mathrm{end}}$, otherwise prune as phantom context.

Compute wall time, cutoff $t_{\mathrm{end}}$, retained words, pruned phantom words, and prevented pollution share.

<details>
<summary>Hint / Key Step / Final Answer</summary>

- **Final Answer**: Synthesis finishes in $T_{\mathrm{wall}} = 8{,}000.0 \times 0.15 = \mathbf{1{,}200.0\ \mathrm{ms}}$ (`800 ms` before the user even interrupts); actual cutoff is $t_{\mathrm{end}} = 2{,}000.0 + 80.0 = \mathbf{2{,}080.0\ \mathrm{ms}}$. The first **`5` words** survive, while **`13` unheard phantom words** from word `6` (`2,090 > 2,080 ms`) onward are pruned, preventing $13/18 = \mathbf{72.22\%}$ history pollution.

</details>

<details>
<summary>Extended Exercises (13): TRP, EOT, Overlap, Architectures & Theory (E09-01/03/06/09–18)</summary>

<a id="e09-01"></a>

#### E09-01: `[Warm-Up · Pen-and-Paper + Zero-GPU]` Human TRP Gap Distribution & Levinson Paradox

Run `simulate_human_trp_gap_stats` on $N = 2{,}000$ simulated turns (seed `901`, `25 ms` bins) to report mode, median, negative-overlap share, and $[0, 400]\ \mathrm{ms}$ share; apply Eqs. (9-1)–(9-2) for $T_{\mathrm{plan}}=600.0\ \mathrm{ms},\ T_{\mathrm{init}}=0,\ \Delta_{\mathrm{TRP}}=200.0\ \mathrm{ms}$.

- **Reference Answer**: Mode **`212.5 ms`**, median **`190.5 ms`**, `0–400 ms` share **`77.0%`** (`0.7700`), negative-offset overlap **`12.95%`** (`0.1295`); anticipatory lead $T_{\mathrm{lead}} = 600.0 - 200.0 = \mathbf{400.0\ \mathrm{ms}}$ (**`66.67%`** of planning time, rising to `75%` if $T_{\mathrm{plan}}$ grows to `800 ms`).

<a id="e09-03"></a>

#### E09-03: `[Core · Pen-and-Paper + Zero-GPU]` Fixed Acoustic Silence Timer vs. Semantic/Prosodic Adaptive EOT

Using Eq. (9-7) with $\tau_{\min}=180\ \mathrm{ms},\ \tau_{\max}=1{,}200\ \mathrm{ms},\ \gamma=1.5,\ p_{\mathrm{eot}}=0.65 p_{\mathrm{sem}}+0.35 p_{\mathrm{pros}}$, compute timeouts and triggers for a complete question (`0.90, 0.85`, silence `320 ms`) and hesitation (`0.15, 0.20`, silence `420 ms`), then run `evaluate_vad_vs_eot_roc` over $N=400$ samples (seed `903`).

- **Reference Answer**: Complete question $p_{\mathrm{eot}}=0.8825 \implies \tau_{\mathrm{end}}=\mathbf{221.08\ \mathrm{ms}}$ (`320 >= 221.08` triggers); hesitation $p_{\mathrm{eot}}=0.1675 \implies \tau_{\mathrm{end}}=\mathbf{954.78\ \mathrm{ms}}$ (`420 < 954.78` holds). Over `400` samples, fixed `400 ms` timing scores `AUC = 0.5895` with **`59.5%`** false cutoffs; adaptive EOT hits **`AUC = 0.9918`** and **`3.0%`** false cutoffs, averaging **`269.69 ms`** across all `200` complete turns (**`261.19 ms`** on `182` triggered turns).

<a id="e09-06"></a>

#### E09-06: `[Core · Pen-and-Paper]` Joint Classification of Four Overlap Events During Playback

Apply Eq. (9-5) (cutoff `0.55`, pre-gates $\eta_{\mathrm{harm}} < 0.35 \to 0.05$, $\mathrm{SNR} < 3.0\ \mathrm{dB} \to 0.15$) to four events: (1) soft backchannel (`280 ms, 7.0, 0.92, 14.0 dB, 0.80`); (2) firm barge-in (`520 ms, 18.0, 0.05, 16.0 dB, 0.82`); (3) far-field side-talk (`900 ms, 1.2 dB, 0.72`); (4) cough (`190 ms, 22.0, 15.0 dB, 0.18`).

- **Reference Answer**: (1) **`0.0801`** (backchannel, stay in `DUAL`); (2) **`0.8554`** (true barge-in, yield and rollback); (3) **`0.15`** (SNR-gated side-talk, ignore); (4) **`0.05`** (harmonicity-gated transient, ignore).

<a id="e09-09"></a>

#### E09-09: `[Warm-Up · Pen-and-Paper]` End-to-End Latency Floor Ledger Across L0 to L2 Architectures

Sum and compare: (1) typical L0 (`20+35+180+140+180+60+120+50`); (2) speculative L0 (`20+25+90+60+95+30+65+40`); (3) L1 sidecar (`80+120+110+60`); (4) L2 Moshi (`12.5 Hz`, $\Delta_a=1$, plus `40.0 ms` overhead). Compute each floor and the typical-L0-to-L2 budget ratio.

- **Reference Answer**: Typical L0 **`785.0 ms`**, speculative L0 **`425.0 ms`**, L1 **`370.0 ms`**, L2 Moshi theoretical **`160.0 ms`** / budgeted **`200.0 ms`**; budget speedup ratio $785.0 / 200.0 = \mathbf{3.925\times}$.

<a id="e09-10"></a>

#### E09-10: `[Lab · Pen-and-Paper + Zero-GPU]` Moshi 12.5 Hz Dual-Stream Delay & Chain Factorization

For Moshi (`12.5 Hz`, `8` codebooks/channel, `2,048` vocab), apply Eqs. (9-11)–(9-14) to compute theoretical latency for $\Delta_a\in\{1,2\}$, single-channel bitrate, total stream count, and chain residual via `moshi_rq_step_probabilities` (seed `910`).

- **Reference Answer**: $\Delta_a=1 \Rightarrow \mathbf{160.0\ \mathrm{ms}}$, $\Delta_a=2 \Rightarrow \mathbf{240.0\ \mathrm{ms}}$; per-channel bitrate **`1,100 bps`** (`1.1 kbps`), **`17`** total concurrent streams; text log-prob `-5.86064941` plus 8 codebooks `-21.88616320` equals `-27.74681261` with exact **`0.0`** residual.

<a id="e09-11"></a>

#### E09-11: `[Challenge ★ · Zero-GPU]` PersonaPlex Permanent KV Pinning vs. FIFO Sliding-Window Eviction

With $W=64,\ S_p=16,\ d_h=32$ (seed `911`, `personaplex_kv_pinning_attention`), compare prompt attention mass and persona cosine at $t\in\{24, 63, 80, 239\}$ under §9.3.3's PersonaPlex KV-pinning vs. sliding-window FIFO attention rules.

- **Reference Answer**: In-window $t=24, 63$ match (`0.718616 / 0.302610` attention, `0.978935 / 0.870378` cosine). Past eviction ($t=80, 239$), FIFO drops to **`0.0`** attention and **`-0.121553` / `0.014141`** cosine, while KV pinning holds **`0.323659` / `0.271385`** and **`0.865233` / `0.877110`** cosine (step `64` leaves 15 slots, step `79` evicts all; pinning 56 slots leaves only 8 dialogue slots).

<a id="e09-12"></a>

#### E09-12: `[Challenge ★ · Zero-GPU]` PersonaPlex 440 Hz Pure-Sine User Sentinel Spectral Separation

Run `personaplex_440hz_sentinel_separation` at `16 kHz`, `0.32 s` (seed `912`) and evaluate §9.3.3's `440 Hz` prefill-sentinel metrics—narrowband energy concentration $C_{440}$, spectral flatness $\mathrm{SF}$, and pedagogical gate cut-in probability ($z=1.8-4\min(r/0.15,1)-5.2C_{440}$)—across `440 Hz` pure sine, Gaussian noise ($\sigma=0.003$), and `130 Hz` harmonic speech.

- **Reference Answer**: `440 Hz` sentinel gives $C_{440}=\mathbf{0.999999},\ \mathrm{SF}=\mathbf{0.000000}$, prob **`0.000611`**; noise gives $C_{440}=0.003730,\ \mathrm{SF}=0.574560$, prob **`0.845765`**; harmonic speech gives $C_{440}=0.000272,\ \mathrm{SF}=0.033996$. Note that amplitude and spectrum vary together, so frequency alone does not account for the full shift.

<a id="e09-13"></a>

#### E09-13: `[Core · Pen-and-Paper]` MiniCPM-o 4.5 Omni-Flow 1 Hz Proactive TDM Token Ledger

Under Eq. (9-19), each `1.0 s` perception packet takes `64+10+2=76` tokens plus `1` gate; `SPEAK` adds `5` text tokens and `25` async FSQ tokens. Tally `[LISTEN, LISTEN, SPEAK, SPEAK, LISTEN, SPEAK]` over 6 seconds plus `50%` duty-cycle growth per minute.

- **Reference Answer**: `LISTEN` takes `77` and `SPEAK` takes `82` KV tokens; 6 seconds total **`477` KV tokens** and **`75` FSQ tokens**; `50%` duty cycle averages `79.5 tok/s`, or **`4,770.0` tokens/min**.

<a id="e09-14"></a>

#### E09-14: `[Core · Pen-and-Paper]` SyncLLM Synchronous Chunk Lookahead & WAN RTT Absorption Bound

With $T_c=200.0\ \mathrm{ms}$ and $T_{\mathrm{infer}}=45.0\ \mathrm{ms}$, evaluate Eq. (9-20) $\mathrm{RTT}_{\max}$ and underrun duration at `420 ms` cross-oceanic RTT for $L_a\in\{1, 2\}$.

- **Reference Answer**: $L_a=1 \implies \mathrm{RTT}_{\max}=\mathbf{310.0\ \mathrm{ms}}$ with **`55.0 ms`** underrun at `420 ms`; $L_a=2 \implies \mathrm{RTT}_{\max}=\mathbf{710.0\ \mathrm{ms}}$ with **`0.0 ms`** underrun.

<a id="e09-15"></a>

#### E09-15: `[Core · Pen-and-Paper + Zero-GPU]` Freeze-Omni L1 Zero-Gradient Head & VoiceChat Parallel Filler Savings

Run `freeze_omni_l1_gate` to verify three-state labels and backbone gradient norm; apply Eq. (9-21) with $T_{\mathrm{tool}}=1{,}400.0\ \mathrm{ms},\ T_{\mathrm{TTFP}}=180.0\ \mathrm{ms},\ T_{\mathrm{hold}}=1{,}100.0\ \mathrm{ms}$ to compare serial vs. parallel dead air.

- **Reference Answer**: Freeze-Omni emits `CONTINUE_LISTEN / START_SPEAK / STOP_SPEAK_BARGEIN` with exact **`0.0`** backbone gradient norm; serial dead air **`1,580.0 ms`** drops to **`480.0 ms`** in parallel, saving `1,100.0 ms` (**`69.62%`** reduction).

<a id="e09-16"></a>

#### E09-16: `[Core · Pen-and-Paper + Zero-GPU]` Full-Duplex-Bench Metric Audit & Pareto Frontier Extraction

Two-step audit: (1) run `compute_fdb_metrics` on a 10-turn toy log with `2/10` pause takeovers, `1/10` BC takeover, histograms $P=(0.10,0.35,0.35,0.15,0.05)$ vs. $Q=(0.12,0.38,0.30,0.14,0.06)$, `9/10` smooth turns `@ 0.2022 s`, `10/10` interruptions `@ 0.37 s`, and `9/10` v1.5 resumptions; (2) extract the `(Pause TOR, smooth latency)` Pareto frontier across Figure 49's five points (PersonaPlex experimental `0.584, 0.070 s`).

- **Reference Answer**: (1) `Pause TOR = 0.20`, `BC TOR = 0.10`, `BC JSD = 0.0029` (`0.0` for identical distributions), `Smooth TOR = 0.90` (`0.2022 s`), `Interrupt TOR = 1.00` (`0.3700 s`), resumption `90.0%`; (2) non-dominated frontier comprises **`PersonaPlex-7B`** and **`NemotronLabs-VoiceChat-11B`** (swapping release `0.358, 0.170 s` keeps both on the frontier at `170 ms` latency).

<a id="e09-17"></a>

#### E09-17: `[Challenge ★ · Pen-and-Paper + Zero-GPU]` Four-State CTMC Turn-Hazard Evolution

Under §9.4's four-state CTMC turn-hazard model (mean sojourn $1/\lambda_i$, competing-risk jump share $q_{ij}/\lambda_i$, and $\dot{\mathbf{p}}=\mathbf{p}\mathbf{Q}$) with exit rates `4.5, 2.0, 2.2, 5.0 s^-1` (silence-to-system `3.0`, overlap-to-user `2.8`) and $\mathbf{p}(0)=(1,0,0,0)$, compute sojourn times and competing risks by hand, then verify $t\in\{0.10, 0.20, 0.50, 2.00\}\ \mathrm{s}$ via `ctmc_turn_hazard_evolution`.

- **Reference Answer**: Sojourns **`0.222222 / 0.500000 / 0.454545 / 0.200000 s`**; competing risks: system takeover **`0.666667`**, user barge-in win **`0.560000`** (`100 ms` first-jump to system `0.241581` vs. point occupancy `0.218172`). Trajectory: `0.10 s` `[0.660697, 0.110862, 0.218172, 0.010270]`, `0.20 s` `[0.472378, 0.171111, 0.327806, 0.028706]`, `0.50 s` `[0.273903, 0.241990, 0.414568, 0.069540]`, `2.00 s` `[0.229548, 0.290836, 0.393325, 0.086290]`; probability conservation holds to machine precision, ODE residual `1.45e-9`.

<a id="e09-18"></a>

#### E09-18: `[Challenge ★ · Zero-GPU + Compliance]` VAP 256-State Conservation & Commercial License Screening

(1) Run `vap_projection_probabilities` (applying §9.4's 256-state VAP softmax projection to logits $1.1 S_{\mathrm{sys}} - 1.2 S_{\mathrm{usr}}$ and the mirrored case to aggregate Shift/Hold probabilities); (2) screen 6 components (`Silero-VAD`, `TEN-VAD`, `LiveKit-Turn-Detector`, `Smart-Turn-v3`, `PersonaPlex-7B`, `MiniCPM-o-4.5`) for commercial deployment free of anti-compete and platform lock-in.

- **Reference Answer**: (1) Exact sum **`1.000000`**; TRP scene yields $P_{\mathrm{shift}}=\mathbf{0.907412}$, $P_{\mathrm{hold}}=0.057039$ (tie `0.035549`), mirroring cleanly in the hold scene; (2) excluding non-OSI anti-compete `TEN-VAD` and platform-locked `LiveKit-Turn-Detector` leaves 4 compliant picks: **`Silero-VAD`**, **`Smart-Turn-v3`**, **`PersonaPlex-7B`**, and **`MiniCPM-o-4.5`** (see also `FireRedVAD` and `OpenMDW v1.1` / `FACL` boundaries in §9.5.2).

</details>

---

## System Design Capstone (CAP-09)

<a id="cap-09"></a>

#### CAP-09 `[T5 · System Design Capstone]`: `200 ms`-Class Full-Duplex Speakerphone Architecture & Barge-In / Echo Closed-Loop Design

> **Back to Core Theory**: Review [Chapter 9 §9.2 Adaptive EOT & Front-End Defenses](../chapters_en/09_full-duplex-dialogue.md#sec-9-2) and [§9.3 Full-Duplex Neural Architectures](../chapters_en/09_full-duplex-dialogue.md#sec-9-3) before completing the architecture trade-offs and sizing budget.

**Production Scenario & Hard Constraints**: You are architecting a commercial voice assistant for hands-free speakerphone flight rebooking with live order queries. Core acceptance anchors on three repository stereo clips: echo isolation ([`duplex_echo_self_interrupt_stereo.wav`](../assets/audio/v2/scenes/duplex_echo_self_interrupt_stereo.wav)), backchannel hold ([`duplex_backchannel_hold_stereo.wav`](../assets/audio/v2/scenes/duplex_backchannel_hold_stereo.wav)), and firm barge-in yield ([`duplex_bargein_yield_stereo.wav`](../assets/audio/v2/scenes/duplex_bargein_yield_stereo.wav)). Five hard constraints apply:

- **Echo immunity**: `0` self-interruptions under `-8 dB / +45 ms` speaker leakage.
- **Pause & stutter restraint**: `< 5%` premature takeover rate across mid-sentence pauses and `1.5 s` stuttering silent blocks, while fluent turn handoffs stay near `200 ms`.
- **WAN & tool smoothness**: stutter-free calls under `RTT = 320 ms` and `T_tool = 1,400 ms` backend queries.
- **Dual-tier selection**: cover both a **cloud voice-only phone tier** and a **`16 GiB` edge audiovisual tier**.
- **License hygiene**: pass **four-layer commercial licensing** across the full stack (see [HB-06 §3.3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3-3) and [Ecosystem Dashboard · License Matrix](../site_en/ecosystem.html#tab-license)).

**Complete the following four system design deliverables in order**:

1. **End-to-End Block Diagram & Three-Bus Loop**: Draw the full `16/24 kHz` mic-to-speaker pipeline separating solid data paths (with frame rates `Hz` and tensor shapes), red emergency stop buses (`Cancel/Flush` / sub-chunk `<|interrupt|>` / played-ms rollback), and green control-reference buses (hardware `AEC Ref`, `Self-Listening`, KV Pinning, or `AdaptDuplex` bias). Justify both tiers by comparing `Moshi / PersonaPlex-7B`, `Freeze-Omni`, `MiniCPM-o 4.5`, `SyncLLM`, and `VoiceChat`.
2. **Latency, KV & WAN Quantitative Ledger**: Using Eqs. `(9-14)`, `(9-19)`, `(9-20)`, and `(9-21)`, compute: (a) the `12.5 Hz` dual-stream latency floor at $\Delta_a=1$; (b) `MiniCPM-o 4.5` backbone KV growth per minute at `50%` speaking duty cycle; (c) minimum SyncLLM lookahead $L_a$ to survive `RTT = 320 ms` at $T_c=200\ \mathrm{ms},\ T_{\mathrm{infer}}=45\ \mathrm{ms}$; and (d) dead-air reduction from parallel fillers ($T_{\mathrm{TTFP}}=180\ \mathrm{ms},\ T_{\mathrm{hold}}=1{,}100\ \mathrm{ms}$) versus serial lookup.
3. **Two Fault-Injection Drills**:
   - **Fault A (Speaker Leakage + Unrolled Phantom Context)**: The client mistakenly places a plain denoiser (DeepFilterNet) in place of hardware AEC on speakerphone, while TTS pre-synthesizes `8.0 s` at `RTF = 0.15` and the caller barges in at `2.0 s` (`t_flush = 80 ms`) with no rollback or Self-Listening. Quantify echo self-interruption and phantom context pollution (`E09-07`, `E09-08`), and design the hardware-boundary AEC + played-ms rollback / `Self-Listening` fix.
   - **Fault B (Long-Call Persona Eviction + Stale Parallel Tool Receipt)**: A dual-stream window $W = 2{,}048$ with $S_p = 300$ prompt slots omits KV Pinning past `164 s`; simultaneously, while the background tool queries *"tomorrow's flight,"* the caller interrupts mid-filler with *"Wait, make it Wednesday!"* Explain both concurrent failures and specify the `KV Pinning + external state store + generation-tagged receipt check` triple guard.
4. **Four-Layer Commercial License Traffic-Light Audit**: Classify `Silero VAD`, `FireRedVAD`, `TEN VAD`, `Smart-Turn v3`, `LiveKit Turn Detector`, `Fish ATD`, `MiniCPM-o 4.5`, `PersonaPlex-7B`, and `VoiceChat (11B)` into ship-ready versus legal-review/avoid tiers with exact license reasons.

<details>
<summary>100-Point Self-Grading Rubric & Reference Architecture Key</summary>

| Grading Dimension | Max | Key Criteria (Self-Check Item by Item) |
|---|---:|---|
| **1. Closed-Loop Architecture & Dual-Tier Selection** | **25 pts** | Closes `AEC3/NLMS(+DTLN-aec)` → Schmitt VAD → dual EOT/VAP + `2 s` stutter hold → five-state FSM / native duplex core → red `Cancel/Flush` and green `AEC Ref / Self-Listening` feedback (15 pts); selects `PersonaPlex-7B-v1` (`170 ms`, `4.29` semantics, KV Pinning) + parallel tool track for cloud phone tier and `MiniCPM-o 4.5` (9B `Apache-2.0`, `1 Hz` 76-tok TDM + sub-chunk interrupt; source in [HB-04 §2](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-2)) for `16 GiB` edge audiovisual tier (10 pts). |
| **2. Four Quantitative Ledger Calculations** | **25 pts** | Moshi $\Delta_a=1$ floor `(1+1)/12.5 = 160 ms` (6 pts); MiniCPM-o 4.5 `50%` duty cycle averages `79.5 tok/s` = **`4,770 tok/min`** (6 pts); `L_a=1` caps at `310 ms < 320 ms`, requiring **`L_a = 2`** (`710 ms` ceiling, `+200 ms` barge-in lag trade-off) (7 pts); parallel filler cuts serial dead air from `1,580 ms` to **`480 ms`** (`69.6%` cut) (6 pts). |
| **3. Fault Injection A / B Closed-Loop Fixes** | **30 pts** | **Fault A** (15 pts): notes plain denoisers lack a speaker reference and cannot replace hardware-boundary AEC (require DTD-NLMS/AEC3 at `>25 dB` ERLE for zero echo trips); computes `t_end = 2,080 ms` leaving `>72.2%` unheard phantom history without word-level rollback or `Self-Listening`. **Fault B** (15 pts): notes FIFO evicts all $S_p$ prompt slots past window $W$ (`0` persona attention), requiring permanent KV Pinning plus external fact storage; notes parallel tool and foreground tracks do not share newly generated tokens, requiring request-generation verification on tool receipts before reading results aloud. |
| **4. Four-Layer Commercial License Audit** | **20 pts** | Ship-ready picks: `Silero VAD (MIT)`, `FireRedVAD (Apache-2.0)`, `Smart-Turn v3 (BSD-2-Clause)`, `MiniCPM-o 4.5 (Apache-2.0)`, `PersonaPlex-7B (MIT + NVIDIA Open + Mimi CC-BY-4.0 credit)` (12 pts); flags restricted items: `TEN VAD` (non-OSI anti-compete/device terms), `LiveKit Turn Detector` (platform-locked), `Fish ATD` (FACL `< USD 500k` cap, bars hosted service), `VoiceChat` (`OpenMDW v1.1` requires legal sign-off) (8 pts). |

</details>

---

> **If You Remember Only 3 Things & Next Chapter Navigation**
>
> 1. **`200 ms` Turn Handoffs Require Planning While Listening**: Human speech planning takes `~600 ms`, so the model must formulate responses `400–450 ms` ahead; pure acoustic silence thresholds trap systems inside a `250 ms` infeasible gap unless paired with semantic/prosodic EOT.
> 2. **Five-State FSM + Three Counters Resolve the Barge-In Dilemma**: `WAIT` buffers mid-sentence hesitations, `DUAL` passes brief backchannels smoothly, and sustained intent plus an overlap cap jointly arbitrate hard interruptions.
> 3. **Match Duplex Clocks to Hardware & Protect AEC and Played-ms Rollback**: Choose Moshi / PersonaPlex-7B for sub-`200 ms` telephony and MiniCPM-o 4.5 for `< 12 GiB` edge audiovisual interaction; route speakerphone audio through hardware-boundary AEC and truncate interrupted history strictly at played-ms or via Self-Listening.
>
> **Next Chapter Navigation**: Continue directly to **[Chapter 10: End-to-End Voice Agent Systems Engineering & Cost Economics](../chapters_en/10_voice-agent-engineering.md)** to implement WebRTC/SIP transport, client AEC3, played-millisecond rollback, and the three-track cost ledger (online RL interruption calibration continues in [Chapter 13 §13.3.1 DuplexPO](../chapters_en/13_audio-reinforcement-learning.md#sec-13-3-1)).

---
