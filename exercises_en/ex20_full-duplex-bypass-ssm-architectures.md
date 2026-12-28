# Standalone Solutions · Chapter 20 · Full-Duplex Dialogue Architectures (Part II): Frozen Bypasses, State-Space Models, and Native Frontiers

🌐 [简体中文](../exercises/ex20_full-duplex-bypass-ssm-architectures.md) ｜ **English**

> This workbook provides standalone solutions for [Chapter 20 · Full-Duplex Dialogue Architectures (Part II): Frozen Bypasses, State-Space Models, and Native Frontiers](../chapters_en/20_full-duplex-bypass-ssm-frontiers.md). It covers all **11** zero-GPU exercises (`E20-01`–`E20-11`), aligned with the end-of-chapter prompts [`q-e20-01`](../chapters_en/20_full-duplex-bypass-ssm-frontiers.md#q-e20-01)–[`q-e20-04`](../chapters_en/20_full-duplex-bypass-ssm-frontiers.md#q-e20-04) (see the closing notes for full walkthroughs of the Specimen `#17` dual-anomaly diagnosis and audiovisual route selection). Companion kernels: [`chapter11_experiments.py`](../codes/chapters/ch11/chapter11_experiments.py), [`chapter12_experiments.py`](../codes/chapters/ch12/chapter12_experiments.py), and [`vol3_v3_exercises.py`](../codes/kernels/exercises/vol3_v3_exercises.py).

| ID | Level & Type | CLI Repro ID | Chapter Prompt | Core Topic |
|---|---|---|---|---|
| [`E20-01`](#e20-01) | T4 · Hand + Sim | `E09-17` | — | 4-state CTMC turn-hazard evolution |
| [`E20-02`](#e20-02) | T1 · Hand Calc | `E10-01` | — | Median latency breakdown across 3 architectures (with stub) |
| [`E20-03`](#e20-03) | T2 · Hand + Sim | `E10-02` | — | V2V right-tail amplification & SLA hit rate |
| [`E20-04`](#e20-04) | T1 · Hand Calc | `E10-03` | — | Speculative prefill & first-clause chunking gain |
| [`E20-05`](#e20-05) | T2 · Simulation | `E10-04` | — | WebRTC vs. TCP HoL packet-loss avalanche |
| [`E20-06`](#e20-06) | T2 · Simulation | `E10-05` | — | Opus burst-loss zero-fill vs. linear PLC (with stub) |
| [`E20-07`](#e20-07) | T1 · Simulation | `E10-06` | — | HFP/PSTN `3.4 kHz` fricative destruction audit |
| [`E20-08`](#e20-08) | T2 · Hand + Sim | `E10-07` | — | G.711 $\mu$-law companding vs. 8-bit linear PCM |
| [`E20-09`](#e20-09) | T3 · v3 Budget | `V3-E20-09` | [`q-e20-01`](../chapters_en/20_full-duplex-bypass-ssm-frontiers.md#q-e20-01), [`q-e20-02`](../chapters_en/20_full-duplex-bypass-ssm-frontiers.md#q-e20-02) | `DuplexSLA` `160 ms` three-channel latency budget |
| [`E20-10`](#e20-10) | T3 · v3 Verify | `V3-E20-10` | [`q-e20-04`](../chapters_en/20_full-duplex-bypass-ssm-frontiers.md#q-e20-04) | `Self-Listening` played history & `AnchorSpeech` |
| [`E20-11`](#e20-11) | T4 · v3 Budget | `V3-E20-11` | [`q-e20-03`](../chapters_en/20_full-duplex-bypass-ssm-frontiers.md#q-e20-03) | `Speculative Listening` silence pre-decoding TTFA |

---

<a id="e20-01"></a>

### E20-01 · 4-State Continuous-Time Markov Chain (CTMC) Turn-Hazard Evolution

**Type & Difficulty**: `[T4 Advanced · Hand & Simulation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E09-17 --trace`.

Consider four states (mutual silence, user only, system only, overlap) with exit rates $\lambda = [4.5, 2.0, 2.2, 5.0]\ \mathrm{s}^{-1}$, transition rates $q_{02} = 3.0\ \mathrm{s}^{-1}$ and $q_{31} = 2.8\ \mathrm{s}^{-1}$, and initial state $\mathbf{p}(0) = (1,0,0,0)$. Hand-compute mean dwell times and competing-risk probabilities, then verify occupancy at $t \in \{0.10, 0.20, 0.50, 2.00\}\ \mathrm{s}$:

$$
\frac{\mathrm{d}\mathbf{p}(t)}{\mathrm{d}t} = \mathbf{p}(t)\mathbf{Q}, \qquad \mathbb{E}[\tau_i] = \frac{1}{\lambda_i}, \qquad P_{\mathrm{jump}}(i \to j) = \frac{q_{ij}}{\lambda_i} \tag{S20-1}
$$

Here, $\mathbf{p}(t)$ denotes the row vector of state probabilities, $\mathbf{Q}$ denotes the zero-row-sum generator matrix, and $\mathbb{E}[\tau_i]$ denotes the expected holding time in state $i$.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Expected dwell times are `0.222222 / 0.500000 / 0.454545 / 0.200000 s`. Competing jump probabilities are `0.666667` (silence to system) and `0.560000` (overlap to user). At `100 ms`, instantaneous system occupancy (`0.218172`) sits below cumulative first-jump probability (`0.241581`). Verified state distributions reach `[0.472378, 0.171111, 0.327806, 0.028706]` at `0.20 s`, `[0.273903, 0.241990, 0.414568, 0.069540]` at `0.50 s`, and `[0.229548, 0.290836, 0.393325, 0.086290]` at `2.00 s`, with conservation error $< 10^{-12}$ and ODE residual `1.45 × 10^-9`.

**Common Pitfall**: Confusing the continuous-time generator matrix $\mathbf{Q}$ (rows sum to `0`) with a discrete transition matrix (rows sum to `1`).

</details>

<a id="e20-02"></a>

### E20-02 · Median Latency Breakdown and Reduction Ceiling Across Three Voice Architectures

**Type & Difficulty**: `[T1 Warm-Up · Hand Calculation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E10-01 --trace` (includes stub `E10-01`).

Sum the median per-hop latencies for an 8-hop typical cascade, a 7-hop optimized cascade, and a 4-hop native S2S pipeline, then compute native S2S's fractional reduction relative to typical cascade.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Verified median sums are `785.0 ms` for typical cascade, `370.0 ms` for optimized cascade, and `295.0 ms` for native S2S. Native S2S cuts median latency by $1 - 295.0 / 785.0 = 62.42\%$ relative to the typical cascade.

**Common Pitfall**: Promising live `P95` performance from summed medians ignores multiplicative tail inflation across serial hops.

</details>

<a id="e20-03"></a>

### E20-03 · V2V Critical-Path Right-Tail Amplification and SLA Attainment

**Type & Difficulty**: `[T2 Derivation · Hand & Simulation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E10-02 --trace`.

For an 8-hop shifted log-normal cascade, compute the analytic mean and probability that at least one hop enters its `5%` tail, then simulate `P50 / P95 / P99` and SLA hit rates across typical cascade, optimized cascade, and native S2S.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

The analytic mean reaches `810.0 ms` (`25.0 ms` above the median sum; simulated mean `809.5 ms`), and the independent tail-collision rate across `8` hops is $1 - 0.95^8 = 33.66\%$. Verified simulations give typical cascade `P50 = 802.8 ms`, `P95 = 927.6 ms` (`1.182×` the median sum), and `P99 = 995.8 ms`, hitting `<= 800 ms` only `48.25%` of the time. Optimized cascade lowers `P95` to `421.4 ms`, while native S2S attains `P50 = 297.8 ms` and `P95 = 343.9 ms` (`100.0%` within `<= 500 ms`).

**Common Pitfall**: Adding individual service `P50` dashboards as an end-to-end SLA budget leaves over half of live turns breaching target.

</details>

<a id="e20-04"></a>

### E20-04 · Speculative Prefill and First-Clause Streaming Chunking Gain

**Type & Difficulty**: `[T1 Warm-Up · Hand Calculation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E10-03 --trace`.

With $\mathrm{TTFT} = 190\ \mathrm{ms}$, $T_{\mathrm{lead}} = 160\ \mathrm{ms}$, and $r_{\mathrm{spec}} = 0.65$, compute net latency saved and compute multiplier at `10%` and `25%` false-alarm rates. Next, given $r_{\mathrm{LLM}} = 35$, $\mathrm{TTFB} = 100\ \mathrm{ms}$, $\mathrm{RTF} = 0.15$, and $r_{\mathrm{spk}} = 2.6$, compare first-audio delay for a 4-word opening clause versus a 14-word full sentence.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Speculative prefill saves `144.0 ms` at `1.065×` compute under `10%` false alarms, and `120.0 ms` at `1.1625×` compute under `25%` false alarms. First-clause chunking cuts first audio from `500.0 ms` to `214.3 ms` (`285.7 ms` faster), while its `1,538.5 ms` playback duration easily covers the `862.6 ms` needed to ready the remaining `10` words seamlessly.

**Common Pitfall**: Splitting the opening clause too aggressively (`1–2` words) breaks prosodic phrasing and sounds choppy.

</details>

<a id="e20-05"></a>

### E20-05 · Packet-Loss Avalanche: WebRTC (UDP) vs. WebSocket (TCP Head-of-Line Blocking)

**Type & Difficulty**: `[T2 Derivation · Zero-GPU Simulation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E10-04 --trace`.

Simulate `1,500` `20 ms` frames (`40 ms` one-way delay, `8 ms` jitter, `40 ms` UDP jitter buffer, `200 ms` initial TCP RTO) and compare `P95 / P99` latency plus audio freezes (gaps `> 50 ms`) at `2%` and `5%` packet loss.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

WebRTC holds `P95` steady at `80.0 ms`. Over TCP, `2%` loss pushes `P95` to `208.0 ms`, and `5%` loss inflates `P95` to `248.0 ms` (`3.10×` WebRTC) and `P99` to `353.6 ms`, causing `61` audible freezes in `30 s`.

**Common Pitfall**: Benchmarking WebSocket on a lossless corporate LAN creates a false equivalence with WebRTC that collapses immediately on cellular networks.

</details>

<a id="e20-06"></a>

### E20-06 · Opus 20 ms 5% Burst Loss: Zero-Fill vs. Causal Linear PLC

**Type & Difficulty**: `[T2 Derivation · Zero-GPU Simulation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E10-05 --trace` (includes stub `E10-05`).

Inject `5%` burst loss (`6` frames) into `128` frames of `16 kHz` speech, then compare zero-filling against causal linear packet-loss concealment (PLC) on SNR, log-spectral distance (LSD), and boundary-click MSE.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Zero-filling produces `13.50 dB` SNR and `0.79 dB` LSD. Causal linear PLC lifts SNR to `14.50 dB` (`+1.00 dB`), trims LSD to `0.46 dB`, and slashes boundary-click MSE by `75.46%` at zero lookahead cost.

**Common Pitfall**: Judging PLC solely by its `+1.0 dB` global SNR gain underestimates the huge perceptual relief of removing boundary clicks.

</details>

<a id="e20-07"></a>

### E20-07 · Bluetooth HFP/SCO and PSTN 3.4 kHz Narrowband Fricative Destruction Audit

**Type & Difficulty**: `[T1 Warm-Up · Zero-GPU Simulation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E10-06 --trace`.

Measure unvoiced fricative energy share within `[3.8, 7.6] kHz` for `16 kHz` speech, then compare retention and attenuation after `7 kHz mSBC` versus `3.4 kHz PSTN/CVSD` filtering.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Original fricative energy accounts for `18.86%` of total signal energy. Wideband `7 kHz mSBC` retains `100.0%`, whereas `3.4 kHz` brick-wall filtering wipes retention to `0.0%` (`-112.76 dB`), erasing `/s, f, sh/` cues and spoken digit distinctions.

**Common Pitfall**: Expecting downstream bandwidth extension to invent deleted high-frequency fricatives; negotiate wideband `LC3-SWB` or confirm critical digits explicitly instead.

</details>

<a id="e20-08"></a>

### E20-08 · ITU-T G.711 μ-Law Logarithmic Companding vs. 8-Bit Linear PCM Dynamic Range

**Type & Difficulty**: `[T2 Derivation · Hand & Simulation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E10-07 --trace`.

Compare SQNR between 8-bit linear PCM and $\mu$-law companding ($\mu = 255$) on an `8 kHz`, `440 Hz` tone at `-6.0 dBFS` and `-32.0 dBFS`:

$$
F(x) = \mathrm{sgn}(x)\frac{\ln(1 + \mu |x|)}{\ln(1 + \mu)}, \qquad |x| \le 1 \tag{S20-2}
$$

Here, $x$ denotes the normalized sample amplitude, $\mu = 255$ denotes the companding parameter, and $F(x)$ denotes the compressed nonlinear output amplitude.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

At a loud `-6 dBFS`, linear PCM scores `43.60 dB` versus `38.96 dB` for $\mu$-law. At a quiet `-32 dBFS`, linear PCM collapses to `18.74 dB` while $\mu$-law stays at `36.23 dB`, delivering a `+17.48 dB` soft-speech dynamic-range advantage.

**Common Pitfall**: Feeding raw G.711 $\mu$-law bytes straight into an ASR frontend as linear 8-bit PCM introduces severe nonlinear distortion.

</details>

<a id="e20-09"></a>

### E20-09 · DuplexSLA 160 ms Three-Channel End-to-End Latency Budget

**Type & Difficulty**: `[T3 Lab · v3 Frontier Budget]` | **CLI Repro**: `python3 scripts/omni_lab.py run V3-E20-09 --trace` (`vol3_v3_exercises.py`; maps to `§20.2.1`).

Decompose the `160.0 ms` ceiling of `DuplexSLA` (`arXiv:2605.20755`) across capture/encode (`35.0 ms`), trunk stepping (`80.0 ms`), and vocoder playout (`32.0 ms`), checking margin against an overloaded `60.0 ms`-lookahead vocoder.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

The three baseline channels sum to `35.0 + 80.0 + 32.0 = 147.0 ms`, leaving `+13.0 ms` of headroom (`meets_duplex_sla = True`). Swapping in a `60.0 ms`-lookahead vocoder pushes latency to `175.0 ms` and breaches the SLA (`overloaded_violates_sla = True`). Cross-checking [`q-e20-01`](../chapters_en/20_full-duplex-bypass-ssm-frontiers.md#q-e20-01) and [`q-e20-02`](../chapters_en/20_full-duplex-bypass-ssm-frontiers.md#q-e20-02): Specimen `#17` requires overriding `use_cache = True` to stop per-turn slowdown, its `group_size = 5` DRSR `5 Hz` downsampling cuts trunk KV to one-fifth of `25 Hz`, and `24` DeltaNet layers with `8` snapshots need `48 MiB` per stream (`1.50 GiB` for `32` streams).

**Common Pitfall**: Allowing every stage to pass local budgets without a shared global headroom pool lets a single `20 ms` lookahead bump break end-to-end SLA.

</details>

<a id="e20-10"></a>

### E20-10 · Self-Listening Playout History and AnchorSpeech Barge-In Continuation (7.8% → 73.0%)

**Type & Difficulty**: `[T3 Lab · v3 Frontier Verification]` | **CLI Repro**: `python3 scripts/omni_lab.py run V3-E20-10 --trace` (`vol3_v3_exercises.py`; maps to `§20.2.2`).

Across `20` trajectories of `8` words (`250 ms` per word, `2,000 ms` total; `18` mid-utterance barge-ins and `2` full plays at $\theta_{\mathrm{cov}} = 0.50$), compare blind history logging against `Self-Listening` playout feedback (`15` traces within `±20 ms` jitter and `5` severe-echo traces slipping `+160 ms` by 1 word), anchored against `AnchorSpeech` (`arXiv:2609.05592`, `7.8% → 73.0%`):

$$
\mathrm{cov}_k(t_{\mathrm{play}}) = \mathrm{clip}\!\left(\frac{t_{\mathrm{play}} - s_k}{e_k - s_k},\, 0,\, 1\right), \qquad \mathrm{Align}(\hat{n}, n^*) = \frac{\min(\hat{n}, n^*)}{\max(\hat{n}, n^*)} \tag{S20-3}
$$

Here, $[s_k, e_k]$ denotes the playout interval of word $k$, $t_{\mathrm{play}}$ denotes the actual playout cutoff time, and $\hat{n}$ and $n^*$ denote logged versus truly heard word counts.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Blind history commits succeed only on the `2` un-interrupted traces, scoring `10.0%` continuation accuracy, `0.6125` truncation alignment, and `3.10` phantom words per turn. Enabling `Self-Listening` aligns `15` boundaries cleanly, raising continuation accuracy to `75.0%` (`+65.0 pp`), alignment to `0.959167`, and cutting phantom words to `0.25`—mirroring `AnchorSpeech`'s empirical jump from `7.8%` to `73.0%` (`+65.2 pp`).

**Common Pitfall**: Confusing `Self-Listening` with a denoiser that replaces hardware AEC misses its actual role: grounding the model's context to truly spoken word boundaries.

</details>

<a id="e20-11"></a>

### E20-11 · Speculative Listening Silence Pre-Decoding TTFA Speedup Ledger

**Type & Difficulty**: `[T4 Advanced · v3 Frontier Budget]` | **CLI Repro**: `python3 scripts/omni_lab.py run V3-E20-11 --trace` (`vol3_v3_exercises.py`; maps to `§20.2.3`).

Given VAD confirmation `200.0 ms`, prefill `140.0 ms`, and first-token decode `40.0 ms`, compare the serial baseline against `Speculative Listening` (`arXiv:2611.06982`) at `80%` hit rate:

$$
\mathrm{TTFA}_{\mathrm{hit}} = \max(T_{\mathrm{vad}}, T_{\mathrm{prefill}}) + T_{\mathrm{dec}}, \qquad \mathbb{E}[\mathrm{TTFA}] = p_{\mathrm{hit}}\mathrm{TTFA}_{\mathrm{hit}} + (1 - p_{\mathrm{hit}})\mathrm{TTFA}_{\mathrm{base}} \tag{S20-4}
$$

Here, $T_{\mathrm{vad}}$, $T_{\mathrm{prefill}}$, and $T_{\mathrm{dec}}$ denote silence confirmation, prefill, and first-decode durations, while $\mathrm{TTFA}_{\mathrm{base}}$ denotes the serial baseline total.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

The serial baseline takes `200.0 + 140.0 + 40.0 = 380.0 ms`. On a speculative hit, prefill overlaps inside the VAD window, giving $\max(200.0, 140.0) + 40.0 = 240.0\ \mathrm{ms}$ (`140.0 ms` saved, `1.5833×` speedup). At `80%` hit rate, expected TTFA drops to `268.0 ms`. Pairing this with `AdaptDuplex`'s `-1.10` logit bias from [`q-e20-03`](../chapters_en/20_full-duplex-bypass-ssm-frontiers.md#q-e20-03) further trims noisy false yields from `50%` to `25%`.

**Common Pitfall**: Omitting $\max(T_{\mathrm{vad}}, T_{\mathrm{prefill}})$ hides overflow delay once long-context prefill grows beyond `200 ms`.

</details>

---

## Supplemental Notes on End-of-Chapter Prompts

- **[`q-e20-01`](../chapters_en/20_full-duplex-bypass-ssm-frontiers.md#q-e20-01) (`Fun-Audio-Chat` Specimen `#17` Dual-Anomaly Diagnosis)**: First, both the root config and `text_config` of [`17_fun_audio_chat_8b_config.json`](../assets/configs/specimens/17_fun_audio_chat_8b_config.json) ship with `"use_cache": false` left over from training-time gradient checkpointing; without overriding it to `true` at serving time, every decode step recomputes the full prefix and slows progressively with dialogue length. Second, `audio_config` sets `group_size = 5` for DRSR dual-resolution folding, compressing `25 Hz` upstream audio frames `5:1` into **`5 Hz`** before the trunk—reducing hourly trunk token count and KV-cache footprint to exactly **one-fifth** (`20%`) of a `25 Hz` estimate.
- **[`q-e20-04`](../chapters_en/20_full-duplex-bypass-ssm-frontiers.md#q-e20-04) (`MoshiVis` Zero-Initialized Gated Cross-Attention vs. Sequence Concatenation)**: Appending hundreds of visual tokens per frame directly into `Moshi`'s `12.5 Hz` 1D timeline explodes self-attention length, breaks the `80 ms` lockstep cadence, and overwrites pretrained full-duplex speech dynamics if trunk weights move. Freezing the speech trunk and inserting zero-initialized gated cross-attention guarantees zero initial speech degradation plus low-latency visual injection. When an application demands **high-IQ text reasoning, dense screen/document OCR, or fine-grained high-FPS spatiotemporal motion tracking**, skip `MoshiVis` in favor of `MiniCPM-o 4.5` or a high-frame-rate native video-audio backbone.
