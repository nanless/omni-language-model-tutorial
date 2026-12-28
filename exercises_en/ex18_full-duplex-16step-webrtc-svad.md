# Standalone Solutions · Chapter 18 · Full-Duplex Real-Time Interaction Foundations: The 16-Step Mic-to-Ear Chain, WebRTC/AEC3, and Turn Projection

🌐 [简体中文](../exercises/ex18_full-duplex-16step-webrtc-svad.md) ｜ **English**

> This workbook provides standalone solutions for [Chapter 18 · Full-Duplex Real-Time Interaction Foundations: The 16-Step Mic-to-Ear Chain, WebRTC/AEC3, and Turn Projection](../chapters_en/18_full-duplex-16step-webrtc-svad.md). It covers all **12** zero-GPU exercises (`E18-01`–`E18-12`) paired with the end-of-chapter self-check prompts [`q-e18-01`](../chapters_en/18_full-duplex-16step-webrtc-svad.md#q-e18-01)–[`q-e18-08`](../chapters_en/18_full-duplex-16step-webrtc-svad.md#q-e18-08). Companion kernels: [`chapter11_experiments.py`](../codes/chapters/ch11/chapter11_experiments.py), [`verify_appendix_b.py`](../codes/chapters/appendix_b/verify_appendix_b.py), [`g26_pbfdaf_aec_dtd.py`](../codes/kernels/g26_pbfdaf_aec_dtd.py), and [`g27_vap_turn_projection.py`](../codes/kernels/g27_vap_turn_projection.py).

| ID | Level & Type | CLI Repro ID | Chapter Prompt | Core Topic |
|---|---|---|---|---|
| [`E18-01`](#e18-01) | T1 · Hand + Sim | `E09-01` | [`q-e18-02`](../chapters_en/18_full-duplex-16step-webrtc-svad.md#q-e18-02) | `200 ms` TRP distribution & cognitive lead |
| [`E18-02`](#e18-02) | T1 · Hand + Sim | `E09-02` | [`q-e18-06`](../chapters_en/18_full-duplex-16step-webrtc-svad.md#q-e18-06) | VAD Schmitt hysteresis & hangover tax (with stub) |
| [`E18-03`](#e18-03) | T2 · Deriv + Sim | `E09-03` | [`q-e18-06`](../chapters_en/18_full-duplex-16step-webrtc-svad.md#q-e18-06) | Fixed silence timer vs. adaptive EOT |
| [`E18-04`](#e18-04) | T1 · Hand Calc | `E09-04` | — | Speculative prefill savings & wasted compute |
| [`E18-05`](#e18-05) | T2 · Trace Sim | `E09-05` | [`q-e18-08`](../chapters_en/18_full-duplex-16step-webrtc-svad.md#q-e18-08) | 5-state FSM vs. binary VAD (with stub) |
| [`E18-06`](#e18-06) | T2 · Hand Calc | `E09-06` | [`q-e18-08`](../chapters_en/18_full-duplex-16step-webrtc-svad.md#q-e18-08) | Four-class playback overlap triage (with stub) |
| [`E18-07`](#e18-07) | T3 · Simulation | `E09-07` | [`q-e18-01`](../chapters_en/18_full-duplex-16step-webrtc-svad.md#q-e18-01) | Speaker echo self-interruption & NLMS AEC rescue |
| [`E18-08`](#e18-08) | T4 · Sim + Legal | `E09-18` | [`q-e18-07`](../chapters_en/18_full-duplex-16step-webrtc-svad.md#q-e18-07) | VAP 256-state conservation & license audit |
| [`E18-09`](#e18-09) | T2 · Triage Card | `C05` (alias `E22-09`) | [`q-e18-01`](../chapters_en/18_full-duplex-16step-webrtc-svad.md#q-e18-01) | Card C05 phantom rollback & generation fence |
| [`E18-10`](#e18-10) | T3 · v3 Kernel | `V3-E18-10` | [`q-e18-03`](../chapters_en/18_full-duplex-16step-webrtc-svad.md#q-e18-03), [`q-e18-04`](../chapters_en/18_full-duplex-16step-webrtc-svad.md#q-e18-04) | `G26` PBFDAF Overlap-Save & Geigel DTD |
| [`E18-11`](#e18-11) | T3 · v3 Kernel | `V3-E18-11` | [`q-e18-07`](../chapters_en/18_full-duplex-16step-webrtc-svad.md#q-e18-07) | `G27` VAP 256-state projection & net shift |
| [`E18-12`](#e18-12) | T4 · v3 Budget | `V3-E18-12` | [`q-e18-05`](../chapters_en/18_full-duplex-16step-webrtc-svad.md#q-e18-05) | WebRTC UDP vs. TCP `600 ms` HoL blocking |

---

<a id="e18-01"></a>

### E18-01 · Human Turn-Transition Gap Distribution and Cognitive Pre-Planning Lead

**Type & Difficulty**: `[T1 Warm-Up · Hand & Simulation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E09-01 --trace` (maps to `§18.2.1` and [`q-e18-02`](../chapters_en/18_full-duplex-16step-webrtc-svad.md#q-e18-02)).

Across $N = 2{,}000$ turn-gap samples (seed `901`, `25 ms` bins), measure the mode, median, `0–400 ms` share, and negative-offset overlap fraction. Then compute the cognitive pre-planning lead for $T_{\mathrm{plan}} = 600.0\ \mathrm{ms}$, $T_{\mathrm{init}} = 0$, and $\Delta_{\mathrm{TRP}} = 200.0\ \mathrm{ms}$:

$$
T_{\mathrm{lead}} = T_{\mathrm{plan}} + T_{\mathrm{init}} - \Delta_{\mathrm{TRP}} \tag{S18-1}
$$

Here, $T_{\mathrm{lead}}$ denotes how early planning must start before the partner finishes, $T_{\mathrm{plan}}$ denotes linguistic formulation time, $T_{\mathrm{init}}$ denotes vocal startup time, and $\Delta_{\mathrm{TRP}}$ denotes the observed inter-turn gap.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Verified sample statistics give a mode of `212.5 ms`, median `190.5 ms`, `77.0%` falling within `0–400 ms`, and `12.95%` negative-offset overlaps. Substituting into Eq. `(S18-1)` yields $T_{\mathrm{lead}} = 400.0\ \mathrm{ms}$, which is `66.67%` of total formulation time (similarly, [`q-e18-02`](../chapters_en/18_full-duplex-16step-webrtc-svad.md#q-e18-02) with `520 ms` planning needs a `320 ms` concurrent lead).

**Common Pitfall**: Treating the `200 ms` conversational gap as total brain response time ignores `400 ms` of parallel background rehearsal.

</details>

<a id="e18-02"></a>

### E18-02 · Acoustic VAD Schmitt Hysteresis and the Rigid Hangover Latency Tax

**Type & Difficulty**: `[T1 Warm-Up · Hand & Simulation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E09-02 --trace` | **Stub Check**: `python3 scripts/omni_lab.py check E09-02 --lang en` (maps to `§18.4.1` and [`q-e18-06`](../chapters_en/18_full-duplex-16step-webrtc-svad.md#q-e18-06)).

A `61`-frame speech-probability trace ($H_{\mathrm{ms}} = 20\ \mathrm{ms}$) contains an `80 ms` (`4`-frame) plosive closure and a `240 ms` (`12`-frame) mid-sentence hesitation. With Schmitt thresholds `0.65` high, `0.35` low, and `2`-frame onset, evaluate segment counts and hangover taxes for $N_{\mathrm{hang}} \in \{1, 5, 13\}$.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Bridging a $K$-frame pause strictly requires $N_{\mathrm{hang}} \ge K + 1$. Verified simulation shows $N_{\mathrm{hang}} = 1$ (`20.0 ms` tax) splits the turn into `3` fragments, $N_{\mathrm{hang}} = 5$ (`100.0 ms` tax) bridges the plosive yet still splits into `2` segments, and $N_{\mathrm{hang}} = 13$ (`260.0 ms` tax) holds `1` clean turn while adding a fixed `260.0 ms` tail wait to every utterance (likewise, [`q-e18-06`](../chapters_en/18_full-duplex-16step-webrtc-svad.md#q-e18-06) at `16 ms` hop bridging `320 ms` requires `21` frames).

**Common Pitfall**: Setting hangover equal to pause length (such as `12` frames) lets the counter hit zero on frame `12` and still triggers a premature cut.

</details>

<a id="e18-03"></a>

### E18-03 · Fixed Acoustic Silence Timer vs. Semantic-Prosodic Adaptive EOT

**Type & Difficulty**: `[T2 Derivation · Hand & Simulation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E09-03 --trace` (maps to `§18.4.3` and [`q-e18-06`](../chapters_en/18_full-duplex-16step-webrtc-svad.md#q-e18-06)).

Set $\tau_{\min} = 180\ \mathrm{ms}$, $\tau_{\max} = 1{,}200\ \mathrm{ms}$, $\gamma = 1.5$, and $p_{\mathrm{eot}} = 0.65 p_{\mathrm{sem}} + 0.35 p_{\mathrm{pros}}$. Compute dynamic wait windows via Eq. `(S18-2)` for a complete question (`0.90, 0.85`, `320 ms` silence) and a hesitation (`0.15, 0.20`, `420 ms` silence), then compare a fixed `400 ms` timer against adaptive EOT on `400` samples:

$$
\tau_{\mathrm{end}}(p_{\mathrm{eot}}) = \tau_{\min} + (\tau_{\max} - \tau_{\min})\,(1 - p_{\mathrm{eot}})^{\gamma} \tag{S18-2}
$$

Here, $\tau_{\mathrm{end}}$ denotes the dynamic silence wait window, $p_{\mathrm{eot}} \in [0, 1]$ denotes the combined semantic-prosodic turn-completion probability, and $\gamma$ controls threshold curvature.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

The complete question yields $p_{\mathrm{eot}} = 0.8825 \Rightarrow \tau_{\mathrm{end}} = 221.08\ \mathrm{ms}$, so `320 >= 221.08 ms` fires promptly. The hesitation yields $p_{\mathrm{eot}} = 0.1675 \Rightarrow \tau_{\mathrm{end}} = 954.78\ \mathrm{ms}$, so `420 < 954.78 ms` holds safely. Across `400` samples, the fixed timer achieves `AUC = 0.5895` with `59.5%` false cutoffs, whereas adaptive EOT reaches `AUC = 0.9918` (`+0.4023`) with only `3.0%` false cutoffs and a mean window of `269.69 ms` across all 200 positives (`261.19 ms` over `182` triggered turns).

**Common Pitfall**: Reporting only average silence latency hides severe mid-hesitation false cutoffs under fixed acoustic thresholds.

</details>

<a id="e18-04"></a>

### E18-04 · Deepgram Flux Speculative Prefill Savings and Cancellation Compute Ledger

**Type & Difficulty**: `[T1 Warm-Up · Hand Calculation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E09-04 --trace` (maps to `§18.4.3`).

Given lead $\Delta_{\mathrm{eager}} = 180.0\ \mathrm{ms}$, $T_{\mathrm{TTFT}} = 200.0\ \mathrm{ms}$, speculative discard budget $N_{\mathrm{spec}} = 12$ tokens, and normal reply length $N_{\mathrm{turn}} = 60$ tokens, compute net latency savings $\mathbb{E}[\Delta T_{\mathrm{save}}] = p_{\mathrm{hit}}\min(\Delta_{\mathrm{eager}}, T_{\mathrm{TTFT}})$ and wasted compute $W_{\mathrm{spec}} = (1 - p_{\mathrm{hit}})(N_{\mathrm{spec}}/N_{\mathrm{turn}})$ at $p_{\mathrm{hit}} = 0.78$ and $0.50$.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Each hit can hide at most $\min(180.0, 200.0) = 180.0\ \mathrm{ms}$, while each miss discards $12 / 60 = 20.0\%$ of a reply. Verified results yield `140.4 ms` saved at `4.4%` compute waste for $p_{\mathrm{hit}} = 0.78$, and `90.0 ms` saved at `10.0%` waste for $p_{\mathrm{hit}} = 0.50$.

**Common Pitfall**: Omitting the $\min$ cap when eager lead exceeds `TTFT` overstates latency savings; external write tools must stay locked during speculation.

</details>

<a id="e18-05"></a>

### E18-05 · Lu et al. 5-State Full-Duplex FSM vs. Naive Binary VAD Trace

**Type & Difficulty**: `[T2 Derivation · Trace Simulation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E09-05 --trace` | **Stub Check**: `python3 scripts/omni_lab.py check E09-05 --lang en` (maps to `§18.4.3`).

Across a `22`-beat trace (`80 ms` per frame) containing a `320 ms` hesitation ($p_{\mathrm{eot}} = 0.20$), a finished utterance (`0.88`), a `240 ms` soft backchannel during playback ($p^{\mathrm{int}} = 0.18$), and a sustained barge-in (`0.85`, confirmation count $K_{\mathrm{int}} = 2$), compare the 5-state FSM against binary VAD.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

The 5-state FSM traverses `IDLE/LISTEN/WAIT/SPEAK/DUAL` cleanly with `0` hesitation jump-ins, `1` uninterrupted backchannel pass-through, and `1` clean barge-in rollback. Naive binary VAD suffers `2` frames of premature hesitation jump-ins plus `1` abrupt stop on the soft backchannel.

**Common Pitfall**: Dropping barge-in confirmation $K_{\mathrm{int}}$ to `1` saves `80 ms` on paper but exposes playback to single-frame transient false stops.

</details>

<a id="e18-06"></a>

### E18-06 · Joint Four-Class Triage of Overlapping Audio Events During Playback

**Type & Difficulty**: `[T2 Derivation · Hand Calculation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E09-06 --trace` | **Stub Check**: `python3 scripts/omni_lab.py check E09-06 --lang en` (maps to `§18.4.3` and [`q-e18-08`](../chapters_en/18_full-duplex-16step-webrtc-svad.md#q-e18-08)).

Using barge-in threshold `0.55` and hard physical gates $\eta_{\mathrm{harm}} < 0.35 \to 0.05$ and $\mathrm{SNR} < 3.0\ \mathrm{dB} \to 0.15$, classify four events: (1) soft backchannel (`280 ms, 7.0, 0.92, 14.0 dB, 0.80`); (2) strong barge-in (`520 ms, 18.0, 0.05, 16.0 dB, 0.82`); (3) far-field side talk (`900 ms, 1.2 dB, 0.72`); and (4) cough (`190 ms, 22.0, 15.0 dB, 0.18`).

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Verified triage decisions produce: (1) `0.0801` (`backchannel / CONTINUE_DUAL`); (2) `0.8554` (`barge_in / YIELD_AND_ROLLBACK`); (3) `0.15` (blocked by SNR gate, `side_talk / IGNORE`); and (4) `0.05` (blocked by harmonicity gate, `ambient_noise / IGNORE`).

**Common Pitfall**: Energy-only barge-in thresholds cannot distinguish high-energy coughs, near-field backchannels, and true urgent interruptions.

</details>

<a id="e18-07"></a>

### E18-07 · Speakerphone Echo Self-Interruption Loop and NLMS AEC Rescue

**Type & Difficulty**: `[T3 Lab · Zero-GPU Simulation]` | **CLI Repro**: `python3 scripts/omni_lab.py run E09-07 --trace` (maps to `§18.1.1`, `§18.2.3`, and [`q-e18-01`](../chapters_en/18_full-duplex-16step-webrtc-svad.md#q-e18-01)).

On a `16 kHz`, `1.60 s` multipath room trace (direct delay `18` samples, gain `0.42`, real user barge-in at `1.05 s`), insert a 48-tap DTD-NLMS AEC ($\mu = 0.60, \varepsilon = 10^{-4}$). Compare false barge-in frames over the pure-echo interval `[0.35, 1.00] s`, achieved ERLE, and true barge-in detections:

$$
\mathrm{ERLE} = 10\log_{10}\!\left(\frac{\mathbb{E}[d^2[n]]}{\mathbb{E}[e^2[n]]}\right) \tag{S18-3}
$$

Here, $d[n]$ denotes the captured microphone signal during pure far-end playback, and $e[n] = d[n] - \mathbf{w}^\top[n]\mathbf{x}[n]$ denotes the post-cancellation residual.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Without AEC, pure speaker echo triggers `32` false self-interruption frames. Enabling DTD-NLMS achieves `27.76 dB` ERLE, eliminates false self-interruptions down to `0` frames, and still retains `15` valid detections once the real user speaks.

**Common Pitfall**: Single-channel speech enhancement lacks the far-end reference $\mathbf{x}[n]$ and can never replace dual-input hardware or software AEC.

</details>

<a id="e18-08"></a>

### E18-08 · VAP 256-State Marginal Conservation and Commercial License Screening

**Type & Difficulty**: `[T4 Advanced · Simulation & Compliance]` | **CLI Repro**: `python3 scripts/omni_lab.py run E09-18 --trace` (maps to `§18.4.2`).

Verify total probability conservation and $P_{\mathrm{shift}}/P_{\mathrm{hold}}$ under VAP 256-state logits $1.1 S_{\mathrm{sys}} - 1.2 S_{\mathrm{usr}}$ plus their mirror Softmax. Then screen `6` full-duplex components to retain only those free of non-compete clauses and platform lock-in.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Verified conservation sums to `1.0` exactly, yielding $P_{\mathrm{shift}} = 0.907412$ and $P_{\mathrm{hold}} = 0.057039$ at a TRP (reversing symmetrically mid-utterance). License screening filters out `TEN-VAD` (non-OSI non-compete rider) and `LiveKit-Turn-Detector` (platform coupling), leaving `4` commercially clean choices: `Silero-VAD`, `Smart-Turn-v3`, `PersonaPlex-7B`, and `MiniCPM-o-4.5`.

**Common Pitfall**: Approving a dependency from its top-level GitHub license badge alone misses restrictive riders and codec-layer licensing terms.

</details>

<a id="e18-09"></a>

### E18-09 · Triage Card C05 (L5 Duplex FSM): Faster-Than-Real-Time Phantom Rollback and Generation Fence

**Type & Difficulty**: `[T2 Derivation · Triage Card]` | **CLI Repro**: `python3 scripts/omni_lab.py run C05 --trace` (equivalent to `run E22-09 --trace`; maps to `§18.1.3` and [`q-e18-01`](../chapters_en/18_full-duplex-16step-webrtc-svad.md#q-e18-01)). In the underlying registry, the physical spec maps to `appendix_b`'s `E22-05`; do not invoke `omni_lab.py run E22-05` directly, as that routes to the L3 card in the legacy exercise registry.

Streaming TTS synthesizes at $\mathrm{RTF} = 0.15$, and the user barges in at `0.90 s`. Compute total background-generated audio and unplayed phantom ratio. Next, the main intent advances to generation $g = 2$; apply $(b_{\mathrm{fork}} = 1)\lor(r = g)$ to an outdated main callback ($r = 1$), a read-only fork `"Baggage 23 kg"`, and a fresh main callback `"Wednesday nonstop"` ($r = 2$).

<details><summary>Detailed Solution and Verified Numerical Check</summary>

By `0.90 s` of playback, TTS has already generated $0.90 / 0.15 = 6.00\ \mathrm{s}$ of speech, leaving an unplayed phantom ratio of $1 - 0.15 = 85.0\%$. The generation fence drops `1` stale main packet ($r = 1$) while admitting both `"Baggage 23 kg"` and `"Wednesday nonstop"`. Card `C05` resolves to attribution code `L5_DUPLEX_ROLLBACK_TRANSPORT / BARGEIN_ROLLBACK_OR_STALE_TOOL_RACE`.

**Common Pitfall**: Canceling every in-flight task blindly when the user pivots needlessly discards side-effect-free read-only forks.

</details>

<a id="e18-10"></a>

### E18-10 · WebRTC AEC3 PBFDAF Overlap-Save and Geigel DTD Double-Talk Weight Freeze

**Type & Difficulty**: `[T3 Lab · v3 Kernel Verification]` | **CLI Repro**: `python3 scripts/omni_lab.py run V3-E18-10 --trace` (`g26_pbfdaf_aec_dtd.py`; maps to `§18.2.2` and [`q-e18-03`](../chapters_en/18_full-duplex-16step-webrtc-svad.md#q-e18-03)/[`q-e18-04`](../chapters_en/18_full-duplex-16step-webrtc-svad.md#q-e18-04)).

Audit `2B`-point Overlap-Save linear convolution precision and compare double-talk ERLE with Geigel DTD weight locking enabled versus disabled:

$$
\mathbf{y}_m = \Big[\mathrm{IFFT}_{2B}\!\big(\mathrm{FFT}_{2B}([\mathbf{x}_{m-1}; \mathbf{x}_m]) \odot \mathbf{H}\big)\Big]_{B:2B}, \qquad |d[n]| > \tau_{\mathrm{dtd}} \max_{0 \le k < L} |x[n-k]| \tag{S18-4}
$$

Here, $B$ denotes block length, $\mathbf{H}$ denotes the zero-padded frequency-domain filter, and the right-hand inequality triggers Geigel DTD to freeze step size during double-talk.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Keeping only the trailing $B$ points of the `2B`-point inverse FFT removes circular wrap-around, matching time-domain linear convolution within machine precision ($< 10^{-12}$). Single-talk convergence reaches `32.1878 dB` ERLE. Once double-talk begins, DTD-locked weights maintain `36.5471 dB` ERLE, whereas unlocked weights diverge catastrophically to `-25.9917 dB`—a `+62.5388 dB` net anti-divergence gain.

**Common Pitfall**: Raising adaptive step size for faster single-talk convergence without DTD freezing destroys filter weights the instant near-end speech overlaps.

</details>

<a id="e18-11"></a>

### E18-11 · VAP 256-State 2-Second Future Activity Projection and Net Shift Marginalization

**Type & Difficulty**: `[T3 Lab · v3 Kernel Verification]` | **CLI Repro**: `python3 scripts/omni_lab.py run V3-E18-11 --trace` (`g27_vap_turn_projection.py`; maps to `§18.4.2` and [`q-e18-07`](../chapters_en/18_full-duplex-16step-webrtc-svad.md#q-e18-07)).

Run `g27` to verify the 4-state hand anchor alongside 256-state net turn-shift marginalization for backchannel versus true shift cases:

$$
p_{\mathrm{shift}} = \frac{\sum_{s \in \mathcal{S}_{\mathrm{shift}}} P(s)}{\sum_{s \in \mathcal{S}_{\mathrm{shift}}} P(s) + \sum_{s \in \mathcal{S}_{\mathrm{hold}}} P(s)} \tag{S18-5}
$$

Here, $P(s)$ denotes the joint probability over all 256 future-activity states, while $\mathcal{S}_{\mathrm{shift}}$ and $\mathcal{S}_{\mathrm{hold}}$ denote the mutually exclusive shift and hold subsets.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

Verified assertions match the 4-state anchor at `toy_p_shift = 0.875` (`0.70 / 0.80`) and `toy_p_hold = 0.125`. Across 256 states, a near-window backchannel keeps `p_shift = 0.005955` (preserving playback), whereas a genuine turn handoff surges to `0.991728`—over `166×` separation (`shift_exceeds_backchannel = True`).

**Common Pitfall**: Keeping mutual-silence and tie states in the denominator suppresses shift sensitivity during longer natural pauses.

</details>

<a id="e18-12"></a>

### E18-12 · WebRTC UDP vs. TCP 600 ms Head-of-Line Tail Blocking and Jitter Buffer Budget

**Type & Difficulty**: `[T4 Advanced · v3 Transport Budget]` | **CLI Repro**: `python3 scripts/omni_lab.py run V3-E18-12 --trace` (`vol3_v3_exercises.py`; maps to `§18.3.1` and [`q-e18-05`](../chapters_en/18_full-duplex-16step-webrtc-svad.md#q-e18-05)).

Under `20.0 ms` packetization, `RTT = 120.0 ms`, and a `200.0 ms` transport SLA ceiling, compare TCP head-of-line stall under retransmission (`RTO = 480.0 ms`) against one-way WebRTC UDP latency with a `40.0 ms` jitter buffer.

<details><summary>Detailed Solution and Verified Numerical Check</summary>

A single dropped TCP packet stalls ordered delivery for $120.0 + 480.0 = 600.0\ \mathrm{ms}$, breaching the `200.0 ms` ceiling threefold (`tcp_violates_200ms_sla = True`). WebRTC UDP skips the missing frame for Opus PLC repair, holding one-way delay at $0.5 \times 120.0 + 20.0 + 40.0 = 120.0\ \mathrm{ms} \le 200.0\ \mathrm{ms}$.

**Common Pitfall**: Corporate firewalls blocking UDP silently force WebRTC onto `TURN over TCP`; production telemetry must track active transport protocols to catch silent regressions.

</details>
