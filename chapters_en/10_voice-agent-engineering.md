# Chapter 10: End-to-End Voice Agent Systems Engineering & Cost Economics

🌐 [简体中文](../chapters/10_voice-agent-engineering.md) ｜ **English**

> **Estimated Reading Time**: Core track **45 min** | With 6-clip distortion listening & three-track cost sandbox **70 min**
>
> **Skip-to-Audio-Delta (for LLM Engineers)**: If you already know microservice RPCs, token streaming, and LLM bills, shipping a production Voice Agent hits **4 failure modes that text apps never face**:
> 1. **8-Traffic-Light Tail Amplification (§10.2)**: Even if all 8 chained stages hit `95%` green lights independently, the chance of an all-green turn drops to $0.95^8 \approx 66\%$—stalling past one second once every three turns.
> 2. **The Three-Way Safety Transaction Loop (§10.3)**: Streaming TTS runs 6× faster than human playback; after a barge-in, you must lock the client playback clock `played_ms` to advance an irreversible **Commit Barrier** before summarizing history or evicting KV cache—never permanently summarize unplayed buffers.
> 3. **Client Audio-Stack Reefs (§10.3.3)**: One miswired `AudioWorklet` node severs browser AEC reference and traps the agent in an endless self-interruption loop, while Bluetooth earbuds instantly drop audio behind a `3.4 kHz` fricative brick wall.
> 4. **Multi-Turn $O(K^2)$ Compounding & Integer Breakeven Math (§10.4)**: Re-sending raw audio history blows up token bills quadratically, and self-hosted GPUs only save money once traffic clears `monthly fixed floor ÷ net per-minute savings`.

Between a lab model hitting `200 ms` turn latency and a production **Voice Agent** handling hundreds of thousands of daily phone calls lies a brutal real-time engineering minefield. Rather than reciting a dry catalog of components, let us open **3 real production incident tickets** from an on-call shift and solve the entire chapter's architecture, transport, rollback transactions, client traps, and unit economics straight from the crime scenes:

- **Ticket #1 (`INC-01`: Every Hop Is Green, Yet End-to-End `P99` Breaks 1 Second)**: On the dashboard, VAD, ASR, LLM, and TTS all show healthy medians, yet callers experience nearly one-second freezes every few turns and shout *"Hello? Can you hear me?"* (Solved in §10.1–§10.2)
- **Ticket #2 (`INC-02`: Caller Heard 6 Words, Yet the Agent Swears It Read the Confirmation Code)**: A traveler cuts in at `2.15 s` with *"Make it Wednesday!"* and later asks for the 6-digit confirmation code; the agent insists it already read the code aloud. (Solved in §10.3.1–§10.3.2)
- **Ticket #3 (`INC-03`: Speakerphone Triggers Self-Interrupt Loops; Bluetooth Blurs Digits)**: On laptop speakers in a quiet room, the agent cuts itself off mid-sentence repeatedly; switching to Bluetooth earbuds turns *"fifteen"* and *"sixteen"* into mush. (Solved in §10.3.3)

Once all three reliability incidents are closed, we open finance's **dimensionless three-track billing ledger and GPU breakeven math** (§10.4), then lock down long-term operations with `<100 ms` persistent memory and dual-channel stereo forensics (§10.5).

> **Prerequisites & Tool Entry**: This chapter belongs to **Gate 1A + 2b** (assuming Chapters 0, 6, and 9). **Directory compatibility note: Chapter 10's code kernels and audio clips live at legacy path `codes/chapters/ch12/`** ([`latency_simulator.py`](../codes/chapters/ch12/core/latency_simulator.py), [`turn_rollback_memory.py`](../codes/chapters/ch12/core/turn_rollback_memory.py), and [`chapter12_experiments.py`](../codes/chapters/ch12/chapter12_experiments.py)); running `.venv/bin/python scripts/omni_lab.py run E10-YY --trace` routes by current chapter number automatically. Explore interactively in **[Lab 4: FSM, Latency & Three-Track Cost Calculator](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en)**; live framework comparisons, current commercial rates, and API sunset calendars live in **[Ecosystem Dashboard (`ecosystem.html`)](../site_en/ecosystem.html#tab-pricing)**; production deployment guides live in [HB-04 §7](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-7) and [HB-07 Capstone I](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md#ws-01).

> **Minimal Metric Box (full protocols in [Chapter 15](15_evaluation-benchmarks-selection.md))**
>
> - **End-to-End Voice-to-Voice Latency** $\mathrm{V2V}\ (\downarrow)$: Wall-clock gap (`ms`) from the caller's final phoneme to the speaker's first phoneme; always report edge `P50 / P95 / P99` (sorting 100 turns fastest to slowest, #50 is `P50`, #95 is `P95`, and #99 is worst-case tail `P99`).
> - **Barge-In Stop Latency & Phantom Token Ratio** $T_{\mathrm{barge}}\ (\downarrow)$, $\rho_{\mathrm{phantom}}\ (\downarrow)$: Milliseconds from cut-in onset to downlink silence, plus the share of unplayed text left behind in dialogue history.
> - **Echo Return Loss Enhancement** $\mathrm{ERLE}\ (\uparrow)$: Log ratio (`dB`) of echo power entering versus exiting the echo canceller, measured strictly during far-end-only playback.
> - **Per-Minute Unit Cost & Self-Host Breakeven** $c_{\mathrm{min}}\ (\downarrow)$, $M^*$: Full-stack cost per call minute under a fixed call profile, and the monthly volume threshold where self-hosting beats APIs.

### Chapter Core Symbol Quick-Reference

| Symbol | Meaning & Intuition | Typical Dimension / Unit |
|---|---|---|
| $L_i,\; f_i,\; m_i,\; \sigma_i$ | Hop-$i$ latency, physical floor, excess median, log-std | `ms`, `ms`, `ms`, dimensionless |
| $\Delta_{\mathrm{ovl}},\; S_{\mathrm{corr}},\; \alpha$ | Parallel overlap credit, shared congestion shock, per-hop tail rate | `ms`, `ms`, $(0, 1)$ |
| $T_{\mathrm{lead}},\; p_{\mathrm{res}},\; r_{\mathrm{spec}}$ | Speculative prefill lead, continuation false-alarm rate, cancel compute ratio | `ms`, $[0, 1]$, $(0, 1]$ |
| $t_{\mathrm{play}},\; \theta_{\mathrm{cov}},\; \eta_{\mathrm{waste}}$ | Client playback clock, word coverage threshold, barge-in TTS waste ratio | `ms`, $[0, 1]$, dimensionless |
| $\mathbf{w}[n],\; \mathbf{x}[n],\; d[n],\; \mu_{\mathrm{step}}$ | NLMS echo filter weights, far-end ref, mic capture, step size | $\mathbb{R}^{L}$, $\mathbb{R}^{L}$, scalar, $(0, 2)$ |
| $K,\; \Delta_{\mathrm{hist}},\; \xi,\; W_{\mathrm{trig}}$ | Turn count, per-turn audio history delta, cache miss factor, cap trigger | integer, tokens, $[0, 1]$, tokens |
| $B_{\mathrm{HBM}},\; \eta_{\mathrm{bw}},\; U_{\mathrm{eff}},\; H_{\mathrm{HA}},\; M^*$ | Peak HBM bandwidth, usable share, diurnal utilization, HA monthly floor, breakeven | `TB/s`, $(0, 1]$, $(0, 1]$, monthly cost, min/mo |

---

<a name="sec-10-1"></a>

## 10.1 Architecture Topologies, Orchestration Invariants & Dual-Brain Fencing

Before opening Ticket #1, map out the three topologies running real production Voice Agents today: **Cascaded Pipelines**, **Native Speech-to-Speech (Native S2S)**, and **Hybrid Dual-Brain** systems.

<a name="sec-10-1-1"></a>

### 10.1.1 Three Topologies & Disentangling Four "First-X" Latencies

Production logs routinely conflate four distinct timers. Keep them straight up front: `TTFT` (Time to First Token from the LLM), `TTFB` (Time to First Byte from streaming TTS), and `TTFA` (Time to First Audio frame from a native S2S server). By contrast, **`TTFP` / `V2V`** is the end-to-end wall-clock gap—including networks and playback buffers—that the caller actually hears.

| Engineering Axis | Standard / Optimized Cascade | Native Speech-to-Speech (Native S2S) | Hybrid Dual-Brain (Fast Forebrain + Async Planner) |
|---|---|---|---|
| **Typical V2V Latency** | `510–850 ms` (`270–480 ms` with speculative tuning) | `200–360 ms` (incl. network) | `200–400 ms` live chat; complex tools return async |
| **Paralinguistics & Emotion** | Weak (ASR transcripts drop tone & laughter) | Strong (raw waveform or codec direct) | Strong (voice forebrain hears urgency & barge-in) |
| **Compliance & PII Guardrails** | Strong (explicit text filter before TTS) | Weak (sidecar classifiers add latency) | Strong (write actions gated deterministically by planner) |
| **Multi-Step Tool Reliability** | High (frontier text LLMs excel at JSON) | Moderate–Low (interleaved JSON breaks cadence) | High (backbrain specializes in slow DB queries & workflows) |
| **Best-Fit Workload** | Regulated banking/healthcare support, budget outbound | Companions, language tutors, emotion-rich chat | Live co-pilots, complex booking tickets, multi-app ops |

Cascades buy unmatched compliance visibility at the cost of extra hops (`E10-01` sums 8 cascade medians to `785 ms` vs. 4 native S2S hops at `295 ms`—a `62%` cut). Native S2S feels effortless yet wobbles during multi-step tool calls and mid-turn revisions. Hybrid dual-brain splits millisecond voice agility from slow deterministic state writes. When comparing architectures on benchmarks ($\tau$-Voice `2603.13686`, VoiceAgentBench `2510.07978`, Audio2Tool `2604.22821`), always lock the same language, tool permissions, and user simulator.

<a name="sec-10-1-2"></a>

### 10.1.2 Four Orchestration Framework Invariants

Do not pick an orchestration framework by demo flashiness. Production uptime rests on four invariants: **media topology** (an **SFU**, Selective Forwarding Unit, relays streams without transcoding) and **frame streaming & backpressure** (throttling synthesis when playback lags). Add **atomic interruption flushing** (canceling inference, clearing buffers, and muting playback together) plus **open-source licensing** (full matrix in the [Ecosystem Dashboard](../site_en/ecosystem.html#tab-license) and [HB-04 §7.1](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-7-1)):

| Representative Framework | Underlying Media Model | Core Control Primitives & Fit |
|---|---|---|
| **LiveKit Agents** | WebRTC SFU + native SIP | `AgentSession`, played-ms truncation, pre-generation; top pick for unified WebRTC + telephony |
| **Pipecat** | Transport-agnostic frame DAG | `Frame.interruptible`, `InterruptionFrame` broadcast, Smart-Turn; best for mixing vendors |
| **TEN Framework** | Cross-language multimodal graph | `10/16 ms` TEN VAD and C++/Go high-concurrency graphs; audit non-compete license terms first |
| **Kyutai Unmute** | WebSocket / WebRTC voice shell | Streaming STT + delayed-stream 1.6B TTS wrapping any text LLM (`MIT` code, `CC-BY-4.0` weights) |
| **OpenAI Agents SDK / Google ADK** | Realtime WebRTC/WS & `LiveRequestQueue` | Native bindings to commercial duplex APIs plus async slow-thinking graphs (e.g., LangGraph) |

![Figure 10-ARCH-1: Production Voice Agent end-to-end media, orchestration, three-way rollback, and MCP transaction architecture (LiveKit / Pipecat / TEN / Unmute)](../figures_en/svg/svg_arch_ch10_voice_agent_livekit_pipecat_ten.svg)

**Figure 10-ARCH-1 (1-2-1 Architecture Breakdown)**:

- **Global backbone**: Edge transport and four orchestration control planes on the left feed `20 ms` live audio into streaming inference, memory prefetch sidecars, and idempotent MCP tools on the right, while the red interruption bus spans the stack to trigger playback-clock rollback.
- **Forward low-latency data plane**: Clients upload UDP `20 ms` Opus with PLC and AEC3 into the orchestrator (LiveKit SFU+SIP, Pipecat dual processors, TEN `10 ms` graph, or Kyutai Unmute). Streaming LLM prefill uses `EagerEOT` (saving `144 ms`) and flushes the first 4 words to `RTF ≈ 0.15` streaming TTS, while Mem0/VoiceRAG ring-time warmup and partial-STT prefetch cut memory wait to `24 ms`.
- **Red interruption & transaction control plane**: A caller cut-in carries client playback timestamp `played_ms` into the three-way Commit Barrier. The barrier flushes TTS and playback queues, truncates history by word timestamps, cancels in-flight MCP calls, bumps the `turn_id` generation fence, and silently drops stale callbacks.
- **Safety red line**: Speculative pre-generation and read-only sidecars must never invoke irreversible write actions. Always lock the `played_ms` Commit Barrier before summarizing or evicting KV cache so unplayed confirmation codes never enter long-term memory.

<a name="sec-10-1-3"></a>

### 10.1.3 `[★★ Advanced]` `Gander` Dual-Brain & the 4-Line `TaskLedger` Generation Fence

When an agent needs both full-duplex interruption grace and reliable multi-step async tools, open reference architecture **`Gander`** (`arXiv:2609.08977`; line-by-line source dissection in [HB-04 §4](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-4)) provides a textbook three-part split. A MiniCPM-o 4.5 **streaming forebrain** runs `1 s` causal audiovisual blocks inside a `128 s` sliding window, while a pluggable **async backbrain** executes slow lookups and writes. Between them sits a **`TaskLedger` generation fence** that prevents stale callbacks from talking over revised user intents.

![Figure 119: Gander forebrain-backbrain dual-system architecture and TaskLedger generation fence](../figures_en/fig119_concept_gander_dual_brain.png)

Reading Figure 119 left to right: the green forebrain ticks once per second, emitting a `listen / speak / interrupt` control token before streaming text to its speech head while passing verified ASR transcripts to tool sidecars:

$$
\underbrace{[\mathrm{audio}_t]\;[\mathrm{video}_t]}_{\text{1 s perceptual tokens}}\;\underbrace{[\mathrm{control}_t]}_{\in\{\mathrm{listen},\,\mathrm{speak},\,\mathrm{interrupt}\}}\;\underbrace{[\mathrm{text}_{t,1}]\cdots[\mathrm{text}_{t,N_t}]}_{N_t\ \text{model-chosen, may be }0} \tag{10-1}
$$

Here $\mathrm{control}_t$ arbitrates speaking turns and $N_t$ is the variable number of text tokens emitted in second $t$. The purple backbrain runs `2–15 s` external APIs asynchronously. The heart of the design sits in the red **`TaskLedger`**, where the forebrain uses three primitives: `task_start` creates a task at `gen = 1`, `task_send` either redirects the main goal (`main`, **atomically incrementing `gen += 1`**) or spawns a read-only side lookup (`fork`, leaving `gen` intact), and `task_resolve` cancels or approves. When any async callback returns, admission takes just **4 readable lines of code**:

```python
def accept_event(event, task):
    if task.status == "cancelled":
        return False  # Task cancelled: block both main and forked callbacks
    # Allow read-only forks; main callbacks must match generation
    return event.is_fork or (event.run_gen == task.gen)
```

Let $\sigma_j$ be task $j$'s lifecycle status, $g_j$ its active main generation, $r$ the callback's run generation, and $b_{\mathrm{fork}} \in \{0, 1\}$ its read-only fork flag. The generation-fence admission rule writes formally as (`E10-11`, matching Figure 119):

$$
\mathrm{Accept}(e, j) = \mathbb{I}\!\left[\sigma_j \neq \mathrm{cancelled} \;\land\; \bigl(b_{\mathrm{fork}} = 1 \;\lor\; r = g_j\bigr)\right] \tag{10-2}
$$

Here $\mathbb{I}[\cdot] \in \{0, 1\}$ is the indicator function: `1` admits callback $e$ to the forebrain queue and `0` drops it silently at the fence.

Those four lines immediately block the classic race condition. Suppose a caller asks for Tuesday flights (`gen = 1`), then interrupts one second later: *"Wait, make it Wednesday—and check my baggage allowance!"* The main goal increments to `gen = 2` while the read-only baggage lookup runs as `is_fork = True` on `run_gen = 1`. When the stale Tuesday result arrives late, `1 != 2` silently drops it at the fence, whereas the baggage fork passes because `is_fork == True`. If the caller shouts *"Never mind, cancel everything!"*, line 1 slams the gate shut globally. One **falsifiable boundary** remains: generation fencing stops stale *spoken updates*, not external payments or bookings already committed to a database, so irreversible write tools still need approval gates, idempotency keys, and compensating transactions.

---

<a name="sec-10-2"></a>

## 10.2 Solving Ticket #1: Every Hop Is Green, So Why Does `P99` Break 1 Second?

Now open **Ticket #1 (`INC-01`)**. Every single service on the dashboard—VAD, ASR, LLM, TTS, gateway—reports healthy green medians summing under `800 ms`, yet live callers hit nearly one-second stalls once every three turns. Two physical culprits drive the outage: **last-mile TCP Head-of-Line (HoL) blocking** on Wi-Fi, and **8-traffic-light tail-latency amplification**.

<a name="sec-10-2-1"></a>

### 10.2.1 Last-Mile Packet Loss: WebRTC (UDP) vs. WebSocket (TCP HoL) vs. SIP/PSTN

A traveler on café Wi-Fi finishes *"tomorrow at 10 AM"* right as the router glitches and drops `20 ms` voice packet `#3`. Live audio obeys one harsh law: **late packets are dead packets**. A packet retransmitted `200 ms` later cannot be spliced back into spoken syllables—yet TCP stalls every fresh packet waiting behind it inside kernel buffers.

During bulk file downloads, TCP quickly collects three duplicate ACKs for fast retransmit. Voice streams emit one tiny packet every `20 ms`, so losing two packets stalls TCP into a conservative retransmission timeout (RTO $\ge 200\ \mathrm{ms}$). Dropping `#3` holds packets `#4–#12`—a full **`180 ms`** of fresh speech—hostage in the queue, causing an audible freeze followed by a garbled burst. By contrast, **WebRTC (UDP + Opus PLC)** lets local Packet Loss Concealment bridge `#3` smoothly in `20 ms` while playing `#4–#8` right on schedule.

![Figure 149: Single-packet loss (#3 dropped at 120 ms RTT) voice stream comparison: TCP head-of-line blocking vs. WebRTC UDP + Opus PLC](../figures_en/fig149_concept_webrtc_udp_vs_tcp_hol.png)

Under `5%` wireless loss in `E10-04`, the gap is stark: WebRTC pins `P95` at **`80 ms`**, while WebSocket (TCP) explodes to **`248 ms` `P95`** (**`3.1×`**) and **`354 ms` `P99`**, injecting **`61` audible freezes** in a 30-second call! That dictates a strict transport division of labor:

| Transport Link | Protocol & Codec | Loss & Bandwidth Behavior | Production Role |
|---|---|---|---|
| **WebRTC** | **UDP** + **Opus** (`20 ms` frames) + ICE/STUN/TURN/DTLS/SRTP | Drops late packets + local PLC without stalling; built-in browser AEC | **Mandatory last-mile client standard** (monitor firewalls to catch silent TURN-over-TCP fallback) |
| **WebSocket** | **TCP** + PCM16 or Base64 $\mu$-law | Severe Head-of-Line blocking; one lost packet freezes the stream | Low-loss datacenter server-to-server links or telephony bridges only |
| **SIP / PSTN** | SIP + RTP; **G.711** (`8 kHz` 8-bit, `64 kbps`) | `300–3400 Hz` brick wall destroys high fricatives; supports `SIP REFER` | Landline/mobile calls (pair with **RFC 4733** out-of-band DTMF and async streaming AMD) |

<a name="sec-10-2-2"></a>

### 10.2.2 Solving Ticket #1 in 10 Seconds: The "8 Traffic Lights" Tail-Amplification Law

Even with zero packet loss, Ticket #1 still fires. Why do 8 green medians add up to a broken `P99`? Imagine **8 independent traffic lights** on your morning commute:

> Suppose your route crosses **8 intersections**. Each light is super reliable—**`95%` green**, with only a `5%` ($\alpha = 0.05$) chance of catching a long red light. What is the probability that **all 8 lights stay green** on one trip?
>
> $$
> P(\text{all-green}) = 0.95^8 \approx \mathbf{66.3\%}
> $$
>
> Flip it around: **the probability of getting stuck at least once is `1 - 66.3% = 33.7%`!** Even though every single hop passes `P95` individually, chaining 8 hops causes one in every three turns to hit a tail spike. Cutting hop count in half to 4 (Native S2S) slashes tail-hit probability nearly in half to `1 - 0.95^4 = 18.6%`.

Making matters worse, every network or GPU stage is inherently **right-skewed**: a garbage-collection pause or batch queue can stretch latency by `2.7×`, whereas physical floors prevent negative latency from canceling it out. Modeling hop $i$ as a shifted log-normal random variable $L_i = f_i + m_i \exp(Z_i)$ ($Z_i \sim \mathcal{N}(0, \sigma_i^2)$) gives exact median, mean, and variance (`E10-01`):

$$
\begin{aligned}
\mathrm{P50}_i &= f_i + m_i, \\
\mu_i &= \mathbb{E}[L_i] = f_i + m_i \exp\!\left(\frac{\sigma_i^2}{2}\right), \\
\operatorname{Var}(L_i) &= m_i^2 \left(\exp(\sigma_i^2) - 1\right)\exp(\sigma_i^2).
\end{aligned} \tag{10-3}
$$

Here $f_i$ is the physical floor, $m_i$ is the excess median above the floor, and $\sigma_i$ is log-space jitter. At $\sigma_i = 0.5$, skewness alone lifts the mean `13.3%` above the median. Chaining $M$ hops—subtracting parallel overlap $\Delta_{\mathrm{ovl}}$ and adding a shared congestion shock $\delta_s$ occurring with probability $p_s$—yields end-to-end expectation and variance (adding $p_s(1-p_s)\delta_s^2$ when congestion toggles):

$$
\begin{aligned}
\mathbb{E}[L_{\mathrm{V2V}}] &= \sum_{i=1}^{M}\left[f_i + m_i \exp\!\left(\frac{\sigma_i^2}{2}\right)\right] - \Delta_{\mathrm{ovl}} + p_s \delta_s, \\
\operatorname{Var}\!\left(\sum_{i=1}^{M} L_i\right) &= \sum_{i=1}^{M} m_i^2 \left(\exp(\sigma_i^2) - 1\right)\exp(\sigma_i^2).
\end{aligned} \tag{10-4}
$$

Here $L_{\mathrm{V2V}}$ is total voice-to-voice latency across the $M$ serial stages. Meanwhile, the exact 8-traffic-light tail-hit law is simply the complementary event formula:

$$
P(\text{at least one tail hop}) = 1 - (1 - \alpha)^M \tag{10-5}
$$

Here $\alpha$ is the single-hop tail exceedance rate and $M$ is the serial hop count.

| Critical Path Metric (`E10-02`, 6,000 Monte Carlo runs) | 8-Hop Standard Cascade | 4-Hop Native S2S | Ticket #1 Diagnosis |
|---|---:|---:|---|
| Tail-hit probability $1-0.95^M$ | **`33.7%`** | **`18.6%`** | Doubling hops nearly doubles tail hits |
| Naive sum of medians $\sum \mathrm{P50}_i$ | `785 ms` | `295 ms` | Tracking median sums hides real freezes |
| Measured `P50` / **`P95`** / **`P99`** | `803` / **`928`** / **`996 ms`** | `298` / **`344`** / **`372 ms`** | 8-hop cascade `P99` slams into the `1 s` cliff |
| `<= 800 ms` / `<= 500 ms` SLA pass rate | **`48.3%`** (`<= 800 ms`) | **`100%`** (`<= 500 ms`) | Every hop green, yet >50% of calls breach SLA |

Decomposing total variance by hop ($s_m^{\mathrm{var}} = \operatorname{Var}(L_m)/\operatorname{Var}(L_{\mathrm{V2V}})$) fingers the culprit instantly: **`llm_ttft` alone accounts for `47.1%` of total jitter**, followed by `asr_finalize` (`19.2%`), `vad_semantic_eot` (`16.7%`), and `tts_ttfb` (`12.3%`). Those top four hops represent **`95.3%`** of variance while the remaining four contribute just `4.7%`—optimize the top four first instead of micro-tuning packet framing! Note the boundary of Eq. `(10-4)`: shared upstream congestion (positive covariance) or cold-start bimodal spikes push real `P99` even higher.

![Figure 50: End-to-end V2V latency waterfalls and quantile tail amplification across standard cascades, optimized speculative cascades, and native S2S](../figures_en/fig50_ch10_v2v_latency_waterfall.png)

Figure 50 shows the fix visually: panel (a) cuts `785 ms` standard cascades to `370 ms` via optimization and `295 ms` with native S2S, while panel (b) pulls the red tail curve safely back from the `1,000 ms` hang-up cliff.

<a name="sec-10-2-3"></a>

### 10.2.3 Trimming `300 ms` Off Cascades: Speculative Prefill & Short First-Chunk TTS

Regulated workloads often require cascades for text guardrails. Two **temporal-overlap** tricks cut an 8-hop cascade from `800 ms` below `400 ms` (turn-trigger side in [Chapter 9 §9.2.2](09_full-duplex-dialogue.md#sec-9-2-2)):

1. **Speculative pre-generation (`EagerEndOfTurn`)**: Once EOT senses the caller is likely finishing, start LLM prefill $T_{\mathrm{lead}}$ early before silence expires. If the caller keeps talking (false-alarm rate $p_{\mathrm{res}}$), discard the draft at fractional cancel cost $r_{\mathrm{spec}}$:
   $$
   \Delta L_{\mathrm{eager}} = (1 - p_{\mathrm{res}})\min\!\left(T_{\mathrm{lead}},\, L_{\mathrm{TTFT}}\right), \qquad \kappa_{\mathrm{comp}} = 1 + p_{\mathrm{res}}\, r_{\mathrm{spec}} \tag{10-6}
   $$
   Here $\Delta L_{\mathrm{eager}}$ is expected latency saved and $\kappa_{\mathrm{comp}}$ is the compute multiplier. In `E10-03` ($L_{\mathrm{TTFT}}=190\ \mathrm{ms}$, $T_{\mathrm{lead}}=160\ \mathrm{ms}$, $r_{\mathrm{spec}}=0.65$), even `10%` false alarms save **`144 ms`** for just **`6.5%`** extra compute. Obey one strict rule: **speculative runs must stay strictly read-only—never fire payment, booking, or SMS tools until EOT locks final**.
2. **Short first-chunk TTS + full-sentence continuation**: Do not wait for a 14-word sentence to finish before calling TTS. Flush the first $N_1 = 4$ words to stateful streaming TTS immediately; while those four words play for `1.5 s`, the remaining 10 words synthesize comfortably in `0.86 s`, cutting first-audio latency by **`286 ms`** with zero gap:
   $$
   \Delta L_{\mathrm{chunk}} = \frac{N_{\mathrm{sent}} - N_1}{r_{\mathrm{LLM}}}, \qquad T_{\mathrm{ready},2} \le \frac{N_1}{r_{\mathrm{spk}}} \tag{10-7}
   $$
   Here $N_{\mathrm{sent}}$ is sentence length, $r_{\mathrm{LLM}}$ is generation rate, $r_{\mathrm{spk}}$ is speaking rate, and $T_{\mathrm{ready},2} = (N_{\mathrm{sent}}-N_1)\left(\tfrac{1}{r_{\mathrm{LLM}}} + \tfrac{\mathrm{RTF}}{r_{\mathrm{spk}}}\right)$ must finish before the first chunk plays out.

<a name="sec-10-2-4"></a>

### 10.2.4 Packet Loss Concealment (PLC) & the `3.4 kHz` Fricative Brick Wall

Two acoustic distortions lurk behind Tickets #1 and #3: **packet-loss clicks** and **PSTN / Bluetooth HFP `3.4 kHz` fricative erasure**.

- **Autocorrelation-gated causal PLC**: At `16 kHz`, each `20 ms` frame holds `320` samples; zero-filling a lost frame creates harsh boundary clicks. Causal PLC respects speech physics: for periodic voiced vowels, it repeats and fades the previous pitch period; for aperiodic unvoiced fricatives, copying periods creates metallic whistles, so it decays exponentially from the last sample (`E10-05` cuts boundary click error by **`75.5%`**, reaching **`98.3%`** error drop and **`+9.9 dB`** SNR gain on real speech). Modern WebRTC stacks layer **Opus DRED** neural redundancy on top, keeping speech intelligible even at `20%` loss.
- **G.711 $\mu$-law & the `3.4 kHz` brick wall**: Logarithmic companding makes 8-bit quantization steps `46×` finer near zero, boosting quiet `-32 dBFS` consonant SQNR by **`+17.5 dB`** (`E10-07`). Yet the telephony `300–3400 Hz` passband slices off `4–8 kHz` fricatives completely (**`0%`** retention in `E10-06`), explaining why *"F"* vs. *"S"* and *"fifteen"* vs. *"sixteen"* blur constantly over phone lines and legacy Bluetooth.

<details data-pdf-mode="open-compact"><summary>Derivation Note: Autocorrelation-Gated Causal PLC & ITU-T G.711 μ-Law Companding (Eqs. 10-8, 10-9)</summary>

1. **Autocorrelation-gated causal PLC (Eq. 10-8)**: Search pre-loss history for peak normalized autocorrelation $\rho_{\max}$ and pitch period $\hat{T}_0$ (burst loss count $c \ge 1$, voicing threshold $\rho_{\mathrm{th}}=0.45$):
   $$
   \rho(l) = \frac{\sum_{n} \tilde{x}[n]\,\tilde{x}[n+l]}{\sqrt{\sum_n \tilde{x}[n]^2 \sum_n \tilde{x}[n+l]^2}}, \qquad \hat{y}_{\mathrm{PLC}}[n] = \begin{cases} \gamma^{c-1}\left(1 - \beta_{\mathrm{plc}} \frac{n}{L_f}\right) x_{\mathrm{hist}}[n \bmod \hat{T}_0], & \rho_{\max} \ge \rho_{\mathrm{th}}, \\ \gamma_{\mathrm{uv}}^{c-1}\, x_{\mathrm{hist}}[-1]\, e^{-\alpha_{\mathrm{uv}} n / L_f}, & \rho_{\max} < \rho_{\mathrm{th}}. \end{cases} \tag{10-8}
   $$
2. **ITU-T G.711 $\mu$-law (Eq. 10-9)**: With $\mu = 255$ and symmetric mid-tread 8-bit quantizer $Q_8[\cdot]$ ($\mu \to 0^+$ recovers linear PCM):
   $$
   F(x) = \operatorname{sgn}(x)\frac{\ln(1 + \mu |x|)}{\ln(1 + \mu)}, \qquad \hat{x} = F^{-1}(Q_8[F(x)]) = \operatorname{sgn}(\hat{y})\frac{(1 + \mu)^{|\hat{y}|} - 1}{\mu} \tag{10-9}
   $$

</details>

![Figure 51: Comparison of 20 ms packet-loss PLC repair and Bluetooth HFP / PSTN 3.4 kHz narrowband fricative loss](../figures_en/fig51_ch10_plc_hfp_spectrum_loss.png)

Figure 51(a) shows uncompensated loss diving below `PESQ = 3.0` at `1%–5%` loss while Opus DRED holds `3.25+` at `20%`. Panel (b)'s pink fricative band reveals how the `3.4 kHz` wall wipes out high-frequency cues—lost harmonics cannot be guessed back reliably afterward, requiring telephony-tuned ASR, explicit digit confirmation, and wideband G.722/Opus negotiation wherever supported.

---

<a name="sec-10-3"></a>

## 10.3 Solving Tickets #2 & #3: Playback-Safe Transactions & Client Echo Traps

With packets flowing smoothly, turn to the two bugs that infuriate callers fastest: **memory hallucinations about words never spoken aloud (Ticket #2)** and **speakerphone self-interruption loops (Ticket #3)**.

<a name="sec-10-3-1"></a>

### 10.3.1 Non-Blocking Async Tools, Two-Tier Fillers & MCP Timing Conventions

Going silent for `2.5 s` during a flight lookup feels like a dropped call. Production agents split execution into parallel swimlanes: at `t = 0`, `search_flight` fires asynchronously, and at `0.35 s` the forebrain speaks a tier-1 filler (*"Checking tomorrow's 10 AM flights for you"*). If still pending at `2.0 s`, a tier-2 heartbeat (*"One moment, verifying seats"*) keeps the line alive until results land at `2.6 s` and queue cleanly behind the active sentence:

```text
Timeline (s)   0.0      0.35                  2.0           2.6         3.0
               |--------|---------------------|-------------|-----------|
Lane 1 Backend [=== search_flight async query (0.0 -> 2.6 s) ===]=> Result (WHEN_IDLE)
Lane 2 Voice   ..(gap)..[Tier-1 filler: Checking]..[Tier-2: Seats]->[Read fare seamlessly]
Lane 3 Risk    --------------------[If fraud alert at 1.1 s]==> INTERRUPT immediate cut-in
```

Native async tool protocols expose three scheduling modes: **`INTERRUPT`** (urgent fraud or safety alert cuts in immediately), **`WHEN_IDLE`** (normal lookup waits for clause end), and **`SILENT`** (logs quietly to CRM context without speaking). When connecting external tools over **MCP (Model Context Protocol)**, enumerate schemas during call setup rather than mid-call and keep slow calls alive with a `~0.35 s` filler plus `~3.0 s` heartbeats. Always pair MCP with §10.1.3's generation fence so revised user intents drop stale callbacks. Enforce **three-zone live PII redaction** as well: mask IDs/card numbers inline after ASR before LLM context, route RFC 4733 keypad digits directly to auth without history logging, and mute sensitive spans asynchronously in archival recordings.

<a name="sec-10-3-2"></a>

### 10.3.2 Solving Ticket #2: Played-ms Rollback & the Three-Way Safety Transaction Loop

Now dissect **Ticket #2 (`INC-02`)**: why did the agent swear it already read the 6-digit confirmation code when the traveler interrupted at `2.15 s`?

The culprit is simple speed physics: **streaming TTS and native S2S synthesize ~6× faster than human playback ($\mathrm{RTF} \approx 0.15$)**. An `8.0 s`, `24`-word reply ending with the confirmation code finishes generating in **`1.2 s`**, gets committed straight into server chat history, and floods the client playback buffer. When the caller cuts in at `2.15 s`, the client flushes the remaining `5.85 s` of audio—yet `18` unheard words (`75%` of the reply!) stay frozen in server history as **"Phantom Context."**

To purge phantom context, truncate history at interruption using the client's true playback clock $t_{\mathrm{play}} = t_{\mathrm{barge}} + t_{\mathrm{flush}}$. Two production contracts dominate: **millisecond coverage rollback** (e.g., OpenAI `conversation.item.truncate` with `audio_end_ms`, retaining words played past coverage $\theta_{\mathrm{cov}} = 50\%$) and **chunk-receipt rollback** (e.g., Twilio `mark` + `clear`, keeping only fully acknowledged audio chunks and discarding any half-played chunk conservatively):

$$
\begin{aligned}
\mathcal{H}_{\mathrm{ms}}(t_{\mathrm{play}}) &= \left\{\, m \;\middle|\; \frac{\max\!\left(0,\,\min(t_{\mathrm{play}}, t_m^{\mathrm{end}}) - t_m^{\mathrm{start}}\right)}{t_m^{\mathrm{end}} - t_m^{\mathrm{start}}} \ge \theta_{\mathrm{cov}} \,\right\}, \\
\mathcal{H}_{\mathrm{mark}}(t_{\mathrm{play}}) &= \left\{\, m \;\middle|\; \max_{k:\,\mathrm{mark}(k)=\mathrm{mark}(m)} t_k^{\mathrm{end}} \le t_{\mathrm{play}} \,\right\}.
\end{aligned} \tag{10-10}
$$

Here $t_m^{\mathrm{start}}$ and $t_m^{\mathrm{end}}$ are word $m$'s playback timestamps and $\mathcal{H}_{\mathrm{ms}}, \mathcal{H}_{\mathrm{mark}}$ are the surviving word sets. Fast pre-buffering also creates a real billing cost quantified by the **barge-in TTS waste ratio** (`E10-09` interrupts a `24`-word / `110`-char reply at `2.15 s`: only `6` words / `34` chars reached the ear—`4` words under chunk-receipt—yielding `(110 - 34) / 34 = 223.5%` waste!):

$$
\eta_{\mathrm{waste}} = \frac{C_{\mathrm{synth}} - C_{\mathrm{heard}}}{C_{\mathrm{heard}}} \tag{10-11}
$$

Here $C_{\mathrm{synth}}$ is synthesized characters and $C_{\mathrm{heard}}$ is actually played characters.

> **Case-02 · Production JSON Diff Walkthrough (22-char pre-generated reply truncated to 8 chars on barge-in)**: Suppose turn `turn_id = 14` streams a 22-character confirmation (`"Wed 10AM, code 839201."`, total playback `6.6 s` at `300 ms/char`) inside `1.1 s` of synthesis. The caller cuts in right after character 8 (`played_ms = 2,420 ms`) with *"No, move it to Thursday afternoon!"* Under Eq. `(10-10)` with $\theta_{\mathrm{cov}} = 50\%$, character 8 ends at `2,400 ms` and stays, while character 9 played only `20 / 300 = 6.7% < 50%` and is cut along with the 14-character phantom tail. Bumping `turn_id` to `15` simultaneously drops the stale MCP callback.

```diff
--- before_rollback (unrolled: 14 phantom chars left in context)
+++ after_rollback  (word-timestamp cut at played_ms=2420 ms + turn_id=15 fence)
 {
-  "turn_id": 14,
+  "turn_id": 15,
   "messages": [
     {"role": "user", "content": "Move my flight to Wednesday morning."},
-    {"role": "assistant", "content": "Wed 10AM, code 839201.", "truncated": false}
+    {"role": "assistant", "content": "Wed 10AM", "truncated": true, "played_ms": 2420},
+    {"role": "user", "content": "No, move it to Thursday afternoon!"}
   ],
+  "late_mcp_callback": {
+    "tool": "issue_boarding_pass", "call_turn_id": 14, "idempotency_key": "bk-14",
+    "action": "DROP_STALE_GEN (14 != 15)"
+  }
 }
```

> **Stereo Barge-In Listening Check**: Put on headphones and play [duplex_bargein_yield_stereo.wav](../assets/audio/v2/scenes/duplex_bargein_yield_stereo.wav) (`16 kHz` stereo, `6.67 s`). The left channel carries the caller's interruption while the right channel captures the assistant yielding mid-utterance—tracing the exact physical boundary where playback halts, `played_ms` reports back, and the server trims the unheard tail.
>
> Watch two field traps: (1) Twilio echoes back cleared pending `mark` events after `clear`, so freeze the acknowledged prefix *before* sending `clear`; (2) when TTS omits word timestamps and you interpolate linearly by character count, speaking-rate swings can misplace confirmation digits by `150–300 ms`.

#### Mandatory Architectural Invariant: The Three-Way Safety Transaction Loop (EOT + `played_ms` Rollback + Context Compression/Summarization & KV Eviction)

Stopping at Eq. `(10-10)` only wins half the battle. In a 20- to 40-turn production call, three memory-mutating subsystems run side by side: **(1) the EOT / barge-in arbiter**, **(2) the `played_ms` playback rollback controller**, and **(3) the context compressor / summarizer & KV-cache evictor** keeping VRAM and $O(K^2)$ bills under control.

Wiring those three as uncoordinated async callbacks breeds a nastier outage than ordinary phantom context: **permanent memory poisoning**. Imagine an 8-second reply containing a confirmation code finishes generating into the buffer; before playback reaches second 2, a background sliding-window compaction coroutine fires, summarizes the whole reply into *"Confirmed code 839201 with caller,"* and evicts the raw audio KV blocks. Half a second later the caller barges in—even if `played_ms` rollback deletes the raw turn bubble, that fabricated summary is already baked into permanent memory and can never be washed out!

Production Voice Agents therefore weld all three subsystems into one **strictly serialized, non-reorderable Three-Way Safety Transaction Loop**:

```text
[1. EOT / Barge-In Fires] ──▶ Halt Playback & Pause Compaction Coroutine (Lock & Flush)
        │
        ▼
[2. played_ms Rollback]   ──▶ Trim Phantom Words + Bump Tool Generation
                              ──▶ Advance Irreversible Commit Barrier
        │
        ▼  (Open ONLY to confirmed history strictly behind the Commit Barrier!)
[3. Compact & Evict KV]   ──▶ Downcast Old Audio to Text Transcript
                              ──▶ Extract Structured Facts
                              ──▶ Evict Old KV (Keep Pinned Prefix)
```

Three non-negotiable engineering invariants govern this loop:

1. **Lock Before Truncating (`EOT -> Lock`)**: The instant EOT or barge-in arbitration triggers, halt downlink audio, sample final `played_ms` (or freeze confirmed `mark` receipts), and acquire a write lock pausing background compaction so no sliding-window trimmer can touch the active turn.
2. **Rollback Sets the Irreversible Commit Barrier (`played_ms -> Commit Barrier`)**: Truncate unplayed phantom text and audio buffers via Eq. `(10-10)`, bump the tool generation fence, and advance the global read-only **Commit Barrier** to the client-verified playback boundary. **Anything ahead of the Commit Barrier (unplayed confirmation buffers) remains *uncommitted* and is strictly barred from permanent summarization, vector indexing, or long-term memory extraction.**
3. **Atomic Downcast, Summarization & KV Eviction Behind the Barrier (`Compact & Evict`)**: Only after the Commit Barrier advances may compaction process stale turns strictly behind it in one atomic checkpoint—first downcasting expensive raw audio tokens into compact text transcripts (keeping concise paralinguistic tags like `[tone:urgent]` when needed), next distilling older turns into structured fact summaries (order IDs, dates, constraints), and finally evicting those summarized segments from GPU KV cache while keeping the pinned system prefix intact to preserve cache hit rates and prevent dirty memory solidification.

Use this review table to catch ordering violations before they ship:

| Reversed / Unsafe Ordering | Real Production Outage Triggered | How the Three-Way Transaction Prevents It |
|---|---|---|
| **Summarize / trim window *before* `played_ms` rollback** | Unplayed confirmation codes get baked permanently into summaries or long-term memory | Commit Barrier advances first; unplayed buffers never enter permanent summaries |
| **Evict GPU KV cache *without* downcasting old audio to text** | Next turn re-prefills full raw audio history, spiking both latency and token bills | Binds audio-to-text downcast, fact summary, and KV eviction at one post-barrier commit point |
| **Run lock-free sliding-window trimming during live playback** | Races with barge-in rollback, corrupting turn boundaries, speaker roles, or tool receipts | EOT write lock suspends compaction until rollback finalizes and releases the barrier |

![Figure 120: Post-barge-in context rollback state machine by played milliseconds and phantom token purging](../figures_en/fig120_concept_bargein_rollback_state.png)

Figure 120(a) closes Ticket #2 by tracing a `4.0 s` reply interrupted at `1,600 ms` through four rollback stages (purging `60%` phantom text). Panel (b) leads straight into Ticket #3—the miswired browser audio path that severs echo cancellation.

<a name="sec-10-3-3"></a>

### 10.3.3 Solving Ticket #3: Chromium Bug 687574, NLMS Echo Cancellation & Bluetooth Narrowband Reefs

Now crack **Ticket #3 (`INC-03`)**: why does switching a laptop to speakers trap the assistant in an endless self-interruption loop?

Picture a browser audio stack as a **three-station restaurant**: the **UI Main Thread** is the front-of-house host (draws pixels, never touches PCM), and the **Web Worker** is the prep kitchen (handles sockets and anti-aliased resampling). The **`AudioWorklet`** is the high-priority stove (`128`-sample quanta = `2.67 ms` at `48 kHz`, zero heap allocations inside `process()`). Drop the deprecated main-thread `ScriptProcessorNode`, pass audio between Worker and Worklet via lock-free `SharedArrayBuffer + Atomics` rings, and call `await audioCtx.resume()` synchronously inside a user tap gesture to escape iOS Safari suspend deadlocks.

Ticket #3's root cause is wiring `AudioWorklet` straight into `audioContext.destination`—triggering classic **Chromium Bug 687574**: Chromium's built-in `libwebrtc` AEC3 receives zero playback reference from WebAudio (`ERLE ≈ 0 dB`). Even 5% speaker bleed trips VAD and locks the agent into a **self-barge-in loop**. Only two clean fixes exist: play audio through native WebRTC `RTCPeerConnection` tracks, or route WebAudio into a `MediaStreamAudioDestinationNode` attached to a hidden yet **unmuted (`muted = false`)** `<audio>` element.

Under the hood, echo cancellation runs a **Normalized Least Mean Squares (NLMS)** adaptive filter $\mathbf{w}[n]$ estimating room impulse response $\mathbf{h}$ from loudspeaker to microphone, subtracting predicted echo from mic signal $d[n]$ (`E10-08`):

$$
e[n] = d[n] - \mathbf{w}^\top[n]\,\mathbf{x}[n], \qquad \mathbf{w}[n+1] = \mathbf{w}[n] + \frac{\mu_{\mathrm{step}}}{\|\mathbf{x}[n]\|_2^2 + \varepsilon}\, e[n]\,\mathbf{x}[n] \tag{10-12}
$$

Here $\mathbf{w}^\top[n]\mathbf{x}[n]$ is predicted echo, $e[n]$ is the residual near-end signal, $\mathbf{x}[n]$ is the far-end reference vector, and dividing by $\|\mathbf{x}[n]\|_2^2 + \varepsilon$ keeps step size $\mu_{\mathrm{step}} \in (0, 2)$ (typically `0.15–0.60`) stable across loud peaks and silent pauses.

During **double-talk** (user interrupting while playback runs), loud near-end speech $s[n]$ enters $e[n]$ and blows up the filter weights unless adaptation freezes! Test a 1-tap channel ($h=0.5$, $\mu=0.5$, $x=1$): over 3 echo-only steps, $w$ converges smoothly from `0` to `0.44` near `0.5`; on step 4 the caller shouts $s=2.0$—unfrozen NLMS rockets $w$ to `1.47`, wrecking the filter, whereas a **Geigel Double-Talk Detector (DTD)** freezes updates instantly and holds `0.44`! Severing the AEC reference triggers false self-barge-ins on **`53.2%`** of playback frames in the `E10-08` synthetic probe (`echo_gain = 0.40`) and **`88.1%`** (`59/67` frames) on the real-speech track `ch12_aec_echo_bleed.wav` (`echo_gain = 0.52`), while `22 dB` AEC3 drives false barge-ins to zero. A 48-tap NLMS filter reaches `29.1 dB` ERLE; raise barge-in thresholds slightly during the first `1.5 s` of its `2–5 s` cold-start warmup, and pair lightweight `DTLN-aec` for nonlinear speaker distortion.

The second half of Ticket #3—blurred digits on Bluetooth earbuds—comes from classic Bluetooth's profile split. Music streams over wideband one-way **A2DP (`44.1/48 kHz`)**; the moment any app opens the Bluetooth microphone, the OS forces mono hands-free **HFP** mode:

| Bluetooth Voice Profile | Effective Passband | Typical Stack Latency | Impact on Voice Agents |
|---|---|---|---|
| **HFP 1.5 (CVSD)** | `8 kHz` · `300–3400 Hz` | `100–200 ms` | Tinny sound + zero high fricatives; digit/spelling errors spike |
| **HFP 1.6–1.8 (mSBC)** | `16 kHz` · `50–7000 Hz` | `80–150 ms+` | Usable intelligibility; upper harmonics still dulled |
| **LE Audio / HFP 1.9 (LC3-SWB)** | `32–48 kHz` · up to `16 kHz` | **`20–30 ms`** | Near-transparent voice & strong PLC; cross-device adoption still rolling out |

Two mobile quirks also bite regularly: on **iOS**, hardware AEC requires `AVAudioSession` configured as `.playAndRecord + .voiceChat + .defaultToSpeaker` (`.default` silently disables hardware AEC), and WKWebView track switches need fresh `MediaStream` teardown/recreation; on **Android**, certain OEM ROMs in `MODE_IN_COMMUNICATION` suppress loud near-end barge-ins as echo, requiring a native audio bridge.

**Three Must-Hear Distortion Check-Ins (6 shared-gain `16 kHz` real-speech clips; lower volume first)**:

| Distortion Scenario & Clip | Key Listening & Quantitative Finding |
|---|---|
| **Baseline**: [ch12_clean_16k_wideband.wav](../codes/chapters/ch12/audio/ch12_clean_16k_wideband.wav) | Crisp `16 kHz` wideband speech; high-band fricative energy share `15.6%` |
| **Check 1 · Loss repair**: [ch12_loss5_zerofill.wav](../codes/chapters/ch12/audio/ch12_loss5_zerofill.wav) vs. [ch12_loss5_linear_plc.wav](../codes/chapters/ch12/audio/ch12_loss5_linear_plc.wav) | Under `5%` burst loss, causal linear PLC cuts click error **`98.3%`** and lifts SNR **`+9.9 dB`** (`17.5 → 27.3 dB`) |
| **Check 2 · Narrowband wall**: [ch12_bluetooth_hfp_cvsd_8k.wav](../codes/chapters/ch12/audio/ch12_bluetooth_hfp_cvsd_8k.wav) / [ch12_pstn_g711_mulaw_3k4.wav](../codes/chapters/ch12/audio/ch12_pstn_g711_mulaw_3k4.wav) | Bluetooth HFP CVSD and PSTN `3.4 kHz` wipe fricative retention to **`0%`**, instantly muffling consonants |
| **Check 3 · Browser self-loop**: [ch12_aec_echo_bleed.wav](../codes/chapters/ch12/audio/ch12_aec_echo_bleed.wav) | Reproduces Chromium Bug 687574 speaker bleed: **`88.1%`** (`59/67` frames, `echo_gain = 0.52`) trigger false self-barge-ins (vs. `53.2%` in `E10-08` at `echo_gain = 0.40`) |

![Figure 10-SVG-1: Browser AEC / Bluetooth HFP pitfalls and multi-turn O(K^2) cost window capping](../figures_en/svg/svg_ch10_browser_aec_pitfalls.svg)

Figure 10-SVG-1 wraps up Ticket #3 on top (browser audio rewiring + Bluetooth narrowband) and opens finance's spreadsheet on the bottom—showing how uncapped multi-turn audio history drives costs up quadratically.

---

<a name="sec-10-4"></a>

## 10.4 Dimensionless Three-Track Cost Economics & Elementary Integer Breakeven Math

With every reliability ticket closed, unit economics decides whether the service survives. Vendor list prices, promotional tiers, and API deprecation calendars churn every few months and never belong hardcoded in textbook prose—**for live commercial rates, vendor comparisons, and API sunset countdowns, use [Ecosystem Dashboard (`ecosystem.html`) Tab 2](../site_en/ecosystem.html#tab-pricing) and [Lab 4 Section 04](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en)**. Here we focus on three timeless billing laws: **asymmetric cascade cost shares**, **multi-turn $O(K^2)$ compounding**, and **self-hosted GPU bandwidth walls & breakeven thresholds**.

<a name="sec-10-4-1"></a>

### 10.4.1 Asymmetric Cost Structure of Cascaded Pipelines

Take a standard **5-minute, 10-turn** support call (`30 s` per turn: `40%` user speech, `40%` agent speech, `20%` silence), with text system prompt $P_0 = 1{,}000$ tokens and per-turn growth $\Delta_{\mathrm{txt}} = 100$ tokens. Total per-minute cascade cost combines four stages billed on completely different meters (`E10-12`):

$$
\begin{aligned}
I_{\mathrm{txt}}(K) &= K P_0 + \frac{K(K-1)}{2}\,\Delta_{\mathrm{txt}}, \\
c_{\mathrm{casc}} &= c_{\mathrm{STT}} + \frac{I_{\mathrm{unc}}\, p_{\mathrm{in}} + I_{\mathrm{cac}}\, p_{\mathrm{cac}} + O_{\mathrm{txt}}\, p_{\mathrm{out}}}{10^6\, T_{\mathrm{call}}} + \frac{\rho_{\mathrm{talk}}\, R_{\mathrm{char}}\,(1 + \eta_{\mathrm{waste}})}{1000}\, p_{\mathrm{TTS}} + c_{\mathrm{trans}}.
\end{aligned} \tag{10-13}
$$

Here $I_{\mathrm{txt}}(K)$ is cumulative text input tokens across $K$ turns (split into uncached $I_{\mathrm{unc}}$ and cached $I_{\mathrm{cac}}$), $O_{\mathrm{txt}}$ is output tokens, $\rho_{\mathrm{talk}}$ is agent talk share, $R_{\mathrm{char}}$ is speaking character rate, and $c_{\mathrm{STT}}, c_{\mathrm{trans}}$ are streaming STT and transport per-minute rates. The resulting breakdown surprises almost every first-time voice engineer:

- **Text LLM is the cheapest piece (often under `2%` of total cost)**: Even `14,500` cumulative input tokens across 10 turns cost pennies once prefix caching hits.
- **Streaming TTS dominates (`45%–65%` of the bill)**: Billed per synthesized character—plus `20%–35%` pre-buffer waste on frequent barge-ins (Eq. `10-11`). Tightening TTS pre-buffering saves far more than trimming LLM verbosity.
- **Hidden line items are streaming STT and PSTN telephony**: Streaming STT usually meters **total connected duration (including silence and hold time)** rather than spoken seconds, while PSTN trunks often rank #2 right behind TTS.

<a name="sec-10-4-2"></a>

### 10.4.2 Three Commercial Billing Tracks & Multi-Turn $O(K^2)$ Compounding

Across native speech models, the industry has converged onto **three independent billing tracks**:

- **Track 1: Token + Prefix Caching** (metered by input/output audio and text tokens, relying on implicit or explicit prefix caching to flatten replayed history);
- **Track 2: Linear Per-Second Duplex** (flat per-minute active and standby billing that eliminates quadratic turn growth, metering deep reasoning separately);
- **Track 3: Self-Hosted GPU Amortization** (governed by HBM bandwidth walls and integer breakeven thresholds below).

Why do Track-1 bills explode on long calls without heavy caching or sliding-window compression? Each turn appends $\Delta_{\mathrm{hist}} = \delta_{\mathrm{in}} + \delta_{\mathrm{out}}$ audio tokens to history, so turn $k$ replays all $k-1$ prior turns—`0+1+2+3 = 6` history chunks across 4 turns, `45` across 10 turns, and **`780`** across 40 turns, obeying the exact triangular sum (`E10-13`):

$$
I_{\mathrm{audio}}(K) = \underbrace{K\,\delta_{\mathrm{in}}}_{\text{fresh audio in}} + \underbrace{\sum_{k=1}^{K}(k-1)\,\Delta_{\mathrm{hist}}}_{\text{re-sent audio history}} = K\,\delta_{\mathrm{in}} + \frac{K(K-1)}{2}\,\Delta_{\mathrm{hist}} \tag{10-14}
$$

Here $I_{\mathrm{audio}}(K)$ is cumulative audio input tokens across $K$ turns. Introducing prefix-cache invalidation factor $\xi \in [0, 1]$ (`0` = 100% cache hit, `1` = 100% miss), total audio token spend across $K$ turns is:

$$
C_{\mathrm{audio}}(K;\,\xi) = \frac{1}{10^6}\!\left[ K\left(\delta_{\mathrm{in}} p_{\mathrm{in}} + \delta_{\mathrm{out}} p_{\mathrm{out}}\right) + \frac{K(K-1)}{2}\,\Delta_{\mathrm{hist}}\,\Big((1-\xi)p_{\mathrm{cac}} + \xi\, p_{\mathrm{in}}\Big) \right] \tag{10-15}
$$

Here $p_{\mathrm{in}}, p_{\mathrm{cac}}, p_{\mathrm{out}}$ are uncached input, cached input, and output audio token prices. Equation `(10-15)` hides one of production's costliest one-line bugs: **injecting a live wall-clock timestamp at the start of the system prompt busts the prefix hash every turn ($\xi: 0 \to 1$), inflating a 10-turn call `3.5×`—and nearly `8×` on a chatty 25-turn session!**

For long sessions or uncached endpoints, pair §10.3.2's Commit Barrier with **sliding-window capping (`contextWindowCompression`)**. Once history reaches trigger $W_{\mathrm{trig}}$ (at turn $K_c = \lfloor(W_{\mathrm{trig}}-P_0)/\Delta_{\mathrm{hist}}\rfloor + 1$), trim back to window $W_{\mathrm{win}}$ so quadratic replay flattens into a linear bound (`E10-14` cuts 40-turn replay from `819k` to `527k` tokens, saving **`32%`** total cost):

$$
I_{\mathrm{hist}}^{\mathrm{comp}}(K) \le \frac{K_c(K_c-1)}{2}\,\Delta_{\mathrm{hist}} + (K - K_c)\,(W_{\mathrm{trig}} - P_0), \qquad K > K_c \tag{10-16}
$$

Here $I_{\mathrm{hist}}^{\mathrm{comp}}(K)$ is the compressed cumulative history token count past trigger turn $K_c$.

![Figure 52: Three-track billing curves (uncached O(K^2) dashed warning, 95% cached near-linear solid, and flat per-second line) and unit-cost profiles](../figures_en/fig52_ch10_quadratic_billing_curves.png)

Figure 52 visualizes how the three billing tracks diverge: uncached or cache-busted calls (dashed) climb steeply with turn count $K$, high-hit prefix caching (solid green/gold) flattens the slope, and per-second billing (flat horizontal line) stays completely immune to turn count. Plug current vendor rates directly into [ecosystem.html Tab 2](../site_en/ecosystem.html#tab-pricing) or Lab 4 below.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en&embed=1" data-sim-title="Lab 4 Micro-Simulator: Voice Agent Three-Track Cost Calculator & Dual-H100 Breakeven">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 4 Three-Track Cost Calculator &amp; Dual-H100 HA Floor Lab (Scroll to Section 04)
      <span class="sim-embed-sub">Drag monthly minutes M, turns K, and cache hit status to compare token, per-second, and dual-GPU HA breakeven curves</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-10-4-3"></a>

### 10.4.3 Track 3: Self-Hosted GPU Bandwidth Walls, Permanent-Loss Zones & Integer Breakeven Math

Many teams divide a GPU's hourly rent by peak synthetic concurrency, spot an enticing "floor rate," rush into self-hosting, and hemorrhage cash for months. Honest self-host accounting must clear two hard walls: **HBM memory bandwidth** and **diurnal high-availability (HA) fixed overhead**.

Streaming voice decoding reads the entire model weights $W_{\mathrm{model}}$ out of HBM on every decode step—making it **memory-bandwidth bound** (full Roofline derivation in [Chapter 14 §14.1](14_streaming-serving-edge.md#sec-14-1)). Single-step weight read time is bounded below by peak HBM bandwidth $B_{\mathrm{HBM}}$ and usable efficiency $\eta_{\mathrm{bw}}$:

$$
t_{\mathrm{read}} = \frac{W_{\mathrm{model}}}{\eta_{\mathrm{bw}}\, B_{\mathrm{HBM}}} \tag{10-17}
$$

Here $t_{\mathrm{read}}$ is the minimum per-step weight-transfer time. Accounting for diurnal peak-to-trough utilization $U_{\mathrm{eff}}$ (real call traffic swings `3:1–5:1`, averaging `~35%` utilization), cross-AZ dual-GPU HA monthly floor $H_{\mathrm{HA}} = 730\, N_{\mathrm{HA}}\, C_{\mathrm{GPU}}$, and monthly ops overhead $F_{\mathrm{ops}}$, self-hosted per-minute cost and breakeven volume $M^*$ follow (`E10-15`):

$$
\begin{aligned}
c_{\mathrm{self}}(M) &= \max\!\left(\frac{C_{\mathrm{GPU}}}{60\, K_{\max}(\mathrm{SLA})\, U_{\mathrm{eff}}},\; \frac{730\, N_{\mathrm{HA}}\, C_{\mathrm{GPU}}}{M}\right) + c_{\mathrm{trans}} + \frac{F_{\mathrm{ops}}}{M}, \\
M^* &= \max\!\left(\frac{F_{\mathrm{ops}}}{c_{\mathrm{API}}-c_{\mathrm{comp}}-c_{\mathrm{trans}}},\; \frac{F_{\mathrm{ops}}+H_{\mathrm{HA}}}{c_{\mathrm{API}}-c_{\mathrm{trans}}}\right),\qquad c_{\mathrm{API}}>c_{\mathrm{comp}}+c_{\mathrm{trans}}.
\end{aligned} \tag{10-18}
$$

Here $C_{\mathrm{GPU}}$ is hourly GPU cost, $K_{\max}(\mathrm{SLA})$ is SLA-safe concurrent streams per GPU, $c_{\mathrm{comp}}$ is variable compute per minute, and $c_{\mathrm{API}}$ is the benchmark API rate. Equation `(10-18)` delivers two sobering laws:

1. **The permanent-loss zone ($c_{\mathrm{API}} \le c_{\mathrm{comp}} + c_{\mathrm{trans}}$)**: When per-GPU concurrency is too low so variable compute plus transport already exceeds the API price, the denominator turns non-positive and $M^* = +\infty$—**the more calls you run, the more money you lose**. Unquantized FP16 lockstep full-duplex models fall straight into this trap: reading a 7B backbone plus 16 depth steps even during silence caps an H100 around `4–5` safe streams. Switching to decoupled FP8 quantization plus idle-listen continuous batching (such as `vLLM-Omni`) pushes single-GPU capacity to `~42` streams (`~10×` gain), cutting compute cost by an order of magnitude and escaping the permanent-loss zone.
2. **Elementary-school integer breakeven math**: Once outside the permanent-loss zone, whenever monthly traffic sits below the dual-GPU HA capacity floor, compute is already paid by fixed monthly overhead—turning breakeven into mental division:
   > **Monthly fixed floor (dual-GPU HA hardware + dedicated ops) `~USD 20,000` ÷ net per-minute savings over commercial API `~USD 0.03` $\approx$ `670,000 minutes/month`!**
   > (Roughly `15` average concurrent calls, or `~50` at evening peak; test live cloud prices and non-redundant allocations anytime in [ecosystem.html Tab 2](../site_en/ecosystem.html#tab-pricing) and `E10-15`.)

Below that threshold—say a startup running `50,000` minutes/month—the dual-GPU HA floor alone destroys unit economics. Regulated banks, hospitals, and agencies self-host at low volume for data residency, domain fine-tuning, or immunity to external API outages, never for headline cost savings.

![Figure 53: Self-hosted H100 FP16 vs. decoupled FP8 vLLM-Omni breakeven curves as a function of monthly call minutes](../figures_en/fig53_ch10_selfhost_breakeven_scale.png)

Figure 53(a) contrasts both trajectories starkly: FP16 lockstep stays trapped above the permanent-loss floor, while decoupled FP8 batching steadily undercuts commercial tiers as volume scales. Panel (b) proves that jumping from `4.5` to `42` streams per GPU is what slashes marginal compute by nearly 10×.

---

<a name="sec-10-5"></a>

## 10.5 `[★★ Advanced]` `<100 ms` Persistent Memory & Dual-Channel Forensic QA

With latency, transactions, echo, and unit economics aligned, two final pillars keep a production Voice Agent trustworthy month after month: **cross-session memory that never stalls first audio**, and a **4-tier automated voice QA pyramid** that exposes server-side blind spots. As *Mind the Gap!* (`arXiv:2502.15919`) proved, static text benchmarks poorly predict real interactive voice quality—every release needs real dual-channel audio regression.

![Figure 121: Voice Agent 4-tier automated voice QA pyramid and dual-channel stereo forensic feedback loop](../figures_en/fig121_concept_voice_agent_4tier_qa.png)

Figure 121 arranges QA by rising cost—zero-API-cost text and local synthetic audio CI at the bottom, noisy weak-network adversarial simulations pre-release, and synchronized edge stereo recording in production—with the bottom green feedback loop turning anonymized production incidents into permanent regression fixtures.

<details data-pdf-mode="open-compact"><summary>Advanced Practice: &lt;100 ms Speculative Memory Prefetch, Compliance Red Lines &amp; Stereo Forensic Equations (Eqs. 10-19 – 10-21)</summary>

#### 1. Four Steps to Keep Memory Lookup Under `<100 ms` (`E10-16`)

Whether backed by Mem0, temporal knowledge graphs like Zep/Graphiti (`2501.13956`), or paged memory like Letta (`2310.08560`), voice calls cannot wait `150+ ms` synchronously after the caller stops speaking. Combine four mechanisms: (1) **ring-time warmup** loading user profiles and open tickets; (2) **edge KV preference slots** (`<5 ms` locale/rate reads); (3) **async post-call extraction** (zero live blocking); and (4) **partial-STT speculative prefetch**—launching lookup $T_{\mathrm{lead}}$ early on stable ASR prefixes so hits read local RAM in $L_{\mathrm{ram}} \approx 1\ \mathrm{ms}$:

$$
\mathbb{E}\!\left[L_{\mathrm{mem,eff}}\right] = p_{\mathrm{hit}}\,\max\!\left(L_{\mathrm{ram}},\; L_{\mathrm{query}} - T_{\mathrm{lead}}\right) + (1 - p_{\mathrm{hit}})\, L_{\mathrm{query}} \tag{10-19}
$$

With $L_{\mathrm{query}}=155\ \mathrm{ms}$, $T_{\mathrm{lead}}=450\ \mathrm{ms}$, and $L_{\mathrm{ram}}=1\ \mathrm{ms}$, an `85%` prefetch hit rate trims mean synchronous wait to **`24 ms`** (`86%` under `100 ms`). Emerging Voice RAG pipelines (`VoiceAgentRAG` `2603.02206`, `SpeechRAG` `2412.16500`, `WavRAG` `2502.14727`) retrieve directly from audio without transcripts. Observe strict **voiceprint compliance red lines**: extracting speaker embeddings to recognize repeat callers triggers biometric privacy statutes. Illinois BIPA requires written consent and retention schedules, GDPR requires explicit consent with cascading deletion, and the EU AI Act bans workplace emotion inference while mandating synthetic disclosure and watermarking ([Chapter 16](16_safety-watermarking-privacy.md)).

#### 2. Split Backchannel/Barge-In Scoring & Independent Stereo Referee (`E10-17`, `E10-18`)

Pre-release adversarial simulation (Tier 3) must separate backchannel false-stop rate $\mathrm{FSR}_{\mathrm{bc}}$ from true barge-in recall $\mathrm{TPR}_{\mathrm{bi}}$ (`E10-17` hits `5.0%` false stops with `96.5%` true recall at threshold `0.55`):

$$
\mathrm{FSR}_{\mathrm{bc}}(\theta_{\mathrm{int}}) = \frac{1}{N_{\mathrm{bc}}}\sum_{i=1}^{N_{\mathrm{bc}}}\mathbb{I}\!\left[s_i^{\mathrm{bc}} \ge \theta_{\mathrm{int}}\right], \qquad \mathrm{TPR}_{\mathrm{bi}}(\theta_{\mathrm{int}}) = \frac{1}{N_{\mathrm{bi}}}\sum_{j=1}^{N_{\mathrm{bi}}}\mathbb{I}\!\left[s_j^{\mathrm{bi}} \ge \theta_{\mathrm{int}}\right] \tag{10-20}
$$

Server-side OTel spans cannot see public network transit, client jitter buffers, or sound-card rendering. Recording synchronized stereo ground truth at the edge bridge—left `Ch0` (caller uplink) and right `Ch1` (agent downlink playback)—lets a `10 ms`-hop energy referee measure physical reality and server blind spot $\Delta_{\mathrm{blind}}$:

$$
\begin{aligned}
L_{\mathrm{V2V}}^{\mathrm{true}} &= t_{\mathrm{on}}^{(\mathrm{Ch1},\,1)} - t_{\mathrm{off}}^{(\mathrm{Ch0},\,1)}, \qquad
\Delta_{\mathrm{blind}} = L_{\mathrm{V2V}}^{\mathrm{true}} - L_{\mathrm{V2V}}^{\mathrm{OTel}}, \\
T_{\mathrm{barge}}^{\mathrm{true}} &= t_{\mathrm{off}}^{(\mathrm{Ch1},\,1)} - t_{\mathrm{on}}^{(\mathrm{Ch0},\,2)}, \qquad
T_{\mathrm{ovl}} = \Delta t_{\mathrm{hop}} \sum_{m} \mathbb{I}\!\left[E_m^{(\mathrm{Ch0})} \ge \theta_E \;\land\; E_m^{(\mathrm{Ch1})} \ge \theta_E\right].
\end{aligned} \tag{10-21}
$$

On `E10-18`'s dual-track ruler, true first audio at `560 ms` minus server OTel's `450 ms` immediately pins down a **`110 ms`** hidden client-buffer blind spot alongside `220 ms` true barge-in stop latency and `220 ms` double-talk overlap.

</details>

<a id="omni-mini-7"></a>

> **Omni-Mini Zero-GPU Relay Station 7 / 9 (Day 10 Milestone · `played_ms` Phantom Context Rollback $\to$ Straight to HB-07 Stage A)**: Continuing from [Station 6](09_full-duplex-dialogue.md#omni-mini-6), verify `.venv/bin/python -m codes.chapters.ch12.chapter12_experiments --exercise E10-09`, complete `todo_e12_01_v2v_latency_budget` and `todo_e12_09_played_ms_context_rollback` in `codes/chapters/ch12/student/stubs.py`, run through [HB-07 Stage A](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md#ws-01), and advance to [Chapter 12 · Station 8a](12_multimodal-sft-and-preference.md#omni-mini-8a).

---

<a name="sec-10-6"></a>

## 10.6 Failure-Boundary Summary & 18 Zero-GPU Exercises (E10-01 – E10-18)

<a name="sec-10-6-1"></a>

### 10.6.1 Master Failure-Boundary Table of Core Engineering Mechanisms

| System Mechanism | Valid Regime | Falsifiable One-Line Failure Boundary | Engineering Remedy / Alternative |
|---|---|---|---|
| **Summing Hop Medians for SLA** | Near-zero-variance LAN rough estimates | With 8 hops at `95%` each, all-green probability drops to `66%`, `P95` hits `928 ms`, and `800 ms` pass rate falls under 50% | Simulate & record edge stereo `P95/P99`; attack top-4 variance hops (LLM/ASR/EOT/TTS) first |
| **WebSocket on Last-Mile Audio** | Stable datacenter server-to-server links | Under `5%` wireless loss, TCP RTO spikes `P95` `3.1×` and causes `61` freezes in 30 s | Use WebRTC (UDP + Opus PLC/DRED) on the last mile; alert on TURN-over-TCP fallback |
| **PSTN / Bluetooth HFP CVSD** | Legacy narrowband compatibility | The `3.4 kHz` wall drops `4–8 kHz` fricative retention to `0%`, spiking digit and spelling errors | Use telephony-tuned ASR, RFC 4733 DTMF, and wideband G.722/Opus/LC3-SWB where available |
| **WebAudio Wired to `destination`** | Headphones with zero speaker bleed | Triggers Chromium Bug 687574 severing AEC reference; >50% (`88%` measured) playback frames self-interrupt | Play over native WebRTC tracks or `MediaStreamAudioDestinationNode` into an unmuted `<audio>` tag |
| **Compacting Without Commit Barrier** | Uninterruptible half-duplex push-to-talk | Summarizing or evicting KV before `played_ms` rollback permanently poisons memory with unplayed codes | Enforce the strict `EOT Lock -> played_ms Commit Barrier -> Compact & Evict` three-way transaction |
| **Async Slow Tools Without Fencing** | Blocking single-turn Q&A | After caller revisions or cancellations, stale callbacks speak outdated answers aloud | Add `TaskLedger` 4-line generation fence plus write approval gates and idempotency keys |
| **Unstable Prefix or Uncapped Long Calls** | Short single-turn chats | Dynamic timestamps bust cache (`3.5×` 10-turn cost spike); uncapped 40-turn audio scales as $O(K^2)$ | Freeze static prefixes, enable sliding-window capping, or pick high-cache / per-second tracks ([ecosystem.html Tab 2](../site_en/ecosystem.html#tab-pricing)) |
| **Low-Volume FP16 Self-Hosting** | Non-financial data-residency mandates | H100 FP16 holds only `~4.5` streams (permanent loss); far below `~670k min/mo` breakeven, HA floors blow up unit cost | Validate on commercial APIs first; migrate to decoupled FP8 batching only past breakeven |

### Hands-On Micro-Toys & Standalone Workbook (E10-01 – E10-18, 18 Exercises, including CAP-10)

> To keep the core chapter focused on physical intuition without spoiling answers inline, all **18 zero-GPU exercises (`E10-01 – E10-18`)** and the standalone system design capstone **`CAP-10`** live in Volume III.
>
- **10-second audible failure micro-toy (`toy07`)**: Run `.venv/bin/python scripts/omni_lab.py toy 07` to compare full-duplex barge-in rollback and echo forensics firsthand (supports `--in your_voice.wav` and `--student` checks).
- **Open full workbook & step-by-step solutions**: [Chapter 10: End-to-End Voice Agent Engineering & Economics Workbook (18 exercises, including CAP-10)](../exercises_en/ex10_voice-agent-engineering.md) · [CAP-10 System Design Capstone](../exercises_en/ex10_voice-agent-engineering.md#cap-10)
- **Check student stubs by ID**: `.venv/bin/python scripts/omni_lab.py check E10-01` or `check ch10`

> **3-Sentence Relay Baton (handing off to [Chapter 11: Data Engineering & Multimodal Pretraining](11_data-engineering-and-multimodal-pretraining.md))**:
> 1. You have now closed all three production Voice Agent incident tickets—mastering 8-traffic-light tail latency, the three-way playback-safe transaction loop, browser echo fixes, and dimensionless three-track breakeven math—completing Part III on Real-Time Dialogue & Voice Agent Systems.
> 2. Yet no matter how sharp the surrounding systems engineering is, a model's ultimate intelligence ceiling, multilingual noise robustness, and native duplex instincts are forged during million-hour data curation and alignment.
> 3. Next, Part IV on Training & Alignment opens the hood of the million-hour audio data factory to dissect deduplication, speaker purification, multimodal mixing ratios, and pretraining scaling laws.

## Further Reading & Core References

1. **Dual-System & Full-Duplex Architectures**: Gander Team (2026), *Multimodal Duplex Interaction Agent* (`arXiv:2609.08977`); Lu, J., et al. (2026), *A Survey of Full-Duplex Spoken Dialogue Systems* (`arXiv:2606.19453`); OpenAI (2024), *GPT-4o System Card* (`arXiv:2410.21276`); NVIDIA PersonaPlex (`arXiv:2602.06053`) & NemotronLabs VoiceChat (`arXiv:2609.21967`); Moshi (`arXiv:2410.00037`); Qwen3/3.5-Omni (`arXiv:2509.17765`, `2604.15804`); MiniCPM-o 4.5 (`arXiv:2604.27393`); Self-Listening (`arXiv:2609.05592`).
2. **Conversation Science, Benchmarks & Tool Calling**: Stivers et al. (2009), PNAS 106(26); Levinson (2016), TiCS 20(1); *Full-Duplex-Bench* v1/v2/v3 (`arXiv:2503.04721`, `2510.07838`, `2604.04847`); *Mind the Gap!* (`arXiv:2502.15919`); $\tau$-Voice (`arXiv:2603.13686`); VoiceAgentBench (`arXiv:2510.07978`); Audio2Tool (`arXiv:2604.22821`).
3. **Transport Protocols, Acoustic Front-Ends & Client Specifications**: IETF RFC 6716 (Opus) & RFC 4733 (DTMF); ITU-T G.711 ($\mu$-law); Bluetooth SIG HFP 1.5–1.9 & LE Audio LC3; Chromium Issue 687574 (WebAudio AEC Bypass); DTLN-aec (`arXiv:2010.14337`).
4. **Orchestration Frameworks, Persistent Memory & Voice RAG**: LiveKit Agents, Pipecat (Smart-Turn v3), TEN Framework, Kyutai Unmute, `modelcontextprotocol/python-sdk`; Zep/Graphiti (`arXiv:2501.13956`); MemGPT/Letta (`arXiv:2310.08560`); VoiceAgentRAG (`arXiv:2603.02206`); SpeechRAG (`arXiv:2412.16500`); WavRAG (`arXiv:2502.14727`); Step-Audio 2 (`arXiv:2507.16632`).
5. **Voiceprint & Speech Compliance Regulations**: Regulation (EU) 2024/1689 (EU AI Act Articles 5 & 50), GDPR (Articles 9 & 17), Illinois BIPA (740 ILCS 14 §15).
