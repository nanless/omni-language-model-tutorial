# Chapter 10: End-to-End Voice Agent Systems Engineering & Cost Economics

🌐 [简体中文](../chapters/10_voice-agent-engineering.md) ｜ **English**

Chapter 9 examined how full-duplex models listen while speaking and handle natural interruptions. Yet a wide real-time systems-engineering chasm separates a lab model with `200 ms` turn latency from a production **Voice Agent** reliably serving hundreds of thousands of live calls: Wi-Fi packet loss, `3.4 kHz` narrowband telephony filtering, Bluetooth degradation, disconnected browser echo-cancellation references, phantom history from faster-than-real-time synthesis, asynchronous tool races, and multi-turn context billing blowups. Following the arc of **architecture selection $\to$ transport and latency $\to$ tool rollback and client pitfalls $\to$ three-track cost economics $\to$ memory and quality assurance**, this chapter unpacks the physical boundaries and quantitative accounting of end-to-end Voice Agents.

> **Chapter-Wide Engineering Thread: Six Gauntlet Gates for a 5-Second "Flight Rebooking" Call**
>
> A traveler wearing Bluetooth earbuds on flaky café Wi-Fi calls airline support: "Please reschedule tomorrow's flight to 10 AM." Halfway through the reply, the traveler interrupts: "Wait, make it Wednesday at 10 AM instead, and check my baggage allowance!" Section by section, this chapter escorts the call through six gates:
>
> 1. Architecture selection and dual-brain fencing (§10.1);
> 2. Weak-network packet loss and 8-hop tail amplification (§10.2);
> 3. Asynchronous fillers and playback-clock phantom rollback (§10.3.1–§10.3.2);
> 4. Bluetooth narrowband loss and browser echo self-barge-in (§10.3.3);
> 5. Three-track commercial billing as of `2026-12-25` and self-hosted GPU break-even (§10.4);
> 6. Sub-100 ms memory warm-up and dual-channel stereo forensics (§10.5).

> **Prerequisites & Lab Entry Points**: This chapter sits at **Gate 1A + 2b** and builds on Chapters 0, 6, and 9; on a first pass, read the core spine **§10.1–§10.4** and skip `[★★ Advanced]` collapsible blocks. For interactive exploration, open **[Lab 4 (Full-Duplex State Machine & Latency Waterfall)](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en)**; for the full framework catalog, shutdown countdowns, and three-track cost calculator, see **[Ecosystem & Three-Track Cost Dashboard (`ecosystem.html`)](../site_en/ecosystem.html)** Tab 4. Pure-NumPy kernels live in [`latency_simulator.py`](../codes/chapters/ch12/core/latency_simulator.py) and [`turn_rollback_memory.py`](../codes/chapters/ch12/core/turn_rollback_memory.py), the 18 exercises run via [`chapter12_experiments.py`](../codes/chapters/ch12/chapter12_experiments.py), and the 6 distortion demos are deterministically exported from real human speech masters by [`generate_ch12_audio.py`](../codes/chapters/ch12/examples/generate_ch12_audio.py); source handbooks and capstone walkthroughs live in [HB-04](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md), [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md), and [HB-07 Workshop 1](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md).

> **Minimal Operational Metric Box (Full Evaluation Framework in Chapter 15)**
>
> - **End-to-End Voice-to-Voice Latency** $\mathrm{V2V}\ (\downarrow)$: Wall-clock interval from the user's final phoneme to the speaker's first agent phoneme (`ms`); acceptance must jointly report edge `P50 / P95 / P99`. **What is `P95`?** Line up 100 dialogue turns from fastest to slowest: the middle 50th turn is `P50` (median), the 95th turn marking the slowest 5% edge is `P95`, and the 99th turn is the `P99` worst-case tail.
> - **Barge-In Stop Latency & Phantom Token Ratio** $T_{\mathrm{barge}}\ (\downarrow)$, $\rho_{\mathrm{phantom}}\ (\downarrow)$: Milliseconds from user cut-in onset to downlink silence, and the fraction of unheard text left behind in dialogue history.
> - **Echo Return Loss Enhancement** $\mathrm{ERLE}\ (\uparrow)$: Logarithmic ratio of echo power entering versus leaving the echo canceller (`dB`), measured strictly over pure far-end playback windows.
> - **Per-Minute Unit Cost & Self-Hosting Break-Even Volume** $c_{\mathrm{min}}\ (\mathrm{USD/min},\ \downarrow)$, $M^*\ (\mathrm{min/mo})$: Full-stack per-minute cost under a fixed call profile and the monthly break-even volume threshold, with commercial list prices anchored to the `2026-12-25` snapshot.

### Core Notation Reference

| Symbol | Meaning & Intuition | Typical Dimension / Units |
|---|---|---|
| $L_i,\; f_i,\; m_i,\; \sigma_i$ | Latency, physical floor, excess median, and log-scale std of hop $i$ | `ms`, `ms`, `ms`, dimensionless |
| $\Delta_{\mathrm{ovl}},\; S_{\mathrm{corr}},\; \alpha$ | Concurrent overlap masked, shared congestion delay, and per-hop tail probability | `ms`, `ms`, $(0, 1)$ |
| $T_{\mathrm{lead}},\; p_{\mathrm{res}},\; r_{\mathrm{spec}}$ | Speculative pre-generation lead time, resumption false-alarm rate, and cancel compute ratio | `ms`, $[0, 1]$, $(0, 1]$ |
| $t_{\mathrm{play}},\; \theta_{\mathrm{cov}},\; \eta_{\mathrm{waste}}$ | Client actual playback clock, word-coverage threshold, and barge-in TTS waste ratio | `ms`, $[0, 1]$, dimensionless |
| $\mathbf{w}[n],\; \mathbf{x}[n],\; d[n],\; \mu_{\mathrm{step}}$ | NLMS echo filter weights, far-end reference, mic signal, and step size | $\mathbb{R}^{L}$, $\mathbb{R}^{L}$, scalar, $(0, 2)$ |
| $K,\; \Delta_{\mathrm{hist}},\; \xi,\; W_{\mathrm{trig}}$ | Dialogue turns, per-turn audio history increment, cache-miss factor, and compression trigger | integer, tokens, $[0, 1]$, tokens |
| $B_{\mathrm{HBM}},\; \eta_{\mathrm{bw}},\; U_{\mathrm{eff}},\; H_{\mathrm{HA}},\; M^*$ | Peak HBM bandwidth, effective ratio, diurnal utilization, dual-GPU HA floor, and break-even volume | `TB/s`, $(0, 1]$, $(0, 1]$, `USD/mo`, `min/mo` |

---

<a name="sec-10-1"></a>

## 10.1 Three Voice Agent Architecture Paradigms & Framework Invariants

Before end-to-end speech foundation models matured, industry systems wired separate speech components in series to build conversational bots. By `2026-12-25`, production deployments have cleanly converged onto three architectural paradigms: **Cascaded Pipelines**, **Native Speech-to-Speech (Native S2S)**, and **Hybrid Dual-Brain** systems.

<a name="sec-10-1-1"></a>

### 10.1.1 Comparing Cascaded Pipelines, Native S2S & Hybrid Dual-Brain Systems

Returning to our "reschedule tomorrow's flight to 10 AM" call, the architect's first decision is the serving topology. The three paradigms align with Chapter 9's external control, native dual-stream, and hybrid dual-brain tiers in Lu et al. (2026, `arXiv:2606.19453`), trading off naturalness, compliance determinism, observability, and unit price:

- **Cascaded Pipeline (`VAD/EOT → ASR → LLM → Chunker → TTS`)**: Explicit text boundaries cleanly decouple listening, reasoning, and speaking, fitting regex redaction for IDs or booking numbers (**PII masking**) and deterministic JSON tool calls at negligible text-LLM cost. The trade-off is losing laughter and vocal urgency during transcription, while serial hops push typical V2V latency to `510–850 ms` (`270–480 ms` with speculation).
- **Native Speech-to-Speech (Native S2S)**: The model ingests and generates audio directly, descending from GPT-4o (`arXiv:2410.21276`). As of `2026-12-25`, commercial stacks split into two patterns: single models emitting speech and tool calls directly (such as `gemini-live-1` and `gpt-realtime-2.1`), and decoupled front-end/back-end full-duplex stacks (such as `gemini-live-duplex-1`, `gpt-live-1.2`, and `Meta Muse Realtime Voice`) that listen while speaking and offload complex reasoning asynchronously. Open-source full-duplex backbones are covered in Chapters 6 and 9.
- **Hybrid Dual-Brain Architecture**: A lightweight **speech front-brain** owns millisecond listening, barge-in, and reassurance fillers, while a strong reasoning **text back-brain** asynchronously executes multi-step lookups, compliance checks, and long-horizon planning. Production realizations include front-brain/supervisor delegation, NVIDIA `NemotronLabs VoiceChat`, and `Gander` (`arXiv:2609.08977`) dissected below.

Across the three teaching configurations in `E10-01`, summing per-hop medians gives `785.0 ms` (8-hop typical cascade), `370.0 ms` (7-hop optimized cascade), and `295.0 ms` (4-hop Native S2S), where Native S2S cuts `62.42%` off the typical cascade. However, true end-to-end latency quantiles cannot be estimated by summing medians; §10.2.2 derives the exact statistics. Before diving into hop budgets, keep these four commonly confused "Time-to-First-X" acronyms straight:

| Acronym | Full Name | Start $\to$ End Measurement Span | Typical Pipeline Stage |
|---|---|---|---|
| **`TTFT`** | Time to First Token | Prompt enters LLM $\to$ first text token emitted | Language-model stage in a cascade |
| **`TTFB`** | Time to First Byte | First clause enters TTS $\to$ first synthesized audio byte arrives | Streaming TTS stage in a cascade |
| **`TTFA`** | Time to First Audio | User stops speaking (or request arrives) $\to$ model emits first audio frame | Server-side output of Native S2S |
| **`TTFP`** | Time to First Packet / Phoneme | User's final phoneme $\to$ first audible phoneme at client speaker | Full end-to-end perceived latency |

| Engineering Dimension | Standard / Optimized Cascade | Native Speech-to-Speech (Native S2S) | Hybrid Dual-Brain (Front + Async Back) |
|---|---|---|---|
| **Typical V2V Latency** | `510–850 ms` (optimized `270–480 ms`) | `200–360 ms` (incl. network) | Live reply `200–400 ms`; complex tasks async |
| **Paralinguistics & Emotion** | Weak (ASR text bottleneck strips prosody) | Strong (waveform or codec direct input) | Strong (front-brain hears tone and barge-in directly) |
| **Compliance Guardrails & PII** | Strong (explicit text intercept between LLM & TTS) | Weak (requires sidecar classifier, adding latency) | Strong (critical writes verified by back-brain) |
| **Multi-Step Tool Calling** | High (frontier text LLMs emit stable schemas) | Low-to-medium (inline JSON disrupts speech rhythm) | High (back-brain owns long-horizon planning & tools) |
| **Observability & Debugging** | Transparent (per-stage text & audio snapshots) | More opaque (requires dual-channel ground truth) | Layered (front timeline + back task ledger) |
| **Best-Fit Workloads** | High-compliance finance/healthcare, low-cost outbound | Companions, language tutoring, affect-sensitive chat | Real-time co-pilots, computer use, complex ticketing |

Enterprise policy-service benchmark **τ-Voice** (`arXiv:2603.13686`), fine-grained tool benchmark **VoiceAgentBench** (`arXiv:2510.07978`), and noisy device-control suite **Audio2Tool** (`arXiv:2604.22821`) show that cross-architecture comparisons must hold language, domain, user simulator, and tool permissions constant. For mid-utterance argument revisions and cancellations, consult the test design of the [withdrawn Real-Time Audio Tool Bench submission](https://openreview.net/forum?id=Ik1wWn6iIr) without adopting its API scores.

<a name="sec-10-1-2"></a>

### 10.1.2 Four Architectural Invariants of Production Orchestrators & 5-Row Stack Summary

Before evaluating orchestrators, clarify two systems terms: an **SFU (Selective Forwarding Unit)** is a media switch that forwards audio/video packets selectively without costly transcoding; **Backpressure** is the upstream throttling mechanism triggered when downstream playback cannot keep pace with synthesis speed. Production stability hinges on four architectural invariants: **media transport topology**, **frame streaming and backpressure semantics**, **barge-in flush consistency**, and **open-source licensing boundaries**.

The table below distills five representative orchestration stacks; the complete open-source matrix and four-layer license audit reside in [`../site_en/ecosystem.html`](../site_en/ecosystem.html) and [HB-04](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md):

| Representative Framework | Underlying Media Model | Core Control Primitives & Invariants | Best Production Niche & Caveats |
|---|---|---|---|
| **LiveKit Agents** | WebRTC SFU + native SIP rooms | `AgentSession`, playback-synced truncation, adaptive barge-in, pre-generation | Enterprise unified WebRTC + telephony; preserve per-track audio before `1.9.3+` mono downmix |
| **Pipecat** | Transport-agnostic directed frame pipeline | `Frame` `interruptible` flag, `InterruptionFrame` broadcast, Smart-Turn | Custom multi-vendor hybrid pipelines; verify queues, in-flight requests, and device stop separately |
| **TEN Framework** | Cross-language multimodal directed graph | `10 / 16 ms` micro-hop TEN VAD, 3-state turn nodes, hot-pluggable extensions | High-concurrency C++/Go audiovisual & avatars; audit non-compete license addenda first |
| **Kyutai Unmute** | Streaming WebSocket/WebRTC voice shell | Pairs streaming STT (built-in semantic VAD) & DSM TTS 1.6B around any text LLM | Low-latency voice wrapper for text LLMs without retraining (`MIT` code, `CC-BY-4.0` weights) |
| **OpenAI Agents SDK / Google ADK** | Realtime WebRTC/WS & `LiveRequestQueue` | `RealtimeAgent` handoffs, front/supervisor delegation, cyclic slow-thinking graphs (with LangGraph) | Deep binding to vendor full-duplex APIs and async slow-thinking backend orchestration |

<a name="sec-10-1-3"></a>

### 10.1.3 `[★★ Advanced]` `Gander` Cerebellum–Cerebrum Dual System & `TaskLedger` Generation Fencing

Pure cascades struggle to sustain natural full-duplex rhythm, whereas pure Native S2S models frequently break under long-horizon tool orchestration and mid-flight revisions. **`Gander`** (`arXiv:2609.08977`, open-sourced September 2026) offers the most complete public codebase and engineering contract for a dual-system architecture: a MiniCPM-o 4.5-based (`arXiv:2604.27393`) **Streaming Cerebellum** handles 1-second causal audiovisual interaction and barge-in, an **Orchestration Runtime (`TaskLedger`)** serves as an isolation wall fencing stale callbacks by monotonic generation numbers, and a pluggable **Back Cerebrum** executes slow retrieval and writes asynchronously. This is the book's sole complete anatomy of `Gander`.

![Figure 119 Gander cerebellum-cerebrum dual-system architecture and TaskLedger generation fencing](../figures_en/fig119_concept_gander_dual_brain.png)

**Three questions to read Figure 119**: (1) **How do the left and right wings split work?** The left green cerebellum (`1 s` fast loop) owns listening, viewing, fillers, and `200 ms` barge-in yield; the right purple cerebrum (slow async loop) handles `2–15 s` deep reasoning and external APIs without blocking live speech. (2) **What incident does the center red box prevent?** When the traveler revises to "Wednesday" at `t = 1.2 s`, the authoritative generation bumps to `g_j = 2`, silently dropping the late `r = 1` lookup because `r < g_j`. (3) **Can the fence roll back a charge automatically?** No—the bottom banner warns that irreversible external writes still require permission gates, idempotency keys, and compensating transactions.

<details data-pdf-mode="open-compact"><summary>Advanced Anatomy: Gander 1-Second Causal Unit Decoding, TaskLedger Generation Fencing & Official Benchmarks (Eqs. 10-1, 10-2)</summary>

#### 1. The Streaming Cerebellum's 1-Second Causal Unit & Control-First Decoding

Following [Gander §§3.2.1 and 3.3.2](https://arxiv.org/html/2609.08977v3), the cerebellum slices continuous audiovisual streams into 1-second causal units (see [HB-04 §4.1](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md) for released-code implementation differences):

$$
\underbrace{[\mathrm{audio}_t]\;[\mathrm{video}_t]}_{\text{1 s perceptual tokens}}\;\underbrace{[\mathrm{control}_t]}_{\in\{\mathrm{listen},\,\mathrm{speak},\,\mathrm{interrupt}\}}\;\underbrace{[\mathrm{text}_{t,1}]\cdots[\mathrm{text}_{t,N_t}]}_{N_t\ \text{model-chosen, may be }0} \tag{10-1}
$$

- **Control-First Decoding**: Each 1-second chunk first emits a discrete control token: `listen` ($N_t = 0$, stay silent), `speak` (emit $N_t$ text tokens sent to the autoregressive speech decoder and streaming vocoder), or `interrupt` (halt playback immediately). Tool instructions do not occupy a control value; dedicated special tokens route them to the runtime over a bypass, while a parallel managed high-accuracy ASR channel builds a **Trusted-Turn Binding** for the back cerebrum so colloquial transcription slips do not corrupt arguments.
- **128-Chunk Sliding Context**: The cerebellum maintains a fixed `128`-second context budget, evicting the oldest chunk once full so per-step compute remains bounded regardless of session duration.

#### 2. Minimal Three-Primitive Contract & `TaskLedger` Execution-Generation Fencing

The cerebellum's runtime vocabulary compresses into three primitives: `task_start` creates a task and initializes main generation $g = 1$; `task_send` supports `mode=main` to redirect the main goal and **atomically increment $g \leftarrow g + 1$**, or `mode=fork` to spawn a read-only side query while **keeping main generation $g$ unchanged**; and `task_resolve` cancels tasks, approves permissions, or answers clarifications. Denote task $j$'s ledger state as $\mathcal{S}_j = (\sigma_j, g_j, \mathcal{F}_j)$, where $\sigma_j \in \{\mathrm{running}, \mathrm{awaiting\_permission}, \mathrm{completed}, \mathrm{cancelled}\}$ is the lifecycle state, $g_j$ is the current main execution generation, and $\mathcal{F}_j$ is the set of pending or submitted tool calls in turn $j$. For any async event $e = (j, r, b_{\mathrm{fork}}, \mathrm{payload})$ carrying run generation $r$ and fork flag $b_{\mathrm{fork}} \in \{0, 1\}$, the initial admission fence is:

$$
\mathcal{A}(e; \mathcal{S}_j) = \mathbb{I}\!\left[\sigma_j \notin \{\mathrm{cancelled}\}\right] \cdot \Big(\, b_{\mathrm{fork}} + (1 - b_{\mathrm{fork}})\,\mathbb{I}\!\left[r = g_j\right] \Big) \in \{0, 1\} \tag{10-2}
$$

Read Eq. `(10-2)` as **two airport security gates**. **Gate 1 (Master Kill Switch)** $\mathbb{I}[\sigma_j \notin \{\mathrm{cancelled}\}]$ checks whether the task is cancelled; if so, both main and side callbacks drop to `0`. **Gate 2 (Branch Router)** $b_{\mathrm{fork}} + (1 - b_{\mathrm{fork}})\mathbb{I}[r = g_j]$ is an arithmetic toggle: when $b_{\mathrm{fork}} = 1$ (read-only side lookup such as baggage allowance), the first term is `1` and the second vanishes, admitting immediately; when $b_{\mathrm{fork}} = 0$ (main rebooking path), only $\mathbb{I}[r = g_j]$ remains, demanding an exact generation match.

| Task State $\sigma_j$ | Fork Flag $b_{\mathrm{fork}}$ | Callback Gen $r$ vs. Current $g_j$ | Admission $\mathcal{A}$ | Production Action |
|---|---|---|---|---|
| `running` | `0` (main `main`) | $r \in \{1, 2\} \ne g_j = 3$ | **`0` (Blocked)** | Late Tue/Wed lookup arrives after redirect; dropped silently to prevent crosstalk |
| `running` | `0` (main `main`) | $r = 3 = g_j = 3$ | **`1` (Admitted)** | Fresh Thu morning nonstop result matches $g_j$; passed to cerebellum to speak |
| `running` | `1` (side `fork`) | $r = 1 \ne g_j = 3$ | **`1` (Admitted)** | Read-only baggage allowance query is orthogonal to main epoch; plays normally |
| `cancelled` | `0` or `1` (any) | Any | **`0` (All Blocked)** | Task cancelled; both main and forked results are blocked |

The teaching ledger ([`turn_rollback_memory.py`](../codes/chapters/ch12/core/turn_rollback_memory.py)) also rejects duplicate terminal events and deduplicates progress by `(task_id, run_id, event_id)`; while awaiting permission, main results pause and any main redirect revokes the stale approval prompt. **Degenerate-limit check**: without redirects, $r = g_j = 1$ and $\sigma_j = \mathrm{running}$, so Eq. `(10-2)` equals `1`; upon cancellation, the leading indicator zeroes out. **Failure boundary**: generation fencing prevents stale results from being spoken aloud, but cannot undo external payment or rebooking writes already committed to a database.

#### 3. Official Full-Duplex Benchmarks (`arXiv:2609.08977`, 2026-09 Open Release, 2.7M Post-Training Samples, 2,052 Streaming Utterances)

| Evaluation Axis | Benchmark & Sub-Metrics | Official Public Score | Engineering Interpretation |
|---|---|---|---|
| **Spoken Knowledge QA** | SpokenQA (LlamaQ / WebQ) | `75.60` / `59.30` | Strong factual retention under full-duplex constraints |
| **Spoken Instruction Chat** | VoiceBench (AlpacaEval / SD-QA) | `3.96 / 5` · `46.84%` | Balances natural delivery with spoken instruction following |
| **Turn-Taking & Barge-In** | Full-Duplex-Bench v3 (`arXiv:2604.04847`) | `100%` proper turn-taking · `8.0%` premature barge-in | Control-first decoding stabilizes interruption boundaries |
| **Tool-Assisted Execution** | Full-Duplex-Bench v3 | Tool F1 `0.759` · Arg `0.503` · Pass@1 `0.400` | Executes chained tools inside hesitant live speech streams |
| **Continuous Audiovisual QA** | WorldSense / Daily-Omni | `49.62%` / `78.53%` | 1-second causal audiovisual units preserve cross-modal grounding |

</details>

---

<a name="sec-10-2"></a>

## 10.2 Real-Time Transport Protocols & End-to-End V2V Critical-Path Latency Engineering

Once the serving topology is chosen, a user's first-second impression depends less on parameter count than on how voice packets cross public wireless or telephony networks and how serial hops amplify upper-tail latency.

<a name="sec-10-2-1"></a>

### 10.2.1 WebRTC (UDP) vs. WebSocket (TCP Head-of-Line Blocking) vs. SIP/PSTN

Continue following our café flight-rebooking call: right as the traveler says "tomorrow at 10 AM," Wi-Fi jitter drops `20 ms` voice packet `#3`. Live voice obeys a "late equals lost" contract—a packet retransmitted `200 ms` later cannot be spliced back into an already elapsed syllable, and waiting for it stalls every fresh speech frame queued behind it.

Each WebRTC acronym serves one distinct role: **ICE** orchestrates NAT traversal by first sending **STUN** probes to discover public addresses for direct links and falling back to a **TURN** relay behind strict firewalls; **DTLS** negotiates keys, **SRTP** encrypts media frames, and an **SFU** forwards streams across participants. Three production transport links split duties as follows:

| Transport Stack | Underlying Transport & Codec | Traversal & Security | Packet Loss & Jitter Behavior | Production Role |
|---|---|---|---|---|
| **WebRTC** | **UDP** + **Opus** (`6–510 kbps`, `20 ms` frames) | ICE / STUN / TURN + SFU; DTLS + SRTP; SCTP for JSON | Jitter buffer + **PLC** concealment; drops late packets without stalling fresh frames; built-in browser AEC | Consumer "last-mile" standard (browser/mobile $\leftrightarrow$ edge gateway) |
| **WebSocket** | **TCP** + PCM16 (`16 / 24 kHz`) or Base64 $\mu$-law | Standard HTTP upgrade + TLS; clears corporate firewalls | **TCP Head-of-Line (HoL) Blocking**: one lost packet freezes the whole queue until retransmit | Stable datacenter server-to-server links or telephony bridges only |
| **SIP / PSTN** | SIP signaling + RTP; **G.711** (`8 kHz`, 8-bit, `64 kbps`) | Carrier SIP trunk $\leftrightarrow$ SIP gateway; **RFC 4733 DTMF** | `300–3400 Hz` brick wall destroys high-frequency fricatives; supports `SIP REFER` transfers | Landline/mobile telephony, IVR replacement, and call centers |

Why does TCP Fast Retransmit (triggered by 3 duplicate ACKs) rescue bulk file downloads quickly, yet break down on live voice? A file download fires dozens of large packets in a few milliseconds so 3 subsequent packets arrive immediately after a drop; live voice emits only one tiny packet every `20 ms`, meaning collecting 3 duplicate ACKs already wastes over `60 ms`, and back-to-back drops often fail to trigger Fast Retransmit at all, forcing TCP to wait out a conservative Retransmission Timeout (RTO, typically $\ge 200\ \mathrm{ms}$). Under `40 ms` one-way delay, `20 ms` frames, and `200 ms` RTO, losing `#3` delays its arrival until `t = 300 ms`, causing the kernel to hold **`9` healthy frames (`#4..#12`, a full `180 ms`)** hostage while double backoff drives `P99` to `353.6 ms`. By contrast, WebRTC UDP conceals `#3` locally and pins latency at `40 + 40 = 80 ms`.

![Figure 149 Single-packet loss (#3 lost, 120 ms RTT) voice stream comparison: TCP head-of-line blocking vs. WebRTC UDP + Opus PLC](../figures_en/fig149_concept_webrtc_udp_vs_tcp_hol.png)

**Three questions to read Figure 149**:

- **Why does TCP in the top panel create a long silence freeze?** After `#3` drops, already arrived packets `#4–#6` are held in kernel buffers to preserve strict byte order while waiting `120 ms RTT + detection` for retransmission, producing a red **`160–300+ ms`** HoL stall followed by bursty catch-up playback.
- **How does WebRTC UDP in the bottom panel absorb the drop?** The decoder synthesizes `#3` locally with `PLC` in `20 ms` and plays `#4–#8` on schedule, holding end-to-end latency near `~80 ms`.
- **Which fallback must production monitor?** Watch corporate firewalls closely so ICE never silently degrades to **TURN over TCP** and resurrects HoL blocking.

In experiment `E10-04` (`40 ms` one-way delay, `20 ms` frames, `40 ms` jitter buffer), WebRTC holds `P95` at **`80.0 ms`** under both `2%` and `5%` loss. Meanwhile, WebSocket (TCP) jumps to `P95 = 208.0 ms` at `2%` loss and surges to **`248.0 ms`** (**`3.10×`** WebRTC) with `P99 = 353.6 ms` at `5%` loss, inducing **`61` audible freezes** over a 30-second call.

Integrating with legacy telephony (PSTN/SIP) requires four protocol-level practices:

- **Codecs & Stream Bridging**: [Twilio Media Streams](https://www.twilio.com/docs/voice/media-streams/websocket-messages) carries Base64-encoded 8 kHz $\mu$-law over WebSocket, requiring decoding before downstream PCM16 stages and careful separation of sent versus played bytes; LiveKit SIP admits callers directly into WebRTC rooms, so budget trunking, transcoding, and streaming fees separately.
- **Out-of-Band Keypresses (RFC 4733 DTMF)**: Negotiate RFC 4733 out-of-band telephone-event packets rather than in-band tone detectors when collecting card numbers or PINs, and route digits straight to validation APIs away from recordings and prompts.
- **Asynchronous Streaming Answering Machine Detection (AMD)**: Play a brief human greeting near `600 ms` while a background detector listens for long voicemail greetings and beeps, avoiding a `2.5–4.0 s` dead-air pause that makes live callers hang up.
- **Cold vs. Warm Transfers (`SIP REFER`)**: Cold transfers hand off the number immediately; warm transfers brief the human agent via spoken summary or custom ticket headers before bridging with `SIP REFER` (`Replaces`) or a B2BUA.

<a name="sec-10-2-2"></a>

### 10.2.2 V2V Critical-Path Latency Decomposition & Right-Skewed Tail Amplification

Cross-linguistic conversation research (Stivers et al., 2009; see Chapter 9) places modal human turn gaps near `200 ms`, while language planning takes over `600 ms` (Levinson, 2016). In live voice products, end-to-end V2V under `500 ms` feels crisp, `500–800 ms` feels noticeably sluggish, and crossing `1,000–1,200 ms` prompts users to ask "Hello?" and trigger double-talk collisions.

| Critical-Path Hop | Cascaded Pipeline Operation | Typical Production Cascade (ms) | Optimized / Speculative Cascade (ms) | Native S2S Equivalent (ms) |
|---|---|---|---|---|
| **1. Capture + AEC + Packetize** | ADC, WebRTC AEC3, 20 ms Opus framing | `20–40` | `20` | Capture + uplink WebRTC: `30–50` (typical `50–80`) |
| **2. Network Uplink** | Client UDP to edge SFU | `30–50` | `20–30` | (Merged into Hop 1) |
| **3. VAD + Semantic EOT** | Silence window + turn classifier (Smart-Turn v3 / Flux) | `100–250` | `50–120` | Native model endpointing: `40–80` (typical `80–120`) |
| **4. Streaming ASR Finalize** | Final trailing word (overlaps Hop 3 in unified CSR) | `100–200` | `50–100` | — (direct audio input) |
| **5. LLM First Token (TTFT)** | Prefill + first token (with pre-generation masking) | `150–250` | `80–150` | Native first-audio TTFA: `100–180` (typical `150–250`) |
| **6. Clause Chunking Buffer** | Gather first 3–6 words for TTS | `40–80` | `20–40` | — (native streaming audio frames) |
| **7. Streaming TTS First Byte** | Synthesize first audio frame (Sonic / Flash / Aura-2) | `100–150` | `50–90` | — |
| **8. Downlink + Audio Render** | SFU $\to$ client UDP + jitter buffer + sound card | `40–80` | `30–50` | Downlink WebRTC + render: `30–50` (typical `40–70`) |
| **End-to-End V2V Total** | **User final phoneme $\to$ agent first audible phoneme** | **`510–850`** (zero-overlap sum `580–1100`) | **`270–480`** (zero-overlap sum `320–600`) | **`200–360`** (typical `320–520`) |

> Note: Table ranges allow stage overlap, denoted $\Delta_{\mathrm{ovl}}$ in Eq. `(10-4)`; the [quickstart](00a_quickstart.md) uses a 5-stage rough sum of `1,150 ms`, `E10-01` sums 8 zero-overlap medians to `785.0 ms`, and `E10-02` simulation yields end-to-end `P50 = 802.8 ms` and `P95 = 927.6 ms`.

Single-hop network or GPU inference times never follow a symmetric Gaussian curve: every hop combines a hard positive physical floor (propagation plus minimum GEMM) with a heavy right tail caused by retransmits, garbage-collection pauses, or batch queues. Why does right skew always pull the mean above the median? Plug symmetric jitter $Z = +1$ and $Z = -1$ into the exponential factor: one step slower multiplies excess latency by **$e^{+1} \approx 2.72$** (`+172%` drag), whereas one step faster shrinks it only to **$e^{-1} \approx 0.37$** (`-63%` savings). Averaging both gives `(2.72 + 0.37) / 2 = 1.54×`, so upward stalls always outweigh downward speedups.

#### Core Eq. 1: Shifted Log-Normal Per-Hop Moments (`E10-01`, `E10-02`)

Modeling hop $i$ latency as $L_i = f_i + m_i \exp(Z_i)$ with $Z_i \sim \mathcal{N}(0, \sigma_i^2)$ yields its exact median, mean, and variance:

$$
\begin{aligned}
\mathrm{P50}_i &= f_i + m_i, \\
\mu_i &= \mathbb{E}[L_i] = f_i + m_i \exp\!\left(\frac{\sigma_i^2}{2}\right), \\
\operatorname{Var}(L_i) &= m_i^2 \left(\exp(\sigma_i^2) - 1\right)\exp(\sigma_i^2).
\end{aligned} \tag{10-3}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Units & Range |
|---|---|---|---|
| $L_i$ | Target | Random wall-clock latency of serial hop $i$ | scalar, `ms`, $L_i > f_i$ |
| $f_i$ | Input | Incompressible deterministic physical floor of hop $i$ | scalar, `ms`, $f_i \ge 0$ |
| $m_i$ | Input | Excess median latency above the floor | scalar, `ms`, $m_i > 0$ |
| $\sigma_i$ | Control | Log-scale jitter std; larger values yield heavier right tails | dimensionless, $\sigma_i \ge 0$, typically `0.25–0.40` |
| $\mathrm{P50}_i,\; \mu_i,\; \operatorname{Var}(L_i)$ | Target | Exact median, expected mean, and variance of hop $i$ | `ms`, `ms`, `ms²` |

> **30-Second Hand Check**: Set $f_1 = 50\ \mathrm{ms}$, $m_1 = 100\ \mathrm{ms}$, and $\sigma_1 = 0.5$. The median is $\mathrm{P50}_1 = 50 + 100 = \mathbf{150.0\ \mathrm{ms}}$; right skew lifts the mean to $50 + 100\,e^{0.125} \approx \mathbf{163.31\ \mathrm{ms}}$ (`13.31 ms` above median); the standard deviation is $\sqrt{100^2(e^{0.25}-1)e^{0.25}} \approx \mathbf{60.39\ \mathrm{ms}}$.

> **Failure Boundary**: When a hop exhibits bimodal switching (for example `30 ms` cache hits mixed with `600 ms` cold starts), a unimodal shifted log-normal underestimates high-quantile jumps and must be replaced with a mixture model.

Chaining $M$ independent hops, subtracting concurrent overlap $0 \le \Delta_{\mathrm{ovl}} \le \sum_i f_i$, and adding a shared congestion shock $S_{\mathrm{corr}} = \delta_s \ge 0$ occurring with probability $p_s$ gives $L_{\mathrm{V2V}} = \sum_{i=1}^M L_i - \Delta_{\mathrm{ovl}} + S_{\mathrm{corr}}$. Because its density is an $M$-fold convolution, quantiles do not add linearly.

#### Core Eq. 2: 8-Hop Moment Composition & P95/P99 Tail-Amplification Probability (`E10-02`)

$$
\begin{aligned}
\mathbb{E}[L_{\mathrm{V2V}}] &= \sum_{i=1}^{M}\left[f_i + m_i \exp\!\left(\frac{\sigma_i^2}{2}\right)\right] - \Delta_{\mathrm{ovl}} + p_s \delta_s, \\
\operatorname{Var}\!\left(\sum_{i=1}^{M} L_i\right) &= \sum_{i=1}^{M} m_i^2 \left(\exp(\sigma_i^2) - 1\right)\exp(\sigma_i^2).
\end{aligned} \tag{10-4}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Units & Range |
|---|---|---|---|
| $M$ | Structure | Total number of serial hops on the critical path | positive integer (`8` cascade, `4` Native S2S) |
| $\Delta_{\mathrm{ovl}}$ | Control | Fixed overlap masked by streaming or speculative prefill | `ms`, $0 \le \Delta_{\mathrm{ovl}} \le \sum_i f_i$ |
| $p_s,\; \delta_s$ | Input | Probability and magnitude of a shared congestion shock | $p_s \in [0, 1]$, $\delta_s \ge 0\ \mathrm{ms}$ |
| $\mathbb{E}[L_{\mathrm{V2V}}]$ | Target | Expected end-to-end V2V latency | `ms` |
| $\operatorname{Var}(\sum_i L_i)$ | Target | Variance of the raw independent $M$-hop sum (add $p_s(1-p_s)\delta_s^2$ for total variance) | `ms²` |

The more serial hops a turn crosses, the smaller the odds that every single hop escapes its upper tail. Derive the exact formula in two complementary-event steps: if one hop breaches its `P95` tail with probability $\alpha = 0.05$, it stays safe with probability $1 - \alpha$, so $M$ independent hops all stay safe with joint probability $(1 - \alpha)^M$:

$$
P(\text{all } M \text{ hops safe}) = (1 - \alpha)^M, \qquad P(\text{at least one tail hop}) = 1 - P(\text{all } M \text{ hops safe})
$$

Here $\alpha \in (0, 1)$ is the single-hop upper-tail probability and $M$ is the number of independent serial hops. Subtracting the all-safe probability from `1` yields the probability that at least one hop spikes:

$$
P(\text{at least one tail hop}) = 1 - (1 - \alpha)^M \tag{10-5}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Units & Range |
|---|---|---|---|
| $\alpha$ | Input | Per-hop upper-tail breach probability | $(0, 1)$, `0.05` for `P95` |
| $M$ | Structure | Number of independent serial stages | positive integer |
| $P(\text{at least one tail hop})$ | Target | Probability that a turn hits at least one tail hop | $[0, 1]$, strictly increasing in $M$ |

The two compact tables below summarize `E10-02` (6,000 Monte Carlo trials, $\alpha = 0.05$), contrasting 8-hop vs. 4-hop tail amplification and attributing cascade variance by module:

| Metric (`E10-02`, 6,000 Trials) | 8-Hop Typical Cascade | 4-Hop Native S2S | Engineering Takeaway |
|---|---:|---:|---|
| Tail-hit probability $1 - 0.95^M$ | **`33.66%`** (1 in 3 turns) | **`18.55%`** | Halving hops nearly halves tail hits |
| Summed medians $\sum \mathrm{P50}_i$ | `785.0 ms` | `295.0 ms` | Naive sums hide true tail behavior |
| Closed-form mean / simulated `P50` | `810.0` (sim `809.5`) / `802.8 ms` | `303.6` / `297.8 ms` | Skew lifts both mean and total `P50` |
| End-to-end **`P95`** / `P99` | **`927.6 ms`** (`1.182×`) / `995.8 ms` | **`343.9 ms`** / `372.4 ms` | Cascade `P99` crowds the `1 s` drop line |
| SLA pass rate | **`48.25%`** (`<= 800 ms`) | **`100.0%`** (`<= 500 ms`) | Over half of cascade turns breach SLA |

Attributing 8-hop cascade variance via $s_m^{\mathrm{var}} = \operatorname{Var}(L_m) / \operatorname{Var}(L_{\mathrm{V2V}})$ shows that four stages account for **`95.3%`** of total jitter variance:

| Pipeline Hop | `llm_ttft` | `asr_finalize` | `vad_semantic_eot` | `tts_ttfb` | Other 4 Hops Combined |
|---|---:|---:|---:|---:|---:|
| **Variance Share $s_m^{\mathrm{var}}$** | **`47.1%`** | `19.2%` | `16.7%` | `12.3%` | `4.7%` |

<details data-pdf-mode="open-compact"><summary>Derivation & Proof: Two-Hop Counterexample and Degenerate Limit (Why Both Summed P50 and Summed P95 Fail)</summary>

Let two independent hops each take `1 ms` with probability $p$ and `100 ms` with probability $1-p$. At $p = 0.95$, each hop has $\mathrm{P95}_i = 1\ \mathrm{ms}$ (sum `2 ms`), yet both being fast occurs with probability $0.95^2 = 0.9025 < 0.95$, pushing the true `P95` to **`101 ms`**. At $p = 0.60$, both being fast occurs with probability $0.36 < 0.50$, pushing even the total median to `101 ms`.

In `E10-02`'s 8-hop cascade, we observe the strict chain $\sum\mathrm{P50}_i(785.0) < \mathrm{P50}(802.8) < \mathbb{E}(810.0) < \mathrm{P95}(927.6) < \sum\mathrm{P95}_i(\mathbf{1{,}090.6\ \mathrm{ms}})$—all 8 independent hops simultaneously exceeding their `P95` has probability $0.05^8 \approx 3.9\times 10^{-11}$, as comonotonicity is required for quantiles to add. Degenerate limit: with no congestion shock and $\sigma_i \to 0$, $\exp(\sigma_i^2/2) \to 1$ and variance vanishes, collapsing Eq. `(10-4)` exactly to $\sum_i(f_i + m_i) - \Delta_{\mathrm{ovl}}$.

</details>

> **Failure Boundary**: When hops share a common upstream congestion source, the right-hand side of Eq. `(10-4)`'s variance equation gains $2\sum_{i<j}\operatorname{Cov}(L_i, L_j)$, pushing `P99` even higher; if overlap is large enough to trigger zero clipping, linear subtraction in the mean is no longer exact.

![Figure 50 End-to-end V2V latency waterfalls and quantile tail amplification across cascaded, speculative, and native S2S pipelines](../figures_en/fig50_ch10_v2v_latency_waterfall.png)

**Three questions to read Figure 50**:

- **How do the three horizontal bars in left panel `(a)` differ?** Standard cascade merges 8 hops into five blocks totaling **`785 ms`** (`70+160+135+245+175`), optimized cascade drops to **`370 ms`**, and Native S2S reaches **`295 ms`**.
- **What risk does right panel `(b)` expose?** Standard cascade reaches `p95 = 928 ms` and `p99 = 996 ms` right against the `1000 ms` stall wall, whereas optimized cascade (`p95 = 421 ms`) and Native S2S (`p95 = 344 ms`) stay safely in the left half.
- **How can you verify this interactively?** Open **[Lab 4 (Full-Duplex Latency & Barge-In Lab)](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en)**, toggle between the cascaded (`1,150 ms`) and native full-duplex (`320 ms`) presets and three endpoint presets (default VAD / `FireRedVAD` / `Parakeet-Realtime-EOU`), and drag the `VAD silence wait (100–600 ms)` and `network RTT (20–200 ms)` sliders to inspect the waterfall.

<a name="sec-10-2-3"></a>

### 10.2.3 Speculative Pre-Generation (`EagerEndOfTurn`) & Adaptive Clause Chunking

Without giving up cascaded controllability, production stacks reclaim `250–400 ms` via two temporal-overlap techniques (turn-trigger mechanics and `E09-04` live in [Chapter 9 §9.2.2](09_full-duplex-dialogue.md#sec-9-2-2)). The first is **speculative pre-generation** (such as Deepgram Flux `EagerEndOfTurn` and LiveKit pre-generation): once high end-of-turn probability appears, LLM prefill launches $T_{\mathrm{lead}}$ ahead of silence expiration and cancels cleanly if the caller continues speaking (`TurnResumed`).

#### Core Eq. 3: Expected Speculative Time Saved, Rollback Compute Cost & Seamless First-Clause Chunking (`E10-03`)

$$
\Delta L_{\mathrm{eager}} = (1 - p_{\mathrm{res}})\min\!\left(T_{\mathrm{lead}},\, L_{\mathrm{TTFT}}\right), \qquad \kappa_{\mathrm{comp}} = 1 + p_{\mathrm{res}}\, r_{\mathrm{spec}} \tag{10-6}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Units & Range |
|---|---|---|---|
| $T_{\mathrm{lead}}$ | Control | Lead time launching LLM before final endpoint confirmation | `ms`, $T_{\mathrm{lead}} > 0$ |
| $L_{\mathrm{TTFT}}$ | Input | Normal LLM time-to-first-token (masking ceiling) | `ms`, typically `150–250 ms` |
| $p_{\mathrm{res}}$ | State | False-alarm probability that the user resumes and cancels prefill | $[0, 1]$, typically `0.10–0.25` |
| $r_{\mathrm{spec}}$ | Input | Compute spent on a discarded speculation as a share of a normal turn | $(0, 1]$, typically `0.65` |
| $\Delta L_{\mathrm{eager}},\; \kappa_{\mathrm{comp}}$ | Target | Expected V2V latency saved and expected compute multiplier | `ms`, dimensionless ($\ge 1$) |

The second technique is **short first clause + full remaining sentence** chunking: as the LLM streams tokens, strip Markdown while protecting currency decimals and abbreviations like `Dr. Smith` (Chapter 5), flush the first $N_1$ words (e.g., 4 words) into stateful TTS (Cartesia persistent `context_id` or ElevenLabs `chunk_length_schedule`), and synthesize the rest during the first chunk's playback window $N_1 / r_{\mathrm{spk}}$:

$$
\Delta L_{\mathrm{chunk}} = \frac{N_{\mathrm{sent}} - N_1}{r_{\mathrm{LLM}}}, \qquad T_{\mathrm{ready},2} \le \frac{N_1}{r_{\mathrm{spk}}} \tag{10-7}
$$

Here, chunk 2's readiness time $T_{\mathrm{ready},2}$ explicitly sums the LLM generation time and TTS synthesis time for the remaining $(N_{\mathrm{sent}} - N_1)$ words:

$$
T_{\mathrm{ready},2} = (N_{\mathrm{sent}} - N_1)\!\left(\frac{1}{r_{\mathrm{LLM}}} + \frac{\mathrm{RTF}}{r_{\mathrm{spk}}}\right)
$$

Here $N_{\mathrm{sent}}$ and $N_1$ are total and first-chunk word counts, $r_{\mathrm{LLM}}$ and $r_{\mathrm{spk}}$ are LLM output and speaking rates (`words/s`), and $\mathrm{RTF}$ is TTS real-time factor. All symbols are summarized below:

| Symbol | Role | Plain-English Meaning | Dimension, Units & Range |
|---|---|---|---|
| $N_{\mathrm{sent}},\; N_1$ | Input / Control | Total words in the sentence and word count in the first flushed chunk | positive integers, $1 \le N_1 \le N_{\mathrm{sent}}$ |
| $r_{\mathrm{LLM}},\; r_{\mathrm{spk}}$ | Input | LLM token-to-word output rate and natural speech playback rate | `words/s` (e.g., `35` and `2.6`) |
| $\mathrm{RTF}$ | Input | Real-Time Factor (processing time / audio duration; `< 1` means faster than real time) | dimensionless, e.g., `0.15` |
| $T_{\mathrm{ready},2}$ | State | Total wait after first-chunk onset until chunk 2 finishes synthesis | `s` or `ms` |
| $\Delta L_{\mathrm{chunk}}$ | Target | First-audio latency reduction versus waiting for the full sentence | `s` or `ms` |

Checking `E10-03`: for speculative prefill ($L_{\mathrm{TTFT}} = 190\ \mathrm{ms}$, $T_{\mathrm{lead}} = 160\ \mathrm{ms}$, $r_{\mathrm{spec}} = 0.65$), $p_{\mathrm{res}} = 10\%$ saves $0.9 \times 160 = \mathbf{144.0\ \mathrm{ms}}$ (`1.065×` compute), and even `25%` false alarms save `120.0 ms` (`1.1625×`). For clause chunking ($N_{\mathrm{sent}} = 14$, $N_1 = 4$, $r_{\mathrm{LLM}} = 35$, TTS `TTFB = 100 ms`, $\mathrm{RTF} = 0.15$, $r_{\mathrm{spk}} = 2.6$), the four steps work out as follows:

| Calculation Step | Arithmetic Expression | Result | Engineering Meaning |
|---|---|---|---|
| **1. Full 14-word first audio** | `14 / 35 × 1000 + 100` | `500.0 ms` | Baseline waiting for the entire sentence |
| **2. First 4-word chunk first audio** | `4 / 35 × 1000 + 100` | **`214.3 ms`** | Cuts **`285.7 ms`** off first-audio delay |
| **3. First 4-word playback window** | `4 / 2.6 × 1000` | **`1,538.5 ms`** | Audio cover time shielding background compute |
| **4. Remaining 10-word ready time $T_{\mathrm{ready},2}$** | `10 × (1/35 + 0.15/2.6) × 1000` | **`862.6 ms`** | Well below `1,538.5 ms` for seamless splice |

> **Failure Boundary**: Speculative execution applies strictly to read-only text generation; firing side-effect tools (payments, SMS) before final EOT confirmation risks irreversible dirty writes if the caller continues and revises intent, so speculative branches must block all mutating tools until final EOT commits.

<a name="sec-10-2-4"></a>

### 10.2.4 Opus Packet Loss Concealment (PLC) & PSTN/HFP Narrowband Spectral Destruction

Once voice enters wireless and telephony networks, two physical signal distortions dominate: **boundary clicks from burst packet loss**, and **PSTN `3.4 kHz` brick-wall low-pass filtering combined with 8-bit companding**.

- **Packet Loss Concealment (PLC) & Opus DRED**: At 16 kHz, each `20 ms` frame holds `320` samples, and naive zero-fill injects harsh boundary clicks. Causal linear PLC branches by speech physics: **voiced speech** (like vowels `/a/`) vibrates periodically at pitch period $\hat{T}_0$, so PLC repeats the last full pitch cycle with gentle fade-out; **unvoiced speech** (like `/s/`) is aperiodic airflow friction where repeating a cycle would create metallic buzzing, so PLC damps smoothly from the last sample. In `E10-05` (5% burst loss, 6 frames), causal PLC raises SNR from `13.50 dB` to `14.50 dB`, cuts LSD from `0.79 dB` to **`0.46 dB`**, and slashes click MSE by **`75.46%`** (**`+9.89 dB`** and **`98.26%`** on the real-speech WAV). Modern WebRTC adds **Opus DRED** neural redundancy for `10%–20%` severe loss.
- **G.711 $\mu$-law & the `3.4 kHz` Fricative Brick Wall**: Two quick definitions first: **companding** (compressing + expanding) boosts quiet sounds before 8-bit quantization at the sender and restores them at the receiver, devoting finer ticks to soft consonants; **`dBFS`** measures loudness below digital full scale (`0 dBFS`), so `-32 dBFS` is roughly `2.5%` of full amplitude. Logarithmic $\mu$-law ($\mu = 255$) refines step size near zero by `~46×`, lifting `-32 dBFS` SQNR in `E10-07` from `18.74 dB` (linear 8-bit PCM) to **`36.23 dB`** (**`+17.48 dB`**). Yet the `300–3400 Hz` telephony passband annihilates `4.0–8.0 kHz` voiceless fricatives: on `E10-06` (`18.86%` in `[3.8, 7.6] kHz`), 7 kHz mSBC retains **`100.0%`**, whereas `3.4 kHz` PSTN/CVSD drops to **`0.0%`** (`-112.76 dB` at $10^{-12}$ floor), causing `"F"`/`"S"` and `"fifteen"`/`"sixteen"` phone errors.

<details data-pdf-mode="open-compact"><summary>Derivation & Proof: Autocorrelation-Gated Causal PLC and ITU-T G.711 mu-law Companding (Eqs. 10-8, 10-9)</summary>

**(1) Autocorrelation-Gated Causal PLC (`E10-05`)**: Search lags $l \in [50, 160]$ over prior received frames (corresponding to $f_0 \ge 100\ \mathrm{Hz}$ at 16 kHz) for peak normalized autocorrelation $\rho_{\max}$ and pitch period $\hat{T}_0$, with consecutive-loss count $c \ge 1$:

$$
\rho(l) = \frac{\sum_{n} \tilde{x}[n]\,\tilde{x}[n+l]}{\sqrt{\sum_n \tilde{x}[n]^2 \sum_n \tilde{x}[n+l]^2}}, \qquad \hat{y}_{\mathrm{PLC}}[n] = \begin{cases}
\gamma^{c-1}\left(1 - \beta_{\mathrm{plc}} \frac{n}{L_f}\right) x_{\mathrm{hist}}[n \bmod \hat{T}_0], & \rho_{\max} \ge \rho_{\mathrm{th}}, \\
\gamma_{\mathrm{uv}}^{c-1}\, x_{\mathrm{hist}}[-1]\, e^{-\alpha_{\mathrm{uv}} n / L_f}, & \rho_{\max} < \rho_{\mathrm{th}}.
\end{cases} \tag{10-8}
$$

Here $\rho_{\mathrm{th}} = 0.45$ gates voicing, $x_{\mathrm{hist}}[n \bmod \hat{T}_0]$ indexes the last complete $\hat{T}_0$-sample pitch cycle before loss, voiced frames use $\gamma = 0.80, \beta_{\mathrm{plc}} = 0.20$, and unvoiced frames use $\gamma_{\mathrm{uv}} = 0.50, \alpha_{\mathrm{uv}} = 8.0$. As $c \to \infty$, $0.80^{c-1} \to 0$ ensures smooth muting during extended dropouts. On the companion WAV mask (6 dropped frames, 3 originally silent), click MSE drops by **`98.26%`** across both 10 masked boundaries and 5 modified-frame boundaries.

**(2) ITU-T G.711 $\mu$-law Logarithmic Companding (`E10-07`)**: With $\mu = 255$ and symmetric mid-tread 8-bit quantization $Q_8[\cdot]$ (mapping $0 \mapsto 0$ to eliminate silence DC offset):

$$
F(x) = \operatorname{sgn}(x)\frac{\ln(1 + \mu |x|)}{\ln(1 + \mu)}, \qquad \hat{x} = F^{-1}(Q_8[F(x)]) = \operatorname{sgn}(\hat{y})\frac{(1 + \mu)^{|\hat{y}|} - 1}{\mu} \tag{10-9}
$$

At $x = 0.025$ (`-32 dBFS`), $F(0.025) \approx 0.360$ (`14.4×` dynamic expansion); the local slope $F'(x) = \mu / ((1 + \mu|x|)\ln(1 + \mu))$ reaches `45.99` at zero—refining step size by `45.99×`, which equals $\log_2(45.99) \approx \mathbf{5.52}$ extra effective bits—and drops to `0.180` at full scale (`-4.64 dB` on `-6 dBFS` loud vowels). By L'Hôpital's rule, $\mu \to 0^+$ recovers linear PCM $F(x) = x$.

</details>

![Figure 51 20 ms packet-loss PLC recovery versus Bluetooth HFP and PSTN 3.4 kHz narrowband fricative spectral loss](../figures_en/fig51_ch10_plc_hfp_spectrum_loss.png)

**Three questions to read Figure 51**:

- **Why is the red curve slightly above the green curve at `0%` loss in `(a)`?** At zero loss, red triangles show uncompressed PCM (`4.40`), whereas green circles carry Opus codec baseline loss (`4.25`); once loss enters `1%–5%`, no-PLC plunges below `PESQ = 3.0`, while **Opus DRED** holds `3.25+` at `20%` loss.
- **What does the pink fricative band in `(b)` reveal?** Voiceless fricatives in `4.5–6.6 kHz` survive cleanly under the 7 kHz mSBC illustrative curve, but drop `-95 dB` under the `3.4 kHz` PSTN/CVSD curve (matching `E10-06`'s physical high-frequency loss despite different integration bands and floor).
- **What is the triage takeaway?** Use DRED for packet loss, and prevent narrowband blindness with telephony-domain ASR fine-tuning plus wideband G.722/Opus negotiation.

---

<a name="sec-10-3"></a>

## 10.3 Asynchronous Tool Calling, Barge-In Rollback & Client Audio Traps

Once voice crosses the network, the three hardest-to-reproduce production bugs come from synchronous database dead air, phantom context drift after barge-in, and browser/Bluetooth client audio traps.

<a name="sec-10-3-1"></a>

### 10.3.1 Non-Blocking Async Tools, Two-Stage Fillers, MCP & Three-Zone PII Redaction

Making a caller wait `2.5 s` in silence for a flight lookup feels like a dropped call. Mature systems coordinate a two-stage timeline: `t = 0 ms` fires `search_flight` asynchronously $\to$ `t = 350 ms` plays a stage-1 filler ("Sure, checking tomorrow's 10 AM flights") $\to$ `t = 2.0 s` plays a stage-2 heartbeat ("Still verifying seat availability") if still pending $\to$ `t = 2.6 s` returns with `WHEN_IDLE` and reports fares cleanly after the current clause ends. The teaching scheduler admits each unique `call_id` at most once so duplicate late replies cannot re-enter after a barge-in flush.

Across native non-blocking protocols (`gemini-3.8/4-live`, `gemini-live-1`, Amazon `Nova 2.5 Sonic`, and `NemotronLabs VoiceChat`), standard async mode attaches three scheduling directives to `FunctionResponse`: **`INTERRUPT`** (immediate override for fraud alerts), **`WHEN_IDLE`** (queue until current speech ends), and **`SILENT`** (background context update such as CRM notes). Mind the contract shift across Gemini Live thinking modes:

| Gemini Live Mode | Endpoints & `thinking_level` | Tool Declaration Constraint | Response Scheduling & Turn Signal |
|---|---|---|---|
| **Standard / Fast Default** | `gemini-live-1` / `gemini-3.8-live`; `gemini-4-live` (omitted or `MINIMAL`) | Supports both `NON_BLOCKING` (default) and `BLOCKING` | Supports `INTERRUPT` / `WHEN_IDLE` / `SILENT`; closes with `turnComplete: true` |
| **Extended Thinking / Deep** | `gemini-3.8-live-extended-thinking`; `gemini-4-live` (`LOW`/`MEDIUM`/`HIGH`) | **`NON_BLOCKING` only** (`BLOCKING` triggers an API error) | Three-tier scheduling unsupported; track `server_content.interaction_status` (`IN_PROGRESS` / `IDLE`) |

For CRM and ticketing backends, open-source **Model Context Protocol (MCP**, `modelcontextprotocol/python-sdk`, MIT) is natively integrated across OpenAI Realtime Remote MCP, xAI Grok Voice, LiveKit Agents, and Pipecat. Production voice MCP obeys three timing rules, paired with three-zone PII redaction in regulated finance and healthcare (full walkthrough in [HB-07 Workshop 1](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)):

- **Three MCP Timing Rules**: Enumerate tool schemas during call warm-up, speak fillers near `~350 ms` with heartbeats every `~3.0 s` for slow calls, and pair user revisions with generation fencing to drop stale replies.
- **Three-Zone Real-Time PII Redaction**: (1) Mask card/ID numbers inline after streaming ASR before entering history; (2) route RFC 4733 DTMF or spoken OTPs straight to auth endpoints outside LLM context; (3) mute-redact recordings and logs asynchronously before storage.

<a name="sec-10-3-2"></a>

### 10.3.2 Barge-In Context Rollback: Eliminating "Phantom Context"

Modern streaming TTS and Native S2S synthesize far faster than real-time playback ($\mathrm{RTF} \approx 0.10\text{–}0.20$). An `8.0 s`, 24-word confirmation takes only `1.2 s` to generate and append to model history and playback buffers. If the user interrupts at `2.15 s`, `5.85 s` of buffered audio vanish unplayed; without history rollback, the model hallucinates that it already read out the trailing 6-digit confirmation code.

#### Core Eq. 4: Playback-Clock Phantom Rollback & Barge-In TTS Waste Ratio (`E10-09`)

Given word timestamps $\{(w_m, t_m^{\mathrm{start}}, t_m^{\mathrm{end}})\}_{m=1}^{M}$ (all in `ms`) and actual client playback time $t_{\mathrm{play}} = t_{\mathrm{barge}} + t_{\mathrm{flush}}$ (where $t_{\mathrm{barge}}$ is barge-in trigger time and $t_{\mathrm{flush}}$ is flush delay, both in `ms`), production systems truncate history with two granularities. **Millisecond coverage rollback** (OpenAI Realtime `conversation.item.truncate` with `audio_end_ms`) measures word by word and keeps any word played past half ($\ge \theta_{\mathrm{cov}} = 50\%$); **chunk-acknowledgment rollback** (Twilio Media Streams `mark` + `clear`) works like **signing for parcel boxes**—every 4 words ship in one `mark` box, and only boxes signed off completely are kept while any half-played box is discarded conservatively:

$$
\begin{aligned}
\mathcal{H}_{\mathrm{ms}}(t_{\mathrm{play}}) &= \left\{\, m \;\middle|\; \frac{\max\!\left(0,\,\min(t_{\mathrm{play}}, t_m^{\mathrm{end}}) - t_m^{\mathrm{start}}\right)}{t_m^{\mathrm{end}} - t_m^{\mathrm{start}}} \ge \theta_{\mathrm{cov}} \,\right\}, \\
\mathcal{H}_{\mathrm{mark}}(t_{\mathrm{play}}) &= \left\{\, m \;\middle|\; \max_{k:\,\mathrm{mark}(k)=\mathrm{mark}(m)} t_k^{\mathrm{end}} \le t_{\mathrm{play}} \,\right\}.
\end{aligned} \tag{10-10}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Units & Range |
|---|---|---|---|
| $t_{\mathrm{play}}$ | Input | Milliseconds actually played by the client speaker at barge-in ($t_{\mathrm{barge}} + t_{\mathrm{flush}}$) | `ms`, $t_{\mathrm{play}} \ge 0$ |
| $t_m^{\mathrm{start}},\; t_m^{\mathrm{end}}$ | Input | Playback start and end timestamps of word $m$ in synthesized audio | `ms`, $0 \le t_m^{\mathrm{start}} < t_m^{\mathrm{end}}$ |
| $\theta_{\mathrm{cov}}$ | Control | Minimum fraction of a word played to count as heard (`0.5` = midpoint rule) | $[0, 1]$, typically `0.50` |
| $\mathrm{mark}(m)$ | Structure | Twilio chunk acknowledgment ID enclosing word $m$ | discrete chunk ID |
| $\mathcal{H}_{\mathrm{ms}},\; \mathcal{H}_{\mathrm{mark}}$ | Target | Word index prefixes retained in history after ms or mark rollback | prefix subsets of $\{1,\dots,M\}$ |

We simultaneously quantify billing overhead from faster-than-real-time pre-buffering via the **barge-in TTS waste ratio** (undefined when $C_{\mathrm{heard}} = 0$, in which case raw counts are reported):

$$
\eta_{\mathrm{waste}} = \frac{C_{\mathrm{synth}} - C_{\mathrm{heard}}}{C_{\mathrm{heard}}} \tag{10-11}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Units & Range |
|---|---|---|---|
| $C_{\mathrm{synth}}$ | Input | Total characters billed and synthesized by the TTS vendor this turn | non-negative integer |
| $C_{\mathrm{heard}}$ | Input | Characters actually played and heard by the user before barge-in | positive integer (undefined at `0`) |
| $\eta_{\mathrm{waste}}$ | Target | Wasted pre-synthesized characters per heard character | non-negative real, unthrottled bound $\approx 1/\mathrm{RTF} - 1$ |

The table below traces `E10-09`'s 24-word confirmation (`110` chars total, `34` in words 1–6; `333.3 ms/word`, `7,999.2 ms` total; one `mark` box per 4 words; synthesized in `1,199.9 ms` at $\mathrm{RTF} = 0.15$) when interrupted at $t_{\mathrm{play}} = 2{,}150.0\ \mathrm{ms}$ (`5,849.2 ms` buffered):

| Word Span & `mark` Box | Playback Span (`ms`) | Coverage at `2,150.0 ms` | Millisecond $\mathcal{H}_{\mathrm{ms}}$ (`50%`) | Box Rollback $\mathcal{H}_{\mathrm{mark}}$ |
|---|---|---|---|---|
| **Words 1–4 (Box `m0`)** | `0.0 – 1,333.2` | `100.0%` (full box signed) | **Keep** (4 words) | **Keep** (4 words) |
| **Words 5–6 (Box `m1` first half)** | `1,333.2 – 1,999.8` | `100.0%` (`m1` incomplete) | **Keep** (total **`6`** words) | **Drop** (`m1` ends `2,666.4 ms`) |
| **Word 7 (Box `m1` word 3)** | `1,999.8 – 2,333.1` | `(2150.0-1999.8)/333.3 =` **`45.1%`** | **Drop** (`< 50%`) | **Drop** |
| **Words 8–24 (Boxes `m1`–`m5`)** | `2,333.1 – 7,999.2` | `0.0%` (unplayed buffer) | **Drop** | **Drop** |

Without rollback, `18/24 = 75.0%` remain phantom words; millisecond rollback keeps **`6` words**, `mark` rollback keeps **`4` words**, and single-turn waste reaches $\eta_{\mathrm{waste}} = (110 - 34) / 34 = \mathbf{223.53\%}$. Because Twilio echoes cleared pending marks after `clear`, freeze the confirmed contiguous prefix before emitting `clear`; neural **Self-Listening** (`arXiv:2609.05592`) is covered in [Chapter 9 §9.2.3](09_full-duplex-dialogue.md#sec-9-2-3).

> **Failure Boundary**: When a TTS API lacks word-level timestamps and clients interpolate linearly by character count, speaking-rate swings and punctuation pauses shift confirmation codes by `150–300 ms`, causing dropped digits or phantom leaks.

![Figure 120 Barge-in playback-millisecond context rollback state machine and phantom token eviction flow](../figures_en/fig120_concept_bargein_rollback_state.png)

**Three questions to read Figure 120**:

- **How does top panel `(a)` compute the `60%` phantom share?** A `T_gen = 4.0 s` reply interrupted at `T_play = 1600 ms` leaves `(4.0 - 1.6)/4.0 = 60%` unplayed, cleared via a four-step loop: read clock, flush buffer, call `item.truncate(1600 ms)`, and reset KV state.
- **Which browser outage does bottom panel `(b)` preview?** The red path routing `AudioWorklet` straight into `audioContext.destination` severs the WebRTC AEC reference bus (`ERLE ≈ 0 dB`), whereas the green path through `MediaStreamAudioDestinationNode` to an unmuted `<audio>` tag restores `ERLE ≥ 25 dB`.
- **Can production omit either half?** Top cures logical hallucination (misremembering what was said) while bottom cures physical acoustic hallucination (hearing one's own echo); both are mandatory.

<a name="sec-10-3-3"></a>

### 10.3.3 Production Client Audio Traps: WebAudio, Chromium Bug 687574, Bluetooth & Mobile

At least half of production tickets claiming "the AI keeps interrupting itself" or "Bluetooth accuracy collapsed" originate in client audio stacks rather than cloud models. Picture browser real-time voice as a **three-station restaurant**: the **UI main thread** is the dining-room host handling screen draws and button clicks, the **Web Worker** is the prep cook running networking and anti-aliased resampling, and the **AudioWorklet** is the line chef on the real-time audio stove (`128`-sample render quantum `~2.67 ms` at 48 kHz, zero heap allocation inside `process()`).

Four browser rules follow immediately. First, eliminate the deprecated main-thread `ScriptProcessorNode` that drags cooking into the dining room. Second, pass audio between prep cook and line chef across a lock-free pass-through counter (`SharedArrayBuffer + Atomics`, requiring `COOP: same-origin` and `COEP: require-corp`) instead of shouting across high-rate `postMessage()`. Third, run anti-aliasing low-pass filtering inside the Worker before downsampling `48 / 44.1 kHz` to `16 / 24 kHz`. Fourth, invoke `await audioCtx.resume()` synchronously inside the user's "Start Call" gesture to prevent iOS Safari autoplay deadlock.

On speakerphone or laptop speakers, connecting `AudioWorklet` straight to `audioContext.destination` hits **Chromium Bug 687574**: Chromium's built-in `libwebrtc` AEC3 receives no far-end playback reference, so even `5%` acoustic leakage trips VAD into a **self-barge-in death spiral**. Fix this by playing audio over native WebRTC `RTCPeerConnection` tracks, or piping WebAudio through a `MediaStreamAudioDestinationNode` attached to a hidden yet **unmuted (`muted = false`)** `<audio>` element.

#### Core Eq. 5: NLMS Acoustic Echo Cancellation & Cold-Start Convergence (Sole Client AEC Derivation, `E10-08`)

An adaptive echo canceller uses weight vector $\mathbf{w}[n]$ to track the loudspeaker-to-microphone room impulse response $\mathbf{h}$ in real time, subtracting estimated far-end echo from microphone capture $d[n]$:

$$
e[n] = d[n] - \mathbf{w}^\top[n]\,\mathbf{x}[n], \qquad \mathbf{w}[n+1] = \mathbf{w}[n] + \frac{\mu_{\mathrm{step}}}{\|\mathbf{x}[n]\|_2^2 + \varepsilon}\, e[n]\,\mathbf{x}[n] \tag{10-12}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Units & Range |
|---|---|---|---|
| $\mathbf{x}[n]$ | Input | Far-end playback reference vector over the past $L$ samples | $\mathbb{R}^{L}$; zeroed when reference bus disconnects |
| $d[n]$ | Input | Raw microphone signal (near-end speech + room echo + noise) | scalar, normalized PCM amplitude |
| $\mathbf{w}[n]$ | State | Estimated room echo impulse-response weights (cold start $\mathbf{0}$) | $\mathbb{R}^{L}$ |
| $e[n]$ | Target | Echo-cancelled residual fed to VAD and ASR | scalar |
| $\mu_{\mathrm{step}},\; \varepsilon$ | Control | Normalized step size (stable for $0 < \mu_{\mathrm{step}} < 2$) and regularization floor | typically $\mu_{\mathrm{step}} \in [0.15, 0.60]$, $\varepsilon > 0$ |

Three physical reasons explain every piece of Eq. `(10-12)`:

1. **Why subtract $\mathbf{w}^\top[n]\mathbf{x}[n]$**: Multiplying far-end reference $\mathbf{x}[n]$ by estimated room path $\mathbf{w}[n]$ yields the predicted echo; subtracting it from mic capture $d[n]$ leaves clean near-end user speech in residual $e[n]$.
2. **Why update along $e[n]\mathbf{x}[n]$**: When residual and reference share the same sign, echo was under-subtracted so weights grow; opposite signs mean over-subtraction so weights shrink, steering $\mathbf{w}[n]$ step by step toward true room response $\mathbf{h}$.
3. **Why divide by $\|\mathbf{x}[n]\|_2^2 + \varepsilon$**: Normalizing by far-end power $\|\mathbf{x}[n]\|_2^2$ stops loud playback bursts from overshooting and oscillating, while tiny floor $\varepsilon > 0$ prevents division by zero during far-end silence ($\|\mathbf{x}\|_2^2 = 0$).

The five-step 1-tap trace below ($h = 0.5$, $\mu_{\mathrm{step}} = 0.5$, constant $x = 1$, $\varepsilon \approx 0$) contrasts learning without DTD versus freezing with a **Geigel Double-Talk Detector (DTD)** when the caller shouts $s = 2.0$ at step 4:

| Step $n$ | Event & Mic Signal $d[n]$ | Residual $e[n] = d[n] - w[n]\cdot 1$ | Without DTD $w[n+1]$ | With Geigel DTD |
|---|---|---|---|---|
| `0` | Pure echo ($d = 0.5$, cold start $w[0]=0$) | `0.5000` | `0 + 0.5×0.5 = 0.2500` | `0.2500` (learns) |
| `1` | Pure echo ($d = 0.5$) | `0.2500` | `0.25 + 0.125 = 0.3750` | `0.3750` (error halves) |
| `2` | Pure echo ($d = 0.5$) | `0.1250` | `0.375 + 0.0625 =` **`0.4375`** | **`0.4375`** (near `0.5`) |
| `3` | Pure echo check (if silence continues) | `0.0625` | `0.4688` | `0.4688` |
| `4` (from $w=0.4375$, shout) | Caller shouts $s = 2.0 \Rightarrow d = 2.5$ | `2.5 - 0.4375 = 2.0625` | **`1.4688`** (diverges!) | **`0.4375`** ($\lvert 2.5\rvert > 0.5$ frozen) |

In `E10-08`, missing reference (`ERLE = 0 dB`) triggers false self-barge-in on **`53.19%`** of playback frames (**`88.06%`**, or `59/67` frames, on the companion real-speech WAV), whereas `22 dB` AEC3 cuts false barge-in to **`0.0%`**. A 48-tap NLMS filter averages `8.94 dB` ERLE over the first `250 ms` and converges to **`29.11 dB`** in the final `250 ms`.

<details data-pdf-mode="open-compact"><summary>Derivation & Proof: NLMS Mean-Square Contraction Condition 0 &lt; mu_step &lt; 2 and Double-Talk Freeze Criterion</summary>

Define the weight error $\tilde{\mathbf{w}}[n] = \mathbf{h} - \mathbf{w}[n]$. Under noiseless pure echo, $e[n] = \tilde{\mathbf{w}}^\top[n]\mathbf{x}[n]$. Letting $\varepsilon \to 0$ and subtracting Eq. `(10-12)` from $\mathbf{h}$ yields the squared-norm contraction:

$$\|\tilde{\mathbf{w}}[n+1]\|_2^2 - \|\tilde{\mathbf{w}}[n]\|_2^2 = -\frac{\mu_{\mathrm{step}}(2 - \mu_{\mathrm{step}})}{\|\mathbf{x}[n]\|_2^2}e^2[n]$$

Hence weight error strictly contracts if and only if **$0 < \mu_{\mathrm{step}} < 2$** ($\mu_{\mathrm{step}} = 1$ gives fastest single-step projection; production picks `0.15–0.60` to curb noise misadjustment). Echo suppression depth $\mathrm{ERLE} = 10\log_{10}(\mathbb{E}[d^2[n]] / \mathbb{E}[e^2[n]])$ is valid strictly on pure far-end windows. During double-talk, near-end speech $s[n]$ injects perturbation $\mu_{\mathrm{step}} s[n]\mathbf{x}[n] / (\|\mathbf{x}[n]\|_2^2 + \varepsilon)$, requiring Geigel DTD ($|d[n]| > \gamma_{\mathrm{dtd}}\max|x[n-k]|$) with a `30 ms` (`480`-sample) freeze hangover; strongly nonlinear speakers can cascade lightweight neural **DTLN-aec** (`arXiv:2010.14337`, MIT) to suppress residual nonlinear echo.

</details>

> **Failure Boundary**: At cold start `t = 0` ($\mathbf{w}[0] = \mathbf{0}$), both WebRTC AEC3 and Apple `VoiceProcessingIO` need `2–5 s` of active playback to converge on the room response; raise barge-in thresholds slightly during the opening `1.5 s` or play a soft chime first.

Consumer audio quality drops most abruptly the moment a user dons Bluetooth earbuds. Classic Bluetooth splits one-way high-fidelity audio (**A2DP**, `44.1/48 kHz`) from bidirectional voice (**HFP** over **SCO/eSCO**), so opening a Bluetooth microphone exits A2DP and drops into mono HFP:

| Bluetooth Profile / Codec | Sample Rate & Effective Bandwidth | Typical Stack Latency | Production Impact on Voice Agents |
|---|---|---|---|
| **HFP 1.5 (CVSD)** | `8 kHz` mono · `300–3400 Hz` | **`100–200 ms`** incl. OS buffers | Harsh tin-can sound and slope-overload noise; erases fricatives and spikes ASR errors |
| **HFP 1.6–1.8 (mSBC)** | `16 kHz` mono · `50–7000 Hz` | **`80–150 ms+`** incl. jitter buffer | Usable intelligibility, but aggressive compression strips fine high-frequency harmonics |
| **LE Audio / HFP 1.9 (LC3-SWB)** | `32–48 kHz` · up to **`16 kHz`** | **`20–30 ms`** codec + stack | Near-transparent voice and strong PLC, though cross-vendor OS adoption remains uneven |

Mobile platforms hide three additional pitfalls:

- **iOS Hardware AEC & Bluetooth Routing**: Enabling hardware AEC requires setting `AVAudioSession` to `.playAndRecord` plus `.voiceChat` and `.defaultToSpeaker` (switching to `.default` silently disables hardware AEC); `.allowBluetoothA2DP` preserves high-fidelity playback via the phone mic, but fails once the phone enters a pocket.
- **iOS WKWebView Track Toggling**: Repeatedly flipping `MediaStreamTrack.enabled` frequently corrupts the underlying audio graph; tear down and recreate the full `MediaStream` instead.
- **Android Double-Talk Clipping**: Vendor ROMs under `MODE_IN_COMMUNICATION` often mistake loud near-end barge-in for echo and mute the user; hybrid wrapper apps often require native audio bridges.

The table below catalogs 6 deterministic `2.56 s`, `16 kHz` demos generated by [`generate_ch12_audio.py`](../codes/chapters/ch12/examples/generate_ch12_audio.py) from real Mandarin female speech (`zh_female_clean.wav`, `4.1 kHz` high-shelf boosted across `[0.08–0.50 s]` and `[0.56–2.48 s]`) plus real Mandarin male barge-in (`zh_male_clean.wav`), archived in [`MANIFEST.json`](../codes/chapters/ch12/audio/MANIFEST.json) with shared export gain `0.883139` (lower volume before listening):

| Demo Audio (`2.56 s`, `16 kHz`, shared gain `0.883139`) | Key Listening Timestamps | RMS / Peak Level (dBFS) | One-Line Quantitative Takeaway |
|---|---|---|---|
| [ch12_clean_16k_wideband.wav](../codes/chapters/ch12/audio/ch12_clean_16k_wideband.wav) | Real female speech fricatives across `[0.08–0.50 s]` and `[0.56–2.48 s]` | `-20.74` / `-3.93` | Wideband baseline: **`15.63%`** high-frequency fricative share |
| [ch12_loss5_zerofill.wav](../codes/chapters/ch12/audio/ch12_loss5_zerofill.wav) | 6 dropped `20 ms` frames (`5%` burst) with audible clicks | `-20.81` / `-3.93` | Naive zero-fill: SNR drops to **`17.45 dB`** |
| [ch12_loss5_linear_plc.wav](../codes/chapters/ch12/audio/ch12_loss5_linear_plc.wav) | Same 6 dropped frames with boundary clicks smoothed out | `-20.76` / `-3.93` | Causal linear PLC: SNR **`27.34 dB`** (**`+9.89 dB`**), **`98.26%`** click reduction |
| [ch12_bluetooth_hfp_cvsd_8k.wav](../codes/chapters/ch12/audio/ch12_bluetooth_hfp_cvsd_8k.wav) | `[0.08–2.48 s]` muffled fricatives plus slope noise | `-22.63` / `-3.83` | Bluetooth HFP CVSD: **`0.0%`** fricative retention, **`5.12 dB`** SNR |
| [ch12_pstn_g711_mulaw_3k4.wav](../codes/chapters/ch12/audio/ch12_pstn_g711_mulaw_3k4.wav) | Same two speech spans sheared off by `3.4 kHz` brick wall | `-22.74` / `-3.74` | PSTN G.711 $\mu$-law: **`0.0%`** fricative retention, **`4.93 dB`** SNR |
| [ch12_aec_echo_bleed.wav](../codes/chapters/ch12/audio/ch12_aec_echo_bleed.wav) | `[0.10–1.92 s]` far-end female bleed + `[1.56–2.46 s]` near-end male barge-in | `-16.26` / `-1.41` | Chromium Bug 687574: **`88.06%`** (`59/67`) playback frames false-barge-in |

![Figure 10-SVG Browser AEC and Bluetooth HFP pitfalls alongside multi-turn O(K^2) sliding-window cost capping](../figures_en/svg/svg_ch10_browser_aec_pitfalls.svg)

**Three questions to read Figure 10-SVG**:

- **How does top panel `(a)` unpack browser echo and Bluetooth narrowband traps?** The left red box shows `AudioWorklet` wired straight to `destination`, bypassing Chromium AEC3 reference (`ERLE ≈ 0 dB`) and triggering self-barge-in; the green box routes `RTCPeerConnection → native <audio>` to feed the far-end reference, restoring `ERLE ≈ 22 dB` and `0.0%` false barge-in; the right orange box highlights Bluetooth HFP forcing `8 kHz` narrowband and slicing `/s/` and `/f/` above `3.4 kHz`.
- **How does bottom panel `(b)` flatten a 40-turn quadratic bill into linear growth?** Uncompressed history re-sends accumulate quadratically to `819,000 tok`; enabling sliding-window capping at $W_{\mathrm{trig}} = 25{,}000\ \mathrm{tok}$ triggers at turn 24, cutting cumulative history to `527,450 tok` (`35.6%` history-only reduction) and pulling full-stack per-minute cost back to `USD 0.0930/min` (`31.98%` savings; derived in §10.4.2 and `E10-14`).
- **Where can you test latency, barge-in, and three-track billing live?** Open **[Lab 4 (Full-Duplex Latency, Barge-In & 3-Track Billing Lab)](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en)** to toggle cascaded versus native presets and trigger the cafe-noise backchannel counterexample, then scroll to Section 04 to sweep monthly call minutes $M$ and turn count $K$ for live three-track bills and dual-H100 HA break-even.

---

<a name="sec-10-4"></a>

## 10.4 Three-Track Voice Agent Cost Economics & Self-Hosted GPU Break-Even (2026-12-25 Snapshot)

Two economic laws govern whether a voice product makes money: **asymmetric modality pricing**—where TTS bills per spoken character, streaming STT bills per connected minute including silence, and Native S2S bills per audio token or session second—and **quadratic compounding of multi-turn stateful context**.

> **2026-12-25 Commercial Pricing & Schedule Note**: All commercial list prices, launch statuses, and shutdown schedules in this section follow public list rates verified as of `2026-12-25`, archived in [2026-12 Pricing Snapshot](../reports/snapshots/2026-12.json). The main text focuses on the three-track billing equations and 5 representative stacks; full dynamic STT/TTS/S2S rates, an interactive three-track calculator, and EOL countdowns live in **[Ecosystem & Three-Track Cost Dashboard (`ecosystem.html`)](../site_en/ecosystem.html) Tab 4**, alongside the interactive monthly-volume and dual-H100 HA calculator in **[Lab 4 Section 04](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en)**.

<a name="sec-10-4-1"></a>

### 10.4.1 Standardized 5-Minute Call Profile & Cascaded Per-Minute Cost Anatomy

To compare cascades, commercial S2S, and self-hosted GPUs on equal footing, we anchor on one standardized **5.0-minute (300 s), 10-turn enterprise support call**: each turn lasts `30 s` (`12 s` user speech at 40%, `12 s` agent speech at 40%, and `6 s` silence at 20%). At `850 chars/min`, the agent delivers `1,700` heard characters over 2.0 speaking minutes; adding **`20%`** barge-in pre-buffering waste brings synthesized volume to `2,040` characters. With a system prompt $P_0 = 1{,}000$ text tokens, $\Delta_{\mathrm{txt}} = 100$ tokens per turn, and `500` total output tokens, the 10-turn input and uncached totals compute directly:

$$
I_{\mathrm{txt}}(10) = 10 \times 1{,}000 + \frac{10 \times 9}{2} \times 100 = 14{,}500, \qquad I_{\mathrm{unc}} = 1{,}000 + 9 \times 100 = 1{,}900
$$

Here turn 1 writes the `1,000`-token system prompt uncached, turns 2–10 add `100` fresh uncached tokens each, and all remaining $I_{\mathrm{cac}} = 14{,}500 - 1{,}900 = 12{,}600$ tokens hit prefix cache.

#### Core Eq. 6: Full-Stack Per-Minute Cascaded Cost Equation (`E10-12`)

$$
\begin{aligned}
I_{\mathrm{txt}}(K) &= K P_0 + \frac{K(K-1)}{2}\,\Delta_{\mathrm{txt}}, \\
c_{\mathrm{casc}} &= c_{\mathrm{STT}} + \frac{I_{\mathrm{unc}}\, p_{\mathrm{in}} + I_{\mathrm{cac}}\, p_{\mathrm{cac}} + O_{\mathrm{txt}}\, p_{\mathrm{out}}}{10^6\, T_{\mathrm{call}}} + \frac{\rho_{\mathrm{talk}}\, R_{\mathrm{char}}\,(1 + \eta_{\mathrm{waste}})}{1000}\, p_{\mathrm{TTS}} + c_{\mathrm{trans}}.
\end{aligned} \tag{10-13}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Units & Range |
|---|---|---|---|
| $K,\; P_0,\; \Delta_{\mathrm{txt}}$ | Input | Number of dialogue turns, system prompt length, and per-turn text increment | turns, tokens, tokens |
| $I_{\mathrm{unc}},\; I_{\mathrm{cac}},\; O_{\mathrm{txt}}$ | State | Cumulative uncached input, cached input, and output text tokens | tokens ($I_{\mathrm{unc}} + I_{\mathrm{cac}} = I_{\mathrm{txt}}(K)$) |
| $p_{\mathrm{in}},\; p_{\mathrm{cac}},\; p_{\mathrm{out}}$ | Input | Text-LLM uncached input, cached input, and output rates (text modality, distinct from Eq. `(10-15)` audio rates) | `USD/1M tok` |
| $T_{\mathrm{call}}$ | Input | Total duration of one call | `min` (`5.0` in this benchmark) |
| $c_{\mathrm{STT}},\; c_{\mathrm{trans}}$ | Input | Connection-duration streaming STT rate and media/telephony transport fee | `USD/min` |
| $\rho_{\mathrm{talk}},\; R_{\mathrm{char}},\; \eta_{\mathrm{waste}}$ | Input / Control | Agent talking share, pure speaking character rate, and barge-in pre-buffer waste ratio | `0.40`, `850 chars/min`, `[0.15, 0.35]` |
| $p_{\mathrm{TTS}},\; c_{\mathrm{casc}}$ | Input / Target | List TTS price per 1k characters and total per-minute cascaded cost | `USD/1k chars`, `USD/min` |

The "per-minute grocery receipt" below prints `E10-12`'s two cascade stacks (at `20%` barge-in waste; high-barge-in outbound calling at `35%` waste lifts Standard PSTN to **`USD 0.0377/min`**):

| Cost Line Item | Economy WebRTC (`USD/min` & Share) | Standard PSTN (`USD/min` & Share) | Cost Reality Check |
|---|---|---|---|
| **Streaming STT** | Deepgram Nova-3: `USD 0.00480` (`25.5%`) | Deepgram Flux: `USD 0.00650` (`18.2%`) | Billed per connected minute incl. silence |
| **Text LLM** | Light LLM: `USD 0.00031` (**`1.62%`**) | Light LLM: `USD 0.00036` (**`1.00%`**) | Text LLM is nearly the cheapest line item |
| **Streaming TTS (20% waste)** | Aura-2: `USD 0.01224` (**`64.9%`**) | `USD 0.040/1k` TTS: `USD 0.01632` (**`45.7%`**) | **Dominant bill driver** (half to two-thirds) |
| **Transport + Total** | LiveKit `USD 0.00150` $\to$ **`USD 0.0188/min`** | Twilio `USD 0.01250` (`35.0%`) $\to$ **`USD 0.0357/min`** | PSTN trunking is the #2 cost block |

> **Failure Boundary & 2026-12-25 Cascade Caveats**: (1) **STT billing basis**: `AssemblyAI STT-3.7-Realtime` (`USD 0.0075/min`) and `Universal-Streaming` (`USD 0.0025/min`) bill by **WebSocket connection duration (including silence)** rather than active speech only, so long silent hold intervals inflate bills directly. (2) **Google TTS 2× New Year price jump**: promotional rates on `gemini-3.8-flash-tts` (`USD 9 → USD 18` per 1M output audio tokens) and `gemini-3.8-flash-lite-tts` (`USD 6 → USD 12` per 1M) expire on `2026-12-31` and **double (2×) on `2027-01-01`**, so budgets must use 2027 list prices. (3) `gemini-3.1-flash-tts-preview` shutdown is **extended to `2027-01-30`**; new deployments should target `gemini-3.8-flash-tts` or other active TTS models.

<a name="sec-10-4-2"></a>

### 10.4.2 Commercial Three-Track Billing Ledger, $O(K^2)$ Compounding & Sliding-Window Capping

As of `2026-12-25`, commercial realtime voice pricing has split decisively into **three independent tracks**, superseding the older assumption that Google Live lacked prefix caching:

- **Track 1: Token Billing + High-Ratio Implicit/Prefix Caching**. Released on `2026-12-16`, Google's production default GA model **`gemini-live-1`** (Live Interactions API `v1beta`, WebRTC and WebSocket, 70+ languages, 2,000+ voices) introduces a **95% implicit context-caching discount** (`1 FPS` video near `USD 0.015/min`). This eliminates the quadratic history-recompute bottleneck that plagued uncached predecessors (`gemini-3.8-live` and `2026-12-02`'s `gemini-4-live` at `USD 3 / USD 12` per 1M audio tokens). On the same track, OpenAI's **`gpt-realtime-2.1`** (audio in/cached/out `USD 32 / USD 0.40 / USD 64` per 1M tokens; text `USD 4 / USD 0.40 / USD 24`) and `gpt-realtime-2.1-mini` (`USD 10 / USD 0.30 / USD 20`) rely equally on prefix stability to keep caching discounts intact.
- **Track 2: Linear Per-Second Session Billing (+ Separate Backend/Text Fees)**. To eliminate unpredictable $O(K^2)$ invoices, flagship full-duplex endpoints moved to linear time pricing. **Google `gemini-live-duplex-1`** (`2026-12-16`) bills **`USD 0.09/min`** audio-only, **`USD 0.105/min`** audiovisual, and **`USD 0.02/min`** standby plus background thinking tokens. **OpenAI `gpt-live-1.2`** (`2026-12-18`, adding native full-duplex video and screen sharing) bills **`USD 0.05/min`** audio-only, **`USD 0.07/min`** audiovisual, and **`USD 0.02/min`** standby plus separate backend reasoning LLM fees (cached 10-turn full stack runs `~USD 0.058/min` audio-only and `~USD 0.078/min` audiovisual; `gpt-live-1.2 Quip` is consumer ChatGPT free-tier only with **no developer API**). **Meta `Muse Realtime Voice`** (`muse-realtime-voice-1.0`, `2026-12-17`) is **`USD 0.02/min`** (foreground S2S + async background tasks). **xAI `Grok Voice 3.0`** bills **`USD 0.08/min`** plus `USD 0.004/item` for text injection, offering ZDR and OpenAI-Realtime-compatible WebSockets—distinct from `grok-voice-think-fast-1.0` deprecated on `2026-10-14`.
- **Track 3: Self-Hosted GPU Cluster Amortization** (see §10.4.3 dual-convention break-even equations).

Two frequently asked vendor boundaries as of `2026-12-25` warrant explicit clarity: **Anthropic Claude Voice** remains consumer-only, and the public Messages API **still has no public native audio input/output endpoint**; **ByteDance `SeedRealtime`** ships inside the consumer Doubao app with **no public Volcengine developer API**. The table below summarizes five active representative stacks as of `2026-12-25` (full dynamic rates and shutdown countdowns appear in [`../site_en/ecosystem.html`](../site_en/ecosystem.html) Tab 4):

| Billing Track (`2026-12-25` Active Stacks) | Representative Model / Stack | Public Core Rate Structure | Est. 5-Min 10-Turn Rate | Primary Cost Lever |
|---|---|---|---|---|
| **Cascade Baseline (Economy / Standard)** | Nova-3 + light LLM + Aura-2 / Flux + Sonic + Twilio | Per-component (STT/min + TTS/char + transport) | **`USD 0.0188`** (WebRTC) / **`USD 0.0357`** (PSTN) | Tighten TTS pre-buffer & direct SIP |
| **Track 1: Token + 95% Implicit Cache** | Google `gemini-live-1` (GA, WebRTC/WS) | Token billing + **95% implicit cache**; 1 FPS video `USD 0.015/min` | Flattens history recompute (replaces uncached mode) | Keep shared prefix stable to retain 95% discount |
| **Track 1: Token + Explicit Prefix Cache** | OpenAI `gpt-realtime-2.1` (and `-mini`) | Audio `USD 32 / 0.40 / 64` (`mini` `USD 10 / 0.30 / 20`) | Hit **`USD 0.0431`** (`mini` `USD 0.0134`); miss **`USD 0.1520`** | Never break prefix with dynamic timestamps (`3.52×` spike) |
| **Track 2: Linear Per-Second Duplex** | `Meta Muse` / `gpt-live-1.2` / `Grok Voice 3.0` / `gemini-live-duplex-1` | `USD 0.02` / `0.05 (AV 0.07)` / `0.08` / `0.09 (AV 0.105)` per min (`0.02` standby) | Linear per minute (`gpt-live-1.2` + cached backend `~USD 0.058 / 0.078`) | Immune to $O(K^2)$; manage standby & backend thinking |
| **Track 3: Self-Hosted H100 FP8 Decoupled** | `vLLM-Omni` (`35%` util, 42 streams/GPU) | Pure compute `USD 0.0040/min` + transport `USD 0.002/min` + fixed ops | Beats commercial tiers past `347k–1.119M min/mo` | Diurnal utilization & dual-GPU HA amortization |

<details><summary>2027 Q1 Shutdown Schedule, Price Increases & Vendor Risk Ledger (as of 2026-12-25)</summary>

The table below lists discontinued, imminent-EOL, and price-increasing voice APIs as of `2026-12-25` for architecture migration planning (live countdowns in [`../site_en/ecosystem.html`](../site_en/ecosystem.html) Tab 4):

| Vendor | Imminent EOL / Discontinued / Repriced API | Effective Date | Status & Official Replacement |
|---|---|---|---|
| **OpenAI (Wave 1)** | `tts-1`, `tts-1-hd`, `gpt-4o-mini-tts` | `2027-01-06` | Imminent EOL; replace with `gpt-realtime-2.1-mini` |
| **OpenAI (Wave 2)** | `gpt-4o`, `gpt-4.1` | `2027-01-14` | Imminent EOL; replace with GPT-5 / GPT-6 series |
| **OpenAI (Wave 3)** | Legacy `gpt-realtime`, legacy `gpt-audio` | `2027-01-20` | Imminent EOL; replace with `gpt-realtime-2.1` / `gpt-live-1.2` |
| **OpenAI (Wave 4)** | `whisper-1`, `gpt-4o-transcribe`, `gpt-4o-mini-transcribe` | `2027-02-26` | Imminent EOL; replace with `gpt-transcribe` / `gpt-live-transcribe` |
| **Google DeepMind** | `gemini-3.8-flash-tts` / `gemini-3.8-flash-lite-tts` | `2027-01-01` | Promo ends, **2× price hike** (`USD 9→18`, `USD 6→12` per 1M output audio tok) |
| **Google DeepMind** | `gemini-3.1-flash-tts-preview` | `2027-01-30` | Shutdown extended to `2027-01-30`; replace with `gemini-3.8-flash-tts` |
| **Hard Shutdown Precedents** | Hume AI EVI / Octave TTS (`2026-11-13`), `lyria-realtime-exp` (`2026-12-15`), Sora 2 / Pro (`2026-09-24`) | Permanently shut down | Single-vendor risk lessons; keep provider adapters abstract |

</details>

To determine when Track 1 (token-based) crosses Track 2 (per-second), we must quantify **quadratic accumulation of uncompressed multi-turn audio history** alongside **cache invalidation** and **sliding-window capping**. Whenever each turn appends $\Delta_{\mathrm{hist}} = \delta_{\mathrm{in}} + \delta_{\mathrm{out}}$ audio tokens without truncation, turn $k$ re-sends all prior $k-1$ turns, creating a triangular sum:

#### Core Eq. 7: $O(K^2)$ Multi-Turn Audio Billing, Cache-Miss Spike & Sliding-Window Upper Bound (`E10-13`, `E10-14`)

$$
I_{\mathrm{audio}}(K) = \underbrace{K\,\delta_{\mathrm{in}}}_{\text{fresh audio in}} + \underbrace{\sum_{k=1}^{K}(k-1)\,\Delta_{\mathrm{hist}}}_{\text{re-sent audio history}} = K\,\delta_{\mathrm{in}} + \frac{K(K-1)}{2}\,\Delta_{\mathrm{hist}} \tag{10-14}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Units & Range |
|---|---|---|---|
| $K$ | Input | Cumulative dialogue turns in the session | positive integer (quadratic term vanishes at $K = 1$) |
| $\delta_{\mathrm{in}},\; \delta_{\mathrm{out}}$ | Input | Fresh user audio input and agent audio output tokens per turn | tokens/turn (`10–25 tok/s`) |
| $\Delta_{\mathrm{hist}}$ | State | Per-turn audio history increment ($\delta_{\mathrm{in}} + \delta_{\mathrm{out}}$) | tokens/turn |
| $I_{\mathrm{audio}}(K)$ | Target | Total billed audio input tokens over $K$ turns | tokens, growing as $O(K^2)$ |

Why does history compounding carry the triangular factor $K(K-1)/2$? Stacking the first four turns makes it obvious:

| Dialogue Turn $k$ | Turn `1` | Turn `2` | Turn `3` | Turn `4` | 4-Turn Cumulative Re-Sent History |
|---|---|---|---|---|---|
| **Re-Sent Prior History** | `0` chunks | `1` $\Delta_{\mathrm{hist}}$ | `2` $\Delta_{\mathrm{hist}}$ | `3` $\Delta_{\mathrm{hist}}$ | `0+1+2+3 = 6 = 4×3/2` chunks |

Substituting uncached input rate $p_{\mathrm{in}}$, cached input rate $p_{\mathrm{cac}}$, output rate $p_{\mathrm{out}}$, and prefix cache-invalidation factor $\xi \in [0, 1]$ gives the cumulative audio invoice:

$$
C_{\mathrm{audio}}(K;\,\xi) = \frac{1}{10^6}\!\left[ K\left(\delta_{\mathrm{in}} p_{\mathrm{in}} + \delta_{\mathrm{out}} p_{\mathrm{out}}\right) + \frac{K(K-1)}{2}\,\Delta_{\mathrm{hist}}\,\Big((1-\xi)p_{\mathrm{cac}} + \xi\, p_{\mathrm{in}}\Big) \right] \tag{10-15}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Units & Range |
|---|---|---|---|
| $p_{\mathrm{in}},\; p_{\mathrm{cac}},\; p_{\mathrm{out}}$ | Input | Native S2S uncached audio input, cached audio input, and audio output rates (distinct from Eq. `(10-13)` text rates) | `USD/1M tok` (e.g., `USD 32 / 0.40 / 64`) |
| $\xi$ | Control / State | Cache-miss factor (`0` = full hit, `1` = full miss) | $[0, 1]$; uncached APIs correspond to $p_{\mathrm{cac}} = p_{\mathrm{in}}$ |
| $C_{\mathrm{audio}}(K;\,\xi)$ | Target | Total audio-only cost across a $K$-turn call | `USD` |

For uncached endpoints (`gemini-3.8-live`, `gemini-4-live`, Amazon `Nova 2.5 Sonic`) or long calls, enable **sliding-window context compression (`contextWindowCompression`)**: once history reaches trigger $W_{\mathrm{trig}}$, truncate back to target window $W_{\mathrm{win}}$. With first trigger turn $K_c = \lfloor (W_{\mathrm{trig}} - P_0)/\Delta_{\mathrm{hist}}\rfloor + 1$, cumulative history flattens from $O(K^2)$ to bounded linear $O(K)$:

$$
I_{\mathrm{hist}}^{\mathrm{comp}}(K) \le \frac{K_c(K_c-1)}{2}\,\Delta_{\mathrm{hist}} + (K - K_c)\,(W_{\mathrm{trig}} - P_0), \qquad K > K_c \tag{10-16}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Units & Range |
|---|---|---|---|
| $W_{\mathrm{trig}},\; W_{\mathrm{win}}$ | Control | Trigger length for sliding-window pruning and post-prune target window | tokens (e.g., `25,000 → 8,000`) |
| $P_0$ | Input | Permanent unpruned system prompt length | tokens (typically `1,000`) |
| $K_c$ | State | Turn index before the first compression trigger | positive integer, $\lfloor (W_{\mathrm{trig}}-P_0)/\Delta_{\mathrm{hist}}\rfloor + 1$ |
| $I_{\mathrm{hist}}^{\mathrm{comp}}(K)$ | Target | Upper bound on cumulative re-sent history tokens with capping enabled | tokens, growing linearly past $K_c$ |

**Why does Eq. `(10-16)` use a conservative upper bound $\le$ without $W_{\mathrm{win}}$ inside the formula?** In live sessions, history climbs to trigger $W_{\mathrm{trig}}$, drops back to $W_{\mathrm{win}}$, and climbs again in a sawtooth wave. To write a compact closed-form bound without simulating every sawtooth drop, Eq. `(10-16)` caps every post-$K_c$ turn at peak width $(W_{\mathrm{trig}} - P_0)$—hence $\le$ and no $W_{\mathrm{win}}$ term. Exact turn-by-turn sawtooth accounting in `E10-14` (`25,000 → 8,000`) cuts 40-turn re-sent history further down to **`527,450` tokens** (`35.6%` below uncompressed `819,000`).

The seven-row table below compares all `E10-13` and `E10-14` billing scenarios (`gpt-realtime-2.1`: $\delta_{\mathrm{in}}=120,\ \delta_{\mathrm{out}}=240,\ \Delta_{\mathrm{hist}}=360$; `gemini-3.8/4-live` / `Nova 2.5`: `USD 3 / USD 12`, $\Delta_{\mathrm{hist}}=1{,}050$):

| Billing Scenario (30 s Standard Turns) | Re-Sent Audio History | Full-Stack Rate | Comparison vs. Baseline |
|---|---:|---:|---|
| **1. `gpt-realtime-2.1` 5 min / 10 turns, cache hit ($\xi=0$)** | `16,200` (`USD 0.00648`) | **`USD 0.0431/min`** | 10-turn baseline (+`0.192` audio, `0.0172` text) |
| **2. `gpt-realtime-2.1` 5 min / 10 turns, timestamp miss ($\xi=1$)** | `16,200` (`USD 0.5184`) | **`USD 0.1520/min`** | History `80×`, total surges **`3.52×`** |
| **3. `gpt-realtime-2.1` 5 min split into 25 uncached turns** | `43,200` | **`USD 0.3368/min`** | **`7.81×`** the 10-turn cached baseline |
| **4. `gemini-3.8/4-live` / `Nova 2.5` 5 min / 10 turns, uncached** | `47,250` | **`USD 0.0423/min`** | Short sessions stay economical |
| **5. `gemini-3.8/4-live` / `Nova 2.5` 20 min / 40 turns, uncapped** | `819,000` | **`USD 0.1368/min`** | Quadratic climb (`3.23×` 10-turn rate) |
| **6. Same 40 turns with `25,000 → 8,000` sliding-window cap** | **`527,450`** (exact sawtooth) | **`USD 0.0930/min`** | Cuts **`31.98%`** off uncapped bill |
| **7. `gemini-live-1` (`2026-12-16`) 40 turns, 95% implicit cache** | `95%` history cut | **`~USD 0.020/min`** | Eliminates quadratic climb at the source |

> **Failure Boundary**: Sliding-window truncation in Eq. `(10-16)` discards raw early audio tokens; applications needing vocal nuance from 20 minutes earlier must pair capping with §10.5's structured async summary memory. In production, verify cache hit rates directly from `response.done`'s `response.usage` by computing `input_token_details.cached_tokens / input_tokens` whenever `input_tokens > 0` and both fields exist.

![Figure 52 Three-track billing evolution comparing uncached O(K²) warning lines, 95% implicit-cache near-linear lines, and flat per-second duplex tiers with 2026-12 rate-card snapshot](../figures_en/fig52_ch10_quadratic_billing_curves.png)

**Three questions to read Figure 52**:

- **How do the seven curves in left panel `(a)` separate the three billing generations?** Under uncached warnings, red dashed `OpenAI cache-miss O(K²)` climbs linearly per minute past `USD 0.50/min` at 40 turns alongside gray dotted legacy uncached Gemini, because $K(K-1)$ history divided by fixed 30-second turn duration grows linearly in $K-1$. Cached solid lines flatten the slope: teal `gemini-live-1` with 95% implicit caching stays nearly flat (`USD 0.0141` at 10 turns → `USD 0.0187/min` at 40 turns) alongside gold `gpt-realtime-2.1` cache-hit. Three horizontal lines mark flat per-second duplex tiers: `gemini-live-duplex-1` AV (`USD 0.105`) and audio (`USD 0.090`), plus `gpt-live-1.2` AV (`USD 0.070`). Note the caching convention: the summary table above and `E10-14` apply the conservative 95% discount to audio history only (`~USD 0.0201/min` at 40 turns), whereas Figure 52's solid line also caches the system prompt at 95%, lowering the curve to `USD 0.0141→USD 0.0187/min`.
- **Why is sliding-window compression not plotted here, and how do panel `(a)`'s track numbers relate to §10.4.2?** The sliding-window sawtooth area comparison lives above in **Figure 10-SVG(b)**. Panel `(a)`'s legend labels (`Track 1 warning / Track 2 cached / Track 3 per-second`) subdivide commercial API billing forms, whereas §10.4.2's macro three tracks group cached token APIs in Track 1, per-second duplex in Track 2, and self-hosted GPUs in Track 3.
- **How do you read the seven range bars and dots in right panel `(b)`?** Horizontal bars span 10–40 turns or audio/AV ranges (`gemini-live-1` `USD 0.014–0.019`, economy WebRTC `USD 0.016–0.020`, `gpt-live-1.1/1.2` `USD 0.050–0.070`, `gemini-live-duplex-1` `USD 0.090–0.105`), while dots mark fixed per-second rates or `E10-13` 10-turn points (`Meta Muse USD 0.0200`, `gpt-realtime-2.1` hit `USD 0.0431` vs. miss `USD 0.1520`).

<a name="sec-10-4-3"></a>

### 10.4.3 Track 3: Self-Hosted GPU HBM Bandwidth Ceiling, Dual-Convention Break-Even & Permanent-Loss Boundary

Deciding when to migrate from commercial APIs to self-hosted GPUs cannot be done by dividing hourly GPU rent by theoretical max concurrency. Real self-hosting must clear two hard walls: **streaming decode HBM memory-bandwidth concurrency limits** and **diurnal peak-to-trough troughs plus dual-GPU high-availability (HA) and ops fixed overhead**.

> **Intuition Box: HBM Memory-Bandwidth Roofline**
>
> Autoregressive inference has two physical regimes. **Prefill** processes the prompt in parallel and is compute-bound by Tensor Core FLOPS. Streaming speech **decode** advances one frame per step yet must stream the entire active weight set and live KV cache out of HBM into compute units, performing few FLOPs per byte moved (**memory-bandwidth bound**). Step latency is therefore floored by bytes moved divided by effective bandwidth, giving concurrency $C_{\max} \propto B_{\mathrm{HBM}} / M_{\mathrm{active}}$, where $M_{\mathrm{active}}$ is active weights fetched per step (in decimal `GB`; binary `GiB` noted where exact). Halving weight bytes via FP8 quantization and batching idle listeners boosts per-GPU stream capacity far more than adding raw TFLOPS (full Roofline derivation in [Chapter 14 §14.1](14_streaming-serving-edge.md#sec-14-1)).

Consider a single NVIDIA H100 80 GiB SXM GPU: peak HBM3 bandwidth $B_{\mathrm{HBM}} = 3.35\ \mathrm{TB/s}$, effective bandwidth efficiency $\eta_{\mathrm{bw}} \approx 0.65$, and on-demand cloud rent $C_{\mathrm{GPU}} \approx \text{USD } 3.50/\mathrm{hr}$.

#### Core Eq. 8: HBM Weight-Read Wall, Dual-Convention Break-Even & Permanent-Loss Boundary (`E10-15`)

The physical time floor to read model weights $W_{\mathrm{model}}$ on a single decode step is:

$$
t_{\mathrm{read}} = \frac{W_{\mathrm{model}}}{\eta_{\mathrm{bw}}\, B_{\mathrm{HBM}}} \tag{10-17}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Units & Range |
|---|---|---|---|
| $W_{\mathrm{model}}$ | Input | Model weight bytes fetched from HBM per decode step | decimal `GB` (paired with `TB/s`; binary `GiB` noted alongside) |
| $B_{\mathrm{HBM}}$ | Input | Peak HBM bandwidth per GPU | `TB/s` (`3.35 TB/s` on H100 SXM) |
| $\eta_{\mathrm{bw}}$ | Control / State | Sustained memory-bandwidth utilization | $(0, 1]$, typically `0.65` in production |
| $t_{\mathrm{read}}$ | Target | Incompressible per-step weight-read floor | `ms`; concurrency $C_{\max} \propto B_{\mathrm{HBM}}/M_{\mathrm{active}}$, $M_{\mathrm{active}}$ active step bytes (decimal `GB`) |

Accounting for real **3:1 to 5:1 diurnal traffic swings** (24-hour effective utilization $U_{\mathrm{eff}} \approx 0.35$), cross-zone dual-GPU hot-standby floor $H_{\mathrm{HA}} = 730\, N_{\mathrm{HA}}\, C_{\mathrm{GPU}}$, and monthly dedicated infra ops overhead $F_{\mathrm{ops}}$ (typically `USD 15,000/mo`), total self-hosted per-minute cost at monthly volume $M$ and break-even volume $M^*$ are:

$$
\begin{aligned}
c_{\mathrm{self}}(M) &= \max\!\left(\frac{C_{\mathrm{GPU}}}{60\, K_{\max}(\mathrm{SLA})\, U_{\mathrm{eff}}},\; \frac{730\, N_{\mathrm{HA}}\, C_{\mathrm{GPU}}}{M}\right) + c_{\mathrm{trans}} + \frac{F_{\mathrm{ops}}}{M}, \\
M^* &= \max\!\left(\frac{F_{\mathrm{ops}}}{c_{\mathrm{API}}-c_{\mathrm{comp}}-c_{\mathrm{trans}}},\; \frac{F_{\mathrm{ops}}+H_{\mathrm{HA}}}{c_{\mathrm{API}}-c_{\mathrm{trans}}}\right),\qquad c_{\mathrm{API}}>c_{\mathrm{comp}}+c_{\mathrm{trans}}.
\end{aligned} \tag{10-18}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Units & Range |
|---|---|---|---|
| $C_{\mathrm{GPU}},\; N_{\mathrm{HA}}$ | Input | Hourly single-GPU rent and HA standby GPU count | `USD/hr` (e.g., `USD 3.50`), positive integer (`2` for dual-GPU) |
| $730$ | Constant | Average hours per month (forming $H_{\mathrm{HA}} = 730\, N_{\mathrm{HA}}\, C_{\mathrm{GPU}}$) | `730 hr/mo` |
| $M$ | Input | Monthly call volume | `min/mo`, $M > 0$ |
| $K_{\max}(\mathrm{SLA}),\; U_{\mathrm{eff}}$ | Structure / State | Max concurrent streams per GPU meeting SLA and 24-hour effective utilization | streams (`4.5` FP16 vs. `42` FP8), `0.35` |
| $c_{\mathrm{comp}},\; c_{\mathrm{trans}},\; c_{\mathrm{API}}$ | State / Input | Variable pure compute cost, transport fee, and benchmark commercial API rate | `USD/min` |
| $H_{\mathrm{HA}},\; F_{\mathrm{ops}}$ | Input | Dual-GPU HA hardware monthly floor and fixed monthly ops engineering cost | `USD/mo` (`USD 5,110` and `USD 15,000`) |
| $c_{\mathrm{self}}(M),\; M^*$ | Target | Self-hosted cost per minute at volume $M$ and minimum break-even monthly volume | `USD/min`, `min/mo` |

**Three-Line Elementary Inequality Derivation: Why Is `- c_comp` Absent From the Second Branch's Denominator?** Break-even requires $c_{\mathrm{self}}(M) \le c_{\mathrm{API}}$. Since $\max(A, B) \le C$ holds if and only if both $A \le C$ and $B \le C$ hold simultaneously, split Eq. `(10-18)`'s variable compute $c_{\mathrm{comp}} = C_{\mathrm{GPU}} / (60 K_{\max} U_{\mathrm{eff}})$ and dual-GPU HA floor $H_{\mathrm{HA}} / M$ and solve each linear inequality for $M$:

$$
\begin{aligned}
\text{Branch 1 (variable compute):}\quad c_{\mathrm{comp}} + c_{\mathrm{trans}} + \frac{F_{\mathrm{ops}}}{M} \le c_{\mathrm{API}} &\iff M \ge \frac{F_{\mathrm{ops}}}{c_{\mathrm{API}} - c_{\mathrm{comp}} - c_{\mathrm{trans}}}, \\
\text{Branch 2 (dual-GPU HA floor):}\quad \frac{H_{\mathrm{HA}}}{M} + c_{\mathrm{trans}} + \frac{F_{\mathrm{ops}}}{M} \le c_{\mathrm{API}} &\iff M \ge \frac{F_{\mathrm{ops}} + H_{\mathrm{HA}}}{c_{\mathrm{API}} - c_{\mathrm{trans}}}, \\
\text{Both satisfied:}\quad M^* &= \max\!\left(\frac{F_{\mathrm{ops}}}{c_{\mathrm{API}} - c_{\mathrm{comp}} - c_{\mathrm{trans}}},\; \frac{F_{\mathrm{ops}} + H_{\mathrm{HA}}}{c_{\mathrm{API}} - c_{\mathrm{trans}}}\right).
\end{aligned}
$$

Here $c_{\mathrm{comp}}$ is variable compute per minute, $H_{\mathrm{HA}}$ is the fixed dual-GPU monthly floor, and $F_{\mathrm{ops}}$ is monthly ops overhead. The economic intuition is immediate: whenever call volume is too small to saturate two always-on standby H100s, GPU rent is already prepaid inside $H_{\mathrm{HA}}$—taking one more call costs **zero extra compute** (only transport $c_{\mathrm{trans}}$), while $H_{\mathrm{HA}}$ moves into the numerator to be amortized, leaving a per-minute contribution margin of $c_{\mathrm{API}} - c_{\mathrm{trans}}$ with no second `- c_comp` deduction.

**Permanent-loss boundary of Eq. `(10-18)`**: Whenever the benchmark commercial API rate fails to exceed self-hosted marginal variable cost—meaning **$c_{\mathrm{API}} \le c_{\mathrm{comp}} + c_{\mathrm{trans}}$**—the first branch's denominator is non-positive and **no finite break-even volume exists ($M^* = +\infty$)**. Expanding monthly volume only widens net losses. Continuous full-duplex FP16 hits this wall immediately: running PersonaPlex-7B / Moshi-7B (`13.69 GiB` binary, converting via $1\ \mathrm{GiB} = 1.024^3\ \mathrm{GB}$ to `13.69 × 1.024³ ≈ 14.7 GB` decimal in FP16, `6.75 ms` single-step read via Eq. `(10-17)`) on one H100 must sweep backbone plus 16 depth-codebook steps every `80 ms` even during silence, capping safe concurrency at `4–5` streams (`4.5` midpoint). At `35%` utilization, pure compute already costs `3.50 / (60 × 4.5 × 0.35) = USD 0.0370/min`, breaching the permanent-loss wall against both `USD 0.035/min` standard and `USD 0.020/min` economy tiers.

By contrast, **`vLLM-Omni`** combines decoupled Thinker/Talker, FP8 quantization, and idle-listener continuous batching to lift per-GPU concurrency to `35–50` streams (`42` midpoint), pushing pure compute down to **`USD 0.0040/min`**. With total variable cost $c_{\mathrm{comp}} + c_{\mathrm{trans}} = \text{USD } 0.006/\mathrm{min}$ (implying $c_{\mathrm{trans}} \approx \text{USD } 0.00203/\mathrm{min}$), the dual-GPU HA crossover lies at $M_{\mathrm{HA}} = 5{,}110 / 0.003968 \approx 1{,}287{,}720\ \mathrm{min/mo}$, so all three tiers below it are governed by the second (HA floor) branch. The table below reports both `2026-12-25` source-of-truth conventions (`F_ops = USD 15,000/mo`):

| Benchmark Commercial API Tier | **Primary `dual_h100_ha_floor`** (incl. `USD 5,110/mo` dual-GPU floor) | **Zero-Redundancy `h_ha_0`** ($H_{\mathrm{HA}} = 0$, shared fleet) | Mean / Peak (`3.5×`) Concurrency (Primary) |
|---|---:|---:|---|
| **Flagship Realtime (`USD 0.060/min`)** | **`346,915 min/mo`** | **`278k` (`277,778`) `min/mo`** | `7.9` mean / `~28` peak streams |
| **Standard Cascade / Mid S2S (`USD 0.035/min`)** | **`609,981 min/mo`** | **`517k` (`517,241`) `min/mo`** | `13.9` mean / `~49` peak streams |
| **Economy WebRTC / Low S2S (`USD 0.020/min`)** | **`1,119,197 min/mo`** | **`1,071k` (`1,071,429`) `min/mo`** | `25.6` mean / `~89` peak streams |

> **30-Second Hand Check** (`E10-15`): (1) Weight conversion `13.69 GiB × 1.024³ ≈ 14.7 GB` decimal gives `14.7 GB / (3.35 × 1000 GB/s × 0.65) × 1000 = 6.75 ms` (first `1000` converts `TB/s` to `GB/s`; second `1000` converts `s` to `ms`). (2) For a `50,000 min/mo` startup, 2 hot-standby H100s (`USD 5,110/mo`) alone cost **`USD 0.1022/min`**, far above commercial APIs. (3) Against `USD 0.035/min`, the primary convention divides `15,000 + 5,110 = USD 20,110` by `0.035 - 0.002032 = 0.032968`, giving `609,980.74` rounded up to **`609,981 min/mo`**; under `h_ha_0`, `USD 15,000` divided by `0.035 - 0.006 = 0.029` gives **`517,241 min/mo`** (`~517k`).

> **Failure Boundary & Non-Economic Drivers**: Finance, healthcare, and public-sector teams still self-host below `347k min/mo` for data residency (HIPAA / PCI-DSS), vertical acoustic fine-tuning, or insulation from cloud rate limits and sudden API retirements—not for unit-cost savings.

![Figure 53 Self-hosted H100 FP16 versus decoupled FP8 vLLM-Omni break-even cost curves across monthly call volumes](../figures_en/fig53_ch10_selfhost_breakeven_scale.png)

**Three questions to read Figure 53**:

- **How do you read the three intersections in `(a)`?** Including `USD 5,110/mo` dual-GPU HA and `USD 15,000/mo` ops, the FP8 curve crosses the three commercial tiers at `347k`, `610k`, and `1.119M min/mo`, whereas FP16 sits in the permanent-loss zone and never crosses standard or economy lines.
- **What does the dual-axis bar chart in `(b)` prove?** Scaling per-GPU concurrency from FP16 (`4.5` streams) $\to$ INT8 KV (`12`) $\to$ FP8 decoupled (`42`, cap `50`) delivers a `~10×` jump that cuts pure compute cost by an order of magnitude. Note: chart labels `USD 0.0375 / 0.0041` in panel `(b)` and `≥USD 0.038/min` in panel `(a)` use rounded plotting reference assumptions versus exact `USD 0.0370 / 0.0040` from $3.50 / (60 \times K_{\max} \times 0.35)$ in §10.4.3 and `E10-15`, differing by `< USD 0.0005/min` without changing any permanent-loss or break-even conclusions.
- **When does `h_ha_0` apply?** Only when an enterprise already amortizes standby GPUs across a shared multi-workload pool do break-even thresholds drop to `278k / 517k / 1,071k min/mo`.

---

<a name="sec-10-5"></a>

## 10.5 `[★★ Advanced]` `<100 ms` Persistent Memory, 4-Tier Automated QA & Dual-Channel Forensics

The first four sections closed the loop on speed, reliability, and unit economics for a single call. Upgrading a Voice Agent into an enterprise service that remembers repeat callers, ships zero regressions, and isolates root causes on customer tickets requires two final pillars: pulling memory lookups off the critical path into **`<100 ms`** (call-setup warm-up, edge KV preference slots, async post-call extraction, and partial-STT speculative prefetch), and replacing brittle text-only tests with a **4-tier automated voice QA pyramid plus an edge dual-channel stereo referee**. Empirical evidence from *Mind the Gap!* (Li et al., 2025, `arXiv:2502.15919`) across 484 participants and 7,500 interactions confirms that 20 static benchmarks poorly predict live interaction preference—turn-taking and barge-in must be validated via true acoustic replay.

![Figure 121 Voice Agent 4-tier automated voice QA pyramid and dual-channel stereo forensics feedback loop](../figures_en/fig121_concept_voice_agent_4tier_qa.png)

**Three questions to read Figure 121**:

- **How does the left pyramid `(a)` control QA spend?** Bottom `Tier 1` PR text unit tests and `Tier 2` local synthesized-audio CI incur zero API cost, `Tier 3` adversarial call simulation runs pre-release, and `Tier 4` targets live edge forensics.
- **Why is dual-channel stereo recording mandatory in `(b)`?** Recording the caller mic (`Ch0`) and speaker playback (`Ch1`) on one shared clock exposes client buffer blind spots invisible to server OTel, while $s_m^{\mathrm{var}}$ pinpoints the module driving `P95`.
- **What loop does the bottom green arrow close?** Redacted production stereo failure slices convert straight into permanent `Tier 1 / Tier 2` regression fixtures, preventing repeat outages.

<details data-pdf-mode="open-compact"><summary>Advanced Practice: Sub-100 ms Persistent Memory, Voice RAG & Biometric Voiceprint Compliance (Eq. 10-19)</summary>

#### 1. Timing Boundaries Across Three Persistent Memory Frameworks

| Persistent Memory Framework | Core Mechanism | Latencies to Benchmark Separately Pre-Launch | Voice Scheduling Pattern |
|---|---|---|---|
| **Mem0** | Vector retrieval + optional entity graph | Local lookup, reranking, and cross-region RTT | Async writes, same-region reads, speculative prefetch |
| **Zep / Graphiti** (`arXiv:2501.13956`) | Temporal knowledge graph tracking validity intervals | Separate Table 2 full QA time from pure graph `P95` | Warm up at call setup; verify mid-turn prefetch hits |
| **Letta** (ex-MemGPT, `arXiv:2310.08560`) | OS-style tiered memory paging on demand | Tool round-trip, generation resume, and calls/turn | Warm common slots; page archives only when evidence needed |

#### 2. Four Steps to Bound Sync Wait & Partial-STT Speculative Prefetch (`E10-16`)

Around an assumed `155 ms` graph lookup, four mechanisms keep synchronous wait under `100 ms`: (1) **call-setup warm-up** (load user profile and open tickets as a read-only prefix during `500–1,500 ms` ringing/ICE setup); (2) **edge KV preference slots** (`<5 ms` reads for pace, language, VIP flag); (3) **async post-call extraction** (`1–4 s` LLM fact ingestion offloaded to queues); and (4) **partial-STT speculative prefetch**, launching lookup $T_{\mathrm{lead}}$ early once streaming ASR stabilizes the opening clause so cache hits cost only local RAM read $L_{\mathrm{ram}} \approx 1\ \mathrm{ms}$:

$$
\mathbb{E}\!\left[L_{\mathrm{mem,eff}}\right] = p_{\mathrm{hit}}\,\max\!\left(L_{\mathrm{ram}},\; L_{\mathrm{query}} - T_{\mathrm{lead}}\right) + (1 - p_{\mathrm{hit}})\, L_{\mathrm{query}} \tag{10-19}
$$

where $L_{\mathrm{mem,eff}}$ is effective synchronous memory wait (`ms`), $p_{\mathrm{hit}} \in [0, 1]$ is speculative prefetch hit rate, $L_{\mathrm{query}}$ is full graph query time (`ms`), $T_{\mathrm{lead}}$ is prefetch lead time before utterance end (`ms`), and $L_{\mathrm{ram}}$ is local RAM read time on hit (`ms`). In plain terms, on a prefetch hit (probability $p_{\mathrm{hit}}$), the lead window $T_{\mathrm{lead}}$ absorbs the lookup down to a `1 ms` local RAM read; on a miss (probability $1 - p_{\mathrm{hit}}$), the call waits out the full $L_{\mathrm{query}}$, and Eq. `(10-19)` averages both cases.

Under deterministic timing ($L_{\mathrm{query}} = 155\ \mathrm{ms}, T_{\mathrm{lead}} = 450\ \mathrm{ms}, L_{\mathrm{ram}} = 1\ \mathrm{ms}$), `50%` and `85%` hit rates cut expected wait to **`78.0 ms`** and **`24.1 ms`**. When query latency is log-normal ($\sigma_{\ln} = 0.25$), 4,000 simulated turns in `E10-16` at `85%` hit rate yield median `1.0 ms`, mean `24.2 ms`, and **`85.95%`** compliance under `100 ms`. Frontier **Voice / Audio RAG** advances along two fronts: dual-agent async prefetch (`VoiceAgentRAG`, `arXiv:2603.02206`) and ASR-free direct audio retrieval (`SpeechRAG` `arXiv:2412.16500`, `WavRAG` `arXiv:2502.14727`, `Step-Audio 2` `arXiv:2507.16632`).

#### 3. Voiceprint Biometrics & Global Compliance Red Lines (Full Governance in Chapter 16)

Identifying repeat callers with zero-shot speaker embeddings (ECAPA-TDNN / TitaNet over `2.5–4.0 s` of speech) turns audio into regulated biometric data. **Illinois BIPA §15** mandates written notice, written release, and deletion within 3 years (statutory damages `USD 1,000` negligent / `USD 5,000` reckless). **EU GDPR Articles 9 & 17** require explicit consent and cascading hard deletion of derived embeddings. **EU AI Act Article 5** (effective `2025-02-02`) bans emotion inference in workplaces and education, while **Article 50** (effective `2026-08-02`, legacy grace through `2026-12-02`) mandates AI disclosure and synthetic speech watermarking. Multimodal AV sync, Voice-to-GUI, and embodied Audio-VLA are covered in Chapter 19.

</details>

<details data-pdf-mode="open-compact"><summary>Advanced Practice: 4-Tier Automated Voice QA Pyramid, OTel Spans & Dual-Channel Stereo Forensics (Eqs. 10-20, 10-21)</summary>

#### 1. 4-Tier Automated Voice QA Pyramid & Backchannel/Barge-In Separation (`E10-17`)

| Test Tier | Cadence | Fidelity & Defect Coverage | Representative 2025–2026 Tooling |
|---|---|---|---|
| **Tier 1: Turn & Tool Unit Tests** | Every commit (`<30 s`) | Headless text sessions; verifies tool schemas and state transitions, no acoustics | LiveKit `pytest`/`Vitest`, Pipecat frame tests |
| **Tier 2: Local Audio CI** | Nightly / daily build | Zero-API local **Kokoro TTS + Moonshine/Whisper STT** verifying real audio barge-in | Pipecat Evals Audio, [`replay-duplex.md`](../docs/replay-duplex.md#english) |
| **Tier 3: Adversarial Call Sim** | Pre-release / nightly soak | Full WebRTC/SIP with `5–15 dB` noise, accents, `1%–5%` loss, and G.711 | Hamming AI, Cekura, Coval, Vapi simulations |
| **Tier 4: Live Stereo Replay** | Continuous monitoring | Real dual-channel incident audio + mocked tool replies frozen as regressions | Roark, Cekura, Langfuse, Arize Phoenix |

Tier 3 must score brief backchannels (`150–300 ms` "uh-huh/okay", must not halt playback) separately from true barge-ins (`>400 ms` corrections, must stop playback within `<200–300 ms`):

$$
\mathrm{FSR}_{\mathrm{bc}}(\theta_{\mathrm{int}}) = \frac{1}{N_{\mathrm{bc}}}\sum_{i=1}^{N_{\mathrm{bc}}}\mathbb{I}\!\left[s_i^{\mathrm{bc}} \ge \theta_{\mathrm{int}}\right], \qquad \mathrm{TPR}_{\mathrm{bi}}(\theta_{\mathrm{int}}) = \frac{1}{N_{\mathrm{bi}}}\sum_{j=1}^{N_{\mathrm{bi}}}\mathbb{I}\!\left[s_j^{\mathrm{bi}} \ge \theta_{\mathrm{int}}\right] \tag{10-20}
$$

where $\theta_{\mathrm{int}}$ is the interruption threshold, $N_{\mathrm{bc}}$ and $N_{\mathrm{bi}}$ are backchannel and barge-in sample counts, $s_i^{\mathrm{bc}}$ and $s_j^{\mathrm{bi}}$ are model interruption scores, $\mathbb{I}[\cdot]$ is the indicator function, and $\mathrm{FSR}_{\mathrm{bc}}$ and $\mathrm{TPR}_{\mathrm{bi}}$ are the backchannel false-stop rate and true barge-in recall.

In `E10-17`, cumulative coverage across the four tiers climbs `25.0% → 50.0% → 75.0% → 100.0%`; threshold `0.55` holds false stops to **`5.0%`** with **`96.5%`** barge-in recall (aggressive `0.35` triggers `45.0%` false stops, sluggish `0.80` misses `60.0%` of barge-ins).

#### 2. Hierarchical OTel Tracing & Independent Edge Stereo Referee (`E10-18`)

```text
voice_session (codec=opus, room=flight_9021)
 └─ conversation_turn #1 (v2v_otel=450 ms, s_var_top=llm:48%)
     ├─ vad.end_of_speech        [0–90 ms]
     ├─ stt.final                [90–185 ms]  "Reschedule tomorrow's flight to 10 AM"
     ├─ memory.prefetch_lookup   [185–186 ms] speculative_hit=true (1 ms!)
     ├─ llm.generate             [186–340 ms] cached_tokens=4200, tool=search_flight
     └─ tts.synthesize           [340–450 ms] chars_gen=110, chars_played=34 (waste=223%)
```

Server-side OTel spans cannot see when audio bytes finish crossing public networks, client jitter buffers, and sound cards. Recording synchronized dual-channel stereo ground truth at the edge bridge—left `Ch0` (post-AEC/NS caller uplink) and right `Ch1` (agent downlink playback)—lets a `10 ms`-hop energy referee measure physical latency and server blind spots:

$$
\begin{aligned}
L_{\mathrm{V2V}}^{\mathrm{true}} &= t_{\mathrm{on}}^{(\mathrm{Ch1},\,1)} - t_{\mathrm{off}}^{(\mathrm{Ch0},\,1)}, \qquad
\Delta_{\mathrm{blind}} = L_{\mathrm{V2V}}^{\mathrm{true}} - L_{\mathrm{V2V}}^{\mathrm{OTel}}, \\
T_{\mathrm{barge}}^{\mathrm{true}} &= t_{\mathrm{off}}^{(\mathrm{Ch1},\,1)} - t_{\mathrm{on}}^{(\mathrm{Ch0},\,2)}, \qquad
T_{\mathrm{ovl}} = \Delta t_{\mathrm{hop}} \sum_{m} \mathbb{I}\!\left[E_m^{(\mathrm{Ch0})} \ge \theta_E \;\land\; E_m^{(\mathrm{Ch1})} \ge \theta_E\right].
\end{aligned} \tag{10-21}
$$

where $t_{\mathrm{on}}^{(\mathrm{Ch}, r)}$ and $t_{\mathrm{off}}^{(\mathrm{Ch}, r)}$ are speech onset and offset times for channel $\mathrm{Ch} \in \{\mathrm{Ch0}, \mathrm{Ch1}\}$ in turn $r$, $L_{\mathrm{V2V}}^{\mathrm{true}}$ and $L_{\mathrm{V2V}}^{\mathrm{OTel}}$ are edge-measured and server-reported V2V latencies, $\Delta_{\mathrm{blind}}$ is the hidden edge-buffer blind spot, $T_{\mathrm{barge}}^{\mathrm{true}}$ is true barge-in stop latency, $T_{\mathrm{ovl}}$ is double-talk overlap duration, $\Delta t_{\mathrm{hop}}$ is frame hop (`10 ms`), $E_m^{(\mathrm{Ch})}$ is frame $m$ energy, and $\theta_E$ is the energy threshold.

Stepping through `E10-18`'s 3.0 s dual-track ruler: left-channel user turn 1 ends at `0.90 s` and right-channel agent turn 1 starts at `1.46 s`, giving true V2V $L_{\mathrm{V2V}}^{\mathrm{true}} = 1.46 - 0.90 = \mathbf{560.0\ \mathrm{ms}}$; subtracting server OTel's `450.0 ms` exposes a **`110.0 ms`** hidden edge-buffer blind spot. Next, the user cuts in at `2.10 s` and the agent stops at `2.32 s`, yielding true barge-in stop latency $T_{\mathrm{barge}}^{\mathrm{true}} = 2.32 - 2.10 = \mathbf{220.0\ \mathrm{ms}}$, while both channels stay active across `22` frames (`10 ms` each) over `[2.10, 2.32] s` for overlap $T_{\mathrm{ovl}} = 22 \times 10 = \mathbf{220.0\ \mathrm{ms}}$.

</details>

<a id="omni-mini-7"></a>

> **Omni-Mini Zero-GPU Relay Station 7 / 9 (Day 10 Milestone · `played_ms` Phantom Context Rollback → Straight to HB-07 Stage A)**
>
> Continuing from [Station 6](09_full-duplex-dialogue.md#omni-mini-6), this station implements client-playback-clock truncation of unplayed phantom tokens and stale task generations, feeding directly into the `HB-07 Stage A` zero-GPU loop (code package `ch12`). One-line verification: `python3 -m codes.chapters.ch12.chapter12_experiments --exercise E10-09`; complete `todo_e12_01_v2v_latency_budget` and `todo_e12_09_played_ms_context_rollback` in `codes/chapters/ch12/student/stubs.py`, finish [HB-07 Stage A](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md#sec-2-4), and advance to [Chapter 12 · Station 8a](12_multimodal-sft-and-preference.md#omni-mini-8a).

---

<a name="sec-10-6"></a>

## 10.6 Master Failure-Boundary Table & 18 Zero-GPU Exercises (E10-01–E10-18)

<a name="sec-10-6-1"></a>

### 10.6.1 Master Failure-Boundary Table of Core Engineering Mechanisms

| System Mechanism | Valid Regime | One-Line Falsifiable Failure Boundary | Engineering Remedy / Alternative |
|---|---|---|---|
| **Naive Sum of Medians for SLA** | Near-zero-variance LAN rough estimates only | Across 8 right-skewed hops, a `785 ms` median sum hits `927.6 ms` at `P95` and drops `800 ms` pass rate below `50%` | Validate via shifted log-normal simulation and edge stereo `P95/P99`; cut hop count |
| **WebSocket (TCP) on Last-Mile Voice** | Low-loss datacenter server-to-server links only | Under 5% wireless loss, TCP RTO spikes `P95` `3.10×` and causes `61` freezes in 30 s | Use WebRTC (UDP + Opus PLC/DRED) on the last mile; alert on TURN-over-TCP fallback |
| **PSTN `3.4 kHz` & Bluetooth HFP CVSD** | Legacy narrowband voice compatibility only | The `3.4 kHz` wall zeroes `4–8 kHz` fricative retention, spiking spelling errors and blinding emotion | Use telephony ASR, confirm critical digits via RFC 4733 DTMF, negotiate G.722/Opus/LC3-SWB |
| **WebAudio Wired Straight to `destination`** | Headphone playback with zero speaker echo only | Triggers Chromium Bug 687574 severing AEC reference; `>50%` speakerphone frames self-barge-in | Play over native WebRTC tracks, or route via `MediaStreamAudioDestinationNode` to unmuted `<audio>` |
| **Streaming Pipeline Without Rollback** | Uninterruptible half-duplex push-to-talk only | `RTF = 0.15` pre-buffering leaves `75%` phantom words on cut-in, faking confirmed codes | Truncate via `audio_end_ms` or freeze confirmed Twilio `mark` prefix before `clear` |
| **Async Slow Tools Without Fencing** | Single-turn blocking Q&A only | Late callbacks from superseded intents speak aloud after revisions or cancellations | Enforce `TaskLedger` generation fencing (Eq. `(10-2)`) plus write permission gates |
| **Unstable Prefix or Uncapped Long S2S** | Short single-turn sessions only | Dynamic prefix spikes 10-turn `gpt-realtime-2.1` costs by `3.52×`; uncached 40-turn calls hit `USD 0.1368/min` | Keep shared prefix static, adopt `gemini-live-1` (95% cache) or per-second duplex / capping |
| **Sub-Threshold FP16 Full-Duplex Self-Hosting** | Non-financial data-residency mandates only | H100 FP16 holds only `4.5` streams (`USD 0.037/min`, permanent loss); `50k/mo` HA floor is `USD 0.102/min` | Validate on commercial APIs first; move to FP8 `vLLM-Omni` past `347k–1.119M min/mo` |

<a name="sec-10-6-2"></a>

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

**Problem** (Pen-and-paper + script verification): Using `gpt-realtime-2.1` list rates (audio in/cached/out `USD 32 / USD 0.40 / USD 64` per 1M tokens; text `USD 4 / USD 0.40 / USD 24`; system prompt `1,000` tokens) and Eqs. `(10-14)`–`(10-15)`, evaluate a 5-minute standard call (`1,200` fresh input audio tokens, `2,400` output audio tokens, `40` output text tokens per turn): (1) 10-turn cached vs. cache-miss per-minute cost and multiplier; (2) slicing the same audio into 25 cache-miss turns; (3) compare against `mini` cached (`USD 10 / USD 0.30 / USD 20`) and `gpt-live-1.1 / 1.2` dual-layer billing (audio front-end `USD 0.050/min` + assumed cached backend `USD 0.008/min`; `gpt-live-1.2` audiovisual front-end `USD 0.070/min`).

<details><summary>Hint & Reference Solution</summary>

1. **10-turn hit vs. miss**: Re-sent history totals `16,200` audio tokens. Cached total is `USD 0.21568` (**`USD 0.0431/min`**); cache-miss total is `USD 0.7600` (**`USD 0.1520/min`**, a **`3.52×`** jump).
2. **25-turn fragmented miss**: Re-sent history jumps to `300 × 144 = 43,200` tokens, totaling `USD 1.6840` (**`USD 0.3368/min`**, `7.81×` the 10-turn cached baseline).
3. **Economy & per-second dual-layer lines**: `mini` cached costs **`USD 0.0134/min`**; `gpt-live-1.1 / 1.2` audio-only full stack runs **`USD 0.0580/min`** (`~USD 0.0780/min` audiovisual for `gpt-live-1.2`). In the script's 10-minute 20-turn check (`1,500` initial prompt, `150` output/turn), `gemini-4-live` is `USD 0.0540/min`, while `gpt-live` runs `USD 0.0563/min` with cached backend and `USD 0.0755/min` uncached.

</details>

<a id="e10-14"></a>

#### E10-14: `[T3 Cost & Rollback · Paper + Zero-GPU Sim]` Three-Generation Full-Duplex Crossover Audit — Uncached Capping, 95% Implicit Cache & Per-Second Flat Rate

**Problem** (Pen-and-paper + zero-GPU simulation): (1) Audit earlier uncached S2S (`gemini-3.8-live` / `gemini-4-live` / `Nova 2.5 Sonic`, audio `USD 3 / USD 12`, text `USD 0.75 / USD 4.50`) on 30-second turns (`750` fresh input audio, `300` output audio, `80` output text tokens/turn, `1,000`-token system prompt): compute per-minute cost for 10 turns, 40 uncapped turns, 40 turns with `25,000 → 8,000` sliding-window capping (Eq. `(10-16)`), and 10 turns with `1 FPS` low-res video (`70 tok/frame`, `USD 1.00/1M`). (2) Using the `2026-12-25` snapshot, compare `gemini-live-1` (95% implicit cache) against linear per-second endpoints (`Meta Muse USD 0.02/min`, `gpt-live-1.2 USD 0.05/0.07/min`, `Grok Voice 3.0 USD 0.08/min`, `gemini-live-duplex-1 USD 0.09/0.105/min`), finding the exact turns where uncached billing overtakes `USD 0.058/min` (`gpt-live-1.2` audio full stack) and `USD 0.09/min` (`gemini-live-duplex-1`).

<details><summary>Hint & Reference Solution</summary>

1. **Script verification (uncached & capping)**: Uncompressed per-minute closed form is `USD 0.01392 + 0.00315 × (K - 1)`. That yields **`USD 0.0423/min`** at 10 turns (`USD 0.02904/min` under tight `5,200→3,100` capping) and **`USD 0.1368/min`** at 40 turns. Enabling `25,000 → 8,000` capping cuts history from `819,000` to `527,450` tokens and reduces cost to **`USD 0.0930/min`** (**`31.98%`** saved). Adding 1 FPS video over 10 turns adds **`+USD 0.0231/min`** (`115,500` video tokens).
2. **Three-generation crossovers**: (a) Uncached billing overtakes `USD 0.058/min` at $K > 1 + (0.058 - 0.01392)/0.00315 \approx \mathbf{15}$ turns (`7.5 min`) and overtakes `USD 0.090/min` past $K > \mathbf{25.2}$ (turn 26, `13 min`). (b) With `gemini-live-1`'s **95% implicit cache**, per-turn history slope collapses to `0.00315 × 0.05 = USD 0.0001575/min`, putting 40-turn calls near `0.01392 + 39 × 0.0001575 ≈ USD 0.0201/min`—matching `Meta Muse` (`USD 0.02/min`) and eliminating long-session crossover risk.

</details>

<a id="e10-15"></a>

#### E10-15: `[T3 Cost & Rollback · Paper]` Self-Hosted H100 HBM Ceiling, Dual-Convention Break-Even & Permanent-Loss Boundary

**Problem** (Pen-and-paper): Given an H100 80 GiB SXM at `USD 3.50/hr`, peak bandwidth `3.35 TB/s` (`65%` effective), `35%` diurnal utilization, `USD 15,000/mo` ops overhead, and `USD 0.006/min` FP8 variable cost, use Eqs. `(10-17)`–`(10-18)` to compute: (1) single-step read floor for `13.69 GiB` (`14.7 GB` decimal) FP16 weights; (2) pure compute rates for FP16 continuous duplex (`4.5` streams) vs. FP8 `vLLM-Omni` (`42` streams), the `50,000 min/mo` dual-GPU HA hardware floor, and why FP16 hits the permanent-loss boundary; (3) break-even monthly volume $M^*$ under both `dual_h100_ha_floor` (`USD 5,110/mo` floor) and `h_ha_0` (zero redundancy) against `USD 0.060 / 0.035 / 0.020/min`.

<details><summary>Hint & Reference Solution</summary>

1. **Weight read & pure compute**: Weight read is $14.7 / (3.35 \times 1000 \times 0.65) \times 1000 = \mathbf{6.75\ \mathrm{ms}}$. FP16 pure compute is **`USD 0.0370/min`** (plus transport, it exceeds both `USD 0.035` and `USD 0.020/min`, hitting $c_{\mathrm{API}} \le c_{\mathrm{comp}} + c_{\mathrm{trans}}$ **permanent loss** with no finite break-even); FP8 pure compute is **`USD 0.0040/min`**; at `50,000 min/mo`, dual-GPU HA hardware alone costs `5,110 / 50,000 = USD 0.1022/min`.
2. **Dual-convention break-even volumes**:
   - **`dual_h100_ha_floor` primary** ($\lceil 20{,}110 / (c_{\mathrm{API}} - c_{\mathrm{trans}}) \rceil$): `USD 0.060/min` → **`346,915`**, `USD 0.035/min` → **`609,981`**, `USD 0.020/min` → **`1,119,197 min/mo`**;
   - **`h_ha_0` zero-redundancy** ($15{,}000 / (c_{\mathrm{API}} - 0.006)$): `USD 0.060/min` → **`278k` (`277,778`)**, `USD 0.035/min` → **`517k` (`517,241`)**, `USD 0.020/min` → **`1,071k` (`1,071,429`) `min/mo`**.

</details>

<details><summary>Extended Exercises: Remaining 13 Tiered Zero-GPU Exercises & Reference Solutions (E10-01, 03–08, 10–12, 16–18)</summary>

<a id="e10-01"></a>

#### E10-01: `[T1 Warm-Up · Paper]` Median Latency Decomposition Across Three Voice Agent Paradigms

**Problem**: Given per-hop $(f_i, m_i)$ for the 8-hop typical cascade, 7-hop optimized cascade, and 4-hop Native S2S (parameters in §10.6.2 and script), use Eq. `(10-3)` to sum medians for each architecture and find the percentage reduction of Native S2S over typical cascade.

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

**Problem** (Pen-and-paper): Create `flight_search` ($g = 1$), then issue `task_send(fork)` followed by `task_send(main)`. Use Eq. `(10-2)` to adjudicate late main callback $r = 1$ vs. fresh $r = 2$; then use Eq. `(10-1)` to tally a 10-second trace (`listen:0, speak:8, speak:4, listen:0, interrupt:0, speak:12, listen:0, speak:6, listen:0, speak:9`) and compute $N_{\mathrm{tot}}$.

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

## Further Reading & Primary References

1. **Dual-System & Full-Duplex Architectures**: Gander Team (2026), *Multimodal Duplex Interaction Agent* (`arXiv:2609.08977`); Lu, J., et al. (2026), *A Survey of Full-Duplex Spoken Dialogue Systems* (`arXiv:2606.19453`); OpenAI (2024), *GPT-4o System Card* (`arXiv:2410.21276`); NVIDIA PersonaPlex (`arXiv:2602.06053`) & NemotronLabs VoiceChat (`arXiv:2609.21967`); Moshi (`arXiv:2410.00037`); Qwen3/3.5-Omni (`arXiv:2509.17765`, `2604.15804`); MiniCPM-o 4.5 (`arXiv:2604.27393`); Self-Listening (`arXiv:2609.05592`).
2. **Conversation Science, Benchmarks & Tool Calling**: Stivers et al. (2009), PNAS 106(26); Levinson (2016), TiCS 20(1); *Full-Duplex-Bench* v1/v2/v3 (`arXiv:2503.04721`, `2510.07838`, `2604.04847`); *Mind the Gap!* (`arXiv:2502.15919`); $\tau$-Voice (`arXiv:2603.13686`); VoiceAgentBench (`arXiv:2510.07978`); Audio2Tool (`arXiv:2604.22821`).
3. **Transport Protocols, Acoustic Front-Ends & Client Specifications**: IETF RFC 6716 (Opus) & RFC 4733 (DTMF); ITU-T G.711 ($\mu$-law); Bluetooth SIG HFP 1.5–1.9 & LE Audio LC3; Chromium Issue 687574 (WebAudio AEC Bypass); DTLN-aec (`arXiv:2010.14337`).
4. **Orchestration Frameworks, Persistent Memory & Voice RAG**: LiveKit Agents, Pipecat (Smart-Turn v3), TEN Framework, Kyutai Unmute, `modelcontextprotocol/python-sdk`; Zep/Graphiti (`arXiv:2501.13956`); MemGPT/Letta (`arXiv:2310.08560`); VoiceAgentRAG (`arXiv:2603.02206`); SpeechRAG (`arXiv:2412.16500`); WavRAG (`arXiv:2502.14727`); Step-Audio 2 (`arXiv:2507.16632`).
5. **Commercial APIs & Three-Track Billing Sources (as of `2026-12-25`)**: Google AI Developers (`gemini-live-1` 95% implicit caching, `gemini-live-duplex-1`, `gemini-3.8-flash-tts` 2027 repricing, `gemini-3.1-flash-tts-preview` extended to `2027-01-30`); OpenAI Developers (`gpt-live-1.2`, `gpt-realtime-2.1`, and 2027 Q1 four-wave EOL table); Meta (`Muse Realtime Voice 1.0`); xAI (`Grok Voice 3.0`); Amazon Bedrock (`Nova 2.5 Sonic`); AssemblyAI (`STT-3.7-Realtime`); official public API boundary statements for Anthropic Claude Voice and ByteDance SeedRealtime.
6. **Voiceprint & Speech Compliance Regulations**: Regulation (EU) 2024/1689 (EU AI Act Articles 5 & 50), GDPR (Articles 9 & 17), Illinois BIPA (740 ILCS 14 §15).
