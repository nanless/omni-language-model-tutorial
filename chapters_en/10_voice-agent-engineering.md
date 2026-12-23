# Chapter 10: End-to-End Voice Agent Engineering & Economics

🌐 [简体中文](../chapters/10_voice-agent-engineering.md) ｜ **English**

Chapter 9 examined how full-duplex spoken dialogue models listen while speaking and handle natural interruptions from the perspectives of speech science, turn-taking dynamics, and dual-stream neural architectures. Yet a wide systems-engineering chasm separates a lab model achieving `200 ms` turn latency from a production **Voice Agent** reliably handling hundreds of thousands of live phone calls.

Real calls never run over clean local loopback audio. Wi-Fi packet loss, `3.4 kHz` narrowband telephony filtering, Bluetooth headset degradation, disconnected browser echo-cancellation references, phantom history from faster-than-real-time synthesis, asynchronous tool races, and quadratic multi-turn billing spikes can turn a strong model into a production outage.

Following the engineering progression of **architecture selection $\to$ transport and latency $\to$ tool rollback and client traps $\to$ unit economics $\to$ memory and quality assurance**, this chapter unpacks the underlying math, physical boundaries, and quantitative cost accounting of end-to-end Voice Agents.

> **One Red Thread Across the Chapter: A 5-Second "Flight Rebooking" Call's Millisecond Gauntlet**
>
> Picture a traveler wearing Bluetooth earbuds on flaky café Wi-Fi dialing airline support and saying: **"Reschedule tomorrow's flight to 10 AM."** Halfway through the agent's reply, the traveler cuts in: **"Wait—make it Wednesday 10 AM and check baggage allowance!"** The five sections ahead escort this single phone call past **six make-or-break engineering gates**:
>
> 1. **Architecture & Dual-Brain Fencing (§10.1)**: Should the stack use a cascade, native S2S, or a decoupled dual-brain? When the caller switches mid-turn to "Wednesday," how do we block the in-flight "tomorrow" lookup from speaking aloud?
> 2. **Weak-Network Transport & Latency Wall (§10.2)**: When café Wi-Fi drops voice packet `#3`, why does WebRTC UDP hold steady at `80 ms` while TCP freezes past `300+ ms`? Why does an 8-hop cascade whose medians sum to `785 ms` blow up to `~928 ms` (exact `927.6 ms`) at `P95`?
> 3. **Async Tools & Phantom Rollback (§10.3.1–§10.3.2)**: How do fillers hide dead air during a `1.4 s` flight query? At the instant of barge-in, how do we slice out the `60%` unheard "phantom tokens" buffered past the actual playback clock `T_play`?
> 4. **Bluetooth Narrowband & Browser AEC (§10.3.3)**: Why does activating a Bluetooth mic instantly impose a `3.4 kHz` tin-can filter that erases `/s/` and `/f/`? Why does speakerphone mode trigger Chromium Bug 687574's infinite self-barge-in loop?
> 5. **Multi-Turn Billing & Self-Hosting Math (§10.4)**: What does this 5-minute, 10-turn call actually cost? Why does breaking prefix caching trigger an $O(K^2)$ `3.52×` bill spike, and what monthly call volume justifies self-hosted H100 clusters?
> 6. **Sub-100 ms Memory & Stereo Forensics (§10.5)**: How does the agent recall a repeat caller's preferences in `<100 ms`? When callers complain of lag, how does dual-channel stereo recording catch the `110 ms` blind spot server logs miss?

> **Prerequisites & Dual-Track Reading Guide**: This chapter sits at **Gate 1A + 2b** and assumes Chapter 0 signal/probability intuition alongside Chapter 6 omni backbones and Chapter 9 full-duplex turn-taking (`Ch09 → Ch10`). Sections **§10.1–§10.4** (excluding advanced subsections) form the production core; first-time readers may skip `[★★ Advanced]` **§10.1.3** and **§10.5**. Start with zero-install [Browser Lab 4 (Full-Duplex Barge-In & V2V Latency)](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) to feel latency walls directly. Pure-NumPy kernels live in [`latency_simulator.py`](../codes/chapters/ch12/core/latency_simulator.py) and [`turn_rollback_memory.py`](../codes/chapters/ch12/core/turn_rollback_memory.py), 18 exercises in [`chapter12_experiments.py`](../codes/chapters/ch12/chapter12_experiments.py), and 6 deterministic distortion demos in [`generate_ch12_audio.py`](../codes/chapters/ch12/examples/generate_ch12_audio.py); full vendor SKU archives and SDK walkthroughs live in [HB-04](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md) and [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md), and end-to-end WebRTC + Remote MCP deployment lives in [HB-07 Workshop 1](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md).

> **Minimal Operational Metric Box (Voice Agent Latency, Barge-In & Economics; full benchmark framework in Chapter 15)**
>
> - **End-to-End Voice-to-Voice Latency** $\mathrm{V2V}\ (\downarrow)$: Wall-clock gap from the user's final phoneme to the speaker's first agent phoneme (in $\mathrm{ms}$). **Red line**: summing per-module medians hides serial tail amplification; production acceptance must report edge-measured `P50 / P95 / P99`.
> - **Barge-In Stop Latency & Phantom Token Ratio** $T_{\mathrm{barge}}\ (\downarrow)$, $\rho_{\mathrm{phantom}}\ (\downarrow)$: Milliseconds from user cut-in onset to downlink playback silence, and the share of unheard text left behind in dialogue history.
> - **Echo Return Loss Enhancement** $\mathrm{ERLE}\ (\uparrow)$: Logarithmic power ratio between echo canceller input and output (in $\mathrm{dB}$), quantifying acoustic echo attenuation depth.
> - **Unit Cost per Minute & Self-Hosting Break-Even** $c_{\mathrm{min}}\ (\$/\mathrm{min},\ \downarrow)$, $M^*\ (\mathrm{min/mo})$: Full-stack cost per minute under a standardized call profile; all commercial list prices carry verification date stamps to keep them isolated from timeless billing equations.

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures | Experiments / Exercises |
|---|---|---|---|
| Voice Agent Paradigms, Dual-Brain & `TaskLedger` Fencing ([§10.1](#sec-10-1)) | Eq. (10-1)–Eq. (10-2) | Fig. 119 | [`E10-01`](#e10-01), [`E10-11`](#e10-11) |
| WebRTC/SIP Transport, Jitter Buffer & V2V Critical Path ([§10.2](#sec-10-2)) | Eq. (10-3)–Eq. (10-9) | Fig. 149, Fig. 50, Fig. 51 | [`E10-02`](#e10-02)–[`E10-07`](#e10-07) |
| Async Tools, Unplayed Context Rollback & AEC/Bluetooth HFP ([§10.3](#sec-10-3)) | Eq. (10-10)–Eq. (10-12) | Fig. 120 | [`E10-08`](#e10-08)–[`E10-10`](#e10-10) |
| Realtime API Unit Economics, GPU Break-Even & 4-Layer QA ([§10.4–§10.5](#sec-10-4)) | Eq. (10-13)–Eq. (10-21) | Fig. 52, Fig. 53, Fig. 121 | [`E10-12`](#e10-12)–[`E10-18`](#e10-18) |

---

<a name="sec-10-1"></a>

## 10.1 Three Voice Agent Architecture Paradigms & Framework Invariants

Before end-to-end speech foundation models matured, teams had no choice but to wire separate speech components in series. By late 2026, production Voice Agents have converged on three clear architectural paradigms: **Cascaded Pipelines**, **Native Speech-to-Speech (Native S2S)**, and **Hybrid Dual-Brain Systems**. Knowing each paradigm's boundaries is the first defense against both hype-driven rewrites and over-engineering.

<a name="sec-10-1-1"></a>

### 10.1.1 Comparing Cascaded Pipelines, Native S2S & Hybrid Dual-Brain Systems

Returning to our caller asking to **"reschedule tomorrow's flight to 10 AM"**—the architect's first choice is which topology picks up that phone. The three paradigms map onto Chapter 9's L0 external control, L2/L3 native dual-stream, and hybrid dual-brain tiers in Lu et al. (2026, `arXiv:2606.19453`), trading off **naturalness, compliance determinism, observability, and unit price** (full commercial SKU catalogs reside in [`HB-04`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md) and [`HB-06`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)):

1. **Cascaded Pipeline (`VAD/EOT → ASR → LLM → Chunker → TTS`)**: Decouples listening, thinking, and speaking across explicit text boundaries. When a caller reads out an ID or booking number, text boundaries enable clean regex masking (**PII redaction**) and reliable JSON function calling at negligible text-LLM cost. Its price is an information bottleneck that strips laughter and urgency upon transcription, plus multi-hop latency (`510–850 ms`, or `270–480 ms` with speculation; time-to-first-audio is abbreviated **TTFA**).
2. **Native speech-to-speech (S2S).** GPT-4o (`arXiv:2410.21276`) illustrates direct audio input and output. First ask who owns reasoning and tool execution. [GPT-Realtime-2.1](https://developers.openai.com/api/docs/models/gpt-realtime-2.1) supports configurable reasoning effort and tool calls within a voice interaction. [GPT-Live-1.1](https://developers.openai.com/api/docs/models/gpt-live-1.1) can listen while speaking and delegate reasoning or tools to a backend. Budget tokens for the former. For the latter, account for voice session duration and backend usage separately. Chapters 9 and 6 cover Moshi, PersonaPlex and Qwen3-Omni.
3. **Hybrid Dual-Brain Architecture**: The pragmatic enterprise sweet spot for delivering both `200 ms` human-like barge-in and strict airline-rebooking APIs. A fast **speech front-brain** owns listening, interruption rhythm, and conversational fillers, while an async **text back-brain** handles multi-step database queries, compliance validation, and long-horizon planning. Three variants dominate: Chat-Supervisor delegation, native hearing + text guardrails + streaming TTS, and native fast/slow split channels such as NVIDIA `NemotronLabs VoiceChat` and **`Gander`** (`arXiv:2609.08977`) dissected below.

`E10-01` sums per-hop medians in three teaching configurations, yielding budgets of `785.0 ms`, `370.0 ms` and `295.0 ms`. The last budget is `62.42%` below the first. To estimate median end-to-end latency, measure the total time for each turn and take the median of those totals (§10.2).

| Engineering Dimension | Standard / Optimized Cascade | Native Speech-to-Speech (Native S2S) | Hybrid Dual-Brain (Front + Async Back) |
|---|---|---|---|
| **Typical V2V Latency** | `510–850 ms` (optimized `270–480 ms`) | `200–360 ms` (incl. network) | Live reply `200–400 ms`; complex tasks async |
| **Prosody & Emotion** | Weak (ASR text bottleneck strips prosody & laughter) | Strong (raw waveform / codec direct input) | Strong (front-brain hears intonation & barge-in directly) |
| **Guardrails & PII Filtering** | Strong (explicit text intercept between LLM & TTS) | Weak (requires sidecar buffering, adding delay) | Strong (critical writes & policy checks gated by back-brain) |
| **Multi-Step Tools & JSON** | High (frontier text LLMs emit reliable schemas) | Low-to-medium (inline JSON breaks speech rhythm) | High (back-brain owns planning & deterministic tool schemas) |
| **Observability & Triage** | Transparent (complete per-hop text & audio logs) | More opaque (requires dual-channel audio capture) | Cleanly layered (front timeline + back task ledger) |
| **Best-Fit Workloads** | High-compliance finance/healthcare, low-cost outbound | Companions, language tutoring, affect-rich chat | Live co-pilots, computer use, complex ticket orchestration |

In a policy-constrained customer-service evaluation such as **τ-Voice** (`arXiv:2603.13686`), check whether the user communicated the intent, the system followed policy and the tool produced the intended state. Match the language, task domain, user simulator and tool permissions before comparing cascaded and native systems. Differences in these settings can change Pass@1 independently of the architecture.

**VoiceAgentBench** (`arXiv:2510.07978`) scores tool selection, call structure and argument content separately. **Audio2Tool** (`arXiv:2604.22821`) lets us test spoken device commands under noise. For streaming calls, also check what happens when the user changes a parameter mid-sentence. Does the system cancel the earlier request before execution? The [withdrawn Real-Time Audio Tool Bench submission](https://openreview.net/forum?id=Ik1wWn6iIr) illustrates this test design. We exclude its scores from API comparisons.

<a name="sec-10-1-2"></a>

### 10.1.2 Architectural Invariants of Production Orchestrators: LiveKit, Pipecat & TEN

Dozens of open-source voice orchestration frameworks surround these topologies. Before comparing them, clarify two systems terms that often trip up newcomers: an **SFU (Selective Forwarding Unit)** acts like a smart AV switch that forwards encrypted audio packets between room participants without expensive transcoding; **Backpressure** is the flow-control signal a slower downstream link or speaker sends upstream to throttle TTS synthesis whenever audio is produced faster than it can be played.

Rather than getting lost in transient SDK boilerplate (code recipes live in [HB-04](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md)), evaluate **four underlying architectural invariants** that govern production reliability: **media transport topology**, **frame streaming and backpressure semantics**, **barge-in flush consistency**, and **open-source licensing boundaries**.

- **LiveKit Agents** treats the agent as a WebRTC room participant. Browser, mobile and SIP callers can share an `AgentSession`. Choose whether the application or the realtime model commits a turn. [Release 1.9.3](https://github.com/livekit/agents/releases/tag/livekit-agents@1.9.3) also changed channel handling. For mono speech recognition or voice activity detection streams, the framework mixes multichannel input down to mono. Preserve the original tracks before mixing if speaker attribution matters.
- **Pipecat** routes audio, transcripts, model outputs and control signals through a directed pipeline. The [`interruptible` field](https://github.com/pipecat-ai/pipecat/blob/v1.18.0/src/pipecat/frames/frames.py#L85-L108) determines whether an interruption can discard a frame. Verify queue cleanup, cancellation of pending inference and device playback separately. Smart-Turn helps decide [when a turn ends](https://docs.pipecat.ai/pipecat/learn/speech-input), for example when the user pauses to think.
- **TEN Framework (Directed Extension Graph & Micro-Hop Detection)**: Connects real-time audio/video transport (SD-RTN / WebRTC / SIP) to a mixed C++, Go, and Python extension graph, making it easy to compose low-latency audio, video, and talking-avatar modules alongside `10 ms / 16 ms` micro-hop **TEN VAD** and 3-state (`finished / wait / unfinished`) turn detection. **Licensing reminder**: audit TEN's non-compete and device-redistribution clauses before adopting it in commercial cloud communication stacks.

The table below summarizes the engineering niches of major 2025–2026 orchestration stacks:

| Framework / Stack | Media Model | Core Control Primitives & Invariants | Optimal Production Niche |
|---|---|---|---|
| **LiveKit Agents** | WebRTC SFU + native SIP rooms | `AgentSession`, playback-synced truncation, adaptive barge-in, pre-generation, room handoffs | Enterprise unified WebRTC + telephony production |
| **Pipecat** | Transport-agnostic directed frame pipeline | Prioritized `Frame` queues, `InterruptionFrame` broadcast flush, `Pipecat Flows` | Custom multi-vendor hybrid pipelines & open clients |
| **TEN Framework** | Cross-language multimodal graph | `10/16 ms` micro-hop VAD, 3-state turn nodes, hot-pluggable AV extensions | High-concurrency C++/Go audiovisual & avatar graphs |
| **Kyutai Unmute** | Streaming WebSocket/WebRTC voice wrapper | Wraps any OpenAI-compatible text LLM with Kyutai streaming STT (semantic VAD) & DSM TTS 1.6B | Low-latency modular voice layer for any text LLM (`MIT` code, `CC-BY-4.0` weights) |
| **FastRTC** | Zero-boilerplate WebRTC/WS wrapper | `ReplyOnPause` turn handler, quick FastAPI / Gradio mounting | Local-model rapid prototyping & interactive demos |
| **OpenAI Agents SDK** | Realtime WebRTC/WS session | `RealtimeAgent` handoffs, output guardrails, chat-supervisor pattern | Deep integration with OpenAI Realtime models |
| **Google ADK / LangGraph** | `LiveRequestQueue` / cyclic state graphs | Bidirectional Gemini Live bridge + cyclic long-horizon backend planning | Async slow-thinking back-brain in hybrid dual-brain agents |

<a name="sec-10-1-3"></a>

### 10.1.3 `[★★ Advanced]` Reference Anatomy: `Gander` Dual-Brain Architecture & `TaskLedger` Generation Fencing

The previous subsections highlighted why pure cascades lack full-duplex fluency while pure S2S models falter on long-horizon reasoning, multi-tool orchestration, and mid-flight corrections. **`Gander`** (`arXiv:2609.08977`, open-sourced September 2026) provides the cleanest public codebase and engineering contract for a **dual-system (cerebellum–brain) full-duplex multimodal agent**. As this book's authoritative reference deep dive, we dissect its full mechanics here without repeating them elsewhere.

#### 1. Three-Module Separation & Causal Timeline

`Gander` follows one guiding principle: **"keep the user experience unified, but split fast and slow compute cleanly."** The user speaks, shares a screen, interrupts, or revises goals inside one live audiovisual stream, while the backend separates three loosely coupled subsystems:

1. **Streaming Cerebellum**: Adapted from MiniCPM-o 4.5 (`arXiv:2604.27393`), directly consuming raw audio and timestamped camera/screen frames to drive all millisecond-scale behavior (listening, speaking, interrupting, backchannels, quick QA) and issue minimal task commands to the runtime.
2. **Agent Orchestration Runtime**: Acts as the isolation wall between cerebellum and back-brain, maintaining trusted-turn bindings, a multimodal timeline, a task state ledger (called `TaskLedger` in this book), a permission approval proxy (`InteractionBroker`), and delivery policies.
3. **Pluggable Back Brain**: Connects strong long-horizon agent workflows via a standard provider interface (defaulting to a Codex provider, swappable for any tool-capable reasoning agent) with full file, terminal, search, and external app access running asynchronously in the background.

Every live request flows along one causal timeline. The client streams source-timestamped audio and sampled video frames; the cerebellum acts directly on raw audio, while a parallel managed high-accuracy ASR channel transcribes finalized user speech into a **Trusted-Turn Binding** for the back-brain—preventing colloquial compression errors in the cerebellum from corrupting code or ticket arguments.

#### 2. The Streaming Cerebellum's 1-Second Causal Unit & Three-Segment Chunk Decoding

This chapter and its exercises follow [Gander §§3.2.1 and 3.3.2](https://arxiv.org/html/2609.08977v3). The model processes **one-second causal units**. For the released implementation’s control vocabulary and speech alignment, see [HB-04 §4.1](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md).

$$\underbrace{[\mathrm{audio}_t]\;[\mathrm{video}_t]}_{\text{1 s perceptual tokens}}\;\underbrace{[\mathrm{control}_t]}_{\in\{\mathrm{listen},\,\mathrm{speak},\,\mathrm{interrupt}\}}\;\underbrace{[\mathrm{text}_{t,1}]\cdots[\mathrm{text}_{t,N_t}]}_{N_t\ \text{model-chosen, may be }0} \tag{10-1}$$

Make Eq. `(10-1)` concrete on our flight-rebooking call: at second $t$, the input slice is `[Audio: "Check Tuesday flights"][Screen: booking page]`. The cerebellum emits `[speak]` followed by $N_t$ text tokens (for example $N_t=8$, `"Sure, checking flights for you now"`), which are passed to the speech-token decoder and streaming vocoder. In parallel it wraps `task_start` in dedicated special tokens and sends it to the orchestration runtime over a bypass; tool invocation is not a fourth control value.

Equation `(10-1)` enforces three crisp engineering invariants:

- **Control-First Decoding**: Each 1-second chunk first predicts a discrete control token, decoupling *whether to speak* from *what to say*. The control token takes exactly three values: `listen` stays silent with $N_t=0$ and keeps observing; `speak` emits $N_t$ text tokens for speech synthesis; `interrupt` halts stale playback immediately (including user barge-in). Tool calls are not control values; they are enclosed in dedicated special tokens and routed to the runtime over a bypass.
- **Decoupled Thinker–Talker with Interleaved Text and Speech Tokens**: The Thinker backbone predicts text tokens only; its final-layer hidden state and the text token are projected into a small autoregressive speech-token decoder, which emits discrete semantic speech tokens, and a streaming Flow Matching decoder renders waveform chunks causally. Text and speech tokens are interleaved along the shared timeline; $N_t$ is chosen per chunk, so there is no fixed text-to-speech expansion ratio.
- **128-Chunk Sliding Context**: The cerebellum keeps a fixed budget of `128` chunks—roughly the latest two minutes of interaction—and evicts the oldest chunk once full, bounding per-step inference cost over arbitrarily long sessions.

#### 3. Minimal Three-Primitive Contract & `TaskLedger` Generation Fencing

Exposing dozens of complex external JSON schemas directly to a real-time speech cerebellum inevitably causes parameter corruption and latency blowups. Gander compresses the cerebellum-to-runtime task interface into just **three primitives**:

| Front-Brain Primitive | Semantics & Mode | Runtime State & Generation Effect |
|---|---|---|
| `task_start` | Spawns a new background task from the trusted user turn | Creates ledger entry, initializes main generation $g = 1$, starts main run |
| `task_send` (`mode=main`) | User adds constraints or changes mind, redirecting main goal | Updates objective, **atomically increments generation $g \leftarrow g + 1$**, starts new main run |
| `task_send` (`mode=fork`) | Runs a read-only side query (e.g., checking baggage allowance) | Spawns read-only branch; **main generation $g$ stays unchanged** without halting main run |
| `task_resolve` | Cancels task, or answers pending permission / clarification | Approval resumes main run; cancel/reject marks terminal state and bumps generation to fence late callbacks |

When the user says "stop that last one" or "switch it to Wednesday nonstop," the runtime does not guess targets via an LLM; it runs a **deterministic target resolver** (implemented in [`turn_rollback_memory.py`](../codes/chapters/ch12/core/turn_rollback_memory.py)). Named references search active tasks before recently completed tasks; unnamed references bind only when exactly one active task exists, returning an ambiguity prompt with candidate names otherwise. In the teaching ledger, "all" applies to cancellations only. Resolve permission requests individually.

Below we formalize Gander's core concurrency safety invariant preventing stale async callbacks from corrupting live speech: **Execution-Generation Fencing**.

Consider the concurrency race first: at $t = 5\ \mathrm{s}$, the user asks to "search Tuesday flights to Tokyo" (an 8-second slow query). At $t = 7\ \mathrm{s}$, the user changes plans: "Actually, make it Wednesday nonstop." The Tuesday query is still in flight. If it returns first at $t = 10\ \mathrm{s}$, an unfenced agent will announce Tuesday options aloud, contradicting the user's latest intent and colliding with the Wednesday run.

Tracing a minimal three-generation hand-worked run, task `task_1` (`flight_search`) starts at generation $g=1$ (Tuesday flights). A side question on baggage triggers `task_send(mode="fork")`, leaving main generation at $g=1$. Next, switching to Wednesday nonstop and then immediately revising to Thursday morning nonstop fires two consecutive `task_send(mode="main")` calls, advancing the ledger to $g=3$. When stale main callbacks return with generations $r=1$ and $r=2$ alongside the fresh $r=3$ run, fencing silently drops $r \in \{1, 2\} \ne 3$ and forwards only $3 = 3$ to the cerebellum.

Formally, denote task $j$'s ledger state by $\mathcal{S}_j = (\sigma_j,\, g_j,\, \mathcal{F}_j)$, where $\sigma_j \in \{\mathrm{running},\,\mathrm{awaiting\_permission},\,\mathrm{completed},\,\mathrm{cancelled}\}$ tracks lifecycle state, $g_j \in \mathbb{Z}_{+}$ is the monotonically increasing main generation, and $\mathcal{F}_j$ tracks read-only forks.

For any async back-brain event $e = (j, r, b_{\mathrm{fork}}, \mathrm{payload})$ tagged with run generation $r$ and fork flag $b_{\mathrm{fork}} \in \{0, 1\}$, the initial generation and cancellation check $\mathcal{A}(e; \mathcal{S}_j)$ is:

$$\mathcal{A}(e; \mathcal{S}_j) = \mathbb{I}\!\left[\sigma_j \notin \{\mathrm{cancelled}\}\right] \cdot \Big(\, b_{\mathrm{fork}} + (1 - b_{\mathrm{fork}})\,\mathbb{I}\!\left[r = g_j\right] \Big) \in \{0, 1\} \tag{10-2}$$

Equation `(10-2)` allows an earlier read-only `fork` ($b_{\mathrm{fork}}=1$) to finish after the main run reaches `completed`. The teaching ledger rejects repeat final results and deduplicates progress by task, run and event ID. Without event IDs, retries are ambiguous. Pending approval blocks main results. A redirect revokes the prompt. Subsequent approval requests must specify the originating generation and match the current one. A reply identifies the task, generation and request. Only the first request in the reference scope allows an implicit ID.

To inspect the Boolean logic of Eq. `(10-2)` at a glance, check all four live callback cases after our caller's two redirects to "Thursday morning nonstop" ($g_j = 3$) plus baggage check:

| Task State $\sigma_j$ | Fork Flag $b_{\mathrm{fork}}$ | Callback Gen $r$ vs. Current $g_j$ | Admission $\mathcal{A}$ | Production Action |
|---|---|---|---|---|
| `running` | `0` (main run) | $r \in \{1, 2\} \ne g_j = 3$ | **`0` (Blocked)** | Late Tuesday/Wednesday lookups silently dropped so stale options never air |
| `running` | `0` (main run) | $r = 3 = g_j = 3$ | **`1` (Admitted)** | Fresh Thursday morning nonstop result matches $g_j=3$ and plays aloud |
| `running` | `1` (side `fork`) | $r = 1 \ne g_j = 3$ | **`1` (Admitted)** | Read-only baggage allowance query is orthogonal to main epoch and delivers |
| `cancelled` | `1` or `0` (any) | Any | **`0` (All Blocked)** | Caller cancelled the entire task; both main and forked callbacks drop |

**Degenerate-limit & safety check**: First, while the original main run is still running and has never been redirected, $r = g_j = 1$ and $\sigma_j = \mathrm{running}$, so Eq. `(10-2)` evaluates identically to $1$, recovering standard async delivery. Second, any `task_send(main)` increments $g_j \leftarrow g_j + 1$, forcing $r < g_j$ and $\mathcal{A} = 0$ for every older main run—mathematically eliminating stale overrides. Third, `task_resolve(cancel)` zeroes the leading indicator, blocking both main runs and forks.

**Figure 119** connects the full cerebellum–cerebrum contract and back-brain tool surface: the cerebellum issues just 3 narrow primitives, the cerebrum pushes verified progress via `context_fetch`, `memory_search`, and `share`, and permission approvals or clarifications pause and resume cleanly via `task_resolve`.

![Figure 119 Gander cerebellum-brain dual-system architecture and TaskLedger execution-generation fencing](../figures_en/fig119_concept_gander_dual_brain.png)

**How to read Figure 119 in three steps**:

1. **Start with the left/right split**: The left green **Cerebellum (`Fast 1 s Loop`)** owns live audiovisual full-duplex interaction, backchannels, and `200 ms` barge-in yield, immediately reassuring the caller with `"Sure, checking now"`. The right purple **Cerebrum (`Slow Async Loop`)** runs `2–15 s` deep reasoning, flight APIs, and the `<100 ms` memory bypass without ever blocking the foreground loop.
2. **Inspect the center `TaskLedger` primitives and fence formula**: Across the top sit the three narrow primitives—`task_start` (create task $j$, bind epoch $r$), `task_send` (bump generation $g_j + 1$ on revision or fork a side-task), and **`task_resolve`** (cancel task, handle authorization approvals, or deliver clarifications)—directly above the red Eq. `(10-2)` admission rule.
3. **Trace the live rebooking timeline below**: At `t = 0 s`, `① Check Tue (r = 1)` launches $\to$ at `t = 1.2 s`, the caller interrupts with `② Change to Wed: gen g_j: 1 → 2` and spawns `③ Check Wed (r = 2)` $\to$ the late Tuesday callback is silently rejected at red `× r < g_j blocked`, while the fresh Wednesday result passes green `④ Allow Playback`. The bottom limit banner stresses that irreversible writes (charges, emails) still need auth gates, idempotency keys, and compensation.

**Failure Boundary**: Whenever an external tool triggers irreversible side effects (such as charging a payment gateway), generation fencing only stops stale results from being spoken aloud—it cannot roll back already committed external writes. All mutating actions still require permission gates and idempotency keys.

The table below summarizes official benchmarks for `Gander` (`arXiv:2609.08977`) across 2,052 full-duplex streaming utterances and multimodal suites (2026-09 release, full-duplex streaming inference, 2.7M-sample multi-stage post-training):

| Evaluation Axis | Benchmark & Sub-Metrics | Official Public Score | Engineering Interpretation |
|---|---|---|---|
| **Spoken Knowledge QA** | SpokenQA (LlamaQ / WebQ) | `75.60` / `59.30` | High factual retention under full-duplex constraints |
| **Spoken Instruction & Chat** | VoiceBench (AlpacaEval / SD-QA) | `3.96 / 5` · `46.84%` | Balances natural delivery with spoken instruction following |
| **Full-Duplex Turn & Barge-In** | Full-Duplex-Bench v3 (`arXiv:2604.04847`) | `100%` proper turn-taking · `8.0%` premature barge-in | Control-first decoding firmly stabilizes turn boundaries |
| **Tool-Assisted Task Execution** | Full-Duplex-Bench v3 | Tool F1 `0.759` · Arg Acc `0.503` · Pass@1 `0.400` | Executes chained tools inside hesitant live speech streams |
| **Continuous Audiovisual QA** | WorldSense / Daily-Omni | `49.62%` / `78.53%` | 1-second causal audiovisual units retain strong multimodal grounding |

---

<a name="sec-10-2"></a>

## 10.2 Real-Time Transport Protocols & End-to-End V2V Critical-Path Latency

Once system topology is selected, a user's first-second impression depends less on backbone parameter count than on **how voice packets traverse public networks or telephony trunks** and **how serial hop latencies amplify in the upper tail**.

<a name="sec-10-2-1"></a>

### 10.2.1 WebRTC (UDP) vs. WebSocket (TCP Head-of-Line Blocking) vs. SIP/PSTN

Continue escorting our café **"reschedule tomorrow's flight"** call—just as the traveler says "tomorrow at 10 AM," wireless jitter drops `20 ms` voice packet `#3` mid-flight. Real-time speech obeys the opposite transport contract from file downloads: file transfers happily pause seconds to guarantee byte-exact delivery, whereas live voice obeys "late equals lost"—an audio frame arriving `200 ms` late cannot be spliced into a syllable that already played, and waiting for it stalls every fresh frame queued behind it.

Before comparing stacks, decode WebRTC's five workhorse acronyms in three clauses: **ICE** directs NAT traversal by first sending **STUN** to discover the router's public address for a direct peer link, falling back to a **TURN** relay behind strict firewalls; **DTLS** negotiates session keys, **SRTP** encrypts voice frames, and an **SFU** forwards encrypted streams to the agent. Production voice agents split three transport stacks as follows:

| Transport Stack | Transport & Audio Codec | Traversal & Security | Loss & Jitter Behavior | Production Role |
|---|---|---|---|---|
| **WebRTC** | **UDP** + **Opus** (`6–510 kbps`, `20 ms` frames) | **ICE / STUN / TURN** + **SFU**; DTLS + SRTP; SCTP for JSON | Adaptive jitter buffer + **PLC**; drops late packets without stalling fresh frames; built-in browser AEC | Consumer "last mile" standard (browser/mobile $\leftrightarrow$ edge gateway) |
| **WebSocket** | **TCP** + PCM16 (`16/24 kHz`) or Base64 $\mu$-law | Standard HTTP upgrade + TLS; clears corporate firewalls | **TCP Head-of-Line (HoL) Blocking**: one lost packet freezes the whole queue until retransmit, causing stutter bursts | Stable datacenter **server-to-server** links or telephony bridges only |
| **SIP / PSTN** | SIP signaling + RTP media; **G.711** (`8 kHz`, 8-bit, `64 kbps`) | Carrier SIP trunk $\leftrightarrow$ SIP gateway; **RFC 4733 DTMF** | `300–3400 Hz` brick wall destroys fricatives; supports `SIP REFER` human transfers | Landline/mobile numbers, IVR replacement, and call centers |

Why does streaming café audio over WebSocket (TCP) collapse into audible freezes? The culprit is **low-bitrate RTO amplification**: voice emits only one small packet every `20 ms`, so after packet `#3` drops, the sender rarely gathers three duplicate ACKs quickly enough for Fast Retransmit and stalls for a conservative Retransmission Timeout (RTO, typically $\ge 200\ \mathrm{ms}$).

Trace a concrete `40 ms` one-way, `20 ms` frame, `200 ms` RTO timeline: dropping `#3` (`t = 60 ms`) delays it until `t = 300 ms` (`240 ms` latency), freezing **9 early-arriving healthy frames (`#4..#12`, `180 ms` of audio)** in kernel buffers, while double retries (`+400 ms` backoff) drive `P99 = 353.6 ms`. WebRTC UDP conceals `#3` locally at a fixed `40 + 40 = 80 ms`.

![Figure 149 Single-packet loss (#3 lost, 120 ms RTT) voice stream comparison: TCP head-of-line blocking vs. WebRTC UDP + Opus PLC](../figures_en/fig149_concept_webrtc_udp_vs_tcp_hol.png)

**How to read Figure 149 in three steps** (tracking the café's dropped `#3` voice packet):

1. **Inspect top panel `(a) WebSocket / TCP`**: `#1` and `#2` play cleanly, then `#3` drops! Even though `#4–#6` arrive on schedule, TCP holds them in the kernel to enforce strict byte order while waiting `120 ms RTT + detect` for retransmission—locking the speaker in a red **`160–300+ ms`** HoL silence stall before burst-releasing `#3–#6` as an audible stutter/glitch.
2. **Compare bottom panel `(b) WebRTC / UDP + Jitter Buffer + Opus PLC/DRED`**: Packet `#3` still vanishes, yet the decoder never waits—local `PLC` fills the gap smoothly in `20 ms`, allowing `#4–#8` to play on schedule with end-to-end latency pinned at **`~80 ms`** and zero stall cliff.
3. **Anchor the real-time law in the bottom banner**: Perfect audio `200 ms` late is useless. Standardize the client last mile on WebRTC UDP, and monitor corporate firewalls closely so ICE never silently degrades to **TURN over TCP** and resurrects HoL blocking.

Experiment `E10-04` quantifies both links at `40 ms` one-way delay (`80 ms` RTT), `20 ms` frames, and a `40 ms` jitter buffer: WebRTC (UDP) locks `P95` at **`80.0 ms`** under both `2%` and `5%` loss, whereas WebSocket (TCP) jumps to **`208.0 ms`** at `2%` loss and surges to **`248.0 ms`** (`3.10×` WebRTC, `P99 = 353.6 ms`) at `5%` loss, creating **`61` audible playout freezes** in 30 seconds.

#### Four Engineering Essentials for PSTN / SIP Telephony

Enterprise outbound and support agents must interoperate cleanly with the 60-year-old public telephone network across four protocol-level details:

1. **Phone ingress.** [Twilio Media Streams](https://www.twilio.com/docs/voice/media-streams/websocket-messages) delivers Base64-encoded 8 kHz $\mu$-law audio over WebSocket. Decode it at the bridge if the next stage needs PCM16. Bidirectional streams also require distinguishing sent audio from played audio (§10.3.2). LiveKit SIP brings a caller into a room. Budget trunking, transcoding and media streaming separately.
2. **Out-of-Band Keypresses (RFC 4733 DTMF)**: Always negotiate **RFC 4733** (superseding RFC 2833) out-of-band RTP telephone-event packets for credit card numbers, PINs, or ID digits rather than in-band Goertzel tone detection, which cellular codecs and packet loss corrupt readily. Route captured digits directly to secure validation APIs so sensitive credentials never touch recordings or LLM prompts.
3. **Answering Machine Detection (AMD) Latency–Accuracy Trade-Off**: Outbound dialers must distinguish live human pickups (`0.4–0.8 s` brief "Hello?" followed by silence) from voicemail greetings (`3–15 s` continuous speech ending in a beep). Waiting `2.5–4.0 s` makes humans hang up; speaking blindly at `800 ms` collides with voicemail prompts. Production dialers run **asynchronous streaming AMD**: uttering a crisp greeting near `600 ms` while a background classifier monitors continuous cadence and voicemail phrases, switching to message mode in this example after recognizing the voicemail greeting and hearing the beep.
4. **Cold vs. Warm Transfers (`SIP REFER`)**: A cold transfer fires `SIP REFER` immediately and drops the leg, leaving the human agent with zero context. A warm transfer places the caller on hold music, dials the human agent on a second SIP leg for a 5-second spoken handoff summary (or passes a ticket ID via custom SIP headers), and bridges both parties seamlessly via `SIP REFER` with `Replaces` or a Back-to-Back User Agent (B2BUA).

<a name="sec-10-2-2"></a>

### 10.2.2 V2V Critical-Path Decomposition & Right-Skewed Tail Amplification

Cross-linguistic conversation analysis (Stivers et al., 2009; Chapter 9) places modal human turn gaps near **200 ms**, while psycholinguistic evidence (Levinson, 2016) shows brain response planning exceeds `600 ms`—requiring anticipatory overlap. Voice agents exhibit three sharp thresholds: V2V below **500 ms** feels crisp; **500–800 ms** introduces noticeable lag; crossing **1,000–1,200 ms** convinces callers the line dropped, sparking "Hello?" double-talk collisions.

The table below budgets per-hop latency for a 2026 8-hop cascaded stack versus a 4-hop Native S2S stack (units in $\mathrm{ms}$):

| Critical-Path Hop | Cascaded Pipeline Operation | Typical Production Cascade | Optimized / Speculative Cascade | Native S2S Equivalent & Optimized Range |
|---|---|---|---|---|
| **1. Capture + AEC + Packetize** | Mic ADC, WebRTC AEC3, 20 ms Opus framing | `20–40` | `20` | Capture + uplink WebRTC: `30–50` (typical `50–80`) |
| **2. Network Uplink** | Client UDP to nearest edge SFU | `30–50` | `20–30` | (Merged into Hop 1) |
| **3. VAD + Semantic/Audio EOT** | Silence window + turn classifier (Smart-Turn v3 / LiveKit EOT / Flux) | `100–250` | `50–120` | Built-in model endpointing: `40–80` (typical `80–120`) |
| **4. Streaming ASR Finalization** | Trailing-word finalization (overlaps Hop 3 in unified Conversational Speech Recognition, CSR, like Flux) | `100–200` | `50–100` | — (raw audio input, no ASR hop) |
| **5. LLM First Token (TTFT)** | Prefill + first token (with prefix cache or preemptive overlap) | `150–250` | `80–150` | Native V2V first-audio TTFA: `100–180` (typical `150–250`) |
| **6. Clause Chunking Buffer** | Accumulate first 3–6 words or short clause before TTS | `40–80` | `20–40` | — (native streaming audio frames) |
| **7. Streaming TTS First Byte (TTFB)** | First synthesized audio frame (Cartesia Sonic / ElevenLabs Flash / Aura-2) | `100–150` | `50–90` | — |
| **8. Downlink + Jitter Buffer** | SFU $\to$ client UDP + adaptive jitter buffer + audio render | `40–80` | `30–50` | Downlink WebRTC + render: `30–50` (typical `40–70`) |
| **End-to-End V2V Total** | **User last phoneme $\to$ agent first audible phoneme** | **`510–850`** (non-overlapping sum `580–1100`) | **`270–480`** (non-overlapping sum `320–600`) | **`200–360`** (typical `320–520`) |

> These ranges allow overlap $\Delta_{\mathrm{ovl}}$ in Eq. (10-4). The [quickstart](00a_quickstart.md) uses a five-stage estimate of `1,150 ms`. With zero overlap, the eight hop medians in `E10-01` sum to `785.0 ms`. After simulating variation at each hop, `E10-02` gives an end-to-end P50 of `802.8 ms` and P95 of `927.6 ms`. [Appendix B](22_appendix-guide.md) uses a separate network and queue jitter scenario in `E22-10`.

During capacity reviews, teams often sum vendor-advertised medians, conclude they comfortably beat an `800 ms` SLA, and then suffer severe SLA breaches in production. Below we derive **serial right-skewed tail amplification** quantitatively (see Appendix C §23.5 for formal queueing and $p_{99}$ tail convergence bounds).

Single-hop network transit or GPU inference never follows a symmetric Gaussian bell curve: every hop pairs a hard physical floor (speed of light plus minimum GEMM time) with a heavy right tail (retries, GC pauses, or batch queues). While means and independent variances add linearly, the sum's PDF is the **$M$-fold convolution** $f_{L_1} * \cdots * f_{L_M}$, making quantiles non-linear.

A 2-hop discrete check breaks both `P95` and `P50`: let each independent hop take `1 ms` with probability $p$ and `100 ms` with $1-p$. At $p=0.95$, single-hop lower `P95` is `1 ms` ($\sum \mathrm{P95}_i = 2\ \mathrm{ms}$) yet true `P95 = 101 ms`; at $p=0.60$, $P(\text{both } 1)=0.36 < 0.50$, breaking medians too (`101 ms` vs. $\sum \mathrm{P50}_i = 2\ \mathrm{ms}$).


Consider a 2-hop independent pipeline where each hop follows a shifted log-normal distribution $L_i = f_i + m_i \exp(Z_i)$ with $Z_i \sim \mathcal{N}(0, \sigma_i^2)$, deterministic floor $f_i$, and excess median $m_i$. Set $f_1=f_2=50\ \mathrm{ms}$, $m_1=m_2=100\ \mathrm{ms}$, and $\sigma_1=\sigma_2=0.5$:

- **Naive sum of medians**: $\mathrm{P50}(L_1) + \mathrm{P50}(L_2) = 150 + 150 = \mathbf{300.0\ \mathrm{ms}}$.
- **True mean & standard deviation**: Single-hop mean is $50 + 100\,e^{0.125} \approx 163.31\ \mathrm{ms}$, putting the 2-hop mean at **$326.63\ \mathrm{ms}$** (`+26.63 ms` above summed medians). Single-hop standard deviation is $\sqrt{100^2(e^{0.25}-1)e^{0.25}} \approx 60.39\ \mathrm{ms}$, so independent addition gives total standard deviation $\sqrt{2}\times 60.39 \approx 85.40\ \mathrm{ms}$, pushing `P95` past `480 ms` (`>1.6×` the naive sum).


Why does the mean systematically exceed the median for shifted log-normal hops $L_i = f_i + m_i \exp(Z_i)$ ($Z_i \sim \mathcal{N}(0, \sigma_i^2)$)? By **Jensen's inequality** for convex functions, the exponential stretches positive delays far more than it compresses speedups—for instance, $e^{+1} = 2.72$ and $e^{-1} = 0.37$ average to `1.54`, well above the midpoint `1.0`.

Formally, completing the square gives the moment-generating identity $\mathbb{E}[\exp(k Z_i)] = \exp(k^2 \sigma_i^2 / 2)$, yielding exact per-hop median, mean, and variance:

$$\begin{aligned}
\mathrm{P50}_i &= f_i + m_i, \\
\mu_i &= \mathbb{E}[L_i] = f_i + m_i \exp\!\left(\frac{\sigma_i^2}{2}\right), \\
\operatorname{Var}(L_i) &= m_i^2 \left(\exp(\sigma_i^2) - 1\right)\exp(\sigma_i^2).
\end{aligned} \tag{10-3}$$

Let the fixed overlap satisfy $0\le\Delta_{\mathrm{ovl}}\le\sum_i f_i$. Add one shared congestion delay $S_{\mathrm{corr}}$ independent of the hops, equal to $\delta_s\ge0$ with probability $p_s$ and zero otherwise. Then $L_{\mathrm{V2V}}=\sum_i L_i-\Delta_{\mathrm{ovl}}+S_{\mathrm{corr}}$ needs no clipping at zero. For independent hops the second line gives only the variance of their sum. Add $p_s(1-p_s)\delta_s^2$ for the variance of total latency.

$$\begin{aligned}
\mathbb{E}[L_{\mathrm{V2V}}] &= \sum_{i=1}^{M}\left[f_i + m_i \exp\!\left(\frac{\sigma_i^2}{2}\right)\right] - \Delta_{\mathrm{ovl}} + p_s \delta_s, \\
\operatorname{Var}\!\left(\sum_{i=1}^{M} L_i\right) &= \sum_{i=1}^{M} m_i^2 \left(\exp(\sigma_i^2) - 1\right)\exp(\sigma_i^2).
\end{aligned} \tag{10-4}$$

Moreover, if each independent hop breaches its own `P95` tail with probability $\alpha = 0.05$, the probability that at least one hop in an $M$-hop chain suffers a tail spike grows rapidly with $M$:

$$P(\text{at least one tail hop}) = 1 - (1 - \alpha)^M \tag{10-5}$$

**Degenerate-limit check**: Without an additional congestion shock, letting $\sigma_i \to 0$ forces $\exp(\sigma_i^2/2)\to 1$ and variance to zero, collapsing Eq. `(10-4)` identically to deterministic $\mathrm{P50} = \mathrm{P95} = \mathrm{P99} = \sum_i(f_i+m_i)-\Delta_{\mathrm{ovl}}$. Inspecting hop count in Eq. `(10-5)` exposes why topology matters: an $M=8$ cascade incurs a $1 - 0.95^8 = \mathbf{33.66\%}$ chance of hitting a tail hop on any turn, versus only $1 - 0.95^4 = \mathbf{18.55\%}$ for a 4-hop Native S2S stack.

In experiment `E10-02` (6,000 Monte Carlo trials with seed 1002), the 8-hop closed-form mean (`810.0 ms`) matches simulation (`809.5 ms`), and **both** $\sum\mathrm{P50}_i$ and $\sum\mathrm{P95}_i$ fail: $\sum\mathrm{P50}_i(785.0) < \mathrm{P50}(802.8) < \mathbb{E}(810.0) < \mathrm{P95}(927.6) < \sum\mathrm{P95}_i(\mathbf{1{,}090.6\ \mathrm{ms}})$. Summing `P95`s overestimates independent queues because all 8 independent hops simultaneously exceeding their own `P95` has probability $0.05^8 \approx 3.9\times 10^{-11}$ (comonotonicity is sufficient for quantiles to add):

- **Typical 8-hop cascade**: `P50 = 802.8 ms`, `P95 = 927.6 ms` (**`1.182×`** summed medians), `P99 = 995.8 ms`, with `800 ms` SLA pass rate at **`48.25%`**. Variance-share attribution $s_m^{\mathrm{var}} = \operatorname{Var}(L_m)/\operatorname{Var}(L_{\mathrm{V2V}})$ shows `llm_ttft` alone drives **`47.1%`** of total variance (vs. `asr_finalize` `19.2%`, `vad_semantic_eot` `16.7%`, `tts_ttfb` `12.3%`).
- **Optimized 7-hop cascade**: Unified CSR plus speculative prefill pulls `P95` down to **`421.4 ms`**.
- **4-hop Native S2S**: `P50 = 297.8 ms`, `P95 = 343.9 ms`, achieving **`100.0%`** pass rate against the `500 ms` fluent line.


![Figure 50 End-to-end V2V latency waterfalls and quantile tail amplification across cascaded, speculative, and native S2S pipelines](../figures_en/fig50_ch10_v2v_latency_waterfall.png)

**How to read Figure 50 in three steps**:

1. **Start with panel `(a)`'s three illustrative budgets (`← Lower latency`, segments sum exactly to totals)**: `Legacy Cascade` groups the 8 table hops (`30+40+160+135+190+55+120+55`) as `1+2, 3, 4, 5+6, 7+8` into five bars totaling **`785 ms`** (`70+160+135+245+175`), far past the `200 ms` human line; `Opt. Cascade` drops to **`370 ms`** (`45+90+125+110`); `Native S2S` hits **`295 ms`** (`45+60+150+40`; `Gander` uses `1 s` units and is excluded).
2. **Next inspect panel `(b)`'s 6,000-trial Monte Carlo distributions and three dashed `p95` verticals**: Although `Legacy Cascade` has a `785 ms` median sum, right skew drives its simulated `p50` to `803 ms`, **`p95` to `928 ms`**, and `p99` (`996 ms`) right up against the black **`1000 ms Interaction Lag Line`**. Meanwhile, `Opt. Cascade p95 = 421 ms` and `Native S2S p95 = 344 ms` fall in the left half.
3. **Focus on the highest-leverage lever**: Eliminating serial hop count $M$ (removing inter-module serialization) and tightening per-hop variance $\sigma_i$ delivers far larger user-facing gains than shaving `10 ms` off one hop's median.

> **Failure boundary.** For correlated hops, add $2\sum_{i<j}\operatorname{Cov}(L_i,L_j)$ to the right side of the second line of Eq. (10-4). Positive covariance increases variance. Assess P99 using the joint distribution or end-to-end samples. If subtracting overlap requires clipping at zero, the first line no longer gives the mean directly.

<a name="sec-10-2-3"></a>

### 10.2.3 Speculative Pre-Generation (`EagerEndOfTurn`) & Adaptive Clause Chunking

Without sacrificing cascaded text control, production stacks reclaim `250–400 ms` from the critical path via two temporal-overlap techniques. Equation `(10-6)` below serves as the book's sole derivation for `EagerEndOfTurn` speculative pre-generation (see [Chapter 9 §9.2.2](09_full-duplex-dialogue.md#sec-9-2-2) and `E09-04` for EOT trigger calibration):

1. **Preemptive / Speculative Generation**: Pioneered by Deepgram Flux's `EagerEndOfTurn` and LiveKit Agents pre-generation, the orchestrator kicks off LLM prefill and first-token decoding $T_{\mathrm{lead}}$ early upon detecting high semantic completion rather than waiting for full silence expiry. If the user resumes speaking (`TurnResumed`) with false-alarm rate $p_{\mathrm{res}}$ and each discarded speculation costs fraction $r_{\mathrm{spec}}$ of a normal turn, expected latency savings and compute multiplier follow:

    $$\Delta L_{\mathrm{eager}} = (1 - p_{\mathrm{res}})\min\!\left(T_{\mathrm{lead}},\, L_{\mathrm{TTFT}}\right), \qquad \kappa_{\mathrm{comp}} = 1 + p_{\mathrm{res}}\, r_{\mathrm{spec}} \tag{10-6}$$

    In experiment `E10-03` (`680 ms` baseline, `190 ms` TTFT, $T_{\mathrm{lead}} = 160\ \mathrm{ms}$, $r_{\mathrm{spec}} = 0.65$), a `10%` false-resume rate spends just **`6.5%`** extra text-LLM compute ($\kappa_{\mathrm{comp}}=1.065$) to shave **`144.0 ms`** off end-to-end V2V.

    Even at a `25%` false-resume rate, net savings remain `120.0 ms` (`1.1625×` compute). Because text LLMs represent under `2%` of cascaded call cost, trading tiny text compute for wall-clock latency is remarkably profitable.

2. **Adaptive First-Clause Chunking & Stateful TTS Continuation**: Streaming LLMs emit token by token; feeding 1–2 word fragments to TTS ruins prosody, while waiting for a full 14-word sentence wastes hundreds of milliseconds. Production pipelines execute three steps: first sanitize upstream text (stripping Markdown while protecting `$4.50` and `Dr. Smith`, Chapter 5); second apply **short first chunk + full subsequent clauses**—dispatching the first $N_1$ words (e.g., 4 words or first comma) immediately so its acoustic playback window $T_{\mathrm{play},1} = N_1 / r_{\mathrm{spk}}$ hides generation and synthesis of the remainder:

$$\Delta L_{\mathrm{chunk}} = \frac{N_{\mathrm{sent}} - N_1}{r_{\mathrm{LLM}}}, \qquad T_{\mathrm{ready},2} \le \frac{N_1}{r_{\mathrm{spk}}} \tag{10-7}$$

Relative to chunk 1 playout start, chunk 2 readiness is $T_{\mathrm{ready},2} = (N_{\mathrm{sent}} - N_1)(1/r_{\mathrm{LLM}} + \mathrm{RTF}/r_{\mathrm{spk}})$, since matching TTS `TTFB` offsets cancel between chunks. In `E10-03` ($r_{\mathrm{LLM}} = 35\ \mathrm{words/s}$, `100 ms` TTFB, $r_{\mathrm{spk}} = 2.6\ \mathrm{words/s}$), flushing the opening 4 words cuts first-audio delay from **`500.0 ms`** to **`214.3 ms`** (**`285.7 ms`** saved), while its `1.54 s` playback window comfortably hides the `862.6 ms` needed to prepare the rest.

Finally, stateful TTS APIs preserve smooth intonation across chunk boundaries—for instance Cartesia carries SSM prosodic hidden states via persistent `context_id` and `continue: true`, while ElevenLabs tunes speed versus prosodic lookahead via `chunk_length_schedule`.

<a name="sec-10-2-4"></a>

### 10.2.4 Opus Packet Loss Concealment (PLC) & PSTN/HFP Narrowband Spectral Destruction

Once audio leaves the datacenter over wireless or telephone networks, two physical distortions severely degrade downstream ASR and vocal-affect recognition: **burst packet-loss gaps** and **narrowband `3.4 kHz` truncation with 8-bit companding**.

#### 1. Opus 20 ms Frame Loss & Autocorrelation-Gated Causal PLC

At `16 kHz`, each `20 ms` Opus packet spans $L_f = 320$ samples. When burst loss strikes, naive zero-fill creates sharp amplitude cliffs at frame edges, injecting loud broadband clicks and spectral holes. Causal **Packet Loss Concealment (PLC)** exploits short-term speech quasi-periodicity by computing normalized autocorrelation over the preceding received history to estimate pitch lag $\hat{T}_0$ and periodicity $\rho_{\max}$:

$$\rho(l) = \frac{\sum_{n} \tilde{x}[n]\,\tilde{x}[n+l]}{\sqrt{\sum_n \tilde{x}[n]^2 \sum_n \tilde{x}[n+l]^2}}, \qquad \hat{y}_{\mathrm{PLC}}[n] = \begin{cases}
\gamma^{c-1}\left(1 - \beta_{\mathrm{plc}} \frac{n}{L_f}\right) x_{\mathrm{hist}}[n \bmod \hat{T}_0], & \rho_{\max} \ge \rho_{\mathrm{th}}, \\
\gamma_{\mathrm{uv}}^{c-1}\, x_{\mathrm{hist}}[-1]\, e^{-\alpha_{\mathrm{uv}} n / L_f}, & \rho_{\max} < \rho_{\mathrm{th}}.
\end{cases} \tag{10-8}$$

Here $l$ searches integer lags over $l \in [50, 160]$ samples within the `20 ms` (`320`-sample) `16 kHz` window (limiting $f_0 \ge 100\ \mathrm{Hz}$), $x_{\mathrm{hist}}[n \bmod \hat{T}_0]$ indexes the **final $\hat{T}_0$-sample pitch cycle** rather than frame start, and $c \ge 1$ counts consecutive lost frames. Voiced damping uses $\gamma = 0.80,\ \beta_{\mathrm{plc}} = 0.20$ and unvoiced damping uses $\gamma_{\mathrm{uv}} = 0.50,\ \alpha_{\mathrm{uv}} = 8.0$ with edge cross-fades; as $c \to \infty$, $0.80^{c-1} \to 0$ ensures graceful muting.

In experiment `E10-05` (`2.56 s` / 128 frames, 6 burst-lost frames $\approx 5\%$), causal linear PLC raises SNR from `13.50 dB` to `14.50 dB` (`+1.00 dB`), reduces Log-Spectral Distance (LSD with `-60 dB` floor) from `0.79 dB` to **`0.46 dB`**, and slashes boundary click MSE by **`75.46%`** (on the companion 6-clip WAV set, SNR jumps **`+3.816 dB`** and clicks drop **`92.70%`**). Modern WebRTC goes further with **Opus DRED (Deep Redundancy neural PLC)**, piggybacking ultra-low-bitrate neural acoustic features inside subsequent packets to hold speech clear even across `10%` burst loss.

The WAV mask selects six frames including three silent frames. Zero-fill changes three PCM frames. Click MSE falls 92.70% over all ten adjacent edges and about 92.7% over the five adjacent to changed frames. The exercise uses a separate probe.

#### 2. PSTN G.711 $\mu$-law Companding & the 3.4 kHz Fricative Brick Wall

PSTN telephony applies two cascading degradations: bandpass filtering to `300–3400 Hz` at `8 kHz`, followed by **ITU-T G.711 $\mu$-law** ($\mu = 255$) logarithmic companding into 8-bit codewords (`64 kbps`):

$$F(x) = \operatorname{sgn}(x)\frac{\ln(1 + \mu |x|)}{\ln(1 + \mu)}, \qquad \hat{x} = F^{-1}(Q_8[F(x)]) = \operatorname{sgn}(\hat{y})\frac{(1 + \mu)^{|\hat{y}|} - 1}{\mu} \tag{10-9}$$

Here $Q_8[\cdot]$ is symmetric mid-tread 8-bit uniform quantization mapping $0 \mapsto 0$ to prevent DC bias. For a quiet consonant $x = 0.025$ (`-32 dBFS`), $F(0.025) \approx \mathbf{0.360}$ expands $[0, 0.025]$ by `14.4×`. Differentiating yields local slope $F'(x) = \mu / \big((1+\mu|x|)\ln(1+\mu)\big)$, giving $F'(0) \approx 45.99$ (`~46×` finer steps near silence, $\approx +5.5$ effective bits) versus $F'(1) \approx 0.180$ (`5.6×` coarser at full scale).

This slope profile explains `E10-07`'s asymmetric SQNR: trading `-4.64 dB` at loud `-6 dBFS` lifts quiet `-32 dBFS` consonants from `18.74 dB` (linear 8-bit) to **`36.23 dB`**—a **`+17.48 dB`** gain. Applying L'Hôpital's rule as $\mu \to 0^+$ recovers linear PCM $F(x) = x$ exactly.

Companding rescues dynamic range, yet nothing can undo the **`3400 Hz` Nyquist brick wall**. Core acoustic energy distinguishing voiceless fricatives `/s/`, `/f/`, `/θ/`, and `/ʃ/`—along with vocal brightness and tension cues—resides in **`4.0–8.0 kHz`**.

`E10-06` injects 4.5–6.6 kHz fricatives into a 16 kHz synthetic signal. The probe measures the energy share in 3.8–7.6 kHz, initially `18.86%`. An ideal 7 kHz low-pass retains about `100.0%` of that share. At 3.4 kHz the retention rounds to `0.0%`. A numerical floor of one trillionth on the energy share gives `-112.76 dB`. Real phone and headset responses require separate measurements.

This exact physical cutoff explains why phone agents constantly confuse `"F"` with `"S"`, `"fifteen"` with `"sixteen"`, and `"fifty"` with `"sixty"`. Production telephony stacks must deploy `8 kHz` telephone-adapted ASR, enforce read-back confirmation on spelled codes, and negotiate wideband **G.722 / AMR-WB / Opus** whenever carrier trunks allow HD Voice.

![Figure 51 Comparison of 20 ms packet-loss PLC repair, Bluetooth HFP, and PSTN 3.4 kHz narrowband fricative spectral loss](../figures_en/fig51_ch10_plc_hfp_spectrum_loss.png)

**How to read Figure 51 in three steps**:

1. **First solve panel `(a)`'s counterintuitive `0%`-loss gap (`↑ Higher PESQ = clearer`)**: Why does red-triangle `No PLC silence fill` start slightly above green-circle `Opus DRED` (`4.40` vs. `4.25`) at `0%` loss? As the inset box notes, at `0%` loss silence fill sits on the **uncompressed raw PCM baseline**, whereas Opus DRED reflects the **lossy Opus baseline**. Once traffic enters the shaded **`1%–5%` Typical Mobile Weak-Net Loss Zone**, silence fill plunges below the `PESQ = 3.0` intelligibility line at `5%`, classic frame-copy/LPC fails near `15%`, and only **Opus DRED / Neural PLC** reaches `3.25` at `20%` loss in this simulation.
2. **Band power in panel (b).** The pink band covers only 4.5–6.6 kHz. The illustrative wideband and mSBC responses preserve this band. The PSTN and CVSD curves attenuate frequencies above 3.4 kHz, giving a band-power change of `-95 dB`. The plotted response, integration band and numerical floor differ from those in `E10-06`.
3. **Apply the triage rule**: Opus DRED heals packet loss in software, whereas high-frequency fricatives destroyed by a `3.4 kHz` brick wall can never be recovered by upsampling—prevent loss at the source with telephony-tuned ASR or wideband codec negotiation.

---

<a name="sec-10-3"></a>

## 10.3 Async Tool Calling, Interruption Rollback & Client Audio Traps

Back on our live **"reschedule tomorrow's flight to 10 AM"** call—once voice packets survive café Wi-Fi, three subtle failure modes account for most "flaky, hard-to-reproduce" voice outages: **blocking flight-query dead air**, **post-barge-in phantom history drift**, and **Bluetooth degradation plus browser echo self-triggering**.

<a name="sec-10-3-1"></a>

### 10.3.1 Non-Blocking Async Tools, Two-Tier Fillers & Three-Zone PII Redaction

Waiting `2.5 s` for a flight database query feels harmless in text chat; on a phone call, `2.5 s` of silence feels like a dropped line. Placing **"search tomorrow's 10 AM flights"** on a 4-second live timeline shows how non-blocking tools and two-tier fillers eliminate dead air:

> `t = 0 ms` fires async `search_flight("tomorrow 10 AM")` $\to$ `t = 350 ms` speaks a Tier-1 filler ("Sure, checking tomorrow's 10 AM flights") $\to$ `t = 2.0 s` if still pending, plays a Tier-2 heartbeat ("Just a moment, verifying open seats") $\to$ `t = 2.6 s` API returns tagged `WHEN_IDLE`, letting the reassurance finish naturally before announcing available fares!

The example combines two ways to keep the conversation going. Its scheduler accepts one result per unique `call_id`. After a barge-in clears the queue, a retry cannot put a discarded announcement back.

1. **Native Non-Blocking Tool Scheduling (`NON_BLOCKING`)**: Supported by `gemini-3.8/4-live`, Amazon **`Nova 2.5 Sonic`** (via AWS Strands Bidi Agents), and NemotronLabs VoiceChat, tool calls run asynchronously without freezing dialogue. On the Gemini Live API, **standard fast mode** and **extended-thinking mode** enforce distinct contracts across synchronous/asynchronous tool declarations, response scheduling, and lifecycle signals (table below); in standard non-blocking mode where response scheduling is enabled, each `FunctionResponse` attaches one of three directives:
   - **`INTERRUPT`**: Highest priority—cuts off current agent speech immediately for urgent updates (e.g., fraud freeze alerts).
   - **`WHEN_IDLE`**: Standard business results—queues while speaking and delivers smoothly once the current sentence lands.
   - **`SILENT`**: Merges silently into background context for later turns without disturbing audio (e.g., logging CRM notes).
2. **Two-Tier Filler Orchestration**: Tier 1 lets the model emit a contextual bridge in the same turn it invokes the tool (e.g., "Let me check Tuesday flights to Shanghai for you") while prompt constraints forbid fabricating results ahead of time. Tier 2 adds a framework watchdog timer: if an in-flight call exceeds `1.5–2.5 s`, the orchestrator plays a gentle holding prompt or subtle audio cue while keeping barge-in active so callers can cancel or refine constraints anytime. Experiment `E10-10` verifies all three scheduling modes and the timeout filler state machine.

| Gemini Live Operating Mode | Endpoint & `thinking_level` | Tool Declaration (`BLOCKING` vs. `NON_BLOCKING`) | `FunctionResponse` Scheduling & Turn Signal |
|---|---|---|---|
| **Standard / Fast Default Mode** | `gemini-3.8-live`; `gemini-4-live` (omitted or `MINIMAL`) | Supports both `NON_BLOCKING` (default) and synchronous `BLOCKING` | Supports `INTERRUPT` / `WHEN_IDLE` / `SILENT`; closes turn on `turnComplete: true` |
| **Extended / Deeper Thinking Mode** | `gemini-3.8-live-extended-thinking`; `gemini-4-live` (`LOW`/`MEDIUM`/`HIGH`) | **`NON_BLOCKING` only** (`BLOCKING` raises an API error) | **Disables 3-tier response scheduling** (model streams updates and integrates autonomously); track `server_content.interaction_status` (`IN_PROGRESS` / `IDLE`) |

#### Model Context Protocol (MCP) for Voice Agents

As voice agents integrate with dozens of CRMs, ticketing backends, and knowledge bases, maintaining bespoke vendor JSON wrappers breaks down rapidly. The open **Model Context Protocol (MCP)** (`modelcontextprotocol/python-sdk`, MIT) standardizes JSON-RPC tool and resource discovery across all three major 2026 voice stacks:

- **OpenAI Realtime Remote MCP & xAI Grok Voice**: Attaches remote MCP servers directly via `session.update`, managing tool discovery (`mcp_list_tools.in_progress` / `completed`) and execution server-side so client apps never expose backend secrets.
- **LiveKit Agents Native MCP**: Wires external MCP servers directly into `AgentSession`, injecting discovered tool schemas automatically while preserving native barge-in flush invariants.
- **Pipecat (`pipecat-ai-mcp-server` / Streamable HTTP)**: Connects asynchronous Streamable HTTP MCP clients seamlessly to prioritized frame pipelines and `InterruptionFrame` cancellation.

Voice MCP integration obeys three hard timing rules: complete tool-list handshakes during call setup rather than turn 1; run slow MCP calls asynchronously with a `~350 ms` filler and `~3.0 s` spoken heartbeat; and pair callbacks with generation fencing on barge-in. For a copy-paste runnable WebRTC + `Smart-Turn v3` + Remote MCP + `GenerationFence` build, see [HB-07 Workshop 1](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md).

Regulated finance, healthcare, and government deployments also deploy **three-zone real-time PII redaction**: ① **Inline streaming redaction** (streaming ASR + fast NER masks card/ID numbers before text enters main dialogue history); ② **Isolated auth context** (RFC 4733 DTMF digits or spoken OTPs route directly to validation backends, never touching LLM prompts); ③ **Async archive scrubbing** (an offline pass mutes or beeps sensitive time spans in stored recordings and analytics logs).

<a name="sec-10-3-2"></a>

### 10.3.2 Interruption Context Rollback: Eliminating "Phantom Context"

One of the sneakiest production voice bugs is **Context Drift (or Phantom Transcript)**. Its root cause is simple physics: modern streaming TTS and native S2S synthesize far faster than real-time playback (typical $\mathrm{RTF} \approx 0.10\text{–}0.20$).

Suppose an agent prepares an $8.0\ \mathrm{s}$, 24-word reply ending with a 6-digit confirmation code. TTS finishes synthesizing the entire clip in $T_{\mathrm{wall}} = 0.15 \times 8.0 = 1.2\ \mathrm{s}$, pushes all audio into the client or telephony playout buffer, and writes all 24 words into LLM history.

If the caller interrupts at $t_{\mathrm{play}} = 2.15\ \mathrm{s}$, the remaining $5.85\ \mathrm{s}$ of buffered audio is flushed—the caller never heard the last 18 words or confirmation code. Without history rollback, the agent will insist on the next turn, "As I just gave you in your confirmation code...", baffling the caller.

Given word-level playback timestamps $\{(w_m, t_m^{\mathrm{start}}, t_m^{\mathrm{end}})\}_{m=1}^{M}$ and client-measured played duration $t_{\mathrm{play}}$ at barge-in, production stacks execute **heard-prefix rollback** at two granularities:

$$\begin{aligned}
\mathcal{H}_{\mathrm{ms}}(t_{\mathrm{play}}) &= \left\{\, m \;\middle|\; \frac{\max\!\left(0,\,\min(t_{\mathrm{play}}, t_m^{\mathrm{end}}) - t_m^{\mathrm{start}}\right)}{t_m^{\mathrm{end}} - t_m^{\mathrm{start}}} \ge \theta_{\mathrm{cov}} \,\right\}, \\
\mathcal{H}_{\mathrm{mark}}(t_{\mathrm{play}}) &= \left\{\, m \;\middle|\; \max_{k:\,\mathrm{mark}(k)=\mathrm{mark}(m)} t_k^{\mathrm{end}} \le t_{\mathrm{play}} \,\right\}.
\end{aligned} \tag{10-10}$$

Here $\theta_{\mathrm{cov}} \approx 0.5$ sets audible word coverage—at $\theta_{\mathrm{cov}} = 0.5$, the first line of Eq. `(10-10)` is algebraically identical to Chapter 9 `E09-08`'s word-midpoint rule $\frac{1}{2}(t_m^{\mathrm{start}} + t_m^{\mathrm{end}}) \le t_{\mathrm{play}}$ (with $t_{\mathrm{play}} = t_{\mathrm{barge}} + t_{\mathrm{flush}}$). On `E10-09` (`333.3 ms`/word, $t_{\mathrm{play}} = 2{,}150.0\ \mathrm{ms}$), word 6 `[1666.5, 1999.8]` stays while word 7 (`45.1% < 50%`) and the trailing 17 words are pruned cleanly.

These two rollback granularities map directly onto two industry protocols:

- **Truncation by playback time.** With [OpenAI Realtime](https://developers.openai.com/api/docs/guides/realtime-conversations) over WebSocket, stop playback and send `conversation.item.truncate` with `audio_end_ms` set to the duration played for that item. The server removes transcript information for unplayed audio but does not return a precisely aligned text prefix. WebRTC and SIP use server-managed output buffers. Keep separate word timestamps if the application must retain whole words.
- **Chunk acknowledgments.** With [Twilio Media Streams](https://www.twilio.com/docs/voice/media-streams/websocket-messages), follow each audio chunk with a unique `mark`. At interruption, record the contiguous prefix already acknowledged as played before sending `clear`. Twilio also returns pending marks when it empties the buffer. Counting every later acknowledgment as playback can overstate the prefix in Eq. `(10-10)`.

The **Barge-In TTS Waste** ratio measures discarded characters per character heard. If the listener heard zero characters, keep the counts and report the ratio as undefined (`null` in JSON). Otherwise use

$$\eta_{\mathrm{waste}} = \frac{C_{\mathrm{synth}} - C_{\mathrm{heard}}}{C_{\mathrm{heard}}} \tag{10-11}$$

where $C_{\mathrm{synth}}$ is billed synthesized characters and $C_{\mathrm{heard}}$ is heard characters. At wall time $t_{\mathrm{play}}$, unthrottled TTS has already synthesized $T_{\mathrm{synth}} = \min(T_{\mathrm{gen}}, t_{\mathrm{play}}/\mathrm{RTF})$, leaving buffer $T_{\mathrm{buf}} = T_{\mathrm{synth}} - t_{\mathrm{play}}$ and approximate waste $\eta_{\mathrm{waste}} \approx T_{\mathrm{buf}}/t_{\mathrm{play}} \le 1/\mathrm{RTF} - 1$. In the degenerate limits, $\mathrm{RTF}\to 1$ or a prefetch cap $T_{\mathrm{prefetch}}$ bounds $\eta_{\mathrm{waste}} \le T_{\mathrm{prefetch}}/t_{\mathrm{play}}$, while $\theta_{\mathrm{cov}}\to 1$ retains only completed words.

In `E10-09`, synthesizing `7999.2 ms` of speech takes `1199.9 ms`. At `2150.0 ms` of playback, `5849.2 ms` remain buffered. The word-coverage rule retains 6 words and the chunk rule retains 4. Writing all 24 words would leave `75.0%` below the word-coverage threshold. The simulated character waste ratio is `223.53%`. Check actual history writes separately. For **Self-Listening** (`arXiv:2609.05592`), see [Chapter 9 §9.2.3](09_full-duplex-dialogue.md#sec-9-2-3).

> **Section Failure Boundary**: When a TTS API lacks word-level timestamps and relies on character-proportional interpolation, speaking-rate skew and clause pauses shift confirmation-code timestamps by `150–300 ms`, causing critical digits to be falsely kept or dropped.

![Figure 120 Post-interruption millisecond context rollback state machine and phantom-token removal pipeline](../figures_en/fig120_concept_bargein_rollback_state.png)

**How to read Figure 120 in three steps** (bridging `§10.3.2` rollback into `§10.3.3` browser AEC):

1. **Start with top panel `(a)` truncating "phantom tokens" strictly at played clock `T_play`**: Because `RTF < 1`, TTS pre-synthesizes the full `T_gen = 4.0 s` reply early. When our traveler cuts in at **`T_play = 1600 ms`**, green `0–1600 ms` is genuinely heard while dashed red `1600–4000 ms` consists of unplayed buffered "phantom tokens"—with exact unplayed share **`(T_gen - T_play)/T_gen = (4.0 - 1.6)/4.0 = 60%`**. Walking the four-step loop—`① Detect Barge-in (Read clock T_play)` $\to$ `② Flush Audio Buffer (WebRTC stop / Twilio clear)` $\to$ `③ Truncate at T_play (item.truncate(1600 ms))` $\to$ `④ Reset KV & Resume (Keep only played 1.6 s)`—prevents the model from falsely assuming it finished speaking.
2. **Next inspect bottom panel `(b)` previewing `Chromium Bug 687574`**: The red `Wrong Wiring` sends `AudioWorklet` straight to `audioContext.destination`, blinding WebRTC AEC (`ERLE ≈ 0 dB`) so speaker echo leaks into the mic and drives infinite self-barge-in. The green `Mitigation / Fix` routes output through `MediaStreamAudioDestinationNode` into an unmuted HTML `<audio>` tag to feed the AEC reference bus (`ERLE ≥ 25 dB`).
3. **Separate the two boundaries**: Panel `(a)` fixes logical hallucination ("misremembering what it actually spoke"), while panel `(b)` fixes acoustic hallucination ("hearing its own speaker echo")—production systems need both.

<a name="sec-10-3-3"></a>

### 10.3.3 Production Client Audio Traps: WebAudio, Chromium Bug 687574, Bluetooth & Mobile

At least half of all production tickets reporting "the AI interrupts itself," "recognition accuracy drops in half on headphones," or "mobile audio crackles" originate not in cloud models, but inside client browser or OS audio stacks.

#### 1. WebAudio `AudioWorklet` & Lock-Free Ring Buffers

Newcomers to browser voice engineering should first grasp **why web audio splits across three threads**: the **UI main thread** paints layouts and runs garbage collection that would glitch waveforms; a **Web Worker** handles network sockets and heavy resampling; and the **AudioWorklet thread** is an OS-priority real-time audio lane delivering samples every `2.67 ms` without ever blocking on locks—requiring a lock-free `SharedArrayBuffer` ring buffer unlocked by `COOP / COEP` headers.

With that three-thread split clear, browser raw-audio streaming comes down to four engineering hurdles:

- **Retire main-thread `ScriptProcessorNode`**: This deprecated API executes on the browser UI thread, where layout recalculations or garbage collection starve audio callbacks and create clicks. Migrate to **`AudioWorkletProcessor`** on a dedicated real-time audio thread processing fixed **128-sample render quanta** (`~2.67 ms` at `48 kHz`) with zero heap allocations inside `process()`.
- **Eliminate `postMessage()` jitter**: Passing 128-sample slices across threads triggers constant allocation and event-loop jitter. Place a lock-free single-producer single-consumer (SPSC) ring buffer backed by **`SharedArrayBuffer` + `Atomics`** between the network Web Worker and `AudioWorkletProcessor`, serving pages with `COOP: same-origin` and `COEP: require-corp` cross-origin isolation headers.
- **Anti-aliased `48 kHz` $\leftrightarrow$ `16/24 kHz` resampling**: Browsers typically lock `AudioContext` at `48 kHz` (`44.1 kHz` on some Bluetooth/desktop rigs), whereas models expect mono `16/24 kHz`. Naive 3:1 decimation folds `8–24 kHz` noise straight into the voice band; run low-pass anti-aliasing plus polyphase or Sinc resampling inside the Web Worker rather than blocking the audio thread.
- **Autoplay deadlock**: Browsers suspend `AudioContext` instances created outside user gestures. On iOS Safari and WKWebView, failing to invoke `await audioCtx.resume()` synchronously inside the "Start Call" tap handler leaves the graph silently suspended outputting zeros.

#### 2. Chromium Bug 687574 & NLMS AEC Cold-Start Transients

On speakerphones or laptops, even `5%` agent audio leaking back into the microphone trips VAD as user speech and sparks a **"self-interruption loop."**

- **Chromium Bug 687574 (WebAudio bypassing browser AEC reference)**: Even with `getUserMedia({ audio: { echoCancellation: true } })` enabled, playing TTS directly through `AudioWorklet` to `audioContext.destination` hides the playback stream completely from Chromium's built-in `libwebrtc` AEC3, starving the canceller of its reference signal. Two verified production fixes exist: prefer playing downlink audio through a native **WebRTC `RTCPeerConnection`** track; if staying inside WebAudio, route output to a **`MediaStreamAudioDestinationNode`** attached to a hidden yet **unmuted (`muted = false`)** `<audio>` element (setting `muted = true` lets Chromium optimize away the sink, breaking AEC again).
- **2–5 second initial AEC convergence bleed & DTD freeze (sole client-AEC derivation)**: Acoustic echo cancellers rely on adaptive filters such as **NLMS**, maintaining weight estimate $\mathbf{w}[n] = \hat{\mathbf{h}}[n]$ of the room impulse response to subtract echo from mic input $d[n]$:

$$e[n] = d[n] - \mathbf{w}^\top[n]\,\mathbf{x}[n], \qquad \mathbf{w}[n+1] = \mathbf{w}[n] + \frac{\mu_{\mathrm{step}}}{\|\mathbf{x}[n]\|_2^2 + \varepsilon}\, e[n]\,\mathbf{x}[n] \tag{10-12}$$

Why must the normalized step satisfy **$0 < \mu_{\mathrm{step}} < 2$**? Letting weight error $\tilde{\mathbf{w}}[n] = \mathbf{h} - \mathbf{w}[n]$ in noise-free echo-only mode ($e[n] = \tilde{\mathbf{w}}^\top[n]\mathbf{x}[n]$, $\varepsilon \to 0$) and subtracting Eq. `(10-12)` from $\mathbf{h}$ yields $\|\tilde{\mathbf{w}}[n+1]\|_2^2 - \|\tilde{\mathbf{w}}[n]\|_2^2 = -\mu_{\mathrm{step}}(2-\mu_{\mathrm{step}})e^2[n]/\|\mathbf{x}[n]\|_2^2$. Error norm shrinks strictly iff $0 < \mu_{\mathrm{step}} < 2$ ($\mu_{\mathrm{step}}=1$ gives fastest projection; production uses `0.15–0.60` to curb noise misadjustment).

Cancellation depth is measured by $\mathrm{ERLE} = 10\log_{10}(\mathbb{E}[d^2[n]] / \mathbb{E}[e^2[n]])$ strictly over **far-end echo-only** windows (near-end speech inflates $e[n]$ and creates false ERLE collapse). During double-talk, $e[n] = s[n] + \tilde{\mathbf{w}}^\top[n]\mathbf{x}[n]$ injects step noise $\mu_{\mathrm{step}} s[n]\mathbf{x}[n]/(\|\mathbf{x}[n]\|_2^2+\varepsilon)$ that diverges whenever loud near-end speech coincides with quiet far-end playback; production DTDs therefore pair Geigel ($|d[n]| > \gamma_{\mathrm{dtd}}\max|x[n-k]|$) with an energy ratio and a `30 ms` (`480`-sample) freeze hangover.

A 4-step single-tap hand check (true gain $h = 0.5$, step size $\mu_{\mathrm{step}} = 0.5$, constant far-end $x = 1$) makes convergence and blowup unmistakable:

- **Steps 1–3 pure echo ($d = 0.5$)**: Starting from $w[0] = 0$, halving the residual each step yields $w[1] = 0.25 \to w[2] = 0.375 \to w[3] = \mathbf{0.4375}$, converging swiftly toward true room gain `0.5`.
- **Step 4 near-end barge-in (caller shouts $s = 2.0 \implies d = 2.5$)**: Without DTD, error $e = 2.5 - 0.4375 = 2.0625$ kicks the weight to $w[4] = 0.4375 + 0.5 \times 2.0625 = \mathbf{1.4688}$, wrecking the learned echo path; enabling Geigel DTD detects $|2.5| > 0.5 \times 1$ and freezes weights cleanly at `0.4375`!

On edge hardware with nonlinear speakers, lightweight dual-signal LSTM neural AEC **DTLN-aec** (`arXiv:2010.14337`, MIT) can cascade alongside WebRTC AEC3 to strip residual nonlinear echo.

From cold start $\mathbf{w}[0] = \mathbf{0}$, both Apple `VoiceProcessingIO` and WebRTC AEC3 require **2–5 seconds** of active far-end playback to converge on room acoustics. Production apps ramp greeting volume gently, play a soft chime, or raise barge-in thresholds during the opening `1.5 s`.

Experiment `E10-08` reproduces both effects quantitatively: simulating Chromium Bug 687574 (`ERLE = 0 dB`) triggers false self-interruption on **`53.19%`** of echo-only frames (`84.75%` in the companion audio demo), while converged `22 dB` AEC3 drops false triggers to **`0.0%`**. Pure-NumPy NLMS tracking starts at just `8.94 dB` ERLE during the opening `250 ms` transient before converging to **`29.11 dB`** steady-state.

#### 3. Bluetooth HFP/SCO Quality Cliff & Mobile WebView Pitfalls

Consumer voice apps often suffer their sharpest perceived quality drop the moment a user puts on Bluetooth earbuds:

| Bluetooth Profile / Codec | Sample Rate & Channels | Effective Bandwidth | Typical Stack Latency | Real Impact on Voice Agents |
|---|---|---|---|---|
| **HFP 1.5 (CVSD)** | **8 kHz mono** | `300–3400 Hz` (narrowband) | SCO `30–60 ms`; measured **`100–200 ms`** with OS buffers | Severe "tin-can" muffling; erases fricatives, spikes ASR errors, blinds emotion cues |
| **HFP 1.6–1.8 (mSBC)** | **16 kHz mono** | `50–7000 Hz` (wideband) | **`80–150 ms+`** with jitter buffers | Usable ASR intelligibility, yet heavy compression strips upper harmonics and paralinguistics |
| **LE Audio / HFP 1.9 (LC3-SWB)** | **32 kHz** (up to `48 kHz` LE Audio) | Up to **`16 kHz`** (super-wideband, `~32 kbps`) | **`20–30 ms`** codec + stack | Near-transparent voice quality and strong PLC; cross-vendor adoption remains uneven in 2025–2026 |

Classic Bluetooth strictly splits high-fidelity one-way playback (**A2DP**, `44.1/48 kHz`) from bidirectional voice (**HFP** over synchronous **SCO/eSCO**). Opening a Bluetooth mic tears down A2DP and drops both paths onto mono HFP—legacy **CVSD (Continuously Variable Slope Delta Modulation)** encodes `1-bit` adaptive delta steps at `64 kbps`, creating a slope-overload noise floor on steep fricatives alongside `100–200 ms` lag.

On iOS, `.allowBluetooth` activates full HFP duplex (triggering the quality cliff), whereas `.allowBluetoothA2DP` preserves crisp A2DP earpiece playback while recording from the phone's built-in `48 kHz` mic—great when holding the phone, unusable once pocketed. Clients must listen for route changes and recalibrate VAD noise floors dynamically.

Mobile OS audio stacks harbor further traps. Enabling iOS hardware AEC requires configuring `AVAudioSession` with `.playAndRecord` plus `.voiceChat` (loading `VoiceProcessingIO`), which lowers playback volume and defaults to the earpiece unless `.defaultToSpeaker` is added; switching back to `.default` restores volume while silently disabling hardware AEC.

In iOS WKWebView, toggling `MediaStreamTrack.enabled` repeatedly corrupts internal audio graphs, requiring full `MediaStream` teardown and rebuild. Across Android vendor ROMs under `MODE_IN_COMMUNICATION`, mismatched hardware DSP AEC and software AEC3 frequently cause **double-talk clipping**, where aggressive nonlinear suppressors mute genuine loud user barge-ins as echo—forcing cross-platform apps to build native audio session bridges around WebView limits.

#### 4. Six Deterministic Transport & Client-Distortion Listening Demos

[`generate_ch12_audio.py`](../codes/chapters/ch12/examples/generate_ch12_audio.py) synthesizes 6 deterministic `2.56 s`, `16 kHz` mono clips (checksums and diagnostics archived in [`MANIFEST.json`](../codes/chapters/ch12/audio/MANIFEST.json)), where the first 5 contain five syllables across `[0.08–2.48 s]` with `4.4–6.8 kHz` voiceless fricative onsets. All 6 clips share one explicit export gain (**`1.003824`**, zero per-file peak normalization); lower your volume and listen along the timestamped cues:

| Audio Demo (`2.56 s`, `16 kHz`, shared gain `1.003824`) | Key Timestamped Listening Cues | RMS / Peak (dBFS) | Perceptual & Quantitative Diagnosis |
|---|---|---|---|
| [ch12_clean_16k_wideband.wav](../codes/chapters/ch12/audio/ch12_clean_16k_wideband.wav) | `[0.08, 0.56, 1.06, 1.56, 2.06 s]` five crisp fricative onsets | `-17.61` / `-2.82` | Wideband baseline: `18.39%` high-frequency fricative share, bright and clear |
| [ch12_loss5_zerofill.wav](../codes/chapters/ch12/audio/ch12_loss5_zerofill.wav) | 6 dropped frames (`5%` burst) of `20 ms` silence gaps & sharp clicks | `-17.85` / `-2.82` | Naive zero-fill: SNR drops to `12.65 dB`, harsh boundary clicks |
| [ch12_loss5_linear_plc.wav](../codes/chapters/ch12/audio/ch12_loss5_linear_plc.wav) | Identical 6 loss sites with edge jumps smoothly bridged | `-17.71` / `-2.82` | Causal linear PLC: SNR jumps **`+3.82 dB`** (`16.46 dB`), clicks cut **`92.70%`** |
| [ch12_bluetooth_hfp_cvsd_8k.wav](../codes/chapters/ch12/audio/ch12_bluetooth_hfp_cvsd_8k.wav) | `[0.08–2.48 s]` fricative onsets muffle instantly + slope-overload floor | `-19.44` / `-5.74` | Bluetooth HFP 1.5 CVSD: tin-can tone, **`0.0%`** fricative survival, `5.54 dB` SNR |
| [ch12_pstn_g711_mulaw_3k4.wav](../codes/chapters/ch12/audio/ch12_pstn_g711_mulaw_3k4.wav) | Same 5 onsets: `3.4 kHz` brick wall strips highs, dark timbre | `-19.56` / `-6.04` | PSTN G.711 $\mu$-law: dynamics intact, yet **`0.0%`** fricative survival (`5.33 dB` SNR) |
| [ch12_aec_echo_bleed.wav](../codes/chapters/ch12/audio/ch12_aec_echo_bleed.wav) | **`[0.10–1.92 s]`** high-pitch far-end echo bleed + **`[1.56–2.46 s]`** low-pitch cut-in | `-19.68` / `-1.41` | Chromium Bug 687574: **`84.75%`** of echo-only frames falsely trigger self-barge-in |

---

<a name="sec-10-4"></a>

## 10.4 Voice Agent Unit Economics & Self-Hosted GPU Break-Even (2026-12 Snapshot)

Research papers focus on WER, MOS, and single-turn latency while ignoring two economic laws that make or break voice products: **asymmetric modality billing**—TTS billed per spoken character, STT per connected minute including silence, and S2S per high-rate audio token—and **quadratic context compounding** in stateful native models.

> **Cost snapshot as of 2026-12-15.** These examples hold call duration and caching assumptions fixed. Reprice connection time, active speech, cache hits and backend tools separately. History grows as $O(K^2)$ in billed tokens only when each turn adds roughly constant content and the full history is charged repeatedly. See §10.4.2 for fixed total duration.

<a name="sec-10-4-1"></a>

### 10.4.1 Standardized 5-Minute Call Profile & Cascaded Per-Minute Cost Breakdown

Now let's print an itemized receipt for our **"flight rebooking + baggage check"** support call. To compare cascades, commercial S2S APIs, and self-hosted GPUs apples-to-apples, every per-minute calculation below anchors to one standardized **5.0-minute (`300 s`), 10-turn enterprise support call**:

- **Turn structure**: Mean turn length `30 s` (`12 s` user speech + `12 s` agent speech + `6 s` pauses/tool waits), yielding `2.0 min` (`40%`) user audio, `2.0 min` (`40%`) agent audio, and `1.0 min` (`20%`) silence.
- **Speaking rate & barge-in waste**: Natural English runs near `150 words/min` (`~850 chars/min`), so `2.0 min` of audible agent playback equals `1,700` heard characters; adding standard **`20%`** barge-in pre-buffer waste yields `2,040` billed TTS characters.
- **Text context growth**: System prompt plus 4–6 tool definitions occupy $P_0 = 1{,}000$ tokens, growing by $\Delta_{\mathrm{txt}} = 100$ tokens/turn. Across 10 turns, cumulative text input equals $\sum_{k=1}^{10}(1000 + 100(k-1)) = 14{,}500$ tokens (`1,900` uncached—initial prompt plus 9 fresh turn deltas—and `12,600` prefix-cached) alongside `500` output tokens.

From this profile, exact cascaded cost per minute $c_{\mathrm{casc}}$ (in `$/min`) decomposes as:

$$\begin{aligned}
I_{\mathrm{txt}}(K) &= K P_0 + \frac{K(K-1)}{2}\,\Delta_{\mathrm{txt}}, \\
c_{\mathrm{casc}} &= c_{\mathrm{STT}} + \frac{I_{\mathrm{unc}}\, p_{\mathrm{in}} + I_{\mathrm{cac}}\, p_{\mathrm{cac}} + O_{\mathrm{txt}}\, p_{\mathrm{out}}}{10^6\, T_{\mathrm{call}}} + \frac{\rho_{\mathrm{talk}}\, R_{\mathrm{char}}\,(1 + \eta_{\mathrm{waste}})}{1000}\, p_{\mathrm{TTS}} + c_{\mathrm{trans}}.
\end{aligned} \tag{10-13}$$

Here $T_{\mathrm{call}}$ is call duration in minutes, $\rho_{\mathrm{talk}} = 0.40$ is agent speaking share, $R_{\mathrm{char}} = 850\ \mathrm{chars/min}$, $\eta_{\mathrm{waste}} \in [0.15, 0.35]$ is barge-in TTS waste, $c_{\mathrm{STT}}$ bills wall-clock connection duration (including silence), and $c_{\mathrm{trans}}$ is WebRTC or telephony transport.

In experiment `E10-12`, we compare two example cascades under the `2026-12-15` budget assumptions. Start with the exact **5-minute Budget WebRTC Cascade receipt**, where four line items lay bare the true cost structure:

| Line Item | 5-Min Consumption × Unit Rate | 5-Min Subtotal | Per-Minute (Share) |
|---|---|---:|---:|
| **STT (Deepgram Nova-3)** | `5.0 min` (incl. silence) × `$0.0048/min` | `$0.02400` | `$0.00480` (`25.5%`) |
| **LLM (GPT-4o-mini)** | `1.9k` uncached + `12.6k` cached + `500` out | `$0.00153` | **`$0.00031` (`1.62%`)** |
| **TTS (Deepgram Aura-2)** | `2,040 chars` (incl. `20%` waste) × `$0.030/1k` | `$0.06120` | **`$0.01224` (`64.9%`)** |
| **WebRTC Transport (LiveKit)** | `5.0 min` × `$0.0015/min` | `$0.00750` | `$0.00150` (`8.0%`) |
| **Call Total** | **Budget WebRTC (`$0.016/min` floor w/ AssemblyAI)** | **`$0.09423`** | **`$0.0188/min`** |

Contrast that with a **Standard PSTN Telephony Cascade**: pairing Deepgram Flux (`$0.0065/min`), GPT-5-mini, ElevenLabs Flash / Cartesia Sonic (`$0.040/1k` chars), and Twilio inbound + Media Streams (`$0.0125/min`) totals **`$0.0357/min`** (typical band `$0.035–$0.046/min`). Here **TTS takes `45.7%`**, telephony transport **`35.0%`**, and the **text LLM just `1.00%`**; under heavy outbound barge-in ($\eta_{\mathrm{waste}} = 35\%$), cost rises to **`$0.0377/min`**.

Two iron laws of voice-agent economics follow directly:

- **Iron Law 1 (Text LLMs are almost never the cascade cost driver)**: Unless prompts dump tens of thousands of uncached RAG tokens or burn hundreds of hidden chain-of-thought tokens per turn, fast text LLMs consume under `5%` of cascaded spend. Rather than downgrading model intelligence, trim TTS pre-buffer depth and move to direct SIP trunking to save `$0.004/min`.
- **Iron Law 2 (TTS drives 40%–65% of spend and carries a barge-in tax)**: Streaming TTS engines synthesize `1–4 s` ahead to prevent underruns, charging for every character discarded on user interruption. Tightening downstream prefetch to just cover jitter directly slashes the largest cascade expense.

<a name="sec-10-4-2"></a>

### 10.4.2 Native S2S Quadratic Billing $O(K^2)$ & Cache-Busting Spikes

Cascaded pipelines compress speech down to sparse text (`~2.5 tok/s`) before reaching the LLM. Native S2S models retain `10–25` audio tokens per second (`4×–10×` denser than text) in session history to preserve vocal nuance—unlocking the quadratic billing exposure derived below.

Assume that the service bills all retained audio history on each turn. With a fixed number of new tokens per turn and no truncation, the billed history grows as $O(K^2)$ over $K$ turns. This is an accounting model. A provider may reuse cached keys and values, charge a different rate for cached inputs or limit the history window.


This budget example uses [OpenAI `gpt-realtime-2.1` rates](https://developers.openai.com/api/docs/models/gpt-realtime-2.1) from the `2026-12-15` snapshot. Audio input, cached input and output cost `$32.00`, `$0.40` and `$64.00` per million tokens. The corresponding text rates are `$4.00`, `$0.40` and `$24.00`. Assume 10 input and 20 output audio tokens per second. Check actual usage for each turn.

On our standard 5-minute 10-turn call, each turn adds $\delta_{\mathrm{in}} = 120$ user audio tokens and $\delta_{\mathrm{out}} = 240$ agent audio tokens ($\Delta_{\mathrm{hist}} = 360$ history audio tokens/turn). Laying out turns 1–3 and turn 10 as an arithmetic triangle reveals exactly where the **`16,200` re-sent history tokens** come from:

| Turn $k$ | Re-Sent Audio History (tokens) | Fresh Audio In / Out | Cumulative Triangle Growth |
|---|---:|---:|---|
| Turn `1` | `0` | `120` / `240` | No prior history on Turn 1 |
| Turn `2` | `360` | `120` / `240` | Re-sends Turn 1 audio |
| Turn `3` | `720` | `120` / `240` | Re-sends Turns 1–2 audio |
| … | `+360` linear ramp per turn | … | Arithmetic trapezoid expansion |
| Turn `10` | **`3,240`** | `120` / `240` | Re-sends Turns 1–9 audio |
| **10-Turn Total** | **`0+360+…+3,240 = 16,200`** | **`1,200` / `2,400`** | Cache hit `$0.0065` vs. miss **`$0.5184` (`80×`!)** |

Add fresh audio input (`$0.0384`), audio output (`$0.1536`), audio history and text. Count a 1,000-token prompt and 40 text output tokens each turn, excluding any later reuse of previous text replies. Charge the first prompt at full price and consider two extremes for the nine repeats.

- **All hits.** Audio history costs `$0.00648`. Text costs `(1000 × 4 + 9000 × 0.40 + 400 × 24) / 1000000`, or `$0.0172`. The 5-minute call costs **`$0.21568`** or `$0.043136/min`.
- **All misses.** At the full rate, 16,200 historical audio tokens cost `$0.5184`. Text costs `(10000 × 4 + 400 × 24) / 1000000`, or `$0.0496`. The 5-minute total is **`$0.7600`** or `$0.1520/min`, **`3.52×`** the cached total. Changing the prompt prefix can reduce reuse. The impact depends on the amount of history.


Across $K$ turns with fresh audio input $\delta_{\mathrm{in}}$, output $\delta_{\mathrm{out}}$, and per-turn history growth $\Delta_{\mathrm{hist}} = \delta_{\mathrm{in}} + \delta_{\mathrm{out}}$, uncompressed cumulative audio input tokens obey:

$$I_{\mathrm{audio}}(K) = \underbrace{K\,\delta_{\mathrm{in}}}_{\text{fresh audio in}} + \underbrace{\sum_{k=1}^{K}(k-1)\,\Delta_{\mathrm{hist}}}_{\text{re-sent audio history}} = K\,\delta_{\mathrm{in}} + \frac{K(K-1)}{2}\,\Delta_{\mathrm{hist}} \tag{10-14}$$

With uncached input price $p_{\mathrm{in}}$, cached price $p_{\mathrm{cac}}$, output price $p_{\mathrm{out}}$, and cache-miss indicator $\xi \in \{0, 1\}$ ($\xi=0$ healthy hits, $\xi=1$ full miss), total audio cost is:

$$C_{\mathrm{audio}}(K;\,\xi) = \frac{1}{10^6}\!\left[ K\left(\delta_{\mathrm{in}} p_{\mathrm{in}} + \delta_{\mathrm{out}} p_{\mathrm{out}}\right) + \frac{K(K-1)}{2}\,\Delta_{\mathrm{hist}}\,\Big((1-\xi)p_{\mathrm{cac}} + \xi\, p_{\mathrm{in}}\Big) \right] \tag{10-15}$$

Two degenerate limits anchor Eq. `(10-15)`: for single-turn evaluations ($K = 1$), the quadratic term $\frac{K(K-1)}{2}\Delta_{\mathrm{hist}}$ vanishes identically—explaining why single-turn benchmarks hide cache-busting bills—while letting $p_{\mathrm{cac}} \to p_{\mathrm{in}}$ eliminates $\xi$ and recovers uncached platforms like Gemini Live, where $K = 30\text{–}40$ turns let quadratic history dominate total spend.

Production deployments must enable **sliding-window context compression (`contextWindowCompression`)**: whenever total context crosses trigger $W_{\mathrm{trig}}$, media history compacts back down to floor $(W_{\mathrm{win}} - P_0)$ and then ramps back toward ceiling $(W_{\mathrm{trig}} - P_0)$ in a periodic sawtooth.

Letting $K_c = \lfloor (W_{\mathrm{trig}} - P_0)/\Delta_{\mathrm{hist}}\rfloor + 1$ denote the pre-trigger turns, every turn for $K > K_c$ is strictly bounded above by $(W_{\mathrm{trig}} - P_0)$ with steady-state sawtooth mean $\bar{W}_{\mathrm{saw}} \approx \frac{1}{2}(W_{\mathrm{win}} + W_{\mathrm{trig}}) - P_0$, reducing history growth from **$O(K^2)$** to bounded linear **$O(K)$**:

$$I_{\mathrm{hist}}^{\mathrm{comp}}(K) \le \frac{K_c(K_c-1)}{2}\,\Delta_{\mathrm{hist}} + (K - K_c)\,(W_{\mathrm{trig}} - P_0), \qquad K > K_c \tag{10-16}$$

On `E10-14` ($P_0=1{,}000,\ \Delta_{\mathrm{hist}}=1{,}050,\ W_{\mathrm{trig}}=25{,}000,\ W_{\mathrm{win}}=8{,}000,\ K=40,\ K_c=23$), the sawtooth mean predicts $265{,}650 + 17\times 15{,}500 = 529{,}150$ tokens—matching simulated `527,450` closely and staying well beneath the Eq. `(10-16)` upper bound `673,650`.

**Boundary cases and cost estimates (`E10-13` & `E10-14`)**:

1. **Split a fixed call (`E10-13`).** Distribute 3,600 audio tokens evenly across $K$ turns. The history term becomes $K(K-1)(3{,}600/K)/2=1{,}800(K-1)$, linear in $K$. At 25 turns, each adds 48 input and 96 output audio tokens plus 16 output text tokens. With no cache hits, history costs `$1.3824` for 43,200 tokens. Fresh audio and text add `$0.1920` and `$0.1096`. Dividing the sum by five gives `$0.3368/min`. The `7.81×` ratio to the cached 10-turn case changes both the turn count and caching. With misses in both cases the ratio is `0.3368 / 0.1520 ≈ 2.22`. The separate `gpt-live-1.1` example adds frontend time and backend text charges.
2. **Uncached S2S 10-turn parity, sliding compression & video surcharge (`E10-14`)**: On uncached interfaces—`gemini-4-live` and `gemini-3.8-live` carry identical official audio token pricing (`$3/$12` per 1M tokens at `25 tok/s`, matching `Nova 2 / 2.5 Sonic`)—the 30-second first turn with no history costs `$0.01392/min` under these assumptions. Aligned to our standard **5-minute, 10-turn workload**, both cost **`$0.0423/min`** uncompressed (or **`~$0.029/min`** under tight sliding compression) and climb to **`$0.1368/min`** over 40 uncompressed turns (`20 min`); enabling `contextWindowCompression` (`trigger=25,000, window=8,000`) pulls 40-turn cost back to **`$0.0930/min`** (**`31.98%`** saved). Adding `1 FPS` low-resolution video—officially **`70 tokens/frame`** under `Video (General) low/medium` (`2,100` video tokens per `30 s` turn)—accumulates `115,500` fresh plus re-sent tokens (`$0.1155`) over 10 turns, adding a **`+$0.0231/min`** video surcharge.

The table compares five billing schemes for the same five-minute, ten-turn call under the `2026-12-15` assumptions. See [HB-04](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md) for deployment and [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md) for evaluation and licensing.

| Architecture & Billing Archetype (`2026-12-15` Snapshot) | Representative Stack / Transport | 5-Min Total | Unit Cost (USD/min) | Primary Cost Driver & Control Lever |
|---|---|---|---|---|
| **Budget WebRTC Cascade** | Nova-3 + 4o-mini + Aura-2 | `$0.080–$0.100` | **`$0.016–$0.020`** | TTS (`~65%`); tighten pre-buffer |
| **Standard PSTN Cascade** | Flux + GPT-5-mini + Sonic + Twilio | `$0.175–$0.230` | **`$0.035–$0.046`** | TTS (`~45%`) + PSTN (`~30%`) |
| **Token-billed S2S** | `gpt-realtime-2.1` | Hit `$0.21568` / miss `$0.7600` | Hit `$0.043136` / miss `$0.1520` | Ten turns with fixed new usage and two caching assumptions |
| **Two-Tier / Uncached Native S2S** | `gpt-live-1.1` / `gemini-3.8/4-live` / Nova | Comp. `~$0.145` / Raw `$0.212` / 2-tier `~$0.290` | Gemini comp. **`~$0.029`**, raw **`$0.0423`**; `gpt-live-1.1` **`~$0.058`** | `$0.050` frontend + assumed `$0.008/min` backend in E10-13; compress uncached |
| **Self-Hosted H100 FP8 Decoupled (Compute)** | `vLLM-Omni` (`35%` util, ex-labor) | `$0.017–$0.024` (`$0.030` w/ trans.) | **`$0.0033–$0.0048`** (`$0.006` w/ trans.) | Diurnal headroom & monthly volume (§10.4.3) |


![Figure 52 Multi-turn cost curves across cascades, OpenAI Realtime cache hits vs. cache busting, and Gemini Live compression](../figures_en/fig52_ch10_quadratic_billing_curves.png)

**Reading Figure 52.** Why does an $O(K^2)$ cumulative history cost give a straight line for cost per minute?

1. **Check the time axis in panel (a).** Here each turn lasts 30 seconds and adds the same audio load. The uncompressed history grows quadratically in total, so its cost per minute grows linearly in $K-1$. At 10 turns, a prefix miss costs `$0.1520/min` versus `$0.0431/min` for a hit. The blue Gemini curve reaches `$0.1368/min` at 40 turns. The green curve limits the history window after about 23 turns. This experiment lengthens the call, unlike the fixed five-minute comparison above.
2. **Panel (b) separates scenario budgets from the 10-turn example.** The `gpt-realtime-2.1` points share a workload. A cache hit costs `$0.0431/min` and a miss costs `$0.1520/min`. The historical ceilings of `$0.110/min` and `$0.470/min` lack per-turn usage records and are excluded. Each bar has its own assumptions. For `gpt-live-1.1`, 33,500 backend input tokens include 28,800 eligible for caching. With 1,600 output tokens and assumed rates of USD 2.50, 0.25 and 10 per million fresh, cached and output tokens, the five-minute total including the frontend averages `$0.057–$0.070/min`.
3. **Check actual usage.** In a Realtime `response.done` event, read [the usage fields](https://developers.openai.com/api/docs/guides/voice-latency-cost?voice-api=realtime) under `response.usage`. Divide `input_token_details.cached_tokens` by `input_tokens` when both counts are available and the denominator is positive. Otherwise leave the fraction undefined. This token fraction differs from a cost saving because text and audio have different prices.

> **Section Failure Boundary**: Sliding-window compression in Eq. `(10-16)` discards earlier raw audio tokens. Whenever a business workflow depends on vocal tone or untranscribed nuance from 20 minutes earlier, overly tight compression induces amnesia and must be backed by the asynchronous structured summaries of §10.5.1.

<a name="sec-10-4-3"></a>

### 10.4.3 Self-Hosted GPU HBM Bandwidth Ceiling & Monthly Break-Even Curve

Whenever call volume accelerates, leaders ask: "When should we leave commercial APIs and self-host open full-duplex or omni models on rented H100s?" Dividing hourly GPU rent by theoretical max concurrency produces dangerously optimistic forecasts.

Real self-hosting must pass two hard physical gates: **per-GPU HBM decode concurrency ceilings** and **diurnal peak-to-trough utilization plus high-availability (HA) redundancy and engineering labor**.

> **Self-Contained Intuition Box: HBM Memory-Bandwidth Roofline**
>
> GPU inference splits into two distinct physical regimes. **Prefill** processes many prompt tokens in parallel, saturating Tensor Core math units (**compute-bound**). Streaming voice **decode**, however, advances one time frame per active call while reading billions of weights and live KV states from High-Bandwidth Memory (HBM) for very few multiply-adds (**memory-bandwidth bound**). Because arithmetic units sit mostly idle waiting on HBM wires, maximum stream concurrency scales as $C_{\max} \propto B_{\mathrm{HBM}} / M_{\mathrm{active}}$ (effective bandwidth over active bytes transferred per step), explaining why FP8 quantization and idle-gap batching multiply concurrency far more than raw peak TFLOPS (full Roofline equations live in [Chapter 14 §14.1](14_streaming-serving-edge.md#sec-14-1)).

#### 1. The HBM Bandwidth Wall: Continuous Duplex (4–5 Streams) vs. Decoupled FP8 (35–50 Streams)

Streaming voice decoding is typically **memory-bandwidth bound**. Take one NVIDIA H100 `80 GiB` SXM: peak HBM3 bandwidth is $B_{\mathrm{HBM}} = 3.35\ \mathrm{TB/s}$, this example assumes effective utilization $\eta_{\mathrm{bw}} \approx 0.65$, and on-demand cloud rental averages $C_{\mathrm{GPU}} \approx \$3.50/\mathrm{hr}$. Every autoregressive step reads full model weights $W_{\mathrm{model}}$ plus active KV cache from HBM, imposing a single-step weight-read floor:

$$t_{\mathrm{read}} = \frac{W_{\mathrm{model}}}{\eta_{\mathrm{bw}}\, B_{\mathrm{HBM}}} \tag{10-17}$$

Plug in **PersonaPlex-7B / Moshi-7B (FP16, `13.69 GiB` binary / `14.7 GB` decimal weights)**: one weight read alone takes `6.75 ms` (`E10-15`). Why does an `80 ms` frame budget divided by `6.75 ms` look like `11.8×` headroom, yet safe FP16 H100 concurrency stops at **`4–5 streams`**? Because continuous lock-step duplex models still stream backbone weights, 16 depth-codebook steps, and dual KV caches every `80 ms` even during silence while preserving `<170 ms` tail SLA headroom (enabling **INT8 KV cache quantization** lifts H100 to `~12 streams`, while L40S requires 4-bit Q4 to reach `8–10 streams`).

By contrast, **`vLLM-Omni`** combines a **decoupled Thinker/Talker graph, FP8 quantization, and continuous batching across idle listening gaps** (serving and heterogeneous quantization internals in Chapter 14). Decoding runs only during active speech windows, multiplying single-H100 session concurrency **`5×–10×`** up to **`35–50 streams`**.

#### 2. Diurnal Peak-to-Trough Utilization & Monthly Break-Even Volume $M^*$

Real voice traffic follows steep **diurnal peak-to-trough swings (`3:1` to `5:1`)**—saturated during business peaks and idle overnight—holding fleet-wide average utilization to $U_{\mathrm{eff}} \in [0.25, 0.45]$ (typical `0.35`). Production HA also demands at least $N_{\mathrm{HA}} \ge 2$ multi-zone GPUs (`730 hr/mo`) plus dedicated ML infrastructure and SRE labor $F_{\mathrm{ops}}$ (typical `$15,000/mo`). True self-hosted unit cost at monthly volume $M$ minutes and break-even threshold $M^*$ satisfy:

$$\begin{aligned}
c_{\mathrm{self}}(M) &= \max\!\left(\frac{C_{\mathrm{GPU}}}{60\, K_{\max}(\mathrm{SLA})\, U_{\mathrm{eff}}},\; \frac{730\, N_{\mathrm{HA}}\, C_{\mathrm{GPU}}}{M}\right) + c_{\mathrm{trans}} + \frac{F_{\mathrm{ops}}}{M}, \\
M^* &= \max\!\left(\frac{F_{\mathrm{ops}}}{c_{\mathrm{API}}-c_{\mathrm{comp}}-c_{\mathrm{trans}}},\; \frac{F_{\mathrm{ops}}+H_{\mathrm{HA}}}{c_{\mathrm{API}}-c_{\mathrm{trans}}}\right),\qquad c_{\mathrm{API}}>c_{\mathrm{comp}}+c_{\mathrm{trans}}.
\end{aligned} \tag{10-18}$$

Let $c_{\mathrm{comp}}$ denote metered compute per minute, $c_{\mathrm{trans}}$ transport per minute, $H_{\mathrm{HA}}=730 N_{\mathrm{HA}}C_{\mathrm{GPU}}$ the monthly compute floor, $F_{\mathrm{ops}}$ monthly operations, and $c_{\mathrm{API}}$ the API rate. The bill $\max(c_{\mathrm{comp}}M,H_{\mathrm{HA}})+c_{\mathrm{trans}}M+F_{\mathrm{ops}}\le c_{\mathrm{API}}M$ requires $(c_{\mathrm{API}}-c_{\mathrm{comp}}-c_{\mathrm{trans}})M\ge F_{\mathrm{ops}}$ and $(c_{\mathrm{API}}-c_{\mathrm{trans}})M\ge F_{\mathrm{ops}}+H_{\mathrm{HA}}$. With $F_{\mathrm{ops}}>0$ there is no finite crossing if $c_{\mathrm{API}}\le c_{\mathrm{comp}}+c_{\mathrm{trans}}$; set $H_{\mathrm{HA}}=0$ only when existing capacity covers the floor.

Computing the HA crossover volume $M_{\mathrm{HA}} = H_{\mathrm{HA}}/c_{\mathrm{comp}} = 5{,}110 / 0.003968 \approx \mathbf{1{,}287{,}720\ \mathrm{min/mo}}$ (`~1.288M min/mo`) shows immediately why the 2-GPU HA floor branch binds for **all three** API tiers (`347k`, `610k`, and `1.119M < 1.288M`). Dividing by `43,800 min/mo` translates those tiers into **`7.9 / 13.9 / 25.6` average concurrent calls**—or **`~28 / 49 / 89` peak calls** under a `3.5×` diurnal swing.

- **FP16 PersonaPlex zero-savings trap**: At `4.5` streams/GPU and `35%` utilization, pure GPU compute already costs **`$0.0370/min`** (`$0.033–$0.042/min` across 4–5 streams)—matching `gemini-3.8-live` and Nova 2 Sonic *before* counting a single dollar of engineering labor. Under these assumptions, self-hosting can cost more than the API without FP8/INT4 quantization or disaggregated batching.
- **Decoupled FP8 `vLLM-Omni` compute floor**: At `42` streams/GPU (`35–50` range) and `35%` utilization, pure compute plunges to **`$0.0040/min`** (`$0.0033–$0.0048/min`), giving variable cost $c_{\mathrm{self,var}} = \$0.006/\mathrm{min}$ including transport.
- **Startup low-volume HA floor**: At `50,000 min/mo`, keeping 2 hot-standby H100s alive (`$5,110/mo`) creates a **`$0.1022/min`** hardware floor—pricier than any commercial API before adding SRE payroll.
- **Three monthly break-even tiers ($F_{\mathrm{ops}} = \$15{,}000/\mathrm{mo}$)**:
  - `$0.060/min` → `346,915 min/mo`
  - `$0.035/min` → `609,981 min/mo`
  - `$0.020/min` → `1,119,197 min/mo`

![Figure 53 Self-hosted H100 FP16 vs. decoupled FP8 vLLM-Omni break-even cost curves across monthly call volume](../figures_en/fig53_ch10_selfhost_breakeven_scale.png)

**How to read Figure 53 in three steps**:

1. **Panel (a)** includes a monthly GPU floor of USD 5,110 and operations of USD 15,000. FP8 crosses the three prices at approximately 347k, 610k and 1.119M minutes per month. FP16 compute alone exceeds the standard price.
2. **Decode panel `(b)`'s dual-axis bar chart (blue left axis = streams per H100 $\uparrow$; hatched red right axis = compute cost `USD/min` $\downarrow$)**: Concurrency rises from colocated `PersonaPlex 7B FP16 (Colocated)` (`4.5 ch / $0.0375`) $\to$ `Full-Duplex 7B INT8 KV` (`12.0 ch / $0.0140`) $\to$ `vLLM-Omni Disagg FP8 (35%)` (`42.0 ch / $0.0041`) $\to$ `vLLM-Omni Disagg FP8 (Peak)`, where "Peak" denotes the **50-stream single-GPU concurrency ceiling at 35% diurnal utilization (`$0.0033/min`; continuous `100%` load around the clock would be `$0.0012/min`)**—a `~10×` concurrency jump cutting compute cost by an order of magnitude (plotted bars carry minor buffer headroom matching `E10-15`'s exact `$0.0370 / $0.0040`).
3. **Reading the thresholds.** Round up to whole minutes. Only when existing capacity covers the floor ($H_{\mathrm{HA}}=0$, matching the metered zero-HA-floor baseline) do the three continuous thresholds drop to roughly `278k` (`277,778`), `517k` (`517,241`), and `1.071M` (`1,071,429`) minutes.

> **Non-Financial Reasons to Self-Host Earlier**: Regulated finance, healthcare, and public-sector teams routinely self-host well below **347k min/mo** not to save money, but to enforce strict data residency, zero-retention compliance (HIPAA / PCI-DSS), vertical acoustic fine-tuning, or insulation from silent cloud-API model swaps and rate limits.

---

<a name="sec-10-5"></a>

## 10.5 `[★★ Advanced]` `<100 ms` Persistent Memory, 4-Tier QA & Dual-Channel Forensics

The first four sections ensure single calls run fast, handle interruptions cleanly, and stay financially viable. Turning a prototype into an enterprise service that remembers returning callers, ships without regressions, and attributes latency down to the millisecond requires two final building blocks: **sub-100 ms persistent memory** and **automated voice QA paired with edge stereo forensics**.

<a name="sec-10-5-1"></a>

### 10.5.1 `<100 ms` Hybrid Persistent Memory, Speculative Prefetch & Biometric Red Lines

Subtract the other critical-path costs of the same turn from its end-to-end budget. A 600 ms budget with 520 ms already spent leaves 80 ms. With only the ranges 500–800 ms and 450–650 ms, a turn may be 150 ms over budget or have 350 ms left. Move retrieval off the critical path to target zero synchronous wait.

Separate retrieval time, model resumption time and the time to answer a question. The following three memory designs place different operations on the critical path.

| Memory framework | Mechanism | What to time | Scheduling for voice agents |
|---|---|---|---|
| **Mem0** | Retrieve relevant memories by vector similarity, optionally with an entity graph | Time local lookup, reranking and cross-region round trips separately | Update asynchronously and compare local reads with prefetching |
| **Zep / Graphiti** (`arXiv:2501.13956`) | The temporal graph tracks validity intervals, such as addresses before and after a move | [Table 2](https://arxiv.org/html/2501.13956v1) reports LongMemEval answer latency. Graph lookup p95 needs a separate measurement | Warm up at call setup and time prefetch hits and misses separately |
| **Letta** (formerly MemGPT, `arXiv:2310.08560`) | [MemGPT](https://arxiv.org/abs/2310.08560v1) uses OS-style memory tiers to bring archived information into context on demand | Time tool round trips and resumed generation separately. Count calls per turn | Preload frequent facts and wait for archival retrieval only when needed |

Assume a graph lookup takes `155 ms`. Can the synchronous wait stay below `100 ms`? The following four strategies shift when work happens. The timings are budget assumptions to verify in the target deployment.

1. **Preload core memory at call setup.** Assume SIP ringing or a WebRTC ICE handshake leaves `500–1,500 ms` to load the profile, open tickets and frequent facts into a read-only prefix. If preloading finishes and the facts remain current, the turn can skip that lookup. Check server-reported cached usage separately.
2. **Edge KV Fast Preference Slots (`<5 ms`)**: Keep speaking-rate preferences (e.g., `0.85×` for older callers, `1.15×` for power users), locale, pronunciation tables, and VIP flags out of semantic graphs inside edge Redis or DynamoDB DAX.
3. **Async Post-Turn Fact Extraction (`0 ms` blocking)**: LLM fact extraction and deduplication take `1–4 s`; enqueue finalized transcripts onto Kafka or Redis Streams for asynchronous ingestion after each turn or hang-up.
4. **Speculative Prefetch on Partial Transcripts**: Rather than waiting for EOT, fire async vector/graph lookups as soon as streaming ASR stabilizes the opening clause (e.g., "Can you check my refund from last..."). Given query latency $L_{\mathrm{query}}$, speculative lead time $T_{\mathrm{lead}}$ (`400–800 ms`), partial-to-final intent hit rate $p_{\mathrm{hit}}$, and local RAM read time $L_{\mathrm{ram}} \approx 1\ \mathrm{ms}$, expected critical-path wait is:

$$\mathbb{E}\!\left[L_{\mathrm{mem,eff}}\right] = p_{\mathrm{hit}}\,\max\!\left(L_{\mathrm{ram}},\; L_{\mathrm{query}} - T_{\mathrm{lead}}\right) + (1 - p_{\mathrm{hit}})\, L_{\mathrm{query}} \tag{10-19}$$

Equation `(10-19)` fixes query duration at 155 ms. With 450 ms of lead time the mean waits at 50% and 85% hit rates are 78.0 and 24.1 ms. For independent hits and lognormal query time $Q$, the mean miss wait is $m=155e^{0.25^2/2}$ and hit wait is $1+\max(Q-451,0)$.

#### Native Voice & Audio RAG

Partial-transcript prefetch is now evolving into dedicated **Voice and Audio RAG** pipelines along two complementary tracks:

- **Dual-Agent Memory Router (`VoiceAgentRAG`, `arXiv:2603.02206`)**. Extend the single-turn prefetch in Eq. `(10-19)` across turns. The background *Slow Thinker* anticipates follow-up topics and prefetches relevant chunks. The foreground *Fast Talker* checks the semantic cache first. On a miss it queries the vector store and caches the result. The sub-millisecond figure covers only cache lookup.
- **ASR-Free Native Audio RAG (`SpeechRAG` / `WavRAG` / `Step-Audio 2`)**: Running ASR before retrieval adds latency and propagates proper-noun transcription errors. **SpeechRAG** (`arXiv:2412.16500`) aligns speech embeddings directly to a frozen LLM retriever; **WavRAG** (`arXiv:2502.14727`, ACL 2025) introduces `WavRetriever` to embed raw audio into a shared semantic retrieval space; and open-weight **Step-Audio 2** (`arXiv:2507.16632`, Apache-2.0) integrates audio RAG and timbre search natively inside S2S dialogue.

#### Acoustic Speaker Memory & Biometric Privacy Red Lines

Beyond remembering *what* callers said, agents can extract zero-shot speaker embeddings (ECAPA-TDNN, TitaNet, or WeSpeaker, Chapter 4) after `2.5–4.0 s` of clean near-end speech to recognize returning callers or household members and load personalized preferences automatically.

However, extracting a unique identifying voiceprint legally transforms ordinary audio into **strictly regulated biometric data**. Production deployments must embed privacy by design (full global audio regulations and watermarking appear in Chapter 16):

- **Illinois BIPA §15**: Explicitly covers voiceprints; mandates prior written notice and informed written release before extraction, a public retention/destruction schedule (purpose fulfilled or within 3 years of last interaction), and a private right of action without proving actual harm (`$1,000` negligent / `$5,000` reckless per violation).
- **EU GDPR Articles 9 & 17**: Identifying voiceprints qualify as special-category biometric data requiring explicit opt-in consent (pre-ticked boxes invalid); right-to-erasure requests must cascade hard-deletes across every derived vector store.
- **EU AI Act Articles 5 & 50**: Article 5 took effect **February 2, 2025**, banning emotion inference in **workplaces and educational institutions** (strip affect classifiers from call-center agent stress scoring and ed-tech frustration monitoring). Article 50 took effect **August 2, 2026** (with legacy-system grace expiring **December 2, 2026**), requiring upfront AI identity disclosure and machine-readable marking or watermarking of synthetic speech.

When live voice agents further fuse cameras or screen sharing (`gemini-4-live` and LiveKit adaptive `1.0 / 0.3 FPS` sampling), desktop Voice-to-GUI actions, or embodied acoustic contact feedback (Audio-VLA models like VITA-E, SocialVLA, and VoiceGuard), their audiovisual clock alignment, avatar rendering, and safety E-stop architectures are dedicated to **Chapter 19**.

<a name="sec-10-5-2"></a>

### 10.5.2 Four-Tier Voice QA Pyramid, OTel Tracing & Edge Dual-Channel Stereo Forensics

Deterministic unit tests can check state updates. Live calls also involve random variations in transcription, sampling and speech rate, asynchronous tool results, ambiguity between backchannels and interruptions, and the risk of storing unplayed replies in history.

*Mind the Gap!* (Li et al., 2025, `arXiv:2502.15919`) collected 7,500 interactions from 484 participants across 6 speech-in, text-out systems. The 20 static benchmarks predicted preferences for written answers poorly. The study did not measure the relationship between synthesized speech MOS and call satisfaction. Test turn transitions and tool calls under disfluency separately, as in **Full-Duplex-Bench v1/v2/v3** (`arXiv:2503.04721`, `2510.07838`, `2604.04847`).

Production teams organize voice QA into a **4-tier automated testing pyramid** (**Figure 121**):

| QA Tier | Cadence & Speed | Fidelity & Faults Caught | Representative 2025–2026 Tooling |
|---|---|---|---|
| **Tier 1: Deterministic Turn & Tool Unit Tests** | Every commit (`<30 s`) | Headless text `AgentSession`; validates tool schemas, transitions, guardrails, and LLM judges; **blind to VAD/barge-in/network** | LiveKit Agents `pytest`/`Vitest`, Pipecat frame unit tests, Vapi Evals |
| **Tier 2: Local Audio Pipeline CI** | Main merge / nightly | Real audio frames traversing the stack using zero-API-cost local **Kokoro TTS + Moonshine/Whisper STT** to verify VAD and barge-in | Pipecat Evals (Audio Mode), deterministic `.wav` fixture replay and [`replay-duplex.md`](../docs/replay-duplex.md#english) |
| **Tier 3: Multi-Turn Acoustic Call Simulation & Red-Teaming** | Pre-release / nightly stress | Full WebRTC/SIP loop with persona callers injecting `5–15 dB` noise, accents, slow hesitations, `1%–5%` packet loss, and G.711 transcoding | **Hamming AI**, **Cekura** (formerly Vocera), **Coval**, Vapi / Synthflow sims |
| **Tier 4: Production Failure Replay & Continuous QA** | Post-release continuous | Freezes real dual-channel incident audio + mocked tool replies into permanent regression suites with online evaluators | **Roark**, Cekura, Hamming AI, Langfuse, Arize Phoenix |

Tier 3 acoustic simulators must score two interruption suites separately: a **backchannel suite** (`150–300 ms` "mm-hmm / yeah" where TTS must continue unbroken) and a **genuine barge-in suite** injecting `>400 ms` corrections at `25% / 50% / 75%` of playback, asserting `<200–300 ms` stop latency and accurate rollback. Across backchannel scores $\{s_i^{\mathrm{bc}}\}$ and barge-in scores $\{s_j^{\mathrm{bi}}\}$, threshold $\theta_{\mathrm{int}}$ defines false-stop rate and true-barge-in recall:

$$\mathrm{FSR}_{\mathrm{bc}}(\theta_{\mathrm{int}}) = \frac{1}{N_{\mathrm{bc}}}\sum_{i=1}^{N_{\mathrm{bc}}}\mathbb{I}\!\left[s_i^{\mathrm{bc}} \ge \theta_{\mathrm{int}}\right], \qquad \mathrm{TPR}_{\mathrm{bi}}(\theta_{\mathrm{int}}) = \frac{1}{N_{\mathrm{bi}}}\sum_{j=1}^{N_{\mathrm{bi}}}\mathbb{I}\!\left[s_j^{\mathrm{bi}} \ge \theta_{\mathrm{int}}\right] \tag{10-20}$$

Experiment `E10-17` quantifies both structures: fault coverage across four bug classes (tool logic, acoustic barge-in, loss/transcoding, edge phantom drift) climbs step-by-step from `25.0% → 50.0% → 75.0% → 100.0%` across Tiers 1–4. Meanwhile, an aggressive threshold (`0.35`) drives backchannel false stops to `45.0%`, a sluggish threshold (`0.80`) misses `60.0%` of real barge-ins, and balanced `0.55` holds false stops to **`5.0%`** with **`96.5%`** barge-in recall.

![Figure 121 Four-tier automated Voice Agent QA pyramid and dual-channel stereo forensics loop](../figures_en/fig121_concept_voice_agent_4tier_qa.png)

**How to read Figure 121 in three steps**:

1. **Read panel `(a)`'s 4-tier speech test pyramid (cost and runtime rise bottom-to-top)**: `Tier 1 · PR Unit Tests [ms · $0]` catches turn, tool, and rollback regressions via `pytest`; `Tier 2 · Local Synthetic CI [s · $0]` pushes real audio through zero-API-cost `Kokoro TTS + Moonshine ASR`; `Tier 3 · Adversarial Simulator [min · Moderate Cost]` injects noise, accents, and barge-in stress; `Tier 4 · Prod Edge Forensics [24/7 · Continuous Cost]` audits live production traffic continuously.
2. **Trace panel `(b)`'s single-clock dual-channel oracle & OTel attribution**: Recording user mic (`Ch0`) and agent speaker (`Ch1`) on one hardware clock eliminates cross-machine drift so an independent physical-energy meter measures exact true $L_{\mathrm{V2V}} = t_2 - t_1$ and barge-in overlap; joining OTel spans computes each hop's variance share **$s_m^{\mathrm{var}} = \operatorname{Var}(L_m) / \operatorname{Var}(L_{\mathrm{V2V}})$** to pinpoint whichever module inflates `p95`.
3. **Close the failure flywheel along the green bottom arrow**: Redacted production incident clips feed straight back into `Tier 1 / Tier 2` regression suites so fixed bugs stay dead permanently.

#### Hierarchical OpenTelemetry Tracing & Independent Edge Stereo Forensics

Production observability cross-verifies **server-side code telemetry** against **edge acoustic ground truth**:

1. **Hierarchical OpenTelemetry (OTel) Span Trees**: LiveKit Agents (aligned with OTel GenAI conventions and automatic `lk.pii.*` scrubbing) and Pipecat (`setup_tracing()`) export structured traces to Langfuse, Arize Phoenix, or Datadog. On our **"flight rebooking"** call, one complete turn span tree looks like this:

    ```text
    voice_session (codec=opus, room=flight_9021)
     └─ conversation_turn #1 (v2v_otel=450 ms, s_var_top=llm:48%)
         ├─ vad.end_of_speech        [0–90 ms]
         ├─ stt.final                [90–185 ms]  "Reschedule tomorrow's flight to 10 AM"
         ├─ memory.prefetch_lookup   [185–186 ms] speculative_hit=true (1 ms!)
         ├─ llm.generate             [186–340 ms] cached_tokens=4200, tool=search_flight
         └─ tts.synthesize           [340–450 ms] chars_gen=110, chars_played=34 (waste=223%)
    ```

2. **Edge Dual-Channel Stereo Forensics & Independent Energy Clock**: Server OTel suffers one fundamental physical blind spot—the server only knows when bytes hit its NIC, never **when sound actually exits the caller's speaker** after WAN transit, adaptive jitter buffering, and OS audio rendering, nor can it independently disprove phantom transcripts.

Production acceptance tests record **dual-channel stereo ground truth** at the edge media bridge: **Left (`Ch0`)** captures pure post-AEC/NS user uplink (exactly what the model heard), while **Right (`Ch1`)** captures pure agent downlink (exactly what played prior to interruption flush). An offline **independent frame-energy judge** (`10 ms` hop) extracts three irrefutable physical metrics plus the server blind-spot gap:

$$\begin{aligned}
L_{\mathrm{V2V}}^{\mathrm{true}} &= t_{\mathrm{on}}^{(\mathrm{Ch1},\,1)} - t_{\mathrm{off}}^{(\mathrm{Ch0},\,1)}, \qquad
\Delta_{\mathrm{blind}} = L_{\mathrm{V2V}}^{\mathrm{true}} - L_{\mathrm{V2V}}^{\mathrm{OTel}}, \\
T_{\mathrm{barge}}^{\mathrm{true}} &= t_{\mathrm{off}}^{(\mathrm{Ch1},\,1)} - t_{\mathrm{on}}^{(\mathrm{Ch0},\,2)}, \qquad
T_{\mathrm{ovl}} = \Delta t_{\mathrm{hop}} \sum_{m} \mathbb{I}\!\left[E_m^{(\mathrm{Ch0})} \ge \theta_E \;\land\; E_m^{(\mathrm{Ch1})} \ge \theta_E\right].
\end{aligned} \tag{10-21}$$

Experiment `E10-18` synthesizes a `3.0 s` `16 kHz` forensic clip: user speech spans `[0.20, 0.90] s`, server OTel logs first-byte dispatch at `1.35 s` (claiming `450.0 ms` V2V), yet hidden client jitter delays acoustic onset until `1.46 s`; user barge-in starts at `2.10 s` and agent audio stops at `2.32 s`. The independent judge measures true V2V at **`560.0 ms`**, pinpointing the **`110.0 ms`** server OTel blind spot alongside **`220.0 ms`** true barge-in stop latency and overlap duration.

<a id="omni-mini-7"></a>

> **🔧 Omni-Mini Zero-GPU Station 7 / 9 (Day 10 Milestone · `played_ms` Context Rollback → HB-07 Stage A)**
> Building on [Station 6](09_full-duplex-dialogue.md#omni-mini-6), reach the first full-system milestone of the 14-day track: truncate unplayed phantom tokens at exact client `played_ms` boundaries and connect straight into the zero-GPU [HB-07 Stage A Capstone](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md#sec-2-4) (`ch12`).
>
> - **Verify reference oracle**: `python3 -m codes.chapters.ch12.chapter12_experiments --exercise E10-09`
> - **Zero-leakage student workspace**: Implement `todo_e12_01_v2v_latency_budget` and `todo_e12_09_played_ms_context_rollback` in `codes/chapters/ch12/student/stubs.py`, then run the 6 pure-CPU Stage A scripts in HB-07.
> - **Next stop**: Bring real prototype pain points (voice tax and duration bias) into post-training alignment at [Chapter 12 · Station 8a](12_multimodal-sft-and-preference.md#omni-mini-8a).

---

<a name="sec-10-6"></a>

## 10.6 Failure-Boundary Summary & 18 Zero-GPU Exercises (E10-01 – E10-18)

<a name="sec-10-6-1"></a>

### 10.6.1 Chapter Engineering Failure-Boundary Reference Table

The table below condenses all eight core mechanisms from this chapter into one-sentence falsifiable failure boundaries and remedies for design reviews and live triage:

| System Mechanism | Operating Premise | One-Sentence Falsifiable Failure Boundary | Engineering Remedy / Alternative |
|---|---|---|---|
| **Summing per-hop medians for SLA** | Near-zero-variance LAN rough estimates only | Across 8 right-skewed hops, summed P50 sits under `800 ms` while true P95 exceeds `920 ms` and SLA pass rate falls below `50%` | Validate via shifted log-normal Monte Carlo and edge stereo `P95/P99`; reduce hop count |
| **WebSocket (TCP) for last-mile audio** | Low-loss datacenter server-to-server links only | Under `5%` wireless loss, TCP RTO HoL blocking inflates P95 past `3×` and induces dozens of audible stalls | Enforce WebRTC (UDP + Opus PLC) on the last mile and monitor against TURN-over-TCP fallback |
| **PSTN `3.4 kHz` & Bluetooth HFP 1.5 CVSD** | Basic narrowband speech compatibility only | The `3.4 kHz` brick wall zeroes `4–8 kHz` fricative energy, causing spelled-code confusion and emotion blindness | Deploy telephony-tuned ASR, verbal read-back, and RFC 4733 DTMF; negotiate G.722/Opus/LC3-SWB when supported |
| **WebAudio straight to `audioContext.destination`** | Headphone-only playback with zero speaker leakage | Triggers Chromium Bug 687574 severing browser AEC3 reference; `>50%` of speakerphone frames cause self-interruption loops | Play via native WebRTC tracks or route through `MediaStreamAudioDestinationNode` to an unmuted `<audio>` element |
| **Streaming voice without playout rollback** | Half-duplex push-to-talk with no barge-in | At `RTF = 0.15`, mid-turn barge-in leaves up to `75%` unheard phantom text, causing false "as I just told you" replies | Enforce `conversation.item.truncate` (`audio_end_ms`) or Twilio `clear` + `mark` truncation |
| **Async slow tools / dual-brain without fencing** | Strictly blocking serial single-turn QA only | After user redirection or cancellation, stale callbacks speak outdated answers aloud and collide with new tasks | Enforce Gander `TaskLedger` execution-generation fencing (Eq. `(10-2)`) plus write-operation approval gates |
| **Dynamic prefixes or uncompressed S2S** | Little history to resend in short calls | In `E10-13` the 10-turn cost with all misses is `3.52×` the cached cost. Recalculate if the turn count changes. | Keep shared prefixes stable, monitor actual hit rates and compress history when needed |
| **Self-hosting FP16 duplex GPUs below break-even** | Hard non-financial residency/compliance mandates only | Single-H100 FP16 holds only `4–5` continuous duplex streams (`$0.037/min` pre-labor), while 2-GPU HA at `50k min/mo` hits `$0.102/min` | Validate PMF on APIs; migrate to decoupled FP8 `vLLM-Omni` after crossing `347k–1.119M min/mo` |

<a name="sec-10-6-2"></a>

### 10.6.2 18 Zero-GPU Exercises (E10-01 – E10-18)

All 18 exercises run deterministically in pure NumPy with zero GPU dependencies. Core algorithms live in [`latency_simulator.py`](../codes/chapters/ch12/core/latency_simulator.py) and [`turn_rollback_memory.py`](../codes/chapters/ch12/core/turn_rollback_memory.py), driven by [`chapter12_experiments.py`](../codes/chapters/ch12/chapter12_experiments.py), with 6 audio fixtures synthesized by [`generate_ch12_audio.py`](../codes/chapters/ch12/examples/generate_ch12_audio.py). Run from repository root to verify all 18 outputs and WAV checksums in `<0.5 s`:

```bash
.venv/bin/python -m codes.chapters.ch12.chapter12_experiments --lang en
.venv/bin/python -m codes.chapters.ch12.examples.generate_ch12_audio --check
```

All 18 exercises are organized along a progressive four-tier roadmap from hand-worked intuition to production cost accounting. Each exercise provides a self-contained prompt plus spoiler-free collapsible hints and worked solutions—try working out the math or running the script before expanding:

| Four-Tier Learning Roadmap | Exercise IDs | Scope & Core Training Objectives |
|---|---|---|
| **Tier 1 · Warm-Up Intuition** | `E10-01`, `E10-03`, `E10-06`, `E10-12` | Build intuition for architecture latency floors, speculative chunking savings, the `3.4 kHz` narrowband brick wall, and cascaded receipt shares |
| **Tier 2 · Core Transport & Front-End Derivations** | `E10-02`, `E10-04`, `E10-05`, `E10-07`, `E10-08` | Master right-skewed tail amplification, WebRTC vs. TCP HoL blocking, causal PLC, $\mu$-law companding, and NLMS AEC |
| **Tier 3 · Tool Rollback & Unit Economics** | `E10-09`, `E10-10`, `E10-13`–`E10-15` | Master millisecond phantom rollback, three-policy async tool scheduling, $O(K^2)$ billing blowups, and H100 break-even math |
| **Tier 4 ★ · Dual-Brain, Memory & QA Forensics** | `E10-11`, `E10-16`–`E10-18` | Dive into Gander `TaskLedger` fencing, sub-100 ms speculative memory, 4-tier voice QA, and edge stereo forensics |

<a id="e10-01"></a>

#### E10-01: `[Warm-Up · Hand Calculation]` Median Latency Budgets Across Three Voice Agent Paradigms

Using the shifted log-normal hop model $L_i = f_i + \mathrm{LogNormal}(\ln m_i, \sigma_i)$ (per-hop median $f_i + m_i$), consider three production stacks with $(f_i, m_i)$ budgets in $\mathrm{ms}$:

- **Typical 8-hop cascade**: capture/AEC $(20, 10)$, uplink $(20, 20)$, VAD/semantic EOT $(90, 70)$, ASR finalization $(60, 75)$, LLM TTFT $(90, 100)$, clause chunking $(25, 30)$, TTS TTFB $(60, 60)$, downlink jitter/render $(30, 25)$.
- **Optimized 7-hop cascade**: $(15, 5)$, $(15, 10)$, $(50, 40)$, $(50, 45)$, $(15, 15)$, $(40, 30)$, $(25, 15)$.
- **Native 4-hop S2S**: capture/uplink $(30, 15)$, native endpointer $(30, 30)$, end-to-end TTFA $(90, 60)$, downlink render $(25, 15)$.

Compute the sum of per-hop medians for all three paradigms and the percentage latency reduction achieved by Native S2S over the typical cascade.

<details>
<summary>💡 Hint</summary>

Each hop's median is simply its floor $f_i$ plus its excess median $m_i$. Add the two numbers inside each parenthesis first, then sum across every chain and compare ratios.

</details>

<details>
<summary>🔑 Key Step</summary>

1. **Sum of per-hop medians $\sum_i (f_i + m_i)$**:
   - **Typical cascade (8 hops)**: $30 + 40 + 160 + 135 + 190 + 55 + 120 + 55 = \mathbf{785.0\ \mathrm{ms}}$;
   - **Optimized cascade (7 hops)**: $20 + 25 + 90 + 95 + 30 + 70 + 40 = \mathbf{370.0\ \mathrm{ms}}$;
   - **Native S2S (4 hops)**: $45 + 60 + 150 + 40 = \mathbf{295.0\ \mathrm{ms}}$.

</details>

<details>
<summary>✅ Final Answer</summary>

1. **Relative latency reduction**: $1 - 295.0 / 785.0 = 490.0 / 785.0 = \mathbf{62.42\%}$.
2. **Takeaway & common pitfall**: Native S2S wins primarily by removing text finalization and inter-module serialization hops rather than magic single-step speed. Never promise this sum of medians as production `P50` or `P95`—see the stark reversal in `E10-02`.

</details>

<a id="e10-02"></a>

#### E10-02: `[Core · Hand + Zero-GPU Sim]` V2V Critical-Path Tail Amplification & SLA Compliance

Continuing `E10-01`, assign the 8-hop typical cascade per-hop log-standard deviations $\sigma_i = 0.25, 0.30, 0.35, 0.35, 0.40, 0.30, 0.35, 0.30$. Use Eqs. `(10-3)`–`(10-4)` to compute the analytical expected total latency of the typical cascade, then run 6,000 Monte Carlo trials in `chapter12_experiments.py` to compare `P50`, `P95`, `P99`, and SLA pass rates across all three paradigms.

<details>
<summary>💡 Hint</summary>

Recall the shifted log-normal hop mean $\mu_i = f_i + m_i \exp(\sigma_i^2 / 2)$: whenever $\sigma_i > 0$, $\exp(\sigma_i^2 / 2) > 1$, so every hop's mean systematically exceeds its median due to the right tail.

</details>

<details>
<summary>🔑 Key Step</summary>

1. **Analytical mean (Eqs. `(10-3)`–`(10-4)`)**: Summing $f_i + m_i \exp(\sigma_i^2 / 2)$ across all 8 hops gives $\mathbb{E}[L_{\mathrm{V2V}}] = \mathbf{810.0\ \mathrm{ms}}$—already `25.0 ms` above the `785.0 ms` median sum, closely matching the 6,000-trial simulated mean of `809.5 ms`.
2. **Quantile comparison across paradigms**: Run 6,000 shifted log-normal trials per topology to compute simulated `P50 / P95 / P99` and SLA pass rates in the table below.

</details>

<details>
<summary>✅ Final Answer</summary>

| Paradigm | Sum of Medians | Sim `P50` | Sim `P95` | Sim `P99` | Target SLA Pass Rate |
|---|---:|---:|---:|---:|---:|
| **Typical cascade (8 hops)** | $785.0\ \mathrm{ms}$ | $802.8\ \mathrm{ms}$ | $927.6\ \mathrm{ms}$ | $995.8\ \mathrm{ms}$ | $\le 800\ \mathrm{ms}$: $48.25\%$ |
| **Optimized cascade (7 hops)** | $370.0\ \mathrm{ms}$ | — | $421.4\ \mathrm{ms}$ | — | Well under $800\ \mathrm{ms}$ |
| **Native S2S (4 hops)** | $295.0\ \mathrm{ms}$ | $297.8\ \mathrm{ms}$ | $343.9\ \mathrm{ms}$ | — | $\le 500\ \mathrm{ms}$: $100.0\%$ |

1. **Takeaway & common pitfall**: Typical cascade `P95 / median sum = 927.6 / 785.0 = 1.182×`, causing over half of turns to breach an `800 ms` SLA despite an apparently safe median sum. Always sign off on end-to-end `P95 / P99`.

</details>

<a id="e10-03"></a>

#### E10-03: `[Warm-Up · Hand Calculation]` Speculative Pre-Generation & First-Clause Streaming Chunking

A cascaded pipeline has baseline latency $680.0\ \mathrm{ms}$ and LLM $\mathrm{TTFT} = 190.0\ \mathrm{ms}$. An eager end-of-turn trigger fires $T_{\mathrm{lead}} = 160.0\ \mathrm{ms}$ early with discarded-speculation cost factor $r_{\mathrm{spec}} = 0.65$. Compute expected latency savings and LLM compute multiplier at false-resume rates $p_{\mathrm{res}} = 10\%$ and $25\%$.

Separately, for an LLM emitting $35\ \mathrm{words/s}$, TTS $\mathrm{TTFB} = 100.0\ \mathrm{ms}$, $\mathrm{RTF} = 0.15$, and speaking rate $2.6\ \mathrm{words/s}$, compare 4-word first-clause vs. 14-word full-sentence TTFA and verify seamless handoff.

<details>
<summary>💡 Hint</summary>

To verify gap-free handoff, compare how long the opening 4 words play aloud ($4 / 2.6\ \mathrm{s}$) against how long generating plus synthesizing the remaining 10 words takes ($10/35 + 0.15 \times 10/2.6\ \mathrm{s}$). Whenever playback exceeds ready time, the join is seamless.

</details>

<details>
<summary>🔑 Key Step</summary>

1. **Speculative pre-generation (Eq. `(10-6)`)**: Because $T_{\mathrm{lead}} = 160.0 < 190.0\ \mathrm{ms}$, each hit saves `160.0 ms`:
   - At $p_{\mathrm{res}} = 0.10$: expected savings $(1 - 0.10) \times 160.0 = \mathbf{144.0\ \mathrm{ms}}$, compute multiplier $1 + 0.10 \times 0.65 = \mathbf{1.065\times}$;
   - At $p_{\mathrm{res}} = 0.25$: expected savings $(1 - 0.25) \times 160.0 = \mathbf{120.0\ \mathrm{ms}}$, compute multiplier $1 + 0.25 \times 0.65 = \mathbf{1.1625\times}$.
2. **First-clause chunking (Eq. `(10-7)`)**:

$$\mathrm{TTFA}_{\mathrm{clause}} = \frac{4}{35}\times 1000 + 100.0 = 214.3\ \mathrm{ms}, \qquad
\mathrm{TTFA}_{\mathrm{sent}} = \frac{14}{35}\times 1000 + 100.0 = 500.0\ \mathrm{ms}$$

</details>

<details>
<summary>✅ Final Answer</summary>

1. **Seamless handoff check**: Net TTFA savings equal $500.0 - 214.3 = \mathbf{285.7\ \mathrm{ms}}$. The opening 4 words play for $4 / 2.6 \times 1000 = \mathbf{1{,}538.5\ \mathrm{ms}}$, effortlessly hiding the **`862.6 ms`** (`285.7 ms` LLM + `576.9 ms` TTS) required to prepare the remaining 10 words.

2. **Takeaway**: Pairing these two pure-software optimizations removes over `400 ms` from cascade latency for under `17%` extra cheap text compute.

</details>

<a id="e10-04"></a>

#### E10-04: `[Core · Zero-GPU Sim]` WebRTC (UDP) vs. WebSocket (TCP HoL Blocking) Under Packet Loss

Stream 1,500 audio frames ($20\ \mathrm{ms}$ each) over a link with $40.0\ \mathrm{ms}$ one-way transit and $8.0\ \mathrm{ms}$ jitter standard deviation. WebRTC uses a fixed $40.0\ \mathrm{ms}$ jitter buffer plus PLC; WebSocket uses ordered TCP with a $200.0\ \mathrm{ms}$ initial RTO and exponential backoff. Run `chapter12_experiments.py` to compare `P95`, `P99`, and playback freezes (inter-delivery gap $> 50\ \mathrm{ms}$) at $2\%$ and $5\%$ random loss.

<details>
<summary>💡 Hint</summary>

Compare against Figure 149: WebRTC conceals missing frames locally without waiting for retransmits, so playout delay equals one-way transit plus jitter buffer. TCP stalls a dozen healthy frames behind every dropped packet for at least one full RTO.

</details>

<details>
<summary>🔑 Key Step</summary>

1. **WebRTC (UDP)**: Dropped or late frames are concealed locally via PLC, locking playout latency at $40.0 + 40.0 = \mathbf{80.0\ \mathrm{ms}}$—even at `5%` loss, `P95` stays flat at **`80.0 ms`**.

</details>

<details>
<summary>✅ Final Answer</summary>

1. **WebSocket (TCP HoL blocking)**:
   - **At `2%` loss**: TCP `P95` climbs to **`208.0 ms`** (`2.60×` WebRTC);
   - **At `5%` loss**: TCP `P95` jumps to **`248.0 ms`** (**`3.10×`** WebRTC), `P99` hits **`353.6 ms`**, and the 30-second stream suffers **`61` audible freezes**.

</details>

<a id="e10-05"></a>

#### E10-05: `[Core · Zero-GPU Sim]` Opus 20 ms Burst Packet Loss: Zero-Fill vs. Causal Linear PLC

Apply $5\%$ bursty packet loss (burst continuation probability `0.35`, dropping 6 frames out of 128) to a 40,960-sample, `16 kHz` wideband speech probe segmented into $20\ \mathrm{ms}$ frames. Run `simulate_packet_loss_plc` (Eq. `(10-8)`) to compare naive zero-fill against autocorrelation-gated causal pitch extrapolation with boundary crossfading on SNR, Log-Spectral Distance (LSD), and boundary click MSE.

<details>
<summary>💡 Hint</summary>

Why split voiced and unvoiced branches? Periodic vowels extrapolate cleanly by repeating pitch cycle $\hat{T}_0$, whereas noise-like fricatives (`/s/`) develop a harsh metallic buzz if repeated periodically and must decay exponentially instead.

</details>

<details>
<summary>🔑 Key Step</summary>

1. **Quantitative comparison**:

| Concealment Policy | Lost Frames | Waveform SNR ($\uparrow$) | Log-Spectral Distance ($\downarrow$) | Boundary Click MSE Reduction |
|---|---:|---:|---:|---:|
| **Naive zero-fill** | $6$ | $13.50\ \mathrm{dB}$ | $0.79\ \mathrm{dB}$ | Baseline |
| **Causal linear PLC** | $6$ | $14.50\ \mathrm{dB}$ | $0.46\ \mathrm{dB}$ | $75.46\%$ reduction |

</details>

<details>
<summary>✅ Final Answer</summary>

1. **Takeaway & common pitfall**: A `+1.00 dB` waveform SNR gain looks modest on paper, yet cutting LSD from `0.79` to `0.46 dB` and slashing boundary click MSE by **`75.46%`** (`92.70%` on the companion WAV pair) transforms perceived smoothness—audition `ch12_loss5_zerofill.wav` vs. `ch12_loss5_linear_plc.wav` directly.

</details>

<a id="e10-06"></a>

#### E10-06: `[Warm-Up · Zero-GPU Sim]` Bluetooth HFP/SCO & PSTN 3.4 kHz Fricative Destruction Audit

Using the `16 kHz` wideband probe from `E10-05` (containing `[4.5, 6.6] kHz` voiceless fricative bursts), measure the spectral energy share inside `[3.8, 7.6] kHz`. Then filter through Bluetooth HFP 1.6 mSBC (`[50, 7000] Hz`) and PSTN G.711 / HFP 1.5 CVSD (`[300, 3400] Hz`), computing fricative survival rates and attenuation in $\mathrm{dB}$.

<details>
<summary>💡 Hint</summary>

Compare the fricative burst band `[4.5, 6.6] kHz` directly against each channel's upper cutoff (`7.0 kHz` vs. `3.4 kHz`)—you can predict both survival numbers before even running the script.

</details>

<details>
<summary>🔑 Key Step</summary>

1. **Original fricative share**: Exactly **`18.86%`** of the clean wideband probe's energy resides in `[3.8, 7.6] kHz`.

</details>

<details>
<summary>✅ Final Answer</summary>

1. **Channel truncation comparison**:
   - **Bluetooth HFP 1.6 mSBC (`7 kHz` wideband)**: Passband fully covers the sibilant burst, retaining **`100.0%`** of fricative energy;
   - **PSTN G.711 & Bluetooth HFP 1.5 CVSD (`3.4 kHz` narrowband)**: The `3.4 kHz` brick wall wipes out the band completely, dropping survival to **`0.0%`** (**`-112.76 dB` at the numerical floor** attenuation).

</details>

<a id="e10-07"></a>

#### E10-07: `[Core · Hand + Zero-GPU Sim]` ITU-T G.711 $\mu$-Law Companding vs. 8-Bit Linear PCM

Using Eq. `(10-9)`, apply symmetric mid-tread 8-bit ITU-T $\mu$-law companding ($\mu = 255$) and 8-bit uniform linear PCM to an `8 kHz`, `440 Hz` sinusoid at two levels: a loud vowel (`-6.0 dBFS`, amplitude `0.50`) and a soft consonant (`-32.0 dBFS`, amplitude `0.025`). Compute all four SQNR values and $\mu$-law's quiet-speech advantage.

<details>
<summary>💡 Hint</summary>

Uniform quantization holds noise power constant, so every `6 dB` drop in signal level loses `6 dB` of SQNR. Logarithmic companding stretches small amplitudes near zero, allocating far finer steps to soft consonants.

</details>

<details>
<summary>🔑 Key Step</summary>

1. **Hand-worked mapping**: Amplitude $x = 0.025$ maps via Eq. `(10-9)` to $F(0.025) = \ln(1 + 255 \times 0.025) / \ln 256 \approx 0.360$, granting `14.4×` as many quantization levels as linear PCM.
2. **Four-way SQNR comparison**: Evaluate 8-bit linear PCM vs. $\mu$-law SQNR at $-6.0$ and $-32.0\ \mathrm{dBFS}$ to produce the table below.

</details>

<details>
<summary>✅ Final Answer</summary>

| Signal Level | 8-Bit Linear PCM SQNR | 8-Bit $\mu$-Law SQNR | $\mu$-Law Advantage |
|---|---:|---:|---:|
| **Loud vowel ($-6.0\ \mathrm{dBFS}$)** | $43.60\ \mathrm{dB}$ | $38.96\ \mathrm{dB}$ | $-4.64\ \mathrm{dB}$ |
| **Soft consonant ($-32.0\ \mathrm{dBFS}$)** | $18.74\ \mathrm{dB}$ | $36.23\ \mathrm{dB}$ | **$+17.48\ \mathrm{dB}$** |

1. **Takeaway & common pitfall**: Across a `26 dB` level drop, linear PCM loses `24.86 dB` SQNR while $\mu$-law slips only `2.73 dB`, winning by **`+17.48 dB`** on quiet consonants. Treating raw telephony $\mu$-law bytes as linear PCM causes severe distortion.

</details>

<a id="e10-08"></a>

#### E10-08: `[Core · Zero-GPU Sim]` Chromium Bug 687574 Echo Self-Barge-In & NLMS Convergence

Simulate a 1-second hands-free clip where the far-end agent speaks and the near-end user stays silent, with echo delay `24.0 ms`, main-path gain `0.40`, and VAD threshold `0.045` RMS. Compare false self-barge-in frame rates at `ERLE = 0 dB` (Chromium Bug 687574) vs. `ERLE = 22.0 dB` (healthy AEC3). Also run 48-tap `4 kHz` NLMS (Eq. `(10-12)`, step `0.18`) for 2 seconds over a three-path echo channel and compare initial vs. final `250 ms` ERLE.

<details>
<summary>💡 Hint</summary>

`22 dB` attenuation scales echo amplitude by $10^{-22/20} \approx 0.0794$. From cold start $\mathbf{w}[0] = \mathbf{0}$, adaptive weights have not yet learned the room impulse response during the opening `250 ms`, keeping early ERLE far lower than steady state.

</details>

<details>
<summary>🔑 Key Step</summary>

1. **Unreferenced echo vs. healthy AEC3**:
   - **No reference (`0 dB` ERLE)**: Fully **`53.19%`** of far-end frames trip VAD, trapping the agent in an infinite self-barge-in loop;
   - **Active AEC3 (`22.0 dB` ERLE)**: Echo amplitude scales down to `0.0794×`, dropping false triggers to **`0.0%`**.

</details>

<details>
<summary>✅ Final Answer</summary>

1. **48-tap NLMS cold-start convergence**: Opening `250 ms` transient ERLE averages only **`8.94 dB`**, before converging to **`29.11 dB`** over the final `250 ms`.

</details>

<a id="e10-09"></a>

#### E10-09: `[Core · Hand Calculation]` Faster-than-Real-Time Phantom Context & Millisecond Rollback

An agent prepares a 24-word reservation confirmation (`110` non-space synthesized characters total; first 6 words contain `34` characters; `333.3 ms` per word; one Twilio `mark` every 4 words) via streaming TTS at $\mathrm{RTF} = 0.15$. The caller barges in after `2,150.0 ms` of client playback; freeze that reply's playback cursor and acknowledgments so both policies read one snapshot (starting a fresh tracker for the next reply). Using Eqs. `(10-10)` and `(10-11)`, compute total duration, synthesis wall time, unplayed buffered audio, naive phantom-word share, retained words under OpenAI `audio_end_ms` vs. Twilio `mark`, and single-turn TTS waste ratio.

<details>
<summary>💡 Hint</summary>

Check word 7's played coverage: words 1–6 end at $6 \times 333.3 = 1{,}999.8\ \mathrm{ms}$. Test whether the remaining $2{,}150.0 - 1{,}999.8 = 150.2\ \mathrm{ms}$ reaches half a word (`50%`). To audit leakage, intersect the token positions actually written back with those marked for removal, or report unmeasured if write-back history is unobserved.

</details>

<details>
<summary>🔑 Key Step</summary>

1. **Duration & pre-buffer ledger**: Total duration is $24 \times 333.3 = \mathbf{7{,}999.2\ \mathrm{ms}}$; synthesis finishes in $7{,}999.2 \times 0.15 = \mathbf{1{,}199.9\ \mathrm{ms}}$; at `2,150.0 ms` barge-in, $7{,}999.2 - 2{,}150.0 = \mathbf{5{,}849.2\ \mathrm{ms}}$ sits unplayed in the buffer.

</details>

<details>
<summary>✅ Final Answer</summary>

1. **Rollback granularity comparison (Eq. `(10-10)`)**:
   - **OpenAI `audio_end_ms` ($\theta_{\mathrm{cov}} = 50\%$)**: Word 6 ends at `1,999.8 ms` (kept); word 7 plays only $(2{,}150.0 - 1{,}999.8) / 333.3 = 45.1\% < 50\%$ (pruned) $\implies$ retains **`6` words**, `0` phantom words;
   - **Twilio `mark` rollback**: `m0` (words 1–4) finishes at `1,333.2 ms` (acked), while `m1` (words 5–8, ending `2,666.4 ms`) is unacked $\implies$ conservatively retains **`4` words**, `0` phantom words.
2. **Naive phantom ratio & TTS waste (Eq. `(10-11)`)**: Without rollback, 18 unheard words persist in history—a **`75.0%`** phantom-word share (unplayed duration share $(7999.2 - 2150.0)/7999.2 = 73.1\%$). Single-turn TTS waste reaches $(110 - 34) / 34 = \mathbf{223.53\%}$.

</details>

<a id="e10-10"></a>

#### E10-10: `[Core · Hand Walkthrough]` Asynchronous Non-Blocking Tool Scheduling & Timeout Fillers

While the agent is actively speaking, four async background tools launch in parallel:

- `c_crm`: starts at $t = 0\ \mathrm{ms}$, policy `SILENT`, resolves at $450\ \mathrm{ms}$;
- `c_flight`: starts at $t = 100\ \mathrm{ms}$, policy `WHEN_IDLE`, resolves at $900\ \mathrm{ms}$;
- `c_fraud`: starts at $t = 200\ \mathrm{ms}$, policy `INTERRUPT`, resolves at $1100\ \mathrm{ms}$;
- Slow query `c_slow`: starts at $t = 1200\ \mathrm{ms}$, policy `WHEN_IDLE`, filler timeout threshold $1500\ \mathrm{ms}$.

Trace the scheduler's exact action at each callback, at $t = 2800\ \mathrm{ms}$ filler polling, and at $t = 3000\ \mathrm{ms}$ utterance completion.

<details>
<summary>💡 Hint</summary>

Map `SILENT` (write quietly to context), `WHEN_IDLE` (queue until end-of-sentence), and `INTERRUPT` (preempt speech immediately) onto the timeline, then check whether each in-flight tool has waited at least `1500 ms` at `t = 2800 ms`.

</details>

<details>
<summary>🔑 Key Step</summary>

1. **`450 ms` (`c_crm`, `SILENT`)**: Written silently into background state—neither interrupts nor queues speech.

</details>

<details>
<summary>✅ Final Answer</summary>

1. **`900 ms` (`c_flight`, `WHEN_IDLE`)**: Because the agent is mid-sentence, the result queues until playback finishes.
2. **`1100 ms` (`c_fraud`, `INTERRUPT`)**: High-priority fraud alert preempts speech immediately and announces aloud.
3. **`2800 ms` filler watchdog**: `c_slow` has waited $2800 - 1200 = 1600 \ge 1500\ \mathrm{ms}$, so only `c_slow` emits a transitional holding filler.
4. **`3000 ms` sentence completion**: Once the agent becomes idle, queued `c_flight` flushes automatically.

</details>

<a id="e10-11"></a>

#### E10-11: `[Challenge ★ · Hand Walkthrough]` Gander Cerebellum–Brain Primitives & `TaskLedger` Generation Fencing

In Gander's dual-brain architecture, the cerebellum launches a background `flight_search` task via `task_start` (initial generation $g = 1$). The caller then asks a side question about baggage (`task_send(mode=fork)`), followed by switching to Wednesday nonstops (`task_send(mode=main)`). Afterwards, a stale worker ($r = 1$) replies before the fresh worker ($r = 2$). Using Eq. `(10-2)`, trace the generation counter and adjudicate both deliveries; then use Eq. `(10-1)` to count control values and the total text-token budget $N_{\mathrm{tot}} = \sum_t N_t$ over the 10-second trace below.

10-second trace (one chunk per second; the number after the colon is $N_t$ for that chunk): `listen:0`, `speak:8`, `speak:4`, `listen:0`, `interrupt:0`, `speak:12`, `listen:0`, `speak:6`, `listen:0`, `speak:9`. At second 2 the cerebellum also sends one `task_start` over the dedicated special-token bypass.

<details>
<summary>💡 Hint</summary>

Check Eq. `(10-2)`: `fork` never bumps $g$ and passes via $b_{\mathrm{fork}} = 1$; `main` redirection increments authoritative generation to $g = 2$, forcing every late main callback with $r < g$ to evaluate to `0`.

</details>

<details>
<summary>🔑 Key Step</summary>

1. **Generation trace & admission gate (Eq. `(10-2)`)**:
   - `task_send(fork)`: read-only side branch leaves primary generation at $g = 1$;
   - `task_send(main)`: redirecting to Wednesday nonstops bumps authoritative generation to $g = 2$;
   - Callback verdicts: stale main reply $r = 1 \ne g = 2 \implies \mathcal{A} = \mathbf{0}$ (fenced and dropped); fresh reply $r = 2 = g = 2 \implies \mathcal{A} = \mathbf{1}$ (admitted to cerebellum for playback).

</details>

<details>
<summary>✅ Final Answer</summary>

1. **Chunk-structure accounting (Eq. `(10-1)`)**:
   - 10 chunks in total: `listen` 4, `speak` 5, `interrupt` 1;
   - $N_{\mathrm{tot}} = 0 + 8 + 4 + 0 + 0 + 12 + 0 + 6 + 0 + 9 = \mathbf{39}$ text tokens, with $N_t = 0$ in 5 chunks;
   - mean $N_t$ over `speak` chunks $= 39 / 5 = \mathbf{7.8}$;
   - $N_t$ is chosen by the model per chunk, so there is no fixed text-to-speech expansion ratio; `task_start` is not a control value and travels on the special-token bypass.

</details>

<a id="e10-12"></a>

#### E10-12: `[Warm-Up · Hand Calculation]` Cascaded Per-Minute Unit Economics & Barge-In TTS Tax

Under the standard 5-minute, 10-turn call profile (1,000-token system prompt, 100-token per-turn growth, 50 output tokens/turn; $40\%$ agent talk share at $850\ \mathrm{chars/min}$), apply Eq. `(10-13)` to compare two cascaded stacks:

- **Budget WebRTC**: STT `$0.0048/min`, LLM input/cached/output `$0.15 / $0.075 / $0.60` per 1M tokens, TTS `$0.030/1k chars`, WebRTC `$0.0015/min`, `20%` barge-in waste.
- **Standard PSTN**: STT `$0.0065/min`, LLM `$0.25 / $0.025 / $2.00` per 1M tokens, TTS `$0.040/1k chars`, telephony transport `$0.0125/min`, evaluated at both `20%` and `35%` barge-in waste.

<details>
<summary>💡 Hint</summary>

First compute heard characters per minute ($0.40 \times 850 = 340$), multiply by $(1 + \eta_{\mathrm{waste}})$ for billed TTS characters, and then sum STT + LLM + TTS + transport line by line.

</details>

<details>
<summary>🔑 Key Step</summary>

1. **Text & character totals**: Across 10 turns, text input totals $10 \times 1000 + 45 \times 100 = 14{,}500$ tokens (`1,900` uncached, `12,600` cached) with `500` output tokens. Heard speech averages `340 chars/min`, scaling to `408 chars/min` at `20%` waste and `459 chars/min` at `35%` waste.
2. **Three-tier cost breakdown (Eq. `(10-13)`)**: Sum per-minute STT, LLM, TTS, and transport line items for all three profiles in the table below.

</details>

<details>
<summary>✅ Final Answer</summary>

| Cascaded Profile | STT | LLM (Share) | TTS (Share) | Transport | Total per Minute |
|---|---:|---:|---:|---:|---:|
| **Budget WebRTC (`20%` waste)** | $\$0.0048$ | $\$0.00031$ ($1.62\%$) | $\$0.01224$ ($64.9\%$) | $\$0.0015$ | **$\$0.0188/\mathrm{min}$** |
| **Standard PSTN (`20%` waste)** | $\$0.0065$ | $\$0.00036$ ($1.00\%$) | $\$0.01632$ ($45.7\%$) | $\$0.0125$ | **$\$0.0357/\mathrm{min}$** |
| **Standard PSTN (`35%` high barge-in)** | $\$0.0065$ | $\$0.00036$ ($0.95\%$) | $\$0.01836$ ($48.7\%$) | $\$0.0125$ | **$\$0.0377/\mathrm{min}$** |

1. **Takeaway**: Text LLMs account for just `1%–2%` of cascaded spend; tightening TTS pre-buffering and migrating to direct SIP trunking saves far more than shrinking the text model.

</details>

<a id="e10-13"></a>

#### E10-13: `[Core · Hand Calculation]` Native S2S Quadratic Billing, Cache Busting & Two-Tier Models

Using `gpt-realtime-2.1` rates (audio in/cached/out `$32 / $0.40 / $64` per 1M tokens; text `$4 / $0.40 / $24` per 1M; 1,000-token system prompt), evaluate Eqs. `(10-14)`–`(10-15)` on a 5-minute call (`1,200` fresh audio input tokens, `2,400` audio output tokens, `40` text output tokens/turn):

1. Compare cached vs. cache-busted per-minute cost and surge multiplier over 10 turns;
2. Repeat with the same total audio split across 25 rapid turns (`48` audio in + `96` audio out + `16` text out per turn) when prefix caching breaks;
3. Contrast `mini` cached pricing (audio `$10/$0.30/$20`, text `$0.60/$0.06/$2.40`) and two-tier `gpt-live-1.1` (`$0.0500/min` active voice frontend—entering `$0.0200/min` standby only while WebRTC inference is paused—plus an assumed `$0.0080/min` for backend tokens).

<details>
<summary>💡 Hint</summary>

The engine is the triangular sum $\frac{K(K-1)}{2}\Delta_{\mathrm{hist}}$: splitting into 25 turns shrinks per-turn $\Delta_{\mathrm{hist}}$ to `2/5`, yet inflates re-send pair count $K(K-1)/2$ from `45` to `300` (`6.67×`)!

</details>

<details>
<summary>🔑 Key Step</summary>

1. **10 turns cached vs. busted**: With $\Delta_{\mathrm{hist}} = 360$, re-sent audio history totals $45 \times 360 = 16{,}200$ tokens:
   - **Cached**: history audio $\$0.0065$ + fresh/out audio $\$0.1920$ + text $\$0.0172$ = $\$0.2157$ $\implies$ **`$0.0431/min`**;
   - **Cache-busted**: history audio surges `80×` to `$0.5184`, and 9 uncached prompt repeats lift text to `$0.0496` $\implies$ `$0.7600` total, or **`$0.1520/min`** (**`3.52×`** surge).

</details>

<details>
<summary>✅ Final Answer</summary>

1. **10-turn cached vs. cache-busted baseline**: **`$0.0431/min`** cached vs. **`$0.1520/min`** cache-busted (**`3.52×`**).
2. **25 rapid turns cache-busted**: $\Delta_{\mathrm{hist}} = 48 + 96 = 144$, so re-sent history jumps to $300 \times 144 = 43{,}200$ tokens ($\$1.3824$) + fresh/out audio $\$0.1920$ + text $\$0.1096$ = $\$1.6840$ $\implies$ **`$0.3368/min`** (**`7.81×`** the cached 10-turn baseline!).
3. **Economy and two-tier examples.** Cached `mini` costs **`$0.0134/min`**, while continuous 10-turn `gpt-live-1.1` combines `$0.0500/min` active frontend with a fixed `$0.0080/min` backend allowance for **`$0.0580/min`**. The 10-minute, 20-turn script example also changes the backend prompt from 2,000 to 1,500 tokens and the output from 160 to 150 tokens per turn. Gemini 4 Live runs `$0.0540/min` versus `gpt-live-1.1` at `$0.0563/min` cached and `$0.0755/min` uncached.

</details>

<a id="e10-14"></a>

#### E10-14: `[Core · Hand + Zero-GPU Sim]` Uncached S2S Compounding, Sliding Compression & Video Surcharge

Consider an uncached S2S API (`gemini-3.8-live` / `gemini-4-live` shared-rate profile: audio `$3` in / `$12` out per 1M tokens; text `$0.75` in / `$4.50` out; 1,000-token system prompt). Each turn streams 30 s audio input (`750` tokens), 12 s audio output (`300` tokens), and `80` text output tokens at 2 turns/min. Using Eq. `(10-16)`, calculate:

1. Per-minute cost for 10 uncompressed turns (`5 min`) vs. 40 uncompressed turns (`20 min`);
2. Per-minute cost and percentage savings on the 40-turn call with `contextWindowCompression` (`trigger = 25,000`, `window = 8,000` tokens);
3. The extra per-minute video surcharge of adding `1 FPS` low-resolution video (official `70 tokens/frame`, or `2,100` video tokens per `30 s` turn at `$1.00/M`) to the 10-turn call.

<details>
<summary>💡 Hint</summary>

Per-turn history growth is $\Delta_{\mathrm{hist}} = 750 + 300 = 1{,}050$. Across 40 uncompressed turns, history resends $40 \times 39 / 2 = 780$ times, whereas sliding compression caps history in a sawtooth and reduces scaling from $O(K^2)$ to $O(K)$.

</details>

<details>
<summary>🔑 Key Step</summary>

1. **Uncompressed compounding**: Each 30-second turn adds `(750×3 + 300×12 + 1000×0.75 + 80×4.5)/10⁶ = $0.00696` fresh cost plus `1,050` replayed media tokens per prior turn, giving closed-form `0.01392 + 0.00315 × (K − 1)` dollars/min.
   - **5 min (10 turns)**: Re-sent audio history $45 \times 1{,}050 = 47{,}250$ tokens $\implies$ **`$0.0423/min`** (exact `0.04227`; the `25,000→8,000` window has not triggered yet, whereas a tight `5,200→3,100` window cuts this to `0.02904`);
   - **20 min (40 turns)**: Re-sent audio jumps to $780 \times 1{,}050 = 819{,}000$ tokens (`$2.457`, `89.8%` of total spend) $\implies$ **`$0.1368/min`**.

</details>

<details>
<summary>✅ Final Answer</summary>

1. **40 turns with sliding compression**: Triggering above `25,000` compacts media history back to `7,000` tokens, trimming re-sent audio to `527,450` tokens and pulling cost back to **`$0.0930/min`**—saving **`31.98%`**.
2. **`1 FPS` low-resolution video tax**: At `1 FPS × 70 = 2,100` video tokens per `30 s` turn, fresh plus re-sent video over 10 turns totals $(10 + 45) \times 2{,}100 = 115{,}500$ tokens (`$0.1155`), adding **`+$0.0231/min`**.

</details>

<a id="e10-15"></a>

#### E10-15: `[Core · Hand Calculation]` Self-Hosted H100 Bandwidth Ceiling & Monthly Break-Even Scale

One rented cloud H100 `80 GiB` SXM costs `$3.50/h`, with `3.35 TB/s` peak HBM3 bandwidth (`65%` effective utilization) and $U_{\mathrm{eff}} = 35\%$ diurnal utilization. Applying Eqs. `(10-17)`–`(10-18)`, compute:

1. Single-pass read time for `13.69 GiB` binary (`14.7 GB` decimal) FP16 weights;
2. Diurnal pure-compute cost per minute for continuous full-duplex PersonaPlex (`4.5` streams/GPU) vs. decoupled FP8 `vLLM-Omni` (`42` streams/GPU), plus the 2-GPU HA floor ($N_{\mathrm{HA}} = 2$, `730 h/mo`) at `50,000 min/mo`;
3. Monthly break-even volumes $M^*$ against `$0.060`, `$0.035`, and `$0.020/min` APIs given $F_{\mathrm{ops}} = \$15{,}000/\mathrm{mo}$ fixed MLOps overhead and `$0.006/min` variable self-hosting cost.

<details>
<summary>💡 Hint</summary>

Separate transport from compute. Solve the metered and reserved branches, then take the larger volume.

</details>

<details>
<summary>🔑 Key Step</summary>

1. **Single weight-read floor (Eq. `(10-17)`)**: Effective bandwidth $3.35 \times 1000 \times 0.65 = 2{,}177.5\ \mathrm{GB/s}$, giving $14.7 / 2177.5 \times 1000 = \mathbf{6.75\ \mathrm{ms}}$.

</details>

<details>
<summary>✅ Final Answer</summary>

1. **Pure compute unit cost & low-volume HA floor**:
   - Continuous duplex FP16: $3.50 / (60 \times 4.5 \times 0.35) = \mathbf{\$0.0370/\mathrm{min}}$;
   - Decoupled FP8 `vLLM-Omni`: $3.50 / (60 \times 42 \times 0.35) \approx \mathbf{\$0.0040/\mathrm{min}}$;
   - 2-GPU HA floor at `50,000 min/mo`: $(2 \times 3.50 \times 730) / 50{,}000 = 5{,}110 / 50{,}000 = \mathbf{\$0.1022/\mathrm{min}}$.
2. **Two-GPU floor.** Infer $c_{\mathrm{trans}}=0.006-c_{\mathrm{comp}}$ using $c_{\mathrm{comp}}=3.50/(60\times 42\times 0.35)$ and set $H_{\mathrm{HA}}=5{,}110$. The second branch binds for all tiers; divide 20,110 by $c_{\mathrm{API}}-c_{\mathrm{trans}}$. The standard crossing is 609,980.74 minutes before rounding up.
   - `$0.060/min` → `346,915 min/mo`
   - `$0.035/min` → `609,981 min/mo`
   - `$0.020/min` → `1,119,197 min/mo`

</details>

<a id="e10-16"></a>

#### E10-16: `[Challenge ★ · Hand + Zero-GPU Sim]` `<100 ms` Persistent Memory via Partial-STT Speculative Prefetch

A temporal knowledge-graph lookup has median latency $L_{\mathrm{query}} = 155.0\ \mathrm{ms}$ ($\sigma_{\ln} = 0.25$), exceeding the `100 ms` memory budget. Speculative prefetching launches the query $T_{\mathrm{lead}} = 450.0\ \mathrm{ms}$ early on stable partial transcripts, with a minimum wait of `1.0 ms` on hit. Using Eq. `(10-19)`, compute analytical expected wait at `50%` and `85%` hit rates, then verify 4,000-turn Monte Carlo median, mean, and `<100 ms` compliance at `85%` hit rate.

<details>
<summary>💡 Hint</summary>

Start with fixed latency, then account for the tail above 451 ms.

</details>

<details>
<summary>🔑 Key Step</summary>

1. **Fixed-duration approximation (Eq. `(10-19)`)**: Hit wait equals $\max(1.0, 155.0 - 450.0) = 1.0\ \mathrm{ms}$:
   - **At $p_{\mathrm{hit}} = 50\%$**: $0.50 \times 1.0 + 0.50 \times 155.0 = \mathbf{78.0\ \mathrm{ms}}$;
   - **At $p_{\mathrm{hit}} = 85\%$**: $0.85 \times 1.0 + 0.15 \times 155.0 = \mathbf{24.1\ \mathrm{ms}}$.

</details>

<details>
<summary>✅ Final Answer</summary>

1. **Random latency.** Let $S$ be the standard normal survival function and $z=\ln(451/155)/0.25$. Integrating the excess gives hit mean $1+mS(z-0.25)-451S(z)=1.000246$ ms. Weight hit and miss means by their probabilities. For completion rates use $P(Q<550)$ and $P(Q<100)$. The 50% and 85% cases give 80.4602 ms with 51.99% and 24.8382 ms with 85.60%. At 85%, 4,000 trials with seed 1016 yield median 1.0 ms, mean 24.2 ms and 85.95% completion.

</details>

<a id="e10-17"></a>

#### E10-17: `[Challenge ★ · Zero-GPU Sim]` 4-Tier Voice QA Coverage & Backchannel/Barge-In Confusion Matrix

Audit cumulative coverage across the 4-tier QA pyramid spanning four production defect classes: tool-schema logic, acoustic VAD/barge-in, codec/packet loss, and edge playback drift. Then evaluate Eq. `(10-20)` over 200 simulated backchannel scores $\mathcal{N}(0.32, 0.14^2)$ and 200 genuine barge-in scores $\mathcal{N}(0.76, 0.12^2)$ at thresholds `0.35`, `0.55`, and `0.80`.

<details>
<summary>💡 Hint</summary>

Compare the two Gaussian means `0.32` and `0.76`: their midpoint sits at `(0.32 + 0.76) / 2 = 0.54`, so the optimal operating threshold naturally lands right near `0.55`.

</details>

<details>
<summary>🔑 Key Step</summary>

1. **Four-tier coverage ladder**: Tier 1 headless unit tests catch `25.0%` $\to$ Tier 2 local audio CI `50.0%` $\to$ Tier 3 adversarial phone sims `75.0%` $\to$ Tier 4 edge stereo replay **`100.0%`**.
2. **Threshold sweep (Eq. `(10-20)`)**: Evaluate false-stop rate and true-barge-in recall at thresholds `0.35`, `0.55`, and `0.80` over 200 simulated samples per class below.

</details>

<details>
<summary>✅ Final Answer</summary>

| Threshold $\theta$ | Operating Regime | Backchannel False Stop ($\downarrow$) | True Barge-In Recall ($\uparrow$) | True Barge-In Miss ($\downarrow$) |
|---:|---|---:|---:|---:|
| $0.35$ | Too aggressive | $45.0\%$ | — | Very low |
| $0.55$ | Balanced sweet spot | **$5.0\%$** | **$96.5\%$** | $3.5\%$ |
| $0.80$ | Too sluggish | Very low | $40.0\%$ | **$60.0\%$** |

1. **Common pitfall**: Lumping polite backchannels ("mm-hmm") and genuine corrections into one aggregate "interruption rate" masks catastrophic false-stop rates behind high recall.

</details>

<a id="e10-18"></a>

#### E10-18: `[Challenge ★ · Hand + Zero-GPU Sim]` Edge Dual-Channel Stereo Forensics & Independent Referee Clock

Analyze a `3.0 s`, `16 kHz` edge stereo recording (`10.0 ms` hop, `0.03` RMS threshold) with user mic on `Ch0` and agent speaker playout on `Ch1`. User Turn 1 spans `[0.20, 0.90] s`, Agent Turn 1 plays during `[1.46, 2.32] s`, and User Turn 2 barges in across `[2.10, 2.75] s`. Server OTel logs report Turn 1 latency as `450.0 ms`. Using Eq. `(10-21)`, compute true V2V latency, the server edge blind spot, true barge-in stop latency, and double-talk overlap.

<details>
<summary>💡 Hint</summary>

Sketch `Ch0` and `Ch1` on a single `0–3 s` axis: Turn 1 V2V is `Ch1 onset - Ch0 offset`, while barge-in stop latency is `Ch1 offset - Ch0 Turn-2 onset`.

</details>

<details>
<summary>🔑 Key Step</summary>

1. **True V2V latency (Eq. `(10-21)`)**: User Turn 1 ends at `0.90 s` and speaker playout starts at `1.46 s` $\implies L_{\mathrm{V2V}}^{\mathrm{true}} = (1.46 - 0.90) \times 1000 = \mathbf{560.0\ \mathrm{ms}}$.

</details>

<details>
<summary>✅ Final Answer</summary>

1. **Server OTel edge blind spot**: $\Delta_{\mathrm{blind}} = 560.0 - 450.0 = \mathbf{110.0\ \mathrm{ms}}$—capturing the downlink network, jitter buffer, and OS render gap between server packet dispatch (`1.35 s`) and acoustic onset (`1.46 s`).
2. **True barge-in stop & overlap**: User Turn 2 starts at `2.10 s` and agent audio silences at `2.32 s` $\implies T_{\mathrm{barge}}^{\mathrm{true}} = T_{\mathrm{ovl}} = (2.32 - 2.10) \times 1000 = \mathbf{220.0\ \mathrm{ms}}$.

</details>

---

## Primary References and Further Reading

1. Gander Team (Orantqing, Ji, S., Tong, J., et al.) (2026). *Multimodal Duplex Interaction Agent* (Gander Cerebellum–Brain Architecture & TaskLedger Execution-Generation Fencing). `arXiv:2609.08977`.
2. Lu, J., Wang, Y., Luo, J., et al. (2026). *A Survey of Full-Duplex Spoken Dialogue Systems: Architectural Hierarchy, Interaction Ontology, and Decision State Machine* (EMNLP 2026 Main: *Speaking While Listening: A Survey and Empirical Audit of Full-Duplex Spoken Dialogue Systems*). `arXiv:2606.19453`.
3. OpenAI (Hurst, A., et al.) (2024). *GPT-4o System Card*. `arXiv:2410.21276`.
4. Roy, R., Raiman, J., Lee, S.-g., et al. (NVIDIA) (2026). *PersonaPlex: Voice and Role Control for Full Duplex Conversational Speech Models*. `arXiv:2602.06053`.
5. Balam, J., Bartley, T., Casanova, E., et al. (NVIDIA NemotronLabs) (2026). *NemotronLabs VoiceChat: An Open Full-duplex Speech-to-Speech Model with Tool Calling Capabilities*. `arXiv:2609.21967`.
6. Défossez, A., Mazaré, L., Orsini, M., et al. (Kyutai) (2024). *Moshi: A Speech-Text Foundation Model for Real-Time Dialogue*. `arXiv:2410.00037`.
7. Xu, J., Guo, Z., Hu, H., et al. (Alibaba Qwen) (2025). *Qwen3-Omni Technical Report* (`arXiv:2509.17765`); Qwen Team (2026). *Qwen3.5-Omni Technical Report* (`arXiv:2604.15804`).
8. Cui, J., Xu, B., Wang, C., et al. (OpenBMB) (2026). *MiniCPM-o 4.5: Towards Real-Time Full-Duplex Omni-Modal Interaction*. `arXiv:2604.27393`.
9. Lin, G.-T., Lian, J., Li, T., et al. (2025–2026). *Full-Duplex-Bench* (`arXiv:2503.04721`); *Full-Duplex-Bench-v2* (ACL 2026, `arXiv:2510.07838`); *Full-Duplex-Bench-v3* (`arXiv:2604.04847`).
10. Li, M., Held, W. B., Ryan, M. J., et al. (2025). *Mind the Gap! Static and Interactive Evaluations of Large Audio Models*. ACL 2025, `arXiv:2502.15919`.
11. Ray, S., Dhandhania, K., Barres, V., et al. (2026). *$\tau$-Voice: Benchmarking Full-Duplex Voice Agents on Real-World Domains* (`arXiv:2603.13686`); Jain, D., et al. (2025). *VoiceAgentBench* (`arXiv:2510.07978`); Pahwa, R., et al. (2026). *Audio2Tool* (`arXiv:2604.22821`); [*Real-Time Audio Tool Bench: Evaluating Tool Use in Multi-Turn Voice Interaction*](https://openreview.net/forum?id=Ik1wWn6iIr) (withdrawn submission).
12. Zhou, X., Ao, J., Liu, X., et al. (2026). *What Did I Just Say? Self-Listening for Full-Duplex Speech Models*. `arXiv:2609.05592`.
13. Westhausen, N. L., & Meyer, B. T. (2020). *Acoustic Echo Cancellation with the Dual-Signal Transformation LSTM Network* (DTLN-aec). `arXiv:2010.14337`.
14. Stivers, T., Enfield, N. J., Brown, P., et al. (2009). *Universals and Cultural Variation in Turn-Taking in Conversation*. PNAS, 106(26), 10587–10592.
15. Levinson, S. C. (2016). *Turn-Taking in Human Communication — Origins and Implications for Language Processing*. Trends in Cognitive Sciences, 20(1), 6–14.
16. Rasmussen, P., Paliychuk, P., Beauvais, T., et al. (2025). *Zep: A Temporal Knowledge Graph Architecture for Agent Memory* (Graphiti). `arXiv:2501.13956`.
17. Packer, C., Fang, V., Patil, S. G., et al. (2023). *MemGPT: Towards LLMs as Operating Systems* (Letta). `arXiv:2310.08560`.
18. Qiu, J., Zhang, J., Chen, Z., et al. (2026). *VoiceAgentRAG: Solving the RAG Latency Bottleneck in Real-Time Voice Agents Using Dual-Agent Architectures* (`arXiv:2603.02206`); Chen, Y., et al. (2025). *WavRAG* (`arXiv:2502.14727`); Min, D. J., et al. (2024). *SpeechRAG* (`arXiv:2412.16500`); Wu, B., et al. (2025). *Step-Audio 2 Technical Report* (`arXiv:2507.16632`).
19. Valin, J.-M., Vos, K., & Terriberry, T. (2012). *Definition of the Opus Audio Codec*. IETF RFC 6716.
20. Schulzrinne, H., & Taylor, T. (2006). *RTP Payload for DTMF Digits, Telephony Tones, and Telephony Signals*. IETF RFC 4733.
21. ITU-T (1988). *Recommendation G.711: Pulse Code Modulation (PCM) of Voice Frequencies* ($\mu$-law / A-law Companding).
22. Bluetooth SIG (2023–2025). *Hands-Free Profile (HFP 1.5–1.9) & Low Complexity Communication Codec (LC3 / LE Audio) Specifications*.
23. Chromium Project. *Issue 687574: WebAudio Output Played Directly to `AudioContext.destination` Bypasses `getUserMedia` Acoustic Echo Cancellation (AEC)*.
24. Model Context Protocol (`modelcontextprotocol/python-sdk`, MIT) & Kyutai Labs (`kyutai-labs/unmute`, MIT code / CC-BY-4.0 weights) Official Documentation (2025–2026).
25. OpenAI (2026). *Realtime API (`gpt-realtime-2.1`, Remote MCP & `conversation.item.truncate`) and Full-Duplex `gpt-live-1.1` / `Quip` Documentation & Pricing* (Verified 2026-12-07).
26. Google DeepMind (2026). *Gemini Live API (`gemini-4-live` & `gemini-3.8-live`), `BLOCKING` vs. `NON_BLOCKING` Function Calling, `thinking_level` / `interaction_status`, and `contextWindowCompression` Best Practices* (Verified 2026-12-15).
27. Amazon Web Services (2026). *Amazon Bedrock Nova 2 / 2.5 Sonic Bidirectional Streaming Speech-to-Speech Documentation & Pricing* (Verified 2026-12-07); xAI (2026). *Grok Voice 3.0 Realtime API*; Mistral AI (2026). *Voxtral 3 Enterprise Voice Stack*.
28. LiveKit (2025–2026). *LiveKit Agents v1.x Architecture, SIP Trunking, Native MCP, Adaptive Interruption, and `AgentSession` Testing Harness*.
29. Daily / Pipecat (2025–2026). *Pipecat Frame Pipeline Architecture, Smart-Turn v3 (BSD-2), `pipecat-ai-mcp-server`, and Pipecat Evals*.
30. TEN Framework (2025–2026). *TEN Real-Time Conversational Graph & TEN VAD Technical Documentation*.
31. European Union (2024–2026). *Regulation (EU) 2024/1689 (EU AI Act, Articles 5 & 50) and GDPR (Articles 9 & 17)*; State of Illinois *Biometric Information Privacy Act (740 ILCS 14, Section 15)*.
