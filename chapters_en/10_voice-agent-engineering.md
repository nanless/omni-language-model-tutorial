# Chapter 10: End-to-End Voice Agent Engineering & Economics

🌐 [简体中文](../chapters/10_voice-agent-engineering.md) ｜ **English**

Chapter 9 examined how full-duplex spoken dialogue models listen while speaking and handle natural interruptions from the perspectives of speech science, turn-taking dynamics, and dual-stream neural architectures. Yet a wide systems-engineering chasm separates a lab model achieving `200 ms` turn latency from a production **Voice Agent** reliably handling hundreds of thousands of live phone calls.

Real calls never run over clean local loopback audio. Wi-Fi packet loss, `3.4 kHz` narrowband telephony filtering, Bluetooth headset degradation, disconnected browser echo-cancellation references, phantom history from faster-than-real-time synthesis, asynchronous tool races, and quadratic multi-turn billing spikes can turn a strong model into a production outage.

Following the engineering progression of **architecture selection $\to$ transport and latency $\to$ tool rollback and client traps $\to$ unit economics $\to$ memory and quality assurance**, this chapter unpacks the underlying math, physical boundaries, and quantitative cost accounting of end-to-end Voice Agents.

> **Prerequisites & Dual-Track Reading Guide**: This chapter sits at **Gate 1A + 2b** and assumes Chapter 0 signal/probability intuition alongside Chapter 4 omni backbones and Chapter 9 turn-taking concepts. Sections **§10.1–§10.4** (excluding advanced subsections) form the production core; first-time readers may skip `[★★ Advanced]` **§10.1.3** (`Gander` dual-brain architecture and generation fencing) and **§10.5** (`<100 ms` memory and stereo forensics). Start with zero-install [Browser Lab 4 (Full-Duplex Barge-In & V2V Latency)](../assets/readme/lab/lab04_duplex_latency_bargein.html) to feel latency walls directly. Zero-GPU NumPy kernels reside in [`latency_simulator.py`](../codes/chapters/ch10/core/latency_simulator.py) and [`turn_rollback_memory.py`](../codes/chapters/ch10/core/turn_rollback_memory.py), 18 exercises in [`chapter10_experiments.py`](../codes/chapters/ch10/chapter10_experiments.py), and 6 deterministic transport-distortion audio demos in [`generate_ch10_audio.py`](../codes/chapters/ch10/examples/generate_ch10_audio.py); SDK code walkthroughs reside in Layer-2 [HB-04](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md), and copy-paste WebRTC + Remote MCP deployment lives in [HB-07 Workshop 1](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md) (see [Research Handbooks Index](../codes/chapters/ch00/research_en/README.md)).

> **Minimal Operational Metric Box (Voice Agent Latency, Barge-In & Economics; full benchmark framework in Chapter 13)**
>
> - **End-to-End Voice-to-Voice Latency** $\mathrm{V2V}\ (\downarrow)$: Wall-clock gap from the user's final phoneme to the speaker's first agent phoneme (in $\mathrm{ms}$). **Red line**: summing per-module medians hides serial tail amplification; production acceptance must report edge-measured `P50 / P95 / P99`.
> - **Barge-In Stop Latency & Phantom Token Ratio** $T_{\mathrm{barge}}\ (\downarrow)$, $\rho_{\mathrm{phantom}}\ (\downarrow)$: Milliseconds from user cut-in onset to downlink playback silence, and the share of unheard text left behind in dialogue history.
> - **Echo Return Loss Enhancement** $\mathrm{ERLE}\ (\uparrow)$: Logarithmic power ratio between echo canceller input and output (in $\mathrm{dB}$), quantifying acoustic echo attenuation depth.
> - **Unit Cost per Minute & Self-Hosting Break-Even** $c_{\mathrm{min}}\ (\$/\mathrm{min},\ \downarrow)$, $M^*\ (\mathrm{min/mo})$: Full-stack cost per minute under a standardized call profile; all commercial list prices carry verification date stamps to keep them isolated from timeless billing equations.

---

<a name="sec-10-1"></a>

## 10.1 Three Voice Agent Architecture Paradigms & Framework Invariants

Before end-to-end speech foundation models matured, teams had no choice but to wire separate speech components in series. By late 2026, production Voice Agents have converged on three clear architectural paradigms: **Cascaded Pipelines**, **Native Speech-to-Speech (Native S2S)**, and **Hybrid Dual-Brain Systems**. Knowing each paradigm's boundaries is the first defense against both hype-driven rewrites and over-engineering.

<a name="sec-10-1-1"></a>

### 10.1.1 Comparing Cascaded Pipelines, Native S2S & Hybrid Dual-Brain Systems

These three paradigms map directly onto the L0 external-control, L2/L3 native dual-stream, and L1/hybrid dual-brain tiers of Lu et al.'s (2026, `arXiv:2606.19453`) full-duplex hierarchy. Rather than a linear replacement ladder, they occupy distinct Pareto regions across **interactive naturalness, reasoning and compliance determinism, observability, and unit economics**:

1. **Cascaded Pipeline (`VAD/EOT → ASR → LLM → Chunker → TTS`)**: Decouples listening, reasoning, and speaking across explicit text boundaries. Any component can be hot-swapped, PII guardrails and structured JSON tool calls execute deterministically on text, and text-LLM cost per minute is negligible. Its costs are paralinguistic loss (sighs, irony, and urgency vanish upon transcription) and multi-hop latency (`510–850 ms`, or `270–480 ms` optimized). Enterprise modular stacks include EU-hosted **Mistral Voxtral 3** (causal `Realtime Transcribe 3` with semantic EOT, `~90 ms` TTFA `Mini TTS 3`, and a LiveKit-ready Voice Agent SDK).
2. **Native Speech-to-Speech (Native S2S)**: One end-to-end model directly ingests and emits continuous acoustic features or discrete speech tokens. Since **GPT-4o System Card** (`arXiv:2410.21276`) replaced `2.8–5.4 s` three-stage cascades with a unified network guarded by preset-voice constraints and a live output voice-checker, late-2026 commercial offerings have split into distinct routes:
   - **OpenAI's two-route split**: Monolithic 128K-context **`gpt-realtime-2.1`** (token-billed with Remote MCP and prefix caching) runs alongside decoupled **`gpt-live-1.1`** and lightweight **`Quip`** (launched `2026-11-19`), pairing an ultra-low-latency voice frontend with a pluggable backend (`GPT-6 Astra`), WebRTC Standby (`session.idle_timeout_s` `5–60 s`), and flat `$0.05/min` active / `$0.02/min` standby billing;
   - **Google Gemini Live evolution**: **`gemini-3.8-live`** enforces mandatory `NON_BLOCKING` tools and tracks `server_content.interaction_status` (`IN_PROGRESS` vs. `IDLE`) during extended thinking, while **`gemini-4-live`** (`2026-12-02`) cuts TTFA to `0.39 s`, adds Proactive Video, and scores `79.6%` on official `Tau Voice v2`;
   - **AWS & xAI real-time stacks**: Amazon Bedrock **`Nova 2.5 Sonic`** (`2026-10-05`, `256K` context across 7 languages, tunable pause sensitivity, async tools) and **xAI Grok Voice 3.0** (`$0.08/min`, OpenAI-Realtime-compatible WebSocket, Remote MCP, DTMF, Zero Data Retention, `67.3%` on `τ³-Voice`);
   - **Open-source native leaders**: **Moshi** (`arXiv:2410.00037`), **NVIDIA PersonaPlex-7B** (`arXiv:2602.06053`), **Qwen3-Omni** (`arXiv:2509.17765`), and closed streaming reference **Qwen3.5-Omni** (`arXiv:2604.15804`) (dual-stream internals in Chapters 4 and 9).
3. **Hybrid Dual-Brain Architecture**: The 2026 production sweet spot for complex enterprise workflows. It assigns millisecond listening, interruption rhythm, and conversational reassurance to a fast speech front-brain while delegating multi-step tool chains, database retrieval, policy checks, and long-horizon planning asynchronously to a strong text back-brain. Three concrete patterns dominate:
   - **Chat-Supervisor Delegation**: A speech front-brain maintains turn flow and asynchronously invokes a reasoning supervisor model whenever complex policies or deep queries arise.
   - **Native Hearing + Text Guardrails + Streaming TTS**: A multimodal audio encoder hears emotion and prosody directly, decodes text through compliance/PII filters, and streams into low-latency TTS.
   - **In-Model Parallel Dedicated Channels**: Examples include NVIDIA NemotronLabs VoiceChat (11B, `arXiv:2609.21967`) with an isolated tool-calling channel, and the open dual-system reference architecture **`Gander`** (`arXiv:2609.08977`) dissected below.

The table below compares all three paradigms across six production dimensions. Experiment `E10-01` benchmarks summed median per-hop latencies across the three topologies at `785.0 ms` vs. `370.0 ms` vs. `295.0 ms`, where Native S2S trims `62.42%` relative to a standard cascade:

| Engineering Dimension | Standard / Optimized Cascade | Native Speech-to-Speech (Native S2S) | Hybrid Dual-Brain (Front + Async Back) |
|---|---|---|---|
| **Typical V2V Latency** | `510–850 ms` (optimized `270–480 ms`) | `200–360 ms` (incl. network) | Live reply `200–400 ms`; complex tasks async |
| **Prosody & Emotion** | Weak (ASR text bottleneck strips prosody & laughter) | Strong (raw waveform / codec direct input) | Strong (front-brain hears intonation & barge-in directly) |
| **Guardrails & PII Filtering** | Strong (explicit text intercept between LLM & TTS) | Weak (requires sidecar buffering, adding delay) | Strong (critical writes & policy checks gated by back-brain) |
| **Multi-Step Tools & JSON** | High (frontier text LLMs emit reliable schemas) | Low-to-medium (inline JSON breaks speech rhythm) | High (back-brain owns planning & deterministic tool schemas) |
| **Observability & Triage** | Transparent (complete per-hop text & audio logs) | More opaque (requires dual-channel audio capture) | Cleanly layered (front timeline + back task ledger) |
| **Best-Fit Workloads** | High-compliance finance/healthcare, low-cost outbound | Companions, language tutoring, affect-rich chat | Live co-pilots, computer use, complex ticket orchestration |

Late-2026 voice tool-use benchmarks reinforce this pragmatic split. On the policy-strict enterprise **`τ-Voice` / `τ³-Voice`** suite (`arXiv:2603.13686`), Avartha's modular orchestrator **`Ava Zero`** (`Qwen-ASR` + `DeepSeek-V4.1-Flash` + `Fish Audio` TTS) reaches **`91.0%`** Pass@1 on the English 3-domain split (**`86.0%`** across 6 languages), outscoring monolithic `gpt-live-1` (`81.7%`), `gemini-4-live` (`79.6%` Tau Voice v2), and `grok-voice-think-fast-1.0` (`67.3%`).

Meanwhile, UC Berkeley's **Real-Time Audio Tool Bench** (ICLR 2026, `1,040` live tasks across `44` tools) finds that the best live frontier API reaches only **`38.7%`** overall, while swapping audio input to text boosts reactive pass rates by **`+30–65 pp`**. Paired with **VoiceAgentBench** (`arXiv:2510.07978`, exposing native JSON parameter collapse) and edge/IoT **Audio2Tool** (`arXiv:2604.22821`, ~30k smart-car/home/wearable queries, `CC-BY-4.0`), the evidence confirms that strict tool workflows benefit heavily from modular or dual-brain boundaries.

<a name="sec-10-1-2"></a>

### 10.1.2 Architectural Invariants of Production Orchestrators: LiveKit, Pipecat & TEN

Dozens of open-source voice orchestration frameworks surround these topologies. Rather than getting bogged down in transient SDK class names or setup boilerplate (documented in Layer-2 Handbook HB-04), architects should evaluate **four underlying invariants** that govern production reliability: **media transport topology**, **frame streaming and backpressure semantics**, **barge-in flush consistency**, and **open-source licensing boundaries**.

- **LiveKit Agents (Room-Participant Model with Unified SFU/SIP)**: Treats the voice agent itself as a first-class participant inside a WebRTC room (`AgentSession` attached to LiveKit SFU and LiveKit SIP gateways). This unifies browser WebRTC, mobile, and carrier telephony while providing three key invariants: playback-synchronized context truncation; a choice between waveform-prosody **Adaptive Interruption** and VAD mode with `false_interruption_timeout` / `resume_false_interruption` recovery; and `EagerEndOfTurn` preemptive generation plus seamless multi-agent handoffs preserving `chat_ctx`. Note that weights for `livekit/turn-detector` are restricted strictly to LiveKit ecosystem deployments.
- **Pipecat (Daily's Transport-Agnostic Frame Pipeline)**: Organizes processing as a **directed pipeline of typed frames** decoupled from transport (plugging into Daily WebRTC, LiveKit, raw WebSocket, or Twilio streams). Audio chunks, transcripts, LLM tokens, and control signals travel through prioritized queues. When a pluggable `UserTurnStartStrategy` (supporting the `8 MiB` BSD-2 audio-native `Smart-Turn v3` or Krisp barge-in predictors) confirms interruption, a high-priority `InterruptionFrame` propagates across processors to atomically clear TTS queues and cancel active inference streams. For deterministic business trees, **Pipecat Flows** blends explicit FSM nodes with free-form LLM turns inside each node.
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
2. **Agent Orchestration Runtime**: Acts as the isolation wall between cerebellum and back-brain, maintaining trusted-turn bindings, a multimodal timeline, a task state ledger (`TaskLedger`), a permission approval proxy (`InteractionBroker`), and delivery policies.
3. **Pluggable Back Brain**: Connects strong long-horizon agent workflows via a standard provider interface (defaulting to a Codex provider, swappable for any tool-capable reasoning agent) with full file, terminal, search, and external app access running asynchronously in the background.

Every live request flows along one causal timeline. The client streams source-timestamped audio and sampled video frames; the cerebellum acts directly on raw audio, while a parallel managed high-accuracy ASR channel (`faster-whisper-large-v3`) transcribes finalized user speech into a **Trusted-Turn Binding** for the back-brain—preventing colloquial compression errors in the cerebellum from corrupting code or ticket arguments.

#### 2. The Streaming Cerebellum's 1-Second Causal Unit & `8 : 50` Decoupled Speech

To guarantee deterministic scheduling over continuous audiovisual input, Gander's cerebellum flattens input streams into strict **1-second causal units**:

$$\underbrace{[\mathrm{video}_t]\;[\mathrm{audio}_t]\;[\mathrm{task\_slate}_t]}_{\text{1 s causal observation + active slate}} \longrightarrow \underbrace{[\mathrm{control}_t]}_{\in\{\mathrm{listen},\,\mathrm{speak},\,\mathrm{interrupt},\,\mathrm{tool}\}}\;[\mathrm{content}_t] \tag{10-1}$$

Equation `(10-1)` enforces three crisp engineering invariants:

- **Control-First Decoding**: Each 1-second unit predicts a discrete control token first, separating *whether to act* from *what to say or invoke*. `listen` stays silent and observes; `speak` emits bounded text chunks to speech synthesis; `interrupt` aborts stale playback immediately (including user barge-in); `tool` emits a structured front-brain task directive to the runtime. Training applies `1.5×` cross-entropy weighting to control tokens so turn discipline overrides verbose text continuation.
- **Two-Stage Decoupled Thinker–Talker with Exact `8 : 50` Alignment**: Stage 1 trains only the Thinker backbone and audio projector, outputting **8 text tokens** per `speak` unit. Stage 2 freezes the Thinker and trains a Detached Talker projection and decoder that converts Thinker hidden states plus aligned text into **50 discrete S3 speech tokens**. This exact `8 : 50` ratio (`6.25` speech tokens/text token—e.g., `80` text tokens to `500` S3 tokens over 10 seconds in `E10-11`) feeds a causal Flow Matching vocoder. Production places Thinker, Detached Talker, and managed ASR on 3 dedicated GPUs so speech synthesis never stalls the 1-second perception heartbeat.
- **Active Long-Session Slate (`context_slate`)**: The cerebellum retains a sliding window of the latest `128` causal units plus `1,500` prior context tokens (`16,384`-token hard filter cap). Its default `context_slate` serving mode injects compact summaries of active background tasks at every step, preserving multi-task coreference without a separate memory LLM.

#### 3. Minimal Three-Primitive Contract & Five-Step Derivation of `TaskLedger` Generation Fencing

Exposing dozens of complex external JSON schemas directly to a real-time speech cerebellum inevitably causes parameter corruption and latency blowups. Gander compresses the cerebellum-to-runtime task interface into just **three primitives**:

| Front-Brain Primitive | Semantics & Mode | Runtime State & Generation Effect |
|---|---|---|
| `task_start` | Spawns a new background task from the trusted user turn | Creates ledger entry, initializes main generation $g = 1$, starts main run |
| `task_send` (`mode=main`) | User adds constraints or changes mind, redirecting main goal | Updates objective, **atomically increments generation $g \leftarrow g + 1$**, starts new main run |
| `task_send` (`mode=fork`) | Runs a read-only side query (e.g., checking baggage allowance) | Spawns read-only branch; **main generation $g$ stays unchanged** without halting main run |
| `task_resolve` | Cancels task, or answers pending permission / clarification | Approval resumes main run; cancel/reject marks terminal state and bumps generation to fence late callbacks |

When the user says "stop that last one" or "switch it to Wednesday nonstop," the runtime does not guess targets via an LLM; it runs a **deterministic target resolver** (implemented in [`turn_rollback_memory.py`](../codes/chapters/ch10/core/turn_rollback_memory.py)). Named references search active tasks before recently completed tasks; unnamed references bind only when exactly one active task exists, returning an ambiguity prompt with candidate names otherwise; "all" targets every active task.

Below we apply the five-step protocol to formalize Gander's core concurrency safety invariant preventing stale async callbacks from corrupting live speech: **Execution-Generation Fencing**.

**Step 1 (Concurrency Race Intuition)**: At $t = 5\ \mathrm{s}$, the user asks to "search Tuesday flights to Tokyo" (an 8-second slow query). At $t = 7\ \mathrm{s}$, the user changes plans: "Actually, make it Wednesday nonstop." The Tuesday query is still in flight. If it returns first at $t = 10\ \mathrm{s}$, an unfenced agent will announce Tuesday options aloud, contradicting the user's latest intent and colliding with the Wednesday run.

**Step 2 (Minimal Hand-Worked Example, matching `E10-11`)**: Task `task_1` (`flight_search`) starts at generation $g=1$. A side question on baggage triggers `task_send(mode="fork")`, leaving main generation at $g=1$. Next, switching to Wednesday nonstop fires `task_send(mode="main")`, advancing the ledger to $g=2$. When the old branch returns with generation $r=1$ and the new branch returns with $r=2$, fencing rejects $1 \ne 2$ silently as a fenced stale-generation delivery and forwards only $2 = 2$ to the cerebellum.

**Step 3 (Formal State & Fencing Indicator)**: Denote task $j$'s ledger state by $\mathcal{S}_j = (\sigma_j,\, g_j,\, \mathcal{F}_j)$, where $\sigma_j \in \{\mathrm{running},\,\mathrm{awaiting\_permission},\,\mathrm{completed},\,\mathrm{cancelled}\}$ tracks lifecycle state, $g_j \in \mathbb{Z}_{+}$ is the monotonically increasing main generation, and $\mathcal{F}_j$ tracks read-only forks.

For any async back-brain event $e = (j, r, b_{\mathrm{fork}}, \mathrm{payload})$ tagged with run generation $r$ and fork flag $b_{\mathrm{fork}} \in \{0, 1\}$, the delivery admission gate $\mathcal{A}(e; \mathcal{S}_j)$ is:

$$\mathcal{A}(e; \mathcal{S}_j) = \mathbb{I}\!\left[\sigma_j \notin \{\mathrm{cancelled}\}\right] \cdot \Big(\, b_{\mathrm{fork}} + (1 - b_{\mathrm{fork}})\,\mathbb{I}\!\left[r = g_j\right] \Big) \in \{0, 1\} \tag{10-2}$$

**Degenerate-limit & safety check**: First, without redirection or cancellation, $r = g_j = 1$ and $\sigma_j = \mathrm{running}$, so Eq. `(10-2)` evaluates identically to $1$, recovering standard async delivery. Second, any `task_send(main)` increments $g_j \leftarrow g_j + 1$, forcing $r < g_j$ and $\mathcal{A} = 0$ for every older main run—mathematically eliminating stale overrides. Third, `task_resolve(cancel)` zeroes the leading indicator, blocking both main runs and forks.

**Step 4 (Visual Guide & Back-Brain Tool Surface)**: Tracing **Figure 119** reveals symmetric narrow interfaces: the cerebellum drives the ledger with 3 primitives, while the back-brain pushes verified updates back via 3 vendor-neutral tools—`context_fetch` (on-demand trusted turns and screen frames), `memory_search` (cross-session evidence), and `share` (proactive milestone reports). Permission approvals and clarifications pause and resume through an isolated event channel without breaking execution context.

![Figure 119 Gander cerebellum-brain dual-system architecture and TaskLedger execution-generation fencing](../figures_en/fig119_concept_gander_dual_brain.png)

**Step 5 (Falsifiable Failure Boundary)**: Whenever an external tool triggers irreversible side effects (such as charging a payment gateway), generation fencing only stops stale results from being spoken aloud—it cannot roll back already committed external writes. All mutating actions still require permission gates and idempotency keys.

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

Real-time speech obeys the opposite transport contract from file downloads. File transfers demand byte-exact reliability even if retransmissions pause progress for seconds. Live voice obeys "late equals lost": an audio frame arriving `300 ms` late cannot be spliced into a syllable that already played, and waiting for it stalls every fresh frame queued behind it.

Production voice agents assign distinct roles to three transport stacks:

| Transport Stack | Underlying Transport & Security | Typical Codec & Frame Size | NAT Traversal & Routing | Loss & Jitter Behavior | Production Role |
|---|---|---|---|---|---|
| **WebRTC** | **UDP** (DTLS key exchange + SRTP media; SCTP DataChannel for control JSON) | **Opus** (`6–510 kbps` adaptive, wideband/fullband, **20 ms frames**) | **ICE** + **STUN** direct path, **TURN** relay fallback; server-side **SFU** | Adaptive jitter buffer + **Packet Loss Concealment (PLC)**; drops late packets without stalling fresh frames; built-in browser AEC/NS | De facto standard for consumer "last mile" (browser/mobile $\leftrightarrow$ edge gateway) |
| **WebSocket** | **TCP** (TLS stream) | Raw PCM16 (`16/24 kHz`) or Base64 $\mu$-law (`8 kHz`) | Standard HTTP upgrade; traverses corporate firewalls cleanly | **TCP Head-of-Line (HoL) Blocking**: one lost packet freezes the entire receive queue until retransmission completes, causing stalls and fast-forward catch-up | Appropriate only for stable **server-to-server** datacenter links (orchestrator $\leftrightarrow$ API) or telephony bridges |
| **SIP / PSTN** | SIP signaling (UDP/TCP/TLS) + RTP/SRTP media | **G.711** uncompressed `8 kHz` 8-bit companded ($\mu$-law NA/JP, A-law EU; **64 kbps, 20 ms / 160 samples**) | Carrier SIP trunk (Twilio / Telnyx, etc.) $\leftrightarrow$ SIP gateway | `300–3400 Hz` brick-wall filter destroys fricatives and emotion; supports out-of-band **RFC 4733 DTMF** and **SIP `REFER`** transfers | Real landline/mobile phone numbers, IVR replacement, and call centers |

Why does streaming last-mile audio over WebSocket (TCP) fail so violently on mobile or Wi-Fi links? The culprit is **low-bitrate RTO amplification**: voice sends only one small packet every `20 ms`, so after a packet drops the sender rarely gathers three duplicate ACKs quickly enough to trigger Fast Retransmit. Instead, it stalls for a conservative TCP Retransmission Timeout (RTO, typically $\ge 200\ \mathrm{ms}$), trapping a dozen healthy subsequent frames inside kernel buffers.

Experiment `E10-04` compares both transports at `40 ms` one-way delay (`80 ms` RTT), `20 ms` frames, and a `40 ms` WebRTC jitter buffer:

- **WebRTC (UDP)**: Under both `2%` and `5%` packet loss, on-time frame playout stays locked at **`80.0 ms`** (`P95 = 80.0 ms`); isolated missing frames are bridged smoothly by PLC without delaying subsequent speech.
- **WebSocket (TCP)**: At `2%` loss, `P95` jumps to **`208.0 ms`**; at `5%` loss, `P95` surges to **`248.0 ms`** (**`3.10×`** WebRTC) and `P99` hits **`353.6 ms`**, causing **`61` audible playout freezes** in 30 seconds. Watch for one hidden WebRTC trap too: corporate firewalls that block UDP force ICE onto **TURN over TCP**, re-introducing HoL blocking silently.

#### Four Engineering Essentials for PSTN / SIP Telephony

Enterprise outbound and support agents must interoperate cleanly with the 60-year-old public telephone network across four protocol-level details:

1. **Ingress Bridge Trade-Off (Twilio Media Streams vs. LiveKit SIP Trunking)**: Twilio Media Streams delivers Base64-encoded `8 kHz` $\mu$-law audio over WebSocket, forcing backends to transcode $\mu$-law $\leftrightarrow$ PCM16 and emit explicit `clear` + `mark` JSON to flush Twilio's `1–3 s` playout buffer. LiveKit SIP Trunking terminates carrier SIP/RTP at the edge gateway as a native WebRTC room participant, handling G.711 $\leftrightarrow$ Opus transcoding and room-wide barge-in flush automatically while saving the `$0.0040/min` Media Streams surcharge.
2. **Out-of-Band Keypresses (RFC 4733 DTMF)**: Always negotiate **RFC 4733** (superseding RFC 2833) out-of-band RTP telephone-event packets for credit card numbers, PINs, or ID digits rather than in-band Goertzel tone detection, which cellular codecs and packet loss corrupt readily. Route captured digits directly to secure validation APIs so sensitive credentials never touch recordings or LLM prompts.
3. **Answering Machine Detection (AMD) Latency–Accuracy Trade-Off**: Outbound dialers must distinguish live human pickups (`0.4–0.8 s` brief "Hello?" followed by silence) from voicemail greetings (`3–15 s` continuous speech ending in a beep). Waiting `2.5–4.0 s` makes humans hang up; speaking blindly at `800 ms` collides with voicemail prompts. Production dialers run **asynchronous streaming AMD**: uttering a crisp greeting near `600 ms` while a background classifier monitors continuous cadence and voicemail phrases, pivoting into message-drop mode upon detecting a greeting or beep.
4. **Cold vs. Warm Transfers (`SIP REFER`)**: A cold transfer fires `SIP REFER` immediately and drops the leg, leaving the human agent with zero context. A warm transfer places the caller on hold music, dials the human agent on a second SIP leg for a 5-second spoken handoff summary (or passes a ticket ID via custom SIP headers), and bridges both parties seamlessly via `SIP REFER` with `Replaces` or a Back-to-Back User Agent (B2BUA).

<a name="sec-10-2-2"></a>

### 10.2.2 Five-Step Derivation: V2V Critical-Path Decomposition & Right-Skewed Tail Amplification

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

> Note: Narrower totals relative to raw row sums reflect streaming overlap $\Delta_{\mathrm{ovl}}$ in Eq. `(10-4)`. Across this book, three V2V benchmarks map cleanly to distinct regimes: [Quickstart](00a_quickstart.md) (`1,150 ms`, 5-stage didactic estimate), this chapter's `E10-01`/`E10-02` (`785.0 ms` 8-hop production median, `P95 = 927.6 ms`), and [Appendix B](20_appendix-guide.md) `E20-10` (`1,001.8 ms` / `P95 = 1,297 ms` heavy-tail triage scenario).

During capacity reviews, teams often sum vendor-advertised medians, conclude they comfortably beat an `800 ms` SLA, and then suffer severe SLA breaches in production. Below we derive **serial right-skewed tail amplification** via the five-step protocol (see Appendix C §21.5 for formal queueing and $p_{99}$ tail convergence bounds).

#### Step 1: Physical & Probabilistic Intuition

Single-hop network transit or GPU inference never follows a symmetric Gaussian bell curve. Every hop has a hard physical floor (speed of light plus minimum matrix-multiply time, strictly positive) paired with a heavy right tail (one packet retry, garbage-collection pause, or GPU batch queue spike multiplies latency severalfold).

When $M$ right-skewed hops sit in series, even if every hop runs fast `95%` of the time, any single hop hitting its tail delays the whole turn. Consequently, the sum of medians systematically underestimates both the median of the sum and its upper quantiles.

#### Step 2: Minimal Two-Hop Hand Example

Consider a 2-hop independent pipeline where each hop follows a shifted log-normal distribution $L_i = f_i + m_i \exp(Z_i)$ with $Z_i \sim \mathcal{N}(0, \sigma_i^2)$, deterministic floor $f_i$, and excess median $m_i$. Set $f_1=f_2=50\ \mathrm{ms}$, $m_1=m_2=100\ \mathrm{ms}$, and $\sigma_1=\sigma_2=0.5$:

- **Naive sum of medians**: $\mathrm{P50}(L_1) + \mathrm{P50}(L_2) = 150 + 150 = \mathbf{300.0\ \mathrm{ms}}$.
- **True mean & standard deviation**: Single-hop mean is $50 + 100\,e^{0.125} \approx 163.31\ \mathrm{ms}$, putting the 2-hop mean at **$326.63\ \mathrm{ms}$** (`+26.63 ms` above summed medians). Single-hop standard deviation is $\sqrt{100^2(e^{0.25}-1)e^{0.25}} \approx 60.15\ \mathrm{ms}$, so total standard deviation reaches $\sqrt{2}\times 60.15 \approx 85.07\ \mathrm{ms}$, pushing `P95` past `480 ms` (`>1.6×` the naive sum).

#### Step 3: Step-by-Step Closed-Form Moments & Overlap Reduction

For $M$ independent serial shifted log-normal hops $L_i = f_i + m_i \exp(Z_i)$ ($Z_i \sim \mathcal{N}(0, \sigma_i^2)$), applying the log-normal moment-generating identity $\mathbb{E}[\exp(k Z_i)] = \exp(k^2 \sigma_i^2 / 2)$ gives exact per-hop median, mean, and variance:

$$\begin{aligned}
\mathrm{P50}_i &= f_i + m_i, \\
\mu_i &= \mathbb{E}[L_i] = f_i + m_i \exp\!\left(\frac{\sigma_i^2}{2}\right), \\
\operatorname{Var}(L_i) &= m_i^2 \left(\exp(\sigma_i^2) - 1\right)\exp(\sigma_i^2).
\end{aligned} \tag{10-3}$$

Define end-to-end critical-path latency as $L_{\mathrm{V2V}} = \max\!\left(0,\; \sum_{i=1}^{M} L_i - \Delta_{\mathrm{ovl}}\right)$, where $\Delta_{\mathrm{ovl}} \ge 0$ captures hidden latency via streaming overlap (unified CSR or speculative prefill). Under independence on positive support—plus an optional correlated congestion shock $S_{\mathrm{corr}}$ firing with probability $p_s$ and magnitude $\delta_s$—mean and independent variance obey:

$$\begin{aligned}
\mathbb{E}[L_{\mathrm{V2V}}] &= \sum_{i=1}^{M}\left[f_i + m_i \exp\!\left(\frac{\sigma_i^2}{2}\right)\right] - \Delta_{\mathrm{ovl}} + p_s \delta_s, \\
\operatorname{Var}\!\left(\sum_{i=1}^{M} L_i\right) &= \sum_{i=1}^{M} m_i^2 \left(\exp(\sigma_i^2) - 1\right)\exp(\sigma_i^2).
\end{aligned} \tag{10-4}$$

Moreover, if each independent hop breaches its own `P95` tail with probability $\alpha = 0.05$, the probability that at least one hop in an $M$-hop chain suffers a tail spike grows rapidly with $M$:

$$P(\text{at least one tail hop}) = 1 - (1 - \alpha)^M \tag{10-5}$$

**Degenerate-limit check**: Letting $\sigma_i \to 0$ forces $\exp(\sigma_i^2/2)\to 1$ and variance to zero, collapsing Eq. `(10-4)` identically to deterministic $\mathrm{P50} = \mathrm{P95} = \mathrm{P99} = \sum_i(f_i+m_i)-\Delta_{\mathrm{ovl}}$. Inspecting hop count in Eq. `(10-5)` exposes why topology matters: an $M=8$ cascade incurs a $1 - 0.95^8 = \mathbf{33.66\%}$ chance of hitting a tail hop on any turn, versus only $1 - 0.95^4 = \mathbf{18.55\%}$ for a 4-hop Native S2S stack.

In experiment `E10-02` (6,000 fixed-seed Monte Carlo trials), the 8-hop cascade's closed-form mean (`810.0 ms`) matches simulation (`809.5 ms`). Even though summed medians sit at `785.0 ms` (seemingly under `800 ms`), actual quantiles expose severe tail risk:

- **Typical 8-hop cascade**: `P50 = 802.8 ms`, `P95 = 927.6 ms` (**`1.182×`** summed medians), `P99 = 995.8 ms`, and `800 ms` SLA pass rate drops to **`48.25%`**.
- **Optimized 7-hop cascade**: Unified CSR plus speculative prefill pulls `P95` down to **`421.4 ms`**.
- **4-hop Native S2S**: `P50 = 297.8 ms`, `P95 = 343.9 ms`, achieving **`100.0%`** pass rate against the `500 ms` fluent line.

#### Steps 4 & 5: Visual Guide & Failure Boundary

**Figure 50** contrasts per-hop waterfalls and upper-tail distributions across all three stacks. Reducing hop count $M$ and per-hop tail dispersion $\sigma_i$ consistently improves user experience far more than shaving `10 ms` off one hop's median.

![Figure 50 End-to-end V2V latency waterfalls and quantile tail amplification across cascaded, speculative, and native S2S pipelines](../figures_en/fig50_ch10_v2v_latency_waterfall.png)

> **Section Failure Boundary**: Equation `(10-4)` assumes independent hops. During regional cloud network jitter or co-located GPU memory-bandwidth contention, positive covariance $\operatorname{Cov}(L_i, L_j) > 0$ multiplies total variance far above the independent sum, driving measured `P99` well past independent Monte Carlo estimates.

<a name="sec-10-2-3"></a>

### 10.2.3 Speculative Pre-Generation (`EagerEndOfTurn`) & Adaptive Clause Chunking

Without sacrificing cascaded text control, production stacks reclaim `250–400 ms` from the critical path via two temporal-overlap techniques. Equation `(10-6)` below serves as the book's sole derivation for `EagerEndOfTurn` speculative pre-generation (see [Chapter 9 §9.2.2](09_full-duplex-dialogue.md#sec-9-2-2) and `E09-04` for EOT trigger calibration):

1. **Preemptive / Speculative Generation**: Pioneered by Deepgram Flux's `EagerEndOfTurn` and LiveKit Agents pre-generation, the orchestrator kicks off LLM prefill and first-token decoding $T_{\mathrm{lead}}$ early upon detecting high semantic completion rather than waiting for full silence expiry. If the user resumes speaking (`TurnResumed`) with false-alarm rate $p_{\mathrm{res}}$ and each discarded speculation costs fraction $r_{\mathrm{spec}}$ of a normal turn, expected latency savings and compute multiplier follow:

$$\Delta L_{\mathrm{eager}} = (1 - p_{\mathrm{res}})\min\!\left(T_{\mathrm{lead}},\, L_{\mathrm{TTFT}}\right), \qquad \kappa_{\mathrm{comp}} = 1 + p_{\mathrm{res}}\, r_{\mathrm{spec}} \tag{10-6}$$

In experiment `E10-03` (`680 ms` baseline, `190 ms` TTFT, $T_{\mathrm{lead}} = 160\ \mathrm{ms}$, $r_{\mathrm{spec}} = 0.65$), a `10%` false-resume rate spends just **`6.5%`** extra text-LLM compute ($\kappa_{\mathrm{comp}}=1.065$) to shave **`144.0 ms`** off end-to-end V2V.

Even at a `25%` false-resume rate, net savings remain `120.0 ms` (`1.1625×` compute). Because text LLMs represent under `2%` of cascaded call cost, trading tiny text compute for wall-clock latency is remarkably profitable.

2. **Adaptive First-Clause Chunking & Stateful TTS Continuation**: Streaming LLMs emit token by token; feeding 1–2 word fragments to TTS ruins prosody, while waiting for a full 14-word sentence wastes hundreds of milliseconds. Production pipelines execute three steps: first sanitize upstream text (stripping Markdown while protecting `$4.50` and `Dr. Smith`, Chapter 6); second apply **short first chunk + full subsequent clauses**—dispatching the first $N_1$ words (e.g., 4 words or first comma) immediately so its acoustic playback window $T_{\mathrm{play},1} = N_1 / r_{\mathrm{spk}}$ hides generation and synthesis of the remainder:

$$\Delta L_{\mathrm{chunk}} = \frac{N_{\mathrm{sent}} - N_1}{r_{\mathrm{LLM}}}, \qquad T_{\mathrm{ready},2} \le \frac{N_1}{r_{\mathrm{spk}}} \tag{10-7}$$

Experiment `E10-03` ($r_{\mathrm{LLM}} = 35\ \mathrm{words/s}$, `100 ms` TTS TTFB, speaking rate $r_{\mathrm{spk}} = 2.6\ \mathrm{words/s}$) shows that a 4-word opening chunk lowers time-to-first-audio from **`500.0 ms`** to **`214.3 ms`** (**`285.7 ms`** saved), while its `1.54 s` playback duration effortlessly hides subsequent synthesis for a seamless, gap-free handoff.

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

Here $l$ is the candidate integer sample lag and $c \ge 1$ counts consecutive lost frames; the voiced branch uses burst damping $\gamma = 0.80$ and intra-frame linear decay $\beta_{\mathrm{plc}} = 0.20$ to prevent metallic buzzing, while the unvoiced branch uses steeper damping $\gamma_{\mathrm{uv}} = 0.50$ and exponential decay rate $\alpha_{\mathrm{uv}} = 8.0$, with short cross-fade windows smoothing both edges. Notice the gating split: voiced speech ($\rho_{\max} \ge \rho_{\mathrm{th}} = 0.45$) repeats cleanly at $\hat{T}_0$ to preserve phase and formants, whereas noise-like unvoiced fricatives ($\rho_{\max} < 0.45$) benefit from smooth exponential decay.

In experiment `E10-05` (`2.56 s` / 128 frames, 6 burst-lost frames $\approx 5\%$), causal linear PLC raises SNR from `13.50 dB` to `14.50 dB` (`+1.00 dB`), reduces Log-Spectral Distance (LSD with `-60 dB` floor) from `0.79 dB` to **`0.46 dB`**, and slashes boundary click MSE by **`75.46%`** (on the companion 6-clip WAV set, SNR jumps **`+3.816 dB`** and clicks drop **`92.70%`**).

#### 2. PSTN G.711 $\mu$-law Companding & the 3.4 kHz Fricative Brick Wall

PSTN telephony applies two cascading degradations: bandpass filtering to `300–3400 Hz` at `8 kHz`, followed by **ITU-T G.711 $\mu$-law** ($\mu = 255$) logarithmic companding into 8-bit codewords (`64 kbps`):

$$F(x) = \operatorname{sgn}(x)\frac{\ln(1 + \mu |x|)}{\ln(1 + \mu)}, \qquad \hat{x} = F^{-1}(Q_8[F(x)]) = \operatorname{sgn}(\hat{y})\frac{(1 + \mu)^{|\hat{y}|} - 1}{\mu} \tag{10-9}$$

Here $Q_8[\cdot]$ is symmetric mid-tread 8-bit uniform quantization mapping $0 \mapsto 0$ cleanly to prevent DC bias during silence. Why compand logarithmically instead of using linear 8-bit PCM?

Human speech spans over `40 dB` of dynamic range. Linear 8-bit PCM achieves `43.60 dB` SQNR on loud vowels (`-6 dBFS`), but collapses to `18.74 dB` on quiet consonants (`-32 dBFS`) where coarse steps swallow the signal. Equation `(10-9)` compresses loud peaks and stretches quiet passages, lifting `-32 dBFS` SQNR to **`36.23 dB`**—a **`+17.48 dB`** gain (`E10-07`).

Companding rescues dynamic range, yet nothing can undo the **`3400 Hz` Nyquist brick wall**. Core acoustic energy distinguishing voiceless fricatives `/s/`, `/f/`, `/θ/`, and `/ʃ/`—along with vocal brightness and tension cues—resides in **`4.0–8.0 kHz`**.

Experiment `E10-06` tests `16 kHz` wideband speech carrying `18.86%` total energy in `4.5–6.6 kHz` fricatives. While `16 kHz` HFP mSBC (`7 kHz` cutoff) preserves **`100.0%`** of fricative energy, both PSTN G.711 and Bluetooth HFP 1.5 CVSD (`3.4 kHz` cutoff) drop fricative retention to **`0.0%`** (`-112.76 dB`).

This exact physical cutoff explains why phone agents constantly confuse `"F"` with `"S"`, `"fifteen"` with `"sixteen"`, and `"fifty"` with `"sixty"`. Production telephony stacks must deploy `8 kHz` telephone-adapted ASR, enforce read-back confirmation on spelled codes, and negotiate wideband **G.722 / AMR-WB / Opus** whenever carrier trunks allow HD Voice.

![Figure 51 Comparison of 20 ms packet-loss PLC repair, Bluetooth HFP, and PSTN 3.4 kHz narrowband fricative spectral loss](../figures_en/fig51_ch10_plc_hfp_spectrum_loss.png)

---

<a name="sec-10-3"></a>

## 10.3 Async Tool Calling, Interruption Rollback & Client Audio Traps

Once transport is stable and V2V latency is under control, three subtle failure modes account for most "flaky, hard-to-reproduce" voice bugs: **blocking tool dead air**, **post-barge-in phantom history drift**, and **client-side browser and OS audio traps**.

<a name="sec-10-3-1"></a>

### 10.3.1 Non-Blocking Async Tools, Two-Tier Fillers & Three-Zone PII Redaction

Waiting `2.5 s` for a database or RAG call feels harmless in text chat; on a phone call, `2.5 s` of silence feels like a dead line. Production 2025–2026 agents eliminate tool dead air via two coordinated mechanisms:

1. **Native Non-Blocking Tool Scheduling (`NON_BLOCKING`)**: Supported by `gemini-3.8/4-live`, Amazon **`Nova 2.5 Sonic`** (via AWS Strands Bidi Agents), and NemotronLabs VoiceChat, tool calls run asynchronously without freezing dialogue. On `gemini-3.8-live` and extended thinking, `behavior: NON_BLOCKING` is mandatory (blocking calls error) and clients must track `server_content.interaction_status` (`IN_PROGRESS` vs. `IDLE`); upon completion, each `FunctionResponse` attaches one of three scheduling directives:
   - **`INTERRUPT`**: Highest priority—cuts off current agent speech immediately for urgent updates (e.g., fraud freeze alerts).
   - **`WHEN_IDLE`**: Standard business results—queues while speaking and delivers smoothly once the current sentence lands.
   - **`SILENT`**: Merges silently into background context for later turns without disturbing audio (e.g., logging CRM notes).
2. **Two-Tier Filler Orchestration**: Tier 1 lets the model emit a contextual bridge in the same turn it invokes the tool (e.g., "Let me check Tuesday flights to Shanghai for you") while prompt constraints forbid fabricating results ahead of time. Tier 2 adds a framework watchdog timer: if an in-flight call exceeds `1.5–2.5 s`, the orchestrator plays a gentle holding prompt or subtle audio cue while keeping barge-in active so callers can cancel or refine constraints anytime. Experiment `E10-10` verifies all three scheduling modes and the timeout filler state machine.

#### Model Context Protocol (MCP) for Voice Agents

As voice agents integrate with dozens of CRMs, ticketing backends, and knowledge bases, maintaining bespoke vendor JSON wrappers breaks down rapidly. The open **Model Context Protocol (MCP)** (`modelcontextprotocol/python-sdk`, MIT) standardizes dynamic tool and resource discovery across all three major 2026 voice stacks:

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

Here $\theta_{\mathrm{cov}} \approx 0.5$ sets the audible word-coverage threshold, matching two industry protocols directly:

- **Word/millisecond truncation (`conversation.item.truncate` & playout sync)**: OpenAI Realtime over WebRTC/SIP as well as LiveKit and Pipecat track playback clocks automatically. Over raw WebSocket, the client must report exact `audio_end_ms` via `conversation.item.truncate` to slice server-side audio tensors and text history in lockstep.
- **Chunk-level mark acknowledgment (Twilio Media Streams `clear` + `mark`)**: The server tags each outbound audio chunk with a `mark`; on barge-in, it sends `clear` to drain the gateway buffer and retains only text up to the last `mark` echoed back as played (second line of Eq. `(10-10)`).

Faster-than-real-time synthesis also introduces an overlooked billing drain—**Barge-In TTS Waste**:

$$\eta_{\mathrm{waste}} = \frac{C_{\mathrm{synth}} - C_{\mathrm{heard}}}{C_{\mathrm{heard}}} \tag{10-11}$$

where $C_{\mathrm{synth}}$ is billed synthesized characters and $C_{\mathrm{heard}}$ is characters actually heard. In experiment `E10-09` (24 words, `7999.2 ms` synthesized in `1199.9 ms`, interrupted at `2150.0 ms` with `5849.2 ms` buffered), skipping rollback leaves **`75.0%`** phantom tokens.

By contrast, OpenAI `audio_end_ms` retains exactly **`6` heard words** and Twilio `mark` conservatively retains **`4` words**—both cutting phantom tokens to **`0`**. That single interrupted turn suffers `223.53%` TTS waste; averaged across barge-in-heavy support calls, pre-buffered audio routinely inflates TTS bills by **`15%–35%`**.

For the neural counterpart to this client truncation protocol—feeding only actually played waveforms back into the model's causal history via **Self-Listening** (`arXiv:2609.05592`, lifting AnchorSpeech from `7.8%` to `73.0%`)—see [Chapter 9 §9.2.3](09_full-duplex-dialogue.md#sec-9-2-3) (Eq. `(9-8)`).

![Figure 120 Post-interruption millisecond context rollback state machine and phantom-token removal pipeline](../figures_en/fig120_concept_bargein_rollback_state.png)

<a name="sec-10-3-3"></a>

### 10.3.3 Production Client Audio Traps: WebAudio, Chromium Bug 687574, Bluetooth & Mobile

At least half of all production tickets reporting "the AI interrupts itself," "recognition accuracy drops in half on headphones," or "mobile audio crackles" originate not in cloud models, but inside client browser or OS audio stacks.

#### 1. WebAudio `AudioWorklet` & Lock-Free Ring Buffers

Streaming raw audio in the browser demands clearing four engineering hurdles:

- **Retire main-thread `ScriptProcessorNode`**: This deprecated API executes on the browser UI thread, where layout recalculations or garbage collection starve audio callbacks and create clicks. Migrate to **`AudioWorkletProcessor`** on a dedicated real-time audio thread processing fixed **128-sample render quanta** (`~2.67 ms` at `48 kHz`) with zero heap allocations inside `process()`.
- **Eliminate `postMessage()` jitter**: Passing 128-sample slices across threads triggers constant allocation and event-loop jitter. Place a lock-free single-producer single-consumer (SPSC) ring buffer backed by **`SharedArrayBuffer` + `Atomics`** between the network Web Worker and `AudioWorkletProcessor`, serving pages with `COOP: same-origin` and `COEP: require-corp` cross-origin isolation headers.
- **Anti-aliased `48 kHz` $\leftrightarrow$ `16/24 kHz` resampling**: Browsers typically lock `AudioContext` at `48 kHz` (`44.1 kHz` on some Bluetooth/desktop rigs), whereas models expect mono `16/24 kHz`. Naive 3:1 decimation folds `8–24 kHz` noise straight into the voice band; run low-pass anti-aliasing plus polyphase or Sinc resampling inside the Web Worker rather than blocking the audio thread.
- **Autoplay deadlock**: Browsers suspend `AudioContext` instances created outside user gestures. On iOS Safari and WKWebView, failing to invoke `await audioCtx.resume()` synchronously inside the "Start Call" tap handler leaves the graph silently suspended outputting zeros.

#### 2. Chromium Bug 687574 & NLMS AEC Cold-Start Transients

On speakerphones or laptops, even `5%` agent audio leaking back into the microphone trips VAD as user speech and sparks a **"self-interruption loop."**

- **Chromium Bug 687574 (WebAudio bypassing browser AEC reference)**: Even with `getUserMedia({ audio: { echoCancellation: true } })` enabled, playing TTS directly through `AudioWorklet` to `audioContext.destination` hides the playback stream completely from Chromium's built-in `libwebrtc` AEC3, starving the canceller of its reference signal. Two verified production fixes exist: prefer playing downlink audio through a native **WebRTC `RTCPeerConnection`** track; if staying inside WebAudio, route output to a **`MediaStreamAudioDestinationNode`** attached to a hidden yet **unmuted (`muted = false`)** `<audio>` element (setting `muted = true` lets Chromium optimize away the sink, breaking AEC again).
- **2–5 second initial AEC convergence bleed & DTD freeze (sole client-AEC derivation)**: Acoustic echo cancellers rely on adaptive filters such as **NLMS** estimating room impulse response $\hat{\mathbf{h}}[n]$ to subtract echo from mic input $d[n]$:

$$e[n] = d[n] - \mathbf{w}^\top[n]\,\mathbf{x}[n], \qquad \mathbf{w}[n+1] = \mathbf{w}[n] + \frac{\mu_{\mathrm{step}}}{\|\mathbf{x}[n]\|_2^2 + \varepsilon}\, e[n]\,\mathbf{x}[n] \tag{10-12}$$

To stop loud near-end barge-in speech from diverging $\mathbf{w}[n]$, production cancellers pair Eq. `(10-12)` with a **Geigel + smoothed near-end energy double-talk detector (DTD)** weight-freeze gate (verified in `E09-07` and `E10-08`). On edge hardware with nonlinear speakers, lightweight LSTM neural AEC **DTLN-aec** (`arXiv:2010.14337`, MIT) can cascade alongside WebRTC AEC3 to strip residual echo.

From cold start $\mathbf{w}[0] = \mathbf{0}$, both Apple `VoiceProcessingIO` and WebRTC AEC3 require **2–5 seconds** of active far-end playback to converge on room acoustics. Production apps ramp greeting volume gently, play a soft chime, or raise barge-in thresholds during the opening `1.5 s`.

Experiment `E10-08` reproduces both effects quantitatively: simulating Chromium Bug 687574 (`ERLE = 0 dB`) triggers false self-interruption on **`53.19%`** of echo-only frames (`84.75%` in the companion audio demo), while converged `22 dB` AEC3 drops false triggers to **`0.0%`**. Pure-NumPy NLMS tracking starts at just `8.94 dB` ERLE during the opening `250 ms` transient before converging to **`29.11 dB`** steady-state.

#### 3. Bluetooth HFP/SCO Quality Cliff & Mobile WebView Pitfalls

Consumer voice apps often suffer their sharpest perceived quality drop the moment a user puts on Bluetooth earbuds:

| Bluetooth Profile / Codec | Sample Rate & Channels | Effective Bandwidth | Typical Stack Latency | Real Impact on Voice Agents |
|---|---|---|---|---|
| **HFP 1.5 (CVSD)** | **8 kHz mono** | `300–3400 Hz` (narrowband) | SCO `30–60 ms`; measured **`100–200 ms`** with OS buffers | Severe "tin-can" muffling; erases fricatives, spikes ASR errors, blinds emotion cues |
| **HFP 1.6–1.8 (mSBC)** | **16 kHz mono** | `50–7000 Hz` (wideband) | **`80–150 ms+`** with jitter buffers | Usable ASR intelligibility, yet heavy compression strips upper harmonics and paralinguistics |
| **LE Audio / HFP 1.9 (LC3-SWB)** | **32 kHz** (up to `48 kHz` LE Audio) | Up to **`16 kHz`** (super-wideband, `~32 kbps`) | **`20–30 ms`** codec + stack | Near-transparent voice quality and strong PLC; cross-vendor adoption remains uneven in 2025–2026 |

Classic Bluetooth strictly splits high-fidelity one-way playback (**A2DP**, `44.1/48 kHz`) from bidirectional voice (**HFP** over synchronous **SCO/eSCO**). The instant an app opens a Bluetooth mic, the OS tears down A2DP and forces both speaker and mic onto mono HFP—adding `100–200 ms` of latency while degrading TTS playback overnight.

On iOS, `.allowBluetooth` activates full HFP duplex (triggering the quality cliff), whereas `.allowBluetoothA2DP` preserves crisp A2DP earpiece playback while recording from the phone's built-in `48 kHz` mic—great when holding the phone, unusable once pocketed. Clients must listen for route changes and recalibrate VAD noise floors dynamically.

Mobile OS audio stacks harbor further traps. Enabling iOS hardware AEC requires configuring `AVAudioSession` with `.playAndRecord` plus `.voiceChat` (loading `VoiceProcessingIO`), which lowers playback volume and defaults to the earpiece unless `.defaultToSpeaker` is added; switching back to `.default` restores volume while silently disabling hardware AEC.

In iOS WKWebView, toggling `MediaStreamTrack.enabled` repeatedly corrupts internal audio graphs, requiring full `MediaStream` teardown and rebuild. Across Android vendor ROMs under `MODE_IN_COMMUNICATION`, mismatched hardware DSP AEC and software AEC3 frequently cause **double-talk clipping**, where aggressive nonlinear suppressors mute genuine loud user barge-ins as echo—forcing cross-platform apps to build native audio session bridges around WebView limits.

#### 4. Six Deterministic Transport & Client-Distortion Listening Demos

[`generate_ch10_audio.py`](../codes/chapters/ch10/examples/generate_ch10_audio.py) synthesizes 6 deterministic `16 kHz` mono audio clips sharing one explicit export gain (**`1.003824`**, zero per-file peak normalization) so listeners can hear exact loudness and distortion relationships across packet-loss clicks, PLC repair, Bluetooth CVSD, PSTN `3.4 kHz` fricative loss, and echo bleed. Lower your volume before playback:

| Audio Demo (`2.56 s`, `16 kHz`, shared gain `1.003824`) | RMS (dBFS) | Peak (dBFS) | Acoustic Diagnosis & Perceptual Phenomenon |
|---|---|---|---|
| [ch10_clean_16k_wideband.wav](../codes/chapters/ch10/audio/ch10_clean_16k_wideband.wav) | `-17.611` | `-2.820` | Clean `16 kHz` wideband speech with crisp `4.4–6.8 kHz` fricative onsets (`18.385%` fricative energy share) |
| [ch10_loss5_zerofill.wav](../codes/chapters/ch10/audio/ch10_loss5_zerofill.wav) | `-17.853` | `-2.820` | `5%` burst loss on `20 ms` frames (`6/128`) with zero-fill: harsh dropouts and clicks (SNR `12.646 dB`, LSD `0.444 dB`, edge MSE `0.019444`) |
| [ch10_loss5_linear_plc.wav](../codes/chapters/ch10/audio/ch10_loss5_linear_plc.wav) | `-17.709` | `-2.820` | Identical loss mask repaired by causal linear pitch PLC: SNR climbs to `16.462 dB` (`+3.816 dB`), LSD drops to `0.414 dB`, clicks drop **`92.70%`** |
| [ch10_bluetooth_hfp_cvsd_8k.wav](../codes/chapters/ch10/audio/ch10_bluetooth_hfp_cvsd_8k.wav) | `-19.437` | `-5.743` | Bluetooth HFP 1.5 `8 kHz` CVSD narrowband (`300–3400 Hz` + slope-overload floor): tin-can muffling, **`0.0%`** fricative retention, wideband SNR `5.543 dB` |
| [ch10_pstn_g711_mulaw_3k4.wav](../codes/chapters/ch10/audio/ch10_pstn_g711_mulaw_3k4.wav) | `-19.559` | `-6.037` | PSTN G.711 `3.4 kHz` brick wall + ITU-T 8-bit $\mu$-law companding: fricatives vanish (**`0.0%`** retained), wideband SNR `5.327 dB` |
| [ch10_aec_echo_bleed.wav](../codes/chapters/ch10/audio/ch10_aec_echo_bleed.wav) | `-19.676` | `-1.412` | Chromium Bug 687574 uncancelled echo bleed: 3-path room reflection triggers false self-interruption on **`84.75%`** of echo-only frames |

---

<a name="sec-10-4"></a>

## 10.4 Voice Agent Unit Economics & Self-Hosted GPU Break-Even (2026-12 Snapshot)

Research papers focus on WER, MOS, and single-turn latency while ignoring two economic laws that make or break voice products: **asymmetric modality billing** (TTS billed per spoken character vs. STT billed per connected minute including silence vs. S2S billed per high-rate audio token) and **quadratic context compounding** in stateful native models.

> **Date-Stamped Pricing Snapshot Notice (Verified: 2026-12-07)**: The cascaded cost formula, $O(K^2)$ context-compounding law, HBM bandwidth concurrency ceiling, and self-hosting break-even equations derived below are timeless physics and math. All commercial API list prices represent **primary-source official documentation snapshots verified on December 7, 2026** (archived with historical tiers in the book's snapshot ledger). Lifecycle note: **Hume AI permanently shut down its EVI and Octave TTS APIs on November 13, 2026**; this book retains only historical architecture notes and excludes them from active production tables.

<a name="sec-10-4-1"></a>

### 10.4.1 Standardized 5-Minute Call Profile & Cascaded Per-Minute Cost Breakdown

To compare cascades, commercial S2S APIs, and self-hosted GPUs apples-to-apples, every per-minute calculation below anchors to one standardized **5.0-minute (`300 s`), 10-turn enterprise support/booking call**:

- **Turn structure**: Mean turn length `30 s` (`12 s` user speech + `12 s` agent speech + `6 s` pauses/tool waits), yielding `2.0 min` (`40%`) user audio, `2.0 min` (`40%`) agent audio, and `1.0 min` (`20%`) silence.
- **Speaking rate & barge-in waste**: Natural English runs near `150 words/min` (`~850 chars/min`), so `2.0 min` of audible agent playback equals `1,700` heard characters; adding standard **`20%`** barge-in pre-buffer waste yields `2,040` billed TTS characters.
- **Text context growth**: System prompt plus 4–6 tool definitions occupy $P_0 = 1{,}000$ tokens, growing by $\Delta_{\mathrm{txt}} = 100$ tokens/turn. Across 10 turns, cumulative text input equals $\sum_{k=1}^{10}(1000 + 100(k-1)) = 14{,}500$ tokens (`1,900` uncached—initial prompt plus 9 fresh turn deltas—and `12,600` prefix-cached) alongside `500` output tokens.

From this profile, exact cascaded cost per minute $c_{\mathrm{casc}}$ (in `$/min`) decomposes as:

$$\begin{aligned}
I_{\mathrm{txt}}(K) &= K P_0 + \frac{K(K-1)}{2}\,\Delta_{\mathrm{txt}}, \\
c_{\mathrm{casc}} &= c_{\mathrm{STT}} + \frac{I_{\mathrm{unc}}\, p_{\mathrm{in}} + I_{\mathrm{cac}}\, p_{\mathrm{cac}} + O_{\mathrm{txt}}\, p_{\mathrm{out}}}{10^6\, T_{\mathrm{call}}} + \frac{\rho_{\mathrm{talk}}\, R_{\mathrm{char}}\,(1 + \eta_{\mathrm{waste}})}{1000}\, p_{\mathrm{TTS}} + c_{\mathrm{trans}}.
\end{aligned} \tag{10-13}$$

Here $T_{\mathrm{call}}$ is call duration in minutes, $\rho_{\mathrm{talk}} = 0.40$ is agent speaking share, $R_{\mathrm{char}} = 850\ \mathrm{chars/min}$, $\eta_{\mathrm{waste}} \in [0.15, 0.35]$ is barge-in TTS waste, $c_{\mathrm{STT}}$ bills wall-clock connection duration (including silence), and $c_{\mathrm{trans}}$ is WebRTC or telephony transport.

In experiment `E10-12`, applying `2026-12` verified pricing evaluates two flagship production cascades:

1. **Budget WebRTC Cascade**: Deepgram Nova-3 streaming (`$0.0048/min`), GPT-4o-mini (`$0.15/$0.075/$0.60` per million tokens), Deepgram Aura-2 (`$0.030/1k` chars), and LiveKit WebRTC (`$0.0015/min`) total just **`$0.0188/min`** (`$0.094` per 5-minute call)—dropping toward **`$0.016/min`** with AssemblyAI Universal-Streaming (`$0.0025/min`). **TTS accounts for `64.9%`** of the bill, while the **text LLM accounts for only `1.62%`** (`$0.0003/min`).
2. **Standard PSTN Telephony Cascade**: Deepgram Flux with built-in EOT (`$0.0065/min`), GPT-5-mini (`$0.25/$0.025/$2.00`), ElevenLabs Flash / Cartesia Sonic (`$0.040/1k` chars), and Twilio inbound + Media Streams (`$0.0125/min`) total **`$0.0357/min`** (typical production band **`$0.035–$0.046/min`**). Here **TTS takes `45.7%`**, telephony transport **`35.0%`**, and the **text LLM just `1.00%`**; under heavy outbound barge-in ($\eta_{\mathrm{waste}} = 35\%$), cost edges up to **`$0.0377/min`**.

Two iron laws of voice-agent economics follow directly:

- **Iron Law 1 (Text LLMs are almost never the cascade cost driver)**: Unless prompts dump tens of thousands of uncached RAG tokens or burn hundreds of hidden chain-of-thought tokens per turn, fast text LLMs consume under `5%` of cascaded spend. Rather than downgrading model intelligence, trim TTS pre-buffer depth and move to direct SIP trunking to save `$0.004/min`.
- **Iron Law 2 (TTS drives 40%–65% of spend and carries a barge-in tax)**: Streaming TTS engines synthesize `1–4 s` ahead to prevent underruns, charging for every character discarded on user interruption. Tightening downstream prefetch to just cover jitter directly slashes the largest cascade expense.

<a name="sec-10-4-2"></a>

### 10.4.2 Five-Step Derivation: Native S2S Quadratic Billing $O(K^2)$ & Cache-Busting Spikes

Cascaded pipelines compress speech down to sparse text (`~2.5 tok/s`) before reaching the LLM. Native S2S models retain `10–25` audio tokens per second (`4×–10×` denser than text) in session history to preserve vocal nuance—unlocking quadratic billing exposure derived below.

#### Step 1: Physical & Billing Intuition

Autoregressive Transformers possess no free short-term memory. On turn $k$, self-attention must re-read every audio token accumulated across turns $1$ through $k-1$. As calls lengthen, each new turn re-processes an ever-longer audio history, making cumulative input tokens grow as an arithmetic series—scaling quadratically as **$O(K^2)$**.

#### Step 2: Minimal Hand Example (OpenAI `gpt-realtime-2.1`, 5-Min 10-Turn Call)

Using `2026-12-07` verified rates, OpenAI `gpt-realtime-2.1` tokenizes audio input at **10 tok/s** (`600 tok/min`) and audio output at **20 tok/s** (`1,200 tok/min`), billed at **`$32.00/M`** uncached audio input, **`$0.40/M` cached audio input** (`98.75%` discount), and **`$64.00/M`** audio output (text: `$4.00 / $0.40 / $24.00` per million).

For our standard 5-minute 10-turn call, each turn adds $\delta_{\mathrm{in}} = 120$ user audio tokens and $\delta_{\mathrm{out}} = 240$ agent audio tokens ($\Delta_{\mathrm{hist}} = 360$ history audio tokens/turn), with $P_0 = 1{,}000$ text prompt tokens and `40` text output tokens/turn:

- Fresh audio input: $10 \times 120 = 1{,}200$ tokens (`$0.0384`); audio output: $10 \times 240 = 2{,}400$ tokens (`$0.1536`).
- **Re-sent audio history**: $\frac{10 \times 9}{2} \times 360 = \mathbf{16{,}200}$ tokens.
- **Healthy prefix cache hits**: Re-sent history billed at `$0.40/M` costs only **`$0.00648`**; adding `$0.0172` text (`1k` fresh + `9k` cached + `400` output) totals **`$0.21568`** over 5 minutes, or **`$0.0431/min`** (typical live range **`$0.043–$0.11/min`** with higher talk ratios, retries, and tool turns).
- **Prefix mutation cache bust**: Injecting a live wall-clock timestamp or dynamic RAG snippet into the system prompt **prefix** breaks prefix hashes every turn. All `16,200` history audio tokens jump $80\times$ to `$32.00/M` (**`$0.5184`**, `68.2%` of the bill), while the `9,000` cached system-prompt text tokens simultaneously lose caching and jump from `$0.0172` to **`$0.0496`** (**`+$0.0324`**). Summing all four terms (`$0.0384 + $0.1536 + $0.5184 + $0.0496`) yields **`$0.7600`** (**`$0.1520/min`**)—a **`3.52×`** spike.

#### Step 3: General Closed Form & Sliding-Window Compression Cap

Across $K$ turns with fresh audio input $\delta_{\mathrm{in}}$, output $\delta_{\mathrm{out}}$, and per-turn history growth $\Delta_{\mathrm{hist}} = \delta_{\mathrm{in}} + \delta_{\mathrm{out}}$, uncompressed cumulative audio input tokens obey:

$$I_{\mathrm{audio}}(K) = \underbrace{K\,\delta_{\mathrm{in}}}_{\text{fresh audio in}} + \underbrace{\sum_{k=1}^{K}(k-1)\,\Delta_{\mathrm{hist}}}_{\text{re-sent audio history}} = K\,\delta_{\mathrm{in}} + \frac{K(K-1)}{2}\,\Delta_{\mathrm{hist}} \tag{10-14}$$

With uncached input price $p_{\mathrm{in}}$, cached price $p_{\mathrm{cac}}$, output price $p_{\mathrm{out}}$, and cache-miss indicator $\xi \in \{0, 1\}$ ($\xi=0$ healthy hits, $\xi=1$ full miss), total audio cost is:

$$C_{\mathrm{audio}}(K;\,\xi) = \frac{1}{10^6}\!\left[ K\left(\delta_{\mathrm{in}} p_{\mathrm{in}} + \delta_{\mathrm{out}} p_{\mathrm{out}}\right) + \frac{K(K-1)}{2}\,\Delta_{\mathrm{hist}}\,\Big((1-\xi)p_{\mathrm{cac}} + \xi\, p_{\mathrm{in}}\Big) \right] \tag{10-15}$$

On platforms **without explicit context caching** ($p_{\mathrm{cac}} = p_{\mathrm{in}}$, such as Gemini Live), allowing calls to reach $K = 30\text{–}40$ turns makes the quadratic term dominate total spend completely.

Production deployments must enable **sliding-window context compression (`contextWindowCompression`)**: whenever total context crosses trigger $W_{\mathrm{trig}}$, media history compacts back down to floor $(W_{\mathrm{win}} - P_0)$ and then ramps back toward ceiling $(W_{\mathrm{trig}} - P_0)$ in a periodic sawtooth. Letting $K_c = \lfloor (W_{\mathrm{trig}} - P_0)/\Delta_{\mathrm{hist}}\rfloor + 1$ denote the pre-trigger turns, every turn for $K > K_c$ is strictly bounded above by $(W_{\mathrm{trig}} - P_0)$ with steady-state sawtooth mean $\bar{W}_{\mathrm{saw}} \approx \frac{1}{2}(W_{\mathrm{win}} + W_{\mathrm{trig}}) - P_0$, reducing history growth from **$O(K^2)$** to bounded linear **$O(K)$**:

$$I_{\mathrm{hist}}^{\mathrm{comp}}(K) \le \frac{K_c(K_c-1)}{2}\,\Delta_{\mathrm{hist}} + (K - K_c)\,(W_{\mathrm{trig}} - P_0), \qquad K > K_c \tag{10-16}$$

On `E10-14` ($P_0=1{,}000,\ \Delta_{\mathrm{hist}}=1{,}050,\ W_{\mathrm{trig}}=25{,}000,\ W_{\mathrm{win}}=8{,}000,\ K=40,\ K_c=23$), the sawtooth mean predicts $265{,}650 + 17\times 15{,}500 = 529{,}150$ tokens—matching simulated `527,450` closely and staying well beneath the Eq. `(10-16)` upper bound `673,650`.

**Degenerate limits & live API benchmarks (`E10-13` & `E10-14`)**:

1. **Quadratic turn-count penalty (`E10-13`)**: Splitting the same 5-minute call into **25 fast turns** under cache busting drives re-sent audio history to `43,200` tokens (`$1.3824`) plus `$0.1096` uncached prompt text, pushing cost to **`$0.3368/min`** (`$1.6840` total)—**`7.81×`** the healthy 10-turn cached rate, reproducing real-world **`$0.15–$0.47+/min`** cache-avalanche incidents. Meanwhile, `gpt-realtime-2.1-mini` reaches a `$0.0134/min` cached floor, and OpenAI's standalone full-duplex line **`gpt-live-1.1`** (plus lightweight **`Quip`**, launched **November 19, 2026**) switches to **flat per-minute billing**—**`$0.05/min`** active speech and **`$0.02/min`** WebRTC standby (`session.idle_timeout_s` `5–60 s`, `$0.0440/min` at `80%` activity)—eliminating prefix-busting black swans structurally.
2. **Google `gemini-3.8-live` / `gemini-4-live`, Amazon `Nova 2 / 2.5 Sonic`, xAI & Mistral (`E10-14`)**: Flagship **`gemini-4-live`** (`2026-12-02`, `0.39 s` TTFA, Proactive Video) runs near **`~$0.023/min`** typical. In the `2026-12` token snapshot, **`gemini-3.8-live`** bills **`$3.00 / $12.00`** per million audio in/out tokens (`$0.75 / $4.50` text), while Amazon **Nova 2 / 2.5 Sonic** (`2.5` expands to `256K` context) shares `$3.00 / $12.00` audio rates (`$0.33 / $2.75` text). Because **Gemini Live has no context caching**, an uncompressed 10-turn call hits **`$0.0423/min`**, while a 40-turn 20-minute call climbs to **`$0.1368/min`**—dropping to **`$0.0930/min`** (**`31.98%`** saved) under `contextWindowCompression` (`trigger=25,000, window=8,000`); uncompressed `1 FPS` video adds **`+$0.0330/min`** over 5 minutes. Elsewhere, **xAI Grok Voice 3.0** charges a flat **`$0.08/min`**, while EU-hosted **Mistral Voxtral 3** combines Realtime Transcribe 3 (`$0.008/min`) and `Mini TTS 3` (`$13–$14.30/1M` chars) up to `~$0.08/min` full-stack.

The table below aligns all major `2026-12` architectures on the same 5-minute 10-turn ruler (excluding engineering labor):

| Stack (`2026-12-07` Snapshot) | Transport | 5-Min Total (USD) | Per-Minute (USD/min) | Primary Cost Driver |
|---|---|---|---|---|
| **Budget WebRTC Cascade** (Nova-3/AssemblyAI + 4o-mini + Aura-2) | WebRTC | `$0.080–$0.100` | **`$0.016–$0.020`** | TTS (`~65%`) |
| **Standard PSTN Cascade** (Flux + GPT-5-mini + Flash/Sonic + Twilio) | Inbound PSTN | `$0.175–$0.230` | **`$0.035–$0.046`** | TTS (`~45%`) + PSTN (`~30%`) |
| **OpenAI `gpt-realtime-2.1-mini` (cached)** | WebRTC | `$0.067–$0.180` | **`$0.013–$0.036`** | Audio output (`~70%`) |
| **OpenAI `gpt-realtime-2.1` flagship (cached)** | WebRTC | `$0.216–$0.550` | **`$0.043–$0.110`** | Audio output (`~70%`) |
| **OpenAI `gpt-realtime-2.1` (prefix-busted cache miss)** | WebRTC | `$0.760–$2.350+` | **`$0.152–$0.470+`** | Quadratic history re-read (`>68%`) |
| **OpenAI `gpt-live-1.1` / `Quip` (`2026-11-19` flat per-minute)** | WebRTC | `$0.220` (`80%` active) | **`$0.044`** (active `$0.05` / standby `$0.02`) | Connected duration |
| **Google `gemini-4-live` / `3.8-live` (10-turn audio, no cache)** | WebRTC/WS | `$0.115–$0.211` | **`$0.023–$0.042`** | Re-read audio history (enable compression) |
| **Amazon Bedrock Nova 2 / 2.5 Sonic (`256K`, 10-turn audio)** | SIP/WS | `$0.125–$0.210` | **`$0.025–$0.042`** | Audio output + context (text lower) |
| **xAI Grok Voice 3.0 / Mistral Voxtral 3 Stack** | WS / WebRTC | `$0.400` (ceiling) | **`~$0.080`** (Voxtral 3 stack ceiling) | Flat duration / EU full stack |
| **Self-Hosted H100 FP8 `vLLM-Omni` (`35%` util, compute ex-labor)** | WebRTC | `$0.017–$0.024` (`~$0.030` incl. trans.) | **`$0.0033–$0.0048`** (`~$0.006` incl. trans.) | Off-peak idle GPU headroom |

#### Steps 4 & 5: Visual Guide & Failure Boundary

**Figure 52** (anchored to the `2026-12` snapshot at OpenAI's `10 Hz` input rate: 10-turn benchmarks at `$0.0431/min` cached vs. `$0.1520/min` cache-busted, and `$0.0423/min` for `gemini-3.8-live`) contrasts curve slopes across turns $K$: healthy caching and sliding-window compression stay gently bounded, whereas prefix cache busting and uncompressed long sessions climb along steep parabolas. Production billing alerts should elevate **per-turn `cached_input_tokens` hit rate** to a Tier-1 financial alarm—pinning static prompts and initial caller profiles strictly at the prefix while appending timestamps and live RAG strictly at the newest user turn.

![Figure 52 Multi-turn cost curves across cascades, OpenAI Realtime cache hits vs. cache busting, and Gemini Live compression](../figures_en/fig52_ch10_quadratic_billing_curves.png)

> **Section Failure Boundary**: Sliding-window compression in Eq. `(10-16)` discards earlier raw audio tokens. Whenever a business workflow depends on vocal tone or untranscribed nuance from 20 minutes earlier, overly tight compression induces amnesia and must be backed by the asynchronous structured summaries of §10.5.1.

<a name="sec-10-4-3"></a>

### 10.4.3 Self-Hosted GPU HBM Bandwidth Ceiling & Monthly Break-Even Curve

Whenever call volume accelerates, leaders ask: "When should we leave commercial APIs and self-host open full-duplex or omni models on rented H100s?" Dividing hourly GPU rent by theoretical max concurrency produces dangerously optimistic forecasts.

Real self-hosting must pass two hard physical gates: **per-GPU HBM decode concurrency ceilings** and **diurnal peak-to-trough utilization plus high-availability (HA) redundancy and engineering labor**.

> **Self-Contained Intuition Box: HBM Memory-Bandwidth Roofline**
>
> GPU inference splits into two distinct physical regimes. **Prefill** processes many prompt tokens in parallel, saturating Tensor Core math units (**compute-bound**). Streaming voice **decode**, however, advances one time frame per active call while reading billions of weights and live KV states from High-Bandwidth Memory (HBM) for very few multiply-adds (**memory-bandwidth bound**). Because arithmetic units sit mostly idle waiting on HBM wires, maximum stream concurrency scales as $C_{\max} \propto B_{\mathrm{HBM}} / M_{\mathrm{active}}$ (effective bandwidth over active bytes transferred per step), explaining why FP8 quantization and idle-gap batching multiply concurrency far more than raw peak TFLOPS (full Roofline equations live in [Chapter 12 §12.1](12_streaming-serving-edge.md#sec-12-1)).

#### 1. The HBM Bandwidth Wall: Continuous Duplex (4–5 Streams) vs. Decoupled FP8 (35–50 Streams)

Streaming voice decoding is strictly **memory-bandwidth bound**. Take one NVIDIA H100 `80 GiB` SXM: peak HBM3 bandwidth is $B_{\mathrm{HBM}} = 3.35\ \mathrm{TB/s}$, realistic effective utilization is $\eta_{\mathrm{bw}} \approx 0.65$, and on-demand cloud rental averages $C_{\mathrm{GPU}} \approx \$3.50/\mathrm{hr}$. Every autoregressive step reads full model weights $W_{\mathrm{model}}$ plus active KV cache from HBM, imposing a single-step weight-read floor:

$$t_{\mathrm{read}} = \frac{W_{\mathrm{model}}}{\eta_{\mathrm{bw}}\, B_{\mathrm{HBM}}} \tag{10-17}$$

For **PersonaPlex-7B / Moshi-7B (FP16, `13.69 GiB` binary / `14.7 GB` decimal weights)**, one weight read alone takes `6.75 ms` (`E10-15`). Worse, continuous lock-step duplex models must execute dual-stream decoding every `80 ms` (`12.5 Hz`) and hold live KV even while the user speaks solo or pauses, pinning safe FP16 H100 concurrency under a `<170 ms` SLA to **`4–5 concurrent streams`**. On an L40S (`864 GB/s` GDDR6), FP16 holds only `~2 streams` and needs 4-bit Q4 quantization to reach `8–10 streams`.

By contrast, **`vLLM-Omni`** combines a **decoupled Thinker/Talker graph, FP8 quantization, and continuous batching across idle listening gaps** (serving and heterogeneous quantization internals in Chapter 12). Decoding runs only during active speech windows, multiplying single-H100 session concurrency **`5×–10×`** up to **`35–50 streams`**.

#### 2. Diurnal Peak-to-Trough Utilization & Monthly Break-Even Volume $M^*$

Real voice traffic follows steep **diurnal peak-to-trough swings (`3:1` to `5:1`)**—saturated during business peaks and idle overnight—holding fleet-wide average utilization to $U_{\mathrm{eff}} \in [0.25, 0.45]$ (typical `0.35`). Production HA also demands at least $N_{\mathrm{HA}} \ge 2$ multi-zone GPUs (`730 hr/mo`) plus dedicated ML infrastructure and SRE labor $F_{\mathrm{ops}}$ (typical `$15,000/mo`). True self-hosted unit cost at monthly volume $M$ minutes and break-even threshold $M^*$ satisfy:

$$\begin{aligned}
c_{\mathrm{self}}(M) &= \max\!\left(\frac{C_{\mathrm{GPU}}}{60\, K_{\max}(\mathrm{SLA})\, U_{\mathrm{eff}}},\; \frac{730\, N_{\mathrm{HA}}\, C_{\mathrm{GPU}}}{M}\right) + c_{\mathrm{trans}} + \frac{F_{\mathrm{ops}}}{M}, \\
M^* &= \frac{F_{\mathrm{ops}}}{c_{\mathrm{API}} - c_{\mathrm{self,var}}}.
\end{aligned} \tag{10-18}$$

Plugging these empirical values into experiment `E10-15` reveals three stark budget realities:

- **FP16 PersonaPlex zero-savings trap**: At `4.5` streams/GPU and `35%` utilization, pure GPU compute already costs **`$0.0370/min`** (`$0.033–$0.042/min` across 4–5 streams)—matching `gemini-3.8-live` and Nova 2 Sonic *before* counting a single dollar of engineering labor. Self-hosting unquantized continuous duplex models loses money at every scale.
- **Decoupled FP8 `vLLM-Omni` compute floor**: At `42` streams/GPU (`35–50` range) and `35%` utilization, pure compute plunges to **`$0.0040/min`** (`$0.0033–$0.0048/min`), giving variable cost $c_{\mathrm{self,var}} = \$0.006/\mathrm{min}$ including transport.
- **Startup low-volume HA floor**: At `50,000 min/mo`, keeping 2 hot-standby H100s alive (`$5,110/mo`) creates a **`$0.1022/min`** hardware floor—pricier than any commercial API before adding SRE payroll.
- **Three monthly break-even tiers ($F_{\mathrm{ops}} = \$15{,}000/\mathrm{mo}$)**:
  - vs. cached flagship `gpt-realtime-2.1` (`$0.060/min`): $M^* = \mathbf{277{,}778\ \mathrm{min/mo}}$ (`~280k min/mo`; `6.3` avg / `~22` peak streams);
  - vs. standard cascade / Gemini Live / Nova 2 Sonic (`$0.035/min`): $M^* = \mathbf{517{,}241\ \mathrm{min/mo}}$ (`~520k min/mo`; `11.8` avg / `~41` peak streams);
  - vs. budget cascade / Realtime-mini (`$0.020/min`): $M^* = \mathbf{1{,}071{,}429\ \mathrm{min/mo}}$ (`~1.07M min/mo`; `24.5` avg / `~86` peak streams).

![Figure 53 Self-hosted H100 FP16 vs. decoupled FP8 vLLM-Omni break-even cost curves across monthly call volume](../figures_en/fig53_ch10_selfhost_breakeven_scale.png)

> **Non-Financial Reasons to Self-Host Earlier**: Regulated finance, healthcare, and public-sector teams routinely self-host well below **280k min/mo** not to save money, but to enforce strict data residency, zero-retention compliance (HIPAA / PCI-DSS), vertical acoustic fine-tuning, or insulation from silent cloud-API model swaps and rate limits.

---

<a name="sec-10-5"></a>

## 10.5 `[★★ Advanced]` `<100 ms` Persistent Memory, 4-Tier QA & Dual-Channel Forensics

The first four sections ensure single calls run fast, handle interruptions cleanly, and stay financially viable. Turning a prototype into an enterprise service that remembers returning callers, ships without regressions, and attributes latency down to the millisecond requires two final building blocks: **sub-100 ms persistent memory** and **automated voice QA paired with edge stereo forensics**.

<a name="sec-10-5-1"></a>

### 10.5.1 `<100 ms` Hybrid Persistent Memory, Speculative Prefetch & Biometric Red Lines

When an entire turn's V2V budget sits at `500–800 ms` and ASR, LLM TTFT, and TTS already consume `450–650 ms`, synchronous critical-path memory lookup has strictly **`<50–100 ms`** left—and ideally **`0 ms` synchronous wait**.

Open-source memory frameworks diverge sharply under this voice latency ceiling:

| Memory Framework | Core Data Model & Mechanism | Latency Reality vs. `<100 ms` Voice Budget | Production Voice Integration Pattern |
|---|---|---|---|
| **Mem0** | Hybrid vector store + lightweight entity graph; single-pass async fact updates (`~7k` stable tokens over huge histories) | In-region self-hosted Redis + Qdrant hot path hits **`30–80 ms`**; public cloud API adds WAN RTT | Strictly async writes; co-located reads or speculative prefetch |
| **Zep / Graphiti** (`arXiv:2501.13956`) | **Bi-temporal knowledge graph** tracking fact validity intervals to cleanly resolve state changes (e.g., moving cities) | Optimized LoCoMo / LongMemEval benchmarks reach **`p95 = 155–162 ms`**; naive multi-hop traversals exceed `100 ms` | Strong temporal accuracy; never block generation synchronously—warm on call setup and prefetch speculatively |
| **Letta** (formerly MemGPT, `arXiv:2310.08560`) | OS-style tiered memory: resident **Core Memory** blocks + tool-paged archival search | Tool-paged archival lookup adds a full extra LLM round-trip (**`+500–1,500 ms`**), breaking conversational rhythm | Pre-warm Core Memory at call setup; avoid mid-turn archival paging unless paired with explicit fillers |

To fit a high-accuracy `155 ms` temporal graph lookup comfortably inside a `<100 ms` voice budget, production stacks combine **four latency-hiding patterns**:

1. **Call-Setup Core Pre-Warming (`0 ms` per-turn overhead + prefix-cache protection)**: Use the `500–1,500 ms` SIP ring or WebRTC ICE handshake to preload user profiles, open tickets, and core temporal facts into a read-only **Core Memory prefix block** before the opening greeting—achieving `0 ms` turn delay while keeping OpenAI Realtime prefix cache hits intact.
2. **Edge KV Fast Preference Slots (`<5 ms`)**: Keep speaking-rate preferences (e.g., `0.85×` for older callers, `1.15×` for power users), locale, pronunciation tables, and VIP flags out of semantic graphs inside edge Redis or DynamoDB DAX.
3. **Async Post-Turn Fact Extraction (`0 ms` blocking)**: LLM fact extraction and deduplication take `1–4 s`; enqueue finalized transcripts onto Kafka or Redis Streams for asynchronous ingestion after each turn or hang-up.
4. **Speculative Prefetch on Partial Transcripts**: Rather than waiting for EOT, fire async vector/graph lookups as soon as streaming ASR stabilizes the opening clause (e.g., "Can you check my refund from last..."). Given query latency $L_{\mathrm{query}}$, speculative lead time $T_{\mathrm{lead}}$ (`400–800 ms`), partial-to-final intent hit rate $p_{\mathrm{hit}}$, and local RAM read time $L_{\mathrm{ram}} \approx 1\ \mathrm{ms}$, expected critical-path wait is:

$$\mathbb{E}\!\left[L_{\mathrm{mem,eff}}\right] = p_{\mathrm{hit}}\,\max\!\left(L_{\mathrm{ram}},\; L_{\mathrm{query}} - T_{\mathrm{lead}}\right) + (1 - p_{\mathrm{hit}})\, L_{\mathrm{query}} \tag{10-19}$$

In experiment `E10-16`, prefetching a `155.0 ms` bi-temporal graph lookup `450.0 ms` early halves expected wait to `78.0 ms` even at `50%` hit rate, and drops closed-form expected wait to **`24.1 ms`** at a realistic `85%` hit rate. A 4,000-trial Monte Carlo run confirms a `24.2 ms` mean, `1.0 ms` median RAM read, and **`85.95%`** of turns clearing the `100 ms` budget.

#### Native Voice & Audio RAG

Partial-transcript prefetch is now evolving into dedicated **Voice and Audio RAG** pipelines along two complementary tracks:

- **Dual-Agent Memory Router (`VoiceAgentRAG`, `arXiv:2603.02206`)**: Generalizes single-turn Eq. `(10-19)` prefetching by decoupling a continuous background *Slow Thinker*—which anticipates upcoming queries and pre-populates a sub-millisecond semantic cache—from a foreground *Fast Talker* that reads only from that hot cache.
- **ASR-Free Native Audio RAG (`SpeechRAG` / `WavRAG` / `Step-Audio 2`)**: Running ASR before retrieval adds latency and propagates proper-noun transcription errors. **SpeechRAG** (`arXiv:2412.16500`) aligns speech embeddings directly to a frozen LLM retriever; **WavRAG** (`arXiv:2502.14727`, ACL 2025) introduces `WavRetriever` to embed raw audio into a shared semantic retrieval space; and open-weight **Step-Audio 2** (`arXiv:2507.16632`, Apache-2.0) integrates audio RAG and timbre search natively inside S2S dialogue.

#### Acoustic Speaker Memory & Biometric Privacy Red Lines

Beyond remembering *what* callers said, agents can extract zero-shot speaker embeddings (ECAPA-TDNN, TitaNet, or WeSpeaker, Chapter 5) after `2.5–4.0 s` of clean near-end speech to recognize returning callers or household members and load personalized preferences automatically.

However, extracting a unique identifying voiceprint legally transforms ordinary audio into **strictly regulated biometric data**. Production deployments must embed privacy by design (full global audio regulations and watermarking appear in Chapter 16):

- **Illinois BIPA §15**: Explicitly covers voiceprints; mandates prior written notice and informed written release before extraction, a public retention/destruction schedule (purpose fulfilled or within 3 years of last interaction), and a private right of action without proving actual harm (`$1,000` negligent / `$5,000` reckless per violation).
- **EU GDPR Articles 9 & 17**: Identifying voiceprints qualify as special-category biometric data requiring explicit opt-in consent (pre-ticked boxes invalid); right-to-erasure requests must cascade hard-deletes across every derived vector store.
- **EU AI Act Articles 5 & 50**: Article 5 took effect **February 2, 2025**, banning emotion inference in **workplaces and educational institutions** (strip affect classifiers from call-center agent stress scoring and ed-tech frustration monitoring). Article 50 took effect **August 2, 2026** (with legacy-system grace expiring **December 2, 2026**), requiring upfront AI identity disclosure and machine-readable marking or watermarking of synthetic speech.

When live voice agents further fuse cameras or screen sharing (`gemini-4-live` and LiveKit adaptive `1.0 / 0.3 FPS` sampling), desktop Voice-to-GUI actions, or embodied acoustic contact feedback (Audio-VLA models like VITA-E, SocialVLA, and VoiceGuard), their audiovisual clock alignment, avatar rendering, and safety E-stop architectures are dedicated to **Chapter 17**.

<a name="sec-10-5-2"></a>

### 10.5.2 Four-Tier Voice QA Pyramid, OTel Tracing & Edge Dual-Channel Stereo Forensics

Classical unit tests checking deterministic $f(x) = y$ fail along four coupled axes in live voice loops: **triple non-determinism** (channel noise $\to$ sampling $\to$ TTS pacing shifts), **async tool races**, the **backchannel vs. barge-in paradox**, and **phantom transcript illusions**.

*Mind the Gap!* (Li, M. et al., 2025, `arXiv:2502.15919`) confirms empirically that static offline WER and MOS correlate weakly with live human interactive preference, motivating interactive multi-turn suites like **Full-Duplex-Bench v1/v2/v3** (`arXiv:2503.04721`, `2510.07838`, `2604.04847`).

Production teams organize voice QA into a **4-tier automated testing pyramid** (**Figure 121**):

| QA Tier | Cadence & Speed | Fidelity & Faults Caught | Representative 2025–2026 Tooling |
|---|---|---|---|
| **Tier 1: Deterministic Turn & Tool Unit Tests** | Every commit (`<30 s`) | Headless text `AgentSession`; validates tool schemas, transitions, guardrails, and LLM judges; **blind to VAD/barge-in/network** | LiveKit Agents `pytest`/`Vitest`, Pipecat frame unit tests, Vapi Evals |
| **Tier 2: Local Audio Pipeline CI** | Main merge / nightly | Real audio frames traversing the stack using zero-API-cost local **Kokoro TTS + Moonshine/Whisper STT** to verify VAD and barge-in | Pipecat Evals (Audio Mode), deterministic `.wav` fixture replay |
| **Tier 3: Multi-Turn Acoustic Call Simulation & Red-Teaming** | Pre-release / nightly stress | Full WebRTC/SIP loop with persona callers injecting `5–15 dB` noise, accents, slow hesitations, `1%–5%` packet loss, and G.711 transcoding | **Hamming AI**, **Cekura** (formerly Vocera), **Coval**, Vapi / Synthflow sims |
| **Tier 4: Production Failure Replay & Continuous QA** | Post-release continuous | Freezes real dual-channel incident audio + mocked tool replies into permanent regression suites with online evaluators | **Roark**, Cekura, Hamming AI, Langfuse, Arize Phoenix |

Tier 3 acoustic simulators must score two interruption suites separately: a **backchannel suite** (`150–300 ms` "mm-hmm / yeah" where TTS must continue unbroken) and a **genuine barge-in suite** injecting `>400 ms` corrections at `25% / 50% / 75%` of playback, asserting `<200–300 ms` stop latency and accurate rollback. Across backchannel scores $\{s_i^{\mathrm{bc}}\}$ and barge-in scores $\{s_j^{\mathrm{bi}}\}$, threshold $\theta_{\mathrm{int}}$ defines false-stop rate and true-barge-in recall:

$$\mathrm{FSR}_{\mathrm{bc}}(\theta_{\mathrm{int}}) = \frac{1}{N_{\mathrm{bc}}}\sum_{i=1}^{N_{\mathrm{bc}}}\mathbb{I}\!\left[s_i^{\mathrm{bc}} \ge \theta_{\mathrm{int}}\right], \qquad \mathrm{TPR}_{\mathrm{bi}}(\theta_{\mathrm{int}}) = \frac{1}{N_{\mathrm{bi}}}\sum_{j=1}^{N_{\mathrm{bi}}}\mathbb{I}\!\left[s_j^{\mathrm{bi}} \ge \theta_{\mathrm{int}}\right] \tag{10-20}$$

Experiment `E10-17` quantifies both structures: fault coverage across four bug classes (tool logic, acoustic barge-in, loss/transcoding, edge phantom drift) climbs step-by-step from `25.0% → 50.0% → 75.0% → 100.0%` across Tiers 1–4. Meanwhile, an aggressive threshold (`0.35`) drives backchannel false stops to `45.0%`, a sluggish threshold (`0.80`) misses `60.0%` of real barge-ins, and balanced `0.55` holds false stops to **`5.0%`** with **`96.5%`** barge-in recall.

![Figure 121 Four-tier automated Voice Agent QA pyramid and dual-channel stereo forensics loop](../figures_en/fig121_concept_voice_agent_4tier_qa.png)

#### Hierarchical OpenTelemetry Tracing & Independent Edge Stereo Forensics

Production observability cross-verifies **server-side code telemetry** against **edge acoustic ground truth**:

1. **Hierarchical OpenTelemetry (OTel) Span Trees**: LiveKit Agents (aligned with OTel GenAI conventions and automatic `lk.pii.*` scrubbing) and Pipecat (`setup_tracing()`) export structured traces to Langfuse, Arize Phoenix, or Datadog. Root `voice_session` spans (room ID, `pcmu/opus` codec) contain per-turn `conversation_turn` spans logging `vad.end_of_speech`, `stt`, `memory.prefetch_lookup` (`speculative_hit`), `llm` (`cached_tokens` + nested `tool.*` spans), and `tts` (`chars_gen` vs. `chars_played` for live waste tracking).
2. **Edge Dual-Channel Stereo Forensics & Independent Energy Clock**: Server OTel suffers one fundamental physical blind spot—the server only knows when bytes hit its NIC, never **when sound actually exits the caller's speaker** after WAN transit, adaptive jitter buffering, and OS audio rendering, nor can it independently disprove phantom transcripts.

Production acceptance tests record **dual-channel stereo ground truth** at the edge media bridge: **Left (`Ch0`)** captures pure post-AEC/NS user uplink (exactly what the model heard), while **Right (`Ch1`)** captures pure agent downlink (exactly what played prior to interruption flush). An offline **independent frame-energy judge** (`10 ms` hop) extracts three irrefutable physical metrics plus the server blind-spot gap:

$$\begin{aligned}
L_{\mathrm{V2V}}^{\mathrm{true}} &= t_{\mathrm{on}}^{(\mathrm{Ch1},\,1)} - t_{\mathrm{off}}^{(\mathrm{Ch0},\,1)}, \qquad
\Delta_{\mathrm{blind}} = L_{\mathrm{V2V}}^{\mathrm{true}} - L_{\mathrm{V2V}}^{\mathrm{OTel}}, \\
T_{\mathrm{barge}}^{\mathrm{true}} &= t_{\mathrm{off}}^{(\mathrm{Ch1},\,1)} - t_{\mathrm{on}}^{(\mathrm{Ch0},\,2)}, \qquad
T_{\mathrm{ovl}} = \Delta t_{\mathrm{hop}} \sum_{m} \mathbb{I}\!\left[E_m^{(\mathrm{Ch0})} \ge \theta_E \;\land\; E_m^{(\mathrm{Ch1})} \ge \theta_E\right].
\end{aligned} \tag{10-21}$$

Experiment `E10-18` synthesizes a `3.0 s` `16 kHz` forensic clip: user speech spans `[0.20, 0.90] s`, server OTel logs first-byte dispatch at `1.35 s` (claiming `450.0 ms` V2V), yet hidden client jitter delays acoustic onset until `1.46 s`; user barge-in starts at `2.10 s` and agent audio stops at `2.32 s`. The independent judge measures true V2V at **`560.0 ms`**, pinpointing the **`110.0 ms`** server OTel blind spot alongside **`220.0 ms`** true barge-in stop latency and overlap duration.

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
| **Dynamic prompt prefixes or uncompressed S2S** | Short single-turn voice commands only | Mutating timestamps/RAG in the prefix spikes OpenAI Realtime cost `3.5×–8×`; uncached 40-turn Gemini Live triples per-minute cost | Pin static prompts/profiles at prefix, alarm on cache-hit drops, and enable sliding-window compression |
| **Self-hosting FP16 duplex GPUs below break-even** | Hard non-financial residency/compliance mandates only | Single-H100 FP16 holds only `4–5` continuous duplex streams (`$0.037/min` pre-labor), while 2-GPU HA at `50k min/mo` hits `$0.102/min` | Validate PMF on APIs; migrate to decoupled FP8 `vLLM-Omni` after crossing `280k–1.07M min/mo` |

<a name="sec-10-6-2"></a>

### 10.6.2 18 Zero-GPU Exercises (E10-01 – E10-18)

All 18 exercises run deterministically in pure NumPy with zero GPU dependencies. Core algorithms live in [`latency_simulator.py`](../codes/chapters/ch10/core/latency_simulator.py) and [`turn_rollback_memory.py`](../codes/chapters/ch10/core/turn_rollback_memory.py), driven by [`chapter10_experiments.py`](../codes/chapters/ch10/chapter10_experiments.py), with 6 audio fixtures synthesized by [`generate_ch10_audio.py`](../codes/chapters/ch10/examples/generate_ch10_audio.py). Run from repository root to verify all 18 outputs and WAV checksums in `<0.5 s`:

```bash
.venv/bin/python -m codes.chapters.ch10.chapter10_experiments
.venv/bin/python -m codes.chapters.ch10.examples.generate_ch10_audio --check
```

All 18 exercises mirror the chapter's dual-track layout and are organized into two tiers:

| Exercise Tier | IDs | Prerequisite & Scope |
|---|---|---|
| **Core & Foundational Exercises** | `E10-01`–`E10-10`, `E10-12`–`E10-15` | Covers pipeline latency, transport/DSP front-ends, async tool rollback, and unit economics/self-hosting break-even; solvable right after reading §10.1–§10.4 |
| **★ Advanced & Frontier Exercises** | `E10-11`, `E10-16`–`E10-18` | Pairs with `[★★ Advanced]` §10.1.3 (`Gander` cerebellum–brain generation fencing) and §10.5 (`<100 ms` speculative memory, 4-tier QA, and dual-channel stereo forensics) |

<a id="e10-01"></a>

#### E10-01: Median Latency Budgets Across Three Voice Agent Paradigms

Using the shifted log-normal hop model $L_i = f_i + \mathrm{LogNormal}(\ln m_i, \sigma_i)$ (per-hop median $f_i + m_i$), consider three production stacks with $(f_i, m_i)$ budgets in $\mathrm{ms}$:

- **Typical 8-hop cascade**: capture/AEC $(20, 10)$, uplink $(20, 20)$, VAD/semantic EOT $(90, 70)$, ASR finalization $(60, 75)$, LLM TTFT $(90, 100)$, clause chunking $(25, 30)$, TTS TTFB $(60, 60)$, downlink jitter/render $(30, 25)$.
- **Optimized 7-hop cascade**: $(15, 5)$, $(15, 10)$, $(50, 40)$, $(50, 45)$, $(15, 15)$, $(40, 30)$, $(25, 15)$.
- **Native 4-hop S2S**: capture/uplink $(30, 15)$, native endpointer $(30, 30)$, end-to-end TTFA $(90, 60)$, downlink render $(25, 15)$.

Compute the sum of per-hop medians for all three paradigms and the percentage latency reduction achieved by Native S2S over the typical cascade.

**Reference Answer**: Summing per-hop medians $\sum_i (f_i + m_i)$ across each serial chain yields:

- **Typical cascade**: $30 + 40 + 160 + 135 + 190 + 55 + 120 + 55 = 785.0\ \mathrm{ms}$.
- **Optimized cascade**: $20 + 25 + 90 + 95 + 30 + 70 + 40 = 370.0\ \mathrm{ms}$.
- **Native S2S**: $45 + 60 + 150 + 40 = 295.0\ \mathrm{ms}$.

Native S2S reduces summed median latency relative to the typical cascade by $1 - 295.0 / 785.0 = 62.42\%$.

**Engineering Takeaway**: Native S2S wins primarily by eliminating ASR finalization, clause buffering, and inter-module serialization hops; yet a tightly integrated speculative cascade can still reach $370\ \mathrm{ms}$ and feel responsive.

<a id="e10-02"></a>

#### E10-02: V2V Critical-Path Tail Amplification and SLA Compliance

Continuing `E10-01`, assign each hop log-standard deviation $\sigma_i \in [0.20, 0.40]$ (specifically $0.25, 0.30, 0.35, 0.35, 0.40, 0.30, 0.35, 0.30$ across the 8-hop cascade). Using Eqs. `(10-3)`–`(10-4)`, calculate the analytical expected total latency of the typical cascade, then compare simulated `P50`, `P95`, `P99`, and SLA pass rates across all three paradigms over 6,000 fixed-seed Monte Carlo trials.

**Reference Answer**: By Eq. `(10-3)`, each shifted log-normal hop has mean $\mu_i = f_i + m_i \exp(\sigma_i^2 / 2)$. Summing across the 8 cascade hops gives an analytical mean of $810.0\ \mathrm{ms}$—already $25.0\ \mathrm{ms}$ above the naive $785.0\ \mathrm{ms}$ sum of medians—closely matching the 6,000-trial simulated mean of $809.5\ \mathrm{ms}$.

| Paradigm | Sum of Medians | Sim `P50` | Sim `P95` | Sim `P99` | Target SLA Pass Rate |
|---|---:|---:|---:|---:|---:|
| **Typical cascade (8 hops)** | $785.0\ \mathrm{ms}$ | $802.8\ \mathrm{ms}$ | $927.6\ \mathrm{ms}$ | $995.8\ \mathrm{ms}$ | $\le 800\ \mathrm{ms}$: $48.25\%$ |
| **Optimized cascade (7 hops)** | $370.0\ \mathrm{ms}$ | — | $421.4\ \mathrm{ms}$ | — | Well under $800\ \mathrm{ms}$ |
| **Native S2S (4 hops)** | $295.0\ \mathrm{ms}$ | $297.8\ \mathrm{ms}$ | $343.9\ \mathrm{ms}$ | — | $\le 500\ \mathrm{ms}$: $100.0\%$ |

The typical cascade's `P95` inflates to $927.6 / 785.0 = 1.182\times$ its summed medians, with `P99` approaching $1\ \mathrm{s}$ and over half of turns violating an $800\ \mathrm{ms}$ SLA.

**Engineering Takeaway**: Serial right-skewed hops compound variance into heavy upper tails; production sign-off must target end-to-end `P95` and `P99` rather than sums of isolated component medians.

<a id="e10-03"></a>

#### E10-03: Speculative Pre-Generation and First-Clause Streaming Chunking

A cascaded pipeline has baseline latency $680.0\ \mathrm{ms}$ and LLM $\mathrm{TTFT} = 190.0\ \mathrm{ms}$. An eager end-of-turn trigger fires $T_{\mathrm{lead}} = 160.0\ \mathrm{ms}$ early (discarded prefill cost factor $r_{\mathrm{spec}} = 0.65$). Compute expected latency savings and LLM compute multiplier at false-resume rates $p_{\mathrm{res}} = 10\%$ and $25\%$. Separately, for an LLM emitting $35\ \mathrm{words/s}$, TTS $\mathrm{TTFB} = 100.0\ \mathrm{ms}$, $\mathrm{RTF} = 0.15$, and speaking rate $2.6\ \mathrm{words/s}$, compare 4-word first-clause vs. 14-word full-sentence TTFA and verify seamless handoff.

**Reference Answer**: Because $T_{\mathrm{lead}} = 160.0\ \mathrm{ms} < 190.0\ \mathrm{ms}$, every true turn end masks the full $160.0\ \mathrm{ms}$. Applying Eq. `(10-6)`:

- At $p_{\mathrm{res}} = 0.10$: expected savings equal $(1 - 0.10)\times 160.0 = 144.0\ \mathrm{ms}$, with compute multiplier $1 + 0.10\times 0.65 = 1.065\times$.
- At $p_{\mathrm{res}} = 0.25$: expected savings equal $(1 - 0.25)\times 160.0 = 120.0\ \mathrm{ms}$, with compute multiplier $1 + 0.25\times 0.65 = 1.1625\times$.

For streaming clause chunking, Eq. `(10-7)` yields opening-chunk and full-sentence TTFAs of

$$
\mathrm{TTFA}_{\mathrm{clause}} = \frac{4}{35}\times 1000 + 100.0 = 214.3\ \mathrm{ms}, \qquad
\mathrm{TTFA}_{\mathrm{sent}} = \frac{14}{35}\times 1000 + 100.0 = 500.0\ \mathrm{ms},
$$

saving $285.7\ \mathrm{ms}$. Chunk 1 plays for $4 / 2.6 \times 1000 = 1538.5\ \mathrm{ms}$, easily masking the $862.6\ \mathrm{ms}$ needed to generate and synthesize the remaining 10 words for a seamless handoff.

**Engineering Takeaway**: Combining eager speculative prefill with short opening-clause flushing shaves over $400\ \mathrm{ms}$ off cascade latency for under $17\%$ extra LLM compute.

<a id="e10-04"></a>

#### E10-04: WebRTC (UDP) vs. WebSocket (TCP HoL Blocking) Under Packet Loss

Stream 1,500 audio frames ($20\ \mathrm{ms}$ each) over a path with $40.0\ \mathrm{ms}$ one-way transit and $8.0\ \mathrm{ms}$ jitter standard deviation. WebRTC uses a fixed $40.0\ \mathrm{ms}$ jitter buffer and conceals dropped or late frames locally; WebSocket uses reliable ordered TCP with a $200.0\ \mathrm{ms}$ initial retransmission timeout and exponential backoff. Compare `P95` and `P99` delivery latency plus playback freeze counts (inter-delivery gaps $> 50\ \mathrm{ms}$) at $2\%$ and $5\%$ packet loss.

**Reference Answer**: WebRTC never stalls newer frames behind a lost packet, locking its playout delay to one-way transit plus jitter buffer ($40.0 + 40.0 = 80.0\ \mathrm{ms}$). Even under $5\%$ packet loss, WebRTC holds `P95` steady at $80.0\ \mathrm{ms}$.

Under TCP WebSocket, every lost packet blocks all subsequent frames until retransmission completes:

- **At $2\%$ loss**: TCP `P95` climbs to $208.0\ \mathrm{ms}$ ($2.60\times$ WebRTC).
- **At $5\%$ loss**: TCP `P95` jumps to $248.0\ \mathrm{ms}$ ($3.10\times$ WebRTC), `P99` reaches $353.6\ \mathrm{ms}$, and the 30-second stream suffers $61$ audible playback freezes.

**Engineering Takeaway**: Real-time voice tolerates brief local packet-loss concealment far better than Head-of-Line stalls; client media paths should standardize on WebRTC/UDP rather than TCP WebSockets.

<a id="e10-05"></a>

#### E10-05: Opus 20 ms Burst Packet Loss — Zero-Fill vs. Causal Linear PLC

Apply $5\%$ bursty packet loss (burst continuation probability $0.35$, dropping 6 frames out of 128) to a 40,960-sample, 16 kHz wideband speech probe segmented into $20\ \mathrm{ms}$ frames. Using Eq. `(10-8)`, compare naive zero-fill against autocorrelation-gated causal pitch extrapolation with boundary crossfading on waveform SNR, Log-Spectral Distance (LSD), and lost-frame boundary click MSE.

**Reference Answer**: Zero-filling creates abrupt amplitude steps at both edges of every dropped frame, injecting broadband clicks. Causal linear PLC detects voiced periodicity via autocorrelation, repeats and decays the prior pitch cycle (or exponentially damps unvoiced transients), and blends both edges smoothly:

| Concealment Policy | Lost Frames | Waveform SNR ($\uparrow$) | Log-Spectral Distance ($\downarrow$) | Boundary Click MSE Reduction |
|---|---:|---:|---:|---:|
| **Naive zero-fill** | $6$ | $13.50\ \mathrm{dB}$ | $0.79\ \mathrm{dB}$ | Baseline |
| **Causal linear PLC** | $6$ | $14.50\ \mathrm{dB}$ | $0.46\ \mathrm{dB}$ | $75.46\%$ reduction |

Causal PLC improves SNR by $+1.00\ \mathrm{dB}$, lowers LSD from $0.79\ \mathrm{dB}$ to $0.46\ \mathrm{dB}$, and cuts edge-click squared error by $75.46\%$.

**Engineering Takeaway**: Listeners judge packet loss chiefly by sharp boundary transients and spectral holes; smooth pitch extrapolation delivers perceptual gains far larger than raw waveform SNR alone suggests.

<a id="e10-06"></a>

#### E10-06: Bluetooth HFP/SCO and PSTN 3.4 kHz Fricative Destruction Audit

Measure the fraction of spectral energy residing in the $[3.8, 7.6]\ \mathrm{kHz}$ voiceless fricative band for the 16 kHz wideband speech probe from `E10-05` (which contains $[4.5, 6.6]\ \mathrm{kHz}$ sibilant bursts). Pass the signal through a $[50, 7000]\ \mathrm{Hz}$ filter modeling Bluetooth HFP 1.6 mSBC and a $[300, 3400]\ \mathrm{Hz}$ filter modeling PSTN G.711 / HFP 1.5 CVSD, then compute fricative survival percentages and narrowband attenuation in $\mathrm{dB}$.

**Reference Answer**: In the original 16 kHz wideband probe, $18.86\%$ of total spectral energy lies inside the $[3.8, 7.6]\ \mathrm{kHz}$ fricative band. Passing through the two transport links yields stark contrast:

- **Bluetooth HFP 1.6 mSBC ($7\ \mathrm{kHz}$ wideband)**: The passband covers the entire sibilant burst, preserving $100.0\%$ of fricative energy.
- **PSTN G.711 & HFP 1.5 CVSD ($3.4\ \mathrm{kHz}$ narrowband)**: Brick-wall low-pass filtering eliminates the band completely, collapsing fricative survival to $0.0\%$—a $-112.76\ \mathrm{dB}$ loss.

**Engineering Takeaway**: Over telephony or legacy Bluetooth SCO links, voiceless fricatives (`/s/`, `/f/`, `/sh/`) are physically absent from the waveform; telephony Voice Agents require narrowband augmentation and confirmation prompts for spelled identifiers.

<a id="e10-07"></a>

#### E10-07: ITU-T G.711 $\mu$-Law Companding vs. 8-Bit Linear PCM

Using Eq. `(10-9)`, apply symmetric mid-tread 8-bit ITU-T $\mu$-law companding ($\mu = 255$) and 8-bit uniform linear PCM to an 8 kHz, 440 Hz sinusoid at two levels: a loud vowel at $-6.0\ \mathrm{dBFS}$ (amplitude $0.50$) and a soft consonant at $-32.0\ \mathrm{dBFS}$ (amplitude $0.025$). Compute all four SQNR values and the quiet-signal advantage of $\mu$-law.

**Reference Answer**: Uniform PCM fixes step size globally, so every $6\ \mathrm{dB}$ drop in input level loses $6\ \mathrm{dB}$ of SQNR. By compressing magnitudes through $\ln(1 + 255|x|)$, $\mu$-law allocates fine steps near zero and coarse steps near peak amplitude, holding relative precision nearly flat:

| Signal Level | 8-Bit Linear PCM SQNR | 8-Bit $\mu$-Law SQNR | $\mu$-Law Advantage |
|---|---:|---:|---:|
| **Loud vowel ($-6.0\ \mathrm{dBFS}$)** | $43.60\ \mathrm{dB}$ | $38.96\ \mathrm{dB}$ | $-4.64\ \mathrm{dB}$ |
| **Soft consonant ($-32.0\ \mathrm{dBFS}$)** | $18.74\ \mathrm{dB}$ | $36.23\ \mathrm{dB}$ | $+17.48\ \mathrm{dB}$ |

Across a $26\ \mathrm{dB}$ level drop, linear 8-bit SQNR collapses by $24.86\ \mathrm{dB}$ whereas $\mu$-law slips only $2.73\ \mathrm{dB}$, beating linear PCM by $+17.48\ \mathrm{dB}$ on quiet speech.

**Engineering Takeaway**: Logarithmic companding packs over 12 bits of effective speech dynamic range into 8-bit telephony bytes; SIP bridges must always expand $\mu$-law payloads properly before feeding neural encoders.

<a id="e10-08"></a>

#### E10-08: Chromium Bug 687574 Echo Self-Barge-In and NLMS Convergence

Simulate a 1-second hands-free utterance where the far-end agent speaks and the near-end user stays silent, with direct room echo delay $24.0\ \mathrm{ms}$, gain $0.40$, and VAD trigger threshold $0.045$ RMS. Compare false self-barge-in frame rates at $\mathrm{ERLE} = 0\ \mathrm{dB}$ (broken AEC reference, Chromium Bug 687574) vs. $\mathrm{ERLE} = 22.0\ \mathrm{dB}$ (healthy AEC3). Also run 48-tap 4 kHz NLMS (Eq. `(10-12)`, step size $0.18$, ambient noise $\sigma = 0.004$) for 2 seconds and compare initial vs. final $250\ \mathrm{ms}$ ERLE.

**Reference Answer**: When browser WebAudio plays directly to the speaker device without passing through the WebRTC AEC3 reference tap, far-end playback re-enters the microphone unattenuated:

- **Unreferenced echo ($0\ \mathrm{dB}$ ERLE)**: Fully $53.19\%$ of active far-end frames cross the VAD threshold, trapping the agent in a self-interruption loop.
- **Active AEC3 ($22.0\ \mathrm{dB}$ ERLE)**: Echo amplitude drops by $10^{-22/20} \approx 0.0794\times$, driving false barge-ins down to $0.0\%$.

In the 2-second 48-tap NLMS simulation, adaptive weights still track the room impulse response during the opening $250\ \mathrm{ms}$ (average ERLE only $8.94\ \mathrm{dB}$), before converging to $29.11\ \mathrm{dB}$ in the final $250\ \mathrm{ms}$.

**Engineering Takeaway**: Browser voice clients should route downlink playback via native WebRTC tracks or an unmuted `<audio>` media stream to preserve AEC3 reference, while raising barge-in thresholds briefly during the opening 1–2 seconds of cold-start NLMS convergence.

<a id="e10-09"></a>

#### E10-09: Played-Millisecond Context Rollback and Phantom History

An agent generates a 24-word reservation confirmation ($110$ non-space synthesized characters total, with $34$ characters across the first 6 words; $333.3\ \mathrm{ms}$ per word, with one Twilio `mark` every 4 words) using streaming TTS at $\mathrm{RTF} = 0.15$. The caller barges in after $2150.0\ \mathrm{ms}$ of client playback. Using Eqs. `(10-10)` and `(10-11)`, compute total audio duration, synthesis wall time, unplayed buffered audio, naive phantom-word ratio, retained word counts under OpenAI `audio_end_ms` vs. Twilio `mark` rollback, and single-turn TTS waste ratio.

**Reference Answer**: Total utterance duration is $24 \times 333.3 = 7999.2\ \mathrm{ms}$. At $\mathrm{RTF} = 0.15$, TTS synthesizes the entire sentence in just $7999.2 \times 0.15 = 1199.9\ \mathrm{ms}$, filling client buffers far ahead of real time.

When barge-in occurs at $2150.0\ \mathrm{ms}$, exactly $7999.2 - 2150.0 = 5849.2\ \mathrm{ms}$ of audio sits unplayed in the buffer:

- **OpenAI `audio_end_ms` ($\ge 50\%$ word overlap)**: Words 1–6 finish at $1999.8\ \mathrm{ms}$, while word 7 plays only $(2150.0 - 1999.8)/333.3 = 45.1\% < 50\%$, keeping $6$ words and $0$ phantom words.
- **Twilio `mark` rollback**: Mark `m0` (words 1–4) completes at $1333.2\ \mathrm{ms}$ and is acknowledged, whereas `m1` (words 5–8) ends at $2666.4\ \mathrm{ms}$, keeping $4$ words and $0$ phantom words.
- **Naive history & TTS waste**: Without rollback, 18 unheard words remain in context ($75.0\%$ phantom ratio). By Eq. `(10-11)`, single-turn character waste reaches $(110 - 34)/34 = 223.53\%$.

**Engineering Takeaway**: Faster-than-real-time synthesis decouples generation time from acoustic hearing time; rolling dialogue history back to client playout timestamps prevents the model from insisting it already spoke unheard digits.

<a id="e10-10"></a>

#### E10-10: Asynchronous Non-Blocking Tool Scheduling and Timeout Fillers

While the agent is actively speaking, four async tools launch: `c_crm` ($t = 0\ \mathrm{ms}$, policy `SILENT`, resolves at $450\ \mathrm{ms}$), `c_flight` ($t = 100\ \mathrm{ms}$, policy `WHEN_IDLE`, resolves at $900\ \mathrm{ms}$), `c_fraud` ($t = 200\ \mathrm{ms}$, policy `INTERRUPT`, resolves at $1100\ \mathrm{ms}$), and `c_slow` ($t = 1200\ \mathrm{ms}$, policy `WHEN_IDLE`, filler threshold $1500\ \mathrm{ms}$). Trace the scheduler's exact action at each callback, at $t = 2800\ \mathrm{ms}$ filler polling, and at $t = 3000\ \mathrm{ms}$ utterance completion.

**Reference Answer**: A non-blocking scheduler keeps speech flowing while triaging asynchronous tool completions by urgency:

1. **`c_crm` at $450\ \mathrm{ms}$ (`SILENT`)**: Absorbed silently into dialogue state without triggering any speech output.
2. **`c_flight` at $900\ \mathrm{ms}$ (`WHEN_IDLE`)**: Because the agent is mid-utterance, the result is queued until idle rather than cutting off the current sentence.
3. **`c_fraud` at $1100\ \mathrm{ms}$ (`INTERRUPT`)**: Urgent fraud alerts preempt speech and are announced immediately.
4. **Filler poll at $2800\ \mathrm{ms}$**: `c_slow` has waited $2800 - 1200 = 1600\ \mathrm{ms} \ge 1500\ \mathrm{ms}$ without finishing, triggering an automatic holding filler for `c_slow`.
5. **Utterance end at $3000\ \mathrm{ms}$**: Once speaking finishes, the deferred queue flushes `c_flight` cleanly.

**Engineering Takeaway**: Separating silent state writes, end-of-turn updates, and urgent interrupts—backed by timeout holding phrases—eliminates both dead air and mid-sentence collisions during slow API calls.

<a id="e10-11"></a>

#### E10-11: ★ Gander Cerebellum–Brain Primitives and `TaskLedger` Generation Fencing

In Gander's dual-brain architecture, the cerebellum launches a background `flight_search` task via `task_start` (generation $g = 1$). The user first asks a read-only baggage question (`task_send` in `fork` mode), then redirects the search to Wednesday nonstops (`task_send` in `main` mode). Afterwards, a stale $g = 1$ worker reply arrives before the fresh $g = 2$ reply. Using Eqs. `(10-1)` and `(10-2)`, trace the generation counter, evaluate both deliveries, and compute the text and S3 speech token counts for a 10-second cerebellum stream.

**Reference Answer**: Under the `TaskLedger` contract and Eq. `(10-2)` admission rule:

- **Read-only `fork`**: Side inquiries never supersede the main plan, so primary generation remains $g = 1$.
- **Primary `main` redirection**: Updating the primary goal bumps the authoritative generation fence to $g = 2$.
- **Admission decisions**: The late $g = 1$ worker reply fails the generation equality check ($1 \ne 2$) and is rejected as fenced stale output; the subsequent $g = 2$ reply matches the ledger and delivers cleanly to the cerebellum.

By Eq. `(10-1)`, each 1-second causal cerebellum unit aligns 8 text tokens with 50 S3 speech tokens. Over 10 seconds, this produces $80$ text tokens and $500$ S3 speech tokens—an exact $6.25\times$ speech-to-text alignment ratio.

**Engineering Takeaway**: Execution-generation fencing reduces asynchronous dual-brain race conditions to a single monotonic integer check, preventing stale background answers from speaking over redirected user intent.

<a id="e10-12"></a>

#### E10-12: Cascaded Per-Minute Unit Economics and Barge-In TTS Tax

Under the standard 5-minute, 10-turn call profile (1,000-token system prompt, 100-token per-turn growth, 50 output tokens/turn; $40\%$ agent talk share at $850\ \mathrm{chars/min}$), apply Eq. `(10-13)` to compare two cascaded stacks:

- **Budget WebRTC**: STT $\$0.0048/\mathrm{min}$, LLM input/cached/output $\$0.15 / \$0.075 / \$0.60$ per 1M tokens, TTS $\$0.030/1\mathrm{k\ chars}$, WebRTC transport $\$0.0015/\mathrm{min}$, $20\%$ barge-in waste.
- **Standard PSTN**: STT $\$0.0065/\mathrm{min}$, LLM $\$0.25 / \$0.025 / \$2.00$ per 1M tokens, TTS $\$0.040/1\mathrm{k\ chars}$, telephony transport $\$0.0125/\mathrm{min}$, evaluated at both $20\%$ and $35\%$ barge-in waste.

**Reference Answer**: Across 10 turns, total text input is $10\times 1000 + 45\times 100 = 14,500$ tokens ($1,900$ uncached, $12,600$ cached) with $500$ output tokens, while heard speech averages $0.40 \times 850 = 340\ \mathrm{chars/min}$. Evaluating Eq. `(10-13)` yields:

| Cascaded Profile | STT | LLM (Share) | TTS (Share) | Transport | Total per Minute |
|---|---:|---:|---:|---:|---:|
| **Budget WebRTC ($20\%$ waste)** | $\$0.0048$ | $\$0.00031$ ($1.62\%$) | $\$0.01224$ ($64.9\%$) | $\$0.0015$ | **$\$0.0188/\mathrm{min}$** |
| **Standard PSTN ($20\%$ waste)** | $\$0.0065$ | $\$0.00036$ ($1.00\%$) | $\$0.01632$ ($45.7\%$) | $\$0.0125$ | **$\$0.0357/\mathrm{min}$** |
| **Standard PSTN ($35\%$ waste)** | $\$0.0065$ | $\$0.00036$ ($0.95\%$) | $\$0.01836$ ($48.7\%$) | $\$0.0125$ | **$\$0.0377/\mathrm{min}$** |

Raising barge-in waste from $20\%$ to $35\%$ adds $\$0.0020/\mathrm{min}$ purely in discarded audio synthesis.

**Engineering Takeaway**: Text LLM reasoning accounts for only $1\%$–$2\%$ of a cascaded voice bill, whereas TTS and PSTN transport dominate; bounding TTS pre-buffering saves far more money than downgrading the text model.

<a id="e10-13"></a>

#### E10-13: Native S2S Quadratic Billing, Cache Busting, and Flat-Rate Models

Using `gpt-realtime-2.1` rates (audio in/cached/out $\$32 / \$0.40 / \$64$ per 1M tokens; text $\$4 / \$0.40 / \$24$ per 1M; 1,000-token system prompt), evaluate Eqs. `(10-14)`–`(10-15)` on a 5-minute call (1,200 fresh audio input tokens, 2,400 audio output tokens, 40 text output tokens/turn):

1. Compare cached vs. cache-busted per-minute cost and surge multiplier over 10 turns;
2. Repeat with the same total audio split across 25 rapid turns (48 audio in + 96 audio out + 16 text out per turn) when caching breaks;
3. Contrast `mini` cached pricing (audio $\$10/\$0.30/\$20$, text $\$0.60/\$0.06/\$2.40$) and flat-rate `gpt-live-1.1` ($80\%$ active at $\$0.05/\mathrm{min}$, $20\%$ standby at $\$0.02/\mathrm{min}$).

**Reference Answer**: Over 10 turns ($\Delta_{\mathrm{hist}} = 360$ tokens/turn), resent audio history totals $\frac{10\times 9}{2}\times 360 = 16,200$ tokens:

- **10 turns cached**: Resent audio history costs just $\$0.0065$; adding $\$0.1920$ fresh/output audio and $\$0.0172$ text gives $\$0.2157$ per call, or **$\$0.0431/\mathrm{min}$**.
- **10 turns cache-busted**: Full-rate audio history climbs $80\times$ to $\$0.5184$, and losing cache on the 9 subsequent prompt repeats adds $+\$0.0324$ in text cost (to $\$0.0496$), pushing the call to $\$0.7600$ or **$\$0.1520/\mathrm{min}$** (**$3.52\times$** surge).
- **25 turns cache-busted**: Identical audio split across 25 turns resends history $300$ times ($43,200$ audio tokens, $\$1.3824$) alongside $\$0.1096$ uncached text, lifting total cost to $\$1.6840$ or **$\$0.3368/\mathrm{min}$** (**$7.81\times$** the cached 10-turn baseline).
- **Economy & flat-rate tiers**: Cached `mini` drops to **$\$0.0134/\mathrm{min}$**; blended `gpt-live-1.1` equals $0.80\times 0.05 + 0.20\times 0.02 = \$0.0440/\mathrm{min}$, completely eliminating turn-count quadratic risk.

**Engineering Takeaway**: Prefix cache integrity governs token-billed S2S economics; never mutate timestamps or dynamic RAG text inside the system prompt prefix.

<a id="e10-14"></a>

#### E10-14: Uncached S2S Compounding, Sliding Compression, and Video Surcharge

Consider an uncached S2S API (`gemini-3.8-live` profile, matching Amazon Nova 2 Sonic's $\$3/\$12$ audio rates: audio $\$3$ in / $\$12$ out per 1M tokens; text $\$0.75$ in / $\$4.50$ out; 1,000-token prompt). Each turn streams 30 s continuous audio input (750 tokens), 12 s audio output (300 tokens), and 80 text output tokens at 2 turns/min. Using Eq. `(10-16)`, calculate:

1. Per-minute cost for 10 uncompressed turns (5 min) vs. 40 uncompressed turns (20 min);
2. Per-minute cost and percentage savings on the 40-turn call when `contextWindowCompression` triggers at 25,000 tokens and compacts to an 8,000-token window;
3. The extra per-minute surcharge of adding uncompressed 1 FPS low-resolution video (3,000 video tokens/turn at $\$1.00/\mathrm{M}$) to the 10-turn call.

**Reference Answer**: Each completed turn adds $\Delta_{\mathrm{hist}} = 750 + 300 = 1050$ audio tokens billed at full $\$3/\mathrm{M}$ on every subsequent turn:

- **5 min (10 turns uncompressed)**: $47,250$ resent audio tokens yield **$\$0.0423/\mathrm{min}$**.
- **20 min (40 turns uncompressed)**: Resent audio explodes to $819,000$ tokens ($\$2.457$, or $89.8\%$ of the bill), driving cost to **$\$0.1368/\mathrm{min}$**.
- **20 min (40 turns compressed)**: Compacting history past 25,000 tokens back to a 7,000-token media window (8,000 total minus the 1,000-token prompt) cuts resent audio to $527,450$ tokens, lowering cost to **$\$0.0930/\mathrm{min}$**—a **$31.98\%$** saving.
- **1 FPS video surcharge**: Over 10 turns, fresh plus resent video totals $165,000$ tokens ($\$0.165$), adding **$+\$0.0330/\mathrm{min}$**.

**Engineering Takeaway**: On uncached live APIs, sliding-window compression and adaptive video frame-rate gating are mandatory safeguards against runaway quadratic session costs.

<a id="e10-15"></a>

#### E10-15: Self-Hosted H100 Bandwidth Ceiling and Monthly Break-Even Scale

Renting one H100 80 GiB SXM costs $\$3.50/\mathrm{h}$ with $3.35\ \mathrm{TB/s}$ peak HBM3 bandwidth ($65\%$ effective utilization) and $35\%$ diurnal traffic utilization. Applying Eqs. `(10-17)` and `(10-18)`, compute:

1. Time to read $13.69\ \mathrm{GiB}$ binary ($14.7\ \mathrm{GB}$ decimal) of FP16 weights once;
2. Diurnal compute cost per minute for continuous full-duplex PersonaPlex (4.5 streams/GPU) vs. decoupled FP8 `vLLM-Omni` (42 streams/GPU), plus the 2-GPU HA floor cost ($730\ \mathrm{h/mo}$) at $50,000\ \mathrm{min/mo}$;
3. Monthly break-even volumes $M^*$ against $\$0.060$, $\$0.035$, and $\$0.020/\mathrm{min}$ APIs given $\$15,000/\mathrm{mo}$ fixed MLOps overhead and $\$0.006/\mathrm{min}$ self-hosted variable cost.

**Reference Answer**: Effective HBM3 bandwidth is $B_{\mathrm{eff}} = 3.35 \times 1000 \times 0.65 = 2177.5\ \mathrm{GB/s} \approx 2028.0\ \mathrm{GiB/s}$.

- **Single weight read**: $13.69 / 2028.0 \times 1000 = 14.7 / 2177.5 \times 1000 = 6.75\ \mathrm{ms}$.
- **Compute unit cost & HA floor**: Continuous FP16 costs $3.50 / (60 \times 4.5 \times 0.35) = \$0.0370/\mathrm{min}$, whereas decoupled FP8 drops to $3.50 / (60 \times 42 \times 0.35) = \$0.0040/\mathrm{min}$. At $50,000\ \mathrm{min/mo}$, however, two 24×7 HA GPUs cost $\$5,110/\mathrm{mo}$, imposing a floor of **$\$0.1022/\mathrm{min}$** before labor.
- **Break-even volumes $M^* = F_{\mathrm{ops}} / (c_{\mathrm{API}} - c_{\mathrm{var}})$**:
  - vs. $\$0.060/\mathrm{min}$: $15000 / 0.054 = 277,778\ \mathrm{min/mo}$;
  - vs. $\$0.035/\mathrm{min}$: $15000 / 0.029 = 517,241\ \mathrm{min/mo}$;
  - vs. $\$0.020/\mathrm{min}$: $15000 / 0.014 = 1,071,429\ \mathrm{min/mo}$.

**Engineering Takeaway**: Absent strict data-residency mandates, self-hosting voice GPUs below roughly $300\mathrm{k}$–$1\mathrm{M}\ \mathrm{min/mo}$ loses money to 2-GPU high-availability idle floors and fixed MLOps payroll.

<a id="e10-16"></a>

#### E10-16: ★ Sub-100 ms Persistent Memory via Partial-STT Speculative Prefetch

A temporal knowledge-graph lookup has median latency $L_{\mathrm{query}} = 155.0\ \mathrm{ms}$ ($\sigma_{\ln} = 0.25$), breaking the $100\ \mathrm{ms}$ voice-memory budget when run synchronously. Speculative prefetching launches the query $T_{\mathrm{lead}} = 450.0\ \mathrm{ms}$ early on stable partial transcripts, paying only a $1.0\ \mathrm{ms}$ RAM read on hit. Using Eq. `(10-19)`, compute analytical expected wait at $50\%$ and $85\%$ hit rates, and check 4,000-turn Monte Carlo `P50`, mean, and `<100 ms` compliance at $85\%$ hit rate.

**Reference Answer**: Since $450.0\ \mathrm{ms} > 155.0\ \mathrm{ms}$, every cache hit hides the entire graph lookup behind user speech, leaving only the $\max(1.0, 155.0 - 450.0) = 1.0\ \mathrm{ms}$ RAM read. By Eq. `(10-19)`:

- **At $50\%$ hit rate**: $\mathbb{E}[L_{\mathrm{eff}}] = 0.50\times 1.0 + 0.50\times 155.0 = 78.0\ \mathrm{ms}$.
- **At $85\%$ hit rate**: $\mathbb{E}[L_{\mathrm{eff}}] = 0.85\times 1.0 + 0.15\times 155.0 = 24.1\ \mathrm{ms}$.

Across 4,000 log-normal Monte Carlo turns at $85\%$ hit rate, critical-path wait achieves a median of $1.0\ \mathrm{ms}$, a mean of $24.2\ \mathrm{ms}$ (matching $24.1\ \mathrm{ms}$ analytically), and $85.95\%$ compliance under $100\ \mathrm{ms}$.

**Engineering Takeaway**: Issuing asynchronous memory lookups on partial transcripts overlaps database I/O with the caller's closing syllables, bringing rich long-term memory safely inside sub-100 ms budgets.

<a id="e10-17"></a>

#### E10-17: ★ Four-Tier Voice QA Coverage and Backchannel/Barge-In Confusion

Audit defect detection across the 4-tier voice QA pyramid spanning four failure classes: tool-schema logic, acoustic VAD/barge-in, codec/packet loss, and edge playback drift. Then evaluate Eq. `(10-20)` over 200 simulated backchannel scores $\mathcal{N}(0.32, 0.14^2)$ and 200 true barge-in scores $\mathcal{N}(0.76, 0.12^2)$ at aggressive ($0.35$), balanced ($0.55$), and sluggish ($0.80$) stop thresholds.

**Reference Answer**: Each QA tier unlocks one additional production failure mode, advancing cumulative defect coverage in four steps: Tier 1 text unit tests catch $25.0\%$, Tier 2 local audio CI reaches $50.0\%$, Tier 3 caller simulators hit $75.0\%$, and Tier 4 edge stereo replay achieves $100.0\%$.

Sweeping the interruption threshold across the 200 backchannel and 200 barge-in trials yields:

| Threshold $\theta$ | Operating Regime | Backchannel False Stop ($\downarrow$) | True Barge-In Recall ($\uparrow$) | True Barge-In Miss ($\downarrow$) |
|---:|---|---:|---:|---:|
| $0.35$ | Too aggressive | $45.0\%$ | — | Very low |
| $0.55$ | Balanced sweet spot | **$5.0\%$** | **$96.5\%$** | $3.5\%$ |
| $0.80$ | Too sluggish | Very low | $40.0\%$ | **$60.0\%$** |

Threshold $0.35$ halts the agent on nearly half of polite listener acknowledgments ("uh-huh"), while $0.80$ ignores $60.0\%$ of genuine corrections; $0.55$ balances both errors cleanly.

**Engineering Takeaway**: Text-only tests leave three quarters of voice failure modes blind, and production turn-taking must score backchannels and true interruptions separately to calibrate thresholds.

<a id="e10-18"></a>

#### E10-18: ★ Edge Dual-Channel Stereo Forensics and Independent Referee Clock

Analyze a 3.0-second, 16 kHz edge stereo recording ($10.0\ \mathrm{ms}$ hop, $0.03$ RMS threshold) with user speech on `Ch0` and agent speaker playout on `Ch1`. User Turn 1 spans $[0.20, 0.90]\ \mathrm{s}$, Agent Turn 1 plays during $[1.46, 2.32]\ \mathrm{s}$, and User Turn 2 barges in across $[2.10, 2.75]\ \mathrm{s}$. Server OTel logs report Turn 1 latency as $450.0\ \mathrm{ms}$. Using Eq. `(10-21)`, compute true V2V latency, the server blind spot, true barge-in stop latency, and double-talk overlap.

**Reference Answer**: An independent energy referee clock reads objective physical timestamps directly from the edge stereo tracks without trusting server telemetry:

- **True V2V latency**: From User Turn 1 offset ($0.90\ \mathrm{s}$) to Agent Turn 1 acoustic onset ($1.46\ \mathrm{s}$), true latency equals $(1.46 - 0.90)\times 1000 = 560.0\ \mathrm{ms}$.
- **Server edge blind spot**: Because the server logged packet emission ($1.35\ \mathrm{s}$) rather than acoustic playout, it missed $560.0 - 450.0 = 110.0\ \mathrm{ms}$ of downlink transit, jitter buffering, and audio-driver delay.
- **True barge-in stop & overlap**: After User Turn 2 starts at $2.10\ \mathrm{s}$, agent audio continues until $2.32\ \mathrm{s}$, yielding a $220.0\ \mathrm{ms}$ barge-in stop latency and $220.0\ \mathrm{ms}$ of double-talk overlap.

**Engineering Takeaway**: Server traces systematically omit client-side playback buffers; dual-channel edge stereo recording with an independent acoustic clock is the only ground-truth ruler for V2V latency and interruption stop time.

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
11. Ray, S., Dhandhania, K., Barres, V., et al. (2026). *$\tau$-Voice: Benchmarking Full-Duplex Voice Agents on Real-World Domains* (`arXiv:2603.13686`); Jain, D., et al. (2025). *VoiceAgentBench* (`arXiv:2510.07978`); Pahwa, R., et al. (2026). *Audio2Tool* (`arXiv:2604.22821`); Mao, Sun, Liu, & Gonzalez (UC Berkeley, ICLR 2026). *Real-Time Audio Tool Bench*.
12. Zhou, X., Ao, J., Liu, X., et al. (2026). *What Did I Just Say? Self-Listening for Full-Duplex Speech Models*. `arXiv:2609.05592`.
13. Westhausen, N. L., & Meyer, B. T. (2020). *Acoustic Echo Cancellation with the Dual-Signal Transformation LSTM Network* (DTLN-aec). `arXiv:2010.14337`.
14. Stivers, T., Enfield, N. J., Brown, P., et al. (2009). *Universals and Cultural Variation in Turn-Taking in Conversation*. PNAS, 106(26), 10587–10592.
15. Levinson, S. C. (2016). *Turn-Taking in Human Communication — Origins and Implications for Language Processing*. Trends in Cognitive Sciences, 20(1), 6–14.
16. Rasmussen, P., Paliychuk, P., Beauvais, T., et al. (2025). *Zep: A Temporal Knowledge Graph Architecture for Agent Memory* (Graphiti). `arXiv:2501.13956`.
17. Packer, C., Wooders, S., Lin, K., et al. (2023). *MemGPT: Towards LLMs as Operating Systems* (Letta). `arXiv:2310.08560`.
18. Qiu, J., Zhang, J., Chen, Z., et al. (2026). *VoiceAgentRAG: Solving the RAG Latency Bottleneck in Real-Time Voice Agents Using Dual-Agent Architectures* (`arXiv:2603.02206`); Chen, Y., et al. (2025). *WavRAG* (`arXiv:2502.14727`); Min, D. J., et al. (2024). *SpeechRAG* (`arXiv:2412.16500`); Wu, B., et al. (2025). *Step-Audio 2 Technical Report* (`arXiv:2507.16632`).
19. Valin, J.-M., Vos, K., & Terriberry, T. (2012). *Definition of the Opus Audio Codec*. IETF RFC 6716.
20. Schulzrinne, H., & Taylor, T. (2006). *RTP Payload for DTMF Digits, Telephony Tones, and Telephony Signals*. IETF RFC 4733.
21. ITU-T (1988). *Recommendation G.711: Pulse Code Modulation (PCM) of Voice Frequencies* ($\mu$-law / A-law Companding).
22. Bluetooth SIG (2023–2025). *Hands-Free Profile (HFP 1.5–1.9) & Low Complexity Communication Codec (LC3 / LE Audio) Specifications*.
23. Chromium Project. *Issue 687574: WebAudio Output Played Directly to `AudioContext.destination` Bypasses `getUserMedia` Acoustic Echo Cancellation (AEC)*.
24. Model Context Protocol (`modelcontextprotocol/python-sdk`, MIT) & Kyutai Labs (`kyutai-labs/unmute`, MIT code / CC-BY-4.0 weights) Official Documentation (2025–2026).
25. OpenAI (2026). *Realtime API (`gpt-realtime-2.1`, Remote MCP & `conversation.item.truncate`) and Full-Duplex `gpt-live-1.1` / `Quip` Documentation & Pricing* (Verified 2026-12-07).
26. Google DeepMind (2026). *Gemini Live API (`gemini-4-live` & `gemini-3.8-live`), Mandatory `NON_BLOCKING` Function Calling, `interaction_status`, and `contextWindowCompression` Best Practices* (Verified 2026-12-07).
27. Amazon Web Services (2026). *Amazon Bedrock Nova 2 / 2.5 Sonic Bidirectional Streaming Speech-to-Speech Documentation & Pricing* (Verified 2026-12-07); xAI (2026). *Grok Voice 3.0 Realtime API*; Mistral AI (2026). *Voxtral 3 Enterprise Voice Stack*.
28. LiveKit (2025–2026). *LiveKit Agents v1.x Architecture, SIP Trunking, Native MCP, Adaptive Interruption, and `AgentSession` Testing Harness*.
29. Daily / Pipecat (2025–2026). *Pipecat Frame Pipeline Architecture, Smart-Turn v3 (BSD-2), `pipecat-ai-mcp-server`, and Pipecat Evals*.
30. TEN Framework (2025–2026). *TEN Real-Time Conversational Graph & TEN VAD Technical Documentation*.
31. European Union (2024–2026). *Regulation (EU) 2024/1689 (EU AI Act, Articles 5 & 50) and GDPR (Articles 9 & 17)*; State of Illinois *Biometric Information Privacy Act (740 ILCS 14, Section 15)*.
