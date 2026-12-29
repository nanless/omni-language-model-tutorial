# Chapter 21 · Real-Time Voice Agent Architecture, Production Edge Cases, and System Selection

🌐 [简体中文](../chapters/21_voice-agents-frameworks-edge-cases.md) ｜ **English**

> **Vol.3 Production Role and Reading Roadmap**: The preceding four chapters wired together pluggable streaming vocal interfaces, acoustic physics, lossy-network transport, and full-duplex dialogue architectures. This chapter deploys that voice pipeline into enterprise production. We first dissect four flagship real-time voice agent frameworks and cancellation propagation (§21.1), then pair fast-slow dual-track reasoning with `xgrammar` FSM constrained decoding and SAGA transaction compensation (§21.2). Next, we establish the 6-queue `epoch_id` atomic flush protocol and 10 production edge-case failures (§21.3), followed by six timeless cloud voice-gateway primitives and a permanent algebraic TCO model (§21.4). We close with `< 100 ms` cross-session memory plus a 4-tier stereo QA loop (§21.5), and a unified side-by-side audit of four system architectures on the same `28.0 s` airline refund-and-rebooking script (§21.6).
>
> - **Dual-Track Routing (`Skip-to-Delta`)**: Backend engineers already comfortable with text LLM function calling and MCP can skim the serial tail-latency law in §21.1.1, then jump straight to cancellation propagation (§21.1.2–§21.1.5), the `500 ms` grace period with SAGA compensation (§21.2.3), and the 6-queue atomic flush (§21.3). Technical leads scoping an architecture decision can read the permanent TCO equations (§21.4.2) and the 28-second four-way benchmark table (§21.6) first, then circle back to specific failure playbooks.
> - **Prerequisite Self-Check (3 Questions)**: (1) Why must the wireless last mile use WebRTC UDP with Opus PLC rather than WebSocket TCP ([Vol.3 Chapter 18](18_full-duplex-16step-webrtc-svad.md))? (2) How does the client playback clock `played_ms` differ from word-level TTS timestamps? (3) Why must asynchronous dialogue summarization never run ahead of barge-in confirmation?
> - **Time Budget**: Framework scan and 28-second selection table **25 min** | Full derivations and failure atlas **70 min** | Running the `G29` kernel and stereo forensic listening **30 min**.
> - **Kernel and Interactive Workbench**: Powered by the zero-GPU pure-NumPy kernel [`g29_xgrammar_fsm_mask.py`](../codes/kernels/g29_xgrammar_fsm_mask.py), paired with stereo field audio [duplex_bargein_yield_stereo.wav](../assets/audio/v2/scenes/duplex_bargein_yield_stereo.wav), [ch12_aec_echo_bleed.wav](../codes/chapters/ch12/audio/ch12_aec_echo_bleed.wav), and [Lab 4: Real-Time Duplex Latency, Barge-In, and Three-Track TCO Calculator](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en).

A traveler standing in a noisy airport terminal switches to speakerphone and calls an airline voice agent: "Can you check booking K-7-M... oh sorry, K-7-N-4-2? My flight is delayed—how much is the refund fee?" Halfway through the reply, the traveler hears "a 200-yuan fee" and immediately cuts in: "Forget it, just refund the ticket." Less than a second after confirming the refund, a travel companion calls out that rebooking for tomorrow is free, and the caller shouts: "Wait! Do not refund it—rebook me for tomorrow instead!" That 28-second call shatters most demo voice assistants. On $\tau$-Voice (`arXiv:2603.13686`), an enterprise full-duplex benchmark spanning 278 real-world tickets, text-only reasoning achieves roughly `85%` `pass@1`, whereas switching to live speech drops task success to `26%–38%`. Human error audits reveal an even sharper lesson: `79%–90%` of failures stem not from misheard phonemes, but from broken state management, stale tool collisions, unrolled playback memory, and uncompensated write side effects.

The fundamental gulf between a voice agent and a text chatbot is that **time cannot pause, speech already emitted cannot be unsaid, and external side effects run concurrently with acoustic propagation**. In a chat window, waiting `3 s` for a database query before rendering JSON feels effortless. On a phone call, `1.2 s` of dead air convinces the caller the line dropped and triggers a repeated prompt. Worse still, if a sudden "Wait!" fails to pierce six audio and inference queues within `5 ms` and interlock with business transaction locks, the system crashes into a cascading incident: the speaker falls silent, the ticket is already refunded, and the dialogue history insists it read out the confirmation code. This chapter dissects that production chain layer by layer, supplying verifiable equations, state machines, and architecture selection criteria.

> **Minimal Operational Metrics Box (Full Definitions and Four Audio Evaluation Rules in the Vol.5 Evaluation Chapter)**
>
> - **Distinguishing the Four "First-X" Latencies**: `TTFT` marks when the LLM emits its first text token; `TTFB` marks the first TTS byte (excluding any pre-flushed 44-byte WAV header); `TTFA` marks the first playable server PCM audio frame; `V2V` (or `TTFP`) measures end-to-end physical time from user silence to ear-audible first audio, including network RTT and playback buffering.
> - **Concurrency and Tail-Latency Reporting**: Always pair `P50 / P95 / P99` latency with concurrency $C$. Never sum per-hop medians to claim an end-to-end SLA, and never substitute server log timestamps for edge stereo-clocked physical recordings.
> - **Licensing and Pricing Boundaries**: Open-source frameworks require a four-layer license check across code, weights, data, and non-compete riders. Commercial API rates and GPU rentals decay quarterly; this chapter derives permanent algebraic cost laws, while live pricing resides in Layer-4 [`ecosystem/pricing-and-tco_EN.md`](../ecosystem/pricing-and-tco_EN.md).

### Core Chapter Notation Quick Reference

| Symbol | Meaning and Engineering Intuition | First Appears |
|---|---|---|
| $M,\ \alpha,\ f_i,\ m_i,\ \sigma_i$ | Serial hop count, single-hop tail rate, hop-$i$ physical floor, excess median, and log-jitter std | §21.1.1 |
| $\Delta L_{\mathrm{eager}},\ p_{\mathrm{res}},\ r_{\mathrm{spec}},\ \kappa_{\mathrm{comp}}$ | Eager-prefill latency gain, false-alarm resume rate, cancel compute ratio, and compute multiplier | §21.1.1 |
| $\sigma_j,\ g_j,\ r,\ b_{\mathrm{fork}}$ | `TaskLedger` task state, active main generation, callback generation, and read-only fork flag | §21.1.4 |
| $V,\ \mathcal{M}_{\mathrm{CI}},\ \mathcal{S}_{\mathrm{CD}},\ t_{\mathrm{fsm}}$ | Vocabulary size, offline CI bitmask, online CD candidate set, and per-step mask latency | §21.2.1 |
| $\rho_{\mathrm{hit}},\ T_{\mathrm{grace}},\ T_{\mathrm{filler}},\ \Delta L_{\mathrm{grace}}$ | Prefix-cache hit rate, write grace window, filler duration, and user-perceived grace overhead | §21.2.2 |
| $e_{\mathrm{cur}},\ \tau_{\mathrm{flush}},\ t_{\mathrm{play}},\ \theta_{\mathrm{cov}},\ \eta_{\mathrm{waste}}$ | Monotonic `epoch_id`, 6-queue flush time, playback clock, heard coverage threshold, and waste ratio | §21.3.1 |
| $c_{\mathrm{total}},\ P_{\mathrm{peak}},\ U_{\mathrm{eff}},\ M,\ \xi,\ M^*$ | Full per-minute cost, peak concurrency, tidal utilization, monthly volume, cache miss rate, and breakeven | §21.4.2 |

---

<a name="sec-21-1"></a>

## 21.1 Deep Dive into Four Real-Time Voice Agent Frameworks and Cancellation Propagation

When building an enterprise voice agent, the first architectural choice is not which frontier LLM to call, but which runtime orchestrator welds microphones, echo cancellation, endpointing, streaming inference, tool execution, and speakers into one deterministic state machine. Under live traffic, two physical mechanisms separate crisp conversation from zombie audio leaks: **serial hop tail-latency amplification**, and **leak-free cancellation propagation across every upstream and downstream queue on barge-in**.

<a name="sec-21-1-1"></a>

### 21.1.1 Four Orchestration Invariants and "Eight Traffic Lights" Tail-Latency Variance

Regardless of framework choice, every production voice orchestrator must uphold four structural invariants:

1. **Separated Media Transport Topology**: The client last mile runs WebRTC (UDP, Opus, and PLC) into a Selective Forwarding Unit (SFU) that relays media packets without transcoding. Inside the data center, service hops use WebSocket or gRPC, while PSTN telephony enters through native SIP and RTP gateways.
2. **Bounded Frame Streams with Backpressure**: Streaming TTS often synthesizes at `5×–8×` real time ($\mathrm{RTF} \approx 0.12\text{–}0.20$). Without high- and low-watermark backpressure on downstream queues, every user interruption discards seconds of already synthesized and billed audio.
3. **Strong Cancellation Propagation Consistency**: Once barge-in fires, the orchestrator must atomically cancel in-flight ASR finalization, abort the Thinker token stream, close the TTS stream, drain playback buffers, and reconcile dialogue history against `played_ms`. One missed hop surfaces `200 ms` later as stale audio or phantom memory.
4. **Compliance and Four-Layer License Clearance**: Commercial deployments must audit code, model weights, training data, and commercial non-compete riders before wiring any runtime into core product paths.

Why do production dashboards show green medians across VAD, ASR, LLM, TTS, and gateway hops—summing to under `800 ms`—while callers complain that one in three turns stalls near `1 s`? Picture an 8-hop cascaded pipeline as **eight independent traffic lights** on a morning commute. Even if every intersection clears green `95%` of the time ($\alpha = 0.05$ tail risk), hitting all eight greens drops to $0.95^8 \approx \mathbf{66.3\%}$. By the complement law, the probability of striking at least one tail hop is:

$$
P(\text{at least one tail hop}) = 1 - (1 - \alpha)^M \tag{21-1}
$$

Here, $\alpha \in (0, 1)$ denotes the single-hop tail probability (`P95` corresponds to $\alpha = 0.05$), $M$ is the number of independent serial hops, and $P(\text{at least one tail hop})$ represents the end-to-end tail-hit probability. Substituting $M = 8$ and $\alpha = 0.05$ yields a **`33.7%`** pipeline tail rate. Compressing the chain to 4 hops via native speech-to-speech cuts that exposure almost in half to **`18.6%`**.

Moreover, network round trips and GPU queue waits are right-skewed and heavy-tailed: fast passes cannot beat physical floor $f_i$, whereas garbage collection or batching contention can stretch a hop `2×–3×`. Modeling hop $i$ as a shifted log-normal variable $L_i = f_i + m_i \exp(Z_i)$ with $Z_i \sim \mathcal{N}(0, \sigma_i^2)$, subtracting pipeline overlap $\Delta_{\mathrm{ovl}}$, and adding a shared congestion shock $\delta_s$ occurring with probability $p_s$, the end-to-end mean and variance are:

$$
\begin{aligned}
\mathbb{E}[L_{\mathrm{V2V}}] &= \sum_{i=1}^{M}\!\left[f_i + m_i \exp\!\left(\frac{\sigma_i^2}{2}\right)\right] - \Delta_{\mathrm{ovl}} + p_s \delta_s, \\
\operatorname{Var}\!\left(\sum_{i=1}^{M} L_i\right) &= \sum_{i=1}^{M} m_i^2 \bigl(\exp(\sigma_i^2) - 1\bigr)\exp(\sigma_i^2)
\end{aligned} \tag{21-2}
$$

Here, $f_i$, $m_i$, and $\sigma_i$ denote hop $i$'s physical floor latency, excess median, and log-standard deviation; $M$ is the serial hop count; $\Delta_{\mathrm{ovl}}$ represents parallel streaming overlap; and $p_s$ and $\delta_s$ denote the shared congestion probability and penalty (adding $p_s(1 - p_s)\delta_s^2$ to total variance when enabled). Across 6,000 Monte Carlo trials, a typical 8-hop cascade whose per-hop medians sum to `785 ms` exhibits true `P50 / P95 / P99` latencies of `803 / 928 / 996 ms`, meeting an `<= 800 ms` budget only `48.3%` of the time. Variance attribution exposes the exact bottleneck: **`llm_ttft` (`47.1%`) + `asr_finalize` (`19.2%`) + `vad_eot` (`16.7%`) account for `83.0%` of total tail variance**, rising to `95.3%` once `tts_ttfb` (`12.3%`) is included.

![Figure 21-1: End-to-end V2V latency waterfalls and tail-percentile amplification across cascaded, speculative-optimized, and native S2S pipelines](../figures_en/fig50_ch10_v2v_latency_waterfall.png)

*Figure 21-1 contrasts first-audio waterfalls and heavy tails across standard cascades, eager-optimized cascades, and native S2S. Cutting serial hops and overlapping inference pull the `P95/P99` tail back inside interactive budgets.*

Even within a strict auditable cascade, two overlap techniques shave roughly `300 ms` immediately. First, **speculative prefill (`EagerEndOfTurn`)** starts read-only LLM prefill $T_{\mathrm{lead}}$ early when semantic endpointing predicts turn completion, discarding the draft at compute ratio $r_{\mathrm{spec}}$ if the user resumes speaking with probability $p_{\mathrm{res}}$. Second, **short first-clause flushing** forwards the first $N_1 = 4$ LLM words straight to streaming TTS, hiding the remaining $N_{\mathrm{sent}} - N_1$ words behind initial audio playback:

$$
\Delta L_{\mathrm{eager}} = (1 - p_{\mathrm{res}})\min\!\left(T_{\mathrm{lead}},\, L_{\mathrm{TTFT}}\right), \qquad
\kappa_{\mathrm{comp}} = 1 + p_{\mathrm{res}}\, r_{\mathrm{spec}}, \qquad
\Delta L_{\mathrm{chunk}} = \frac{N_{\mathrm{sent}} - N_1}{r_{\mathrm{LLM}}} \tag{21-3}
$$

Here, $\Delta L_{\mathrm{eager}}$ denotes net wait-time saved by speculative prefill, $\kappa_{\mathrm{comp}}$ is the resulting compute cost multiplier, $L_{\mathrm{TTFT}}$ is LLM time to first token, $r_{\mathrm{LLM}}$ is output word rate per second, and $\Delta L_{\mathrm{chunk}}$ represents the latency gain from early 4-word clause flushing. With representative production parameters ($L_{\mathrm{TTFT}} = 190\ \mathrm{ms}$, $T_{\mathrm{lead}} = 160\ \mathrm{ms}$, $p_{\mathrm{res}} = 0.10$, $r_{\mathrm{spec}} = 0.65$), eager prefill saves **`144 ms`** at just **`6.5%`** extra compute, and 4-word clause flushing recovers another **`286 ms`**. One hard safety rule governs speculative execution: **never fire database writes, SMS triggers, or payment calls before end-of-turn finalizes**.

<a name="sec-21-1-2"></a>

### 21.1.2 `LiveKit Agents`: WebRTC SFU, Native SIP Convergence, and Six-Step Playback Truncation

**`LiveKit Agents`** (`livekit/agents`, Apache-2.0) sets the enterprise benchmark for unified WebRTC and carrier-telephony (SIP) voice deployment. Its core design joins the agent worker directly into a low-latency WebRTC SFU room as a first-class participant. The SFU handles edge encryption, bandwidth estimation, and SIP trunk bridging, while `AgentSession` orchestrates acoustic VAD, semantic turn detection, streaming inference, and synchronized audio playout.

![Figure 21-2: LiveKit real-time voice agent and distributed SFU media topology (LiveKit Inc., livekit/livekit-docs, MIT)](../figures/papers/tier1/PF-107.svg)

*Figure 21-2 (`PF-107`, MIT license) depicts the decoupled media and worker planes in LiveKit. Client devices attach over UDP/SRTP to the nearest edge SFU while agent workers join dynamically per room, eliminating extra public-internet hops through central media proxies.*

Two engineering details define `LiveKit Agents` in production. First, its `Turn Detector` spans two clear generations: `v1` runs text-only semantic endpointing via a `Qwen2.5-0.5B-Instruct` ONNX model (roughly `396 MB`, `50–160 ms` on CPU across 14 languages), whereas `v1.1 / v1.1-mini` fuses acoustic prosody with text to trim turn-confirmation latency by another `15%–34%`. Second, it implements a textbook **six-step cancellation and `played_ms` truncation loop**:

1. **Cancel the Active Speech Handle**: Once VAD and semantic barge-in confirm an interruption, invoke `speech_handle.interrupt()` to inject asynchronous cancellation into both the in-flight LLM stream and TTS synthesis stream.
2. **Flush Queued Output Audio**: Call `audio_output.clear_buffer()` to discard pending PCM frames before they reach the WebRTC encoder.
3. **Await Playout Drain**: Run `await audio_output.wait_for_playout()` so the final fade-out packet exits the audio hardware path cleanly.
4. **Estimate Physical Played Cursor**: Combine pushed audio duration with wall-clock elapsed time via `playedMs = min(pushedMs, max(0, now - segmentStartAt))`.
5. **Truncate History at Word Alignment**: Use `TranscriptionSynchronizer` with TTS word-level timestamps to strip unheard words, committing only `synchronized_transcript` marked `interrupted: true`.
6. **Synchronize Cloud Realtime Sessions**: When backed by a hosted bidirectional speech model, invoke `_rt_session.truncate()` so server-side memory discards the same unheard tail.

<a name="sec-21-1-3"></a>

### 21.1.3 `Pipecat`: Transport-Agnostic Frame Pipelines and Bidirectional `InterruptionFrame` Broadcast

Unlike `LiveKit Agents`'s tight integration with an SFU room fabric, **`Pipecat`** (`pipecat-ai/pipecat`, BSD-2-Clause) models a voice agent as a **transport-agnostic directed frame pipeline**. Whether audio arrives over WebRTC, WebSocket, Twilio Media Streams, or a local microphone, ingress adapters wrap every event into typed frames (`AudioRawFrame`, `TranscriptionFrame`, `LLMTextFrame`, `TTSAudioRawFrame`). Each processor node snaps in or out cleanly, making vendor swaps trivial.

![Figure 21-3: Pipecat voice and multimodal agent frame-pipeline anatomy (Daily / Pipecat Authors, pipecat-ai/docs, BSD-2-Clause)](../figures/papers/tier1/PF-108.png)

*Figure 21-3 (`PF-108`, BSD-2-Clause license) illustrates Pipecat's modular frame graph. Input transport feeds framed audio through VAD, semantic turn analysis, and STT into the context aggregator, LLM, streaming TTS, and output transport, scheduling control and data frames on prioritized lanes.*

Two primitives keep `Pipecat`'s cancellation propagation deadlock-free. First, data frames carry a `Frame.interruptible` flag while control metadata (`StartFrame`, `EndFrame`, tool ledger frames) remains non-interruptible, ensuring flushes purge stale speech without corrupting session state. Second, `Silero VAD` works alongside `LocalSmartTurnAnalyzerV3`—known as `Smart-Turn v3`, an `~8 MB` INT8 ONNX model reading 8 seconds of raw prosody across 23 languages in `~9–12 ms` on fast CPUs, `~37 ms` on small cores, or `~1–5 ms` in FP32 on GPU. The moment barge-in triggers, the pipeline broadcasts a high-priority **`InterruptionFrame`** on the `SystemFrame` bypass lane both upstream and downstream. Every node drains local buffers and cancels active coroutines immediately. One production pitfall merits explicit care: always enable a serialization lock on the Context Aggregator so rapid back-to-back utterances never commit two concurrent TTS clauses out of order.

<a name="sec-21-1-4"></a>

### 21.1.4 `Gander / Omni-Interaction-Agent`: Fast Cerebellum, Slow Brain, and the Four-Line `TaskLedger` Fence

Both preceding frameworks still center on single-brain orchestration. When a business workflow simultaneously demands **`200–350 ms` natural full-duplex barge-in** and **`2–15 s` multi-step cross-system tool planning**, a single model stalls—unable to listen to user corrections while waiting on slow backend calls. The open-source reference architecture **`Gander / Omni-Interaction-Agent`** (`arXiv:2609.08977`, Apache-2.0; line-by-line source walkthrough in [HB-04 §4](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-4)) splits the runtime cleanly in two. A streaming **Cerebellum** built on `MiniCPM-o 4.5` runs on `1 s` causal audiovisual units with a `128 s` sliding window to handle live listening, empathy, and fillers, while an asynchronous **Brain** executes multi-step queries, code, and policy decisions (see also the companion link [Gander Brain-Cerebellum runtime diagram](../figures/papers/tier2/PF-129.png)).

![Figure 21-4: Gander (Omni-Interaction-Agent) streaming Thinker-Talker architecture (Omni-Interaction-Gander Team, Apache-2.0)](../figures/papers/tier1/PF-119.png)

*Figure 21-4 (`PF-119`, Apache-2.0 license) shows how Gander's streaming Thinker-Talker core consumes audiovisual slices on a fixed clock, emitting turn-control signals while dispatching structured task intents asynchronously to the execution plane.*

Each second, the Cerebellum emits one structured causal unit aligning sensory perception, tri-state floor control, and synchronized spoken text tokens:

$$
\underbrace{[\mathrm{audio}_t]\;[\mathrm{video}_t]}_{\text{1 s perceptual tokens}}\;\underbrace{[\mathrm{control}_t]}_{\in\{\mathrm{listen},\,\mathrm{speak},\,\mathrm{interrupt}\}}\;\underbrace{[\mathrm{text}_{t,1}]\cdots[\mathrm{text}_{t,N_t}]}_{N_t\ \text{tokens},\ N_t \ge 0} \tag{21-4}
$$

Here, $[\mathrm{audio}_t]$ and $[\mathrm{video}_t]$ denote the causal audiovisual perceptual tokens for second $t$, $[\mathrm{control}_t]$ represents the tri-state floor-control token (`listen`, `speak`, or `interrupt`), and $[\mathrm{text}_{t,1}\cdots\mathrm{text}_{t,N_t}]$ denotes the $N_t$ synchronized text tokens spoken during that second ($N_t = 0$ during silent listening).

![Figure 21-5: Gander (Omni-Interaction-Agent) asynchronous task lifecycle and generation management (Omni-Interaction-Gander Team, Apache-2.0)](../figures/papers/tier1/PF-120.png)

*Figure 21-5 (`PF-120`, Apache-2.0 license) maps concurrent task creation, main-goal redirection, read-only forking, and cancellation within one dialogue—the key defense against stale async callbacks after a caller changes intent.*

Splitting Brain and Cerebellum introduces a sharp new failure mode: **stale callback crosstalk**. Suppose a caller asks for Tuesday flights, then corrects one second later: "Switch to Wednesday, and also check my baggage allowance." If the Tuesday query finishes three seconds later and the Cerebellum blindly reads out Tuesday's fare, trust collapses instantly. `Gander` inserts a **`TaskLedger` generation fence** between the two tiers. The Cerebellum manipulates background tasks through just three primitives: `task_start` (spawns a task at `gen = 1`), `task_send` (`main` redirects the goal and atomically increments `gen += 1`; `fork` spawns a read-only side query without bumping `gen`), and `task_resolve` (cancels or commits). Every returning async event must pass a four-line admission gate:

```python
def accept_event(event, task):
    if task.status == "cancelled":
        return False  # Task cancelled: drop both main and forked callbacks
    # Allow read-only forks; main callbacks must match the active generation
    return event.is_fork or (event.run_gen == task.gen)
```

Let $\sigma_j$ be task $j$'s lifecycle status, $g_j$ its active main generation, $r$ the callback's execution generation, and $b_{\mathrm{fork}} \in \{0, 1\}$ the read-only fork indicator. The formal admission rule is:

$$
\mathrm{Accept}(e, j) = \mathbb{I}\!\left[\sigma_j \neq \mathrm{cancelled} \;\land\; \bigl(b_{\mathrm{fork}} = 1 \;\lor\; r = g_j\bigr)\right] \tag{21-5}
$$

Here, $\mathbb{I}[\cdot] \in \{0, 1\}$ denotes the indicator function (`1` admits event $e$ into the Cerebellum playout queue; `0` drops it silently), $\sigma_j$ is task status, $g_j$ and $r$ are the active and event generations, and $b_{\mathrm{fork}}$ marks read-only side queries. In the Tuesday-to-Wednesday scenario, the late Tuesday response fails $r = 1 \neq g_j = 2$ and vanishes cleanly, the baggage fork passes via $b_{\mathrm{fork}} = 1$, and a global "cancel everything" sets $\sigma_j = \mathrm{cancelled}$ to block all lanes.

![Figure 21-6: Gander Cerebellum-Brain dual-system asynchronous architecture and TaskLedger generation fence](../figures_en/fig119_concept_gander_dual_brain.png)

*Figure 21-6 summarizes the asynchronous split between the fast Cerebellum (`1 s` live audiovisual loop and immediate fillers) and the slow Brain (multi-step tool execution), with the `TaskLedger` generation fence blocking stale callbacks while admitting read-only forks.*

![Figure 21-7: Gander (Omni-Interaction-Agent) dual-brain data synthesis and joint training pipeline (Omni-Interaction-Gander Team, Apache-2.0)](../figures/papers/tier1/PF-121.png)

*Figure 21-7 (`PF-121`, Apache-2.0 license) details the synthetic data pipeline that trains Brain-Cerebellum coordination, injecting multi-turn barge-ins, async tool delays, and mid-flight corrections so the Cerebellum naturally bridges tool waits and emits `task_send` accurately.*

<a name="sec-21-1-5"></a>

### 21.1.5 `TEN Framework` and the `L08` Non-Compete Compliance Red Line

**`TEN Framework`** (`TEN-framework/ten-framework`) is a polyglot directed-graph engine allowing C++, Go, Python, and Node.js extensions to pass audio and control messages with zero-copy efficiency inside one process graph. Its ecosystem includes `TEN-VAD` (`10 / 16 ms` short hops that trim trailing silence latency) and `TEN Turn Detection` (built on `Qwen2.5-7B` emitting `finished / unfinished / wait` states), propagating `Interrupt`, `Audio Flush`, and `Context Rollback` signals along graph edges on barge-in.

> **Compliance Red Line (`L08` · `Apache-2.0 + Additional Restrictions [Non-OSI]`)**
>
> Never treat `TEN Framework` or `TEN-VAD` as standard permissive Apache-2.0 software just from the base header. Under our four-layer license ledger **`L08`**, its license attaches **Non-OSI Additional Restrictions prohibiting direct competition with Agora's core RTC and real-time engagement services, alongside commercial and edge-distribution constraints**. Any organization shipping real-time audio/video cloud infrastructure, RTC SDKs, or restricted edge binaries must obtain formal legal sign-off before adoption, or build on strictly permissive stacks such as `LiveKit Agents [Apache-2.0]` / `Pipecat [BSD-2-Clause]` paired with `Silero-VAD [MIT]` / `FireRedVAD [Apache-2.0]`.

![Figure 21-SVG-1: Control-plane, media-ingress, and barge-in rollback topology across four production voice agent frameworks](../figures_en/svg/svg_arch_ch10_voice_agent_livekit_pipecat_ten.svg)

*Figure 21-SVG-1 compares edge transport, control-plane scheduling, memory bypasses, and barge-in flushing across LiveKit, Pipecat, TEN, and Kyutai Unmute.*

The table below consolidates all four frameworks across six engineering dimensions:

| Framework | Media and Topology Model | Cancellation and Rollback Mechanism | Built-In Semantic Endpointing | Four-Layer License Status | Primary Production Fit |
|---|---|---|---|---|---|
| **`LiveKit Agents`** | WebRTC SFU + native SIP | 6-step `interrupt() → clear_buffer → playedMs → TranscriptionSynchronizer` loop | `Turn Detector v1` (text) and `v1.1` (audio+text) | **`Apache-2.0`** (OSI permissive) | Enterprise WebRTC and inbound/outbound SIP telephony |
| **`Pipecat`** | Transport-agnostic directed frame pipeline | High-priority bidirectional `InterruptionFrame` + `Frame.interruptible` | `LocalSmartTurnAnalyzerV3` (`9–12 ms` CPU) | **`BSD-2-Clause`** (OSI permissive) | Rapid multi-vendor swaps and flexible prototyping |
| **`Gander`** | Streaming Cerebellum ∥ Async Brain | 4-line `TaskLedger` generation fence (`main` bumps `gen`, `fork` read-only) | `1 s` causal units with `listen/speak/interrupt` | **`Apache-2.0`** (code; verify base weight license) | Natural full-duplex speech plus `2–15 s` complex tools |
| **`TEN Framework`** | Polyglot C++/Go/Python directed graph | Graph-edge `Interrupt + Audio Flush + Context Rollback` | `TEN-VAD (10/16 ms)` + `TEN Turn Detection` | **`L08` Non-OSI Rider** (Agora non-compete and distribution limits) | High-concurrency C++/Go graphs (**legal review required first**) |

> **Failure Boundary**: Framework cancellation propagation stops stale audio and blocks late read-only callbacks, **but message queues alone cannot undo an external write transaction already committed to a database or payment gateway**. We turn next to structured tool decoding and distributed transaction compensation.

---

<a name="sec-21-2"></a>

## 21.2 Fast-Slow Dual-Track Reasoning, `xgrammar` FSM Masking (`G29`), and SAGA Compensation

Wiring a voice agent to live enterprise APIs exposes two hazards rarely seen in text chatbots. First is **spoken-prose versus JSON stream collision**: if one stream mixes speech and tool calls carelessly, streaming TTS either reads curly braces aloud or stalls `+1,200 ms` retrying a missing quote. Second is **verbal regret racing an asynchronous write**: a caller confirms "refund it," then shouts "wait, stop!" half a second later—leaving funds and tickets half-committed unless protected by a grace buffer and compensating transactions.

<a name="sec-21-2-1"></a>

### 21.2.1 Dual-Track Routing and `G29` `xgrammar` Dual-Set FSM Constrained Decoding

Production systems separate conversational speech from structured JSON tool arguments through three patterns. First, **inline delimiter hard routing** cuts off TTS forwarding the instant `<|tool_call|>` appears. Second, **parallel dual-brain branching** (as in `Gander` and `VoiceChat`, `arXiv:2609.21967`) lets the Cerebellum speak a stage-1 filler within `180 ms` while the Brain fills structured arguments. Third, **finite-state machine (FSM) constrained decoding** masks invalid token logits to $-\infty$ at every step, guaranteeing **100% schema-valid JSON with zero syntax retries**.

Naive FSM masking collapses on latency: modern vocabularies exceed $V \ge 150{,}000$ tokens, so scanning the vocabulary on CPU at every decode step consumes `5–20 ms` per token and destroys voice budgets. **`xgrammar`** (Dong et al., 2024) solves this by splitting each FSM state into an offline **Context-Independent (CI)** set and a tiny online **Context-Dependent (CD)** set. Over `99%` of tokens depend solely on the current automaton state and precompile at connection setup into compact `uint32` bitmasks $\mathcal{M}_{\mathrm{CI}}(s)$ unpacked in $O(V/32)$ time. Only the tiny subset $\mathcal{S}_{\mathrm{CD}}(s)$ requiring runtime stack or key-uniqueness checks (such as blocking duplicate JSON keys or premature closing braces) runs online predicates:

$$
\begin{aligned}
\mathcal{A}(s, c) &= \mathcal{M}_{\mathrm{CI}}(s) \cup \bigl\{\, v \in \mathcal{S}_{\mathrm{CD}}(s) \;\big|\; g_{\mathrm{CD}}(v, s, c) = 1 \,\bigr\}, \\
p_{\mathrm{fsm}}(v \mid \mathbf{z}, s, c) &=
\begin{cases}
\dfrac{\exp(z_v - z_{\max})}{\sum_{u \in \mathcal{A}(s, c)} \exp(z_u - z_{\max})}, & v \in \mathcal{A}(s, c), \\[8pt]
0, & v \notin \mathcal{A}(s, c),
\end{cases}
\qquad
t_{\mathrm{fsm}} = t_{\mathrm{bitmask}}(V/32) + |\mathcal{S}_{\mathrm{CD}}(s)| \cdot t_{\mathrm{pred}}
\end{aligned} \tag{21-6}
$$

Here, $s$ and $c$ denote the current FSM state and dynamic context (such as keys already emitted), while $\mathcal{M}_{\mathrm{CI}}(s)$ is the precompiled `uint32` CI valid bitmask and $\mathcal{S}_{\mathrm{CD}}(s)$ is the small online CD candidate set. The predicate $g_{\mathrm{CD}}(\cdot)$ filters online candidates to form the combined valid set $\mathcal{A}(s, c)$, $\mathbf{z}$ is the raw logit vector with $z_{\max} = \max_{u \in \mathcal{A}} z_u$, and $t_{\mathrm{fsm}}$ represents total per-step masking latency.

**Zero-GPU Kernel Verification ([`codes/kernels/g29_xgrammar_fsm_mask.py`](../codes/kernels/g29_xgrammar_fsm_mask.py))**: We stress-test a 24-token voice-agent JSON grammar where IDs `0..16` encode valid structural tokens and keys (`{`, `}`, `:`, `,`, `"action"`, `"target"`, `"confirm"`, `"volume"`, etc.), while IDs `17..23` plant seven malformed distractors (`}}`, `,}`, `::`, `"unterminated`, etc.). At every decoding step, we inject a massive **`+15.0`** adversarial logit bias onto all seven malformed tokens—making unmasked sampling fail almost deterministically. Running `run_demo()` yields exact reproducible outputs:

| `G29` Verified Check | Stress-Test Configuration | Measured Output | Engineering Takeaway |
|---|---|---|---|
| **Adversarial JSON Validity** | 8 independent rollouts, `min_fields=2`, `+15.0` invalid bias | **`8 / 8` (`100.0%` valid)** | Malformed token probabilities lock to IEEE-754 `0.0`, eliminating syntax retries |
| **Online CD Check Fraction** | 6-state FSM (`START / EXPECT_KEY / EXPECT_COLON / EXPECT_VAL / AFTER_VAL / DONE`) | **`5.13%`** (24-token vocab); `< 1%` at `152k` vocab | Nearly all steps hit precompiled `uint32` bitmasks; steady-state cost **`< 0.05 ms/step`** |
| **Sample Rollout (`seed=0`)** | No duplicate keys, no premature close | `{"volume":50,"action":50}` | Passes Python `json.loads()` on the first pass with zero fallback |

> **Deployment Guardrail: Precompile FSM Bitmasks Before Turn 1**. Although steady-state masking takes `< 0.05 ms/step`, compiling offline CI bitmasks from scratch for a complex multi-tool enterprise JSON Schema can take **`80–200 ms`**. Compiling lazily on the first user turn causes an audible cold-start spike; always precompile and pin the active Top-K tool schemas during server startup or session handshake.

<a name="sec-21-2-2"></a>

### 21.2.2 Asynchronous MCP Scheduling, Two-Stage Fillers, and Incremental Callback Prefill

Once valid JSON leaves the model, external APIs—flight lookups, shipping trackers, CRM queries—routinely take `800 ms` to `4 s`. Production voice agents integrating **MCP (Model Context Protocol)** tools must adopt **non-blocking dual-lane scheduling** with **three delivery primitives**:

```text
Timeline (s)   0.0      0.35                  2.0           2.6         3.0
               |--------|---------------------|-------------|-----------|
Lane 1 MCP     [=== query_flight_order (0.0 -> 2.6 s) ===]=> Return(WHEN_IDLE)
Lane 2 Voice   ..(wait)..[Stage-1 filler: Checking]..[Stage-2 heartbeat]->[Speak result]
Lane 3 Risk    --------------------[If risk alert at 1.1 s]==> INTERRUPT immediate cut-in
```

Each delivery primitive has one crisp contract: **`INTERRUPT`** preempts active fillers immediately for fraud alerts or write conflicts; **`WHEN_IDLE`** queues normal lookup results until the current filler clause finishes naturally; **`SILENT`** logs background CRM notes or telemetry without disturbing speech. To prevent awkward silences beyond `1.5 s`, emit a semantic stage-1 filler at `0.35 s` and a progress heartbeat at `2.0–3.0 s` if the call is still pending.

When the async tool finally returns JSON, how do we avoid re-prefilling 20 turns and thousands of dialogue tokens from scratch? Following the asynchronous incremental-prefill protocol validated in `Full-Duplex-Bench v3` (`arXiv:2604.04847`), keep `[Pinned System + Frozen History + Turn k User + Tool Call]` byte-identical and append only `[Tool Result JSON + Caller Follow-Up]` at the tail:

$$
T_{\mathrm{prefill,inc}} = \frac{(1 - \rho_{\mathrm{hit}})\, L_{\mathrm{hist}} + L_{\mathrm{tool}} + L_{\mathrm{followup}}}{R_{\mathrm{prefill}}} \tag{21-7}
$$

Here, $\rho_{\mathrm{hit}} \in [0, 1]$ denotes the prefix-cache hit rate, $L_{\mathrm{hist}}$ is prior conversation length, $L_{\mathrm{tool}}$ and $L_{\mathrm{followup}}$ are token counts for the tool JSON payload and user follow-up, and $R_{\mathrm{prefill}}$ represents effective engine prefill throughput. On a 20-turn, `6,000`-token call with $\rho_{\mathrm{hit}} = 0.96$ (`240` uncached history tokens plus `280` tool/follow-up tokens, totaling `520` tokens recomputed), secondary TTFT plummets from `420 ms` to **`38 ms`**.

<a name="sec-21-2-3"></a>

### 21.2.3 Four-Piece Irreversible Write Defense: `500 ms` Grace Period and SAGA Compensation

Return to our opening airline refund crisis. Hearing "200-yuan fee," the traveler says "refund it," confirms verbally, and triggers `refund_order("K7N42")`. Half a second into the transition filler, a friend yells "rebooking is free!" and the caller shouts "Wait, do not refund!" While `TaskLedger` blocks stale readouts, it cannot recall a refund request that already hit the payment gateway. Protecting **irreversible write operations** (refunds, wire transfers, bookings, record deletions, outbound SMS) requires a **four-piece defense**:

1. **Two-Phase Verbal State Machine (`DRAFT → VOICE_CONFIRM → COMMIT`)**: Never jump straight to `COMMIT` on money, reservations, or external notifications. Step 1 creates a `DRAFT` record and speaks back key parameters (booking ID, amount, target date); only explicit verbal confirmation advances the state.
2. **Deterministic Idempotency Key**: Bind every write call to `idempotency_key = hash(session_id : turn_gen : call_id)` so network retries or repeated "yes, yes" confirmations never double-charge.
3. **`500 ms` Grace-Period Commit Buffer**: This is voice AI's zero-latency regret airbag. After confirmation, the voice front end immediately speaks a transition phrase lasting $T_{\mathrm{filler}} \approx 800\ \mathrm{ms}$ ("Got it, submitting your refund now..."). Shielded by that playback window, the orchestrator intentionally holds the outbound write HTTP request locally for $T_{\mathrm{grace}} = 500\ \mathrm{ms}$. The extra latency felt by the caller is:
   $$
   \Delta L_{\mathrm{grace}} = \max\!\bigl(0,\; T_{\mathrm{grace}} - T_{\mathrm{filler}}\bigr) \tag{21-8}
   $$
   Here, $T_{\mathrm{grace}}$ denotes the local write-hold grace window, $T_{\mathrm{filler}}$ is the spoken transition filler duration, and $\Delta L_{\mathrm{grace}}$ represents user-perceived delay overhead. Plugging in $T_{\mathrm{grace}} = 500\ \mathrm{ms}$ and $T_{\mathrm{filler}} = 800\ \mathrm{ms}$ yields $\Delta L_{\mathrm{grace}} = \mathbf{0\ \mathrm{ms}}$! Any "Wait!" inside that golden `500 ms` window triggers a zero-network, zero-side-effect local `ABORT`.
4. **SAGA Compensating Transaction**: If regret arrives at `800 ms`—after the request entered `IN_FLIGHT` or `COMMITTED`—never drop the handle and pretend nothing happened. Acquire an exclusive order-fund lock and keep tracking `refund_order` to terminal status. If the upstream write failed, proceed directly to rebooking; if it succeeded, **automatically execute the paired compensating tool (`void_refund / cancel_ticket`)** to restore state before rebooking, and speak back the void receipt ID.

<a name="sec-21-2-4"></a>

### 21.2.4 Empirical Breakdown in Enterprise Voice Agents: $\tau$-Voice and Decision Collapse

How sharply do these safeguards matter on live enterprise workflows? $\tau$-Voice (`arXiv:2603.13686`) stress-tested full-duplex agents across 278 airline, retail, and customer-support tickets featuring background noise, spoken self-corrections (`"K-7-M—uh no sorry, K-7-N-4-2-P"`), sudden interruptions, and mid-call constraint changes under strict company policies.

![Figure 21-8: Failure attribution and architecture comparison on real-world full-duplex voice tickets in τ-Voice (Ray et al., arXiv:2603.13686, Fig. 3, CC BY 4.0)](../figures/papers/tier1/PF-83.png)

*Figure 21-8 (`PF-83`, `arXiv:2603.13686` Fig. 3, CC BY 4.0 license) documents the stark gap between text and live voice execution. Rather than acoustic recognition errors, failures concentrate overwhelmingly in unverified tool arguments, skipped confirmation gates after barge-in, and policy state drift.*

Synthesizing findings from `VoiceAgentBench` (`arXiv:2510.07978`) and `Audio2Tool` (`arXiv:2604.22821`) reveals three root layers behind voice tool degradation. First is **spoken self-correction slot poisoning**, where abandoned characters leak into `booking_id`. Second is **post-barge-in policy amnesia**, where an interruption causes the agent to skip mandatory identity verification or fee disclosures. Third is **missing risk-aware abstention**: under noisy or side-talk ambiguity, agents blindly fire write calls instead of asking a cheap clarification question—confirming why the four-piece write defense and `xgrammar` masking are non-negotiable.

---

<a name="sec-21-3"></a>

## 21.3 Ten Production Edge-Case Failures and the 6-Queue `epoch` Atomic Flush Protocol

Frameworks, FSMs, and transaction guards make a quiet lab demo shine. What drags engineering teams into 3 a.m. incident bridges are physical microphone dropouts, browser echo bypasses, stale audio queues, and concurrent memory corruption. This section first establishes the low-level engine that eliminates post-barge-in zombie audio—the **6-queue `epoch_id` atomic flush protocol**—then verifies `played_ms` truncation and our three-step safety transaction against `G29`, and closes with an on-call atlas of **10 production edge-case failures**.

<a name="sec-21-3-1"></a>

### 21.3.1 The 6-Queue `epoch_id` `< 5 ms` Atomic Flush Protocol

Why do custom voice agents keep sputtering half a second of old speech after a caller interrupts—or blurt out two stray words a full second later? Between microphone and speaker, audio flows through **six asynchronous queues**. Calling sequential `queue.clear()` under locks creates a classic race condition: right after you empty the playback buffer, a Talker thread finishing frame 14 on the GPU pushes stale audio straight back into the freshly cleared queue.

![Figure 21-SVG-2: Monotonic epoch_id atomic flush across six audio and inference queues alongside the 28-second airline rebooking state trace](../figures_en/svg/svg_v3_v3_08_6queue_epoch_flush_28s.svg)

*Figure 21-SVG-2 illustrates lock-free generation flushing across all six queues (Panel A) alongside four-architecture metrics and compliance notes on the 28-second rebooking scenario (Panel B). Incrementing `epoch_id` atomically lets every consumer discard stale packets within `5 ms` without global locks.*

The industrial cure is a **monotonic version fence (`epoch_id` Atomic Flush)**. Each session maintains a 64-bit lock-free atomic integer `active_epoch`, and every packet traversing all six queues stamps its creation `pkt.epoch`. Upon confirmed barge-in, the control plane executes one atomic increment `e_cur = atomic_fetch_add(&active_epoch, 1) + 1`, propagating simultaneously across Q1–Q6:

| Queue Tier | Physical Carrier and Frame Granularity | Instant Action on `epoch_id` Increment | Residual Risk and Guardrail |
|---|---|---|---|
| **Q1 · Audio Capture Queue** | Mic `AudioWorklet` / PCM ring buffer (`10–20 ms`) | **Never flush uplink user speech**; stamp incoming frames with new `e_cur` | Clearing Q1 clips the caller's first interrupting syllables |
| **Q2 · AEC Reference Queue** | WebRTC AEC3 far-end playout reference ring | Lock final fade-out frame as reference tail; zero reference during silence | Must stay sample-aligned with Q6 to avoid phantom residual echo |
| **Q3 · Streaming ASR Queue** | Encoder sliding window and incremental caption queue | Freeze stale utterance state; start fresh endpoint tracking under `e_cur` | Keep a `120 ms` pre-roll buffer to protect leading consonants |
| **Q4 · Thinker Inference Queue** | LLM decode scheduler and cancellation token stream | Exit decode loop whenever `pkt.epoch < e_cur`; trigger KV/snapshot rollback | Bump `TaskLedger` `gen += 1` concurrently for in-flight tools |
| **Q5 · Talker / TTS Queue** | Acoustic codebook queue and neural vocoder chunks | Zero-copy drop every frame with `pkt.epoch < e_cur` at dequeue boundary | Halt downstream synthesis immediately to cap $\eta_{\mathrm{waste}}$ |
| **Q6 · Playout Output Buffer** | Sound-card DMA / WebRTC jitter and playout buffer | Truncate queued blocks; apply `5–10 ms` cosine fade-out to active frame | Report final `played_ms` to control plane; fade removes click pops |

Because atomic increment executes in nanoseconds and downstream consumers check `pkt.epoch < active_epoch` lock-free at dequeue time, total control-plane flush latency is bounded by atomic propagation plus worst-case consumer wake-up:

$$
\tau_{\mathrm{flush}} = \tau_{\mathrm{atomic}} + \max_{q \in \{3,4,5,6\}} \tau_{\mathrm{poll},q} + \tau_{\mathrm{fade}} < 5\ \mathrm{ms} \quad (\text{control-plane flush},\ \tau_{\mathrm{fade}} \in [5, 10]\ \mathrm{ms}) \tag{21-9}
$$

Here, $\tau_{\mathrm{atomic}}$ denotes atomic increment and memory-barrier overhead (sub-microsecond), $\tau_{\mathrm{poll},q}$ is queue-$q$ consumer wake-up latency (`< 1–2 ms` under event-driven dispatch), and $\tau_{\mathrm{fade}}$ represents the intentional `5–10 ms` raised-cosine fade-out preventing hard-cut clicks. Distinguish two metrics clearly: **logical queue purge and stale-frame rejection complete atomically in `< 5 ms`**, whereas ear-audible end-to-end stop-speaking latency—adding fade-out, OS/browser hardware buffer drain, and uplink barge-in detection—typically lands in `190–290 ms`.

<a name="sec-21-3-2"></a>

### 21.3.2 `played_ms` Word-Level Truncation (`G29` Check), `Case-02` JSON Diff, and the Three-Step Safety Transaction

Draining all six queues silences the speaker, but leaves **phantom context** poisoned inside server-side history. Because streaming TTS runs `5×–8×` faster than real time, an `8.0 s` reply containing a confirmation code finishes synthesizing in `1.2 s`. If the caller barges in at `2.15 s` without rolling back history to $t_{\mathrm{play}}$, the next turn insists it already read out the code.

Depending on transport support, production systems apply **millisecond word-coverage rollback** (keeping a word only when its heard fraction reaches threshold $\theta_{\mathrm{cov}} = 0.5$) or **chunk-level mark rollback** (such as Twilio `mark` + `clear`, retaining only fully acknowledged chunks):

$$
\begin{aligned}
\mathcal{H}_{\mathrm{ms}}(t_{\mathrm{play}}) &= \left\{\, m \;\middle|\; \frac{\max\!\left(0,\,\min(t_{\mathrm{play}}, t_m^{\mathrm{end}}) - t_m^{\mathrm{start}}\right)}{t_m^{\mathrm{end}} - t_m^{\mathrm{start}}} \ge \theta_{\mathrm{cov}} \,\right\}, \\
\mathcal{H}_{\mathrm{mark}}(t_{\mathrm{play}}) &= \left\{\, m \;\middle|\; \max_{k:\,\mathrm{mark}(k)=\mathrm{mark}(m)} t_k^{\mathrm{end}} \le t_{\mathrm{play}} \,\right\}
\end{aligned} \tag{21-10}
$$

Here, $t_{\mathrm{play}}$ denotes the client playback cursor (`played_ms`), $[t_m^{\mathrm{start}}, t_m^{\mathrm{end}}]$ is word $m$'s acoustic span, $\theta_{\mathrm{cov}} \in (0, 1]$ is the heard-coverage threshold (default `0.5`), and $\mathcal{H}_{\mathrm{ms}}$ and $\mathcal{H}_{\mathrm{mark}}$ denote the retained word sets under word-level and mark-level rollback. We track over-buffering loss via the **synthesis waste ratio**:

$$
\eta_{\mathrm{waste}} = \frac{C_{\mathrm{synth}} - C_{\mathrm{heard}}}{C_{\mathrm{heard}}} \tag{21-11}
$$

Here, $C_{\mathrm{synth}}$ denotes total synthesized characters (or acoustic frames) and $C_{\mathrm{heard}}$ denotes the portion actually heard per `played_ms`. Interrupting a `24`-word (`110`-character) reply at `2.15 s` after just `6` words (`34` characters) wastes `(110 - 34) / 34 = 223.5%` of TTS compute. Capping Q5 backpressure at `1.0–1.5 s` prevents both buffer underruns and runaway waste.

**`G29` Boundary Verification ([`codes/kernels/g29_xgrammar_fsm_mask.py`](../codes/kernels/g29_xgrammar_fsm_mask.py))**: Running `truncate_by_played_ms()` on the 5-word timeline `("Sure", 0, 180)`, `("turning", 180, 420)`, `("down", 420, 620)`, `("bedroom", 620, 920)`, `("lights", 920, 1180)` at $\theta_{\mathrm{cov}} = 0.5$ verifies the exact 1-millisecond threshold:
- At `played_ms = 520.0 ms`, word `"down"` reaches exact coverage `(520 - 420) / 200 = 0.50 >= 0.50`, retaining **`["Sure", "turning", "down"]`** and dropping `["bedroom", "lights"]`;
- Just `1 ms` earlier (`played_ms = 519.0 ms`), coverage dips to `0.495 < 0.50`, dropping `"down"` cleanly to retain **`["Sure", "turning"]`** and discard `["down", "bedroom", "lights"]`.

**Live JSON Diff Walkthrough (`Case-02`: 22-Word Reply Interrupted After Word 8)**: At `turn_id = 14`, streaming TTS generates a 22-word reply—"Your flight has now been rebooked for Wednesday at ten AM, your new confirmation code is eight three nine two zero one."—averaging `300 ms` per word. The caller barges in right after "Wednesday" (`played_ms = 2,420 ms`): "No, move it to Thursday afternoon!" The 9th word ("at") covers only `20 / 300 = 6.7% < 50%` and is trimmed, while bumping `turn_id = 15` rejects stale MCP callbacks:

```diff
--- before_rollback (unrolled: 14 words of phantom context remain)
+++ after_rollback  (word-level truncation at played_ms=2420 ms + turn_id=15 fence)
 {
-  "turn_id": 14,
+  "turn_id": 15,
   "messages": [
     {"role": "user", "content": "Move my flight to Wednesday morning"},
-    {"role": "assistant",
-     "content": "Your flight has now been rebooked for Wednesday at ten AM, your new confirmation code is eight three nine two zero one.", "truncated": false}
+    {"role": "assistant", "content": "Your flight has now been rebooked for Wednesday", "truncated": true, "played_ms": 2420},
+    {"role": "user", "content": "No, move it to Thursday afternoon!"}
   ],
+  "late_mcp_callback": {
+    "tool": "issue_boarding_pass", "call_turn_id": 14, "idempotency_key": "bk-14",
+    "action": "DROP_STALE_GEN (14 != 15)"
+  }
 }
```

> **Stereo Listening Walkthrough (Lower Volume First)**: Put on headphones and listen to [duplex_bargein_yield_stereo.wav](../assets/audio/v2/scenes/duplex_bargein_yield_stereo.wav) (`16 kHz` stereo, `6.67 s`). The left channel carries caller barge-in while the right channel captures the assistant yielding into silence, letting you hear the exact boundary of Q6 fade-out, `played_ms` reporting, and tail truncation. Watch two field traps: (1) Twilio echoes cleared pending `mark` events back after `clear`, so freeze your acknowledged prefix before issuing `clear`; (2) linear character-count interpolation without word timestamps drifts by `150–300 ms` across speaking-rate swings.

Across 20–40 turn calls, background summarization and KV-cache eviction also run to prevent memory overflow. If a background summarizer races ahead of barge-in and bakes an unheard confirmation code into a permanent summary, deleting the raw turn later cannot undo the contamination. Production systems must enforce a strict **three-step safety transaction**: **(1) `EOT / Barge-In Write Lock` (freeze playout and pause compaction) → (2) `played_ms` Rollback (trim phantom tail, increment generation, advance an irreversible `Commit Barrier`) → (3) Post-Barrier Compaction and Eviction (run transcript down-conversion, summary updates, and KV eviction strictly behind the `Commit Barrier`)**.

<a name="sec-21-3-3"></a>

### 21.3.3 Complete Troubleshooting Atlas of Ten Production Edge-Case Failures

On web speakerphones, the most notorious "ghost self-barge-in" stems from **Chromium Bug 687574**: wiring an `AudioWorklet` directly to `audioContext.destination` hides far-end playout from Chromium's built-in `libwebrtc` AEC3 (`ERLE ≈ 0 dB`), letting speaker bleed trip VAD immediately. Underneath, acoustic echo cancellation uses a **Normalized Least Mean Squares (NLMS)** adaptive filter to subtract predicted echo from microphone input $d[n]$ (freezing weights via Geigel double-talk detection during overlap):

$$
e[n] = d[n] - \mathbf{w}^\top[n]\,\mathbf{x}[n], \qquad
\mathbf{w}[n+1] = \mathbf{w}[n] + \frac{\mu_{\mathrm{step}}}{\|\mathbf{x}[n]\|_2^2 + \varepsilon}\, e[n]\,\mathbf{x}[n] \tag{21-12}
$$

Here, $\mathbf{w}[n]$ denotes the adaptive filter weight vector, $\mathbf{x}[n]$ is the far-end reference vector, $d[n]$ is the microphone signal, $e[n]$ is the echo-cancelled near-end speech residual, $\mu_{\mathrm{step}} \in (0, 2)$ is the step size (typically `0.15–0.60`), and $\varepsilon$ prevents divide-by-zero in silence. Testing the real double-talk recording [ch12_aec_echo_bleed.wav](../codes/chapters/ch12/audio/ch12_aec_echo_bleed.wav) (`echo_gain = 0.52`) shows that severing the AEC reference triggers false self-barge-in on **`88.1%`** (`59/67`) of pure-playback frames. Routing playback through a native WebRTC track or binding `MediaStreamAudioDestinationNode` to an unmuted `<audio>` sink drives false self-barge-ins to zero.

![Figure 21-SVG-3: Troubleshooting map for browser AEC reference bypass, Bluetooth HFP narrowband clipping, and multi-turn billing blowup](../figures_en/svg/svg_ch10_browser_aec_pitfalls.svg)

*Figure 21-SVG-3 summarizes three high-frequency production hazards: browser AEC reference bypass, Bluetooth HFP narrowband fricative loss, and uncapped multi-turn audio billing.*

The table below distills **10 production edge-case failures** into an actionable on-call and architecture-review reference:

| Edge Case | Field Symptom | Root Cause and Quantified Impact | Permanent Engineering Fix |
|---|---|---|---|
| **Edge 01 · Mic Dropout** | Mid-call dead silence triggering false hang-up | Bluetooth swap, iOS route change, or USB disconnect yields all-zero uplink frames | Detect sustained zero-variance frames, send `mic_lost`, keep session alive `15 s`, prompt reconnect |
| **Edge 02 · Echo Bleed** | Works on headphones, self-interrupts on speakerphone | Chromium Bug 687574 drops AEC reference (`88.1%` false triggers) or `62.5 ppm` clock drift | Route via native WebRTC track or unmuted `<audio>` sink; freeze NLMS on double-talk + ASRC |
| **Edge 03 · Tool Timeout Stall** | `> 3 s` dead air followed by stale callback crosstalk | Blocking calls or missing generation fence let late replies play after user pivot | Async MCP + `0.35 s` / `2.5 s` fillers + `TaskLedger` `gen += 1` fence + timeout fallback script |
| **Edge 04 · Rapid Multi-Barge-In** | Duplicate speech or scrambled history after 3 quick cut-ins | Missing queue epochs and concurrent TTS history writes race across threads | Atomic `epoch_id` purge across Q3–Q6 in `< 5 ms` + serialized Context Aggregator write lock |
| **Edge 05 · Silence Hallucination** | AC hum or TV causes phantom "Thank you for watching" | Hardware AGC noise pumping saturates acoustic VAD and triggers Whisper hallucinations | Gate upstream with 3-class `mVAD` (FireRedVAD speech/music split) and `FlexDuo Idle` filtering |
| **Edge 06 · Dialect and Digit Entry** | Phone `"F/S"`, `"15/16"`, and booking codes misheard | PSTN G.711 and Bluetooth HFP CVSD `3.4 kHz` brick wall leaves **`0%`** of `4–8 kHz` fricatives | Negotiate wideband G.722/Opus; collect digits via **RFC 4733** out-of-band DTMF with readback |
| **Edge 07 · Jitter and Reordering** | Full signal bars yet `600 ms` freezes then fast-forward bursts | Corporate firewall blocks UDP, silently falling back to **`TURN over TCP`** and TCP RTO HOL | Monitor ICE candidate type and alert on TCP fallback; enforce WebRTC UDP + Opus FEC/DRED + PLC |
| **Edge 08 · Dual-Track State Drift** | Agent claims it read a code, or turns swap roles | Background compaction and KV eviction race ahead of `played_ms` rollback | Enforce 3-step transaction: EOT lock → `played_ms` Commit Barrier → post-barrier compaction |
| **Edge 09 · Irreversible Write Regret** | Caller yells "Wait, stop!" yet refund still commits | Missing confirmation state, idempotency key, grace window, and compensation | `DRAFT → VOICE_CONFIRM → COMMIT` + idempotency key + `500 ms` grace buffer + SAGA rollback |
| **Edge 10 · Long-Call Context Overflow** | Latency doubles and cost jumps `3.5×–8×` past 20 turns | Dynamic timestamps at prompt head break prefix cache, exposing $O(K^2)$ audio re-billing | Pin static prefix + `Session Affinity` routing + three-tier frozen-slot sliding compaction |

To hear **Edge 06** and Figure 21-SVG-3 directly, the table below mounts the **`ch12`** shared-gain HFP/PSTN narrowband degradation bench (`16 kHz` mono, `2.56 s`, locked export gain **`0.883139`**). Please **lower your volume before playback**, anchor your ear on the `16 kHz` wideband reference in row 1, and switch to the narrowband tracks to hear `> 3.4 kHz` fricatives vanish:

| Audio File (`ch12` Shared-Gain Suite) | Bandwidth and Metric (`ch12/audio/MANIFEST.json`) | Narrowband Degradation Listening Focus |
|---|---|---|
| [ch12_clean_16k_wideband.wav](../codes/chapters/ch12/audio/ch12_clean_16k_wideband.wav) | `16 kHz` wideband ref / `4.4–6.8 kHz` fricative share `15.63%` | **Wideband baseline**: Real Mandarin female speech (`RMS = -20.74 dBFS`) with crisp high-band sibilants |
| [ch12_bluetooth_hfp_cvsd_8k.wav](../codes/chapters/ch12/audio/ch12_bluetooth_hfp_cvsd_8k.wav) | HFP 1.5 CVSD (`300–3,400 Hz`) / `0.0%` fricative survival | **Bluetooth hands-free loss**: `SNR = 5.12 dB`; brick-wall cutoff strips sibilants and adds gritty CVSD slope-overload noise |
| [ch12_pstn_g711_mulaw_3k4.wav](../codes/chapters/ch12/audio/ch12_pstn_g711_mulaw_3k4.wav) | PSTN G.711 $\mu$-law (`300–3,400 Hz`) / `0.0%` fricative survival | **PSTN narrowband loss**: `SNR = 4.93 dB`; cleaner quiet segments than CVSD, yet `> 3.4 kHz` fricatives still vanish completely |

---

<a name="sec-21-4"></a>

## 21.4 Six Cloud Voice-Gateway Primitives and a Permanent Algebraic TCO Model

Commercial voice API schemas, active model IDs, and per-minute price sheets shift every quarter. Respecting four-layer half-life isolation so core chapters stay durable, this section **avoids hard-coding transient vendor pricing or short-lived API model strings**. Instead, it distills the **six durable protocol primitives** shared by all cloud bidirectional voice gateways and establishes a **permanent algebraic TCO model** into which you can plug any quarter's live rates. Concrete JSON payloads for OpenAI Realtime GA and Gemini Live live in Layer-2 [HB-04](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-1-4), while live pricing, GPU rentals, and `10 / 100 / 1,000`-stream spreadsheets live in Layer-4 [`ecosystem/pricing-and-tco_EN.md`](../ecosystem/pricing-and-tco_EN.md) and [`ecosystem/sunset-calendar_EN.md`](../ecosystem/sunset-calendar_EN.md).

<a name="sec-21-4-1"></a>

### 21.4.1 Six Durable Primitives of Bidirectional Cloud Voice Gateways

No matter which cloud provider backs the realtime socket, every client gateway drives the exact same **six-primitive state machine**:

| Abstract Primitive | Direction | Core Engineering Responsibility and Invariant | Common Implementation Trap |
|---|---|---|---|
| **1. Session and Endpointing Negotiation** | Bidirectional | Lock sample rate, codec, acoustic VAD vs semantic EOT sensitivity, and barge-in policy | Mismatched output sample rate causes local resampling distortion or pitch shift |
| **2. Bidirectional Continuous Media Stream** | Full-duplex | Push `20 ms` uplink frames continuously; receive incremental audio plus synced transcripts | Treating transcript completion timestamp as audio playout completion (ignoring buffers) |
| **3. Server-Side Barge-In Event** | Downlink control | Emit interruption signal the instant server detects user onset during playout | Relying solely on server events adds half an RTT; pair with local client VAD mute |
| **4. Client `played_ms` Truncation Sync** | Uplink state | Report exact milliseconds heard so server deletes unheard phantom tail from history | **WebRTC tracks media progress natively; WebSocket must explicitly send `cancel + truncate(played_ms)`** |
| **5. In-Flight Async Tool Cancellation** | Bidirectional | Abort pending tool calls or discard stale outputs when caller pivots mid-flight | Network lag lets write calls beat cancel packets; keep idempotency keys and locks backend-side |
| **6. Graceful Session Migration Notice** | Downlink warning | Warn before max connection duration hits, letting client reconnect on a sentence pause | Ignoring notices causes abrupt mid-sentence drops and lost turn state |

<a name="sec-21-4-2"></a>

### 21.4.2 Six-Component Permanent TCO Equation and Four Dimensionless Economic Levers

Teams routinely estimate voice agent costs by multiplying text token prices by word counts, only to see live bills arrive an order of magnitude higher. Whether you deploy a streaming cascade, hosted realtime model, or self-hosted GPU cluster, **all-in per-minute cost $c_{\mathrm{total}}$** is always the sum of six structural terms:

$$
\begin{aligned}
c_{\mathrm{total}}(M) &= c_{\mathrm{ASR}} + c_{\mathrm{Thinker}} + c_{\mathrm{Talker/TTS}} + c_{\mathrm{RTC/TURN}} + c_{\mathrm{HA\_floor}}(M) + c_{\mathrm{MLOps}}(M), \\
M &\approx P_{\mathrm{peak}} \cdot U_{\mathrm{eff}} \cdot 43{,}800
\end{aligned} \tag{21-13}
$$

Here, $c_{\mathrm{ASR}}$, $c_{\mathrm{Thinker}}$, $c_{\mathrm{Talker/TTS}}$ (scaled by interruption waste $1 + \eta_{\mathrm{waste}}$), and $c_{\mathrm{RTC/TURN}}$ denote per-minute marginal costs for recognition, reasoning, synthesis, and RTC/SIP transport. The fixed terms $c_{\mathrm{HA\_floor}}(M)$ and $c_{\mathrm{MLOps}}(M)$ amortize multi-zone high-availability hardware floors and dedicated MLOps staffing over monthly volume $M$. Finally, $P_{\mathrm{peak}}$ is peak evening concurrency, $U_{\mathrm{eff}}$ is diurnal tidal utilization, and `43,800` is mean minutes per calendar month (`365 × 24 × 60 / 12`).

Equation `(21-13)` exposes four timeless economic laws:

1. **Diurnal Tidal Utilization Trap ($U_{\mathrm{eff}} \approx 30\%\text{–}35\%$)**: Contact-center traffic swings `3:1–5:1` between daytime peaks and overnight lulls, leaving hot-standby GPUs idle at night. Sizing self-hosted per-minute cost at `100%` utilization understates true cost by roughly **`3×`**.
2. **Multi-Turn $O(K^2)$ Audio Prefix Compounding and Cache Miss Rate $\xi$**: Under token-billed realtime APIs or uncached self-hosting, each turn adds $\Delta_{\mathrm{hist}} = \delta_{\mathrm{in}} + \delta_{\mathrm{out}}$ audio tokens to history. Over $K$ turns, repeated history replay grows quadratically:
   $$
   C_{\mathrm{audio}}(K;\,\xi) = \frac{1}{10^6}\!\left[ K\bigl(\delta_{\mathrm{in}} p_{\mathrm{in}} + \delta_{\mathrm{out}} p_{\mathrm{out}}\bigr) + \frac{K(K-1)}{2}\,\Delta_{\mathrm{hist}}\,\Bigl((1-\xi)p_{\mathrm{cac}} + \xi\, p_{\mathrm{in}}\Bigr) \right] \tag{21-14}
   $$
   Here, $K$ denotes total turns, $\delta_{\mathrm{in}}$ and $\delta_{\mathrm{out}}$ are new input and output audio tokens per turn, $p_{\mathrm{in}}$, $p_{\mathrm{cac}}$, and $p_{\mathrm{out}}$ represent per-million-token prices for uncached input, cached input, and output, and $\xi \in [0, 1]$ is the prefix-cache miss rate (`0` for full hit, `1` for full bust). Placing a live timestamp at the start of the system prompt flips $\xi: 0 \to 1$, spiking a 10-turn call **`3.5×`** and a 25-turn call nearly **`8×`**.
3. **Sliding-Window Capping Flattens Quadratic Slope**: Pairing the §21.3.2 `Commit Barrier` with transcript down-conversion once history hits ceiling $W_{\mathrm{trig}}$ (at turn $K_c = \lfloor(W_{\mathrm{trig}} - P_0) / \Delta_{\mathrm{hist}}\rfloor + 1$) bounds cumulative replayed tokens linearly (cutting 40-turn total cost by roughly `32%`):
   $$
   I_{\mathrm{hist}}^{\mathrm{comp}}(K) \le \frac{K_c(K_c - 1)}{2}\,\Delta_{\mathrm{hist}} + (K - K_c)\,(W_{\mathrm{trig}} - P_0), \qquad K > K_c \tag{21-15}
   $$
   Here, $I_{\mathrm{hist}}^{\mathrm{comp}}(K)$ denotes the capped cumulative history-token upper bound, $P_0$ is static system-prompt length, and $K_c$ is the first turn triggering compaction.
4. **Self-Hosted GPU Bandwidth Wall, Structural Loss Floor, and Breakeven Volume $M^*$**: Let $C_{\mathrm{GPU}}$ be hourly GPU cost, $K_{\max}(\mathrm{SLA})$ per-GPU live concurrency under SLA, $N_{\mathrm{HA}}$ minimum high-availability GPU count (monthly hardware floor $H_{\mathrm{HA}} = 730 N_{\mathrm{HA}} C_{\mathrm{GPU}}$), $F_{\mathrm{ops}}$ monthly MLOps overhead, and $c_{\mathrm{comp}} = C_{\mathrm{GPU}} / \bigl(60 K_{\max}(\mathrm{SLA}) U_{\mathrm{eff}}\bigr)$ variable compute cost. Compared against cloud API rate $c_{\mathrm{API}}$, self-hosted per-minute cost and breakeven volume $M^*$ satisfy:
   $$
   \begin{aligned}
   c_{\mathrm{self}}(M) &= \max\!\left(c_{\mathrm{comp}},\; \frac{H_{\mathrm{HA}}}{M}\right) + c_{\mathrm{trans}} + \frac{F_{\mathrm{ops}}}{M}, \\
   M^* &= \max\!\left(\frac{F_{\mathrm{ops}}}{c_{\mathrm{API}} - c_{\mathrm{comp}} - c_{\mathrm{trans}}},\; \frac{F_{\mathrm{ops}} + H_{\mathrm{HA}}}{c_{\mathrm{API}} - c_{\mathrm{trans}}}\right), \qquad c_{\mathrm{API}} > c_{\mathrm{comp}} + c_{\mathrm{trans}}
   \end{aligned} \tag{21-16}
   $$
   Here, $c_{\mathrm{trans}}$ denotes transport and TURN relay cost per minute, and $M^*$ represents the monthly call volume where self-hosting breaks even with cloud APIs. Whenever $c_{\mathrm{API}} \le c_{\mathrm{comp}} + c_{\mathrm{trans}}$—such as an unquantized FP16 full-duplex model holding only `4–5` calls per GPU—the denominator turns non-positive ($M^* = +\infty$), creating a **structural loss floor** where scaling volume only deepens losses. Only heterogeneous pool separation (light GPUs for ASR/TTS plus quantized large-VRAM GPUs for Thinker) lifts $K_{\max}(\mathrm{SLA})$ by an order of magnitude so volume beyond $M^*$ unlocks real savings.

![Figure 21-9: Dimensionless billing curve shapes across dialogue turns — uncached O(K²) climb vs high-hit cached near-linear slope vs flat per-second billing](../figures_en/fig52_ch10_quadratic_billing_curves.png)

*Figure 21-9 visualizes how three billing models diverge across turns: cache-busted audio climbs quadratically, high-hit prefix caching with sliding caps flattens the slope, and per-second billing stays turn-invariant. Plug current API rates and GPU rentals into Layer-4 [`ecosystem/pricing-and-tco_EN.md`](../ecosystem/pricing-and-tco_EN.md) or Lab 4 below to compute live `10 / 100 / 1,000`-stream budgets.*

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab04_duplex_latency_bargein.html?embed=1&amp;lang=en" data-sim-title="Lab 4 Interactive Micro-Simulator: Voice Agent Three-Track TCO Calculator and Dual-GPU HA Breakeven">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 4 Voice Agent Latency, Barge-In, and Three-Track TCO Calculator (scroll to Panel 04)
      <span class="sim-embed-sub">Adjust monthly minutes M, turn count K, prefix-cache miss rate ξ, and per-GPU concurrency to inspect O(K²) compounding and self-host breakeven</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en" target="_blank" rel="noopener">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a name="sec-21-5"></a>

## 21.5 `[★★ Advanced Reading]` `< 100 ms` Cross-Session Memory and the Four-Tier Stereo QA Loop

Once single-call orchestration and unit economics are sound, two engineering pillars sustain enterprise retention: **sub-100 ms persistent cross-session memory** and **four-tier automated voice QA that eliminates server-side blind spots**. Empirical findings in *Mind the Gap!* (`arXiv:2502.15919`) confirm that static text evaluations fail to predict live call experience; release gates must combine noisy packet-loss simulation with stereo physical recordings.

![Figure 21-10: Four-tier automated Voice Agent QA pyramid and stereo forensic regression loop](../figures_en/fig121_concept_voice_agent_4tier_qa.png)

*Figure 21-10 organizes voice QA into four tiers: zero-API-cost text and synthetic-audio CI on every commit at the base, adversarial noise and packet-loss simulation in the middle, and edge stereo-clocked physical forensics feeding regression fixtures at the apex.*

For cross-session recall—whether backed by vector stores (Mem0), temporal knowledge graphs (Zep/Graphiti, `arXiv:2501.13956`), or paged hierarchical memory (Letta, `arXiv:2310.08560`)—never wait until the caller finishes speaking to launch a `150+ ms` blocking database lookup. A standard `< 100 ms` pipeline chains four techniques. First, **ringing-time pre-warming** loads caller profiles and open tickets by caller ID before pickup. Second, **edge KV preference slots** fetch speaking rate, language, and preferred greeting in `< 5 ms`. Third, **asynchronous post-turn extraction** mines structured facts after hang-up or between turns off the hot path. Fourth, **partial-ASR speculative prefetch** fires concurrent lookups `450 ms` early on stable partial transcripts so hot-path reads hit local memory in `~1 ms`, shrinking mean memory wait from `155 ms` to **`24 ms`** at `85%` prefetch hit rate.

At the retrieval frontier, transcription-free speech retrieval (`VoiceAgentRAG` `arXiv:2603.02206`, `SpeechRAG` `arXiv:2412.16500`, and `WavRAG` `arXiv:2502.14727`) indexes acoustic semantics directly without a text funnel. Always respect biometric compliance boundaries: extracting speaker embeddings to recognize returning callers invokes GDPR, EU AI Act, and BIPA protections requiring explicit consent, cascaded embedding deletion, and synthetic-voice disclosure (detailed in the Vol.4 safety chapter).

For end-to-end observability, server-side OpenTelemetry traces stop the moment the last audio chunk leaves the backend, remaining completely blind to public-internet jitter, client jitter buffers, and OS audio rendering. Release acceptance must record a single-clock edge stereo forensic track—left channel `Ch0` for uplink caller audio, right channel `Ch1` for downlink rendered playback—and measure true physical latency $L_{\mathrm{V2V}}^{\mathrm{true}}$, server blind-spot gap $\Delta_{\mathrm{blind}} = L_{\mathrm{V2V}}^{\mathrm{true}} - L_{\mathrm{V2V}}^{\mathrm{OTel}}$ (commonly `~110 ms` of hidden buffering), and physical barge-in stop time $T_{\mathrm{barge}}^{\mathrm{true}}$. Score backchannel false-stop rate $\mathrm{FSR}_{\mathrm{bc}}$ separately from true barge-in recall $\mathrm{TPR}_{\mathrm{bi}}$ so teams cannot game "zero false stops" by cranking VAD thresholds sky-high.

---

<a name="sec-21-6"></a>

## 21.6 Unified `28.0 s` Airline Refund-and-Rebooking Stress Test: Four Real-Time Architectures Compared

To ground architectural trade-offs in concrete engineering numbers rather than slogans, let us run one identical **`28.0 s` multi-turn airline stress script** packed with four production hazards through all four mainstream architectures:

- **Act 1 (`0.0–5.0 s` · Speakerphone Echo + Anxious Self-Correction)**: Caller on terminal speakerphone: "Check booking K-7-M... oh sorry, K-7-N-4-2, my flight is delayed—what is the refund fee?" (clearly anxious tone over boarding announcements);
- **Act 2 (`5.0–10.5 s` · `900 ms` Async Query + `8.2 s` Backchannel Hold)**: Fires read-only MCP `query_order("K7N42")` (`900 ms`), speaks a filler, then answers "Refund fee is 200 yuan, but rebooking for tomorrow before 5 p.m. is free"; caller murmurs "uh-huh" (`260 ms`) at `8.2 s`;
- **Act 3 (`10.5–16.0 s` · Mid-Sentence Barge-In + Irreversible Write)**: Hearing only "200 yuan" (`played_ms = 1,100 ms`, missing "rebooking is free"), caller cuts in: "200 is too much, just refund it to my card!" Verbal confirmation triggers `refund_order("K7N42")` (`1,500 ms` downstream);
- **Act 4 (`16.0–28.0 s` · `IN_FLIGHT` Regret Pivot + SAGA Compensation + Audit)**: At `800 ms` into `IN_FLIGHT`, a friend speaks up and the caller shouts: "Wait! Rebooking is free? Do not refund—rebook me for tomorrow!"

| Evaluation Dimension | Option 1 · Modern Streaming Cascade<br>(`AEC3 + ASR + sVAD + LLM + TTS`) | Option 2 · Half-Duplex Native Understanding<br>(`Thinker + Pluggable Streaming TTS`) | Option 3 · End-to-End Full-Duplex<br>(`Moshi / PersonaPlex / MiniCPM-o`) | Option 4 · Brain-Cerebellum Dual-Track<br>(`Gander` Cerebellum ∥ Async Brain) |
|---|---|---|---|---|
| **Act 1: First Audio (P50 / P95) and Self-Correction** | `460 / 680 ms` (5 levers + EagerEOT); ASR recovers `K7N42`, but **text funnel strips anxious prosody and PA noise** | `360 / 560 ms` (drops ASR finalize hop); linear AEC into Thinker **keeps empathy with zero Speech Tax** | `215 / 320 ms` fastest; tightly coupled `Moshi` carries Speech Tax and highest spelling-error risk on `K-7-N-4-2` | Cerebellum responds in `240 / 380 ms` with empathy while forwarding cleaned booking ID to Brain |
| **Act 2: Tool Latency (`900 ms`) and `"uh-huh"` Backchannel** | `xgrammar` FSM `< 0.05 ms/step`, filler at `350 ms`; total `~1.05 s`; sVAD tags `OVERLAP_BC` without stopping | Same pinned `xgrammar` and async MCP (`~1.05 s`); requires Chunked Prefill so return does not stall | `Moshi / PersonaPlex` lack stable native async tool calls (beat stalls); most natural `"uh-huh"` handling (`~98%`) | Brain executes `900 ms` lookup cleanly while Cerebellum handles `"uh-huh"` smoothly and reads result |
| **Act 3: Mid-Sentence Barge-In and `played_ms` Cut** | 6-queue `epoch += 1` stops audio in `190–290 ms`; cuts cleanly at "200 yuan" so next turn flags missed "free rebook" | Shares 6-queue flush and word truncation, plus `< 15 ms` GPU 5-step KV/DeltaNet rollback | `Moshi` yields implicitly via `<PAD>` (`200–280 ms`), lacking explicit word cut and risking micro self-listening drift | Sub-second Cerebellum slice cut + 6-queue stop in `200–280 ms`; `TaskLedger` bumps `gen` against crosstalk |
| **Act 4: Regret Pivot, Error Rate, and SAGA Rollback** | Full `500 ms` grace window + fund mutex + SAGA void-then-rebook; **lowest order error and full literal audit** | Identical deterministic write locks and SAGA compensation, plus prosody-aware calming speech from Thinker | Unsafe to wire directly to irreversible writes (`IN_FLIGHT` regret causes high error); needs external orchestration | Slow Brain owns write locks, idempotency keys, and SAGA rollback while Cerebellum speaks void receipt (**near Option 1 accuracy**) |
| **Relative Cost Multiplier and Compliance Sovereignty** | **Baseline `1.0×`** (cheapest heterogeneous pools, full PCM + text audit, zero data egress) | **`1.3×–1.8×`** (audio prefix uses `3–4×` prefill, capped by frozen slots, full private hosting) | **`2.2×–4.0×`** (`80 ms` persistent frames lock VRAM; per-GPU concurrency is `1/3–1/4` of cascade) | **`1.5×–2.2×`** (light GPU pins Cerebellum + elastic Brain scaling; balances full-duplex UX and auditability) |
| **Final Selection Verdict** | **Top pick for strict-compliance finance/airline desks and dialect/hotword outbound calls** | **Best overall balance when paralinguistic empathy and strict tool control both matter** | **Top pick for companionship and language tutoring with minimal tools and ultra-low latency** | **Next-generation flagship for complex multi-step tickets and long asynchronous workflows** |

> **Where Hosted Realtime APIs Fit (Managed Variant of Option 4)**: Early teams under `< 20` peak concurrent calls validating an MVP in days can connect to a hosted bidirectional Realtime API over WebRTC (`320–550 ms` first audio, zero dual-GPU HA floor). Keep four limits explicit: (1) no private rare-entity hotword tree injection; (2) the `500 ms` grace period and SAGA compensation must still live in your own backend webhooks; (3) WebSocket integrations must explicitly emit `cancel + truncate(played_ms)`; (4) once volume crosses $M^*$ or finance/healthcare residency rules apply, migrate via Eq. `(21-16)` to private Options 1, 2, or 4.

![Figure 21-11: Self-hosted GPU disaggregated batching breakeven curve across monthly call volume and per-GPU concurrency gains](../figures_en/fig53_ch10_selfhost_breakeven_scale.png)

*Figure 21-11 contrasts the unquantized full-duplex structural loss floor against disaggregated batching crossing breakeven $M^*$, providing a quantitative roadmap from hosted APIs to private GPU fleets.*

---

<a name="sec-21-7"></a>

## 21.7 Failure Boundary Summary, Kernel Reproducibility, and Core Exercises

<a name="sec-21-7-1"></a>

### 21.7.1 Quick Reference of Falsifiable Failure Boundaries

| Core Mechanism | One-Sentence Falsifiable Failure Boundary | Engineering Remediation or Fallback |
|---|---|---|
| **Summing Per-Hop Medians for SLA** | An 8-hop cascade summing to `785 ms` hits `996 ms` `P99` and meets `<= 800 ms` only `48.3%` of calls | Simulate with Eqs. `(21-1)`–`(21-2)` and stereo forensics; cut the top 3 hops driving `83.0%` of variance |
| **Uncompiled `xgrammar` FSM** | Lazy first-turn schema compilation injects an `80–200 ms` cold-start latency spike | Precompile and pin Top-K schema bitmasks at startup/handshake for `< 0.05 ms/step` steady state |
| **`TaskLedger` Alone on Writes** | Generation fences drop stale readouts but cannot undo an `IN_FLIGHT` or committed refund | Layer `DRAFT → VOICE_CONFIRM → COMMIT`, idempotency keys, `500 ms` grace buffer, and SAGA |
| **Locking `queue.clear()` Without Epochs** | Concurrent GPU Talker threads push stale frames back into cleared playout buffers | Stamp `pkt.epoch` across Q1–Q6, bump atomically for lock-free drop, and add `5–10 ms` cosine fade |
| **Background Summary Before `played_ms`** | Unheard confirmation codes baked into summaries poison memory irreversibly | Enforce EOT lock → `played_ms` Commit Barrier → post-barrier compaction and eviction |
| **Deploying `TEN` Without `L08` Review** | Non-OSI non-compete and distribution riders expose commercial RTC/edge products to legal risk | Obtain legal clearance upfront or switch to `LiveKit (Apache-2.0)` / `Pipecat (BSD-2-Clause)` |
| **Dynamic Timestamps in System Prefix** | Prefix-hash mismatch flips $\xi = 1$, inflating 10-turn audio billing `3.5×` | Pin static system prefix + `Session Affinity` routing + sliding-window cap (Eq. `21-15`) |
| **Self-Hosting Below Breakeven $M^*$** | Diurnal $U_{\mathrm{eff}} \approx 35\%$ and dual-GPU HA floor make low-volume self-hosting pricier than APIs | Start on hosted APIs; migrate to heterogeneous self-hosted pools past $M^*$ (see [`ecosystem/pricing-and-tco_EN.md`](../ecosystem/pricing-and-tco_EN.md)) |

<a name="sec-21-7-2"></a>

### 21.7.2 Zero-GPU Kernel Reproducibility and Exercise Prompts (E21-01 to E21-08)

> **One-Line CPU Verification (Reproduces This Chapter's `G29` Kernel in Under a Second)**:
>
> ```bash
> .venv/bin/python -c "import json; from codes.kernels import g29_xgrammar_fsm_mask as g; print(json.dumps(g.run_demo(), indent=2, ensure_ascii=False))"
> ```
>
> Running this command reproduces `8/8 (100%)` valid JSON under `+15.0` adversarial logit bias, `5.13%` online CD predicate share, and the 1-millisecond boundary keeping `"down"` at `520 ms` versus trimming it at `519 ms`. Full step-by-step solutions and non-circular assertions live in Vol.7 standalone workbook `ex21`.

<div id="q-e21-01"></div>

1. **`E21-01` (Traffic-Light Tail Probability and Correlation)**: A 6-hop voice agent meets `P95` per hop ($\alpha = 0.05$). Compute the probability of hitting at least one tail hop under independence, and explain how positive covariance across two hops sharing a gateway shifts true tail risk relative to Eq. `(21-1)`.

<div id="q-e21-02"></div>

2. **`E21-02` (Speculative Prefill Trade-Off)**: Given $L_{\mathrm{TTFT}} = 220\ \mathrm{ms}$, $T_{\mathrm{lead}} = 180\ \mathrm{ms}$, and $r_{\mathrm{spec}} = 0.70$, calculate net latency savings and compute multiplier at false-alarm rates $p_{\mathrm{res}} = 0.10$ and $p_{\mathrm{res}} = 0.40$, and explain why write tools must stay disabled during speculation.

<div id="q-e21-03"></div>

3. **`E21-03` (`G29` Dual-Set Bitmasks and Deadlock Protection)**: Inspect [`g29_xgrammar_fsm_mask.py`](../codes/kernels/g29_xgrammar_fsm_mask.py) and explain why `EXPECT_KEY` and `AFTER_VAL` require online CD predicates while `EXPECT_COLON` uses pure offline CI bitmasks; predict how the FSM fails if `min_fields = 5` exceeds the four defined keys.

<div id="q-e21-04"></div>

4. **`E21-04` (`TaskLedger` Generation-Fence Trace)**: A traveler requests Tuesday flights (`gen=1`), pivots to "Wednesday and check weather" (`main` increment plus `fork`), and then yells "cancel rebooking but tell me the weather." Evaluate Eq. `(21-5)` on each callback and note how `status == "cancelled"` affects forked queries.

<div id="q-e21-05"></div>

5. **`E21-05` (`500 ms` Grace Buffer and SAGA State Machine)**: Compute user-perceived latency overhead from Eq. `(21-8)` when a transition filler lasts only `320 ms` under a `500 ms` grace period, and draft a SAGA compensating state-transition table for a "charged-but-unticketed" partial commit.

<div id="q-e21-06"></div>

6. **`E21-06` (6-Queue `epoch_id` Flush and `played_ms` Boundary)**: Identify the sole queue among Q1–Q6 that must never clear its data on barge-in and explain why; hand-compute retained and dropped words on the `g29` 5-word timeline at `played_ms = 770 ms` with $\theta_{\mathrm{cov}} = 0.5$.

<div id="q-e21-07"></div>

7. **`E21-07` ($O(K^2)$ Cache Busting and Structural Loss Floor)**: Using Eq. `(21-14)` with cached input priced at `1/10` of uncached input, $K = 20$, and $\delta_{\mathrm{in}} = \delta_{\mathrm{out}}$, derive the input-cost multiplier when $\xi$ jumps from `0` to `1`; then use Eq. `(21-16)` to derive the minimum per-GPU concurrency below which $M^* = +\infty$.

<div id="q-e21-08"></div>

8. **`E21-08` (28-Second Scenario Selection Review)**: Replace the §21.6 airline script with a medical follow-up outbound call requiring strict HIPAA local hosting, slow elderly dialect speech, high empathy, and no financial writes. Select one architecture from the four options and specify three mandatory launch-acceptance gates.

> **Cross-Chapter Handoff → Chapter 22**: This chapter locked down application-level 6-queue atomic flushing, constrained dual-track decoding, and SAGA compensation—while proving via variance attribution that `83.0%` of voice tail-latency jitter lives inside GPU inference and audio encoders. The next chapter ([Vol.3 Chapter 22](22_streaming-serving-quant-rollback.md)) opens the serving engine hood, building from the Roofline memory wall through `E → P → D` disaggregated serving, kernels `G30`–`G32`, `< 15 ms` DeltaNet snapshot rollback, and four mandatory audio quantization probes.

---

## Further Reading and Primary References

1. **Voice Agent Benchmarks and Dual-Brain Orchestration**: Ray et al. (2026), *$\tau$-Voice: Benchmarking Full-Duplex Voice Agents on Real-World Domains* (`arXiv:2603.13686`); Gander Team (2026), *Multimodal Duplex Interaction Agent* (`arXiv:2609.08977`); NemotronLabs (2026), *VoiceChat* (`arXiv:2609.21967`); *VoiceAgentBench* (`arXiv:2510.07978`); *Audio2Tool* (`arXiv:2604.22821`); *Full-Duplex-Bench v3* (`arXiv:2604.04847`); *Mind the Gap!* (`arXiv:2502.15919`).
2. **Constrained Decoding and Full-Duplex Dialogue Frontiers**: Dong, Y. et al. (2024), *XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models*; Défossez, A. et al. (2024), *Moshi* (`arXiv:2410.00037`); NVIDIA ADLR (2026), *PersonaPlex* (`arXiv:2602.06053`); OpenBMB (2026), *MiniCPM-o 4.5* (`arXiv:2604.27393`); *Self-Listening* (`arXiv:2609.05592`); Lu, J. et al. (2026), *A Survey of Full-Duplex Spoken Dialogue Systems* (`arXiv:2606.19453`).
3. **Orchestration Frameworks, Transport, and Front-End Standards**: LiveKit Agents (`livekit/agents`, Apache-2.0); Pipecat (`pipecat-ai/pipecat`, BSD-2-Clause) & Smart-Turn v3; TEN Framework (`Apache-2.0 + Additional Restrictions [Non-OSI]`); Kyutai Unmute (`arXiv:2509.08753`); IETF RFC 6716 (Opus) & RFC 4733 (DTMF); ITU-T G.711; Chromium Issue 687574 (WebAudio AEC Bypass); DTLN-aec (`arXiv:2010.14337`).
4. **Persistent Memory and Direct Speech Retrieval**: Zep / Graphiti (`arXiv:2501.13956`); MemGPT / Letta (`arXiv:2310.08560`); VoiceAgentRAG (`arXiv:2603.02206`); SpeechRAG (`arXiv:2412.16500`); WavRAG (`arXiv:2502.14727`).
