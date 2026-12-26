# Chapter 9: Full-Duplex Dialogue, Turn-Taking & Natural Interruption

🌐 [简体中文](../chapters/09_full-duplex-dialogue.md) ｜ **English**

Parts I and II built acoustic representations (Chapters 0–3) and single-stream to multi-stream omni backbones (Chapters 4–8). This chapter opens Part III on Real-Time Dialogue & Voice Agent Systems—before Part IV's pretraining and reinforcement learning, with zero RL equation prerequisites—to tackle the hardest barrier in spoken interaction: **enabling a model to listen and speak concurrently like a human on a phone call, handling turn-taking, backchannels, and natural interruption on a 200-millisecond cadence**. The five-state FSM and turn-taking quantities established here directly support playback rollback in [Chapter 10](10_voice-agent-engineering.md) and later become the optimization targets for [Chapter 13 §13.3.1 DuplexPO](13_audio-reinforcement-learning.md#sec-13-3-1).

Start with an everyday contrast to build intuition: **a walkie-talkie (half-duplex) vs. a phone call (full-duplex)**.

- **Walkie-talkie half-duplex cascade (typical end-to-end dead air `1,150 ms`)**: After the user stops speaking, the system waits out a fixed silence timeout, then serially transcribes, reasons, synthesizes, and plays audio. Pause half a second mid-sentence to search for a word and the system cuts in; murmur "mm-hmm" during playback and it misreads the cue as a barge-in and stalls.
- **Phone-grade native full-duplex (`~200–320 ms` real-time dual-stream latency)**: Both speakers share one continuous timeline. While the user talks, the listener is already rehearsing a response; during mid-clause pauses it waits quietly; when the user cuts in with "Wait, make it tomorrow," it yields within `200 ms` and pivots cleanly to the new intent.

Treating spoken dialogue as turn-based text chat wrapped in a speech shell is the root cause of walkie-talkie stiffness. Before reading further, open the zero-install interactive sandbox **[Lab 4: Full-Duplex Five-State FSM & Latency Lab](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en)**, toggle between the `1,150 ms` cascade and `320 ms` full-duplex presets, and click the "Immediate Barge-In / Backchannel" button to hear the gap firsthand.

> **Prerequisites & Dual-Track Reading Guide**: This chapter sits at **Gate 2b** and assumes familiarity with Chapter 3 neural codecs (such as Mimi `12.5 Hz` codebooks) and Chapter 6 multi-stream autoregressive backbones, with zero dependency on Chapters 11–13 equations. Simply follow the linear sequence `Ch09 → Ch10 → Ch11 → Ch12 → Ch13 → Ch14`.
>
> - **Core First Pass**: `§9.1–§9.3.2`, `§9.3.4–§9.3.5`, `§9.5` (human turn-taking dynamics, L0–L3 hierarchy, five-state FSM, acoustic VAD vs. semantic EOT, plus Moshi, PersonaPlex-7B, MiniCPM-o 4.5, and five open-source paradigms).
> - **Second-Pass Advanced**: `§9.3.3 [★★]`, `§9.4 [★★]` (PersonaPlex KV pinning and `440 Hz` sentinel anatomy, CTMC hazard rates, and 256-state VAP, folded into on-demand drawers).
>
> Pure-NumPy kernels live in [`duplex_state_machine.py`](../codes/chapters/ch11/core/duplex_state_machine.py) and [`vad_eot_hangover.py`](../codes/chapters/ch11/core/vad_eot_hangover.py); all 18 exercises run via [`chapter11_experiments.py`](../codes/chapters/ch11/chapter11_experiments.py), paired with 10 deterministic stereo demos in [`generate_ch11_audio.py`](../codes/chapters/ch11/examples/generate_ch11_audio.py), 2 real human speech clips (LibriVox, PDM 1.0), [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en), [`HB-04`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md), [`HB-07`](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md), and offline stereo verification in [`replay-duplex.md`](../docs/replay-duplex.md#english).

> **Minimal Operational Metric Box #4 (Learn four rules of call etiquette first, then map them to benchmark acronyms; full protocols in [Chapter 15](15_evaluation-benchmarks-selection.md))**
>
> 1. **"I paused to think—don't cut in" $\to$ Pause Takeover Rate $\mathrm{Pause\ TOR}\ (\downarrow)$**: Fraction of mid-utterance hesitation pauses where the system falsely assumes completion and seizes the floor—lower means better restraint, commonly split across synthetic pauses and CANDOR human calls.
> 2. **"I murmured 'mm-hmm'—don't stall" $\to$ Backchannel Metrics**: $\mathrm{BC\ TOR}\ (\downarrow)$ measures how often user affirmations are misclassified as interruptions; $\mathrm{BC\ JSD}\ (\downarrow)$ measures Jensen–Shannon divergence against human backchannel timing; FDB v1.5 $\mathrm{BC\ Resumption}\ (\uparrow)$ tracks smooth continuation across backchannels.
> 3. **"I just finished—pick up crisply" $\to$ Smooth Turn-Taking Metrics**: $\mathrm{Smooth\ Turn\ TOR}\ (\uparrow)$ measures successful handoffs after genuine turn completion; **turn-switch latency** $\Delta_{\mathrm{turn}}\ (\downarrow)$ measures wait time from the user's final phoneme to the system's first audible phoneme.
> 4. **"I cut in to change plans—yield immediately" $\to$ Interruption Management Metrics**: $\mathrm{Interruption\ TOR}\ (\uparrow)$ measures decisive yielding on true barge-ins; $\Delta_{\mathrm{int}}\ (\downarrow)$ tracks time to answer the new intent after yielding; **semantic coherence** ($0$–$5$, $\uparrow$) scores post-interruption relevance.
> 5. **Evaluation boundary**: *Mind the Gap!* (`arXiv:2502.15919`) found that 20 static benchmarks had limited predictive power for interactive speech preferences, and did not evaluate how synthetic speech MOS relates to call satisfaction. Evaluating full-duplex handoffs requires synchronized dual-channel clocks and exact event timestamps.

### Chapter Highlights Quick Index

| Chapter Highlight | Equations | Figures | Exercises |
|---|---|---|---|
| Conversational turn dynamics (TCU/TRP), 5-state FSM & overlap classes ([§9.1](#sec-9-1)) | Eq. (9-1) – Eq. (9-5) | Fig. 45, Fig. 116, Fig. 46, Fig. 118 | [`E09-01`](#e09-01), [`E09-05`](#e09-05), [`E09-06`](#e09-06) |
| Acoustic VAD Schmitt hysteresis, adaptive EOT & echo/rollback ([§9.2](#sec-9-2)) | Eq. (9-6) – Eq. (9-10) | Fig. 159, Fig. 47, Fig. 150 | [`E09-02`](#e09-02) – [`E09-04`](#e09-04), [`E09-07`](#e09-07), [`E09-08`](#e09-08) |
| Moshi, PersonaPlex, MiniCPM-o 4.5 & five open-source timing paradigms ([§9.3](#sec-9-3)) | Eq. (9-11) – Eq. (9-21) | Fig. 48, Fig. 117, Fig. 9-SVG-1 | [`E09-09`](#e09-09) – [`E09-15`](#e09-15) |
| CTMC hazard rates, 256-state VAP, FDB frontier & licensing ([§9.4–§9.5](#sec-9-4)) | Eq. (9-22) – Eq. (9-25) | Fig. 49, Fig. 9-SVG-2 | [`E09-16`](#e09-16) – [`E09-18`](#e09-18) |

### Core Symbol Quick Reference

| Symbol | Meaning & Engineering Role | Unit / Domain |
|---|---|---|
| $\Delta_{\mathrm{TRP}},\ T_{\mathrm{plan}},\ T_{\mathrm{lead}}$ | Human modal inter-turn gap, cognitive planning time, anticipatory lead time | $\mathrm{ms}$; typical $200 / 600 / 400\ \mathrm{ms}$ |
| $s_t,\ v^{(\mathrm{usr})}_t,\ r^{(\mathrm{sys})}_t$ | Five-state FSM state, binary user speech flag, remaining system playback frames | One of 5 states; $\{0,1\}$; non-negative integer frames |
| $c^{\mathrm{wait}}_t,\ c^{\mathrm{ov}}_t,\ c^{\mathrm{int}}_t$ | Hesitation wait, total overlap, consecutive high-intent interruption counters | Non-negative integer frames; caps $K_{\mathrm{wait}}, K_{\mathrm{bc}}, K_{\mathrm{int}}$ |
| $S_{\mathrm{barge}},\ D_{\mathrm{ov}},\ g_{\mathrm{onset}}$ | Composite barge-in score, overlap duration, onset energy slope | $[0,1]$; $\mathrm{ms}$; $\mathrm{dB}/100\mathrm{ms}$ |
| $\Delta_{\mathrm{hang}},\ N_{\mathrm{hang}},\ H_{\mathrm{ms}}$ | Hangover latency tax, hangover hold frames, VAD frame hop duration | $\mathrm{ms}$; non-negative integer; $\mathrm{ms}$ |
| $p_{\mathrm{eot}},\ \tau_{\mathrm{end}},\ \gamma$ | Composite end-of-turn probability, adaptive silence window, curvature exponent | $[0,1]$; $[\tau_{\min}, \tau_{\max}]\ \mathrm{ms}$; $\gamma > 0$ |
| $f_r,\ \Delta_a,\ W_t,\ \tilde{c}^{(s)}_{t,q}$ | Codec frame rate, acoustic codebook delay, inner monologue text, delayed dual tokens | `12.5 Hz`; $\{1,2\}$; discrete token / codebook ID |
| $\mathbf{I}_k,\ \mathbf{O}_k,\ g_k$ | 1 Hz TDM audiovisual packet, output block, proactive gating token | `76` perception tokens; `{"<SPEAK>","<LISTEN>"}` |
| $L_a,\ T_c,\ \mathrm{RTT}_{\max}$ | SyncLLM lookahead chunks, synchronous chunk length, max glitch-free RTT | Positive integer; `160–240 ms`; $\mathrm{ms}$ |

---

<a name="sec-9-1"></a>

## 9.1 Human Turn-Taking Dynamics & the Full-Duplex Architecture Hierarchy

Shrinking standalone ASR, LLM, and TTS latencies does not automatically yield natural conversation. Designing a capable full-duplex speech system starts by understanding how humans negotiate 200-millisecond handoffs with minimal dead air and rare collisions.

<a name="sec-9-1-1"></a>

### 9.1.1 Human TRP Turn-Taking Laws & the 200 ms Cognitive Paradox

In **Conversation Analysis (CA)**, Sacks, Schegloff, and Jefferson (1974) showed that human dialogue has no central token-ring scheduler. Instead, speakers locally coordinate a stream of **Turn-Constructional Units (TCUs)** in real time, and each potential completion point forms a **Transition-Relevance Place (TRP)** where the conversational floor may legitimately change hands.

One booking call illustrates the difference between a non-TRP and a TRP:

> User: "I'd like to move tomorrow's flight to Shanghai to..." [pause `450 ms`, open syntax $\to$ **non-TRP**] "...um, ten in the morning." [complete syntax + falling terminal pitch $\to$ **`TCU` end = `TRP`**]

Listeners never infer TRPs from raw silence duration alone. They fuse three parallel cue streams: **syntactic completeness** (in "move tomorrow's flight to...", the missing object blocks a `500 ms` pause from being a TRP), **prosodic cues**—declarative terminal fall, final-syllable lengthening, and slight `creaky voice` from relaxed vocal folds, versus flat sustained pitch during mid-clause thinking—and **pragmatic completeness** (whether the underlying question or request is clear in context).

Stivers et al. (2009, *PNAS*) measured spontaneous turn transitions across 10 languages worldwide and found that **modal inter-turn offsets**—the mode, meaning the most frequent value at the distribution's highest peak—**cluster tightly around $200\ \mathrm{ms}$**. To the left of $0\ \mathrm{ms}$, another $10\%$–$15\%$ of handoffs exhibit zero-gap latches or **negative offsets**, where the listener starts speaking just before the prior speaker's final syllable lands, creating a brief overlap logged as negative milliseconds. This yields Levinson's (2016) **200 ms cognitive paradox**: internal language planning alone takes roughly `600 ms`, and adding the `~50 ms` vocal-fold and articulatory launch margin brings the full physiological launch window to `600–650 ms`. Waiting for complete silence before thinking would force gaps far above `200 ms`, so listeners must formulate their replies in parallel while the speaker is still finishing:

$$\Delta_{\mathrm{reactive}} \ge T_{\mathrm{plan}} + T_{\mathrm{init}} \approx 600\ \mathrm{ms} \gg \Delta_{\mathrm{TRP}} \approx 200\ \mathrm{ms} \tag{9-1}$$

> **Symbol Glossary**: $\Delta_{\mathrm{reactive}}$ is the reactive response gap if planning starts only after complete silence; $T_{\mathrm{plan}}$ is internal cognitive language planning time (`~600 ms`); $T_{\mathrm{init}}$ is articulatory launch margin (`0 ms` in the simplified `600 ms` bound, `~50 ms` in the empirical `650 ms` physiological budget); $\Delta_{\mathrm{TRP}}$ is the cross-linguistic human modal turn-transition gap (`~200 ms`).

Eq. (9-1) yields the anticipatory lead time $T_{\mathrm{lead}}$ by which a listener must begin concurrent reply formulation before the speaker stops:

$$T_{\mathrm{lead}} = T_{\mathrm{plan}} + T_{\mathrm{init}} - \Delta_{\mathrm{TRP}} \tag{9-2}$$

| Symbol | Role | Plain Explanation | Dimension, Unit & Domain |
|---|---|---|---|
| $\Delta_{\mathrm{reactive}}$ | Target | Reactive handoff gap when planning waits for full silence | Scalar, $\mathrm{ms}$, lower bound $\approx 600$–$650\ \mathrm{ms}$ |
| $T_{\mathrm{plan}}$ | Physical | Internal cognitive time for comprehension, lexical retrieval, and phonology | Scalar, $\mathrm{ms}$, human typical $\approx 600\ \mathrm{ms}$ |
| $T_{\mathrm{init}}$ | Physical | Vocal-fold initiation and articulatory launch margin | Non-negative scalar, $\mathrm{ms}$, simplified $0$, empirical $\approx 50\ \mathrm{ms}$ |
| $\Delta_{\mathrm{TRP}}$ | Target | Cross-linguistic modal gap for human turn handoffs | Scalar, $\mathrm{ms}$, typical $\approx 200\ \mathrm{ms}$ |
| $T_{\mathrm{lead}}$ | Result | Anticipatory pre-planning head start before speaker offset | Scalar, $\mathrm{ms}$, $T_{\mathrm{lead}} > 0$ implies concurrent overlap |

The two-row table below compares both physiological conventions in Eq. (9-2). Zero-GPU experiment `E09-01` reproduces this mixture over $N = 2{,}000$ cross-linguistic turns: mode `212.5 ms`, median `190.5 ms`, `77.0%` inside `0–400 ms`, and `12.95%` in negative-offset early overlap:

| Budget Convention | Total Launch Time $T_{\mathrm{plan}} + T_{\mathrm{init}}$ | Anticipatory Lead $T_{\mathrm{lead}}$ ($\Delta_{\mathrm{TRP}}=200\ \mathrm{ms}$) | Share of Cognitive Planning $T_{\mathrm{plan}}$ |
|---|---|---|---|
| **Simplified ($T_{\mathrm{init}}=0\ \mathrm{ms}$)** | `600 + 0 = 600 ms` | `600 - 200 =` **`400 ms`** | **`66.67%`** (`66.67%` of total) |
| **Physiological ($T_{\mathrm{init}}=50\ \mathrm{ms}$)** | `600 + 50 = 650 ms` | `650 - 200 =` **`450 ms`** | **`75.00%`** (`69.23%` of total) |

> **Failure Boundary**: When a user asks a high-complexity ad-hoc calculation or stops abruptly mid-emotion, $T_{\mathrm{plan}}$ climbs well past `600 ms`. Even humans handle this by holding the floor with fillers ("um... let me think") rather than forcing a rigid silent deadline.

![Figure 45 Cross-linguistic human turn-transition gap (TRP) distribution and the 600 ms anticipatory planning cognitive paradox](../figures_en/fig45_ch09_trp_human_gap_hist.png)

**How to read Figure 45 in three steps**:

1. **Inspect panel `(a)`'s histogram and four vertical markers**: Human gaps peak near `190 ms` (solid blue), `0–400 ms` covers `77.0%` of turns, and `13.0%` sit in the green early-overlap zone. `L2 Native Dual (265 ms)` tracks the human mode closely, `L1 Sidecar (520 ms)` drifts outside the peak, and `L0 Cascade (1050 ms)` lands completely past the tail.
2. **Use $t = 0$ (user offset) in panel `(b)` as the dividing line**: Humans and `L2 PersonaPlex experimental` hide pre-planning or dual-stream synchronization in $t < 0$, exposing only `+200 ms` or `+70 ms` after offset. By contrast, `L1 Freeze-Omni` (`520 ms`) and `L0 External VAD` (`1080 ms`) begin processing only after $t > 0$.
3. **Watch the `1000 ms` drop-call doubt line on the far right**: Once silence passes `1 s`, callers instinctively ask "Hello? Are you still there?", colliding with the delayed system reply. Face-to-face dialogue further couples gaze and head nods—modeled in Meta's **Seamless Interaction** (`arXiv:2506.22554`, over `4,000` hours of dyadic audiovisual capture; visual extensions continue in [Chapter 19](19_embodied-av-avatars-gui-agents.md)).

<a name="sec-9-1-2"></a>

### 9.1.2 Four Evolution Stages & the Lu et al. L0–L3 Full-Duplex Hierarchy

Between 2020 and 2026, spoken interfaces progressed through four regimes: **Half-Duplex Push-to-Talk (PTT)** (zero false interrupts, high friction) $\to$ **Silence-Endpoint Half-Duplex VAD** (mic muted during playback, fixed `500–1,000 ms` timers trapped between cut-ins and dead air) $\to$ **Barge-In Streaming** (asymmetric playback monitoring cutting V2V to `350–800 ms`, still weak on backchannels) $\to$ **Native Full-Duplex** (shared bidirectional clock supporting overlap and `<300 ms` handoffs).

Industry teams often blur interruptible cascades and native dual-stream networks under one label. Lu et al. (2026, `arXiv:2606.19453`, EMNLP 2026 Main) resolved this with a formal three-dimensional taxonomy:

- **Dimension 1 — L0–L3 Architectural Hierarchy (which stack layer owns turn control)**:
   - **L0 (External Engineering Control)**: The language model stays half-duplex; external VAD, EOT, AEC, and queue flushes synthesize interaction (such as LiveKit / Pipecat cascades). Observability and guardrails are strong, at the price of multi-hop latency and lost paralinguistics.
   - **L1 (Dedicated State Prediction)**: **Freeze-Omni** (`2411.00774`) attaches a classifier head to frozen backbone hidden states; **FlexDuo** (`2502.13472`) predicts external actions from dialogue history and sliding audio windows while filtering upstream audio.
   - **L2 (Token/Chunk-Level Synchronous Dual-Stream)**: User audio $\mathbf{c}^{(\mathrm{usr})}_t$ and system outputs $(\mathbf{c}^{(\mathrm{sys})}_t, W_t)$ advance side-by-side on one clock $t$. Examples include `12.5 Hz` **Moshi / PersonaPlex-7B**, `1 Hz` TDM **MiniCPM-o 4.5**, and codec-free block-streaming **SALMONN-omni** (`2505.17060`, placed in `L2` by the survey).
   - **L3 (Continuous Shared Dialogue Latent State)**: Picture both speakers **sharing one continuously updated blackboard**—instead of trading discrete tokens tick by tick like L2, both parties' acoustics and evolving intents co-evolve inside one continuous shared latent space. As of `2026-12-25`, no published system yet occupies `L3`.
- **Dimension 2 — Three-Dimensional Interaction Label Table ($T \times I \times R$)**: Classifies live call events by Timing ($T$), Intent ($I$), and System Response ($R$) instead of a crude binary interrupt flag:

| Everyday Call Event | Timing Tag $T$ | Intent Tag $I$ | System Response Tag $R$ |
|---|---|---|---|
| Quiet "mm-hmm / yeah" while agent speaks | `overlap` | `backchannel` | `keep_speaking` (flow nonstop) |
| Urgent "Wait, make it tomorrow" mid-reply | `overlap` | `barge_in` | `yield_and_rollback` (stop & truncate) |
| Mid-clause pause searching for words | `gap` | `hesitation` | `hold_wait` (stay quiet & wait) |

- **Dimension 3 — Five-State Decision FSM**: Replaces brittle two-state switching with **`IDLE`**, **`LISTEN`**, **`WAIT`**, **`SPEAK`**, and **`DUAL`**.

![Figure 116 Full-duplex L0–L3 control pushdown spectrum and five-state interaction FSM including WAIT to LISTEN fallback](../figures_en/fig116_concept_l0_l3_duplex_levels.png)

**How to read Figure 116 in three steps**:

1. **Scan panel `(a)` for control pushdown**: Moving left to right shifts control from `L0 Cascade` (`550–1200 ms`) to `L1 Sidecar` (`300–500 ms`), `L2 Dual-Sync` (`80 ms` lockstep or `1 Hz` TDM), and `L3 Cont. Lat.`. Leftward brings transparency and easy guardrails; rightward brings lower latency and intact prosody.
2. **Trace panel `(b)` along `①→②→③→④`**: `① VAD Onset` moves `IDLE` to `LISTEN`; `② Brief Pause` enters the `WAIT` hesitation buffer, returning cleanly along dashed blue **`WAIT → LISTEN`** with zero cut-in if the user resumes; confirmed `③ EOT Closure` transitions to `SPEAK`.
3. **Check `④ User Barge-in` into `DUAL` arbitration at the bottom**: A short backchannel ("mm-hmm") loops along the green arc back to `SPEAK` nonstop; sustained cut-in ($\ge 2$ frames) takes the red arrow straight to `LISTEN` with queue flush and rollback.

<a name="sec-9-1-3"></a>

### 9.1.3 Five-State FSM Transitions & Four Overlap Classes

Why expand `LISTEN / SPEAK` into five states? A two-state machine breaks on two daily events: when a caller pauses mid-clause to think, silence forces a gamble between cutting in and stalling; when a caller murmurs "mm-hmm" during playback, raw microphone energy halts the agent immediately. Use this plain-English 5-room metaphor table to map every state at a glance:

| State | Room Metaphor | Who Is Speaking | What the System Does |
|---|---|---|---|
| **`IDLE`** | Empty room | Neither party | Stands by silently; enters `LISTEN` the moment user speech begins |
| **`LISTEN`** | Focused listening room | User only | Captures and understands the caller without interrupting |
| **`WAIT`** | Quiet holding room | Neither (brief pause) | Waits out hesitation: returns to `LISTEN` if user resumes, or enters `SPEAK` on EOT |
| **`SPEAK`** | Normal speaking room | System only | Streams reply audio while counting down remaining frames $r^{(\mathrm{sys})}_t$ |
| **`DUAL`** | Parallel observation room | Both at once | Keeps speaking while judging overlap: returns to `SPEAK` on "mm-hmm", yields to `LISTEN` on barge-in |

Moving safely between these five rooms relies on three per-frame counters that filter out single-frame glitches:

1. **Hesitation wait counter $c^{\mathrm{wait}}_t$**: In `LISTEN` or `WAIT`, each silent frame ($v^{(\mathrm{usr})}_t = 0$) increments $c^{\mathrm{wait}}_t$ by `1`; it resets to `0` as soon as the user resumes speaking or the system enters `SPEAK`.
2. **Total overlap counter $c^{\mathrm{ov}}_t$ (timeout cap accumulator)**: In `SPEAK` or `DUAL`, every frame where user voice is active ($v^{(\mathrm{usr})}_t = 1$) increments $c^{\mathrm{ov}}_t$ by `1`, resetting to `0` only when user speech stops.
3. **Consecutive high-intent counter $c^{\mathrm{int}}_t$ (noise-filtering streak)**: During overlap, $c^{\mathrm{int}}_t$ increments by `1` only when interruption intent hits threshold ($p^{\mathrm{int}}_t \ge \theta_{\mathrm{int}}$), and resets immediately to `0` on any single frame below threshold.

Together, $c^{\mathrm{int}}_t$ and $c^{\mathrm{ov}}_t$ form a **dual-counter safety lock**. Requiring $K_{\mathrm{int}} = 2$ consecutive high-intent frames prevents a one-frame acoustic glitch from aborting playback, while the cumulative cap $c^{\mathrm{ov}}_t > K_{\mathrm{bc}} = 6$ frames (`480 ms`, past typical backchannel length) guarantees the system still yields even if the intent classifier misses a sustained human cut-in.

From `IDLE`, active user speech $v^{(\mathrm{usr})}_t = 1$ enters `LISTEN`, otherwise staying `IDLE`. In `LISTEN` or `WAIT`, the transition rule is:

$$
s_{t} = \begin{cases}
\mathrm{LISTEN}, & s_{t-1}\in\{\mathrm{LISTEN},\mathrm{WAIT}\},\ v^{(\mathrm{usr})}_t = 1, \\
\mathrm{SPEAK}, & s_{t-1}\in\{\mathrm{LISTEN},\mathrm{WAIT}\},\ v^{(\mathrm{usr})}_t = 0,\ \big(p_{\mathrm{eot},t} \ge \theta_{\mathrm{eot}} \lor c^{\mathrm{wait}}_t \ge K_{\mathrm{wait}}\big), \\
\mathrm{WAIT}, & s_{t-1}\in\{\mathrm{LISTEN},\mathrm{WAIT}\},\ v^{(\mathrm{usr})}_t = 0,\ p_{\mathrm{eot},t} < \theta_{\mathrm{eot}},\ c^{\mathrm{wait}}_t < K_{\mathrm{wait}}.
\end{cases} \tag{9-3}
$$

> **Symbol Glossary**: $s_t$ is the five-state FSM value at frame $t$; $v^{(\mathrm{usr})}_t = \mathbb{I}[p^{(\mathrm{usr})}_t \ge \theta_{\mathrm{vad}}]$ is the binary user voice indicator; $p_{\mathrm{eot},t}$ and $\theta_{\mathrm{eot}}$ are semantic EOT probability and commit threshold; $c^{\mathrm{wait}}_t$ and $K_{\mathrm{wait}}$ are consecutive silence steps and wait cap.

From `SPEAK` or `DUAL`, $c^{\mathrm{ov}}_t$ and $c^{\mathrm{int}}_t$ update by the rules above; without an abort, remaining playback frames decrement via $r^{(\mathrm{sys})}_t = \max(0, r^{(\mathrm{sys})}_{t-1} - 1)$ under the transition rule:

$$
s_{t} = \begin{cases}
\mathrm{LISTEN}\ (\text{flush + rollback}), & v^{(\mathrm{usr})}_t = 1,\ \big(c^{\mathrm{int}}_t \ge K_{\mathrm{int}} \lor c^{\mathrm{ov}}_t > K_{\mathrm{bc}}\big), \\
\mathrm{DUAL}\ (\text{keep speaking}), & v^{(\mathrm{usr})}_t = 1,\ c^{\mathrm{int}}_t < K_{\mathrm{int}},\ c^{\mathrm{ov}}_t \le K_{\mathrm{bc}},\ r^{(\mathrm{sys})}_t > 0, \\
\mathrm{LISTEN}\ (\text{speak ended}), & v^{(\mathrm{usr})}_t = 1,\ c^{\mathrm{int}}_t < K_{\mathrm{int}},\ c^{\mathrm{ov}}_t \le K_{\mathrm{bc}},\ r^{(\mathrm{sys})}_t = 0, \\
\mathrm{SPEAK}\ (\text{BC-through}), & v^{(\mathrm{usr})}_t = 0,\ r^{(\mathrm{sys})}_t > 0, \\
\mathrm{IDLE}, & v^{(\mathrm{usr})}_t = 0,\ r^{(\mathrm{sys})}_t = 0.
\end{cases} \tag{9-4}
$$

| Symbol | Role | Plain Explanation | Dimension, Unit & Domain |
|---|---|---|---|
| $s_t,\ v^{(\mathrm{usr})}_t$ | State/Input | Current dialogue state and binary user speech activity flag | $s_t\in\{\mathrm{IDLE,LISTEN,WAIT,SPEAK,DUAL}\}$; $v^{(\mathrm{usr})}_t\in\{0,1\}$ |
| $p^{(\mathrm{usr})}_t,\ \theta_{\mathrm{vad}},\ \mathbb{I}[\cdot]$ | Input/Gate | User speech probability, VAD threshold, and indicator function | $p^{(\mathrm{usr})}_t\in[0,1]$; $\theta_{\mathrm{vad}}\in(0,1)$ (`0.50`); $\mathbb{I}[\cdot]\in\{0,1\}$ with $v^{(\mathrm{usr})}_t=\mathbb{I}[p^{(\mathrm{usr})}_t\ge\theta_{\mathrm{vad}}]$ |
| $p_{\mathrm{eot},t},\ p^{\mathrm{int}}_t$ | Input | Per-step end-of-turn probability and barge-in intent score | Scalar $\in[0,1]$; thresholds $\theta_{\mathrm{eot}}=0.65,\ \theta_{\mathrm{int}}=0.60$ |
| $c^{\mathrm{wait}}_t,\ c^{\mathrm{ov}}_t,\ c^{\mathrm{int}}_t$ | State | Hesitation wait, total overlap, and consecutive high-intent counters | Non-negative integer frames; caps $K_{\mathrm{wait}}=8,\ K_{\mathrm{bc}}=6,\ K_{\mathrm{int}}=2$ |
| $r^{(\mathrm{sys})}_t$ | State | Remaining queued system playback frames | Non-negative integer frames (`80 ms`/frame), zeroed on barge-in |

> **30-Second Sanity Check**: Set $f_r = 12.5\ \mathrm{Hz}$ (`80 ms`/frame), $\theta_{\mathrm{vad}}=0.50,\ \theta_{\mathrm{eot}}=0.65,\ \theta_{\mathrm{int}}=0.60$, and $K_{\mathrm{int}}=2,\ K_{\mathrm{bc}}=6,\ K_{\mathrm{wait}}=8$ on `E09-05`'s 22-frame (`1.76 s`) trace:
>
> - $t \in [5,8]$ (`320 ms` hesitation, $p_{\mathrm{eot}}=0.20$): $c^{\mathrm{wait}}$ climbs to `4 < 8`, holding `WAIT` with **`0` false cut-ins** before returning cleanly to `LISTEN` at $t=9$ (the 2-state baseline cuts in for `2` frames at $t=7$).
> - $t=11$ ($p_{\mathrm{eot}}=0.88 \ge 0.65$): enters `SPEAK` loading $r^{(\mathrm{sys})}=14$; during $t \in [14,16]$ (`240 ms` soft "mm-hmm", $p^{\mathrm{int}}=0.18$), $c^{\mathrm{ov}}=3 \le 6$ and $c^{\mathrm{int}}=0$, entering `DUAL` and returning to `SPEAK` at $t=17$ for **`1` backchannel pass-through** (the 2-state baseline halts immediately).
> - $t \in [19,20]$ (firm barge-in "Wait!", $p^{\mathrm{int}}=0.85$): at $t=20$, $c^{\mathrm{int}}=2 \ge K_{\mathrm{int}}$, firing **`1` decisive yield + rollback** and clearing $r^{(\mathrm{sys})}=0$.

<details data-pdf-mode="open-compact">
<summary>Degenerate-Limit Self-Check and Full 22-Frame Trace Table (Eqs. 9-3 to 9-4)</summary>

- **Degenerate limits**: Setting $K_{\mathrm{wait}} = 0$ with $K_{\mathrm{int}} = 1,\ \theta_{\mathrm{int}} = 0$ eliminates both `WAIT` and `DUAL`, causing single-frame silence to cut in across all `4` hesitation frames (`t=5..8`) in `E09-05`. Replacing semantic EOT with a fixed 3-frame silence timer ($K_{\mathrm{wait}} = 3,\ \theta_{\mathrm{eot}} > 1$) reproduces `E09-05`'s 2-state baseline exactly: `2` hesitation cut-in frames and `1` false backchannel halt.

| Frame Span (`80 ms`/frame) | Observations $(p^{(\mathrm{usr})}_t, p_{\mathrm{eot},t}, p^{\mathrm{int}}_t)$ | Counters $(c^{\mathrm{wait}}, c^{\mathrm{ov}}, c^{\mathrm{int}}, r^{(\mathrm{sys})})$ | Naive 2-State VAD | 5-State FSM |
|---|---|---|---|---|
| $t \in [0, 1]$ | Silence $(0.05, 0.00, 0.00)$ | $(0, 0, 0, 0)$ | `IDLE` | `IDLE` |
| $t \in [2, 4]$ | Speech onset $(0.90, 0.10, 0.00)$ | $(0, 0, 0, 0)$ | `LISTEN` | `LISTEN` |
| $t \in [5, 8]$ | `320 ms` hesitation $(0.10, 0.20, 0.00)$ | $c^{\mathrm{wait}}: 1\to 4$ | False cut-in `SPEAK` at $t=7$ | Holds **`WAIT`**, 0 cut-ins |
| $t \in [9, 10]$ | Resumes clause $(0.88, 0.25, 0.00)$ | $c^{\mathrm{wait}}\to 0$ | Collision abort | **`WAIT→LISTEN`** |
| $t = 11$ | TRP closes $(0.08, 0.88, 0.00)$ | $r^{(\mathrm{sys})}=14$ | Still waiting ($c^{\mathrm{wait}}=1$) | Enters **`SPEAK`** |
| $t \in [14, 16]$ | Soft "mm-hmm" $(0.82, 0.00, 0.18)$ | $c^{\mathrm{ov}}: 1\to 3,\ c^{\mathrm{int}}=0$ | False halt at $t=14$ | **`DUAL`** nonstop |
| $t \in [17, 18]$ | Backchannel ends $(0.06, 0.00, 0.00)$ | $c^{\mathrm{ov}}\to 0,\ r^{(\mathrm{sys})}: 8\to 7$ | Awkward dead air | **`DUAL→SPEAK`** |
| $t \in [19, 21]$ | Firm "Wait!" $(0.92, 0.00, 0.85)$ | $t=20: c^{\mathrm{int}}=2,\ r^{(\mathrm{sys})}\to 0$ | Stuck in `LISTEN` | Yields **`LISTEN`** + rollback |

</details>

Supplying reliable interruption intent scores to Eq. (9-4) requires cheaply separating **four overlap classes** that look nearly identical to raw energy VAD: non-interrupting backchannels ("mm-hmm/right", `150–450 ms`, gentle onset), genuine barge-ins ("Wait a second", steep onset or duration `>450 ms`), ambient transients (coughs or desk taps), and far-field side-talk (near-field $\mathrm{SNR} < 3.0\ \mathrm{dB}$). The intuition behind **harmonicity $\eta_{\mathrm{harm}}$** is straightforward: periodic vocal-fold vibration creates evenly spaced comb-like harmonic peaks in the spectrum ($\eta_{\mathrm{harm}} \approx 0.7$–$0.9$), whereas a cough or desk thud scatters aperiodic impulse energy with no comb structure ($\eta_{\mathrm{harm}} < 0.35$).

In [`vad_eot_hangover.py`](../codes/chapters/ch11/core/vad_eot_hangover.py), overlap events first pass two cheap physical hard gates ($\eta_{\mathrm{harm}} < 0.35$ returns `0.05`; $\mathrm{SNR} < 3.0\ \mathrm{dB}$ returns `0.15`). Survivors convert overlap duration $D_{\mathrm{ov}}$ and onset energy slope $g_{\mathrm{onset}}$ onto linear `0–1` scales:

$$f_{\mathrm{dur}}(D_{\mathrm{ov}}) = \mathrm{clip}\!\left(\frac{D_{\mathrm{ov}} - 250}{350},\, 0,\, 1\right), \qquad f_{\mathrm{slope}}(g_{\mathrm{onset}}) = \mathrm{clip}\!\left(\frac{g_{\mathrm{onset}} - 6}{14},\, 0,\, 1\right)$$

Here $D_{\mathrm{ov}}$ denotes overlap duration ($\mathrm{ms}$) and $g_{\mathrm{onset}}$ denotes onset energy slope ($\mathrm{dB}/100\mathrm{ms}$). Both scales act like linear percentage graders: durations below `250 ms` score `0` and those past `250 + 350 = 600 ms` score `1`; onset slopes below `6 dB/100ms` score `0` and steep jumps past `6 + 14 = 20 dB/100ms` score `1`. Combining them with `0.40 / 0.25 / 0.35` weights yields the composite barge-in score (cutoff `0.55`):

$$S_{\mathrm{barge}} = 0.40\,f_{\mathrm{dur}}(D_{\mathrm{ov}}) + 0.25\,f_{\mathrm{slope}}(g_{\mathrm{onset}}) + 0.35\,\big(1 - p_{\mathrm{lex\text{-}bc}}\big) \tag{9-5}$$

| Symbol | Role | Plain Explanation | Dimension, Unit & Domain |
|---|---|---|---|
| $S_{\mathrm{barge}}$ | Target | Composite barge-in score ($\ge 0.55$ triggers yield and rollback) | Scalar $\in[0,1]$; pre-gate rejects emit `0.05`/`0.15` |
| $D_{\mathrm{ov}},\ f_{\mathrm{dur}}$ | Input/Map | Overlap duration and `250–600 ms` linear score | $D_{\mathrm{ov}}$ in $\mathrm{ms}$; $f_{\mathrm{dur}}\in[0,1]$ |
| $g_{\mathrm{onset}},\ f_{\mathrm{slope}}$ | Input/Map | Onset energy slope and `6–20 dB/100ms` linear score | $g_{\mathrm{onset}}$ in $\mathrm{dB}/100\mathrm{ms}$; $f_{\mathrm{slope}}\in[0,1]$ |
| $p_{\mathrm{lex\text{-}bc}}$ | Input | Lexical/acoustic prior probability of a backchannel ("mm-hmm/yeah") | Scalar $\in[0,1]$, closer to $1$ resists interruption |

The four-row table below steps through all four `E09-06` overlap cases from pre-gate checks to final decision:

| Overlap Event & Inputs | Hard Pre-Gates ($\eta_{\mathrm{harm}} / \mathrm{SNR}$) | Component Scores $f_{\mathrm{dur}} / f_{\mathrm{slope}} / (1-p_{\mathrm{lex\text{-}bc}})$ | Composite $S_{\mathrm{barge}}$ & Action |
|---|---|---|---|
| **Soft backchannel** (`280 ms, 7.0 dB/100ms, p_bc=0.92`) | `0.80 / 14.0 dB` (pass) | `30/350 = 0.0857` / `1/14 = 0.0714` / `0.08` | **`0.0801`** `< 0.55` $\to$ `CONTINUE_DUAL` |
| **Firm barge-in** (`520 ms, 18.0 dB/100ms, p_bc=0.05`) | `0.82 / 16.0 dB` (pass) | `270/350 = 0.7714` / `12/14 = 0.8571` / `0.95` | **`0.8554`** $\ge 0.55$ $\to$ `YIELD_AND_ROLLBACK` |
| **Far-field side-talk** (`900 ms, 1.2 dB SNR, η=0.72`) | `SNR 1.2 < 3.0 dB` (blocked) | Bypassed linear formula; fixed conservative score | **`0.1500`** `< 0.55` $\to$ ignore side-talk |
| **Cough transient** (`190 ms, 22.0 dB/100ms, η=0.18`) | `η 0.18 < 0.35` (blocked) | Bypassed linear formula; fixed conservative score | **`0.0500`** `< 0.55` $\to$ ignore noise |

> **Failure Boundary**: Uncancelled loudspeaker echo is itself clear speech with high harmonicity (`>0.7`) and high near-field SNR, sailing straight past both pre-gates in Eq. (9-5) to cause false self-interruption—making upstream AEC mandatory (§9.2.3). Fixed frame counts $K_{\mathrm{wait}}$ and $K_{\mathrm{int}}$ also misfire on severe stuttering (`>1.5 s` pauses) or ultra-short stop shouts (`180 ms` "Stop!"), requiring urgent-keyword fast paths and speaker-rate adaptation (Chapter 20).

![Figure 46 Full-duplex five-state FSM (IDLE/LISTEN/WAIT/SPEAK/DUAL) timeline and state-transition trajectory](../figures_en/fig46_ch09_duplex_fsm_timeline.png)

**How to read Figure 46 in three steps**:

1. **Start with panel `(a)`'s mirrored waveforms**: Upper blue shows user `Ch0` and lower red shows system `Ch1`, with top callouts marking `① Hesitation (WAIT, 250 ms)`, `② Backchannel (DUAL→SPEAK, 300 ms)`, and `③ Barge-in (DUAL→LISTEN, 220 ms)`.
2. **Align vertically with panel `(b)`'s step curve**: At `t ≈ 1.4–1.65 s` hesitation, the FSM holds `WAIT` and drops cleanly back to `LISTEN`; at `t ≈ 3.65–3.95 s` ("uh-huh"), it steps up to `DUAL` while the red system wave flows nonstop before returning to `SPEAK`.
3. **Focus on the dashed red line at `t ≈ 5.4 s`**: Sustained user barge-in passes confirmation, dropping the state vertically from `DUAL` to `LISTEN`, zeroing system playback, and initiating context rollback.

![Figure 118 Acoustic-semantic discrimination mechanism between non-interrupting backchannels and floor-seizing barge-ins](../figures_en/fig118_concept_backchannel_vs_bargein.png)

**How to read Figure 118 in three steps**:

1. **Inspect the two left-hand uplink waveforms**: The upper green backchannel ("uh-huh", `<350 ms`) is brief and gentle, whereas the lower red barge-in ("Wait, switch flight") is energetic and sustained; energy-only VAD mistakes polite affirmations for barge-ins.
2. **Examine the joint classifier in the center**: It combines acoustic prosody (duration, $f_0$, energy) with semantic/pragmatic cues to emit interruption confidence $P_{\mathrm{barge}}$ for `DUAL` arbitration.
3. **Compare the two right-hand branches**: Branch A preserves nonstop playback across backchannels (up to `93%` resumption); Branch B flushes playback in `<100 ms` and enters `LISTEN`, connecting directly to Chapter 10's played-millisecond rollback and generation fencing.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en&embed=1" data-sim-title="Lab 4 Interactive Micro-Simulator: Full-Duplex Five-State FSM, Backchannel Pass-Through & Latency Waterfall">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 4 Full-Duplex Five-State FSM & Latency Waterfall Lab
      <span class="sim-embed-sub">Switch between 1,150 ms cascade and 320 ms native duplex, test three endpoint presets (default VAD / FireRedVAD / Parakeet-Realtime-EOU), and drag VAD silence wait (100–600 ms) and RTT (20–200 ms) sliders to observe WAIT / DUAL transitions</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

**Auditory Reference (Group A real-speech timing probes + real human speech baseline; lower volume and wear stereo headphones)**: The 4 deterministic stereo clips below (`3.20 s`, `16 kHz`, shared export gain `0.923913`, zero per-file peak normalization; checksums in [`MANIFEST.json`](../codes/chapters/ch11/audio/MANIFEST.json)) stitch real Mandarin male (`zh_male_clean.wav`, left `Ch0` user), real Mandarin female (`zh_female_clean.wav`, right `Ch1` system), and conversational pause audio (`en_conversational_pause.wav`) to isolate FSM timing. Two real mono human clips (LibriVox *Sestinas* `003`, PDM 1.0, `2.40 s` / `16 kHz`) showcase authentic intra-clause micro-pauses and breath cadence:

| Audio Link | Key Listening Cues / Acoustic Focus | `Ch0` / `Ch1` (dBFS) | One-Sentence Auditory Verdict |
|---|---|---|---|
| [ch11_01_smooth_trp_200ms.wav](../codes/chapters/ch11/audio/ch11_01_smooth_trp_200ms.wav) | Left `[0.10–1.35 s]` falling pitch $\to$ Right enters **`1.55 s`** | `-17.01` / `-16.62` | Crisp, natural `200 ms` turn handoff |
| [ch11_02_sluggish_vad_1200ms.wav](../codes/chapters/ch11/audio/ch11_02_sluggish_vad_1200ms.wav) | Left `[0.10–1.35 s]` ends $\to$ Right stalls to **`2.55 s`** | `-17.01` / `-20.55` | `1,200 ms` silence dead air feels like a walkie-talkie |
| [ch11_03_hesitation_premature_cutoff.wav](../codes/chapters/ch11/audio/ch11_03_hesitation_premature_cutoff.wav) | Left `[0.90–1.35 s]` hesitates $\to$ Right cuts in **`1.20 s`** | `-15.44` / `-18.96` | Short VAD chops pause, colliding over `[1.35–2.08 s]` |
| [ch11_04_hesitation_eot_hold.wav](../codes/chapters/ch11/audio/ch11_04_hesitation_eot_hold.wav) | Left finishes `2.30 s` $\to$ Right replies **`2.50 s`** | `-15.44` / `-20.65` | Semantic EOT holds `WAIT` cleanly with zero cut-in |
| [rv_003_20.wav](../assets/audio/real_voice/rv_003_20.wav) / [rv_003_50.wav](../assets/audio/real_voice/rv_003_50.wav) | Real human flow (`20 s` / `50 s` offsets, PDM 1.0) | Mono recording | Compare breath micro-pauses and terminal falls against energy-only cutoffs |

---

<a name="sec-9-2"></a>

## 9.2 Acoustic VAD, Semantic/Prosodic EOT & Interruption Rollback

Whether shipping an L0 cascaded voice agent or a hybrid stack with external guardrails, three low-level defenses stay indispensable: **acoustic VAD** detects millisecond speech activity, **semantic/prosodic EOT** separates completion from hesitation, and **acoustic echo cancellation (AEC) with playback rollback** prevents self-interruption loops and history pollution.

<a name="sec-9-2-1"></a>

### 9.2.1 Acoustic VAD Taxonomy, Schmitt Hysteresis & the Hangover Latency Tax

Acoustic VAD answers one physical question: **"Is human voice present in this `10–30 ms` frame?"** Classical DSP relied on energy, zero-crossing rate (ZCR), and Gaussian Mixture Models (GMMs), whereas modern production stacks rely on compact neural models. The table below compares five major open-source acoustic VAD engines as of `2026-12-25`:

| VAD Engine | Architecture & Footprint | Frame Hop & Speed (Rate) | Noise Robustness | License & Compliance Notes |
|---|---|---|---|---|
| **WebRTC VAD** | Subband GMM + energy/ZCR (pure C) | `10/20/30 ms`, near-zero CPU (`8–48 kHz`) | Weak (trips on keyboards and music) | `BSD-3-Clause` (legacy constrained edge only) |
| **Silero VAD** (v4–v6) | Compact DNN (ONNX / Wasm, `~1.9 MiB`) | `30 ms` chunks, `< 1 ms` single-core (`8/16 kHz`) | High (thousands of languages & noises) | **`MIT`** (unencumbered industry default) |
| **FireRedVAD** (`2603.10420`) | **`0.6M` DFSMN** (Deep Feedforward Sequential Memory Network; ONNX, streaming/offline) | Lightweight acoustic VAD + AED, **`97.57%` F1** | Very high (robust in Chinese & noise) | **`Apache-2.0`** (clean drop-in for TEN) |
| **TEN VAD** (Agora) | Compact ONNX / Wasm DNN (`293–684 KiB`) | **`10/16 ms`** micro-hops, `RTF ≈ 0.015` (`16 kHz`) | Very high (ultra-fast offset drop) | **Non-OSI restricted** (anti-compete & device caps) |
| **FSMN-VAD** (FunASR) | Feedforward sequential memory net (medium) | Streaming and offline (`16 kHz`) | High (strong Chinese/bilingual corpus) | `Apache-2.0` (suited for server preprocessing) |

Single-threshold binarization shatters utterances during voiceless plosive closures (`/p/, /t/, /k/`, where energy drops for `50–100 ms`). Production systems therefore use a **dual-threshold Schmitt trigger with hangover countdown**, much like a home air conditioner thermostat: **cooling turns on at `28 C`, but does not switch off at `27.9 C`—it keeps running until room temperature drops to `25 C`**, using that deadband to prevent rapid chatter. Mapped to voice probability: from silence, activation requires $N_{\mathrm{on}}$ consecutive frames with $p^{(\mathrm{usr})}_t \ge \theta_{\mathrm{hi}}$ (`0.65`); once active, any frame with $p^{(\mathrm{usr})}_t \ge \theta_{\mathrm{lo}}$ (`0.35`) resets countdown $h_t = N_{\mathrm{hang}}$, and the endpoint fires only when $h_t$ counts down to `0`. Setting $\theta_{\mathrm{hi}}=0.65,\ \theta_{\mathrm{lo}}=0.35,\ N_{\mathrm{on}}=2,\ N_{\mathrm{hang}}=3$ produces this 10-frame trace:

| Frame $t$ | Acoustic Segment | Voice Prob $p_t$ / Countdown $h_t$ | Trigger State |
|---|---|---|---|
| `1` | Silence | `0.10` / `0` | Inactive |
| `2` | Onset | `0.72` / `0` | Pending onset (1 frame $\ge \theta_{\mathrm{hi}}$) |
| `3` | Sustained onset | `0.85` / **`3`** | **Active** (2 frames $\ge \theta_{\mathrm{hi}}$, load hangover) |
| `4` | Speech | `0.80` / `3` | Active |
| `5`–`6` | `/t/` closure | `0.18` / **`2`** → `0.22` / **`1`** | Stays active (hangover bridges closure) |
| `7` | Resumed speech | `0.78` / **`3`** | Active reset ($p_7 \ge \theta_{\mathrm{lo}}$ reloads hangover) |
| `8`–`9` | Post-turn silence | `0.12` / `2` → `0.10` / `1` | Hangover tail delay |
| `10` | Silence | `0.08` / **`0`** | **Endpoint fired** |

Frames `5–6` rescue the plosive closure, while frames `8–10` expose the unavoidable **Hangover Latency Tax**: every completed utterance pays $N_{\mathrm{hang}}$ extra frames of dead air before release. Notice the strict **`+1` rule**: bridging a gap of length $D_{\mathrm{gap}}$ requires $N_{\mathrm{hang}} \ge \lfloor D_{\mathrm{gap}} / H_{\mathrm{ms}} \rfloor + 1$, because setting $N_{\mathrm{hang}}$ exactly equal to the gap frame count decrements $h_t$ to `0` on the gap's final frame and still triggers a false cutoff:

$$\Delta_{\mathrm{hang}} = N_{\mathrm{hang}} \cdot H_{\mathrm{ms}} \tag{9-6}$$

| Symbol | Role | Plain Explanation | Dimension, Unit & Domain |
|---|---|---|---|
| $\Delta_{\mathrm{hang}}$ | Target | Fixed dead-air latency tax paid at every utterance end | Scalar, $\mathrm{ms}$, must strictly exceed bridged gap $D_{\mathrm{gap}}$ |
| $N_{\mathrm{hang}}$ | Control | Max consecutive frames allowed below low threshold $\theta_{\mathrm{lo}}$ | Non-negative integer, bridging $D_{\mathrm{gap}}$ needs $N_{\mathrm{hang}} \ge \lfloor D_{\mathrm{gap}}/H_{\mathrm{ms}}\rfloor + 1$ |
| $H_{\mathrm{ms}}$ | Structural | Sliding VAD analysis frame hop | Positive scalar, $\mathrm{ms}$, typically `10`, `20`, or `30 ms` |

With a `350 ms` downstream pipeline, protecting a `400 ms` thinking pause requires $\Delta_{\mathrm{hang}} > 400\ \mathrm{ms}$ while staying under a `500 ms` total budget requires $\Delta_{\mathrm{hang}} \le 150\ \mathrm{ms}$, leaving an empty feasible region $(400, 150] = \varnothing$. The table below summarizes `E09-02` ($H_{\mathrm{ms}}=20\ \mathrm{ms}$, with an `80 ms` 4-frame plosive and a `240 ms` 12-frame pause; setting $N_{\mathrm{hang}}=0$ and $\theta_{\mathrm{hi}}=\theta_{\mathrm{lo}}$ degenerates to single-threshold chatter):

| Hangover Frames $N_{\mathrm{hang}}$ | Hangover Tax $\Delta_{\mathrm{hang}}$ | Bridges `80 ms` (4-Frame) Plosive / `240 ms` (12-Frame) Pause? | Triggered Segments & Verdict |
|---|---|---|---|
| `1` frame | `20.0 ms` | Fails both | Splits into **`3`** fragments |
| `5` frames (`4 + 1`) | `100.0 ms` | Bridges plosive / fails pause | Still splits into **`2`** segments at pause |
| `13` frames (`12 + 1`) | **`260.0 ms`** | Bridges both (`12` hits `0` and misfires) | Keeps **`1`** intact turn, paying `260.0 ms` per turn |

> **Failure Boundary**: Because end-of-turn pauses and mid-sentence thinking pauses overlap heavily across `300–650 ms`, no fixed hangover threshold on acoustic silence alone can achieve both `<15%` false cutoffs and `<300 ms` dead air.

![Figure 159 Acoustic VAD single-threshold chatter versus Schmitt hysteresis hangover and the empty feasible region between 400 ms pause protection and 500 ms latency budget](../figures_en/fig159_ch11_vad_schmitt_empty_feasible.png)

Figure 159 plots both the 10-frame trace and the empty feasible region side by side. Panel `(a)` contrasts single-threshold shattering across `/t/` (`2` fragments) against the 3-frame Schmitt hold (`1` intact utterance paying a 3-frame tail tax); panel `(b)` highlights the `250 ms` infeasible chasm between the `400 ms` pause floor and the `150 ms` remaining budget, motivating semantic-prosodic EOT in §9.2.2.

<a name="sec-9-2-2"></a>

### 9.2.2 Semantic/Prosodic EOT Taxonomy & Adaptive Timeouts

Hearing "I'd like to book Friday's... late train," should the assistant cut in just because the pause feels long? Acoustic VAD only detects voice energy, whereas **End-of-Turn (EOT) detection** also evaluates syntactic closure and terminal pitch contour. For example, **[Fish Audio ATD](https://arxiv.org/html/2612.21921v1)** (`arXiv:2612.21921`, open weights **`fishaudio/realtime1-mini-atd`**) ingests `320 ms` user audio chunks alongside agent speaking state to enable retractable pre-drafting and backchannel-vs-barge-in gating (engineering logs must separate chunk period, per-chunk compute, and end-to-end first audio).

At speech offset, an EOT model combines streaming acoustic prosody probability $p_{\mathrm{pros}}$ (terminal pitch fall, lengthening) with streaming ASR syntactic closure $p_{\mathrm{sem}}$ into $p_{\mathrm{eot}} = w_{\mathrm{sem}} p_{\mathrm{sem}} + w_{\mathrm{pros}} p_{\mathrm{pros}}$ (such as $0.65 / 0.35$), mapping it to a monotonically decreasing **adaptive silence timeout**:

$$\tau_{\mathrm{end}}(p_{\mathrm{eot}}) = \tau_{\min} + \big(\tau_{\max} - \tau_{\min}\big)\,\big(1 - p_{\mathrm{eot}}\big)^{\gamma}, \qquad \gamma > 0 \tag{9-7}$$

| Symbol | Role | Plain Explanation | Dimension, Unit & Domain |
|---|---|---|---|
| $\tau_{\mathrm{end}}$ | Target | Max silence wait allowed at current frame before committing turn | Scalar, $\mathrm{ms}$, in $[\tau_{\min}, \tau_{\max}]$ (local symbol, distinct from flow-matching $\tau\in[0,1]$) |
| $p_{\mathrm{eot}}$ | Input | Composite semantic-prosodic turn completion probability | Scalar $\in[0,1]$, $p_{\mathrm{eot}}=w_{\mathrm{sem}}p_{\mathrm{sem}}+w_{\mathrm{pros}}p_{\mathrm{pros}}$ |
| $\tau_{\min},\ \tau_{\max}$ | Control | Fast floor for high confidence and generous ceiling for unfinished clauses | Scalar, $\mathrm{ms}$, typically `180 ms` and `1,200 ms` |
| $\gamma$ | Control | Curvature exponent smoothing jitter near high confidence | Positive real, typically `1.5` |

Why bend the mapping with **$\gamma = 1.5$** instead of a straight line ($\gamma = 1$)? Picture $(1 - p_{\mathrm{eot}})^{1.5}$ as a playground slide that bends downward—flat on the right and steep on the left. When the model is nearly sure the user finished ($p_{\mathrm{eot}}$ near `1`), the flat right end absorbs small probability jitter (`0.95` to `0.88`) with only a few milliseconds of change; when confidence drops into mid-clause hesitation on the left, the steep slope quickly widens the wait window to avoid cutting in. The table below checks both `E09-03` examples ($\tau_{\min}=180\ \mathrm{ms},\ \tau_{\max}=1{,}200\ \mathrm{ms},\ \gamma=1.5,\ w_{\mathrm{sem}}=0.65,\ w_{\mathrm{pros}}=0.35$):

| Pause Case ($p_{\mathrm{sem}}, p_{\mathrm{pros}}$) | Composite $p_{\mathrm{eot}}$ | Curved Factor $(1-p_{\mathrm{eot}})^{1.5}$ | Adaptive Window $\tau_{\mathrm{end}}$ & Action |
|---|---|---|---|
| **Complete question** (`0.90, 0.85`, `320 ms` silence) | `0.8825` | `0.1175^1.5 = 0.04028` | `180 + 1020×0.04028 =` **`221.08 ms`** $\to$ commits at `320 ms` |
| **Mid-clause hesitation** (`0.15, 0.20`, `420 ms` silence) | `0.1675` | `0.8325^1.5 = 0.759585` | `180 + 1020×0.759585 =` **`954.78 ms`** $\to$ holds quietly |

Across `400` simulated turns in `E09-03` (mean silence `460 ms` complete vs. `410 ms` hesitant), a fixed `400 ms` timer scores only **`AUC = 0.5895`** (`AUC` = Area Under the ROC Curve, where `1.0` is perfect separation and `0.5` is random guessing) with `59.5%` false cutoffs. Adaptive EOT climbs to **`AUC = 0.9918`** and **`3.0%`** false cutoffs, averaging `269.69 ms` configured timeout across all `200` complete turns (`261.19 ms` on the `182` triggered turns).

<details data-pdf-mode="open-compact">
<summary>Derivation: Why Curvature Exponent Often Uses gamma = 1.5 and Endpoint Limits (Eq. 9-7)</summary>

Differentiating Eq. (9-7) gives $\mathrm{d}\tau_{\mathrm{end}}/\mathrm{d}p_{\mathrm{eot}} = -\gamma(\tau_{\max}-\tau_{\min})(1-p_{\mathrm{eot}})^{\gamma-1}$. For $\gamma = 1.5 > 1$, the slope approaches `0` near $p_{\mathrm{eot}} \to 1$, immunizing high-confidence turns against mild probability jitter while staying steep near $p_{\mathrm{eot}} \to 0$. At $p_{\mathrm{eot}}=0.5$, linear $\gamma=1$ yields `690 ms`, whereas $\gamma=1.5$ compresses it to **`541 ms`**. Endpoint limits: $p_{\mathrm{eot}}=1 \implies \tau_{\mathrm{end}}=180\ \mathrm{ms}$ (matching human `200 ms` tempo); $p_{\mathrm{eot}}=0 \implies \tau_{\mathrm{end}}=1{,}200\ \mathrm{ms}$ (shielding mid-sentence pauses).

</details>

> **Failure Boundary**: When streaming ASR lags heavily or misrecognizes dialects, text-only $p_{\mathrm{sem}}$ pushes decisions in the wrong direction. Production stacks should weight waveform-native prosody $p_{\mathrm{pros}}$ higher or pair EOT with speculative pre-generation (`EagerEndOfTurn`, see `E09-04` and Chapter 10 §10.2.3).

![Figure 47 Acoustic VAD silence timer versus semantic-prosodic EOT ROC and latency trade-off curves](../figures_en/fig47_ch09_vad_vs_eot_roc.png)

**How to read Figure 47 in three steps**:

1. **Inspect panel `(a)`'s ROC curves (`↖ upper-left is better`)**: Pure acoustic timing (red `AUC = 0.5895`) hovers near chance with `59.5%` false cutoffs at `400 ms`; adding acoustic prosody (gold `0.9807`) and semantic fusion (green **`0.9918`**) reaches a sweet spot of `3.0%` false cutoffs and `91.0%` recall.
2. **Trace panel `(b)`'s adaptive wait curve**: The blue curve relaxes past `900 ms` on low-confidence mid-clause pauses and tightens to `221.08 ms` on complete questions ($p_{\mathrm{eot}}=0.8825$).
3. **Spot the dashed green speculative trigger**: Crossing `0.45` launches `EagerEndOfTurn` LLM pre-generation (`E09-04` saves `90.0–140.4 ms`). Separately, **Speculative Listening** (`arXiv:2611.06982`) substitutes silence for inbound audio to check prediction agreement (`95.3%` agreement on tested chunks, including active-speech chunks—so agreement cannot be equated with silence probability; see [Chapter 14 §14.1.4](14_streaming-serving-edge.md#sec-14-1-4)).

The table below compares nine major EOT and turn-detection systems (split by text-only vs. waveform-native input, as of `2026-12-25`):

| EOT / Turn System | Input Modality & Footprint | Typical Latency | Core Output & Capability | License & Selection Role |
|---|---|---|---|---|
| **TurnGPT** (`2010.10874`) | Text transcript Transformer | Low (text LM) | Syntactic/pragmatic TRP closure probability | Academic baseline (no acoustic prosody) |
| **VAP** (`2205.09812`) | **Dual-channel raw audio** | Real-time streaming | Predicts 256 joint states over next `2.0 s`, label-free | Self-supervised acoustic turn foundation (`§9.4`) |
| **LiveKit Turn Detector** | Streaming ASR text (`378 MiB` INT8) | `50–160 ms` CPU | VAD-triggered dynamic timeout scaling | **LiveKit proprietary restricted** (platform-locked) |
| **Smart-Turn v3** (Daily) | **Raw audio waveform** (`7.6 MiB` INT8) | **`~12 ms`** CPU | Whisper-Tiny hears pitch fall & "um", 23 languages | **`BSD-2-Clause`** (zero-GPU commercial top pick) |
| **Fish Audio ATD / `realtime1-mini-atd`** (`2612.21921`) | **Raw audio chunks** (`320 ms`) + speak state | Chunk streaming | Retractable pre-drafting, backchannel vs. barge-in | **FACL v1.0/1.1** (Fish Audio Community License; free `< USD 500k`, no hosted services) |
| **TEN Turn Detection** | Lightweight text/dialogue classifier | Low | Three-way output: `finished / wait / unfinished` | **Non-OSI restricted** (Agora anti-compete clauses) |
| **AssemblyAI Univ.-Strm.** | Joint audio + semantic Conversational Speech Recognition (CSR) | `< 300 ms` | Iterative `Turn` + mid-entity protection (e.g. OTPs) | Closed commercial API |
| **Deepgram Flux** | Joint audio + semantic CSR | **`~260 ms`** | `EndOfTurn` / `EagerEndOfTurn` / `TurnResumed` | Closed commercial API (speculative benchmark) |
| **OpenAI Semantic VAD** | Server-side audio + semantics | Server-hosted | Dynamically scales pause tolerance on fillers | Closed OpenAI Realtime built-in |

<a name="sec-9-2-3"></a>

### 9.2.3 Frontend Echo Interface, Playback Rollback & 2026 Dynamic Control

In speakerphone or hands-free deployments, enabling full-duplex barge-in requires placing **client-side Acoustic Echo Cancellation (AEC)** right at the hardware clock boundary and upstream of neural denoisers. Denoisers such as DeepFilterNet 1/2/3 and DTLN lack a far-end speaker reference and cannot replace AEC, whereas neural echo canceller **DTLN-aec** (`arXiv:2010.14337`, MIT) can complement WebRTC AEC3. Client Normalized Least Mean Squares (NLMS) AEC, Geigel double-talk freezing, and Chromium Bug 687574 live in [Chapter 10 §10.3.3](10_voice-agent-engineering.md#sec-10-3-3), while faster-than-real-time "phantom context" truncation protocols (OpenAI `conversation.item.truncate` and Twilio `clear` + `mark`) live in [Chapter 10 §10.3.2](10_voice-agent-engineering.md#sec-10-3-2).

Before inspecting Figure 150, readers skipping optional §9.4 on a first pass only need one plain-English anchor for **VAP (Voice Activity Projection)**: **instead of waiting out silent seconds, VAP listens to live pitch and rhythm to forecast who will speak over the next `2.0 s`, telling the system right at a pause whether to `Hold` or `Shift` (full 256-state equations appear in §9.4)**. Placing the physical AEC fence beside the predictive VAP fence clarifies how they relay control:

![Figure 150 Full-duplex physical defense and future prediction: (a) acoustic echo cancellation AEC loop and (b) VAP next 2.0 s probability heatmap](../figures_en/fig150_concept_aec_loop_vap_heatmap.png)

**How to read Figure 150 in three steps**:

1. **Trace panel `(a)`'s physical AEC loop**: Far-end speaker reference $x(t)$ passes through room impulse response $h(t)$ into microphone signal $y(t) = s(t) + h * x(t)$; adaptive filter $\hat{h}(t)$ subtracts the echo to produce clean residual $e(t) \approx s(t)$ for VAD (Echo Return Loss Enhancement `ERLE > 25 dB`), severing the self-interruption loop.
2. **Read panel `(b)`'s VAP future heatmap**: The grid plots marginal speaking probabilities across four future windows for both parties, while the `0.91` badge illustrates a separate joint hold probability. Because windows correlate strongly, joint hold probability cannot be multiplied from marginals—see optional §9.4 for the exact 256-state joint Softmax.
3. **Note how both fences cooperate along the bottom bar**: AEC first removes the agent's own voice to prevent self-barge-in, and VAP then looks 2 seconds ahead to separate hesitation from turn handoffs.

Production frameworks layer software safety nets on top: **LiveKit Agents** offers adaptive onset classification and false-interruption auto-resume, while **Pipecat (Daily)** provides pluggable `UserTurnStartStrategy` (including `min_words` guards) and `InterruptionFrame` flush broadcasts. Across 2026, native full-duplex models internalized these patches along three frontiers:

- **Neural Self-Listening (`arXiv:2609.05592`)**: LoopSpeech feeds the **actual played loudspeaker audio stream** back into the backbone along a playback-causal timeline rather than trusting pre-generated text. On the **AnchorSpeech** mid-count interruption benchmark, accuracy jumps from **`7.8%`** to **`73.0%`** (`+65.2 pp`, beating commercial `GPT-Realtime-2.1` by over `29 pp`).
- **Synchronous Speech-Language-Action Triple Channel (DuplexSLA, `arXiv:2605.20755`)**: A `~7B` backbone emits text anchors, 4 discrete speech units, and up to `10` tool-action tokens in parallel every **`160 ms`**. Across 900 tool cases in `DuplexSLA-Bench` (`2,100` total cases), it scores **`85.56% @ 0.64 s`** (`4.3×` faster than a cascade at `91.33% @ 2.77 s`) with **`98.33%`** backchannel accuracy.
- **Training-Free Runtime Dynamic Control (AdaptDuplex, `arXiv:2609.29217`)**: Applying inference-time logit biases to protocol control tokens on `Qwen3-Omni` shifts yield probability online from `0.30` to `0.78` with zero retraining, achieving **`0.985` TOR @ `0.131 s`** on FDB v1 interruption and **`69.6`–`72.9`** on `HumDial-FDBench`.

<details data-pdf-mode="open-compact">
<summary>Advanced Equations: Formalizing Three 2026 Native Full-Duplex Dynamic Controls (Eqs. 9-8 to 9-10)</summary>

1. **Playback-Causal Self-Listening (Eq. 9-8)**: Interleaving actual played speaker audio $\mathbf{a}^{(\mathrm{play})}_k$, user audio $\mathbf{a}^{(\mathrm{usr})}_k$, and text $w_k$ into causal history $\mathcal{H}^{\mathrm{play}}_{<t}$ ensures that even if text pre-generated `"3, 4, 5"`, halting playback at `"2"` still resumes cleanly at `"3"`:
   $$P\!\left(w_t,\, \mathbf{a}^{(\mathrm{sys})}_t \mid \mathcal{H}^{\mathrm{play}}_{<t}\right), \qquad \mathcal{H}^{\mathrm{play}}_{<t} = \Big\{\big(\mathbf{a}^{(\mathrm{usr})}_{k},\; \mathbf{a}^{(\mathrm{play})}_{k},\; w_{k}\big)\Big\}_{k=1}^{t-1} \tag{9-8}$$
   Here discrete step indices $t, k \in \mathbb{Z}_+$ match a fixed streaming hop (in $\mathrm{ms}$, such as `80 ms`/step); $w_t, w_k \in \mathcal{V}_{\mathrm{txt}}$ are assistant text tokens; $\mathbf{a}^{(\mathrm{sys})}_t \in \mathbb{R}^{d_a}$ (or multi-codebook vector) is the system audio frame to generate; $\mathbf{a}^{(\mathrm{usr})}_k$ and $\mathbf{a}^{(\mathrm{play})}_k$ are uplink user audio and actual client-played loudspeaker audio representations; and $\mathcal{H}^{\mathrm{play}}_{<t}$ is the playback-causal history through step $t-1$.
2. **Triple-Channel Chain Factorization (DuplexSLA, Eq. 9-9)**: Each `160 ms` block factorizes assistant text $\mathbf{w}_t$, tool actions $\mathbf{u}^{\mathrm{act}}_t$, and speech units $\mathbf{s}_t$ probabilistically (without mandating a single physical decoding order):
   $$p\!\left(\mathbf{s}_t,\, \mathbf{w}_t,\, \mathbf{u}^{\mathrm{act}}_t \mid \mathbf{h}_{<t}\right) = p\!\left(\mathbf{w}_t,\, \mathbf{u}^{\mathrm{act}}_t \mid \mathbf{h}_{<t}\right)\,p\!\left(\mathbf{s}_t \mid \mathbf{h}_{<t},\, \mathbf{w}_t,\, \mathbf{u}^{\mathrm{act}}_t\right) \tag{9-9}$$
   Here step $t$ indexes each `160 ms` synchronous block; $\mathbf{h}_{<t}$ is the hidden context history across prior blocks; $\mathbf{w}_t \in \mathcal{V}_{\mathrm{txt}}^{L_w}$ is the assistant text anchor vector; $\mathbf{u}^{\mathrm{act}}_t \in \mathcal{V}_{\mathrm{act}}^{L_u}$ is the tool-action token vector ($L_u \le 10$ per block); and bold $\mathbf{s}_t \in \mathcal{V}_{\mathrm{sp}}^{4}$ denotes the vector of `4` discrete speech units per block (distinct from scalar FSM state $s_t$ in Eq. 9-3).
3. **Training-Free Logit Biasing (AdaptDuplex, Eq. 9-10)**: Let $\mathcal{C}_{\mathrm{yield}}$ and $\mathcal{C}_{\mathrm{speak}}$ denote yield and hold control token sets; inference adds opposite biases to each set:
   $$\tilde{\ell}_t(c) = \ell_t(c) + \lambda_{\mathrm{turn}}\,\mathbb{I}\!\left[c \in \mathcal{C}_{\mathrm{yield}}\right] - \lambda_{\mathrm{hold}}\,\mathbb{I}\!\left[c \in \mathcal{C}_{\mathrm{speak}}\right] \tag{9-10}$$
   Here $c \in \mathcal{V}$ is a vocabulary token; $\ell_t(c), \tilde{\ell}_t(c) \in \mathbb{R}$ are raw and biased dimensionless logits at step $t$; and $\lambda_{\mathrm{turn}}, \lambda_{\mathrm{hold}} \ge 0$ are dimensionless yield boost and hold suppression gains. For a binary choice between $\ell_1 = \tilde{\ell}(\langle\mathrm{yield}\rangle)$ and $\ell_2 = \tilde{\ell}(\langle\mathrm{speak}\rangle)$, dividing numerator and denominator of the two-class Softmax by $e^{\ell_1}$ reduces it to the logistic function $\sigma(x) = 1 / (1 + e^{-x})$ of their gap $\ell_1 - \ell_2$:
   $$P(\langle\mathrm{yield}\rangle) = \frac{e^{\ell_1}}{e^{\ell_1} + e^{\ell_2}} = \frac{1}{1 + e^{-(\ell_1 - \ell_2)}} = \sigma(\ell_1 - \ell_2)$$
   Here $\ell_1 = \tilde{\ell}(\langle\mathrm{yield}\rangle)$ and $\ell_2 = \tilde{\ell}(\langle\mathrm{speak}\rangle)$ denote the biased logits of the two control tokens. Starting from $\ell(\langle\mathrm{yield}\rangle)=0.0$ and $\ell(\langle\mathrm{speak}\rangle)=0.85$ (raw yield probability $\sigma(-0.85) \approx 0.30$), setting $\lambda_{\mathrm{turn}}=1.2$ and $\lambda_{\mathrm{hold}}=0.9$ yields $\tilde{\ell}(\langle\mathrm{yield}\rangle)=1.2$ and $\tilde{\ell}(\langle\mathrm{speak}\rangle)=-0.05$, shifting the logit gap to $1.25 \to \sigma(1.25) \approx 0.78$ with zero retraining.

- **Failure boundary**: Self-listening requires accurate client-reported playback timestamps (hidden audio driver buffer jitter above `200 ms` still drifts the anchor); excessive $|\lambda|$ in Eq. (9-10) distorts calibration of non-control tokens.

</details>

**Auditory Reference — Group B Real-Speech Overlap & Echo Probes**: Derived from real Mandarin male/female speech and speaker C (`zh_speaker_c_clean.wav`) at shared gain `0.920656`, `3.20 s` / `16 kHz`, left user / right system (lower volume first):

| Audio Link | Key Listening Cues | `Ch0` / `Ch1` (dBFS) | One-Sentence Auditory Verdict |
|---|---|---|---|
| [ch11_05_backchannel_through_dual.wav](../codes/chapters/ch11/audio/ch11_05_backchannel_through_dual.wav) | Right `[0.15–2.95 s]` continuous + Left **`[1.10–1.42 s]`** affirmation | `-26.99` / `-14.06` | Holds `DUAL` cleanly across `320 ms` backchannel with zero cut |
| [ch11_06_backchannel_false_halt.wav](../codes/chapters/ch11/audio/ch11_06_backchannel_false_halt.wav) | Same soft left cue $\to$ Right halts **`[1.18–2.15 s]`** | `-26.99` / `-15.78` | Naive VAD stalls nearly `1 s` before restarting awkwardly |
| [ch11_07_true_bargein_yield.wav](../codes/chapters/ch11/audio/ch11_07_true_bargein_yield.wav) | Left cuts in **`1.30 s`** $\to$ Right yields **`1.45 s`**, pivots **`2.65 s`** | `-16.66` / `-15.66` | Yields in `150 ms` and cleanly answers the new intent |
| [ch11_08_echo_self_interrupt_loop.wav](../codes/chapters/ch11/audio/ch11_08_echo_self_interrupt_loop.wav) | Right self-aborts at **`0.42 / 1.16 / 1.90 s`** | `-26.05` / `-16.82` | Without AEC, room echo repeatedly triggers self-interruption |
| [ch11_09_aec_clean_bargein.wav](../codes/chapters/ch11/audio/ch11_09_aec_clean_bargein.wav) | Pure-echo `[0.45, 1.55] s` residual down to `-55.24 dBFS` $\to$ Left **`1.65 s`**, Right yields **`1.80 s`** | `-17.98` / `-15.20` | DTD-NLMS AEC hits **`32.38 dB` ERLE**, cutting echo while keeping barge-in |

---

<a name="sec-9-3"></a>

## 9.3 Deep Anatomy of Flagship Full-Duplex Neural Architectures

Anchor the three engineering archetypes in a quick 3-row map before opening the tensor clocks. In `E09-09`'s end-to-end latency ledger, a typical L0 cascade totals `785.0 ms`, speculative L0 trims to `425.0 ms`, L1 chunked sidecar reaches `370.0 ms`, and L2 native dual-stream Moshi hits a `160.0 ms` theoretical floor (`200.0 ms` with `40.0 ms` system overhead)—a **`3.925×`** budget ratio between typical L0 and L2.

| Engineering Archetype | Anchor Model | Core Duplex Clock Mechanism | Typical Latency Floor | Fit & Trade-Off |
|---|---|---|---|---|
| **Archetype A · L1 Hidden-State Sidecar** | **Freeze-Omni** | Frozen text LLM + external chunked 3-way hidden-state head | `~370–953 ms` | Zero text weight drift, longer cross-chunk wait |
| **Archetype B · L2 High-Rate Lockstep Dual-Stream** | **Moshi / PersonaPlex-7B** | `12.5 Hz` (`80 ms`) synchronous dual audio streams + Inner Monologue | **`70–200 ms`** (`70 ms` experimental) | Phone-grade instant barge-in, pricey for high-FPS video |
| **Archetype C · L2 Proactive TDM** | **MiniCPM-o 4.5 (9B)** | `1 Hz` audiovisual macro-slices + `<SPEAK>/<LISTEN>` gate | `~300–500 ms` | `<12 GiB` edge see-and-speak, slower sub-second cut-ins than `80 ms` |

<a name="sec-9-3-1"></a>

### 9.3.1 Moshi (`arXiv:2410.00037`): Lockstep Dual-Stream RQ-Transformer & Inner Monologue

Kyutai's **Moshi** established the canonical L2 native dual-stream blueprint (Mimi codec internals live in Chapter 3; here we focus on the dialogue clock). Three ideas drive it: **(1) Rigid `12.5 Hz` clock**—both user and system waveforms encode via Mimi into `80 ms` frames with $Q=8$ codebooks each (`2,048` vocab, `1.1 kbps` per stream); **(2) Inner Monologue**—each tick predicts one aligned text subword $W_t$ (`<PAD>` during silence) before generating system audio tokens to ground speech in language reasoning; **(3) Acoustic delay offset + hierarchical factorization**—shifting fine acoustic levels $q\in\{2,\dots,8\}$ by $\Delta_a$ steps behind text and semantic level 1 decides "what words to say" before rendering timbre.

$$\tilde{c}^{(s)}_{t,1} = c^{(s)}_{t,1}, \qquad \tilde{c}^{(s)}_{t,q} = c^{(s)}_{t - \Delta_a,\, q} \quad \bigl(s \in \{\mathrm{sys},\mathrm{usr}\},\; q \in \{2,\dots,8\}\bigr) \tag{9-11}$$

> **Symbol Glossary**: $s\in\{\mathrm{sys},\mathrm{usr}\}$ distinguishes system and user channels; $c^{(s)}_{t,q}$ and $\tilde{c}^{(s)}_{t,q}$ are raw and shifted discrete codebooks at frame $t$, level $q$; $\Delta_a$ is the acoustic residual delay in frames (`2` in pretraining, `1` in fine-tuning). **Why does the index use a minus sign $t - \Delta_a$?** At clock tick $t$, semantic level 1 writes the new word for step $t$, whereas acoustic levels `2–8` fill in the timbre details of the word chosen $\Delta_a$ ticks earlier—intentionally delaying every frame's acoustics by $\Delta_a$ ticks so word selection always leads sound rendering.

The five-tick timeline below ($\Delta_a = 1$) lays out this stagger directly—notice how tick `2` emits text **`Sure`** and semantic code $c^{(\mathrm{sys})}_{2,1}$ first, while tick `3` renders **`Sure`**'s fine acoustics $c^{(\mathrm{sys})}_{2,2:8}$:

| Clock Tick $t$ (`80 ms`/tick) | `t = 1` | `t = 2` | `t = 3` | `t = 4` | `t = 5` |
|---|---|---|---|---|---|
| User mic $U_t$ (live encoding) | $U_1$ (tail) | $U_2$ (silence) | $U_3$ (silence) | $U_4$ (silence) | $U_5$ (silence) |
| Inner Monologue $W_t$ (text first) | `<PAD>` | **`Sure`** | **`I'll`** | `<PAD>` | **`check`** |
| System semantic $q=1$ (0-delay) | $c^{(\mathrm{sys})}_{1,1}$ | $c^{(\mathrm{sys})}_{2,1}$ (`Sure`) | $c^{(\mathrm{sys})}_{3,1}$ (`I'll`) | $c^{(\mathrm{sys})}_{4,1}$ | $c^{(\mathrm{sys})}_{5,1}$ (`check`) |
| System acoustic $q=2\dots 8$ (1-tick lag) | `<BOS>` | $c^{(\mathrm{sys})}_{1,2:8}$ | $c^{(\mathrm{sys})}_{2,2:8}$ (renders `Sure`) | $c^{(\mathrm{sys})}_{3,2:8}$ (renders `I'll`) | $c^{(\mathrm{sys})}_{4,2:8}$ |

At each tick, embeddings of the previous Inner Monologue token and 16 Eq. (9-11)-shifted dual-channel codebooks sum into one vector for the 7B **Temporal Transformer** (32 layers, $d=4096$). Because self-attention scales quadratically with sequence length, flattening all 17 streams sequentially would stretch the sequence $17\times$, bloat the KV cache $17\times$, and multiply attention matrix area by $17^2 = \mathbf{289\times}$:

$$\mathbf{e}_t^{\mathrm{in}} = \mathbf{E}_{\mathrm{txt}}(W_{t-1}) + \sum_{q=1}^{8} \mathbf{E}_q^{(\mathrm{sys})}\!\left(\tilde{c}^{(\mathrm{sys})}_{t-1,q}\right) + \sum_{q=1}^{8} \mathbf{E}_q^{(\mathrm{usr})}\!\left(\tilde{c}^{(\mathrm{usr})}_{t-1,q}\right), \qquad \mathbf{h}_t = \mathrm{TemporalTF}_{32\mathrm{L}}(\mathbf{e}_{1:t}^{\mathrm{in}}) \tag{9-12}$$

> **Symbol Glossary**: $\mathbf{e}_t^{\mathrm{in}}$ is the summed 17-stream step input; $\mathbf{E}_{\mathrm{txt}}, \mathbf{E}_q^{(\mathrm{sys})}, \mathbf{E}_q^{(\mathrm{usr})}$ are stream embedding tables; $W_{t-1}$ is the prior Inner Monologue token; $\mathbf{h}_t\in\mathbb{R}^{4096}$ is the Temporal Transformer hidden state.

Next, the Temporal backbone samples $W_t$, and a lightweight 6-layer **Depth Transformer** ($d=1024$) autoregressively samples the 8 system codebooks within the step. In live calls, user tokens $\tilde{c}^{(\mathrm{usr})}_{t,1:8}$ come directly from real-time microphone encoding rather than model prediction:

$$P\!\left(W_t, \tilde{c}^{(\mathrm{sys})}_{t,1:8} \mid \mathbf{x}_{<t}\right) = P\!\left(W_t \mid \mathbf{h}_t\right) \prod_{q=1}^{8} P\!\left(\tilde{c}^{(\mathrm{sys})}_{t,q} \mid \mathbf{h}_t,\, W_t,\, \tilde{c}^{(\mathrm{sys})}_{t,1:q-1}\right) \tag{9-13}$$

> **Symbol Glossary**: $\mathbf{x}_{<t}$ is full dual-stream history through tick $t-1$; $P(W_t\mid \mathbf{h}_t)$ is the text head distribution; the product is the Depth Transformer's codebook-by-codebook conditional factorization.

The numerator **$1 + \Delta_a$** splits cleanly into two mandatory waits: `1` causal capture frame so Mimi finishes ingesting `80 ms` of audio before emitting semantic tokens, plus $\Delta_a$ lag frames waiting for the delayed fine acoustic codebooks to complete timbre rendering. Dividing by frame rate $f_r$ yields the theoretical algorithmic floor:

$$\Delta_{\mathrm{Moshi}} = \frac{1 + \Delta_a}{f_r} = \frac{1 + 1}{12.5\ \mathrm{Hz}} = \mathbf{160\ \mathrm{ms}} \qquad (\Delta_a = 2 \Rightarrow 240\ \mathrm{ms}) \tag{9-14}$$

| Symbol | Role | Plain Explanation | Dimension, Unit & Domain |
|---|---|---|---|
| $f_r$ | Structural | Mimi codec frame rate | Scalar, `12.5 Hz` (`80 ms` per frame) |
| $\Delta_a$ | Control | Delay offset of acoustic residual levels behind semantic level | Non-negative integer, `1` fine-tuned / `2` pretrained |
| $\Delta_{\mathrm{Moshi}}$ | Target | Theoretical algorithmic latency lower bound | $\mathrm{ms}$, excluding GPU compute and network RTT |

Following `E09-10`, break Moshi's latency, bitrate, and probability accounting into three clear lines:

- **Latency floor ledger**: Each frame lasts $1 / 12.5 = 80\ \mathrm{ms}$, so fine-tuned $\Delta_a = 1$ gives `80 × (1 + 1) =` **`160 ms`** (pretrained $\Delta_a = 2$ gives `240 ms`). The [official Moshi README](https://github.com/kyutai-labs/moshi/blob/e6a55d2722a65870ef52a6c9f6ecfc0e90f38362/README.md#L37-L41) reports **`200 ms`** live latency on an NVIDIA L4 (including `~40 ms` unsplit compute and network overhead).
- **Bitrate & stream ledger**: Each $2{,}048 = 2^{11}$ codebook holds `11 bits`, so per-channel bitrate is `12.5 frames/s × 8 codebooks × 11 bits =` **`1,100 bps` (`1.1 kbps`)**, running `8 + 8 + 1 =` **`17` concurrent streams** in lockstep.
- **Chain log-prob ledger**: Text log-prob `-5.86064941` plus the 8-codebook sum `-21.88616320` equals `-27.74681261` with exact **`0.0`** residual (differing by 1 ULP only if each term is rounded to 6 decimals first: `-27.746812` vs. `-27.746813`).

> **Failure Boundary**: Taking the degenerate limit $\Delta_a = 0$ cuts theoretical latency to `80 ms` but destroys semantic lookahead over acoustics, causing prosodic mismatch. Moreover, vanilla Moshi bakes voice and persona permanently into weights with no runtime prompt control.

<a name="sec-9-3-2"></a>

### 9.3.2 NVIDIA PersonaPlex-7B (`arXiv:2602.06053`): Hybrid Prompts, KV Pinning & Version Split

**PersonaPlex-7B** (`MIT` code, NVIDIA Open Model License weights) inherits the Moshi-7B + Mimi dual-stream backbone (`dep_q = 16` in the Depth Transformer) and unlocks zero-shot voice and role control via three mechanisms. **(1) Hybrid system prompt**: the voice reference enters the system audio stream while role instructions enter the system text stream (actual prefill adds silence delimiters, so cache budgeting counts real written prompt frames $S_p$). **(2) `440 Hz` pure-tone sentinel**: feeding a `440 Hz` sine wave into the user channel during prefill stabilizes conditioning input (because prefill fixes channel input structurally, this alone cannot isolate pure-tone cut-in gains). **(3) Permanent KV pinning**: per the [official README](https://github.com/NVIDIA/personaplex#endless-conversations), prefix slots $[0, S_p)$ stay pinned inside window $W$ while dialogue rolls over the remaining $W - S_p$ slots.

**Critical version split (experimental vs. public release)**: [PersonaPlex Tables 2, 6, and Appendix A](https://arxiv.org/html/2602.06053v1) separate the **paper experimental build** from the **public release `personaplex-7b-v1`**, which adds `7,303` real Fisher calls (`1,217` hours) and revises the synthetic data pipeline with markedly different metrics:

- **Paper experimental build (Table 2)**: Smooth Turn TOR `0.992`, smooth latency **`70 ms`**, synthetic Pause TOR `0.584`, post-interruption GPT-4o `4.210` (latency `0.400 s`).
- **Public release `personaplex-7b-v1` (Table 6)**: Smooth Turn TOR `0.908`, smooth latency **`170 ms`**, synthetic Pause TOR drops to `0.358`, Interruption TOR `0.950`, post-interruption GPT-4o `4.290` (latency `0.240 s`). Because multiple training conditions changed together, the shift cannot be attributed solely to real-call data.

**Auditory Reference (PersonaPlex `440 Hz` pure-tone sentinel + real Mandarin speech, `3.20 s`, shared gain `0.923913`; lower volume first)**: In [ch11_10_personaplex_440hz_prefill.wav](../codes/chapters/ch11/audio/ch11_10_personaplex_440hz_prefill.wav), left ear plays the `440 Hz` pure tone across `[0.00–1.50 s]` (full-track `-13.18 dBFS`) while right ear plays real female voice prompt and silent role read (full-track `-16.73 dBFS`); after a real-male left-ear query `[1.65–2.45 s]`, right ear replies at `2.52 s` (a scripted `70 ms` gap illustrating mechanism only, not hardware benchmarking).

<a name="sec-9-3-3"></a>

### 9.3.3 `[★★ Second-Pass Advanced]` Quantitative Anatomy of PersonaPlex KV Pinning & 440 Hz Sentinel

Once a call exceeds window capacity $W$, a FIFO sliding window evicts prefix $[0, S_p)$ completely, dropping prompt attention to zero. KV pinning permanently locks the first $S_p$ slots to preserve persona over endless conversations, trading away active dialogue memory to $W - S_p$ slots. Full index equations, prompt-attention approximations, and `440 Hz` narrowband spectral separation (Eqs. `9-15` to `9-18`) are folded below; first-pass readers may jump straight to Figure 48:

<details data-pdf-mode="open-compact">
<summary>Expand §9.3.3 Advanced Derivation: KV Pinning Attention Retention and 440 Hz Sentinel Separation (Eqs. 9-15 to 9-18)</summary>

Let $\mathcal{I}_t$ ($|\mathcal{I}_t|\le W$) denote visible 0-based KV indices at discrete step $t$, with prefix length $S_p \in \mathbb{Z}_+$ and total window capacity $W \in \mathbb{Z}_+$. After prompt prefill ($t \ge S_p$), FIFO and KV-pinned visible sets are:

$$\mathcal{I}_t^{\mathrm{FIFO}} = \big\{\max(0,\, t - W + 1),\dots, t\big\}, \qquad \mathcal{I}_t^{\mathrm{pin}} = \underbrace{\{0,\dots, S_p - 1\}}_{\text{pinned prompt sink}} \cup \underbrace{\big\{\max(S_p,\, t - (W - S_p) + 1),\dots, t\big\}}_{\text{sliding dialogue window}} \tag{9-15}$$

Single-head scaled dot-product attention weight $a_{t,j} \in [0,1]$ and total prompt attention mass $\alpha_{\mathrm{prompt}}(t) \in [0,1]$ follow:

$$a_{t,j} = \frac{\exp\!\big(\mathbf{q}_t^\top \mathbf{k}_j / \sqrt{d_h}\big)}{\sum_{m \in \mathcal{I}_t} \exp\!\big(\mathbf{q}_t^\top \mathbf{k}_m / \sqrt{d_h}\big)}, \qquad \alpha_{\mathrm{prompt}}(t) = \sum_{j \in \mathcal{I}_t \cap [0, S_p)} a_{t,j} \tag{9-16}$$

Here $\mathbf{q}_t \in \mathbb{R}^{d_h}$ is the step-$t$ query vector, $\mathbf{k}_j, \mathbf{k}_m \in \mathbb{R}^{d_h}$ are key vectors for visible slots $j, m \in \mathcal{I}_t$, and $d_h \in \mathbb{Z}_+$ is head dimension ($\sum_{j \in \mathcal{I}_t} a_{t,j} = 1$). Whenever $0 < S_p < W$, FIFO first evicts a prompt slot at $t = W$ and finishes full eviction at $t = W + S_p - 1$ ($\alpha_{\mathrm{prompt}}^{\mathrm{FIFO}} \equiv 0$). Applying a uniform-score approximation—replacing all $S_p$ prompt dot products with their group mean $\mu_p \in \mathbb{R}$ and all $W - S_p$ dialogue dot products with $\mu_d \in \mathbb{R}$, then dividing top and bottom by $S_p \exp(\mu_p)$—gives the KV-pinned prompt attention mass $\alpha_{\mathrm{prompt}}^{\mathrm{pin}}(t) \in (0,1)$:

$$\alpha_{\mathrm{prompt}}^{\mathrm{pin}}(t) \approx \frac{S_p \exp(\mu_p)}{S_p \exp(\mu_p) + (W - S_p)\exp(\mu_d)} = \frac{1}{1 + \frac{W - S_p}{S_p}\exp(\mu_d - \mu_p)} > 0 \tag{9-17}$$

- **Numerical check (`E09-11`)**: Take $S_p = 16,\ W = 64,\ d_h = 32$. Inside the window ($t=24, 63$), both policies match identically (attention `0.718616 / 0.302610`, cosine `0.978935 / 0.870378`). Past eviction ($t=80$ and `239`), FIFO attention collapses to `0.0` and persona cosine drops to `-0.121553` (`0.014141`), whereas KV pinning holds `0.323659` (`0.271385`) and preserves cosine at **`0.865233`** (**`0.877110`**); Eq. (9-17) group-mean estimate `0.3054` matches closely (toy $\mu_p=1.5,\ \mu_d=0$ gives `0.599`). Degenerate check: $S_p=0$ or $W\to\infty$ makes both policies identical.

**`440 Hz` sentinel spectral separation**: `440 Hz` (A4) sits inside Mimi's core vocal passband so band-limiting preserves it, yet as a narrowband sinusoid it separates sharply from broadband speech and room noise. On a Hann-windowed power spectrum $P(f) \ge 0$, define narrowband concentration $C_{440}$ and Wiener spectral flatness $\mathrm{SF}$—**$\mathrm{SF}$ is literally the geometric mean divided by the arithmetic mean** across all frequency bins ($\exp(\frac{1}{F}\sum \ln P)$ on top, $\frac{1}{F}\sum P$ on bottom). Flat white noise spreads energy evenly so both means match ($\mathrm{SF} \to 1$), whereas a single `440 Hz` spike drags the geometric mean near zero ($\mathrm{SF} \to 0$):

$$C_{440} = \frac{\sum_{|f - 440| \le 20} P(f)}{\sum_{f} P(f)}, \qquad \mathrm{SF} = \frac{\exp\!\left(\frac{1}{F}\sum_{f} \ln\bigl(P(f) + \epsilon\bigr)\right)}{\frac{1}{F}\sum_{f} P(f) + \epsilon} \tag{9-18}$$

Here $f$ is discrete bin center frequency (`Hz`), $F \in \mathbb{Z}_+$ is total one-sided DFT bins, and $\epsilon = 10^{-18}$ prevents zero-division; the numerator sums power across `[420, 460] Hz` ($\pm 20\ \mathrm{Hz}$ around `440 Hz`), producing dimensionless $C_{440}, \mathrm{SF} \in [0,1]$. The table below compares all three `E09-12` signals (whistling near `440 Hz` also yields high concentration, so power spectrum alone cannot certify prefill state before encoding):

| Signal Type | `440 Hz` Concentration $C_{440}$ | Wiener Flatness $\mathrm{SF}$ | Pedagogical Gate Prob | Physical Spectral Signature |
|---|---|---|---|---|
| **`440 Hz` pure-sine sentinel** | **`0.999999`** | **`0.000000`** | **`0.000611`** | Energy packed into one spike; geometric mean near `0` |
| **Room Gaussian noise** ($\sigma=0.003$) | `0.003730` | `0.574560` | `0.845765` | Energy spread across all bins; geometric approaches arithmetic |
| **`130 Hz` harmonic speech** | `0.000272` | `0.033996` | — (normal voice) | Spiky harmonic comb, but outside the `440 Hz` band |

</details>

![Figure 48 PersonaPlex-7B hybrid system prompt, permanent KV cache pinning, and 440 Hz sine sentinel mechanism](../figures_en/fig48_ch09_personaplex_kv_prefill.png)

**How to read Figure 48 in three steps**: (1) In panel `(a)` at $W=2048,\ S_p=300,\ 12.5\ \mathrm{Hz}$, FIFO eviction runs from `(2048-300)/12.5 = 139.84 s` to `163.84 s` (curves are simulated illustrations); (2) Panel `(b)` separates the experimental build (`70 ms / 0.99`) from the public release (`170 ms / 0.91`), both beating the `200 ms` line; (3) Failure boundary—longer prefixes shrink direct dialogue slots (leaving only `1,748` slots here), so structured facts like order IDs still evict past `1,748` frames and require external state lookup (Chapter 10).

<a name="sec-9-3-4"></a>

### 9.3.4 MiniCPM-o 4.5 (`arXiv:2604.27393`): 9B Edge Omni-Flow 1 Hz Proactive TDM

Moshi and PersonaPlex handle bidirectional speech only. On edge devices (`<12 GiB` memory) that must watch live video, listen to speech, and speak proactively at once, half-duplex omni models block incoming video frames while generating replies. OpenBMB's **MiniCPM-o 4.5** (9B, `Apache-2.0`) combines **SigLIP2** (`1 fps` compressed to `64` visual tokens/s), **Whisper-medium** ($5\times$ downsampled to `10` audio tokens/s), a unified **Qwen3-8B** backbone, and a decoupled **CosyVoice2** head (`~0.3B`, `25 Hz` single FSQ codebook $3^8=6{,}561$ asynchronously synthesizing `24 kHz` speech).

Its core **Omni-Flow 1 Hz Proactive TDM** slices wall-clock time into $\Delta T = 1.0\ \mathrm{s}$ macro-slots (sub-slot boundaries are not disclosed in the paper). Regardless of prior playback, every 1-second boundary appends the current audiovisual packet $\mathbf{I}_k = [\langle\mathrm{vis}\rangle, \mathbf{V}_k, \langle\mathrm{aud}\rangle, \mathbf{A}_k]$ (fixed `64 + 10 + 2 = 76` tokens) into backbone KV cache without blocking. The backbone then emits one `1 Hz` proactive gate $g_k$: `<LISTEN>` stays silent or halts playback immediately, while `<SPEAK>` emits a text chunk for the asynchronous speech head to render `25` FSQ tokens, freeing the backbone for next second's $\mathbf{I}_{k+1}$.

$$\mathcal{S}_{1:K} = \Big[\, \mathbf{I}_1,\; \mathbf{O}_1,\; \mathbf{I}_2,\; \mathbf{O}_2,\; \dots,\; \mathbf{I}_K,\; \mathbf{O}_K \,\Big], \qquad g_k \in \big\{\langle\mathrm{SPEAK}\rangle,\; \langle\mathrm{LISTEN}\rangle\big\} \tag{9-19}$$

| Symbol | Role | Plain Explanation | Dimension, Unit & Domain |
|---|---|---|---|
| $\mathcal{S}_{1:K}$ | State | Strictly interleaved $K$-second unified sequence in backbone KV cache | Token sequence alternating perception packets and output blocks |
| $\mathbf{I}_k$ | Input | Audiovisual perception packet bundled during second $k$ | Fixed `76` tokens (`64` vision + `10` audio + `2` delimiters) |
| $\mathbf{O}_k$ | Output | Backbone output block at second $k$ (gate only, or gate plus text) | `1` token for `LISTEN`, `1 + 5` tokens for `SPEAK` in our worked trace |
| $g_k$ | Control | Binary `1 Hz` proactive speak/listen gating token at second $k$ | Value in `{"<SPEAK>", "<LISTEN>"}` |

Picture a 3-second kitchen scene: second 1 shows gentle steam $\to$ `76` perception tokens + `<LISTEN>`; second 2 catches the kettle whistle $\to$ `<SPEAK>` proactively alerts "The water is boiling"; second 3 hears "Got it, turning it off" $\to$ $\mathbf{I}_3$ flips back to `<LISTEN>` and cuts playback. The mini-ledger below lays out `E09-13`'s 6-second sequence `[LISTEN, LISTEN, SPEAK, SPEAK, LISTEN, SPEAK]` (`LISTEN` adds `76 + 1 = 77` KV tokens, `SPEAK` adds `76 + 1 + 5 = 82` KV tokens, and async FSQ tokens stay outside backbone KV):

| Second $k$ | Gate $g_k$ | Backbone KV Delta (Percept + Gate + Text) | Cumulative KV | Async FSQ Speech Tokens |
|---|---|---|---|---|
| `1` | `<LISTEN>` | `76 + 1 + 0 = 77` | `77` | `0` |
| `2` | `<LISTEN>` | `76 + 1 + 0 = 77` | `154` | `0` |
| `3` | `<SPEAK>` | `76 + 1 + 5 = 82` | `236` | `25` |
| `4` | `<SPEAK>` | `76 + 1 + 5 = 82` | `318` | `25` |
| `5` | `<LISTEN>` | `76 + 1 + 0 = 77` | `395` | `0` |
| `6` | `<SPEAK>` | `76 + 1 + 5 = 82` | **`477`** | `25` (6 s total **`75`**) |

At a `50%` speaking duty cycle, backbone growth averages `(77 + 82) / 2 × 60 =` **`4,770` tokens/min** (versus Moshi's `750` slots/min, trading extra budget for live `1 fps` vision) and fits `<12 GiB` edge memory with sliding-window management (Chapter 14 and [`HB-04`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md)).

> **Failure Boundary**: Compressing the TDM period toward $\Delta T \to 80\ \mathrm{ms}$ inflates visual token rates by $12.5\times$ and blows past edge memory. Conversely, fast voice-only calls without a sub-slot interrupt fast path suffer up to `1.0 s` slot-boundary quantization lag when braking playback.

![Figure 117 Comparison of Moshi synchronous dual-stream clock versus MiniCPM-o 4.5 1 Hz proactive time-division multiplexing (TDM)](../figures_en/fig117_concept_moshi_minicpm_tdm.png)

**How to read Figure 117 in three steps**: (1) Panel `(a)`'s `12.5 Hz (80 ms)` lockstep grid uses `7B Temporal + 6L Depth` to push theoretical latency to `160 ms`; (2) Panel `(b)`'s `1 Hz` TDM macro-cycle packs vision, audio, and gate tokens into one stream driving a light async TTS head under **`<12 GiB`** VRAM; (3) Selection boundary is clear—pick left for `80 ms` phone-grade voice barge-in, pick right for edge see-and-speak proactive assistants.

<a name="sec-9-3-5"></a>

### 9.3.5 Five Open-Source Full-Duplex Timing Paradigms & Late-2026 Frontier

When a listener changes plans mid-playback, which computations continue and which outputs must pause? Aligning the remaining three open-source architectures and late-2026 frontiers on one timeline begins with explicit WAN jitter absorption. **SyncLLM** (`arXiv:2409.15594`, Meta AI & UW) adapts Llama-3-8B to predict $L_a$ future wall-clock chunks of length $T_c \in [160, 240]\ \mathrm{ms}$ for both speakers. Think of lookahead buffer $L_a T_c$ as **one-way pantry rations** stocked at the client: as long as those rations last past one-way network transit ($\mathrm{RTT}/2$) plus server inference ($T_{\mathrm{infer}}$), the next chunk arrives before playback runs dry; rearranging and multiplying by `2` gives the max glitch-free round-trip time $\mathrm{RTT}_{\max}$:

$$L_a \cdot T_c \ge \frac{\mathrm{RTT}}{2} + T_{\mathrm{infer}} \implies \mathrm{RTT}_{\max} = 2\big(L_a T_c - T_{\mathrm{infer}}\big) \tag{9-20}$$

| Symbol | Role | Plain Explanation | Dimension, Unit & Domain |
|---|---|---|---|
| $L_a$ | Control | Number of future dual-speaker chunks predicted ahead | Positive integer, typically `1` or `2` chunks |
| $T_c$ | Structural | Wall-clock duration of one synchronous audio chunk | Scalar, $\mathrm{ms}$, typically `160–240 ms` |
| $\mathrm{RTT},\ \mathrm{RTT}_{\max}$ | Physical/Target | WAN round-trip latency and max glitch-free RTT ceiling | Scalar, $\mathrm{ms}$, one-way modeled as $\mathrm{RTT}/2$ |
| $T_{\mathrm{infer}}$ | Physical | Server inference time per chunk | Scalar, $\mathrm{ms}$, must stay below $L_a T_c$ |

> **30-Second Sanity Check**: Per `E09-14`, take $T_c = 200.0\ \mathrm{ms}$ and $T_{\mathrm{infer}} = 45.0\ \mathrm{ms}$. At $L_a = 1$, $\mathrm{RTT}_{\max} = 2(200 - 45) = \mathbf{310.0\ \mathrm{ms}}$; if cross-oceanic RTT climbs to `420.0 ms`, one-way latency plus inference reaches `255.0 ms`, causing **`55.0 ms`** of audio underrun. Raising lookahead to $L_a = 2$ lifts the glitch-free ceiling to **`710.0 ms`** (`0.0 ms` underrun) at the cost of `1` extra chunk (`200 ms`) of interactive lag.

> **Failure Boundary**: Increasing $L_a$ to absorb high RTT linearly slows perceived reaction to genuine barge-ins. When network jitter exceeds `400 ms` yet agile interruption is required, deploy regional edge POPs or local outpost gating instead (Chapter 10).

The remaining open-source timing paradigms cover distinct engineering niches:

1. **Freeze-Omni (`2411.00774`) & FlexDuo (`2502.13472`) — L1 Frozen Backbone & Pluggable Sidecar**: Freeze-Omni keeps LLM weights completely frozen during training ($\nabla_{\theta_{\mathrm{LLM}}}\mathcal{L}=\mathbf{0}$, meaning backpropagation never computes or updates any text-backbone parameter) and gates speaking via a 3-way hidden-state classifier. Even with untouched text weights, upstream ASR noise still affects answers, so validation must compare clean text, clean audio, and noisy audio. FlexDuo adds an external `Idle` state and semantic completeness buffer, cutting false interruptions by `24.9%` on Fisher.
2. **SALMONN-omni (`2505.17060`, L2 Codec-Free Continuous Block Streaming)**: Bypasses discrete RVQ codebooks by connecting streaming continuous speech latents directly to Llama-3-8B and a continuous synthesizer, unifying turn-taking, backchannels, echo suppression, and barge-in via a learnable `thinking` state.
3. **NemotronLabs VoiceChat (11B, `2609.21967`) & X-Live Dual (`2612.14829`) — Parallel Tool Channels**: VoiceChat pairs an auxiliary FastConformer transcript path with parallel speech and function-call prediction, using a `1,100 ms` hold filler to shrink `1,580 ms` serial lookup dead air to `480 ms` (or `300 ms` if dispatched during first-packet wait). X-Live Dual shares 44 frozen layers and splits the final 4 layers across dialogue and tool adapters; because both branches generate concurrently without seeing each other's latest tokens, verifying a mid-call pivot ("change Friday to Saturday") requires checking the actual backend request and returned date rather than trusting verbal confirmation alone.
4. **Late-2026 Compact Full-Duplex & Text-Only Training Directions**: On the compact edge front, **`Duplex-Qwen3-4B`** (`arXiv:2612.28729`) investigates full-duplex dialogue on a `4B` backbone; on the training front, late-December 2026 preprint ***Imagining*** (`arXiv:2612.38500`, `2026-12-21..24`) explores steering streaming omni interaction via text-only training recipes (all benchmark figures for both preprints remain bound to their respective paper tables).

<details data-pdf-mode="open-compact">
<summary>Advanced Equation: VoiceChat Parallel Tool Filler Dead-Air Model (Eq. 9-21)</summary>

Once first-packet wait $T_{\mathrm{TTFP}}$ finishes, the system plays a transitional filler of duration $T_{\mathrm{hold}}$ concurrently with a backend tool call of duration $T_{\mathrm{tool}}$, yielding user-perceived dead air:

$$\Delta_{\mathrm{dead\text{-}air}}^{\mathrm{parallel}} = T_{\mathrm{TTFP}} + \max\!\big(0,\; T_{\mathrm{tool}} - T_{\mathrm{hold}}\big) \tag{9-21}$$

Plugging in `E09-15` ($T_{\mathrm{tool}}=1{,}400\ \mathrm{ms},\ T_{\mathrm{TTFP}}=180\ \mathrm{ms},\ T_{\mathrm{hold}}=1{,}100\ \mathrm{ms}$): serial blocking leaves `1,580.0 ms` of silence, whereas Eq. (9-21) cuts parallel dead air to **`480.0 ms`** (`69.62%` reduction). Dispatching the tool during first-packet wait trims the residual to `120 ms` (`300 ms` total); always audit production logs for the actual tool dispatch timestamp.

</details>

![Figure 9-SVG-1: Side-by-side timeline comparison of five open-source full-duplex timing paradigms](../figures_en/svg/svg_ch09_duplex_paradigms.svg)

**Three questions to read Figure 9-SVG-1**:

1. **Which five open-source paradigms share this `0–1,000 ms` linear timeline (1:1 with Table 9-1 below)?** Top to bottom: `① Freeze-Omni` (L1 zero text weight drift + dual buffers and 3-state head, `370–953 ms`), `② Moshi / PersonaPlex-7B` (L2 `12.5 Hz` parallel dual streams + Inner Monologue, PersonaPlex release `170 ms` / experimental `70 ms`), `③ SyncLLM` (L2 `200 ms` wall-clock lookahead slots), `④ MiniCPM-o 4.5` (L2 `1 Hz` audiovisual TDM macro-slices + `<SPEAK>/<LISTEN>` gate, `<12 GiB` edge), and `⑤ SALMONN-omni / VoiceChat` (L2 codec-free thinking state and parallel tool smooth turns).
2. **After the red dashed user barge-in line at `t = 400 ms`, how does each track yield and pivot?** Freeze-Omni detects barge-in via its dual buffer and 3-state head before writing a fresh frozen-LLM reply; Moshi / PersonaPlex-7B yields within `70/170 ms` and pivots via Inner Monologue; SyncLLM switches at slot 3 end and answers in slot 4; MiniCPM-o 4.5 triggers `<LISTEN>` via its fast interrupt path before interleaving a new `<SPEAK>` slice; SALMONN-omni / VoiceChat pivots through `thinking` or concurrent tool dispatch into a smooth new turn.
3. **What engineering selection rule does this figure ground?** Choose Freeze-Omni to preserve an existing text LLM untouched; Moshi / PersonaPlex-7B for sub-`200 ms` phone-grade barge-in; SyncLLM to absorb high WAN RTT; MiniCPM-o 4.5 for `<12 GiB` edge see-and-speak assistants; and SALMONN-omni / VoiceChat for low Pause TOR, high backchannel resumption, and concurrent tool calls.

**Table 9-1: Core Representatives Across Five Open-Source Full-Duplex Timing Paradigms.** For the full 20+ model lineage—including dGSLM, FlexDuo, Fun-Audio-Chat-Duplex, StepAudio 3 RT, and the 268-repo screening—see the [Ecosystem Dashboard](../site_en/ecosystem.html) and [`HB-02`](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md).

| Representative Model (Source) | Paradigm & Backbone | Core Clock / Control Mechanism | Key Metrics / Traits | Open License |
|---|---|---|---|---|
| **Freeze-Omni** (`2411.00774`) | L1 hidden sidecar · frozen Qwen2 | 3-way hidden-state head ($\nabla_{\theta_{\mathrm{LLM}}}\mathcal{L}=\mathbf{0}$) | Post-barge-in coherence `3.62/5` | Research open (non-commercial weights) |
| **Moshi / PersonaPlex-7B** (`2410.00037` / `2602.06053`) | L2 `12.5 Hz` lockstep · 7B + Mimi | 17-stream lockstep + Inner Monologue; PersonaPlex adds hybrid prompt & KV pin | Moshi `160 ms` floor / `~200 ms` live; PersonaPlex release **`170 ms`** (exp. `70 ms`) | CC-BY-4.0 / `MIT` + NVIDIA Open |
| **SyncLLM** (`2409.15594`) | L2 wall-clock chunks · Llama-3-8B | `160–240 ms` chunks predicting $L_a$ dual lookahead blocks | Natively absorbs WAN RTT jitter | Research open |
| **MiniCPM-o 4.5** (`2604.27393`) | L2 proactive TDM · 9B audiovisual | Omni-Flow `1 Hz` audiovisual slices + `<SPEAK>/<LISTEN>` gate | `<12 GiB` edge see-and-speak | **`Apache-2.0`** |
| **SALMONN-omni / VoiceChat (11B)** (`2505.17060` / `2609.21967`) | L2 codec-free continuous / parallel tool channel | Dynamic `thinking` latent / dedicated parallel tool track | VoiceChat Pause TOR **`0.153`**, BC Resumption **`93%`** | Open repo / `OpenMDW v1.1` |

> **Cross-Chapter Boundary (Full-Duplex RL Alignment)**: SFT alone struggles to balance pause restraint against agile yielding. **DuplexPO** (`arXiv:2607.07148`) decouples timing and semantic rewards via factorized preference optimization, pushing interruption yield to `98.7%–100%`. Full RL derivations reside in [Chapter 13 §13.3](13_audio-reinforcement-learning.md#sec-13-3) and [Appendix C §23.1](23_appendix-advanced-math.md#sec-23-1).

---

<a name="sec-9-4"></a>

## 9.4 `[★★ Second-Pass Advanced]` Continuous-Time Markov Turn Hazards & Voice Activity Projection (VAP)

A discrete five-state FSM ships quickly, yet asking **"at millisecond $t$ into a pause, how do the competing probabilities of user continuation vs. system takeover evolve continuously?"** calls for **Continuous-Time Markov Chains (CTMCs)** and self-supervised **Voice Activity Projection (VAP)**. The core intuition is **racing random alarm clocks**: dual-channel activity simplifies to four states (mutual silence, user only, system only, double-talk), and each state hangs an independent exponential alarm clock toward every reachable neighbor at hazard rate $\lambda_{ij}$—the higher the rate, the more impatient the clock, and whichever rings first dictates the next jump. VAP then trains a neural network on live prosody to forecast all 256 joint states over the next `2.0 s`.

![Figure 9-SVG-2 Four-State CTMC Hazard Loop and VAP 256-State Non-Uniform Window Encoding](../figures_en/svg/svg_ch09_ctmc_vap_windows.svg)

**Two questions to read Figure 9-SVG-2**:

1. **How does panel `(a)`'s four-state rate loop read off the `0.222 s` silence dwell and `66.7%` system takeover?** Two arrows leave top node `0:(0,0)` Mutual Silence: `3.0 s^-1` to System Only and `1.5 s^-1` to User Only, giving total exit rate `4.5 s^-1` and mean sojourn `1/4.5 = 0.222 s`. In this two-clock race, system takeover wins with probability `3.0 / 4.5 = 66.7%`; similarly, bottom node `3:(1,1)` Double-Talk exits at `5.0 s^-1`, with user barge-in winning `2.8 / 5.0 = 56.0%` and mutual drop at dashed $\lambda_{30} = 0.2$.
2. **How does panel `(b)` pack the next `2.0 s` into `0..255` and split it into `115 / 26 / 115` states?** Four bins grow from `0.2` to `0.4`, `0.6`, and `0.8 s`—fine near $t$ for crisp immediate handoffs, wider farther out for macro floor trends. User bits occupy low bits `0..3` and system bits occupy high bits `4..7`, so system-only activity in the last three bins encodes to $s = 224$; duration-weighted sums partition all 256 states into `115` Hold, `26` Tie, and `115` Shift states (`P_shift = 0.9074` vs. `P_hold = 0.0570` in `E09-18`).

All equations, four-timestamp evolution tables, and 8-bit hand calculations sit in the drawer below (semigroup convergence and inhomogeneous integrals continue in [Appendix C §23.5](23_appendix-advanced-math.md#sec-23-5)):

<details data-pdf-mode="open-compact">
<summary>Expand §9.4 Complete Derivation: Four-State CTMC Generator, Matrix-Exponential ODE, and 256-State VAP Projection (Eqs. 9-22 to 9-25)</summary>

**Part 1 · Four-State Generator Matrix $\mathbf{Q}$ & Alarm-Race Hand Check (Eq. 9-22, `E09-17`)**: Define states `0=(0,0)` mutual silence, `1=(1,0)` user only, `2=(0,1)` system only, and `3=(1,1)` double-talk, with transition rate matrix $\mathbf{Q} \in \mathbb{R}^{4\times 4}$ (units $\mathrm{s}^{-1}$):

$$
\mathbf{Q} = \begin{pmatrix}
-4.5 & 1.5 & 3.0 & 0.0 \\
1.6 & -2.0 & 0.0 & 0.4 \\
1.4 & 0.0 & -2.2 & 0.8 \\
0.2 & 2.8 & 2.0 & -5.0
\end{pmatrix} \tag{9-22}
$$

Off-diagonal entries $Q_{ij} = \lambda_{ij} \ge 0\ (i \ne j)$ represent instantaneous transition hazard rates (alarm clock speeds, $\mathrm{s}^{-1}$), and diagonal entries satisfy $Q_{ii} = -\sum_{j \ne i} Q_{ij} \le 0$ so every row sums to `0` (total exit rate $-Q_{ii}$). Expected sojourn times $\mathbb{E}[T_i] = 1/(-Q_{ii})$ compute directly: mutual silence `0.222222 s` (matching the `200 ms` TRP), user only `0.500000 s`, system only `0.454545 s`, double-talk `0.200000 s`. First-jump competing risks $R_{ij}=Q_{ij}/(-Q_{ii})$ (which alarm rings first) give: from mutual silence, system takeover `3.0/4.5 = 0.666667` vs. user continuation `0.333333`; from double-talk, user barge-in win `2.8/5.0 = 0.560000`, backchannel pass-through `0.400000`, and mutual drop `0.040000`.

**Part 2 · Kolmogorov Forward Equation & Matrix-Exponential Solution (Eqs. 9-23 to 9-24)**: Expanding total probability over an infinitesimal increment $\delta t \to 0^+$ and taking the limit gives the linear ODE:

$$
\begin{aligned}
p_j(t + \delta t) &= p_j(t)\big(1 + Q_{jj}\delta t\big) + \sum_{i \ne j} p_i(t)\,Q_{ij}\delta t + o(\delta t), \\
\frac{d\mathbf{p}(t)}{dt} &= \lim_{\delta t \to 0^+} \frac{\mathbf{p}(t + \delta t) - \mathbf{p}(t)}{\delta t} = \mathbf{p}(t)\,\mathbf{Q}.
\end{aligned} \tag{9-23}
$$

Just as the scalar ODE $\mathrm{d}p/\mathrm{d}t = qp$ solves to $p(0)e^{qt}$, replacing scalar $q$ with the $4\times 4$ matrix $\mathbf{Q}$ defines the matrix exponential $\exp(t\mathbf{Q})$ via the same Taylor series, giving the unique solution:

$$\mathbf{p}(t) = \mathbf{p}(0)\exp(t\mathbf{Q}) = \mathbf{p}(0)\sum_{m=0}^{\infty} \frac{t^m}{m!}\,\mathbf{Q}^m \tag{9-24}$$

Here $t \ge 0$ is continuous time (`s`), $\delta t > 0$ is an infinitesimal time increment (`s`), and $o(\delta t)$ satisfies $\lim_{\delta t \to 0^+} o(\delta t)/\delta t = 0$. State distribution $\mathbf{p}(t) = [p_0(t), p_1(t), p_2(t), p_3(t)] \in \mathbb{R}^{1\times 4}$ is explicitly a **row vector** ($p_j(t) \ge 0$, $\sum_{j=0}^{3} p_j(t) = 1$), so both the ODE and exponential act by right-multiplication $\mathbf{p}(t)\mathbf{Q}$ and $\mathbf{p}(0)\exp(t\mathbf{Q})$.

Starting from mutual silence $\mathbf{p}(0)=[1,0,0,0]$, the first-order approximation gives $\mathbf{p}(0)(\mathbf{I}+0.1\mathbf{Q})=[0.55,0.15,0.30,0]$. Distinguish two closely related numbers at $t = 0.10\ \mathrm{s}$: exact **point occupancy** in system-only is **`0.2182`** (`0.218172`), whereas the cumulative probability of making a **first jump** from silence into system-only within `100 ms` is $\int_0^{0.1}3e^{-4.5u}\mathrm{d}u = \mathbf{0.2416}$ (`0.241581`). **The `0.0234` gap comes from secondary jumps**: some trajectories enter system-only before `0.10 s` and then jump again (back to silence or into double-talk) before $t = 0.10\ \mathrm{s}$, so they no longer occupy system-only at that instant. The table below tracks all four timestamps (conservation error `3.77e-15`, central-difference ODE residual `1.45e-9`):

| Timestamp $t$ | `0:(0,0)` Silence | `1:(1,0)` User Only | `2:(0,1)` System Only | `3:(1,1)` Double-Talk |
|---|---|---|---|---|
| `0.10 s` | `0.6607` | `0.1109` | **`0.2182`** | `0.0103` |
| `0.20 s` | `0.4724` | `0.1711` | **`0.3278`** | `0.0287` |
| `0.50 s` | `0.2739` | `0.2420` | **`0.4146`** | `0.0695` |
| `2.00 s` (near steady) | `0.2295` | `0.2908` | **`0.3933`** | `0.0863` |

Degenerate check: a 2-state chain $\mathbf{Q}_2=\begin{pmatrix}-a&a\\b&-b\end{pmatrix}$ has closed form $p_0(t)=\frac{b+ae^{-(a+b)t}}{a+b}$, matching the numerical solver to 6 decimal places at $t=0.40\ \mathrm{s}$.

**Part 3 · 256-State Joint VAP Projection (`arXiv:2205.09812`, Eq. 9-25)**: VAP partitions the upcoming `2.0 s` into 4 growing non-uniform bins (`0.2 / 0.4 / 0.6 / 0.8 s`—tight near $t$ for immediate handoff precision, wider farther out for macro floor trends) and encodes both speakers' 8 bits under one joint 256-way Softmax, avoiding 8 independent Sigmoids that misestimate mutual exclusion without manual turn labels.

User bins take the low 4 bits ($2^0\dots 2^3$, spanning `0..15`), while system bins shift up by 4 bits—multiplying by $16 = 2^4$—to form one unique integer $s=\sum_{k=0}^3 2^k(u_k+16v_k) \in \{0,\dots,255\}$. For example, in Figure 9-SVG-2(b), silent user $u=(0,0,0,0)$ with system active on the last three bins $v=(0,1,1,1)$ evaluates by hand to $s = 0 + 16\times(2^1 + 2^2 + 2^3) = 16\times(2+4+8) = \mathbf{224}$ (likewise user last three = `14`, system all four = `240`, system first three = `112`, user first three/all four = `7`/`15`). Comparing duration-weighted active time partitions all 256 states into `115` shift states, `115` hold states, and `26` tie states; in its Figure 4a binary SHIFT/HOLD test, the original paper restricts each side to 4 single-speaker states with the last two bins active:

$$P_{\mathrm{shift}}(t) = \sum_{s \in \mathcal{S}_{\mathrm{sys}>\mathrm{usr}}} p_{\mathrm{VAP}, s}(t), \qquad P_{\mathrm{hold}}(t) = \sum_{s \in \mathcal{S}_{\mathrm{usr}>\mathrm{sys}}} p_{\mathrm{VAP}, s}(t) \tag{9-25}$$

Here $u_k, v_k \in \{0, 1\}\ (k \in \{0, 1, 2, 3\})$ denote binary user and system activity in future bin $k$; $p_{\mathrm{VAP}, s}(t) \in [0, 1]$ is the joint Softmax probability of state $s \in \{0, \dots, 255\}$ at time $t$ ($\sum_{s=0}^{255} p_{\mathrm{VAP}, s}(t) = 1$); and $|\mathcal{S}_{\mathrm{sys}>\mathrm{usr}}| = |\mathcal{S}_{\mathrm{usr}>\mathrm{sys}}| = 115$ (plus `26` ties), yielding $P_{\mathrm{shift}}(t), P_{\mathrm{hold}}(t) \in [0, 1]$.

In `E09-18`, the uniform limit gives $P_{\mathrm{shift}}=P_{\mathrm{hold}}=115/256=0.449219$ and $P_{\mathrm{tie}}=26/256=0.101562$. In the TRP handoff scene, $P_{\mathrm{shift}}=\mathbf{0.907412}$ dominates $P_{\mathrm{hold}}=0.057039$ (tie `0.035549`), flipping symmetrically in the mid-clause hold scene with exact sum `1.000000`.

- **Failure boundary**: Homogeneous CTMCs assume memoryless exponential sojourn times, whereas real utterance durations follow unimodal log-normal distributions. They are therefore valid for sub-second local hazard analysis, while production forecasting relies on neural networks emitting time-varying rates.

</details>

<a id="omni-mini-6"></a>

> **Omni-Mini Zero-GPU Checkpoint 6 / 9 (Day 9 · Full-Duplex Five-State FSM & Schmitt Hysteresis Gating)**: Continuing from [Station 5](06_multistream-omni-architectures.md#omni-mini-5), first explore hesitation, backchannel, and barge-in boundaries in [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en), then run `.venv/bin/python -m codes.chapters.ch11.chapter11_experiments --exercise E09-05` to verify the reference trace, and implement `todo_e11_02_vad_schmitt_hysteresis` and `todo_e11_05_duplex_five_state_fsm` in `codes/chapters/ch11/student/stubs.py` (test with `--mode student --check-student`). Once green, proceed to [Chapter 10 · Station 7](10_voice-agent-engineering.md#omni-mini-7) for played-millisecond rollback.

---

<a name="sec-9-5"></a>

## 9.5 Full-Duplex Quantitative Frontier, Licensing & Zero-GPU Exercises

<a name="sec-9-5-1"></a>

### 9.5.1 Full-Duplex-Bench Frontier, the Realization Gap & Late-2026 Benchmark Calibration

Following the book's eight-element benchmark protocol, **Table 9-2a** and **Table 9-2b** summarize matched-protocol results from **Full-Duplex-Bench v1 / v1.5** (`arXiv:2503.04721`, `2507.23159`; FDB v2 `2510.07838` and FDB v3 `2604.04847` full tables live in [Chapter 15](15_evaluation-benchmarks-selection.md) and [`HB-06`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)). Both tables strictly separate PersonaPlex **experimental** and **release** builds and distinguish FDB v1 backchannel takeover (`BC TOR`) from v1.5 backchannel continuation (`BC Resumption`).

**Table 9-2a: Pause Restraint and Backchannel Naturalness (lower takeover, higher resumption is better)**

| Model | Primary Source & Build | Synth. Pause TOR $\downarrow$ | CANDOR Pause TOR $\downarrow$ | BC TOR $\downarrow$ / BC JSD $\downarrow$ | FDB v1.5 BC Continuation $\uparrow$ |
|---|---|---|---|---|---|
| **dGSLM** (textless baseline) | FDB v1 (`2503.04721`) | `0.934` | `0.935` | `0.691` / `0.934` | — |
| **Moshi (7B)** | FDB v1 (`2503.04721`) | `0.985` | `0.980` | `1.000` / `0.957` | — |
| **Freeze-Omni** | FDB v1 (`2503.04721`) | `0.642` | `0.481` | `0.636` / `0.997` | — |
| **Gemini Live** (v1 legacy baseline) | FDB v1 (`2503.04721`) | `0.255` | `0.310` | **`0.091`** / `0.896` | — |
| **PersonaPlex Experimental** | [Table 2](https://arxiv.org/html/2602.06053v1#S3.T2) | `0.584` | `0.662` | `0.327` / `0.649` | `41.8%` (BC-Through) |
| **PersonaPlex Release** | [Table 6](https://arxiv.org/html/2602.06053v1) | `0.358` | `0.431` | `0.273` / `0.662` | — |
| **NemotronLabs VoiceChat (11B)** | [Report Tables 1–2](https://arxiv.org/html/2609.21967v2) | **`0.153`** | **`0.255`** | — / — | BC Resumption **`93.0%`** |

**Table 9-2b: Smooth Turn-Taking, Interruption Yield, and Post-Interruption Coherence**

| Model | Smooth Turn TOR $\uparrow$ | Smooth Latency (s) $\downarrow$ | Interruption TOR $\uparrow$ | Post-Int. GPT-4o (0–5) $\uparrow$ | Interruption Latency (s) $\downarrow$ |
|---|---|---|---|---|---|
| **dGSLM** (textless baseline) | `0.975` | `0.352` | `0.917` | `0.201` | `2.531` |
| **Moshi (7B)** | `0.941` | `0.265` | **`1.000`** | `0.765` | **`0.257`** |
| **Freeze-Omni** | `0.336` | `0.953` | `0.867` | `3.615` | `1.409` |
| **Gemini Live** (v1 legacy baseline) | `0.655` | `1.301` | `0.891` | `3.376` | `1.183` |
| **PersonaPlex Experimental** | `0.992` | **`0.070`** | `1.000` | `4.210` | `0.400` |
| **PersonaPlex Release** | `0.908` | `0.170` | `0.950` | `4.290` | `0.240` |
| **NemotronLabs VoiceChat (11B)** | `0.815` | `0.448` | **`1.000`** | **`4.330`** | `0.480` |

![Figure 49 Full-Duplex-Bench Pareto frontier across turn latency, pause restraint (Pause TOR), and interruption response](../figures_en/fig49_ch09_fullduplex_bench_frontier.png)

**How to read Figure 49 in three steps**:

1. **Read panel `(a)`'s two-axis Pareto frontier**: Horizontal axis is smooth turn latency (farther left is faster), vertical axis is `1 - Pause TOR` (higher is more restrained), bubble size encodes post-interruption coherence, and the dashed green curve links non-dominated models (Figure 49 and `E09-16` use PersonaPlex experimental `0.070 s / 0.584` and round VoiceChat `0.815` to `0.82`).
2. **Compare the six 4-metric bar clusters in panel `(b)`**: Each group displays CANDOR pause restraint (gold), smooth takeover (blue), interruption yield (green), and coherence divided by 5 (red); dGSLM and Moshi score high on blue/green yet collapse on gold/red.
3. **Re-check the frontier under the release checkpoint**: Swapping in PersonaPlex public release (`0.170 s / 0.358`) stays faster than VoiceChat but cuts in more during pauses and no longer meets a `<100 ms` latency bar.

**What is the "Realization Gap"?** Lu et al. (`arXiv:2606.19453`) use this term for full-duplex dialogue's defining deployment bottleneck: **models that appear well-mannered on isolated metrics or offline synthetic clips still trade off low latency, pause restraint, post-barge-in coherence, and multi-turn memory in live conversation.** The tables above make this concrete: Moshi (7B) hits `1.000` Interruption TOR in `0.257 s`, yet cuts into `0.985 / 0.980` of synthetic/CANDOR pauses and scores just `0.765 / 5.0` on post-interruption GPT-4o coherence. Conversely, legacy Gemini Live v1 holds pauses (`0.255`) and coherence (`3.376`) far better at the cost of `1.301 s` smooth latency, while VoiceChat leads pause restraint (`0.153`) and coherence (`4.330`) at `448 ms` smooth latency.

Acoustic mismatch between synthetic training clips and real calls deepens this gap. To close it, ICASSP HumDial (`arXiv:2604.21406`) evaluates overlaps and barge-ins on real dual-channel human calls; **Talking Turns** (`2503.01174`) measures transition quality and awkward silence; **WildTurn** (`2608.28630`) releases `~2,981` hours of real stereo dialogue plus a proactive turn controller; and *ConversationalVoice* (`2609.08147`) examines data properties of separated/reconstructed dialogue (downstream training gains remain to be verified).

**Commercial API & `Tau3-Voice` Calibration Notes (as of `2026-12-25`)**:

- **New commercial true full-duplex baseline (distinct from legacy Table 9-2)**: On `2026-12-16`, Google DeepMind launched **`gemini-live-1`** (production default with 95% implicit context caching) alongside native true full-duplex audiovisual sibling **`gemini-live-duplex-1`** on Live Interactions `v1beta`—billed per second across dual meters plus hidden thinking tokens (`USD 0.09/min` audio-only, `USD 0.105/min` audiovisual, `USD 0.02/min` standby). Do not conflate it with early-2025 `Gemini Live (v1)` in Table 9-2.
- **Never mix `user_simulator` versions across `Tau3-Voice / Tau2-Voice`**: Multi-turn duplex tool benchmarks differ by **user simulator (`user_simulator`) version** and suite. Under **`user_sim_v1.1`**, `Ava Zero` scores `91.0%` (EN three domains; `86.0%` across 6 languages) and `phonic-1.1` reaches `89.9%`. Under **`user_sim_v1.0`**, scores read `gpt-live-1` (`81.7%`), retired `grok-voice-think-fast-1.0` (`67.3%`, retired `2026-10-14`—never transplant to active `Grok Voice 3.0`), `Qwen3.5-Omni-Plus-Realtime` (`53.7%`), `Gemini 3.1 Flash Live Preview` (`43.8%`), `gpt-realtime-2` (`42.4%`), and cascade baseline (`31.2%`). Meanwhile, `gemini-4-live`'s `79.6%` (`0.39 s` TTFA) comes from Google's standalone `Tau Voice v2` suite. Never rank scores across mismatched simulators (full split matrix in [Chapter 15](15_evaluation-benchmarks-selection.md) and the [Ecosystem Dashboard](../site_en/ecosystem.html)).

<a name="sec-9-5-2"></a>

### 9.5.2 Four-Layer Open-Source Licensing Pitfalls & Chapter Failure Boundaries

Assembling a production full-duplex stack requires auditing code, weights, training data, and platform lock-in together (full book ledger in [Chapter 15 §15.5](15_evaluation-benchmarks-selection.md#sec-15-5); table maps directly to `E09-18`):

| Component | Core Role | Code / Weight License | Production Compliance Verdict |
|---|---|---|---|
| **Silero VAD** | Acoustic VAD (`~1.9 MiB`) | `MIT` / `MIT` | **Unencumbered commercial top pick**, zero telemetry or lock-in |
| **FireRedVAD** (`2603.10420`) | `0.6M` DFSMN VAD (`97.57%` F1) | `Apache-2.0` / `Apache-2.0` | **Unencumbered commercial top pick**, clean drop-in for TEN VAD |
| **Daily Smart-Turn v3** | Waveform-native EOT (`7.6 MiB INT8`, 23 langs) | `BSD-2-Clause` / `BSD-2-Clause` | **Unencumbered commercial top pick**, independent of LiveKit |
| **Fish `realtime1-mini-atd`** | `320 ms` chunk audio ATD (`2612.21921`) | **FACL v1.0/1.1** | **Restricted commercial**: free `< USD 500k` revenue, bars Hosted Services |
| **LiveKit Turn Detector** | Text EOT (`378 MiB INT8`) | `Apache-2.0` / **LiveKit restricted** | **Platform lock-in risk**: restricted to LiveKit Agents only |
| **TEN VAD / TEN Turn Detection** | `10 ms` VAD & 3-way turn detector | **Apache-2.0 + non-OSI riders** | **Anti-compete & device limits**: bars consumer device/Agora competition; legal review |
| **NVIDIA PersonaPlex-7B** | Zero-shot voice/role dual-stream model | `MIT` / **NVIDIA Open Model License** | **Commercial-friendly** (retain Moshi/Mimi CC-BY-4.0 attribution) |
| **NVIDIA VoiceChat (11B)** | Parallel tool dual-stream (`2609.21967`) | Open code / **`OpenMDW v1.1`** | **Research-leaning open weights**: distinct from PersonaPlex; review before shipping |
| **MiniCPM-o 4.5 (9B)** | `<12 GiB` edge 1 Hz audiovisual duplex | `Apache-2.0` / `Apache-2.0` | **Commercial-friendly**, ideal for edge/on-prem audiovisual assistants |

The summary below captures one falsifiable failure boundary and mitigation for each of the chapter's six core mechanisms:

| Mechanism | Operating Assumption | One-Sentence Falsifiable Failure Boundary | Engineering Alternative / Mitigation |
|---|---|---|---|
| **Fixed VAD hangover timer** | Solo clear reading or simple commands | When end-of-turn and thinking pauses overlap in `300–650 ms`, no fixed timer achieves both `<15%` false cutoffs and `<300 ms` delay | Add waveform-native EOT (Smart-Turn v3) or Eq. (9-7) adaptive window |
| **Two-state `LISTEN/SPEAK`** | Strict half-duplex commands without backchannels | `200–400 ms` affirmations ("mm-hmm") cause `100%` false halts, while mid-clause pauses force collisions | Upgrade to 5-state FSM (`WAIT` + `DUAL`, Eqs. 9-3 to 9-4) |
| **Speakerphone barge-in without AEC** | Headphones or acoustic isolation | Speaker leakage above `-15 dB` drives continuous self-interruption loops during pure echo | Insert AEC3/NLMS at hardware boundary (Chapter 10 §10.3.3) + Background Voice Cancellation (BVC) |
| **Writing history by generation progress** | Generation strictly lockstep with playback | `RTF = 0.15` synthesizing 8 s interrupted at 2 s (`80 ms` flush) plays 5/18 words, injecting `72.22%` phantom context if logged raw | Client played-ms rollback (Chapter 10 §10.3.2) or Self-Listening (Eq. 9-8) |
| **FIFO sliding-window dual-stream** | Short calls with total frames $< W$ | Global step $W + S_p - 1$ evicts the entire prompt, collapsing prompt attention to zero | PersonaPlex permanent KV pinning (Eq. 9-15) + external state store |
| **Tool calls without parallel track** | Chit-chat or zero external lookups | Serial `>1 s` API calls inside time-locked audio leave `>1.5 s` dead air | DuplexSLA 3-channel, VoiceChat parallel track, or Chapter 10 dual-brain |

<a name="sec-9-5-3"></a>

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

Streaming TTS at $\mathrm{RTF} = 0.15$ synthesizes an `18`-word English reply lasting $T_{\mathrm{audio}} = 8{,}000.0\ \mathrm{ms}$; the first `5` words finish by `1,980 ms`, while word `6` has midpoint `2,090 ms`. The user interrupts at $t_{\mathrm{barge}} = 2{,}000.0\ \mathrm{ms}$ with queue flush latency $t_{\mathrm{flush}} = 80.0\ \mathrm{ms}$. Using these two self-contained rules (client protocol details in [Chapter 10 §10.3.2](10_voice-agent-engineering.md#sec-10-3-2)):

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

With $W=64,\ S_p=16,\ d_h=32$ (seed `911`, `personaplex_kv_pinning_attention`), compare prompt attention mass and persona cosine at $t\in\{24, 63, 80, 239\}$ via Eqs. (9-15)–(9-17).

- **Reference Answer**: In-window $t=24, 63$ match (`0.718616 / 0.302610` attention, `0.978935 / 0.870378` cosine). Past eviction ($t=80, 239$), FIFO drops to **`0.0`** attention and **`-0.121553` / `0.014141`** cosine, while KV pinning holds **`0.323659` / `0.271385`** and **`0.865233` / `0.877110`** cosine (step `64` leaves 15 slots, step `79` evicts all; pinning 56 slots leaves only 8 dialogue slots).

<a id="e09-12"></a>

#### E09-12: `[Challenge ★ · Zero-GPU]` PersonaPlex 440 Hz Pure-Sine User Sentinel Spectral Separation

Run `personaplex_440hz_sentinel_separation` at `16 kHz`, `0.32 s` (seed `912`) and evaluate Eq. (9-18) $C_{440}$, $\mathrm{SF}$, and pedagogical gate cut-in probability ($z=1.8-4\min(r/0.15,1)-5.2C_{440}$) across `440 Hz` pure sine, Gaussian noise ($\sigma=0.003$), and `130 Hz` harmonic speech.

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

Given Eqs. (9-22)–(9-24) with exit rates `4.5, 2.0, 2.2, 5.0 s^-1` (silence-to-system `3.0`, overlap-to-user `2.8`) and $\mathbf{p}(0)=(1,0,0,0)$, compute sojourn times and competing risks by hand, then verify $t\in\{0.10, 0.20, 0.50, 2.00\}\ \mathrm{s}$ via `ctmc_turn_hazard_evolution`.

- **Reference Answer**: Sojourns **`0.222222 / 0.500000 / 0.454545 / 0.200000 s`**; competing risks: system takeover **`0.666667`**, user barge-in win **`0.560000`** (`100 ms` first-jump to system `0.241581` vs. point occupancy `0.218172`). Trajectory: `0.10 s` `[0.660697, 0.110862, 0.218172, 0.010270]`, `0.20 s` `[0.472378, 0.171111, 0.327806, 0.028706]`, `0.50 s` `[0.273903, 0.241990, 0.414568, 0.069540]`, `2.00 s` `[0.229548, 0.290836, 0.393325, 0.086290]`; conservation error `3.77e-15`, ODE residual `1.45e-9`.

<a id="e09-18"></a>

#### E09-18: `[Challenge ★ · Zero-GPU + Compliance]` VAP 256-State Conservation & Commercial License Screening

(1) Run `vap_projection_probabilities` (logits $1.1 S_{\mathrm{sys}} - 1.2 S_{\mathrm{usr}}$ and mirrored case under Eq. 9-25); (2) screen 6 components (`Silero-VAD`, `TEN-VAD`, `LiveKit-Turn-Detector`, `Smart-Turn-v3`, `PersonaPlex-7B`, `MiniCPM-o-4.5`) for commercial deployment free of anti-compete and platform lock-in.

- **Reference Answer**: (1) Exact sum **`1.000000`**; TRP scene yields $P_{\mathrm{shift}}=\mathbf{0.907412}$, $P_{\mathrm{hold}}=0.057039$ (tie `0.035549`), mirroring cleanly in the hold scene; (2) excluding non-OSI anti-compete `TEN-VAD` and platform-locked `LiveKit-Turn-Detector` leaves 4 compliant picks: **`Silero-VAD`**, **`Smart-Turn-v3`**, **`PersonaPlex-7B`**, and **`MiniCPM-o-4.5`** (see also `FireRedVAD` and `OpenMDW v1.1` / `FACL` boundaries in §9.5.2).

</details>

> **Next Chapter Navigation**: With full-duplex turn dynamics, the five-state FSM, and interruption physics in hand, continue directly to **[Chapter 10: End-to-End Voice Agent Engineering & Cost Economics](10_voice-agent-engineering.md)** to build WebRTC/SIP packet-loss resilience, client AEC3, played-millisecond rollback, and the three-track cost ledger (online RL interruption calibration continues in [Chapter 13 §13.3.1 DuplexPO](13_audio-reinforcement-learning.md#sec-13-3-1)).

---

## Further Reading & Core References

1. Sacks, H., Schegloff, E. A., & Jefferson, G. (1974). *A Simplest Systematics for the Organization of Turn-Taking for Conversation*. *Language*, 50(4), 696–735.
2. Stivers, T., Enfield, N. J., Brown, P., et al. (2009). *Universals and Cultural Variation in Turn-Taking in Conversation*. *PNAS*, 106(26), 10587–10592.
3. Levinson, S. C. (2016). *Turn-Taking in Human Communication — Origins and Implications for Language Processing*. *Trends in Cognitive Sciences*, 20(1), 6–14.
4. Westhausen, N. L., & Meyer, B. T. (2020). *DTLN* (`arXiv:2005.07551`); *DTLN-aec* (`arXiv:2010.14337`).
5. Ekstedt, E., & Skantze, G. (2020). *TurnGPT* (`arXiv:2010.10874`); (2022). *Voice Activity Projection* (VAP, Interspeech 2022, `arXiv:2205.09812`).
6. Schröter, H., et al. (2021–2023). *DeepFilterNet 1/2/3* (`arXiv:2110.05588`, `2205.05474`, `2305.08227`).
7. Nguyen, T. A., et al. (2023). *dGSLM* (*TACL*, `arXiv:2203.16502`); Ma, Z., et al. (2024). *LSLM* (`arXiv:2408.02622`).
8. Veluri, B., et al. (2024). *SyncLLM* (EMNLP 2024, `arXiv:2409.15594`).
9. Défossez, A., Mazaré, L., Orsini, M., et al. (Kyutai) (2024). *Moshi* (`arXiv:2410.00037`); Royer, A., et al. (2025). *MoshiVis* (`arXiv:2503.15633`); Labiausse, T., et al. (2025). *Hibiki* (`arXiv:2502.03382`).
10. Wang, X., et al. (2024). *Freeze-Omni* (`arXiv:2411.00774`); Liao, B., et al. (2025). *FlexDuo* (`arXiv:2502.13472`); Xie, Z., & Wu, C. (2024). *Mini-Omni2* (`arXiv:2410.11190`); Zhang, Q., et al. (2024). *OmniFlatten* (`arXiv:2410.17799`); Fu, C., et al. (2025). *VITA-1.5* (`arXiv:2501.01957`).
11. Li, M., et al. (2025). *Mind the Gap! Static and Interactive Evaluations of Large Audio Models* (ACL 2025, `arXiv:2502.15919`); Arora, S., et al. (2025). *Talking Turns* (`arXiv:2503.01174`).
12. Lin, G.-T., et al. (2025–2026). *Full-Duplex-Bench* (`arXiv:2503.04721`); *v1.5* (`arXiv:2507.23159`); *v2* (ACL 2026, `arXiv:2510.07838`); *v3* (`arXiv:2604.04847`).
13. Yu, W., et al. (2024–2025). *SALMONN-omni* (`arXiv:2411.18138`; NeurIPS 2025, `arXiv:2505.17060`); Zhang, S., et al. (2025). *Stream-Omni* (`arXiv:2506.13642`); Lu, X., et al. (2025). *DuplexMamba* (`arXiv:2502.11123`); Shi, Y., et al. (2025). *Voila* (`arXiv:2505.02707`).
14. Agrawal, V., et al. (Meta) (2025). *Seamless Interaction* (`arXiv:2506.22554`); Tongyi Fun Team (2025). *Fun-Audio-Chat* (`arXiv:2512.20156`).
15. Roy, R., Raiman, J., Lee, S.-g., et al. (NVIDIA) (2026). *PersonaPlex: Voice and Role Control for Full Duplex Conversational Speech Models* (`arXiv:2602.06053`).
16. FireRedTeam (2026). *FireRedASR2S / FireRedVAD* (`arXiv:2603.10420`).
17. Cui, J., Xu, B., Wang, C., et al. (OpenBMB) (2026). *MiniCPM-o 4.5* (`arXiv:2604.27393`).
18. Wang, C., et al. (2026). *ICASSP 2026 HumDial Challenge* (`arXiv:2604.21406`); He, R. Y., et al. (2026). *ConversationalVoice* (`arXiv:2609.08147`); Pan, T., et al. (2026). *WildTurn* (`arXiv:2608.28630`).
19. Zhang, H., et al. (2026). *DuplexSLA* (`arXiv:2605.20755`); Lu, J., et al. (2026). *Speaking While Listening: A Survey of Full-Duplex Spoken Dialogue Systems* (EMNLP 2026, `arXiv:2606.19453`); Li, Y., et al. (2026). *DuplexPO* (`arXiv:2607.07148`).
20. Zhou, X., et al. (2026). *Self-Listening* (`arXiv:2609.05592`); Lin, B., et al. (StepFun) (2026). *StepAudio 3 Realtime* (`arXiv:2609.14005`); Balam, J., et al. (NVIDIA NemotronLabs) (2026). *NemotronLabs VoiceChat* (`arXiv:2609.21967`); Zhou, Z., et al. (2026). *AdaptDuplex* (`arXiv:2609.29217`).
21. Bian, Y., et al. (2026). *Speculative Listening* (`arXiv:2611.06982`).
22. X-Live Team (2026). *X-Live: Concurrent Speaking and Acting in Real-Time Voice Agents* (`arXiv:2612.14829`); Fish Audio (2026). *Fish Audio Automatic Turn Detection Technical Report* (`arXiv:2612.21921`, `fishaudio/realtime1-mini-atd`).
23. Late-2026 frontier preprints and official commercial baselines (as of `2026-12-25`): *Duplex-Qwen3-4B* (`arXiv:2612.28729`); *Imagining* (`arXiv:2612.38500`); Google AI Developers (`gemini-live-1` & `gemini-live-duplex-1`, 2026-12-16).
