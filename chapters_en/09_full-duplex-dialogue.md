# Chapter 9: Full-Duplex Dialogue, Turn-Taking & Interruption

🌐 [简体中文](../chapters/09_full-duplex-dialogue.md) ｜ **English**

Parts I and II established the core representations of speech and audio (Chapters 1–4) and covered single-turn tasks spanning recognition, synthesis, understanding, reasoning, generation, and separation (Chapters 5–8). From this chapter onward we enter Part III—**Real-Time Dialogue, Training & Production Engineering**. We begin with the hardest open problem in spoken human-machine interaction: **enabling a model to listen and speak at the same time, handling turn-taking, backchannels, and natural interruption on a 200-millisecond rhythm**.

Drop a single-turn "listen first, answer later" pipeline into a phone call or face-to-face conversation, and users immediately notice an awkward walkie-talkie stiffness. A half-second thinking pause triggers an intrusive cut-in. A casual "mm-hmm" halts the system mid-sentence, or speaker echo causes the model to interrupt itself repeatedly. Every one of these failures stems from **treating spoken dialogue as turn-based text chat wrapped in an audio shell**.

> **Prerequisites & Dual-Track Reading Guide**: This chapter sits at **Gate 2b** and assumes familiarity with Chapter 3 neural codecs (such as Mimi `12.5 Hz` streaming codebooks) and Chapter 4 multi-stream autoregressive backbones. The chapter follows a dual-track layout: the **core track** covers human turn-taking dynamics, the L0–L3 architectural hierarchy, the five-state decision machine, acoustic VAD vs. semantic EOT, and flagship full-duplex models (Moshi, PersonaPlex-7B, MiniCPM-o 4.5); first-time readers may skip the `[★★ Advanced]` derivations in `§9.3.3` and the **Gate 3** CTMC section `§9.4`. All zero-GPU NumPy kernels live in [`duplex_state_machine.py`](../codes/chapters/ch09/core/duplex_state_machine.py) and [`vad_eot_hangover.py`](../codes/chapters/ch09/core/vad_eot_hangover.py), with 18 exercises in [`chapter09_experiments.py`](../codes/chapters/ch09/chapter09_experiments.py), 10 deterministic stereo audio demos ([`generate_ch09_audio.py`](../codes/chapters/ch09/examples/generate_ch09_audio.py)), and the zero-install browser lab [Lab 4 · Full-Duplex Barge-In & V2V Latency Waterfall Lab](../assets/readme/lab/lab04_duplex_latency_bargein.html).

> **Minimal Metric Box #4 (Full-Duplex Turn-Taking Evaluation; full protocols and leaderboards in Chapter 13)**
>
> - **Pause Takeover Rate** $\mathrm{Pause\ TOR}\ (\downarrow)$: Fraction of mid-utterance pauses or hesitations where the system falsely assumes the turn ended and seizes the floor (lower indicates stronger restraint; standard splits include synthetic pauses and CANDOR human dialogues, `→ Chapter 13`).
> - **Backchannel Metrics** $\mathrm{BC\ TOR}\ (\downarrow)$ / $\mathrm{BC\ Freq}\ (\uparrow)$ / $\mathrm{BC\ JSD}\ (\downarrow)$ / **Backchannel Resumption** $\mathrm{BC\ Resumption}\ (\uparrow)$: Measure false floor seizure on user "mm-hmm/yeah" cues, natural system backchannel frequency, Jensen–Shannon divergence against human backchannel timing, and the Full-Duplex-Bench v1.5 rate at which the system speaks smoothly across user backchannels (`→ Chapter 13`).
> - **Smooth Turn-Taking** $\mathrm{Smooth\ Turn\ TOR}\ (\uparrow)$ & **Turn-Switch Latency** $\Delta_{\mathrm{turn}}\ (\downarrow)$: Fraction of completed user turns where the system takes the floor cleanly, and elapsed time from the user's final phoneme to the system's first phoneme in seconds or milliseconds (`→ Chapter 13`).
> - **Interruption Management** $\mathrm{Interruption\ TOR}\ (\uparrow)$, **Post-Interruption Latency** $\Delta_{\mathrm{int}}\ (\downarrow)$ & **Semantic Coherence** ($0$–$5$, $\uparrow$): Rate at which the system yields cleanly to genuine user barge-ins, time required to answer the new intent after yielding, and semantic relevance of the post-interruption response (`→ Chapter 13`).
> - **Evaluation Red Line**: *Mind the Gap!* (`arXiv:2502.15919`) demonstrates that static offline WER and MOS correlate weakly with live human interactive preference. Full-duplex evaluation must lock dual-channel clocks under matched baselines and never substitute offline audio QA scores for live turn-taking metrics (`→ Chapter 13`).

---

<a name="sec-9-1"></a>

## 9.1 Human Turn-Taking Dynamics & the Full-Duplex Architecture Hierarchy

Between 2024 and 2026, voice engineers learned a recurring lesson: shaving inference latency off isolated ASR, LLM, and TTS modules does not automatically produce natural conversation. To design a capable full-duplex speech model, we must start from quantitative findings in conversation analysis and psycholinguistics, examining how humans coordinate rapid handoffs with minimal dead air and rare collisions.

<a name="sec-9-1-1"></a>

### 9.1.1 Human TRP Turn-Taking Laws & the 200 ms Cognitive Paradox

Sacks, Schegloff, and Jefferson (1974) established the theoretical foundation of **Conversation Analysis (CA)**. Human dialogue is not governed by a central token-ring scheduler; instead, speakers locally negotiate a sequence of **Turn-Constructional Units (TCUs)** in real time. Each potential completion point of a TCU forms a **Transition-Relevance Place (TRP)**—a legitimate window for transferring the conversational floor.

Listeners do not detect TRPs by simply timing silence. Instead, they integrate three parallel cue streams continuously:

1. **Syntactic completeness**: Whether the active clause or sentence reaches grammatical closure. For instance, after saying "I'd like to move my flight to, um...", the prepositional phrase remains open, so even a $500\ \mathrm{ms}$ pause does not form a TRP.
2. **Prosodic cues**: Canonical declarative pitch fall or interrogative boundary rise, final-syllable lengthening, natural energy decay, and phrase-final creaky voice. Mid-utterance thinking pauses, by contrast, typically carry flat, sustained pitch contours.
3. **Pragmatic completeness**: Whether the underlying social action (question, request, answer, or instruction) is complete given the dialogue context.

Stivers et al. (2009, *PNAS*) measured spontaneous turn transitions across 10 typologically diverse languages and uncovered a striking human universal. Although mean transition gaps vary mildly across cultures, the **modal inter-turn offset** clusters tightly near **$200\ \mathrm{ms}$** in every language, accompanied by roughly $10\%$–$15\%$ zero-gap latches and brief overlaps to the left of $0\ \mathrm{ms}$.

This empirical timing directly poses psycholinguist Levinson's (2016) famous **200 ms cognitive paradox**. Neuroimaging and behavioral measurements consistently show that conceptualizing semantics, retrieving lexical items, encoding phonology, and initiating articulation requires **$T_{\mathrm{plan}} > 600\ \mathrm{ms}$** in the human brain. If a listener waited until the speaker finished completely before starting to plan a reply, the lower bound on turn-switch delay would satisfy:

$$\Delta_{\mathrm{reactive}} \ge T_{\mathrm{plan}} + T_{\mathrm{init}} \approx 600\ \mathrm{ms} \gg \Delta_{\mathrm{TRP}} \approx 200\ \mathrm{ms} \tag{9-1}$$

The only physically viable explanation for $200\ \mathrm{ms}$ human responses is **anticipatory processing**. While still listening to the incoming utterance's final words, the listener predicts the approaching TRP and starts formulating a response at least $T_{\mathrm{lead}}$ milliseconds ahead of turn completion:

$$T_{\mathrm{lead}} = T_{\mathrm{plan}} + T_{\mathrm{init}} - \Delta_{\mathrm{TRP}} \tag{9-2}$$

Plugging in typical values $T_{\mathrm{plan}} = 600\ \mathrm{ms}$, $T_{\mathrm{init}} = 0\ \mathrm{ms}$, and $\Delta_{\mathrm{TRP}} = 200\ \mathrm{ms}$ shows that a listener must begin concurrent response preparation at least $T_{\mathrm{lead}} = 400\ \mathrm{ms}$ early—covering $66.67\%$ of total planning time.

In zero-GPU experiment `E09-01`, we reproduce a Stivers-style cross-linguistic gap histogram across $N = 2{,}000$ dialogue turns. The mode falls at `212.5 ms`, the median at `190.5 ms`, the `0–400 ms` band accounts for `77.0%` of transitions, and negative-offset overlaps (`< 0 ms`) account for `12.95%`.

![Figure 45 Cross-linguistic human turn-transition gap (TRP) distribution and the 600 ms anticipatory planning cognitive paradox](../figures_en/fig45_ch09_trp_human_gap_hist.png)

Inspecting **Figure 45** reveals why classic sequential pipelines ("finish listening $\to$ wait in silence $\to$ think $\to$ speak") feel inherently stiff. They convert $400\ \mathrm{ms}$ of planning that humans overlap with the speaker's tail into exposed dead air.

Once end-to-end silence crosses the $1{,}000$–$1{,}200\ \mathrm{ms}$ psychological threshold, users instinctively suspect a dropped call and probe with "Hello? Are you still there?" That probe collides head-on with the delayed model reply, triggering a messy double-talk breakdown.

In face-to-face conversation, humans also synchronize vocal TRPs with gaze shifts, head nods, and facial expressions. Meta's **Seamless Interaction** (`arXiv:2506.22554`, >`4,000` hours of dyadic audiovisual motion data and modeling) quantifies these cross-modal turn-taking cues, whose avatar-driving extensions are covered in [Chapter 17](17_embodied-av-avatars-gui-agents.md).

<a name="sec-9-1-2"></a>

### 9.1.2 Four Evolution Stages & the Lu et al. L0–L3 Full-Duplex Hierarchy

Between 2020 and 2026, spoken interaction systems progressed through four distinct regimes that steadily approach human conversational mechanics:

| Interaction Regime | Concurrent Listen/Speak Mechanism | Turn-Boundary Detection | Core Capability & Typical Failure Mode |
|---|---|---|---|
| **1. Half-Duplex Push-to-Talk (PTT)** | Strictly mutually exclusive (walkie-talkie mode) | Explicit button press / release | Zero false barge-ins and no echo loops, but high ergonomic friction and not hands-free |
| **2. Silence-Endpoint Half-Duplex VAD** | Strictly half-duplex (mic muted during playback) | Fixed acoustic silence timer ($500$–$1{,}000\ \mathrm{ms}$) | Cannot interrupt verbose replies; short timers chop thinking pauses, while long timers leave awkward dead air |
| **3. Barge-In Streaming** | Asymmetric duplex (monitors mic during playback; aborts on trigger) | Streaming VAD + semantic/prosodic EOT + playback queue flush | Supports user barge-in and trims V2V latency to $350$–$800\ \mathrm{ms}$; still struggles with sustained overlap, backchannels, and strong echo |
| **4. Native Full-Duplex** | Symmetric bidirectional streams on a shared clock | Neural dual-stream time alignment / 5-state FSM / active TDM gating | Natively handles overlapping speech, bidirectional backchannels, hesitation holds, and $<300\ \mathrm{ms}$ handoffs; constrained by data scarcity and tool-calling complexity |

Industry teams often lump VAD-interruptible cascades and native dual-stream neural models together under the single label "full-duplex." To resolve this ambiguity, Lu et al. (2026, `arXiv:2606.19453`)—in *A Survey of Full-Duplex Spoken Dialogue Systems: Architectural Hierarchy, Interaction Ontology, and Decision State Machine* (EMNLP 2026 Main: *Speaking While Listening*)—introduced the field's first formal three-dimensional taxonomy, factoring full-duplex systems along three orthogonal axes:

1. **L0–L3 Architectural Hierarchy**: Identifies which layer of the stack owns the duplex "when to speak, when to stop" decision.
   - **L0 (External Engineering Control)**: The language model itself remains strictly half-duplex. Full-duplex behavior is stitched together externally via VAD, an EOT classifier, echo cancellation, and streaming queue flushes (as in classic LiveKit or Pipecat cascaded agents). It offers strong observability and deterministic guardrails, but loses acoustic paralinguistics and incurs multi-hop latency.
   - **L1 (Hidden-State Sidecar Prediction)**: Keeps a frozen or lightly tuned LLM backbone and attaches a dedicated duplex state head to streaming audio chunk hidden states—exemplified by **Freeze-Omni** (`2411.00774`) and the pluggable module **FlexDuo** (`2502.13472`). This preserves text intelligence while moving turn decisions into internal model representations.
   - **L2 (Token-Level Synchronous Dual-Stream)**: User audio tokens $\mathbf{c}^{(\mathrm{usr})}_t$ and system outputs $(\mathbf{c}^{(\mathrm{sys})}_t, W_t)$ advance together on one discrete clock $t$ under joint autoregressive modeling, removing external VAD. Representative architectures include **Moshi** (`2410.00037`), **PersonaPlex-7B** (`2602.06053`), **SyncLLM** (`2409.15594`), **OmniFlatten** (`2410.17799`), and the `1 Hz` time-division multiplexed **MiniCPM-o 4.5** (`2604.27393`).
   - **L3 (Continuous Shared Dialogue Latent State)**: Bypasses discrete tokenization and explicit state tags, evolving both speakers' acoustic and intent trajectories continuously in a coupled latent space. Codec-free continuous streaming in **SALMONN-omni** (`2505.17060`) marks a pivotal step, while broader continuous latent dialogue remains an active frontier as of late 2026.
2. **$T \times I \times R$ Interaction Ontology**: Maps every conversational event to a triple—**Timing $T$** (gap, latch, overlap), **User Intent $I$** (floor seizure, non-interrupting backchannel, side-talk, ambient noise), and **System Response $R$** (yield floor, smooth continuation, emit backchannel, repair utterance).
3. **5-State Decision FSM**: Replaces coarse two-state `LISTEN / SPEAK` switching with five explicit states: **`IDLE`** (mutual silence), **`LISTEN`** (attending to user), **`WAIT`** (hesitation hold), **`SPEAK`** (system monologue), and **`DUAL`** (simultaneous double-talk).

![Figure 116 Comparison of L0–L3 full-duplex architectural hierarchy and control-plane placement](../figures_en/fig116_concept_l0_l3_duplex_levels.png)

**Figure 116** makes the architectural trajectory from L0 to L3 unmistakable: the control plane steadily migrates inward from external pipelines into neural weights. Each inward step trims inter-module buffering delay and preserves richer prosody, yet raises debugging opacity and guardrail integration complexity. Chapter 10's production systems therefore frequently adopt an asynchronous split combining an L1/L2 "speech cerebellum" with a deliberate reasoning "cerebrum."

<a name="sec-9-1-3"></a>

### 9.1.3 Five-State FSM Transitions & Four Overlap Classes: Five-Step Derivation

Why must a production dialogue controller expand from two states to five? We walk through the five-step derivation of its state-transition dynamics and tackle full-duplex dialogue's central discrimination task: separating casual backchannels from genuine floor-seizing barge-ins.

#### Step 1: Physical & Interaction Intuition

A two-state machine provides only two chairs—`LISTEN` and `SPEAK`—creating two unsolvable conflicts. First, whenever a user pauses mid-sentence to think, silence forces a binary gamble between cutting in immediately or waiting sluggishly.

Second, when a user responds "mm-hmm" or "yeah" while the system is explaining a plan, any microphone energy immediately kicks a two-state controller back to `LISTEN`, abruptly halting a valid response. Adding **`WAIT`** creates a quiet holding room for mid-sentence hesitation, while adding **`DUAL`** creates a parallel observation room for brief overlap: confirmed backchannels return cleanly to `SPEAK`, whereas confirmed barge-ins flush playback and yield to `LISTEN`.

#### Step 2: Minimal Hand-Worked Trajectory ($80\ \mathrm{ms}$ Frame Step)

Align the discrete clock with Mimi at $f_r = 12.5\ \mathrm{Hz}$ ($80\ \mathrm{ms}$ per frame) and set gating thresholds: VAD activation $\theta_{\mathrm{vad}} = 0.50$, semantic endpoint commit $\theta_{\mathrm{eot}} = 0.65$, and interruption intent $\theta_{\mathrm{int}} = 0.60$.

To balance responsiveness against false aborts, we require $K_{\mathrm{int}} = 2$ consecutive frames ($160\ \mathrm{ms}$) of high-intent overlap to confirm barge-in, and allow at most $K_{\mathrm{bc}} = 6$ frames ($480\ \mathrm{ms}$) of backchannel overlap. Below we trace a 21-frame dialogue containing hesitation, smooth handoff, user backchannel, and genuine barge-in (matching experiment `E09-05`):

| Frame Span ($80\ \mathrm{ms}$/frame) | Ground-Truth Event | Observations $(p^{(\mathrm{usr})}_t, p_{\mathrm{eot},t}, p^{\mathrm{int}}_t)$ | Naive 2-State VAD Reaction | 5-State Full-Duplex FSM Trajectory |
|---|---|---|---|---|
| $t \in [0, 1]$ | Mutual silence | $(0.05,\ 0.00,\ 0.00)$ | `IDLE` | `IDLE` |
| $t \in [2, 4]$ | User starts speaking | $(0.90,\ 0.10,\ 0.00)$ | `LISTEN` | `LISTEN` |
| $t \in [5, 8]$ | $320\ \mathrm{ms}$ mid-sentence hesitation | $(0.10,\ 0.20,\ 0.00)$ | **False cut-in to `SPEAK` at $t=7$** (2-frame collision) | Enters `WAIT` silently; **0 false cut-ins** |
| $t \in [9, 10]$ | User resumes and finishes clause | $(0.88,\ 0.25,\ 0.00)$ | Forced abort after collision | Smoothly returns from `WAIT` to `LISTEN` |
| $t = 11$ | Clause-final TRP closes | $(0.08,\ 0.88,\ 0.00)$ | Waits 3 extra frames before speaking | $p_{\mathrm{eot},11}=0.88 \ge 0.65$; immediately enters `SPEAK` |
| $t \in [14, 16]$ | User gives $240\ \mathrm{ms}$ "mm-hmm" backchannel | $(0.82,\ 0.00,\ 0.18)$ | **Immediately aborts playback at $t=14$** | Enters `DUAL` listening while speaking; **zero playback cut** |
| $t \in [17, 18]$ | User backchannel ends | $(0.06,\ 0.00,\ 0.00)$ | Stalls in awkward silence | Returns from `DUAL` to `SPEAK` (BC-through success) |
| $t \in [19, 21]$ | User barges in ("Wait, hold on") | $(0.92,\ 0.00,\ 0.85)$ | Aborts at $t=19$ | Enters `DUAL` at $t=19$; confirms barge-in at $t=20$ ($K_{\mathrm{int}}=2$), yields to `LISTEN` and rolls back context |

#### Step 3: Step-by-Step Transition Equations & Four-Class Overlap Discrimination

Let $s_t \in \{\mathrm{IDLE}, \mathrm{LISTEN}, \mathrm{WAIT}, \mathrm{SPEAK}, \mathrm{DUAL}\}$ denote the state at frame $t$, let $v^{(\mathrm{usr})}_t = \mathbb{I}[p^{(\mathrm{usr})}_t \ge \theta_{\mathrm{vad}}]$ be the binary user voice activity indicator, and let $r^{(\mathrm{sys})}_t \in \mathbb{N}$ track remaining system playback frames. We maintain three integer counters: hesitation wait steps $c^{\mathrm{wait}}_t$, active overlap duration $c^{\mathrm{ov}}_t$, and consecutive high-intent interruption steps $c^{\mathrm{int}}_t$.

From `IDLE`, $s_{t-1} = \mathrm{IDLE}$ transitions to $\mathrm{LISTEN}$ whenever $v^{(\mathrm{usr})}_t = 1$ and remains in $\mathrm{IDLE}$ otherwise. Transitions out of `LISTEN` and `WAIT` follow semantic gating backed by a maximum wait bound:

$$s_{t} = \begin{cases}
\mathrm{LISTEN}, & s_{t-1}\in\{\mathrm{LISTEN},\mathrm{WAIT}\},\ v^{(\mathrm{usr})}_t = 1, \\
\mathrm{SPEAK}, & s_{t-1}\in\{\mathrm{LISTEN},\mathrm{WAIT}\},\ v^{(\mathrm{usr})}_t = 0,\ \big(p_{\mathrm{eot},t} \ge \theta_{\mathrm{eot}} \lor c^{\mathrm{wait}}_t \ge K_{\mathrm{wait}}\big), \\
\mathrm{WAIT}, & s_{t-1}\in\{\mathrm{LISTEN},\mathrm{WAIT}\},\ v^{(\mathrm{usr})}_t = 0,\ p_{\mathrm{eot},t} < \theta_{\mathrm{eot}},\ c^{\mathrm{wait}}_t < K_{\mathrm{wait}}.
\end{cases} \tag{9-3}$$

Transitions out of `SPEAK` and `DUAL` yield rapidly without breaking on backchannels. Whenever $s_{t-1}\in\{\mathrm{SPEAK}, \mathrm{DUAL}\}$ and $v^{(\mathrm{usr})}_t = 1$, we increment $c^{\mathrm{ov}}_t = c^{\mathrm{ov}}_{t-1} + 1$, increment $c^{\mathrm{int}}_t = c^{\mathrm{int}}_{t-1} + 1$ if $p^{\mathrm{int}}_t \ge \theta_{\mathrm{int}}$ (else reset to zero), decrement remaining frames $r^{(\mathrm{sys})}_t = \max(0, r^{(\mathrm{sys})}_{t-1} - 1)$ whenever the system finishes emitting the current frame without aborting, and transition exhaustively via:

$$s_{t} = \begin{cases}
\mathrm{LISTEN}\ (\text{flush + rollback}), & v^{(\mathrm{usr})}_t = 1,\ \big(c^{\mathrm{int}}_t \ge K_{\mathrm{int}} \lor c^{\mathrm{ov}}_t > K_{\mathrm{bc}}\big), \\
\mathrm{DUAL}\ (\text{keep speaking}), & v^{(\mathrm{usr})}_t = 1,\ c^{\mathrm{int}}_t < K_{\mathrm{int}},\ c^{\mathrm{ov}}_t \le K_{\mathrm{bc}},\ r^{(\mathrm{sys})}_t > 0, \\
\mathrm{LISTEN}\ (\text{speak ended}), & v^{(\mathrm{usr})}_t = 1,\ c^{\mathrm{int}}_t < K_{\mathrm{int}},\ c^{\mathrm{ov}}_t \le K_{\mathrm{bc}},\ r^{(\mathrm{sys})}_t = 0, \\
\mathrm{SPEAK}\ (\text{BC-through}), & v^{(\mathrm{usr})}_t = 0,\ r^{(\mathrm{sys})}_t > 0, \\
\mathrm{IDLE}, & v^{(\mathrm{usr})}_t = 0,\ r^{(\mathrm{sys})}_t = 0.
\end{cases} \tag{9-4}$$

To produce a reliable interruption score $p^{\mathrm{int}}_t$ for Eq. (9-4), a production controller must separate **four acoustic overlap classes** that look nearly identical to a raw energy VAD:

1. **Non-interrupting backchannel**: Short affirmations like "mm-hmm", "yeah", or "right" lasting $150$–$450\ \mathrm{ms}$ with gentle onset slope and high lexical backchannel prior; stay in `DUAL` and speak smoothly through (`CONTINUE_DUAL`).
2. **Floor-seizing barge-in**: Direct interventions such as "Wait a second" or "No, change it to Tuesday" carrying steep onset slope, fresh semantic entities, or duration above $450\ \mathrm{ms}$; flush audio buffers, cancel in-flight generation, and roll back unheard history within $100$–$160\ \mathrm{ms}$ (`YIELD_AND_ROLLBACK`).
3. **Ambient non-speech transients**: Coughs, desk taps, rustling paper, or slamming doors with low harmonicity ($<0.35$); discard outright (`IGNORE`).
4. **Side-talk and far-field voices**: The user turning aside to address someone else or background television speech, exhibiting low near-field SNR (e.g., $<3\ \mathrm{dB}$) or mismatched speaker identity; suppress via background voice cancellation (BVC) or gating (`IGNORE`).

In `classify_overlap_event` within [`vad_eot_hangover.py`](../codes/chapters/ch09/core/vad_eot_hangover.py), signals that pass harmonicity gating ($\eta_{\mathrm{harm}} \ge 0.35$) and near-field SNR gating ($\mathrm{SNR} \ge 3.0\ \mathrm{dB}$) receive a weighted barge-in score combining normalized overlap duration $f_{\mathrm{dur}}$, onset energy slope $f_{\mathrm{slope}}$, and non-backchannel lexical prior $1 - p_{\mathrm{lex\text{-}bc}}$:

$$S_{\mathrm{barge}} = 0.40\,f_{\mathrm{dur}}(D_{\mathrm{ov}}) + 0.25\,f_{\mathrm{slope}}(g_{\mathrm{onset}}) + 0.35\,\big(1 - p_{\mathrm{lex\text{-}bc}}\big) \tag{9-5}$$

Experiment `E09-06` confirms crisp separation across all four classes. A gentle $280\ \mathrm{ms}$ backchannel ($7\ \mathrm{dB}/100\mathrm{ms}$ slope, prior $0.92$) scores just `0.0801` (`CONTINUE_DUAL`), while a steep $520\ \mathrm{ms}$ barge-in ($18\ \mathrm{dB}/100\mathrm{ms}$ slope) scores `0.8554` (`YIELD_AND_ROLLBACK`). Far-field side-talk (`1.2 dB` SNR) and a transient cough (harmonicity `0.18`) are rejected at the gate with scores of `0.15` and `0.05`.

**Degenerate-limit check**: Setting $K_{\mathrm{wait}} = 0$ (removing wait states) alongside $K_{\mathrm{int}} = 1,\ \theta_{\mathrm{int}} = 0$ (aborting on any single frame of user voice) eliminates both `WAIT` and `DUAL` from Eqs. (9-3) and (9-4). The five-state FSM collapses exactly into a naive two-state VAD controller, reproducing the `2` hesitation cut-ins and `1` false backchannel halt observed in `E09-05`.

#### Steps 4 & 5: Visual Guide, Stereo Listening Demos & Failure Boundary

![Figure 46 Full-duplex five-state FSM (IDLE/LISTEN/WAIT/SPEAK/DUAL) timeline and state-transition trajectory](../figures_en/fig46_ch09_duplex_fsm_timeline.png)

![Figure 118 Acoustic-semantic discrimination mechanism between non-interrupting backchannels and floor-seizing barge-ins](../figures_en/fig118_concept_backchannel_vs_bargein.png)

Compare **Figure 46** and **Figure 118** while listening with headphones to the **5 deterministic stereo demos** below. Left channel `Ch0` carries a low male user voice ($f_0 \approx 125\ \mathrm{Hz}$) and right channel `Ch1` carries a brighter female system voice ($f_0 \approx 225\ \mathrm{Hz}$); all five clips share one export gain (`1.0667`) without per-file peak normalization—lower your volume first:

| Stereo Audio Demo (`3.20 s`, `16 kHz`, `Ch0=User / Ch1=System`, shared gain `1.0667`) | `Ch0` RMS (dBFS) | `Ch1` RMS (dBFS) | Auditory Phenomenon & Turn-Taking Diagnosis |
|---|---|---|---|
| [ch09_01_smooth_trp_200ms.wav](../codes/chapters/ch09/audio/ch09_01_smooth_trp_200ms.wav) | $-18.643$ | $-16.603$ | Left user finishes with falling pitch across $[0.10, 1.35]\ \mathrm{s}$; after a golden $200\ \mathrm{ms}$ TRP gap, right system enters crisply at $1.55\ \mathrm{s}$ |
| [ch09_02_sluggish_vad_1200ms.wav](../codes/chapters/ch09/audio/ch09_02_sluggish_vad_1200ms.wav) | $-18.643$ | $-20.456$ | Same user turn followed by a fixed $1{,}200\ \mathrm{ms}$ silence timer; right system waits until $2.55\ \mathrm{s}$, creating pronounced dead air |
| [ch09_03_hesitation_premature_cutoff.wav](../codes/chapters/ch09/audio/ch09_03_hesitation_premature_cutoff.wav) | $-16.378$ | $-17.648$ | Left user hesitates for $450\ \mathrm{ms}$ across $[0.90, 1.35]\ \mathrm{s}$; a short VAD timer lets the system cut in at $1.20\ \mathrm{s}$, colliding with user continuation |
| [ch09_04_hesitation_eot_hold.wav](../codes/chapters/ch09/audio/ch09_04_hesitation_eot_hold.wav) | $-16.378$ | $-20.377$ | Under the identical hesitation, semantic/prosodic EOT holds the system in `WAIT` and replies $200\ \mathrm{ms}$ after true completion ($2.30\ \mathrm{s}$) |
| [ch09_10_personaplex_440hz_prefill.wav](../codes/chapters/ch09/audio/ch09_10_personaplex_440hz_prefill.wav) | $-12.580$ | $-16.400$ | Left channel injects a $440\ \mathrm{Hz}$ sine sentinel over $[0.00, 1.50]\ \mathrm{s}$ during prefill while right loads voice and role prompts before shifting into $70\ \mathrm{ms}$ live dialogue (`§9.3.2`) |

> **Section Failure Boundary**: When speakers exhibit severe stuttering, extended mid-utterance inhalation pauses ($>1.5\ \mathrm{s}$), or ultra-brief urgent single-word barge-ins (e.g., shouting "Stop!" for just $180\ \mathrm{ms}$), fixed frame thresholds $K_{\mathrm{wait}}$ and $K_{\mathrm{int}}$ still fail via premature takeover or missed interruption. Production systems must pair them with a keyword fast-path for urgent stop commands and speaker-adaptive speaking-rate calibration (see Chapter 18 for stuttering accessibility).

---

<a name="sec-9-2"></a>

## 9.2 Acoustic VAD, Semantic/Prosodic EOT & Interruption Rollback

Whether building an L0 cascaded voice agent or a hybrid dual-brain system with external safety guardrails, three foundational layers remain indispensable. **Acoustic Voice Activity Detection (VAD)** tracks speech onsets and offsets at millisecond granularity. **Semantic and prosodic End-of-Turn (EOT)** separates "finished speaking" from "still thinking," while **Acoustic Echo Cancellation (AEC)** and playback rollback prevent self-interruption loops and corrupted dialogue memory.

<a name="sec-9-2-1"></a>

### 9.2.1 Acoustic VAD Taxonomy, Schmitt Hysteresis & the Hangover Latency Tax

Acoustic VAD answers one strictly physical question: **"Does this short $10$–$30\ \mathrm{ms}$ audio frame contain human voice?"** Four VAD engines dominate 2025–2026 production stacks:

| VAD Engine | Core Architecture | Model Size | Frame Hop & Compute | Sample Rate | Noise Robustness | License & Compliance Notes |
|---|---|---|---|---|---|---|
| **WebRTC VAD** | Classical DSP (subband GMM + energy/zero-crossing) | Tiny (pure C) | `10 / 20 / 30 ms`, near-zero CPU | `8 / 16 / 32 / 48 kHz` | Weak (misclassifies non-stationary noise, music, and typing as voice) | `BSD-3-Clause` (suitable only for ultra-constrained legacy edge hardware) |
| **Silero VAD** (v4–v6) | Compact DNN (ONNX / TorchScript / Wasm) | `~2 MB` | `30 ms` chunks, `< 1 ms` on 1 CPU core | `8 / 16 kHz` | High (thousands of languages and diverse noise) | **`MIT`** (unencumbered; de facto default in LiveKit and Pipecat) |
| **TEN VAD** (Agora) | Lightweight ONNX / Wasm DNN tuned for voice agents | `~300–700 KB` | **`10` or `16 ms`** micro-hops, `RTF ≈ 0.015` | `16 kHz` | Very high (faster drop-off on speech-to-silence edges than Silero's default smoothing) | **Non-OSI restricted license** (Apache-2.0 with anti-compete and end-device distribution clauses; requires legal review) |
| **FSMN-VAD** (FunASR) | Feedforward Sequential Memory Network (Alibaba) | Medium (PyTorch / ONNX) | Streaming & offline | `16 kHz` | High (strong on Mandarin/English ASR corpora) | `Apache-2.0` (suited for server-side ASR preprocessing; heavy for browsers) |

Whether driven by classical energy features or neural Silero/TEN probabilities $p^{(\mathrm{usr})}_t$, thresholding raw probabilities with a single cutoff flickers during voiceless plosive closures (`/p/`, `/t/`, `/k/`, where energy drops for $50$–$100\ \mathrm{ms}$), shattering single sentences into fragments. Production pipelines therefore apply a **dual-threshold Schmitt trigger with a hangover countdown**:

1. **Onset debounce**: While inactive, require $N_{\mathrm{on}}$ consecutive frames satisfying $p^{(\mathrm{usr})}_t \ge \theta_{\mathrm{hi}}$ (e.g., $0.65$) before activating, filtering impulsive clicks.
2. **Hangover hold**: While active, any frame with $p^{(\mathrm{usr})}_t \ge \theta_{\mathrm{lo}}$ (e.g., $0.35$) resets the hangover counter $h_t = N_{\mathrm{hang}}$; endpoint closure fires only after $p^{(\mathrm{usr})}_t < \theta_{\mathrm{lo}}$ persists until $h_t = 0$.

This classic hysteresis imposes a rigid physical bill—the **Hangover Latency Tax**. Extending the hangover window by $N_{\mathrm{hang}}$ frames of hop $H_{\mathrm{ms}}$ bridges longer word gaps, yet unconditionally adds pure waiting latency to **every normally completed utterance**:

$$\Delta_{\mathrm{hang}} = N_{\mathrm{hang}} \cdot H_{\mathrm{ms}} \tag{9-6}$$

In experiment `E09-02`, we sweep three hangover settings across a test utterance ($H_{\mathrm{ms}}=20\ \mathrm{ms}$) containing an $80\ \mathrm{ms}$ plosive micro-gap and a $240\ \mathrm{ms}$ mid-sentence pause:

- $N_{\mathrm{hang}} = 1$ (`20.0 ms` tax): The utterance fragments into `3` spurious endpoints across both the plosive closure and short pause.
- $N_{\mathrm{hang}} = 5$ (`100.0 ms` tax): Bridges the $80\ \mathrm{ms}$ plosive gap, yet still fractures into `2` segments at the $240\ \mathrm{ms}$ hesitation.
- $N_{\mathrm{hang}} = 13$ (`260.0 ms` tax): Finally converges to `1` intact turn, at the cost of charging every clean short sentence an extra `260.0 ms` of dead air.

**This exposes the fundamental ceiling of acoustic silence timers**: acoustic VAD cannot see syntax or intonation. A $400\ \mathrm{ms}$ silence after "What's the weather like in Seattle today?" (semantically complete—answer now) looks physically identical to a $400\ \mathrm{ms}$ silence after "I'd like to book next Tuesday, uh..." (incomplete—keep waiting). No fixed silence threshold can simultaneously minimize false cutoffs and dead air.

<a name="sec-9-2-2"></a>

### 9.2.2 Semantic & Prosodic EOT Taxonomy and Adaptive Timeout Derivation

To break the standoff between premature cut-ins and sluggish dead air, modern voice agents layer **Semantic and Prosodic End-of-Turn (EOT)** models atop fast acoustic VAD. The table below surveys eight foundational and production EOT systems along with their licensing boundaries:

| EOT / Turn-Detection System | Input Modality | Architecture & Footprint | Typical Inference Latency | Output Mechanism & Key Properties | License & Deployment Scope |
|---|---|---|---|---|---|
| **TurnGPT** (`2010.10874`) | Text transcripts | Transformer LM | Low (text LM) | Predicts syntactic/pragmatic TRP closure from dialogue history | Foundational academic baseline (text-only; blind to prosody) |
| **Voice Activity Projection (VAP**, `2205.09812`) | **Dual-channel raw audio** | Self-supervised Transformer | Real-time streaming | Predicts joint dual-speaker activity over next $2.0\ \mathrm{s}$ (256 states) without manual labels | Foundational self-supervised acoustic turn model (see `§9.4`) |
| **LiveKit Turn Detector** | Streaming ASR text | **Qwen2.5-0.5B-Instruct** distilled INT8 ONNX (**396 MB**) | `50–160 ms` (CPU) | Triggered on VAD pause; scales endpoint wait dynamically via EOU probability across languages | **LiveKit proprietary restricted license** (permitted only inside LiveKit Agents; standalone/third-party reuse barred) |
| **Daily / Pipecat Smart-Turn v3** | **Raw audio waveform** (audio-native) | **Whisper Tiny encoder** + linear head (~8M params, **8 MB INT8 ONNX**) | **`~12 ms`** (standard CPU) / `~60 ms` (low-cost cloud CPU) | Listens directly to raw-waveform pitch falls, fillers ("um/uh"), and rhythm across **23 languages** without waiting for ASR finalization | **`BSD-2-Clause`** (commercially permissive, zero vendor lock-in; captures prosody invisible to text EOT) |
| **TEN Turn Detection** | Text / dialogue stream | Lightweight Transformer classifier | Low | Explicit 3-way output: `finished`, `wait`, `unfinished` | Bundled with TEN graph runtime (audit non-OSI terms) |
| **AssemblyAI Universal-Streaming** | Joint audio + semantic ASR | Native Conversational Speech Recognition (CSR) | `< 300 ms` turn boundary | Streams iterative `Turn` events and finals with **mid-entity protection** (avoids chopping phone numbers, emails, OTPs) | Closed commercial API (replaces DIY VAD + EOT plumbing) |
| **Deepgram Flux** | Joint audio + semantic ASR | Dedicated Conversational Speech Recognition (CSR) | **`~260 ms`** EOT target | Emits `EndOfTurn`, **`EagerEndOfTurn`** (for speculative prefill), and **`TurnResumed`** (abort on continuation); mid-stream `Configure` supports PIN mode | Closed commercial API (lowest-latency speculative cascade benchmark) |
| **OpenAI Semantic VAD** | Server-side audio + semantics | Managed semantic classifier | Hosted server-side | Dynamically scales silence tolerance from semantic completeness; extends hold on hesitation fillers | Built into closed OpenAI Realtime sessions |

**Complementarity of text EOT and audio-native EOT**: Text-based EOT (like LiveKit Turn Detector) excels at catching incomplete syntax ("Because..."), yet must wait for streaming ASR tokens and remains blind to acoustic ambiguity—such as a falling-pitch final "Okay." versus a flat trailing "Okay—and one more thing." Audio-native EOT (like the `8 MB` **Smart-Turn v3**) reads pitch contour, final lengthening, and filler cadence directly from the waveform in `~12 ms` on CPU, bypassing ASR delay altogether.

#### Adaptive Semantic-Prosodic EOT Timeout & Speculative Prefill Derivation

During a pause, fuse the semantic closure probability $p_{\mathrm{sem}} \in [0, 1]$ and prosodic completion probability $p_{\mathrm{pros}} \in [0, 1]$ into a combined confidence $p_{\mathrm{eot}} = w_{\mathrm{sem}} p_{\mathrm{sem}} + w_{\mathrm{pros}} p_{\mathrm{pros}}$ (e.g., $w_{\mathrm{sem}} = 0.65,\ w_{\mathrm{pros}} = 0.35$). Then replace the fixed silence cutoff with a monotonically decreasing **adaptive endpoint wait window**:

$$\tau_{\mathrm{end}}(p_{\mathrm{eot}}) = \tau_{\min} + \big(\tau_{\max} - \tau_{\min}\big)\,\big(1 - p_{\mathrm{eot}}\big)^{\gamma}, \qquad \gamma > 0 \tag{9-7}$$

Here the subscripted local symbol $\tau_{\mathrm{end}}$ matches Figure 47 to denote the millisecond adaptive silence timeout (distinct from flow-matching time $\tau \in [0, 1]$, `N2`). Parameter $\tau_{\min}$ (typically `180 ms`) sets the rapid-response floor for complete turns, $\tau_{\max}$ (typically `1200 ms`) sets the patience ceiling for incomplete clauses, and curvature exponent $\gamma$ (typically `1.5`) governs tightening across mid-confidence cases. Endpoint commit triggers once accumulated silence reaches $d_{\mathrm{sil}} \ge \tau_{\mathrm{end}}(p_{\mathrm{eot}})$.

**Degenerate limits & hand check (`E09-03`)**: Set $\tau_{\min}=180\ \mathrm{ms},\ \tau_{\max}=1200\ \mathrm{ms},\ \gamma=1.5$.

- Limit 1 (certain completion, $p_{\mathrm{eot}} = 1$): $(1 - 1)^{1.5} = 0 \implies \tau_{\mathrm{end}} = 180\ \mathrm{ms}$, matching the human $200\ \mathrm{ms}$ cadence.
- Limit 2 (mid-clause pause, $p_{\mathrm{eot}} = 0$): $(1 - 0)^{1.5} = 1 \implies \tau_{\mathrm{end}} = 1200\ \mathrm{ms}$, generously shielding hesitation.
- Concrete examples: For a complete question ($p_{\mathrm{sem}}=0.90,\ p_{\mathrm{pros}}=0.85$), $p_{\mathrm{eot}}=0.8825$, so Eq. (9-7) yields $\tau_{\mathrm{end}} = 180 + 1020 \times 0.1175^{1.5} = \mathbf{221.08\ \mathrm{ms}}$, triggering decisively by $320\ \mathrm{ms}$. For a mid-sentence hesitation ($p_{\mathrm{sem}}=0.15,\ p_{\mathrm{pros}}=0.20$), $p_{\mathrm{eot}}=0.1675$, yielding $\tau_{\mathrm{end}} = 180 + 1020 \times 0.8325^{1.5} = \mathbf{954.78\ \mathrm{ms}}$, holding quietly through a $420\ \mathrm{ms}$ pause.

In the $N = 400$ overlapping-pause benchmark of `E09-03`, true turn completions average $460\ \mathrm{ms}$ while mid-sentence hesitations average $410\ \mathrm{ms}$. On this overlapping distribution, a pure acoustic silence timer achieves a ROC **AUC of only `0.5895`**, falsely chopping **`59.5%`** of hesitations at a $400\ \mathrm{ms}$ cutoff. Adding Eq. (9-7) adaptive semantic-prosodic EOT lifts **AUC to `0.9918`** (`+0.4023`), lowers false cutoffs to **`3.0%`**, and shrinks average wait on true completions from `400.0 ms` down to **`269.69 ms`**.

![Figure 47 ROC and latency trade-off curves comparing acoustic VAD silence timers against semantic/prosodic EOT](../figures_en/fig47_ch09_vad_vs_eot_roc.png)

In cascaded voice agents, Deepgram Flux and LiveKit Agents emit `EagerEndOfTurn` at a lower semantic threshold to launch speculative LLM prefill and cancel silently on `TurnResumed`. The formal latency-saving and compute-waste derivation resides solely in [Chapter 10 §10.2.3](10_voice-agent-engineering.md#sec-10-2-3) (Eq. `(10-6)`), while exercise `E09-04` audits its `90.0–140.4 ms` savings from the turn-trigger perspective.

For chunk-interleaved native full-duplex SLMs, the training-free lossless neural counterpart is **Speculative Listening** (`arXiv:2611.06982`). Exploiting the `95.3%` silence-consistency hypothesis, it pre-drafts next-chunk outputs during idle listen slots and verifies exactly upon audio arrival, delivering `2.6×–2.8×` speak speedup, up to `23.4×` tool-chunk speedup, and `-73%` decoding delay (see [Chapter 12 §12.1.4](12_streaming-serving-edge.md#sec-12-1-4)).

<a name="sec-9-2-3"></a>

### 9.2.3 Client AEC Interface, Neural Self-Listening Anchoring & 2026 Runtime Duplex Control

On speakerphones, laptops, or smart glasses, full-duplex barge-in requires **client-side Acoustic Echo Cancellation (AEC)** locked to the hardware audio clock strictly upstream of neural noise suppressors. Models like **DeepFilterNet 1/2/3** (`arXiv:2110.05588`, `2205.05474`, `2305.08227`) or **DTLN** (`arXiv:2005.07551`) lack the speaker reference signal and cannot replace AEC, whereas lightweight edge neural AEC **DTLN-aec** (`arXiv:2010.14337`, MIT) pairs naturally with WebRTC AEC3.

The authoritative derivation of client NLMS AEC, Geigel double-talk weight-freezing, WebRTC AEC3 cold-start convergence, and Chromium Bug 687574 lives in [Chapter 10 §10.3.3](10_voice-agent-engineering.md#sec-10-3-3) (Eq. `(10-12)`). Exercise `E09-07` and stereo demos `ch09_08`/`ch09_09` below focus specifically on how echo leakage versus DTD-NLMS rescue impacts turn-taking stability.

Beyond acoustic front-ends, production frameworks (**LiveKit Agents** and **Pipecat**) add two software safety nets against false halts:

- **LiveKit Agents**: Offers both **Adaptive mode** (a lightweight audio classifier scores onset steepness and prosody during the initial few hundred milliseconds to filter backchannels before halting playback) and **VAD mode**. Under VAD mode, false-interruption timeout recovery briefly pauses audio on suspected speech and automatically resumes playback if no valid ASR words materialize before timeout.
- **Pipecat (Daily)**: Exposes pluggable `UserTurnStartStrategy` hooks (supporting Krisp VIVA turn/interruption predictors and `min_words` guards) alongside the `pipecat-backchannel` extension. Once genuine barge-in is confirmed, it broadcasts an `InterruptionFrame` downstream to clear TTS queues and cancel active LLM streams.

Post-barge-in coherence also faces the faster-than-real-time **"Phantom Context"** trap: at `RTF = 0.15`, synthesis finishes seconds ahead of speaker playout, leaving unheard buffered words (`E09-08` checks the `72.22%` truncation ledger). Full protocol rollback math for OpenAI Realtime `conversation.item.truncate` and Twilio `clear` + `mark` lives exclusively in [Chapter 10 §10.3.2](10_voice-agent-engineering.md#sec-10-3-2) (Eqs. `(10-10)`–`(10-11)`).

In 2026, native full-duplex neural models internalized three of these system patches directly into model architectures: **playback-causal self-listening**, **synchronized speech-language-action channels**, and **training-free runtime logit-bias control**.

#### 1. Neural Self-Listening Anchoring (`arXiv:2609.05592`)

Client-side `conversation.item.truncate` relies on external word timestamps. **Self-Listening** (Zhou et al., 2026, `arXiv:2609.05592`, LoopSpeech / `Qwen2.5-Omni-7B`) draws inspiration from human bone-conduction auditory feedback to close the asynchronous playback anchoring gap natively. Instead of feeding back the unplayed theoretical synthesis stream, it conditions generation strictly on the **actually played speaker stream** $\mathbf{a}^{(\mathrm{play})}_t$ interleaved with user audio $\mathbf{a}^{(\mathrm{usr})}_t$ and text $w_t$:

$$P\!\left(w_t,\, \mathbf{a}^{(\mathrm{sys})}_t \mid \mathcal{H}^{\mathrm{play}}_{<t}\right), \qquad \mathcal{H}^{\mathrm{play}}_{<t} = \Big\{\big(\mathbf{a}^{(\mathrm{usr})}_{\tau},\; \mathbf{a}^{(\mathrm{play})}_{\tau},\; w_{\tau}\big)\Big\}_{\tau=1}^{t-1} \tag{9-8}$$

Whenever barge-in flushes buffered audio, $\mathbf{a}^{(\mathrm{play})}_{\tau}$ terminates at the exact last heard frame so unheard tokens never enter $\mathcal{H}^{\mathrm{play}}_{<t}$. On **AnchorSpeech** (counting, countdowns, and spelling under interruption), anchoring accuracy surges from **`7.8%` to `73.0%`** (`+65.2 pp`), beating commercial `GPT-Realtime-2.1` by over `29` percentage points.

#### 2. Synchronized Speech-Language-Action Channels (`DuplexSLA`, `arXiv:2605.20755`)

Splicing external tool calls into a clock-locked audio stream traditionally shatters turn rhythm. **DuplexSLA** (Zhang et al., 2026, `arXiv:2605.20755`, ~7B backbone) unifies three channels on one shared **`160 ms`** chunk clock—continuous user audio, discrete assistant speech $\mathbf{s}_t$, internal text $\mathbf{w}_t$, and a rate-limited textual action/tool channel $\mathbf{u}^{\mathrm{act}}_t$ ($\le 10$ tokens/chunk, zero external VAD):

$$p\!\left(\mathbf{s}_t,\, \mathbf{w}_t,\, \mathbf{u}^{\mathrm{act}}_t \mid \mathbf{h}_{<t}\right) = p\!\left(\mathbf{w}_t,\, \mathbf{u}^{\mathrm{act}}_t \mid \mathbf{h}_{<t}\right)\,p\!\left(\mathbf{s}_t \mid \mathbf{h}_{<t},\, \mathbf{w}_t,\, \mathbf{u}^{\mathrm{act}}_t\right) \tag{9-9}$$

Conditioning speech tokens on the synchronized text-and-action emission lets the model speak naturally and absorb backchannels while dispatching non-blocking live API calls. On `DuplexSLA-Bench` (`2,100` cases: `1,200` turn-taking + `900` in-conversation tool calls), it achieves **`85.56%`** tool accuracy at **`0.64 s`** latency (**`4.3×`** faster than cascaded `91.33%` at `2.77 s`) and **`98.33%`** backchannel accuracy.

#### 3. Training-Free Runtime Logit-Bias Control (`AdaptDuplex`, `arXiv:2609.29217`)

Statically fine-tuned duplex models remain locked to one fixed sensitivity point. **AdaptDuplex** (Zhou et al., 2026, `arXiv:2609.29217`) extends open-source `Qwen3-Omni` with explicit behavioral protocol tokens (window duration, yield/listen, speak/hold, backchannel, non-blocking reasoning), enabling **training-free runtime steering via logit bias**:

$$\tilde{\ell}_t(c) = \ell_t(c) + \lambda_{\mathrm{turn}}\,\mathbb{I}\!\left[c \in \mathcal{C}_{\mathrm{yield}}\right] - \lambda_{\mathrm{hold}}\,\mathbb{I}\!\left[c \in \mathcal{C}_{\mathrm{speak}}\right] \tag{9-10}$$

Here $\mathcal{C}_{\mathrm{yield}}$ and $\mathcal{C}_{\mathrm{speak}}$ denote yielding and speaking/holding protocol token sets, allowing tunable scalars $\lambda_{\mathrm{turn}}, \lambda_{\mathrm{hold}}$ to slide smoothly along the latency-versus-restraint frontier without retraining. On Full-Duplex-Bench v1 interruption, AdaptDuplex hits **`0.985` TOR** at **`0.131 s`** latency, while scoring **`69.6`–`72.9`** Final on real-human bilingual `HumDial-FDBench`.

Below are the **5 Group B stereo demos** accompanying this section (shared export gain `1.0374`; lower your volume first), contrasting backchannel pass-through, false halts, clean barge-in, and the echo stutter loop vs. NLMS AEC rescue derived in [Chapter 10 §10.3.3](10_voice-agent-engineering.md#sec-10-3-3):

| Stereo Audio Demo (`3.20 s`, `16 kHz`, `Ch0=User / Ch1=System`, shared gain `1.0374`) | `Ch0` RMS (dBFS) | `Ch1` RMS (dBFS) | Auditory Phenomenon & Overlap / Echo Diagnosis |
|---|---|---|---|
| [ch09_05_backchannel_through_dual.wav](../codes/chapters/ch09/audio/ch09_05_backchannel_through_dual.wav) | $-27.883$ | $-14.001$ | Right system speaks smoothly across $[0.15, 2.95]\ \mathrm{s}$; left user adds a $320\ \mathrm{ms}$ soft backchannel over $[1.10, 1.42]\ \mathrm{s}$ while the system stays in `DUAL` without breaking |
| [ch09_06_backchannel_false_halt.wav](../codes/chapters/ch09/audio/ch09_06_backchannel_false_halt.wav) | $-27.883$ | $-15.977$ | Under the identical soft backchannel, naive VAD mistakes affirmation for barge-in, halting right playback across $[1.18, 2.15]\ \mathrm{s}$ for nearly $1\ \mathrm{s}$ of awkward silence |
| [ch09_07_true_bargein_yield.wav](../codes/chapters/ch09/audio/ch09_07_true_bargein_yield.wav) | $-18.319$ | $-16.631$ | Left user cuts in firmly at $1.30\ \mathrm{s}$; right system yields within $150\ \mathrm{ms}$ ($1.45\ \mathrm{s}$), listens silently, and addresses the new intent at $2.65\ \mathrm{s}$ |
| [ch09_08_echo_self_interrupt_loop.wav](../codes/chapters/ch09/audio/ch09_08_echo_self_interrupt_loop.wav) | $-23.970$ | $-16.741$ | Classic no-AEC failure: right playback reflects through the room into left mic, causing repeated self-interruption stutters |
| [ch09_09_aec_clean_bargein.wav](../codes/chapters/ch09/audio/ch09_09_aec_clean_bargein.wav) | $-19.957$ | $-15.293$ | After [Chapter 10 §10.3.3](10_voice-agent-engineering.md#sec-10-3-3) DTD-frozen NLMS AEC ($\mathrm{ERLE} = \mathbf{30.57\ \mathrm{dB}}$, peak $-1.674\ \mathrm{dBFS}$): early echo drops to $-51.32\ \mathrm{dBFS}$, real barge-in at $1.65\ \mathrm{s}$ yields cleanly, and the reply window stays quiet at $-51.18\ \mathrm{dBFS}$ RMS |

> **Section Failure Boundary**: Neural self-listening (Eq. (9-8)) depends on accurate client-side playback boundary telemetry; hidden OS audio-driver jitter above `200 ms` still causes mild anchoring drift. Likewise, extreme runtime logit biases $|\lambda|$ in Eq. (9-10) can distort non-control token calibration and must remain within offline-validated ranges.

---

<a name="sec-9-3"></a>

## 9.3 Deep Anatomy of Flagship Full-Duplex Neural Architectures

Between 2022 and 2026, research labs and industry teams explored unifying simultaneous listening and speaking inside one neural network, producing several distinctive full-duplex paradigms. As this book's dedicated deep dive into full-duplex model internals, this section maps the L0–L3 landscape and latency floors before dissecting Moshi, PersonaPlex-7B, MiniCPM-o 4.5, SyncLLM, Freeze-Omni, SALMONN-omni, and NemotronLabs VoiceChat.

| Model Family | Year & Primary Source | Duplex Level | Audio Representation & Backbone | Core Duplex Control Mechanism | Key Latency / Distinguishing Feature | Open Status |
|---|---|---|---|---|---|---|
| **dGSLM** | 2022 (TACL 2023, `2203.16502`) | L2 (textless) | HuBERT $k$-means discrete units + dual-tower cross-attention | Synchronized dual-channel generation (2k h Fisher) | First native reproduction of laughter, backchannels, and overlap; lacks text world knowledge | Open source |
| **LSLM** | 2024 (`2408.02622`) | L1/L2 channel fusion | Streaming SSL listening encoder + token TTS decoder | Full-Duplex Modeling (FDM); proved **Middle Fusion** outperforms early/late fusion | Command & voice barge-in with noise robustness | Code / demo |
| **SyncLLM** | 2024 (EMNLP 2024, `2409.15594`) | L2 sync clock | Llama-3-8B + wall-clock sync tokens | **`160–240 ms` synchronized chunk lookahead**, jointly predicting future units for both speakers | Natively absorbs wide-area internet RTT | Research open |
| **Moshi** | 2024 (`2410.00037`) | L2 dual-stream sync | **Mimi** `12.5 Hz` ($80\ \mathrm{ms}$) 8 codebooks + 7B Temporal / 6L Depth RQ-Transformer | 17 synchronized streams + **Inner Monologue** time-aligned text prefix | Theoretical **`160 ms`** / measured **`~200 ms`** (L4 GPU); fixed voice persona | Open source |
| **OmniFlatten** | 2024 (`2410.17799`) | L2 flattened sequence | Unmodified standard Qwen2 GPT backbone | Interleaves fixed-duration user audio chunks, assistant text, and assistant audio into one flat sequence | No custom multi-tower architecture required; 3-stage training | Research open |
| **Mini-Omni2** | 2024 (`2410.11190`) | L2 audiovisual duplex | Vision + speech encoder + Qwen2-0.5B parallel acoustic heads | End-to-end audiovisual dialogue + command-based barge-in control | Lightweight open reproduction of GPT-4o-style audiovisual interaction | Open source (MIT) |
| **Freeze-Omni** | 2024 (`2411.00774`) | **L1 sidecar predictor** | **Frozen Qwen2** backbone + chunk encoder + TiCodec | Explicit duplex state head on chunk hidden states ($\nabla_{\theta_{\mathrm{LLM}}}\mathcal{L}=\mathbf{0}$) | Zero catastrophic forgetting; retains frozen LLM reasoning | Research open (NC weights) |
| **VITA-1.5** | 2025 (`2501.01957`) | L1/L2 progressive omni | Vision + speech encoder + 3-stage progressive backbone | Three-stage progressive training curbs modality conflict with real-time barge-in | Milestone real-time vision-speech end-to-end interaction | Open source (research weights) |
| **Hibiki** | 2025 (`2502.03382`) | L2 delayed-stream S2ST | Mimi + decoder-only multi-stream Transformer | **Adaptive Delayed Streams** for simultaneous listen-and-translate | Voice-preserving simultaneous S2ST (detailed in Chapter 5) | Open source (CC-BY-4.0 weights) |
| **DuplexMamba** | 2025 (`2502.11123`) | L2 linear SSM | **Mamba SSM** streaming encoder & dialogue backbone | State-space recurrence replaces quadratic attention with constant streaming memory | $O(1)$ per-step memory & constant streaming latency | Research open |
| **FlexDuo** | 2025 (`2502.13472`) | L1 pluggable control | Standalone external duplex control module | Explicit `Idle` state + semantic completeness buffer | Cuts Fisher false interruptions by `24.9%`, raises accuracy `+7.6%` | Research open |
| **MoshiVis** | 2025 (`2503.15633`) | L2 audiovisual dual-stream | Moshi-7B + PaliGemma vision encoder + dynamically gated cross-attention | Lightweight vision adapters preserve Moshi's `80 ms` duplex clock | First `80 ms`-locked native full-duplex vision-speech dialogue | Open source (CC-BY-4.0 weights) |
| **SALMONN-omni** | 2025 (NeurIPS 2025, `2505.17060`) | **L3 codec-free continuous** | **Codec-free** Llama-3-8B + continuous streaming encoder/synthesizer | Internal dynamic `thinking` state transitions (listen / think / speak) | Unifies turn-taking, backchannels, echo suppression, and barge-in (predecessor `2411.18138`) | Open repo |
| **Voila** | 2025 (`2505.02707`) | L2 hierarchical multi-scale | Hierarchical multi-scale Transformer (`Voila-Autonomous`) | End-to-end full-duplex + text persona prompt + `10 s` voice cloning | Response latency **`~195 ms`** | Open source |
| **Stream-Omni** | 2025 (`2506.13642`) | L2 sync tri-modal | Simultaneous language-vision-speech streaming backbone | Cross-modal synchronized interaction & real-time state switching | Unifies text, vision, and simultaneous streaming voice dialogue | Research open |
| **Fun-Audio-Chat-Duplex** | 2025 (`2512.20156`) | L2 dual-resolution duplex | Dual-resolution speech representation + Core-Cocktail (8B / 30B-A3B) | Bridges speech-text temporal resolution mismatch with native duplex extension | 8B hits `83.21%` on VoiceBench; commercially clean | Open source (Apache-2.0) |
| **PersonaPlex-7B** | 2026 (`2602.06053`) | L2 dual-stream sync | Moshi-7B + Mimi `12.5 Hz` dual-stream backbone | **Hybrid system prompt + permanent KV pinning + `440 Hz` prefill sentinel** | Smooth turn latency **`70 ms`**; zero-shot voice & role control; commercially friendly license | Open source |
| **MiniCPM-o 4.5** | 2026 (`2604.27393`) | L2 active TDM | **9B** (SigLIP2 + Whisper-med + Qwen3-8B + `~0.3B` CosyVoice2) | **Omni-Flow `1 Hz` active TDM** `<SPEAK>`/`<LISTEN>` gating | `<12 GiB` RAM on-device simultaneous see/listen/speak; `Apache-2.0` | Open source |
| **StepAudio 3 Realtime** | 2026 (`2609.14005`) | L2 think-while-speaking | Continuous Listen-Converse-Think-Act duplex backbone | Parallel private **Think-While-Speaking** reasoning track coupled to live speech | Artificial Analysis FDB **`98.9`**; Audio MultiChallenge `49.3%` | Open code (check official weight terms) |
| **NemotronLabs VoiceChat** | 2026 (`2609.21967`) | L2 parallel multi-channel | **11B** (Fast Conformer + Nemotron-Nano-9B hybrid Mamba/Transformer) | Parallel RNN-T transcript + speech decoder + **dedicated tool-calling output channel** | Pause TOR **`0.153`**, Interruption TOR **`100%`**, BC Resumption **`93.0%`** | Open weights (**`OpenMDW v1.1`** research-oriented) |

In experiment `E09-09`, we audit the voice-to-voice (V2V) latency floor across architectural levels. A typical 8-hop L0 cascade (capture, uplink, VAD+EOT, ASR finalization, LLM TTFT, sentence chunking, TTS first packet, downlink render) totals **`785.0 ms`**—and still requires **`425.0 ms`** even with aggressive speculative prefill. An L1 chunked sidecar reaches **`370.0 ms`**, whereas L2 lock-step Moshi hits a **`160.0 ms`** theoretical floor (measured **`~200.0 ms`**), delivering a **`3.925×`** speedup over a typical cascade.

<a name="sec-9-3-1"></a>

### 9.3.1 Moshi (`arXiv:2410.00037`): Lock-Step Dual-Stream RQ-Transformer & Inner Monologue

Kyutai's **Moshi** defined the canonical blueprint for token-level native full-duplex models (L2). It simultaneously remedies the missing world knowledge of textless dGSLM and the latency ceiling of half-duplex cascades using three pillars (Mimi's Split-RVQ and distillation live in Chapter 3; here we focus on the dual-stream dialogue clock):

1. **Unified `12.5 Hz` ($80\ \mathrm{ms}$) rigid frame clock**: Both user microphone audio and system output audio pass through the causal Mimi codec at $f_r = 12.5\ \mathrm{Hz}$. Each $80\ \mathrm{ms}$ frame holds $Q = 8$ codebooks ($V_q = 2{,}048$), yielding $12.5 \times 8 \times 11 = 1.1\ \mathrm{kbps}$ per stream.
2. **Time-aligned Inner Monologue text prefix**: At every $80\ \mathrm{ms}$ step $t$, the system maintains one forced-aligned subword stream $W_t$ alongside its own audio (filling silence or continuation frames with `<PAD>` and marking word onsets with `<EPAD>`). Predicting $W_t$ before the acoustic codebooks injects LLM reasoning and factual knowledge into speech while yielding live transcripts for free.
3. **17-stream aggregation + acoustic delay $\Delta_a$ in an RQ-Transformer**: To avoid stretching the 7B context window $17\times$, Moshi assigns cross-time modeling to a **7B Temporal Transformer** (32 layers, $d=4096$, 32 heads) and within-step codebook modeling to a lightweight **6-layer Depth Transformer** ($d=1024$, 16 heads). Acoustic codebooks $q \in \{2,\dots,8\}$ of both streams $s \in \{\mathrm{sys}, \mathrm{usr}\}$ lag behind text $W_t$ and the first semantic codebook by $\Delta_a$ frames so semantic planning leads acoustic rendering:

$$\tilde{c}^{(s)}_{t,1} = c^{(s)}_{t,1}, \qquad \tilde{c}^{(s)}_{t,q} = c^{(s)}_{t - \Delta_a,\, q} \quad \bigl(s \in \{\mathrm{sys},\mathrm{usr}\},\; q \in \{2,\dots,8\}\bigr) \tag{9-11}$$

At each $80\ \mathrm{ms}$ clock tick $t$, the Temporal Transformer sums the previous step's Inner Monologue embedding and all 16 Eq. (9-11)-aligned dual-speaker codebook embeddings, then advances hidden state $\mathbf{h}_t \in \mathbb{R}^{4096}$:

$$\mathbf{e}_t^{\mathrm{in}} = \mathbf{E}_{\mathrm{txt}}(W_{t-1}) + \sum_{q=1}^{8} \mathbf{E}_q^{(\mathrm{sys})}\!\left(\tilde{c}^{(\mathrm{sys})}_{t-1,q}\right) + \sum_{q=1}^{8} \mathbf{E}_q^{(\mathrm{usr})}\!\left(\tilde{c}^{(\mathrm{usr})}_{t-1,q}\right), \qquad \mathbf{h}_t = \mathrm{TemporalTF}_{32\mathrm{L}}(\mathbf{e}_{1:t}^{\mathrm{in}}) \tag{9-12}$$

Following the exact chain rule, the temporal backbone samples $W_t$ first and the depth sub-network sequentially samples the system audio codebooks, while live Eq. (9-11)-aligned user microphone tokens $\tilde{c}^{(\mathrm{usr})}_{t,1:8}$ are **teacher-forced** straight into the inference history:

$$P\!\left(W_t, \tilde{c}^{(\mathrm{sys})}_{t,1:8} \mid \mathbf{x}_{<t}\right) = P\!\left(W_t \mid \mathbf{h}_t\right) \prod_{q=1}^{8} P\!\left(\tilde{c}^{(\mathrm{sys})}_{t,q} \mid \mathbf{h}_t,\, W_t,\, \tilde{c}^{(\mathrm{sys})}_{t,1:q-1}\right) \tag{9-13}$$

**Theoretical latency floor (`E09-10`)**: Moshi pre-trains with $\Delta_a = 2$ ($160\ \mathrm{ms}$ acoustic offset) and fine-tunes down to **$\Delta_a = 1$ ($80\ \mathrm{ms}$)**. Because decoding output audio requires buffering one $80\ \mathrm{ms}$ Mimi frame plus waiting $\Delta_a$ steps for aligned acoustic codebooks, its algorithmic latency floor is:

$$\Delta_{\mathrm{Moshi}} = \frac{1 + \Delta_a}{f_r} = \frac{1 + 1}{12.5\ \mathrm{Hz}} = \mathbf{160\ \mathrm{ms}} \qquad (\Delta_a = 2 \Rightarrow 240\ \mathrm{ms}) \tag{9-14}$$

Adding single-step GPU forward pass and transport overhead (~$40\ \mathrm{ms}$), Moshi achieves **`~200 ms`** end-to-end latency on a single NVIDIA L4—matching human TRP rhythm. In `E09-10`, a toy RQ-Transformer confirms Eq. (9-13) exactly: text log-probability `-5.860649` plus the 8-codebook sum `-21.886163` equals joint log-probability `-27.746813` (residual `0.0`). Because $\mathbf{h}_t$ observes live user audio tokens every $80\ \mathrm{ms}$, Moshi handles barge-in and backchannels natively without external VAD.

<a name="sec-9-3-2"></a>

### 9.3.2 NVIDIA PersonaPlex-7B (`arXiv:2602.06053`): Hybrid System Prompt, KV Pinning & 440 Hz Sentinel

Despite its fluid dual-stream dynamics, vanilla Moshi suffers a critical commercial limitation: voice timbre and personality are baked into pre-trained weights, preventing runtime customization of agent roles, policies, or speaker voices. NVIDIA's **PersonaPlex-7B** (`personaplex-7b-v1`, `MIT` code, NVIDIA Open Model License weights) builds directly on Moshi-7B + Mimi (`dep_q = 16`, meaning its Depth Transformer unrolls 16 codebook micro-steps per frame—8 system plus 8 user—while sampling only the 8 system codebooks and teacher-forcing the 8 user codebooks at inference) and unlocks zero-shot voice and role control through three mechanisms:

1. **Multi-stream Hybrid System Prompt**: Let total prompt length be $S_p = S_v + S_t$. During a single pre-call prefill, the system loads $S_v$ frames of Mimi reference-speaker tokens into the system audio channel (Voice Prompt), followed immediately by $S_t$ frames of `<system> ... </system>` role instructions in the system text channel (Text Role Prompt), before crossing a delimiter into live dialogue. The paper confirms voice-first and text-first orders perform equivalently, while placing voice first allows caching pre-encoded voice prompts.
2. **`440 Hz` pure-sine sentinel on the user channel**: Throughout the 0-indexed prefill span $[0, S_p)$ ($S_v + S_t$ frames), the user audio channel is never fed silence; instead, it receives Mimi-encoded **`440 Hz` pure sine audio**. After long-conversation tuning, vanilla Moshi associates user-channel silence with "my turn to speak," so feeding silence during prefill triggers premature speech before instructions finish loading. The out-of-distribution `440 Hz` sine wave signals unambiguously to the temporal backbone: "configuration loading—stay silent."
3. **Permanent KV-Cache Pinning (Attention Sink)**: Once a long call exceeds the temporal sliding-window capacity $W$, standard FIFO eviction flushes the opening $[0, S_p)$ prompt frames out of cache, causing voice drift and persona amnesia minutes into a call. PersonaPlex **permanently pins** prompt keys and values $[0, S_p)$ at the head of the KV cache while sliding only subsequent dialogue frames, locking identity across arbitrarily long conversations.

For training, PersonaPlex starts from pre-trained Moshi-7B and blends **1,217 hours of real full-duplex telephone dialogues** (7,303 calls from Fisher English Corpus augmented with silence injection and negative-offset perturbations to sharpen overlap, backchannels, and barge-in) with LLM+TTS synthetic multi-turn role-play data (exact learning rates and prompt/dialogue loss weights `[not disclosed in paper]`). On Full-Duplex-Bench v1, PersonaPlex-7B drives smooth turn latency down to **`70 ms`** (`Smooth Turn TOR = 0.992`), achieves **`1.000`** interruption yielding, and boosts post-interruption GPT-4o coherence from vanilla Moshi's `0.765` to **`4.210`**.

<a name="sec-9-3-3"></a>

### 9.3.3 `[★★ Advanced]` Five-Step Mathematical Anatomy of PersonaPlex KV Pinning & 440 Hz Prefill

To understand why these two seemingly simple mechanisms make or break long-horizon full-duplex customization, we analyze both quantitatively via the five-step protocol.

#### Step 1: Physical & Attention Intuition

Inside a bounded sliding attention window of size $W$, all visible positions compete for a unit Softmax probability budget. Once FIFO eviction pushes prompt prefix $[0, S_p)$ out of the window, query vector $\mathbf{q}_t$ loses every key-value anchor defining "who I am and how I sound," dropping prompt attention mass straight to zero.

The `440 Hz` sentinel exploits the complementary spectral geometry. Natural speech spreads energy across fundamental harmonics shaped by broad vocal-tract formants, and ambient silence looks like low-energy flat white or pink noise. Only a pure sinusoid packs virtually $100\%$ of its power into one razor-thin frequency bin, creating maximal latent separation from both silence and speech.

#### Step 2: Minimal Hand-Worked Example ($S_p = 16,\ W = 64,\ t \in \{24, 63, 80, 239\}$)

Consider prompt length $S_p = 16$ frames, KV window $W = 64$ frames, and head dimension $d_h = 32$. Prompt keys cluster around a unit persona/timbre anchor $\mathbf{u}_{\mathrm{p}}$, dialogue keys are zero-mean contextual vectors, and queries $\mathbf{q}_t$ retain an alignment component toward $\mathbf{u}_{\mathrm{p}}$.

- Before overflow ($t = 24 < 64$ and $t = 63 < 64$), FIFO and KV pinning expose identical index sets $[0, t]$, giving identical prompt attention mass $\alpha_{\mathrm{prompt}}$. Experiment `E09-11` measures `0.718616` and `0.302610`, with output cosine similarity to $\mathbf{u}_{\mathrm{p}}$ reaching `0.978935` and `0.870378`.
- Past overflow ($t = 80 \ge 64$), FIFO retains only $[17, 80]$, **evicting all prompt slots $[0, 15]$**: $\alpha_{\mathrm{prompt}}^{\mathrm{FIFO}}$ collapses to **`0.0`**, and anchor cosine drops to **`-0.121553`** (`0.014141` at $t = 239$). KV pinning retains $[0, 15] \cup [33, 80]$, holding prompt attention mass steady at **`0.323659`** (**`0.271385`** at $t = 239$) and preserving timbre anchor cosine at **`0.865233`** and **`0.877110`**.

#### Step 3: Step-by-Step Derivation & Degenerate-Limit Check

Let $\mathcal{I}_t$ ($|\mathcal{I}_t| \le W$) be the visible KV index set at step $t$. FIFO sliding window and PersonaPlex KV pinning define:

$$\mathcal{I}_t^{\mathrm{FIFO}} = \big\{\max(0,\, t - W + 1),\dots, t\big\}, \qquad \mathcal{I}_t^{\mathrm{pin}} = \underbrace{\{0,\dots, S_p - 1\}}_{\text{pinned prompt sink}} \cup \underbrace{\big\{\max(S_p,\, t - (W - S_p) + 1),\dots, t\big\}}_{\text{sliding dialogue window}} \tag{9-15}$$

Single-head scaled dot-product weights and total prompt attention mass are:

$$a_{t,j} = \frac{\exp\!\big(\mathbf{q}_t^\top \mathbf{k}_j / \sqrt{d_h}\big)}{\sum_{m \in \mathcal{I}_t} \exp\!\big(\mathbf{q}_t^\top \mathbf{k}_m / \sqrt{d_h}\big)}, \qquad \alpha_{\mathrm{prompt}}(t) = \sum_{j \in \mathcal{I}_t \cap [0, S_p)} a_{t,j} \tag{9-16}$$

Let $\mu_p > 0$ be the mean scaled dot product on prompt keys and $\mu_d \approx 0$ on dialogue keys. For $t \ge W$:
- Under FIFO, $\mathcal{I}_t^{\mathrm{FIFO}} \cap [0, S_p) = \varnothing$, forcing $\alpha_{\mathrm{prompt}}^{\mathrm{FIFO}}(t) \equiv 0$ identically.
- Under KV pinning, all $S_p$ prompt frames remain present beside $W - S_p$ recent dialogue frames, guaranteeing a strictly positive asymptotic attention floor:

$$\alpha_{\mathrm{prompt}}^{\mathrm{pin}}(t) \approx \frac{S_p \exp(\mu_p)}{S_p \exp(\mu_p) + (W - S_p)\exp(\mu_d)} = \frac{1}{1 + \frac{W - S_p}{S_p}\exp(\mu_d - \mu_p)} > 0 \tag{9-17}$$

Next, quantify **`440 Hz` sentinel spectral separation**. Applying a Hann-windowed DFT to user signal $x^{(\mathrm{usr})}[n]$ yields power spectrum $P(f)$, from which we define narrowband $440\ \mathrm{Hz}$ concentration $C_{440}$ and Wiener spectral flatness $\mathrm{SF}$ (geometric mean over arithmetic mean, guarded by $\epsilon > 0$ against zero-power bins):

$$C_{440} = \frac{\sum_{|f - 440| \le 20} P(f)}{\sum_{f} P(f)}, \qquad \mathrm{SF} = \frac{\exp\!\left(\frac{1}{F}\sum_{f} \ln\bigl(P(f) + \epsilon\bigr)\right)}{\frac{1}{F}\sum_{f} P(f) + \epsilon} \tag{9-18}$$

Experiment `E09-12` measures $(C_{440}, \mathrm{SF})$ and prefill premature-speech probability across three signals:

- **Low-noise room silence**: $C_{440} = 0.00373$, $\mathrm{SF} = 0.57456$ (nearly white-flat), fooling the duplex backbone into speaking early with probability **`0.845765`**.
- **Broadband formant speech**: $C_{440} = 0.000272$, $\mathrm{SF} = 0.033996$ (multi-harmonic broadband spectrum).
- **`440 Hz` pure-sine sentinel**: $C_{440} = \mathbf{0.999999}$, $\mathrm{SF} \approx 0.0$—nearly three orders of magnitude removed from both silence and speech—suppressing premature prefill speech down to **`0.000611`**.

**Degenerate-limit check**: Setting $S_p = 0$ in Eq. (9-15) gives $\mathcal{I}_t^{\mathrm{pin}} \equiv \mathcal{I}_t^{\mathrm{FIFO}}$, collapsing exactly to a standard sliding window. Letting $W \to \infty$ (unbounded cache) also makes both sets identical at finite $t$, showing that KV pinning trades a fixed slot budget $S_p$ for non-decaying long-horizon persona anchoring.

#### Steps 4 & 5: Visual Guide & Failure Boundary

![Figure 48 PersonaPlex-7B hybrid system prompt, permanent KV-cache pinning, and 440 Hz sine-wave anti-cut-in prefill mechanism](../figures_en/fig48_ch09_personaplex_kv_prefill.png)

> **Section Failure Boundary**: Stuffing multi-page SOP manuals into the hybrid system prompt so that $S_p$ approaches or exceeds half of $W$ severely shrinks the live dialogue window $W - S_p$ in Eq. (9-15). The agent retains its voice and persona yet forgets order details spoken two turns ago; long policy retrieval must instead live in an asynchronous backend brain (Chapter 10).

<a name="sec-9-3-4"></a>

### 9.3.4 MiniCPM-o 4.5 (`arXiv:2604.27393`): 9B On-Device Omni-Flow 1 Hz Active TDM

Moshi and PersonaPlex process bidirectional audio alone. When an edge device (`<12 GiB` RAM) must **watch a live camera feed, listen to a microphone, and speak proactively**, standard omni LLMs suffer severe **half-duplex blocking**: once the backbone begins generating text tokens, incoming video and audio frames stall waiting for `<EOS>`.

OpenBMB's **MiniCPM-o 4.5** (9B parameters, `Apache-2.0`) solves this bottleneck via **Omni-Flow Time-Division Multiplexing (TDM)**. Its compact 9B four-module stack aggressively compresses visual and acoustic streams into low token rates:

- **Vision encoder (SigLIP2)**: Slices and resamples live frames (e.g., `1 fps`) down to just **`64` visual tokens/frame**, $\mathbf{V}_k \in \mathbb{R}^{64 \times d}$.
- **Audio encoder (Whisper-medium)**: Converts `16 kHz` audio into `50 Hz` features followed by $5\times$ MLP temporal downsampling, emitting just **`10` audio tokens/s**, $\mathbf{A}_k \in \mathbb{R}^{10 \times d}$.
- **Unified backbone (Qwen3-8B)**: Interleaves vision, audio, text, and proactive control tokens inside one shared KV cache.
- **Decoupled speech head (CosyVoice2, `~0.3B`)**: Takes backbone hidden states and text chunks to synthesize `24 kHz` speech asynchronously via a **`25 Hz` single-codebook FSQ** ($3^8 = 6{,}561$ vocab), streaming conditional flow-matching Mel generator, and HiFTNet vocoder.

**Omni-Flow `1 Hz` active TDM formulation**: Wall-clock time is partitioned into macro-slices $k = 1, 2, \dots$ of period $\Delta T = 1.0\ \mathrm{s}$ (finer sub-slice millisecond boundaries `[not disclosed in paper]`). Each slice packs one second of asynchronous audiovisual input $\mathbf{I}_k = [\langle\mathrm{vis}\rangle, \mathbf{V}_k, \langle\mathrm{aud}\rangle, \mathbf{A}_k]$ ($64 + 10 + 2 = 76$ tokens) and **appends it non-blockingly to Qwen3-8B's KV cache at the slice boundary even while the previous slice is playing**, creating a strictly interleaved timeline:

$$\mathcal{S}_{1:K} = \Big[\, \mathbf{I}_1,\; \mathbf{O}_1,\; \mathbf{I}_2,\; \mathbf{O}_2,\; \dots,\; \mathbf{I}_k,\; \mathbf{O}_k \,\Big], \qquad g_k \in \big\{\langle\mathrm{SPEAK}\rangle,\; \langle\mathrm{LISTEN}\rangle\big\} \tag{9-19}$$

Immediately after ingesting $\mathbf{I}_k$, Qwen3-8B predicts one **`1 Hz` active gate token $g_k$**:

- If $g_k = \langle\mathrm{LISTEN}\rangle$: $\mathbf{O}_k = [\langle\mathrm{LISTEN}\rangle]$; playback halts immediately if user barge-in is detected, otherwise the model quietly keeps seeing and listening.
- If $g_k = \langle\mathrm{SPEAK}\rangle$: Qwen3-8B rapidly produces the `1 s` text and hidden-state chunk and hands it off to the asynchronous `0.3B` CosyVoice2 head to stream `25` FSQ speech tokens, freeing the backbone immediately for the next perception slice $\mathbf{I}_{k+1}$.

In experiment `E09-13`, we trace a 6-second video call with gate sequence `[LISTEN, LISTEN, SPEAK, SPEAK, LISTEN, SPEAK]`. Perception costs exactly **`76` tokens/slice**, total 6-second backbone KV reaches **`477` tokens**, and the decoupled speech head emits **`75` FSQ tokens**. At a `50%` speaking duty cycle, continuous audiovisual KV grows at **`4,770` tokens/minute**, fitting comfortably within `<12 GiB` edge RAM under sliding KV management (see Chapter 12 `llama.cpp-omni` internals).

![Figure 117 Architectural contrast between Moshi synchronous dual-stream clock and MiniCPM-o 4.5 1 Hz active TDM](../figures_en/fig117_concept_moshi_minicpm_tdm.png)

**Figure 117** highlights the structural split between the two L2 designs. Moshi trades higher visual-integration cost for `12.5 Hz` ($80\ \mathrm{ms}$) lock-step audio precision and razor-sharp barge-in. MiniCPM-o 4.5 packs tri-modal see-listen-speak interaction into one 9B edge model via `1 Hz` TDM and a decoupled small speech head—ideal for proactive camera/screen assistants—though its macro-slice cadence slightly trails `80 ms` lock-step reaction on sub-second cut-ins.

<a name="sec-9-3-5"></a>

### 9.3.5 SyncLLM, Freeze-Omni, SALMONN-omni & NemotronLabs VoiceChat

Beyond the three mainlines above, four specialized architectures tackle **WAN RTT jitter**, **LLM catastrophic forgetting**, **discrete codec bottlenecks**, and **parallel tool calling during full-duplex speech**:

1. **SyncLLM (`arXiv:2409.15594`, Meta AI & UW, EMNLP 2024) — Wall-Clock Sync Chunks & RTT Absorption**:
   Adapts Llama-3-8B into a full-duplex model by inserting fixed wall-clock synchronization tokens every $T_c \in [160, 240]\ \mathrm{ms}$, trained on `212k` hours of synthetic duplex audio plus `2k` hours of real calls to **jointly predict $L_a$ future chunks for both speakers**. To avoid audio underruns over wide-area networks, the lookahead buffer $L_a T_c$ must cover one-way network transit plus per-chunk server compute:
   $$L_a \cdot T_c \ge \frac{\mathrm{RTT}}{2} + T_{\mathrm{infer}} \implies \mathrm{RTT}_{\max} = 2\big(L_a T_c - T_{\mathrm{infer}}\big) \tag{9-20}$$
   In experiment `E09-14` ($T_c = 200\ \mathrm{ms}$, $T_{\mathrm{infer}} = 45\ \mathrm{ms}$), $L_a = 1$ tolerates up to **`310.0 ms`** RTT without stutter, while an intercontinental `420.0 ms` RTT causes a **`55.0 ms`** underrun stall. Raising lookahead to $L_a = 2$ expands the stall-free ceiling to **`710.0 ms`** at the price of one extra chunk of interaction lag.
2. **Freeze-Omni (`arXiv:2411.00774`, Tencent / VITA-MLLM) — L1 Frozen-Backbone Sidecar**:
   End-to-end dual-stream fine-tuning often degrades core text reasoning (the "voice tax" of Chapter 1). Freeze-Omni keeps the pre-trained Qwen2 text backbone **strictly frozen** ($\nabla_{\theta_{\mathrm{LLM}}}\mathcal{L} = \mathbf{0}$), training only a chunked streaming encoder, a TiCodec autoregressive speech decoder, and an L1 duplex state classifier on chunk hidden states (continue listening, start speaking, stop on barge-in). Experiment `E09-15` verifies clean three-state classification with the backbone gradient norm strictly equal to $0.0$. On Full-Duplex-Bench v1, Freeze-Omni achieves `3.615/5` post-interruption coherence (far above vanilla Moshi's `0.765`), trading off higher smooth-turn delay (`0.953 s`) from chunk buffering.
3. **SALMONN-omni (`arXiv:2505.17060`, ByteDance / Tsinghua University, NeurIPS 2025) — Codec-Free Continuous Streaming & Dynamic Thinking**:
   Eliminates discrete audio codec tokens from the LLM vocabulary entirely, coupling Llama-3-8B directly to a continuous streaming encoder and synthesizer. An internal dynamic `thinking` state transitions seamlessly across listening, thinking, and speaking within continuous latent representations, unifying turn-taking, backchannels, echo suppression, and barge-in.
4. **NemotronLabs VoiceChat (11B, `arXiv:2609.21967`, NVIDIA) — Dedicated Parallel Tool-Calling Channel**:
   Early 2024–2025 native full-duplex models broke down whenever JSON function calls had to be spliced into a clock-locked audio stream, causing dead air or malformed syntax. VoiceChat pairs a streaming Fast Conformer front-end with a hybrid Mamba/Transformer `Nemotron-Nano-9B` backbone and splits outputs into three **isolated parallel channels**: incremental RNN-T user transcripts, continuous speech synthesis, and a **dedicated tool-calling output channel**. While an external flight or database query runs for $T_{\mathrm{tool}}$, the speech track delivers natural filler speech of duration $T_{\mathrm{hold}}$, compressing exposed dead air to:
   $$\Delta_{\mathrm{dead\text{-}air}}^{\mathrm{parallel}} = T_{\mathrm{TTFP}} + \max\!\big(0,\; T_{\mathrm{tool}} - T_{\mathrm{hold}}\big) \tag{9-21}$$
   In experiment `E09-15` ($T_{\mathrm{tool}} = 1{,}400\ \mathrm{ms}$, $T_{\mathrm{TTFP}} = 180\ \mathrm{ms}$, $T_{\mathrm{hold}} = 1{,}100\ \mathrm{ms}$), blocking serial calls expose **`1,580.0 ms`** of dead air, whereas parallel channels cut perceived silence to **`480.0 ms`** (a **`69.62%`** reduction). On Full-Duplex-Bench, VoiceChat-11B sets open-source SOTA across key dimensions: synthetic Pause TOR **`0.153`** (CANDOR **`0.255`**), Interruption TOR **`100%`**, GPT-4o coherence **`4.330/5`**, and FDB v1.5 backchannel resumption **`93.0%`**. Note its licensing boundary carefully: VoiceChat 11B weights carry the **`OpenMDW License Agreement v1.1`** (research-oriented open weights, distinct from PersonaPlex-7B's NVIDIA Open Model License) and require legal review before commercial production.
5. **2026 Frontier Convergence: Think-While-Speaking, Dual-Resolution & Linear SSMs**:
   - **Think-While-Speaking & Dual-Resolution**: **StepAudio 3 Realtime** (`arXiv:2609.14005`) executes continuous listen-converse-think-act loops with a parallel private reasoning track, scoring **`98.9`** on Artificial Analysis Full-Duplex Bench and `49.3%` on Audio MultiChallenge. Alibaba Tongyi's **Fun-Audio-Chat-Duplex** (`arXiv:2512.20156`, Apache-2.0) pairs dual-resolution speech representation with Core-Cocktail training for commercially permissive duplex interaction.
   - **Audiovisual Sync, Simultaneous S2ST & Linear SSMs**: **MoshiVis** (`arXiv:2503.15633`), **Stream-Omni** (`arXiv:2506.13642`), **VITA-1.5** (`arXiv:2501.01957`), and **Mini-Omni2** (`arXiv:2410.11190`) weave live visual perception into duplex conversation; Kyutai's **Hibiki** (`arXiv:2502.03382`) adapts delayed streams for simultaneous S2S translation; and **DuplexMamba** (`arXiv:2502.11123`) replaces quadratic attention with a Mamba SSM for $O(1)$ per-step memory.

> **Cross-Chapter Boundary on Full-Duplex RL Alignment**: Supervised fine-tuning (SFT) alone forces a tug-of-war between pause restraint and interruption agility. Recent post-training frameworks such as **DuplexPO** (`arXiv:2607.07148`) optimize factorized dynamic rewards that decouple *when to speak* from *what to say*, pushing interruption yielding to `98.7%–100%` without hurting knowledge QA. Audio reinforcement learning objectives and policy-gradient derivations are centralized in later chapters, so no RL equations are repeated here (see [Chapter 11 §11.5](11_sft-preference-and-audio-rl.md#sec-11-5) and [Appendix C §21.1](21_appendix-advanced-math.md#sec-21-1)).

---

<a name="sec-9-4"></a>

## 9.4 `[★★ Advanced]` Continuous-Time Markov Turn Hazard Rates & Voice Activity Projection (VAP)

Discrete five-state machines and heuristic thresholds enable fast engineering deployment, yet leave a deeper mathematical question open: **"Starting $t$ milliseconds after a pause begins, how do the competing probabilities of user continuation versus system takeover evolve continuously over future time?"** Answering this requires **Continuous-Time Markov Chains (CTMC)** and self-supervised **Voice Activity Projection (VAP)**. Below we develop the physical intuition, hand example, and core equations; full proofs of semigroup convergence, spectral decomposition, and competing-risk limits appear in [Appendix C §21.5](21_appendix-advanced-math.md#sec-21-5).

#### Step 1: Physical & Stochastic-Process Intuition

Compress dual-channel voice activity at any instant into a binary pair $(A(t), B(t)) \in \{0,1\}^2$, defining four mutually exclusive states: $0=(0,0)$ mutual silence, $1=(1,0)$ user solo, $2=(0,1)$ system solo, and $3=(1,1)$ double-talk overlap.

Picture independent exponential alarm clocks hanging outside each state, ticking at instantaneous **hazard rates** $\lambda_{ij} \ge 0$; whichever clock rings first triggers an immediate jump to state $j$. From mutual silence $(0,0)$, the "user continues" clock ($\lambda_{01}$) races directly against the "system takes floor" clock ($\lambda_{02}$)—the classic statistical **competing risks** model.

#### Step 2: Minimal Hand-Worked Example ($4 \times 4$ Generator $\mathbf{Q}$ & $200\ \mathrm{ms}$ Evolution)

Choose a $4 \times 4$ instantaneous transition-rate generator matrix $\mathbf{Q}$ calibrated to natural conversational tempo (units $\mathrm{s}^{-1}$, matching `E09-17`):

$$\mathbf{Q} = \begin{pmatrix}
-4.5 & 1.5 & 3.0 & 0.0 \\
1.6 & -2.0 & 0.0 & 0.4 \\
1.4 & 0.0 & -2.2 & 0.8 \\
0.2 & 2.8 & 2.0 & -5.0
\end{pmatrix} \tag{9-22}$$

Verify that every row sums strictly to $0$. Two physical quantities follow immediately by hand inspection of diagonal and off-diagonal entries:

1. **Expected state sojourn time $\mathbb{E}[T_i] = 1 / (-Q_{ii})$**: Mutual silence $(0,0)$ averages $1/4.5 \approx \mathbf{0.222\ \mathrm{s}}$ (matching the $200\ \mathrm{ms}$ human TRP gap). User solo averages $1/2.0 = \mathbf{0.500\ \mathrm{s}}$, system solo $1/2.2 \approx \mathbf{0.455\ \mathrm{s}}$, and unstable double-talk $(1,1)$ resolves rapidly in $1/5.0 = \mathbf{0.200\ \mathrm{s}}$.
2. **First-jump competing-risk probability $R_{ij} = Q_{ij}/(-Q_{ii})$**: Leaving silence $(0,0)$, the system claims the floor with probability $3.0 / 4.5 = \mathbf{0.6667}$ while the user continues with probability $1.5 / 4.5 = \mathbf{0.3333}$. Resolving overlap $(1,1)$, yielding to the user (barge-in) occurs with probability $2.8 / 5.0 = \mathbf{0.5600}$, returning to the system (BC-through) occurs with probability $2.0 / 5.0 = \mathbf{0.4000}$, and awkward mutual silence occurs with probability just $0.2 / 5.0 = \mathbf{0.0400}$.

#### Step 3: Step-by-Step Kolmogorov Forward Equation & VAP Discrete Projection

Let row vector $\mathbf{p}(t) = [p_0(t), p_1(t), p_2(t), p_3(t)]$ denote the four-state probability distribution at time $t$. Over an infinitesimal interval $\delta t \to 0^+$, jumping from $i$ to $j \ne i$ has probability $Q_{ij}\delta t + o(\delta t)$, and staying in $i$ has probability $1 + Q_{ii}\delta t + o(\delta t)$ where $Q_{ii} = -\sum_{j\ne i} Q_{ij}$. Expanding $\mathbf{p}(t + \delta t)$ by total probability and taking $\delta t \to 0^+$ yields:

$$\begin{aligned}
p_j(t + \delta t) &= p_j(t)\big(1 + Q_{jj}\delta t\big) + \sum_{i \ne j} p_i(t)\,Q_{ij}\delta t + o(\delta t), \\
\frac{d\mathbf{p}(t)}{dt} &= \lim_{\delta t \to 0^+} \frac{\mathbf{p}(t + \delta t) - \mathbf{p}(t)}{\delta t} = \mathbf{p}(t)\,\mathbf{Q}.
\end{aligned} \tag{9-23}$$

This linear ODE system (the Kolmogorov forward equation) admits the unique matrix-exponential solution:

$$\mathbf{p}(t) = \mathbf{p}(0)\exp(t\mathbf{Q}) = \mathbf{p}(0)\sum_{m=0}^{\infty} \frac{t^m}{m!}\,\mathbf{Q}^m \tag{9-24}$$

In experiment `E09-17`, we solve Eq. (9-24) in pure NumPy via scaling-and-squaring Taylor expansion from initial TRP silence $\mathbf{p}(0) = [1, 0, 0, 0]$:

- At $t = 0.20\ \mathrm{s}$: $\mathbf{p}(0.20) = [0.4724,\ 0.1711,\ 0.3278,\ 0.0287]$ (system floor-takeover probability climbs rapidly to `32.78%`).
- At $t = 0.50\ \mathrm{s}$: $\mathbf{p}(0.50) = [0.2739,\ 0.2420,\ 0.4146,\ 0.0695]$.
- At $t = 2.00\ \mathrm{s}$: approaches the stationary distribution $[0.2295,\ 0.2908,\ 0.3933,\ 0.0863]$.

Maximum probability-conservation error across the trajectory is $3.77 \times 10^{-15}$, and centered finite-difference verification of the Kolmogorov ODE yields a residual of $8.04 \times 10^{-10}$.

**Degenerate-limit check**: Collapsing the four states to a two-state alternating chain $\mathbf{Q}_2 = \begin{pmatrix}-a & a \\ b & -b\end{pmatrix}$ yields the closed form $p_0(t) = \frac{b + a e^{-(a+b)t}}{a + b}$, matching our numerical solver to six decimal places at $t = 0.40\ \mathrm{s}$. Moreover, as $t \to 0^+$, $\exp(t\mathbf{Q}) = \mathbf{I} + t\mathbf{Q} + O(t^2)$, recovering the instantaneous hazard rates exactly.

**Bridging to neural models — Voice Activity Projection (VAP, `arXiv:2205.09812`)**: In real speech, transition hazards $\mathbf{Q}(t)$ are never static constants; they depend heavily on intonation, cadence, and semantic context. Ekstedt and Skantze partition the upcoming $2.0\ \mathrm{s}$ into 4 non-uniform bins (`0.2 s, 0.4 s, 0.6 s, 0.8 s`) and encode the binary activity of both speakers across all 4 bins into $2^{2 \times 4} = 256$ joint projection states.

A causal Transformer trained self-supervised on stereo dialogue audio outputs the 256-class posterior $\mathbf{p}_{\mathrm{VAP}}(t) \in \Delta^{255}$. Aggregating activity-weighted state probabilities yields future turn-shift probability $P_{\mathrm{shift}}$ and user-hold probability $P_{\mathrm{hold}}$:

$$P_{\mathrm{shift}}(t) = \sum_{s \in \mathcal{S}_{\mathrm{sys}>\mathrm{usr}}} p_{\mathrm{VAP}, s}(t), \qquad P_{\mathrm{hold}}(t) = \sum_{s \in \mathcal{S}_{\mathrm{usr}>\mathrm{sys}}} p_{\mathrm{VAP}, s}(t) \tag{9-25}$$

In experiment `E09-18`, partitioning all 256 states mutually exclusively conserves probability to exact **`1.0`**. At a phrase-final TRP, $P_{\mathrm{shift}} = \mathbf{0.9074}$ dominates $P_{\mathrm{hold}} = 0.0570$, and both flip symmetrically during a mid-utterance hold—a formulation that later inspired Smart-Turn and label-free pre-training of multi-stream duplex models.

#### Steps 4 & 5: Advanced Cross-Reference & Failure Boundary

For formal proofs of Perron–Frobenius stationary uniqueness for $\mathbf{Q}$, semigroup composition $\mathbf{P}(s+t)=\mathbf{P}(s)\mathbf{P}(t)$, and inhomogeneous time-varying hazard integrals, see [Appendix C §21.5](21_appendix-advanced-math.md#sec-21-5).

> **Section Failure Boundary**: Homogeneous CTMCs assume memoryless exponential sojourn times independent of elapsed state duration, whereas human turn durations follow unimodal log-normal distributions. Homogeneous chains therefore serve best for sub-second local hazard analysis or analytical baselines; production turn predictors must use neural architectures (such as VAP or full-duplex Transformers) emitting context-dependent time-varying hazards.

---

<a name="sec-9-5"></a>

## 9.5 Full-Duplex Quantitative Frontier, Licensing & 18 Zero-GPU Exercises

<a name="sec-9-5-1"></a>

### 9.5.1 Full-Duplex-Bench Frontier & the "Realization Gap"

Adhering strictly to the book's eight-element reporting standard (split, acoustic condition, setup, metric definition, matched baseline, aggregation, hardware, primary source), the table below compiles a matched-protocol **Full-Duplex-Bench v1 / v1.5** (`arXiv:2503.04721`, `2507.23159`) comparison from `2503.04721` Table III, PersonaPlex Table 2, `2609.21967`, and public evaluations.

Complete multi-turn streaming examiner **Full-Duplex-Bench v2** (`arXiv:2510.07838`, ACL 2026: Fast vs. Slow pacing across Daily, Correction, Entity Tracking, and Safety tasks) and disfluent multi-step tool-use **Full-Duplex-Bench v3** (`arXiv:2604.04847`) tables reside in [Chapter 13](13_evaluation-benchmarks-selection.md):

- **Protocol & Splits**: Full-Duplex-Bench v1 (4 automated single-turn dimensions: synthetic and CANDOR human pauses, backchannels, smooth turns, user interruptions) and FDB v1.5 (overlap stress tests: backchannel pass-through `BC-Through` and interruption answering `Int. Ans.`).
- **Metric Directions**: `Pause TOR` ($\downarrow$ lower = greater restraint), `BC TOR` ($\downarrow$), `BC JSD` ($\downarrow$), `Smooth Turn TOR` ($\uparrow$), `Smooth Lat.` ($\downarrow$ s), `Int. TOR` ($\uparrow$), `Int. GPT-4o` ($0$–$5$, $\uparrow$), `Int. Lat.` ($\downarrow$ s).

| Model | Primary Source & Version | Pause TOR Synth $\downarrow$ | Pause TOR CANDOR $\downarrow$ | BC TOR $\downarrow$ | BC JSD $\downarrow$ | Smooth Turn TOR $\uparrow$ | Smooth Lat. (s) $\downarrow$ | Int. TOR $\uparrow$ | Int. GPT-4o (0–5) $\uparrow$ | Int. Lat. (s) $\downarrow$ | FDB v1.5 Add-On Metrics |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **dGSLM** (textless baseline) | FDB v1 (`2503.04721`) | `0.934` | `0.935` | `0.691` | `0.934` | `0.975` | `0.352` | `0.917` | `0.201` | `2.531` | — |
| **Moshi (7B)** | FDB v1 (`2503.04721`) | `0.985` | `0.980` | `1.000` | `0.957` | `0.941` | `0.265` | **`1.000`** | `0.765` | **`0.257`** | — |
| **Freeze-Omni** | FDB v1 (`2503.04721`) | `0.642` | `0.481` | `0.636` | `0.997` | `0.336` | `0.953` | `0.867` | `3.615` | `1.409` | — |
| **Gemini Live** (v1 baseline) | FDB v1 (`2503.04721`) | `0.255` | `0.310` | **`0.091`** | `0.896` | `0.655` | `1.301` | `0.891` | `3.376` | `1.183` | — |
| **NVIDIA PersonaPlex-7B** | `2602.06053` Tab. 2 + v1.5 | `0.584` | `0.662` | `0.327` | **`0.649`** | **`0.992`** | **`0.070`** | **`1.000`** | `4.210` | `0.400` | BC-through **`41.8%`**; Int. Ans. **`71.0%`** |
| **NemotronLabs VoiceChat (11B)** | `2609.21967` (H100) | **`0.153`** | **`0.255`** | — | — | `0.820` | `0.448` | **`1.000`** | **`4.330`** | `0.480` | BC Resumption **`93.0%`** |
| **MiniCPM-o 4.5 (9B)** | FDB v1.5 (third-party eval) | — | — | — | — | — | — | — | — | — | BC-through **`52.0%`**; Int. Ans. **`66.0%`** |

![Figure 49 Full-Duplex-Bench Pareto frontier across turn latency, pause restraint (Pause TOR), and interruption response](../figures_en/fig49_ch09_fullduplex_bench_frontier.png)

Examining the table and **Figure 49** alongside experiment `E09-16`'s Pareto audit yields three core architectural lessons:

1. **Speed vs. restraint trade-off**: Early native dual-stream **Moshi** achieved `1.000` interruption yielding and `0.265 s` turn latency, yet seized the floor on nearly every pause (`Pause TOR = 0.985`, `BC TOR = 1.000`) while post-interruption coherence collapsed to `0.765/5`. Conversely, early half-duplex-leaning commercial baselines (Gemini Live v1) exhibited strong pause restraint (`Pause TOR = 0.255`) at the expense of `1.301 s` smooth-turn dead air.
2. **The 2026 Pareto duo**: In the `(Pause TOR, Smooth Latency)` plane, experiment `E09-16` confirms that **PersonaPlex-7B** (ultra-low **`0.070 s`** latency, best backchannel timing `JSD = 0.649`) and **NemotronLabs VoiceChat-11B** (tightest pause restraint **`0.153`**, highest coherence **`4.330`**, **`93.0%`** backchannel resumption) jointly anchor the 2026 open-source Pareto frontier.
3. **The 2026 "Realization Gap" & New Diagnostic Benchmarks**: Lu et al. (`2606.19453`), ICASSP HumDial (`arXiv:2604.21406`), and *ConversationalVoice* (`arXiv:2609.08147`) converge on one diagnosis: many full-duplex models remain brittle under subtle real overlaps and content-driven proactive barge-ins due to scarce clean dual-channel natural training corpora. Addressing this gap, **Talking Turns** (`arXiv:2503.01174`) evaluates turn succession, awkward silences, and backchannel fluency via a supervised judge, while **WildTurn** (`arXiv:2608.28630`) contributes ~`2,981` hours of real-world face-to-face and telephone stereo dialogues plus a Lightweight Proactive Speech Turn Controller.

<a name="sec-9-5-2"></a>

### 9.5.2 Four-Layer Open-Source Licensing Traps & Chapter Failure-Boundary Summary

When assembling a production full-duplex stack, algorithmic accuracy is only the first gate. Teams must audit **code license × weight license × data heritage × vendor lock-in clauses** (the book's authoritative Layer-1 four-layer licensing ledger resides in [Chapter 13 §13.5](13_evaluation-benchmarks-selection.md#sec-13-5); the table below highlights duplex-specific components checked in `E09-18`):

| Component | Role | Code / Weight License | Production Compliance Verdict |
|---|---|---|---|
| **Silero VAD** | Acoustic VAD (`~2 MB`) | `MIT` / `MIT` | **Unrestricted commercial default**; zero telemetry, no framework lock-in |
| **Daily / Pipecat Smart-Turn v3** | Audio-native EOT (`8 MB INT8`, 23 languages) | `BSD-2-Clause` / `BSD-2-Clause` | **Unrestricted commercial default**; independent of LiveKit ecosystem |
| **LiveKit Turn Detector** | Text EOT (`396 MB INT8` Qwen2.5-0.5B) | Plugin `Apache-2.0` / Weights **LiveKit proprietary restricted** | **Vendor lock-in risk**: permitted only inside LiveKit Agents; standalone or third-party integration prohibited |
| **TEN VAD / TEN Framework** | `10 ms` ultra-low-latency VAD & graph runtime | **Apache-2.0 + non-OSI restriction clauses** | **Anti-compete & edge restrictions**: prohibits competing with Agora and restricts end-device redistribution; requires legal sign-off |
| **NVIDIA PersonaPlex-7B** | Zero-shot voice/role dual-stream duplex model | `MIT` / **NVIDIA Open Model License** | **Commercially friendly** (retains Moshi/Mimi CC-BY-4.0 attribution notice) |
| **NVIDIA NemotronLabs VoiceChat (11B)** | Parallel tool-channel duplex model (`2609.21967`) | Open code / **`OpenMDW License Agreement v1.1`** | **Research-oriented open weights**: distinct from PersonaPlex's NVIDIA Open Model License; audit before commercial launch |
| **MiniCPM-o 4.5 (9B)** | `<12 GiB` on-device `1 Hz` audiovisual duplex | `Apache-2.0` / `Apache-2.0` | **Commercially friendly**; suited for on-device / private real-time audiovisual assistants |

Finally, the table below summarizes one-sentence falsifiable failure boundaries and engineering remedies across all six core mechanisms in this chapter for design reviews and incident triage:

| Mechanism | Operating Premise | One-Sentence Falsifiable Failure Boundary | Engineering Alternative / Remedy |
|---|---|---|---|
| **Fixed acoustic VAD hangover** | Clean single-speaker dictation or command prompts | Whenever clause-final and mid-utterance hesitation pauses overlap in `300–650 ms`, no fixed timer can simultaneously keep false cutoffs `<15%` and latency `<300 ms` | Layer audio-native EOT (Smart-Turn v3) or adaptive semantic-prosodic windowing (Eq. (9-7)) |
| **2-state `LISTEN/SPEAK` FSM** | Strict half-duplex command exchange without backchannels | User `200–400 ms` affirmations ("mm-hmm/yeah") trigger `100%` false-halt dead air, while mid-sentence hesitation triggers premature collisions | Upgrade to Lu et al.'s 5-state FSM adding `WAIT` and `DUAL` (Eqs. (9-3)–(9-4)) |
| **Speakerphone barge-in without AEC** | In-ear headphones or acoustically isolated audio | Speaker leakage above `-15 dB` drives raw VAD into persistent self-interruption loops during echo-only playback, breaking the call | Cascade `AEC3 / NLMS` ([Chapter 10 §10.3.3](10_voice-agent-engineering.md#sec-10-3-3) Eq. (10-12)) at client hardware boundary before NS / BVC |
| **Untruncated faster-than-real-time TTS** | `RTF >= 1.0` frame-synchronous synthesis | At `RTF = 0.15` synthesizing `8 s` ahead, a user barge-in at `2 s` leaves `>70%` unheard phantom text in history, inducing false "as I just said" claims | Invoke client `conversation.item.truncate` ([Chapter 10 §10.3.2](10_voice-agent-engineering.md#sec-10-3-2)) or neural Self-Listening (Eq. (9-8)) |
| **FIFO sliding-window dual-stream LM** | Short calls with total frames $< W$ | Once turn count exceeds window cap $W$, prompt attention mass collapses to zero and speaker timbre/persona drift away | Apply PersonaPlex permanent KV pinning (Eq. (9-15)) + `440 Hz` prefill sentinel |
| **In-band tool calling on native S2S** | Pure chitchat or zero external API calls | Executing `>1 s` database/API calls inline inside a clock-locked audio stream exposes `>1.5 s` dead air or corrupts acoustic cadence | Use DuplexSLA 3-channel (Eq. (9-9)), VoiceChat parallel channels (Eq. (9-21)), or Chapter 10 cerebellum-cerebrum decoupling |

<a name="sec-9-5-3"></a>

### 9.5.3 18 Zero-GPU Exercises (E09-01 – E09-18)

All 18 exercises execute via deterministic zero-GPU NumPy scripts. Kernels live in [`duplex_state_machine.py`](../codes/chapters/ch09/core/duplex_state_machine.py) and [`vad_eot_hangover.py`](../codes/chapters/ch09/core/vad_eot_hangover.py), the unified driver is [`chapter09_experiments.py`](../codes/chapters/ch09/chapter09_experiments.py), and all 10 stereo demos are synthesized by [`generate_ch09_audio.py`](../codes/chapters/ch09/examples/generate_ch09_audio.py). Run the following from the repository root to verify all 18 numerical tables and 10 WAV files in under `0.5 s`:

```bash
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments
.venv/bin/python -m codes.chapters.ch09.examples.generate_ch09_audio --check
```

The 18 exercises mirror the chapter's dual-track layout in two difficulty tiers below. Complete the core full-duplex pipeline and architecture problems first, then tackle the advanced PersonaPlex, CTMC, and VAP extensions:

| Exercise Tier | IDs | Core Topics & Linked Sections |
|---|---|---|
| **Core & Foundational Exercises** | `E09-01`–`E09-10`, `E09-13`–`E09-16` | Human TRP & 5-state FSM (§9.1), acoustic VAD, semantic EOT, AEC & rollback (§9.2), L0–L3 latency & Moshi/MiniCPM-o/SyncLLM/VoiceChat (§9.3), FDB Pareto audit (§9.5) |
| **★ Advanced & Frontier Exercises** | `E09-11`, `E09-12`, `E09-17`, `E09-18` | PersonaPlex permanent KV pinning & $440\ \mathrm{Hz}$ sentinel (§9.3.3), 4-state CTMC turn-hazard ODE & VAP 256-state marginal conservation plus license filtering (§9.4, §9.5) |

<a id="e09-01"></a>

#### E09-01: Human TRP Gap Distribution and Levinson's Cognitive Paradox

On $N = 2{,}000$ simulated cross-linguistic turn gaps (seed $901$, $25\ \mathrm{ms}$ bins), report the mode, median, negative-offset overlap share, and share within $[0, 400]\ \mathrm{ms}$. Then apply Eqs. (9-1)–(9-2) for $T_{\mathrm{plan}} = 600.0\ \mathrm{ms}$ and modal gap $\Delta_{\mathrm{TRP}} = 200.0\ \mathrm{ms}$ to compute the required anticipatory planning lead time and overlap ratio.

**Reference Answer**: The simulated cross-linguistic distribution peaks at a mode of $212.5\ \mathrm{ms}$ with median $190.5\ \mathrm{ms}$. Exactly $77.0\%$ ($0.7700$) of turn transfers fall inside $[0, 400]\ \mathrm{ms}$, while $12.95\%$ ($0.1295$) occur as brief negative-offset overlaps.

Plugging $T_{\mathrm{plan}} = 600.0\ \mathrm{ms}$ and $\Delta_{\mathrm{TRP}} = 200.0\ \mathrm{ms}$ into Eq. (9-2) gives

$$
T_{\mathrm{lead}} = T_{\mathrm{plan}} - \Delta_{\mathrm{TRP}} = 600.0 - 200.0 = 400.0\ \mathrm{ms}, \qquad
\frac{T_{\mathrm{lead}}}{T_{\mathrm{plan}}} = \frac{400.0}{600.0} \approx 0.6667.
$$

Humans thus execute at least $66.67\%$ of response planning while still listening. Natural full-duplex agents must likewise anticipate turn endings rather than waiting passively for prolonged silence.

<a id="e09-02"></a>

#### E09-02: Acoustic VAD Schmitt Hysteresis and the Hangover Latency Tax

Evaluate a dual-threshold Schmitt VAD (high $0.65$, low $0.35$, onset $2$ frames, $20\ \mathrm{ms}$ hop) on a $61$-frame speech trace containing an $80\ \mathrm{ms}$ plosive closure, a $240\ \mathrm{ms}$ mid-sentence hesitation, and $300\ \mathrm{ms}$ final silence. Test hangover settings $N_{\mathrm{hang}} \in \{1, 5, 13\}$ frames and compute each setting's endpoint count and latency tax (Eq. (9-6)).

**Reference Answer**: Increasing hangover frames trades false fragmentation directly against fixed endpointing lag:

| Hangover $N_{\mathrm{hang}}$ | Hangover Tax $\Delta_{\mathrm{hang}}$ | Detected Endpoints | Segmentation Behavior |
|---|---|---|---|
| $1$ frame | $20.0\ \mathrm{ms}$ | $3$ | Breaks on both the $80\ \mathrm{ms}$ plosive and $240\ \mathrm{ms}$ pause |
| $5$ frames | $100.0\ \mathrm{ms}$ | $2$ | Bridges the $80\ \mathrm{ms}$ plosive, still cuts off on the $240\ \mathrm{ms}$ hesitation |
| $13$ frames | $260.0\ \mathrm{ms}$ | $1$ | Preserves the turn, but adds a fixed $260.0\ \mathrm{ms}$ tax |

Pure acoustic hangover cannot beat this trade-off: suppressing a $240\ \mathrm{ms}$ thinking pause forces a $260\ \mathrm{ms}$ tax on every completed turn, already exceeding the $200\ \mathrm{ms}$ human cadence.

<a id="e09-03"></a>

#### E09-03: Fixed Acoustic Silence Timer vs. Adaptive Semantic/Prosodic EOT

Using Eq. (9-7) ($\tau_{\min} = 180\ \mathrm{ms}$, $\tau_{\max} = 1{,}200\ \mathrm{ms}$, $\gamma = 1.5$) with $p_{\mathrm{eot}} = 0.65 p_{\mathrm{sem}} + 0.35 p_{\mathrm{pros}}$:

1. Compute adaptive timeouts and trigger decisions for a complete turn ($p_{\mathrm{sem}} = 0.90$, $p_{\mathrm{pros}} = 0.85$, silence $320\ \mathrm{ms}$) and a hesitation ($p_{\mathrm{sem}} = 0.15$, $p_{\mathrm{pros}} = 0.20$, silence $420\ \mathrm{ms}$).
2. On the $N = 400$ overlapping-pause benchmark (seed $903$), compare a fixed $400\ \mathrm{ms}$ acoustic timer against adaptive EOT on ROC AUC, false-cutoff rate, and mean completion wait.

**Reference Answer**: The complete turn yields $p_{\mathrm{eot}} = 0.8825$ and an adaptive timeout of $221.08\ \mathrm{ms}$, firing cleanly at $320\ \mathrm{ms}$. The hesitation yields $p_{\mathrm{eot}} = 0.1675$ and stretches its timeout to $954.78\ \mathrm{ms}$, holding patiently at $420\ \mathrm{ms}$.

On the $400$-sample benchmark where pause durations overlap heavily, adaptive EOT raises ROC AUC from $0.5895$ to $0.9918$ ($+0.4023$ gain). False cutoffs fall from $59.5\%$ down to $3.0\%$, while mean wait on genuine completions drops from $400\ \mathrm{ms}$ to $269.69\ \mathrm{ms}$.

Semantic and prosodic finality cues dissolve the acoustic speed-vs.-restraint dilemma.

<a id="e09-04"></a>

#### E09-04: Deepgram Flux Speculative Pre-Computation and Cancel Ledger

An eager EOT detector fires $\Delta_{\mathrm{eager}} = 180.0\ \mathrm{ms}$ ahead of final confirmation to pre-launch an LLM with $T_{\mathrm{TTFT}} = 200.0\ \mathrm{ms}$. If the user resumes speaking, $12$ speculative tokens are discarded versus a $60$-token normal turn ($20\%$ cost on miss). Apply [Chapter 10 §10.2.3 Eq. (10-6)](10_voice-agent-engineering.md#sec-10-2-3) (identifying $p_{\mathrm{hit}} = 1 - p_{\mathrm{res}}$, $\Delta_{\mathrm{eager}} = T_{\mathrm{lead}}$, and $r_{\mathrm{spec}} = N_{\mathrm{spec}} / N_{\mathrm{turn}}$) for hit probabilities $p_{\mathrm{hit}} = 0.78$ and $p_{\mathrm{hit}} = 0.50$.

**Reference Answer**: Each hit hides $\min(180.0, 200.0) = 180.0\ \mathrm{ms}$ of latency, while each false alarm discards $12 / 60 = 20.0\%$ of a normal turn's tokens. Evaluating [Chapter 10 §10.2.3 Eq. (10-6)](10_voice-agent-engineering.md#sec-10-2-3) gives:

- At $p_{\mathrm{hit}} = 0.78$: expected latency saved is $0.78 \times 180.0 = 140.4\ \mathrm{ms}$, at only $(1 - 0.78) \times 20.0\% = 4.4\%$ wasted compute.
- At $p_{\mathrm{hit}} = 0.50$: expected latency saved remains $90.0\ \mathrm{ms}$, at $10.0\%$ wasted compute.

Trading under $5\%$ extra inference tokens for over $140\ \mathrm{ms}$ of perceived latency reduction makes speculative EOT one of the highest-leverage optimizations in cascaded voice agents.

<a id="e09-05"></a>

#### E09-05: Lu et al. Five-State Full-Duplex FSM vs. Naive Binary VAD

Run a $21$-frame ($80\ \mathrm{ms}$/tick) dialogue containing a $320\ \mathrm{ms}$ hesitation ($p_{\mathrm{eot}} = 0.20$), a clean TRP ($p_{\mathrm{eot}} = 0.88$), a $240\ \mathrm{ms}$ soft backchannel ($p_{\mathrm{int}} = 0.18$), and a strong barge-in ($p_{\mathrm{int}} = 0.85$, 2-frame confirm). Compare the 5-state FSM (Eqs. (9-3)–(9-4)) against a naive 2-state VAD on visited states and error counts.

**Reference Answer**: The 5-state FSM visits all five states (`IDLE`, `LISTEN`, `WAIT`, `SPEAK`, `DUAL`) with zero errors. It holds `WAIT` during hesitation ($0$ premature takeovers), passes smoothly through `DUAL` for $1$ uninterrupted backchannel resumption, and yields cleanly on $1$ confirmed barge-in.

Without `WAIT` or `DUAL` states, the naive 2-state VAD triggers $2$ premature hesitation takeover frames and suffers $1$ false halt during the gentle user backchannel. Dedicated hesitation and dual-speech states are the minimal structural safeguard for natural conversational etiquette.

<a id="e09-06"></a>

#### E09-06: Four-Class Acoustic-Semantic Overlap Discrimination

Apply Eq. (9-5) plus the physical front-end gates (harmonicity $< 0.35$ for ambient noise, SNR $< 3.0\ \mathrm{dB}$ for side-talk, barge-in cutoff $0.55$) to four overlap events during system playback:

1. Gentle backchannel: $280\ \mathrm{ms}$, slope $7.0\ \mathrm{dB}/100\ \mathrm{ms}$, lexical BC prior $0.92$, SNR $14.0\ \mathrm{dB}$, harmonicity $0.80$.
2. Strong barge-in: $520\ \mathrm{ms}$, slope $18.0\ \mathrm{dB}/100\ \mathrm{ms}$, lexical BC prior $0.05$, SNR $16.0\ \mathrm{dB}$, harmonicity $0.82$.
3. Far-field side-talk: $900\ \mathrm{ms}$, SNR $1.2\ \mathrm{dB}$, harmonicity $0.72$.
4. Cough transient: $190\ \mathrm{ms}$, slope $22.0\ \mathrm{dB}/100\ \mathrm{ms}$, SNR $15.0\ \mathrm{dB}$, harmonicity $0.18$.

**Reference Answer**: Combining the physical gates with Eq. (9-5) separates all four classes cleanly:

| Overlap Event | Gate & Barge-In Score $S_{\mathrm{barge}}$ | Predicted Class | System Decision |
|---|---|---|---|
| Gentle backchannel | Passes gates; score $0.0801 < 0.55$ | Backchannel | Continue dual speech |
| Strong barge-in | Passes gates; score $0.8554 \ge 0.55$ | Barge-in | Yield and roll back |
| Far-field side-talk | Fails SNR ($1.2 < 3.0\ \mathrm{dB}$); score $0.15$ | Side-talk | Ignore and continue |
| Cough transient | Fails harmonicity ($0.18 < 0.35$); score $0.05$ | Ambient noise | Ignore and continue |

Cheap physical gates discard coughs and bystanders immediately, leaving duration, onset slope, and lexical priors to resolve backchannels versus genuine floor seizures.

<a id="e09-07"></a>

#### E09-07: Speaker-Echo Self-Interruption Loop and NLMS AEC Rescue

Simulate a $16\ \mathrm{kHz}$, $1.60\ \mathrm{s}$ multipath room coupling model (see [Chapter 10 §10.3.3](10_voice-agent-engineering.md#sec-10-3-3), direct lag $18$ samples at gain $0.42$ plus two late reflections, seed $907$) with system speech across $[0.05, 1.55]\ \mathrm{s}$ and user barge-in starting at $1.05\ \mathrm{s}$. Apply a $48$-tap NLMS AEC with Geigel + near-end energy DTD weight-freeze ($\mu = 0.60$, $\epsilon = 10^{-4}$, [Chapter 10 §10.3.3](10_voice-agent-engineering.md#sec-10-3-3) Eq. (10-12)) and compare ERLE, echo-only false self-interruptions ($[0.35, 1.00]\ \mathrm{s}$), and detected barge-in frames ($20\ \mathrm{ms}$ hop, VAD threshold $0.60$).

**Reference Answer**: Without echo cancellation, loudspeaker leakage back into the microphone trips the acoustic VAD across $32$ frames during echo-only playback, locking the agent into a self-interruption loop.

Adding the $48$-tap NLMS canceller achieves $27.76\ \mathrm{dB}$ ERLE over the steady echo-only window. False self-interruption frames drop from $32$ down to exact $0$, while genuine near-end barge-in remains fully intact with $15$ detected frames.

Hardware-boundary AEC is therefore non-negotiable for speakerphone full-duplex deployment; downstream semantic models cannot reliably untangle raw uncancelled self-echo.

<a id="e09-08"></a>

#### E09-08: Faster-Than-Real-Time Phantom Context and Heard-Prefix Rollback

A streaming TTS engine ($\mathrm{RTF} = 0.15$) synthesizes an $18$-word, $8{,}000.0\ \mathrm{ms}$ flight announcement. The user interrupts at $2{,}000.0\ \mathrm{ms}$ with an $80.0\ \mathrm{ms}$ buffer flush delay, and words whose midpoints occur by the cutoff count as heard. Compute wall-clock synthesis time, played cutoff $t_{\mathrm{end}}$, heard word count, pruned phantom words, and corruption prevented.

**Reference Answer**: Running nearly $7\times$ faster than real time, synthesis finishes all $8{,}000.0\ \mathrm{ms}$ of audio in just $1{,}200.0\ \mathrm{ms}$—a full $800\ \mathrm{ms}$ before the user even speaks.

Adding the $80.0\ \mathrm{ms}$ flush delay places the played-audio cutoff at $t_{\mathrm{end}} = 2{,}080.0\ \mathrm{ms}$. Only the first $5$ words ("Your flight to Chicago departs", ending at $1{,}980\ \mathrm{ms}$) pass the midpoint test, whereas word $6$ centers at $2{,}090\ \mathrm{ms}$.

Truncating history at $t_{\mathrm{end}}$ (client protocol in [Chapter 10 §10.3.2 Eq. (10-10)](10_voice-agent-engineering.md#sec-10-3-2); neural Self-Listening counterpart in Eq. (9-8)) prunes $13$ unheard phantom words—preventing $13/18 = 72.22\%$ context corruption so the model never falsely claims it already announced the gate or confirmation code.

<a id="e09-09"></a>

#### E09-09: L0–L3 Full-Duplex Architectural Latency-Floor Ledger

Audit end-to-end voice-to-voice response latency across four architectures:

1. Typical L0 cascade: $20 + 35 + 180 + 140 + 180 + 60 + 120 + 50\ \mathrm{ms}$.
2. Speculative L0 cascade: $20 + 25 + 90 + 60 + 95 + 30 + 65 + 40\ \mathrm{ms}$.
3. L1 frozen-LLM sidecar chunking: $80 + 120 + 110 + 60\ \mathrm{ms}$.
4. L2 lockstep dual-stream Moshi ($12.5\ \mathrm{Hz}$, $\Delta_a = 1$, plus $40.0\ \mathrm{ms}$ compute overhead).

Compute each tier's latency and L2's speedup over the typical L0 cascade.

**Reference Answer**: Summing every pipeline stage exposes the architectural latency hierarchy:

| Architecture Tier | End-to-End Latency | Comparison vs. $200\ \mathrm{ms}$ Human Rhythm |
|---|---|---|
| Typical L0 cascade | $785.0\ \mathrm{ms}$ | Noticeably sluggish ($\approx 4\times$ human gap) |
| Speculative L0 cascade | $425.0\ \mathrm{ms}$ | Usable, yet still noticeably delayed |
| L1 sidecar chunking | $370.0\ \mathrm{ms}$ | Trims stage handoffs while preserving frozen LLM |
| L2 Moshi dual-stream | $160.0\ \mathrm{ms}$ theory / $200.0\ \mathrm{ms}$ practical | Matches natural cadence ($3.925\times$ faster than L0) |

Eliminating sequential module handoffs lets L2 compress typical L0 latency by $785.0 / 200.0 = 3.925\times \approx 3.93\times$ right down to the $200\ \mathrm{ms}$ human turn-taking floor.

<a id="e09-10"></a>

#### E09-10: Moshi 12.5 Hz RQ-Transformer Acoustic Delay and Chain-Rule Check

For Moshi ($f_r = 12.5\ \mathrm{Hz}$, $Q = 8$ codebooks per speaker, vocabulary $V_q = 2{,}048$), use Eqs. (9-11)–(9-14) to find algorithmic latency at $\Delta_a \in \{1, 2\}$, single-stream bitrate, total concurrent streams, and verify exact chain-rule factorization on one toy tick (seed $910$).

**Reference Answer**: With $80.0\ \mathrm{ms}$ frame ticks, Eq. (9-14) yields theoretical latency $160.0\ \mathrm{ms}$ at $\Delta_a = 1$ and $240.0\ \mathrm{ms}$ at $\Delta_a = 2$. Each audio stream carries $12.5 \times 8 \times \log_2(2{,}048) = 1{,}100\ \mathrm{bps} = 1.1\ \mathrm{kbps}$, and the model tracks $1 + 2\times 8 = 17$ concurrent streams (1 Inner Monologue plus 16 dual-channel codebooks).

On the toy tick, the temporal text log-probability ($-5.86064941$) plus the 8-codebook depth sum ($-21.88616320$) equals the joint log-likelihood ($-27.74681261$) with exact $0.0$ residual. Hierarchical RQ factorization thus achieves $80\ \mathrm{ms}$ synchronous decoding without approximating the joint distribution.

<a id="e09-11"></a>

#### E09-11: ★ PersonaPlex Permanent KV Pinning vs. FIFO Sliding Eviction

Track a Temporal Transformer head with window capacity $W = 64$, voice/role prompt length $S_p = 16$, and head dim $32$ out to step $239$ (seed $911$). Using Eqs. (9-15)–(9-17), compare FIFO sliding eviction against permanent KV pinning at checkpoints $t \in \{24, 63, 80, 239\}$ on prompt attention mass $\alpha_{\mathrm{prompt}}(t)$ and persona cosine alignment.

**Reference Answer**: Comparing both cache policies across the window boundary pinpoints long-turn persona drift:

| Checkpoint Step $t$ | FIFO Prompt Mass | Pinned Prompt Mass | FIFO Persona Cosine | Pinned Persona Cosine |
|---|---|---|---|---|
| $24$ (in-window) | $0.718616$ | $0.718616$ | $0.978935$ | $0.978935$ |
| $63$ (boundary) | $0.302610$ | $0.302610$ | $0.870378$ | $0.870378$ |
| $80$ (post-window) | $0.000000$ | $0.323659$ | $-0.121553$ | $0.865233$ |
| $239$ (long call) | $0.000000$ | $0.271385$ | $0.014141$ | $0.877110$ |

Once $t \ge W$, FIFO evicts all $16$ prompt tokens: prompt attention drops to $0.0$ and persona alignment collapses into noise. Reserving $16$ permanent sink slots keeps attention mass at $0.27$–$0.32$ and preserves $> 0.86$ timbre-role consistency indefinitely.

<a id="e09-12"></a>

#### E09-12: ★ PersonaPlex 440 Hz Pure-Sine Sentinel Spectral Separation

Over $0.32\ \mathrm{s}$ at $16\ \mathrm{kHz}$ (seed $912$), compare three user-channel prefill inputs: a $440\ \mathrm{Hz}$ pure sine sentinel, $-50\ \mathrm{dBFS}$ room silence, and broadband $130\ \mathrm{Hz}$ formant speech. Compute $\pm 20\ \mathrm{Hz}$ band concentration $C_{440}$ and Wiener spectral flatness $\mathrm{SF}$ (Eq. (9-18)), plus calibrated prefill premature-speech probability.

**Reference Answer**: Spectral separation cleanly isolates the artificial sentinel from both natural silence and speech:

| User-Channel Input | $440\ \mathrm{Hz}$ Concentration $C_{440}$ | Spectral Flatness $\mathrm{SF}$ | Prefill Premature-Speak Prob. |
|---|---|---|---|
| $440\ \mathrm{Hz}$ pure sine | $0.999999$ | $0.000000$ | $0.000611$ |
| Quiet room silence | $0.003730$ | $0.574560$ | $0.845765$ |
| Broadband formant speech | $0.000272$ | $0.033996$ | — |

In duplex pretraining data, user silence acts as a strong TRP cue inviting the model to speak immediately ($0.845765$ premature probability). Injecting an unmistakable out-of-distribution $440\ \mathrm{Hz}$ pure tone suppresses premature speech by over $1{,}000\times$ down to $0.000611$.

<a id="e09-13"></a>

#### E09-13: MiniCPM-o 4.5 Omni-Flow 1 Hz Proactive TDM Token and KV Budget

Using Eq. (9-19), audit MiniCPM-o 4.5's $1\ \mathrm{Hz}$ Omni-Flow TDM schedule: each $1.0\ \mathrm{s}$ slice encodes $64$ vision tokens, $10$ audio tokens, $2$ delimiters, and $1$ gate token; `SPEAK` slices emit $5$ LLM text tokens and hand off $25\ \mathrm{Hz}$ FSQ tokens to CosyVoice2. Evaluate the $6\ \mathrm{s}$ trace `[LISTEN, LISTEN, SPEAK, SPEAK, LISTEN, SPEAK]` and $1$-minute KV growth at $50\%$ speaking duty cycle.

**Reference Answer**: Every $1.0\ \mathrm{s}$ slice requires $64 + 10 + 2 = 76$ perception tokens. Adding the gate and output tokens gives $77$ LLM KV tokens per `LISTEN` slice and $82$ per `SPEAK` slice (plus $25$ decoupled CosyVoice2 FSQ tokens).

Across $3$ `LISTEN` and $3$ `SPEAK` slices ($6\ \mathrm{s}$ total), backbone KV grows by $3\times 77 + 3\times 82 = 477$ tokens while CosyVoice2 emits $75$ FSQ tokens. At $50\%$ speaking duty cycle ($79.5$ KV tokens/s), $1$-minute growth is $4{,}770.0$ tokens/min.

Offloading high-rate acoustic synthesis to a decoupled lightweight head keeps on-device multimodal KV caches compact over extended live sessions.

<a id="e09-14"></a>

#### E09-14: SyncLLM Synchronous Chunk Lookahead and WAN RTT Bound

For SyncLLM with chunk duration $T_c = 200.0\ \mathrm{ms}$ and server inference $T_{\mathrm{infer}} = 45.0\ \mathrm{ms}$, evaluate Eq. (9-20) over RTTs $\{40, 160, 310, 420\}\ \mathrm{ms}$ for lookahead $L_a \in \{1, 2\}$. Report each setting's maximum stall-free RTT and underrun duration at $420\ \mathrm{ms}$ RTT.

**Reference Answer**: Substituting into Eq. (9-20), $\mathrm{RTT}_{\max} = 2(L_a T_c - T_{\mathrm{infer}})$, gives both operating envelopes:

- **$L_a = 1$ ($200.0\ \mathrm{ms}$ buffer)**: Maximum stall-free RTT is $2(200.0 - 45.0) = 310.0\ \mathrm{ms}$. At $420\ \mathrm{ms}$ RTT, arrival time $210.0 + 45.0 = 255.0\ \mathrm{ms}$ overruns the buffer, causing a $55.0\ \mathrm{ms}$ playback stall.
- **$L_a = 2$ ($400.0\ \mathrm{ms}$ buffer)**: Maximum stall-free RTT expands to $2(400.0 - 45.0) = 710.0\ \mathrm{ms}$, achieving $0.0\ \mathrm{ms}$ underrun at $420\ \mathrm{ms}$ RTT.

Production deployments should adapt $L_a$ to live client RTT, absorbing WAN jitter without paying unnecessary latency on fast local links.

<a id="e09-15"></a>

#### E09-15: Freeze-Omni L1 Sidecar Isolation and VoiceChat Parallel Tool Channel

Evaluate two practical production mechanisms:

1. Classify three 4D chunk hidden states representing ongoing user speech, turn completion, and barge-in through a Freeze-Omni L1 sidecar head and audit the frozen LLM backbone gradient norm.
2. During a $T_{\mathrm{tool}} = 1{,}400.0\ \mathrm{ms}$ API call ($T_{\mathrm{TTFP}} = 180.0\ \mathrm{ms}$), compare serial blocking dead air against NemotronLabs VoiceChat (Eq. (9-21)) speaking a $T_{\mathrm{hold}} = 1{,}100.0\ \mathrm{ms}$ parallel on-hold phrase.

**Reference Answer**: The L1 sidecar cleanly predicts `CONTINUE_LISTEN`, `START_SPEAK`, and `STOP_SPEAK_BARGEIN` while maintaining an exact $0.0$ gradient norm on the frozen LLM backbone, protecting core reasoning fidelity.

For external tool execution, serial blocking exposes $1{,}400.0 + 180.0 = 1{,}580.0\ \mathrm{ms}$ of dead air. Speaking the $1{,}100.0\ \mathrm{ms}$ filler in parallel via Eq. (9-21) cuts total silence to

$$
\Delta_{\mathrm{dead\text{-}air}}^{\mathrm{parallel}} = 180.0 + \max(0,\; 1{,}400.0 - 1{,}100.0) = 480.0\ \mathrm{ms},
$$

a $69.62\%$ dead-air reduction ($1{,}100.0\ \mathrm{ms}$ masked) that eliminates awkward pauses in tool-calling voice agents.

<a id="e09-16"></a>

#### E09-16: Full-Duplex-Bench Metric Calculation and Pareto Frontier Audit

Complete a two-part benchmark audit:

1. Compute Full-Duplex-Bench v1/v1.5 metrics on a 10-trial toy dialogue ($2/10$ pause takeovers, $1/10$ BC takeover, emitted vs. human BC histograms $(0.10, 0.35, 0.35, 0.15, 0.05)$ vs. $(0.12, 0.38, 0.30, 0.14, 0.06)$, $9/10$ smooth turns at $0.2022\ \mathrm{s}$, $10/10$ interruptions at $0.37\ \mathrm{s}$, $9/10$ v1.5 BC resumptions) and check identical-distribution JSD.
2. Extract the 2D Pareto frontier minimizing both Pause TOR and Smooth Turn Latency across five verified models: Moshi-7B ($0.985, 0.265\ \mathrm{s}$), Freeze-Omni ($0.642, 0.953\ \mathrm{s}$), Gemini-Live-v1 ($0.255, 1.301\ \mathrm{s}$), PersonaPlex-7B ($0.584, 0.070\ \mathrm{s}$), and NemotronLabs-VoiceChat-11B ($0.153, 0.448\ \mathrm{s}$).

**Reference Answer**: The toy audit yields $\mathrm{Pause\ TOR} = 0.20$, $\mathrm{BC\ TOR} = 0.10$, $\mathrm{BC\ JSD} = 0.0029$ (with exact $0.0$ self-JSD), $\mathrm{Smooth\ Turn\ TOR} = 0.90$ ($0.2022\ \mathrm{s}$), $\mathrm{Interruption\ TOR} = 1.00$ ($0.3700\ \mathrm{s}$), and v1.5 $\mathrm{BC\ Resumption} = 90.0\%$.

Checking pairwise dominance, PersonaPlex-7B strictly beats Moshi-7B and Freeze-Omni on both axes, while NemotronLabs-VoiceChat-11B strictly beats Freeze-Omni and Gemini-Live-v1. The verified Pareto frontier consists solely of **`PersonaPlex-7B`** ($70\ \mathrm{ms}$ speed leader) and **`NemotronLabs-VoiceChat-11B`** ($0.153$ restraint leader).

Selecting a full-duplex model therefore means choosing an operating point on the speed-vs.-restraint frontier rather than chasing a single scalar score.

<a id="e09-17"></a>

#### E09-17: ★ Four-State CTMC Turn-Taking Hazard Evolution

Given the 4-state joint voice-activity generator $\mathbf{Q}$ in Eq. (9-22) (states $(0,0)$ silence, $(1,0)$ user, $(0,1)$ system, $(1,1)$ overlap; exit rates $4.5, 2.0, 2.2, 5.0\ \mathrm{s}^{-1}$; silence-to-sys rate $3.0\ \mathrm{s}^{-1}$; overlap-to-usr rate $2.8\ \mathrm{s}^{-1}$), start from mutual silence $\mathbf{p}(0) = (1, 0, 0, 0)$. Compute sojourn times, competing-risk probabilities, transient distributions at $t \in \{0.20, 0.50, 2.00\}\ \mathrm{s}$ (Eqs. (9-23)–(9-24)), conservation error, and Kolmogorov ODE residual.

**Reference Answer**: Expected sojourn times $\mathbb{E}[T_i] = 1/(-Q_{ii})$ are $0.222222\ \mathrm{s}$, $0.500000\ \mathrm{s}$, $0.454545\ \mathrm{s}$, and $0.200000\ \mathrm{s}$. Competing-risk jump probabilities equal $3.0 / 4.5 = 0.666667$ for silence-to-system takeover and $2.8 / 5.0 = 0.560000$ for user barge-in resolution from overlap.

Matrix exponentiation $\mathbf{p}(t) = \mathbf{p}(0)\exp(t\mathbf{Q})$ yields the transient evolution:

| Horizon $t$ | Silence $(0,0)$ | User $(1,0)$ | System $(0,1)$ | Overlap $(1,1)$ |
|---|---|---|---|---|
| $0.20\ \mathrm{s}$ | $0.472378$ | $0.171111$ | $0.327806$ | $0.028706$ |
| $0.50\ \mathrm{s}$ | $0.273903$ | $0.241990$ | $0.414568$ | $0.069540$ |
| $2.00\ \mathrm{s}$ | $0.229548$ | $0.290836$ | $0.393325$ | $0.086290$ |

Maximum probability conservation error is $3.77\times 10^{-15}$, and the Kolmogorov forward ODE residual is $8.04\times 10^{-10}$. Modeling dialogue as a continuous-time hazard process explains smoothly why takeover likelihood rises monotonically with pause duration.

<a id="e09-18"></a>

#### E09-18: ★ VAP 256-State Marginal Conservation and License Compliance Filter

Solve two complementary problems:

1. Over the $256$-state Voice Activity Projection space ($2^{2\times 4}$ over $0.2, 0.4, 0.6, 0.8\ \mathrm{s}$ bins, Eq. (9-25)), evaluate $P_{\mathrm{shift}}$, $P_{\mathrm{hold}}$, and total probability conservation for TRP logits ($1.1 S_{\mathrm{sys}} - 1.2 S_{\mathrm{usr}}$) versus hold logits ($1.2 S_{\mathrm{usr}} - 1.1 S_{\mathrm{sys}}$).
2. Filter six major components for OSI-clean, vendor-lock-free commercial deployment: Silero-VAD (MIT), TEN-VAD (non-compete clause), LiveKit-Turn-Detector (platform-locked), Smart-Turn-v3 (BSD-2-Clause), PersonaPlex-7B (MIT + NVIDIA Open Model), and MiniCPM-o-4.5 (Apache-2.0).

**Reference Answer**: Summing shift, hold, and tie partitions over all $256$ states confirms exact $1.000000$ probability conservation. Under TRP logits, $P_{\mathrm{shift}} = 0.907412$ and $P_{\mathrm{hold}} = 0.057039$; under mid-turn hold logits, the probabilities invert symmetrically to $P_{\mathrm{shift}} = 0.057039$ and $P_{\mathrm{hold}} = 0.907412$.

Applying the 4-layer commercial compliance gate excludes TEN-VAD (non-compete rider) and LiveKit-Turn-Detector (vendor lock-in), yielding four unrestricted components: **`Silero-VAD`**, **`Smart-Turn-v3`**, **`PersonaPlex-7B`**, and **`MiniCPM-o-4.5`**. Auditing licensing alongside turn-taking accuracy prevents costly production rewrites.

---

## Primary References and Further Reading

1. Sacks, H., Schegloff, E. A., & Jefferson, G. (1974). *A Simplest Systematics for the Organization of Turn-Taking for Conversation*. *Language*, 50(4), 696–735.
2. Stivers, T., Enfield, N. J., Brown, P., et al. (2009). *Universals and Cultural Variation in Turn-Taking in Conversation*. *PNAS*, 106(26), 10587–10592.
3. Levinson, S. C. (2016). *Turn-Taking in Human Communication — Origins and Implications for Language Processing*. *Trends in Cognitive Sciences*, 20(1), 6–14.
4. Westhausen, N. L., & Meyer, B. T. (2020). *Dual-Signal Transformation LSTM Network for Real-Time Noise Suppression* (DTLN, `arXiv:2005.07551`); *Acoustic Echo Cancellation with the Dual-Signal Transformation LSTM Network* (DTLN-aec, `arXiv:2010.14337`).
5. Ekstedt, E., & Skantze, G. (2020). *TurnGPT: A Transformer-Based Language Model for Predicting Turn-Taking in Spoken Dialog*. Findings of EMNLP 2020, `arXiv:2010.10874`.
6. Schröter, H., Escalante-B., A. N., Rosenkranz, T., & Maier, A. (2021–2023). *DeepFilterNet* (`arXiv:2110.05588`); *DeepFilterNet2* (`arXiv:2205.05474`); *DeepFilterNet: Perceptually Motivated Real-Time Speech Enhancement* (DeepFilterNet3, `arXiv:2305.08227`).
7. Ekstedt, E., & Skantze, G. (2022). *Voice Activity Projection: Self-Supervised Learning of Turn-Taking Events* (VAP). Interspeech 2022, `arXiv:2205.09812`.
8. Nguyen, T. A., Kharitonov, E., Copet, J., et al. (2023). *Generative Spoken Dialogue Language Modeling* (dGSLM). *TACL* 2023, `arXiv:2203.16502`.
9. Ma, Z., Song, Y., Du, C., et al. (2024). *Language Model Can Listen While Speaking* (LSLM). `arXiv:2408.02622`.
10. Veluri, B., Peloquin, B., Yu, B., Gong, H., & Gollakota, S. (2024). *Beyond Turn-Based Interfaces: Synchronous LLMs as Full-Duplex Dialogue Agents* (SyncLLM). EMNLP 2024, `arXiv:2409.15594`.
11. Défossez, A., Mazaré, L., Orsini, M., et al. (2024). *Moshi: A Speech-Text Foundation Model for Real-Time Dialogue*. Kyutai, `arXiv:2410.00037`.
12. Xie, Z., & Wu, C. (2024). *Mini-Omni2: Towards Open-source GPT-4o with Vision, Speech and Duplex Capabilities*. `arXiv:2410.11190`.
13. Zhang, Q., Cheng, L., Deng, C., et al. (2024). *OmniFlatten: An End-to-End GPT Model for Seamless Voice Conversation*. `arXiv:2410.17799`.
14. Wang, X., Li, Y., Fu, C., et al. (2024). *Freeze-Omni: A Smart and Low Latency Speech-to-Speech Dialogue Model with Frozen LLM*. `arXiv:2411.00774`.
15. Fu, C., Lin, H., Wang, X., et al. (2025). *VITA-1.5: Towards GPT-4o Level Real-Time Vision and Speech Interaction*. `arXiv:2501.01957`.
16. Labiausse, T., Mazaré, L., Grave, E., et al. (2025). *High-Fidelity Simultaneous Speech-To-Speech Translation* (Hibiki). Kyutai, `arXiv:2502.03382`.
17. Lu, X., Xu, W., Wang, H., et al. (2025). *DuplexMamba: Enhancing Real-time Speech Conversations with Duplex and Streaming Capabilities*. `arXiv:2502.11123`.
18. Liao, B., Xu, Y., Ou, J., et al. (2025). *FlexDuo: A Pluggable System for Enabling Full-Duplex Capabilities in Speech Dialogue Systems*. `arXiv:2502.13472`.
19. Li, M., Held, W. B., Ryan, M. J., et al. (2025). *Mind the Gap! Static and Interactive Evaluations of Large Audio Models*. ACL 2025, `arXiv:2502.15919`.
20. Arora, S., Lu, Z., Chiu, C.-C., et al. (2025). *Talking Turns: Benchmarking Audio Foundation Models on Turn-Taking Dynamics*. `arXiv:2503.01174`.
21. Lin, G.-T., Lian, J., Li, T., et al. (2025–2026). *Full-Duplex-Bench* (`arXiv:2503.04721`); *Full-Duplex-Bench v1.5* (`arXiv:2507.23159`); *Full-Duplex-Bench-v2* (ACL 2026, `arXiv:2510.07838`); *Full-Duplex-Bench-v3* (`arXiv:2604.04847`).
22. Royer, A., Böhle, M., de Marmiesse, G., et al. (Kyutai) (2025). *Vision-Speech Models: Teaching Speech Models to Converse about Images* (MoshiVis). `arXiv:2503.15633`.
23. Shi, Y., et al. (2025). *Voila: Voice-Language Foundation Models for Real-Time Autonomous Interaction and Voice Roleplay*. `arXiv:2505.02707`.
24. Yu, W., Wang, S., Yang, X., et al. (2024). *SALMONN-omni: A Codec-free LLM for Full-duplex Speech Understanding and Generation* (`arXiv:2411.18138`); Yu, W., Wang, S., Yang, X., et al. (2025). *SALMONN-omni: A Standalone Speech LLM without Codec Injection for Full-duplex Conversation*. NeurIPS 2025, `arXiv:2505.17060`.
25. Zhang, S., Guo, S., Fang, Q., et al. (2025). *Stream-Omni: Simultaneous Multimodal Interactions with Large Language-Vision-Speech Model*. `arXiv:2506.13642`.
26. Agrawal, V., Akinyemi, A., Alvero, K., et al. (Meta) (2025). *Seamless Interaction: Dyadic Audiovisual Motion Modeling and Large-Scale Dataset*. `arXiv:2506.22554`.
27. Tongyi Fun Team, Chen, Q., Cheng, L., et al. (2025). *Fun-Audio-Chat Technical Report*. `arXiv:2512.20156`.
28. Roy, R., Raiman, J., Lee, S.-g., et al. (NVIDIA) (2026). *PersonaPlex: Voice and Role Control for Full Duplex Conversational Speech Models*. `arXiv:2602.06053`.
29. Cui, J., Xu, B., Wang, C., et al. (OpenBMB) (2026). *MiniCPM-o 4.5: Towards Real-Time Full-Duplex Omni-Modal Interaction*. `arXiv:2604.27393`.
30. Wang, C., Xue, H., Li, G., et al. (2026). *Full-Duplex Interaction in Spoken Dialogue Systems: A Comprehensive Study from the ICASSP 2026 HumDial Challenge* (`arXiv:2604.21406`); He, R. Y., Cao, B., Xu, C., et al. (2026). *ConversationalVoice: Full-Duplex Speech Data from Real Conversations through Source-Faithful Reconstruction and Conversation-Grounded Expansion* (`arXiv:2609.08147`).
31. Zhang, H., Chen, J., Wu, D., et al. (2026). *DuplexSLA: A Full-Duplex Spoken Language Model with Synchronized Speech, Language, and Action*. `arXiv:2605.20755`.
32. Lu, J., Wang, Y., Luo, J., et al. (2026). *A Survey of Full-Duplex Spoken Dialogue Systems: Architectural Hierarchy, Interaction Ontology, and Decision State Machine* (EMNLP 2026 Main: *Speaking While Listening: A Survey and Empirical Audit of Full-Duplex Spoken Dialogue Systems*). `arXiv:2606.19453`.
33. Li, Y., Wu, D., Lin, G.-T., et al. (2026). *Decoupling Conversational Dynamics in Full-Duplex Spoken Models through Reinforcement Learning* (DuplexPO). `arXiv:2607.07148`.
34. Pan, T., Zhang, Q., Deng, C., et al. (2026). *Enabling Proactive Spoken Turns via a Generalized Style-Aware Full-Duplex Framework* (WildTurn). `arXiv:2608.28630`.
35. Zhou, X., Ao, J., Liu, X., et al. (2026). *What Did I Just Say? Self-Listening for Full-Duplex Speech Models*. `arXiv:2609.05592`.
36. Lin, B., Zhao, B., Zhang, B., et al. (StepFun) (2026). *StepAudio 3 Realtime Technical Report*. `arXiv:2609.14005`.
37. Balam, J., Bartley, T., Casanova, E., et al. (NVIDIA NemotronLabs) (2026). *NemotronLabs VoiceChat: An Open Full-duplex Speech-to-Speech Model with Tool Calling Capabilities*. `arXiv:2609.21967`.
38. Zhou, Z., Shang, Y., Wang, Z., et al. (2026). *AdaptDuplex: From Static to Adaptive Full-Duplex Spoken Dialogue*. `arXiv:2609.29217`.
39. Bian, Y., Zhang, Y., Wang, Y., et al. (2026). *Decode Before You Hear: Speculative Listening for Chunk-Interleaved Full-Duplex Speech Language Models*. `arXiv:2611.06982`.
