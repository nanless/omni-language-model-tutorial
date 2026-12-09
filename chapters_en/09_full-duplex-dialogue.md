# Chapter 9: Full-Duplex Dialogue, Turn-Taking & Interruption

🌐 [简体中文](../chapters/09_full-duplex-dialogue.md) ｜ **English**

Parts I and II established core speech and audio representations (Chapters 1–4) and single-turn tasks spanning recognition, synthesis, understanding, reasoning, generation, and separation (Chapters 5–8). From this chapter onward we enter Part III—**Real-Time Dialogue, Training & Production Engineering**. We confront the hardest hurdle in spoken human-machine interaction: **enabling a model to listen and speak concurrently, handling turn-taking, backchannels, and natural interruption on a 200-millisecond cadence**.

Start with an everyday contrast everyone recognizes immediately: **a walkie-talkie (half-duplex) vs. a phone call (full-duplex)**.

- **Walkie-talkie half-duplex cascade (typical `1,150 ms` dead air)**: You wait for the other side to release the button, sit through a fixed silence timeout, and only then does the stack transcribe, think, synthesize, and play. Pause half a second mid-sentence to search for a word and the system cuts in; murmur "mm-hmm" while it speaks and it stalls mid-clause.
- **Phone-grade native full-duplex (`~200–320 ms` dual-stream latency)**: Both speakers share one continuous timeline. While you finish a phrase, the listener is already rehearsing a reply; when you pause to think, it holds quietly; when you cut in with "Wait—make it tomorrow," it yields within `200 ms` and pivots cleanly.

Treating spoken dialogue as turn-based text chat wrapped in an audio shell is the root cause of walkie-talkie stiffness. Before reading further, open the zero-install browser sandbox **[Lab 4 · Full-Duplex Barge-In & V2V Latency Waterfall Lab](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en)**, toggle between the `1,150 ms` cascade and `320 ms` full-duplex presets, and click **"Barge In Now"** mid-reply to feel the difference firsthand.

> **Prerequisites & Dual-Track Reading Guide**: This chapter sits at **Gate 2b** and assumes familiarity with Chapter 3 neural codecs (such as Mimi `12.5 Hz` codebooks) and Chapter 4 multi-stream autoregressive backbones. First-time readers should follow the core track covering human turn-taking dynamics, L0–L3 levels, the five-state FSM, acoustic VAD vs. semantic EOT, and Moshi, PersonaPlex-7B, and MiniCPM-o 4.5—skipping `[★★ Advanced]` `§9.3.3` and **Gate 3** `§9.4` on a first pass. Pure-NumPy kernels live in [`duplex_state_machine.py`](../codes/chapters/ch09/core/duplex_state_machine.py) and [`vad_eot_hangover.py`](../codes/chapters/ch09/core/vad_eot_hangover.py), 18 exercises in [`chapter09_experiments.py`](../codes/chapters/ch09/chapter09_experiments.py), 10 stereo audio demos in [`generate_ch09_audio.py`](../codes/chapters/ch09/examples/generate_ch09_audio.py), and the browser sandbox in [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en).

> **Minimal Operational Metric Box #4 (Learn four rules of human etiquette first, then map them to benchmark metrics; full protocols in Chapter 13)**
>
> 1. **"I'm pausing to think—don't cut in" $\to$ Pause Takeover Rate $\mathrm{Pause\ TOR}\ (\downarrow)$**: Share of mid-utterance hesitations where the system falsely assumes turn completion and seizes the floor (lower means better restraint; standard splits include synthetic pauses and CANDOR human calls, `→ Chapter 13`).
> 2. **"I murmured 'mm-hmm'—don't stall" $\to$ Backchannel Metrics**: $\mathrm{BC\ TOR}\ (\downarrow)$ measures false floor seizures on user affirmations, $\mathrm{BC\ Freq}\ (\uparrow)$ tracks proactive system backchannels, $\mathrm{BC\ JSD}\ (\downarrow)$ measures Jensen–Shannon divergence against human timing, and FDB v1.5 $\mathrm{BC\ Resumption}\ (\uparrow)$ tracks smooth continuation across backchannels (`→ Chapter 13`).
> 3. **"I just finished—pick up crisply" $\to$ Smooth Turn-Taking**: $\mathrm{Smooth\ Turn\ TOR}\ (\uparrow)$ measures clean handoffs after completed user turns, and **turn-switch latency** $\Delta_{\mathrm{turn}}\ (\downarrow)$ measures the gap from the user's final phoneme to the system's first audible phoneme (`→ Chapter 13`).
> 4. **"I'm cutting in to change plans—yield now" $\to$ Interruption Management**: $\mathrm{Interruption\ TOR}\ (\uparrow)$ measures clean yielding on genuine barge-ins, $\Delta_{\mathrm{int}}\ (\downarrow)$ tracks time to answer the new intent, and **semantic coherence** ($0$–$5$, $\uparrow$) rates post-interruption relevance (`→ Chapter 13`).
> 5. **Evaluation Red Line**: *Mind the Gap!* (`arXiv:2502.15919`) proves that static offline WER and MOS correlate weakly with live conversational satisfaction. Full-duplex evaluation must lock dual-channel clocks under matched baselines and never substitute offline QA scores for live turn-taking metrics (`→ Chapter 13`).

---

<a name="sec-9-1"></a>

## 9.1 Human Turn-Taking Dynamics & the Full-Duplex Architecture Hierarchy

Voice teams repeatedly learned an uncomfortable lesson across recent production deployments: trimming isolated ASR, LLM, and TTS latencies does not automatically produce natural conversation. Designing a capable full-duplex speech model starts from quantitative laws in conversation analysis and psycholinguistics—understanding how humans coordinate rapid handoffs with minimal dead air and rare collisions.

<a name="sec-9-1-1"></a>

### 9.1.1 Human TRP Turn-Taking Laws & the 200 ms Cognitive Paradox

Sacks, Schegloff, and Jefferson (1974) laid the foundation of **Conversation Analysis (CA)**. Human dialogue has no central token-ring scheduler; instead, speakers locally negotiate a sequence of **Turn-Constructional Units (TCUs)** in real time. Each potential completion point of a TCU forms a **Transition-Relevance Place (TRP)**—a legitimate window for passing the conversational floor.

Hear all three terms in a single realistic booking call:

> User: "I'd like to move tomorrow's flight to Shanghai to..." [450 ms pause, open syntax $\to$ **non-TRP**] "...um, ten in the morning." [complete syntax + falling pitch $\to$ **TCU end = TRP**]

Listeners never detect TRPs by timing raw silence alone. They fuse three parallel cue streams continuously:

1. **Syntactic completeness**: Whether the active clause reaches grammatical closure. After "move tomorrow's flight to...", the object remains missing, so even a $500\ \mathrm{ms}$ pause is not a TRP.
2. **Prosodic cues**: Declarative pitch fall or interrogative boundary rise, **final-syllable lengthening** (deliberate deceleration on the last syllable), and slight **creaky voice** from relaxed vocal folds—visible as sparse pitch pulses with a low, grainy texture. Mid-sentence thinking pauses carry flat, sustained pitch instead.
3. **Pragmatic completeness**: Whether the underlying social action (question, change request, or confirmation) is complete in context.

Stivers et al. (2009, *PNAS*) measured spontaneous turn transitions across 10 typologically diverse languages. Although mean gaps vary modestly across cultures, the **modal inter-turn offset** clusters tightly around **$200\ \mathrm{ms}$** everywhere, alongside roughly $10\%$–$15\%$ zero-gap latches and brief overlaps to the left of $0\ \mathrm{ms}$.

That universal tempo creates psycholinguist Levinson's (2016) famous **200 ms cognitive paradox**. Neuroimaging and behavioral studies confirm that conceptualizing intent, retrieving words, encoding phonology, and preparing articulation takes $T_{\mathrm{plan}} \approx 600\ \mathrm{ms}$, plus articulation launch margin $T_{\mathrm{init}} \ge 0$. A purely reactive listener who waits until the speaker stops would hit a hard lower bound:

$$\Delta_{\mathrm{reactive}} \ge T_{\mathrm{plan}} + T_{\mathrm{init}} \approx 600\ \mathrm{ms} \gg \Delta_{\mathrm{TRP}} \approx 200\ \mathrm{ms} \tag{9-1}$$

The only physically viable explanation for $200\ \mathrm{ms}$ human responses is **anticipatory processing**. While still listening to the closing words, the listener forecasts the approaching TRP and starts formulating a reply at least $T_{\mathrm{lead}}$ milliseconds ahead of completion:

$$T_{\mathrm{lead}} = T_{\mathrm{plan}} + T_{\mathrm{init}} - \Delta_{\mathrm{TRP}} \tag{9-2}$$

Plugging in $T_{\mathrm{plan}} = 600\ \mathrm{ms}$, simplified margin $T_{\mathrm{init}} = 0\ \mathrm{ms}$, and $\Delta_{\mathrm{TRP}} = 200\ \mathrm{ms}$ shows that listeners begin concurrent planning at least $T_{\mathrm{lead}} = 400\ \mathrm{ms}$ early—overlapping $66.67\%$ of total preparation with incoming speech.

In zero-GPU experiment `E09-01`, we reproduce a Stivers-style cross-linguistic gap histogram across $N = 2{,}000$ turns: mode `212.5 ms`, median `190.5 ms`, `77.0%` falling within `0–400 ms`, and `12.95%` landing in negative-offset overlap (`< 0 ms`).

![Figure 45 Cross-linguistic human turn-transition gap (TRP) distribution and the 600 ms anticipatory planning cognitive paradox](../figures_en/fig45_ch09_trp_human_gap_hist.png)

**How to read Figure 45 in three steps**:

1. **Start with panel `(a)`'s histogram and four vertical markers**: Human gaps peak sharply at `190 ms` (solid blue), `0–400 ms` captures `77.0%` of turns, and `13.0%` sit in green early overlap. Moving right across architectures, `L2 Native Dual (265 ms)` hugs the human peak, `L1 Sidecar (520 ms)` drifts into the tail, and `L0 Cascade (1050 ms)` lands completely outside natural distribution.
2. **Next align panel `(b)` along the $t = 0$ user-stop line**: Human dialogue and `L3 / L2 PersonaPlex` hide green pre-planning or dual-stream sync inside $t < 0$ while the user is still speaking, exposing only `+200 ms`, `+150 ms`, or `+70 ms` of blue reply onset. By contrast, `L1 Freeze-Omni` (`520 ms` sidecar + blue `Speech/TTS`) and `L0 External VAD` (`VAD` + `1080 ms` serial cascade) start only after $t > 0$.
3. **Watch the `1000 ms Drop-Call Doubt Line` on the far right**: Once dead air crosses one second, callers instinctively suspect a dropped line and ask "Hello? Are you there?", colliding head-on with the delayed model reply.

In face-to-face dialogue, speakers couple vocal TRPs with gaze shifts, head nods, and facial motion. Meta's **Seamless Interaction** (`arXiv:2506.22554`, over `4,000` hours of dyadic audiovisual capture and modeling) quantifies these cross-modal cues; visual driving and avatar interaction continue in [Chapter 17](17_embodied-av-avatars-gui-agents.md).

<a name="sec-9-1-2"></a>

### 9.1.2 Four Evolution Stages & the Lu et al. L0–L3 Full-Duplex Hierarchy

Spoken interfaces evolved across four distinct interaction regimes that progressively approximate human conversational physics:

| Interaction Regime | Concurrent Listen/Speak Mechanism | Turn-Boundary Detection | Core Capability & Typical Failure Mode |
|---|---|---|---|
| **1. Half-Duplex Push-to-Talk (PTT)** | Strictly mutually exclusive (walkie-talkie mode) | Explicit button press / release | Zero false barge-ins and no echo loops, but high ergonomic friction and not hands-free |
| **2. Silence-Endpoint Half-Duplex VAD** | Strictly half-duplex (mic muted during playback) | Fixed acoustic silence timer ($500$–$1{,}000\ \mathrm{ms}$) | Cannot interrupt verbose replies; short timers chop thinking pauses, long timers leave dead air |
| **3. Barge-In Streaming** | Asymmetric duplex (monitors mic during playback; aborts on trigger) | Streaming VAD + semantic/prosodic EOT + playback flush | Supports user barge-in and trims V2V to $350$–$800\ \mathrm{ms}$; still struggles with sustained overlap, backchannels, and echo |
| **4. Native Full-Duplex** | Symmetric bidirectional streams on a shared clock | Neural dual-stream alignment / 5-state FSM / active TDM | Natively handles overlap, bidirectional backchannels, hesitation holds, and $<300\ \mathrm{ms}$ handoffs; data-scarce and harder for tools |

Industry teams often lump VAD-interruptible cascades and native dual-stream models under the same "full-duplex" label. Lu et al. (2026, `arXiv:2606.19453`, EMNLP 2026 Main: *Speaking While Listening*) resolved this confusion with a formal three-dimensional taxonomy:

1. **L0–L3 Architectural Hierarchy**: Pinpoints which stack layer owns the "when to speak, when to stop" decision.
   - **L0 (External Engineering Control)**: The language model remains half-duplex; full-duplex behavior comes entirely from external VAD, EOT classifiers, AEC, and queue flushes (classic LiveKit / Pipecat cascades). High observability and strict guardrails, at the cost of lost prosody and multi-hop latency.
   - **L1 (Hidden-State Sidecar Prediction)**: Freezes or lightly tunes the LLM backbone and attaches a duplex state classifier to streaming chunk hidden states—exemplified by **Freeze-Omni** (`2411.00774`) and pluggable **FlexDuo** (`2502.13472`). Preserves text intelligence while pulling turn control into model representations.
   - **L2 (Token/Chunk-Level Synchronous Dual-Stream)**: User audio $\mathbf{c}^{(\mathrm{usr})}_t$ and system outputs $(\mathbf{c}^{(\mathrm{sys})}_t, W_t)$ advance together on one clock $t$ without external VAD. Anchor designs include `12.5 Hz` lockstep **Moshi** and **PersonaPlex-7B**, `1 Hz` TDM **MiniCPM-o 4.5**, and codec-free block-streaming **SALMONN-omni** (`2505.17060`, classified as `L2` in Lu et al. `2606.19453`).
   - **L3 (Continuous Shared Dialogue Latent State)**: Skips explicit turn switches and chunking, evolving both speakers continuously inside one shared dyadic latent space; per Lu et al. (`2606.19453`), no published system yet occupies `L3` as of late 2026.
2. **$T \times I \times R$ Interaction Ontology**: Encodes each conversational event as Timing $T \times$ Intent $I \times$ Response $R$. A soft "mm-hmm" during agent speech maps to `(overlap, backchannel, keep_speaking)`; an urgent "Wait—make it Wednesday" maps to `(overlap, barge_in, yield_and_rollback)`; a mid-clause pause maps to `(gap, hesitation, hold_wait)`.
3. **5-State Decision FSM**: Replaces brittle `LISTEN / SPEAK` switching with five explicit states: **`IDLE`** (standby), **`LISTEN`** (attentive listening), **`WAIT`** (hesitation buffer), **`SPEAK`** (system monologue), and **`DUAL`** (double-talk arbitration).

![Figure 116 Full-duplex L0–L3 control pushdown spectrum and five-state interaction FSM including WAIT to LISTEN fallback](../figures_en/fig116_concept_l0_l3_duplex_levels.png)

**How to read Figure 116 in three steps**:

1. **Scan panel `(a)`'s control pushdown from left to right**: Control migrates inward from `L0 Cascade` (`550–1200 ms`) to `L1 Sidecar` (`300–500 ms`, reading frozen LLM state $h_t$), `L2 Dual-Sync` (`80 ms` lockstep or `1 Hz` TDM), and `L3 Cont. Lat.`. The bottom red trade-off bar highlights the core tension: leftward brings transparency and easy guardrails, rightward brings lower latency and native prosody.
2. **Trace panel `(b)`'s primary path `①→②→③→④`**: `① VAD Onset` moves `IDLE` to `LISTEN`; `② Brief Pause` enters the `WAIT` hesitation buffer—if the user keeps talking, the dashed blue `WAIT→LISTEN (User continues)` arc returns cleanly with zero cut-in; once `③ EOT Closure` confirms completion, the agent enters `SPEAK` (returning via the top dashed arc to `IDLE` when finished).
3. **Focus on the arbitration fork at `④ User Barge-in` into `DUAL`**: Paired with the right-hand `Key Gating` cards, a brief `"Uh-huh"` follows the green arc back to `SPEAK` nonstop, whereas a sustained cut-in of $\ge 2$ frames takes the red arrow back to `LISTEN` with buffer flush and rollback.

<a name="sec-9-1-3"></a>

### 9.1.3 Five-State FSM Transitions & Four Overlap Classes: Five-Step Derivation

Why must a production dialogue controller expand from two states to five? We walk through the five-step derivation of its state-transition dynamics and solve full-duplex dialogue's central discrimination task: separating polite backchannels from floor-seizing barge-ins.

#### Step 1: Physical & Interaction Intuition

A two-state machine offers only `LISTEN` and `SPEAK`, creating two structural deadlocks. First, whenever a caller pauses mid-sentence to think, silence forces a binary gamble between cutting in rudely or stalling passively.

Second, when a user murmurs "mm-hmm" or "right" while the system is explaining options, raw microphone energy kicks a two-state machine back to `LISTEN`, halting a valid reply mid-word. Adding **`WAIT`** creates a quiet holding buffer for mid-turn hesitation, while adding **`DUAL`** creates an observation buffer for brief overlap—returning cleanly to `SPEAK` on backchannels and flushing playback to `LISTEN` only on confirmed barge-ins.

#### Step 2: Minimal Hand-Worked Trajectory ($80\ \mathrm{ms}$ Frame Step)

Align the clock with Mimi at $f_r = 12.5\ \mathrm{Hz}$ ($80\ \mathrm{ms}$/frame) and set gating thresholds: VAD activation $\theta_{\mathrm{vad}} = 0.50$, semantic endpoint commit $\theta_{\mathrm{eot}} = 0.65$, and interruption intent $\theta_{\mathrm{int}} = 0.60$.

To balance responsiveness against false halts, require $K_{\mathrm{int}} = 2$ consecutive frames ($160\ \mathrm{ms}$) of high-intent overlap to confirm barge-in, cap backchannel overlap at $K_{\mathrm{bc}} = 6$ frames ($480\ \mathrm{ms}$), and cap wait hold at $K_{\mathrm{wait}} = 8$ frames ($640\ \mathrm{ms}$). Below we trace all 22 frames `t = 0..21` (`1.76 s`, matching `E09-05`), exposing every tick of the four internal counters $(c^{\mathrm{wait}}_t, c^{\mathrm{ov}}_t, c^{\mathrm{int}}_t, r^{(\mathrm{sys})}_t)$:

| Frame Span ($80\ \mathrm{ms}$/frame) | Dialogue Event & Observations $(p^{(\mathrm{usr})}_t, p_{\mathrm{eot},t}, p^{\mathrm{int}}_t)$ | Counters $(c^{\mathrm{wait}}, c^{\mathrm{ov}}, c^{\mathrm{int}}, r^{\mathrm{sys}})$ | Naive 2-State VAD Reaction | 5-State Full-Duplex FSM Trajectory |
|---|---|---|---|---|
| $t \in [0, 1]$ | Mutual silence $(0.05, 0.00, 0.00)$ | $(0, 0, 0, 0)$ | `IDLE` | `IDLE` |
| $t \in [2, 4]$ | User begins speaking $(0.90, 0.10, 0.00)$ | $(0, 0, 0, 0)$ | `LISTEN` | `LISTEN` |
| $t \in [5, 8]$ | $320\ \mathrm{ms}$ hesitation $(0.10, 0.20, 0.00)$ | $c^{\mathrm{wait}}: 1\to 2\to 3\to 4$ | **False cut-in `SPEAK` at $t=7$** (2-frame collision) | Holds **`WAIT`** ($4 < 8$); **0 cut-ins** |
| $t \in [9, 10]$ | User resumes clause $(0.88, 0.25, 0.00)$ | $c^{\mathrm{wait}}\to 0$ | Forced abort after collision | Clean **`WAIT→LISTEN`** fallback |
| $t = 11$ | Clause-final TRP closes $(0.08, 0.88, 0.00)$ | Loads $r^{\mathrm{sys}}=14$ | Waits 3 idle frames | $p_{\mathrm{eot}}=0.88 \ge 0.65$; enters **`SPEAK`** immediately |
| $t \in [12, 13]$ | System solo playback $(0.05, 0.00, 0.00)$ | $r^{\mathrm{sys}}: 13\to 12$ | Just starting playback | **`SPEAK`** smoothly |
| $t \in [14, 16]$ | Soft $240\ \mathrm{ms}$ "mm-hmm" $(0.82, 0.00, 0.18)$ | $c^{\mathrm{ov}}: 1\to 2\to 3$, $c^{\mathrm{int}}=0$, $r^{\mathrm{sys}}: 11\to 9$ | **False halt at $t=14$** | Enters **`DUAL`** listen-while-speak; **zero cut** |
| $t \in [17, 18]$ | Backchannel ends $(0.06, 0.00, 0.00)$ | $c^{\mathrm{ov}}\to 0$, $r^{\mathrm{sys}}: 8\to 7$ | Stalls in awkward dead air | **`DUAL→SPEAK`** backchannel pass-through |
| $t = 19$ | Firm barge-in "Wait!" frame 1 $(0.92, 0.00, 0.85)$ | $c^{\mathrm{ov}}=1, c^{\mathrm{int}}=1, r^{\mathrm{sys}}=6$ | Aborts immediately | Enters **`DUAL`** frame 1 check |
| $t \in [20, 21]$ | Barge-in frame 2 confirmed $(0.92, 0.00, 0.85)$ | $c^{\mathrm{int}}=2 \ge K_{\mathrm{int}}$, $r^{\mathrm{sys}}\to 0$ | Stays `LISTEN` | Confirms barge-in; **yields to `LISTEN` + rollback** |

#### Step 3: Step-by-Step Transition Equations & Four-Class Overlap Discrimination

Let $s_t \in \{\mathrm{IDLE}, \mathrm{LISTEN}, \mathrm{WAIT}, \mathrm{SPEAK}, \mathrm{DUAL}\}$ denote the state at tick $t$, $v^{(\mathrm{usr})}_t = \mathbb{I}[p^{(\mathrm{usr})}_t \ge \theta_{\mathrm{vad}}]$ the binary user voice indicator, and $r^{(\mathrm{sys})}_t \in \mathbb{N}$ remaining system playback frames. Maintain three integer counters: hesitation wait steps $c^{\mathrm{wait}}_t$, active overlap steps $c^{\mathrm{ov}}_t$, and consecutive high-intent interruption steps $c^{\mathrm{int}}_t$.

From `IDLE`, $s_{t-1} = \mathrm{IDLE}$ moves to $\mathrm{LISTEN}$ whenever $v^{(\mathrm{usr})}_t = 1$ and remains $\mathrm{IDLE}$ otherwise. Out of `LISTEN` and `WAIT`, transitions follow semantic gating backed by the maximum wait ceiling:

$$s_{t} = \begin{cases}
\mathrm{LISTEN}, & s_{t-1}\in\{\mathrm{LISTEN},\mathrm{WAIT}\},\ v^{(\mathrm{usr})}_t = 1, \\
\mathrm{SPEAK}, & s_{t-1}\in\{\mathrm{LISTEN},\mathrm{WAIT}\},\ v^{(\mathrm{usr})}_t = 0,\ \big(p_{\mathrm{eot},t} \ge \theta_{\mathrm{eot}} \lor c^{\mathrm{wait}}_t \ge K_{\mathrm{wait}}\big), \\
\mathrm{WAIT}, & s_{t-1}\in\{\mathrm{LISTEN},\mathrm{WAIT}\},\ v^{(\mathrm{usr})}_t = 0,\ p_{\mathrm{eot},t} < \theta_{\mathrm{eot}},\ c^{\mathrm{wait}}_t < K_{\mathrm{wait}}.
\end{cases} \tag{9-3}$$

Out of `SPEAK` and `DUAL`, the controller yields swiftly without choking on backchannels. Whenever $s_{t-1}\in\{\mathrm{SPEAK}, \mathrm{DUAL}\}$ and $v^{(\mathrm{usr})}_t = 1$, update $c^{\mathrm{ov}}_t = c^{\mathrm{ov}}_{t-1} + 1$, and increment $c^{\mathrm{int}}_t = c^{\mathrm{int}}_{t-1} + 1$ if $p^{\mathrm{int}}_t \ge \theta_{\mathrm{int}}$ (otherwise reset to zero).

Whenever the system emits the current frame without aborting, remaining playback decrements to $r^{(\mathrm{sys})}_t = \max(0, r^{(\mathrm{sys})}_{t-1} - 1)$, followed by the exhaustive transition rule:

$$s_{t} = \begin{cases}
\mathrm{LISTEN}\ (\text{flush + rollback}), & v^{(\mathrm{usr})}_t = 1,\ \big(c^{\mathrm{int}}_t \ge K_{\mathrm{int}} \lor c^{\mathrm{ov}}_t > K_{\mathrm{bc}}\big), \\
\mathrm{DUAL}\ (\text{keep speaking}), & v^{(\mathrm{usr})}_t = 1,\ c^{\mathrm{int}}_t < K_{\mathrm{int}},\ c^{\mathrm{ov}}_t \le K_{\mathrm{bc}},\ r^{(\mathrm{sys})}_t > 0, \\
\mathrm{LISTEN}\ (\text{speak ended}), & v^{(\mathrm{usr})}_t = 1,\ c^{\mathrm{int}}_t < K_{\mathrm{int}},\ c^{\mathrm{ov}}_t \le K_{\mathrm{bc}},\ r^{(\mathrm{sys})}_t = 0, \\
\mathrm{SPEAK}\ (\text{BC-through}), & v^{(\mathrm{usr})}_t = 0,\ r^{(\mathrm{sys})}_t > 0, \\
\mathrm{IDLE}, & v^{(\mathrm{usr})}_t = 0,\ r^{(\mathrm{sys})}_t = 0.
\end{cases} \tag{9-4}$$

Generating a reliable score $p^{\mathrm{int}}_t$ for Eq. (9-4) requires separating **four acoustic overlap classes** that look nearly identical to a raw energy VAD:

1. **Non-interrupting backchannel**: Short affirmations ("mm-hmm", "yeah", "right") lasting $150$–$450\ \mathrm{ms}$ with gentle onset slope and high lexical backchannel prior; stay in `DUAL` and speak smoothly through (`CONTINUE_DUAL`).
2. **Floor-seizing barge-in**: Substantive interventions ("Wait a second", "No, make it Tuesday") with steep onset slope, fresh semantic entities, or duration $>450\ \mathrm{ms}$; flush buffers, cancel generation, and roll back unheard history within $100$–$160\ \mathrm{ms}$ (`YIELD_AND_ROLLBACK`).
3. **Ambient non-speech transients**: Coughs, desk taps, rustling paper, or slamming doors with low harmonicity ($<0.35$); discard (`IGNORE`).
4. **Side-talk and far-field voices**: The user speaking aside to someone else or background TV speech showing low near-field SNR (e.g., $<3\ \mathrm{dB}$) or mismatched speaker identity; suppress via background voice cancellation (BVC) or gating (`IGNORE`).

In `classify_overlap_event` within [`vad_eot_hangover.py`](../codes/chapters/ch09/core/vad_eot_hangover.py), two cheap physical gates run first: harmonicity $\eta_{\mathrm{harm}} < 0.35$ flags ambient transients, and near-field $\mathrm{SNR} < 3.0\ \mathrm{dB}$ flags far-field side-talk. Passing signals receive a linear weighted barge-in score (cutoff `0.55`):

$$S_{\mathrm{barge}} = 0.40\,f_{\mathrm{dur}}(D_{\mathrm{ov}}) + 0.25\,f_{\mathrm{slope}}(g_{\mathrm{onset}}) + 0.35\,\big(1 - p_{\mathrm{lex\text{-}bc}}\big) \tag{9-5}$$

The two piecewise-linear normalizers are $f_{\mathrm{dur}}(D_{\mathrm{ov}}) = \mathrm{clip}\!\big((D_{\mathrm{ov}} - 250)/350,\ 0,\ 1\big)$ and $f_{\mathrm{slope}}(g_{\mathrm{onset}}) = \mathrm{clip}\!\big((g_{\mathrm{onset}} - 6)/14,\ 0,\ 1\big)$, mapping duration across `250–600 ms` and onset slope across `6–20 dB/100 ms` onto $[0, 1]$.

Plug `E09-06`'s two canonical speech cases straight into Eq. (9-5) by hand:

- **Gentle backchannel "mm-hmm"**: $D_{\mathrm{ov}} = 280\ \mathrm{ms}$, $g_{\mathrm{onset}} = 7.0$, $p_{\mathrm{lex\text{-}bc}} = 0.92$ give $f_{\mathrm{dur}} = 30/350 = 0.0857$ and $f_{\mathrm{slope}} = 1/14 = 0.0714$, yielding $S_{\mathrm{barge}} = 0.40(0.0857) + 0.25(0.0714) + 0.35(0.08) = \mathbf{0.0801} < 0.55$ (`CONTINUE_DUAL`).
- **Firm barge-in "Wait!"**: $D_{\mathrm{ov}} = 520\ \mathrm{ms}$, $g_{\mathrm{onset}} = 18.0$, $p_{\mathrm{lex\text{-}bc}} = 0.05$ give $f_{\mathrm{dur}} = 270/350 = 0.7714$ and $f_{\mathrm{slope}} = 12/14 = 0.8571$, yielding $S_{\mathrm{barge}} = 0.40(0.7714) + 0.25(0.8571) + 0.35(0.95) = \mathbf{0.8554} \ge 0.55$ (`YIELD_AND_ROLLBACK`).
- Meanwhile, far-field side-talk (`1.2 dB` SNR) and a cough transient (harmonicity `0.18`) are intercepted at the pre-gates with conservative scores `0.15` and `0.05` (`IGNORE`).

**Degenerate-limit check**: Setting $K_{\mathrm{wait}} = 0$ together with $K_{\mathrm{int}} = 1,\ \theta_{\mathrm{int}} = 0$ deletes both `WAIT` and `DUAL` from Eqs. (9-3) and (9-4). The five-state FSM collapses exactly into a naive two-state VAD controller, reproducing the `2` hesitation cut-ins and `1` false backchannel halt in `E09-05`.

#### Steps 4 & 5: Visual Guides, Stereo Listening Demos & Failure Boundary

![Figure 46 Full-duplex five-state FSM (IDLE/LISTEN/WAIT/SPEAK/DUAL) timeline and state-transition trajectory](../figures_en/fig46_ch09_duplex_fsm_timeline.png)

**How to read Figure 46 in three steps** (stretching our `1.76 s` table into an `8 s` live dialogue waveform):

1. **Start with panel `(a)`'s mirrored speech envelopes**: Blue upper waves show user channel `Ch0` and red mirrored lower waves show system channel `Ch1`. Three colored callouts tag the core events: `① Hesitation (WAIT, 250 ms)`, `② Backchannel (DUAL→SPEAK, 300 ms)`, and `③ Barge-in (DUAL→LISTEN, 220 ms)`.
2. **Trace vertically down to panel `(b)`'s black step trajectory**: During hesitation (`t ≈ 1.4–1.65 s`), the FSM rises into `WAIT` and drops cleanly back to `LISTEN`; after turn completion (`t ≈ 2.4–2.6 s`), it steps into `SPEAK`; during `"uh-huh"` (`t ≈ 3.65–3.95 s`), it enters `DUAL` while the red system wave continues uninterrupted before returning to `SPEAK`.
3. **Lock onto the vertical dashed red line at `t ≈ 5.4 s`**: Sustained user barge-in crosses the confirmation gate, dropping the FSM straight from `DUAL` to `LISTEN` while zeroing system playback and triggering rollback.

![Figure 118 Acoustic-semantic discrimination mechanism between non-interrupting backchannels and floor-seizing barge-ins](../figures_en/fig118_concept_backchannel_vs_bargein.png)

**How to read Figure 118 in three steps**:

1. **Compare the two uplink mic waveforms during `SPEAK` on the left**: The brief green backchannel (`"uh-huh/yeah"`, `<350 ms`) is soft and short, whereas the red barge-in (`"Wait, change..."`) is energetic and sustained. Energy-only VAD (top-middle box) confuses polite affirmation with barge-in.
2. **Inspect the modern joint classifier in the center**: It fuses prosodic cues (duration, $f_0$, energy) with semantic cues (backchannel vs. new intent, TRP) to output live probability $P_{\mathrm{barge}}$ for the `DUAL` double-talk arbiter.
3. **Follow the two right-hand outcomes**: **Branch A (`Backchannel`)** holds `DUAL` across `"Uh-huh"` for nonstop playback (`93%` recovery); **Branch B (`True Barge-In`)** fires `CLEAR <100 ms` to mute playback and enter `LISTEN`, handing off directly to Chapter 10's played-millisecond rollback (Figure 120) and task generation fencing (Figure 119).

**🎧 Headphone Listening Guide (Stereo Headphones Required!)**: The 4 clips below form `Group A` turn-taking and EOT demos (`3.20 s`, `16 kHz`, shared export gain `1.0667`, zero per-file peak normalization—lower your volume first). **Left ear `Ch0` carries the low male user voice ($f_0 \approx 125\ \mathrm{Hz}$) and right ear `Ch1` carries the brighter female system voice ($f_0 \approx 225\ \mathrm{Hz}$)**; PersonaPlex's `440 Hz` sentinel demo `ch09_10` sits directly inside `§9.3.2`:

| Stereo Demo Link (`Ch0` Left User / `Ch1` Right System) | Timestamped Listening Cues | `Ch0` / `Ch1` RMS (dBFS) | One-Sentence Auditory Verdict |
|---|---|---|---|
| [ch09_01_smooth_trp_200ms.wav](../codes/chapters/ch09/audio/ch09_01_smooth_trp_200ms.wav) | Left `[0.10–1.35 s]` falling pitch $\to$ Right enters at **`1.55 s`** | `-18.64` / `-16.60` | Crisp `200 ms` golden handoff matching face-to-face rhythm |
| [ch09_02_sluggish_vad_1200ms.wav](../codes/chapters/ch09/audio/ch09_02_sluggish_vad_1200ms.wav) | Left ends at `1.35 s` $\to$ Right stalls until **`2.55 s`** | `-18.64` / `-20.46` | Fixed `1,200 ms` silence timer creates walkie-talkie dead air |
| [ch09_03_hesitation_premature_cutoff.wav](../codes/chapters/ch09/audio/ch09_03_hesitation_premature_cutoff.wav) | Left hesitates `[0.90–1.35 s]` $\to$ Right cuts in at **`1.20 s`** | `-16.38` / `-17.65` | Short VAD chops thinking pauses, causing `[1.35–2.08 s]` collision |
| [ch09_04_hesitation_eot_hold.wav](../codes/chapters/ch09/audio/ch09_04_hesitation_eot_hold.wav) | Left hesitates `[0.90–1.35 s]`, finishes `2.30 s` $\to$ Right replies **`2.50 s`** | `-16.38` / `-20.38` | Semantic EOT holds `WAIT` cleanly, then responds `200 ms` after completion |

> **Section Failure Boundary**: For speakers with severe stuttering, extended mid-utterance breaths ($>1.5\ \mathrm{s}$), or ultra-brief urgent stop commands (shouting "Stop!" for just $180\ \mathrm{ms}$), fixed thresholds $K_{\mathrm{wait}}$ and $K_{\mathrm{int}}$ still misfire via premature takeover or missed stops. Production controllers pair them with an urgent-keyword fast path and adaptive speaking-rate calibration (stuttering accessibility in Chapter 18).

---

<a name="sec-9-2"></a>

## 9.2 Acoustic VAD, Semantic/Prosodic EOT & Interruption Rollback

Whether shipping an L0 cascaded agent or a hybrid dual-brain stack with external safety guardrails, three foundational layers stay indispensable: **Acoustic VAD** tracks speech onsets and offsets in milliseconds, **Semantic/Prosodic EOT** separates "done speaking" from "still thinking," and **Acoustic Echo Cancellation (AEC)** plus rollback prevents self-interruption loops and corrupted history.

<a name="sec-9-2-1"></a>

### 9.2.1 Acoustic VAD Taxonomy, Schmitt Hysteresis & the Hangover Latency Tax

Acoustic VAD answers one strictly physical question: **"Does this $10$–$30\ \mathrm{ms}$ frame contain human voice?"** Classical DSP relies on energy, **zero-crossing rate (ZCR, sign flips per frame—high for voiceless fricatives, low for silence)**, and **Gaussian Mixture Models (GMMs, multi-bell energy clusters separating voice from stationary noise)**; modern stacks use compact neural networks (`≤ 5`-column quick reference):

| VAD Engine | Architecture & Footprint | Frame Hop & Compute (Rate) | Noise Robustness | License & Compliance Notes |
|---|---|---|---|---|
| **WebRTC VAD** | Subband GMM + energy/ZCR (pure C) | `10/20/30 ms`, near-zero CPU (`8–48 kHz`) | Weak (trips on keyboards and music) | `BSD-3-Clause` (legacy ultra-constrained edge only) |
| **Silero VAD** (v4–v6) | Compact DNN (ONNX / Wasm, `~2 MB`) | `30 ms` chunks, `< 1 ms` on 1 core (`8/16 kHz`) | High (thousands of languages & noise) | **`MIT`** (unencumbered industry default) |
| **TEN VAD** (Agora) | Light ONNX / Wasm DNN (`300–700 KB`) | **`10/16 ms`** micro-hops, `RTF ≈ 0.015` (`16 kHz`) | Very high (fast speech-to-silence drop) | **Non-OSI restricted** (anti-compete & device clauses) |
| **FSMN-VAD** (FunASR) | Feedforward Sequential Memory Net (medium) | Streaming & offline (`16 kHz`) | High (strong on Chinese/English ASR) | `Apache-2.0` (suited for server preprocessing) |

Single-threshold binarization of raw probability $p^{(\mathrm{usr})}_t$ flickers during voiceless plosive closures (`/p/, /t/, /k/`, where energy collapses for $50$–$100\ \mathrm{ms}$), shattering utterances into fragments. Production stacks therefore apply a **dual-threshold Schmitt trigger with hangover countdown**:

1. **Onset debounce**: While inactive, require $N_{\mathrm{on}}$ consecutive frames with $p^{(\mathrm{usr})}_t \ge \theta_{\mathrm{hi}}$ (e.g., `0.65`) to filter impulsive clicks.
2. **Hangover hold**: While active, any frame with $p^{(\mathrm{usr})}_t \ge \theta_{\mathrm{lo}}$ (e.g., `0.35`) resets countdown $h_t = N_{\mathrm{hang}}$; endpoint closure triggers only after $p^{(\mathrm{usr})}_t < \theta_{\mathrm{lo}}$ persists until $h_t = 0$.

Set $\theta_{\mathrm{hi}}=0.65$, $\theta_{\mathrm{lo}}=0.35$, $N_{\mathrm{on}}=2$, and $N_{\mathrm{hang}}=3$, and watch this 10-frame trace bridge a `/t/` closure while incurring hangover lag:

| Frame $t$ | Acoustic Event | Speech Prob. $p_t$ | Hangover Counter $h_t$ | VAD State |
|---:|---|---:|---|---|
| `1` | Silence | `0.10` | `0` | Inactive |
| `2` | Onset frame 1 | `0.72` | `0` | Debouncing |
| `3` | Consecutive onset | `0.85` | `3` | **Active** |
| `4` | Steady speech | `0.80` | `3` | Active |
| `5` | `/t/` closure | `0.18` | **`2`** | Hold active |
| `6` | `/t/` closure | `0.22` | **`1`** | Hold active |
| `7` | Speech resumes | `0.78` | **`3` (reset!)** | Active |
| `8` | Turn finished | `0.12` | `2` | Hangover drag |
| `9` | Silence | `0.10` | `1` | Hangover drag |
| `10` | Silence | `0.08` | **`0` (fire!)** | **Endpoint closed** |

Frames `5–6` vs. `8–10` expose the rigid bill of this design—the **Hangover Latency Tax**. Saving 2 frames of plosive closure forces us to wait 3 extra silent frames after frame `8` finishes. At hop size $H_{\mathrm{ms}}$, every normal turn unconditionally pays:

$$\Delta_{\mathrm{hang}} = N_{\mathrm{hang}} \cdot H_{\mathrm{ms}} \tag{9-6}$$

In experiment `E09-02`, sweeping three hangover settings over a test utterance ($H_{\mathrm{ms}}=20\ \mathrm{ms}$) containing an $80\ \mathrm{ms}$ plosive gap and a $240\ \mathrm{ms}$ hesitation reveals the exact cliff:

- $N_{\mathrm{hang}} = 1$ (`20.0 ms` tax): Shatters the utterance into `3` spurious endpoints across both gaps.
- $N_{\mathrm{hang}} = 5$ (`100.0 ms` tax): Bridges the $80\ \mathrm{ms}$ plosive, yet still cuts into `2` pieces at the $240\ \mathrm{ms}$ hesitation.
- $N_{\mathrm{hang}} = 13$ (`260.0 ms` tax): Converges to `1` intact turn, at the cost of charging every clean utterance an extra `260.0 ms` of dead air.

**Here lies the ceiling of acoustic silence timers**: acoustic VAD is blind to syntax and intonation. A $400\ \mathrm{ms}$ pause after "What's the weather in Seattle today?" (complete—answer immediately) looks physically identical to a $400\ \mathrm{ms}$ pause after "I want to book next Tuesday, uh..." (incomplete—keep waiting).

<a name="sec-9-2-2"></a>

### 9.2.2 Semantic & Prosodic EOT Taxonomy and Adaptive Timeout Derivation

To break the deadlock between premature cut-ins and sluggish dead air, modern voice agents layer **Semantic and Prosodic End-of-Turn (EOT)** detection above fast acoustic VAD. First examine how a single EOT controller works mathematically, then survey the eight-system ecosystem.

#### Adaptive Semantic-Prosodic EOT Timeout & Speculative Prefill Derivation

The moment acoustic VAD spots a pause, the EOT head inspects recent streaming waveform prosody (pitch fall, final lengthening $\to p_{\mathrm{pros}} \in [0, 1]$) or streaming ASR text (grammatical closure $\to p_{\mathrm{sem}} \in [0, 1]$), fusing them into $p_{\mathrm{eot}} = w_{\mathrm{sem}} p_{\mathrm{sem}} + w_{\mathrm{pros}} p_{\mathrm{pros}}$ (e.g., $w_{\mathrm{sem}} = 0.65,\ w_{\mathrm{pros}} = 0.35$).

Instead of a rigid silence cutoff, substitute $p_{\mathrm{eot}}$ into a monotonically decreasing **adaptive endpoint wait window**:

$$\tau_{\mathrm{end}}(p_{\mathrm{eot}}) = \tau_{\min} + \big(\tau_{\max} - \tau_{\min}\big)\,\big(1 - p_{\mathrm{eot}}\big)^{\gamma}, \qquad \gamma > 0 \tag{9-7}$$

Local symbol $\tau_{\mathrm{end}}$ matches Figure 47 for the millisecond wait cutoff (distinct from flow-matching time $\tau \in [0, 1]$, `N2`). Floor $\tau_{\min}$ (typically `180 ms`) governs crisp replies on finished clauses, while ceiling $\tau_{\max}$ (typically `1200 ms`) shields mid-clause hesitations.

Why choose curvature $\gamma = 1.5$ over linear $\gamma = 1.0$? Test mid-confidence $p_{\mathrm{eot}} = 0.5$: linear scaling yields $180 + 1020 \times 0.5 = 690\ \mathrm{ms}$, whereas $\gamma = 1.5$ tightens to $180 + 1020 \times 0.5^{1.5} \approx \mathbf{541\ \mathrm{ms}}$, keeping pauses generous while sharpening mid-to-high-confidence handoffs. Endpoint commit triggers once silence reaches $d_{\mathrm{sil}} \ge \tau_{\mathrm{end}}(p_{\mathrm{eot}})$.

**Degenerate limits & hand check (`E09-03`)**: Set $\tau_{\min}=180\ \mathrm{ms}$, $\tau_{\max}=1200\ \mathrm{ms}$, $\gamma=1.5$.

- Limit 1 (certain completion, $p_{\mathrm{eot}} = 1$): $(1 - 1)^{1.5} = 0 \implies \tau_{\mathrm{end}} = 180\ \mathrm{ms}$, matching human $200\ \mathrm{ms}$ cadence.
- Limit 2 (mid-clause pause, $p_{\mathrm{eot}} = 0$): $(1 - 0)^{1.5} = 1 \implies \tau_{\mathrm{end}} = 1200\ \mathrm{ms}$, shielding thinking pauses.
- Worked cases: For a complete question ($p_{\mathrm{sem}}=0.90,\ p_{\mathrm{pros}}=0.85 \implies p_{\mathrm{eot}}=0.8825$), $\tau_{\mathrm{end}} = 180 + 1020 \times 0.1175^{1.5} = \mathbf{221.08\ \mathrm{ms}}$, triggering decisively by `320 ms`. For a mid-turn hesitation ($p_{\mathrm{sem}}=0.15,\ p_{\mathrm{pros}}=0.20 \implies p_{\mathrm{eot}}=0.1675$), $\tau_{\mathrm{end}} = 180 + 1020 \times 0.8325^{1.5} = \mathbf{954.78\ \mathrm{ms}}$, holding quietly through `420 ms`.

On `E09-03`'s $N = 400$ benchmark (true completions averaging `460 ms`, hesitations `410 ms`), a fixed acoustic timer scores **ROC AUC `0.5895`** and falsely cuts **`59.5%`** of hesitations at `400 ms`. Adding Eq. (9-7) boosts **AUC to `0.9918`** (`+0.4023`), drops false cutoffs to **`3.0%`**, and shrinks average completion wait from `400.0 ms` to **`269.69 ms`**.

![Figure 47 ROC and latency trade-off curves comparing acoustic VAD silence timers against semantic/prosodic EOT](../figures_en/fig47_ch09_vad_vs_eot_roc.png)

**How to read Figure 47 in three steps**:

1. **Inspect panel `(a)`'s ROC curves (`↖ Upper-left is better`)**: The rust curve (`Acoustic-Only VAD Silence Timer`, `AUC = 0.5895`) hugs the gray random diagonal, triggering `59.5%` false cutoffs at its `400 ms` point. Adding prosody ($f_0$/energy, dashed gold) leaps to `AUC = 0.9807`, and fusing semantics (solid green) hits **`AUC = 0.9918`** with a sweet spot of `3.0%` false cutoffs and `91.0%` recall.
2. **Trace panel `(b)`'s adaptive wait curve (`↘ Lower-right: faster turns`)**: Compared against the horizontal `500 ms` red fixed VAD line, solid blue $\tau_{\mathrm{end}}(p_{\mathrm{eot}})$ bifurcates cleanly—auto-extending `>900 ms` on low-confidence pauses to prevent cut-ins, while tightening to `221.08 ms` on a complete question ($p_{\mathrm{eot}} = 0.8825$).
3. **Spot the extra speedup lever on the dashed green curve**: Past $p_{\mathrm{eot}} \approx 0.45$, emitting speculative pre-generation (`EagerEndOfTurn`) launches LLM prefill early, pulling effective perceived wait straight toward the lower-right floor.

In cascaded agents, Deepgram Flux and LiveKit Agents emit `EagerEndOfTurn` to pre-launch LLM generation and cancel silently on `TurnResumed`. Its expected latency saving and compute ledger reside in [Chapter 10 §10.2.3](10_voice-agent-engineering.md#sec-10-2-3) (Eq. `(10-6)`), while `E09-04` audits the `90.0–140.4 ms` reduction from the EOT side.

For chunk-interleaved native full-duplex models, the lossless training-free counterpart is **Speculative Listening** (`arXiv:2611.06982`). Exploiting the **`95.3%` silence-consistency hypothesis**—that a quiet listening window usually stays quiet over the next chunk—it pre-drafts outputs and verifies exact equivalence once audio arrives, accelerating speech chunks `2.6×–2.8×`, tool chunks up to `23.4×`, and trimming decode latency `73%` ([Chapter 12 §12.1.4](12_streaming-serving-edge.md#sec-12-1-4)).

With the mechanics clear, compare eight foundational and production EOT systems (`≤ 5`-column quick reference):

| EOT / Turn System | Input & Footprint | Typical Latency | Output Mechanism & Strengths | License & Role |
|---|---|---|---|---|
| **TurnGPT** (`2010.10874`) | Text transcripts (Transformer) | Low (text LM) | Predicts syntactic/pragmatic TRP closure | Foundational academic baseline (blind to prosody) |
| **VAP** (`2205.09812`) | **Dual-channel raw audio** | Real-time streaming | Forecasts 256 joint dual-speaker states over `2.0 s`, label-free | Self-supervised acoustic turn foundation (`§9.4`) |
| **LiveKit Turn Detector** | Streaming ASR text (`396 MB` INT8) | `50–160 ms` CPU | Fires on VAD pause; scales EOU wait dynamically | **LiveKit proprietary restricted** (no standalone reuse) |
| **Smart-Turn v3** (Daily) | **Raw audio waveform** (`8 MB` INT8) | **`~12 ms`** CPU | Whisper-Tiny hears pitch falls & fillers across 23 languages | **`BSD-2-Clause`** (zero-GPU commercial default) |
| **TEN Turn Detection** | Text / dialogue classifier | Low | Three-way label: `finished / wait / unfinished` | Bundled in TEN runtime (audit non-OSI terms) |
| **AssemblyAI Univ.-Strm.** | Joint audio + semantic CSR | `< 300 ms` | Iterative `Turn` events + **mid-entity protection** (OTPs/phones) | Closed commercial API (replaces DIY plumbing) |
| **Deepgram Flux** | Joint audio + semantic CSR | **`~260 ms`** | `EndOfTurn` / `EagerEndOfTurn` / `TurnResumed` | Closed commercial API (speculative benchmark) |
| **OpenAI Semantic VAD** | Server-side audio + semantics | Hosted server-side | Scales silence tolerance around semantic closure & fillers | Built into closed OpenAI Realtime |

**Why text EOT and audio-native EOT complement each other**: Pure text EOT catches open grammar ("Because...") cleanly, yet waits for ASR tokens and cannot distinguish a falling final `"Okay."` from a flat trailing `"Okay—and one more thing."` Audio-native `8 MB` **Smart-Turn v3** reads prosody straight from waveforms in `~12 ms` on CPU, bypassing ASR delay altogether.

<a name="sec-9-2-3"></a>

### 9.2.3 Client AEC Interface, Neural Self-Listening Anchoring & 2026 Runtime Duplex Control

On speakerphones, laptops, or smart glasses, full-duplex barge-in requires **client-side Acoustic Echo Cancellation (AEC)** locked to the hardware audio clock strictly upstream of neural noise suppressors. **DeepFilterNet 1/2/3** (`arXiv:2110.05588`, `2205.05474`, `2305.08227`) and **DTLN** (`arXiv:2005.07551`) lack speaker reference taps and cannot replace AEC, whereas lightweight **DTLN-aec** (`arXiv:2010.14337`, MIT) pairs naturally with WebRTC AEC3.

The authoritative derivation of client NLMS AEC, Geigel double-talk freezing, WebRTC AEC3 cold-start convergence, and Chromium Bug 687574 lives in [Chapter 10 §10.3.3](10_voice-agent-engineering.md#sec-10-3-3) (Eq. `(10-12)`). Before diving into software nets, view **physical self-echo defense (AEC)** and **predictive pause discrimination (VAP `2.0 s` probability map, derived in `§9.4`)** side by side:

![Figure 150 Full-duplex physical front line and lookahead: (a) acoustic echo cancellation AEC loop and (b) VAP next 2.0 s probability heatmap](../figures_en/fig150_concept_aec_loop_vap_heatmap.png)

**How to read Figure 150 in three steps**:

1. **Trace panel `(a)`'s AEC closed loop**: Agent playback reference $x(t)$ reflects through room impulse response $h(t)$ and mixes with user speech $s(t)$ into mic input $y(t) = s(t) + h * x(t)$. Adaptive filter $\hat{h}(t)$ estimates echo $\hat{y}(t) = \hat{h} * x$, subtracts it at $\Sigma$ to pass clean residual $e(t) \approx s(t)$ to VAD (`ERLE > 25 dB`), and feeds the error back to update $\hat{h}(t)$—breaking self-barge-in loops.
2. **Compare panel `(b)`'s mirrored VAP `2.0 s` four-window heatmaps** (`0.2 s, 0.4 s, 0.6 s, 0.8 s`, `4 Wins × 2 Ch = 2^8 = 256 Joint States`): In **Case 1 (Mid-utterance hesitation / `'uh...'`)**, User activity climbs across `[0.32, 0.76, 0.88, 0.91]` while System stays flat at `[0.08, 0.06, 0.05, 0.04]`, signaling **`Keep waiting (P_hold = 0.91)`**. In **Case 2 (Turn-end pause TRP)**, the pattern flips cleanly—User drops across `[0.10, 0.05, 0.04, 0.03]` while System surges `[0.44, 0.82, 0.91, 0.93]`, triggering **`Take turn now! (P_shift = 0.91)`**.
3. **Note the bottom synergy rule**: AEC first subtracts the agent's own echo at the input boundary to stop self-interruption, and VAP then looks `2.0 s` ahead to separate hesitation (`Hold`) from turn transfer (`Shift`). Exercise `E09-07` and demos `ch09_08`/`ch09_09` let you hear AEC's rescue directly.

Downstream of acoustic front ends, production orchestrators add two software safety nets against false halts:

- **LiveKit Agents**: Pairs **Adaptive mode** (an onset-prosody audio classifier filtering backchannels during the opening few hundred milliseconds) with **VAD mode**, where false-interruption recovery briefly pauses audio on suspected speech and automatically resumes playback if no valid ASR words materialize before timeout.
- **Pipecat (Daily)**: Exposes pluggable `UserTurnStartStrategy` hooks (supporting Krisp VIVA interruption predictors and `min_words` guards) plus `pipecat-backchannel`; confirmed barge-ins broadcast an `InterruptionFrame` to flush TTS queues and cancel active LLM streams.

Post-barge-in coherence also confronts the faster-than-real-time **"Phantom Context"** trap: at `RTF = 0.15`, synthesis finishes seconds ahead of speaker playout (`E09-08` audits the `72.22%` truncation ledger). Full protocol rollback math for OpenAI Realtime `conversation.item.truncate` and Twilio `clear` + `mark` lives exclusively in [Chapter 10 §10.3.2](10_voice-agent-engineering.md#sec-10-3-2) (Eqs. `(10-10)`–`(10-11)`).

In 2026, native full-duplex neural models internalized three of these system patches directly into weights: **playback-causal self-listening**, **synchronized speech-language-action channels**, and **training-free runtime logit-bias control**.

#### 1. Neural Self-Listening Anchoring (`arXiv:2609.05592`)

Client-side `conversation.item.truncate` relies on external timestamp alignment. **Self-Listening** (Zhou et al., 2026, `arXiv:2609.05592`, LoopSpeech / `Qwen2.5-Omni-7B`) borrows human bone-conduction auditory feedback to solve the asynchronous anchoring gap natively.

Consider counting aloud: the model pre-generates `"1, 2, 3, 4, 5"`, yet the speaker plays only `"1, 2"` before the user interrupts asking "What comes next?" Without self-listening, the model believes it finished `"5"` and answers `"6"`. Self-Listening conditions generation strictly on the **actually played speaker stream** $\mathbf{a}^{(\mathrm{play})}_t$ interleaved with user audio $\mathbf{a}^{(\mathrm{usr})}_t$ and text $w_t$:

$$P\!\left(w_t,\, \mathbf{a}^{(\mathrm{sys})}_t \mid \mathcal{H}^{\mathrm{play}}_{<t}\right), \qquad \mathcal{H}^{\mathrm{play}}_{<t} = \Big\{\big(\mathbf{a}^{(\mathrm{usr})}_{\tau},\; \mathbf{a}^{(\mathrm{play})}_{\tau},\; w_{\tau}\big)\Big\}_{\tau=1}^{t-1} \tag{9-8}$$

Because $\mathbf{a}^{(\mathrm{play})}_{\tau}$ stops cleanly at `"2"`, unplayed `"3, 4, 5"` never enter $\mathcal{H}^{\mathrm{play}}_{<t}$ and the model answers `"3"`. On **AnchorSpeech** (counting, countdowns, and spelling under interruption), anchoring accuracy leaps from **`7.8%` to `73.0%`** (`+65.2 pp`), beating commercial `GPT-Realtime-2.1` by over `29` percentage points.

#### 2. Synchronized Speech-Language-Action Channels (`DuplexSLA`, `arXiv:2605.20755`)

Splicing external tool calls into a clock-locked audio stream traditionally shatters cadence. **DuplexSLA** (Zhang et al., 2026, `arXiv:2605.20755`, ~7B backbone) aligns three output tracks on one **`160 ms`** chunk clock—assistant speech $\mathbf{s}_t$, internal text $\mathbf{w}_t$, and a rate-limited textual tool/action stream $\mathbf{u}^{\mathrm{act}}_t$ ($\le 10$ tokens/chunk, zero external VAD):

$$p\!\left(\mathbf{s}_t,\, \mathbf{w}_t,\, \mathbf{u}^{\mathrm{act}}_t \mid \mathbf{h}_{<t}\right) = p\!\left(\mathbf{w}_t,\, \mathbf{u}^{\mathrm{act}}_t \mid \mathbf{h}_{<t}\right)\,p\!\left(\mathbf{s}_t \mid \mathbf{h}_{<t},\, \mathbf{w}_t,\, \mathbf{u}^{\mathrm{act}}_t\right) \tag{9-9}$$

Watch one `160 ms` chunk in action: as the user finishes "Check tomorrow's flights to Tokyo," the chunk jointly emits `[w_t="check Tokyo flights", u_act=search_flight("Tokyo")]` and immediately conditions speech `s_t="Sure, checking now"` on the same beat—launching backend search with zero dead air. On `DuplexSLA-Bench` (`2,100` cases), it hits **`85.56%`** tool accuracy at **`0.64 s`** latency (**`4.3×`** faster than cascaded `91.33% @ 2.77 s`) and **`98.33%`** backchannel accuracy.

#### 3. Training-Free Runtime Logit-Bias Control (`AdaptDuplex`, `arXiv:2609.29217`)

Statically fine-tuned duplex models stay locked to one sensitivity operating point. **AdaptDuplex** (Zhou et al., 2026, `arXiv:2609.29217`) augments open-source `Qwen3-Omni` with behavioral protocol tokens (yield, hold/speak, backchannel, reasoning), allowing **training-free runtime steering via logit bias**:

$$\tilde{\ell}_t(c) = \ell_t(c) + \lambda_{\mathrm{turn}}\,\mathbb{I}\!\left[c \in \mathcal{C}_{\mathrm{yield}}\right] - \lambda_{\mathrm{hold}}\,\mathbb{I}\!\left[c \in \mathcal{C}_{\mathrm{speak}}\right] \tag{9-10}$$

Here $\mathcal{C}_{\mathrm{yield}}$ and $\mathcal{C}_{\mathrm{speak}}$ denote yielding and speaking/holding protocol token sets. Do a quick mental check: suppose raw logits are $\ell(\langle\mathrm{yield}\rangle) = 0.0$ and $\ell(\langle\mathrm{speak}\rangle) = 0.85$, giving a binary yield probability of just $\sigma(-0.85) \approx \mathbf{0.30}$.

When a noisy call center demands snappier yielding, injecting $\lambda_{\mathrm{turn}} = 1.2$ and $\lambda_{\mathrm{hold}} = 0.9$ shifts logits to $\tilde{\ell}(\langle\mathrm{yield}\rangle) = 1.2$ and $\tilde{\ell}(\langle\mathrm{speak}\rangle) = -0.05$, raising yield probability to $\sigma(1.25) \approx \mathbf{0.78}$ with zero retraining.

On Full-Duplex-Bench v1 interruption, AdaptDuplex hits **`0.985` TOR** at **`0.131 s`** latency and scores **`69.6`–`72.9`** Final on real-human bilingual `HumDial-FDBench`.

**🎧 Headphone Listening Guide (Group B, Stereo Headphones Required!)**: The 5 clips below share export gain `1.0374` (`3.20 s`, `16 kHz`, Left `Ch0` User / Right `Ch1` System—lower your volume first). Track the timestamps to hear backchannel pass-through, false halts, clean yielding, echo stutter loops, and NLMS AEC rescue:

| Stereo Demo Link (`Ch0` Left User / `Ch1` Right System) | Timestamped Listening Cues | `Ch0` / `Ch1` RMS (dBFS) | One-Sentence Auditory Verdict |
|---|---|---|---|
| [ch09_05_backchannel_through_dual.wav](../codes/chapters/ch09/audio/ch09_05_backchannel_through_dual.wav) | Right speaks `[0.15–2.95 s]` + Left soft cue **`[1.10–1.42 s]`** | `-27.88` / `-14.00` | System stays in `DUAL`, gliding across `320 ms` backchannel unbroken |
| [ch09_06_backchannel_false_halt.wav](../codes/chapters/ch09/audio/ch09_06_backchannel_false_halt.wav) | Identical Left cue **`[1.10–1.42 s]`** $\to$ Right cuts **`[1.18–2.15 s]`** | `-27.88` / `-15.98` | Naive VAD mistakes "mm-hmm" for barge-in, causing `~1 s` dead air |
| [ch09_07_true_bargein_yield.wav](../codes/chapters/ch09/audio/ch09_07_true_bargein_yield.wav) | Left firm barge-in **`1.30 s`** $\to$ Right yields **`1.45 s`**, replies **`2.65 s`** | `-18.32` / `-16.63` | Crisp `150 ms` floor handoff followed by coherent new-intent reply |
| [ch09_08_echo_self_interrupt_loop.wav](../codes/chapters/ch09/audio/ch09_08_echo_self_interrupt_loop.wav) | Right cuts itself at **`0.42 / 1.16 / 1.90 s`**; echo ghosts in Left | `-23.97` / `-16.74` | Without AEC, room reflections trigger repeated self-interruption stutter |
| [ch09_09_aec_clean_bargein.wav](../codes/chapters/ch09/audio/ch09_09_aec_clean_bargein.wav) | `[0.45–1.55 s]` echo crushed to `-51.3 dBFS` $\to$ Left **`1.65 s`** cut-in, Right **`1.80 s`** yield | `-19.96` / `-15.29` | DTD-NLMS AEC hits **`30.57 dB` ERLE**, silencing echo while preserving barge-in |

> **Section Failure Boundary**: Neural Self-Listening (Eq. (9-8)) requires accurate client playback-boundary telemetry; hidden audio-driver jitter above `200 ms` still causes mild anchoring drift. Over-driving runtime logit biases $|\lambda|$ in Eq. (9-10) can distort non-control token calibration and must remain within offline-validated bounds.

---

<a name="sec-9-3"></a>

## 9.3 Deep Anatomy of Flagship Full-Duplex Neural Architectures

Between 2022 and 2026, labs explored dozens of ways to unify concurrent listening and speaking inside one neural network. Moving from anchors to landscape, start with this **3-row architectural prototype map**, then dissect each prototype's internal tensor clock before closing with compact grouped landmark tables (full 20-system archive in Layer-2 Handbooks [`HB-02`](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md) and [`HB-06`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)):

| Architectural Archetype | Anchor Model | Core Duplex Clock Mechanism | Typical Latency Floor | Sweet Spot & Core Trade-Off |
|---|---|---|---|---|
| **Prototype A · L1 Hidden Sidecar** | **Freeze-Omni** | Frozen text LLM + chunk hidden-state 3-way head | `~370–953 ms` | Zero text-IQ forgetting, longer chunk wait |
| **Prototype B · L2 Lockstep Dual-Stream** | **Moshi / PersonaPlex-7B** | `12.5 Hz` (`80 ms`) dual audio streams + Inner Monologue | **`70–200 ms`** | Phone-grade instant barge-in; heavy for high-FPS video |
| **Prototype C · L2 Active TDM** | **MiniCPM-o 4.5 (9B)** | `1 Hz` audiovisual slices + `<SPEAK>/<LISTEN>` gate | `~300–500 ms` | `<12 GiB` edge see-listen-speak; coarser sub-second cut-in |

In experiment `E09-09`, we audit end-to-end voice-to-voice (V2V) latency floors across tiers. A typical 8-hop L0 cascade totals **`785.0 ms`** (or **`425.0 ms`** with aggressive speculative prefill); an L1 chunked sidecar reaches **`370.0 ms`**; L2 lockstep Moshi hits a **`160.0 ms`** theoretical floor (`~200.0 ms` measured), delivering a **`3.925×`** speedup over the typical cascade.

<a name="sec-9-3-1"></a>

### 9.3.1 Moshi (`arXiv:2410.00037`): Lock-Step Dual-Stream RQ-Transformer & Inner Monologue

Kyutai's **Moshi** established the canonical blueprint for token-level native full-duplex models (L2). It remedies both textless dGSLM's missing world knowledge and half-duplex cascades' latency wall via three pillars (Mimi's Split-RVQ lives in Chapter 3; here we dissect the dual-stream clock):

1. **Rigid `12.5 Hz` ($80\ \mathrm{ms}$) frame clock**: Both user microphone audio and system output audio pass through the causal Mimi codec at $f_r = 12.5\ \mathrm{Hz}$, emitting $Q = 8$ codebooks per frame ($V_q = 2{,}048$) at $12.5 \times 8 \times 11 = 1.1\ \mathrm{kbps}$ per stream.
2. **Time-aligned Inner Monologue text prefix**: At each $80\ \mathrm{ms}$ tick $t$, the model tracks one forced-aligned subword stream $W_t$ alongside its own speech (`<PAD>` during silence or continuations, `<EPAD>` before new words). Predicting $W_t$ before acoustic codebooks injects LLM reasoning and gives live transcripts for free.
3. **17-stream fusion + acoustic delay $\Delta_a$ in an RQ-Transformer**: Instead of stretching the 7B context $17\times$, Moshi assigns cross-time modeling to a **7B Temporal Transformer** (32 layers, $d=4096$, 32 heads) and within-frame codebook prediction to a **6-layer Depth Transformer** ($d=1024$, 16 heads). Acoustic codebooks $q \in \{2,\dots,8\}$ on both streams $s \in \{\mathrm{sys}, \mathrm{usr}\}$ shift back by $\Delta_a$ ticks relative to text $W_t$ and semantic codebook $q=1$:

$$\tilde{c}^{(s)}_{t,1} = c^{(s)}_{t,1}, \qquad \tilde{c}^{(s)}_{t,q} = c^{(s)}_{t - \Delta_a,\, q} \quad \bigl(s \in \{\mathrm{sys},\mathrm{usr}\},\; q \in \{2,\dots,8\}\bigr) \tag{9-11}$$

Why deliberately lag acoustic codebooks $q = 2\dots 8$ by $\Delta_a = 1$ tick (`80 ms`)? **Let the model decide *which word* ($W_t$) and *semantic skeleton* ($q=1$) to utter on this beat, then paint vocal timbre and high-frequency texture ($q=2\dots 8$) on the next beat** rather than guessing blindly. Unrolling five ticks `t = 1..5` (`400 ms`, matching Figure 117(a) as the system replies `"Got it, I..."`) makes all 17 streams transparent:

| Clock Tick $t$ (`80 ms`/tick) | `t = 1` | `t = 2` | `t = 3` | `t = 4` | `t = 5` |
|---|---|---|---|---|---|
| User mic stream $U_t$ (**teacher-forced** live audio) | $U_1$ (tail) | $U_2$ (silence) | $U_3$ (silence) | $U_4$ (silence) | $U_5$ (silence) |
| System Inner Monologue $W_t$ (emitted first) | `<pad>` | **`Got`** | **`it,`** | `<pad>` | **`I`** |
| System semantic codebook $q=1$ (zero delay) | $c^{(\mathrm{sys})}_{1,1}$ | $c^{(\mathrm{sys})}_{2,1}$ (`Got`) | $c^{(\mathrm{sys})}_{3,1}$ (`it,`) | $c^{(\mathrm{sys})}_{4,1}$ | $c^{(\mathrm{sys})}_{5,1}$ (`I`) |
| System acoustic codebooks $q=2\dots 8$ ($\Delta_a = 1$ shift) | `<BOS>` | $c^{(\mathrm{sys})}_{1,2:8}$ | $c^{(\mathrm{sys})}_{2,2:8}$ (renders `Got`) | $c^{(\mathrm{sys})}_{3,2:8}$ (renders `it,`) | $c^{(\mathrm{sys})}_{4,2:8}$ |

At every $80\ \mathrm{ms}$ tick $t$, the Temporal Transformer sums the previous tick's Inner Monologue embedding with all 16 Eq. (9-11)-aligned dual-speaker codebook embeddings to advance $\mathbf{h}_t \in \mathbb{R}^{4096}$:

$$\mathbf{e}_t^{\mathrm{in}} = \mathbf{E}_{\mathrm{txt}}(W_{t-1}) + \sum_{q=1}^{8} \mathbf{E}_q^{(\mathrm{sys})}\!\left(\tilde{c}^{(\mathrm{sys})}_{t-1,q}\right) + \sum_{q=1}^{8} \mathbf{E}_q^{(\mathrm{usr})}\!\left(\tilde{c}^{(\mathrm{usr})}_{t-1,q}\right), \qquad \mathbf{h}_t = \mathrm{TemporalTF}_{32\mathrm{L}}(\mathbf{e}_{1:t}^{\mathrm{in}}) \tag{9-12}$$

Next, the exact chain rule samples $W_t$ from the temporal backbone and sequentially samples the 8 system codebooks via the depth sub-network. Beginners often ask why inference applies **teacher forcing** to the user stream: in a live call, the model never needs to *predict* what the caller just said—live microphone tokens $\tilde{c}^{(\mathrm{usr})}_{t,1:8}$ arrive directly as ground truth and slot straight into the history cache:

$$P\!\left(W_t, \tilde{c}^{(\mathrm{sys})}_{t,1:8} \mid \mathbf{x}_{<t}\right) = P\!\left(W_t \mid \mathbf{h}_t\right) \prod_{q=1}^{8} P\!\left(\tilde{c}^{(\mathrm{sys})}_{t,q} \mid \mathbf{h}_t,\, W_t,\, \tilde{c}^{(\mathrm{sys})}_{t,1:q-1}\right) \tag{9-13}$$

**Theoretical latency floor (`E09-10`)**: Moshi pre-trains with $\Delta_a = 2$ ($160\ \mathrm{ms}$ offset) and fine-tunes down to **$\Delta_a = 1$ ($80\ \mathrm{ms}$)**. Decoding requires buffering one $80\ \mathrm{ms}$ Mimi frame plus waiting $\Delta_a$ alignment ticks:

$$\Delta_{\mathrm{Moshi}} = \frac{1 + \Delta_a}{f_r} = \frac{1 + 1}{12.5\ \mathrm{Hz}} = \mathbf{160\ \mathrm{ms}} \qquad (\Delta_a = 2 \Rightarrow 240\ \mathrm{ms}) \tag{9-14}$$

Adding one GPU step and transport (~$40\ \mathrm{ms}$), Moshi achieves **`~200 ms`** end-to-end latency on a single NVIDIA L4—matching human TRP cadence. In `E09-10`, a toy RQ-Transformer confirms Eq. (9-13) exactly: text log-probability `-5.860649` plus the 8-codebook sum `-21.886163` equals joint log-likelihood `-27.746813` (residual `0.0`). Because $\mathbf{h}_t$ observes live user audio every $80\ \mathrm{ms}$, Moshi handles barge-in and backchannels natively without external VAD.

<a name="sec-9-3-2"></a>

### 9.3.2 NVIDIA PersonaPlex-7B (`arXiv:2602.06053`): Hybrid System Prompt, KV Pinning & 440 Hz Sentinel

Vanilla Moshi locks vocal timbre and persona inside pre-trained weights, blocking runtime customization of enterprise agent roles or target voices. NVIDIA's **PersonaPlex-7B** (`personaplex-7b-v1`, `MIT` code, NVIDIA Open Model License weights) inherits the Moshi-7B + Mimi backbone (`dep_q = 16`, unrolling 8 system and 8 user depth micro-steps while sampling only system codebooks and teacher-forcing user codebooks) and unlocks zero-shot persona and voice control via three mechanisms:

1. **Multi-stream Hybrid System Prompt**: Let total prompt length be $S_p = S_v + S_t$. During one pre-call prefill, $S_v$ frames of Mimi reference-speaker tokens load into the system audio channel (Voice Prompt), followed by $S_t$ frames of `<system> ... </system>` role rules in the system text channel (Text Role Prompt), crossing a delimiter into live dialogue (voice-first and text-first perform equivalently; voice-first enables reusing pre-encoded voice caches).
2. **`440 Hz` pure-sine sentinel on the user channel**: Across the 0-indexed prefill span $[0, S_p)$ ($S_v + S_t$ frames), the user channel receives Mimi-encoded **`440 Hz` pure sine audio** instead of silence. Long-conversation tuning teaches vanilla Moshi that user silence signals "my turn to speak," so silent prefill triggers premature cut-ins. The out-of-distribution `440 Hz` tone unambiguously tells the temporal backbone: "configuration loading—stay quiet."
3. **Permanent KV-Cache Pinning (Attention Sink)**: When long calls outgrow sliding-window capacity $W$, standard FIFO eviction flushes the opening $[0, S_p)$ prompt frames, inducing voice drift and persona amnesia. PersonaPlex **permanently pins** $[0, S_p)$ at the head of the KV cache while sliding only dialogue frames, locking identity over arbitrary durations.

PersonaPlex fine-tunes Moshi-7B on **1,217 hours of real full-duplex calls** (7,303 Fisher English calls augmented with silence and negative-offset perturbations) blended with LLM+TTS role-play dialogues at learning rates `LR = 2e-6 / 4e-6` (`2602.06053` Appendix Table 6). On Full-Duplex-Bench v1, its pure-synthetic variant hits **`70 ms`** smooth turn latency (`Smooth TOR = 0.992`), while the open Fisher-mixed release (`personaplex-7b-v1`) measures **`170 ms`** (`Smooth TOR = 0.908`), **`1.000`** interruption yielding, and **`4.210`** post-barge-in GPT-4o coherence (up from Moshi's `0.765`).

**🎧 Headphone Demo of the PersonaPlex `440 Hz` Sentinel (`Group A` Clip 5, `3.20 s` stereo, shared gain `1.0667`)**: Put on headphones and follow the timestamps below—hear the steady `1.50 s` `440 Hz` tone in your left ear suppress premature speech while the right ear warms up voice and role prompts, then snaps back in `70 ms`:

| Stereo Demo Link (`Ch0` Left User / `Ch1` Right System) | Timestamped Listening Cues | `Ch0` / `Ch1` RMS (dBFS) | One-Sentence Auditory Verdict |
|---|---|---|---|
| [ch09_10_personaplex_440hz_prefill.wav](../codes/chapters/ch09/audio/ch09_10_personaplex_440hz_prefill.wav) | Left `[0.00–1.50 s]` `440 Hz` tone; Right `[0.08–1.04 s]` voice prompt + `[1.10–1.50 s]` silent role read; Left `[1.65–2.45 s]` query $\to$ Right replies **`2.52 s`** | `-12.58` / `-16.40` | `440 Hz` sentinel enforces prefill silence, unlocking `70 ms` live turn-taking |

<a name="sec-9-3-3"></a>

### 9.3.3 `[★★ Advanced]` Five-Step Mathematical Anatomy of PersonaPlex KV Pinning & 440 Hz Prefill

To understand why these two deceptively simple mechanisms govern long-horizon full-duplex reliability, we dissect both via the five-step protocol.

#### Step 1: Physical & Attention Intuition

Inside a bounded sliding window of size $W$, visible positions compete for a unit Softmax probability budget. Once FIFO pushes prompt prefix $[0, S_p)$ off the cliff, query $\mathbf{q}_t$ loses every key-value anchor defining "who I am and how I sound," dropping prompt attention mass to zero.

The `440 Hz` sentinel exploits complementary spectral geometry: human speech spreads power across harmonics shaped by broad vocal-tract formants, and room silence looks like flat low-level white/pink noise. Only a pure sinusoid concentrates nearly $100\%$ of power into one narrow bin, creating maximal latent separation from both silence and speech.

#### Step 2: Minimal Hand-Worked Example ($S_p = 16,\ W = 64,\ t \in \{24, 63, 80, 239\}$)

Consider prompt length $S_p = 16$ frames, KV window $W = 64$ frames, and head dimension $d_h = 32$. Prompt keys cluster around unit persona/timbre anchor $\mathbf{u}_{\mathrm{p}}$, dialogue keys are zero-mean contextual vectors, and queries $\mathbf{q}_t$ retain an alignment component toward $\mathbf{u}_{\mathrm{p}}$.

- Before overflow ($t = 24 < 64$ and $t = 63 < 64$), FIFO and KV pinning share identical index sets $[0, t]$ and identical prompt attention mass $\alpha_{\mathrm{prompt}}$. Experiment `E09-11` records `0.718616` and `0.302610`, with output cosine similarity to $\mathbf{u}_{\mathrm{p}}$ at `0.978935` and `0.870378`.
- Past overflow ($t = 80 \ge 64$), FIFO keeps only $[17, 80]$, **evicting every prompt slot $[0, 15]$**: $\alpha_{\mathrm{prompt}}^{\mathrm{FIFO}}$ drops to **`0.0`** and anchor cosine collapses to **`-0.121553`** (`0.014141` at $t = 239$). KV pinning retains $[0, 15] \cup [33, 80]$, keeping prompt mass steady at **`0.323659`** (**`0.271385`** at $t = 239$) and preserving timbre anchor cosine at **`0.865233`** and **`0.877110`**.

#### Step 3: Step-by-Step Derivation & Degenerate-Limit Check

Let $\mathcal{I}_t$ ($|\mathcal{I}_t| \le W$) be the visible KV index set at tick $t$. FIFO sliding window and PersonaPlex KV pinning define:

$$\mathcal{I}_t^{\mathrm{FIFO}} = \big\{\max(0,\, t - W + 1),\dots, t\big\}, \qquad \mathcal{I}_t^{\mathrm{pin}} = \underbrace{\{0,\dots, S_p - 1\}}_{\text{pinned prompt sink}} \cup \underbrace{\big\{\max(S_p,\, t - (W - S_p) + 1),\dots, t\big\}}_{\text{sliding dialogue window}} \tag{9-15}$$

Single-head scaled dot-product weights and total prompt attention mass are:

$$a_{t,j} = \frac{\exp\!\big(\mathbf{q}_t^\top \mathbf{k}_j / \sqrt{d_h}\big)}{\sum_{m \in \mathcal{I}_t} \exp\!\big(\mathbf{q}_t^\top \mathbf{k}_m / \sqrt{d_h}\big)}, \qquad \alpha_{\mathrm{prompt}}(t) = \sum_{j \in \mathcal{I}_t \cap [0, S_p)} a_{t,j} \tag{9-16}$$

Let $\mu_p > 0$ be the mean scaled dot product on prompt keys and $\mu_d \approx 0$ on dialogue keys. For $t \ge W$:

- Under FIFO, $\mathcal{I}_t^{\mathrm{FIFO}} \cap [0, S_p) = \varnothing$, forcing $\alpha_{\mathrm{prompt}}^{\mathrm{FIFO}}(t) \equiv 0$.
- Under KV pinning, all $S_p$ prompt frames remain alongside $W - S_p$ recent dialogue frames, yielding a strictly positive asymptotic attention floor:

$$\alpha_{\mathrm{prompt}}^{\mathrm{pin}}(t) \approx \frac{S_p \exp(\mu_p)}{S_p \exp(\mu_p) + (W - S_p)\exp(\mu_d)} = \frac{1}{1 + \frac{W - S_p}{S_p}\exp(\mu_d - \mu_p)} > 0 \tag{9-17}$$

Verify Eq. (9-17) mentally: with $S_p = 16$, $W = 64$ ($W - S_p = 48$ dialogue slots), $\mu_p = 1.5$, and $\mu_d = 0$, we obtain $\alpha_{\mathrm{prompt}}^{\mathrm{pin}} \approx \frac{16 e^{1.5}}{16 e^{1.5} + 48} = \frac{71.71}{119.71} \approx \mathbf{0.599}$—whether a call lasts 10 minutes or an hour, attention remains firmly anchored to the target persona.

Next quantify **`440 Hz` sentinel spectral separation**. Applying a Hann-windowed DFT to $x^{(\mathrm{usr})}[n]$ yields power spectrum $P(f)$, defining narrowband $440\ \mathrm{Hz}$ concentration $C_{440}$ and **Wiener spectral flatness $\mathrm{SF}$** (geometric mean divided by arithmetic mean, guarded by $\epsilon > 0$ against $\ln 0$):

$$C_{440} = \frac{\sum_{|f - 440| \le 20} P(f)}{\sum_{f} P(f)}, \qquad \mathrm{SF} = \frac{\exp\!\left(\frac{1}{F}\sum_{f} \ln\bigl(P(f) + \epsilon\bigr)\right)}{\frac{1}{F}\sum_{f} P(f) + \epsilon} \tag{9-18}$$

Why does $\mathrm{SF}$ cleanly split a pure tone from quiet room noise? By the **AM–GM inequality**, the geometric mean never exceeds the arithmetic mean and approaches `1` only for flat power spectra (white noise); cramming energy into one `440 Hz` spike while leaving other bins near `0` drives the geometric mean—and hence $\mathrm{SF}$—straight to `0`. Experiment `E09-12` confirms:

- **Low-noise room silence**: $C_{440} = 0.00373$, $\mathrm{SF} = 0.57456$ (nearly white-flat), inducing premature prefill speech with probability **`0.845765`**.
- **Broadband formant speech**: $C_{440} = 0.000272$, $\mathrm{SF} = 0.033996$ (multi-harmonic broadband).
- **`440 Hz` pure-sine sentinel**: $C_{440} = \mathbf{0.999999}$, $\mathrm{SF} \approx 0.0$—nearly three orders of magnitude apart from silence and speech—suppressing premature prefill speech down to **`0.000611`**.

**Degenerate-limit check**: Setting $S_p = 0$ in Eq. (9-15) collapses $\mathcal{I}_t^{\mathrm{pin}} \equiv \mathcal{I}_t^{\mathrm{FIFO}}$ to a standard sliding window, while letting $W \to \infty$ makes both identical at finite $t$. KV pinning trades a fixed slot budget $S_p$ for non-decaying identity anchoring.

#### Steps 4 & 5: Visual Guide & Failure Boundary

![Figure 48 PersonaPlex-7B hybrid system prompt, permanent KV-cache pinning, and 440 Hz sine-wave anti-cut-in prefill mechanism](../figures_en/fig48_ch09_personaplex_kv_prefill.png)

**How to read Figure 48 in three steps**:

1. **Inspect panel `(a)`'s `139.84 s` eviction cliff** (true window $W = 2{,}048$ frames at `12.5 Hz` = `163.84 s`, prompt $S_p = 300$ frames): For the opening `2.33 min` ($(2048 - 300)/12.5 = 139.84\ \mathrm{s}$), plain FIFO overlaps pinned KV. Entering the shaded `139.84–163.84 s` eviction band flushes prompt slots, collapsing FIFO timbre similarity and persona adherence below `0.55` and `0.42`, whereas pinned KV holds `~0.93+` through `600 s`.
2. **Read panel `(b)`'s dual y-axis bars** (blue left bars = Smooth Turn Latency $\downarrow$; hatched green right bars = Smooth TOR $\uparrow$): `PersonaPlex` synthetic hits **`70 ms / 0.99`** and the open Fisher-mixed checkpoint hits **`170 ms / 0.91`** (both beneath the `200 ms` human pause line), outpacing `Freeze-Omni` (`953 ms / 0.34`) and `Gemini Live v1` (`1301 ms / 0.66`).
3. **Take away the joint lesson**: Permanent KV pinning cures the $W = 2{,}048$ (`139.84 s`) sliding-window cliff while the `440 Hz` sentinel prevents cold-start cut-ins, keeping the open 7B dual-stream checkpoint under `200 ms`.

> **Section Failure Boundary**: Packing multi-page SOP manuals into the hybrid prompt so $S_p$ approaches half of $W$ starves the live dialogue window $W - S_p$ in Eq. (9-15). The agent keeps its voice yet forgets order details spoken two turns ago; lengthy policy lookup belongs in an asynchronous backend brain (Chapter 10).

<a name="sec-9-3-4"></a>

### 9.3.4 MiniCPM-o 4.5 (`arXiv:2604.27393`): 9B On-Device Omni-Flow 1 Hz Active TDM

Moshi and PersonaPlex handle bidirectional speech alone. When an edge device (`<12 GiB` RAM) must **watch live camera frames, listen to a mic, and speak proactively**, standard omni LLMs suffer **half-duplex blocking**: once the backbone starts decoding text, incoming video and audio frames stall waiting for `<EOS>`.

OpenBMB's **MiniCPM-o 4.5** (9B parameters, `Apache-2.0`) solves this via **Omni-Flow Time-Division Multiplexing (TDM)** atop four compact modules:

- **Vision encoder (SigLIP2)**: Slices and resamples live frames (`1 fps`) down to **`64` visual tokens/frame**, $\mathbf{V}_k \in \mathbb{R}^{64 \times d}$.
- **Audio encoder (Whisper-medium)**: Maps `16 kHz` audio to `50 Hz` features with $5\times$ MLP temporal downsampling—just **`10` audio tokens/s**, $\mathbf{A}_k \in \mathbb{R}^{10 \times d}$.
- **Unified backbone (Qwen3-8B)**: Interleaves vision, audio, text, and proactive control tokens inside one shared KV cache.
- **Decoupled speech head (CosyVoice2, `~0.3B`)**: Synthesizes `24 kHz` speech asynchronously via a **`25 Hz` single-codebook FSQ** ($3^8 = 6{,}561$ vocab), streaming conditional flow-matching Mel generator, and HiFTNet vocoder.

**Omni-Flow `1 Hz` active TDM formulation**: Wall-clock time splits into macro-slices $k = 1, 2, \dots$ of period $\Delta T = 1.0\ \mathrm{s}$ (sub-slice millisecond boundaries `[not disclosed in paper]`). Each slice bundles one second of audiovisual perception $\mathbf{I}_k = [\langle\mathrm{vis}\rangle, \mathbf{V}_k, \langle\mathrm{aud}\rangle, \mathbf{A}_k]$ ($64 + 10 + 2 = 76$ tokens) and **appends it non-blockingly to Qwen3-8B's KV cache even while prior audio plays**:

$$\mathcal{S}_{1:K} = \Big[\, \mathbf{I}_1,\; \mathbf{O}_1,\; \mathbf{I}_2,\; \mathbf{O}_2,\; \dots,\; \mathbf{I}_k,\; \mathbf{O}_k \,\Big], \qquad g_k \in \big\{\langle\mathrm{SPEAK}\rangle,\; \langle\mathrm{LISTEN}\rangle\big\} \tag{9-19}$$

After every perception slice $\mathbf{I}_k$, Qwen3-8B predicts one **`1 Hz` active gate token $g_k$**:

- If $g_k = \langle\mathrm{LISTEN}\rangle$: $\mathbf{O}_k = [\langle\mathrm{LISTEN}\rangle]$; playback halts immediately on user barge-in, otherwise the model quietly keeps watching and listening.
- If $g_k = \langle\mathrm{SPEAK}\rangle$: Qwen3-8B emits that second's text and hidden states to the async `0.3B` CosyVoice2 head (streaming `25` FSQ tokens), immediately freeing the backbone for slice $\mathbf{I}_{k+1}$.

Picture a 3-second kitchen scene: **Second 1**, the camera spots a kettle barely steaming while the user stays quiet $\to$ the backbone appends `76` tokens and emits `<LISTEN>`. **Second 2**, thick steam surges and the kettle whistles $\to$ it proactively triggers `<SPEAK>` ("The water's boiling—time to turn it off"). **Second 3**, the user cuts in ("Got it, turning it off") $\to$ slice $\mathbf{I}_3$ hears the voice, flips back to `<LISTEN>`, and flushes remaining audio.

In `E09-13` (6-second trace `[LISTEN, LISTEN, SPEAK, SPEAK, LISTEN, SPEAK]`), perception takes **`76` tokens/slice**, total 6-second backbone KV hits **`477` tokens**, and the decoupled speech head emits **`75` FSQ tokens**. At `50%` speaking duty cycle, backbone KV grows at **`4,770` tokens/minute**, fitting smoothly under `<12 GiB` edge RAM with sliding KV management (Chapter 12 `llama.cpp-omni`).

![Figure 117 Architectural contrast between Moshi synchronous dual-stream clock and MiniCPM-o 4.5 1 Hz active TDM](../figures_en/fig117_concept_moshi_minicpm_tdm.png)

**How to read Figure 117 in three steps**:

1. **Inspect panel `(a)`'s `12.5 Hz (80 ms)` lockstep grid**: User `8-RVQ`, Inner Thought text, and System `8-RVQ` share one rigid `80 ms` beat; the red diagonal arrow highlights `Got` (`t=2`) shifting by `1-step delay align` onto `S_3`, while the `7B Temporal Trunk` and `6L Depth Decoder` achieve a `160 ms` theoretical floor.
2. **Inspect panel `(b)`'s `1 Hz` active TDM cycle**: Each `1.0 s` tick packs `1 fps` SigLIP vision, `1 s` Whisper audio, and a `<listen>`/speak gate inside the `9B Unified Omni Trunk`, offloading speech synthesis to the right-hand decoupled TTS head to keep `Edge VRAM < 12 GiB`.
3. **Compare the bottom trade-off boxes**: Pick Moshi/PersonaPlex when voice-first telephony demands `80 ms` lockstep barge-in; pick `1 Hz` TDM when `<12 GiB` edge hardware must watch cameras or screens and speak proactively.

<a name="sec-9-3-5"></a>

### 9.3.5 SyncLLM, Freeze-Omni, SALMONN-omni & NemotronLabs VoiceChat

Four specialized architectures complement the three mainlines above by tackling **WAN RTT jitter**, **LLM catastrophic forgetting**, **discrete codec loss**, and **parallel tool calling**:

1. **SyncLLM (`arXiv:2409.15594`, Meta AI & UW, EMNLP 2024) — Wall-Clock Sync Chunks & RTT Absorption**:
   Converts Llama-3-8B into a duplex dialogue model by inserting wall-clock sync tokens every $T_c \in [160, 240]\ \mathrm{ms}$ (`212k` h synthetic + `2k` h real calls) to **jointly predict $L_a$ future chunks for both speakers**. Avoiding WAN underruns requires lookahead budget $L_a T_c$ to cover one-way transit plus per-chunk inference:
   $$L_a \cdot T_c \ge \frac{\mathrm{RTT}}{2} + T_{\mathrm{infer}} \implies \mathrm{RTT}_{\max} = 2\big(L_a T_c - T_{\mathrm{infer}}\big) \tag{9-20}$$
   In `E09-14` ($T_c = 200\ \mathrm{ms}$, $T_{\mathrm{infer}} = 45\ \mathrm{ms}$), $L_a = 1$ handles up to **`310.0 ms`** RTT smoothly, whereas `420.0 ms` intercontinental RTT triggers a **`55.0 ms`** stall; raising $L_a = 2$ pushes stall-free RTT to **`710.0 ms`** at the cost of one extra chunk of lag.
2. **Freeze-Omni (`arXiv:2411.00774`, Tencent / VITA-MLLM) — L1 Frozen-Backbone Sidecar**:
   End-to-end dual-stream tuning often incurs the "voice tax" of text-reasoning decay (Chapter 1). Freeze-Omni keeps Qwen2 **strictly frozen** ($\nabla_{\theta_{\mathrm{LLM}}}\mathcal{L} = \mathbf{0}$), training only a chunk encoder, TiCodec speech decoder, and an L1 3-state sidecar head. Experiment `E09-15` verifies exact `0.0` backbone gradient norm; on FDB v1 it achieves `3.615/5` post-barge-in coherence (well ahead of Moshi's `0.765`), trading off `0.953 s` smooth-turn delay.
3. **SALMONN-omni (`arXiv:2505.17060`, ByteDance / Tsinghua, NeurIPS 2025) — Codec-Free Continuous Streaming**:
   Drops discrete audio tokens entirely, feeding continuous streaming speech embeddings into Llama-3-8B and driving a continuous speech synthesizer directly. A learnable dynamic `thinking` state transitions smoothly across listening, thinking, and speaking to unify turn-taking, backchannels, echo suppression, and barge-in.
4. **NemotronLabs VoiceChat (11B, `arXiv:2609.21967`, NVIDIA) — Isolated Parallel Tool-Calling Channel**:
   Splicing JSON function calls inline into clock-locked speech streams causes dead air or malformed syntax. VoiceChat pairs a streaming Fast Conformer with a hybrid Mamba/Transformer `Nemotron-Nano-9B` backbone and splits outputs across **three dedicated parallel tracks**: incremental RNN-T transcripts, continuous TTS decoding, and an **isolated tool-calling output channel**. While an API call takes $T_{\mathrm{tool}}$, the speech channel speaks natural holding filler of duration $T_{\mathrm{hold}}$, compressing exposed dead air to:
   $$\Delta_{\mathrm{dead\text{-}air}}^{\mathrm{parallel}} = T_{\mathrm{TTFP}} + \max\!\big(0,\; T_{\mathrm{tool}} - T_{\mathrm{hold}}\big) \tag{9-21}$$
   In `E09-15` ($T_{\mathrm{tool}} = 1{,}400\ \mathrm{ms}$, $T_{\mathrm{TTFP}} = 180\ \mathrm{ms}$, $T_{\mathrm{hold}} = 1{,}100\ \mathrm{ms}$), serial blocking exposes **`1,580.0 ms`** of dead air, whereas parallel filler slashes it to **`480.0 ms`** (**`69.62%`** saved). On Full-Duplex-Bench, VoiceChat-11B sets open-source SOTA: synthetic Pause TOR **`0.153`** (CANDOR **`0.255`**), Interruption TOR **`100%`**, GPT-4o coherence **`4.330/5`**, and FDB v1.5 backchannel resumption **`93.0%`**. Audit its license carefully: weights ship under **`OpenMDW License Agreement v1.1`** (research-oriented open weights, distinct from PersonaPlex-7B's NVIDIA Open Model License).

**Closing the landscape: compact grouped landmark tables**. Rather than a 20-row wall, the two `≤ 5`-column tables below anchor the major paradigms; the exhaustive 20-system archive—including `LSLM`, `OmniFlatten`, `Mini-Omni2`, `VITA-1.5`, `Hibiki`, `MoshiVis`, `Voila`, `Stream-Omni`, and `DuplexMamba`—lives in Layer-2 Handbooks [`HB-02`](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md) and [`HB-06`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md):

**Table 9-1a: L1 Hidden-State Sidecars & L2 Codec-Free Continuous Block Streams**

| Model (Source) | Level & Backbone | Core Duplex Control Mechanism | Key Metric / Feature | Open Status |
|---|---|---|---|---|
| **Freeze-Omni** (`2411.00774`) | L1 · Frozen Qwen2 + TiCodec | Hidden-state 3-way sidecar ($\nabla_{\theta_{\mathrm{LLM}}}=0$) | Zero text forgetting; barge-in `3.62/5` | Research open (NC weights) |
| **FlexDuo** (`2502.13472`) | L1 · Pluggable module | Explicit `Idle` state + semantic buffer | Cuts Fisher false cuts `24.9%` | Research open |
| **SALMONN-omni** (`2505.17060`) | **L2** · Codec-free Llama-3-8B | Continuous block encoder/synth + `thinking` | Unifies echo & barge-in (`L3` has no published system) | Open repo |

**Table 9-1b: L2 Synchronous Dual-Stream, Active TDM & Parallel Tool Models**

| Model (Source) | Duplex Route & Backbone | Core Clock / Channel Mechanism | Key Metric / Feature | Open Status |
|---|---|---|---|---|
| **dGSLM** (`2203.16502`) | Textless dual-tower HuBERT | Dual-channel discrete unit generation | Pioneer of overlap & laughter; no text IQ | Open source |
| **SyncLLM** (`2409.15594`) | Wall-clock Llama-3-8B | `160–240 ms` chunk lookahead for both sides | Natively absorbs WAN RTT jitter | Research open |
| **Moshi** (`2410.00037`) | `12.5 Hz` dual-stream 7B + Mimi | 17 lockstep streams + Inner Monologue | `160 ms` floor / `~200 ms` measured | Open (`CC-BY-4.0`) |
| **PersonaPlex-7B** (`2602.06053`) | `12.5 Hz` dual-stream 7B + Mimi | Hybrid prompt + KV pin ($W=2048$) + `440 Hz` | Open mixed **`170 ms`** (synth `70 ms`) | `MIT` + NVIDIA Open |
| **MiniCPM-o 4.5** (`2604.27393`) | 9B edge A/V + CosyVoice2 | **Omni-Flow `1 Hz` active TDM** gate | `<12 GiB` edge see-listen-speak | **`Apache-2.0`** |
| **NemotronLabs VoiceChat** (`2609.21967`) | 11B hybrid Mamba/TF | Parallel ASR + speech + **tool channel** | Pause TOR **`0.153`**, BC res. `93%` | `OpenMDW v1.1` (audit) |
| **Fun-Audio-Chat-Duplex / StepAudio 3 RT** | Dual-res 8B / Think-While-Speaking | Frame-rate bridging / private thought track | Clean `Apache-2.0` / FDB `98.9` | Open / Open code |

> **Cross-Chapter Boundary on Full-Duplex RL Alignment**: SFT alone forces a tug-of-war between pause restraint and interruption speed. Frameworks such as **DuplexPO** (`arXiv:2607.07148`) apply factorized dynamic rewards decoupling *when to speak* from *what to say*, pushing interruption yield to `98.7%–100%` without hurting QA. Full audio RL objectives live in [Chapter 11 §11.5](11_sft-preference-and-audio-rl.md#sec-11-5) and [Appendix C §21.1](21_appendix-advanced-math.md#sec-21-1).

---

<a name="sec-9-4"></a>

## 9.4 `[★★ Advanced]` Continuous-Time Markov Turn Hazard Rates & Voice Activity Projection (VAP)

Discrete five-state machines and heuristics enable rapid engineering, yet leave a deeper question open: **"Starting $t$ milliseconds after a pause begins, how do the competing probabilities of user continuation versus system takeover evolve continuously over future time?"** Answering this requires **Continuous-Time Markov Chains (CTMC)** and self-supervised **Voice Activity Projection (VAP)**. Full proofs of semigroup convergence, spectral decomposition, and competing-risk limits live in [Appendix C §21.5](21_appendix-advanced-math.md#sec-21-5).

#### Step 1: Physical & Stochastic-Process Intuition

Compress dual-channel voice activity at any instant into a binary pair $(A(t), B(t)) \in \{0,1\}^2$, yielding four mutually exclusive states: $0=(0,0)$ mutual silence, $1=(1,0)$ user solo, $2=(0,1)$ system solo, and $3=(1,1)$ double-talk overlap.

Picture independent exponential alarm clocks hanging outside each state, ticking at instantaneous **hazard rates** $\lambda_{ij} \ge 0$; whichever clock rings first triggers an immediate jump to state $j$. From silence $(0,0)$, the "user continues" clock ($\lambda_{01}$) races against the "system takes floor" clock ($\lambda_{02}$)—the classic statistical **competing risks** model.

#### Step 2: Minimal Hand-Worked Example ($4 \times 4$ Generator $\mathbf{Q}$ & $200\ \mathrm{ms}$ Evolution)

Choose a $4 \times 4$ instantaneous transition-rate generator matrix $\mathbf{Q}$ calibrated to natural conversational tempo (units $\mathrm{s}^{-1}$, matching `E09-17`):

$$\mathbf{Q} = \begin{pmatrix}
-4.5 & 1.5 & 3.0 & 0.0 \\
1.6 & -2.0 & 0.0 & 0.4 \\
1.4 & 0.0 & -2.2 & 0.8 \\
0.2 & 2.8 & 2.0 & -5.0
\end{pmatrix} \tag{9-22}$$

Check that every row sums strictly to $0$. Two core quantities follow immediately by hand from diagonal and off-diagonal entries:

1. **Expected sojourn time $\mathbb{E}[T_i] = 1 / (-Q_{ii})$**: Silence $(0,0)$ averages $1/4.5 \approx \mathbf{0.222\ \mathrm{s}}$ (matching the $200\ \mathrm{ms}$ human TRP gap); user solo averages $1/2.0 = \mathbf{0.500\ \mathrm{s}}$; system solo averages $1/2.2 \approx \mathbf{0.455\ \mathrm{s}}$; unstable double-talk $(1,1)$ resolves rapidly in $1/5.0 = \mathbf{0.200\ \mathrm{s}}$.
2. **First-jump competing-risk probability $R_{ij} = Q_{ij}/(-Q_{ii})$**: Leaving silence $(0,0)$, the system takes the floor with probability $3.0 / 4.5 = \mathbf{0.6667}$ while the user resumes with probability $1.5 / 4.5 = \mathbf{0.3333}$. Leaving overlap $(1,1)$, user barge-in wins with probability $2.8 / 5.0 = \mathbf{0.5600}$, system BC-through wins with $2.0 / 5.0 = \mathbf{0.4000}$, and awkward mutual silence occurs with just $0.2 / 5.0 = \mathbf{0.0400}$.

#### Step 3: Step-by-Step Kolmogorov Forward Equation & VAP Discrete Projection

Let row vector $\mathbf{p}(t) = [p_0(t), p_1(t), p_2(t), p_3(t)]$ denote the four-state distribution at time $t$. Over an infinitesimal interval $\delta t \to 0^+$, jumping $i \to j \ne i$ has probability $Q_{ij}\delta t + o(\delta t)$ and staying in $i$ has probability $1 + Q_{ii}\delta t + o(\delta t)$ where $Q_{ii} = -\sum_{j\ne i} Q_{ij}$. Expanding $\mathbf{p}(t + \delta t)$ by total probability and letting $\delta t \to 0^+$ yields:

$$\begin{aligned}
p_j(t + \delta t) &= p_j(t)\big(1 + Q_{jj}\delta t\big) + \sum_{i \ne j} p_i(t)\,Q_{ij}\delta t + o(\delta t), \\
\frac{d\mathbf{p}(t)}{dt} &= \lim_{\delta t \to 0^+} \frac{\mathbf{p}(t + \delta t) - \mathbf{p}(t)}{\delta t} = \mathbf{p}(t)\,\mathbf{Q}.
\end{aligned} \tag{9-23}$$

This Kolmogorov forward ODE system has the unique matrix-exponential solution:

$$\mathbf{p}(t) = \mathbf{p}(0)\exp(t\mathbf{Q}) = \mathbf{p}(0)\sum_{m=0}^{\infty} \frac{t^m}{m!}\,\mathbf{Q}^m \tag{9-24}$$

Ground the abstract matrix exponential with a first-order mental check: $\mathbf{p}(t) \approx \mathbf{p}(0)(\mathbf{I} + t\mathbf{Q})$. Starting from silence $\mathbf{p}(0) = [1, 0, 0, 0]$ at $t = 0.10\ \mathrm{s}$, simply scale Row 1 of $\mathbf{Q}$ by `0.1` to get $\mathbf{p}(0.10) \approx [1 - 0.45,\ 0.15,\ 0.30,\ 0] = [\mathbf{0.55},\ \mathbf{0.15},\ \mathbf{0.30},\ \mathbf{0}]$—within just `100 ms`, system takeover already hits `30%`.

In experiment `E09-17`, pure-NumPy scaling-and-squaring solves Eq. (9-24) precisely from $\mathbf{p}(0) = [1, 0, 0, 0]$:

- At $t = 0.20\ \mathrm{s}$: $\mathbf{p}(0.20) = [0.4724,\ 0.1711,\ 0.3278,\ 0.0287]$ (system takeover climbs to `32.78%`).
- At $t = 0.50\ \mathrm{s}$: $\mathbf{p}(0.50) = [0.2739,\ 0.2420,\ 0.4146,\ 0.0695]$.
- At $t = 2.00\ \mathrm{s}$: approaches the stationary distribution $[0.2295,\ 0.2908,\ 0.3933,\ 0.0863]$.

Maximum probability-conservation error is $3.77 \times 10^{-15}$, and centered finite-difference verification of the ODE leaves residual $8.04 \times 10^{-10}$.

**Degenerate-limit check**: Collapsing to a two-state alternating chain $\mathbf{Q}_2 = \begin{pmatrix}-a & a \\ b & -b\end{pmatrix}$ yields $p_0(t) = \frac{b + a e^{-(a+b)t}}{a + b}$, matching our numerical solver to six decimals at $t = 0.40\ \mathrm{s}$. As $t \to 0^+$, $\exp(t\mathbf{Q}) = \mathbf{I} + t\mathbf{Q} + O(t^2)$ recovers instantaneous hazards exactly.

**Bridging to neural models — Voice Activity Projection (VAP, `arXiv:2205.09812`)**: In real dialogue, hazards $\mathbf{Q}(t)$ vary constantly with pitch, rhythm, and syntax. Ekstedt and Skantze slice the upcoming $2.0\ \mathrm{s}$ into 4 growing bins (`0.2 / 0.4 / 0.6 / 0.8 s`, summing to `2.0 s`) and pack "4 user bits + 4 system bits" into one **8-bit code**, enumerating all $2^8 = 256$ discrete joint projection states.

Look back at **Figure 150(b)** and write down two concrete 8-bit state codes to see exactly what lives inside those 256 classes:

- **Mid-utterance hesitation hold (Figure 150(b) Case 1)**: User stays active across the last three bins `[0, 1, 1, 1]` while System stays silent `[0, 0, 0, 0]` $\to$ binary `0111_0000` (state `#112` $\in \mathcal{S}_{\mathrm{usr}>\mathrm{sys}}$). Summing all user-dominant states produces **`P_hold = 0.91` (`Keep waiting`)**.
- **Phrase-final TRP shift (Figure 150(b) Case 2)**: User stays quiet `[0, 0, 0, 0]` while System takes over `[0, 1, 1, 1]` or `[1, 1, 1, 1]` $\to$ binary `0000_0111` (state `#7`) and `0000_1111` (state `#15` $\in \mathcal{S}_{\mathrm{sys}>\mathrm{usr}}$). Summing all system-dominant states yields **`P_shift = 0.91` (`Take turn now!`)**.

A causal Transformer trained self-supervised on stereo dialogue outputs the 256-class posterior $\mathbf{p}_{\mathrm{VAP}}(t) \in \Delta^{255}$, from which we aggregate:

$$P_{\mathrm{shift}}(t) = \sum_{s \in \mathcal{S}_{\mathrm{sys}>\mathrm{usr}}} p_{\mathrm{VAP}, s}(t), \qquad P_{\mathrm{hold}}(t) = \sum_{s \in \mathcal{S}_{\mathrm{usr}>\mathrm{sys}}} p_{\mathrm{VAP}, s}(t) \tag{9-25}$$

In `E09-18`, partitioning all 256 states mutually exclusively conserves probability to exact **`1.0`**. At a TRP, $P_{\mathrm{shift}} = \mathbf{0.9074}$ dominates $P_{\mathrm{hold}} = 0.0570$, flipping symmetrically during a hesitation hold—an approach that directly inspired Smart-Turn and label-free pre-training of multi-stream duplex models.

#### Steps 4 & 5: Advanced Cross-Reference & Failure Boundary

Formal proofs of Perron–Frobenius stationary uniqueness for $\mathbf{Q}$, semigroup composition $\mathbf{P}(s+t)=\mathbf{P}(s)\mathbf{P}(t)$, and inhomogeneous time-varying hazard integrals reside in [Appendix C §21.5](21_appendix-advanced-math.md#sec-21-5).

> **Section Failure Boundary**: Homogeneous CTMCs assume memoryless exponential sojourn times independent of elapsed duration, whereas real utterance lengths follow unimodal log-normal curves. Homogeneous chains therefore serve best for sub-second hazard analysis or analytical baselines; production predictors require neural models (such as VAP or duplex Transformers) emitting context-dependent time-varying hazards.

---

<a name="sec-9-5"></a>

## 9.5 Full-Duplex Quantitative Frontier, Licensing & 18 Zero-GPU Exercises

<a name="sec-9-5-1"></a>

### 9.5.1 Full-Duplex-Bench Frontier & the "Realization Gap"

Following the book's eight-element reporting standard (split, condition, setup, metric, baseline, aggregation, hardware, primary source), the split tables below summarize matched-protocol **Full-Duplex-Bench v1 / v1.5** (`arXiv:2503.04721`, `2507.23159`) numbers from `2503.04721` Table III, PersonaPlex Table 2, `2609.21967`, and public evaluations.

Full multi-turn streaming examiner **Full-Duplex-Bench v2** (`arXiv:2510.07838`, ACL 2026) and hesitant multi-step tool-use **Full-Duplex-Bench v3** (`arXiv:2604.04847`) matrices reside in [`HB-06`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md) and [Chapter 13](13_evaluation-benchmarks-selection.md).

- **Splits & Protocol**: FDB v1 evaluates 4 single-turn axes (synthetic and CANDOR human pauses, backchannels, smooth turns, user interruptions); FDB v1.5 adds overlap stress tests (`BC-Through` / `BC Resumption`, `Int. Ans.`).
- **How to read the split `≤ 6`-column tables**: Check **Table 9-2a** first for pause restraint and backchannel fluency, then **Table 9-2b** for handoff speed and post-barge-in quality.

**Table 9-2a: Pause Restraint & Backchannel Naturalness (Lower TOR/JSD, Higher Pass-Through)**

| Model | Primary Source & Version | Synth Pause TOR $\downarrow$ | CANDOR Pause TOR $\downarrow$ | BC TOR $\downarrow$ / BC JSD $\downarrow$ | FDB v1.5 BC Pass-Through $\uparrow$ |
|---|---|---|---|---|---|
| **dGSLM** (textless baseline) | FDB v1 (`2503.04721`) | `0.934` | `0.935` | `0.691` / `0.934` | — |
| **Moshi (7B)** | FDB v1 (`2503.04721`) | `0.985` | `0.980` | `1.000` / `0.957` | — |
| **Freeze-Omni** | FDB v1 (`2503.04721`) | `0.642` | `0.481` | `0.636` / `0.997` | — |
| **Gemini Live** (v1 baseline) | FDB v1 (`2503.04721`) | `0.255` | `0.310` | **`0.091`** / `0.896` | — |
| **NVIDIA PersonaPlex-7B** | `2602.06053` Tab. 2 + v1.5 | `0.584` | `0.662` | `0.327` / **`0.649`** | BC-through **`41.8%`** |
| **NemotronLabs VoiceChat (11B)** | `2609.21967` (H100) | **`0.153`** | **`0.255`** | — / — | BC Resumption **`93.0%`** |
| **MiniCPM-o 4.5 (9B)** | FDB v1.5 (third-party) | — | — | — / — | BC-through **`52.0%`** |

**Table 9-2b: Smooth Turn-Taking, Interruption Yield & Post-Barge-In Quality**

| Model | Smooth Turn TOR $\uparrow$ | Smooth Lat. (s) $\downarrow$ | Int. TOR $\uparrow$ | Int. GPT-4o (0–5) $\uparrow$ | Int. Lat. (s) $\downarrow$ / v1.5 |
|---|---|---|---|---|---|
| **dGSLM** (textless baseline) | `0.975` | `0.352` | `0.917` | `0.201` | `2.531` |
| **Moshi (7B)** | `0.941` | `0.265` | **`1.000`** | `0.765` | **`0.257`** |
| **Freeze-Omni** | `0.336` | `0.953` | `0.867` | `3.615` | `1.409` |
| **Gemini Live** (v1 baseline) | `0.655` | `1.301` | `0.891` | `3.376` | `1.183` |
| **NVIDIA PersonaPlex-7B** | **`0.992`** | **`0.070`** | **`1.000`** | `4.210` | `0.400` / Int. Ans. `71.0%` |
| **NemotronLabs VoiceChat (11B)** | `0.820` | `0.448` | **`1.000`** | **`4.330`** | `0.480` |
| **MiniCPM-o 4.5 (9B)** | — | — | — | — | Int. Ans. `66.0%` |

![Figure 49 Full-Duplex-Bench Pareto frontier across turn latency, pause restraint (Pause TOR), and interruption response](../figures_en/fig49_ch09_fullduplex_bench_frontier.png)

**How to read Figure 49 in three steps**:

1. **Read panel `(a)`'s speed-vs.-restraint Pareto bubble chart (`↖ Upper-left + big bubble`)**: Moving left cuts turn latency (green band marks `<300 ms Human`), moving up improves pause restraint ($1 - \mathrm{Pause\ TOR}$), and larger bubbles denote higher post-barge-in quality. The dashed green `2026 Pareto Frontier` connects **`PersonaPlex`** (`<300 ms` human band, `4.21/5`) and **`NemotronLabs VoiceChat`** (`0.85` restraint, `4.33/5`), leaving early `Moshi (7B)` (`0.77/5`) and sluggish `Freeze-Omni`/`Gemini Live v1` strictly dominated.
2. **Compare panel `(b)`'s 4D grouped bars across six models**: From left to right in each cluster—`CANDOR Pause Hold` (gold), `Smooth TOR` (blue), `Interrupt TOR` (green), and `Post-barge-in semantic quality (/5)` (rust). Early `dGSLM` and `Moshi 7B` tower on blue/green bars while collapsing on gold/rust; `PersonaPlex` and `NemotronLabs VoiceChat` lift all four bars together for the first time.
3. **Apply `E09-16`'s Pareto takeaway**: No single model wins every axis—choose `PersonaPlex-7B` for sub-100 ms responsiveness, or `NemotronLabs VoiceChat-11B` for maximal pause restraint and `93.0%` backchannel resumption.

Looking past benchmarks, Lu et al. (`2606.19453`), ICASSP HumDial (`arXiv:2604.21406`), and *ConversationalVoice* (`arXiv:2609.08147`) diagnose a 2026 **"Realization Gap"**: many full-duplex models remain brittle under subtle real overlaps and content-driven barge-ins because clean stereo natural-overlap training data is scarce.

To close that gap, **Talking Turns** (`arXiv:2503.01174`) scores turn transitions and awkward silences via a supervised judge, while **WildTurn** (`arXiv:2608.28630`) releases ~`2,981` hours of real stereo dialogues plus a proactive turn controller.

<a name="sec-9-5-2"></a>

### 9.5.2 Four-Layer Open-Source Licensing Traps & Chapter Failure-Boundary Summary

Algorithmic scores are only gate one in production. Teams must audit **code license × weight license × data heritage × vendor lock-in clauses** (the book's authoritative four-layer ledger resides in [Chapter 13 §13.5](13_evaluation-benchmarks-selection.md#sec-13-5); the table below highlights duplex components audited in `E09-18`):

| Component | Role | Code / Weight License | Production Compliance Verdict |
|---|---|---|---|
| **Silero VAD** | Acoustic VAD (`~2 MB`) | `MIT` / `MIT` | **Unrestricted commercial default**; zero telemetry, no lock-in |
| **Daily / Pipecat Smart-Turn v3** | Audio-native EOT (`8 MB INT8`, 23 lang.) | `BSD-2-Clause` / `BSD-2-Clause` | **Unrestricted commercial default**; LiveKit-independent |
| **LiveKit Turn Detector** | Text EOT (`396 MB INT8` Qwen2.5-0.5B) | Plugin `Apache-2.0` / **LiveKit restricted** | **Vendor lock-in**: permitted only inside LiveKit Agents; standalone reuse barred |
| **TEN VAD / TEN Framework** | `10 ms` micro-hop VAD & graph runtime | **Apache-2.0 + non-OSI riders** | **Anti-compete & edge clauses**: restricts Agora competition & device distribution; legal review required |
| **NVIDIA PersonaPlex-7B** | Zero-shot voice/role dual-stream model | `MIT` / **NVIDIA Open Model License** | **Commercially friendly** (retains Moshi/Mimi CC-BY-4.0 notice) |
| **NVIDIA NemotronLabs VoiceChat (11B)** | Parallel tool-channel duplex (`2609.21967`) | Open code / **`OpenMDW License Agreement v1.1`** | **Research-oriented open weights**: distinct from PersonaPlex's license; legal review before launch |
| **MiniCPM-o 4.5 (9B)** | `<12 GiB` edge `1 Hz` A/V duplex | `Apache-2.0` / `Apache-2.0` | **Commercially friendly**; suited for private edge A/V assistants |

Finally, the table below condenses one-sentence falsifiable failure boundaries and remedies across all six mechanisms in this chapter:

| Mechanism | Operating Premise | One-Sentence Falsifiable Failure Boundary | Engineering Remedy / Alternative |
|---|---|---|---|
| **Fixed acoustic VAD hangover** | Clean single-speaker dictation or commands | Whenever clause-final and mid-utterance pauses overlap in `300–650 ms`, no fixed cutoff keeps false cutoffs `<15%` and latency `<300 ms` | Layer audio-native EOT (Smart-Turn v3) or adaptive semantic-prosodic windowing (Eq. (9-7)) |
| **2-state `LISTEN/SPEAK` FSM** | Half-duplex commands without backchannels | User `200–400 ms` affirmations ("mm-hmm/yeah") trigger `100%` false-halt dead air, while mid-turn pauses trigger cut-ins | Upgrade to Lu et al.'s 5-state FSM adding `WAIT` and `DUAL` (Eqs. (9-3)–(9-4)) |
| **Speakerphone barge-in without AEC** | Headphones or acoustically isolated audio | Speaker leakage above `-15 dB` traps raw VAD in continuous self-interruption loops during echo-only playback | Cascade `AEC3 / NLMS` ([Chapter 10 §10.3.3](10_voice-agent-engineering.md#sec-10-3-3) Eq. (10-12)) at client hardware boundary before NS / BVC |
| **Untruncated faster-than-real-time TTS** | `RTF >= 1.0` frame-synchronous synthesis | At `RTF = 0.15` synthesizing `8 s` ahead, a `2 s` barge-in leaves `>70%` phantom text, inducing false "as I just said" replies | Invoke `conversation.item.truncate` ([Chapter 10 §10.3.2](10_voice-agent-engineering.md#sec-10-3-2)) or neural Self-Listening (Eq. (9-8)) |
| **FIFO sliding-window dual-stream LM** | Short sessions with total frames $< W$ | Once turns pass window cap $W$, prompt attention collapses to zero and speaker voice/persona drift away | Apply PersonaPlex permanent KV pinning (Eq. (9-15)) + `440 Hz` prefill sentinel |
| **In-band tool calling on native S2S** | Pure chitchat or zero external API calls | Running `>1 s` API queries inline inside clock-locked audio exposes `>1.5 s` dead air or breaks acoustic cadence | Use DuplexSLA 3-channel (Eq. (9-9)), VoiceChat parallel channels (Eq. (9-21)), or Chapter 10 dual-brain split |

<a name="sec-9-5-3"></a>

### 9.5.3 18 Zero-GPU Exercises (E09-01 – E09-18)

All 18 exercises run deterministically in pure NumPy with zero GPU dependencies. Kernels live in [`duplex_state_machine.py`](../codes/chapters/ch09/core/duplex_state_machine.py) and [`vad_eot_hangover.py`](../codes/chapters/ch09/core/vad_eot_hangover.py), the unified driver is [`chapter09_experiments.py`](../codes/chapters/ch09/chapter09_experiments.py), and all 10 stereo demos are synthesized by [`generate_ch09_audio.py`](../codes/chapters/ch09/examples/generate_ch09_audio.py). Verify every numerical output and WAV file in `<0.5 s` from repository root:

```bash
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments
.venv/bin/python -m codes.chapters.ch09.examples.generate_ch09_audio --check
```

The 18 exercises follow a progressive four-tier roadmap from pencil-and-paper intuition to frontier simulations. Every item provides a self-contained problem statement paired with spoiler-free collapsible hints and worked solutions—try solving or running the script before expanding:

| Four-Tier Learning Roadmap | Exercise IDs | Focus & Core Training Objective |
|---|---|---|
| **Tier 1 · Warm-Up Intuition** | `E09-01`, `E09-02`, `E09-04`, `E09-09` | Build order-of-magnitude intuition for 200 ms TRP cadence, VAD hangover tax, eager prefill, and L0–L2 latency floors |
| **Tier 2 · Core Derivations & Gating** | `E09-03`, `E09-05`, `E09-06`, `E09-08` | Master adaptive EOT, 5-state FSM counters, 4-class overlap Eq. (9-5), and phantom-context rollback |
| **Tier 3 · Architectures & Zero-GPU Labs** | `E09-07`, `E09-10`, `E09-13`–`E09-16` | Audit NLMS AEC, Moshi chain rule, MiniCPM-o TDM, SyncLLM RTT bounds, VoiceChat fillers, and FDB Pareto frontier |
| **Tier 4 ★ · Frontier Theory & Compliance** | `E09-11`, `E09-12`, `E09-17`, `E09-18` | Dive deep into PersonaPlex KV pinning & `440 Hz` sentinel, 4-state CTMC matrix exponentials, VAP 256-state projection, and license audits |

<a id="e09-01"></a>

#### E09-01: `[Warm-Up · Hand + Zero-GPU Lab]` Human TRP Gap Distribution & Levinson's Cognitive Paradox

Run `simulate_human_trp_gap_stats` across $N = 2{,}000$ simulated cross-linguistic turn gaps (seed `901`, `25 ms` bins) to report mode, median, negative-offset overlap share, and share within $[0, 400]\ \mathrm{ms}$. Then apply Eqs. (9-1)–(9-2) by hand: given planning time $T_{\mathrm{plan}} = 600.0\ \mathrm{ms}$ ($T_{\mathrm{init}} = 0$) and modal gap $\Delta_{\mathrm{TRP}} = 200.0\ \mathrm{ms}$, how early must a listener start anticipatory planning?

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

Anchor the speaker's stop at $t = 0$: you must start speaking at $t = +200\ \mathrm{ms}$, yet internal planning takes `600 ms`—counting backward lands squarely at $t < 0$ while the other person is still talking.

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

1. **Distribution statistics (zero-GPU simulation)**: Across $2{,}000$ turns, the mode sits at $212.5\ \mathrm{ms}$ and the median at $190.5\ \mathrm{ms}$; $77.0\%$ ($0.7700$) of transitions fall within $[0, 400]\ \mathrm{ms}$, and $12.95\%$ ($0.1295$) occur as brief negative-offset overlaps.
2. **Anticipatory lead time (Eq. (9-2))**:

$$
T_{\mathrm{lead}} = T_{\mathrm{plan}} - \Delta_{\mathrm{TRP}} = 600.0 - 200.0 = 400.0\ \mathrm{ms}, \qquad
\frac{T_{\mathrm{lead}}}{T_{\mathrm{plan}}} = \frac{400.0}{600.0} \approx 0.6667.
$$

3. **Takeaway & common pitfall**: Fully $66.67\%$ of planning overlaps incoming speech. A common mistake is equating fast voice agents solely with faster LLM token speed while ignoring that passive silence waiting converts `400 ms` of parallel prep into dead air. **Quick check**: if $T_{\mathrm{plan}}$ rises to `800 ms`, keeping a `200 ms` gap pushes the required lead share to `75%`.

</details>

<a id="e09-02"></a>

#### E09-02: `[Warm-Up · Hand + Zero-GPU Lab]` Acoustic VAD Schmitt Hysteresis & the Hangover Latency Tax

A `61`-frame probability trace (hop $H_{\mathrm{ms}} = 20\ \mathrm{ms}$) contains speech, an $80\ \mathrm{ms}$ (`4`-frame) plosive closure, resumed speech, a $240\ \mathrm{ms}$ (`12`-frame) hesitation, closing speech, and $300\ \mathrm{ms}$ final silence.

Run `vad_hysteresis_hangover` (high threshold `0.65`, low threshold `0.35`, onset `2` frames) across $N_{\mathrm{hang}} \in \{1, 5, 13\}$ frames, reporting detected endpoint counts and the Eq. (9-6) hangover latency tax.

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

To bridge a silent gap of length $D$, $N_{\mathrm{hang}}$ must be **strictly greater** than the gap's frame count $D / H_{\mathrm{ms}}$—matching it exactly lets the countdown hit `0` on the final silent frame and misfire.

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

1. **Latency tax by hand (Eq. (9-6))**: $\Delta_{\mathrm{hang}} = N_{\mathrm{hang}} \cdot H_{\mathrm{ms}}$ yields $1 \times 20 = 20.0\ \mathrm{ms}$, $5 \times 20 = 100.0\ \mathrm{ms}$, and $13 \times 20 = 260.0\ \mathrm{ms}$.
2. **Endpoint segmentation audit**: The plosive spans `4` frames and the hesitation spans `12` frames, so $N_{\mathrm{hang}} = 5 > 4$ survives the plosive yet breaks on hesitation; only $N_{\mathrm{hang}} = 13 > 12$ preserves one intact turn.

| Hangover $N_{\mathrm{hang}}$ | Hangover Tax $\Delta_{\mathrm{hang}}$ | Detected Endpoints | Segmentation Diagnosis |
|---|---|---|---|
| $1$ frame | $20.0\ \mathrm{ms}$ | $3$ | Breaks on both the $80\ \mathrm{ms}$ plosive and $240\ \mathrm{ms}$ pause |
| $5$ frames | $100.0\ \mathrm{ms}$ | $2$ | Bridges the $80\ \mathrm{ms}$ plosive, still splits on the $240\ \mathrm{ms}$ pause |
| $13$ frames | $260.0\ \mathrm{ms}$ | $1$ | Preserves the full turn, charging every clean utterance a `260.0 ms` tax |

3. **Common pitfall**: Assuming $N_{\mathrm{hang}} = 12$ bridges a 12-frame pause—frame 12 decrements $h_t$ to `0` and closes the turn prematurely. Requiring `13` frames already exceeds the `200 ms` human cadence on hangover tax alone.

</details>

<a id="e09-03"></a>

#### E09-03: `[Core · Hand + Zero-GPU Lab]` Fixed Acoustic Silence Timer vs. Adaptive Semantic/Prosodic EOT

Using Eq. (9-7) with $\tau_{\min} = 180\ \mathrm{ms}$, $\tau_{\max} = 1{,}200\ \mathrm{ms}$, $\gamma = 1.5$, and $p_{\mathrm{eot}} = 0.65 p_{\mathrm{sem}} + 0.35 p_{\mathrm{pros}}$:

1. **Hand calculation**: Compute adaptive timeouts and trigger decisions for a complete question ($p_{\mathrm{sem}} = 0.90,\ p_{\mathrm{pros}} = 0.85$, silence `320 ms`) and a hesitation ($p_{\mathrm{sem}} = 0.15,\ p_{\mathrm{pros}} = 0.20$, silence `420 ms`).
2. **Zero-GPU lab**: On `evaluate_vad_vs_eot_roc` ($N = 400$ overlapping pauses, seed `903`), compare a fixed `400 ms` timer against adaptive EOT on ROC AUC, false-cutoff rate, and mean wait on true completions.

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

Compute $p_{\mathrm{eot}}$ via the `0.65 / 0.35` blend first, evaluate $(1 - p_{\mathrm{eot}})^{1.5} = (1 - p_{\mathrm{eot}})\sqrt{1 - p_{\mathrm{eot}}}$, and compare $d_{\mathrm{sil}}$ against $\tau_{\mathrm{end}}$. Check the boundary $p_{\mathrm{eot}} = 1 \implies \tau_{\min}$ so you never invert the power term.

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

1. **Complete question**: $p_{\mathrm{eot}} = 0.65(0.90) + 0.35(0.85) = 0.8825$; $1 - p_{\mathrm{eot}} = 0.1175$; $\tau_{\mathrm{end}} = 180 + 1{,}020 \times (0.1175)^{1.5} = 180 + 41.08 = \mathbf{221.08\ \mathrm{ms}}$. Since $320 \ge 221.08\ \mathrm{ms}$, the turn commits decisively.
2. **Mid-turn hesitation**: $p_{\mathrm{eot}} = 0.65(0.15) + 0.35(0.20) = 0.1675$; $1 - p_{\mathrm{eot}} = 0.8325$; $\tau_{\mathrm{end}} = 180 + 1{,}020 \times (0.8325)^{1.5} = 180 + 774.78 = \mathbf{954.78\ \mathrm{ms}}$. Since $420 < 954.78\ \mathrm{ms}$, the system holds quietly.
3. **400-sample benchmark**: The fixed `400 ms` acoustic timer manages only **AUC `0.5895`**, `59.5%` false cutoffs, and `400.0 ms` mean completion wait. Adaptive semantic EOT lifts **AUC to `0.9918`** (`+0.4023`), cuts false cutoffs to **`3.0%`**, and lowers mean completion wait to **`269.69 ms`**.
4. **Common pitfall**: Writing $p_{\mathrm{eot}}^{\gamma}$ instead of $(1 - p_{\mathrm{eot}})^{\gamma}$ in Eq. (9-7) makes the system wait longest on completed sentences.

</details>

<a id="e09-04"></a>

#### E09-04: `[Warm-Up · Hand Calculation]` Deepgram Flux Speculative Prefill Savings & Cancel Ledger

An eager EOT detector fires $\Delta_{\mathrm{eager}} = 180.0\ \mathrm{ms}$ ahead of final confirmation to pre-launch an LLM with $T_{\mathrm{TTFT}} = 200.0\ \mathrm{ms}$. Each false alarm discards $12$ speculative tokens compared to a $60$-token normal turn.

Using [Chapter 10 §10.2.3 Eq. (10-6)](10_voice-agent-engineering.md#sec-10-2-3)—taking $\mathbb{E}[\Delta T_{\mathrm{save}}] = p_{\mathrm{hit}}\min(\Delta_{\mathrm{eager}}, T_{\mathrm{TTFT}})$ and compute waste $(1 - p_{\mathrm{hit}})\cdot (N_{\mathrm{spec}}/N_{\mathrm{turn}})$—audit hit rates $p_{\mathrm{hit}} = 0.78$ and $p_{\mathrm{hit}} = 0.50$.

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

Why cap per-hit savings at $\min(\Delta_{\mathrm{eager}}, T_{\mathrm{TTFT}})$? Starting early can hide at most the full LLM first-token delay $T_{\mathrm{TTFT}}$—never more.

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

1. **Per-hit cap and miss cost**: Hidden latency per hit is $\min(180.0, 200.0) = 180.0\ \mathrm{ms}$; per-miss token discard ratio is $r_{\mathrm{spec}} = 12 / 60 = 20.0\%$.
2. **Two hit-rate regimes**:
   - At $p_{\mathrm{hit}} = 0.78$: expected latency saved is $0.78 \times 180.0 = \mathbf{140.4\ \mathrm{ms}}$, at $(1 - 0.78) \times 20.0\% = \mathbf{4.4\%}$ wasted compute.
   - At $p_{\mathrm{hit}} = 0.50$: expected latency saved is $0.50 \times 180.0 = \mathbf{90.0\ \mathrm{ms}}$, at $(1 - 0.50) \times 20.0\% = \mathbf{10.0\%}$ wasted compute.
3. **Takeaway & pitfall**: Spending under `5%` extra text tokens buys over `140 ms` of perceived speed. Never omit the $\min(\cdot)$ clamp when $\Delta_{\mathrm{eager}} > T_{\mathrm{TTFT}}$.

</details>

<a id="e09-05"></a>

#### E09-05: `[Core · Hand + Zero-GPU Lab]` Lu et al. Five-State Full-Duplex FSM vs. Naive Two-State VAD

Run `run_duplex_fsm_trace` over a 22-tick (`t = 0..21`, `80 ms`/tick) dialogue containing a `320 ms` hesitation ($p_{\mathrm{eot}} = 0.20$), a clean turn handoff ($p_{\mathrm{eot}} = 0.88$), a `240 ms` soft backchannel ($p_{\mathrm{int}} = 0.18$), and a firm barge-in ($p_{\mathrm{int}} = 0.85$, $K_{\mathrm{int}} = 2$). Compare the 5-state FSM (Eqs. (9-3)–(9-4)) against a naive 2-state VAD on visited states and error counts.

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

Cover the counter table in `§9.1.3` Step 2 and step through `t = 0..21` yourself: watch $c^{\mathrm{wait}}$ count during hesitation while $c^{\mathrm{ov}}$ and $c^{\mathrm{int}}$ diverge between backchannel and barge-in.

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

1. **Five-state FSM trace**: Visits all five states (`IDLE`, `LISTEN`, `WAIT`, `SPEAK`, `DUAL`) with zero errors:
   - Hesitation ($t \in [5, 8]$): $c^{\mathrm{wait}}$ climbs to $4 < K_{\mathrm{wait}} = 8$, holding `WAIT` with **`0` premature cut-ins**.
   - Soft backchannel ($t \in [14, 16]$): $c^{\mathrm{ov}}$ reaches $3 \le K_{\mathrm{bc}} = 6$ with $c^{\mathrm{int}} = 0$, gliding through `DUAL` for **`1` unbroken backchannel resumption**.
   - Firm barge-in ($t \in [19, 21]$): at $t = 20$, $c^{\mathrm{int}} = 2 \ge K_{\mathrm{int}}$, executing **`1` clean floor yield and rollback**.
2. **Naive 2-state VAD failures**: Missing `WAIT` triggers **`2` premature cut-in frames** during hesitation; missing `DUAL` causes **`1` false playback halt** on the soft backchannel.
3. **Parameter check**: Lowering `bargein_confirm_frames` from `2` to `1` in `DuplexFSMConfig` shaves `80 ms` off stop time, but lets single-frame clicks or coughs halt playback falsely.

</details>

<a id="e09-06"></a>

#### E09-06: `[Core · Hand Calculation]` Four-Class Acoustic-Semantic Overlap Discrimination

Apply Eq. (9-5) $S_{\mathrm{barge}} = 0.40 f_{\mathrm{dur}}(D_{\mathrm{ov}}) + 0.25 f_{\mathrm{slope}}(g_{\mathrm{onset}}) + 0.35(1 - p_{\mathrm{lex\text{-}bc}})$, where $f_{\mathrm{dur}}(D) = \mathrm{clip}((D - 250)/350, 0, 1)$ and $f_{\mathrm{slope}}(g) = \mathrm{clip}((g - 6)/14, 0, 1)$.

Pre-gates flag harmonicity $< 0.35$ as ambient transient (`0.05`) and near-field SNR $< 3.0\ \mathrm{dB}$ as side-talk (`0.15`); barge-in cutoff is `0.55`. Score and classify four overlap events:

1. Gentle backchannel: $D_{\mathrm{ov}} = 280\ \mathrm{ms}$, $g_{\mathrm{onset}} = 7.0\ \mathrm{dB}/100\ \mathrm{ms}$, $p_{\mathrm{lex\text{-}bc}} = 0.92$, $\mathrm{SNR} = 14.0\ \mathrm{dB}$, $\eta_{\mathrm{harm}} = 0.80$.
2. Strong barge-in: $D_{\mathrm{ov}} = 520\ \mathrm{ms}$, $g_{\mathrm{onset}} = 18.0\ \mathrm{dB}/100\ \mathrm{ms}$, $p_{\mathrm{lex\text{-}bc}} = 0.05$, $\mathrm{SNR} = 16.0\ \mathrm{dB}$, $\eta_{\mathrm{harm}} = 0.82$.
3. Far-field side-talk: $D_{\mathrm{ov}} = 900\ \mathrm{ms}$, $\mathrm{SNR} = 1.2\ \mathrm{dB}$, $\eta_{\mathrm{harm}} = 0.72$.
4. Cough transient: $D_{\mathrm{ov}} = 190\ \mathrm{ms}$, $g_{\mathrm{onset}} = 22.0\ \mathrm{dB}/100\ \mathrm{ms}$, $\mathrm{SNR} = 15.0\ \mathrm{dB}$, $\eta_{\mathrm{harm}} = 0.18$.

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

Check both hard physical gates first (harmonicity $\to$ SNR) before touching Eq. (9-5); blocked events return their conservative gate score immediately without computing the weighted sum.

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

1. **Event 1 (Gentle backchannel)**: Passes gates; $f_{\mathrm{dur}} = 30/350 = 0.085714$, $f_{\mathrm{slope}} = 1/14 = 0.071429$, $1 - 0.92 = 0.08 \implies S_{\mathrm{barge}} = 0.40(0.085714) + 0.25(0.071429) + 0.35(0.08) = \mathbf{0.0801} < 0.55$.
2. **Event 2 (Strong barge-in)**: Passes gates; $f_{\mathrm{dur}} = 270/350 = 0.771429$, $f_{\mathrm{slope}} = 12/14 = 0.857143$, $1 - 0.05 = 0.95 \implies S_{\mathrm{barge}} = 0.40(0.771429) + 0.25(0.857143) + 0.35(0.95) = \mathbf{0.8554} \ge 0.55$.
3. **Events 3 & 4 (Pre-gate intercepts)**: Event 3 fails SNR (`1.2 < 3.0 dB` $\to$ `0.15`); Event 4 fails harmonicity (`0.18 < 0.35` $\to$ `0.05`).

| Overlap Event | Gate & Barge-In Score $S_{\mathrm{barge}}$ | Predicted Class | System Decision |
|---|---|---|---|
| Gentle backchannel | Passes gates; score $0.0801 < 0.55$ | Backchannel | Continue dual speech |
| Strong barge-in | Passes gates; score $0.8554 \ge 0.55$ | Barge-in | Yield and roll back |
| Far-field side-talk | SNR $1.2 < 3.0\ \mathrm{dB}$; score $0.15$ | Side-talk | Ignore and continue |
| Cough transient | Harmonicity $0.18 < 0.35$; score $0.05$ | Ambient transient | Ignore and continue |

4. **Common pitfall**: Plugging the cough's steep `22.0` onset slope straight into Eq. (9-5) inflates its score falsely—harmonicity pre-gating blocks non-speech impulses cheaply.

</details>

<a id="e09-07"></a>

#### E09-07: `[Lab · Zero-GPU Simulation]` Speaker-Echo Self-Interruption Loop & NLMS AEC Rescue

Run `simulate_echo_self_interruption` on a `16 kHz`, `1.60 s` multipath room model ([Chapter 10 §10.3.3](10_voice-agent-engineering.md#sec-10-3-3), seed `907`): direct echo lag `18` samples at gain `0.42` plus two late reflections, far-end playback across `[0.05, 1.55] s`, and near-end user barge-in starting at `1.05 s`.

Cascade a 48-tap NLMS canceller with Geigel + near-end energy DTD weight freeze ($\mu = 0.60,\ \epsilon = 10^{-4}$, [Chapter 10 §10.3.3](10_voice-agent-engineering.md#sec-10-3-3) Eq. `(10-12)`), comparing echo-only (`[0.35, 1.00] s`) false self-interruptions, ERLE in dB, and detected near-end barge-in frames (`20 ms` hop, VAD cutoff `0.60`).

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

During echo-only playback, AEC should erase far-end leakage (high ERLE); once user speech enters at `1.05 s`, DTD must freeze filter weights immediately so NLMS does not treat near-end speech as an error to cancel.

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

1. **No-AEC baseline**: Loudspeaker leakage trips the VAD across **`32` false self-interruption frames** in `[0.35, 1.00] s`, trapping the agent in a continuous stutter loop.
2. **DTD-NLMS AEC rescue**: The 48-tap filter tracks the 18-sample direct path and reflections, reaching **`27.76 dB` ERLE** in the steady echo-only window. False self-interruption frames drop from `32` to exact **`0`**, while real user barge-in stays intact with **`15` detected frames** across `[1.09, 1.42] s`.
3. **Takeaway**: Hardware-boundary AEC is mandatory on speakerphones—listen to `ch09_08` vs. `ch09_09` to hear `~30 dB` ERLE directly.

</details>

<a id="e09-08"></a>

#### E09-08: `[Core · Hand Calculation]` Faster-Than-Real-Time Phantom Context & Heard-Prefix Rollback

A streaming TTS ($\mathrm{RTF} = 0.15$) synthesizes an `18`-word, $8{,}000.0\ \mathrm{ms}$ flight notice: the first `5` words (`"Your flight to Chicago departs"`) end at $1{,}980\ \mathrm{ms}$, and word `6` centers at $2{,}090\ \mathrm{ms}$. The caller barges in at $2{,}000.0\ \mathrm{ms}$ with an $80.0\ \mathrm{ms}$ buffer flush delay. Using word-midpoint $\le t_{\mathrm{end}}$ as the heard criterion, compute synthesis wall time, cutoff $t_{\mathrm{end}}$, heard words, pruned phantom words, and prevented context corruption.

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

Keep the two clocks separate: **synthesis wall clock** $T_{\mathrm{wall}} = T_{\mathrm{audio}} \times \mathrm{RTF}$ tells when generation finishes, whereas **playback clock** $t_{\mathrm{end}} = t_{\mathrm{barge}} + t_{\mathrm{flush}}$ tells which words actually reached the caller's ears.

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

1. **Synthesis wall clock**: $T_{\mathrm{wall}} = 8{,}000.0 \times 0.15 = \mathbf{1{,}200.0\ \mathrm{ms}}$—completing `800 ms` before the user even interrupts.
2. **Played audio cutoff**: Adding flush delay gives $t_{\mathrm{end}} = 2{,}000.0 + 80.0 = \mathbf{2{,}080.0\ \mathrm{ms}}$.
3. **Word audit & prevented corruption**: Words `1–5` finish by `1,980 ms ≤ 2,080 ms` and stay; word `6` centers at `2,090 > 2,080 ms`, so all `18 - 5 = 13` remaining words are unheard phantom text. Rolling back at $t_{\mathrm{end}}$ ([Chapter 10 §10.3.2](10_voice-agent-engineering.md#sec-10-3-2) Eq. `(10-10)`; neural counterpart Eq. (9-8)) prevents $13 / 18 = \mathbf{72.22\%}$ context corruption.
4. **Common pitfall**: Never estimate unplayed phantom share from `RTF`! Once $t_{\mathrm{end}} \ge T_{\mathrm{wall}}$, unplayed share depends solely on interruption timing $(T_{\mathrm{audio}} - t_{\mathrm{end}}) / T_{\mathrm{audio}}$.

</details>

<a id="e09-09"></a>

#### E09-09: `[Warm-Up · Hand Calculation]` L0–L3 Full-Duplex Architectural Latency-Floor Ledger

Compare end-to-end voice-to-voice (V2V) response latency across four architectures:

1. Typical L0 cascade: capture $20 +$ uplink $35 +$ hangover $180 +$ ASR $140 +$ LLM $180 +$ chunking $60 +$ TTS $120 +$ playback $50\ \mathrm{ms}$.
2. Speculative L0 cascade: $20 + 25 + 90 + 60 + 95 + 30 + 65 + 40\ \mathrm{ms}$.
3. L1 frozen-LLM chunk sidecar: $80 + 120 + 110 + 60\ \mathrm{ms}$.
4. L2 lockstep dual-stream Moshi: $f_r = 12.5\ \mathrm{Hz}$, $\Delta_a = 1$ (Eq. (9-14)), plus $40.0\ \mathrm{ms}$ compute/transport overhead.

Report every tier's total and L2's speedup over the typical L0 cascade.

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

Sum the first three directly; for Moshi, convert $f_r = 12.5\ \mathrm{Hz}$ to an `80 ms` frame period, evaluate $(1 + \Delta_a)/f_r$, and add `40 ms` system overhead.

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

1. **Per-tier totals**:
   - Typical L0 cascade: $20 + 35 + 180 + 140 + 180 + 60 + 120 + 50 = \mathbf{785.0\ \mathrm{ms}}$.
   - Speculative L0 cascade: $20 + 25 + 90 + 60 + 95 + 30 + 65 + 40 = \mathbf{425.0\ \mathrm{ms}}$.
   - L1 sidecar chunking: $80 + 120 + 110 + 60 = \mathbf{370.0\ \mathrm{ms}}$.
   - L2 Moshi: theoretical floor $(1 + 1)/12.5 = \mathbf{160.0\ \mathrm{ms}}$, plus `40.0 ms` overhead = **`200.0 ms`** measured.
2. **Speedup ratio**: $785.0 / 200.0 = \mathbf{3.925\times} \approx 3.93\times$.

| Architecture Tier | End-to-End Latency | Comparison vs. $200\ \mathrm{ms}$ Human Cadence |
|---|---|---|
| Typical L0 cascade | $785.0\ \mathrm{ms}$ | Sluggish ($\approx 4\times$ human rhythm) |
| Speculative L0 cascade | $425.0\ \mathrm{ms}$ | Usable, noticeable half-second lag |
| L1 sidecar chunking | $370.0\ \mathrm{ms}$ | Cuts module hops, preserves frozen LLM |
| L2 Moshi dual-stream | $160.0\ \mathrm{ms}$ floor / $200.0\ \mathrm{ms}$ live | Matches human turn rhythm ($3.925\times$ faster than L0) |

3. **Takeaway**: Native dual-stream models win almost `4×` by eliminating inter-module serialization and silence timeouts, not merely via faster single-GPU kernels.

</details>

<a id="e09-10"></a>

#### E09-10: `[Lab · Hand + Zero-GPU Simulation]` Moshi 12.5 Hz RQ-Transformer Delay & Chain-Rule Check

For Moshi ($f_r = 12.5\ \mathrm{Hz}$, $Q = 8$ codebooks per speaker, $V_q = 2{,}048$), use Eqs. (9-11)–(9-14) to: (1) compute algorithmic latency at $\Delta_a \in \{1, 2\}$; (2) compute per-stream audio bitrate and total concurrent streams; (3) run `moshi_rq_step_probabilities` (seed `910`) to verify that temporal text log-probability plus 8-codebook depth sum equals joint log-likelihood exactly.

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

Each codebook index carries $\log_2(2{,}048) = 11\ \mathrm{bits}$; when counting total streams, remember **8 user + 8 system + 1 Inner Monologue text stream**!

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

1. **Algorithmic latency (Eq. (9-14))**: Frame tick is $1{,}000 / 12.5 = 80.0\ \mathrm{ms}$; $\Delta_a = 1 \implies (1+1)\times 80.0 = \mathbf{160.0\ \mathrm{ms}}$; $\Delta_a = 2 \implies (1+2)\times 80.0 = \mathbf{240.0\ \mathrm{ms}}$.
2. **Bitrate & concurrent streams**: Single-stream bitrate is $12.5 \times 8 \times 11 = \mathbf{1{,}100\ \mathrm{bps}} = 1.1\ \mathrm{kbps}$; concurrent streams total $1 + 2 \times 8 = \mathbf{17}$.
3. **Zero-GPU chain-rule audit**: Temporal text log-probability (`-5.86064941`) plus 8-codebook depth sum (`-21.88616320`) equals joint log-likelihood (`-27.74681261`) with exact **`0.0`** residual.
4. **Common pitfall**: Forgetting the `80 ms` required to buffer the current Mimi input frame leads to miscomputing $\Delta_a = 1$ as `80 ms` instead of `160 ms`.

</details>

<a id="e09-11"></a>

#### E09-11: `[Challenge ★ · Zero-GPU Simulation]` PersonaPlex Permanent KV Pinning vs. FIFO Sliding Eviction

Run `personaplex_kv_pinning_attention` (window $W = 64$, prompt length $S_p = 16$, head dim `32`, seed `911`, advancing to tick `239`) to compare FIFO sliding eviction against PersonaPlex permanent KV pinning via Eqs. (9-15)–(9-17) at checkpoints $t \in \{24, 63, 80, 239\}$ on prompt attention mass $\alpha_{\mathrm{prompt}}(t)$ and persona cosine alignment.

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

Identify the overflow boundary $t = W - 1 = 63$: before that tick both caches hold identical slots, whereas past $t = 64$, FIFO pushes prompt slots `[0, 15]` off the cliff one by one.

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

1. **Four-checkpoint audit**:

| Checkpoint Step $t$ | FIFO Prompt Mass | Pinned Prompt Mass | FIFO Persona Cosine | Pinned Persona Cosine |
|---|---|---|---|---|
| $24$ (in-window) | $0.718616$ | $0.718616$ | $0.978935$ | $0.978935$ |
| $63$ (boundary) | $0.302610$ | $0.302610$ | $0.870378$ | $0.870378$ |
| $80$ (post-window) | $0.000000$ | $0.323659$ | $-0.121553$ | $0.865233$ |
| $239$ (long call) | $0.000000$ | $0.271385$ | $0.014141$ | $0.877110$ |

2. **Takeaway & quick check**: Past window overflow, $\mathcal{I}_t^{\mathrm{FIFO}} \cap [0, 15] = \varnothing$ zeroes prompt attention and collapses cosine similarity into noise; reserving `16` sink slots keeps long-call persona consistency firmly **`> 0.86`** (`0.865233` at $t=80$, `0.877110` at $t=239$). **Quick check**: expanding $S_p$ to `56` (near $W = 64$) keeps timbre locked, yet shrinks live conversation history to just `8` slots so recent order details vanish immediately.

</details>

<a id="e09-12"></a>

#### E09-12: `[Challenge ★ · Zero-GPU Simulation]` PersonaPlex 440 Hz Pure-Sine Sentinel Spectral Separation

Run `personaplex_440hz_sentinel_separation` (`16 kHz`, `0.32 s`, seed `912`) comparing three prefill user-channel signals: a `440 Hz` pure sine sentinel, `-50 dBFS` room silence, and `130 Hz` broadband formant speech. Evaluate $\pm 20\ \mathrm{Hz}$ concentration $C_{440}$ and Wiener spectral flatness $\mathrm{SF}$ (Eq. (9-18)), plus calibrated premature-speech probability.

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

Recall AM–GM: flat broadband noise has geometric mean close to arithmetic mean (higher $\mathrm{SF}$), whereas a single-bin sine spike collapses the geometric mean to `0` ($\mathrm{SF} \to 0$ and $C_{440} \to 1$).

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

1. **Spectral metrics & prefill gating**:

| User-Channel Input | $440\ \mathrm{Hz}$ Concentration $C_{440}$ | Spectral Flatness $\mathrm{SF}$ | Prefill Premature-Speak Prob. |
|---|---|---|---|
| $440\ \mathrm{Hz}$ pure sine | $0.999999$ | $0.000000$ | $0.000611$ |
| Quiet room silence | $0.003730$ | $0.574560$ | $0.845765$ |
| Broadband formant speech | $0.000272$ | $0.033996$ | — |

2. **Common pitfall**: Assuming "zeros/silence is the safest prefill filler"—duplex training teaches the model that user silence invites speaking (`0.845765` cut-in probability), whereas the out-of-distribution `440 Hz` tone slashes premature speech over `1,000×` to `0.000611`.

</details>

<a id="e09-13"></a>

#### E09-13: `[Core · Hand Calculation]` MiniCPM-o 4.5 Omni-Flow 1 Hz Active TDM Token & KV Budget

Audit MiniCPM-o 4.5's `1 Hz` TDM budget (Eq. (9-19)): each `1.0 s` perception slice carries `64` vision tokens, `10` audio tokens, `2` delimiters, and `1` gate token; `SPEAK` slices add `5` backbone text tokens and hand off `25 Hz` FSQ tokens to decoupled CosyVoice2. Compute total backbone KV tokens and FSQ tokens across the 6-second sequence `[LISTEN, LISTEN, SPEAK, SPEAK, LISTEN, SPEAK]`, plus 1-minute KV growth at `50%` speaking duty cycle.

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

Compute backbone KV tokens per `LISTEN` slice and per `SPEAK` slice first; remember that the decoupled speech head's `25` FSQ tokens **never enter Qwen3-8B's backbone KV cache**!

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

1. **Per-slice backbone KV**: Fixed perception costs $64 + 10 + 2 = 76$ tokens. A `LISTEN` slice writes $76 + 1 = \mathbf{77}$ tokens; a `SPEAK` slice writes $76 + 1 + 5 = \mathbf{82}$ tokens while driving `25` decoupled FSQ tokens.
2. **6-second trace & per-minute growth**: Across `3` `LISTEN` and `3` `SPEAK` slices, backbone KV totals $3 \times 77 + 3 \times 82 = \mathbf{477}$ tokens and CosyVoice2 emits $3 \times 25 = \mathbf{75}$ FSQ tokens. At `50%` speaking duty cycle (`79.5` KV tokens/s), 1-minute growth is $79.5 \times 60 = \mathbf{4{,}770.0}$ tokens/min.
3. **Common pitfall**: Counting the `25` decoupled FSQ tokens inside Qwen3-8B's KV inflates 1-minute growth by `750` tokens—offloading acoustic synthesis is what keeps the 9B stack inside `<12 GiB` RAM.

</details>

<a id="e09-14"></a>

#### E09-14: `[Core · Hand Calculation]` SyncLLM Synchronous Chunk Lookahead & WAN RTT Bound

For SyncLLM with chunk duration $T_c = 200.0\ \mathrm{ms}$ and server inference $T_{\mathrm{infer}} = 45.0\ \mathrm{ms}$, evaluate Eq. (9-20) $\mathrm{RTT}_{\max} = 2(L_a T_c - T_{\mathrm{infer}})$ across RTTs $\{40, 160, 310, 420\}\ \mathrm{ms}$ for $L_a \in \{1, 2\}$, reporting max stall-free RTT and playback underrun at `420 ms` RTT.

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

One-way transit is $\mathrm{RTT}/2$, not full RTT! Whenever $\mathrm{RTT}/2 + T_{\mathrm{infer}} > L_a T_c$, the excess equals the exact playback underrun stall.

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

1. **$L_a = 1$ (`200.0 ms` buffer)**: $\mathrm{RTT}_{\max} = 2(200.0 - 45.0) = \mathbf{310.0\ \mathrm{ms}}$. At `420.0 ms` RTT, arrival takes $420.0/2 + 45.0 = 255.0\ \mathrm{ms}$, creating a $255.0 - 200.0 = \mathbf{55.0\ \mathrm{ms}}$ underrun stall.
2. **$L_a = 2$ (`400.0 ms` buffer)**: $\mathrm{RTT}_{\max} = 2(400.0 - 45.0) = \mathbf{710.0\ \mathrm{ms}}$; at `420 ms` RTT, $255.0 < 400.0\ \mathrm{ms}$ gives **`0.0 ms`** underrun.
3. **Common pitfall**: Comparing full `RTT` instead of `RTT / 2` against $L_a T_c - T_{\mathrm{infer}}$ underestimates the stall-free ceiling by half.

</details>

<a id="e09-15"></a>

#### E09-15: `[Core · Hand + Zero-GPU Lab]` Freeze-Omni L1 Sidecar Isolation & VoiceChat Parallel Tool Channel

Evaluate two production mechanisms via `freeze_omni_l1_gate` and `voicechat_parallel_tool_timeline`:

1. **Zero-GPU lab**: Feed three 4D chunk hidden states (user speaking, turn ended, user barge-in) into Freeze-Omni's L1 sidecar head, verifying predicted labels and the frozen LLM backbone's gradient norm.
2. **Hand calculation**: During a $T_{\mathrm{tool}} = 1{,}400.0\ \mathrm{ms}$ API query ($T_{\mathrm{TTFP}} = 180.0\ \mathrm{ms}$), compare blocking serial dead air against NemotronLabs VoiceChat speaking a $T_{\mathrm{hold}} = 1{,}100.0\ \mathrm{ms}$ parallel holding phrase (Eq. (9-21)).

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

Because filler speech and tool execution run in parallel, exposed silence equals only $T_{\mathrm{TTFP}}$ plus any leftover tool tail $\max(0, T_{\mathrm{tool}} - T_{\mathrm{hold}})$.

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

1. **Freeze-Omni L1 sidecar**: Predicts `CONTINUE_LISTEN`, `START_SPEAK`, and `STOP_SPEAK_BARGEIN` cleanly while keeping the frozen LLM backbone gradient norm strictly **`0.0`**, preventing text-reasoning decay.
2. **VoiceChat parallel tool dead air**:
   - Serial blocking: $1{,}400.0 + 180.0 = \mathbf{1{,}580.0\ \mathrm{ms}}$.
   - Parallel filler (Eq. (9-21)):

$$
\Delta_{\mathrm{dead\text{-}air}}^{\mathrm{parallel}} = 180.0 + \max(0,\; 1{,}400.0 - 1{,}100.0) = \mathbf{480.0\ \mathrm{ms}}.
$$

   - Net silence saved: $1{,}100.0\ \mathrm{ms}$, or $1{,}100.0 / 1{,}580.0 = \mathbf{69.62\%}$.
3. **Common pitfall**: Omitting $\max(0, \cdot)$ when $T_{\mathrm{hold}} > T_{\mathrm{tool}}$ (e.g., `1,600 ms`) yields bogus negative silence; silence floors at `180 ms` while excess filler delays reading out the ready tool answer.

</details>

<a id="e09-16"></a>

#### E09-16: `[Core · Hand + Zero-GPU Lab]` Full-Duplex-Bench Metric Audit & Pareto Frontier Extraction

Complete a two-part evaluation via `compute_fdb_metrics` and `jensen_shannon_divergence`:

1. Score a 10-trial toy set: `2/10` pause takeovers, `1/10` BC takeover, emitted vs. human BC histograms $P = (0.10, 0.35, 0.35, 0.15, 0.05)$ vs. $Q = (0.12, 0.38, 0.30, 0.14, 0.06)$, `9/10` smooth turns (`0.2022 s` mean), `10/10` interruptions (`0.37 s` mean), `9/10` v1.5 BC resumptions, and verify zero self-JSD.
2. Extract the 2D Pareto frontier minimizing both Pause TOR and Smooth Turn Latency across five models: Moshi-7B (`0.985, 0.265 s`), Freeze-Omni (`0.642, 0.953 s`), Gemini-Live-v1 (`0.255, 1.301 s`), PersonaPlex-7B (`0.584, 0.070 s`), and NemotronLabs-VoiceChat-11B (`0.153, 0.448 s`).

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

Model A **dominates** Model B when both metrics are lower-is-better and A is no worse on either axis while strictly smaller on at least one—cross dominated models off to reveal the Pareto frontier.

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

1. **Toy suite metrics**: $\mathrm{Pause\ TOR} = 0.20$, $\mathrm{BC\ TOR} = 0.10$, $\mathrm{BC\ JSD} = \mathbf{0.0029}$ (natural log; self-JSD exact `0.0`), $\mathrm{Smooth\ Turn\ TOR} = 0.90$ (`0.2022 s`), $\mathrm{Interruption\ TOR} = 1.00$ (`0.3700 s`), and v1.5 $\mathrm{BC\ Resumption} = 90.0\%$.
2. **Pairwise dominance audit**:
   - `PersonaPlex-7B` (`0.584, 0.070`) strictly beats `Moshi-7B` (`0.985, 0.265`) and `Freeze-Omni` (`0.642, 0.953`) $\to$ eliminates Moshi and Freeze-Omni.
   - `NemotronLabs-VoiceChat-11B` (`0.153, 0.448`) strictly beats `Freeze-Omni` and `Gemini-Live-v1` (`0.255, 1.301`) $\to$ eliminates Gemini Live v1.
   - Only **`PersonaPlex-7B`** and **`NemotronLabs-VoiceChat-11B`** remain non-dominated, forming the green Pareto frontier in Figure 49(a).
3. **Common pitfall**: Treating `Pause TOR` as higher-is-better mistakenly puts trigger-happy `Moshi-7B` (`0.985`) on the frontier!

</details>

<a id="e09-17"></a>

#### E09-17: `[Challenge ★ · Hand + Zero-GPU Simulation]` Four-State CTMC Turn-Taking Hazard Evolution

Given generator $\mathbf{Q}$ in Eq. (9-22) over states `0` silence, `1` user, `2` system, `3` overlap (exit rates $4.5, 2.0, 2.2, 5.0\ \mathrm{s}^{-1}$; silence-to-sys $3.0\ \mathrm{s}^{-1}$; overlap-to-user $2.8\ \mathrm{s}^{-1}$), start from $\mathbf{p}(0) = (1, 0, 0, 0)$. Compute sojourn times and competing-risk probabilities by hand, then run `ctmc_turn_hazard_evolution` to verify Eqs. (9-23)–(9-24) at $t \in \{0.20, 0.50, 2.00\}\ \mathrm{s}$, conservation error, and ODE residual.

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

Expected sojourn time is $1 / (-Q_{ii})$; first-jump competing-risk probability is outgoing rate divided by total exit rate; sanity-check direction at $t = 0.1\ \mathrm{s}$ via $\mathbf{p}(0)(\mathbf{I} + t\mathbf{Q})$.

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

1. **Hand-computed sojourns & competing risks**:
   - Expected sojourn times: $\mathbb{E}[T_0] = 1/4.5 = \mathbf{0.222222\ \mathrm{s}}$, $\mathbb{E}[T_1] = 1/2.0 = \mathbf{0.500000\ \mathrm{s}}$, $\mathbb{E}[T_2] = 1/2.2 = \mathbf{0.454545\ \mathrm{s}}$, $\mathbb{E}[T_3] = 1/5.0 = \mathbf{0.200000\ \mathrm{s}}$.
   - First-jump competing risks: silence-to-system $3.0 / 4.5 = \mathbf{0.666667}$; overlap-to-user barge-in $2.8 / 5.0 = \mathbf{0.560000}$.
2. **Matrix-exponential evolution (zero-GPU scaling-and-squaring)**:

| Horizon $t$ | Silence $(0,0)$ | User $(1,0)$ | System $(0,1)$ | Overlap $(1,1)$ |
|---|---|---|---|---|
| $0.20\ \mathrm{s}$ | $0.472378$ | $0.171111$ | $0.327806$ | $0.028706$ |
| $0.50\ \mathrm{s}$ | $0.273903$ | $0.241990$ | $0.414568$ | $0.069540$ |
| $2.00\ \mathrm{s}$ | $0.229548$ | $0.290836$ | $0.393325$ | $0.086290$ |

3. **Precision & common pitfall**: Max probability conservation error is $3.77\times 10^{-15}$ and centered-difference ODE residual is $8.04\times 10^{-10}$. Never exponentiate $\mathbf{Q}$ entrywise ($e^{t Q_{ij}}$)—only the matrix power series $\sum \frac{t^m}{m!}\mathbf{Q}^m$ preserves stochastic rows summing to `1`.

</details>

<a id="e09-18"></a>

#### E09-18: `[Challenge ★ · Zero-GPU Lab + Compliance Audit]` VAP 256-State Marginal Conservation & License Screening

Solve two complementary checks via `vap_projection_probabilities` and `§9.5.2`:

1. **Zero-GPU lab**: Over the 256-state future-`2.0 s` VAP space (`0.2, 0.4, 0.6, 0.8 s` bins, Eq. (9-25)), evaluate $P_{\mathrm{shift}}$, $P_{\mathrm{hold}}$, and total probability conservation for TRP logits ($1.1 S_{\mathrm{sys}} - 1.2 S_{\mathrm{usr}}$) vs. hold logits ($1.2 S_{\mathrm{usr}} - 1.1 S_{\mathrm{sys}}$).
2. **Compliance audit**: Screen six major components for OSI-clean, vendor-lock-free commercial deployment: Silero-VAD (MIT), TEN-VAD (anti-compete rider), LiveKit-Turn-Detector (platform-locked), Smart-Turn-v3 (BSD-2-Clause), PersonaPlex-7B (MIT + NVIDIA Open Model), and MiniCPM-o-4.5 (Apache-2.0).

<details>
<summary>💡 Intuition Hint & Common Pitfalls</summary>

The 256 joint states split exhaustively into system-dominant, user-dominant, and tie sets, so all three must sum to `1.0`; commercial screening requires clearing **both** anti-compete clauses and framework lock-in.

</details>

<details>
<summary>✅ Reference Answer (Click to Expand)</summary>

1. **VAP 256-state audit**: Exhaustive partitioning conserves probability to exact **`1.000000`**. Under TRP logits, $P_{\mathrm{shift}} = \mathbf{0.907412}$ and $P_{\mathrm{hold}} = 0.057039$ (ties `0.035549`); under mid-turn hold logits, values invert symmetrically to $P_{\mathrm{shift}} = 0.057039$ and $P_{\mathrm{hold}} = \mathbf{0.907412}$ (mirroring Figure 150(b)).
2. **Four-layer compliance screen**: Excluding `TEN-VAD` (non-OSI anti-compete rider) and `LiveKit-Turn-Detector` (single-platform lock-in) leaves four unrestricted commercial components: **`Silero-VAD`**, **`Smart-Turn-v3`**, **`PersonaPlex-7B`**, and **`MiniCPM-o-4.5`**.
3. **Common pitfall**: Trusting a repo's `Apache-2.0` badge without reading custom `LICENSE` riders or separate model-weight agreements often forces painful stack rewrites during pre-launch legal review.

</details>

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
