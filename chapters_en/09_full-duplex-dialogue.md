# Chapter 9: Full-Duplex Dialogue, Turn-Taking & Natural Interruption

🌐 [简体中文](../chapters/09_full-duplex-dialogue.md) ｜ **English**

> **Estimated Reading Time**: Core track **40 min** | With stereo dual-track listening & `toy07` hands-on lab **65 min**
>
> **Skip-to-Audio-Delta (for LLM Engineers)**: If you are used to "user hits Enter $\to$ model finishes generating $\to$ next turn" text chat, full-duplex spoken dialogue flips **4 counterintuitive system rules**:
> 1. **The `200 ms` Cognitive Paradox (§9.1)**: Humans take turns with a `~200 ms` gap even though speech planning takes `~600 ms`, meaning both sides must plan while the other is still talking.
> 2. **The Empty Feasible Set of Silence Timers (§9.2)**: Mid-sentence thinking pauses and finished turns look identical to an energy VAD; no fixed threshold balances low false cut-ins against low dead air—especially when accommodating `1–2 s` stuttering silent blocks.
> 3. **High-Dimensional Locker-Room Superposition (§9.3)**: Native dual-stream models add 17 audio and text embeddings into one vector, relying on near-orthogonal "lockers" in `4,096`-dimensional space to avoid crosstalk while slashing attention cost by `289×`.
> 4. **The Realization Gap (§9.5)**: Winning one isolated metric is nowhere near enough; live calls must hold pause restraint, backchannel continuity, crisp interruption yield, and semantic coherence all at once.

Treating spoken conversation as turn-based text chat wearing a voice wrapper is the root cause of walkie-talkie voice assistants. Chapters 0–8 built acoustic representations, single-stream speech understanding, and broadband generation. Opening Part III on Real-Time Dialogue & Voice Agent Systems—with zero reinforcement-learning equation prerequisites—this chapter confronts the hardest hurdle in live speech: **letting a model listen and speak simultaneously like a human on a phone call, executing turn handoffs, polite backchannels, and natural barge-ins on a `200 ms` beat**. The five-state machine built here directly anchors playback rollback in [Chapter 10](10_voice-agent-engineering.md) and later serves as the optimization target for [Chapter 13 §13.3.1 DuplexPO](13_audio-reinforcement-learning.md#sec-13-3-1).

> **Prerequisites & Tool Entry**: This chapter belongs to **Gate 2b**, assuming Chapter 3's Mimi `12.5 Hz` codec and Chapter 6's multi-stream autoregressive backbones, with zero dependence on Chapters 11–13. For backward directory compatibility, **Chapter 9's code kernels live under `codes/chapters/ch11/`** ([`duplex_state_machine.py`](../codes/chapters/ch11/core/duplex_state_machine.py), [`vad_eot_hangover.py`](../codes/chapters/ch11/core/vad_eot_hangover.py), and [`chapter11_experiments.py`](../codes/chapters/ch11/chapter11_experiments.py)); running `.venv/bin/python scripts/omni_lab.py run E09-YY --trace` routes by current chapter number automatically. Start hands-on intuition in [Lab 4: Full-Duplex 5-State FSM & Latency Lab](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) or run `.venv/bin/python scripts/omni_lab.py toy 07` for a 10-second audible failure micro-toy; engineering playbooks sit in [`HB-04`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md), [`HB-07`](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md), and [`replay-duplex.md`](../docs/replay-duplex.md#english).

> **Minimal Metric Box #4 (four phone-call manners mapped to benchmark acronyms; full protocols in [Chapter 15](15_evaluation-benchmarks-selection.md))**
>
> 1. **"Let me pause to think—don't cut me off" $\to$ Pause Takeover Rate $\mathrm{Pause\ TOR}\ (\downarrow)$**: Share of mid-sentence hesitation pauses where the system mistakenly grabs the floor (lower means better restraint).
> 2. **"I murmured 'mm-hmm'—don't freeze" $\to$ Backchannel suite**: $\mathrm{BC\ TOR}\ (\downarrow)$ flags false halts on user backchannels; $\mathrm{BC\ JSD}\ (\downarrow)$ measures divergence from human backchannel rhythm; $\mathrm{BC\ Resumption}\ (\uparrow)$ tracks smooth continuation past a backchannel.
> 3. **"I just finished—pick up briskly" $\to$ Smooth turn-taking**: $\mathrm{Smooth\ Turn\ TOR}\ (\uparrow)$ measures clean handoffs; **turn latency** $\Delta_{\mathrm{turn}}\ (\downarrow)$ tracks the gap from the user's final phoneme to the system's first phoneme.
> 4. **"I'm cutting in—yield right now" $\to$ Interruption management**: $\mathrm{Interruption\ TOR}\ (\uparrow)$ measures yield rate on real barge-ins; $\Delta_{\mathrm{int}}\ (\downarrow)$ tracks switch latency to the new intent; **semantic coherence** (`0–5`, $\uparrow$) scores whether the pivoted reply stays on topic.
> 5. **Evaluation floor**: *Mind the Gap!* (`arXiv:2502.15919`) shows 20 static benchmarks poorly predict interactive preference; full-duplex handoffs must be recorded on synchronized dual-channel stereo audio.

### Chapter Core Symbol Quick-Reference

| Symbol | Meaning & Engineering Role | Unit / Range |
|---|---|---|
| $\Delta_{\mathrm{TRP}},\ T_{\mathrm{plan}},\ T_{\mathrm{lead}}$ | Modal human gap, brain planning time, and predictive lead | `ms`; typical `200 / 600 / 400 ms` |
| $s_t,\ v^{(\mathrm{usr})}_t,\ r^{(\mathrm{sys})}_t$ | Five-state FSM label, user voice flag, system playback queue | 1 of 5 states; `{0,1}`; non-negative frames |
| $c^{\mathrm{wait}}_t,\ c^{\mathrm{ov}}_t,\ c^{\mathrm{int}}_t$ | Hesitation wait, total overlap, and high-intent interrupt counters | Non-negative frames; caps $K_{\mathrm{wait}}, K_{\mathrm{bc}}, K_{\mathrm{int}}$ |
| $S_{\mathrm{barge}},\ D_{\mathrm{ov}},\ g_{\mathrm{onset}}$ | Composite barge-in score, overlap duration, onset energy slope | `[0,1]`; `ms`; `dB/100ms` |
| $\Delta_{\mathrm{hang}},\ N_{\mathrm{hang}},\ H_{\mathrm{ms}}$ | Hangover latency tax, hangover frames, and VAD frame hop | `ms`; non-negative integer; `ms` |
| $p_{\mathrm{eot}},\ \tau_{\mathrm{end}},\ \gamma$ | End-of-turn probability, adaptive silence window, curvature | `[0,1]`; `[τ_min, τ_max] ms`; $\gamma > 0$ |
| $f_r,\ \Delta_a,\ W_t,\ \tilde{c}^{(s)}_{t,q}$ | Frame rate, acoustic delay offset, inner monologue, shifted codes | `12.5 Hz`; `{1,2}`; discrete token / code |
| $\mathbf{I}_k,\ \mathbf{O}_k,\ g_k$ | `1 Hz` TDM audiovisual packet, output block, proactive gate | `76` perceptual tokens; `{"<SPEAK>","<LISTEN>"}` |
| $L_a,\ T_c,\ \mathrm{RTT}_{\max}$ | SyncLLM lookahead chunks, chunk duration, max stutter-free RTT | Positive integer; `160–240 ms`; `ms` |

---

<a name="sec-9-1"></a>

## 9.1 One 5-Second Flight-Rebooking Call: From Two-State Collisions to Five-State Full Duplex

Skip memorizing state tables for a moment. Put on headphones, zero the stopwatch, and walk through one continuous **5-second** flight-rebooking phone call—caller in your left ear, voice assistant in your right. Watch how a naive two-state machine (`LISTEN / SPEAK`) crashes twice in five seconds, forcing us to build two extra rooms called **`WAIT`** and **`DUAL`**:

```text
Clock  0.0s           0.9s    1.3s    1.6s  1.8s               2.8s  3.1s        3.8s   4.0s      5.0s
Left   "Move tomorrow's flight to..." [400ms] "10 AM."          "Mm-hmm."         "Wait, make it Wed!"
(User)                        ^ Incomplete!   ^ Falling TRP     ^ Soft cue        ^ Urgent barge-in
                              |               |                 |                 |
2-State:                  [1.2s Cut-in!]     (Missed beat)  [2.9s False halt!]   (Stalled queue)
5-State: IDLE -> LISTEN ---> [WAIT buffer] -> LISTEN -> SPEAK -> [DUAL watch] -> SPEAK -> [DUAL] -> LISTEN (170ms yield)
```

- **Crash 1 (`0.9–1.3 s`, mid-clause hesitation forces `WAIT`)**: The caller says *"Move tomorrow's flight to..."*, checks their calendar for `400 ms`, and finishes *"10 AM."* A rigid two-state machine hits a `300 ms` silence timeout at `1.2 s` and barges straight into `SPEAK`, colliding head-on with *"10 AM."* **To hold fire without waiting forever, we add a `WAIT` silence buffer**: when the caller pauses with unfinished syntax, the assistant stays put and slides seamlessly back to `LISTEN` once speech resumes. Only at `1.6 s`, when syntax closes and pitch falls, does it enter `SPEAK` cleanly at `1.8 s` (a crisp `200 ms` gap).
- **Crash 2 (`2.8–3.1 s`, soft *"mm-hmm"* forces `DUAL`)**: While the assistant reads out *"Got it, I found the 10 AM flight, the fare is..."*, the caller gives a polite *"mm-hmm"* at `2.8 s` just to signal attention. A naive system hears microphone energy and kills playback on the spot, chopping the sentence in half. **So we add a `DUAL` listening-while-speaking room**: the assistant keeps talking while scoring that overlap in the background. Recognizing a brief, low-slope backchannel, it glides smoothly back to `SPEAK` at `3.1 s` with zero audio glitch.
- **Decisive yield (`3.8–4.0 s`, true barge-in flushes and yields)**: At `3.8 s`, the caller raises their voice sharply: *"Wait, make it Wednesday!"* Energy slope spikes and sustains past confirmation frames, so `DUAL` rules immediately: this is a genuine override, not a nod. Within `200 ms`, the assistant stops audio, flushes its playback queue, rolls back unplayed history, and drops into `LISTEN` to handle Wednesday.

Those five seconds capture almost the entire engineering blueprint of full-duplex speech. Let us unpack the cognitive physics, architectural tiers, and state equations behind them.

<a name="sec-9-1-1"></a>

### 9.1.1 The Human `200 ms` Turn-Taking Paradox: Why Models Must Think While Listening

Conversation analysis (Sacks et al., 1974) calls a semantically complete unit like *"Move tomorrow's flight to... 10 AM"* a **Turn-Constructional Unit (TCU)** and its valid endpoint a **Transition-Relevance Place (TRP)**. Humans spot a TRP from three parallel cues: **syntactic completion** (*"flight to..."* lacks its object, so silence alone is never a TRP), **prosodic finality** (falling pitch, final-syllable lengthening, and subtle creaky voice), and **pragmatic closure**.

Across ten languages, Stivers et al. (2009, *PNAS*) measured a remarkably universal **modal turn-transition gap near `200 ms`**, with `10%–15%` of turns even showing slight negative offsets where the next speaker starts before the final syllable fades. That creates Levinson's (2016) famous **`200 ms` cognitive paradox**: planning a human reply—grasping intent, selecting words, and encoding phonology—takes **`~600 ms`** (around `650 ms` with vocal initiation). Waiting until the partner stops completely guarantees sluggish dead air:

$$
\Delta_{\mathrm{reactive}} \ge T_{\mathrm{plan}} + T_{\mathrm{init}} \approx 600\ \mathrm{ms} \gg \Delta_{\mathrm{TRP}} \approx 200\ \mathrm{ms} \tag{9-1}
$$

Here $\Delta_{\mathrm{reactive}}$ is reactive gap duration, $T_{\mathrm{plan}}$ is cognitive planning time, $T_{\mathrm{init}}$ is articulatory startup time, and $\Delta_{\mathrm{TRP}}$ is the target human gap. Both human brains and native full-duplex models resolve this by launching reply planning $T_{\mathrm{lead}}$ milliseconds *before* the partner finishes:

$$
T_{\mathrm{lead}} = T_{\mathrm{plan}} + T_{\mathrm{init}} - \Delta_{\mathrm{TRP}} \tag{9-2}
$$

Here $T_{\mathrm{lead}}$ is the predictive overlap lead required to hit $\Delta_{\mathrm{TRP}}$. A quick mental check makes the constraint vivid: even ignoring initiation ($T_{\mathrm{init}}=0$), planning must begin `600 - 200 = 400 ms` early (two-thirds of total planning time), or `450 ms` early with `50 ms` vocal startup (`E09-01` reproduces a `191 ms` cross-linguistic median across `2,000` turns, with `77%` inside `0–400 ms` and `13%` negative-offset early starts). When a question requires genuine database lookup or mental math, even humans cannot answer in `200 ms`—they hold the floor with *"Hmm, let me check..."*, the biological template for Chapter 10's asynchronous fillers.

![Figure 45 Human cross-linguistic turn-transition gap (TRP) distribution and the 600 ms predictive planning paradox](../figures_en/fig45_ch09_trp_human_gap_hist.png)

Figure 45(a) pins four generations of systems onto the human histogram: `L2` native dual-stream (`265 ms`) hugs the human mode, `L1` sidecars (`520 ms`) drift off peak, and `L0` traditional cascades (`1,050 ms`) cross the **`1,000 ms` line-drop threshold**—past one second of silence, callers instinctively ask *"Hello? Are you there?"* and collide with the late reply. Panel (b) reveals the trick: native full duplex hides computation inside $t < 0$ while the user is still speaking, exposing only a brief acoustic tail after offset. Face-to-face dialogue adds gaze and nods (e.g., Meta Seamless Interaction, `arXiv:2506.22554`; embodied video extensions in [Chapter 19](19_embodied-av-avatars-gui-agents.md)).

<a name="sec-9-1-2"></a>

### 9.1.2 Control-Plane Descent: The `L0–L3` Full-Duplex Spectrum

Industry teams often lump interruptible cascades together with native dual-stream networks. Lu et al. (2026, `arXiv:2606.19453`, EMNLP 2026) organize full-duplex systems cleanly into four tiers by **where the turn-taking control plane lives**, scoring Timing ($T$) × Intent ($I$) × Response ($R$) instead of a vague binary label:

- **`L0` (External Engineering Control)**: The language model remains half-duplex; external VAD, EOT, AEC, and queue flushes simulate barge-in (e.g., LiveKit or Pipecat cascades). Easy to monitor and guardrail, but multi-hop latency adds up and transcripts strip paralinguistics.
- **`L1` (Dedicated State-Prediction Sidecar)**: A frozen text backbone gains a hidden-state classifier (Freeze-Omni, `2411.00774`) or external sliding-window turn controller (FlexDuo, `2502.13472`).
- **`L2` (Token/Chunk-Synchronized Dual Streams)**: User audio and system output share one unified neural timeline—including `12.5 Hz` lockstep dual streams (Moshi / PersonaPlex), `1 Hz` proactive time-division multiplexing (MiniCPM-o 4.5), and codec-free continuous block streams (SALMONN-omni, `2505.17060`).
- **`L3` (Shared Continuous Dialogue Latent State)**: Rather than taking discrete turns on a fixed grid, both speakers co-evolve a continuously refreshed latent blackboard; this tier remains an active research frontier.

![Figure 116 Full-duplex L0 to L3 control-plane descent spectrum and five-state interaction FSM (including WAIT-to-LISTEN recovery)](../figures_en/fig116_concept_l0_l3_duplex_levels.png)

Figure 116(a) traces control descending from software wrappers into the neural backbone (cutting typical latency from `550–1,200 ms` down to `80 ms` frame lockstep). Panel (b) maps the five rooms from our 5-second phone call onto a clean transition graph, highlighting both the blue dashed `WAIT → LISTEN` non-collision recovery and the green `DUAL → SPEAK` backchannel pass-through.

<a name="sec-9-1-3"></a>

### 9.1.3 Five-State Transitions & Four-Class Overlap Discrimination

Turning those five rooms into deterministic production code needs only three per-frame counters acting as **dual safety rails**:

- **Hesitation wait counter $c^{\mathrm{wait}}_t$**: Increments during user silence in `LISTEN/WAIT`, resets the moment speech resumes, and forces handoff at $K_{\mathrm{wait}}$ so long silences never deadlock.
- **Total overlap counter $c^{\mathrm{ov}}_t$**: Increments during user speech in `SPEAK/DUAL`, resets on silence, and forces a safety yield above the backchannel ceiling $K_{\mathrm{bc}}$ (e.g., `6` frames = `480 ms`) so missed intent never hogs the line.
- **Consecutive barge-in counter $c^{\mathrm{int}}_t$**: Increments whenever overlap intent meets threshold ($p^{\mathrm{int}}_t \ge \theta_{\mathrm{int}}$), resets otherwise, and triggers flush + rollback after $K_{\mathrm{int}} = 2$ consecutive frames to block single-frame noise spikes.

Starting from `IDLE`, user voice activity $v^{(\mathrm{usr})}_t = \mathbb{I}[p^{(\mathrm{usr})}_t \ge \theta_{\mathrm{vad}}] = 1$ enters `LISTEN`. Inside `LISTEN` or `WAIT` (where $\lor$ denotes logical OR):

$$
s_{t} = \begin{cases}
\mathrm{LISTEN}, & s_{t-1}\in\{\mathrm{LISTEN},\mathrm{WAIT}\},\ v^{(\mathrm{usr})}_t = 1, \\
\mathrm{SPEAK}, & s_{t-1}\in\{\mathrm{LISTEN},\mathrm{WAIT}\},\ v^{(\mathrm{usr})}_t = 0,\ \big(p_{\mathrm{eot},t} \ge \theta_{\mathrm{eot}} \lor c^{\mathrm{wait}}_t \ge K_{\mathrm{wait}}\big), \\
\mathrm{WAIT}, & s_{t-1}\in\{\mathrm{LISTEN},\mathrm{WAIT}\},\ v^{(\mathrm{usr})}_t = 0,\ p_{\mathrm{eot},t} < \theta_{\mathrm{eot}},\ c^{\mathrm{wait}}_t < K_{\mathrm{wait}}.
\end{cases} \tag{9-3}
$$

Here $s_t$ is the updated state at frame $t$ and $p_{\mathrm{eot},t}$ is the end-of-turn probability against threshold $\theta_{\mathrm{eot}}$. Inside `SPEAK` or `DUAL`, unless aborted, each frame decrements remaining playback $r^{(\mathrm{sys})}_t = \max(0, r^{(\mathrm{sys})}_{t-1} - 1)$ and arbitrates by strict priority—yield immediately on confirmed barge-in or overlap timeout, hold `DUAL` while overlap stays mild and audio remains queued, or glide back to `SPEAK`/`IDLE` once the user goes quiet:

$$
s_{t} = \begin{cases}
\mathrm{LISTEN}\ (\text{flush + rollback}), & v^{(\mathrm{usr})}_t = 1,\ \big(c^{\mathrm{int}}_t \ge K_{\mathrm{int}} \lor c^{\mathrm{ov}}_t > K_{\mathrm{bc}}\big), \\
\mathrm{DUAL}\ (\text{keep speaking}), & v^{(\mathrm{usr})}_t = 1,\ c^{\mathrm{int}}_t < K_{\mathrm{int}},\ c^{\mathrm{ov}}_t \le K_{\mathrm{bc}},\ r^{(\mathrm{sys})}_t > 0, \\
\mathrm{LISTEN}\ (\text{speak ended}), & v^{(\mathrm{usr})}_t = 1,\ c^{\mathrm{int}}_t < K_{\mathrm{int}},\ c^{\mathrm{ov}}_t \le K_{\mathrm{bc}},\ r^{(\mathrm{sys})}_t = 0, \\
\mathrm{SPEAK}\ (\text{BC-through}), & v^{(\mathrm{usr})}_t = 0,\ r^{(\mathrm{sys})}_t > 0, \\
\mathrm{IDLE}, & v^{(\mathrm{usr})}_t = 0,\ r^{(\mathrm{sys})}_t = 0.
\end{cases} \tag{9-4}
$$

Here `BC-through` marks backchannel pass-through back to uninterrupted `SPEAK`. In `E09-05`'s `12.5 Hz` (`80 ms`/frame) simulation, this five-state FSM replays our opening phone call cleanly: a `320 ms` hesitation stays in `WAIT` with **`0` false cut-ins** (two-state cuts in for 2 frames), a `240 ms` *"mm-hmm"* traverses `SPEAK → DUAL → SPEAK` smoothly (two-state halts instantly), and an urgent *"Wait"* triggers flush + rollback after 2 consecutive frames. Setting $K_{\mathrm{wait}}=0$, $K_{\mathrm{int}}=1$, and $\theta_{\mathrm{int}}=0$ deletes `WAIT` and `DUAL`, collapsing Eqs. `(9-3)–(9-4)` straight back into the crash-prone two-state machine.

How do we score barge-in intent cheaply enough for Eq. `(9-4)`? Separate **four overlap classes** that look identical to an energy VAD: polite backchannels (*"mm-hmm/yeah"*, brief and gentle), true barge-ins (*"wait"*, sharp and sustained), coughs/table knocks (non-periodic impulses), and background chatter (low near-field SNR). Apply two cheap acoustic gates first—**harmonicity $\eta_{\mathrm{harm}} < 0.35$** (voiced vocal folds form tidy harmonic combs while coughs do not, scoring `0.05` pass-through) and **near-field $\mathrm{SNR} < 3.0\ \mathrm{dB}$** (distant speech scores `0.15` pass-through). Overlaps clearing both gates combine normalized duration $D_{\mathrm{ov}}$ (`250–600 ms`), onset slope $g_{\mathrm{onset}}$ (`6–20 dB/100ms`), and non-backchannel lexical prior against threshold `0.55`:

$$
S_{\mathrm{barge}} = 0.40\,f_{\mathrm{dur}}(D_{\mathrm{ov}}) + 0.25\,f_{\mathrm{slope}}(g_{\mathrm{onset}}) + 0.35\,\big(1 - p_{\mathrm{lex\text{-}bc}}\big) \tag{9-5}
$$

Here $f_{\mathrm{dur}}(D_{\mathrm{ov}}) = \mathrm{clip}\!\left(\frac{D_{\mathrm{ov}} - 250}{350}, 0, 1\right)$, $f_{\mathrm{slope}}(g_{\mathrm{onset}}) = \mathrm{clip}\!\left(\frac{g_{\mathrm{onset}} - 6}{14}, 0, 1\right)$, and $p_{\mathrm{lex\text{-}bc}}$ is the backchannel lexical probability. Check `E09-06`: a soft *"mm-hmm"* (`280 ms`, `7 dB/100ms`, prior `0.92`) scores **`0.08`** (well under `0.55`, keep speaking); an urgent *"Wait"* (`520 ms`, `18 dB/100ms`, prior `0.05`) jumps to **`0.86`** (yield immediately); coughs and distant voices never clear the acoustic gates. The lone imposter that sails right through both gates is **uncanceled speaker echo**—because echo *is* clean, high-harmonic, near-field speech—requiring acoustic echo cancellation (AEC) in §9.2.3.

![Figure 46 Full-duplex five-state FSM (IDLE/LISTEN/WAIT/SPEAK/DUAL) timeline and state-transition trajectory](../figures_en/fig46_ch09_duplex_fsm_timeline.png)

![Figure 118 Acoustic and semantic discrimination between non-interrupting backchannels and true barge-ins](../figures_en/fig118_concept_backchannel_vs_bargein.png)

Pair Figures 46 and 118 with Lab 4 below, then put on stereo headphones to hear the **Audio Pack v2 dual-track stereo set** and classic contrasts (left ear `Ch0` = user, right ear `Ch1` = assistant; lower volume first):

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en&embed=1" data-sim-title="Lab 4 Micro-Simulator: Full-Duplex 5-State FSM, Backchannel Pass-Through & Latency Waterfall">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 4 Full-Duplex 5-State FSM &amp; Latency Waterfall Lab
      <span class="sim-embed-sub">Toggle 1,150 ms cascade vs. 320 ms native duplex, test three endpoint presets, and drag VAD wait / RTT sliders</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

| Stereo Listening Clips (Left `Ch0` User / Right `Ch1` Assistant) | What to Listen For (Hearing the 5-Second Call) |
|---|---|
| [`duplex_backchannel_hold_stereo.wav`](../assets/audio/v2/scenes/duplex_backchannel_hold_stereo.wav) (Audio Pack v2) | Left ear murmurs *"mm-hmm"* at `1.4 s`; right ear holds `DUAL` and finishes the order update smoothly |
| [`duplex_bargein_yield_stereo.wav`](../assets/audio/v2/scenes/duplex_bargein_yield_stereo.wav) (Audio Pack v2) | Left ear cuts in at `1.5 s` (*"Wait, change the address!"*); right ear yields in **`170 ms`** and pivots |
| [`duplex_echo_self_interrupt_stereo.wav`](../assets/audio/v2/scenes/duplex_echo_self_interrupt_stereo.wav) (Audio Pack v2) | No live speech on left mic—only `+45 ms / -8 dB` speaker echo leaking in, forcing two self-interruptions |
| [ch11_01_smooth_trp_200ms.wav](../codes/chapters/ch11/audio/ch11_01_smooth_trp_200ms.wav) vs. [ch11_02_sluggish_vad_1200ms.wav](../codes/chapters/ch11/audio/ch11_02_sluggish_vad_1200ms.wav) | Crisp `200 ms` natural handoff vs. `1,200 ms` walkie-talkie dead air |
| [ch11_03_hesitation_premature_cutoff.wav](../codes/chapters/ch11/audio/ch11_03_hesitation_premature_cutoff.wav) vs. [ch11_04_hesitation_eot_hold.wav](../codes/chapters/ch11/audio/ch11_04_hesitation_eot_hold.wav) | Short-timer VAD mid-pause collision vs. semantic EOT holding `WAIT` with zero cut-in |
| [rv_003_20.wav](../assets/audio/real_voice/rv_003_20.wav) / [rv_003_50.wav](../assets/audio/real_voice/rv_003_50.wav) | Natural human reading (LibriVox, PDM 1.0) showing how breath pauses fool energy thresholds |

> Hands-on bonus: Run `.venv/bin/python scripts/omni_lab.py toy 07` (supports `--in your_voice.wav`) to generate backchannel false-halt, echo self-interruption, and clean barge-in WAVs from your own voice in 10 seconds.

---

<a name="sec-9-2"></a>

## 9.2 Acoustic VAD, Adaptive EOT, Stuttering Silent-Block Hangover & Front-End Defenses

The state machine defines the rules; now we need millisecond signals telling it whether someone is talking and whether they are actually done. This section builds three front-end defenses: acoustic VAD, semantic/prosodic EOT (including adaptive hangover for stuttering blocks), and echo cancellation.

<a name="sec-9-2-1"></a>

### 9.2.1 Acoustic VAD, Schmitt Hysteresis & the Unavoidable Hangover Latency Tax

Acoustic VAD answers one physical question: *"Is human speech present in this `10–30 ms` frame?"* Production stacks have largely replaced keyboard-sensitive WebRTC GMMs with compact neural detectors: **Silero VAD** (`~1.9 MiB` ONNX, `MIT`, unencumbered commercial staple), **FireRedVAD** (`arXiv:2603.10420`, `0.6M` DFSMN, `97.6%` F1, `Apache-2.0`), **FSMN-VAD** (FunASR, `Apache-2.0`), and ultra-low-hop **TEN VAD** (`10/16 ms` frames, subject to non-OSI anti-compete and device terms).

A single probability threshold shreds normal words because voiceless stops `/p/, /t/, /k/` pause vocal-fold vibration for `50–100 ms`. Production VADs use a **dual-threshold Schmitt trigger with hangover countdown**—just like a home air-conditioner thermostat: **cooling kicks on at `28°C`, never shuts off at `27.9°C`, and waits until `25°C` before stopping**. Speech activates only after $N_{\mathrm{on}}$ consecutive frames exceed high threshold $\theta_{\mathrm{hi}}$ (e.g., `0.65`); once active, any frame above low threshold $\theta_{\mathrm{lo}}$ (e.g., `0.35`) reloads hangover counter $N_{\mathrm{hang}}$, and offset fires only when the counter hits zero.

Hangover rescues stop consonants, yet imposes a fixed dead-air charge on every finished utterance—the **Hangover Latency Tax**:

$$
\Delta_{\mathrm{hang}} = N_{\mathrm{hang}} \cdot H_{\mathrm{ms}} \tag{9-6}
$$

Here $\Delta_{\mathrm{hang}}$ is the fixed offset delay in milliseconds, $N_{\mathrm{hang}}$ is the hangover frame budget, and $H_{\mathrm{ms}}$ is the VAD frame hop. Catch one classic off-by-one bug: at $H_{\mathrm{ms}} = 20\ \mathrm{ms}$, bridging a `240 ms` (`12`-frame) thinking pause requires strictly **`12 + 1 = 13` hangover frames** (`260 ms`). Setting $N_{\mathrm{hang}}=12$ hits zero on the very last silent frame and still chops the utterance (`E09-02` splits into 3 chunks at `N_hang=1`, 2 chunks at `N_hang=5`, and converges to 1 clean segment only at `N_hang=13`).

That leads straight into a wall pure acoustics cannot climb. Suppose downstream models plus network already consume `350 ms` out of a `500 ms` total budget, leaving at most `150 ms` for hangover; yet bridging a `400 ms` thinking pause requires hangover above `400 ms`. The feasible interval $(400, 150] = \varnothing$ is empty!

![Figure 159 Acoustic VAD single-threshold chatter vs. Schmitt hysteresis hangover and the empty feasible set between 400 ms pause protection and a 500 ms latency budget](../figures_en/fig159_ch11_vad_schmitt_empty_feasible.png)

Figure 159(b) exposes this `250 ms` infeasible chasm clearly: nudging a fixed silence timer up or down can never simultaneously hold false cut-ins below `15%` and dead air below `300 ms`. Only a model that understands syntax and prosody—**End-of-Turn (EOT) detection**—breaks the trade-off.

<a name="sec-9-2-2"></a>

### 9.2.2 Semantic/Prosodic Adaptive EOT & Adaptive Hangover for Stuttering Silent Blocks

An EOT model evaluates two cues the instant speech pauses: prosodic finality from the raw waveform ($p_{\mathrm{pros}}$) and syntactic completion from streaming text ($p_{\mathrm{sem}}$), fusing them into $p_{\mathrm{eot}} = w_{\mathrm{sem}}p_{\mathrm{sem}} + w_{\mathrm{pros}}p_{\mathrm{pros}}$ to replace rigid timers with an **adaptive silence window**:

$$
\tau_{\mathrm{end}}(p_{\mathrm{eot}}) = \tau_{\min} + \big(\tau_{\max} - \tau_{\min}\big)\,\big(1 - p_{\mathrm{eot}}\big)^{\gamma}, \qquad \gamma > 0 \tag{9-7}
$$

Here $\tau_{\mathrm{end}}$ is the wait duration bounded by $[\tau_{\min}, \tau_{\max}]$, and $\gamma > 0$ shapes the curve's responsiveness. Why choose $\gamma > 1$ instead of a straight line $\gamma = 1$? Plug in easy numbers—$\gamma = 2$, $\tau_{\min} = 200\ \mathrm{ms}$, and $\tau_{\max} = 1{,}200\ \mathrm{ms}$ (a `1,000 ms` span):

- **Clearly finished ($p_{\mathrm{eot}} = 1.0$)**: $200 + 1000 \times 0^2 = \mathbf{200\ \mathrm{ms}}$, matching human cadence;
- **Uncertain midpoint ($p_{\mathrm{eot}} = 0.5$)**: $200 + 1000 \times 0.5^2 = 200 + 250 = \mathbf{450\ \mathrm{ms}}$ (squaring bends the curve down, reacting far more briskly than a linear `700 ms` while flattening slope near $1.0$ to resist probability jitter);
- **Clearly incomplete ($p_{\mathrm{eot}} = 0.0$)**: $200 + 1000 \times 1^2 = \mathbf{1{,}200\ \mathrm{ms}}$, opening wide to protect thinking pauses.

Production deployments typically tune $\gamma \in [1.5, 2]$. In `E09-03` ($\gamma=1.5$, $\tau_{\min}=180\ \mathrm{ms}$) across `400` simulated turns, AUC jumps from `0.59` (silence timer) to **`0.99`** while false cutoffs plunge from `59.5%` to **`3.0%`**. When streaming ASR lags or mangles dialects, give waveform-native EOT higher weight, or trigger speculative pre-generation (`EagerEndOfTurn`) at mid-level confidence (see `E09-04` and Chapter 10 §10.2.3; chunk-level speedup such as *Speculative Listening* `arXiv:2611.06982` is covered in [Chapter 14 §14.1.4](14_streaming-serving-edge.md#sec-14-1-4)).

**Pushing past the `1,200 ms` ceiling: adaptive hangover for stuttering silent blocks (universal inclusive turn-taking)**. Standard EOT assumes fluent adult speakers whose mid-sentence pauses stay under one second. Real calls include callers who stutter or speak slowly, often experiencing **`1.0–2.0 s` laryngeal silent blocks** before plosives alongside syllable repetitions and prolongations. A standard `600 ms` silence threshold cuts off over **`75%`** of those blocks mid-word, yet raising the global timeout to `2,000 ms` makes every fluent conversation feel broken.

The general engineering fix dynamically opens the upper ceiling of Eq. `(9-7)` by pairing **incomplete syntax ($p_{\mathrm{cont}}$) with acoustic disfluency event detection ($s_{\mathrm{disf}}$)**: when the streaming prefix is syntactically open and the front-end spots a tense block or prolongation, the silence ceiling smoothly expands from its baseline (e.g., `600 ms`) up to **`2,000 ms`**. The moment a fluent turn completes ($p_{\mathrm{cont}} \to 0$), the window snaps right back to baseline without slowing normal callers. Measured tests show this cuts stuttering cutoffs from `~75%` down to **`4.5%`**, eliminating `94%` of premature interruptions. Deeper clinical formant collapse and dysarthric domain shift appear in [Chapter 20 §20.1](20_clinical-neuro-and-scientific-acoustics.md#sec-20-1).

![Figure 47 ROC and latency trade-off curves comparing acoustic VAD silence timers against semantic/prosodic EOT endpointing](../figures_en/fig47_ch09_vad_vs_eot_roc.png)

Mainstream EOT components divide cleanly into text-based versus waveform-native models; always audit licensing alongside latency:

| EOT / Turn Component | Input Modality & Footprint | Key Strength | License & Selection Verdict |
|---|---|---|---|
| **Smart-Turn v3** (Daily) | **Raw audio waveform** (`7.6 MiB` INT8) | `~12 ms` CPU; hears intonation & fillers across 23 languages | **`BSD-2-Clause`** (top zero-GPU commercial pick) |
| **Fish Audio ATD** (`2612.21921`) | **Raw audio chunks** (`320 ms`) + playback state | Supports revocable pre-drafting; separates backchannels from barge-ins | **FACL** (free `< USD 500k`, bars hosted service) |
| **LiveKit Turn Detector** | Streaming ASR text (`378 MiB` INT8) | `50–160 ms` CPU; dynamically scales wait window | **LiveKit restricted license** (framework-locked) |
| **TEN Turn Detection** | Text/dialogue lightweight classifier | 3-way output `finished / wait / unfinished` | **Non-OSI restricted license** (anti-compete riders) |
| **Deepgram Flux / AssemblyAI / OpenAI Semantic VAD** | Hosted audio + semantic fusion | End-to-end `<300 ms`; supports `EagerEndOfTurn` or mid-entity hold | Closed commercial APIs (see [Ecosystem Dashboard](../site_en/ecosystem.html)) |

<a name="sec-9-2-3"></a>

### 9.2.3 Echo Front-End & Internalizing External Patches into the Backbone

The instant a caller switches from earbuds to speakerphone, assistant audio bounces around the room straight back into the microphone. To an energy VAD—and even to Eq. `(9-5)`'s harmonicity gate—self-echo looks like pristine near-field human speech. Without **Acoustic Echo Cancellation (AEC)**, the assistant interrupts itself every second. Always place AEC at the hardware clock boundary *before* noise suppression. Standard denoisers like DeepFilterNet take no loudspeaker reference and cannot cancel echo, while lightweight `DTLN-aec` (`arXiv:2010.14337`) handles residual nonlinearities. NLMS echo cancellation and browser audio traps belong to [Chapter 10 §10.3.3](10_voice-agent-engineering.md#sec-10-3-3), and client playback rollback belongs to [Chapter 10 §10.3.2](10_voice-agent-engineering.md#sec-10-3-2).

Viewing physical defense **AEC** beside predictive defense **VAP** (Voice Activity Projection—predicting `2.0 s` ahead from raw prosody, §9.4) shows how the two stages relay control:

![Figure 150 Full-duplex physical and predictive defenses: (a) acoustic echo cancellation (AEC) loop and (b) VAP 2.0 s lookahead probability heatmap](../figures_en/fig150_concept_aec_loop_vap_heatmap.png)

In Figure 150(a), adaptive filter $\hat{h}(t)$ subtracts loudspeaker echo before it reaches VAD (`ERLE > 25 dB`), breaking self-interruption loops. In panel (b), VAP splits the next two seconds into four progressively wider bins (`0.2 / 0.4 / 0.6 / 0.8 s`) to decide immediately whether to hold or take the floor.

Notably, three capabilities once bolted on as framework workarounds are moving **directly inside native full-duplex networks**:

- **Internalizing playback rollback via Self-Listening (`arXiv:2609.05592`)**: Feeding actual played loudspeaker audio back into the backbone boosts AnchorSpeech post-interruption continuation accuracy from `7.8%` to **`73.0%`**.
- **Internalizing async fillers via 3-channel streaming (DuplexSLA, `arXiv:2605.20755`)**: Emitting text, speech units, and action tokens together every `160 ms` speeds tool tasks by `4.3×` with `98.3%` backchannel resumption.
- **Internalizing threshold tuning via inference logit bias (AdaptDuplex, `arXiv:2609.29217`)**: Nudging yield/hold control-token logits online tunes yield rate from `0.30` to `0.78` with zero retraining.

<details data-pdf-mode="open-compact">
<summary>Advanced Equations: Self-Listening, Three-Channel Factorization & Training-Free Logit Bias (Eqs. 9-8 – 9-10)</summary>

1. **Playback-causal Self-Listening (Eq. 9-8)**: Interleave actually played speaker frames $\mathbf{a}^{(\mathrm{play})}_k$ with user audio $\mathbf{a}^{(\mathrm{usr})}_k$ and text $w_k$ in history $\mathcal{H}^{\mathrm{play}}_{<t}$ so post-barge-in replies condition strictly on what reached the caller's ears:
   $$
   P\!\left(w_t,\, \mathbf{a}^{(\mathrm{sys})}_t \mid \mathcal{H}^{\mathrm{play}}_{<t}\right), \qquad \mathcal{H}^{\mathrm{play}}_{<t} = \Big\{\big(\mathbf{a}^{(\mathrm{usr})}_{k},\; \mathbf{a}^{(\mathrm{play})}_{k},\; w_{k}\big)\Big\}_{k=1}^{t-1} \tag{9-8}
   $$
2. **Three-channel chain factorization (Eq. 9-9)**: Inside each `160 ms` chunk, factorize assistant text $\mathbf{w}_t$, tool action $\mathbf{u}^{\mathrm{act}}_t$, and speech units $\mathbf{s}_t$ causally:
   $$
   p\!\left(\mathbf{s}_t,\, \mathbf{w}_t,\, \mathbf{u}^{\mathrm{act}}_t \mid \mathbf{h}_{<t}\right) = p\!\left(\mathbf{w}_t,\, \mathbf{u}^{\mathrm{act}}_t \mid \mathbf{h}_{<t}\right)\,p\!\left(\mathbf{s}_t \mid \mathbf{h}_{<t},\, \mathbf{w}_t,\, \mathbf{u}^{\mathrm{act}}_t\right) \tag{9-9}
   $$
3. **Training-free inference logit bias (Eq. 9-10)**: Shift raw logits $\ell_t(c)$ across yield set $\mathcal{C}_{\mathrm{yield}}$ and hold set $\mathcal{C}_{\mathrm{speak}}$ via non-negative $\lambda_{\mathrm{turn}}, \lambda_{\mathrm{hold}}$:
   $$
   \tilde{\ell}_t(c) = \ell_t(c) + \lambda_{\mathrm{turn}}\,\mathbb{I}\!\left[c \in \mathcal{C}_{\mathrm{yield}}\right] - \lambda_{\mathrm{hold}}\,\mathbb{I}\!\left[c \in \mathcal{C}_{\mathrm{speak}}\right] \tag{9-10}
   $$
   For binary control tokens, yield probability equals $\sigma(\tilde{\ell}(\langle\mathrm{yield}\rangle)-\tilde{\ell}(\langle\mathrm{speak}\rangle))$; raising a raw logit margin from `-0.85` (`0.30`) to `+1.25` shifts yield probability to `0.78` without retraining. Failure boundary: Self-Listening still requires accurate client playback-frame timestamps, and excessive bias degrades calibration on non-control tokens.

</details>

**Classic Stereo Echo & Barge-In Contrasts (Left = User / Right = Assistant; lower volume first)**:

| Listening Pair (`ch11` Shared-Gain Contrasts) | One-Line Listening Verdict |
|---|---|
| [ch11_05_backchannel_through_dual.wav](../codes/chapters/ch11/audio/ch11_05_backchannel_through_dual.wav) vs. [ch11_06_backchannel_false_halt.wav](../codes/chapters/ch11/audio/ch11_06_backchannel_false_halt.wav) | `DUAL` glides across a `320 ms` backchannel uninterrupted vs. naive VAD stalling nearly `1 s` |
| [ch11_07_true_bargein_yield.wav](../codes/chapters/ch11/audio/ch11_07_true_bargein_yield.wav) | Left ear barges in; right ear yields in `150 ms` and pivots cleanly to the new reply |
| [ch11_08_echo_self_interrupt_loop.wav](../codes/chapters/ch11/audio/ch11_08_echo_self_interrupt_loop.wav) vs. [ch11_09_aec_clean_bargein.wav](../codes/chapters/ch11/audio/ch11_09_aec_clean_bargein.wav) | Three self-interruptions without AEC vs. DTD-NLMS AEC (`32.4 dB` ERLE) killing echo while preserving true barge-in |

---

<a name="sec-9-3"></a>

## 9.3 Deep Anatomy of Flagship Full-Duplex Neural Architectures

With control logic clear, let us open the neural hood. Open-source full-duplex models have converged onto three clean archetypes—and `E09-09` shows why it matters, with a typical `L0` cascade (`785 ms`) running nearly **`4×`** slower than `L2` native dual-stream (`200 ms`):

| Archetype | Open Anchor | Core Duplex Clock | Typical Latency Floor | Core Trade-Off |
|---|---|---|---|---|
| **Archetype A · `L1` Sidecar** | **Freeze-Omni** | Frozen text LLM + 3-state hidden head | `~370–950 ms` | Zero text-weight drift, but higher cross-chunk wait |
| **Archetype B · `L2` Lockstep** | **Moshi / PersonaPlex** | `12.5 Hz` (`80 ms`) dual audio + inner monologue | **`70–200 ms`** | Phone-grade instant barge-in; costly to add video |
| **Archetype C · `L2` Proactive TDM** | **MiniCPM-o 4.5** | `1 Hz` audiovisual packets + `<SPEAK>/<LISTEN>` | `~300–500 ms` | `<12 GiB` edge see-and-talk; needs fast path for sub-second stops |

<a name="sec-9-3-1"></a>

### 9.3.1 Moshi (`arXiv:2410.00037`): `12.5 Hz` Lockstep Dual Streams & the "4-Slot Locker Room"

Kyutai's **Moshi** established the canonical `L2` dual-stream blueprint. Both user and system waveforms compress through Mimi to `12.5 Hz` (`80 ms` per step, `8` codebooks per side, `1.1 kbps`). At every tick, the system first emits an aligned text subword $W_t$—its **Inner Monologue**—to anchor spoken reasoning, while shifting fine acoustic codebooks `2–8` behind the semantic codebook by $\Delta_a$ steps (`2` in pretraining, `1` in fine-tuning) so word identity settles one tick before acoustic detail renders:

$$
\tilde{c}^{(s)}_{t,1} = c^{(s)}_{t,1}, \qquad \tilde{c}^{(s)}_{t,q} = c^{(s)}_{t - \Delta_a,\, q} \quad \bigl(s \in \{\mathrm{sys},\mathrm{usr}\},\; q \in \{2,\dots,8\}\bigr) \tag{9-11}
$$

Here $\tilde{c}^{(s)}_{t,q}$ is the shifted code for speaker $s$ and codebook $q$ at step $t$.

| Clock Step $t$ (`80 ms`/step, $\Delta_a=1$) | `t = 1` | `t = 2` | `t = 3` | `t = 4` |
|---|---|---|---|---|
| User mic stream $U_t$ (live capture) | $U_1$ (tail) | $U_2$ (quiet) | $U_3$ (quiet) | $U_4$ (quiet) |
| Inner monologue $W_t$ (picks words first) | `<PAD>` | **`Sure`** | **`thing`** | `<PAD>` |
| System semantic $q=1$ (zero lag) | $c^{(\mathrm{sys})}_{1,1}$ | $c^{(\mathrm{sys})}_{2,1}$ (`Sure`) | $c^{(\mathrm{sys})}_{3,1}$ (`thing`) | $c^{(\mathrm{sys})}_{4,1}$ |
| System acoustic $q=2\dots 8$ (1-tick lag) | `<BOS>` | $c^{(\mathrm{sys})}_{1,2:8}$ | $c^{(\mathrm{sys})}_{2,2:8}$ (renders `Sure`) | $c^{(\mathrm{sys})}_{3,2:8}$ (renders `thing`) |

Each tick carries **17 parallel streams** (`1` inner monologue + `8` system codebooks + `8` user codebooks). Flattening 17 tokens end-to-end into a 7B Transformer would lengthen the sequence by `17×` and blow up quadratic attention by $17^2 = \mathbf{289\times}$! Moshi takes a startlingly simple shortcut: **add all 17 embedding vectors straight together** into a single vector for its 32-layer Temporal Transformer ($d = 4{,}096$):

$$
\mathbf{e}_t^{\mathrm{in}} = \mathbf{E}_{\mathrm{txt}}(W_{t-1}) + \sum_{q=1}^{8} \mathbf{E}_q^{(\mathrm{sys})}\!\left(\tilde{c}^{(\mathrm{sys})}_{t-1,q}\right) + \sum_{q=1}^{8} \mathbf{E}_q^{(\mathrm{usr})}\!\left(\tilde{c}^{(\mathrm{usr})}_{t-1,q}\right), \qquad \mathbf{h}_t = \mathrm{TemporalTF}_{32\mathrm{L}}(\mathbf{e}_{1:t}^{\mathrm{in}}) \tag{9-12}
$$

Here $\mathbf{e}_t^{\mathrm{in}}$ is the summed step input and $\mathbf{h}_t$ is the temporal backbone context vector. Beginners naturally ask: **doesn't summing 17 vectors mash all 17 streams into unreadable soup?** A **"4-slot locker room"** makes the geometry click in three seconds. Imagine a tiny `4`-dimensional vector where stream 1 (text) stores its value only in locker 1 (`[a, 0, 0, 0]`), stream 2 (user audio) uses locker 2 (`[0, b, 0, 0]`), and streams 3 and 4 claim lockers 3 and 4. Summing all four vectors yields **`[a, b, c, d]`**—zero crosstalk, and downstream linear projections read any locker losslessly! Inside Moshi's `4,096`-dimensional space, 17 separate embedding tables claim near-orthogonal subspaces, saving **`289×`** attention cost without scrambling streams.

Once the Temporal Transformer outputs $\mathbf{h}_t$ and samples text $W_t$, a lightweight 6-layer **Depth Transformer** ($d=1{,}024$) emits the 8 system audio codes sequentially inside the step while the microphone supplies the 8 user codes directly:

$$
P\!\left(W_t, \tilde{c}^{(\mathrm{sys})}_{t,1:8} \mid \mathbf{x}_{<t}\right) = P\!\left(W_t \mid \mathbf{h}_t\right) \prod_{q=1}^{8} P\!\left(\tilde{c}^{(\mathrm{sys})}_{t,q} \mid \mathbf{h}_t,\, W_t,\, \tilde{c}^{(\mathrm{sys})}_{t,1:q-1}\right) \tag{9-13}
$$

Here $\mathbf{x}_{<t}$ denotes all past frames across both speakers. Adding `1` causal capture frame to the $\Delta_a$-frame acoustic shift and dividing by `12.5 Hz` yields Moshi's theoretical latency floor (`160 ms` at $\Delta_a=1$, reaching **`~200 ms`** end to end with compute and network, `E09-10`):

$$
\Delta_{\mathrm{Moshi}} = \frac{1 + \Delta_a}{f_r} = \frac{1 + 1}{12.5\ \mathrm{Hz}} = \mathbf{160\ \mathrm{ms}} \qquad (\Delta_a = 2 \Rightarrow 240\ \mathrm{ms}) \tag{9-14}
$$

Here $\Delta_{\mathrm{Moshi}}$ is the algorithmic latency floor at codec rate $f_r$. Forcing $\Delta_a = 0$ strips away semantic lookahead and destabilizes prosody; meanwhile, vanilla Moshi bakes one voice and persona permanently into its weights.

<a name="sec-9-3-2"></a>

### 9.3.2 NVIDIA PersonaPlex-7B (`arXiv:2602.06053`): Zero-Shot Persona Control & Checkpoint Calibration

**PersonaPlex-7B** (`MIT` code, NVIDIA Open Model License weights) keeps Moshi-7B + Mimi intact and unlocks zero-shot voice and role switching with three changes. First, **hybrid system prompting** places a target voice clip on the system audio track and role instructions on the system text track. Second, a **`440 Hz` prefill placeholder** feeds a clean `440 Hz` sine tone on the user channel during prompt loading to stabilize input statistics (see note below). Third, **permanent KV pinning** locks the first $S_p$ prompt slots inside sliding window $W$, rolling dialogue strictly across the remaining $W - S_p$ slots so long calls never evict the persona.

When reading PersonaPlex metrics, keep its two checkpoints strictly separate. The **paper experimental checkpoint** (Table 2) hits `70 ms` smooth latency with `0.584` pause takeover; the **public release `personaplex-7b-v1`** (Table 6) mixes in over a thousand hours of real Fisher phone calls and updates synthesis, raising smooth latency to **`170 ms`** while cutting pause takeover down to **`0.358`** and reaching `4.29 / 5` post-barge-in quality. Play [ch11_10_personaplex_440hz_prefill.wav](../codes/chapters/ch11/audio/ch11_10_personaplex_440hz_prefill.wav) to hear the left-ear `440 Hz` prefill tone alternating with right-ear voice prompting (lower volume first).

<a name="sec-9-3-3"></a>

### 9.3.3 Implementation Note: PersonaPlex KV Pinning & the `440 Hz` Prefill Sentinel

> **Implementation Note**: Injecting a narrowband `440 Hz` sine tone on the user track during prompt loading—squarely inside Mimi's core passband with near-zero spectral flatness, cleanly distinct from broadband room noise—stabilizes prefill distribution, though it should not be credited in isolation for lower barge-in error. Once conversation length exceeds window $W$, plain FIFO evicts the prefix completely and zeroes prompt attention, whereas KV pinning preserves the first $S_p$ slots permanently (shrinking active dialogue lookback to $W - S_p$, so out-of-window facts like order IDs still need external memory from Chapter 10). Quantitative checks live in companion exercises `E09-11` and `E09-12`.

![Figure 48 PersonaPlex-7B hybrid system prompting, permanent KV-cache pinning, and 440 Hz prefill sentinel vs. smooth takeover](../figures_en/fig48_ch09_personaplex_kv_prefill.png)

Figure 48(a) shows FIFO evicting the entire prompt between `140` and `164 s` ($W=2{,}048$, $S_p=300$) while KV pinning keeps prompt attention anchored; panel (b) confirms that both experimental (`70 ms`) and public release (`170 ms`) checkpoints stay comfortably faster than the `200 ms` human reference line.

<a name="sec-9-3-4"></a>

### 9.3.4 MiniCPM-o 4.5 (`arXiv:2604.27393`): 9B Edge `1 Hz` Proactive TDM

Moshi and PersonaPlex handle audio only. Asking an edge device (4-bit weights `~6.5 GiB`, active dual-brain KV `~10–12 GiB`, fitting `16 GiB` edge RAM) to watch a live camera, listen continuously, and proactively warn *"the kettle is boiling"* at `80 ms` video ticks would blow out memory immediately. OpenBMB's **MiniCPM-o 4.5** (9B, `Apache-2.0`) pairs **SigLIP2** (`1 fps` packed into `64` visual tokens/s), **Whisper-medium** (`10` audio tokens/s), a **Qwen3-8B** backbone, and async **CosyVoice2** (`25 Hz` single-codebook FSQ) into **Omni-Flow `1 Hz` Proactive TDM**:

Every wall-clock second—whether the assistant is speaking or silent—the current `1 s` audiovisual packet $\mathbf{I}_k$ (`64` visual + `10` audio + `2` delimiters = `76` tokens) appends to the backbone KV cache without blocking. The backbone emits a `1 Hz` gate $g_k$: `<LISTEN>` holds silence or halts playback immediately, while `<SPEAK>` emits a brief text chunk to the async speech head (`25` FSQ tokens) and frees the backbone for $\mathbf{I}_{k+1}$:

$$
\mathcal{S}_{1:K} = \Big[\, \mathbf{I}_1,\; \mathbf{O}_1,\; \mathbf{I}_2,\; \mathbf{O}_2,\; \dots,\; \mathbf{I}_K,\; \mathbf{O}_K \,\Big], \qquad g_k \in \big\{\langle\mathrm{SPEAK}\rangle,\; \langle\mathrm{LISTEN}\rangle\big\} \tag{9-19}
$$

Here $\mathcal{S}_{1:K}$ is the interleaved 1-second sequence of sensory packets $\mathbf{I}_k$ and output blocks $\mathbf{O}_k$. At `50%` speaking duty cycle (`E09-13`), listening adds `77` tokens/s and speaking adds `82` tokens/s—roughly `4,770` backbone KV tokens per minute (async speech tokens stay outside backbone KV). With sliding windows, total active memory stays around `10–12 GiB` (`~6.5 GiB` 4-bit weights), fitting a `16 GiB` edge device cleanly. One architectural bridge is worth noting: **MiniCPM-o 4.5's default `1 fps` (`1 Hz` TDM) targets low-VRAM edge monitoring and see-and-talk, while fast gestures or dynamic scenes can switch to its high-frame-rate spatiotemporal compression mode (up to `10 FPS` packed into a similar visual token budget; see Chapters 6 and 19 for multimodal spatiotemporal compression)**. For pure-voice instant barge-in, `1 Hz` chunk quantization can add up to `1.0 s` boundary lag unless paired with a sub-second interrupt fast path.

![Figure 117 Side-by-side comparison of Moshi lockstep dual-stream clocking vs. MiniCPM-o 4.5 1 Hz proactive TDM](../figures_en/fig117_concept_moshi_minicpm_tdm.png)

Figure 117 draws the boundary between both `L2` designs cleanly: pick Moshi lockstep (left) for `80 ms` voice-only phone support, and MiniCPM-o 4.5 proactive TDM (right) for `16 GiB` edge camera-and-voice assistants (`10–12 GiB` active RAM).

<a name="sec-9-3-5"></a>

### 9.3.5 Five Open-Source Duplex Paradigms & WAN Jitter Bounds

Placing the remaining open paradigms on one clock starts with WAN stutter protection. **SyncLLM** (`arXiv:2409.15594`) predicts both speakers $L_a$ wall-clock chunks ahead ($T_c \in [160, 240]\ \mathrm{ms}$). One **"one-way grain reserve"** inequality governs jitter survival: the client's lookahead buffer $L_a T_c$ must cover one-way network travel $\mathrm{RTT}/2$ plus server inference $T_{\mathrm{infer}}$ so the next chunk lands before playback drains:

$$
L_a \cdot T_c \ge \frac{\mathrm{RTT}}{2} + T_{\mathrm{infer}} \implies \mathrm{RTT}_{\max} = 2\big(L_a T_c - T_{\mathrm{infer}}\big) \tag{9-20}
$$

Here $\mathrm{RTT}_{\max}$ is the maximum stutter-free round-trip network latency. Check `E09-14` with $T_c = 200\ \mathrm{ms}$ and $T_{\mathrm{infer}} = 45\ \mathrm{ms}$: `1` lookahead chunk survives up to `310 ms` RTT, underruns by `55 ms` on a `420 ms` transoceanic link, and bumping lookahead to `2` chunks stretches protection to `710 ms` (at the cost of `200 ms` slower barge-in reaction).

Each remaining paradigm fills a distinct niche. **Freeze-Omni** (`2411.00774`) keeps the text LLM frozen for zero capability drift; **FlexDuo** (`2502.13472`) adds an explicit `Idle` state to suppress false cut-ins; **SALMONN-omni** (`2505.17060`) drops discrete codecs for continuous block streaming with a learned `thinking` state that unifies barge-in and echo rejection.

For tool-heavy calls, **NemotronLabs VoiceChat** (11B, `2609.21967`) and **X-Live Dual** (`2612.14829`) spin up a parallel tool channel that speaks a natural filler while querying backends, slashing serial dead air by nearly 70%:

<details data-pdf-mode="open-compact">
<summary>Advanced Equation: VoiceChat Parallel Tool-Filler Dead-Air Model (Eq. 9-21)</summary>

After first-packet wait $T_{\mathrm{TTFP}}$, speaking a transition filler of length $T_{\mathrm{hold}}$ in parallel with a tool call taking $T_{\mathrm{tool}}$ reduces user-perceived dead air to:

$$
\Delta_{\mathrm{dead\text{-}air}}^{\mathrm{parallel}} = T_{\mathrm{TTFP}} + \max\!\big(0,\; T_{\mathrm{tool}} - T_{\mathrm{hold}}\big) \tag{9-21}
$$

In `E09-15` ($T_{\mathrm{tool}}=1{,}400\ \mathrm{ms}$, $T_{\mathrm{TTFP}}=180\ \mathrm{ms}$, $T_{\mathrm{hold}}=1{,}100\ \mathrm{ms}$), serial dead air drops from `1,580 ms` to **`480 ms`** (`70%` cut), and launching the query during `TTFP` trims it to `300 ms`. Note that because X-Live Dual's parallel tracks do not read each other's newly emitted tokens, mid-call user revisions must verify actual backend receipt parameters rather than trusting foreground speech alone.

</details>

![Figure 9-SVG-1 Horizontal timeline comparing five open-source full-duplex timing paradigms](../figures_en/svg/svg_ch09_duplex_paradigms.svg)

Figure 9-SVG-1 lays all five paradigms along a shared `0–1,000 ms` linear axis during a `t = 400 ms` barge-in, matching Table 9-1 below (full 20+ model taxonomy sits in the [Ecosystem Dashboard](../site_en/ecosystem.html) and [`HB-02`](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md)):

**Table 9-1: Five Open-Source Full-Duplex Timing Paradigms at a Glance**

| Representative Model (Source) | Paradigm & Backbone | Clock / Control Mechanism | Headline Trait | Open License |
|---|---|---|---|---|
| **Freeze-Omni** (`2411.00774`) | `L1` Sidecar · Frozen Qwen2 | 3-class hidden head, zero text-weight edits | `3.62 / 5` post-barge-in semantics | Research open |
| **Moshi / PersonaPlex-7B** (`2410.00037` / `2602.06053`) | `L2` `12.5 Hz` Lockstep | 17-stream lockstep + inner monologue; PersonaPlex adds hybrid prompt & KV pinning | Moshi `~200 ms`; PersonaPlex release **`170 ms`** | CC-BY-4.0 / `MIT` + NVIDIA Open |
| **SyncLLM** (`2409.15594`) | `L2` Wall-Clock Chunks · Llama-3 | `160–240 ms` chunks predicting $L_a$ blocks ahead | Natively absorbs WAN RTT jitter | Research open |
| **MiniCPM-o 4.5** (`2604.27393`) | `L2` Proactive TDM · 9B AV | `1 Hz` AV packets + `<SPEAK>/<LISTEN>` gate (plus high-FPS spatiotemporal mode) | `4-bit` weights `~6.5 GiB`, active `10–12 GiB` (`16 GiB` edge) | **`Apache-2.0`** |
| **SALMONN-omni / VoiceChat** (`2505.17060` / `2609.21967`) | `L2` Continuous / Parallel Tool | Dynamic `thinking` latent / dedicated parallel tool channel | VoiceChat Pause TOR **`0.153`**, BC resumption **`93%`** | Open repo / `OpenMDW v1.1` |

> **Cross-Chapter Bridge**: Supervised fine-tuning alone often pits pause restraint against fast barge-in; **DuplexPO** (`arXiv:2607.07148`) decouples timing and semantics via factorized RL rewards—covered in full in [Chapter 13 §13.3](13_audio-reinforcement-learning.md#sec-13-3) and [Appendix C §23.1](23_appendix-advanced-math.md#sec-23-1).

---

<a name="sec-9-4"></a>

## 9.4 `[★★ Advanced]` VAP 2.0 s Future-Window Intuition & Turn-Hazard Perspective

A discrete five-state FSM handles engineering deployment cleanly, yet speech scientists also ask a continuous probabilistic question: *"At this exact pause, who will speak over the next two seconds?"* Two complementary perspectives answer it:

- **Racing random alarm clocks (Continuous-Time Markov Chains, CTMC)**: Model two-speaker activity across four joint states (mutual silence, user only, system only, overlap). Each state hangs competing random alarm clocks pointing to other states; whichever rings first triggers the jump. If the "system speaks" rate from mutual silence is twice the "user continues" rate, the system takes the floor two-thirds of the time. Full four-state generator matrices, Kolmogorov forward ODEs, and matrix-exponential solutions live in Volume II's advanced math library [Appendix C §23.5](23_appendix-advanced-math.md#sec-23-5) (numerical check in `E09-17`).
- **Voice Activity Projection (VAP, `arXiv:2205.09812`) `2.0 s` lookahead intuition**: Instead of memoryless exponential clocks, VAP feeds raw stereo speech into a neural encoder and predicts—**with zero manual turn labels**—who will talk over the next **`2.0 s`**. It divides those two seconds into **four uneven bins (`0.2 / 0.4 / 0.6 / 0.8 s`)**: razor-thin right next to the present to nail immediate handoffs, and wide farther out where only macro floor ownership matters. Predicting one joint distribution over future two-speaker patterns preserves mutual exclusion between speakers, then sums probability mass where the system dominates into $P_{\mathrm{shift}}$ and where the user dominates into $P_{\mathrm{hold}}$ (full joint-state encoding and numerical checks in [Appendix C §23.5](23_appendix-advanced-math.md#sec-23-5) and `E09-18`).

![Figure 9-SVG-2 Four-state CTMC hazard cycle and VAP 256-state uneven lookahead window encoding](../figures_en/svg/svg_ch09_ctmc_vap_windows.svg)

Figure 9-SVG-2(a) illustrates the racing-clock cycle (from top mutual silence, transition rate `3.0` to system vs. `1.5` to user yields `~220 ms` mean dwell and `66.7%` system takeover). Panel (b) displays VAP's progressively widening `0.2 / 0.4 / 0.6 / 0.8 s` bins turning raw prosody into an instant `Hold` vs. `Shift` probability signal.

<a id="omni-mini-6"></a>

> **Omni-Mini Zero-GPU Relay Station 6 / 9 (Day 9 · Full-Duplex 5-State FSM & Schmitt Hysteresis)**: Continuing from [Station 5](06_multistream-omni-architectures.md#omni-mini-5), test hesitation, backchannel, and barge-in boundaries in [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en), verify `.venv/bin/python -m codes.chapters.ch11.chapter11_experiments --exercise E09-05`, and complete `todo_e11_02_vad_schmitt_hysteresis` and `todo_e11_05_duplex_five_state_fsm` in `codes/chapters/ch11/student/stubs.py` (`--mode student --check-student`). Then move to [Chapter 10 · Station 7](10_voice-agent-engineering.md#omni-mini-7) for played-ms rollback.

---

<a name="sec-9-5"></a>

## 9.5 The Realization Gap, Open-Source Licensing Pitfalls & 18 Zero-GPU Exercises

<a name="sec-9-5-1"></a>

### 9.5.1 Full-Duplex-Bench Frontier & the "Realization Gap"

Following the book's eight-element reporting contract, the table below condenses core results from **Full-Duplex-Bench v1 / v1.5** (`arXiv:2503.04721`, `2507.23159`). Extended FDB v2/v3 suites, live commercial baselines, and version-split `Tau-Voice` tables live in [Chapter 15](15_evaluation-benchmarks-selection.md), the [Ecosystem Dashboard](../site_en/ecosystem.html), and [`HB-06`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md):

| Model (Checkpoint) | Synth / CANDOR Pause TOR $\downarrow$ | Smooth TOR $\uparrow$ / Latency $\downarrow$ | Interrupt TOR $\uparrow$ / Sem. (0–5) $\uparrow$ | Backchannel Behavior |
|---|---|---|---|---|
| **dGSLM** (text-free baseline) | `0.93 / 0.94` | `0.98` / `352 ms` | `0.92` / `0.20` | BC TOR `0.69` |
| **Moshi (7B)** | `0.99 / 0.98` | `0.94` / `265 ms` | **`1.00`** / `0.77` | BC TOR `1.00` |
| **Freeze-Omni** | `0.64 / 0.48` | `0.34` / `953 ms` | `0.87` / `3.62` | BC TOR `0.64` |
| **Gemini Live** (v1 legacy) | `0.26 / 0.31` | `0.66` / `1,301 ms` | `0.89` / `3.38` | BC TOR **`0.09`** |
| **PersonaPlex Experimental** | `0.58 / 0.66` | **`0.99`** / **`70 ms`** | `1.00` / `4.21` | BC pass-through `41.8%` |
| **PersonaPlex Release** | `0.36 / 0.43` | `0.91` / **`170 ms`** | `0.95` / `4.29` | BC TOR `0.27` |
| **VoiceChat (11B)** | **`0.15 / 0.26`** | `0.82` / `448 ms` | **`1.00`** / **`4.33`** | BC resumption **`93.0%`** |

![Figure 49 Full-Duplex-Bench Pareto frontier across turn latency, pause restraint (Pause TOR), and interruption response](../figures_en/fig49_ch09_fullduplex_bench_frontier.png)

Both the table and Figure 49 expose full-duplex dialogue's defining bottleneck, which Lu et al. (`arXiv:2606.19453`) call the **"Realization Gap"**: models that look sharp on one isolated clip still struggle to balance **speed, pause restraint, backchannel continuity, and post-barge-in semantics** simultaneously in live conversation. Moshi reacts fast (`265 ms`, `1.00` interrupt yield) yet cuts into `0.99` of pauses with `0.77` coherence. Legacy Gemini Live v1 holds pauses steadily yet stalls past `1.3 s`. VoiceChat leads pause restraint (`0.15`) and semantics (`4.33`) at `448 ms` smooth latency, while PersonaPlex's public release trades `100 ms` of extra latency for far lower pause cut-ins. Closing this gap is driving real dual-channel benchmarks and corpora such as ICASSP HumDial (`2604.21406`), Talking Turns (`2503.01174`), and WildTurn (`2608.28630`).

<a name="sec-9-5-2"></a>

### 9.5.2 Four-Layer Open-Source Licensing Pitfalls & Chapter Failure Boundaries

When assembling an open-source full-duplex stack, audit code, weights, data, and platform lock-in together (full ledger in [Chapter 15 §15.5](15_evaluation-benchmarks-selection.md#sec-15-5)):

| Component | Role | Licensing & Commercial Verdict |
|---|---|---|
| **Silero VAD** / **FireRedVAD** | Compact acoustic VAD | `MIT` / `Apache-2.0`; **unencumbered commercial top picks** |
| **Daily Smart-Turn v3** | `7.6 MiB` waveform-native EOT | **`BSD-2-Clause`**; top commercial pick without framework lock-in |
| **MiniCPM-o 4.5 (9B)** | Edge `1 Hz` audiovisual duplex | **`Apache-2.0`**; friendly for on-prem edge deployment |
| **NVIDIA PersonaPlex-7B** | Zero-shot voice/role dual-stream | `MIT` + NVIDIA Open Model License (keep Mimi CC-BY-4.0 credit) |
| **Fish `realtime1-mini-atd`** | `320 ms` chunk audio ATD | **FACL**: free `< USD 500k` revenue, bars hosted services |
| **LiveKit Turn Detector** | Text EOT | Weights restricted to LiveKit Agents (**platform lock-in**) |
| **TEN VAD / Turn Detection** | `10 ms` VAD & turn detector | Non-OSI **anti-compete & device clauses**; needs legal review |
| **NVIDIA VoiceChat (11B)** | Parallel-tool dual-stream model | `OpenMDW v1.1` research-leaning open weights; review before shipping |

One falsifiable failure boundary for each of the chapter's six core mechanisms:

| Mechanism | Valid Regime | Falsifiable One-Line Failure Boundary | Engineering Remedy / Alternative |
|---|---|---|---|
| **Fixed VAD hangover timer** | Solo clear reading | When end-of-turn and thinking pauses overlap in `300–650 ms` (or `1–2 s` stuttering blocks), no fixed timer keeps both cut-ins and latency low | Add waveform EOT (Smart-Turn v3) + Eq. `(9-7)` and stuttering adaptive hangover |
| **Two-state `LISTEN/SPEAK`** | Strict half-duplex commands | `200–400 ms` backchannels ("mm-hmm") cause `100%` false halts, and mid-clause pauses trigger collisions | Upgrade to 5-state FSM (`WAIT` + `DUAL`, Eqs. `9-3`–`9-4`) |
| **Speakerphone barge-in without AEC** | Headphones or acoustic isolation | Speaker leakage above `-15 dB` triggers continuous self-interruption loops on pure echo | Insert AEC3 / NLMS at hardware boundary (Ch. 10 §10.3.3) + BVC |
| **Logging history by generation** | Strict lockstep synthesis & playback | At `RTF = 0.15`, mid-reply barge-in without rollback leaves `>70%` unplayed phantom context | Client played-ms rollback (Ch. 10 §10.3.2) or Self-Listening (Eq. `9-8`) |
| **FIFO sliding-window dual-stream** | Short calls (`< W` frames) | Past window $W$, the system prompt gets evicted completely and persona drifts | PersonaPlex permanent KV pinning + external structured state store |
| **Single-channel serial tool calls** | Pure chit-chat without lookups | Blocking `>1 s` APIs inside a time-locked audio stream force `>1.5 s` dead air | DuplexSLA / VoiceChat parallel track or Chapter 10 dual-brain split |

### Hands-On Micro-Toys & Standalone Workbook (E09-01 – E09-18, 18 Exercises)

> To keep the core chapter focused on physical intuition without spoiling answers inline, all **18 zero-GPU exercises (`E09-01 – E09-18`)** live in Volume III.
>
- **10-second audible failure micro-toy (`toy07`)**: Run `.venv/bin/python scripts/omni_lab.py toy 07` to hear stereo backchannel false-halts and echo self-interruptions firsthand (supports `--in your_voice.wav` and `--student` checks).
- **Open full workbook & step-by-step solutions**: [Chapter 9: Full-Duplex Dialogue, Turn-Taking & Interruption Workbook (18 exercises)](../exercises_en/ex09_full-duplex-dialogue.md)
- **Check student stubs by ID**: `.venv/bin/python scripts/omni_lab.py check E09-01` or `check ch09`

> **3-Sentence Relay Baton (handing off to [Chapter 10: End-to-End Voice Agent Engineering](10_voice-agent-engineering.md))**:
> 1. You now have a five-state FSM, adaptive EOT, and dual-stream lockstep architectures that let a model listen while speaking on a `200 ms` human beat and separate polite "mm-hmm" cues from real barge-ins.
> 2. Put that engine onto public Wi-Fi and telephone trunks, however, and packet loss, 8-hop tail latency, unplayed phantom history, browser echo loops, and quadratic $O(K^2)$ multi-turn bills hit immediately.
> 3. Next, Chapter 10 opens three real production incident tickets to solve transport, playback-safe memory transactions, client audio traps, and dimensionless three-track unit economics.

## Further Reading & Core References

1. **Conversation Science & Turn Prediction**: Sacks et al. (1974), *Language*; Stivers et al. (2009), *PNAS*; Levinson (2016), *TiCS*; Ekstedt & Skantze (2020/2022), *TurnGPT* (`2010.10874`) & *VAP* (`2205.09812`).
2. **Acoustic Front-Ends & VAD/EOT**: Westhausen & Meyer (2020), *DTLN-aec* (`2010.14337`); Schröter et al. (2023), *DeepFilterNet 3* (`2305.08227`); FireRedTeam (2026), *FireRedVAD* (`2603.10420`); Fish Audio (2026), *ATD* (`2612.21921`).
3. **Native Full-Duplex Architectures**: Nguyen et al. (2023), *dGSLM* (`2203.16502`); Veluri et al. (2024), *SyncLLM* (`2409.15594`); Défossez et al. (2024), *Moshi* (`2410.00037`); Wang et al. (2024), *Freeze-Omni* (`2411.00774`); Liao et al. (2025), *FlexDuo* (`2502.13472`); Yu et al. (2025), *SALMONN-omni* (`2505.17060`); Roy et al. (2026), *PersonaPlex* (`2602.06053`); Cui et al. (2026), *MiniCPM-o 4.5* (`2604.27393`).
4. **Parallel Tools, Self-Listening & Benchmarks**: Li et al. (2025), *Mind the Gap!* (`2502.15919`); Lin et al. (2025–2026), *Full-Duplex-Bench* (`2503.04721`, `2507.23159`, `2604.04847`); Lu et al. (2026), *Full-Duplex Survey* (`2606.19453`); Zhang et al. (2026), *DuplexSLA* (`2605.20755`); Li et al. (2026), *DuplexPO* (`2607.07148`); Zhou et al. (2026), *Self-Listening* (`2609.05592`); Balam et al. (2026), *VoiceChat* (`2609.21967`); Zhou et al. (2026), *AdaptDuplex* (`2609.29217`); X-Live Team (2026), *X-Live* (`2612.14829`).
