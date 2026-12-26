# Chapter 19: Extension III — Talking Avatars, Voice-to-GUI & Embodied Audio-VLA

🌐 [简体中文](../chapters/19_embodied-av-avatars-gui-agents.md) ｜ **English**

> **Companion Handbooks & Interactive Labs**: Read [HB-04](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md) for real-time duplex agent loops, WebRTC, and edge runtimes, and work through [HB-07](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md) for the MCP tool-calling and generation-fenced Voice Agent workshop. Verify cross-rate `TMRoPE` audiovisual clock alignment in [Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en), simulate barge-in rollback and V2V latency budgets in [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en), and open this chapter's [Sim-16 Micro-Simulator](../assets/readme/lab/sim16_av_lipsync_estop.html?lang=en) to experiment interactively with cross-rate resampling, lip-sync offset sliders (up to `+250 ms`), and embodied E-stop clearance envelopes.

Stepping beyond voice-only phone calls into the physical world, human communication rarely happens with eyes closed. Face-to-face listeners track lip motion, micro-expressions, and beat gestures alongside speech. Remote collaborators tie spoken commands directly to shifting screens and UI clicks. On factory floors and in elder-care homes, a robotic arm must hear an urgent "Stop!" immediately while also listening through fingertip contact microphones to judge whether a latch has clicked home or a cup is slipping.

The previous eighteen chapters connected waveform codecs, omni-modal backbones, full-duplex dialogue, production Voice Agents, safety governance, and spatial array front ends. This chapter enters Part VI's third frontier extension—**real-time audiovisual interaction, talking avatars, Voice-to-GUI agents, and embodied Audio-VLA** (ecosystem snapshot as of **2026-12-25**). One unifying backbone runs across both physics and model architecture: **Multi-Clock Audio-Driven Synchronization Interfaces**.

Whether piping `16–24 kHz` continuous audio into a `25–90 FPS` avatar renderer, coupling a `0.3–10 FPS` screen feed with asynchronous desktop clicks, or wiring acoustic contact feedback into a `50–1,000 Hz` robotic servo loop, every system confronts the same core tension: coordinating heterogeneous clocks spanning over four orders of magnitude inside strict causal latency budgets, perceptual thresholds, and physical safety margins.

> **Prerequisites & Dual-Track Reading Guide**: This chapter spans **Gate 2b + 3** and assumes familiarity with Chapter 0 STFT, sampling theory, and elementary probability, Chapter 6 omni-modal spatiotemporal alignment, Chapter 8 audiovisual sync, Chapter 9 full-duplex barge-in, and Chapter 10 dual-brain Voice Agent orchestration. The **core spine** covers §19.1, §19.2, §19.4, and §19.5; on a first read you may skip `[★★ Advanced]` §19.3 and the collapsed extended exercises. The pure-NumPy kernel is re-exported by [`multiclock_avatar_vla.py`](../codes/chapters/ch18/core/multiclock_avatar_vla.py) (modularized into [`multiclock_sync.py`](../codes/chapters/ch18/core/multiclock_sync.py), [`avatar_rendering.py`](../codes/chapters/ch18/core/avatar_rendering.py), and [`gui_and_audiovla.py`](../codes/chapters/ch18/core/gui_and_audiovla.py)), 12 zero-GPU exercises run via [`chapter18_experiments.py`](../codes/chapters/ch18/chapter18_experiments.py), and 4 deterministic audition WAVs are exported by [`generate_ch18_audio.py`](../codes/chapters/ch18/examples/generate_ch18_audio.py).

> **Minimal Operational Metrics Box & Cross-Domain Glossary (Evaluation Red Lines in Chapter 15)**
>
> - **Lip-sync audio lead** $\Delta_{\mathrm{sync}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$ (unit `ms`): Positive means audio leads video; negative means audio lags video. A one-second clock check prevents sign mix-ups: if a plosive sounds at `1.00 s` ($t_{\mathrm{aud}}=1.00$) while lips open later at `1.04 s` ($t_{\mathrm{vid}}=1.04$), late minus early is `+40 ms`—larger timestamps mean later arrivals, so positive means **audio arrives first (audio lead)** and negative means **audio arrives late (audio lag)**. For example, audio `100 ms` late is $\Delta_{\mathrm{sync}}=-100\ \mathrm{ms}$ (script lag $\tau_{\mathrm{lag}} = t_{\mathrm{aud}} - t_{\mathrm{vid}} = -\Delta_{\mathrm{sync}} = +100\ \mathrm{ms}$). This matches Chapter 8 Eq. `(8-7)` ITU-R BT.1359 $[-125, +45]\ \mathrm{ms}$; close-up EBU R37 tightens it to $[-60, +40]\ \mathrm{ms}$.
> - **SyncNet error & confidence** $\mathrm{LSE\text{-}D}\ (\downarrow)$, $\mathrm{LSE\text{-}C}\ (\uparrow)$: Minimum mean Euclidean distance between audiovisual embeddings over candidate frame shifts, and the margin between median off-sync distance and that minimum. High $\mathrm{LSE\text{-}C}$ verifies beat lock only—it never replaces identity fidelity or human naturalness evaluation.
> - **Task Completion Rate** $\mathrm{TCR}\ (\uparrow)$: Fraction of contact-sensitive manipulation trials (occluded insertion, cap screwing, pouring) reaching physical end-state criteria (from Audio-VLA).
> - **Stopping distance & max safe speed** $d_{\mathrm{stop}}\ (\downarrow)$, $v_{\max}\ (\uparrow)$: Total travel from stop onset until arm velocity hits zero, and peak approach speed allowed within a safety clearance.
> - **Cross-domain terms**: **Blendshapes** are 52 facial muscle activation weights (e.g., `jawOpen=0.7`); **3DGS (3D Gaussian Splatting)** rasterizes hundreds of thousands of tinted translucent 3D ellipsoids in real time; **DOM / ARIA** denotes structured web or OS accessibility widget trees; **Action Chunking** emits `0.5–2 s` of continuous robot trajectory per policy pass.

### Chapter Highlights Quick Index (Topic → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures & Simulator | Experiments / Exercises |
|---|---|---|---|
| Multi-clock drift, resampling & shared-PTS lockstep muxing ([§19.1](#sec-19-1)) | Eqs. (19-1)–(19-3) | Fig. 136, Fig. 19-SVG | [`E19-01`](#e19-01), [`E19-03`](#e19-03) |
| Talking avatars, SyncNet, dual-anchor stability & duplex damping ([§19.2](#sec-19-2)) | Eqs. (19-4)–(19-11) | Fig. 78, Fig. 164, Sim-16 | [`E19-02`](#e19-02), [`E19-04`](#e19-04), [`E19-05`](#e19-05) |
| Active Speaker Detection (ASD), AV-ASR homophene limit & gestures ([§19.3](#sec-19-3)) | Eqs. (19-12)–(19-14) | — | [`E19-06`](#e19-06) |
| Live screen throttling & Voice-to-GUI confirmation gating ([§19.4](#sec-19-4)) | Eq. (19-15) | Fig. 137 | [`E19-07`](#e19-07), [`E19-08`](#e19-08) |
| Contact-acoustic Audio-VLA E-stop clearance & smart-glasses power ([§19.5](#sec-19-5)) | Eqs. (19-16)–(19-22) | Fig. 19-SVG, Fig. 79 | [`E19-09`](#e19-09)–[`E19-12`](#e19-12) |

---

<a name="sec-19-1"></a>

## 19.1 Unifying Thread: Multi-Clock Audio-Driven Synchronization Interfaces

Voice-only agents downsample cleanly from a single `16 kHz` or `24 kHz` audio clock. The moment an agent gains a face, a cursor, or a robotic arm, that single clock fractures into a heterogeneous clock mesh spanning nearly five orders of magnitude. Before reading the table, anchor its three metrics in plain language: under **Zero-Order Hold (ZOH)**, a `25 FPS` lip stream updates once every `40 ms` and freezes the previous pose in between, so the displayed mouth is at worst `40 ms` stale and on average `20 ms` behind reality (**staleness**); **jitter std** $T_k/\sqrt{12}$ measures the uneven staircase ripple, while **true RMS** $T_k/\sqrt{3}$ measures root-mean-square staleness. The table below summarizes six subsystems (audited in `E19-03`):

| Signal or Actuator Subsystem | Rate $f_k$ / Period $T_k$ | ZOH Worst Staleness | ZOH Jitter Std $T_k/\sqrt{12}$ | ZOH True RMS $T_k/\sqrt{3}$ | Core Physical Constraint |
|---|---|---|---|---|---|
| **Audio PCM Waveform** | `16,000–24,000 Hz` / `0.042–0.0625 ms` | `0.0625 ms` | `0.018 ms` | `0.036 ms` | Continuous pressure & vocal-tract resonance |
| **Neural Speech Codec Frames** | `12.5–50 Hz` / `20.0–80.0 ms` | `80.0 ms` | `23.094 ms` | `46.188 ms` | Semantic compression & low-bitrate AR |
| **Lip-Motion Latents** | `25–30 FPS` / `33.3–40.0 ms` | `40.0 ms` | `11.547 ms` | `23.094 ms` | Coarticulation & `[-60, +40] ms` window |
| **AR / 3DGS High-Refresh Render** | `60–90 FPS` / `11.1–16.7 ms` | `16.7 ms` | `4.811 ms` | `9.623 ms` | Headset `<20 ms` motion-to-photon comfort |
| **Cloud Screen / Video Sampling** | `0.3–10 FPS` / `100–3,333 ms` | `3,333 ms` | `962.25 ms` | `1,924.50 ms` | Visual token cost & context cap |
| **Embodied VLA / Servo Control** | `50 Hz` / `20.0 ms` (servo `1,000 Hz` / `1.0 ms`) | `20.0 ms` | `5.774 ms` | `11.547 ms` | Contact impedance & physical E-stop margin |

Wiring non-coprime clocks driven by independent crystal oscillators into one live pipeline exposes three fundamental problems: **Sampling Rate Offset (SRO) cumulative drift**, **causal phase lag during cross-rate resampling**, and **Presentation Timestamp (PTS) skew between fast and slow branches**.

<a name="sec-19-1-1"></a>

### 19.1.1 Cross-Clock Drift, Causal Resampling, and the Shared-PTS Muxing Law

A multi-clock audiovisual pipeline is an orchestra where every player carries a separate mechanical watch. Even a `100 ppm` mismatch (e.g., nominal `48,000 Hz` running at `48,004.8 Hz`) separates players by over a third of a second within one hour. When a slow player (`25 Hz` lip predictor) feeds a fast player (`90 Hz` renderer), repeating the last beat creates staircase stutter, while peeking at the next beat adds a full source frame of lookahead latency.

Let true elapsed master-clock time be $T$ (seconds), and let subsystem $k$ have crystal offset $\epsilon_k - \epsilon_{\mathrm{ref}}$ (`ppm`) relative to the audio master clock. Cumulative sync drift is:

$$\delta_{\mathrm{drift},k}(T) = T \cdot (\epsilon_k - \epsilon_{\mathrm{ref}}) \times 10^{-6}\ \mathrm{s} = 10^{-3}\,T\,(\epsilon_k - \epsilon_{\mathrm{ref}})\ \mathrm{ms} \tag{19-1}$$

Here nominal rate $f_k$ drops out cleanly: over true duration $T$, subsystem $k$ counts $N_k = T f_k (1 + \epsilon_k \times 10^{-6})$ ticks, so dividing by nominal $f_k$ yields local clock reading $T(1 + \epsilon_k \times 10^{-6})$, canceling $f_k$ identically. A camera crystal `+100 ppm` faster than the audio master drifts by **`360.0 ms`** over $T = 3{,}600\ \mathrm{s}$—`9×` the `+40 ms` EBU close-up limit. Positive drift overflows buffers and drops frames; negative drift triggers underruns, making Phase-Locked Loops (PLLs) or Asynchronous Sample Rate Conversion (ASRC) mandatory on long calls.

To resample slow stream $\mathbf{x}[m]$ (rate $f_{\mathrm{src}}$, period $T_{\mathrm{src}} = 1/f_{\mathrm{src}}$) onto fast timestamp $t_j$, locate the latest source frame $m_j = \lfloor t_j f_{\mathrm{src}} \rfloor$ and fractional in-frame progress $\eta_j = t_j f_{\mathrm{src}} - m_j \in [0, 1)$. Three standard resamplers copy the old frame (ZOH), extrapolate the previous slope (FOH), or wait one frame to interpolate linearly:

$$
\begin{aligned}
\hat{\mathbf{x}}_{\mathrm{ZOH}}(t_j) &= \mathbf{x}[m_j], & \text{lookahead} &= 0,\quad \bar{\tau}_{\mathrm{grp}} = \frac{1}{2 f_{\mathrm{src}}} \\
\hat{\mathbf{x}}_{\mathrm{FOH}}(t_j) &= \mathbf{x}[m_j] + \eta_j\bigl(\mathbf{x}[m_j] - \mathbf{x}[m_j - 1]\bigr), & \text{lookahead} &= 0,\quad \bar{\tau}_{\mathrm{grp}} = 0 \\
\hat{\mathbf{x}}_{\mathrm{lin}}(t_j) &= (1 - \eta_j)\,\mathbf{x}[m_j] + \eta_j\,\mathbf{x}[m_j + 1], & \text{lookahead} &= \frac{1}{f_{\mathrm{src}}},\quad \bar{\tau}_{\mathrm{grp}} = 0
\end{aligned} \tag{19-2}
$$

Here $\hat{\mathbf{x}}_{\mathrm{ZOH}}, \hat{\mathbf{x}}_{\mathrm{FOH}}, \hat{\mathbf{x}}_{\mathrm{lin}}$ denote zero-order hold, causal first-order extrapolation, and 1-frame lookahead linear interpolation, `lookahead` is algorithmic buffering delay, and $\bar{\tau}_{\mathrm{grp}}$ is mean group delay relative to source timestamps. One concrete hand check separates **lookahead** from **group delay**: suppose a `25 Hz` mouth-opening sequence takes `[0.2, 0.8, 0.2]` at `0 / 40 / 80 ms`, queried at midpoint $t_j = 60\ \mathrm{ms}$ ($m_j = \lfloor 0.06 \times 25 \rfloor = 1$, $\eta_j = 0.5$):

| Resampler | Formula at $t_j = 60\ \mathrm{ms}$ ($\eta_j = 0.5$) | Value | Wall-Clock Lookahead | Mean Group Delay $\bar{\tau}_{\mathrm{grp}}$ | Practical Diagnosis |
|---|---|---:|---:|---:|---|
| **ZOH (Hold)** | Copy `40 ms` frame `0.8` | `0.8` | `0 ms` | `20 ms` | Zero wait, but image lags reality by half a frame |
| **FOH (Causal)** | `0.8 + 0.5 × (0.8 - 0.2)` | **`1.1`** | `0 ms` | `0 ms` (on ramps) | Zero wait, but overshoots `[0, 1]` bounds at corners |
| **Lookahead Linear** | `0.5 × 0.8 + 0.5 × 0.2` | **`0.5`** | **`40 ms`** (1 frame) | **`0 ms`** | Waits for `80 ms` frame, yet aligns `60 ms` pose cleanly |

This table resolves the lookahead paradox: lookahead linear waits one extra wall-clock frame (`40.0 ms`) to read the next keyframe, yet its output `0.5` aligns tightly with original timestamp `60 ms` without shifting the waveform rightward, so $\bar{\tau}_{\mathrm{grp}} = 0$.

For uniform random phase $\eta \sim \mathcal{U}(0, 1)$, second moment $\mathbb{E}[\eta^2] = 1/3$ and variance $\mathrm{Var}(\eta) = 1/3 - 1/4 = 1/12$ give ZOH staleness $\tau_{\mathrm{stale}} = \eta T_{\mathrm{src}}$ a mean of $T_{\mathrm{src}}/2$, uncentered **true RMS** $T_{\mathrm{src}}/\sqrt{3}$, and zero-mean **jitter std** $\sigma_{\mathrm{ZOH}} = T_{\mathrm{src}}/\sqrt{12}$. With aligned starts and zero SRO, `25 → 90 Hz` (ratio `3.6`) cycles through an 18-beat discrete grid $0/18 \dots 17/18$:

| Phase Model (`25 Hz` Source, $T_{\mathrm{src}} = 40\ \mathrm{ms}$) | Mean (ms) | Jitter Std (ms) | True RMS (ms) |
|---|---:|---:|---:|
| Continuous uniform phase $\eta \sim \mathcal{U}(0, 1)$ | `20.000` | `11.547` | `23.094` |
| Co-started `25 → 90 Hz` discrete 18-beat periodic grid | `18.889` | `11.529` | `22.129` |

<details data-pdf-mode="open-compact"><summary>Deep Dive: FOH Corner Overshoot Counterexample and E19-03 Cross-Rate Resampling Audit</summary>

1. **Ramp vs. corner test**: On a smooth ramp $y(t)=2t$, FOH and lookahead linear have zero interior error. At a plosive lip-closure peak `[0.2, 0.8, 0.2]`, however, causal FOH extrapolates the old slope at $\eta=0.5$ to `1.1 > 1.0` (overshoot), whereas 1-frame lookahead linear stays smoothly bounded at `0.5`.
2. **`E19-03` zero-GPU audit**: Resampling a `2.5 Hz` mouth-opening curve from `25 Hz` to `90 Hz`, causal ZOH incurs RMSE **`0.1247`** and max frame jump **`0.3090`**; causal FOH lowers RMSE to **`0.06468`**; paying `40.0 ms` lookahead for linear interpolation cuts RMSE tenfold to **`0.01253`** and trims max jump to **`0.0858`**.

</details>

When fast audio and slow video converge at a WebRTC SFU (Selective Forwarding Unit), the **Shared-PTS Muxing Law** governs playback. Suppose first audio arrives at $t_{\mathrm{aud}}^{(0)}$, video requires $L_{\mathrm{la}}$ lookahead frames (at $f_v$) plus render time $\tau_{\mathrm{ren}}$, and network jitter takes $\tau_{\mathrm{net}}$. The muxer holds audio by $\tau_{\mathrm{hold}}^*$ so both streams dequeue on the same Presentation Timestamp (PTS):

$$\tau_{\mathrm{hold}}^* = \frac{L_{\mathrm{la}}}{f_v} + \tau_{\mathrm{ren}}, \qquad \bigl|\Delta_{\mathrm{sync}}^{\mathrm{mux}}\bigr| \le \frac{1}{2 f_v}, \qquad \mathrm{TTFA}_{\mathrm{AV}} = t_{\mathrm{aud}}^{(0)} + \tau_{\mathrm{hold}}^* + \tau_{\mathrm{net}} \tag{19-3}$$

Here $\tau_{\mathrm{hold}}^*$ is optimal audio hold buffering, $\Delta_{\mathrm{sync}}^{\mathrm{mux}}$ is bounded by half a video frame—because a discrete display refreshes once every $1/f_v$ seconds, rounding audio to the nearest tick misses by at most half a frame $1/(2f_v)$ (`20.0 ms` at `25 FPS`)—and $\mathrm{TTFA}_{\mathrm{AV}}$ is end-to-end audiovisual first-packet latency. In `E19-01` ($t_{\mathrm{aud}}^{(0)}=140\ \mathrm{ms}$, $L_{\mathrm{la}}=3$, $f_v=25\ \mathrm{FPS}$, $\tau_{\mathrm{ren}}=130\ \mathrm{ms}$, $\tau_{\mathrm{net}}=15\ \mathrm{ms}$), unbuffered TTS creates **`+250.0 ms`** audio lead; holding audio by $\tau_{\mathrm{hold}}^* = \mathbf{250.0\ \mathrm{ms}}$ pulls residual skew within `<= 20.0 ms` at $\mathrm{TTFA}_{\mathrm{AV}} = \mathbf{405.0\ \mathrm{ms}}$.

![Figure 136: Real-Time Avatar Multi-Clock Lock — 24 kHz Audio Master Clock, 12.5 Hz Speech Stream, 25–30 fps to 90 Hz Shared-PTS Lockstep Timeline, and PLL SRO Drift Guard](../figures_en/fig136_concept_avatar_multiclock_sync.png)

**Three Questions to Read Figure 136**:

- **(1) What invariant does the left dark-blue rail enforce?** The `24 kHz` hardware PCM oscillator serves as the sole PTS origin (driving the `12.5 Hz / 80 ms` speech stream); video never pulls audio, and WebRTC RTCP SR (Real-Time Control Protocol Sender Report timestamp packets) maps clocks uniformly on the client.
- **(2) How does the middle ruler's `80 ms` lock point relate to `E19-01`'s `250 ms`?** Video pays total render delay $\Delta_{\mathrm{render}} = L_{\mathrm{la}}/f_v + \tau_{\mathrm{ren}}$ while the audio hold queue adds equal $+\Delta_{\mathrm{render}}$ before lockstep release, followed by SLERP (spherical linear interpolation for smooth 3D head rotations without angle-averaging artifacts) upsampling to `90 Hz`; `80 ms` in the diagram is a minimal schematic example, whereas `E19-01` models `120 ms` lookahead plus `130 ms` render = `250.0 ms`.
- **(3) Why is the bottom PLL required?** Over `30 min`, each `1 ppm` clock skew accumulates `1.8 ms` drift; `+60 ppm` reaches `+108 ms` (`+20–+100 ppm` spans `+36–+180 ms`), blowing past the `+40 ms` EBU red line unless green PLL tracking clamps long-horizon skew inside tolerance.

> **Failure Boundary**: Eq. `(19-3)` holds only while render tail latency $\tau_{\mathrm{ren}}$ remains bounded and $\mathrm{TTFA}_{\mathrm{AV}}$ stays within conversational tolerance (`~1.0–1.5 s`). GPU contention spikes or uncompensated crystal drift quickly drain static hold buffers into frame drops or sync violations.

---

<a name="sec-19-2"></a>

## 19.2 Real-Time Audio-Driven Talking Avatars: Sync Windows, Rendering Lineages, and Paper Disambiguation

Adding a live face to Chapters 9 and 10's full-duplex Voice Agent requires clearing four engineering hurdles: **asymmetric psychoacoustic lip-sync windows**, **low latency with minute-scale drift stability**, **multi-GPU compute and four-layer open-source license walls**, and **natural listening and barge-in motion transitions**.

<a name="sec-19-2-1"></a>

### 19.2.1 ITU-R BT.1359 Asymmetric Tolerance Windows and SyncNet Contrasts

Sound travels through air at ~`343 m/s`, so someone clapping `20 m` away is heard ~`58.3 ms` after being seen; nature virtually never lets a plosive arrive before the lips move. Human perception is therefore far stricter about **audio leading video (positive)** than **audio lagging video (negative)**. Adopting the book-wide **ITU-R BT.1359 / EBU R37** audio-lead sign $\Delta_{\mathrm{sync}} = \Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}} = -\tau_{\mathrm{lag}}$ (identical to Chapter 8 Eq. `(8-7)` and [Appendix B §22.3.1](22_appendix-guide.md#sec-22-3-1)), the three tolerance bands are:

$$
\begin{aligned}
\text{Tight Avatar Window (EBU R37 / BT.1359 prod):} &\quad -60\ \mathrm{ms} \le \Delta_{\mathrm{sync}} \le +40\ \mathrm{ms} \\
\text{Detectability Threshold (ITU-R BT.1359-1):} &\quad -125\ \mathrm{ms} \le \Delta_{\mathrm{sync}} \le +45\ \mathrm{ms} \\
\text{Acceptability Limit (ITU-R BT.1359-1):} &\quad -185\ \mathrm{ms} \le \Delta_{\mathrm{sync}} \le +90\ \mathrm{ms}
\end{aligned} \tag{19-4}
$$

Here $\Delta_{\mathrm{sync}}$ denotes audio–video lead in `ms`: EBU R37 tightens source-side audio lag from `-125 ms` by `65 ms` to `-60 ms` to leave margin for downstream codecs and jitter. In `E19-01`, identical `60 ms` magnitudes split sharply: `-60 ms` lag sits comfortably inside the tight avatar band, whereas `+60 ms` lead violates both `+40 ms` and `+45 ms`; `-120 ms` lag ($\tau_{\mathrm{lag}} = +120\ \mathrm{ms}$) stays inside ITU `-125 ms` yet breaches the close-up avatar band by `60 ms`.

#### Core Equation 1: SyncNet Distance `LSE-D / LSE-C` and Sub-Frame Parabolic Refinement (`E19-02`)

**Intuition**: Slide two graduated rulers—lip frames and audio frames—past each other to find the integer shift where mouth motion matches speech most closely (`LSE-D`), measure how much deeper that valley sits than random misalignments (`LSE-C`), and fit a parabola across the three valley points to recover sub-millisecond timing.

Over integer shifts $s \in \{-S, \dots, +S\}$ and valid overlap indices $\Omega_s = \{t \colon 0 \le t < T,\; 0 \le t+s < T\}$, SyncNet and Wav2Lip (`arXiv:2008.10010`) compute mean Euclidean distance curve $d(s)$ and optimal shift $s^*$:

$$d(s) = \frac{1}{|\Omega_s|} \sum_{t \in \Omega_s} \bigl\|\mathbf{v}_t - \mathbf{a}_{t+s}\bigr\|_2, \qquad s^* = \arg\min_{s \in [-S, S]} d(s) \tag{19-5}$$

Here $\mathbf{v}_t, \mathbf{a}_t \in \mathbb{R}^D$ are 5-frame mouth visual embeddings and `200 ms` audio embeddings. Taking the margin from median off-sync distance (using the median rather than mean keeps the valley itself and edge outliers from skewing the background floor) defines `LSE-D` and `LSE-C`:

$$\mathrm{LSE\text{-}D} = d(s^*), \qquad \mathrm{LSE\text{-}C} = \mathrm{median}_{s \in [-S, S]} d(s) - d(s^*) \tag{19-6}$$

Here a smaller $\mathrm{LSE\text{-}D}$ denotes tighter lip–audio feature alignment at the optimal offset, while a larger $\mathrm{LSE\text{-}C}$ denotes a sharper synchronization valley above the off-sync floor. To break the `40 ms` frame grid, fit a U-shaped parabola through the valley and its two neighbors: if the right neighbor sits slightly lower than the left, the true minimum nudges right in proportion to left minus right; meanwhile, when audio lags by 3 frames we must shift audio right by $s^*=+3$ to realign it, so converting back to BT.1359's "lag is negative" convention adds a minus sign:

$$\delta^* = \frac{d(s^*-1) - d(s^*+1)}{2\bigl(d(s^*-1) - 2d(s^*) + d(s^*+1)\bigr)}, \qquad \hat{\Delta}_{\mathrm{sync}} = -\frac{s^* + \delta^*}{f_v}\times 1000\ \mathrm{ms} \tag{19-7}$$

| Symbol | Role | Plain Meaning | Dimension, Unit & Range |
|---|---|---|---|
| $\mathbf{v}_t,\ \mathbf{a}_t$ | Input | 5-frame mouth CNN visual embedding & `200 ms` MFCC audio embedding | $\mathbb{R}^D$, typically $\ell_2$-normalized |
| $s,\ S,\ \Omega_s$ | State | Candidate integer frame shift, search radius, and valid overlap indices | $s\in\{-S,\dots,+S\}$, typical $S=10\text{–}12$ |
| $d(s),\ s^*$ | Intermediate | Mean Euclidean distance curve and minimum-distance shift | $d(s)\ge 0$; $s^* > 0$ means audio lags video |
| $\mathrm{LSE\text{-}D},\ \mathrm{LSE\text{-}C}$ | Target | Minimum lip-audio distance (lower better) & confidence margin (higher better) | Dimensionless; random lips drive $\mathrm{LSE\text{-}C}\to 0$ |
| $\delta^*,\ f_v,\ \hat{\Delta}_{\mathrm{sync}}$ | Output | Parabolic sub-frame correction, video FPS, and recovered BT.1359 audio lead | $\delta^*\in[-0.5, 0.5]$ frame, $f_v=25\ \mathrm{FPS}$, `ms` |

> **30-Second Hand Check & `E19-02` Three-Regime Summary**: At $f_v = 25\ \mathrm{FPS}$ (`40 ms/frame`), a valley at $s^* = +3$ with $d(+2)=0.72, d(+3)=0.30, d(+4)=0.70$ gives $\delta^* = (0.72 - 0.70) / [2(0.72 - 0.60 + 0.70)] = 0.02 / 1.64 \approx +0.0122$ frames and $\hat{\Delta}_{\mathrm{sync}} = -(3 + 0.0122) \times 40 \approx \mathbf{-120.49\ \mathrm{ms}}$. Across `E19-02`'s three test regimes (`4.8 s / 25 FPS` unit-sphere embeddings):

| `E19-02` Test Regime | Locked Shift $s^*$ | Recovered Lead $\hat{\Delta}_{\mathrm{sync}}$ | `LSE-D` (Lower Better) | `LSE-C` (Higher Better) |
|---|---:|---:|---:|---:|
| **Case A · Zero-offset sync** | `0` | `0.00 ms` | **`0.0000`** | **`1.4062`** |
| **Case B · Noisy 3-frame lag** | `+3` | **`-119.83 ms`** (`0.17 ms` err) | `0.2977` | **`1.1015`** (hides lag!) |
| **Case C · Random mouth motion** | Arbitrary | Unaligned | `1.3664` | **`0.0313`** (collapsed) |

<details data-pdf-mode="open-compact"><summary>Derivation &amp; Proof: Three-Point Parabola, Sign Check, Limits, and E19-02 Verification</summary>

1. **Parabolic extremum**: Fitting $f(\delta)=a\delta^2+b\delta+c$ through $(-1, d_{-1}), (0, d_0), (+1, d_{+1})$ gives $c=d_0$, $b=(d_{+1}-d_{-1})/2$, and $a=(d_{-1}-2d_0+d_{+1})/2$; solving $f'(\delta^*)=2a\delta^*+b=0$ yields $\delta^* = (d_{-1}-d_{+1})/[2(d_{-1}-2d_0+d_{+1})]$.
2. **Sign and limits**: If the mouth opens at frame 10 (`400 ms`) and audio sounds at frame 13 (`520 ms`), $\mathbf{v}_{10}\approx\mathbf{a}_{10+3}$ selects $s^*=+3$, while physical lead $t_{\mathrm{vid}}-t_{\mathrm{aud}} = -120\ \mathrm{ms}$—explaining the minus sign. Interpolation applies only when strictly convex ($d_{-1}+d_{+1}>2d_0$), otherwise clamping $\delta^*=0$ within $[-0.5, 0.5]$. Noiseless sync gives $s^*=0,\ \mathrm{LSE\text{-}D}=0$; unrelated lips flatten the curve ($\mathrm{LSE\text{-}C}\to 0$).
3. **`E19-02` zero-GPU audit**: On `4.8 s / 25 FPS` unit-sphere embeddings, aligned sync records $\mathrm{LSE\text{-}D}=\mathbf{0.0}$, $\mathrm{LSE\text{-}C}=\mathbf{1.4062}$; 3-frame noisy lag locks $s^*=+3$ with $\hat{\Delta}_{\mathrm{sync}}=\mathbf{-119.83\ \mathrm{ms}}$ (`0.17 ms` error), distance `0.2977`, and high confidence **`1.1015`**; random lips raise distance to `1.3664` and collapse confidence to **`0.0313`**.

</details>

> **Failure Boundary**: `LSE-D` and `LSE-C` evaluate correlation at the *best shifted offset* $s^*$, so a constant `-120 ms` audio lag still reports **`LSE-C = 1.1015`** while visibly breaking close-up lip sync. Production gates must jointly verify $|\hat{\Delta}_{\mathrm{sync}}|$ window compliance, zero-shift distance $d(0)$, and close-up human spot checks.

![Figure 78: Unified ITU-R BT.1359 Audio-Lead Limits vs. Avatar Render Latency and SyncNet -120 ms Audio-Lag Blind-Spot Warning](../figures_en/fig78_ch17_lipsync_itu_bt1359.png)

**How to Read Figure 78**: The top banner fixes the sign convention `Negative = Audio Lag [-125 ms] | Positive = Audio Lead [+45 ms]`. Left panel `(a)` compares unbuffered extra video delay: `TaoAvatar (11.1 ms)`, `LivePortrait (18.0 ms)`, and `MuseTalk 1.5 (32.0 ms)` stay inside the `+40 ms` EBU green zone, `Ditto (45.0 ms)` touches the ITU ceiling, and `Avatar Forcing (~500 ms)` / `AvatarForcing (514 ms)` (two distinct papers; see §19.2.3 for disambiguation) require PTS hold muxing. Right panel `(b)` shows the `-120 ms` brown dash-dot curve maintaining a sharp valley (`LSE-C = 1.10`) despite sliding `60 ms` outside the green `[-60, +40] ms` tight window; the zero-shift curve includes realistic embedding noise (`LSE-D = 0.22` vs. `0.0` noiseless in `E19-02`).

> **Listen-First Box 19-A `[Real-Speech-Derived Audition]`: Lip-Sync Anchor vs. 120 ms Audio Lag (Shared Gain `1.1806`; Lower Volume First)**
>
> Both `2.56 s / 16 kHz` clips place identical `2.6 kHz` visual-opening clicks at `0.32 / 0.80 / 1.28 / 1.76 / 2.24 s` paired with five real Mandarin speech onsets sliced from `zh_male_clean.wav`:
>
> | Audition Clip | RMS / Peak (dBFS) | Sync Lead & Timestamps | Blind Listening Cue |
> |---|---:|---|---|
> | [`ch18_avatar_lipsync_anchor.wav`](../codes/chapters/ch18/audio/ch18_avatar_lipsync_anchor.wav) | $-16.780$ / $-1.412$ | $\Delta_{\mathrm{sync}}=0.0\ \mathrm{ms}$ (clicks & real Mandarin onsets coincide at `0.32..2.24 s`) | Clicks and speech onsets fuse cleanly inside `[-60, +40] ms` |
> | [`ch18_avatar_desync_lag120ms.wav`](../codes/chapters/ch18/audio/ch18_avatar_desync_lag120ms.wav) | $-16.835$ / $-1.412$ | $\Delta_{\mathrm{sync}}=-120.0\ \mathrm{ms}$ (real Mandarin speech delayed to `0.44..2.36 s`) | Audible click-then-gap-then-speech lag, `60 ms` past tight bound |

<a name="sec-19-2-2"></a>

### 19.2.2 Three Real-Time Avatar Tracks, 2026-12 Frontier Lineage, and Dual-Anchor Stability

Every talking avatar translates acoustic frames into pixels; the three tracks differ in their intermediate motion bridge and latency–expressiveness tradeoff:

- **Track 1 · 3D Mesh / 3DGS & Implicit Keypoints**: Predicts 52 Blendshapes, 3D Gaussian deformations (`40 ms` audio window + `5–10 ms` MLP + `11 ms` 90 FPS rasterization), or sparse keypoint warps—hitting `30–90 FPS` (`< 45 ms`) on a single GPU or headset, ideal for low-latency XR at the cost of large head turns and cloth/hair dynamics.
- **Track 2 · Cinema-Grade 2D Video Diffusion DiTs**: Drives full-frame video diffusion directly from audio with hair, torso gestures, and camera motion. As of **2026-12-25**, open anchors center on **`Wan2.2-S2V`** (14B MoE cinematic) and **`InfiniteTalk`** (sparse-keyframe unbounded dubbing), while closed leaders span **`OmniHuman 2.0`** (up to `5 min / 720p`), **`Kling Avatar 2.0`**, and **`HeyGen Avatar IV/V/6`**.
- **Track 3 · Streaming Diffusion & Full-Duplex Frontiers**: Uses block-autoregressive streaming, 1-step distillation, and dual-anchor temporal forcing to squeeze video diffusion into interactive calls and listening micro-expressions—though large open models (like 14B `Live Avatar`) carry multi-GPU serving requirements.

Three compact tables summarize the 2024–2026-12 landmarks across all three tracks:

**Table 19-1: Track 1 · 3D Mesh / 3DGS and Implicit-Keypoint Real-Time Pillars**

| System (Primary Source) | Core Mechanism | Real-Time Speed & Motion Scope | Best-Fit Scenario |
|---|---|---|---|
| **Audio2Face-3D-SDK** (`2508.16401`) | Audio to 3D facial Blendshapes & mesh animation (v3.0) | High-FPS real-time; Unreal/Maya native | Games, 3D avatar engines & asset pipelines |
| **TaoAvatar** (`2503.17032`) | Personalized clothed 3DGS template + distilled non-rigid MLP | **`90 FPS`** (Vision Pro); full-body 3D | AR/XR spatial computing ultra-low-latency interaction |
| **LivePortrait** (`2407.03168`) | Sparse implicit keypoints + stitching & retargeting neural render | Tens to >100 FPS; eyes, lips & expression | Single-GPU lightweight live portrait driving |
| **MuseTalk 1.5** (`2410.10122`) | Single-step frozen-VAE lower-face inpainting + sync/GAN loss | `30+ FPS` (V100); local mouth dubbing | Low-cost video dubbing & local lip repainting |
| **Ditto** (`2411.19509`) | Motion-space streaming DiT + neural warping (TensorRT ready) | Real-time streaming (`45.0 ms`); pose & emotion | Commercial WebRTC conversational talking heads |

**Table 19-2: Track 2 · 2026-12 Cinematic & Long-Horizon 2D Video Diffusion Pillars**

| System (Primary Source) | Mechanism & Openness | Horizon & Expressiveness | Best-Fit Scenario |
|---|---|---|---|
| **`Wan2.2-S2V`** (`2508.18621`) | Open **14B MoE** cinematic audio-to-video DiT (Tongyi Wan) | Half/full-body acting, dynamic cameras & singing | Open high-fidelity film & multi-scene character animation |
| **`InfiniteTalk`** (`2508.14033`) | Open sparse-keyframe streaming AV dubbing (MeiGen-AI) | Unbounded drift-free horizon; head & torso sync | Long-form whole-body dubbing & podcast lip sync |
| **`OmniHuman 2.0`** (builds on `1.5`, `2508.19209`) | ByteDance closed multimodal cognitive motion planning + DiT | Single-image up to **`5 min / 720p`** acting | Commercial narrative video & emotive performance |
| **`Kling Avatar 2.0`** (Kuaishou) | Closed spatiotemporal cascade + multi-character ID control | Up to `5 min`, multilingual lips & hand-object stability | Commercial ads, long takes & dual-character scenes |
| **`HeyGen Avatar IV/V/6`** (Commercial) | Single-photo & 30 s video digital twins + LiveAvatar LITE | Phoneme lip sync, micro-expressions, gestures & external audio | Enterprise marketing, localization & WebRTC agents |

Foundational 2024–2025 milestones also include `EMO / EMO2`, `Hallo3 / JoyHallo`, `Sonic`, `MEMO / FantasyTalking2`, and `EchoMimic V3` (indexed in Further Reading).

**Table 19-3: Track 3 · Streaming Diffusion and Full-Duplex Interactive Pillars**

| System (Primary Source) | Core Mechanism | Latency, FPS & Verified Hardware | Best-Fit Scenario |
|---|---|---|---|
| **VASA-1** (`2404.10667`) | Disentangled latent face dynamics & head pose (Microsoft closed) | Single RTX 4090, `512×512` online `40 FPS` (offline `45 FPS`) | Latent-space low-latency talking-head pioneer |
| **`Live Avatar`** (`2512.04677`) | Open 14B block-AR streaming diffusion using **TPP (Timestep-forcing Pipeline Parallelism)** + **RSFM (Rolling Sink Frame Mechanism)** | End-to-end `20 FPS` requires **`5×H800/H100`** cluster (not single-GPU real-time) | Cluster-scale streaming dialogue paired with Qwen-Omni |
| **Avatar Forcing** (`2601.00664`) | Causal diffusion forcing + label-free DPO (KAIST) | Block latency ~`500 ms`; dual speaking/listening cues | Social head prioritizing natural listening nods & turn-taking |
| **AvatarForcing** (`2603.14331`) | 1.3B 1-step sliding-window denoising + dual-anchor forcing (ZJU/Kling) | Single-GPU BF16 `34 ms/frame`; `480 ms` lookahead = `514 ms` (`0.51 s`) | Single-GPU high-throughput minute-scale drift-free streaming |

Dyadic and commercial live ecosystems further include `PersonaLive`, `INFP`, `DualTalk`, and Meta `Seamless Interaction`. Commercial WebRTC endpoints—Beyond Presence (~`100 ms`), Tavus CVI Phoenix-4/4.5 (~`134 ms`), and HeyGen LiveAvatar LITE—add speech and network hops for ~`1.0–2.1 s` end-to-end RTT.

> **Four-Layer Open-Source License & Compute Compliance Checklist (See Chapter 15 §15.5 & `HB-06` entry `L25`)**: A root MIT or Apache-2.0 badge does not clear the full pipeline. Audit four frequent traps before shipping: (1) **`LivePortrait`** (MIT) and **`Ditto`** (Apache-2.0) embed **InsightFace** detectors restricted to non-commercial academic use—swap in Apache-2.0/MIT detectors (e.g., MediaPipe or in-house models) for production; (2) **`Audio2Face-3D-SDK`** (`2508.16401`) weights fall under the **NVIDIA Open Model License** (`L25`); (3) **`Sonic`** carries non-commercial/AFL-3.0 terms, and `Hallo3`, `MuseTalk 1.5`, `EchoMimic V3`, `Wan2.2-S2V`, and `InfiniteTalk` all require checking bundled Whisper, SD-VAE, or base video licenses; (4) when evaluating **`Live Avatar`** (14B), verify its **`5×H800/H100`** cluster requirement rather than assuming single-GPU speed.

#### Core Equation 2: Dual-Anchor Temporal Forcing Drift Contraction and PTS Lock (`E19-04`)

**Intuition**: Asking an artist to copy each portrait only from the previous sketch causes identity to wander off like a random walk within dozens of frames. Tying every step back to frame 0 acts like an elastic tether pulling the brush toward the reference face, trapping drift inside a tiny steady circle even across hours.

Let frame-$t$ latent identity drift be $\mathbf{e}_t \in \mathbb{R}^D$, with per-step zero-mean i.i.d. denoising noise $\boldsymbol{\varepsilon}_t \sim \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I}_D)$. Under anchor-free open-loop autoregression, variance grows linearly without bound:

$$\mathbf{e}_{t} = \mathbf{e}_{t-1} + \boldsymbol{\varepsilon}_t = \sum_{j=1}^{t} \boldsymbol{\varepsilon}_j \implies \mathbb{E}\!\left[\frac{1}{D}\|\mathbf{e}_t\|_2^2\right] = t\,\sigma^2, \qquad \mathrm{RMSE}_{\mathrm{AR}}(t) = \sigma\sqrt{t} \tag{19-8}$$

Here $\mathrm{RMSE}_{\mathrm{AR}}(t)$ denotes the per-dimension root-mean-square drift error at frame $t$. Why do positive and negative errors fail to cancel out? Think of a drunkard's walk: left and right steps average to `0`, yet independent step variances only add ($t\sigma^2$), so typical distance from home grows unboundedly as $\sigma\sqrt{t}$.

To sustain minute-scale streaming, `Live Avatar` pins the frame-0 reference permanently inside its attention KV cache via **RSFM (Rolling Sink Frame Mechanism)** while hiding latency across GPUs with **TPP**, and `AvatarForcing` enforces dual-anchor KV conditioning so every new frame must glance back at frame 0. Pulling latent state $\mathbf{x}_t$ toward reference $\mathbf{x}_0$ by fraction $\alpha\in(0, 1)$ writes $\mathbf{x}_t = (1-\alpha)\mathbf{x}_{t-1} + \alpha\mathbf{x}_0 + \boldsymbol{\varepsilon}_t$; subtracting $\mathbf{x}_0$ from both sides yields a contracting recursion for drift $\mathbf{e}_t = \mathbf{x}_t - \mathbf{x}_0$:

$$\mathbf{e}_t = \mathbf{x}_t - \mathbf{x}_0 = (1 - \alpha)\,\mathbf{e}_{t-1} + \boldsymbol{\varepsilon}_t = \sum_{j=1}^{t} (1 - \alpha)^{t-j}\,\boldsymbol{\varepsilon}_j \tag{19-9}$$

Here $(1 - \alpha)$ denotes the per-step retention factor for historical drift, pulling deviations back toward the reference manifold at every step. Evaluating the second moment using independent zero-mean noise and summing the geometric series yields a finite steady-state variance ceiling:

$$\mathbb{E}\!\left[\frac{1}{D}\|\mathbf{e}_t\|_2^2\right] = \sigma^2 \sum_{k=0}^{t-1} (1 - \alpha)^{2k} = \sigma^2\,\frac{1 - (1 - \alpha)^{2t}}{1 - (1 - \alpha)^2} \;\xrightarrow{t \to \infty}\; \frac{\sigma^2}{2\alpha - \alpha^2} \tag{19-10}$$

| Symbol | Role | Plain Meaning | Dimension, Unit & Range |
|---|---|---|---|
| $\mathbf{e}_t,\ D$ | State | Latent drift relative to frame-0 identity manifold & dimension | $\mathbf{e}_t\in\mathbb{R}^D$, `E19-04` uses $D=8$ |
| $\boldsymbol{\varepsilon}_t,\ \sigma$ | Noise | Zero-mean isotropic per-step denoising truncation noise & std | $\boldsymbol{\varepsilon}_t\sim\mathcal{N}(\mathbf{0},\sigma^2\mathbf{I}_D)$, `E19-04` uses $\sigma=0.025$ |
| $\alpha$ | Control | Reference-anchor pullback strength (retaining fraction $1-\alpha$) | $\alpha\in(0, 1)$, `E19-04` uses $\alpha=0.18$ |
| $\mathrm{RMSE}_{\mathrm{AR}}(t)$ | Target | Theoretical per-dim RMS drift under open-loop AR at frame $t$ | Diverges as $\sigma\sqrt{t}$ |
| $\sigma_\infty = \sigma/\sqrt{2\alpha-\alpha^2}$ | Target | Bounded steady-state RMS drift under dual-anchor forcing | Finite constant; pairs with Eq. `(19-3)` PTS lock |

> **30-Second Hand Check**: At `25 FPS` for `60 s` ($t = 1{,}500$), $\sigma = 0.025$, and $\alpha = 0.18$: open-loop AR drifts to $\mathrm{RMSE}_{\mathrm{AR}}(1500) = 0.025\sqrt{1500} \approx \mathbf{0.9682}$, whereas dual-anchor forcing converges to $\sigma_\infty = 0.025/\sqrt{2(0.18)-0.18^2} = 0.025/\sqrt{0.3276} \approx \mathbf{0.0437}$—a **`22.17×`** theoretical drift compression.

<details data-pdf-mode="open-compact"><summary>Derivation &amp; Proof: Geometric Series, Degenerate Limits, and E19-04 Monte Carlo Verification</summary>

1. **Variance sum**: Independence zeroes cross-terms, giving $\mathbb{E}[\|\mathbf{e}_t\|_2^2/D] = \sigma^2 \sum_{k=0}^{t-1} r^k$ with $r=(1-\alpha)^2 \in (0,1)$. Applying $(1-r^t)/(1-r)$ and expanding $1-(1-\alpha)^2 = 2\alpha-\alpha^2$ produces Eq. `(19-10)`.
2. **Limits**: As $\alpha\to 0^+$, $(1-\alpha)^{2k}\to 1$, recovering unbounded $t\sigma^2$; as $\alpha\to 1^-$, steady error hits its floor $\sigma$, but pose freezes onto the reference frame.
3. **`E19-04` Monte Carlo check**: Across 64 trials (`seed = 1704`) at `1,500` frames, open-loop AR reaches **`1.0049`** (vs. `0.9682` theory) while dual-anchor stays pinned at **`0.0446`** (vs. `0.0437` theory)—a **`22.51×`** empirical reduction.

</details>

> **Failure Boundary**: Eq. `(19-10)` assumes target poses stay near the reference viewpoint; large side turns, standing up, or abrupt lighting shifts under overly stiff $\alpha$ cause frontal ghosting, requiring dynamic local keyframe anchors (such as `InfiniteTalk`'s sparse keyframes).

![Figure 164: 60-Second Open-Loop Avatar Drift Divergence vs. Dual-Anchor Temporal Forcing Steady-State Convergence and Three-Paradigm Latency-Fidelity Comparison](../figures_en/fig164_ch18_avatar_drift_and_paradigms.png)

**How to Read Figure 164**: Panel `(a)` contrasts 60-second (`1,500`-frame) open-loop variance diverging linearly to `0.9375` (RMSE `0.9682`) against bounded dual-anchor curves for $\alpha \in \{0.05, 0.15, 0.35\}$; the plot annotates $\alpha = 0.15$ (**`416.25×`** variance / **`20.4×`** RMSE compression), while our hand check and `E19-04` use slightly stronger $\alpha = 0.18$ (**`22.17×`** theoretical RMSE compression). Panel `(b)` maps 3DGS, keypoint/inpainting, and streaming DiTs across first-frame latency (`40 ms` EBU red line vs. `AvatarForcing` `514 ms`) and whole-body expressiveness.

<a name="sec-19-2-3"></a>

### 19.2.3 Near-Homonymous Paper Disambiguation and Full-Duplex Barge-In Raised-Cosine Damping

Early 2026 produced two nearly identically titled avatar papers—never conflate them:

| Comparison Axis | *Avatar Forcing* (with space) | *AvatarForcing* (no space) |
|---|---|---|
| **Primary Source & Lab** | **`arXiv:2601.00664`** (CVPR 2026); KAIST / NTU / DeepAuto | **`arXiv:2603.14331`** (2026-03); ZJU / BUPT / Tsinghua / Kling |
| **Core Bottleneck** | Unidirectional avatars freeze awkwardly while listening | Multi-step diffusion is slow and drifts over minutes |
| **Core Mechanism** | Causal diffusion forcing (~`500 ms`) + label-free DPO | 1.3B 1-step local future sliding window (`34 ms/frame`) + dual anchors |
| **Complementary Role** | **Duplex social presence** (natural listening & turn-taking) | **Streaming render engine** (1-step minute-scale stability) |

Inside a full-duplex call, avatars typically break in two moments: **listening** and **barge-in**. Static 3-second nodding loops ignore user pauses, scoring only **`-0.0153`** cross-correlation with user phrase boundaries in `E19-05`, whereas causal prosody-driven nodding (`200 ms` lag) reaches **`0.4803`**.

During barge-in, audio mutes in `< 50 ms`, yet `4–12` pre-rendered frames often remain queued. Dropping the queue causes a visible jaw snap, while draining it causes hundreds of milliseconds of silent chewing. The production solution blends speaking and listening motion latents across $K$ frames ($K=3 \Rightarrow 120\ \mathrm{ms}$) using interior progress $u_k = k / (K+1)$ (for $K=3$, the exact quartiles `0.25, 0.50, 0.75` bridging speaking and listening cleanly) and a **$C^1$ raised-cosine weight** $w(u) = \tfrac{1}{2}(1 - \cos(\pi u))$ ("$C^1$" means even velocity is continuous, hitting zero speed at both ends without twitching):

$$\mathbf{m}(t_{\mathrm{int}} + k - 1) = \bigl(1 - w(u_k)\bigr)\,\mathbf{m}_{\mathrm{spk}}(t_{\mathrm{int}} + k - 1) + w(u_k)\,\mathbf{m}_{\mathrm{lst}}(t_{\mathrm{int}} + k - 1) \tag{19-11}$$

Here $t_{\mathrm{int}}$ is the barge-in frame and $\mathbf{m}_{\mathrm{spk}}, \mathbf{m}_{\mathrm{lst}}$ are speaking and listening latent trajectories. Because $w'(u)=\frac{\pi}{2}\sin(\pi u)$ vanishes at $u\in\{0,1\}$, `E19-05` compares all three barge-in policies as follows:

| Barge-In Policy (`25 FPS`, 8 Queued Frames) | Silent-Chew Duration | Peak Velocity | Peak Acceleration | Perceptual Diagnosis |
|---|---:|---:|---:|---|
| **Hard cut (drop queued frames)** | **`0.0 ms`** | `0.5713` | `0.5718` | Instant jaw snap with visible twitch |
| **Drain queue (play all 8 frames)** | `320.0 ms` | Smooth | Smooth | Mouth keeps moving silently for ~`1/3 s` |
| **`120 ms` raised-cosine ($K=3$)** | **`60 ms` half-decay** | **`0.2987`** (`1.91×` lower) | **`0.1527`** (`3.74×` lower) | Zero endpoint speed, natural lip closure |

> **10-Second Hand Check & Boundary ($K=3$)**: For $K=3$ (`120 ms` at `25 FPS`), $u_k \in \{0.25, 0.50, 0.75\}$ gives weights $w = \{0.1464,\ 0.5000,\ 0.8536\}$. Closing from $m_{\mathrm{spk}}=0.80$ to $m_{\mathrm{lst}}=0.00$ glides smoothly through `0.683 → 0.400 → 0.117 → 0.00`. **Boundary**: Too small a $K$ ($K=1$) keeps a twitchy snap; too large ($> 250\ \mathrm{ms}$) restores silent chewing; and linear convex blending assumes a locally flat latent space—large head rotations require SLERP.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim16_av_lipsync_estop.html?lang=en&embed=1" data-sim-title="Sim-16 Kernel Lab: Cross-Rate Resampling Lip-Sync Lock & Embodied Voice E-Stop Clearance">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-16 Kernel Lab — Cross-Rate Resampling Lip-Sync Lock &amp; Embodied Voice E-Stop Clearance
      <span class="sim-embed-sub">Load on demand · Tab 1 drags the ITU/EBU lip-sync offset slider (up to +250 ms) with silent-safe audiovisual pulse demo; Tab 2 toggles 25→90 Hz resampling modes and contrasts VoiceGuard local E-stop braking clearance against a 1.0 s action-chunk stall</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Standalone Full-Screen Version**: [Micro-Simulator Sim-16: Cross-Rate Resampling Lip-Sync Lock & Embodied Voice E-Stop Clearance](../assets/readme/lab/sim16_av_lipsync_estop.html?lang=en) (zero-install offline browser app).

---

<a name="sec-19-3"></a>

## 19.3 `[★★ Advanced]` Audiovisual Perception and Co-Speech Gestures: ASD, AV-ASR, and Torso Coordination

On the perception side, vision feeds back into audio front ends to resolve multi-talker ambiguity ("who is speaking?") and rescue intelligibility at severe noise levels.

<a name="sec-19-3-1"></a>

### 19.3.1 Core Equation 3: Active Speaker Detection (ASD) Bayesian Fusion and Information Gain (`E19-06`)

**Intuition**: With three people in frame, a single microphone knows someone is talking but cannot tell whom to answer. Correlating each person's lip-opening envelope with speech loudness collapses a uniform 1-in-3 guess straight onto the true talker.

Given $M$ visible faces, audio VAD speech probability $p_{\mathrm{vad}} \in [0, 1]$, per-face lip-audio correlation scores $c_m$, and temperature $T_{\mathrm{temp}} > 0$, define visual attribution weights $w_m = \exp(c_m / T_{\mathrm{temp}}) / \sum_{j=1}^M \exp(c_j / T_{\mathrm{temp}})$, speaker posterior, and Shannon information gain:

$$P(\text{speaker} = m \;\vert\; \mathbf{a}, \mathbf{V}) = p_{\mathrm{vad}} \cdot \frac{\exp(c_m / T_{\mathrm{temp}})}{\sum_{j=1}^{M} \exp(c_j / T_{\mathrm{temp}})}, \qquad \Delta H_{\mathrm{ASD}} = H_{\mathrm{prior}} - H_{\mathrm{post}} = \log_2 M - \left(-\sum_{m=1}^{M} w_m \log_2 w_m\right) \tag{19-12}$$

| Symbol | Role | Plain Meaning | Dimension, Unit & Range |
|---|---|---|---|
| $\mathbf{a},\ \mathbf{V},\ M$ | Input | Acoustic features, visible face tracks, and face count in frame | Integer $M \ge 1$ (`E19-06`: $M=3$) |
| $p_{\mathrm{vad}}$ | Input | Audio-only global voice activity probability | Scalar $\in [0, 1]$ (`E19-06`: `0.92`) |
| $c_m$ | State | Short-window lip-envelope to speech-energy correlation for face $m$ | Scalar (`E19-06`: `(0.08, 0.78, 0.14)`) |
| $T_{\mathrm{temp}}$ | Control | Softmax sharpening temperature (smaller is sharper) | $T_{\mathrm{temp}} > 0$ (`E19-06`: `0.18`) |
| $w_m,\ \Delta H_{\mathrm{ASD}}$ | Target | Visual speaker weights and uncertainty reduction (information gain) | $\sum w_m = 1$, $\Delta H_{\mathrm{ASD}}\in[0, \log_2 M]$ in `bits` |

> **30-Second Hand Check**: With $M=3$, $p_{\mathrm{vad}}=0.92$, $c=(0.08, 0.78, 0.14)$, and $T_{\mathrm{temp}}=0.18$: audio alone splits probability evenly at `0.92 / 3 = 0.3067` (prior entropy $\log_2 3 \approx 1.5850\ \mathrm{bits}$). Scaled logits $c/T_{\mathrm{temp}} \approx (0.4444, 4.3333, 0.7778)$ produce $w=(0.0195, 0.9533, 0.0272)$, lifting face 2's posterior to $0.92\times 0.9533 = \mathbf{0.8770}$, dropping posterior entropy to `0.3182 bits`, and delivering **`1.2668 bits`** of attribution gain.

<details data-pdf-mode="open-compact"><summary>Derivation &amp; Proof: Entropy Reduction, Limits, and Trimodal Array Extension</summary>

1. **Entropy gain**: Uniform prior entropy $H_{\mathrm{prior}} = \log_2 M$ minus visual posterior entropy $H_{\mathrm{post}} = -\sum_{m=1}^M w_m\log_2 w_m$ yields $\Delta H_{\mathrm{ASD}} = \log_2 M + \sum_m w_m\log_2 w_m$.
2. **Limits & DOA fusion**: When all $c_m$ tie (masks or turned backs), $w_m = 1/M$ and $\Delta H_{\mathrm{ASD}} = 0$, falling back cleanly to audio alone. Adding Chapter 18's array DOA log-likelihood into the numerator upgrades attribution to joint "azimuth + lip motion + voiceprint" locking.

</details>

> **Failure Boundary**: Masks, extreme side profiles, or off-camera talkers collapse $c_m$, causing Eq. `(19-12)` to misattribute off-screen speech to a smiling on-screen bystander unless gated by a minimum correlation floor and Chapter 18 DOA cross-checks.

<a name="sec-19-3-2"></a>

### 19.3.2 Audiovisual ASR (AV-ASR) Homophene Ceiling and Co-Speech Gestures

Between `-10` and `+5 dB` SNR, fusing lip video rescues intelligibility because visual cues ignore acoustic noise—yet hits an anatomical **homophene ceiling**: bilabials `/p, b, m/` look identical externally while voicing and velar opening remain hidden inside the vocal tract. Modeling noise-induced excess error via a smooth Sigmoid $p_{\mathrm{exc}}(\gamma) = [1 + \exp(\beta_{\mathrm{snr}}(\gamma - \gamma_0))]^{-1}$ (approaching `1` at $-\infty$ and `0` at $+\infty$), with clean floor $p_{a0}$ and visual homophene limit $p_{\mathrm{vis}}\in(p_{a0}, 1)$, audio-only and audiovisual WER curves follow:

$$\mathrm{WER}_{\mathrm{A}}(\gamma) = p_{a0} + (1 - p_{a0})\,p_{\mathrm{exc}}(\gamma), \qquad \mathrm{WER}_{\mathrm{AV}}(\gamma) = p_{a0} + (p_{\mathrm{vis}} - p_{a0})\,p_{\mathrm{exc}}(\gamma) \tag{19-13}$$

Here $\gamma$ is SNR (`dB`), and $\gamma_0, \beta_{\mathrm{snr}}$ set curve midpoint and slope. As $\gamma\to-\infty$, $\mathrm{WER}_{\mathrm{A}}\to 1$ while $\mathrm{WER}_{\mathrm{AV}}\to p_{\mathrm{vis}}$. Setting both curves to target WER $e^*\in(p_{a0}, p_{\mathrm{vis}})$ gives $p_{\mathrm{exc}}^{\mathrm{A}} = \frac{e^*-p_{a0}}{1-p_{a0}}$ and $p_{\mathrm{exc}}^{\mathrm{AV}} = \frac{e^*-p_{a0}}{p_{\mathrm{vis}}-p_{a0}}$; inverting the Sigmoid via $\gamma = \gamma_0 + \frac{1}{\beta_{\mathrm{snr}}}\ln\frac{1-p_{\mathrm{exc}}}{p_{\mathrm{exc}}}$ and subtracting $\gamma_{\mathrm{A}} - \gamma_{\mathrm{AV}}$ yields the effective SNR gain:

$$\Delta \mathrm{SNR}_{\mathrm{eff}}(e^*) = \frac{1}{\beta_{\mathrm{snr}}}\left(\ln\frac{1 - e^*}{e^* - p_{a0}} - \ln\frac{p_{\mathrm{vis}} - e^*}{e^* - p_{a0}}\right) = \frac{1}{\beta_{\mathrm{snr}}}\ln\frac{1 - e^*}{p_{\mathrm{vis}} - e^*} \tag{19-14}$$

Here $e^*$ denotes the target WER, which is defined on the interval $p_{a0} < e^* < p_{\mathrm{vis}}$. In `E19-06` ($p_{a0}=0.03, p_{\mathrm{vis}}=0.36, \gamma_0=-2\ \mathrm{dB}, \beta_{\mathrm{snr}}=0.30$), `-5 dB` noise pushes audio-only WER to **`71.96%`**, while AV-ASR cuts it to **`26.46%`** (**`+5.36 dB`** effective gain at `20%` WER). At `-15 dB`, however, AV-ASR plateaus at **`35.35%`**, pinned against the `36%` homophene wall. For full-body expressiveness, `EMO2`, `EchoMimic V2/V3`, `OmniHuman-1.5/2.0`, and `Wan2.2-S2V` elevate rhythmic beat waving into context- and emotion-aligned gesturing.

---

<a name="sec-19-4"></a>

## 19.4 Live Camera / Screen Streams and Voice-to-GUI Agents

The second multi-clock interaction puts video on the *input* side: sustaining a `16–24 kHz` live voice conversation while thriftily sampling high-resolution screens and safely executing multi-second UI click chains.

<a name="sec-19-4-1"></a>

### 19.4.1 Live Screen-Sharing Ecosystem (2026-12-25) and Adaptive Frame Throttling

Streaming raw `30 FPS` screen video (`258` visual tokens/frame) to the cloud burns `464,400` tokens per minute, shattering both context and budgets. As of **2026-12-25**, cloud and edge platforms have converged on "low-FPS adaptive sampling + proactive silence + context caching or session billing":

| Platform / Model (Verified 2026-12-25) | Audiovisual Architecture & Pricing | Throttling & Proactivity Mechanism |
|---|---|---|
| **Google `gemini-live-1` / `gemini-4-live`** | `gemini-live-1` (`2026-12-16`) offers **95% implicit caching**, ~**`0.015 USD/min`** at `1 FPS` video; `gemini-live-duplex-1` full-duplex AV ~`0.105 USD/min`; `gemini-4-live` `0.39 s` TTFA / ~`0.023 USD/min` | Default `1 FPS` (~`258–300 tok/frame`) with context compression; **Proactive Video / Audio** decides when to stay silent |
| **OpenAI `gpt-live-1.2`** | Released `2026-12-18` with native full-duplex audio + live video/screen: **`0.07 USD/min`** AV (`0.05 USD/min` audio-only, **`0.02 USD/min`** standby; backend LLM billed separately) | Per-second session billing; app state machine must transition into standby or gate via edge change detection |
| **`MiniCPM-o 4.5`** (`2604.27393`) | Open 9B on-device full-duplex omni (`< 12 GiB` RAM; SigLIP2 + Whisper + Qwen3-8B + CosyVoice2) | Spatiotemporal token compression sustains up to **`10 FPS`** local video and proactive monitoring at zero cloud cost |
| **`MoshiVis` / `Qwen-Live-Harness`** | `MoshiVis` (`2503.15633`) grafts a streaming vision adapter onto Moshi 7B; `Qwen-Live-Harness` (`2609.25611`) unifies live screen streams & `Qwen-MM-Plugins` | Freezes duplex audio clocks while caching visual features, or standardizes context compression & multimodal tools |
| **LiveKit Agents / Vision Agents** | Open WebRTC SFU edge orchestration; Vision Agents achieves `<500 ms` transport with local YOLO/pose pre-gating | Classic **`1.0 / 0.3 FPS`** active/idle adaptive sampling passing through `proactivity=True` |

Given duration $T$ (s), active ratio $\rho_{\mathrm{act}}\in[0,1]$, active/idle rates $f_{\mathrm{act}}, f_{\mathrm{idle}}$, and $N_{\mathrm{tok}}$ tokens/frame, effective FPS, savings relative to fixed $f_{\mathrm{fix}}$, and total visual tokens are:

$$f_{\mathrm{eff}} = \rho_{\mathrm{act}}\,f_{\mathrm{act}} + (1 - \rho_{\mathrm{act}})\,f_{\mathrm{idle}}, \qquad R_{\mathrm{save}} = 1 - \frac{f_{\mathrm{eff}}}{f_{\mathrm{fix}}}, \qquad N_{\mathrm{vis}} = T\,f_{\mathrm{eff}}\,N_{\mathrm{tok}} \tag{19-15}$$

Here $f_{\mathrm{eff}}$ denotes the weighted effective frame rate (`FPS`), $R_{\mathrm{save}}$ denotes the token reduction ratio relative to a fixed frame rate, and $N_{\mathrm{vis}}$ denotes total visual tokens per hour.

In `E19-07` (`1 h`, $N_{\mathrm{tok}}=258$, teaching rate `1.00 USD / 1M` tokens), fixed `1.0 FPS` and `5.0 FPS` burn `928,800` and `4,644,000` tokens. Adaptive `1.0 / 0.3 FPS` sampling trims costs sharply (pair with **drop-oldest-keep-newest** under congestion to prevent stale-frame hallucination):

| Active Ratio $\rho_{\mathrm{act}}$ | Effective FPS | Frames / Hour | Visual Tokens / Hour | Savings vs. `1 / 5 FPS` | Teaching Cost (USD) |
|---:|---:|---:|---:|---|---:|
| `0%` (all idle) | `0.300 FPS` | `1,080` | `278,640` | `70.0%` / `94.0%` | `0.2786` |
| `25%` (typical office) | `0.475 FPS` | `1,710` | `441,180` | `52.5%` / `90.5%` | `0.4412` |

<a name="sec-19-4-2"></a>

### 19.4.2 End-to-End Voice-to-GUI (`UITron-Speech`), Hybrid Grounding, and Confirmation Gating

When an agent operates software by voice, conversational latency (`300–800 ms`) clashes with multi-page UI execution (`5–30 s`). Frontier models and production orchestration converge along two complementary paths:

- **End-to-end speech + screenshot GUI agents (`UITron-Speech`)**: Cascading ASR into a visual GUI agent fails whenever proper nouns or accents mis-transcribe. **`UITron-Speech`** (`arXiv:2506.11127`, Meituan / ZJU / HIT) takes raw speech and screenshots jointly inside an omni-modal backbone to predict GUI actions directly, using staged grounding–planning training and mixed-instruction strategies to eliminate cascade error propagation.
- **Four production orchestration laws (bridging Chapter 10's `Gander` dual-system decoupling)**: (1) **DOM / accessibility tree first, pixel coordinates as fallback**; (2) **asynchronous narrate-while-acting** (`Observe → Orient → Act → Verify` in background while voice narrates progress); (3) **in-flight barge-in and reversible compensation rollback** (canceling pending steps and reversing completed reversible steps); (4) **hard voice confirmation gate on irreversible writes** (payments, database deletes, sending emails).

| Grounding Channel | Interfaces | Step Latency & Stability | Best-Fit Target & Fallback |
|---|---|---|---|
| **Structured DOM / A11y Tree** | Playwright DOM, ARIA, macOS AX / Windows UIA | `0.2–0.6 s`; near-deterministic node lock, low tokens | Standard web forms & native OS widgets (primary) |
| **Visual Pixel Grounding** | Screenshot $\to$ grounding model `(x, y)` coordinates | `1.0–2.5 s`; sensitive to DPI scaling & popups | Custom `<canvas>` & remote desktops (fallback only) |

In `E19-08`'s four-step invoice flow—Step 1 open dashboard (DOM, reversible, `0.45 s`), Step 2 filter Q3 (DOM, reversible, `0.35 s`), Step 3 export button on canvas (pixel fallback, reversible, `1.40 s`), Step 4 submit bank wire (DOM, **irreversible**, `0.40 s`): without voice approval, execution pauses at `2.20 s` before Step 4; with approval, full runtime is **`2.60 s`** (3 DOM steps = `1.20 s`, single pixel step = **`1.40 s` / `53.8%`**); interrupting at `t = 1.10 s` cancels Steps 3–4 and emits reverse rollback plan `[Step 2, Step 1]`.

![Figure 137: Screen Voice-to-GUI Digital Confirm Gate & Smart-Glasses Power Comparison vs. Embodied Audio-VLA Illustrative Local Detection Budget (<50 ms)](../figures_en/fig137_concept_voice_gui_audiovla.png)

**How to Read Figure 137**: Top panel `(a)` traces `"Pay 200 yuan for me"` passing an `8%` on-device gate (`92%` redundant frames dropped) into cloud GUI planning, halting at the red **digital confirmation gate**, alongside smart-glasses power (`770 mWh` battery: always-on `1,655 mW` / `27.9 min` breaches the `800 mW` thermal cap, whereas gated `321 mW` reaches `143.9 min`, **`5.16×`** runtime). Bottom panel `(b)` depicts an embodied Audio-VLA local E-stop bypass decoupled from `5–10 Hz` semantic VLA and `50–200 Hz` servo loops (`< 50 ms` schematic local detector vs. `E19-10`'s `35 ms` detect + `20 ms` frame + `10 ms` bus = `65 ms` teaching reaction budget).

---

<a name="sec-19-5"></a>

## 19.5 Embodied Audio-VLA Robots and Smart-Glasses Edge–Cloud Split

Once agents enter physical space, sound becomes both an **occlusion-free high-frequency contact tactile sensor** and a **millisecond life-safety emergency-stop channel**.

<a name="sec-19-5-1"></a>

### 19.5.1 Embodied VLA Foundations (`π0 → π1` / `GR00T N1`) and the Audio-VLA / VSLA Landscape

Vision-Language-Action (VLA) models infer at `5–10 Hz`, far slower than `1,000 Hz` joint servos, so mainstream VLA foundations rely on **dual-system architectures + Action Chunking** (`0.5–2.0 s` trajectory chunks per pass):

- **Physical Intelligence `π0 → π1` lineage**: Open base **`π0`** (`arXiv:2410.24164`) couples a ~3B VLM with a 300M continuous flow-matching action expert for cross-embodiment dexterity; **`π0.5`** adds knowledge insulation (stop-gradient discrete action pretraining) for open-world home generalization; **`π*0.6`** self-improves from physical corrections via advantage-conditioned RL (RECAP); by 2026 **`π1`** integrates long-horizon multiscale embodied memory.
- **NVIDIA `GR00T N1` open humanoid foundation**: **`GR00T N1`** (`arXiv:2503.14734`) pairs a slow System-2 VLM with a fast System-1 diffusion/flow action head trained on a pyramid of robot trajectories, synthetic data, and egocentric human video—serving directly as the base (e.g., `GR00T N1.7`) for audio-coupled policies like `ListenVLA`.

Pure-vision VLAs suffer two fatal gaps: **visual occlusion** at the gripper contact point, and **open-loop deaf E-stop lag** while executing a 1-second action chunk. Building on `Unified-IO 2` (`2312.17172`), palm-mounted contact-mic pioneer `ManiWAV` (`2406.19464`), and acoustic tactile hand `SonicSense` (CoRL 2024), six 2025–2026 works establish **Audio-VLA / VSLA (Vision–Sound–Language–Action)**:

| Framework (Verified arXiv) | Modality Coupling Mechanism | Embodied Problem Solved & Reported Benchmark |
|---|---|---|
| **`VITA-E`** (`2510.21817`) | Dual Active/Standby streaming VLA models | Eliminates "deaf-while-acting" stalls for concurrent seeing, listening, speaking & acting |
| **`Audio-VLA`** (`2511.09958`) | DINOv2 + SigLIP vision fused with AudioCLIP contact-mic audio | Detects clicks & friction under gripper occlusion; formalizes Task Completion Rate `TCR` |
| **`HEAR`** (`2603.16086`, IJRR) | Formalizes **VSLA** with causal audio history & acoustic-code prediction | Keeps continuous sound inside the low-level physical feedback loop between steps |
| **`SocialVLA`** (`2610.02360`) | Social gateway fusing paralinguistic gasps, visual recoil & verbal stops | Prospective test: median `47.9 ms` detect-to-request, `1.021 s` reaction-to-physical-halt (14 matched) |
| **`ListenVLA`** (`2610.16313`) | Built on **`GR00T N1.7`**, combining semantic audio embeddings & raw waveforms | Releases 8-task `LIBERO-Audio`; swapped-audio ablations isolate waveform cue gains |
| **`VoiceGuard`** (`2611.19984`) | Assistive wheelchair arm with audio-native LLM, validator & local E-stop bypass | Fixed-tray pilot: 20/20 stop commands halted; median **`210 ms`** word-end to last joint motion |

Continuous speak-while-acting interruption ordering is benchmarked in `ELLSA-Bench` (`2612.11226`), while room-scale 3D reverberant acoustic navigation builds on `SoundSpaces 2.0` (`2206.08312`) and Chapter 18's spatial array DOA stack.

<a name="sec-19-5-2"></a>

### 19.5.2 Contact-Acoustic Micro-Transient Sensing: High-Pass Isolation, Baseline $\mathcal{B}$, and Raw Kurtosis $\kappa_{\mathrm{raw}}$

Harmonic gearboxes radiate `60–800 Hz` motor hum (`30+ dB` louder than contact sound), whereas a `1 ms` snap-fit impact spreads broadband elastic energy across `2–8 kHz`, and pouring liquid shortens air column $L_{\mathrm{air}}$ to raise quarter-wave resonance $f \approx c/(4 L_{\mathrm{air}})$. Using `16 kHz` audio, `10 ms` Hann windows (`100 Hz` bins), `5 ms` hops, and high-frequency band $\mathcal{K}_{\mathrm{hf}} = \{k \colon f_k \ge 2{,}000\ \mathrm{Hz}\}$, compute log band power:

$$E_{\mathrm{hf}}[\ell] = 10\log_{10}\!\left(\frac{1}{|\mathcal{K}_{\mathrm{hf}}|}\sum_{k \in \mathcal{K}_{\mathrm{hf}}} \bigl|X[k, \ell]\bigr|^2 + \varepsilon\right) \tag{19-16}$$

Here $X[k, \ell]$ is the frame-$\ell$ rFFT spectrum and $\varepsilon = 10^{-18}$ prevents underflow. Ordinary mean and standard deviation blow up during a prolonged slip and hide the event itself; median and Median Absolute Deviation (MAD) over the **initial quiet calibration prefix $\mathcal{B}$** (first 80 frames, `0–0.405 s` in `E19-09`) resist contamination. Where does `1.4826` come from? In a standard Gaussian bell curve, exactly `50%` of samples fall within `±0.6745` standard deviations of the center, so dividing MAD by `0.6745` (multiplying by `1/0.6745 ≈ 1.4826`) converts it back to standard-deviation units (floored at `0.25 dB` in code):

$$\tilde{\sigma}_{\mathrm{rob}} = 1.4826 \cdot \mathrm{median}_{\mathcal{B}}\!\left(\bigl|E_{\mathrm{hf}} - \mathrm{median}_{\mathcal{B}}(E_{\mathrm{hf}})\bigr|\right), \qquad z[\ell] = \frac{E_{\mathrm{hf}}[\ell] - \mathrm{median}_{\mathcal{B}}(E_{\mathrm{hf}})}{\tilde{\sigma}_{\mathrm{rob}}} \tag{19-17}$$

Here $\mathcal{B}$ denotes the causal silent calibration prefix, $1.4826 \approx 1/\Phi^{-1}(0.75)$ calibrates Gaussian MAD to a consistent standard-deviation estimator, and $z[\ell]$ denotes the standardized high-frequency anomaly score at frame $\ell$. Over each active segment exceeding $z[\ell] \ge z_{\mathrm{th}}$, high-pass filter to $x_{\mathrm{hf}}[n]$ and compute **raw fourth-order kurtosis $\kappa_{\mathrm{raw}}$**—the fourth power amplifies sharp spikes dramatically, while dividing by squared variance cancels overall loudness:

$$\kappa_{\mathrm{raw}} = \kappa_{\mathrm{hf}} = \frac{\frac{1}{N}\sum_{n=0}^{N-1} x_{\mathrm{hf}}[n]^4}{\left(\frac{1}{N}\sum_{n=0}^{N-1} x_{\mathrm{hf}}[n]^2\right)^2} \tag{19-18}$$

Here $N$ is the active sample count and $\kappa_{\mathrm{raw}}$ (code field `hf_kurtosis`) is **raw kurtosis**: a stationary Gaussian distribution has fourth moment equal to `3×` its squared variance, so its baseline is **`3.0`** (distinct from Chapter 20 `E20-04 / E20-10`'s **excess kurtosis** $\kappa_{\mathrm{ex}} = \kappa_{\mathrm{raw}} - 3$). In `E19-09`, `2 kHz` high-pass filtering cuts hum by **`37.48 dB`** and separates two events above $z \ge 5.5$:

| Detected Event (`E19-09`) | Offline Onset & Error | Active Duration | Raw Kurtosis $\kappa_{\mathrm{raw}}$ | Physical Classification |
|---|---|---:|---:|---|
| **Event 1 · Snap-fit impact** | `0.795 s` (`5.0 ms` vs. `0.800 s` truth) | `10.0 ms` | **`10.37`** | Sharp elastic impulse (well above `3.0`) |
| **Event 2 · Cup slip** | `1.550 s` (sustained onset) | `445.0 ms` | **`3.71`** | Steady friction scrape (near Gaussian `3.0`) |

| Symbol | Role | Plain Meaning | Dimension, Unit & Range |
|---|---|---|---|
| $X[k,\ell],\ \mathcal{K}_{\mathrm{hf}}$ | Input | Frame-$\ell$ rFFT spectrum and `≥ 2 kHz` high-frequency bin set | Complex spectrum; strips low-frequency servo hum |
| $E_{\mathrm{hf}}[\ell],\ \mathcal{B}$ | State | Frame-$\ell$ log HF power & initial quiet calibration prefix frames | `dB`; `E19-09` uses first `80` frames (`0–0.405 s`) |
| $\tilde{\sigma}_{\mathrm{rob}},\ z[\ell]$ | State | MAD-based robust std estimate & standardized HF anomaly score | `dB` and dimensionless (`E19-09` gate $z_{\mathrm{th}} = 5.5$) |
| $x_{\mathrm{hf}}[n],\ N$ | State | Active-segment waveform after `2 kHz` high-pass & sample count | Zero-mean real sequence, $N \ge 1$ |
| $\kappa_{\mathrm{raw}}$ | Output | Raw kurtosis separating sharp impacts from steady scraping | Dimensionless; Gaussian `~3.0`, hard impact `>= 5.0` |

> **Kurtosis Intuition & Failure Boundary**: Compare two unit-power sequences of length $N = 10$: alternating $\pm 1$ gives $\kappa_{\mathrm{raw}} = 1 / 1^2 = \mathbf{1.0}$, while concentrating all energy into one spike ($\sqrt{10}$ and nine zeros) gives $\kappa_{\mathrm{raw}} = 10 / 1^2 = \mathbf{10.0}$—sharper impulses yield higher kurtosis. **Failure Boundary**: Eqs. `(19-16)`–`(19-18)` rely on spectral separation between low-frequency hum and high-frequency contact; broadband `> 2 kHz` shop noise (grinders, air guns) raises the HF floor and requires fusion with wrist torque sensors and solid-borne contact mics.

> **Listen-First Box 19-B `[Real-Industrial/Speech-Derived Audition]`: Contact Micro-Transients & Workshop E-Stop (Shared Gain `1.3056`; Lower Volume First)**
>
> Both `2.56 s / 16 kHz` clips derive deterministically from authentic recordings (distinct from `E19-09`'s pure-NumPy synthetic kernel):
>
> | Audition Clip (`2.56 s / 16 kHz`) | RMS / Peak (dBFS) | Focus Timestamps & Calibration | Blind Listening Cue |
> |---|---:|---|---|
> | [`ch18_robot_contact_slip_impact.wav`](../codes/chapters/ch18/audio/ch18_robot_contact_slip_impact.wav) | $-17.296$ / $-3.509$ | Derived from real CWRU bearings (`ind_machine_healthy_real.wav` + `ind_machine_fault_real.wav`): `0.795 s` snap impact (`15.0 ms`, $\kappa_{\mathrm{raw}}=\mathbf{22.74}$) → `1.545 s` slip (`455.0 ms`, $\kappa_{\mathrm{raw}}=\mathbf{9.11}$) | **`85.02 dB`** hum suppression (vs. `E19-09` synthetic kernel `10.37 / 3.71 / 37.48 dB`); contrast crisp `0.80 s` click vs. sandy scrape |
> | [`ch18_voiceguard_estop_workshop.wav`](../codes/chapters/ch18/audio/ch18_voiceguard_estop_workshop.wav) | $-17.959$ / $-1.412$ | `0.00–1.20 s` real industrial machine noise (`ind_machine_healthy_real.wav`) → `1.20–1.56 s` urgent real Mandarin speech (`zh_male_clean.wav`, `+3.0 dB` active SNR) | Experience urgent stop-speech onset over loud workshop machinery noise (not a hardware halt test) |

<a name="sec-19-5-3"></a>

### 19.5.3 `VoiceGuard` Embodied E-Stop Clearance and `SocialVLA` Multimodal Early Intervention

Distinguish hardware measurements from kinematics modeling: `VoiceGuard` (`2611.19984`) reports `210 ms` median end-of-word to last-joint-motion on a fixed tray, while Core Equation 4 below uses Newtonian kinematics to compare communication and action-chunk delay assumptions (not a substitute for physical safety certification).

![Figure 19-SVG: Cross-Rate 25→90 Hz Resampling Staircase (4-4-3-4-3 Cadence) and Embodied Voice E-Stop Braking Clearance Trajectories](../figures_en/svg/svg_ch19_av_sync_estop.svg)

**Three Questions to Read Figure 19-SVG**:

- **(1) Why does top panel `(a)` show periodic staircase lag?** Comparing a smooth target curve against `25→90 Hz` Zero-Order Hold (ZOH), non-integer ratio `90/25 = 3.6` repeats every 5 source frames in a **`4-4-3-4-3`** beat cadence, leaving `20.0 ms` mean staleness and `11.55 ms` jitter std (smoother FOH and lookahead linear curves appear in §19.1.1 and `E19-03`).
- **(2) Why does bottom panel `(b)` prove local hardware bypasses are non-negotiable?** At `0.35 m/s` approach speed and `15.0 cm` safety clearance, panel `(b)` contrasts `65 ms` edge direct (`4.73 cm`), `240 ms` local buffered (`10.85 cm`), and `885 ms` cloud + half-chunk (`33.43 cm`, breaching clearance; full-chunk `1,385 ms / 50.93 cm` follows below). The diagram's two-part `65 ms` split (`25 ms` wake + `40 ms` confirm) matches `E19-10`'s three-part split (`20 ms` frame + `35 ms` detect + `10 ms` bus = `65 ms`).
- **(3) What shared design principle unites both panels?** Slow clocks (`25 Hz` video or `1 Hz` action chunks) must never hold fast perception or safety loops hostage: avatars lock PTS via audio hold queues, while robots reclaim millisecond braking authority via local hardware bus bypasses.

#### Core Equation 4: `VoiceGuard` Braking Distance and Maximum Safe Speed Envelope (`E19-10`)

**Intuition**: Before a driver's foot reaches the brake pedal, the car keeps hurtling forward at full speed throughout reaction time. If reaction time is too long, even infinitely strong brakes cannot stop the bumper short of the safety line.

With total reaction time $t_{\mathrm{react}}$ summing framing, detection, bus, cloud inference, and remaining chunk wait, an arm approaching at $v_0 \ge 0$ coasts during $t_{\mathrm{react}}$ before decelerating at $a_{\mathrm{brake}} > 0$:

$$t_{\mathrm{react}} = t_{\mathrm{frame}} + t_{\mathrm{det}} + t_{\mathrm{bus}} + t_{\mathrm{llm}} + t_{\mathrm{chunk}}, \qquad d_{\mathrm{stop}}(v_0) = \underbrace{v_0\,t_{\mathrm{react}}}_{d_{\mathrm{react}}} + \underbrace{\frac{v_0^2}{2\,a_{\mathrm{brake}}}}_{d_{\mathrm{decel}}} \tag{19-19}$$

Here $d_{\mathrm{react}}$ denotes reaction coasting distance and $d_{\mathrm{decel}}$ denotes uniform mechanical braking distance. Inverting $d_{\mathrm{stop}}(v) \le d_{\mathrm{clear}}$ for the unique non-negative quadratic root yields maximum safe operating speed $v_{\max}$:

$$v_{\max} = -a_{\mathrm{brake}}\,t_{\mathrm{react}} + \sqrt{\bigl(a_{\mathrm{brake}}\,t_{\mathrm{react}}\bigr)^2 + 2\,a_{\mathrm{brake}}\,d_{\mathrm{clear}}} = a_{\mathrm{brake}}\left(\sqrt{t_{\mathrm{react}}^2 + \frac{2\,d_{\mathrm{clear}}}{a_{\mathrm{brake}}}} - t_{\mathrm{react}}\right) \tag{19-20}$$

| Symbol | Role | Plain Meaning | Dimension, Unit & Range |
|---|---|---|---|
| $t_{\mathrm{frame}}, t_{\mathrm{det}}, t_{\mathrm{bus}}$ | Input | Local audio framing, keyword detect & hardware bus brake delay | Seconds (`E19-10` sums to `65 ms = 0.065 s`) |
| $t_{\mathrm{llm}}, t_{\mathrm{chunk}}$ | Input | Cloud inference & open-loop action-chunk wait delay | `0` for local bypass; `320 + 500/1000 ms` for cloud+chunk |
| $v_0,\ a_{\mathrm{brake}}$ | State | Initial end-effector approach speed & peak safe deceleration | `m/s` and `m/s^2` (`0.35 m/s`, `2.5 m/s^2`) |
| $d_{\mathrm{clear}}$ | Constraint | Human–robot safety clearance limit | Meters (`E19-10`: `0.15 m = 15 cm`) |
| $d_{\mathrm{stop}},\ v_{\max}$ | Target | Total braking travel & max speed staying inside $d_{\mathrm{clear}}$ | Meters & `m/s`; $d_{\mathrm{stop}}(v_{\max}) = d_{\mathrm{clear}}$ |

> **30-Second Hand Check (`E19-10` Three-Architecture Comparison)**: At $v_0 = 0.35\ \mathrm{m/s}$, $a_{\mathrm{brake}} = 2.5\ \mathrm{m/s^2}$, and $d_{\mathrm{clear}} = 0.15\ \mathrm{m}$, mechanical braking alone takes $d_{\mathrm{decel}} = 0.35^2/(2\times 2.5) = \mathbf{2.45\ \mathrm{cm}}$:

| E-Stop Architecture | Total Reaction $t_{\mathrm{react}}$ | Reaction Coast $d_{\mathrm{react}}$ | Braking $d_{\mathrm{decel}}$ | Total Stop vs. `15 cm` Limit | Max Safe Speed $v_{\max}$ |
|---|---:|---:|---:|---|---:|
| **Local hardware bypass** | `65 ms` | `2.275 cm` | `2.45 cm` | **`4.725 cm`** (`10.275 cm` margin) | **`0.719 m/s`** |
| **Cloud + half action chunk** | `885 ms` | `30.975 cm` | `2.45 cm` | **`33.425 cm`** (breaches `18.425 cm`) | `0.163 m/s` |
| **Cloud + full action chunk** | `1,385 ms` | `48.475 cm` | `2.45 cm` | **`50.925 cm`** (breaches `35.925 cm`) | **`0.107 m/s`** (`6.7×` lower) |

Rounded to two decimals, half-up formatting gives `4.73 / 33.43 / 50.93 cm` (matching Fig. 19-SVG), while Python/`Sim-16` round-to-even displays `4.72 / 33.42 / 50.92 cm`—the exact underlying values are identical.

<details data-pdf-mode="open-compact"><summary>Derivation &amp; Proof: Quadratic Positive Root, High-Latency Asymptote, and Max Reaction Time</summary>

1. **Positive root**: Writing $\frac{1}{2a_{\mathrm{brake}}}v^2 + t_{\mathrm{react}}v - d_{\mathrm{clear}} = 0$ and multiplying by $2a_{\mathrm{brake}}$ gives $v^2 + 2a_{\mathrm{brake}}t_{\mathrm{react}}v - 2a_{\mathrm{brake}}d_{\mathrm{clear}} = 0$; taking the non-negative root yields Eq. `(19-20)`. Inverting gives $t_{\mathrm{react}}^{\max} = d_{\mathrm{clear}}/v_0 - v_0/(2a_{\mathrm{brake}})$ (`~100.8 ms` at $v_0=0.65\ \mathrm{m/s}$), explaining the physical `< 100 ms` E-stop rule (accounting for torque ramp time $t_{\mathrm{ramp}}$ adds $\frac{1}{2}v_0 t_{\mathrm{ramp}}$).
2. **Limits**: As $t_{\mathrm{react}}\to 0$, $v_{\max}\to\sqrt{2a_{\mathrm{brake}}d_{\mathrm{clear}}}$; for large $t_{\mathrm{react}}$, first-order expansion yields $v_{\max}\approx d_{\mathrm{clear}}/t_{\mathrm{react}}$, proving stronger brakes cannot rescue excessive latency.

</details>

> **Failure Boundary**: This kinematics model assumes instantaneous constant deceleration; varying payloads, joint compliance, torque ramp-up, and workshop false triggers lengthen real stopping distance, requiring ISO/TS 15066 torque limiters and hardware calibration.

At the proactive layer, **`SocialVLA`** (`2610.02360`) catches non-verbal human reactions before a full stop word finishes. Three Bayesian steps make the fusion formula transparent:

1. **Odds and log-odds**: An event with probability $p$ has odds $p/(1-p)$; taking the natural logarithm $\ln\frac{p}{1-p}$ (measured in `nats`) turns Bayesian products into simple sums.
2. **Subtracting the prior isolates net evidence**: By Bayes' rule, `posterior odds = likelihood ratio × prior odds`; taking logs gives each sensor's pure hazard evidence increment $\mathrm{LLR}_c = \ln\frac{p_c(t)}{1-p_c(t)} - \ln\frac{\pi_0}{1-\pi_0}$. Without subtracting prior log-odds, summing three channels would triple-count the `5%` baseline hazard.
3. **Accumulating independent sensors**: Summing net evidence across conditionally independent channels $c \in \{g, v, s\}$ triggers an early hold once the total clears threshold $\theta_{\mathrm{hold}}$:

$$\mathrm{LLR}_{\mathrm{fused}}(t) = \sum_{c \in \{g, v, s\}} \left(\ln\frac{p_c(t)}{1 - p_c(t)} - \ln\frac{\pi_0}{1 - \pi_0}\right) \ge \theta_{\mathrm{hold}} \tag{19-21}$$

| Symbol | Role | Plain Meaning | Dimension, Unit & Range |
|---|---|---|---|
| $g$ | Audio channel | Paralinguistic gasp/exclamation cue arriving `200–400 ms` early | $p_g(t)\in(0, 1)$ |
| $v$ | Vision channel | Physical recoil / startle expression from ego or external camera | $p_v(t)\in(0, 1)$, reinforces $g$ early |
| $s$ | Speech channel | Verbal stop command recognized by ASR (high confidence, latest) | $p_s(t)\in(0, 1)$ |
| $\pi_0$ | Prior | Baseline hazard prior subtracted per channel to avoid triple-counting | $\pi_0\in(0,1)$ (`E19-11`: `0.05`, log-odds `-2.9444`) |
| $\theta_{\mathrm{hold}}$ | Threshold | Log-likelihood ratio threshold triggering policy hold | Scalar (`E19-11`: `3.5 nats`) |

Tracing `E19-11` frame by frame (`25 FPS`, $\pi_0 = 0.05$, prior log-odds `-2.9444`, gate $\theta_{\mathrm{hold}} = 3.5$; inactive channels stay at `0.05`, contributing `0.0` net evidence):

| Key Frame & Time | Channel Probabilities $(p_g,\, p_v,\, p_s)$ | Per-Channel Net LLRs $(\mathrm{LLR}_g,\, \mathrm{LLR}_v,\, \mathrm{LLR}_s)$ | Fused Total vs. Gate `3.5` |
|---|---|---|---|
| **Frame 5 (`200 ms`)** | `(0.42, 0.05, 0.05)` | `(2.6217, 0.0000, 0.0000)` | `2.6217 < 3.5` (wait) |
| **Frame 6 (`240 ms`)** | `(0.68, 0.35, 0.05)` | `(3.6982, 2.3254, 0.0000)` | **`6.0236 >= 3.5`** (multimodal hold!) |
| **Frame 14 (`560 ms`)** | `(0.05, 0.05, 0.88)` | `(0.0000, 0.0000, 4.9369)` | **`4.9369 >= 3.5`** (verbal-only trigger) |

Thus gasp + recoil cross the gate at frame 6 (**`240.0 ms`**), beating verbal stop at frame 14 (**`560.0 ms`**) by **`320.0 ms`** and saving **`11.20 cm`** of travel at `0.35 m/s`. Watch the conditional-independence boundary: a sudden harmless shop bang can trigger both $g$ and $v$ under $H_0$, inflating false stops unless correlation discounting is applied.

![Figure 79: Embodied Audio-VLA >2 kHz Contact Transients (Kurtosis κ = 10.37, z ≈ 30) and Local Braking Envelope Assuming a 65 ms Reaction Time](../figures_en/fig79_ch17_audiovla_multiclock_control.png)

**How to Read Figure 79**: Left panel `(a)` notes `48 kHz` typical industrial contact hardware (`E19-09` samples at `16 kHz` covering `2–8 kHz`) and shows `37.5 dB` hum suppression separating the `t = 0.80 s` spike (`κ_raw = 10.37, z ≈ 30`) from the `[1.55, 2.00] s` sustained slip (`κ_raw = 3.71, z ≈ 29`) above `z = 5.5`. Right panel `(b)` contrasts `885 / 560 / 240 / 65 ms` braking curves against the `15 cm` red line: the blue arrow marks `11.2 cm` saved by intervening `320 ms` early, and the teal `65 ms` curve intersects `15 cm` at `0.719 m/s`.

<a name="sec-19-5-4"></a>

### 19.5.4 Smart Glasses and Wearable Edge–Cloud Partitioning

Egocentric smart glasses (such as `Meta Ray-Ban Display` at ~`799 USD` with monocular waveguide display and wrist sEMG `Neural Band`, or `Google Android XR + Project Astra`) carry only `150–300 mAh` batteries under a fanless temple skin-temperature cap (`41–43°C` $\Rightarrow$ `<= 800 mW` sustained). With battery capacity $C_{\mathrm{mAh}}$, voltage $V_{\mathrm{bat}}$, baseline/edge draws $P_{\mathrm{base}}, P_{\mathrm{edge}}$, and cloud AV radio draw $P_{\mathrm{cloud}}$ at duty cycle $\rho_{\mathrm{cloud}}\in[0,1]$:

$$P_{\mathrm{avg}}(\rho_{\mathrm{cloud}}) = P_{\mathrm{base}} + P_{\mathrm{edge}} + \rho_{\mathrm{cloud}}\,P_{\mathrm{cloud}}, \qquad T_{\mathrm{run}} = \frac{60\,C_{\mathrm{mAh}}\,V_{\mathrm{bat}}}{P_{\mathrm{avg}}(\rho_{\mathrm{cloud}})}\ \mathrm{min} \tag{19-22}$$

Here $C_{\mathrm{mAh}} V_{\mathrm{bat}}$ denotes total battery energy in `mWh`, $P_{\mathrm{avg}}$ is measured in `mW`, and multiplying by `60` converts runtime to minutes. In `E19-12` (`200 mAh / 3.85 V` = `770.0 mWh`, $P_{\mathrm{base}}=160\ \mathrm{mW}$, $P_{\mathrm{edge}}=45\ \mathrm{mW}$, $P_{\mathrm{cloud}}=1{,}450\ \mathrm{mW}$): always-on cloud streaming ($\rho_{\mathrm{cloud}}=1$) burns **`1,655.0 mW`** (violating the `800 mW` thermal cap; runtime **`27.9 min`**), whereas edge gating to `8%` drops average draw to **`321.0 mW`**, extending runtime **`5.16×`** to **`143.9 min`** while local waveguide graphics keep `< 20 ms` motion-to-photon latency.

---

<a name="sec-19-6"></a>

## 19.6 Failure-Boundary Summary and 12 Zero-GPU Exercises (E19-01 – E19-12)

<a name="sec-19-6-1"></a>

### 19.6.1 Chapter Failure Boundaries Summary

| Mechanism Module | One-Sentence Falsifiable Failure Boundary | Engineering Mitigation |
|---|---|---|
| **Avatar PTS Muxing & Long Diffusion** | Unbuffered TTS causes `>+150 ms` audio lead; open-loop AR drifts as $\sqrt{t}$ over 60 s; `LivePortrait/Ditto` bundle non-commercial InsightFace; `Live Avatar` needs `5×H800/H100` | Hold audio per Eq. `(19-3)`; apply dual-anchor forcing (Eq. `(19-10)`) + `120 ms` raised-cosine damping; swap commercial-clean face detectors |
| **ASD & AV-ASR Visual Fusion** | Extreme noise hits the ~`36%` bilabial (`/p,b,m/`) homophene wall; masks or side turns collapse lip attribution | Fuse Chapter 18 array beamforming & DOA cross-checks; gate off lip branch at high SNR |
| **Live Screen & Voice-to-GUI** | Fixed high FPS explodes token bills; unpruned congestion queues cause stale-frame hallucinations; ungated writes risk unintended transfers/deletes | Use `1.0/0.3 FPS` throttling + drop-oldest; prioritize DOM/a11y + `UITron-Speech`; enforce voice confirmation & reverse rollback |
| **Embodied Audio-VLA & Smart Glasses** | 1 s chunks + cloud inference push stopping distance to `33.43–50.93 cm` past `15 cm` clearance; `770 mWh` glasses streaming full-time die in `27.9 min` | Pair local hardware E-stop bypass with paralinguistic early warning & hardware calibration; edge-gate cloud radio on glasses |

<a name="sec-19-6-2"></a>

### 19.6.2 12 Zero-GPU Exercises (5 Core Required + 7 Extended)

All 12 exercises run in pure NumPy (runner [`chapter18_experiments.py`](../codes/chapters/ch18/chapter18_experiments.py), kernel [`multiclock_avatar_vla.py`](../codes/chapters/ch18/core/multiclock_avatar_vla.py), audio [`generate_ch18_audio.py`](../codes/chapters/ch18/examples/generate_ch18_audio.py)) in `< 0.25 s` from the repository root (pass `--exercise E19-XX --trace` for step-by-step traces):

```bash
.venv/bin/python -m codes.chapters.ch18.chapter18_experiments
.venv/bin/python -m codes.chapters.ch18.examples.generate_ch18_audio --check
```

| Exercise Tier | Recommended IDs | Core Training Objective |
|---|---|---|
| **Tier 1 · Warm-Up Intuition & Bounds** | [E19-01](#e19-01), [E19-07](#e19-07), [E19-12](#e19-12) | Lip-sync bands, live-screen cost ledger & smart-glasses thermal cap (§19.1, §19.4, §19.5) |
| **Tier 2 · Core Kinematics & Drift** | [E19-03](#e19-03), [E19-04](#e19-04), [E19-10](#e19-10) | Clock drift, dual-anchor variance & E-stop safety envelope (§19.1, §19.2, §19.5) |
| **Tier 3 · Zero-GPU Simulation & FSM** | [E19-02](#e19-02), [E19-05](#e19-05), [E19-08](#e19-08) | SyncNet sub-frame recovery, barge-in damping & GUI rollback gates (§19.2, §19.4) |
| **Tier 4 · ★ AV Fusion & Embodied Audio** | [E19-06](#e19-06), [E19-09](#e19-09), [E19-11](#e19-11) | 3-face ASD, homophene wall, contact kurtosis & paralinguistic hold (§19.3, §19.5) |

#### 5 Core Required Exercises (`E19-01 / E19-02 / E19-04 / E19-07 / E19-10`)

<a id="e19-01"></a>

#### E19-01: `[Warm-Up · Hand]` ITU-R BT.1359 Asymmetric Windows and Avatar Worker PTS Muxing

(1) Classify probes $\Delta_{\mathrm{sync}} \in \{-150, -120, -60, 0, +40, +60\}\ \mathrm{ms}$ across Eq. `(19-4)`'s three bands (tight $[-60, +40]\ \mathrm{ms}$, detectability $[-125, +45]\ \mathrm{ms}$, acceptability $[-185, +90]\ \mathrm{ms}$).

(2) Given $t_{\mathrm{aud}}^{(0)} = 140\ \mathrm{ms}$, $\tau_{\mathrm{ren}} = 130\ \mathrm{ms}$, $f_v = 25\ \mathrm{FPS}$, $L_{\mathrm{la}} = 3$ frames, and $\tau_{\mathrm{net}} = 15\ \mathrm{ms}$, compute via Eq. `(19-3)` the unbuffered audio lead, optimal hold $\tau_{\mathrm{hold}}^*$, post-mux residual ceiling, and $\mathrm{TTFA}_{\mathrm{AV}}$.

<details><summary>Reference Solution</summary>

1. Band classification: `-60, 0, +40 ms` sit inside the tight undetectable band; `-120 ms` exceeds close-up tight limits yet stays inside general ITU detectability; `-150 ms` falls in acceptable lag; `+60 ms` violates `+45 ms` into acceptable lead.
2. Muxing ledger: $T_v = 40.0\ \mathrm{ms}$, 3-frame lookahead = `120.0 ms`, so $\tau_{\mathrm{hold}}^* = 120.0 + 130.0 = \mathbf{250.0\ \mathrm{ms}}$. Unbuffered TTS leads by `+250.0 ms`; PTS hold clamps residual within $|\Delta_{\mathrm{sync}}| \le T_v/2 = \mathbf{20.0\ \mathrm{ms}}$ at $\mathrm{TTFA}_{\mathrm{AV}} = 140.0 + 250.0 + 15.0 = \mathbf{405.0\ \mathrm{ms}}$.

</details>

<a id="e19-02"></a>

#### E19-02: `[Experiment · Zero-GPU]` SyncNet Metrics, Sub-Frame Offset Recovery, and Evaluation Blind Spot

(1) On `4.8 s / 25 FPS`, 16D unit embeddings (`seed = 1702`, search radius $S = 10$), run `E19-02` via Eqs. `(19-5)`–`(19-7)` comparing zero-offset sync, noisy 3-frame audio lag, and random lips in $s^*$, $\hat{\Delta}_{\mathrm{sync}}$, `LSE-D`, and `LSE-C`.

(2) For valley triplet $d(+2)=0.72, d(+3)=0.30, d(+4)=0.70$, compute $\delta^*$ and $\hat{\Delta}_{\mathrm{sync}}$ by hand and explain why reporting high `LSE-C` alone is misleading.

<details><summary>Reference Solution</summary>

1. Script check: aligned sync gives $s^*=0,\ \hat{\Delta}_{\mathrm{sync}}=0.00\ \mathrm{ms},\ \mathrm{LSE\text{-}D}=\mathbf{0.0},\ \mathrm{LSE\text{-}C}=\mathbf{1.4062}$; noisy 3-frame lag locks $s^*=+3,\ \hat{\Delta}_{\mathrm{sync}}=\mathbf{-119.83\ \mathrm{ms}}$ (`0.17 ms` error), $\mathrm{LSE\text{-}D}=\mathbf{0.2977},\ \mathrm{LSE\text{-}C}=\mathbf{1.1015}$; random lips drop to $\mathrm{LSE\text{-}D}=\mathbf{1.3664},\ \mathrm{LSE\text{-}C}=\mathbf{0.0313}$.
2. Hand sub-frame: $\delta^* = (0.72 - 0.70)/[2(0.72 - 0.60 + 0.70)] = 0.02/1.64 \approx +0.0122$ frames $\implies \hat{\Delta}_{\mathrm{sync}} = -(3 + 0.0122)\times 40 \approx \mathbf{-120.49\ \mathrm{ms}}$. Case B breaches the tight window by `60 ms` while keeping `LSE-C = 1.1015`, so gates must check both `LSE-C` and signed offset compliance.

</details>

<a id="e19-04"></a>

#### E19-04: `[Core · Derivation]` Long-Horizon AR Random-Walk Drift vs. Dual-Anchor Steady Convergence

Over `60 s` at `25 FPS` ($t = 1{,}500$, $D = 8$, $\sigma = 0.025$): (1) derive open-loop AR terminal $\mathrm{RMSE}_{\mathrm{AR}}(1500)$ via Eq. `(19-8)`; (2) derive dual-anchor asymptotic $\mathrm{RMSE}_{\mathrm{DA}}(\infty)$ and compression factor at $\alpha = 0.18$ via Eq. `(19-10)`, comparing against 64 Monte Carlo runs (`seed = 1704`).

<details><summary>Reference Solution</summary>

1. Open-loop AR: $\mathrm{RMSE}_{\mathrm{AR}}(1500) = 0.025\sqrt{1500} \approx \mathbf{0.9682}$; 64-run simulation measures **`1.0049`**.
2. Dual-anchor forcing: $1-\alpha = 0.82$ ($0.82^{3000}\approx 0$), giving $\mathrm{RMSE}_{\mathrm{DA}}(\infty) = 0.025/\sqrt{2(0.18) - 0.18^2} = 0.025/\sqrt{0.3276} \approx \mathbf{0.0437}$ (`22.17×` theory); simulation measures **`0.0446`** (**`22.51×`** reduction). Do not write $1-\alpha^2$ instead of $2\alpha-\alpha^2$.

</details>

<a id="e19-07"></a>

#### E19-07: `[Warm-Up · Hand]` Adaptive Screen-Sampling Token Ledger and 2026-12-25 Pricing Calibration

A desktop agent runs $T = 3{,}600\ \mathrm{s}$ (`1 h`) at $N_{\mathrm{tok}} = 258$ visual tokens/frame, teaching rate `1.00 USD / 1M` tokens, $\rho_{\mathrm{act}} = 25\%$, active `1.0 FPS`, idle `0.3 FPS`.

(1) Compute effective FPS, hourly tokens, and cost via Eq. `(19-15)`, comparing fixed `1.0 FPS`, `5.0 FPS`, and pure idle ($\rho_{\mathrm{act}} = 0\%$);

(2) Calibrate token-billed savings against **2026-12-25** live APIs (`gemini-live-1` ~`0.015 USD/min` at `1 FPS`; `gpt-live-1.2` `0.07 USD/min` AV / `0.02 USD/min` standby).

<details><summary>Reference Solution</summary>

1. Script ledger: $f_{\mathrm{eff}} = 0.25(1.0) + 0.75(0.3) = \mathbf{0.475\ \mathrm{FPS}}$, $N_{\mathrm{vis}} = 3600\times 0.475\times 258 = \mathbf{441{,}180}$ tokens, teaching cost **`0.4412 USD`**—saving **`52.50%`** vs. fixed `1.0 FPS` (`928,800` tokens, `0.9288 USD`) and **`90.50%`** vs. `5.0 FPS` (`4,644,000` tokens, `4.6440 USD`). Pure idle (`0.300 FPS`) uses `278,640` tokens (`0.2786 USD`, saving **`70.0% / 94.0%`**).
2. 2026-12-25 calibration: `1.00 USD / 1M` visual tokens (`0.9288 USD/h` at `1 FPS`) aligns closely with `gemini-live-1` (`0.015 USD/min` = `0.90 USD/h`), where lowering FPS directly cuts spend. On session-timed platforms like `gpt-live-1.2` (`0.07 USD/min` AV vs. `0.02 USD/min` standby), dropping FPS alone will not scale bills linearly—edge event gating must switch idle periods into standby to capture the `0.05 USD/min` delta.

</details>

<a id="e19-10"></a>

#### E19-10: `[Core · Derivation]` `VoiceGuard` Local E-Stop Kinematics Envelope vs. Action-Chunk Latency Wall

Under teaching assumptions, a robot arm approaches at $v_0 = 0.35\ \mathrm{m/s}$ with safety clearance $d_{\mathrm{clear}} = 15\ \mathrm{cm}$, max braking $a_{\mathrm{brake}} = 2.5\ \mathrm{m/s^2}$, and local bypass delay `65 ms` (`20` frame + `35` detect + `10` bus).

Compare total stopping distance $d_{\mathrm{stop}}$, clearance margin, and max safe speed $v_{\max}$ via Eqs. `(19-19)`–`(19-20)` for: (a) local bypass (`65 ms`); (b) cloud `320 ms` + half-chunk `500 ms` (`885 ms`); (c) cloud `320 ms` + full-chunk `1,000 ms` (`1,385 ms`).

<details><summary>Reference Solution</summary>

1. Shared braking segment $d_{\mathrm{decel}} = 0.35^2/(2\times 2.5) = \mathbf{2.45\ \mathrm{cm}}$ and constant $2d_{\mathrm{clear}}/a_{\mathrm{brake}} = 0.12$.
2. Three cases: (a) local `65.0 ms`: coast `2.275 cm`, total $d_{\mathrm{stop}} = \mathbf{4.725\ \mathrm{cm}}$ (Python round-to-even `4.72 cm`, margin `10.275 cm`), $v_{\max} = \mathbf{0.719\ \mathrm{m/s}}$; (b) cloud + half-chunk `885.0 ms`: coast `30.975 cm`, total **`33.425 cm`** (script `33.42 cm`, breaches by `18.425 cm`), $v_{\max} = \mathbf{0.163\ \mathrm{m/s}}$; (c) cloud + full-chunk `1,385.0 ms`: coast `48.475 cm`, total **`50.925 cm`** (script `50.92 cm`, breaches by `35.925 cm`), $v_{\max} = \mathbf{0.107\ \mathrm{m/s}}$.

</details>

<details><summary>Extended Exercises (7): Clocks, Barge-In, ASD, GUI, Contact Acoustics & Glasses Power</summary>

> Includes 7 extended exercises: E19-03 / E19-05 / E19-06 / E19-08 / E19-09 / E19-11 / E19-12.

<a id="e19-03"></a>

#### E19-03: `[Core · Derivation]` Heterogeneous Clock Drift and 25 Hz to 90 Hz Resampling Tradeoff

An avatar runs a `16 kHz` audio master, `25 Hz` lip clock (`+100 ppm` offset), and `90 Hz` 3DGS renderer: (1) compute clock ratio, `60 min` drift, and `25 Hz` ZOH mean, true RMS, and jitter std; (2) run `E19-03` resampling a `2.0 s`, `2.5 Hz` mouth envelope (`25→90 Hz`) across ZOH, FOH, and 1-frame lookahead linear.

<details><summary>Reference Solution</summary>

1. Ratio $90/25 = \mathbf{3.6}$; `60 min` drift $\delta_{\mathrm{drift}} = 10^{-3}\times 3600\times 100 = \mathbf{360.0\ \mathrm{ms}}$ (`6×` tight lag bound); uniform-phase `25 Hz` ($T_k=40.0\ \mathrm{ms}$) ZOH gives mean **`20.0 ms`**, true RMS **`23.094 ms`**, and jitter std **`11.547 ms`** (discrete 18-beat grid: `18.889 / 11.529 / 22.129 ms`).
2. Resampling: ZOH (`0 ms` lookahead) RMSE **`0.12470`**, max jump **`0.3090`**; FOH (`0 ms`) RMSE **`0.06468`**; 1-frame lookahead linear (`40.0 ms`) RMSE **`0.01253`**, max jump **`0.0858`**.

</details>

<a id="e19-05"></a>

#### E19-05: `[Experiment · Zero-GPU]` Full-Duplex Barge-In Kinematics and Dual-Track Listening Correlation

On a `25 FPS`, `3.2 s` 4D expression sequence interrupted at frame 30 with 8 queued frames: (1) compute silent-chew duration under draining and compare hard cut, drain, and `120 ms` (3-frame) raised-cosine damping (Eq. `(19-11)`); (2) compare `200 ms` causal prosody nodding vs. a `3 s` static loop over `10 s`.

<details><summary>Reference Solution</summary>

1. Draining 8 frames causes $8\times 40 = \mathbf{320.0\ \mathrm{ms}}$ silent chewing; hard cut has zero chew but spikes peak velocity **`0.5713`** and acceleration **`0.5718`**; `120 ms` raised-cosine damping trims velocity `1.91×` to **`0.2987`** and acceleration `3.74×` to **`0.1527`**.
2. Causal prosody nodding hits **`0.4803`** peak cross-correlation vs. **`-0.0153`** for the `3 s` static loop.

</details>

<a id="e19-06"></a>

#### E19-06: `[Challenge ★ · Derivation]` Three-Face Active Speaker Detection (ASD) and AV-ASR Homophene Wall

(1) For $M=3$, $p_{\mathrm{vad}}=0.92$, $c=(0.08, 0.78, 0.14)$, $T_{\mathrm{temp}}=0.18$, compute audio-only vs. fused posteriors and $\Delta H_{\mathrm{ASD}}$ (`bits`) via Eq. `(19-12)`. (2) For Eqs. `(19-13)`–`(19-14)` ($p_{a0}=0.03, p_{\mathrm{vis}}=0.36, \gamma_0=-2\ \mathrm{dB}, \beta_{\mathrm{snr}}=0.30$), evaluate WER at `-5 dB` and `-15 dB` plus effective SNR gain at `20%` WER.

<details><summary>Reference Solution</summary>

1. Audio-only split `0.3067` (entropy `1.5850 bits`); fused weights $w=(0.0195, 0.9533, 0.0272)$ lift face 2 to **`0.8770`** (entropy `0.3182 bits`), giving $\Delta H_{\mathrm{ASD}} = \mathbf{1.2668\ \mathrm{bits}}$.
2. At `-5 dB` ($p_{\mathrm{exc}}\approx 0.7109$), audio WER is **`71.96%`** vs. AV-ASR **`26.46%`**; at `-15 dB` ($p_{\mathrm{exc}}\approx 0.9802$), audio hits `98.08%` while AV-ASR stalls at **`35.35%`** (near the `36%` homophene wall); at `e* = 0.20`, $\Delta\mathrm{SNR}_{\mathrm{eff}} = \ln(0.80/0.16)/0.30 = \ln 5 / 0.30 \approx \mathbf{5.36\ \mathrm{dB}}$.

</details>

<a id="e19-08"></a>

#### E19-08: `[Experiment · Zero-GPU]` Voice-to-GUI Hybrid Grounding, Rollback, and Irreversible Confirmation Gate

Four invoice steps: Step 1 open dashboard (DOM, reversible, `0.45 s`), Step 2 filter Q3 (DOM, reversible, `0.35 s`), Step 3 canvas export (pixel, reversible, `1.40 s`), Step 4 submit bank wire (DOM, irreversible, `0.40 s`). Trace (a) unapproved, (b) approved full run, and (c) approved with barge-in at `t = 1.10 s`.

<details><summary>Reference Solution</summary>

Cumulative finish times `0.45 / 0.80 / 2.20 / 2.60 s`: (a) pauses in `AWAITING_VOICE_CONFIRMATION` at `2.20 s` blocking Step 4; (b) completes in **`2.60 s`** (DOM `1.20 s`, single pixel step **`1.40 s` / `53.8%`**); (c) `t = 1.10 s` enters `INTERRUPTED_AND_ROLLED_BACK`, cancels `[Step 3, Step 4]`, and outputs reverse compensation `[Step 2, Step 1]`.

</details>

<a id="e19-09"></a>

#### E19-09: `[Challenge ★ · Experiment]` Audio-VLA High-Frequency Contact Isolation and Impact vs. Slip Kurtosis

On the `16 kHz / 2.56 s` synthetic contact clip (`seed = 1709`, `85/170/255 Hz` servo hum, `0.80 s` snap, `1.55–2.00 s` slip), run `E19-09` (`10 ms` window, `5 ms` hop, `f_c = 2 kHz`, $z \ge 5.5$) via Eqs. `(19-16)`–`(19-18)`: (1) report hum suppression dB and both events' onsets, active durations, and raw kurtosis $\kappa_{\mathrm{raw}}$; (2) explain prefix-$\mathcal{B}$ median + `1.4826 × MAD` vs. global mean/std and $\kappa_{\mathrm{raw}}$ vs. $\kappa_{\mathrm{ex}}$.

<details><summary>Reference Solution</summary>

1. Baseline hum suppression **`37.48 dB`**; Event 1 impact (offline onset `0.795 s`, `5.0 ms` error, `10.0 ms` active, $\kappa_{\mathrm{raw}}=\mathbf{10.37}$); Event 2 sustained slip (onset `1.550 s`, `445.0 ms` active, $\kappa_{\mathrm{raw}}=\mathbf{3.71}$).
2. Prefix-$\mathcal{B}$ median + `1.4826 × MAD` has a `50%` breakdown point so a `445 ms` slip (`17.4%` of clip) cannot inflate the baseline and hide itself; raw kurtosis $\kappa_{\mathrm{raw}}$ equals `3.0` for Gaussian noise, `3` above Chapter 20 excess kurtosis $\kappa_{\mathrm{ex}} = \kappa_{\mathrm{raw}} - 3$.

</details>

<a id="e19-11"></a>

#### E19-11: `[Challenge ★ · Derivation]` `SocialVLA` Paralinguistic Gasp and Visual Recoil Early Hold

In a `25 FPS` (`40 ms/frame`) gateway with $\pi_0 = 0.05$, $\theta_{\mathrm{hold}} = 3.5$, inactive channels stay at `0.05`. Frame 5 has $p_g=0.42$; frame 6 has $p_g=0.68, p_v=0.35$; verbal stop hits $p_s=0.48$ at frame 13 and $p_s=0.88$ at frame 14. Compute both trigger times via Eq. `(19-21)` and travel saved at `0.35 m/s`.

<details><summary>Reference Solution</summary>

Prior log-odds $\ln(0.05/0.95) \approx -2.9444$. Multimodal frame 5 (`200 ms`): $\mathrm{LLR} = \ln(0.42/0.58) - \ln(0.05/0.95) \approx 2.6217 < 3.5$; frame 6 (**`240.0 ms`**): $\mathrm{LLR} = 3.6982 + 2.3254 = \mathbf{6.0236} \ge 3.5$ triggers immediately. Verbal-only frame 13 (`2.8644 < 3.5`) waits until frame 14 (**`560.0 ms`**, `4.9369 >= 3.5`). Multimodal saves **`320.0 ms`** and $0.35\times 0.320 = \mathbf{11.20\ \mathrm{cm}}$ of arm travel.

</details>

<a id="e19-12"></a>

#### E19-12: `[Warm-Up · Hand]` Smart-Glasses 770 mWh Edge–Cloud Power and Thermal Runtime Budget

Smart glasses carry a `200 mAh / 3.85 V` cell under an `800 mW` temple thermal cap with $P_{\mathrm{base}}=160\ \mathrm{mW}$, $P_{\mathrm{edge}}=45\ \mathrm{mW}$, and $P_{\mathrm{cloud}}=1{,}450\ \mathrm{mW}$. Compare always-on streaming (`100%`) vs. edge-gated (`8%`) via Eq. `(19-22)`.

<details><summary>Reference Solution</summary>

Battery energy $E_{\mathrm{bat}} = 200\times 3.85 = \mathbf{770.0\ \mathrm{mWh}}$. Always-on draws $P_{\mathrm{avg}} = \mathbf{1{,}655.0\ \mathrm{mW}}$ (breaches `800 mW` cap), lasting $60\times 770/1655 \approx \mathbf{27.9\ \mathrm{min}}$; `8%` edge gating draws $P_{\mathrm{avg}} = \mathbf{321.0\ \mathrm{mW}}$ (`479 mW` headroom), extending runtime **`5.16×`** to **`143.9 min`**.

</details>

</details>

---

## Further Reading & Core References

1. **AV Sync Standards & Lip-Sync Evaluation**: ITU-R Recommendation BT.1359-1 (1998); EBU Recommendation R37 (2007); Chung & Zisserman (2016), *SyncNet*, ACCV Workshop; Wav2Lip (`arXiv:2008.10010`).
2. **Real-Time & Cinematic Audio-Driven Talking Avatars**: LivePortrait (`arXiv:2407.03168`); MuseTalk 1.5 (`arXiv:2410.10122`); Ditto (`arXiv:2411.19509`); Audio2Face-3D (`arXiv:2508.16401`); TaoAvatar (`arXiv:2503.17032`); VASA-1 (`arXiv:2404.10667`); EMO / EMO2 (`arXiv:2402.17485`, `2501.10687`); Hallo / Hallo2 / Hallo3 (`arXiv:2406.08801`, `2410.07718`, `2412.00733`); JoyHallo (`arXiv:2409.13268`); MEMO (`arXiv:2412.04448`); Sonic (`arXiv:2411.16331`); FantasyTalking / FantasyTalking2 (`arXiv:2504.04842`, `2508.11255`); EchoMimic V1–V3 (`arXiv:2407.08136`, `2411.10061`, `2507.03905`); **InfiniteTalk** (`arXiv:2508.14033`); **Wan-S2V / Wan2.2-S2V** (`arXiv:2508.18621`); OmniHuman-1 / 1.5 / 2.0 (`arXiv:2502.01061`, `2508.19209`); Kling Avatar 2.0; HeyGen Avatar IV/V/6; INFP (`arXiv:2412.04037`); Seamless Interaction (`arXiv:2506.22554`); DualTalk (`arXiv:2505.18096`); Live Avatar (`arXiv:2512.04677`); PersonaLive (`arXiv:2512.11253`); Avatar Forcing (`arXiv:2601.00664`, CVPR 2026); AvatarForcing (`arXiv:2603.14331`).
3. **Live Screen Streams & Voice-to-GUI Agents**: MoshiVis (`arXiv:2503.15633`); **UITron-Speech** (`arXiv:2506.11127`); MiniCPM-o 4.5 (`arXiv:2604.27393`); Qwen3.8-Omni & `Qwen-Live-Harness` (`arXiv:2609.25611`); Google `gemini-live-1` / `gemini-live-duplex-1` / `gemini-4-live` & OpenAI `gpt-live-1.2` (2026-12 API docs).
4. **Embodied VLA Foundations & Audio-VLA / VSLA Robotics**: SoundSpaces 2.0 (`arXiv:2206.08312`); Unified-IO 2 (`arXiv:2312.17172`); ManiWAV (`arXiv:2406.19464`); SonicSense (CoRL 2024, OpenReview `CpXiqz6qf4`); **$\pi_0$** (`arXiv:2410.24164`) & $\pi_{0.5} / \pi^*_{0.6} / \pi_1$; **GR00T N1** (`arXiv:2503.14734`); VITA-E (`arXiv:2510.21817`); Audio-VLA (`arXiv:2511.09958`); HEAR (`arXiv:2603.16086`, IJRR); SocialVLA (`arXiv:2610.02360`); ListenVLA (`arXiv:2610.16313`); VoiceGuard (`arXiv:2611.19984`); ELLSA-Bench (`arXiv:2612.11226`).
