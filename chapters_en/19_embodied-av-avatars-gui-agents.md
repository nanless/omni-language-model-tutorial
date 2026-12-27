# Chapter 19: Extension III — Talking Avatars, Voice-to-GUI & Embodied Audio-VLA

🌐 [简体中文](../chapters/19_embodied-av-avatars-gui-agents.md) ｜ **English**

> **Volume II Positioning & Reading Guide**: This chapter belongs to **Volume II: Advanced Frontier Topics**, an independent elective module that does not block sequential reading of Volume I. Estimated deep-reading time is **40–55 minutes** (sources verified as of `2026-12-25`).
>
> - **Reading Roadmap & Ecosystem Offload**: Organized around one unifying spine—**multi-clock audio-driven synchronization interfaces**—we cover multi-clock phase locking (§19.1), real-time talking avatars and drift suppression (§19.2, Eqs. (19-4)–(19-11)), audio-visual perception bounds (§19.3, skimmable on a first pass), adaptive screen-watching and Voice-to-GUI confirmation gates (§19.4), and embodied local hardware E-stop bypasses (§19.5). Complete 2026 avatar rosters, commercial screen-API pricing, and embodied VLA model tables live in the [Ecosystem & Compliance Atlas](../site_en/ecosystem.html#tab-repos) and [HB-06 §2.3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-2-3).
> - **Code, Audio Pack v2, Micro-Toy & Interactive Labs**: Zero-GPU kernels keep the legacy prefix `ch18` (entry [`chapter18_experiments.py`](../codes/chapters/ch18/chapter18_experiments.py)); exercises and the unified CLI use `E19-01`–`E19-12`. This chapter integrates Audio Pack v2 exact `120 ms` A/V desync pairs and an urgent English E-stop command. Run `.venv/bin/python scripts/omni_lab.py toy 12` to hear `120 ms` desync firsthand, and launch [Sim-16 Micro-Simulator](../assets/readme/lab/sim16_av_lipsync_estop.html?lang=en) alongside [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en).

A talking avatar whose lips lag half a beat breaks immersion instantly. A voice-controlled computer agent operating on stale screenshots clicks the wrong button—or worse, triggers an unauthorized payment. A factory robot arm hearing someone shout "Stop!" plows through its clearance margin because it refuses to interrupt a 1-second action chunk. Beneath all three failures lies the same culprit: **heterogeneous multi-clock desynchronization**. Extending full-duplex speech dialogue (Chapters 9–10) and physical microphone arrays (Chapter 18), this chapter locks the `16–24 kHz` audio master clock to `25–90 FPS` avatars, `0.3–10 FPS` screen-watching GUIs, and `50–1,000 Hz` embodied servo loops.

> **Minimal Operational Metrics & 4 Cross-Domain Terms (Evaluation Red Lines in Ch. 15)**
>
> - **Lip-Sync Audio Lead** $\Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$ (in `ms`; several equations below equivalently write $\Delta_{\mathrm{sync}}$): **positive means audio leads video; negative means audio lags video**. The **ITU-R BT.1359 safety window is `[-125, +45] ms`** and the **EBU R37 strict close-up window is `[-60, +40] ms`**, satisfying $\tau_{\mathrm{lag}} = -\Delta_{\mathrm{AV}}$ (consistent with Ch. 8 Eq. `(8-7)`).
> - **SyncNet Metrics** $\mathrm{LSE\text{-}D}\ (\downarrow)$ / $\mathrm{LSE\text{-}C}\ (\uparrow)$: minimum Euclidean distance between audio and lip embeddings across candidate frame shifts, and median-minus-valley margin. High `LSE-C` does *not* guarantee zero constant lag.
> - **Key Terms**: **Blendshape** denotes 52 facial-muscle activation weights; **3DGS (3-D Gaussian Splatting)** rasterizes hundreds of thousands of 3-D ellipsoids in real time; **DOM / WAI-ARIA** refers to structured browser or OS accessibility trees (distinct from the adaptive interleaved architecture ARIA in Chapters 6 and 11); **Action Chunking** emits a `0.5–2 s` trajectory block per policy pass.

### Core Symbol Reference

| Symbol | Meaning & Engineering Intuition | First Seen |
|---|---|---|
| $\delta_{\mathrm{drift},k}(T),\ \tau_{\mathrm{hold}}^*,\ \mathrm{TTFA}_{\mathrm{AV}}$ | Cumulative crystal clock drift, optimal shared-PTS audio hold buffer, and A/V time-to-first-audio | §19.1.1 |
| $\Delta_{\mathrm{AV}}\ (\Delta_{\mathrm{sync}}),\ \mathrm{LSE\text{-}D/C},\ \delta^*$ | ITU-R BT.1359 audio lead (`[-125, +45] ms`), SyncNet distance/confidence, and sub-frame parabolic shift refinement | §19.2.1 |
| $\alpha,\ \sigma_\infty,\ w(u_k)$ | Dual-anchor pullback strength, steady-state drift bound, and $C^1$ raised-cosine barge-in fade weight | §19.2.2 |
| $\Delta H_{\mathrm{ASD}},\ p_{\mathrm{vis}}$ | Visual active-speaker information gain (bits) and homophene (`/p,b,m/`) WER floor | §19.3.1 |
| $f_{\mathrm{eff}},\ R_{\mathrm{save}},\ N_{\mathrm{vis}}$ | Adaptive screen-capture effective frame rate, visual token savings ratio, and total visual tokens | §19.4.1 |
| $t_{\mathrm{react}},\ d_{\mathrm{stop}},\ v_{\max}$ | Embodied E-stop reaction time, total stopping distance, and maximum safe arm speed for a given clearance | §19.5.3 |

---

<a name="sec-19-1"></a>

## 19.1 Unifying Spine: Multi-Clock Audio-Driven Interfaces & Cross-Rate Math

Pure speech dialogue only downsamples the `16–24 kHz` audio clock by clean integers. Once an agent gains a face, a cursor, or a robotic arm, that single clock fractures into a heterogeneous mesh spanning nearly five orders of magnitude. Under **zero-order hold (ZOH)**, a `25 FPS` lip stream updates every `40 ms` and holds stale frames in between, yielding `40 ms` worst-case staleness, `20 ms` mean staleness, jitter std $T_k / \sqrt{12}$, and true RMS $T_k / \sqrt{3}$ (`E19-03`):

| Subsystem | Rate $f_k$ / Period $T_k$ | Worst ZOH Staleness | ZOH Jitter Std | Core Physical Constraint |
|---|---|---:|---:|---|
| **Audio PCM waveform** | `16–24 kHz` / `0.04–0.06 ms` | `0.06 ms` | `0.02 ms` | Continuous pressure and vocal-tract fidelity |
| **Neural speech codec** | `12.5–50 Hz` / `20–80 ms` | `80.0 ms` | `23.1 ms` | Semantic compression and causal streaming |
| **Lip-motion latents** | `25–30 FPS` / `33.3–40 ms` | `40.0 ms` | `11.5 ms` | Coarticulation and `[-60, +40] ms` sync window |
| **AR / 3DGS rendering** | `60–90 FPS` / `11.1–16.7 ms` | `16.7 ms` | `4.8 ms` | `< 20 ms` motion-to-photon headset comfort |
| **Cloud screen capture** | `0.3–10 FPS` / `100–3,333 ms` | `3,333 ms` | `962 ms` | Visual token cost and context ceiling |
| **Embodied VLA / servo** | `50 Hz` (`1,000 Hz` servo) | `20.0 ms` | `5.8 ms` | Contact impedance stability and stopping distance |

<a name="sec-19-1-1"></a>

### 19.1.1 Crystal Drift, Causal Resampling & the Shared-PTS Multiplexing Law

A multi-clock pipeline behaves like an orchestra where every musician checks their own wristwatch. Even a `100 ppm` mismatch separates two instruments by a third of a second over an hour. Over elapsed duration $T$ (seconds), cumulative skew between subsystem $k$ and the audio master clock depends only on relative oscillator offset $\epsilon_k - \epsilon_{\mathrm{ref}}$ (`ppm`), independent of nominal frame rate:

$$
\delta_{\mathrm{drift},k}(T) = T \cdot (\epsilon_k - \epsilon_{\mathrm{ref}}) \times 10^{-6}\ \mathrm{s} = 10^{-3}\,T\,(\epsilon_k - \epsilon_{\mathrm{ref}})\ \mathrm{ms} \tag{19-1}
$$

Here, $T$ is elapsed runtime in seconds and $\epsilon_k, \epsilon_{\mathrm{ref}}$ are oscillator offsets in parts per million (`ppm`). Nominal rate $f_k$ cancels out because local tick count $T f_k (1 + \epsilon_k \times 10^{-6})$ is divided by $f_k$ when converting ticks back to seconds. If a camera runs `+100 ppm` fast relative to audio, a 1-hour call ($T = 3{,}600\ \mathrm{s}$) accumulates **`360.0 ms`** of drift—`9×` the `+40 ms` close-up avatar ceiling—requiring continuous PLL or ASRC fractional-delay correction.

When resampling a slower source stream $\mathbf{x}[m]$ (rate $f_{\mathrm{src}}$) to high-rate target instants $t_j$, let $m_j = \lfloor t_j f_{\mathrm{src}} \rfloor$ be the latest source index and $\eta_j = t_j f_{\mathrm{src}} - m_j \in [0, 1)$ be fractional progress. Three standard operators trade wall-clock `lookahead` against average group delay $\bar{\tau}_{\mathrm{grp}}$:

$$
\begin{aligned}
\hat{\mathbf{x}}_{\mathrm{ZOH}}(t_j) &= \mathbf{x}[m_j], & \text{lookahead} &= 0,\quad \bar{\tau}_{\mathrm{grp}} = \frac{1}{2 f_{\mathrm{src}}} \\
\hat{\mathbf{x}}_{\mathrm{FOH}}(t_j) &= \mathbf{x}[m_j] + \eta_j\bigl(\mathbf{x}[m_j] - \mathbf{x}[m_j - 1]\bigr), & \text{lookahead} &= 0,\quad \bar{\tau}_{\mathrm{grp}} = 0 \\
\hat{\mathbf{x}}_{\mathrm{lin}}(t_j) &= (1 - \eta_j)\,\mathbf{x}[m_j] + \eta_j\,\mathbf{x}[m_j + 1], & \text{lookahead} &= \frac{1}{f_{\mathrm{src}}},\quad \bar{\tau}_{\mathrm{grp}} = 0
\end{aligned} \tag{19-2}
$$

In Eq. `(19-2)`, $\hat{\mathbf{x}}_{\mathrm{ZOH}}, \hat{\mathbf{x}}_{\mathrm{FOH}}, \hat{\mathbf{x}}_{\mathrm{lin}}$ denote zero-order hold, causal first-order extrapolation, and 1-frame lookahead linear interpolation. Evaluate a `25 Hz` mouth-opening plosive `[0.2, 0.8, 0.2]` (`0 / 40 / 80 ms`) at $t_j = 60\ \mathrm{ms}$ ($\eta_j = 0.5$):

| Resampling Operator | Formula at $t_j = 60\ \mathrm{ms}$ ($\eta_j = 0.5$) | Output | Wall Lookahead | Group Delay | Practical Behavior |
|---|---|---:|---:|---:|---|
| **ZOH (Zero-Order Hold)** | Hold `40 ms` sample `0.8` | `0.8` | `0 ms` | `20 ms` | Zero wait, but pose lags true motion by half a frame |
| **FOH (Causal Extrapolation)** | `0.8 + 0.5 × (0.8 - 0.2)` | **`1.1`** | `0 ms` | `0 ms` | Zero wait, but overshoots `[0, 1]` at turning peaks |
| **Lookahead Linear Interp.** | `0.5 × 0.8 + 0.5 × 0.2` | **`0.5`** | **`40 ms`** | **`0 ms`** | Waits 1 frame, yet `60 ms` pose has zero phase lag |

Upsampling a `2.5 Hz` syllable curve from `25 Hz` to `90 Hz` (`E19-03`), ZOH incurs RMSE **`0.125`** (max step `0.309`), FOH drops to **`0.065`**, and 1-frame linear interpolation cuts RMSE tenfold to **`0.013`** (max step `0.086`). Over the discrete 18-tick beat grid (`90 / 25 = 3.6`), ZOH averages `18.9 ms` staleness and `11.5 ms` jitter std, closely matching the continuous uniform-phase model (`20.0 ms` / `11.5 ms`).

Merging fast audio and slower video requires the **shared presentation-timestamp (PTS) multiplexing law**. If first audio arrives at $t_{\mathrm{aud}}^{(0)}$, video requires $L_{\mathrm{la}}$ lookahead frames (at rate $f_v$) plus render time $\tau_{\mathrm{ren}}$, and network jitter is $\tau_{\mathrm{net}}$, the muxer must hold audio by $\tau_{\mathrm{hold}}^*$ so both streams play on matching PTS ticks:

$$
\tau_{\mathrm{hold}}^* = \frac{L_{\mathrm{la}}}{f_v} + \tau_{\mathrm{ren}}, \qquad \bigl|\Delta_{\mathrm{sync}}^{\mathrm{mux}}\bigr| \le \frac{1}{2 f_v}, \qquad \mathrm{TTFA}_{\mathrm{AV}} = t_{\mathrm{aud}}^{(0)} + \tau_{\mathrm{hold}}^* + \tau_{\mathrm{net}} \tag{19-3}
$$

Here, $\tau_{\mathrm{hold}}^*$ is optimal audio hold, residual skew $\Delta_{\mathrm{sync}}^{\mathrm{mux}}$ is bounded by half a video frame (`<= 20 ms` at `25 FPS`), and $\mathrm{TTFA}_{\mathrm{AV}}$ is end-to-end A/V first-packet latency. In `E19-01` ($t_{\mathrm{aud}}^{(0)} = 140\ \mathrm{ms}, L_{\mathrm{la}} = 3, f_v = 25\ \mathrm{FPS}, \tau_{\mathrm{ren}} = 130\ \mathrm{ms}, \tau_{\mathrm{net}} = 15\ \mathrm{ms}$), shipping raw TTS immediately causes **`+250.0 ms`** audio lead; holding audio by $\tau_{\mathrm{hold}}^* = \mathbf{250.0\ \mathrm{ms}}$ locks skew within `<= 20 ms` at total $\mathrm{TTFA}_{\mathrm{AV}} = \mathbf{405.0\ \mathrm{ms}}$.

![Figure 136: Multi-clock phase-locking architecture for real-time avatars showing the 24 kHz audio master clock, 12.5 Hz speech tokens, shared-PTS alignment from 25–30 fps to 90 Hz, and SRO phase-locked loop drift suppression](../figures_en/fig136_concept_avatar_multiclock_sync.png)

**Figure 136** diagrams the full WebRTC phase-locking loop: the `24 kHz` hardware PCM oscillator defines the sole PTS origin (mapped across clients via RTCP SR), audio waits for render delay $\Delta_{\mathrm{render}}$ before synchronized playout, keyframes upsample to `90 Hz` via SLERP, and the green PLL trajectory clamps `+60 ppm` (`+108 ms` over `30 min`) back inside tolerance.

Keep four operational checks on every production WebRTC avatar pipeline. First, derive all video and motion PTS ticks from the audio hardware clock—never slave audio speed to variable video frames. Second, size the audio hold cap from measured P95 render latency and drop isolated late video frames rather than stretching audio tempo. Third, monitor RTCP SR drift on calls longer than 15 minutes and trigger smooth fractional resampling before skew nears `15 ms`. Fourth, graph $\mathrm{TTFA}_{\mathrm{AV}}$ and $\Delta_{\mathrm{sync}}$ on the same dashboard so nobody quietly disables the hold buffer to game first-packet latency.

> **Failure Boundary**: Equation `(19-3)` assumes bounded tail render latency and total $\mathrm{TTFA}_{\mathrm{AV}}$ under conversational tolerance (`~1.0–1.5 s`). GPU contention spikes or uncompensated long-call drift drain static hold buffers into frame skips and desync.

---

<a name="sec-19-2"></a>

## 19.2 Real-Time Talking Avatars: Sync Windows, Dual-Anchor Drift & Duplex Damping

Giving a full-duplex voice agent an expressive face requires passing three hard gates summarized in Eqs. `(19-4)`–`(19-11)`: asymmetric human sync tolerance, minute-scale diffusion identity stability, and smooth barge-in mouth closure.

> **VLA (Vision-Language-Action) 101 Stepping-Stone & `ARIA` Disambiguation**: A Vision-Language-Action (VLA) model connects a multimodal foundation model directly to robotic perception and servo control, ingesting camera frames, spoken instructions, and contact audio to emit `0.5–2.0 s` action chunks at `5–10 Hz`. Note also that **`ARIA` in this chapter refers exclusively to the web accessibility standard WAI-ARIA**, distinct from the adaptive interleaved architecture ARIA in Chapters 6 and 11.

![Figure 19-ARCH-1: Embodied talking-avatar routes, Voice-to-GUI dual-system safety gates, and Audio-VLA hardware E-stop architecture](../figures_en/svg/svg_arch_ch19_avatar_vgui_audiovla_systems.svg)

**Figure 19-ARCH-1** unifies talking avatars, screen-watching GUI agents, and embodied Audio-VLA robots under a single invariant: slow rendering or planning must never block fast perception or safety loops. The top band contrasts three avatar paradigms—`TaoAvatar` 3DGS (`90 FPS / 11 ms`), cinematic 2-D video diffusion, and dual-anchor streaming DiT (cutting 60-second drift `22.2×` with `120 ms` raised-cosine barge-in damping)—all locked via shared PTS inside **ITU-R BT.1359 `[-125, +45] ms`** and **EBU R37 `[-60, +40] ms`**. The middle and bottom bands mirror digital and physical safety gates. Voice-to-GUI throttles screen capture to `1.0 / 0.3 FPS` (`52.5%` visual token savings), prioritizes WAI-ARIA/DOM grounding, and gates irreversible writes behind verbal approval and reverse rollback. Audio-VLA isolates `> 2 kHz` contact transients (`37.5 dB` hum rejection) and wires a `< 50 ms` local hardware E-stop straight to the servo bus around cloud LLMs and action chunks. Decouple fast reflexes from slow planners whenever lip sync, financial writes, or collision margins are on the line.

<a name="sec-19-2-1"></a>

### 19.2.1 ITU-R BT.1359 Asymmetric Tolerance Window & SyncNet Lag Blind Spots

Because sound travels at only `343 m/s`, distant voices naturally arrive slightly *after* lip motion. Human brains rarely encounter audio arriving before a mouth opens, making viewers far less forgiving of **audio lead (positive values)**. Using unified **ITU-R BT.1359 / EBU R37** lead $\Delta_{\mathrm{sync}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$:

$$
\begin{aligned}
\text{Tight Avatar Window (EBU R37 / BT.1359 prod):} &\quad -60\ \mathrm{ms} \le \Delta_{\mathrm{sync}} \le +40\ \mathrm{ms} \\
\text{Detectability Threshold (ITU-R BT.1359-1):} &\quad -125\ \mathrm{ms} \le \Delta_{\mathrm{sync}} \le +45\ \mathrm{ms} \\
\text{Acceptability Limit (ITU-R BT.1359-1):} &\quad -185\ \mathrm{ms} \le \Delta_{\mathrm{sync}} \le +90\ \mathrm{ms}
\end{aligned} \tag{19-4}
$$

Here, $\Delta_{\mathrm{sync}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$ is positive when audio leads and negative when audio lags. A `60 ms` shift tells the story: `-60 ms` lag stays inside the strict close-up band, whereas `+60 ms` lead violates both the `+40 ms` and `+45 ms` thresholds. Meanwhile, `-120 ms` lag misses the strict close-up window by `60 ms`.

To measure lip sync automatically, SyncNet / Wav2Lip (`arXiv:2008.10010`) sweeps candidate integer frame shifts $s \in [-S, S]$ across valid overlapping frames $\Omega_s$, comparing mouth embeddings $\mathbf{v}_t$ against `200 ms` audio embeddings $\mathbf{a}_{t+s}$:

$$
d(s) = \frac{1}{|\Omega_s|} \sum_{t \in \Omega_s} \bigl\|\mathbf{v}_t - \mathbf{a}_{t+s}\bigr\|_2, \qquad s^* = \arg\min_{s \in [-S, S]} d(s) \tag{19-5}
$$

In Eq. `(19-5)`, $d(s)$ denotes mean Euclidean distance at shift $s$ and $s^* > 0$ means audio must shift right to meet video (audio lags). Distance `LSE-D` and confidence margin `LSE-C` follow directly:

$$
\mathrm{LSE\text{-}D} = d(s^*), \qquad \mathrm{LSE\text{-}C} = \mathrm{median}_{s \in [-S, S]} d(s) - d(s^*) \tag{19-6}
$$

Here, lower `LSE-D` means tighter alignment and higher `LSE-C` indicates a sharper synchronization valley. Fitting a parabola through $s^*$ and its two neighbors breaks the `40 ms` single-frame quantization limit and converts back to BT.1359 lead:

$$
\delta^* = \frac{d(s^*-1) - d(s^*+1)}{2\bigl(d(s^*-1) - 2d(s^*) + d(s^*+1)\bigr)}, \qquad \hat{\Delta}_{\mathrm{sync}} = -\frac{s^* + \delta^*}{f_v}\times 1000\ \mathrm{ms} \tag{19-7}
$$

Here, $\delta^* \in [-0.5, 0.5]$ is the sub-frame offset, $f_v$ is frame rate (`25 FPS`), and the minus sign enforces "audio lag is negative." For $f_v = 25\ \mathrm{FPS}$, valley $s^* = +3$, and $d(+2)=0.72, d(+3)=0.30, d(+4)=0.70$, we obtain $\delta^* = 0.02 / 1.64 \approx +0.012$ frames and $\hat{\Delta}_{\mathrm{sync}} \approx \mathbf{-120.5\ \mathrm{ms}}$. Three test cases in `E19-02` expose the evaluation trap:

| `E19-02` Test Condition (`4.8 s / 25 FPS`) | Valley Shift $s^*$ | Recovered $\hat{\Delta}_{\mathrm{sync}}$ | `LSE-D` ($\downarrow$) | `LSE-C` ($\uparrow$) |
|---|---:|---:|---:|---:|
| **Case A · Zero-offset sync** | `0` | `0.0 ms` | **`0.000`** | **`1.41`** |
| **Case B · 3-frame lag + noise** | `+3` | **`-119.8 ms`** (`0.2 ms` err) | `0.298` | **`1.10`** (masks lag) |
| **Case C · Random mismatched lips** | Any | No physical sync | `1.37` | **`0.031`** (collapses) |

Reporting `LSE-C` alone **completely hides a constant whole-track lag**. Production CI gates must enforce both $\lvert\hat{\Delta}_{\mathrm{sync}}\rvert$ inside the EBU window and low zero-shift distance $d(0)$.

![Figure 78: Avatar single-frame audio-lead red line under unified ITU-R BT.1359 sign convention and SyncNet -120 ms constant-lag blind-spot alert](../figures_en/fig78_ch17_lipsync_itu_bt1359.png)

**Figure 78** reinforces both lessons: on the left, `TaoAvatar (11.1 ms)`, `LivePortrait (18.0 ms)`, and `MuseTalk 1.5 (32.0 ms)` sit inside the `+40 ms` EBU green band while `500 ms`-class streaming diffusion needs PTS audio holding; on the right, the brown dash-dot curve shows a sharp valley (`LSE-C = 1.10`) at `-120 ms`—well outside the strict green band.

> **Listen & Verify 19-A `[Audio Pack v2 Real Percussion Derived]`: Exact `0 ms` Lock vs. `120 ms` Desync (shared gain `0.7616`; lower volume first)**
>
> Both `3.60 s / 16 kHz` clips derive deterministically from a CC0 real ceramic djembe recording (`real_derived_dsp`) with identical export gain `0.7616` and RMS `-18.0 dBFS`. Pair them with a stopwatch or the visual beat pulse in `toy 12` (flashing every `500 ms` at `0.40, 0.90, 1.40, 1.90, 2.40, 2.90 s`) to feel an exact `+120 ms` (`+1,920` samples) lag:
>
> | Audio Clip (Audio Pack v2) | Strike Timestamps | Offset vs. Visual Grid | Sync Diagnosis |
> |---|---|---|---|
> | [`av_sync_0ms.wav`](../assets/audio/v2/scenes/av_sync_0ms.wav) | `0.40, 0.90, 1.40, 1.90, 2.40, 2.90 s` | $\Delta_{\mathrm{sync}} = \mathbf{0.0\ \mathrm{ms}}$ | Drum onsets lock tightly onto visual beats inside `[-60, +40] ms` |
> | [`av_sync_plus120ms_desync.wav`](../assets/audio/v2/scenes/av_sync_plus120ms_desync.wav) | `0.52, 1.02, 1.52, 2.02, 2.52, 3.02 s` | Delayed `+120.0 ms` (BT.1359 **`-120.0 ms`**) | Audible gap after every visual flash; `60 ms` past the strict close-up limit |
>
> **Try It Now (`omni-lab toy 12`)**: Run `.venv/bin/python scripts/omni_lab.py toy 12` (supports `--in your_voice.wav`) to reproduce and verify the `120 ms` A/V desync contrast in 10 seconds.

<a name="sec-19-2-2"></a>

### 19.2.2 Three Rendering Paradigms & Dual-Anchor Temporal Forcing Against Drift

Audio-driven avatar stacks fall into three motion-bridge paradigms. The full 2026 catalog of 26 open and commercial systems, compute footprints, and four-tier license audits lives in the [Ecosystem & Compliance Atlas](../site_en/ecosystem.html#tab-repos) and [HB-06 §3.3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3-3):

| Rendering Paradigm | Typical Frame / First-Frame Latency | Typical Compute Footprint | Expressiveness & Key Constraints |
|---|---|---|---|
| **Track 1 · 3DGS / Implicit Keypoints** (`TaoAvatar`, `Ditto`, `LivePortrait`) | `11–45 ms` (`30–90 FPS`) | Single consumer GPU or XR headset | Zero drift, ultra-low latency; constrained large head turns and cloth physics; swap non-commercial InsightFace detectors before commercial release |
| **Track 2 · Cinematic 2-D Video DiT** (`Wan2.2-S2V`, `InfiniteTalk`) | Seconds to offline | Single/multi data-center GPU | Full-body gestures and filmic realism; unsuitable for interactive low-latency dialogue |
| **Track 3 · Streaming Diffusion & Duplex** (`Live Avatar`, `AvatarForcing`) | `34–514 ms` (with lookahead) | Single-GPU 1.3B or multi-GPU 14B (`5×H800/H100`) | Natural dynamics over minute-long streams; requires dual-anchor drift control and PTS hold; verify multi-GPU vs. single-GPU claims |

Minute-scale **identity drift** is the hardest failure mode of streaming video diffusion: asking a painter to copy each frame only from the previous frame inevitably distorts facial geometry. Let $\mathbf{e}_t \in \mathbb{R}^D$ be latent drift from reference frame 0, with independent per-step denoising noise $\boldsymbol{\varepsilon}_t \sim \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I}_D)$. Open-loop autoregressive rollout accumulates a random walk whose RMS grows unboundedly as $\sqrt{t}$ (`E19-04`):

$$
\mathbf{e}_{t} = \mathbf{e}_{t-1} + \boldsymbol{\varepsilon}_t = \sum_{j=1}^{t} \boldsymbol{\varepsilon}_j \implies \mathbb{E}\!\left[\frac{1}{D}\|\mathbf{e}_t\|_2^2\right] = t\,\sigma^2, \qquad \mathrm{RMSE}_{\mathrm{AR}}(t) = \sigma\sqrt{t} \tag{19-8}
$$

Here, $\mathbf{e}_t$ is latent deviation at frame $t$ and $\sigma$ is per-step denoising perturbation std. Both `Live Avatar` (Rolling Sink Frame Mechanism) and `AvatarForcing` (Dual-Anchor KV Forcing) tether each step back toward frame 0 with pullback strength $\alpha \in (0, 1)$:

$$
\mathbf{e}_t = \mathbf{x}_t - \mathbf{x}_0 = (1 - \alpha)\,\mathbf{e}_{t-1} + \boldsymbol{\varepsilon}_t = \sum_{j=1}^{t} (1 - \alpha)^{t-j}\,\boldsymbol{\varepsilon}_j \tag{19-9}
$$

In Eq. `(19-9)`, $(1 - \alpha)$ denotes single-step retention of prior drift and $\mathbf{x}_0$ is the anchor latent. Summing the geometric series locks infinite-horizon drift below a tiny steady-state ceiling $\sigma_\infty = \sigma / \sqrt{2\alpha - \alpha^2}$:

$$
\mathbb{E}\!\left[\frac{1}{D}\|\mathbf{e}_t\|_2^2\right] = \sigma^2 \sum_{k=0}^{t-1} (1 - \alpha)^{2k} = \sigma^2\,\frac{1 - (1 - \alpha)^{2t}}{1 - (1 - \alpha)^2} \;\xrightarrow{t \to \infty}\; \frac{\sigma^2}{2\alpha - \alpha^2} \tag{19-10}
$$

Here, taking $\alpha \to 0^+$ recovers the unbounded random walk $t\sigma^2$, while $\alpha \to 1^-$ freezes pose to the reference photo. At `25 FPS` over `60 s` ($t = 1{,}500$ frames) with $\sigma = 0.025$ and $\alpha = 0.18$, open-loop drift climbs to **`0.968`** (`E19-04` measured `1.005`), whereas dual-anchor forcing caps drift at **`0.044`** (measured `0.045`)—a **`22.2×`** reduction.

![Figure 164: 60-second open-loop autoregressive avatar drift divergence versus dual-anchor temporal forcing steady-state convergence and latency-expressiveness trade-off across three rendering paradigms](../figures_en/fig164_ch18_avatar_drift_and_paradigms.png)

**Figure 164** plots 60-second linear variance blowup against steady-state convergence ($\alpha = 0.15$ cuts RMSE by `20.4×`) alongside the latency-expressiveness frontier on the right. Specifically, panel `(b)` maps four representative reference systems across the spectrum: offline pixel DiT models cluster on the right for cinematic full-body motion and lighting, including `Hallo3` (~`1,800 ms`), `Sonic` (~`2,400 ms`), and `OmniHuman-1.5` (~`3,400 ms`). Mid-tier streaming diffusion includes the `40 FPS` facial-streaming prototype `VASA-1` (~`170 ms`) alongside `500 ms`-class duplex stacks, whereas 3DGS and implicit-keypoint pipelines sit on the far left inside the `40 ms` EBU R37 green band. During large head turns or abrupt lighting shifts, overly rigid static anchors can cause facial ghosting—refresh local keyframe anchors on demand.

#### Case-09 Part I: One-Second Talking-Avatar Frame-by-Frame Trace & Four-Clip Audition

Continuing our real-time embodied **Case-09** scenario, the system must play a `1.0 s` spoken answer across `t = 0–1,000 ms` while driving synchronized lip motion under our unified convention $\Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$, checked strictly against **ITU-R BT.1359 `[-125, +45] ms`** and **EBU R37 `[-60, +40] ms`**. Assuming first TTS audio arrives at `t = 140 ms`, the table below traces `2-D` pixel video diffusion (`> 350 ms` chunk render, taken as `380 ms`) against `3DGS / Blendshape 90 Hz` (`11.1 ms/frame`, `< 45 ms` total render, taken as `28 ms`):

| Wall Clock | Route A: 2-D Diffusion (`380 ms` render, unheld audio) | Route B: 3DGS / Blendshape 90 Hz (`28 ms` render) | Lip-Sync Verdict ($\Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$) |
|---:|---|---|---|
| `0 ms` | TTS starts decoding; video awaits first acoustic chunk | Same; `90 Hz` rasterizer stands ready | Silent baseline; shared PTS origin locked |
| `140 ms` | First audio plays immediately; 2-D diffusion still denoising | First audio ready and fed into Blendshape solver | Route A speaks while lips remain frozen |
| `168 ms` | 2-D diffusion still denoising (audio leads `+28 ms` and growing) | First `90 Hz` lip frame renders (`28 ms` after audio) | Unheld Route B gives $\Delta_{\mathrm{AV}} = \mathbf{+28\ \mathrm{ms}}$, inside EBU `[-60, +40] ms` |
| `250 ms` | `110 ms` of speech played; avatar face still static | `8` frames rendered (a `28 ms` hold keeps $\lvert\Delta_{\mathrm{AV}}\rvert \le 5.6\ \mathrm{ms}$) | Route A approaches the BT.1359 cliff; Route B locks tightly |
| `520 ms` | First 2-D video chunk finally lands: $\Delta_{\mathrm{AV}} = 520 - 140 = \mathbf{+380\ \mathrm{ms}}$ | Smooth `90 Hz` articulation with zero identity drift | Route A breaches **BT.1359 `+45 ms`** (holding `380 ms` spikes TTFA to `520 ms`) |
| `1,000 ms` | Speech ends while video trails by `380 ms` | Frame 90 closes cleanly on final phoneme | Route B delivers `< 190 ms` TTFA inside both green bands |

For ear verification, pair the Audio Pack v2 percussion anchors [`av_sync_0ms.wav`](../assets/audio/v2/scenes/av_sync_0ms.wav) ($\Delta_{\mathrm{AV}} = 0\ \mathrm{ms}$) and [`av_sync_plus120ms_desync.wav`](../assets/audio/v2/scenes/av_sync_plus120ms_desync.wav) ($\Delta_{\mathrm{AV}} = -120\ \mathrm{ms}$) with the real male speech lip-sync anchor [`ch18_avatar_lipsync_anchor.wav`](../codes/chapters/ch18/audio/ch18_avatar_lipsync_anchor.wav) and its 3-frame lagged twin [`ch18_avatar_desync_lag120ms.wav`](../codes/chapters/ch18/audio/ch18_avatar_desync_lag120ms.wav) (shared gain `1.1806`; visual beats at `0.32 / 0.80 / 1.28 / 1.76 / 2.24 s`). Hearing `-120 ms` lag confirms why barely scraping inside BT.1359 `-125 ms` still fails EBU R37 `-60 ms` by `60 ms`.

<a name="sec-19-2-3"></a>

### 19.2.3 Disambiguating Near-Identical Titles & Duplex Barge-In Raised-Cosine Damping

Watch for two distinct 2026 papers with nearly identical names: **`Avatar Forcing`** (with space, `arXiv:2601.00664`, KAIST) applies causal diffusion forcing plus DPO for natural listener nodding and social presence; **`AvatarForcing`** (no space, `arXiv:2603.14331`) uses a 1.3B 1-step sliding window with dual anchors for single-GPU minute-scale drift-free rendering.

During full-duplex barge-in, audio mutes in `< 50 ms`, but `4–12` video frames often sit queued. Dropping them causes jaw snap; draining them causes awkward silent lip flapping. Production engines cross-fade speaking and listening motion latents over $K$ frames (e.g. $K = 3$, `120 ms`) at progress $u_k = k / (K+1)$ using a **$C^1$ raised-cosine weight** $w(u) = \tfrac{1}{2}(1 - \cos(\pi u))$ whose endpoint velocity vanishes identically:

$$
\mathbf{m}(t_{\mathrm{int}} + k - 1) = \bigl(1 - w(u_k)\bigr)\,\mathbf{m}_{\mathrm{spk}}(t_{\mathrm{int}} + k - 1) + w(u_k)\,\mathbf{m}_{\mathrm{lst}}(t_{\mathrm{int}} + k - 1) \tag{19-11}
$$

In Eq. `(19-11)`, $t_{\mathrm{int}}$ denotes the interrupt frame and $\mathbf{m}_{\mathrm{spk}}, \mathbf{m}_{\mathrm{lst}}$ are speaking and listening motion codes. For $K = 3$ (`120 ms`), $u_k \in \{0.25, 0.50, 0.75\}$ yields weights `{0.146, 0.500, 0.854}`, smoothly closing an open mouth (`0.80 -> 0.00`) via `0.68 -> 0.40 -> 0.12`. `E19-05` contrasts all three strategies:

| Barge-In Strategy (`25 FPS`, 8 queued frames) | Silent Lip Flap | Peak Velocity | Peak Accel. | Engineering Verdict |
|---|---:|---:|---:|---|
| **Hard cut (drop queue)** | **`0 ms`** | `0.57` | `0.57` | Instant jaw snap; visible twitch |
| **Drain queue (play all 8 frames)** | `320 ms` | Smooth | Smooth | Mouth keeps flapping silently for a third of a second |
| **`120 ms` raised cosine ($K = 3$)** | **`60 ms` half-life** | **`0.30`** (`1.91×` drop) | **`0.15`** (`3.74×` drop) | Zero endpoint velocity; natural closure |

Driving listener head nods causally from user prosody envelopes (`200 ms` window) lifts phrase-boundary cross-correlation from `-0.015` (static idle loop) to **`0.480`**. Avoid $K = 1$ (retains snap) or `> 250 ms` (revives flapping), and switch to SLERP for large head rotations.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim16_av_lipsync_estop.html?lang=en&embed=1" data-sim-title="Sim-16 Kernel Lab: Cross-Rate Resampling Lip-Sync Lock & Embodied Voice E-Stop Clearance">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-16 Kernel Lab — Cross-Rate Resampling Lip-Sync Lock &amp; Embodied Voice E-Stop Clearance
      <span class="sim-embed-sub">Load on demand · Tab 1 slides ITU/EBU lip-sync offset with audible beat preview; Tab 2 compares 25→90 Hz resampling and VoiceGuard local E-stop vs. cloud action-chunk collision envelopes</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Guided Experiment ([Open Sim-16 Fullscreen](../assets/readme/lab/sim16_av_lipsync_estop.html?lang=en))**: In Tab 1, trigger `Case A (+75 ms audio lead)` and `Case B (unheld TTS +250 ms)` to see why PTS audio holding is mandatory. In Tab 2, trigger `Case C (cloud LLM + 1.0 s chunk hitting 50.9 cm)` against the `4.7 cm` local hardware bypass.

---

<a name="sec-19-3"></a>

## 19.3 `[★★ Advanced Elective]` Audio-Visual Perception: ASD & the Homophene Ceiling

In crowded rooms, vision also rescues audio—resolving *who* is speaking and recovering intelligibility in heavy noise.

<a name="sec-19-3-1"></a>

### 19.3.1 Bayesian Active Speaker Detection (ASD) & Information Gain

With $M$ faces on screen, mono VAD knows speech is active ($p_{\mathrm{vad}}$) but cannot pick the talker. Combining short-window lip-to-energy correlation scores $c_m$ through temperature-scaled softmax weights $w_m$ ($T_{\mathrm{temp}} > 0$) yields the speaker posterior and uncertainty reduction (`E19-06`):

$$
P(\text{speaker} = m \;\vert\; \mathbf{a}, \mathbf{V}) = p_{\mathrm{vad}} \cdot \frac{\exp(c_m / T_{\mathrm{temp}})}{\sum_{j=1}^{M} \exp(c_j / T_{\mathrm{temp}})}, \qquad \Delta H_{\mathrm{ASD}} = H_{\mathrm{prior}} - H_{\mathrm{post}} = \log_2 M - \left(-\sum_{m=1}^{M} w_m \log_2 w_m\right) \tag{19-12}
$$

Here, $p_{\mathrm{vad}}$ is audio speech probability, $c_m$ is face $m$'s lip-motion correlation, $T_{\mathrm{temp}} > 0$ sharpens the softmax, $w_m$ is visual attribution weight, and $\Delta H_{\mathrm{ASD}}$ is information gain in `bits`. With three faces ($M = 3, p_{\mathrm{vad}} = 0.92, c = (0.08, 0.78, 0.14), T_{\mathrm{temp}} = 0.18$), audio-only splits `0.307` per person, while lip fusion lifts speaker 2 to **`0.877`**—contributing **`1.27 bits`** of gain. Masks, side profiles, or off-screen voices collapse lip correlation; gate on minimum correlation and cross-check with Chapter 18 array DOA.

![Figure 19-SVG-1: Three-person active speaker detection (ASD) lip-motion focus and bilabial /p,b,m/ homophene viseme collapse](../figures_en/svg/svg_ch19_asd_viseme_fusion.svg)

**Figure 19-SVG-1** connects both visual-fusion bounds side by side. Left panel `(a)` traces three-speaker Bayesian ASD focus ($p_{\mathrm{vad}} = 0.92, T = 0.18$): an uninformative audio prior splits probability evenly (`30.7%` each, $H = 1.59\ \mathrm{bits}$), whereas lip-motion correlation (`c1 = 0.08`, `c2 = 0.78`, `c3 = 0.14`) concentrates `87.7%` posterior mass onto Speaker 2 (`+1.27 bits` gain). Right panel `(b)` shows why pure lip-reading still stalls near a `~36%` error floor when bilabial visemes collapse onto identical lip closures.

<a name="sec-19-3-2"></a>

### 19.3.2 Audio-Visual Speech Recognition (AV-ASR) & the Homophene Ceiling

Lip-reading salvages noisy speech, yet hits an anatomical wall known as **homophene ambiguity**: bilabials `/p, b, m/` look identical on the lips because voicing and velum opening happen invisibly inside the vocal tract (Figure 19-SVG-1, right). Modeling excess error via a logistic curve $p_{\mathrm{exc}}(\gamma) = [1 + \exp(\beta_{\mathrm{snr}}(\gamma - \gamma_0))]^{-1}$ with clean audio floor $p_{a0}$ and visual homophene ceiling $p_{\mathrm{vis}}$ (`E19-06`):

$$
\mathrm{WER}_{\mathrm{A}}(\gamma) = p_{a0} + (1 - p_{a0})\,p_{\mathrm{exc}}(\gamma), \qquad \mathrm{WER}_{\mathrm{AV}}(\gamma) = p_{a0} + (p_{\mathrm{vis}} - p_{a0})\,p_{\mathrm{exc}}(\gamma) \tag{19-13}
$$

In Eq. `(19-13)`, $\gamma$ denotes acoustic SNR (`dB`) and $\gamma_0, \beta_{\mathrm{snr}}$ set midpoint and slope. Solving for the SNR shift that hits the same target error $e^* \in (p_{a0}, p_{\mathrm{vis}})$ yields effective SNR gain:

$$
\Delta \mathrm{SNR}_{\mathrm{eff}}(e^*) = \frac{1}{\beta_{\mathrm{snr}}}\left(\ln\frac{1 - e^*}{e^* - p_{a0}} - \ln\frac{p_{\mathrm{vis}} - e^*}{e^* - p_{a0}}\right) = \frac{1}{\beta_{\mathrm{snr}}}\ln\frac{1 - e^*}{p_{\mathrm{vis}} - e^*} \tag{19-14}
$$

Here, $\Delta \mathrm{SNR}_{\mathrm{eff}}(e^*)$ is measured in `dB`. At $p_{a0} = 0.03, p_{\mathrm{vis}} = 0.36, \gamma_0 = -2\ \mathrm{dB}, \beta_{\mathrm{snr}} = 0.30$, lip-reading buys $\frac{\ln 5}{0.30} \approx \mathbf{+5.36\ \mathrm{dB}}$ at $e^* = 0.20$, cutting `-5 dB` WER from `72.0%` to `26.5%`. At `-15 dB`, however, WER still plateaus at **`35.4%`**, pinned right against the `36%` homophene ceiling.

---

<a name="sec-19-4"></a>

## 19.4 Adaptive Screen-Watching & Voice-to-GUI Confirmation Gates

Screen-aware voice assistants face the opposite clock mismatch: sustaining `16–24 kHz` live conversation while throttling screen frames and orchestrating multi-second UI actions safely.

<a name="sec-19-4-1"></a>

### 19.4.1 Adaptive Frame-Rate Throttling for Live Screen Streams

Pushing raw `30 FPS` screen video (`258` visual tokens/frame) to the cloud burns `464,400` tokens every minute. Current pricing for commercial live APIs (`gemini-live-1`, `gemini-live-duplex-1`, `gpt-live-1.2`) and open duplex stacks (`MiniCPM-o 4.5`, `MoshiVis`, `Qwen-Live-Harness`, LiveKit Agents) lives in the [Ecosystem & Compliance Atlas](../site_en/ecosystem.html#tab-pricing). Beneath all of them sit two universal rules: **active/idle dual-rate sampling** and **drop-old-keep-latest congestion control**.

For session length $T$ (s), active-screen fraction $\rho_{\mathrm{act}} \in [0, 1]$, active/idle rates $f_{\mathrm{act}}, f_{\mathrm{idle}}$, and $N_{\mathrm{tok}}$ tokens/frame (`E19-07`):

$$
f_{\mathrm{eff}} = \rho_{\mathrm{act}}\,f_{\mathrm{act}} + (1 - \rho_{\mathrm{act}})\,f_{\mathrm{idle}}, \qquad R_{\mathrm{save}} = 1 - \frac{f_{\mathrm{eff}}}{f_{\mathrm{fix}}}, \qquad N_{\mathrm{vis}} = T\,f_{\mathrm{eff}}\,N_{\mathrm{tok}} \tag{19-15}
$$

In Eq. `(19-15)`, $f_{\mathrm{eff}}$ denotes weighted effective FPS, $R_{\mathrm{save}}$ is savings versus fixed baseline $f_{\mathrm{fix}}$, and $N_{\mathrm{vis}}$ is total visual tokens consumed. Over a 1-hour call ($N_{\mathrm{tok}} = 258$, pedagogical rate `1.00 USD / 1M` tokens), switching from fixed `1.0 FPS` (`928,800` tokens) to `1.0 / 0.3 FPS` adaptive capture delivers immediate savings:

| Active Screen Share $\rho_{\mathrm{act}}$ | Effective Rate $f_{\mathrm{eff}}$ | 1-Hour Frames | 1-Hour Visual Tokens | Savings vs. 1 / 5 FPS | Est. Cost (USD) |
|---:|---:|---:|---:|---|---:|
| `0%` (static reading) | `0.300 FPS` | `1,080` | `278,640` | `70.0%` / `94.0%` | `0.28` |
| **`25%` (typical office)** | **`0.475 FPS`** | `1,710` | `441,180` | **`52.5%`** / **`90.5%`** | `0.44` |

Under uplink congestion, always **drop stale queued frames and send only the newest screenshot** so the agent never clicks expired coordinates.

<a name="sec-19-4-2"></a>

### 19.4.2 Voice-to-GUI Hybrid Grounding, End-to-End Models & Confirmation Gates

Spoken dialogue expects `300–800 ms` turns, whereas multi-step GUI workflows run `5–30 s`. Modern systems combine two complementary routes:

- **End-to-End Speech + Screenshot Grounding (`UITron-Speech`, `arXiv:2506.11127`)**: Cascaded ASR-to-GUI pipelines propagate proper-noun or accent transcription errors straight into wrong clicks. `UITron-Speech` conditions an omni-modal backbone directly on raw speech and screenshots to emit GUI actions end to end.
- **Four Production Orchestration Rules (Connecting Ch. 10 `Gander` Dual-System Decoupling)**:
  1. **DOM / Accessibility Tree First, Pixel Coordinates Second**: Structured Playwright DOM, WAI-ARIA (web accessibility standard, distinct from the adaptive interleaved architecture ARIA in Chapters 6 and 11), macOS AX, and Windows UIA actions run `0.2–0.6 s/step` with deterministic targeting; fall back to vision pixel grounding (`1.0–2.5 s/step`) only on custom `<canvas>` or remote desktops.
  2. **Asynchronous Spoken Narration**: Run `Observe -> Orient -> Act -> Verify` in the background while the fast voice front-end narrates progress aloud.
  3. **Mid-Flight Barge-In & Reverse Rollback**: If the user cancels mid-workflow, abort pending steps immediately and emit a reverse-order compensation log for reversible edits.
  4. **Mandatory Verbal Confirmation for Irreversible Writes**: Hard-block wire transfers, database drops, and outbound emails until explicit spoken authorization is captured.

| Grounding Channel | Typical Interfaces | Step Latency & Stability | When to Use |
|---|---|---|---|
| **Structured DOM / Accessibility Tree** | Playwright DOM, ARIA, macOS AX, Windows UIA | `0.2–0.6 s`; deterministic node IDs, low token cost | Standard web forms and native desktop apps (default) |
| **Visual Pixel Grounding** | Screenshot $\to$ predicted `(x, y)` click | `1.0–2.5 s`; vulnerable to DPI scaling and popups | Custom `<canvas>` apps and remote desktops (fallback) |

In `E19-08`'s four-step invoice flow—Step 1 open dashboard (DOM, reversible, `0.45 s`), Step 2 filter Q3 invoices (DOM, reversible, `0.35 s`), Step 3 click canvas export (pixel fallback, reversible, `1.40 s`), Step 4 submit bank wire (DOM, **irreversible**, `0.40 s`)—the orchestrator pauses at `2.20 s` without verbal approval. Approved completion takes **`2.60 s`**, with the single pixel fallback eating `1.40 s` (`53.8%`). Interrupting at `1.10 s` aborts Steps 3–4 and outputs reverse rollback plan `[Step 2, Step 1]`.

Encoding three explicit permission tiers prevents ASR slips from causing business incidents:

| Action Risk Tier | Representative Actions | Confirmation Gate Policy | Mid-Flight Voice Barge-In |
|---|---|---|---|
| **Tier 1 · Read-Only** | Scroll, filter table, inspect report | Run asynchronously and summarize aloud | Cancel query immediately; no rollback needed |
| **Tier 2 · Reversible Edit** | Fill draft form, switch tab, save draft | Execute while reading key fields aloud | Cancel remaining steps; unwind completed steps in reverse |
| **Tier 3 · Irreversible External Write** | Wire transfer, delete records, send email | Hard block; read amount/recipient aloud and require explicit consent | Cancel instantly before approval; never pre-submit |

![Figure 137: Screen-watching Voice-to-GUI digital confirmation gate with smart-glasses power ledger (top) and embodied Audio-VLA local <50 ms E-stop bypass (bottom)](../figures_en/fig137_concept_voice_gui_audiovla.png)

**Figure 137** places digital and physical safety gates side by side: panel `(a)` stops `"Transfer 200 USD"` at a red digital confirmation gate alongside smart-glasses battery budgets, while panel `(b)` depicts an embodied robot's local hardware E-stop bypass running independently of the slow semantic VLA.

---

<a name="sec-19-5"></a>

## 19.5 Embodied E-Stop Bypass Architecture & Wearable Edge-Cloud Gating

In physical spaces, sound serves as both an occlusion-free tactile channel and a millisecond-scale safety circuit. Full embodied VLA lineages (`π0 -> π1`, `GR00T N1`) and Audio-VLA frameworks (`VITA-E`, `Audio-VLA`, `HEAR`, `ListenVLA`, `SocialVLA`, `VoiceGuard`) live in the [Ecosystem & Compliance Atlas](../site_en/ecosystem.html#tab-repos); this section concentrates on control and safety principles.

<a name="sec-19-5-1"></a>

### 19.5.1 The Open-Loop E-Stop Blind Spot of Action Chunking

To bridge a `5–10 Hz` vision-language policy with a `1,000 Hz` joint servo loop, mainstream VLAs output `0.5–2.0 s` trajectories at once (**Action Chunking**). While executing a queued chunk, however, the arm runs nearly open-loop: if a bystander shouts "Stop!" at `0.2 s`, waiting for cloud inference plus remaining chunk execution drives the arm straight through its clearance envelope.

<a name="sec-19-5-2"></a>

### 19.5.2 High-Frequency Isolation of Tactile Contact Transients

When cameras are occluded by a gripper, a microphone acts as an occlusion-free tactile sensor. Servo motors and harmonic drives emit steady `60–800 Hz` hum (often `> 30 dB` louder than contact), whereas snap-fit clicks or hard impacts last `~1 ms` and spread across `2–8 kHz` by time-frequency uncertainty. Band-passing `>= 2 kHz` at `16 kHz` sampling rejects motor hum dramatically (`E19-09` achieves **`37.5 dB`** hum suppression).

Because sustained slip corrupts ordinary sample variance, `E19-09` calibrates a baseline median absolute deviation (MAD, scaled by `1.4826`) over an initial `80`-frame quiet prefix to score per-frame anomalies $z[\ell]$, then computes raw high-frequency fourth-order kurtosis $\kappa_{\mathrm{raw}}$ on active frames ($z \ge 5.5$):

- **Elastic snap impact (latch click)**: concentrates energy into a razor spike—`E19-09` measures `10 ms` duration and raw kurtosis **`10.4`** (well above Gaussian `3.0`).
- **Sustained scrape / slip (cup sliding)**: spreads energy across time—`E19-09` measures `445 ms` duration and raw kurtosis **`3.71`**, near Gaussian friction noise (`3.0`).

In shops with high-speed grinding or air nozzles above `2 kHz`, cross-check wrist contact microphones against joint torque sensors to reject ambient false positives.

<a name="sec-19-5-3"></a>

### 19.5.3 Local Hardware E-Stop Bypass & Multimodal Early Pre-emption

Like an automotive airbag, the only physical remedy for slow action-chunk blocking is a **local hardware E-stop bypass wired directly to the servo bus** (`VoiceGuard`, `2611.19984`, reports `210 ms` median end-of-word to final joint stop on a fixed tray benchmark). Summing frame, detection, bus, cloud LLM, and residual chunk latencies into total reaction time $t_{\mathrm{react}}$, an arm moving at $v_0 \ge 0$ with max deceleration $a_{\mathrm{brake}} > 0$ travels total stopping distance $d_{\mathrm{stop}}$ (`E19-10`, pedagogical kinematics—not a substitute for ISO/TS 15066 physical certification):

$$
t_{\mathrm{react}} = t_{\mathrm{frame}} + t_{\mathrm{det}} + t_{\mathrm{bus}} + t_{\mathrm{llm}} + t_{\mathrm{chunk}}, \qquad d_{\mathrm{stop}}(v_0) = \underbrace{v_0\,t_{\mathrm{react}}}_{d_{\mathrm{react}}} + \underbrace{\frac{v_0^2}{2\,a_{\mathrm{brake}}}}_{d_{\mathrm{decel}}} \tag{19-19}
$$

Here, $t_{\mathrm{frame}}, t_{\mathrm{det}}, t_{\mathrm{bus}}$ are local capture, detection, and bus delays, $t_{\mathrm{llm}}, t_{\mathrm{chunk}}$ are cloud inference and residual chunk delays, and $d_{\mathrm{react}}, d_{\mathrm{decel}}$ are reaction-coast and braking displacements. Solving $d_{\mathrm{stop}}(v) \le d_{\mathrm{clear}}$ gives maximum safe speed $v_{\max}$ for clearance $d_{\mathrm{clear}}$:

$$
v_{\max} = -a_{\mathrm{brake}}\,t_{\mathrm{react}} + \sqrt{\bigl(a_{\mathrm{brake}}\,t_{\mathrm{react}}\bigr)^2 + 2\,a_{\mathrm{brake}}\,d_{\mathrm{clear}}} = a_{\mathrm{brake}}\left(\sqrt{t_{\mathrm{react}}^2 + \frac{2\,d_{\mathrm{clear}}}{a_{\mathrm{brake}}}} - t_{\mathrm{react}}\right) \tag{19-20}
$$

Here, taking the limit $t_{\mathrm{react}} \to 0$ recovers the mechanical bound $\sqrt{2 a_{\mathrm{brake}} d_{\mathrm{clear}}}$, whereas long delays pin $v_{\max} \approx d_{\mathrm{clear}} / t_{\mathrm{react}}$ so stronger brakes barely help. At $v_0 = 0.35\ \mathrm{m/s}$, $a_{\mathrm{brake}} = 2.5\ \mathrm{m/s^2}$, and clearance $d_{\mathrm{clear}} = 15.0\ \mathrm{cm}$ (braking distance fixed at `2.45 cm`), architecture separates safety from collision:

| E-Stop Architecture (`E19-10`) | Reaction Time $t_{\mathrm{react}}$ | Reaction Coast $d_{\mathrm{react}}$ | Total Stop vs. `15 cm` Limit | Max Safe Speed $v_{\max}$ |
|---|---:|---:|---|---:|
| **Local hardware bypass** | `65 ms` | `2.28 cm` | **`4.73 cm`** (`10.3 cm` margin) | **`0.719 m/s`** |
| **Cloud + half chunk** | `885 ms` | `30.98 cm` | **`33.43 cm`** (`18.4 cm` overshoot) | `0.163 m/s` |
| **Cloud + full chunk** | `1,385 ms` | `48.48 cm` | **`50.93 cm`** (`35.9 cm` overshoot) | **`0.107 m/s`** (`6.7×` slower) |

`SocialVLA` (`2610.02360`) buys even earlier warning by fusing paralinguistic gasps $g$, visual flinching $v$, and spoken stop commands $s$ via net log-likelihood ratios (subtracting baseline prior $\pi_0$ per stream to avoid double-counting):

$$
\mathrm{LLR}_{\mathrm{fused}}(t) = \sum_{c \in \{g, v, s\}} \left(\ln\frac{p_c(t)}{1 - p_c(t)} - \ln\frac{\pi_0}{1 - \pi_0}\right) \ge \theta_{\mathrm{hold}} \tag{19-21}
$$

In Eq. `(19-21)`, $p_g, p_v, p_s$ denote gasp, visual-flinch, and spoken-stop probabilities, $\pi_0$ is baseline prior, and $\theta_{\mathrm{hold}}$ is the hold threshold (`nats`). Frame-by-frame fusion in `E19-11` (`25 FPS`, $\pi_0 = 0.05$, prior log-odds `-2.94`, threshold `3.5`):

| Frame & Timestamp | Stream Probs $(p_g, p_v, p_s)$ | Net Evidence $(\mathrm{LLR}_g, \mathrm{LLR}_v, \mathrm{LLR}_s)$ | Fused Score vs. `3.5` |
|---|---|---|---|
| Frame 5 (`200 ms`) | `(0.42, 0.05, 0.05)` | `(2.62, 0.00, 0.00)` | `2.62 < 3.5` (hold off) |
| **Frame 6 (`240 ms`)** | `(0.68, 0.35, 0.05)` | `(3.70, 2.33, 0.00)` | **`6.02 >= 3.5`** (multimodal early halt) |
| Frame 14 (`560 ms`) | `(0.05, 0.05, 0.88)` | `(0.00, 0.00, 4.94)` | **`4.94 >= 3.5`** (speech-only trigger) |

Combining a startled gasp with body recoil triggers at `240 ms`—**`320 ms`** ahead of the completed stop word (`560 ms`), saving **`11.2 cm`** of travel at `0.35 m/s` (apply cross-modal correlation discounting in noisy shops to curb false alarms from benign loud bangs).

![Figure 19-SVG-2: Cross-rate 25 to 90 Hz resampling comparison and embodied voice E-stop braking clearance envelope](../figures_en/svg/svg_ch19_av_sync_estop.svg)

![Figure 79: Embodied Audio-VLA >2 kHz contact micro-transient detection (kurtosis 10.37 and z around 30) and local 65 ms E-stop braking clearance envelope](../figures_en/fig79_ch17_audiovla_multiclock_control.png)

**Figure 19-SVG-2** and **Figure 79** capture the chapter's unifying rule: slow branches (`25 Hz` video or `1 Hz` action chunks) must never block fast perception or safety loops. In Figure 19-SVG-2(a), the `3.6×` non-integer step from `25 Hz` (`40.0 ms`) to `90 Hz` (`11.11 ms`) creates a repeating `4-4-3` tick ZOH staircase jitter that linear interpolation smooths out; panel `(b)` pairs that cross-rate lesson with embodied braking clearance. Meanwhile, the blue double arrow in Figure 79(b) marks the `11.2 cm` saved by `320 ms` multimodal early warning.

> **Listen & Verify 19-B `[Audio Pack v2 Controlled TTS Demo + Real Industrial Fault Background]`: Urgent English E-Stop Over Bearing-Fault Noise (lower volume first)**
>
> This `2.80 s / 16 kHz` clip mixes an offline English urgent command (`"Stop! Emergency stop now!"`, `controlled_tts_demo`—clearly labeled as synthetic speech, never real human audio) over real CWRU outer-race bearing-fault recordings (`135.mat`) at `+3.0 dB` active-speech SNR (export gain `1.058`, RMS `-17.7 dBFS`):
>
> | Audio Clip (Audio Pack v2) | Onset & Active SNR | Listening Focus & Scope Boundary |
> |---|---|---|
> | [`estop_urgent_en.wav`](../assets/audio/v2/scenes/estop_urgent_en.wav) | `0.45 s` onset, `+3.0 dB` active SNR over real CWRU bearing fault | Hear how metallic industrial impulse noise masks a terse emergency command, illustrating why local keyword bypasses must trigger within tens of milliseconds (illustrative acoustic scenario only; does not certify physical robot stop time) |

#### Case-09 Part II: 1,500 ms Robot-Arm E-Stop Hand-Calculation Timeline & Three-Clip Audition

Closing **Case-09** on the factory floor, a collaborative robot arm cruises toward an operator at $v_0 = \mathbf{1.0\ \mathrm{m/s}}$ with maximum braking deceleration $a_{\mathrm{brake}} = \mathbf{2.0\ \mathrm{m/s^2}}$ and a **`40.0 cm`** safety clearance red line. The mechanical deceleration distance is fixed at $d_{\mathrm{decel}} = v_0^2 / (2 a_{\mathrm{brake}}) = 1.0^2 / 4.0 = \mathbf{25.0\ \mathrm{cm}}$ (`500 ms` braking). Across `0–1,500 ms`, compare a local hardware E-stop bypass (`35 ms` total trigger) against cloud semantic routing plus action-chunk blocking (`730 ms` total trigger):

| Time Window | Plan A: Local Hardware E-Stop Bypass (`35 ms` trigger) | Plan B: Cloud LLM + Action-Chunk Block (`730 ms` trigger) | Clearance Verdict (`40.0 cm` Red Line) |
|---|---|---|---|
| `0 ms` | Worker shouts `"Stop!"`; arm speed `1.0 m/s` | Same; audio chunk begins uploading to cloud | `40.0 cm` from operator |
| `0 -> 35 ms` | Local keyword + hard bus interrupt fires; `3.5 cm` coast | Audio still in transit; `3.5 cm` coast | Plan A enters full braking with `36.5 cm` left |
| `35 -> 400 ms` | Constant deceleration slows arm; cumulative travel `26.7 cm` | Cloud inference + chunk stall; arm crosses **`40.0 cm`** at `1.0 m/s` | **Plan B collides through the red line at `400 ms`** |
| `400 -> 535 ms` | Braking finishes (`25.0 cm`); arm halts cleanly at **`28.5 cm`** | Still coasting unchecked at `1.0 m/s`; travel hits `53.5 cm` | **Plan A preserves `11.5 cm` safety margin** |
| `535 -> 730 ms` | Servo brake stays latched pending manual reset | Late stop arrives at `730 ms` after **`73.0 cm`** reaction coast | Plan B coast alone exceeds clearance by `33.0 cm` |
| `730 -> 1,500 ms` | Safely latched at rest | Finally stops at `1,230 ms` at **`98.0 cm`** (`58.0 cm` overshoot) | Safety circuits must never serialize through cloud chunks |

Three audition clips ground this embodied acoustic intuition directly. Pair the urgent Audio Pack v2 command [`estop_urgent_en.wav`](../assets/audio/v2/scenes/estop_urgent_en.wav) with [`ch18_robot_contact_slip_impact.wav`](../codes/chapters/ch18/audio/ch18_robot_contact_slip_impact.wav) (shared gain `1.3056`) and the workshop voice-command clip [`ch18_voiceguard_estop_workshop.wav`](../codes/chapters/ch18/audio/ch18_voiceguard_estop_workshop.wav) (`1.20–1.56 s`, `+3.0 dB` active SNR). The contact clip clearly separates the `0.80 s` high-kurtosis snap impact from the `1.55–2.00 s` sustained slip with `85.0 dB` motor-hum rejection after high-pass filtering, reinforcing how little time industrial noise leaves for an emergency halt.

<a name="sec-19-5-4"></a>

### 19.5.4 Edge-Cloud Gating Essentials for Smart Glasses

Ultra-light smart glasses (`~770 mWh` battery) hit a strict temple skin-temperature cap (`41–43°C`, roughly `<= 800 mW` sustained power). Always-on cloud audio-video streaming pulls `1,655 mW`—breaching thermal limits and draining the battery in **`27.9 min`**. Placing low-power wake-word and frame-change gates on-device cuts cloud radio duty cycle to **`8%`**, dropping average power to **`321 mW`** and extending runtime **`5.16×`** to **`143.9 min`** (Figure 137a; verified in `E19-12`).

This "always-on ultra-low-power edge gate + sparse cloud escalation" split mirrors §19.4 adaptive screen sampling and §19.5.3 local E-stop bypasses: keep safety, thermal, and millisecond interaction loops on-device, and send only sparse high-level planning upstream.

Before shipping any wearable or embodied multi-clock stack, audit three pass/fail gates. First, confirm lip sync stays inside `-60 to +40 ms` EBU limits without hiding lag behind `LSE-C` alone. Second, block all irreversible GUI writes behind spoken confirmation with mid-flight rollback. Third, verify that the E-stop circuit bypasses cloud LLMs and queued action chunks completely with measured stopping margin.

---

<a name="sec-19-6"></a>

## 19.6 Failure-Boundary Ledger & Standalone Workbook

<a name="sec-19-6-1"></a>

### 19.6.1 Chapter-Wide Failure-Boundary Summary

| Subsystem | Falsifiable Failure Boundary | Engineering Countermeasure |
|---|---|---|
| **Avatar PTS Mux & Long Diffusion** | Unheld TTS causes `> +150 ms` audio lead; open-loop AR drifts as $\sqrt{t}$ and melts identity by 60 s; `LSE-C` alone hides `-120 ms` constant lag | Hold audio via Eq. `(19-3)`; add dual-anchor forcing (Eq. 19-10) and `120 ms` raised-cosine damping; gate on both $\lvert\hat{\Delta}_{\mathrm{sync}}\rvert$ and $d(0)$ |
| **ASD & AV-ASR Fusion** | Extreme-noise lip-reading hits a `~36%` `/p,b,m/` homophene floor; masks or side profiles collapse lip attribution | Cross-check with Ch. 18 array DOA; disable visual branch dynamically at high SNR to save compute |
| **Live Screen & Voice-to-GUI** | Fixed high-FPS capture blows token budgets; queued stale frames misplace clicks; ungated voice triggers irreversible payments or deletes | Use `1.0 / 0.3 FPS` adaptive sampling + drop-old policy; prefer DOM/ARIA with E2E fallback; enforce verbal confirmation + reverse rollback |
| **Embodied E-Stop & Smart Glasses** | `1 s` chunks plus cloud latency stretch stop distance to `33.4–50.9 cm` past `15 cm` clearance; always-on glasses die in `27.9 min` | Wire local hardware E-stop bypass with multimodal early warning and ISO/TS 15066 calibration; run `8%` edge-gated cloud wakeup on glasses |

### Hands-On Micro-Toy & Standalone Workbook (E19-01–E19-12, 12 Exercises, including CAP-19)

> To keep the main text focused on core principles without inline solution spoilers, all **12 zero-GPU exercises (`E19-01–E19-12`)** and the standalone system design capstone **`CAP-19`** live in Volume III.
>
- **10-Second Audible Failure Micro-Toy (Cross-Chapter Reused `toy12`)**: Run `.venv/bin/python scripts/omni_lab.py toy 12` (supports `--in your_voice.wav`). Note that passing `--student` checks Chapter 16's `E16-02` audio SNR stub; for this chapter's `120 ms` A/V desync and E-stop experiments, audition the 7 WAV clips above, open `Sim-16`, and run `check ch19` below.
- **Open Full Workbook & Solutions**: [Chapter 19: Extension III — Talking Avatars, Voice-to-GUI & Embodied Audio-VLA Workbook (12 exercises, including CAP-19)](../exercises_en/ex19_embodied-av-avatars-gui-agents.md) · [CAP-19 System Design Capstone](../exercises_en/ex19_embodied-av-avatars-gui-agents.md#cap-19)
- **Auto-Grade Student Fill-Ins**: `.venv/bin/python scripts/omni_lab.py check E19-01` or `check ch19`

## Further Reading & Core References

1. **A/V Sync Standards & Lip-Sync Evaluation**: ITU-R Recommendation BT.1359-1 (1998); EBU Recommendation R37 (2007); Wav2Lip (`arXiv:2008.10010`).
2. **Audio-Driven Avatar Architectures**: LivePortrait (`arXiv:2407.03168`); Ditto (`arXiv:2411.19509`); TaoAvatar (`arXiv:2503.17032`); InfiniteTalk (`arXiv:2508.14033`); Wan2.2-S2V (`arXiv:2508.18621`); Live Avatar (`arXiv:2512.04677`); Avatar Forcing (`arXiv:2601.00664`); AvatarForcing (`arXiv:2603.14331`).
3. **Live Screen-Watching, Voice-to-GUI & Embodied Safety**: MoshiVis (`arXiv:2503.15633`); UITron-Speech (`arXiv:2506.11127`); MiniCPM-o 4.5 (`arXiv:2604.27393`); SocialVLA (`arXiv:2610.02360`); VoiceGuard (`arXiv:2611.19984`); full avatar lineages, screen-API pricing, and VLA tables live in the [Ecosystem & Compliance Atlas](../site_en/ecosystem.html#tab-repos) and [HB-06 §2.3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-2-3).
