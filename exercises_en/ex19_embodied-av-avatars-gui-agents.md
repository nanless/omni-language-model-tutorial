# Workbook: Chapter 19: Extension III — Talking Avatars, Voice-to-GUI & Embodied Audio-VLA

🌐 [简体中文](../exercises/ex19_embodied-av-avatars-gui-agents.md) ｜ **English**

> This companion workbook collects all **12** zero-GPU exercises and progressive solutions (`E19-01–E19-12`) for [Chapter 19: Extension III — Talking Avatars, Voice-to-GUI & Embodied Audio-VLA](../chapters_en/19_embodied-av-avatars-gui-agents.md) in Volume III alongside the main monograph.
>
> - **Back to chapter**: [Chapter 19: Extension III — Talking Avatars, Voice-to-GUI & Embodied Audio-VLA](../chapters_en/19_embodied-av-avatars-gui-agents.md)
> - **Check student stubs**: `.venv/bin/python scripts/omni_lab.py check ch19`
> - **List chapter runners**: `.venv/bin/python scripts/omni_lab.py run ch19 --list`

---

### 19.6.2 12 Zero-GPU Exercises (5 Core Required + 7 Extended)

All 12 exercises run in pure NumPy (legacy package `codes/chapters/ch18/`: runner [`chapter18_experiments.py`](../codes/chapters/ch18/chapter18_experiments.py), kernel [`multiclock_avatar_vla.py`](../codes/chapters/ch18/core/multiclock_avatar_vla.py), audio [`generate_ch18_audio.py`](../codes/chapters/ch18/examples/generate_ch18_audio.py)). For single-exercise practice, use the unified `omni_lab.py` entry with `--trace --lang en` to inspect intermediate steps, or verify all 12 exercises and 4 WAV clips together in `< 0.25 s`:

```bash
# Recommended single-exercise trace (replace E19-01 with any E19-01–E19-12)
.venv/bin/python scripts/omni_lab.py run E19-01 --trace --lang en
# Full 12-exercise regression and 4-WAV audition verification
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

(2) Given $t_{\mathrm{aud}}^{(0)} = 140\ \mathrm{ms}$, $\tau_{\mathrm{ren}} = 130\ \mathrm{ms}$, $f_v = 25\ \mathrm{FPS}$, lookahead $L_{\mathrm{la}} = 3$ frames, and network jitter $\tau_{\mathrm{net}} = 15\ \mathrm{ms}$, run `.venv/bin/python scripts/omni_lab.py run E19-01 --trace --lang en` and compute via Eq. `(19-3)` the unbuffered audio lead, optimal audio hold $\tau_{\mathrm{hold}}^*$, post-mux residual ceiling, and $\mathrm{TTFA}_{\mathrm{AV}}$.

> **Intuition Check**: For the same `60 ms` magnitude, late audio (`-60 ms`) still fits inside the tight close-up band, whereas early audio (`+60 ms`) crosses the `+45 ms` causality line. The audio hold buffer must equal the 3-frame lookahead plus render delay.

<details><summary>Hint</summary>

First convert the frame rate to a frame period $T_v = 1000 / f_v$, then use Eq. `(19-3)` to sum the visual lookahead and render delay into the audio hold duration $\tau_{\mathrm{hold}}^*$.

</details>

<details><summary>Key Step</summary>

At `25 FPS`, one frame lasts $T_v = 40.0\ \mathrm{ms}$. Adding `120.0 ms` of 3-frame lookahead to `130.0 ms` of rendering gives $\tau_{\mathrm{hold}}^* = 250.0\ \mathrm{ms}$, and phase locking bounds the residual by half a frame grid, $T_v / 2 = 20.0\ \mathrm{ms}$.

</details>

<details><summary>Final Answer</summary>

1. Band classification: `-60, 0, +40 ms` sit inside the tight undetectable band; `-120 ms` exceeds close-up tight limits yet stays inside general ITU detectability; `-150 ms` falls in acceptable lag; `+60 ms` violates `+45 ms` into acceptable lead.
2. Muxing ledger: $T_v = 40.0\ \mathrm{ms}$, 3-frame lookahead = `120.0 ms`, so $\tau_{\mathrm{hold}}^* = 120.0 + 130.0 = \mathbf{250.0\ \mathrm{ms}}$. Unbuffered TTS leads by `+250.0 ms`; PTS hold clamps residual within $|\Delta_{\mathrm{sync}}| \le T_v/2 = \mathbf{20.0\ \mathrm{ms}}$ at $\mathrm{TTFA}_{\mathrm{AV}} = 140.0 + 250.0 + 15.0 = \mathbf{405.0\ \mathrm{ms}}$.

</details>

<a id="e19-02"></a>

#### E19-02: `[Experiment · Zero-GPU]` SyncNet Metrics, Sub-Frame Offset Recovery, and Evaluation Blind Spot

(1) On `4.8 s / 25 FPS`, 16D unit embeddings (`seed = 1702`, search radius $S = 10$), run `.venv/bin/python scripts/omni_lab.py run E19-02 --trace --lang en` via Eqs. `(19-5)`–`(19-7)` comparing zero-offset sync, noisy 3-frame audio lag, and random lips in $s^*$, $\hat{\Delta}_{\mathrm{sync}}$, `LSE-D`, and `LSE-C`.

(2) For valley triplet $d(+2)=0.72, d(+3)=0.30, d(+4)=0.70$, compute $\delta^*$ and $\hat{\Delta}_{\mathrm{sync}}$ by hand and explain why reporting high `LSE-C` alone is misleading.

> **Intuition Check**: Even when the entire audio track lags by 3 frames (`-120 ms`), sliding the two streams into alignment still locks tightly, keeping `LSE-C` above `1.0`. You must also convert the optimal shift $s^*$ back into signed sync lead and check window compliance to expose constant lag.

<details><summary>Hint</summary>

In the 3-point parabolic interpolation formula Eq. `(19-7)`, keep the numerator in left-minus-right order $d(s^*-1) - d(s^*+1)$, and include the negative sign when converting a positive frame shift $s^* > 0$ into BT.1359 audio lead.

</details>

<details><summary>Key Step</summary>

Evaluate $\delta^* = (0.72 - 0.70)/[2(0.72 - 0.60 + 0.70)] = 0.02/1.64 \approx +0.0122$ frames, then multiply $(s^* + \delta^*)$ by `-40 ms/frame` to recover $\hat{\Delta}_{\mathrm{sync}}$.

</details>

<details><summary>Final Answer</summary>

1. Script check: aligned sync gives $s^*=0,\ \hat{\Delta}_{\mathrm{sync}}=0.00\ \mathrm{ms},\ \mathrm{LSE\text{-}D}=\mathbf{0.0},\ \mathrm{LSE\text{-}C}=\mathbf{1.4062}$; noisy 3-frame lag locks $s^*=+3,\ \hat{\Delta}_{\mathrm{sync}}=\mathbf{-119.83\ \mathrm{ms}}$ (`0.17 ms` error), $\mathrm{LSE\text{-}D}=\mathbf{0.2977},\ \mathrm{LSE\text{-}C}=\mathbf{1.1015}$; random lips drop to $\mathrm{LSE\text{-}D}=\mathbf{1.3664},\ \mathrm{LSE\text{-}C}=\mathbf{0.0313}$.
2. Hand sub-frame: $\delta^* \approx +0.0122$ frames $\implies \hat{\Delta}_{\mathrm{sync}} = -(3 + 0.0122)\times 40 \approx \mathbf{-120.49\ \mathrm{ms}}$. Case B breaches the tight window by `60 ms` while keeping `LSE-C = 1.1015`, so gates must check both `LSE-C` and signed offset compliance.

</details>

<a id="e19-04"></a>

#### E19-04: `[Core · Derivation]` Long-Horizon AR Random-Walk Drift vs. Dual-Anchor Steady Convergence

Over `60 s` at `25 FPS` ($t = 1{,}500$, $D = 8$, $\sigma = 0.025$): (1) derive open-loop AR terminal $\mathrm{RMSE}_{\mathrm{AR}}(1500)$ via Eq. `(19-8)`; (2) derive dual-anchor asymptotic $\mathrm{RMSE}_{\mathrm{DA}}(\infty)$ and compression factor at $\alpha = 0.18$ via Eq. `(19-10)`, and run `.venv/bin/python scripts/omni_lab.py run E19-04 --trace --lang en` (64 Monte Carlo runs, `seed = 1704`) to compare.

> **Intuition Check**: Open-loop drift over 1,500 frames scales single-step noise by $\sqrt{1500}\approx 38.7$ up to nearly `1.0`. Adding a dual-anchor restoring pull of $\alpha=0.18$ should pin the steady-state error back near the single-step scale (about `0.04`), compressing drift by more than 20×.

<details><summary>Hint</summary>

Independent random steps add linearly in variance to give $\sigma\sqrt{t}$, whereas dual-anchor contraction sums a geometric series of variances with ratio $r=(1-\alpha)^2$.

</details>

<details><summary>Key Step</summary>

Expand the denominator as $1 - (1-\alpha)^2 = 2\alpha - \alpha^2 = 2(0.18) - 0.18^2 = 0.3276$, then divide $\sigma = 0.025$ by its square root.

</details>

<details><summary>Final Answer</summary>

1. Open-loop AR: $\mathrm{RMSE}_{\mathrm{AR}}(1500) = 0.025\sqrt{1500} \approx \mathbf{0.9682}$; 64-run simulation measures **`1.0049`**.
2. Dual-anchor forcing: $1-\alpha = 0.82$ ($0.82^{3000}\approx 0$), giving $\mathrm{RMSE}_{\mathrm{DA}}(\infty) = 0.025/\sqrt{2(0.18) - 0.18^2} = 0.025/\sqrt{0.3276} \approx \mathbf{0.0437}$ (`22.17×` theory); simulation measures **`0.0446`** (**`22.51×`** reduction). Do not write $1-\alpha^2$ instead of $2\alpha-\alpha^2$.

</details>

<a id="e19-07"></a>

#### E19-07: `[Warm-Up · Hand]` Adaptive Screen-Sampling Token Ledger and 2026-12-25 Pricing Calibration

A desktop agent runs $T = 3{,}600\ \mathrm{s}$ (`1 h`) at $N_{\mathrm{tok}} = 258$ visual tokens/frame, teaching rate `1.00 USD / 1M` tokens, $\rho_{\mathrm{act}} = 25\%$, active `1.0 FPS`, idle `0.3 FPS`.

(1) Run `.venv/bin/python scripts/omni_lab.py run E19-07 --trace --lang en` and compute effective FPS, hourly tokens, and cost via Eq. `(19-15)`, comparing fixed `1.0 FPS`, `5.0 FPS`, and pure idle ($\rho_{\mathrm{act}} = 0\%$);

(2) Calibrate token-billed savings against **2026-12-25** live APIs (`gemini-live-1` ~`0.015 USD/min` at `1 FPS`; `gpt-live-1.2` `0.07 USD/min` AV / `0.02 USD/min` standby).

> **Intuition Check**: Throttling the 75% idle share down to `0.3 FPS` should cut effective frame rate by more than half. On minute-billed APIs, however, lowering FPS alone does not cut spend unless idle periods transition into standby state.

<details><summary>Hint</summary>

Start with the weighted effective frame rate $f_{\mathrm{eff}} = \rho_{\mathrm{act}}f_{\mathrm{act}} + (1-\rho_{\mathrm{act}})f_{\mathrm{idle}}$ in Eq. `(19-15)`, then multiply by `3,600 s` and `258` tokens per frame.

</details>

<details><summary>Key Step</summary>

The weighted rate is $f_{\mathrm{eff}} = 0.25\times 1.0 + 0.75\times 0.3 = 0.475\ \mathrm{FPS}$, yielding a relative savings of $1 - 0.475/1.0 = 52.50\%$ over fixed `1.0 FPS`.

</details>

<details><summary>Final Answer</summary>

1. Script ledger: $f_{\mathrm{eff}} = \mathbf{0.475\ \mathrm{FPS}}$, $N_{\mathrm{vis}} = 3600\times 0.475\times 258 = \mathbf{441{,}180}$ tokens, teaching cost **`0.4412 USD`**, saving **`52.50%`** vs. fixed `1.0 FPS` (`928,800` tokens, `0.9288 USD`) and **`90.50%`** vs. `5.0 FPS` (`4,644,000` tokens, `4.6440 USD`). Pure idle (`0.300 FPS`) uses `278,640` tokens (`0.2786 USD`, saving **`70.0% / 94.0%`**).
2. 2026-12-25 calibration: `1.00 USD / 1M` visual tokens (`0.9288 USD/h` at `1 FPS`) aligns closely with `gemini-live-1` (`0.015 USD/min` = `0.90 USD/h`), where lowering FPS directly cuts spend. On session-timed platforms like `gpt-live-1.2` (`0.07 USD/min` AV vs. `0.02 USD/min` standby), dropping FPS alone will not scale bills linearly; edge event gating must switch idle periods into standby to capture the `0.05 USD/min` delta.

</details>

<a id="e19-10"></a>

#### E19-10: `[Core · Derivation]` `VoiceGuard` Local E-Stop Kinematics Envelope vs. Action-Chunk Latency Wall

Under teaching assumptions, a robot arm approaches at $v_0 = 0.35\ \mathrm{m/s}$ with safety clearance $d_{\mathrm{clear}} = 15\ \mathrm{cm}$, max braking $a_{\mathrm{brake}} = 2.5\ \mathrm{m/s^2}$, and local bypass delay `65 ms` (`20` frame + `35` detect + `10` bus).

Run `.venv/bin/python scripts/omni_lab.py run E19-10 --trace --lang en` and compare total stopping distance $d_{\mathrm{stop}}$, clearance margin, and max safe speed $v_{\max}$ via Eqs. `(19-19)`–`(19-20)` for: (a) local bypass (`65 ms`); (b) cloud `320 ms` + half-chunk `500 ms` (`885 ms`); (c) cloud `320 ms` + full-chunk `1,000 ms` (`1,385 ms`).

> **Intuition Check**: Physical deceleration alone takes under `3 cm`; the real danger is waiting over a second for cloud round-trips and action chunks, which lets the arm coast tens of centimeters straight through the `15 cm` clearance margin.

<details><summary>Hint</summary>

Compute the delay-independent braking distance $d_{\mathrm{decel}} = v_0^2 / (2a_{\mathrm{brake}})$ first, then convert each total reaction latency to seconds, multiply by $v_0$, and add it on top.

</details>

<details><summary>Key Step</summary>

The shared braking segment is $d_{\mathrm{decel}} = 0.35^2/(2\times 2.5) = 0.0245\ \mathrm{m} = 2.45\ \mathrm{cm}$, while full-chunk coasting adds $0.35\times 1.385 = 48.475\ \mathrm{cm}$.

</details>

<details><summary>Final Answer</summary>

1. Shared braking segment $d_{\mathrm{decel}} = \mathbf{2.45\ \mathrm{cm}}$ and constant $2d_{\mathrm{clear}}/a_{\mathrm{brake}} = 0.12$.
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

On the `16 kHz / 2.56 s` synthetic contact clip (`seed = 1709`, `85/170/255 Hz` servo hum, `0.80 s` snap, `1.55–2.00 s` slip), run `E19-09` (`10 ms` window, `5 ms` hop, `f_c = 2 kHz`, $z \ge 5.5$) using §19.5.2's high-pass isolation, prefix-$\mathcal{B}$ `1.4826 × MAD` anomaly score, and raw kurtosis $\kappa_{\mathrm{raw}}$. (1) Report hum suppression dB and both events' onsets, active durations, and raw kurtosis $\kappa_{\mathrm{raw}}$. (2) Explain prefix-$\mathcal{B}$ median + `1.4826 × MAD` vs. global mean/std and $\kappa_{\mathrm{raw}}$ vs. $\kappa_{\mathrm{ex}}$.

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

Smart glasses carry a `200 mAh / 3.85 V` cell (`770 mWh`) under an `800 mW` temple thermal cap with $P_{\mathrm{base}}=160\ \mathrm{mW}$, $P_{\mathrm{edge}}=45\ \mathrm{mW}$, and $P_{\mathrm{cloud}}=1{,}450\ \mathrm{mW}$. Using §19.5.4's duty-cycled power relation $P_{\mathrm{avg}} = P_{\mathrm{base}} + P_{\mathrm{edge}} + d_{\mathrm{cloud}}P_{\mathrm{cloud}}$, compare always-on streaming (`100%`) vs. edge-gated (`8%`) in average power, thermal compliance, and battery life.

<details><summary>Reference Solution</summary>

Battery energy $E_{\mathrm{bat}} = 200\times 3.85 = \mathbf{770.0\ \mathrm{mWh}}$. Always-on draws $P_{\mathrm{avg}} = \mathbf{1{,}655.0\ \mathrm{mW}}$ (breaches `800 mW` cap), lasting $60\times 770/1655 \approx \mathbf{27.9\ \mathrm{min}}$; `8%` edge gating draws $P_{\mathrm{avg}} = \mathbf{321.0\ \mathrm{mW}}$ (`479 mW` headroom), extending runtime **`5.16×`** to **`143.9 min`**.

</details>

</details>

---

<a id="cap-19"></a>

## System Design Capstone (CAP-19)

> **Back to Core Theory**: Review [Chapter 19 §19.2 Talking Avatars & Lip-Sync Windows](../chapters_en/19_embodied-av-avatars-gui-agents.md#sec-19-2) and [§19.5 Embodied E-Stop Bypass Architecture](../chapters_en/19_embodied-av-avatars-gui-agents.md#sec-19-5) before completing the architecture trade-offs and sizing budget.

### Scenario & System Objectives (Continuing Case-09)

Design an end-to-end **dual-track embodied audiovisual interaction system** for a noisy factory-floor service station. The front-end must handle industrial machinery noise and competing talkers; the interaction track drives a real-time `90 Hz` talking avatar for spoken Q&A; and the actuation track interfaces with a collaborative robot arm cruising at $v_0 = 1.0\ \mathrm{m/s}$ with maximum braking deceleration $a_{\mathrm{brake}} = 2.0\ \mathrm{m/s^2}$ and a human-robot safety clearance red line of $d_{\mathrm{clear}} = 40.0\ \mathrm{cm}$. Deliver a production-ready architecture specification satisfying four hard constraints:

1. **4-Mic Physical Front-End Contract**: Use a clock-synchronized `4`-mic uniform linear array (`4 cm` spacing) wired strictly in the order `coherent PCM -> AEC -> WPE -> MVDR null steering` before any neural audio codec (explain quantitatively why independent per-mic compression followed by cloud beamforming fails).
2. **`90 Hz` Avatar Lip-Sync & Phase-Locking Gate**: Derive all presentation timestamps (PTS) from the `24 kHz` hardware audio master clock and enforce the unified sign convention $\Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$ within both the **ITU-R BT.1359 safety window `[-125, +45] ms`** and the **EBU R37 strict close-up window `[-60, +40] ms`**. Contrast `3DGS / Blendshape 90 Hz` rendering (`< 45 ms`) against `2-D` pixel video diffusion (`> 350 ms`) on hold buffering and first-packet latency, and specify `120 ms` raised-cosine barge-in damping parameters.
3. **ISO 13850 Hardware E-Stop Bypass & Dual-Clock Isolation**: Following machinery emergency-stop principles (ISO 13850: keep the E-stop path independent of slow programmable planners and cloud links, routing hard interrupts straight to servo brakes with manual-reset latching), design a `< 50 ms` local hardware E-stop bypass incorporating `> 2 kHz` contact-transient monitoring and multimodal gasp/recoil early warning. Verify total stopping distance and safety margin at a `35 ms` trigger latency.
4. **Two Mandatory Fault Drills** (supply exact calculations and architectural fixes for both):
   - **Fault Drill A (Lip-Sync Unlock & `LSE-C` Blind Spot)**: After a release splits audio and video transcoding across separate workers without PTS audio holding, production telemetry shows SyncNet `LSE-C = 1.10` (nominally healthy), yet spot checks find audio lagging video by `120 ms` ($\Delta_{\mathrm{AV}} = -120\ \mathrm{ms}$). Evaluate compliance against both BT.1359 and EBU R37, explain why `LSE-C` alone misses the fault, and design a dual-metric release gate plus architectural fix.
   - **Fault Drill B (Cloud E-Stop Routing + Action-Chunk Blocking Collision)**: Another release moves `"Stop!"` recognition back to the cloud and waits for the active `0.5 s` action chunk to finish, raising total trigger latency to `730 ms`. Given $v_0 = 1.0\ \mathrm{m/s}$, $a_{\mathrm{brake}} = 2.0\ \mathrm{m/s^2}$, and $d_{\mathrm{clear}} = 40.0\ \mathrm{cm}$, calculate the exact impact timestamp and final overshoot distance, then specify an ISO 13850-compliant local bypass and degraded-mode fallback.

<details><summary>100-Point Grading Rubric (CAP-19) & Reference Points</summary>

| Evaluation Dimension | Points | Full-Credit Criteria (Quantitative & Engineering Essentials) |
|---|---:|---|
| **1. 4-Mic Front-End & Multi-Clock Phase Lock** | **25 pts** | Enforces clock-synchronized coherent PCM through `AEC -> WPE -> MVDR` before neural coding; cites the phase-destruction law (`60°` independent jitter costs `14.7 dB` SINR); anchors all PTS ticks on the `24 kHz` audio master clock with PLL/ASRC compensation for `100 ppm` crystal drift (`360 ms/h`). |
| **2. 90 Hz Lip Sync & Dual-Window Release Gate** | **25 pts** | Applies $\Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$ with correct sign; distinguishes **ITU-R BT.1359 `[-125, +45] ms`** from **EBU R37 `[-60, +40] ms`**; proves why `90 Hz` 3DGS/Blendshape (`< 45 ms`) beats 2-D pixel diffusion (`> 350 ms`) on hold buffering and TTFA; specifies `120 ms` ($K = 3$) raised-cosine barge-in closure. |
| **3. ISO 13850 Local Hardware E-Stop & Isolation** | **30 pts** | Wires an independent local hardware E-stop bypass around cloud LLMs and `0.5–2.0 s` action chunks; computes $d_{\mathrm{decel}} = 1.0^2 / (2 \times 2.0) = \mathbf{25.0\ \mathrm{cm}}$ plus `35 ms` coast `3.5 cm` = **`28.5 cm`** total stop (**`11.5 cm`** safety margin); layers `> 2 kHz` contact transients plus multimodal gasp/recoil pre-emption, noting formal ISO/TS 15066 and ISO 13850 hardware certification requirements. |
| **4. Quantitative Fault Drills & Remediation** | **20 pts** | **Drill A (10 pts)**: Shows $\Delta_{\mathrm{AV}} = -120\ \mathrm{ms}$ sits near the BT.1359 `-125 ms` edge while breaching EBU R37 `-60 ms` by `60 ms`; explains that `LSE-C` only measures valley sharpness and hides constant offset; requires gating on both signed $\lvert\hat{\Delta}_{\mathrm{AV}}\rvert$ compliance and zero-shift $d(0)$ with shared-PTS holding.<br>**Drill B (10 pts)**: Calculates `730 ms` reaction coast **`73.0 cm`**, breaching the `40.0 cm` red line at **`t = 400 ms`** and halting only at `1,230 ms` after **`98.0 cm`** (**`58.0 cm`** overshoot); moves E-stop to a local hardware interrupt with automatic speed cap or safe brake latching on heartbeat loss or cloud timeout. |

</details>

---

> **If You Remember Only 3 Things & Next Chapter Navigation**
>
> 1. **Anchor Multi-Clock Systems to the Audio Master Clock as the Sole PTS Origin**: Talking avatars hold lip-sync residuals inside the `[-60, +40] ms` EBU R37 close-up window via hold buffering, eliminate minute-scale drift with dual-anchor time anchoring, and suppress barge-in twitching with `120 ms` raised-cosine damping.
> 2. **Screen-Watching & GUI Agents Control Cost via Throttling & Safety via Confirmation Gates**: Adaptive sampling (`1.0 / 0.3 FPS`) with drop-oldest queues bounds visual token bills, while production execution enforces DOM/accessibility-first actions, in-flight rollback, and spoken hard confirmation before high-risk writes.
> 3. **Never Delegate Embodied Safety Loops to Cloud LLMs or Action Chunks**: Contact transients above `2 kHz` cover visual-occlusion blind spots, and life-safety emergency stops must run over a `< 100 ms` local hardware bypass (layered with multimodal gasp/recoil preemption) so 1-second action chunks never cause physical collisions.
>
> **Next Chapter Navigation**: After physical-space avatars and embodied interaction, move to the final main-text frontier chapter, **[Chapter 20: Extension IV (Elective) — Clinical Pathology, Neural Speech & Scientific Acoustics](../chapters_en/20_clinical-neuro-and-scientific-acoustics.md)**, to see what physical laws govern speech foundation models once we leave the assumption of fluent, healthy adult airborne speech.

---
