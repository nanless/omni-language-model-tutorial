# Standalone Solutions · Chapter 26 · Audio Online Reinforcement Learning (Part II): Four Thinker Battlefields and Differentiable Reward Boundaries

🌐 [简体中文](../exercises/ex26_audio-online-rl-domains.md) ｜ **English**

> Standalone pure-solution workbook for [Chapter 26](../chapters_en/26_audio-online-rl-domains.md) (*Volume VII*), collecting all **11** exercises (`E26-01` through `E26-11`) and covering end-of-chapter checks `q-e26-01` through `q-e26-06`. Unified reproduction command: `python3 scripts/omni_lab.py run <cli_spec_id> --trace`.

| Exercise | CLI Spec | Type and Difficulty | Core Topic and Chapter Cross-Reference |
|---|---|---|---|
| [E26-01](#e26-01) | `E13-05` | `[T4] ★` | DuplexPO critical-window FCDR zero semantic leakage and Pareto frontier |
| [E26-02](#e26-02) | `E13-06` | `[T4] ★` | MGRD acoustic-grounding rejection filtering and shortcut suppression |
| [E26-03](#e26-03) | `E13-08` | `[T4] ★` | Cross-modal differential learning rates and global gradient clipping |
| [E26-04](#e26-04) | `E22-07` | `[T2]` | Audio-CoT attention dilution and zero-variance collapse ([`q-e26-01`](../chapters_en/26_audio-online-rl-domains.md#q-e26-01)) |
| [E26-05](#e26-05) | `E22-08` | `[T1]` | Single-metric TTS reward hacking and Red-Line 2 composite alarm |
| [E26-06](#e26-06) | `V3-E26-06` | `[T3]` | MGRD counterfactual dual gating and ATAR ([`q-e26-02`](../chapters_en/26_audio-online-rl-domains.md#q-e26-02)) |
| [E26-07](#e26-07) | `V3-E26-07` | `[T3]` | AudioRubrics scorecard and deterministic tIoU ([`q-e26-06`](../chapters_en/26_audio-online-rl-domains.md#q-e26-06)) |
| [E26-08](#e26-08) | `V3-E26-08` | `[T3]` | DuplexPO 20-frame critical-window mask ([`q-e26-05`](../chapters_en/26_audio-online-rl-domains.md#q-e26-05)) |
| [E26-09](#e26-09) | `V3-E26-09` | `[T3]` | DiffRO multi-objective reward and anti-UTMOS-gaming KL constraint |
| [E26-10](#e26-10) | `V3-E26-10` | `[T2]` | RL battlefields, SPEC-13 filtering, and ASSET trade-off ([`q-e26-04`](../chapters_en/26_audio-online-rl-domains.md#q-e26-04)) |
| [E26-11](#e26-11) | `V3-E26-11` | `[T4] ★` | Anti-blindness launch gate, HalluAudio, and CTC ([`q-e26-03`](../chapters_en/26_audio-online-rl-domains.md#q-e26-03)) |

<a id="e26-01"></a>

### E26-01: `[T4 System · Zero-GPU Simulation] ★` DuplexPO Critical-Window FCDR Zero Semantic Leakage and Pareto Frontier

- **CLI**: `python3 scripts/omni_lab.py run E13-05 --trace`
- **Problem**: Across 4 full-duplex 10-token trajectories, only indices `{2, 3, 4}` belong to the critical window $W_i$, leaving 7 semantic positions outside. Given onset errors `[0, 1, 3, 6]`, tail-off lags `[0, 1, 4, 8]`, chatter counts `[0, 0, 1, 2]`, event mask `(1, 0, 1)`, weights `(1.0, 0.8, 0.5, 0.25)`, and decay `0.35`, compute $R_{\mathrm{FCD}}$, clipped advantages, out-of-window gradient leakage, and the 50-step yield–reasoning endpoint.

$$
R_{\mathrm{FCD}}^{(i,k)}
= \lambda_{\mathrm{on}}\, m_{\mathrm{on}}^{(i)}\, e^{-\alpha_e \lvert e_{i,k}\rvert}
+ \lambda_{\mathrm{bc}}\, m_{\mathrm{bc}}^{(i)}\, R_{\mathrm{bc}}^{(i,k)}
- \lambda_{\mathrm{off}}\, m_{\mathrm{off}}^{(i)}\, n_{\mathrm{tail}}^{(i,k)}
- \lambda_{\mathrm{reg}}\, c_{\mathrm{reg}}^{(i,k)}
\tag{S26-1}
$$

Here, $\lambda_{\mathrm{on}}, \lambda_{\mathrm{bc}}, \lambda_{\mathrm{off}}, \lambda_{\mathrm{reg}}$ denote the onset, backchannel, tail-off, and overlap-chatter weights; $m_{\mathrm{on}}^{(i)}, m_{\mathrm{bc}}^{(i)}, m_{\mathrm{off}}^{(i)}$ denote binary event masks; $\alpha_e$ denotes the exponential decay rate on onset timing error; $R_{\mathrm{bc}}^{(i,k)}$ denotes the backchannel quality score; and $e_{i,k}, n_{\mathrm{tail}}^{(i,k)}, c_{\mathrm{reg}}^{(i,k)}$ denote onset error, tail-off step count, and chatter count.

<details><summary>Solution and Numerical Verification</summary>

1. Setting $m_{\mathrm{bc}} = 0$ zeroes the backchannel term, giving FCDR returns `[1.0000, 0.2047, -1.9001, -4.3775]` and standardized advantages `[+1.0881, +0.7066, -0.3031, -1.4916]` with policy ratios in `[0.9067, 1.0720]` remaining unclipped.
2. Inside the critical window, gradient L2 norm equals `0.085712`, while all 28 out-of-window semantic positions have exact `0.0` partial derivatives; widening the window with `semantic_eval_mask` locked raises semantic leakage to `0.037487`. Over 50 steps, global RL ends at `97.09% / 69.08%`, whereas DuplexPO reaches `99.38% / 78.12%` (`+9.04 pp`).

</details>

- **Common Pitfall**: Keep `semantic_eval_mask` fixed when widening the window to test leakage; letting the complement shrink to an empty set masks real semantic drift.

<a id="e26-02"></a>

### E26-02: `[T4 System · Zero-GPU Simulation] ★` MGRD Acoustic-Grounding Rejection Filtering and Text-Shortcut Advantage Suppression

- **CLI**: `python3 scripts/omni_lab.py run E13-06 --trace`
- **Problem**: Among 8 audio trajectories, 5 are correct and format-valid: the first 3 carry strong acoustic grounding scores `0.92, 0.85, 0.78`, while the next 2 rely on text shortcuts at `0.22, 0.18`. The remaining 3 are incorrect (`0.60, 0.30, 0.15`, with the last failing format). With $\theta_g = 0.65$, $\lambda_g = 0.60$, and $\lambda_{\mathrm{fmt}} = 0.20$, compare naive filtering against MGRD, then verify $\lambda_g = 1.5$.

$$
r_j = r_{\mathrm{acc},j} + \lambda_g\, g_j + \lambda_{\mathrm{fmt}}\, f_j,
\qquad
\frac{4}{3} \approx 1.33 < \lambda_g < 2.50
\tag{S26-2}
$$

Here, $r_{\mathrm{acc},j}$, $g_j$, and $f_j$ denote correctness, acoustic grounding, and format validity for trajectory $j$; $\lambda_g$ and $\lambda_{\mathrm{fmt}}$ denote the grounding and format weights; and $(4/3, 2.50)$ denotes the feasible interval that penalizes shortcuts without elevating wrong answers.

<details><summary>Solution and Numerical Verification</summary>

1. Naive filtering keeps all 5 correct trajectories (mean grounding `0.5900`), giving grounded trajectories and text shortcuts the same advantage `+0.7746`; MGRD rejects the 2 shortcuts and retains the 3 grounded trajectories (mean grounding `0.8500`).
2. At $\lambda_g = 0.60$, grounded trajectories obtain `+0.9884` while shortcuts still hold `+0.3565`; raising $\lambda_g$ to `1.50` flips shortcut advantages negative to `-0.0611`.

</details>

- **Common Pitfall**: Setting $\lambda_g > 2.50$ causes high-grounding wrong answers to outrank low-grounding correct trajectories.

<a id="e26-03"></a>

### E26-03: `[T4 System · Zero-GPU Simulation] ★` Cross-Modal Differential Learning Rates and Global Gradient-Norm Clipping Stability

- **CLI**: `python3 scripts/omni_lab.py run E13-08 --trace`
- **Problem**: Three modules carry quadratic loss curvatures of `4` for the projector, `35` for the encoder, and `180` for the LLM, with initial offsets `3.5 / 1.0 / 0.25`, noise standard deviation `0.15`, and 40 SGD steps. Compare a uniform rate `0.08` against differential rates `0.08 / 0.015 / 0.004` plus global clipping at `12.0`, and predict what happens when the LLM rate rises to `0.012`.

$$
0 < \eta_m < \frac{2}{H_m},
\qquad
\tilde{\mathbf{g}} = \mathbf{g} \cdot \min\!\left(1,\; \frac{g_{\max}}{\lVert \mathbf{g} \rVert_2}\right)
\tag{S26-3}
$$

Here, $\eta_m$ and $H_m$ denote the learning rate and local curvature of module $m$, $\mathbf{g}$ denotes the concatenated global gradient vector, and $g_{\max}$ denotes the L2 clipping cap.

<details><summary>Solution and Numerical Verification</summary>

1. Initial loss is $\mathcal{L}_0 = 47.6250$, and the three module stability limits are `< 0.50`, `< 0.0571`, and `< 0.0111`.
2. A uniform rate of `0.08` drives the LLM step factor to `14.4 >> 2`, blowing up the loss to `3.24e+44` within 40 steps; differential rates with global clipping at `12.0` (active for the first 7 steps) cap maximum LLM displacement at `0.0367` and reach final loss `0.0003`. Raising the LLM rate to `0.012 > 0.0111` re-triggers divergence.

</details>

- **Common Pitfall**: Do not drive a high-curvature pretrained LLM backbone with the large learning rate suited for a freshly initialized projector.

<a id="e26-04"></a>

### E26-04: `[T2 Derivation · Diagnostic Verification]` Joint Diagnosis of Audio-CoT Attention Dilution and GRPO Zero-Variance Collapse

- **CLI**: `python3 scripts/omni_lab.py run E22-07 --trace`
- **Problem**: (1) CLI check: for group size $G = 8$, compute zero-variance collapse probability at $p = 0.50$ and $p = 0.95$, plus equal-weight audio share for $N_{\mathrm{aud}} = 100$ at $L_{\mathrm{cot}} = 40$ vs. `900`. (2) Chapter check `q-e26-01`: for a `6 s` clip at `12.5 Hz` ($L_a = 75$) with logit gap $\Delta z = \ln 4$, compute audio attention share at $L_t \in \{100, 500, 2000\}$.

$$
P_{\mathrm{collapse}}(p, G) = p^G + (1 - p)^G,
\qquad
\alpha_{\mathrm{aud}}(L_t) = \frac{L_a}{L_a + L_t\, e^{\Delta z}}
\tag{S26-4}
$$

Here, $p$ denotes per-rollout accuracy, $G$ denotes group size, $L_a$ and $L_t$ denote audio and text chain-of-thought token counts, and $\Delta z$ denotes the cross-modal attention logit gap.

<details><summary>Solution and Numerical Verification</summary>

1. CLI check: $P_{\mathrm{collapse}}(0.50, 8) = 0.78\%$ and $P_{\mathrm{collapse}}(0.95, 8) = 66.34\%$; equal-weight audio share drops from `71.43%` to `10.00%`, raising `GRPO_ZERO_VARIANCE_COLLAPSE`.
2. `q-e26-01`: since $e^{\Delta z} = 4$, audio attention share at $L_t = 100 / 500 / 2000$ falls to `15.79% / 3.61% / 0.93%`, showing why verbose reasoning chains trigger inverse scaling.

</details>

- **Common Pitfall**: Dropping the all-wrong term $(1 - p)^G$ undercounts zero-variance collapse by half at $p = 0.50$.

<a id="e26-05"></a>

### E26-05: `[T1 Warm-Up · Mechanism Simulation]` Single-Metric TTS Reward Hacking and Red-Line 2 Composite Alarm

- **CLI**: `python3 scripts/omni_lab.py run E22-08 --trace`
- **Problem**: Optimizing a TTS model solely against frozen offline ASR WER lowers WER from `17.73%` to `2.87%`, while human blind prosody MOS drops from `4.15` to `3.27`. Compute both deltas and explain the Red-Line 2 alarm mechanism.

<details><summary>Reference Solution and Numerical Verification</summary>

1. Although $\Delta\mathrm{WER} = -14.86\ \mathrm{pp}$, blind human MOS plunges by `0.88` points, tripping `REWARD_HACKING_PROSODY_COLLAPSE` (`red_line_2_alarm = True`).
2. The policy games the frozen ASR judge by slowing speech rate and flattening pitch into a robotic monotone; switch to a composite reward combining WER, prosody, `SIM-o`, and KL anchoring, gated by same-panel blind CMOS listening tests.

</details>

- **Common Pitfall**: Releasing a model from an automated WER dashboard alone mistakes monotonous, hyper-articulated degradation for a quality leap.

<a id="e26-06"></a>

### E26-06: `[T3 Lab · Zero-GPU Verification]` MGRD Counterfactual Audio-Masking Dual Gate and ATAR Computation

- **CLI**: `python3 scripts/omni_lab.py run V3-E26-06 --trace`
- **Problem**: (1) CLI: given intact rewards `[1.0, 1.0, -1.0, -1.0]`, masked rewards `[-1.0, 1.0, -1.0, -1.0]`, and grounding scores `[0.90, 0.25, 0.40, 0.30]` ($\theta_g = 0.50$), compute gated rewards, `ATAR`, and shortcut rate. (2) Chapter `q-e26-02`: given intact `[+1, +1, +1, -1]`, masked `[-1, +1, +1, -1]`, and grounding `[0.85, 0.20, 0.30, 0.40]`, compare pre- and post-gate `ddof=0` advantages.

$$
r_j^{\mathrm{MGRD}} =
\begin{cases}
r_{\mathrm{aud}}(y_j)\cdot \mathbb{I}\!\bigl(r_{\mathrm{aud}}(y_j) - r_{\mathrm{blind}}(y_j) > 0\bigr)\cdot \mathbb{I}\!\bigl(g_j \ge \theta_g\bigr), & r_{\mathrm{aud}}(y_j) > 0 \\
r_{\mathrm{aud}}(y_j), & r_{\mathrm{aud}}(y_j) \le 0
\end{cases}
\tag{S26-5}
$$

Here, $r_{\mathrm{aud}}$ and $r_{\mathrm{blind}}$ denote intact-audio and audio-masked returns, $g_j$ denotes acoustic grounding score, and $\theta_g$ denotes the grounding threshold.

<details><summary>Reference Solution and Numerical Verification</summary>

1. CLI check: trajectory 1 passes both gates and keeps `+1.0`; trajectory 2 remains right when muted and fails grounding, so it is zeroed; negative rollouts keep `-1.0`. The gated vector is `[1.0, 0.0, -1.0, -1.0]`, blocking `1` shortcut with `ATAR = 0.50` and shortcut rate `0.50`.
2. `q-e26-02`: only trajectory 1 clears both gates, giving `ATAR = 1/3 = 33.33%` and gated returns `[+1.0, 0.0, 0.0, -1.0]`; `ddof=0` standardized advantages shift from `[+0.5774, +0.5774, +0.5774, -1.7321]` to `[+1.4142, 0.0, 0.0, -1.4142]`.

</details>

- **Common Pitfall**: Never multiply negative-reward trajectories by the binary gate, or wrong answers will be zeroed out and spared penalty.

<a id="e26-07"></a>

### E26-07: `[T3 Lab · Zero-GPU Verification]` AudioRubrics Weighted Scorecard, Linear Length Penalty, and Deterministic tIoU Verification

- **CLI**: `python3 scripts/omni_lab.py run V3-E26-07 --trace`
- **Problem**: Using `SPEC-14`: (1) compute `tIoU` between BLAB ground truth `[2234.0, 2241.0] s` and prediction `[2234.6, 2240.5] s`; (2) evaluate net scores for candidates A, B, and C under positive weights `0.35 / 0.35 / 0.30` and negative penalties `-0.60 / -0.50 / -0.30`, plus the linear length penalty for 180 vs. 120 tokens; (3) outline a 4-item in-car scorecard for `q-e26-06`.

$$
\mathrm{tIoU} = \frac{\max\!\bigl(0,\; \min(t_e, t_e^*) - \max(t_s, t_s^*)\bigr)}{(t_e - t_s) + (t_e^* - t_s^*) - \mathrm{inter}},
\qquad
P_{\mathrm{len}}(L) = \max\!\bigl(P_{\min},\; -\alpha_{\mathrm{len}}\max(0, L - L_{\mathrm{bud}})\bigr)
\tag{S26-6}
$$

Here, $[t_s^*, t_e^*]$ and $[t_s, t_e]$ denote ground-truth and predicted time spans, $\mathrm{inter}$ denotes intersection duration, $L$ and $L_{\mathrm{bud}}$ denote actual and budgeted token lengths, and $\alpha_{\mathrm{len}}, P_{\min}$ denote the excess-length slope and penalty floor.

<details><summary>Reference Solution and Numerical Verification</summary>

1. Intersection is `5.9 s` and union is `7.0 s`, yielding $\mathrm{tIoU} = 5.9 / 7.0 = \mathbf{0.8429} \ge 0.50$.
2. Positive weights sum to `1.0`, giving net scores `1.0` for A, `0.7 - 0.6 = 0.1` for B (hallucination), and `0.3 - 0.5 = -0.2` for C (blind guess); exceeding budget by 60 tokens at `-0.005` per token hits the `-0.30` cap. For `q-e26-06`, an in-car scorecard can pair navigation slots (`0.35`), low-distraction brevity (`0.25`), urgent-tone empathy (`0.20`), and road-cue grounding (`0.20`) with hallucination (`-0.60`) and verbosity (`-0.30`) penalties.

</details>

- **Common Pitfall**: When the predicted span sits completely inside ground truth, the union equals ground-truth length `7.0 s`, not the sum of both intervals.

<a id="e26-08"></a>

### E26-08: `[T3 Lab · Zero-GPU Verification]` DuplexPO 20-Frame Critical-Window Gradient Mask and Non-Critical Zero-Gradient Check

- **CLI**: `python3 scripts/omni_lab.py run V3-E26-08 --trace`
- **Problem**: In a 20-frame full-duplex simulation (seed `20262608`, advantage `1.25`) with critical window `[10, 13]`, verify the maximum absolute non-critical gradient and critical-window gradient norm, then answer `q-e26-05`: why must production still keep global KL anchoring and OpenBookQA checks?

<details><summary>Reference Solution and Numerical Verification</summary>

1. Critical window `[10, 11, 12, 13]` spans `4` frames; the maximum absolute policy gradient across the 16 non-critical frames is exactly `0.0`, while the critical-window L2 gradient norm equals `5.873832` (`strict_isolation_verified = True`).
2. `q-e26-05` root cause: zero masking blocks direct backpropagation from non-critical frames, yet backbone parameters are shared across all time steps, so repeated updates still induce indirect representation drift. Retaining global KL anchoring and running OpenBookQA / MMSU regression suites stays mandatory.

</details>

- **Common Pitfall**: Zero gradient on local time steps does not guarantee zero forgetting across shared parameter space.

<a id="e26-09"></a>

### E26-09: `[T3 Lab · Zero-GPU Verification]` DiffRO Multi-Objective Acoustic Reward and Anti-UTMOS-Gaming KL Verification

- **CLI**: `python3 scripts/omni_lab.py run V3-E26-09 --trace`
- **Problem**: Four candidates report `[WER, SIM-o, UTMOS, KL]` tuples `[0.04, 0.86, 4.15, 0.18]`, `[0.08, 0.80, 4.05, 0.22]`, `[0.22, 0.58, 4.45, 2.40]`, and `[0.05, 0.84, 4.10, 0.20]`. With weights `0.50 / 0.35 / 0.15` and $\beta_{\mathrm{KL}} = 0.25$, compare the UTMOS-only winner against the composite winner and state the boundary for external commercial TTS.

$$
R_{\mathrm{DiffRO}}
= w_{\mathrm{wer}}(1 - \mathrm{WER})
+ w_{\mathrm{sim}}\,\mathrm{SIM\text{-}o}
+ w_{\mathrm{mos}}\,\frac{\mathrm{UTMOS}}{5}
- \beta_{\mathrm{KL}}\,D_{\mathrm{KL}}
\tag{S26-7}
$$

Here, $w_{\mathrm{wer}}$, $w_{\mathrm{sim}}$, and $w_{\mathrm{mos}}$ denote weights on intelligibility, speaker similarity, and speech quality proxy; $\beta_{\mathrm{KL}}$ denotes the KL penalty coefficient; and $D_{\mathrm{KL}}$ denotes KL divergence in nats.

<details><summary>Reference Solution and Numerical Verification</summary>

1. Ranking by UTMOS alone picks distorted candidate 2 (`4.45`, yet `22%` WER and `2.40` KL); evaluating Eq. `(S26-7)` gives `[0.8605, 0.8065, 0.1265, 0.8420]` and reliably selects candidate 0 (`reward_hacking_blocked = True`).
2. Teams consuming closed commercial streaming TTS APIs have neither Talker weights nor gradient access, so they skip DiffRO and DiffusionNFT and align Thinker text and prosody control tags instead.

</details>

- **Common Pitfall**: Adding raw 5-point UTMOS scores to `[0, 1]` metrics without dividing by `5` silently inflates its weight fivefold.

<a id="e26-10"></a>

### E26-10: `[T2 Derivation · Specimen Audit]` Audio RL Battlefield Taxonomy and SPEC-13 Counterfactual Shortcut Filtering Audit

- **CLI**: `python3 scripts/omni_lab.py run V3-E26-10 --trace`
- **Problem**: Audit counterfactual score margins (threshold `3.5`) across the 3 preference pairs in `SPEC-13` and verify coverage of all four battlefields in `SPEC-14`. Then recompute `q-e26-04`: the `ASSET` ranking flip across Plans A, B, and C at $\lambda_{\mathrm{rate}} = 0.80$, plus the four `AuTAgent` net rewards at tool cost `0.15`.

<details><summary>Solution and Numerical Verification</summary>

1. `SPEC-13` retains 2 acoustically grounded pairs (`6.3` and `5.7`) and filters out 1 text-only shortcut (`0.2 < 3.5`); `SPEC-14` spans all four battlefields: reasoning, waveform rubrics, full-duplex timing, and generation.
2. `q-e26-04`: at $\lambda_{\mathrm{rate}} = 0.80$, Plan A drops to `0.15`, Plan B scores `0.3484`, and Plan C jumps to `0.524` to take first place; at tool cost `0.15`, the four `AuTAgent` outcomes yield net rewards `+0.85`, `-0.15`, `-0.15`, and `-1.15`.

</details>

- **Common Pitfall**: Running DPO without counterfactual margin filtering admits general-knowledge prompts and rewards auditory blindness.

<a id="e26-11"></a>

### E26-11: `[T4 System · Launch Gate] ★` Joint Anti-Blindness Launch Gate and HalluAudio False-Premise Refusal Check

- **CLI**: `python3 scripts/omni_lab.py run V3-E26-11 --trace`
- **Problem**: Verify the 3 checks and reward–penalty gap on the `SPEC-14` false-premise specimen, test the joint launch gate (`ATAR >= 0.75`, `blind_drop >= 0.15`, and false-premise refusal) on System A (`0.88 / 0.42 / True`) vs. System B (`0.40 / 0.04 / False`), and answer `q-e26-03`.

<details><summary>Solution and Numerical Verification</summary>

1. Specimen `rlvr_false_premise_003` passes all 3 checks with a `+1.0` reward vs. `-0.6` penalty (`1.60` margin); the joint gate clears System A and blocks blind System B.
2. `q-e26-03`: automated CI around `rb_t7_01..03.ogg` must verify intact accuracy, counterfactual answer shift, and false-premise refusal. A frozen `0.3B` `wav2vec2-CTC` judge runs offline during training only, adding zero inference latency while heavily penalizing hallucinated insertions over silence.

</details>

- **Common Pitfall**: Tracking accuracy alone lets sycophantic models pass on false premises; release gating requires a logical AND across all three conditions.
