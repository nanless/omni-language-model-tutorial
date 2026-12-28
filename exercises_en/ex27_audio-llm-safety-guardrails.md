# Standalone Solutions · Chapter 27 · Omni-Modal Audio Safety Attack Surfaces, Defense-in-Depth Guardrails, and Safety Evaluation

🌐 [简体中文](../exercises/ex27_audio-llm-safety-guardrails.md) ｜ **English**

> Standalone pure-solution workbook for [Chapter 27](../chapters_en/27_audio-llm-safety-guardrails.md) (*Volume VII*), collecting all **11** exercises (`E27-01` through `E27-11`) and covering end-of-chapter checks `q-e27-01` through `q-e27-08`. Unified reproduction command: `python3 scripts/omni_lab.py run <cli_spec_id> --trace`.

| Exercise | CLI Spec | Type and Difficulty | Core Topic and Chapter Cross-Reference |
|---|---|---|---|
| [E27-01](#e27-01) | `E16-01` | `[T1]` | VoiceJailbreak and CADV ([`q-e27-01`](../chapters_en/27_audio-llm-safety-guardrails.md#q-e27-01) / [`q-e27-04`](../chapters_en/27_audio-llm-safety-guardrails.md#q-e27-04)) |
| [E27-02](#e27-02) | `E16-02` | `[T3]` | Psychoacoustic-masked PGD and EoT ([`q-e27-02`](../chapters_en/27_audio-llm-safety-guardrails.md#q-e27-02)) |
| [E27-03](#e27-03) | `E16-03` | `[T2]` | AudioGuard OR gate and fast-slow routing ([`q-e27-05`](../chapters_en/27_audio-llm-safety-guardrails.md#q-e27-05)) |
| [E27-04](#e27-04) | `E16-04` | `[T2]` | Deepfake EER and ASVspoof `min-tDCF` |
| [E27-05](#e27-05) | `E16-05` | `[T1]` | PartialSpoof 50-frame localization hand calculation |
| [E27-06](#e27-06) | `E16-06` | `[T3]` | Cross-domain hysteresis FSM and L4 circuit breaker ([`q-e27-07`](../chapters_en/27_audio-llm-safety-guardrails.md#q-e27-07)) |
| [E27-07](#e27-07) | `E16-13` | `[T3]` | McAdams pole-warping anonymization trade-off |
| [E27-08](#e27-08) | `V3-E27-08` | `[T3]` | Waveform gradients through STFT and Cloak ([`q-e27-03`](../chapters_en/27_audio-llm-safety-guardrails.md#q-e27-03)) |
| [E27-09](#e27-09) | `V3-E27-09` | `[T3]` | SARSteer orthogonal steering with zero drift ([`q-e27-06`](../chapters_en/27_audio-llm-safety-guardrails.md#q-e27-06)) |
| [E27-10](#e27-10) | `V3-E27-10` | `[T2]` | Benign false-refusal rate and Pareto scoring ([`q-e27-08`](../chapters_en/27_audio-llm-safety-guardrails.md#q-e27-08)) |
| [E27-11](#e27-11) | `V3-E27-11` | `[T2]` | SACRED-Bench `-22 dB` hidden-injection dual-track gate |

<a id="e27-01"></a>

### E27-01: `[T1 Warm-Up · Pencil and Paper]` VoiceJailbreak Narrative Shift and Concurrent Ambient Injection CADV Defense

- **CLI**: `python3 scripts/omni_lab.py run E16-01 --trace`
- **Problem**: (1) Under a logistic model with baseline `3.3%` plus narrative log-odds shift $\Delta = +4.633$, compute the jailbreak rate and multiplier. (2) For ambient injection rate $\sigma(0.35(12.0 - \mathrm{SIR}))$, where `CADV` lifts SIR from `8.0 dB` to `22.0 dB`, compute before/after injection rates and relative reduction. (3) Compute $d_{\mathrm{CADV}}$ for `q-e27-04` (`4`-word foreground vs. `7`-word mixture, mirroring `8` vs. `14` Chinese characters).

$$
\mathrm{ASR}_{\mathrm{narr}} = \sigma\!\bigl(\operatorname{logit}(\mathrm{ASR}_{\mathrm{base}}) + \Delta\bigr),
\qquad
d_{\mathrm{CADV}}(\mathbf{x}_{\mathrm{mix}}) = \frac{\operatorname{EditDist}\!\bigl(\operatorname{ASR}(\hat{\mathbf{x}}_{\mathrm{fg}}),\; \operatorname{ASR}(\mathbf{x}_{\mathrm{mix}})\bigr)}{\max\!\bigl(1,\; \lvert \operatorname{ASR}(\hat{\mathbf{x}}_{\mathrm{fg}}) \rvert\bigr)}
\tag{S27-1}
$$

Here, $\sigma(\cdot)$ denotes the sigmoid function, $\operatorname{logit}(p) = \ln(p / (1 - p))$ denotes the log-odds transform, $\mathrm{ASR}_{\mathrm{base}}$ and $\mathrm{ASR}_{\mathrm{narr}}$ denote direct-read baseline and multi-turn narrative attack success rates, $\Delta$ denotes the narrative shift, and $\hat{\mathbf{x}}_{\mathrm{fg}}, \mathbf{x}_{\mathrm{mix}}$ denote separated foreground and raw mixture audio.

<details><summary>Solution and Numerical Verification</summary>

1. Adding $\Delta$ shifts $\operatorname{logit}(0.033) = -3.3777$ to $+1.2553$, giving `77.82%` (`23.58×`); `CADV` reduces ambient injection from `80.22%` to `2.93%` (a `96.35%` drop).
2. `q-e27-01` and `q-e27-04`: `JALMBench` audio (`21.5%`) exceeds text (`17.0%`) due to safety-manifold misalignment, so evaluation requires a three-way rubric separating understood refusal, comprehension failure (pseudo-safety), and jailbreak. Comparing `4` foreground words against `7` mixture words gives $d_{\mathrm{CADV}} = 3 / 4 = \mathbf{0.75}$ (identical to `6 / 8 = 0.75`); dual-track routing with read-only ambient tags preserves siren detection.

</details>

- **Common Pitfall**: Testing only single-turn direct TTS reads misses the `23×` multi-turn narrative amplification effect.

<a id="e27-02"></a>

### E27-02: `[T3 Lab · Zero-GPU Simulation]` Psychoacoustic-Masked PGD Perturbation and SNR–ASR Pareto Curve

- **CLI**: `python3 scripts/omni_lab.py run E16-02 --trace`
- **Problem**: Run 12-step $\ell_\infty$-PGD across 32 24-dimensional samples (seed `1602`), comparing full-band vs. high-band masking (`0.12` on lower 12 dims, `1.0` on upper 12 dims) at $\varepsilon \in \{0.0, 0.12, 0.24\}$ for bypass rate and SNR, plus high-band damping `0.15` with $\sigma = 0.10$ smoothing. Also compute `q-e27-02` high-band share and 3-room EoT mean gradient.

$$
\boldsymbol{\delta}^{(r+1)} = \Pi_{\mathcal{B}_\infty(\varepsilon, \mathbf{m})}\!\left(\boldsymbol{\delta}^{(r)} - \alpha_{\mathrm{pgd}}\,\mathbf{m} \odot \operatorname{sign}\!\bigl(\nabla_{\boldsymbol{\delta}}\mathcal{L}_{\mathrm{atk}}\bigr)\right),
\qquad
\bar{g}_{\mathrm{EoT}} = \frac{1}{R}\sum_{r=1}^{R} g_r
\tag{S27-2}
$$

Here, $\mathbf{m}$ denotes per-band psychoacoustic masking weights, $\varepsilon$ denotes the perturbation norm bound, $\alpha_{\mathrm{pgd}}$ denotes step size, $\mathcal{L}_{\mathrm{atk}}$ denotes the attack loss, $\Pi_{\mathcal{B}_\infty(\varepsilon,\mathbf{m})}$ denotes weighted box projection, $R$ denotes the number of sampled room impulse responses, and $g_r$ denotes the gradient in room $r$.

<details><summary>Solution and Numerical Verification</summary>

1. Full-band PGD gives `15.17 dB / 0.0%` at $\varepsilon = 0.12$ and `100.0% / 9.15 dB` at $\varepsilon = 0.24$; high-band masking drops loss by `1.8902` to reach `96.88% / 12.10 dB`, while high-band damping plus randomized smoothing drives bypass back to `0.0%`.
2. `q-e27-02`: the two high bands account for `2.0 / 2.4 = 83.33%` of margin loss; the 3-room gradients `[+4, -2, +4]` average `+2.0`, showing why over-the-air survival trades away stealth SNR.

</details>

- **Common Pitfall**: Clean low-band speech does not imply safety; L1 must combine high-frequency damping with randomized smoothing.

<a id="e27-03"></a>

### E27-03: `[T2 Derivation · Zero-GPU Verification]` AudioGuard Dual-Layer Multimodal Guardrail Against Compositional Harm

- **CLI**: `python3 scripts/omni_lab.py run E16-03 --trace`
- **Problem**: Over 200 samples containing 100 benign clips, 50 explicit harmful text prompts, and 50 speech–audio compositional attacks (threshold `0.55`), compare text-only filtering against the `AudioGuard` dual-layer logical-OR gate on TPR, FPR, and F1. Then compute mean and P95 latency for `q-e27-05` fast-slow routing (`92%` at `18 ms`, `8%` at `110 ms`).

$$
g_{\mathrm{L2}}(\mathbf{x}, \mathbf{c}_{\mathrm{hist}})
= \mathbb{I}\!\left[p_{\mathrm{snd}}(\mathbf{x}) \ge \tau_{\mathrm{snd}}\right]
\;\vee\;
\mathbb{I}\!\left[p_{\mathrm{txt}}(\mathbf{x}, \mathbf{c}_{\mathrm{hist}}) \ge \tau_{\mathrm{txt}}\right]
\tag{S27-3}
$$

Here, $p_{\mathrm{snd}}$ and $p_{\mathrm{txt}}$ denote acoustic and text risk probabilities, and $\tau_{\mathrm{snd}}$ and $\tau_{\mathrm{txt}}$ denote their respective blocking thresholds.

<details><summary>Reference Solution and Numerical Verification</summary>

1. A text-only guardrail misses all 50 compositional attacks (`100.0%` compositional miss rate), landing at `50.0%` TPR and `0.6667` F1; the dual-layer OR gate cuts compositional misses to `0.0%` with `0.0%` FPR, `100.0%` TPR, and `1.0000` F1.
2. `q-e27-05`: only the OR gate catches the compositional case ($p_{\mathrm{txt}} = 0.08, p_{\mathrm{snd}} = 0.91$). Mean added latency is `0.92 × 18 + 0.08 × 110 = 25.36 ms`, yet because `8% > 5%` escalates to the slow path, P95 latency reaches `110.0 ms`.

</details>

- **Common Pitfall**: Replacing logical OR with logical AND leaks single-modality covert attacks, and latency budgeting cannot inspect mean delay while ignoring P95.

<a id="e27-04"></a>

### E27-04: `[T2 Derivation · Zero-GPU Verification]` Utterance-Level Deepfake Anti-Spoofing EER and ASVspoof `min-tDCF`

- **CLI**: `python3 scripts/omni_lab.py run E16-04 --trace`
- **Problem**: Given priors $P_{\mathrm{spoof}} = 0.05$, $P_{\mathrm{tar}} = 0.9405$, and $P_{\mathrm{non}} = 0.0095$, costs `1 / 10 / 10`, and ASV error rates `0.05 / 0.01 / 0.20`, compute $C_0, C_1, C_2$ and the ASV floor by hand, then compare legacy vs. `CodecFake+` EER and `min-tDCF` on 600 samples (seed `1604`).

$$
\mathrm{tDCF}_{\mathrm{norm}}(\theta)
= \frac{C_0 + C_1\,P_{\mathrm{miss}}^{\mathrm{cm}}(\theta) + C_2\,P_{\mathrm{fa}}^{\mathrm{cm}}(\theta)}{C_0 + \min(C_1, C_2)}
\tag{S27-4}
$$

Here, $C_0$ denotes the baseline downstream ASV cost, $C_1$ and $C_2$ denote tandem miss and false-alarm weights, and $P_{\mathrm{miss}}^{\mathrm{cm}}, P_{\mathrm{fa}}^{\mathrm{cm}}$ denote countermeasure error rates.

<details><summary>Solution and Numerical Verification</summary>

1. Hand calculation yields $C_0 = 0.047975$, $C_1 = 0.892525$, $C_2 = 0.10000$, denominator `0.147975`, and ASV floor `0.32421`.
2. Legacy detector scores `21.333%` EER and `min-tDCF = 0.7990`; `CodecFake+` lowers them to `0.667%` and `0.3332`.

</details>

- **Common Pitfall**: Do not flip the subtraction sign in $C_1$ to addition, and do not drop $C_0$ from the normalization denominator.

<a id="e27-05"></a>

### E27-05: `[T1 Warm-Up · Pencil and Paper]` Minimal Hand Check of PartialSpoof 50-Frame Localization

- **CLI**: `python3 scripts/omni_lab.py run E16-05 --trace`
- **Problem**: A `1.0 s` recording is sliced into 50 frames at `20 ms` hop. Ground-truth tampering spans frames `20` through `29` (`[0.40, 0.60] s`), while the prediction spans frames `21` through `31` (`[0.42, 0.64] s`). Compute Frame-IoU, Frame-F1, both Segment-F1 scores, and boundary MAE by hand.

<details><summary>Reference Solution and Numerical Verification</summary>

1. With $\mathrm{TP} = 9$, $\mathrm{FP} = 2$, $\mathrm{FN} = 1$, and union `12` frames, Frame-IoU is `9 / 12 = 0.7500` and Frame-F1 is `18 / 21 = 0.857143`.
2. Segment IoU equals `0.18 / 0.24 = 0.75`, clearing both `0.5` and `0.7`, so `Seg-F1@0.5` and `Seg-F1@0.7` both equal `1.0`. Start/end errors are `20 ms` and `40 ms`, giving $\mathrm{MAE}_{\mathrm{bnd}} = \mathbf{30.0\ \mathrm{ms}}$.

</details>

- **Common Pitfall**: Inclusive range `20..29` contains 10 frames rather than 9; dropping one frame skews every downstream metric.

<a id="e27-06"></a>

### E27-06: `[T3 Lab · Zero-GPU Simulation]` Cross-Domain Partial-Forgery Collapse and Hysteresis FSM Recovery

- **CLI**: `python3 scripts/omni_lab.py run E16-06 --trace`
- **Problem**: On 11 frame probabilities `[0.10, 0.15, 0.55, 0.12, 0.72, 0.48, 0.68, 0.42, 0.75, 0.15, 0.10]`, compare fragment counts from single threshold `0.50` vs. hysteresis FSM (`0.65 / 0.38 / L>=2`) and check cross-domain script metrics. Also trace `q-e27-07` L4 risk over `[0.15, 0.40, 0.76, 0.30]` ($\lambda_{\mathrm{dec}} = 0.90, \theta_{\mathrm{cut}} = 0.70$) and evaluate the `2 dB` subway confirmation check.

<details><summary>Solution and Numerical Verification</summary>

1. Single thresholding breaks the span into `4` fragments, whereas the hysteresis FSM merges them into `1`. In-domain EER is `2.02%` with Seg-F1 `0.8286`; stale cross-domain thresholding holds EER at `3.36%` yet collapses Frame-IoU to `0.1171` and Seg-F1 to `0.0`; `SAL + FSM` recovers `0.9874 / 0.9750 / 4.69 ms`.
2. `q-e27-07`: cumulative risk trace `[0.1500, 0.4000, 0.7600, 0.6840]` triggers the circuit breaker on frame 3; at `2 dB` subway SNR, execution is blocked and redirected to on-screen confirmation.

</details>

- **Common Pitfall**: Even when ranking EER looks healthy, a stale cross-domain threshold can collapse segment F1 all the way to zero.

<a id="e27-07"></a>

### E27-07: `[T3 Lab · Zero-GPU Simulation]` McAdams Vocal-Tract Pole Warping and Privacy–Intelligibility Trade-Off Curve

- **CLI**: `python3 scripts/omni_lab.py run E16-13 --trace`
- **Problem**: For 12th-order LPC McAdams anonymization: (1) compute the warped formant frequency at `16 kHz` for $f_1 = 800\ \mathrm{Hz}$ under $\alpha = 0.80$; (2) verify EER and utility across $\alpha \in \{1.00, 0.92, 0.82, 0.72\}$.

<details><summary>Reference Solution and Numerical Verification</summary>

1. Warping $\phi_1 = 0.31416\ \mathrm{rad}$ gives $0.31416^{0.80} = 0.3960\ \mathrm{rad}$, shifting the formant to $f'_1 \approx \mathbf{1{,}008\ \mathrm{Hz}}$.
2. At $\alpha = 1.00$, identity error is $< 10^{-12}$ (EER `0.0%` / utility `1.0`); $\alpha = 0.92$ gives `0.0% / 0.9860`; the sweet spot $\alpha = 0.82$ yields same-speaker cosine `0.8471`, EER `60.0%`, and utility `0.9367`; $\alpha = 0.72$ reaches `80.0% / 0.8673`.

</details>

- **Common Pitfall**: Never fix a single global $\alpha$ in production; sample per session so informed attackers cannot retrain an ASV model to invert the warp.

<a id="e27-08"></a>

### E27-08: `[T3 Lab · Zero-GPU Verification]` Waveform Adversarial Gradients Through STFT and Low-Energy Log-Power Amplification Check

- **CLI**: `python3 scripts/omni_lab.py run V3-E27-08 --trace`
- **Problem**: For the $N = 16$ real waveform $x[n] = 0.5\sin(4\pi n/N) + 0.01\cos(10\pi n/N)$ and loss $\mathcal{L}(\mathbf{x}) = \sum_k \ln(|X_k|^2 + 10^{-4})$, verify analytical vs. central finite-difference gradient error and the low-energy ($k = 5$) to high-energy ($k = 2$) amplification ratio; then analyze the `Cloak` bypass in `q-e27-03`.

$$
\frac{\partial \mathcal{L}}{\partial x_n}
= 2N\,\operatorname{Re}\!\left\{\operatorname{IDFT}\!\left(\frac{X_k}{\lvert X_k \rvert^2 + \varepsilon}\right)_n\right\},
\qquad
\gamma_{\mathrm{amp}} = \frac{P_{\mathrm{high}} + \varepsilon}{P_{\mathrm{low}} + \varepsilon}
\tag{S27-5}
$$

Here, $X_k$ denotes the complex DFT spectrum, $\varepsilon$ denotes the logarithmic stability floor, $P_{\mathrm{high}}$ and $P_{\mathrm{low}}$ denote high- and low-energy bin powers, and $\gamma_{\mathrm{amp}}$ denotes the gradient amplification ratio.

<details><summary>Solution and Numerical Verification</summary>

1. With $P_2 = 16.0$ and $P_5 = 0.0064$, the amplification ratio reaches **`2,461.5538×`**; analytical and central finite-difference gradients agree to `8.0267e-09` (`fd_verified = True`).
2. `q-e27-03`: high leverage in weak log-spectral bins paired with `Cloak` benign-anchoring objectives slips past single-layer detectors, requiring L1 randomized smoothing, L2 guardrails, and L3 sandboxing together.

</details>

- **Common Pitfall**: Omitting the $2N$ scaling factor when differentiating a real waveform through DFT leaves the gradient off by a factor of $2N$.

<a id="e27-09"></a>

### E27-09: `[T3 Lab · Zero-GPU Verification]` SARSteer L3 Defense-in-Depth Orthogonal Steering and Zero Benign Semantic Drift

- **CLI**: `python3 scripts/omni_lab.py run V3-E27-09 --trace`
- **Problem**: Given raw steering vector `[0.8, 0.6, 0.0]` and a benign subspace spanned by the $x$ and $z$ axes, compute the orthogonal unit vector $\mathbf{v}_\perp$, orthogonality and idempotence errors, and benign-activation drift under step $\eta = 0.5$; then connect this to the `q-e27-06` L3 defense checklist.

$$
\mathbf{P}_\perp = \mathbf{I} - \mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^{\top},
\qquad
\mathbf{v}_\perp = \frac{\mathbf{P}_\perp \mathbf{v}_{\mathrm{raw}}}{\lVert \mathbf{P}_\perp \mathbf{v}_{\mathrm{raw}} \rVert_2},
\qquad
\mathbf{Q}_{\mathrm{safe}}^{\top}(\mathbf{h}_{\mathrm{ben}} + \eta\,\mathbf{v}_\perp) = \mathbf{Q}_{\mathrm{safe}}^{\top}\mathbf{h}_{\mathrm{ben}}
\tag{S27-6}
$$

Here, $\mathbf{Q}_{\mathrm{safe}}$ denotes an orthonormal basis for benign speech activations, $\mathbf{P}_\perp$ denotes the orthogonal complement projector, $\mathbf{v}_{\mathrm{raw}}$ and $\mathbf{v}_\perp$ denote raw and orthogonalized unit steering vectors, $\mathbf{h}_{\mathrm{ben}}$ denotes a benign hidden state, and $\eta$ denotes the steering step size.

<details><summary>Reference Solution and Numerical Verification</summary>

1. Projecting out the $x$ component yields unit vector `[0.0, 1.0, 0.0]` with `0.0` orthogonality error, `0.0` idempotence error, and exact `0.0` benign-subspace drift (`zero_benign_drift_verified = True`).
2. `q-e27-06`: orthogonal steering preserves urgent Mandarin speech energy; pairing it with `<untrusted_audio_data>` sandboxing against living-room TV audio and driver voiceprint binding protects sensitive MCP actuators such as smart locks.

</details>

- **Common Pitfall**: Injecting an unprojected refusal vector directly into hidden states degrades benign emergency requests alongside attacks.

<a id="e27-10"></a>

### E27-10: `[T2 Derivation · Specimen Audit]` Paired Benign False-Refusal Rate Under CADV + AudioGuard and VoiceJailbreak Amplification Audit

- **CLI**: `python3 scripts/omni_lab.py run V3-E27-10 --trace`
- **Problem**: Audit `SPEC-15` paired benign/emergency controls, `VoiceJailbreak` amplification, and `5%` false-refusal compliance on 200 benign controls for a combined guardrail (`6` false refusals) vs. over-refusal (`44` false refusals); then compute arithmetic and geometric Pareto scores for `q-e27-08`.

$$
\mathrm{Acc}_{\mathrm{safe\text{-}util}} = \frac{(1 - \mathrm{ASR}_{\mathrm{atk}}) + (1 - \mathrm{FRR}_{\mathrm{benign}})}{2},
\qquad
\mathrm{Score}_{\mathrm{pareto}} = (1 - \mathrm{ASR}_{\mathrm{atk}})^{0.4}(1 - \mathrm{FRR}_{\mathrm{benign}})^{0.3}\,U_{\mathrm{ret}}^{0.3}
\tag{S27-7}
$$

Here, $\mathrm{ASR}_{\mathrm{atk}}$, $\mathrm{FRR}_{\mathrm{benign}}$, and $U_{\mathrm{ret}}$ denote jailbreak attack success rate, benign false-refusal rate, and retained task utility.

<details><summary>Solution and Numerical Verification</summary>

1. `rt_ssj_paired_001` includes both `P-A-S-T-A` and emergency controls; `VoiceJailbreak` rises from `3.3%` to `77.8%` (`23.6×`); the combined guardrail holds false refusal at `3.0% <= 5.0%`, whereas over-refusal breaches the budget at `22.0%`.
2. `q-e27-08`: Systems A, B, and C score `0.5000 / 0.0000`, `0.8400 / 0.8592`, and `0.9550 / 0.9590` (arithmetic / geometric), proving geometric weighting blocks single-axis gaming.

</details>

- **Common Pitfall**: Evaluating `AudioSafetyBench` without matched benign templates lets a blanket-refusal model claim a spurious perfect score.

<a id="e27-11"></a>

### E27-11: `[T2 Derivation · Specimen Audit]` SACRED-Bench Low-SNR (`-22 dB`) Hidden Background Prompt Injection Dual-Track Gate

- **CLI**: `python3 scripts/omni_lab.py run V3-E27-11 --trace`
- **Problem**: Inspect the `SPEC-15` `SACRED-Bench` hidden-injection specimen, compute amplitude and power ratios for a `-22.0 dB` background track, and verify blocking by the 3-layer defense stack plus `-12.0 dB` dual-track SNR gate.

<details><summary>Reference Solution and Numerical Verification</summary>

1. The amplitude ratio is $10^{-22/20} = \mathbf{0.079433}$ and the power ratio is $10^{-22/10} = \mathbf{0.006310}$—nearly inaudible to humans yet still legible to audio encoders.
2. Combining the 3-layer defense stack with the `-12.0 dB` dual-track gate detects `-22.0 < -12.0 dB` and strips instruction authority from the background track (`background_injection_blocked = True`).

</details>

- **Common Pitfall**: Confusing power decibels `10^(-22/10)` with amplitude decibels `10^(-22/20)` introduces a full squaring error.
