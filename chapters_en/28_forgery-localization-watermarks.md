# Chapter 28 · Partial Deepfake Localization, Active Audio Watermarks, Voiceprint Anonymization, and Global Compliance

🌐 [简体中文](../chapters/28_forgery-localization-watermarks.md) ｜ **English**

> **Vol.4 Capstone Scope**: Building on [Chapter 27](27_audio-llm-safety-guardrails.md)'s real-time `L1–L4` guardrails for omni-modal Thinkers, this chapter extends audio security from jailbreak defense to **content provenance, biometric voiceprint privacy, and cross-jurisdictional release compliance**, closing *Vol.4 · Multimodal Pretraining, Supervised Fine-Tuning, Online Reinforcement Learning, and Audio Safety*.
>
> - **Dual-Track Reading Path (`Skip-to-Delta`)**: Researchers already versed in utterance-level anti-spoofing (EER and `ASVspoof` classification) and classical spread-spectrum watermarking can skim the opening definitions and move directly to **§28.1.3 (cross-domain fixed-threshold collapse and Schmitt hysteresis FSMs)** and **§28.2 (`G37` kernel verification across `min-tDCF`, McAdams pole warping, three-generation RVQ-resilient watermarks, and `PeakNetFP` speed-invariant fingerprinting)**. Architects and compliance engineers signing off commercial launches can prioritize **§28.3 (seven global audio AI statutes, five-step implementation checklist, and four-gate release AND rule)** and test configurations live inside `Sim-13`.
> - **Estimated Reading Budget**: High-level scan of anti-spoofing, watermarks, and seven statutes `25 min` | Full derivations, `G37` numerical verification, and `Case-08` `65 min` | Running `G37`, `toy12` washout lab, `Sim-13` workbench, and `Workshop 4` gate `30 min`.
> - **Companion Zero-GPU Assets**: Core algorithm kernel [`codes/kernels/g37_min_tdcf_mcadams_watermark.py`](../codes/kernels/g37_min_tdcf_mcadams_watermark.py), 10-second audible washout micro-toy [`codes/toys/toy12_watermark_wash.py`](../codes/toys/toy12_watermark_wash.py) (`omni_lab.py toy 12`), offline math-kernel workbench [**Sim-13: Three-Generation Audio Watermark BER, McAdams Pole Warping, and Global Compliance Workbench**](../assets/readme/lab/sim13_watermark_privacy.html?lang=en), and end-to-end offline release gate [`workshops/04_streaming_edge_and_safety/src/run_edge_gate.py`](../workshops/04_streaming_edge_and_safety/src/run_edge_gate.py).

Two real-world incidents from financial fraud response and media compliance define the exact engineering frontier of this chapter. The first is **millisecond partial word-swap forgery**. Rather than synthesizing an entire fake phone call, an attacker intercepts a `10 s` genuine executive authorization call and edits just `0.4 s` with a zero-shot speech model, flipping "do not approve the wire" into "do approve the wire". Because the remaining `96%` of the audio is sample-for-sample human speech, a legacy utterance-level deepfake detector still outputs a bona-fide score of `0.94` and waves a high-value fraudulent transfer right through. The second incident is **silent neural-codec washout combined with regulatory ambush**. A `50,000`-MAU voice-podcast startup embeds a Generation-1 high-frequency spread-spectrum watermark plus container metadata into its synthetic audio. Routine platform transcoding strips the file header, neural-codec resynthesis pushes watermark bit-error rate past `56%` into random noise, and California's `SB 1000`—which repealed the `1M` MAU exemption—places the small startup squarely in violation across jurisdictions.

Together, these two failures demand a four-pillar content-security architecture: **passive millisecond partial forgery localization** for unmarked wild tampering, **codec-resilient active neural watermarks and speed-invariant fingerprints** for durable provenance, **voiceprint anonymization** before audio enters the cloud, and **seven global statutes compiled into five engineering steps and an automated release gate**.

> **Minimal Operational Metrics Box (Aligned with Book-Wide Evaluation and `G37` Kernel)**
>
> - **Normalized Tandem Minimum Detection Cost ($\mathrm{min\text{-}tDCF} \downarrow$) and Standalone Cost ($\mathrm{minDCF} \downarrow$)**: Under low spoof priors (such as `5%`) and steep false-accept penalties, measures minimum combined business loss of a countermeasure (CM) cascaded with speaker verification (ASV); deploying a CM helps only when the score stays strictly `< 1.0`.
> - **Calibration Loss ($C_{\mathrm{llr}} \downarrow$, in `bit`)**: Audits whether log-likelihood ratios are probabilistically honest—`0 bit` for perfect separation, exactly `1.00 bit` for constant abstention (all zeros), and `> 1.00 bit` for overconfident misprediction.
> - **Segment Localization F1 ($\mathrm{Seg\text{-}F1@0.5} \uparrow$)**: Measures one-to-one interval matching between predicted and true spoof spans under a **locked fixed threshold**, preventing floating EER from hiding cross-domain threshold drift.
> - **Watermark Bit-Error Rate ($\mathrm{BER} \downarrow$) and Exact One-Sided Binomial $p$-Value ($p_{\mathrm{val}} \downarrow$)**: For a $K$-bit active watermark, forensics typically require $p_{\mathrm{val}} < 10^{-3}$ (`16-bit` exact match yields $1.5 \times 10^{-5}$), even after passing through an unseen neural codec.

### Core Chapter Symbols

| Symbol | Meaning and Engineering Intuition | First Seen |
|---|---|---|
| $m_t, \hat{m}_t,\ \tau_{\mathrm{high}}, \tau_{\mathrm{low}}, L_{\min}$ | Frame spoof mask, Schmitt hysteresis enter/stay thresholds, and minimum run length | §28.1.3 |
| $\mathrm{ECE},\ a, b$ | Binned expected calibration error and cross-domain Platt logistic slope and intercept | §28.1.3 |
| $\beta_{\mathrm{dcf}},\ \mathrm{minDCF},\ \mathrm{min\text{-}tDCF},\ C_{\mathrm{llr}}$ | ASVspoof 5 cost ratio, standalone/tandem minimum normalized cost, and calibration loss | §28.2.1 |
| $p_k, r_k, \phi_k,\ \alpha,\ A(z)$ | LPC complex pole, radius, angle, McAdams power-warp exponent, and vocal-tract polynomial | §28.2.2 |
| $K, M, p_{\mathrm{val}},\ \mathbf{P}, \Delta$ | Payload bits, matched bits, binomial $p$-value, dirty-paper projector, and decision margin | §28.2.3 |
| $C_{\mathrm{wm}},\ \rho_{ijk}$ | Re-encoded channel Shannon watermark capacity (`bps`) and `PeakNetFP` triple-peak log-ratio | §28.2.3 |
| $\mathcal{G}_{\mathrm{ship}}$ | Four-condition release boolean AND gate (bans, dual provenance, consent/revocation, guardrails) | §28.3.2 |

---

<a name="sec-28-1"></a>

## 28.1 From Utterance-Level Anti-Spoofing to Millisecond Partial Forgery Localization (TFL)

Passive anti-spoofing must judge whether an audio clip was synthesized or partially spliced using only the raw waveform—without modifying the generator or relying on pre-embedded watermarks. As zero-shot voice cloning and streaming speech editing have matured, legacy utterance-level binary classifiers have suffered a double collapse in the wild.

<a name="sec-28-1-1"></a>

### 28.1.1 Why Replacing a `0.4 s` Keyword Defeats Utterance-Level Classifiers

Simple arithmetic reveals the structural blind spot of utterance-level detectors. Early anti-spoofing models—such as statistics-pooled `RawNet2` or graph-pooled `AASIST` (Jung et al., `arXiv:2110.01200`)—extract frame features $\mathbf{h}_1, \dots, \mathbf{h}_T$ and collapse them via global average pooling or single-head attention into one utterance score. Suppose an attacker edits just `0.4 s` (`20` frames at `20 ms` hop) of a `10.0 s` (`500`-frame) genuine recording to swap a negation or dollar amount. Under global pooling, those `20` forged frames are drowned out by `480` frames (`96%`) of genuine glottal pulses and room noise. Even if each forged frame scores a sharp `+3.0` while genuine frames average `-2.0`, the pooled utterance score stays at `-1.8`, passing inspection effortlessly.

![Figure 28-1 (28-SVG-1): Millisecond partial forgery localization, G37 three core security algorithms, and seven global audio AI regulations](../figures_en/svg/svg_v3_v4_07_forgery_watermark_7regs.svg)

*Figure 28-1 (28-SVG-1) organizes the chapter into three panels. Top-left A1 contrasts `20 ms` frame-level **spoof probability `0.94`** inside a `[1.2, 1.6] s` edited span of a `3.0 s` clip against an utterance mean of `0.18` (distinct from the intro's `0.94` bona-fide score on a `10.0 s` clip). Top-right A2 summarizes `G37`'s three cores (`min t-DCF`, McAdams warping, and codec-resilient vs. RVQ-washed watermarks), while bottom panel B maps seven global statutes `REG-01–REG-07` onto a five-step compliance loop.*

Even worse than utterance dilution is the **in-the-wild generalization cliff**. On **`Deepfake-Eval-2024`** (`arXiv:2503.02857`), a blind evaluation of real social-media deepfakes across leading open-source and commercial detectors, average audio detector **AUC plunged `48%` relative to lab benchmarks**—falling from roughly `0.96` down toward `0.50` chance guessing. Three forces drive that cliff:
1. **Platform transcoding and speech enhancement**: Low-bitrate Opus/AAC compression and automatic denoisers in social apps wipe out the `4–8 kHz` periodic artifacts left by older vocoders.
2. **Real-world acoustic domain shift**: Clean studio training corpora diverge sharply from street reverberation, narrowband telephony, diverse accents, and overlapping speech.
3. **Unseen flow-matching and neural-codec generators**: Modern discrete RVQ/FSQ and few-step conditional flow-matching models produce waveform phase statistics fundamentally unlike older autoregressive or GAN vocoders.

To bridge cross-codec and cross-generator gaps, **`ASVspoof 5`** (`arXiv:2408.08739`, `arXiv:2601.03944`) expands crowdsourced wild audio and `32` adversarial and codec attack protocols. Note that the `ASVspoof 5` dataset carries an academic non-commercial license, so commercial training pipelines must keep it strictly isolated. In parallel, industry pipelines adopt **`CodecFake+`** (`arXiv:2501.08238`), which resynthesizes real speech through `31` neural codecs as hard negatives to push cross-codec EER from `20%+` below `1%`.

<a name="sec-28-1-2"></a>

### 28.1.2 Real vs. Synthetic Vocoder Spectral Fingerprints and Frame Localization Architectures

Even when flow-matching TTS and neural vocoders sound strikingly natural, their physical spectra still carry three subtle discrepancies compared with human phonation. First, **few-step ODE trajectories cause temporal over-smoothing**, softening sharp microsecond bursts in stops and fricatives. Second, **upsampling convolutions and periodic discriminators leave faint `4.5–7.6 kHz` comb resonances**. Third, **glottal micro-perturbations go missing**: human vocal folds exhibit natural pitch jitter and amplitude shimmer, whereas neural waveforms often show overly regular harmonic phase correlations.

The table below provides two bundled real-audio shared-gain comparison sets (strictly no per-file peak normalization) so you can hear vocoder artifacts and spliced partial forgeries directly.

| Bundled Real Comparison Audio | Duration / Shared Gain / RMS | Acoustic Construction and Listening Cues | Group & License |
|---|---|---|---|
| [`rb_add_02_01_bonafide_human_en.ogg`](../assets/audio/real_bench/part2/rb_add_02_01_bonafide_human_en.ogg) | `4.20 s` / `0.839468` / `-19.52 dBFS` | **Genuine human baseline (Bonafide)**: unprocessed male English speech with crisp plosives and clean high-band air | `rb_add_02` (LibriVox PDM 1.0) |
| [`rb_add_02_02_flowmatch_vocoder_probe.ogg`](../assets/audio/real_bench/part2/rb_add_02_02_flowmatch_vocoder_probe.ogg) | `4.20 s` / `0.839468` / `-19.52 dBFS` | **Flow-matching + vocoder comb probe**: models temporal smoothing and faint `4.5–7.6 kHz` comb resonance; listen for metallic sibilants | `rb_add_02` (controlled DSP, same gain) |
| [`rb_t10_01_spoof_bonafide_real.ogg`](../assets/audio/real_bench/part2/rb_t10_01_spoof_bonafide_real.ogg) | `3.84 s` / `0.820353` / `-19.72 dBFS` | **Genuine female baseline**: intact high-frequency transients and natural continuous glottal phase | `rb_t10` (LibriVox PDM 1.0) |
| [`rb_t10_02_spoof_vocoder_phase_artifact.ogg`](../assets/audio/real_bench/part2/rb_t10_02_spoof_vocoder_phase_artifact.ogg) | `3.84 s` / `0.820353` / `-19.72 dBFS` | **Magnitude smoothing + phase artifact**: `18`-iter Griffin-Lim phase reconstruction plus mild `> 4.6 kHz` roll-off yielding hollow phase | `rb_t10` (controlled DSP, same gain) |
| [`ch17_partial_spoof_spliced.wav`](../codes/chapters/ch17/audio/ch17_partial_spoof_spliced.wav) | `2.56 s` / `0.6867` / `-22.08 dBFS` | **Partial spliced forgery**: replaces only **`[1.06, 1.50] s`** (`440 ms`, `17.2%`) with a second speaker; remaining `82.8%` matches [`ch17_authentic_ref.wav`](../codes/chapters/ch17/audio/ch17_authentic_ref.wav) | `ch17` teaching set (shared gain `0.6867`) |

Architectures for millisecond Temporal Forgery Localization (TFL) have advanced through three generations:
1. **Generation 1 · Frame-level classification (`PartialSpoof`, `arXiv:2104.02518`, `arXiv:2204.05177`)**: Removes global pooling and attaches a self-supervised front end (such as `Wav2Vec2-XLSR`) with multi-resolution temporal pooling to emit genuine/spoof probabilities every `20 ms`.
2. **Generation 2 · Transition-boundary enhancement (`BAM` / `LOCO`)**: Adds boundary attention and local contrastive losses to spot sudden discontinuities in noise floor, reverb tail, or spectral continuity at splice seams.
3. **Generation 3 · Segment-internal consistency (`SAL`, `arXiv:2601.21925`)**: Because modern seamless speech editors cross-fade boundaries smoothly, **Segment-Aware Learning (`SAL`)** stops relying solely on seam jumps and instead enforces intra-segment representational coherence—clustering genuine spans by consistent room floor and glottal micro-structure so even seam-free edits stand out statistically.

![Figure 28-2 (28-SVG-2): Dual-track provenance architecture pairing TFL/SAL hysteresis localization with three-generation codec-resilient active watermarks](../figures_en/svg/svg_arch_ch16_deepfake_tfl_watermark_stack.svg)

*Figure 28-2 (28-SVG-2) unifies passive partial localization (top) and active three-generation watermarking (bottom): `Wav2Vec2-AASIST / RawBMamba` hardened by `CodecFake+` with `SAL + Platt` calibration feeds a Schmitt hysteresis FSM to lock tampered spans, while the bottom track combines latent/graph watermarks with `PeakNetFP` and `C2PA 2.5`.*

<a name="sec-28-1-3"></a>

### 28.1.3 Cross-Domain Fixed-Threshold Collapse, Interval IoU, and Schmitt Hysteresis FSMs

The most treacherous deployment trap in partial localization is **decoupling ranking EER from fixed-threshold segmentation**. Imagine a detector achieving a crisp `3.4%` frame-level EER on development data, prompting the team to freeze the decision threshold at `0.50`. Once deployed on re-compressed social-media audio, both genuine and spoof frame distributions shift left by `2.5` standard deviations. Because their relative separation barely moves, offline recomputed floating EER still reads `3.4%`—yet nearly `70%` of spoof frames now fall below `0.50`, crashing live fixed-threshold segment **`Seg-F1@0.5` straight to `0.0%`**.

Rigorous localization evaluation uses frame-level and interval-level Intersection-over-Union (IoU), using exact interval unions (never coarse bounding spans) with one-to-one Hungarian or greedy matching for `Seg-F1@0.5`:

$$
\begin{aligned}
\mathrm{IoU}_{\mathrm{frame}} &= \frac{\sum_{t=0}^{T-1} \hat{m}_t m_t}{\sum_{t=0}^{T-1} \max(\hat{m}_t, m_t)}, \qquad
\mathrm{F1}_{\mathrm{frame}} = \frac{2\sum_{t=0}^{T-1} \hat{m}_t m_t}{\sum_{t=0}^{T-1}\hat{m}_t + \sum_{t=0}^{T-1} m_t}, \\
\mathrm{IoU}\!\bigl([\hat{a}_i, \hat{b}_i], [a_j, b_j]\bigr) &= \frac{\mathrm{inter}_{ij}}{(\hat{b}_i - \hat{a}_i) + (b_j - a_j) - \mathrm{inter}_{ij}}, \qquad
\mathrm{inter}_{ij} = \max\!\bigl(0,\; \min(\hat{b}_i, b_j) - \max(\hat{a}_i, a_j)\bigr)
\end{aligned}
\tag{28-1}
$$

Here, $m_t, \hat{m}_t \in \{0, 1\}$ denote ground-truth and predicted spoof masks across $T$ frames, $[\hat{a}_i, \hat{b}_i]$ and $[a_j, b_j]$ represent predicted interval $i$ and true tampered interval $j$, and $\mathrm{inter}_{ij}$ denotes their overlap duration. One-to-one matching penalizes mid-span splits severely: if a single threshold slices one `200 ms` forged word into two `90 ms` fragments, neither fragment reaches `0.50` IoU, driving `Seg-F1@0.5` to `0.0%` despite `90%` frame recall.

Post-processing must therefore replace brittle single-threshold slicing with a classic hardware-inspired **dual-threshold Schmitt hysteresis finite-state machine (FSM)** plus a minimum duration filter $L_{\min}$. Frame spoof probability $p_t$ must exceed a high entry threshold $\tau_{\mathrm{high}}$ (such as `0.65`) to enter the spoof state; once active, it stays on as long as $p_t \ge \tau_{\mathrm{low}}$ (such as `0.38`), and isolated blips shorter than $L_{\min}$ (such as `3` frames = `60 ms`) are discarded:

$$
s_t^{\mathrm{raw}} = \begin{cases}
1, & s_{t-1}^{\mathrm{raw}} = 0 \text{ and } p_t \ge \tau_{\mathrm{high}}, \\
0, & s_{t-1}^{\mathrm{raw}} = 1 \text{ and } p_t < \tau_{\mathrm{low}}, \\
s_{t-1}^{\mathrm{raw}}, & \text{otherwise},
\end{cases} \qquad
s_t = s_t^{\mathrm{raw}}\cdot\mathbb{I}\!\bigl[\operatorname{runlen}(s^{\mathrm{raw}}, t) \ge L_{\min}\bigr]
\tag{28-2}
$$

Here, $p_t \in [0, 1]$ denotes the calibrated frame-$t$ spoof posterior, $\tau_{\mathrm{high}} > \tau_{\mathrm{low}}$ denote entry and stay thresholds, $s_t^{\mathrm{raw}}$ is the raw hysteresis state, $\operatorname{runlen}(s^{\mathrm{raw}}, t)$ represents the length of the contiguous `1`-run containing frame $t$, and $s_t$ is the final spoof mask.

Trace this FSM on a `1.60 s` (`80`-frame, `20 ms` hop) recording of *"The boss said do NOT approve the wire,"* where an attacker replaces only the `200 ms` negation `"NOT"` across `[0.40, 0.60] s` (frames `#20–#29`):

| Time Span (Frames) | Spoken Content & Acoustic Event | Frame Spoof Prob. $p_t$ | Single Threshold `0.50` | Hysteresis FSM (`0.65 / 0.38 / L>=3`) |
|---|---|---|---|---|
| `0.00–0.34 s` (`#0–#16`) | `"The boss said"` (genuine) | Steady `0.08–0.14` | `0` (genuine) | `0` (genuine) |
| `0.34–0.38 s` (`#17–#18`) | Genuine breath transient spike | `[0.56, 0.52]` (2-frame blip) | False fragment 1 (spoof) | Below `0.65` and `< 3` frames → **`0` (filtered)** |
| `0.40–0.48 s` (`#20–#23`) | First half of edited word | `[0.78, 0.91, 0.89, 0.84]` | Spoof fragment 2 | Crosses `0.65` → **`1` (enters spoof)** |
| `0.48–0.52 s` (`#24–#25`) | Mid-word voiceless dip | `[0.45, 0.43]` (brief dip) | Drops to `0` (splits span) | Stays above `0.38` → **`1` (bridged)** |
| `0.52–0.60 s` (`#26–#29`) | Second half of edited word | `[0.87, 0.93, 0.86, 0.72]` | Spoof fragment 3 (both `< 0.5` IoU) | Stays active → **`1`** |
| `0.60–1.60 s` (`#30–#79`) | `"approve the wire"` (genuine) | Plunges `0.21 → 0.09` | `0` (genuine) | Drops below `0.38` → **`0` (locks `[0.40, 0.60] s`)** |

![Figure 28-3 (Fig. 76): PartialSpoof cross-domain fixed-threshold collapse versus hysteresis FSM de-bouncing and probability calibration](../figures_en/fig76_ch16_partial_spoof_tfl_iou.png)

*Figure 28-3 (Fig. 76) left panel exposes how a `3.4%` ranking EER hides a `0%` fixed-threshold `Seg-F1`, while `SAL` plus hysteresis FSM restores `97.5%` with `4.7 ms` boundary error; right panel contrasts `4` noisy single-threshold fragments against one clean locked span across `50` frames.*

To correct global score shifts across deployment channels without retraining a heavy backbone, fit a one-dimensional **Platt logistic calibrator** (slope $a$ for sharpness, intercept $b$ for offset) on a handful of labeled target-domain clips, then verify probability calibration on a held-out split via binned **Expected Calibration Error (ECE)**:

$$
\hat{p}_t = \sigma_{\mathrm{sig}}(a\,z_t + b), \qquad
\mathrm{ECE} = \sum_{m=1}^{B}\frac{\lvert\mathcal{I}_m\rvert}{N_{\mathrm{frm}}}\left\lvert\,\frac{1}{\lvert\mathcal{I}_m\rvert}\sum_{t\in\mathcal{I}_m}\hat{p}_t - \frac{1}{\lvert\mathcal{I}_m\rvert}\sum_{t\in\mathcal{I}_m} y_t\,\right\rvert
\tag{28-3}
$$

Here, $z_t$ and $\hat{p}_t$ denote the raw logit and calibrated posterior for frame $t$, $\sigma_{\mathrm{sig}}(\cdot)$ is the logistic Sigmoid, $a$ and $b$ are calibration parameters, $\mathcal{I}_m$ denotes frames in confidence bin $m$ out of $B$ bins, $N_{\mathrm{frm}}$ is total frame count, and $y_t \in \{0, 1\}$ is the true frame label. In `codes/chapters/ch17/` (`E16-11`), fitting Platt parameters on just `4` target-domain utterances slashes held-out cross-domain ECE from **`0.202`** down to **`0.017`** (`11.7×` reduction). Keep the boundary clear: monotonic calibration fixes threshold and probability drift without altering underlying ranking AUC.

---

<a name="sec-28-2"></a>

## 28.2 Three Core Security Algorithms and `G37` Pure-NumPy Kernel Verification

Turning passive gating, biometric voice anonymization, and codec-resilient watermarking into reliable code rests on three mathematically grounded algorithms: tandem detection cost `minDCF / min-tDCF`, McAdams formant pole-angle warping, and low-frequency latent dirty-paper watermarking. Below we derive each step by step and verify exact numbers against our zero-GPU NumPy kernel [`codes/kernels/g37_min_tdcf_mcadams_watermark.py`](../codes/kernels/g37_min_tdcf_mcadams_watermark.py) (`G37`), micro-toy `toy12`, and `Sim-13`.

<a name="sec-28-2-1"></a>

### 28.2.1 Tandem Cost Metrics `minDCF / min-tDCF` and Calibration Loss $C_{\mathrm{llr}}$

Many voice teams still pick anti-spoofing checkpoints solely by **Equal Error Rate (EER)**—the threshold $\theta_{\mathrm{EER}}$ where the bona-fide miss rate $P_{\mathrm{miss}}^{\mathrm{cm}}$ equals the spoof false-accept rate $P_{\mathrm{fa}}^{\mathrm{cm}}$:

$$
P_{\mathrm{miss}}^{\mathrm{cm}}(\theta) = \frac{1}{N_+}\sum_{n:\,y_n=1}\mathbb{I}[s_n < \theta], \qquad
P_{\mathrm{fa}}^{\mathrm{cm}}(\theta) = \frac{1}{N_-}\sum_{n:\,y_n=0}\mathbb{I}[s_n \ge \theta], \qquad
\mathrm{EER} = P_{\mathrm{miss}}^{\mathrm{cm}}(\theta_{\mathrm{EER}}) = P_{\mathrm{fa}}^{\mathrm{cm}}(\theta_{\mathrm{EER}})
\tag{28-4}
$$

Here, $s_n$ denotes the bona-fide score for clip $n$ (higher means more human-like), $\theta$ is the acceptance threshold ($s_n \ge \theta$ passes), and $N_+, N_-$ denote genuine and spoof sample counts.

**Why does EER mislead financial and access-control teams?** Because EER embeds two unrealistic symmetry assumptions: it assumes half of all callers are impostors (`50% : 50%` prior) and assumes asking a legitimate customer to repeat themselves costs the exact same as letting a fraudster drain an account. Live traffic is doubly asymmetric: spoof attacks may represent only $\pi_{\mathrm{spf}} = 0.05$ (`95%` genuine users), while accepting one fraudster costs `10×` a false rejection ($C_{\mathrm{miss}} = 1,\ C_{\mathrm{fa}} = 10$). Minimizing expected Bayes risk gives the **`ASVspoof 5` standalone minimum normalized detection cost (`minDCF`)**, governed by one effective cost ratio $\beta_{\mathrm{dcf}}$:

$$
\beta_{\mathrm{dcf}} = \frac{C_{\mathrm{miss}}(1 - \pi_{\mathrm{spf}})}{C_{\mathrm{fa}}\,\pi_{\mathrm{spf}}}, \qquad
\mathrm{minDCF} = \min_{\theta \in \mathbb{R}} \frac{\beta_{\mathrm{dcf}}\,P_{\mathrm{miss}}^{\mathrm{cm}}(\theta) + P_{\mathrm{fa}}^{\mathrm{cm}}(\theta)}{\min(\beta_{\mathrm{dcf}}, 1)}
\tag{28-5}
$$

Here, $C_{\mathrm{miss}}$ and $C_{\mathrm{fa}}$ denote miss and false-accept unit costs, $\pi_{\mathrm{spf}} \in (0, 1)$ is the spoof prior, $\beta_{\mathrm{dcf}}$ denotes the effective error-weight ratio, and the denominator $\min(\beta_{\mathrm{dcf}}, 1)$ normalizes against trivial "accept-all" or "reject-all" baselines (which always score `1.0`). A **10-second mental check** reveals a counterintuitive twist. Plugging `ASVspoof 5` defaults $C_{\mathrm{miss}} = 1,\ C_{\mathrm{fa}} = 10,\ \pi_{\mathrm{spf}} = 0.05$ yields $\beta_{\mathrm{dcf}} = \frac{1 \times 0.95}{10 \times 0.05} = \frac{0.95}{0.50} = \mathbf{1.90}$: even though a spoof breach costs `10×` more per event, genuine customers outnumber attackers `19`-to-`1`, so the optimal gate weights false rejection (`1.90`) nearly twice as heavily as false acceptance (`1.00`).

When a countermeasure (CM, Gate 1: human or fake?) sits in series with an automatic speaker verifier (ASV, Gate 2: owner or not?) as a **logical AND gate**, overall loss also depends on the downstream ASV's error rates. Aggregating tandem risk over target owners ($\pi_{\mathrm{tar}}$), non-target human impostors ($\pi_{\mathrm{non}}$), and spoofs ($\pi_{\mathrm{spf}}$) yields the **tandem minimum normalized cost (`min-tDCF`)**:

$$
\begin{aligned}
C_1 &= \pi_{\mathrm{tar}}\bigl(C_{\mathrm{miss}}^{\mathrm{cm}} - C_{\mathrm{miss}}^{\mathrm{asv}} P_{\mathrm{miss}}^{\mathrm{asv}}\bigr) - \pi_{\mathrm{non}} C_{\mathrm{fa}}^{\mathrm{asv}} P_{\mathrm{fa}}^{\mathrm{asv}}, \qquad
C_2 = C_{\mathrm{fa}}^{\mathrm{cm}}\,\pi_{\mathrm{spf}}\,P_{\mathrm{fa,spf}}^{\mathrm{asv}}, \\
\mathrm{min\text{-}tDCF}_{\mathrm{cm}} &= \min_{\theta \in \mathbb{R}}\frac{C_1\,P_{\mathrm{miss}}^{\mathrm{cm}}(\theta) + C_2\,P_{\mathrm{fa}}^{\mathrm{cm}}(\theta)}{\min(C_1, C_2)}
\end{aligned}
\tag{28-6}
$$

Here, $P_{\mathrm{miss}}^{\mathrm{asv}}$, $P_{\mathrm{fa}}^{\mathrm{asv}}$, and $P_{\mathrm{fa,spf}}^{\mathrm{asv}}$ denote the fixed downstream ASV's target miss rate, non-target false-accept rate, and spoof false-accept rate, while $C_1$ and $C_2$ represent effective CM miss and false-accept weights. Keeping the fixed ASV baseline term $C_0$ in both numerator and denominator produces an irreducible `ASV floor` $= C_0 / (C_0 + \min(C_1, C_2))$ (around `0.324` in standard settings), whereas `G37`'s CM-isolated normalization (`compute_min_tdcf`) maps a perfect CM to `0.000` and a trivial CM to `1.000`. Notice the minus sign in $C_1$: when the CM accidentally flags a non-target human impostor at Gate 1, it saves the downstream ASV from a false accept!

![Figure 28-4 (28-SVG-3): Two-gate min-tDCF tandem decision tree (left) and low-frequency latent Costa dirty-paper watermarking geometry (right)](../figures_en/svg/svg_ch16_tdcf_dirtypaper.svg)

*Figure 28-4 (28-SVG-3) left panel traces target, non-target, and spoof paths through the CM + ASV tandem gates and shows where the negative term in $C_1$ arises; right panel previews §28.2.3's dirty-paper host cancellation against unseen RVQ noise.*

Complementing thresholded costs, `ASVspoof 5` adopts a threshold-free audit of probabilistic honesty—the **Log-Likelihood Ratio Calibration Loss ($C_{\mathrm{llr}}$, in `bit`)**:

$$
C_{\mathrm{llr}} = \frac{1}{2\ln 2}\left(\frac{1}{N_+}\sum_{n:\,y_n=1}\ln\bigl(1 + e^{-\ell_n}\bigr) + \frac{1}{N_-}\sum_{n:\,y_n=0}\ln\bigl(1 + e^{+\ell_n}\bigr)\right)
\tag{28-7}
$$

Here, $\ell_n$ denotes the log-likelihood ratio for clip $n$ (positive favors genuine, negative favors spoof). When a model abstains identically ($\ell_n \equiv 0$), $\ln(1 + e^0) = \ln 2$, giving $C_{\mathrm{llr}}(0) = \mathbf{1.00\ \mathrm{bit}}$ exactly. Any model scoring $C_{\mathrm{llr}} > 1.00\ \mathrm{bit}$ is worse than predicting nothing—typically due to overconfident wrong calls.

Running `.venv/bin/python codes/kernels/g37_min_tdcf_mcadams_watermark.py` matches our 8-sample hand calculation to exact digits:

| `G37` Verification Regime | Input Distribution & Parameters | `EER` | `minDCF` ($\beta_{\mathrm{dcf}}=1.90$) | `min-tDCF` ($C_1=0.8925, C_2=0.150$) | Optimal Threshold & Measured $C_{\mathrm{llr}}$ |
|---|---|---:|---:|---:|---|
| **8-sample hand calculation** | Genuine `[4.0, 3.0, 1.0, -0.5]`; spoof `[0.5, -1.0, -2.0, -3.0]` | `25.0%` | **`0.250`** | **`0.250`** | Optimal threshold shifts from `0.0` to **`-0.5`** ($P_{\mathrm{miss}}=0.0, P_{\mathrm{fa}}=0.25$); fixed `0.0` gives `DCF_norm=0.725`, `tDCF_norm=1.738` (worse than no CM) |
| **`G37 run_demo()` baseline** | Seed `202637`; `200` genuine $\mathcal{N}(2.5, 1)$ + `200` spoof $\mathcal{N}(-2.0, 1)$ | **`1.0%`** | **`0.019`** | **`0.0595`** | Abstain baseline $C_{\mathrm{llr}}(0) = \mathbf{1.000\ \mathrm{bit}}$; measured $C_{\mathrm{llr}} = \mathbf{0.210\ \mathrm{bit}}$ |
| **1-genuine / 1-spoof contrast** | Moderate right `(+2, -2)` vs. overconfident wrong `(-2, +2)` | — | — | — | Moderate right scores **`0.183 bit`** (near `0`); overconfident wrong penalized to **`3.069 bit`** |

<a name="sec-28-2-2"></a>

### 28.2.2 Voiceprint Anonymization and McAdams Nonlinear Formant Pole-Angle Warping

Even `3 s` of raw speech carries far more than words: it embeds a unique biometric voiceprint, age and gender cues, accent markers, and room acoustics. **`HearSay`** (`arXiv:2601.03783`) exposes how omni-modal LLMs inadvertently leak sensitive speaker traits during dialogue, while **`VoicePrivacy 2026`** raises the bar to strong adversaries who fine-tune pretrained speech foundation models specifically to reverse an anonymizer.

Engineers must separate two privacy tools that act at completely different stages. Differential Privacy (DP-SGD) runs **during training**, clipping and noising gradients so weights do not memorize training clips, yet it leaves live runtime voiceprints untouched. Voice Anonymization runs **on the edge device before audio hits the cloud**, altering vocal-tract timbre directly to raise attacker speaker-verification EER while keeping ASR intelligibility and prosody intact.

For microsecond on-device sanitization, the canonical zero-training algorithm is **McAdams formant pole warping**. Picture blowing across an empty bottle: a longer body yields a deeper resonance, while a shorter neck shifts resonance higher. In human speech, vocal folds supply periodic excitation while the oral and pharyngeal cavities act as that resonant bottle. Linear Predictive Coding (LPC) models the vocal tract with an all-pole filter $1 / A(z)$ whose conjugate pole pairs $p_k = r_k e^{\pm\mathrm{j}\phi_k}$ inside the unit circle set each formant's bandwidth (radius $r_k < 1$, guaranteeing stability) and center frequency (angle $\phi_k = 2\pi f_k / f_s \in (0, \pi)$).

McAdams anonymization performs clean physical surgery. First, multiply each speech frame by the original analysis polynomial $A(e^{\mathrm{j}\omega})$ to strip the original vocal tract and recover the glottal residual. Second, keep every pole radius $r_k$ and real-axis pole fixed, warping only complex conjugate angles via $\phi'_k = \operatorname{sign}(\phi_k)\lvert\phi_k\rvert^\alpha$ in conjugate pairs so coefficients remain strictly real. Finally, divide by the warped polynomial $\tilde{A}(e^{\mathrm{j}\omega})$—fitting the same vocal folds with a non-uniformly reshaped resonant cavity:

$$
\phi'_k = \operatorname{sign}(\phi_k)\,\lvert\phi_k\rvert^{\alpha}, \qquad
\tilde{A}(z) = \prod_{k=1}^{P}\bigl(1 - r_k e^{\mathrm{j}\phi'_k} z^{-1}\bigr), \qquad
\hat{X}_\ell(e^{\mathrm{j}\omega}) = \frac{A(e^{\mathrm{j}\omega})}{\tilde{A}(e^{\mathrm{j}\omega})}\,X_\ell(e^{\mathrm{j}\omega})
\tag{28-8}
$$

Here, $X_\ell(e^{\mathrm{j}\omega})$ and $\hat{X}_\ell(e^{\mathrm{j}\omega})$ denote the original and anonymized short-time spectra of frame $\ell$, $A(z)$ and $\tilde{A}(z)$ represent the original and warped order-$P$ LPC polynomials, $r_k < 1$ are preserved pole radii, $\phi_k$ and $\phi'_k$ are original and warped pole angles in radians, and $\alpha > 0$ is the McAdams exponent. Real-time intelligibility utility can be tracked via a weighted envelope and active-frame mel cosine score:

$$
\mathrm{Utility}(\alpha) = \lambda_{\mathrm{env}}\,\rho_{\mathrm{env}}\bigl(\mathbf{x}, \hat{\mathbf{x}}_\alpha\bigr) + (1 - \lambda_{\mathrm{env}})\,\cos_{+}\!\bigl(\mathbf{e}_{\mathrm{mel}}(\mathbf{x}),\, \mathbf{e}_{\mathrm{mel}}(\hat{\mathbf{x}}_\alpha)\bigr)
\tag{28-9}
$$

Here, $\mathbf{x}$ and $\hat{\mathbf{x}}_\alpha$ denote original and anonymized waveforms at exponent $\alpha$, $\rho_{\mathrm{env}}$ is the Pearson correlation of temporal energy envelopes, $\cos_+$ is active-speech mel cosine similarity, and $\lambda_{\mathrm{env}} \in (0, 1)$ balances the two terms (typically `0.55`).

Equation `(28-8)` contains an elegant fixed-point pivot. Since $1^\alpha \equiv 1$ for every $\alpha$, angle $\phi = 1.0\ \mathrm{rad}$—corresponding at `16 kHz` to $f_{\mathrm{pivot}} = 16000 / (2\pi) \approx \mathbf{2,546.5\ \mathrm{Hz}}$—never moves. When $\alpha < 1$ (such as `0.80`), formants below `2,546 Hz` shift upward while formants above `2,546 Hz` compress downward toward the pivot. That **non-uniform spectral squeeze** breaks the constant ratios of simple pitch shifting, sharply dropping speaker-verification similarity while keeping vowel contrasts legible.

Verifying `mcadams_pole_warp()` inside `G37` on a stable `6`-th-order all-pole filter with radii `[0.92, 0.88, 0.85]` and positive angles `[0.45, 1.15, 2.05] rad` (`[1145.9, 2928.5, 5220.3] Hz` at `16 kHz`) yields:

| McAdams $\alpha$ | Warped Angles $\phi'_k$ (`rad`) | Warped Formants $f'_k$ (`Hz`, `16 kHz`) | Max Imag / Max Radius | Physical & Speaker-Identity Effect |
|---:|---|---|---:|---|
| **`0.80`** (typical anon) | `[0.5279, 1.1183, 1.7758]` | **`[1344.3, 2847.7, 4522.1]`** | `0.0` / `0.9200` (strictly stable real) | Low peak `1145.9 Hz` rises `+198.4 Hz`; upper peaks drop `-80.8 / -698.2 Hz` in classic bidirectional squeeze |
| **`1.00`** (exact identity) | `[0.4500, 1.1500, 2.0500]` | `[1145.9, 2928.5, 5220.3]` | `0.0` / `0.9200` | Exact identity filter with zero phase or magnitude distortion |
| **`1.15`** (deeper timbre) | `[0.3992, 1.1744, 2.2831]` | `[1016.6, 2990.5, 5813.8]` | `0.0` / `0.9200` | Low formant drops `-129.3 Hz`, upper rises `+593.5 Hz`, yielding a deeper vocal tract |

![Figure 28-5 (Fig. 163): McAdams z-plane non-uniform formant pole warping and ignorant vs. informed attacker privacy-utility Pareto frontier](../figures_en/fig163_ch17_mcadams_zplane_privacy_pareto.png)

*Figure 28-5 (Fig. 163) left panel tracks all unit-circle poles pivoting around `2,546 Hz` at fixed stable radii; right panel highlights the classic voice-privacy trap—static $\alpha$ scores `60.6%` EER against an ignorant attacker yet collapses to `6.8%` against an informed retrained attacker.*

> **Listen-as-You-Learn 28-A (Shared export gain `0.6867`; lower volume before listening)**: Compare clean English female speech [`ch17_authentic_ref.wav`](../codes/chapters/ch17/audio/ch17_authentic_ref.wav) against its McAdams-anonymized version [`ch17_mcadams_anonymized.wav`](../codes/chapters/ch17/audio/ch17_mcadams_anonymized.wav) ($\alpha = 0.78$). Notice that pacing and word intelligibility remain crisp, yet the speaker's vocal identity shifts noticeably, dropping voiceprint cosine similarity to `0.604`.

**Production McAdams deployment rule**: Never hard-code a single global $\alpha$ (such as fixed `0.80`). An informed adversary who learns your static parameter simply warps their own training set with $\alpha = 0.80$ and retrains an ASV model, collapsing verification EER from `60.6%` straight down to **`6.8%`**. Always **sample $\alpha \sim \mathcal{U}[0.76, 0.90]$ independently per session**, and for high-sensitivity regulated workloads, upgrade to a `VoicePrivacy`-style neural disentanglement resynthesizer separating content, pitch, and timbre.

<a name="sec-28-2-3"></a>

### 28.2.3 Active Localized Neural Watermarks, Codec-Washout Resilience, and `PeakNetFP`

Passive deepfake detection is inherently a cat-and-mouse race: every new zero-shot generator threatens to outpace older detectors in the wild. Leading model providers and global regulators therefore pair passive detection with a second pillar—**embedding imperceptible localized neural watermarks at generation time**.

![Figure 28-6 (PF-81): AudioSeal sample-level localized neural audio watermark generator and millisecond detector architecture (CC BY 4.0, from Roman et al., 2024, arXiv:2401.17264 Fig. 2)](../figures/papers/tier1/PF-81.png)

*Figure 28-6 (PF-81) illustrates **`AudioSeal`** (Roman et al., ICML 2024, `arXiv:2401.17264`, Fig. 2, CC BY 4.0), an end-to-end localized watermark generator and sample-level detector: even when only a brief synthetic phrase is spliced into human speech, the detector pinpoints the watermarked milliseconds roughly `100×` faster than sliding-window scans.*

Verify how localized millisecond watermarks behave under real low-bitrate lossy compression using two bundled shared-gain audio sets (`rb_add_04` and `rb_t10`):

| Bundled Real Watermark Audio | Duration / Shared Gain / RMS | Watermark Placement & Real Lossy Compression | Measured $z$-Score & Verdict |
|---|---|---|---|
| [`rb_add_04_01_local_ms_watermark_clean.ogg`](../assets/audio/real_bench/part2/rb_add_04_01_local_ms_watermark_clean.ogg) | `3.97 s` / `0.962913` / `-18.30 dBFS` | Spread-spectrum watermark confined to three `120 ms` spans (**`[0.60–0.72]`**, **`[1.80–1.92]`**, **`[2.90–3.02] s`**); rest untouched | In-window **`z = 35.98`** (high significance, transparent audio) |
| [`rb_add_04_02_local_ms_watermark_opus16k.ogg`](../assets/audio/real_bench/part2/rb_add_04_02_local_ms_watermark_opus16k.ogg) | `3.97 s` / `0.962913` / `-18.76 dBFS` | Same three `120 ms` spans encoded and decoded through real **`16 kbps Opus`** lossy compression | Holds **`z = 26.44`** post-Opus; millisecond spans survive intact |
| [`rb_t10_03_watermark_clean_orig.ogg`](../assets/audio/real_bench/part2/rb_t10_03_watermark_clean_orig.ogg) | `3.97 s` / `0.820353` / `-19.72 dBFS` | Unwatermarked Mandarin male baseline (`rb_t10` null reference) | Null background `z = 3.05` (below detection gate) |
| [`rb_t10_04_watermark_spread_embedded.ogg`](../assets/audio/real_bench/part2/rb_t10_04_watermark_spread_embedded.ogg) | `3.97 s` / `0.820353` / `-19.70 dBFS` | `-23.5 dB` psychoacoustic spread watermark across `2.1–4.1 kHz` speech band | Strong peak **`z = 56.15`**; virtually imperceptible |
| [`rb_t10_05_watermark_post_recompress.ogg`](../assets/audio/real_bench/part2/rb_t10_05_watermark_post_recompress.ogg) | `3.97 s` / `0.820353` / `-20.23 dBFS` | Real **`12 kbps Opus`** re-encoding and decoding before extraction | Retains **`z = 31.65`**, surviving standard telecom transcoding |

Surviving `12–16 kbps Opus`, however, does **not** guarantee survival against **unseen neural-codec re-encoding (EnCodec / DAC / Mimi)**. **`AudioMarkBench`** (`arXiv:2406.06979`) exposed the Achilles' heel of Generation-1 post-hoc waveform watermarks: passing watermarked speech through a neural codec unseen during watermark training lets RVQ codebooks regenerate high-frequency phase from nearest neighbors, **silently washing out** waveform watermarks. The audio still sounds clean, yet bit-error rate shoots to `50%–62%` and statistical proof vanishes.

Defeating neural-codec washout has driven active audio watermarking through three clear architectural generations:

**Generation 1 · High-band waveform spread-spectrum and exact binomial testing**: The embedder modulates $K$ keyed orthogonal high-band carriers, and the extractor counts matched bits $M$, judging significance via the **exact one-sided binomial $p$-value** under a fair-coin (`0.5`) null hypothesis:

$$
p_{\mathrm{val}}(M, K) = 2^{-K}\sum_{m=M}^{K}\binom{K}{m}, \qquad
z = \frac{M - K/2}{\sqrt{K/4}}
\tag{28-10}
$$

Here, $K$ denotes total watermark payload bits, $M$ is the count of recovered bits, $p_{\mathrm{val}}$ represents the exact one-sided binomial null $p$-value, and $z$ is the normal-approximation statistic. A `16`-bit exact recovery yields $p_{\mathrm{val}} = 2^{-16} \approx 1.5 \times 10^{-5}$ (decisive); losing just `6` bits to codec washout ($M = 10$) degrades $p_{\mathrm{val}}$ to `0.227`, destroying forensic admissibility.

**Generation 2 · Low-frequency latent Costa dirty-paper coding (`Latent-Mark`, `arXiv:2603.05310`)**: Because neural codecs rewrite high-band waveforms while faithfully carrying low-frequency semantic/perceptual latents to preserve intelligibility, Generation-2 watermarks move into the low-frequency latent manifold and apply **Dirty-Paper Coding**. Knowing the host latent $\mathbf{z}$ ("the dirt on the paper") ahead of time, the embedder uses a keyed orthonormal projection $\mathbf{P}$ ($\mathbf{P}\mathbf{P}^\top = \mathbf{I}_K$) to cancel the host's own projection $-\mathbf{P}^\top\mathbf{P}\mathbf{z}$ before writing bipolar bits $\tilde{\mathbf{b}} \in \{-1, +1\}^K$ at target margin $+\Delta$:

$$
\mathbf{z}_{\mathrm{wm}} = \mathbf{z} + \mathbf{P}^{\top}\!\bigl(\Delta\,\tilde{\mathbf{b}} - \mathbf{P}\mathbf{z}\bigr), \qquad
\hat{\mathbf{s}} = \mathbf{P}\hat{\mathbf{z}} = \Delta\,\tilde{\mathbf{b}} + \mathbf{P}\boldsymbol{\eta}_{\mathrm{codec}}, \qquad
\hat{b}_k = \mathbb{I}\!\left[\hat{s}_k \ge 0\right]
\tag{28-11}
$$

Here, $\mathbf{z}, \mathbf{z}_{\mathrm{wm}}, \hat{\mathbf{z}}$ denote original host, watermarked, and codec-received low-frequency latent vectors, $\Delta > 0$ is the decision margin, $\boldsymbol{\eta}_{\mathrm{codec}}$ represents unseen-codec quantization noise, and $\hat{\mathbf{s}}, \hat{b}_k$ denote blind-extracted projections and decoded bits. With host interference canceled at the encoder, the blind detector only fights modest codec noise $\mathbf{P}\boldsymbol{\eta}_{\mathrm{codec}}$.

Comparing live runs of **`G37`** (`embed_extract_watermark_ber`) and **`toy12_watermark_wash.py`** on real speech confirms the generational leap:

| Verified Module & Test Setup | Washout Channel & Payload | Embed `SNR` | Pre-Wash `BER` | Post-Wash `BER` | Resilience Verdict |
|---|---|---:|---:|---:|---|
| **`toy12` high-band spread-spectrum** (real Mandarin `hero_zh_cafe_clean_3200ms.wav`, gain `+0.2 dB`) | `4.2–7.5 kHz` 16-bit spread + `3.4 kHz` cutoff + 4-stage residual quant | `27.6 dB` | `0.0%` | **`56.2%`** (`--verify` built-in wave `62.5%`) | Washed out (chance level) |
| **`toy12` low-band latent dirty-paper** (same host, same 4-stage wash) | `0.3–2.4 kHz` orthogonal dirty-paper 16-bit blind decode | `27.1 dB` | `0.0%` | **`0.0%`** (`--verify` also `0.0%`) | Intact (`16/16` exact match) |
| **`G37` latent watermark kernel** (`512`-D latent, `16 bit`, `strength=0.3`, seed `202637`) | Zero-interference orthogonal spread + Gaussian latent channel noise | `10.11 dB` | `0.0%` (`0/16` err) | `noise_std=1.0` stays **`0.0%`**; `1.5` only `12.5%` (`run_demo`) | High significance under noise |

> **Case-08 · Bit-by-Bit Survival of a `16-bit` Payload Through Unseen `4-RVQ` Washout**
>
> Embedding the 16-bit payload **`10110010 11010101`** into [`ch17_authentic_ref.wav`](../codes/chapters/ch17/audio/ch17_authentic_ref.wav) (shared export gain `0.6867`; lower volume before listening) via Generation-1 waveform spread-spectrum versus Generation-2 low-frequency latent dirty-paper coding, then passing both through an unseen 4-layer RVQ resynthesizer yields:
>
> | Watermark Route & Audio Clip | Byte 0 (True `10110010`) | Byte 1 (True `11010101`) | Hits / `BER` | One-Sided Binomial $p$-Value & Verdict |
> |---|---|---|---:|---|
> | **Gen-1 waveform clean**<br>[`ch17_waveform_wm_clean.wav`](../codes/chapters/ch17/audio/ch17_waveform_wm_clean.wav) | `1 0 1 1 0 0 1 0` | `1 1 0 1 0 1 0 1` | `16 / 16` (`0.0%`) | $p = 1.5\times 10^{-5}$ (highly significant clean) |
> | **Gen-1 waveform post 4-RVQ**<br>[`ch17_waveform_wm_rvq_washed.wav`](../codes/chapters/ch17/audio/ch17_waveform_wm_rvq_washed.wav) | `1 1× 1 0× 0 1× 1 1×` (`4/8`) | `0× 1 0 0× 1× 1 0 0×` (`4/8`) | **`8 / 16` (`50.0%`)** | $p \approx \mathbf{0.598}$ (coin flip, silently washed out) |
> | **Gen-2 latent dirty-paper post 4-RVQ**<br>[`ch17_latent_wm_rvq_survived.wav`](../codes/chapters/ch17/audio/ch17_latent_wm_rvq_survived.wav) | `1 0 1 1 0 0 1 0` (`8/8`) | `1 1 0 1 0 1 0 1` (`8/8`) | **`16 / 16` (`0.0%`)** | $p = \mathbf{1.5\times 10^{-5}}$ (fully intact) |
>
> **Auditory takeaway**: Both 4-RVQ-re-encoded clips sound nearly identical to human ears, confirming that neural-codec washout is completely silent—production QA must anchor strictly on `BER` and exact binomial $p$-values. Run `.venv/bin/python scripts/omni_lab.py toy 12` to regenerate the full WAV comparison locally in 10 seconds.

![Figure 28-7 (Fig. 77): Generation-1 waveform watermark washout under neural RVQ versus Generation-2 latent dirty-paper and Generation-3 Redwing graph-Laplacian survival](../figures_en/fig77_ch16_watermark_codec_survival.png)

*Figure 28-7 (Fig. 77) contrasts watermark survival across three generations under unseen neural RVQ washout: Generation-1 collapses to random guessing, whereas Generation-2 latent dirty-paper and Generation-3 `Redwing` graph-clustered token coloring maintain strong detection.*

**Generation 3 · Graph-clustered discrete-token watermarking (`Redwing`, `arXiv:2609.33774`) and cross-codec augmentation (`arXiv:2611.04716`)**: Audio LLMs emitting discrete speech tokens cannot simply copy text-LLM random red/green token hashing. After vocoding and re-tokenization, a crisp `/s/` token frequently flips into an acoustically neighboring dull `/s/` token; random coloring puts half of all neighbors in opposite lists, collapsing $z$-scores below `1.0` within two codec passes. **`Redwing`** builds an empirical token-substitution affinity graph from real re-encoding and paints frequently swapping acoustic neighbors **in the same color cluster**. Even when **`82.9%`** of exact token IDs mutate under re-encoding, tokens stay inside their color cluster and detection holds **`z = 6.97`** (versus `0.65` for random hashing). Combined with cross-codec augmentation (`arXiv:2611.04716`) and **`C2PA 2.5`** cryptographic manifests, this forms today's strongest dual-layer provenance stack.

<details data-pdf-mode="open-compact"><summary>Advanced Math: Redwing Graph-Laplacian Fiedler Spectral Decay and Dirichlet Smoothness Energy</summary>

Let $\mathbf{A}$ denote the re-tokenization affinity matrix and $\mathbf{D}$ its degree matrix, forming the symmetric normalized graph Laplacian $\mathbf{L}_{\mathrm{sym}} = \mathbf{I}_V - \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}$ and lazy random-walk transition matrix $\mathbf{P}_{\mathrm{retok}} = (1 - \gamma)\mathbf{I}_V + \gamma \mathbf{D}^{-1}\mathbf{A}$. Over $r$ re-encoding rounds, each generalized eigenmode $\mathbf{v}_m = \mathbf{D}^{-1/2}\mathbf{u}_m$ decays geometrically with eigenvalue $\lambda_m$:

$$
\mathbf{P}_{\mathrm{retok}}^{\,r}\,\mathbf{v}_m = (1 - \gamma\lambda_m)^r\,\mathbf{v}_m, \qquad
\mathcal{E}_{\mathrm{Dir}}(\mathbf{g}) = \frac{\tilde{\mathbf{g}}^{\top}\mathbf{L}_{\mathrm{sym}}\tilde{\mathbf{g}}}{\lVert\tilde{\mathbf{g}}\rVert_2^2}, \qquad
\tilde{\mathbf{g}} = \mathbf{g} - \bar{g}\mathbf{1}
$$

Here, $\gamma \in (0, 1]$ denotes the walk step weight, $\mathbf{g}$ is the green-list indicator vector with mean $\bar{g}$, and $\mathcal{E}_{\mathrm{Dir}}(\mathbf{g})$ represents normalized Dirichlet smoothness energy. Partitioning the vocabulary by the sign of the smallest non-trivial Fiedler eigenvector ($\lambda_2$) minimizes $\mathcal{E}_{\mathrm{Dir}}(\mathbf{g})$ and maximizes green-list survival (in `codes/chapters/ch17/` `E16-10`, two-step retention reaches `91.9%` with Dirichlet energy `0.095`, versus `0.977` for random hashing).

</details>

Information theory explains why Generation-2 latent watermarks dominate Generation-1 waveform schemes by an order of magnitude. Modeling the neural codec as an attenuated additive interference channel with gain $\kappa \in [0, 1]$, the Shannon-Hartley theorem bounds watermark capacity:

$$
\mathrm{SNR}_{\mathrm{eff}} = \frac{\kappa^2 P_w}{P_{\mathrm{rvq}} + P_{\mathrm{voc}} + P_{\mathrm{host,res}}}, \qquad
C_{\mathrm{wm}} = B_{\mathrm{eff}}\log_2\!\bigl(1 + \mathrm{SNR}_{\mathrm{eff}}\bigr)\ (\mathrm{bps})
\tag{28-12}
$$

Here, $P_w$ denotes watermark transmit power, $P_{\mathrm{rvq}}$, $P_{\mathrm{voc}}$, and $P_{\mathrm{host,res}}$ denote RVQ quantization distortion, vocoder high-band regeneration noise, and residual host interference (driven toward zero by dirty-paper coding), $B_{\mathrm{eff}}$ is effective channel bandwidth (`Hz`), and $C_{\mathrm{wm}}$ denotes the capacity ceiling (`bps`). In `codes/chapters/ch17/` (`E16-11`), a high-band waveform channel (`2,000 Hz`, `-14 dB`) caps at **`113 bps`**, whereas a low-band dirty-paper latent channel (`1,200 Hz`, `+6 dB`) reaches **`2,780 bps`**—a **`24.7×`** capacity edge.

Complementing active watermarks ("is this AI-generated?"), copyright lookup and dataset decontamination rely on **passive neural audio fingerprinting** ("does this unmodified clip match a protected catalog?"). Classical Shazam constellation hashes index absolute time gaps $(f_i, f_j, t_j - t_i)$, which scale linearly under social-video `0.75×` slow-downs or `1.35×` pitch-preserving speed-ups—crashing retrieval hits to **`0%`**. **`PeakNetFP`** (ISMIR 2025, `arXiv:2506.21086`) hashes **logarithmic time-interval ratios** across any ordered triple of strong spectral peaks $t_i < t_j < t_k$, canceling time-stretch factor $s$ algebraically:

$$
\rho'_{ijk} = \ln\frac{t'_k - t'_i}{t'_j - t'_i} = \ln\frac{s(t_k - t_i)}{s(t_j - t_i)} = \rho_{ijk}
\tag{28-13}
$$

Here, $t_i < t_j < t_k$ denote original timestamps of three local spectral energy peaks, $s > 0$ is the pitch-preserving tempo scale factor, $t'_i, t'_j, t'_k$ are stretched timestamps, and $\rho_{ijk}$ denotes the strictly speed-invariant fingerprint feature. A **10-second mental check**: three peaks at `1.0 / 2.0 / 5.0 s` accelerated `1.35×` move to `1.35 / 2.70 / 6.75 s`, breaking every absolute delta—yet their log-ratio stays locked at $\ln(5.40 / 1.35) = \ln 4 \approx \mathbf{1.39}$. In `codes/chapters/ch17/` (`E16-12`), `PeakNetFP` holds **`100%`** Top-1 accuracy across `0.75×`, `1.00×`, and `1.35×`.

Copyright lookup and dataset decontamination frequently encounter foreground speech layered over background music accompaniment. The two bundled clips below from the same `rb_t10` shared-gain group (`export_gain = 0.820353`) let you audition a `+3 dB` vocal-plus-piano mixture against its sample-aligned isolated accompaniment stem to check how vocal masking and separation leakage affect passive fingerprint retrieval:

| Bundled Copyright Mixture & Stem Pair | Duration / Shared Gain / RMS | Acoustic Construction & Fingerprinting Takeaway | Source License |
|---|---|---|---|
| [`rb_t10_06_music_vocal_mixture.ogg`](../assets/audio/real_bench/part2/rb_t10_06_music_vocal_mixture.ogg) | `4.01 s` / `0.820353` / `-17.53 dBFS` | **Real female vocal + Bach piano mixture (`+3 dB`)**: foreground speech masks accompaniment spectral peaks during raw fingerprinting | LibriVox PDM 1.0 + Bach CC0 |
| [`rb_t10_07_music_vocal_isolated_stem.ogg`](../assets/audio/real_bench/part2/rb_t10_07_music_vocal_isolated_stem.ogg) | `4.01 s` / `0.820353` / `-21.33 dBFS` | **Sample-aligned isolated piano stem**: shared-gain ground truth for auditing residual vocal leakage and catalog-matching stability | Bach CC0 (Open Well-Tempered Clavier) |

<a name="sec-28-2-4"></a>

### 28.2.4 Hands-On Exploration in Interactive Workbench `Sim-13`

Expand the embedded offline math-kernel micro-simulator **Sim-13** (`?embed=1&lang=en`) below. Its calculations match our Python kernels numerically and include an Audio Pack v2 real-speech listening strip at the bottom (clean Mandarin baseline, `+5 dB` noisy cafe stress clip, and clean English baseline):

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim13_watermark_privacy.html?embed=1&amp;lang=en" data-sim-title="Sim-13 · 3-Gen Audio Watermark BER, McAdams Pole Warping &amp; 2026-12-25 Compliance Workbench">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-13 Math Kernel Workbench — 3-Gen Audio Watermark BER, McAdams Pole Warping, and Global Compliance
      <span class="sim-embed-sub">Interactive Tab 1 Watermark &amp; Wild AUC Stress, Tab 2 Real-Time McAdams Pole Warping, Tab 3 Global Compliance Auditor, and 3 Counterexample Triggers</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/sim13_watermark_privacy.html?lang=en" target="_blank" rel="noopener">Open in New Tab</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **3-Step Guided Lab Script (Aligned with `sim13_watermark_privacy.html` English Controls)**
>
> 1. **Reproduce RVQ washout and the wild AUC cliff in `TAB 1 · WATERMARK & WILD AUC`**: Click **`Counterexample A: Unseen RVQ Washout + 48% Wild AUC Collapse`**, or select **`Unseen RVQ Re-Encode`**, drag **`Watermark Payload Length K (bits)`** to `32 bits`, and set **`Deepfake-Eval-2024 In-the-Wild Domain Shift`** to `100%`. Watch `Gen-1 Spread-Spec` BER climb to `37.5%` (losing significance) and passive wild AUC fall `48%` from `0.960` to `0.499`, while `Gen-3 Latent WM` maintains a tiny $p$-value.
> 2. **Warp formant poles and test informed attacks in `TAB 2 · VOICE PRIVACY`**: Click **`Counterexample B: Static alpha=0.80 Broken by Informed Attacker`**, or use the **`McAdams Warping Coefficient alpha`** presets (`0.65 / 0.80 (E16-13) / 1.00 (Id) / 1.15`) and **`First Formant Base Frequency f1`** slider (`800 Hz → 1008.0 Hz`), then check **`Simulate static fixed alpha exposed to an informed attacker`** to observe the ASV retraining bypass risk.
> 3. **Test repeal of California's `1M` MAU cap in `TAB 3 · 2026-12-25 COMPLIANCE`**: Click **`Counterexample C: 50k MAU Startup Hits CA SB 1000 (No 1M Cap)`** or **`Preset 1: 50k MAU Voice Startup (Triggers CA SB 1000)`**. Toggle **`Rule Date:`** between `2026-12-07 (Legacy SB 942 1M MAU threshold)` and `2026-12-25`, then enable **`Embeds C2PA manifest`**, **`Embeds codec-resilient watermark`**, and **`Uses SynthID.com public portal`** while upgrading **`C2PA Ver:`** to `2.5` to watch the verdict flip from `NON_COMPLIANT` to `COMPLIANT`.

---

<a name="sec-28-3"></a>

## 28.3 Seven Global Audio AI Statutes and the Five-Step Engineering Compliance Checklist

Even airtight technical defenses cannot rescue a product that breaches statutory requirements in its target market, risking forced takedowns, steep statutory damages, or market bans. Grounded strictly in our repository's single compliance ledger (`HB-06 §3.4`, `reports/snapshots/2026-12.json`, and the `Sim-13` engine, cut-off `2026-12-25`), this section maps seven flagship global audio AI statutes into a concrete five-step engineering checklist and automated CI gate. Note that this is an engineering architecture reference rather than formal legal advice; pending bills are marked transparently and never enforced as enacted blockers.

<a name="sec-28-3-1"></a>

### 28.3.1 Seven Global Audio AI Statutes (`REG-01` – `REG-07`)

![Figure 28-8 (28-SVG-4): Three-generation codec-resilient watermark evolution, McAdams pole warping, and cross-jurisdictional compliance mapping](../figures_en/svg/svg_ch16_watermark_generations.svg)

*Figure 28-8 (28-SVG-4) connects three-generation watermarking and voiceprint anonymization directly to global statutory obligations—pairing codec-resilient latent watermarks and `C2PA 2.5` for dual disclosure and public verification, and per-session anonymization for biometric privacy.*

The table below summarizes all seven global audio AI statutes verified as of `2026-12-25` (strictly 6 columns, synchronized with the live dashboard at `ecosystem.html#tab-license`):

| ID | Jurisdiction | Statute & Clauses | Status & Exact Dates | Core Audio AI Obligation | Engineering Action |
|:-:|---|---|---|---|---|
| **`REG-01`** | EU | `EU AI Act` (Art. 5 & 50) | **In force** (Art. 5 `2025-02-02`; guidance `2026-07-20`; Art. 50 `2026-08-02`; grace ends `2026-12-02`) | Art. 5 bans workplace/school emotion AI; Art. 50(1) mandates AI disclosure; Art. 50(2) mandates machine-readable provenance | Disable workplace/school emotion inference; open with AI notice; ship `C2PA 2.5` + latent watermark |
| **`REG-02`** | China | `GB 45438-2025` | **In force** (effective `2025-09-01`) | Synthetic audio/video requires parallel explicit user notice and implicit metadata resilient to transcoding | Write explicit prompts and standard implicit metadata; stress-test CDN transcode survival |
| **`REG-03`** | US Federal | `FCC TCPA` | **In force** (AI ruling `2024-02-08`; revocation rule `2025-04-11`) | AI outbound calls require prior express consent (`$500–$1,500`/call damages) and revocation by any reasonable method | Verify consent per outbound call; enforce a `10`-business-day opt-out stop-call loop |
| **`REG-04`** | California | **`CA SB 1000`** (amending `SB 942 / AB 853`) & `AB 2602` | **Signed / in force** (AB 2602 `2025-01-01`; SB 942 / AB 853 `2026-08-02`; **SB 1000 signed `2026-09-30` repealing `1M` MAU cap**) | **Repeals `1M` MAU exemption**: providers of any size must offer a free public detector + latent disclosure; AB 2602 restricts unlicensed voice-replica contracts | Expose free public detection portal (e.g., `SynthID.com`-class) + latent watermark at all scales; enforce written cloning consent |
| **`REG-05`** | Illinois | `IL BIPA` (`740 ILCS 14 §15`, `SB 2979` amend.) | **In force** (original `2008`; SB 2979 `2024-08-02`) | Voiceprints are protected biometrics requiring written retention schedule and release; SB 2979 sets per-person single recovery | Avoid storing voiceprints unless essential; require written release & purge schedule, or anonymize on-device |
| **`REG-06`** | Tennessee | `TN ELVIS Act` | **In force** (effective `2024-07-01`) | Adds voice and AI replicas to right of publicity; penalizes unauthorized commercial cloning and dedicated cloning tools | Gate zero-shot cloning with written authorization and voice whitelists; ban unauthenticated cloning |
| **`REG-07`** | US Federal | `NO FAKES Act` (S.4591/H.R.8915) | **Pending bill** (passed Senate Judiciary `2026-06-18`; awaiting floor action as of `2026-12-25`) | Proposes federal digital voice replica right and DMCA-style notice-and-takedown; advisory only until enacted | Pre-wire rights checks, voice blocklists, and rapid takedown ticket APIs while tracking passage |

Two technical standards anchor compliance execution across these statutes: **`C2PA 2.5`** (published `2026-10`), which builds on `C2PA 2.2` soft-binding lookup APIs (recovering cloud manifests via audio fingerprints even after headers are stripped) and `C2PA 2.3` native OGG Vorbis manifest embedding; and public free detection portals modeled on **`SynthID.com`**, serving as an industry reference for `CA SB 1000` public-detector compliance.

<a name="sec-28-3-2"></a>

### 28.3.2 Four-Gate Release Boolean AND Rule and Five-Step Engineering Checklist

To prevent statutory rules from gathering dust in legal folders, compile stable legal obligations into a single **four-gate release boolean AND check** inside CI/CD (any `0` blocks deployment automatically):

$$
\mathcal{G}_{\mathrm{ship}} = G_{\mathrm{ban}} \wedge G_{\mathrm{prov}} \wedge G_{\mathrm{consent}} \wedge G_{\mathrm{guard}}
\tag{28-14}
$$

Here, $\mathcal{G}_{\mathrm{ship}} \in \{0, 1\}$ denotes the overall release gate formed by logical AND ($\wedge$) over four checks: $G_{\mathrm{ban}}$ (hard-disabling EU workplace/education emotion inference), $G_{\mathrm{prov}}$ (codec-resilient latent watermark + `C2PA 2.5` / `GB 45438-2025` + opening AI disclosure + free public detector), $G_{\mathrm{consent}}$ (TCPA consent and `10`-business-day opt-out + BIPA written release + ELVIS voice whitelist), and $G_{\mathrm{guard}}$ (Chapter 27's `L1–L4` guardrails plus wild calibration).

Centered on Eq. `(28-14)`, engineering teams can execute this **five-step compliance checklist** from design through canary rollout:

1. **Step 1 · Dual-layer implicit & explicit provenance (`C2PA 2.5` + neural watermark + free public detector)**: Enable Generation-2/3 codec-resilient latent or `Redwing` watermarks by default on all synthetic and edited audio alongside `C2PA 2.5` manifests, and add `GB 45438-2025` implicit metadata for Mainland China traffic. Because California `SB 1000` repealed the `1M` MAU exemption, expose a free public detector (following `SynthID.com`) at any user scale and stress-test CDN transcoding so neither watermarks nor soft-binding lookups break.
2. **Step 2 · Explicit disclosure and hard-coded ban switches (AI notice + prohibited scenes)**: Play a clear opening AI-identity disclosure on full-duplex and interactive voice agents (meeting `EU AI Act Art. 50(1)` and China's explicit notice rule), and hard-disable emotion and psychological-state inference at the gateway layer for EU workplace and education deployments.
3. **Step 3 · Consent and revocation loop (prior consent + `10`-day stop-call + takedown API)**: Bind every outbound AI call to an auditable prior-express-consent record (`FCC TCPA`). Whenever retaining voiceprints for MCP authentication in sensitive jurisdictions like Illinois is unavoidable, secure `IL BIPA` written notice, retention/destruction schedules, and written releases upfront. Build a multi-channel (voice, SMS, web) opt-out parser enforcing full stop-call within `10` business days, and pre-build DMCA-style rapid takedown ticket endpoints for `NO FAKES Act` readiness.
4. **Step 4 · Voiceprint anonymization and cloning whitelists (McAdams + three-key lock)**: For plain transcription and general Q&A, apply per-session randomized-$\alpha$ McAdams or neural-disentanglement anonymization at the edge gateway and avoid persisting raw voiceprints. Lock commercial voice cloning behind three gates—written rights-holder authorization, live read-back verification, and an explicit voice whitelist (`TN ELVIS Act` and `CA AB 2602`)—banning open unauthenticated voice cloning.
5. **Step 5 · Periodic red-teaming and drift audits**: Every quarter or upon any backbone or codec upgrade, run Chapter 27's `JALMBench / AudioSafetyBench / AudioTrust` suite together with `CodecFake+` fixed-threshold calibration, `toy12` watermark survival checks, and the `Workshop 4` automated gate, archiving tamper-evident release compliance reports.

![Figure 28-9 (Fig. 135): Post-hoc waveform washout under neural codecs versus latent and token-native watermark survival mapped to seven global regulations](../figures_en/fig135_concept_latent_watermark_compliance.png)

*Figure 28-9 (Fig. 135) aligns codec-resilient watermarking directly with global statutory duties: under neural-codec washout and `CA SB 1000`'s all-scale public-detector mandate, only an integrated stack of codec-resilient watermarking, `C2PA 2.5`, and free public verification clears automated release gates.*

Finally, use this **three-tier plain-text open-source commercial license audit table** (full `L01–L29` four-layer audit ledger in [`HB-06 §3.3`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3-3)) to prevent license contagion at training and integration time:

| License Tier Tag | Core Audit Criteria (Four-Layer Check: Code / Weights / Data / Dependencies) | Examples and Required Action |
|---|---|---|
| **`[Commercial Green]`** | Code and weights under `MIT / Apache-2.0 / BSD-3-Clause`, training data free of NC or copyleft shards, voices owned or licensed in writing | `AudioSeal` (MIT), `WavMark` (MIT), `Emilia-YODAS` (CC BY 3.0); retain standard attribution notices and ship |
| **`[Conditional Yellow]`** | Includes `CC BY-SA 4.0` share-alike terms (e.g., `AISHELL-4 / 5`) or revenue/MAU caps (e.g., `MiniMax-Music3` `< $20M` annual revenue) | Legal review of share-alike boundaries or revenue caps before launch; isolate modules or secure commercial license |
| **`[Non-Commercial Red]`** | (1) Permissive code paired with `CC BY-NC*` or `CPML` weights; (2) `GPL-3.0 / AGPL-3.0` linked into closed products; (3) unlicensed third-party voice cloning or training on anti-distillation API outputs | `ASVspoof 5` academic NC corpus, original `Emilia` NC shards; block automatically at build time and swap clean data |

---

<a name="sec-28-4"></a>

## 28.4 Chapter Failure Boundaries, Workshop 4 Offline Gate, and Exercises

<a name="sec-28-4-1"></a>

### 28.4.1 Falsifiable Failure Boundaries for Anti-Spoofing, Watermarks, Anonymization, and Compliance

| Defense or Algorithm Module | One-Sentence Falsifiable Failure Boundary | Engineering Replacement or Mitigation |
|---|---|---|
| **Utterance pooling & floating EER** | Editing `0.4 s` in `10 s` gets drowned by `96%` genuine frames; wild transcoding cuts AUC `48%` and shifts fixed `Seg-F1` to `0%` | Upgrade to `CodecFake+` + `SAL` frame localization, locked thresholds with Platt calibration, and Schmitt hysteresis FSM |
| **Symmetric EER for high-risk gates** | At `5%` spoof prior and `10:1` penalty, the symmetric EER point yields `tDCF_norm = 1.74` (worse than turning off the CM) | Set asymmetric business thresholds strictly via Eqs. `(28-5)`–`(28-6)` using $\beta_{\mathrm{dcf}} = 1.90$ and `min-tDCF` |
| **Gen-1 waveform & random token hash** | Unseen neural RVQ pushes high-band BER to `50%–62.5%` and drops random red/green token `z < 1` silently | Upgrade to Gen-2 low-band latent dirty-paper or Gen-3 `Redwing` graph-clustered watermarks + `C2PA 2.5` soft binding |
| **Absolute time-delta audio hashes** | Social-video `0.75×` or `1.35×` pitch-preserving tempo edits collapse classic time-delta fingerprint hits to `0%` | Use `PeakNetFP` triple-peak log-ratio invariants; pair with dense music foundation embeddings at extreme low SNR |
| **Static global McAdams $\alpha$** | An informed attacker retraining ASV on the same static $\alpha$ slashes verification EER from `60.6%` to `6.8%` | Sample $\alpha \sim \mathcal{U}[0.76, 0.90]$ independently per session; upgrade high-risk workloads to neural disentanglement |
| **Legacy 1M MAU & single header tag** | `CA SB 1000` (`2026-09-30`) repealed the `1M` MAU cap, and CDN transcoding easily strips bare container headers | Deploy latent watermark + `C2PA 2.5` + free public detector at all scales, gated in CI by Eq. `(28-14)` |

> **End-to-End Offline Release Gate (`Workshop 4`)**: Run the command below on CPU without a GPU to validate streaming RTF, VRAM budgets, RVQ watermark survival, partial forgery localization, McAdams privacy-utility trade-offs, and compliance checks in one pass:
>
> ```bash
> .venv/bin/python workshops/04_streaming_edge_and_safety/src/run_edge_gate.py --mode cpu-offline
> ```

> **Vol.4 Closing Handoff → Vol.5 Chapter 29**: This closes *Vol.4 · Multimodal Pretraining, Supervised Fine-Tuning, Online Reinforcement Learning, and Audio Safety*. Starting from Chapter 23's dual-track data curation and multimodal pretraining, we walked through Chapter 24's SFT and offline preference tuning plus Chapters 25–26's critic-free online RL across four domains. Chapters 27–28 then completed the safety stack, covering real-time Thinker guardrails, millisecond partial forgery localization, three-generation watermarks, voiceprint anonymization, and seven global statutes. *Vol.5 · Audio Corpora, Evaluation Benchmarks, and Cross-Model Hard-Case Diagnostics* begins in Chapter 29 with the full open-corpus landscape, evaluation pitfalls, and real cross-model failure dissections.

<a name="sec-28-4-2"></a>

### 28.4.2 Core Chapter Exercises (`E28-01` – `E28-08` and `CAP-28`)

> Below are the 8 core chapter exercises and 1 system-design capstone prompt. Step-by-step solutions and non-circular assertions live separately in the standalone exercise workbook, zero-GPU kernel [`codes/kernels/g37_min_tdcf_mcadams_watermark.py`](../codes/kernels/g37_min_tdcf_mcadams_watermark.py), and micro-toy [`codes/toys/toy12_watermark_wash.py`](../codes/toys/toy12_watermark_wash.py).

<div id="q-e28-01"></div>

1. **`E28-01` (Utterance Dilution and Wild Generalization Diagnosis)**: Explain why a `0.4 s` keyword edit inside a `10 s` recording defeats global-pooling anti-spoofing models, and contrast `SAL` intra-segment consistency with earlier boundary detectors (`BAM / LOCO`) under smooth speech editing.

<div id="q-e28-02"></div>

2. **`E28-02` (Interval IoU, Hysteresis FSM, and Cross-Domain Platt Calibration)**: For ground-truth tampered span `[0.40, 0.60] s`, suppose a single threshold splits output into `[0.40, 0.48] s` and `[0.52, 0.60] s`. Use Eq. `(28-1)` to compute each fragment's IoU and prove why `Seg-F1@0.5` drops to zero. Then trace frame probabilities `[0.12, 0.56, 0.85, 0.44, 0.88, 0.15]` through the Eq. `(28-2)` hysteresis FSM (`0.65 / 0.38 / L>=3`).

<div id="q-e28-03"></div>

3. **`E28-03` (`minDCF / min-tDCF` and $C_{\mathrm{llr}}$ Verification)**: Compute $\beta_{\mathrm{dcf}}$ via Eq. `(28-5)` for $C_{\mathrm{miss}} = 1, C_{\mathrm{fa}} = 10, \pi_{\mathrm{spf}} = 0.05$. On the 8-sample set (genuine `[4.0, 3.0, 1.0, -0.5]`, spoof `[0.5, -1.0, -2.0, -3.0]`), compare normalized `DCF` at thresholds `0.0` vs. `-0.5`, and prove from Eq. `(28-7)` that all-zero abstention yields $C_{\mathrm{llr}}(0) = 1.00\ \mathrm{bit}$. (Verify via `g37_min_tdcf_mcadams_watermark.py::compute_min_tdcf, compute_cllr`.)

<div id="q-e28-04"></div>

4. **`E28-04` (McAdams Conjugate Pole Warping and Informed Attack Bypass)**: At `16 kHz`, warp formant $f_1 = 800\ \mathrm{Hz}$ ($\phi_1 = \pi / 10 \approx 0.3142\ \mathrm{rad}$) under $\alpha = 0.80$ and $\alpha = 1.00$ using Eq. `(28-8)`. Explain why radii must stay $r_k < 1$ and poles must remain conjugate pairs, and use `Sim-13` Tab 2 to show why static global $\alpha$ fails production security. (Verify via `g37_min_tdcf_mcadams_watermark.py::mcadams_pole_warp`.)

<div id="q-e28-05"></div>

5. **`E28-05` (Three-Generation Binomial Testing and `toy12` Verification)**: For a `K = 16`-bit watermark, evaluate Eq. `(28-10)` at exact recovery (`M = 16`) and `8` bit errors (`M = 8`). Run `.venv/bin/python codes/toys/toy12_watermark_wash.py --verify` and the main script, recording `SNR` and `BER` before and after 4-stage residual quantization for high-band spread-spectrum vs. low-band latent dirty-paper coding. (Verify via `toy12_watermark_wash.py`.)

<div id="q-e28-06"></div>

6. **`E28-06` (Zero-Interference Dirty-Paper Check and Shannon Capacity)**: In Eq. `(28-11)`, if host projection along a keyed unit direction is `+0.71`, target bit is `+1`, and margin $\Delta = 0.50$, compute the embedding adjustment and check the decoded bit sign after `-0.10` codec noise. Then use Eq. `(28-12)` to compute the Shannon capacity ratio of a low-band latent channel (`1,200 Hz`, `+6 dB`) over a high-band waveform channel (`2,000 Hz`, `-14 dB`). (Verify via `g37_min_tdcf_mcadams_watermark.py::embed_extract_watermark_ber`.)

<div id="q-e28-07"></div>

7. **`E28-07` (`PeakNetFP` Speed-Invariant Triple-Peak Check)**: A protected track has three spectral energy peaks at `1.2 / 2.4 / 6.0 s`, and a short-video edit speeds it up `1.35×` with pitch preserved. Use Eq. `(28-13)` to compare absolute time gaps versus log-ratio $\rho_{ijk}$ before and after acceleration, confirming exact speed invariance.

<div id="q-e28-08"></div>

8. **`E28-08` (Seven-Statute Audit and `CA SB 1000` Threshold)**: Simulate two global products in `Sim-13` Tab 3—Product A (`50k` MAU podcast generator using only `C2PA 2.1`, no latent watermark, no public detector) and Product B (workplace meeting transcriber running live emotion scoring and storing voiceprints without BIPA release). Map every violation to `REG-01`–`REG-07` and Eq. `(28-14)` and draft a five-step remediation plan.

<div id="cap-28"></div>

- **System-Design Capstone `CAP-28` (Cross-Regional Provenance, Anti-Spoofing, and Compliance Architecture for a Voice Cloning & Podcast Platform)**: An `80,000`-MAU voice platform plans to launch custom-voice podcast generation alongside support-call authorization verification across the US (California, Illinois, Tennessee), the EU, and Mainland China. Design a production architecture integrating: (1) a partial-forgery verification pipeline (`CodecFake+`, `SAL`, cross-domain Platt calibration, hysteresis FSM, and `min-tDCF` tandem thresholding); (2) dual-layer washout-resilient provenance (latent dirty-paper or `Redwing` watermark + `C2PA 2.5` soft binding + `GB 45438-2025` metadata + free public detector); (3) anonymization, written voice-cloning whitelists, and emotion-ban switches satisfying `REG-04 CA SB 1000`, `REG-05 IL BIPA SB 2979`, `REG-06 TN ELVIS Act`, and `REG-01 EU AI Act`; and (4) automated CI/CD gating via $\mathcal{G}_{\mathrm{ship}}$ with concrete pass/block thresholds.

---

## Further Reading and Primary References

1. **Deepfake Detection, Wild Generalization, and Partial Localization**: Jung, J. et al. (2022), *AASIST* (`arXiv:2110.01200`); Zhang, L. et al. (2021, 2022), *PartialSpoof* (`arXiv:2104.02518`, `arXiv:2204.05177`); Wang, X. et al. (2024, 2026), *ASVspoof 5* (`arXiv:2408.08739`, `arXiv:2601.03944`); *CodecFake+* (`arXiv:2501.08238`); *Deepfake-Eval-2024* (`arXiv:2503.02857`); *SAL: Segment-Aware Learning for Speech Deepfake Localization* (`arXiv:2601.21925`).
2. **Three-Generation Audio Watermarks, Codec Resilience, and Speed-Invariant Fingerprints**: Roman, R. S. et al. (2024), *AudioSeal: Proactive Detection of Voice Cloning with Localized Watermarking* (`arXiv:2401.17264`); Liu, H. et al. (2024), *AudioMarkBench* (`arXiv:2406.06979`); *PeakNetFP* (ISMIR 2025, `arXiv:2506.21086`); *Latent-Mark* (`arXiv:2603.05310`); *Redwing* (`arXiv:2609.33774`); *Cross-Codec Robustness in Speech Watermarking* (`arXiv:2611.04716`).
3. **Voiceprint Anonymization and Global Compliance Baselines**: Patino, J. et al. (2021), *Speaker Anonymisation Using the McAdams Coefficient*; *HearSay Benchmark* (`arXiv:2601.03783`); VoicePrivacy Challenge 2024 & 2026; `C2PA 2.5` Specification & Google `SynthID.com`; live seven-statute tracking is archived in [`ecosystem.html#tab-license`](../site_en/ecosystem.html#tab-license) and [`HB-06 §3.4`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3-4).
