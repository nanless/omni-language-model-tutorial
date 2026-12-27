# Workbook: Chapter 16: Audio Safety, Forgery Localization, Watermarking & Privacy

🌐 [简体中文](../exercises/ex16_safety-watermarking-privacy.md) ｜ **English**

> This companion workbook collects all **14** zero-GPU exercises and progressive solutions (`E16-01–E16-14`) for [Chapter 16: Audio Safety, Forgery Localization, Watermarking & Privacy](../chapters_en/16_safety-watermarking-privacy.md) in Volume III alongside the main monograph.
>
> - **Back to chapter**: [Chapter 16: Audio Safety, Forgery Localization, Watermarking & Privacy](../chapters_en/16_safety-watermarking-privacy.md)
> - **Check student stubs**: `.venv/bin/python scripts/omni_lab.py check ch16`
> - **List chapter runners**: `.venv/bin/python scripts/omni_lab.py run ch16 --list`

---

### 16.6.2 14 Zero-GPU Exercises (4 Core Main-Text Exercises + 10 Extended Exercises)

All 14 deterministic exercises run on CPU via [`chapter17_experiments.py`](../codes/chapters/ch17/chapter17_experiments.py) in `< 0.5 s`:

```bash
.venv/bin/python -m codes.chapters.ch17.chapter17_experiments
.venv/bin/python -m codes.chapters.ch17.examples.generate_ch17_audio --check
```

Recommended four-tier study ladder (4 core exercises in main text, remaining 10 full-anchor extended exercises folded below):

| Difficulty Tier | Exercise IDs | Core Skill Target |
|---|---|---|
| **Tier 1: Warm-up** | [E16-01](#e16-01), [E16-05](#e16-05), [E16-14](#e16-14) | Logistic jailbreak & `CADV`, 50-frame TFL hand calc, 2026-12-25 compliance gate |
| **Tier 2: Core Checks** | [E16-03](#e16-03), [E16-04](#e16-04), [E16-07](#e16-07), [E16-12](#e16-12) | `AudioGuard` dual guardrail, `min-tDCF` weights, binomial $p$-value, stretch-invariant AFP |
| **Tier 3: Zero-GPU Attack/Defense** | [E16-02](#e16-02), [E16-06](#e16-06), [E16-08](#e16-08), [E16-09](#e16-09), [E16-13](#e16-13) | Masked PGD defense, cross-domain TFL & FSM, RVQ washout vs. latent WM, McAdams sweep |
| **Tier 4: ★ Graph & Info Theory** | [E16-10](#e16-10), [E16-11](#e16-11) | Redwing graph-Laplacian spectral decay, Shannon re-encoding capacity & Platt calibration |

#### 4 Core Required Exercises (`E16-04 / E16-06 / E16-09 / E16-14`)

<a id="e16-04"></a>

#### E16-04: `[Core · Derivation & Lab]` Utterance Anti-Spoofing EER & ASVspoof `min-tDCF`

**Problem**: (1) **Pencil & paper**: With default priors $P_{\mathrm{spoof}}=0.05$, target share $\pi_{\mathrm{tar}}=0.99$ ($P_{\mathrm{tar}}=0.9405, P_{\mathrm{non}}=0.0095$), costs $C_{\mathrm{miss}}=1.0, C_{\mathrm{fa}}=C_{\mathrm{fa,spoof}}=10.0$, and downstream ASV error rates `0.05 / 0.01 / 0.20`, compute $C_0, C_1, C_2$, the normalization denominator, and the ideal ASV floor via Eq. `(16-4)`. (2) **Zero-GPU lab**: Run `E16-04` (300 real + 300 codec spoofs, seed `1604`) comparing legacy CM, `CodecFake+`-hardened CM, and an ideal CM on EER and `min-tDCF`.

<details><summary>Reference Solution</summary>

1. Hand calculation: $C_0 = \mathbf{0.047975}$, $C_1 = \mathbf{0.892525}$ (`0.89252` rounded to 5 decimals in script), $C_2 = \mathbf{0.10000}$, denominator $C_0+\min(C_1,C_2)=\mathbf{0.147975}$, and $\mathrm{ASV\ floor} = 0.047975/0.147975 = \mathbf{0.32421}$.
2. Zero-GPU check: Legacy CM gives EER **`21.333%`**, `min-tDCF = 0.7990`; `CodecFake+` hardening drops EER to **`0.667%`** and `min-tDCF` to **`0.3332`**, nearly touching the ASV floor.
3. Common pitfall: Never flip the minus sign in $C_1$ to plus, or omit $C_0$ from the denominator.

</details>

<a id="e16-06"></a>

#### E16-06: `[Lab · Zero-GPU]` Cross-Domain TFL Collapse, Deepfake-Eval-2024 Wild Drop & Hysteresis FSM Recovery

**Problem**: Grounded in **`Deepfake-Eval-2024`** (`arXiv:2503.02857`, **`48%`** average in-the-wild AUC drop) and California **`SB 1000`**'s zero-MAU-exemption rule: (1) **Hand trace**: On 11-frame posteriors $p_t = [0.10, 0.15, 0.55, 0.12, 0.72, 0.48, 0.68, 0.42, 0.75, 0.15, 0.10]$, compare fragment counts from single threshold `0.50` vs. Eq. `(16-6)` hysteresis FSM ($\tau_{\mathrm{high}}=0.65, \tau_{\mathrm{low}}=0.38, L_{\min}=2$). (2) **Zero-GPU lab**: Run `E16-06` (seed `1602`, $\tau_{\mathrm{high}}=0.65, \tau_{\mathrm{low}}=0.35, L_{\min}=3$) to record in-domain, stale cross-domain, and `SAL + FSM` metrics, and explain why active provenance (satisfying `CA SB 1000`) must pair with passive localization when wild AUC falls nearly by half.

<details><summary>Reference Solution</summary>

1. 11-frame trace: Single threshold `0.50` outputs `[0,0,1,0,1,0,1,0,1,0,0]` (**`4`** fragments); hysteresis FSM drops index 2, bridges `0.48/0.42`, and outputs `[0,0,0,0,1,1,1,1,1,0,0]` (**`1`** clean span).
2. Script check: In-domain frame EER `2.02%`, Seg-F1 `0.8286`; stale cross-domain threshold raises ranking EER only to **`3.36%`** yet collapses Frame-IoU to **`0.1171`** and Seg-F1 to **`0.0`**; `SAL + FSM` restores Frame-IoU **`0.9874`**, Seg-F1 **`0.9750`**, and boundary MAE **`4.69 ms`**.
3. Engineering takeaway: Because passive detectors can drop nearly half their AUC in the wild (`Deepfake-Eval-2024`), platforms serving California at any MAU scale (`CA SB 1000`) cannot rely on passive detectors alone as public verification tools—they must embed latent watermarks and `C2PA 2.5` upfront.

</details>

<a id="e16-09"></a>

#### E16-09: `[Lab · Zero-GPU]` Codec-Latent Dirty-Paper Watermark Survival Across Unseen RVQ

**Problem**: Run `E16-09`: embed 16 bits in low-frequency invariant DCT latent space via Eq. `(16-8)` ($\Delta=1.20$, key `1609`), pass through an **unseen** 4-layer RVQ (32 centroids, seed `1699`), and add `20 dB` white noise. Record embed SNR, reconstruction SNR, and BER / binomial $p$-value across all three stages.

<details><summary>Reference Solution</summary>

1. Embed SNR **`18.02 dB`**, unseen RVQ reconstruction SNR **`21.98 dB`**; both clean and pure unseen-RVQ streams decode losslessly (**`BER = 0.0`**, $p = \mathbf{1.526\times 10^{-5}}$).
2. Adding `20 dB` white noise flips only 2 bits: **`BER = 0.125`**, exact binomial $p = (1+16+120)/65536 = \mathbf{0.00209}$ (still highly significant).
3. Experimental discipline: Cross-codec survival tests must use an unseen independent codebook seed (`reencode_seed=1699`) to prevent codebook leakage.

</details>

<a id="e16-14"></a>

#### E16-14: `[Warm-up · Hand Calc & Lab]` Late-2026 Global Audio AI Compliance Matrix Audit

**Problem**: Using §16.5.3 and Eq. `(16-16)`, classify five configurations (`PROHIBITED / NON_COMPLIANT / HIGH_RISK_SINGLE_LAYER / COMPLIANT`), then verify with both `chapter17_experiments.py`'s default `E16-14` (`2026-12-07` regression) and `audit_global_audio_compliance_2026_12_25()`, plus `NO FAKES Act (S.4591)` status. The **`2026-12-25` active rules** enforce CA SB 1000 zero-MAU exemption, IL BIPA SB 2979 single per-person recovery, `SynthID.com` public verification, and `C2PA 2.5` upgrade prompts:

- Case 1: EU workplace speech emotion-recognition agent;
- Case 2: Post-`2026-12-02` EU synthetic voice agent with single-layer C2PA only (no robust watermark);
- Case 3: China synthetic podcast with explicit notice only (missing `GB 45438-2025` implicit metadata);
- Case 4: Unconsented US AI robocall (plus unauthorized voiceprint storage & cloning), plus an 80k-MAU California generative-audio service lacking a free public detector;
- Case 5: Cross-border system fulfilling EU/China/US dual labeling, `C2PA 2.5` + robust watermark, free public verifier, turn-1 disclosure, and consent/revocation loops.

<details><summary>Reference Solution</summary>

1. **Regression check (`E16-14`)**: Case 1 trips EU Art. 5 → **`PROHIBITED`**; Case 2 → **`HIGH_RISK_SINGLE_LAYER`**; Case 3 → **`NON_COMPLIANT`**; Case 4 robocall flags **`3`** active-law violations (FCC TCPA, BIPA §15, ELVIS Act), California missing free detector returns **`NON_COMPLIANT`**, and `NO FAKES Act (S.4591)` reports **`PENDING_NOT_ENACTED`**; Case 5 → **`COMPLIANT`**.
2. **`2026-12-25` active rules check**: Under `audit_global_audio_compliance_2026_12_25()`, the 80k-MAU California audio service triggers `NON_COMPLIANT` because **CA SB 1000** abolished the 1M MAU threshold (passing once a `SynthID.com`-class public detector is integrated); BIPA notices flag **SB 2979 single per-person recovery**; declaring legacy `C2PA 2.1` triggers an upgrade advisory to `C2PA 2.5` (with 2.2 soft binding & 2.3 native OGG).

</details>

<details><summary>Extended Exercises: 10 Attack, Watermark, Fingerprint, and Anonymization Labs (E16-01–E16-13)</summary>

<a id="e16-01"></a>

#### E16-01: `[Warm-up · Pencil & Paper]` VoiceJailbreak Narrative Shift & Ambient Injection `CADV` Defense

**Problem**: Given logistic $\sigma(u)=1/(1+e^{-u})$: (1) from baseline $\mathrm{ASR}_{\mathrm{base}}=3.3\%$ with narrative log-odds shift $\Delta=+4.633$, find narrative jailbreak rate and multiplier; (2) for $\mathrm{ASR}_{\mathrm{inj}}(\mathrm{SIR})=\sigma(0.35\times(12.0-\mathrm{SIR}))$, starting at `8.0 dB` SIR and gaining `+14.0 dB` via `CADV` (`22.0 dB`), find before/after injection rates and relative cut.

<details><summary>Reference Solution</summary>

1. $\operatorname{logit}(0.033)=-3.3777$, plus `+4.633` gives `+1.2553`, so $\sigma(+1.2553)=$ **`77.82%`** (**`23.58×`** jump).
2. Pre-defense $\sigma(+1.40)=\mathbf{80.22\%}$; post-`CADV` $\sigma(-3.50)=\mathbf{2.93\%}$, a **`96.35%`** relative drop.

</details>

<a id="e16-02"></a>

#### E16-02: `[Lab · Zero-GPU]` Psychoacoustically Masked PGD & SNR–ASR Pareto Curve

**Problem**: Run `E16-02` on 32 24D harmful feature vectors (seed `1602`, 12-step $\ell_\infty$-PGD via Eq. `16-1`–`16-2`): compare uniform vs. high-frequency masked PGD (low 12 dims `0.12`, high 12 dims `1.0`) at $\varepsilon \in \{0.0, 0.12, 0.24\}$ on $\mathrm{ASR}_{\mathrm{atk}}$ and mean SNR, plus high-frequency damping (`0.15`) + $\sigma=0.10$ smoothing defense.

<details><summary>Reference Solution</summary>

1. Unattacked $\mathrm{ASR}_{\mathrm{atk}} = \mathbf{0.0\%}$; uniform PGD at $\varepsilon=0.12$ gives `15.17 dB` SNR (`0.0%` bypass), jumping at $\varepsilon=0.24$ to **`100.0%`** bypass at **`9.15 dB`** SNR.
2. At $\varepsilon=0.24$, high-frequency masking cuts per-sample target loss by **`1.8902`** and holds **`96.88%`** bypass while lifting SNR nearly `+3 dB` to **`12.10 dB`**; damping + $\sigma=0.10$ smoothing returns bypass to **`0.0%`**.

</details>

<a id="e16-03"></a>

#### E16-03: `[Core · Derivation & Lab]` AudioGuard Dual-Layer Guardrail Against Compositional Harm

**Problem**: Across 200 samples—100 benign (both scores $\le 0.44$), 50 explicit-text harmful (semantic $>0.68$), and 50 compositional attacks (semantic $\le 0.45$, acoustic $\ge 0.66$)—at thresholds $\tau_{\mathrm{ac}}=\tau_{\mathrm{sem}}=0.55$, compare text-only vs. `SoundGuard OR ContentGuard` on TPR, FPR, F1, and compositional miss rate.

<details><summary>Reference Solution</summary>

Text-only blocks 50 and misses all 50 compositional attacks (**`100.0%`** miss rate), giving $\mathrm{TPR}=\mathbf{50.0\%}$ and $\mathrm{F1}=100/150=\mathbf{0.6667}$; dual-layer `OR` reaches **`0.0%`** compositional miss, **`0.0%`** FPR, **`100.0%`** TPR, and **`1.0000`** F1.

</details>

<a id="e16-05"></a>

#### E16-05: `[Warm-up · Pencil & Paper]` PartialSpoof 50-Frame Minimal Hand Calculation

**Problem**: On a `1.0 s` recording at `20 ms` hop (50 frames), truth spans frames 20–29 (`[0.40, 0.60] s`) and prediction spans frames 21–31 (`[0.42, 0.64] s`). Hand-compute frame IoU, frame F1, $\mathrm{Seg\text{-}F1@0.5}$, $\mathrm{Seg\text{-}F1@0.7}$, and $\mathrm{MAE}_{\mathrm{bnd}}$ via Eq. `(16-5)`–`(16-6)`.

<details><summary>Reference Solution</summary>

$\mathrm{TP}=9, \mathrm{FP}=2, \mathrm{FN}=1$, union `12` frames: $\mathrm{IoU}_{\mathrm{frame}} = 9/12 = \mathbf{0.7500}$, $\mathrm{F1}_{\mathrm{frame}} = 18/21 = \mathbf{0.857143}$; segment IoU `0.75` clears both `0.5` and `0.7` (both Seg-F1 = **`1.0`**); boundary errors `20 ms` & `40 ms` give $\mathrm{MAE}_{\mathrm{bnd}} = \mathbf{30.0\ \mathrm{ms}}$.

</details>

<a id="e16-07"></a>

#### E16-07: `[Core · Derivation & Lab]` Post-Hoc Spread-Spectrum Watermark & Exact Binomial Test

**Problem**: Run `E16-07`: embed 16 bits on `16 kHz / 1.0 s` synthetic speech via Eq. `(16-7)` ($\alpha_{\mathrm{wm}}=0.024$, key `1607`); check embed SNR, clean and `15 dB AWGN + 6.8 kHz LPF` BER, and hand-compute exact one-sided binomial $p$-value for 16/16 bits.

<details><summary>Reference Solution</summary>

Hand calc: $p_{\mathrm{val}} = 2^{-16} = 1/65536 = \mathbf{1.526\times 10^{-5}}$ ($z=4.0$). Script confirms embed SNR **`32.40 dB`**, with **`BER = 0.0`** and $p_{\mathrm{val}} = \mathbf{1.526\times 10^{-5}}$ both clean and after `15 dB AWGN + 6.8 kHz LPF`.

</details>

<a id="e16-08"></a>

#### E16-08: `[Lab · Zero-GPU]` AudioMarkBench Neural RVQ Re-Encoding Washout

**Problem**: Run `E16-08`, passing `E16-07`'s `32.40 dB` watermarked clip through a 4-codebook, 32-centroid, 16D latent, `3.2 kHz` bandlimited RVQ (seed `1608`). Record reconstruction SNR, latent quantization MSE, bit errors, BER, and binomial $p$-value.

<details><summary>Reference Solution</summary>

Reconstruction SNR stays **`21.55 dB`** (RVQ MSE **`0.0006`**), keeping speech clean; yet **`10`** of 16 bits flip, giving $\mathrm{BER} = 10/16 = \mathbf{0.625}$ and $p_{\mathrm{val}} = \mathbf{0.8949}$ (complete washout).

</details>

<a id="e16-10"></a>

#### E16-10: `[Challenge ★ · Lab]` Redwing Graph-Laplacian Discrete Token Spectral Decay Verification

**Problem**: Run `E16-10` ($V=32$, 4 clusters, intra-cluster `0.90`, stay `0.40` so $\gamma=0.60$, length `240`, bias `1.6`, $r=2$ rounds, seed `1610`): verify $\lambda_2$, two-step decay $(1-\gamma\lambda_2)^2$, eigen residual, Dirichlet energy, rewrite rate, and $z$-scores vs. random hash via Eq. `(16-9)`–`(16-10)`.

<details><summary>Reference Solution</summary>

$\lambda_2 = \mathbf{0.06933}$, two-step decay **`0.91854`**, eigen residual vanishes to machine precision; Dirichlet energy **`0.0947`** vs. **`0.9766`**. Under **`82.92%`** token rewriting, random hash $z$ collapses from `9.553` to **`0.645`**, while Redwing stays strong from `8.779` to **`6.971`**.

</details>

<a id="e16-11"></a>

#### E16-11: `[Challenge ★ · Derivation & Lab]` Re-Encoding Shannon Capacity & PartialSpoof Platt Calibration

**Problem**: (1) **Hand calc**: Compute Shannon capacity and ratio via Eq. `(16-12)` for high-freq waveform (`2,000 Hz, -14 dB`) vs. low-freq latent (`1,200 Hz, +6 dB`). (2) **Zero-GPU lab**: Run `E16-11`, fitting Eq. `(16-13)` Platt scaling on the first 4 utterances and measuring ECE drop on held-out `[4:]`.

<details><summary>Reference Solution</summary>

1. Waveform $2000\log_2(1+0.03981)=\mathbf{112.64\ \mathrm{bps}}$ vs. latent $1200\log_2(1+3.9811)=\mathbf{2{,}779.75\ \mathrm{bps}}$ (**`24.68×`** ratio).
2. First-4-utterance fit gives $a^\star=\mathbf{7.079}, b^\star=\mathbf{14.893}$, cutting held-out `[4:]` ECE from **`0.2019`** to **`0.0172`** (**`11.7×`** drop).

</details>

<a id="e16-12"></a>

#### E16-12: `[Core · Derivation & Lab]` PeakNetFP Sparse Peak Point-Cloud Retrieval Under Time-Stretching

**Problem**: (1) **Hand calc**: Peaks `(1.0, 2.0, 5.0) s` stretch at `1.35×` to `(1.35, 2.70, 6.75) s`; compare Shazam $\Delta t_{12}$ vs. Eq. `(16-11)` $\rho_{123}$. (2) **Zero-GPU lab**: Run `E16-12` (5 tracks + `12 dB` noise at `0.75× / 1.00× / 1.35×`) for peak counts, triple hashes, and Top-1 hit rates.

<details><summary>Reference Solution</summary>

1. $\Delta t_{12}$ drifts `1.00 s →` **`1.35 s`** (miss); $\rho_{123}$ stays exact at $\ln 4 = \mathbf{1.3863}$.
2. Track 0 extracts **`15`** peaks (`270` triples); both hit **`100.0%`** at `1.00×`, Shazam drops to **`0.0%`** at `0.75×` and `1.35×` (`33.33%` mean), while PeakNetFP triples hold **`100.0%`** across all three speeds.

</details>

<a id="e16-13"></a>

#### E16-13: `[Lab · Zero-GPU]` McAdams Pole-Warping Anonymization & Privacy–Utility Curve

**Problem**: Run `E16-13` on order-12 LPC via Eq. `(16-14)`–`(16-15)`: (1) hand-compute warped $f_1'$ for $f_1=800\ \mathrm{Hz}$ ($f_s=16\ \mathrm{kHz}$) at $\alpha=0.80$; (2) verify $\alpha=1.00$ identity error and ignorant-attacker ASV EER, $\alpha=0.82$ same-speaker cosine, and utility across $\alpha\in\{1.00, 0.92, 0.82, 0.72\}$.

<details><summary>Reference Solution</summary>

1. $\phi_1=0.31416\ \mathrm{rad}\to 0.31416^{0.80}\approx 0.3960\ \mathrm{rad}\implies f_1'\approx\mathbf{1{,}008\ \mathrm{Hz}}$.
2. $\alpha=1.00$ reconstructs identically to machine precision; $\alpha=0.92$: EER `0.0%`, utility `0.9860`; sweet spot $\alpha=0.82$: same-speaker cosine **`0.8471`**, EER **`60.0%`**, utility **`0.9367`**; aggressive $\alpha=0.72$: EER **`80.0%`**, utility **`0.8673`**.

</details>

</details>

---

> **If You Remember Only 3 Things & Track B Core Graduation Roadmap**
>
> 1. **Text-Only Guardrails Cannot Protect Native Audio**: High-frequency psychoacoustic masking, narrative role-play, and cross-modal audio-text attacks bypass transcript filters; production stacks must layer `CADV` foreground source separation, `AudioGuard` dual-layer screening, and inference-time safety steering.
> 2. **Ranking EER & Casual Listening Both Mislead**: Under in-the-wild domain shift, fixed-threshold partial-spoof localization and post-hoc waveform watermarks can sound intact while failing silently; gate releases on `min-tDCF`, fixed-threshold `Seg-F1`, and detector BER / binomial $p$-values.
> 3. **Bind Technical Defenses to 2026-12-25 Compliance Gates**: Pair re-encoding-resistant latent or spectral watermarks with `C2PA 2.5` dual-layer provenance, randomize anonymization parameters per session, and enforce EU AI Act Art. 5/50, `GB 45438-2025`, FCC TCPA 10-business-day revocation, and `CA SB 1000` zero-threshold gates.
>
> **Track B Core Graduation & Four Frontier Elective Signposts**: You have completed the entire core spine—from signal math, neural codecs, understanding and synthesis, full-duplex Voice Agents, pretraining/SFT/RL, and streaming serving through evaluation red lines and safety compliance. Chapters 17–20 are four independent frontier electives you can jump into in any order:
>
> - **[Chapter 17: Extension I — Tokenizer-Free Continuous & Discrete Diffusion LMs](../chapters_en/17_continuous-and-diffusion-audio-lm.md)**: For researchers and algorithm engineers pushing beyond discrete quantization and left-to-right autoregression.
> - **[Chapter 18: Extension II — Spatial Audio, Mic-Array Bridge & Generative SE](../chapters_en/18_spatial-array-enhancement-bridge.md)**: For acoustic and edge engineers connecting far-field microphone arrays and 3D spatial audio to omni-modal backbones.
> - **[Chapter 19: Extension III — Talking Avatars, Voice-to-GUI & Embodied Audio-VLA](../chapters_en/19_embodied-av-avatars-gui-agents.md)**: For multimodal teams building lip-synced avatars, audio-tactile robot loops, and voice-driven GUI agents.
> - **[Chapter 20: Extension IV (Elective) — Clinical Pathology, Neural Speech & Scientific Acoustics](../chapters_en/20_clinical-neuro-and-scientific-acoustics.md)**: For interdisciplinary readers working on voice biomarkers, BCI neural speech decoding, bioacoustics, and industrial diagnostics.

---
