# Workbook: Chapter 7: General Audio Understanding, SER, Reasoning & Interpretability

🌐 [简体中文](../exercises/ex07_audio-understanding-reasoning.md) ｜ **English**

> This companion workbook collects all **16** zero-GPU exercises and progressive solutions (`E07-01–E07-16`) for [Chapter 7: General Audio Understanding, SER, Reasoning & Interpretability](../chapters_en/07_audio-understanding-reasoning.md) in Volume III alongside the main monograph.
>
> - **Back to chapter**: [Chapter 7: General Audio Understanding, SER, Reasoning & Interpretability](../chapters_en/07_audio-understanding-reasoning.md)
> - **Check student stubs**: `.venv/bin/python scripts/omni_lab.py check ch07`
> - **List chapter runners**: `.venv/bin/python scripts/omni_lab.py run ch07 --list`

---

### 7.6.3 16 Zero-GPU Hands-On Exercises (5 Core + 11 Extended)

Run both commands from the repository root to reproduce all 16 deterministic labs (`codes/chapters/ch07/core/`) in `~0.36 s` on CPU and verify all 6 WAV tracks:

```bash
.venv/bin/python -m codes.chapters.ch07.chapter07_experiments
.venv/bin/python -m codes.chapters.ch07.examples.generate_ch07_audio --check
```

The **5 core exercises** (`E07-01`, `E07-05`, `E07-09`, `E07-10`, `E07-11`) appear inline, while the **11 extended and advanced exercises** sit in ordered drawers preserving monotonic anchors `E07-01..E07-16`.

<a id="e07-01"></a>

#### E07-01 `[Core · Paper]`: Symmetric CLAP InfoNCE Hand Calculation & Orthogonal Limit

Let $B=2$, $\hat{\mathbf{a}}_1=(1,0)^\top,\ \hat{\mathbf{a}}_2=(0,1)^\top$, $\hat{\mathbf{t}}_1=(0.8,0.6)^\top,\ \hat{\mathbf{t}}_2=(0.6,0.8)^\top$, and $T_{\mathrm{temp}}=0.5$. Compute audio-to-text loss, text-to-audio loss, total $\mathcal{L}_{\mathrm{CLAP}}$, and single-batch MI estimate $\ln B-\mathcal{L}_{\mathrm{CLAP}}$ via Eq. (7-1); then compute exact loss for orthogonal $B=4$ ($S_{ij}\equiv 0,\ T_{\mathrm{temp}}=0.07$).

<details>
<summary>Hint</summary>

Compute $2\times 2$ cosine matrix $\mathbf{S}=\hat{\mathbf{A}}\hat{\mathbf{T}}^\top$, then simplify $-\ln\frac{e^a}{e^a+e^b}=\ln(1+e^{-(a-b)})$.

</details>

<details>
<summary>Key Step</summary>

$S_{11}=S_{22}=0.8,\ S_{12}=S_{21}=0.6$; dividing by $T_{\mathrm{temp}}=0.5$ gives $L_{11}=1.6,\ L_{12}=1.2$ (gap `0.4`).

</details>

<details>
<summary>Final Answer</summary>

Both directions equal $\mathcal{L}_{\mathrm{CLAP}}=\ln(1+e^{-0.4})\approx\mathbf{0.513015\ \mathrm{nats}}$, giving single-batch MI estimate $\ln 2-0.513015=\mathbf{0.180132\ \mathrm{nats}}$. Orthogonal $B=4$ yields exact $\ln 4\approx\mathbf{1.386294\ \mathrm{nats}}$ (`0.0` error).

</details>

<details>
<summary>Extended Exercises: E07-02 to E07-04 (CLAP Hypersphere Gradients, Zero-Shot Margins & SED Pooling Rift)</summary>

<a id="e07-02"></a>

#### E07-02 `[Extended · Zero-GPU]`: CLAP Analytic Hypersphere Gradients & Temperature Sweep

In `chapter07_experiments.py` (seed `2026`, $5\times 6$ random matrices, $T_{\mathrm{temp}}=0.07$), verify Eq. (7-2) tangent audio and temperature gradients against $10^{-6}$ central finite differences, and compare $4\times 4$ aligned losses at $T_{\mathrm{temp}}\in\{0.02,0.07,0.50\}$.

<details>
<summary>Hint</summary>

Tangent gradients must be orthogonal to $\hat{\mathbf{a}}_i$, requiring subtraction of radial component $(\mathbf{g}^\top\hat{\mathbf{a}}_i)\hat{\mathbf{a}}_i$.

</details>

<details>
<summary>Key Step</summary>

Verify $(\mathbf{g}_{\hat{\mathbf{a}},i}-(\mathbf{g}_{\hat{\mathbf{a}},i}^\top\hat{\mathbf{a}}_i)\hat{\mathbf{a}}_i)^\top\hat{\mathbf{a}}_i\equiv 0$.

</details>

<details>
<summary>Final Answer</summary>

Max gradient errors: audio **`1.62e-9`**, temperature **`3.75e-8`**; losses across temperatures: $0.02\to\mathbf{0.000000}$, $0.07\to\mathbf{0.000011}$, $0.50\to\mathbf{0.364548}\ \mathrm{nats}$.

</details>

<a id="e07-03"></a>

#### E07-03 `[Extended · Zero-GPU]`: Six-Class Zero-Shot Retrieval & Confusable-Class Margin

In $\mathbb{R}^{12}$, build 6 prototypes with siren mixing alarm ($\mathbf{t}_6=0.85\mathbf{q}_6+0.35\mathbf{q}_1$) and Gaussian noise std `0.18` ($T_{\mathrm{temp}}=0.07$). Hand-compute clean siren–alarm cosine and verify Eq. (7-3) Top-1, Recall@1, and min/mean margins.

<details>
<summary>Hint</summary>

With $\mathbf{q}_1\perp\mathbf{q}_6$, $\|\mathbf{t}_6\|_2=\sqrt{0.85^2+0.35^2}$.

</details>

<details>
<summary>Key Step</summary>

Clean siren–alarm cosine equals $0.35/\sqrt{0.845}\approx\mathbf{0.3808}$.

</details>

<details>
<summary>Final Answer</summary>

Top-1 and bidirectional Recall@1 equal **`1.0000`**; mean margin is **`0.6341`**, while alarm–siren narrows min margin to **`0.3608`**.

</details>

<a id="e07-04"></a>

#### E07-04 `[Extended · Paper]`: Clip-Level mAP vs. Frame-Level SED IoU Rift

Across six 40-frame clips (first 4 positive spans $[6,14),[18,28),[24,30),[4,10)$, last 2 negative), compare framewise predictions (`0.85` active / `0.12` inactive, threshold `0.5`) against broadcast global max-pooling on clip AP, frame F1, and frame IoU.

<details>
<summary>Hint</summary>

Neither F1 nor IoU includes true negatives (`TN`) in its denominator.

</details>

<details>
<summary>Key Step</summary>

True positives total $8+10+6+6=\mathbf{30}$ frames; broadcast marks all `160` frames of the 4 positive clips (`TP=30, FP=130, FN=0`).

</details>

<details>
<summary>Final Answer</summary>

Both get clip `AP = 1.0000`; framewise gets `F1 = IoU = 1.0000`, while broadcast pooling collapses to $\mathrm{F1}=60/190\approx\mathbf{0.3158}$ and $\mathrm{IoU}=30/160=\mathbf{0.1875}$.

</details>

</details>

<a id="e07-05"></a>

#### E07-05 `[Core · Zero-GPU]`: Temporal-Order Blindness Diagnosis ($A\to B$ vs. $B\to A$)

Split `ch07_temporal_order_ab_vs_ba.wav` (`2.4 s, 16 kHz`) at its midpoint into halves (first half: real male speech at `0.10–0.55 s` → female speech at `0.65–1.10 s`; second half: female at `1.30–1.75 s` → male at `1.85–2.30 s`). Explain via Eq. (7-4) why pooled cosine approaches `1.0`, and verify STFT (`win=400, hop=160`) pooled cosine, order-preserving `temporal_cosine`, and low-band (`350–1200 Hz`) minus high-band (`>=2000 Hz`) energy-centroid time differences.

<details>
<summary>Hint</summary>

Time-averaging commutes over frame permutations, erasing order completely.

</details>

<details>
<summary>Key Step</summary>

By Eq. (7-4), $\bar{\mathbf{x}}_{A\to B}=\bar{\mathbf{x}}_{B\to A}$ whenever both halves share the same multiset of frames.

</details>

<details>
<summary>Final Answer</summary>

Global mean-pooled cosine reaches **`1.000000`**, while order-preserving `temporal_cosine` drops to **`0.2757`**; swapping halves shifts the low-minus-high centroid difference from **`-0.1063 s`** to **`-0.0154 s`**.

</details>

<details>
<summary>Extended Exercises: E07-06 to E07-08 (Pulse-Counting Collapse, SER Prosody Extraction & Cross-Corpus z-norm)</summary>

<a id="e07-06"></a>

#### E07-06 `[Extended · Paper]`: Rapid Pulse-Counting Collapse Under Low-Rate Pooling

A `100 Hz` envelope carries 5 Gaussian pulses spaced $\Delta t=110\ \mathrm{ms}$ (`35 ms` width). Average-pool to $\{100,50,12.5,3\}\ \mathrm{Hz}$ and count local maxima above `35%` peak. Estimate the 2-frames-per-cycle reference rate and verify counts.

<details>
<summary>Hint</summary>

Half-period hop $\Delta t/2=55\ \mathrm{ms}$ corresponds to $2/0.110\approx 18.18\ \mathrm{Hz}$.

</details>

<details>
<summary>Key Step</summary>

Non-overlapping pooling strides are `1, 2, 8, 33` frames (`10 / 20 / 80 / 330 ms`).

</details>

<details>
<summary>Final Answer</summary>

Detected counts are **`5, 5, 2, 1`** (true `5`); strides exceeding `55 ms` erase inter-peak valleys irreversibly.

</details>

<a id="e07-07"></a>

#### E07-07 `[Extended · Zero-GPU]`: Prosodic Physics Extraction on Three Controlled Real-Voice SER Tracks

Apply Eq. (7-5) (`win=512, hop=160`, active threshold `-18 dB`) to the three shared-gain (`0.55`) real-voice SER tracks to extract $\bar{f}_0$, speech rate, pause ratio, active spectral centroid, and $\mathrm{Jitter}_{\mathrm{rel}}$.

<details>
<summary>Hint</summary>

High arousal maps to high $\bar{f}_0$, fast rate, and bright centroid; hesitation maps to high pause ratio.

</details>

<details>
<summary>Key Step</summary>

Run `chapter07_experiments.py` and cross-check `E07-07` against §7.3.1's table.

</details>

<details>
<summary>Final Answer</summary>

Excited: $\bar{f}_0=\mathbf{197.03\ \mathrm{Hz}}$, rate `5.83 Hz`, centroid `685.3 Hz`, pause `0.114`; Calm: **`93.57 Hz`** / `2.92 Hz` / `665.2 Hz` / **`0.342`**; Hesitant: **`97.52 Hz`**, pause ratio **`0.570`**, $\mathrm{Jitter}_{\mathrm{rel}}=\mathbf{0.0607}$.

</details>

<a id="e07-08"></a>

#### E07-08 `[Extended · Zero-GPU]`: Cross-Corpus SER Shift Under Class Imbalance & Per-Speaker z-norm Recovery

On a 4-class imbalanced set (neutral `180`, happy `60`, angry `45`, sad `45`; total `330`) with affine domain shift, hand-compute all-neutral WA vs. UA and compare source, raw-transfer, and z-normed WA/UA in `E07-08`.

<details>
<summary>Hint</summary>

Affine transform $x'=sx+b$ ($s>0$) maps back identically to $(x-\mu)/\sigma$ under z-norm.

</details>

<details>
<summary>Key Step</summary>

Always predicting neutral yields $\mathrm{WA}=180/330\approx\mathbf{0.5455}$ vs. $\mathrm{UA}=1/4=\mathbf{0.2500}$.

</details>

<details>
<summary>Final Answer</summary>

Source `WA=0.9152, UA=0.8875`; raw transfer falls to `WA=0.6970, UA=0.7042` (`-18.33 pp` UA); in-domain z-norm restores **`WA=0.9152, UA=0.8819`** without retraining.

</details>

</details>

<a id="e07-09"></a>

#### E07-09 `[Core · Paper]`: Critical Text-Shortcut Flip Threshold on Sarcastic Speech

For 3-class sarcasm (`0` angry, `1` happy, `2` neutral) with $\mathbf{z}_{\mathrm{aud}}=(2.4,-0.8,0.2)^\top$, $\mathbf{z}_{\mathrm{txt}}=(-1.0,3.0,0.1)^\top$, and $\mathbf{z}(\alpha)=(1-\alpha)\mathbf{z}_{\mathrm{aud}}+\alpha\mathbf{z}_{\mathrm{txt}}$, compute $\alpha^*$ via Eq. (7-6) and evaluate $\mathbf{z}(\alpha)$ and predictions at $\alpha\in\{0.35,0.50,0.70\}$.

<details>
<summary>Hint</summary>

Compute acoustic margin $\Delta_a$ favoring class 0 over 1 and text margin $\Delta_t$ favoring class 1 over 0.

</details>

<details>
<summary>Key Step</summary>

$\Delta_a=2.4-(-0.8)=3.2$, $\Delta_t=3.0-(-1.0)=4.0$.

</details>

<details>
<summary>Final Answer</summary>

Critical flip point $\alpha^*=3.2/7.2=\mathbf{4/9\approx 0.4444}$. $\alpha=0.35$ gives $(\mathbf{1.21},\ 0.53,\ 0.165)$ → class `0` (correct); $\alpha=0.50$ gives $(0.70,\ \mathbf{1.10},\ 0.15)$ → false class `1`; $\alpha=0.70$ gives $(0.02,\ \mathbf{1.86},\ 0.13)$ → high-confidence false class `1`.

</details>

<a id="e07-10"></a>

#### E07-10 `[Core · Derivation]`: Audio Attention-Mass Decay Along Long Acoustic CoT

Using unified parameters $T_a=200,\ \Delta_{\mathrm{mod}}=1.6,\ \lambda_{\mathrm{echo}}=0.004$, hand-compute Eq. (7-7) $A_{\mathrm{aud}}(s)$ at $s=20$ and $s=500$, and verify $\bar{A}_{\mathrm{aud}}$ and terminal $A_{\mathrm{aud}}$ across $L_{\mathrm{cot}}\in\{0,20,60,120,250,500\}$.

<details>
<summary>Hint</summary>

Denominator text term is $s\exp(1.6+0.004s)$; at $s=500$, $e^{3.6}\approx 36.5982$.

</details>

<details>
<summary>Key Step</summary>

$s=20$: $20 e^{1.68}\approx 107.31\Rightarrow A_{\mathrm{aud}}(20)\approx\mathbf{0.6508}$; $s=500$: $500 e^{3.6}\approx 18{,}299.1\Rightarrow A_{\mathrm{aud}}(500)\approx\mathbf{0.0108}$.

</details>

<details>
<summary>Final Answer</summary>

Across $L_{\mathrm{cot}}\in\{0,20,60,120,250,500\}$, chain means $\bar{A}_{\mathrm{aud}}$ are `[1.0000, 0.7964, 0.5791, 0.4114, 0.2496, 0.1381]` and terminal step shares are `[1.0000, 0.6508, 0.3461, 0.1723, 0.0561, 0.0108]`—at `1.08%`, decoding is detached from audio.

</details>

<a id="e07-11"></a>

#### E07-11 `[Core · Derivation]`: Naive Long-CoT Inverted Scaling vs. MGRD Positive Scaling

Keeping `E07-10`'s exact Eq. (7-7) parameters ($T_a=200,\ \Delta_{\mathrm{mod}}=1.6,\ \lambda_{\mathrm{echo}}=0.004$), evaluate Eq. (7-8) with $p_{\mathrm{ideal}}(L)=0.58+0.34(1-e^{-L/45})$, $p_{\mathrm{surr}}=0.42$, and $g_{\mathrm{MGRD}}(L)=\max(\bar{A}_{\mathrm{aud}}(L),0.78)$ across $L_{\mathrm{cot}}\in\{0,20,40,60,100,200,400\}$. Hand-compute MGRD at $L=400$, and find naive TSR peak $L^*$, drop, and MGRD gain.

<details>
<summary>Hint</summary>

At $L=400$, $e^{-400/45}\approx 0.000138$ and $\bar{A}_{\mathrm{aud}}(400)<0.78$, so $g_{\mathrm{MGRD}}(400)=0.78$.

</details>

<details>
<summary>Key Step</summary>

$p_{\mathrm{ideal}}(400)\approx 0.91995 \Rightarrow 0.78\times 0.91995+0.22\times 0.42=\mathbf{0.8100}$.

</details>

<details>
<summary>Final Answer</summary>

Naive TSR peaks on the coarse grid at **$L=40$ tokens** (**`0.6613`**; exact discrete peak $L^*=44$ at `0.6617`) then falls to **`0.5044`** at $L=400$ (**`-15.69 pp`** drop); MGRD rises monotonically to **`0.8100`**, beating naive long CoT by **`+30.55 pp`** (unrounded).

</details>

<details>
<summary>Extended Exercises: E07-12 to E07-16 (MGRD Dual-Gate Filter & §7.5 Mechanistic Interpretability Challenges)</summary>

<a id="e07-12"></a>

#### E07-12 `[Extended · Paper]`: ★ Conceptual MGRD Acoustic-Grounding Trajectory Filter

Out of 20 candidate CoTs, 12 answer correctly (7 high-grounding `0.88,0.84,0.79,0.76,0.91,0.72,0.82` + 5 low-grounding shortcuts `0.21,0.34,0.18,0.42,0.29`) and 8 fail. At threshold $\theta_g=0.65$, compare naive vs. MGRD retention and mean grounding.

<details>
<summary>Hint</summary>

MGRD requires both exact correctness AND $g\ge 0.65$.

</details>

<details>
<summary>Key Step</summary>

The 7 high-grounding scores sum to `5.72`; the 5 shortcuts sum to `1.44`.

</details>

<details>
<summary>Final Answer</summary>

Naive keeps 12 trajectories at mean `7.16/12 = 0.5967`; MGRD rejects all 5 shortcuts, keeping 7 at mean `5.72/7 =` **`0.8171`** (**`+0.2204`** gain).

</details>

<a id="e07-13"></a>

#### E07-13 `[Challenge ★ · Mech Lab]`: 12-Layer Ridge Linear Probing & Deep Speaker Re-Emergence

Run `E07-13` (Eq. 7-9, $N=240, d=24, \lambda=0.5$) on 12-layer synthetic features to locate acoustic, prosody, phonetic, and semantic peak layers and speaker U-curve rebound.

<details>
<summary>Hint</summary>

Adding $\lambda\mathbf{I}_d$ keeps all Gram eigenvalues $\ge\lambda>0$ for a unique solution.

</details>

<details>
<summary>Key Step</summary>

Inspect the 5 layerwise curves returned by `chapter07_experiments.py`.

</details>

<details>
<summary>Final Answer</summary>

Peaks sit at acoustics **L2**, prosody **L6**, phonetics **L7**, semantics **L11**; speaker identity rebounds in a U-curve `L1 0.8452 → L7 0.2262 → L12 0.6429` (**`+0.4167`**).

</details>

<a id="e07-14"></a>

#### E07-14 `[Challenge ★ · Mech Lab]`: Logit Lens Convergence & LatentLens Hallucination Diagnosis

(1) Run 6-layer Logit Lens (Eq. 7-10) for Top-1 trace and KL decay; (2) for 8 audio frames with alarm `(0.88,0.04,0.04,0.04)` on 0-based frames 2–4, background `(0.10,0.10,0.10,0.70)` elsewhere, attention `(0.04,0.06,0.28,0.32,0.20,0.05,0.03,0.02)`, and hallucinated $\mathbf{p}_{\mathrm{dec}}=(0.08,0.07,0.80,0.05)$, compute alarm attention mass, $\mathbf{q}_{\mathrm{att}}$, cosine alignment, and JSD.

<details>
<summary>Hint</summary>

Frames 2–4 sum to `0.80` attention; the remaining 5 frames sum to `0.20`.

</details>

<details>
<summary>Key Step</summary>

$\mathbf{q}_{\mathrm{att}}=0.80(0.88,0.04,0.04,0.04)+0.20(0.10,0.10,0.10,0.70)=(0.724,0.052,0.052,0.172)$.

</details>

<details>
<summary>Final Answer</summary>

Logit Lens Top-1 is `[1,1,0,0,0,0]` with KL dropping `4.1672 → 0.0`; LatentLens logs **`0.8000`** real-frame attention yet only **`0.1848`** cosine alignment and **`0.3642 nats`** JSD.

</details>

<a id="e07-15"></a>

#### E07-15 `[Challenge ★ · Mech Lab]`: Causal Activation Patching & Indirect Effect $\mathrm{IE}(l)$ Localization

Run `E07-15` (Eq. 7-11) on the 6-layer audio circuit, verify $\mathrm{IE}(l)\equiv 0$ when clean equals corrupt and $\mathrm{IE}_{\mathrm{norm}}(L)=1$, and locate the core causal layer via $\Delta\mathrm{IE}_{\mathrm{norm}}(l)$.

<details>
<summary>Hint</summary>

Cumulative recovery always ends at `1.0`; the true causal write layer creates the largest adjacent jump.

</details>

<details>
<summary>Key Step</summary>

$m_{\mathrm{clean}}=+1.9693,\ m_{\mathrm{corrupt}}=-1.3541$ (total effect `3.3234`).

</details>

<details>
<summary>Final Answer</summary>

Normalized recovery `[0.0246, 0.0546, 0.7191, 0.9346, 0.9646, 1.0000]` jumps **`+0.6645`** at layer 3, locking the core causal hub (`0.0` degenerate error).

</details>

<a id="e07-16"></a>

#### E07-16 `[Challenge ★ · Mech Lab]`: AudioSAE Hallucination Clamping & SARSteer Orthogonal Projection

(1) Train the 20D SAE on 8D activations (Eqs. 7-12–7-13) and clamp the hallucination latent at $\alpha=-0.15$ ($\gamma=1.15$); (2) with benign subspace $\mathbf{Q}_{\mathrm{safe}}=\mathbf{I}_{8\times 3}$ and $\mathbf{v}_{\mathrm{ref}}=(0.55,0.35,0.20,0.70,0.20,0.10,0,0)^\top$, compute naive vs. SARSteer drift inside the benign subspace.

<details>
<summary>Hint</summary>

$\|\mathbf{v}_{\mathrm{ref}}\|_2=\sqrt{1.005}\approx 1.0025$; first-3-dim norm is $\sqrt{0.465}\approx 0.6819$.

</details>

<details>
<summary>Key Step</summary>

$(\mathbf{I}-\mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top)\mathbf{v}_{\mathrm{ref}}$ zeroes the first 3 safe dimensions identically.

</details>

<details>
<summary>Final Answer</summary>

AudioSAE reaches $R^2=\mathbf{0.9628},\ L_0=\mathbf{3.638},\ \mathrm{MCC}=\mathbf{0.9660}$, cutting hallucinations `1.000 → 0.050` (**`-95.0%`**) at `1.000` clean accuracy; SARSteer zeroes benign drift from `0.6819/1.0025=` **`0.6802`** to **`0.000000`**.

</details>

</details>

---

## System Design Capstone (CAP-07)

<a id="cap-07"></a>

#### CAP-07 `[T5 · System Design Capstone]`: Anti-Audio-Blind Acoustic Reasoning System for Sarcastic QA Auditing

> **Back to Core Theory**: Review [Chapter 7 §7.3 Paralinguistics & Sarcasm](../chapters_en/07_audio-understanding-reasoning.md#sec-7-3) and [§7.4–§7.5 Acoustic Reasoning & Mechanistic Steering](../chapters_en/07_audio-understanding-reasoning.md#sec-7-4) before completing the architecture trade-offs and sizing budget.

**Production Scenario & Hard Constraints**: A commercial customer-service QA platform audits `50,000` dual-channel complaint calls daily (`3–15 min` each). High-risk callers routinely deliver biting sarcasm beneath polite literal words—anchored by [`sarcasm_en_ironic.wav`](../assets/audio/v2/scenes/sarcasm_en_ironic.wav) (*"Oh great, you really nailed it!"*)—while agent backgrounds occasionally include alarms or overlapping voices (see [`ch07_scene_alarm_plus_voice.wav`](../codes/chapters/ch07/audio/ch07_scene_alarm_plus_voice.wav)). Production sets three non-negotiable rules: (1) **clean commercial licensing** (exclude non-commercial `L12` weights; see [HB-06 §3.3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3-3) and [Ecosystem Dashboard · License Matrix](../site_en/ecosystem.html#tab-license)); (2) sarcasm miss rate `< 8%` with `0` benign over-refusal drift; and (3) multi-hop acoustic reasoning backed by exact onset/offset timestamps.

**Complete the following four system design deliverables in order**:

1. **End-to-End Architecture Diagram**: Sketch the full QA pipeline covering the multi-rate acoustic front-end, per-speaker z-norm calibration, dual-granularity paralinguistic branch, order-preserving projector, acoustically grounded reasoning backbone, `replay_segment` tool, and AudioSAE/SARSteer steering layer. Label frame rates (`Hz`), solid data buses, and red/green control feedback paths at every boundary.
2. **Anti-Blindness & Frame-Rate Ledger**: Derive the upper bound on text-fusion weight $\alpha$ from Eq. `(7-6)` using $\Delta_a=3.2,\ \Delta_t=4.0$. Explain why event counting and timestamp localization forbid global mean pooling and require pulse-detection rate $f_r \ge 2/\Delta t_{\mathrm{event}}$.
3. **Two Fault-Injection Drills**:
   - **Fault A (Front-End Downsampling & Pooling Mismatch)**: Before launch, an engineer inserts global temporal mean pooling after the encoder and drops the frame rate to `5 Hz` to cut compute. Quantify the exact failure on `110 ms` pulse counting (`E07-06`), $A\to B$ vs. $B\to A$ order discrimination (Eq. `7-4`), and frame-level IoU on `ch07_scene_alarm_plus_voice.wav`, then specify the minimal fix.
   - **Fault B (Ungrounded Long CoT + Raw Safety Steering)**: The team enables unanchored `400`-token `<think>` chains, injects safety refusal vector $\mathbf{v}_{\mathrm{ref}}$ without orthogonal projection against benign subspace $\mathbf{Q}_{\mathrm{safe}}$, and sets AudioSAE suppression to $\gamma = 2.1$. Use Eqs. `(7-7)`, `(7-8)`, and `(7-13)` to quantify attention collapse, inverted-scaling loss, and clean-speech WER / over-refusal drift, then write a three-step closed-loop fix.
4. **Online Evaluation & Anti-Shortcut Suite**: Design offline regression and canary monitoring metrics explaining why WA, UA, Macro-F1, MISHAP-Bench open-ended rubric audits, and counterfactual audio masking must run together.

<details>
<summary>100-Point Self-Grading Rubric & Reference Architecture Key</summary>

| Grading Dimension | Max | Key Criteria (Self-Check Item by Item) |
|---|---:|---|
| **1. Architecture Completeness & Licensing** | **25 pts** | Connects `>= 12.5 Hz` order-preserving front-end + speaker z-norm + frame/utterance paralinguistics + grounded reasoning backbone + `replay_segment(t1, t2, fps=100)` + AudioSAE/SARSteer (15 pts); selects commercially clean components (`MiDashengLM-7B` / `Qwen3-Omni-Captioner` / verified `Step-Audio-R1` path) and explicitly excludes `AF-Next` non-commercial `L12` weights (10 pts). |
| **2. Mathematical Bounds & Rate Ledger** | **25 pts** | Applies Eq. `(7-6)` cleanly to get flip point $\alpha^* = 3.2/7.2 \approx 0.444$, capping fusion at $\alpha < 0.40$ or adding SECap lexical mutual-information penalty (13 pts); computes `110 ms` pulse floor $f_r \ge 2/0.110 \approx 18.2\ \mathrm{Hz}$ and designs a two-tier `12.5–25 Hz` coarse scan + `100 fps` `replay_segment` zoom (12 pts). |
| **3. Fault Injection A / B Diagnosis** | **30 pts** | **Fault A** (15 pts): notes global mean pooling locks reversed cosine at `1.0` (Eq. `7-4`), clip broadcast collapses frame IoU below `0.20`, and `5 Hz` shrinks `5` knocks to `1–2`; restores order-preserving frames and `replay_segment`. **Fault B** (15 pts): notes unanchored `L=400` crosses $L^*=44$ and drops to `50.4%` (`1.1%` step audio share at `s=500`), requiring ATT/MGRD floor `>= 0.78` (`81.0%` recovery); flags $\gamma=2.1 > 1.8$ damaging clean ASR (reset to `[1.15, 1.25]`) and applies $(\mathbf{I}-\mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top)\mathbf{v}_{\mathrm{ref}}$ to zero benign drift. |
| **4. Evaluation Rigor & Live Telemetry** | **20 pts** | Reports WA, UA, and Macro-F1 jointly with same-sentence sarcasm pairs (`sarcasm_en_{sincere,ironic}.wav`) in regression (10 pts); adds counterfactual audio masking (flagging TSR shortcuts that still guess right with audio muted) plus open-ended rubric sampling to catch MISHAP hallucinations (10 pts). |

</details>

---

> **If You Remember Only 3 Things & Next Chapter Navigation**
>
> 1. **Order-Preserving Frame Rates Anchor Counting & Localization**: Global temporal mean pooling collapses $A \to B$ and $B \to A$ into identical vectors (Eq. `7-4`), and coarse sampling misses brief acoustic pulses. Keep `>= 12.5 Hz` order-preserving frames in the backbone and zoom into timestamps with high-rate `replay_segment` inspection.
> 2. **Paralinguistic Sarcasm Requires Bounding Text Priors**: When literal phrasing contradicts vocal tone, an excessive text-fusion weight $\alpha$ flips the decision to text alone (Eq. `7-6`). Combine speaker normalization, dual-granularity paralinguistic cues, same-sentence sarcasm pairs, and joint WA/UA/Macro-F1 reporting to catch minority-class misses.
> 3. **Ground Audio Chains of Thought & Orthogonalize Safety Steering**: Ungrounded `<think>` chains dilute audio attention and trigger inverted scaling (Eqs. `7-7`–`7-8`), requiring acoustic re-anchoring floors. When steering hallucinations with AudioSAE or refusal vectors, project updates orthogonal to the benign subspace (Eq. `7-13`) and cap suppression strength to protect clean ASR.
>
> **Next Chapter Navigation**: You have now completed the full audio-comprehension arc across soundscape understanding, paralinguistic sarcasm, grounded acoustic reasoning, and mechanistic steering. Understanding naturally turns into creation; continue to **[Chapter 8: Music, Sound Effects & Unified Audiovisual Generation](../chapters_en/08_music-sfx-av-generation.md)** to repurpose CLAP scoring and frame-rate bounds into rerankers and quality rulers for multi-track music, spatial SFX, and millisecond-locked audiovisual DiTs.

---
