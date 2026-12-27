# Workbook: Chapter 5: Text-to-Speech, Voice Cloning, Flow Matching & Conversational Generation

🌐 [简体中文](../exercises/ex05_tts-speech-generation.md) ｜ **English**

> This companion workbook collects all **18** zero-GPU exercises and progressive solutions (`E05-01–E05-18`) for [Chapter 5: Text-to-Speech, Voice Cloning, Flow Matching & Conversational Generation](../chapters_en/05_tts-speech-generation.md) in Volume III alongside the main monograph.
>
> - **Back to chapter**: [Chapter 5: Text-to-Speech, Voice Cloning, Flow Matching & Conversational Generation](../chapters_en/05_tts-speech-generation.md)
> - **Check student stubs**: `.venv/bin/python scripts/omni_lab.py check ch05`
> - **List chapter runners**: `.venv/bin/python scripts/omni_lab.py run ch05 --list`

---

### 5.5.3 Core Exercises (5 Core Inline, 13 Extended in Drawer)

Run both commands from the repository root to verify all 18 deterministic exercises in `< 0.3 s` and audit all 6 shared-gain WAVs:

```bash
.venv/bin/python -m codes.chapters.ch06.chapter06_experiments
.venv/bin/python -m codes.chapters.ch06.examples.generate_ch06_audio --check
```

<a id="e05-01"></a>

#### E05-01 (Core 1 · Hand Calculation): Stepwise AR Entropy Fingerprint & Repetition-Aware Sampling

**Problem**: On a 12-step sequence `[1,2,3,4,9,5,6,5,6,5,6,5]` over $V = 16$, each step puts $p_{\max}$ on one token and splits $(1-p_{\max})/15$ across the rest: steps `0–3` healthy ($0.72$), step `4` defocused ($0.14$), steps `5–11` 2-cycle loop ($0.96$). (1) Using Eq. (5-4), hand-compute $\ln 16$, entropies at steps `0 / 4 / 8`, and alarm indices; (2) given 8-token logits `[1.2, 4.5, 2.8, 0.5, 0.1, -0.4, 2.2, 0.0]` ($T_{\mathrm{temp}}=1.0$) and trailing history `[3, 1, 1]`, apply Eq. (5-6) with $M_{\max}=2, \lambda_{\mathrm{rep}}=1.5$ to compute token `1`'s probability before and after masking.

<details><summary>Hint</summary>

Closed-form entropy for a single peak with uniform tail is $H = -p\ln p - (1-p)\ln\frac{1-p}{15}$ (`nats`); two consecutive trailing `1`s trigger the hard mask directly.

</details>
<details><summary>Key Step</summary>

$\ln 16 = \mathbf{2.7726\ \mathrm{nats}}$; entropies are **`1.3512`** (step 0), **`2.7339`** (step 4, high-entropy alarm `[4]`), and **`0.2763`** (step 8, triggering 2-gram loop alarms `[8, 9, 10, 11]`).

</details>
<details><summary>Final Answer</summary>

Pre-mask $P(1) = e^{4.5} / 123.231 = \mathbf{0.7305}$; hitting $M_{\max}=2$ sets $\tilde{z}_1 = -\infty$ so probability drops strictly to **`0.0`** (script also includes a $V=32$ cross-check).

</details>

<a id="e05-04"></a>

#### E05-04 (Core 2 · Hand Calculation): Streaming TTFA Waterfall & Protocol Calibration

**Problem**: Compute Eq. (5-7) TTFA and offline-to-streaming speedup for the four pedagogical parameterizations below, and explicitly state the boundary separating pedagogical splits from official measurements (official `Qwen3-TTS-12Hz 0.6B` = `93 + 4 = 97 ms`, `1.7B` = `97 + 4 = 101 ms`; `CosyVoice 2` = `150 ms`):

- **Qwen3-TTS-12Hz (pedagogical)**: wait `1` token (`40 tps`), `1 × 48 ms` LM, `24 ms` decode, `0 ms` OLA;
- **FireRedTTS-2**: wait `2` tokens (`40 tps`), `2 × 30 ms` LM, `22 ms` decode, `8 ms` OLA;
- **CosyVoice 2/3**: wait `2` tokens (`40 tps`), `(5 + 3) × 7.5 ms` LM, `30 ms` decode, `10 ms` OLA;
- **Offline NAR**: wait all `24` tokens (`30 tps`) plus `260 ms` ODE integration.

<details><summary>Hint</summary>

Convert text waits first: `1/40 s = 25 ms`, `2/40 s = 50 ms`, `24/30 s = 800 ms`; include CosyVoice's 3 lookahead frames in first-packet LM generation (`5 + 3 = 8` frames).

</details>
<details><summary>Key Step</summary>

The three streaming sums are `25 + 48 + 24 + 0 = 97.0 ms`, `50 + 60 + 22 + 8 = 140.0 ms`, and `50 + 60 + 30 + 10 = 150.0 ms`; note that Qwen3-TTS's official `0.6B` split is `93 ms` LM TTFP + `4 ms` causal decode.

</details>
<details><summary>Final Answer</summary>

Offline NAR totals $800 + 260 = \mathbf{1{,}060.0\ \mathrm{ms}}$, **`10.93×`** slower to start than `97.0 ms`.

</details>

<a id="e05-05"></a>

#### E05-05 (Core 3 · Hand Calculation): Masked OT-CFM Straight Path & Infilling Gradient Check

**Problem**: Given 4-frame, 2D mask $\mathbf{m}_{\mathrm{bin}} = [0, 0, 1, 1]$ and $\sigma_{\min} = 10^{-4}$: frame 2 has $\mathbf{x}_0 = [0.2, -0.6]^\top$, $\mathbf{x}_1 = [1.4, 0.8]^\top$, $\mathbf{v}_\theta = [1.0, 1.2]^\top$; frame 3 has $\mathbf{x}_0 = [-0.3, 0.4]^\top$, $\mathbf{x}_1 = [-0.8, 1.1]^\top$, $\mathbf{v}_\theta = [-0.6, 0.8]^\top$. Under Eqs. (5-9)–(5-10): (1) compute frame-2 $\psi_{0.5}$ and $\mathbf{u}_2$; (2) compute masked MSE and loss change when prompt predictions are set to `-100.0`; (3) verify analytic vs. finite-difference gradient at `(2, 0)`.

<details><summary>Hint</summary>

Active scalar count is $\|\mathbf{m}_{\mathrm{bin}}\|_1 D = 2 \times 2 = 4$, giving derivative factor $2 / 4 = 0.5$.

</details>
<details><summary>Key Step</summary>

Frame 2 gives $\psi_{0.5} = \mathbf{[0.80001,\, 0.09997]^\top}$ and $\mathbf{u}_2 = \mathbf{[1.20002,\, 1.39994]^\top}$; frame 3 gives $\mathbf{u}_3 = [-0.50003,\, 0.70004]^\top$.

</details>
<details><summary>Final Answer</summary>

Squared error sum `0.099970` divided by `4` yields **`0.024993`**; prompt perturbation delta is exactly **`0.0`**; analytic gradient `-0.10001` matches finite difference within `3.24 × 10⁻¹²`.

</details>

<a id="e05-07"></a>

#### E05-07 (Core 4 · Zero-GPU Lab): F5-TTS Sway Sampling ($s = -1.0$) Density & Low-NFE Gain

**Problem**: Compare uniform vs. Eq. (5-13) Sway Sampling ($s = -1.0$, i.e., $1 - \cos(\frac{\pi}{2}u)$) at $N = 8$: (1) hand-compute $\tau_1$ and the fraction of 7 interior nodes inside $\tau \in (0, 0.30)$; (2) run the zero-GPU lab on the wide four-vowel flow (seed `202606`, 32 trajectories) to verify 8-step Euler mean endpoint error reduction.

<details><summary>Hint</summary>

Solving $1 - \cos(\frac{\pi}{2}u) < 0.30$ yields $u < 0.5064$, placing $u = 1/8 \dots 4/8$ (4 interior nodes) inside the early window.

</details>
<details><summary>Key Step</summary>

The first step compresses from `0.125` to $1 - \cos(\pi/16) = \mathbf{0.01921}$, doubling early interior node share from `2/7` (`28.57%`) to `4/7` (**`57.14%`**).

</details>
<details><summary>Final Answer</summary>

Mean 8-step Euler endpoint error falls from `0.36503` to `0.33934`—a **`7.04%`** error reduction at zero extra NFE.

</details>

<a id="e05-08"></a>

#### E05-08 (Core 5 · Zero-GPU Lab): CFG Scale Sweep & MegaTTS 3 Dual-CFG

**Problem**: (1) Run the zero-GPU Eq. (5-15) sweep over $w_{\mathrm{cfg}} \in \{0, 1, 2, 3, 5, 8\}$ on the 40%-ambiguous 2D formant flow, recording endpoint error, energy ratio, and clipping fraction; (2) hand-compute Eq. (5-16) Dual-CFG for unconditional `[0.2, -0.1]`, text-only `[1.0, -0.4]`, and joint `[1.3, -0.9]` at $w_{\mathrm{txt}}=2.0, w_{\mathrm{spk}}=3.0$.

<details><summary>Hint</summary>

For part (2), subtract the **text-only velocity** `[1.0, -0.4]` from the joint velocity before multiplying by $w_{\mathrm{spk}} = 3.0$.

</details>
<details><summary>Key Step</summary>

Single-CFG traces a sharp U-curve: `2.6406` ($w_{\mathrm{cfg}}=0$), `0.1933` ($1$), optimal **`0.0179`** ($2$), rebounding to **`0.4990`** at $w_{\mathrm{cfg}}=8$ (`+2.58 dB` energy, **`47.06%`** clipping).

</details>
<details><summary>Final Answer</summary>

Dual-CFG velocity equals $[0.2,-0.1]^\top + 2.0[0.8,-0.3]^\top + 3.0[0.3,-0.5]^\top = \mathbf{[2.7,\, -2.2]^\top}$.

</details>

<details><summary>Extended Exercises: Remaining 13 Tiered Labs & Solutions (E05-02, 03, 06, 09–18)</summary>

<a id="e05-02"></a>

#### E05-02: Cross-Attention Monotonicity, Skip Jumps & Stutter Stall Probes

**Problem** (zero-GPU lab): On a $T_y = 12, L_{\mathrm{txt}} = 6$ Gaussian attention matrix under Eq. (5-5), compare healthy reading, word skipping, and stuttering on diagonal focus, uncovered indices, jump steps, and stall steps.

<details><summary>Final Answer</summary>

Healthy speech scores `0.9026` focus with `[]` skips; skipping flags uncovered `[2, 3]` and jump `[5]`; stuttering flags stalled steps `[5, 6, 7, 8]` (`0.7250` focus).

</details>

<a id="e05-03"></a>

#### E05-03: In-Context Continuation vs. Global Speaker Prefix Cost Arithmetic

**Problem** (hand calculation): With $L_{\mathrm{txt},p}=15, L_{\mathrm{txt},y}=20, D_p=5.0\ \mathrm{s}, D_y=4.0\ \mathrm{s}$, compute Eqs. (5-1)–(5-3) total steps and prompt shares at `75 / 25 / 12.5 Hz`, plus quadratic attention savings from switching `12.5 Hz` to $K_{\mathrm{spk}}=32$.

<details><summary>Final Answer</summary>

Total steps are `710` (`54.93%` prompt), `260`, and `147` (`4.83×` shorter than `75 Hz`); a 32-token global prefix trims length to `102`, saving `51.85%` quadratic attention.

</details>

<a id="e05-06"></a>

#### E05-06: Euler vs. Midpoint Convergence Order & Iso-NFE Audit on Curved 2D Flow

**Problem** (zero-GPU lab): Integrate the four-vowel GMM marginal OT-CFM field (Eqs. 5-11 and 5-12) at $N \in \{8, 16, 32\}$ with Euler and RK2 Midpoint; verify empirical orders and iso-`NFE = 32` accuracy ratio.

<details><summary>Final Answer</summary>

Euler RMSEs are `0.135961 / 0.070153 / 0.035787` (order `0.971`); Midpoint gives `0.005540 / 0.001456 / 0.000373` (order `1.965`), beating Euler by `12.66×` at `NFE = 32`.

</details>

<a id="e05-09"></a>

#### E05-09: MaskGCT Cosine Iterative Unmasking vs. Linear Schedule

**Problem** (hand calculation): For $L = 100, R = 8$, tabulate remaining masked counts and newly unmasked tokens per round for cosine $M_r = \mathrm{round}(100\cos(\frac{\pi r}{16}))$ vs. linear schedules.

<details><summary>Final Answer</summary>

Cosine remaining masks are `[100, 98, 92, 83, 71, 56, 38, 20, 0]`, unmasking `[2, 6, 9, 12, 15, 18, 18, 20]` (`8` tokens in rounds 1–2 vs. `38` in rounds 7–8); linear unmasks `[12, 13, 13, 12, 12, 13, 13, 12]`.

</details>

<a id="e05-10"></a>

#### E05-10: Pre-TTS Text Hygiene Sanitizer Audit

**Problem** (zero-GPU lab): Pass the raw LLM Markdown snippet in `chapter06_experiments` (heading, bold `**Qwen3-TTS**`, version `v2.5`, `15.5%`, dual currencies `$1,250.50` and `¥98.5`, date `2026-12-07`, Markdown table, bare URL `https://example.com/docs/tts`, and 3-line Python code fence) through `sanitize_pre_tts_text` and audit symbol removal and pattern hits.

<details><summary>Final Answer</summary>

All `23` unspeakable visual symbols drop to `0` (`100%` elimination), matching `1` code block, `1` URL, `1` date, `2` currencies, `1` percentage, `1` version number, and `3` Markdown layout lines cleanly into spoken prose.

</details>

<a id="e05-11"></a>

#### E05-11: Decoding `forbidden_tokens` Masking & Exact Renormalization Identity

**Problem** (hand calculation): On 6-token logits `[2.4, 1.8, 3.1, 1.5, 0.9, 1.2]` (last four are forbidden Markdown symbols, $T_{\mathrm{temp}}=1.0$), apply Eq. (5-17) and check renormalization accuracy.

<details><summary>Final Answer</summary>

Forbidden tokens hold $P_{\mathcal{F}} = 0.65532$ and drop to `0.0`; token 0 (`hello`) rises from `0.22255` to `0.64566`, matching $0.22255 / (1 - 0.65532)$ to machine precision.

</details>

<a id="e05-12"></a>

#### E05-12: Mandarin Polyphone Disambiguation & `g2pW` Candidate-Masked Softmax

**Problem** (hand calculation): (1) Assign pinyin to all 10 polyphones in the `E05-12` Mandarin benchmark sentence ("bank industry executes important reconstruction in parallel; principal feels joyful at a long concert"); (2) on 6-class logits `[-0.5, 1.4, 2.2, 0.3, 3.6, -1.0]`, compare unconstrained softmax vs. Eq. (5-18) constrained to `{1: 'xíng', 2: 'háng'}`.

<details><summary>Final Answer</summary>

The 10 readings are `háng, háng, xíng, xíng, zhòng, chóng, zhǎng, cháng, yuè, lè`; unconstrained softmax leaks `74.85%` onto illegal readings and picks `4`, whereas `g2pW` zeroes illegal mass and picks index `2` (`háng`, `69.00%`).

</details>

<a id="e05-13"></a>

#### E05-13: Hybrid Inline Pinyin Overrides for Unseen Proper Nouns

**Problem** (zero-GPU lab): Run the inline pinyin parser on the `E05-13` Mandarin brand-name string containing two inline overrides (`[chóng]` and `[zhǎng]`) and check override counts and clean display-text recovery.

<details><summary>Final Answer</summary>

Exactly `2` phoneme overrides (`chóng` and `zhǎng`) fire while stripping inline brackets to recover clean display text losslessly.

</details>

<a id="e05-14"></a>

#### E05-14: NaturalSpeech 3 Attribute Factorization Orthogonality Probe

**Problem** (zero-GPU lab): On seed `202606` ($N=128$), compute Eq. (5-19) normalized cross-correlation norm and linear ridge $R^2$ for disentangled vs. coupled embeddings.

<details><summary>Final Answer</summary>

Coupled embeddings show cross-correlation `0.3741` and mean $R^2 = 0.7590$; disentangled embeddings drop to `0.0827` and `0.0381` (`94.98%` leakage cut).

</details>

<a id="e05-15"></a>

#### E05-15: Multi-Speaker Podcast Overlap & Cross-Turn Pitch Entrainment

**Problem** (hand calculation): With S1 base `135.0 Hz`, S2 base `215.0 Hz`, $R_0 = 2.8\ \mathrm{words/s}$, and $\alpha_{\mathrm{ent}} = 0.25$, schedule 0-indexed turns 0–3: turn 0 S1 main 8 words ($\gamma=1.0$), turn 1 S2 2-word backchannel ($\gamma=1.25, \mathrm{FTO}=-700\ \mathrm{ms}$, ends before turn 0 finishes so main floor stays with S1), turn 2 S2 main 7 words ($\gamma=1.05, +220\ \mathrm{ms}$), turn 3 S1 6-word barge-in ($\gamma=1.10, -260\ \mathrm{ms}$). Compute total length, overlap ratio, and effective $f_0$ for turns 2 and 3 via Eq. (5-20).

<details><summary>Final Answer</summary>

Total length is `7,146.1 ms` with `571.4 + 260.0 = 831.4 ms` overlap (`11.63%`); effective $f_0$ is `195.0 Hz` on turn 2 (S2) and `150.0 Hz` on turn 3 (S1).

</details>

<a id="e05-16"></a>

#### E05-16: VoiceCraft Bidirectional Token Rearrangement Round-Trip

**Problem** (hand calculation & zero-GPU lab): Replace span `[3:5)` (2 frames) of a 10-frame, 4-codebook grid with 3 new frames under Eq. (5-21); report rearranged length, unedited prefix length, and restored length.

<details><summary>Final Answer</summary>

Rearranged layout `[L(3), MASK(1), R(5), MASK(1), E(2), END(1)]` has total length `13` and 10-frame bidirectional prefix; reinserting 3 new frames restores length `11` with bit-exact left/right context.

</details>

<a id="e05-17"></a>

#### E05-17: Segmentation-Free `GOP-SF` vs. Forced-Alignment GOP Under Boundary Shift

**Problem** (hand calculation & zero-GPU lab): On the 6-frame `/k/ /ae/ /t/` clip with `/k/` extended by 1 frame, hand-compute stale-window `[2, 4)` $\mathrm{GOP}_{\mathrm{FA}}$ (Eq. 5-22) and verify `GOP-SF` (Eqs. 5-23–5-24) on clean, mispronounced, and shifted cases.

<details><summary>Final Answer</summary>

Stale-window $\mathrm{GOP}_{\mathrm{FA}} = (\ln(0.04/0.82) + 0)/2 = \mathbf{-1.5102}$ (false alarm); forward–backward occupancy conservation holds to machine precision; `GOP-SF` scores `-0.01029` (clean), `-4.7633` (mispronounced `/e/`), and steady **`-0.00994`** (shifted).

</details>

<a id="e05-18"></a>

#### E05-18: TTS Reward-Hacking Audit & `FlowTTS-GRPO` vs. `DiffusionNFT` Comparison

**Problem** (hand calculation & mechanism analysis): (1) Using §5.5.1's 4D interface ($\rho = D_{\mathrm{gen}}/D_{\mathrm{ref}}$, loop count `loop`), score balanced speech (`WER 1.5% / SIM-o 0.78 / ρ=1.03 / loop=0`), a robotic hack (`0.5% / 0.35 / 1.65 / 0`), and a looping sample (`22% / 0.76 / 1.40 / 3`) under balanced `(0.45, 0.30, 0.15, 0.10)`, WER-heavy `(0.90, 0.04, 0.03, 0.03)`, and pure-WER `(1, 0, 0, 0)` weights. (2) Without deriving RL policy formulas, compare `FlowTTS-GRPO` and `DiffusionNFT` on sampling cost, high-frequency fidelity, and guardrail requirements (derivations in [Chapter 13 §13.2.4](../chapters_en/13_audio-reinforcement-learning.md#sec-13-2-4)).

<details><summary>Final Answer</summary>

(1) Balanced weights give **`0.9186`, `0.7078`, `0.6661`**; WER-heavy weights give `0.9760`, **`0.9505`**, `0.7509` (hack sits **`0.6005`** above its `0.35` weakest dimension); pure WER lets the hack (`0.9950`) beat healthy speech (`0.9850`). (2) `FlowTTS-GRPO` consumes arbitrary non-differentiable external judges at the cost of multi-step stochastic SDE noise that can soften high frequencies; `DiffusionNFT` stays in forward velocity supervision to preserve few-step distillation and crisp highs but is sensitive to reward ranking quality—both need a worst-component floor.

</details>

</details>

---

<a id="cap-05"></a>

## System Design Capstone (CAP-05): High-Concurrency Low-TTFA Zero-Shot Streaming TTS & Watermark Compliance

> **Back to Core Theory**: Review [Chapter 5 §5.1–§5.2 Streaming TTS & OT-CFM](../chapters_en/05_tts-speech-generation.md#sec-5-1) and [§5.3 Pre-TTS Text Hygiene](../chapters_en/05_tts-speech-generation.md#sec-5-3) before completing the architecture trade-offs and sizing budget.

> **Scope Note**: This is a standalone open-ended system-design capstone (separate from numbered exercises `E05-01–E05-18`). It integrates bidirectional streaming TTS, OT-CFM versus causal waveform decoding, Pre-TTS text hygiene, speaker authorization, and provenance watermarking from Chapter 5.

### Scenario & Hard Constraints

A customer-support and interactive podcast platform must deploy a zero-shot streaming TTS service handling `64` concurrent live dialogues driven by an upstream LLM emitting at $R_{\mathrm{txt}} = 40\ \mathrm{tokens/s}$:

- **Latency & Throughput Redlines**: End-to-end startup latency must satisfy `TTFA <= 180 ms`, steady-state per-stream real-time factor must stay `RTF_steady < 0.45`, and a single `A800-80GB` GPU must sustain high concurrency reliably.
- **Audio Quality, Stability & Text Hygiene**: Polyphone/heteronym mispronunciation must stay `< 0.5%`, long sessions must emit zero spoken Markdown or raw URLs, and outputs must avoid both low-entropy stutter loops and high-frequency metallic clipping.
- **Licensing & Governance Redlines**: All runtime weights must carry permissive commercial licenses (excluding `L05` non-commercial weights and `L10/L22` revenue-capped models; audit against [`ecosystem.html#tab-license`](../site_en/ecosystem.html#tab-license)), paired with voiceprint authorization checks and imperceptible provenance watermarking.

### Deliverables

1. **End-to-End Architecture & TTFA Ledger**: Diagram the full pipeline from dual-stream splitting (UI display stream vs. spoken audio stream) through Pre-TTS text hygiene (`forbidden_tokens`, WFST/PolyNorm, `g2pW` candidate masking, and inline pronunciation overrides), bidirectional streaming TTS selection (contrasting `Qwen3-TTS-12Hz` causal-conv output vs. `CosyVoice 3 0.5B-2512` chunked causal CFM; see [`HB-02 §4`](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md#sec-4)), and real-time voiceprint gating plus watermarking. Verify `TTFA <= 180 ms` using Eqs. (5-7)–(5-8).
2. **Two Production Incident Postmortems (Root Cause & Quantitative Fix)**:
   - **Incident A (TTFA Spikes to 520 ms + Harsh Metallic Distortion)**: During rollout, an engineer inserts a comma/period sentence splitter between the LLM and TTS and raises flow-matching `w_cfg` from `2.5` to `7.5` hoping to sharpen articulation. First audio stalls past half a second and users report harsh metallic clipping. Diagnose both faults mathematically and propose exact fixes.
   - **Incident B (Spoken Asterisks + Stutter Loops + Unauthorized Voice Cloning)**: When the LLM emits `**Urgent**: see https://...` and numeric tables, the TTS reads punctuation aloud and drops into a low-entropy tail stutter. Legal simultaneously mandates blocking unauthorized public-figure voice cloning. Design the closed-loop defense.

<details><summary>100-Point System Design Rubric & Reference Architecture</summary>

```text
[Upstream LLM 40 tok/s] -+-> [Display Stream: keep Markdown / JSON / tables intact]
                         +-> [Speech Stream: forbidden_tokens(-inf) + WFST/PolyNorm + g2pW candidate mask]
                                          | (buffer 2-3 tokens = 50-75 ms to start)
                                          v
[3s Authorized Voice Registry + Blocklist] -> [Bidirectional TTS: Qwen3-TTS-12Hz (Code2Wav) or CosyVoice 3 0.5B (Chunked CFM)]
                                          | (step entropy + RAS guard, causal waveform emission)
                                          v
                                   [Streaming Imperceptible Watermark + OLA Cross-Fade] -> [WebRTC / PCM Output]
```

| Grading Dimension | Points | Full-Credit Criteria |
|---|---:|---|
| **1. Engine Selection & Four-Layer License Audit** | `25` | Contrasts `Qwen3-TTS-12Hz` (Apache-2.0, ODE-free causal conv, native vLLM, `~100 ms` single-stream) against `CosyVoice 3 0.5B-2512` (Apache-2.0, 25 Hz FSQ + chunked CFM), explicitly rejecting NC/capped models (`F5-TTS` NC, closed `CosyVoice 3 1.5B`, revenue-capped `KittenTTS 2`). |
| **2. TTFA & Steady RTF Quantitative Ledger** | `25` | Applies Eqs. (5-7)–(5-8) rigorously (e.g., 2-token wait `50 ms` + initial/lookahead LM `60–70 ms` + Code2Wav/chunk decode `15–40 ms` + OLA `10 ms` = `135–170 ms <= 180 ms`), normalizing `RTF_steady` strictly by newly emitted playable duration excluding reused lookahead frames. |
| **3. Incident A Analysis (Chunking Lag & CFG Clipping)** | `20` | Shows that punctuation chunking traps $L_{\mathrm{txt\_wait}}$ at `300–500 ms` and switches to `2–5` token bidirectional interleaving; explains why $w_{\mathrm{cfg}} = 7.5$ far exceeds the `[2.0, 3.0]` corridor and drives formants past `0 dBFS`, returning to `2.0–3.0`, Dual-CFG, or CFG-free distillation. |
| **4. Incident B Analysis (Hygiene, Stutters & Compliance)** | `20` | Separates display and speech streams, masks `forbidden_tokens` to $-\infty$ with exact renormalization (Eq. 5-17), applies `g2pW` candidate masking, adds step-entropy + RAS soft penalty ($M_{\max} \ge 2$), and enforces voiceprint allow/blocklists plus streaming provenance watermarking. |
| **5. Evaluation & Anti-Hacking Governance** | `10` | Refuses cross-panel absolute MOS comparisons, separates `SIM-o` from `SIM-r`, and enforces a four-dimensional minimum guardrail during post-training alignment to block robotic WER hacking. |

</details>

---

> **If You Remember Only 3 Things & Next Chapter Navigation**
>
> 1. **Straight-Path Flow Matching & the CFG Sweet Spot**: OT-CFM replaces curved diffusion paths with straight velocity fields for few-step synthesis. Keep classifier-free guidance inside $w_{\mathrm{cfg}} \in [2.0, 3.0]$—or switch to Dual-CFG and CFG-free distillation—because higher weights push formants past `0 dBFS` into harsh clipping.
> 2. **Bidirectional Streaming TTFA & Honest Steady RTF**: First-audio latency sums text wait, first-chunk generation, vocoding, and OLA (Eq. `5-7`), so avoid full-sentence punctuation buffering that stalls playback. Always divide steady $\mathrm{RTF}$ by newly playable hop duration rather than overlapping lookahead windows (Eq. `5-8`).
> 3. **Text Hygiene, Anti-Stutter Decoding & Voiceprint Governance**: Separate display text from speech text, mask `forbidden_tokens` during decoding (Eq. `5-17`), and monitor step entropy with RAS penalties to stop repetition loops. Pair zero-shot cloning with speaker verification, imperceptible watermarking, and `SIM-o` over `SIM-r` to prevent vocoder-coloration bias.
>
> **Next Chapter Navigation**: With single-stream listening (Chapter 4) and speaking (Chapter 5) closed end to end, unifying hearing, speech, and vision inside one backbone introduces multi-codebook scheduling, cross-modal clocks, and long-context KV limits. Advance to **[Chapter 6: Multi-Stream Autoregressive & Unified Omni Architectures](../chapters_en/06_multistream-omni-architectures.md)** to master early fusion, Thinker–Talker decoupling, 3D TMRoPE wall clocks, and hybrid linear recurrence.

---
