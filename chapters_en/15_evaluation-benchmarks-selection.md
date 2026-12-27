# Chapter 15 · Datasets, Quantitative Benchmarks, Evaluation Red Lines & System Selection

🌐 [简体中文](../chapters/15_evaluation-benchmarks-selection.md) ｜ **English**

> **Estimated reading time**: Core track (§15.1–§15.6) takes ~**40 min**; including blind-arena statistics, debiased $\mathrm{FAD}_\infty$ (§15.7), and hands-on labs takes ~**65 min**.
>
> **Skip-to-Audio-Delta (for LLM engineers)**: Four evaluation habits that work reliably for text LLMs break down when copied directly to speech and omni launches:
>
> 1. **Text normalizers hide fatal reversals**: Stripping punctuation makes *"No, wire five hundred"* and *"No wire, five hundred"* score a fake `0%` WER, while one-sided normalization invents `+68 pp` ghost errors.
> 2. **Absolute MOS drifts and proxies invert**: Swapping reference audio shifts one system's absolute MOS by `0.8` points, and UTMOS ranks bland synthetic voices above natural human speech in the near-human zone.
> 3. **An MIT code license does not clear commercial use**: Speech stacks carry four stacked license layers—code, weights, training corpora, and hidden inference dependencies—where one non-commercial dataset vetoes the entire system.
> 4. **Accuracy is only one of three axes**: Acoustic fidelity, semantic intelligence, and interactive latency form a 3D Pareto frontier. Filter hard constraints first, then pick your corner of that 3D space.

Over the previous fourteen chapters, we built, aligned, and optimized omni speech models from H100 clusters down to smartphones. In speech engineering, however, **a distorted benchmark is more dangerous than no benchmark at all**. This chapter opens with **five real review-room post-mortems**, then builds a complete defense covering anti-contamination splits, objective metric kernels, a unified 3D Pareto coordinate system, four-layer license auditing, and hard-constraint selection:

1. **Incident 1 · Normalizer fabricates a `0%` perfect score ([§15.3.2](#sec-15-3-2))**: A banking caller says *"No, wire five hundred"*, and the model transcribes *"No wire, five hundred"*—the exact opposite instruction. Whisper's normalizer strips commas and awards **`0.00%` WER**; conversely, normalizing only the hypothesis explodes the score by **`+68 pp`**.
2. **Incident 2 · `SIM-r` coloration beats the true winner ([§15.3.3](#sec-15-3-3))**: A lossy codec strips away half the speaker's real voice yet re-encodes the reference too. Shared electronic coloration lets the worse model beat a high-fidelity rival by **`+0.06`** on `SIM-r`.
3. **Incident 3 · An MIT shell hides NC training data ([§15.5](#sec-15-5))**: A repository displays an MIT badge at the root, yet legal review uncovers non-commercial `Emilia` shards in pretraining or NC dependencies like `InsightFace` and `MuQ-MuLan`, blocking launch overnight.
4. **Incident 4 · Small-sample FAD kills a strong candidate ([§15.7.3](#sec-15-7-3))**: Computing naive Fréchet Audio Distance on just `40` clips inflates the score by over **`200%`** from finite-sample variance alone, rejecting a superior checkpoint.
5. **Incident 5 · Celebrating coin-flip noise in blind arenas ([§15.7.1](#sec-15-7-1))**: A team claims first place after leading by a dozen Elo points across 600 pairwise votes—ignoring a ~90-point 95% confidence interval wider than random coin-flip jitter.

All 88 corpora/benchmarks, live seven-track leaderboards, commercial API pricing, and the `L01–L29` license ledger live in the [**Ecosystem Dashboard (`ecosystem.html`)**](../site_en/ecosystem.html#tab-sota), handbook [**`HB-06 §1`**](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-1), and snapshot [`2026-12.json`](../reports/snapshots/2026-12.json). Zero-GPU Python kernels live in [`chapter14_experiments.py`](../codes/chapters/ch14/chapter14_experiments.py), paired with [**Sim-12: WER/CER/MER Normalization Trap Lab**](../assets/readme/lab/sim12_wer_cer_mer_diff.html?lang=en).

### Core Notation Quick Reference

| Symbol | Engineering Role | Unit / Typical Range |
|---|---|---|
| $\rho_{\mathrm{conf}},\; \mathbf{P}_\perp$ | Device-label confounding correlation and within-class orthogonal deconfounding projector | $[0.5,1)$, symmetric idempotent |
| $T_{\mathrm{compute}},\; D_{\mathrm{hop}},\; L_{\mathrm{la}},\; L_{\mathrm{algo}}$ | Per-step compute time, audio hop length, lookahead frames, and algorithmic latency floor | `ms`, `ms`, non-neg int, `ms` |
| $N_C,\; N_S,\; N_D,\; N_I,\; N$ | Edit-distance correct, substitution, deletion, insertion counts, and reference length | non-neg ints ($N_C+N_S+N_D=N$) |
| $\pi \in \mathfrak{S}_K,\; \Delta_{\mathrm{tol}}$ | Minimum-cost speaker permutation and `tcpWER` timestamp collar | $K!$ permutations, `s` |
| $\beta_{\mathrm{col}},\; \mathrm{SIM\text{-}o},\; \mathrm{SIM\text{-}r}$ | Codec coloration strength, similarity to original reference vs. resynthesized reference | $\beta_{\mathrm{col}}\ge 0$; $[-1, 1]$ |
| $r_{m,l}(\mathcal{P}),\; R_{\mathrm{sys}}$ | Component-layer license risk and fail-closed system-wide veto score | $\{0:\mathrm{PASS},\; 1:\mathrm{WARN},\; 2:\mathrm{BLOCK}\}$ |
| $g_r(x) \le 0,\; \mathcal{F},\; x \prec y,\; \mathcal{P}^*$ | Hard constraint, feasible set, strict dominance, and Pareto frontier | scalar inequalities, sets |
| $\beta_i,\; R_i,\; \mathrm{FAD}_\infty$ | Bradley–Terry log-strength, 400-scale Elo rating, and $1/n$-debiased audio distance | real, Elo points, $\ge 0$ |

---

<a name="sec-15-1"></a>

## 15.1 Anti-Contamination Splits, Triple-Isolation & Device Deconfounding

<a name="sec-15-1-1"></a>

### 15.1.1 Five Contamination Audits, Triple-Isolation & Within-Class Orthogonal Deconfounding

A gleaming benchmark score often reflects text memorization, audio leakage from pretraining, or microphone noise shortcuts. Before admitting any test set, run five contamination checks (large-scale corpus deduplication lives in [Chapter 11](11_data-engineering-and-multimodal-pretraining.md); all 88 corpora are cataloged in [`HB-06 §1`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-1)):

| Contamination Type | Tell-Tale Symptom & Examples | First Audit Action |
|---|---|---|
| **1. Text/TTS shortcut** | Zeroing audio still answers `85%` correctly (`VoiceBench`, `OpenAudioBench`) | Run text-only vs. native-audio ablation to measure net acoustic gain |
| **2. Train-test acoustic overlap** | Public sets shine while private calls collapse (`LibriSpeech` leakage) | Run MinHash discrete-token deduplication and acoustic fingerprint checks |
| **3. External link rot** | Video-linked sets lose `15%–25%+` clips per year (`AudioSet`, `VGGSound`) | Pin a local frozen snapshot, report live $N$, and re-run baselines |
| **4. Mixed-shard NC contagion** | Bulk downloads pull in non-commercial slices (original `Emilia`, `WavCaps` BBC) | Enforce shard-level allowlists (e.g. clean CC-BY-4.0 `Emilia-YODAS`) |
| **5. Device & cohort confounding** | Random split hits AUC `> 0.85`, then drops below `0.50` on a new phone | Enforce **triple-isolation splits** + **within-class orthogonal deconfounding** |

#### Universal Acoustic Evaluation Law: Triple-Isolation & Within-Class Orthogonal Deconfounding

Device confounding is not limited to clinical acoustics; it plagues speech emotion, accent, spoof detection, and industrial diagnostics alike. Whenever positive clips mostly come from Phone A in a quiet room and negative clips come from Phone B in a noisy lobby, a classifier can hit `0.86–0.98` AUC solely by recognizing microphone response and noise floor. On a balanced or device-swapped test set, AUC collapses to chance—or flips to `0.11` (see the clinical reproduction in [Chapter 20 §20.1.4 `E20-03`](20_clinical-neuro-and-scientific-acoustics.md#sec-20-1-4)).

Blocking this shortcut requires two mandatory controls:

1. **Speaker, device, and site triple-isolation**: Never split recordings randomly by clip. Partition train, validation, and test splits strictly disjoint across **speaker ID, recording hardware model, and collection site/room**, and always compare against a metadata-only baseline (device, age, gender) to prove genuine acoustic lift.
2. **Within-class orthogonal deconfounding ("erase the device shadow, keep the signal")**: Suppose acoustic features $\mathbf{x} \in \mathbb{R}^D$ mix true signal with hardware offset. Never subtract the global mean of Device 1 minus Device 0. When device correlates strongly with the class label (e.g. $\rho_{\mathrm{conf}} = 0.90$), the global mean difference tilts toward the label axis and erases real signal. Instead, compute the device shift **inside each class $y = c$**, average across classes to isolate the pure unit device direction $\hat{\mathbf{u}}_{\mathrm{dev}}$, and project out only that shadow:

$$
\mathbf{v}_{\mathrm{within}} = \frac{1}{2}\sum_{c \in \{0, 1\}}\bigl(\boldsymbol{\mu}_{d=1,y=c} - \boldsymbol{\mu}_{d=0,y=c}\bigr), \qquad \hat{\mathbf{u}}_{\mathrm{dev}} = \frac{\mathbf{v}_{\mathrm{within}}}{\|\mathbf{v}_{\mathrm{within}}\|_2}, \qquad \tilde{\mathbf{x}} = \mathbf{P}_\perp \mathbf{x} = \mathbf{x} - \bigl(\hat{\mathbf{u}}_{\mathrm{dev}}^\top \mathbf{x}\bigr)\hat{\mathbf{u}}_{\mathrm{dev}}
$$

where $\boldsymbol{\mu}_{d,y}$ is the mean feature vector for device $d$ and class $y$, $\mathbf{v}_{\mathrm{within}}$ and $\hat{\mathbf{u}}_{\mathrm{dev}}$ are the within-class device offset and its unit vector, $\mathbf{P}_\perp = \mathbf{I} - \hat{\mathbf{u}}_{\mathrm{dev}}\hat{\mathbf{u}}_{\mathrm{dev}}^\top$ is the orthogonal complement projector, and $\tilde{\mathbf{x}}$ is the deconfounded feature. A 2D toy shows why global subtraction fails. Let the horizontal axis carry true signal $[1, 0]^\top$ and the vertical axis carry device bias $[0, 3]^\top$. If Device 1 is `90%` positive and Device 0 is `90%` negative, global subtraction estimates the tilted vector $[0.8, 3.0]^\top$—subtracting it destroys **`80%`** of the horizontal target coordinate, and even unit orthogonal projection discards `6.6%` of signal energy while leaking reverse device bias. Within-class subtraction cancels the label inside each class, recovers pure vertical $[0, 3]^\top$, flattens only device bias, and restores cross-device generalization.

<a name="sec-15-1-2"></a>

### 15.1.2 Dual-Track Audition Policy: Real Masters + Shared Export Gain

Both subjective and objective listening tests follow a **dual-track rule**. Apply controlled single-factor degradations to real human speech and acoustic masters whenever possible (preserving natural harmonics and sibilants), reserving synthetic probes for isolating pure physics. Crucially, **every clip in a comparison group must share one explicit export gain**. Per-file peak normalization silently erases loudness drops and clipping artifacts. The repository's complete real-voice and comparison audio ledger lives in [Overview `00_overview.md`](00_overview.md) and [`THIRD_PARTY_EN.md`](../codes/chapters/ch00/THIRD_PARTY_EN.md).

---

<a name="sec-15-2"></a>

## 15.2 Four Audio Evaluation Red Lines & Eight-Element Reporting

<a name="sec-15-2-1"></a>

### 15.2.1 The Eight-Element Reporting Contract & 30-Second Audit

An isolated benchmark number without its evaluation protocol is almost impossible to interpret safely. Every quantitative audio claim therefore needs **eight disclosure elements** before it enters a launch review. First, document the dataset and exact split version, task setup (zero-shot vs. fine-tuned, subtitles on/off, thinking budget), model causality and lookahead, and the exact metric plus text-normalization script. Second, pair those with a matched baseline, statistical aggregation ($N$ and 95% CI), hardware SKU with concurrency $C$ and latency context, and a primary source or date stamp. Checking those eight items catches distorted comparisons in half a minute:

| Claimed Scorecard Metric | Candidate X | Baseline Y | 30-Second Audit Verdict |
|---|---:|---:|---|
| **MMAU audio reasoning** | `76.8%` (`v05.15.25`) | `71.4%` (original) | Breaks Element 1: revised split sits `5–6 pp` higher by construction |
| **Speaker similarity** | `0.86` (`SIM-r`) | `0.79` (`SIM-o`) | Breaks Guardrail 2: `SIM-r` adds codec coloration bonus; compare only `SIM-o` |
| **Video-MME understanding** | `78.5%` (`w/ sub`) | `72.0%` (`w/o sub`) | Breaks Element 2: subtitles leak a text shortcut invalid for audio-visual tests |
| **6-stream streaming RTF** | `0.28` (`/ 320 ms` win) | `0.82` (`/ 80 ms` hop) | Breaks Guardrail 3: dividing by 4× window hides true overload `RTF = 1.14` |

<a name="sec-15-2-2"></a>

### 15.2.2 Four Non-Negotiable Audio Evaluation Guardrails

![Figure 128: Visual proof of the four audio evaluation guardrails and the eight-element reporting foundation](../figures_en/fig128_concept_four_eval_redlines.png)

**Reading Figure 128**: The top row exposes `+0.83` cross-panel MOS drift, high-MOS UTMOS inversion, and `52%` LLM-judge order flips. Bottom-left shows the 4× window-length RTF illusion, and bottom-right locks in the mandatory tone, emotion, and sibilant artifact probes.

- **Guardrail 1 · Never compare absolute MOS across different listening panels**: One dish scores `3.8` on a table of instant noodles and `3.0` on a table of Michelin courses—only the raters' mental anchor changed (`E15-05` produces a **`+0.83`** phantom gap for the exact same audio). Use same-panel paired **CMOS** differences (canceling each rater's personal bias $b_u$, cutting 95% CI half-width to `±0.09` with 30 listeners) or ITU-R BS.1534-3 **MUSHRA** with a hidden reference and `3.5 / 7.0 kHz` low-pass anchors.
- **Guardrail 2 · Proxy scores and LLM judges never replace human blind listening**: In the near-human zone (`MOS > 4.1`), `UTMOS` favors flat, monotone voices and ranks real expressive speech last (§15.7.2). Cross-model voice cloning must use `SIM-o`. Audio LLM judges also suffer severe text hijacking and position bias: when an angry voice snarls *"I am so happy"*, **`84%`** of judge verdicts follow the transcript, and swapping A/B playback order flips **`52%`** of ties (`E15-07`). Always run order-swapped passes anchored by human spot checks.
- **Guardrail 3 · Separate `streaming`, `strictly causal`, and hop-normalized `RTF`**: Real-time factor must divide step compute time $T_{\mathrm{compute}}$ by new-audio hop $D_{\mathrm{hop}}$, never sliding window $D_{\mathrm{win}}$ (recalling Chapter 1 Eq. `(1-6)`, `E15-09`):

$$
\mathrm{RTF}_{\mathrm{hop}} = \frac{T_{\mathrm{compute}}}{D_{\mathrm{hop}}}, \qquad \mathrm{RTFx}_{\mathrm{hop}} = \frac{1}{\mathrm{RTF}_{\mathrm{hop}}}
$$

where $T_{\mathrm{compute}}$ is effective step time at declared hardware and concurrency $C$, and sustained real-time operation requires $\mathrm{RTF}_{\mathrm{hop}} \le 1$. Next compute the algorithmic framing latency floor (the `+1` reflects collecting the current chunk before inference begins, even at zero lookahead):

$$
L_{\mathrm{algo}} = D_{\mathrm{hop}}\,(1 + L_{\mathrm{la}}) \tag{15-1}
$$

where $L_{\mathrm{la}}$ is lookahead frames (`0` for strictly causal models) and $L_{\mathrm{algo}}$ is minimum algorithmic latency. A 75%-overlap window (`320 ms` window, `80 ms` hop, `2`-frame lookahead) taking `91 ms` at 6 streams has true $\mathrm{RTF}_{\mathrm{hop}} = 91/80 = \mathbf{1.14} > 1$ (accumulating `137.5 ms` backlog every second, with `240 ms` non-causal latency). Dividing by `320 ms` fabricates a fake `0.28` real-time reading.

- **Guardrail 4 · Quantization and low-bitrate releases must pass three artifact probes**: Flat WER does not mean intact audio (Chapter 14 showed Qwen2-Audio 6-bit held translation flat while dropping emotion `-3.71 pp`, and full-INT4 vocoders rang with metallic buzz). Always check pitch $f_0$, emotion, and 4–8 kHz sibilants—audition Chapter 14's [FP32 reference](../codes/chapters/ch13/audio/ch13_ref_fp32_speech.wav) vs. [full-INT4 buzz](../codes/chapters/ch13/audio/ch13_vocoder_full_int4_buzz.wav), and [`W4A8` safe](../codes/chapters/ch13/audio/ch13_encoder_w4a8_fricative_clean.wav) vs. [`W4A4` smeared sibilants](../codes/chapters/ch13/audio/ch13_encoder_w4a4_fricative_degraded.wav).

---

<a name="sec-15-3"></a>

## 15.3 Objective Metric Kernels: Normalizer Traps, `3-4-5` `SIM-r` Geometry & `pass^k`

<a name="sec-15-3-1"></a>

### 15.3.1 Minimum Edit Distance WER / CER / MER & Multi-Speaker cpWER / tcpWER

Dropping one leading word shifts every subsequent index under naive alignment. Minimum edit distance (Levenshtein dynamic programming) finds the minimum-cost sequence of matches ($N_C$), substitutions ($N_S$), deletions ($N_D$), and insertions ($N_I$), obeying two exact length conservation identities (`E15-01`, `E15-03`):

$$
N_C + N_S + N_D = N, \qquad N_C + N_S + N_I = M, \qquad \mathrm{WER} = \frac{N_S + N_D + N_I}{N} \tag{15-2, 15-3, 15-4}
$$

where $N$ and $M$ are reference and hypothesis token lengths. Before scaling to long transcripts, walk through a `4×4` dynamic-programming integer grid comparing reference `"I really love music"` ($N=4$) against hypothesis `"I love music now"` ($M=4$). Whenever two tokens match, copy the top-left diagonal $D[i-1,j-1]$; otherwise take the minimum of top-left (substitution), top (deletion), and left (insertion) plus `1`:

| Reference \ Hypothesis | `∅` | `I` | `love` | `music` | `now` | Backtrace Step & Operation |
|---|---:|---:|---:|---:|---:|---|
| **`∅`** | **`0`** | `1` | `2` | `3` | `4` | Origin `(0,0)` |
| **`I`** | `1` | **`0`** | `1` | `2` | `3` | `(1,1)` match `"I"` ($N_C=1$) |
| **`really`** | `2` | **`1`** | `1` | `2` | `3` | `(2,1)` move down: **delete `"really"`** ($N_D=1$) |
| **`love`** | `3` | `2` | **`1`** | `2` | `3` | `(3,2)` match `"love"` ($N_C=2$) |
| **`music`** | `4` | `3` | `2` | **`1`** | **`2`** | `(4,3)` match `"music"` → `(4,4)` **insert `"now"`** ($N_I=1$) |

Verify both conservation identities: $N_C=3,\ N_S=0,\ N_D=1,\ N_I=1$ satisfies $3+0+1=4=N$ and $3+0+1=4=M$, yielding edit distance `2` and $\mathrm{WER} = (0+1+1)/4 = \mathbf{50.0\%}$. Likewise, comparing 6-word `["turn","on","living","room","warm","lights"]` against `["turn","off","living","warm","white","lights"]` gives $N_C=4$, $N_S=1$ (`on→off`), $N_D=1$ (`room`), and $N_I=1$ (`white`), conserving $4+1+1=6=N$ for $\mathrm{WER} = 3/6 = \mathbf{50.0\%}$. Because $\mathrm{WER} - 1 = (N_I - N_C)/N$, **error rate has no `100%` ceiling**: silence-loop hallucination with $N_I > N_C$ exceeds `100%` (8 extra words on a 2-word reference yields `400%`). Character-script languages use **CER**, while mixed Chinese–English speech uses **MER** (per character for CJK, per word for Latin words and digits).

To test whether a `0.3 pp` ASR gain is statistically significant, **never run a per-utterance $t$-test** (utterance lengths vary widely and zero-error sentences skew heavily). Use **Paired Bootstrap** resampling (10,000 paired draws of word-weighted $\Delta\mathrm{WER}$; require the 95% CI to exclude `0`), or NIST `MAPSSWE` for long meetings.

In multi-speaker meetings, predicted speaker cluster IDs arrive in an arbitrary order. To score them fairly, **cpWER** runs the Hungarian algorithm over all $K!$ speaker permutations to find the minimum error sum. Adding a timestamp collar $\Delta_{\mathrm{tol}}$ yields **tcpWER** (for example, `5 s` in CHiME-8; in `E15-04`, raw track mismatch inflates error to `72%`, while optimal matching recovers the true `4.0%`):

$$
\mathrm{cpWER} = \frac{\min_{\pi \in \mathfrak{S}_K} \sum_{s=1}^{K} \mathrm{Edit}\!\left(R_s,\, H_{\pi(s)}\right)}{\sum_{s=1}^{K} |R_s|}, \qquad
\mathrm{tcpWER}(\Delta_{\mathrm{tol}}) = \frac{\min_{\pi \in \mathfrak{S}_K} \sum_{s=1}^{K} \mathrm{Edit}_{\Delta_{\mathrm{tol}}}\!\left(R_s,\, H_{\pi(s)}\right)}{\sum_{s=1}^{K} |R_s|} \tag{15-5}
$$

where $K$ is speaker count, $R_s$ and $H_{\pi(s)}$ are reference speaker $s$ and matched hypothesis track, $\pi \in \mathfrak{S}_K$ searches all speaker permutations, and $\Delta_{\mathrm{tol}}$ is the allowed timestamp tolerance.

<a name="sec-15-3-2"></a>

### 15.3.2 Incident 1 Post-Mortem: Five Whisper Normalizer Traps & Sim-12 Lab

Recall **Incident 1**: a banking customer says *"No, wire five hundred"*, and the model outputs *"No wire, five hundred"*. The transaction flips from approved to canceled, yet Whisper's text normalizer strips commas, turns both strings into `"no wire five hundred"`, and logs **`0.00%` WER**.

Whisper's English normalizer triggers five recurring production distortions: (1) **ITN masking** (`"$500"` vs. `"five hundred dollars"`); (2) **punctuation blindness** (as above); (3) **whitespace tokenization merging unspaced CJK characters** in code-switched speech; (4) **asymmetric normalization** (cleaning only the hypothesis, not the reference); and (5) **hallucination loops blowing up micro-averaged WER**.

![Figure 65: Five Whisper text normalizer traps and code-switched MER measurement bias](../figures_en/fig65_ch13_wer_normalizer_bias.png)

**Reading Figure 65**: In panel `(a)`, five English utterances with one genuine error (`Boston → Austin`, true `3.03%`) score `62.5%` unnormalized, return to **`3.03%`** under matched bilateral cleaning, and explode to **`71.9%`** (`+68.8 pp` ghost error) when normalized on one side only. Panel `(b)` dissects a 6-unit code-switched prompt (`4` Chinese characters + `2` English words) where `Whisper` is misrecognized as `WavLM`: whitespace WER glues the characters into 3 chunks (`33.3%`), pure CER penalizes every Latin letter (`50.0%`), and only standard **MER** (`1/6`) reports the true **`16.7%`**. Always lock one idempotent script $\mathcal{N}(\mathcal{N}(x)) = \mathcal{N}(x)$ on both sides and report raw plus normalized scores.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim12_wer_cer_mer_diff.html?lang=en&embed=1" data-sim-title="Sim-12 Live Kernel Lab: Code-Switched WER / CER / MER Normalization Traps & True Levenshtein Diff">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-12 Live Kernel Lab — Code-Switched WER / CER / MER Normalization Traps &amp; DP Alignment
      <span class="sim-embed-sub">4 built-in presets, 6 idempotent normalizer toggles, and the single-sided mismatch toggle (sw_asymmetric) to reproduce and fix the +68 pp ghost WER</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/sim12_wer_cer_mer_diff.html?lang=en">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-15-3-3"></a>

### 15.3.3 Incident 2 Post-Mortem: A `3-4-5` Right Triangle Exposes `SIM-r` Coloration

How can a lossy codec beat a high-fidelity rival on `SIM-r`? Skip high-dimensional hyperspheres and draw a schoolbook **`3-4-5` right triangle**:

- **Due north (vertical leg `4`)** is true speaker identity $\mathbf{u}_s$.
- **Due east (horizontal leg `3`)** is the codec's shared electronic coloration $\mathbf{c}$.
- **The hypotenuse (length $\sqrt{4^2 + 3^2} = 5$)** is the colored generated voice vector.

Now compute both similarity metrics. Comparing the colored hypotenuse against the uncolored due-north **original reference** (**`SIM-o`**) gives adjacent over hypotenuse: **`4 / 5 = 0.80`**, honestly penalizing codec distortion. Passing the reference through the exact same lossy codec (**`SIM-r`**) tilts the reference onto the exact same `3-4-5` hypotenuse! Both vectors now point at `0°` separation, inflating cosine similarity to a fake **`5 / 5 = 1.00`**.

Adding an orthogonal content component $\eta \mathbf{v}_1$ gives the exact 3D formulas for `SIM-o` and `SIM-r` (`E15-06`; the full codec-coloration rationalization proof sits in [Appendix C §23.3.2](23_appendix-advanced-math.md#sec-23-3-2)):

$$
\mathrm{SIM\text{-}o} = \mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{ref}} = \frac{\gamma}{\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}}, \qquad
\mathrm{SIM\text{-}r} = \mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{resyn}} = \frac{\alpha\gamma + \beta_{\mathrm{col}}^2}{\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}\,\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}} \tag{15-6, 15-7}
$$

where $\mathbf{e}_{\mathrm{ref}}, \mathbf{e}_{\mathrm{resyn}}, \mathbf{e}_{\mathrm{gen}}$ are unit embeddings of original reference, resynthesized reference, and generated audio, $\alpha, \gamma$ weight true timbre, $\eta$ weights new utterance content, and $\beta_{\mathrm{col}}$ is codec coloration strength. Notice the extra **$+\beta_{\mathrm{col}}^2$** term in `SIM-r`'s numerator: even when real speaker identity vanishes ($\alpha, \gamma \to 0$), `SIM-o` faithfully drops to `0`, while `SIM-r` still scores **`0.78`** from shared electronic buzz alone. In `E15-06`, clean System A beats colored System B on `SIM-o` (`0.79` vs. `0.60`), yet switching to `SIM-r` hands B a `+0.26` bonus that vaults it to **`0.86`** past A (`0.79`). **Rule: always use `SIM-o` across models or codecs; restrict `SIM-r` strictly to ablations inside one fixed codec.**

![Figure 15-SVG-1: Geometric view of SIM-o vs. SIM-r coloration inversion on the unit hypersphere](../figures_en/svg/svg_ch15_sim_sphere_bias.svg)

![Figure 66: Three audio evaluation guardrails: cross-panel MOS drift, UTMOS rank inversion, and SIM-r coloration reversal](../figures_en/fig66_ch13_proxy_vs_human_mos.png)

**Reading Figures 15-SVG-1 and 66**: Figure 15-SVG-1 visualizes how codec axis $\mathbf{c}$ bends the resynthesized reference toward the distorted sample, collapsing their angle. Figure 66 places cross-panel MOS drift (`+0.83`), near-human UTMOS inversion ($\rho = -1.00$ on Top-4), and `SIM-r` reversal side by side on one evidence wall.

<a name="sec-15-3-4"></a>

### 15.3.4 Full-Stack Objective Metric Scale & Repeat Reliability $\mathrm{pass}^k$

| Metric Family | Key Metrics & Direction | Practical Engineering Scale | Best Use & Core Blind Spot |
|---|---|---|---|
| **Full-reference signal** | SI-SDR ($\uparrow$), PESQ-WB ($\uparrow$), STOI ($\uparrow$) | `PESQ > 3.2` clear; `STOI > 0.90` intelligible; `SI-SDR > 20 dB` transparent | Codecs & SE; generative phase resynthesis invalidates raw SI-SDR |
| **Reference-free perceptual** | UTMOS/v2, DNSMOS, Audiobox-Aesthetics ($\uparrow$) | `UTMOS > 4.1` enters inversion zone; `Audiobox > 7.5` strong | Coarse triage; pair with blind human listening near human quality |
| **Distributional & sync** | `fadtk` $\mathrm{FAD}_\infty$ ($\downarrow$), CLAP ($\uparrow$), TTSDS2 ($\uparrow$), DeSync ($\downarrow$) | `DeSync < 0.4 s` tight AV lock; always check $\mathrm{FAD}_\infty$ fit $R^2$ | Music/SFX realism & AV sync; CLAP misses temporal event order |
| **Full-duplex & agentic** | TOR/FIR ($\downarrow$), stop latency ($\downarrow$), $\mathrm{pass}^k$ ($\uparrow$) | `0.8` single-try drops to `0.41` at `k=4`; report p50 + p95/p99 | Live agents & tool calls; separate independent calls from turns |

Following $\tau$-bench, a task passes $\mathrm{pass}^k$ only when all $k$ independent end-to-end runs succeed (`E15-08`):

$$
\mathrm{pass}^k = p^k \tag{15-8}
$$

where $p \in [0,1]$ is single-call task success probability. When aggregating across $N$ tasks, **raise each task's rate to power $k$ before averaging** ($N^{-1}\sum_i p_i^k$). Averaging first then exponentiating severely understates reliability (one `1.0` task and one `0.0` task have true $\mathrm{pass}^4 = 0.50$, not `0.5^4 = 0.06`).

---

<a name="sec-15-4"></a>

## 15.4 Leaderboard Forensics & the Unified 3D Pareto Coordinate System

Live leaderboards and cloud prices shift every quarter, so freezing six fast-aging leaderboard tables into prose would mislead readers within months. Instead, **the remaining six tracks, seven saturated legacy baselines, and live API pricing tables live in [`ecosystem.html#tab-sota`](../site_en/ecosystem.html#tab-sota) and [`HB-06 §2.1`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-2-1)**. Here we focus on two skills that never go stale: a four-step forensic audit of **Open ASR**, followed by the **unified 3D Perceptual × Semantic × Interactive Latency Pareto space** spanning all six paradigms A–F.

<a name="sec-15-4-1"></a>

### 15.4.1 Leaderboard Forensics: Auditing Open ASR Classic 8-Set vs. 2026 `URGENT24` 9-Set

Hugging Face's Open ASR Leaderboard has three **mutually incomparable** editions: Classic 8-set (`arXiv:2510.06961`, single A100), June-2026 7-set (dropping TED-LIUM), and December-2026 9-set (adding noisy `URGENT24` plus two private splits, with H200 RTFx timed only on the 7 public splits). Five active pillars show how to read cross-edition tables safely:

| Active ASR Pillar (Size) | Classic 8-Set ($\downarrow$) | 2026 9-Set ($\downarrow$) | `URGENT24` ($\downarrow$) | RTFx ($\uparrow$, hardware pinned) | License & Positioning |
|---|---:|---:|---:|---:|---|
| **Cohere Transcribe 2** (`2.0B` / Nano) | N/A | **`4.97`** / `5.77` | **`6.77`** / `9.82` | H200 `8,718` / **`20,472`** | Apache-2.0; noisy-speech frontier |
| **Qwen3-ASR-1.7B** (AuT + LLM) | N/A | `6.15` | `9.93` | H200 `836` | Apache-2.0; 30 langs + 22 dialects |
| **Granite 5.0 TurboCTC** (`470M`) | N/A | `7.41` | `11.79` | H100 `13,715` / H200 `21,435` | Apache-2.0; ultra-fast non-AR CTC |
| **Parakeet-TDT-0.6B** (`v2` / `v3`) | `6.05` / `6.32` | N/A / `6.95` | N/A / `11.50` | A100 `3,386` / H200 v3 `14,320` | CC-BY-4.0; Classic 8-set speed leader |
| **Whisper-large-v3** (`1.55B` anchor) | `7.44` | `8.24` | `13.73` | A100 `145.5` / H200 `471` | MIT; 99-language cross-edition anchor |

**Four-step forensic routine (for any audio leaderboard)**: Start by checking the shared anchor: `Whisper-large-v3` rises from `7.44%` (8-set) to `8.24%` (9-set, `+0.80 pp`), proving you can never subtract numbers across editions. Next, respect every `N/A` cell and compare models strictly within columns where both have measured readings. Third, verify hardware and batch size: A100 Classic 8-set leaders are `Canary-Qwen-2.5B` (`5.63%`) and `Parakeet v2` (`6.05%`), so never pit H100 batch-128 throughput against A100 batch-1. Finally, switch to dedicated suites for non-English and frontier tracks—use AISHELL-2 / SpeechIO for Mandarin (`FireRedASR2S` / `Qwen3-ASR`), and check [`ecosystem.html#tab-sota`](../site_en/ecosystem.html#tab-sota) for live audio reasoning, duplex, TTS, codec, AV, and anti-spoofing boards.

> **Case-07 · Six Flagship Benchmark Sample Cards × Auto-Judge Anti-Gaming Guardrails**
>
> Before signing off on a release, pull one concrete audio probe from each of the six tracks below and verify that your automated judge catches the matching failure mode:
>
> | Flagship Benchmark & Track | Concrete Sample Prompt & Repo Audio Probe | Primary Auto-Judge Metric & Anti-Gaming Guardrail |
> |---|---|---|
> | **1. Open ASR / AISHELL-2 (Transcription)** | `3.2 s` natural cafe speech sample: [`hero_en_cafe_clean_3200ms.wav`](../assets/audio/v2/hero/hero_en_cafe_clean_3200ms.wav) | Report raw + bilateral idempotent WER/MER and Paired Bootstrap; prevent punctuation stripping from faking `0%` |
> | **2. Seed-TTS-Eval / CV3-Eval (Zero-Shot TTS)** | Clean female reference master: [`zh_female_clean.wav`](../assets/audio/real_voice/downloaded/zh_female_clean.wav) | Cross-model ranking requires **`SIM-o`** + same-panel CMOS; ban `SIM-r` codec coloration across stacks |
> | **3. DEAF / MMAU-Pro (Paralinguistic QA)** | Literal praise spoken with ironic tone: [`sarcasm_en_ironic.wav`](../assets/audio/v2/scenes/sarcasm_en_ironic.wav) | Enforce order-swapped AudioJudge + zeroed-audio ablation; block `84%` text hijacking and `52%` order flips |
> | **4. Full-Duplex-Bench v2/v3 (Full Duplex)** | Stereo real-time barge-in and yield clip: [`duplex_bargein_yield_stereo.wav`](../assets/audio/v2/scenes/duplex_bargein_yield_stereo.wav) | Track takeover rate TOR, stop latency, and hop-normalized $\mathrm{RTF}_{\mathrm{hop}}$; ban `4×` window-length under-reporting |
> | **5. Silence Hallucination & Audio Scenes (CHiME / AudioCaps)** | Silence-loop trigger [`ch05_silence_halluc_trigger.wav`](../codes/chapters/ch05/audio/ch05_silence_halluc_trigger.wav) & alarm-plus-voice clip [`ch07_scene_alarm_plus_voice.wav`](../codes/chapters/ch07/audio/ch07_scene_alarm_plus_voice.wav) | Watch insertion count $N_I$ breaching `100%` and verify non-speech event loyalty instead of hiding spikes inside micro-averages |
> | **6. ASVspoof 5 / PartialSpoof (Anti-Spoof & TFL)** | `1.06–1.50 s` local male-voice splice: [`ch17_partial_spoof_spliced.wav`](../codes/chapters/ch17/audio/ch17_partial_spoof_spliced.wav) | Lock fixed-threshold `Seg-F1@0.5` and tandem `min-tDCF`; never let floating EER mask zeroed cross-domain localization |

![Figure 67: December-2026 cross-task SOTA Pareto frontiers on natural ascending axes: (a) lower-right, (b) upper-right, (c) lower-left, (d) upper-left is better](../figures_en/fig67_ch13_sota_pareto_2026_12.png)

**Reading Figure 67**: All four panels keep natural ascending axes with no inverted scales, so the better corner differs by metric: `(a)` **↘ lower-right** (faster speed, lower WER), `(b)` **↗ upper-right**, `(c)` **↙ lower-left** (lower ZH/EN TTS error), and `(d)` **↖ upper-left** (lower bitrate, higher quality). In panel `(c)`, leading TTS systems already beat starred human-transcription error on clean read speech, confirming clean intelligibility is saturated—the real trade-offs live in the 3D space below.

<a name="sec-15-4-2"></a>

### 15.4.2 3D Perceptual × Semantic × Interactive Latency Pareto Axes (Paradigms A–F)

Architecture reviews often fail because teams rank every omni model on one single axis. Test knowledge QA and tool accuracy, and a cascade wins; test barge-in speed, and a multi-stream duplex model wins; test podcast fidelity, and continuous latent diffusion wins. In reality, the **six paradigms (Paradigms A–F)** introduced in [Chapter 1 §1.3](01_problem-definition.md#sec-1-3) do not compete on a line—they occupy distinct corners of one **3D Pareto coordinate system**:

- **X-Axis · Perceptual & Paralinguistic Fidelity**: Same-panel blind CMOS, `SIM-o` timbre loyalty, high-frequency sibilants, and emotional/breath/ambient preservation.
- **Y-Axis · Semantic & Tool-Use Intelligence**: Cross-modal reasoning, zero "speech tax" on long-chain logic, multi-turn memory, and strict tool reliability $\mathrm{pass}^k$.
- **Z-Axis · Interactive Streaming Latency**: Hop-normalized $\mathrm{RTF}_{\mathrm{hop}}$, first-audio `TTFA`, barge-in stop latency, and natural L0–L2 full-duplex flow.

```text
          Y-Axis: Semantic Intelligence & Zero Speech Tax (High)
          ^
          |   [A] Cascade Pipeline (Top text IQ, loses prosody, slow 700-1500ms TTFA)
          |   [B] Encoder + Adapter (High semantic + native hearing, cannot speak)
          |
          |              * [E] Thinker-Talker (3D balanced workhorse: zero tax + 210-250ms + L1/L2-TDM)
          |
          +------------------------------------------------> X-Axis: Perceptual Fidelity (High)
         /         [C] Single-Stream AR (Simple native voice, single-codebook ceiling)   [F] Continuous Latent / Diffusion
        /                                                                               (Top audio & editing, multi-step latency)
       v           [D] Multi-Stream / Time-Depth AR (Ultra-fast 160-250ms L2 duplex, rigid clock limits deep thought)
    Z-Axis: Real-Time Interactive Agility (Fast)
```

Placing all six paradigms inside this 3D Pareto frontier clarifies each architecture's non-dominated niche and primary trade-off:

| Paradigm (Ch. 1 Anchor) | Flagship Systems | X · Perceptual | Y · Semantic | Z · Latency | 3D Pareto Corner & Core Limitation |
|---|---|---|---|---|---|
| **A · Cascade Pipeline** | `ASR + LLM + TTS` | Mid (loses tone) | **Top (zero tax)** | Slow (`700–1,500 ms`) | Best for audited compliance & strict tool schemas; two text bottlenecks strip prosody |
| **B · Encoder + Adapter** | `Qwen2-Audio / AF3 / Voxtral` | High (native hear) | **High (reasoning)** | Understand-only | Optimal for pure audio QA, retrieval & QA auditing; no speech generation |
| **C · Single-Stream AR** | `GLM-4-Voice / Step-Audio` | Mid (1-codebook) | Mid-High (replay) | Mid (`300–800 ms`) | Minimal single-backbone native voice; coarser timbre & joint-training speech tax |
| **D · Multi-Stream / Depth** | `Moshi / PersonaPlex-7B` | High (`8-RVQ`) | Mid (rigid clock) | **Fastest (`160–250 ms` L2)** | Telephony-grade barge-in & native full-duplex leader; lockstep clock hurts deep reasoning |
| **E · Thinker–Talker** | `Qwen3/3.5-Omni / MiniCPM-o 4.5` | **High (bypass)** | **Top (decoupled)** | **Fast (`210–250 ms`)** | Industrial 3D balanced workhorse (cloud & `<12 GiB` edge); complex dual-state rollback |
| **F · Continuous / Diffusion** | `CALM / VibeVoice / MaskGCT` | **Top (zero VQ)** | Mid (gen-focused) | Mid-Slow (multi-step) | Studio podcasts & seamless local editing frontier; needs §14.4 few-step distillation |

**Key takeaway from the 3D coordinate system**: None of the six paradigms dominates another across all three axes. Start by locking your single non-negotiable business threshold, then select the matching corner of the 3D frontier:

| Product Profile | Non-Negotiable First Axis | Primary Paradigm Corner | Key Engineering Companion |
|---|---|---|---|
| **Financial/regulated calls & complex DB tools** | Y-axis strict tool accuracy + audit logs | **Paradigm A (Cascade)** or **E (Dual-Brain)** | Trade slight TTFA for zero speech tax and auditable transcripts |
| **Telephony companionship & instant barge-in** | Z-axis `< 250 ms` TTFA + L2 full duplex | **Paradigm D (Multi-Stream)** or **E (Dual-Brain)** | Offload complex tool calls to async background sub-agents |
| **Studio audiobooks, podcasts & local editing** | X-axis top fidelity + zero VQ artifacts | **Paradigm F (Continuous / Diffusion)** | Apply Chapter 14 `2–4 NFE` distillation to hit streaming speed |
| **24/7 AV compliance QA & emotion analytics** | X native hearing + Y multimodal reasoning | **Paradigm B (Encoder + Adapter)** | Omit Talker and vocoder to maximize GPU density |

---

<a name="sec-15-5"></a>

## 15.5 Incident 3 Post-Mortem: Four-Layer Fail-Closed License Auditing

<a name="sec-15-5-1"></a>

### 15.5.1 The Four-Layer Veto Model & Commercial Minefield

Recall **Incident 3**: you bought a commercial-friendly MIT toaster (**L1 code license**), baked bread with "non-commercial only" flour (**L3 training-data inheritance**), and packed it in a box restricted to one store chain (**L4 runtime dependency**). That loaf still cannot go on sale. If any component trips a single red light across code, weights, data, or dependencies, the entire stack is vetoed fail-closed (missing evidence defaults to `BLOCK`, `E15-10`, `E15-11`):

$$
R_{\mathrm{sys}} = \max_{m \in \{1,\dots,M\}} \; \max_{l \in \{\mathrm{code},\,\mathrm{weight},\,\mathrm{data},\,\mathrm{dep}\}} r_{m,l}(\mathcal{P}) \tag{15-9}
$$

where $r_{m,l}(\mathcal{P}) \in \{0:\mathrm{PASS},\; 1:\mathrm{WARN},\; 2:\mathrm{BLOCK}\}$ depends on deployment profile $\mathcal{P}$ (commercial vs. academic, cloud vs. edge, revenue cap, framework). Auditing a typical support stack takes ten seconds: `F5-TTS` (MIT code, but L2/L3 tainted by original `Emilia` NC → `2`) plus `LiveKit Turn-Det` (L2/L4 framework lock → `2`) yields $R_{\mathrm{sys}} = 2$ (rejected). Swapping in `Qwen3-TTS-12Hz` (Apache-2.0) and `smart-turn-v3 + silero-vad` (BSD/MIT) clears all four layers to `0`.

| Audit Layer | Primary Legal Check | High-Frequency Minefields | Clean Commercial Replacements |
|---|---|---|---|
| **L1 · Code** | Root `LICENSE` and copyleft scope (GPL/AGPL) | `unsloth Studio` (AGPL), `Seed-VC` (GPL), `TEN-VAD` (no edge / non-compete) | Pure Apache-2.0 / MIT repos; edge VAD via `silero-vad` or `FireRedVAD` |
| **L2 · Weights** | Inspect every checkpoint's Model Card individually | `Qwen2.5-Omni-3B` (NC vs. 7B), `Voxtral-4B-TTS` (NC), `Fish S2-Pro` (Research NC) | Full Apache-2.0 / CC-BY-4.0 weights (`Qwen3-Omni`, `Qwen3-TTS`, `CosyVoice 3`) |
| **L3 · Training Data** | Trace corpus tables and upstream VAE pretraining data | Original `Emilia` NC (`F5-TTS`, `X-Codec 2.0`), `WavCaps` BBC NC, `WHAM!` NC | Clean `Emilia-YODAS` (CC-BY-4.0) or verified clean-corpus models |
| **L4 · Dependencies & Caps** | Audit `requirements.txt` sub-weights, revenue, and regions | `LivePortrait` (`InsightFace` NC), `DiffRhythm 2` (`MuQ-MuLan` NC), `LTX-2.5` (`<$10M`) | Swap NC plugins (e.g. MediaPipe); enforce revenue/region gates in CI |

<a name="sec-15-5-2"></a>

### 15.5.2 Three False-Alarm Clean Cases & the 268-Repo Audit

Compliance reviews must also avoid false rejections that block clean open-source components. Primary-source audits confirm that three frequently misflagged stacks are commercially safe (see the master evaluation gate in [`HB-06 §1 · ARCH-43`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-1) and correction logs in [`HB-06 §3.2`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3-2)). First, `NVIDIA Streaming Sortformer v2 / v2.1` and `Canary-Qwen-2.5B` carry CC-BY-4.0 or the NVIDIA Open Model License (only legacy offline `v1` was NC). Second, Hugging Face gating on `pyannote 3.1 / community-1` (MIT) and `Kyutai Pocket-TTS` (CC-BY-4.0) is registration only, not a non-commercial restriction. Third, cleaned `Emilia-YODAS` is CC-BY-4.0, and `XY-Tokenizer` is confirmed Apache-2.0.

It is equally important to separate copyleft from non-commercial terms. `GPL-3.0` permits commercial use when distributed binaries or derived weights remain GPL, and `AGPL-3.0` extends that obligation to hosted SaaS endpoints, whereas `NC` bars commercial monetization outright. The full `L01–L29` ledger and four-layer compliance gate live in [`ecosystem.html#tab-license`](../site_en/ecosystem.html#tab-license) and [`HB-06 §3.3`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3-3); below is the live top-5 slice:

<!-- ECOSYSTEM_SLICE: ch15 max=5 -->

![Figure 68: Four-layer open-source audio license risk matrix and 268-repository audit distribution](../figures_en/fig68_ch13_license_4layer_risk.png)

**Reading Figure 68**: Panel `(a)` illustrates fail-closed veto propagation across rows. Panel `(b)` summarizes all **`268` locked upstream repositories** across this book: `201` default-pullable (197 permissive + 4 weak copyleft) and `67` gated under explicit authorization (65 non-commercial + 2 strong copyleft).

---

<a name="sec-15-6"></a>

## 15.6 Hard-Constraint Pareto Selection Tree & Four Production Sign-Offs

<a name="sec-15-6-1"></a>

### 15.6.1 Two-Step Decision Rule: Hard Gates → Non-Dominated Frontier

Weighted scorecards like *"40% accuracy + 30% latency + 30% cost"* fail in two ways: high accuracy masks fatal OOM or legal vetoes, and linear weights skip strong balanced solutions sitting inside non-convex Pareto indentations. Proper selection runs strictly in two stages (`E15-12`, `E15-13`). First filter every candidate through hard inequalities $g_r(x) \le 0$ to form the feasible set $\mathcal{F}$. Then drop every candidate strictly dominated ($x \prec y$) across all minimized objectives $\mathbf{f}$, yielding the scale-invariant Pareto frontier $\mathcal{P}^*$ (quarantine candidates missing matched readings into `pending` instead of guessing):

$$
\mathcal{F} = \bigl\{\,x \in \mathcal{C} \;\big|\; g_r(x) \le 0,\ r = 1, \dots, R\,\bigr\}, \qquad
\mathcal{P}^* = \mathrm{NonDominated}\!\left(\mathcal{F},\, \mathbf{f}\right) \tag{15-10}
$$

where $\mathcal{C}$ is the full candidate pool, $g_r(x) \le 0$ encodes hard constraint $r$, $\mathcal{F}$ is the feasible subset, and $\mathbf{f}$ is the vector of objectives to minimize. On a 4-candidate meeting-transcription drill, Step 1 rejects cloud-only `GPT-4o-Transcribe`, quarantines `Qwen3-ASR-1.7B` into `pending` (no Classic 8-set reading), and Step 2 eliminates `Whisper-large-v3` (`7.44%`, `145.5×`) because `Parakeet-TDT-0.6B v2` (`6.05%`, `3,386×`) dominates it on both error and speed—leaving `Parakeet v2` and `Canary-Qwen-2.5B` on the frontier.

![Figure 129: Speech and omni system selection decision tree: hard-constraint gate followed by Yes/No branching](../figures_en/fig129_concept_selection_decision_tree.png)

**Reading Figure 129**: The charcoal gate at the top immediately eliminates license, latency, RAM, and budget violations. The left branch splits real-time full-duplex systems by edge RAM (`< 8 GiB`) and cloud break-even volume (~`300k min/month`), while the right branch routes offline TTS and ASR onto clean commercial stacks.

<a name="sec-15-6-2"></a>

### 15.6.2 Four Production Scenarios & `MiniCPM-o 4.5` Dual-Metric Memory Alignment

Live cloud API rates and self-hosted H100 break-even math (including MLOps overhead) live in [Chapter 10 §10.4](10_voice-agent-engineering.md#sec-10-4) and [`ecosystem.html#tab-pricing`](../site_en/ecosystem.html#tab-pricing). Here we apply the `E15-12` / `E15-13` solver directly to four concrete launch scenarios:

| Production Scenario | Non-Negotiable Hard Constraints | Gate Rejections / Dominated | Pareto Winners $\mathcal{P}^*$ | Mandatory Sign-Off Checks |
|---|---|---|---|---|
| **A. Low-latency voice support** (`E15-12` S1) | Commercial, TTFA $\le 400\ \mathrm{ms}$, $\le 0.08\ \mathrm{USD/min}$, task $\ge 70\%$ | Rejects pricy APIs, PSTN cascade, NC `Freeze-Omni` | **`gemini-live-1`** / **`gpt-live-1.2`** / **FP8 `vLLM-Omni`** | FDB v3 + $\tau^3$-Voice + JSON schema + swapped judge |
| **B. Offline phone edge** (`E15-12` S2) | Commercial, offline, active RAM $\le 3.0\ \mathrm{GiB}$, chunk $\le 100\ \mathrm{ms}$ | Rejects cloud, NC `Qwen2.5-3B` & `MiniCPM-o 4.5` (see note) | **`Sherpa(Parakeet+Kokoro)`** / **`Gemma 3n E2B`** / **`Gemma 4 Edge INT4`** | Thermal throttle soak + `T-Mimi` FP32 tail check |
| **C. Commercial multilingual TTS** (`E15-13` S3) | Zero `Emilia` NC, EN $\le 2.2\%$, ZH $\le 1.3\%$ | Rejects NC `F5-TTS`/`Voxtral-4B-TTS`, `CosyVoice 2` | **`Qwen3-TTS-12Hz-1.7B`** (`101 ms`) / **`CosyVoice 3`** | Same-panel CMOS + `SIM-o` + codec-proof watermark |
| **D. Enterprise meeting ASR** (`E15-13` S4) | On-prem, compliant, 8-set WER $\le 7.5\%$ | Excludes cloud/NC; `Qwen3-ASR` pending; `Whisper` dominated | **`Canary-Qwen-2.5B`** / **`Parakeet-TDT v2`** (+ MIT `pyannote`) | Matched RTFx + `cpWER / tcpWER` + code-switched `MER` |

> **Cross-Chapter Memory Alignment (`MiniCPM-o 4.5`)**: Scenario B excludes 9B `MiniCPM-o 4.5` from the `<= 3.0 GiB` entry-phone tier. Across this textbook, keep its two memory figures strictly distinct. The **`6.5 GiB`** figure covers **static 4-bit weights** alone (including multimodal encoders and acoustic heads). Adding dual-brain KV caches and sliding runtime buffers brings **active runtime RAM to `10–12 GiB`**, matching [Chapter 9 §9.3.4](09_full-duplex-dialogue.md#sec-9-3-4)'s `<12 GiB` target and [Chapter 14 §14.1.3](14_streaming-serving-edge.md#sec-14-1-3)'s `9.7 GiB` 9B ledger. It therefore fits laptops, desktops, and 16 GiB flagship devices rather than 3 GiB budget phones.

<a name="sec-15-6-3"></a>

### 15.6.3 Minimum Pre-Launch Evaluation Checklist Across Six System Types

| System to Ship | Minimum Benchmark Stack | Core Automatic Metrics | Mandatory Human & Legal Sign-Off |
|---|---|---|---|
| **ASR transcription** | Open ASR 9-set (`URGENT24`) + FLEURS + CHiME-8 + ZH sets | Raw & bilateral WER/CER/MER, `cpWER/tcpWER`, RTFx | Financial/clinical ITN spot check + silence-loop audit |
| **Zero-shot / expressive TTS** | Seed-TTS-Eval + `CV3-Eval` + EmergentTTS + TTSDS2 | WER/CER, **`SIM-o`**, TTSDS2, Audiobox | Same-panel blind **CMOS** + 4-layer license + watermark |
| **Audio understanding LALM** | MMAU-Pro + MMAR + SpeechR + AcousticBench + DEAF | Multi-hop accuracy, hallucination F1, acoustic loyalty | Text-only ablation + quantization emotion/tone probes |
| **Real-time duplex agent** | FDB v2/v3 + $\tau^3$-Voice + ProactiveAudioBench + Cekura | TOR, p50/p95 `TTFA`, $\mathrm{pass}^k$ | Order-swapped LLM judge + blind arena verification |
| **Omni & long-audio** | WorldSense + Daily-Omni + Video-MME + VoiceGiraffe | Modality ablation accuracy, hour-scale recall | Explicitly mark `w/ audio`; never mix `w/ sub` |
| **Music / SFX / SE / anti-spoof** | AudioCaps + WildSongBench + URGENT 2026 + ASVspoof 5 | `fadtk` $\mathrm{FAD}_\infty$, DeSync, SAJ, min-tDCF | **MUSHRA** (hidden ref + low-pass anchors) + triple-isolation |

> **Capstone Bridge**: With Chapter 15's evaluation and selection gates in hand, you can jump into practical handbook [**`HB-07 §1`**](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md#sec-1) to assemble an end-to-end voice agent.

---

<a name="sec-15-7"></a>

## 15.7 `[★★ Advanced Track]` Blind-Arena Sample Size, UTMOS Inversion & Debiased $\mathrm{FAD}_\infty$

<a name="sec-15-7-1"></a>

### 15.7.1 Incident 5 Post-Mortem: The Coin-Flip Sample-Size Rule & Bradley–Terry Elo

Recall **Incident 5**: why does a `16`-point Elo lead after 600 arena matches prove nothing? One **coin-flip rule of thumb** settles the math. **Two evenly matched models behave like a nearly fair coin with win-rate standard error $0.5/\sqrt{n}$. On the 400-point Elo scale, the 95% confidence half-width is roughly $681/\sqrt{n}$ points—separating a `20`-Elo gap (~`3%` win margin) requires ~`1,160` direct head-to-head votes, and resolving `10` Elo quadruples that to ~`4,640` votes.**

Modern arenas (`TTS-Arena-V2`, `Voice Arena`, `Speech Agent Arena`) replace order-sensitive online Elo with order-invariant **Bradley–Terry MLE** (the graph-Laplacian Hessian and Fisher information proof sit in [Appendix C §23.3.3](23_appendix-advanced-math.md#sec-23-3-3)), rescaled by $400/\ln 10 \approx 173.7$ with nonparametric bootstrap 95% confidence intervals (`E15-14`):

$$
\begin{aligned}
P(i \succ j) &= \sigma(\beta_i - \beta_j) = \frac{1}{1 + \exp\!\big(-(\beta_i - \beta_j)\big)} = \frac{1}{1 + 10^{(R_j - R_i)/400}}, \\
R_i &= R_0 + \frac{400}{\ln 10}\left(\beta_i - \frac{1}{M}\sum_{k=1}^{M}\beta_k\right), \qquad
\mathrm{CI}_{1-\alpha}(R_i) = \Big[Q_{\alpha/2}\!\left(\{\hat{R}_i^{(b)}\}_{b=1}^{B}\right),\; Q_{1-\alpha/2}\!\left(\{\hat{R}_i^{(b)}\}_{b=1}^{B}\right)\Big]
\end{aligned} \tag{15-11, 15-12, 15-15}
$$

where $P(i \succ j)$ is the win probability of model $i$ over $j$, $\beta_i$ is latent log-strength, $R_i$ is Elo centered at $R_0 = 1000$, and $Q_{\alpha/2}, Q_{1-\alpha/2}$ are percentile bounds across $B$ bootstrap resamples ($\alpha = 0.05$ for 95% CI). Quick sanity check over 40 matches: if A wins 30 and B wins 10 (`75%`), $\Delta\beta = \ln 3 \approx 1.10$, giving an Elo gap of **`190.9`** (`1095` vs. `905`). In `E15-14`'s 6-model 600-match arena, bootstrap 95% intervals span `85–93` points, so #2 (`1068`) and #3 (`1052`) overlap heavily and cannot be declared ordered.

<a name="sec-15-7-2"></a>

### 15.7.2 Near-Human UTMOS Rank Inversion (`E15-15`)

Across eight systems spanning MOS `2.45–4.65`, global Spearman correlation is `0.76` for UTMOS and `0.98` for multidimensional `TTSDS2`. Zooming into the near-human Top-4 (`MOS > 4.0`), however, UTMOS prefers over-smoothed broadcaster cadence over natural breathy human speech, inverting rank order completely ($\rho_S = \mathbf{-1.00}$) while `TTSDS2` holds **`+1.00`**:

| Human Blind Rank | System Type | Human MOS ($\uparrow$) | UTMOS Proxy (Misranked) | `TTSDS2` Rank |
|---:|---|---:|---|---:|
| **`#1`** | Natural human reference (breath & prosody) | **`4.65`** | `4.18` (ranked **`#4`**) | **`#1`** |
| **`#2`** | High-expressiveness neural TTS | `4.48` | `4.24` (ranked `#3`) | `#2` |
| **`#3`** | Balanced streaming neural TTS | `4.28` | `4.29` (ranked `#2`) | `#3` |
| **`#4`** | Over-smoothed monotone broadcaster | `4.06` | **`4.38`** (ranked **`#1`**) | `#4` |

<a name="sec-15-7-3"></a>

### 15.7.3 Incident 4 Post-Mortem: Small-Sample FAD Variance Tax & Debiased $\mathrm{FAD}_\infty$ (`E15-16`)

Recall **Incident 4**: Fréchet Audio Distance models reference and generated embeddings as two Gaussians and computes their squared 2-Wasserstein distance:

$$
\mathrm{FAD} = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}\!\left(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g - 2\!\left(\boldsymbol{\Sigma}_r \boldsymbol{\Sigma}_g\right)^{1/2}\right) \tag{15-16}
$$

where $\boldsymbol{\mu}_r, \boldsymbol{\mu}_g$ and $\boldsymbol{\Sigma}_r, \boldsymbol{\Sigma}_g$ are sample means and covariances of reference and generated embeddings, and $\operatorname{Tr}(\cdot)$ is matrix trace. Why does $n = 40$ inflate distance by over `200%`? Consider a 1D toy: draw just 4 points `[+1.2, -0.4, +0.8, +0.4]` from identical $\mathcal{N}(0,1)$ (true distance `0`). Random jitter moves the sample mean to `+0.50`, adding a fake `+0.25` squared distance! That positive bias decays as $1/n$. Following `fadtk` (`2311.01616`), fit a line against $1/n$ across subsample sizes and read the $n \to \infty$ intercept (clipping tiny negative eigenvalues on rank-deficient matrices as shown in [Appendix C §23.3.1](23_appendix-advanced-math.md#sec-23-3-1)):

$$
\widehat{\mathrm{FAD}}(n) \approx \mathrm{FAD}_\infty + \frac{c}{n} \tag{15-17}
$$

where $n$ is sample count, $\widehat{\mathrm{FAD}}(n)$ is finite-sample FAD, $\mathrm{FAD}_\infty$ is the debiased asymptote, and slope $c > 0$ captures sampling variance.

In `E15-16`'s 12D benchmark (exact truth **`1.25`**), naive FAD at $n = 40$ spikes to **`3.93`** (`+214%` bias), and even $n = 800$ stays biased at `1.46`. Linear $1/n$ extrapolation ($R^2 = 0.998$) recovers $\mathrm{FAD}_\infty = \mathbf{1.31}$, eliminating **`98%`** of absolute error.

![Figure 160: Bradley-Terry Elo 95% bootstrap confidence intervals and 1/n linear extrapolation from finite FAD(n) to debiased FAD_inf](../figures_en/fig160_ch14_bt_elo_ci_fad_inf.png)

**Reading Figure 160**: Panel `(a)` flags overlapping Elo intervals immediately; panel `(b)` pulls $n = 40$ inflation cleanly back toward truth along one tight line. Both panels enforce one statistical baseline: **never treat finite-sample point estimates without confidence intervals or $1/n$ fit diagnostics as proof of model superiority.**

<a id="omni-mini-9b"></a>

> **Omni-Mini Zero-GPU Checkpoint 9b / 9 (Finale · Bilateral WER/MER & 4-Layer License Sign-Off)**
>
> Continuing from [Checkpoint 9a](14_streaming-serving-edge.md#omni-mini-9a), verify bilateral edit distance and fail-closed four-layer license auditing in pure NumPy (package `ch14`):
>
> - **Verify reference**: `.venv/bin/python -m codes.chapters.ch14.chapter14_experiments --exercise E15-01` and `--exercise E15-10`.
> - **Implement student stubs**: Complete `todo_e14_01_levenshtein_wer_cer` and `todo_e14_10_four_layer_license_audit` in `codes/chapters/ch14/student/stubs.py`, then run `--mode student --check-student`.
> - **Next steps**: Continue to [Chapter 16 Safety & Watermarking](16_safety-watermarking-privacy.md) and [`HB-07` Workshop 2](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md#ws-02) for evaluation sign-off in practice.

---

<a name="sec-15-8"></a>

## 15.8 Pre-Launch Quick Reference, Failure Boundaries & Workbook

<a name="sec-15-8-1"></a>

### 15.8.1 Six-Dimension Pre-Launch Audit Sheet

| Audit Dimension | Recommended Primary Metric | Top Distortion Trap | One-Line Launch Safeguard |
|---|---|---|---|
| **1. Splits & bias** | Triple-isolation + within-class $\mathbf{P}_\perp$ | Random splits learn microphone noise for fake AUC | Disjoint speaker/device/site splits; audit device leakage with $\mathbf{P}_\perp$ |
| **2. ASR & semantics** | Raw + bilateral WER/CER/MER, `cpWER/tcpWER` | Stripped punctuation gives `0%`; one-sided adds `+68 pp` | Pin one idempotent bilateral script + Paired Bootstrap CI |
| **3. Timbre & quality** | **`SIM-o`**, same-panel **CMOS/MUSHRA**, `TTSDS2` | `SIM-r` coloration, `0.8` MOS drift, UTMOS inversion | Ban `SIM-r` cross-model; run order-swapped LLM judges |
| **4. Latency & load** | Hop **`RTF_hop`**, $L_{\mathrm{algo}}$, p95/p99 `TTFA` | Window division understates 4×; 44 B WAV header `TTFB` | Report SKU, concurrency $C$, and zero-stall `Goodput` |
| **5. Distributions & blind** | `fadtk` **$\mathrm{FAD}_\infty$**, 95% CI sample check | `n=40` FAD biased `>200%`; overlapping 600-vote Elo | Extrapolate $1/n$ with $R^2$; collect `~1,160` votes per 20 Elo |
| **6. Legal & selection** | 4-layer $R_{\mathrm{sys}}$ + 3D Pareto frontier $\mathcal{P}^*$ | MIT shell hiding NC data; single-axis model ranking | Run fail-closed legal gate first, then pick your 3D paradigm corner |

### Hands-On Micro-Toys & Standalone Workbook (E15-01–E15-16, 16 Exercises, including CAP-15)

> To keep the core chapter focused on intuition and principles without spoiling solutions inline, all **16 zero-GPU exercises (`E15-01–E15-16`)** and the standalone system design capstone **`CAP-15`** live in Volume III.
>
- **10-Second Evaluation-Trap Micro-Toy (`toy 14`)**: Run `.venv/bin/python scripts/omni_lab.py toy 14` to reproduce and disarm three core evaluation traps—asymmetric ghost WER, silence-loop hallucination past `100%`, and `SIM-r` coloration inversion (bound to `E15-01` / `ch14::todo_e14_01_levenshtein_wer_cer`; supports `--in your_voice.wav` and `--student`).
- **Open full workbook & solutions**: [Chapter 15: Datasets, Benchmarks, Evaluation Red Lines & Selection Workbook (16 exercises, including CAP-15)](../exercises_en/ex15_evaluation-benchmarks-selection.md) · [CAP-15 System Design Capstone](../exercises_en/ex15_evaluation-benchmarks-selection.md#cap-15)
- **Verify student implementation**: `.venv/bin/python scripts/omni_lab.py check E15-01` or `check ch15`

> **Chapter 15 Three-Sentence Handoff**
>
> 1. Building on Chapter 14's serving and quantization optimizations, these five evaluation post-mortems establish a rigorous audit bar: triple-isolation deconfounding, four evaluation guardrails, four-layer license vetting, and the 3D Pareto coordinate system.
> 2. Keep three audit reflexes sharp: require bilateral normalization for ASR, demand `SIM-o` across voice models, and run hard legal/latency gates before choosing a corner of the 3D paradigm frontier.
> 3. Your model is fast, verified, and legally clean—now what happens on the open internet against acoustic jailbreaks, 200 ms partial word splices, and neural codec watermark washing? Step into Volume I's finale, [Chapter 16](16_safety-watermarking-privacy.md), to build four layers of audio security.

## Primary Sources & Further Reading

> All 88 corpora/benchmarks, 268 locked repositories, and `L01–L29` licenses are maintained in [`ecosystem.html#tab-repos`](../site_en/ecosystem.html#tab-repos), [**`HB-06 §2.3`**](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-2-3), and [`2026-12.json`](../reports/snapshots/2026-12.json).

1. Srivastav, V. et al. (2025). *Open ASR Leaderboard* (`arXiv:2510.06961`); Shi, X. et al. (2026). *Qwen3-ASR* (`arXiv:2601.21337`); Kingsbury, B. et al. (2026). *IBM Granite 5.0 TurboCTC* (`arXiv:2609.20104`); Xu, K.-T. et al. (2026). *FireRedASR2S* (`arXiv:2603.10420`).
2. Anastassiou, P. et al. (2024). *Seed-TTS* (`arXiv:2406.02430`); Du, Z. et al. (2025). *CosyVoice 3* (`arXiv:2505.17589`); Hu, H. et al. (2026). *Qwen3-TTS* (`arXiv:2601.15621`); Minixhofer, C. et al. (2025). *TTSDS2* (`arXiv:2506.19441`).
3. He, H. et al. (2024/2025). *Emilia & Emilia-YODAS* (`arXiv:2407.05361`, `arXiv:2501.15907`); Wu, H. et al. (2026). *T-Mimi* (`arXiv:2601.20094`).
4. Sakshi, S. et al. (2024). *MMAU* (`arXiv:2410.19168`); Kumar, S. et al. (2025). *MMAU-Pro* (`arXiv:2508.13992`); Lin, G.-T. et al. (2025/2026). *Full-Duplex-Bench v1–v3* (`arXiv:2503.04721`, `arXiv:2604.04847`).
5. Kilgour, K. et al. (2019). *Fréchet Audio Distance* (`arXiv:1812.08466`); Gui, A. et al. (2024). *`fadtk`* (`arXiv:2311.01616`).
6. Manakul, P. et al. (2025). *AudioJudge* (`arXiv:2507.12705`); Xiong, J. et al. (2026). *DEAF* (`arXiv:2603.18048`); VoiceJudge (`arXiv:2612.18832`); Geng, M. et al. (2026). *Qwen2-Audio Quantization* (`arXiv:2609.26823`).
7. Coppock, H. et al. (2024). *Audio-based COVID-19 detection confounding audit* (Nature Machine Intelligence); Bisani, M. & Ney, H. (2004). *Bootstrap CI for ASR* (ICASSP); ITU-R BS.1534-3 (*MUSHRA*).
