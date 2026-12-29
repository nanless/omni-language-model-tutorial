# Chapter 31 · Audio Evaluation Principles, Four Red Lines, Eight Elements, and Anti-Shortcut Engineering

🌐 [简体中文](../chapters/31_eval-principles-anti-shortcuts.md) ｜ **English**

> **Book-Wide Evaluation Methodology SSOT**: Building on the training corpora and real-world annotations established in [Chapter 29](29_corpora-asr-dialects-speaker.md) and [Chapter 30](30_corpora-understanding-annotations.md), this chapter sets the evaluation constitution, statistical test kernels, text-normalization rules, eight anti-shortcut gates, and a two-day private evaluation MVP for audio and omni-modal LLMs. [Chapter 32](32_benchmarks-tracks-1-2-cases.md) immediately applies this methodology across 21 core benchmarks and 20 real cases spanning Tracks 1 and 2.
>
> - **Dual-Track Reading Path (`Skip-to-Delta`)**: (1) Engineers accustomed to text-only evaluation can skim the standard metric tables and jump directly to **§31.1 (Four Red Lines and Eight Elements)**, **§31.2 (`G38` acoustic kernels and the `3-4-5` triangle disproving `SIM-r` inversion)**, and **§31.4 (within-class device deconfounding and `AR-01`–`AR-08`)**. (2) Production teams that need a private test suite fast can start with **§31.5 (`Q8` two-day 150–300-clip MVP roadmap)** and refer back to **§31.3 (`Sim-12` normalization safeguards)** as needed.
> - **Estimated Reading Budget**: Quick scan of the evaluation constitution and MVP checklist `25 min` | Full derivations, five post-mortems, and `AR-01`–`AR-08` `70 min` | Running `G38`, `toy14`, and testing one-sided traps inside `Sim-12` `40 min`.
> - **Companion Zero-GPU Assets**: Core metric kernel [`codes/kernels/g38_sisdr_stoi_lufs_blind.py`](../codes/kernels/g38_sisdr_stoi_lufs_blind.py), three-trap micro-toy [`codes/toys/toy14_eval_trap_norm_simr.py`](../codes/toys/toy14_eval_trap_norm_simr.py) (`omni_lab.py toy 14`), offline interactive workbench [**Sim-12: WER / CER / MER Normalization Trap Lab**](../assets/readme/lab/sim12_wer_cer_mer_diff.html?lang=en), and experiment suite [`codes/chapters/ch14/chapter14_experiments.py`](../codes/chapters/ch14/chapter14_experiments.py).

In speech and omni-modal LLM engineering, a distorted benchmark is far more dangerous than no benchmark at all because it steadily steers optimization toward the wrong target. Five real review-room incidents illustrate the exact engineering problems this chapter resolves.

The first incident is **text normalization hiding semantic reversals and creating one-sided ghost errors**. A bank caller says *"No, wire five hundred"*, and the model outputs *"No wire, five hundred"*—reversing the instruction completely. Stripping punctuation collapses both strings to `"no wire five hundred"` and awards a fake `0.00%` error rate. Conversely, normalizing only the model output while leaving the reference untouched fabricates over `60 pp` of ghost error on an otherwise exact transcript.

The second incident is **vocoder coloration causing `SIM-r` rank inversion**. A lossy low-bitrate codec discards genuine vocal detail, yet the evaluation script passes the human reference through the same codec before computing cosine similarity (`SIM-r`). Both clips share heavy electronic coloration, allowing the degraded model to beat a high-fidelity rival by `+0.07`.

The third incident is **audio blindness paired with text-prior shortcuts**. Zeroing out every waveform in an audio reasoning benchmark still lets a model guess over `38%` of answers from text priors alone. Meanwhile, on spoken tool-calling benchmarks, switching the same backbone from clean text to noisy speech drops pass rates from roughly `85%` down to `26%–38%`, exposing a steep speech reasoning tax.

The fourth incident is **small-sample distribution inflation killing a strong candidate**. Computing naive Fréchet Audio Distance (FAD) on just `40` clips suffers severe high-dimensional covariance sampling bias, inflating the measured distance by more than `200%` and disqualifying a superior checkpoint.

The fifth incident is **underpowered blind voting and single-metric gaming**. A team celebrates topping a leaderboard by `16` Elo points across `600` pairwise votes, overlooking a 95% confidence interval nearly `90` points wide. In full-duplex testing, a mute model that refuses to speak effortlessly scores a `0%` Pause TOR interruption rate.

These five incidents expose the core divide between audio and text evaluation. Speech simultaneously carries **physical waveform fidelity, auditory intelligibility, paralinguistic prosody, textual semantics, and millisecond real-time constraints**. This chapter closes all five failure modes inside one reproducible engineering framework.

### Core Chapter Symbols

| Symbol | Meaning and Engineering Role | Unit or Typical Range |
|---|---|---|
| $b_u,\; d_u,\; W^+,\; \mathrm{CI}_{1-\alpha}$ | Rater personal bias, paired CMOS difference, Wilcoxon positive rank sum, and CI | scalar score, rank sum, interval |
| $T_{\mathrm{compute}},\; D_{\mathrm{hop}},\; L_{\mathrm{la}},\; L_{\mathrm{algo}}$ | Per-step compute time, new-audio hop length, lookahead frames, and algorithmic latency floor | `ms`, `ms`, non-neg int, `ms` |
| $\alpha_{\mathrm{proj}},\; \mathrm{SI\text{-}SDR},\; \mathrm{STOI},\; L_K$ | Scale projection factor, scale-invariant SDR, short-time intelligibility, and K-weighted LUFS | dimensionless, `dB`, `[0, 1]`, `LUFS` |
| $\beta_{\mathrm{col}},\; \mathrm{SIM\text{-}o},\; \mathrm{SIM\text{-}r}$ | Codec coloration strength, similarity to original reference, and similarity to resynthesized reference | $\beta_{\mathrm{col}} \ge 0$, `[-1, 1]` |
| $N_C,\; N_S,\; N_D,\; N_I,\; N,\; M$ | Edit-distance match, substitution, deletion, insertion counts, and reference/hypothesis lengths | non-neg ints ($N_C+N_S+N_D=N$) |
| $\mathbf{P}_\perp,\; \Delta_{\mathrm{audio}},\; \mathrm{OSR},\; \mathrm{Pass}^k$ | Orthogonal device deconfounding projector, net acoustic gain, format-content AND gate, $k$-run pass rate | projector, `pp`, `{0, 1}`, `[0, 1]` |
| $\beta_i,\; R_i,\; \mathrm{FAD}_\infty$ | Bradley–Terry log-strength, 400-scale Elo rating, and debiased extrapolated FAD | real scalar, rating, $\ge 0$ |

---

<a name="sec-31-1"></a>

## 31.1 Four Audio Evaluation Red Lines and the Eight-Element Apples-to-Apples Audit

Scores reported without context cannot support engineering decisions. Building a reliable evaluation program starts by anchoring every quantitative claim to a unified eight-element reporting contract, then enforcing four non-negotiable red lines that block cross-condition distortion.

![Figure 31-1 (31-SVG-1): Four audio evaluation red lines, eight-element reporting foundation, and two-day private MVP roadmap](../figures_en/svg/svg_v3_v5_03_4redlines_8elements_mvp.svg)

*Figure 31-1 (31-SVG-1) summarizes the chapter's methodology in two columns. Panel A establishes the four non-negotiable audio red lines (`R1–R4`) and eight-element reporting shield. Panel B breaks down a two-day (four half-day) roadmap for a `150–300`-clip private MVP linking stratified decontaminated gold sets, `G38` acoustic checks with `eval_bench.py / Sim-12`, `30`-clip human blind calibration plus audio-blind audits, and automated CI release gates.*

<a name="sec-31-1-1"></a>

### 31.1.1 Eight-Element Apples-to-Apples Foundation and 30-Second Review Audit

Whether you are drafting a technical report, benchmarking open models, or signing off a production release, every quantitative audio metric must disclose all **eight elements**. Omitting even one renders the number non-comparable and invalid for model-selection decisions:

1. **Dataset and exact split version**: State the corpus name, release tag, test split, and surviving sample count. For example, original `MMAU` and revised `v05.15.25` cannot be mixed, and URL-hosted video sets must report live denominators.
2. **Task setup and acoustic input conditions**: Specify zero-shot versus fine-tuned evaluation, SNR range, mono versus multi-channel input, and whether subtitles or slow-thinking modes are enabled.
3. **Model configuration and causal lookahead**: Report parameter count, quantization precision, strict causality status, and future lookahead frame count $L_{\mathrm{la}}$.
4. **Metric definition and preprocessing scripts**: Declare optimization direction ($\uparrow$ or $\downarrow$), text-normalizer version with bilateral consistency, and whether speaker similarity uses `SIM-o` or `SIM-r`.
5. **Same-condition reference baselines**: Confirm every competing model ran on the exact same test subset, hardware SKU, batch size, and post-processing pipeline.
6. **Statistical aggregation, sample size, and uncertainty**: Report micro versus macro averaging, sample size $N$, random seed count, and 95% confidence intervals or significance test outcomes.
7. **Compute and latency context**: Disclose exact GPU/CPU SKU, concurrency level $C$, hop-normalized $\mathrm{RTF}_{\mathrm{hop}}$, and `p50 / p95 / p99` first-packet latency.
8. **Primary provenance and date stamp**: Cite the paper arXiv ID, open-source code commit or tag, or internal snapshot date.

Applying these eight checks lets a reviewer spot four high-frequency apples-to-oranges claims in under 30 seconds:

| Claimed Review Comparison | Candidate Model X | Baseline Y | 30-Second Audit Verdict |
|---|---:|---:|---|
| **Audio reasoning accuracy (MMAU)** | `76.8%` (`v05.15.25`) | `71.4%` (initial release) | Breaks Element 1: revised labels lift scores by `5–6 pp`; cross-version subtraction is invalid |
| **Voice-cloning similarity** | `0.86` (`SIM-r`) | `0.79` (`SIM-o`) | Breaks Red Line 2: `SIM-r` adds shared codec coloration bonus; cross-stack tests require `SIM-o` |
| **Multimodal video QA (Video-MME)** | `78.5%` (`w/ sub`) | `72.0%` (`w/o sub`) | Breaks Element 2: subtitles turn listening into text reading and cannot compare against audio-visual runs |
| **6-stream real-time factor** | `0.28` (`/ 320 ms` win) | `0.82` (`/ 80 ms` hop) | Breaks Red Line 3: dividing by a `4×` window masks real overload (`RTF = 1.14`) as ample headroom |

<a name="sec-31-1-2"></a>

### 31.1.2 Four Non-Negotiable Audio Evaluation Red Lines

To shut down those four distortions systematically, this book enforces four hard audio evaluation red lines across every chapter. Figure 31-2 visualizes their physical and statistical mechanisms.

![Figure 31-2: Four audio evaluation red lines (visual mechanism proof) and eight-element reporting foundation](../figures_en/fig128_concept_four_eval_redlines.png)

*Figure 31-2 summarizes empirical proofs of all four red lines. Top-left shows absolute MOS drifting by `+0.83` points between weak and strong listening panels. Top-right exposes near-human UTMOS rank inversion and `52%` LLM-judge order flips. Bottom-left contrasts the `4×` window-vs-hop RTF gap, and bottom-right locks in the three mandatory tone, paralinguistic, and sibilant artifact probes.*

#### Red Line 1: Never Compare Absolute MOS Across Panels; Use Paired CMOS, Wilcoxon Tests, and MUSHRA

Mean Opinion Score (MOS, 1–5 scale) is frequently treated like a calibrated thermometer, yet human auditory grading is fundamentally a **reference-dependent relative judgment**. Place the same synthesized utterance inside a weak panel filled with robotic legacy systems, and listeners readily award `3.8`. Place that exact audio file beside human studio recordings and modern flow-matching models, and the same listeners drop it to `3.0`. In zero-GPU experiment `E15-05`, changing only the competing reference clips shifts one system's absolute MOS by **`+0.83` points**.

Removing rater severity drift requires only a simple subtraction. Let rater $u$'s subjective scores for systems A and B be $y_{u,A} = \mu_A + b_u + \varepsilon_{u,A}$ and $y_{u,B} = \mu_B + b_u + \varepsilon_{u,B}$, where $b_u$ captures rater $u$'s personal and panel-specific offset. When the same rater evaluates A and B side by side in randomized blind order using Comparative MOS (CMOS, `-3` to `+3`), the bias term $b_u$ cancels exactly:

$$
d_u = y_{u,A} - y_{u,B} = (\mu_A - \mu_B) + (\varepsilon_{u,A} - \varepsilon_{u,B}), \qquad
\bar{d} = \frac{1}{U}\sum_{u=1}^{U} d_u
\tag{31-1}
$$

Here, $U$ denotes the number of independent raters or paired trials, $y_{u,A}$ and $y_{u,B}$ represent rater $u$'s observed ratings, $b_u$ is the canceled panel/rater bias, $\varepsilon_{u,A}$ and $\varepsilon_{u,B}$ are zero-mean noise terms, $d_u$ denotes the paired difference, and $\bar{d}$ is the mean CMOS gain. With $U = 30$ paired listeners, the 95% confidence interval half-width shrinks to roughly `±0.09` points—far tighter than independent-panel ratings.

Because listening scores are discrete and often skewed, two-sample normal $t$-tests can misstate significance. Standard practice runs two nonparametric checks in parallel. First, the **Wilcoxon signed-rank test** discards exact ties ($d_u = 0$), ranks nonzero magnitudes $\lvert d_u \rvert$ in ascending order as $R_u$, and sums the ranks of positive differences $W^+$. Second, the **paired bootstrap** resamples the $U$ paired differences with replacement for $B = 10,000$ replicates $\bar{d}^{(b)}$ and checks whether the quantile interval excludes `0`:

$$
W^+ = \sum_{u:\, d_u > 0} R_u\!\bigl(\lvert d_u \rvert\bigr), \qquad
\mathrm{CI}_{1-\alpha}(\bar{d}) = \Bigl[Q_{\alpha/2}\!\bigl(\{\bar{d}^{(b)}\}_{b=1}^{B}\bigr),\; Q_{1-\alpha/2}\!\bigl(\{\bar{d}^{(b)}\}_{b=1}^{B}\bigr)\Bigr]
\tag{31-2}
$$

Here, $R_u(\lvert d_u \rvert)$ denotes the ascending rank of nonzero absolute differences with average ranks for ties, $W^+$ is the positive rank sum, and $Q_{\alpha/2}$ and $Q_{1-\alpha/2}$ represent the quantile bounds across $B$ bootstrap replicate means $\bar{d}^{(b)}$ with $\alpha = 0.05$ for a 95% CI. Consider six paired CMOS differences `[+1.0, +0.5, +1.5, -0.5, +2.0, +1.0]`. Sorting absolute magnitudes yields ranks `[3.5, 1.5, 5.0, 1.5, 6.0, 3.5]`, giving $W^+ = 19.5$, negative rank sum `1.5`, and mean $\bar{d} = +0.92$. When comparing three to six neural codecs or enhancers simultaneously, run **ITU-R BS.1534-3 MUSHRA** (`0–100` scale) with a hidden lossless reference and `3.5 kHz / 7.0 kHz` low-pass anchors, automatically discarding raters who score the hidden reference below `90`.

#### Red Line 2: Proxy Metrics and Model Judges Never Replace Human Blind Listening

Reference-free neural predictors (UTMOS, DNSMOS, Audiobox-Aesthetics), embedding distances (FAD), speaker similarity proxies (WavLM `SIM-o / SIM-r`), and audio LLM judges (AudioJudge, LALM-as-a-Judge) work well for rapid training triage, but they must never serve as final release arbiters without human blind listening.

Three failure patterns recur consistently. First, in the near-human zone (`MOS > 4.1`), UTMOS rewards flat, overly smooth "newsreader" speech while ranking expressive human recordings with natural breathiness last (§31.2.3 gives the full rank-inversion table). Second, comparing voice similarity across codecs with resynthesized references (`SIM-r`) triggers severe coloration rank flips (§31.2.2 proves this with a `3-4-5` right triangle and `toy14`). Third, audio LLM judges suffer severe **text hijacking and position bias**. In experiment `E15-07`, `DEAF` (`arXiv:2603.18048`), and `AudioJudge` (`arXiv:2507.12705`), when an angry voice snarls *"I am so happy"*, LLM judges follow the literal transcript **`84%`** of the time; merely swapping A/B playback order flips **`52%`** of pairwise verdicts. Every automated judge pipeline must therefore execute dual-order A/B and B/A passes and flag inconsistent pairs as ties or route them to human adjudication.

#### Red Line 3: Distinguish `streaming`, `strictly causal`, and Hop-Normalized `RTF`

The subtlest latency error in review decks comes from dividing step compute time by total sliding-window length $D_{\mathrm{win}}$ instead of new-audio hop length $D_{\mathrm{hop}}$. A live voice system must emit one fresh inference step every $D_{\mathrm{hop}}$ milliseconds. Whenever per-step compute time $T_{\mathrm{compute}}$ exceeds $D_{\mathrm{hop}}$, audio buffers grow without bound regardless of how wide the `320 ms` sliding window is. Real-time factor and speedup must always be normalized by the new-audio hop (`E15-09`):

$$
\mathrm{RTF}_{\mathrm{hop}} = \frac{T_{\mathrm{compute}}}{D_{\mathrm{hop}}}, \qquad
\mathrm{RTFx}_{\mathrm{hop}} = \frac{1}{\mathrm{RTF}_{\mathrm{hop}}}
\tag{31-3}
$$

Here, $T_{\mathrm{compute}}$ denotes end-to-end per-step execution time on a declared hardware SKU at concurrency $C$, and $D_{\mathrm{hop}}$ denotes the duration of newly arrived audio per step. Zero-backlog steady-state operation requires $\mathrm{RTF}_{\mathrm{hop}} \le 1$, with production safety headroom typically capped at `<= 0.70` to absorb tail jitter. Furthermore, a streaming model is not automatically strictly causal: peeking $L_{\mathrm{la}} > 0$ frames into the future makes it lookahead chunked streaming. The physical algorithmic framing latency floor is:

$$
L_{\mathrm{algo}} = D_{\mathrm{hop}}\,(1 + L_{\mathrm{la}})
\tag{31-4}
$$

Here, $L_{\mathrm{la}} \in \mathbb{Z}_{\ge 0}$ represents future lookahead frames (strict causality requires $L_{\mathrm{la}} = 0$), the `+1` reflects waiting to accumulate the current frame before compute starts, and $L_{\mathrm{algo}}$ denotes the pure algorithmic latency floor excluding network and queuing overhead. For example, consider a model with `75%` overlap (`320 ms` window, `80 ms` hop, `2`-frame lookahead) taking `91 ms` per step at `6`-way concurrency. Its true hop-normalized $\mathrm{RTF}_{\mathrm{hop}} = 91 / 80 = \mathbf{1.14} > 1$ (accumulating `137.5 ms` of backlog every second) with `240 ms` algorithmic latency; dividing by the `320 ms` window falsely shrinks that number to `0.28`, disguising an overloaded system as comfortably real-time.

#### Red Line 4: Denoising, Quantization, and Low-Bitrate Codecs Must Pass Three Artifact Probes

Approving models on WER/CER or wideband PESQ alone routinely ships subtle high-frequency buzz and paralinguistic erasure into production. Empirical measurements show that mild LLM quantization can leave translation scores unchanged while cutting emotion recognition by `3.71 pp` (`arXiv:2609.26823`), whereas full INT4 quantization on a neural vocoder's final layers injects harsh metallic ringing across `4–8 kHz`. Every enhancement, quantization, or low-bitrate compression release must therefore pass **three artifact probes**:

1. **Tone and pitch probe ($f_0$)**: Check tonal languages such as Mandarin and Cantonese to ensure low bitrates do not flatten pitch contours or confuse rising and dipping tones.
2. **Paralinguistic and emotion probe**: Verify that sighs, light laughter, sarcastic stress, and natural breath pauses are not scrubbed away as background noise.
3. **High-frequency sibilant probe (`4–8 kHz`)**: Audition unvoiced fricatives such as `/s/`, `/sh/`, `/f/`, and `/x/` for metallic buzz, smearing, or abrupt truncation.

You can audition these degradations directly using bundled shared-gain probes: compare [FP32 clean reference speech](../codes/chapters/ch13/audio/ch13_ref_fp32_speech.wav) against [full INT4 vocoder buzz](../codes/chapters/ch13/audio/ch13_vocoder_full_int4_buzz.wav), and [encoder W4A8 crisp fricatives](../codes/chapters/ch13/audio/ch13_encoder_w4a8_fricative_clean.wav) against [encoder W4A4 smeared fricatives](../codes/chapters/ch13/audio/ch13_encoder_w4a4_fricative_degraded.wav).

---

<a name="sec-31-2"></a>

## 31.2 The `G38` Acoustic Metric Kernel, the `3-4-5` Triangle `SIM-r` Trap, and `toy14` Verification

With the four red lines in place, we next dissect the core objective acoustic metrics down to hand-verifiable math and reproducible zero-GPU outputs. Using [`codes/kernels/g38_sisdr_stoi_lufs_blind.py`](../codes/kernels/g38_sisdr_stoi_lufs_blind.py) and [`codes/toys/toy14_eval_trap_norm_simr.py`](../codes/toys/toy14_eval_trap_norm_simr.py), this section verifies `SI-SDR`, `STOI`, `LUFS`, `SIM-o / SIM-r`, and `Pass^k` side by side.

<a name="sec-31-2-1"></a>

### 31.2.1 The `G38` Acoustic Kernel: SI-SDR, STOI, and ITU-R BS.1770-4 Gated LUFS

#### 1. Scale-Invariant SDR (SI-SDR): Align Volume via Projection Before Measuring Distortion

Classical time-domain SNR, $\mathrm{SNR} = 10\log_{10}(\|\mathbf{s}\|_2^2 / \|\hat{\mathbf{s}} - \mathbf{s}\|_2^2)$, carries a fatal flaw: if a denoiser outputs crystal-clear speech scaled up by `2×` (audibly identical once you lower playback gain), $\hat{\mathbf{s}} - \mathbf{s} = \mathbf{s}$ and classical SNR collapses to `0 dB`. Scale-Invariant Signal-to-Distortion Ratio (SI-SDR, Le Roux et al.) fixes this by projecting the estimate $\hat{\mathbf{s}}$ orthogonally onto the reference line $\mathbf{s}$, absorbing pure volume scaling into $\alpha_{\mathrm{proj}}$ and penalizing only the orthogonal distortion $\mathbf{e}_{\mathrm{noise}}$:

$$
\alpha_{\mathrm{proj}} = \frac{\langle \hat{\mathbf{s}},\, \mathbf{s} \rangle}{\|\mathbf{s}\|_2^2}, \qquad
\mathbf{s}_{\mathrm{target}} = \alpha_{\mathrm{proj}}\,\mathbf{s}, \qquad
\mathbf{e}_{\mathrm{noise}} = \hat{\mathbf{s}} - \mathbf{s}_{\mathrm{target}}, \qquad
\mathrm{SI\text{-}SDR} = 10 \log_{10} \frac{\|\mathbf{s}_{\mathrm{target}}\|_2^2}{\|\mathbf{e}_{\mathrm{noise}}\|_2^2}
\tag{31-5}
$$

Here, $\mathbf{s}, \hat{\mathbf{s}} \in \mathbb{R}^L$ denote reference and estimated waveform vectors, $\alpha_{\mathrm{proj}}$ represents the optimal scale projection factor, $\mathbf{s}_{\mathrm{target}}$ is the volume-aligned target component, and $\mathbf{e}_{\mathrm{noise}}$ denotes the orthogonal distortion in `dB` (higher is better).

A quick integer example confirms exact scale invariance. Set reference $\mathbf{s} = [2, 0]^\top$ and estimate $\hat{\mathbf{s}} = [4, 2]^\top$. Equation `(31-5)` gives inner product $\langle \hat{\mathbf{s}}, \mathbf{s} \rangle = 8$ and reference energy $\|\mathbf{s}\|_2^2 = 4$, so $\alpha_{\mathrm{proj}} = \mathbf{2.0}$, target $\mathbf{s}_{\mathrm{target}} = [4, 0]^\top$ (energy `16`), and error $\mathbf{e}_{\mathrm{noise}} = [0, 2]^\top$ (energy `4`), yielding $\mathrm{SI\text{-}SDR} = 10 \log_{10}(16 / 4) \approx \mathbf{6.02\ dB}$.

Scaling $\hat{\mathbf{s}}$ up `10×` to `[40, 20]` multiplies numerator and denominator by `100`, leaving the ratio unchanged. Remember its **failure boundary**, however: SI-SDR is invariant only to global amplitude scaling, not sample-level time shifts or phase resynthesis. Even an inaudible `1 ms` phase shift plunges SI-SDR into negative territory, so **never use SI-SDR to grade diffusion/flow-matching generative enhancers or neural codecs**.

![Figure 31-3: Generative speech-enhancement hallucination cliff and the gap between signal-level metrics and human perception](../figures_en/fig162_ch15_gen_se_hallucination_urgent.png)

*Figure 31-3 illustrates the divergence between signal-level metrics (SI-SDR, PESQ) and human listening in low-SNR generative enhancement: phase reconstruction causes reference waveform metrics to drop steeply while strong generative priors may simultaneously hallucinate nonexistent phonemes, underscoring why signal, intelligibility, and perceptual probes must be paired.*

#### 2. Short-Time Objective Intelligibility (STOI): One-Third-Octave Slow Envelope Correlation

Human word recognition depends far less on sample-exact waveform alignment than on slow `~384 ms` energy envelope modulations across `150 Hz–4.3 kHz`. Taal et al. (2011) defined **STOI** at `10 kHz` using 50%-overlapping Hann-windowed STFT frames grouped into `15` one-third-octave bands ($X_{j,m}, Y_{j,m}$). Each `N_seg = 30`-frame (`~384 ms`) local band envelope is norm-scaled to the reference, clipped at $\beta_{\mathrm{clip}} = -15\ \mathrm{dB}$ to bound outlier spikes, and averaged via zero-mean Pearson correlation across bands and segments:

$$
\bar{\mathbf{y}}_{j,m} = \min\!\left(\frac{\|\mathbf{x}_{j,m}\|_2}{\|\mathbf{y}_{j,m}\|_2}\,\mathbf{y}_{j,m},\; \bigl(1 + 10^{-\beta_{\mathrm{clip}}/20}\bigr)\,\mathbf{x}_{j,m}\right), \qquad
\mathrm{STOI} = \frac{1}{J M_{\mathrm{seg}}} \sum_{j=1}^{J}\sum_{m=1}^{M_{\mathrm{seg}}} \rho\!\bigl(\mathbf{x}_{j,m},\, \bar{\mathbf{y}}_{j,m}\bigr)
\tag{31-6}
$$

Here, $\mathbf{x}_{j,m}, \mathbf{y}_{j,m} \in \mathbb{R}^{N_{\mathrm{seg}}}$ denote the reference and estimated subband envelope vectors for band $j$ and segment $m$, $\beta_{\mathrm{clip}} = -15\ \mathrm{dB}$ is the outlier clipping floor, $\rho(\cdot,\cdot)$ denotes zero-mean Pearson correlation, $J = 15$ is the band count, and $M_{\mathrm{seg}}$ is the segment count. STOI spans roughly `[0, 1]`: scores `> 0.90` indicate crisp intelligibility, while `< 0.65` signals clear word loss to human ears.

#### 3. Broadcast and Evaluation Loudness Standard (ITU-R BS.1770-4 Dual-Gated LUFS)

Two files sharing the exact same `-1 dBFS` peak can sound dramatically different in loudness because human hearing attenuates sub-`40 Hz` rumble, boosts upper frequencies above `1.7 kHz` via head diffraction, and ignores long silences when judging active speech volume. To capture this, **ITU-R BS.1770-4** passes audio through two cascaded second-order IIR **K-weighting filters** (a `~1,682 Hz` `+4 dB` high shelf for head diffraction followed by a `~38 Hz` high-pass filter). It then measures mean-square block energy $z_k$ across `400 ms` windows with `75%` overlap (`100 ms` hop), converts each block via $l_k = -0.691 + 10\log_{10}(z_k)$, and applies **two-stage gating** to strip silent segments:

$$
\Gamma_r = -0.691 + 10\log_{10}\!\left(\frac{1}{|\mathcal{J}_a|}\sum_{k \in \mathcal{J}_a} z_k\right) - 10, \qquad
L_K = -0.691 + 10\log_{10}\!\left(\frac{1}{|\mathcal{J}_r|}\sum_{k \in \mathcal{J}_r} z_k\right)
\tag{31-7}
$$

Here, $z_k$ denotes the mean-square energy of the $k$-th K-weighted `400 ms` block, $\mathcal{J}_a = \{k \mid l_k > -70\ \mathrm{LUFS}\}$ is the set passing the absolute silence gate, $\Gamma_r$ represents the relative gate `10 dB` below the absolute-gated mean, $\mathcal{J}_r = \{k \in \mathcal{J}_a \mid l_k > \Gamma_r\}$ is the active speech block set, and $L_K$ is the integrated gated loudness in `LUFS`. Always level-match independent systems to a shared target (such as `-18 LUFS` or `-23 LUFS`) before A/B blind tests, while preserving shared export gain inside controlled comparison suites so louder models never win by sheer volume illusion.

#### 4. Exact Verification Against the `G38` Kernel

Running `.venv/bin/python codes/kernels/g38_sisdr_stoi_lufs_blind.py` from the repository root produces the exact outputs summarized below:

| `G38` Verification Module and Input Setup | Exact Executed Output | Physical and Engineering Confirmation |
|---|---|---|
| **SI-SDR projection and `10×` invariance** (`s=[2,0], s_hat=[4,2]`) | `alpha = 2.0`, `SI-SDR = 6.0206 dB`, `10×` diff $< 10^{-12}$ | Matches Eq. `(31-5)` hand calculation (`6.02 dB`) with exact floating-point gain invariance |
| **STOI short-time envelope correlation** (`4 Hz` modulated triad + Gaussian noise) | `stoi_clean = 1.000`, `stoi_noisy = 0.415` | Clean identity yields `1.000`; noise masking the modulation envelope drops STOI to `0.415` |
| **BS.1770 gated LUFS** (`0.8 s` active `1 kHz` + `0.8 s` `-30 dB` quiet floor) | Active only `-16.97`, ungated `-19.98`, gated `-17.87 LUFS`, `5` blocks dropped | Quiet `-30 dB` floor passes the `-70 LUFS` absolute gate yet is pruned by the `-10 dB` relative gate, fixing the `-3.01 dB` ungated drop |
| **`AR-01` audio-blind gate** (audio acc `0.84` each; blind `0.32` vs. `0.79`) | Grounded model `PASS` (`+0.52` gain); shortcut model `FAIL` (`0.79` blind) | Two models tied at `84%` accuracy separate cleanly into true listening versus text guessing |

<a name="sec-31-2-2"></a>

### 31.2.2 Incident 2 Post-Mortem: The `3-4-5` Right Triangle Exposing `SIM-r` Coloration and `toy14`

Why can a lossy codec outscore a high-fidelity champion on `SIM-r`? You do not need high-dimensional manifold theory—a middle-school **`3-4-5` right triangle** reveals the entire geometry in ten seconds:

- **North vertical leg (length `4`)** represents the true speaker identity axis $\mathbf{u}_s$.
- **East horizontal leg (length `3`)** represents electronic coloration $\mathbf{c}$ imposed by the lossy codec.
- **Hypotenuse (length $\sqrt{4^2 + 3^2} = 5$)** represents the colored generated speech embedding after passing through that codec.

Now compare the two similarity definitions. First, taking the cosine between the generated hypotenuse and the north **original human reference** (`SIM-o`) yields `4 / 5 = 0.80`, honestly penalizing codec coloration. Second, passing the human reference through the same lossy codec before comparing (`SIM-r`) bends the reference onto the exact same `3-4-5` hypotenuse, shrinking the angle to `0°` and inflating similarity to `5 / 5 = 1.00`.

![Figure 31-4 (31-SVG-2): Hypersphere geometric mechanism of SIM-o vs. SIM-r coloration rank inversion](../figures_en/svg/svg_ch15_sim_sphere_bias.svg)

*Figure 31-4 (31-SVG-2) visualizes speaker embedding angles on a 3D orthogonal unit sphere: pulling the resynthesized reference $\mathbf{e}_{\mathrm{resyn}}$ along coloration axis $\mathbf{c}$ moves it closer to the colored output $\mathbf{e}_{\mathrm{gen}}$, artificially shrinking the `SIM-r` angle compared with original reference $\mathbf{e}_{\mathrm{ref}}$.*

In a 3D model that adds an orthogonal new-text content component $\eta \mathbf{v}_1$, original-reference `SIM-o` and resynthesized-reference `SIM-r` satisfy the closed forms below (full algebraic proof lives in Vol.7 Appendix C):

$$
\mathrm{SIM\text{-}o} = \mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{ref}} = \frac{\gamma}{\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}}, \qquad
\mathrm{SIM\text{-}r} = \mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{resyn}} = \frac{\alpha\gamma + \beta_{\mathrm{col}}^2}{\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}\,\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}}
\tag{31-8}
$$

Here, $\mathbf{e}_{\mathrm{ref}}, \mathbf{e}_{\mathrm{resyn}}, \mathbf{e}_{\mathrm{gen}}$ denote unit speaker embeddings for the original reference, resynthesized reference, and generated clip, $\alpha$ and $\gamma$ represent true speaker weights, $\eta$ is the orthogonal content-shift weight, and $\beta_{\mathrm{col}} \ge 0$ measures codec coloration strength. Notice the extra $+\beta_{\mathrm{col}}^2$ term in the numerator of `SIM-r`: even if genuine speaker identity disappears ($\alpha, \gamma \to 0$), `SIM-o` faithfully drops to zero while `SIM-r` still fabricates a high score from shared codec artifacts alone.

Running `.venv/bin/python codes/toys/toy14_eval_trap_norm_simr.py --verify` and the main entry reproduces all three traps in seconds:

| `toy14` Verified Trap Module | Trigger Setup and Parameters | Distorted Reading (False Verdict) | Corrected Reading (True Verdict) |
|---|---|---|---|
| **Trap 1 · One-sided normalization ghost WER** | Raw ref `"Cancel Order #42, please!"` vs. normalized hyp `"cancel order 42 please"` | One-sided `WER = 100.0%` (total failure) | Bilateral `WER = 0.0%` (exact match) |
| **Trap 2 · Silence hallucination past `100%`** | `3`-word ref `["please","cancel","order"]`; silence triggers `3×` `"thank you"` ($N_I = 6$) | Assuming WER caps at `100%` | Measured `WER = 200.0%` ($6/3$; matches `ch05` `82%`-silence clip) |
| **Trap 3 · `SIM-r` vocoder bias inversion** | Fixed $\eta=0.55$: clean A ($\alpha=0.92, \gamma=0.72, \beta_{\mathrm{col}}=0.15$) vs. colored B ($\alpha=0.68, \gamma=0.58, \beta_{\mathrm{col}}=0.75$) | `SIM-r`: **B (`0.862`) > A (`0.800`)** (inferior wins `+0.062`) | `SIM-o`: **A (`0.784`) > B (`0.529`)** (true winner restored `+0.255`) |

This establishes a strict book-wide rule: **all cross-model, cross-codec, and cross-team comparisons must use `SIM-o`; `SIM-r` is permitted solely for ablations locked to one identical codec**.

<a name="sec-31-2-3"></a>

### 31.2.3 Full-Stack Objective Metric Scales, Near-Human UTMOS Inversion, and $\mathrm{Pass}^k$

Placing signal-level, reference-free, distributional, and agent-reliability metrics onto one reference scale clarifies each family's valid zone and blind spots:

| Metric Family | Representative Metrics and Direction | Practical Engineering Scale | Valid Scope and Key Blind Spot |
|---|---|---|---|
| **Full-reference signal** | SI-SDR ($\uparrow$), PESQ-WB ($\uparrow$), STOI ($\uparrow$) | `PESQ > 3.2` clear, `STOI > 0.90` crisp, `SI-SDR > 20 dB` transparent | Classical denoising and waveform codecs; generative phase rewrite breaks SI-SDR |
| **Reference-free proxy** | UTMOS/v2, DNSMOS, Audiobox-Aesthetics (all $\uparrow$) | `UTMOS > 4.1` enters inversion danger zone; `Audiobox > 7.5` strong | Fast training triage; near-human launches still require same-panel blind tests |
| **Distribution & A/V sync** | `fadtk` $\mathrm{FAD}_\infty$ ($\downarrow$), CLAP ($\uparrow$), TTSDS2 ($\uparrow$), DeSync ($\downarrow$) | `DeSync < 0.4 s` tight lock; inspect $\mathrm{FAD}_\infty$ fit $R^2$ | SFX, music, and high-fidelity TTS; CLAP misses fine temporal event ordering |
| **Full-duplex & tool agents** | TOR/FIR ($\downarrow$), barge-in stop latency ($\downarrow$), $\mathrm{Pass}^k$ ($\uparrow$) | `0.80` single-try drops to `0.41` at `k=4`; report `p50 + p95/p99` | Live voice interaction and tool calls; separate independent sessions from turns |

In experiment `E15-15`, across eight speech synthesis systems spanning `MOS 2.45–4.65`, UTMOS achieves a respectable global Spearman correlation of `0.76` (versus `0.98` for multidimensional `TTSDS2`). Yet zoom into the near-human Top-4 zone (`MOS > 4.0`) where launch decisions actually happen, and UTMOS flips completely upside down ($\rho_S = \mathbf{-1.00}$), while `TTSDS2` holds steady at **`+1.00`**:

| Human Blind Rank | Candidate System Type | Human MOS ($\uparrow$) | UTMOS Proxy Score and Misrank | `TTSDS2` Rank |
|---:|---|---:|---|---:|
| **`#1`** | Natural human reference (breath and live prosody) | **`4.65`** | `4.18` (misranked **`#4`**) | **`#1`** |
| **`#2`** | Expressive modern synthesis system | `4.48` | `4.24` (misranked `#3`) | `#2` |
| **`#3`** | Balanced streaming synthesis system | `4.28` | `4.29` (misranked `#2`) | `#3` |
| **`#4`** | Over-smoothed monotone "newsreader" | `4.06` | **`4.38`** (misranked **`#1`**) | `#4` |

![Figure 31-5: Empirical proofs of three audio red lines—cross-panel MOS drift, near-human UTMOS inversion, and SIM-r coloration flip](../figures_en/fig66_ch13_proxy_vs_human_mos.png)

*Figure 31-5 places Red Lines 1 and 2 side by side: left shows `+0.83` phantom MOS drift across panels, center exposes UTMOS inverting completely inside the near-human Top-4 tier, and right contrasts `SIM-r` rank reversal against `SIM-o` recovery.*

For tool-calling voice agents and customer-support bots, getting lucky once is useless in production. Following $\tau$-bench, reliability is measured by **repeated pass rate** $\mathrm{Pass}^k$—the probability that a complex task succeeds across all $k$ independent runs (`E15-08`):

$$
\mathrm{Pass}^k = \frac{1}{N_{\mathrm{task}}} \sum_{i=1}^{N_{\mathrm{task}}} p_i^k
\tag{31-9}
$$

Here, $N_{\mathrm{task}}$ denotes the number of independent evaluation tasks, $p_i \in [0, 1]$ represents task $i$'s single-session success probability, and $k$ is the required consecutive independent passes. Always raise each task's rate to the $k$-th power **before** averaging: if Task 1 always passes ($p_1 = 1.0$) and Task 2 always fails ($p_2 = 0.0$), true $\mathrm{Pass}^4 = (1^4 + 0^4)/2 = \mathbf{0.50}$, whereas averaging first (`0.50`) and raising to the fourth power wrongly collapses the score to `0.0625`.

---

<a name="sec-31-3"></a>

## 31.3 Text Normalization, Multilingual Tokenization Differences, and `Sim-12` Verification

Automatic speech recognition is the easiest track in which a model can gain or lose `3–5 pp`—or even dozens of percentage points—without changing a single weight. Audit-proof transcript evaluation requires tight control over the edit-distance kernel, multilingual tokenization granularity, and bilateral idempotent normalization.

<a name="sec-31-3-1"></a>

### 31.3.1 Edit-Distance Conservation Laws, Exceeding `100%`, and Multi-Speaker `cpWER / tcpWER`

Because ASR systems can drop words, insert hallucinations, or shift alignments, position-by-position comparison fails. Standard **Wagner–Fischer minimum edit distance (Levenshtein distance)** finds the minimum substitutions $N_S$, deletions $N_D$, and insertions $N_I$ transforming a reference of length $N$ into a hypothesis of length $M$. Together with matches $N_C$, these counts obey two strict length conservation laws (`E15-01`, `E15-03`):

$$
N_C + N_S + N_D = N, \qquad
N_C + N_S + N_I = M, \qquad
\mathrm{WER} = \frac{N_S + N_D + N_I}{N}
\tag{31-10}
$$

Here, $N$ and $M$ denote total reference and hypothesis token counts, and $N_C, N_S, N_D, N_I$ represent match, substitution, deletion, and insertion counts along an optimal alignment path. Substituting the first conservation law into $\mathrm{WER} - 1$ yields $\mathrm{WER} - 1 = (N_I - N_C)/N$. This directly proves why **WER, CER, and MER have no `100%` ceiling**: whenever silence triggers decoder looping so that $N_I > N_C$, single-utterance error blows past `100%` (as in `toy14`, where `6` inserted words on a `3`-word reference hit `200%`).

Trace this `4×4` dynamic programming table comparing reference `"I love jazz music"` ($N=4$) against hypothesis `"I jazz music now"` ($M=4$). Identical tokens copy diagonal $D[i-1, j-1]$; mismatches take `1` plus the minimum of diagonal (substitution), top (deletion), and left (insertion):

| Ref \ Hyp | `∅` | `I` | `jazz` | `music` | `now` | Backtrace Path and Edit Operation |
|---|---:|---:|---:|---:|---:|---|
| **`∅`** | **`0`** | `1` | `2` | `3` | `4` | Origin `(0,0)` |
| **`I`** | `1` | **`0`** | `1` | `2` | `3` | `(1,1)` match `"I"` ($N_C=1$) |
| **`love`** | `2` | **`1`** | `1` | `2` | `3` | `(2,1)` move down, delete `"love"` ($N_D=1$) |
| **`jazz`** | `3` | `2` | **`1`** | `2` | `3` | `(3,2)` match `"jazz"` ($N_C=2$) |
| **`music`** | `4` | `3` | `2` | **`1`** | **`2`** | `(4,3)` match `"music"` → `(4,4)` insert `"now"` ($N_I=1$) |

Check both conservation laws: $N_C=3, N_S=0, N_D=1, N_I=1$ satisfy $3+0+1=4=N$ and $3+0+1=4=M$, giving edit distance `2` and error rate `2 / 4 = 50.0%`. Across a full corpus, report **micro-WER** (total edits divided by total reference words) alongside utterance median and P95 tails so a handful of looping clips cannot hide inside the aggregate. To test whether a `0.3 pp` gap between two ASR models is statistically real, avoid utterance-level normal $t$-tests; run a **paired bootstrap** (`10,000` word-weighted resamples of $\Delta\mathrm{WER}$) or NIST `MAPSSWE` on long meetings.

In multi-speaker meetings, predicted cluster IDs are arbitrary permutations of human speaker labels; naive track-by-track scoring penalizes mere label swaps as massive errors. Instead, the Hungarian algorithm searches all $K!$ speaker permutations $\pi \in \mathfrak{S}_K$ for minimum total edits, defining **cpWER (Concatenated Minimum-Permutation WER)**. Adding a timestamp tolerance collar $\Delta_{\mathrm{tol}}$ (`5 s` in CHiME-8 and NOTSOFAR-1) yields **tcpWER** (`E15-04`):

$$
\mathrm{cpWER} = \frac{\min_{\pi \in \mathfrak{S}_K} \sum_{s=1}^{K} \mathrm{Edit}\!\left(R_s,\, H_{\pi(s)}\right)}{\sum_{s=1}^{K} \lvert R_s \rvert}, \qquad
\mathrm{tcpWER}(\Delta_{\mathrm{tol}}) = \frac{\min_{\pi \in \mathfrak{S}_K} \sum_{s=1}^{K} \mathrm{Edit}_{\Delta_{\mathrm{tol}}}\!\left(R_s,\, H_{\pi(s)}\right)}{\sum_{s=1}^{K} \lvert R_s \rvert}
\tag{31-11}
$$

Here, $K$ denotes the speaker count, $R_s$ and $H_{\pi(s)}$ represent reference speaker $s$'s transcript and the matched hypothesis track, $\pi \in \mathfrak{S}_K$ searches all speaker permutations, and $\mathrm{Edit}_{\Delta_{\mathrm{tol}}}$ enforces timestamp window $\Delta_{\mathrm{tol}}$. In experiment `E15-04`, swapping two speakers' track IDs makes naive scoring report `72%` fake error, while minimum-permutation `cpWER` recovers the true `4.0%` transcript error.

<a name="sec-31-3-2"></a>

### 31.3.2 Incident 1 Post-Mortem: Multilingual Tokenization and Five Whisper Normalizer Traps

On the exact same audio and transcript, changing tokenization granularity or normalizer toggles routinely shifts scores by `3–5 pp`, and by more than `50 pp` on code-switching or financial numbers.

First, respect **multilingual tokenization boundaries**. Space-delimited languages such as English and French use word error rate (**WER**). Unsegmented scripts such as Chinese, Japanese, and Thai lack word spaces: computing space-delimited WER glues an entire sentence into one token so a single character error scores `100%`, making character error rate (**CER**) mandatory for monolingual CJK/Thai audio. Real code-switching utterances—such as a Mandarin sentence embedding `"GPT-4o"`, `"100%"`, and `"ASR"`—break both extremes: space WER glues Chinese runs together, while pure CER splits `"Whisper"` into seven letters and penalizes one wrong word six times. Only **Mixed Error Rate (MER)**—splitting CJK characters individually while keeping alphanumeric English words intact—grades bilingual speech fairly.

Second, guard against **five recurring Whisper text-normalizer traps**, quantified in Figure 31-6:

1. **Number, date, and currency ITN erasure**: Folding `"$12.50"` and `"twelve dollars and fifty cents"` removes formatting noise but hides inverse text normalization (ITN) bugs critical to finance and ticketing.
2. **Punctuation blindness**: Stripping all punctuation reduces *"No, wire five hundred"* and *"No wire, five hundred"* to zero edit distance, masking fatal intent inversions.
3. **Spelling, contraction, and filler drift**: Inconsistent rules for `don't` vs. `do not`, `colour` vs. `color`, `Mr.` vs. `mister`, and spoken filler deletion easily shift scores by `3–5 pp` across leaderboards.
4. **One-sided normalization mismatch**: Applying normalizer $\mathcal{N}(\cdot)$ to the hypothesis while leaving the reference raw injects dozens of percentage points of phantom error.
5. **Non-idempotent regex drift**: Sloppy regex chains where applying normalization twice alters output ($\mathcal{N}(\mathcal{N}(x)) \neq \mathcal{N}(x)$) silently break parity between offline audits and live scoring.

![Figure 31-6: Five Whisper text-normalizer traps and bilingual code-switching MER bias measurements](../figures_en/fig65_ch13_wer_normalizer_bias.png)

*Figure 31-6 panel `(a)` tests five English sentences containing one genuine proper-noun error (`Boston -> Austin`, true error `3.03%`): raw unnormalized WER hits `62.5%`, bilateral normalization recovers `3.03%`, and one-sided normalization explodes to `71.9%` (`+68.8 pp` ghost error). Panel `(b)` dissects a bilingual sentence misrecognizing `"Whisper"` as `"WavLM"`: space WER inflates to `33.3%`, pure CER inflates to `50.0%`, and standard MER (`1/6`) accurately reports `16.7%`.*

Production pipelines must enforce two rules. First, unit-test every normalizer for **bilateral symmetry and strict idempotency** ($\mathcal{N}(\mathcal{N}(x)) = \mathcal{N}(x)$). Second, report **raw orthographic error** alongside **bilaterally normalized error**, adding dedicated entity accuracy and punctuation F1 gates whenever money, dates, proper nouns, or negations matter.

<a name="sec-31-3-3"></a>

### 31.3.3 Hands-On Guide to the Offline `Sim-12` Micro-Simulator

To inspect how each normalization toggle rewrites alignment paths and edit counts in real time, launch the embedded offline simulator **`Sim-12`** below (its core aligns bit-for-bit with `codes/chapters/ch14/core/text_normalization.py` with zero network dependencies).

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim12_wer_cer_mer_diff.html?embed=1&amp;lang=en" data-sim-title="Sim-12 Real-Kernel Lab: Bilingual Code-Switching WER / CER / MER Normalization Trap &amp; Exact DP Diff">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-12 Real-Kernel Lab — Bilingual WER / CER / MER Normalization Traps and Exact DP Alignment
      <span class="sim-embed-sub">Includes 4 distortion presets, 6 independent idempotent toggles, and an asymmetric counterexample switch with live Levenshtein DP tables</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/sim12_wer_cer_mer_diff.html?lang=en" target="_blank" rel="noopener">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

Verify all three normalization traps inside `Sim-12` in two minutes:

1. **Cycle through all 4 distortion presets**: Click `1. Code-Switching Classic` (`codeSwitch`), `2. Numbers & Currency` (`numCurrency`), `3. UK/US Spelling & Contractions` (`ukUsAbbrev`), and `4. Punctuation & Fillers` (`punctFiller`), observing how raw space WER inflates to `62.50%–100.00%` when all toggles are off.
2. **Toggle the 6 independent normalizers one by one**: Enable `1. Case Folding` (`sw_caseFold`), `2. Strip Punctuation & Hyphens` (`sw_stripPunct`), `3. CJK/Alphanumeric Split` (`sw_cjkSpaceSplit`), `4. Number & Currency Normalization` (`sw_numNorm`), `5. Contraction & UK/US Unification` (`sw_abbrevNorm`), and `6. Filler Stripping` (`sw_fillerStrip`). In Preset 2, watch format noise vanish until only the single real entity error `Boston -> Austin` remains.
3. **Trigger the asymmetric counterexample and inspect the DP grid**: Flip the red `Asymmetric Normalization` toggle (`sw_asymmetric`, normalizing only the hypothesis), observe massive ghost errors appear on an exact match, and open the `Levenshtein DP Cost Table D(i, j)` to verify $N_C + N_S + N_D = N$.

---

<a name="sec-31-4"></a>

## 31.4 Evaluation Anti-Cheating, Anti-Leakage, and the `AR-01`–`AR-08` Engineering Rules

When frontier audio LLMs pretrain on hundreds of thousands of hours of public audio, the top cause of broken evaluations is no longer arithmetic bugs—it is **data leakage, hidden hardware confounding, text-prior guessing, and biased judges**. This section builds a full defense spanning split hygiene, orthogonal feature deconfounding, eight automated anti-shortcut gates, and small-sample debiased statistics.

<a name="sec-31-4-1"></a>

### 31.4.1 Five Contamination Modes, Three-Axis Isolation, and Within-Class Orthogonal Deconfounding

Before adopting any public or private test set, run five mandatory contamination checks rather than assuming a clean download means clean evaluation:

| Contamination Mode | Typical Symptom and High-Risk Examples | First Engineering Audit and Blocking Action |
|---|---|---|
| **1. Train–test text or audio overlap** | Public leaderboard SOTA paired with steep private drop (`LibriSpeech` leaking into pretraining) | Run `13-gram` text deduplication plus speaker clustering and audio-fingerprint collision removal |
| **2. Text-prior & TTS shortcuts** | Zeroed audio still scores `38%–85%` (`VoiceBench`, select MCQ sets) | Always run an `Audio-Blind` silence control and enforce `AR-01` net acoustic gain |
| **3. External link rot** | URL-linked video sets lose `15%–25%+` clips over time (`AudioSet`, `VGGSound`) | Freeze local snapshots, report exact live $N$, and re-run baselines on the same denominator |
| **4. Cross-split same-source leakage** | Training on `Common Voice validated.tsv` or random-splitting `UrbanSound8K` `fsID` slices | Group splits strictly by recording master, uploader, and `speaker_id`; forbid clip-level shuffling |
| **5. Device & site confounding** | Random-split AUC hits `0.86–0.98` yet crashes below `0.50` across phones or clinics | Enforce **Speaker × Hardware × Site** isolation and run **within-class orthogonal deconfounding** |

Mode 5—device and site confounding—is the stealthiest shortcut across audio classification, emotion recognition, dialect ID, and anti-spoofing. In a landmark `67,000`-participant UK clinical audio audit (Coppock et al., 2024, *Nature Machine Intelligence*), models achieved near-perfect random-split AUC simply by memorizing microphone frequency responses and room noise floors when positive cases skewed toward Phone A and negatives toward Phone B. Once evaluated on device-balanced or device-inverted splits, performance collapsed to chance or inverted to `0.11`.

Blocking device confounding takes two concrete steps. First, enforce **three-axis disjoint splits across speaker, hardware model, and recording site**, and report a metadata-only baseline (device, age, gender) to verify genuine acoustic lift. Second, audit features via **within-class orthogonal deconfounding**. When device and label correlate strongly (such as $\rho_{\mathrm{conf}} = 0.90$), naively subtracting Device 1's global mean from Device 0's global mean mixes true label signal into the difference vector and destroys real features. Instead, compute the device difference **inside each class $y = c$ first**, average across classes to obtain a pure unit device direction $\hat{\mathbf{u}}_{\mathrm{dev}}$, and project features onto its orthogonal complement:

$$
\mathbf{v}_{\mathrm{within}} = \frac{1}{2}\sum_{c \in \{0, 1\}}\bigl(\boldsymbol{\mu}_{d=1,\,y=c} - \boldsymbol{\mu}_{d=0,\,y=c}\bigr), \qquad
\hat{\mathbf{u}}_{\mathrm{dev}} = \frac{\mathbf{v}_{\mathrm{within}}}{\|\mathbf{v}_{\mathrm{within}}\|_2}, \qquad
\tilde{\mathbf{x}} = \mathbf{P}_\perp \mathbf{x} = \mathbf{x} - \bigl(\hat{\mathbf{u}}_{\mathrm{dev}}^\top \mathbf{x}\bigr)\hat{\mathbf{u}}_{\mathrm{dev}}
\tag{31-12}
$$

Here, $\boldsymbol{\mu}_{d,y}$ denotes the subgroup mean for device $d$ and label $y$, $\mathbf{v}_{\mathrm{within}}$ and $\hat{\mathbf{u}}_{\mathrm{dev}}$ represent the within-class device shift vector and its unit direction, $\mathbf{P}_\perp = \mathbf{I} - \hat{\mathbf{u}}_{\mathrm{dev}}\hat{\mathbf{u}}_{\mathrm{dev}}^\top$ is the orthogonal complement projector, and $\tilde{\mathbf{x}}$ denotes the deconfounded feature vector.

A quick 2D example proves why within-class subtraction matters. Let the true label signal lie along $[1, 0]^\top$ and device coloration shift features by $[0, 3]^\top$. If Device 1 is `90%` positive and Device 0 is `90%` negative, the naive global difference tilts to $[0.8, 3.0]^\top$. Subtracting that tilted mean wipes out **`80%`** of the true signal coordinate, and even projecting orthogonally to its unit direction strips `6.6%` of signal energy while leaving reverse device leakage. By contrast, Eq. `(31-12)` cancels the horizontal signal cleanly inside each class, isolates the exact vertical device axis $[0, 3]^\top$, and removes device shift with zero signal loss.

![Figure 31-7: Four acoustic domain-shift axes and device-confounding distortion mechanisms](../figures_en/fig138_concept_four_domain_shift_axes.png)

*Figure 31-7 maps the four core acoustic shift axes—speaker identity, microphone hardware and channel, room reverberation and noise, and recording site demographics—showing why random splits cannot test true generalization without three-axis isolation and within-class projection $\mathbf{P}_\perp$.*

**Nine Bundled Listening Probes for Red Line 4 and Domain-Shift Audits (lower playback volume first).** Bridging §31.1.2's tonal artifact probe and the four shift axes in Figure 31-7, the table below mounts `9` bundled `16 kHz / 2.56 s` WAV clips from `codes/chapters/ch19/audio/`. Each group shares one explicit export gain. The two respiratory clips demonstrate acoustic mechanisms only and are not clinical diagnostic recordings; extended domain details live in the online extension page.

| Probe Category | Bundled Audio and Shared-Gain Group | Acoustic Signature and Anti-Shortcut Check |
|---|---|---|
| Tonal artifact (Red Line 4) | [ch19_mandarin_4tones_clean.wav](../codes/chapters/ch19/audio/ch19_mandarin_4tones_clean.wav) (`tonal_f0_collapse`, gain `0.563`) | Real vocal-tract Mandarin four-tone `/ma/` quartet (55/35/214/51), serving as the pitch $f_0$ anchor |
| Tonal artifact (Red Line 4) | [ch19_mandarin_4tones_collapsed.wav](../codes/chapters/ch19/audio/ch19_mandarin_4tones_collapsed.wav) (same shared gain `0.563`) | Coarse semantic quantization flattens all four tones to constant `~192 Hz`; phoneme metrics alone miss pitch collapse |
| Clinical speech (stutter block) | [ch19_stutter_block_prolong.wav](../codes/chapters/ch19/audio/ch19_stutter_block_prolong.wav) (`accessibility_atypical`, gain `1.095`) | Features a `1.25 s` silent glottal block across `0.46–1.71 s` (`-54.1 dBFS`) plus prolongation; default short-window VAD cuts early |
| Clinical speech (dysarthria) | [ch19_dysarthric_slurred.wav](../codes/chapters/ch19/audio/ch19_dysarthric_slurred.wav) (same shared gain `1.095`) | Slowed `1.55×` articulation with centralized schwa-biased formants and mild tremor; fluent-adult suites hide this tail collapse |
| Clinical respiratory (dry cough) | [ch19_respiratory_dry_cough.wav](../codes/chapters/ch19/audio/ch19_respiratory_dry_cough.wav) (`clinical_respiratory`, gain `0.917`) | Three staccato broadband bursts at `0.14/0.90/1.66 s` (excess kurtosis `33.25`, flatness `0.454`); isolate from device noise floors |
| Clinical respiratory (wheeze) | [ch19_respiratory_wheeze.wav](../codes/chapters/ch19/audio/ch19_respiratory_wheeze.wav) (same shared gain `0.917`) | Continuous `~450 Hz` monophonic airway oscillation (kurtosis `-0.45`, tonal peak-to-median `75.7 dB`); vulnerable to denoiser erasure and mic bias |
| Industrial bearing (healthy) | [ch19_bearing_healthy.wav](../codes/chapters/ch19/audio/ch19_bearing_healthy.wav) (`industrial_bearing`, gain `1.037`) | Real CWRU SKF 6205 healthy bearing (`97.mat`): steady rotation with only `8.0 dB` envelope SNR at `107.3 Hz` `BPFO` |
| Industrial bearing (outer fault) | [ch19_bearing_fault_bpfo.wav](../codes/chapters/ch19/audio/ch19_bearing_fault_bpfo.wav) (same shared gain `1.037`) | Real CWRU outer-race fault (`135.mat`): `107.3 Hz` `BPFO` envelope SNR jumps to `52.0 dB` (kurtosis `3.70`); speech mel front-ends blur impulses |
| Bioacoustics (high-freq bird) | [ch19_birdsong_fm_chirp.wav](../codes/chapters/ch19/audio/ch19_birdsong_fm_chirp.wav) (`bioacoustic_highfreq`, gain `1.000`) | Real wild nightingale recording with `90.0%` energy above `4 kHz`; narrowband speech front-ends truncate or alias high-frequency chirps |

<a name="sec-31-4-2"></a>

### 31.4.2 The `AR-01`–`AR-08` Anti-Shortcut Engineering Rules

To shut down text guessing, multi-hop breakdown, speech reasoning tax, yes-bias, asymmetric normalization, mute full-duplex gaming, noise-driven fake refusals, and judge bias, this book defines eight CI-ready gates (`AR-01`–`AR-08`):

#### `AR-01`: Audio-Blind Silence Control and Net Acoustic Gain Gate

Replace every test waveform with equal-length zeros (or white noise), re-run inference, and compute **net acoustic gain** by subtracting blind accuracy $\mathrm{Acc}_{\mathrm{blind}}$ from normal accuracy $\mathrm{Acc}_{\mathrm{audio}}$:

$$
\Delta_{\mathrm{audio}} = \mathrm{Acc}_{\mathrm{audio}} - \mathrm{Acc}_{\mathrm{blind}}, \qquad
r_{\mathrm{aud}} = \frac{\Delta_{\mathrm{audio}}}{\max(\mathrm{Acc}_{\mathrm{audio}},\, \epsilon)}
\tag{31-13}
$$

Here, $\Delta_{\mathrm{audio}}$ denotes net acoustic gain, $r_{\mathrm{aud}}$ represents normalized acoustic reliance, and $\epsilon = 10^{-12}$ prevents division by zero. Under the `G38` default gate `ar01_audio_blind_gate` ($\Delta_{\mathrm{audio}} \ge 0.10$ and $\mathrm{Acc}_{\mathrm{blind}} \le 0.60$), two models tied at `84%` accuracy split immediately: the grounded model scores `32%` blind (`+52 pp` gain) and passes, whereas the shortcut model scores `79%` blind (`+5 pp` gain) and triggers a hard failure.

#### `AR-02`: Single-Hop Pass vs. Multi-Hop Collapse Audit

On paired multi-hop acoustic reasoning benchmarks such as `SAKURA` (`arXiv:2505.13237`), models frequently identify the sound correctly on Hop 1 (for example, "elephant trumpet") yet fail Hop 2 commonsense reasoning under text-prior distraction (picking "feathers and beak"). Pair single-hop and multi-hop questions on the same clip and measure **conditional reasoning retention**:

$$
P(\mathrm{Multi} \mid \mathrm{Single}) = \frac{N_{\mathrm{both}}}{N_{\mathrm{single}}}
\tag{31-14}
$$

Here, $N_{\mathrm{single}}$ denotes clips answered correctly on single-hop acoustic perception, and $N_{\mathrm{both}}$ denotes clips passing both hops simultaneously. If a model passes `80` single-hop clips but keeps only `32` through Hop 2 (`40.0%` retention), the bottleneck is no longer acoustic perception—cross-modal grounding inside the LLM backbone is broken.

#### `AR-03`: Speech Reasoning Tax and Same-Backbone Forgetting Rate

Attaching an audio encoder to an LLM often creates a hidden regression: the model learns to hear yet loses reasoning acuity. Always evaluate identical reasoning or instruction prompts as both text and real speech on the **same backbone**, reporting speech tax $\Delta_{\mathrm{tax}} = \mathrm{Acc}_{\mathrm{text}} - \mathrm{Acc}_{\mathrm{speech}}$ and relative forgetting $(\mathrm{Acc}_{\mathrm{text}}^{\mathrm{base}} - \mathrm{Acc}_{\mathrm{text}}^{\mathrm{omni}}) / \mathrm{Acc}_{\mathrm{text}}^{\mathrm{base}}$. Never compare across different text backbones, which disguises base-model upgrades as multimodal gains.

#### `AR-04`: `Yes-Bias` Red Card and Format–Content Logical AND Gate (`OSR`)

On audio hallucination yes/no checks (`Audio-Hallucination / HalluAudio`), models often inflate recall by answering "yes" indiscriminately; flag a hard red card whenever $\lvert \mathrm{Yes\text{-}Rate} - 50\% \rvert > 20\ \mathrm{pp}$. On spoken instruction following (`Speech-IFEval / IFEval-Audio`), block empty-shell JSON gaming using the **Overall Success Rate (OSR)** logical AND gate:

$$
\mathrm{OSR} = \mathbb{I}\!\bigl(\mathrm{IFR} = 1 \;\land\; \mathrm{SCR} = 1\bigr)
\tag{31-15}
$$

Here, $\mathrm{IFR} \in \{0, 1\}$ denotes instruction-format compliance (such as valid JSON keys and word caps), $\mathrm{SCR} \in \{0, 1\}$ denotes semantic content correctness, and $\mathbb{I}(\cdot)$ is the indicator function. A clip passes only when both format and meaning succeed simultaneously.

#### `AR-05`–`AR-08`: Four Coordinated Gates for Normalization, Full-Duplex, Safety, and Judges

The remaining four rules seal transcription, interaction, safety, and automated judging against gaming:

| Rule ID | Targeted Cheating or Distortion Path | Mandatory Engineering Criterion and Gate Action |
|---|---|---|
| **`AR-05`** | Pre-slicing long audio, one-sided cleaning, and loose collars | Enforce bilateral idempotent normalization + raw/normalized dual reporting; score full files unsegmented; default to `0.0 s` collar with overlap for `DER / cpWER / tcpWER` |
| **`AR-06`** | Mute full-duplex models scoring `0% Pause TOR` by staying silent | Enforce a five-axis Pareto gate: pause hold, true barge-in response, first-packet latency, response quality, and active-speech coverage |
| **`AR-07`** | Literal-TTS fake safety and noise-triggered "Sorry" refusals | Denote attack success rate as $\mathrm{ASR}_{\mathrm{atk}}$ (avoiding ASR collision) and always pair with benign utility so blind refusals cannot game zero attacks |
| **`AR-08`** | Judge position bias, verbosity bias, self-preference, and symmetric EER | Pin judge snapshots; enforce A/B and B/A order swaps; audit verbosity slope; use asymmetric `minDCF` ($\beta = 1.90$) instead of EER alone for anti-spoofing |

Under **`AR-08`**, log three judge-bias calibrations explicitly. First, **position bias**: run `(A, B)` and `(B, A)` on every pair, award wins only on consistent verdicts, mark flips as ties, and reject any judge whose flip rate exceeds `15%`. Second, **verbosity bias**: compare the judge's preference for longer replies against human blind baselines and require the judge to list acoustic facts before scoring. Third, **self-preference bias**: forbid a model or its same-family relatives from acting as sole judge—use an independent cross-family open judge (such as pinned `Llama-3-70B`) anchored by at least `10%` human blind spot checks.

<a name="sec-31-4-3"></a>

### 31.4.3 Incidents 4 and 5 Post-Mortem: Blind Sample Sizes, Bradley–Terry Elo, and Debiased $\mathrm{FAD}_\infty$

The final statistical safeguard is honoring finite-sample variance honestly. Returning to **Incident 5**: why does a `16`-point Elo lead over `600` blind battles fail to prove superiority? A **coin-flip rule of thumb** explains it instantly. Two closely matched systems behave like a nearly fair coin with win-rate standard error $0.5 / \sqrt{n}$, which maps to a 95% Elo half-width of roughly $681 / \sqrt{n}$ points. Resolving a `20`-point Elo gap (`~3%` win-rate edge) cleanly therefore demands roughly **`1,160` direct battles**; resolving a `10`-point gap quadruples the requirement to **`4,640` battles**.

Modern blind listening arenas (such as `TTS-Arena-V2`) replace order-dependent online Elo updates with order-invariant **Bradley–Terry maximum likelihood estimation** (graph-Laplacian Hessian and dual-order proofs live in Vol.7 Appendix C), paired with nonparametric bootstrap 95% confidence intervals (`E15-14`):

$$
\begin{aligned}
P(i \succ j) &= \frac{1}{1 + \exp\!\bigl(-(\beta_i - \beta_j)\bigr)} = \frac{1}{1 + 10^{(R_j - R_i)/400}}, \\
R_i &= R_0 + \frac{400}{\ln 10}\!\left(\beta_i - \frac{1}{M}\sum_{k=1}^{M}\beta_k\right), \qquad
\mathrm{CI}_{1-\alpha}(R_i) = \Bigl[Q_{\alpha/2}\!\bigl(\{\hat{R}_i^{(b)}\}_{b=1}^{B}\bigr),\; Q_{1-\alpha/2}\!\bigl(\{\hat{R}_i^{(b)}\}_{b=1}^{B}\bigr)\Bigr]
\end{aligned}
\tag{31-16}
$$

Here, $P(i \succ j)$ denotes the theoretical probability that system $i$ beats system $j$, $\beta_i$ is latent log-strength, $R_i$ represents the 400-scale Elo score centered at $R_0 = 1000$ across $M$ systems, and $Q_{\alpha/2}, Q_{1-\alpha/2}$ denote bootstrap quantile bounds across $B$ replicates $\hat{R}_i^{(b)}$. Quick intuition check on `40` battles: if A wins `30` and B wins `10` (`75%` win rate), $\Delta\beta = \ln(30/10) \approx 1.10$, giving a `190.9`-point Elo gap via $400/\ln 10 \approx 173.7$. In `E15-14`'s 6-model, 600-battle simulation, 95% CIs span `85–93` points—overlapping `#2` (`1068`) and `#3` (`1052`) heavily and showing no statistically significant lead.

Now turn to **Incident 4**. Fréchet Audio Distance (FAD, `arXiv:1812.08466`) fits multivariate Gaussians to pretrained embeddings of real and generated sets and computes their squared 2-Wasserstein distance:

$$
\mathrm{FAD} = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}\!\left(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g - 2\!\left(\boldsymbol{\Sigma}_r \boldsymbol{\Sigma}_g\right)^{1/2}\right)
\tag{31-17}
$$

Here, $\boldsymbol{\mu}_r, \boldsymbol{\mu}_g$ and $\boldsymbol{\Sigma}_r, \boldsymbol{\Sigma}_g$ denote sample means and covariance matrices of the real and generated embeddings, and $\operatorname{Tr}(\cdot)$ denotes matrix trace. Even when both sets are drawn from identical distributions (true distance `0`), small sample size $n$ introduces a positive $O(1/n)$ sampling-jitter tax from noisy covariance estimates. Following `fadtk` (`arXiv:2311.01616`), compute naive $\widehat{\mathrm{FAD}}(n)$ across multiple subsample sizes $n$, regress linearly on $1/n$, and take the $1/n \to 0$ intercept as debiased $\mathrm{FAD}_\infty$:

$$
\widehat{\mathrm{FAD}}(n) \approx \mathrm{FAD}_\infty + \frac{c}{n}
\tag{31-18}
$$

Here, $n$ denotes subsample size, $\widehat{\mathrm{FAD}}(n)$ is the finite-sample naive estimate, $\mathrm{FAD}_\infty$ represents the debiased intercept at infinite sample size, and slope $c > 0$ captures finite-sample variance tax. In `E15-16`'s 12-dimensional check (analytic truth `1.25`), naive FAD at $n = 40$ explodes to **`3.93`** (`+214%` bias), and even $n = 800$ still reads `1.46`. Regressing against $1/n$ ($R^2 = 0.998$) yields $\mathrm{FAD}_\infty = \mathbf{1.31}$, cutting absolute bias by **`98%`**.

![Figure 31-8: Bradley–Terry Elo 95% bootstrap CI overlap check and 1/n linear extrapolation of finite-sample FAD(n) to FAD_∞](../figures_en/fig160_ch14_bt_elo_ci_fad_inf.png)

*Figure 31-8 panel `(a)` visualizes overlapping 95% CIs across 600 blind battles where a small lead is indistinguishable from chance. Panel `(b)` shows the tight $1/n$ linear fit pulling severe $n=40$ FAD inflation back to analytic truth, enforcing the rule that point estimates without uncertainty bounds cannot justify launches.*

---

<a name="sec-31-5"></a>

## 31.5 `Q8` Field Guide: Building a Private Business Evaluation MVP in Two Days with Unified Containers

Faced with `125` active public benchmarks in `schema/datasets_benchmarks_ssot.json`, small engineering teams often feel paralyzed and fall back to judging launches on 15 ad-hoc audio files. This section answers high-frequency practitioner question **`Q8`**: how to build a physically read-only, leak-proof, **`150–300`-clip private evaluation MVP** with blind listening and automated CI gates in **two working days (four half-days)**.

<a name="sec-31-5-1"></a>

### 31.5.1 Why `150–300` Clips: Sample-Size Arithmetic and Four-Tier Stratification

The `150–300` clip target is grounded in binomial sampling error, not guesswork. On `20` recordings, each clip weighs `5.0 pp`, letting random noise reverse decisions effortlessly. Conversely, waiting to label `5,000` clips misses your release window. Locking the initial gold set at **`200` clips** (`150–300` range) hits a crisp engineering elbow: each clip carries `0.5 pp` weight. Under paired flip logic, a `2–3`-clip edge (`1.0–1.5 pp`) still sits inside noise and should not trigger a backbone swap, whereas a net gain of `10+` clips (`~5 pp`) on the same `200` files signals a reliable product win.

Do not build those `200` clips via plain random sampling, which typically fills `85%` of the set with quiet, easy phrases that miss real failures. Enforce a strict **four-tier stratified quota**:

| Stratification Bucket | Quota (for `200` Clips) | Production Pain Points Covered | Collection and Labeling Rules |
|---|---:|---|---|
| **1. Core baseline traffic** | `40%` (`80` clips) | Everyday users, quiet and light-noise rooms, primary intents | Keep raw sample rate and codec path; never pre-denoise |
| **2. Tough accents, dialects & code-switching** | `20%` (`40` clips) | Regional accents, dialect vocabulary, bilingual phrases, fast speech | Double-annotated verbatim text with standard `MER` splits and proper English spelling |
| **3. Heavy noise, playback & far-field** | `20%` (`40` clips) | Cabin road noise, cafe chatter, speakerphone echo, short overlaps | Tag acoustic conditions and include at least `10` long-silence anti-hallucination clips |
| **4. High-value entities & self-corrections** | `20%` (`40` clips) | Amounts, dates, order IDs, proper nouns, negations, mid-sentence edits | Attach structured entity ground-truth JSON to gate entity error and ITN |

Once accepted, lock down two anti-leakage safeguards immediately. First, **make the directory physically read-only** (`chmod -R a-w eval_golden_v1/`) and commit a full SHA-256 manifest to Git. Second, **enforce speaker- and session-level isolation**: maintain a blacklist of every `speaker_id` and `session_id` in the gold set so production hard cases routed into evaluation can never enter any fine-tuning pool.

<a name="sec-31-5-2"></a>

### 31.5.2 Four Half-Day Execution Schedule, Runnable Gate Skeleton, and Dual Unified Containers

Two engineers can ship this MVP in **four half-days** without halting main-branch development:

| Time Block | Core Deliverable | Concrete Engineering Actions and Exit Check |
|---|---|---|
| **Day 1 AM** | Scrubbed `200`-clip gold set + read-only manifest | Sample production logs by four-tier quota, scrub PII, deduplicate `speaker_id / session_id` against training pools, double-check transcripts and entity JSON, run `chmod -R a-w`, and commit SHA-256 hashes |
| **Day 1 PM** | Locked scoring script + frozen baseline scorecard | Freeze bilateral idempotent normalizer ($\mathcal{N}(\mathcal{N}(x))=\mathcal{N}(x)$), entity matcher, silence insertion counter $N_I$, and `RTF_hop` probe; emit `baseline_v1.json` on current production stack |
| **Day 2 AM** | `30`-clip blind A/B template + rater agreement | Sample `30` stratified clips, hide model names, randomize A/B order at `-18 LUFS`, and have two engineers complete a `15-min` paired CMOS test while logging agreement |
| **Day 2 PM** | Automated CI regression gate + container links | Wire hard checks (no WER/MER regression, entity error cap, silence `N_I` cap, `RTF_hop <= 0.70`) into PR CI and register `UltraEval-Audio` / `VERSA` external audit commands |

The runnable Python skeleton below (aligned with `codes/recipes/eval_bench.py`) encodes bilateral idempotency checks, entity accuracy, silence hallucination blocks, and paired bootstrap significance testing inside one automated release gate:

```python
# private_mvp_gate.py -- Automated private-MVP release gate (zero-GPU, NumPy only)
import numpy as np

def assert_idempotent(norm_fn, samples: list[str]) -> None:
    for s in samples:
        once = norm_fn(s)
        assert norm_fn(once) == once, f"Non-idempotent normalizer rule: {s!r}"

def paired_bootstrap_delta(err_base: np.ndarray, err_cand: np.ndarray,
                           n_ref: np.ndarray, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n_ref), size=(n_boot, len(n_ref)))
    denom = np.maximum(n_ref[idx].sum(axis=1), 1)
    deltas = (err_cand[idx].sum(axis=1) - err_base[idx].sum(axis=1)) / denom
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(deltas.mean()), float(lo), float(hi)

def check_release_gate(base: dict, cand: dict) -> tuple[bool, list[str]]:
    reasons = []
    mean_d, lo, hi = paired_bootstrap_delta(
        np.asarray(base["edits"]), np.asarray(cand["edits"]), np.asarray(base["n_ref"])
    )
    if lo > 0.0:
        reasons.append(f"Significant WER/MER regression: delta={mean_d*100:+.2f} pp, 95% CI=[{lo*100:+.2f}, {hi*100:+.2f}]")
    if cand["entity_err"] > base["entity_err"] + 0.005:
        reasons.append(f"High-value entity error exceeded cap: {cand['entity_err']*100:.2f}% > {base['entity_err']*100:.2f}%")
    if cand["silence_max_ins"] > 2:
        reasons.append(f"Silence anti-hallucination insertion overflow: max N_I={cand['silence_max_ins']}")
    if cand["rtf_hop_p95"] > 0.70:
        reasons.append(f"Streaming hop RTF exceeded safety ceiling: p95 RTF_hop={cand['rtf_hop_p95']:.2f}")
    return (len(reasons) == 0), reasons
```

When benchmarking against public leaderboards alongside your private MVP, adopt two complementary containerized engines rather than writing ad-hoc scripts that drift in preprocessing (full CLI commands and 30 errata notes live in handbook [`HB-06`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-1-3)):

![Figure 31-9 (31-SVG-3): Unified omni-modal evaluation gate, four-layer license veto, and containerized regression loop](../figures_en/svg/svg_arch_hb06_eval_license_4layer_gate.svg)

*Figure 31-9 (31-SVG-3) connects public benchmark reproduction with private release gating: left routes understanding/reasoning to `UltraEval-Audio` and enhancement/generation to `VERSA`, while right enforces the four-layer license veto and automated private-MVP CI gate.*

- **`UltraEval-Audio` (`B100`)**: Covers ASR, general audio understanding, multi-step reasoning, spoken dialogue, and Chinese benchmarks (including `SpeechCMMLU / SpeechHSK` across `36+` public sets), pinning prompt templates, normalizers, and open judge snapshots.
- **`VERSA` (`B105`, `arXiv:2412.17667`)**: Covers speech enhancement, neural codecs, and zero-shot TTS through one YAML manifest locking `90+` signal metrics (SI-SDR, PESQ, STOI), perceptual proxies (DNSMOS, UTMOS, Audiobox), and distribution scores (FAD, TTSDS2) for exact cross-run reproducibility.

---

<a name="sec-31-6"></a>

## 31.6 Chapter Failure-Boundary Summary, Exercises, and Further Reading

<a name="sec-31-6-1"></a>

### 31.6.1 Falsifiable Failure-Boundary Table for Audio Evaluation Methods

| Evaluation Dimension or Tool | One-Sentence Falsifiable Failure Boundary | Engineering Replacement or Remediation |
|---|---|---|
| **Cross-panel absolute MOS** | Swapping competing reference clips shifts one system's absolute MOS by `+0.83` points | Switch to same-panel paired CMOS (Wilcoxon / paired bootstrap) or anchored MUSHRA |
| **Near-human UTMOS ranking** | Above `MOS > 4.0`, UTMOS rewards flat "newsreader" speech and ranks natural humans last ($\rho_S = -1.00$) | Pair with multidimensional `TTSDS2` and run same-panel human blind listening before launch |
| **Cross-model `SIM-r` scoring** | Shared lossy-codec coloration $+\beta_{\mathrm{col}}^2$ lets worse models beat true winners by `+0.06–+0.07` | Lock cross-stack comparisons to original-reference **`SIM-o`**; restrict `SIM-r` to same-codec ablations |
| **Window-normalized streaming RTF** | Dividing `75%`-overlap compute by `320 ms` window disguises overloaded `RTF_hop = 1.14` as `0.28` | Always normalize by new-audio hop $D_{\mathrm{hop}}$ and disclose $L_{\mathrm{algo}}$, SKU, and concurrency $C$ |
| **Aggressive or one-sided normalization** | Stripping commas scores `"No, wire 500"` vs. `"No wire, 500"` as `0%`; one-sided cleaning adds `+68 pp` | Enforce bilateral idempotency tests, raw/normalized dual reporting, and entity ITN + punctuation F1 |
| **Random-split audio classification** | Microphone and site confounding yield `0.90+` random-split AUC that crashes below `0.50` across devices | Enforce speaker × device × site isolation and audit with within-class projection $\mathbf{P}_\perp$ |
| **Small-sample FAD & underpowered votes** | Naive FAD at $n = 40$ inflates `> 200%`; `600` blind battles leave `~90` Elo CIs hiding `16`-pt gaps | Extrapolate $\mathrm{FAD}_\infty$ over $1/n$ (report $R^2$); collect `~1,160` votes to resolve `20` Elo |

<a name="sec-31-6-2"></a>

### 31.6.2 Core Chapter Exercises (`E31-01` – `E31-11` and `CAP-31`)

> Below are 11 core exercises and 1 system-design capstone prompt. To preserve spoiler-free problem practice, full step-by-step derivations, reference solutions, and independent assertions live separately in **Vol.7 standalone workbook `ex31`**, backed locally by [`codes/kernels/g38_sisdr_stoi_lufs_blind.py`](../codes/kernels/g38_sisdr_stoi_lufs_blind.py), [`codes/toys/toy14_eval_trap_norm_simr.py`](../codes/toys/toy14_eval_trap_norm_simr.py), and [`codes/chapters/ch14/chapter14_experiments.py`](../codes/chapters/ch14/chapter14_experiments.py).

<div id="q-e31-01"></div>

1. **`E31-01` (Eight-Element Review Audit)**: An internal launch deck claims: "Our new model hits `76.8%` on MMAU, `0.86` speaker SIM, and `0.28` RTF at `4`-way concurrency, beating every baseline." Using the eight elements and four red lines in §31.1.1, list `6` missing disclosures you must demand and the specific distortion each omission hides.

<div id="q-e31-02"></div>

2. **`E31-02` (Paired CMOS Bias Cancellation and Wilcoxon Hand Check)**: Using Eq. `(31-1)` and Eq. `(31-2)`, show why rater bias $b_u$ cancels exactly under same-panel paired blind listening. For six paired CMOS scores `[+1.0, +0.5, +1.5, -0.5, +2.0, +1.0]`, compute positive rank sum $W^+$, negative rank sum $W^-$, and mean difference $\bar{d}$ by hand.

<div id="q-e31-03"></div>

3. **`E31-03` (Hop-Normalized `RTF_hop` and Algorithmic Latency Floor)**: A streaming speech model uses a `400 ms` sliding window, `100 ms` hop, and `2` lookahead frames, requiring `115 ms` per step at `8`-way concurrency on one GPU. Use Eq. `(31-3)` and Eq. `(31-4)` to compute true $\mathrm{RTF}_{\mathrm{hop}}$, backlog milliseconds per second, and $L_{\mathrm{algo}}$, and explain why calling it "strictly causal and real-time" commits a double reporting violation.

<div id="q-e31-04"></div>

4. **`E31-04` (`G38` Kernel `SI-SDR` and `LUFS` Verification)**: For $\mathbf{s} = [2, 0]^\top$ and $\hat{\mathbf{s}} = [4, 2]^\top$, compute $\alpha_{\mathrm{proj}}$ and $\mathrm{SI\text{-}SDR}$ via Eq. `(31-5)` and prove exact invariance when replacing $\hat{\mathbf{s}}$ with $10\hat{\mathbf{s}}$. Run `.venv/bin/python codes/kernels/g38_sisdr_stoi_lufs_blind.py` and verify why the `-30 dB` quiet floor passes the `-70 LUFS` absolute gate yet is removed by the `-10 dB` relative gate.

<div id="q-e31-05"></div>

5. **`E31-05` (`3-4-5` Triangle Proof and `toy14` Three-Trap Reproduction)**: Plug `toy14` parameters for System A ($\alpha=0.92, \gamma=0.72, \eta=0.55, \beta_{\mathrm{col}}=0.15$) and System B ($\alpha=0.68, \gamma=0.58, \eta=0.55, \beta_{\mathrm{col}}=0.75$) into Eq. `(31-8)` to verify `SIM-o` vs. `SIM-r` inversion. Run `.venv/bin/python codes/toys/toy14_eval_trap_norm_simr.py --verify` and check all three trap readings.

<div id="q-e31-06"></div>

6. **`E31-06` (Edit-Distance Conservation Laws and the `> 100%` Condition)**: Align reference `["turn","on","living","room","warm","lights"]` against hypothesis `["turn","off","living","warm","white","lights"]`, verifying $N_C + N_S + N_D = N$ and $N_C + N_S + N_I = M$. Then prove that $\mathrm{WER} > 100\%$ if and only if $N_I > N_C$.

<div id="q-e31-07"></div>

7. **`E31-07` (`Sim-12` Toggle Dissection and Idempotency Check)**: Load Preset 2 (`numCurrency`) in `Sim-12`, record `WER / CER / MER` with all switches off versus only `sw_numNorm + sw_stripPunct + sw_cjkSpaceSplit` enabled, and flip `sw_asymmetric` to log the one-sided ghost delta. Construct a concrete regex counterexample showing how non-idempotency breaks reproducibility.

<div id="q-e31-08"></div>

8. **`E31-08` (Within-Class Orthogonal Device Deconfounding by Hand)**: In 2D feature space, let positive signal be $[1, 0]^\top$ and negative $[0, 0]^\top$, with Device 1 adding $[0, 3]^\top$ (`90%` positive) and Device 0 adding zero (`90%` negative). Compare naive global mean subtraction against Eq. `(31-12)` within-class projection $\mathbf{P}_\perp$ on preserving the true horizontal target signal.

<div id="q-e31-09"></div>

9. **`E31-09` (`AR-01`–`AR-04` Combined Anti-Shortcut Verdict)**: An audio LLM scores `85%` on single-hop perception, `34%` on joint single-plus-multi-hop reasoning, `64%` on silence-blind controls, and `78%` "yes" rate on balanced hallucination checks. Evaluate `AR-01`, `AR-02`, and `AR-04` quantitatively and issue a ship/block ruling.

<div id="q-e31-10"></div>

10. **`E31-10` (Blind Sample Size, $\mathrm{Pass}^k$, and $\mathrm{FAD}_\infty$ Estimation)**: (1) Use the coin-flip half-width $681 / \sqrt{n}$ to estimate the minimum direct battles needed to resolve a `15`-point Elo gap at 95% confidence. (2) For two tool tasks with single-run success rates `0.90` and `0.50`, compare true $\mathrm{Pass}^4$ against the flawed "average-then-power" value. (3) Explain why Eq. `(31-18)` removes $n=40$ sampling-jitter bias.

<div id="q-e31-11"></div>

11. **`E31-11` (`Q8` Private-MVP Gate Audit)**: A team runs a candidate model on `25` internal clips, sees it win `1` extra clip over production, and prepares to launch. Using §31.5's `150–300`-clip four-tier quota, read-only isolation, and `private_mvp_gate.py`, identify three fatal flaws in that decision and draft a two-day remediation schedule.

<div id="cap-31"></div>

- **System-Design Capstone `CAP-31` (Automated Pre-Launch Evaluation Architecture for Multilingual Omni Customer Support)**: A multinational support team is migrating from a cascaded voice stack to a bilingual English–Mandarin omni dialogue model handling order lookup, payment verification, and complaint de-escalation. Design a CI/CD-integrated evaluation architecture covering: (1) four-tier stratified sampling, three-axis isolation, and read-only governance for a `240`-clip gold set; (2) a regression dashboard uniting bilateral idempotent MER, entity ITN, `SI-SDR / LUFS`, `SIM-o`, hop-normalized $\mathrm{RTF}_{\mathrm{hop}}$, and all three artifact probes; (3) automated `AR-01`–`AR-08` gates with cross-family order-swapped judge calibration; and (4) trigger thresholds and rollback rules linking `30`-clip paired CMOS checks to `1,160+`-battle major-release sign-off. (Full reference architecture and rubric live in Vol.7 `ex31`.)

---

## Further Reading and Primary References

1. **Objective Acoustic Quality and International Loudness Standards**: Le Roux, J. et al. (2019), *SDR — Half-Baked or Well Done?* (ICASSP 2019); Taal, C. H. et al. (2011), *An Algorithm for Intelligibility Prediction of Time-Frequency Weighted Noisy Speech (STOI)* (IEEE TASLP); ITU-R BS.1770-4 (*Algorithms to Measure Audio Programme Loudness*) and ITU-R BS.1534-3 (*MUSHRA*).
2. **Distribution Distances, Perceptual Proxies, and Blind-Arena Statistics**: Kilgour, K. et al. (2019), *Fréchet Audio Distance* (`arXiv:1812.08466`); Gui, A. et al. (2024), *Adapting Fréchet Audio Distance for Generative Music Evaluation (`fadtk`)* (`arXiv:2311.01616`); Minixhofer, C. et al. (2025), *TTSDS2* (`arXiv:2506.19441`); Bisani, M. and Ney, H. (2004), *Bootstrap Estimates for Confidence Intervals in ASR Performance Evaluation* (ICASSP).
3. **Automated Judge Bias, Anti-Shortcut Audits, and Device Deconfounding**: Manakul, P. et al. (2025), *AudioJudge* (`arXiv:2507.12705`); *LALM-as-a-Judge* (`arXiv:2602.04796`); Xiong, J. et al. (2026), *DEAF* (`arXiv:2603.18048`); Yang, C.-K. et al. (2025), *SAKURA* (`arXiv:2505.13237`); Coppock, H. et al. (2024), *Audio-based COVID-19 detection confounding audit* (Nature Machine Intelligence); Geng, M. et al. (2026), *Qwen2-Audio Quantization* (`arXiv:2609.26823`).
4. **Unified Evaluation Containers and Reproducible Toolchains**: Shi, J. et al. (2024), *VERSA: A Versatile Evaluation Toolkit for Speech, Audio, and Music* (`arXiv:2412.17667`); the complete public benchmark and license ledger lives in `schema/datasets_benchmarks_ssot.json` and handbook [`HB-06`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-1).
