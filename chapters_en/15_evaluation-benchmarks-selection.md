# Chapter 15: Datasets, Quantitative Leaderboards, Evaluation Red Lines & System Selection

🌐 [简体中文](../chapters/15_evaluation-benchmarks-selection.md) ｜ **English**

> **Prerequisites & Dual-Track Reading Guide**: This chapter belongs to **Gate 1A + 2b**. Readers should know basic probability, linear algebra, and information theory from Chapter 0, plus the core pipelines of Chapters 1–14 (including [Chapter 11](11_data-engineering-and-multimodal-pretraining.md) on data engineering). It focuses on evaluation methodology and engineering acceptance: catching distorted leaderboards, hand-computing core objective and statistical metrics, auditing four-layer open-source licenses, and making hard-constraint Pareto selection decisions. The book's full 88-corpus/benchmark catalog, complete SOTA tables, and 29-entry four-layer license ledger (`L01–L29`, mirrored in full in Layer-2 Reference Handbook [**`HB-06`**](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)) are archived in the course site's [**Ecosystem Dashboard (`ecosystem.html`)**](../site_en/ecosystem.html) and snapshot [`2026-12.json`](../reports/snapshots/2026-12.json). Under our dual-track layout, **§15.1–§15.6** form the required engineering core; on a first read you may skip `[★★ Advanced]` **§15.7**. All 16 zero-GPU verification exercises live in [`chapter14_experiments.py`](../codes/chapters/ch14/chapter14_experiments.py).

> **Companion Handbooks & Interactive Labs**: Cross-check benchmark errata and license restrictions in [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md), toggle 6 idempotent text-normalization switches plus the single-sided mismatch toggle (`sw_asymmetric`) in [Sim-12](../assets/readme/lab/sim12_wer_cer_mer_diff.html?lang=en) to observe WER/CER/MER jumps live, and cross-verify full-duplex latency waterfalls and single-GPU concurrency Pareto trade-offs in [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) and [Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en).

Across the previous fourteen chapters (including Chapter 11 on data engineering), we unpacked acoustic front-ends, neural codecs, omni backbones, speech recognition and synthesis, general audio reasoning, full-duplex dialogue, reinforcement learning, and streaming deployment. When a team prepares to ship a speech or omni-modal system to production, the three hardest practical questions land squarely on evaluation and selection: how to audit evaluation contamination and split leakage, how to tell real leaderboard gains from protocol artifacts, and how to make defensible selection choices under latency, cost, accuracy, and legal constraints.

In speech and audio AI, distorted evaluation is more misleading than no evaluation at all. A word error rate table that omits text-normalization rules can erase several percentage points of formatting errors overnight; an absolute Mean Opinion Score (MOS) stitched across different listening panels often reflects only listener anchor drift; and a zero-shot synthesis checkpoint whose repository carries a permissive code license may still be legally barred from commercial use by inherited training-data or dependency clauses.

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures / Labs | Experiments / Exercises |
|---|---|---|---|
| Decontamination Audit, Four Red Lines & 8-Element Protocol ([§15.1–§15.2](#sec-15-1)) | Eq. (15-1) | Fig. 128 | [`E15-05`](#e15-05), [`E15-07`](#e15-07), [`E15-09`](#e15-09) |
| Edit Distance WER/CER/MER/cpWER, Normalization Traps & `SIM-o`/`SIM-r` ([§15.3](#sec-15-3)) | Eq. (15-2)–Eq. (15-8) | Fig. 65, Sim-12, Fig. 15-SVG, Fig. 66 | [`E15-01`](#e15-01)–[`E15-06`](#e15-06) |
| Leaderboard Forensics, 7-Track Pillar Slices & 2026-12 New Benchmarks ([§15.4](#sec-15-4)) | — | Fig. 67 | [`E15-08`](#e15-08) |
| 4-Layer License Veto, Red-Line Table & Hard-Constraint Pareto Selection ([§15.5–§15.6](#sec-15-5)) | Eq. (15-9)–Eq. (15-10) | Fig. 68, Fig. 129 | [`E15-10`](#e15-10)–[`E15-13`](#e15-13) |
| Bradley–Terry CIs, Proxy Calibration & Bias-Reduced $\mathrm{FAD}_\infty$ ([§15.7](#sec-15-7)) | Eq. (15-11)–Eq. (15-17) | Fig. 160 | [`E15-14`](#e15-14)–[`E15-16`](#e15-16) |

---

<a name="sec-15-1"></a>

## 15.1 Evaluation Contamination Audits, Split-Leakage Defense & Dual-Track Listening

<a name="sec-15-1-1"></a>

### 15.1.1 Evaluation Data Contamination, Split Leakage & Cross-Corpus Provenance Audit

Start with a common production incident: a team building a commercial voice assistant bulk-downloads original `Emilia` to fine-tune zero-shot TTS and validates its audio LLM on `VoiceBench`, which reads pure-text knowledge questions aloud. Pre-launch review trips two red lights at once: bulk ingestion pulled `CC-BY-NC-4.0` non-commercial shards into training, blocking commercial release of the weights; and zeroing out the audio waveform still yields `85%` accuracy from text-only pretraining memorization rather than genuine auditory reasoning.

Large-scale training curation and deduplication belong to [Chapter 11](11_data-engineering-and-multimodal-pretraining.md), and the full 88-corpus catalog is archived in [`HB-06 §1A`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md). Before admitting any benchmark into an evaluation suite, audit five contamination and leakage risks:

| Contamination Type | Typical Symptoms & Representative Corpora | First Audit Action |
|---|---|---|
| **1. TTS Text Leakage** | High accuracy even when audio is zeroed (`VoiceBench`, `OpenAudioBench`, `Big-Bench Audio`, `VoxEval`) | Run matched text-only vs. native-audio ablations to verify net acoustic gain |
| **2. Train–Test Acoustic Overlap** | Inflated public scores, private-set collapse (`LibriSpeech` leaking into `YODAS v3`, `Granary`) | Run MinHash discrete-token deduplication and acoustic fingerprint collision checks |
| **3. External Link Decay** | Video-backed sets shrink `15%–25%+` per year (`AudioSet`, `VGGSound`, `WorldSense`) | Freeze local snapshots, report surviving sample count $N$, and rerun baselines |
| **4. Mixed-Shard NC Contagion** | Bulk download pulls non-commercial shards (original `Emilia`, `WavCaps` BBC, `LibriMix` w/ `WHAM!`) | Enforce shard-level allowlists (e.g., clean `Emilia-YODAS` CC-BY-4.0 only) |
| **5. Studio-Domain Blindspot** | Perfect clean-read scores, in-the-wild collapse (testing only `test-clean`, skipping dysarthric `SAP`) | Pair clean baselines with noisy, accented, and real-world splits (`URGENT24`, `HumDial`) |

<a name="sec-15-1-2"></a>

### 15.1.2 Dual-Track Audition Strategy: Real Audio Masters, 112 Deterministic Contrast WAVs & 16 Extended Human Anchors

Our zero-GPU repository is built for offline local reproducibility. It ships **18 real audio master recordings**—10 Chinese/English voices plus 8 environmental, music, birdsong, and CWRU bearing recordings, totaling 2.22 MiB—alongside **9 standalone public-domain LibriVox excerpts** and **18 chapter sets totaling 112 deterministic shared-gain contrast WAVs**: **108** derived deterministically from those real masters and **4** pure physical mechanism demos (2 Nyquist aliasing sweeps in Chapter 0 and 2 non-clinical respiratory acoustics demos in Chapter 20). It also defines a specification for **16 extended real short-speech human anchors**; per-file provenance and licensing live in [`THIRD_PARTY_EN.md`](../codes/chapters/ch00/THIRD_PARTY_EN.md).

The real-source derived track and pure physical mechanism track play distinct roles: the former preserves natural vocal harmonics, high-frequency fricatives, and authentic acoustic/mechanical textures under deterministic codec, quantization, reverberation, watermarking, or spatial transforms, while the latter isolates pure physical mechanisms: two 400–3600 Hz Nyquist aliasing sweeps in Chapter 0 and two non-clinical dry-cough/wheeze respiratory acoustics demos in Chapter 20. Every comparison group shares an explicit export gain so per-file peak normalization never masks loudness or distortion differences. The 16-clip extended human-anchor specification requires 2–4 s clips sourced solely from clear **CC0 or CC-BY-4.0** human speech covering voiceless/voiced fricatives, Mandarin four-tone sandhi, Chinese–English code-switching, natural paralinguistics, and light ambient noise, registering source provenance, timestamps, checksums, and attribution for paired blind listening alongside contrast probes.

---

<a name="sec-15-2"></a>

## 15.2 Four Audio Evaluation Red Lines & Eight-Element Performance Reporting

<a name="sec-15-2-1"></a>

### 15.2.1 Eight-Element Matched-Protocol Reporting & "30-Second Broken-Leaderboard Spot-Check"

Two reports that both claim "2.4% WER" or "72% MMAU" are rarely comparable side by side because experimental context is missing. Across this textbook, every quantitative claim in prose or tables must provide **eight elements**: (1) exact dataset and split (never mix original MMAU with `v05.15.25`); (2) acoustic and task protocol (zero-shot vs. fine-tuned, audio-only vs. subtitles, `+Think` toggle); (3) model and causality setup (checkpoint, codebook depth $Q$, frame rate, bitrate, lookahead frames); (4) exact metric definition and direction (`PESQ-WB` vs. `PESQ-NB`, `SIM-o` vs. `SIM-r`, normalizer version); (5) matched-condition baseline; (6) statistical aggregation and CI (micro/macro mean, sample count $N$, 95% CI); (7) hardware and latency context (SKU, concurrency $C$, TTFA, RTF); and (8) primary source (paper table or date-stamped snapshot).

The four simulated review rows below demonstrate how to spot protocol loopholes in 30 seconds:

| Claimed Metric | New Model X | Baseline Y | Hidden Evaluation Loophole |
|---|---:|---:|---|
| **MMAU Audio Reasoning** | `76.8%` (`v05.15.25`) | `71.4%` (original) | Violates Element 1: revised vs. original differs naturally by `5–6 pp`; never compare across versions |
| **Speaker Similarity** | `0.86` (`SIM-r`) | `0.79` (`SIM-o`) | Violates Red Line 2: `SIM-r` adds codec coloration bonus; cross-model tests must use `SIM-o` |
| **Video-MME Understanding** | `78.5%` (`w/ sub`) | `72.0%` (`w/o sub`) | Violates Element 2: enabling subtitles leaks text shortcuts; incomparable to pure audio-visual runs |
| **6-Stream Streaming RTF** | `0.28` (per 320 ms win) | `0.82` (per 80 ms hop) | Violates Red Line 3: dividing by 4× window length disguises real `RTF = 1.14` overload as real-time |

<a name="sec-15-2-2"></a>

### 15.2.2 Four Non-Negotiable Audio Evaluation Red Lines

![Figure 128: Visual mechanism proof of the four audio evaluation red lines and the eight-element matched-protocol base](../figures_en/fig128_concept_four_eval_redlines.png)

**Three Questions to Read Figure 128**: **(1) What false gains do Red Lines 1 and 2 block?** Top-left shows identical audio drifting by `+0.83` MOS purely from weak vs. strong panels (fix: within-panel paired `CMOS` + 95% CI); top-right exposes `UTMOS` rank inversion near human quality, `SIM-r` coloration inflation, and `52%` LLM-judge order-flip rate. **(2) How does bottom-left Red Line 3 expose fake real-time claims?** At window $D_{\mathrm{win}} = 320\ \mathrm{ms}$, hop $D_{\mathrm{hop}} = 80\ \mathrm{ms}$, and `91 ms` compute time, dividing by window length under-reports real `RTF = 1.14` by 4× as `0.28`. **(3) What do Red Line 4 and the bottom blue bar enforce?** Quantized and low-bitrate releases must pass emotion, pitch $f_0$, and fricative probes, grounded on the eight-element base.

**Red Line 1: Never compare absolute MOS across different listening panels.** Human listeners rating 1–5 under ITU-T P.800/P.808 exhibit strong range-equalizing anchor bias: writing rater $u$'s personal leniency offset as $b_u$, a single score follows $y_{u,A} = q_A + b_u + \varepsilon_A$. In `E15-05`, an identical system (true quality 3.6) scores **`3.818`** in a weak-anchor panel yet drops to **`2.989`** in a strong-anchor panel—a **`+0.830`** phantom gap purely from panel composition. Within-panel paired `CMOS` subtracts two scores from the same rater, $y_{u,A} - y_{u,B} = (q_A + b_u + \varepsilon_A) - (q_B + b_u + \varepsilon_B) = (q_A - q_B) + (\varepsilon_A - \varepsilon_B)$, canceling $b_u$ exactly and tightening the 95% CI half-width to **`0.091`**. In [ITU-R BS.1534-3](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1534-3-201510-I!!PDF-E.pdf) MUSHRA blind tests (0–100), the hidden reference plus `3.5 kHz` and `7.0 kHz` low-pass anchors serve as both a low-end ruler and a lie detector for careless raters (reject any rater scoring the hidden reference `< 90` or the `7.0 kHz` anchor `> 90` on `> 15%` of trials).

**Red Line 2: Proxy metrics and model judges never substitute for human blind listening.** (1) Above MOS `4.1`, `UTMOS` rewards flat, oversmoothed synthesis while penalizing natural breathiness and prosody in real human references; (2) 16 kHz `VGGish-FAD` is deaf above 8 kHz and positively biased at small $n$—use `fadtk` CLAP/EnCodec with $\mathrm{FAD}_\infty$; (3) cross-model speaker similarity must use `SIM-o`, never `SIM-r` (§15.3.3). Audio-LLM judges likewise suffer from text hijacking and position bias ([VoiceJudge](https://arxiv.org/html/2612.18832v1), DEAF `2603.18048`, AudioJudge `2507.12705`, ParaPairAudioBench, and LALM-as-a-Judge; see Ref. 14 and [`HB-06 §1B`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)). Teaching simulation `E15-07` records `84.0%` text hijacking and `52.0%` swap-flip rate, requiring mandatory order-swapped re-evaluation anchored by human spot checks.

**Red Line 3: Strictly separate `streaming`, `strictly causal`, and measured real-time.** Chunked streaming models often hide future lookahead frames inside encoders or vocoders and are not zero-lookahead strictly causal. The primary streaming RTF and backlog ledger lives in [Chapter 1 §1.4.1 Eq. (1-6)–(1-7)](01_problem-definition.md#sec-1-4-1); during acceptance audits, lock it into the hop-normalized RTF and algorithmic framing latency check below:

#### Core Equation 1: Hop-Normalized Streaming RTF & Lookahead Algorithmic Latency (Referencing Ch. 1 Eq. `1-6`, `E15-09`)

First normalize compute time by new frame-hop duration $D_{\mathrm{hop}}$ (never by sliding window length $D_{\mathrm{win}}$):

$$
\mathrm{RTF}_{\mathrm{hop}} = \frac{T_{\mathrm{compute}}}{D_{\mathrm{hop}}}, \qquad \mathrm{RTFx}_{\mathrm{hop}} = \frac{1}{\mathrm{RTF}_{\mathrm{hop}}}
$$

> **Symbol quick-key**: $T_{\mathrm{compute}}$ is effective per-step compute time (`ms`), $D_{\mathrm{hop}}$ is new audio hop duration (`ms`), and sustainable real-time playback requires $\mathrm{RTF}_{\mathrm{hop}} \le 1$.

Next check the algorithmic framing latency floor (the `+1` accounts for waiting to collect the current audio chunk before inference can begin, even with zero lookahead $L_{\mathrm{la}}=0$):

$$
L_{\mathrm{algo}} = D_{\mathrm{hop}}\,(1 + L_{\mathrm{la}})
\tag{15-1}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit & Typical Range |
|---|---|---|---|
| $T_{\mathrm{compute}}$ | Input | Effective per-step compute latency at specified SKU and concurrency $C$ | Real scalar, `ms` (or `s`), $> 0$ |
| $D_{\mathrm{hop}}$ | Input | New audio frame-hop duration per step (not sliding window length $D_{\mathrm{win}}$) | Real scalar, `ms`, $> 0$ |
| $L_{\mathrm{la}}$ | Control | Future lookahead frame count (strictly causal requires $L_{\mathrm{la}} = 0$) | Non-negative integer, typically $0\text{–}4$ frames |
| $\mathrm{RTF}_{\mathrm{hop}},\ \mathrm{RTFx}_{\mathrm{hop}}$ | Output · Target | True hop-normalized real-time factor and inverse speedup | Dimensionless; sustainable real-time needs $\mathrm{RTF}_{\mathrm{hop}} \le 1$ |
| $L_{\mathrm{algo}}$ | Output · Target | Algorithmic framing latency floor (`1` current chunk + $L_{\mathrm{la}}$ lookahead) | Real scalar, `ms`, at least $D_{\mathrm{hop}}$ |

> **30-Second Check (`E15-09`)**: A 75%-overlap sliding model has hop $D_{\mathrm{hop}} = 80\ \mathrm{ms}$, window $D_{\mathrm{win}} = 320\ \mathrm{ms}$, and lookahead $L_{\mathrm{la}} = 2$ frames. At 6 concurrent streams, compute rises to $T_{\mathrm{compute}} = 91.0\ \mathrm{ms}$, giving real $\mathrm{RTF}_{\mathrm{hop}} = 91.0 / 80.0 = \mathbf{1.1375} > 1$: each second contains $1000/80 = 12.5$ chunks and every chunk falls behind by $91 - 80 = 11\ \mathrm{ms}$, so backlog grows by $12.5 \times 11 = \mathbf{+137.5\ \mathrm{ms/s}}$ (`8.25 s` lag per minute), with algorithmic latency $L_{\mathrm{algo}} = 80 \times (1 + 2) = \mathbf{240\ \mathrm{ms}}$ (non-causal). Dividing mistakenly by window `320 ms` fabricates `0.2844` (4× under-reported). By contrast, Meta **T-Mimi** (`2601.20094`) decodes an 80 ms zero-lookahead chunk in `4.4 ms`, yielding real $\mathrm{RTF}_{\mathrm{hop}} = \mathbf{0.055}$.

> **Failure Boundary**: Any claim of `RTF < 1` omitting hop duration $D_{\mathrm{hop}}$, lookahead $L_{\mathrm{la}}$, hardware SKU, or concurrency $C$ cannot verify online real-time viability.

**Red Line 4: Mandatory artifact-probe sign-off.** Never sign off on denoising, quantization, or low-bitrate codecs from WER alone. Geng et al. (`arXiv:2609.26823v2`) show that 6-bit Qwen2-Audio differs from FP16 on FLEURS translation by only `-0.13 chrF` (95% CI contains zero), yet drops RAVDESS emotion recognition from `70.12%` to `66.41%` (**`-3.71 pp`**, 95% CI `[-6.05, -1.37] pp`, $p = 0.0148$); 7-bit shifts only `-0.05 chrF` and `-1.17 pp`. T-Mimi (`2601.20094`) likewise warns against mixing training checkpoints (converged FP32/mixed PESQ `3.21 / 3.16` vs. 50k-step 8-bit/4-bit `2.74 / 2.32`). Tonal-language releases must also inspect pitch $f_0$ contours (`2604.07467`), 4–8 kHz fricatives, and paralinguistics—audition Chapter 14's counterexamples directly: [full-INT4 vocoder metallic buzz](../codes/chapters/ch13/audio/ch13_vocoder_full_int4_buzz.wav) (vs. [FP32 reference](../codes/chapters/ch13/audio/ch13_ref_fp32_speech.wav)) and [encoder W4A4 blurred fricatives](../codes/chapters/ch13/audio/ch13_encoder_w4a4_fricative_degraded.wav) (vs. [W4A8 safe tier](../codes/chapters/ch13/audio/ch13_encoder_w4a8_fricative_clean.wav)).

---

<a name="sec-15-3"></a>

## 15.3 Mathematical Kernels of Objective Metrics, WER Normalization Traps & Similarity Distortion

<a name="sec-15-3-1"></a>

### 15.3.1 Minimum Edit Distance WER / CER / MER & Multi-Speaker cpWER / tcpWER

If a recognizer drops even one word at the start of an utterance, index-by-index matching misaligns every remaining word. Minimum edit distance (Levenshtein distance) uses dynamic programming to find the fewest atomic edits—substitutions $N_S$, deletions $N_D$, and insertions $N_I$—turning a reference sequence into a hypothesis, normalized by reference length $N$.

#### Core Equation 2: Levenshtein DP Recurrence, Length Conservation & WER / CER / MER (`E15-01`, `E15-03`)

First, dynamic programming computes the minimum edit count $D(i, j)$ cell by cell across three moves—**diagonal (match or substitution)**, **above (deletion / miss)**, and **left (insertion / extra)**:

$$
D(i, j) = \min\begin{cases}
D(i-1, j-1) + \mathbb{I}[r_i \neq h_j] & \text{(diag: match / sub)}, \\
D(i-1, j) + 1 & \text{(up: del)}, \\
D(i, j-1) + 1 & \text{(left: ins)}.
\end{cases}
$$

> **Symbol quick-key**: $D(i, j)$ is the minimum edit distance transforming the first $i$ reference units into the first $j$ hypothesis units ($D(i,0)=i,\ D(0,j)=j$), and indicator $\mathbb{I}[r_i \neq h_j]$ equals `1` if units differ and `0` if identical.

Second, backtracking counts the four edit types, obeying two length conservation laws that define error rate:

$$
N_C + N_S + N_D = N, \qquad N_C + N_S + N_I = M, \qquad \mathrm{WER} = \frac{N_S + N_D + N_I}{N}
\tag{15-2, 15-3, 15-4}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit & Typical Range |
|---|---|---|---|
| $R = (r_1,\dots,r_N),\ H = (h_1,\dots,h_M)$ | Input | Reference and hypothesis unit sequences (words, characters, or CJK-char + Latin-word) | Lengths $N \ge 1$, $M \ge 0$ |
| $N_C,\ N_S,\ N_D,\ N_I$ | State | Correct matches, substitutions, deletions (misses), and insertions (extras) | Non-negative integers obeying conservation laws |
| $\mathrm{WER}$ / $\mathrm{CER}$ / $\mathrm{MER}$ | Output · Target | Word, Character, and Mixed Error Rate (lower is better) | Non-negative real; **no 100% ceiling** |

> **30-Second Check**: Comparing 6-word `["turn", "on", "living", "room", "warm", "lights"]` against `["turn", "off", "living", "warm", "white", "lights"]` gives $N_C=4$, `on→off` ($N_S=1$), dropped `room` ($N_D=1$), extra `white` ($N_I=1$), conservation $4+1+1=6=N$, and $\mathrm{WER} = 3/6 = \mathbf{50.00\%}$. Substituting $N = N_C + N_S + N_D$ yields $\mathrm{WER} - 1 = \frac{N_S+N_D+N_I-(N_C+N_S+N_D)}{N} = \frac{N_I - N_C}{N}$, proving **$\mathrm{WER} > 100\%$ iff $N_I > N_C$** (8 hallucinated insertions on a 2-word reference give `400%`, `E15-01`). Splitting non-spaced scripts by character yields **CER** (`2/7 = 28.57%`); splitting Han characters individually while keeping Latin words intact yields **MER**.

<details data-pdf-mode="open-compact"><summary>Derivation and Statistical Significance: 4×4 DP Table, Paired Bootstrap, and MAPSSWE</summary>

- **(1) Minimal 4×4 Levenshtein DP grid & backtrack path**: Reference `["we", "train", "fast"]` vs. hypothesis `["we", "serve", "fast"]`, with boundaries `0, 1, 2, 3` (bold entries trace the optimal diagonal path `0 → 0 → 1 → 1`):

| `Ref \ Hyp` | `ε` (empty) | `we` | `serve` | `fast` |
|---|---:|---:|---:|---:|
| **`ε` (empty)** | **`0`** | `1` | `2` | `3` |
| **`we`** | `1` | **`0`** (match) | `1` | `2` |
| **`train`** | `2` | `1` | **`1`** (sub) | `2` |
| **`fast`** | `3` | `2` | `2` | **`1`** (match) |

The minimum edit distance (`1`) is unique, though tied backtracks can exist, so scripts must fix tie-breaking order.

- **(2) Why not use a per-utterance $t$-test?** When two ASR models differ by `0.2–0.4 pp`, utterances vary widely in word count $N_u$, so corpus micro-WER is a ratio of sums (total errors / total words) rather than an unweighted average of sentence rates, and zero-error utterances create heavy skewness that violates $t$-test assumptions.
- **(3) Bisani & Ney Paired Bootstrap formula & 4-utterance toy drill**: Across $U$ utterances (word count $N_u$, system errors $E_{A,u}, E_{B,u}$), draw $U$ utterances with replacement in round $b$ (multiset $\mathcal{U}_b$) and compute the word-weighted delta and Probability of Improvement $\mathrm{POI}$:

$$
\Delta\mathrm{WER}^{(b)} = \frac{\sum_{u \in \mathcal{U}_b} E_{A,u}}{\sum_{u \in \mathcal{U}_b} N_u} - \frac{\sum_{u \in \mathcal{U}_b} E_{B,u}}{\sum_{u \in \mathcal{U}_b} N_u}, \qquad
\mathrm{POI} = \frac{1}{B}\sum_{b=1}^{B} \mathbb{I}\!\left[\Delta\mathrm{WER}^{(b)} < 0\right]
$$

Suppose one bootstrap draw selects `[Utt 1, Utt 1, Utt 3, Utt 4]` with replacement (Utt 1 picked twice, Utt 2 omitted):

| Resample Slot | Drawn Utterance | Words $N_u$ | System A Err $E_{A,u}$ | System B Err $E_{B,u}$ |
|---|---|---:|---:|---:|
| Slot 1 | Utt 1 (`N=5, A=0, B=1`) | `5` | `0` | `1` |
| Slot 2 | Utt 1 (drawn again) | `5` | `0` | `1` |
| Slot 3 | Utt 3 (`N=8, A=1, B=1`) | `8` | `1` | `1` |
| Slot 4 | Utt 4 (`N=7, A=0, B=1`) | `7` | `0` | `1` |
| **Round Total** | 4 resampled utterances | **`25`** | **`1` (`4.0%`)** | **`4` (`16.0%`)** |

This round yields $\Delta\mathrm{WER}^{(b)} = 4.0\% - 16.0\% = \mathbf{-12.0\ \mathrm{pp}} < 0$ (A wins). Repeating $B = 10{,}000$ rounds, sorting all $\Delta\mathrm{WER}^{(b)}$, and trimming the bottom `2.5%` and top `2.5%` yields the 95% CI (significant if it excludes 0); $\mathrm{POI} \ge 0.95$ confirms A beats B reliably.

- **(4) MAPSSWE (Matched-Pair Sentence-Segment Word Error)**: NIST `sclite` cuts long recordings at word boundaries where both systems align correctly, then runs a paired significance test on per-segment error differences $E_{A,k} - E_{B,k}$.

</details>

> **Failure Boundary**: Reporting only corpus micro-WER can mask silence-loop insertions and normalizer shifts; always lock WER/CER/MER by language and report $N_S/N_D/N_I$ breakdowns plus per-utterance medians.

In multi-speaker meetings, predicted speaker IDs (`spk_0`, `spk_1`) do not align in fixed order with ground-truth IDs (`spk_A`, `spk_B`), so direct scoring penalizes harmless label swaps. MeetEval uses **Concatenated Minimum-Permutation WER (`cpWER`)**; adding a word timestamp tolerance $\Delta_{\mathrm{tol}}$ (Ch. 4 Eq. `4-15`; words mismatched beyond $\Delta_{\mathrm{tol}}$ cannot align and incur deletion + insertion) gives **Time-Constrained Minimum-Permutation WER (`tcpWER`)**:

#### Core Equation 3: Multi-Speaker Minimum-Permutation cpWER & Time-Constrained tcpWER (`E15-04`)

$$
\mathrm{cpWER} = \frac{\min_{\pi \in \mathfrak{S}_K} \sum_{s=1}^{K} \mathrm{Edit}\!\left(R_s,\, H_{\pi(s)}\right)}{\sum_{s=1}^{K} |R_s|}, \qquad
\mathrm{tcpWER}(\Delta_{\mathrm{tol}}) = \frac{\min_{\pi \in \mathfrak{S}_K} \sum_{s=1}^{K} \mathrm{Edit}_{\Delta_{\mathrm{tol}}}\!\left(R_s,\, H_{\pi(s)}\right)}{\sum_{s=1}^{K} |R_s|}
\tag{15-5}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit & Typical Range |
|---|---|---|---|
| $K$ | Input | Maximum of reference and hypothesis speaker counts (pad shorter with empty strings) | Positive integer, typically $2\text{–}15$ in meetings |
| $R_s,\ H_{\pi(s)}$ | Input | Concatenated transcript for true speaker $s$ and mapped predicted speaker $\pi(s)$ | Word sequences; total reference words $\sum_s \lvert R_s \rvert$ |
| $\pi \in \mathfrak{S}_K$ | Control | $\mathfrak{S}_K$ is the set of all $K!$ one-to-one speaker pairings, solved in $O(K^3)$ via Hungarian matching | Avoids $K!$ brute-force search |
| $\Delta_{\mathrm{tol}}$ | Control | Word timestamp tolerance window for `tcpWER` (CHiME-8 uses `5 s`) | Non-negative real (`s`); $\Delta_{\mathrm{tol}}\to\infty$ yields `cpWER` |
| $\mathrm{cpWER},\ \mathrm{tcpWER}$ | Output · Target | Permutation-invariant and time-constrained multi-speaker WER | Non-negative real; lower is better |

> **30-Second $3\times 3$ Cost Matrix Table (`E15-04`, 3-Speaker, 25-Word Meeting)**: The system swaps `spk_A` and `spk_B` labels and makes 1 error on `spk_A` (`faster→lower`). Pairwise channel edit distances form this $3\times 3$ matrix:

| Ground-Truth Track (Words) | Pred `spk_0` | Pred `spk_1` | Pred `spk_2` |
|---|---:|---:|---:|
| **`spk_A` (10 words)** | `9` (diagonal) | **`1`** (optimal) | `9` |
| **`spk_B` (10 words)** | **`0`** (optimal) | `9` (diagonal) | `9` |
| **`spk_C` (5 words)** | `9` | `9` | **`0`** (diag/opt) |

The naive diagonal sums to $9+9+0 = 18$ (`72.00%` WER), whereas Hungarian matching locks `(A→1, B→0, C→2)` with total edits $1+0+0 = 1$, recovering exact $\mathrm{cpWER} = 1/25 = \mathbf{4.00\%}$. If a word spoken at `1 s` arrives late at `25 s`, `tcpWER` ($\Delta_{\mathrm{tol}} = 5\ \mathrm{s}$) counts 1 deletion + 1 insertion.

> **Failure Boundary**: When diarization errors must be separated from transcription errors, report **ORC-WER (Optimal Reference Combination WER)**, which assigns segments freely across streams without fixed speaker labels, and use `tcpWER` whenever multi-second delays occur.

<a name="sec-15-3-2"></a>

### 15.3.2 Five Empirical Traps of the Whisper Text Normalizer & Interactive Sim-12 Verification

The Hugging Face Open ASR Leaderboard runs the Whisper English text normalizer before scoring WER, unifying casing, punctuation, US/UK spelling, and numbers. While stripping formatting variance, it routinely creates five distortions: (1) **ITN (Inverse Text Normalization, e.g., converting spoken `"five hundred dollars"` into written `"$500"`) number/currency masking**; (2) **punctuation and sentence-boundary blindness**; (3) **whitespace regex breaking CJK–Latin code-switching** (fusing unspaced Han characters into one giant token); (4) **asymmetric single-sided normalization** (normalizing only the hypothesis creates tens of percentage points of ghost WER); and (5) **silence-loop insertions inflating micro-WER**.

Below are the 5 English pairs from `E15-02` (33 normalized words; only sentence 5 `Boston → Austin` is a true error, giving true WER $1/33 = 3.03\%$):

| Trap Category | Human Reference (Ref) | Model Hypothesis (Hyp) | True Semantic Error? |
|---|---|---|---|
| **1. Currency & Year** | `Please transfer $500 before twenty twenty six.` | `Please transfer five hundred dollars before 2026.` | No (formatting only) |
| **2. Contraction & Hyphen** | `We don't have thirty-five tickets left!` | `We do not have thirty five tickets left` | No (expanded form) |
| **3. UK / US Spelling** | `The colour of the centre was recognised.` | `the color of the center was recognized` | No (regional spelling) |
| **4. Percent & Commas** | `Growth reached 15% with 1,200 users.` | `growth reached fifteen percent with 1200 users` | No (numeric styling) |
| **5. Only True Error** | `Book a flight to Boston tomorrow.` | `Book a flight to Austin tomorrow.` | **Yes (1/33 true error)** |

![Figure 65: Five Whisper text normalizer traps and Chinese-English code-switched MER bias measurements](../figures_en/fig65_ch13_wer_normalizer_bias.png)

**Three Questions to Read Figure 65**: **(1) Why does WER plunge from `62.50%` to `3.03%` and then spike to `71.88%` in panel `(a)`?** Raw scoring and basic lowercasing penalize formatting mismatches, bilateral Whisper normalization isolates the true `3.03%`, and normalizing only the hypothesis explodes into `+68.84 pp` of ghost error (even on real Earnings22 and SPGISpeech sets, toggling normalization shifts WER by `2–4 pp`). **(2) Why do whitespace WER and pure CER fail on code-switching in panel `(b)`?** Substituting `Whisper → WavLM` inside a 6-unit Mandarin–English phrase (*3 Han chars + `Whisper` + 2 Han chars*) splits very differently across metrics:

| Metric | Reference Token Split (Denominator) | Edits / Denom | Error Rate | Distortion Diagnosis |
|---|---|---:|---:|---|
| **Whitespace WER** | `[Han3, "Whisper", Han2]` (`3`) | `1 / 3` | `33.33%` | Fuses adjacent Han chars, shrinking denominator |
| **Pure CER** | `[H1,H2,H3,"W","h","i","s","p","e","r",H4,H5]` (`12`) | `6 / 12` | `50.00%` | Penalizes 1 wrong English word 6× by letter |
| **Standard MER** | `[H1, H2, H3, "Whisper", H4, H5]` (`6`) | `1 / 6` | **`16.67%`** | Han by char, Latin by word: faithful 1/6 error |

**(3) What is the production rule?** A valid normalizer $\mathcal{N}$ is **idempotent** ($\mathcal{N}(\mathcal{N}(x))=\mathcal{N}(x)$—cleaning twice gives the exact same text as cleaning once) yet lossy and non-invertible (you cannot reconstruct whether `"$500"` or `"five hundred dollars"` was originally written); always pin one identical bilateral script and report both raw and normalized scores.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim12_wer_cer_mer_diff.html?lang=en&embed=1" data-sim-title="Sim-12 Live Kernel Lab: Code-Switched WER / CER / MER Normalization Traps & True Levenshtein Diff">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-12 Live Kernel Lab — Code-Switched WER / CER / MER Normalization Traps &amp; DP Alignment
      <span class="sim-embed-sub">Load on demand · 4 built-in presets (code-switching, currency/numbers, US/UK spelling, punctuation/fillers), 6 idempotent normalizer toggles, and the single-sided mismatch toggle (sw_asymmetric) showing live error drops and cell-by-cell Levenshtein paths</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/sim12_wer_cer_mer_diff.html?lang=en">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Standalone Fullscreen Version**: [Micro-Simulator Sim-12: WER / CER / MER Normalization Traps & True Edit-Distance Lab](../assets/readme/lab/sim12_wer_cer_mer_diff.html?lang=en) (zero-install offline).

<a name="sec-15-3-3"></a>

### 15.3.3 Hyperspherical Coloration Bias & Rank Inversion Between `SIM-o` and `SIM-r`

Zero-shot voice cloning evaluation maps utterances onto unit hypersphere embeddings (via WavLM-Large TDNN) and scores speaker similarity by cosine dot product. Picture two perpendicular arrows: **due north ($\mathbf{u}_s$) is true speaker timbre, and due east ($\mathbf{c}$) is codec-specific "electronic coloration."** Resynthesizing the prompt through the test codec before scoring (`SIM-r`) bends the reference arrow eastward too; even when generated speech loses most of the target's true timbre, the shared eastward coloration component inflates their dot product, letting a lossy codec outrank a high-fidelity one.

#### Core Equation 4: Orthogonal Hypersphere Model & `SIM-o` / `SIM-r` Coloration Bias (`E15-06`)

First construct unit embeddings along three mutually perpendicular unit axes (true speaker $\mathbf{u}_s$, new content/prosody $\mathbf{v}_1$, and codec coloration $\mathbf{c}$)—Pythagorean normalization in the denominator keeps both vectors on the unit hypersphere:

$$
\mathbf{e}_{\mathrm{resyn}} = \frac{\alpha \mathbf{u}_s + \beta_{\mathrm{col}} \mathbf{c}}{\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}}, \qquad
\mathbf{e}_{\mathrm{gen}} = \frac{\gamma \mathbf{u}_s + \eta \mathbf{v}_1 + \beta_{\mathrm{col}} \mathbf{c}}{\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}}
$$

> **Symbol quick-key**: $\mathbf{e}_{\mathrm{resyn}}$ and $\mathbf{e}_{\mathrm{gen}}$ are unit speaker embeddings of the resynthesized prompt and generated utterance, with true-speaker weights $\alpha, \gamma$, content weight $\eta$, and codec coloration strength $\beta_{\mathrm{col}}$.

Because orthogonal cross terms vanish ($\mathbf{u}_s^\top\mathbf{c} = \mathbf{u}_s^\top\mathbf{v}_1 = \mathbf{v}_1^\top\mathbf{c} = 0$), inner products keep only aligned components:

$$
\mathrm{SIM\text{-}o} = \mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{ref}} = \frac{\gamma}{\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}}, \qquad
\mathrm{SIM\text{-}r} = \mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{resyn}} = \frac{\alpha\gamma + \beta_{\mathrm{col}}^2}{\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}\,\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}}
\tag{15-6, 15-7}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit & Typical Range |
|---|---|---|---|
| $\mathbf{u}_s,\ \mathbf{v}_1,\ \mathbf{c}$ | State | Orthonormal directions: true speaker, new-utterance content/prosody, codec coloration | Unit hypersphere vectors, $\mathbf{e}_{\mathrm{ref}} = \mathbf{u}_s$ |
| $\alpha,\ \gamma$ | Control | True speaker timbre weights retained in resynthesized prompt and generated utterance | Positive real scalars |
| $\eta,\ \beta_{\mathrm{col}}$ | Control | Content variance weight and codec coloration strength (subscripted vs. $\beta_{\mathrm{DPO}}$ / $\beta_i$) | $\eta > 0,\ \beta_{\mathrm{col}} \ge 0$ |
| $\mathrm{SIM\text{-}o},\ \mathrm{SIM\text{-}r}$ | Output · Target | Cosine similarity to original vs. resynthesized prompt; bias $\Delta_{\mathrm{SIM}} = \mathrm{SIM\text{-}r} - \mathrm{SIM\text{-}o}$ | $[-1, 1]$; cross-model tests use `SIM-o` only |

> **30-Second Codec A vs. B Numerator/Denominator Table (Rank-Inversion Check)**:

| Codec | Params $(\alpha,\ \gamma,\ \eta,\ \beta_{\mathrm{col}})$ | Shared $\beta_{\mathrm{col}}^2$ | `SIM-o` (Num / Denom) | `SIM-r` (Num / Denom) | Verdict |
|---|---|---:|---|---|---|
| **Clean A** | `(0.96, 0.80, 0.55, 0.08)` | `0.0064` | `0.80 / 0.9741` = **`0.8213`** | `0.7744 / 0.9384` = `0.8252` | True `SIM-o` winner |
| **Colored B** | `(0.70, 0.65, 0.50, 0.72)` | **`0.5184`** | `0.65 / 1.0913` = `0.5956` | `0.9734 / 1.0959` ≈ **`0.8883`** | Falsely overtakes `+0.063` |

In 64D noisy simulation `E15-06` (A $\beta_{\mathrm{col}}=0.10$, B $\beta_{\mathrm{col}}=0.68$), B's theoretical bias is `+0.2617`, and measured scores (A `0.7867 / 0.7911`, B `0.6019 / 0.8609`) cleanly reproduce the rank flip.

<details data-pdf-mode="open-compact"><summary>Proof: Common-Denominator Rationalization of SIM-r Positive Bias and Zero-Timbre Limit</summary>

1. **Three-line common denominator and conjugate rationalization**: Let $D = \sqrt{\alpha^2+\beta_{\mathrm{col}}^2}\,\sqrt{\gamma^2+\eta^2+\beta_{\mathrm{col}}^2}$ and combine fractions:
   $$
   \begin{aligned}
   \Delta_{\mathrm{SIM}} = \mathrm{SIM\text{-}r} - \mathrm{SIM\text{-}o}
   &= \frac{\alpha\gamma + \beta_{\mathrm{col}}^2 - \gamma\sqrt{\alpha^2+\beta_{\mathrm{col}}^2}}{D}
   = \frac{\beta_{\mathrm{col}}^2 - \gamma\!\left(\sqrt{\alpha^2+\beta_{\mathrm{col}}^2} - \alpha\right)}{D}
   \end{aligned}
   $$
   Multiplying top and bottom of the bracketed difference by its conjugate $\sqrt{\alpha^2+\beta_{\mathrm{col}}^2}+\alpha$ via $(a-b)(a+b)=a^2-b^2$ gives:
   $$
   \sqrt{\alpha^2+\beta_{\mathrm{col}}^2} - \alpha = \frac{(\alpha^2+\beta_{\mathrm{col}}^2) - \alpha^2}{\sqrt{\alpha^2+\beta_{\mathrm{col}}^2}+\alpha} = \frac{\beta_{\mathrm{col}}^2}{\sqrt{\alpha^2+\beta_{\mathrm{col}}^2}+\alpha}
   $$
   Factoring out $\beta_{\mathrm{col}}^2$ yields the exact numerator:
   $$
   \beta_{\mathrm{col}}^2\!\left(1 - \frac{\gamma}{\sqrt{\alpha^2+\beta_{\mathrm{col}}^2}+\alpha}\right)
   $$
2. **Zero-coloration limit**: As $\beta_{\mathrm{col}}\to 0$, $\Delta_{\mathrm{SIM}} = 0$ and both metrics coincide exactly.
3. **Guaranteed positive bias**: Whenever $\gamma < \alpha + \sqrt{\alpha^2+\beta_{\mathrm{col}}^2}$ and $\beta_{\mathrm{col}} > 0$, the bracketed factor is strictly positive, so `SIM-r` systematically inflates above `SIM-o`.
4. **Zero-timbre collapse**: Letting $\alpha,\gamma\to 0$ drives $\mathrm{SIM\text{-}o}\to 0$, yet $\mathrm{SIM\text{-}r}\to \beta_{\mathrm{col}}/\sqrt{\eta^2+\beta_{\mathrm{col}}^2}$—at $\beta_{\mathrm{col}}=0.68, \eta=0.55$, speech with zero target identity still scores **`0.778`** on `SIM-r`.

</details>

> **Failure Boundary**: Cross-model and cross-codec comparisons must always report raw-reference `SIM-o`; reserve `SIM-r` strictly for within-codec ablations. Moreover, [cross-lingual speaker preservation evaluation](https://arxiv.org/html/2612.14337v2) on bilingual EMIME shows that swapping a bilingual speaker's source- vs. target-language reference also alters similarity rankings, so cross-lingual audits must report agreement with listener preference and target-language references.

![Figure 15-SVG: Hyperspherical geometry of SIM-o vs. SIM-r coloration rank inversion](../figures_en/svg/svg_ch15_sim_sphere_bias.svg)

**Three Questions to Read Figure 15-SVG**: **(1) Why do $\mathbf{e}_{\mathrm{ref}}$ and $\mathbf{e}_{\mathrm{resyn}}$ split on the left cross-section?** Resynthesis pulls the raw reference along $\mathbf{u}_s$ toward the coloration axis $\mathbf{c}$ (with $\mathbf{v}_1$ out of plane), deflecting farther as $\beta_{\mathrm{col}}$ grows. **(2) How does lossy codec B overtake A?** B's output moves far from $\mathbf{u}_s$ (`SIM-o` `0.596` vs. A's `0.821`) yet closes the angle to $\mathbf{e}_{\mathrm{resyn}}$, pushing `SIM-r` to `0.888` above A (`0.825`). **(3) What does Red Line #2 on the right guard?** Even when true timbre vanishes (`SIM-o = 0`), both vectors collapse onto $\mathbf{c}$ and still yield `SIM-r = 0.78`; always use `SIM-o` across models.

![Figure 66: Three audio evaluation red lines: cross-panel MOS drift, UTMOS over-optimization rank inversion (7 vs. 8 systems), and SIM-r coloration flip](../figures_en/fig66_ch13_proxy_vs_human_mos.png)

**Three Questions to Read Figure 66**: **(1) How does panel `(a)` quantify Red Line 1?** Identical audio scores `3.818` vs. `2.989` across weak/strong panels (`+0.83` phantom gap), whereas within-panel paired `CMOS` measures `+1.345 ± 0.091`. **(2) How does panel `(b)` contrast 7 vs. 8 systems?** It plots `E15-15`'s 7 normal systems (`UTMOS` $\rho_7=+0.86$, `TTSDS2` $\rho_7=+1.00$) plus the red-star 8th point `OverSmooth-Monotone` (human `MOS=4.06`, `UTMOS=4.38` beating real human `4.18`); adding system 8 drops global `UTMOS` to $\rho_8=+0.76$ and collapses the shaded `>4.0` Top-4 zone to $\rho=-1.00$, while multidimensional `TTSDS2` stays at $\rho_8=+0.98$. **(3) What does panel `(c)` verify?** Under `SIM-o`, A (`0.7867`) beats B (`0.6019`); switching to `SIM-r` gives B a `+0.26` coloration boost to `0.8609`, wrongly overtaking A (`0.7911`).

<a name="sec-15-3-4"></a>

### 15.3.4 Full-Stack Objective Metric Quick Reference & Multi-Trial Reliability $\mathrm{pass}^k$

Beyond edit distance and speaker similarity, audio and omni evaluation spans four objective metric families (calibrated beginner scales below; distribution proofs in §15.7 and Appendix C §23.3):

| Metric Family | Representative Metrics & Direction | Beginner Intuitive Scale | Best Use & Primary Limitation |
|---|---|---|---|
| **Full-Reference Signal** | SI-SDR ($\uparrow$), PESQ-WB ($\uparrow$), STOI ($\uparrow$), ViSQOL v3 ($\uparrow$) | `PESQ` max 4.64 / `3.2` clear / `2.3` telephony; `STOI > 0.90` clear; `SI-SDR > 20 dB` transparent | Codec reconstruction & denoising; generative phase rewrite breaks raw SI-SDR; PESQ caps at 16 kHz |
| **Reference-Free Perceptual** | UTMOS/v2, DNSMOS P.835, NISQA, SCOREQ (no-ref speech quality), Audiobox-Aesthetics (all $\uparrow$) | `UTMOS > 4.1` enters rank-inversion alert zone; `Audiobox` 4 axes `1–10` (`>7.5` strong) | TTS, SFX, and music screening; near-human regime demands human blind listening |
| **Distribution & Sync** | `fadtk` $\mathrm{FAD}_\infty$ ($\downarrow$), KLD (KL divergence, $\downarrow$), CLAP (audio-text match, $\uparrow$), TTSDS2 ($\uparrow$), DeSync (AV offset, $\downarrow$) | `DeSync < 0.4 s` tight AV lock; `TTSDS2` mean $\rho=0.67$ across axes; verify $\mathrm{FAD}_\infty$ fit | Audio/music realism, text alignment, AV sync; CLAP misses temporal event order |
| **Full-Duplex & Agents** | TOR (takeover) / FIR (false interrupt, $\downarrow$), barge-in ($\downarrow$), TS (turn switch) / PF (fluency, $\uparrow$), $\mathrm{pass}^k$ ($\uparrow$) | Single-trial `0.8` drops to `0.4096` at $k=4$; always pair p50 with p95/p99 tail | Real-time dialogue and tool-calling agents; separate independent calls from turns |

Under the [$\tau$-bench definition](https://arxiv.org/html/2406.12045v1), a task passes $\mathrm{pass}^k$ only if all $k$ independent full-call runs succeed. With fixed per-trial success probability $p$, repeated reliability multiplies cleanly:

$$
\mathrm{pass}^k = p^k
\tag{15-8}
$$

Here $p \in [0, 1]$ is single-call success probability, $k \in \mathbb{N}^+$ is consecutive independent trials, and $\mathrm{pass}^k \in [0, 1]$ is the all-pass probability. Across $N$ equally weighted tasks, always raise per-task probabilities before averaging, $N^{-1}\sum_{i=1}^N p_i^k$, rather than averaging first: two tasks with probabilities `1` and `0` have true $\mathrm{pass}^4 = 1/2$, whereas averaging first yields `1/16`. Exercise `E15-08` evaluates $p = 0.796$ to give $\mathrm{pass}^4 = 0.4015$ and $\mathrm{pass}^8 = 0.1612$.

---

<a name="sec-15-4"></a>

## 15.4 Leaderboard Forensics & Late-2026 Seven-Track Pillar Slices

Dynamic leaderboards and commercial API prices shift quarterly. Rather than dumping 40-row tables into main prose, we first dissect **one Open ASR leaderboard** step by step to teach forensic auditing, then cover the remaining six tracks via crisp 4–5-row pillar slices incorporating late-2026 benchmarks. Full 7-matrix SOTA tables, all 88 benchmarks, and retired API archives live in [**`ecosystem.html`**](../site_en/ecosystem.html), [**`HB-06`**](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md), and [`2026-12.json`](../reports/snapshots/2026-12.json).

<a name="sec-15-4-1"></a>

### 15.4.1 Leaderboard Forensics (Matrix 1): Classic 8-Set vs. 2026 `URGENT24` 9-Set Open ASR

The HF Open ASR Leaderboard spans three incompatible suite editions: the **Classic 8-set** (`arXiv:2510.06961`, 1×A100), the **2026-06 7-set without TED-LIUM** ([`Qwen3-ASR-1.7B-hf`](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf)'s `5.59%` belongs strictly to that 7-set), and the **2026-12 v1.18.0 9-set** (adding noisy `URGENT24` and 2 private splits, while H200 RTFx covers only the 7 public splits). Moreover, [IBM Table 6](https://arxiv.org/html/2609.20104v1)'s `13,715×` reflects a stage-1 checkpoint at batch 128 on 1×H100 and is not interchangeable with H200 public-set RTFx. Below are 5 representative pillars (full table including `Canary-Qwen-2.5B` 8-set `5.63%` and `Nemotron-3.5-Transcribe-30B-A4B` 9-set `6.13%` in [`ecosystem.html`](../site_en/ecosystem.html)):

| Active ASR Pillar (Scale) | Classic 8-Set $\downarrow$ | 2026 9-Set $\downarrow$ | `URGENT24` $\downarrow$ | RTFx $\uparrow$ (Hardware) | Commercial License & Role |
|---|---:|---:|---:|---:|---|
| **Cohere Transcribe 2** (2.0B / Nano) | N/A | **4.97** / 5.77 | **6.77** / 9.82 | H200 8,718 / **20,472** | Apache-2.0; 2026 noise-robust frontier |
| **Qwen3-ASR-1.7B** (AuT+LLM) | N/A | 6.15 | 9.93 | H200 836 | Apache-2.0; 30 languages + 22 Chinese dialects |
| **Granite 5.0 TurboCTC** (470M) | N/A | 7.41 (EN-v1) | 11.79 | H100 13,715 / H200 21,435 | Apache-2.0; ultra-fast non-autoregressive |
| **Parakeet-TDT-0.6B** (v2 / v3) | 6.05 / 6.32 | N/A / 6.95 | N/A / 11.50 | A100 3,386 / H200 v3 14,320 | CC-BY-4.0; Classic 8-set speed frontier |
| **Whisper-large-v3** (1.55B base) | 7.44 | 8.24 | 13.73 | A100 145.51 / H200 471 | MIT; 99-language cross-edition anchor |

**Four Steps to Audit This Table**: (1) **Check the anchor**: `Whisper-large-v3` shifts from `7.44%` (8-set) to `8.24%` (9-set, `+0.80 pp`) as splits and noise both change—never subtract across columns; (2) **Respect `N/A` cells**: compare only within columns sharing measured scores (e.g., 9-set Cohere, Qwen3, Whisper); (3) **Verify hardware and batching**: on A100 8-set, `Canary-Qwen-2.5B` (`5.63%`, `418.28×`) and `Parakeet v2` (`6.05%`, `3,386.02×`) form the classic 6-model Pareto frontier; (4) **Audit Mandarin separately**: check `Qwen3-ASR` Table 3 (AISHELL-2 `2.71%`, SpeechIO `2.88%`) and 4-set Mandarin anchor **`FireRedASR2S`** (mean CER `2.89%`, `2603.10420`). Active cloud transcription APIs center on OpenAI `gpt-transcribe`, `gemini-transcribe-1 / live-1`, `Voxtral Transcribe 3.1`, and ElevenLabs `Scribe v3` (scheduled deprecations archived in the snapshot).

### 15.4.2–15.4.3 Speech Generation Pillars: Zero-Shot TTS (Matrix 2) & Neural Codecs (Matrix 3)

Clean EN/ZH read speech on `Seed-TTS-Eval` has surpassed human ground truth (EN `2.14%` / ZH `1.26%`), so modern sign-off pairs `CV3-Eval` (multilingual/dialects), `EmergentTTS-Eval`, `InstructTTSEval`, `TTSDS2`, and the independent blind leaderboard **`Artificial Analysis Voice Arena 2026-12`**. As of `2026-12-25`, its commercial leaders include `Qwen-Audio-3.1-TTS` (~`1365 Elo`—a pairwise blind relative skill rating detailed in §15.7.1, where `+100` Elo implies ~`64%` win rate—#1), `Mistral Voxtral Mini TTS 3.1` (#4), and `Fish Audio S3 Pro` (#5); its Elo is fitted independently and cannot be merged with `TTS-Arena-V2` or `Seed-TTS-Eval`.

Neural codec evaluation must lock LibriSpeech `test-clean`, bitrate, and the 80 ms strictly causal boundary. [MOSS Table 2](https://arxiv.org/pdf/2602.10934#page=8) reports matched 16-layer English PESQ-WB of `3.41` for `MOSS` vs. `3.19` for `Qwen-12Hz`; also note `Distill-NeuCodec`'s `0.003` covers 42M encoding only, and `TaDiCodec`'s `87.5 bps` is text-aware diffusion. Five open commercial pillars appear below (full matrices in [`ecosystem.html`](../site_en/ecosystem.html) and [`HB-06 §2.3`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)):

| Domain & Representative Pillar | Core Paradigm / Rate | Matched-Protocol Core Metrics | Latency / Bitrate Context | License Verification Note |
|---|---|---|---|---|
| **Qwen3-TTS-12Hz-1.7B** (TTS) | 12.5 Hz dual-track AR | Seed EN **`1.24%`** / ZH `0.77%` | TTFA `101 ms` (`195/333 ms` at 3/6 streams) | Apache-2.0 (`2601.15621`) |
| **TTS · CosyVoice 3 (1.5B / 0.5B)** | LLM + CFM + DiffRO | Seed EN `1.45%` / ZH **`0.71%`** / Hard **`5.66%`** | `SIM-o` `0.695 / 0.775` | Open 0.5B Apache-2.0; paper 1.5B RL closed |
| **Codec · MOSS-Audio-Tokenizer** | Strictly causal 80 ms | `test-clean` PESQ **`3.41`** / STOI **`0.96`** | `12.5 Hz` / `2.00 kbps`, `SIM 0.95` | Apache-2.0 (`2602.10934`) |
| **Codec · Qwen-TTS-Tokenizer-12Hz** | Strictly causal 80 ms | Self-reported PESQ `3.21` / UTMOS `4.16` | `12.5 Hz` / `2.20 kbps`, `SIM 0.95` | Apache-2.0 (`XY-Tokenizer` also Apache-2.0) |
| **Codec · Mimi (16 / 8 / 6 layers)** | Strictly causal 80 ms | PESQ `2.88 / 2.25 / 1.99`, STOI `0.94 / 0.91 / 0.89` | `12.5 Hz` / `2.20 · 1.10 · 0.83 kbps` | CC-BY-4.0; 8L from Llasa T1 (SAC T1 `2.26`) |

> **2026-12 License & Lifecycle Boundary**: `Fish Audio S2-Pro` uses the **Fish Audio Research License (zero free commercial quota)**, strictly distinct from `Drama 3`'s FACL (`< 500k USD` consolidated revenue, no hosted service). Although `XY-Tokenizer` omits a root GitHub `LICENSE` file, its official README and HF Model Card explicitly declare **Apache-2.0**. Hume `Octave TTS` has been shut down and `tts-1 / gpt-4o-mini-tts` are scheduled for retirement; adopt active options above.

### 15.4.4–15.4.5 Audio Understanding, Full-Duplex & Agent Pillars (Matrices 4 & 5)

Modern audio understanding and dialogue audits go far beyond short QA: reproducing `MMAU` requires logging grader version, coverage, and evaluated accuracy (see missing-key vs. empty-string denominator effects in [`HB-06 §1B.1`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)); **`URO-Bench`** (`arXiv:2502.17810`, published in **EMNLP 2025 Findings**, not ACL) must report Basic and Pro tracks (20 sets each) separately.

For late-2026 coverage gaps, include six next-generation suites: **`SpeechR`** (deep speech reasoning), **`AcousticBench`** (NeurIPS 2026, fine-grained perception resisting text shortcuts), **`XARES-LLM`** (general audio representation alignment with LLMs), **`ProactiveAudioBench / ProVoice-Bench`** (proactive turn triggering and streaming interaction), **`SEA-SpeechBench`** (Southeast Asian multilingual and accented speech), and **`Artificial Analysis Speech Agent Arena`** (independent blind dialogue-agent rankings).

In full-duplex tool calling, [Full-Duplex-Bench v3](https://arxiv.org/html/2604.04847v1) (disfluent multi-step tool calls), [$\tau^3$-Voice](https://github.com/sierra-research/tau2-bench/tree/d92229001ad574251e4696545abcae1e74c3edaf/web/leaderboard/public/submissions) (lock user simulator `v1.0` vs. `v1.1`), [VoiceAgentBench](https://arxiv.org/html/2510.07978v1) (`Qwen2.5-Omni-7B` picks the right tool `99.75%` of the time yet fills arguments correctly only `1.25%`, averaging `0.51%` across three task families), and [Cekura Bench](https://arxiv.org/html/2612.12131v1) (utterance-node perturbations with triple-pass argument verification) expose the classic "right tool, wrong arguments" bottleneck. Five core pillars follow (full matrices in [`ecosystem.html`](../site_en/ecosystem.html)):

| Representative System (Type) | Audio Reasoning (MMAU / MMAR / VoiceBench) | Full-Duplex / Tool-Calling Core Metrics | Matched Protocol & Compliance Note |
|---|---|---|---|
| **Qwen3.5-Omni-Plus** (Closed) | **`82.2`** / `80.0` / **`93.1`** | Daily-Omni `84.68` (1,175 valid items) | Hybrid-attention MoE; MMSU `82.8` |
| **Gemini 3.1 Pro** (Closed) | `81.1` / **`83.7`** / `88.9` | MMAU-Pro **`72.2`**; WorldSense **`65.5`** | Closed-source ceiling for deep acoustic reasoning |
| **Qwen3-Omni-30B-A3B** (Open) | Inst `77.5` / Think **`66.4`** / **`88.8`** | Also `Fun-Audio-Chat` MMAU `77.9` | Apache-2.0 open anchors (`Qwen2.5-3B` is NC) |
| **GPT-Realtime / gemini-4-live** | — | FDB-v3 `0.600` (`6.89 s`, FIR `13.5%`) / $\tau$-Voice v2 `79.6%` | `gemini-4-live` TTFA `0.39 s`; active `gpt-live-1.2` |
| **Ava Zero / Cascaded Base** | — | $\tau^3$-Voice **`91.0%`** (v1.1) vs. LiveKit cascade `31.2%` (v1.0) | FDB-v3 `Whisper+GPT-4o+TTS` only `0.450` (FIR `33.0%`) |

### 15.4.6–15.4.7 Tri-Modal Audio-Video, SFX/Music & Cross-Task Pareto Panorama (Matrices 6 & 7)

Tri-modal audio-video evaluation must strictly distinguish `Video-MME` modes (`w/ audio`, `w/o sub`, `w/ sub`), while long-audio benchmarks step by duration across [AudioMarathon](https://arxiv.org/abs/2510.07293) (90–300 s), `BLAB` (`2505.03054`), `VoiceGiraffe` (`2605.27976`, mean `55.2 min` hour-scale comprehension), and multi-turn spoken memory `Audio MultiChallenge` (`2512.14865`). In SFX, music, and separation, generative phase rewriting invalidates raw SI-SDR (use `SAJ` and `MUSHRA`), and multi-sample `Bo8` budgets cannot be mixed with single-draw runs. The slice below covers active 2026-12 pillars only (`Sora 2 / Pro` shut down `2026-09-24`; `lyria-realtime-exp` shut down `2026-12-15` and is superseded by `Lyria 4`; full matrices in [`ecosystem.html`](../site_en/ecosystem.html)):

| Track & Anchor Benchmark | Representative Pillars | Matched-Protocol Core Metrics | Key License & Evaluation Boundary |
|---|---|---|---|
| **Tri-Modal AV** (WorldSense / Daily-Omni) | `Qwen3.5-Omni-Plus` / `MiniCPM-o 4.5` (9B) | Daily-Omni `84.68` / **`80.2`**; Video-MME `83.7` / `84.7` (Short) | `MiniCPM-o 4.5` edge 9B anchor; `Qwen3-Omni` Think/Inst `69.7/70.5` |
| **V2A Foley** (VGGSound) | `MMAudio-L` / `HunyuanVideo-Foley` | `DeSync 0.442 s` / `PQ` (Production Quality) `6.12` | `MMAudio` weights `L06` NC; `Hunyuan` `L18` EU/UK/KR ban |
| **Full-Song Music** (WildSongBench) | `ACE-Step 1.5` / `YuE2 (Bo8)` / `Lyria 4` | `PQ 8.35` (`<2 s/song`) / `SongBench 6.96` | **`ACE-Step 1.5` pure MIT**; `YuE2 (Bo8)` is best-of-8; `DiffRhythm 2` `L27` NC dep |
| **Separation & Enhancement** (URGENT 2026) | `Meta SAM Audio` / `MossFormer2` / `UniPASE` | `SAJ` (Separation Judge) `3.12–4.49` / `24.1 dB` / URGENT #1 | `SAM Audio` gated SAM license; never score generative separation by raw SI-SDR |
| **Anti-Spoofing & Bioacoustics** (ASVspoof 5 / BEANS-Next) | `ASVspoof 5` (32 attacks) / `BEANS-Next` (45 tasks) | `minDCF / a-DCF` (detection cost) / `EER` (equal error rate) | Retire silence-biased `ASVspoof 2019`; `LTX-2.5` free commercial cap `<10M USD` rev |

![Figure 67: Late-2026 cross-task SOTA Pareto frontier panorama (top-right is better across all four panels)](../figures_en/fig67_ch13_sota_pareto_2026_12.png)

**Three Questions to Read Figure 67 (Top-Right Is Better Everywhere)**: **(1) Where do open frontiers sit in panels `(a)` and `(b)`?** In `(a)`, across the six strictly matched A100 Classic 8-set models, only `Canary-Qwen-2.5B` and `Parakeet-TDT-0.6B v2` form the Pareto frontier (`Qwen3-ASR` lacks matched 8-set numbers and is not mixed in); in `(b)`, open `Qwen3-Omni-30B-A3B-Thinking` (`VoiceBench 88.8`) and `Instruct` (`MMAU 77.5`) closely trail closed peaks `Qwen3.5-Omni-Plus` and `Gemini 3.1 Pro`. **(2) What does beating the human-reference star in `(c)` mean?** Both axes are inverted; `Qwen3-TTS-12Hz-1.7B` and `CosyVoice 3` surpass human read-speech intelligibility, signaling saturation—naturalness and timbre still require `CV3-Eval`, `TTSDS2`, and blind listening. **(3) What caution applies to `(d)`?** Bitrate decreases rightward, and `Mimi`'s three points originate from separate papers; cross-codec comparisons must lock one reconstruction protocol (`MOSS-Audio-Tokenizer` sits in the table above).

> **Seven Saturated Baselines (Sanity Checks Only, Not Primary SOTA Evidence)**: `LibriSpeech test-clean` (`<1.5%` → use `URGENT24`/FLEURS), `LJSpeech` (single-speaker → `Emilia-YODAS`/`CV3-Eval`), `ESC-50` (`>97%` → `FSD50K`/`MMAU-Pro`), `VoiceBank+DEMAND` (2 speakers → `URGENT 2026`), `ASVspoof 2019 LA` (silence bias → `ASVspoof 5`), `MSD` (no waveforms → `MTG-Jamendo`/`SongDescriber`), and `SUPERB v1` / clean `Seed-TTS-Eval` (past human → `Dynamic-SUPERB-2`/`EmergentTTS`/`TTSDS2`).

---

<a name="sec-15-5"></a>

## 15.5 Four-Layer Open-Source License Compliance Audit & Production Minefields

<a name="sec-15-5-1"></a>

### 15.5.1 Four-Layer Veto Risk Model & Commercial Stack Sign-Off Drill

Checking a repository's root `LICENSE` works for pure-text utilities, but every speech and omni-modal model stacks four independent legal layers: **L1 Code License × L2 Weight License × L3 Training-Data Inheritance × L4 Embedded Dependencies & Runtime Lock-In**. If any single layer of any single component triggers a block, the entire pipeline is barred from commercial release until that component is replaced.

#### Core Equation 5: Multi-Component Four-Layer Strictest-Veto Risk Model (`E15-10`, `E15-11`)

$$
R_{\mathrm{sys}} = \max_{m \in \{1,\dots,M\}} \; \max_{l \in \{\mathrm{code},\,\mathrm{weight},\,\mathrm{data},\,\mathrm{dep}\}} r_{m,l}(\mathcal{P})
\tag{15-9}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit & Typical Range |
|---|---|---|---|
| $m \in \{1,\dots,M\}$ | Input | Index of each software, model, or dataset component in the pipeline | Positive integer |
| $l \in \{\mathrm{code},\mathrm{weight},\mathrm{data},\mathrm{dep}\}$ | Input | Four audit layers: code, weights, data inheritance, dependencies/runtime | 4-element discrete set |
| $\mathcal{P}$ | Control | Target deployment policy (commercial/research, cloud/edge, revenue, runtime, OSI-only) | Policy tuple |
| $r_{m,l}(\mathcal{P})$ | State | Per-component, per-layer verdict under **Fail-Closed** (unknown/missing license = block) | $\{0:\mathrm{PASS},\; 1:\mathrm{WARN},\; 2:\mathrm{BLOCK}\}$ |
| $R_{\mathrm{sys}}$ | Output · Target | Whole-stack release verdict (any single `2` vetoes the entire stack) | $\{0, 1, 2\}$ |

> **30-Second Component × 4-Layer Minefield Matrix (Pipecat Commercial Stack Veto & Unblock)**: Even when L1 code is completely green, any single `2` cell triggers Eq. `(15-9)`'s maximum veto; swapping blocked components clears every cell to `0`:

| Stack & Component | L1 Code | L2 Weights | L3 Data | L4 Deps / Runtime | Verdict |
|---|---|---|---|---|---|
| **Old: `F5-TTS`** | `0` (MIT) | **`2` (NC)** | **`2` (Emilia NC)** | `0` | **`2 (BLOCK)`** |
| **Old: `LiveKit Turn-Det`** | `0` (Apache) | **`2` (locked)** | `0` | **`2` (LiveKit only)** | **`2 (BLOCK)`** |
| **New: `Qwen3-TTS-12Hz`** | `0` (Apache) | `0` (Apache) | `0` (clean) | `0` | **`0 (PASS)`** |
| **New: `smart-turn-v3 + silero`** | `0` (BSD/MIT) | `0` (open) | `0` (clean) | `0` (any runtime) | **`0 (PASS)`** |

The original stack evaluates to $R_{\mathrm{sys}} = \max\{0, 2, 2, 0\} = \mathbf{2\ (BLOCK)}$, while the replacement clears every layer to $R_{\mathrm{sys}} = \mathbf{0\ (PASS)}$.

> **Failure Boundary**: $r_{m,l}$ shifts dynamically with policy $\mathcal{P}$—crossing a 10M USD revenue cap or moving from cloud to edge flips `WARN` directly to `BLOCK` (`E15-11`); any component missing a root `LICENSE` or with unverified upstream data (`L14`) defaults to `BLOCK`. Four legal terms recur below: **copyleft** means reciprocal open-source terms requiring derivative releases to share source under the same license; **OSI** (Open Source Initiative) certifies standard open licenses with no use-field bans; **AUP** (Acceptable Use Policy) appends prohibited-use lists outside the core license; and **gated** means requiring account sign-in/click-through for compliance tracking, which does not imply non-commercial.

Pin the **Four-Layer Commercial Compliance Red-Line Decision Table** directly into project kickoff reviews:

| Audit Layer | Mandatory Check | Typical Red-Line Triggers (Verified 2026-12) | Clean Commercial Replacement |
|---|---|---|---|
| **L1 Code** | Inspect root `LICENSE`, secondary scripts, and strong-copyleft scope | `unsloth Studio` (AGPL-3.0), `Seed-VC` (GPL-3.0, `L23`), `TEN-VAD` (non-OSI edge/compete ban, `L08`), unlicensed eval repos (`L14`) | Use pure Apache-2.0/MIT repos; edge VAD → `silero-vad` (MIT) or `FireRedVAD` (Apache-2.0) |
| **L2 Weights** | Check each checkpoint's HF Model Card; never infer small variants from large ones | `Qwen2.5-Omni-3B` (NC vs. 7B), `Voxtral-4B-TTS` (NC), `Fish S2-Pro` (Research License zero free quota vs. `Drama 3` FACL `<500k USD`), `DiariZen` 2026 weights (NC, `L28`) | Choose Apache-2.0/CC-BY-4.0 checkpoints (`Qwen3-Omni`, `Qwen3-TTS`, `CosyVoice 3`, `pyannote 3.1/community-1`) |
| **L3 Data Inheritance** | Trace paper data tables and upstream VAE corpora for NC shard contagion | `F5-TTS / Spark-TTS / X-Codec 2.0 / LLaSE-G1` (original `Emilia` NC, `L05`), `ThinkSound / AudioX` (`WavCaps` BBC NC, `L19`), noisy `LibriMix` (`WHAM!` NC) | Use cleanly isolated `Emilia-YODAS` (CC-BY-4.0, e.g., `NeuCodec`) or fully cleared corpora |
| **L4 Deps & Caps** | Scan `requirements.txt` for hidden models, revenue/MAU/geo caps, and statutes | `LivePortrait` (embeds `InsightFace` NC, `L11`), `DiffRhythm 2` (default `MuQ-MuLan-large` NC, `L27`), `LTX-2.5` (`<10M USD` rev, `L10`), `MiniMax-Music3` (`<20M USD`, `L26`), `HunyuanVideo-Foley` (EU/UK/KR ban, `L18`) | Swap NC plugins (e.g., MediaPipe); codify revenue/geo gates in CI; verify CA SB 1000 & EU AI Act Art. 50 (`L29`) |

<a name="sec-15-5-2"></a>

### 15.5.2 Three Frequently Misjudged Clean Cases, 268-Repo Audit Distribution & Ecosystem Ledger Slice

> **Three Frequently Misjudged Cases Confirmed Commercially Clean via Primary Model Cards (Details in [`HB-06 §3.2`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md))**
>
> - **1. `NVIDIA Streaming Sortformer v2 / v2.1` & `Canary-Qwen-2.5B`**: `v2` and `Canary-Qwen-2.5B` are **`CC-BY-4.0`**, and `v2.1` uses the **`NVIDIA Open Model License`**; only early offline `v1` carried CC-BY-NC-4.0.
> - **2. `pyannote 3.1 / community-1` & `Kyutai Pocket-TTS`**: Licensed **`MIT`** and **`CC-BY-4.0`** respectively; Hugging Face gating (`HF_TOKEN`) tracks compliance and **does not imply non-commercial**.
> - **3. `Emilia-YODAS` (`2501.15907`, 114k+ h) & `XY-Tokenizer`**: Isolated `Emilia-YODAS` is **`CC-BY-4.0`**; `XY-Tokenizer` lacks a root GitHub `LICENSE` file yet explicitly declares **`Apache-2.0`** in its official README and HF Model Card (archive a dated snapshot).

Legal engineering must also separate three often-confused clauses: **`GPL-3.0`** permits commercial use but triggers reciprocal source release upon distributing binaries or derivative weights; **`AGPL-3.0`** extends that copyleft trigger to networked SaaS; and **`NC` (Non-Commercial)** outright prohibits commercial monetization even if your own code is open-sourced. The complete `L01–L29` repository ledger lives in [`ecosystem.html`](../site_en/ecosystem.html), [`HB-06 §3.3`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md), and [`2026-12.json`](../reports/snapshots/2026-12.json); the dynamic top-5 offline slice embeds below:

<!-- ECOSYSTEM_SLICE: ch15 max=5 -->

![Figure 68: Four-layer open-source audio license risk matrix and 268-repository audit distribution](../figures_en/fig68_ch13_license_4layer_risk.png)

**Three Questions to Read Figure 68**: **(1) How does panel `(a)` visualize single-layer veto?** The top four rows (`Qwen3-Omni`, `Gemma 4`, `PersonaPlex-7B`, `Pipecat`) pass all four layers in green. The bottom six trip red blocks on one or two layers: `Qwen2.5-Omni-3B` at L2 research NC, `F5-TTS` at L2+L3, `LiveKit Turn-Det` at L2 runtime lock, `TEN-VAD` at L1+L2, `LivePortrait` at L4, and `LTX-2/2.5` (`<10M USD` cap) at L2 above 10M USD. **(2) How does panel `(b)` break down all 268 locked repositories?** Across the **`268` locked upstream repos** in `SOURCES.lock.json`, **`201`** are default-fetched (197 permissive + 4 weak copyleft) and **`67`** require explicit opt-in isolation (65 non-commercial + 2 strong copyleft: `unsloth Studio` AGPL-3.0 and `Seed-VC` GPL-3.0). **(3) What do automated tests show?** `E15-10` flags 5 of 8 common stacks, and `E15-11` flips `LTX-2/2.5` from `WARN` at `3M USD` revenue to `BLOCK` at `25M USD`.

---

<a name="sec-15-6"></a>

## 15.6 Hard-Constraint Pareto Selection Tree & Four Real-World Production Sign-Offs

<a name="sec-15-6-1"></a>

### 15.6.1 Two-Step Selection: Hard-Constraint Gate → Multi-Objective Pareto Frontier

Subjective weighted scoring ("40% accuracy + 30% latency + 30% cost") lets high scores mask fatal defects—a 6.5 GiB model crashes a 3 GiB phone, and a non-commercial weight fails legal sign-off. Principled selection splits cleanly into two steps: **Step 1 eliminates any candidate failing a hard constraint to form feasible set $\mathcal{F}$; Step 2 drops strictly dominated candidates within $\mathcal{F}$ to retain the non-dominated Pareto frontier $\mathcal{P}^*$**.

#### Core Equation 6: Hard-Constraint Feasible Gate & Componentwise Pareto Frontier (`E15-12`, `E15-13`)

Every hard cap rearranges into the standard form $g_r(x) \le 0$ (for example, $M(x) \le 3.0\ \mathrm{GiB}$ becomes $M(x) - 3.0 \le 0$). With all objectives oriented for minimization, **candidate $x$ strictly dominates candidate $y$** ($x \prec y$) iff $x$ is at least as good on every axis and strictly better on at least one:

$$
x \prec y \;\Longleftrightarrow\; \bigl(\forall k \in \{1,\dots,K\},\; f_k(x) \le f_k(y)\bigr) \;\land\; \bigl(\exists k_0,\; f_{k_0}(x) < f_{k_0}(y)\bigr)
$$

> **Symbol quick-key**: $x \prec y$ means $x$ outperforms $y$ across the board (so $y$ is dropped), where $f_k(\cdot)$ is the $k$-th minimized objective (negating higher-is-better axes such as $-\mathrm{RTFx}$).

Applying all $R$ hard gates yields feasible set $\mathcal{F}$, and dropping every dominated candidate leaves Pareto frontier $\mathcal{P}^*$:

$$
\mathcal{F} = \bigl\{\,x \in \mathcal{C} \;\big|\; g_r(x) \le 0,\ r = 1, \dots, R\,\bigr\}, \qquad
\mathcal{P}^* = \mathrm{NonDominated}\!\left(\mathcal{F},\, \mathbf{f}\right)
\tag{15-10}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit & Typical Range |
|---|---|---|---|
| $\mathcal{C},\ \mathcal{F}$ | Input / State | Full candidate pool and feasible subset passing all $R$ hard constraints | Finite discrete sets, $\mathcal{F} \subseteq \mathcal{C}$ |
| $g_r(x) \le 0$ | Control | $r$-th non-negotiable hard gate (shifted to non-positive form) | Scalar inequality; any violation eliminates $x$ |
| $\mathbf{f}(x) = (f_1,\dots,f_K)$ | State | Objective vector oriented for minimization (negate higher-is-better terms like $-\mathrm{RTFx}$) | $\mathbb{R}^K$, $k = 1,\dots,K$ |
| $\mathcal{P}^*$ | Output · Target | Non-dominated Pareto frontier after dropping every $y$ with some $x \prec y$ | $\mathcal{P}^* \subseteq \mathcal{F}$, scale-invariant |

> **30-Second 4-Candidate Elimination Table (Meeting ASR Drill)**: Hard gates are on-prem privacy + commercial clean + 8-set WER $\le 7.5\%$; objectives are min WER and max RTFx:

| Candidate | Hard-Constraint Gate | 8-Set WER ($\downarrow$) | RTFx ($\uparrow$) | Final Decision |
|---|---|---:|---:|---|
| **`GPT-4o-Transcribe`** | Fails on-prem privacy | `5.80%` | `500×` | **Eliminated at Step 1** |
| **`Qwen3-ASR-1.7B`** | Missing 8-set scores | Pending | Pending | **Quarantined (`pending`)** |
| **`Whisper-large-v3`** | Passes gates | `7.44%` | `145.51×` | **Dominated by `Parakeet v2`** |
| **`Parakeet-TDT-0.6B v2`** | Passes gates | **`6.05%`** | **`3,386.02×`** | **Survives on frontier $\mathcal{P}^*$** |

<details data-pdf-mode="open-compact"><summary>Theoretical Properties: Scale Invariance, Non-Convex Concavity Sketch, and Missing-Value Isolation</summary>

- **(1) Positive scale invariance**: Multiplying any objective by $c_k > 0$ (e.g., milliseconds to seconds) leaves componentwise ordering and $\mathcal{P}^*$ unchanged, whereas linear weighted sums flip ranks when units change.
- **(2) Non-convex frontier completeness (why linear weights miss concave trade-offs)**: On a 2D minimization plane (lower-left is better), place three non-dominated points in an inward-denting curve: A `(1, 9)`, interior compromise C `(6, 6)`, and B `(9, 1)` (mutually non-dominated, with $6 + 6 = 12 > 10$ strictly tucked into the concave pocket above-right of segment AB). For any positive weighted sum $S(x) = w_1 f_1 + w_2 f_2$ ($w_1, w_2 > 0,\ w_1 + w_2 = 1$), $\min(S(A), S(B)) = \min(1 + 8w_2,\ 9 - 8w_2) \le 5 < 6 = S(C)$: pushing any downward-sloping line from the lower-left upward always hits outer vertices A or B first and can never touch C tucked above segment AB:

    ```text
      f2 (Latency ↓)
       9 |  * A(1,9)
       8 |    \
       7 |      \
       6 |        \   * C(6,6)  <-- Concave trade-off above AB: unreachable by linear weights, non-dominated
       5 |          \           <-- Any weighted line sweeping from lower-left hits A or B first (min <= 5 < 6)
       4 |            \
       3 |              \
       2 |                \
       1 |                  * B(9,1)
         +-------------------------> f1 (Error Rate ↓)
            1         6     9
    ```

    Componentwise dominance recovers all non-convex Pareto points without omission.

- **(3) Missing-value isolation (`None → pending`)**: Candidates lacking matched measurements are neither passed nor imputed optimistically—they stay quarantined in `pending` until evaluated under the same protocol.

</details>

> **Failure Boundary**: A Pareto frontier returns the optimal trade-off set rather than one point—final choice still incorporates MLOps staffing and break-even call volume. Omitting a critical dimension (such as native 48 kHz output) can also wrongly mark a specialized candidate as dominated in lower-dimensional projection.

![Figure 129: Speech and omni-modal open-source system selection decision tree (hard-constraint gate to Yes/No branches)](../figures_en/fig129_concept_selection_decision_tree.png)

**Three Questions to Read Figure 129**: **(1) What role does the dark-gray top gate play?** It applies four-layer license, latency, VRAM, and budget vetoes before any architecture comparison starts. **(2) How does left-side real-time full-duplex (`TTFA < 350 ms`) branch?** Edge devices `< 8 GiB` route to `Gemma 3n/4 Edge` or `MiniCPM-o + Mimi`; cloud deployments split at `300k min/month` between self-hosted `vLLM-Omni` and managed realtime APIs. **(3) Where do right-side single-task branches land?** Streaming TTS clears the Apache/MIT gate into `CosyVoice 3 / Qwen3-TTS + AudioSeal`, while transcription/diarization lands on `Qwen3-ASR / Parakeet-TDT / Whisper + pyannote`.

<a name="sec-15-6-2"></a>

### 15.6.2 Four Production Scenario Sign-Offs & Late-2026 Cost Anchors

The table below extracts `2026-12-25` cost anchors for a standard 5-minute, 10-turn call (in `USD/min`; full ledger and $O(K^2)$ compounding proof in [Chapter 10 §10.4](10_voice-agent-engineering.md#sec-10-4) and [`2026-12.json`](../reports/snapshots/2026-12.json); Hume family shut down `2026-11-13`, archived in snapshot):

| Cost Tier (2026-12 Active Anchors) | Representative Options & Unit Cost (USD/min) | Key Selection Boundary |
|---|---|---|
| **Cascaded Voice Stack** | Low-cost WebRTC `0.016–0.020`; standard SIP/PSTN `0.035–0.046` | Higher serial latency; barge-in wasted TTS synthesis adds `15%–35%` |
| **Usage-Based Native S2S** | `Meta Muse Realtime` `0.020`; `gemini-4-live` sliding `~0.029` / uncached `0.0423`; `Nova 2.5 Sonic` `0.025–0.042` | `gemini-live-1` adds `95%` implicit cache; enable sliding compression on long calls |
| **Premium Full-Duplex APIs** | `gpt-live-1.2` audio `0.050` / AV `0.070` (idle `0.020` + backend tokens); `Grok Voice 3.0` `0.080`; `gemini-live-duplex-1` `0.090 / 0.105` | Verify exact model version, cache hit rate, backend LLM fees, and effective date |
| **Self-Hosted GPU (H100)** | `vLLM-Omni` FP8 compute `0.0033–0.0048` (`~0.006` w/ transport); `PersonaPlex-7B` `0.033–0.042` | Via `monthly fixed cost ÷ per-minute savings` (including `15k USD/mo` MLOps + 2-GPU HA floor), break-even sits at `~347k–1,119k min/mo` |

Combining Figure 129, [`HB-04`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md), and solvers `E15-12`/`E15-13`, the four production sign-offs map out as follows:

| Scenario (Exercise) | Non-Negotiable Hard Constraints | Eliminated / Dominated Candidates | Pareto Frontier Winners $\mathcal{P}^*$ | Mandatory Sign-Off Checks |
|---|---|---|---|---|
| **A. Low-Latency Commercial Support** (`E15-12` S1) | Commercial clean, TTFA $\le 400\ \mathrm{ms}$, cost $\le 0.08\ \mathrm{USD/min}$, task $\ge 70\%$ | Uncached high-cost API, PSTN cascade, NC `Freeze-Omni` | **`gemini-4-live`** / **`gpt-live-1.1`** / **Self-hosted FP8 `vLLM-Omni`** | FDB v3 + $\tau^3$-Voice + JSON schema + dual-order judge |
| **B. Offline Mobile Edge** (`E15-12` S2) | Commercial clean, offline, RAM $\le 3.0\ \mathrm{GiB}$, chunk $\le 100\ \mathrm{ms}$ | Cloud API, 6.5 GiB `MiniCPM-o 4.5`, NC `Qwen2.5-3B` | **`Sherpa(Parakeet+Kokoro)`** / **`Gemma 3n E2B`** / **`Gemma 4 Edge INT4`** | Thermal throttle stress test + `T-Mimi` FP32 tail check |
| **C. Commercial Multilingual TTS** (`E15-13` S3) | Commercial clean (zero Emilia NC), EN $\le 2.20\%$, ZH $\le 1.30\%$ | NC `F5-TTS`/`Voxtral-4B-TTS`, `CosyVoice 2`; 48 kHz option dominated in 3D | **`Qwen3-TTS-12Hz-1.7B`** (101 ms) / **`CosyVoice 3`** (ZH 0.71%, Hard 5.66%) | Within-panel CMOS + `SIM-o` + watermark & GB 45438-2025 |
| **D. Enterprise Meeting ASR** (`E15-13` S4) | On-prem private, clean license, 8-set WER $\le 7.50\%$ | Cloud & NC stacks; `Qwen3-ASR` `pending`; `Whisper` dominated | **`Canary-Qwen-2.5B`** / **`Parakeet-TDT v2`** (with `pyannote` MIT) | Matched RTFx + `cpWER / tcpWER` + code-switched `MER` |

<a name="sec-15-6-3"></a>

### 15.6.3 Minimum Pre-Launch Verification Checklists Across Six System Types

| Target System Type | Minimum Benchmark Suite (2026-12 Standard) | Core Objective & Automated Metrics | Mandatory Human & Compliance Sign-Off |
|---|---|---|---|
| **ASR Transcription** | Open ASR (9-set w/ `URGENT24`) + FLEURS + CHiME-8 + 4-set Mandarin | Raw & normalized WER/CER/MER, `cpWER/tcpWER`, RTFx | Finance/medical ITN spot-check + silence-loop audit |
| **Zero-Shot / Expressive TTS** | Seed-TTS-Eval + `CV3-Eval` + EmergentTTS + InstructTTSEval + TTSDS2 | WER/CER, **`SIM-o`**, TTSDS2, Audiobox (CE/PQ) | Within-panel blind **CMOS** + 4-layer license + watermark |
| **Audio Reasoning LALM** | MMAU-Pro + MMAR + SpeechR + AcousticBench + XARES-LLM + HalluAudio + DEAF | Multi-hop accuracy, hallucination F1, DEAF acoustic loyalty | Text-only ablation + quantized emotion & lexical-tone probes |
| **Real-Time Full-Duplex Agent** | FDB v2/v3 + $\tau^3$-Voice + ProactiveAudioBench / ProVoice-Bench + Cekura | TOR, p50/p95 latency, TS/PF, $\mathrm{pass}^k$ | Order-swapped judges + Speech Agent Arena blind test |
| **Omni & Long-Audio** | WorldSense + Daily-Omni + Video-MME + VoiceGiraffe + Audio MultiChallenge + SEA-SpeechBench | Modality-ablation accuracy, multi-turn recall, hour-scale retrieval | Explicitly tag `w/ audio`; never mix with `w/ sub` |
| **Music / Foley / SE / Anti-Spoof** | AudioCaps + WildSongBench + URGENT 2026 + ASVspoof 5 + BEANS-Next | `fadtk` $\mathrm{FAD}_\infty$, DeSync, SAJ, EER / min-tDCF | **MUSHRA** (hidden ref + LPF anchors) + license audit |

> **Engineering Track (Track B) Completion → Layer-2 Capstone [`HB-07`](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)**: Completing Chapter 15 equips you with all Track B evaluation and selection tools—head into `HB-07` to integrate full-duplex orchestration, data curation, quantized `vLLM-Omni` serving, four-layer license gating, and post-training end to end.

---

<a name="sec-15-7"></a>

## 15.7 [★★ Advanced] Bradley–Terry Confidence Intervals, Proxy Calibration & Bias-Reduced $\mathrm{FAD}_\infty$

> Designed for algorithm researchers and evaluation-platform engineers, this section covers the statistical kernels behind live blind arenas (`TTS-Arena-V2`, `Artificial Analysis Voice Arena`, `Speech Agent Arena`, `Talk Arena`), proxy calibration curves, and high-dimensional $\mathrm{FAD}_\infty$.

<a name="sec-15-7-1"></a>

### 15.7.1 Bradley–Terry Maximum-Likelihood Elo Ratings & Bootstrap 95% Confidence Intervals

Sequential chess-style Elo drifts with match arrival order. Modern audio blind arenas instead fit a **Bradley–Terry pairwise model** via global Maximum Likelihood Estimation (MLE) across all historical votes, convert order-invariant latent strengths linearly onto the 400-point Elo scale, and attach 95% non-parametric bootstrap confidence intervals.

#### Core Equation 7: Bradley–Terry Win Probability, 400-Point Elo Mapping & Bootstrap CI (`E15-14`)

Where does the conversion factor $400/\ln 10 \approx 173.72$ come from? Rewriting base-$e$ exponentiation in base 10 links natural-log skill directly to the 400-point chess scale:

$$
\exp\!\big(-(\beta_i - \beta_j)\big) = 10^{-(\beta_i - \beta_j)/\ln 10} = 10^{(R_j - R_i)/400} \;\Longrightarrow\; R_i - R_j = \frac{400}{\ln 10}(\beta_i - \beta_j)
$$

> **Symbol quick-key**: This change of base scales natural-log skill difference $\beta_i - \beta_j$ onto the 400-point Elo difference $R_i - R_j$ via $400/\ln 10 \approx 173.72$.

Because win odds depend only on differences (shifting all skills by a constant changes nothing), subtracting the mean $\frac{1}{M}\sum\beta_k$ pins the average rating to a "sea-level anchor" $R_0 = 1000$. Sorting the $B$ bootstrap Elo estimates and trimming the bottom `2.5%` and top `2.5%` ($Q_{0.025}, Q_{0.975}$) frames the 95% confidence interval:

$$
\begin{aligned}
P(i \succ j) &= \sigma(\beta_i - \beta_j) = \frac{1}{1 + \exp\!\big(-(\beta_i - \beta_j)\big)} = \frac{1}{1 + 10^{(R_j - R_i)/400}}, \\
R_i &= R_0 + \frac{400}{\ln 10}\left(\beta_i - \frac{1}{M}\sum_{k=1}^{M}\beta_k\right), \qquad
\mathrm{CI}_{1-\alpha}(R_i) = \Big[Q_{\alpha/2}\!\left(\{\hat{R}_i^{(b)}\}_{b=1}^{B}\right),\; Q_{1-\alpha/2}\!\left(\{\hat{R}_i^{(b)}\}_{b=1}^{B}\right)\Big]
\end{aligned}
\tag{15-11, 15-12, 15-15}
$$

*Note*: Eqs. `(15-13)` and `(15-14)` cover the ridge-regularized MLE and Hessian derivations inside the proof drawer below.

| Symbol | Role | Plain-English Meaning | Dimension, Unit & Typical Range |
|---|---|---|---|
| $P(i \succ j)$ | State | Theoretical probability that model $i$ beats model $j$ in blind voting | Probability scalar $\in (0, 1)$ |
| $\beta_i$ | State | Latent log-strength of model $i$ (mean-centered to pin the sea-level anchor) | Real scalar, $i = 1,\dots,M$ |
| $R_i,\ R_0$ | Output · Target | 400-point Arena Elo rating and sea-level anchor (typically $R_0 = 1000$) | Real scalar; `173.72` Elo $\leftrightarrow \Delta\beta = 1$ |
| $\hat{R}_i^{(b)},\ Q_{\alpha/2}$ | State / Output | Bootstrap Elo in round $b$ and sorted trim quantile (95% CI uses $\alpha = 0.05$) | $b = 1,\dots,B$ (typically $B \ge 200$) |

> **30-Second Check**: Over 40 matches, Model 0 wins 30 and Model 1 wins 10. Setting $\sigma(\beta_0 - \beta_1) = 0.75$ gives $\beta_0 - \beta_1 = \ln 3 \approx 1.0986$, an Elo gap of $(400/\ln 10)\ln 3 \approx \mathbf{190.85}$ (**`1095.4`** vs. **`904.6`** anchored at 1000). In `E15-14`'s 6-model, 600-match arena, damped Newton converges to gradient norm **`1.18e-14`**, yielding Elos `[1177.3, 1051.6, 1068.0, 980.9, 891.8, 830.4]` with 200-bootstrap 95% CI widths `84.8–92.8` points. By the scaling derivation below, resolving a `20 / 10`-point Elo gap requires ~**`1,160 / 4,640`** direct head-to-head votes.

<details data-pdf-mode="open-compact"><summary>Proof: Concavity of Log-Likelihood, Graph Laplacian Hessian, and Sample-Size Scaling (Eq. 15-13 and 15-14)</summary>

1. **Ridge-regularized log-likelihood, gradient, and Hessian**: Let $W_{ij}$ be wins of $i$ over $j$, $N_{ij} = W_{ij} + W_{ji}$ total bouts, $w_i = \sum_{j \neq i} W_{ij}$ total wins of $i$, $p_{ij} = \sigma(\beta_i - \beta_j)$ predicted win odds, and ridge weight $\lambda \ge 0$:
   $$\ell(\boldsymbol{\beta}) = \sum_{i=1}^{M}\sum_{j \neq i} W_{ij}\,\ln \sigma(\beta_i - \beta_j) - \frac{\lambda}{2}\|\boldsymbol{\beta}\|_2^2 \tag{15-13}$$
   $$\frac{\partial \ell}{\partial \beta_i} = w_i - \sum_{j \neq i} N_{ij}\,p_{ij} - \lambda \beta_i, \qquad H_{ii} = -\sum_{j \neq i} N_{ij}\,p_{ij}(1 - p_{ij}) - \lambda, \qquad H_{ij} = N_{ij}\,p_{ij}(1 - p_{ij})\ (i \neq j) \tag{15-14}$$
   The negative Hessian $-\mathbf{H}$ is a **weighted graph Laplacian** ("node degree minus edge weights", symmetric positive semi-definite) plus $\lambda\mathbf{I}$, guaranteeing strict concavity. Adding the **rank-1 sea-level anchor** $\frac{1}{M}\mathbf{1}\mathbf{1}^\top$ pins the mean skill to remove the constant-shift nullspace, letting damped Newton reach machine precision in 5–8 steps with predicted wins matching observed wins exactly.
2. **Three-line derivation of the `1,160`-match scaling law**:
   - **Step 1 (Fisher information & variance)**: For two closely matched models ($p \approx 0.5$) playing $n$ direct bouts, each bout carries Fisher information $p(1-p) = 0.25$, totaling $n/4$, so $\mathrm{Var}(\widehat{\Delta\beta}) \approx 1/(n/4) = 4/n$ and standard error $\mathrm{SE}(\widehat{\Delta\beta}) \approx 2/\sqrt{n}$.
   - **Step 2 (Convert to 95% Elo width)**: Multiplying by full 95% width factor $2 \times 1.96 = 3.92$ and Elo scale $400/\ln 10 \approx 173.72$ yields 95% CI full width $\approx 3.92 \times 173.72 \times (2/\sqrt{n}) \approx \mathbf{1{,}362/\sqrt{n}}$ (half-width ~$681/\sqrt{n}$).
   - **Step 3 (Solve for 20-Elo resolution)**: Requiring half-width $\le 20$ gives $681/\sqrt{n} \le 20 \implies n \ge (681/20)^2 \approx \mathbf{1{,}160}$ bouts (`4 × 1,160 = 4,640` for `10` Elo).
   Because model estimates co-vary, test significance between two specific models via the 95% CI of paired differences $\hat{R}_i^{(b)} - \hat{R}_j^{(b)}$ rather than eyeballing marginal CI overlap alone.

</details>

> **Failure Boundary**: If the directed win graph is not strongly connected (e.g., an undefeated island or two disjoint clusters), unregularized MLE is non-unique or diverges; ridge regularization yields finite numbers but cannot create statistical ranking evidence between disconnected groups.

<a name="sec-15-7-2"></a>

### 15.7.2 UTMOS High-Fidelity Ceiling & Top-4 Rank Inversion (`E15-15`)

Across 8 systems spanning simulated MOS `2.45–4.65`, global UTMOS achieves Spearman $\rho_S = \mathbf{0.7619}$ (linear calibration RMSE `0.2324`) versus multidimensional `TTSDS2`'s $\mathbf{0.9762}$. Zooming into the MOS `> 4.0` near-human Top-4, UTMOS systematically rewards flat, oversmoothed synthesis and completely reverses human preference ($\rho_S$ and Kendall $\tau_a$ both flip to **`-1.0000`**, RMSE worsens to `0.3051`), while `TTSDS2` holds **`+1.0000`**:

| Human Rank | System Archetype | Simulated Human MOS ($\uparrow$) | UTMOS Proxy Score (Proxy Rank) | `TTSDS2` Rank |
|---:|---|---:|---|---:|
| **`#1`** | Real Human Reference (natural breath/prosody) | **`4.65`** | `4.18` (misranked **`#4`**) | **`#1`** |
| **`#2`** | Expressive Neural TTS | `4.48` | `4.24` (misranked `#3`) | `#2` |
| **`#3`** | Balanced Streaming TTS | `4.28` | `4.29` (misranked `#2`) | `#3` |
| **`#4`** | Oversmoothed Monotone TTS | `4.06` | **`4.38`** (misranked **`#1`**) | `#4` |

<a name="sec-15-7-3"></a>

### 15.7.3 Fréchet Audio Distance (FAD) & Bias-Reduced $\mathrm{FAD}_\infty$ Extrapolation (`E15-16`)

Approximating reference and generated audio embeddings as two high-dimensional Gaussian clouds, **Fréchet Audio Distance (FAD)** measures the minimum transport work (squared 2-Wasserstein distance) required to shift and reshape one cloud into the other. In 1D, it simplifies to $\mathrm{FAD}_{1\mathrm{D}} = (\mu_r - \mu_g)^2 + (\sigma_r - \sigma_g)^2$ (squared center gap plus squared spread gap); in $d$ dimensions:

$$
\mathrm{FAD} = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}\!\left(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g - 2\!\left(\boldsymbol{\Sigma}_r \boldsymbol{\Sigma}_g\right)^{1/2}\right) \tag{15-16}
$$

> **Symbol quick-key**: $\boldsymbol{\mu}_r,\boldsymbol{\mu}_g \in \mathbb{R}^d$ and $\boldsymbol{\Sigma}_r,\boldsymbol{\Sigma}_g \in \mathbb{R}^{d\times d}$ denote reference and generated embedding sample means and covariances, and $\operatorname{Tr}(\cdot)$ is the matrix trace (sum of diagonal entries).

**Symmetric Similarity Transform & Non-Negative Clipping**: When $n \le d$ or roundoff strikes, taking the square root of non-symmetric $\boldsymbol{\Sigma}_r\boldsymbol{\Sigma}_g$ directly introduces imaginary numbers. Because $\boldsymbol{\Sigma}_r\boldsymbol{\Sigma}_g$ is similar to the symmetric matrix $\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}$, both share identical eigenvalues and square-root trace, yet the symmetric form guarantees real eigenvalues. Stable code builds $\mathbf{M} = \frac{1}{2}(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2} + (\cdot)^\top)$, clips $\lambda_k^+ = \max(\lambda_k, 0)$, and replaces the square-root trace with $\sum_{k=1}^{d}\sqrt{\lambda_k^+}$ (Appendix C §23.3).

**Small-Sample "Sampling-Jitter Tax" $+c/n$ & $\mathrm{FAD}_\infty$ Extrapolation**: Even when generated and reference sets come from the exact same distribution, drawing only $n$ samples injects $\frac{1}{n}\operatorname{Tr}(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g)$ of random mean-estimation variance plus $O(1/n)$ covariance bias. The smaller $n$ is, the heavier this sampling-jitter tax grows. Following `fadtk` (`2311.01616`), fitting linearly against $1/n$ removes the finite-sample bias:

$$
\widehat{\mathrm{FAD}}(n) \approx \mathrm{FAD}_\infty + \frac{c}{n} \tag{15-17}
$$

> **Symbol quick-key**: $n$ is sample size, $\widehat{\mathrm{FAD}}(n)$ is the finite-sample estimate, $\mathrm{FAD}_\infty$ is the $n\to\infty$ intercept, and slope $c > 0$ captures the $O(1/n)$ sampling-jitter tax.

In `E15-16`'s 12D Gaussian benchmark (analytic truth **`1.2500`**), four sample regimes and the linear extrapolation over $n \in \{100, 160, 250, 400, 800\}$ ($R^2 = \mathbf{0.9975}$) compare as follows:

| Sample Size $n$ | Estimator | Measured FAD | Error vs. Truth `1.2500` |
|---|---|---:|---|
| **`n = 40`** | Naive finite-sample FAD | **`3.9252`** | Inflated `+2.6752` (`>200%` positive bias) |
| **`n = 800`** | Naive finite-sample FAD | `1.4647` | Still retains `+0.2147` bias |
| **`n → ∞`** | $1/n$ linear $\mathrm{FAD}_\infty$ | **`1.3058`** | Only **`0.0558`** error (`98%` cut) |
| **`n = 8 < 12`** | Rank-deficient PSD clip | **`12.1162`** | Clips `-8.08e-16` cleanly; zero imaginary part |

![Figure 160: Bradley-Terry Elo 95% bootstrap confidence interval separation and finite-sample FAD(n) 1/n linear extrapolation to FAD_inf](../figures_en/fig160_ch14_bt_elo_ci_fad_inf.png)

**Three Questions to Read Figure 160**: **(1) How does panel `(a)` prevent phantom leaderboard claims?** Ranks #1 (`1177.3`) and #2 (`1068.0`) separate cleanly, whereas #2 and #3 (`1051.6`) overlap substantially—a ~16-point gap is not statistically significant at 600 votes. **(2) What does $1/n$ extrapolation fix in `(b)`?** It pulls $n=40$'s inflated `3.9252` cleanly along a tight line ($R^2 = 0.9975$) back to intercept `1.3058` near true `1.25`. **(3) What shared statistical lesson links both panels?** Finite-sample point estimates without CIs or extrapolation diagnostics routinely mistake sampling noise for model breakthroughs.

<a id="omni-mini-9b"></a>

> **Omni-Mini Zero-GPU Track Station 9b / 9 (Day 14 Finale · Bilateral Normalized WER/MER & 4-Layer Commercial License Sign-Off)**
> Continuing from [Station 9a](14_streaming-serving-edge.md#omni-mini-9a), our 9-station zero-GPU builder track concludes here: run bilateral edit-distance verification and the 4-layer "Code × Weights × Data × Dependencies" commercial license veto gate (package `ch14`).
>
> - **Reference verification**: `python3 -m codes.chapters.ch14.chapter14_experiments --exercise E15-01` and `--exercise E15-10`
> - **Zero-leakage fill-in**: Complete `todo_e14_01_levenshtein_wer_cer` and `todo_e14_10_four_layer_license_audit` in `codes/chapters/ch14/student/stubs.py`, then run `--mode student --check-student`.
> - **Full-stack graduation**: After finishing all 9 stations, continue to [Chapter 16 safety & watermark gates](16_safety-watermarking-privacy.md), [Appendix B six-level troubleshooting tree](22_appendix-guide.md), and [HB-07 Stages B–D](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md) on real GPUs.

---

<a name="sec-15-8"></a>

## 15.8 Chapter Failure-Boundary Ledger & 16 Zero-GPU Exercises (E15-01–E15-16)

<a name="sec-15-8-1"></a>

### 15.8.1 Eight Falsifiable Failure Boundaries

1. **Asymmetric or unsafe normalization corrupts WER**: Failing to lock an identical bilateral normalizer—or applying whitespace regex to CJK–Latin code-switching—invents `> 40 pp` of phantom WER (always normalize bilaterally and report `MER`).
2. **Speaker label drift destroys meeting WER**: Channel-by-channel scoring without minimum permutation turns `4%` real error into `72%` on a single label swap (use `cpWER` / `tcpWER`).
3. **Cross-panel absolute MOS stitching**: Range-equalizing bias invents `0.5–0.8+` points of phantom MOS gap on identical audio (use within-panel paired `CMOS` or `MUSHRA`).
4. **`SIM-r` coloration rank inversion**: Shared $\beta_{\mathrm{col}}^2$ lets lossy codecs outrank clean ones (use raw-reference `SIM-o` across models).
5. **High-fidelity UTMOS inversion & judge bias**: Above MOS `4.1`, UTMOS rank correlation turns negative; text-dominated audio judges suffer `> 80%` conflict hijacking and strong first-position bias.
6. **Window-normalized RTF**: Dividing by $D_{\mathrm{win}}$ instead of hop $D_{\mathrm{hop}}$ under-reports real compute load by $D_{\mathrm{win}}/D_{\mathrm{hop}}$, masking queue backlog.
7. **Code-only license audits**: Ignoring weights, training-data inheritance (e.g., original `Emilia` NC), or dependencies (`InsightFace`, `MuQ-MuLan`, runtime locks, revenue caps) causes commercial veto.
8. **Small-sample FAD & weighted-sum selection distortion**: Small-$n$ FAD bias depends on SNR and dimension (`>200%` in 12D `E15-16`, vs. ~`1.73%` for 1D mean gap 10, variance 1, $n=2$); inspect fit domains, and run hard-constraint gating before Pareto selection.

<a name="sec-15-8-2"></a>

### 15.8.2 16 Zero-GPU Hands-On Exercises (`E15-01`–`E15-16`)

Run all 16 deterministic experiments (`seed=2026`, `codes/chapters/ch14/core/`) on CPU in ~`0.2 s` from the repository root:

```bash
.venv/bin/python -m codes.chapters.ch14.chapter14_experiments
```

Below are **5 essential core exercises** (covering edit distance, normalization, `SIM-r` inversion, 4-layer licensing, and Pareto selection), followed by the remaining **11 extended exercises** inside a collapsible drawer.

<a id="e15-01"></a>

#### E15-01 `[Warm-up · Pencil & Paper]`: Minimum Edit Distance WER / CER & Silence-Loop Upper Bound

*Cross-chapter spiral link: connects [Chapter 4 E04-01](04_asr-translation-speaker.md#e04-01) and [Appendix A E21-15](21_appendix-symbols-math.md#e21-15).*

Using Eq. `(15-2)`–`(15-4)`, compare reference `"we test clean speech models on real data"` against `"we build clean speech on real audio data"` to find $N_{\mathrm{ref}}, N_C, N_S, N_D, N_I$, and WER. Then compute WER when 4 loops of `"thank you"` follow `"hello world"`, plus CER on a 7-character Mandarin reference (*jintian tianqi feichang hao*) with 1 deleted and 1 inserted character.

<details><summary>Hint</summary>

Check conservation $N_C + N_S + N_D = N_{\mathrm{ref}}$ first; 4 loops of `"thank you"` add 8 insertions over a 2-word denominator, showing WER has no `100%` cap.

</details>
<details><summary>Key Step</summary>

Exact matches are `we, clean, speech, on, real, data` ($N_C = 6$), with `test → build` ($N_S = 1$), dropped `models` ($N_D = 1$), and inserted `audio` ($N_I = 1$), giving $\mathrm{WER} = 3/8 = \mathbf{0.3750\ (37.50\%)}$.

</details>
<details><summary>Final Answer</summary>

- English sentence: $N_{\mathrm{ref}}=8,\ N_C=6,\ N_S=1,\ N_D=1,\ N_I=1,\ \mathrm{WER}=\mathbf{37.50\%}$.
- Silence loop: $N_{\mathrm{ref}}=2,\ N_I=8 \implies \mathrm{WER}=8/2=\mathbf{4.00\ (400\%)}$.
- 7-character Mandarin pair: 1 deletion ($N_D=1$) + 1 insertion ($N_I=1$) $\implies \mathrm{CER}=2/7\approx\mathbf{0.2857\ (28.57\%)}$.

</details>

<a id="e15-02"></a>

#### E15-02 `[Core · Zero-GPU Lab]`: Five Whisper Normalizer Traps & Asymmetric Mismatch Bias

Run `E15-02` on §15.3.2's 5 English pairs (33 normalized words; only `Boston → Austin` is a true error), comparing raw unnormalized, basic lowercase/strip, bilateral Whisper, and hypothesis-only Whisper micro-WER.

<details><summary>Hint</summary>

Bilateral Whisper normalization must hit $1/33 = 3.03\%$; normalizing only the hypothesis misaligns casing, punctuation, and numerals everywhere.

</details>
<details><summary>Final Answer</summary>

Raw **`62.50%`** → basic strip **`44.12%`** → bilateral Whisper **`3.03%`** → asymmetric hypothesis-only **`71.88%`**. Raw vs. bilateral gap **`59.47 pp`**; asymmetric vs. bilateral gap **`68.84 pp`** (`68.85 pp` from rounded numbers; Fig. 65a).

</details>

<a id="e15-06"></a>

#### E15-06 `[Core · Hand Calc + Lab]`: Red Line 2A — `SIM-o` vs. `SIM-r` Coloration Inflation & Rank Inversion

Using Eq. `(15-6)`–`(15-7)`, hand-compute theoretical `SIM-o`, `SIM-r`, and $\Delta_{\mathrm{SIM}}$ for codec A ($\alpha=0.95, \gamma=0.78, \eta=0.60, \beta_{\mathrm{col}}=0.10$) and colored codec B ($\alpha=0.72, \gamma=0.66, \eta=0.55, \beta_{\mathrm{col}}=0.68$), then run `E15-06` (64D noisy $\sigma=0.06$, 120 utterances) to compare empirical means.

<details><summary>Hint</summary>

Watch the $+\beta_{\mathrm{col}}^2$ term in `SIM-r`: for B, $\beta_{\mathrm{col}}^2 = 0.4624$ nearly rivals the true speaker term $\alpha\gamma = 0.4752$.

</details>
<details><summary>Final Answer</summary>

- Analytic: A gets `SIM-o = 0.7886`, `SIM-r = 0.7948`; B gets `SIM-o = 0.6024`, `SIM-r = 0.8641` (bias **`+0.2617`**).
- 64D empirical: A `0.7867 / 0.7911`, B `0.6019 / 0.8609`—**rank flips under `SIM-r` (wrongly putting B > A)**.

</details>

<a id="e15-10"></a>

#### E15-10 `[Core · Hand Calc + Lab]`: Four-Layer Commercial License Gate Audit

Under policy "commercial cloud on Pipecat, `2M USD` annual revenue," audit 8 stacks via Eq. `(15-9)` and §15.5 for `PASS / BLOCK`: `Qwen2.5-Omni-7B`, `Qwen2.5-Omni-3B`, `F5-TTS`, `Qwen3-TTS-12Hz + AudioSeal`, `livekit-turn-detector + silero-vad`, `pipecat-smart-turn-v3 + silero-vad`, `LivePortrait`, and `NeMo-Parakeet-TDT-0.6B-v2 + NeMo-Sortformer (v1)`.

<details><summary>Final Answer</summary>

Triggers **`5` `BLOCK`** and **`3` `PASS`**: blocked are `Qwen2.5-Omni-3B` (L2 NC), `F5-TTS` (L2+L3 Emilia NC), `livekit-turn-detector` on Pipecat (L2/L4 runtime lock), `LivePortrait` (L4 InsightFace NC), and offline `Sortformer v1` (L2 NC; upgrading to `v2/v2.1` passes); passed are `Qwen2.5-Omni-7B`, `Qwen3-TTS-12Hz + AudioSeal`, and `pipecat-smart-turn-v3 + silero-vad`.

</details>

<a id="e15-12"></a>

#### E15-12 `[Core · Hand Calc + Lab]`: Hard-Constraint Pareto Selection — Live Support (S1) & Offline Mobile (S2)

Apply Eq. `(15-10)` to both 6-candidate exercise pools (synthetic teaching figures, not cross-product rankings):

- **Scenario S1** (commercial, TTFA $\le 400\ \mathrm{ms}$, cost $\le 0.08\ \mathrm{USD/min}$, task $\ge 70$; optimize latency $\downarrow$, cost $\downarrow$, task $\uparrow$): (1) `gemini-4-live` (comm, 390 ms, 0.029, 79.6); (2) `gpt-live-1.1` (comm, 320 ms, 0.058, 81.7); (3) `gpt-realtime-2.1-uncached` (comm, 340 ms, 0.152, 76.0); (4) `SelfHost-vLLM-Omni-FP8` (comm, 234 ms, 0.006, 74.0); (5) `Cascaded-PSTN` (comm, 580 ms, 0.040, 78.0); (6) `Freeze-Omni-Local` (NC, 280 ms, 0.010, 68.0).
- **Scenario S2** (commercial, offline, RAM $\le 3.0\ \mathrm{GiB}$, chunk $\le 100\ \mathrm{ms}$; optimize RAM $\downarrow$, chunk $\downarrow$, quality $\uparrow$): (1) `Gemma-3n-E2B-LiteRT` (comm/off, 2.0 GiB, 49 ms, 82); (2) `Gemma-4-Edge-INT4` (comm/off, 2.6 GiB, 55 ms, 86); (3) `Sherpa-Parakeet+Kokoro82M` (comm/off, 0.9 GiB, 28 ms, 78); (4) `MiniCPM-o-4.5-Q4` (comm/off, 6.5 GiB, 85 ms, 89); (5) `Qwen2.5-Omni-3B-Mobile` (NC/off, 2.4 GiB, 60 ms, 80); (6) `Cloud-Gemini-Live` (comm/cloud, 0.1 GiB, 390 ms, 92).

<details><summary>Final Answer</summary>

- **S1**: Gate drops **`3`** (`gpt-realtime-2.1-uncached` over cost, `Cascaded-PSTN` over latency, `Freeze-Omni-Local` NC & under task); remaining 3 are mutually non-dominated: $\mathcal{P}^* = \{\text{gemini-4-live},\ \text{gpt-live-1.1},\ \text{SelfHost-vLLM-Omni-FP8}\}$.
- **S2**: Gate drops **`3`** (`MiniCPM-o-4.5-Q4` over `3.0 GiB`, `Qwen2.5-Omni-3B-Mobile` NC, `Cloud-Gemini-Live` non-offline & over latency); remaining 3 form an ascending ladder (`Sherpa 0.9G/78` → `Gemma-3n 2.0G/82` → `Gemma-4 2.6G/86`), all on $\mathcal{P}^*$.

</details>

<details><summary>Extended Exercises: Remaining 11 Audit, Selection, and Statistical Experiments (E15-03 to 05, 07 to 09, 11, 13 to 16)</summary>

<a id="e15-03"></a>

#### E15-03 `[Warm-up · Pencil & Paper]`: Code-Switched MER vs. Unsafe Whitespace WER & Raw CER

Compare a semantically identical Mandarin–English pair (*"we run a Python Transformer model today, great result"* differing only in `Python`/`python` casing and punctuation) under unsafe whitespace WER, raw CER, and standard MER; then hand-compute whitespace WER, pure CER, and MER for substituting `Whisper → WavLM` inside the 6-unit code-switched phrase *"please open the Whisper model"* (3 Han chars + `Whisper` + 2 Han chars).

<details><summary>Final Answer</summary>

Equivalent pair: whitespace WER `2/5 = 40.00%`, raw case/punctuation CER `3/33 = 9.09%`, standard MER `0/16 = 0.00%`. Single English word substitution: whitespace WER `1/3 = 33.33%`, pure CER `6/12 = 50.00%`, standard MER `1/6 = 16.67%`.

</details>

<a id="e15-04"></a>

#### E15-04 `[Core · Hand Calc + Lab]`: Multi-Speaker Meeting cpWER Minimum-Permutation Search

In a 3-speaker, 25-word meeting (`spk_A` 10 words, `spk_B` 10, `spk_C` 5), predictions place `spk_B` on `spk_0`, `spk_A` (with 1 error `faster → lower`) on `spk_1`, and `spk_C` on `spk_2`. Compare unpermuted WER against `cpWER` via Eq. `(15-5)`.

<details><summary>Final Answer</summary>

Unpermuted alignment yields **`72.00%`** (18/25); optimal permutation $\pi^*: (\mathrm{A}\to 1,\ \mathrm{B}\to 0,\ \mathrm{C}\to 2)$ gives $N_S=1, N_D=0, N_I=0$, recovering exact $\mathrm{cpWER} = 1/25 = \mathbf{4.00\%}$.

</details>

<a id="e15-05"></a>

#### E15-05 `[Zero-GPU Lab]`: Red Line 1 — Cross-Panel MOS Anchor Drift vs. Within-Panel Paired CMOS

Run `E15-05` (seed `2026`): 5 systems with true quality `[1.8, 2.5, 3.6, 4.3, 4.7]`, placing system #2 in weak panel `{0, 1, 2}` vs. strong panel `{2, 3, 4}` (30 raters each). Compare cross-panel absolute MOS drift vs. strong-panel paired CMOS (#4 minus #2).

<details><summary>Final Answer</summary>

System #2 scores **`3.818`** in the weak panel and **`2.989`** in the strong panel (**`+0.830`** phantom gap); within-panel paired CMOS yields mean **`+1.345`** with 95% CI half-width **`±0.091`**.

</details>

<a id="e15-07"></a>

#### E15-07 `[Zero-GPU Lab]`: Red Line 2B — DEAF Acoustic Blindspot & AudioJudge Position-Flip Bias

Run `E15-07` (seed `2026`, 200 pairs) under DEAF acoustic-text conflict (text weight `0.68`) and pairwise first-position bias (`0.42`). Measure acoustic loyalty, text hijacking, one-way first-choice rate/accuracy, swap flip rate, and consistent-subset accuracy.

<details><summary>Final Answer</summary>

DEAF acoustic loyalty is only **`16.0%`** (text hijacking **`84.0%`**); one-way first-choice rate is **`74.0%`** (raw accuracy **`71.0%`**), swap flip rate hits **`52.0%`**, and order-consistent accuracy climbs to **`100.0%`**.

</details>

<a id="e15-08"></a>

#### E15-08 `[Warm-up · Pencil & Paper]`: Repeated-Trial Reliability $\mathrm{pass}^k$ & Parameter-Filling Denominator Scope

Via Eq. `(15-8)`, compute $\mathrm{pass}^4$ for single-call rates `0.85`, `0.796`, and `0.38` plus $\mathrm{pass}^8$ for the second; given three task-family argument-filling scores `1.25%`, `0%`, `0.29%`, compute the macro mean and explain why single-tool selection `99.75%` cannot derive conditional accuracy.

<details><summary>Final Answer</summary>

$\mathrm{pass}^4$ equals **`52.20%`**, $0.796^4 =$ **`40.15%`** ($\mathrm{pass}^8 =$ **`16.12%`**), and **`2.09%`**; macro mean `0.5133%`; cross-family mean and single-tool selection have different denominators—conditional accuracy must be measured directly on the same tool-selected queries.

</details>

<a id="e15-09"></a>

#### E15-09 `[Warm-up · Pencil & Paper]`: Red Line 3 — Lookahead Causality & Hop-Normalized RTF Audit

*Cross-chapter spiral link: connects [Appendix A E21-08](21_appendix-symbols-math.md#e21-08).*

With hop $D_{\mathrm{hop}}=80\ \mathrm{ms}$, window $D_{\mathrm{win}}=320\ \mathrm{ms}$, single-stream time `65 ms`, lookahead $L_{\mathrm{la}}=2$ frames, and $T(C)=65(1+0.08(C-1))$, compute real $\mathrm{RTF}_{\mathrm{hop}}$, algorithmic latency, and fake $\mathrm{RTF}_{\mathrm{win}}$ at $C=1$ and $C=6$ via Eq. `(15-1)`, comparing with zero-lookahead 4.4 ms `T-Mimi`.

<details><summary>Final Answer</summary>

At $C=1$: $\mathrm{RTF}_{\mathrm{hop}} = \mathbf{0.8125}$, $L_{\mathrm{algo}} = \mathbf{240.0\ \mathrm{ms}}$ (non-causal). At $C=6$: $T(6)=91.0\ \mathrm{ms}$, real $\mathrm{RTF}_{\mathrm{hop}} = \mathbf{1.1375} > 1$ (backlogs), fake $\mathrm{RTF}_{\mathrm{win}} = \mathbf{0.2844}$ (4× under-reported). Strictly causal `T-Mimi` hits **`0.055`**.

</details>

<a id="e15-11"></a>

#### E15-11 `[Core · Hand Calc + Lab]`: License Policy Boundary Sweeps — Edge, Revenue Caps & Strict OSI

Audit four policy flips: (1) commercial offline edge `TEN-VAD` vs. `silero-vad`; (2) `LTX-2` (including 2026-08 `LTX-2.5`, same `<10M USD` consolidated revenue cap) at `3M USD` vs. `25M USD`; (3) strict OSI `Gemma 3n` vs. `Gemma 4`; (4) `livekit-turn-detector` back inside LiveKit Agents.

<details><summary>Final Answer</summary>

(1) Edge `TEN-VAD` **`BLOCK`**, `silero-vad` **`PASS`**; (2) `LTX-2` (and `LTX-2.5`) **`WARN`** at `3M USD`, flipping to **`BLOCK`** at `25M USD`; (3) strict OSI **`BLOCK`** on `Gemma 3n` (AUP), **`PASS`** on `Gemma 4` audio subset; (4) `livekit-turn-detector` relaxes to **`WARN`** inside LiveKit.

</details>

<a id="e15-13"></a>

#### E15-13 `[Core · Hand Calc + Lab]`: Hard-Constraint Pareto Selection — Commercial TTS (S3) & Private Meeting ASR (S4)

Apply Eq. `(15-10)` to distinguish gate eliminations, `pending` quarantines, dominated options, and Pareto frontier $\mathcal{P}^*$:

- **Scenario S3** (commercial, EN $\le 2.20\%$, ZH $\le 1.30\%$; optimize EN $\downarrow$, ZH $\downarrow$, TTFA $\downarrow$): (1) `Qwen3-TTS-12Hz-1.7B` (comm, 1.24%, 0.77%, 101 ms); (2) `CosyVoice-3-RL` (comm, 1.45%, 0.71%, 150 ms); (3) `48 kHz continuous flow-matching candidate` (`VoxCPM2-48kHz` in script; comm, 1.84%, 0.97%, 180 ms); (4) `F5-TTS-Emilia` (NC, 1.83%, 1.56%, 320 ms); (5) `Voxtral-4B-TTS` (NC, 1.60%, 1.10%, 140 ms); (6) `CosyVoice-2` (comm, 2.57%, 1.45%, 150 ms).
- **Scenario S4** (commercial, on-prem, 8-set WER $\le 7.50\%$; optimize WER $\downarrow$, RTFx $\uparrow$): (1) `Qwen3-ASR-1.7B+Pyannote-MIT` (comm/local, 8-set WER & RTFx pending); (2) `Canary-Qwen-2.5B+Pyannote-MIT` (comm/local, 5.63%, 418.28×); (3) `Parakeet-TDT-0.6B-v2+Pyannote-MIT` (comm/local, 6.05%, 3386.02×); (4) `Whisper-large-v3+Pyannote-MIT` (comm/local, 7.44%, 145.51×); (5) `Parakeet-v2+Sortformer-NC` (NC/local, 6.05%, 2800×); (6) `GPT-4o-Transcribe-Cloud` (comm/cloud, 5.80%, 500×).

<details><summary>Final Answer</summary>

- **S3**: Gate drops **`3`** (`F5-TTS-Emilia`, `Voxtral-4B-TTS`, `CosyVoice-2`); #3 is dominated in all 3 dimensions, leaving **`Qwen3-TTS-12Hz-1.7B` and `CosyVoice-3-RL`** on $\mathcal{P}^*$ (#3 enters only if 48 kHz is added as a 4th dimension).
- **S4**: Gate drops **`2`** (cloud & NC); `Qwen3-ASR` moves to `pending`; `Whisper-large-v3` is dominated, leaving **`Canary-Qwen-2.5B` (lowest WER `5.63%`) and `Parakeet-TDT-0.6B v2`**.

</details>

<a id="e15-14"></a>

#### E15-14 `[★ Advanced · Zero-GPU Lab]`: Bradley–Terry MLE & 200-Resample Bootstrap 95% CIs

Run `E15-14` (seed `2026`, 6 models, 600 matches, true $\boldsymbol{\beta}=[1.10, 0.42, 0.35, -0.15, -0.62, -1.10]$) via Eq. `(15-11)`–`(15-15)` to check Newton gradient infinity norm, Elo scores, 200-bootstrap 95% CI widths, and #1/#2 vs. #2/#3 separation.

<details><summary>Final Answer</summary>

Gradient infinity norm **`1.18e-14`**; Elos **`[1177.3, 1051.6, 1068.0, 980.9, 891.8, 830.4]`**; 95% CI widths `[91.0, 84.8, 84.8, 92.8, 88.9, 89.2]`. #1 vs. #2 (`109.3` gap) separate cleanly, whereas #2 vs. #3 (`16.4` gap) overlap—judge exact pair significance via the paired-difference 95% CI.

</details>

<a id="e15-15"></a>

#### E15-15 `[★ Advanced · Zero-GPU Lab]`: Proxy Calibration Curves & Near-Human Ceiling Rank Inversion

Run `E15-15` across 8 systems (simulated MOS `2.45–4.65`) and their Top-4 subset (`4.06–4.65`) to compare Spearman $\rho_S$, Kendall $\tau_a$, and UTMOS linear calibration RMSE for UTMOS vs. TTSDS2.

<details><summary>Final Answer</summary>

All 8 systems: UTMOS $\rho_S = \mathbf{0.7619}$ (RMSE `0.2324`), `TTSDS2` $\rho_S = \mathbf{0.9762}$. Top-4 zone: oversmoothed synthesis scores `4.38` above human `4.18`, inverting UTMOS to $\rho_S = \mathbf{-1.0}$ and $\tau_a = \mathbf{-1.0}$ (RMSE **`0.3051`**), while `TTSDS2` holds $\rho_S = \mathbf{+1.0}$.

</details>

<a id="e15-16"></a>

#### E15-16 `[★ Advanced · Hand Calc + Lab]`: Bias-Reduced $\mathrm{FAD}_\infty$ Extrapolation & Rank-Deficient PSD Clipping

In 12D Gaussians with reference $\mathcal{N}(\mathbf{0}, \mathbf{I}_{12})$ and generated distribution shifted by $\Delta\mu=0.5$, $\sigma_g=1.25$ on the first 4 dimensions, hand-compute true FAD via Eq. `(15-16)`–`(15-17)`, then run `E15-16` comparing $n=40$, $n=800$, $1/n$-extrapolated $\mathrm{FAD}_\infty$, and rank-deficient $n=8<12$.

<details><summary>Final Answer</summary>

Analytic truth $\mathrm{FAD}_{\mathrm{true}} = 4 \times (0.5^2 + (1-1.25)^2) = \mathbf{1.2500}$; naive $n=40$ inflates to **`3.9252`** (`+2.6752` bias), $n=800$ sits at `1.4647`; linear extrapolation ($R^2=\mathbf{0.9975}$) recovers $\mathrm{FAD}_\infty = \mathbf{1.3058}$ (`98%` error cut to **`0.0558`**); rank-deficient $n=8$ clips `-8.08e-16` cleanly to **`12.1162`**.

</details>

</details>

---

## Primary Sources & Further Reading

> Below are 18 core foundational reference groups for this chapter; the complete 88-corpus/benchmark catalog, 268-repo lockfile, and `L01–L29` license ledger are archived in [`ecosystem.html`](../site_en/ecosystem.html), [**`HB-06`**](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md), and [`2026-12.json`](../reports/snapshots/2026-12.json).

1. Srivastav, V. et al. (2025). *Open ASR Leaderboard*. [arXiv:2510.06961](https://arxiv.org/abs/2510.06961).
2. Shi, X. et al. (2026). *Qwen3-ASR*. [arXiv:2601.21337](https://arxiv.org/abs/2601.21337); Kingsbury, B. et al. (2026). *IBM Granite 5.0 TurboCTC*. [arXiv:2609.20104](https://arxiv.org/abs/2609.20104); Xu, K.-T. et al. (2026). *FireRedASR2S*. [arXiv:2603.10420](https://arxiv.org/abs/2603.10420).
3. Anastassiou, P. et al. (2024). *Seed-TTS*. [arXiv:2406.02430](https://arxiv.org/abs/2406.02430); Du, Z. et al. (2025). *CosyVoice 3 (CV3-Eval)*. [arXiv:2505.17589](https://arxiv.org/abs/2505.17589); Hu, H. et al. (2026). *Qwen3-TTS*. [arXiv:2601.15621](https://arxiv.org/abs/2601.15621).
4. Minixhofer, C. et al. (2025). *TTSDS2*. [arXiv:2506.19441](https://arxiv.org/abs/2506.19441); Manku, R. R. et al. (2025). *EmergentTTS-Eval*. [arXiv:2505.23009](https://arxiv.org/abs/2505.23009); Tjandra, A. et al. (2025). *Meta Audiobox Aesthetics*. [arXiv:2502.05139](https://arxiv.org/abs/2502.05139).
5. Défossez, A. et al. (2024). *Moshi & Mimi*. [arXiv:2410.00037](https://arxiv.org/abs/2410.00037); Gong, Y. et al. (2026). *MOSS-Audio-Tokenizer*. [arXiv:2602.10934](https://arxiv.org/abs/2602.10934); Wu, H. et al. (Meta, 2026). *T-Mimi*. [arXiv:2601.20094](https://arxiv.org/abs/2601.20094).
6. He, H. et al. (2024/2025). *Emilia & Emilia-YODAS*. [arXiv:2407.05361](https://arxiv.org/abs/2407.05361), [arXiv:2501.15907](https://arxiv.org/abs/2501.15907).
7. Sakshi, S. et al. (2024). *MMAU*. [arXiv:2410.19168](https://arxiv.org/abs/2410.19168); Kumar, S. et al. (2025). *MMAU-Pro*. [arXiv:2508.13992](https://arxiv.org/abs/2508.13992); Ma, Z. et al. (2025). *MMAR*. [arXiv:2505.13032](https://arxiv.org/abs/2505.13032).
8. Yan, R. et al. (2025). *URO-Bench* (EMNLP 2025 Findings). [arXiv:2502.17810](https://arxiv.org/abs/2502.17810); Zhao, F. et al. (2026). *HalluAudio*. [arXiv:2604.19300](https://arxiv.org/abs/2604.19300).
9. Lin, G.-T. et al. (2025/2026). *Full-Duplex-Bench v1–v3*. [arXiv:2503.04721](https://arxiv.org/abs/2503.04721), [arXiv:2510.07838](https://arxiv.org/abs/2510.07838), [arXiv:2604.04847](https://arxiv.org/abs/2604.04847).
10. Jain, D. et al. (2025). *VoiceAgentBench*. [arXiv:2510.07978](https://arxiv.org/abs/2510.07978); Ray, S. et al. (2026). *$\tau$-Voice*. [arXiv:2603.13686](https://arxiv.org/abs/2603.13686); Cekura Bench (`arXiv:2612.12131`).
11. Ye, J. et al. (2026). *VoiceGiraffe*. [arXiv:2605.27976](https://arxiv.org/abs/2605.27976); Gosai, A. et al. (2025). *Audio MultiChallenge*. [arXiv:2512.14865](https://arxiv.org/abs/2512.14865).
12. Li, C. et al. (2026). *URGENT 2026*. [arXiv:2601.13531](https://arxiv.org/abs/2601.13531); Wang, X. et al. (2026). *ASVspoof 5*. [arXiv:2601.03944](https://arxiv.org/abs/2601.03944); Plachouras, C. et al. (2026). *BEANS-Next*. [arXiv:2610.10663](https://arxiv.org/abs/2610.10663).
13. Kilgour, K. et al. (2019). *Fréchet Audio Distance*. [arXiv:1812.08466](https://arxiv.org/abs/1812.08466); Gui, A. et al. (2024). *`fadtk`*. [arXiv:2311.01616](https://arxiv.org/abs/2311.01616).
14. Manakul, P. et al. (2025). *AudioJudge*. [arXiv:2507.12705](https://arxiv.org/abs/2507.12705); Xiong, J. et al. (2026). *DEAF*. [arXiv:2603.18048](https://arxiv.org/abs/2603.18048); Jeon, J. et al. (2026). *ParaPairAudioBench*. [arXiv:2606.24648](https://arxiv.org/abs/2606.24648); VoiceJudge (`arXiv:2612.18832`); S2ST-VoiceEval (`arXiv:2612.14337`).
15. Geng, M. et al. (2026). *Qwen2-Audio Quantization Case Study*. [arXiv:2609.26823](https://arxiv.org/abs/2609.26823); Osakuade, O. & King, S. (2026). *Lexical Tone is Hard to Quantize*. [arXiv:2604.07467](https://arxiv.org/abs/2604.07467).
16. Medennikov, I. et al. (2025). *Streaming Sortformer*. [arXiv:2507.18446](https://arxiv.org/abs/2507.18446); Bisani, M. & Ney, H. (2004), *Bootstrap Estimates for Confidence Intervals in ASR Performance Evaluation* (ICASSP 2004).
17. ITU-R Recommendation BS.1534-3 (2015), *MUSHRA*; ITU-T P.800 / P.808.
18. Late-2026 next-generation benchmark tracker: `SpeechR`, `AcousticBench` (NeurIPS 2026), `XARES-LLM`, `ProactiveAudioBench / ProVoice-Bench`, `SEA-SpeechBench`, and Artificial Analysis Voice Arena / Speech Agent Arena (live ledger in [`ecosystem.html`](../site_en/ecosystem.html)).
