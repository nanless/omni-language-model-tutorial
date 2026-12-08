# Chapter 13: Datasets, Quantitative Benchmarks, Evaluation Red Lines, and System Selection Acceptance

🌐 [简体中文](../chapters/13_evaluation-benchmarks-selection.md) ｜ **English**

> **Prerequisites & Dual-Track Reading Guide**: This chapter belongs to **Gate 1A + 2b**. Readers should know Chapter 0's basic probability, linear algebra, and information theory, plus Chapters 3–12's core pipelines (including [Chapter 10a](10a_data-engineering-and-multimodal-pretraining.md) on data engineering and multimodal pretraining). Across the book's **25 chapters + 8 handbooks**, this chapter serves as the **authoritative reference** for evaluation contamination auditing, seven apples-to-apples SOTA matrices, evaluation red lines, 247-repo four-layer license auditing, and Pareto production acceptance. Under our dual-track design, **§13.1–§13.6** form the required engineering core; on a first read you may skip [★★ Advanced] **§13.7** (Bradley-Terry MLE confidence intervals, proxy calibration curves, and non-PSD FAD computation). All pure-NumPy, zero-GPU verification code resides in [`chapter13_experiments.py`](../codes/chapters/ch13/chapter13_experiments.py), and the timestamp-isolated December 2026 seven-matrix benchmark and pricing snapshot is archived in [`2026-12.json`](../reports/snapshots/2026-12.json).

Across the previous thirteen chapters (including Chapter 10a on data engineering), we unpacked acoustic front-ends, neural codecs, omni backbones, speech recognition and synthesis, general audio reasoning, full-duplex dialogue, multimodal pretraining and reinforcement learning, and streaming deployment. When an engineering team prepares to ship a speech or omni system to production, the hardest question is rarely "can we run a demo?"

Instead, three harsher realities take over: how to audit evaluation contamination and split leakage, how to separate genuine leaderboard gains from protocol artifacts, and how to make defensible selection decisions under four hard constraints—latency, cost, accuracy, and legal compliance.

In speech and audio AI, distorted evaluation is worse than no evaluation at all. A word error rate table that omits text-normalization rules can erase several percentage points of real formatting errors overnight. An absolute Mean Opinion Score (MOS) stitched across different listening panels may reflect nothing more than listener anchor drift, while a zero-shot TTS checkpoint under a permissive code license may legally block commercial launch due to inherited training-data clauses.

This chapter follows a seven-step arc: **data contamination audit → evaluation red lines → metric mathematics → seven apples-to-apples matrices → four-layer licensing → Pareto selection → statistical depth**. By the end, you will be able to audit December 2026 speech and omni leaderboards critically and apply a reproducible, falsifiable acceptance framework to choose compliant, Pareto-optimal stacks.

---

<a name="sec-13-1"></a>

## 13.1 Evaluation Dataset Contamination Audit, Split-Leakage Defense, and Dual-Track Listening

<a name="sec-13-1-1"></a>

### 13.1.1 Evaluation Dataset Contamination, Split Leakage, and Provenance Audit

Between 2024 and late 2026, speech and omni pipelines shifted toward million-hour web audio, separated dual-channel full-duplex dialogues, and multi-hop acoustic reasoning corpora. Industrial curation funnels, acoustic deduplication, and four-modality pretraining schedules now reside in [**Chapter 10a**](10a_data-engineering-and-multimodal-pretraining.md), while the exhaustive single-entity **88-corpus catalog** lives in Layer-2 Research Handbook [**`HB-06 §1A`**](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md).

Rather than repeating a raw training-corpus dump, this section focuses on the **five contamination and provenance failure modes** that routinely invalidate audio evaluations:

| Audit Axis | Contamination / Drift Mechanism | Affected Corpora & Benchmarks | Mandatory Mitigation & Audit Gate |
|---|---|---|---|
| **1. TTS-Revoiced Text Contamination** | Revoicing MMLU, TriviaQA, BBH, or AlpacaEval text via TTS lets LLM backbones inflate "audio scores" via text-pretraining memorization | `VoiceBench`, `OpenAudioBench`, `Big-Bench Audio`, `VoxEval` | Always run text-only vs. native-audio ablations to measure true acoustic gain beyond text recall |
| **2. Train-Test Public Overlap** | Standard test sets sit inside massive web/aggregator corpora, silently leaking into Open ASR or cloning benchmarks without deduplication | `LibriSpeech`, `VoxPopuli`, `GigaSpeech`, `AMI` overlapping `YODAS v3` (`2609.29448`, 1.1M+ h / 48 kHz CC-BY-3.0), `Granary` (`2505.13404`), and `Common Voice` (`1912.06670`, v25.0: 290→300+ langs CC0) | Run [Chapter 10a](10a_data-engineering-and-multimodal-pretraining.md)'s discrete-token MinHash and acoustic-fingerprint collision checks before pretraining |
| **3. External Link Rot & Split Drift** | YouTube-linked datasets decay by 15%–25%+ over time, shifting effective test sets across publication years | `AudioSet`, `AudioCaps` (~46k surviving), `VGGSound`, `WorldSense`, `VoxConverse` | Log exact surviving clip count $N$ and re-run baselines on the identical frozen local snapshot |
| **4. Composite Split & NC Taint** | Mixing permissive and non-commercial or ShareAlike splits under one repo triggers silent weight-inheritance taint upon bulk loading | `Emilia-YODAS` (`2501.15907`, CC-BY-4.0) vs. original `Emilia` (`2407.05361`) / `Emilia2` (`2611.13614`, 229k h, CC-BY-NC); `The People's Speech` (`2111.09344`, CC-BY + CC-BY-SA); `WavCaps` (`2303.17395`, BBC SFX NC); `LibriMix` noisy WHAM! NC; `AudioSkills-XL` (OneWay NC); `SynParaSpeech` (`2509.14946`) vs. `NonSpeech7k` | Compile per-split license allowlists before tokenization; isolate commercial-clean splits (`Emilia-YODAS`, `DuplexChat` `2607.04941` 415k h CC-BY-4.0) from gated/NC corpora (`Seamless Interaction` `2506.22554`, `CANDOR`, `Fisher`) |
| **5. Register & Demographic Blindness** | Clean studio read English hides noise, overlap, accents, dysarthric speech, and cross-species covariate shifts | `LibriSpeech test-clean`, `LJSpeech` vs. `SAP` (415 h / 524 speakers / 5 etiologies), `URGENT24`, `HumDial-FDBench`, `BirdSet` | Pair clean sanity baselines with noisy, accented, spontaneous, and domain-shift tracks; retire saturated test splits |

Apply this five-axis audit before comparing any benchmark numbers: verify [Chapter 10a](10a_data-engineering-and-multimodal-pretraining.md)'s acoustic-fingerprint deduplication upstream, and check exact per-split licenses in [`HB-06 §1A`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md).

<a name="sec-13-1-2"></a>

### 13.1.2 Dual-Track Listening Strategy: 102 Shipped Synthetic WAVs and 16 Planned Real Short-Speech Anchors

Our zero-GPU code repository is designed for offline local reproducibility. Across the book, the repository ships **102 deterministic pure-NumPy synthetic WAVs** alongside a specification for **16 planned real short-speech human anchors**, with licensing and verification provenance governed by [`THIRD_PARTY_EN.md`](../codes/chapters/ch00/THIRD_PARTY_EN.md).

The synthetic audio track excels at **bit-exact determinism and mechanistic isolation**. Across the book's experimental chapters, precisely controlled harmonics, formants, phase truncation, quantization noise, and echo delays let your ears directly hear the physical causes of aliasing, fricative loss, chunk boundary clicks, and barge-in collisions. Clips within each comparison group share one explicit export gain so per-file peak normalization never masks loudness or distortion gaps.

Pure mathematical waveforms, however, cannot capture human vocal-tract micro-jitter, natural breathing pauses, regional accents, or complex Mandarin-English code-switched coarticulation. We therefore pair them with a **16-clip planned real short-speech anchor specification**: each 2–4 s anchor is clipped strictly from redistributable **CC0 or CC-BY-4.0** corpora covering diverse voices, high-frequency fricatives (`/s/`, `/sh/`), Mandarin tonal sandhi, code-switching, natural laughter/sighs, and light real ambient noise.

Governance of these 16 real anchors follows three transparency rules. First, never fabricate or hotlink dead third-party URLs. Second, register every clip's public source file, exact start/end timestamps, checksum, and full author attribution in [`THIRD_PARTY_EN.md`](../codes/chapters/ch00/THIRD_PARTY_EN.md) under its original license without relicensing. Third, blind-test real anchors alongside synthetic probes before release so models neither break signal physics nor sound metallic or flat on genuine human voices.

---

<a name="sec-13-2"></a>

## 13.2 Four Audio Evaluation Red Lines and the Eight-Element Performance Reporting Protocol

<a name="sec-13-2-1"></a>

### 13.2.1 The Eight-Element Apples-to-Apples Reporting Protocol

Why is it often meaningless to drop two papers claiming "2.4% WER on LibriSpeech" or "72% on MMAU" into the same table? Because missing context hides incompatible protocols. To squeeze out apples-to-oranges inflation, every quantitative claim in this book, in technical reports, or in launch reviews must disclose **eight required elements**:

1. **Dataset & Exact Split**: State corpus version and partition—e.g., LibriSpeech `test-clean` (2,620 utterances); original MMAU `test-mini` and revised `v05.15.25` must never be mixed.
2. **Acoustic & Task Condition**: Specify zero-shot vs. fine-tuned, clean close-talk vs. far-field reverberant, audio-only vs. audiovisual, and direct decoding vs. chain-of-thought (`+Think`).
3. **Algorithmic & Causal Setup**: Record exact checkpoint, parameter count, quantizer depth $Q$, codebook size $V$, frame rate (Hz), bitrate (kbps), and lookahead frames.
4. **Exact Metric Definition & Polarity**: Distinguish `PESQ-WB` vs. `PESQ-NB`, `SIM-o` vs. `SIM-r`, text normalizer version, and direction ($\uparrow$ higher-is-better vs. $\downarrow$ lower-is-better).
5. **Matched Baseline**: Include human/ground-truth ceilings, random floors, or classic baselines re-run under the identical script (e.g., Whisper-large-v3 or a cascade baseline).
6. **Aggregation & Confidence**: Specify micro vs. macro averaging, sample size $N$, random seed, or 95% confidence intervals (CI) so single-run noise is not mistaken for real gain.
7. **Hardware & Latency Context**: State inference hardware (GPU SKU or mobile SoC), concurrency $C$, Time-to-First-Audio (TTFA), and real-time factor (RTF / RTFx).
8. **Primary Source**: Cite exact arXiv ID and table number, official model card, or timestamped leaderboard snapshot.

<a name="sec-13-2-2"></a>

### 13.2.2 Four Non-Negotiable Audio Evaluation Red Lines

Built atop the eight-element protocol, acoustic physics and human psychoacoustics enforce four non-negotiable evaluation red lines.

![Figure 128: Conceptual Overview of the Four Audio Evaluation Red Lines and Eight-Element Apples-to-Apples Reporting Protocol](../figures_en/fig128_concept_four_eval_redlines.png)

Read **Figure 128** as four serial release gates before launch: if any single gate fails, production listening quality or conversational experience can collapse no matter how high other leaderboard numbers look.

**Red Line 1: Never compare absolute MOS across different listening panels**. Under ITU-T P.800 / P.808 Absolute Category Rating (ACR, 1–5), human raters do not apply a fixed ruler; they exhibit strong **context-relative anchoring (Range-Equalizing Bias)**. Placing the exact same TTS model among weak baselines pushes raters near 4.0, whereas placing the identical audio inside a near-human panel depresses it toward 3.0.

In experiment `E13-05`, placing a system with true quality 3.6 into a weak-anchor panel versus a strong-anchor panel (30 raters each) yields absolute MOS scores of **`3.818`** and **`2.989`**—a **`+0.830`-point phantom gap** caused purely by panel composition. By contrast, within-panel side-by-side Comparative MOS (CMOS, $-3$ to $+3$) or **MUSHRA** (ITU-R BS.1534, 0–100 continuous scale with hidden reference and low-pass anchors that auto-screen unreliable raters) tightens paired 95% CI half-width to **`0.091`** and faithfully recovers true ordering.

**Red Line 2: Proxy metrics and Audio-LLM judges are not human blind listening**. Reference-free neural MOS predictors (UTMOS), distribution distances (VGGish-FAD), speaker similarity scores, and multimodal LLM judges each harbor systematic blind zones:

- **UTMOS ceiling compression**: Once TTS approaches human quality (MOS $> 4.1$), UTMOS rewards overly smooth, flat prosody while penalizing natural human recordings with breathiness, laughter, or vivid pitch contours (`E13-15` shows UTMOS rank correlation inverting to `-1.0` among the top 4 systems).
- **VGGish-FAD high-frequency deafness & small-sample positive bias**: Legacy FAD uses a 16 kHz mono VGGish encoder completely blind above 8 kHz (missing sibilants and cymbal air), and suffers steep positive bias at small $N$ (switch to `fadtk` CLAP/EnCodec embeddings with $\mathrm{FAD}_\infty$ extrapolation).
- **Never conflate `SIM-o` with `SIM-r`**: Comparing generated speech against a prompt resynthesized through the model's *own* codec (`SIM-r`) counts shared codec artifacts as "speaker similarity," allowing lossy codecs to outscore faithful ones (derived in §13.3.3 and `E13-06`).
- **Audio-LLM judge acoustic blindness & position bias**: Multiple 2025–2026 audits—**DEAF** (`arXiv:2603.18048`), **AudioJudge** (`arXiv:2507.12705`), **ParaPairAudioBench** (`arXiv:2606.24648`, Jeon et al., NAVER Cloud, 5,175 pairwise paralinguistic clips across Style, Rate, Emphasis, Age, and Gender), and **LALM-as-a-Judge** (`arXiv:2602.04796`)—show that when tone or background sound conflicts with the transcript, audio LLM judges let text hijack their verdict (`84.0%` text-hijack rate in `E13-07`). In pairwise A/B judging, first-position bias triggers up to **`52.0%`** flip rates when swapping `(A, B)` to `(B, A)`. Always split semantic, acoustic, and temporal axes, run dual-order swap checks, and calibrate rank correlation against 100–200 human anchors.

**Red Line 3: Strictly separate `streaming`, `strictly causal`, and measured real-time**. Many "streaming" models hide several frames or hundreds of milliseconds of **future lookahead** inside encoders or vocoders, making them chunked-streaming rather than strictly causal (zero lookahead). An even subtler distortion hides in the denominator of Real-Time Factor (RTF).

For a sliding-window streaming model with receptive-field window duration $D_{\mathrm{win}}$, newly advanced hop duration $D_{\mathrm{hop}}$ (following Appendix A Eq. `(19-5)` and Chapter 12 to avoid colliding with entropy $H$ or waiting time $W$), and single-pass compute time $T_{\mathrm{compute}}$, true real-time factor must normalize by the **hop duration** $D_{\mathrm{hop}}$:

$$
\mathrm{RTF}_{\mathrm{hop}} = \frac{T_{\mathrm{compute}}}{D_{\mathrm{hop}}}, \qquad
\mathrm{RTFx}_{\mathrm{hop}} = \frac{1}{\mathrm{RTF}_{\mathrm{hop}}}
\tag{13-1}
$$

Dividing instead by window duration $D_{\mathrm{win}}$ fabricates a deflated $\mathrm{RTF}_{\mathrm{win}} = T_{\mathrm{compute}} / D_{\mathrm{win}}$ that understates load by a factor of $D_{\mathrm{win}} / D_{\mathrm{hop}}$. In experiment `E13-09`, a non-causal model with $D_{\mathrm{hop}} = 80\ \mathrm{ms}$, $D_{\mathrm{win}} = 320\ \mathrm{ms}$, and 2-frame lookahead ($240\ \mathrm{ms}$ algorithmic latency) slows to $91.0\ \mathrm{ms}$ effective compute at 6 concurrent streams.

Its true $\mathrm{RTF}_{\mathrm{hop}} = \mathbf{1.1375} > 1$ guarantees playback stalls, yet window-normalized $\mathrm{RTF}_{\mathrm{win}} = 0.2844$ displays a deceptive false pass. By contrast, Meta **T-Mimi** (`arXiv:2601.20094`) decodes a strictly causal 80 ms block on a mobile CPU in 4.4 ms, delivering a genuine $\mathrm{RTF}_{\mathrm{hop}} = \mathbf{0.055}$.

**Red Line 4: Mandatory artifact-probe release gate**. For speech enhancement, quantization, or ultra-low-bitrate codecs, watching WER or translation scores alone misses severe perceptual damage (see Chapter 12 §12.3.2 & §12.3.4). Geng et al. (`arXiv:2609.26823`) showed 6-bit mixed-precision PTQ on Qwen2-Audio *raised* FLEURS translation by `+2.36 chrF` while significantly degrading RAVDESS speaker-independent emotion accuracy by **`-3.91 pp`** ($p = 0.0148$), worsening to **`~ -10 pp`** at 4-bit.

The same cliff strikes codecs and tonal languages. Meta T-Mimi (`arXiv:2601.20094`) showed full 4-bit quantization plunges PESQ from `3.21` to `2.32` unless the final two layers and linear head stay FP32 (`3.16`); Osakuade & King (`arXiv:2604.07467`) proved discrete k-means units systematically strip lexical tones in Mandarin and Yoruba. Every front-end denoising, compression, or quantization change must therefore clear **paralinguistic emotion, tonal pitch-contour, and 4–8 kHz fricative** artifact probes before release.

---

<a name="sec-13-3"></a>

## 13.3 Mathematical Kernels of Objective Metrics, WER Normalization Traps, and Similarity Distortion

<a name="sec-13-3-1"></a>

### 13.3.1 Five-Step Derivation: Minimum Edit Distance WER / CER / MER and Multi-Speaker cpWER

**Step 1: Information-Theoretic & Alignment Intuition**. Measuring transcript fidelity cannot rely on fixed-index comparison: dropping one word at the start would shift every subsequent word into an error. Minimum edit distance (Levenshtein distance) finds the shortest dynamic-programming edit path, decomposing all discrepancies into substitutions, deletions, and insertions normalized by reference length.

**Step 2: Minimal Hand-Worked Toy Example** (matching `E13-01`). Take an 8-word reference and an 8-word hypothesis:

- Reference $R$: `["we", "test", "clean", "speech", "models", "on", "real", "data"]` ($N = 8$);
- Hypothesis $H$: `["we", "build", "clean", "speech", "on", "real", "audio", "data"]` ($M = 8$).

Aligning segments shows 6 exact matches (`"we"`, `"clean"`, `"speech"`, `"on"`, `"real"`, `"data"`, so $N_C = 6$), 1 substitution (`"test"` $\to$ `"build"`, $N_S = 1$), 1 deletion (`"models"`, $N_D = 1$), and 1 insertion (`"audio"`, $N_I = 1$). Since at least two matched words separate every error, this optimal path is strictly unique with $1 + 1 + 1 = 3$ edits:

$$
\mathrm{WER} = \frac{N_S + N_D + N_I}{N} = \frac{1 + 1 + 1}{8} = 0.3750 \quad (37.50\%)
\tag{13-2}
$$

**Step 3: Zero-Skip Derivation & Multi-Speaker Extension**. Following global notation `N6` (using $N_D$ for deletions so it never collides with Chapter 3's discriminator $\mathcal{D}_\phi$), let $R = (r_1, \dots, r_N)$ and $H = (h_1, \dots, h_M)$. Define prefix edit cost $D(i, j)$ as the minimum edits turning $R_{1:i}$ into $H_{1:j}$, initialized by $D(i, 0) = i$ and $D(0, j) = j$, with recurrence for $1 \le i \le N,\ 1 \le j \le M$:

$$
D(i, j) = \min\!\Big\{
D(i-1, j-1) + \mathbb{I}[r_i \neq h_j],\;
D(i-1, j) + 1,\;
D(i, j-1) + 1
\Big\}
\tag{13-3}
$$

Backtracking from $(N, M)$ to $(0, 0)$ along minimizing transitions tallies diagonal matches $N_C$, diagonal substitutions $N_S$, vertical deletions $N_D$, and horizontal insertions $N_I$. Because every reference token is matched, substituted, or deleted—and every hypothesis token is matched, substituted, or inserted—two conservation laws always hold:

$$
N_C + N_S + N_D = N, \qquad
N_C + N_S + N_I = M, \qquad
\mathrm{WER} = \frac{N_S + N_D + N_I}{N_C + N_S + N_D}
\tag{13-4}
$$

Switching token granularity to individual characters yields **Character Error Rate (CER)**, mandatory for non-space-delimited scripts such as Chinese, Japanese, and Thai. For instance, in `E13-01`, comparing a 7-character Mandarin reference (*jintian tianqi feichang hao*, "the weather today is very good") against a hypothesis with one deleted character (*tian*) and one inserted character (*de*) yields an exact $\mathrm{CER} = 2/7 = 0.2857$.

For Mandarin-English code-switched speech, **Mixed Error Rate (MER)** splits CJK characters individually while keeping alphanumeric English words intact. This prevents one 7-letter English substitution from being inflated into 6 character penalties under CER, and stops unspaced Chinese clauses from fusing into one giant token under whitespace WER.

In multi-speaker meetings, clustered speaker IDs (`spk_0`, `spk_1`) lack fixed mapping to true identities (`spk_A`, `spk_B`), so naive per-channel WER breaks under label swaps. Standard **MeetEval** defines **concatenated minimum-permutation WER (cpWER)**: concatenate each speaker's utterances chronologically into $R_s$ and $H_s$ (padding missing tracks with empty strings), then minimize over all $K!$ bijections $\pi \in \mathfrak{S}_K$:

$$
\mathrm{cpWER} = \frac{\min_{\pi \in \mathfrak{S}_K} \sum_{s=1}^{K} \mathrm{Edit}\!\left(R_s,\, H_{\pi(s)}\right)}{\sum_{s=1}^{K} |R_s|}
\tag{13-5}
$$

**Step 4: Degenerate Limit & Numerical Checks**. First, when an ASR model loops during silence or noise (e.g., 2-word reference `"hello world"` followed by four hallucinated repeats of `"thank you"`, $N_I = 8, N = 2$), $\mathrm{WER} = 4.00$ (**400%**, verified in `E13-01`). Because WER is unbounded above, a single hallucination loop can skew corpus-wide micro-average WER.

Second, in `E13-04`'s 3-speaker, 25-word meeting with two swapped speaker labels and 1 real substitution, naive unpermuted WER explodes to **`72.00%`**, whereas Eq. `(13-5)` recovers the exact **`4.00%`** `cpWER` ($1/25$).

**Step 5: Engineering Failure Boundary**. Reporting corpus micro-average WER alone conceals both silence-loop insertion spikes and asymmetric text normalization; production audits should fix WER/CER/MER by script, require `cpWER` for multi-speaker transcripts, and disclose $N_S / N_D / N_I$ alongside per-utterance medians.

<a name="sec-13-3-2"></a>

### 13.3.2 Five Empirical Traps of the Whisper Text Normalizer

Hugging Face's Open ASR Leaderboard runs OpenAI's Whisper English text normalizer before scoring WER, unifying casing, punctuation, US/UK spelling, and spoken numbers. While helpful for removing surface formatting noise, it routinely creates **five engineering traps**:

1. **Inverse Text Normalization (ITN) hides numeric/currency bugs**: Rewriting `"$500"` as `"500 dollars"` or `"twenty twenty six"` as `"2026"` trims several WER points across formats, yet in finance, medical dosing, or phone numbers, ITN formatting bugs are precisely the failures users notice most.
2. **Blindness to punctuation, hyphens, and contractions**: Stripping commas, periods, hyphens, and expanding contractions (`don't` $\to$ `do not`, `thirty-five` $\to$ `35`) makes readability, sentence segmentation, and downstream LLM chunking quality invisible in normalized WER.
3. **Code-switching & full-width punctuation breakage**: Applying English whitespace splitting and ASCII punctuation regexes to Mandarin-English code-switched sentences collapses unspaced Chinese clauses into one token or misses full-width Chinese punctuation (such as `U+FF0C` and `U+3002`), creating widespread false errors.
4. **Asymmetric one-sided normalization mismatch**: Normalizing hypotheses without applying the identical normalizer to references (or running mismatched normalizer versions) injects tens of percentage points of spurious error onto semantically identical transcripts.
5. **Silence-loop insertions dominating micro-average WER**: Encoder-decoder models like Whisper occasionally emit repeated thank-you loops over long silence; a single long insertion distorts corpus micro-WER, so always inspect medians alongside $N_S / N_D / N_I$ breakdowns.

![Figure 65: Empirical Measurement of the Five Whisper Text Normalizer Traps and Code-Switched MER Bias](../figures_en/fig65_ch13_wer_normalizer_bias.png)

Compare **Figure 65** with exact outputs from `E13-02` and `E13-03`. Across 5 English sentences containing currency, years, contractions, UK/US spelling, and 1 true proper-noun error (`Boston` $\to$ `Austin`), raw unnormalized micro-WER hits **`62.50%`**, basic lowercasing/punctuation removal drops to `44.12%`, bilateral Whisper normalization isolates the lone true error at **`3.03%`**, and asymmetric mismatch explodes to **`71.88%`**.

In code-switching experiment `E13-03`, a semantically identical sentence registers **`40.00%`** fake error under unsafe English regexes and `9.09%` under punctuated CER, while `MER` accurately reports **`0.00%`**. Substituting one English word (`"Whisper"` $\to$ `"WavLM"`) inflates CER to **`50.00%`** (6/12 chars) whereas `MER` objectively measures **`16.67%`** (1/6 tokens). Always normalize **both sides identically** and report raw alongside normalized WER/MER.

<a name="sec-13-3-3"></a>

### 13.3.3 Five-Step Derivation: Hyperspherical Coloration Bias and Rank Inversion Between `SIM-o` and `SIM-r`

**Step 1: Geometric Intuition**. Zero-shot voice-cloning evaluations map generated speech and reference prompts onto a unit hypersphere via a speaker-verification encoder (e.g., WavLM-Large TDNN or ECAPA-TDNN), measuring timbre similarity by cosine inner product.

If you first pass the prompt through the model's *own* neural codec before comparing it to generated speech (`SIM-r`), both clips inherit that codec's distinctive spectral "coloration." Even if the codec ruins much of the real voice, shared distortion inflates their cosine similarity.

**Step 2: Minimal Hand-Worked Toy Example** (matching `E13-06`). Consider three mutually orthogonal unit directions on the hypersphere: true speaker identity $\mathbf{u}_s$, target utterance content/prosody $\mathbf{v}_1$, and codec coloration $\mathbf{c}$. Set the raw prompt embedding to $\mathbf{e}_{\mathrm{ref}} = \mathbf{u}_s$, and model resynthesized-prompt and generated-speech embeddings as:

$$
\mathbf{e}_{\mathrm{resyn}} = \frac{\alpha \mathbf{u}_s + \beta_{\mathrm{col}} \mathbf{c}}{\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}}, \qquad
\mathbf{e}_{\mathrm{gen}} = \frac{\gamma \mathbf{u}_s + \eta \mathbf{v}_1 + \beta_{\mathrm{col}} \mathbf{c}}{\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}}
\tag{13-6}
$$

Here $\alpha, \gamma > 0$ weight preserved speaker identity, $\eta > 0$ weights content shift, and $\beta_{\mathrm{col}} \ge 0$ measures codec coloration strength (explicitly subscripted to distinguish it from DPO inverse temperature $\beta_{\mathrm{DPO}}$ and §13.7.1 strength parameters $\beta_i$). Compare high-fidelity Codec A ($\alpha = 0.95, \gamma = 0.78, \eta = 0.60, \beta_{\mathrm{col}} = 0.10$) against heavily colored lossy Codec B ($\alpha = 0.72, \gamma = 0.66, \eta = 0.55, \beta_{\mathrm{col}} = 0.68$).

First compute `SIM-o` against the original prompt: Codec A scores $0.78 / \sqrt{0.78^2 + 0.60^2 + 0.10^2} = 0.78 / 0.9891 \approx \mathbf{0.7886}$, whereas Codec B scores $0.66 / \sqrt{0.66^2 + 0.55^2 + 0.68^2} = 0.66 / 1.0957 \approx \mathbf{0.6024}$. Codec A genuinely leads by over `0.186`.

Now compute `SIM-r` against the resynthesized prompt, introducing numerator cross-term $\alpha\gamma + \beta_{\mathrm{col}}^2$: Codec A edges to $(0.95 \times 0.78 + 0.01) / (0.9552 \times 0.9891) \approx \mathbf{0.7948}$, while lossy Codec B vaults to $(0.72 \times 0.66 + 0.4624) / (0.9904 \times 1.0957) = 0.9376 / 1.0851 \approx \mathbf{0.8641}$. Inferior Codec B falsely beats Codec A by `+0.069`.

**Step 3: Zero-Skip Closed-Form Bias Derivation**. Taking inner products of Eq. `(13-6)` with $\mathbf{e}_{\mathrm{ref}}$ and $\mathbf{e}_{\mathrm{resyn}}$ via orthogonality $\mathbf{u}_s \perp \mathbf{v}_1 \perp \mathbf{c}$ yields exact closed-form `SIM-o`, `SIM-r`, and systematic inflation bias $\Delta_{\mathrm{SIM}}$:

$$
\begin{aligned}
\mathrm{SIM\text{-}o} &= \mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{ref}} = \frac{\gamma}{\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}}, \\
\mathrm{SIM\text{-}r} &= \mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{resyn}} = \frac{\alpha\gamma + \beta_{\mathrm{col}}^2}{\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}\,\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}}, \\
\Delta_{\mathrm{SIM}} &= \mathrm{SIM\text{-}r} - \mathrm{SIM\text{-}o} = \frac{\beta_{\mathrm{col}}^2 - \gamma\!\left(\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2} - \alpha\right)}{\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}\,\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}}
\end{aligned}
\tag{13-7}
$$

**Step 4: Degenerate Limit & Numerical Checks**. First, for a perfectly transparent codec ($\beta_{\mathrm{col}} \to 0$), $\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2} \to \alpha$, so both numerator terms vanish, $\Delta_{\mathrm{SIM}} = 0$, and `SIM-r` collapses exactly to `SIM-o`.

Second, rationalizing $\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2} - \alpha = \frac{\beta_{\mathrm{col}}^2}{\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2} + \alpha}$ rewrites the numerator of Eq. `(13-7)` as $\beta_{\mathrm{col}}^2\left(1 - \frac{\gamma}{\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2} + \alpha}\right)$. Whenever the natural bound $\gamma < \alpha + \sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}$ holds, the bracket is strictly positive—proving that any nonzero coloration ($\beta_{\mathrm{col}} > 0$) systematically inflates `SIM-r` over `SIM-o`.

In `E13-06`'s 64-dim noisy hypersphere simulation (120 utterances), Codec A scores `SIM-o = 0.7867` / `SIM-r = 0.7911`, while colored Codec B scores `SIM-o = 0.6019` / `SIM-r = 0.8609` (theoretical bias `+0.2617`), cleanly reproducing rank inversion. Across papers or models, **adopt only `SIM-o`**; reserve `SIM-r` strictly for acoustic-model ablations holding the codec fixed.

**Step 5: Visual Guide & Failure Boundary**.

![Figure 66: Proxy Metric Ceiling Compression, SIM-o vs. SIM-r Rank Inversion, and Cross-Panel MOS Drift](../figures_en/fig66_ch13_proxy_vs_human_mos.png)

Use **Figure 66**'s three panels as a visual cheat sheet for Red Lines 1 and 2: left shows UTMOS ceiling compression above MOS `4.1` (while distributional TTSDS2 stays monotonic); center shows Codec B overtaking Codec A on `SIM-r` via its $\beta_{\mathrm{col}}^2$ coloration term; right exposes the `+0.83`-point cross-panel MOS shift versus within-panel `CMOS`'s tight confidence interval.

> **Failure Boundary**: Stitching WER or similarity numbers across papers without verifying text-normalization rules and `SIM-o`/`SIM-r` reference sources can manufacture over 5 percentage points of fake WER gaps and invert speaker-similarity rankings outright.

<a name="sec-13-3-4"></a>

### 13.3.4 Full-Stack Objective Evaluation Metric Reference

Beyond edit distance and speaker similarity, late-2026 audio and omni evaluation spans four major objective metric families (see §13.7 and Appendix C §21.3 for full distributional derivations):

| Metric Family | Representative Metrics / Toolkits | Polarity | Core Scope & Valid Boundaries |
|---|---|---|---|
| **Full-Reference Signal** | **SI-SDR** (dB), **PESQ-WB/NB**, **STOI**, **ViSQOL v3**, **MCD**, log-$f_0$ cent RMSE | SI-SDR/PESQ/STOI/ViSQOL $\uparrow$; MCD/$f_0$ $\downarrow$ | Codec reconstruction, speech enhancement, source separation; inapplicable directly to generative TTS (without DTW), and PESQ caps at 16 kHz |
| **Reference-Free Perceptual** | **UTMOS / UTMOSv2** (`2409.09305`), **DNSMOS P.835** (`2110.01763`, SIG/BAK/OVRL), **NISQA** (`2104.09494`), **SCOREQ** (`2410.06675`), **Meta Audiobox-Aesthetics** (CE/CU/PC/PQ, 1–10, `arXiv:2502.05139`) | All $\uparrow$ | Rapid reference-free triage for TTS, SFX, and music; UTMOS saturates and favors flat prosody above `4.2`, so pair with Audiobox-Aesthetics and blind listening |
| **Distributional & Sync** | **`fadtk` $\mathrm{FAD}_\infty$** (CLAP/EnCodec/MERT, `arXiv:2311.01616`), **KLD** (PaSST/PANNs), **CLAP Score**, **TTSDS2** (`arXiv:2506.19441`), **Synchformer DeSync** (`arXiv:2401.16423`) | FAD/KLD/DeSync $\downarrow$; CLAP/TTSDS2 $\uparrow$ | Distributional audio realism, text-audio match, and AV sync error (s); CLAP lacks event-order awareness, so pair with CompA or temporal probes |
| **Full-Duplex & Agent** | **Pause/Backchannel Takeover Rate TOR**, **Stop Latency**, **False Interruption Rate FIR**, **Backchannel JSD**, **Tool Selection TS / Param Filling PF**, **$\mathrm{pass}^k = p^k$** | TOR/latency/FIR/JSD $\downarrow$; TS/PF/$\mathrm{pass}^k$ $\uparrow$ | Real-time dialogue and Voice Agents; always report p50 and p95/p99 tails and track $\mathrm{pass}^k$ for enterprise reliability |

Notice the compounding effect of $\mathrm{pass}^k$ (from $\tau$-Voice, `arXiv:2603.13686`): if single-trial success probability is $p$, succeeding across $k$ consecutive independent trials occurs with probability:

$$
\mathrm{pass}^k = p^k
\tag{13-8}
$$

In `E13-08`, a text agent at `85.0%` per-trial accuracy yields $\mathrm{pass}^4 = \mathbf{52.20\%}$. A late-2026 frontier native voice model (`gemini-4-live` at `79.6%` on Tau Voice v2) reaches $\mathrm{pass}^4 = \mathbf{40.15\%}$ and $\mathrm{pass}^8 = \mathbf{16.12\%}$. Once accents, noise, and mid-turn revisions drag a mid-tier voice agent down to `38.0%`, $\mathrm{pass}^4$ collapses to **`2.09%`**—showing why enterprise voice acceptance can never rely on `pass@1` alone.

---

<a name="sec-13-4"></a>

## 13.4 Seven Strictly Apples-to-Apples Quantitative SOTA Matrices and Benchmark Landscape (2026-12 Snapshot)

Live leaderboards and commercial API prices shift quarterly, so presenting time-varying figures as eternal laws is a classic textbook failure. Every table below is anchored to our **`2026-12 Snapshot`**, distilling compact Pareto anchors across all seven core tracks while archiving full structured tables in [`2026-12.json`](../reports/snapshots/2026-12.json) and the exhaustive 88-benchmark single-entity catalog in [**`HB-06 §1B/§2`**](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md). Unmeasured cells remain `N/A`—never interpolated.

<a name="sec-13-4-1"></a>

### 13.4.1 Matrix 1: Automatic Speech Recognition (Open ASR Legacy 8-Set vs. 2026 `URGENT24` Noisy Suite)

- **Eight-Element Protocol**: Strictly separates two incompatible suites—the **Legacy 8-Set Open ASR** (AMI, Earnings22, GigaSpeech, LibriSpeech `clean/other`, SPGISpeech, TED-LIUM v3, VoxPopuli, `arXiv:2510.06961`) and the **Revised 2026 9-Set Suite (v1.18.0)** adding **`URGENT24` paired clean/noisy** plus 2 private splits to curb LibriSpeech benchmaxxing (identical models rise `+0.5–1.8 pp` under 9-set). Reports Whisper English-normalized mean **WER (%, $\downarrow$)** and **RTFx ($\uparrow$)** against `Whisper-large-v3` (7.44% legacy / 8.24% 9-set); sources also include `arXiv:2609.20104`, `arXiv:2601.21337`, `arXiv:2503.01743`, and Cohere Transcribe 2 model cards.

| Model | Params / Arch | Legacy 8-Set WER $\downarrow$ | 2026 9-Set WER $\downarrow$ | `URGENT24` Noisy $\downarrow$ | RTFx (H200 / Board) $\uparrow$ | License & Pareto Role |
|---|---|---:|---:|---:|---:|---|
| **Cohere Transcribe 2 / 2 Nano** | 2.0B / 450M | N/A | **4.97** / 5.77 | **6.77** / 9.82 | 8,718 / **20,472** | Apache-2.0; 7-set public 4.39% / 5.22%, 2026 noisy leader |
| **IBM Granite 5.0 TurboCTC** | 470M / NAR CTC | N/A (7-set **5.51–5.72**) | 7.41 (EN-v1) | 11.79 | 13,715 / **21,435** | Apache-2.0 (`2609.20104`); beats Granite 3.3-8B at 17$\times$ smaller size |
| **Qwen3-ASR-1.7B** | 1.7B / AuT+LLM | **5.59** | 6.15 | 9.93 | 836 (0.6B $C=128$ 2,000$\times$) | Apache-2.0; 30 langs + 22 ZH dialects (`2601.21337`) |
| **NVIDIA Canary-Qwen-2.5B** | 2.5B / FC+Qwen | 5.63 | N/A | N/A | 418.28 | **CC-BY-4.0**; Legacy 8-set high-accuracy LLM-hybrid |
| **NVIDIA Parakeet-TDT-0.6B v2 / v3** | 0.6B / FC+TDT | 6.05 / 6.32 | N/A / 6.95 | N/A / 11.50 | 3,386 / **14,320** | **CC-BY-4.0**; v2 EN / v3 25-EU speed-accuracy anchor |
| **Microsoft Phi-4-Multimodal** | 5.6B / MoLoRA | 6.14 | N/A | N/A | N/A | MIT; multimodal ASR reference |
| **OpenAI Whisper-large-v3** | 1.55B / Enc-Dec | 7.44 | 8.24 | 13.73 | 145.51 / 471 | MIT; classic 99-lang baseline (`v3-turbo` legacy 7.83%) |

For matched Mandarin and multilingual splits (full per-dataset grid in [`HB-06 §2.3`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md) and `2026-12.json`): in `Qwen3-ASR` Table 3, `Qwen3-ASR-1.7B` leads `Whisper-large-v3` decisively on AISHELL-2 (**2.71%** vs. 5.06%), SpeechIO (**2.88%** vs. 7.56%), and FLEURS-zh (**2.41%** vs. 4.09%). On the 4-set Mandarin benchmark, **`FireRedASR2S`** (`FireRedASR2-LLM`, `arXiv:2603.10420`) reaches **2.89%** mean CER ahead of `FireRedASR-LLM` (`2501.14350`, 3.05%) and `SenseVoice-L` (4.47%), while closed APIs `Voxtral Small Transcribe 3` (5.89% 9-set) and `ElevenLabs Scribe v3` (5.38% 7-set) also sit near the frontier.

<a name="sec-13-4-2"></a>

### 13.4.2 Matrix 2: Zero-Shot TTS, Expressive Control, and Aesthetics

- **Eight-Element Protocol**: Main table uses **Seed-TTS-Eval** (`test-en` 1,088, `test-zh` ~2,000, `test-hard` 400 tongue-twisters, `arXiv:2406.02430`), scoring `Whisper-large-v3` EN WER ($\downarrow$), `Paraformer-zh` ZH/Hard CER ($\downarrow$), and WavLM **`SIM-o`** ($\uparrow$) against original prompts; sources include `arXiv:2601.15621`, `arXiv:2505.17589`, `arXiv:2606.06928`, `arXiv:2603.25551`, `arXiv:2605.30748`, and `arXiv:2603.08823`.

| Model | Open / Params | Core Paradigm | `test-en` WER $\downarrow$ | `test-en` SIM-o $\uparrow$ | `test-zh` CER $\downarrow$ | `test-zh` SIM-o $\uparrow$ | `test-hard` CER $\downarrow$ | License & Protocol Notes |
|---|---|---|---:|---:|---:|---:|---:|---|
| **Human (Ground Truth)** | — | Real human speech | 2.14 | 0.734 | 1.26 | 0.755 | N/A | Includes natural reading slips |
| **Seed-TTS / MiniMax-Speech** | Closed | AR+Diff / AR | 2.25 / 1.65 | **0.762** / 0.692 | 1.12 / 0.83 | **0.796** / 0.783 | 7.59 / N/A | Closed commercial baselines |
| **Qwen3-TTS-12Hz-1.7B** | Open 1.7B | 12.5 Hz dual-track | **1.24** | N/A | 0.77 | N/A | N/A | Apache-2.0; 97 ms TTFA; 0.6B 1.32/0.92 |
| **CosyVoice 3 (RL)** | Open 0.5–1.5B | LLM+CFM+DiffRO | 1.45 | 0.720 | **0.71** | 0.781 | **5.83** | Apache-2.0 (`2505.17589`) |
| **VoxCPM2 (48 kHz)** | Open 2.0B | Continuous DiT-AR | 1.84 | 0.753 | 0.97 | 0.795 | 8.13 | Apache-2.0 (`2606.06928`); native 48 kHz |
| **Voxtral-4B-TTS / Chatterbox-Flash** | Open 4B / 0.5B | AR+FM / Block Diff | **1.23** / 1.96 | 0.628 / 0.704 | N/A | N/A | N/A | `2603.25551` (NC `L03`) / `2605.30748` |
| **F5-TTS / IndexTTS 2** | Open 0.3B / 1.5B | NAR-CFM / GPT | 1.83 / 2.23 | 0.647 / 0.706 | 1.56 / 1.03 | 0.741 / 0.765 | 8.67 / 7.12 | Bound by `L05` (NC) & `L10` caps |

Because clean `Seed-TTS-Eval` EN/ZH has surpassed human ground-truth WER and neared saturation, 2025–2026 TTS sign-off pairs it with **five expressive and aesthetic benchmarks**:

- **`EmergentTTS-Eval`** (`arXiv:2505.23009`, 1,645 stress prompts spanning emotions, paralinguistics, questions, foreign words, and complex syntax): scored via pairwise win rate against `gpt-4o-mini-tts` (50% parity), `GPT-4o-audio-preview` reaches **65.17%** overall (**88.84%** emotions), far above `ElevenLabs Multilingual v2` (35.53%).
- **`TTSDS` & `TTSDS2`** (`arXiv:2407.12707` / `arXiv:2506.19441`, validated on 200 human raters and >11,000 ratings): measures distributional distance from real speech across 5 factors (General SSL, Intelligibility, Prosody, Speaker, Environment)—the sole metric among 16 exceeding $\rho > 0.50$ across all factors (mean **$\rho = 0.67$**).
- **`CV3-Eval`** (`arXiv:2505.17589`, introduced with CosyVoice 3): evaluates in-the-wild zero-shot cloning, cross-lingual synthesis, and emotion across **9+ languages and Chinese dialects/accents**, directly remedying `Seed-TTS-Eval`'s clean EN/ZH narrowness (pair with `Fish Audio S2` `arXiv:2603.08823` MiniMax Multilingual tests).
- **`InstructTTSEval`** (`arXiv:2506.16381`, 6,000 EN/ZH test cases): hierarchically tests natural-language TTS control across acoustic specs, style directives, and role-play.
- **`Meta Audiobox-Aesthetics`** (`arXiv:2502.05139`, CC-BY-4.0): unified reference-free 1–10 scorer across speech, music, and SFX along four axes—Content Enjoyment (**CE**), Content Usefulness (**CU**), Production Complexity (**PC**), and Production Quality (**PQ**).

<a name="sec-13-4-3"></a>

### 13.4.3 Matrix 3: Apples-to-Apples Neural Audio Codec Reconstruction Matrix

- **Eight-Element Protocol**: Main table evaluates zero-shot reconstruction on **LibriSpeech `test-clean`** (2,620 utterances) reporting `PESQ-WB`, `STOI`, `UTMOS`, `SIM`, and `MUSHRA` (ultra-low-bitrate generative codecs relax phase alignment and report `UTMOS`, `dWER`, and `SIM`); sources include `arXiv:2602.10934`, `arXiv:2601.15621`, `arXiv:2410.00037`, `arXiv:2502.04128`, `arXiv:2409.05377`, `arXiv:2509.09550`, `arXiv:2508.16790`, `arXiv:2502.04465`, `arXiv:2509.16195`, and `arXiv:2609.11642`. Always lock Kyutai **Mimi**'s 6/8/16-codebook truncation tier alongside frame rate and bitrate.

| Codec / Tokenizer | Causality & Algo Frame | SR / Rate | Quantizer ($Q \times V$) | Bitrate (kbps) | PESQ-WB $\uparrow$ | STOI $\uparrow$ | UTMOS $\uparrow$ | SIM $\uparrow$ | Protocol & License Notes |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| **Ground Truth** | — | 16 kHz / — | — | — | 4.64 | 1.00 | 4.09 | 1.00 | MUSHRA 91.84 |
| **MOSS-Audio-Tokenizer** | Causal / 80 ms | 24 kHz / 12.5 Hz | 16-cb / 8-cb RVQ | 2.00 / 1.00 | **3.41** / 2.87 | **0.96** / 0.94 | N/A | **0.95** / 0.88 | Apache-2.0 (`2602.10934`); 32-cb 3.69 |
| **Qwen-TTS-Tokenizer-12Hz** | Causal / 80 ms | 24 kHz / 12.5 Hz | $16\times 2048$ | 2.20 | 3.21 | **0.96** | **4.16** | **0.95** | Apache-2.0 causal anchor |
| **Mimi (16 / 8 / 6 cb)** | Causal / 80 ms | 24 kHz / 12.5 Hz | $16/8/6\times 2048$ | 2.20 / 1.10 / 0.83 | 2.88 / 2.26 / 1.99 | 0.94 / 0.90 / 0.89 | 3.87 / 3.50 / 3.43 | 0.87 / 0.70 / N/A | CC-BY-4.0; 8-cb Moshi default |
| **DualCodec / X-Codec2** | Non-causal offline | 24 / 16 kHz | 6-RVQ / FSQ $65536$ | 0.93 / 0.80 | 2.54 / 2.44 | 0.92 / 0.92 | 4.11 / 4.13 | N/A / 0.82 | DualCodec MUSHRA 88.2; X-Codec2 `L05` NC |
| **BigCodec / EnCodec-6k** | Non-causal / Causal | 16 / 24 kHz | $1\times 8192$ / $8\times 1024$ | 1.04 / 6.00 | 2.68 / 2.72 | 0.93 / 0.94 | N/A | 0.84 / 0.92 | BigCodec MUSHRA 92.33; EnCodec 48k non-causal |
| **FocalCodec-S@50 / ZipCodec** | Causal 80 / 160 ms | 50 / **6.25 Hz** | Ultra-low-BR gen | **0.80** / **0.80** | N/A (phase-free) | N/A | 3.85 / **3.89** | **0.97** / N/A | dWER 3.68% / **2.83%** (offline `@12.5` 0.16 kbps) |

Two additional specialized frontiers merit separate-split tracking: commercially clean **NeuCodec** (`arXiv:2509.09550`, Apache-2.0, 8D FSQ `[4]*8` with $4^8=65{,}536$, 50 Hz / 0.80 kbps, 42M distilled RTF 0.003 on CMU-Arctic 24 kHz) and **TaDiCodec** (`arXiv:2508.16790`), pushing text-aware diffusion speech tokenization down to **87.5 bps** at 6.25 Hz.

<a name="sec-13-4-4"></a>

### 13.4.4 Matrix 4: Audio Understanding, Paralinguistics, Hallucination, and Reasoning

- **Eight-Element Protocol**: Main table tracks **MMAU** (`arXiv:2410.19168`, 10,000 items, `test-mini` 1,000; beware ~5–6 pp drift between original and `v05.15.25`), **MMAU-Pro** (`arXiv:2508.13992`, 5,305 items / 49 skills), **MMAR** (`arXiv:2505.13032`, 1,000 4-tier items), **MMSU** (`arXiv:2506.04779`, 5,000 speech-linguistics items / 47 tasks), and **VoiceBench** (`arXiv:2410.17196`, 6,783 items, 0–100); sources include `arXiv:2604.15804`, `arXiv:2604.25719`, `arXiv:2512.20156`, `arXiv:2511.15848`, `arXiv:2509.17765`, `arXiv:2604.10905`, `arXiv:2507.08128`, and `arXiv:2508.03983`.

| Model | Open & Scale | MMAU (%) $\uparrow$ | MMAU-Pro (%) $\uparrow$ | MMAR (%) $\uparrow$ | MMSU (%) $\uparrow$ | VoiceBench $\uparrow$ | Architecture & License Notes |
|---|---|---|---:|---:|---:|---:|---|
| **Qwen3.5-Omni-Plus** | Closed API | **82.2** (Tab. 5) | N/A | 80.0 | 82.8 | **93.1** | 3:1 GDN hybrid MoE + ARIA; WildSpeech 75.4 |
| **Gemini 3.1 Pro (Preview)** | Closed API | 81.1 (Tab. 5) | **72.2** | **83.7** | 81.3 | 88.9 | Closed reasoning leader (Flash 80.4 / 74.0) |
| **Step-Audio-R1.5** | Closed weights 32B | 77.9 (Tab. 1) | N/A | N/A | **98.3** | N/A | `2604.25719`; 8-bench avg 77.97; Audio RLHF past RLVR trap |
| **Fun-Audio-Chat-30B-A3B** | Open MoE (3B act) | **77.9** (Tab. 3) | 59.9 | N/A | 70.1 | 85.63 | Apache-2.0 (`2512.20156`); OpenAudioBench 80.59 |
| **Step-Audio-R1** | Open 33B | 77.7 (Tab. 1) | N/A | N/A | N/A | N/A | Big-Bench Audio S2T **98.7%** (MGRD) |
| **Qwen3-Omni-30B-A3B-Thinking** | Open MoE (3B act) | 77.6 (`v05.15.25`) | 62.9 (Instruct) | **66.4** | N/A | **89.5** | Apache-2.0 open omni anchor |
| **Audio Flamingo Next (AF-Next)** | Open (NC weights) | 75.76 (Captioner) | 58.7 (Think) | 63.0 | 63.3 | N/A | `2604.10905` (successor to AF3 `2507.08128`, `L12` NC) |
| **MiDashengLM-7B / Qwen2.5-Omni-7B** | Open 7B | 66.3 / 65.6 (`v05` 71.0+) | N/A / 52.2 | N/A / 56.7 | N/A | N/A / 74.12 | `2508.03983` Apache-2.0 (MuChoMusic 71.35%) |

Beyond those five anchor boards, rigorous 2025–2026 audio understanding and spoken-interaction audits incorporate **ten specialized verified benchmarks** (full 88-row catalog in [`HB-06 §1B`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)):

- **Multi-hop reasoning & 3-modality hallucination**: **`SAKURA`** (`arXiv:2505.13237`, Interspeech 2025, NTU) spans Gender, Language, Emotion, and Animal tracks to decouple **single-hop perception** from **multi-hop world-knowledge reasoning**, showing LALMs often perceive attributes yet fail to propagate them. **`HalluAudio`** (`arXiv:2604.19300`) provides **5,720 human-verified QA pairs** (2,200 speech / 1,958 sound / 1,562 music) targeting fabrication, false premises, and temporal hallucination.
- **Paralinguistics & linguistic depth**: **`MMSU`** (`arXiv:2506.04779`, 5,000 triplets / 47 tasks) probes phonetics, prosody, rhetoric, and syntax; **`SD-Eval`** (`arXiv:2406.13340`, NeurIPS 2024, 7,303 utterances) evaluates spoken responses conditioned on emotion, accent, age, and background sound; **`WildSpeech-Bench`** (`arXiv:2506.21875`, 1,100 noisy EN/ZH queries) exposes near-homophone and prosody failures where ASR cascades collapse.
- **Holistic spoken QA & S2S evaluation**: **`URO-Bench`** (`arXiv:2502.17810`, ACL 2025) spans 40 datasets across `Basic` and `Pro` S2S tracks; **`OpenAudioBench`** (`baichuan-inc/OpenAudioBench`, 2,701 Reasoning/TriviaQA/AlpacaEval items—watch text contamination); **`VoxEval`** (`arXiv:2501.04962`, ACL 2025, 13,938 S2S MMLU + spoken math pairs) measures end-to-end audio-in/audio-out voice tax; **`S2S-Arena`** (`arXiv:2503.05085`, 1,243 EN/ZH pairs) evaluates paralinguistic S2S Elo.
- **Format compliance & forgetting**: **`IFEval-Audio`** (`arXiv:2505.16774`, 280 formatting triples) and **`Speech-IFEval`** (`arXiv:2505.19037`) quantify strict instruction following and catastrophic text forgetting after speech alignment.

<a name="sec-13-4-5"></a>

### 13.4.5 Matrix 5: Full-Duplex Dialogue, Voice Agent Tool Use, and Trustworthiness

- **Eight-Element Protocol**: Covers all **four Full-Duplex-Bench generations**—**v1** (`arXiv:2503.04721`, static turn-taking, detailed in [Chapter 9 §9.5.1](09_full-duplex-dialogue.md#sec-9-5-1)), **v1.5** (`arXiv:2507.23159`, backchannel resumption & stop latency), **v2** (`arXiv:2510.07838`, ACL 2026, interactive streaming AI examiner across Fast vs. Slow pacing over Daily, Correction, Entity Tracking, and Safety tasks), and **v3** (`arXiv:2604.04847`, multi-step tool use under real human disfluencies)—plus **VoiceAgentBench** (`arXiv:2510.07978`, >6,000 EN + 6 Indic-language tool queries) and **$\tau$-Voice / $\tau^3$-Voice** (`arXiv:2603.13686` & late-2026 `taubench.com` board).
- **Citation Disambiguation**: ACL 2025 paper ***Mind the Gap!*** (`arXiv:2502.15919`) analyzes static-vs-arena divergence (Talk Arena), whereas Stanford SALT-NLP's six-pillar **CAVA** (`SALT-NLP/CAVA`) is a separate non-arXiv engineering suite.

First compare six systems head-to-head on **Full-Duplex-Bench v3** (`arXiv:2604.04847`):

| Model / Pipeline | Pass@1 $\uparrow$ | Tool Selection $\uparrow$ | Arg Acc $\uparrow$ | Resp Quality $\uparrow$ | Task Latency (s) $\downarrow$ | Interruption Rate (%) $\downarrow$ | Turn-Take Rate (%) $\uparrow$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **GPT-Realtime** | **0.600** | **0.876** | **0.680** | **0.792** | 6.89 | **13.5** | 96.0 |
| **Gemini Live 3.1** | 0.540 | 0.817 | 0.588 | 0.718 | **4.25** | 19.2 | 78.0 |
| **Gemini Live 2.5** | 0.490 | 0.786 | 0.593 | 0.554 | 7.26 | 14.1 | 92.0 |
| **Cascaded (Whisper + GPT-4o + TTS)** | 0.450 | 0.803 | 0.562 | 0.600 | 10.12 | 33.0 | **100.0** |
| **Grok** | 0.430 | 0.797 | 0.542 | 0.617 | 6.65 | 25.5 | 94.0 |
| **Ultravox v0.7** | 0.410 | 0.794 | 0.513 | 0.510 | 8.40 | 47.9 | N/A |

On **VoiceAgentBench** (`arXiv:2510.07978`, Table 2), cascaded `Whisper-v3-Large + Qwen3-8B` (**82.52%** global PF) and native `Kimi-Audio 7B` (**79.81%**) lead `Audio Flamingo 3` (32.36%), while **`Qwen2.5-Omni 7B`** exposes severe schema collapse: **99.75%** tool selection (TS) drops to **1.25%** structure validity (TCS) and **0.51%** global parameter filling (PF; retention ratio **`0.00511`** in `E13-08`).

On enterprise multi-turn policy compliance (**$\tau^3$-Voice**, late-2026 snapshot locked to [`2026-12.json`](../reports/snapshots/2026-12.json)):

| Voice Agent System | Overall Pass@1 (%) $\uparrow$ | Retail (%) | Airline (%) | Telecom (%) | Architecture & Split Notes |
|---|---:|---:|---:|---:|---|
| **Ava Zero (DeepSeek-V4.1-Flash)** | **91.0** (EN) | 83.3 | **94.0** | 95.6 | Modular `Qwen-ASR+DeepSeek+Fish`; **86.0% 6-lang split** |
| **phonic-1.1** | 89.9 | **84.2** | 88.0 | **97.4** | Strongest telecom compliance |
| **gpt-live-1 (GPT-6 Astra med)** | 81.7 | 79.0 | 82.0 | 84.2 | Decoupled duplex frontend + pluggable backend |
| **`gemini-4-live` (Tau Voice v2 official)** | 79.6 | N/A | N/A | N/A | Released 2026-12-02; 0.39 s TTFA |
| **grok-voice-think-fast-1.0** | 67.3 | 62.3 | 66.0 | 73.7 | OpenAI-Realtime-compatible WS + ZDR |
| **Qwen3.5-Omni-Plus-Realtime** | 53.7 | 46.5 | 54.0 | 60.5 | Omni realtime API (early Cascade baseline **31.2%**) |

Three additional 2025–2026 frontiers sharpen agent and safety sign-off. **`Real-Time Audio Tool Bench`** (Mao et al., UC Berkeley, ICLR 2026; 1,040 deterministic live tasks across 7 domains / 44 tools) shows the best live API reaches just **`38.7%`** overall while swapping audio to text boosts reactive pass rates by `+30–65 pp`.

For edge devices and trustworthiness, **`Audio2Tool`** (`arXiv:2604.22821`, ~30,000 CC-BY-4.0 smart-car/home/wearable queries) benchmarks noisy embedded tool calling, while **`AudioTrust`** (`arXiv:2505.16211`, NeurIPS 2025, >4,420 samples / 26 sub-tasks) audits Fairness, Hallucination, Safety, Privacy, Robustness, and Authentication.

<a name="sec-13-4-6"></a>

### 13.4.6 Matrix 6: Tri-Modal Omni, Long-Audio Understanding, and Multi-Turn Dialogue Memory

- **Eight-Element Protocol**: Covers **OmniBench** (`arXiv:2409.15272`, 1,142 items), **WorldSense** (`arXiv:2502.04326`, 3,172 items), **Daily-Omni** (`arXiv:2505.17862`, 1,197 items, 25.0% chance), **Video-MME** (`arXiv:2405.21075`, always tag `w/ audio`, `w/o sub`, or `w/ sub`), and **OVO-Bench** (`arXiv:2501.05510`), complemented by **AV-Odyssey Bench** (`arXiv:2412.02611`, 4,555 MCQs / 26 tasks forcing genuine pitch/loudness/timbre/video coupling) and **OmniVideoBench** (`arXiv:2510.10689`, 1,000 CoT QA pairs across 628 videos up to 30 min).

| Model | Open & Scale | OmniBench (%) $\uparrow$ | WorldSense (%) $\uparrow$ | Daily-Omni (%) $\uparrow$ | Video-MME (%) $\uparrow$ (Mode Tagged) | OVO-Bench (%) $\uparrow$ |
|---|---|---:|---:|---:|---|---:|
| **AGIBOT WITA-Omni 1.0** | Closed ref | N/A | N/A | **86.22** | N/A | N/A |
| **Qwen3.8-Omni-Flash (Think)** | Closed API (`2609.25611`) | N/A | N/A | 85.10 | N/A | N/A |
| **Qwen3.5-Omni-Plus** | Closed API | N/A | 62.8 | 84.68 | **83.7** (`w/ audio`) | N/A |
| **Gemini 3.1 Pro / Gemini 3 Pro** | Closed API | N/A | **65.5** | 82.79 | **88.6** (3 Pro `w/o sub` native AV) | N/A |
| **MiniCPM-o 4.5** | Open 9B | N/A | 55.7 | **80.2** | 83.22 (Video-MME-Short `w/ audio`) | N/A |
| **Qwen3-Omni-30B-A3B** | Open 30B/3B | N/A | 54.1 | 73.60 (Think) | 70.5 (Instruct `w/o sub`) | N/A |
| **LongCat-Flash-Omni** | Open 560B/27B | **61.38** | **60.89** | N/A | 78.2 (`w/ audio`) | N/A |
| **Gemini 1.5 Pro / GPT-4o (Baseline)** | Closed base | 42.91 / 57.62 | N/A | N/A | GPT-4o: 71.9 (`w/o sub`) / 77.2 (`w/ sub`) | **65.3** / 60.1 |

**Separating Hour-Scale Long-Audio Understanding from Multi-Turn Dialogue Memory**: Hour-scale audio understanding relies on three verified benchmarks—**`BLAB`** (`arXiv:2505.03054`, hour-scale localization/counting), **`AudioMarathon`** (`arXiv:2510.07293`, long-context retrieval), and **`VoiceGiraffe`** (`arXiv:2605.27976`, **Extreme Long-Context Audio-Language Understanding** over 123 unedited real recordings totaling 113.1 h, averaging **55.2 min/clip**, EN+ZH, 1,500 single/multi-hop QA triplets—**not** multi-turn spoken dialogue).

Genuine **multi-turn spoken dialogue memory, instruction retention, self-coherence, and voice editing** belong to Scale AI's **`Audio MultiChallenge`** (`arXiv:2512.14865`, 452 natural dialogues, 47 human speakers, 1,712 fine-grained rubrics; `Step-Audio-R1.5` scores 41.15% and `StepAudio 3` hits 49.3%) alongside `Full-Duplex-Bench v2` (`2510.07838`). Adversarial safety pairs `AudioTrust` (`2505.16211`) with `AudioSafetyBench / AudioGuard` (`2604.08867`), `SACRED-Bench` (`2511.10222`), and `JALMBench` (`2505.17568`), detailed in Chapter 16.

<a name="sec-13-4-7"></a>

### 13.4.7 Matrix 7: AudioGen / V2A Foley, Full-Song Music, Separation, and Vertical Frontiers

- **Eight-Element Protocol**: Strictly synced with `matrix_7_audiogen_v2a_music_sep` in [`2026-12.json`](../reports/snapshots/2026-12.json) across three segregated same-harness tracks, plus three 2026 vertical challenge anchors (`URGENT 2026`, `ASVspoof 5`, and `BEANS-Next`).

| Track & Matched Harness | Pareto Anchors & Primary Sources | Headline Objective / Subjective Metrics | Engineering & License Boundaries |
|---|---|---|---|
| **V2A Foley** (VGGSound / Kling-Audio-Eval) | **MMAudio-L** (`2412.15322`); **ThinkSound +CoT** (`2506.21448`); **HunyuanVideo-Foley** (`2508.16930`); **Kling-Foley** (`2506.19774`); **AudioX** (`2503.10522`) | MMAudio-L: $\mathrm{FD}_{\mathrm{PaSST}}$ **60.6** / DeSync `0.442 s`; ThinkSound: FD **34.56** / MOS-Q `4.02` (`1.07 s`); Hunyuan Kling $\mathrm{FD}_{\mathrm{PANNs}}$ **6.07** / PQ `6.12` | Hunyuan excludes EU/UK/KR (`L18`); MMAudio & ThinkSound carry `L06`/`L19` NC clauses |
| **Full-Song Music** (WildSongBench / SongEval / AudioBox) | **YuE2 (Bo8)** (`2609.33757`); **ACE-Step 1.5** (`2602.00744`); **DiffRhythm 2** (`2510.22950`); closed ref **Suno v5** | YuE2: SongBench **6.96** / PQ `8.27` / PER `0.098` (matching Suno v5 6.87); ACE-Step 1.5: PQ **8.35** / Coh `4.72` (`<2 s/song` A100, `<4 GB` VRAM); DiffRhythm 2 RTF `0.213` | `ACE-Step 1.5` is pure MIT; `SongBloom` relicensed to `MIT-NC` (`L20`) |
| **Prompted Sep & Universal SE** (SAM Audio-Bench / WSJ0-2mix / URGENT 2026) | **Meta SAM Audio** (`2512.18099`); **MossFormer2** (`2312.11825`); **AnyEnhance** (`2501.15417`); **UniPASE** (`2604.14606`) | SAM Audio SAJ `3.12–4.49`; MossFormer2 WSJ0-2mix **24.1 dB** / Libri2Mix **21.7 dB** SI-SDRi; AnyEnhance NISQA `4.308`; UniPASE #1 objective on **URGENT 2026** | Generative phase shift invalidates raw SI-SDR (use SAJ / blind listening); SAM License (`L13`) |

Three vertical benchmarks anchor specialized domains. Universal speech enhancement is governed by **`URGENT 2026`** (`arXiv:2601.13531`: 8–48 kHz variable SR, 7+ simultaneous distortions, 12-metric panel). Deepfake anti-spoofing upgrades to **`ASVspoof 5`** (`arXiv:2408.08739` / `arXiv:2601.03944`: crowdsourced MLS + codecs, **32 attack algorithms**, 53 teams, first adversarial SASV track). Bioacoustics leaps forward with Earth Species Project's **`BEANS-Next`** (`arXiv:2610.10663`: 45 tasks, 37,718 cross-species examples spanning acoustic perception, biological classification, scene understanding, and in-context reasoning).

![Figure 67: 2026-12 Cross-Task Quantitative SOTA Pareto Frontiers](../figures_en/fig67_ch13_sota_pareto_2026_12.png)

Read **Figure 67** across its four quantitative planes. Panel (a) plots Legacy Open ASR 8-set WER against RTFx (`Canary-Qwen-2.5B`, `Parakeet-TDT-0.6B v2`, `Qwen3-ASR-1.7B`), while `Cohere Transcribe 2` and `Granite 5.0 TurboCTC` extend the 2026 9-set noisy frontier. Panel (b) maps `MMAU` against `VoiceBench`, showing open `Qwen3-Omni-30B-A3B-Thinking` approaching closed leaders `Qwen3.5-Omni-Plus` and `Gemini 3.1 Pro`.

Panel (c) plots `Seed-TTS-Eval` ZH CER against EN WER (`Qwen3-TTS-12Hz-1.7B` and `CosyVoice 3` past human reference). Panel (d) maps discrete bitrate against LibriSpeech `test-clean` `PESQ-WB`, where `MOSS-Audio-Tokenizer` (2.0 kbps) pushes the causal frontier even higher (phase-free `FocalCodec` and `ZipCodec` appear in Matrix 3).

> **Warning Box: Seven Saturated Legacy Baselines (`[Historical / Sanity Baseline Only]`; full 88-row catalog in [`HB-06 §1B/1C`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md))**
>
> The seven legacy baselines below are saturated or structurally flawed by 2026 and should serve only as sanity checks or historical anchors—never as sole primary SOTA proof:
>
> - **1. `LibriSpeech test-clean` (ASR)**: Clean read WER is saturated below `<1.5%` (valid only for codec/TTS resynthesis & `LibriSpeech-PC` punctuation) → replace with **Open ASR (`URGENT24`)**, **CHiME-7/8**, **FLEURS**, **GigaSpeech 2**.
> - **2. `LJSpeech`**: Single female speaker (24 h), toy vocoder debugging only → replace with **LibriTTS-R**, **Emilia-YODAS** (CC-BY-4.0), **CV3-Eval**.
> - **3. `ESC-50`**: Only 2,000 clips (>97% supervised, >90% zero-shot CLAP) → replace with **FSD50K**, **MMAU-Pro**, **MMAR**, **AudioSet**.
> - **4. `VoiceBank+DEMAND`**: Only 2 test speakers (824 utterances), trivially overfit → replace with **URGENT 2024–2026** (`2601.13531`), **DNS Challenge**.
> - **5. `ASVspoof 2019 (LA)`**: Studio VCTK silence bias causes detectors to fail in the wild → replace with **ASVspoof 5** (`2601.03944`, 32 attacks), **SpoofCeleb**, **In-The-Wild**, **CodecFake+**, **MLAAD**.
> - **6. `Million Song Dataset (MSD)`**: Zero raw audio waveforms due to copyright → replace with **MTG-Jamendo**, **FMA**, **SongDescriber**, **MuChoMusic**, **Slakh2100**.
> - **7. `SUPERB v1` & clean `Seed-TTS-Eval` EN/ZH**: Frozen SSL probing and clean EN/ZH WER (below human GT) are saturated → replace with **Dynamic-SUPERB Phase-2** (`2411.05361`), **MMAU-Pro**, **MMSU**; **CV3-Eval**, **EmergentTTS-Eval**, **TTSDS2**, **InstructTTSEval**.

---

<a name="sec-13-5"></a>

## 13.5 Four-Layer Open-Source License Compliance Audit and Production Minefields

<a name="sec-13-5-1"></a>

### 13.5.1 The Four-Layer Model: Code × Weights × Training-Data Inheritance × Embedded Third-Party Dependencies

In standard software engineering, teams often glance at a repository's root `LICENSE` badge (MIT or Apache-2.0) and clear it for commercial use. Across speech, audio, and omni AI stacks, **checking only the root code license virtually guarantees compliance failure**. Every model sits under four independent legal layers:

1. **Layer 1 — Code License**: Covers inference scripts, training frameworks, and serving engines—usually MIT / Apache-2.0 / BSD-2, though GUI or studio modules sometimes carry AGPL-3.0.
2. **Layer 2 — Model Weight License**: Pre-trained checkpoints on Hugging Face or ModelScope frequently split licenses *within the same repository* by parameter scale, task, or generation.
3. **Layer 3 — Training-Data Inheritance**: Non-commercial terms attached to pre-training or fine-tuning corpora propagate directly onto released weights unless retrained from scratch on clean data.
4. **Layer 4 — Embedded Third-Party Dependencies & Framework Lock-In**: Bundled face/keypoint detectors, vocoders, G2P front-ends, or exclusive-framework clauses embedded inside default inference pipelines.

Suppose a production stack comprises $M$ components, where component $m$'s compliance status on layer $\ell$ is $r_{m,\ell} \in \{0:\text{PASS},\; 1:\text{WARN},\; 2:\text{BLOCK}\}$. Legal conjunction dictates a **strictest-veto propagation law**:

$$
R_{\mathrm{sys}} = \max_{m \in \{1,\dots,M\}} \; \max_{\ell \in \{\mathrm{code},\,\mathrm{weight},\,\mathrm{data},\,\mathrm{dep}\}} r_{m,\ell}
\tag{13-9}
$$

If even one layer of one component hits `BLOCK` ($R_{\mathrm{sys}} = 2$), the entire pipeline cannot legally ship commercially until that component is replaced—even if everything else is Apache-2.0.

This tutorial pins layered license metadata for **247 verified open-source repositories** across **9 technical categories (`Cat 1–Cat 9`)** inside [`SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json) using **5 policy tiers**: `permissive`, `weak_copyleft`, **`strong_copyleft`**, `non_commercial_research`, and `closed_api_metadata_only`. Isolating **`strong_copyleft`** (such as GPL-3.0 `L23 Seed-VC`) separately from non-commercial licenses prevents linking or bundling obligations from contaminating proprietary SaaS. Full 247-repo audit notes live in [`HB-06 §3`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md).

<a name="sec-13-5-2"></a>

### 13.5.2 Twenty-Five High-Risk Four-Layer License Traps (`L01`–`L25`) and Three False-NC Corrections

> **Three Major False-NC Corrections (Primary Model-Card Audit: Confirmed Commercial-Clean)**
>
> Primary model-card audits overturned three widespread community "non-commercial" misconceptions—all three assets below are **legally commercial-clean** when their stated conditions are met (full clauses in [`HB-06 §3.2`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)):
>
> - **1. `NVIDIA Streaming Sortformer v2 / v2.1` & `Canary-Qwen-2.5B`**: `Streaming Sortformer v2` (`arXiv:2507.18446`) and `Canary-Qwen-2.5B` weights are **`CC-BY-4.0`**, while **`v2.1`** uses **`NVIDIA Open Model License`**; only legacy offline `Sortformer v1` and `Canary v1` were `CC-BY-NC-4.0`.
> - **2. `pyannote/speaker-diarization-3.1` & `community-1`**: `3.1` weights are **`MIT`** and `community-1` weights are **`CC-BY-4.0`**; Hugging Face gated authentication (`HF_TOKEN`) is compliance tracking, **not a non-commercial restriction**.
> - **3. `Emilia-YODAS` (`arXiv:2501.15907`, 114k+ h)**: This cleaned subset carries **`CC-BY-4.0`**; once strictly isolated from original NC `Emilia` (`arXiv:2407.05361`) shards, it serves as a commercial-clean TTS pre-training foundation.

Aligned strictly with `four_layer_license_gotchas` in [`2026-12.json`](../reports/snapshots/2026-12.json) and [`HB-06 §3.3`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md), the table below catalogs twenty-five high-risk four-layer commercial license traps across the audio and omni ecosystem:

| ID | Project / Repo | Surface Code License | Hidden Weight / Data / Dependency / Geo Trap | Safe Commercial Alternative or Remediation |
|---:|---|---|---|---|
| **L01** | `QwenLM/Qwen2.5-Omni` | Apache-2.0 | **Split by parameter size**: `7B` is Apache-2.0, but **`3B` carries Qwen Research NC license** | Ship `Qwen2.5-Omni-7B` or fully Apache-2.0 `Qwen3-Omni-30B-A3B` |
| **L02** | `google-deepmind/gemma` | Apache-2.0 | **Generation & modality split**: `Gemma 3n` uses custom AUP; **`Gemma 4` switched to Apache-2.0**, yet **only `E2B`/`E4B`/`12B Unified` have native audio** (`26B-A4B`/`31B` are text+vision only) | Choose `Gemma 4` audio-capable tiers for pure OSI compliance; never misprovision vision-only tiers |
| **L03** | `mistralai/mistral-common` (Voxtral) | Apache-2.0 | **Replaces archived `mistral-inference` & modality split**: ASR/realtime is Apache-2.0, but **`Voxtral-4B-TTS` is CC-BY-NC-4.0** (EARS/IndicVoices-R provenance) | Deploy ASR via `mistral-common` + `vLLM`; pick `Qwen3-TTS` or `CosyVoice 3` for commercial TTS |
| **L04** | `NVIDIA/NeMo` (**Corrected**) | Apache-2.0 | **Fine-grained version split**: `Parakeet-TDT v2/v3`, `Canary-1B v2`, **`Canary-Qwen-2.5B`**, and **`Streaming Sortformer v2`** are **CC-BY-4.0**, and **`v2.1`** is **NVIDIA Open Model License**; only legacy offline `Sortformer v1` & `Canary v1` were CC-BY-NC-4.0 | Commercial ASR and streaming diarization can safely ship v2/v2.1 checkpoints; avoid legacy v1 |
| **L05** | `F5-TTS` / `Spark-TTS` / `X-Codec 2.0` / `LLaSE-G1` | MIT / Apache-2.0 | **Data & transitive component NC taint**: Weights inherit original `Emilia` **CC-BY-NC-4.0 / NC-SA**; `LLaSE-G1` (Apache-2.0 code) inherits NC taint via `X-Codec 2.0` dependency | Switch to `Qwen3-TTS`, `CosyVoice 3`, `VoxCPM2`, or `NeuCodec` (trained on isolated `Emilia-YODAS`) |
| **L06** | `EnCodec` / `AudioCraft` / `MMAudio` / `FlowDec` | MIT / CC-BY-NC | **Classic code/weight split**: Code is MIT, weights are **CC-BY-NC-4.0** | Watermarking: use full-MIT **`AudioSeal`/`WavMark`/`SilentCipher`**; codecs: `DAC` (MIT) or `Mimi` (CC-BY-4.0) |
| **L07** | `livekit/turn-detector` | Apache-2.0 (plugin) | **Framework lock-in**: LiveKit Model License restricts weights solely to LiveKit Agents; using in Pipecat violates terms | Use pure **BSD-2-Clause** `pipecat-ai/smart-turn` inside Pipecat or custom WebRTC stacks |
| **L08** | `TEN-framework` / `TEN-VAD` | Apache-2.0 + rider | **Non-OSI rider**: Prohibits on-device edge deployment and adds an Agora non-compete clause | Use pure **MIT** `snakers4/silero-vad` for edge or unrestricted commercial VAD |
| **L09** | `unslothai/unsloth` | Apache-2.0 / AGPL-3.0 | **Core vs. UI split**: Core training package `unsloth/*` is Apache-2.0, while **Studio UI/CLI are AGPL-3.0** | Restrict proprietary SaaS dependencies to core Python packages and isolate AGPL UI |
| **L10** | `LTX-2` / `Fish Speech` / `IndexTTS` / `Baichuan-Omni-1.5` | Apache-2.0 / custom | **Revenue & DAU caps**: `LTX-2` `<$10M ARR`; `Fish S2-Pro` `<$500k`; `IndexTTS` Bilibili anti-compete; **`Baichuan-Omni-1.5` `<1M DAU` + formal written application** | Track revenue/DAU caps early; sign commercial licenses or migrate to pure Apache-2.0 before crossing |
| **L11** | `LivePortrait` / `Ditto` | MIT / Apache-2.0 | **Embedded 3rd-party detector**: Default **`InsightFace`** face/keypoint weights are non-commercial research only | Swap in commercially clean detectors such as MediaPipe before launch |
| **L12** | `Audio Flamingo` / `Freeze-Omni` / `LLaMA-Omni2` / `SongGeneration` / `NemotronLabs VoiceChat` | MIT / Apache-2.0 / custom | **Research NC vs. OpenMDW split**: AF (NVIDIA OneWay NC), Freeze-Omni/LLaMA-Omni2, and `SongGeneration` (HTTP 404 on 2026-12-08) are NC; **`NemotronLabs VoiceChat 11B`** uses **`OpenMDW v1.1`** (distinct from `PersonaPlex` NVIDIA Open Model License) | Keep NC checkpoints research-only; review NVIDIA Open Model License vs. OpenMDW v1.1 terms separately |
| **L13** | `pyannote-audio` / `sam-audio` / `pocket-tts` (**Corrected**) | MIT / SAM License | **Gated commercial OK vs. custom AUP**: `pyannote 3.1` (MIT), `community-1` (CC-BY-4.0), and `Kyutai Pocket-TTS` (CC-BY-4.0) are **Commercial OK** despite HF gating; `sam-audio` uses custom Meta **SAM License** | Manage `HF_TOKEN` in CI/CD to ship `pyannote` & `Pocket-TTS`; clear `sam-audio` SAM AUP with legal |
| **L14** | `asvspoof5` / `dynamic-superb` / `SAKURA` / `HalluAudio` / `OmniVideoBench` | **No root LICENSE** | **Missing root license & mixed NC data**: No root LICENSE defaults to all rights reserved alongside mixed CC0/GPL/NC sub-datasets | Restrict strictly to internal research evaluation; never bundle into commercial products or training sets |
| **L15** | `Liquid4All/liquid-audio` (LFM2/2.5/3-Audio) | LFM Open License v1.0 | **Revenue-capped commercial license**: Free commercial use strictly **`≤$10M USD` annual revenue**; paid license required above cap | Maintain annual revenue audit records for startups; secure paid license above cap |
| **L16** | `boson-ai/higgs-audio` (Higgs v2 & TTS 3) | Apache-2.0 / custom | **User cap & non-commercial weights**: v2 Community License caps at `≤100k` annual active users + Llama 3 terms; TTS 3 is Research & Non-Commercial (Creator Use Grant requires attribution; APIs need paid license) | Purchase commercial rights from Boson AI for production/APIs or switch to Apache-2.0 TTS |
| **L17** | `Stability-AI/stable-codec` & `stable-audio-tools` | MIT / Community | **Stability Community revenue cap**: Code is MIT, but pretrained weights carry **Stability AI Community License** (`<$1M ARR` free commercial cap) | Register Community License below `$1M ARR`; acquire Enterprise License above threshold |
| **L18** | `Tencent-Hunyuan/HunyuanVideo-Foley` | Hunyuan Community | **Explicit geographic exclusion & MAU cap**: Tencent Hunyuan Community License **explicitly prohibits use in the EU, UK, and South Korea** plus a 100M MAU cap | Do not ship weights in global audio-video products serving EU, UK, or South Korean users |
| **L19** | `ThinkSound` / `TangoFlux` / `AudioX` | Research / CC-BY-NC-SA | **Compound VAE & corpus taint**: Combine research/NC licenses with bundled **Stable Audio VAE** and **WavCaps** (BBC SFX RemArc NC) provenance | Keep as V2A/T2A research baselines; retrain with clean VAE and clean SFX corpora for commercial use |
| **L20** | `SongBloom` | **MIT-NC (relicensed)** | **Mid-flight license tightening**: Relicensed after release from Apache-2.0 to **`MIT-NC`**, with upstream GitHub returning HTTP 404 on 2026-12-08 | Pin commit hashes in `SOURCES.lock.json` and re-audit live `LICENSE` files rather than stale announcements |
| **L21** | `nyrahealth/CrisperWhisper` (v1 & v2.0) | MIT / custom | **Clinical research vs. Pro weight split**: Inference code is MIT, but standard weights use **Nyra Health Non-Commercial Research License** | Restrict standard weights to timestamp research; purchase Pro commercial license for production |
| **L22** | `Supertonic-3` / `KittenTTS v2` / `NeuTTS` / `Pocket-TTS` | MIT / Apache-2.0 | **Edge lightweight TTS weight split**: `Supertonic` uses **Open RAIL-M**; `KittenTTS v2` uses **Stellon Community License**; `NeuTTS` splits `Air` (Apache-2.0) vs. `Nano/2E` (`<$5M` cap); `Pocket-TTS` is gated **CC-BY-4.0** | For zero-friction edge commercial TTS, prefer `NeuTTS Air`, `Kokoro-82M`, or gated `Pocket-TTS` |
| **L23** | `Plachtaa/seed-vc` (`arXiv:2411.09943`) | **`GPL-3.0`** | **Strong Copyleft (`strong_copyleft`)**: Linking or bundling into proprietary SaaS/products triggers share-alike source-disclosure obligations; isolated under `strong_copyleft` tier | Never embed directly inside closed-source software; evaluate process isolation or Apache-2.0 VC alternatives |
| **L24** | `XTTS-v2` / `VoiceCraft` / `AudioSkills-XL` / Split Taint | CPML / OneWay NC | **Non-commercial public models & split taint**: `XTTS-v2` & `VoiceCraft` use **CPML NC**; `AudioSkills-XL` uses **NVIDIA OneWay NC**; unisolated `Emilia`, SA-mixed `People's Speech`, and noisy `LibriMix` (WHAM! NC) taint training | Enforce automated shard-level license allowlists to block CPML, OneWay NC, SA, and WHAM! shards |
| **L25** | `Google HeAR` / `BirdNET 3.0+` / `NatureLM-audio` / `Audio2Face-3D-SDK` | Clinical / Bio / custom | **Vertical-domain compliance clauses**: `HeAR` uses gated **HAI-DEF** clinical terms; `BirdNET 3.0+` is **Apache-2.0 + AUP** (`≤2.4` was CC-BY-NC-SA-4.0); `NatureLM-audio` is NC-SA + Llama-3.1; `Audio2Face-3D-SDK` adds emotion-recognition compliance | Follow clinical regulatory review for `HeAR`; upgrade to BirdNET 3.0+; respect emotion-AI regional laws |

![Figure 68: Four-Layer Open-Source Audio Stack License Compliance Risk Matrix and Blocking Paths](../figures_en/fig68_ch13_license_4layer_risk.png)

Cross-check **Figure 68** with automated CI gate audits in `E13-10` and `E13-11`. On a commercial Pipecat stack (`E13-10`), **5 of 8 common open combinations are cleanly blocked (`BLOCK`)**: `Qwen2.5-Omni-3B`, `F5-TTS`, `livekit-turn-detector` inside Pipecat, `LivePortrait`, and `Parakeet + Sortformer` (specifically legacy offline v1 NC weights; upgrading to `L04`-corrected `Streaming Sortformer v2/v2.1` passes). Only 3 ship cleanly (`Qwen2.5-Omni-7B`, `Qwen3-TTS-12Hz + AudioSeal`, and `smart-turn-v3 + silero-vad`).

In policy-boundary sweeps (`E13-11`), `LTX-2` registers `WARN` at USD 3M annual revenue but flips immediately to `BLOCK` above USD 10M, while moving `livekit-turn-detector` back inside LiveKit relaxes it from `BLOCK` to framework-bound `WARN`. Encoding these checks into CI gates beats frantic legal emails on launch eve.

---

<a name="sec-13-6"></a>

## 13.6 Hard-Constraint Pareto Selection Tree and Four Real-World Engineering Acceptance Scenarios

<a name="sec-13-6-1"></a>

### 13.6.1 Two-Stage Selection: Hard-Constraint Gates → Multi-Objective Pareto Frontier

A classic architecture-review mistake is ranking candidates with a subjective weighted rubric such as "40% accuracy + 30% latency + 30% cost." Weighted sums hide fatal dealbreakers behind strong scores elsewhere: a 6.5 GiB model crashes out-of-memory on a 3 GiB smartphone budget regardless of audio fidelity, and a non-commercial weight cannot legally ship no matter how low its WER.

Disciplined system selection separates into two sequential stages. Given candidate set $\mathcal{C}$, let hard non-negotiable constraints (4-layer commercial license pass, TTFA ceiling, RAM/VRAM cap, per-minute cost cap, offline requirement) form $\mathcal{G}(x) = \{g_r(x) \le 0\}_{r=1}^R$, and let $K$ optimization objectives be unified into a minimization vector $\mathbf{f}(x) \in \mathbb{R}^K$ (negating higher-is-better metrics). First extract the feasible set $\mathcal{F}$, then compute its **non-dominated Pareto frontier** $\mathcal{P}^*$:

$$
\begin{aligned}
\mathcal{F} &= \left\{x \in \mathcal{C} \;\middle|\; \forall r \in \{1,\dots,R\},\; g_r(x) \le 0\right\}, \\
\mathcal{P}^* &= \left\{x \in \mathcal{F} \;\middle|\; \nexists\, y \in \mathcal{F}\ \text{s.t.}\ \mathbf{f}(y) \le \mathbf{f}(x)\ \land\ \mathbf{f}(y) \neq \mathbf{f}(x)\right\}
\end{aligned}
\tag{13-10}
$$

Any feasible candidate strictly dominated on every objective by another feasible option is discarded outright. Only the compact Pareto frontier $\mathcal{P}^*$ advances to product, engineering, and finance stakeholders for the final trade-off call.

![Figure 129: Hard-Constraint Filtering and Multi-Objective Pareto System Selection Decision Tree](../figures_en/fig129_concept_selection_decision_tree.png)

<a name="sec-13-6-2"></a>

### 13.6.2 Pareto Selection and 2026-12 Cost Acceptance Across Four Production Scenarios

Before walking through the four scenarios, summarize December 2026 Pareto unit-economics anchors on a standard 5-minute, 10-turn call (full rate cards, latency budgets, and $O(K^2)$ cache-compounding derivations are delegated to [Chapter 10 §10.4](10_voice-agent-engineering.md#sec-10-4) and [`2026-12.json`](../reports/snapshots/2026-12.json)):

| Cost Tier (2026-12 Anchor) | Representative Stacks & Cost (USD/min) | Key Selection Boundary |
|---|---|---|
| **Cascaded Voice Stacks** | Budget WebRTC `0.016–0.020`; Standard SIP/PSTN `0.035–0.046` | Higher serial latency; barge-in TTS over-synthesis adds 15%–35% |
| **Token-Billed Native S2S** | `gemini-4-live` `~0.023`; `gemini-3.8-live` `0.0423`; `Nova 2 / 2.5 Sonic` `0.025–0.042` (2.5 expands to 256K) | No context caching on Live API; enable sliding compression on long calls |
| **Flagship Realtime APIs** | `gpt-live-1.1` active `0.050`/idle `0.020`; `Grok Voice 3.0` / `Voxtral 3` `≤0.080`; `gpt-realtime-2.1` cached `0.0431–0.110` / busted `0.152–0.470+` | Mid-call prefix mutations trigger $O(K^2)$ uncached billing spikes (3.5$\times$–8$\times$) |
| **Self-Hosted GPU (H100, 35% util)** | `vLLM-Omni` FP8 compute `0.0033–0.0048` (`~0.006` w/ transport); `PersonaPlex-7B` FP16 `0.0333–0.0417` | Adding USD 15K/mo MLOps ops requires **278K–1.071M min/mo** to break even |

Note one lifecycle retirement: Hume AI EVI and Octave TTS APIs permanently shut down on 2026-11-13 and are excluded from active selection.

Combining these boundaries with our hard-constraint Pareto solver (`E13-12`, `E13-13`) yields four concrete production playbooks:

**Scenario A: Sub-300 ms / Low-Latency Commercial Customer-Support Voice Agent** (`S1` in `E13-12`). Hard constraints: 4-layer commercial pass, TTFA $\le 400\ \mathrm{ms}$, cost $\le \mathrm{USD}\ 0.08/\mathrm{min}$, task completion $\ge 70\%$; objectives: minimize latency, minimize cost, maximize accuracy. The gate removes uncached `gpt-realtime-2.1` (USD 0.152/min exceeds cap), standard PSTN cascades (580 ms latency exceeds cap), and NC-weighted `Freeze-Omni`.

Three Pareto winners span clear poles: **`gemini-4-live`** (USD 0.023/min, 79.6% Tau Voice v2, 390 ms), **`gpt-live-1.1`** (USD 0.050/min, 81.7%, 320 ms), and high-volume **self-hosted FP8 `vLLM-Omni`** (234 ms, USD 0.006/min compute—justified only past 300K–500K monthly minutes). Acceptance requires FDB v3, $\tau^3$-Voice, JSON schema checks, and dual-channel independent judging.

**Scenario B: Fully Offline On-Device Smartphone Multimodal Assistant** (`S2` in `E13-12`). Hard constraints: 4-layer commercial pass, zero-network offline execution, RAM $\le 3.0\ \mathrm{GiB}$, per-chunk latency $\le 100\ \mathrm{ms}$; objectives: minimize RAM, minimize chunk latency, maximize capability score. The gate filters out cloud APIs, 6.5 GiB `MiniCPM-o 4.5 Q4` (great for laptops via `llama.cpp-omni`, too large for a 3 GiB phone budget), and non-commercial `Qwen2.5-Omni-3B`.

Three Pareto solutions survive: **`Sherpa-ONNX (Parakeet + Kokoro-82M + Silero VAD + Smart-Turn)`** (0.9 GiB RAM, 28 ms chunks—ideal for mid-tier phones and battery life), **`Gemma 3n E2B LiteRT`** (2.0 GiB, 49 ms, subject to Gemma AUP), and **`Gemma 4 Edge INT4`** (2.6 GiB, 55 ms, pure Apache-2.0, highest capability). If adding a custom streaming neural codec on phone CPUs, adopt **T-Mimi** mixed precision (last 2 layers + head FP32, 4.4 ms per 80 ms chunk on Galaxy S22).

**Scenario C: Studio-Grade Multilingual Zero-Shot Commercial Dubbing TTS** (`S3` in `E13-13`). Hard constraints: clean 4-layer commercial compliance (ruling out all Emilia NC inheritance), Seed-TTS-Eval EN WER $\le 2.20\%$, ZH CER $\le 1.30\%$; objectives: minimize EN WER, minimize ZH CER, minimize TTFA. The gate immediately eliminates NC-tainted `F5-TTS` and `Voxtral-4B-TTS` plus higher-WER `CosyVoice 2`.

Under these three base objectives, **`Qwen3-TTS-12Hz-1.7B`** (EN 1.24%, ZH 0.77%, 97 ms TTFA, Apache-2.0) and **`CosyVoice 3`** (ZH 0.71%, `test-hard` 5.83%, Apache-2.0) form the dual Pareto frontier. **`VoxCPM2` (48 kHz)** is dominated on those three axes alone, yet enters the Pareto frontier immediately once a fourth objective—"native 48 kHz broadcast bandwidth" or "ZH `SIM-o` 0.795"—is added.

For EU and Chinese commercial distribution, append pure-MIT **`AudioSeal`** neural watermarking at the pipeline exit to satisfy EU AI Act Article 50 and GB 45438-2025 disclosure mandates (detailed in Chapter 16).

**Scenario D: Privacy-Sensitive On-Premises Enterprise Meeting ASR & Diarization** (`S4` in `E13-13`). Hard constraints: on-premises zero-cloud deployment, 4-layer commercial pass, Open ASR English WER $\le 7.50\%$; objectives: minimize WER, maximize RTFx. The gate rejects cloud `GPT-4o-Transcribe` and stacks pairing legacy offline non-commercial `Sortformer v1`, while classic `Whisper-large-v3` (7.44% WER, 145.51$\times$ RTFx) is strictly dominated within the feasible set.

Three on-prem open stacks form the final Pareto frontier: **`Qwen3-ASR-1.7B`** (best 5.59% WER, bilingual + dialect versatility), **`Canary-Qwen-2.5B`** (5.63% / 418.28$\times$, `CC-BY-4.0`), and **`Parakeet-TDT-0.6B v2`** (6.05% / 3,386.02$\times$ batch throughput). For diarization, pair either commercial-clean **`Streaming Sortformer v2 / v2.1`** (`CC-BY-4.0` / `NVIDIA Open Model License`, see `L04`) or gated **`pyannote-audio`** (`3.1` MIT / `community-1` CC-BY-4.0, managing `HF_TOKEN` and BIPA/GDPR Article 9 consent), accepting via **MeetEval `cpWER`** and `MER`.

<a name="sec-13-6-3"></a>

### 13.6.3 Practitioner's Minimal Pre-Launch Acceptance Checklist Across Six System Types

The table below condenses benchmarks, objective metrics, and human/compliance audits into a drop-in pre-launch checklist for six production system categories:

| System Category | Minimal Required Benchmark Stack (2026 Converged Standard) | Core Objective & Automated Metrics | Mandatory Human & Compliance Acceptance |
|---|---|---|---|
| **ASR Speech Recognition** | Open ASR (9-set w/ `URGENT24`) + FLEURS + AMI/CHiME-8 + 4 ZH sets | Both raw & normalized **WER/CER/MER**, **cpWER**, **RTFx** | Finance/medical ITN entity spot-check + silence-loop hallucination audit |
| **Zero-Shot / Expressive TTS** | Seed-TTS-Eval + **CV3-Eval** + EmergentTTS-Eval + **InstructTTSEval** + TTSDS2 | WER/CER, **WavLM `SIM-o`**, TTSDS2, Audiobox Aesthetics (CE/PQ) | Within-panel blind **CMOS / SMOS** + `L01–L25` license + watermark audit |
| **Audio Understanding & Reasoning LALM** | MMAU-Pro + MMAR + **MMSU** + SAKURA + HalluAudio + **WildSpeech-Bench** + **IFEval-Audio** + DEAF | Tiered/multi-hop accuracy, hallucination F1, DEAF faithfulness, format retention | Text-only vs. audio ablation delta + quantized emotion-drop probe |
| **Real-Time Full-Duplex Voice Agent** | Full-Duplex-Bench v2/v3 + $\tau^3$-Voice + VoiceAgentBench + **Real-Time Audio Tool Bench** + **Audio2Tool** + **Audio MultiChallenge** + **AudioTrust** + CAVA | **TOR**, stop/response p50 & p95 latency, TS/PF, **$\mathrm{pass}^k$** | Dual-channel edge-recording independent judge + live blind test (Talk Arena) |
| **Omni AV & Long-Audio LM** | OmniBench + WorldSense + Daily-Omni + **AV-Odyssey** + **OmniVideoBench** + Video-MME (mode tagged) + OVO-Bench + BLAB / AudioMarathon / **VoiceGiraffe** (long audio) | Modality-ablation accuracy, causal proactive F1, extreme long-context QA | Never mix `w/ sub` with `w/ audio` + cross-modal hallucination review |
| **Music / SFX / SE / Spoofing / Bioacoustics** | AudioCaps + MusicCaps + SongDescriber + **URGENT 2026** + **ASVspoof 5** + **BEANS-Next** | **`fadtk` $\mathrm{FAD}_\infty$** (CLAP/EnCodec), KLD (PaSST), Audiobox Aesthetics, **Synchformer DeSync**, EER / minDCF | **MUSHRA** (hidden reference + 3.5/7 kHz low-pass anchors) + `L17–L25` audit |

> **Track B Engineering Graduation → Layer-2 Capstone Handbook [`HB-07`](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)**
>
> Completing Chapter 13 closes the core engineering track (Track B). To synthesize Chapters 9–13 into running production code—combining full-duplex orchestration, data curation, `vLLM-Omni`/`llama.cpp` quantized serving, automated `L01–L25` license gating, and Omni SFT/RLAIF—proceed directly to the three-workshop capstone [`HB-07`](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md) (Workshop 1: Sub-300 ms Voice Agent; Workshop 2: Quantized Serving & Four-Layer License Gate; Workshop 3: Omni SFT + LoRA + RLAIF).

---

<a name="sec-13-7"></a>

## 13.7 [★★ Advanced] Bradley-Terry MLE Confidence Intervals, Proxy Calibration, and Non-PSD FAD

> This advanced section serves algorithm researchers and evaluation platform builders, detailing the full statistical foundations and numerical safeguards behind live blind arenas (TTS-Arena-V2, Speech Arena, Talk Arena), proxy-metric calibration, and high-dimensional $\mathrm{FAD}_\infty$. Engineering readers may skip it on a first pass and return when building internal blind leaderboards or generative evaluation pipelines.

<a name="sec-13-7-1"></a>

### 13.7.1 Five-Step Derivation: Bradley-Terry MLE and Bootstrap 95% Confidence Intervals

**Step 1: Statistical Intuition**. Chess-style sequential online Elo suffers from a fatal flaw: shuffling the exact same match history changes the final ratings. Modern blind audio arenas (Talk Arena, Speech Arena) instead fit a **Bradley-Terry pairwise comparison model** via Maximum Likelihood Estimation (MLE) across all votes at once.

This yields order-invariant latent strengths, while non-parametric bootstrap resampling constructs 95% confidence intervals that distinguish statistically separated leaders from overlapping ties.

**Step 2: Minimal Hand-Worked Toy Example**. Consider two models ($M = 2$) competing across $N_{01} = 40$ blind matches: model 0 wins $W_{01} = 30$, model 1 wins $W_{10} = 10$.

Under zero-sum constraint $\beta_0 + \beta_1 = 0$, equating predicted and empirical win rates $\sigma(\beta_0 - \beta_1) = 30/40 = 0.75$ gives $\beta_0 - \beta_1 = \ln 3 \approx 1.098612$, so $\hat{\beta}_0 = +0.549306$ and $\hat{\beta}_1 = -0.549306$. Mapping onto the 400-point Elo scale gives $\hat{R}_0 - \hat{R}_1 = \frac{400}{\ln 10}\ln 3 \approx \mathbf{190.85}$ points (`1095.4` vs. `904.6` around anchor 1000).

**Step 3: Zero-Skip Derivation & Strict Concavity Proof**. For $M$ models with latent strength vector $\boldsymbol{\beta} = (\beta_1, \dots, \beta_M)^\top \in \mathbb{R}^M$, model $i$'s probability of beating model $j$ follows the logistic link, mapped bijectively to 400-point Elo $R_i$:

$$
P(i \succ j) = \sigma(\beta_i - \beta_j) = \frac{1}{1 + \exp\!\big(-(\beta_i - \beta_j)\big)} = \frac{1}{1 + 10^{(R_j - R_i)/400}}
\tag{13-11}
$$

Equating exponents via $10^{(R_j - R_i)/400} = \exp\!\big(\frac{\ln 10}{400}(R_j - R_i)\big)$ gives the standard Arena Elo conversion anchored at mean $R_0 = 1000$:

$$
R_i = R_0 + \frac{400}{\ln 10}\left(\beta_i - \frac{1}{M}\sum_{k=1}^{M}\beta_k\right)
\tag{13-12}
$$

Let $W_{ij}$ count wins of $i$ over $j$, $N_{ij} = W_{ij} + W_{ji}$ count total matchups, and $w_i = \sum_{j \neq i} W_{ij}$ count total wins for model $i$. With optional small ridge penalty $\lambda \ge 0$ (preventing undefeated/winless divergence to $\pm\infty$), the log-likelihood is:

$$
\ell(\boldsymbol{\beta}) = \sum_{i=1}^{M}\sum_{j \neq i} W_{ij}\,\ln \sigma(\beta_i - \beta_j) - \frac{\lambda}{2}\|\boldsymbol{\beta}\|_2^2
\tag{13-13}
$$

Using $\frac{\mathrm{d}}{\mathrm{d}z}\ln\sigma(z) = 1 - \sigma(z)$ and $\sigma(-z) = 1 - \sigma(z)$, differentiate to obtain the gradient and Hessian $\mathbf{H}$ (with $p_{ij} = \sigma(\beta_i - \beta_j)$):

$$
\begin{aligned}
\frac{\partial \ell}{\partial \beta_i} &= \sum_{j \neq i}\Big[W_{ij}\big(1 - p_{ij}\big) - W_{ji}\,p_{ij}\Big] - \lambda \beta_i = w_i - \sum_{j \neq i} N_{ij}\,p_{ij} - \lambda \beta_i, \\
H_{ii} &= -\sum_{j \neq i} N_{ij}\,p_{ij}(1 - p_{ij}) - \lambda, \qquad
H_{ij} = N_{ij}\,p_{ij}(1 - p_{ij})\quad (i \neq j)
\end{aligned}
\tag{13-14}
$$

Notice that $-\mathbf{H}$ is a weighted graph Laplacian with non-negative edge weights plus $\lambda \mathbf{I}$: for any nonzero $\mathbf{v} \in \mathbb{R}^M$, $\mathbf{v}^\top(-\mathbf{H})\mathbf{v} = \frac{1}{2}\sum_{i \neq j} N_{ij} p_{ij}(1 - p_{ij})(v_i - v_j)^2 + \lambda\|\mathbf{v}\|_2^2 \ge 0$.

Hence $\ell(\boldsymbol{\beta})$ is **strictly concave**, admitting a unique global optimum under zero-sum gauge and a strongly connected comparison graph. Setting $\lambda = 0$ gives an intuitive optimality identity $\nabla \ell(\hat{\boldsymbol{\beta}}) = \mathbf{0}$: at the MLE, each model's predicted total wins $\sum_{j \neq i} N_{ij}\hat{p}_{ij}$ equal its observed wins $w_i$.

**Step 4: Gauge-Fixed Newton Solver & Bootstrap 95% Confidence Intervals**. Because $-\mathbf{H}$ has the 1D nullspace spanned by $\mathbf{1}$ when $\lambda = 0$, adding the rank-1 gauge fix $\frac{1}{M}\mathbf{1}\mathbf{1}^\top$ lets damped Newton iterations converge to machine precision in 5–8 steps.

Resampling the $N_{\mathrm{match}}$ raw match outcomes $B$ times with replacement and refitting MLE produces $\{\hat{R}_i^{(b)}\}_{b=1}^B$, whose $\alpha/2$ and $1 - \alpha/2$ quantiles define the $(1 - \alpha)$ bootstrap confidence interval:

$$
\mathrm{CI}_{1-\alpha}(R_i) = \left[Q_{\alpha/2}\!\left(\{\hat{R}_i^{(b)}\}_{b=1}^{B}\right),\;\; Q_{1-\alpha/2}\!\left(\{\hat{R}_i^{(b)}\}_{b=1}^{B}\right)\right]
\tag{13-15}
$$

**Step 5: Numerical Verification & Connectivity Failure Boundary**. In `E13-14`'s 6-model, 600-match simulated arena, damped Newton drives gradient infinity norm to **`1.18e-14`**, yielding Elo scores `[1177.3, 1051.6, 1068.0, 980.9, 891.8, 830.4]` with 200-sample 95% CI widths of `84.8–92.8` points. The #1 model (`1177.3`) separates cleanly from #2 (`1068.0`), whereas closely matched #2 and #3 (`1068.0` vs. `1051.6`, a 16.4-point gap) overlap heavily; if the comparison graph is disconnected or a model is undefeated, ridge regularization $\lambda > 0$ is required to prevent divergence.

<a name="sec-13-7-2"></a>

### 13.7.2 Proxy-Metric Calibration Curves and Ceiling-Failure Diagnostics

Even when rapid offline iteration relies on UTMOS, SCOREQ, or Audiobox Aesthetics, every major release review should test proxy predictions $\hat{y}$ against 100–200 real blind human scores $y$ using **rank correlations**—Spearman $\rho_S$ and Kendall $\tau_a$—and inspect piecewise calibration curves.

In `E13-15` across all 8 systems, UTMOS appears reasonably correlated globally ($\rho_S = \mathbf{0.7619}$, linear calibration RMSE `0.2324`). Zooming into the crucial top-4 near-human systems (MOS `4.06–4.65`), however, an overly smooth flat TTS achieves the highest UTMOS (`4.38`) while true human speech scores only `4.18`.

Inside that top-4 tier, UTMOS collapses to $\rho_S = \mathbf{-1.0000}$ and $\tau_a = \mathbf{-1.0000}$ (total rank inversion) with RMSE worsening to **`0.3051`**, whereas distributional TTSDS2 maintains $\rho_S = \mathbf{0.9762}$ globally and **$\rho_S = +1.0000$** across the top 4. Optimizing near-human TTS solely for UTMOS systematically makes voices sound flatter and duller.

<a name="sec-13-7-3"></a>

### 13.7.3 Unbiased $\mathrm{FAD}_\infty$ Extrapolation and Non-PSD Matrix Square-Root Traps

Fréchet Audio Distance (FAD, `arXiv:1812.08466`) fits $d$-dimensional Gaussians $\mathcal{N}(\boldsymbol{\mu}_r, \boldsymbol{\Sigma}_r)$ and $\mathcal{N}(\boldsymbol{\mu}_g, \boldsymbol{\Sigma}_g)$ to reference and generated audio embeddings, computing their squared 2-Wasserstein distance:

$$
\mathrm{FAD} = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}\!\left(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g - 2\!\left(\boldsymbol{\Sigma}_r \boldsymbol{\Sigma}_g\right)^{1/2}\right)
\tag{13-16}
$$

Evaluating Eq. `(13-16)` naively triggers two traps. First is **non-PSD matrix square-root complex pollution**: although $\boldsymbol{\Sigma}_r \boldsymbol{\Sigma}_g$ shares non-negative real eigenvalues with symmetric $\mathbf{M} = \boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}$, rank deficiency ($n \le d$) or rounding error produces $-10^{-16}$ negative eigenvalues and spurious complex imaginary parts under direct asymmetric square roots.

The numerically sound remedy computes symmetric eigendecomposition for $\boldsymbol{\Sigma}_r^{1/2}$, forms $\mathbf{A} = \boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}$, explicitly symmetrizes $\mathbf{M} = \frac{1}{2}(\mathbf{A} + \mathbf{A}^\top)$, and clips eigenvalues $\lambda_k^+ = \max(\lambda_k, 0)$.

Replacing the naive square-root trace with $\sum_{k=1}^d \sqrt{\lambda_k^+}$ guarantees strictly real, non-negative output (perturbation bounds and Bures-Wasserstein proof in Appendix C §21.3).

The second trap is **`fadtk`'s (`arXiv:2311.01616`) small-sample $O(d/n)$ positive bias**: finite-sample covariance error systematically inflates raw FAD when $n$ is small. Gui et al. evaluate sample FAD across increasing subsample sizes $n_1 < n_2 < \dots < n_K$ (ideally in the $n \ge 5d$ linear regime) and regress linearly against $1/n$ to extrapolate an asymptotically unbiased $\mathrm{FAD}_\infty$ as $1/n \to 0$:

$$
\widehat{\mathrm{FAD}}(n) \approx \mathrm{FAD}_\infty + \frac{c}{n}
\tag{13-17}
$$

In `E13-16` (12-dim Gaussian ground truth $\mathrm{FAD} = \mathbf{1.2500}$), a tiny 40-sample estimate inflates to **`3.9252`** (`+2.6752` positive bias, >200% error), falling to `1.4647` at $n = 800$.

Linear extrapolation across $n \in \{100, 160, 250, 400, 800\}$ via Eq. `(13-17)` ($R^2 = \mathbf{0.9975}$) yields $\mathrm{FAD}_\infty = \mathbf{1.3058}$, slashing absolute error by 98% to **`0.0558`**. Under severe rank deficiency ($n = 8 < d = 12$), symmetric PSD clipping cleanly absorbs `-8.08e-16` floating-point negative eigenvalues and returns finite real `12.1162`.

> **Failure Boundary**: Fitting unregularized Bradley-Terry MLE on a disconnected comparison graph diverges to infinity. Extrapolating $\mathrm{FAD}_\infty$ linearly against $1/n$ inside the strongly nonlinear $n < 5d$ regime lets higher-order curvature systematically underestimate true distance.

---

<a name="sec-13-8"></a>

## 13.8 Chapter Failure-Boundary Ledger and 16 Zero-GPU Hands-On Exercises (E13-01 – E13-16)

<a name="sec-13-8-1"></a>

### 13.8.1 One-Sentence Falsifiable Failure-Boundary Ledger

Before approving any dataset, leaderboard table, scoring script, or model selection memo, verify these eight falsifiable failure boundaries:

1. **Asymmetric or unsafe text normalization corrupts WER**: Normalizing only one side—or applying English whitespace regexes to code-switched speech—can inject over 40 percentage points of fake WER onto semantically identical transcripts (always apply bilateral normalization and report MER).
2. **Speaker label permutations destroy multi-speaker WER**: Scoring multi-speaker meetings by raw channel ID without minimum-permutation search can inflate a 4% real error above 70% from a single label swap (always use MeetEval `cpWER`).
3. **Cross-panel absolute MOS comparisons fail**: Placing the same system inside weaker vs. stronger listening panels induces 0.5–0.8 points of phantom MOS drift from Range-Equalizing Bias (restrict cross-system tests to within-panel CMOS / MUSHRA or arena CIs).
4. **`SIM-r` codec coloration causes rank inversion**: Comparing generated speech against codec-resynthesized prompts inflates lossy codecs via shared $\beta_{\mathrm{col}}^2$ coloration, letting weaker codecs outscore faithful ones (compare models only via `SIM-o`).
5. **High-fidelity UTMOS inversion & Audio-LLM acoustic blindness**: Above MOS `4.1`, UTMOS rank correlation with humans can invert negative; text-dominated Audio-LLM judges suffer >80% text hijacking on audio-text conflicts and heavy first-position bias.
6. **Window-normalized RTF fabricates fake real-time**: Dividing streaming compute by window duration $D_{\mathrm{win}}$ instead of hop duration $D_{\mathrm{hop}}$ understates load by $D_{\mathrm{win}} / D_{\mathrm{hop}}$, letting stalling systems ($\mathrm{RTF}_{\mathrm{hop}} > 1$) falsely pass.
7. **Root-code license checks miss four-layer blockers**: Skipping weight, training-data inheritance (Emilia NC), or dependency layers (InsightFace NC, LiveKit lock-in, TEN non-compete) directly triggers commercial launch blocks.
8. **Small-sample FAD bias & weighted scoring mask hard constraints**: Reporting raw unextrapolated FAD below $n = 5d$ introduces >100% positive bias, while linear weighted scoring lets out-of-RAM, over-latency, or non-commercial models top candidate rankings.

<a name="sec-13-8-2"></a>

### 13.8.2 Sixteen Zero-GPU Hands-On Exercises (`E13-01` – `E13-16`)

Run the command below from the repository root to reproduce all 16 deterministic experiments (`seed=2026`) in ~0.15 s on a standard laptop CPU (core algorithms in `codes/chapters/ch13/core/wer_normalizer_traps.py`):

```bash
.venv/bin/python -m codes.chapters.ch13.chapter13_experiments
```

| Tier | Exercise Range | Core Skills & Topics |
|---|---|---|
| **Core & Foundational Exercises** | [E13-01](#e13-01)–[E13-13](#e13-13) | Edit-distance WER/CER/MER/cpWER, normalizer traps, cross-panel MOS vs. paired CMOS, `SIM-o`/`SIM-r` bias, judge bias, $\mathrm{pass}^k$, hop-normalized RTF, four-layer licenses, and Pareto selection |
| **★ Advanced & Frontier Exercises** | [E13-14](#e13-14)–[E13-16](#e13-16) | Bradley-Terry MLE and bootstrap 95% CIs, proxy calibration and near-human ceiling inversion, and unbiased $\mathrm{FAD}_\infty$ extrapolation with PSD clamping |

<a id="e13-01"></a>

#### E13-01: Minimum Edit Distance WER / CER and Unbounded Silence-Loop Hallucination

**Problem**: Using Eqs. `(13-2)`–`(13-4)`, align the reference `"we test clean speech models on real data"` against the hypothesis `"we build clean speech on real audio data"`, and find $N_{\mathrm{ref}}, N_C, N_S, N_D, N_I$, and WER. Next, compute WER when a 2-word reference (`"hello world"`) is followed by four hallucinated repeats of `"thank you"`, and compute CER on a 7-character Mandarin clip with one deletion and one insertion.

**Reference Answer**: The unique minimum-edit alignment of the 8-word pair yields 6 matches, 1 substitution (`"test"` $\to$ `"build"`), 1 deletion (`"models"`), and 1 insertion (`"audio"`). This satisfies $N_C + N_S + N_D = 6 + 1 + 1 = 8 = N_{\mathrm{ref}}$, giving $\mathrm{WER} = (1 + 1 + 1)/8 = 0.375$ (37.5%).

On the looping clip, $N_{\mathrm{ref}} = 2$ and $N_I = 8$, yielding $\mathrm{WER} = 8/2 = 4.0$ (400%). For the 7-character Mandarin sample (*jintian tianqi feichang hao* with one deleted and one inserted character), $\mathrm{CER} = 2/7 \approx 0.2857$ (28.57%). Because WER has no upper bound, a single silence hallucination can skew corpus micro-average WER; always inspect per-utterance tail errors alongside aggregate scores.

<a id="e13-02"></a>

#### E13-02: Quantifying Five Whisper Normalizer Traps and Asymmetric Mismatch

**Problem**: Evaluate a 5-sentence English suite mixing currency and spoken years, contractions and hyphens, UK/US spelling variants, percentages and thousands commas, and exactly one genuine substitution (`"Boston"` $\to$ `"Austin"`). Compare micro-average WER under raw scoring, basic lowercasing/punctuation stripping, symmetric Whisper-style normalization, and asymmetric hypothesis-only normalization, and report the resulting percentage-point gaps.

**Reference Answer**: Although only one lexical error exists across the suite, scoring mode dominates the headline number. Raw text yields 62.50% micro-WER, basic normalization yields 44.12%, and symmetric Whisper-style normalization isolates the true error at 3.03% ($1/33$). Normalizing only the hypothesis while leaving the reference untouched creates an asymmetric mismatch that spikes micro-WER to 71.88%.

The spread reaches 59.47 percentage points between raw and Whisper-normalized scoring, and 68.84 percentage points for asymmetric mismatch. Cross-model ASR comparisons must apply an identical, version-pinned normalizer to both reference and hypothesis so formatting conventions never masquerade as acoustic gains.

<a id="e13-03"></a>

#### E13-03: Code-Switched MER Versus Unsafe ASCII Regex and Pure CER

**Problem**: First compare two semantically identical Mandarin-English code-switched sentences differing only in `Python` casing and full-width versus ASCII punctuation, scoring with an unsafe ASCII-only English regex WER, punctuation-retaining raw CER, and clean MER. Second, evaluate a single English substitution (`"Whisper"` $\to$ `"WavLM"`) inside a 6-unit code-switched phrase (5 Han characters plus 1 English word) under CER versus MER.

**Reference Answer**: On the semantically identical pair, the ASCII-only regex fails to segment unspaced Han characters and retains full-width punctuation, producing a spurious 40.0% WER. Punctuation-sensitive CER reports 9.09%, whereas clean MER (character-level for CJK, word-level for Latin, normalized case/punctuation) accurately gives 0.0%.

When `"Whisper"` is substituted by `"WavLM"`, pure CER penalizes every character mismatch across the 12 non-space characters (6 edits), inflating error to 50.0%. Clean MER counts the whole English token as one of six units, giving $1/6 \approx 16.67\%$. Bilingual CJK-Latin benchmarks should standardize on MER so long loanwords are not over-penalized.

<a id="e13-04"></a>

#### E13-04: Multi-Speaker Meeting cpWER via Minimum-Permutation Search

**Problem**: Apply Eq. `(13-5)` to a 3-speaker, 25-word meeting transcript where the ASR hypothesis swaps speaker labels `spk_A` and `spk_B` across all turns and makes a single lexical substitution (`"faster"` $\to$ `"lower"`). Compare unpermuted WER against exact concatenated minimum-permutation WER (`cpWER`), and report the optimal substitution, deletion, and insertion counts.

**Reference Answer**: Scoring speakers in fixed label order forces all utterances from `spk_A` and `spk_B` to collide across tracks, inflating unpermuted WER to 72.0% and masking the system's true transcription accuracy.

Evaluating all $3! = 6$ speaker permutations maps reference speakers `spk_A`, `spk_B`, and `spk_C` onto hypothesis channels `spk_1`, `spk_0`, and `spk_2`. Total edit distance collapses to one substitution ($N_S = 1, N_D = 0, N_I = 0$), giving $\mathrm{cpWER} = 1/25 = 4.0\%$. Multi-speaker evaluations must use permutation-invariant `cpWER` to decouple arbitrary diarization IDs from recognition errors.

<a id="e13-05"></a>

#### E13-05: Red Line 1 — Cross-Panel MOS Drift Versus Within-Panel Paired CMOS

**Problem**: Consider five systems with true quality $[1.8, 2.5, 3.6, 4.3, 4.7]$ evaluated by 30 raters per panel. Place System #2 (true quality 3.6) inside a weak-anchor panel $\{0, 1, 2\}$ and inside a strong-anchor panel $\{2, 3, 4\}$. Compute its absolute MOS in both panels, the phantom cross-panel shift, and compare against within-panel paired CMOS (System #4 minus System #2) with its 95% confidence interval half-width.

**Reference Answer**: Because raters stretch subjective scores toward the $[1, 5]$ endpoints of whichever cohort they hear (Range-Equalizing Bias), System #2 tops the weak-anchor panel at MOS 3.818 yet drops to 2.989 at the bottom of the strong-anchor panel. Identical audio exhibits a phantom shift of 0.830 MOS points purely from panel composition.

By contrast, within-panel paired comparison between System #4 and System #2 produces a clean CMOS mean of $+1.345$ with a tight 95% CI half-width of $\pm 0.091$. Absolute MOS scores gathered in separate listening batches cannot be subtracted across studies; production sign-off requires shared-panel CMOS, MUSHRA, or blind arenas.

<a id="e13-06"></a>

#### E13-06: Red Line 2A — `SIM-o` Versus `SIM-r` Coloration Inflation and Rank Inversion

**Problem**: Simulate 120 utterances on a 64-dimensional unit hypersphere per Eqs. `(13-6)`–`(13-7)` with noise standard deviation $0.06$. Compare faithful Codec A ($\alpha = 0.95, \gamma = 0.78, \eta = 0.60, \beta_{\mathrm{col}} = 0.10$) against heavily colored Codec B ($\alpha = 0.72, \gamma = 0.66, \eta = 0.55, \beta_{\mathrm{col}} = 0.68$). Report mean `SIM-o` and `SIM-r`, compute Codec B's analytical coloration bias, and check for rank inversion.

**Reference Answer**: Measured against raw prompts, faithful Codec A achieves $\mathrm{SIM\text{-}o} = 0.7867$, decisively beating colored Codec B at $\mathrm{SIM\text{-}o} = 0.6019$. Switching the reference to each codec's own resynthesized prompt barely moves Codec A ($\mathrm{SIM\text{-}r} = 0.7911$), yet lifts Codec B to $0.8609$ because shared coloration $\beta_{\mathrm{col}}\mathbf{c}$ injects $+\beta_{\mathrm{col}}^2$ into the cosine numerator.

The closed-form bias for Codec B from Eqs. `(13-6)`–`(13-7)` equals $+0.2617$, confirming that `SIM-r` reverses the true system ranking in favor of the more distorted codec. Cross-codec and cross-model voice-cloning leaderboards must report `SIM-o` against unmodified original prompts.

<a id="e13-07"></a>

#### E13-07: Red Line 2B — DEAF Acoustic Blindness and AudioJudge Order-Flip Bias

**Problem**: Audit an Audio-LLM judge across 200 simulated trials along two red-line axes: (1) a DEAF audio-text conflict probe with text dominance weight $w_{\mathrm{text}} = 0.68$, finding acoustic faithfulness and text hijack rate; (2) a pairwise A/B judge with first-slot primacy bias $0.42$, computing one-way first-slot rate, one-way accuracy, $(A, B) \leftrightarrow (B, A)$ flip rate, and swapped-consensus accuracy.

**Reference Answer**: Under text dominance ($w_{\mathrm{text}} = 0.68 > 0.5$), the judge follows genuine acoustic evidence on only 16.0% (0.16) of conflict trials while being hijacked by contradictory transcripts on 84.0% (0.84), confirming severe acoustic blindness.

In one-way pairwise judging, the judge favors the first slot 74.0% (0.74) of the time, lowering raw accuracy to 71.0% (0.71). Re-evaluating every pair in reversed order reveals an order-flip rate of 52.0% (0.52); discarding inconsistent flips as ties raises accuracy on the consistent subset to 100.0% (1.0). Automated audio judges require mandatory order-swapping and conflict-probe checks.

<a id="e13-08"></a>

#### E13-08: Enterprise Multi-Turn $\mathrm{pass}^k$ Decay and JSON Schema Collapse

**Problem**: Using Eq. `(13-8)` ($\mathrm{pass}^k = p^k$), compute 4-turn reliability $\mathrm{pass}^4$ for a text backbone ($p = 0.85$), a frontier real-time voice model ($p = 0.796$), and a mid-tier full-duplex model ($p = 0.38$), plus 8-turn $\mathrm{pass}^8$ for the frontier voice model. Also compute the retention ratio from tool selection (99.75%) to valid JSON parameter filling (0.51%) reported for `Qwen2.5-Omni 7B` on VoiceAgentBench.

**Reference Answer**: Compounding single-turn probabilities over $k = 4$ turns drops text reliability to $0.85^4 = 0.5220$ (52.20%), frontier voice to $0.796^4 = 0.4015$ (40.15%), and mid-tier full-duplex voice to $0.38^4 = 0.0209$ (2.09%). Extending to $k = 8$ turns pushes even frontier voice down to $0.796^8 = 0.1612$ (16.12%).

For structured tool execution, `Qwen2.5-Omni 7B` retains only $0.51 / 99.75 = 0.00511$ (0.511%) of its tool-selection accuracy when filling valid JSON schemas. Production voice agents therefore require grammar-constrained decoding and explicit state-machine recovery rather than extrapolating single-turn accuracy to enterprise SLAs.

<a id="e13-09"></a>

#### E13-09: Red Line 3 — Streaming Lookahead and Hop-Normalized RTF Audit

**Problem**: Audit a sliding-window model with hop $D_{\mathrm{hop}} = 80\,\mathrm{ms}$, receptive-field window $D_{\mathrm{win}} = 320\,\mathrm{ms}$ (4x overlap), single-stream compute $65\,\mathrm{ms}$, 2-frame lookahead, and contention slope $0.08$. Using Eq. `(13-1)`, compute single-stream $\mathrm{RTF}_{\mathrm{hop}}$, algorithmic latency, and strict causality; repeat at 6-stream concurrency against deceptive window-normalized $\mathrm{RTF}_{\mathrm{win}}$; and compare with strictly causal T-Mimi ($4.4\,\mathrm{ms}$ compute, zero lookahead, $D_{\mathrm{hop}} = D_{\mathrm{win}} = 80\,\mathrm{ms}$).

**Reference Answer**: At concurrency 1, the sliding-window model achieves $\mathrm{RTF}_{\mathrm{hop}} = 65/80 = 0.8125 < 1$, but 2 future lookahead frames incur $80 \times (1 + 2) = 240.0\,\mathrm{ms}$ algorithmic latency, so it is quasi-streaming rather than strictly causal.

At concurrency 6, contention increases effective per-hop compute to $65 \times (1 + 0.08 \times 5) = 91.0\,\mathrm{ms}$, pushing true $\mathrm{RTF}_{\mathrm{hop}} = 91/80 = 1.1375 > 1$ into unbounded queue backlog. Dividing mistakenly by $D_{\mathrm{win}} = 320\,\mathrm{ms}$ reports a deceptive $0.2844$, falsely certifying real-time safety. Strictly causal T-Mimi needs zero lookahead and attains $\mathrm{RTF}_{\mathrm{hop}} = 4.4/80 = 0.055$. Always normalize streaming RTF by new-audio hop $D_{\mathrm{hop}}$ under target concurrency.

<a id="e13-10"></a>

#### E13-10: Four-Layer Commercial License Gate Audit Across Eight Open Stacks

**Problem**: Under a commercial cloud Pipecat policy (USD 2M ARR), apply Eq. `(13-9)` across Code × Weights × Training-Data Inheritance × Embedded Dependencies to audit eight stacks: `Qwen2.5-Omni-7B`, `Qwen2.5-Omni-3B`, `F5-TTS`, `Qwen3-TTS-12Hz + AudioSeal`, `livekit-turn-detector + silero-vad`, `pipecat-smart-turn-v3 + silero-vad`, `LivePortrait`, and `NeMo-Parakeet-TDT-0.6B-v2 + NeMo-Sortformer`. Identify blocked versus shippable stacks and each root blocker.

**Reference Answer**: Strictest-layer propagation blocks 5 stacks and clears 3 for commercial launch. The 5 blocked stacks are `Qwen2.5-Omni-3B` (non-commercial research weights), `F5-TTS` (CC-BY-NC-4.0 weights and Emilia data inheritance), `livekit-turn-detector` inside Pipecat (LiveKit Agents framework lock-in), `LivePortrait` (embedded InsightFace non-commercial dependency), and `Parakeet + Sortformer` (CC-BY-NC-4.0 Sortformer weights).

The 3 shippable stacks are `Qwen2.5-Omni-7B` (full Apache-2.0), `Qwen3-TTS-12Hz + AudioSeal` (Apache-2.0 + MIT), and `pipecat-smart-turn-v3 + silero-vad` (BSD-2-Clause + MIT). A single non-commercial or lock-in clause on any layer blocks the entire pipeline.

<a id="e13-11"></a>

#### E13-11: License Policy Boundary Sweep Across Edge, Revenue, and Strict OSI

**Problem**: Test how deployment-policy thresholds flip component verdicts across four boundaries: (1) commercial on-device edge comparing `TEN-VAD` vs. `silero-vad`; (2) `LTX-2` (USD 10M ARR cap) at USD 3M startup ARR vs. USD 25M enterprise ARR; (3) strict OSI-only policy rejecting custom AUPs comparing `Gemma 3n` vs. `Gemma 4`; and (4) moving `livekit-turn-detector` back inside the LiveKit Agents runtime.

**Reference Answer**: Each boundary triggers a sharp verdict transition. On-device edge blocks `TEN-VAD` due to its anti-compete and no-edge clauses while passing MIT-licensed `silero-vad`. `LTX-2` receives `WARN` at USD 3M ARR (revenue tracking required) and flips to `BLOCK` once ARR exceeds USD 10M at USD 25M.

Under a strict OSI-only enterprise rule, `Gemma 3n` is `BLOCK` due to its custom AUP, whereas Apache-2.0 `Gemma 4` scores `PASS`. Finally, `livekit-turn-detector` relaxes from `BLOCK` to `WARN` (noting runtime lock-in) inside LiveKit Agents. License clearance is a dynamic function of revenue, hosting surface, and legal policy rather than a static badge.

<a id="e13-12"></a>

#### E13-12: Hard-Constraint Pareto Selection — Support Agent (S1) and Offline Edge (S2)

**Problem**: Apply Eq. `(13-10)` to six candidates each in Scenario S1 (commercial, $\mathrm{TTFA} \le 400\,\mathrm{ms}$, cost $\le \mathrm{USD}\,0.08/\mathrm{min}$, task score $\ge 70.0$; minimize TTFA and cost, maximize score) and Scenario S2 (commercial, offline, RAM $\le 3.0\,\mathrm{GiB}$, chunk $\le 100\,\mathrm{ms}$; minimize RAM and chunk, maximize quality). List pruned candidates and the exact Pareto frontier for each scenario.

**Reference Answer**: In Scenario S1, hard gates prune 3 candidates: `gpt-realtime-2.1-uncached` (USD 0.152/min exceeds cost cap), `Cascaded-PSTN-Standard` (580 ms exceeds latency cap), and `Freeze-Omni-Local` (non-commercial and 68.0 score). The 3 remaining feasible systems are mutually non-dominated and form the Pareto frontier: `gemini-4-live`, `gpt-live-1.1`, and `SelfHost-vLLM-Omni-FP8`.

In Scenario S2, hard gates prune 3 candidates: `MiniCPM-o-4.5-Q4` (6.5 GiB exceeds RAM cap), `Qwen2.5-Omni-3B-Mobile` (non-commercial), and `Cloud-Gemini-Live` (requires cloud and exceeds chunk cap). The 3 surviving stacks form the edge Pareto frontier: `Gemma-3n-E2B-LiteRT`, `Gemma-4-Edge-INT4`, and `Sherpa-Parakeet+Kokoro82M`. Gating before ranking prevents unshippable models from winning via scalar score weighting.

<a id="e13-13"></a>

#### E13-13: Hard-Constraint Pareto Selection — Studio TTS (S3) and On-Prem Meeting ASR (S4)

**Problem**: Apply Eq. `(13-10)` to six candidates each in Scenario S3 (commercial, EN WER $\le 2.20\%$, ZH CER $\le 1.30\%$; minimize EN WER, ZH CER, and TTFA) and Scenario S4 (commercial, on-premise, Open ASR WER $\le 7.50\%$; minimize WER, maximize RTFx). Distinguish hard-constraint rejections, dominated feasible models, and the exact Pareto frontier.

**Reference Answer**: Scenario S3 rejects 3 systems: `F5-TTS-Emilia` and `Voxtral-4B-TTS` fail commercial licensing, while `CosyVoice-2` exceeds both WER and CER limits. Among the 3 feasible models, `Qwen3-TTS-12Hz-1.7B` and `CosyVoice-3-RL` form the 3D Pareto frontier; `VoxCPM2-48kHz` is strictly dominated across all three axes and joins the frontier only when 48 kHz bandwidth is explicitly added as a fourth objective.

Scenario S4 rejects 2 systems: `Parakeet-v2+Sortformer-NC` (non-commercial) and `GPT-4o-Transcribe-Cloud` (not on-premise). Of the 4 feasible pipelines, `Qwen3-ASR-1.7B`, `Canary-Qwen-2.5B`, and `Parakeet-TDT-0.6B-v2` (each paired with MIT Pyannote) define the accuracy-throughput frontier, while `Whisper-large-v3+Pyannote-MIT` is dominated in both WER and RTFx.

<a id="e13-14"></a>

#### E13-14: ★ Bradley-Terry MLE and 200-Resample Bootstrap 95% Confidence Intervals

**Problem**: Solve Eqs. `(13-11)`–`(13-15)` on a 6-model, 600-match blind arena (40 matches per pair, true strengths $\boldsymbol{\beta} = [1.10, 0.42, 0.35, -0.15, -0.62, -1.10]$ with Models 1 and 2 intentionally close). Report the unregularized damped-Newton MLE gradient infinity norm, the 6 Elo estimates, their 200-resample bootstrap 95% CI widths, and whether Rank #1 vs. #2 and Rank #2 vs. #3 are statistically separated.

**Reference Answer**: Damped Newton converges to the zero-sum global optimum with centered gradient infinity norm $1.18 \times 10^{-14}$, confirming KKT first-order optimality. Estimated Elo scores by model index are $[1177.3, 1051.6, 1068.0, 980.9, 891.8, 830.4]$ (finite-sample noise edges Model 2 slightly ahead of Model 1), with 95% bootstrap CI widths of $[91.0, 84.8, 84.8, 92.8, 88.9, 89.2]$.

Interval overlap checks confirm that Rank #1 (1177.3) is statistically separated from Rank #2 (1068.0), whereas Rank #2 (1068.0) and Rank #3 (1051.6) differ by just 16.4 points with heavily overlapping CIs and cannot be declared significantly ordered. Leaderboards without bootstrap CIs routinely over-interpret sampling noise as model superiority.

<a id="e13-15"></a>

#### E13-15: ★ Proxy-Metric Calibration and Near-Human Ceiling Rank Inversion

**Problem**: Across an 8-system cohort spanning human blind MOS from 2.45 to 4.65, compare full-cohort Spearman rank correlation $\rho_S$ of neural proxy UTMOS versus multi-axis TTSDS2 against human MOS, plus linear calibration RMSE for UTMOS. Repeat rank correlation ($\rho_S$ and Kendall $\tau_a$) and RMSE on the top-4 near-human subset (MOS 4.06–4.65), and explain the failure mechanism.

**Reference Answer**: Across all 8 systems, UTMOS exhibits a moderate global correlation ($\rho_S = 0.7619$, linear calibration RMSE 0.2324), while multi-axis TTSDS2 reaches $\rho_S = 0.9762$.

Inside the top-4 near-human ceiling regime (MOS 4.06–4.65), an over-smoothed monotone system games UTMOS to 4.38 despite scoring only 4.06 with humans, whereas expressive human reference audio scores 4.18 on UTMOS yet 4.65 with humans. UTMOS completely inverts to $\rho_S = -1.0$ and $\tau_a = -1.0$ (RMSE degrades to 0.3051), while TTSDS2 holds $\rho_S = 1.0$. Optimizing RL policies directly against single-axis UTMOS near the quality ceiling induces reward hacking.

<a id="e13-16"></a>

#### E13-16: ★ Unbiased $\mathrm{FAD}_\infty$ Extrapolation and Rank-Deficient PSD Clamping

**Problem**: In $d = 12$ dimensions, let reference embeddings follow $\mathcal{N}(\mathbf{0}, \mathbf{I}_{12})$ and generated embeddings shift the first 4 coordinates by $\mu = 0.5$ with standard deviation $\sigma = 1.25$. Derive exact $\mathrm{FAD}_{\mathrm{true}}$ via Eq. `(13-16)`, compare finite-sample raw FAD at $n = 40$ and $n = 800$, apply Eq. `(13-17)` ($1/n \to 0$) across $n \in \{100, 160, 250, 400, 800\}$, and test PSD clamping when $n = 8 < d$.

**Reference Answer**: Exact closed-form evaluation yields $\mathrm{FAD}_{\mathrm{true}} = 4(0.5)^2 + 4(1 - 1.25)^2 = 1.00 + 0.25 = 1.2500$. Finite-sample covariance estimation induces severe positive bias: raw FAD averages $3.9252$ at $n = 40$ (bias $+2.6752$, over 214% above truth) and still sits at $1.4647$ at $n = 800$. Linear extrapolation against $1/n$ recovers $\mathrm{FAD}_\infty = 1.3058$, cutting absolute error to $0.0558$ with $R^2 = 0.9975$.

In the rank-deficient regime ($n = 8 < d = 12$), symmetric matrix product $\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}$ exhibits tiny negative roundoff eigenvalues down to $-8.08 \times 10^{-16}$. Clamping eigenvalues at zero yields a clean real score of $12.1162$, preventing spurious imaginary parts or solver crashes.

---

## Primary Sources & Further Reading

1. **Evaluation Contamination, Data Provenance & Licensed Corpora**: Panayotov, V. et al. (2015), *LibriSpeech*, IEEE ICASSP; Ardila, R. et al. (2020), *Common Voice* ([arXiv:1912.06670](https://arxiv.org/abs/1912.06670)); Galvez, D. et al. (2021), *The People's Speech* ([arXiv:2111.09344](https://arxiv.org/abs/2111.09344)); Mei, X. et al. (2023), *WavCaps* ([arXiv:2303.17395](https://arxiv.org/abs/2303.17395)); He, H. et al. (2024/2025), *Emilia & Emilia-YODAS* ([arXiv:2407.05361](https://arxiv.org/abs/2407.05361), [arXiv:2501.15907](https://arxiv.org/abs/2501.15907)); Koluguri, N. R. et al. (2025), *Granary* ([arXiv:2505.13404](https://arxiv.org/abs/2505.13404)); Agrawal, V. et al. (2025), *Seamless Interaction* ([arXiv:2506.22554](https://arxiv.org/abs/2506.22554)); Bai, B. et al. (2025), *SynParaSpeech* ([arXiv:2509.14946](https://arxiv.org/abs/2509.14946)); Nakata, W. et al. (2026), *DuplexChat* ([arXiv:2607.04941](https://arxiv.org/abs/2607.04941)); Chen, W. et al. (2026), *YODAS v3* ([arXiv:2609.29448](https://arxiv.org/abs/2609.29448)); Ni, Q. et al. (2026), *Emilia2* ([arXiv:2611.13614](https://arxiv.org/abs/2611.13614)); Medennikov, I. et al. (2025), *Streaming Sortformer* ([arXiv:2507.18446](https://arxiv.org/abs/2507.18446)); Liu, S. et al. (2024), *Zero-shot Voice Conversion with Diffusion Transformers (Seed-VC)* ([arXiv:2411.09943](https://arxiv.org/abs/2411.09943)).
2. **ASR, TTS & Neural Audio Codec Benchmarks**: Srivastav, V. et al. (2025), *Open ASR Leaderboard* ([arXiv:2510.06961](https://arxiv.org/abs/2510.06961)); Xu, K.-T. et al. (2025/2026), *FireRedASR & FireRedASR2S* ([arXiv:2501.14350](https://arxiv.org/abs/2501.14350), [arXiv:2603.10420](https://arxiv.org/abs/2603.10420)); Shi, X. et al. (2026), *Qwen3-ASR* ([arXiv:2601.21337](https://arxiv.org/abs/2601.21337)); Kingsbury, B. et al. (2026), *Design of the IBM Granite 5.0 TurboCTC ASR Model* ([arXiv:2609.20104](https://arxiv.org/abs/2609.20104)); Anastassiou, P. et al. (2024), *Seed-TTS* ([arXiv:2406.02430](https://arxiv.org/abs/2406.02430)); Minixhofer, C. et al. (2024/2025), *TTSDS & TTSDS2* ([arXiv:2407.12707](https://arxiv.org/abs/2407.12707), [arXiv:2506.19441](https://arxiv.org/abs/2506.19441)); Du, Z. et al. (2025), *CosyVoice 3 (CV3-Eval)* ([arXiv:2505.17589](https://arxiv.org/abs/2505.17589)); Manku, R. R. et al. (2025), *EmergentTTS-Eval* ([arXiv:2505.23009](https://arxiv.org/abs/2505.23009)); Huang, K. et al. (2025), *InstructTTSEval* ([arXiv:2506.16381](https://arxiv.org/abs/2506.16381)); Hu, H. et al. (2026), *Qwen3-TTS* ([arXiv:2601.15621](https://arxiv.org/abs/2601.15621)); Liao, S. et al. (2026), *Fish Audio S2* ([arXiv:2603.08823](https://arxiv.org/abs/2603.08823)); Mistral AI (2026), *Voxtral TTS* ([arXiv:2603.25551](https://arxiv.org/abs/2603.25551)); Seo, D. et al. (2026), *Chatterbox-Flash* ([arXiv:2605.30748](https://arxiv.org/abs/2605.30748)); Zhou, Y. et al. (2026), *VoxCPM2* ([arXiv:2606.06928](https://arxiv.org/abs/2606.06928)); Xin, D. et al. (2024), *BigCodec* ([arXiv:2409.05377](https://arxiv.org/abs/2409.05377)); Défossez, A. et al. (2024), *Moshi & Mimi* ([arXiv:2410.00037](https://arxiv.org/abs/2410.00037)); Ye, Z. et al. (2025), *Llasa* ([arXiv:2502.04128](https://arxiv.org/abs/2502.04128)); Della Libera, L. et al. (2025/2026), *FocalCodec, FocalCodec-Stream & ZipCodec* ([arXiv:2502.04465](https://arxiv.org/abs/2502.04465), [arXiv:2509.16195](https://arxiv.org/abs/2509.16195), [arXiv:2609.11642](https://arxiv.org/abs/2609.11642)); Wang, Y. et al. (2025), *TaDiCodec* ([arXiv:2508.16790](https://arxiv.org/abs/2508.16790)); Julian, H. et al. (2025), *Finite Scalar Quantization (NeuCodec)* ([arXiv:2509.09550](https://arxiv.org/abs/2509.09550)); Wu, H. et al. (2026), *T-Mimi* ([arXiv:2601.20094](https://arxiv.org/abs/2601.20094)); Gong, Y. et al. (2026), *MOSS-Audio-Tokenizer* ([arXiv:2602.10934](https://arxiv.org/abs/2602.10934)).
3. **Audio Understanding, Paralinguistics, Hallucination, Instruction Following & Reasoning Benchmarks**: Ao, J. et al. (2024), *SD-Eval* ([arXiv:2406.13340](https://arxiv.org/abs/2406.13340)); Chen, Y. et al. (2024), *VoiceBench* ([arXiv:2410.17196](https://arxiv.org/abs/2410.17196)); Sakshi, S. et al. (2024), *MMAU* ([arXiv:2410.19168](https://arxiv.org/abs/2410.19168)); Huang, C.-y. et al. (2024), *Dynamic-SUPERB Phase-2* ([arXiv:2411.05361](https://arxiv.org/abs/2411.05361)); Cui, W. et al. (2025), *VoxEval* ([arXiv:2501.04962](https://arxiv.org/abs/2501.04962)); Yan, R. et al. (2025), *URO-Bench* ([arXiv:2502.17810](https://arxiv.org/abs/2502.17810)); Microsoft (2025), *Phi-4-Mini* ([arXiv:2503.01743](https://arxiv.org/abs/2503.01743)); Jiang, F. et al. (2025), *S2S-Arena* ([arXiv:2503.05085](https://arxiv.org/abs/2503.05085)); Ma, Z. et al. (2025), *MMAR* ([arXiv:2505.13032](https://arxiv.org/abs/2505.13032)); Yang, C.-K. et al. (2025), *SAKURA* ([arXiv:2505.13237](https://arxiv.org/abs/2505.13237)); Gao, Y. et al. (2025), *IFEval-Audio* ([arXiv:2505.16774](https://arxiv.org/abs/2505.16774)); Lu, K.-H. et al. (2025), *Speech-IFEval* ([arXiv:2505.19037](https://arxiv.org/abs/2505.19037)); Wang, D. et al. (2025), *MMSU* ([arXiv:2506.04779](https://arxiv.org/abs/2506.04779)); Zhang, L. et al. (2025), *WildSpeech-Bench* ([arXiv:2506.21875](https://arxiv.org/abs/2506.21875)); Goel, A. et al. (2025), *Audio Flamingo 3* ([arXiv:2507.08128](https://arxiv.org/abs/2507.08128)); Dinkel, H. et al. (2025), *MiDashengLM* ([arXiv:2508.03983](https://arxiv.org/abs/2508.03983)); Kumar, S. et al. (2025), *MMAU-Pro* ([arXiv:2508.13992](https://arxiv.org/abs/2508.13992)); Xu, J. et al. (2025), *Qwen3-Omni* ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765)); Tian, F. et al. (2025), *Step-Audio-R1* ([arXiv:2511.15848](https://arxiv.org/abs/2511.15848)); Tongyi Fun Team (2025), *Fun-Audio-Chat* ([arXiv:2512.20156](https://arxiv.org/abs/2512.20156)); Ghosh, S. et al. (2026), *Audio Flamingo Next* ([arXiv:2604.10905](https://arxiv.org/abs/2604.10905)); Qwen Team (2026), *Qwen3.5-Omni & Qwen3.8-Omni* ([arXiv:2604.15804](https://arxiv.org/abs/2604.15804), [arXiv:2609.25611](https://arxiv.org/abs/2609.25611)); Zhao, F. et al. (2026), *HalluAudio* ([arXiv:2604.19300](https://arxiv.org/abs/2604.19300)); Zhang, Y. et al. (2026), *Step-Audio-R1.5* ([arXiv:2604.25719](https://arxiv.org/abs/2604.25719)).
4. **Full-Duplex Dialogue, Voice Agent Tool-Use & Trustworthiness Benchmarks**: Li, M. et al. (2025), *Mind the Gap!* ([arXiv:2502.15919](https://arxiv.org/abs/2502.15919)) & SALT-NLP *CAVA* (`github.com/SALT-NLP/CAVA`); Lin, G.-T. et al. (2025/2026), *Full-Duplex-Bench v1/v1.5/v2/v3* ([arXiv:2503.04721](https://arxiv.org/abs/2503.04721), [arXiv:2507.23159](https://arxiv.org/abs/2507.23159), [arXiv:2510.07838](https://arxiv.org/abs/2510.07838), [arXiv:2604.04847](https://arxiv.org/abs/2604.04847)); Li, K. et al. (2025), *AudioTrust* ([arXiv:2505.16211](https://arxiv.org/abs/2505.16211)); Peng, Z. et al. (2025), *JALMBench* ([arXiv:2505.17568](https://arxiv.org/abs/2505.17568)); Jain, D. et al. (2025), *VoiceAgentBench* ([arXiv:2510.07978](https://arxiv.org/abs/2510.07978)); Yang, Y. et al. (2025), *SALMONN-Guard & SACRED-Bench* ([arXiv:2511.10222](https://arxiv.org/abs/2511.10222)); Gosai, A. et al. (2025), *Audio MultiChallenge* ([arXiv:2512.14865](https://arxiv.org/abs/2512.14865)); Ray, S. et al. (2026), *$\tau$-Voice* ([arXiv:2603.13686](https://arxiv.org/abs/2603.13686)); Kang, M. et al. (2026), *AudioGuard & AudioSafetyBench* ([arXiv:2604.08867](https://arxiv.org/abs/2604.08867)); Pahwa, R. et al. (2026), *Audio2Tool* ([arXiv:2604.22821](https://arxiv.org/abs/2604.22821)).
5. **Omni Audio-Visual, Extreme Long-Context, Generation, Enhancement, Spoofing & Bioacoustics**: Fu, C. et al. (2024), *Video-MME* ([arXiv:2405.21075](https://arxiv.org/abs/2405.21075)); Li, Y. et al. (2024), *OmniBench* ([arXiv:2409.15272](https://arxiv.org/abs/2409.15272)); Gong, K. et al. (2024), *AV-Odyssey Bench* ([arXiv:2412.02611](https://arxiv.org/abs/2412.02611)); Li, Y. et al. (2025), *OVO-Bench* ([arXiv:2501.05510](https://arxiv.org/abs/2501.05510)); Hong, J. et al. (2025), *WorldSense* ([arXiv:2502.04326](https://arxiv.org/abs/2502.04326)); Ahia, O. et al. (2025), *BLAB* ([arXiv:2505.03054](https://arxiv.org/abs/2505.03054)); Zhou, Z. et al. (2025), *Daily-Omni* ([arXiv:2505.17862](https://arxiv.org/abs/2505.17862)); He, P. et al. (2025), *AudioMarathon* ([arXiv:2510.07293](https://arxiv.org/abs/2510.07293)); Li, C. et al. (2025), *OmniVideoBench* ([arXiv:2510.10689](https://arxiv.org/abs/2510.10689)); Ye, J. et al. (2026), *VoiceGiraffe: Extreme Long-Context Audio-Language Understanding* ([arXiv:2605.27976](https://arxiv.org/abs/2605.27976)); Cheng, H. K. et al. (2024), *MMAudio* ([arXiv:2412.15322](https://arxiv.org/abs/2412.15322)); Tian, Z. et al. (2025), *AudioX* ([arXiv:2503.10522](https://arxiv.org/abs/2503.10522)); Wang, J. et al. (2025), *Kling-Foley* ([arXiv:2506.19774](https://arxiv.org/abs/2506.19774)); Liu, H. et al. (2025), *ThinkSound* ([arXiv:2506.21448](https://arxiv.org/abs/2506.21448)); Shan, S. et al. (2025), *HunyuanVideo-Foley* ([arXiv:2508.16930](https://arxiv.org/abs/2508.16930)); Jiang, Y. et al. (2025), *DiffRhythm 2* ([arXiv:2510.22950](https://arxiv.org/abs/2510.22950)); Gong, J. et al. (2026), *ACE-Step 1.5* ([arXiv:2602.00744](https://arxiv.org/abs/2602.00744)); Yuan, R. et al. (2026), *YuE2* ([arXiv:2609.33757](https://arxiv.org/abs/2609.33757)); Zhao, S. et al. (2023), *MossFormer2* ([arXiv:2312.11825](https://arxiv.org/abs/2312.11825)); Zhang, J. et al. (2025), *AnyEnhance* ([arXiv:2501.15417](https://arxiv.org/abs/2501.15417)); Shi, B. et al. (2025), *SAM Audio* ([arXiv:2512.18099](https://arxiv.org/abs/2512.18099)); Li, C. et al. (2026), *ICASSP 2026 URGENT Speech Enhancement Challenge* ([arXiv:2601.13531](https://arxiv.org/abs/2601.13531)); Rong, X. et al. (2026), *UniPASE* ([arXiv:2604.14606](https://arxiv.org/abs/2604.14606)); Wang, X. et al. (2024/2026), *ASVspoof 5* ([arXiv:2408.08739](https://arxiv.org/abs/2408.08739), [arXiv:2601.03944](https://arxiv.org/abs/2601.03944)); Plachouras, C. et al. (2026), *BEANS-Next and ROOTS* ([arXiv:2610.10663](https://arxiv.org/abs/2610.10663)).
6. **Evaluation Red-Line Audits, Proxy Metrics, Statistical Methods & Quantization Probes**: Kilgour, K. et al. (2019), *Fréchet Audio Distance* ([arXiv:1812.08466](https://arxiv.org/abs/1812.08466)); Mittag, G. et al. (2021), *NISQA* ([arXiv:2104.09494](https://arxiv.org/abs/2104.09494)); Reddy, C. K. A. et al. (2021), *DNSMOS P.835* ([arXiv:2110.01763](https://arxiv.org/abs/2110.01763)); Gui, A. et al. (2024), *Adapting Fréchet Audio Distance for Generative Music Evaluation (`fadtk`)* ([arXiv:2311.01616](https://arxiv.org/abs/2311.01616)); Iashin, V. et al. (2024), *Synchformer* ([arXiv:2401.16423](https://arxiv.org/abs/2401.16423)); Baba, K. et al. (2024), *UTMOSv2 (VoiceMOS 2024 T05)* ([arXiv:2409.09305](https://arxiv.org/abs/2409.09305)); Ragano, A. et al. (2024), *SCOREQ* ([arXiv:2410.06675](https://arxiv.org/abs/2410.06675)); Tjandra, A. et al. (2025), *Meta Audiobox Aesthetics* ([arXiv:2502.05139](https://arxiv.org/abs/2502.05139)); Manakul, P. et al. (2025), *AudioJudge* ([arXiv:2507.12705](https://arxiv.org/abs/2507.12705)); Ivry, A. et al. (2026), *LALM-as-a-Judge* ([arXiv:2602.04796](https://arxiv.org/abs/2602.04796)); Xiong, J. et al. (2026), *DEAF* ([arXiv:2603.18048](https://arxiv.org/abs/2603.18048)); Osakuade, O. & King, S. (2026), *Lexical Tone is Hard to Quantize* ([arXiv:2604.07467](https://arxiv.org/abs/2604.07467)); Jeon, J., Jwa, S., & Lee, J. (2026), *ParaPairAudioBench: Paralinguistic Pairwise Audio Benchmark for LALM-as-a-Judge* ([arXiv:2606.24648](https://arxiv.org/abs/2606.24648)); Geng, M. et al. (2026), *Text Scores Do Not Establish Performance on Lexically Non-Diagnostic Speech Tasks: A Qwen2-Audio Quantization Case Study* ([arXiv:2609.26823](https://arxiv.org/abs/2609.26823)).
