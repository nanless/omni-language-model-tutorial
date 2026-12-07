# Chapter 13: Datasets, Quantitative Benchmarks, Evaluation Red Lines, and System Selection Acceptance

🌐 [简体中文](../chapters/13_evaluation-benchmarks-selection.md) ｜ **English**

> **Prerequisites & Dual-Track Reading Guide**: This chapter belongs to **Gate 1A + 2b**. Readers should know Chapter 0's basic probability, linear algebra, and information theory, plus Chapters 3–12's core pipelines across codecs, ASR, TTS, full-duplex dialogue, and streaming deployment. This chapter serves as the book's **Single Source of Truth (SSOT)** for corpus ecosystems, quantitative SOTA leaderboards, evaluation red lines, four-layer license auditing, and production acceptance. Under our dual-track design, **§13.1–§13.6** form the required engineering core; on a first read you may skip `[★★ Advanced]` **§13.7** (Bradley-Terry MLE confidence intervals, proxy calibration curves, and non-PSD FAD computation). All pure-NumPy, zero-GPU verification code resides in [`chapter13_experiments.py`](../codes/chapters/ch13/chapter13_experiments.py), and the timestamp-isolated December 2026 benchmark and pricing snapshot is archived in [`2026-12.json`](../reports/snapshots/2026-12.json).

Across the previous twelve chapters, we unpacked acoustic front-ends, neural codecs, omni backbones, speech recognition and synthesis, general audio reasoning, full-duplex dialogue, post-training alignment, and streaming deployment. When an engineering team prepares to ship a speech or omni system to production, the hardest question is rarely "can we run a demo?"

Instead, three harsher realities take over: which corpora to train and evaluate on, how to separate genuine leaderboard gains from protocol artifacts, and how to make defensible selection decisions under four hard constraints—latency, cost, accuracy, and legal compliance.

In speech and audio AI, distorted evaluation is worse than no evaluation at all. A word error rate table that omits text-normalization rules can erase several percentage points of real formatting errors overnight. An absolute Mean Opinion Score (MOS) stitched across different listening panels may reflect nothing more than listener anchor drift, while a zero-shot TTS checkpoint under a permissive code license may legally block commercial launch due to inherited training-data clauses.

This chapter follows a seven-step arc: **data foundation → evaluation red lines → metric mathematics → apples-to-apples leaderboards → four-layer licensing → Pareto selection → statistical depth**. By the end, you will be able to audit December 2026 speech and omni leaderboards critically and apply a reproducible, falsifiable acceptance framework to choose compliant, Pareto-optimal stacks.

---

<a name="sec-13-1"></a>

## 13.1 Corpus Ecosystem Overview and Top-15 Authoritative Datasets

<a name="sec-13-1-1"></a>

### 13.1.1 From Clean Read Speech to In-the-Wild Spontaneous and Dual-Channel Full-Duplex Corpora

Between 2024 and late 2026, speech and omni data foundations underwent two major shifts. Early speech representation learning and ASR relied heavily on clean read audiobooks such as LibriSpeech and Multilingual LibriSpeech. Those benchmarks rapidly saturated and lacked the hesitations, laughter, prosodic emphasis, ambient noise, and overlapping barge-ins of real human conversation.

Modern models therefore pivoted toward three richer data families. The first consists of million-hour in-the-wild multilingual web audio and spontaneous speech (YODAS v3, Emilia / Emilia2, WenetSpeech) to harden noise robustness and expressive voice cloning.

The second provides strictly separated dual-channel conversations and face-to-face audiovisual interaction (Fisher, CANDOR, DuplexChat, Meta Seamless Interaction), teaching models when to listen, interrupt, or emit brief backchannels. The third supplies general sound events, audio captions, and structured multi-hop chain-of-thought data (AudioSet, WavCaps, CoTA) to bridge speech into broad acoustic reasoning.

The table below distills **Top-15 authoritative datasets** from over a hundred verified public corpora spanning pre-training, ASR, TTS, full-duplex dialogue, general audio, and acoustic reasoning. For a catalog of 50+ specialized corpora (emotion, singing, clinical speech, and spatial acoustics), see Layer-2 Research Handbook `HB-06` at `codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md`.

| # | Dataset | Scale & Languages | Acoustic Domain & Key Annotations | License & Access Boundary | Primary Source |
|---:|---|---|---|---|---|
| 1 | **LibriSpeech** | ~1,000 h; English | 16 kHz audiobook read speech, `clean`/`other` splits; classic ASR & codec benchmark | CC BY 4.0 (commercial OK) | Panayotov et al., ICASSP 2015 |
| 2 | **LibriHeavy** | ~50,000 h supervised; English | Audiobook read speech preserving punctuation, casing, and long cross-utterance context | CC BY 4.0 (commercial OK) | `arXiv:2309.08105` |
| 3 | **GigaSpeech** | 10,000 h transcribed; English | Multi-domain podcasts, audiobooks, YouTube in `XS`–`XL` tiers | Open scripts + source research terms | `arXiv:2106.06909` |
| 4 | **Common Voice** | Tens of thousands h (growing); 100+ languages | Crowdsourced multilingual read speech with age/accent demographics | CC0 1.0 (public domain) | `arXiv:1912.06670` |
| 5 | **VoxPopuli** | ~400,000 h unlabeled, ~1,800 h transcribed; 15–23 European languages | European Parliament speeches & simultaneous interpretation; SSL and S2ST | CC0 / CC BY 4.0 | `arXiv:2101.00390` |
| 6 | **WenetSpeech** | 10,000+ h strong labels; Mandarin Chinese | 10 real-world & media domains (podcasts, web video); spawned WenetSpeech4TTS | CC BY-NC 4.0 (non-commercial) | `arXiv:2110.03370` |
| 7 | **Emilia / Emilia2** | 101,000+ h initial, expanded in Emilia2; EN/ZH/DE/FR/JA/KO | Pipeline-cleaned in-the-wild spontaneous speech (podcasts, interviews); core zero-shot TTS data | CC BY-NC 4.0 (high NC inheritance risk) | `arXiv:2407.05361`; `arXiv:2611.13614` |
| 8 | **YODAS v3** | **1.1M+ h**; **147 languages** | Creative Commons web audio/video; v3 adds high-bandwidth stereo speech | CC BY / research terms (audit subsets) | v1 `arXiv:2406.00899`; v3 `arXiv:2609.29448` |
| 9 | **Fisher English** | ~1,960 h (10,000+ calls); English | Dual-channel 8 kHz spontaneous telephone calls; gold full-duplex turn-taking data (Moshi) | LDC paid membership license | Cieri et al., LREC 2004 |
| 10 | **CANDOR** | 850+ h (1,656 unscripted dyadic video calls); English | Synchronized dual-track AV, transcripts, and interaction ratings; standard pause benchmark | Academic request license (BetterUp) | Reece et al., *Science Advances* 2023 |
| 11 | **DuplexChat** | **415,357 h** (EN 282,634 h + JA 132,723 h) | Speaker-separated dual-channel full-duplex podcasts cleaned by open `DuplexChat-Pipe` | Open pipeline & dataset release | `arXiv:2607.04941` |
| 12 | **Seamless Interaction** | **4,000+ h** (4,000+ participants); English | High-res face-to-face dyadic AV, facial/body motion, and interpersonal behavior labels | Meta research license | `arXiv:2506.22554` |
| 13 | **AudioSet** | ~2.08M 10 s clips; general audio | 632-class broad acoustic ontology weak labels (speech, music, SFX); audio encoder bedrock | Metadata CC BY 4.0; external audio links | Gemmeke et al., ICASSP 2017 |
| 14 | **WavCaps** | ~400,000 audio-caption pairs; general audio | LLM-filtered captions over Freesound, BBC Sound Effects, and AudioSet | Mixed sources (BBC subset NC) | `arXiv:2303.17395` |
| 15 | **CoTA** | **1.2M** structured CoT samples; general audio | Four-stage structured audio reasoning (plan, perceive, reason, summarize) | Open research release | `arXiv:2503.02318` |

Three engineering lessons stand out when reading this Top-15 table. First, headline scale is never the whole story: link-based corpora like AudioSet suffer natural URL decay over time, so cross-paper comparisons must check actual surviving clip counts.

Second, non-commercial corpora exhibit strong **weight inheritance**: public checkpoints trained on Emilia or WenetSpeech still trigger original NC clauses during commercial deployment even when their inference code is MIT-licensed (analyzed in §13.5). Third, dual-channel separated data (Fisher, CANDOR, DuplexChat) are irreplaceable for full-duplex models, because single-channel mixes cannot reliably teach models to track user barge-in while speaking themselves.

<a name="sec-13-1-2"></a>

### 13.1.2 Dual-Track Listening Strategy: 120 Synthetic WAVs and 16 Real Short-Speech Anchors

Our zero-GPU code repository is designed for offline local reproducibility. Across the book, we maintain two complementary listening asset tracks—**120 deterministic pure-NumPy synthetic WAVs** and **16 real short-speech human anchors**—whose licensing and verification provenance are governed by [`THIRD_PARTY_EN.md`](../codes/chapters/ch00/THIRD_PARTY_EN.md).

The synthetic audio track excels at **bit-exact determinism and mechanistic isolation**. Across Chapters 0–12, precisely controlled harmonics, formants, phase truncation, quantization noise, and echo delays let your ears directly hear the physical causes of aliasing, fricative loss, chunk boundary clicks, and barge-in collisions. Clips within each comparison group share one explicit export gain so per-file peak normalization never masks loudness or distortion gaps.

Pure mathematical waveforms, however, cannot capture human vocal-tract micro-jitter, natural breathing pauses, regional accents, or complex Mandarin-English code-switched coarticulation. We therefore pair them with a **16-clip real short-speech anchor policy**: each 2–4 s anchor is clipped strictly from redistributable **CC0 or CC-BY-4.0** corpora covering diverse voices, high-frequency fricatives (`/s/`, `/sh/`), Mandarin tonal sandhi, code-switching, natural laughter/sighs, and light real ambient noise.

Governance of these 16 real anchors follows three transparency rules. First, never fabricate or hotlink dead third-party URLs. Second, register every clip's public source file, exact start/end timestamps, checksum, and full author attribution in [`THIRD_PARTY_EN.md`](../codes/chapters/ch00/THIRD_PARTY_EN.md) under its original license without relicensing. Third, blind-test real anchors alongside synthetic probes before release so models neither break signal physics nor sound metallic or flat on genuine human voices.

---

<a name="sec-13-2"></a>

## 13.2 Four Audio Evaluation Red Lines and the Eight-Element Performance Reporting Protocol

<a name="sec-13-2-1"></a>

### 13.2.1 The Eight-Element Apples-to-Apples Reporting Protocol

Why is it often meaningless to drop two papers claiming "2.4% WER on LibriSpeech" or "72% on MMAU" into the same table? Because missing context hides incompatible protocols. To squeeze out apples-to-oranges inflation, every quantitative claim in this book, in technical reports, or in launch reviews must disclose **eight required elements**:

1. **Dataset & Exact Split**: State corpus version and partition—e.g., LibriSpeech `test-clean` (2,620 utterances); original MMAU `test-mini` and revised `v05.15.25` must never be mixed.
2. **Acoustic & Task Condition**: Specify zero-shot vs. fine-tuned, clean close-talk vs. far-field reverberant, audio-only vs. audiovisual, and direct decoding vs. chain-of-thought (`+Think`).
3. **Algorithmic & Causal Setup**: Record exact checkpoint, parameter count, quantizer depth $N_q$, codebook size $V$, frame rate (Hz), bitrate (kbps), and lookahead frames.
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
- **Audio-LLM judge acoustic blindness & position bias**: Multiple 2025–2026 audits—**DEAF** (`arXiv:2603.18048`), **AudioJudge** (`arXiv:2507.12705`), **ParaPairAudioBench** (`arXiv:2606.13477`), and **LALM-as-a-Judge** (`arXiv:2602.04796`)—show that when tone or background sound conflicts with the transcript, audio LLM judges let text hijack their verdict (`84.0%` text-hijack rate in `E13-07`). In pairwise A/B judging, first-position bias triggers up to **`52.0%`** flip rates when swapping `(A, B)` to `(B, A)`. Always split semantic, acoustic, and temporal axes, run dual-order swap checks, and calibrate rank correlation against 100–200 human anchors.

**Red Line 3: Strictly separate `streaming`, `strictly causal`, and measured real-time**. Many "streaming" models hide several frames or hundreds of milliseconds of **future lookahead** inside encoders or vocoders, making them chunked-streaming rather than strictly causal (zero lookahead). An even subtler distortion hides in the denominator of Real-Time Factor (RTF).

For a sliding-window streaming model with window length $W$, newly advanced hop duration $H$, and single-pass compute time $T_{\mathrm{compute}}$, true real-time factor must normalize by the **hop duration** $H$:

$$
\mathrm{RTF}_{\mathrm{hop}} = \frac{T_{\mathrm{compute}}}{H}, \qquad
\mathrm{RTFx}_{\mathrm{hop}} = \frac{1}{\mathrm{RTF}_{\mathrm{hop}}}
\tag{13-1}
$$

Dividing instead by window length $W$ fabricates a deflated $\mathrm{RTF}_{\mathrm{win}} = T_{\mathrm{compute}} / W$ that understates load by a factor of $W / H$. In experiment `E13-09`, a non-causal model with $H = 80\ \mathrm{ms}$, $W = 320\ \mathrm{ms}$, and 2-frame lookahead ($240\ \mathrm{ms}$ algorithmic latency) slows to $91.0\ \mathrm{ms}$ effective compute at 6 concurrent streams.

Its true $\mathrm{RTF}_{\mathrm{hop}} = \mathbf{1.1375} > 1$ guarantees playback stalls, yet window-normalized $\mathrm{RTF}_{\mathrm{win}} = 0.2844$ displays a deceptive false pass. By contrast, Meta **T-Mimi** (`arXiv:2601.20094`) decodes a strictly causal 80 ms block on a mobile CPU in 4.4 ms, delivering a genuine $\mathrm{RTF}_{\mathrm{hop}} = \mathbf{0.055}$.

**Red Line 4: Mandatory artifact-probe release gate**. For speech enhancement, quantization, or ultra-low-bitrate codecs, watching WER or translation scores alone misses severe perceptual damage. Geng et al. (`arXiv:2609.26823`) showed 6-bit mixed-precision PTQ on Qwen2-Audio *raised* FLEURS translation by `+2.36 chrF` while significantly crashing RAVDESS speaker-independent emotion accuracy by **`-3.91 pp`** ($p = 0.0148$), worsening to **`~ -10 pp`** at 4-bit.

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

**Step 3: Zero-Skip Derivation & Degenerate Limit Checks**. Following global notation `N6` (using $N_D$ for deletions so it never collides with Chapter 3's discriminator $\mathcal{D}_\phi$), let $R = (r_1, \dots, r_N)$ and $H = (h_1, \dots, h_M)$. Define prefix edit cost $D(i, j)$ as the minimum edits turning $R_{1:i}$ into $H_{1:j}$, initialized by $D(i, 0) = i$ and $D(0, j) = j$, with recurrence for $1 \le i \le N,\ 1 \le j \le M$:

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

**Degenerate Limit Checks**: First, when an ASR model loops during silence or noise (e.g., 2-word reference `"hello world"` followed by four hallucinated repeats of `"thank you"`, $N_I = 8, N = 2$), $\mathrm{WER} = 4.00$ (**400%**, verified in `E13-01`). Because WER is unbounded above, a single hallucination loop can skew corpus-wide micro-average WER.

Second, in `E13-04`'s 3-speaker, 25-word meeting with two swapped speaker labels and 1 real substitution, naive unpermuted WER explodes to **`72.00%`**, whereas Eq. `(13-5)` recovers the exact **`4.00%`** `cpWER` ($1/25$).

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
\mathbf{e}_{\mathrm{resyn}} = \frac{\alpha \mathbf{u}_s + \beta \mathbf{c}}{\sqrt{\alpha^2 + \beta^2}}, \qquad
\mathbf{e}_{\mathrm{gen}} = \frac{\gamma \mathbf{u}_s + \eta \mathbf{v}_1 + \beta \mathbf{c}}{\sqrt{\gamma^2 + \eta^2 + \beta^2}}
\tag{13-6}
$$

Here $\alpha, \gamma > 0$ weight preserved speaker identity, $\eta > 0$ weights content shift, and $\beta \ge 0$ measures codec coloration strength. Compare high-fidelity Codec A ($\alpha = 0.95, \gamma = 0.78, \eta = 0.60, \beta = 0.10$) against heavily colored lossy Codec B ($\alpha = 0.72, \gamma = 0.66, \eta = 0.55, \beta = 0.68$).

First compute `SIM-o` against the original prompt: Codec A scores $0.78 / \sqrt{0.78^2 + 0.60^2 + 0.10^2} = 0.78 / 0.9891 \approx \mathbf{0.7886}$, whereas Codec B scores $0.66 / \sqrt{0.66^2 + 0.55^2 + 0.68^2} = 0.66 / 1.0957 \approx \mathbf{0.6024}$. Codec A genuinely leads by over `0.186`.

Now compute `SIM-r` against the resynthesized prompt, introducing numerator cross-term $\alpha\gamma + \beta^2$: Codec A edges to $(0.95 \times 0.78 + 0.01) / (0.9552 \times 0.9891) \approx \mathbf{0.7948}$, while lossy Codec B vaults to $(0.72 \times 0.66 + 0.4624) / (0.9904 \times 1.0957) = 0.9376 / 1.0851 \approx \mathbf{0.8641}$! Inferior Codec B falsely beats Codec A by `+0.069`!

**Step 3: Closed-Form Bias Derivation & Degenerate Limit Checks**. Taking inner products of Eq. `(13-6)` with $\mathbf{e}_{\mathrm{ref}}$ and $\mathbf{e}_{\mathrm{resyn}}$ via orthogonality $\mathbf{u}_s \perp \mathbf{v}_1 \perp \mathbf{c}$ yields exact closed-form `SIM-o`, `SIM-r`, and systematic inflation bias $\Delta_{\mathrm{SIM}}$:

$$
\begin{aligned}
\mathrm{SIM\text{-}o} &= \mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{ref}} = \frac{\gamma}{\sqrt{\gamma^2 + \eta^2 + \beta^2}}, \\
\mathrm{SIM\text{-}r} &= \mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{resyn}} = \frac{\alpha\gamma + \beta^2}{\sqrt{\alpha^2 + \beta^2}\,\sqrt{\gamma^2 + \eta^2 + \beta^2}}, \\
\Delta_{\mathrm{SIM}} &= \mathrm{SIM\text{-}r} - \mathrm{SIM\text{-}o} = \frac{\beta^2 - \gamma\!\left(\sqrt{\alpha^2 + \beta^2} - \alpha\right)}{\sqrt{\alpha^2 + \beta^2}\,\sqrt{\gamma^2 + \eta^2 + \beta^2}}
\end{aligned}
\tag{13-7}
$$

Check both degenerate limits. First, for a perfectly transparent codec ($\beta \to 0$), $\sqrt{\alpha^2 + \beta^2} \to \alpha$, so both numerator terms vanish, $\Delta_{\mathrm{SIM}} = 0$, and `SIM-r` collapses exactly to `SIM-o`.

Second, rationalizing $\sqrt{\alpha^2 + \beta^2} - \alpha = \frac{\beta^2}{\sqrt{\alpha^2 + \beta^2} + \alpha}$ rewrites the numerator of Eq. `(13-7)` as $\beta^2\left(1 - \frac{\gamma}{\sqrt{\alpha^2 + \beta^2} + \alpha}\right)$. Whenever the natural bound $\gamma < \alpha + \sqrt{\alpha^2 + \beta^2}$ holds, the bracket is strictly positive—proving that any nonzero coloration ($\beta > 0$) systematically inflates `SIM-r` over `SIM-o`.

In `E13-06`'s 64-dim noisy hypersphere simulation (120 utterances), Codec A scores `SIM-o = 0.7867` / `SIM-r = 0.7911`, while colored Codec B scores `SIM-o = 0.6019` / `SIM-r = 0.8609` (theoretical bias `+0.2617`), cleanly reproducing rank inversion. Across papers or models, **adopt only `SIM-o`**; reserve `SIM-r` strictly for acoustic-model ablations holding the codec fixed.

**Step 4: Visual Guide & Failure Boundary**.

![Figure 66: Proxy Metric Ceiling Compression, SIM-o vs. SIM-r Rank Inversion, and Cross-Panel MOS Drift](../figures_en/fig66_ch13_proxy_vs_human_mos.png)

Use **Figure 66**'s three panels as a visual cheat sheet for Red Lines 1 and 2: left shows UTMOS ceiling compression above MOS `4.1` (while distributional TTSDS2 stays monotonic); center shows Codec B overtaking Codec A on `SIM-r` via its $\beta^2$ coloration term; right exposes the `+0.83`-point cross-panel MOS shift versus within-panel `CMOS`'s tight confidence interval.

> **Failure Boundary**: Stitching WER or similarity numbers across papers without verifying text-normalization rules and `SIM-o`/`SIM-r` reference sources can manufacture over 5 percentage points of fake WER gaps and invert speaker-similarity rankings outright.

<a name="sec-13-3-4"></a>

### 13.3.4 Full-Stack Objective Evaluation Metric Reference

Beyond edit distance and speaker similarity, late-2026 audio and omni evaluation spans four major objective metric families (see §13.7 and Appendix C §21.3 for full distributional derivations):

| Metric Family | Representative Metrics / Toolkits | Polarity | Core Scope & Valid Boundaries |
|---|---|---|---|
| **Full-Reference Signal** | **SI-SDR** (dB), **PESQ-WB/NB**, **STOI**, **ViSQOL v3**, **MCD**, log-$f_0$ cent RMSE | SI-SDR/PESQ/STOI/ViSQOL $\uparrow$; MCD/$f_0$ $\downarrow$ | Codec reconstruction, speech enhancement, source separation; inapplicable directly to generative TTS (without DTW), and PESQ caps at 16 kHz |
| **Reference-Free Perceptual** | **UTMOS / UTMOSv2**, **DNSMOS P.835** (SIG/BAK/OVRL), **NISQA**, **SCOREQ**, **Meta Audiobox Aesthetics** (CE/CU/PC/PQ, 1–10, `arXiv:2502.05139`) | All $\uparrow$ | Rapid reference-free triage for TTS, SFX, and music; UTMOS saturates and favors flat prosody above `4.2`, so pair with Audiobox Aesthetics and blind listening |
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

## 13.4 Six Strictly Apples-to-Apples Quantitative SOTA Benchmark Matrices (2026-12 Snapshot)

Live leaderboards and commercial API prices shift quarterly, so presenting time-varying figures as eternal laws is a classic textbook failure. Every table below is explicitly anchored to our **`2026-12 Snapshot`**, led by its eight-element protocol header, with structured raw records archived in [`2026-12.json`](../reports/snapshots/2026-12.json). Unmeasured cross-paper cells are marked `N/A`—never interpolated or guessed.

<a name="sec-13-4-1"></a>

### 13.4.1 Matrix 1: Automatic Speech Recognition (Open ASR Leaderboard & Multilingual Comparisons)

- **Eight-Element Protocol**: Dataset is Hugging Face **Open ASR Leaderboard** 8-dataset English macro average (AMI, Earnings22, GigaSpeech, LibriSpeech `test-clean`/`test-other`, SPGISpeech, TED-LIUM v3, VoxPopuli); standard short-form English ASR; Whisper English-normalized mean **WER (%, $\downarrow$)** and single-GPU **RTFx ($\uparrow$)**; baseline `Whisper-large-v3` (7.44% / 145.51$\times$); sources Open ASR paper (`arXiv:2510.06961`), Phi-4-Multimodal (`arXiv:2503.01743`), and Qwen3-ASR report (`arXiv:2601.21337`).

| Model | Params | Encoder / Decoder Architecture | Open ASR Mean WER (%) $\downarrow$ | RTFx $\uparrow$ | Protocol & Engineering Notes |
|---|---:|---|---:|---:|---|
| **Qwen3-ASR-1.7B** | 1.7B | AuT encoder / Qwen3 LLM | **5.59** | N/A | 30 languages + 22 Chinese dialects; 0.6B hits 2,000$\times$ RTFx at $C=128$ |
| **NVIDIA Canary-Qwen-2.5B** | 2.5B | FastConformer / Qwen LLM | **5.63** | 418.28 | Top accuracy LLM-hybrid in the HF leaderboard paper |
| **IBM Granite-Speech-3.3-8B** | 8B | Conformer / Granite LLM | 5.85 | 31 | Large autoregressive decoder; high accuracy, tight throughput |
| **NVIDIA Parakeet-TDT-0.6B v2** | 0.6B | FastConformer / TDT | **6.05** | **3,386.02** | English accuracy-throughput Pareto leader; CC-BY-4.0 weights |
| **Microsoft Phi-4-Multimodal** | 5.6B | Conformer / Phi-4 MoLoRA | 6.14 | N/A | MIT license; held #1 at early-2025 release |
| **NVIDIA Parakeet-TDT-0.6B v3** | 0.6B | FastConformer / TDT | 6.32 | 3,332.74 | Multilingual European extension; CC-BY-4.0 weights |
| **OpenAI Whisper-large-v3** | 1.55B | Transformer enc-dec | 7.44 | 145.51 | Classic 99-language MIT reference baseline |
| **OpenAI Whisper-large-v3-turbo** | 809M | 32-layer enc / 4-layer dec | 7.83 | 200 | Distilled speed baseline |

To complement English rankings with bilingual real-world evidence, the table below reproduces **Qwen3-ASR** (`arXiv:2601.21337`, Table 3) under one unified evaluation script across English (WER %) and Mandarin (CER %, $\downarrow$):

| Model | Open | LS-clean | LS-other | GigaSpeech | CV-EN | FLEURS-en | AISHELL-2 | SpeechIO | FLEURS-zh | CV-ZH |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen3-ASR-1.7B** | Yes | 1.63 | **3.38** | **8.45** | **7.39** | 3.35 | **2.71** | **2.88** | **2.41** | **5.35** |
| **Qwen3-ASR-0.6B** | Yes | 2.11 | 4.55 | 8.88 | 9.92 | 4.39 | 3.15 | 3.44 | 2.88 | 6.89 |
| **Whisper-large-v3** | Yes | 1.51 | 3.97 | 9.76 | 9.90 | 4.08 | 5.06 | 7.56 | 4.09 | 12.91 |
| **GPT-4o-Transcribe** | No | **1.39** | 3.75 | 25.50 | 9.08 | **2.40** | 4.24 | 12.86 | 2.44 | 6.32 |
| **Gemini 2.5 Pro** | No | 2.89 | 3.56 | 9.37 | 14.49 | 2.94 | 11.62 | 5.30 | 2.71 | 7.70 |
| **Doubao-ASR** | No | 2.78 | 5.70 | 9.55 | 13.78 | 6.31 | 2.85 | 2.93 | 2.69 | 5.95 |

In **FireRedASR** (`arXiv:2501.14350`, Table 1) across 4 Mandarin benchmarks, `FireRedASR-LLM` (8.3B) achieves **3.05%** mean CER and `FireRedASR-AED` (1.1B) hits **3.18%**, with successor `FireRedASR2-LLM` reaching **2.89%**—far ahead of `SenseVoice-L` (4.47%) and `Whisper-large-v3` (9.86%). On device, `SenseVoice-Small` (234M) reaches **299$\times$–382$\times$ RTFx** on Apple ANE/GPU.

<a name="sec-13-4-2"></a>

### 13.4.2 Matrix 2: Zero-Shot TTS and Expressive Evaluation (Seed-TTS-Eval / EmergentTTS-Eval)

- **Eight-Element Protocol**: Dataset is **Seed-TTS-Eval** (`test-en` 1,088 English, `test-zh` ~2,000 Mandarin, `test-hard` 400 tongue-twister adversarial sentences); zero-shot voice cloning; `Whisper-large-v3` for `test-en` WER (%, $\downarrow$), `Paraformer-zh` for `test-zh`/`hard` CER (%, $\downarrow$), and WavLM-Large **`SIM-o`** (0–1, $\uparrow$) against the **original prompt**; baselines human ground truth and closed `Seed-TTS`; sources `arXiv:2406.02430`, `arXiv:2601.15621` (Table 5), OpenBMB VoxCPM2, and ModelScope records. Note: slight script/checkpoint variance exists for `CosyVoice 3`, documented inline.

| Model | Open | Params | Core Paradigm | `test-en` WER $\downarrow$ | `test-en` SIM-o $\uparrow$ | `test-zh` CER $\downarrow$ | `test-zh` SIM-o $\uparrow$ | `test-hard` CER $\downarrow$ | Key Protocol & License Notes |
|---|:---:|---:|---|---:|---:|---:|---:|---:|---|
| **Human (Ground Truth)** | — | — | Real human speech | 2.14 | 0.734 | 1.26 | 0.755 | N/A | Human reading contains natural slips |
| **Seed-TTS** | No | N/A | AR + Diffusion | 2.25 | **0.762** | 1.12 | **0.796** | 7.59 | Closed benchmark baseline |
| **MiniMax-Speech** | No | N/A | Closed AR | 1.65 | 0.692 | 0.83 | 0.783 | N/A | Closed commercial API |
| **Qwen3-TTS-12Hz-1.7B** | Yes | 1.7B | 12.5 Hz multi-codebook dual-track | **1.24** | N/A | 0.77 | N/A | N/A | Apache-2.0; 97 ms TTFA; SIM in 10-lang Table 6 |
| **Qwen3-TTS-12Hz-0.6B** | Yes | 0.6B | 12.5 Hz multi-codebook dual-track | 1.32 | N/A | 0.92 | N/A | N/A | Apache-2.0; lightweight low-latency |
| **CosyVoice 3 (RL)** | Yes | 0.5B–1.5B | LLM + Flow Matching + DiffRO | 1.45 | 0.720 | **0.71** | 0.781 | **5.83** | Apache-2.0; VoxCPM table 1.5B reports EN 2.22 / ZH 1.12 |
| **VoxCPM2 (48 kHz)** | Yes | 2.0B | Tokenizer-free continuous DiT-AR | 1.84 | 0.753 | 0.97 | 0.795 | 8.13 | Apache-2.0; native 48 kHz wideband output |
| **F5-TTS** | Yes | 0.3B | Non-AR flow-matching DiT | 1.83 | 0.647 | 1.56 | 0.741 | 8.67 | Code MIT; weights inherit Emilia CC-BY-NC-4.0 |
| **Spark-TTS** | Yes | 0.5B | Single-stream BiCodec LLM | 1.98 | 0.573 | 1.20 | 0.660 | N/A | Weights CC-BY-NC-SA-4.0 |
| **IndexTTS 2** | Yes | 1.5B | GPT + Conformer | 2.23 | 0.706 | 1.03 | 0.765 | 7.12 | Custom Bilibili commercial-restriction license |
| **CosyVoice 2** | Yes | 0.5B | LLM + chunk-aware CFM | 2.57 | 0.659 | 1.45 | 0.757 | 6.83 | Apache-2.0 |
| **VibeVoice-1.5B** | Yes | 1.5B | 7.5 Hz continuous diffusion | 3.04 | 0.689 | 1.16 | 0.744 | N/A | Targets 90-minute multi-speaker podcast generation |

Beyond clean read intelligibility, complex prosody, emotion, URLs, and formulas require **EmergentTTS-Eval** (`arXiv:2505.23009`, 1,645 stress prompts). Below are model-judge win rates (%, $\uparrow$) against `gpt-4o-mini-tts` (Alloy 50.0% parity line):

| Model & Prompt Setup | Overall Win Rate (%) $\uparrow$ | Emotions (%) $\uparrow$ | Paralinguistics (%) $\uparrow$ | Questions (%) $\uparrow$ | Complex Syntax (%) $\uparrow$ |
|---|---:|---:|---:|---:|---:|
| **GPT-4o-audio-preview (Strong Ballad)** | **65.17** | **88.84** | **82.14** | 47.85 | N/A |
| **GPT-4o-mini-tts (Strong prompt)** | N/A | 56.00 | N/A | N/A | N/A |
| **Qwen2.5-Omni (Chelsie strong prompt)** | N/A | 41.60 | N/A | **51.78** | N/A |
| **MiniMax `speech-02-hd`** | N/A | 40.86 | N/A | 47.32 | N/A |
| **ElevenLabs Multilingual v2** | 35.53 | 30.35 | 35.53 | 39.46 | 14.48 |
| **Sesame CSM-1B** | N/A | 15.96 | N/A | 31.78 | N/A |

On unsupervised distributional **TTSDS2** (`arXiv:2506.19441`, 200 raters, >11,000 ratings), TTSDS2 is the sole metric among 16 evaluated to exceed Spearman $\rho > 0.50$ across every dimension (mean **$\rho = 0.67$**). Meanwhile, in dynamic blind arenas, compact `Kokoro-82M` (Apache-2.0, trained on clean data) scores ~`1059–1064` Elo, remaining a standout CPU edge choice.

<a name="sec-13-4-3"></a>

### 13.4.3 Matrix 3: Apples-to-Apples Neural Audio Codec Reconstruction Matrix

- **Eight-Element Protocol**: Dataset is **LibriSpeech `test-clean`** (2,620 English utterances); zero-shot encode-quantize-decode reconstruction (no downstream LM); metrics `PESQ-WB` (cap 4.64), `PESQ-NB` (cap 4.55), `STOI` (0–1), `UTMOS` (1–5), `SIM` (WavLM cosine), reconstructed `WER` / `dWER` (%), and subjective `MUSHRA` (0–100); baselines Ground Truth, `EnCodec-6k`, and `DAC-4k/1k`; sources `arXiv:2601.15621` (Table 4), `arXiv:2410.00037`, `arXiv:2502.04128`, `arXiv:2409.05377`, DualCodec (Interspeech 2025 Table 3), plus ultra-low-bitrate sub-table `arXiv:2502.04465`, `arXiv:2509.16195`, `arXiv:2609.11642`.
- **Anti-Conflation Warning**: Kyutai **Mimi** supports inference-time RVQ truncation and appears in the literature at **6 codebooks (`0.83 kbps`)**, **8 codebooks (`1.10 kbps`, Moshi default)**, and **16 codebooks (`2.20 kbps`, Qwen3-TTS comparison)**. Always lock frame rate, codebook count, and bitrate together.

| Codec / Tokenizer | Causality & Algo Frame | Sample Rate | Frame Rate (Hz) | Quantizer ($N_q \times V$) | Bitrate (kbps) | PESQ-WB $\uparrow$ | STOI $\uparrow$ | UTMOS $\uparrow$ | SIM $\uparrow$ | MUSHRA $\uparrow$ |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **Ground Truth** | — | 16 kHz | — | — | — | 4.64 | 1.00 | 4.09 | 1.00 | 91.84 |
| **Qwen-TTS-Tokenizer-12Hz** | Causal / 80 ms | 24 kHz | 12.5 | $16\times 2048$ | 2.20 | **3.21** | **0.96** | **4.16** | **0.95** | N/A |
| **Mimi (16 codebooks)** | Causal / 80 ms | 24 kHz | 12.5 | $16\times 2048$ | 2.20 | 2.88 | 0.94 | 3.87 | 0.87 | N/A |
| **FireRedTTS-2 Tokenizer** | Causal | 24 kHz | 12.5 | $16\times 2048$ | 2.20 | 2.73 | 0.94 | 3.88 | 0.87 | N/A |
| **Mimi (8 codebooks, Moshi default)** | Causal / 80 ms | 24 kHz | 12.5 | $8\times 2048$ | 1.10 | 2.26 | 0.90 | 3.50 | 0.70 | N/A |
| **Mimi (6 codebooks)** | Causal / 80 ms | 24 kHz | 12.5 | $6\times 2048$ | 0.83 | 1.99 | 0.89 | 3.43 | N/A | 72.8 |
| **DualCodec 12.5 Hz** | Non-streaming | 24 kHz | 12.5 | 6-layer RVQ | 0.93 | 2.54 | 0.92 | 4.11 | N/A | **88.2** |
| **X-Codec2 (FSQ)** | Non-streaming | 16 kHz | 50.0 | $1\times 65536$ | 0.80 | 2.44 | 0.92 | 4.13 | 0.82 | N/A |
| **BigCodec (159M)** | Causal-capable | 16 kHz | 80.0 | $1\times 8192$ | 1.04 | 2.68 | 0.93 | N/A | 0.84 | **92.33** |
| **EnCodec-6k (Baseline)** | Causal | 24 kHz | 75.0 | $8\times 1024$ | 6.00 | 2.72 | 0.94 | N/A | 0.92 | 70.33 |
| **DAC-4k / DAC-1k (Baseline)** | Non-streaming | 16 kHz | 50.0 | 8 / 2-layer RVQ | 4.00 / 1.00 | 2.59 / 1.25 | 0.93 / 0.70 | N/A | 0.91 / 0.44 | N/A |

For ultra-low-bitrate generative codecs (FocalCodec, ZipCodec), decoders deliberately relax sample-level phase alignment to preserve perceptual clarity at extreme compression. Authors therefore omit PESQ/STOI and uniformly report `UTMOS`, `Whisper-small dWER`, and `WavLM SIM` on LibriSpeech `test-clean`:

| Ultra-Low-Bitrate Generative Codec | Streaming & Algo Latency | Frame Rate (Hz) | Bitrate (kbps) | UTMOS $\uparrow$ | dWER (%) $\downarrow$ | SIM (%) $\uparrow$ | Primary Source |
|---|---|---:|---:|---:|---:|---:|---|
| **FocalCodec @50** | Non-streaming offline | 50.0 | 0.65 | 4.05 | **2.18** | **97.4** | `arXiv:2502.04465` |
| **FocalCodec @25 / @12.5** | Non-streaming offline | 25.0 / 12.5 | 0.33 / **0.16** | 4.14 / **4.22** | 3.30 / 7.94 | 96.3 / 93.9 | `arXiv:2502.04465` |
| **FocalCodec-S@50-65k** | Causal streaming / 80 ms | 50.0 | 0.80 | 3.85 | 3.68 | **97.0** | `arXiv:2509.16195` |
| **ZipCodec** | Causal streaming / 160 ms | **6.25** | 0.80 | **3.89** | **2.83** | N/A | `arXiv:2609.11642` |

<a name="sec-13-4-4"></a>

### 13.4.4 Matrix 4: Audio Understanding & Acoustic Reasoning (MMAU / MMAU-Pro / MMAR / Big-Bench Audio / VoiceBench)

- **Eight-Element Protocol**: Covers **MMAU** (10,000 items, `test-mini` 1,000), **MMAU-Pro** (5,305 items, 49 skills including 10-min long audio and spatial audio), **MMAR** (1,000 4-tier reasoning items), **VoiceBench** (6,783 spoken instructions, 0–100 score), and **Big-Bench Audio S2T** (1,000 spoken logic items). Beware a ~5–6 pp protocol gap between original MMAU and revised `v05.15.25` (e.g., `Qwen2.5-Omni-7B` scores 65.60% vs. 71.0%–71.5%); sources `arXiv:2410.19168`, `arXiv:2508.13992`, `arXiv:2505.13032`, `arXiv:2410.17196`, `arXiv:2511.15848`, `arXiv:2509.17765`, `arXiv:2507.08128`, `arXiv:2512.23808`, `arXiv:2604.15804`. Note: `Voxtral` and `Gemma 3n / 4` publish no official MMAU/MMAR scores and remain objectively unpopulated.

| Model | Open & Scale | MMAU (%) $\uparrow$ | MMAU-Pro (%) $\uparrow$ | MMAR (%) $\uparrow$ | VoiceBench $\uparrow$ | Big-Bench Audio S2T $\uparrow$ |
|---|---|---|---:|---:|---:|---:|
| **Qwen3.5-Omni-Plus** | Closed API | **82.2** (Qwen3.5 Table 5) | N/A | 80.0 | **93.1** | N/A |
| **Gemini 3.1 Pro (Preview)** | Closed API | 81.1 (Qwen3.5 Table 5) | **68.5–72.2** | **83.7** | 88.9 | N/A |
| **Qwen3.5-Omni-Flash** | Closed API | 80.4 (Qwen3.5 Table 5) | N/A | 74.0 | 87.8 | N/A |
| **Gemini 3 Pro** | Closed API | 78.9 (Step-R1 Table 1) | N/A | N/A | N/A | 92.1 |
| **Step-Audio-R1** | Open Reasoning (33B) | 77.7 (Step-R1 Table 1) | N/A | N/A | N/A | **98.7** |
| **Qwen3-Omni-30B-A3B-Thinking** | Open MoE (3B active) | **77.6** (`v05.15.25`) | N/A | **66.4** | **89.5** | N/A |
| **Gemini 2.5 Pro** | Closed API | 77.4 (Step-R1 Table 1) | N/A | 74.7 | 89.6 | 96.1 |
| **Qwen3-Omni-30B-A3B-Instruct** | Open MoE (3B active) | 76.5 (`v05.15.25`) | **62.9** | N/A | 85.5 | N/A |
| **Audio Flamingo 3 (7B)** | Open (NC weights) | 74.26 (`+Think` `test-mini`) | 51.7 | 60.1 | N/A | N/A |
| **GPT-4o Audio (2412)** | Closed API | 72.9 (MiMo Table) | 67.4 | 63.5 | 86.8 | 60.2 |
| **MiMo-Audio-7B-Instruct** | Open (7B) | 81.68 (`v05.15.25`; orig 59.2) | 56.8 | N/A | N/A | 72.9 |
| **Kimi-Audio-7B-Instruct** | Open (7B) | 68.20 (self-reported) | 48.3 | N/A | 76.93 | 59.4 |
| **Qwen2.5-Omni-7B** | Open (7B) | 65.60 (self; `v05.15.25` 71.0–71.5) | 52.2 | 56.7 | 74.12 | 54.2 |
| **DeSTA2.5-Audio (8B)** | Open (8B) | 66.00 (self Table II) | N/A | N/A | N/A | N/A |

Two structural trends emerge from Matrix 4. First, 2024's flagship baseline `Qwen2-Audio-Instruct` (AIR-Bench Chat `6.93/10`) has been decisively surpassed by 2025–2026 reasoning-enabled audio models.

Second, in `Step-Audio-R1`'s matched Table 1, modality-grounded reasoning distillation (MGRD) lifted Big-Bench Audio S2T from `Step-Audio 2`'s **59.1%** to **98.7%**, finally breaking the "speech tax" that once crippled spoken math and logic.

<a name="sec-13-4-5"></a>

### 13.4.5 Matrix 5: Spoken Dialogue, Full-Duplex, and Voice Agent Benchmarks

- **Eight-Element Protocol**: Covers **Full-Duplex-Bench v1 / v1.5 / v3** (`arXiv:2503.04721`, `2507.23159`, `2604.04847`), **VoiceAgentBench** (`arXiv:2510.07978`, >6,000 spoken tool tasks), and **$\tau^3$-Voice / $\tau$-Voice** (`arXiv:2603.13686` and late-2026 public leaderboard).
- **Citation Disambiguation**: ACL 2025 paper ***Mind the Gap!*** (`arXiv:2502.15919`) demonstrates the disconnect between static spoken QA benchmarks and live interactive arenas (Talk Arena), whereas the six-pillar evaluation suite **CAVA** (`SALT-NLP/CAVA`) by the same Stanford SALT-NLP group is a separate non-arXiv engineering suite—cite them distinctly.

First compare turn-taking dynamics on **Full-Duplex-Bench v1 / v1.5** (lower pause/backchannel takeover `TOR` means better restraint; higher smooth turn-taking and interruption yield `TOR` means better agility; lower latency feels more natural):

| Model | Pause TOR (Synth) $\downarrow$ | Pause TOR (CANDOR) $\downarrow$ | Backchannel TOR $\downarrow$ | Smooth Turn TOR $\uparrow$ | Smooth Latency (s) $\downarrow$ | Interruption Yield TOR $\uparrow$ | Interruption Semantics (0–5) $\uparrow$ | FDB v1.5 Supplemental Metrics |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **dGSLM (Baseline)** | 0.934 | 0.935 | 0.691 | 0.975 | 0.352 | 0.917 | 0.201 | N/A |
| **Moshi (7B)** | 0.985 | 0.980 | 1.000 | 0.941 | 0.265 | **1.000** | 0.765 | Highly agile but interrupts aggressively |
| **Freeze-Omni** | 0.642 | 0.481 | 0.636 | 0.336 | 0.953 | 0.867 | 3.615 | N/A |
| **Gemini Live (Gen-1 Baseline)** | 0.255 | 0.310 | **0.091** | 0.655 | 1.301 | 0.891 | 3.376 | N/A |
| **NVIDIA PersonaPlex** | 0.584 | 0.662 | 0.327 | **0.992** | **0.070** | **1.000** | 4.210 | Backchannel flow 41.8%; interrupt reply 71.0% |
| **NemotronLabs VoiceChat (11B)** | **0.153** | **0.255** | N/A | 0.820 | 0.448 | **1.000** | **4.330** | Backchannel recovery **93.0%** (H100) |
| **MiniCPM-o 4.5 (9B)** | N/A | N/A | N/A | N/A | N/A | N/A | N/A | Backchannel flow **52.0%**; interrupt reply 66.0% |

On production-realistic **Full-Duplex-Bench v3** (`arXiv:2604.04847`, natural human disfluencies plus multi-step tool chains), `GPT-Realtime` reaches **60.0%** `Pass@1` (tool selection 87.6%, argument accuracy 68.0%, false interruption 13.5%), `Gemini Live 3.1` hits **54.0%** with the lowest task latency (**4.25 s**), and `Gemini Live 2.5` scores **49.0%**, whereas a classic cascade (Whisper $\to$ GPT-4o $\to$ TTS) trails at **45.0%** (`10.12 s` latency, **33.0%** false interruption rate).

Next examine **VoiceAgentBench** (`arXiv:2510.07978`, Table 2), which uncovered a striking structured-output collapse:

| Voice Agent / Pipeline | Single Tool Selection TS (%) | Tool Call Structure TCS (%) | Single Param Filling PF (%) | Global Mean PF (%) $\uparrow$ | Diagnostic Verdict |
|---|---:|---:|---:|---:|---|
| **Whisper-v3-Large + Qwen3-8B (Cascade)** | 100.00 | 91.14 | 81.01 | **82.52** | Robust text-backbone formatting guardrails |
| **Kimi-Audio 7B (Native Audio LM)** | 100.00 | 90.25 | 83.25 | **79.81** | Approaches cascade reliability |
| **Audio Flamingo 3 (7B)** | 88.25 | 39.50 | 33.00 | 32.36 | Heavy parameter-slot omission |
| **Qwen2.5-Omni 7B (Native Omni)** | **99.75** | **1.25** | **1.25** | **0.51** | Understands intent yet suffers JSON collapse |

Study that bottom row carefully: `Qwen2.5-Omni 7B` scores **99.75%** on single-tool selection (TS), proving it fully understands which API the user wants. Yet its schema validity (TCS) plummets to **1.25%** and global parameter filling (PF) collapses to **0.51%** (retention ratio just **`0.00511`** in `E13-08`). Intent checks or live listening demos alone would completely miss this production-halting failure.

On enterprise multi-turn policy and tool compliance (**$\tau^3$-Voice**, late-2026 leaderboard), leading systems have cleared the early 26%–38% voice cliff: `Ava Zero` reaches **91.0%**, `phonic-1.1` **89.9%**, and `gpt-live-1` **81.7%**. Released 2026-12-02, **`gemini-4-live`** posts **79.6%** on official Tau Voice v2 (TTFA **0.39 s**), while `Qwen3.5-Omni-Plus-Realtime` scores **53.7%** versus a **31.2%** cascade baseline.

<a name="sec-13-4-6"></a>

### 13.4.6 Matrix 6: Omni-Modal (Audio-Video-Text) and Long-Audio Benchmarks

- **Eight-Element Protocol**: Covers **OmniBench** (`arXiv:2409.15272`, 1,142 tri-modal coupled items), **WorldSense** (`arXiv:2502.04326`, 3,172 AV-sync QA items), **Daily-Omni** (`arXiv:2505.17862`, 1,197 everyday AV alignment items, 25.0% random floor), **Video-MME** (`arXiv:2405.21075`, 900 clips from 11 s to 1 h), and **OVO-Bench** (`arXiv:2501.05510`, online streaming recall & proactive triggers). On Video-MME, always separate native `w/ audio`, silent `w/o sub`, and ground-truth subtitle `w/ sub` regimes.

| Model | Open & Scale | OmniBench (%) $\uparrow$ | WorldSense (%) $\uparrow$ | Daily-Omni (%) $\uparrow$ | Video-MME (%) $\uparrow$ (Mode Explicitly Tagged) | OVO-Bench (%) $\uparrow$ |
|---|---|---:|---:|---:|---|---:|
| **AGIBOT WITA-Omni 1.0** | Closed ref | N/A | N/A | **86.22** | N/A | N/A |
| **Qwen3.8-Omni-Flash (Think)** | Closed API | N/A | N/A | 85.10 | N/A | N/A |
| **Qwen3.5-Omni-Plus** | Closed API | N/A | **62.8** | 84.68 | **83.7** (`w/ audio`) | N/A |
| **Gemini 3.1 Pro Preview** | Closed API | N/A | **65.5** | 82.79 | N/A | N/A |
| **Gemini 3 Pro** | Closed API | N/A | N/A | N/A | **88.4–88.6** (`w/o sub`, native AV) | N/A |
| **Gemini 2.5 Pro** | Closed API | N/A | 65.1 | N/A | 84.8 (`w/o sub`) / 86.9 (`w/ sub`) | N/A |
| **MiniCPM-o 4.5** | Open 9B | N/A | 55.7 | **80.2** | 83.22 (Video-MME-Short `w/ audio`) | N/A |
| **Qwen3-Omni-30B-A3B-Thinking** | Open 30B/3B | N/A | 54.1 | 73.60 | N/A | N/A |
| **Qwen3-Omni-30B-A3B-Instruct** | Open 30B/3B | N/A | 54.0 | 71.85 | 70.5 (`w/o sub`) | N/A |
| **LongCat-Flash-Omni** | Open 560B/27B | **61.38** | **60.89** | N/A | **78.2** (`w/ audio`) | N/A |
| **Qwen2.5-Omni-7B** | Open 7B | 56.13 | 45.4 | 62.07 | 64.3 (`w/o sub`) / 72.4 (`w/ sub`) | N/A |
| **Gemini 1.5 Pro / GPT-4o (Baseline)** | Closed base | 42.91 / 57.62 | N/A | N/A | GPT-4o: 71.9 (`w/o sub`) / 77.2 (`w/ sub`) | **65.3** / 60.1 |

For multi-ten-minute and hour-scale long-audio understanding and memory, the field has standardized on three verified benchmarks: **BLAB** (`arXiv:2505.03054`, hour-scale localization and cross-segment reasoning), **AudioMarathon** (`arXiv:2510.07293`, long-context retrieval and multi-event synthesis), and **VoiceGiraffe** (`arXiv:2605.27976`, ultra-long multi-turn spoken state tracking).

For adversarial safety and jailbreak audits, use verified **AudioSafetyBench / AudioGuard** (`arXiv:2604.08867`), **SACRED-Bench** (`arXiv:2511.10222`), and **JALMBench** (`arXiv:2505.17568`), covered in full in Chapter 16.

![Figure 67: 2026-12 Cross-Task Quantitative SOTA Pareto Frontiers](../figures_en/fig67_ch13_sota_pareto_2026_12.png)

Read **Figure 67** across all four frontiers together. In ASR, `Parakeet-TDT-0.6B v2` and `Qwen3-ASR-1.7B` anchor extreme throughput versus peak accuracy; in TTS, `Qwen3-TTS-12Hz`, `CosyVoice 3`, and `VoxCPM2` span ultra-low error, low TTFA, and 48 kHz studio fidelity.

In codecs, `Qwen-TTS-Tokenizer-12Hz`, `Mimi`'s three tiers, and `ZipCodec` trace the bitrate-latency-quality surface, while Voice Agents reveal the trilemma among task success, turn latency, and per-minute cost.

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

If even one layer of one component hits `BLOCK` ($R_{\mathrm{sys}} = 2$), the entire pipeline cannot legally ship commercially until that component is replaced—even if everything else is Apache-2.0. This tutorial locks layered license metadata for all 141 verified upstream repositories (139 canonical deduplicated entries) inside [`SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json), with complete audit notes in Layer-2 Handbook `HB-06`.

<a name="sec-13-5-2"></a>

### 13.5.2 Eleven Most Frequent Real-World Production License Traps

The table below catalogs eleven high-frequency commercial license traps across the late-2026 audio and omni ecosystem, verified directly against upstream repositories and model cards:

| # | Project / Repo | Surface Code License | Hidden Weight / Data / Dependency Trap | Safe Commercial Alternative or Remediation |
|---:|---|---|---|---|
| 1 | `QwenLM/Qwen2.5-Omni` | Apache-2.0 | **Split by parameter size**: `7B` is Apache-2.0, but **`3B` carries Qwen Research NC license** | Ship `Qwen2.5-Omni-7B` or fully Apache-2.0 `Qwen3-Omni-30B-A3B` |
| 2 | `google-deepmind/gemma` | Apache-2.0 | **Split by generation**: `Gemma 3n` uses custom Gemma Terms (AUP); **`Gemma 4` switched to Apache-2.0** | Choose `Gemma 4` when strict OSI-clean licensing is required |
| 3 | `mistralai/mistral-inference` | Apache-2.0 | **Split by modality**: `Voxtral` ASR & realtime are Apache-2.0, but **`Voxtral-4B-TTS` weights are CC-BY-NC-4.0** | Use freely for ASR; pick Apache-2.0 TTS or buy commercial rights for synthesis |
| 4 | `NVIDIA/NeMo` | Apache-2.0 | **Split by task**: `Parakeet-TDT v2/v3` & `Canary-1B v2` are CC-BY-4.0, but **`Sortformer` diarization & `Canary v1` are CC-BY-NC-4.0** | Use ASR with attribution; never bundle open `Sortformer` weights commercially |
| 5 | `F5-TTS` / `Spark-TTS` / `X-Codec2` | MIT / Apache-2.0 | **Data inheritance trap**: Pre-trained weights inherit **CC-BY-NC-4.0 / NC-SA** from `Emilia` training audio | Switch to `Qwen3-TTS`, `CosyVoice`, `VoxCPM2`, `Kokoro-82M`, or `NeuCodec` |
| 6 | `EnCodec` / `AudioCraft` / `MMAudio` | MIT | **Code/weight split**: Code is MIT, weights are **CC-BY-NC-4.0** (exception: **`AudioSeal` relicensed fully to MIT**) | Use `AudioSeal` commercially for watermarking; use `DAC` (MIT) or `Mimi` (CC-BY-4.0) for codecs |
| 7 | `livekit/turn-detector` | Apache-2.0 (plugin) | **Framework lock-in**: LiveKit Model License restricts weights **solely to LiveKit Agents**; using in Pipecat violates terms | Use pure **BSD-2-Clause** `pipecat-ai/smart-turn` inside Pipecat or custom WebRTC stacks |
| 8 | `TEN-framework` / `TEN-VAD` | Apache-2.0 + rider | **Non-OSI rider**: Prohibits on-device edge terminal deployment and adds an Agora non-compete clause | Use pure **MIT** `snakers4/silero-vad` for edge or unrestricted commercial VAD |
| 9 | `LivePortrait` / `Ditto` | MIT / Apache-2.0 | **Embedded 3rd-party detector**: Default **`InsightFace`** face/keypoint weights are non-commercial research only | Swap in commercially clean detectors such as MediaPipe before launch |
| 10 | `LTX-2` / `Fish Speech` / `IndexTTS` | Apache-2.0 / custom | **Revenue & non-compete caps**: `LTX-2` free below USD 10M annual revenue; `Fish S2-Pro` caps at USD 500K; `IndexTTS` bans training rivals | Track revenue thresholds early; large enterprises must sign commercial licenses or switch to Apache-2.0 |
| 11 | `unsloth` / `Audio Flamingo` / `Freeze-Omni` | Apache-2.0 / MIT | `unsloth` Studio UI is **AGPL-3.0**; `Audio Flamingo 3` & `Freeze-Omni` weights are strictly **academic non-commercial** | Isolate AGPL UI; use NVIDIA Open Model License `PersonaPlex` for commercial full-duplex |

![Figure 68: Four-Layer Open-Source Audio Stack License Compliance Risk Matrix and Blocking Paths](../figures_en/fig68_ch13_license_4layer_risk.png)

Cross-check **Figure 68** with automated CI gate audits in `E13-10` and `E13-11`. On a commercial Pipecat stack (`E13-10`), **5 of 8 common open combinations are cleanly blocked (`BLOCK`)**: `Qwen2.5-Omni-3B`, `F5-TTS`, `livekit-turn-detector` inside Pipecat, `LivePortrait`, and `Parakeet + Sortformer`. Only 3 ship cleanly (`Qwen2.5-Omni-7B`, `Qwen3-TTS-12Hz + AudioSeal`, and `smart-turn-v3 + silero-vad`).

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

Before walking through the four scenarios, anchor unit economics on a standard 5-minute, 10-turn production call as of December 2026 (full rate tables and derivations in [`2026-12.json`](../reports/snapshots/2026-12.json) and Chapter 10):

| Architecture Stack (2026-12 Measured Protocol) | Typical Cost (USD/min) | Primary Cost Drivers & Capacity Boundaries |
|---|---:|---|
| **Low-Cost WebRTC Cascade** (AssemblyAI + GPT-4o-mini + Aura-2) | `0.016–0.020` | TTS accounts for ~65%; frequent barge-in over-synthesis adds 15%–35% |
| **Standard SIP/PSTN Cascade** (Deepgram Flux + GPT-5-mini + Cartesia) | `0.035–0.046` | Driven jointly by TTS (40%) and PSTN telephony (25%) |
| **Google `gemini-4-live` / `3.8-live`** | `0.023` / `0.027–0.044` | `3.8-live` audio at USD 3/12 per 1M tokens; enable sliding compression without cache |
| **Amazon Bedrock `Nova 2 Sonic`** | `0.025–0.042` | Speech token rates converge with Gemini Live at USD 3/12 per 1M tokens |
| **OpenAI `gpt-live-1.1`** (released 2026-11-19) | Active `0.050` / Idle `0.020` | Per-minute session billing eliminates token compounding surprises |
| **OpenAI `gpt-realtime-2.1` (Cache Hit / Cache Miss)** | `0.043–0.110` / `0.152–0.470+` | Mutating system prefixes mid-call breaks cache and spikes $O(N^2)$ billing 3.5$\times$–8$\times$ |
| **Self-Hosted `PersonaPlex-7B` FP16 (H100, 35% util)** | `0.033–0.042` | Continuous full-duplex HBM ceiling caps concurrency at 4–5 streams; no cost edge |
| **Self-Hosted `vLLM-Omni` FP8 (H100, 35% util, excl. ops)** | `0.004–0.006` | Disaggregated batching holds 35–50 streams; adding USD 15K/mo ops needs **278K–1.071M min/mo** to break even |

Note one lifecycle retirement: Hume AI EVI and Octave TTS APIs permanently shut down on 2026-11-13 and are excluded from active selection.

Combining these boundaries with our hard-constraint Pareto solver (`E13-12`, `E13-13`) yields four concrete production playbooks:

**Scenario A: Sub-300 ms / Low-Latency Commercial Customer-Support Voice Agent** (`S1` in `E13-12`). Hard constraints: 4-layer commercial pass, TTFA $\le 400\ \mathrm{ms}$, cost $\le \mathrm{USD}\ 0.08/\mathrm{min}$, task completion $\ge 70\%$; objectives: minimize latency, minimize cost, maximize accuracy. The gate removes uncached `gpt-realtime-2.1` (USD 0.152/min exceeds cap), standard PSTN cascades (580 ms latency exceeds cap), and NC-weighted `Freeze-Omni`.

Three Pareto winners span clear poles: **`gemini-4-live`** (USD 0.023/min, 79.6% Tau Voice v2, 390 ms), **`gpt-live-1.1`** (USD 0.050/min, 81.7%, 320 ms), and high-volume **self-hosted FP8 `vLLM-Omni`** (234 ms, USD 0.006/min compute—justified only past 300K–500K monthly minutes). Acceptance requires FDB v3, $\tau^3$-Voice, JSON schema checks, and dual-channel independent judging.

**Scenario B: Fully Offline On-Device Smartphone Multimodal Assistant** (`S2` in `E13-12`). Hard constraints: 4-layer commercial pass, zero-network offline execution, RAM $\le 3.0\ \mathrm{GiB}$, per-chunk latency $\le 100\ \mathrm{ms}$; objectives: minimize RAM, minimize chunk latency, maximize capability score. The gate filters out cloud APIs, 6.5 GiB `MiniCPM-o 4.5 Q4` (great for laptops via `llama.cpp-omni`, too large for a 3 GiB phone budget), and non-commercial `Qwen2.5-Omni-3B`.

Three Pareto solutions survive: **`Sherpa-ONNX (Parakeet + Kokoro-82M + Silero VAD + Smart-Turn)`** (0.9 GiB RAM, 28 ms chunks—ideal for mid-tier phones and battery life), **`Gemma 3n E2B LiteRT`** (2.0 GiB, 49 ms, subject to Gemma AUP), and **`Gemma 4 Edge INT4`** (2.6 GiB, 55 ms, pure Apache-2.0, highest capability). If adding a custom streaming neural codec on phone CPUs, adopt **T-Mimi** mixed precision (last 2 layers + head FP32, 4.4 ms per 80 ms chunk on Galaxy S22).

**Scenario C: Studio-Grade Multilingual Zero-Shot Commercial Dubbing TTS** (`S3` in `E13-13`). Hard constraints: clean 4-layer commercial compliance (ruling out all Emilia NC inheritance), Seed-TTS-Eval EN WER $\le 2.20\%$, ZH CER $\le 1.30\%$; objectives: minimize EN WER, minimize ZH CER, minimize TTFA. The gate immediately eliminates NC-tainted `F5-TTS` and `Voxtral-4B-TTS` plus higher-WER `CosyVoice 2`.

Under these three base objectives, **`Qwen3-TTS-12Hz-1.7B`** (EN 1.24%, ZH 0.77%, 97 ms TTFA, Apache-2.0) and **`CosyVoice 3`** (ZH 0.71%, `test-hard` 5.83%, Apache-2.0) form the dual Pareto frontier. **`VoxCPM2` (48 kHz)** is dominated on those three axes alone, yet enters the Pareto frontier immediately once a fourth objective—"native 48 kHz broadcast bandwidth" or "ZH `SIM-o` 0.795"—is added.

For EU and Chinese commercial distribution, append pure-MIT **`AudioSeal`** neural watermarking at the pipeline exit to satisfy EU AI Act Article 50 and GB 45438-2025 disclosure mandates (detailed in Chapter 16).

**Scenario D: Privacy-Sensitive On-Premises Enterprise Meeting ASR & Diarization** (`S4` in `E13-13`). Hard constraints: on-premises zero-cloud deployment, 4-layer commercial pass, Open ASR English WER $\le 7.50\%$; objectives: minimize WER, maximize RTFx. The gate rejects cloud `GPT-4o-Transcribe` and any stack pairing non-commercial `NeMo Sortformer`, while classic `Whisper-large-v3` (7.44% WER, 145.51$\times$ RTFx) is strictly dominated within the feasible set.

Three on-prem open stacks form the final Pareto frontier: **`Qwen3-ASR-1.7B`** (best 5.59% WER, bilingual + dialect versatility), **`Canary-Qwen-2.5B`** (5.63% / 418.28$\times$), and **`Parakeet-TDT-0.6B v2`** (6.05% / 3,386.02$\times$ batch throughput for huge audio archives). Pair with authorized `pyannote-audio` (MIT weights; enforce BIPA / GDPR Article 9 voiceprint consent) and accept using **MeetEval `cpWER`** and code-switched `MER`.

<a name="sec-13-6-3"></a>

### 13.6.3 Practitioner's Minimal Pre-Launch Acceptance Checklist Across Six System Types

The table below condenses benchmarks, objective metrics, and human/compliance audits into a drop-in pre-launch checklist for six production system categories:

| System Category | Minimal Required Benchmark Stack (2026 Standard) | Core Objective & Automated Metrics | Mandatory Human & Compliance Acceptance |
|---|---|---|---|
| **ASR Speech Recognition** | Open ASR (8 EN sets) + FLEURS + AMI/CHiME-8 + 4 ZH sets | Both raw & normalized **WER/CER/MER**, **cpWER**, **RTFx** | Finance/medical ITN entity spot-check + silence-loop hallucination audit |
| **Zero-Shot / Expressive TTS** | Seed-TTS-Eval + EmergentTTS-Eval + TTSDS2 | WER/CER, **WavLM `SIM-o`**, TTSDS2, Audiobox Aesthetics (CE/PQ) | Within-panel blind **CMOS / SMOS** + 4-layer license + watermark audit |
| **Audio Understanding & Reasoning LALM** | MMAU-Pro + MMAR + SAKURA + HalluAudio + DEAF | Tiered/multi-hop accuracy, hallucination F1, DEAF acoustic faithfulness | Text-only vs. audio ablation delta + quantized emotion-drop probe |
| **Real-Time Full-Duplex Voice Agent** | Full-Duplex-Bench v3 + $\tau^3$-Voice + VoiceAgentBench + Audio MultiChallenge + CAVA | **TOR**, stop/response p50 & p95 latency, TS/PF, **$\mathrm{pass}^k$** | Dual-channel edge-recording independent judge + live blind test (Talk Arena) |
| **Omni AV & Long-Audio LM** | OmniBench + WorldSense + Daily-Omni + Video-MME (mode tagged) + OVO-Bench + BLAB / AudioMarathon / VoiceGiraffe | Modality-ablation accuracy, causal proactive F1, long-context retention | Never mix `w/ sub` with `w/ audio` + cross-modal hallucination review |
| **Music / SFX / AV Generation** | AudioCaps + MusicCaps + SongDescriber | **`fadtk` $\mathrm{FAD}_\infty$** (CLAP/EnCodec), KLD (PaSST), Audiobox Aesthetics, **Synchformer DeSync** | **MUSHRA** (hidden reference + 3.5/7 kHz low-pass anchors) |

---

<a name="sec-13-7"></a>

## 13.7 `[★★ Advanced]` Bradley-Terry MLE Confidence Intervals, Proxy Calibration, and Non-PSD FAD

> This advanced section serves algorithm researchers and evaluation platform builders, detailing the full statistical foundations and numerical safeguards behind live blind arenas (TTS-Arena-V2, Speech Arena, Talk Arena), proxy-metric calibration, and high-dimensional $\mathrm{FAD}_\infty$. Engineering readers may skip it on a first pass and return when building internal blind leaderboards or generative evaluation pipelines.

<a name="sec-13-7-1"></a>

### 13.7.1 Five-Step Derivation: Bradley-Terry MLE and Bootstrap 95% Confidence Intervals

**Step 1: Statistical Intuition**. Chess-style sequential online Elo suffers from a fatal flaw: shuffling the exact same match history changes the final ratings. Modern blind audio arenas (Talk Arena, Speech Arena) instead fit a **Bradley-Terry pairwise comparison model** via Maximum Likelihood Estimation (MLE) across all votes at once.

This yields order-invariant latent strengths, while non-parametric bootstrap resampling constructs 95% confidence intervals that distinguish statistically separated leaders from overlapping ties.

**Step 2: Minimal Hand-Worked Toy Example**. Consider two models ($M = 2$) competing across $N_{01} = 40$ blind matches: model 0 wins $W_{01} = 30$, model 1 wins $W_{10} = 10$.

Under zero-sum constraint $\beta_0 + \beta_1 = 0$, equating predicted and empirical win rates $\sigma(\beta_0 - \beta_1) = 30/40 = 0.75$ gives $\beta_0 - \beta_1 = \ln 3 \approx 1.098612$, so $\hat{\beta}_0 = +0.549306$ and $\hat{\beta}_1 = -0.549306$. Mapping onto the 400-point Elo scale gives $\hat{R}_0 - \hat{R}_1 = \frac{400}{\ln 10}\ln 3 \approx \mathbf{190.85}$ points (`1095.4` vs. `904.6` around anchor 1000).

**Step 3: Zero-Skip Derivation, Concavity Proof & Newton Solver**. For $M$ models with latent strength vector $\boldsymbol{\beta} = (\beta_1, \dots, \beta_M)^\top \in \mathbb{R}^M$, model $i$'s probability of beating model $j$ follows the logistic link, mapped bijectively to 400-point Elo $R_i$:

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

Because $-\mathbf{H}$ has the 1D nullspace spanned by $\mathbf{1}$ when $\lambda = 0$, adding the rank-1 gauge fix $\frac{1}{M}\mathbf{1}\mathbf{1}^\top$ lets damped Newton iterations converge to machine precision in 5–8 steps.

Resampling the $N_{\mathrm{match}}$ raw match outcomes $B$ times with replacement and refitting MLE produces $\{\hat{R}_i^{(b)}\}_{b=1}^B$, whose $\alpha/2$ and $1 - \alpha/2$ quantiles define the $(1 - \alpha)$ bootstrap confidence interval:

$$
\mathrm{CI}_{1-\alpha}(R_i) = \left[Q_{\alpha/2}\!\left(\{\hat{R}_i^{(b)}\}_{b=1}^{B}\right),\;\; Q_{1-\alpha/2}\!\left(\{\hat{R}_i^{(b)}\}_{b=1}^{B}\right)\right]
\tag{13-15}
$$

In `E13-14`'s 6-model, 600-match simulated arena, damped Newton drives gradient infinity norm to **`1.18e-14`**, yielding Elo scores `[1177.3, 1051.6, 1068.0, 980.9, 891.8, 830.4]` with 200-sample 95% CI widths of `84.8–92.8` points. The #1 model (`1177.3`) separates cleanly from #2 (`1068.0`), whereas closely matched #2 and #3 (`1068.0` vs. `1051.6`) overlap heavily—forbidding a claim of statistical superiority.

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
4. **`SIM-r` codec coloration causes rank inversion**: Comparing generated speech against codec-resynthesized prompts inflates lossy codecs via shared $\beta^2$ coloration, letting weaker codecs outscore faithful ones (compare models only via `SIM-o`).
5. **High-fidelity UTMOS inversion & Audio-LLM acoustic blindness**: Above MOS `4.1`, UTMOS rank correlation with humans can invert negative; text-dominated Audio-LLM judges suffer >80% text hijacking on audio-text conflicts and heavy first-position bias.
6. **Window-normalized RTF fabricates fake real-time**: Dividing streaming compute by window length $W$ instead of hop duration $H$ understates load by $W/H$, letting stalling systems ($\mathrm{RTF}_{\mathrm{hop}} > 1$) falsely pass.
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

**Problem**: Simulate 120 utterances on a 64-dimensional unit hypersphere per Eqs. `(13-6)`–`(13-7)` with noise standard deviation $0.06$. Compare faithful Codec A ($\alpha = 0.95, \gamma = 0.78, \eta = 0.60, \beta = 0.10$) against heavily colored Codec B ($\alpha = 0.72, \gamma = 0.66, \eta = 0.55, \beta = 0.68$). Report mean `SIM-o` and `SIM-r`, compute Codec B's analytical coloration bias, and check for rank inversion.

**Reference Answer**: Measured against raw prompts, faithful Codec A achieves $\mathrm{SIM\text{-}o} = 0.7867$, decisively beating colored Codec B at $\mathrm{SIM\text{-}o} = 0.6019$. Switching the reference to each codec's own resynthesized prompt barely moves Codec A ($\mathrm{SIM\text{-}r} = 0.7911$), yet lifts Codec B to $0.8609$ because shared coloration $\beta\mathbf{c}$ injects $+\beta^2$ into the cosine numerator.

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

**Problem**: Audit a sliding-window model with hop $H = 80\,\mathrm{ms}$, receptive-field window $W = 320\,\mathrm{ms}$ (4x overlap), single-stream compute $65\,\mathrm{ms}$, 2-frame lookahead, and contention slope $0.08$. Using Eq. `(13-1)`, compute single-stream $\mathrm{RTF}_{\mathrm{hop}}$, algorithmic latency, and strict causality; repeat at 6-stream concurrency against deceptive window-normalized $\mathrm{RTF}_W$; and compare with strictly causal T-Mimi ($4.4\,\mathrm{ms}$ compute, zero lookahead, $H = W = 80\,\mathrm{ms}$).

**Reference Answer**: At concurrency 1, the sliding-window model achieves $\mathrm{RTF}_{\mathrm{hop}} = 65/80 = 0.8125 < 1$, but 2 future lookahead frames incur $80 \times (1 + 2) = 240.0\,\mathrm{ms}$ algorithmic latency, so it is quasi-streaming rather than strictly causal.

At concurrency 6, contention increases effective per-hop compute to $65 \times (1 + 0.08 \times 5) = 91.0\,\mathrm{ms}$, pushing true $\mathrm{RTF}_{\mathrm{hop}} = 91/80 = 1.1375 > 1$ into unbounded queue backlog. Dividing mistakenly by $W = 320\,\mathrm{ms}$ reports a deceptive $0.2844$, falsely certifying real-time safety. Strictly causal T-Mimi needs zero lookahead and attains $\mathrm{RTF}_{\mathrm{hop}} = 4.4/80 = 0.055$. Always normalize streaming RTF by new-audio hop $H$ under target concurrency.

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

Interval overlap checks confirm that Rank #1 (1177.3) is statistically separated from Rank #2 (1068.0), whereas Rank #2 (1068.0) and Rank #3 (1051.6) overlap heavily and cannot be declared significantly ordered. Leaderboards without bootstrap CIs routinely over-interpret sampling noise as model superiority.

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

1. **Authoritative Pre-Training, Multilingual & Full-Duplex Corpora**: Panayotov, V. et al. (2015), *LibriSpeech*, IEEE ICASSP; Kang, W. et al. (2023), *LibriHeavy* ([arXiv:2309.08105](https://arxiv.org/abs/2309.08105)); Chen, G. et al. (2021), *GigaSpeech* ([arXiv:2106.06909](https://arxiv.org/abs/2106.06909)); Ardila, R. et al. (2020), *Common Voice* ([arXiv:1912.06670](https://arxiv.org/abs/1912.06670)); Wang, C. et al. (2021), *VoxPopuli* ([arXiv:2101.00390](https://arxiv.org/abs/2101.00390)); Zhang, B. et al. (2022), *WenetSpeech* ([arXiv:2110.03370](https://arxiv.org/abs/2110.03370)); He, H. et al. (2024/2026), *Emilia & Emilia2* ([arXiv:2407.05361](https://arxiv.org/abs/2407.05361), [arXiv:2611.13614](https://arxiv.org/abs/2611.13614)); Li, X. et al. (2024/2026), *YODAS v1 & v3* ([arXiv:2406.00899](https://arxiv.org/abs/2406.00899), [arXiv:2609.29448](https://arxiv.org/abs/2609.29448)); Cieri, C. et al. (2004), *The Fisher Corpus*, LREC; Reece, A. et al. (2023), *The CANDOR Corpus*, Science Advances; Meta AI (2025), *Seamless Interaction* ([arXiv:2506.22554](https://arxiv.org/abs/2506.22554)); Nakata, W. et al. (2026), *DuplexChat* ([arXiv:2607.04941](https://arxiv.org/abs/2607.04941)); Gemmeke, J. F. et al. (2017), *AudioSet*, ICASSP; Mei, X. et al. (2023), *WavCaps* ([arXiv:2303.17395](https://arxiv.org/abs/2303.17395)); Xie, Z. et al. (2025), *CoTA / Audio-Reasoner* ([arXiv:2503.02318](https://arxiv.org/abs/2503.02318)).
2. **ASR, TTS & Neural Codec Benchmarks**: Srivastav, V. et al. (2025), *Open ASR Leaderboard* ([arXiv:2510.06961](https://arxiv.org/abs/2510.06961)); Qwen Team (2026), *Qwen3-ASR & Qwen3-TTS* ([arXiv:2601.21337](https://arxiv.org/abs/2601.21337), [arXiv:2601.15621](https://arxiv.org/abs/2601.15621)); FireRedTeam (2025), *FireRedASR* ([arXiv:2501.14350](https://arxiv.org/abs/2501.14350)); Anastassiou, P. et al. (2024), *Seed-TTS* ([arXiv:2406.02430](https://arxiv.org/abs/2406.02430)); Manku, R. R. et al. (2025), *EmergentTTS-Eval* ([arXiv:2505.23009](https://arxiv.org/abs/2505.23009)); Minixhofer, C. et al. (2025), *TTSDS2* ([arXiv:2506.19441](https://arxiv.org/abs/2506.19441)); Zhou, Y. et al. (2026), *VoxCPM2* ([arXiv:2606.06928](https://arxiv.org/abs/2606.06928)); Défossez, A. et al. (2024), *Moshi & Mimi* ([arXiv:2410.00037](https://arxiv.org/abs/2410.00037)); Della Libera, L. et al. (2025/2026), *FocalCodec, FocalCodec-Stream & ZipCodec* ([arXiv:2502.04465](https://arxiv.org/abs/2502.04465), [arXiv:2509.16195](https://arxiv.org/abs/2509.16195), [arXiv:2609.11642](https://arxiv.org/abs/2609.11642)); Wu, H. et al. (2026), *T-Mimi* ([arXiv:2601.20094](https://arxiv.org/abs/2601.20094)).
3. **Audio Understanding, Reasoning, Full-Duplex, Omni & Long-Audio Benchmarks**: Sakshi, S. et al. (2024), *MMAU* ([arXiv:2410.19168](https://arxiv.org/abs/2410.19168)); Kumar, S. et al. (2025), *MMAU-Pro* ([arXiv:2508.13992](https://arxiv.org/abs/2508.13992)); Ma, Z. et al. (2025), *MMAR* ([arXiv:2505.13032](https://arxiv.org/abs/2505.13032)); Chen, Y. et al. (2024), *VoiceBench* ([arXiv:2410.17196](https://arxiv.org/abs/2410.17196)); StepFun (2025), *Step-Audio-R1* ([arXiv:2511.15848](https://arxiv.org/abs/2511.15848)); Goel, A. et al. (2025), *Audio Flamingo 3* ([arXiv:2507.08128](https://arxiv.org/abs/2507.08128)); Qwen Team (2025/2026), *Qwen3-Omni & Qwen3.5-Omni* ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765), [arXiv:2604.15804](https://arxiv.org/abs/2604.15804)); Lin, G.-T. et al. (2025/2026), *Full-Duplex-Bench v1/v1.5/v2/v3* ([arXiv:2503.04721](https://arxiv.org/abs/2503.04721), [arXiv:2507.23159](https://arxiv.org/abs/2507.23159), [arXiv:2510.07838](https://arxiv.org/abs/2510.07838), [arXiv:2604.04847](https://arxiv.org/abs/2604.04847)); *VoiceAgentBench* ([arXiv:2510.07978](https://arxiv.org/abs/2510.07978)); *Tau-Voice* ([arXiv:2603.13686](https://arxiv.org/abs/2603.13686)); Li, M. et al. (2025), *Mind the Gap!* ([arXiv:2502.15919](https://arxiv.org/abs/2502.15919)) & SALT-NLP *CAVA* (`github.com/SALT-NLP/CAVA`); Li, Y. et al. (2024), *OmniBench* ([arXiv:2409.15272](https://arxiv.org/abs/2409.15272)); *WorldSense* ([arXiv:2502.04326](https://arxiv.org/abs/2502.04326)); *Daily-Omni* ([arXiv:2505.17862](https://arxiv.org/abs/2505.17862)); Fu, C. et al. (2024), *Video-MME* ([arXiv:2405.21075](https://arxiv.org/abs/2405.21075)); *OVO-Bench* ([arXiv:2501.05510](https://arxiv.org/abs/2501.05510)); *BLAB* ([arXiv:2505.03054](https://arxiv.org/abs/2505.03054)); *AudioMarathon* ([arXiv:2510.07293](https://arxiv.org/abs/2510.07293)); *VoiceGiraffe* ([arXiv:2605.27976](https://arxiv.org/abs/2605.27976)).
4. **Evaluation Red-Line Audits, Proxy Metrics, Statistics & Quantization Probes**: Kilgour, K. et al. (2019), *Fréchet Audio Distance* ([arXiv:1812.08466](https://arxiv.org/abs/1812.08466)); Gui, A. et al. (2024), *Adapting Fréchet Audio Distance for Generative Music Evaluation (`fadtk`)* ([arXiv:2311.01616](https://arxiv.org/abs/2311.01616)); Tjandra, A. et al. (2025), *Meta Audiobox Aesthetics* ([arXiv:2502.05139](https://arxiv.org/abs/2502.05139)); Iashin, V. et al. (2024), *Synchformer* ([arXiv:2401.16423](https://arxiv.org/abs/2401.16423)); *DEAF* ([arXiv:2603.18048](https://arxiv.org/abs/2603.18048)); *AudioJudge* ([arXiv:2507.12705](https://arxiv.org/abs/2507.12705)); *LALM-as-a-Judge* ([arXiv:2602.04796](https://arxiv.org/abs/2602.04796)); *ParaPairAudioBench* ([arXiv:2606.13477](https://arxiv.org/abs/2606.13477)); Geng, M. et al. (2026), *Text Scores Do Not Establish Performance on Lexically Non-Diagnostic Speech Tasks* ([arXiv:2609.26823](https://arxiv.org/abs/2609.26823)); Osakuade, O. & King, S. (2026), *Lexical Tone is Hard to Quantize* ([arXiv:2604.07467](https://arxiv.org/abs/2604.07467)); *AudioSafetyBench* ([arXiv:2604.08867](https://arxiv.org/abs/2604.08867)); *SACRED-Bench* ([arXiv:2511.10222](https://arxiv.org/abs/2511.10222)); *JALMBench* ([arXiv:2505.17568](https://arxiv.org/abs/2505.17568)).
