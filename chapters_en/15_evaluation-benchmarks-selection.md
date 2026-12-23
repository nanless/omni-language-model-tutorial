# Chapter 15: Datasets, Benchmarks, Evaluation Red Lines & Selection

🌐 [简体中文](../chapters/15_evaluation-benchmarks-selection.md) ｜ **English**

> **Prerequisites & Dual-Track Reading Guide**: This chapter belongs to **Gate 1A + 2b**. Readers should know Chapter 0's basic probability, linear algebra, and information theory, plus Chapters 3–14's core pipelines (including [Chapter 11](11_data-engineering-and-multimodal-pretraining.md) on data engineering). Designed as a practical **evaluation and selection methodology course** for engineers and beginners, it focuses on spotting distorted leaderboards, hand-computing core metrics, auditing four-layer licenses, and running hard-constraint Pareto selection. The full 88-corpus/benchmark catalog, complete SOTA tables, and 251-repo license ledger live in Layer-2 Reference Handbook [**`HB-06`**](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md), snapshot [`2026-12.json`](../reports/snapshots/2026-12.json), and claim audit [`evidence-review.md`](../docs/evidence-review.md#english). Under our dual-track layout, **§15.1–§15.6** form the required engineering core; on a first read you may skip `[★★ Advanced]` **§15.7**. All 16 zero-GPU verification experiments reside in [`chapter14_experiments.py`](../codes/chapters/ch14/chapter14_experiments.py).

> **Companion Handbooks & Browser Labs**: Cross-check benchmark errata and license terms in [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md), inspect end-to-end V2V latency waterfalls and cafe false-interruption testing in [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en), and evaluate the 50k-step quantization blindspot alongside single-GPU concurrency Pareto trade-offs in [Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en).

Across the previous thirteen chapters (including Chapter 11 on data engineering), we unpacked acoustic front-ends, neural codecs, omni backbones, speech recognition and synthesis, general audio reasoning, full-duplex dialogue, reinforcement learning, and streaming deployment. When an engineering team prepares to ship a speech or omni system to production, the hardest question is rarely "can we run a demo?"

Instead, three harsher realities take over: how to audit evaluation contamination and split leakage, how to separate genuine leaderboard gains from protocol artifacts, and how to make defensible selection decisions under four hard constraints—latency, cost, accuracy, and legal compliance.

In speech and audio AI, distorted evaluation is worse than no evaluation at all. A word error rate table that omits text-normalization rules can erase several percentage points of real formatting errors overnight. An absolute Mean Opinion Score (MOS) stitched across different listening panels may reflect nothing more than listener anchor drift, while a zero-shot TTS checkpoint under a permissive code license may legally block commercial launch due to inherited training-data clauses.

This chapter builds from concrete cases to full systems across seven steps. We open with a real contamination incident (§15.1), catch a broken leaderboard with four red lines and eight elements (§15.2), and derive edit distance, normalization, and `SIM-o`/`SIM-r` (§15.3).

We then dissect one complete leaderboard and anchor seven SOTA tracks (§15.4), audit and unblock one commercial stack across four license layers (§15.5), apply hard-constraint Pareto selection to four production scenarios (§15.6), and close with advanced arena statistics and $\mathrm{FAD}_\infty$ (§15.7).

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures | Experiments / Exercises |
|---|---|---|---|
| Decontamination Audit, Four Red Lines & 8-Element Reporting ([§15.1–§15.2](#sec-15-1)) | Eq. (15-1) | Fig. 128 | [`E15-05`](#e15-05), [`E15-07`](#e15-07), [`E15-09`](#e15-09) |
| WER/MER/cpWER Normalization Traps & `SIM-o`/`SIM-r` Inversion ([§15.3](#sec-15-3)) | Eq. (15-2)–Eq. (15-8) | Fig. 65, Fig. 66 | [`E15-01`](#e15-01)–[`E15-06`](#e15-06) |
| 7-Track Snapshot, 4-Layer Licensing & Pareto Selection Tree ([§15.4–§15.6](#sec-15-4)) | Eq. (15-9)–Eq. (15-10) | Fig. 67, Fig. 68, Fig. 129 | [`E15-08`](#e15-08)–[`E15-13`](#e15-13) |
| Bradley–Terry CIs, Judge Calibration & Bias-Reduced $\mathrm{FAD}_\infty$ ([§15.7](#sec-15-7)) | Eq. (15-11)–Eq. (15-17) | Fig. 160 | [`E15-14`](#e15-14)–[`E15-16`](#e15-16) |

---

<a name="sec-15-1"></a>

## 15.1 Evaluation Dataset Contamination Audit, Split-Leakage Defense, and Dual-Track Listening

<a name="sec-15-1-1"></a>

### 15.1.1 Evaluation Dataset Contamination, Split Leakage, and Provenance Audit

**Start with a real engineering incident**: Preparing to launch a commercial voice assistant, a startup downloaded the popular open multilingual corpus original `Emilia` to fine-tune zero-shot TTS and evaluated its audio LLM on `VoiceBench` (which reads text-only MMLU questions via TTS). Pre-launch legal and evaluation reviews both tripped alarms: bulk loading had pulled `CC-BY-NC-4.0` non-commercial shards into training—making the weights unsellable—while zeroing out the audio still let the model score `85%` from pure text pretraining memorization.

Industrial curation funnels and deduplication algorithms belong to [**Chapter 11**](11_data-engineering-and-multimodal-pretraining.md), while the exhaustive single-entity **88-corpus catalog** lives in Layer-2 Research Handbook [**`HB-06 §1A`**](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md). Around those two failure modes, audit **five contamination and leakage risks** before ingesting any benchmark:

1. **TTS-Revoiced Text Contamination ("blind-audio high score" illusion)**: Reading text sets like MMLU, TriviaQA, or BBH through TTS (`VoiceBench`, `OpenAudioBench`, `Big-Bench Audio`, `VoxEval`) lets LLM backbones score high via pure text recall. *Audit action*: Run paired "text-only vs. native-audio" ablations to verify true acoustic gain.
2. **Train-Test Acoustic Overlap**: Classic test sets (`LibriSpeech`, `VoxPopuli`, `GigaSpeech`, `AMI`) frequently overlap million-hour aggregators such as `YODAS v3` (`2609.29448`), `Granary` (`2505.13404`), and `Common Voice v25.0` (`1912.06670`). *Audit action*: Run Chapter 11's discrete-token MinHash and acoustic-fingerprint collision checks prior to ingestion.
3. **External Link Rot & Surviving-Split Drift**: Benchmarks tied to external video links (`AudioSet`, `AudioCaps`, `VGGSound`, `WorldSense`, `VoxConverse`) decay `15%–25%+` over time, silently shifting test sets across years. *Audit action*: Report exact surviving count $N$ and re-run baselines on one frozen local snapshot.
4. **Composite Split & Non-Commercial Inheritance Taint**: Single repositories routinely mix commercial and NC shards—such as clean `Emilia-YODAS` (CC-BY-4.0) vs. original `Emilia` / `Emilia2` (CC-BY-NC), `People's Speech` (CC-BY-SA mix), `DuplexChat` (MIT metadata pointers only; no podcast audio redistributed), `WavCaps` (BBC SFX NC), `LibriMix` (WHAM! NC), and `AudioSkills-XL` (OneWay NC). *Audit action*: Enforce shard-level allowlists separating `Emilia-YODAS` from unredistributed-audio and gated/NC corpora.
5. **Acoustic Register & Demographic Blindness**: Testing only clean studio healthy adult English (`LibriSpeech test-clean`, `LJSpeech`) conceals real noise, barge-in overlap, accents, dysarthria (`SAP`), and cross-species shifts (`BirdSet`). *Audit action*: Mandate dual-track "clean sanity + in-the-wild noisy/accented" splits (`URGENT24`, `HumDial-FDBench`).

Condense these five risks into a three-column intake checklist (all 88 corpus details in [`HB-06 §1A`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)):

| Contamination Type | Tell-Tale Symptom | First Audit Action |
|---|---|---|
| **1. TTS Text Contamination** | High score even with zeroed audio | Run text-only vs. audio ablation |
| **2. Train-Test Acoustic Overlap** | Public benchmarks shine, private sets crash | Run MinHash + acoustic fingerprint check |
| **3. Link-Rot Split Drift** | Same benchmark shrinks ~20% per year | Freeze local snapshot & report exact $N$ |
| **4. Mixed-Shard NC Taint** | Bulk repo load pulls NC shards into weights | Enforce shard-level license allowlists |
| **5. Studio-Domain Blindness** | Near-perfect clean score, wild noise fails | Pair with `URGENT24` & wild accented splits |

<a name="sec-15-1-2"></a>

### 15.1.2 Dual-Track Listening Strategy: 112 Shipped Synthetic WAVs and 16 Planned Real Short-Speech Anchors

Our zero-GPU code repository is designed for offline local reproducibility. Across the book, the repository ships **112 deterministic pure-NumPy synthetic WAVs** alongside a specification for **16 planned real short-speech human anchors**, with licensing and verification provenance governed by [`THIRD_PARTY_EN.md`](../codes/chapters/ch00/THIRD_PARTY_EN.md).

The synthetic audio track excels at **bit-exact determinism and mechanistic isolation**. Across the book's experimental chapters, precisely controlled harmonics, formants, phase truncation, quantization noise, and echo delays let your ears directly hear the physical causes of aliasing, fricative loss, chunk boundary clicks, and barge-in collisions. Clips within each comparison group share one explicit export gain so per-file peak normalization never masks loudness or distortion gaps.

Pure mathematical waveforms, however, cannot capture human vocal-tract micro-jitter, natural breathing pauses, regional accents, or complex Mandarin-English code-switched coarticulation. We therefore pair them with a **16-clip planned real short-speech anchor specification**: each 2–4 s anchor is clipped strictly from redistributable **CC0 or CC-BY-4.0** corpora covering diverse voices, high-frequency fricatives (`/s/`, `/sh/`), Mandarin tonal sandhi, code-switching, natural laughter/sighs, and light real ambient noise.

Governance of these 16 real anchors follows three transparency rules. First, never fabricate or hotlink dead third-party URLs. Second, register every clip's public source file, exact start/end timestamps, checksum, and full author attribution in [`THIRD_PARTY_EN.md`](../codes/chapters/ch00/THIRD_PARTY_EN.md) under its original license without relicensing. Third, blind-test real anchors alongside synthetic probes before release so models neither break signal physics nor sound metallic or flat on genuine human voices.

---

<a name="sec-15-2"></a>

## 15.2 Four Audio Evaluation Red Lines and the Eight-Element Performance Reporting Protocol

<a name="sec-15-2-1"></a>

### 15.2.1 The Eight-Element Reporting Protocol and a "30-Second Broken-Table Drill"

Why is it often meaningless to drop two papers claiming "2.4% WER on LibriSpeech" or "72% on MMAU" into the same table? Because missing context hides incompatible protocols. To squeeze out apples-to-oranges inflation, every quantitative claim in this book, in technical reports, or in launch reviews must disclose **eight required elements**:

1. **Dataset & Exact Split**: State corpus version and partition—e.g., LibriSpeech `test-clean` (2,620 utterances); original MMAU `test-mini` and revised `v05.15.25` must never be mixed.
2. **Acoustic & Task Condition**: Specify zero-shot vs. fine-tuned, clean close-talk vs. far-field reverberant, audio-only vs. audiovisual, and direct decoding vs. chain-of-thought (`+Think`).
3. **Algorithmic & Causal Setup**: Record exact checkpoint, parameter count, quantizer depth $Q$, codebook size $V$, frame rate (Hz), bitrate (kbps), and lookahead frames.
4. **Exact Metric Definition & Polarity**: Distinguish `PESQ-WB` vs. `PESQ-NB`, `SIM-o` vs. `SIM-r`, text normalizer version, and direction ($\uparrow$ higher-is-better vs. $\downarrow$ lower-is-better).
5. **Matched Baseline**: Include human/ground-truth ceilings, random floors, or classic baselines re-run under the identical script (e.g., Whisper-large-v3 or a cascade baseline).
6. **Aggregation & Confidence**: Specify micro vs. macro averaging, sample size $N$, random seed, or 95% confidence intervals (CI) so single-run noise is not mistaken for real gain.
7. **Hardware & Latency Context**: State inference hardware (GPU SKU or mobile SoC), concurrency $C$, Time-to-First-Audio (TTFA), and real-time factor (RTF / RTFx).
8. **Primary Source**: Cite exact arXiv ID and table number, official model card, or timestamped leaderboard snapshot.

> **🔍 30-Second Hands-On Drill: Spot Four Hidden Traps in a Mock Paper Table**
>
> Suppose a launch-review deck pastes the table below claiming "Model X sweeps every benchmark." Use the eight elements above and four red lines below to expose all 4 fatal flaws:
>
> | Claimed Metric | New Model X | Baseline Y | Hidden Evaluation Trap (Pause 5 Seconds First) |
> |---|---:|---:|---|
> | **MMAU Audio Reasoning** | `76.8%` (`v05.15.25`) | `71.4%` (original) | **Violates Element 1**: Revised vs. original differs by `5–6 pp` natively |
> | **Speaker Similarity** | `0.86` (`SIM-r`) | `0.79` (`SIM-o`) | **Violates Red Line 2**: `SIM-r` gains coloration bonus; compare only `SIM-o` |
> | **Video-MME Understanding** | `78.5%` (`w/ sub`) | `72.0%` (`w/o sub`) | **Violates Element 2**: Subtitles offer a text shortcut incomparable with raw AV |
> | **6-Stream Streaming RTF** | `0.28` (320 ms win) | `0.82` (80 ms hop) | **Violates Red Line 3**: Dividing by $4\times$ window hides real stalling `RTF = 1.14` |

<a name="sec-15-2-2"></a>

### 15.2.2 Four Non-Negotiable Audio Evaluation Red Lines

Built atop the eight-element protocol, acoustic physics and human psychoacoustics enforce four non-negotiable evaluation red lines.

![Figure 128: Four Audio Evaluation Red Lines (Visual Proofs) and Eight-Element Aligned Baseline](../figures_en/fig128_concept_four_eval_redlines.png)

Read **Figure 128** across all four visual proof boxes and down to the eight-element base:

1. **Top row — Red Lines 1 & 2 (Blind panels, proxy ceiling & `SIM-o` rule)**: Top-left Card 1 shows identical audio shifting from `3.82` (low-qual) to `2.99` (high-qual)—a **`+0.83` fake gap** cured by side-by-side blind `CMOS [-3..+3]` + 95% CI. Top-right Card 2 pairs the `UTMOS` curve bending into `Inversion` near the human ceiling with the green solid `SIM-o` arrow against `Raw ref` versus the inflated red dashed `SIM-r` arrow against `Codec rec`, plus `Judge swap flips 52%` requiring swap-order runs and human calibration.
2. **Bottom row — Red Lines 3 & 4 (Streaming hop RTF & 3-probe artifact gate)**: Bottom-left Card 3 draws a 75%-overlap window ($D_{\mathrm{win}} = 320\ \mathrm{ms}$, $D_{\mathrm{hop}} = 80\ \mathrm{ms}$, $T_{\mathrm{compute}} = 91\ \mathrm{ms}$): dividing by $D_{\mathrm{win}}$ fabricates `Fake RTF = 0.28` (`4× low`) whereas dividing by $D_{\mathrm{hop}}$ reveals `True RTF = 1.14 (over RT!)`. Bottom-right Card 4 lines up the three mandatory artifact probes—① `Emotion / SER` (`6-bit` ST `-0.13 chrF` vs. `RAVDESS -3.71 pp!`), ② `Tonal Pitch` $f_0$ contour continuity, and ③ `4–8 kHz Fricative` sibilant blur / `INT4` metallic buzz—enforcing that quantized or low-bitrate releases pass all three probes rather than signing off on `WER` alone.
3. **Bottom blue foundation**: All four red lines act as serial gates atop the eight-factor reporting base—failing any one can sink production audio quality.

Below are the quantitative proofs behind each red line:

**Red Line 1: Never compare absolute MOS across different listening panels**. Under ITU-T P.800 / P.808 Absolute Category Rating (ACR, 1–5), human raters do not apply a fixed ruler; they exhibit strong **context-relative anchoring (Range-Equalizing Bias)**. Placing the exact same TTS model among weak baselines pushes raters near 4.0, whereas placing the identical audio inside a near-human panel depresses it toward 3.0.

In experiment `E15-05`, placing a system with true quality 3.6 into a weak-anchor panel versus a strong-anchor panel (30 raters each) yields absolute MOS scores of **`3.818`** and **`2.989`**—a **`+0.830`-point phantom gap** caused purely by panel composition. By contrast, within-panel side-by-side Comparative MOS (CMOS, $-3$ to $+3$) or **MUSHRA** (ITU-R BS.1534, 0–100 continuous scale with hidden reference and low-pass anchors that auto-screen unreliable raters) tightens paired 95% CI half-width to **`0.091`** and faithfully recovers true ordering.

A one-line variance calculation explains why pairing works. Model listener $u$'s rating on system $s$ as $Y_{u,s} = q_s + b_u + \epsilon_{u,s}$, where $b_u \sim (0, \sigma_b^2)$ is the listener-and-panel offset and $\epsilon_{u,s} \sim (0, \sigma_\epsilon^2)$ is independent noise. Subtracting unpaired ratings $Y_{u,A} - Y_{v,B}$ across two panels leaves variance $2\sigma_b^2 + 2\sigma_\epsilon^2$ plus any non-zero panel bias, whereas pairing the same listener $u$ gives $Y_{u,A} - Y_{u,B} = (q_A - q_B) + (\epsilon_{u,A} - \epsilon_{u,B})$, canceling $b_u$ and collapsing variance from $2\sigma_b^2 + 2\sigma_\epsilon^2$ to $2\sigma_\epsilon^2$.

When running **[ITU-R BS.1534-3 (2015)](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1534-3-201510-I!!PDF-E.pdf)** MUSHRA trials on its `0–100` continuous scale (`Bad / Poor / Fair / Good / Excellent` in 20-point bands, stimuli around `10 s` and $\le 12\ \mathrm{s}$), every screen must include an **unprocessed hidden reference**, a **`3.5 kHz` low-pass standard anchor**, and a **`7.0 kHz` low-pass mid-quality anchor** (§5.1), followed by two mandatory **post-screening assessor exclusion gates (§4.1.2)**: discard any assessor who scores the hidden reference `< 90` on `> 15%` of test items, or scores the `7.0 kHz` mid-range anchor `> 90` on `> 15%` of test items. When most test systems cluster inside `80–100`, BS.1534-3 warns that MUSHRA saturates and evaluations should switch to ITU-R BS.1116 or side-by-side CMOS.

**Red Line 2. Compare proxy judgments with human listening.** [VoiceJudge](https://arxiv.org/html/2612.18832v1) pairs Chinese synthetic utterances with the same text and reference voice. On internal naturalness pairs, agreement with listeners was higher across systems than within a system. For reranking samples from one synthesizer, report within-system agreement separately and reserve an independent listening set.

- **UTMOS ceiling compression**: Once TTS approaches human quality (MOS $> 4.1$), UTMOS rewards overly smooth, flat prosody while penalizing natural human recordings with breathiness, laughter, or vivid pitch contours (`E15-15` shows UTMOS rank correlation inverting to `-1.0` among the top 4 systems).
- **VGGish-FAD high-frequency deafness & small-sample positive bias**: Legacy FAD uses a 16 kHz mono VGGish encoder completely blind above 8 kHz (missing sibilants and cymbal air), and suffers steep positive bias at small $N$ (switch to `fadtk` CLAP/EnCodec embeddings with $\mathrm{FAD}_\infty$ extrapolation).
- **Never conflate `SIM-o` with `SIM-r`**: Comparing generated speech against a prompt resynthesized through the model's *own* codec (`SIM-r`) counts shared codec artifacts as "speaker similarity," allowing lossy codecs to outscore faithful ones (derived in §15.3.3 and `E15-06`).
- **Reliability of audio model judges.** DEAF (`arXiv:2603.18048`) tests text dominance with conflicting cues. AudioJudge (`arXiv:2507.12705`) reports position bias. ParaPairAudioBench (`arXiv:2606.24648`) tests paralinguistic judgments on 5,175 audio pairs. LALM-as-a-Judge (`arXiv:2602.04796`) examines safety judgments in multi-turn dialogues. In the teaching simulation `E15-07`, text overrides audio in 84.0% of conflicts and swapping playback order reverses 52.0% of pairwise verdicts. Run both orders and compare against human judgments.

**Red Line 3: Strictly separate `streaming`, `strictly causal`, and measured real-time**. Many "streaming" models hide several frames or hundreds of milliseconds of **future lookahead** inside encoders or vocoders, making them chunked-streaming rather than strictly causal (zero lookahead). An even subtler distortion hides in the denominator of Real-Time Factor (RTF).

For a sliding-window streaming model with receptive-field window duration $D_{\mathrm{win}}$, newly advanced hop duration $D_{\mathrm{hop}}$ (following Appendix A Eq. `(21-5)` and Chapter 14 to avoid colliding with entropy $H$ or waiting time $W$), and single-pass compute time $T_{\mathrm{compute}}$, true real-time factor must normalize by the **hop duration** $D_{\mathrm{hop}}$:

$$
\mathrm{RTF}_{\mathrm{hop}} = \frac{T_{\mathrm{compute}}}{D_{\mathrm{hop}}}, \qquad
\mathrm{RTFx}_{\mathrm{hop}} = \frac{1}{\mathrm{RTF}_{\mathrm{hop}}}
\tag{15-1}
$$

Dividing instead by window duration $D_{\mathrm{win}}$ fabricates a deflated $\mathrm{RTF}_{\mathrm{win}} = T_{\mathrm{compute}} / D_{\mathrm{win}}$ that understates load by a factor of $D_{\mathrm{win}} / D_{\mathrm{hop}}$. In experiment `E15-09`, a non-causal model with $D_{\mathrm{hop}} = 80\ \mathrm{ms}$, $D_{\mathrm{win}} = 320\ \mathrm{ms}$, and 2-frame lookahead ($240\ \mathrm{ms}$ algorithmic latency) slows to $91.0\ \mathrm{ms}$ effective compute at 6 concurrent streams.

Its true $\mathrm{RTF}_{\mathrm{hop}} = \mathbf{1.1375} > 1$ guarantees playback stalls, yet window-normalized $\mathrm{RTF}_{\mathrm{win}} = 0.2844$ displays a deceptive false pass. By contrast, Meta **T-Mimi** (`arXiv:2601.20094`) decodes a strictly causal 80 ms block on a mobile CPU in 4.4 ms, delivering a genuine $\mathrm{RTF}_{\mathrm{hop}} = \mathbf{0.055}$.

Formally, the algorithmic framing latency of a chunked model with $L_{\mathrm{la}}$ lookahead frames is $L_{\mathrm{algo}} = D_{\mathrm{hop}}(1 + L_{\mathrm{la}})$—one hop to acquire the current chunk plus $L_{\mathrm{la}}$ future hops (giving `240 ms` at $D_{\mathrm{hop}} = 80\ \mathrm{ms}, L_{\mathrm{la}} = 2$). Whenever $T_{\mathrm{compute}} > D_{\mathrm{hop}}$, each hop incurs net compute debt $T_{\mathrm{compute}} - D_{\mathrm{hop}}$, so queue backlog grows at rate $(\mathrm{RTF}_{\mathrm{hop}} - 1)$ per real-time second: at $91.0\ \mathrm{ms}$ over an $80\ \mathrm{ms}$ hop, lag accumulates at $(91.0 - 80.0)/0.080 = \mathbf{+137.5\ \mathrm{ms/s}}$ (`8.25 s` per minute) until playback underruns.

**Red Line 4. Probe for artifacts.** Check emotional cues after enhancement, quantization or low-bitrate coding. Geng et al. (`arXiv:2609.26823v2`) compared Qwen2-Audio with FP16. The selected 6-bit allocation changed FLEURS by `-0.13 chrF` (95% interval `[-0.41, 0.10]`). RAVDESS accuracy fell from `70.12%` to `66.41%`, a **`-3.71 pp`** difference (95% speaker interval `[-6.05, -1.37]` pp, two-sided sign-flip $p=0.0148$). At 7 bits the differences were `-0.05 chrF` and `-1.17 pp`. The latter interval `[-2.73, 0.20]` pp includes zero.

> **🎧 Hear Red Line 4 Yourself (Direct Cross-Link to Chapter 14 Probe Audios)**: Why does "unchanged WER" not prove "unharmed audio"? Listen to Chapter 14's two counterexamples—[Full-INT4 Vocoder Metallic Buzz](../codes/chapters/ch13/audio/ch13_vocoder_full_int4_buzz.wav) (vs. [FP32 Clean Reference](../codes/chapters/ch13/audio/ch13_ref_fp32_speech.wav)) and [Encoder W4A4 Smeared Fricatives](../codes/chapters/ch13/audio/ch13_encoder_w4a4_fricative_degraded.wav) (vs. [Safe W4A8](../codes/chapters/ch13/audio/ch13_encoder_w4a8_fricative_clean.wav))—to lock in instant auditory intuition.

The T-Mimi report (`arXiv:2601.20094`; provenance in [`source-authority.md`](../docs/source-authority.md#english)) gives PESQ of 3.21 and 3.16 for converged full and mixed precision. At 50k steps the 8-bit and 4-bit scores are 2.74 and 2.32. Compare within each stage. For tonal languages also inspect pitch contours (`arXiv:2604.07467`), fricatives and paralinguistic cues.

---

<a name="sec-15-3"></a>

## 15.3 Mathematical Kernels of Objective Metrics, WER Normalization Traps, and Similarity Distortion

<a name="sec-15-3-1"></a>

### 15.3.1 Minimum Edit Distance WER / CER / MER and Multi-Speaker cpWER

Measuring transcript fidelity cannot rely on fixed-index comparison: dropping one word at the start would shift every subsequent word into an error. Minimum edit distance (Levenshtein distance) finds the shortest dynamic-programming edit path, decomposing all discrepancies into substitutions, deletions, and insertions normalized by reference length.

**Minimal Hand-Worked Example & $4 \times 4$ DP Table**. First warm up on a 3-word pair—reference `["we", "train", "fast"]` vs. hypothesis `["we", "serve", "fast"]`—filling the $4 \times 4$ edit table by taking the minimum of left, top, and top-left neighbors:

| $D(i, j)$ | $\varnothing$ | `we` | `serve` | `fast` |
|---|---:|---:|---:|---:|
| **$\varnothing$** | **0** | 1 | 2 | 3 |
| **`we`** | 1 | **0** ($\searrow$ match) | 1 | 2 |
| **`train`** | 2 | 1 | **1** ($\searrow$ sub) | 2 |
| **`fast`** | 3 | 2 | 2 | **1** ($\searrow$ match) |

Tracing the bold diagonal costs just 1 substitution (`train → serve`). Now expand to a 6-word pair exercising all three edit operations:

- Reference $R$: `["turn", "on", "living", "room", "warm", "lights"]` ($N = 6$);
- Hypothesis $H$: `["turn", "off", "living", "warm", "white", "lights"]` ($M = 6$).

Aligning segments shows 4 exact matches (`"turn"`, `"living"`, `"warm"`, `"lights"`, so $N_C = 4$), 1 substitution (`"on"` $\to$ `"off"`, $N_S = 1$), 1 deletion (`"room"`, $N_D = 1$), and 1 insertion (`"white"`, $N_I = 1$), totaling $1 + 1 + 1 = 3$ edits:

$$
\mathrm{WER} = \frac{N_S + N_D + N_I}{N} = \frac{1 + 1 + 1}{6} = 0.5000 \quad (50.00\%)
\tag{15-2}
$$

**General Recurrence & Multi-Speaker Extension**: Following global notation `N6` (using $N_D$ for deletions so it never collides with Chapter 3's discriminator $\mathcal{D}_\phi$), let $R = (r_1, \dots, r_N)$ and $H = (h_1, \dots, h_M)$. Define prefix edit cost $D(i, j)$ as the minimum edits turning $R_{1:i}$ into $H_{1:j}$, initialized by $D(i, 0) = i$ and $D(0, j) = j$, with recurrence for $1 \le i \le N,\ 1 \le j \le M$:

$$
D(i, j) = \min\!\Big\{
D(i-1, j-1) + \mathbb{I}[r_i \neq h_j],\;
D(i-1, j) + 1,\;
D(i, j-1) + 1
\Big\}
\tag{15-3}
$$

Backtracking from $(N, M)$ to $(0, 0)$ along minimizing transitions tallies diagonal matches $N_C$, diagonal substitutions $N_S$, vertical deletions $N_D$, and horizontal insertions $N_I$. Because every reference token is matched, substituted, or deleted—and every hypothesis token is matched, substituted, or inserted—two conservation laws always hold:

$$
N_C + N_S + N_D = N, \qquad
N_C + N_S + N_I = M, \qquad
\mathrm{WER} = \frac{N_S + N_D + N_I}{N_C + N_S + N_D}
\tag{15-4}
$$

Subtracting 1 from Eq. `(15-4)` gives $\mathrm{WER} - 1 = \frac{N_S + N_D + N_I - (N_C + N_S + N_D)}{N} = \frac{N_I - N_C}{N}$. Hence $\mathrm{WER} > 100\%$ holds if and only if $N_I > N_C$: substitutions and deletions alone can never push WER past `100%`—only excess insertions can. Also note that while the minimum total distance $D(N, M)$ is unique, equal-cost DP backtrack paths are not always unique and can shift counts between $N_S$ and $N_D + N_I$; scoring scripts must fix deterministic tie-breaking priorities so $N_S, N_D, N_I$ breakdowns stay reproducible.

Switching token granularity to individual characters yields **Character Error Rate (CER)**, mandatory for non-space-delimited scripts such as Chinese, Japanese, and Thai. For instance, in `E15-01`, comparing a 7-character Mandarin reference (*jintian tianqi feichang hao*, "the weather today is very good") against a hypothesis with one deleted character (*tian*) and one inserted character (*de*) yields an exact $\mathrm{CER} = 2/7 = 0.2857$.

For Mandarin-English code-switched speech, **Mixed Error Rate (MER)** splits CJK characters individually while keeping alphanumeric English words intact. This prevents one 7-letter English substitution from being inflated into 6 character penalties under CER, and stops unspaced Chinese clauses from fusing into one giant token under whitespace WER.

In multi-speaker meetings, clustered speaker IDs (`spk_0`, `spk_1`) lack fixed mapping to true identities (`spk_A`, `spk_B`), so naive per-channel WER breaks under label swaps. Standard **MeetEval** defines **concatenated minimum-permutation WER (cpWER)**: concatenate each speaker's utterances chronologically into $R_s$ and $H_s$ (padding missing tracks with empty strings), then minimize over all $K!$ bijections $\pi \in \mathfrak{S}_K$:

$$
\mathrm{cpWER} = \frac{\min_{\pi \in \mathfrak{S}_K} \sum_{s=1}^{K} \mathrm{Edit}\!\left(R_s,\, H_{\pi(s)}\right)}{\sum_{s=1}^{K} |R_s|}
\tag{15-5}
$$

Solving Eq. `(15-5)` does not require brute-forcing all $K!$ permutations. Forming the $K \times K$ bipartite cost matrix $C_{s,r} = \mathrm{Edit}(R_s, H_r)$ casts `cpWER` as a linear assignment problem solved exactly in polynomial time $O(K^3)$ by the **Hungarian (Kuhn–Munkres) algorithm**: at $K = 15$ speakers, that requires $15^3 = \mathbf{3{,}375}$ operations instead of $15! \approx 1.3 \times 10^{12}$ permutations. Contrast `cpWER` with **ORC-WER** (Optimal Reference Combination WER): `cpWER` enforces one speaker mapping across the entire meeting to penalize speaker swaps, whereas `ORC-WER` assigns each reference utterance independently to whichever output stream minimizes edits, isolating transcription quality when diarization or speaker count is absent.

**Degenerate Limit & Numerical Checks**: First, when an ASR model loops during silence or noise (e.g., 2-word reference `"hello world"` followed by four hallucinated repeats of `"thank you"`, $N_I = 8, N = 2$), $\mathrm{WER} = 4.00$ (**400%**, verified in `E15-01`). Because WER is unbounded above, a single hallucination loop can skew corpus-wide micro-average WER.

Second, in `E15-04`'s 3-speaker, 25-word meeting with two swapped speaker labels and 1 real substitution, naive unpermuted WER explodes to **`72.00%`**, whereas Eq. `(15-5)` recovers the exact **`4.00%`** `cpWER` ($1/25$).

**ASR Statistical Significance: Paired Bootstrap ($B = 10{,}000$) and MAPSSWE**. When two ASR systems differ by `0.2–0.4 pp` WER on the same test set, point estimates cannot separate real gains from test-set luck, and unweighted paired $t$-tests on sentence WERs distort length weighting while ignoring speaker correlation. Follow **Bisani & Ney paired bootstrap resampling** (ICASSP 2004, `doi:10.1109/ICASSP.2004.1326009`): draw $M$ paired utterances (or speaker blocks to preserve within-speaker dependence) with replacement across $B = 10{,}000$ replicates, recompute the **length-weighted micro-average difference** $\Delta\mathrm{WER}^{(b)} = \bigl[\sum_{m=1}^{M}(e_{A,i_m^{(b)}} - e_{B,i_m^{(b)}})\bigr] / \sum_{m=1}^{M} N_{i_m^{(b)}}$ on each replicate, extract the $2.5\%$ and $97.5\%$ quantiles for the $95\%$ CI, and report Probability of Improvement $\mathrm{POI} = B^{-1}\sum_{b=1}^{B}\mathbb{I}[\Delta\mathrm{WER}^{(b)} < 0]$.

Pair this bootstrap interval with NIST `sclite`'s **MAPSSWE** (Matched-Pairs Sentence-Segment Word Error test, Gillick & Cox, ICASSP 1989, `doi:10.1109/ICASSP.1989.266481`), which cuts transcripts at doubly-correct alignment boundaries into quasi-independent segments to test paired error differences.

**Failure Boundary**: Reporting corpus micro-average WER alone conceals both silence-loop insertion spikes and asymmetric text normalization; production audits should fix WER/CER/MER by script, require `cpWER` for multi-speaker transcripts, and disclose $N_S / N_D / N_I$ alongside per-utterance medians.

<a name="sec-15-3-2"></a>

### 15.3.2 Five Empirical Traps of the Whisper Text Normalizer & 5-Sentence Raw Audit

Hugging Face's Open ASR Leaderboard runs OpenAI's Whisper English text normalizer before scoring WER, unifying casing, punctuation, US/UK spelling, and spoken numbers. While helpful for removing surface formatting noise, it routinely creates **five engineering traps**:

1. **Inverse Text Normalization (ITN) hides numeric/currency bugs**: Rewriting `"$500"` as `"500 dollars"` or `"twenty twenty six"` as `"2026"` trims several WER points across formats, yet in finance, medical dosing, or phone numbers, ITN formatting bugs are precisely the failures users notice most.
2. **Blindness to punctuation, hyphens, and contractions**: Stripping commas, periods, hyphens, and expanding contractions (`don't` $\to$ `do not`, `thirty-five` $\to$ `35`) makes readability, sentence segmentation, and downstream LLM chunking quality invisible in normalized WER.
3. **Code-switching & full-width punctuation breakage**: Applying English whitespace splitting and ASCII punctuation regexes to Mandarin-English code-switched sentences collapses unspaced Chinese clauses into one token or misses full-width Chinese punctuation (such as `U+FF0C` and `U+3002`), creating widespread false errors.
4. **Asymmetric one-sided normalization mismatch**: Normalizing hypotheses without applying the identical normalizer to references (or running mismatched normalizer versions) injects tens of percentage points of spurious error onto semantically identical transcripts.
5. **Silence-loop insertions dominating micro-average WER**: Encoder-decoder models like Whisper occasionally emit repeated thank-you loops over long silence; a single long insertion distorts corpus micro-WER, so always inspect medians alongside $N_S / N_D / N_I$ breakdowns.

**Inspect all 5 raw sentences from `E15-02` to see why WER plunges from `62.50%` to `3.03%` and spikes back to `71.88%`**:

| Trap Category | Human Reference (Ref) | Model Hypothesis (Hyp) | Real Semantic Error? |
|---|---|---|---|
| **1. Currency & Year** | `Please transfer $500 before twenty twenty six.` | `Please transfer five hundred dollars before 2026.` | No (format only) |
| **2. Contraction & Hyphen** | `We don't have thirty-five tickets left!` | `We do not have thirty five tickets left` | No (expansion only) |
| **3. UK vs. US Spelling** | `The colour of the centre was recognised.` | `the color of the center was recognized` | No (regional spelling) |
| **4. Percent & Comma** | `Growth reached 15% with 1,200 users.` | `growth reached fifteen percent with 1200 users` | No (number format) |
| **5. Lone True City Error** | `Book a flight to Boston tomorrow.` | `Book a flight to Austin tomorrow.` | **Yes (`1/33` real word error)** |

![Figure 65: Five Whisper Text Normalizer Traps and Code-Switched MER Calibration Bias](../figures_en/fig65_ch13_wer_normalizer_bias.png)

Read **Figure 65** in three steps—English normalization bars on the left, code-switching calibration on the right, then the bilateral lock rule:

1. **Panel `(a)` Four English normalization modes (`E15-02`, `↓ Lower WER (real)`)**: Across those 5 sentences, only `Boston → Austin` is genuine (green dashed line `1/33 = 3.03%`). Raw unnormalized scoring inflates error to **`62.50%`**, basic punctuation/case stripping still sits at **`44.12%`**, bilateral Whisper normalization isolates **`3.03%`**, and asymmetric hypothesis-only normalization (rightmost red bar) explodes to **`71.88%`** (**`+68.85 pp`** ghost error; unrounded `68.84 pp` in `E15-02`).
2. **Figure 65(b), `E15-03`.** Blue bars show the equivalent pair. In the red pair (“please open the Whisper model”), only `Whisper` changes to `WavLM`. The Mandarin text has three Han characters before the name and two after it. Whitespace separates the two groups from the name, so WER counts three reference units and gives 1/3 (33.33%). CER counts 6/12 (50.00%). MER treats each Han character and each English word as one unit, giving 1/6 (16.67%).
3. **Production rule**: Always run the identical version-pinned normalizer on both reference and hypothesis, use `MER` for CJK–Latin code-switching, and report raw alongside normalized scores.

Keep the scale jump from synthetic probes to full corpora in perspective: `E15-02` packs dense format mismatches into 33 words to isolate the mechanism (`62.50%` to `3.03%`), whereas on real number-heavy benchmarks such as Earnings22 or SPGISpeech, toggling the Whisper normalizer still shifts corpus WER by **`2–4 pp`**—enough to flip leaderboard ranks. As an operator, a clean normalizer $\mathcal{N}$ must be **idempotent**, $\mathcal{N}(\mathcal{N}(x)) = \mathcal{N}(x)$, yet it is strictly **lossy and non-invertible**: once `"$500"` collapses to `"500 dollars"` or casing and punctuation vanish, downstream ITN formatting errors and named-entity (NER) boundaries cannot be recovered from normalized text alone.

<a name="sec-15-3-3"></a>

### 15.3.3 Hyperspherical Coloration Bias and Rank Inversion Between `SIM-o` and `SIM-r`

Zero-shot voice-cloning evaluations map speech onto a unit hypersphere via a speaker-verification encoder (e.g., WavLM-Large TDNN) and measure timbre closeness via cosine inner product. Picture two perpendicular compass arrows: **due north ($\mathbf{u}_s$) marks true speaker identity, and due east ($\mathbf{c}$) marks a codec's electronic "coloration" artifact**.

If you pass the prompt through the model's *own* codec before comparing it to generated speech (`SIM-r`), you bend the originally north-pointing prompt eastward too. Even when true speaker timbre (north component) degrades sharply, both clips share the eastward coloration vector and score an artificially high dot product!

**3D Orthogonal-Subspace Hand Example**. Consider three mutually orthogonal unit directions on the hypersphere: true speaker identity $\mathbf{u}_s$, target utterance content/prosody $\mathbf{v}_1$, and codec coloration $\mathbf{c}$. Set the raw prompt embedding to $\mathbf{e}_{\mathrm{ref}} = \mathbf{u}_s$, and model resynthesized-prompt and generated-speech embeddings as:

$$
\mathbf{e}_{\mathrm{resyn}} = \frac{\alpha \mathbf{u}_s + \beta_{\mathrm{col}} \mathbf{c}}{\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}}, \qquad
\mathbf{e}_{\mathrm{gen}} = \frac{\gamma \mathbf{u}_s + \eta \mathbf{v}_1 + \beta_{\mathrm{col}} \mathbf{c}}{\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}}
\tag{15-6}
$$

Here $\alpha, \gamma > 0$ weight preserved speaker identity, $\eta > 0$ weights content shift, and $\beta_{\mathrm{col}} \ge 0$ measures codec coloration strength (explicitly subscripted to distinguish it from DPO inverse temperature $\beta_{\mathrm{DPO}}$ and §15.7.1 strength parameters $\beta_i$). Compare high-fidelity Codec A ($\alpha = 0.96, \gamma = 0.80, \eta = 0.55, \beta_{\mathrm{col}} = 0.08$) against heavily colored lossy Codec B ($\alpha = 0.70, \gamma = 0.65, \eta = 0.50, \beta_{\mathrm{col}} = 0.72$).

First compute `SIM-o` against the original prompt: Codec A scores $0.80 / \sqrt{0.80^2 + 0.55^2 + 0.08^2} = 0.80 / 0.9741 \approx \mathbf{0.8213}$, whereas Codec B scores $0.65 / \sqrt{0.65^2 + 0.50^2 + 0.72^2} = 0.65 / 1.0913 \approx \mathbf{0.5956}$. Codec A genuinely leads by `0.226`.

Now compute `SIM-r` against the resynthesized prompt, introducing numerator cross-term $\alpha\gamma + \beta_{\mathrm{col}}^2$: Codec A edges to $(0.96 \times 0.80 + 0.0064) / (0.9633 \times 0.9741) = 0.7744 / 0.9384 \approx \mathbf{0.8252}$, while lossy Codec B vaults to $(0.70 \times 0.65 + 0.5184) / (1.0042 \times 1.0913) = 0.9734 / 1.0959 \approx \mathbf{0.8883}$. Inferior Codec B falsely beats Codec A by `+0.063`.

**Closed-Form Bias Derivation**: Taking inner products of Eq. `(15-6)` with $\mathbf{e}_{\mathrm{ref}}$ and $\mathbf{e}_{\mathrm{resyn}}$ via orthogonality $\mathbf{u}_s \perp \mathbf{v}_1 \perp \mathbf{c}$ yields exact closed-form `SIM-o`, `SIM-r`, and systematic inflation bias $\Delta_{\mathrm{SIM}}$:

$$
\begin{aligned}
\mathrm{SIM\text{-}o} &= \mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{ref}} = \frac{\gamma}{\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}}, \\
\mathrm{SIM\text{-}r} &= \mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{resyn}} = \frac{\alpha\gamma + \beta_{\mathrm{col}}^2}{\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}\,\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}}, \\
\Delta_{\mathrm{SIM}} &= \mathrm{SIM\text{-}r} - \mathrm{SIM\text{-}o} = \frac{\beta_{\mathrm{col}}^2 - \gamma\!\left(\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2} - \alpha\right)}{\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}\,\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}}
\end{aligned}
\tag{15-7}
$$

**Degenerate Limit & Numerical Checks**: First, for a perfectly transparent codec ($\beta_{\mathrm{col}} \to 0$), $\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2} \to \alpha$, so both numerator terms vanish, $\Delta_{\mathrm{SIM}} = 0$, and `SIM-r` collapses exactly to `SIM-o`.

Second, rationalizing $\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2} - \alpha = \frac{\beta_{\mathrm{col}}^2}{\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2} + \alpha}$ rewrites the numerator of Eq. `(15-7)` as $\beta_{\mathrm{col}}^2\left(1 - \frac{\gamma}{\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2} + \alpha}\right)$. Whenever the natural bound $\gamma < \alpha + \sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}$ holds, the bracket is strictly positive—proving that any nonzero coloration ($\beta_{\mathrm{col}} > 0$) systematically inflates `SIM-r` over `SIM-o`.

Third, check the catastrophic identity-collapse limit $\alpha, \gamma \to 0$ with nonzero coloration $\beta_{\mathrm{col}} > 0$, where target speaker timbre disappears completely. Eq. `(15-7)` immediately gives $\mathrm{SIM\text{-}o} \to 0$, truthfully reporting zero voice match, yet $\mathrm{SIM\text{-}r} \to \frac{\beta_{\mathrm{col}}}{\sqrt{\eta^2 + \beta_{\mathrm{col}}^2}}$—at $\beta_{\mathrm{col}} = 0.68, \eta = 0.55$, `SIM-o` collapses to `0` while `SIM-r` still reads **`0.778` (`> 0.7`)**, handing a passing score to an identity-free clip.

In `E15-06`'s 64-dim noisy hypersphere simulation (120 utterances), the script uses its own parameter set: Codec A sets $\alpha = 0.95, \gamma = 0.78, \eta = 0.60, \beta_{\mathrm{col}} = 0.10$, and Codec B sets $\alpha = 0.72, \gamma = 0.66, \eta = 0.55, \beta_{\mathrm{col}} = 0.68$ (theoretical bias `+0.2617`, distinct from the hand-worked example's `+0.2927`). Codec A scores `SIM-o = 0.7867` / `SIM-r = 0.7911`, while colored Codec B scores `SIM-o = 0.6019` / `SIM-r = 0.8609`, cleanly reproducing rank inversion. Across papers or models, **adopt only `SIM-o`**; reserve `SIM-r` strictly for acoustic-model ablations holding the codec fixed.



![Figure 66: Three Audio Evaluation Red Lines — Cross-Panel MOS Drift, UTMOS Ceiling Compression, and SIM-o vs. SIM-r Coloration Inversion](../figures_en/fig66_ch13_proxy_vs_human_mos.png)

Read **Figure 66** strictly left to right `(a) → (b) → (c)` to lock in all three subjective and proxy red lines:

1. **Panel `(a)` Red Line 1 (Cross-Panel MOS vs. Same-Panel CMOS)**: The center dashed divider separates two independent axes—left blue `Absolute MOS (1–5)` shows identical audio scoring `3.818` in a weak-anchor panel yet dropping to `2.989` in a strong-anchor panel (**`Δ = +0.83 pts`** fake drift), while right teal `Paired CMOS` starts from `CMOS = 0 Base` and measures **`+1.345 ± 0.091`** with zero anchor drift and tight confidence bounds.
2. **Panel (b)** uses seven illustrative points to show saturation. The green series is strictly increasing, so its rank correlation is 1. The label 0.67 refers to a separate evaluation. E15-15 uses eight observations and must be computed independently.
3. **Panel `(c)` Red Line 2 (Proxy Distortion: `SIM-o` vs. `SIM-r` Rank Inversion)**: Solid green `SIM-o` clearly shows faithful Codec A (`0.7867`) beating colored Codec B (`0.6019`). Switching to hatched red `SIM-r` injects `+0.26` shared coloration, vaulting Codec B to **`0.8609`** ahead of Codec A (`0.7911`)—a complete rank inversion.

> **Change the reference language as a control.** The [cross-lingual voice preservation study](https://arxiv.org/html/2612.14337v2) uses Mandarin–English EMIME. A language mismatch can reverse the ranking of two outputs. Hold the candidates and evaluator fixed, then switch the language of the same reference speaker. Report pairwise agreement with listeners separately from agreement with a target-language reference score. The latter is a proxy.

<a name="sec-15-3-4"></a>

### 15.3.4 Full-Stack Objective Evaluation Metric Reference (With Beginner Intuitive Scales)

Beyond edit distance and speaker similarity, audio and omni evaluation spans four major metric families. The table below pairs each family with a **beginner intuitive ruler** (full distributional derivations in §15.7 and Appendix C §23.3):

| Metric Family | Core Metrics & Polarity | Beginner Intuitive Ruler | Valid Scope & Main Limitations |
|---|---|---|---|
| **Full-Reference Signal** | **SI-SDR** ($\uparrow$), **PESQ-WB** ($\uparrow$), **STOI** ($\uparrow$), **ViSQOL v3** ($\uparrow$), **MCD** ($\downarrow$) | `PESQ` max 4.64 / `3.2` broadcast / `2.3` phone-degraded; `STOI >0.90` intelligible; `SI-SDR >20 dB` transparent / `<10 dB` harsh | Codec recon, denoising, separation; inapplicable directly to generative TTS (phase resampling); PESQ caps at 16 kHz |
| **Reference-Free Perceptual** | **UTMOS/v2**, **DNSMOS P.835**, **NISQA**, **SCOREQ**, **Audiobox-Aesthetics** (all $\uparrow$) | `UTMOS >4.1` enters high-score compression zone; `Audiobox` CE/CU/PC/PQ scale `1–10` (`>7.5` strong) | Fast screening for TTS, SFX, music; pair high-fidelity ranges with human blind tests to prevent over-smoothing |
| **Distributional & Sync** | **`fadtk` $\mathrm{FAD}_\infty$** ($\downarrow$), **KLD** ($\downarrow$), **CLAP** ($\uparrow$), **TTSDS2** ($\uparrow$), **DeSync** ($\downarrow$) | `DeSync <0.4 s` tight AV lock; `TTSDS2` holds $\rho=0.67$ across 5 axes; $\mathrm{FAD}_\infty$ requires checking the extrapolation range | Realism, prompt alignment, AV sync; CLAP lacks event-order sensitivity |
| **Full-Duplex & Agent** | **TOR / FIR / JSD** ($\downarrow$), **Stop Latency** ($\downarrow$), **TS / PF** ($\uparrow$), **$\mathrm{pass}^k$** ($\uparrow$) | At fixed success probability 0.8, all four independent trials succeed with probability 0.4096 ($\mathrm{pass}^4$); inspect both p50 and p95/p99 tails | Real-time dialogue & tool-calling voice agents; distinguish a trial from a dialogue turn |

[The original $\tau$-bench definition](https://arxiv.org/html/2406.12045v1) repeats a complete task $k$ times. A task succeeds only if every trial succeeds. For one task, let $p$ be the fixed probability of a successful call. Under independent, identically distributed trials, multiplying the $k$ probabilities gives

$$
\mathrm{pass}^k = p^k
\tag{15-8}
$$

For $N$ equally weighted tasks with probabilities $p_i$, average the individual results: $\mathrm{pass}^k=N^{-1}\sum_{i=1}^N p_i^k$. For two tasks with $p_1=1$ and $p_2=0$, this gives $\mathrm{pass}^4=1/2$. Raising their mean to the fourth power gives $1/16$. A reported average alone cannot identify repeat reliability. `E15-08` uses hypothetical fixed probabilities.

---

<a name="sec-15-4"></a>

## 15.4 From Dissecting One Leaderboard to Seven Frontier Anchors (2026-12 Snapshot)

Live leaderboards and commercial API prices shift quarterly, so stuffing dozens of rapidly expiring mega-tables into a textbook exhausts readers without building intuition. This section takes the opposite path: **memorize 1 compact Top-10 quick-card → dissect 1 Open ASR board step by step → survey the remaining six tracks through lean Pareto tables**. All 88 benchmarks, complete seven-matrix tables, and quarterly logs reside in Layer-2 Reference Handbook [**`HB-06` (Benchmarks, Errata, and Licenses)**](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md), snapshot [`2026-12.json`](../reports/snapshots/2026-12.json), and source guide [`benchmark-sources.md`](../docs/benchmark-sources.md#english).

> **Beginner Top-10 Core Benchmarks & 2026-12 Commercial Anchors Quick-Card (Lock These 10 Anchors First)**
>
> | Track | Primary Anti-Saturation Benchmarks | Commercial-Clean Open Anchors (Apache-2.0 / CC-BY) | Closed Upper Bound | #1 Trap to Avoid |
> |---|---|---|---|---|
> | **ASR** | Open ASR (9-Set w/ `URGENT24`) | `Qwen3-ASR-1.7B` / `Parakeet-TDT v2/v3` / `Cohere Transcribe 2` | `Voxtral Transcribe 3` | Keep June and December results separate from the original eight sets |
> | **Zero-Shot TTS** | `Seed-TTS-Eval` + `CV3-Eval` + `TTSDS2` | `Qwen3-TTS-12Hz-1.7B` / `CosyVoice 3` | `MiniMax-Speech` | Avoid Emilia-NC weights; compare only `SIM-o` |
> | **Neural Codec** | `LibriSpeech` + `MUSHRA` | `MOSS-Audio-Tokenizer` / `Qwen-TTS-12Hz` / `Mimi` | — | Match bitrate and strict causal lookahead |
> | **Audio Understanding** | `MMAU-Pro` + `MMAR` + `HalluAudio` | `Qwen3-Omni-30B-A3B` / `Fun-Audio-Chat` | `Qwen3.5-Omni-Plus` / `Gemini 3.1 Pro` | Run text-only ablation against TTS contamination |
> | **Full-Duplex / Agent** | `Full-Duplex-Bench v3` + $\tau^3$-Voice | `MiniCPM-o 4.5` / `Moshi` / `vLLM-Omni` | `gpt-live-1.1` / `gemini-4-live` | Always test $\mathrm{pass}^4$ and valid JSON rate |

<a name="sec-15-4-1"></a>

### 15.4.1 Leaderboard Forensics Demo (Matrix 1): Dissecting Open ASR Legacy 8-Set vs. 2026 `URGENT24`

The legacy eight-set evaluation (`arXiv:2510.06961`) includes AMI, Earnings22, GigaSpeech, LibriSpeech clean and other, SPGISpeech, TED-LIUM v3 and VoxPopuli. In the revised suite, URGENT24 and Voice Arena Monsoon replace some of these splits.

On [20 May 2026](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard/blob/main/init.py), the board removed TED-LIUM v3. The [Qwen3-ASR-1.7B-hf card](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) reports `5.59%` over seven sets on 26 June. This mean belongs to neither the eight-set nor the nine-set ranking. The seven public sets used for December throughput also differ from the June sets.

[Open ASR v1.18.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) averages WER over nine sets, including two hidden sets. The H200 RTFx column pools only the seven public sets. [IBM Table 6](https://arxiv.org/html/2609.20104v1) reports a separate H100 run with batch size 128, greedy decoding and a first-stage checkpoint. The two Granite speeds do not isolate a hardware effect.

| Model (Params) | Legacy 8-Set $\downarrow$ | 2026 9-Set $\downarrow$ | `URGENT24` $\downarrow$ | RTFx $\uparrow$ | License & Frontier Role |
|---|---:|---:|---:|---:|---|
| **Cohere Transcribe 2** (2.0B / Nano) | N/A | **4.97** / 5.77 | **6.77** / 9.82 | H200 8,718 / **20,472** | Apache-2.0; 2026 noisy-speech leader |
| **IBM Granite 5.0 TurboCTC** (470M) | N/A | 7.41 (EN-v1) | 11.79 | H100 13,715 / H200 21,435 | Apache-2.0 (`2609.20104`); ultra-fast NAR |
| **Qwen3-ASR-1.7B** (AuT+LLM) | N/A | 6.15 | 9.93 | H200 836 | Apache-2.0; 30 langs + 22 ZH dialects |
| **NVIDIA Canary-Qwen-2.5B** | 5.63 | N/A | N/A | A100 418.28 | **CC-BY-4.0**; Legacy 8-set accuracy anchor |
| **NVIDIA Parakeet-TDT-0.6B** (v2 / v3) | 6.05 / 6.32 | N/A / 6.95 | N/A / 11.50 | A100 v2 3,386.02, v3 3,332.74 / H200 v3 14,320 | **CC-BY-4.0**; high-throughput speed anchor |
| **OpenAI Whisper-large-v3** (Baseline) | 7.44 | 8.24 | 13.73 | A100 145.51 / H200 471 | MIT; classic 99-lang reference baseline |

**Reading the table in four steps**:

1. **Check the baseline.** Whisper-large-v3 moves from `7.44%` to `8.24%` (+0.80 percentage points). Its `13.73%` on URGENT24 is just one component. The other splits also changed, so this difference alone cannot identify the effect of noise.
2. **Respect `N/A` cells**: `N/A` indicates that this table lacks a matched result—compare only within matching columns (e.g., 9-set `Cohere 4.97%`, `Qwen3-ASR 6.15%`, and `Whisper-v3 8.24%`).
3. **Compare paired measurements.** The [original study](https://arxiv.org/html/2510.06961v1) used an A100 and batches of 64 when memory allowed. Among the six systems in Figure 67(a), Canary has the lowest WER and Parakeet v2 the highest throughput. Qwen3-ASR lacks both eight-set values here. The `836×` speed covers only the seven public sets of the December suite.
4. **Check dedicated Mandarin splits separately**: English Open ASR never substitutes for Mandarin evaluation—in `Qwen3-ASR` Table 3, AISHELL-2 (`2.71%`) and SpeechIO (`2.88%`) decisively beat `Whisper-v3` (`5.06% / 7.56%`), alongside 4-set Mandarin anchor **`FireRedASR2S`** (`2.89%` mean CER, `2603.10420`; full breakdown in [`HB-06 §2.3`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)).

<a name="sec-15-4-2"></a>

### 15.4.2 Matrix 2: Zero-Shot TTS and Expressive Frontier Anchors

The five-column table below summarizes **Seed-TTS-Eval** (`2406.02430`) using `Whisper-large-v3` (EN), `Paraformer-zh` (ZH/Hard), and raw-prompt **`SIM-o`** (full multilingual breakdown in [`HB-06 §2.3`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)):

| Model (Scale) | Core Paradigm | EN (WER $\downarrow$ / SIM-o $\uparrow$) | ZH (CER $\downarrow$ / SIM-o $\uparrow$) | `test-hard` $\downarrow$ & License Boundary |
|---|---|---:|---:|---|
| **Human (Ground Truth)** | Real speech | `2.14` / `0.734` | `1.26` / `0.755` | N/A; includes natural reading slips |
| **Seed-TTS / MiniMax-Speech** | Closed ref | `2.25/0.762` · `1.65/0.692` | `1.12/0.796` · `0.83/0.783` | `7.59` / N/A. Chinese CER follows [VoxCPM2 Table 3](https://arxiv.org/html/2606.06928v1). MiniMax originally labeled the column WER |
| **Qwen3-TTS-12Hz-1.7B** | 12.5 Hz dual-track | **`1.24`** / N/A | `0.77` / N/A | N/A; **Apache-2.0**, [101 ms](https://arxiv.org/html/2601.15621v1) TTFA (1 request, 97 + 4 ms), 195/333 ms at concurrency 3/6 |
| **CosyVoice 3 (RL, 1.5B)** | LLM+CFM+DiffRO | `1.45` / `0.695` | **`0.71`** / `0.775` | **`5.66`**; **Apache-2.0** (`2505.17589`) |
| **F5-TTS / Voxtral-4B-TTS** | NAR-CFM / AR+FM | `1.83/0.647` · **`1.23`**/`0.628` | `1.56/0.741` · N/A | `8.67` / N/A; **blocked by `L05/L03` NC** |

Because clean read TTS now beats human WER and nears saturation, pair sign-off with four stress benchmarks: **`CV3-Eval`** (9+ languages and dialects), **`EmergentTTS-Eval`** (1,645 expressive/syntax stress prompts), **`InstructTTSEval`** (instruction control), plus distributional **`TTSDS2`** (5-factor $\rho = 0.67$) and **`Meta Audiobox-Aesthetics`** (4-axis CE/CU/PC/PQ).

<a name="sec-15-4-3"></a>

### 15.4.3 Matrix 3: Apples-to-Apples Neural Audio Codec Reconstruction Anchors

Locked to **LibriSpeech `test-clean`** (2,620 utterances) with explicit causality and bitrate; see [`source-authority.md`](../docs/source-authority.md#english) for primary-source rules, and Figure 17 in Chapter 3 for 17 configurations. See [`HB-06 §2.3`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md) for selected rows.

| Codec (Causal Frame) | Rate / Bitrate | PESQ-WB $\uparrow$ | STOI $\uparrow$ | UTMOS / SIM $\uparrow$ | License & Role |
|---|---|---:|---:|---:|---|
| **Ground Truth** | — / — | `4.64` | `1.00` | `4.09` / `1.00` | Mean MUSHRA for the original audio in [BigCodec Table I](https://arxiv.org/html/2409.05377v1) `91.84 ± 1.31` |
| **MOSS-Audio-Tokenizer** (Causal 80 ms) | `12.5 Hz` / `2.00 kbps` | **`3.41`** | **`0.96`** | N/A / **`0.95`** | **Apache-2.0** (`2602.10934`) |
| **Qwen-TTS-Tokenizer-12Hz** (Causal 80 ms) | `12.5 Hz` / `2.20 kbps` | [3.21](https://arxiv.org/html/2601.15621v1) (self-report) | **`0.96`** | **`4.16`** / **`0.95`** | **Apache-2.0** causal anchor |
| **Mimi (16 / 8 / 6 codebooks)** (causal 80 ms) | `12.5 Hz` / `2.20 · 1.10 · 0.83 kbps` | `2.88 / 2.25 / 1.99` | `0.94 / 0.91 / 0.89` | `3.87 · 3.56 · 3.43` / `0.87 · 0.73 · —` | **CC-BY-4.0**. Eight codebooks use [Llasa Table 1](https://arxiv.org/html/2502.04128v1). Figures 17 and 67(d) use 2.26 from [SAC Table 1](https://aclanthology.org/2026.acl-long.138.pdf#page=6). |
| **DualCodec / X-Codec2** (Non-causal) | `12.5 / 50 Hz` · `0.93/0.80` | `2.54 / 2.43` | `0.92` | `4.11/N/A` · `4.13/0.82` | X-Codec2 carries `L05` NC taint |
| **ZipCodec / FocalCodec-S** (Gen Causal) | `6.25 / 50 Hz` · **`0.80`** | N/A (phase-free) | N/A | `3.89/0.98` · `3.85/0.97` | dWER `2.83% / 3.68%`; ultra-low BR |

For a paired comparison, [MOSS Table 2](https://arxiv.org/pdf/2602.10934#page=8) reports English PESQ-WB of 3.41 and 3.19 for the 16-level MOSS tokenizer and Qwen respectively. The gap is 0.22. The corresponding Chinese scores are 2.96 and 2.62.

Two quantities need their own labels. **Distill-NeuCodec** (`2509.09550`) reports an encoding RTF of `0.003` for the 42M variant. This value does not characterize the 635M model or the full reconstruction path. **TaDiCodec** (`2508.16790`) reports `87.5 bps` for its text-aware diffusion configuration.

<a name="sec-15-4-4"></a>

### 15.4.4 Matrix 4: General Audio Understanding, Paralinguistics, and Acoustic Reasoning

Record the MMAU scorer version and separate coverage from accuracy on evaluated items. Missing prediction keys and empty strings change the denominator differently. [HB-06 §1B.1](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md) shows a two-question check.

Focused on **MMAU** (original vs. `v05.15.25` shifts `5–6 pp`), **MMAU-Pro** (49 skills), **MMAR** (4-tier reasoning), and **VoiceBench** (audit for TTS text contamination) in 6 columns. All ten specialized reasoning and hallucination benchmarks (`SAKURA`, `HalluAudio`, `WildSpeech-Bench`, `IFEval-Audio`, etc.) are cataloged in [`HB-06 §1B`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md):

| Model (Open & Scale) | MMAU $\uparrow$ | MMAU-Pro $\uparrow$ | MMAR $\uparrow$ | VoiceBench $\uparrow$ | Architecture & Compliance |
|---|---:|---:|---:|---:|---|
| **Qwen3.5-Omni-Plus** (Closed API) | **`82.2`** | N/A | `80.0` | **`93.1`** | Hybrid-attention MoE; MMSU `82.8` |
| **Gemini 3.1 Pro** (Closed API) | `81.1` | **`72.2`** | **`83.7`** | `88.9` | Closed deep-reasoning leader |
| **Step-Audio-R1.5** (Closed 32B) | `77.9` | N/A | N/A | N/A | `2604.25719`; MMSU **`79.03`**; Big-Bench Audio **`98.30`** |
| **Fun-Audio-Chat-30B-A3B** (Open MoE) | **`77.9`** | `59.9` | N/A | `85.6` | **Apache-2.0** (`2512.20156`) |
| **Qwen3-Omni-30B-A3B-Thinking** (Open) | `75.4` (Inst `77.5`) | N/A (Inst `62.9`) | **`66.4`** | **`88.8`** (Inst `85.5`) | **Apache-2.0** open anchor (closed Flash reports `77.6 / 89.5`) |
| **Qwen2.5-Omni-7B** (Open Baseline) | `65.6` (`v05` `71+`) | `52.2` | `56.7` | `74.1` | **Apache-2.0** (3B is `L01` NC) |

<a name="sec-15-4-5"></a>

### 15.4.5 Matrix 5: Full-Duplex Dialogue and Voice Agent Tool-Use Anchors

Keep the [Full-Duplex-Bench v3](https://arxiv.org/html/2604.04847v1) tool-use results and the [$\tau^3$-Voice submissions](https://github.com/sierra-research/tau2-bench/tree/d92229001ad574251e4696545abcae1e74c3edaf/web/leaderboard/public/submissions) on separate rows. The latter average three domains. Compare only runs with the same user simulator version. See [HB-06 §2.3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md) for the other protocols.

| System | FDB-v3 Pass@1 $\uparrow$ | FDB-v3 task time / interruption $\downarrow$ | $\tau^3$-Voice mean $\uparrow$ | Condition |
|---|---:|---:|---:|---|
| **GPT-Realtime** | `0.600` | `6.89 s` / `13.5%` | — | Argument accuracy `0.680` |
| **Gemini Live 3.1** | `0.540` | `4.25 s` / `19.2%` | — | Turn-take rate `78.0%` |
| **Whisper + GPT-4o + TTS** | `0.450` | `10.12 s` / `33.0%` | — | First word at `8.78 s` |
| **Ava Zero** | — | — | `91.0%` | Simulator v1.1, English |
| **phonic-1.1** | — | — | `89.9%` | Simulator v1.1 |
| **gpt-live-1** | — | — | `81.7%` | Simulator v1.0 |
| **LiveKit cascade** | — | — | `31.2%` | Simulator v1.0, Nova-3 + GPT-4.1 + Aura |

In the single-tool setting of [VoiceAgentBench Table 3](https://arxiv.org/html/2510.07978v1), Qwen2.5-Omni 7B scores 99.75% on tool selection and 1.25% on parameter filling. The latter evaluates argument content too. The three-task mean for parameter filling is 0.51%. Estimating success conditional on correct selection requires joint outcomes for the same queries. [Cekura Bench](https://arxiv.org/html/2612.12131v1) schedules interruptions and noise relative to caller lines. Each of three independent calls must pass outcome, mock tool argument and infrastructure checks.

<a name="sec-15-4-6"></a>

### 15.4.6 Matrix 6: Tri-Modal Audio-Visual, Hour-Scale Audio, and Multi-Turn Spoken Memory

The 5-column table below anchors tri-modal AV leaders (**Video-MME** always tags `w/ audio` or `w/o sub`, never mixed with `w/ sub`; full multi-split ledger in [`HB-06 §2.3`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)):

| Omni Model (Scale) | WorldSense $\uparrow$ | Daily-Omni $\uparrow$ | Video-MME $\uparrow$ (Mode Tagged) | Positioning & Long-Audio Context |
|---|---:|---:|---|---|
| **Qwen3.5-Omni-Plus** (Closed) | `62.8` | `84.68` | **`83.7`** (`w/ audio`) | [Daily-Omni](https://lliar-liar.github.io/Daily-Omni/) uses 1,175 valid answers out of 1,197 items. Request-size limits excluded 13 and content filtering excluded 9 |
| **Gemini 3.1 / 3 Pro** (Closed) | **`65.5`** | `82.79` | **`88.6`** (3 Pro `w/o sub`) | Native audiovisual closed leader |
| **MiniCPM-o 4.5** (Open 9B) | `55.7` | **`80.2`** | [84.7](https://arxiv.org/html/2604.27393v1) (Short, simplex `w/ audio`) | Cost-effective 9B on-device duplex anchor |
| **Qwen3-Omni-30B-A3B** (Open) | Think —, Inst `54.0` | `73.60` (Inst `71.85`) | Think 69.7, Inst 70.5 (w/o sub) | The 54.1 in [Table 11](https://arxiv.org/html/2509.17765v1) belongs to Flash-Instruct |
| **LongCat-Flash-Omni** (560B/27B) | **`60.89`** | N/A | `78.2` (`w/ audio`) | OmniBench `61.38` open frontier |

**Choosing the duration and task.** [AudioMarathon](https://arxiv.org/abs/2510.07293) uses clips lasting 90–300 s. For material on the scale of an hour, see BLAB (`2505.03054`) and VoiceGiraffe (`2605.27976`, 55.2 min on average). To test whether a system retains instructions over several spoken turns, use Audio MultiChallenge (`2512.14865`).

<a name="sec-15-4-7"></a>

### 15.4.7 Matrix 7: V2A Foley, Full-Song Music, Separation, and Cross-Task Pareto Panorama

Four columns condense V2A foley, full-song music, separation/enhancement, and vertical challenges (`URGENT 2026`, `ASVspoof 5`, `BEANS-Next`; full specs in [`HB-06 §2.3`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)):

| Track & Primary Benchmark | Frontier Models | Key Matched Metrics | License & Evaluation Boundaries |
|---|---|---|---|
| **V2A Foley** (VGGSound / Kling) | `MMAudio-L` / `ThinkSound` / `HunyuanVideo-Foley` | `DeSync 0.44 s` / `FD 34.56` / `PQ 6.12` | Hunyuan excludes EU/UK/KR (`L18`); first two carry `L06/L19` NC |
| **Full-Song Music** (WildSongBench) | `YuE2 (Bo8)` / `ACE-Step 1.5` / `DiffRhythm 2` | `SongBench 6.96` / `PQ 8.35` (`<2 s/song`) | **`ACE-Step 1.5` is pure MIT**; `SongBloom` moved to `L20` NC |
| **Separation & SE** (URGENT 2026) | `SAM Audio` / `MossFormer2` / `UniPASE` | `MossFormer2 24.1 dB` / `UniPASE` #1 URGENT | Generative phase shift breaks raw SI-SDR (use SAJ) |
| **Spoofing & Bioacoustics** | `ASVspoof 5` (32 attacks) / `BEANS-Next` (45 tasks) | `EER / min-tDCF` / 4-tier bio-reasoning | Retire silence-biased `ASVspoof 2019` |

![Figure 67: 2026-12 Cross-Task SOTA Pareto Frontiers (All Four Panels Unified Upper-Right Is Better)](../figures_en/fig67_ch13_sota_pareto_2026_12.png)

Read **Figure 67** with one unified visual rule—**all four panels place better models toward the upper-right (`↗ Upper-right is better`)**:

1. **Top left (a).** The log RTFx axis runs to the right and the WER axis is inverted. Compare only the six models with matching eight-set results. Canary and Parakeet v2 define their frontier. Qwen3-ASR is outside this comparison.
2. **Top-right `(b)` Audio understanding & spoken interaction**: `MMAU` (x) vs. `VoiceBench` (y). Closed `Qwen3.5-Omni-Plus` and `Gemini 3.1 Pro` lead top-right; open **`Qwen3-Omni-30B-A3B-Thinking`** reaches `88.8` on `VoiceBench` right beside closed `Gemini 2.5 Pro` (`89.6`), pairing with `Instruct` (`77.5%, 85.5`) across perception vs. reasoning (closed `Flash` reports `77.6% / 89.5`).
3. **Panel (c) compares Chinese and English recognition errors on Seed-TTS-Eval.** Both axes run in reverse. Qwen3-TTS-12Hz-1.7B and CosyVoice 3 have lower error rates in both languages than the starred human reference. The scores describe how easily the recognizer transcribes the audio. Naturalness and speaker similarity require separate evaluation.
4. **Panel (d)** reverses the bitrate axis. The three Mimi points come from separate studies. Check the reconstruction protocols before comparing the bandwidth needed for a given score. Matrix 3 also lists MOSS-Audio-Tokenizer as a separate reference outside this panel.

> **Seven Saturated Legacy Baselines Quick-Box (Sanity Checks Only—Never Sole SOTA Proof; All 88 Rows in [`HB-06 §1B/1C`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md))**
>
> `LibriSpeech test-clean` (`<1.5%` saturated → use Open ASR `URGENT24`/FLEURS), `LJSpeech` (1 speaker → `Emilia-YODAS`/`CV3-Eval`), `ESC-50` (`>97%` → `FSD50K`/`MMAU-Pro`), `VoiceBank+DEMAND` (2 speakers → `URGENT 2026`), `ASVspoof 2019 LA` (silence bias → `ASVspoof 5`), `MSD` (no waveforms → `MTG-Jamendo`/`SongDescriber`), and `SUPERB v1` + clean `Seed-TTS-Eval` EN/ZH (past human GT → `Dynamic-SUPERB-2`/`EmergentTTS-Eval`/`TTSDS2`).

---

<a name="sec-15-5"></a>

## 15.5 Four-Layer Open-Source License Compliance Audit and Production Minefields

<a name="sec-15-5-1"></a>

### 15.5.1 The Four-Layer Veto Model and a Complete Commercial Stack Rejection/Unblock Walkthrough

In pure software engineering, glancing at a repository's root `LICENSE` badge often feels sufficient. Across speech and omni AI stacks, every model spans four independent legal boundaries: **L1 Code License × L2 Model Weight License × L3 Training-Data Inheritance × L4 Embedded Third-Party Dependencies / Framework Lock-In**.

Suppose a production system has $M$ components, where component $m$'s risk on layer $l$ is $r_{m,l} \in \{0:\mathrm{PASS},\; 1:\mathrm{WARN},\; 2:\mathrm{BLOCK}\}$. Commercial shippability obeys a **strictest-veto propagation law**:

$$
R_{\mathrm{sys}} = \max_{m \in \{1,\dots,M\}} \; \max_{l \in \{\mathrm{code},\,\mathrm{weight},\,\mathrm{data},\,\mathrm{dep}\}} r_{m,l}
\tag{15-9}
$$

If even one layer of one component triggers `BLOCK` ($R_{\mathrm{sys}} = 2$), the entire pipeline cannot ship commercially until replaced—even if every other module is Apache-2.0. Crucially, each cell $r_{m,l} = r_{m,l}(\mathcal{P})$ is **policy-dependent**—evaluated against the active deployment policy $\mathcal{P}$ (commercial vs. academic, cloud vs. edge, ARR tier, runtime, and strict-OSI rules)—and **fail-closed**: any missing root `LICENSE`, unverified weight card, or untraced dataset (such as `L24`) defaults to `BLOCK`, because copyright law grants no implied commercial license without an explicit grant.

**Worked Audit Walkthrough: Rejecting & Unblocking One Commercial Voice Stack (Cloud Pipecat Support)**. Suppose a team drafts the popular combo **`F5-TTS + LiveKit Turn-Detector` inside Pipecat**. Walk through all four real legal checks:

| Audit Step | Target & Action | `F5-TTS` Verdict | `LiveKit Turn-Detector` Verdict | Clean Replacement (`Qwen3-TTS + smart-turn-v3`) |
|---|---|---|---|---|
| **① Check L1 Code** | Inspect GitHub `LICENSE` | MIT → `0 (PASS)` | Apache-2.0 → `0 (PASS)` | Apache-2.0 / BSD-2 → `0 (PASS)` |
| **② Check L2 Weights** | Read HF Model Card license | **`CC-BY-NC-4.0` → `2 (BLOCK)`** | **LiveKit Agents only → `2 (BLOCK)`** | Apache-2.0 / BSD-2 → `0 (PASS)` |
| **③ Check L3 Data** | Trace paper dataset section | **Original `Emilia` NC → `2 (BLOCK)`** | Clean public corpora → `0 (PASS)` | Commercial-clean corpora → `0 (PASS)` |
| **④ Check L4 Deps** | Audit `requirements.txt` & runtime | No blocked plugins → `0 (PASS)` | Used inside Pipecat → **`2 (BLOCK)`** | BSD-2 + MIT `silero-vad` → `0 (PASS)` |
| **Eq. `(15-9)` Result** | **Take $\max$ across cells** | **`R = 2 (BLOCK)`** | **`R = 2 (BLOCK)`** | **`R_sys = 0 (PASS!)`** |

Both repositories wear friendly MIT/Apache-2.0 badges on GitHub, yet both fail commercial launch at L2/L3 (Emilia data inheritance) and L2/L4 (framework exclusivity). Swapping in `Qwen3-TTS + smart-turn-v3` clears all four layers cleanly.

This tutorial pins layered license metadata for **251 verified open-source repositories** inside [`SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json) across **5 policy tiers**: `permissive`, `weak_copyleft`, `strong_copyleft`, `non_commercial_research`, plus `closed_api_metadata_only` (excluded from the 251 open repos). The complete 251-repo and `L01–L25` ledger is archived in [**`HB-06 §3`**](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md).

<a name="sec-15-5-2"></a>

### 15.5.2 Four License-Trap Archetypes (`L01`–`L25` Summary) and Three False-NC Corrections

> **Three Major False-NC Corrections (Primary Model-Card Audit: Confirmed Commercial-Clean; Details in [`HB-06 §3.2`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md))**
>
> - **1. `NVIDIA Streaming Sortformer v2 / v2.1` & `Canary-Qwen-2.5B`**: `v2` and `Canary-Qwen-2.5B` are **`CC-BY-4.0`**, and `v2.1` uses **`NVIDIA Open Model License`**; only legacy offline `v1` was CC-BY-NC-4.0.
> - **2. `pyannote/speaker-diarization-3.1` & `community-1`**: `3.1` is **`MIT`** and `community-1` is **`CC-BY-4.0`**; HF gating (`HF_TOKEN`) is compliance tracking, **not non-commercial** (same for gated `CC-BY-4.0` `Kyutai Pocket-TTS`).
> - **3. `Emilia-YODAS` (`2501.15907`, 114k+ h)**: This isolated subset carries **`CC-BY-4.0`** and is commercially usable once strictly separated from original `Emilia` NC shards.

Rather than memorizing 25 dense legal rows, master the **four license-risk archetypes** below covering all `L01–L25` traps (per-repo IDs, legal clauses, and replacements live in [**`HB-06 §3.3`**](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md) and [`2026-12.json`](../reports/snapshots/2026-12.json)):

| License Risk Archetype (`L` IDs) | Hidden Trigger Mechanism | Frequent Examples | Standard Audit & Commercial Swap |
|---|---|---|---|
| **① Same-Repo Split & Research Weights** (`L01–L04, L06, L12, L20–L22`) | MIT/Apache code, yet weights turn NC by scale, version, task, or post-release relicense | `Qwen2.5-Omni-3B` (NC vs 7B), `Voxtral-4B-TTS` (NC), `EnCodec/MMAudio` (NC), `SongBloom` (relicensed MIT-NC 404), `CrisperWhisper` (NC) | Inspect each checkpoint's HF card; swap to `Qwen3-Omni`/`Qwen3-TTS`/`CosyVoice 3`/`Mimi`/`AudioSeal` |
| **② Training-Data Inheritance Taint** (`L05, L14, L19, L24`) | Pretraining includes NC shards or repository lacks a root `LICENSE` | `F5-TTS/Spark-TTS/X-Codec2` (original Emilia NC), `ThinkSound/AudioX` (WavCaps BBC NC), `XTTS-v2` (CPML), root-unlicensed benchmarks | Trace dataset tables and bundled VAEs; swap to `Emilia-YODAS`-trained `NeuCodec` or clean Apache-2.0 TTS |
| **③ Dependency / Framework / Copyleft Lock** (`L07–L09, L11, L23`) | Exclusive runtime clause, anti-compete rider, embedded NC detector, or `GPL-3.0` | `livekit/turn-detector` (LK only), `TEN-VAD` (no-edge + anti-compete), `LivePortrait` (InsightFace NC), `unsloth Studio` (AGPL), `Seed-VC` (GPL-3.0) | Scan `requirements.txt` & sub-detectors; swap to `smart-turn` (BSD-2), `silero-vad` (MIT), MediaPipe |
| **④ Revenue / DAU / Geo & Domain Caps** (`L10, L13, L15–L18, L25`) | Free commercial terms void above ARR/MAU cap, exclude regions, or add clinical/AUP gates | `LTX-2`/`LFM2-Audio` (`≤$10M`), `Stable Audio` (`<$1M`), `Higgs v2/v3`, `HunyuanVideo-Foley` (no EU/UK/KR), `Gemma 3n` (AUP), `HeAR` (HAI-DEF) | Parameterize ARR and geo in CI gates; pick pure-OSI `Gemma 4` audio tiers or `BirdNET 3.0+` |

![Figure 68: Four-Layer Open-Source Audio Stack License Blocking Matrix and 251-Repo Audit Distribution](../figures_en/fig68_ch13_license_4layer_risk.png)

Read **Figure 68** in three steps—per-layer traffic lights on the left, ecosystem base rate on the right, then automated CI gates:

1. **Panel `(a)` 4-layer blocking matrix across 10 open stacks**: As the top legend states, `Green PASS = commercial-OK | Red BLOCK = any layer blocks full stack`. The top 4 stacks—`Qwen3-Omni / Qwen2.5-7B`, `Gemma 4`, `PersonaPlex-7B`, and `Pipecat + Smart-Turn v3`—pass all four layers. The bottom 6 show exact single-layer vetoes: `F5-TTS` fails L2+L3 on `Emilia`, `LiveKit Turn-Det (External)` fails **L2** (`LK Only`), `TEN-VAD (Commercial Edge)` fails L1 (`Non-OSI`) and L2 (`No Compete`), `LivePortrait` fails L4 on `InsFace`, and `LTX-2` above USD 10M annual revenue fails **L2** (`Rev Cap`).
2. **Panel (b)** counts 251 records: 184 permissive, 4 weak copyleft, 61 noncommercial/research, 2 strong copyleft, and 0 metadata-only. The two `strong_copyleft` repos are `C4-07 unslothai/unsloth` (Apache-2.0 core / AGPL-3.0 Studio, `L09`) and `C9-08 Plachtaa/seed-vc` (GPL-3.0 code and weights, `L23`), isolated for share-alike obligations rather than NC bans. The fetcher selects 188 by default and requires explicit flags such as `--allow-copyleft` for the remaining 63; always verify all four layers.
3. **CI gate validation (`E15-10`, `E15-11`)**: In commercial Pipecat tests, 5 of 8 common stacks are blocked (specifically legacy offline `Sortformer v1`, cleared upon upgrading to `v2/v2.1`). The `LTX-2` exercise returns `WARN` at USD 3M ARR and `BLOCK` at USD 25M ARR.

In legal-engineering reviews, keep three distinct restriction classes separate. **`GPL-3.0`** permits commercial use, but distributing binaries, mobile apps, or derivative weights requires releasing corresponding source under GPL-3.0, whereas pure internal cloud serving without binary distribution typically does not trigger distribution clauses. **`AGPL-3.0`** closes that SaaS gap by triggering source disclosure whenever modified code is exposed over a network API. By contrast, **`NC` (Non-Commercial)** forbids commercial exploitation outright—even if you open-source all of your own code—so source release never cures an NC block (confirm specifics with legal counsel).

---

<a name="sec-15-6"></a>

## 15.6 Hard-Constraint Pareto Selection Tree and Four Real-World Engineering Acceptance Scenarios

<a name="sec-15-6-1"></a>

### 15.6.1 Two-Stage Selection: Hard-Constraint Gates → Multi-Objective Pareto Frontier (4-Candidate Drill)

A classic architecture-review mistake is ranking candidates with a subjective weighted rubric such as "40% accuracy + 30% latency + 30% cost." Weighted sums hide fatal dealbreakers behind strong scores elsewhere: a 6.5 GiB model crashes out-of-memory on a 3 GiB smartphone budget, and a non-commercial weight cannot legally ship regardless of WER.

Disciplined system selection separates into two sequential stages. Given candidate set $\mathcal{C}$, let hard non-negotiable constraints form $\mathcal{G}(x) = \{g_r(x) \le 0\}_{r=1}^R$ and minimization objectives form $\mathbf{f}(x) \in \mathbb{R}^K$ (negating higher-is-better terms). First filter to the feasible set $\mathcal{F}$, then extract the **non-dominated Pareto frontier** $\mathcal{P}^*$:

$$
\begin{aligned}
\mathcal{F} &= \left\{x \in \mathcal{C} \;\middle|\; \forall r \in \{1,\dots,R\},\; g_r(x) \le 0\right\}, \\
\mathcal{P}^* &= \left\{x \in \mathcal{F} \;\middle|\; \nexists\, y \in \mathcal{F}\ \text{s.t.}\ \mathbf{f}(y) \le \mathbf{f}(x)\ \land\ \mathbf{f}(y) \neq \mathbf{f}(x)\right\}
\end{aligned}
\tag{15-10}
$$

Eq. `(15-10)` provides three structural guarantees over weighted rubrics. First is **positive-rescaling invariance**: multiplying any objective $f_k(x)$ by a positive constant $c_k > 0$ (e.g., milliseconds to seconds, or USD/min to USD/hr) preserves every inequality and leaves $\mathcal{P}^*$ strictly unchanged, whereas weighted sums flip rankings when units change. Second is **non-convex frontier recovery**: positive linear scalarization $\min_x \mathbf{w}^\top \mathbf{f}(x)$ only visits vertices on the lower convex hull and misses viable trade-offs inside non-convex pockets, while pairwise dominance recovers every Pareto point.

Third is **missing-data quarantine (`None → pending`)**: any candidate missing a matched hard-gate or objective value (`None` / `N/A`) is quarantined as `pending` rather than silently passed or optimistically imputed, preventing unmeasured entries from falsely winning or dominating measured rivals (see `Qwen3-ASR-1.7B` below).

**Hand-Worked 4-Candidate Mini-Drill**: Take Scenario D (on-prem meeting ASR; hard gates: on-prem + commercial-clean + eight-set WER $\le 7.5\%$; objectives: minimize WER, maximize RTFx):

| Candidate Stack | Stage 1 Hard-Gate Check | WER ($\downarrow$) | RTFx ($\uparrow$) | Two-Stage Verdict |
|---|---|---:|---:|---|
| `GPT-4o-Transcribe` | **Failed gate** (cloud violates on-prem) | 5.80% | 500× | **Pruned in Stage 1 (infeasible)** |
| `Whisper-large-v3` | Pass (on-prem + MIT) | 7.44% | 145.51× | **Pruned in Stage 2** (dominated by `Parakeet-v2`) |
| **Qwen3-ASR-1.7B** | Eight-set WER pending | N/A | N/A | Defer the hard gate and both rankings |
| **`Parakeet-TDT-0.6B v2`** | Pass (on-prem + CC-BY-4.0) | 6.05% | **3,386.02×** | **Kept on Frontier $\mathcal{P}^*$** (best throughput) |

![Figure 129: Open-Source Speech & Omni Selection Decision Tree (Hard Filters → Yes/No Decisions)](../figures_en/fig129_concept_selection_decision_tree.png)

Read **Figure 129** in three steps—clear the top gate, answer three Yes/No diamonds, and land in one of five architecture leaves:

1. **Top dark hard-constraint veto**: Any violation across 4-layer license, latency cap, VRAM limit, or budget eliminates the candidate immediately.
2. **Left `Yes (Real-Time)` branch (`TTFA < 350 ms`)**: Need `Offline edge deploy RAM < 8 GiB`? `Yes` lands on **On-device real-time (`Gemma 3n/4 Edge` / `MiniCPM-o + Mimi`)**. `No` asks `>300k min/mo Self-host OSS?`: `Yes` selects **Self-Hosted Duplex (`Qwen2.5-Omni-7B / 3-Omni` or `Moshi + Mimi` on `vLLM-Omni`)**, while `No` selects **Managed Realtime API** (zero-ops startup, auditing prefix cache hits against $O(K^2)$ bills).
3. **Right `No (dedicated)` branch**: Is the core task `streaming TTS`? `Yes` checks `Strict commercial Apache / MIT?`—passing selects **Clean commercial streaming TTS (`CosyVoice 3 / Qwen3-TTS + AudioSeal`, zero Emilia-NC taint)**, while failing routes to the red **NC / Academic (No commercial)** box. Otherwise, `No (ASR / logs)` lands on **Private enterprise ASR (`Qwen3-ASR` / `Parakeet-TDT` / `Whisper + pyannote`)**.

<a name="sec-15-6-2"></a>

### 15.6.2 Pareto Selection and 2026-12 Cost Acceptance Across Four Production Scenarios

Before comparing scenarios, anchor December 2026 unit economics on a standard 5-minute, 10-turn call; full rate cards and $O(K^2)$ compounding derivations live in [Chapter 10 §10.4](10_voice-agent-engineering.md#sec-10-4) and [`2026-12.json`](../reports/snapshots/2026-12.json), while Hume AI EVI/Octave shut down on 2026-11-13 and is retired:

| Cost Tier (2026-12 Matched Anchor) | Representative Stacks & Cost (USD/min) | Key Selection Boundary |
|---|---|---|
| **Cascaded Voice Stacks** | Budget WebRTC `0.016–0.020`; Standard SIP/PSTN `0.035–0.046` | High serial latency; barge-in over-synthesis adds 15%–35% |
| **Token-Billed Native S2S** | `gemini-4-live` / `3.8-live` slide `~0.029`, raw `0.0423` (1-turn floor `~0.023`); `Nova 2/2.5 Sonic` `0.025–0.042` | No prefix cache on Live API; enable sliding compression |
| **Flagship Realtime APIs** | `gpt-live-1.1` cached all-in `~0.058` (`0.050` front + backend tokens; `0.020` paused idle); `gpt-realtime-2.1` cached `0.043–0.110` / busted `0.152+` | Dated budget assumption only. Verify the model, cache fraction, input and output token rates and current offer before quoting a cost. |
| **Self-Hosted GPU (H100)** | `vLLM-Omni` FP8 compute `0.0033–0.0048` (`~0.006` w/ transport); `PersonaPlex-7B` `0.033–0.042` | Including MLOps staffing requires **278K–1.071M min/mo** break-even |

Combining Figure 129, [`HB-04`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md) (`vLLM-Omni`, `Sherpa`, and `llama.cpp-omni` serving stacks), and our hard-constraint Pareto solver (`E15-12`, `E15-13`) summarizes all four real-world scenarios side by side:

| Scenario (Experiment) | Hard Non-Negotiable Constraints | Pruned / Dominated Options | Surviving Pareto Frontier $\mathcal{P}^*$ | Mandatory Acceptance Gate |
|---|---|---|---|---|
| **A. Low-Latency Support Agent** (`E15-12` S1) | Commercial, TTFA $\le 400\ \mathrm{ms}$, cost $\le \$0.08$/min, task $\ge 70\%$ | Prunes busted `gpt-realtime-2.1`, PSTN cascade, NC `Freeze-Omni` | **`gemini-4-live`** / **`gpt-live-1.1`** / **Self-hosted FP8 `vLLM-Omni`** (high vol) | FDB v3 + $\tau^3$-Voice + JSON schema + dual-channel judge |
| **B. Offline Smartphone Edge** (`E15-12` S2) | Commercial, offline, RAM $\le 3.0\ \mathrm{GiB}$, chunk $\le 100\ \mathrm{ms}$ | Prunes cloud APIs, 6.5 GiB `MiniCPM-o 4.5`, NC `Qwen2.5-3B` | **`Sherpa(Parakeet+Kokoro)`** / **`Gemma 3n E2B`** / **`Gemma 4 Edge INT4`** | Thermal-throttle soak test + `T-Mimi` tail-FP32 check |
| **C. Commercial Multilingual Dubbing TTS** (`E15-13` S3) | Commercial-clean (zero Emilia NC), EN $\le 2.20\%$, ZH $\le 1.30\%$ | Prunes NC `F5-TTS`/`Voxtral-4B-TTS`, `CosyVoice 2`; 48 kHz continuous candidate dominated in 3D | **`Qwen3-TTS-12Hz-1.7B`** (`101 ms`) / **`CosyVoice 3`** (ZH `0.71%`, Hard `5.66%`) | Same-panel CMOS + `SIM-o` + exit MIT **`AudioSeal`** watermark |
| **D. Enterprise meeting ASR** (E15-13 S4) | On-premises, eligible license, eight-set WER ≤ 7.50% | Exclude cloud and ineligible models. Qwen lacks matched WER and speed. Whisper is dominated. | **Canary-Qwen-2.5B and Parakeet-TDT v2** | Measure matched throughput, cpWER and MER |

> Scenario C can add native 48 kHz output as a fourth objective. AudioSeal is one possible watermarking experiment. Review applicability, disclosure requirements and verification evidence separately for each release, including any reference to GB 45438-2025. For Scenario D, review access controls and speaker consent before collecting recordings.

<a name="sec-15-6-3"></a>

### 15.6.3 Practitioner's Minimal Pre-Launch Acceptance Checklist Across Six System Types

The table below condenses benchmarks, objective metrics, and human/compliance audits into a drop-in pre-launch checklist for six production categories:

| System Category | Minimal Required Benchmark Stack (2026 Standard) | Core Objective & Automated Metrics | Mandatory Human & Compliance Acceptance |
|---|---|---|---|
| **ASR Speech Recognition** | Open ASR (9-set w/ `URGENT24`) + FLEURS + AMI/CHiME-8 + 4 ZH sets | Raw & normalized **WER/CER/MER**, **cpWER**, **RTFx** | Finance/medical ITN spot-check + silence-loop audit |
| **Zero-Shot / Expressive TTS** | Seed-TTS-Eval + **CV3-Eval** + EmergentTTS + InstructTTSEval + TTSDS2 | WER/CER, **`SIM-o`**, TTSDS2, Audiobox (CE/PQ) | Same-panel blind **CMOS** + 4-layer license + watermark |
| **Audio Understanding LALM** | MMAU-Pro + MMAR + MMSU + SAKURA + HalluAudio + WildSpeech + DEAF | Multi-hop acc, hallucination F1, DEAF faithfulness | Text-only vs. audio ablation + quantized emotion probe |
| **Real-Time Full-Duplex Agent** | Full-Duplex-Bench v2/v3 + $\tau^3$-Voice + VoiceAgentBench + Audio2Tool | **TOR**, p50/p95 latency, TS/PF, **$\mathrm{pass}^k$** | Dual-channel independent judge + live blind test (Talk Arena) |
| **Omni AV & Long-Audio LM** | OmniBench + WorldSense + Daily-Omni + Video-MME + OVO-Bench + VoiceGiraffe | Modality-ablation acc, streaming F1, multi-hop QA | Tag `w/ audio` explicitly; never mix `w/ sub` |
| **Music / SFX / SE / Spoofing** | AudioCaps + MusicCaps + URGENT 2026 + ASVspoof 5 + BEANS-Next | **`fadtk` $\mathrm{FAD}_\infty$**, KLD, DeSync, EER / min-tDCF | **MUSHRA** (hidden ref + low-pass anchors) + license audit |

> **Track B Engineering Graduation → Layer-2 Capstone Handbook [`HB-07`](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)**
>
> Completing Chapter 15 closes the core engineering track (Track B). To synthesize Chapters 9–14 into running production code—combining full-duplex orchestration, data curation, `vLLM-Omni`/`llama.cpp` quantized serving, automated `L01–L25` license gating, and Omni SFT/RLAIF—proceed directly to the two-workshop capstone [`HB-07`](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md).

---

<a name="sec-15-7"></a>

## 15.7 [★★ Advanced] Bradley-Terry MLE Confidence Intervals, Proxy Calibration, and Non-PSD FAD

> This advanced section serves algorithm researchers and evaluation platform builders, detailing the full statistical foundations and numerical safeguards behind live blind arenas (TTS-Arena-V2, Speech Arena, Talk Arena), proxy-metric calibration, and high-dimensional $\mathrm{FAD}_\infty$. Engineering readers may skip it on a first pass and return when building internal blind leaderboards or generative evaluation pipelines.

<a name="sec-15-7-1"></a>

### 15.7.1 Bradley-Terry MLE and Bootstrap 95% Confidence Intervals

Chess-style sequential online Elo suffers from a fatal flaw: shuffling the exact same match history changes the final ratings. Modern blind audio arenas (Talk Arena, Speech Arena) instead fit a **Bradley-Terry pairwise comparison model** via Maximum Likelihood Estimation (MLE) across all votes at once.

This yields order-invariant latent strengths. Nonparametric bootstrap 95% intervals describe uncertainty in each rating. To compare two specific models, also retain their rating difference within each resample.

Consider two models ($M = 2$) competing across $N_{01} = 40$ blind matches: model 0 wins $W_{01} = 30$, model 1 wins $W_{10} = 10$.

Under zero-sum constraint $\beta_0 + \beta_1 = 0$, equating predicted and empirical win rates $\sigma(\beta_0 - \beta_1) = 30/40 = 0.75$ gives $\beta_0 - \beta_1 = \ln 3 \approx 1.098612$, so $\hat{\beta}_0 = +0.549306$ and $\hat{\beta}_1 = -0.549306$. Mapping onto the 400-point Elo scale gives $\hat{R}_0 - \hat{R}_1 = \frac{400}{\ln 10}\ln 3 \approx \mathbf{190.85}$ points (`1095.4` vs. `904.6` around anchor 1000).

**Log-Likelihood Derivation & Strict Concavity Proof**: For $M$ models with latent strength vector $\boldsymbol{\beta} = (\beta_1, \dots, \beta_M)^\top \in \mathbb{R}^M$, model $i$'s probability of beating model $j$ follows the logistic link, mapped bijectively to 400-point Elo $R_i$:

$$
P(i \succ j) = \sigma(\beta_i - \beta_j) = \frac{1}{1 + \exp\!\big(-(\beta_i - \beta_j)\big)} = \frac{1}{1 + 10^{(R_j - R_i)/400}}
\tag{15-11}
$$

Equating exponents via $10^{(R_j - R_i)/400} = \exp\!\big(\frac{\ln 10}{400}(R_j - R_i)\big)$ gives the standard Arena Elo conversion anchored at mean $R_0 = 1000$:

$$
R_i = R_0 + \frac{400}{\ln 10}\left(\beta_i - \frac{1}{M}\sum_{k=1}^{M}\beta_k\right)
\tag{15-12}
$$

Let $W_{ij}$ count wins of $i$ over $j$, $N_{ij} = W_{ij} + W_{ji}$ count total matchups, and $w_i = \sum_{j \neq i} W_{ij}$ count total wins for model $i$. With optional small ridge penalty $\lambda \ge 0$ (preventing undefeated/winless divergence to $\pm\infty$), the log-likelihood is:

$$
\ell(\boldsymbol{\beta}) = \sum_{i=1}^{M}\sum_{j \neq i} W_{ij}\,\ln \sigma(\beta_i - \beta_j) - \frac{\lambda}{2}\|\boldsymbol{\beta}\|_2^2
\tag{15-13}
$$

Using $\frac{\mathrm{d}}{\mathrm{d}z}\ln\sigma(z) = 1 - \sigma(z)$ and $\sigma(-z) = 1 - \sigma(z)$, differentiate to obtain the gradient and Hessian $\mathbf{H}$ (with $p_{ij} = \sigma(\beta_i - \beta_j)$):

$$
\begin{aligned}
\frac{\partial \ell}{\partial \beta_i} &= \sum_{j \neq i}\Big[W_{ij}\big(1 - p_{ij}\big) - W_{ji}\,p_{ij}\Big] - \lambda \beta_i = w_i - \sum_{j \neq i} N_{ij}\,p_{ij} - \lambda \beta_i, \\
H_{ii} &= -\sum_{j \neq i} N_{ij}\,p_{ij}(1 - p_{ij}) - \lambda, \qquad
H_{ij} = N_{ij}\,p_{ij}(1 - p_{ij})\quad (i \neq j)
\end{aligned}
\tag{15-14}
$$

Notice that $-\mathbf{H}$ is a weighted graph Laplacian with non-negative edge weights plus $\lambda \mathbf{I}$: for any nonzero $\mathbf{v} \in \mathbb{R}^M$, $\mathbf{v}^\top(-\mathbf{H})\mathbf{v} = \frac{1}{2}\sum_{i \neq j} N_{ij} p_{ij}(1 - p_{ij})(v_i - v_j)^2 + \lambda\|\mathbf{v}\|_2^2 \ge 0$.

Hence $\ell(\boldsymbol{\beta})$ is **strictly concave**, admitting a unique global optimum under zero-sum gauge and a strongly connected comparison graph. Setting $\lambda = 0$ gives an intuitive optimality identity $\nabla \ell(\hat{\boldsymbol{\beta}}) = \mathbf{0}$: at the MLE, each model's predicted total wins $\sum_{j \neq i} N_{ij}\hat{p}_{ij}$ equal its observed wins $w_i$.

**Gauge-Fixed Newton Solver & Bootstrap 95% Confidence Intervals**: Beginners often ask why $-\mathbf{H}$ carries a constant $\mathbf{1}$ nullspace when $\lambda = 0$ and needs the rank-1 gauge fix $\frac{1}{M}\mathbf{1}\mathbf{1}^\top$. It works just like measuring altitude: win rates depend solely on differences $\beta_i - \beta_j$, so adding `100` to every model changes nothing; without fixing sea level ("mean equals `1000`"), Newton iterations drift along infinitely many shifted solutions. With that anchor in place, damped Newton converges to machine precision in 5–8 steps.

**Non-parametric bootstrap 95% confidence intervals** are equally intuitive: toss all $N_{\mathrm{match}} = 600$ historical match cards into a hat, draw 600 cards with replacement, and refit MLE. Repeat this draw-and-refit $B = 200$ times, sort each model's 200 ratings, and take the `2.5%` (~5th) and `97.5%` (~195th) quantiles:

$$
\mathrm{CI}_{1-\alpha}(R_i) = \left[Q_{\alpha/2}\!\left(\{\hat{R}_i^{(b)}\}_{b=1}^{B}\right),\;\; Q_{1-\alpha/2}\!\left(\{\hat{R}_i^{(b)}\}_{b=1}^{B}\right)\right]
\tag{15-15}
$$

**Numerical Verification & Connectivity Failure Boundary**: In `E15-14`'s 6-model, 600-match simulated arena, damped Newton drives gradient infinity norm to **`1.18e-14`**, yielding Elo scores `[1177.3, 1051.6, 1068.0, 980.9, 891.8, 830.4]` with 200-sample 95% CI widths of `84.8–92.8` points. The intervals for first (`1177.3`) and second (`1068.0`) place are disjoint. Those for second and third (`1051.6`) overlap. If the directed winner-to-loser graph lacks strong connectivity, the unregularized global fit can be nonunique or diverge. Ridge regularization $\lambda > 0$ yields finite estimates but provides no evidence across disconnected groups.

**Sample-Size Scaling & Marginal vs. Paired CI Correlation**: From Eq. `(15-14)`'s second derivative, $n$ direct votes between two near-equal models ($p_{ij} \approx 0.5$) carry Fisher information $I(\Delta\beta) = n\,p_{ij}(1 - p_{ij}) = n/4$, so $\mathrm{Var}(\widehat{\Delta\beta}) \approx 4/n$. Scaling by $400/\ln 10 \approx 173.72$ yields $\mathrm{SE}(\widehat{\Delta R}) \approx 347.4/\sqrt{n}$ and a 95% CI full width of $\mathbf{1{,}362/\sqrt{n}}$ Elo points (half-width $\approx 681/\sqrt{n}$). Resolving a `20`-point Elo gap at 95% confidence therefore requires about **`1,160`** direct votes, and a `10`-point gap quadruples the budget to **`4,640`** votes. Moreover, because resampled ratings carry nonzero covariance $\mathrm{Cov}(\hat{R}_i, \hat{R}_j)$, the gap variance $\mathrm{Var}(\hat{R}_i) + \mathrm{Var}(\hat{R}_j) - 2\,\mathrm{Cov}(\hat{R}_i, \hat{R}_j)$ cannot be read off visually from marginal bars; always test significance on the paired bootstrap differences $\hat{R}_i^{(b)} - \hat{R}_j^{(b)}$.

<a name="sec-15-7-2"></a>

### 15.7.2 Proxy-Metric Calibration Curves and Ceiling-Failure Diagnostics

Even when rapid offline iteration relies on UTMOS, SCOREQ, or Audiobox Aesthetics, every major release review should test proxy predictions $\hat{y}$ against 100–200 real blind human scores $y$ using **rank correlations**: Spearman $\rho_S$ and Kendall $\tau_a$, defined as the fraction of model pairs ranked concordantly minus pairs ranked discordantly (`+1` for perfect agreement, `-1` for complete inversion).

`E15-15` uses eight synthetic systems and simulated listening scores. Fit a line with an intercept from UTMOS to MOS on all eight points. Global Spearman correlation is 0.7619 and calibrated RMSE is 0.2324. Select the top four by simulated MOS and evaluate the same line without refitting.

| High-Fidelity Top-4 Systems (Simulated Rank) | Simulated MOS ($\uparrow$) | UTMOS Proxy (Inverted!) | TTSDS2 Distributional (Exact Match) |
|---|---:|---:|---:|
| **#1 Human Reference (natural breath & prosody)** | **`4.65`** | `4.18` (ranked #4!) | **Highest (#1)** |
| **#2 Expressive Frontier Synthesis** | `4.48` | `4.24` (ranked #3) | #2 |
| **#3 Balanced Streaming Synthesis** | `4.28` | `4.29` (ranked #2) | #3 |
| **#4 Over-Smoothed Monotone Synthesis** | `4.06` | **`4.38`** (ranked #1!) | #4 |

Inside that top-4 tier, UTMOS collapses to $\rho_S = \mathbf{-1.0000}$ and $\tau_a = \mathbf{-1.0000}$ with RMSE worsening to **`0.3051`**, whereas distributional `TTSDS2` maintains $\rho_S = \mathbf{0.9762}$ globally and **$\rho_S = +1.0000$** across the top 4. Optimizing near-human TTS solely for UTMOS systematically makes voices sound flatter and duller.

<a name="sec-15-7-3"></a>

### 15.7.3 Bias-Reduced $\mathrm{FAD}_\infty$ Extrapolation and Non-PSD Matrix Square-Root Traps

Fréchet Audio Distance (FAD, `arXiv:1812.08466`) fits $d$-dimensional Gaussians $\mathcal{N}(\boldsymbol{\mu}_r, \boldsymbol{\Sigma}_r)$ and $\mathcal{N}(\boldsymbol{\mu}_g, \boldsymbol{\Sigma}_g)$ to reference and generated audio embeddings, computing their squared 2-Wasserstein distance.

**Grasp FAD instantly in 1D**: When embeddings collapse to one scalar (mean $\mu$, std $\sigma$), the matrix trace reduces to an elementary sum of squares:

$$
\mathrm{FAD}_{1\mathrm{D}} = (\mu_r - \mu_g)^2 + (\sigma_r - \sigma_g)^2
$$

In plain words, FAD measures **squared center shift plus squared spread shift**. Generalizing to $d$ dimensions gives the full matrix form:

$$
\mathrm{FAD} = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}\!\left(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g - 2\!\left(\boldsymbol{\Sigma}_r \boldsymbol{\Sigma}_g\right)^{1/2}\right)
\tag{15-16}
$$

Evaluating Eq. `(15-16)` naively triggers two traps. First is **non-PSD matrix square-root complex pollution**: whenever $\boldsymbol{\Sigma}_r \succ \mathbf{0}$, the similarity identity $\boldsymbol{\Sigma}_r \boldsymbol{\Sigma}_g = \boldsymbol{\Sigma}_r^{1/2}\mathbf{M}\boldsymbol{\Sigma}_r^{-1/2}$ with symmetric PSD $\mathbf{M} = \boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}$ guarantees identical non-negative real eigenvalues (extending by continuity to singular $\boldsymbol{\Sigma}_r \succeq \mathbf{0}$). Yet under rank deficiency ($n \le d$) or roundoff, taking a direct asymmetric square root of $\boldsymbol{\Sigma}_r \boldsymbol{\Sigma}_g$ still produces $-10^{-16}$ negative eigenvalues and spurious imaginary parts.

The numerically sound remedy computes symmetric eigendecomposition for $\boldsymbol{\Sigma}_r^{1/2}$, forms $\mathbf{A} = \boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}$, explicitly symmetrizes $\mathbf{M} = \frac{1}{2}(\mathbf{A} + \mathbf{A}^\top)$, and clips eigenvalues $\lambda_k^+ = \max(\lambda_k, 0)$ to replace the naive trace with $\sum_{k=1}^d \sqrt{\lambda_k^+}$ (Appendix C §23.3).

Second, **finite samples bias the estimate**. For two independent pools of equal size $n$, the expected excess of the squared mean distance is $\operatorname{Tr}(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g)/n$. In E15-16 it is $(12+14.25)/40=0.65625$. A finite run need not realize that expectation. Across eight disjoint blocks, the mean and covariance terms average 1.630385 and 2.294795. Subtracting their population values of 1 and 0.25 gives 0.630385 and 2.044795. Following `fadtk` (`arXiv:2311.01616`), fit FAD against $1/n$. Neither the raw nor the clipped intercept guarantees an unbiased estimate.

$$
\widehat{\mathrm{FAD}}(n) \approx \mathrm{FAD}_\infty + \frac{c}{n}
\tag{15-17}
$$

In `E15-16` (12-dim Gaussian ground truth $\mathrm{FAD} = \mathbf{1.2500}$), a tiny 40-sample estimate inflates to **`3.9252`** (`+2.6752` positive bias, >200% error), falling to `1.4647` at $n = 800$.

Each pool has 1,600 samples. Average eight disjoint blocks of 40 for the raw estimate. At each extrapolation size, sample independently from each pool without replacement and average ten repetitions. Clip a negative fitted intercept to zero. Here the raw and clipped intercepts both equal 1.3058. Report absolute error for a zero population distance.

Linear extrapolation across $n \in \{100, 160, 250, 400, 800\}$ via Eq. `(15-17)` ($R^2 = \mathbf{0.9975}$) yields $\mathrm{FAD}_\infty = \mathbf{1.3058}$, slashing absolute error by 98% to **`0.0558`**. Under severe rank deficiency ($n = 8 < d = 12$), symmetric PSD clipping cleanly absorbs `-8.08e-16` floating-point negative eigenvalues and returns finite real `12.1162`.

![Figure 160: Bradley-Terry Elo 95% bootstrap confidence-interval overlap test and finite-sample FAD(n) 1/n linear extrapolation to FAD_inf](../figures_en/fig160_ch14_bt_elo_ci_fad_inf.png)

Figure 160 unifies the statistical safeguards of §15.7.1 and §15.7.3. Panel `(a)` plots 95% bootstrap Elo intervals across six arena systems, separating #1 from #2 while flagging the overlapping tie between #2 (`1068.0`) and #3 (`1051.6`, as resolving 20 / 10 Elo points needs `1,160` / `4,640` votes); panel `(b)` fits $\mathrm{FAD}(n)$ linearly against $1/n$ ($R^2 = 0.9975$), pulling the inflated $n=40$ estimate (`3.9252`) back to $\mathrm{FAD}_\infty = 1.3058$ near ground truth `1.25`.

> **Failure boundary.** In unregularized Bradley–Terry fits, disconnected groups have unidentified relative strengths. Check the fitting range for the linear FAD approximation. Finite samples can move the intercept in either direction.

<a id="omni-mini-9b"></a>

> **🔧 Omni-Mini Zero-GPU Station 9b / 9 (Day 14 Finale · Bilateral WER/MER & Four-Layer License Sign-Off)**
> Building on [Station 9a](14_streaming-serving-edge.md#omni-mini-9a), close out the 9-station zero-GPU build thread by running bilateral edit-distance verification and the four-layer commercial license veto (`code × weights × data lineage × dependencies`, package `ch14`).
>
> - **Verify reference oracle**: `python3 -m codes.chapters.ch14.chapter14_experiments --exercise E15-01` and `--exercise E15-10`
> - **Zero-leakage student workspace**: Implement `todo_e14_01_levenshtein_wer_cer` and `todo_e14_10_four_layer_license_audit` in `codes/chapters/ch14/student/stubs.py`, then validate with `--mode student --check-student`.
> - **Full-stack graduation**: Continue to [Chapter 16 safety & watermarking](16_safety-watermarking-privacy.md), [Appendix B 6-layer fault triage](22_appendix-guide.md), and [HB-07 Stages B–D](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md).

---

<a name="sec-15-8"></a>

## 15.8 Chapter Failure-Boundary Ledger and 16 Zero-GPU Hands-On Exercises (E15-01 – E15-16)

<a name="sec-15-8-1"></a>

### 15.8.1 One-Sentence Falsifiable Failure-Boundary Ledger

Before approving any dataset, leaderboard table, scoring script, or model selection memo, verify these eight falsifiable failure boundaries:

1. **Asymmetric or unsafe text normalization corrupts WER**: Normalizing only one side—or applying English whitespace regexes to code-switched speech—can inject over 40 percentage points of fake WER onto semantically identical transcripts (always apply bilateral normalization and report MER).
2. **Speaker label permutations destroy multi-speaker WER**: Scoring multi-speaker meetings by raw channel ID without minimum-permutation search can inflate a 4% real error above 70% from a single label swap (always use MeetEval `cpWER`).
3. **Cross-panel absolute MOS comparisons fail**: Placing the same system inside weaker vs. stronger listening panels induces 0.5–0.8 points of phantom MOS drift from Range-Equalizing Bias (compare systems using CMOS or MUSHRA within the same listening panel).
4. **`SIM-r` codec coloration causes rank inversion**: Comparing generated speech against codec-resynthesized prompts inflates lossy codecs via shared $\beta_{\mathrm{col}}^2$ coloration, letting weaker codecs outscore faithful ones (compare models only via `SIM-o`).
5. **High-fidelity UTMOS inversion & Audio-LLM acoustic blindness**: Above MOS `4.1`, UTMOS rank correlation with humans can invert negative; text-dominated Audio-LLM judges suffer >80% text hijacking on audio-text conflicts and heavy first-position bias.
6. **Window-normalized RTF fabricates fake real-time**: Dividing streaming compute by window duration $D_{\mathrm{win}}$ instead of hop duration $D_{\mathrm{hop}}$ understates load by $D_{\mathrm{win}} / D_{\mathrm{hop}}$, letting stalling systems ($\mathrm{RTF}_{\mathrm{hop}} > 1$) falsely pass.
7. **Root-code license checks miss four-layer blockers**: Skipping weight, training-data inheritance (Emilia NC), or dependency layers (InsightFace NC, LiveKit lock-in, TEN non-compete) directly triggers commercial launch blocks.
8. **Small-sample FAD and hard constraints.** Relative error exceeds 100% in the 12-dimensional example. The condition $n<5d$ alone gives no such bound. Sample two points from each of two unit-variance normal distributions with means 10 apart. True FAD is 100. Expected squared differences in means and sample standard deviations are 101 and $2-4/\pi$ respectively, giving only 1.73% positive bias. Check hard constraints before weighted scoring.

<a name="sec-15-8-2"></a>

### 15.8.2 Sixteen Zero-GPU Hands-On Exercises (`E15-01` – `E15-16`)

Run the command below from the repository root to reproduce all 16 deterministic experiments (`seed=2026`) in ~`0.2 s` on a standard laptop CPU. Core algorithms span four modules in `codes/chapters/ch14/core/`: `text_normalization.py`, `proxy_mos_metrics.py`, `streaming_arena_fad.py`, and `license_and_selection.py` (with compatibility facade `wer_normalizer_traps.py`):

```bash
.venv/bin/python -m codes.chapters.ch14.chapter14_experiments --lang en
```

Follow the **four-tier exercise roadmap** below for progressive study (read the intuition hint first, work the math or run the script, then expand the reference answer):

| Exercise Tier | Recommended IDs | Format & Core Training Goal |
|---|---|---|
| **① Warm-Up Intuition** | [E15-01](#e15-01), [E15-03](#e15-03), [E15-08](#e15-08), [E15-09](#e15-09) | Hand-compute WER/CER/MER, repeated-trial $\mathrm{pass}^k$ decay, and Red Line 3 hop-normalized RTF |
| **② Core Forensic Checks** | [E15-02](#e15-02), [E15-04](#e15-04), [E15-10](#e15-10), [E15-11](#e15-11) | Audit 5-sentence Whisper normalization, 3-speaker `cpWER` permutations, and four-layer license sweeps |
| **③ Zero-GPU Audits & Selection** | [E15-05](#e15-05), [E15-06](#e15-06), [E15-07](#e15-07), [E15-12](#e15-12), [E15-13](#e15-13) | Reproduce cross-panel MOS drift, `SIM-r` inversion, judge biases, and four production Pareto scenarios |
| **④ ★ Statistical & Calibration** | [E15-14](#e15-14), [E15-15](#e15-15), [E15-16](#e15-16) | Master `[★★]` Bradley-Terry MLE + bootstrap CIs, UTMOS ceiling inversion, and $\mathrm{FAD}_\infty$ extrapolation |

<a id="e15-01"></a>

#### E15-01 `[Warm-Up · Paper & Pencil]`: Minimum Edit Distance WER / CER and Unbounded Silence-Loop Hallucination

*Cross-chapter spiral: extends Chapter 4 [E04-01](04_asr-translation-speaker.md#e04-01) single-sentence hand calculation to 400% silence-loop extremes and Appendix A [E21-15](21_appendix-symbols-math.md#e21-15).*

Using Eqs. `(15-2)`–`(15-4)`, align reference `"we test clean speech models on real data"` against hypothesis `"we build clean speech on real audio data"`, finding $N_{\mathrm{ref}}, N_C, N_S, N_D, N_I$, and WER. If 2-word reference `"hello world"` is followed by 4 hallucinated repeats of `"thank you"`, what is WER? Also compute CER on a 7-character Mandarin clip (*jintian tianqi feichang hao*) with 1 deleted character and 1 inserted character.

<details>
<summary>💡 Hint</summary>

1. Verify conservation laws $N_C + N_S + N_D = N_{\mathrm{ref}}$ and $N_C + N_S + N_I = M_{\mathrm{hyp}}$ to catch deletion/insertion swaps.
2. Four repeats of `"thank you"` add `8` inserted words against a denominator of only `2` words—WER has no `100%` ceiling.

</details>

<details>
<summary>🔑 Key Step</summary>

Exact matches on `we, clean, speech, on, real, data` ($N_C = 6$); `test → build` ($N_S = 1$); deleted `models` ($N_D = 1$); inserted `audio` ($N_I = 1$). Checking $6 + 1 + 1 = 8 = N_{\mathrm{ref}}$ gives $\mathrm{WER} = (1 + 1 + 1)/8 = \mathbf{0.3750\ (37.50\%)}$.

</details>

<details>
<summary>✅ Final Answer</summary>

- Silence loop: $N_{\mathrm{ref}} = 2$ and $N_I = 4 \times 2 = 8 \implies \mathrm{WER} = 8/2 = \mathbf{4.00\ (400\%)}$.
- 7-character Mandarin clip: 1 deletion ($N_D = 1$) + 1 insertion ($N_I = 1$) gives $\mathrm{CER} = 2/7 \approx \mathbf{0.2857\ (28.57\%)}$.

**Common Pitfall**: Dividing by hypothesis length $M$ instead of reference length $N$, or assuming WER cannot exceed `100%`.

</details>

<a id="e15-02"></a>

#### E15-02 `[Core · Zero-GPU Lab]`: Five Whisper Text Normalizer Traps and Asymmetric Mismatch

For all 5 English sentence pairs listed in §15.3.2 (4 pure format differences plus 1 genuine error `Boston → Austin` across 33 normalized words), run `chapter14_experiments.py` to reproduce `E15-02`, comparing raw unnormalized, basic lowercase/punctuation-stripped, bilateral Whisper-normalized, and hypothesis-only asymmetric micro-WER, and hand-check the gaps.

<details>
<summary>💡 Hint</summary>

1. Count normalized words across the 5 sentences (33 total, only 1 genuine error `Boston → Austin`), so bilateral Whisper normalization must equal exactly $1/33 = 3.03\%$.
2. Normalizing only the hypothesis breaks alignment even on identical casing and punctuation.

</details>

<details>
<summary>🔑 Key Step</summary>

Raw unnormalized **`62.50%`** → basic lowercase/punctuation strip **`44.12%`** → bilateral Whisper normalization **`3.03%`** (exact $1/33$) → asymmetric hypothesis-only mismatch **`71.88%`**.

</details>

<details>
<summary>✅ Final Answer</summary>

Raw vs. bilateral spans $62.50 - 3.03 = \mathbf{59.47\ \mathrm{pp}}$; asymmetric mismatch vs. bilateral spans **`68.84 pp`** (`68.85 pp` rounded in Figure 65(a)).

**Common Pitfall**: Feeding an author's pre-normalized hypotheses into a local script with a different reference normalizer, fabricating tens of percentage points of ghost WER.

</details>

<a id="e15-03"></a>

#### E15-03 `[Warm-Up · Paper & Pencil]`: Code-Switched MER vs. Unsafe English Regex and Pure CER

First score two semantically identical Mandarin-English code-switched sentences differing only in `Python` casing and full-width (`U+FF0C`, `U+3002`) vs. ASCII punctuation using unsafe ASCII-space regex WER, punctuation-retaining CER, and standard MER. Next, hand-compute CER and MER when a single English word (`"Whisper"` $\to$ `"WavLM"`) is misrecognized inside a 6-unit phrase (5 Han characters + 1 English word).

<details>
<summary>💡 Hint</summary>

Hand-checking the second sentence is immediate: stripping spaces leaves `5 Han chars + 7 letters = 12` characters (`Whisper → WavLM` needs 6 character edits), whereas MER has `5 + 1 = 6` units with just `1` wrong word.

</details>

<details>
<summary>🔑 Key Step</summary>

Whitespace WER is 2/5 (40.00%) for the equivalent pair. After removing spaces, CER counts three edits in 33 characters (9.09%): the case of the P in Python, comma width, and the missing final period. MER is 0/16. In the second pair whitespace WER is 1/3 (33.33%).

</details>

<details>
<summary>✅ Final Answer</summary>

- Pure character CER: length $5 + 7 = 12$ chars; `Whisper → WavLM` takes 6 edits (keep initial `W`, 6 subs/dels), giving $\mathrm{CER} = 6/12 = \mathbf{50.00\%}$.
- Standard MER: length $5 + 1 = 6$ units; 1 word substitution gives $\mathrm{MER} = 1/6 \approx \mathbf{16.67\%}$.

**Common Pitfall**: Running default whitespace `jiwer` WER or pure CER on code-switched speech—the former glues entire Han clauses into 1 word, while the latter penalizes long English loanwords $5\times$–$10\times$.

</details>

<a id="e15-04"></a>

#### E15-04 `[Core · Paper & Lab]`: Multi-Speaker Meeting cpWER Minimum-Permutation Search

Evaluate a 3-speaker, 25-word meeting via Eq. `(15-5)`: reference `spk_A` = `"let us review the quarterly budget" + "we need faster latency"` (10 words), `spk_B` = `"i agree with the timeline" + "let us ship on friday"` (10 words), `spk_C` = `"please check the license audit"` (5 words).

Hypothesis `spk_0` outputs all of `spk_B`, `spk_1` outputs all of `spk_A` (with `"faster"` $\to$ `"lower"`), and `spk_2` outputs all of `spk_C`. Compare unpermuted fixed-order WER (`E15-04`) against exact hand-derived `cpWER`.

<details>
<summary>💡 Hint</summary>

Three speakers have $3! = 6$ bijections; mapping `(A, B, C) → (1, 0, 2)` aligns all three tracks identically except for one word (`faster → lower`).

</details>

<details>
<summary>🔑 Key Step</summary>

Forcing `spk_A` against `spk_0` and `spk_B` against `spk_1` inflates naive WER to **`72.00%`** (`18/25`).

</details>

<details>
<summary>✅ Final Answer</summary>

Optimal bijection $\pi^*: \mathrm{spk\_A} \to \mathrm{spk\_1},\ \mathrm{spk\_B} \to \mathrm{spk\_0},\ \mathrm{spk\_C} \to \mathrm{spk\_2}$ reduces total edits to $N_S = 1, N_D = 0, N_I = 0$, giving exact $\mathrm{cpWER} = 1/25 = \mathbf{4.00\%}$.

**Common Pitfall**: Conflating arbitrary diarization cluster IDs with ASR recognition errors, falsely failing a 96%-accurate transcript.

</details>

<a id="e15-05"></a>

#### E15-05 `[Zero-GPU Lab]`: Red Line 1 — Cross-Panel MOS Anchor Drift vs. Within-Panel Paired CMOS

Run `chapter14_experiments.py` to reproduce `E15-05` (`seed=2026`, `simulate_cross_panel_mos_shift`): five systems have true quality $[1.8, 2.5, 3.6, 4.3, 4.7]$, with System #2 (true 3.6) evaluated in weak-anchor panel $\{0, 1, 2\}$ and strong-anchor panel $\{2, 3, 4\}$ (30 raters each). Compute System #2's mean absolute MOS in both panels, the phantom shift, and compare against within-panel paired CMOS (System #4 minus System #2) and its 95% CI half-width.

<details>
<summary>💡 Hint</summary>

In `{1.8, 2.5, 3.6}`, System #2 is the best clip so raters stretch it upward; in `{3.6, 4.3, 4.7}`, it is the worst clip so raters push it downward—classic Range-Equalizing Bias.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Cross-panel absolute MOS drift**: System #2 scores **`3.818`** in the weak-anchor panel yet drops to **`2.989`** in the strong-anchor panel—creating a **`+0.830`-point** phantom gap from identical audio.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Within-panel paired CMOS**: System #4 minus System #2 yields mean **`+1.345`** with tight 95% CI half-width **`±0.091`**, canceling listener and panel drift.

**Common Pitfall**: Subtracting `MOS 4.21` from Paper A and `MOS 3.95` from Paper B to claim a `0.26`-point win.

</details>

<a id="e15-06"></a>

#### E15-06 `[Core · Paper & Lab]`: Red Line 2A — `SIM-o` vs. `SIM-r` Coloration Inflation and Rank Inversion

First **hand-compute** theoretical `SIM-o`, `SIM-r`, and bias $\Delta_{\mathrm{SIM}}$ via Eqs. `(15-6)`–`(15-7)` for Codec A ($\alpha = 0.95, \gamma = 0.78, \eta = 0.60, \beta_{\mathrm{col}} = 0.10$) and colored Codec B ($\alpha = 0.72, \gamma = 0.66, \eta = 0.55, \beta_{\mathrm{col}} = 0.68$).

Then run `chapter14_experiments.py` to check 64-dim noisy hypersphere (`σ = 0.06`, 120 utterances) empirical means in `E15-06` and verify rank inversion.

<details>
<summary>💡 Hint</summary>

Focus on the **$+\beta_{\mathrm{col}}^2$** term in Eq. `(15-7)`'s `SIM-r` numerator: for Codec B ($\beta_{\mathrm{col}} = 0.68$), $\beta_{\mathrm{col}}^2 = \mathbf{0.4624}$ nearly matches true timbre term $\alpha\gamma = 0.4752$.

</details>

<details>
<summary>🔑 Key Step</summary>

- Codec A: $\mathrm{SIM\text{-}o} = 0.78 / \sqrt{0.78^2+0.60^2+0.10^2} = 0.78/0.9891 = \mathbf{0.7886}$; $\mathrm{SIM\text{-}r} = (0.741 + 0.01)/(0.9552\times 0.9891) = \mathbf{0.7948}$.
- Codec B: $\mathrm{SIM\text{-}o} = 0.66 / 1.0957 = \mathbf{0.6024}$; $\mathrm{SIM\text{-}r} = (0.4752 + 0.4624)/(0.9904\times 1.0957) = \mathbf{0.8641}$, yielding analytical bias $\Delta_{\mathrm{SIM}} = \mathbf{+0.2617}$.

</details>

<details>
<summary>✅ Final Answer</summary>

Codec A averages `SIM-o = 0.7867 / SIM-r = 0.7911`; Codec B averages `SIM-o = 0.6019 / SIM-r = 0.8609`—a **complete rank inversion** (`SIM-r` wrongly ranks B > A).

**Common Pitfall**: Copying headline `SIM` numbers across TTS papers without checking whether each table used `SIM-o` or `SIM-r`.

</details>

<a id="e15-07"></a>

#### E15-07 `[Zero-GPU Lab]`: Red Line 2B — DEAF Acoustic Blindness and AudioJudge Order-Flip Bias

Run `chapter14_experiments.py` to reproduce `E15-07` (`seed=2026`, 200 pairs, `deaf_and_order_bias_audit`): (1) on DEAF audio-text conflict probes with text dominance $w_{\mathrm{text}} = 0.68$, compute acoustic faithfulness and text hijack rate; (2) on pairwise judging with first-slot bias $0.42$, compute one-way first-slot rate, raw accuracy, $(A, B) \leftrightarrow (B, A)$ flip rate, and swapped-consensus accuracy.

<details>
<summary>💡 Hint</summary>

With $w_{\mathrm{text}} = 0.68 > 0.5$, the expected score favors text on conflict probes. Reverse the order of each pair and retain it in the consensus subset only if the judge picks the same candidate twice. Both votes can still be wrong.

</details>

<details>
<summary>🔑 Key Step</summary>

- **DEAF audio-text conflict audit**: Acoustic faithfulness falls to **`16.0%`** (`0.16`), while **`84.0%`** (`0.84`) of verdicts are hijacked by contradictory transcripts.

</details>

<details>
<summary>✅ Final Answer</summary>

- **AudioJudge order-swap debiasing**: One-way `(A, B)` favors slot 1 **`74.0%`** of the time with **`71.0%`** accuracy; reversing to `(B, A)` flips **`52.0%`** of decisions, and treating flips as ties boosts consistent-subset accuracy to **`100.0%`**.

**Common Pitfall**: Shipping models chosen by single-pass Audio-LLM judging with neither order-swapping nor audio-text conflict checks.

</details>

<a id="e15-08"></a>

#### E15-08 `[Warm-Up · Paper & Pencil]` Repeated-task reliability and parameter-filling denominators

Use Eq. `(15-8)` for three hypothetical tasks with fixed call success probabilities $0.85$, $0.796$ and $0.38$. Compute the probability of all four independent trials succeeding in each case. Repeat with eight trials for the second task. Average the single-tool, retrieval and parallel parameter-filling scores of 1.25%, 0% and 0.29%. Why can the single-tool selection score of 99.75% alone not supply a conditional success rate?

<details>
<summary>💡 Hint</summary>

1. Multiply the same probability four times. Square that result to obtain the eight-trial value.
2. Each trial starts a fresh call. Turns inside one conversation share history and may depend on one another.

</details>

<details>
<summary>🔑 Key Step</summary>

- Task A ($p=0.85$): $\mathrm{pass}^4 = 0.85^4 = \mathbf{0.5220\ (52.20\%)}$.
- Task B ($p=0.796$): $\mathrm{pass}^4 = 0.796^4 = \mathbf{0.4015\ (40.15\%)}$; $\mathrm{pass}^8 = 0.796^8 = \mathbf{0.1612\ (16.12\%)}$.
- Task C ($p=0.38$): $\mathrm{pass}^4 = 0.38^4 = \mathbf{0.0209\ (2.09\%)}$.

</details>

<details>
<summary>✅ Final Answer</summary>

The macro average is $(1.25+0+0.29)/3=0.5133$ percent. The tool selection score covers one task. Dividing a three-task mean by that score mixes populations. For a conditional rate, count queries with correct arguments among the same queries with correct tool selection.

</details>

<a id="e15-09"></a>

#### E15-09 `[Warm-Up · Paper & Pencil]`: Red Line 3 — Streaming Lookahead Causality and Hop-Normalized RTF Audit

*Cross-chapter spiral: pairs with Appendix A [E21-08](21_appendix-symbols-math.md#e21-08) on streaming RTF normalization.*

A sliding-window model has hop $D_{\mathrm{hop}} = 80\ \mathrm{ms}$, window $D_{\mathrm{win}} = 320\ \mathrm{ms}$ ($4\times$ overlap), single-stream compute $65\ \mathrm{ms}$, lookahead $L_{\mathrm{la}} = 2$ frames, and contention scaling $T(C) = 65 \times (1 + 0.08(C - 1))$.

Using Eq. `(15-1)`, hand-compute single-stream ($C=1$) and 6-stream ($C=6$) true $\mathrm{RTF}_{\mathrm{hop}}$, algorithmic latency, strict causality, and deceptive 6-stream $\mathrm{RTF}_{\mathrm{win}}$, comparing against strictly causal T-Mimi ($4.4\ \mathrm{ms}$ compute, zero lookahead, $D_{\mathrm{hop}} = D_{\mathrm{win}} = 80\ \mathrm{ms}$).

<details>
<summary>💡 Hint</summary>

1. Algorithmic latency equals $D_{\mathrm{hop}} \times (1 + L_{\mathrm{la}})$ (current chunk acquisition plus future lookahead).
2. At $C = 6$, contention adds $6 - 1 = 5$ extra streams: $T(6) = 65 \times (1 + 0.40) = 91.0\ \mathrm{ms}$, then divide by `80 ms` vs. `320 ms`.

</details>

<details>
<summary>🔑 Key Step</summary>

- True $\mathrm{RTF}_{\mathrm{hop}} = 65/80 = \mathbf{0.8125} < 1$; algorithmic latency $= 80\times(1 + 2) = \mathbf{240.0\ \mathrm{ms}}$; since $L_{\mathrm{la}} = 2 > 0$, **not strictly causal** (chunked streaming).

</details>

<details>
<summary>✅ Final Answer</summary>

- Effective compute: $T(6) = 65\times(1 + 0.08\times 5) = 91.0\ \mathrm{ms}$.
- True $\mathrm{RTF}_{\mathrm{hop}} = 91.0/80.0 = \mathbf{1.1375} > 1$ (guaranteed stall backlog); deceptive window $\mathrm{RTF}_{\mathrm{win}} = 91.0/320.0 = \mathbf{0.2844}$ ($4\times$ understated).
- Strictly causal `T-Mimi`: $L_{\mathrm{la}} = 0$, true $\mathrm{RTF}_{\mathrm{hop}} = 4.4/80.0 = \mathbf{0.055}$.

**Common Pitfall**: Writing $0.08 \times 6$ instead of $0.08 \times (6 - 1)$, or omitting the current chunk's 1-frame acquisition time from algorithmic latency.

</details>

<a id="e15-10"></a>

#### E15-10 `[Core · Paper & Lab]`: Four-Layer Commercial License Gate Audit Across Eight Open Stacks

Under a policy of "commercial cloud Pipecat + USD 2M ARR," apply Eq. `(15-9)` and §15.5's archetypes (verifiable via `chapter14_experiments.py`) to classify each of 8 stacks as `PASS` or `BLOCK` and name the blocking layer:

`Qwen2.5-Omni-7B`, `Qwen2.5-Omni-3B`, `F5-TTS`, `Qwen3-TTS-12Hz + AudioSeal`, `livekit-turn-detector + silero-vad`, `pipecat-smart-turn-v3 + silero-vad`, `LivePortrait`, and `NeMo-Parakeet-TDT-0.6B-v2 + NeMo-Sortformer (v1)`.

<details>
<summary>💡 Hint</summary>

Run four checks on every module: ① Code license? ② Exact size/version weight card? ③ Emilia-NC training taint? ④ Exclusive runtime or InsightFace plugin? Any single red cell triggers `BLOCK`.

</details>

<details>
<summary>🔑 Key Step</summary>

Result: **`5` blocked (`BLOCK`)** and **`3` cleared (`PASS`)**:

- **Blocked (5)**: ① `Qwen2.5-Omni-3B` (L2 Qwen Research NC); ② `F5-TTS` (L2+L3 original Emilia NC); ③ `livekit-turn-detector` inside Pipecat (L2/L4 LiveKit Agents lock-in); ④ `LivePortrait` (L4 embedded InsightFace NC); ⑤ legacy offline `Sortformer v1` (L2 NC—note upgrading to `Streaming Sortformer v2/v2.1` passes).

</details>

<details>
<summary>✅ Final Answer</summary>

- **Cleared (3)**: ① `Qwen2.5-Omni-7B` (Apache-2.0); ② `Qwen3-TTS-12Hz + AudioSeal` (Apache-2.0 + MIT); ③ `pipecat-smart-turn-v3 + silero-vad` (BSD-2 + MIT).

**Common Pitfall**: Assuming `Qwen2.5-Omni-3B` is commercial because `7B` in the same repository is Apache-2.0 (`L01` size-split trap).

</details>

<a id="e15-11"></a>

#### E15-11 `[Core · Paper & Lab]`: License Policy Boundary Sweep Across Edge, Revenue, and Strict OSI

Using §15.5 rules (verifiable via `chapter14_experiments.py`), test how verdicts flip across four policy boundaries: (1) commercial on-device edge comparing `TEN-VAD` vs. `silero-vad`; (2) `LTX-2` (USD 10M ARR cap) at USD 3M vs. USD 25M ARR; (3) strict OSI-only policy rejecting custom AUPs comparing `Gemma 3n` vs. `Gemma 4`; (4) moving `livekit-turn-detector` back inside LiveKit Agents.

<details>
<summary>💡 Hint</summary>

Separate three states: `PASS` (unrestricted), `WARN` (currently valid, requires tracking revenue/lock-in), and `BLOCK` (immediate violation).

</details>

<details>
<summary>🔑 Key Step</summary>

1. **On-device edge**: `TEN-VAD` hits **`BLOCK`** (no-edge + anti-compete rider); MIT `silero-vad` scores **`PASS`**.

</details>

<details>
<summary>✅ Final Answer</summary>

1. **Revenue cap**: `LTX-2` is **`WARN`** at USD 3M ARR (track threshold) and flips to **`BLOCK`** at USD 25M ARR.
2. **Strict OSI policy**: Custom-AUP `Gemma 3n` hits **`BLOCK`**; Apache-2.0 `Gemma 4` (audio tiers) scores **`PASS`**.
3. **Inside LiveKit runtime**: `livekit-turn-detector` relaxes from cross-framework `BLOCK` to lock-in **`WARN`**.

**Common Pitfall**: Treating compliance as a one-time onboarding spreadsheet—crossing USD 10M ARR or moving from cloud to edge silently breaks previously valid components.

</details>

<a id="e15-12"></a>

#### E15-12 `[Core · Paper & Lab]`: Hard-Constraint Pareto Selection — Support Agent (S1) and Offline Smartphone Edge (S2)

Apply Eq. `(15-10)` to six candidates each in S1 and S2 (first apply hard gates, then prune dominated options, then list frontier $\mathcal{P}^*$; check via `chapter14_experiments.py`):

The options in S1 and S2 use hypothetical values and eligibility flags for practicing selection. The scores do not come from one shared evaluation and cannot rank the named products.

- **Scenario S1**: Hard gates: commercial, TTFA $\le 400\ \mathrm{ms}$, cost $\le \$0.08$/min, task $\ge 70$; optimize latency $\downarrow$, cost $\downarrow$, task $\uparrow$. Candidates (assumed ten-turn inputs): ① `gemini-4-live` (com, 390 ms, 0.029, 79.6); ② `gpt-live-1.1` (com, 320 ms, 0.058, 81.7); ③ `gpt-realtime-2.1-uncached` (com, 340 ms, 0.152, 76.0); ④ `SelfHost-vLLM-Omni-FP8` (com, 234 ms, 0.006, 74.0); ⑤ `Cascaded-PSTN` (com, 580 ms, 0.040, 78.0); ⑥ `Freeze-Omni-Local` (NC, 280 ms, 0.010, 68.0).
- **Scenario S2**: Hard gates: commercial, offline, RAM $\le 3.0\ \mathrm{GiB}$, chunk $\le 100\ \mathrm{ms}$; optimize RAM $\downarrow$, chunk $\downarrow$, quality $\uparrow$. Candidates: ① `Gemma-3n-E2B-LiteRT` (com/off, 2.0 GiB, 49 ms, 82); ② `Gemma-4-Edge-INT4` (com/off, 2.6 GiB, 55 ms, 86); ③ `Sherpa-Parakeet+Kokoro82M` (com/off, 0.9 GiB, 28 ms, 78); ④ `MiniCPM-o-4.5-Q4` (com/off, 6.5 GiB, 85 ms, 89); ⑤ `Qwen2.5-Omni-3B-Mobile` (NC/off, 2.4 GiB, 60 ms, 80); ⑥ `Cloud-Gemini-Live` (com/cloud, 0.1 GiB, 390 ms, 92).

<details>
<summary>💡 Hint</summary>

Cross out any candidate failing a single hard gate first (3 pruned in each scenario), then compare the remaining 3 pairwise across all objectives.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Scenario S1**: Stage 1 prunes **`3` options**—`gpt-realtime-2.1-uncached` (`0.152 > 0.08`), `Cascaded-PSTN` (`580 > 400`), and `Freeze-Omni-Local` (NC & `68 < 70`). SelfHost minimizes latency and cost. GPT has the highest task score. Gemini costs less than GPT and scores higher than SelfHost. It leads no single objective, yet neither rival dominates it. All three form the frontier $\mathcal{P}^*$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Scenario S2**: Stage 1 prunes **`3` options**—`MiniCPM-o-4.5-Q4` (`6.5 > 3.0 GiB`), `Qwen2.5-Omni-3B-Mobile` (NC), and `Cloud-Gemini-Live` (not offline & >100 ms). The remaining 3 form a strict RAM-quality ladder (`Sherpa 0.9G/78` → `Gemma-3n 2.0G/82` → `Gemma-4 2.6G/86`), all entering $\mathcal{P}^*$.

**Common Pitfall**: Letting high-scoring `Cloud-Gemini-Live` or `6.5 GiB MiniCPM-o` sneak into a 3 GiB offline phone shortlist via weighted sums.

</details>

<a id="e15-13"></a>

#### E15-13 `[Core · Paper & Lab]`: Hard-Constraint Pareto Selection — Commercial Dubbing TTS (S3) and On-Prem Meeting ASR (S4)

Apply Eq. `(15-10)` to six candidates each in S3 and S4, distinguishing Stage-1 rejections, Stage-2 dominated candidates, and exact frontier $\mathcal{P}^*$ (check via `chapter14_experiments.py`):

- **Scenario S3**: Hard gates: commercial-clean, EN WER $\le 2.20\%$, ZH CER $\le 1.30\%$; optimize EN $\downarrow$, ZH $\downarrow$, TTFA $\downarrow$. Candidates: ① `Qwen3-TTS-12Hz-1.7B` (com, 1.24%, 0.77%, 101 ms); ② `CosyVoice-3-RL` (com, 1.45%, 0.71%, 150 ms); ③ `48 kHz continuous flow-matching candidate`, labeled `VoxCPM2-48kHz` in the script (com, 1.84%, 0.97%, 180 ms); ④ `F5-TTS-Emilia` (NC, 1.83%, 1.56%, 320 ms); ⑤ `Voxtral-4B-TTS` (NC, 1.60%, 1.10%, 140 ms); ⑥ `CosyVoice-2` (com, 2.57%, 1.45%, 150 ms).
- **Scenario S4**: Hard gates: commercial-clean, on-prem, eight-set Open ASR WER $\le 7.50\%$; optimize WER $\downarrow$, RTFx $\uparrow$. Candidates: ① `Qwen3-ASR-1.7B+Pyannote-MIT` (com/loc, eight-set WER and RTFx unavailable); ② `Canary-Qwen-2.5B+Pyannote-MIT` (com/loc, 5.63%, 418.28×); ③ `Parakeet-TDT-0.6B-v2+Pyannote-MIT` (com/loc, 6.05%, 3386.02×); ④ `Whisper-large-v3+Pyannote-MIT` (com/loc, 7.44%, 145.51×); ⑤ `Parakeet-v2+Sortformer-NC` (NC/loc, 6.05%, 2800×); ⑥ `GPT-4o-Transcribe-Cloud` (com/cloud, 5.80%, 500×).

<details>
<summary>💡 Hint</summary>

Practice **Stage-2 dominance elimination**: feasible candidates can still lose on *every* objective to another feasible option (inspect candidate ③ in S3 and candidate ④ in S4).

</details>

<details>
<summary>🔑 Key Step</summary>

- **Scenario S3**: Stage 1 prunes **`3` options** (`F5-TTS-Emilia` and `Voxtral-4B-TTS` NC; `CosyVoice-2` exceeds both error caps). Among the 3 feasible options, the 48 kHz continuous candidate (`1.84%, 0.97%, 180 ms`) is strictly dominated on all three axes by `Qwen3-TTS-12Hz-1.7B` and `CosyVoice-3-RL`, leaving **`Qwen3-TTS-12Hz-1.7B` and `CosyVoice-3-RL`** on the 3D frontier (the 48 kHz option joins only if native 48 kHz bandwidth is added explicitly as objective 4).

</details>

<details>
<summary>✅ Final Answer</summary>

- **Scenario S4.** Remove the cloud and ineligible candidates. Qwen3-ASR lacks matched WER and RTFx, so its eligibility remains unknown. Three pass. Canary and Parakeet v2 both dominate Whisper and form the frontier. For WER alone, Canary wins with 5.63%.

**Common Pitfall**: Treating every feasible candidate as Pareto-optimal without checking pairwise dominance.

</details>

<a id="e15-14"></a>

#### E15-14 `[★ Advanced · Zero-GPU Lab]`: Bradley-Terry MLE and 200-Resample Bootstrap 95% Confidence Intervals

Run `chapter14_experiments.py` to reproduce `E15-14` (`seed=2026`): on a 6-model, 600-match blind arena (40 matches/pair) with true strengths $\boldsymbol{\beta} = [1.10, 0.42, 0.35, -0.15, -0.62, -1.10]$ (Models 1 and 2 intentionally close), solve unregularized damped-Newton MLE via Eqs. `(15-11)`–`(15-15)`, run 200 bootstrap resamples, report gradient infinity norm, Elo scores, 95% CI widths, and compare the intervals for ranks 1 and 2, then 2 and 3. Does overlap alone determine whether a difference is significant?

<details>
<summary>💡 Hint</summary>

Mentally estimate true Elo gaps via Eq. `(15-12)` ($400 / \ln 10 \approx 173.72$): #1 vs. #2 differs by $(1.10 - 0.42)\times 173.72 \approx 118$ points, while Models 1 & 2 differ by just $0.07 \times 173.72 \approx 12$ points. Both estimated gaps and interval endpoints vary across samples.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Convergence**: Centered gradient infinity norm reaches **`1.18e-14`**, satisfying KKT first-order optimality.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Elo & 95% CI widths**: Estimated Elo scores are **`[1177.3, 1051.6, 1068.0, 980.9, 891.8, 830.4]`** (sampling noise edges Model 2 slightly ahead of Model 1), with 200-resample 95% CI widths `[91.0, 84.8, 84.8, 92.8, 88.9, 89.2]`.
- **Reading the intervals.** Ranks 1 and 2 (`1177.3` and `1068.0`) differ by `109.3` points and have disjoint intervals. Ranks 2 and 3 (`1068.0` and `1051.6`) differ by `16.4` points and have overlapping intervals. Overlap alone cannot establish a tie. For a prespecified pair, subtract ratings within each resample and check whether the 95% interval for the difference contains zero.

**Common Pitfall**: Declaring SOTA victory from a 10–15 point arena lead while ignoring ~85-point 95% CI widths.

</details>

<a id="e15-15"></a>

#### E15-15 `[★ Advanced · Zero-GPU Lab]`: Proxy-Metric Calibration and Near-Human Ceiling Rank Inversion

Run `chapter14_experiments.py` to reproduce `E15-15`: using eight synthetic systems with simulated MOS `2.45–4.65`, compare global Spearman $\rho_S$ of UTMOS vs. multi-axis TTSDS2 and UTMOS linear-calibration RMSE; then zoom into the top-4 near-human subset (`4.06–4.65`, §15.7.2 table) to recompute $\rho_S$ and Kendall $\tau_a$.

<details>
<summary>💡 Hint</summary>

Picture the 8-system plot as an arch: rising scores from `2.45` to `4.0` pull global $\rho_S$ to `0.76`, yet zooming into the decisive top-4 ceiling bends downward, flipping rank correlation straight to `-1.0`.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Full 8-system cohort**: UTMOS reaches global $\rho_S = \mathbf{0.7619}$ (calibration RMSE `0.2324`); `TTSDS2` achieves $\rho_S = \mathbf{0.9762}$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Top-4 high-fidelity subset (`4.06–4.65`)**: Over-smoothed TTS scores `4.38` on UTMOS (beating human `4.18`), inverting UTMOS completely to $\rho_S = \mathbf{-1.0}$ and $\tau_a = \mathbf{-1.0}$ (RMSE worsens to **`0.3051`**), while `TTSDS2` holds $\rho_S = \mathbf{+1.0}$.

**Common Pitfall**: Using global $\rho_S = 0.76$ as a green light to plug raw UTMOS into RL reward functions—reward hacking turns voices flat and lifeless.

</details>

<a id="e15-16"></a>

#### E15-16 `[★ Advanced · Paper & Lab]`: Bias-Reduced $\mathrm{FAD}_\infty$ Extrapolation and Rank-Deficient PSD Clamping

In $d = 12$ Gaussian dimensions, let reference embeddings follow $\mathcal{N}(\mathbf{0}, \mathbf{I}_{12})$ and generated embeddings shift the first 4 coordinates by $\Delta\mu = 0.5$ with std $\sigma_g = 1.25$ (remaining 8 unchanged). First **hand-compute** exact $\mathrm{FAD}_{\mathrm{true}}$ via Eq. `(15-16)` and the 1D formula; then run `chapter14_experiments.py` (`E15-16`) to compare raw FAD at $n = 40$ and $n = 800$, $1/n \to 0$ extrapolated $\mathrm{FAD}_\infty$ (Eq. `(15-17)`), and rank-deficient PSD clamping at $n = 8 < d$.

<details>
<summary>💡 Hint</summary>

Independent coordinates yield diagonal covariances, so 12D FAD simply sums twelve 1D terms $(\mu_r - \mu_g)^2 + (\sigma_r - \sigma_g)^2$—the last 8 contribute `0`, leaving 4 identical terms.

</details>

<details>
<summary>🔑 Key Step</summary>

Each of the first 4 dimensions adds $0.5^2 + (1.0 - 1.25)^2 = 0.25 + 0.0625 = 0.3125$, so:

$$\mathrm{FAD}_{\mathrm{true}} = 4 \times 0.3125 = 1.00 + 0.25 = \mathbf{1.2500}$$

</details>

<details>
<summary>✅ Final Answer</summary>

- Raw finite-sample FAD: $n = 40$ inflates to **`3.9252`** (`+2.6752` bias, >200% error); $n = 800$ still holds `1.4647`.
- $1/n$ linear extrapolation ($n \in \{100, 160, 250, 400, 800\}$): $R^2 = \mathbf{0.9975}$, $\mathrm{FAD}_\infty = \mathbf{1.3058}$, slashing absolute error 98% down to **`0.0558`**.
- Severe rank deficiency ($n = 8 < 12$): symmetric PSD clamping absorbs `-8.08e-16` roundoff eigenvalues cleanly, returning real **`12.1162`**.

**Common Pitfall**: Confusing variance with standard deviation inside $(1 - \sigma_g)^2$—here $\sigma_g = 1.25$ is already the standard deviation (variance $1.5625$).

</details>

---

## Primary Sources & Further Reading

> Below are 20 foundational papers curated for focused reading; the full 88-corpus/benchmark catalog, complete 251-repo license index, and arXiv errata archive live in Research Handbook [**`HB-06`**](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md).

1. Srivastav, V. et al. (2025). *Open ASR Leaderboard: Towards Reproducible and Transparent Multilingual and Long-Form Speech Recognition Evaluation*. [arXiv:2510.06961](https://arxiv.org/abs/2510.06961).
2. Shi, X. et al. (2026). *Qwen3-ASR Technical Report*. [arXiv:2601.21337](https://arxiv.org/abs/2601.21337); Kingsbury, B. et al. (2026). *IBM Granite 5.0 TurboCTC*. [arXiv:2609.20104](https://arxiv.org/abs/2609.20104).
3. Xu, K.-T. et al. (2026). *FireRedASR2S Technical Report*. [arXiv:2603.10420](https://arxiv.org/abs/2603.10420).
4. Anastassiou, P. et al. (2024). *Seed-TTS: A Family of High-Quality Versatile Speech Generation Models*. [arXiv:2406.02430](https://arxiv.org/abs/2406.02430).
5. Du, Z. et al. (2025). *CosyVoice 3 (CV3-Eval)*. [arXiv:2505.17589](https://arxiv.org/abs/2505.17589); Hu, H. et al. (2026). *Qwen3-TTS*. [arXiv:2601.15621](https://arxiv.org/abs/2601.15621).
6. Minixhofer, C. et al. (2025). *TTSDS2: Resources and Benchmark for Evaluating Text-to-Speech Systems*. [arXiv:2506.19441](https://arxiv.org/abs/2506.19441).
7. Manku, R. R. et al. (2025). *EmergentTTS-Eval*. [arXiv:2505.23009](https://arxiv.org/abs/2505.23009); Tjandra, A. et al. (2025). *Meta Audiobox Aesthetics*. [arXiv:2502.05139](https://arxiv.org/abs/2502.05139).
8. Défossez, A. et al. (2024). *Moshi & Mimi*. [arXiv:2410.00037](https://arxiv.org/abs/2410.00037); Gong, Y. et al. (2026). *MOSS-Audio-Tokenizer*. [arXiv:2602.10934](https://arxiv.org/abs/2602.10934).
9. Wu, H. et al. (Meta, 2026). *T-Mimi: A Transformer-based Mimi Decoder for Real-Time On-Phone TTS*. [arXiv:2601.20094](https://arxiv.org/abs/2601.20094).
10. He, H. et al. (2024/2025). *Emilia & Emilia-YODAS*. [arXiv:2407.05361](https://arxiv.org/abs/2407.05361), [arXiv:2501.15907](https://arxiv.org/abs/2501.15907).
11. Sakshi, S. et al. (2024). *MMAU*. [arXiv:2410.19168](https://arxiv.org/abs/2410.19168); Kumar, S. et al. (2025). *MMAU-Pro*. [arXiv:2508.13992](https://arxiv.org/abs/2508.13992); Ma, Z. et al. (2025). *MMAR*. [arXiv:2505.13032](https://arxiv.org/abs/2505.13032).
12. Yang, C.-K. et al. (2025). *SAKURA*. [arXiv:2505.13237](https://arxiv.org/abs/2505.13237); Zhao, F. et al. (2026). *HalluAudio*. [arXiv:2604.19300](https://arxiv.org/abs/2604.19300).
13. Lin, G.-T. et al. (2025/2026). *Full-Duplex-Bench v1–v3*. [arXiv:2503.04721](https://arxiv.org/abs/2503.04721), [arXiv:2510.07838](https://arxiv.org/abs/2510.07838), [arXiv:2604.04847](https://arxiv.org/abs/2604.04847).
14. Jain, D. et al. (2025). *VoiceAgentBench*. [arXiv:2510.07978](https://arxiv.org/abs/2510.07978); Ray, S. et al. (2026). *$\tau$-Voice*. [arXiv:2603.13686](https://arxiv.org/abs/2603.13686).
15. Ye, J. et al. (2026). *VoiceGiraffe*. [arXiv:2605.27976](https://arxiv.org/abs/2605.27976); Gosai, A. et al. (2025). *Audio MultiChallenge*. [arXiv:2512.14865](https://arxiv.org/abs/2512.14865).
16. Li, C. et al. (2026). *URGENT 2026 Speech Enhancement Challenge*. [arXiv:2601.13531](https://arxiv.org/abs/2601.13531); Wang, X. et al. (2026). *ASVspoof 5*. [arXiv:2601.03944](https://arxiv.org/abs/2601.03944).
17. Kilgour, K. et al. (2019). *Fréchet Audio Distance*. [arXiv:1812.08466](https://arxiv.org/abs/1812.08466); Gui, A. et al. (2024). *`fadtk`*. [arXiv:2311.01616](https://arxiv.org/abs/2311.01616).
18. Manakul, P. et al. (2025). *AudioJudge*. [arXiv:2507.12705](https://arxiv.org/abs/2507.12705); Xiong, J. et al. (2026). *DEAF*. [arXiv:2603.18048](https://arxiv.org/abs/2603.18048); Jeon, J. et al. (2026). *ParaPairAudioBench*. [arXiv:2606.24648](https://arxiv.org/abs/2606.24648).
19. Geng, M. et al. (2026). *Qwen2-Audio Quantization Case Study*. [arXiv:2609.26823](https://arxiv.org/abs/2609.26823); Osakuade, O. & King, S. (2026). *Lexical Tone is Hard to Quantize*. [arXiv:2604.07467](https://arxiv.org/abs/2604.07467).
20. Medennikov, I. et al. (2025). *Streaming Sortformer*. [arXiv:2507.18446](https://arxiv.org/abs/2507.18446); Plachouras, C. et al. (2026). *BEANS-Next*. [arXiv:2610.10663](https://arxiv.org/abs/2610.10663).
