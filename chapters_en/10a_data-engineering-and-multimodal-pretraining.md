# Chapter 10a: Audio Data Engineering, Dataset Curation & Multimodal Pretraining

🌐 [简体中文](../chapters/10a_data-engineering-and-multimodal-pretraining.md) ｜ **English**

> **Prerequisites & Reading Guide**: This chapter sits at **Gate 2b** and assumes Chapter 0 foundations (log-likelihood, KL divergence, cross-entropy) alongside acoustic front-ends, discrete codecs, and omni backbones from Chapters 2–4. It is the book's sole authoritative home for **speech/omni scaling laws, open corpora and four-layer data licensing, wild-audio curation, deduplication, A/V synchronization, and four-modality pretraining**. Multimodal SFT, preference optimization, and audio RL continue in [Chapter 11](11_sft-preference-and-audio-rl.md); the exhaustive 88-corpus catalog lives in Layer-2 Handbook [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md); runnable curation and LoRA recipes live in [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md) and [HB-07 Workshop 2](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md).

| Reading Track | Recommended Coverage | Companion Labs & Handbooks |
|---|---|---|
| **Core Engineering Track (Track A/B)** | §10a.1 Scaling laws → §10a.2 Corpora & 4-layer licensing → §10a.3 Curation funnel → §10a.4 Dedup, sync & collapse → §10a.5 Four-modality pretraining | Pair with Chapter 11 `E11-01`–`E11-07` & `HB-07` Workshop 2 |
| **Data Infrastructure Deep Dive (Track C)** | Full chapter including §10a.4 acoustic LSH/sync math & §10a.6 three worked examples | Pair with `HB-03 §4` (`Emilia-Pipe`/`Lhotse` CLI) & `HB-06 §1A` |

The previous ten chapters unpacked representations, architectures, core tasks, and real-time voice agent stacks. Industrial deployments repeatedly demonstrate, however, that the decisive ceiling on omni foundation model quality and commercial legality lies less in attention micro-variants than in **data engineering and multimodal pretraining governance**.

Feeding millions to hundreds of millions of hours of wild audio and video into a text LLM exposes four structural bottlenecks. First is the **compute scaling tax** of pure-audio autoregression; second is hidden **non-commercial and copyleft taint** inside popular open corpora.

Third are wild-audio noise, near-duplicates, benchmark leakage, and **prosody collapse** from recursive synthetic data. Fourth is **video gradient domination and text forgetting** during joint four-modality pretraining.

This chapter follows the production data pipeline end to end. Section §10a.1 derives speech scaling laws and text warm-start efficiency; §10a.2 maps flagship corpora and four-layer licensing gates; §10a.3 dissects six-stage wild-audio curation and streaming packing. Section §10a.4 builds deduplication, anti-contamination, A/V sync, and anti-collapse defenses; §10a.5 designs four-modality pretraining curricula; §10a.6 supplies three hand-worked numerical examples, a failure-boundary ledger, and practice bridges.

---

<a name="sec-10a-1"></a>

## 10a.1 Speech & Omni LM Scaling Laws and the Data Bottleneck

In text language modeling, scaling parameters and tokens reliably unlocks emergent reasoning along smooth power laws. When researchers bypass text and train pure **textless speech language models** from scratch over discrete acoustic tokens, compute efficiency hits a dramatic wall.

<a name="sec-10a-1-1"></a>

### 10a.1.1 Why Textless Speech LMs Scale 100–1,000× Slower

Cuervo & Marxer (`arXiv:2404.00685`) conducted systematic compute-optimal scaling studies for textless speech LMs. Their empirical law reveals that reaching fixed semantic perplexity and syntactic discrimination from pure speech demands **100 to 1,000 times more compute** than training an equivalent text LLM.

This two-to-three-order-of-magnitude gap stems not from model depth, but from **severe semantic information dilution**. One second of spoken English carries roughly `3.5` text subwords (`~25–35` bits of linguistic entropy), yet `25–50 Hz` neural acoustic tokenization expands that same second into `25–400` discrete codebook tokens.

Most of those bits describe speaker timbre, room reverberation, micro-pauses, and pitch contours rather than syntax or world logic. We formalize the speech power-law loss and effective semantic bit efficiency as:

$$
L_{\mathrm{speech}}(N, D) = E + A N^{-\alpha} + B D^{-\beta}, \qquad
\eta_{\mathrm{sem}} = \frac{H_{\mathrm{text}}}{f_r \cdot Q_{\mathrm{eff}} \cdot \log_2 V}
\tag{10a-1}
$$

Here $N$ denotes non-embedding parameters, $D$ denotes active acoustic tokens, $E$ is the irreducible acoustic entropy floor, $H_{\mathrm{text}}$ is the linguistic entropy rate (bit/s), $f_r$ is codec frame rate (Hz), $Q_{\mathrm{eff}}$ is the effective number of predicted codebook streams, and $V$ is per-codebook vocabulary size.

When $f_r \cdot Q_{\mathrm{eff}}$ stays high without semantic compression, semantic efficiency $\eta_{\mathrm{sem}}$ routinely drops below `0.03`. The network burns nearly its entire gradient budget tracking local acoustic continuity before it can model long-range reasoning, flattening semantic scaling curves sharply.

<a name="sec-10a-1-2"></a>

### 10a.1.2 Text-LLM Warm-Starting, Interleaving & Active Alignment

Industry practice resolves Eq. `(10a-1)` by abandoning pure-audio cold starts altogether. Modern omni models initialize from **pretrained text LLMs**, compress audio rates toward subword density, and align modalities via interleaving or distillation. Five milestones progressively lowered the speech data barrier:

- **TWIST (Hassid et al., `arXiv:2305.13009`)**: Demonstrated that initializing speech LMs directly from pretrained text LLM checkpoints consistently outperforms cold-start speech training across every compute budget, with widening gains at larger scales.
- **AudioPaLM (Rubenstein et al., `arXiv:2306.12925`)**: Unified text subwords and discrete speech tokens inside one autoregressive backbone, transferring multilingual text priors directly into zero-shot speech translation and voice preservation.
- **Spirit LM (Nguyen et al., `arXiv:2402.05755`)**: Constructed word-level forced-aligned speech-text interleaved streams over a single vocabulary, bridging spoken and written reasoning inside a shared representation space.
- **SpeLangy (Udandarao et al., `arXiv:2510.20860`)**: Ablated raw web-audio filtering, synthetic augmentation, and speech-text interleaving systematically, enabling a `3.8B` SpeechLM to outperform models `3×` larger by **`+10.2` percentage points** on Spoken QA.
- **SALAD (Cuervo et al., `arXiv:2510.13632`)**: Combined active sample selection with cross-modal teacher distillation, cutting required speech training data by **over `10×`** while suppressing catastrophic text forgetting.

To formalize this data-efficiency jump, let $\mathcal{B}_{\mathrm{active}}$ denote an actively selected batch of high-uncertainty audio-text pairs, $p_{\mathrm{LLM}}(\cdot \mid x_t)$ the frozen text backbone's distribution over transcript $x_t$, and $p_\theta(\cdot \mid x_a)$ the audio-conditioned student distribution:

$$
\mathcal{L}_{\mathrm{SALAD}}(\theta)
= \mathbb{E}_{(x_a, x_t, y) \sim \mathcal{B}_{\mathrm{active}}}\!\left[
D_{\mathrm{KL}}\!\left(p_{\mathrm{LLM}}(\cdot \mid x_t)\,\Big\|\,p_\theta(\cdot \mid x_a)\right)
+ \lambda_{\mathrm{ce}}\,\mathcal{L}_{\mathrm{CE}}(\theta; x_a, y)
\right]
\tag{10a-2}
$$

The intuition behind Eq. `(10a-2)` is straightforward. Standard one-hot cross-entropy $\mathcal{L}_{\mathrm{CE}}$ provides sparse label supervision per utterance, whereas forward KL distillation transfers the full vocabulary probability geometry distilled from trillions of text tokens straight into the audio projector.

Together, Eqs. `(10a-1)` and `(10a-2)` establish the twin engine of modern speech pretraining: **compress front-end audio rates to `6.25–12.5 Hz` while anchoring semantics to a pretrained text backbone**.

---

<a name="sec-10a-2"></a>

## 10a.2 Flagship Open Corpora Landscape & Four-Layer Data Licensing

As backbone architectures converge, two data factors dominate real-world deployment: corpus breadth and commercial legal clarity. This section synthesizes flagship corpora by engineering role; the full 88-corpus single-entity registry resides in Layer-2 Handbook [HB-06 §1A](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md).

<a name="sec-10a-2-1"></a>

### 10a.2.1 Speech Pretraining, Translation & Full-Duplex Dialogue Corpora

Open speech corpora span weakly supervised million-hour web harvests through dual-channel natural conversations. The table below contrasts thirteen flagship speech and dialogue corpora by verified scale, acoustic profile, and commercial licensing boundaries:

| Corpus & Verified Source | Scale, Languages & Sample Rate | Acoustic Profile & Engineering Role | Exact License & Commercial Boundary |
|---|---|---|---|
| **YODAS v3** (`2609.29448`) | **`1.1M+` h**; `147` langs; **`48 kHz` stereo** | CC web multilingual audio for full-band SSL & codecs | **CC-BY-3.0** (commercial OK w/ attribution; verify takedowns) |
| **Granary** (`2505.13404`) | **`~1.0M` h** (`650k+` refined); `25` EU langs; `16 kHz` | Pseudo-labeled multilingual ASR/AST powering Canary-v2/Parakeet-v3 | **CC-BY-4.0** (inherits YODAS/MOSEL terms; commercial OK) |
| **The People's Speech** (`2111.09344`) | **`30k+` h**; EN multi-domain; `16 kHz` | Aligned public hearings, podcasts, and archive.org ASR | **CC-BY-4.0 & CC-BY-SA-4.0** (NOT CC0; isolate SA subset) |
| **LibriHeavy** (`2309.08105`) | **`50k` h**; EN audiobooks; `16 kHz` | Preserves **casing, punctuation, and preceding context** | **CC-BY-4.0** (commercial clean; read-speech register) |
| **Mozilla Common Voice** (`1912.06670`) | **`41.8k` total h** (v25.0); **`290→300+` langs**; `48 kHz` | Crowdsourced read ASR, LID, and accent fairness | **CC0-1.0 Public Domain** (fully permissive commercial) |
| **CoVoST 2** (`2007.10310`) | **`~2,880` h**; `22` langs (`21→EN` / `EN→15`); `48 kHz` | Massively multilingual speech-to-text translation (AST) | Translations **CC-BY-4.0** + audio **CC0** (commercial OK) |
| **Emilia (Original 101k)** (`2407.05361`) | **`101.7k` h**; `6` langs; `24 kHz` | `Emilia-Pipe`-cleaned spontaneous podcasts for zero-shot TTS | **CC-BY-NC-4.0** (top-frequency commercial NC taint source) |
| **Emilia-YODAS** (`2501.15907`) | **`114k+` h** (Emilia-Large split); `6` langs; `24 kHz` | `Emilia-Pipe`-cleaned YODAS2 CC conversational speech | **CC-BY-4.0** (**commercial OK only if isolated from Emilia**) |
| **Emilia2** (`2611.13614`) | **`229k` h**; multilingual long audio (`>50%` **`>5 min`**); `24 kHz` | Long-form podcasts & multi-speaker dialogues w/ `4.77M` prompts | Code **Apache-2.0**; **dataset CC-BY-NC-4.0** |
| **WenetSpeech / 4TTS** (`2110.03370` / `2406.05763`) | `22.4k` h (ASR) / `12.8k` h (tiered TTS); ZH | 10-domain Mandarin ASR & quality-tiered TTS | **CC-BY-NC-4.0** (strictly non-commercial) |
| **DuplexChat** (`2607.04941`) | **`415k` h** (`282k` EN + `132k` JA) | Speaker-separated dual-track podcasts for full-duplex pretraining | **CC-BY-4.0** (commercial OK; `200×` Fisher scale) |
| **Seamless Interaction** (`2506.22554`) | **`4,000+` h** (`4,000+` participants); EN | Studio face-to-face HD AV dyadic dialogue w/ gaze & turn tags | **Meta Research License** (non-commercial, gated) |
| **UltraVoice / VoiceAssistant-400K** (`2510.22588` / `2408.16725`) | `830+` h style chat (EN/ZH) / `400k` synth QA (EN) | Style-controlled spoken dialogue & voice-assistant SFT | **MIT** (UltraVoice) / **Apache-2.0** (VoiceAssistant) |

Two operational traps deserve explicit safeguards. First, **`Emilia-YODAS` shares the same Hugging Face repository as original `Emilia`** (`amphion/Emilia-Dataset`). Commercial pipelines must restrict loading strictly to the `Emilia-YODAS/` path filter as shown in `HB-03 §4.1`, because pulling the entire repository silently introduces non-commercial taint.

Second, **`The People's Speech` is not CC0 public domain**. It mixes `CC-BY-4.0` and `CC-BY-SA-4.0` ShareAlike partitions; proprietary training manifests must strip ShareAlike clips to avoid reciprocal redistribution obligations.

<a name="sec-10a-2-2"></a>

### 10a.2.2 General Audio, Paralinguistics, Clinical & Bioacoustic Corpora

True omni models must go beyond speech transcription to understand environmental acoustics, non-verbal vocalizations, atypical clinical speech, and bioacoustic soundscapes. These four domains carry distinct annotation and legal pitfalls:

| Domain & Corpus | Verified Source & Scale | Core Task & Technical Role | License & Degradation Traps |
|---|---|---|---|
| **AudioSet** (Gemmeke et al., 2017) | ICASSP 2017; `~2.08M` 10 s clips (`632` classes) | Weakly labeled general audio events & SSL base | Metadata CC-BY-4.0; **`15%–25%+` YouTube link rot** |
| **WavCaps** (`2303.17395`) | `~403k` audio-caption pairs (`~7,568` h) | LLM-rewritten fluent audio captions from noisy tags | **Contains NC BBC SFX**; strip BBC/NC splits commercially |
| **AudioSetCaps** (`2411.18953`) | `1.9M` AudioSet (`~6.0M` w/ VGGSound & YT-8M) | CLAP-filtered fine-grained captions cutting hallucination | Distinguish `1.9M` vs. `6.0M` scope; YouTube link decay |
| **AudioSkills-XL** (`2507.08128`) | `~10M` skill-targeted QA pairs (Audio Flamingo 3) | Temporal, counting, attribution, and music-theory QA | **NVIDIA OneWay Noncommercial** (text QA only) |
| **NonSpeech7k** (DOI `10.1049/sil2.12233`) | Rashid et al. 2023; `7,014` clips (`~6.7` h, `32 kHz`) | `7` real human non-speech classes (cough, laugh, cry, etc.) | **CC-BY-4.0** (Zenodo self-hosted; no arXiv ID) |
| **SynParaSpeech** (`2509.14946`) | ICASSP 2026; `118.75` h (EN/ZH, ms timestamps) | Automated synthesis of sighs, laughter, pauses, gasps | Open research terms; keep strictly separate from `NonSpeech7k` |
| **SAP** (`2507.22047`) | UIUC 2025; `415` h, `524` speakers, **`5` etiologies** | Dysarthric ASR (Parkinson's, ALS, CP, Stroke, Down) | **Strict ethics DUA**; no redistribution or biometric misuse |
| **BirdSet** (`2403.10380`) | `6,800+` h train + `400+` h eval (`~10k` taxa) | Focal-to-soundscape covariate shift in bioacoustics | Data **CC-BY-NC-4.0** (CC-ND removed); code BSD-3 |

Notice the strict separation between **`NonSpeech7k`** and **`SynParaSpeech`**. `NonSpeech7k` is a 2023 *IET Signal Processing* human vocalization corpus (DOI `10.1049/sil2.12233`), whereas `SynParaSpeech` (`arXiv:2509.14946`) is a millisecond-aligned synthetic paralinguistic dialogue corpus. Tracking them as separate entities prevents citation and licensing errors.

<a name="sec-10a-2-3"></a>

### 10a.2.3 Four-Layer Data Licensing & Voice-Consent Provenance Gates

The most frequent commercial compliance failure in open audio occurs when a repository ships under Apache-2.0 or MIT code while inheriting non-commercial or copyleft restrictions from upstream audio or teacher weights. Following the **Four-Layer Licensing Framework** in Chapter 13 §13.5 and `HB-06 §3`, every shard must compile four provenance fields into a hard CI gate before tokenization:

1. **Layer 1 (Pipeline & Training Code)**: Tools such as `Emilia-Pipe` (MIT), `ms-swift` (Apache-2.0), and `Lhotse` (Apache-2.0). Permissive tooling never grants commercial rights over output data.
2. **Layer 2 (Teacher Pseudo-Labeler & Preprocessor Weights)**: Verify whether diarization, separation, or ASR teachers restrict commercial training on pseudo-labels. **`Streaming Sortformer v2`** (`arXiv:2507.18446`) is **CC-BY-4.0** (`v2.1` uses the NVIDIA Open Model License) and `pyannote/speaker-diarization-3.1` is **MIT** (`community-1` is CC-BY-4.0)—both commercially clean, unlike non-commercial offline `Sortformer v1`.
3. **Layer 3 (Raw Audio & Annotation Splits)**: The dominant taint vector. Original `Emilia` (CC-BY-NC-4.0) taints `F5-TTS` and `X-Codec 2.0` (`L05`); Meta `EARS` (`arXiv:2406.06185`, CC-BY-NC-4.0) triggered NC restrictions on `Voxtral-4B-TTS-2603`; BBC Sound Effects inside `WavCaps` and WHAM! noise inside `LibriMix` introduce transitive NC taint (`L17`).
4. **Layer 4 (Voice Rights, Speaker Consent & Takedown Provenance)**: Human voice constitutes protected biometric and likeness data. Commercial zero-shot cloning and avatar datasets must log auditable consent provenance (CC0, commercial CC-BY attribution manifests, or signed AI-synthesis talent contracts) alongside hashed speaker indices supporting right-to-erasure takedowns.

> **Commercial Ingestion CI Gate**: Any corpus shard missing explicit `code`, `teacher_weights`, `raw_audio_split`, or `consent_proof` metadata—or matching `NC`, `ND`, `GPL-3.0`, `AGPL-3.0`, or `LDC-Academic`—must fail shard packaging automatically (see runnable Python gate in [HB-07 Workshop 2 §3.1](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)).

---

<a name="sec-10a-3"></a>

## 10a.3 End-to-End Wild Audio Curation Funnel & Streaming Packing

Studio read-speech corpora can no longer support generalization across wild podcasts, noisy vehicles, or overlapping interruptions. Modern speech foundation models rely equally on **automated wild-audio curation funnels** and **zero-waste streaming data loaders**.

<a name="sec-10a-3-1"></a>

### 10a.3.1 Six-Stage Wild-Audio Curation Architecture

Raw web podcasts, interviews, and videos mix background music, multi-speaker crosstalk, street noise, corrupted headers, and transcription hallucination loops. Open-sourced in Amphion, **Emilia-Pipe** (`arXiv:2407.05361`) and its long-form successor **Emilia2** (`arXiv:2611.13614`) established the canonical six-stage industrial funnel:

1. **Format & Loudness Standardization (`S1`)**: Decode heterogeneous lossy containers to **`24 kHz` mono WAV** (or **`48 kHz` stereo** for spatial pretraining such as `YODAS v3`), normalize loudness (`-23 LUFS`), and reject corrupted, truncated, or clipped (`>= 0.1%` clipping) files.
2. **Vocal–Music Source Separation (`S2`)**: Strip background music (BGM) and intro jingles via strong vocal separators such as **BS-RoFormer** (Lu et al., `arXiv:2309.02612`) or UVR models. This stage rescues high-value expressive podcasts with minimal duration loss.
3. **Speaker Diarization & Crosstalk Filtering (`S3`)**: Segment multi-speaker audio into clean single-speaker clips using commercially permissive **`Streaming Sortformer v2`** (Medennikov et al., `arXiv:2507.18446`, CC-BY-4.0) or **`pyannote.audio`** (Bredin et al., `arXiv:1911.01255`, v3.1 MIT), discarding heavy overlaps; full-duplex pipelines (`DuplexChat`) separate isolated stereo tracks and verify low crosstalk.
4. **Fine-Grained VAD Segmentation (`S4`)**: Slice long streams along natural pauses into **`3–30 s`** training segments (or `1–5 min` chunks for long-form podcasts), stripping long silences and ultra-short fragments to stabilize batch lengths.
5. **Reference-Free Acoustic Quality Gates (`S5`)**: Score perceptual clarity using **DNSMOS** (Reddy et al., `arXiv:2010.15258`; P.835 `arXiv:2110.01763`) and **UTMOS** (Saeki et al., `arXiv:2204.02152`) paired with SNR thresholds, typically cutting pretraining at **`DNSMOS OVRL >= 3.0`** and **`SNR >= 10–15 dB`**.
6. **Multi-ASR Verification & Hallucination Rejection (`S6`)**: Run batched multilingual transcription and word alignment with **WhisperX** (Bain et al., `arXiv:2303.00747`); commercial pipelines often cross-check Whisper against a second CTC/TDT engine to reject silence repetition loops and abnormal character-rate outliers.

To budget clean output hours across a million-hour crawl $H_0$, let $\mathcal{S}_k \subseteq \mathcal{S}_{k-1}$ denote clips surviving stage $k \in \{1,\dots,6\}$ with conditional duration survival ratio $r_k$, and let $c_i \in \{0, 1\}$ mark truly usable clean clips. Final clean hours $H_{\mathrm{clean}}$ and residual contamination $\mathrm{Contam}_6$ follow:

$$
H_{\mathrm{clean}} = H_0 \prod_{k=1}^{6} r_k, \qquad
\mathrm{Contam}_6 = 1 - \frac{1}{|\mathcal{S}_6|}\sum_{i \in \mathcal{S}_6} c_i
\tag{10a-3}
$$

Equation `(10a-3)` highlights multiplicative attrition: retaining `85%` at each stage yields $0.85^6 \approx 37.7\%$ overall. Production funnels therefore run cheap acoustic quality gates (`S5` DNSMOS) ahead of GPU-heavy multi-ASR verification (`S6` ASR/WER), matching Figures 55 and 122. Because $\prod_{k=1}^{6} r_k$ is commutative, the companion kernel [`data_curriculum_mixer.py`](../codes/chapters/ch11/core/data_curriculum_mixer.py) evaluates the identical joint retention in ASR→DNSMOS order to isolate the `E11-05` threshold sweep.

<a name="sec-10a-3-2"></a>

### 10a.3.2 Noisy Perceptual Proxies & the Yield–Purity Pareto Elbow

By Evaluation Red Line #2, **DNSMOS and UTMOS are noisy perceptual proxies** rather than exact human oracles. Let clip $i$ have latent true quality $q_i$ and observed proxy score $\hat{q}_i = q_i + \epsilon_i$, where $\epsilon_i \sim \mathcal{N}(0, \sigma_q^2)$ with typical proxy noise $\sigma_q \approx 0.18$.

Under gate threshold $\tau$, pass probability follows the standard normal CDF $\Phi(\cdot)$. Given clean prior fraction $\pi_c$ entering the `S5` acoustic quality gate, posterior precision $\mathrm{Prec}(\tau)$ obeys:

$$
\begin{aligned}
P(\hat{q}_i \ge \tau \mid q_i) &= \Phi\!\left(\frac{q_i - \tau}{\sigma_q}\right), \quad
\mu_y(\tau) \triangleq \mathbb{E}\!\left[\Phi\!\left((q - \tau)/\sigma_q\right) \mid c = y\right],\ y \in \{0, 1\}, \\
\mathrm{Prec}(\tau) &= \frac{\pi_c\,\mu_1(\tau)}{\pi_c\,\mu_1(\tau) + (1 - \pi_c)\,\mu_0(\tau)}
\end{aligned}
\tag{10a-4}
$$

Equation `(10a-4)` explains why raising DNSMOS blindly past `3.8` backfires. As $\tau$ moves into the upper tail, precision approaches `100%`, yet absolute retention collapses exponentially and systematically discards expressive, breathy, laughing, or low-pitched speakers.

The figure below summarizes zero-GPU experiments `E11-04` and `E11-05` across `4,000` heterogeneous wild clips (`15.22 h` raw, proxy noise $\sigma_q = 0.18$), showing stage-by-stage survival alongside the DNSMOS threshold sweep:

![Figure 55 Six-stage Emilia-Pipe wild-audio curation yield, precision progression, and DNSMOS threshold trade-off curves](../figures_en/fig55_ch11_emilia_data_funnel.png)

Two elbows stand out in **Figure 55**. On the left, `S2` source separation retains `92.47%` of raw hours while jumping mean SNR from `13.10 dB` to `16.26 dB`; across all six stages, residual contamination drops from `49.20%` to `1.43%` while retaining `36.24%` duration (full table in Chapter 11 `E11-04`).

On the right, moving the threshold from `2.5` to `3.0` trades just `3.52` percentage points of duration to lift precision from `93.89%` to `98.57%`. Tightening to `3.5` or `4.0` slashes retention to `21.65%` and `4.15%`, confirming **`DNSMOS >= 3.0`** as the pretraining knee while reserving `3.5+` strictly for boutique TTS fine-tuning.

<a name="sec-10a-3-3"></a>

### 10a.3.3 Sharded Streaming I/O, Dynamic Bucketing & Leak-Free Packing

Curated million-hour corpora occupy tens to hundreds of terabytes. Legacy random POSIX reads and fixed-size batch padding immediately trigger filesystem inode exhaustion and quadratic $O(L_{\max}^2)$ self-attention waste over heavy-tailed clip lengths.

Production audio loaders eliminate both bottlenecks across three coordinated layers (runnable scripts in `HB-03 §4.2`; exact FLOP derivation in Chapter 11 §11.2.3 Eq. `(11-8)` and `E11-07`):

- **Sequential Sharded Streaming (`WebDataset` / `Lhotse` Shar)**: **Lhotse** (Żelasko et al., `arXiv:2110.12561`) packs thousands of cuts and JSONL manifests into linear `.tar` shards streamed sequentially from NVMe or object storage, removing random seek overhead.
- **Duration-Aware Dynamic Bucketing (`DynamicCutSampler`)**: Groups cuts into duration-quantile buckets packed up to a fixed `max_duration` budget (`180–300 s/GPU`) with stateful resumable checkpoints for preemptible clusters. In `E11-07`, 8-bucket dynamic sampling cuts padding waste from `68.49%` to `20.21%` (`3.87×` attention speedup).
- **Block-Diagonal Leak-Free Packing (`FlashAttention varlen`)**: Concatenates variable-length audio-text turns back-to-back into `8k–32k` windows using `cu_seqlens` boundaries and per-segment RoPE resets, driving padding down to `0.90%` (`6.53×` attention speedup) with exact `0.0` cross-sample leakage.

---

<a name="sec-10a-4"></a>

## 10a.4 Acoustic Deduplication, Contamination Defense, A/V Sync & Synthetic Collapse

Text LLM pretraining treats MinHash deduplication and decontamination as mandatory hygiene. Audio pipelines long overlooked four destructive failure modes: **re-encoded acoustic near-duplicates**, **speaker-level train/test leakage**, **desynchronized web video**, and **prosodic model collapse under recursive TTS synthesis**.

<a name="sec-10a-4-1"></a>

### 10a.4.1 Large-Scale Acoustic MinHash LSH & Speaker-Disjoint Decontamination

Cross-posted podcasts, audiobook mirrors, and re-dubbed clips frequently undergo MP3/AAC/Opus transcoding, slight tempo shifts, or edge trimming, defeating waveform MD5 hashes and exact transcript matching completely. Reliable deduplication must operate in a **codec-invariant acoustic representation**.

Production pipelines run two complementary fingerprinting tracks. First, low-dimensional spectral peak hashes (Chromaprint / constellation hashing) catch exact and mildly transcoded reposts. Second, discrete SSL or codec Layer-1 semantic tokens (`12.5–25 Hz`) are converted into overlapping $n$-gram shingles (typically $n = 4$) and indexed via **MinHash Locality-Sensitive Hashing (LSH)**.

For two clips whose acoustic shingle sets share Jaccard similarity $s \in [0, 1]$, partitioning a $K = b \cdot r$ signature into $b$ bands of $r$ rows yields exact collision probability and S-curve inflection threshold $s^*$:

$$
P_{\mathrm{hit}}(s; b, r) = 1 - \left(1 - s^r\right)^b, \qquad
s^* \approx \left(\frac{1}{b}\right)^{1/r}
\tag{10a-5}
$$

Equation `(10a-5)` lets engineers sculpt precision and recall cleanly. In [HB-07 Workshop 2 §3.1](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md), choosing `128` hashes split into $b = 16$ bands of $r = 8$ rows places the threshold at $s^* \approx 16^{-1/8} \approx 0.7071$.

Evaluating Eq. `(10a-5)` confirms sharp selectivity: near-duplicate reposts at $s = 0.85$ collide with **`99.38%`** probability, whereas unrelated utterances at $s = 0.30$ collide at just **`0.105%`** (roughly one in a thousand), eliminating redundant memorization without discarding healthy diversity.

Benchmark contamination defense requires two coupled barriers:

1. **Clip-Level Evaluation Fingerprint Blocking**: Pre-index `LibriSpeech`, `VoxPopuli`, `GigaSpeech test`, `Seed-TTS-Eval`, `MMAU`, `VoiceBench`, and `AudioSet` evaluation sets into a read-only `eval_bands` LSH table, dropping any crawled clip that collides.
2. **Speaker-Disjoint Train/Test Splitting**: For zero-shot TTS, speaker verification, and clinical speech, sharing a speaker identity across train and test inflates scores even on disjoint transcripts. Ingestion pipelines must cluster speaker embeddings (WavLM / ECAPA-TDNN) and assign connected components strictly to one split.

<a name="sec-10a-4-2"></a>

### 10a.4.2 Audio-Visual Spatio-Temporal Sync Filtering & Re-Captioning

Raw web videos entering four-modality pretraining routinely suffer half-second lip-sync drift, unrelated off-screen narration or music overlays, and hard editorial cuts that break temporal causality.

Industrial A/V pipelines first segment continuous videos at shot boundaries (e.g., PySceneDetect) so single training sequences never bridge unrelated scenes. Dedicated synchronization scorers—classical **SyncNet** (Chung & Zisserman, ACCV 2016) for talking faces and **Synchformer** (Iashin et al., `arXiv:2401.16423`) for sparse general A/V cues—then sweep candidate lag $\Delta\tau \in [-\tau_{\max}, \tau_{\max}]$ to find optimal offset $\Delta\hat{\tau}$ and confidence margin:

$$
\begin{aligned}
S(\Delta\tau) &= \frac{1}{T}\sum_{t=1}^{T} \frac{\langle \mathbf{v}_t, \mathbf{a}_{t+\Delta\tau}\rangle}{\|\mathbf{v}_t\|_2\,\|\mathbf{a}_{t+\Delta\tau}\|_2}, \\
\Delta\hat{\tau} &= \arg\max_{\Delta\tau \in [-\tau_{\max}, \tau_{\max}]} S(\Delta\tau), \qquad
\mathrm{SyncMargin} = S(\Delta\hat{\tau}) - \operatorname{median}_{\tau} S(\tau)
\end{aligned}
\tag{10a-6}
$$

Equation `(10a-6)` performs two simultaneous gates. First, following the book's unified **ITU-R BT.1359** broadcast sync convention ($\Delta t = t_{\mathrm{audio}} - t_{\mathrm{video}} \in [-45, +125]\ \mathrm{ms}$, Chapters 4 §4.3.2 & 8 §8.3.1), pipelines retain only clips inside the window or cleanly shifted into alignment.

Second, a flat correlation curve (low $\mathrm{SyncMargin}$) flags off-screen voiceovers or background music, routing those clips to audio-only understanding shards rather than tightly coupled A/V generation sets.

For general audio events, pipelines must also counter **`AudioSet` link rot (`15%–25%+` unavailable by 2026)** and weak ontology tags. Modern recipes re-caption surviving audio using strong multimodal captioners paired with CLAP consistency checks—exemplified by `AudioSetCaps` (`arXiv:2411.18953`) and `Qwen3-Omni-Captioner`—while blocking visual-to-audio hallucinations where visible objects cause fabricated sound labels.

<a name="sec-10a-4-3"></a>

### 10a.4.3 Synthetic Speech Model Collapse & Prosody Homogenization

Because organic archives lack massive multi-turn voice-assistant dialogues or interruption recoveries, modern pipelines rely heavily on TTS-generated speech (`VoiceAssistant-400K`, Moshi's `20k+ h` synthetic chats, `GLM-4-Voice` token synthesis). Yet **model collapse under recursive synthetic data** (Shumailov et al., *Nature* 2024, DOI `10.1038/s41586-024-07566-y`) strikes speech with exceptional severity.

Spoken prosody lives in the distribution's long tails: $f_0$ excursions, local tempo variation, breathy pauses, and non-verbal laughter. Generating training speech from low-temperature, Top-$p$, or CFG-truncated TTS applies a per-generation variance contraction $\gamma_{\mathrm{dec}} \in (0, 1)$ compounded by finite-sample shrinkage $(1 - 1/n_{\mathrm{eff}})$.

Let authentic human prosodic variance be $\sigma_0^2$. If each generation mixes a fraction $\rho_{\mathrm{real}} \in [0, 1]$ of **real human anchor speech** with $1 - \rho_{\mathrm{real}}$ recursive synthetic speech, expected variance at generation $g$ and its asymptotic fixed point obey:

$$
\begin{aligned}
\mathbb{E}\!\left[\sigma_g^2\right] &= \rho_{\mathrm{real}}\,\sigma_0^2 + (1 - \rho_{\mathrm{real}})\,\gamma_{\mathrm{dec}}\!\left(1 - \frac{1}{n_{\mathrm{eff}}}\right)\mathbb{E}\!\left[\sigma_{g-1}^2\right], \\
\sigma_\infty^2 &= \frac{\rho_{\mathrm{real}}}{1 - (1 - \rho_{\mathrm{real}})\,\gamma_{\mathrm{dec}}\!\left(1 - 1/n_{\mathrm{eff}}\right)}\,\sigma_0^2
\end{aligned}
\tag{10a-7}
$$

Equation `(10a-7)` establishes two sharp engineering laws:

- **Closed-loop synthetic collapse ($\rho_{\mathrm{real}} = 0$)**: Letting $\alpha = \gamma_{\mathrm{dec}}(1 - 1/n_{\mathrm{eff}}) < 1$, variance decays exponentially as $\alpha^g \sigma_0^2 \to 0$. Even a mild `15%` contraction per round ($\alpha = 0.85$) leaves only `19.7%` of natural prosodic variance after `10` generations, flattening speech into monotonous broadcaster cadence.
- **Real-human anchor floor ($\rho_{\mathrm{real}} > 0$)**: Reserving a mandatory anchor share of spontaneous human recordings (**$\rho_{\mathrm{real}} \ge 0.25\text{–}0.35$**) plus enforcing speaker diversity and sampling-temperature floors guarantees a strictly positive steady-state variance $\sigma_\infty^2$, combining synthetic coverage with authentic expressivity.

---

<a name="sec-10a-5"></a>

## 10a.5 Four-Modality Omni Pretraining & Anti-Forgetting Curricula

Once corpora pass curation, deduplication, and licensing gates, the decisive design problem shifts to **curriculum design and cross-modal gradient orchestration**: integrating text, image, audio, and video streams whose token rates differ by two orders of magnitude without erasing core language reasoning.

<a name="sec-10a-5-1"></a>

### 10a.5.1 Five-Stage Progressive Curriculum & Flagship Omni Blueprints

Modern omni foundation models abandoned single-stage encoder grafting in favor of a disciplined **five-stage progressive curriculum** following three rules: gradual unfreezing, comprehension before generation, and likelihood before alignment. **Figure 122** maps parameter freezing boundaries, loss masks, and anti-forgetting lines across all five stages:

![Figure 122 Global architecture of the five-stage multimodal training curriculum and anti-forgetting defenses](../figures_en/fig122_concept_five_stage_training.png)

Reading **Figure 122** from left to right highlights the clean architectural handoff between pretraining (Stages 1–3, this chapter) and post-training alignment (Stages 4–5, [Chapter 11](11_sft-preference-and-audio-rl.md)):

1. **Stage 1 (Encoder–Projector Alignment Warmup)**: Freeze the text LLM backbone completely and train only audio encoders, vision encoders, and cross-modal projectors on ASR, audio captions, and image-text pairs. Computing cross-entropy strictly on text tokens aligns acoustic geometry before unfreezing prevents gradient shock.
2. **Stage 2 (Four-Modality Interleaved Continual Pretraining)**: Unfreeze the backbone (or route via sparse MoE / MoLoRA adapters), combining unsupervised audio, synchronized A/V streams, interleaved speech-text, and **`45%–55%` pure text replay** while expanding context from `8k` toward `32k`, `256k`, or `1M+` tokens.
3. **Stage 3 (Talker & Acoustic Codec LM Pretraining)**: For native speech output, train a decoupled Talker or Depth Transformer to predict discrete acoustic codebooks from Thinker hidden states or Inner Monologue prefixes.
4. **Stages 4–5 (Multimodal/Duplex SFT & RL Alignment)**: Covered in Chapter 11—establishing spoken chat conventions and turn boundaries before aligning reasoning and prosody via DPO, GRPO/GSPO/Flow-GRPO, DiffRO, and Rubric Audio RLHF.

The table below compares verified pretraining recipes across eleven flagship open and closed omni models (architectural dissections live in Chapter 4; here we focus on data scale, interleaving, and forgetting defenses):

| Flagship System & Verified Source | Pretraining Scale & Stages 1–3 Curriculum | Interleaving & Anti-Forgetting Mechanism |
|---|---|---|
| **Moshi** (`2410.00037`) | Stage 1: `7M` h raw audio + **`50%` text replay**; Stage 2: diarization-simulated multistream | Time-aligned Inner Monologue prefix + `50%` text replay |
| **GLM-4-Voice** (`2412.02612`) | GLM-4-9B continual pretraining to **`1T` tokens** mixing speech & synthetic interleaved streams | Lightweight text-to-token synthesizer skips neural vocoding |
| **Gemini 1.5 / 2.5** (`2403.05530` / `2507.06261`) | Native four-modality sparse MoE spanning **`1M–2M` tokens** (`~11–19 h` audio) | Unified native audio I/O; `>99%` multi-hour audio NIAH |
| **VITA-1.5 / Ola** (`2501.01957` / `2502.04328`) | Progressive modality onboarding (text+image → video → speech) | Staged alignment suppresses early cross-modal gradient clash |
| **Phi-4-Multimodal** (`2503.01743`) | Strictly frozen `3.8B` text base; Stage 1 trains encoder & $\mathrm{LoRA}_A$ on **`~2M` h** 8-lang ASR | **MoLoRA** modality routing guarantees exact zero text drift |
| **Qwen2.5-Omni** (`2503.20215`) | Over **`1.2T` multimodal tokens** (`~300B` audio, `~100B` AV); align → interleave → `32k` | Thinker–Talker decoupling blocks acoustic residual interference |
| **Kimi-Audio** (`2504.18425`) | Over **`13M` h** speech, music, SFX; unimodal → audio-text map → interleaved streams | `12.5 Hz` discrete semantic tokens + continuous Whisper features |
| **Qwen3-Omni** (`2509.17765`) | Text-first + mixed four-modality pretraining; 16-codebook streaming Talker + MTP | `30B-A3B` sparse MoE partitions capacity (token counts undisclosed) |
| **Qwen3.5-Omni** (`2604.15804`) | `3:1` Gated DeltaNet hybrid attention MoE supporting **`256K`** long AV context | **ARIA** adaptive rate interleaving curbs skipped words & stalls |
| **Fun-Audio-Chat / MiMo-Audio** (`2512.20156` / `2512.23808`) | MiMo-Audio **`>100M` h** (Stage 2 **`~5T` tokens**, `2.6T` txt : `2.4T` aud); Fun-Audio-Chat `5 Hz` | Crossing `100M` h at `5–6.25 Hz` unlocks emergent audio few-shot ICL |
| **MiniCPM-o 4.5** (`2604.27393`) | `9B` edge full-duplex AV training (`SigLIP2` + `Whisper-medium` + `Qwen3-8B` + `CosyVoice2`) | `1 Hz` audiovisual time-division multiplexing (TDM) duplex clock |

<a name="sec-10a-5-2"></a>

### 10a.5.2 Four-Modality Token Budgeting, Loss Reweighting & ARIA Interleaving

Joint four-modality batches harbor a silent optimization hazard: **dense-video gradient domination**. Consider a 10-second conversational video clip: the transcript uses `~35` tokens, `12.5 Hz` audio uses `125` tokens, and `2 fps` video at `256` tokens/frame emits `5,120` visual tokens—**`97%`** of the entire sequence.

Under uniform token-averaged cross-entropy, nearly every gradient update chases static visual background patches while starving text logic and sparse audio cues. Modern omni pretraining applies **modality-balanced loss reweighting**: summing only over active batch modalities $\mathcal{M}_{\mathrm{act}}$ ($N_m = |\mathcal{I}_m| > 0$, guarding against $0^{-\gamma}$ for absent modalities), with priority weights $\omega_m$ and balancing exponent $\gamma \in [0, 1]$:

$$
\begin{aligned}
\mathcal{L}_{\mathrm{omni}}(\theta) &= \sum_{m \in \mathcal{M}_{\mathrm{act}}} \frac{\omega_m}{Z_{\mathrm{omni}}\, N_m^{\gamma}} \sum_{t \in \mathcal{I}_m}\bigl(-\ln \pi_\theta(x_t \mid x_{<t})\bigr), \\
\mathcal{M}_{\mathrm{act}} &= \{m \in \{\mathrm{txt}, \mathrm{img}, \mathrm{aud}, \mathrm{vid}\} : N_m > 0\}, \quad
Z_{\mathrm{omni}} = \sum_{m \in \mathcal{M}_{\mathrm{act}}} \omega_m\, N_m^{1 - \gamma}
\end{aligned}
\tag{10a-8}
$$

Two limits clarify Eq. `(10a-8)`: $\gamma = 0$ reverts to global token averaging dominated by long video; $\gamma = 1$ normalizes each active modality independently before applying $\omega_m$, guaranteeing fixed gradient share regardless of token-rate disparity. Production stacks typically pair $\gamma \in [0.5, 1.0]$ with spatial pooling down to `64–128` visual tokens/frame.

For streaming speech-text interleaving, **Qwen3.5-Omni** (`arXiv:2604.15804`) introduced **Adaptive Rate Interleaving Alignment (ARIA)**. Fixed interleaving ratios (such as rigid 1-text-to-4-audio scheduling) trigger skipped words or stalled prosody whenever speaking rates shift.

Given codec frame rate $f_r$ (Hz, as in Eq. `(10a-1)`), local chunk subword count $n_{\mathrm{txt}}(k) \triangleq \Delta w_k \ge 1$, and instantaneous speaking rate $r_{\mathrm{spk}}(k)$ (tokens/s), ARIA clamps the target interleaving ratio into $[\rho_{\min}, \rho_{\max}]$ before allocating chunk acoustic length $n_{\mathrm{aud}}(k)$:

$$
\begin{aligned}
\rho_{\mathrm{interleave}}(k) &= \operatorname{clip}\!\left(\frac{f_r}{r_{\mathrm{spk}}(k)},\, \rho_{\min},\, \rho_{\max}\right), \\
n_{\mathrm{aud}}(k) &= \left\lceil \rho_{\mathrm{interleave}}(k)\, n_{\mathrm{txt}}(k) \right\rceil, \qquad n_{\mathrm{txt}}(k) \triangleq \Delta w_k
\end{aligned}
\tag{10a-9}
$$

Equation `(10a-9)` aligns interleaving boundaries to natural pauses, fast coarticulation, and bilingual code-switching while clamping extreme silence ratios within $[\rho_{\min}, \rho_{\max}]$ to prevent streaming decoding timeouts.

<a name="sec-10a-5-3"></a>

### 10a.5.3 Text-Replay Pareto Knee, Mixing Temperature & Anti-Forgetting Bounds

During Stage 2 full-parameter continual pretraining, teams must lock two scheduling knobs: **domain mixing temperature $T_{\mathrm{mix}}$** and **pure text replay ratio $\rho_{\mathrm{txt}}$**.

As audio batches (fraction $1 - \rho_{\mathrm{txt}}$) push weights along cross-modal interference gradient $\bar{g}_{a\to t}$, pure text replay (restoring stiffness $\kappa_{\mathrm{rep}}$) and parameter-isolation regularization $\mu_{\mathrm{iso}}$ (MoLoRA freezing or sparse expert routing) bound text-loss drift:

$$
\Delta \mathcal{L}_{\mathrm{txt}}
\le \frac{1 - \rho_{\mathrm{txt}}}{\rho_{\mathrm{txt}}\,\kappa_{\mathrm{rep}} + \mu_{\mathrm{iso}}}\,\bar{g}_{a\to t}^{2}
+ \beta_{\mathrm{anchor}}\, D_{\mathrm{KL}}\!\left(\pi_\theta(\cdot \mid \mathbf{X}_t)\,\|\,\pi_0(\cdot \mid \mathbf{X}_t)\right)
\tag{10a-10}
$$

In Eq. `(10a-10)`, $\pi_\theta$ and $\pi_0$ denote the updated continual-pretraining policy and the initial frozen text backbone, $\mathbf{X}_t$ is a pure-text anchor batch, and $\beta_{\mathrm{anchor}} \ge 0$ weights the KL anchor term. This bound unifies all five anti-forgetting defenses: strict parameter isolation ($\mu_{\mathrm{iso}} \to \infty$, MoLoRA) pins text drift to zero, whereas full-parameter unfreezing ($\mu_{\mathrm{iso}} = 0$) demands sustained text replay $\rho_{\mathrm{txt}}$ or self-generated context distillation (**DiVA** `arXiv:2410.02678`, **DeSTA2.5-Audio** `arXiv:2507.02768`).

**Figure 54** plots five-domain temperature mixing on the left (using the same kernel as Chapter 11 `E11-01`) alongside `E11-02`'s text-replay forgetting ODE on the right, pinpointing both scheduling elbows:

![Figure 54 Temperature-scaled multi-domain mixing shares, rare-domain oversampling boosts, and text-replay voice-tax dynamics](../figures_en/fig54_ch11_multistage_curriculum_mix.png)

On the left of **Figure 54**, temperature scaling $p_d \propto N_d^{1/T_{\mathrm{mix}}}$ over the five-domain split `[50%, 25%, 15%, 8%, 2%]` lifts the `2.0%` rare-dialect pool **`3.5×`** to **`7.0%`** at $T_{\mathrm{mix}} = 2$ and **`5.1×`** to **`10.2%`** at $T_{\mathrm{mix}} = 3$, while warning that $T_{\mathrm{mix}} \ge 5$ risks over-cycling small pools. (For hand verification, Chapter 11 lab `E11-01` runs a separate four-domain toy lifting `1.031%` by `5.69×` to `5.869%` at $T_{\mathrm{mix}} = 2$.)

On the right, zero text replay ($\rho_{\mathrm{txt}} = 0$) causes a `43.65`-point text accuracy collapse, whereas **`0.45–0.55`** (harmonic-mean peak $\rho^* = 0.55$) marks the Pareto knee—matching Moshi (`50%`) and MiMo-Audio (`52%`) closely. Complete closed-form ODE derivations and SFT replay schedules continue in [Chapter 11 §11.1](11_sft-preference-and-audio-rl.md).

---

<a name="sec-10a-6"></a>

## 10a.6 Worked Numerical Examples, Failure-Boundary Ledger & Practice Bridge

<a name="sec-10a-6-1"></a>

### 10a.6.1 Three Zero-GPU Hand-Worked Numerical Examples

The three walkthroughs below verify acoustic deduplication, million-hour curation attrition, and four-modality/synthetic collapse budgets with a pocket calculator:

**Worked Example 1 (Acoustic MinHash LSH Tuning, Eq. `(10a-5)`)**: A team runs $K = 128$-hash MinHash over 4-gram semantic tokens for deduplication and `MMAU`/`VoiceBench` contamination blocking, comparing Setup A ($b = 16, r = 8$) vs. Setup B ($b = 32, r = 4$) at near-duplicate similarity $s = 0.80$ and unrelated speech $s = 0.30$.

- **Solution**: Evaluate $P_{\mathrm{hit}}(s; b, r) = 1 - (1 - s^r)^b$ from Eq. `(10a-5)`.
- Setup A ($s^* \approx 16^{-1/8} = 0.7071$): at $s = 0.80$, $0.80^8 = 0.16777$, giving $P_{\mathrm{hit}} = 1 - (1 - 0.16777)^{16} = \mathbf{94.70\%}$; at $s = 0.30$, $0.30^8 = 6.561\times 10^{-5}$, giving $P_{\mathrm{hit}} = \mathbf{0.105\%}$.
- Setup B ($s^* \approx 32^{-1/4} = 0.4204$): at $s = 0.80$, $P_{\mathrm{hit}} > 99.99\%$; yet at $s = 0.30$, $0.30^4 = 0.0081$ produces $P_{\mathrm{hit}} = 1 - (0.9919)^{32} = \mathbf{22.91\%}$ false drops. Use Setup A for corpus deduplication and pair with exact verification on small eval-leak tables.

**Worked Example 2 (Million-Hour Funnel Attrition & DNSMOS Proxy Noise, Eqs. `(10a-3)`–`(10a-4)`)**: A commercial crawl harvests $H_0 = 500{,}000\ \mathrm{h}$ with conditional stage pass rates $r_1 = 0.95,\ r_2 = 0.97,\ r_3 = 0.76,\ r_4 = 0.75,\ r_5 = 0.78,\ r_6 = 0.88$. Compute clean output hours and the false-rejection rate of an expressive clip ($q = 3.20, \sigma_q = 0.18$) at $\tau = 3.0$ vs. $\tau = 3.5$.

- **Solution**: Multiplying Eq. `(10a-3)` yields $0.95\times 0.97\times 0.76\times 0.75\times 0.78\times 0.88 = 0.360535$, so $H_{\mathrm{clean}} \approx \mathbf{180{,}268\ \mathrm{h}}$.
- By Eq. `(10a-4)`: at $\tau = 3.0$, $z = (3.20 - 3.0)/0.18 = +1.111$, so pass probability is $\Phi(1.111) = 86.67\%$ (`13.33%` false rejection). Raising the gate to $\tau = 3.5$ flips $z = -1.667$, crashing pass probability to $\Phi(-1.667) = \mathbf{4.78\%}$ (**`95.22%`** of valid expressive clips lost).

**Worked Example 3 (Four-Modality Gradient Rebalancing & Synthetic Prosody Floor, Eqs. `(10a-7)`–`(10a-8)`)**:

- **Problem**: (a) A 10 s AV clip has $N_{\mathrm{txt}} = 40$, $N_{\mathrm{aud}} = 125$, and $N_{\mathrm{vid}} = 2{,}560$ tokens ($\omega_m = 1$); compare combined text+audio gradient share at $\gamma = 0$ vs. $\gamma = 0.5$. (b) Under recursive synthetic TTS with $\gamma_{\mathrm{dec}}(1 - 1/n_{\mathrm{eff}}) = 0.82$, compare retained prosody variance at generation `8` ($\rho_{\mathrm{real}} = 0$) vs. the asymptotic steady state at $\rho_{\mathrm{real}} = 0.30$.
- **Solution**: (a) At $\gamma = 0$, total tokens are `2,725`, leaving text+audio with just $(40 + 125)/2725 = \mathbf{6.06\%}$ (`93.94%` video). At $\gamma = 0.5$, Eq. `(10a-8)` weights modalities by $\sqrt{N_m}$: $\sqrt{40} = 6.325$, $\sqrt{125} = 11.180$, $\sqrt{2560} = 50.596$ (sum `68.101`), lifting text+audio gradient share over `4.2×` to $(6.325 + 11.180)/68.101 = \mathbf{25.70\%}$.
- (b) By Eq. `(10a-7)`: with $\rho_{\mathrm{real}} = 0$, generation `8` retains only $0.82^8 = \mathbf{20.44\%}$ variance. Anchoring $\rho_{\mathrm{real}} = 0.30$ real human speech locks the steady-state floor at $\sigma_\infty^2 / \sigma_0^2 = 0.30 / (1 - 0.70 \times 0.82) = 0.30 / 0.426 = \mathbf{70.42\%}$.

<a name="sec-10a-6-2"></a>

### 10a.6.2 Falsifiable Failure-Boundary Ledger

| Failure Mode | Falsifiable Trigger Boundary | Production Consequence | Standard Engineering Mitigation |
|---|---|---|---|
| **Textless Cold-Start Compute Wall** | Training semantic speech LMs from scratch above `25 Hz` | `100–1,000×` compute tax; flat reasoning curves | Text-LLM warm start + `6.25–12.5 Hz` rate + interleaving |
| **Silent Mixed-Repo NC / SA Taint** | Loading full `Emilia-Dataset`, `People's Speech`, or `WavCaps` unfiltered | Commercial weights tainted by NC / SA / BBC SFX | Enforce 4-layer CI gate; isolate `Emilia-YODAS` & CC-BY splits |
| **Over-Aggressive DNSMOS Pruning** | Setting pretraining gate to $\mathrm{DNSMOS} \ge 3.5\text{–}4.0$ | Duration yield collapses to `4%–22%`; expressive voices lost | Hold pretraining at `3.0` elbow; raise to `3.5+` only in late SFT |
| **Acoustic Duplicates & Speaker Leaks** | Deduplicating only filenames/text without LSH or speaker clustering | Inflated eval scores; poor generalization to unseen voices | Deploy $b=16, r=8$ acoustic MinHash + speaker-disjoint splits |
| **Desynced A/V & Off-Screen Voiceovers** | Skipping shot cuts or ITU-R BT.1359 $[-45, +125]\ \mathrm{ms}$ gate | Models ignore A/V alignment or generate lip-sync drift | `PySceneDetect` + `Synchformer` sync-margin routing |
| **Recursive Synthetic Prosody Collapse** | Multi-generation TTS self-training with $\rho_{\mathrm{real}} < 0.10$ | Prosodic variance decays exponentially into robotic monotony | Enforce $\rho_{\mathrm{real}} \ge 0.25\text{–}0.35$ real human anchors & diversity floor |
| **Video Gradient Domination & Forgetting** | Four-modality $\gamma = 0$ loss or Stage 2 text replay $\rho_{\mathrm{txt}} < 0.10$ | `>15 pp` drop on math/code; underfit audio events | Modality-balanced $\gamma \in [0.5, 1.0]$, ARIA interleaving & `~50%` text replay |

<a name="sec-10a-6-3"></a>

### 10a.6.3 Practice Bridge & Handoff to Chapter 11

Every mathematical model in this chapter connects directly to deterministic zero-GPU code and runnable Layer-2 production workshops:

- **Zero-GPU Numerical Labs (`~0.19 s` on CPU)**: Pure-NumPy verification of Figures 54 and 55 lives in [Chapter 11 §11.6.3](11_sft-preference-and-audio-rl.md) under **`E11-01`** (four-domain temperature mixing), **`E11-02`** (text-replay forgetting ODE), **`E11-03`** (five anti-forgetting defenses), **`E11-04`–`E11-05`** (six-stage Emilia funnel and DNSMOS sweep), **`E11-06`** (multi-stream codebook masking), and **`E11-07`** (`Lhotse` dynamic bucketing and FlashAttention `varlen` packing).
- **End-to-End Bilingual Curation & LoRA Capstone**: Proceed to Layer-2 Handbook **[HB-07 Workshop 2 (500-Clip Curation, Acoustic MinHash, 4-Layer License Gate & `ms-swift` LoRA)](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)**; consult **[HB-06 §1A](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)** for all 88 single-row corpora and **[HB-03 §4](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md)** for `Emilia-Pipe`/`Lhotse` scripts.
- **Next Chapter Preview**: With clean, decontaminated, legally verified corpora and Stages 1–3 pretraining complete, [Chapter 11 (Multimodal SFT, Preference Optimization & Audio RL)](11_sft-preference-and-audio-rl.md) tackles SFT instruction adherence, DPO/SimPO/KTO, GRPO/DAPO/Dr. GRPO/GSPO/Flow-GRPO/DiffRO, and the 2026 Post-RLVR transition to Rubric Generative-RM Audio RLHF.

---

## Primary References and Further Reading

1. **Speech/Omni Scaling Laws & Sample-Efficient Alignment**: Cuervo, S. & Marxer, R. (2024), *Scaling Properties of Speech Language Models* ([arXiv:2404.00685](https://arxiv.org/abs/2404.00685)); Hassid, M. et al. (2023), *Textually Pretrained Speech Language Models (TWIST)* ([arXiv:2305.13009](https://arxiv.org/abs/2305.13009)); Rubenstein, P. K. et al. (2023), *AudioPaLM* ([arXiv:2306.12925](https://arxiv.org/abs/2306.12925)); Nguyen, T. A. et al. (2024), *Spirit LM* ([arXiv:2402.05755](https://arxiv.org/abs/2402.05755)); Udandarao, V. et al. (2025), *SpeLangy: Data-Centric Lessons To Improve Speech-Language Pretraining* ([arXiv:2510.20860](https://arxiv.org/abs/2510.20860)); Cuervo, S. et al. (2025), *SALAD: Closing the Gap Between Text and Speech Understanding in LLMs* ([arXiv:2510.13632](https://arxiv.org/abs/2510.13632)).
2. **Flagship Open Speech, Dialogue, General Audio & Specialized Corpora**: Gemmeke, J. F. et al. (2017), *Audio Set* (ICASSP 2017); Ardila, R. et al. (2019), *Common Voice* ([arXiv:1912.06670](https://arxiv.org/abs/1912.06670)); Wang, C., Wu, A. & Pino, J. (2020), *CoVoST 2* ([arXiv:2007.10310](https://arxiv.org/abs/2007.10310)); Zhang, B. et al. (2021), *WenetSpeech* ([arXiv:2110.03370](https://arxiv.org/abs/2110.03370)); Galvez, D. et al. (2021), *The People's Speech* ([arXiv:2111.09344](https://arxiv.org/abs/2111.09344)); Mei, X. et al. (2023), *WavCaps* ([arXiv:2303.17395](https://arxiv.org/abs/2303.17395)); Kang, W. et al. (2023), *Libriheavy* ([arXiv:2309.08105](https://arxiv.org/abs/2309.08105)); Rashid, M. M., Li, G. & Du, C. (2023), *NonSpeech7k*, *IET Signal Processing* 17(6):e12233 ([DOI:10.1049/sil2.12233](https://doi.org/10.1049/sil2.12233)); Rauch, L. et al. (2024), *BirdSet* ([arXiv:2403.10380](https://arxiv.org/abs/2403.10380)); Ma, L. et al. (2024), *WenetSpeech4TTS* ([arXiv:2406.05763](https://arxiv.org/abs/2406.05763)); Richter, J. et al. (2024), *EARS* ([arXiv:2406.06185](https://arxiv.org/abs/2406.06185)); He, H. et al. (2024/2025), *Emilia & Emilia-YODAS* ([arXiv:2407.05361](https://arxiv.org/abs/2407.05361), [arXiv:2501.15907](https://arxiv.org/abs/2501.15907)); Xie, Z. & Wu, C. (2024), *Mini-Omni & VoiceAssistant-400K* ([arXiv:2408.16725](https://arxiv.org/abs/2408.16725)); Bai, J. et al. (2024), *AudioSetCaps* ([arXiv:2411.18953](https://arxiv.org/abs/2411.18953)); Koluguri, N. R. et al. (2025), *Granary* ([arXiv:2505.13404](https://arxiv.org/abs/2505.13404)); Agrawal, V. et al. (2025), *Seamless Interaction* ([arXiv:2506.22554](https://arxiv.org/abs/2506.22554)); Zheng, X. et al. (2025), *Speech Accessibility Project (SAP)* ([arXiv:2507.22047](https://arxiv.org/abs/2507.22047)); Bai, B. et al. (2025), *SynParaSpeech* ([arXiv:2509.14946](https://arxiv.org/abs/2509.14946)); Tu, W. et al. (2025), *UltraVoice* ([arXiv:2510.22588](https://arxiv.org/abs/2510.22588)); Nakata, W. et al. (2026), *DuplexChat* ([arXiv:2607.04941](https://arxiv.org/abs/2607.04941)); Chen, W. et al. (2026), *YODAS v3* ([arXiv:2609.29448](https://arxiv.org/abs/2609.29448)); Ni, Q. et al. (2026), *Emilia2* ([arXiv:2611.13614](https://arxiv.org/abs/2611.13614)).
3. **Curation Funnels, Streaming Loaders, A/V Sync & Model Collapse**: Chung, J. S. & Zisserman, A. (2016), *Out of Time: Automated Lip Sync in the Wild (SyncNet)* (ACCV 2016); Bredin, H. et al. (2019), *pyannote.audio* ([arXiv:1911.01255](https://arxiv.org/abs/1911.01255)); Reddy, C. K. A. et al. (2020/2021), *DNSMOS & DNSMOS P.835* ([arXiv:2010.15258](https://arxiv.org/abs/2010.15258), [arXiv:2110.01763](https://arxiv.org/abs/2110.01763)); Żelasko, P. et al. (2021), *Lhotse* ([arXiv:2110.12561](https://arxiv.org/abs/2110.12561)); Saeki, T. et al. (2022), *UTMOS* ([arXiv:2204.02152](https://arxiv.org/abs/2204.02152)); Bain, M. et al. (2023), *WhisperX* ([arXiv:2303.00747](https://arxiv.org/abs/2303.00747)); Lu, W.-T. et al. (2023), *BS-RoFormer* ([arXiv:2309.02612](https://arxiv.org/abs/2309.02612)); Iashin, V. et al. (2024), *Synchformer* ([arXiv:2401.16423](https://arxiv.org/abs/2401.16423)); Shumailov, I. et al. (2024), *AI models collapse when trained on recursively generated data*, *Nature* 631:755–759 ([DOI:10.1038/s41586-024-07566-y](https://doi.org/10.1038/s41586-024-07566-y)); Medennikov, I. et al. (2025), *Streaming Sortformer* ([arXiv:2507.18446](https://arxiv.org/abs/2507.18446)).
4. **Four-Modality Pretraining Curricula & Anti-Forgetting Systems**: Gemini Team (2024), *Gemini 1.5* ([arXiv:2403.05530](https://arxiv.org/abs/2403.05530)); Défossez, A. et al. (2024), *Moshi* ([arXiv:2410.00037](https://arxiv.org/abs/2410.00037)); Held, W. et al. (2024), *DiVA* ([arXiv:2410.02678](https://arxiv.org/abs/2410.02678)); Zeng, A. et al. (2024), *GLM-4-Voice* ([arXiv:2412.02612](https://arxiv.org/abs/2412.02612)); Fu, C. et al. (2025), *VITA-1.5* ([arXiv:2501.01957](https://arxiv.org/abs/2501.01957)); Liu, Z. et al. (2025), *Ola* ([arXiv:2502.04328](https://arxiv.org/abs/2502.04328)); Abouelenin, A. et al. (2025), *Phi-4-Multimodal* ([arXiv:2503.01743](https://arxiv.org/abs/2503.01743)); Xu, J. et al. (2025), *Qwen2.5-Omni* ([arXiv:2503.20215](https://arxiv.org/abs/2503.20215)) & *Qwen3-Omni* ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765)); KimiTeam (2025), *Kimi-Audio* ([arXiv:2504.18425](https://arxiv.org/abs/2504.18425)); Lu, K.-H. et al. (2025), *DeSTA2.5-Audio* ([arXiv:2507.02768](https://arxiv.org/abs/2507.02768)); Comanici, G. et al. (2025), *Gemini 2.5* ([arXiv:2507.06261](https://arxiv.org/abs/2507.06261)); Goel, A. et al. (2025), *Audio Flamingo 3 & AudioSkills-XL* ([arXiv:2507.08128](https://arxiv.org/abs/2507.08128)); Tongyi Fun Team (2025), *Fun-Audio-Chat* ([arXiv:2512.20156](https://arxiv.org/abs/2512.20156)); Xiaomi MiMo-Audio Core Team (2025), *MiMo-Audio* ([arXiv:2512.23808](https://arxiv.org/abs/2512.23808)); Qwen Team (2026), *Qwen3.5-Omni* ([arXiv:2604.15804](https://arxiv.org/abs/2604.15804)); Cui, J. et al. (2026), *MiniCPM-o 4.5* ([arXiv:2604.27393](https://arxiv.org/abs/2604.27393)).
