# Chapter 18: Extension V — Tonal & Multilingual Speech, Clinical Pathology, Neural Speech, and Bio- & Industrial Acoustics

🌐 [简体中文](../chapters/18_multilingual-clinical-bioacoustics.md) ｜ **English**

Across the previous seventeen chapters, you built a full stack spanning waveform front-ends, discrete speech tokenizers, multi-stream omni backbones, full-duplex Voice Agents, spatial microphone arrays, and safety watermarks. Yet most mainstream speech and audio language models quietly embed five unstated "greenhouse assumptions."

They assume inputs are **English or standard monolingual speech**, speakers are **fluent adults with healthy vocal tracts**, signals travel as **airborne audible pressure**, informative energy stays gently inside **$80\ \mathrm{Hz}\text{--}8\ \mathrm{kHz}$**, and train/test recordings come from **matched consumer microphones**.

The moment a system leaves clean benchmarks for multilingual communities, assistive interfaces, hospital exam rooms, neuroprosthesis labs, rainforest soundscapes, or loud factory floors, all five assumptions shatter at once. Rather than stitching four disconnected surveys together, this final frontier chapter unifies them along one signal-and-representation axis: **four orthogonal domain-shift axes breaking the inductive bias of clean adult speech tokenizers**:

- **Axis 1 (Linguistic & Suprasegmental Shift)**: Over 60% of natural languages use fundamental-frequency ($f_0$) contours to distinguish core lexical meaning, while bilingual speakers freely switch languages mid-sentence; low-bitrate semantic quantization flattens lexical tone along with meaning.
- **Axis 2 (Physiological Fluency & Clinical Acoustic Shift)**: Stuttering silent blocks and dysarthria trigger constant premature cutoffs under default 600 ms endpointing, while clinical respiratory biomarkers face severe device-confounding shortcut traps.
- **Axis 3 (Bioelectric & Articulatory Carrier Shift)**: When signals shift from air pressure to cortical electrocorticography (ECoG), surface electromyography (sEMG), or low-rate vocal-tract kinematics, bottlenecks become causal streaming latency and ill-posed inverse mapping.
- **Axis 4 (Non-Human Acoustic Physics & Operating-Regime Shift)**: High-frequency birdsong, ultrasonic echolocation, and rotating-bearing impacts extend far outside human speech Mel bands, causing aliasing folds and resolution collapse under 16 kHz / 80-bin front-ends.

![Figure 138: Overview of Four Orthogonal Domain-Shift Axes Breaking Clean Adult Speech Tokenizer Inductive Biases](../figures_en/fig138_concept_four_domain_shift_axes.png)

When reading **Figure 138**, notice that these four axes share a single diagnostic lens. Any audio or omni foundation model's transfer ceiling is governed by how faithfully its sampling rate $f_s$, time–frequency filterbank, quantization bottleneck, and temporal window match the target domain's physical mechanism. Walking through all four axes reveals the true boundaries of "universal" audio foundation models.

> **Prerequisites & Dual-Track Reading Guide**: This chapter spans **Gate 2b + 3**. Readers should know Chapter 0's aliasing and Mel filterbanks, Chapter 3's VQ/RVQ/FSQ quantization, Chapter 5's ASR decoding and streaming windows, Chapter 9's VAD/EOT endpointing, Chapter 13's four audio evaluation red lines, and Chapter 16's biometric privacy framework. Under our dual-track layout, the **core track** covers §18.1, §18.2, and §18.5; on a first read you may skip `[★★ Advanced]` §18.3 and §18.4. All 14 zero-GPU deterministic pure-NumPy experiments reside in [`chapter18_experiments.py`](../codes/chapters/ch18/chapter18_experiments.py), and 10 shared-gain mechanism-verification WAVs are synthesized by [`generate_ch18_audio.py`](../codes/chapters/ch18/examples/generate_ch18_audio.py).

---

<a name="sec-18-1"></a>

## 18.1 Domain-Shift Axis 1: Tonal Pitch Collapse, Code-Switching, and Massively Multilingual Scaling

In stress-timed languages such as English and German, rises and falls in fundamental frequency $f_0$ convey intonation, emphasis, or emotion without changing dictionary word identity. Speech language models and low-bitrate discrete tokenizers designed around English corpora (Chapter 3 §3.3) therefore adopt a "content–prosody disentanglement" bias—allocating discrete semantic tokens to segmental formants while leaving pitch and timbre to downstream vocoders or prompts. Moving that bias directly to tonal languages and code-switched dialogue causes silent failure.

<a name="sec-18-1-1"></a>

### 18.1.1 Physical and Information-Theoretic Intuition: Why English-Centric Discrete Tokenizers Erase Lexical Tone

More than $60\%$ of the world's languages—including Mandarin, Cantonese, Vietnamese, Thai, Lao, Burmese, and Yorùbá, spoken by over 1.5 billion people—are **Tonal Languages**. Relative $f_0$ height and temporal contour (joined by phonation contrasts such as creaky or glottalized voice in Vietnamese and Burmese) directly carry **core lexical meaning**. The exact same syllable `/ma/` paired with high-level (`55`), mid-rising (`35`), dipping (`214`), and high-falling (`51`) contours yields four unrelated Mandarin words: `mā` ("mother"), `má` ("hemp"), `mǎ` ("horse"), and `mà` ("scold").

Probing studies on self-supervised speech encoders (`arXiv:2403.16865`) and systematic 2026 analyses of Mandarin and Yorùbá discrete units (`arXiv:2604.07467`) expose a striking contrast. Continuous intermediate SSL layers preserve $f_0$ and lexical tone quite reliably.

Once **coarse K-means clustering or ultra-low-bitrate vector quantization (VQ)** compresses those continuous features, however, the finite codebook spends its capacity on high-variance segmental structure (formants $F_1, F_2, F_3$ and vocal-tract differences), stripping suprasegmental pitch contours disproportionately.

In synthesis and speech-to-speech dialogue, this erasure manifests as **Tone Shift and sandhi collapse**. A model articulates every consonant and vowel cleanly yet turns `mǎi mǎ` ("buy a horse") into `mài mā` ("sell mother"), or drops Mandarin third-tone sandhi across adjacent dipping syllables. In Cantonese—which contrasts six tones including high, mid, and low level tones—coarse quantization without speaker-relative pitch normalization can collapse intelligibility outright.

<a name="sec-18-1-2"></a>

### 18.1.2 Minimal Hand-Worked Toy Examples: Four-Tone Semitone Contours, Coarse Quantization Collapse, and Code-Switching Token Inflation

Three compact hand-worked calculations (matching experiments `E18-01`, `E18-02`, and `E18-03`) make tonal quantization collapse and bilingual prior hijacking concrete:

1. **Speaker-Normalized Semitones**: Given speaker baseline pitch $f_{\mathrm{ref}}$, convert instantaneous pitch $f_0(t)$ to relative semitones via $p_{\mathrm{st}}(t) = 12\log_2(f_0(t) / f_{\mathrm{ref}})$. Suppose Mandarin Tone 1 (`55`) sits at $+7.0\ \mathrm{st}$. For a male baseline $f_{\mathrm{ref}} = 130\ \mathrm{Hz}$, Tone 1 lies at $130 \times 2^{7/12} \approx 194.78\ \mathrm{Hz}$; for a female baseline $f_{\mathrm{ref}} = 230\ \mathrm{Hz}$, it rises to $230 \times 2^{7/12} \approx 344.61\ \mathrm{Hz}$. Nearly $150\ \mathrm{Hz}$ apart in hertz, both collapse identically onto $+7.0\ \mathrm{st}$—achieving a cross-speaker transposition error of just $3.55\times 10^{-15}\ \mathrm{st}$ in `E18-01`.
2. **Pitch Drowning in Euclidean K-Means**: Suppose each frame concatenates a 6-dim segmental formant vector $\mathbf{s}$ and a 3-dim pitch descriptor $\mathbf{p}$. If segmental squared distance is $\|\Delta \mathbf{s}\|_2^2 = 32.0$ while an English-centric encoder weights pitch at $w_{f_0} = 0.05$, even a large $\|\Delta \mathbf{p}\|_2^2 = 4.0$ tonal separation contributes just $w_{f_0}^2 \|\Delta \mathbf{p}\|_2^2 = 0.0025 \times 4.0 = 0.01$—under 0.03% of the segmental term. Centroids partition strictly by segmental identity, pooling all four tones into one cluster whose mean $f_0$ slope cancels to zero.
3. **Code-Switching CMI and Prior Hijacking**: Inspect the natural bilingual utterance `"wǒmen míngtiān sync yīxià zhège PR de timeline"` ("Let's sync on this PR's timeline tomorrow"), containing 8 content words (5 Mandarin, 3 English: `sync`, `PR`, `timeline`). Its **Code-Mixing Index (CMI)** is $100 \times (1 - 5/8) = 37.5\%$. At `sync`, suppose the acoustic model scores $\log P_{\mathrm{ac}}(\text{sync}) = -1.20$, cleanly beating the Mandarin near-homophone `xīngkè` at $-2.60$. Yet a monolingual `zh`-locked LM penalizes English at $-5.40$ versus $-1.40$ for Mandarin; with weight $\gamma = 0.65$:
   - Correct English token score: $-1.20 + 0.65 \times (-5.40) = -4.71$;
   - Wrong Mandarin homophone score: $-2.60 + 0.65 \times (-1.40) = -3.51 > -4.71$.
   The monolingual prior wins by $+1.20$, overwriting a clear English word with a nonsensical Mandarin homophone.

<a name="sec-18-1-3"></a>

### 18.1.3 Zero-Skip Mathematical Derivation: Tonal Distortion Decomposition, ToneUnit FSQ, and Code-Switching Alignment

#### 1. Speaker-Normalized Semitone Contours and Orthogonal Polynomial Descriptors

For voiced pitch frames $f_0(t) > 0$ over $t \in \{1, \dots, T\}$ and long-term speaker baseline $f_{\mathrm{ref}} > 0$, define the relative log-semitone contour:

$$p_{\mathrm{st}}(t) = 12 \log_2\!\left(\frac{f_0(t)}{f_{\mathrm{ref}}}\right) = \frac{12}{\ln 2}\bigl(\ln f_0(t) - \ln f_{\mathrm{ref}}\bigr) \tag{18-1}$$

Eq. `(18-1)` delivers **multiplicative pitch-shift invariance**: scaling another speaker's vocal pitch by any $\alpha > 0$ ($f_0'(t) = \alpha f_0(t)$ and $f_{\mathrm{ref}}' = \alpha f_{\mathrm{ref}}$) cancels $\alpha$ identically, leaving $p_{\mathrm{st}}'(t) \equiv p_{\mathrm{st}}(t)$. One tonal decision boundary therefore generalizes across men, women, and children—and is indispensable for separating Cantonese's high, mid, and low level tones.

Mapping normalized syllable time $u_t = \frac{t - 1}{T - 1} - \frac{1}{2} \in [-\tfrac{1}{2}, \tfrac{1}{2}]$ onto the discrete orthogonal quadratic basis $\{\phi_0, \phi_1, \phi_2\}$ where $\phi_0(u) = 1$, $\phi_1(u) = u$, and $\phi_2(u) = u^2 - \overline{u^2}$ gives decoupled closed-form least-squares descriptors for mean pitch $c_0$, slope $c_1$, and curvature $c_2$:

$$c_0 = \frac{1}{T}\sum_{t=1}^{T} p_{\mathrm{st}}(t), \qquad c_1 = \frac{\sum_{t=1}^{T} p_{\mathrm{st}}(t)\,u_t}{\sum_{t=1}^{T} u_t^2}, \qquad c_2 = \frac{\sum_{t=1}^{T} p_{\mathrm{st}}(t)\,\phi_2(u_t)}{\sum_{t=1}^{T} \phi_2(u_t)^2} \tag{18-2}$$

On Chao's five-level Mandarin contours in experiment `E18-01`, Eq. `(18-2)` cleanly separates all four tones: Tone 1 (`55`, `mā`) exhibits high mean and flat slope ($c_0 = +7.00\ \mathrm{st},\; c_1 = 0$), Tone 2 (`35`, `má`) shows rising slope ($c_1 = +5.60\ \mathrm{st}$), Tone 3 (`214`, `mǎ`) shows strong positive curvature ($c_2 = +16.00\ \mathrm{st}$), and Tone 4 (`51`, `mà`) shows a steep negative slope ($c_1 = -10.01\ \mathrm{st}$).

#### 2. Semantic Quantization Tone Collapse, ToneUnit FSQ, and Residual Pitch Recovery

Write the joint encoded vector for segment $i$ as $\mathbf{x}_i = [\mathbf{s}_i;\; w_{f_0}\mathbf{p}_i]$, combining segmental/speaker features $\mathbf{s}_i \in \mathbb{R}^{D_s}$ with normalized pitch descriptors $\mathbf{p}_i \in \mathbb{R}^{D_p}$ weighted implicitly by $w_{f_0} \ge 0$. Standard $K$-center vector quantization minimizes:

$$\mathcal{J}_{\mathrm{VQ}} = \frac{1}{N}\sum_{i=1}^{N}\min_{k \in \{1,\dots,K\}}\Bigl(\underbrace{\|\mathbf{s}_i - \boldsymbol{\mu}_{k,s}\|_2^2}_{D_{\mathrm{seg}}} + w_{f_0}^2 \underbrace{\|\mathbf{p}_i - \boldsymbol{\mu}_{k,p}\|_2^2}_{D_{f_0}}\Bigr) \tag{18-3}$$

**Degenerate Limit Check**: When semantic pretraining targets untoned phonemes or English audio, $w_{f_0}^2 D_{f_0} \ll D_{\mathrm{seg}}$. As $w_{f_0} \to 0$, cluster assignment $k^*(i)$ becomes statistically independent of lexical tone; by minimum-MSE conditional expectation, every centroid collapses to the global mean $\hat{\mathbf{p}}_i = \boldsymbol{\mu}_{k^*,p} \to \mathbb{E}[\mathbf{p}]$, driving reconstructed $f_0$ variance toward $0$ and four-tone accuracy to random chance ($25\%$).

Between 2024 and 2026, two architectural remedies emerged that preserve tone without blindly inflating frame rate $f_r$:

1. **Tone-Supervised Finite Scalar Quantization (`ToneUnit`, `arXiv:2406.08989`)**: Inject explicit tone-labeled CTC supervision into the tokenizer bottleneck to restore $w_{f_0}$ parity, replacing collapse-prone free VQ codebooks with **Finite Scalar Quantization (FSQ; Mentzer et al., `arXiv:2309.15505`)**. Each bounded tonal coordinate $z_d \in [-s_d, s_d]$ rounds uniformly across $L_d \ge 2$ integer levels (half-span $h_d = (L_d - 1)/2$):
   $$\tilde{z}_d = \operatorname{clip}\!\left(\frac{z_d}{s_d},\; -1,\; 1\right), \qquad b_d = \operatorname{round}\bigl((\tilde{z}_d + 1)\,h_d\bigr), \qquad \hat{z}_d = \left(\frac{b_d}{h_d} - 1\right)s_d \tag{18-4}$$
   Inside $[-s_d, s_d]$, Eq. `(18-4)` guarantees a strict per-channel error bound $|\hat{z}_d - z_d| \le s_d / (L_d - 1)$, eliminating dead codebooks and tonal starvation.
2. **Two-Stage Segmental + Residual $f_0$ Quantization (`arXiv:2604.07467`)**: Keep stage-1 semantic tokens ($q=1$) for segmental content, then assign a compact stage-2 codebook (e.g., $K_2 = 16$) specifically to the pitch residual $\mathbf{r}_i^{(f_0)} = \mathbf{p}_i - \hat{\mathbf{p}}_i^{(1)}$ so $\hat{\mathbf{p}}_i = \hat{\mathbf{p}}_i^{(1)} + \mathcal{Q}_2(\mathbf{r}_i^{(f_0)})$ locks tonal contours with minimal sequence overhead. Likewise, multi-codebook codecs retaining acoustic streams (Mimi, DualCodec, X-Codec 2 from Chapter 3) strongly outperform single-codebook ASR-distilled tokenizers.

Experiment `E18-02` benchmarks all three routes on 120 Mandarin four-tone clips with speaker-formant distractors. Coarse semantic K-means retains just **$2.40\%$** of $f_0$ variance (semitone RMSE $3.5378\ \mathrm{st}$), collapsing four-tone accuracy to **$23.33\%$**.

Switching to ToneUnit-style $5\times 5\times 5$ FSQ cuts RMSE to $1.4773\ \mathrm{st}$ and restores four-tone accuracy to **$100.0\%$**. Layering a 16-codeword residual $f_0$ VQ drives RMSE further down to **$0.4768\ \mathrm{st}$** (over $7\times$ lower) while maintaining full lexical tone discrimination.

#### 3. Code-Switching Token Fertility, CMI, and Language Alignment Loss

Bilingual code-switching and low-resource scripts trigger a second dual threat: **BPE subword fertility imbalance** and **monolingual decoding prior bias**. Let $\Phi_L$ denote average subwords per content word in language $L$, $r_w$ spoken word rate (words/s), and $f_r$ discrete codec frame rate (Hz). The audio-to-text token ratio and CMI satisfy:

$$\rho_{\mathrm{a/t}}(L) = \frac{f_r}{r_w\,\Phi_L}, \qquad \mathrm{CMI} = 100 \times \left(1 - \frac{\max_{l} w_l}{N_{\mathrm{tot}} - u_{\mathrm{ind}}}\right) \tag{18-5}$$

Here $w_l$ counts words in language $l$, $N_{\mathrm{tot}}$ total tokens, and $u_{\mathrm{ind}}$ language-independent punctuation or numbers. At $f_r = 12.5\ \mathrm{Hz}$ and $r_w = 3.0$ words/s in `E18-03`, English ($\Phi = 1.25$) yields ratio $3.3333$, while ZH–EN code-switching ($\Phi = 1.95$, $\mathrm{CMI} = 37.5\%$) falls to $2.1368$.

For low-resource diacritic-rich Yorùbá, subword fertility climbs to $\Phi = 3.80$ ($3.04\times$ English), collapsing the audio-to-text ratio to $1.0965$. Fixed English-calibrated interleaved omni schedules (Chapter 4) thus drift severely out of alignment on low-resource languages.

During autoregressive decoding, models score $s(y_i) = \log P_{\mathrm{ac}}(y_i \mid \mathbf{X}) + \gamma \log P_{\mathrm{LM}}(y_i \mid y_{<i}, \mathrm{LID})$. Locking onto one matrix-language $\mathrm{LID}$ suppresses embedded foreign words whenever intra-sentential switch data are scarce.

On the TTS side, code-switching similarly breaks static language-specific front-ends. Dictionary-driven text normalization and grapheme-to-phoneme (G2P) pipelines fail on mixed abbreviations or loanwords, or trigger abrupt "voice-swap" timbre jumps across phoneme inventories.

Modern remedies synthesize high-CMI data via multilingual voice-cloning TTS guided by Equivalence Constraint Theory (SECT), add frame-level **Language Alignment Loss (LAL)** without manual frame labels, and supplement Mixed Error Rate (MER) with **Semantic-Aware Error Rate (`SAER`, `arXiv:2506.00087`)**. In `E18-03`, adding LAL flips the score margin for `sync` over the Mandarin homophone from $-1.200$ to $+1.595$, rescuing the embedded word cleanly.

![Figure 80: Mandarin Four-Tone f0 Collapse under Coarse Semantic Quantization, ToneUnit Residual Recovery, and Code-Switching Token Fertility](../figures_en/fig80_ch18_tonal_f0_collapse.png)

> **Listening Comparison (Group A Shared Export Gain `0.8028`; lower volume first, no autoplay)**: Both deterministic $16\ \mathrm{kHz}$ verification clips from [`generate_ch18_audio.py`](../codes/chapters/ch18/examples/generate_ch18_audio.py) render identical `/ma/` vowel formant trajectories, differing solely in whether the four lexical $f_0$ contours survive.
>
> | Audio File | Shared Gain | RMS / Peak (dBFS) | Auditory & Mechanistic Cue |
> |---|---|---|---|
> | [`ch18_mandarin_4tones_clean.wav`](../codes/chapters/ch18/audio/ch18_mandarin_4tones_clean.wav) | `0.8028` | $-14.30$ / $-1.41$ | Distinct Mandarin Tone 1 (`55`, `mā`), Tone 2 (`35`, `má`), Tone 3 (`214`, `mǎ`), and Tone 4 (`51`, `mà`) pitch contours |
> | [`ch18_mandarin_4tones_collapsed.wav`](../codes/chapters/ch18/audio/ch18_mandarin_4tones_collapsed.wav) | `0.8028` | $-14.62$ / $-1.81$ | Coarse semantic quantization flattens $f_0$ to a constant $192\ \mathrm{Hz}$: vowel clarity stays intact while lexical tone collapses completely |

<a name="sec-18-1-4"></a>

### 18.1.4 Frontier Landscape of Multilingual, Regional Dialect, and Code-Switching Systems

From 2023 to 2026, multilingual speech foundation models progressed along three tracks—unified hundred-language modeling, lightweight thousand-language adaptation, and regional-dialect / high-CMI conversational benchmarks:

| Representative Model or Benchmark | Year & Verified Source | Language & Domain Coverage | Core Mechanism & Engineering Role |
|---|---|---|---|
| **Meta MMS** | 2023, `arXiv:2305.13516` | **1,100+ languages** | wav2vec 2.0 SSL backbone with tiny per-language CTC adapters, scaling past 1,000 languages without separate monoliths |
| **Meta SeamlessM4T** | 2023, `arXiv:2308.11596` | **~100 languages** | `UnitY` unified speech/text multilingual translation and ASR backbone (simultaneous translation in Ch. 5 §5.3) |
| **Meta Omnilingual ASR** | 2025, `arXiv:2511.09690` | **1,600+ languages** | Open-weight `omniASR` pushing open multilingual ASR past 1,600 languages with zero-shot and ultra-low-resource adaptation |
| **ToneUnit** | 2024, `arXiv:2406.08989` | Mandarin & tonal speech | Tone-labeled CTC supervision + FSQ bottleneck eliminating discrete tokenizer tone drift at the source |
| **SenseVoice** | 2024, `arXiv:2407.04051` | 50+ languages incl. Cantonese/CJK | Fast non-autoregressive multilingual ASR jointly predicting emotion (SER) and acoustic events (AED) |
| **CosyVoice 3** | 2025, `arXiv:2505.17589` | Multilingual + Chinese dialects | Scaled pre-training and post-training enabling in-the-wild zero-shot cross-accent and dialect TTS (Ch. 6) |
| **Qwen3-ASR** | 2026, `arXiv:2601.21337` | Global + dozens of Chinese dialects | 0.6B/1.7B multimodal LLM backbone explicitly covering Cantonese, Sichuanese, Wu, Min Nan, and regional varieties |
| **ASCEND / CS-Dialogue / SwitchLingua** | 2021–2025, `2112.06223` / `2502.18913` / `2506.00087` | Spontaneous ZH–EN & 12-lang CS | Real conversational code-switching benchmarks (CS-Dialogue 104 h; SwitchLingua introduces SAER) |
| **FLEURS / AfriSpeech / IndicVoices / MERaLiON / SEACrowd** | 2022–2025, `2205.12446` / `2310.00274` / `2403.01926` / `2412.11538` / `2406.10118` | 102 global languages + African, South & SE Asian accents | Counterbalances Euro-American evaluation skew with pan-African clinical English, Indian languages, and Singapore/SEA audio |

One notable open research gap deserves highlighting: quantitative discrete-unit tonal probing (`2403.16865`, `2406.08989`, `2604.07467`) currently concentrates on Mandarin, Cantonese, and Yorùbá. Systematic tone-error benchmarks for **Vietnamese (with creaky and glottalized phonation tones) and Thai** across 2025–2026 omni LLMs remain scarce and offer high-impact empirical research opportunities.

<a name="sec-18-1-5"></a>

### 18.1.5 Failure Boundaries

> **Failure Boundary**: Any single-codebook speech tokenizer operating below $1\ \mathrm{kbps}$ built solely from untoned phoneme clustering or English ASR distillation systematically confuses lexical tones in Mandarin, Cantonese, and Yorùbá (dropping four-tone accuracy to $23.33\%$ in `E18-02`). Under code-switching and high-fertility scripts ($>3\times$ BPE expansion), rigid monolingual LM priors inevitably overwrite embedded foreign words with matrix-language homophones; tonal systems should prioritize FSQ or residual-$f_0$ tokenizers paired with frame-level LAL alignment.

---

<a name="sec-18-2"></a>

## 18.2 Domain-Shift Axis 2: Accessible Atypical Speech, Stuttering/Dysarthria, and Clinical Acoustic Biomarkers

Even in standard Mandarin or English, speech recognition and real-time Voice Agents tuned for fluent young adults fail systematically when speakers experience stuttering, dysarthria (from Parkinson's disease, ALS, stroke, or cerebral palsy), deaf/hard-of-hearing speech, developing child vocal tracts, or aging voices. Extending this same physiological axis to non-verbal vocalizations—coughing, breathing, and cardiopulmonary auscultation—leads into promising yet trap-laden clinical health acoustic models.

<a name="sec-18-2-1"></a>

### 18.2.1 Physical and Interaction Intuition: How Default VAD and Fluent-Adult Priors Exclude Special Populations

Recall Chapter 9's full-duplex turn-taking physics: fluent human turn gaps average roughly $200\ \mathrm{ms}$, so production Voice Agents routinely tune silence endpointing (VAD / EOT) hangover timers to **$500\text{--}800\ \mathrm{ms}$** for snappy responsiveness.

For a speaker who stutters with **Silent Blocks**, however, $1.0\text{--}2.0\ \mathrm{s}$ of tense laryngeal arrest before releasing a plosive is physiologically common. Facing a rigid $600\ \mathrm{ms}$ silence cutoff, every mid-sentence block looks like turn completion, causing the assistant to barge in halfway through every sentence and rendering voice UI unusable; syllable repetitions and prolongations also trigger infinite repetition loops or hallucinations in autoregressive ASR.

Dysarthria introduces two orthogonal acoustic shifts. First, **reduced tongue and jaw excursion** collapses extreme vowels (`/a/, /i/, /u/`) toward a neutral central schwa on the $(F_1, F_2)$ formant plane, blurring phonetic boundaries. Second, **severely slowed speaking rate** stretches a 35-word utterance past $40\ \mathrm{s}$, crashing into Whisper-style fixed $30\ \mathrm{s}$ encoding windows and causing silent tail truncation or hallucinations.

Three landmark accessibility programs directly address this structural exclusion:

- **Google Project Euphonia (`arXiv:2409.09190`)**: Collected over **1.5 million atypical utterances across ~3,000 speakers with speech impairments** (expanding into Spanish, Japanese, French, and Hindi), demonstrating that lightweight per-user personalization (10–30 minutes of personal audio and feedback) cuts WER dramatically on severe dysarthria, far outperforming zero-shot generalist models.
- **UIUC Speech Accessibility Project (SAP) & Interspeech 2025 SAP Challenge (`arXiv:2507.22047`)**: Built a **400+ hour, 500+ speaker** multi-etiology corpus with five tech partners (partnering with AImpower.org for authentic stuttering speech) and paired verbatim WER with **SemScore (semantic intent preservation)**—reflecting that assistive tools must capture meaning rather than penalize disfluent syllables.
- **Unified Stuttering ASR + Event Detection LLM (`arXiv:2505.22005`, Interspeech 2025)**: Fuses CTC soft prompts with a **Stuttering Event Detection (SED)** branch on AS-70, injecting explicit **Stutter Embeddings** into an LLM to localize blocks, prolongations, and repetitions while cutting character error and hallucination simultaneously.

<a name="sec-18-2-2"></a>

### 18.2.2 Minimal Hand-Worked Toy Examples: Stuttering VAD Cutoffs, Vowel Triangle Collapse, and Clinical Confounding Shortcuts

Three crisp calculations expose the mathematical mechanics behind accessibility cutoffs and clinical confounding (matching experiments `E18-04`, `E18-05`, and `E18-06`):

1. **Stuttering Silent Blocks vs. Adaptive Hangover**: Model mid-sentence silent block duration $T_{\mathrm{block}}$ as log-normal, $\ln T_{\mathrm{block}} \sim \mathcal{N}(6.75,\; 0.45^2)$ (median $e^{6.75} \approx 854\ \mathrm{ms}$). Under a default $600\ \mathrm{ms}$ cutoff, standardized score $z = (\ln 600 - 6.75)/0.45 \approx -0.785$ gives a **$78.37\%$** right-tail cutoff rate—nearly eight interruptions out of every ten blocks! Extending hangover dynamically to $1{,}800\ \mathrm{ms}$ via syntax incompleteness $p_{\mathrm{cont}} = 0.90$ and SED tension $s_{\mathrm{disf}} = 0.80$ shifts $z$ to $+1.657$, slashing cutoffs to **$4.88\%$**.
2. **Vowel Space Area (VSA) Collapse**: On the $(F_1, F_2)$ plane (in Hz), take healthy adult corner vowels `/a/=(730, 1090)`, `/i/=(270, 2290)`, and `/u/=(300, 870)`. The 2D shoelace determinant yields:
   $$\mathrm{VSA}_{\mathrm{healthy}} = \frac{1}{2}\big|270(1090 - 870) + 730(870 - 2290) + 300(2290 - 1090)\big| = \frac{1}{2}|59{,}400 - 1{,}036{,}600 + 360{,}000| = 308{,}600\ \mathrm{Hz}^2$$
   When dysarthria contracts the triangle to `/a/=(580, 1260)`, `/i/=(380, 1790)`, and `/u/=(400, 1140)`, area collapses to $\mathrm{VSA}_{\mathrm{dys}} = 59{,}700\ \mathrm{Hz}^2$—losing **$80.65\%$** of discriminative vowel space.
3. **Clinical Confounding Shortcut (Coppock 2024 Mechanism)**: Suppose 90% of positive hospital patients record on clinic microphone A (high-frequency roll-off, higher noise floor) while 90% of healthy controls record at home on phone B. Even if cough acoustics carry zero pathological signal, a classifier that merely detects "microphone A" scores nearly $0.90$ ROC-AUC on a random split—yet collapses immediately on a balanced or reversed-hardware hospital cohort.

<a name="sec-18-2-3"></a>

### 18.2.3 Zero-Skip Mathematical Derivation: Adaptive Endpointing Hold, Formant Centralization, and Confounded AUC Auditing

#### 1. Stuttering Block Cutoff Probability and Syntax–Disfluency Adaptive Hangover

When silent block duration $T_{\mathrm{block}} > 0$ obeys $\ln T_{\mathrm{block}} \sim \mathcal{N}(\mu_{\ln}, \sigma_{\ln}^2)$, any fixed silence hangover threshold $T_{\mathrm{hang}} > 0$ yields an exact premature interruption probability via the complementary error function $\operatorname{erfc}(u) = \frac{2}{\sqrt{\pi}}\int_u^\infty e^{-v^2}\,\mathrm{d}v$:

$$P\bigl(T_{\mathrm{block}} > T_{\mathrm{hang}}\bigr) = \frac{1}{2}\operatorname{erfc}\!\left(\frac{\ln T_{\mathrm{hang}} - \mu_{\ln}}{\sqrt{2}\,\sigma_{\ln}}\right) \tag{18-6}$$

Hard-coding $T_{\mathrm{hang}} = 2{,}000\ \mathrm{ms}$ globally would make fluent turn-taking feel unbearably sluggish. Instead, gate hangover adaptively using streaming prefix continuation probability $p_{\mathrm{cont}}(y_{1:t}) \in [0, 1]$ and front-end SED disfluency score $s_{\mathrm{disf}} \in [0, 1]$:

$$T_{\mathrm{hang}}^{\mathrm{adapt}} = T_{\mathrm{base}} + \Delta T_{\mathrm{max}}\cdot \operatorname{clip}\!\Bigl(p_{\mathrm{cont}}(y_{1:t})\bigl(1 + \alpha_{\mathrm{sed}}\,s_{\mathrm{disf}}\bigr),\; 0,\; 1\Bigr) \tag{18-7}$$

**Degenerate Limit Check**: When a fluent speaker reaches a syntactic turn boundary, $p_{\mathrm{cont}} \to 0$ and Eq. `(18-7)` relaxes automatically to $T_{\mathrm{base}}$ (holding fluent turn-end latency at just $670.0\ \mathrm{ms}$ in `E18-04`).

During mid-clause disfluency, the gate opens smoothly to $T_{\mathrm{base}} + \Delta T_{\mathrm{max}} = 2{,}000\ \mathrm{ms}$. Across 200 simulated blocks in `E18-04`, adaptive gating cuts empirical interruptions from **$75.0\%$** down to **$4.5\%$**, rescuing **$94.0\%$** of premature barge-ins.

#### 2. Dysarthric Vowel Space Area and Formant Centralization Ratio (VSA / FCR)

Given anchor vowel formants $(F_{1a}, F_{2a}), (F_{1i}, F_{2i}), (F_{1u}, F_{2u})$ for `/a/, /i/, /u/`, define **Vowel Space Area (VSA)** and the vocal-tract-length-invariant dimensionless **Formant Centralization Ratio (FCR)**:

$$\mathrm{VSA} = \frac{1}{2}\Big|F_{1i}(F_{2a}-F_{2u}) + F_{1a}(F_{2u}-F_{2i}) + F_{1u}(F_{2i}-F_{2a})\Big|, \qquad \mathrm{FCR} = \frac{F_{2u} + F_{2a} + F_{1i} + F_{1u}}{F_{2i} + F_{1a}} \tag{18-8}$$

**Degenerate Limit Check**: As articulatory weakness pulls all three vowels toward a central schwa $(F_1^*, F_2^*)$, every parenthesized difference in VSA vanishes ($\mathrm{VSA} \to 0$) while $\mathrm{FCR} \to (2 F_2^* + 2 F_1^*)/(F_2^* + F_1^*) = 2.0$.

Experiment `E18-05` tracks progression from healthy speech ($\mathrm{FCR} = 0.8377$) to moderate–severe dysarthria ($\mathrm{FCR} = 1.3418$), and confirms that a 35-word utterance at $48\ \mathrm{WPM}$ spans $43.75\ \mathrm{s}$—causing a fixed $30\ \mathrm{s}$ Whisper window to silently clip **$31.43\%$** of the trailing words.

#### 3. Confounding Decomposition and Exact ROC-AUC Auditing in Clinical Acoustics

Let each clinical audio embedding $\mathbf{x} = [\mathbf{z}_{\mathrm{bio}};\; \mathbf{z}_{\mathrm{dev}}] \in \mathbb{R}^{D}$ mix a weak true physiological biomarker $\mathbf{z}_{\mathrm{bio}}$ (effect size $\delta_{\mathrm{bio}}$) with strong device/SNR signature $\mathbf{z}_{\mathrm{dev}}$ satisfying $\delta_{\mathrm{dev}} \gg \delta_{\mathrm{bio}}$.

Denote disease label $y \in \{0, 1\}$ and device/site label $d \in \{0, 1\}$, with confounded sampling $P(d = 1 \mid y = 1) = \rho_{\mathrm{conf}} > 0.5$ and $P(d = 1 \mid y = 0) = 1 - \rho_{\mathrm{conf}}$. Any linear score $s(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} - b$ has exact ROC-AUC given by the Mann–Whitney pairwise concordance:

$$\mathrm{AUC}(s;\, y) = \frac{1}{N_+ N_-}\sum_{i:\,y_i=1}\sum_{j:\,y_j=0}\Bigl(\mathbb{I}\bigl[s(\mathbf{x}_i) > s(\mathbf{x}_j)\bigr] + \frac{1}{2}\mathbb{I}\bigl[s(\mathbf{x}_i) = s(\mathbf{x}_j)\bigr]\Bigr) \tag{18-9}$$

Fitting regularized least squares $\mathbf{w}_{\mathrm{naive}} = (\mathbf{X}_c^\top \mathbf{X}_c + \lambda \mathbf{I})^{-1}\mathbf{X}_c^\top (2\mathbf{y} - \mathbf{1})$ on confounded training data concentrates almost all weight norm onto $\mathbf{z}_{\mathrm{dev}}$ because $\delta_{\mathrm{dev}} \gg \delta_{\mathrm{bio}}$.

To strip the device shortcut, estimate the within-class unit device-shift vector $\hat{\mathbf{u}}_{\mathrm{dev}}$ and project features onto its orthogonal complement $\mathbf{P}_\perp = \mathbf{I} - \hat{\mathbf{u}}_{\mathrm{dev}}\hat{\mathbf{u}}_{\mathrm{dev}}^\top$:

$$\mathbf{v}_{\mathrm{within}} = \frac{1}{2}\sum_{c \in \{0, 1\}}\bigl(\boldsymbol{\mu}_{d=1,y=c} - \boldsymbol{\mu}_{d=0,y=c}\bigr), \qquad \hat{\mathbf{u}}_{\mathrm{dev}} = \frac{\mathbf{v}_{\mathrm{within}}}{\|\mathbf{v}_{\mathrm{within}}\|_2}, \qquad \tilde{\mathbf{x}} = \mathbf{P}_\perp \mathbf{x} \tag{18-10}$$

Experiment `E18-06` reproduces this exact failure cliff ($\rho_{\mathrm{conf}} = 0.90$, $\delta_{\mathrm{dev}} = 3.2$, $\delta_{\mathrm{bio}} = 0.55$). The naive classifier boasts a flashy phantom **$\mathrm{AUC} = 0.8646$** on random splits while leaking device identity at **$0.9850$** AUC.

Moved to a device-balanced test split, its AUC plummets to **$0.4786$**, and on a device-reversed hospital site it crashes to **$0.1067$**. After Eq. `(18-10)` orthogonal deconfounding, the classifier holds steady across both balanced ($0.5879$) and reversed ($0.5559$) sites, preserving genuine physiological signal.

![Figure 81: Stuttering Silent-Block Premature VAD Cutoffs with Adaptive Rescue and Inflated Clinical AUC Under Device Confounding](../figures_en/fig81_ch18_stutter_vad_and_clinical_confound.png)

> **Listening Comparison (Groups B & C Mechanism-Verification Synthetic Audio, Shared Gain Within Each Group; lower volume first, no autoplay)**: Following this book's dual-track listening charter, all four $16\ \mathrm{kHz}$ clips are deterministic pure-NumPy **mechanistic synthesis** (containing zero real patient recordings), isolating stuttering blocks vs. dysarthric formant collapse and dry-cough transients vs. narrowband wheeze harmonics.
>
> | Audio File | Group & Shared Gain | RMS / Peak (dBFS) | Key Quantitative & Auditory Inspection Cues |
> |---|---|---|---|
> | [`ch18_stutter_block_prolong.wav`](../codes/chapters/ch18/audio/ch18_stutter_block_prolong.wav) | Axis 2 Access (`0.4516`) | $-23.83$ / $-6.34$ | Onset at $0.40\ \mathrm{s}$ followed by a **$1.25\ \mathrm{s}$ silent block** ($-60.10\ \mathrm{dBFS}$), then fricative and vowel prolongation |
> | [`ch18_dysarthric_slurred.wav`](../codes/chapters/ch18/audio/ch18_dysarthric_slurred.wav) | Axis 2 Access (`0.4516`) | $-17.83$ / $-1.41$ | Slow rate, formants collapsed toward neutral schwa, monotone pitch with mild breathy tremor |
> | [`ch18_respiratory_dry_cough.wav`](../codes/chapters/ch18/audio/ch18_respiratory_dry_cough.wav) | Axis 2 Resp (`0.6603`) | $-32.73$ / $-6.09$ | Sharp impulsive burst: excess kurtosis **$77.49$**, crest factor $21.47$, broadband spectral flatness **$0.4276$** (`E18-07`) |
> | [`ch18_respiratory_wheeze.wav`](../codes/chapters/ch18/audio/ch18_respiratory_wheeze.wav) | Axis 2 Resp (`0.6603`) | $-13.36$ / $-1.41$ | Continuous expiratory narrowband polyphonic harmonics ($490\text{--}1110\ \mathrm{Hz}$): kurtosis $0.94$, peak-to-median ratio **$64.61\ \mathrm{dB}$** |

<a name="sec-18-2-4"></a>

### 18.2.4 Frontier Clinical and Respiratory Acoustic Foundation Models

Between 2024 and 2025, masked autoencoders (MAEs), contrastive self-supervision, and audio-LLM fusion moved rapidly into cough, breathing, phonocardiogram (PCG), and clinical voice biomarker research:

| Model or Initiative | Year & Verified Source | Pre-Training Data & Backbone | Clinical Research Scope & Engineering Takeaway |
|---|---|---|---|
| **Google HeAR** | 2024, `arXiv:2403.02522` | ViT MAE pretrained on **313M** 2 s non-speech health clips (cough, breathing, throat clearing) | Targets data-scarce TB and spirometry screening; shows massive non-verbal vocal pre-training boosts few-shot transfer |
| **OPERA** | 2024, `arXiv:2406.16148` | Open pre-training & benchmark suite (`OPERA-CT/CE/GT`) across **~136k clips (440 h)** of respiratory audio | Establishes the first reproducible open benchmark across 19+ respiratory health tasks |
| **RespLLM** | 2024, `arXiv:2410.05361` | Cross-attention + instruction-tuned clinical audio LLM fusing respiratory audio with demographics & history | Empirically proves **audio-only inference lags far behind joint audio + clinical context reasoning** |
| **Cardiopulmonary FM Probes** | 2025, `arXiv:2504.18004` / `2505.20745` | Systematic layer probing of HuBERT, wav2vec 2.0, WavLM, and Whisper on PCG heart and lung auscultation | Maps which hidden layers best preserve cardiac cycles, murmurs, wheezes, and crackles |
| **Bridge2AI-Voice & MARVEL** | 2025, `arXiv:2508.20717` | NIH multi-center clinical voice–EHR cohort; `MARVEL` multi-task backbone operates strictly on derived features | Explores neurological, respiratory, and vocal screening while reducing privacy exposure by **never transmitting raw waveforms** |

> **Scientific Rigor & Medical Compliance Warning Box (Coppock et al. 2024 Confounding Audit & Non-Diagnostic Disclaimer)**:
> 1. **The "Clever Hans" Confounding Shortcut (Coppock et al., *Nature Machine Intelligence*, 2024)**: Auditing over **67,000** UK government real-world recordings showed that widely publicized $>85\%$ AUC COVID-19 cough classifiers largely learned **recruitment bias, self-reported symptom confounding, ambient noise, and smartphone microphone fingerprints** rather than viral respiratory pathology. Once confounders were strictly controlled, audio classifiers failed to beat a simple symptom questionnaire. Every clinical acoustic study must enforce **Subject-Disjoint, Device-Disjoint, and Site-Disjoint** splits, audit device/noise predictability via Eqs. `(18-9)`–`(18-10)`, and benchmark against non-audio clinical baselines.
> 2. **Dual Biometric Privacy Boundary (PII + PHI)**: Raw human speech—and even brief coughs or breaths—simultaneously carries **speaker-reidentifying voiceprint traits (PII)** and **Protected Health Information (PHI)**, triggering both US HIPAA and EU GDPR biometric provisions (see Chapter 16 §16.4). Production architectures should extract irreversible on-device embeddings or derived features (`MARVEL` style) rather than storing plaintext raw respiratory audio in the cloud.
> 3. **Explicit Non-Diagnostic Disclaimer & FDA SaMD Floor**: All clinical acoustic models, statistical probes, and zero-GPU simulations in this chapter are **strictly for academic research, mechanistic education, and exploratory pre-screening—they do not constitute medical diagnosis, treatment advice, or clinical decision-making, and must never replace licensed physician evaluation**. Any clinical deployment requires multi-center prospective trials, cross-demographic/hardware calibration, and Software as a Medical Device regulatory clearance (e.g., FDA SaMD with a Predetermined Change Control Plan, PCCP), scoped strictly to clinician-in-the-loop triage.

<a name="sec-18-2-5"></a>

### 18.2.5 Failure Boundaries

> **Failure Boundary**: Standard Voice Agents using fixed $500\text{--}800\ \mathrm{ms}$ silence cutoffs prematurely interrupt $>70\%$ of stuttering blocks exceeding $1\ \mathrm{s}$; fixed $30\ \mathrm{s}$ encoder windows clip trailing semantics on slow dysarthric speech below $60\ \mathrm{WPM}$; and in clinical respiratory modeling, random-split AUCs above $0.85$ routinely reflect hardware or site confounding unless subject, device, and hospital splits are strictly disjoint.

---

<a name="sec-18-3"></a>

## 18.3 `[★★ Advanced]` Domain-Shift Axis 3: Neural/Silent Speech Decoding and Articulatory Kinematic Coding

> **Explicit Scope Boundary**: This section examines neural/silent speech decoding and articulatory kinematic compression strictly from signal-processing, latency-budgeting, and representation-coding viewpoints; it does not cover neurosurgical electrode implantation or clinical medical device procedures.

The first two axes still operate on airborne acoustic pressure waves. When severe paralysis or ALS disrupts vocalization—or when noisy cockpits and quiet offices demand silent speech—the physical signal carrier shifts completely to **cortical bioelectric potentials (ECoG, intracortical microelectrodes, MEG, EEG)** or **facial/neck surface electromyography (sEMG)**. Remarkably, unlocking bioelectric speech decoding connects directly to a classic coding question: **why can speech be compressed far below raw acoustic entropy without losing intelligibility?**

<a name="sec-18-3-1"></a>

### 18.3.1 Physical and Information-Theoretic Intuition: 5–15 Hz Articulatory Bandwidth and the Causal BCI Latency Wall

Although acoustic pressure oscillates tens of thousands of times per second, its physical generator—tongue tip, blade, dorsum, lips, jaw, velum, and glottis—is a **low-dimensional smooth mechanical dynamical system** constrained by muscle mass and inertia. Human articulatory trajectories stay naturally band-limited within **$5\text{--}15\ \mathrm{Hz}$**; high-frequency acoustic richness arises simply from slow vocal-tract geometry modulating glottal excitation or turbulent airflow.

This single physical insight links invasive/non-invasive neural interfaces directly to ultra-low-bitrate articulatory speech codecs:

- **Invasive Neuroprostheses Breaking the Streaming Latency Wall**: Card et al. (*NEJM*, 2024) decoded speech from intracortical microelectrode arrays in a participant with severe ALS after ~30 min of calibration, achieving a **125,000-word vocabulary at ~32 WPM**. Early brain-to-voice synthesizers, however, buffered entire utterances for several seconds before speaking. In 2025, Littlejohn, Anumanchipalli, Chang et al. (*Nature Neuroscience*, 2025) introduced a **Recurrent Neural Transducer** over high-density ECoG streaming personalized open-vocabulary voice in **$80\ \mathrm{ms}$ causal increments**, bringing brain-to-voice latency **under 1 second** for natural conversation.
- **Non-Invasive MEG/EEG Scaling and Shared Causal Subspaces**: Meta researchers (d'Ascoli, King et al., `arXiv:2412.17829`) established log-linear cross-subject scaling over **723 participants and >5M words**, showing MEG carries far higher information density than scalp EEG. Subsequent **Brain2Qwerty v1/v2** (`2502.17480`, `2608.18114`) reached open-vocabulary typing (MEG mean CER $32\%$, best participant $19\%$, vs. EEG $67\%$). Notably, 2026 mechanistic interpretability studies (`2602.01247`, `2609.31992`; echoing Chapter 7 §7.5) used cross-mode activation patching to show that **overt, mimed, and imagined speech share one compact continuous causal manifold**.
- **Surface EMG (sEMG) Silent Speech Interfaces**: Placed on face and neck muscles without surgery, sEMG captures silent articulation at far higher SNR than scalp EEG. **`emg2speech`** (Gowda et al., `2510.23969`) maps sEMG directly into self-supervised S3 speech units (validated on ALS participants); **`EMG-to-Speech with Fewer Channels`** (`2602.06460`) applies random channel dropout during pre-training for minimal wearables; and `arXiv:2603.11877` surveys how LLMs compensate for sparse EMG via latent semantic alignment.
- **Articulatory Kinematic Speech Coding (`SPARC` & `Sylber 2.0`)**: UC Berkeley's **SPARC** (Cho et al., `arXiv:2406.12998`, *IEEE JSTSP* 2024) inverts raw speech into **12–14 EMA-like physical vocal-tract trajectories** ($50\ \mathrm{Hz}$) plus 3 source tracks (pitch, periodicity, loudness) and a disentangled speaker embedding for zero-shot cross-speaker and cross-lingual resynthesis. Follow-up **Sylber** (`2410.07168`) and **Sylber 2.0** (`2601.22306`) push articulatory smoothness down to **~4–5 Hz syllabic units**, cutting speech sequence length by an order of magnitude without sacrificing coherence.

<a name="sec-18-3-2"></a>

### 18.3.2 Minimal Hand-Worked Toy Examples: 80 ms Streaming ECoG Latency Budget and SPARC/Sylber Rate Ledger

Three concise hand-worked checks capture latency, inverse regularization, and token compression (experiments `E18-08`, `E18-09`, and `E18-10`):

1. **80 ms Streaming ECoG vs. Utterance-Buffered Latency**: Consider a $D_{\mathrm{utt}} = 3{,}500\ \mathrm{ms}$ attempted utterance with neural encoder $28\ \mathrm{ms}$, causal transducer $22\ \mathrm{ms}$, streaming vocoder $45\ \mathrm{ms}$, and playout buffer $35\ \mathrm{ms}$. Utterance-buffered decoding waits for the entire sentence before starting: $3{,}500 + 28 + 22 + 45 + 35 = 3{,}630\ \mathrm{ms}$. Using $80\ \mathrm{ms}$ causal streaming increments collapses onset latency to $80 + 28 + 22 + 45 + 35 = 210\ \mathrm{ms}$ (**$17.29\times$ faster**, comfortably $<1\ \mathrm{s}$). Yet contrast Chapter 14 §14.4's $<5\ \mathrm{ms}$ hearing-aid comb-filtering wall (`arXiv:2409.10358`): $210\ \mathrm{ms}$ remains $42\times$ higher because the two occupy totally different physiological feedback loops.
2. **Ill-Posed Acoustic-to-Articulatory Inversion Intuition**: Because distinct tongue and lip postures can yield nearly identical formants (many-to-one vocal-tract mapping), the forward matrix $\mathbf{A}$ carries tiny singular values—say condition number $\kappa(\mathbf{A}) = 1.5 / 0.06 = 25$. Unregularized framewise inversion amplifies $0.08$ observation noise by $1/0.06 \approx 16.7\times$, shredding smooth tongue tracks into high-frequency spikes; adding a $5\text{--}15\ \mathrm{Hz}$ acceleration penalty filters that jitter away immediately.
3. **60-Second Speech Sequence Compression Ledger**: Over $60\ \mathrm{s}$ of continuous speech, 50 Hz SSL or SPARC emits $3{,}000$ frames, 12.5 Hz Mimi emits $750$ frames, whereas 4.5 Hz Sylber 2.0 needs only **$270$ syllabic units** (**$11.11\times$ shorter** than 50 Hz). At ~12 bits per syllabic unit, its effective rate is just ~54 bps, dramatically easing quadratic attention cost for long-context speech LLMs.

<a name="sec-18-3-3"></a>

### 18.3.3 Zero-Skip Mathematical Derivation: Causal Streaming BCI Latency and Variational Acoustic-to-Articulatory Inversion

#### 1. Causal Streaming BCI End-to-End Latency Model

Let causal neural acquisition hop be $T_{\mathrm{inc}}$ and per-step compute times for neural encoder, causal transducer, streaming vocoder, and audio playout buffer be $T_{\mathrm{enc}}, T_{\mathrm{dec}}, T_{\mathrm{voc}}, T_{\mathrm{buf}}$. Streaming onset latency $L_{\mathrm{stream}}$, utterance-buffered latency $L_{\mathrm{utt}}$, and the hop-normalized causal real-time factor $\mathrm{RTF}_{\mathrm{causal}}$ (Chapter 13 Evaluation Red Line #3) are:

$$L_{\mathrm{stream}} = T_{\mathrm{inc}} + T_{\mathrm{enc}} + T_{\mathrm{dec}} + T_{\mathrm{voc}} + T_{\mathrm{buf}}, \qquad L_{\mathrm{utt}} = D_{\mathrm{utt}} + T_{\mathrm{enc}} + T_{\mathrm{dec}} + T_{\mathrm{voc}} + T_{\mathrm{buf}} \tag{18-11}$$

$$\mathrm{RTF}_{\mathrm{causal}} = \frac{T_{\mathrm{enc}} + T_{\mathrm{dec}} + T_{\mathrm{voc}}}{T_{\mathrm{inc}}} \tag{18-12}$$

When $\mathrm{RTF}_{\mathrm{causal}} > 1$—as in `E18-08`, where serial stage compute sums to $95\ \mathrm{ms} > 80\ \mathrm{ms}$—the runtime must pipeline encoder, transducer, and vocoder across overlapping hops. As long as the slowest single stage ($45\ \mathrm{ms}$) stays below $80\ \mathrm{ms}$, throughput never backs up, while first-audio onset stays fixed precisely by Eq. `(18-11)`.

#### 2. Closed-Form Variational Solution for SPARC Smooth Acoustic-to-Articulatory Inversion (AAI)

Over $T$ frames ($T=50$ for $1\ \mathrm{s}$ at $50\ \mathrm{Hz}$), let true articulatory trajectories be $\mathbf{U} = [\mathbf{u}_1, \dots, \mathbf{u}_T]^\top \in \mathbb{R}^{T \times M}$, acoustic observations $\mathbf{Y} \in \mathbb{R}^{T \times D}$, and forward vocal-tract map $\mathbf{y}_t = \mathbf{A}\mathbf{u}_t + \boldsymbol{\epsilon}_t$.

To encode $5\text{--}15\ \mathrm{Hz}$ inertial smoothness, build the second-order temporal difference operator $\mathbf{D}_2 \in \mathbb{R}^{(T-2)\times T}$ whose row $t$ computes acceleration $\mathbf{u}_{t+1} - 2\mathbf{u}_t + \mathbf{u}_{t-1}$, and minimize the quadratic variational objective:

$$\mathcal{L}_{\mathrm{AAI}}(\mathbf{U}) = \sum_{t=1}^{T}\big\|\mathbf{A}\mathbf{u}_t - \mathbf{y}_t\big\|_2^2 + \lambda_{\mathrm{kin}}\sum_{t=2}^{T-1}\big\|\mathbf{u}_{t+1} - 2\mathbf{u}_t + \mathbf{u}_{t-1}\big\|_2^2 = \big\|\mathbf{U}\mathbf{A}^\top - \mathbf{Y}\big\|_F^2 + \lambda_{\mathrm{kin}}\big\|\mathbf{D}_2\mathbf{U}\big\|_F^2 \tag{18-13}$$

Setting symmetric positive semi-definite smoothing matrix $\mathbf{L} = \mathbf{D}_2^\top \mathbf{D}_2 \in \mathbb{R}^{T \times T}$ and equating the Frobenius gradient with respect to $\mathbf{U}$ to zero gives:

$$\begin{aligned}
\frac{1}{2}\nabla_{\mathbf{U}}\mathcal{L}_{\mathrm{AAI}}(\mathbf{U})
&= \bigl(\mathbf{U}\mathbf{A}^\top - \mathbf{Y}\bigr)\mathbf{A} + \lambda_{\mathrm{kin}}\,\mathbf{D}_2^\top \mathbf{D}_2\,\mathbf{U} = \mathbf{0} \\
&\iff \mathbf{U}\bigl(\mathbf{A}^\top\mathbf{A}\bigr) + \lambda_{\mathrm{kin}}\,\mathbf{L}\,\mathbf{U} = \mathbf{Y}\mathbf{A}
\end{aligned} \tag{18-14}$$

Eq. `(18-14)` is a continuous Sylvester matrix equation. Eigendecomposing $\mathbf{L} = \mathbf{Q}\operatorname{diag}(\mu_1, \dots, \mu_T)\mathbf{Q}^\top$ ($\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_T$, $\mu_k \ge 0$) and left-multiplying by $\mathbf{Q}^\top$ with $\tilde{\mathbf{U}} = \mathbf{Q}^\top \mathbf{U}$ and $\tilde{\mathbf{B}} = \mathbf{Q}^\top (\mathbf{Y}\mathbf{A})$ decouples the system into $T$ tiny $M \times M$ linear solves:

$$\bigl(\mathbf{A}^\top\mathbf{A} + \lambda_{\mathrm{kin}}\,\mu_k\,\mathbf{I}_M\bigr)\,\tilde{\mathbf{u}}_k = \tilde{\mathbf{b}}_k, \qquad k = 1, \dots, T, \qquad \hat{\mathbf{U}} = \mathbf{Q}\tilde{\mathbf{U}} \tag{18-15}$$

**Degenerate Limit & Verification**: On DC and linear-trend modes ($\mu_k = 0$), smoothness introduces zero bias; on high-frequency jitter modes (large $\mu_k$), $\lambda_{\mathrm{kin}}\mu_k \mathbf{I}_M$ directly damps noise amplification along small singular values of $\mathbf{A}^\top \mathbf{A}$.

Solving Eq. `(18-15)` in experiment `E18-09` ($\kappa(\mathbf{A}) = 25.0$, noise $\sigma = 0.08$, four articulators) cuts inversion RMSE from unregularized $0.7590$ down to **$0.2640$** at $\lambda_{\mathrm{kin}} = 0.35$ (a $2.88\times$ reduction), with KKT gradient residual $8.56\times 10^{-12}$.

![Figure 139: Overview of Neural/Silent ECoG & sEMG Decoding, SPARC/Sylber Articulatory Coding, and Bio- & Industrial Acoustic Domain Shifts](../figures_en/fig139_concept_neuro_sparc_bioacoustics.png)

<a name="sec-18-3-4"></a>

### 18.3.4 Comparative Summary of Neural Speech, sEMG, and Articulatory Coding

| Signal Carrier or Coding Paradigm | Primary Work & Verified Source | Acquisition & Representation Traits | Quantitative Milestones & Engineering Boundaries |
|---|---|---|---|
| **Intracortical Microelectrode Array** | Card et al. (*NEJM*, 2024) | Invasive high-SNR single-neuron spiking | ~30 min ALS calibration; **125,000-word** vocabulary at ~32 WPM |
| **High-Density Streaming ECoG** | Littlejohn, Anumanchipalli, Chang et al. (*Nature Neuroscience*, 2025) | Cortical surface array + Recurrent Neural Transducer | **$80\ \mathrm{ms}$ causal increments** streaming personalized voice at **$<1\ \mathrm{s}$** latency |
| **Non-Invasive MEG / EEG Scaling** | d'Ascoli, King et al. (Meta, `2412.17829`; `2502.17480` / `2608.18114`) | Non-invasive MEG/EEG aligned to speech & LLM spaces | Log-linear scaling over **723 participants**; Brain2Qwerty MEG mean CER $32\%$ (best $19\%$) vs. EEG $67\%$ |
| **Surface EMG (sEMG) Silent Speech** | `emg2speech` (`2510.23969`), fewer-channel dropout (`2602.06460`), LLM survey (`2603.11877`) | Non-invasive facial/neck muscle potentials, far higher SNR than EEG | End-to-end mapping to S3 speech tokens (ALS tested); sensitive to electrode shift & cross-user drift |
| **Articulatory Coding (`SPARC`)** | Cho et al. (UC Berkeley, `2406.12998`, *IEEE JSTSP* 2024) | 12–14 EMA vocal-tract tracks ($50\ \mathrm{Hz}$) + source + speaker embedding | Compact, continuous, physically editable; zero-shot cross-speaker & cross-lingual synthesis |
| **Syllabic Articulatory Coding (`Sylber / 2.0`)** | Cho et al. (`2410.07168`; `2601.22306`) | Compresses articulatory continuity into **$4\text{--}5\ \mathrm{Hz}$ syllabic units** | Cuts sequence length **~11×** vs. 50 Hz SSL, giving long-dialogue speech LLMs compact physical primitives |

<a name="sec-18-3-5"></a>

### 18.3.5 Failure Boundaries

> **Failure Boundary**: Non-invasive scalp EEG suffers skull low-pass attenuation and spatial volume conduction, leaving a wide open-vocabulary error gap (`~67%` EEG CER vs. `32%` MEG in Brain2Qwerty); sEMG silent interfaces degrade rapidly under electrode displacement and sweat-induced impedance drift; and low-frequency articulatory codecs (`SPARC`/`Sylber`) excel at human speech compression yet cannot faithfully represent broadband non-vocal sound effects or polyphonic music outside human vocal-tract physics.

---

<a name="sec-18-4"></a>

## 18.4 `[★★ Advanced]` Domain-Shift Axis 4: Bioacoustics and Industrial Rotating-Machinery Anomaly Detection

Stepping completely outside the human vocal tract delivers the ultimate stress test for "universal audio foundation models": **natural bioacoustics (ecoacoustics)** and **industrial unsupervised anomalous sound detection (UASD)**. Both domains share one striking scientific unity: the very same masked spectrogram autoencoders, self-supervised Transformers, and audio–language alignment primitives can decode rainforest birdsong, deep-ocean whale song, and a micron-scale spall forming on a bearing raceway—provided engineers first dismantle the sampling-rate and Mel-scale cage built for human speech.

<a name="sec-18-4-1"></a>

### 18.4.1 Physical and Information-Theoretic Intuition: Why 16 kHz / 80-Bin Speech Mel Front-Ends Alias Birdsong and Blur Bearing Faults

Because human speech intelligibility sits primarily inside $80\ \mathrm{Hz}\text{--}8\ \mathrm{kHz}$, virtually all speech backbones (Whisper, HuBERT, WavLM, standard neural codecs) hard-code **$f_s = 16\ \mathrm{kHz}$** and **80-bin Mel filterbanks**. Non-human acoustics span far wider physical scales:

- **Bioacoustic Range**: Elephant and blue-whale infrasound falls below **$<20\ \mathrm{Hz}$**, songbird rapid frequency-modulated (FM) chirps crowd **$3\text{--}12\ \mathrm{kHz}$**, and bat echolocation or toothed-whale clicks climb past **$>40\text{--}100\ \mathrm{kHz}$** into ultrasound.
- **Industrial Rotating Machinery**: Early wear on motors, gearboxes, pumps, and bearings produces microsecond impulse trains as rolling elements strike a raceway spall at a low fault frequency (e.g., Ball Pass Frequency Outer, BPFO, typically $50\text{--}300\ \mathrm{Hz}$), repeatedly ringing high-frequency metallic structural resonances at **$2\text{--}10+\ \mathrm{kHz}$**.

Forcing default speech front-ends onto these signals triggers two hard physical distortions. First, **Nyquist spectral aliasing** folds energy above $f_s / 2$ mirror-wise into low bands when anti-aliasing is absent, turning rising birdsong into phantom downward chirps. Second, **Mel high-frequency bandwidth broadening** expands channel widths nearly $7\text{--}8\times$ between $300\ \mathrm{Hz}$ and $6\text{--}7.5\ \mathrm{kHz}$, smearing crisp avian trills and bearing modulation sidebands into indistinguishable blurs.

<a name="sec-18-4-2"></a>

### 18.4.2 Minimal Hand-Worked Toy Examples: Mel High-Frequency Broadening, Nyquist Folding, and Bearing BPFO

Three rapid calculations pin down non-speech front-end and industrial diagnostic physics (experiments `E18-11`, `E18-13`, and `E18-14`):

1. **Mel High-Frequency Broadening Ratio**: Differentiating HTK Mel $m(f) = 2595\log_{10}(1 + f/700)$ shows local channel width $\Delta f(f) \propto (700 + f)$. Across an 80-bin Mel bank, the bandwidth ratio between $6{,}000\ \mathrm{Hz}$ and $300\ \mathrm{Hz}$ needs no lookup table:
   $$\frac{\Delta f(6000)}{\Delta f(300)} = \frac{700 + 6000}{700 + 300} = \frac{6700}{1000} = 6.70\times$$
   At $f_{\max} = 8{,}000\ \mathrm{Hz}$ (`E18-11`), bin width swells from $31.11\ \mathrm{Hz}$ at $300\ \mathrm{Hz}$ to **$208.44\ \mathrm{Hz}$** at $6{,}000\ \mathrm{Hz}$ ($255.11\ \mathrm{Hz}$ at $7{,}500\ \mathrm{Hz}$)—crushing a pair of $107\ \mathrm{Hz}$ bearing sidebands into one single high-frequency bin!
2. **Nyquist High-Frequency Folding**: Capturing a $6.2\ \mathrm{kHz}$ bird note on an $f_s = 8\ \mathrm{kHz}$ narrowband recorder without anti-aliasing folds it to $|6200 - 8000 \times \mathrm{round}(6200/8000)| = 1{,}800\ \mathrm{Hz}$. Likewise, a $45\ \mathrm{kHz}$ bat call sampled at $16\ \mathrm{kHz}$ folds to $|45000 - 16000 \times 3| = 3{,}000\ \mathrm{Hz}$, impersonating a human fricative.
3. **Rolling-Bearing Outer-Race Fault Frequency (BPFO)**: Take a 9-ball industrial bearing ($N_b = 9$) running at $1{,}800\ \mathrm{RPM}$ ($f_{\mathrm{shaft}} = 30\ \mathrm{Hz}$) with ball diameter $d_b = 8.2\ \mathrm{mm}$, pitch diameter $D_p = 40.0\ \mathrm{mm}$, and contact angle $\phi = 0^\circ$. Balls strike an outer-race spall at:
   $$\mathrm{BPFO} = \frac{9}{2}\times 30 \times \left(1 - \frac{8.2}{40.0}\right) = 135 \times 0.795 = 107.325\ \mathrm{Hz}$$
   Pure-NumPy Hilbert envelope analysis in `E18-13` locks onto $107.422\ \mathrm{Hz}$ directly from noisy audio, lifting 1× BPFO SNR from $6.52\ \mathrm{dB}$ (healthy) to **$38.60\ \mathrm{dB}$** (faulty).

<a name="sec-18-4-3"></a>

### 18.4.3 Zero-Skip Mathematical Derivation: Mel Resolution Law, Perch 2.0 Transfer Geometry, and DCASE Domain-Shift Anomaly Detection

#### 1. Mel High-Frequency Resolution Decay and Nyquist Aliasing Formula

Differentiating Chapter 0's HTK Mel scale $m(f) = 2595\log_{10}(1 + f/700)$ and multiplying its reciprocal by uniform Mel spacing $\Delta m = \bigl(m(f_{\max}) - m(f_{\min})\bigr)/(M + 1)$ gives local Mel bin bandwidth alongside exact Nyquist aliasing frequency:

$$\Delta f(f) = \left(\frac{\mathrm{d}m}{\mathrm{d}f}\right)^{-1}\Delta m = \frac{\ln 10}{2595}\bigl(700 + f\bigr)\,\Delta m, \qquad f_{\mathrm{alias}}(f;\,f_s) = \left|f - f_s\,\operatorname{round}\!\left(\frac{f}{f_s}\right)\right| \in \left[0,\; \frac{f_s}{2}\right] \tag{18-16}$$

Modern bioacoustic models (**BirdNET**, **Perch 2.0**) therefore upgrade front-ends to $32\ \mathrm{kHz}$ or higher with finer spectral resolution so narrowband avian and marine modulations survive layer one. Experiment `E18-11` confirms that upgrading to $32\ \mathrm{kHz}$ / 256 bins sharpens $6\ \mathrm{kHz}$ resolution from $208.44\ \mathrm{Hz}$ down to $82.70\ \mathrm{Hz}$.

#### 2. Perch 2.0's "Bittern Lesson" and Fine-Grained Prototype Cross-Taxa Transfer Geometry

Why do pure audio self-supervised representations often trail fine-grained supervised models on long-tail wildlife taxa? Google's **Perch 2.0** (`arXiv:2508.04665` and `2512.03219`) crystallizes this into **"The Bittern Lesson."**

Combining fine-grained supervision across **14,597 species** with self-distillation, prototype learning, and source prediction yields an isotropic general-purpose acoustic manifold. Even with minimal marine training labels, frozen Perch 2.0 embeddings transfer zero/few-shot to marine mammals and coral reef soundscapes at state-of-the-art accuracy.

Linear algebra explains why: given representation covariance singular values $\{\sigma_1, \dots, \sigma_D\}$, participation-ratio **Effective Rank** $r_{\mathrm{eff}} = \bigl(\sum_j \sigma_j^2\bigr)^2 / \sum_j \sigma_j^4$ tracks dimensional collapse. Coarse labels compress embeddings into a low-rank subspace ($r_{\mathrm{eff}} = 2.18$ in `E18-12`), overlapping unseen marine species and capping 5-shot accuracy at $55.33\%$.

High-cardinality fine-grained species supervision forces the network to span every orthogonal acoustic direction ($r_{\mathrm{eff}} = 16.0$), lifting unseen marine 5-shot prototype accuracy to **$98.67\%$** (a net gain of $+43.33\ \mathrm{pp}$).

Complementing Perch 2.0, Earth Species Project's **NatureLM-audio** (`arXiv:2411.07186`) pairs a fine-tuned BEATs encoder with Llama-3.1-8B-Instruct across bioacoustics, human speech, and music—releasing `BEANS-Zero` and confirming positive cross-domain transfer from human speech and music into wildlife counting and life-stage QA.

#### 3. Bearing BPFO Envelope Spectrum and DCASE Task 2 Domain-Shift Anomaly Detection

Factories rarely accumulate labeled breakdown recordings before catastrophic failure, so **DCASE Task 2** formalizes **Unsupervised Anomalous Sound Detection (UASD)**. Models train solely on normal machine audio yet must detect early faults across **Domain Shifts** (load, RPM, or background changes), judged primarily by standardized **partial AUC at low false-alarm rate $p = 0.1$ ($\mathrm{pAUC}_{0.1}$)**.

Beyond physical outer-race Hilbert envelope diagnostics anchored on

$$\mathrm{BPFO} = \frac{N_b}{2}\,f_{\mathrm{shaft}}\left(1 - \frac{d_b}{D_p}\cos\phi\right) \tag{18-17}$$

modern DCASE entries extract clip embeddings $\mathbf{z} \in \mathbb{R}^{D}$ from self-supervised encoders (**BEATs** `2212.09058`, **EAT** `2401.03497`) and score anomalies via regularized **Mahalanobis Distance** or low-rank **PCA Autoencoder (PCA-AE)** reconstruction error:

$$d_M^2(\mathbf{z};\,\boldsymbol{\mu}_{\mathrm{src}}, \boldsymbol{\Sigma}_{\mathrm{src}}) = (\mathbf{z} - \boldsymbol{\mu}_{\mathrm{src}})^\top \bigl(\boldsymbol{\Sigma}_{\mathrm{src}} + \varepsilon \mathbf{I}\bigr)^{-1} (\mathbf{z} - \boldsymbol{\mu}_{\mathrm{src}}), \qquad e_{\mathrm{AE}}(\mathbf{z}) = \big\|(\mathbf{I} - \mathbf{V}_r\mathbf{V}_r^\top)(\mathbf{z} - \boldsymbol{\mu}_{\mathrm{src}})\big\|_2^2 \tag{18-18}$$

To see why domain shift breaks an unadapted Mahalanobis detector, let a target operating regime shift normal embeddings by $\boldsymbol{\delta}_{\mathrm{dom}}$ so $\mathbf{z}_{\mathrm{tgt}} = \boldsymbol{\mu}_{\mathrm{src}} + \boldsymbol{\delta}_{\mathrm{dom}} + \boldsymbol{\eta}$ ($\mathbb{E}[\boldsymbol{\eta}] = \mathbf{0}$, $\operatorname{Cov}(\boldsymbol{\eta}) = \boldsymbol{\Sigma}$). Expanding the expected source-domain Mahalanobis score yields:

$$\begin{aligned}
\mathbb{E}\!\left[d_M^2(\mathbf{z}_{\mathrm{tgt}};\,\boldsymbol{\mu}_{\mathrm{src}}, \boldsymbol{\Sigma}_{\mathrm{src}})\right]
&= \mathbb{E}\!\left[(\boldsymbol{\delta}_{\mathrm{dom}} + \boldsymbol{\eta})^\top \boldsymbol{\Sigma}_{\mathrm{src}}^{-1} (\boldsymbol{\delta}_{\mathrm{dom}} + \boldsymbol{\eta})\right] \\
&= \underbrace{\mathbb{E}\!\left[\boldsymbol{\eta}^\top \boldsymbol{\Sigma}_{\mathrm{src}}^{-1}\boldsymbol{\eta}\right]}_{d_{\mathrm{base}}^2} + 2\,\boldsymbol{\delta}_{\mathrm{dom}}^\top \boldsymbol{\Sigma}_{\mathrm{src}}^{-1}\underbrace{\mathbb{E}[\boldsymbol{\eta}]}_{\mathbf{0}} + \underbrace{\boldsymbol{\delta}_{\mathrm{dom}}^\top \boldsymbol{\Sigma}_{\mathrm{src}}^{-1}\boldsymbol{\delta}_{\mathrm{dom}}}_{\Delta_{\mathrm{shift}}}
\end{aligned} \tag{18-19}$$

Alongside baseline source score $d_{\mathrm{base}}^2$, the third term $\Delta_{\mathrm{shift}} = \boldsymbol{\delta}_{\mathrm{dom}}^\top \boldsymbol{\Sigma}_{\mathrm{src}}^{-1}\boldsymbol{\delta}_{\mathrm{dom}}$ explodes whenever regime shift projects onto low-variance source directions. Target-domain normal clips then score higher than source faults, crashing shared-threshold $\mathrm{pAUC}_{0.1}$.

To overcome this without per-machine manual tuning, the **DCASE 2024–2025 "First-Shot" track (`2406.07250`, `2506.10097`)** popularized few-shot dual-center minimum-distance adaptation:

$$d_{\mathrm{adapt}}^2(\mathbf{z}) = \min\!\Bigl(d_M^2(\mathbf{z};\,\boldsymbol{\mu}_{\mathrm{src}}, \boldsymbol{\Sigma}_{\mathrm{src}}),\;\; d_M^2(\mathbf{z};\,\hat{\boldsymbol{\mu}}_{\mathrm{tgt}}, \boldsymbol{\Sigma}_{\mathrm{src}})\Bigr) \tag{18-20}$$

**DCASE 2026's "Noise-Aware" dual-channel track (`arXiv:2606.01578`)** advances further by pairing a **near-field machine mic with a far-field workshop reference mic**. Echoing Chapter 14's microphone-array front-ends directly, subtracting the ambient reference noise subspace eliminates false alarms triggered by neighboring machines.

Experiment `E18-14` verifies Eqs. `(18-19)` and `(18-20)` end to end. Source Mahalanobis $\mathrm{pAUC}_{0.1} = 1.0000$ plunges to **$0.6957$** under mixed domain shift (analytic $\Delta_{\mathrm{shift}} = 62.58$, empirical $60.17$; PCA-AE AUC drops to $0.7175$).

Adapting with 16 target-normal clips restores Mahalanobis $\mathrm{pAUC}_{0.1}$ to **$0.9997$** and PCA-AE AUC to $1.0000$. Under intense workshop noise bursts, DCASE 2026 dual-mic cancellation lifts crashed single-mic $\mathrm{pAUC}_{0.1}$ from **$0.5432$** all the way to **$0.9937$**.

![Figure 82: 80 ms Streaming ECoG Latency & Articulatory Inversion Error, High-Frequency Birdsong Mel Broadening, and DCASE Bearing Domain-Shift pAUC](../figures_en/fig82_ch18_neuro_bio_domain_shift.png)

> **Listening Comparison (Groups D & E Mechanism-Verification Synthetic Audio, Shared Gain Within Each Group; lower volume first, no autoplay)**: These four $16\ \mathrm{kHz}$ clips let you hear high-frequency birdsong folding into low-frequency "ghost downward chirps" under $8\ \mathrm{kHz}$ aliasing, alongside healthy versus BPFO-spalled ($107.325\ \mathrm{Hz}$) rolling-bearing audio.
>
> | Audio File | Group & Shared Gain | RMS / Peak (dBFS) | Key Quantitative & Auditory Inspection Cues |
> |---|---|---|---|
> | [`ch18_birdsong_fm_chirp.wav`](../codes/chapters/ch18/audio/ch18_birdsong_fm_chirp.wav) | Axis 4 Bio (`0.9122`) | $-9.29$ / $-2.15$ | Crisp high-frequency avian FM chirps ($3.0\text{--}7.5\ \mathrm{kHz}$), with **$95.85\%$** energy above $4\ \mathrm{kHz}$ |
> | [`ch18_birdsong_aliased_8k.wav`](../codes/chapters/ch18/audio/ch18_birdsong_aliased_8k.wav) | Axis 4 Bio (`0.9122`) | $-9.34$ / $-1.41$ | Downsampled to $8\ \mathrm{kHz}$ without anti-aliasing: energy above $4\ \mathrm{kHz}$ hits $0.0\%$, inverting upward chirps into distorted low-band folds |
> | [`ch18_bearing_healthy.wav`](../codes/chapters/ch18/audio/ch18_bearing_healthy.wav) | Axis 4 Bearing (`0.5847`) | $-17.86$ / $-7.88$ | Smooth $30\ \mathrm{Hz}$ shaft harmonics and steady floor; envelope BPFO SNR $7.05\ \mathrm{dB}$, kurtosis $-0.47$ |
> | [`ch18_bearing_fault_bpfo.wav`](../codes/chapters/ch18/audio/ch18_bearing_fault_bpfo.wav) | Axis 4 Bearing (`0.5847`) | $-16.16$ / $-1.41$ | Metallic periodic ticking ($107.325\ \mathrm{Hz}$ ringing $3.4\ \mathrm{kHz}$ resonance); envelope BPFO SNR jumps to **$37.99\ \mathrm{dB}$** |

<a name="sec-18-4-4"></a>

### 18.4.4 Evolution of Bioacoustic and Industrial Anomaly Foundation Models

| Model or Challenge | Institution & Verified Source | Architecture & Training Paradigm | Breakthrough & Selection Takeaway |
|---|---|---|---|
| **BirdNET** | Cornell Lab / TU Chemnitz (*Ecol. Inform.*, 2021) | Compact spectrogram CNN classifier | De facto edge biodiversity monitoring standard proving real-time on-device feasibility |
| **BEANS / AVES** | Earth Species Project (`2210.12300` / `2210.14493`) | Multi-taxa benchmark + HuBERT-style animal SSL Transformer | First systematic proof that speech-style masked SSL transfers directly across birds, mammals, and insects |
| **BioLingual** | Robinson et al. / ESP (`2308.04978`) | CLAP-style contrastive audio–text pre-training (*AnimalSpeak*) | Unlocks zero-shot text-prompted wildlife species retrieval and classification |
| **NatureLM-audio** | Earth Species Project (`2411.07186`) | Fine-tuned BEATs + Llama-3.1-8B-Instruct (bio + speech + music) | First bioacoustic audio LLM; releases `BEANS-Zero`, proving speech/music knowledge transfers positively to wildlife |
| **Google Perch 2.0** | Google Research / DeepMind (`2508.04665` / `2512.03219`) | **14,597-species** fine-grained supervision + self-distillation + prototypes + source prediction | "The Bittern Lesson": ultra-fine supervision yields isotropic embeddings sweeping unseen marine & reef tasks |
| **DCASE 2024–2026 Task 2** | DCASE Industrial Consortium (`2406.07250` / `2506.10097` / `2606.01578`) | 2024–2025 First-Shot cross-domain UASD $\to$ 2026 dual-mic Noise-Aware UASD | Eliminates per-machine tuning via BEATs/EAT embeddings, Mahalanobis/KNN scoring, and near/far-field reference suppression |
| **FD-LLM & AeroGPT** | Industrial Diagnostics (`2412.01218` / `2506.16225`) | Spectral statistics / Vibration Signal Alignment (VSA) + diagnostic LLMs | Moves beyond opaque scalar scores to natural-language root-cause reasoning and aero-bearing maintenance guidance |

<a name="sec-18-4-5"></a>

### 18.4.5 Failure Boundaries

> **Failure Boundary**: Reusing $16\ \mathrm{kHz}$ / 80-bin human speech Mel front-ends on birdsong above $4\ \mathrm{kHz}$, ultrasonic echolocation, or high-frequency metallic resonances causes irreversible Nyquist folding or $>6.7\times$ high-frequency bandwidth blur. In industrial UASD, fitting source-only Mahalanobis covariance without few-shot target adaptation or far-field reference mics lets load, RPM, or adjacent-machine noise shifts collapse $\mathrm{pAUC}_{0.1}$ rapidly.

---

<a name="sec-18-5"></a>

## 18.5 Four-Axis Failure-Boundary Ledger and 14 Zero-GPU Exercises (`E18-01` – `E18-14`)

<a name="sec-18-5-1"></a>

### 18.5.1 Chapter-Wide Four-Axis Selection and Failure-Boundary Table

Before executing the 14 zero-GPU experiments, review this concise ledger mapping all four orthogonal domain-shift axes to the clean-speech assumption each breaks, its one-sentence falsifiable failure boundary, and verified engineering remedies:

| Domain-Shift Axis | Clean-Speech Assumption Broken | One-Sentence Falsifiable Failure Boundary | Verified Engineering Remedies |
|---|---|---|---|
| **Axis 1: Tonal & Code-Switching** | $f_0$ is pure prosody; monolingual BPE fertility stays stable | Single-codebook low-bitrate untoned quantization drops four-tone accuracy to $\sim 25\%$; rigid monolingual LID priors overwrite embedded foreign words with homophones | Speaker-normalized semitones + **ToneUnit FSQ** / residual-$f_0$ stream; high-CMI synthetic data + **LAL** + SAER metrics |
| **Axis 2: Accessible & Clinical** | Fluent adult rate; $600\ \mathrm{ms}$ silence ends turns; unbiased hardware | Default $600\ \mathrm{ms}$ VAD interrupts $>70\%$ of stuttering blocks; $30\ \mathrm{s}$ chunks clip slow dysarthria; hardware confounding fabricates $>0.85$ fake clinical AUC | Syntax–SED adaptive hangover + personal LoRA; **Subject/Device/Site-Disjoint splits** + orthogonal deconfounding + non-diagnostic bounds |
| **Axis 3: Neural & Articulatory** | Airborne broadband pressure input; utterance buffering acceptable | Utterance-buffered ECoG adds $>3.5\ \mathrm{s}$ latency blocking dialogue; unregularized AAI amplifies noise $>2.8\times$ on ill-conditioned vocal-tract maps | **$80\ \mathrm{ms}$ causal streaming transducer**; $5\text{--}15\ \mathrm{Hz}$ second-difference smooth inversion (**SPARC**) & $4.5\ \mathrm{Hz}$ syllabic coding (**Sylber 2.0**) |
| **Axis 4: Bio- & Industrial Acoustics** | Informative energy lies in $80\ \mathrm{Hz}\text{--}8\ \mathrm{kHz}$; stationary single mic | 80-bin speech Mel blurs $6\ \mathrm{kHz}$ by $6.7\times$ and $8\ \mathrm{kHz}$ sampling aliases birdsong; unadapted regime shifts drop DCASE $\mathrm{pAUC}_{0.1}$ below $0.70$ | Upgrade to $f_s \ge 32\ \mathrm{kHz}$ fine spectra + **Perch 2.0** fine-grained prototypes; dual-center adaptation + **DCASE 2026 dual-mic noise-aware** |

<a name="sec-18-5-2"></a>

### 18.5.2 Fourteen Zero-GPU Exercises (`E18-01` – `E18-14`)

All 14 exercises run deterministically in pure NumPy without a GPU via [`tonal_clinical_bio_toy.py`](../codes/chapters/ch18/core/tonal_clinical_bio_toy.py) and [`chapter18_experiments.py`](../codes/chapters/ch18/chapter18_experiments.py), paired with 10 shared-gain deterministic WAVs from [`generate_ch18_audio.py`](../codes/chapters/ch18/examples/generate_ch18_audio.py). Run both commands from the repository root to verify every figure and audio checksum in under $0.1\ \mathrm{s}$:

```bash
.venv/bin/python -m codes.chapters.ch18.chapter18_experiments
.venv/bin/python -m codes.chapters.ch18.examples.generate_ch18_audio --check
```

1. **`E18-01` Mandarin Four-Tone $f_0$ Contours & Speaker-Normalized Semitone Invariance**: Synthesize Chao 55/35/214/51 contours via Eqs. `(18-1)`–`(18-2)`, verify Tone 1 mean $+7.0\ \mathrm{st}$, Tone 2 slope $+5.5953\ \mathrm{st}$, Tone 3 curvature $+16.0\ \mathrm{st}$, and Tone 4 slope $-10.0132\ \mathrm{st}$, and confirm cross-speaker transposition from male $130\ \mathrm{Hz}$ ($194.78\ \mathrm{Hz}$) to female $230\ \mathrm{Hz}$ ($344.61\ \mathrm{Hz}$) holds semitone error below $10^{-14}\ \mathrm{st}$.
2. **`E18-02` Low-Bitrate Semantic Tone Collapse vs. ToneUnit FSQ & Residual Pitch Recovery**: Across 120 distractor-bearing Mandarin four-tone samples, verify coarse K-means preserves only $2.40\%$ of $f_0$ variance (RMSE $3.5378\ \mathrm{st}$, accuracy $23.33\%$), while ToneUnit $5\times 5\times 5$ FSQ (RMSE $1.4773\ \mathrm{st}$) and 16-entry residual $f_0$ VQ (RMSE $0.4768\ \mathrm{st}$) both restore $100.0\%$ four-tone accuracy.
3. **`E18-03` Code-Switching (ZH–EN) BPE Fertility, CMI & Monolingual LID Prior Drift**: Verify Yorùbá's $3.04\times$ BPE expansion drops the $12.5\ \mathrm{Hz}$ audio-to-text ratio from $3.3333$ to $1.0965$ (Eq. `(18-5)`), ZH–EN CMI equals $37.5\%$, and LAL flips the embedded English word margin from $-1.200$ to $+1.595$.
4. **`E18-04` Stuttering Silent-Block Default VAD Cutoffs vs. Adaptive Hangover Rescue**: Across 200 log-normal blocks, check Eq. `(18-6)`'s $78.37\%$ theoretical $600\ \mathrm{ms}$ cutoff rate and verify Eq. `(18-7)` slashes empirical interruptions from $75.0\%$ to $4.5\%$ ($94.0\%$ rescued) while holding fluent turn-ends at $670.0\ \mathrm{ms}$.
5. **`E18-05` Dysarthric VSA Collapse, FCR Elevation & Whisper 30 s Truncation**: Compute Eq. `(18-8)` from healthy ($308{,}600\ \mathrm{Hz}^2$, FCR $0.8377$) to moderate–severe dysarthria ($59{,}700\ \mathrm{Hz}^2$, FCR $1.3418$, $80.65\%$ collapse), and confirm a 35-word utterance at $48\ \mathrm{WPM}$ lasts $43.75\ \mathrm{s}$, losing $31.43\%$ of its tail to a $30\ \mathrm{s}$ window.
6. **`E18-06` Coppock (2024) Clinical Device/SNR Confounding Shortcut & Orthogonal Deconfounding**: Reproduce the cliff from random-split $\mathrm{AUC} = 0.8646$ (device leakage $0.9850$) down to $0.4786$ (balanced) and $0.1067$ (reversed) under $0.90$ device confounding, then verify Eq. `(18-10)` stabilizes balanced ($0.5879$) and reversed ($0.5559$) generalization.
7. **`E18-07` Synthetic Dry-Cough Impulses vs. Expiratory Wheeze Harmonics**: Confirm dry-cough excess kurtosis ($77.490$), crest factor ($21.468$), and spectral flatness ($0.4276$) against expiratory wheeze low kurtosis ($0.941$), minimal flatness ($0.0005$), and $64.610\ \mathrm{dB}$ narrowband peak-to-median ratio.
8. **`E18-08` 80 ms Causal Streaming ECoG vs. Utterance-Buffered End-to-End Latency**: Verify via Eq. `(18-11)` that $80\ \mathrm{ms}$ streaming hits $210.0\ \mathrm{ms}$ onset ($<1\ \mathrm{s}$) versus $3{,}630.0\ \mathrm{ms}$ utterance buffering ($17.29\times$ speedup), while noting it remains $42.0\times$ the $5\ \mathrm{ms}$ hearing-aid comb-filtering limit.
9. **`E18-09` SPARC Ill-Posed Acoustic-to-Articulatory Inversion & Kinematic Smoothing**: Solve Eq. `(18-15)` at $\kappa(\mathbf{A}) = 25.0$, confirming KKT residual $< 10^{-11}$ while $5\text{--}15\ \mathrm{Hz}$ smoothing drops RMSE from $0.7590$ to $0.2640$ ($2.88\times$ gain).
10. **`E18-10` SPARC (50 Hz) vs. Sylber 2.0 (4.5 Hz) 60-Second Sequence & Bitrate Ledger**: Verify 60 s token counts across 50 Hz SSL/SPARC ($3{,}000$), 12.5 Hz Mimi ($750$), and 4.5 Hz Sylber 2.0 ($270$ units; $11.11\times$ reduction, ~54.0 bps).
11. **`E18-11` High-Frequency Birdsong/Ultrasound Aliasing & 80-Bin Mel Broadening Law**: Verify Eq. `(18-16)` widens 80-bin Mel bandwidth from $31.11\ \mathrm{Hz}$ at $300\ \mathrm{Hz}$ to $208.44\ \mathrm{Hz}$ at $6{,}000\ \mathrm{Hz}$ ($6.70\times$) versus $82.70\ \mathrm{Hz}$ at $32\ \mathrm{kHz}$ / 256 bins, and confirm $6.2\ \mathrm{kHz}$ (@ $8\ \mathrm{kHz}$) folds to $1{,}800.0\ \mathrm{Hz}$ while $45\ \mathrm{kHz}$ (@ $16\ \mathrm{kHz}$) folds to $3{,}000.0\ \mathrm{Hz}$.
12. **`E18-12` Perch 2.0 "Bittern Lesson" Cross-Taxa Prototype Transfer**: Confirm fine-grained supervised embeddings (effective rank $16.0$) lift unseen marine 5-shot accuracy from coarse-supervision $55.33\%$ (rank $2.18$) to $98.67\%$ ($+43.33\ \mathrm{pp}$).
13. **`E18-13` Rolling-Bearing BPFO Analytical Calculation & Hilbert Envelope Detection**: Verify Eq. `(18-17)` yields $\mathrm{BPFO} = 107.325\ \mathrm{Hz}$, $2\text{--}6.5\ \mathrm{kHz}$ bandpass Hilbert envelope locks at $107.422\ \mathrm{Hz}$, and 1× SNR climbs from $6.52\ \mathrm{dB}$ (healthy) to $38.60\ \mathrm{dB}$ (2× harmonic $33.74\ \mathrm{dB}$).
14. **`E18-14` DCASE Task 2 Domain-Shift Mahalanobis/PCA-AE & Dual-Mic Noise Cancellation**: Verify mixed regime shift inflates Eq. `(18-19)` by $62.58$ analytic ($60.17$ empirical), dropping Mahalanobis $\mathrm{pAUC}_{0.1}$ from $1.0000$ to $0.6957$ (PCA-AE $0.7175$), restored to $0.9997$ via Eq. `(18-20)` dual-center adaptation; confirm DCASE 2026 dual-mic cancellation raises workshop-noise $\mathrm{pAUC}_{0.1}$ from $0.5432$ to $0.9937$.

---

## Further Reading and Primary References

1. Yuan, J., Cai, X., Holzenberger, N., et al. (2024). *Encoding of Lexical Tone in Self-Supervised Models of Spoken Language*. `arXiv:2403.16865`.
2. ToneUnit Authors (2024). *ToneUnit: A Speech Discretization Approach for Tonal Language Speech Synthesis*. `arXiv:2406.08989`.
3. Mentzer, F., Minnen, D., Agustsson, E., & Tschannen, M. (2023). *Finite Scalar Quantization: VQ-VAE Made Simple*. `arXiv:2309.15505`.
4. Probing Tonal Units Team (2026). *Lexical Tone is Hard to Quantize: Probing Discrete Speech Units in Mandarin and Yorùbá*. `arXiv:2604.07467`.
5. Lovenia, H., Cahyawijaya, S., Winata, G., et al. (2021). *ASCEND: A Spontaneous Chinese-English Dataset for Code-Switching in Multi-Turn Conversation*. `arXiv:2112.06223`.
6. CS-Dialogue Team (2025). *CS-Dialogue: A 104-Hour Dataset of Spontaneous Mandarin-English Code-Switching Dialogues for Speech Recognition*. `arXiv:2502.18913`.
7. SwitchLingua Team (2025). *SwitchLingua: A Multi-Ethnic Multilingual Code-Switching Speech Benchmark and Semantic-Aware Evaluation*. `arXiv:2506.00087`.
8. Pratap, V., Tjandra, A., Shi, B., et al. (2023). *Scaling Speech Technology to 1,000+ Languages* (Meta MMS). `arXiv:2305.13516`.
9. Seamless Communication Team (2023). *SeamlessM4T: Massively Multilingual & Multimodal Machine Translation*. `arXiv:2308.11596`.
10. Meta Omnilingual ASR Team (2025). *Omnilingual ASR: Open-Source Multilingual Speech Recognition for 1,600+ Languages*. `arXiv:2511.09690`.
11. An, K., Chen, Q., Deng, C., et al. (2024). *FunAudioLLM: Voice Understanding and Generation Foundation Models for Natural Interaction Between Humans and LLMs* (SenseVoice). `arXiv:2407.04051`.
12. Du, Z., Gao, C., et al. (2025). *CosyVoice 3: Towards In-the-Wild Speech Generation via Scaling-Up and Post-Training*. `arXiv:2505.17589`.
13. Qwen Team (2026). *Qwen3-ASR Technical Report*. `arXiv:2601.21337`.
14. Conneau, A., Ma, M., Khanuja, S., et al. (2022). *FLEURS: Few-Shot Learning Evaluation of Universal Representations of Speech*. `arXiv:2205.12446`.
15. Olatunji, T., Afonja, T., Yadavalli, A., et al. (2023/2025). *AfriSpeech-200*, *AfriSpeech-Dialog* & *AfriSpeech-MultiBench*. `arXiv:2310.00274`; `arXiv:2502.03945`; `arXiv:2511.14255`.
16. Javed, T., Nawale, J. A., George, E. I., et al. (2024). *IndicVoices* & *IndicVoices-R*. `arXiv:2403.01926`; `arXiv:2409.05356`.
17. He, Y., Liu, Z., et al. (2024/2025). *MERaLiON-AudioLLM* & *SEACrowd*. `arXiv:2412.11538`; `arXiv:2412.09818`; `arXiv:2511.04914`; `arXiv:2406.10118`.
18. MacDonald, R. L., Jiang, P.-P., Cattiau, J., et al. (2024). *Project Euphonia: Scaling Personalized Speech Recognition for Disordered Speech*. `arXiv:2409.09190`.
19. Hasegawa-Johnson, M., et al. (2025). *The Interspeech 2025 Speech Accessibility Project Challenge*. `arXiv:2507.22047`.
20. Stuttering LLM Team (2025). *Leveraging LLM for Stuttering Speech: A Unified Architecture Bridging Recognition and Event Detection*. `arXiv:2505.22005`.
21. Baur, S., Nabulsi, Z., Weng, W.-H., et al. (2024). *HeAR — Health Acoustic Representations*. `arXiv:2403.02522`.
22. Zhang, Y., Xia, T., Han, J., et al. (2024). *Towards Open Respiratory Acoustic Foundation Models: Pretraining and Benchmarking* (OPERA). `arXiv:2406.16148`.
23. Zhang, Y., et al. (2024). *RespLLM: Unifying Audio and Text with Multimodal LLMs for Generalized Respiratory Health Prediction*. `arXiv:2410.05361`.
24. Heart & Lung FM Probing Teams (2025). *Benchmarking Audio Foundation Models on Phonocardiograms and Respiratory Auscultation*. `arXiv:2504.18004`; `arXiv:2505.20745`.
25. Bridge2AI-Voice & MARVEL Consortium (2025). *Bridge2AI-Voice and MARVEL: Privacy-Preserving Clinical Voice Foundation Models*. `arXiv:2508.20717`.
26. Coppock, H., Nicholson, G., Kiskin, I., et al. (2024). *Audio-based AI classifiers show no evidence of improved COVID-19 screening over simple symptoms checkers*. *Nature Machine Intelligence*, 6, 229–242.
27. Card, N. S., Wairagkar, M., Iacobacci, C., et al. (2024). *An Accurate and Rapidly Calibrating Speech Neuroprosthesis*. *New England Journal of Medicine*, 391(7), 609–618.
28. Littlejohn, K. T., Cho, C. J., Liu, J. R., Silva, A. B., Yu, B., Anderson, V. R., Slutzky, C. M., Anumanchipalli, G. K., & Chang, E. F. (2025). *A streaming brain-to-voice neuroprosthesis to restore naturalistic communication*. *Nature Neuroscience*, 28, 902–912.
29. d'Ascoli, S., Bel, C., Rapin, J., Banville, H., Benchetrit, Y., Pallier, C., & King, J.-R. (2024/2025/2026). *Decoding individual words from non-invasive brain recordings across 723 participants* & *Brain2Qwerty v1/v2*. `arXiv:2412.17829`; `arXiv:2502.17480`; `arXiv:2608.18114`.
30. Brain-to-Speech Interpretability Teams (2026). *Mechanistic Interpretability of Brain-to-Speech Models Across Speech Modes*. `arXiv:2602.01247`; `arXiv:2609.31992`.
31. Gowda, H., et al. (2025). *emg2speech: Direct Synthesis of Speech from Surface Electromyography via Self-Supervised Speech Representations*. `arXiv:2510.23969`.
32. Hwang, et al. (2026) & Xu, et al. (2026). *EMG-to-Speech with Fewer Channels* & *Silent Speech Interfaces in the Era of Large Language Models*. `arXiv:2602.06460`; `arXiv:2603.11877`.
33. Cho, C. J., Wu, P., Prabhune, T. S., Agarwal, D., & Anumanchipalli, G. K. (2024). *Coding Speech through Vocal Tract Kinematics* (SPARC). *IEEE JSTSP*, `arXiv:2406.12998`.
34. Cho, C. J., et al. (2024/2026). *Sylber: Syllabic Embedding Representation of Speech from Raw Audio* & *Sylber 2.0*. `arXiv:2410.07168`; `arXiv:2601.22306`.
35. Ultra-Low Latency SE Authors (2024). *Ultra-Low Latency Speech Enhancement — A Comprehensive Study*. `arXiv:2409.10358`.
36. Kahl, S., Wood, C. M., Eibl, M., & Klinck, H. (2021). *BirdNET: A deep learning solution for avian diversity monitoring*. *Ecological Informatics*, 61, 101236.
37. Hagiwara, M., Hoffman, B., Liu, J.-Y., et al. (2022). *BEANS: The Benchmark of Animal Sounds* & *AVES: Animal Vocalization Encoder based on Self-Supervision*. `arXiv:2210.12300`; `arXiv:2210.14493`.
38. Robinson, D., Robinson, A., & Akrapongpisak, L. (2023/2024). *BioLingual* & *NatureLM-audio: An Audio-Language Foundation Model for Bioacoustics*. `arXiv:2308.04978`; `arXiv:2411.07186`.
39. Van Merriënboer, B., Hamer, J., Dumoulin, V., Triantafillou, E., & Denton, T. (2025). *Perch 2.0: The Bittern Lesson for Bioacoustics* & *Cross-Taxa Marine Bioacoustic Transfer*. `arXiv:2508.04665`; `arXiv:2512.03219`.
40. Harada, N., Niizumi, D., Ohishi, Y., Takeuchi, D., & Yasuda, M. (2024/2025/2026). *DCASE Challenge Task 2: First-Shot and Noise-Aware Unsupervised Anomalous Sound Detection for Machine Condition Monitoring*. `arXiv:2406.07250`; `arXiv:2506.10097`; `arXiv:2606.01578`.
41. Chen, S., Wu, Y., Wang, C., et al. (2022) & Chen, W., et al. (2024). *BEATs* & *EAT: Self-Supervised Pre-Training with Efficient Audio Transformer*. `arXiv:2212.09058`; `arXiv:2401.03497`.
42. FD-LLM & AeroGPT Authors (2024/2025). *FD-LLM: Large Language Model for Machine Fault Diagnosis* & *AeroGPT: Adapting Large Audio Models to Aero-Engine Bearing Fault Diagnosis*. `arXiv:2412.01218`; `arXiv:2506.16225`.
