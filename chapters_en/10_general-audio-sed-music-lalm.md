# Chapter 10 · General Soundscapes, Sound Event Detection, Music Understanding, and LALM Evolution

🌐 [简体中文](../chapters/10_general-audio-sed-music-lalm.md) ｜ **English**

> **Vol.2 Opening and Skip-to-Delta Navigation**: This chapter opens *Vol.2 · General Audio Understanding, Paralinguistics, Omni Backbones, Acoustic Reasoning, and Interpretability*. It serves as the primary reference for general soundscape encoders (§10.1), weakly supervised frame-level sound event detection with `PSDS1 / PSDS2` (§10.2), `LAION-CLAP` cross-modal contrastive learning (§10.3), musical CQT/Chroma representations with `MERT / MuQ / Music-Flamingo` (§10.4), and early LALM evolution through `Qwen2-Audio` and `Audio Flamingo 2` (§10.5). Newer unified omni backbones such as `Audio Flamingo 3 / AF-Next` appear in dedicated Vol.2 chapters ahead.
>
> - **Vision and ViT Engineers**: Skim the 2D patching definitions in §10.1.2, then focus on `PaSST` Patchout and `Dasheng 1.2B` (§10.1.3), weakly supervised SED pooling gradients and `PSDS` blind spots (§10.2), the `CLAP` time-reversal counterexample (§10.3.3), and `LTU-AS / SALMONN` (§10.5.1).
> - **Speech and ASR Engineers**: Focus on `Whisper-AT`'s evidence that noise-robust encoders retain background sound (§10.1.3), Mel-spectrogram blindness to music (§10.4.1), and the `Qwen2-Audio` config specimen boundaries (§10.5.2).
> - **Reading Budget**: Quick scan **20 min** | Close read and mental checks **55 min** | Listening to 8 real clips and specimen walkthrough **20 min**.

Vol.1 focused on transcribing human speech accurately and attributing words to speakers. Faced with real-world sound, however, a pure speech stack treats sirens, rain on glass, piano harmony, and mechanical vibration as mere noise to strip away. Once a system enters smart-home monitoring, in-vehicle hazard alerting, music retrieval, or embodied robotics, an ASR-only pipeline outputs silence whenever nobody speaks. This chapter works step by step through one central tension: **when most audio lacks frame-level human labels and multiple sound sources sum linearly in air pressure, how can a model hear environmental events clearly, pinpoint start and end boundaries, parse musical structure, and feed both speech and non-speech cleanly into a language backbone?**

> **Minimal Operational Metrics Box (Full Protocols and Leaderboards in Vol.5 Evaluation Chapter)**
>
> - **Multi-Label Audio Tagging**: `mAP` ($\uparrow$, mean average precision) scores clip-level multi-label ranking, yet verifies only whether an event occurs somewhere in the clip without penalizing misaligned timestamps.
> - **Sound Event Detection (SED)**: `PSDS1` ($\uparrow$, Polyphonic Sound Detection Score 1) enforces tight boundary tolerances to evaluate temporal localization; `PSDS2` ($\uparrow$) relaxes timing boundaries while penalizing cross-class false alarms to evaluate source discrimination.
> - **Cross-Modal Retrieval and Open-Ended Understanding**: Audio-text retrieval reports `R@1 / R@5` ($\uparrow$). Open-ended QA benchmarks track `MMAU` ($\uparrow$, `arXiv:2410.19168`, 10,000 audio clips across 27 skills), shortcut-resistant `MMAU-Pro` ($\uparrow$, `arXiv:2508.13992`, 5,305 instances across 49 skills), and multi-hop `MMAR` ($\uparrow$, `arXiv:2505.13032`, 1,000 real audio-QA items).

### Core Chapter Symbols

| Symbol | Meaning and Engineering Intuition | First Seen |
|---|---|---|
| $N_F,\ N_T,\ N_{\mathrm{patch}}$ | Mel-spectrogram frequency patches, time patches, and total 2D patch count | §10.1.2 |
| $p_{t,c},\ \hat{y}_c,\ w_{t,c}$ | Frame-$t$ probability for class $c$, clip-aggregated score, and frame attention weight | §10.2.2 |
| $\rho_{\mathrm{DTC}},\ \rho_{\mathrm{GTC}},\ \alpha_{\mathrm{CT}},\ e_{\max}$ | PSDS detection tolerance, ground-truth tolerance, cross-trigger weight, and eFPR ceiling | §10.2.3 |
| $\hat{\mathbf{a}}_i,\ \hat{\mathbf{t}}_j,\ T_{\mathrm{temp}},\ \alpha_{\mathrm{aff}}$ | Unit audio embedding, unit text embedding, contrastive temperature, and AFF fusion gate | §10.3.2 |
| $f_k,\ b,\ Q_{\mathrm{cqt}},\ \mathbf{c}_{\mathrm{chr}}[\ell]$ | CQT bin-$k$ frequency, bins per octave, quality factor, and 12D chroma vector | §10.4.1 |
| $\mathbf{h}_{\mathrm{agg}},\ \beta_l,\ \alpha_{\mathrm{lora}},\ r_{\mathrm{lora}}$ | Layer-weighted hidden state, layer-$l$ weight, LoRA scale factor, and rank | §10.5.1 |

---

<a name="sec-10-1"></a>

## 10.1 Acoustic Differences Across Speech, Soundscapes, and Music and General Encoder Evolution

Before designing a general auditory encoder, listen to eight non-speech and composite soundscape clips from the bundled real-world benchmark `rb_t3`. All eight files are encoded as `48 kHz` mono Opus and strictly share `export_gain = 1.089788`, preserving true relative loudness rather than normalizing each file independently. Feed them to a standard ASR engine and it returns empty strings or hallucinated words, whereas human ears recognize their distinct acoustic textures within two seconds.

> **Blind-Listening Panel: Eight Real Soundscape, Musical, Bioacoustic, and Industrial Clips (`rb_t3`, Shared `export_gain = 1.089788`; Lower Volume Before Playback)**

| Audio Track (`48 kHz` Opus) | Duration | Acoustic Content and License Source | Spectral and Temporal Listening Focus |
|---|---:|---|---|
| [rb_t3_01.ogg](../assets/audio/real_bench/part1/rb_t3_01.ogg) | `4.01 s` | Stationary broadband natural rain (ESC-50, `CC0-1.0`) | Smooth noise-like broadband spectrum without clear pitch or harmonic ridges |
| [rb_t3_02.ogg](../assets/audio/real_bench/part1/rb_t3_02.ogg) | `4.01 s` | Narrowband frequency-modulated siren sweep (ESC-50, `CC0-1.0`) | Concentrated narrowband FM contour sweeping slowly across mid-high bands |
| [rb_t3_03.ogg](../assets/audio/real_bench/part1/rb_t3_03.ogg) | `4.01 s` | Restaurant and cafe crowd ambience (Public Domain) | Far-field reverberant voices blending into a continuous diffuse background |
| [rb_t3_04.ogg](../assets/audio/real_bench/part1/rb_t3_04.ogg) | `4.01 s` | Acoustic grand piano arpeggios (Bach BWV 846, `CC0-1.0`) | Equal-temperament harmonic clusters with polyphonic bass and treble sustain |
| [rb_t3_05.ogg](../assets/audio/real_bench/part1/rb_t3_05.ogg) | `4.01 s` | Ceramic hand-drum sharp percussion (high-kurtosis, `CC0-1.0`) | Millisecond-steep onset impulses and fast decay demanding fine time resolution |
| [rb_t3_06.ogg](../assets/audio/real_bench/part1/rb_t3_06.ogg) | `4.01 s` | Wild nightingale high-frequency birdsong (`4–8 kHz`, `CC0-1.0`) | Fast FM chirps concentrated well above standard speech formant bands |
| [rb_t3_07.ogg](../assets/audio/real_bench/part1/rb_t3_07.ogg) | `4.61 s` | Industrial bearing healthy vs outer-race fault impacts (CWRU) | Periodic high-frequency impact envelopes buried in rotating broadband noise |
| [rb_t3_08.ogg](../assets/audio/real_bench/part1/rb_t3_08.ogg) | `4.51 s` | Real dual-event scene (dog bark + mechanical keyboard, `CC0-1.0`) | Two unrelated sources overlapping linearly in one window needing joint localization |

<a name="sec-10-1-1"></a>

### 10.1.1 Three-Way Physical Divergence Across Speech, Environmental Sound, and Music

Self-supervised speech models such as `HuBERT` and `WavLM` excel at human dialogue, yet their representations degrade sharply on those eight tracks. The gap does not stem from parameter count alone. Speech, environmental sound, and music diverge along **three physical axes of sound production**.

The first axis is **bandwidth and harmonic geometry**. Human vocal folds and vocal tracts concentrate linguistic cues between `80 Hz` and `4 kHz` via formants $F_1, F_2, F_3$, leaving higher bands mainly for fricatives and breathiness. By contrast, nightingale chirps (`rb_t3_06.ogg`) pack energy into `4–8 kHz`, and a concert grand piano (`rb_t3_04.ogg`) spans from a `27.5 Hz` fundamental past `16 kHz` overtones along exact geometric octave ratios. Carrying over `8 kHz` narrowband telephony filters or coarse low-frequency scales erases musical harmony and high-band bioacoustics.

The second axis is **time scale and stationarity**. Natural speech maintains a steady `3–5` syllables per second with `40–120 ms` phonemes, so a speech encoder can rely on one moderate receptive window. General soundscapes stretch much wider: drum hits (`rb_t3_05.ogg`) and mechanical key clicks (`rb_t3_08.ogg`) peak in `5–20 ms`, whereas rainfall (`rb_t3_01.ogg`) and cafe chatter (`rb_t3_03.ogg`) stay statistically stationary for tens of seconds. A single fixed window struggles to lock onto both millisecond transients and minute-long ambient context.

The third axis is **linear superposition versus visual occlusion**. In computer vision, foreground objects mostly occlude background pixels, making pixel ownership roughly mutually exclusive. Acoustic waves obey linear pressure superposition: a microphone diaphragm records the sum $x(t) = \sum_m s_m(t)$ at every instant. When a dog barks over typing (`rb_t3_08.ogg`) or left-hand bass overlaps right-hand treble (`rb_t3_04.ogg`), multiple events pass through the exact same time-frequency cells. Audio is therefore inherently **multi-label, polyphonic, and non-exclusive**.

| Acoustic Axis | Human Speech | Environmental Sound | Music |
|---|---|---|---|
| **Core Band and Structure** | `80 Hz–4 kHz` formants and pitch contours; light `4–8 kHz` fricatives | Ultra-wide (infrasound to `> 16 kHz`): broadband noise, FM sweeps, impacts | Full-band strict harmonic clusters on equal-temperament log spacing |
| **Typical Time Scales** | `40–120 ms` phonemes, `3–5 Hz` syllables, multi-second turns | Extreme span: `5–20 ms` key clicks up to multi-minute rain or traffic | Millisecond attacks, sub-second beat grids, multi-minute song sections |
| **Multi-Source Mixing** | Mostly single dominant talker with occasional short overlaps | Strong polyphonic mixing; brief transients buried in steady noise floors | Structured polyphony and counterpoint with simultaneous resonant tones |
| **Dominant Label Granularity** | Word transcripts and forced-alignment timestamps | Mostly 10 s clip-level weak tags; frame-level strong labels are scarce | Symbolic scores, chord sequences, beat markers, and global style tags |

Before unpacking individual encoders, event detectors, and multimodal alignment recipes, Figure 10-ARCH-1 lays out the system landscape across four architectural paths: dual-tower global matching (`CLAP`), sequence-preserving LLM adapters (`SALMONN / Qwen2-Audio`), long-window unified backbones (`Audio Flamingo 3`, detailed later in Vol.2), and specialized paralinguistic or low-rate open encoders (`Emotion2Vec / MiDashengLM`).

![Figure 10-ARCH-1: Four architectural routes for general audio understanding and paralinguistics (CLAP, SALMONN/Qwen2-Audio, Audio Flamingo 3, and Emotion2Vec/MiDashengLM)](../figures_en/svg/svg_arch_ch07_lalm_clap_af3_emotion2vec.svg)

*Figure 10-ARCH-1 maps the four main system backbones: `CLAP` dual-tower global contrastive matching on the far left, `SALMONN / Qwen2-Audio` sequence-preserving LLM adapters at center-left, `Audio Flamingo 3` single-tower long-window scaling at center-right, and `Emotion2Vec / MiDashengLM` specialized paralinguistic and 5 Hz open stacks on the right.*

<a name="sec-10-1-2"></a>

### 10.1.2 From `PANNs` and `AST` to `PaSST` and `HTSAT`: Breaking the Quadratic Spectrogram Wall

The earliest general audio encoders treated a log-Mel spectrogram as a single-channel grayscale image and applied standard 2D convolutional networks. **`PANNs`** (Kong et al., `arXiv:1912.10211`) established `CNN14` on `AudioSet` as an enduring industrial baseline and a standard feature extractor for the generative metric `FAD-PANNs`. Yet local 2D kernels struggle to connect two related sounds separated by several seconds—such as a handbrake click followed by a slamming car door—within one shallow block.

To enable global time-frequency attention, **`AST` (Audio Spectrogram Transformer, `arXiv:2104.01778`)** adapted ViT/DeiT directly to audio. It splits a `128`-bin Mel spectrogram into overlapping `16×16` patches with stride `10`, interpolating ImageNet 2D positional embeddings onto the rectangular frequency-time grid. For an $F \times T$ spectrogram with patch size $P$ and stride $S$, patch count and self-attention cost scale quadratically:

$$
N_F = \left\lfloor\frac{F - P}{S}\right\rfloor + 1, \qquad
N_T = \left\lfloor\frac{T - P}{S}\right\rfloor + 1, \qquad
N_{\mathrm{patch}} = N_F \cdot N_T, \qquad
\mathcal{C}_{\mathrm{attn}} = O\!\bigl(N_{\mathrm{patch}}^2 \, d\bigr) \tag{10-1}
$$

Here, $F$ and $T$ are Mel frequency bins and time frames, $P$ is patch width, $S$ is patch stride, $N_F$ and $N_T$ are frequency and time patch counts, $N_{\mathrm{patch}}$ is total patch count, and $d$ is hidden width. **Quick memory-wall check**: a standard `10 s` clip (`10 ms` hop giving $T = 1{,}000$ frames and $F = 128$ bins) with $P = 16, S = 10$ yields $N_F = \lfloor 112/10 \rfloor + 1 = \mathbf{12}$ and $N_T = \lfloor 984/10 \rfloor + 1 = \mathbf{99}$. Total tokens hit $N_{\mathrm{patch}} = 12 \times 99 = \mathbf{1{,}188}$—six times the `196` patches of a `224×224` image. Because attention scales with $N_{\mathrm{patch}}^2$, each head builds a `1.41M`-entry attention matrix, creating severe compute cost and small-data overfitting.

Two subsequent designs broke this wall via **disentangled structured dropout** and **hierarchical shifted windows**. **`PaSST`** (Koutini et al., `arXiv:2110.05069`) separated frequency positional encoding $\mathbf{p}_f$ from time encoding $\mathbf{p}_t$ because spectrogram axes carry distinct physics. Crucially, it introduced **structured Patchout** during training—dropping $k_f$ entire frequency rows and $k_t$ entire time columns of patches—which simultaneously regularizes better than SpecAugment and shrinks quadratic attention compute by the square of the kept fraction:

$$
\rho_{\mathrm{keep}} = \left(1 - \frac{k_f}{N_F}\right)\left(1 - \frac{k_t}{N_T}\right), \qquad
\frac{\mathcal{C}_{\mathrm{PaSST}}}{\mathcal{C}_{\mathrm{AST}}} \approx \rho_{\mathrm{keep}}^2 \tag{10-2}
$$

Here, $k_f$ and $k_t$ are dropped frequency rows and time columns during training, $\rho_{\mathrm{keep}}$ is the kept patch fraction, and $\mathcal{C}_{\mathrm{PaSST}}/\mathcal{C}_{\mathrm{AST}}$ is the relative self-attention cost. Dropping `30%` along both axes leaves $\rho_{\mathrm{keep}} = 0.7 \times 0.7 = 0.49$, cutting quadratic attention compute to $0.49^2 \approx \mathbf{24\%}$ (over `4×` faster) while beating `AST` on `AudioSet`. Meanwhile, **`HTSAT`** (Chen et al., ICASSP 2022) brought `Swin Transformer`'s four-stage hierarchical shifted windows to spectrograms, merging patches stage by stage for linear scaling and adding a `Token-Semantic` conv head that outputs readable frame-level event maps from clip labels alone—making it the go-to audio tower inside `LAION-CLAP`.

<a name="sec-10-1-3"></a>

### 10.1.3 General Audio Self-Supervised Encoders and the `Whisper-AT` Finding

Supervised audio pretraining hits a ceiling because environmental sound categories span thousands of long-tail classes. Between 2022 and 2025, self-supervised audio encoders surpassed pure supervised models along two paths: **iterative discrete semantic distillation** and **high-ratio masked autoencoding (MAE)**.

**`BEATs`** (Chen et al., `arXiv:2212.09058`) rejected pixel-level spectrogram reconstruction because noisy high-frequency textures rarely carry semantic meaning. Instead, it ran a three-round bootstrap loop (Iter1–Iter3): map audio through a random-projection tokenizer, train an encoder via masked discrete prediction, and then use the trained encoder to distill a sharper semantic tokenizer for the next round. That discrete codebook evolved from raw acoustics to sound semantics, making `BEATs` the standard non-speech branch in dual-tower models like `SALMONN`. For fine frame timing and edge efficiency, **`ATST`** (Li & Li, IEEE/ACM TASLP 2024) sharpened `40 ms` representations via teacher-student view cropping (`ATST-Clip / ATST-Frame`), while **`CED`** (Dinkel et al., ICASSP 2024) distilled large teacher ensembles into compact ViTs for fast inference.

A second lineage scaled spectrogram `MAE` to massive efficiency and hundreds of thousands of hours. **`EAT`** (Chen et al., `arXiv:2401.03497`) applied `80%` inverse block masking—passing only the `20%` visible patches into the encoder—and introduced **UFO (Utterance-Frame Objective)** online teacher-student distillation, regressing both global utterance embeddings and masked local frames simultaneously:

$$
\mathcal{L}_{\mathrm{UFO}} = \left\lVert \mathbf{h}_{\mathrm{cls}}^{\mathrm{stu}} - \bar{\mathbf{h}}^{\mathrm{tea}} \right\rVert_2^2
+ \frac{\lambda_{\mathrm{frm}}}{\lvert\mathcal{M}\rvert}\sum_{m \in \mathcal{M}} \left\lVert \hat{\mathbf{h}}_{m}^{\mathrm{stu}} - \mathbf{h}_{m}^{\mathrm{tea}} \right\rVert_2^2 \tag{10-3}
$$

Here, $\mathbf{h}_{\mathrm{cls}}^{\mathrm{stu}}$ is the student clip embedding, $\bar{\mathbf{h}}^{\mathrm{tea}}$ is the layer-averaged EMA teacher clip embedding, $\mathcal{M}$ is the masked patch index set, $\hat{\mathbf{h}}_m^{\mathrm{stu}}$ and $\mathbf{h}_m^{\mathrm{tea}}$ are local student reconstructions and teacher targets, and $\lambda_{\mathrm{frm}}$ weights frame-level distillation. Setting $\lambda_{\mathrm{frm}} = 0$ collapses training to coarse clip tagging, while keeping it active secures both fast convergence and crisp temporal resolution.

Building on this paradigm, **`Xiaomi Dasheng`** (Dinkel et al., `arXiv:2406.06992`) scaled pure masked audio autoencoding to `1.2B` parameters across **`272,356 h`** of speech, music, and environmental sound. As shown in Figure PF-88, `Dasheng` groups every `4` frames (`40 ms`, `25 Hz`) of a `64`-bin Mel spectrogram into full-frequency vertical strips, masks `75%` of strips, feeds only visible strips into the encoder, and reconstructs the masked strips through a lightweight decoder. Slicing vertically across all frequencies preserves exact alignment between low fundamentals and high overtones within each frame, laying the foundation for **`MiDashengLM`** (`arXiv:2508.03983`), which pairs `Dasheng` with rich audio captions rather than ASR transcripts alone.

![Figure PF-88: Original Xiaomi Dasheng masked audio autoencoder architecture diagram (CC BY 4.0, from arXiv:2406.06992 Fig. 2)](../figures/papers/tier1/PF-88.png)

*Figure PF-88 shows Xiaomi Dasheng's pretraining and evaluation flow (Dinkel et al., 2024, `arXiv:2406.06992` Fig. 2, CC BY 4.0). On the left, 64-bin Mel spectrograms pass through `Chunkify` into 4-frame (`25 Hz`) vertical strips, add positional encodings `P1..P6`, and mask 75% of strips so only visible tokens (`V1, V4`) enter `DASHENG` with a dashed `Decoder` reconstruction path. At evaluation time, the decoder is dropped and frozen features drive `k-NN` or linear probes on `HEAR`.*

> **Counterintuitive Finding: `Whisper-AT` (`arXiv:2307.03183`) — Do Noise-Robust ASR Encoders Erase Background Sound?**
>
> Many engineers assume that a model like `Whisper`, which transcribes speech cleanly inside loud noise, filters sirens, music, and rain to zero in its early layers. Layer-wise linear probing by Gong et al. proved the exact opposite: **`Whisper` does not erase background sound early; it first classifies and encodes the background acoustic class inside intermediate layers, then conditions on that representation to separate speech in deeper layers**. Because background semantics remain intact across `Whisper`'s hidden layers, **`Whisper-AT`** freezes the entire backbone and attaches a lightweight time-and-layer transformer (`TL-TR`) costing under **`1%`** extra compute, emitting `AudioSet` 527-class tags in the same single forward pass as ASR. This discovery directly inspired multi-layer `Whisper` reuse in `LTU-AS` and `Qwen2-Audio`.

| General Audio Encoder | Core Architectural Mechanism | Pretraining Regime and Scale | Strengths and Practical Limits |
|---|---|---|---|
| **`PANNs CNN14`** (`arXiv:1912.10211`) | 2D CNN + global time-frequency pooling | Supervised on AudioSet | Fast lightweight baseline and `FAD` extractor; weak long-range context |
| **`AST`** (`arXiv:2104.01778`) | ViT `16×16` overlapping patches + 2D interpolation | ImageNet transfer + AudioSet | Pioneered global spectrogram attention; $O(N_{\mathrm{patch}}^2)$ memory wall |
| **`PaSST`** (`arXiv:2110.05069`) | Disentangled freq/time PE + structured Patchout | Supervised on AudioSet | Cuts attention compute `~4×` and curbs overfitting; still label-bound |
| **`HTSAT`** (ICASSP 2022) | 4-stage Swin shifted windows + Token-Semantic | Supervised on AudioSet | Linear scaling with built-in frame activation maps; standard `CLAP` base |
| **`BEATs`** (`arXiv:2212.09058`) | 3-round iterative discrete tokenizer distillation | Unlabeled SSL on AudioSet | Strong non-speech semantics; paired with Whisper; multi-round pretraining |
| **`ATST` / `CED`** (TASLP / ICASSP 2024) | Frame teacher-student crops / ensemble distillation | AudioSet SSL / ensemble distill | `ATST-Frame` leads weakly supervised SED; `CED` targets low latency |
| **`EAT`** (`arXiv:2401.03497`) | 80% inverse block mask + UFO clip/frame loss | Unlabeled SSL on AudioSet | High pretraining efficiency balancing clip tagging and frame timing |
| **`Dasheng 1.2B`** (`arXiv:2406.06992`) | `25 Hz` full-band vertical strips, 75% mask MAE | `272,356 h` speech + music + SFX | General-domain scaling anchor; needs downstream head or LLM adapter |

Encoders turn raw sound into rich frame sequences, yet human annotators almost never label millions of clips to `0.1 s` precision—most datasets carry only coarse 10-second clip tags. Training a model to pinpoint exact onset and offset times from clip-level labels alone is the central challenge of sound event detection.

---

<a name="sec-10-2"></a>

## 10.2 Multi-Label Tagging, Weakly Supervised Frame-Level SED, and `PSDS1 / PSDS2`

<a name="sec-10-2-1"></a>

### 10.2.1 The Weak-to-Strong Annotation Gap and Multiple Instance Learning (MIL)

Sound Event Detection (SED) outputs a frame-level probability trajectory $p_{t,c} \in [0, 1]$ for every class $c \in \{1,\dots,C\}$, then applies thresholding and median filtering to emit timestamped event spans `(class, t_start, t_end)`. Because manual frame-level boxing is prohibitively slow, public SED corpora split into weak, strong, and hybrid camps:

- **`AudioSet`** (Gemmeke et al., ICASSP 2017): Contains **`2,084,320`** ten-second clips across **`632`** ontology classes (`527` in the standard benchmark), but provides only clip-level weak labels with substantial missing-label noise.
- **`FSD50K`** (`arXiv:2010.00475`): Offers `51,197` openly licensed clips (`108.3 h`) over `200` classes with cleaner human verification, yet still lacks start and end timestamps.
- **`AudioSet-Strong`** (`arXiv:2105.07031`): Adds `0.1 s`-resolution strong onset/offset boxes and explicit negatives on roughly **`103k` training and `17k` evaluation clips**, showing that mixing even modest strong supervision lifts temporal precision sharply.
- **`DESED`** (DCASE Domestic Environment Sound Event Detection): Combines synthetic strongly labeled clips, real weakly labeled clips, and unlabeled real recordings across `10` household classes (alarms, vacuums, dog barks, running water, dishes), serving as the primary testbed for weakly and semi-supervised SED.

When training data supplies only clip-level multi-label ground truth $y_c \in \{0, 1\}$, weakly supervised SED becomes **Multiple Instance Learning (MIL)**. Each clip is a "bag" and its $T$ frames are "instances." If $y_c = 0$, every frame should approach `0`. If $y_c = 1$, at least one contiguous span truly contains class $c$ while surrounding background frames should stay `0`. Everything hinges on the **temporal pooling operator $\hat{y}_c = \mathcal{P}(p_{1,c}, \dots, p_{T,c})$**, because its backward gradient distribution determines whether the network learns sharp event boundaries.

Lower your volume first and audition the bundled polyphonic multi-label clip [ch07_scene_rain_plus_chime.wav](../codes/chapters/ch07/audio/ch07_scene_rain_plus_chime.wav) (`16 kHz` WAV, `2.40 s`, `-19.64 dBFS` RMS, shared export gain `0.55`). Steady broadband rainfall overlaps Bach piano chords continuously, illustrating why clip-level co-occurrence tags cannot substitute for frame-level boundaries.

<a name="sec-10-2-2"></a>

### 10.2.2 Four Temporal Pooling Operators and Gradient Focusing

The two naive extremes—**mean pooling** $\hat{y}_c = \frac{1}{T}\sum_t p_{t,c}$ and **max pooling** $\hat{y}_c = \max_t p_{t,c}$—both break localization for opposite reasons. Mean pooling spreads the positive loss gradient $1/T$ evenly over all frames, pushing silent background frames upward to inflate the clip average and smearing boundaries across the entire recording. Max pooling routes `100%` of the gradient to the **single highest-scoring frame**; on a `2 s` event spanning `100` frames, the other `99` frames get zero positive signal, so the detector collapses into a one-millisecond spike.

Production SED systems rely on intermediate operators—**linear Softmax pooling** and **attention pooling** (alongside exponential Softmax and learnable-sharpness AutoPool):

$$
\begin{aligned}
\hat{y}_c^{\mathrm{lin}} &= \frac{\sum_{t=1}^{T} p_{t,c}^{2}}{\sum_{t=1}^{T} p_{t,c} + \epsilon}, \qquad
\hat{y}_c^{\mathrm{exp}} = \frac{\sum_{t=1}^{T} p_{t,c}\,\exp(p_{t,c})}{\sum_{t=1}^{T} \exp(p_{t,c})}, \\
\hat{y}_c^{\mathrm{att}} &= \frac{\sum_{t=1}^{T} w_{t,c}\, p_{t,c}}{\sum_{t=1}^{T} w_{t,c} + \epsilon}, \qquad
w_{t,c} = \mathrm{sigmoid}\!\bigl(g_c(\mathbf{h}_t)\bigr)\ \text{or}\ \mathrm{softmax}_t\!\bigl(g_c(\mathbf{h}_t)\bigr)
\end{aligned} \tag{10-4}
$$

Here, $p_{t,c} \in [0, 1]$ is frame-$t$ probability for class $c$, $T$ is total frame count, $\epsilon$ prevents division by zero, and $w_{t,c} > 0$ is an auxiliary attention weight from branch $g_c(\mathbf{h}_t)$. Linear Softmax pooling uses $p_{t,c}$ itself as its own weight, adding zero parameters while achieving **adaptive gradient focusing**: confident event frames earn stronger positive gradients, whereas low-probability silence frames shrink automatically. Both linear and exponential Softmax reduce identically to $p$ when all frames equal $p$, and linear Softmax yields `1.0` (instead of $1/T$) when one frame equals `1` and all others equal `0`.

> **Quick Mental Check: Why Linear Softmax Localizes Better Than Mean Pooling**
>
> Consider a 4-frame clip with two candidate frame predictions for class $c$: smeared Group A `[0.5, 0.5, 0.0, 0.0]` and sharp Group B `[0.8, 0.2, 0.0, 0.0]`.
>
> - **Mean pooling**: Group A scores $(0.5 + 0.5)/4 = \mathbf{0.25}$ and Group B scores $(0.8 + 0.2)/4 = \mathbf{0.25}$. Both clips look identical, and every frame—including the `0.0` silence frames—receives the exact same positive gradient $1/4$.
> - **Linear Softmax pooling**: Group A gives $(0.25 + 0.25) / 1.0 = \mathbf{0.50}$, while Group B gives $(0.64 + 0.04) / 1.0 = \mathbf{0.68}$—a `+0.18` lead for the sharper peak. Better yet, the partial derivative on the `p = 0.8` frame scales with $2p - \hat{y} = 1.6 - 0.68 = +0.92$, while the derivative on the `p = 0.0` silent frame is $0 - 0.68 = -0.68$, actively pushing silent background frames down to carve clean boundaries.

<details>
<summary>Derivation: Sign Reversal in Linear Softmax Gradients and Mean Teacher Consistency</summary>

Let $S_1 = \sum_{t=1}^{T} p_{t,c}$ and $S_2 = \sum_{t=1}^{T} p_{t,c}^2$, so $\hat{y}_c^{\mathrm{lin}} = S_2 / S_1$. Differentiating with respect to any single frame $p_{k,c}$ yields:

$$
\frac{\partial \hat{y}_c^{\mathrm{lin}}}{\partial p_{k,c}} = \frac{2 p_{k,c} S_1 - S_2}{S_1^2} = \frac{2 p_{k,c} - \hat{y}_c^{\mathrm{lin}}}{S_1}
$$

The derivative is positive if and only if $p_{k,c} > \hat{y}_c^{\mathrm{lin}} / 2$, boosting active event frames. Whenever $p_{k,c} < \hat{y}_c^{\mathrm{lin}} / 2$, the derivative flips negative, so a positive clip-level loss actually **suppresses low-scoring silent frames** instead of smearing activity onto them.

In DCASE semi-supervised training, systems pair `ATST-Frame` with `Mean Teacher`: the student sees strongly perturbed spectrograms (Mixup, time shifts, FilterAugment) while the EMA teacher sees weakly perturbed inputs. Alongside weak clip BCE, a frame-level MSE consistency loss matches student and teacher frame curves, turning large unlabeled corpora into dense boundary supervision.

</details>

![Figure 10-SVG-1: Four-panel map of non-speech audio understanding covering three-way acoustic physics, weakly supervised SED PSDS1/2 vs mAP, music CQT/Chroma to MERT/MuQ, and four-stage LALM evolution](../figures_en/svg/svg_v3_v2_01_sed_music_lalm.svg)

*Figure 10-SVG-1 connects the chapter's four core pillars: top-left contrasts speech, environmental sound, and music physics; top-center shows how `PSDS1 / PSDS2` tolerance bands expose frame-level `mAP` fragmentation blind spots; top-right traces music representations from `CQT / Chroma` to `MERT / MuQ`; and the bottom panel outlines early LALM evolution from `LTU-AS` and `SALMONN` to `Qwen2-Audio` and native omni thinkers.*

<a name="sec-10-2-3"></a>

### 10.2.3 Event-Level `PSDS1` and `PSDS2` Anatomy and the Frame-Level `mAP` Blind Spot

Once a detector emits frame probabilities $p_{t,c}$, how should we judge real-world usefulness? Frame-level `mAP` and frame `F1` carry a structural blind spot: they compare isolated `0/1` time bins without checking whether a continuous siren broke into fragments or whether a vacuum was mistaken for a hair dryer.

**Polyphonic Sound Detection Score (`PSDS`, Bilen et al., ICASSP 2020; threshold-independent version in Ebbers et al., DCASE 2022)** closes this gap using four explicit physical tolerances to integrate effective true positive rate (TPR) against effective false positive rate (eFPR):

1. **Detection Tolerance Criterion (DTC, $\rho_{\mathrm{DTC}} \in (0, 1]$)**: Tests whether a predicted box is pure enough. Total overlap between that predicted box and all same-class ground-truth events, divided by the predicted box duration, must reach at least $\rho_{\mathrm{DTC}}$; otherwise the box counts as a false positive (FP).
2. **Ground-Truth Tolerance Criterion (GTC, $\rho_{\mathrm{GTC}} \in (0, 1]$)**: Tests whether a true event is covered well enough. Total overlap between all DTC-valid predictions and that true event, divided by the true event duration, must reach at least $\rho_{\mathrm{GTC}}$ to earn a true positive (TP).
3. **Cross-Trigger Tolerance (CTTC, $\rho_{\mathrm{CTTC}}$) and Penalty Weight ($\alpha_{\mathrm{CT}} \ge 0$)**: If a false-positive box overlaps another class's ground-truth box by at least $\rho_{\mathrm{CTTC}}$, it registers as a **Cross-Trigger (CT)** and inflates eFPR by $\alpha_{\mathrm{CT}}$.
4. **Class-Imbalance Variance Penalty ($\alpha_{\mathrm{ST}} \ge 0$) and eFPR Cap ($e_{\max}$)**: Subtracts $\alpha_{\mathrm{ST}}$ times the cross-class TPR standard deviation $\sigma_{\mathrm{TPR}}$ to penalize uneven per-class performance, then integrates over $e \in [0, e_{\max}]$ (`100` false alarms per hour by standard):

$$
\begin{aligned}
e_c^* &= e_{\mathrm{FP}, c} + \alpha_{\mathrm{CT}}\, \bar{e}_{\mathrm{CT}, c}, \qquad
r_{\mathrm{eff}}(e) = \max\!\bigl(0,\; \mu_{\mathrm{TPR}}(e) - \alpha_{\mathrm{ST}}\,\sigma_{\mathrm{TPR}}(e)\bigr), \\
\mathrm{PSDS} &= \frac{1}{e_{\max}}\int_{0}^{e_{\max}} r_{\mathrm{eff}}(e)\,\mathrm{d}e
\end{aligned} \tag{10-5}
$$

Here, $e_{\mathrm{FP},c}$ is class-$c$ hourly false-alarm rate, $\bar{e}_{\mathrm{CT},c}$ is average cross-trigger rate, $e_c^*$ is effective false-positive rate (eFPR), $\mu_{\mathrm{TPR}}(e)$ and $\sigma_{\mathrm{TPR}}(e)$ are mean and standard deviation of per-class TPR at eFPR level $e$, $r_{\mathrm{eff}}(e)$ is the variance-penalized effective TPR, and $e_{\max}$ is the integration ceiling. When all classes behave uniformly ($\sigma_{\mathrm{TPR}} = 0$) with zero cross-triggers, `PSDS` reduces to normalized partial macro-ROC area.

DCASE standardizes two complementary evaluation operating points:

| Evaluation Scenario | $\rho_{\mathrm{DTC}}$ | $\rho_{\mathrm{GTC}}$ | $\rho_{\mathrm{CTTC}}$ | $\alpha_{\mathrm{CT}}$ | $\alpha_{\mathrm{ST}}$ / $e_{\max}$ | Physical Evaluation Priority |
|---|---:|---:|---:|---:|---:|---|
| **`PSDS1`** (Timing-critical) | **`0.7`** | **`0.7`** | `—` | **`0.0`** | `1.0` / `100` | Enforces tight onset/offset boundaries and intact spans for live alerts and labeling |
| **`PSDS2`** (Class-critical) | `0.1` | `0.1` | **`0.3`** | **`0.5`** | `1.0` / `100` | Relaxes exact edges while heavily penalizing cross-class confusion for monitoring |

> **15-Second Counterexample: How Frame `mAP` Hides Fragmentation and Boundary Collapse**
>
> Suppose a true alarm lasts `[2.0, 4.0] s` (`2.0 s` total). Compare two flawed detectors: Model A emits four fragmented `0.3 s` bursts at `[2.1, 2.4]`, `[2.6, 2.9]`, `[3.1, 3.4]`, and `[3.6, 3.9] s`; Model B spills into surrounding silence with one wide box `[1.5, 4.5] s` (`3.0 s` total).
>
> - **Frame-level view**: Model A covers `1.2 s` total for `60%` frame recall and `100%` frame precision; Model B hits `100%` frame recall and `66.7%` frame precision. Both look respectable under frame metrics.
> - **`PSDS1` view ($\rho_{\mathrm{DTC}} = 0.7,\ \rho_{\mathrm{GTC}} = 0.7$)**: First, Model A's four fragments cover only `1.2 / 2.0 = 0.60 < 0.70` of the true span, failing GTC for **0 TP (total miss)**. Second, Model B's `3.0 s` box achieves only `2.0 / 3.0 = 0.667 < 0.70` purity, failing DTC right away for **1 FP and 0 TP**. Both models score identically zero under `PSDS1`.

Broadcasting a clip-level tagger uniformly across all frames produces an even steeper collapse. If a target sound occupies only `8` of `40` frames, broadcasting catches all `8` active frames yet turns all `32` silent frames into false alarms, crushing frame IoU and `F1`:

$$
\mathrm{IoU}_{\mathrm{frame}} = \frac{T_{\mathrm{pos}}}{T} = \frac{8}{40} = 0.20, \qquad
\mathrm{F1}_{\mathrm{frame}} = \frac{2 T_{\mathrm{pos}}}{T_{\mathrm{pos}} + T} = \frac{16}{48} \approx 0.33 \tag{10-6}
$$

Here, $T_{\mathrm{pos}}$ is the count of truly active event frames and $T$ is total clip length in frames. On polyphonic real clips like `rb_t3_08.ogg` (brief dog barks over intermittent key clicks), raising `PSDS1` requires tighter hop strides, tuned median filtering, and joint weak-plus-strong training.

Weakly supervised SED locates events inside a closed vocabulary, yet real environments constantly produce novel concepts absent from any fixed `527`-class list—such as "a rusty iron gate creaking in wind." Escaping fixed taxonomies requires aligning audio encoders directly with open natural language.

---

<a name="sec-10-3"></a>

## 10.3 Cross-Modal Contrastive Learning: `LAION-CLAP` and Global-Pooling Time Blindness

<a name="sec-10-3-1"></a>

### 10.3.1 From Closed Labels to `LAION-CLAP` Dual Towers and Multi-Resolution Fusion

The **Contrastive Language-Audio Pretraining (CLAP)** family—spanning original `CLAP` (Elizalde et al., `arXiv:2206.04769`), open large-scale **`LAION-CLAP`** (Wu et al., `arXiv:2211.06687`), and multi-million-pair **`MS-CLAP`** (`arXiv:2309.05767`)—replaces fixed $C$-way classifier heads with a shared unit hypersphere. An audio encoder and a text encoder (such as `RoBERTa`) map sound and natural language into the same space, unifying zero-shot classification, text-to-audio search, and audio-to-text retrieval into one cosine dot product.

As Figure PF-63 illustrates, `LAION-CLAP` cleared two persistent engineering bottlenecks. First, most public audio datasets offered dry keyword lists (`"dog, bark, outdoor"`) rather than fluent sentences—`AudioCaps` held roughly `46k` clips and `Clotho` (`arXiv:1910.09387`) only a few thousand. `LAION-CLAP` introduced **Keyword-to-Caption Augmentation**, using a language model to expand raw tags into natural descriptions and scale training to `LAION-Audio-630K`. Second, real clips vary wildly in duration: cropping the first 10 seconds discards late events, while uniformly downsampling blurs sharp transients. Figure PF-63 splits inputs cleanly by length: clips with $T \le 10\ \mathrm{s}$ repeat and zero-pad to `10 s`, whereas clips with $T > 10\ \mathrm{s}$ extract **`3` local `10 s` slices** alongside **one globally downsampled `10 s` overview**, merging both streams early inside the audio backbone through **Attention Feature Fusion (AFF)**.

![Figure PF-63: Original LAION-CLAP contrastive pretraining, keyword-to-caption augmentation, and multi-resolution feature fusion diagram (CC BY 4.0, from arXiv:2211.06687 Fig. 1)](../figures/papers/tier1/PF-63.png)

*Figure PF-63 shows the full LAION-CLAP training and inference workflow (Wu et al., 2022, `arXiv:2211.06687` Fig. 1, CC BY 4.0): top-left routes short clips through `Repeat + Pad` and long clips through `3 x 10-sec + 10-sec downsample`, fusing them via `Merge Conv2D` and `Attention Feature Fusion`; top-right expands tags with `Keyword-to-Caption Augmentation` to compute the $n \times n$ symmetric similarity matrix; bottom panels illustrate zero-shot prompt matching and supervised linear probing.*

<a name="sec-10-3-2"></a>

### 10.3.2 Temperature-Scaled Symmetric InfoNCE, Tangential Gradients, and AFF Equations

Consider a minibatch of $B$ matched audio-text pairs projected and $L_2$-normalized onto the unit sphere as $\hat{\mathbf{a}}_i, \hat{\mathbf{t}}_j \in \mathbb{S}^{d-1}$. Symmetric contrastive training divides pairwise cosine similarities $S_{ij} = \hat{\mathbf{a}}_i^\top \hat{\mathbf{t}}_j$ by a learnable temperature $T_{\mathrm{temp}}$ to sharpen small margins, then averages row-wise audio-to-text and column-wise text-to-audio cross-entropy:

$$
\begin{aligned}
\hat{\mathbf{a}}_i &= \frac{\mathbf{a}_i}{\lVert\mathbf{a}_i\rVert_2}, \qquad
\hat{\mathbf{t}}_j = \frac{\mathbf{t}_j}{\lVert\mathbf{t}_j\rVert_2}, \qquad
L_{ij} = \frac{\hat{\mathbf{a}}_i^\top \hat{\mathbf{t}}_j}{T_{\mathrm{temp}}}, \\
\mathcal{L}_{\mathrm{CLAP}} &= -\frac{1}{2B}\sum_{i=1}^{B}\left(
\ln\frac{\exp(L_{ii})}{\sum_{k=1}^{B}\exp(L_{ik})}
+ \ln\frac{\exp(L_{ii})}{\sum_{k=1}^{B}\exp(L_{ki})}
\right)
\end{aligned} \tag{10-7}
$$

Here, $\hat{\mathbf{a}}_i$ and $\hat{\mathbf{t}}_j$ are unit-norm embeddings, $L_{ij}$ is the scaled logit, $T_{\mathrm{temp}} > 0$ is the learnable temperature (settling near `0.07`), and $B$ is batch size. Degenerate check: when all vectors are mutually orthogonal ($S_{ij} \equiv 0$), every numerator equals `1` and every denominator equals $B$, so the loss equals the uniform guessing entropy $\ln B$ exactly.

**Quick temperature check**: take $B = 2$ with positive cosine `0.8` and hard-negative cosine `0.6` (margin `0.2`). Without scaling ($T_{\mathrm{temp}} = 1.0$), positive probability is only $e^{0.2}/(1+e^{0.2}) \approx \mathbf{55\%}$—barely above a coin flip. Dropping $T_{\mathrm{temp}}$ to `0.1` multiplies the margin `10×` to `2.0`, lifting positive probability to $e^{2}/(1+e^{2}) \approx \mathbf{88\%}$. Two implementation rules follow directly: first, backpropagating through $L_2$ normalization projects gradients strictly tangent to the hypersphere, rotating directions without wasting steps on vector length; second, once positive pairs beat batch averages, the loss derivative with respect to $T_{\mathrm{temp}}$ stays strictly positive, driving $T_{\mathrm{temp}} \to 0$. Implementations therefore **must clamp $\ln(1/T_{\mathrm{temp}})$** (commonly at $\ln 100$, enforcing $T_{\mathrm{temp}} \ge 0.01$) to prevent Softmax overflow.

For clips exceeding `10 s` in Figure PF-63, let $\mathbf{X}_{\mathrm{loc}}$ be the stacked local-slice feature map and $\mathbf{X}_{\mathrm{glob}}$ be the globally downsampled map. Attention Feature Fusion combines local pointwise context and global average-pooled context into an elementwise gate $\alpha_{\mathrm{aff}} \in (0, 1)$:

$$
\alpha_{\mathrm{aff}} = \sigma_{\mathrm{sig}}\!\Bigl(\mathcal{B}_{\mathrm{loc}}(\mathbf{X}_{\mathrm{loc}} + \mathbf{X}_{\mathrm{glob}}) + \mathcal{B}_{\mathrm{glob}}(\mathbf{X}_{\mathrm{loc}} + \mathbf{X}_{\mathrm{glob}})\Bigr), \qquad
\mathbf{X}_{\mathrm{fused}} = \alpha_{\mathrm{aff}} \odot \mathbf{X}_{\mathrm{loc}} + (1 - \alpha_{\mathrm{aff}}) \odot \mathbf{X}_{\mathrm{glob}} \tag{10-8}
$$

Here, $\sigma_{\mathrm{sig}}(\cdot)$ is the Sigmoid gate, $\mathcal{B}_{\mathrm{loc}}$ is the local pointwise conv branch, $\mathcal{B}_{\mathrm{glob}}$ is the global-average-pooled conv branch, and $\odot$ denotes Hadamard multiplication. As $\alpha_{\mathrm{aff}} \to 1$, fusion favors sharp local transients; as $\alpha_{\mathrm{aff}} \to 0$, it leans on macro background ambience—all inside one fixed-shape forward graph.

<details>
<summary>Derivation: 73× Hard-Negative Repulsion Focus and Temperature Lower-Bound Clamp</summary>

Inside batch InfoNCE, the relative repulsion weight on two negatives $j$ and $k$ equals $\exp\bigl((S_{ij} - S_{ik}) / T_{\mathrm{temp}}\bigr)$. At `CLAP`'s typical steady temperature $T_{\mathrm{temp}} = 0.07$, a confusable hard negative ($S_{ij} = 0.35$, e.g., siren vs alarm) receives $\exp(0.30 / 0.07) \approx \mathbf{73\times}$ stronger repulsion than an easy negative ($S_{ik} = 0.05$, e.g., siren vs piano).

Differentiating with respect to temperature $T_{\mathrm{temp}}$ yields:

$$
\frac{\partial \mathcal{L}_{\mathrm{CLAP}}}{\partial T_{\mathrm{temp}}} = \frac{1}{B T_{\mathrm{temp}}^2}\sum_{i=1}^{B}\left(S_{ii} - \frac{1}{2}\mathbb{E}_{P^{(a\to t)}_i}[S_{ij}] - \frac{1}{2}\mathbb{E}_{P^{(t\to a)}_i}[S_{ji}]\right)
$$

Once training progresses past early warmup, true pairs beat posterior-weighted averages so this derivative stays strictly positive; without clamping $\ln(1/T_{\mathrm{temp}})$, gradient descent drives $T_{\mathrm{temp}} \to 0^+$ and triggers Softmax overflow.

</details>

![Figure 35: CLAP in-batch audio-text cosine similarity matrix and InfoNCE temperature-gradient behavior across mid and late training](../figures_en/fig35_ch07_clap_infonce_matrix.png)

*Figure 35 highlights decision-shaping hard-negative pairs (rain/footsteps, dog bark/siren) inside red boxes on the left, while the right curves show hard-negative gradient force peaking near $T_{\mathrm{temp}} \approx 0.12$ mid-training before flattening near `0.07` at convergence.*

<a name="sec-10-3-3"></a>

### 10.3.3 Time-Reversal Invariance in Global Temporal Pooling

Despite strong zero-shot retrieval and tagging accuracy, `LAION-CLAP` suffers from one structural blind spot: **final global average pooling collapses a frame sequence into a single vector, erasing chronological order completely**. Take two recordings containing the exact same frame set in reversed order—such as "shattering glass followed by a gasp" versus "a gasp followed by shattering glass." Because vector addition is commutative, their pooled embeddings are mathematically identical:

$$
\bar{\mathbf{a}}_{A\to B} = \frac{1}{T}\sum_{t=1}^{T}\mathbf{a}_{A\to B}[t]
= \frac{1}{T}\sum_{t=1}^{T}\mathbf{a}_{B\to A}[t] = \bar{\mathbf{a}}_{B\to A}, \qquad
\cos\!\bigl(\bar{\mathbf{a}}_{A\to B},\, \bar{\mathbf{a}}_{B\to A}\bigr) = 1.0 \tag{10-9}
$$

Here, $\mathbf{a}_{A\to B}[t]$ and $\mathbf{a}_{B\to A}[t]$ are frame-$t$ encoder states for the forward and reversed clips across $T$ frames. **10-second integer check**: let Clip 1 emit `(2, 0)` then `(0, 2)`, and let Clip 2 emit `(0, 2)` then `(2, 0)`. Global mean pooling maps both clips to **`(1, 1)`** with exact cosine **`1.0`**, so no text query can tell cause from effect. Preserving temporal order as flattened sequences `(2, 0, 0, 2)` and `(0, 2, 2, 0)` drops their dot product to **`0`**—completely orthogonal. That is why causal audio QA cannot rely on one pooled `CLAP` vector and must feed order-preserving frame sequences into a language model.

Lower your volume first and audition the bundled temporal-order pair [ch07_temporal_order_ab_vs_ba.wav](../codes/chapters/ch07/audio/ch07_temporal_order_ab_vs_ba.wav) (`16 kHz` WAV, `2.40 s`, `-18.28 dBFS` RMS, shared export gain `0.55`). Its first half plays male-then-female speech (`A → B`) and its second half flips to female-then-male (`B → A`), making the order unmistakable by ear yet indistinguishable under global mean pooling.

Before moving to general audio language models, however, we need to examine the acoustic domain with the strictest frequency geometry and temporal-grid demands of all: music understanding.

---

<a name="sec-10-4"></a>

## 10.4 Music Representations, Harmonic Understanding, and Three Physical Blind Spots

<a name="sec-10-4-1"></a>

### 10.4.1 Why Mel Spectrograms Go Blind on Music: Constant-Q Transform (CQT) and 12D Chroma

Passing a standard `16 kHz` speech Mel spectrogram into a model to classify piano chords (`rb_t3_04.ogg`, Bach BWV 846) or detect a three-semitone key shift yields poor accuracy. The culprit is **frequency-scale geometry**. Western twelve-tone equal temperament spaces adjacent semitones by the constant irrational ratio $2^{1/12} \approx 1.0595$, doubling frequency every octave along a pure logarithmic grid. Standard STFT bins, however, sit at fixed linear spacing $\Delta f = f_s / N_{\mathrm{fft}}$: at `44.1 kHz` with $N_{\mathrm{fft}} = 2048$, $\Delta f \approx 21.5\ \mathrm{Hz}$. Below middle C, cello notes `C2 = 65.4 Hz` and `C#2 = 69.3 Hz` sit just **`3.9 Hz`** apart—far narrower than one `21.5 Hz` bin—so both notes blur into the same STFT cell. Because the Mel scale stays nearly linear below `1,000 Hz`, it cannot rescue bass semitone resolution either.

Music Information Retrieval (MIR) solves this geometrically via the **Constant-Q Transform (CQT)**. Rather than applying one fixed window across all frequencies, CQT places center frequencies $f_k$ on a geometric grid while keeping the quality factor $Q_{\mathrm{cqt}} = f_k / \Delta f_k$ constant. Low notes automatically use longer windows for razor-sharp pitch resolution, whereas high notes use shorter windows for crisp attack timing:

$$
f_k = f_{\min}\, 2^{k/b}, \qquad
Q_{\mathrm{cqt}} = \frac{1}{2^{1/b} - 1}, \qquad
N_k = \left\lceil Q_{\mathrm{cqt}}\,\frac{f_s}{f_k} \right\rceil \tag{10-10}
$$

Here, $f_{\min}$ is the lowest reference pitch (often `C1 ≈ 32.7 Hz`), $b$ is bins per octave (`12` for semitones, or `24`/`36` for fine intonation), $Q_{\mathrm{cqt}}$ is the constant quality factor, and $N_k$ is the adaptive window length in samples for bin $k$.

**Quick plug-in intuition**: at semitone resolution $b = 12$, Equation `(10-10)` gives $Q_{\mathrm{cqt}} = 1 / (2^{1/12} - 1) \approx \mathbf{16.8172}$. At $f_s = 16\ \mathrm{kHz}$, bass `A2 = 110 Hz` requires $N_k = \lceil 16.8172 \times 16000 / 110 \rceil = \mathbf{2{,}447}$ samples (roughly `153 ms`; approximating $Q_{\mathrm{cqt}} \approx 16.8$ gives `2,444`), keeping bandwidth at `6.5 Hz` to split adjacent bass semitones cleanly. Two octaves higher at `A4 = 440 Hz`, the window shrinks to **`1/4`** its length—exactly **`612`** samples (about `38 ms`, or `611` using `16.8`)—catching fast arpeggio attacks cleanly. Better still, transposing a piece by $m$ semitones becomes a **rigid shift $k \mapsto k + m$** along the CQT frequency axis, giving convolutional kernels built-in transposition equivariance.

For chord recognition and key tracking, notes sharing a pitch name across octaves (`C2, C3, C4, C5`) play equivalent harmonic roles. Folding CQT magnitudes modulo `12` across all $O$ octaves onto a single pitch-class circle produces the **12-dimensional Chroma vector** $\mathbf{c}_{\mathrm{chr}}[\ell] \in \mathbb{R}^{12}$:

$$
c_{\mathrm{chr}}[p, \ell] = \sum_{o=0}^{O-1} \lvert X_{\mathrm{CQT}}[12 o + p,\ \ell] \rvert, \qquad p \in \{0, 1, \dots, 11\} \tag{10-11}
$$

Here, $p$ indexes the twelve pitch classes `C, C#, D, ..., B`, $o$ sums over all $O$ octaves, and $X_{\mathrm{CQT}}[12o + p, \ell]$ is the complex CQT coefficient at frame $\ell$. Once folded, a `C major triad` (`C-E-G`) lights up indices `0, 4, 7` regardless of inversion or whether a piano or guitar plays it. Computing pairwise cosine similarity across Chroma frames yields a **Self-Similarity Matrix (SSM)** whose bright off-diagonal stripes directly reveal repeating verse and chorus boundaries.

<a name="sec-10-4-2"></a>

### 10.4.2 From `MERT` and `MuQ` to `Music-Flamingo`: Music SSL and Full-Song Understanding

Applying speech `HuBERT` straight to music hits a tug-of-war: pure acoustic codebooks muddle harmony, while pure CQT discards vocal timbre and studio space. **`MERT`** (Li et al., `arXiv:2306.00107`) delivered a textbook dual-teacher self-supervised solution, shown in Figure PF-92 (preserved verbatim on its original white background under **`CC BY-SA 4.0`**). After masking 1D conv features through a Transformer encoder, `MERT` applies two parallel masked objectives at the top: **Acoustic MLM** predicts discrete residual vector quantization (`EnCodec` RVQ-VAE) codes to retain instrument timbre, reverb, and groove, while **Musical MLM** regresses `CQT` spectra to inject pitch ratios and chord structure directly into internal layers.

![Figure PF-92: Original MERT dual-teacher self-supervised architecture combining acoustic RVQ-VAE and musical CQT distillation (CC BY-SA 4.0, verbatim original white background from arXiv:2306.00107 Fig. 1)](../figures/papers/tier1/PF-92.png)

*Figure PF-92 preserves the original MERT dual-teacher paradigm verbatim on white background (Li et al., 2023, `arXiv:2306.00107` Fig. 1, **CC BY-SA 4.0**): chord-annotated music (`G, Em, C, D, B7, Am7`) enters the `1D Convolution Feature Extractor`, masks $x_2, x_3$ into the `Transformer Encoder`, and trains contextual states $z_1..z_4$ against both `Acoustic Teacher (VQ)` and `Musical Teacher (CQT)`.*

`MERT` still requires heavy external neural codec teachers and carries redundant feature dimensions. **`MuQ` and `MuQ-MuLan`** (Zhu et al., `arXiv:2501.01108`) simplified the teacher dramatically: dropping external codec networks, `MuQ` applies random-projection **Mel-RVQ** directly to Mel spectrograms for masked prediction and pairs it with contrastive text alignment in `MuQ-MuLan`. With less pretraining data, it raised open-source benchmarks across tagging, chords, beat tracking, and music retrieval—though commercial teams must verify weight license terms separately from repository code.

For open-ended music theory QA and full-song analysis, **symbolic** and **raw-audio** tracks complement each other sharply. On the symbolic track, **`ChatMusician`** (Yuan et al., `arXiv:2402.16153`) continually pretrains an LLM on text-based `ABC` notation, achieving exact interval and meter math yet remaining deaf to vocal breathiness, micro-timing swing, and mix reverb. On the raw-audio track, **`Music-Flamingo`** (`arXiv:2511.10289`) feeds multi-minute full-song waveforms into an audio language backbone, enabling multi-hop reasoning across verses, choruses, key modulations, and orchestration beyond short 10-second snippets.

<a name="sec-10-4-3"></a>

### 10.4.3 High-Rate Event-Counting Collapse and Polyphonic Masking Blind Spots

Even with top-tier audio or music encoders, overly aggressive frame downsampling or careless mono downmixing hits hard physical walls on counting and polyphonic reasoning.

The first wall is the **event-counting Nyquist floor**. To count consecutive impulses separated by $\Delta t_{\mathrm{event}}$—such as rapid hand-drum strokes (`rb_t3_05.ogg`) or fast thirty-second notes—the frame sequence needs at least `1` valley frame between consecutive peaks, meaning at least `2` frames per event cycle:

$$
f_r \ge \frac{2}{\Delta t_{\mathrm{event}}} \tag{10-12}
$$

Here, $f_r$ is the effective audio frame rate fed into the language backbone (`Hz`) and $\Delta t_{\mathrm{event}}$ is the minimum inter-event interval (`s`). **Quick counterexample**: five rapid door knocks spaced `100 ms` apart (`10 Hz` pulse train) require at least **`20 Hz`** under Equation `(10-12)`. If an adapter pools audio down to `12.5 Hz` (`80 ms/frame`) or `5 Hz` (`200 ms/frame`), valleys flatten out and five knocks smear into `2` pulses or `1` noisy blob. Likewise, thirty-second notes at `160 BPM` last roughly `47 ms`, demanding `> 42 Hz` to separate cleanly.

![Figure 161: Multi-rate temporal pooling blur curves for rapid pulses and 2D counting-accuracy collapse heatmap under polyphonic overlap](../figures_en/fig161_ch07_event_counting_polyphonic_blindspot.png)

*Figure 161 plots how pulse valleys disappear as frame rate drops from `50 Hz` to `12.5 Hz` and `3 Hz` on the left, while the right heatmap shows sharp counting collapse as simultaneous polyphonic sources $K$ climb from `1` to `4`.*

The second wall is **polyphonic masking and mono downmix blindness**. Many data loaders casually run `wav = wav.mean(dim=0)` at ingestion to flatten stereo into mono. That single line erases Interaural Time Differences (ITD—up to `~0.5 ms` across a `17 cm` head at `340 m/s`) and Interaural Level Differences (ILD), and can even cancel out-of-phase sources destructively, collapsing two cleanly panned instruments or left/right talkers into one tangle. The reliable engineering fix is to **retain high-frame-rate branches (or on-demand local zoom-in) and preserve multi-channel inputs by default** instead of forcing every audio stream into ultra-low-rate mono.

---

<a name="sec-10-5"></a>

## 10.5 Six Generations of Early LALM Evolution and `Qwen2-Audio` Specimen Anatomy

The encoders, `CLAP` towers, and music backbones above each solve one slice of acoustics, yet emit only fixed tags or static vectors—they cannot explain in natural language why a speaker paused as an ambulance siren approached. Projecting acoustic frame sequences into an LLM's embedding space created **Large Audio-Language Models (LALMs)**.

<a name="sec-10-5-1"></a>

### 10.5.1 Six Early Generations Traced as "Prior Bottleneck → Next Structural Fix"

To see what real bottleneck each generation solved, trace the 2023–2025 lineage step by step through six foundational releases. Newer unified omni flagships (`Audio Flamingo 3 / AF-Next`) belong to dedicated Vol.2 architecture chapters, so this sequence closes with `Audio Flamingo 2`.

**Gen 1 · `Pengi` (Deshmukh et al., NeurIPS 2023) — Prefix Prompts Unify Closed and Open Tasks**. Earlier audio systems built separate output heads for tagging, retrieval, and captioning. `Pengi` mapped audio features into `40` continuous audio prefix tokens, concatenated them with `40` text prompt tokens, and fed them into a frozen `GPT-2 (124M)` decoder, running tagging, captioning, and QA through one generative interface. Its bottleneck was obvious: a `124M` text backbone could not follow complex instructions or sustain multi-step reasoning.

**Gen 2 · `LTU` (`arXiv:2305.10790`) and `LTU-AS` (Gong et al., ASRU 2023) — 7B Reasoning and All-32-Layer Aggregation**. `LTU` built `OpenAQA-5M` (roughly `5M` audio QA pairs) and projected `CAV-MAE`-initialized `AST` features—after frequency averaging and `2×` temporal downsampling—into a `7B` LoRA-tuned LLM, unlocking open-ended environmental reasoning. Because `LTU` still struggled on human speech, `LTU-AS` applied the `Whisper-AT` lesson: instead of reading only `Whisper-large`'s top layer (which leans heavily toward literal words), it built **`TLTR` (Time and Layer-wise Transformer)** to downsample and combine **all `L = 32` encoder layers** with learnable weights:

$$
\mathbf{H}_{\mathrm{TLTR}} = \sum_{l=1}^{32} \beta_l \, \mathrm{Pool}_{\mathrm{time}}\!\bigl(\mathbf{H}^{(l)}_{\mathrm{whisp}}\bigr), \qquad
\beta_l = \frac{\exp(v_l)}{\sum_{r=1}^{32}\exp(v_r)} \tag{10-13}
$$

Here, $\mathbf{H}^{(l)}_{\mathrm{whisp}}$ is `Whisper-large` layer-$l$ hidden states, $\mathrm{Pool}_{\mathrm{time}}$ performs temporal pooling and frame projection, $v_l$ is a learnable scalar logit, and $\beta_l$ is the Softmax layer weight. One front-end now pulls shallow acoustic textures, mid-layer prosody, and deep lexical cues simultaneously—a pattern widely reused in later speech LLMs.

**Gen 3 · `SALMONN` (Tang et al., `arXiv:2310.13289`) — Dual Encoders, Window Q-Former, and Activation Tuning**. Even with multi-layer aggregation, a speech-pretrained encoder still trails dedicated general encoders on rich music and complex sound effects. `SALMONN` therefore concatenated **`Whisper-large-v2 (50 Hz)`** (speech) and **`BEATs (50 Hz)`** (music and events) frame-by-frame along the feature axis, feeding them into a **Window-level Q-Former**. Grouping every **`17` frames (`~0.34 s`)** into one local window compressed sequence rate down to **`~3 Hz`** before entering `Vicuna-13B` via `~33M` LoRA parameters.

During training, `SALMONN` exposed a critical cross-modal failure mode—**Stage 2 Task Overfitting**. After heavy ASR and short-caption SFT, whenever speech appeared, the model reflexively spat out brief literal transcripts even when asked to explain hidden irony or write a story inspired by the audio. High-frequency short targets had biased the `LoRA` weights. `SALMONN` resolved this with **Stage 3 Activation Tuning**: fine-tuning on a small set of long cross-modal stories and complex prompts—or scaling down the `LoRA` contribution at inference—re-awakened dormant reasoning without retraining the full corpus:

$$
\mathbf{W}_{\mathrm{eff}} = \mathbf{W}_0 + s_{\mathrm{act}} \cdot \frac{\alpha_{\mathrm{lora}}}{r_{\mathrm{lora}}}\,\mathbf{B}\mathbf{A}, \qquad
f_r^{\mathrm{win}} = \frac{f_{\mathrm{enc}}}{W_{\mathrm{win}}} \cdot N_q \tag{10-14}
$$

Here, $\mathbf{W}_0$ is the frozen LLM weight, $\mathbf{A}$ and $\mathbf{B}$ are low-rank matrices, $\alpha_{\mathrm{lora}}$ and $r_{\mathrm{lora}}$ are LoRA scale and rank, and $s_{\mathrm{act}} \in (0, 1]$ is the activation-tuning scale factor. On the right, $f_{\mathrm{enc}} = 50\ \mathrm{Hz}$ is encoder rate, $W_{\mathrm{win}} = 17$ is window width, and $N_q = 1$ is queries per window, giving $50 / 17 \approx \mathbf{2.94\ \mathrm{Hz}}$. Letting $s_{\mathrm{act}} \to 0$ reverts cleanly to the text base; dialing $s_{\mathrm{act}}$ slightly down or injecting long cross-modal samples breaks short-answer inertia.

![Figure 110: Typical LALM audio-captioning and audio-QA pipeline with order-preserving frame projection and perception bottlenecks](../figures_en/fig110_concept_lalm_caption_aqa.png)

*Figure 110 traces a 10-second clip through a unified `50 Hz` encoder (500 frames) and an order-preserving downsampling projector (`12.5 Hz`, 125 tokens) entering the language backbone intact.*

**Gen 4 · `GAMA` (Ghosh et al., EMNLP 2024) — Compositional Causal Data Remedies**. Although `SALMONN` united dual-tower hearing, it still stumbled on multi-event causal ordering—such as asking which vehicle passed right before glass shattered. `GAMA` aggregated multi-layer `AST` features through an audio Q-Former, yet its decisive lever was synthesizing `CompA-R`, a compositional instruction dataset targeting temporal event ordering and causal inference, proving that complex auditory reasoning depends heavily on multi-hop cross-event instruction data.

**Gen 5 · `Qwen2-Audio` (Chu et al., `arXiv:2407.10759`) — Dropping Manual Tags, Minimal Linear Projection, and Dual-Track SFT + DPO**. Earlier models (including first-generation `Qwen-Audio`) required brittle hierarchical tags like `<|ASR|><|zh|>` to switch modes, breaking whenever users spoke naturally. `Qwen2-Audio` simplified ruthlessly: **it eliminated manual task tags and dual-tower Q-Formers completely**, pairing a `Whisper-large-v3`-topology audio encoder (`50 Hz`) with stride-2 average pooling (`25 Hz`) and a single linear projection straight into `Qwen-7B`. Capability leaped via three-stage scaling: multi-task pretraining on over `520k h` with natural-language prompts; dual-track SFT explicitly separating **`Voice Chat`** (spoken audio as user command) from **`Audio Analysis`** (audio as object of inspection); and audio-conditioned **DPO** alignment. This clean recipe became the modern industrial baseline.

> **Extended Original Paper Diagram (Web/Local View Only, Excluded from Print PDF)**: [Figure PF-11: Qwen2-Audio minimalist audio encoder, natural-language multi-task pretraining, dual-track SFT, and DPO pipeline (CC BY 4.0, from arXiv:2407.10759 Fig. 2)](../figures/papers/tier2/PF-11.png).

*Figure PF-11 guide (Chu et al., 2024, `arXiv:2407.10759` Fig. 2, CC BY 4.0): the center retains just `Audio Encoder` and `QwenLM` concatenating audio and text tokens for `Next Token Prediction`. On the left, training moves from prompt-driven `Multi-Task Pre-training` (ASR and AAC) through dual-track `SFT` (empathetic `Voice Chat` and acoustic `Audio Analysis`) to preference-aligned `DPO`.*

**Gen 6 · `Audio Flamingo 1 / 2` (Kong et al., `arXiv:2402.01831`; Ghosh et al., `arXiv:2503.03983`) — Zero-Init Cross-Attention and 5-Minute Context**. Full-parameter LLM tuning risks eroding pure-text reasoning and remains tied to `30 s` encoder chunks. `Audio Flamingo 1` froze the LLM completely and inserted zero-initialized $\tanh(\alpha_g)$ `Gated XATTN-Dense` layers between blocks, preserving exact text identity at step zero while enabling few-shot multi-turn audio in-context learning. `Audio Flamingo 2` upgraded to `AF-CLAP` with sliding windows to push single-pass context to **5 minutes**.

Cross-attention protects text weights well, yet hits bandwidth and deep-fusion limits at half-hour audio scales and unified audiovisual scheduling. Subsequent Vol.2 chapters pick up right here, analyzing how `Audio Flamingo 3 / AF-Next` drop XATTN for unified `AF-Whisper` up to `30` minutes alongside `DeSTA2.5-Audio`, `Qwen3-Omni`, and `Fun-Audio-Chat`.

<a name="sec-10-5-2"></a>

### 10.5.2 Line-by-Line Specimen Audit: `Qwen2-Audio-7B-Instruct` Config

High-level block diagrams often conceal the tensor contracts and hard ceilings that decide production reliability. Open the real Hugging Face configuration specimen [`assets/configs/specimens/11_qwen2_audio_7b_config.json`](../assets/configs/specimens/11_qwen2_audio_7b_config.json) bundled in this repository and verify every hardware number line by line:

```json
{
  "architectures": [
    "Qwen2AudioForConditionalGeneration"
  ], 
  "audio_config": {
    "model_type": "qwen2_audio_encoder",
    "num_mel_bins": 128,
    "encoder_layers": 32,
    "encoder_attention_heads": 20,
    "encoder_ffn_dim": 5120,
    "d_model": 1280,
    "activation_function": "gelu",
    "scale_embedding": false,
    "max_source_positions": 1500
  },
  "audio_token_index": 151646,
  "ignore_index": -100,
  "model_type": "qwen2_audio",
  "text_config": {
    "bos_token_id": 151643,
    "eos_token_id": 151645,
    "intermediate_size": 11008,
    "max_position_embeddings": 8192,
    "model_type": "qwen2",
    "rope_theta": 10000,
    "rms_norm_eps": 1e-5,
    "sliding_window": 32768,
    "torch_dtype": "bfloat16",
    "use_mrope": false,
    "vocab_size": 156032
  },
  "transformers_version": "4.38.1",
  "vocab_size": 156032
}
```

Four hard production constraints jump straight off this `853 B` file:

1. **Exact front-end rate and `30 s` hard ceiling**: `num_mel_bins: 128` expects `10 ms`-hop (`100 Hz`) 128-bin Mel features, and the `32`-layer encoder (`d_model: 1280`, `20` heads of `64` dims, `FFN: 5120`) matches `Whisper-large-v3` exactly. `max_source_positions: 1500` confirms that after initial `stride=2` conv downsampling to `50 Hz`, one forward pass caps strictly at `1,500` frames—exactly **`30.0 s`**—requiring external chunking for longer clips. Subsequent `2×` projector pooling feeds **`25 Hz`** tokens (up to `750` per clip) into the LLM.
2. **In-place audio placeholder injection (`audio_token_index: 151646`)**: Preprocessing inserts matching counts of placeholder ID `151646` into the prompt sequence. During forward execution, projected continuous audio tensors of shape `(B, T_a, 4096)` overwrite those token embeddings directly (`B` is batch size, `T_a` is the clip's `25 Hz` frame count, and `4096` is the 7B text backbone's default `hidden_size` omitted from this slim config).
3. **Loss-pollution masking (`ignore_index: -100`)**: During autoregressive cross-entropy training, labels on all audio placeholder slots and user prompt tokens are masked to `-100`. PyTorch ignores masked targets automatically so gradients never try to predict literal `151646` IDs.
4. **Expanded vocabulary and `1D RoPE` generational boundary**: `vocab_size: 156032` expands standard Qwen2 text tokens with audio and timestamp markers. Meanwhile, **`use_mrope: false`** paired with `rope_theta: 10000` and `max_position_embeddings: 8192` exposes a purely 1D sequential positional grid—explaining why next-generation `Qwen2.5-Omni` and `Qwen3-Omni` adopt 3D TMRoPE to lock audio-video clocks and expand well past `8192` tokens.

<a name="sec-10-5-3"></a>

### 10.5.3 Six-Generation LALM Matrix and Three Evaluation Guardrails

| Generation and System | Acoustic Encoder | Cross-Modal Adapter and Rate | LLM Backbone and Tuning | Prior Bottleneck Solved and Remaining Limit |
|---|---|---|---|---|
| **Gen 1 · `Pengi`** (NeurIPS 2023) | Single audio encoder | Fixed `40` audio prefix tokens | Frozen `GPT-2 (124M)` | Unified closed/open tasks; tiny decoder limits reasoning |
| **Gen 2 · `LTU / LTU-AS`** (`2305.10790` / ASRU 2023) | `AST` / `Whisper-large` 32 layers | `2×` time pool / `TLTR` 32-layer sum | `LLaMA-7B` + LoRA | Added 7B open QA and speech+sound fusion; lacks chat alignment |
| **Gen 3 · `SALMONN`** (`2310.13289`) | `Whisper-v2` ⊕ `BEATs` | `17`-frame Window Q-Former (`~3 Hz`) | `Vicuna-13B` + LoRA + activation tuning | Balanced speech/SFX and fixed task overfitting; `3 Hz` hurts counting |
| **Gen 4 · `GAMA`** (EMNLP 2024) | Multi-layer `AST` | Audio Q-Former + `CompA-R` data | `7B` instruct LLM + LoRA | Boosted multi-event temporal/causal QA; voice chat not primary focus |
| **Gen 5 · `Qwen2-Audio`** (`2407.10759`) | `Whisper-v3` topology (`50 Hz`) | `stride=2` pool + linear (`25 Hz`) | `Qwen-7B` full 3-stage + DPO | Dropped manual tags for clean dual-track recipe; `30 s` cap and 1D RoPE |
| **Gen 6 · `Audio Flamingo 1/2`** (`2402.01831` / `2503.03983`) | `CLAP` / `AF-CLAP` windows | Zero-init `Gated XATTN-Dense` | Frozen LLM + cross-attention | Preserved text IQ and hit `5 min` context; shallower cross-modal fusion |

When comparing these models and newer releases on **`MMAU`** (`arXiv:2410.19168`), **`MMAU-Pro`** (`arXiv:2508.13992`), and **`MMAR`** (`arXiv:2505.13032`), enforce three evaluation guardrails: first, align dataset splits strictly (never mix early `test-mini` with patched `v05.15.25`); second, report `Speech`, `Sound`, and `Music` domain breakdowns alongside overall averages; and third, compare `Captioner`, `Instruct`, and `Think` variants separately under identical prompts.

![Figure 36: LALM performance comparison across MMAU and MMAR showing the multi-hop gap and gains from acoustic-anchored reasoning](../figures_en/fig36_ch07_mmau_mmar_leaderboard.png)

*Figure 36 illustrates a cross-generational pattern: general audio models score substantially lower on multi-hop `MMAR` than single-hop `MMAU`, while the right side previews gains from acoustic-anchored distillation.*

---

<a name="sec-10-6"></a>

## 10.6 Engineering Selection, Failure Boundaries, and Practice Exercises

<a name="sec-10-6-1"></a>

### 10.6.1 Master Summary of Falsifiable Failure Boundaries and Remedies

| Core Mechanism | One-Line Falsifiable Failure Boundary | Engineering Remedy or Replacement |
|---|---|---|
| **Plain `AST` on 10 s spectrograms** | `128×1000` Mel grid spawns `1,188` patches and a `> 1.4M`-entry attention matrix causing OOM/overfitting | Switch to `PaSST` Patchout (`~4×` faster), `HTSAT` windows, or `EAT / Dasheng` high-ratio MAE |
| **Mean or max pooling in weak SED** | Mean pooling smears silent frames; max pooling updates only 1 frame and collapses long spans to spikes | Use linear Softmax (Eq. `10-4`) or attention pooling with `AudioSet-Strong` and Mean Teacher |
| **Accepting SED via frame `mAP` alone** | Four `0.3 s` fragments score `60%` frame recall yet hit `0` TP under `PSDS1` (`GTC = 0.7`) | Co-report `PSDS1` (timing) and `PSDS2` (cross-class), plus tuned median filtering |
| **Global-pooled `CLAP` for causal QA** | Reversed clips produce exact cosine `1.0` under Equation `(10-9)`, destroying cause-effect order | Limit `CLAP` to clip retrieval and zero-shot screening; use order-preserving LALM frames for QA |
| **Speech Mel grids for bass harmony** | Linear `21.5 Hz` bins (`44.1 kHz, N_fft=2048`) merge `C2 / C#2` (`3.9 Hz` apart) into one cell | Move to log-spaced CQT (Eq. `10-10`) and 12D Chroma (Eq. `10-11`), or `MERT / MuQ` backbones |
| **Ultra-low-rate mono for fast counts** | `100 ms` knocks need `>= 20 Hz`; `12.5 Hz` erases valleys, and mono downmix kills ITD/ILD cues | Obey the Nyquist floor (Eq. `10-12`), keep `>= 25 Hz` or local zoom, and retain multi-channel input |

> **Chapter Handoff → Chapter 11**: This chapter opened non-speech environmental events, musical geometry, and early audio-language integration. Yet even in a silent studio with zero background noise and `0.0%` ASR word error, human speech still carries decisive subtext outside literal words—one identical phrase like "Sure, you did a truly great job!" can be warm praise or cold sarcasm. Chapter 11 zooms back into human voice through the information-theoretic Data-Processing Inequality, four-dimensional paralinguistic fingerprints, disentangled emotion models, and four-track Auditory Scene Analysis.

<a name="sec-10-6-2"></a>

### 10.6.2 Core Practice Exercises (E10-01 to E10-05)

> Below are five spoiler-free core exercises. Complete step-by-step derivations and verified reference values live in the Vol.7 standalone exercise workbook under anchors `E10-01` to `E10-05`.

<div id="q-e10-01"></div>

1. **`E10-01` (`AST` Patch Wall and `PaSST` Patchout Compression)**: Given a `128×1000` Mel spectrogram from a `10 s` clip with `P = 16, S = 10`, compute total patch count $N_{\mathrm{patch}}$ using Equation `(10-1)`. If `PaSST` structured Patchout drops `4` full frequency rows and `33` full time columns during training, use Equation `(10-2)` to estimate kept fraction $\rho_{\mathrm{keep}}$ and relative self-attention compute.
   <details><summary>Optional Hint</summary>Compute $N_F = 12$ and $N_T = 99$ first, then multiply kept fractions $(12 - 4)/12$ and $(99 - 33)/99$ and square the product.</details>

<div id="q-e10-02"></div>

2. **`E10-02` (Linear Softmax Gradient Focusing and `PSDS1` Fragmentation)**: For 4-frame predictions Group A `[0.5, 0.5, 0.0, 0.0]` and Group B `[0.8, 0.2, 0.0, 0.0]`, compute clip outputs and per-frame derivative signs under both mean pooling and Equation `(10-4)` linear Softmax pooling. Next, construct a counterexample prediction for a `2.0 s` true event that achieves frame `F1 > 0.70` yet collapses to zero under `PSDS1` ($\rho_{\mathrm{DTC}} = \rho_{\mathrm{GTC}} = 0.7$).
   <details><summary>Optional Hint</summary>Check $(2 p_{k,c} - \hat{y}_c) / S_1$ to see why silent-frame derivatives turn negative; for the `PSDS1` counterexample, extend one predicted box `0.5 s` past both true edges and check DTC purity.</details>

<div id="q-e10-03"></div>

3. **`E10-03` (`CLAP` Temperature Margin and Time-Reversal Invariance)**: For batch size $B = 2$ with positive cosine `0.8` and hard-negative cosine `0.6`, compare positive posterior probabilities at $T_{\mathrm{temp}} = 1.0$ versus $T_{\mathrm{temp}} = 0.1$, and explain why implementations must enforce a lower bound on learnable temperature. Then show why global average pooling gives cosine `1.0` between "dog bark then typing" and "typing then dog bark."
   <details><summary>Optional Hint</summary>Plug margin `0.2` divided by temperature into binary Softmax $e^{\Delta/T} / (1 + e^{\Delta/T})$, and apply commutativity in Equation `(10-9)` to a two-frame example.</details>

<div id="q-e10-04"></div>

4. **`E10-04` (CQT Adaptive Windows and Event-Counting Nyquist Floor)**: At $f_s = 16\ \mathrm{kHz}$ and $b = 12$ bins per octave, use Equation `(10-10)` to compute CQT window lengths (in samples and milliseconds) and bandwidths for bass `A2 = 110 Hz` and treble `A4 = 440 Hz`. Next, apply Equation `(10-12)` to find the minimum effective frame rate needed to count `160 BPM` thirty-second notes (`~47 ms` each), and judge whether `SALMONN (~3 Hz)` or `Qwen2-Audio (25 Hz)` suffices.
   <details><summary>Optional Hint</summary>Evaluate $Q_{\mathrm{cqt}} = 1/(2^{1/12} - 1) \approx 16.8$ and window duration $Q_{\mathrm{cqt}} / f_k$; minimum counting rate requires $f_r \ge 2 / 0.047\ \mathrm{s}$.</details>

<div id="q-e10-05"></div>

5. **`E10-05` (`Qwen2-Audio` Specimen Engineering Diagnosis)**: Inspect `max_source_positions: 1500`, `audio_token_index: 151646`, `ignore_index: -100`, and `use_mrope: false` inside `11_qwen2_audio_7b_config.json`. If a factory inspection workflow must analyze a `90 s` recording and pinpoint exact second-level timestamps of abnormal knocks, identify which two configuration ceilings break under direct input and propose two architectural workarounds.
   <details><summary>Optional Hint</summary>Focus on the `30 s` single-pass encoder ceiling and the lack of physical timestamp coordinates under `use_mrope: false`, comparing overlapping chunking plus external timestamp stitching against switching to a long-window 3D-positional backbone.</details>

---

## Further Reading and Primary References

1. **General Audio Encoders and Weakly Supervised SED**: Kong, Q. et al. (2020), *PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition* (`arXiv:1912.10211`); Gong, Y. et al. (2021), *AST: Audio Spectrogram Transformer* (`arXiv:2104.01778`); Koutini, K. et al. (2022), *Efficient Training of Audio Transformers with Patchout (PaSST)* (`arXiv:2110.05069`); Chen, K. et al. (2022), *HTS-AT: A Hierarchical Token-Semantic Audio Transformer for Sound Classification and Detection* (ICASSP 2022); Chen, S. et al. (2023), *BEATs: Audio Pre-Training with Acoustic Tokenizers* (`arXiv:2212.09058`); Gong, Y. et al. (2023), *Whisper-AT: Noise-Robust Automatic Speech Recognizers are Also Strong General Audio Event Taggers* (`arXiv:2307.03183`); Chen, W. et al. (2024), *EAT: Self-Supervised Pre-Training with Efficient Audio Transformer* (`arXiv:2401.03497`); Dinkel, H. et al. (2024), *Scaling up masked audio encoder learning for general audio classification (Dasheng)* (`arXiv:2406.06992`) and *CED* (ICASSP 2024); Li, X. & Li, X. (2024), *ATST: Audio Representation Learning with Teacher-Student Transformer* (IEEE/ACM TASLP 2024); Bilen, Ç. et al. (2020), *A Framework for the Robust Evaluation of Sound Event Detection (PSDS)* (ICASSP 2020); Ebbers, J. et al. (2022), *Threshold-Independent Evaluation of Sound Event Detection Scores* (DCASE 2022).
2. **Audio Corpora and Cross-Modal Retrieval**: Gemmeke, J. F. et al. (2017), *Audio Set* (ICASSP 2017); Hershey, S. et al. (2021), *The Benefit Of Temporally-Strong Labels In Audio Event Classification (AudioSet-Strong)* (`arXiv:2105.07031`); Fonseca, E. et al. (2021), *FSD50K* (`arXiv:2010.00475`); Drossos, K. et al. (2020), *Clotho* (`arXiv:1910.09387`); Elizalde, B. et al. (2023), *CLAP* (`arXiv:2206.04769`) and *MS-CLAP* (`arXiv:2309.05767`); Wu, Y. et al. (2023), *LAION-CLAP* (`arXiv:2211.06687`).
3. **Music Representations and Full-Song Understanding**: Li, Y. et al. (2024), *MERT: Acoustic Music Understanding Model with Large-Scale Self-supervised Training* (`arXiv:2306.00107`); Yuan, R. et al. (2024), *ChatMusician* (`arXiv:2402.16153`); Zhu, H. et al. (2025), *MuQ: Self-Supervised Music Representation Learning with Mel Residual Vector Quantization* (`arXiv:2501.01108`); *Music Flamingo: Scaling Music Understanding in Audio Language Models* (`arXiv:2511.10289`).
4. **General Audio Language Model Evolution and Benchmarks**: Deshmukh, S. et al. (2023), *Pengi* (NeurIPS 2023); Gong, Y. et al. (2024), *Listen, Think, and Understand (LTU)* (`arXiv:2305.10790`) and *LTU-AS* (ASRU 2023); Tang, C. et al. (2024), *SALMONN* (`arXiv:2310.13289`); Ghosh, S. et al. (2024), *GAMA* (EMNLP 2024); Chu, Y. et al. (2024), *Qwen2-Audio Technical Report* (`arXiv:2407.10759`); Kong, Z. et al. (2024), *Audio Flamingo* (`arXiv:2402.01831`); Ghosh, S. et al. (2025), *Audio Flamingo 2* (`arXiv:2503.03983`); Follow-up models and benchmarks: *Audio Flamingo 3* (`arXiv:2507.08128`), *Audio Flamingo Next* (`arXiv:2604.10905`), *DeSTA2.5-Audio* (`arXiv:2507.02768`), *MiDashengLM* (`arXiv:2508.03983`), *Qwen3-Omni* (`arXiv:2509.17765`), *Fun-Audio-Chat* (`arXiv:2512.20156`), *MMAU* (`arXiv:2410.19168`), *MMAU-Pro* (`arXiv:2508.13992`), *MMAR* (`arXiv:2505.13032`).
