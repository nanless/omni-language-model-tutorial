# Chapter 7: General Audio Understanding, Paralinguistics, Acoustic Reasoning & Mechanistic Interpretability

🌐 [简体中文](../chapters/07_audio-understanding-reasoning.md) ｜ **English**

> **Estimated Reading Time**: ~40 minutes (~16 minutes for the core track) | **Prerequisites**: [Chapter 0](00_math-foundations.md) (cosine similarity, Softmax, cross-entropy), [Chapter 2](02_acoustic-frontends-ssl.md) (acoustic front-end layer hierarchy), and [Chapter 6](06_multistream-omni-architectures.md) (unified omni backbones).
>
> **Skip-to-Audio-Delta (Fast Track for LLM Engineers)**
>
> - **Safe to skim (isomorphic to text/vision models)**: Standard dual-tower InfoNCE contrastive alignment, routine instruction tuning, and basic linear probing.
> - **Genuinely new auditory cognition barriers in this chapter**:
>   - Sound waves combine by **linear superposition** rather than visual occlusion; global temporal pooling creates **complete order blindness**, while low frame rates trigger **pulse-counting collapse** (§7.1–§7.2).
>   - **Same-sentence sarcasm text shortcuts**: once text fusion weight crosses the threshold $\alpha^* = \Delta_a / (\Delta_a + \Delta_t)$, literal words hijack acoustic tone (§7.3).
>   - **Audio-CoT inverted scaling**, rare in pure text: ungrounded long `<think>` chains self-echo until audio attention collapses to `1%`, making longer reasoning less accurate (§7.4).
>   - Layer-wise U-shaped prosody recovery and training-free representation steering against hallucinations (§7.5).

Picture a ten-second street recording: an approaching siren rises through steady rain while someone drawls *"Oh great, you really nailed it!"* with a deadpan sigh. Crush that waveform down to plain text, and the sarcastic tone, physical causal cues, and exact event ordering evaporate permanently at the text bottleneck.

Building on the unified omni backbones from [Chapter 6](06_multistream-omni-architectures.md), this chapter answers four questions in order. First, how do we align environmental sounds and text on one hypersphere (§7.1)? Second, which three structural blind spots haunt general audio language models (§7.2)? Third, how does same-sentence sarcasm audio expose literal-text hijacking (§7.3)? Fourth, how do we fix long-chain inverted scaling and run training-free hallucination surgery (§7.4–§7.5)? Reinforcement learning interfaces (RLVR / GRPO) remain black-box contracts owned by [Chapter 13 §13.2](13_audio-reinforcement-learning.md#sec-13-2). Full MMAU/MMAR leaderboards, enterprise specs, and license details live in [`ecosystem.html#tab-sota`](../site_en/ecosystem.html#tab-sota) and [HB-06 §2.1](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-2-1).

---

<a name="sec-7-1"></a>

## 7.1 General Acoustic Perception & CLAP Contrastive Alignment

Why can't we reuse Chapter 4's Whisper encoder to understand arbitrary environmental audio? ASR encoders train strictly on vocal formants and phoneme boundaries, treating barking dogs, rain, and instruments as background noise to suppress. Open-world audition spans four tasks of rising temporal precision. First, **Audio Tagging** identifies which sounds occur in a clip (e.g., 527 AudioSet classes), while **Sound Event Detection (SED)** predicts exact onset/offset timestamps. Next, **Acoustic Scene Classification (ASC)** labels the environment, and **Audio–Text Retrieval / Automated Audio Captioning (AAC)** links waveforms to open language (AudioCaps, Clotho, WavCaps).

General acoustic encoders grew along two tracks: patch self-attention and masked self-supervision. On the patch track, **AST** (`2104.01778`) slices spectrograms into $16\times 16$ Transformer patches, while **PaSST** drops frequency and time bands (Patchout) to speed up training. On the masked track, **BEATs** (`2212.09058`) refines non-speech semantics via iterative discrete tokenizers, and **EAT** joins clip-level and frame-level pretraining.

To break free from closed label taxonomies, the **Contrastive Language–Audio Pretraining (CLAP)** family (original `2206.04769`, **LAION-CLAP** `2211.06687`, and 4.6M-pair **MS-CLAP** `2309.05767`) maps audio and text onto a shared unit hypersphere, turning zero-shot classification into a single dot-product query.

<a name="sec-7-1-1"></a>

### 7.1.1 Symmetric In-Batch InfoNCE Loss, Hypersphere Gradients & Zero-Shot Querying

Picture a batch of $B$ audio embeddings $\{\mathbf{a}_i\}$ and $B$ text embeddings $\{\mathbf{t}_j\}$ as $B$ vinyl records and $B$ sleeve notes. Symmetric contrastive learning does three things: normalizes every vector onto the unit sphere to compare angles $S_{ij}$ alone; divides by temperature $T_{\mathrm{temp}}$ (CLAP uses `0.07`, a **`~14×`** magnification) to sharpen tight cosine margins; and averages audio-to-text (row) and text-to-audio (column) Softmax cross-entropy so neither side can cheat:

$$
\begin{aligned}
\hat{\mathbf{a}}_i &= \frac{\mathbf{a}_i}{\|\mathbf{a}_i\|_2}, \qquad
\hat{\mathbf{t}}_j = \frac{\mathbf{t}_j}{\|\mathbf{t}_j\|_2}, \qquad
S_{ij} = \hat{\mathbf{a}}_i^\top \hat{\mathbf{t}}_j, \qquad
L_{ij} = \frac{S_{ij}}{T_{\mathrm{temp}}}, \\
P^{(a\to t)}_{ij} &= \frac{\exp(L_{ij})}{\sum_{k=1}^{B}\exp(L_{ik})}, \qquad
P^{(t\to a)}_{ij} = \frac{\exp(L_{ji})}{\sum_{k=1}^{B}\exp(L_{ki})}, \\
\mathcal{L}_{\mathrm{CLAP}} &= \frac{1}{2}\left(
-\frac{1}{B}\sum_{i=1}^{B}\ln P^{(a\to t)}_{ii}
-\frac{1}{B}\sum_{i=1}^{B}\ln P^{(t\to a)}_{ii}
\right)
\end{aligned}
\tag{7-1}
$$

Here $\hat{\mathbf{a}}_i$ and $\hat{\mathbf{t}}_j$ denote unit-normalized embeddings for clip $i$ and caption $j$, $S_{ij}$ is cosine similarity, $T_{\mathrm{temp}}$ is temperature, and $P^{(a\to t)}_{ij}, P^{(t\to a)}_{ij}$ are bidirectional match posteriors. **Quick sanity check**: Take $B=2$ with positive cosine `0.8` and hard negative `0.6` (margin `0.2`). At $T_{\mathrm{temp}} = 1.0$, the logit margin stays `0.2` and positive probability sits near a coin flip (`55%`). Lowering temperature to `0.1` (`10×` scaling) expands the margin to **`2.0`**, jumping positive probability to $e^2/(1+e^2) \approx \mathbf{88\%}$ (and `95%` at CLAP's `0.07`, `E07-01`). Limiting check: completely orthogonal pairs ($S_{ij} \equiv 0$) yield exactly the random-guess ceiling $\ln B$.

Differentiating Eq. `(7-1)` through the $L_2$ normalization layer exposes two critical engineering rules (`E07-02`). First, **gradients act strictly tangent to the hypersphere** to rotate angles rather than stretch norms—if unit vector $\hat{\mathbf{a}} = (1, 0)^\top$ receives gradient $(3, 4)^\top$, subtracting its radial projection $(3, 0)^\top$ leaves purely tangential $(0, 4)^\top$. Second, whenever positives beat the batch mean, the temperature derivative stays strictly positive, driving learnable $T_{\mathrm{temp}} \to 0^+$; production code **must clamp a lower bound** (e.g., $\ln(1/T_{\mathrm{temp}}) \le \ln 100$) to prevent gradient blowup:

$$
\begin{aligned}
\frac{\partial \mathcal{L}_{\mathrm{CLAP}}}{\partial L_{mn}}
&= \frac{1}{2B}\left(P^{(a\to t)}_{mn} + P^{(t\to a)}_{nm} - 2\delta_{mn}\right), \\
\mathbf{g}_{\hat{\mathbf{a}}, i} &= \frac{1}{T_{\mathrm{temp}}}\sum_{j=1}^{B}\frac{\partial \mathcal{L}_{\mathrm{CLAP}}}{\partial L_{ij}}\,\hat{\mathbf{t}}_j, \qquad
\nabla_{\mathbf{a}_i}\mathcal{L}_{\mathrm{CLAP}} = \frac{\mathbf{g}_{\hat{\mathbf{a}}, i} - (\mathbf{g}_{\hat{\mathbf{a}}, i}^\top \hat{\mathbf{a}}_i)\hat{\mathbf{a}}_i}{\|\mathbf{a}_i\|_2}, \\
\frac{\partial \mathcal{L}_{\mathrm{CLAP}}}{\partial T_{\mathrm{temp}}} &= -\frac{1}{T_{\mathrm{temp}}^2}\sum_{i=1}^{B}\sum_{j=1}^{B}\frac{\partial \mathcal{L}_{\mathrm{CLAP}}}{\partial L_{ij}}\, S_{ij}
\end{aligned}
\tag{7-2}
$$

Here $L_{mn} = S_{mn}/T_{\mathrm{temp}}$ denotes scaled logits, $\delta_{mn}$ is the Kronecker delta (`1` when $m=n$), $\mathbf{g}_{\hat{\mathbf{a}}, i}$ is the upstream unit-vector gradient, and $\nabla_{\mathbf{a}_i}\mathcal{L}_{\mathrm{CLAP}}$ is the pure spherical tangent gradient after subtracting the radial component.

<details data-pdf-mode="open-compact">
<summary>Proof Drawer: 73× Hard-Negative Repulsion Focus & Temperature Lower-Bound Clamping</summary>

The repulsion weight ratio between two negatives scales as $\exp((S_{ij} - S_{ik}) / T_{\mathrm{temp}})$: at $T_{\mathrm{temp}} = 0.07$, a hard negative at `0.35` feels $e^{0.30/0.07} \approx 73\times$ stronger repulsion than an easy negative at `0.05`. Meanwhile, $\frac{\partial\mathcal{L}_{\mathrm{CLAP}}}{\partial T_{\mathrm{temp}}} = \frac{1}{B T_{\mathrm{temp}}^2}\sum_{i=1}^{B}\bigl(S_{ii} - \frac{1}{2}\mathbb{E}_{P^{(a\to t)}_i}[S_{ij}] - \frac{1}{2}\mathbb{E}_{P^{(t\to a)}_i}[S_{ji}]\bigr) > 0$, proving unconstrained temperature collapses toward $0^+$.

</details>

At inference, CLAP encodes candidate prompts (such as `"a sound of a dog barking"`) into fixed unit landmarks $\hat{\mathbf{t}}_c$, reducing zero-shot classification to cosine Softmax (`E07-03` warns to audit minimum cosine margins among near-synonyms like alarm vs. siren, not just Top-1):

$$
P(c \mid \mathbf{a}) = \frac{\exp\!\left(\hat{\mathbf{a}}^\top \hat{\mathbf{t}}_c / T_{\mathrm{temp}}\right)}{\sum_{c'=1}^{C}\exp\!\left(\hat{\mathbf{a}}^\top \hat{\mathbf{t}}_{c'} / T_{\mathrm{temp}}\right)}
\tag{7-3}
$$

Here $\hat{\mathbf{t}}_c$ denotes the unit text embedding for candidate class $c$, $C$ is the open-vocabulary class count, and $P(c\mid\mathbf{a})$ is the zero-shot classification posterior from a single dot product.

![Figure 35: CLAP in-batch cosine similarity matrix and mid/late-stage InfoNCE temperature gradient curves](../figures_en/fig35_ch07_clap_infonce_matrix.png)

In Figure 35, red boxes on the left isolate the hard negatives that define decision boundaries (rain/footsteps, bark/siren), while the right panel shows mid-training hard-negative repulsion peaking near $T_{\mathrm{temp}} \approx 0.12$ and flattening near `0.07` at convergence.

<a name="sec-7-1-2"></a>

### 7.1.2 Resolution Rift Between Clip Tagging & Frame-Level Event Detection

Clip-level contrastive embeddings cannot substitute for Sound Event Detection (SED) because terminal **global temporal pooling** destroys time coordinates permanently.

**Quick integer sanity check**: Suppose a `40`-frame clip contains a target sound on only `8` frames and silence on `32`. Broadcasting a positive clip tag across all `40` frames hits `100%` recall on the `8` active frames, yet turns all `32` silent frames into false positives—crashing frame precision to `8/40 = 20%`, frame `IoU` to `0.20`, and `F1` to `16/48 = 0.33` (`E07-04` reproduces clip `AP = 1.00` alongside frame `IoU = 0.19` across six clips). Dual-encoder pooling also causes **bag-of-sounds collapse**, failing to tell *"bark then bell"* from *"bell then bark."*

Looking past CLAP's global-pooling ceiling, audio understanding and paralinguistics split into four complementary topologies. Inspect the panoramic block diagram first to anchor system intuition before dissecting each route's blind spots and paralinguistic listening tests in §7.2–§7.3:

![Figure 7-ARCH-1: Four-route architecture comparison for audio understanding and paralinguistics (CLAP / SALMONN-Qwen2-Audio / Audio Flamingo 3 / Emotion2Vec-MiDashengLM)](../figures_en/svg/svg_arch_ch07_lalm_clap_af3_emotion2vec.svg)

Reading Figure 7-ARCH-1 left to right gives a compact 1-2-1 anatomy of all four routes:

- **CLAP Dual-Tower**: Encodes audio via HTSAT and text via RoBERTa onto a shared $L_2$ unit hypersphere, using symmetric InfoNCE (Eq. `7-1`) for millisecond zero-shot search—yet global pooling restricts it to clip-level matching.
- **SALMONN & Qwen2-Audio**: Concatenates Whisper (speech) and BEATs (environmental sound) frame by frame through a window Q-Former or order-preserving projector into the LLM space. Qwen2-Audio drops manual task tags, pairing activation LoRA with natural instruction following.
- **Audio Flamingo 3 / AF-Next**: Unifies speech, sound, and music inside AF-Whisper (keeping $\ge 12.5\ \mathrm{Hz}$), while AF-Next expands sliding-window context to **30 minutes** across dedicated Caption, Think, and Instruct variants.
- **Emotion2Vec & MiDashengLM**: Pairs frame-plus-utterance online teacher–student distillation (capturing laughs and sighs while SECap cuts lexical shortcuts) with `5 Hz` `Apache-2.0` efficient open encoding (source recipes in [HB-02 §4.4](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md#sec-4-4)).

---

<a name="sec-7-2"></a>

## 7.2 Large Audio Language Models, Music Understanding & Three Perceptual Blind Spots

CLAP collapses an entire clip into one vector, limiting open-ended Q&A. **Large Audio Language Models (LALMs)** connect an acoustic encoder, an order-preserving downsampling projector, and an instruction LLM so audio frames enter autoregressive reasoning directly.

![Figure 110: Typical LALM architecture flow for audio captioning and audio QA with perception bottlenecks](../figures_en/fig110_concept_lalm_caption_aqa.png)

Figure 110 illustrates how a 10-second clip passes through a unified encoder (`50 Hz`, 500 frames) and a 4-frame stacking projector (`12.5 Hz`, 125 frames) to preserve sequence order inside the LLM.

<a name="sec-7-2-1"></a>

### 7.2.1 Four Architectural Milestones & Evaluation Integrity Rules

Between 2023 and 2026, general audio backbones dismantled four consecutive walls—**incomplete perception, task overfitting, short context, and text forgetting**:

- **Dual-Tower Fusion & Activation Tuning (SALMONN, `2310.13289`)**: Concatenates frame-level Whisper (speech) and BEATs (non-speech) features via a window Q-Former, using lightweight cross-modal activation tuning to break multi-task overfitting.
- **Natural Instructions & Low-Hallucination Captioning (Qwen2-Audio / Qwen3-Omni-Captioner, `2407.10759` / `2509.17765`)**: Drops rigid task tags; Apache-2.0 `Qwen3-Omni-30B-A3B-Captioner` serves as a core teacher for Chapters 11–12 audio captioning.
- **Long-Horizon Temporal Grounding (Audio Flamingo 3 / AF-Next, `2507.08128` / `2604.10905`)**: Unifies perception under AF-Whisper (`AF3` ~`8.2B`), while `AF-Next` extends continuous audio to **30 minutes** across dedicated Captioner, Think, and Instruct variants (note NVIDIA OneWay non-commercial license `L12`).
- **Forgetting Protection & High-Throughput 5 Hz Open Tracks (DeSTA2.5-Audio / MiDashengLM-7B / Fun-Audio-Chat)**: `DeSTA2.5-Audio` (`2507.02768`) protects text capability via self-generated LLM targets; `MiDashengLM-7B` (`2508.03983`, Apache-2.0) compresses to `5 Hz` for `3.2×` throughput; `Fun-Audio-Chat` (`2512.20156`, Apache-2.0) uses `5 Hz` dual resolution for joint understanding and dialogue.

<a name="sec-7-2-2"></a>

### 7.2.2 MMAU / MMAR Methodological Guardrails & Frontier Plot

Three benchmarks anchor cross-chapter comparisons: **MMAU** evaluates speech, sound, and music understanding; **MMAU-Pro** filters out text-only shortcut items; and **MMAR** probes 1,000 multi-hop acoustic reasoning questions. Reading any leaderboard requires three strict guardrails: lock split versions (never mix original `test-mini` with patched `v05.15.25`), never pass a single subset (such as Sound alone) as an overall score, and separate sibling model variants (Captioner, Instruct, Think). Complete MMAU, MMAU-Pro, MMAR, and Daily-Omni leaderboards, enterprise model specs (including Nova 2 Omni and Gemini 3.7 Flash), and errata live centrally in [`ecosystem.html#tab-sota`](../site_en/ecosystem.html#tab-sota) and [HB-06 §2.1](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-2-1).

![Figure 36: 2025–2026 LALM comparison on MMAU and MMAR plus Step-Audio-R1 five-benchmark reasoning gains](../figures_en/fig36_ch07_mmau_mmar_leaderboard.png)

Figure 36 highlights two cross-generation trends: most generalist models score markedly lower on multi-hop `MMAR` (hatched ochre bars) than single-hop `MMAU` (blue bars), whereas adding acoustic-grounded `MGRD` distillation (§7.4) vaults `Step-Audio-R1` by `+39.6 pp` on `Big-Bench Audio` (`59.1% → 98.7%`).

<a name="sec-7-2-3"></a>

### 7.2.3 Three Structural Blind Spots: Temporal Blindness, Counting Collapse & Polyphonic Hallucination

Even models clearing 75% on general benchmarks face three harsh stress tests: event order (`TEMPO` `2608.29999`, `TAG-Bench` `2609.01542`), rapid pulse counting, and polyphonic overlap.

First is **global mean-pooling order blindness**. Averaging *"alarm then chime"* and *"chime then alarm"* across time is like pouring two opposite-ordered courses into a blender—addition commutes, so reversed frame sequences yield the **exact same mean vector**:

$$
\bar{\mathbf{x}}_{A\to B} = \frac{1}{T}\sum_{\ell=1}^{T}\mathbf{x}_{A\to B}[\ell]
= \frac{1}{T}\sum_{\ell=1}^{T}\mathbf{x}_{B\to A}[\ell] = \bar{\mathbf{x}}_{B\to A}
\tag{7-4}
$$

Here $\mathbf{x}_{A\to B}[\ell]$ and $\mathbf{x}_{B\to A}[\ell]$ denote acoustic features at frame $\ell$ for the reversed clips, $T$ is total frame count, and $\bar{\mathbf{x}}$ is the time-averaged pooled vector. **Quick integer sanity check**: Consider two 2-frame spectrograms: Clip 1 plays `(2, 0)` then `(0, 2)`, while Clip 2 plays `(0, 2)` then `(2, 0)`. Global mean pooling maps both to **`(1, 1)`** (cosine `1.0`, completely blind). Order-preserving flattening produces `(2, 0, 0, 2)` and `(0, 2, 2, 0)` with dot product **`0`** (perfectly orthogonal). Real speech pair `ch07_temporal_order_ab_vs_ba.wav` confirms the same gap: pooled cosine stays `1.00`, while flattened cosine separates to `0.28` (`E07-05`).

Second is **rapid pulse-counting collapse**. Counting five knocks spaced `110 ms` apart requires at least `2` frames per cycle (one peak, one valley) to keep gaps distinct, setting a Nyquist-like floor $f_r \ge 2 / \Delta t \approx 18.2\ \mathrm{Hz}$. Downsampling to `12.5 Hz` or `3 Hz` fills in the valleys, collapsing five knocks down to `2` or `1` (`E07-06`).

Third stems from acoustics itself: **images combine via occlusion, whereas sound waves combine via linear superposition**. A microphone diaphragm records only total air pressure $x(t) = \sum_m s_m(t)$. Simultaneous sources overlap transparently in the spectrogram, so broadband rain easily masks soft chimes or triggers world-knowledge hallucinations like phantom thunder.

![Figure 161: Multi-rate temporal pooling pulse-merging curves and 2D polyphonic event-counting collapse heatmap](../figures_en/fig161_ch07_event_counting_polyphonic_blindspot.png)

Figure 161 visualizes valley erasure under low frame rates on the left and the sharp accuracy cliff on the right as polyphonic source count $K$ grows from 1 to 4.

> **Blind Audition Suite (shared gain `0.55`; lower volume first)**: Three `2.4 s` real-source mixtures demonstrate linear superposition and order blindness. Pay special attention to the `1.20 s` midpoint of clip 3 ("male→female" vs. "female→male"): human ears split them instantly, yet Eq. `(7-4)` pooled cosine remains `1.00`:

| Audio Clip (16 kHz, shared gain `0.55`) | RMS / Peak (dBFS) | Real Sources & Listening Focus | Mechanism Proven |
|---|---|---|---|
| [ch07_scene_alarm_plus_voice.wav](../codes/chapters/ch07/audio/ch07_scene_alarm_plus_voice.wav) | $-13.14$ / $-1.56$ | Real siren sweep mixed with English male voice | Linear superposition; clip tags drop timestamps |
| [ch07_scene_rain_plus_chime.wav](../codes/chapters/ch07/audio/ch07_scene_rain_plus_chime.wav) | $-19.64$ / $-6.30$ | Real rain ambience over Bach piano | Broadband floor masks soft harmonics, inducing hallucinations |
| [ch07_temporal_order_ab_vs_ba.wav](../codes/chapters/ch07/audio/ch07_temporal_order_ab_vs_ba.wav) | $-18.28$ / $-4.20$ | First half male→female; second half female→male | Opposite order yet Eq. `(7-4)` pooled cosine equals `1.00` |

<a name="sec-7-2-4"></a>

### 7.2.4 Music Understanding: Raw Audio vs. Symbolic Notation Rift

Music comprehension involves chord inversions and polyphonic counterpoint, often pairing dedicated self-supervised music front-ends such as CQT-distilled **MERT** (`2306.00107`) and Mel-RVQ **MuQ** (`2501.01108`). Comparing symbolic **ChatMusician** (`2402.16153`, ABC notation) with raw-audio **Music-Flamingo** (`2511.10289`) reveals clear complementarity. Symbolic models nail exact semitones and meter with zero error, yet stay blind to vocal breathiness and room reverb. Raw-audio models capture timbre and mastering mood, but suffer frame collisions when `12.5 Hz` (`80 ms`) grids meet `160 BPM` thirty-second notes (`~47 ms`; worked in [Chapter 8 §8.2](08_music-sfx-av-generation.md), `E08-09`).

---

<a name="sec-7-3"></a>

## 7.3 Speech Emotion Recognition & Paralinguistics (Emotion2Vec, SECap & Sarcasm Audition)

Every vocal cue beyond literal words—emotion, sarcasm, sighs, laughter, and cadence dynamics—belongs to **paralinguistics**.

<a name="sec-7-3-1"></a>

### 7.3.1 Emotion Taxonomies, Acoustic Correlates & Evaluation Guardrails

Speech emotion recognition (SER) uses both **discrete categories** (such as IEMOCAP neutral, happy, angry, sad) and a **3D continuous space (Valence, Arousal, Dominance)**—dominance splits high-control anger (tense vocal folds) from low-control fear (tremulous breath) where 2D valence–arousal overlaps.

Breath flow and vocal-fold tension imprint directly onto two intuitive physical quantities. Relative pitch jitter divides mean frame-to-frame pitch jump by speaker mean $\bar{f}_0$, factoring out male/female pitch range to isolate vocal tremor. Spectral centroid treats each frequency bin $f_k$ as a ruler mark weighted by power $\lvert X[k, \ell]\rvert^2$, locating the energy center of mass so brighter, sharper speech shifts right:

$$
\mathrm{Jitter}_{\mathrm{rel}} = \frac{1}{|\mathcal{V}_{\mathrm{pair}}|\,\bar{f}_0}\sum_{\ell \in \mathcal{V}_{\mathrm{pair}}} \left|f_0[\ell+1] - f_0[\ell]\right|, \qquad
f_{\mathrm{cent}}[\ell] = \frac{\sum_{k=0}^{N_{\mathrm{fft}}/2} f_k\, |X[k, \ell]|^2}{\sum_{k=0}^{N_{\mathrm{fft}}/2} |X[k, \ell]|^2 + \epsilon}
\tag{7-5}
$$

Here $\mathcal{V}_{\mathrm{pair}}$ denotes consecutive voiced frame indices, $\bar{f}_0$ is speaker mean pitch, $f_k$ and $|X[k,\ell]|^2$ are frequency and power spectrum at bin $k$ and frame $\ell$, and $\epsilon$ prevents division by zero.

**Quick integer sanity check**: First, three consecutive voiced frames at `[100, 106, 100] Hz` (mean `~102 Hz`) jump by `6 Hz` per step, giving `~6%` relative jitter. Second, two spectral tones at `500 Hz` and `1500 Hz` with a `3:1` power ratio balance at `(1500 + 1500)/4 = 750 Hz`; flipping the ratio to `1:3` shifts the centroid right to **`1250 Hz`**. The three `2.4 s` real English clips below (shared gain `0.55`, `E07-07`) show these fingerprints across excited, calm, and hesitant speech (`57%` pause + `0.061` jitter):

| Audio Track (16 kHz, shared gain `0.55`) | RMS / Peak (dBFS) | $\bar{f}_0$ / Centroid (Hz) | Rate / Pause / Jitter | Paralinguistic Cue |
|---|---|---|---|---|
| [ch07_ser_excited_fast.wav](../codes/chapters/ch07/audio/ch07_ser_excited_fast.wav) | $-17.93$ / $-3.26$ | $197$ / $685$ | `5.8 Hz` / `11%` / — | High arousal, rapid pace, minimal breath gaps |
| [ch07_ser_calm_slow.wav](../codes/chapters/ch07/audio/ch07_ser_calm_slow.wav) | $-21.79$ / $-5.92$ | $94$ / $665$ | `2.9 Hz` / `34%` / — | Low arousal, measured pace, clear pauses |
| [ch07_ser_hesitant_pause.wav](../codes/chapters/ch07/audio/ch07_ser_hesitant_pause.wav) | $-24.85$ / $-5.92$ | $98$ / — | Disfluent / **`57%`** / **`0.061`** | Over half silence with elevated vocal tremor |

> **Minimal Operational Metrics Box (SER Guardrails)**: Neutral clips often exceed half a dataset, inflating micro-averaged **WA**. Always report macro-averaged **UA** (equal recall weight per class) and Macro-F1 alongside WA. For continuous valence/arousal, use **CCC** $\frac{2\rho\sigma_y\sigma_{\hat{y}}}{\sigma_y^2+\sigma_{\hat{y}}^2+(\mu_y-\mu_{\hat{y}})^2}$, whose denominator directly penalizes mean-offset bias.

<a name="sec-7-3-2"></a>

### 7.3.2 Representative Systems: From SSL Emotion Backbones to Audiovisual Attribution

Pure-audio emotion modeling rests on self-supervised teacher–student distillation in **emotion2vec / emotion2vec+** (`2312.15185`), which pairs frame and utterance objectives to capture laughter and sighs, and **SECap** (`2312.10381`), which minimizes mutual information with transcripts to describe vocal tone alone.

On the audiovisual side, **Emotion-LLaMA v1/v2** (`2406.11161`, `2601.16449`) and **Omni-Emotion** (`2501.09502`) fuse acoustic encoders with facial micro-expression features for cross-modal affect attribution.

<a name="sec-7-3-3"></a>

### 7.3.3 Two Engineering Traps: Cross-Corpus Shift & Audio Pack v2 Same-Sentence Sarcasm Blind Spot

**Trap 1: Cross-corpus domain shift**. Studio acting (IEMOCAP) and spontaneous podcasts (MSP-Podcast) sit on different pitch baselines: an angry male at `140 Hz` is still lower than a calm female at `200 Hz`, causing raw transfer UA to plunge 15–30 pp. Applying per-speaker z-normalization ($z = (x - \mu)/\sigma$) maps the angry male to `+2σ` and the calm female back to `0σ`, lifting transfer UA in `E07-08` from `0.70` to **`0.88`** without retraining.

**Trap 2: Same-sentence sarcasm text hijacking**. Audition the Audio Pack v2 English sarcasm pair below first. **Both clips speak the exact same six words—*"Oh great, you really nailed it!"***—yet paralinguistic delivery flips the intent 180 degrees:

> **Audio Pack v2 Same-Speaker, Same-Sentence English Sarcasm Audition (strictly shared `export_gain = 1.008`)**: Both `16 kHz` WAVs come from `omni_audio_pack_v2` (`controlled_tts_demo` offline controlled synthetic teaching pairs, explicitly labeled by provenance). Play sincere first, then ironic, tracking three sharp acoustic contrasts: **duration stretches `2.74×`** (`1.24 s → 3.40 s`), **median $f_0$ drops `137 Hz`** (`245 Hz → 109 Hz`), and **pitch range collapses over `2×`** (IQR `36 Hz → 18 Hz`, with a leading sigh and a `380 ms` deadpan pause):

| Audio Track (16 kHz, identical text: *"Oh great, you really nailed it!"*) | Duration | Median $f_0$ / $f_0$ IQR | RMS (dBFS) | Listening Focus (Zero Word Change) |
|---|---:|---:|---:|---|
| [sarcasm_en_sincere.wav](../assets/audio/v2/scenes/sarcasm_en_sincere.wav) | `1.24 s` | **`245 Hz` / `36 Hz`** | `-18.0` | Brisk tempo, elevated bright pitch—**sincere praise** |
| [sarcasm_en_ironic.wav](../assets/audio/v2/scenes/sarcasm_en_ironic.wav) | **`3.40 s`** | **`109 Hz` / `18 Hz`** | `-18.0` | Leading sigh + `380 ms` pause, flat low drawl—**deadpan sarcasm** |

Whenever a multimodal model trusts transcripts too heavily, sarcasm breaks it completely. Writing fused logits as a convex blend $\mathbf{z}(\alpha) = (1 - \alpha)\mathbf{z}_{\mathrm{aud}} + \alpha\mathbf{z}_{\mathrm{txt}}$, let $\Delta_a, \Delta_t > 0$ be the acoustic lead for the true class and text lead for the misleading literal class. Setting $(1-\alpha)\Delta_a = \alpha\Delta_t$ yields the **text-shortcut flip threshold $\alpha^*$**, paired on the right with SECap's information-bottleneck objective that minimizes emotion entropy $H(Y \mid \mathbf{z}_{\mathrm{emo}})$ while penalizing lexical mutual information $I(\mathbf{z}_{\mathrm{emo}}; \mathbf{w})$:

$$
\alpha^* = \frac{\Delta_a}{\Delta_a + \Delta_t}, \qquad
\min_{\phi}\; H(Y \mid \mathbf{z}_{\mathrm{emo}}) + \lambda_{\mathrm{mi}}\, I(\mathbf{z}_{\mathrm{emo}};\, \mathbf{w})
\tag{7-6}
$$

Here $\alpha^*$ denotes the lexical-shortcut flip threshold, $\Delta_a$ and $\Delta_t$ are acoustic and text margins, $H(Y\mid\mathbf{z}_{\mathrm{emo}})$ is conditional emotion entropy, and $I(\mathbf{z}_{\mathrm{emo}};\mathbf{w})$ is lexical mutual information weighted by $\lambda_{\mathrm{mi}}$.

**Quick integer sanity check**: Give ironic acoustics margin $\Delta_a = 4$ (sarcasm over sincere) and literal praise *"Oh great, you really nailed it!"* text margin $\Delta_t = 6$ (sincere over sarcasm). Eq. `(7-6)` immediately puts the flip threshold at $\alpha^* = 4 / (4 + 6) = \mathbf{0.40}$ (`E07-09` measures $\Delta_a=3.2,\; \Delta_t=4.0 \Rightarrow \alpha^* = 4/9 \approx 0.44$):

| Text Weight $\alpha$ | Acoustic Term $(1-\alpha)\Delta_a$ | Text Bias $-\alpha\Delta_t$ | Net Margin (Ironic − Sincere) | Model Verdict |
|---:|---:|---:|---:|---|
| `0.00` (audio only) | `+4.0` | `0.0` | **`+4.0`** | Detects deadpan sarcasm accurately |
| `0.25` (audio-led) | `+3.0` | `-1.5` | `+1.5` | Still predicts sarcasm correctly |
| **`0.40` (flip threshold)** | `+2.4` | `-2.4` | **`0.0`** | Exact acoustic–lexical tie |
| `0.50` (equal blend) | `+2.0` | `-3.0` | **`-1.0`** | **Text shortcut hijacks verdict to sincere** |
| `0.75` (text-led) | `+1.0` | `-4.5` | **`-3.5`** | High-confidence literal misread |

This simple threshold reveals the primary pitfall of production affect systems: even when the acoustic encoder cleanly captures `sarcasm_en_ironic.wav`'s `380 ms` pause and `137 Hz` median pitch drop, letting text fusion weight cross `0.40` lets literal praise veto the waveform outright. In §7.4, we will see this exact hijacking return in stealthier form once a model opens a long `<think>` chain.

![Figure 37: Transcript-only neutral emotion collapse versus prosody-fused confusion matrix recovery and valence–arousal space](../figures_en/fig37_ch07_ser_prosody_confusion.png)

Figure 37 confirms the experiment: stripping acoustics collapses roughly 40% of happy, angry, and sad clips into a "neutral black hole," whereas restoring pitch, energy, and rate lifts all four recalls to `84%–87%`.

---

<a name="sec-7-4"></a>

## 7.4 Acoustic Reasoning, Long-CoT Inverted Scaling & Test-Time Compute

Pure-text reasoning operates over clean, unambiguous symbols. Acoustic reasoning must anchor every logical step onto a continuous, overlapped, noisy physical soundscape.

> **RL Black-Box Interface Bridge (full proofs in [Chapter 13](13_audio-reinforcement-learning.md))**:
>
> - **RLVR**: scores final answers or timestamp IoU with binary `1/0` rewards.
> - **GRPO**: samples multiple chains per clip and reinforces only chains beating the group mean (§13.2.1).
> - **MGRD** (Modality-Grounded Rejection Distillation): applies a dual gate before self-distillation, discarding even correct answers whose reasoning contradicts the raw audio (§13.3.2).

<a name="sec-7-4-1"></a>

### 7.4.1 From Audio-CoT to Inverted Scaling: Watching Sarcasm Unravel in `<think>`

Early acoustic reasoning (`Audio-CoT`, `Audio-Reasoner`, `R1-AQA` `2503.11197`, `Omni-R1`) uncovered an anomaly rarely seen in text LLMs: **letting an audio model write longer `<think>` chains often lowers accuracy**. **Step-Audio-R1** (`2511.15848`) calls this **Inverted Scaling**, diagnosed as **Textual Surrogate Reasoning (TSR)** and cured via **Acoustic-Driven Thinking (ATT)**.

Returning to [`sarcasm_en_ironic.wav`](../assets/audio/v2/scenes/sarcasm_en_ironic.wav) (*"Oh great, you really nailed it!"*—`3.40 s` drawl, `109 Hz` flat pitch, leading sigh, and `380 ms` pause), compare two `<think>` traces side by side to watch long text erase acoustic truth:

```text
Input audio: sarcasm_en_ironic.wav (3.40 s, median f0 109 Hz, IQR 18 Hz, sigh + 380 ms pause)
=============================================================================================
[LEFT: TSR Drift <think> (Longer = Worse)]     | [RIGHT: ATT Grounded <think> (Audio-Locked)]
1. Transcript: "Oh great, you really nailed it!"| 1. [0.0-3.4s] Words: "Oh great, you really nailed it!"
2. "Great" and "nailed it" express strong      | 2. [0.0-0.6s] Audible leading sigh; duration 3.40 s
   praise and clear satisfaction.              |    (2.74x slower than brisk sincere praise).
3. The exclamation mark signals enthusiasm.    | 3. [0.7-3.4s] Pitch drops to 109 Hz with flat IQR
4. (Step 150: audio attention drops < 13%!)    |    (18 Hz) and a cold 380 ms mid-utterance pause.
5. Self-reinforces its own written words       | 4. (Step audio attention stays >= 45% throughout)
   "praise / satisfaction / enthusiasm"...     | 5. Severe acoustic-lexical conflict -> Deadpan
6. (Step 500: audio attention falls to 1%!)    |    sarcasm!                            [PASS]
7. Verdict: Sincere enthusiastic praise [FAIL] |
```

<a name="sec-7-4-2"></a>

### 7.4.2 Attention-Dilution Master Equation & the Inverted-Scaling Peak

Think of the audio prefix as $T_a$ spectrogram evidence cards on a desk. Every `<think>` text token stacks one more same-modality note card onto the desk—and accumulating self-written notes creates a **self-echo boost ($\lambda_{\mathrm{echo}} s$)**. At step $s$, $T_a$ audio keys (baseline logit `0`) compete against $s$ text keys (modality affinity $\Delta_{\mathrm{mod}} + \lambda_{\mathrm{echo}} s$) inside Softmax, giving step attention $A_{\mathrm{aud}}(s)$ and chain mean $\bar{A}_{\mathrm{aud}}(L_{\mathrm{cot}})$ (calibrated across this chapter at $T_a=200,\; \Delta_{\mathrm{mod}}=1.6,\; \lambda_{\mathrm{echo}}=0.004$, `E07-10`):

$$
A_{\mathrm{aud}}(s) = \frac{T_a}{T_a + s\,\exp\!\left(\Delta_{\mathrm{mod}} + \lambda_{\mathrm{echo}} s\right)}, \qquad
\bar{A}_{\mathrm{aud}}(L_{\mathrm{cot}}) = \frac{1}{L_{\mathrm{cot}}}\sum_{s=1}^{L_{\mathrm{cot}}} A_{\mathrm{aud}}(s)
\tag{7-7}
$$

Here $T_a$ denotes audio prefix key count, $s$ is the decode step, $\Delta_{\mathrm{mod}}$ is text modality affinity, $\lambda_{\mathrm{echo}}$ is the self-echo growth rate, and $A_{\mathrm{aud}}(s), \bar{A}_{\mathrm{aud}}(L_{\mathrm{cot}})$ are step and chain-average audio attention shares.

**Quick sanity check & dilution progression**: With $e^{1.6} \approx 5$ and $T_a = 200$, step `1` faces text competition `1 × 5 = 5`, keeping audio at `200 / 205 ≈ 98%`. By step `60`, text competition hits `378` and audio falls to `35%`. By step `500`, self-echo pushes the exponent to $e^{3.6} \approx 37$, exploding competition to `18,300` and crushing audio attention to **`1.1%`**. Turning off self-echo ($\lambda_{\mathrm{echo}} = 0$) leaves `7.5%` at step `500`, proving self-echo drives the cliff (`E07-10`):

| Decode Step $s$ | Multiplier $e^{1.6+0.004s}$ | Text Competition $s\,e^{1.6+0.004s}$ | Step Audio Share $A_{\mathrm{aud}}(s)$ | Chain Mean $\bar{A}_{\mathrm{aud}}(s)$ |
|---:|---:|---:|---:|---:|
| `1` | `5.0` | `5` | **`97.6%`** | `97.6%` |
| `20` | `5.4` | `107` | `65.1%` | `79.6%` |
| `60` | `6.3` | `378` | `34.6%` | `57.9%` |
| `150` | `9.0` | `1,354` | `12.9%` | `35.9%` |
| **`500`** | **`36.6`** | **`18,299`** | **`1.1%`** | **`13.8%`** |

![Figure 7-SVG-1: Long-CoT audio attention dilution versus mean-pooling temporal order blindness](../figures_en/svg/svg_ch07_attn_dilution.svg)

Figure 7-SVG-1 contrasts exponential self-echo collapse (red), echo-free decay (dashed orange), and the ATT grounding floor (green $\ge 45\%$) on the left, while mirroring Eq. `(7-4)`'s order blindness ("laugh-then-scold" vs. "scold-then-laugh") on the right.

Blending acoustic grounding $g(L_{\mathrm{cot}})$ with diminishing reasoning gain $p_{\mathrm{ideal}}(L_{\mathrm{cot}}) = p_0 + \Delta p_{\mathrm{reason}}(1 - e^{-L_{\mathrm{cot}}/L_0})$ against text-only guessing $p_{\mathrm{surr}} < p_0$ yields expected accuracy ($p_0=0.58,\; \Delta p_{\mathrm{reason}}=0.34,\; L_0=45,\; p_{\mathrm{surr}}=0.42$, `E07-11`):

$$
\mathrm{Acc}(L_{\mathrm{cot}}) = g(L_{\mathrm{cot}})\, p_{\mathrm{ideal}}(L_{\mathrm{cot}}) + \left(1 - g(L_{\mathrm{cot}})\right) p_{\mathrm{surr}}
\tag{7-8}
$$

Here $g(L_{\mathrm{cot}})$ denotes acoustic grounding at chain length $L_{\mathrm{cot}}$, $p_{\mathrm{ideal}}(L_{\mathrm{cot}})$ is the fully grounded reasoning ceiling, and $p_{\mathrm{surr}}$ is the audio-detached text baseline. Naive TSR peaks at **`L* = 44`** (`66.2%`) before dilution drags `L = 400` down to **`50.4%`**. Enforcing an MGRD grounding floor $g_{\mathrm{MGRD}} \ge 0.78$ (matching step ATT $\ge 45\%$) climbs steadily to **`81.0%`** at `L = 400`—a **`+30.6 pp`** net swing:

| Chain Length $L_{\mathrm{cot}}$ | Chain Audio Mean $\bar{A}_{\mathrm{aud}}$ | Grounded Ceiling $p_{\mathrm{ideal}}$ | Naive TSR Accuracy | MGRD Grounded Accuracy (floor `0.78`) |
|---:|---:|---:|---:|---:|
| `0` | `100.0%` | `58.0%` | `58.0%` | `58.0%` |
| `20` | `79.6%` | `70.2%` | `64.5%` | `64.5%` |
| **`44` (exact peak $L^*$)** | `65.0%` | `79.2%` | **`66.2%`** | `71.0%` |
| **`400` (long chain)** | `16.9%` | `92.0%` | **`50.4%` (-15.7 pp)** | **`81.0%` (+30.6 pp)** |

<details data-pdf-mode="open-compact">
<summary>Proof Drawer: First-Order Inverted-Scaling Peak Condition & Two-Regime Limits</summary>

Setting $\frac{\mathrm{d}\mathrm{Acc}}{\mathrm{d}L} = g(L)p'_{\mathrm{ideal}}(L) + g'(L)(p_{\mathrm{ideal}}(L) - p_{\mathrm{surr}}) = 0$ shows positive reasoning gain dominating short chains until analytical peak $L^*=44$ (`E07-11` coarse grid hits `40`; Fig. 38a simulation peaks at `48–50`), after which negative dilution pulls accuracy toward text prior `0.42`. Locking $g_{\mathrm{floor}}=0.78$ sets $g'(L)=0$ at long lengths, converging monotonically to $0.78 \times 0.92 + 0.22 \times 0.42 = 0.81$.

</details>

![Figure 38: Audio-CoT inverted scaling versus modality-grounded scaling and step-level audio attention dilution simulation](../figures_en/fig38_ch07_audio_cot_inverted_scaling.png)

Figure 38 shows naive inversion versus monotonic MGRD scaling on the left, while the right panel marks step `179` where step audio attention $A_{\mathrm{aud}}(s)$ breaches the `10%` warning line.

<a name="sec-7-4-3"></a>

### 7.4.3 Four Complementary Routes to Break Inverted Scaling

Four research routes keep long `<think>` chains anchored to raw sound:

| Solution Route & Representative Systems | Core Grounding Mechanism | Key Measured Anchors & Boundaries |
|---|---|---|
| **Modality-Grounded Rejection Distillation**<br>**Step-Audio-R1 / R1.5** (`2511.15848` / `2604.25719`) | MGRD dual gate drops "right answer, ungrounded trace" shortcuts (`E07-12` filters 5/12 chains, raising mean grounding from `0.60` to **`0.82`**) | R1 (32B open) lifts 5-benchmark S2T mean from `68.3%` to **`83.6%`**; R1.5 replaces rigid templates with rubric generative judges |
| **Two-Stage Self-Emergent Reflection**<br>**Audio-DeepThinker** / **Audio-Cogito** (`2604.18187` / `2604.12527`) | Skips manual long-CoT SFT cold start; incentivizes emergent reflection and acoustic self-checks | DeepThinker (Interspeech 2026) hits MMAU `78.5%`, MMAR `74.0%`; routing shifts concentrate in upper MoE layers |
| **Waveform-Level Dynamic Rubrics**<br>**AudioRubrics-7B** (`2608.02831`) | Builds per-clip grading rubrics straight from raw waveforms with group-relative dynamic weights | Compact 7B scale reaches MMAU `78.0%`, MMAR `65.8%` |
| **Annotation-Free Self-Supervised Rewards**<br>**Audio-R1** (`2610.34609`) | Turns sound discrimination, masked acoustic infilling, and segment reordering into zero-label rewards | Hits `70.3%` on MMAR and transfers zero-shot to open Q&A |

![Figure 111: TSR failure on a sarcastic utterance and Step-Audio-R1 three-stage MGRD iterative distillation pipeline](../figures_en/fig111_concept_inverted_scaling_mgrd.png)

Figure 111 closes the visual loop between TSR drift on sarcasm (`65% → 13% → 2%` audio attention) and three-stage MGRD distillation (cold start → dual-gate grounding filter → iterative SFT+GRPO). Connecting front-end acoustics, unanchored long-CoT blindness, Step-Audio-R1/R1.5 grounded reasoning, `replay_segment` inspection, and §7.5's AudioSAE/SARSteer inference surgery exposes both lanes of an anti-blindness system at once:

![Figure 7-ARCH-2: Anti-blindness acoustic reasoning and mechanistic steering loop (Audio-Reasoner / Step-Audio-R1 / AudioSAE-SARSteer)](../figures_en/svg/svg_arch_ch07_audio_reasoning_r1_audiosae.svg)

Following the grounded bottom lane of Figure 7-ARCH-2, trace a **3-step Audio-CoT end-to-end walkthrough (Input → Think → Answer)** on two repository clips—English sarcasm [`sarcasm_en_ironic.wav`](../assets/audio/v2/scenes/sarcasm_en_ironic.wav) (*"Oh great, you really nailed it!"*) and overlapping scene [`ch07_scene_alarm_plus_voice.wav`](../codes/chapters/ch07/audio/ch07_scene_alarm_plus_voice.wav) (open Step-Audio-R1 recipes in [HB-02 §4.6](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md#sec-4-6)):

| Reasoning Step | Case A: [`sarcasm_en_ironic.wav`](../assets/audio/v2/scenes/sarcasm_en_ironic.wav) (Sarcasm Verdict) | Case B: [`ch07_scene_alarm_plus_voice.wav`](../codes/chapters/ch07/audio/ch07_scene_alarm_plus_voice.wav) (Scene Grounding) | Anti-Blindness Guardrail |
|---|---|---|---|
| **Input Stream** | `16 kHz → 25 Hz` frames (`3.40 s`) + raw waveform kept; prompt: *"Is the speaker giving sincere praise?"* | `16 kHz → 25 Hz` frames (`2.40 s`, siren + male voice) + raw wave; prompt: *"Which starts first, and do they overlap?"* | Never apply terminal global mean pooling (prevents Eq. `7-4` order blindness) |
| **Step 1 · Coarse Anchor** | Reads literal words *"Oh great, you really nailed it!"* while logging acoustic anchors: `3.40 s` drawl (`2.74×` slower) and `[0.0–0.6 s]` leading sigh | Detects active broadband siren sweep alongside English male speech; flags candidate overlap `[0.2–2.2 s]` | ATT holds per-step audio attention at `>= 45%` |
| **Step 2 · Replay & Counterfactual Check** | Invokes `replay_segment(0.6, 3.4, fps=100)` confirming median $f_0 = 109\ \mathrm{Hz}$, flat IQR `18 Hz`, and a `380 ms` deadpan pause; MGRD masking verifies audio removal flips verdict to sincere | Invokes `replay_segment(0.0, 1.0, fps=100)` to inspect onset order and spectral separation, avoiding `12.5 Hz` blurring of rapid sweeps | Breaks naive `Audio-Reasoner` TSR collapse past $L^*=44$ and open hallucinations |
| **Step 3 · Steering & Verdict** | Passes AudioSAE ($\gamma \in [1.15, 1.25]$) to suppress non-speech hallucinations; verdict: **acute acoustic-lexical conflict → deadpan sarcasm** (`81.0%` grounded accuracy at `L=400`) | Passes AudioSAE to block phantom background events; verdict: **siren sweep and male voice overlap linearly with exact onset/offset timestamps** | Keep $\gamma \le 1.8$; always apply benign-subspace orthogonalization in SARSteer |

<a name="sec-7-4-4"></a>

### 7.4.4 Long-Horizon Multi-Hop, AV Hijacking & Open-Ended Hallucinations

Beyond 30 minutes or inside live video streams, three newer walls appear (full benchmark catalog in [`ecosystem.html#tab-sota`](../site_en/ecosystem.html#tab-sota) and [HB-06 §1](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-1)):

- **Long-horizon multi-hop breaks**: `AF-Next` pins 30-minute audio with `[t_start, t_end]` anchors, yet hour-scale **VoiceGiraffe** (`2605.27976`) and **SAKURA** (`2505.13237`) reveal models often hear hop 1 correctly but break on hop 2 world knowledge.
- **Visual hijacking of audio**: At 2 FPS, video tokens outnumber audio by over 10×; when visual plus text margins outweigh audio, models invent sounds to match the frame (`Daily-Omni` exceeds `85%`, while tighter `WorldSense` still hovers at `63%–65%`).
- **Open-ended audio hallucinations**: Multiple-choice benchmarks hide fabrication; **MISHAP-Bench** (12,000 open-ended rubric items) shows even frontier long-context closed models hallucinate on over 30% of open queries.

<a name="sec-7-4-5"></a>

### 7.4.5 Test-Time Compute Scaling: Counterfactual Checks, Replay Tools & Think-While-Speaking

Test-time scaling bypasses single-chain dilution along three orthogonal axes:

- **Acoustic counterfactual verifiers** mask target audio spans and check probability drops to reject answers guessed from text alone ([Not All Audio Counts, `2612.13543v1`](https://arxiv.org/html/2612.13543v1)).
- **Tool-augmented Audio CoT** keeps the raw waveform on hand, scanning at low frame rate before invoking `replay_segment(t1, t2, fps=100)` or Chapter 8 source separation to defeat `E07-06` counting collapse.
- **Streaming think-while-speaking** (`Step-Audio-R1.1`, `StepAudio 3 Realtime` `2609.14005`, `Gemini Live 1` (`gemini-live-1`)) pairs dual-brain decoupling or tiered `thinking_level` to keep startup fast while reasoning in the background (Chapters 9–10).

---

<a name="sec-7-5"></a>

## 7.5 [★★ Advanced] Mechanistic Interpretability: Layer U-Curve & Training-Free Hallucination Steering

<a name="sec-7-5-1"></a>

### 7.5.1 The Layer U-Curve & Diagnosing "Looked Right, Spoke Wrong"

[Chapter 2](02_acoustic-frontends-ssl.md) already established the shallow-to-deep "acoustics → phonemes → semantics" progression in SSL encoders. For multimodal hallucination audits, **layer-wise probing** adds one crucial paralinguistic rule—**speaker and prosody cues follow a U-shaped resurgence**. Across a 12-layer encoder (Pasad et al. `2107.04734`, LoRA-Whisper `2509.08454`, `E07-13`), linear speaker separability starts high (`L1: 85%`), dips sharply mid-stack as phoneme invariance takes over (`L7: 23%`), and rebounds in deep layers for reconstruction or task heads (`L12: 64%`).

Yet linear decodability only proves information *exists*, not that the model *used* it. Two surgical tools separate correlation from cause. First, **Logit / LatentLens** (`2602.00462`, `2611.25789`) projects intermediate states straight into the vocabulary, frequently catching cases where 80% of attention tracks true siren frames while the output predicts a hallucinated class (`E07-14`). Second, **causal activation patching** works like circuit-board repair: overwriting layer $l$ of a corrupted forward pass with clean activations identifies true cross-modal causal hubs only where the output logit margin snaps back ($\Delta\mathrm{IE}(l) > 0$, `E07-15`).

<a name="sec-7-5-2"></a>

### 7.5.2 Training-Free Hallucination Steering & Orthogonal Safety Intuition (AudioSAE & SARSteer)

Once a causal layer is found, why not simply zero out an offending neuron? Individual neurons are **polysemantic**—each encodes overlapping acoustic concepts, so zeroing one harms normal speech. **AudioSAE** (EACL 2026, `2602.05027`; also `2606.07473`, `2605.12225`) projects hidden states into an overcomplete monosemantic dictionary giving hallucinations, whispers, and laughter separate drawers. At inference, when a hallucination feature fires, **residual-preserving subtraction** removes only that single dictionary direction while leaving the unreconstructed residual untouched—using suppression slightly above 1 ($\gamma \in [1.15, 1.25]$) to counter $L_1$ shrinkage and cutting ~**70%** of non-speech hallucinations with virtually zero WER loss. Similarly, **SARSteer** (`2510.17633`) projects its safety-refusal vector orthogonal to benign speech subspaces before steering, eliminating benign over-refusal drift completely.

![Figure 39: 12-layer encoder probing hierarchy and AudioSAE Eqs. 7-12/7-13 inference-time steering tradeoff](../figures_en/fig39_ch07_mech_interp_probing_sae.png)

![Figure 112: Mechanistic interpretability workflow—layer probing, causal activation patching, and monosemantic AudioSAE steering](../figures_en/fig112_concept_audio_sae_patching.png)

Figures 39 and 112 tie the three-step loop together (probe → patch for cause → steer monosemantically): Figure 39(b) marks $\gamma = 1.25$ as the sweet spot slashing hallucinations cleanly before $\gamma > 1.8$ starts degrading normal ASR. Complete matrix formulations reside in Volume II and the optional drawer below.

<details data-pdf-mode="open-compact">
<summary>Optional Math Drawer (Full Details in Volume II): Ridge Probes, Logit Lens, Causal Indirect Effect & AudioSAE / SARSteer Matrices (Eqs. 7-9 – 7-13; E07-13 – E07-16)</summary>

**(1) Layer-Wise Ridge Probe & Selectivity (Eq. 7-9; `E07-13`)**: On centered layer-$l$ states $\tilde{\mathbf{H}}^{(l)}\in\mathbb{R}^{N\times d}$ and labels $\tilde{\mathbf{Y}}\in\mathbb{R}^{N\times C}$ ($\lambda > 0$), subtracting random-label control accuracy $\mathrm{Acc}_{\mathrm{ctrl}}(l)$ gives true selectivity $S_{\mathrm{sel}}(l)$:

$$
\mathbf{W}^{*(l)} = \left(\tilde{\mathbf{H}}^{(l)\top}\tilde{\mathbf{H}}^{(l)} + \lambda \mathbf{I}_d\right)^{-1} \tilde{\mathbf{H}}^{(l)\top}\tilde{\mathbf{Y}}, \qquad
S_{\mathrm{sel}}(l) = \mathrm{Acc}_{\mathrm{task}}(l) - \mathrm{Acc}_{\mathrm{ctrl}}(l)
\tag{7-9}
$$

**(2) Logit Lens Projection & KL Convergence (Eq. 7-10; `E07-14`)**: Applying `RMSNorm` and final unembedding $\mathbf{W}_U \in \mathbb{R}^{V\times d}$ reads early vocabulary distributions and tracks distance to the final layer:

$$
\mathbf{p}^{(l)} = \operatorname{Softmax}\!\left(\mathbf{W}_U\,\operatorname{RMSNorm}\!\left(\mathbf{h}^{(l)}\right)\right), \qquad
d_{\mathrm{KL}}^{(l)} = D_{\mathrm{KL}}\!\left(\mathbf{p}^{(L)} \,\|\, \mathbf{p}^{(l)}\right)
\tag{7-10}
$$

**(3) Causal Activation Patching & Layer Marginal Write (Eq. 7-11; `E07-15`)**: With target-minus-distractor logit margin $m$, patching clean layer $l$ into a corrupted run yields $m_{\mathrm{patch}}^{(l)}$:

$$
\mathrm{IE}(l) = m_{\mathrm{patch}}^{(l)} - m_{\mathrm{corrupt}}, \qquad
\mathrm{IE}_{\mathrm{norm}}(l) = \frac{m_{\mathrm{patch}}^{(l)} - m_{\mathrm{corrupt}}}{m_{\mathrm{clean}} - m_{\mathrm{corrupt}}}, \qquad
\Delta\mathrm{IE}(l) = \mathrm{IE}(l) - \mathrm{IE}(l - 1)
\tag{7-11}
$$

**(4) Overcomplete AudioSAE Objective & Residual-Preserving / SARSteer Orthogonal Steering (Eqs. 7-12, 7-13; `E07-16`)**: Unit-norm decoder columns prevent scaling shortcuts; inference preserves $(\mathbf{x} - \hat{\mathbf{x}})$ at $\gamma = 1 - \alpha \in [1.15, 1.25]$, while `SARSteer` orthogonalizes against benign basis $\mathbf{Q}_{\mathrm{safe}}$:

$$
\begin{aligned}
\mathbf{z} &= \operatorname{ReLU}\!\left(\mathbf{W}_{\mathrm{enc}}(\mathbf{x} - \mathbf{b}_{\mathrm{dec}}) + \mathbf{b}_{\mathrm{enc}}\right) \in \mathbb{R}_{\ge 0}^{d_{\mathrm{sae}}}, \qquad
\hat{\mathbf{x}} = \mathbf{W}_{\mathrm{dec}}\mathbf{z} + \mathbf{b}_{\mathrm{dec}}, \\
\mathcal{L}_{\mathrm{SAE}}(\mathbf{x}) &= \|\mathbf{x} - \hat{\mathbf{x}}\|_2^2 + \lambda_1 \|\mathbf{z}\|_1, \qquad
\|\mathbf{W}_{\mathrm{dec}, :, j}\|_2 = 1 \;\;\forall j
\end{aligned}
\tag{7-12}
$$

$$
\tilde{\mathbf{x}} = \mathbf{x} - \gamma\, z_{j^*}\, \mathbf{W}_{\mathrm{dec}, :, j^*}, \qquad
\mathbf{v}_{\perp} = \frac{\left(\mathbf{I} - \mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top\right)\mathbf{v}_{\mathrm{ref}}}{\left\|\left(\mathbf{I} - \mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top\right)\mathbf{v}_{\mathrm{ref}}\right\|_2}, \qquad
\mathbf{h}' = \mathbf{h} + \eta\,\mathbf{v}_{\perp}
\tag{7-13}
$$

In `E07-16`, $\gamma = 1.15$ cuts hallucination firing by `95%` with zero clean-speech loss, while `SARSteer` zeroes benign-subspace drift cleanly. At scale, Top-$K$ or JumpReLU SAEs mitigate dead features (`2509.24793`, `2606.11400`, `2602.01247`).

</details>

---

<a name="sec-7-6"></a>

## 7.6 Failure Boundaries, Engineering Selection & Standalone Workbook (E07-01 – E07-16)

<a name="sec-7-6-1"></a>

### 7.6.1 Chapter-Wide Falsifiable Failure-Boundary Ledger

- **CLAP global-pooling time blindness**: Applying pooled clip vectors to localization sustains clip `AP` near `1.0` while crashing frame `IoU` below `0.25` and holding reversed $A\to B$ vs. $B\to A$ cosine identically at `1.0`.
- **Low-rate pulse & rapid-note collapse**: Pooling below $2 / \Delta t_{\mathrm{event}}$ erases inter-peak valleys, causing systematic under-counting and fast-note collisions.
- **SER domain shift & sarcasm hijacking**: Omitting per-speaker z-norm drops cross-corpus UA over `15 pp`; letting $\alpha > \Delta_a / (\Delta_a + \Delta_t)$ without contrastive sarcasm pairs causes high-confidence literal misreads.
- **Ungrounded TSR inversion & open hallucinations**: Ungrounded `<think>` chains past $L^* = 44$ score worse than short chains; multiple-choice tests mask open-ended fabrication (MISHAP-Bench).
- **Correlation-as-causation & safety over-refusal**: Intervening on high-probe layers without verifying $\mathrm{IE}(l) > 0$, or steering refusal without orthogonal projection against benign speech, degrades normal comprehension.

<a name="sec-7-6-2"></a>

### 7.6.2 Engineering Selection Matrix

| Production Need & Core Constraints | Recommended Starting Route | Key Config & Anti-Failure Guardrails | Cross-Chapter Link |
|---|---|---|---|
| **Zero-shot retrieval & scoring** | LAION-CLAP / MS-CLAP | Keep large negative batches + temperature clamp; refine near-synonym prompts | Ch. 8 reranking |
| **Open captioning, long audio & music** | MiDashengLM-7B / Qwen3-Omni-Captioner / AF-Next (NC) / Music-Flamingo | Keep $\ge 12.5\ \mathrm{Hz}$ for counting/timing; avoid NC `L12` commercially | Ch. 8 music gen; [`ecosystem.html#tab-license`](../site_en/ecosystem.html#tab-license) |
| **Emotion & sarcasm recognition** | emotion2vec+ + SECap / Emotion-LLaMA v2 / Omni-Emotion | Report UA + Macro-F1; enable per-speaker z-norm + same-sentence sarcasm pairs | Ch. 4 rich ASR; Ch. 15 |
| **Multi-hop & live reasoning** | Step-Audio-R1 / Audio-DeepThinker / AudioRubrics-7B / Audio-R1 | Use MGRD, counterfactual checks, or high-fps replay tools against TSR | Ch. 9–10 duplex; Ch. 13 RL |
| **Hallucination audit & steering** | Ridge probe + LatentLens + Causal Patching + AudioSAE + SARSteer | Verify $\Delta\mathrm{IE}$ first; steer with residual preservation at $\gamma \in [1.15, 1.25]$ | Ch. 4 hallucinations; Ch. 16 |

> **Baton Pass (`Ch 7 → Ch 8`)**: You have now completed the full comprehension pipeline—hearing diverse soundscapes, catching paralinguistic sarcasm, keeping long reasoning chains anchored to raw sound, and opening the black box to steer hallucinations away. Understanding the world naturally leads to creating it. [Chapter 8: Music, Sound Effects & Unified Audiovisual Generation](08_music-sfx-av-generation.md) flips the lens from perception to synthesis, dissecting how Diffusion Transformers (DiTs) compose multi-track music, spatial sound effects, and millisecond-locked audiovisual video—turning this chapter's CLAP scoring and frame-rate bounds directly into Chapter 8's rerankers and quality rulers.

### Hands-On Micro-Toy & Standalone Workbook (E07-01 – E07-16, including CAP-07)

> To keep the main text focused on core principles without spoiling answers inline, all **16 zero-GPU exercises (`E07-01 – E07-16`)** and the standalone system design capstone **`CAP-07`** live in Volume III.
>
- **10-Second Audible-Collapse Micro-Toy (`toy13`)**: Run `.venv/bin/python scripts/omni_lab.py toy 13` to hear identical wording (*"Oh great, you really nailed it!"*) flip from text-only Audio-Blind failure to accurate sarcasm detection using pitch $f_0$, pause ratio, and 4–8 kHz breathiness ratio (supports `--in your_voice.wav` and `--student` check for `E07-01`).
- **Open full workbook & step-by-step solutions**: [Chapter 7: General Audio Understanding, Paralinguistics, Acoustic Reasoning & Mechanistic Interpretability Workbook (16 exercises, including CAP-07)](../exercises_en/ex07_audio-understanding-reasoning.md) · [CAP-07 System Design Capstone](../exercises_en/ex07_audio-understanding-reasoning.md#cap-07)
- **Check student implementation**: `.venv/bin/python scripts/omni_lab.py check E07-01` or `check ch07`

## Primary Sources & Further Reading

1. **Acoustic Encoders, Corpora & CLAP Family**: Gemmeke et al. (2017), *AudioSet* (ICASSP); Kim et al. (2019), *AudioCaps* (`N19-1011`); Drossos et al. (2020), *Clotho* ([arXiv:1910.09387](https://arxiv.org/abs/1910.09387)); Mei et al. (2023), *WavCaps* ([arXiv:2303.17395](https://arxiv.org/abs/2303.17395)); Gong et al. (2021), *AST* ([arXiv:2104.01778](https://arxiv.org/abs/2104.01778)); Koutini et al. (2021), *PaSST* ([arXiv:2110.05069](https://arxiv.org/abs/2110.05069)); Chen et al. (2022), *BEATs* ([arXiv:2212.09058](https://arxiv.org/abs/2212.09058)); Chen et al. (2024), *EAT* ([arXiv:2401.03497](https://arxiv.org/abs/2401.03497)); Elizalde et al. (2022/2023), *CLAP & MS-CLAP* ([arXiv:2206.04769](https://arxiv.org/abs/2206.04769), [arXiv:2309.05767](https://arxiv.org/abs/2309.05767)); Wu et al. (2022), *LAION-CLAP* ([arXiv:2211.06687](https://arxiv.org/abs/2211.06687)).
2. **LALMs, Music Understanding & Benchmarks**: Tang et al. (2023), *SALMONN* ([arXiv:2310.13289](https://arxiv.org/abs/2310.13289)); Chu et al. (2024), *Qwen2-Audio* ([arXiv:2407.10759](https://arxiv.org/abs/2407.10759)); Xu et al. (2025) / Qwen Team (2026), *Qwen3-Omni & Qwen3.5-Omni* ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765), [arXiv:2604.15804](https://arxiv.org/abs/2604.15804)); Goel et al. (2025) / Ghosh et al. (2025/2026), *Audio Flamingo 3, Music-Flamingo & AF-Next* ([arXiv:2507.08128](https://arxiv.org/abs/2507.08128), [arXiv:2511.10289](https://arxiv.org/abs/2511.10289), [arXiv:2604.10905](https://arxiv.org/abs/2604.10905)); Li et al. (2023), *MERT* ([arXiv:2306.00107](https://arxiv.org/abs/2306.00107)); Yuan et al. (2024), *ChatMusician* ([arXiv:2402.16153](https://arxiv.org/abs/2402.16153)); Zhu et al. (2025), *MuQ* ([arXiv:2501.01108](https://arxiv.org/abs/2501.01108)); Lu et al. (2025), *DeSTA2.5-Audio* ([arXiv:2507.02768](https://arxiv.org/abs/2507.02768)); Dinkel et al. (2025), *MiDashengLM* ([arXiv:2508.03983](https://arxiv.org/abs/2508.03983)); Tongyi Fun Team (2025), *Fun-Audio-Chat* ([arXiv:2512.20156](https://arxiv.org/abs/2512.20156)); Sakshi et al. (2024), *MMAU* ([arXiv:2410.19168](https://arxiv.org/abs/2410.19168)); Ma et al. (2025), *MMAR* ([arXiv:2505.13032](https://arxiv.org/abs/2505.13032)); Kumar et al. (2025), *MMAU-Pro* ([arXiv:2508.13992](https://arxiv.org/abs/2508.13992)); Kulkarni et al. (2026), *TEMPO* ([arXiv:2608.29999](https://arxiv.org/abs/2608.29999)); Dai et al. (2026), *TAG-Bench* ([arXiv:2609.01542](https://arxiv.org/abs/2609.01542)); Google DeepMind *MISHAP-Bench* (2026).
3. **Paralinguistics & Acoustic Reasoning**: Ma et al. (2023), *emotion2vec* ([arXiv:2312.15185](https://arxiv.org/abs/2312.15185)); Xu et al. (2023), *SECap* ([arXiv:2312.10381](https://arxiv.org/abs/2312.10381)); Cheng et al. (2024) / Peng et al. (2026), *Emotion-LLaMA v1/v2* ([arXiv:2406.11161](https://arxiv.org/abs/2406.11161), [arXiv:2601.16449](https://arxiv.org/abs/2601.16449)); Yang et al. (2025), *Omni-Emotion* ([arXiv:2501.09502](https://arxiv.org/abs/2501.09502)); Li et al. (2025), *R1-AQA* ([arXiv:2503.11197](https://arxiv.org/abs/2503.11197)); Tian et al. (2025) / Zhang et al. (2026), *Step-Audio-R1 & R1.5* ([arXiv:2511.15848](https://arxiv.org/abs/2511.15848), [arXiv:2604.25719](https://arxiv.org/abs/2604.25719)); Lin et al. (2026), *StepAudio 3 Realtime* ([arXiv:2609.14005](https://arxiv.org/abs/2609.14005)); He et al. (2026), *Audio-DeepThinker* ([arXiv:2604.18187](https://arxiv.org/abs/2604.18187)); *Audio-Cogito* ([arXiv:2604.12527](https://arxiv.org/abs/2604.12527)); Yu et al. (2026), *AudioRubrics* ([arXiv:2608.02831](https://arxiv.org/abs/2608.02831)); Jeong et al. (2026), *Audio-R1* ([arXiv:2610.34609](https://arxiv.org/abs/2610.34609)); Yang et al. (2025), *SAKURA* ([arXiv:2505.13237](https://arxiv.org/abs/2505.13237)); Zhou et al. (2025), *Daily-Omni* ([arXiv:2505.17862](https://arxiv.org/abs/2505.17862)); Ye et al. (2026), *VoiceGiraffe* ([arXiv:2605.27976](https://arxiv.org/abs/2605.27976)); *Not All Audio Counts* ([arXiv:2612.13543](https://arxiv.org/abs/2612.13543)).
4. **Mechanistic Interpretability, AudioSAE & Steering**: Pasad et al. (2021), *Layer-wise Analysis of SSL Speech* ([arXiv:2107.04734](https://arxiv.org/abs/2107.04734)); Ma et al. (2025), *LoRA-Whisper SER Interpretability* ([arXiv:2509.08454](https://arxiv.org/abs/2509.08454)); Mariotte et al. (2025), *Audio Foundation Model SAEs* ([arXiv:2509.24793](https://arxiv.org/abs/2509.24793)); Lin et al. (2025), *SARSteer* ([arXiv:2510.17633](https://arxiv.org/abs/2510.17633)); Krojer et al. (2026), *LatentLens* ([arXiv:2602.00462](https://arxiv.org/abs/2602.00462)); Sun et al. (2026), *From Attention to Semantics* ([arXiv:2611.25789](https://arxiv.org/abs/2611.25789)); Maghsoudi et al. (2026), *Causal Subspaces in Brain-to-Speech* ([arXiv:2602.01247](https://arxiv.org/abs/2602.01247)); Aparin et al. (2026), *AudioSAE & Whisper Steering* ([arXiv:2602.05027](https://arxiv.org/abs/2602.05027), [arXiv:2606.07473](https://arxiv.org/abs/2606.07473)); Pluth et al. (2026), *Whisper SAEs* ([arXiv:2605.12225](https://arxiv.org/abs/2605.12225)); Lin & Lee (2026), *Steering Where to Listen* ([arXiv:2606.11400](https://arxiv.org/abs/2606.11400)).
