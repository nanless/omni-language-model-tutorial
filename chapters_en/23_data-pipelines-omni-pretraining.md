# Chapter 23 · Dual-Track Audio Data Curation and Omni-Modal Pretraining

🌐 [简体中文](../chapters/23_data-pipelines-omni-pretraining.md) ｜ **English**

> **Vol.4 Opening Role and Reading Roadmap**: Vol.3 pushed live voice-assistant serving, heterogeneous quantization, and millisecond barge-in rollback right up to the hardware roof. Yet no matter how fast an inference engine runs, an omni-modal backbone's auditory ceiling is locked in long before raw recordings reach the training cluster. This chapter bridges dual-track audio curation and the `JIT-17` pre-ingestion inspection gate (§23.1), a unified audit of eight flagship omni-modal pretraining curricula alongside text-replay anti-forgetting dynamics (§23.2), and transparent multi-GPU pretraining mechanics—`G33` variable-length sequence packing with 3D TMRoPE boundary resets, `FSDP2` parameter sharding, `Ulysses` and `Ring Attention` sequence parallelism, and mixed-precision master-weight safeguards (§23.3).
>
> - **Dual-Track Routing (`Skip-to-Delta`)**: Engineers already comfortable with text LLM pretraining, Lhotse bucketing, and `FlashAttention varlen` can skim the frame-rate compute accounting in §23.1.1 and jump straight to the six-axis dual-track thresholds in §23.1.2, the `JIT-17` decontamination audit in §23.1.3, the eight-flagship unfreezing matrix in §23.2.2, and the `FSDP2` plus `Ulysses / Ring` GQA sequence-parallelism traps in §23.3.2. Beginners and algorithm-focused readers should read sequentially to trace raw audio end-to-end from curation and packing to distributed pretraining.
> - **Prerequisite Self-Check (3 Questions)**: (1) Why do `12.5 Hz` and `50 Hz` audio frame rates differ by `16×` in long-sequence self-attention cost? (2) Why does 3D TMRoPE bind temporal, height, and width rotary coordinates to every multimodal token ([Vol.2 Chapter 12](12_omni-backbone-tmrope-deltanet.md))? (3) Why must spoken language streams warm-start from a mature text LLM instead of training from scratch on raw speech tokens?
> - **Time Budget**: Dual-track thresholds, eight-flagship matrix, and parallelism table **25 min** | Full derivations, hand checks, and `G33` verification **70 min** | Running `g33_varlen_packing_tmrope_reset.py`, `toy08_data_collapse.py`, and `Sim-09 / Sim-21` **30 min**.
> - **Kernels and Interactive Workbenches**: Paired with pure-NumPy kernel [`g33_varlen_packing_tmrope_reset.py`](../codes/kernels/g33_varlen_packing_tmrope_reset.py) (`G33`) and micro-toy [`toy08_data_collapse.py`](../codes/toys/toy08_data_collapse.py) (`Toy 08`), plus offline interactive labs [Sim-09: Multi-Domain Temperature Mixing and Text-Replay Anti-Forgetting Lab](../assets/readme/lab/sim09_data_mix_replay.html?lang=en) and [Sim-21: Variable-Length Packing Mask and Format Sandbox](../assets/readme/lab/sim21_token_packing_mask_formats.html?lang=en).

A speech team expanding a 7B omni-modal understanding model with `100,000` hours of Mandarin audio reused their TTS group's mature cleaning pipeline. Every clip was resampled to `24 kHz`, stripped of background music via source separation, and filtered through two hard gates: `DNSMOS OVRL >= 3.0` and immediate rejection whenever speaker overlap exceeded `20%`. After convergence, clean studio character error rate dropped impressively to `2.5%`. In live traffic, however, the model failed repeatedly: emergency calls drowned out ambulance sirens, overlapping meeting turns lost half the speakers, and `8 kHz` narrowband telephony recognition collapsed.

That production incident exposes the first watershed rule of audio data engineering. **A clean-speech funnel built for speech generation (TTS, codecs, and Talker heads) pursues the exact opposite physical objective of an acoustic-understanding pipeline (Thinker, ASR, and soundscape reasoning).** Generation models need interference stripped away to learn crisp timbre and stable prosody. Understanding models must stay sharp amid sirens, background music, reverberation, telephony bandwidth limits, and overlapping talkers. Forcing both onto one cleaning line turns over-cleaned corpora into "laboratory deafness." Starting from this dual-track split, the chapter traces every training curriculum, memory bill, and communication cost across eight flagship systems.

> **Minimal Operational Metrics Box (full definitions and four audio evaluation rules live in the Vol.5 evaluation chapter)**
>
> - **Anti-Double-Counting Duration Rules**: Corpus subsets often nest strictly inside one another (for example, `WenetSpeech4TTS` satisfies `Premium ⊂ Standard ⊂ Basic`). Total duration must sum mutually exclusive shards rather than nested tiers, and multi-version releases such as `YODAS v1` and `v3` must never be summed across versions.
> - **Four-Layer License Isolation and Consent**: Open audio assets must be audited across four distinct layers—code, weights, raw audio, and downstream dependencies. In this chapter, `[Commercial Green]` permits closed-source commercial training and deployment, `[Conditional Yellow]` requires attribution, share-alike, or provenance compliance, and `[Non-Commercial Red]` restricts usage to non-commercial research unless separate licensing is secured.
> - **Proxy Scores Are Not Human Listening Tests**: `DNSMOS` and `UTMOS` act only as coarse proxy filters with measurement jitter and accent bias. Overly strict cutoffs systematically delete soft speech, whispers, children's voices, and deep registers, so rejected buckets must be spot-listened before archiving.

### Core Notation Quick Reference

| Symbol | Meaning and Engineering Intuition | First Appears |
|---|---|---|
| $f_r,\ f_{95},\ \mathrm{SNR}$ | Discrete or continuous audio frame rate, 95% spectral-energy cutoff frequency, and signal-to-noise ratio | §23.1.1 |
| $\hat{q}_i,\ \tau_{\mathrm{dns}},\ \pi_c,\ \mathrm{Prec}$ | Noisy quality proxy score, pass threshold, clean prior fraction, and admitted-set purity | §23.1.2 |
| $s,\ b,\ r,\ s^*$ | Acoustic 4-gram Jaccard similarity, LSH band count, rows per band, and transition threshold | §23.1.3 |
| $\Delta\tau,\ \mathrm{SyncMargin},\ \rho_{\mathrm{real}},\ \sigma_\infty^2$ | Audio-visual lag, synchronization peak margin, human anchor ratio, and recursive steady-state variance | §23.1.3 |
| $N_m,\ \gamma,\ \rho_{\mathrm{interleave}},\ T_{\mathrm{mix}}$ | Token count of modality $m$, length-decay exponent, ARIA interleaving ratio, and mixing temperature | §23.2.1 |
| $\rho_{\mathrm{txt}},\ \Delta_\infty,\ H_{\mathrm{bi}}$ | Text-replay fraction, steady-state capability drift ceiling, and bimodal harmonic mean | §23.2.3 |
| $\mathrm{cu\_seqlens},\ \mathbf{M}_{\mathrm{pack}},\ (t, h, w)$ | Cumulative packed sequence boundaries, block-diagonal causal mask, and 3D TMRoPE coordinates | §23.3.1 |
| $P,\ N_{\mathrm{gpu}},\ n_{\mathrm{kv}},\ B_{\mathrm{eff}}$ | Parallelism degree or parameter count, GPU count, GQA key-value heads, and effective global batch size | §23.3.2 |

---

<a name="sec-23-1"></a>

## 23.1 Frame-Rate Compute Tax, Dual-Track Audio Curation, and the `JIT-17` Gate

Building an omni-modal foundation model does not begin by launching a hundred-GPU cluster. It starts with two upstream ledgers: the quadratic compute tax that raw audio frame rates impose on Transformer self-attention, and the dual-track curation and decontamination barriers that guard raw recordings before they touch disk.

<a name="sec-23-1-1"></a>

### 23.1.1 The Frame-Rate Compute Tax and Text-LLM Warm-Starting

At normal conversational pace, a person utters `3–4` English words or `4–5` Mandarin characters per second, corresponding to roughly `4–6` subword tokens in a text LLM. That exact same second of audio turns into `12.5`, `25`, or even `50` acoustic frames after a neural codec or continuous speech encoder. Flattening eight residual vector quantization (RVQ) layers along time inflates one second into hundreds of tokens. Let $D_{\mathrm{sec}}$ be the active clip duration in seconds, $f_r$ the backbone audio frame rate in `Hz`, and $Q_{\mathrm{eff}}$ the number of unrolled audio tokens per time step. Sequence length $L_{\mathrm{aud}}$ and standard quadratic self-attention compute $C_{\mathrm{attn}}$ satisfy:

$$
L_{\mathrm{aud}} = Q_{\mathrm{eff}}\, f_r\, D_{\mathrm{sec}}, \qquad
C_{\mathrm{attn}}(L_{\mathrm{aud}}) \propto L_{\mathrm{aud}}^{2} = \left(Q_{\mathrm{eff}}\, f_r\, D_{\mathrm{sec}}\right)^{2}
\tag{23-1}
$$

Here, $D_{\mathrm{sec}}$ denotes clip duration in seconds, $f_r$ represents the audio frame rate entering the language backbone, $Q_{\mathrm{eff}}$ denotes the number of unfolded codebooks or parallel slots per frame, $L_{\mathrm{aud}}$ is the total audio sequence length, and $C_{\mathrm{attn}}$ denotes quadratic self-attention complexity.

**Quick mental check on the frame-rate tax**: Take a `60 s` support call with $Q_{\mathrm{eff}} = 1$. At `50 Hz`, the sequence stretches to `3,000` tokens. Compressing the frame rate `4×` via strided convolutions to `12.5 Hz` shrinks the sequence to `750` tokens, slashing attention cost to $(1/4)^2 = \mathbf{1/16}$. Folding further to `6.25 Hz` macro-blocks—as in `MiMo-Audio` or the four-layer strided stem of `Qwen3.5-Omni`—compresses the call to `375` tokens and cuts self-attention compute by **`64×`**.

Frame-rate inflation wastes far more than FLOPs; it also dilutes **semantic information density**. Empirical scaling-law analysis (`arXiv:2404.00685`) shows that pretraining a language model from scratch on discrete speech tokens demands far more compute per semantic unit than text. Under a fixed compute budget, speech-only cold starts shrink the optimal parameter count several-fold and struggle to develop complex reasoning or coding. Modern omni-modal Thinkers therefore abandon cold-start speech pretraining in favor of the **warm-start paradigm established by TWIST (`2305.13009`) and AudioPaLM (`2306.12925`)**. They anchor on a text backbone already trained on trillions of tokens, graft hearing onto it via a low-frame-rate encoder and lightweight projector, and run interleaved audio-text continual pretraining.

![Figure 23-1: Speech-only versus text-only pretraining scaling tax, optimal parameter shrinkage under fixed compute, and text-initialized interleaving gains](../figures_en/fig155_ch09_scaling_laws_bit_penalty.png)

*Figure 23-1 contrasts speech-only cold starts (red) against text-initialized interleaved continual pretraining (cyan) under matched compute. Grafting low-rate semantic features onto a mature language backbone bypasses the early scaling tax while preserving native text reasoning.*

<a name="sec-23-1-2"></a>

### 23.1.2 Dual-Track Audio Curation: Six-Axis Watershed Between Track-T and Track-S

The opening "clean-speech deafness" incident delivers a simple engineering rule: **audio cleaning is never a single funnel, but a physically forked dual-track pipeline split at ingestion by downstream objective**. Corpora serving auditory understanding, ASR, soundscape events, music comprehension, and full-duplex listening enter **Track-T (Understanding / Natural-Audio Track)**. Corpora serving TTS, zero-shot voice cloning, and neural vocoder training enter **Track-S (Speech-Generation / Clean Track)**. Their engineering gates diverge across six core axes:

| Curation Axis | Track-T (Understanding / Soundscape / Music / Duplex) | Track-S (Talker / TTS / Vocoder Clean Track) | Measured Damage of Feeding Track-S to Understanding |
|---|---|---|---|
| **D1 · Sample Rate and Effective Bandwidth $f_{95}$** | Primary `16 kHz` (keep `24/48 kHz` for music and scenes); compute 95% energy cutoff $f_{95}$, **tag and retain** telephony narrowband ($f_{95} < 3.8\ \mathrm{kHz}$); drop clipping `> 1%`, DC offset, and phase-inverted files | Source floor `>= 24 kHz` (`44.1 kHz` in `Emilia2`); reject fake upsampled audio with $f_{95} < 7.5\ \mathrm{kHz}$; normalize loudness to `-23 LUFS` | Real `8 kHz` telephone support and far-field calls suffer sharp recognition collapse |
| **D2 · Background Music and Acoustic Events** | **Skip `BS-RoFormer` / `UVR` separation**; preserve sirens, crying, applause, traffic, and music beds; drop only pure silence or white noise (active RMS `< -50 dBFS` over `> 85%` of frames) | Mandatory source separation (`BS-RoFormer`, `2309.02612`) to strip accompaniment and ambient noise into dry vocals | Emergency siren alerts, sound-event localization, and music reasoning degrade systematically |
| **D3 · Multi-Speaker Overlap and Diarization** | **Deliberately retain `10%–45%` overlapped speech** (meetings, podcasts, barge-in); generate millisecond `.rttm` and multi-speaker transcripts via `pyannote` (`1911.01255`) or `Sortformer` (`2507.18446`) | Discard clips with `> 0%–20%` speaker overlap; cluster speaker IDs into clean single-voice cloning pairs | Overlapping meetings and full-duplex user interruptions break down in production |
| **D4 · VAD Segmentation and Context Window** | Segment via Silero / FSMN-VAD (`min_speech=250 ms`, `min_silence=400 ms`, `pad=150 ms`); stitch continuous context into **`30 s–10 min` long windows** with global offsets | Cut strict **`3–30 s` single-speaker prosodic phrases**, preserving breath tails without cross-utterance long stitching | Model develops a 30-second short-term memory ceiling and loses multi-minute coreference |
| **D5 · SNR and Quality Proxy Gating** | **Avoid a blanket `DNSMOS >= 3.0` cutoff**; stratify by estimated SNR (`>= 15 dB` at `50%`, `5–15 dB` at `35%`, `< 5 dB` at `15%`), explicitly exempting high-energy non-speech events | Strictly reject **`DNSMOS OVRL < 3.0`** (`>= 4.0` for premium tiers) and `SNR < 10 dB`; typical duration retention is `20%–35%` | Funnel throws away `65%–80%` of wild acoustic diversity and non-speech events in one stroke |
| **D6 · Pseudo-Labeling and Hallucination Gates** | **Four hard gates**: (1) Whisper triple threshold (`compression_ratio > 2.4`, `avg_logprob < -1.0`, `no_speech_prob > 0.6`); (2) physical speaking rate (Mandarin `1.5–9.0` chars/s, English `1.0–6.0` words/s); (3) dual-ASR agreement (`> 15%` diff dropped); (4) caption grounding (flag CLAP `< 0.22` and block visual hallucination captions) | Word-level forced alignment and punctuation recovery via `WhisperX` (`2303.00747`); drop mismatch rate `> 3%` to prevent skipped words or loops | Silence-segment boilerplate loops (such as `"Please like and subscribe"`) bake into backbone weights |

Even inside Track-S, where strict noise removal is genuinely required, proxy thresholds cannot be cranked upward blindly. Both `DNSMOS` (`2010.15258`) and `UTMOS` (`2204.02152`) are noisy observers of human listening quality. Suppose a clip has true quality $q_i$ and receives a noisy proxy score $\hat{q}_i = q_i + \epsilon_i$, where observation noise satisfies $\epsilon_i \sim \mathcal{N}(0, \sigma_q^2)$ with typical jitter $\sigma_q \approx 0.18$. By Gaussian symmetry, a single clip passes gate $\tau_{\mathrm{dns}}$ with probability $\Phi\bigl((q_i - \tau_{\mathrm{dns}})/\sigma_q\bigr)$. Combining the pre-gate clean prior $\pi_c$ with the group pass rates $\mu_1, \mu_0$ for truly clean ($c=1$) and noisy ($c=0$) audio yields the admitted Bayesian purity:

$$
\begin{aligned}
P(\hat{q}_i \ge \tau_{\mathrm{dns}} \mid q_i) &= \Phi\!\left(\frac{q_i - \tau_{\mathrm{dns}}}{\sigma_q}\right), \qquad
\mu_y(\tau_{\mathrm{dns}}) \triangleq \mathbb{E}\!\left[\Phi\!\left(\frac{q - \tau_{\mathrm{dns}}}{\sigma_q}\right) \;\middle|\; c = y\right], \\
\mathrm{Prec}(\tau_{\mathrm{dns}}) &= \frac{\pi_c\,\mu_1(\tau_{\mathrm{dns}})}{\pi_c\,\mu_1(\tau_{\mathrm{dns}}) + (1 - \pi_c)\,\mu_0(\tau_{\mathrm{dns}})}
\end{aligned}
\tag{23-2}
$$

Here, $\Phi(\cdot)$ denotes the standard normal cumulative distribution function, $\sigma_q$ represents random proxy-scorer jitter, $\tau_{\mathrm{dns}}$ is the admission cutoff, $c \in \{0, 1\}$ is the true cleanliness label, $\pi_c$ denotes the pre-gate clean prior fraction, and $\mathrm{Prec}(\tau_{\mathrm{dns}}) \in [0, 1]$ is the resulting purity of the admitted pool.

**Intuitive check and degenerate limits**: Consider warm conversational speech with true quality $q = 3.2$ under $\sigma_q = 0.18$ jitter. At $\tau_{\mathrm{dns}} = 3.0$, its $+1.1\sigma_q$ margin gives an **`87%`** pass rate. Pushing the threshold to `3.5` drops that exact clip $1.7\sigma_q$ below the bar, crashing its pass rate under **`5%`** so more than 95% of good clips are wrongly discarded. Across a full batch ($\pi_c = 65\%$), raising $\tau_{\mathrm{dns}}$ from `3.0` to `3.5` nudges purity up by only `3.5 pp` (`96.3%` to `99.8%`), yet slashes clean recall nearly in half from `95.1%` to `56.0%`. Checking boundary limits confirms the math: as $\sigma_q \to 0^+$, Eq. `(23-2)` reduces to an exact hard threshold; as $\sigma_q \to \infty$, $\mu_1 = \mu_0 = 0.5$ gives $\mathrm{Prec} \equiv \pi_c$, so quality gating collapses completely.

![Figure 23-2: Dual-track audio curation funnel and DNSMOS threshold false-rejection knee](../figures_en/svg/svg_ch11_data_funnel.svg)

*Figure 23-2 maps the branch point at ingestion: Track-S channels generation corpora through separation, diarization, and DNSMOS gating, whereas Track-T bypasses separation and harsh quality gates to preserve authentic backgrounds and overlapping speakers.*

![Figure 23-3: Six-stage Emilia-Pipe wild-audio curation survival curve, residual noise attenuation, and DNSMOS threshold sweep](../figures_en/fig54_ch11_emilia_data_funnel.png)

*Figure 23-3 (left) tracks `4,000` simulated wild recordings across six cleaning stages, lifting SNR from `13.1 dB` to `16.3 dB` with `36.2%` net duration kept. On the right, the sweep pinpoints the yield-purity sweet spot at $\tau_{\mathrm{dns}} = 3.0$ (`98.6%` purity), beyond which retention plunges to `4.2%` past `3.5`.*

**Listening Comparison Group 1: Real Noisy Clipped Speech vs. Clean Reference (lower volume before playback)**. Both clips share an explicit export gain of `1.46` ([manifest](../codes/chapters/ch09/audio/MANIFEST.json)), letting you hear the acoustic contrast between clipped wild audio with background music and a clean single-speaker reference:

| Audio Sample (`16 kHz` Mono) | Duration | Listening Cues and Measured Acoustics |
|---|---:|---|
| [ch09_wild_noisy_bgm_clipped.wav](../codes/chapters/ch09/audio/ch09_wild_noisy_bgm_clipped.wav) | `3.20 s` | `0.26–2.18 s` speech masked by music and crowd noise (SNR `-2.2 dB`, `0.92%` clipping); `2.18–3.20 s` pure background noise |
| [ch09_emilia_cleaned_speech.wav](../codes/chapters/ch09/audio/ch09_emilia_cleaned_speech.wav) | `1.92 s` | `0.00–1.92 s` clean female reference voice (SNR `44.5 dB`); compare consonant onsets and formant clarity |

#### Case-03: End-to-End Routing Trace Across Three Repository Recordings

Routing three bundled recordings through the dual-track pipeline shows how Track-T rescues valuable wild audio rejected by Track-S, while both tracks jointly block useless noise and benchmark leaks:

| Pipeline Stage | Sample A · Wild Speech with Music (Rescued by Both) | Sample B · `5 dB` Cafe Multi-Speaker Mix (Track Split) | Sample C · Pure Crowd Babble / Benchmark Leak (Rejected by Both) |
|---|---|---|---|
| **Raw Input Asset** | [ch09_wild_noisy_bgm_clipped.wav](../codes/chapters/ch09/audio/ch09_wild_noisy_bgm_clipped.wav) (`3.20 s`, SNR `-2.2 dB`) | [hero_cafe_mix_snr5db.wav](../assets/audio/v2/hero/hero_cafe_mix_snr5db.wav) (`3.20 s`, real cafe overlap mix) | [env_cafe_babble_real.wav](../assets/audio/real_voice/downloaded/env_cafe_babble_real.wav) (`4.00 s` pure babble) or suspected benchmark copy |
| **Track-S Clean Decision** | `BS-RoFormer` strips music and isolates dry speech (compare [ch09_emilia_cleaned_speech.wav](../codes/chapters/ch09/audio/ch09_emilia_cleaned_speech.wav)); admitted if `DNSMOS >= 3.0` | Same-class speech masking cannot be cleanly separated; overlap `> 20%` and `DNSMOS < 3.0` trigger **immediate rejection** at S4/S5 | No target speaker or hit on speaker/13-gram contamination denylist triggers hard veto |
| **Track-T Understanding Decision** | Preserves raw mix, tags joint music-plus-speech events, and enters multimodal understanding pool after dual-ASR check | Bypasses source separation and harsh DNSMOS gate; keeps raw overlap with `.rttm` speaker spans in low/mid-SNR pool | Uninformative stationary noise enters capped negative sampling; benchmark leak hits are purged from both tracks |
| **Final Disposition** | Packed into sequential `.tar` shard with four-layer license metadata | Admitted to Track-T noise-robust shard; logged in Track-S rejection audit | Recorded in rejection ledger; barred from every training shard |

<a name="sec-23-1-3"></a>

### 23.1.3 Acoustic Deduplication, Audio-Visual Sync, and the `JIT-17` Pre-Ingestion Gate

Cleaning individual clips gets you only halfway. Million-hour web pools conceal four hidden hazards: cross-platform re-encoded duplicates, same-speaker train-test leakage, lip-audio desynchronization, and viral license contamination. Production pipelines neutralize these with two quantitative filters followed by the **`JIT-17` seventeen-item admission gate**.

**(1) Acoustic MinHash LSH Deduplication and Speaker Disjointness**: Once a podcast or short video is re-encoded in MP3 or Opus or slightly trimmed, file-level byte hashes fail completely. The standard remedy slices layer-1 semantic tokens (`12.5–25 Hz`) into overlapping 4-grams, computes $K = b \cdot r$ independent MinHash signatures, and splits them into $b$ bands of $r$ rows. Matching all $r$ rows within one band (AND) occurs with probability $s^r$, and colliding on any band (OR) flags a duplicate candidate, producing a sharp S-curve hit probability and transition threshold $s^*$:

$$
P_{\mathrm{hit}}(s; b, r) = 1 - \left(1 - s^r\right)^b, \qquad
s^* \approx \left(\frac{1}{b}\right)^{1/r}
\tag{23-3}
$$

Here, $s \in [0, 1]$ denotes the Jaccard similarity between two clips' acoustic 4-gram sets, $b$ is the number of LSH bands, $r$ is the row count per band, and $s^*$ represents the similarity threshold where detection climbs to roughly $1 - e^{-1} \approx 63\%$.

**Quick integer sanity check**: Set $r = 2$ and $b = 4$. For moderately similar clips ($s = 0.5$), intra-band AND lowers single-band collision to $0.5^2 = 25\%$, so the miss rate across 4 bands drops to $(3/4)^4 \approx 32\%$, giving a **`68%`** hit rate. For unrelated audio ($s = 0.1$), single-band collision is only $1\%$, keeping overall false positives near **`4%`**. Production clusters favor $K = 128$ with **$b = 16, r = 8$** ($s^* \approx 0.71$), catching **`94.7%`** of near-duplicates ($s = 0.80$) while falsely merging just **`0.1%`** of unrelated clips ($s = 0.30$). Remember one blind spot: when the same speaker reads a brand-new sentence, 4-gram overlap equals `0`, so LSH misses it completely. You must layer speaker-embedding clustering (linking clips with cosine similarity $\ge 0.75$) to enforce **speaker-disjoint splits** and shut down train-test leakage.

**(2) Audio-Visual Spatiotemporal Synchronization**: For omni-modal video corpora, split hard shot cuts first, then run `Synchformer` (`2401.16423`) over a lag search window $[-\tau_{\max}, \tau_{\max}]$ to evaluate mean cosine cross-correlation and peak salience margin:

$$
\begin{aligned}
S(\Delta\tau) &= \frac{1}{T}\sum_{t=1}^{T} \frac{\langle \mathbf{v}_t, \mathbf{a}_{t+\Delta\tau}\rangle}{\|\mathbf{v}_t\|_2\,\|\mathbf{a}_{t+\Delta\tau}\|_2}, \\
\Delta\hat{\tau} &= \arg\max_{\Delta\tau \in [-\tau_{\max}, \tau_{\max}]} S(\Delta\tau), \qquad
\mathrm{SyncMargin} = S(\Delta\hat{\tau}) - \operatorname{median}_{\Delta\tau} S(\Delta\tau)
\end{aligned}
\tag{23-4}
$$

Here, $\Delta\tau = t_{\mathrm{audio}} - t_{\mathrm{video}}$ denotes audio lag relative to video (positive means audio arrives late), $\mathbf{v}_t$ and $\mathbf{a}_{t+\Delta\tau}$ represent visual and time-shifted audio features at step $t$, $T$ is the valid overlap frame count, and $\mathrm{SyncMargin}$ denotes peak prominence above the global median (typical floor $\ge 0.20$). Under broadcast standard ITU-R BT.1359, tight audio-visual sync requires $\Delta\tau \in [-45, +125]\ \mathrm{ms}$ because humans spot early audio far sooner than late audio. Off-screen voiceovers fail `SyncMargin < 0.20` even if noise creates a minor bump, cleanly routing them to audio-only shards.

**(3) The `JIT-17` Seventeen-Point Pre-Ingestion Audit Gate**: Whether scraped in-house or aggregated from open releases, every shard must clear all 17 checks before `.tar` packing to block leakage, synthetic shortcuts, and license traps:

| Audit Group (IDs) | Mandatory Checks and Quantifiable Pass Thresholds | Failure Impact and Real Corpus Traps |
|---|---|---|
| **A · Physical Acoustics (`J01–J04`)** | `J01` verify true bandwidth $f_{95}$; `J02` clipping `<= 1%` and zero DC offset; `J03` stereo phase-inversion check; `J04` duration and active speech ratio (drop or cap `> 85%` silence) | Fake upsampled clips dull Track-S vocoder highs; phase-inverted stereo collapses voice energy when downmixed to mono |
| **B · Deduplication and Leakage (`J05–J08`)** | `J05` acoustic 4-gram MinHash LSH (`b=16, r=8`); `J06` text 13-gram check against read-only eval vaults (`LibriSpeech / GigaSpeech DEV·TEST / MMAU / VoiceBench`); `J07` speaker-embedding disjointness (zero cross-split pairs `>= 0.75`); `J08` speaker metadata split verification | Training on `Common Voice` (`1912.06670`) `validated.tsv` leaks `dev/test` speakers, so always read `train.tsv`; `Clotho v2.1` (`1910.09387`) requires purging duplicate cross-split `sound_id` entries |
| **C · Pseudo-Labels and Shortcuts (`J09–J13`)** | `J09` Whisper triple gate against silence hallucinations; `J10` physical rate bounds (Mandarin `1.5–9.0` chars/s, English `1.0–6.0` words/s); `J11` dual-ASR check (drop `> 15%` gap); `J12` caption grounding (CLAP + SED cross-check); `J13` **real-vs-synthetic separability audit** (downweight and perturb channel if linear probe AUC spikes) | `YODAS` (`2406.00899` / `2609.29448`) `manual` subtitles should not enter SFT without dual-ASR filtering; uniform roll-off or silence headers in TTS let models exploit synthetic shortcuts |
| **D · Accounting and Four-Layer Licenses (`J14–J17`)** | `J14` four-layer license split (code/weights/audio/deps); `J15` mutually exclusive subset arithmetic reconciliation; `J16` AV `SyncMargin >= 0.20` and ITU window check; `J17` random human spot-listening on `>= 200` rejected clips for accent or whisper bias | `WenetSpeech4TTS` (`2406.05763`) nests strictly (`Premium 945 h ⊂ Standard 4,056 h ⊂ Basic 7,226 h`), so true total is `Basic 7,226 h + Rest 5,574 h = 12,800 h` rather than summing four tiers; original `Emilia` (`2407.05361`) carries `[Non-Commercial Red · CC BY-NC]`, so commercial use must switch to `Emilia-YODAS` (`2501.15907`, `[Commercial Green]`); `AISHELL-4` (`2104.03603`) is `[Conditional Yellow · CC BY-SA 4.0]`; `VoxPopuli` (`2101.00390`) has `[Commercial Green · CC0]` audio but `[Non-Commercial Red · CC BY-NC]` official weights |

<a name="sec-23-1-4"></a>

### 23.1.4 Defending Against Recursive Synthetic Model Collapse (`Toy 08` Verification)

Large-scale omni-modal pretraining and dialogue augmentation routinely blend in TTS-synthesized audio. Yet **recursive model collapse** (Shumailov et al., *Nature* 2024) strikes acoustic prosody with exceptional severity. Low-temperature or nucleus decoding trims expressive prosody tails every generation by a variance contraction factor $\gamma_{\mathrm{dec}} < 1$, while finite-sample estimation pulls variance toward the sample mean by $1 - 1/n_{\mathrm{eff}}$, combining into a per-generation decay $\alpha = \gamma_{\mathrm{dec}}(1 - 1/n_{\mathrm{eff}})$. If every generation retains a fixed human anchor fraction $\rho_{\mathrm{real}}$ alongside $1 - \rho_{\mathrm{real}}$ synthetic audio generated by the prior checkpoint, expected prosody variance at generation $g$ and its infinite-horizon steady-state floor $\sigma_\infty^2$ obey:

$$
\begin{aligned}
\mathbb{E}\!\left[\sigma_g^2\right] &= \rho_{\mathrm{real}}\,\sigma_0^2 + (1 - \rho_{\mathrm{real}})\,\gamma_{\mathrm{dec}}\!\left(1 - \frac{1}{n_{\mathrm{eff}}}\right)\mathbb{E}\!\left[\sigma_{g-1}^2\right], \\
\sigma_\infty^2 &= \frac{\rho_{\mathrm{real}}}{1 - (1 - \rho_{\mathrm{real}})\,\gamma_{\mathrm{dec}}\!\left(1 - 1/n_{\mathrm{eff}}\right)}\,\sigma_0^2
\end{aligned}
\tag{23-5}
$$

Here, $\sigma_0^2$ denotes the generation-0 natural human prosody variance (normalized to `1`), $\rho_{\mathrm{real}} \in [0, 1]$ is the fixed human anchor ratio per generation, $\gamma_{\mathrm{dec}} \in (0, 1)$ represents decoding truncation shrinkage, $n_{\mathrm{eff}}$ is the effective independent sample count, and $\sigma_\infty^2$ denotes the asymptotic steady-state variance floor.

**Quick integer sanity check**: Suppose per-generation shrinkage is $\alpha = 0.80$, meaning `20%` of prosody variance vanishes each cycle. Without human anchors ($\rho_{\mathrm{real}} = 0$), generation 1 keeps `80%`, generation 2 keeps `64%`, and **just three generations cut variance nearly in half to $0.8^3 = 51.2\%$**—collapsing to `16.8%` by generation 8 and eventually zero. Mixing in a fixed **`25%` human anchor** ($\rho_{\mathrm{real}} = 0.25$) changes the fixed point to $v = 0.25 + 0.75 \times 0.8\,v = 0.25 + 0.6\,v$, giving $0.4\,v = 0.25 \implies v = \mathbf{62.5\%}$. Concave fixed-point leverage permanently holds prosody variance above three-fifths of natural human speech.

**Live verification with `codes/toys/toy08_data_collapse.py`**: Running `.venv/bin/python codes/toys/toy08_data_collapse.py --verify` and `--break pure_synth` performs 8 generations of short-time spectral resampling on real cafe speech (`hero_zh_cafe_clean_3200ms.wav`, $\gamma_{\mathrm{dec}} = 0.85, n_{\mathrm{eff}} = 100$, net $\alpha = 0.8415$):

- **Pure synthetic self-feeding ($\rho_{\mathrm{real}} = 0.00$)**: Theoretical generation-8 variance falls to **`25.14%`**, while actual waveform spectral variance with high-frequency roll-off collapses to just **`9.9%`**, leaving flat, muffled monotone audio.
- **`50%` human anchor ($\rho_{\mathrm{real}} = 0.50$)**: Theoretical steady-state variance stays at **`86.33%`**, and real waveform spectral variance after 8 generations holds firm at **`75.8%`**, preserving crisp consonants and pitch modulation.

**Listening Comparison Group 2: 8-Generation Recursive Prosody Degradation (lower volume before playback)**. Both clips stem from the same English utterance at shared export gain `1.09` ([manifest](../codes/chapters/ch09/audio/MANIFEST.json)):

| Audio Sample (`16 kHz` Mono) | Duration | Listening Cues and Measured Acoustics |
|---|---:|---|
| [ch09_collapse_gen0_natural_prosody.wav](../codes/chapters/ch09/audio/ch09_collapse_gen0_natural_prosody.wav) | `2.56 s` | Generation-0 natural English speech ($f_0$ std `44.2 Hz`) with lively intonation and crisp high-frequency consonants |
| [ch09_collapse_gen8_monotone.wav](../codes/chapters/ch09/audio/ch09_collapse_gen8_monotone.wav) | `2.56 s` | After 8 unanchored synthetic rounds, pitch collapses into dull monotone ($f_0$ std `0.8 Hz`) and energy above `3 kHz` nearly vanishes |

![Figure 23-4: Acoustic MinHash LSH S-curve threshold inflection and 8-generation synthetic pitch-variance collapse with human-anchor protection](../figures_en/fig156_ch09_lsh_scurve_synthetic_collapse.png)

*Figure 23-4 (left) highlights that $b=16, r=8$ still misses roughly one-third of borderline duplicates at $s^* \approx 0.71$, requiring threshold tuning for higher recall. On the right, unanchored synthetic recursion (solid red) plunges to `50.1%` standard deviation (`25.1%` variance) by generation 8, whereas human anchors maintain a stable floor.*

---

<a name="sec-23-2"></a>

## 23.2 Eight Flagship Omni-Modal Pretraining Curricula and Anti-Forgetting Replay Dynamics

Once clean dual-track shards pass `JIT-17`, the central training question arrives: why can we not simply unfreeze the audio encoder, projector, and 7B–30B language backbone all at once on step 1? And how do the world's eight flagship omni-modal systems stage their unfreezing schedules and data ratios?

<a name="sec-23-2-1"></a>

### 23.2.1 Why "Unfreeze Everything at Once" Fails: Norm Shock, Modality Flooding, and Adaptive Interleaving

Connecting a randomly initialized audio projector straight to a converged text LLM and unfreezing all weights on step 1 usually triggers two rapid failures. The first is **projector gradient shock**. Random projector activations clash violently in norm and direction with pretrained word embeddings, injecting noisy gradients an order of magnitude above normal text updates and fracturing existing attention geometry. The second is **Stage-1 ASR semantic collapse**. If alignment feeds only speech transcription, the projector compresses its entire bottleneck into a literal speech-to-text converter, discarding laughter, sighs, sirens, and musical rhythm. Mature Stage-1 alignment keeps the language backbone frozen, trains only the projector at a higher learning rate (`1e-3` down to `2e-4`), and balances tasks roughly around **`55%` ASR + `28%` soundscape captioning and events + `17%` music and paralinguistics**.

During joint multimodal continual pretraining, a second imbalance hits: **extreme token-count skew across modalities**. Inside a `10 s` video clip with speech, text takes ~`35` tokens, `12.5 Hz` audio takes `125` tokens, and `2 fps` video (`256` tokens/frame) consumes `5,120` tokens—fully **`97%`** of the sequence. Plain uniform token cross-entropy lets static background video patches drown out speech and text. To restore balance, identify the non-empty active modality set $\mathcal{M}_{\mathrm{act}}$ and scale each token in modality $m$ by $N_m^{-\gamma}$, moderating total modality influence to $N_m^{1-\gamma}$:

$$
\begin{aligned}
\mathcal{L}_{\mathrm{omni}}(\theta) &= \sum_{m \in \mathcal{M}_{\mathrm{act}}} \frac{\omega_m}{Z_{\mathrm{omni}}\, N_m^{\gamma}} \sum_{t \in \mathcal{I}_m}\bigl(-\ln \pi_\theta(x_t \mid x_{<t})\bigr), \\
\mathcal{M}_{\mathrm{act}} &= \{m \in \{\mathrm{txt}, \mathrm{img}, \mathrm{aud}, \mathrm{vid}\} : N_m > 0\}, \qquad
Z_{\mathrm{omni}} = \sum_{m \in \mathcal{M}_{\mathrm{act}}} \omega_m\, N_m^{1 - \gamma}
\end{aligned}
\tag{23-6}
$$

Here, $\mathcal{I}_m$ and $N_m = \lvert \mathcal{I}_m\rvert$ denote the token index set and token count of active modality $m$, $\omega_m > 0$ represents the task prior weight (default `1`), $\gamma \in [0, 1]$ is the length-decay exponent, and $Z_{\mathrm{omni}}$ normalizes total modality weight.

**Intuitive check**: In the `txt=35 / aud=125 / vid=5120` batch, equal weighting ($\gamma = 0$) leaves text and audio combined with just `3%` of the loss. Setting the production standard **$\gamma = 0.5$** reweights the three streams by $\sqrt{N_m} \approx 6 : 11 : 72$, lifting text plus audio influence **`6.4×`** to **`19.3%`**. Pushing all the way to $\gamma = 1.0$ is risky: a batch containing just `2` noisy text tokens would amplify per-token gradients a thousandfold and destabilize training, making $\gamma = 0.5$ the robust default.

For streaming interleaved audio-text pretraining, **Qwen3.5-Omni (`arXiv:2604.15804`)** adds **Adaptive Rate Interleaved Alignment (ARIA)**. ARIA dynamically matches the audio token budget per text chunk to instantaneous speaking rate $r_{\mathrm{spk}}(k)$, clamped inside $[\rho_{\min}, \rho_{\max}]$ (typically `[2.0, 6.0]`) to avoid both syllable swallowing during fast speech and stalls during slow pauses:

$$
\rho_{\mathrm{interleave}}(k) = \operatorname{clip}\!\left(\frac{f_r}{r_{\mathrm{spk}}(k)},\, \rho_{\min},\, \rho_{\max}\right), \qquad
n_{\mathrm{aud}}(k) = \left\lceil \rho_{\mathrm{interleave}}(k)\, n_{\mathrm{txt}}(k) \right\rceil
\tag{23-7}
$$

Here, $f_r$ denotes audio frame rate (for instance `12.5 Hz`), $r_{\mathrm{spk}}(k)$ represents instantaneous speaking rate of chunk $k$ in tokens per second, $n_{\mathrm{txt}}(k)$ is the chunk's text subword count, and $n_{\mathrm{aud}}(k)$ denotes the allocated audio token count. During rapid speech (`8 tok/s`), the lower bound `2.0` preserves acoustic resolution; during long pauses (`1.5 tok/s`), the ceiling `6.0` prevents unbounded blocking.

<a name="sec-23-2-2"></a>

### 23.2.2 Unified Pretraining Audit Across Eight Flagship Omni-Modal Systems

Across eight leading open and industrial omni-modal systems, every team respects the core progression—stabilize the bridge, scale multimodal tokens, protect text intelligence—yet diverges sharply on encoder freezing, interleaving granularity, and speech-output isolation. The word-level interleaved prototype begins with **Spirit LM (`arXiv:2402.05755`)**, which alternates written words and aligned discrete speech units inside one autoregressive sequence so a pretrained text LLM absorbs cross-modal alignment and expressive prosody directly from context statistics.

![Figure 23-5: Original Spirit LM word-level interleaved audio-text pretraining architecture (Source: Nguyen et al., 2024, arXiv:2402.05755, Fig. 1(b), License: CC BY 4.0)](../figures/papers/tier1/PF-102.png)

*Figure 23-5 illustrates Spirit LM's continuous interleaving paradigm: under one shared vocabulary and next-token objective, the model switches smoothly along the timeline between text words and discrete speech units (extended with pitch and style units in its Expressive variant).*

Building on that foundation, modern flagships split into three contrasting design schools:

1. **Thinker–Talker Gradient Firewall (`Qwen2.5/3-Omni`)**: Pretrains a standalone audio encoder `AuT` from scratch (eliminating Whisper's `30 s` window ceiling) and strictly separates Thinker (understanding) from Talker (multi-codebook synthesis)—freezing the Thinker entirely during Talker training so high-frequency acoustic gradients never erode language weights.
2. **Transparent Progressive Unfreezing (`Audio Flamingo 3`)**: Documents the clearest five-stage curriculum for pure understanding—starting with MLP projector alignment, unfreezing the audio encoder, running short-window full-parameter tuning, stretching context to `10 min`, and finally adding chain-of-thought and multi-turn dialogue.
3. **Ultra-Scale Low-Rate Balanced Emergence (`MiMo-Audio` and `Kimi-Audio`)**: `MiMo-Audio` folds four `25 Hz × 8` RVQ frames into `6.25 Hz` macro-blocks and demonstrates Audio In-Context Learning (Audio ICL) emergence across `100M` hours of audio with `52%` text replay. `Kimi-Audio` sums continuous Whisper features with `12.5 Hz` discrete tokens at input (preserving paralinguistics without lengthening sequences) and splits output into parallel text and audio heads to eliminate Softmax vocabulary competition.

The table below reconciles all **eight flagship systems** (`Qwen2.5/3-Omni`, `Step-Audio 2`, `MiMo-Audio`, `Kimi-Audio`, `Audio Flamingo 3`, `MiniCPM-o 4.5`, `Spirit LM`, and `Moshi`) on one consistent reporting grid, marking undisclosed details explicitly:

| Flagship System (Primary Source) | Audio Encoding and Frame Rate | Multi-Stage Freeze / Unfreeze Schedule | Core Pretraining Loss | Data Scale and Text Replay | Key Architectural Insight and Boundary |
|---|---|---|---|---|---|
| **`Qwen2.5 / 3-Omni`** (`2503.20215` / `2509.17765`) | `2.5`: `25 Hz` encoder; `3`: standalone `AuT` (`20M h / 12.5 Hz`; `Qwen3-ASR 2601.21337` scales to `40M h / 12.5 Hz`, `Qwen3.5-Omni 2604.15804` to `40M h / 6.25 Hz`) + 3D TMRoPE | `S0` pretrain `AuT` → `S1` freeze LLM, train encoder + projector → `S2` full 4-modal continual pretraining → `S3` `32k` long context; **Thinker frozen during Talker stage** | Thinker text CE (`3` adds MoE load-balance loss); separate Talker multi-codebook CE and vocoder loss | `2.5` Stage 2 exact `1.2T+` multimodal tokens (`800B` img/vid + `300B` aud + `100B` AV) + heavy text replay; `3` combines `20M h` AuT with ~`2T` balanced omni tokens | Establishes the Thinker–Talker gradient firewall standard; MoE Thinker (`30B-A3B`) balances capacity and active FLOPs |
| **`Step-Audio 2`** (`2507.16632`) | **Permanently frozen** audio encoder (`25 Hz` downsampled `2×` via adapter to `12.5 Hz`) + LLM backbone | Encoder stays frozen throughout: `S1` train adapter and gradually unfreeze backbone → `S2` massive interleaved audio-text → `S3` reasoning and retrieval tuning | Interleaved discrete audio + text autoregressive CE (zero drift in encoder acoustic space) | Large multi-domain speech, synthetic dialogue, and retrieval corpora (`1.356T`-scale tokens; breakdown undisclosed) | Proves a permanently frozen encoder plus a `12.5 Hz` adapter supports strong dialogue and retrieval |
| **`MiMo-Audio`** (`2512.23808`) | **Patch Encoder** folds 4 frames of `25 Hz × 8` RVQ into **`6.25 Hz`** macro-steps + unified backbone + Patch Decoder | `S1` Patch compression alignment → `S2` near-`1:1` massive audio-text full-parameter continual pretraining (sub-step details undisclosed) | Joint text CE + patch-level audio autoregressive prediction loss | **`100M h` audio** (`2.6T` text + `2.4T` audio tokens; **`52%` text replay**) | First open demonstration of Audio ICL emerging at `100M`-hour scale with roughly half text replay |
| **`Kimi-Audio`** (`2504.18425`) | **Dual input sum**: continuous Whisper + `12.5 Hz` discrete semantic tokens → `Qwen2.5-7B` → **dual parallel output heads** | `S1` dual-stream projection alignment → `S2` massive interleaved full-parameter pretraining (backbone + dual heads) → `S3` concurrent streaming tuning | Text CE + parallel audio-token CE (**decoupled Softmax heads**) | **`13,000,000 h`** (`13M h`) audio pretraining corpus + large text replay | Input addition retains paralinguistics at zero length cost; dual heads eliminate cross-modal Softmax competition |
| **`Audio Flamingo 3`** (`2507.08128`) | `AF-Whisper` (speech, sound, music) + 2-layer MLP + `Qwen2.5-7B` (pure Thinker) | Most transparent 5-stage open schedule: `S1` MLP only (high LR) → `S2` encoder + MLP → `S3` short-window full `<= 30 s` → `S4` long context to **`10 min`** → `S5` CoT and multi-turn | Unified autoregressive next-token text CE across all stages | Tens of millions of aligned clips + `AudioSkills-XL (~10M)` + `LongAudio-XL` (exact split per report) | Textbook progressive unfreezing and context extension with smooth gradients and sharp understanding focus |
| **`MiniCPM-o 4.5`** (`2604.27393`) | Visual `SigLIP2` + audio `Whisper-medium` (`50 Hz` compressed `5×` to **`10 Hz`**) + `Qwen3-8B` + `25 Hz` speech output | `S1` AV encoder and projector alignment → `S2` offline full pretraining (encoder `<= 0.1×` LR) → `S3` `1 Hz` TDM full-duplex tuning | `1 Hz` TDM interleaved text CE + decoupled TTS LM / vocoder loss | Curated AV, image-text, speech, high-ratio text replay, and full-duplex slices | Leading edge 9B full-duplex blueprint; keep `10 Hz` listening input distinct from `25 Hz` output rate |
| **`Spirit LM`** (`2402.05755`) | `HuBERT` discrete speech units (Expressive variant adds pitch and style) + `Llama-2-7B` word-level interleaving | Warm-start from text `Llama-2-7B`, expand speech vocabulary, run interleaved full-parameter continual pretraining | Unified shared-vocabulary next-token CE | Mix of text-only, speech-only, and word-aligned interleaved audio-text | Pioneered word-level audio-text interleaving and validated text-backbone warm-start efficiency |
| **`Moshi`** (`2410.00037`) | `Mimi` `12.5 Hz × 8` codebooks + `Helium-7B` backbone + lightweight parallel Depth Transformer | Pretrain `Helium` on `2.1T` text → Stage 1 `50%` text replay + unsupervised audio → Stage 2 dual-track full-duplex dialogue tuning | Inner-monologue text CE + weighted semantic/acoustic CE (`100:1` semantic boost in Stage 3; see Vol.3 Chapter 19 §19.1.4) | **`7,000,000 h`** (`7M h`) audio + **`50%` text replay** + synthetic and real dual-track calls | Validated inner-monologue text guidance and 50% text replay in native full-duplex continual pretraining |

![Figure 23-6: Five-stage omni-modal training roadmap — six-step data cleaning entry, progressive module unfreeze matrix, and per-stage data mix](../figures_en/fig122_concept_five_stage_training.png)

*Figure 23-6 summarizes the five-stage omni-modal training schedule: the top gate connects six-stage curation (~`36%` clean retention with leak-free packing), while the bottom matrix maps frozen versus trainable modules and text-audio ratios across `S1` alignment, `S2` `50%` text-replay interleaving, `S3` speech-head pretraining, `S4` multimodal SFT, and `S5` preference RL.*

<a name="sec-23-2-3"></a>

### 23.2.3 Temperature-Scaled Domain Mixing, `50%` Text-Replay ODE, and `Sim-09` Lab

Once a flagship enters Stage-2 full-parameter continual pretraining, two scheduling knobs govern the final capability frontier: **multilingual/multi-domain temperature scaling $T_{\mathrm{mix}}$** and **pure-text replay fraction $\rho_{\mathrm{txt}}$**.

**(1) Temperature-Scaled Multi-Domain Mixing**: Real audio pools are heavily long-tailed, with Mandarin and English often exceeding 90% while rare dialects or acoustic scenes fall below `2%`. Natural proportional sampling starves tail domains, whereas uniform sampling memorizes small pools after too many epochs. Temperature scaling $p_i \propto D_i^{1/T_{\mathrm{mix}}}$ interpolates smoothly between natural and uniform sampling, shifted in log space to prevent trillion-token overflow:

$$
p_i(T_{\mathrm{mix}}) = \frac{D_i^{1/T_{\mathrm{mix}}}}{\sum_{j=1}^{M} D_j^{1/T_{\mathrm{mix}}}} = \frac{\exp\!\left(\frac{1}{T_{\mathrm{mix}}}(\ln D_i - \ln D_{\max})\right)}{\sum_{j=1}^{M}\exp\!\left(\frac{1}{T_{\mathrm{mix}}}(\ln D_j - \ln D_{\max})\right)}, \qquad
\kappa_i(T_{\mathrm{mix}}) = \frac{p_i(T_{\mathrm{mix}})}{D_i / \sum_{j=1}^{M} D_j}
\tag{23-8}
$$

Here, $D_i > 0$ denotes the raw size of domain $i$ with $D_{\max} = \max_j D_j$, $M$ is the domain count, $T_{\mathrm{mix}} > 0$ represents the mixing temperature (`1` recovers natural weights; production uses `1.5–3.0`), and $\kappa_i$ is the oversampling multiplier relative to natural share.

**Clean fourth-power integer check**: Suppose four languages hold exactly **`[10000, 625, 16, 1]`** hours ($10^4, 5^4, 2^4, 1^4$):

- At $T_{\mathrm{mix}} = 1$ (natural): ratios stay `10000 : 625 : 16 : 1`, leaving the smallest language below `0.01%` where it barely learns.
- At $T_{\mathrm{mix}} = 2$ (square root): ratios simplify to exact integers **`100 : 25 : 4 : 1`** (sum `130`), lifting the smallest pool to `1/130 ≈ 0.77%`.
- At $T_{\mathrm{mix}} = 4$ (fourth root): ratios simplify to **`10 : 5 : 2 : 1`** (sum `18`), boosting the smallest language to `1/18 ≈ 5.6%`. Across a five-domain `[50%, 25%, 15%, 8%, 2%]` benchmark, $T_{\mathrm{mix}} = 2.0$ and `3.0` amplify the `2%` tail by `3.5×` and `5.1×`. Pushing to $T_{\mathrm{mix}} = 5.0$ drives oversampling past `6.8×` and over five epochs, triggering rote memorization.

**(2) Pure-Text Replay Anti-Forgetting Dynamics (Book-Wide SSOT)**: During unfrozen continual pretraining, audio gradients (share $1 - \rho_{\mathrm{txt}}$) continuously tug shared weights away from the pretrained language basin, while mixed-in text replay gradients (share $\rho_{\mathrm{txt}}$) pull them back. Denoting language capability drift away from the original base by $\Delta(t) \ge 0$, its trajectory follows a first-order linear inhomogeneous ODE:

$$
\frac{d\Delta}{dt} = \eta_{\mathrm{aud}}(1 - \rho_{\mathrm{txt}}) - \eta_{\mathrm{txt}}\,\rho_{\mathrm{txt}}\,\Delta(t), \qquad
\Delta_\infty(\rho_{\mathrm{txt}}) = \frac{\eta_{\mathrm{aud}}(1 - \rho_{\mathrm{txt}})}{\eta_{\mathrm{txt}}\,\rho_{\mathrm{txt}}}
\tag{23-9}
$$

Here, $\Delta(t)$ denotes language capability drift at step $t$ relative to the text base, $\rho_{\mathrm{txt}} \in (0, 1]$ is the per-batch text-replay fraction, $\eta_{\mathrm{aud}} > 0$ represents the audio-driven forgetting drift rate, $\eta_{\mathrm{txt}} > 0$ is the text-replay restoring rate, and $\Delta_\infty(\rho_{\mathrm{txt}})$ denotes the steady-state drift ceiling found by setting $d\Delta/dt = 0$.

**Quick mental check**: Under symmetric rates $\eta_{\mathrm{aud}} = \eta_{\mathrm{txt}} = 1$, steady-state drift simplifies to $\Delta_\infty = (1 - \rho_{\mathrm{txt}}) / \rho_{\mathrm{txt}}$. Keeping only `10%` text replay leaves drift at **`9`**, `20%` drops it to **`4`**, and **`50%`** slashes drift to **`1`**—a **`9×`** reduction compared with `10%` replay. To score bimodal balance without masking single-modality collapse behind an arithmetic mean, evaluate the **bimodal harmonic mean** $H_{\mathrm{bi}}$:

$$
H_{\mathrm{bi}}(\rho_{\mathrm{txt}}) = \frac{2\,\mathrm{Acc}_{\mathrm{txt}}(\rho_{\mathrm{txt}})\,\mathrm{Acc}_{\mathrm{aud}}(\rho_{\mathrm{txt}})}{\mathrm{Acc}_{\mathrm{txt}}(\rho_{\mathrm{txt}}) + \mathrm{Acc}_{\mathrm{aud}}(\rho_{\mathrm{txt}})}, \qquad
\rho_{\mathrm{txt}}^{*} = \arg\max_{\rho_{\mathrm{txt}} \in [0, 1]} H_{\mathrm{bi}}(\rho_{\mathrm{txt}})
\tag{23-10}
$$

Here, $\mathrm{Acc}_{\mathrm{txt}}(\rho_{\mathrm{txt}})$ and $\mathrm{Acc}_{\mathrm{aud}}(\rho_{\mathrm{txt}})$ denote post-pretraining text and audio accuracies respectively, and $\rho_{\mathrm{txt}}^{*}$ represents the replay ratio maximizing their harmonic mean. In a 1,000-step replay simulation (text baseline `78.0%`), zero replay ($\rho_{\mathrm{txt}} = 0$) collapses text by `43.7 pp` to `34.4%` ($H_{\mathrm{bi}} = 49.0\%$). Holding replay at **`50%–55%`** stabilizes text at `64.5%–66.3%` and audio at `76.1%–78.2%`, forming a broad **`70.7%–70.9%`** plateau matching the production recipes of `Moshi` (`50%`) and `MiMo-Audio` (`52%`). When a product requires strict zero text degradation, switch from unfrozen tug-of-war to Chapter 24's MoLoRA routing or self-generated distillation.

![Figure 23-7: Temperature-scaled multi-domain mixing shares, rare-dialect oversampling multipliers, and text-replay anti-forgetting Pareto knee](../figures_en/fig55_ch11_multistage_curriculum_mix.png)

*Figure 23-7 (left) plots domain weights and tail oversampling across $T_{\mathrm{mix}}$. On the right, the bimodal harmonic mean forms a smooth plateau across the green `0.45–0.60` band (peaking at `70.9%` at $\rho_{\mathrm{txt}} = 0.55$), while the top purple dotted line marks the frozen-backbone zero-drift baseline.*

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim09_data_mix_replay.html?embed=1&amp;lang=en" data-sim-title="Sim-09 Interactive Micro-Simulator: Temperature-Scaled Mixing and Text-Replay Anti-Forgetting Lab">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-09 Multi-Domain Temperature Mixing and Text-Replay Anti-Forgetting ODE Lab
      <span class="sim-embed-sub">Trigger Counterexample A (low temperature T_mix=0.35 head dominance) and Counterexample B (zero text replay ρ_txt=0), then drag T_mix, ρ_txt, and step count S to inspect the Pareto knee</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/sim09_data_mix_replay.html?lang=en" target="_blank" rel="noopener">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a name="sec-23-3"></a>

## 23.3 Transparent Multi-GPU Pretraining Mechanics: `G33` Packing Reset, `FSDP2`, and `Ulysses / Ring` Sequence Parallelism

Moving from a `100,000`-hour disk pool to saturated multi-GPU throughput runs into three hard systems walls: random metadata bottlenecks on loose files, cross-sample leakage and broken 3D positions after sequence packing, and guaranteed single-GPU out-of-memory crashes on 30-minute audio. This section opens every multi-GPU mechanism cleanly.

<a name="sec-23-3-1"></a>

### 23.3.1 Sequential Shards, `G33` Varlen Sequence Packing, Block-Diagonal Masks, and 3D TMRoPE Resets

Feeding millions of loose `.wav` files directly into a `DataLoader` stalls immediately on filesystem metadata lookups. Reading `100,000` files averaging `256 KiB` (`24.4 GiB` total) at three metadata operations per file against a `3,000 IOPS` storage cap burns **`100 s`** on seeks alone, capping throughput at `250 MiB/s`. Bundling `1,000` clips per sequential `.tar` shard (`100` shards total) via **WebDataset or Lhotse Shar (`2110.12561`)** cuts metadata queries **`3,000×`**, slashing read time to **`20.9 s`** and lifting throughput **`4.8×`** to **`1,197 MiB/s`**.

Once waveforms enter VRAM, padding waste strikes next. Given a batch of $B$ variable-length multimodal sequences $L_1, \dots, L_B$ with longest clip $L_{\max}$, rectangular padding waste $W_{\mathrm{pad}}$ and quadratic attention speedup from padding-free packing are:

$$
W_{\mathrm{pad}} = 1 - \frac{\sum_{i=1}^{B} L_i}{B \cdot L_{\max}}, \qquad
\mathrm{Speedup}_{\mathrm{attn}} = \frac{\sum_{b} B_b\, L_{\max, b}^{2}}{\sum_{i} L_i^{2}}
\tag{23-11}
$$

Here, $B$ and $L_{\max}$ denote batch size and longest sequence in the current batch, while $B_b$ and $L_{\max, b}$ denote the sample count and maximum length in batch $b$.

**Quick mental check on padding waste**: Four audio clips of lengths **`[10, 10, 20, 100]`** seconds contain `140` seconds of real speech. Rectangular padding stretches all four to `100` seconds (`400` total), wasting **`260 / 400 = 65%`** of tokens on `<PAD>` and nearly **`3.8×`** quadratic attention FLOPs. **FlashAttention `varlen` padding-free packing** concatenates all four tightly into one 1D stream, lifting token utilization close to **`100%`**.

Yet concatenating independent clips into one 1D tensor plants **two silent bugs**. First, a naive global causal triangle lets queries from clip 2 attend backward into keys and values from unrelated clip 1, causing cross-sample timbre and content contamination. Second, unless 3D TMRoPE coordinates reset at every clip boundary, clip 2 starts where clip 1's timestamp ended, corrupting audiovisual synchronization and relative distances.

The sole clean fix passes a 1D cumulative length vector $\mathrm{cu\_seqlens} = [0, L_1, L_1+L_2, \dots, N]$ alongside the packed tensor, enforcing both a **block-diagonal causal mask** and **per-sample 3D TMRoPE boundary resets**. Letting $s(i) \in \{0, \dots, B-1\}$ be the sample index owning token $i$ ($\mathrm{cu\_seqlens}[s(i)] \le i < \mathrm{cu\_seqlens}[s(i)+1]$), the block-diagonal causal mask $\mathbf{M}_{\mathrm{pack}} \in \{0, 1\}^{N \times N}$ is:

$$
M_{\mathrm{pack}}[i, j] = \mathbb{I}\!\left[s(i) = s(j) \;\land\; j \le i\right], \qquad
N_{\mathrm{valid}} = \sum_{s=0}^{B-1} \frac{L_s(L_s + 1)}{2}, \qquad
N_{\mathrm{leak}} = \frac{N(N+1)}{2} - N_{\mathrm{valid}}
\tag{23-12}
$$

Here, $M_{\mathrm{pack}}[i, j] = 1$ permits query $i$ to attend to key $j$, $N = \sum_s L_s$ denotes total packed length, $N_{\mathrm{valid}}$ is the valid block-diagonal causal pair count, and $N_{\mathrm{leak}}$ represents illegal cross-sample attention pairs leaked whenever `cu_seqlens` is omitted. Simultaneously, inside each slice $[a_s, b_s) = [\mathrm{cu\_seqlens}[s], \mathrm{cu\_seqlens}[s+1])$, the temporal cursor $t_{\mathrm{cur}}$ resets to `0` and assigns 3D coordinates $(t, h, w)$ across 1D text/audio tokens and 2D $(H, W)$ video patches:

$$
\mathbf{p}_i = \begin{cases}
(t_{\mathrm{cur}},\; t_{\mathrm{cur}},\; t_{\mathrm{cur}}), & m_i \in \{\mathrm{txt}, \mathrm{aud}\},\quad t_{\mathrm{cur}} \leftarrow t_{\mathrm{cur}} + 1, \\
\bigl(t_{\mathrm{cur}} + \lfloor k / (HW) \rfloor,\; \lfloor (k \bmod HW) / W \rfloor,\; k \bmod W\bigr), & m_i = \mathrm{vid}\ \text{(frame patch } k\text{)}
\end{cases}
\tag{23-13}
$$

Here, $\mathbf{p}_i = (t_i, h_i, w_i)$ denotes the 3D rotary coordinate tuple of token $i$, $m_i$ represents its modality, $H$ and $W$ are single-frame spatial patch height and width, and every sample start $i = \mathrm{cu\_seqlens}[s]$ forces $t_{\mathrm{cur}} = 0$.

**Live verification with `codes/kernels/g33_varlen_packing_tmrope_reset.py`**: Running `.venv/bin/python codes/kernels/g33_varlen_packing_tmrope_reset.py` packs two variable-length multimodal clips—sample 1 of length $L_1 = 4$ (one `2×2` video frame) and sample 2 of length $L_2 = 6$ (two audio tokens plus one `2×2` video frame)—with head width $d_h = 12$ (4 dimensions per axis) and $\mathrm{cu\_seqlens} = [0, 4, 10]$:

- **Exact attention-pair count**: Global causal attention holds $10 \times 11 / 2 = \mathbf{55}$ pairs, whereas valid block-diagonal pairs equal only $4 \times 5 / 2 + 6 \times 7 / 2 = 10 + 21 = \mathbf{31}$. Omitting `cu_seqlens` leaks **`24`** illegal cross-sample attention pairs (`43.6%` of all pairs).
- **3D TMRoPE boundary reset check**: After sample 1's video frame advances the clock to `1`, a proper boundary reset zeroes sample 2's opening audio token (global index `4`) back to **`[0, 0, 0]`**, matching unpacked standalone execution to double-precision accuracy (`< 10^{-12}` difference) with zero contamination. Leaving both `cu_seqlens` and resets off drifts sample 2's origin to **`[1, 1, 1]`** and spikes maximum attention output error to **`1.947`**.

![Figure 23-8: Padding-free sequence packing and cu_seqlens block-diagonal causal attention mask preventing cross-sample leakage](../figures_en/fig148_concept_packing_block_diag_mask.png)

*Figure 23-8 (left) contrasts padded batch waste against compact `cu_seqlens` packing; on the right, block-diagonal masking fills cross-sample regions with $-\infty$ to block contamination completely.*

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim21_token_packing_mask_formats.html?embed=1&amp;tab=packing&amp;lang=en" data-sim-title="Sim-21 Interactive Micro-Simulator: Variable-Length Packing, cu_seqlens Block-Diagonal Mask, and 3D TMRoPE Reset">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-21 Variable-Length Packing, Block-Diagonal Mask, and 3D TMRoPE Reset Sandbox (default: packing tab)
      <span class="sim-embed-sub">Toggle cu_seqlens isolation and 3D position resets; select the 2-sample hand-check preset (L=4, 6 → 24 leaked pairs) to reproduce G33's exact 24 cross-sample red cells (default 3-sample L=5,7,3 shows 71 pairs), or switch to labels / template / formats</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/sim21_token_packing_mask_formats.html?tab=packing&amp;lang=en" target="_blank" rel="noopener">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-23-3-2"></a>

### 23.3.2 Multi-GPU Distributed Pretraining Mechanics: `FSDP2`, `Ulysses / Ring`, and Mixed Precision

Scaling from a single `1×A800` (`80 GiB` VRAM) to an `8×A800` node or multi-node cluster fails quickly when distributed YAML files are copied as black boxes. Teams repeatedly hit NCCL deadlocks, 30-minute audio OOMs, or silent training stalls. Three core mechanics explain every failure mode.

**(1) Parameter and Optimizer Sharding: `FSDP2 (DTensor)` vs. `DeepSpeed ZeRO-2 / ZeRO-3`**

Under BF16 mixed precision with FP32 AdamW, every trainable parameter occupies `2 B` (BF16 weight) + `2 B` (BF16 gradient) + `4 B` (FP32 master weight) + `8 B` (FP32 first and second moments) = **`16 B`** (`18 B` with FP32 gradient accumulation). For total parameters $P$ sharded across $N_{\mathrm{gpu}}$ GPUs, per-GPU static model-state bytes $M_{\mathrm{state}}$ and per-step collective traffic $V_{\mathrm{comm}}$ (in BF16 weight elements) are:

$$
M_{\mathrm{state}}^{\mathrm{Z2}} = 2P + \frac{14P}{N_{\mathrm{gpu}}},\quad V_{\mathrm{comm}}^{\mathrm{Z2}} = 2P;\qquad
M_{\mathrm{state}}^{\mathrm{Z3/FSDP2}} = \frac{16P}{N_{\mathrm{gpu}}},\quad V_{\mathrm{comm}}^{\mathrm{Z3/FSDP2}} = 3P
\tag{23-14}
$$

Here, $P$ denotes total model parameter count, $N_{\mathrm{gpu}}$ is the data-parallel GPU count, $M_{\mathrm{state}}$ represents per-GPU static bytes for weights, gradients, and optimizer states, and $V_{\mathrm{comm}}$ denotes per-step collective traffic (`2P` for one ReduceScatter plus one AllGather; `3P` adds a backward weight AllGather).

The matrix below exposes the audio-specific distributed traps that separate `FSDP2`, `ZeRO-2/3`, and `Megatron-Core`:

| Parallel Strategy | Sharded State Across $N_{\mathrm{gpu}}$ | Per-Step Traffic | Audio / Omni-Specific Traps and Mitigations | Best Model Scale and Hardware |
|---|---|---|---|---|
| **`DeepSpeed ZeRO-2`** | Shards optimizer and gradients; keeps full BF16 weights per GPU | `2P` | **Lowest friction for Stage-1/2 partial unfreezing**: avoids weight-gather deadlocks when Talker or encoders stay frozen; lower `reduce_bucket_size` on slower interconnects | `7B–14B` full continual pretraining or SFT on `4×–8×A800` |
| **`DeepSpeed ZeRO-3`** | Shards optimizer, gradients, and weights | `3P` | **Top omni deadlock source**: (1) set `ENABLE_AUDIO_OUTPUT=0` on `Qwen-Omni` so unused Talker weights never hang backward `AllGather`; (2) all ranks must enter identical encoder branches (pad text-only batches with 1 masked dummy silence frame) to prevent NCCL timeout | `30B+` dense full pretraining on `8×–16×A800` |
| **`PyTorch FSDP2`** (`fully_shard` `DTensor`) | **Per-parameter native 1D `DTensor` sharding** (`reshard_after_forward=False` recovers ZeRO-2 per layer) | `2P` or `3P` (per-layer control) | Replaces legacy giant `FlatParameter` flattening: (1) zero memory fragmentation under mixed freeze/unfreeze or LoRA; (2) **composes natively with Context Parallel (`CP`) and Tensor Parallel (`TP`) on 2D/3D `DeviceMesh`**; (3) async Distributed Checkpoint (`DCP`) supports cross-world-size resharding (e.g., 8 GPUs to 4) | Default for modern long-audio pretraining, 2D parallelism, and async RL |
| **`Megatron-Core` (`TP + EP`)** | Tensor sharding + Expert Parallelism (`EP`) | Intra-node NVLink AllReduce + cross-node All-to-All | Sparse MoE models like `Qwen3-Omni 30B-A3B` require `EP` to avoid fetching inactive experts; pair with load-balancing auxiliary loss to avoid single-rank expert OOM | Multi-node `8×A800+` large-scale MoE pretraining |

![Figure 23-9: Full-stack dual-track audio curation, G33 variable-length packing with 3D TMRoPE reset, and FSDP2 multi-GPU pretraining architecture](../figures_en/svg/svg_v3_v4_01_data_pipeline_packing_fsdp2.svg)

*Figure 23-9 links the entire chapter end-to-end: top-left splits Track-T and Track-S through `JIT-17`, top-right packs streams with `cu_seqlens` and resets 3D TMRoPE, and the bottom tier coordinates `FSDP2` per-parameter sharding with `Ulysses` ($n_{\mathrm{kv}} \ge P$) and `Ring` long-context parallelism.*

**(2) Why 30-Minute Audio Always OOMs a Single GPU: `Ulysses` vs. `Ring Attention` Accounting**

When long-audio extension pushes context to `10 min` (`Audio Flamingo 3`) or **`30 min`** (`Audio Flamingo Next`), sharding weights via `FSDP2` still crashes an `80 GiB` GPU. The math is blunt: `30 min = 1,800 s` generates **`45,000` audio tokens** at `25 Hz` (or `22,500` at `12.5 Hz`). On a 28-layer 7B backbone ($d = 3584, d_{\mathrm{ff}} = 18944$), even with gradient checkpointing, per-layer residual inputs plus recomputed SwiGLU and attention activations scale linearly with $L$ and punch past `75–90 GiB`. Solving this demands **Sequence Parallelism (SP)** across $P_{\mathrm{sp}}$ GPUs:

1. **`DeepSpeed Ulysses` (Head-Dimension Transpose + 2 `All-to-All` Calls)**: Input `(B, L, d)` splits along sequence length to `(B, L/P_sp, d)` per GPU, computing local `Q, K, V` of shape `(B, L/P_sp, H, d_h)`. The **first `All-to-All`** transposes to `(B, L, H/P_sp, d_h)` so each GPU holds the full sequence over $1/P_{\mathrm{sp}}$ heads and calls unmodified `FlashAttention varlen`. A **second `All-to-All`** restores `(B, L/P_sp, H, d_h)` for the output projection and FFN. Audio GQA imposes a hard ceiling: **`Ulysses` requires $P_{\mathrm{sp}} \le n_{\mathrm{kv}}$**. Because `Qwen2.5-Omni-7B` has only `n_kv = 4` KV heads, launching `Ulysses = 8` on an `8×A800` node either errors out or duplicates KV traffic; keep `Ulysses` inside NVLink at $P_{\mathrm{sp}} = 4$.
2. **`Ring Attention` (Ring KV Passing + Online Softmax Overlap)**: $P_{\mathrm{sp}}$ GPUs form a logical ring where each rank owns fixed query slice $\mathbf{Q}_r$ `(B, L/P_sp, H, d_h)`. Round $k$ updates running statistics $(m, \ell, \mathbf{O})$ via safe online Softmax (shared with Vol.3 Chapter 22 `G30`) on block $(\mathbf{K}_j, \mathbf{V}_j)$ while **asynchronously sending $(\mathbf{K}_j, \mathbf{V}_j)$ to the next rank on a separate CUDA stream**. Sequential slicing starves rank `0` (`1/8` causal triangle) while overloading rank `7` (`8/8`), so production requires **Zig-Zag pairing** (rank `0` takes chunks `[0, 2P-1]`, rank `1` takes `[1, 2P-2]`), equalizing active causal cells across every rank.
3. **Production Sweet Spot `USP` (Intra-Node `Ulysses` × Inter-Node `Ring`) and Positional Rule**: Across nodes, run `Ulysses` ($P_u \le n_{\mathrm{kv}}$) over fast NVLink and `Ring` ($P_r$) over inter-node fabric for combined degree $P_{\mathrm{sp}} = P_u \cdot P_r$. With element width $b_a$ (`2 B` in BF16), per-GPU per-layer forward traffic (classical MHA $d$ basis for Ulysses) and `USP` constraints are:

$$
V_{\mathrm{Ulysses}} = \frac{4\, b_a\, B\, L\, d}{P_u}\left(1 - \frac{1}{P_u}\right) \ \ (P_u \le n_{\mathrm{kv}}), \qquad
V_{\mathrm{Ring}} = 2\, b_a\, B\, L\, d_{\mathrm{kv}}\left(1 - \frac{1}{P_r}\right), \qquad
P_{\mathrm{sp}} = P_u \cdot P_r
\tag{23-15}
$$

Here, $B$ denotes micro-batch size, $L$ is full sequence length, $d$ represents hidden dimension, $d_{\mathrm{kv}} = n_{\mathrm{kv}} d_h$ is total KV projection width, and $P_u, P_r$ denote intra-node Ulysses and inter-node Ring degrees.

**Long-audio implementation detail**: Encode a 30-minute clip across independent `30 s` windows in parallel (`AF-Whisper` chunks balance naturally across ranks), assemble all `45,000` frames, and **compute global 3D TMRoPE or 1D RoPE angles before Zig-Zag slicing**—never restart position indices at `0` on each shard rank.

**(3) BF16 Master-Weight Safeguards, Gradient Accumulation, and Dynamic Token Bucketing**

On `1×A800` (`80 GiB` VRAM, `sm_80`, `CUDA 12.4`) and multi-GPU Ampere clusters, pretraining runs in **`BF16` mixed precision**. Because `sm_80` lacks native hardware `FP8` Tensor Cores, never force native `FP8` or install `cu130` wheels on a CUDA 12.4 host. BF16 shares FP32's 8-bit exponent (`1e-38` to `3.4e38`), eliminating FP16's brittle `GradScaler`, yet holds only 7 mantissa bits: at value `1.0`, the smallest representable step is $\mathrm{ulp}(1.0) = 2^{-7} \approx 0.0078$. Storing weights purely in BF16 means a learning rate of `lr = 1e-5` adds an update far smaller than half an `ulp`, rounding `1.0 + 1e-5` straight back to `1.0` so training stalls silently overnight! Guard four FP32 boundaries: (1) **FP32 AdamW master weights and first/second moments**, (2) **FP32 internal reductions in RMSNorm, LayerNorm, and Softmax**, (3) **FP32 STFT, Mel filterbanks, and CTC LogSumExp**, and (4) **`fp32_reduce_scatter`** across ranks to prevent long-horizon drift.

When scaling GPU counts, keep effective global batch size $B_{\mathrm{eff}}$, learning-rate scaling, and checkpoint resumption synchronized:

$$
B_{\mathrm{eff}} = N_{\mathrm{dp}} \times B_{\mathrm{micro}} \times A_{\mathrm{accum}}, \qquad
\eta_{\mathrm{new}} = \eta_{\mathrm{base}}\,\sqrt{\frac{B_{\mathrm{eff,new}}}{B_{\mathrm{eff,base}}}}
\tag{23-16}
$$

Here, $N_{\mathrm{dp}} = N_{\mathrm{gpu}} / P_{\mathrm{sp}}$ denotes the data-parallel replica count, $B_{\mathrm{micro}}$ is per-GPU micro-batch size, $A_{\mathrm{accum}}$ represents gradient accumulation steps, and $\eta_{\mathrm{base}}, \eta_{\mathrm{new}}$ denote baseline and scaled learning rates. To keep a constant global batch of `64` clips (or a fixed `262,144 tokens/step` via `varlen`), a single `1×A800` uses `micro=2, accum=32`, while `8×A800` uses `micro=2, accum=4` at the exact same learning rate. Doubling $B_{\mathrm{eff}}$ to `128` scales AdamW learning rate by $\sqrt{2} \approx 1.41\times$ with longer warmup rather than doubling linearly and shocking the audio projector.

Finally, batching variable-length recordings by fixed clip count causes fast GPUs to idle behind stragglers. Production switches to **Dynamic Token-Budget Bucketing** and saves weights, FP32 optimizer states, LR scheduler, RNG seeds, and `Lhotse / WebDataset` shard cursors together—verifying exact `global_step` continuity and `< 5%` first-step loss delta after every restart.

---

<a name="sec-23-4"></a>

## 23.4 Failure Boundaries, Reproducibility Script, and Core Exercises

<a name="sec-23-4-1"></a>

### 23.4.1 Chapter Failure-Boundary Quick Reference

| Core Mechanism | Falsifiable Failure Boundary | Engineering Fix or Alternative |
|---|---|---|
| **Applying Track-S clean funnel to understanding data** | `BS-RoFormer` separation + `DNSMOS >= 3.0` discards `65%–80%` of wild audio, collapsing siren, barge-in, and `8 kHz` telephony recognition | Split Track-T and Track-S at ingestion; stratify Track-T by SNR (`50%/35%/15%`) with `.rttm` logs |
| **Blindly raising DNSMOS proxy cutoffs** | Moving $\tau_{\mathrm{dns}}$ from `3.0` to `3.5–4.0` drops net retention from `36.2%` to `4.2%` and systematically rejects soft or accented voices | Keep Track-S at the `3.0` sweet spot and spot-listen `>= 200` rejected clips before archiving |
| **Deduplicating by file hash or text alone** | Same speaker reading new utterances has `0` 4-gram overlap, bypassing LSH and leaking speakers across train/test splits | Combine `b=16, r=8` acoustic LSH, read-only eval vaults, and speaker clustering (cosine `>= 0.75`) |
| **Multi-generation pure synthetic self-feeding** | `toy08` confirms $\rho_{\mathrm{real}}=0$ leaves only `9.9%` spectral variance after 8 rounds, collapsing prosody into muffled monotone | Lock `25%–50%` human anchor speech per cycle and run `JIT-17` real-vs-synthetic separability probes |
| **Packing without `cu_seqlens` or 3D TMRoPE reset** | `G33` on `[4, 6]` leaks `24` cross-sample pairs, drifts sample 2 origin to `[1, 1, 1]`, and spikes output error to `1.947` | Always supply `cu_seqlens` block-diagonal masks and force $t_{\mathrm{cur}} = 0$ at every sample boundary |
| **Exceeding GQA heads in `Ulysses` or linear `Ring` slicing** | `P_u > n_kv` crashes or duplicates KV traffic; sequential Ring gives the last rank `8×` the compute of rank `0` | Enforce $P_u \le n_{\mathrm{kv}}$ intra-node, use Zig-Zag Ring inter-node, and compute global RoPE before slicing |
| **Updating weights purely in BF16** | `lr = 1e-5` falls far below half a BF16 `ulp` at `1.0` (`0.0039`), rounding updates to zero and stalling training silently | Keep FP32 AdamW master weights/moments and upcast Norm and STFT reductions to FP32 |

<a name="sec-23-4-2"></a>

### 23.4.2 Zero-GPU Kernel Reproduction Script and Core Exercises (E23-01–E23-08)

> **One-Command CPU Verification (runs in seconds and matches every chapter figure verbatim)**:
>
> ```bash
> # 1. Run G33: verify cu_seqlens=[0,4,10] (31 valid causal pairs, 24 leaked pairs blocked) and 3D TMRoPE [0,0,0] reset
> .venv/bin/python codes/kernels/g33_varlen_packing_tmrope_reset.py
>
> # 2. Run Toy 08: verify 8-gen synthetic collapse (measured 9.9% / theory 25.1%) vs 50% human anchor (measured 75.8% / theory 86.3%)
> .venv/bin/python codes/toys/toy08_data_collapse.py --verify
> .venv/bin/python codes/toys/toy08_data_collapse.py --break pure_synth
> ```
>
> Step-by-step exercise solutions and non-circular assertions live in standalone workbook `ex23`; multi-GPU YAML configs and `ms-swift / verl` pretraining indices live in `HB-03`.

<div id="q-e23-01"></div>

1. **`E23-01` (Frame-Rate Compute Tax and Four-Modal Length Decay)**: Using Eqs. `(23-1)` and `(23-6)`, compute relative self-attention FLOPs for a `120 s` clip at `50 Hz`, `12.5 Hz`, and `6.25 Hz`; then compute modality weight shares for `txt=40, aud=250, vid=4000` at $\gamma = 0, 0.5, 1.0$.

<div id="q-e23-02"></div>

2. **`E23-02` (Noisy Proxy Gate False-Rejection Knee)**: Given clean speech quality $q = 3.2$ and scorer noise $\sigma_q = 0.18$, apply Eq. `(23-2)` to compare single-clip pass rates at $\tau_{\mathrm{dns}} = 2.8, 3.0, 3.5$, and explain why Track-T must avoid a uniform `3.0` cutoff.

<div id="q-e23-03"></div>

3. **`E23-03` (MinHash LSH Detection and `JIT-17` Audit)**: Using Eq. `(23-3)`, compare collision probabilities for $(b=16, r=8)$ and $(b=32, r=4)$ at $s = 0.80$ and $s = 0.30$; then identify two `JIT-17` violations in a commercial manifest claiming `17,801 h` across all four `WenetSpeech4TTS` tiers plus original `Emilia`.

<div id="q-e23-04"></div>

4. **`E23-04` (Recursive Collapse and `Toy 08` Cross-Check)**: With $\gamma_{\mathrm{dec}} = 0.85$ and $n_{\mathrm{eff}} = 100$, evaluate Eq. `(23-5)` for steady-state and generation-8 variance at $\rho_{\mathrm{real}} = 0.0, 0.25, 0.50$, and verify against `toy08_data_collapse.py --verify`.

<div id="q-e23-05"></div>

5. **`E23-05` (Temperature Mixing and `50%` Text-Replay ODE)**: Hand-compute exact sampling proportions via Eq. `(23-8)` for four language pools `[10000, 625, 16, 1]` at $T_{\mathrm{mix}} = 1, 2, 4$; then solve Eq. `(23-9)` with $\eta_{\mathrm{aud}} = 1.2, \eta_{\mathrm{txt}} = 1.0$ for the minimum $\rho_{\mathrm{txt}}$ keeping $\Delta_\infty \le 1.5$.

<div id="q-e23-06"></div>

6. **`E23-06` (`G33` Sequence Packing and 3D TMRoPE Reset)**: For three clips of lengths `[3, 5, 4]`, compute rectangular padding waste, valid block-diagonal causal pairs, and leaked pairs without `cu_seqlens` using Eqs. `(23-11)` and `(23-12)`. Following [`g33_varlen_packing_tmrope_reset.py`](../codes/kernels/g33_varlen_packing_tmrope_reset.py), write the reset 3D coordinates for clip 3 (one `2×2` video frame).

<div id="q-e23-07"></div>

7. **`E23-07` (`FSDP2` Memory Accounting and `Ulysses / Ring` Layout)**: Apply Eq. `(23-14)` to compare per-GPU static model-state bytes of `ZeRO-2` and `FSDP2` for a `30B` model on `8×A800` (`80 GiB` VRAM). Then design a legal `USP (P_u, P_r)` layout for a 7B model (`n_kv = 4`) training on `30 min` (`45,000` tokens) audio across `16×A800` (2 nodes) and justify Zig-Zag load balancing.

<div id="q-e23-08"></div>

8. **`E23-08` (Effective Batch Scaling and BF16 Master-Weight Floor)**: Scaling `micro=2, accum=32, lr=1e-4` from `1×A800` to `8×A800` while doubling effective batch size to `128`, compute the new `accum` and square-root learning rate via Eq. `(23-16)`, and explain why pure BF16 weights silently swallow updates at `lr = 1e-5`.

> **Handoff to Chapter 24 (Multimodal SFT, Anti-Forgetting, and Offline Preference Optimization)**: We now have a dual-track, `JIT-17`-verified, leakage-free omni-modal pretraining pipeline protected by 50% text replay. Fresh out of Stage 2, however, the pretrained backbone still lacks multi-turn tool-calling discipline and loses its native reasoning rapidly under naive fine-tuning—the dreaded Voice Tax. Next, Chapter 24 builds `G34` MoLoRA modality isolation, demystifies `labels = -100` masking, closes the exact single-GPU `1×A800` memory budget, and derives `DPO`, `ORPO`, `SimPO`, and `KTO`.

---

## Primary References and Further Reading

1. **Scaling Laws, Warm-Starting, and Audio-Text Interleaving**: Cuervo, S. & Marxer, R. (2024), *Scaling Properties of Speech Language Models* ([arXiv:2404.00685](https://arxiv.org/abs/2404.00685)); Hassid, M. et al. (2023), *Textually Pretrained Speech Language Models (TWIST)* ([arXiv:2305.13009](https://arxiv.org/abs/2305.13009)); Rubenstein, P. K. et al. (2023), *AudioPaLM* ([arXiv:2306.12925](https://arxiv.org/abs/2306.12925)); Nguyen, T. A. et al. (2024), *Spirit LM: Interleaved Spoken and Written Language Model* ([arXiv:2402.05755](https://arxiv.org/abs/2402.05755)).
2. **Dual-Track Curation, Deduplication, Synchronization, and Model Collapse**: Bredin, H. et al. (2020), *pyannote.audio* ([arXiv:1911.01255](https://arxiv.org/abs/1911.01255)); Reddy, C. K. A. et al. (2021), *DNSMOS* ([arXiv:2010.15258](https://arxiv.org/abs/2010.15258)); Żelasko, P. et al. (2021), *Lhotse* ([arXiv:2110.12561](https://arxiv.org/abs/2110.12561)); Saeki, T. et al. (2022), *UTMOS* ([arXiv:2204.02152](https://arxiv.org/abs/2204.02152)); Bain, M. et al. (2023), *WhisperX* ([arXiv:2303.00747](https://arxiv.org/abs/2303.00747)); Lu, W.-T. et al. (2023), *BS-RoFormer* ([arXiv:2309.02612](https://arxiv.org/abs/2309.02612)); Iashin, V. et al. (2024), *Synchformer* ([arXiv:2401.16423](https://arxiv.org/abs/2401.16423)); Medennikov, I. et al. (2025), *Streaming Sortformer* ([arXiv:2507.18446](https://arxiv.org/abs/2507.18446)); Shumailov, I. et al. (2024), *AI Models Collapse When Trained on Recursively Generated Data* (*Nature*, DOI `10.1038/s41586-024-07566-y`).
3. **Open Speech Corpora and Four-Layer License Boundaries**: Ardila, R. et al. (2020), *Common Voice* ([arXiv:1912.06670](https://arxiv.org/abs/1912.06670)); Drossos, K. et al. (2020), *Clotho* ([arXiv:1910.09387](https://arxiv.org/abs/1910.09387)); Wang, C. et al. (2021), *VoxPopuli* ([arXiv:2101.00390](https://arxiv.org/abs/2101.00390)); Fu, Y. et al. (2021), *AISHELL-4* ([arXiv:2104.03603](https://arxiv.org/abs/2104.03603)); Galvez, D. et al. (2021), *The People's Speech* ([arXiv:2111.09344](https://arxiv.org/abs/2111.09344)); Kang, W. et al. (2023), *Libriheavy* ([arXiv:2309.08105](https://arxiv.org/abs/2309.08105)); Ma, L. et al. (2024), *WenetSpeech4TTS* ([arXiv:2406.05763](https://arxiv.org/abs/2406.05763)); Li, X. et al. (2024/2026), *YODAS v1 & v3* ([arXiv:2406.00899](https://arxiv.org/abs/2406.00899), [arXiv:2609.29448](https://arxiv.org/abs/2609.29448)); He, H. et al. (2024–2026), *Emilia, Emilia-YODAS & Emilia2* ([arXiv:2407.05361](https://arxiv.org/abs/2407.05361), [arXiv:2501.15907](https://arxiv.org/abs/2501.15907), [arXiv:2611.13614](https://arxiv.org/abs/2611.13614)).
4. **Eight Flagship Omni-Modal Pretraining Systems**: Défossez, A. et al. (2024), *Moshi* ([arXiv:2410.00037](https://arxiv.org/abs/2410.00037)); Xu, J. et al. (2025–2026), *Qwen2.5/3/3.5-Omni* & *Qwen3-ASR* ([arXiv:2503.20215](https://arxiv.org/abs/2503.20215), [arXiv:2509.17765](https://arxiv.org/abs/2509.17765), [arXiv:2601.21337](https://arxiv.org/abs/2601.21337), [arXiv:2604.15804](https://arxiv.org/abs/2604.15804)); KimiTeam (2025), *Kimi-Audio* ([arXiv:2504.18425](https://arxiv.org/abs/2504.18425)); Goel, A. et al. (2025), *Audio Flamingo 3* ([arXiv:2507.08128](https://arxiv.org/abs/2507.08128)); StepFun Audio Team (2025), *Step-Audio 2* ([arXiv:2507.16632](https://arxiv.org/abs/2507.16632)); MiMo-Audio Team (2025), *MiMo-Audio* ([arXiv:2512.23808](https://arxiv.org/abs/2512.23808)); OpenBMB (2026), *MiniCPM-o 4.5* ([arXiv:2604.27393](https://arxiv.org/abs/2604.27393)).
5. **Distributed and Sequence-Parallel Foundations**: Rajbhandari, S. et al. (2020), *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models* (SC 2020); PyTorch Team (2024), *PyTorch FSDP2 (`fully_shard` / DTensor) & Distributed Checkpoint*; Jacobs, S. A. et al. (2023), *DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models*; Liu, H. et al. (2024), *Ring Attention with Blockwise Transformers for Near-Infinite Context* (ICLR 2024); Fang, J. & Zhao, S. (2024), *USP: A Unified Sequence Parallelism Approach for Long Context Generative AI*.
