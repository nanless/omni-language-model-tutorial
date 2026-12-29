# Chapter 17 · Pluggable Streaming Speech Output Interfaces and Neural Audio Codec Foundations

🌐 [简体中文](../chapters/17_pluggable-speech-output-codecs.md) ｜ **English**

> **Vol.3 Entry Position and Reading Roadmap**: This chapter opens *Vol.3: Pluggable Speech Output, Full-Duplex Interaction, Voice Agents, and Streaming Serving*. It establishes the book-wide **"Thinker-First"** output engineering principle: abstract speech synthesis as a pluggable streaming interface downstream of the omni-modal understanding backbone, focusing here on decoupling contracts, discrete quantization, and reconstruction fundamentals while leaving high-order continuous diffusion and multi-speaker podcast refinement to the elective generation volume. Across four sections, we walk through **six Thinker-to-Talker decoupling protocols and dual-stream text hygiene (§17.1), MR-STFT and VQ-STE/EMA/RVQ/FSQ core algorithms (§17.2), the `6.25 Hz` training-artifact diagnosis and four generations of neural codecs (§17.3), and Griffin-Lim phase recovery alongside zero-click vocoder TTFA budgeting (§17.4)**.
>
> - **Dual-Track Routing (`Skip-to-Delta`)**: Speech algorithm engineers already fluent in VQ-VAE, RVQ, and neural audio codecs can skim `§17.2.2–§17.2.3` and focus on the six decoupling interfaces and dual-stream hygiene equations in `§17.1`, the `6.25 Hz` cliff root cause in `§17.3.1`, and the four-stage TTFA budget in `§17.4.3`. Text-LLM and backend systems engineers can read `§17.1`, the config specimen dissections in `§17.3.2`, and `§17.4.2–§17.4.3` sequentially while consulting `§17.2` derivations as needed.
> - **Prerequisite Self-Check (3 Questions)**: (1) Why are `12.5 Hz` and `6.25 Hz` frame-rate sweet spots for omni-modal audio entering a Thinker backbone ([Vol.2 Chapter 12 §12.1](12_omni-backbone-tmrope-deltanet.md#sec-12-1))? (2) What distinct physical quantities do STFT magnitude and phase spectra encode ([Vol.1 Chapter 2](02_audio-io-physics-classical-features.md))? (3) Why does plain-text transcription erase paralinguistic and sarcastic cues ([Vol.2 Chapter 11](11_paralinguistics-emotion-asa.md))?
> - **Time Budget**: Interface overview and four-generation map **25 min** | Full derivations and hand checks **60 min** | Running `G24` / `G25`, `toy02` / `toy03`, and listening to 13 shared-gain real clips **30 min**.
> - **Cross-Chapter Baton**: Vol.2 equipped the Thinker brain with continuous acoustic encoders, long-horizon memory, and mechanistic steering so it can hear clearly and reason deeply. This chapter solves how to speak those decisions aloud at sub-`150 ms` time-to-first-audio without sacrificing text intelligence. Once one-way streaming playback runs cleanly, [Chapter 18](18_full-duplex-16step-webrtc-svad.md) tackles what happens when both sides speak at once: speakerphone self-interruption, lossy wireless blackouts, and millisecond turn arbitration.
> - **Kernels and Interactive Workbench**: Two pure-NumPy kernels—[`g24_vq_ste_ema_fsq.py`](../codes/kernels/g24_vq_ste_ema_fsq.py) and [`g25_griffin_lim_phase.py`](../codes/kernels/g25_griffin_lim_phase.py)—paired with [`toy02_rvq_metal.py`](../codes/toys/toy02_rvq_metal.py), [`toy03_tonal_collapse.py`](../codes/toys/toy03_tonal_collapse.py), [Lab 1: Real RVQ/FSQ Quantization and Mel Distortion Workbench](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en), and 13 shared-gain real recordings (`rb_m1_01..07` and `rb_m2_01..06`).

Before deriving a single codec equation, spend 30 seconds letting your ears hear the problem. Lower your headphone or speaker volume to a comfortable level, then play the first four clips in the shared-gain `rb_m2` listening set below (`rb_m2_01` unquantized Mandarin four-tone speech, `rb_m2_02` single-codebook `Q=1`, `rb_m2_04` four-codebook `Q=4`, and `rb_m2_06` the pitch-flattened tonal-collapse probe), followed by `rb_m1_07` (100% exact magnitude spectrum paired with random phase). Three sharply distinct artifacts jump out immediately. At `Q=1`, vocal timbre sounds muffled and sibilant fricatives vanish; flattening $f_0$ collapses the four Mandarin tones (`mā, má, mǎ, mà`) into an ambiguous level pitch; and randomizing phase—even with zero magnitude error—erupts into harsh, hoarse metallic noise.

Those three listening contrasts capture the central tension of speech output engineering. A downstream speaking module must compress acoustic units aggressively to start speaking within `100–150 ms`, yet it cannot backpropagate acoustic gradients into the Thinker backbone and erode reasoning intelligence. Push compression too far, and codebooks collapse, lexical tones flatten, and transients smear; slice streaming chunks carelessly, and every boundary pops with periodic clicks. This chapter lays out the complete contract and mathematical foundations from Thinker intent to continuous outgoing audio.

> **Minimal Operational Metrics Box (full protocols and four audio evaluation rules live in the Vol.5 evaluation chapter)**
>
> - **Subjective vs. Proxy Quality Boundaries**: Never subtract absolute MOS scores measured across separate listening panels; rely on same-panel blind tests, CMOS, or MUSHRA comparisons. UTMOS, DNSMOS, FAD, and ASR error rates (dWER / WER) are engineering proxies, not substitutes for human listening.
> - **TTFA and Real-Time Factor Accounting**: **Time to First Audio (TTFA)** spans from the first readable text or semantic unit to the first playable PCM frame emitted by the vocoder. Normalize Real-Time Factor (`RTF`) by newly produced hop duration, always citing causality or lookahead frames, hardware SKU, and concurrency $C$.
> - **Bitrate, Memory, and Artifact Probes**: Report codec bitrates in decimal `bps / kbps` and model memory in binary `KiB / MiB / GiB`. Every low-bitrate codec or vocoder speedup must be audited against Mandarin four-tone $f_0$ contours and `4–8 kHz` voiceless fricatives.

### Core Notation Quick Reference

| Symbol | Meaning and Engineering Intuition | First Appears |
|---|---|---|
| $\mathcal{F},\ P_{\mathcal{F}},\ \mathcal{C}(c_i)$ | Forbidden formatting token set, total probability mass of $\mathcal{F}$, and valid reading set for character $c_i$ | §17.1.3 |
| $\mathbf{S}_m,\ \hat{\mathbf{S}}_m,\ \mathcal{L}_{\mathrm{sc}}^{(m)},\ \mathcal{L}_{\mathrm{mag}}^{(m)}$ | Ground-truth and reconstructed STFT magnitude spectra at scale $m$, linear spectral convergence, and log-magnitude $L_1$ loss | §17.2.1 |
| $\mathbf{z}_{e,t},\ \mathbf{e}_k,\ \mathbf{z}_{q,t},\ \beta_{\mathrm{cmt}}$ | Frame-$t$ encoder output, $k$-th codebook vector, nearest quantized vector, and commitment loss weight | §17.2.2 |
| $\mathbf{r}_q,\ Q,\ V_q,\ R_{\mathrm{bps}}$ | Stage-$q$ residual vector, RVQ codebook depth, stage-$q$ vocabulary size, and total bitrate | §17.2.3 |
| $L_j,\ h_j,\ d_j,\ q_j$ | FSQ quantization levels on axis $j$, half-width $(L_j-1)/2$, non-negative integer grid index, and centered coordinate | §17.2.3 |
| $f_r,\ T_{\mathrm{frame}},\ \rho_{\mathrm{VFR}}$ | Discrete acoustic frame rate (`Hz`), physical single-frame buffering floor (`ms`), and variable-frame-rate compression ratio | §17.3.1 |
| $P_{\mathcal{A}},\ P_{\mathcal{C}},\ \mathrm{SC}$ | Griffin-Lim fixed-magnitude projection, consistent-STFT subspace projection, and relative spectral convergence error | §17.4.1 |
| $K,\ S,\ C_l,\ \Omega(\rho),\ T_{\mathrm{TTFA}}$ | Convolution kernel width, upsampling stride, causal ring-buffer frames, OLA compute overhead ratio, and time-to-first-audio | §17.4.2 |

---

<a name="sec-17-1"></a>

## 17.1 Architectural Convergence and Six Standard Thinker-to-Talker Decoupling Protocols

When newcomers build their first omni-modal voice assistant, an appealing symmetry immediately suggests itself. Since feeding continuous acoustic encoders straight into a large language model lets the model hear sarcasm and background events, why not fold discrete speech codebooks directly into the same backbone and train everything end-to-end? That clean symmetry repeatedly crashes into severe cognitive degradation on production benchmarks.

<a name="sec-17-1-1"></a>

### 17.1.1 Why "End-to-End Input" Does Not Imply Tightly Coupled Output

Input and output obey opposite information-theoretic regimes. Input is a **many-to-one compression**: tens of thousands of waveform samples per second—carrying stress, sighs, and ambient clues—must be distilled into a compact semantic reasoning space. Truncating input through a text-only ASR front-end discards paralinguistic cues that downstream modules can never reconstruct. Output is the reverse, a **one-to-many expansion**: once the Thinker decides what to say and in what tone, fine acoustic realization—formant transitions, breath jitter, glottal pulse phases—absorbs more than `90%` of the bit stream while contributing almost no logical reasoning signal.

Forcing one shared language backbone to perform math reasoning, tool calls, and safety refusals while simultaneously fitting high-rate multi-codebook acoustic frames floods its weights with low-semantic, locally correlated acoustic gradients. **`VoiceBench`** (`arXiv:2410.17196`) quantified this **Speech Tax** on an identical `LLaMA-3.1-8B` base. Relative to a `Whisper-v3 + LLaMA-3.1-8B` cascaded baseline, tightly coupled speech fine-tuning in `LLaMA-Omni` dragged instruction following (IFEval) from `69.53` down to **`14.87`** (a **`54.66 pp`** drop), safety refusal (AdvBench) from `98.08` down to **`11.35`** (**`86.73 pp`** lower), and complex reasoning (BBH) from `69.70` down to **`49.20`** (**`20.50 pp`** lower).

Native tightly coupled dual-stream models face the same pressure: on the same benchmark, `Moshi` (`arXiv:2410.00037`) scores `2.01` on AlpacaEval and `15.64` on SD-QA. Multi-hop reasoning (`VERA`, `arXiv:2509.26542`), spoken dialogue (`WavBench`, `arXiv:2602.12135`), `SD-Eval`, and `URO-Bench` confirm this pattern across task families.

Industry architectures therefore converged on the **Thinker-Talker decoupled paradigm**. Moving from `Qwen2.5-Omni` (`arXiv:2503.20215`) to `Qwen3-Omni` (`arXiv:2509.17765`), engineers deliberately loosened the Talker's backward coupling to top-level Thinker text hidden states, letting the Thinker emit discrete text plus controlled lower-layer multimodal cues while a lightweight independent Talker handles streaming synthesis. On the full-duplex side, Kyutai's `Unmute / DSM` (`arXiv:2509.08753`) likewise decoupled a strong text LLM from a streaming speech codec interface, preserving RAG, function calling, and safety guardrails intact. The table below draws the clean capability boundary between the Thinker backbone and a tightly coupled Talker bypass:

| Ownership Domain | Core Capability | Engineering Mechanism and Design Conclusion |
|---|---|---|
| **100% Owned by Thinker** | Logical reasoning, tool calling, RAG, and safety compliance | Driven by text-and-understanding pretraining scale and structured guardrails; joint acoustic gradients bring negative transfer |
| **100% Owned by Thinker** | Paralinguistic sarcasm, ambient audio events, and long-horizon memory | Delivered losslessly by continuous input audio encoders into Thinker KV state, independent of output weight sharing |
| **100% Owned by Thinker** | Speaking style, emotional directives, and pause intent | High-level conversational intent is decided by the Thinker; the Talker acts purely as a downstream acoustic executor |
| **Talker Bypass Marginal Gain** | Mid-sentence non-verbal vocalizations and cross-lingual prosody transfer | Chuckles, sighs, and source speaking tempo pass via hidden-state cues, avoiding rigid explicit control tags |
| **Talker Bypass Marginal Gain** | Shaving `50–100 ms` text queuing and tight duplex alignment | Skips standalone TTS sentence chunking to support `160–200 ms` micro-prosodic synchronization |

<a name="sec-17-1-2"></a>

### 17.1.2 Six Standard Thinker-to-Talker Decoupling Protocols

Once output is treated as pluggable, an architect's first concrete decision is straightforward: **what exact signal crosses the bridge between Thinker and Talker?** Panel B (right) of Figure 17-1 maps how modern speech systems converge onto **six standard decoupling protocols**. They span a clear spectrum from plain text through hidden-state bypasses and layered discrete codes to continuous latents and direct causal vocoding.

![Figure 17-1: Neural audio quantization evolution, six streaming Thinker-to-Talker interfaces, and the 6.25 Hz frame-rate boundary](../figures_en/svg/svg_v3_v3_01_codec_vq_fsq_6interfaces.svg)

*Figure 17-1 contrasts quantization mechanics on the left (Panel A: VQ-VAE with STE + EMA, multi-stage RVQ, and codebook-free FSQ) against the six pluggable Thinker-to-Talker streaming interfaces on the right (Panel B), highlighting the `6.25 Hz` physical buffering floor and training-slice artifact warning along the bottom.*

| Protocol Family | Thinker Outbound Contract | Representative Systems and Topology | TTFA Potential | Text Intelligence Retention and Trade-Offs |
|---|---|---|---|---|
| **Protocol 1 · Streaming Text TTS** | UTF-8 word stream + explicit emotion/pause tags | `LiveKit / Pipecat` pipelines, `CosyVoice 2/3`, `Kokoro` | `150–320 ms` (word-level streaming) | **Zero Speech Tax**, swappable LLM backbones, full RAG/tool auditability; no seamless mid-word laughs and incurs text normalization tax |
| **Protocol 2 · Text + Hidden-State Conditioning** | Discrete text tokens + selected Thinker hidden states (gated via `detach()`) | `Qwen2.5/3-Omni` Thinker-Talker, `Freeze-Omni` | `100–240 ms` | Preserves native Thinker reasoning while conveying subtle affect and prosodic cues; cross-service transport must ship high-dimensional floats |
| **Protocol 3 · Interleaved Semantic Tokens** | Single stream alternating text and discrete semantic audio codes at fixed ratio `R:W` | `GLM-4-Voice` (`13:26`), `LLaMA-Omni 2` (`3:10`) | `150–580 ms` | Speaks while writing inside a standard single-stream autoregressive backbone; full-parameter joint tuning risks Speech Tax without isolation or text replay |
| **Protocol 4 · Hierarchical RVQ Dual-Brain** | Temporal backbone emits layer-1 semantic/monologue code; depth subnetwork expands remaining $Q-1$ acoustic layers in-step | `Moshi / Mimi`, `Qwen3-TTS-12Hz` (28L backbone + 5L MTP) | **`97–200 ms`** | Compresses multi-codebook sequence length by $Q\times$, avoiding $Q^2$ attention blowup; sensitive to semantic-vs-acoustic loss balance and delay offset |
| **Protocol 5 · Continuous Latent Diffusion / Flow Matching** | Text or semantic prefix drives chunk-causal DiT / OT-CFM predicting continuous Mel or latents | `CosyVoice 2` sliding CFM, `Qwen2.5-Omni` DiT, `VibeVoice` | `150–1,040 ms` (chunk and step dependent) | Avoids discrete metallic artifacts and codebook collapse with high naturalness; multi-step ODE sampling and chunk lookahead inflate compute and latency |
| **Protocol 6 · Direct Causal Implicit Vocoding** | Backbone features or 16 compact code layers feed a single-step causal decoder emitting `24 kHz` PCM directly | `Qwen3-TTS-12Hz Code2Wav`, causal `HiFi-GAN / Vocos` | **`97–150 ms`** | Zero lookahead frames and single-step waveform emission, eliminating multi-step diffusion; upstream codebooks must carry full timbre and harmonic detail |

These six protocols are modular building blocks rather than mutually exclusive silos. Production flagships routinely compose pairs of them. For instance, `Qwen3-TTS-12Hz` (`arXiv:2601.15621`) combines **Protocol 4** and **Protocol 6**: a 28-layer Talker predicts the first semantic code, a 5-layer Code Predictor expands the remaining 15 acoustic layers, and causal `Code2Wav` generates `24 kHz` waveforms in one pass, compressing streaming first-packet latency to **`97 ms`**. Conversely, enterprise Voice Agents that simultaneously render rich screen text, invoke external tools, and require studio-grade narration default to **Protocol 1** or a `detach()`-isolated **Protocol 2**, locking in zero Speech Tax before deciding whether hidden-state cues justify extra serving complexity.

<a name="sec-17-1-3"></a>

### 17.1.3 Bi-Directional Streaming Launch, Dual-Stream Text Hygiene, and Backpressure Write-Back

Once the bridge protocol is chosen, production failures rarely come from vocoder weights. They come from four cross-brain interface contracts: **launch pacing, text hygiene, asynchronous backpressure, and playback-offset write-back**.

**Contract 1: Ditch sentence-boundary waiting for interleaved word-level streaming.** Naive cascaded TTS waits for a period before synthesizing; on a 25-word reply, waiting for punctuation alone burns `500–700 ms`. Modern streaming interfaces read and write in interleaved increments. `CosyVoice 2` (`arXiv:2412.10117`) reads `5` text tokens and immediately emits `15` speech tokens (padding if text lags). **`LLaMA-Omni 2`** (`arXiv:2505.02625`—accurately classified as a **half-duplex interleaved streaming interface** rather than native full-duplex) adopts **`R:W = 3:10`** interleaving, achieving roughly `582.91 ms` first-chunk latency, `3.26%` transcript WER (beating `3.40%` offline generation), and `4.19` UTMOS. `Qwen3-TTS-12Hz` goes further with dual-track masking to begin speaking on the very first word. To guarantee continuous playback without buffer underruns, read-write interleaving must satisfy one clean throughput inequality:

$$
r_{\mathrm{think}} \cdot \frac{W_{\mathrm{step}}}{R_{\mathrm{step}}} \ge f_r \quad \Longleftrightarrow \quad \frac{R_{\mathrm{step}}}{W_{\mathrm{step}}} \le \frac{r_{\mathrm{think}}}{f_r} \tag{17-1}
$$

Here, $r_{\mathrm{think}}$ denotes the Thinker's steady-state text generation speed (`tok/s`), $R_{\mathrm{step}}$ and $W_{\mathrm{step}}$ denote the text tokens read and acoustic tokens written per interleaved cycle, and $f_r$ is the downstream acoustic frame rate (`Hz`). Check the intuition mentally: at $f_r = 25\ \mathrm{Hz}$ with ratio `R:W = 3:10`, continuous playback demands $r_{\mathrm{think}} \ge 25 \times (3/10) = \mathbf{7.5\ \mathrm{tok/s}}$. If backend queuing drags $r_{\mathrm{think}}$ down to `5 tok/s`, even a fast first packet will starve and stutter within two seconds.

**Contract 2: Dual-stream hygiene isolation, `forbidden_tokens` masking, and `g2pW` polyphone masks.** Modern Thinkers output Markdown headings, bold asterisks `**`, code backticks `` ` ``, LaTeX math, and JSON tool payloads for visual UIs, while speakers must sound naturally spoken. Piping the raw display stream into a Talker makes the assistant recite `"asterisk asterisk item one, backtick python"` aloud. Production systems enforce **hard isolation between the Display Stream and the Speech Stream**, placing three hygiene guards on the speech branch: (1) spoken-style alignment (e.g., `Ready to Speak`, `arXiv:2609.01246`), (2) decode-time `forbidden_tokens` hard masking, and (3) non-standard word normalization (NSW/WFST and `PolyNorm`, `arXiv:2511.03080`—strict inverses of ASR inverse text normalization like `CPPF`, `arXiv:2309.07413`) combined with polyphone disambiguation.

![Figure 17-2: Four-stage pre-TTS text hygiene defense—spoken alignment, forbidden_tokens masking, NSW normalization, and Mandarin polyphone disambiguation](../figures_en/fig108_concept_pre_tts_text_hygiene.png)

*Figure 17-2 maps the four-stage text hygiene pipeline guarding the Speech Stream before acoustic synthesis, alongside its inverse-test symmetry with upstream ASR text normalization.*

Decode-time hard masking does not silently delete forbidden tokens after sampling; it clamps logits for the forbidden set $\mathcal{F}$ to $-\infty$ prior to Softmax normalization. Let the unmasked single-step distribution be $P_{\mathrm{raw}}(k) = \exp(z_k / T_{\mathrm{temp}}) / Z_{\mathrm{raw}}$, with forbidden probability mass $P_{\mathcal{F}} = \sum_{j \in \mathcal{F}} P_{\mathrm{raw}}(j) < 1$. Masking rescales all surviving spoken tokens by one uniform factor while preserving every relative ratio intact:

$$
P_{\mathrm{masked}}(k) = \frac{\exp(\tilde{z}_k / T_{\mathrm{temp}})}{\sum_{j \notin \mathcal{F}} \exp(z_j / T_{\mathrm{temp}}) + \sum_{j \in \mathcal{F}} \exp(-\infty)} = \frac{P_{\mathrm{raw}}(k)}{1 - P_{\mathcal{F}}}, \qquad P_{\mathrm{masked}}(j) = 0 \quad (\forall j \in \mathcal{F}) \tag{17-2}
$$

Here, $\tilde{z}_k$ denotes the masked logit after clamping $\mathcal{F}$ to $-\infty$, $T_{\mathrm{temp}}$ is sampling temperature, $Z_{\mathrm{raw}}$ is the original partition function, and $P_{\mathrm{masked}}(k)$ is the renormalized probability over valid spoken tokens. Verify with a 10-second integer check: suppose `**` and `#` together claim `60%` of raw mass, while `"hello"` holds `24%` and `"world"` holds `16%` (a `3:2` ratio). Clamping the forbidden tokens leaves `40%` valid mass; dividing by `0.4` (multiplying by `2.5`) lifts `"hello"` to **`60%`** and `"world"` to **`40%`**, preserving the `3:2` ratio exactly. Crucially, apply this mask only on the forked Speech Stream—never ban `{}` or `*` on a shared backbone stream that also emits JSON tool calls.

At the Mandarin grapheme-to-phoneme (G2P) stage, unconstrained Softmax across all 1,300+ tonal syllables $\mathcal{P}_{\mathrm{all}}$ can assign a character a pronunciation absent from the lexicon. **`g2pW`** (`arXiv:2203.10430`) applies a hard indicator mask over the character's valid dictionary set $\mathcal{C}(c_i)$, combining contextual hidden state $\mathbf{h}_i$, syllable prototype $\mathbf{u}_p$, and lexical prior weight $w_{c_i,p} \ge 0$:

$$
P_{\mathrm{g2pW}}\!\left(p \mid \mathbf{h}_i, c_i\right) = \frac{\mathbb{I}[p \in \mathcal{C}(c_i)]\, w_{c_i, p}\exp\!\left(\mathbf{u}_p^\top \mathbf{h}_i\right)}{\sum_{q \in \mathcal{C}(c_i)} w_{c_i, q}\exp\!\left(\mathbf{u}_q^\top \mathbf{h}_i\right)} \tag{17-3}
$$

Here, $\mathbb{I}[\cdot]$ denotes the indicator function, $c_i$ is the $i$-th input character, $\mathcal{C}(c_i)$ is its dictionary-valid reading set, and $p, q$ index tonal syllables. For the classic Mandarin polyphone *xíng / háng* ("walk" vs. "bank"), $\mathcal{C}(c_i)$ locks strictly to `{xíng, háng}`, zeroing out every illegal syllable regardless of context score. For novel brand names or rare surnames, production engines such as `CosyVoice 3` (`arXiv:2505.17589`) layer inline Pinyin overrides on top without retraining.

**Contracts 3 and 4: Asynchronous backpressure watermarks and `played_ms` truncation write-back.** Streaming Talkers on modern GPUs typically synthesize at `4×–8×` real time (`RTF ≈ 0.12–0.25`). Without flow control, by the time the user hears second `1`, the backend has already synthesized the entire 15-second answer. If the user barges in at `1.5 s`, `13.5 s` of precomputed acoustic tokens and waveforms are thrown away—burning over `200%` wasted GPU compute. Production Talkers enforce a **high/low watermark backpressure buffer** (pausing synthesis above `H_buf = 1.5–2.0 s` and resuming below `L_buf = 0.5 s`), capping wasted barge-in compute strictly at $H_{\mathrm{buf}}$. Alongside every PCM chunk, the Talker also emits word/character start-end timestamps so the client can report actual DAC playback `played_ms` on interruption, letting the cloud slice Thinker dialogue history accurately (full rollback protocol in Chapter 21).

These four contracts define how the Thinker hands off speech intent. Yet whenever Protocols 3, 4, or 6 compress continuous audio into discrete codes and reconstruct waveforms, we hit the core algorithmic hurdles of neural audio codecs: why time-domain MSE fails, how gradients cross non-differentiable lookup tables, and how dead codebooks are revived. Let us open the engine using pure-NumPy kernel `G24`.

---

<a name="sec-17-2"></a>

## 17.2 Core Neural Codec Algorithms: Reconstruction Loss, VQ-STE, EMA, RVQ, and FSQ (`G24`)

Compressing a `24 kHz` continuous waveform into a few dozen integers per second and reconstructing it transparently requires clearing three mathematical gates: **perceptual frequency-domain reconstruction (MR-STFT + adversarial discriminators), non-differentiable lookup backpropagation (VQ-STE + commitment loss + EMA revival), and rate-complexity scaling (RVQ vs. codebook-free FSQ)**.

<a name="sec-17-2-1"></a>

### 17.2.1 Multi-Resolution STFT Loss (MR-STFT) and Adversarial Gradient Balancing

A newcomer building an audio autoencoder naturally starts with time-domain mean squared error, $\frac{1}{N}\sum_n (x[n] - \hat{x}[n])^2$. That choice fails immediately. Shifting a pure sine wave by half a period to invert its sign ($\hat{x}[n] = -x[n]$) sounds virtually identical to human ears, yet quadruples time-domain MSE to `4×` the signal energy. Conversely, wiping out high-frequency fricatives—which carry only `1%–2%` of total energy—barely moves time-domain MSE while making speech sound muffled under a thick blanket.

Industrial neural codecs (`SoundStream`, `arXiv:2107.03312`; `EnCodec`, `arXiv:2210.13438`; `DAC`, `arXiv:2306.06546`) evaluate **Multi-Resolution STFT Loss (MR-STFT)** across $M$ complementary window lengths—short windows lock sharp plosives while long windows resolve tight harmonics—pairing a **linear spectral convergence term** with a **log-magnitude $L_1$ term** so high-energy formants stay anchored while faint fricatives receive amplified relative penalties:

$$
\mathcal{L}_{\mathrm{sc}}^{(m)} = \frac{\|\mathbf{S}_m - \hat{\mathbf{S}}_m\|_{F}}{\|\mathbf{S}_m\|_{F} + \varepsilon}, \qquad
\mathcal{L}_{\mathrm{mag}}^{(m)} = \frac{1}{N_m}\left\|\ln(\mathbf{S}_m + \varepsilon) - \ln(\hat{\mathbf{S}}_m + \varepsilon)\right\|_{1} \tag{17-4}
$$

Here, $\mathbf{S}_m$ and $\hat{\mathbf{S}}_m$ denote the ground-truth and reconstructed STFT magnitude spectra at FFT scale $m$, $\|\cdot\|_F$ is the Frobenius norm across all time-frequency bins, $N_m$ is the number of bins at scale $m$, and $\varepsilon = 10^{-7}$ prevents division by zero and log divergence. Averaging $\mathcal{L}_{\mathrm{sc}}^{(m)} + \mathcal{L}_{\mathrm{mag}}^{(m)}$ over all $M$ scales yields the total MR-STFT objective.

**15-second integer mental check:** Suppose a frame contains just two bins with target magnitude **`[10, 2]`** (`10` for a strong fundamental, `2` for a faint fricative), and reconstruction keeps the fundamental intact while halving the fricative to **`[10, 1]`**. Linear spectral convergence sees a numerator of `1` over $\sqrt{10^2 + 2^2} = \sqrt{104} \approx 10.2$, yielding only **`0.098`** (under 10%—nearly blind to the loss). Log-magnitude $L_1$, however, scores `0` on the fundamental and $|\ln 2 - \ln 1| = \ln 2 \approx \mathbf{0.693}$ on the fricative, averaging **`0.347`**—more than `3.5×` stronger penalty on high-frequency erosion.

Magnitude spectra alone still have a blind spot: they do not constrain phase coherence across adjacent bins or frames. At `1–3 kbps`, decoders trained solely with MR-STFT retain a persistent metallic buzz. Modern codecs therefore pair MR-STFT with three complementary adversarial discriminators: **Multi-Period Discriminators (MPD)** fold 1D waveforms into 2D grids at prime periods $p \in \{2, 3, 5, 7, 11\}$ to catch harmonic glitches; **Multi-Scale Discriminators (MSD)** inspect coarse energy envelopes on downsampled waveforms; and **Multi-Scale STFT Discriminators (MS-STFTD)** audit real and imaginary complex spectra directly for phase continuity. Because rogue discriminator gradients can overwhelm reconstruction loss and destabilize training, `EnCodec` adds a gradient-norm balancer that rescales each branch to fixed target weights, while `Mimi` at ultra-low `1.1 kbps` drops pointwise magnitude reconstruction altogether, relying on Hinge adversarial loss, normalized feature matching, and semantic distillation for crisper voice texture.

<details><summary>[Math Deep Dive] MR-STFT Multi-Scale Aggregation, Hinge GAN Loss, and Normalized Feature Matching</summary>

$$
\mathcal{L}_{\mathrm{MR\text{-}STFT}}(x, \hat{x}) = \frac{1}{M}\sum_{m=1}^{M}\left(\mathcal{L}_{\mathrm{sc}}^{(m)} + \mathcal{L}_{\mathrm{mag}}^{(m)}\right)
$$

Here, $\mathcal{L}_{\mathrm{MR\text{-}STFT}}$ averages linear spectral convergence $\mathcal{L}_{\mathrm{sc}}^{(m)}$ and log-magnitude error $\mathcal{L}_{\mathrm{mag}}^{(m)}$ across $M$ window scales for true waveform $x$ and reconstruction $\hat{x}$.

Let $\{\mathcal{D}_{\phi, k}\}_{k=1}^{K_D}$ denote $K_D$ discriminators and $\hat{x} = \mathcal{G}_\theta(x)$ the generator output. Truncated Hinge objectives stop pushing scores once real clips exceed `+1` and fake clips drop below `-1`, preventing vanishing gradients:

$$
\mathcal{L}_{\mathcal{D}}^{\mathrm{hinge}} = \frac{1}{K_D}\sum_{k=1}^{K_D}\Big(\mathbb{E}_{x}[\max(0, 1 - \mathcal{D}_{\phi, k}(x))] + \mathbb{E}_{\hat{x}}[\max(0, 1 + \mathcal{D}_{\phi, k}(\hat{x}))]\Big), \qquad
\mathcal{L}_{\mathcal{G}}^{\mathrm{codec}} = \frac{1}{K_D}\sum_{k=1}^{K_D}\mathbb{E}_{\hat{x}}[\max(0, 1 - \mathcal{D}_{\phi, k}(\hat{x}))]
$$

Here, $\mathcal{L}_{\mathcal{D}}^{\mathrm{hinge}}$ and $\mathcal{L}_{\mathcal{G}}^{\mathrm{codec}}$ represent the averaged discriminator and generator adversarial objectives across all $K_D$ discriminators.

Adding a normalized $L_1$ feature-matching loss $\mathcal{L}_{\mathrm{FM}}$ across each discriminator's $L_k$ hidden layers further stabilizes adversarial convergence:

$$
\mathcal{L}_{\mathrm{FM}}(\mathcal{G}_\theta) = \frac{1}{K_D}\sum_{k=1}^{K_D}\frac{1}{L_k}\sum_{l=1}^{L_k} \frac{\|\mathcal{D}_{\phi, k}^{(l)}(x) - \mathcal{D}_{\phi, k}^{(l)}(\hat{x})\|_{1}}{\|\mathcal{D}_{\phi, k}^{(l)}(x)\|_{1} + \varepsilon}
$$

Here, $\mathcal{D}_{\phi, k}^{(l)}(\cdot)$ denotes the $l$-th intermediate feature map of discriminator $k$, normalized by the real-signal $L_1$ norm plus stabilizer $\varepsilon$.

</details>

<a name="sec-17-2-2"></a>

### 17.2.2 VQ-VAE, Straight-Through Estimator (STE), EMA Updates, and Dead-Code Revival (`G24`)

The second gate confronts discretization directly. Mapping a continuous encoder vector $\mathbf{z}_{e,t} \in \mathbb{R}^D$ to an integer index searches a codebook $\mathbf{E} = \{\mathbf{e}_1, \dots, \mathbf{e}_K\}$ for its Euclidean nearest neighbor: $k_t^* = \arg\min_k \|\mathbf{z}_{e,t} - \mathbf{e}_k\|_2^2$, passing $\mathbf{z}_{q,t} = \mathbf{e}_{k_t^*}$ to the decoder. Because nearest-neighbor lookup is a piecewise-constant step function with zero derivative almost everywhere, backpropagation stops dead at the bottleneck and the encoder never sees decoder reconstruction error.

**VQ-VAE** (`arXiv:1711.00937`) bridges the gap with a one-line **Straight-Through Estimator (STE)** paired with a bidirectional pull objective—codebook loss plus commitment loss—to keep encoder outputs and codebook vectors locked together:

$$
\mathbf{z}_{q,t}^{\mathrm{STE}} = \mathbf{z}_{e,t} + \operatorname{sg}\!\left[\mathbf{e}_{k_t^*} - \mathbf{z}_{e,t}\right], \qquad
\mathcal{L}_{\mathrm{VQ}} = \underbrace{\frac{1}{N}\sum_{t=1}^{N}\left\|\operatorname{sg}[\mathbf{z}_{e,t}] - \mathbf{e}_{k_t^*}\right\|_2^2}_{\mathcal{L}_{\mathrm{cb}}} + \underbrace{\frac{\beta_{\mathrm{cmt}}}{N}\sum_{t=1}^{N}\left\|\mathbf{z}_{e,t} - \operatorname{sg}[\mathbf{e}_{k_t^*}]\right\|_2^2}_{\mathcal{L}_{\mathrm{cmt}}} \tag{17-5}
$$

Here, $\operatorname{sg}[\cdot]$ denotes the stop-gradient operator (identity in forward pass, zero derivative in backward pass), $N$ is the number of frames in the batch, $\mathbf{z}_{q,t}^{\mathrm{STE}}$ is the forward-equivalent quantized vector sent to the decoder, $\mathcal{L}_{\mathrm{cb}}$ pulls selected codewords toward encoder outputs, $\mathcal{L}_{\mathrm{cmt}}$ anchors encoder outputs so they do not drift unboundedly, and $\beta_{\mathrm{cmt}}$ is the commitment weight (typically `0.25`). Differentiating gives the two exact backward update rules:

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{z}_{e,t}} = \frac{\partial \mathcal{L}_{\mathrm{rec}}}{\partial \mathbf{z}_{q,t}} + \frac{2\beta_{\mathrm{cmt}}}{N}\left(\mathbf{z}_{e,t} - \mathbf{e}_{k_t^*}\right), \qquad
\frac{\partial \mathcal{L}_{\mathrm{cb}}}{\partial \mathbf{e}_k} = \frac{2}{N}\sum_{t:\, k_t^* = k}\left(\mathbf{e}_k - \mathbf{z}_{e,t}\right) \tag{17-6}
$$

Here, $\partial \mathcal{L}_{\mathrm{rec}} / \partial \mathbf{z}_{q,t}$ represents the upstream reconstruction gradient flowing back from the decoder, and $\{t:\, k_t^* = k\}$ indexes all frames in the batch assigned to codeword $k$.

![Figure 17-3: VQ-VAE forward argmin break, STE straight-through gradient bridge, and EMA / Rotation Trick / SimVQ / FSQ evolution](../figures_en/fig98_concept_vq_ste_gradient.png)

*Figure 17-3 contrasts the middle `argmin` gradient break against the top STE bridge (adding and subtracting $\mathbf{z}_e$ forwards exact $\mathbf{e}_{k^*}$ while passing the identity Jacobian backward), with four dead-code defenses arrayed along the bottom.*

**20-second integer hand check:** Take a single frame ($N=1$) with encoder output $\mathbf{z}_e = [3, 2]$, codebook entries $\mathbf{e}_0 = [2, 2]$ and $\mathbf{e}_1 = [10, 10]$, and $\beta_{\mathrm{cmt}} = 0.25$. The nearest neighbor is $\mathbf{e}_0$ with squared error $\|\mathbf{z}_e - \mathbf{e}_0\|_2^2 = (3-2)^2 + (2-2)^2 = \mathbf{1.0}$. In the forward pass, $\mathbf{z}_q^{\mathrm{STE}} = [3, 2] + ([2, 2] - [3, 2]) = \mathbf{[2, 2]}$, matching the true codeword identically. The losses evaluate to $\mathcal{L}_{\mathrm{cb}} = \mathbf{1.0}$ and $\mathcal{L}_{\mathrm{cmt}} = 0.25 \times 1.0 = \mathbf{0.25}$, totaling $\mathcal{L}_{\mathrm{VQ}} = \mathbf{1.25}$.

**Dead-code gradient diagnosis:** During backpropagation, the encoder receives the unaltered upstream gradient plus a commitment pull $2 \times 0.25 \times ([3, 2] - [2, 2]) = \mathbf{[0.5, 0]}$. Meanwhile, the distant codeword $\mathbf{e}_1 = [10, 10]$ was selected by zero frames, so its sum in Eq. `(17-6)` is empty and its gradient is identically **`[0, 0]`**. Unless rescued, $\mathbf{e}_1$ never moves back toward the data manifold and becomes a permanent "dead code," shrinking a `1,024`-entry codebook to a few dozen active entries—known as **codebook collapse**.

To cure dead codes and speed convergence, industrial codecs (`SoundStream`, `EnCodec`, `Mimi`) replace explicit gradient updates on the codebook with **Exponential Moving Average (EMA)** updates paired with Laplace smoothing and dead-code restarts:

$$
N_k^{(s)} = \gamma N_k^{(s-1)} + (1 - \gamma) n_k^{(s)}, \qquad
\mathbf{m}_k^{(s)} = \gamma \mathbf{m}_k^{(s-1)} + (1 - \gamma)\sum_{t:\, k_t^* = k}\mathbf{z}_{e,t}, \qquad
\mathbf{e}_k^{(s)} = \frac{\mathbf{m}_k^{(s)}}{\tilde{N}_k^{(s)}} \tag{17-7}
$$

Here, $\gamma \in [0.9, 0.99]$ is the EMA decay factor, $n_k^{(s)}$ is the step-$s$ hit count for codeword $k$, $N_k^{(s)}$ and $\mathbf{m}_k^{(s)}$ are running smoothed counts and feature sums, and $\tilde{N}_k^{(s)} = \frac{N_k^{(s)} + \varepsilon_L}{\sum_j N_j^{(s)} + K\varepsilon_L}\sum_j N_j^{(s)}$ applies Laplace smoothing to avoid division by zero. After each update, any codeword whose smoothed count falls below threshold ($N_k^{(s)} < \tau_{\mathrm{dead}}$) is reseeded directly from randomly sampled active encoder vectors $\mathbf{z}_{e,t}$ in the current batch plus tiny jitter, pulling dead entries straight back into the data cloud. Recent alternatives also stabilize massive codebooks via a shared linear reparameterization (**SimVQ**, `arXiv:2411.02038`) or angle-preserving gradient transport (**Rotation Trick**, `arXiv:2410.06424`).

Running `run_demo()` in pure-NumPy kernel [`codes/kernels/g24_vq_ste_ema_fsq.py`](../codes/kernels/g24_vq_ste_ema_fsq.py) (seed `24`, 16 frames of 4D features, 8 codewords, `beta_cmt = 0.25`) confirms both mechanisms, reporting `vq_ste_loss = 3.721779`. In the EMA revival test—where the last 4 codewords are pushed out to coordinate `100.0` with zeroed counts (`dead_threshold = 0.5`)—a single update revives all **`ema_revived_count = 4`** dead codes, snapping utilization from `50%` straight back to `100%`.

<a name="sec-17-2-3"></a>

### 17.2.3 Residual Vector Quantization (RVQ) vs. Codebook-Free Finite Scalar Quantization (FSQ)

Single-stage VQ hits a **combinatorial explosion wall** on high-fidelity audio. Representing `6 kbps` at `50 Hz` requires `120 bit` per frame, implying a single codebook of $2^{120} \approx 1.3 \times 10^{36}$ entries—impossible to store or search. Industry broke through this wall along two distinct routes: **multi-stage residual refinement (RVQ)** and **codebook-free scalar grids (FSQ)**.

**Route A · Residual Vector Quantization (RVQ):** Instead of one impossibly fine ruler, cascade $Q$ small codebooks in series. Stage 1 quantizes the original vector, subtracts its codeword to form a residual, and hands that residual to stage 2; decoding simply sums all $Q$ selected codewords:

$$
\mathbf{r}_0 = \mathbf{z}_e, \qquad
\mathbf{q}_m = \mathcal{Q}_m(\mathbf{r}_{m-1}), \qquad
\mathbf{r}_m = \mathbf{r}_{m-1} - \mathbf{q}_m, \qquad
\hat{\mathbf{z}} = \sum_{m=1}^{Q}\mathbf{q}_m, \qquad
R_{\mathrm{bps}} = f_r \sum_{m=1}^{Q}\log_2 V_m \tag{17-8}
$$

Here, $\mathbf{r}_m$ denotes the residual remaining after stage $m$, $\mathcal{Q}_m(\cdot)$ is the stage-$m$ nearest-neighbor quantizer, $V_m$ is the stage-$m$ codebook size, $f_r$ is the frame rate, and $R_{\mathrm{bps}}$ is total codec bitrate (`bps`). Verify on the two-stage integer case in `G24`: given $\mathbf{z}_e = [10, 6]$, stage 1 selects $\mathbf{q}_1 = [8, 8]$, leaving residual $\mathbf{r}_1 = [2, -2]$ (`stage_mse[0] = 8.0`); stage 2 matches $\mathbf{q}_2 = [2, -2]$ exactly, zeroing the residual (`stage_mse[1] = 0.0`) so $[8, 8] + [2, -2] = [10, 6]$.

**Route B · Finite Scalar Quantization (FSQ, `arXiv:2309.15505`):** To eliminate learnable codebooks, $\beta_{\mathrm{cmt}}$ tuning, and dead-code restarts altogether, FSQ projects features down to a tiny dimension ($D_{\mathrm{fsq}} \in [5, 8]$), rounds each axis independently onto $L_j$ bounded integer levels, and packs the grid coordinates into a unique single-codebook integer ID via a **mixed-radix bijection**:

$$
h_j = \frac{L_j - 1}{2}, \qquad
d_j = \mathrm{clip}\!\left(\operatorname{round}\!\left(h_j\tanh(z_j) + h_j\right),\; 0,\; L_j - 1\right), \qquad
\mathrm{ID} = \sum_{j=0}^{D_{\mathrm{fsq}}-1} d_j \prod_{r=j+1}^{D_{\mathrm{fsq}}-1} L_r \tag{17-9}
$$

Here, $L_j \ge 2$ denotes the number of discrete levels on axis $j$, $h_j$ is the centered half-width, $d_j \in \{0, \dots, L_j - 1\}$ is the non-negative integer grid digit, $q_j = d_j - h_j$ is the centered coordinate, and the implicit vocabulary size is $V_{\mathrm{FSQ}} = \prod_j L_j$.

Watch out for a subtle **even-level pre-shift bug** when coding FSQ. When $L_j$ is even (such as `L = [4, 4]`, $h_j = 1.5$), the four valid centered coordinates are half-integers `{-1.5, -0.5, +0.5, +1.5}`. Rounding $h_j\tanh(z_j)$ directly only hits integers `{-1, 0, +1}`—three bins instead of four, throwing away `25%` of the vocabulary. Adding $h_j$ first in Eq. `(17-9)` shifts the domain to `[0, L_j - 1]` before rounding, guaranteeing 100% bin coverage for both odd and even $L_j$.

Confirm with a 15-second mental check backed by `G24`: for $\mathbf{L} = [5, 3]$ (half-widths $[2, 1]$, implicit size $5 \times 3 = 15$, big-endian strides $[3, 1]$) and centered point $\mathbf{q} = [1, 0]$, adding the half-width yields $\mathbf{d} = [3, 1]$ and $\mathrm{ID} = 3 \times 3 + 1 \times 1 = \mathbf{10}$. Inverting with `divmod(10, 3) = (3, 1)` and subtracting $[2, 1]$ recovers `[1.0, 0.0]` identically. On `L = [4, 4]`, `G24` empirically covers all **`16 / 16`** implicit IDs with zero dead codes and zero commitment loss.

![Figure 17-4: Geometric partitioning and bitrate comparison across VQ, multi-stage RVQ, and codebook-free FSQ](../figures_en/svg/svg_ch03_vq_rvq_fsq.svg)

*Figure 17-4 contrasts latent-space partitioning across VQ, RVQ, and FSQ: RVQ shrinks residual error balls stage by stage, whereas FSQ tiles a fixed orthogonal lattice that bypasses codebook updates and collapse completely.*

![Figure 17-5: Two geometric philosophies of discrete audio quantization — explicit residual approximation (RVQ) vs implicit integer lattice (FSQ)](../figures_en/fig91_concept_rvq_fsq_geometry.png)

*Figure 17-5 contrasts the two quantizers in 2D latent space: on the left, RVQ cascades residual vectors to tighten error balls stage by stage; on the right, FSQ snaps bounded coordinates directly onto a fixed $5 \times 5 = 25$ implicit integer lattice without learnable codebooks.*

![Figure 17-6: Active codebook utilization and normalized entropy under latent drift comparing vanilla VQ-VAE collapse, EMA dead-code reset, and implicit FSQ](../figures_en/fig15_ch03_codebook_collapse_vs_fsq.png)

*Figure 17-6 benchmarks all three quantizers under latent drift (`V = 64`, batch size `512`). Vanilla VQ-VAE collapses to `15.6%` active utilization and `52.7%` normalized entropy, whereas EMA dead-code resets hold `98.4%` and `95.9%`, and codebook-free FSQ (`L = [4, 4, 4]`) sustains `100%` utilization and `97.7%` entropy throughout.*

![Figure 17-7: Geometric decay of RVQ residual energy across quantizer depth and diminishing marginal SNR returns](../figures_en/fig14_ch03_rvq_residual_decay.png)

*Figure 17-7 tracks error convergence across 8 RVQ stages: the left panel shows residual energy decaying geometrically with depth, while the right panel shows the first two codebooks supplying over half of total cumulative SNR gain before later stages taper off.*

Beyond equations, listening is the decisive arbiter. The table below links all 6 clips in the repository's shared-gain **`rb_m2_01..06`** listening set (`assets/audio/real_bench/part2/`, mono `24 kbps Opus`, locked to a single export gain of **`0.539225`** so per-file peak normalization cannot hide dynamic changes), paired with the Mandarin four-tone `/ma/` collapse probe and verified `toy02` / `toy03` measurements:

| Clip ID and Path | Duration / Shared Gain | Reconstruction Metric and Listening Focus (`MANIFEST_REAL.json` Verified) |
|---|---|---|
| [`rb_m2_01_rvq_ref_unquantized.ogg`](../assets/audio/real_bench/part2/rb_m2_01_rvq_ref_unquantized.ogg) | `4.45 s` / `0.539225` | **Unquantized reference**: Transparent human Mandarin four tones (`mā, má, mǎ, mà`) with crisp pitch inflections and fricatives |
| [`rb_m2_02_rvq_q1.ogg`](../assets/audio/real_bench/part2/rb_m2_02_rvq_q1.ogg) | `4.45 s` / `0.539225` | **RVQ `Q=1` (`SNR/SDR = 3.18 dB`)**: Layer-1 coarse envelope only; timbre homogenizes heavily and high-frequency fricatives vanish |
| [`rb_m2_03_rvq_q2.ogg`](../assets/audio/real_bench/part2/rb_m2_03_rvq_q2.ogg) | `4.45 s` / `0.539225` | **RVQ `Q=2` (`SNR/SDR = 5.67 dB`)**: Stage-2 residual restores core formant outlines, but Tone-3 dipping contours stay rough |
| [`rb_m2_04_rvq_q4.ogg`](../assets/audio/real_bench/part2/rb_m2_04_rvq_q4.ogg) | `4.45 s` / `0.539225` | **RVQ `Q=4` (`SNR/SDR = 7.25 dB`)**: Four residual stages sharply improve tonal clarity and naturalness near practical LM operating bitrates |
| [`rb_m2_05_rvq_q8.ogg`](../assets/audio/real_bench/part2/rb_m2_05_rvq_q8.ogg) | `4.45 s` / `0.539225` | **RVQ `Q=8` (`SNR/SDR = 9.01 dB`)**: Eight stages closely track the unquantized reference, preserving delicate overtones and pitch inflections |
| [`rb_m2_06_rvq_tone_collapse_probe.ogg`](../assets/audio/real_bench/part2/rb_m2_06_rvq_tone_collapse_probe.ogg) | `4.45 s` / `0.539225` | **Tonal collapse probe (`Q=2` + $f_0$ flattened to `140 Hz`)**: Tones 2/3/4 collapse toward Tone 1, exposing low-bitrate tonal failure directly |

To pair Figure 17-6's implicit FSQ lattice and Figure 17-7's RVQ residual decay curves on one real English female voice master, the table below mounts all 6 mono `16 kHz` teaching WAVs from the **`ch03`** shared-gain suite (`2.56 s` each, locked export gain **`0.341059`**). Please **lower your volume before playback**; both series use reference phase with tightened phase-jitter bounds across tiers, forming a joint comparison:

| Audio File (`ch03` Shared-Gain Suite) | Configuration / `MR-STFT` | Listening Focus (Paired with Figures 17-6 and 17-7) |
|---|---|---|
| [ch03_ref_clean.wav](../codes/chapters/ch03/audio/ch03_ref_clean.wav) | Unquantized ref / `0.0000` | **Clean baseline**: Transparent real English female speech (`RMS = -27.67 dBFS`) with crisp sibilants |
| [ch03_rvq_q1_50bps.wav](../codes/chapters/ch03/audio/ch03_rvq_q1_50bps.wav) | `25 Hz` RVQ `Q=1` (`50 bps`) / `1.7461` | **Coarse single stage**: Coarse spectral envelope only; sounds muffled and buzzy as high-band detail collapses |
| [ch03_rvq_q2_100bps.wav](../codes/chapters/ch03/audio/ch03_rvq_q2_100bps.wav) | `25 Hz` RVQ `Q=2` (`100 bps`) / `1.5924` | **Two-stage residual**: Restores clear vowel formants, matching the steep early SNR climb in Figure 17-7 |
| [ch03_rvq_q4_200bps.wav](../codes/chapters/ch03/audio/ch03_rvq_q4_200bps.wav) | `25 Hz` RVQ `Q=4` (`200 bps`) / `1.4067` | **Four-stage detail**: Sharpens consonant transients while illustrating diminishing marginal returns at higher depth |
| [ch03_fsq_3level.wav](../codes/chapters/ch03/audio/ch03_fsq_3level.wav) | `25 Hz` FSQ 3-level (`V=729`) / `2.4343` | **Coarse orthogonal grid**: `[3]^6` scalar lattice introduces audible stepping noise and harshness |
| [ch03_fsq_8level.wav](../codes/chapters/ch03/audio/ch03_fsq_8level.wav) | `25 Hz` FSQ 8-level (`V=262,144`) / `1.4251` | **Fine implicit lattice**: `[8]^6` drops `MR-STFT` to `1.4251` without learnable codebooks, rivaling 4-stage RVQ |

![Figure 17-8: Mandarin four-tone /ma/ fundamental frequency collapse under coarse semantic quantization versus fine-stage tonal recovery](../figures_en/fig80_ch18_tonal_f0_collapse.png)

*Figure 17-8 quantifies how coarse quantization flattens Mandarin four-tone $f_0$ variance. Running `toy03_tonal_collapse.py --verify` records original four-tone `f0_std = 45.3 Hz`, dropping near `0 Hz` under 1-stage coarse flattening and recovering to `44.8 Hz` with 16-level fine quantization; `toy02_rvq_metal.py --verify` likewise shows 4-stage RVQ lifting SNR from `8.19 dB` to `23.72 dB` over 1 stage.*

To drag codebook depth interactively and audition the isolated discarded residual $(x - \hat{x})$, expand **Lab 1 (Sim-03)** below. Try three controls in order. First, switch among the five frontier presets (`Mimi 8-cb`, `X-Codec 2.0 FSQ`, `Voxtral Codec`, `MiMo-Audio-Tokenizer`, and `VibeVoice 7.5 Hz`) in the top bar, and toggle the Mandarin four-tone `/ma/` counterexample to compare `Q=1` against `Q=8`. Then switch the monitor to "Quantization Residual $(x - \hat{x})$" or press the one-click WebAudio A/B button to hear lost fricatives directly.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab01_mel_rvq_codec.html?embed=1&amp;lang=en" data-sim-title="Lab 1 (Sim-03) Interactive Micro-Simulator: Real RVQ / FSQ Quantization and Mel Distortion Workbench">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 1 Real RVQ / FSQ Quantization and Mel Distortion Workbench
      <span class="sim-embed-sub">Switch 5 frontier codec presets, sweep RVQ depth (Q=1..8 / PCM), toggle the Mandarin four-tone counterexample, and audition isolated residual error</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en" target="_blank" rel="noopener">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

With MR-STFT, VQ-STE, EMA, RVQ, and FSQ understood from first principles, we zoom out from single quantizers to full codec architectures. Why did the community long treat `6.25 Hz` as an impassable information-theoretic cliff, and how did four generations of neural audio codecs evolve to balance semantic-acoustic disentanglement, low frame rate, and language-model writability?

---

<a name="sec-17-3"></a>

## 17.3 Ultra-Low Frame-Rate Analysis and Four Generations of Neural Audio Codecs

Before speech language models existed, audio codecs had a single mandate: minimize bitrate while keeping waveforms faithful. The moment discrete audio tokens became the native read-write alphabet of a Thinker or Talker, two harsher constraints entered the picture: **low frame rate** (shrinking autoregressive steps and quadratic attention cost) and **semantic-acoustic disentanglement** (stopping low-level waveform phase jitter from hijacking language modeling).

<a name="sec-17-3-1"></a>

### 17.3.1 The `6.25 Hz` Cliff as a Training Artifact (`arXiv:2606.16969`) and Variable-Frame-Rate Costs

Lowering codec frame rate $f_r$ pays massive dividends for autoregressive language models. Cutting $f_r$ by a factor of $k$ shrinks sequence length by $1/k$ and slashes quadratic self-attention compute by $1/k^2$. Yet physical wall-clock time enforces an unbreakable latency floor on streaming conversation: the encoder must accumulate one entire frame before emitting its first token:

$$
T_{\mathrm{frame}} = \frac{1000}{f_r}\ (\mathrm{ms}), \qquad
\frac{C_{\mathrm{attn}}(f_{r,1})}{C_{\mathrm{attn}}(f_{r,2})} = \left(\frac{f_{r,1}}{f_{r,2}}\right)^2 \tag{17-10}
$$

Here, $T_{\mathrm{frame}}$ denotes the physical single-frame buffering floor (`ms`), $f_r$ is the discrete frame rate (`Hz`), and $C_{\mathrm{attn}}(f_r)$ is the quadratic self-attention cost for a fixed audio duration. Check two landmarks mentally: dropping from `50 Hz` to `12.5 Hz` (`4×` reduction) cuts self-attention to **`1/16`** while raising the single-frame floor from `20 ms` to **`80 ms`**. Dropping further to `6.25 Hz` (`8×` reduction) cuts compute to **`1/64`** while lifting the buffering floor to **`160 ms`**.

For years, pushing neural codecs below `6.25 Hz` triggered abrupt reconstruction collapse, inspiring a tidy folk explanation: "Humans speak 10–15 phonemes per second, so going below `6.25 Hz` hits a Shannon phoneme-collision cliff." **`Probing Low Frame Rate Degradation in Neural Audio Codecs`** (`arXiv:2606.16969`) overturned that assumption via controlled ablations, exposing a **training-slice artifact**. Standard codec pipelines crop training clips to a fixed wall-clock duration (typically `1–2 s`). At `50 Hz`, a `2 s` crop supplies `100` tokens of rich decoder context; at `6.25 Hz`, that same `2 s` crop leaves only `12` tokens, and at `3.125 Hz` barely `6` tokens—starving the decoder of context during training. Simply switching the sampling discipline to **fixed token count per training crop** (extending audio duration proportionally at lower frame rates) lets offline reconstruction glide smoothly down to **`1.6–3.1 Hz`** without collapsing.

What, then, truly confines **real-time full-duplex dialogue** to the `6.25–12.5 Hz` band? Equation `(17-10)`'s physical clock. Human turn-taking gaps center around `200 ms`, leaving a `~320 ms` end-to-end duplex budget. At `3.125 Hz`, buffering just the first frame already burns **`320 ms`** (`640 ms` at `1.56 Hz`)—exhausting the entire response budget before inference even begins.

![Figure 17-9: Streaming 6.25 Hz physical buffering floor versus the arXiv:2606.16969 offline 1.6-3.1 Hz breakthrough boundary](../figures_en/svg/svg_ch03_low_fps_cliff.svg)

*Figure 17-9 plots physical single-frame buffering latency on a linear millisecond axis. The orange line marks the `6.25 Hz` (`160 ms`) streaming edge and the red line marks the `320 ms` full-duplex response budget: live calls stay at `12.5 Hz` (or `6.25–7.5 Hz`), while offline archival and retrieval can safely deploy `1.6–3.1 Hz` under fixed-token cropping.*

An alternative way to shorten sequences is **Variable Frame Rate (VFR) merging** or **Acoustic BPE**: collapsing repeated silence or held vowels into run-length units (e.g., turning 8 frames `[a, a, a, a, b, c, c, d]` into 4 units) or iteratively merging frequent adjacent code pairs, with compression ratios $\rho_{\mathrm{VFR}} = T_{\mathrm{fixed}} / T_{\mathrm{VFR}}$ and $\rho_{\mathrm{BPE}} = L_{\mathrm{raw}} / L_{\mathrm{merged}}$. While highly effective for offline long-audio indexing, VFR introduces **variable closure jitter** into live streams: upon seeing the first `a` frame, the encoder cannot tell how many more `a` frames will follow and must stall until frame 5 (`b`) arrives before closing and emitting the run, injecting unbounded jitter straight into the real-time path.

<a name="sec-17-3-2"></a>

### 17.3.2 Four Generations of Neural Audio Codecs and Live Config Specimen Dissections

Rather than reciting a disconnected catalog of model names, we trace the 2021–2026 evolution along one unifying thread—**how codecs simultaneously solve low-bitrate fidelity, codebook entropy collapse, and semantic-acoustic entanglement**—and inspect two verified model JSON specimens archived in this repository (`#08` Kyutai Mimi and `#19` Qwen3-TTS-12Hz):

1. **Gen 1 Foundations · Causal RVQ and Collapse Defense (`SoundStream` `2107.03312` / `EnCodec` `2210.13438` → `DAC` `2306.06546`)**: `SoundStream` and `EnCodec` established streaming neural compression using causal SEANet convolutions, multi-stage RVQ, and quantizer dropout. **`DAC`** (Descript Audio Codec, see Figure 17-PF-97) then tackled EnCodec's dead-code collapse in high-dimensional codebooks by adding **low-dimensional factorized projection + $\ell_2$ normalization** and periodic **Snake activations**, pushing codebook utilization near `100%` for high-fidelity acoustic reconstruction.
2. **Gen 2 Explicit Semantic-Acoustic Disentanglement (`SpeechTokenizer` `2308.16692` → `Mimi` `2410.00037`)**: Pure acoustic RVQ reconstructs waveforms faithfully but tangles lexical content and speaker timbre across all layers, making language modeling difficult. **`SpeechTokenizer`** first distilled RVQ layer 1 against a self-supervised semantic teacher (HuBERT) so layer 1 encodes linguistic content while layers 2–8 absorb residual acoustics and timbre (see Figure 17-10, Tier-1 source `PF-98`). Kyutai's **`Mimi`** ([Moshi/Mimi paper figure](../figures/papers/tier2/PF-04.png)) made this causal via **Split-RVQ**—forking a WavLM-distilled semantic quantizer from acoustic RVQ branches before summing—paired with an 8-layer causal Transformer bottleneck to compress `24 kHz` speech to **`12.5 Hz / 1.1 kbps`** (8 codebooks), becoming the gold standard for native full-duplex dialogue.
3. **Gen 3 Low-Frame-Rate Dual-Stream Synergy and Compact Single Codebooks (`DualCodec` `2505.13000` / `FocalCodec` `2502.04465` / `X-Codec 2.0` `2601.20185` / `Qwen3-TTS-12Hz` `2601.15621`)**: At ultra-low frame rates, semantic distillation and acoustic fidelity collide. **`DualCodec`** ([DualCodec figure](../figures/papers/tier2/PF-99.png)) separates semantic and acoustic pathways explicitly at `12.5 Hz`. **`FocalCodec`** ([FocalCodec figure](../figures/papers/tier2/PF-132.png)) and its streaming sibling **`FocalCodec-Stream`** (`arXiv:2509.16195`) combine focal modulation with single-codebook Binary Spherical Quantization (BSQ) at `0.16–0.80 kbps` (alongside ultra-low-rate streaming codecs like **`ZipCodec`** `arXiv:2609.11642` at `6.25 Hz / 0.80 kbps` and disentangled single-stream **`Kanade`** `arXiv:2602.00594`). **`X-Codec 2.0`** and `WavTokenizer` (Ji et al., 2024) flatten multi-codebooks into a single large vocabulary (e.g., `25 Hz / 24 kHz` 65,536-level FSQ), while **`Qwen3-TTS-12Hz`** pairs 16 compact `12.5 Hz` codebooks with a 5-layer Code Predictor and single-step causal vocoder for sub-`100 ms` streaming launch.
4. **Gen 4 Unified Scaling Audio Tokenizers (`MOSS-Audio-Tokenizer` `2602.10934`)**: Aiming for unified audio foundation models, the **`MOSS-Audio-Tokenizer` family (v1 / v2 / Nano)** ([MOSS-Audio-Tokenizer figure](../figures/papers/tier2/PF-130.png)) adopts a pure-Transformer causal encoder-decoder with zero external SSL teacher dependency, demonstrating monotonic Scaling-Law gains across both semantic understanding and acoustic reconstruction from large cloud models down to edge `Nano` variants.

![Figure 17-PF-97: Original Descript Audio Codec (DAC, Kumar et al., 2023, arXiv:2306.06546, Fig. 1, CC BY 4.0) per-codebook entropy versus EnCodec codebook collapse](../figures/papers/tier1/PF-97.png)

*Figure 17-PF-97 is adapted from Kumar et al. (2023, `arXiv:2306.06546`, Fig. 1; license `CC BY 4.0`). Across RVQ codebook layers (maximum entropy `10.0 bits` for a 1024-entry codebook), `EnCodec` (green dotted curve) drops steadily from layer 6 down to `8.74 bits`, whereas `DAC` (orange and blue curves) holds `~9.95 bits` across every codebook via factorized low-dimensional projection and $\ell_2$ normalization, empirically eliminating deep dead-code collapse.*

![Figure 17-10: Original SpeechTokenizer (arXiv:2308.16692, CC BY-SA 4.0) unified semantic-acoustic hierarchical disentanglement architecture](../figures/papers/tier1/PF-98.png)

*Figure 17-10 reproduces the primary `SpeechTokenizer` (`PF-98`) architecture: RVQ-1 receives self-supervised semantic distillation to isolate linguistic content, while RVQ-2 through RVQ-8 capture residual speaker timbre and acoustic texture, launching the Gen-2 explicit disentanglement paradigm. Companion primary figures for the remaining generations are archived in-repo for direct inspection: [Moshi/Mimi figure](../figures/papers/tier2/PF-04.png), [DualCodec figure](../figures/papers/tier2/PF-99.png), [FocalCodec figure](../figures/papers/tier2/PF-132.png), and [MOSS-Audio-Tokenizer figure](../figures/papers/tier2/PF-130.png).*

To move past paper slogans and read real checkpoints fluently, let us verify two archived JSON config specimens line by line. First is **Specimen `#08`: [`08_kyutai_mimi_config.json`](../assets/configs/specimens/08_kyutai_mimi_config.json)** (key fields excerpted; see source file for all 49 lines):

```json
{
  "architectures": ["MimiModel"],
  "sampling_rate": 24000,
  "frame_rate": 12.5,
  "upsampling_ratios": [8, 6, 5, 4],
  "use_causal_conv": true,
  "num_hidden_layers": 8,
  "hidden_size": 512,
  "sliding_window": 250,
  "codebook_size": 2048,
  "codebook_dim": 256,
  "num_semantic_quantizers": 1
}
```

Verify the clock and bitrate in 10 seconds. Multiplying `upsampling_ratios = [8, 6, 5, 4]` gives $8 \times 6 \times 5 \times 4 = \mathbf{960}$, reducing `sampling_rate = 24000 Hz` to `25 Hz`; a final `2×` causal stride (total factor `1,920`) lands cleanly at $24{,}000 / 1{,}920 = \mathbf{12.5\ \mathrm{Hz}}$, matching `"frame_rate": 12.5`. With `codebook_size: 2048`, each codebook carries $\log_2 2048 = 11\ \mathrm{bit}$ per frame, yielding an 8-codebook bitrate of $12.5 \times 8 \times 11 = \mathbf{1{,}100\ \mathrm{bps}}$ (`1.1 kbps`), with `num_semantic_quantizers: 1` locking layer 1 to semantic distillation.

Pay close attention to the clock domain of `use_causal_conv: true` and `sliding_window: 250`. The 8-layer, 512-dim causal Transformer runs on the **`25 Hz`** side immediately after the `960×` SEANet stem and *before* the final `2×` downsampling to `12.5 Hz`. Hence its 250-frame sliding window covers exactly **`250 / 25 = 10.0 s`** of local history (matching the `HB-01` source dissection; dividing mistakenly by `12.5 Hz` would overestimate it as `20.0 s`).

![Figure 17-11: Gradient conflict in sequential RVQ versus Mimi parallel Split-RVQ semantic-acoustic disentanglement](../figures_en/fig99_concept_split_rvq_mimi.png)

*Figure 17-11 compares sequential RVQ against Mimi's parallel Split-RVQ topology: the top strip illustrates how distilling semantics into a serial first stage creates large residuals and gradient contention, while the bottom path forks semantic and acoustic branches in parallel before summing for streaming 24 kHz synthesis.*

Next is **Specimen `#19`: [`19_qwen3_tts_12hz_1_7b_config.json`](../assets/configs/specimens/19_qwen3_tts_12hz_1_7b_config.json)** paired with **[`19_qwen3_tts_12hz_tokenizer_config.json`](../assets/configs/specimens/19_qwen3_tts_12hz_tokenizer_config.json)** (key fields excerpted):

```json
// 19_qwen3_tts_12hz_1_7b_config.json (key fields excerpt)
{
  "architectures": ["Qwen3TTSForConditionalGeneration"],
  "tokenizer_type": "qwen3_tts_tokenizer_12hz",
  "speaker_encoder_config": { "enc_dim": 2048, "sample_rate": 24000 },
  "talker_config": {
    "model_type": "qwen3_tts_talker",
    "num_hidden_layers": 28,
    "hidden_size": 2048,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "num_code_groups": 16,
    "vocab_size": 3072,
    "text_vocab_size": 151936,
    "position_id_per_seconds": 13,
    "rope_scaling": { "interleaved": true, "mrope_section": [24, 20, 20] },
    "code_predictor_config": {
      "model_type": "qwen3_tts_talker_code_predictor",
      "num_hidden_layers": 5,
      "hidden_size": 1024,
      "num_code_groups": 16,
      "vocab_size": 2048
    }
  }
}
```

Inspecting both `#19` files exposes production dual-brain engineering in plain view. First, the `qwen3_tts_talker` temporal backbone is a 28-layer, width-`2048`, GQA `16:8` (`head_dim = 128`) Qwen3 model inheriting interleaved 3D MRoPE (`interleaved: true, mrope_section: [24, 20, 20]`). Second, rather than flattening all `num_code_groups = 16` layers through the heavy 28-layer trunk, it offloads the remaining 15 acoustic layers to a slim 5-layer, width-`1024`, `2048`-vocab `code_predictor`, holding per-step compute to milliseconds.

Checking `19_qwen3_tts_12hz_tokenizer_config.json` confirms the exact cross-brain control tokens: the text side inherits `Qwen2Tokenizer` (`151,936` base vocabulary) and reserves explicit control IDs—`<|audio_start|>` (`151669`), `<|audio_end|>` (`151670`), `<tts_pad>` (`151671`), `<tts_text_bos>` (`151672`), `<tts_text_eod>` (`151673`), and `<|audio_pad|>` (`151675`)—matching `tts_pad_token_id: 151671`, `tts_bos_token_id: 151672`, and `tts_eos_token_id: 151673` in the main model config bit for bit.

![Figure 17-12: Frontier low-frame-rate neural audio codecs (Mimi / FocalCodec / MOSS-Audio-Tokenizer) causal architecture and quantization topology comparison](../figures_en/svg/svg_arch_ch03_mimi_moss_focalcodec.svg)

*Figure 17-12 places Mimi Split-RVQ, FocalCodec single-codebook modulation, and MOSS-Audio-Tokenizer pure-Transformer scaling side by side, highlighting data flow and causal boundaries.*

| Generation and Representative Codec | Sample Rate / Frame Rate | Quantizer and Codebook Structure | Typical Bitrate | Semantic-Acoustic Disentanglement | Engineering Role and Limits |
|---|---|---|---|---|---|
| **Gen 1 · `EnCodec` / `DAC`** | `24 / 44.1 kHz`<br>`75 / 86 Hz` | Multi-stage RVQ (`DAC` adds $\ell_2$ norm + Snake) | `1.5–8.0 kbps` | No explicit semantic distillation | High-fidelity general audio baselines; high frame rate and mixed semantics hinder direct LM writing |
| **Gen 2 · `SpeechTokenizer`** | `16 kHz / 50 Hz` | 8-stage RVQ (`1024`/stage) | `4.0 kbps` | RVQ-1 distilled against HuBERT | First open unified semantic-acoustic hierarchy; `50 Hz` sequences remain long for streaming LMs |
| **Gen 2 · `Mimi`** (Specimen `#08`) | `24 kHz / 12.5 Hz` | Split-RVQ (`1` semantic + `7` acoustic, `2048`/stage) | `1.1 kbps` | Layer-1 WavLM distillation + causal Transformer | Native full-duplex `80 ms` lock-step gold standard; 8 streams require a Depth subnet at high concurrency |
| **Gen 3 · `DualCodec` / `FocalCodec`** | `16–24 kHz`<br>`12.5–50 Hz` | Dual-stream RVQ / single BSQ (`8192–65536`) | `0.16–0.80 kbps` | Parallel dual paths or focal semantic compression | Ultra-low-bitrate and single-stream leaders; complex music and micro-timbre degrade below `0.5 kbps` |
| **Gen 3 · `X-Codec 2.0` / `Qwen3-TTS-12Hz`** | `24 kHz`<br>`25 / 12.5 Hz` | 65,536 single FSQ / 16 compact code groups | `0.8–2.2 kbps` | FSQ semantic fusion / 1 semantic + 15 acoustic MTP | Balances zero collapse with sub-`100 ms` streaming output; `Qwen3-TTS-12Hz` relies on its 5L Code Predictor |
| **Gen 4 · `MOSS-Audio-Tokenizer`** | `24 kHz`<br>Multi-rate | Pure-Transformer causal quantization (v1/v2/Nano) | Scalable tiers | Zero external SSL teacher; end-to-end scaling | Unified audio foundation tokenizer family; large cloud tiers carry higher encoder compute than lightweight CNNs |

![Figure 17-13: Mimi three-bitrate comparison (6/8/16 codebooks) versus matched-rate Qwen-TTS-12Hz across PESQ-WB, UTMOS, token rate, and STOI](../figures_en/fig16_ch03_mimi_three_bitrates.png)

*Figure 17-13 compares three `Mimi` codebook depths (`6/8/16-cb` at `0.83 / 1.10 / 2.20 kbps` and `75 / 100 / 200 tok/s`) with matched-rate `Qwen-TTS-12Hz` (`16-cb / 2.20 kbps`). Deeper Mimi codebooks lift PESQ-WB from `1.99` to `2.88` and STOI from `0.89` to `0.94`, while `Qwen-TTS-12Hz` reaches `3.21` PESQ-WB (`+0.33` in the same-table `200 tok/s` comparison) and `0.96` STOI; UTMOS serves as a perceptual proxy, and the first three tiers come from separate published evaluations.*

<a name="sec-17-3-3"></a>

### 17.3.3 High Reconstruction PESQ Does Not Guarantee Language-Model Writability

One recurring engineering surprise deserves emphasis: a newly trained codec can beat an older baseline on every objective reconstruction metric (PESQ, STOI, Mel distance), yet once plugged into an autoregressive Talker, the generated speech stutters, drops words, and buzzes. The root cause is a mismatch between **reconstruction fidelity** and **language-model writability**.

A discrete token sequence is writable by an autoregressive LM when it satisfies three statistical properties. First, conditional entropy stays bounded with strong Markov autocorrelation across adjacent frames, letting the backbone forecast the next step from context. Second, semantics stay separated from low-level acoustic jitter so minor breath or phase shifts do not scramble token IDs, and long-tail rare codes stay minimal to prevent undertrained sampling jumps. By contrast, optimizing purely for maximum reconstruction PESQ pushes codes toward white-noise-like maximum entropy—packed with information per frame, yet nearly unpredictable step by step. Always validate candidate output codecs with a lightweight Talker continuation probe, measuring conditional perplexity, Mandarin four-tone $f_0$ retention, and synthesized dWER rather than trusting reconstruction scores alone.

![Figure 17-14: Bitrate versus PESQ-WB Pareto frontier across neural audio codecs on LibriSpeech test-clean](../figures_en/fig17_ch03_codec_bitrate_pesq_pareto.png)

*Figure 17-14 plots bitrate against PESQ-WB across 18 neural codec configurations on LibriSpeech test-clean, separating causal streaming, non-streaming, and heterogeneous-codebook designs while marking the four-point Pareto frontier; production selection should pair this reconstruction curve with downstream LM writability checks.*

Once discrete tokens deliver the acoustic blueprint to the final mile, every remaining latency and fidelity constraint lands on the **vocoder and streaming reconstruction chain**: what happens when phase is missing, why transposed convolutions emit an electronic buzz, and how streaming chunks stay click-free inside a `150 ms` TTFA budget?

---

<a name="sec-17-4"></a>

## 17.4 Vocoder Phase Recovery (`G25`), Checkerboard Artifacts, Zero-Click Stitching, and TTFA Budgeting

<a name="sec-17-4-1"></a>

### 17.4.1 Why Missing Phase Creates Metallic Noise: Griffin-Lim Alternating Projections and `G25`

Many acoustic models and flow-matching decoders predict Mel magnitude spectrograms first, discarding complex phase angles entirely. Beginners naturally ask: since human hearing focuses heavily on spectral energy, why not pair an exact magnitude spectrogram with random phase and run an inverse STFT?

Audition all 7 shared-gain real recordings in **`rb_m1_01..07`** (`assets/audio/real_bench/part2/`, mono `24–32 kbps Opus`, locked to shared export gain **`0.633105`**) to hear the answer unmistakably:

| Clip ID and Path | Duration / Shared Gain | Controlled Physical Variable and Listening Focus (`MANIFEST_REAL.json` Verified) |
|---|---|---|
| [`rb_m1_01_ref_wideband_32k.ogg`](../assets/audio/real_bench/part2/rb_m1_01_ref_wideband_32k.ogg) | `3.81 s` / `0.633105` | **Wideband transparent reference (`32 kbps`)**: `16 kHz` human female Mandarin anchor for the six controlled comparisons below |
| [`rb_m1_02_mid_bitrate_12k_bottleneck.ogg`](../assets/audio/real_bench/part2/rb_m1_02_mid_bitrate_12k_bottleneck.ogg) | `3.81 s` / `0.633105` | **Mid-bitrate bottleneck (`12 kbps` Opus)**: Mild softening of high fricatives while intelligibility and naturalness hold steady |
| [`rb_m1_03_ultralow_bitrate_6k_bottleneck.ogg`](../assets/audio/real_bench/part2/rb_m1_03_ultralow_bitrate_6k_bottleneck.ogg) | `3.81 s` / `0.633105` | **Ultra-low bitrate (`6 kbps` Opus)**: Bandwidth narrowing and classic low-rate robotic timbre emerge clearly |
| [`rb_m1_04_framerate_50hz_20ms.ogg`](../assets/audio/real_bench/part2/rb_m1_04_framerate_50hz_20ms.ogg) | `3.81 s` / `0.633105` | **Frame-rate check (`50 Hz / 20 ms` hop)**: Fine temporal envelope resolution keeps plosive attacks and rhythm crisp |
| [`rb_m1_05_framerate_12p5hz_80ms.ogg`](../assets/audio/real_bench/part2/rb_m1_05_framerate_12p5hz_80ms.ogg) | `3.81 s` / `0.633105` | **Ultra-low frame rate (`12.5 Hz / 80 ms` hop)**: Consonants smear noticeably in time, illustrating why low-rate codecs need strong decoders |
| [`rb_m1_06_vocoder_griffinlim_15iter.ogg`](../assets/audio/real_bench/part2/rb_m1_06_vocoder_griffinlim_15iter.ogg) | `3.81 s` / `0.633105` | **Phase recovery (Griffin-Lim, 15 iterations)**: Iterative recovery from exact STFT magnitude yields typical hollow, underwater reverberation |
| [`rb_m1_07_vocoder_random_phase_collapse.ogg`](../assets/audio/real_bench/part2/rb_m1_07_vocoder_random_phase_collapse.ogg) | `3.81 s` / `0.633105` | **Phase-collapse counterexample (exact magnitude + random phase)**: Zero magnitude error yet erupts into harsh metallic noise, refuting the "phase does not matter" myth |

Why does an exact magnitude paired with random phase turn into hoarse metallic noise? Adjacent STFT frames overlap by `75%` in time. Arbitrary random phases violate the geometric consistency constraint that overlapping frames must originate from one continuous 1D waveform. During inverse STFT overlap-add, neighboring frames interfere destructively across glottal pulse peaks, shattering crisp harmonic trains into grainy static.

Before neural vocoders took over, the classic parameter-free remedy was the **Griffin-Lim Algorithm (GLA)**, which alternates projections of a complex spectrogram $\mathbf{Z}^{(k)}$ between two sets: the **fixed-magnitude manifold** $P_{\mathcal{A}}$ (clamping amplitudes back to target $\mathbf{A}$ while keeping current phase angles) and the **consistent-STFT subspace** $P_{\mathcal{C}}$ (synthesizing a valid 1D waveform via inverse STFT, then re-analyzing to enforce overlap coherence):

$$
P_{\mathcal{A}}(\mathbf{Z}) = \mathbf{A} \odot \frac{\mathbf{Z}}{|\mathbf{Z}| + \varepsilon}, \qquad
P_{\mathcal{C}}(\mathbf{Z}) = \mathrm{STFT}\!\left(\mathrm{iSTFT}(\mathbf{Z})\right), \qquad
\mathbf{Z}^{(k+1)} = P_{\mathcal{C}}\!\left(P_{\mathcal{A}}(\mathbf{Z}^{(k)})\right) \tag{17-11}
$$

Here, $\mathbf{A}$ denotes the target non-negative magnitude spectrogram, $\odot$ is element-wise multiplication, $\varepsilon = 10^{-12}$ prevents division by zero (mapping zero-amplitude bins to zero phase $A + 0\mathrm{j}$), and $\mathrm{iSTFT}$ is the exact Moore-Penrose pseudoinverse frame synthesis operator. Consistency is tracked by relative Frobenius spectral convergence $\mathrm{SC} = \|\,|\mathbf{Z}| - \mathbf{A}\,\|_F / \|\mathbf{A}\|_F$. Adding Nesterov momentum $\alpha_{\mathrm{mom}} \in (0, 1)$ yields **Fast Griffin-Lim (FGLA)**: $\tilde{\mathbf{Z}}^{(k+1)} = \mathbf{Y}^{(k+1)} + \alpha_{\mathrm{mom}}(\mathbf{Y}^{(k+1)} - \mathbf{Y}^{(k)})$.

**20-second `3-4-5` Pythagorean complex projection check (matched to [`codes/kernels/g25_griffin_lim_phase.py`](../codes/kernels/g25_griffin_lim_phase.py)):** Suppose a time-frequency bin has target magnitude $A = 5$, and after one overlap-consistency projection sits at $Z_{\mathrm{in}} = 1.5 + 2.0\mathrm{j}$. Its current modulus is $|Z_{\mathrm{in}}| = \sqrt{1.5^2 + 2.0^2} = \sqrt{6.25} = \mathbf{2.5}$. Dividing out the modulus preserves the unit phase direction $(1.5 + 2.0\mathrm{j}) / 2.5 = \mathbf{0.6 + 0.8\mathrm{j}}$; multiplying by $A = 5$ returns $Z_{\mathrm{out}} = \mathbf{3.0 + 4.0\mathrm{j}}$, restoring exact magnitude $\sqrt{3^2 + 4^2} = \mathbf{5.0}$.

Running `G25` on a **`16 kHz`, `440 Hz + 880 Hz` dual-tone signal** (`512` samples = `32 ms`, `n_fft = 128, hop = 32`) for 30 iterations verifies both algorithms cleanly: classic GLA decreases spectral convergence monotonically from **`0.562138`** down to **`0.130207`** (`monotone_non_increasing = True`, maximum single-step delta `-0.002110`). Enabling `momentum = 0.99` in FGLA cuts the 30-step final error by more than half to **`0.056820`**. Still, Griffin-Lim faces two structural limits: first, it recovers only *self-consistent* relative phase rather than human glottal minimum-phase priors, leaving the underwater hollowness heard in `rb_m1_06`; second, 30–60 bidirectional overlap passes are inherently non-causal, ruling out low-latency streaming and motivating modern **neural vocoders**.

<details><summary>[Math Deep Dive] Monotone Non-Increasing Spectral Error in Classic GLA and FGLA Momentum Bounds</summary>

Let $\mathcal{C} = \operatorname{Im}(\mathrm{STFT})$ denote the consistent-STFT subspace and $\mathcal{A} = \{\mathbf{Z}: |\mathbf{Z}| = \mathbf{A}\}$ the fixed-magnitude manifold. Because the exact Moore-Penrose inverse $\mathrm{iSTFT} = (\mathbf{S}^*\mathbf{S})^{-1}\mathbf{S}^*$ makes $P_{\mathcal{C}} = \mathbf{S}\mathbf{S}^+$ an orthogonal projection, every $\mathbf{Z}$ satisfies $\|\mathbf{Z} - P_{\mathcal{C}}(\mathbf{Z})\|_F \le \|\mathbf{Z} - \mathbf{C}\|_F$ for all $\mathbf{C} \in \mathcal{C}$.

Likewise, $P_{\mathcal{A}}$ is the nearest-point Euclidean projection onto the non-convex manifold $\mathcal{A}$, so $\|\mathbf{Z} - P_{\mathcal{A}}(\mathbf{Z})\|_F \le \|\mathbf{Z} - \mathbf{X}\|_F$ for all $\mathbf{X} \in \mathcal{A}$. Chaining both inequalities proves monotone decrease at every iteration:

$$
\left\|\mathbf{Z}^{(k+1)} - P_{\mathcal{A}}(\mathbf{Z}^{(k+1)})\right\|_F \le \left\|\mathbf{Z}^{(k+1)} - P_{\mathcal{A}}(\mathbf{Z}^{(k)})\right\|_F = \left\|P_{\mathcal{C}}(P_{\mathcal{A}}(\mathbf{Z}^{(k)})) - P_{\mathcal{A}}(\mathbf{Z}^{(k)})\right\|_F \le \left\|\mathbf{Z}^{(k)} - P_{\mathcal{A}}(\mathbf{Z}^{(k)})\right\|_F
$$

Here, $\mathbf{Z}^{(k)}$ denotes the step-$k$ consistent complex spectrum, $P_{\mathcal{A}}$ projects onto target magnitude manifold $\mathcal{A}$, and $P_{\mathcal{C}}$ projects orthogonally back onto subspace $\mathcal{C}$. Because FGLA adds a non-monotone extrapolation term $\alpha_{\mathrm{mom}} \in (0, 1)$ that can overshoot locally, production implementations typically choose $\alpha_{\mathrm{mom}} \in [0.8, 0.99]$ and finish with one unaccelerated projection step.

</details>

<a name="sec-17-4-2"></a>

### 17.4.2 Vocoder Checkerboard Artifacts, Causal Streaming Trade-Offs, and Zero-Click Ring Buffers

Upsampling low-rate acoustic features (`12.5 Hz` or `50 Hz`) back to `24 kHz` waveforms splits neural vocoders into two main families: **time-domain transposed convolution upsamplers** (`HiFi-GAN`, `arXiv:2010.05646`; `BigVGAN`, `arXiv:2206.04658`; `Code2Wav`) and **frequency-domain complex spectrum prediction + iSTFT** (`Vocos`, `arXiv:2306.00814`; `HiFTNet`).

Time-domain transposed convolution harbors a classic geometric bug that injects high-frequency electronic buzz: **checkerboard artifacts**. Picture a 1D transposed convolution of kernel width $K$ and stride $S$ as stamping a rubber block of width $K$ every $S$ positions along the timeline. Only when stride $S$ divides kernel width $K$ evenly ($S \mid K$) does every interior output sample receive the exact same overlap count; otherwise, overlap alternates high-low in a sawtooth pattern, injecting audible buzz at frequency $f_s / S$ and its harmonics:

$$
m[n] = \sum_{t=0}^{N_{\mathrm{in}}-1} \mathbb{I}\!\left(tS \le n < tS + K\right), \qquad
K = qS + r\ (0 \le r < S) \implies \text{uniform overlap} \iff S \mid K \tag{17-12}
$$

Here, $m[n]$ denotes the kernel overlap multiplicity at output sample $n$, $N_{\mathrm{in}}$ is the input frame count, and $q, r$ are the quotient and remainder of $K$ divided by $S$. **10-second integer check:** Set stride $S = 2$ and inspect interior samples `n = 4, 5, 6, 7, 8`. With $K = 5$ (remainder `1`), overlap counts oscillate **`3, 2, 3, 2, 3`** in a sawtooth. Changing to $K = 4$ ($2 \mid 4$) flattens overlap uniformly to **`2, 2, 2, 2, 2`**, eliminating checkerboard buzz completely. `BigVGAN` further pairs anti-aliased upsampling with monotone periodic **Snake activations** $f_\alpha(x) = x + \frac{1}{\alpha}\sin^2(\alpha x)$ (derivative $1 + \sin(2\alpha x) \ge 0$) to model vocal harmonics, whereas `Vocos` predicts log-magnitude and unit-circle phase coordinates $(\cos\hat{\phi}, \sin\hat{\phi})$ through a ConvNeXt trunk and reconstructs waveforms in one fixed iSTFT pass—sidestepping transposed convolutions altogether.

![Figure 17-15: Transposed convolution stamp overlap checkerboard artifacts (K=5, S=2 sawtooth vs. K=4, S=2 uniform) contrasted with Vocos frequency-domain iSTFT](../figures_en/svg/svg_ch03_checkerboard_istft.svg)

*Figure 17-15 compares uneven overlap counts from non-divisible transposed convolution strides against the Vocos frequency-domain complex-spectrum iSTFT pathway.*

Streaming playback introduces a second architectural split. When upstream modules emit only semantic tokens, a **two-stage sliding DiT / flow-matching detokenizer** must buffer the current chunk plus future lookahead frames before running multi-step ODE sampling to carve a Mel spectrogram. By contrast, single-step causal decoders such as **`Code2Wav` (`Qwen3-TTS-12Hz`)** front-load fine acoustics into 16 codebooks and upsample the very first frame directly to `24 kHz` PCM at total factor $U = (8 \times 5 \times 4 \times 3) \times (2 \times 2) = 1{,}920$ with zero lookahead (Figure 17-16).

![Figure 17-16: Two-stage sliding DiT flow-matching detokenizer versus zero-lookahead single-step causal Code2Wav](../figures_en/fig100_concept_code2wav_vs_dit.png)

*Figure 17-16 highlights the primary latency watershed at the vocoder edge: two-stage sliding DiT waits on lookahead chunks and multi-step ODE passes, whereas causal Code2Wav emits audio immediately.*

Finally comes the defect users hear fastest in production: **zero-click chunk stitching**. Slicing a vocoder into independent zero-padded chunks and concatenating the outputs creates vertical amplitude and slope cliffs at every seam, injecting a metronomic `"tick, tick"` click every few dozen milliseconds (`toy02_rvq_metal.py --verify` confirms that `160 ms` hard cuts produce **`5.72×`** larger boundary jumps than windowed stitching). Depending on whether the vocoder weights are strictly causal, production serving uses one of two standard fixes:

1. **Strictly Causal Conv1D + Per-Layer Ring-Buffer State (Zero-Overhead Optimal Path):** A strictly causal layer $l$ with kernel width $K_l$ and dilation $d_l$ looks only into the past. Between streaming chunks, persisting just the trailing $C_l = (K_l - 1)d_l$ input frames in a ring buffer lets the next chunk resume seamlessly. For $K = 3, d = 2$, computing frame $t$ reads `t-4, t-2, t`, requiring only **`4` cached frames**, $O(1)$ memory, **`0%` redundant compute**, and bit-exact equivalence to offline causal inference:

$$
\mathbf{y}_t^{(l)} = \mathbf{b}_l + \sum_{k=0}^{K_l - 1} \mathbf{W}_{l, k}\,\mathbf{x}_{t - (K_l - 1 - k)d_l}^{(l)}, \qquad
C_l = (K_l - 1)d_l \tag{17-13}
$$

Here, $\mathbf{x}_t^{(l)}$ and $\mathbf{y}_t^{(l)}$ denote layer-$l$ input and output features at frame $t$, $\mathbf{W}_{l,k}$ and $\mathbf{b}_l$ are the kernel weights and bias, and $C_l$ is the ring-buffer length persisted across chunks. Frequency-domain iSTFT vocoders (like streaming `Vocos`) additionally keep an overlap-add time-domain tail buffer of length $L_{\mathrm{tail}} = N_{\mathrm{fft}} - H$ (e.g., `1024 - 256 = 768` samples).

2. **Non-Causal Weight Reuse + Complementary Hann Overlap-Add (OLA):** When a deployment must reuse existing non-causal vocoder weights, each chunk computes an extra overlap region $L_{\mathrm{ovl}}$ and crossfades with complementary half-Hann windows summing identically to `1`. However, overlap fraction $\rho = L_{\mathrm{ovl}} / L_{\mathrm{chunk}}$ levies a direct redundant compute tax $\Omega(\rho) = \rho / (1 - \rho)$:

$$
w_{\mathrm{in}}[n] = \frac{1}{2}\!\left(1 - \cos\frac{\pi (n + 0.5)}{L_{\mathrm{ovl}}}\right), \quad
w_{\mathrm{out}}[n] = 1 - w_{\mathrm{in}}[n], \quad
y_{\mathrm{seam}}[n] = w_{\mathrm{out}}[n]y_{\mathrm{prev}}[n] + w_{\mathrm{in}}[n]y_{\mathrm{next}}[n], \quad
\Omega(\rho) = \frac{\rho}{1 - \rho} \tag{17-14}
$$

Here, $w_{\mathrm{in}}$ and $w_{\mathrm{out}}$ denote complementary fade-in and fade-out windows, $y_{\mathrm{prev}}$ and $y_{\mathrm{next}}$ are the trailing and leading chunk waveforms, and $\Omega(\rho)$ is the redundant compute multiplier. Mentally check $\rho = 50\%$ (`50 ms` overlap on a `100 ms` chunk): each step advances only `50 ms`, doubling GPU vocoder compute (`+100%`), and if two chunks happen to arrive out of phase at the seam, linear crossfading still creates a momentary loudness dip. For high-concurrency serving, **train natively causal vocoders with ring buffers; reserve short-window OLA for prototypes or legacy non-causal weights**.

![Figure 17-17: Streaming vocoder hard-cut clicks, complementary Hann OLA, zero-overhead causal ring buffering, and OLA compute overhead curve](../figures_en/fig18_ch03_vocoder_streaming_ola.png)

*Figure 17-17 (left) contrasts hard-cut seam cliffs (red), `4 ms` complementary Hann OLA (blue), and zero-error causal ring buffering (teal); the right panel charts how `50%` overlap pushes redundant compute to `100%`. Audition the repo's Group B pair (shared gain `0.944`, lower volume first): hard-cut clicks [`ch03_chunk_hard_click.wav`](../codes/chapters/ch03/audio/ch03_chunk_hard_click.wav) versus smooth OLA [`ch03_chunk_ola_smooth.wav`](../codes/chapters/ch03/audio/ch03_chunk_ola_smooth.wav).*

<a name="sec-17-4-3"></a>

### 17.4.3 Four-Stage TTFA Budget Equation and Six-Dimension Streaming TTS Selection Rubric

Combining text launch, hygiene queuing, acoustic generation, and causal vocoding produces the core accounting equation for streaming speech output—the **four-stage TTFA budget**:

$$
T_{\mathrm{TTFA}} = \underbrace{\frac{R_{\min}}{r_{\mathrm{think}}}}_{T_{\mathrm{think}}} + \underbrace{\left(t_{\mathrm{hyg}} + t_{\mathrm{ipc}}\right)}_{T_{\mathrm{hyg}}} + \underbrace{\left(\frac{W_{\mathrm{first}}}{f_r}\cdot\mathrm{RTF}_{\mathrm{ac}} + \Delta_{\mathrm{look}}\right)}_{T_{\mathrm{ac}}} + \underbrace{t_{\mathrm{voc}}}_{T_{\mathrm{voc}}} \tag{17-15}
$$

Here, the four stages account for minimum text buffering $T_{\mathrm{think}}$, hygiene and cross-brain IPC $T_{\mathrm{hyg}}$, first-chunk acoustic synthesis plus lookahead $T_{\mathrm{ac}}$, and first-frame causal vocoding $T_{\mathrm{voc}}$. Specifically, $R_{\min}$ is the minimum text token count before launch, $r_{\mathrm{think}}$ is Thinker token rate, $t_{\mathrm{hyg}}$ and $t_{\mathrm{ipc}}$ are normalization and queue latencies, $W_{\mathrm{first}}$ is the first acoustic chunk length, $\mathrm{RTF}_{\mathrm{ac}}$ is acoustic decoding real-time factor, $\Delta_{\mathrm{look}} = 1000\cdot(B_{\mathrm{la}} + \Delta_{\mathrm{ac}})/f_r$ captures algorithmic lookahead and semantic-acoustic delay offset, and $t_{\mathrm{voc}}$ is single-frame vocoder compute.

**15-second integer check:** Suppose the Thinker runs at $r_{\mathrm{think}} = 40\ \mathrm{tok/s}$ with word-level launch at $R_{\min} = 4$ tokens (`100 ms`), hygiene plus IPC takes `10 ms`, a zero-lookahead causal Talker ($\Delta_{\mathrm{look}} = 0$) spends `30 ms` on its first acoustic chunk, and causal `Code2Wav` spends `10 ms` emitting the first `24 kHz` PCM frame. Summing all four terms yields exactly **`150 ms`**. Change the first stage to wait for a `20`-token sentence period, and $T_{\mathrm{think}}$ alone balloons to `500 ms`—making even a `1 ms` vocoder irrelevant.

![Figure 17-18: Four-stage TTFA latency budget waterfall paired with vocoder phase and checkerboard artifact mitigation](../figures_en/svg/svg_v3_v3_02_ttfa_4stage_vocoder.svg)

*Figure 17-18 (Panel A, top) illustrates a single-concurrency audio-only reference TTFA waterfall totaling `234 ms < 300 ms`: `72 ms` Thinker first semantic chunk, `88 ms` Talker first acoustic frame, `57 ms` causal vocoder block, and `17 ms` Hann OLA crossfade. It complements the `150 ms` Eq. `(17-15)` word-launch check above: the gap reflects chunk/lookahead sizing and stitching mode—native causal ring-buffer vocoders add zero OLA delay, while Hann OLA overhead enters only for non-causal block reuse or client-side fade tails. Panels B1 and B2 below contrast Griffin-Lim metallic hollowness against checkerboard-free causal neural vocoding.*

Placing four openly documented flagship systems into one first-packet breakdown table (see also Figure 17-19) makes architectural latency costs unmistakable:

| Flagship System (Frame Rate and Accounting) | Chunk Wait / LM TTFP | Lookahead Wait | Delay Offset | Vocoder Compute | Total First-Packet Latency |
|---|---:|---:|---:|---:|---:|
| **`Qwen3-TTS-12Hz`** (`12.5 Hz`, 0.6B causal decode) | `93 ms` (TTFP) | `0 ms` (causal) | `0 ms` | `4 ms` | **`97 ms`** (1.7B: `101 ms`) |
| **`CosyVoice 2`** (`25.0 Hz`, Chunk OT-CFM) | `40 ms` (1 frame) | `80 ms` (2-tok) | `0 ms` | `30 ms` | **`150 ms`** |
| **`Mimi + Moshi`** (`12.5 Hz`, encoder duplex accounting) | `80 ms` (capture) | `0 ms` (causal) | `80 ms` ($\Delta_{\mathrm{ac}}=1$) | `40 ms` | **`200 ms`** (`160 ms` floor) |
| **`Qwen2.5-Omni`** (`50.0 Hz`, sliding DiT) | `480 ms` (24 frames) | `480 ms` (24 frames) | `0 ms` | `80 ms` | **`1,040 ms`** (`>10×` causal) |

![Figure 17-19: First-packet latency breakdown comparing causal direct vocoding against sliding DiT alongside NFE and CFG compute scaling](../figures_en/fig19_ch03_causal_vs_dit_latency.png)

*Figure 17-19 contrasts zero-lookahead causal vocoding with multi-step sliding DiT latency structures, explaining why full-duplex applications prioritize eliminating chunk lookahead and iterative ODE loops.*

Following our four-layer half-life isolation policy, this core chapter omits volatile cloud TTS pricing sheets and quarterly leaderboards, distilling instead a durable **six-dimension streaming speech output rubric** (for live pricing, rates, and license snapshots, consult the Layer-4 dashboard [`ecosystem.html`](../site_en/ecosystem.html#tab-sota) and [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json)):

1. **TTFA Latency Floor**: Audit lookahead $\Delta_{\mathrm{look}}$ and launch threshold $R_{\min}$ via Eq. `(17-15)`, locking real-time full-duplex targets to `<= 150–200 ms`.
2. **Incremental Read-Write Pacing**: Verify word/token-level streaming input rather than full-sentence buffering, and confirm underrun headroom using Eq. `(17-1)`.
3. **Word-Level Timestamps and Backpressure Write-Back**: Confirm native emission of per-word/character millisecond offsets so interruptions can roll back history via exact `played_ms`.
4. **Mandarin Tones, Polyphones, and Fricative Fidelity**: Audit four-tone $f_0$ contours and `4–8 kHz` fricatives on `rb_m2` and dense sibilant probes, confirming `g2pW` candidate masking or inline Pinyin overrides.
5. **Hardware Tier and Zero-Click Causal Stitching**: Separate CPU-edge tiers from single-GPU concurrent tiers, ensuring streaming synthesis relies on causal ring buffers rather than high-overlap OLA compute waste.
6. **Four-Layer Licensing and Compliance**: Audit code, pretrained weights, voice-cloning consent rules, and training-data dependencies together (detailed in [`HB-06 §3`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3)).

> **Failure Boundary**: Even when a one-way streaming output interface pushes TTFA below `100 ms`, it solves only how fast the AI starts talking on its own. The moment the user unplugs headphones to use a speakerphone, murmurs `"mm-hmm"` mid-sentence, or barges in abruptly, one-way streaming slams into acoustic self-interruption, wireless packet blackouts, and turn-ownership collisions—the exact battlefield dissected millisecond by millisecond in [Chapter 18](18_full-duplex-16step-webrtc-svad.md).

---

<a name="sec-17-5"></a>

## 17.5 Chapter Self-Check and Core Exercises

> **Standalone Solution Isolation**: Only Layer-1 problem statements and kernel verification entry points appear below. Complete derivations, reference implementations, and non-circular numeric assertions live in the companion workbook (`exercises_en/17_pluggable-speech-output-codecs.md`, published in the Vol.7 standalone workbook; kernels can also be verified via `.venv/bin/python scripts/omni_lab.py`).

<div id="q-e17-01"></div>

1. **`E17-01` (Thinker-Talker Decoupling and Interleaved Throughput Bound)**: Using `§17.1.1` and Eq. `(17-1)`, explain why backpropagating multi-codebook acoustic gradients directly into a language backbone induces the `VoiceBench` Speech Tax. For a streaming output interface running `R:W = 5:15` interleaving into a `25 Hz` acoustic stream, compute the minimum steady-state Thinker rate $r_{\mathrm{think}}$ required to avoid underruns, and describe the audible symptom when congestion drops below that bound.

<div id="q-e17-02"></div>

2. **`E17-02` (Dual-Stream Hygiene Masking and `g2pW` Candidate Masks)**: Suppose raw probabilities at one decoding step allocate `50%` total mass to forbidden formatting tokens `**`, `#`, and `` ` ``, `30%` to `"plan"`, and `20%` to `"route"`. Using Eq. `(17-2)`, compute the renormalized distribution after masking and verify ratio invariance; then use Eq. `(17-3)` and dual-stream isolation to explain why `{}` must never be masked on a single shared stream that also drives JSON tool calls.

<div id="q-e17-03"></div>

3. **`E17-03` (MR-STFT Log-Magnitude Amplification Hand Check)**: Following `§17.2.1`, take a two-bin target spectrum `[20, 2]` whose reconstructed fricative collapses to `[20, 0.5]` (neglecting $\varepsilon$). Compute both linear spectral convergence $\mathcal{L}_{\mathrm{sc}}$ and log-magnitude $L_1$ loss $\mathcal{L}_{\mathrm{mag}}$, explaining quantitatively why low-bitrate codecs bundle the two terms together.

<div id="q-e17-04"></div>

4. **`E17-04` (VQ-STE Forward/Backward Hand Check and EMA Revival)**: Given a single 2D frame $\mathbf{z}_e = [5, 1]$, codewords $\mathbf{e}_0 = [3, 1]$ and $\mathbf{e}_1 = [20, 20]$, $\beta_{\mathrm{cmt}} = 0.25$, and upstream gradient $\partial \mathcal{L}_{\mathrm{rec}} / \partial \mathbf{z}_q = [0.2, -0.4]$, compute $\mathbf{z}_q^{\mathrm{STE}}$, $\mathcal{L}_{\mathrm{cb}}$, $\mathcal{L}_{\mathrm{cmt}}$, $\partial \mathcal{L} / \partial \mathbf{z}_e$, and the gradients on $\mathbf{e}_0$ and $\mathbf{e}_1$ via Eqs. `(17-5)`–`(17-6)`. Cross-check with `g24_vq_ste_ema_fsq.py::vq_ste_forward_backward` and `vq_ema_update_with_revival`.

<div id="q-e17-05"></div>

5. **`E17-05` (FSQ Even/Odd Level Shifting and Mixed-Radix Bijection)**: Reproduce the encoding and decoding of `ID = 10` for `L = [5, 3]` at centered coordinate `q = [1, 0]`. Then, for even levels `L = [4, 4]`, count the distinct IDs reachable by naive rounding of $h_j\tanh(z_j)$ versus pre-shifted rounding in Eq. `(17-9)`, verifying with `g24_vq_ste_ema_fsq.py::fsq_quantize`.

<div id="q-e17-06"></div>

6. **`E17-06` (`6.25 Hz` Cliff Diagnosis and `Mimi` Config Audit)**: Using `arXiv:2606.16969`, explain why fixed-duration training crops trigger reconstruction collapse at `3.125 Hz`, and why real-time full-duplex systems remain bounded by Eq. `(17-10)`. From Specimen `#08` (`08_kyutai_mimi_config.json`), re-derive `Mimi`'s total downsampling ratio from `24 kHz` to `12.5 Hz`, the true history span of its 8-layer `25 Hz`-side Transformer `sliding_window = 250` (`250 / 25 = 10.0 s`, explaining why it is not `20.0 s`), and its 8-codebook bitrate.

<div id="q-e17-07"></div>

7. **`E17-07` (Griffin-Lim `3-4-5` Projection and Checkerboard Divisibility)**: For target magnitude $A = 10$ and complex bin $Z = 3.0 + 4.0\mathrm{j}$, compute the magnitude projection via Eq. `(17-11)` and verify with `g25_griffin_lim_phase.py::project_magnitude`. Then evaluate overlap counts $m[n]$ at interior points `n = 8..15` for stride $S = 4$ with kernel widths $K = 7$ vs. $K = 8$ to confirm Eq. `(17-12)`.

<div id="q-e17-08"></div>

8. **`E17-08` (Causal Ring Buffer vs. OLA Tax and TTFA Budgeting)**: A 4-layer strictly causal vocoder uses $K_l = 3$ and dilations $d_l \in \{1, 2, 4, 8\}$; compute total ring-buffer frames via Eq. `(17-13)`. Compare against a non-causal vocoder using `40%` complementary Hann OLA via Eq. `(17-14)`, then allocate a four-stage budget meeting `TTFA <= 140 ms` using Eq. `(17-15)`.

<div id="cap-17"></div>

- **System Design Capstone `CAP-17` (Pluggable Low-Latency Streaming Speech Output Subsystem for Enterprise Mandarin Support)**: An enterprise operates a strong Mandarin omni-modal Thinker supporting RAG, JSON ticket tool calls, and rich Markdown screen rendering. Design a pluggable downstream streaming speech output subsystem meeting four hard constraints: (1) zero degradation to Thinker text and tool reasoning; (2) `TTFA <= 150 ms`; (3) zero spoken Markdown punctuation and accurate Mandarin financial/geographic polyphone pronunciation; and (4) barge-in synthesis waste capped at `1.5 s` with exact played-character history rollback. Using this chapter's protocols, algorithms, and config specimens, specify the end-to-end interface architecture, codec and vocoder choices, dual-stream hygiene and backpressure state machine, and a pre-launch QA checklist anchored on `rb_m1 / rb_m2` listening tests and four-tone $f_0$ probes.

---

## Further Reading and Core References

1. **Speech Tax Diagnosis and Thinker-Talker Decoupled Interfaces**: Chen, Y. et al. (2024), *VoiceBench: Benchmarking LLM-Based Voice Assistants* (`arXiv:2410.17196`); Ao, J. et al. (2024), *SD-Eval* (`arXiv:2406.13340`); Yan, R. et al. (2025), *URO-Bench* (`arXiv:2502.17810`); Xu, J. et al. (2025), *Qwen2.5-Omni Technical Report* (`arXiv:2503.20215`); Xu, J. et al. (2025), *Qwen3-Omni Technical Report* (`arXiv:2509.17765`); Fang, Q. et al. (2025), *LLaMA-Omni2* (`arXiv:2505.02625`); Zeghidour, N. et al. (2025), *Streaming Sequence-to-Sequence Learning with Delayed Streams Modeling* (`arXiv:2509.08753`); *VERA* (`arXiv:2509.26542`); *WavBench* (`arXiv:2602.12135`).
2. **Discrete Quantization and Four Generations of Neural Audio Codecs**: van den Oord, A. et al. (2017), *Neural Discrete Representation Learning (VQ-VAE)* (`arXiv:1711.00937`); Zeghidour, N. et al. (2021), *SoundStream* (`arXiv:2107.03312`); Défossez, A. et al. (2022), *EnCodec* (`arXiv:2210.13438`); Kumar, R. et al. (2023), *DAC* (`arXiv:2306.06546`); Zhang, X. et al. (2023), *SpeechTokenizer* (`arXiv:2308.16692`); Mentzer, F. et al. (2023), *Finite Scalar Quantization (FSQ)* (`arXiv:2309.15505`); Défossez, A. et al. (2024), *Moshi / Mimi* (`arXiv:2410.00037`); Zhu, Y. et al. (2024), *SimVQ* (`arXiv:2411.02038`); Fifty, C. et al. (2024), *Rotation Trick* (`arXiv:2410.06424`); Li, J. et al. (2025), *DualCodec* (`arXiv:2505.13000`); Della Libera, L. et al. (2025), *FocalCodec / FocalCodec-Stream* (`arXiv:2502.04465`, `arXiv:2509.16195`); *X-Codec 2.0* (`arXiv:2601.20185`); *Qwen3-TTS Technical Report* (`arXiv:2601.15621`); *MOSS-Audio-Tokenizer* (`arXiv:2602.10934`); *Probing Low Frame Rate Degradation in Neural Audio Codecs* (`arXiv:2606.16969`); *ZipCodec* (`arXiv:2609.11642`); *Kanade* (`arXiv:2602.00594`).
3. **Streaming Vocoders and Pre-TTS Text Hygiene**: Kong, J. et al. (2020), *HiFi-GAN* (`arXiv:2010.05646`); Lee, S.-g. et al. (2022), *BigVGAN* (`arXiv:2206.04658`); Siuzdak, H. (2023), *Vocos* (`arXiv:2306.00814`); Chen, Y.-C. et al. (2022), *g2pW* (`arXiv:2203.10430`); Du, Z. et al. (2024–2025), *CosyVoice 2 / 3* (`arXiv:2412.10117`, `arXiv:2505.17589`); *PolyNorm* (`arXiv:2511.03080`); *Ready to Speak* (`arXiv:2609.01246`); Perraudin, N. et al. (2013), *A Fast Griffin-Lim Algorithm* (IEEE WASPAA 2013).
