# Chapter 6: Text-to-Speech, Voice Cloning & Conversational Generation

🌐 [简体中文](../chapters/06_tts-speech-generation.md) ｜ **English**

Whereas Chapter 5 focused on understanding speech and converting waveforms into structured text, this chapter confronts the equally demanding inverse problem: **one-to-many mapping**. The exact same sentence—"You're truly impressive"—can be delivered slowly in a deep, sarcastic baritone or rapidly in a bright, laughing soprano, producing completely different Mel spectrograms and pitch contours.

Classical cascaded TTS fragmented synthesis into five isolated stages: text normalization, grapheme-to-phoneme conversion (G2P), acoustic modeling, duration prediction, and vocoding, compounding errors while discarding pragmatic context. In the LLM era, modern zero-shot TTS has converged on three main tracks: **autoregressive and hybrid streaming architectures** built on discrete speech tokens, **non-autoregressive parallel synthesis** driven by optimal-transport conditional flow matching (OT-CFM), and **tokenizer-free continuous or discrete-diffusion frontiers** for long-form podcasts (covered in full in Chapter 15).

Organized around five production criteria—intelligibility, speaker similarity, naturalness, low latency, and zero failure—this chapter examines autoregressive and hybrid streaming TTS (§6.1), non-autoregressive flow matching and masked generation (§6.2), the often-neglected pre-TTS text hygiene layer and polyphone G2P (§6.3), paralinguistic control, multi-speaker dialogue, speech editing, and pronunciation assessment (§6.4), before closing with failure modes and reward interfaces for Chapter 11 (§6.5).

> **Prerequisites & Dual-Track Reading Guide**: This chapter belongs to **Gate 2b**. Readers should have completed the CTC forward dynamic program, OT-CFM flow matching, and classifier-free guidance (CFG) foundations in [Chapter 0](00_math-foundations.md), plus Chapter 3's RVQ/FSQ codecs and Chapter 4's multi-stream autoregressive architectures. On a first pass, readers may skip `[★★ Advanced]` §6.4.4 (segmentation-free CTC-GOP and singing assessment). All pure-NumPy, zero-GPU experiments live in [`chapter06_experiments.py`](../codes/chapters/ch06/chapter06_experiments.py), with two shared-gain audition sets registered in [`codes/chapters/ch06/audio/`](../codes/chapters/ch06/audio/MANIFEST.json).

---

<a name="sec-6-1"></a>

## 6.1 Autoregressive TTS and Hybrid Streaming Architectures: VALL-E, CosyVoice 2/3, Qwen3-TTS, and Spark-TTS

Before diving into architectures and benchmarks, we anchor the six operational metrics used throughout this chapter so no metric appears undefined. Complete evaluation protocols, listening-test confidence intervals, and benchmark traps are consolidated in Chapter 13.

> **Minimal Operational Metric Box (Six Core TTS Metrics; full protocol in Chapter 13)**
>
> 1. **Intelligibility `WER` / `CER` (%, $\downarrow$)**: Word or character error rate obtained by running a fixed reference ASR (`Whisper-large-v3` for English, `Paraformer-zh` for Mandarin) on synthesized speech against target text; sensitive to normalization scripts, so cross-paper comparisons must verify an identical ASR referee.
> 2. **Speaker Similarity `SIM-o` vs. `SIM-r` ($[0, 1]$, $\uparrow$)**: Cosine similarity of fine-tuned `WavLM-large` speaker embeddings. `SIM-o` compares against the **original reference audio**, reflecting end-to-end cloning fidelity; `SIM-r` compares against **codec-reconstructed reference audio**, systematically inflating scores and hiding codec distortion.
> 3. **Objective Naturalness `UTMOS` ($1\text{–}5$, $\uparrow$) & Distributional Score `TTSDS2` ($\uparrow$)**: `UTMOS` predicts mean opinion scores as a rough filter; `TTSDS2` (`arXiv:2506.19441`) computes multi-dimensional 2-Wasserstein scores with stronger human correlation. **No objective proxy replaces blind human MOS/CMOS tests.**
> 4. **Time-to-First-Audio `TTFA` ($\mathrm{ms}$, $\downarrow$) & Real-Time Factor `RTF` ($\downarrow$)**: `TTFA` is wall-clock latency from receiving the first synthesizable text chunk to emitting the first playable audio frame; `RTF` normalizes compute time by **newly generated audio duration** ($<1.0$ means faster than real time) and must disclose concurrency and hardware.

Before examining equations, anchor the entire 2026 TTS landscape in one **Four-Quadrant Architecture Taxonomy Map**. This map separates discrete autoregressive, masked discrete diffusion, continuous flow matching, and tokenizer-free continuous-latent designs so readers see how Chapter 6 connects directly to Chapter 15:

| Architectural Quadrant | Representation & Decoding Paradigm | 2023–2026 Flagship Systems | Core Trade-Offs & Book Home |
|---|---|---|---|
| **Quadrant I: Discrete AR & Hybrid Streaming** | Discrete semantic/acoustic tokens + causal AR (direct or + causal CFM) | VALL-E / X / 2, XTTS-v2, CosyVoice 1–3, Qwen3-TTS, Spark-TTS, Llasa, Fish S1/S2/Drama 3, Higgs v2/v3, Kyutai DSM, StepAudio 3 Gen, IndexTTS 2/2.5, MiniMax 2.5/2.6, Voxtral-4B-TTS, Zonos, NeuTTS | Richest prosody and lowest streaming TTFA (~$97\text{–}150\ \mathrm{ms}$); requires exposure-bias guards and 4-layer license audits (**Core of §6.1**) |
| **Quadrant II: Non-AR Masked Discrete Diffusion** | Discrete tokens + parallel cosine unmasking or block diffusion | **SoundStorm** (`2305.09636`), **MaskGCT** (`2409.00750`), **Chatterbox-Flash** (`2605.30748`), LLaDA-TTS | Loop-free parallel decoding; block diffusion unlocks streaming (§6.2 preview; full CTMC/ELBO theory in [Chapter 15 §15.3](15_continuous-and-diffusion-audio-lm.md#sec-15-3)) |
| **Quadrant III: Continuous Non-AR Flow Matching / DiT** | Continuous Mel or VAE latents + OT-CFM / lightweight feedforward | **NaturalSpeech 2** (`2304.09116`), **StyleTTS 2** (`2306.07691`) / Kokoro-82M, Voicebox, Matcha-TTS, E2-TTS, **DiTTo-TTS** (`2406.11427`), F5-TTS, MegaTTS 3, **Supertonic-3** (`2503.23108`), ZipVoice | Zero repetition loops, high throughput, and explicit duration control; requires upfront length prediction and CFG bounds (**Core of §6.2**) |
| **Quadrant IV: Tokenizer-Free Continuous-Latent AR** | Continuous VAE/Mel frames + causal AR (Gaussian / local diffusion / 1-step flow) | **MELLE** (`2407.08551`), **FELLE** (`2502.11128`), **VibeVoice** (`2508.19205`), **Kyutai Pocket TTS / CALM** (`2509.06926`), **VoxCPM2** (`2606.06928`) | Eliminates discrete quantization ceilings; enables native 48 kHz or 90-min multi-talker podcasts (full theory in [Chapter 15 §15.2](15_continuous-and-diffusion-audio-lm.md#sec-15-2)) |

<a name="sec-6-1-1"></a>

### 6.1.1 Physical and Information-Theoretic Intuition: Why Autoregressive LMs Excel at Prosody Yet Suffer from Loops and Skips

Think of speech synthesis as reading aloud live. A non-autoregressive model sketches a complete musical score upfront and fills in all frames at once—rhythmically disciplined, yet prone to stiffness. An autoregressive speech LM listens to every sound it just produced as it speaks, naturally choosing where to breathe, stretch emphasis, or slip in a light chuckle.

The information-theoretic price of this freedom is **exposure bias**. During training, teacher forcing feeds ground-truth history tokens at every step; during inference, the model consumes its own sampled tokens. Because high-frame-rate codecs (such as $75\ \mathrm{Hz}$) carry heavy frame-to-frame redundancy, minor sampling drift pushes attention into two complementary failures: low-entropy local loops (**stuttering / repetition**) or high-entropy loss of focus (**skipping / deleting words**).

<a name="sec-6-1-2"></a>

### 6.1.2 Zero-Shot Voice Cloning and Two Autoregressive Backbones: Pure Codec AR vs. Hybrid AR + Causal Flow Matching

Since Microsoft introduced **VALL-E** (`arXiv:2301.02111`) and cross-lingual pioneer **VALL-E X** (`arXiv:2303.03926`)—alongside early open cloning milestone **XTTS-v2** (Casanova et al., `arXiv:2406.04904`, ancestor of IndexTTS; MPL-2.0 code but **CPML non-commercial weights `L24`**)—modern autoregressive TTS has branched into two clear routes:

- **Pure Discrete-Codec Autoregressive (Pure Codec AR)**: An LLM predicts discrete audio tokens directly from text and a causal decoder reconstructs waveforms without iterative flow matching, fitting standard LLM serving stacks. Flagships include **Llasa** (`2502.04128`), **Orpheus-TTS**, **Fish Audio S1 / S2 / Drama 3** (`2411.01156`, `2603.08823`, `2610.18010`, Apache-2.0 code with `<$500k` revenue-capped weights `L10`), **Kyutai DSM-TTS** (`arXiv:2509.08753`, delayed streams over Mimi, MIT/Apache-2.0 code and **CC-BY-4.0 commercial-OK weights**), **StepAudio 3 Gen** (`arXiv:2609.12945`, unified discrete AR RVQ topping the Chinese Human-Likeness TTS Arena at `1755.3 Elo`), and **Higgs Audio v2 / v3** (Boson AI 5.8B DualFFN and ~4B 25 Hz 8-RVQ across 100+ languages; watch **`L16` NC/AAU limits**). Edge options include **Zyphra Zonos-v0.1** (1.6B Transformer/Mamba, Apache-2.0; isolate GPLv3 `espeak-ng`) and **NeuTTS** (0.5B Qwen2 + 50 Hz FSQ `NeuCodec`; `Air` Apache-2.0 vs. `Nano/2E` `<$5M` revenue cap `L22`).
- **Hybrid Two-Stage (Hybrid AR + Causal Flow Matching / Acoustic Decoder)**: Stage 1 uses an AR LLM to predict compact discrete semantic tokens; Stage 2 uses OT-CFM or a causal acoustic decoder conditioned on reference prompts to render Mel spectrograms or waveforms. Alongside CosyVoice, IndexTTS, and MiniMax, Mistral's open **Voxtral-4B-TTS** (`arXiv:2603.25551`) pairs AR semantic tokens with flow-matching acoustics—note that its weights carry **CC-BY-NC-4.0 (`L03`)** due to EARS/IndicVoices-R data provenance (commercial deployments use `Voxtral Mini TTS 3` API).

The table below contrasts representative systems across both routes in token rate, acoustic rendering, cloning interface, licensing, and streaming latency:

| Flagship Model | Paper / License Highlights | Speech Tokens & Frame Rate | Acoustic Rendering Path | Zero-Shot Cloning & Control Highlights | Reported Latency / Speed |
|---|---|---|---|---|---|
| **VALL-E / X / 2** | `2301.02111` / `2303.03926` / `2406.05370` (closed) | EnCodec 8-RVQ, $75\ \mathrm{Hz}$ | AR (RVQ-1) + NAR (RVQ-2..8) | 3 s continuation; X pioneered cross-lingual cloning; v2 adds repetition-aware sampling | Offline full-utterance |
| **Spark-TTS** | `2503.01710` (CC-BY-NC-SA weights `L05`) | **BiCodec** semantic + fixed global speaker tokens | Single-stream Qwen2.5-0.5B direct decode (no CFM) | Global speaker tokens + CoT gender/pitch/rate control | Streaming-friendly single backbone |
| **Qwen3-TTS-12Hz** | `2601.15621` (**Apache-2.0**, 0.6B/1.7B) | 16 codebooks (1 sem + 15 RVQ), **$12.5\ \mathrm{Hz}$** | Dual-track AR + **Causal ConvNet** (5M hrs, 10 langs) | 3 s continuation + natural-language VoiceDesign | **~$97\ \mathrm{ms}$** TTFA (vLLM-Omni $64\ \mathrm{ms}$) |
| **StepAudio 3 Gen** | `2609.12945` (StepFun) | Discrete multi-codebook RVQ | Unified discrete AR + RVQ understanding adaptor | #1 Chinese TTS Arena (`1755.3 Elo`), #1 Voice Design (`1668.5 Elo`) | Unified TTS / SFX / music |
| **Kyutai DSM-TTS** & **Pocket TTS** | `2509.08753` / `2509.06926` (**CC-BY-4.0** commercial-OK) | Mimi $12.5\ \mathrm{Hz}$ discrete / continuous CALM | Delayed-stream AR (750M/1.6B) / 1-step flow head (~100M) | DSM EN `1.72%` long-form; Pocket TTS runs `6×` RT on CPU (`L13`/`L22`) | Pocket CPU TTFA **~$200\ \mathrm{ms}$** |
| **Fish Audio S2 / Drama 3** | `2603.08823` / `2610.18010` (`<$500k` cap `L10`) | GFSQ / multi-level discrete audio tokens | Pure LLM Dual-AR (G2P-free) | S2 multilingual (ZH `2.65%` / EN `2.43%`); Drama 3 multi-character acting | Standard LLM streaming engines |
| **Higgs Audio v2 / v3** | Boson AI (**NC / 100k AAU trap `L16`**) | 25 Hz 8-RVQ discrete codebooks | 5.8B DualFFN (v2) / ~4B Qwen3 AR (v3) | 100+ langs, auto-prosody, inline emotion & SFX control | SGLang-Omni sub-268 ms TTFA |
| **Voxtral-4B-TTS** | `2603.25551` (**CC-BY-NC-4.0 `L03`**) | Voxtral Codec semantic + acoustic | AR semantic stream + flow-matching acoustics | EN WER `1.23%`, UTMOS `4.11` (API 35+ langs ~90 ms TTFA) | Voice-agent streaming optimized |
| **CosyVoice 1 / 2 / 3** | `2407.05407` / `2412.10117` / `2505.17589` (**Apache-2.0**) | ASR/FSQ/multitask semantic, $25\ \mathrm{Hz}$ | AR LLM + **Chunk-Causal OT-CFM** + **HiFTNet** | Continuation, inline phoneme inpainting & reward alignment (§11.4) | Bidirectional streaming **~$150\ \mathrm{ms}$** |
| **IndexTTS / 2 / 2.5** | `2502.05512` / `2506.21619` / `2601.03888` (`L10`) | Semantic tokens, $25\ \mathrm{Hz}$ (v2.5 trimmed to 0.8B) | AR T2S (explicit duration) + NAR S2M (Zipformer in v2.5) | Explicit dubbing duration + **timbre-emotion disentangled** prompts | v2.5 is $2.28\times$ faster than v2 |
| **MiniMax Speech 2.5 / 2.6** | Succeeds `2505.07916` (commercial API) | Learnable speaker encoder + AR speech stream | AR Transformer + Flow-VAE | **Reference-transcript-free** cloning, 40+ langs Fluent LoRA + native TN | Streaming API **$<250\ \mathrm{ms}$** |
| **FireRedTTS-2** | `2509.02020` (**Apache-2.0**) | Streaming semantic tokenizer, **$12.5\ \mathrm{Hz}$** | Text-speech interleaved Dual-Transformer | Cross-turn podcast dialogue context & reference voice | Streaming **~$140\ \mathrm{ms}$** |

> **December 2026 Commercial Cloud TTS Anchors (full pricing in `2026-12.json`)**: **MiniMax Speech 2.5 / 2.6** (`$60/$100` per 1M chars; note that "transcript-free" in `2505.07916` refers strictly to the reference audio prompt, not target input text) runs alongside **Google Gemini 3.8 Flash / Flash-Lite TTS** (130 / 101 langs, `$9` / `$6` per 1M audio output tokens through 2026, superseding Gemini 2.5 Flash Preview TTS) and **ElevenLabs Eleven v4 / v4 Turbo** (90+ langs, 10,000-char context, ~100 ms `v4 Turbo` TTFA, `$0.04` / `$0.08` per 1k chars).

<a name="sec-6-1-3"></a>

### 6.1.3 Zero-Skip Derivations: Prompt Overhead, Entropy Collapse/Spike Probes, and Streaming TTFA Budget

We now quantify three core autoregressive TTS mechanisms mathematically and verify each at degenerate limits; every number matches `E06-01` through `E06-04`.

#### 1. Sequence Cost: In-Context Continuation vs. Global Speaker Prefix

Let reference text have $L_{\mathrm{txt},p}$ tokens, target text $L_{\mathrm{txt},y}$ tokens, reference audio duration $D_p$, target duration $D_y$, acoustic frame rate $f_r$, and codebook depth $Q$.

Under **In-Context Prompt Continuation**, the system concatenates reference and target text as prefix and prepends reference audio frames ahead of target frames, modeling:

$$P_{\theta}\!\left(\mathbf{a}_{1:T_y} \;\middle|\; \mathbf{w}_p, \mathbf{w}_y, \mathbf{a}_{1:T_p}^{(p)}\right) = \prod_{t=1}^{T_y} P_{\theta}\!\left(a_t \;\middle|\; \mathbf{w}_p, \mathbf{w}_y, \mathbf{a}_{1:T_p}^{(p)}, \mathbf{a}_{<t}\right), \qquad T_p = \mathrm{round}(D_p f_r),\; T_y = \mathrm{round}(D_y f_r) \tag{6-1}$$

Total temporal backbone steps and prompt prefix fraction are:

$$S_{\mathrm{concat}} = L_{\mathrm{txt},p} + L_{\mathrm{txt},y} + T_p + T_y, \qquad r_{\mathrm{prompt}} = \frac{L_{\mathrm{txt},p} + T_p}{S_{\mathrm{concat}}} \tag{6-2}$$

Switching to a **fixed global speaker prefix**—such as Spark-TTS's $K_{\mathrm{spk}} = 32$ global tokens or MiniMax's learnable speaker embedding—eliminates both reference text and framewise acoustic prompts. Total steps drop to $S_{\mathrm{global}} = K_{\mathrm{spk}} + L_{\mathrm{txt},y} + T_y$, yielding a theoretical quadratic-attention saving of:

$$\eta_{\mathrm{quad}} = 1 - \left(\frac{S_{\mathrm{global}}}{S_{\mathrm{concat}}}\right)^2 \tag{6-3}$$

**Minimal hand calculation (`E06-03`)**: Take $L_{\mathrm{txt},p} = 15,\ L_{\mathrm{txt},y} = 20,\ D_p = 5.0\ \mathrm{s},\ D_y = 4.0\ \mathrm{s}$:

- With $75\ \mathrm{Hz}$ EnCodec, a $5\ \mathrm{s}$ prompt occupies $T_p = 375$ frames, inflating total steps to $S_{\mathrm{concat}} = 15 + 20 + 375 + 300 = \mathbf{710}$ with prompt share $r_{\mathrm{prompt}} = \mathbf{54.93\%}$.
- Lowering frame rate to $25\ \mathrm{Hz}$ drops total length to $260$ steps.
- Lowering further to $12.5\ \mathrm{Hz}$ (Qwen3-TTS-12Hz / FireRedTTS-2) gives $T_p = 62,\ T_y = 50$, just $\mathbf{147}$ steps—a $\mathbf{4.83\times}$ compression over $75\ \mathrm{Hz}$.
- Replacing continuation with $K_{\mathrm{spk}} = 32$ global tokens yields $S_{\mathrm{global}} = 32 + 20 + 50 = \mathbf{102}$ steps, saving an additional $\eta_{\mathrm{quad}} = 1 - (102/147)^2 = \mathbf{51.85\%}$ of quadratic attention compute.

**Degenerate-limit check**: For very long synthesis ($T_y \gg T_p$), $r_{\mathrm{prompt}} \to 0$ and prompt overhead amortizes away. In short conversational replies ($D_y \approx 1\text{–}3\ \mathrm{s}$), however, high-frame-rate continuation wastes over half of prefill compute repeatedly encoding the reference speaker.

#### 2. Stepwise Shannon Entropy Diagnostics, Attention Monotonicity Probes, and Repetition-Aware Sampling

Let $\mathbf{p}_t \in \Delta^{V-1}$ be the decoder's discrete token distribution at step $t$. Its stepwise Shannon entropy and normalized entropy are:

$$H_t = -\sum_{k=1}^{V} p_{t,k}\ln p_{t,k} \in [0, \ln V], \qquad \tilde{H}_t = \frac{H_t}{\ln V} \in [0, 1] \tag{6-4}$$

Given emitted tokens $a_{1:T_y}$ and row-normalized cross-attention $\mathbf{A} \in \mathbb{R}^{T_y \times L_{\mathrm{txt}}}$, define the expected text cursor position $\mu_t$ and cursor velocity $\Delta\mu_t$:

$$\mu_t = \sum_{i=0}^{L_{\mathrm{txt}}-1} i \cdot A_{t,i}, \qquad \Delta\mu_t = \mu_t - \mu_{t-1} \quad (t \ge 1) \tag{6-5}$$

These two quantities turn classic audible AR TTS bugs into real-time production telemetry:

- **Alignment drift & word skipping (Entropy Spike + Forward Jump)**: When a step flattens ($\tilde{H}_t \ge \eta_{\mathrm{high}}$) while the cursor leaps forward ($\Delta\mu_t > \Delta_{\mathrm{skip}}$), intervening text columns receive peak attention $\max_t A_{t,i} < \eta_{\mathrm{cov}}$ and vanish from the waveform.
- **Repetition loops (Entropy Collapse + $n$-gram Loop)**: When the model locks into a near-zero entropy basin ($\tilde{H}_t \le \eta_{\mathrm{low}}$ for consecutive steps), repeats a windowed $n$-gram, and stalls ($\lvert\Delta\mu_t\rvert \le \Delta_{\mathrm{stall}}$), audio degrades into stuttering or endless humming.

To suppress loops, **Repetition-Aware Sampling** (following VALL-E 2) penalizes tokens recently seen in window $\mathcal{W}_t$ linearly by count and hard-masks any token hitting the consecutive run cap $M_{\max}$:

$$\tilde{z}_{t,k} = \begin{cases} -\infty, & \text{if } a_{t-M_{\max}:t-1} = (k,\dots,k), \\ z_{t,k} - \lambda_{\mathrm{rep}}\,\mathrm{count}_{\mathcal{W}_t}(k), & \text{otherwise}, \end{cases} \qquad \tilde{p}_{t,k} = \frac{\exp(\tilde{z}_{t,k}/T_{\mathrm{temp}})}{\sum_{j} \exp(\tilde{z}_{t,j}/T_{\mathrm{temp}})} \tag{6-6}$$

In `E06-01` ($V=16,\ \ln 16 = 2.7726\ \mathrm{nats}$), healthy steps sit at $1.3512\ \mathrm{nats}$; step 4 alignment drift spikes entropy to $\mathbf{2.7339\ \mathrm{nats}}$; steps $8\text{–}11$ lock into a 2-cycle loop at $\mathbf{0.2763\ \mathrm{nats}}$. Applying Eq. (6-6) zeroes the twice-repeated token 1's probability from $0.7305$ to `0.0`.

In `E06-02`, cross-attention probing confirms healthy speech maintains $0.9026$ diagonal focus with zero skips, while the skip failure cleanly flags omitted tokens `[2, 3]` at step 5 and the stutter failure flags stalled steps `[5, 6, 7, 8]`.

#### 3. Exact Additive Decomposition of Streaming Time-to-First-Audio (TTFA)

Live voice assistants demand bidirectional streaming: TTS must emit playable audio as soon as the upstream LLM produces its first few words. Unlike ASR, TTS does not wait for physical speech capture; its first-packet latency sums four wall-clock stages:

$$\mathrm{TTFA} = \underbrace{\frac{N_{\mathrm{txt}}^{\mathrm{wait}}}{R_{\mathrm{txt}}}}_{L_{\mathrm{txt\_wait}}} + \underbrace{(N_{\mathrm{chunk}} + N_{\mathrm{la}})\cdot t_{\mathrm{LM}}}_{L_{\mathrm{LM\_gen}}} + \underbrace{t_{\mathrm{dec}}}_{L_{\mathrm{dec}}} + \underbrace{t_{\mathrm{ola}}}_{L_{\mathrm{ola}}} \tag{6-7}$$

Here $L_{\mathrm{txt\_wait}}$ depends on the minimum buffered text tokens $N_{\mathrm{txt}}^{\mathrm{wait}}$ and LLM token rate $R_{\mathrm{txt}}$; $L_{\mathrm{LM\_gen}}$ depends on chunk frames $N_{\mathrm{chunk}}$, lookahead frames $N_{\mathrm{la}}$, and per-frame LM time $t_{\mathrm{LM}}$; $t_{\mathrm{dec}}$ is causal acoustic/vocoder decode time; and $t_{\mathrm{ola}}$ is overlap-add buffering.

Steady-state streaming real-time factor must normalize by **newly generated chunk duration** $D_{\mathrm{chunk}} = N_{\mathrm{chunk}} / f_r$ (Audio Evaluation Red Line 3):

$$\mathrm{RTF}_{\mathrm{steady}} = \frac{N_{\mathrm{chunk}}\cdot t_{\mathrm{LM}} + t_{\mathrm{dec}}}{N_{\mathrm{chunk}} / f_r} < 1 \tag{6-8}$$

In `E06-04`, the parameterized waterfall reveals stark TTFA gaps across four representative pipelines:

- **Qwen3-TTS-12Hz**: $12.5\ \mathrm{Hz}$, $N_{\mathrm{chunk}}=1$, zero lookahead, and causal ConvNet decoder: $25 + 48 + 24 + 0 = \mathbf{97.0\ \mathrm{ms}}$.
- **FireRedTTS-2**: $12.5\ \mathrm{Hz}$ interleaved Dual-Transformer: **$\mathbf{140.0\ \mathrm{ms}}$**.
- **CosyVoice 2/3**: $25\ \mathrm{Hz}$ semantic stream + chunk-causal CFM ($N_{\mathrm{chunk}}=5,\ N_{\mathrm{la}}=3$): **$\mathbf{150.0\ \mathrm{ms}}$**.
- **Offline full-sentence NAR**: waits for all $24$ text tokens plus full-sentence DiT integration: $800 + 260 = \mathbf{1{,}060.0\ \mathrm{ms}}$—Qwen3-TTS-12Hz responds **$\mathbf{10.93\times}$** faster.

**Degenerate-limit check**: Requiring full-utterance bidirectional attention ($N_{\mathrm{la}} \to T_y$) makes Eq. (6-7) scale linearly with utterance length, collapsing to offline latency. Conversely, shrinking $N_{\mathrm{chunk}}=1$ while $t_{\mathrm{LM}} + t_{\mathrm{dec}} > 1/f_r$ gives $\mathrm{RTF}_{\mathrm{steady}} > 1$: the first packet arrives quickly, then audio underruns continuously from packet two onward.

<a name="sec-6-1-4"></a>

### 6.1.4 Visual Guide

Read the next two figures together to pair microscopic failure dynamics with macroscopic architectural families:

![Figure 30: Autoregressive TTS stepwise Shannon entropy comparing healthy decoding, skip-word spikes, and repetition-loop collapse](../figures_en/fig30_ch06_ar_tts_entropy_loop.png)

![Figure 107: Comparison of autoregressive codec LM, non-autoregressive OT-CFM flow matching, and MaskGCT masked generation paradigms](../figures_en/fig107_concept_ar_vs_cfm_maskgct.png)

- In **Figure 30**, healthy reading stays inside a mid-entropy corridor; alignment drift produces sharp spikes near $\ln V$; repetition traps plunge onto a near-zero floor, visually contrasting "too flat (skips)" against "too peaked (loops)."
- In **Figure 107**, three information flows stack top-to-bottom: AR Codec / hybrid streaming (high prosodic freedom, native streaming, exposure-bias risk); non-autoregressive OT-CFM (parallel, loop-free ODE integration); and MaskGCT iterative unmasking (two-stage parallel fill-in linking to Chapter 15 discrete diffusion).

<a name="sec-6-1-5"></a>

### 6.1.5 Failure Boundary

> **Failure Boundary**: Although pure autoregressive and in-context continuation TTS achieve top zero-shot expressivity and $100\text{–}150\ \mathrm{ms}$ streaming TTFA, without repetition-aware constraints or reward alignment they retain non-negligible skip and loop rates on tongue twisters, repeated digit strings, and long sentences. Moreover, acoustic continuation directly copies background noise, reverberation, and ASR transcript errors from the reference clip into synthesized output.

---

<a name="sec-6-2"></a>

## 6.2 Non-Autoregressive Flow Matching and Masked Generation TTS: F5-TTS, Matcha-TTS, MaskGCT, and Kokoro

Autoregressive models excel at expressive pausing and streaming, yet cannot escape sequential decoding and exposure bias. Non-autoregressive (NAR) approaches invert the trade-off: treating an entire Mel spectrogram or latent sequence as a parallel tensor reconstructed via ODE integration or parallel unmasking eliminates infinite loops by construction while delivering high batch throughput and exact duration control.

<a name="sec-6-2-1"></a>

### 6.2.1 Physical and Information-Theoretic Intuition: Why Straight Flows with Front-Loaded Time Grids Cut Sampling Steps

Imagine sculpting chaotic Gaussian fog into sharply defined vowel formants. Classical diffusion follows curved stochastic Brownian paths where large steps veer off manifold, demanding dozens to hundreds of evaluations. **Optimal-Transport Conditional Flow Matching (OT-CFM)** (Lipman et al., `arXiv:2210.02747`) trains every source-target pair along a constant-velocity straight line, straightening the marginal vector field dramatically.

> **Prerequisite Micro-Bridge (DiT & Masked Token Prediction)**: Two recurring backbones in this section merit brief upfront intuition so there is zero forward-dependency leak. A **Diffusion Transformer (DiT)** replaces convolutional U-Nets with a bidirectional Transformer whose layers are modulated by flow time $\tau$ and text/speaker embeddings via **Adaptive Layer Normalization (`AdaLN-Zero`)** scale, shift, and residual gates (full derivation in [Chapter 8 §8.1](08_music-sfx-av-generation.md#sec-8-1)). **Masked Token Prediction** replaces sequential left-to-right decoding with bidirectional Transformers that unmask the highest-confidence discrete audio tokens across $R$ cosine-scheduled rounds (full absorbing-state discrete diffusion theory in [Chapter 15 §15.3](15_continuous-and-diffusion-audio-lm.md#sec-15-3)).

Even when individual conditional paths are straight, superimposing thousands of vowels, pitches, and speakers into the **marginal velocity field** creates curvature at intersections—sharpest near $\tau \approx 0$, where noise commits to a phoneme and prosodic skeleton. Once trajectories separate in the second half, paths straighten again. Front-loading ODE steps near $\tau \approx 0$ (F5-TTS **Sway Sampling**) concentrates scarce compute exactly where curvature peaks.

<a name="sec-6-2-2"></a>

### 6.2.2 Four Representative Non-Autoregressive Families (Matcha-TTS, F5-TTS, MaskGCT, Kokoro-82M)

Non-autoregressive TTS evolved around three practical goals—removing forced alignment, straightening flow trajectories for low-step inference, and enabling diffusion-free edge deployment—splitting into four architectural families. Continuous OT-CFM drives the first two families, cosine discrete unmasking bridges the third directly to Chapter 15 discrete diffusion (alongside tokenizer-free **VibeVoice** and **VoxCPM2**), and pure feedforward vocoding anchors CPU-only edge deployment.

| Family | Representative Model & Source | Core Mechanism & Architecture | Alignment, Steps & Four-Layer Licensing |
|---|---|---|---|
| **Latent / Style Diffusion Precursors** | **NaturalSpeech 2** (`2304.09116`) & **StyleTTS 2** (`2306.07691`) | NaturalSpeech 2 paired RVQ codecs with latent diffusion for zero-shot speech/singing; StyleTTS 2 paired style diffusion with adversarial WavLM discriminators | **StyleTTS 2** (MIT) is the direct architectural ancestor of `Kokoro-82M` |
| **Alignment-Guided OT-CFM** | **Voicebox** (`2306.15687`) & **Matcha-TTS** (`2309.03199`) | Voicebox unifies cloning, denoising & editing via binary mask $\mathbf{m}_{\mathrm{bin}}$; Matcha uses RoPE + MAS + 1D U-Net in $2\text{–}10$ steps | Matcha-TTS (MIT) is the CosyVoice CFM blueprint |
| **Alignment-Free Padded OT-CFM** | **E2-TTS** (`2406.18009`) & **DiTTo-TTS** (`2406.11427`) | Drops G2P and explicit duration aligners via `<pad>`-aligned Mel spans or scalable latent DiTs learning alignment implicitly | Anchors alignment-free DiT-TTS scaling |
| **Alignment-Free Padded OT-CFM** | **F5-TTS** (`2410.06885`) & **MegaTTS 3** (`2502.18924`) | F5-TTS pairs ConvNeXt V2 + DiT + zero-training **Sway Sampling**; MegaTTS 3 uses WaveVAE Latent DiT + **multi-condition CFG** | Note F5-TTS weights inherit Emilia **CC-BY-NC-4.0** (`L05`) |
| **Ultra-Fast Edge Flow Matching** | **ZipVoice** (`2506.13053`) & **Supertonic-3** (`2503.23108`) | ZipVoice (123M Zipformer) runs $30\times$ faster than DiT; Supertonic (44M–99M G2P-free 44.1 kHz ONNX) runs real-time on mobile CPU | ZipVoice weights `L05`; Supertonic is MIT code vs. **BigScience Open RAIL-M** weights (`L22`) |
| **Masked & Block Discrete Diffusion** | **SoundStorm** (`2305.09636`), **MaskGCT** (`2409.00750`) & **Chatterbox-Flash** (`2605.30748`) | SoundStorm & MaskGCT unmask discrete tokens on cosine schedules; Chatterbox-Flash adds **Prior-Calibrated Block Diffusion** atop archived MIT Chatterbox (PerTh watermark) | MaskGCT needs no explicit aligner; Chatterbox-Flash hits `1.96%` EN WER in 8 steps (streaming `1.73%`) |
| **Diffusion-Free Edge** | **Kokoro-82M** (Apache-2.0, `2306.07691` / `2203.02395`) | 82M StyleTTS 2 + ISTFTNet vocoder; zero diffusion or ODE steps | Far faster than real time on pure CPU; clean commercial edge baseline |

<a name="sec-6-2-3"></a>

### 6.2.3 Zero-Skip Derivations: Masked OT-CFM, Euler vs. Midpoint Convergence Order, Sway Sampling Domain, and CFG Overshoot

Following global conventions `N2` and `N5`, continuous flow time is $\tau \in [0, 1]$ and CFG scale is $w_{\mathrm{cfg}}$ ($w_{\mathrm{cfg}}=0$ unconditional, $w_{\mathrm{cfg}}=1$ standard conditional, $w_{\mathrm{cfg}}>1$ extrapolated guidance).

#### 1. Masked OT-CFM Speech Infilling Objective and Gradient Verification

Given Gaussian noise $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, target Mel/latent $\mathbf{x}_1 \in \mathbb{R}^{L \times D}$, and minimum noise floor $\sigma_{\min} \ll 1$ (typically $10^{-4}$), the OT linear path and constant conditional velocity are:

$$\psi_\tau(\mathbf{x}_0 \mid \mathbf{x}_1) = \bigl(1 - (1 - \sigma_{\min})\tau\bigr)\mathbf{x}_0 + \tau \mathbf{x}_1, \qquad \mathbf{u}_\tau(\mathbf{x}_0 \mid \mathbf{x}_1) = \frac{\mathrm{d}\psi_\tau}{\mathrm{d}\tau} = \mathbf{x}_1 - (1 - \sigma_{\min})\mathbf{x}_0 \tag{6-9}$$

For zero-shot infilling, introduce a binary frame mask $\mathbf{m}_{\mathrm{bin}} \in \{0, 1\}^{L}$ ($m_\ell = 0$ for observed reference frames, $m_\ell = 1$ for target frames to synthesize). Conditioned on noisy interpolant $\psi_\tau$, time $\tau$, text/semantic condition $\mathbf{c}$, and unmasked prompt $(1 - \mathbf{m}_{\mathrm{bin}}) \odot \mathbf{x}_1$, the network minimizes **masked MSE strictly over target frames**:

$$\mathcal{L}_{\mathrm{OT\text{-}CFM}}(\theta) = \mathbb{E}_{\tau \sim \mathcal{U}[0,1],\, \mathbf{x}_0,\, (\mathbf{x}_1, \mathbf{c})}\!\left[\frac{1}{\|\mathbf{m}_{\mathrm{bin}}\|_1 D} \Bigl\| \mathbf{m}_{\mathrm{bin}} \odot \Bigl(\mathbf{v}_\theta\bigl(\psi_\tau, \tau, \mathbf{c}, (1-\mathbf{m}_{\mathrm{bin}})\odot\mathbf{x}_1\bigr) - \mathbf{u}_\tau\Bigr) \Bigr\|_F^2 \right] \tag{6-10}$$

Differentiating with respect to $\mathbf{v}_\theta$ confirms zero gradient on every prompt frame ($m_\ell = 0$), preventing wasted capacity. In `E06-05`, arbitrarily perturbing predicted velocities on prompt frames changes loss by exactly `0.0`, while analytic target-frame gradients match central finite differences to $3.24 \times 10^{-12}$.

#### 2. True Curvature of Multimodal Marginal Flows: Euler (1st-Order) vs. Explicit Midpoint (2nd-Order)

Chapter 0 confirmed that 1-step Euler is exact on a single constant-velocity path, yet real speech follows a **multimodal mixture** across phonemes and speakers. Consider an analytically tractable 2D formant mixture $p_1(\mathbf{x}_1) = \sum_{m=1}^{M} \pi_m \mathcal{N}(\boldsymbol{\mu}_m, \sigma_1^2 \mathbf{I})$ centered on four normalized vowel $(F_1, F_2)$ targets.

Under OT linear interpolation $\mathbf{X}_\tau = a_\tau \mathbf{X}_0 + \tau \mathbf{X}_1$ ($a_\tau = 1 - (1-\sigma_{\min})\tau$), each component marginal remains Gaussian $\mathcal{N}(\tau \boldsymbol{\mu}_m,\, s_\tau^2 \mathbf{I})$ with variance $s_\tau^2 = a_\tau^2 + \tau^2 \sigma_1^2$. Bayes' rule and conditional Gaussian expectation yield the exact closed-form marginal velocity field:

$$\begin{aligned}
p(m \mid \mathbf{x}, \tau) &= \frac{\pi_m \exp\!\left(-\|\mathbf{x} - \tau \boldsymbol{\mu}_m\|_2^2 / (2 s_\tau^2)\right)}{\sum_{j=1}^{M} \pi_j \exp\!\left(-\|\mathbf{x} - \tau \boldsymbol{\mu}_j\|_2^2 / (2 s_\tau^2)\right)}, \\
\mathbf{v}_\tau(\mathbf{x}) &= \sum_{m=1}^{M} p(m \mid \mathbf{x}, \tau)\,\mathbb{E}\!\left[\mathbf{X}_1 - (1-\sigma_{\min})\mathbf{X}_0 \;\middle|\; \mathbf{X}_\tau = \mathbf{x},\, m\right] \\
&= \sum_{m=1}^{M} p(m \mid \mathbf{x}, \tau)\left[\boldsymbol{\mu}_m + \frac{\tau \sigma_1^2 - (1-\sigma_{\min}) a_\tau}{s_\tau^2}(\mathbf{x} - \tau \boldsymbol{\mu}_m)\right]
\end{aligned} \tag{6-11}$$

Because posterior responsibilities $p(m \mid \mathbf{x}, \tau)$ shift nonlinearly across $(\mathbf{x}, \tau)$, Eq. (6-11) is genuinely curved. On a discrete grid $0 = \tau_0 < \tau_1 < \dots < \tau_N = 1$ with $\Delta\tau_k = \tau_{k+1} - \tau_k$, compare 1st-order Euler (1 eval/step) with 2nd-order explicit Midpoint RK2 (2 evals/step):

$$\begin{aligned}
\mathrm{Euler:}\quad & \mathbf{x}_{k+1} = \mathbf{x}_k + \Delta\tau_k\,\tilde{\mathbf{v}}_\theta(\mathbf{x}_k, \tau_k), \\
\mathrm{Midpoint:}\quad & \mathbf{x}_{k+1/2} = \mathbf{x}_k + \frac{\Delta\tau_k}{2}\,\tilde{\mathbf{v}}_\theta(\mathbf{x}_k, \tau_k), \\
& \mathbf{x}_{k+1} = \mathbf{x}_k + \Delta\tau_k\,\tilde{\mathbf{v}}_\theta\!\left(\mathbf{x}_{k+1/2},\, \tau_k + \frac{\Delta\tau_k}{2}\right)
\end{aligned} \tag{6-12}$$

With standard two-pass CFG, total function evaluations (NFE) double: $N$-step Euler takes $\mathrm{NFE} = 2N$, while $N$-step Midpoint takes $\mathrm{NFE} = 4N$.

On the 4-vowel 2D formant field of `E06-06`, both solvers reveal textbook scaling:

- **Euler**: endpoint errors at $N = 8, 16, 32$ drop from $0.135961 \to 0.070153 \to 0.035787$, an empirical order of $\mathbf{0.971}$ (matching $\mathcal{O}(\Delta\tau)$).
- **Midpoint**: errors at $N = 8, 16, 32$ plummet from $\mathbf{0.005540} \to 0.001456 \to 0.000373$, an empirical order of $\mathbf{1.965}$ (matching $\mathcal{O}(\Delta\tau^2)$).
- **Iso-compute comparison**: $N=8$ Midpoint and $N=16$ Euler both cost $\mathrm{NFE}=32$ (with CFG), yet Midpoint cuts error by **$12.7\times$** ($0.005540$ vs. $0.070153$), explaining why F5-TTS and Matcha-TTS favor Midpoint.

#### 3. F5-TTS Sway Sampling Time Warping and Monotonicity Domain

To densify early sampling near $\tau \approx 0$ where flow branching is sharpest, F5-TTS (`arXiv:2410.06885`) warps uniform parameter $u \in [0, 1]$ into a non-uniform time grid:

$$f_{\mathrm{sway}}(u; s) = u + s\left(\cos\!\left(\frac{\pi}{2} u\right) - 1 + u\right), \qquad u \in [0, 1] \tag{6-13}$$

Check endpoints and monotonicity step by step:

1. **Endpoint conservation**: $f_{\mathrm{sway}}(0; s) = 0$ and $f_{\mathrm{sway}}(1; s) = 1$ for every $s$, strictly locking start and finish.
2. **Necessary and sufficient monotonicity condition**: differentiating with respect to $u$ yields:

$$f'_{\mathrm{sway}}(u; s) = 1 + s\left(1 - \frac{\pi}{2}\sin\!\left(\frac{\pi}{2} u\right)\right) \tag{6-14}$$

On $u \in [0, 1]$, $g(u) = 1 - \frac{\pi}{2}\sin(\frac{\pi}{2}u)$ decreases monotonically across $[1 - \frac{\pi}{2},\, 1] \approx [-0.5708,\, 1]$. Enforcing $f'_{\mathrm{sway}}(u; s) \ge 0$ everywhere by checking both sign regimes gives:

- For $s \le 0$, the minimum occurs at $u=0$: $f'(0; s) = 1 + s \ge 0 \iff s \ge -1$.
- For $s > 0$, the minimum occurs at $u=1$: $f'(1; s) = 1 + s(1 - \frac{\pi}{2}) > 0 \iff s < \frac{2}{\pi - 2} \approx 1.7519$.

Thus the valid non-reversing domain is $s \in \bigl[-1,\, \frac{2}{\pi - 2}\bigr)$. At the recommended $s = -1.0$, Eq. (6-13) simplifies to $f_{\mathrm{sway}}(u; -1) = 1 - \cos(\frac{\pi}{2} u)$.

In `E06-07` ($N=8$), the first step tightens from uniform $0.125$ to $\mathbf{0.01921}$, nodes inside $\tau < 0.30$ double from $28.57\%$ to $\mathbf{57.14\%}$, and 8-step Euler error on an early-branching multimodal field drops by **$\mathbf{7.04\%}$** ($0.36503 \to 0.33934$).

**Degenerate-limit check**: At $s = 0$, $f_{\mathrm{sway}}(u; 0) \equiv u$ recovers the uniform grid; for $s < -1$, the derivative turns negative at $u=0$, causing illegal time reversal.

#### 4. CFG Extrapolation, Multi-Condition Decoupling, and Formant Overshoot Distortion

Under global notation `N5`, classifier-free guidance (Ho & Salimans, `arXiv:2207.12598`) extrapolates conditional and unconditional velocities linearly at inference:

$$\tilde{\mathbf{v}}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) = (1 - w_{\mathrm{cfg}})\,\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing) + w_{\mathrm{cfg}}\,\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) = \mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing) + w_{\mathrm{cfg}}\bigl(\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) - \mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing)\bigr) \tag{6-15}$$

> **Cross-Repository Parameter Conversion**: Several open codebases (including F5-TTS and Matcha-TTS CLI flag `cfg_strength`) write $\tilde{\mathbf{v}}_\theta = \mathbf{v}_c + \alpha_{\mathrm{cfg}}(\mathbf{v}_c - \mathbf{v}_u)$, where $\alpha_{\mathrm{cfg}} = w_{\mathrm{cfg}} - 1$. Our sweet spot $w_{\mathrm{cfg}} \in [2.0, 3.0]$ maps directly to `cfg_strength` $\in [1.0, 2.0]$, and extreme $w_{\mathrm{cfg}} = 8.0$ maps to `cfg_strength` $= 7.0$.

MegaTTS 3 (`arXiv:2502.18924`) splits $\mathbf{c}$ into text $\mathbf{c}_{\mathrm{txt}}$ and speaker prompt $\mathbf{c}_{\mathrm{spk}}$ for independent **multi-condition CFG**:

$$\tilde{\mathbf{v}}_\theta = \mathbf{v}_\theta(\varnothing, \varnothing) + w_{\mathrm{txt}}\bigl(\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \varnothing) - \mathbf{v}_\theta(\varnothing, \varnothing)\bigr) + w_{\mathrm{spk}}\bigl(\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \mathbf{c}_{\mathrm{spk}}) - \mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \varnothing)\bigr) \tag{6-16}$$

Setting $w_{\mathrm{txt}} = w_{\mathrm{spk}} = 1$ cancels intermediate terms identically, recovering unguided $\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \mathbf{c}_{\mathrm{spk}})$.

Why does speech need $w_{\mathrm{cfg}}>1$ yet break when $w_{\mathrm{cfg}}$ is too large? Conditional training data $p(\mathbf{x}_1 \mid \mathbf{c})$ retains speaker and acoustic ambiguity. Sweeping $w_{\mathrm{cfg}} \in \{0, 1, 2, 3, 5, 8\}$ on a 2D formant field with $40\%$ conditioning ambiguity in `E06-08` reproduces the exact **U-shaped error-overshoot curve**:

- **$w_{\mathrm{cfg}} = 0$ (unconditional)**: endpoint misses the target vowel by $2.6406$, losing lexical intelligibility entirely.
- **$w_{\mathrm{cfg}} = 1$ (unguided)**: conditioning ambiguity leaves the endpoint short of target ($0.1933$ error), sounding muffled.
- **$w_{\mathrm{cfg}} = 2 \text{–} 3$ (sweet spot)**: extrapolation cancels ambiguity; $w_{\mathrm{cfg}}=2$ plunges error to $\mathbf{0.0179}$, and $w_{\mathrm{cfg}}=3$ gently sharpens formants ($0.1427$ overshoot, zero clipping).
- **$w_{\mathrm{cfg}} = 8$ (severe overshoot)**: trajectories burst past physiological formant bounds—error rebounds to $0.4990$, radial overshoot hits $0.4980$, energy inflates $+2.58\ \mathrm{dB}$, and trajectory clipping hits $\mathbf{47.06\%}$, producing harsh metallic saturation.

#### 5. Conceptual Preview: MaskGCT Parallel Cosine Unmasking (Full Discrete Diffusion in Chapter 15)

Across $R$ iterations on a length-$L$ discrete sequence, MaskGCT applies cosine mask ratio $\gamma(r/R) = \cos(\frac{\pi}{2}\frac{r}{R})$ ($r=1,\dots,R$). In `E06-09` ($L=100,\ R=8$), the first two rounds commit just $2 + 6 = \mathbf{8}$ highest-confidence skeleton tokens, whereas the final two rounds fill $18 + 20 = \mathbf{38}$ acoustic detail tokens in parallel—slowly locking global prosody before accelerating local detail to prevent early errors from snowballing.

<a name="sec-6-2-4"></a>

### 6.2.4 Visual Guide, Shared-Gain CFG Audition, and Quantitative Leaderboards (Seed-TTS-Eval / EmergentTTS-Eval / TTSDS2)

Connect the numerical curves, listening clips, and public leaderboards through the three figures and audition table below:

![Figure 31: Endpoint ODE integration error across vector fields and few-step distillation, plus CFG-free distillation chunk-latency reduction](../figures_en/fig31_ch06_otcfm_nfe_tradeoff.png)

![Figure 32: Guided log-spectral formant amplification, high-frequency ripple, and distortion-alignment trade-off across CFG scales 1 to 8](../figures_en/fig32_ch06_cfg_formant_overshoot.png)

![Figure 33: Seed-TTS-Eval zero-shot voice cloning Pareto frontier comparing intelligibility and speaker similarity](../figures_en/fig33_ch06_seed_tts_frontier.png)

- **Figure 31** contrasts curved-diffusion Euler (slope $-1$), Midpoint (slope $-2$), straight-path OT-CFM, and few-step distillation error on log-log axes (left), and quantifies how CFG-free distillation compresses per-chunk acoustic decoding latency (right).
- **Figure 32** compares guided log-spectral envelopes across $w_{\mathrm{cfg}} \in \{1.0, 2.0, 5.0, 8.0\}$ (left)—flat contrast at $w_{\mathrm{cfg}}=1$, crisp formants below saturation at $w_{\mathrm{cfg}}=2$, and severe ripple overshoot at $w_{\mathrm{cfg}}=5\text{–}8$—alongside the distortion-versus-alignment trade-off (right).

> **Audition Note (Group B: CFG Overshoot Comparison, Shared Export Gain `0.9565`)**: Lower playback volume before listening. These three $16\ \mathrm{kHz}$ mono WAVs are rendered by [`generate_ch06_audio.py`](../codes/chapters/ch06/examples/generate_ch06_audio.py) directly from `cfg_overshoot_probe`, **strictly sharing a single export gain `0.9565` (no per-file peak normalization)** so the loudness surge and clipping at $w_{\mathrm{cfg}}=8$ remain audible:

| Listening Clip ($16\ \mathrm{kHz},\ 2.40\ \mathrm{s}$) | $w_{\mathrm{cfg}}$ | RMS Loudness (dBFS) | Peak Level (dBFS) | Waveform Clipping | High-Freq Energy ($\ge 2.4\ \mathrm{kHz}$) | Perceptual Cue |
|---|---|---|---|---|---|---|
| [ch06_cfg_w1_under.wav](../codes/chapters/ch06/audio/ch06_cfg_w1_under.wav) | $1.0$ | $-13.806$ | $-3.166$ | $0.00\%$ | $5.46\%$ | Under-guided: broad formants, soft muffled vowel boundaries |
| [ch06_cfg_w3_balanced.wav](../codes/chapters/ch06/audio/ch06_cfg_w3_balanced.wav) | $3.0$ | $-13.107$ | $-2.523$ | $0.00\%$ | $10.13\%$ | Balanced sweet spot: clear natural vowels, zero clipping |
| [ch06_cfg_w8_overshoot.wav](../codes/chapters/ch06/audio/ch06_cfg_w8_overshoot.wav) | $8.0$ | $-5.838$ | $-1.110$ | **$14.36\%$** | **$28.85\%$** | Severe overshoot: loudness surge and harsh metallic odd harmonics |

Next inspect **Figure 33** and the compact Pareto anchors below, organized under our **eight-element reporting discipline**. Exhaustive live matrices (including Fish Audio S2 multilingual splits, Kyutai Pocket TTS CPU benchmarks, and full license tables) live in [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json), [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md), and [Chapter 13 §13.4](13_evaluation-benchmarks-selection.md#sec-13-4):

#### Quantitative Table 6A: Seed-TTS-Eval Zero-Shot Voice Cloning Pareto Anchors (2025–2026 Primary Sources)

- **Dataset & Splits**: `Seed-TTS-Eval`, comprising `test-en` (Common Voice EN), `test-zh` (DiDiSpeech ZH), and challenging Mandarin tongue-twisters `test-hard`. Because clean read speech is near saturation (below human GT), 2026 audits pair it with **CV3-Eval** (`2505.17589`, 9+ languages and dialects in the wild) and **InstructTTSEval** (`arXiv:2506.16381`, 6,000 hierarchical EN/ZH natural-language style cases).
- **Acoustic & Referee Protocol**: Single-clip zero-shot cloning; ASR referees `Whisper-large-v3` (EN WER %, $\downarrow$) and `Paraformer-zh` (ZH CER %, $\downarrow$); `SIM-o` is cosine similarity via fine-tuned `WavLM-large` against **original reference audio** ($0\text{–}1$, $\uparrow$); unreported cells are marked `N/A`.

| Model | Open | Params | Paradigm | `test-en` WER $\downarrow$ | `test-en` SIM-o $\uparrow$ | `test-zh` CER $\downarrow$ | `test-zh` SIM-o $\uparrow$ | `test-hard` CER $\downarrow$ | Primary Source & License Notes |
|---|---|---|---|---|---|---|---|---|---|
| **Human (Ground Truth)** | — | — | Real speech | $2.14\%$ | $0.734$ | $1.26\%$ | $0.755$ | `N/A` | Seed-TTS-Eval official |
| **Seed-TTS** (ref baseline) | No | Undisclosed | AR + Diffusion | $2.25\%$ | **$0.762$** | $1.12\%$ | **$0.796$** | $7.59\%$ | `2406.02430` / `2601.15621` |
| **MiniMax-Speech** | No | Undisclosed | Closed AR + Flow-VAE | $1.65\%$ | $0.692$ | $0.83\%$ | $0.783$ | `N/A` | `2505.07916` / `2601.15621` Tab. 5 |
| **Voxtral-4B-TTS** | Yes | $4.0\ \mathrm{B}$ | AR sem + flow acoustics | **$1.23\%$** | $0.628$ | `N/A` | `N/A` | `N/A` | `2603.25551` Tab. 4 (**CC-BY-NC `L03`**) |
| **Qwen3-TTS-12Hz-1.7B** | Yes | $1.7\ \mathrm{B}$ | Dual-track 12.5Hz AR | $1.24\%$ | `N/A` | $0.77\%$ | `N/A` | `N/A` | `2601.15621` Tab. 5 (**Apache-2.0**) |
| **CosyVoice 3** (RL) | Yes | $0.5\text{–}1.5\ \mathrm{B}$ | AR LLM + Causal CFM | $1.45\%$ (Tab. 5); $2.22\%$ (1.5B) | $0.720$ | **$0.71\%$** (Tab. 5); $1.12\%$ (1.5B) | $0.781$ | **$5.83\%$** | `2505.17589` / `2601.15621` (**Apache-2.0**) |
| **IndexTTS 2** | Yes | $1.5\ \mathrm{B}$ | AR T2S + NAR S2M | $2.23\%$ | $0.706$ | $1.03\%$ | $0.765$ | $7.12\%$ | `2506.21619` (commercial terms `L10`) |
| **F5-TTS** | Yes | $0.3\ \mathrm{B}$ | NAR DiT + OT-CFM | $1.83\%$ | $0.647$ | $1.56\%$ | $0.741$ | $8.67\%$ | `2410.06885` (Emilia NC weights `L05`) |
| **Chatterbox-Flash** | Yes | $0.5\ \mathrm{B}$ | Block diffusion (8-step) | $1.96\%$ (stream $1.73\%$) | $0.704$ | `N/A` | `N/A` | `N/A` | `2605.30748` Tab. 1–2 (MIT lineage) |
| **MaskGCT** | Yes | ~$1.0\ \mathrm{B}$ | Two-stage masked gen | $2.62\%$ | $0.714$ | $2.27\%$ | $0.774$ | `N/A` | `2409.00750` / `2601.15621` |
| **VoxCPM2** (ref, Ch. 15) | Yes | $2.0\ \mathrm{B}$ | Tokenizer-free 48kHz DiT-AR | $1.84\%$ | $0.753$ | $0.97\%$ | $0.795$ | $8.13\%$ | `2606.06928` (**Apache-2.0**) |

#### Quantitative Table 6B: Complex Expressivity (EmergentTTS-Eval) and Distributional Fidelity (TTSDS2)

Read-speech benchmarks like `Seed-TTS-Eval` hide weaknesses on dramatic emotion, interrogative pitch rises, and paralinguistics. Two complementary suites fill that gap:

1. **EmergentTTS-Eval** (`arXiv:2505.23009`): LALM-as-a-judge win rates ($\uparrow$) against `gpt-4o-mini-tts` baseline (Alloy $= 50.00\%$):
   - **GPT-4o-audio-preview** (strong-prompt Ballad): overall **$65.17\%$**, emotions **$88.84\%$**, paralinguistics **$82.14\%$**, questions $47.85\%$.
   - **Qwen2.5-Omni** (strong-prompt Chelsie): emotions $41.60\%$, questions **$51.78\%$**.
   - **MiniMax `speech-02-hd`**: emotions $40.86\%$, questions $47.32\%$.
   - **ElevenLabs Multilingual v2**: overall $35.53\%$, emotions $30.35\%$, paralinguistics $35.53\%$, complex syntax $14.48\%$.
   - **Sesame CSM-1B**: emotions $15.96\%$, questions $31.78\%$, confirming that compact conversational models without explicit emotion conditioning still trail large omni models on extreme affect.
2. **TTSDS2 Cross-Domain Listening Benchmark** (`arXiv:2506.19441`): Aggregates over $11{,}000$ ratings from 200 listeners across clean, noisy, in-the-wild, and child speech. Out of 16 objective metrics, only **TTSDS2** achieves Spearman $\rho > 0.50$ across all four domains on MOS, CMOS, and SMOS (mean $\rho = \mathbf{0.67}$). On the same human panel with $95\%$ CIs, **F5-TTS** scores $\mathrm{MOS} = 3.33 \pm 0.14$ ($\mathrm{CMOS} = -0.34 \pm 0.18$), **MaskGCT** scores $\mathrm{MOS} = 3.28 \pm 0.14$ ($\mathrm{CMOS} = -0.17 \pm 0.17$), and **Fish Speech** scores $\mathrm{MOS} = 3.24 \pm 0.15$ ($\mathrm{CMOS} = -0.43 \pm 0.21$)—heavily overlapping CIs that confirm cross-panel absolute MOS comparisons are statistically meaningless (Audio Evaluation Red Line 1).

<a name="sec-6-2-5"></a>

### 6.2.5 Failure Boundary

> **Failure Boundary**: Although non-autoregressive OT-CFM and MaskGCT completely eliminate autoregressive repetition loops, they require estimating total utterance duration upfront; large duration errors cause rushed speech or unnatural drawling. Moreover, standard two-pass CFG doubles inference FLOPs, and pushing $w_{\mathrm{cfg}} > 3.5$ (or applying strongly negative Sway coefficients to late-branching flows) induces pronounced formant overshoot and metallic clipping.

---

<a name="sec-6-3"></a>

## 6.3 The Pre-TTS Text Hygiene Layer: Spoken Rewriting, Polyphone G2P, and Forbidden-Token Masking

Teams often spend weeks pushing TTS `Seed-TTS-Eval` error rates below $1\%$, only to watch production quality collapse the moment an LLM is plugged in: the synthesizer literally reads `**Important Notice**` aloud as "asterisk asterisk Important Notice asterisk asterisk," turns Markdown table pipes into gibberish, spells out `https://example.com/docs/tts` for thirty seconds, or misreads Mandarin *hángyè* ("industry") as *xíngyè*. **Over half of embarrassing production speech glitches originate not inside the acoustic decoder, but across an unguarded text-hygiene boundary between the LLM and TTS.**

<a name="sec-6-3-1"></a>

### 6.3.1 Physical and Information-Theoretic Intuition: Structural Clash Between 2D Visual Markup and 1D Spoken Streams

Pretrained on web pages, code, and papers, LLMs default to **2D visual syntax**: headings `#`, bold `**`, table pipes `|`, code fences ```` ``` ````, LaTeX equations, and bare URLs look crisp on screen yet have no acoustic articulation. Speech is an irreversible 1D stream in time. Piping raw Markdown into streaming TTS forces a radio announcer to read HTML tags aloud—overloading listener working memory while feeding out-of-distribution symbols that trigger the Section 6.1 entropy spikes and skipped words.

<a name="sec-6-3-2"></a>

### 6.3.2 Three-Layer Defense: Native Spoken Alignment, Decoding-Time `forbidden_tokens` Masking, and Two-Stage Text Normalization

Production Voice Agents replace brittle ad-hoc regexes with a three-layer defense from LLM decoding down to G2P:

1. **Upstream native spoken alignment — `Ready to Speak` (Thonet et al., EMNLP 2026, `arXiv:2609.01246`)**: Rather than letting an LLM generate Markdown-heavy prose and stripping symbols afterward (often breaking fluency), align the LLM upfront to speak naturally. NAVER LABS Europe built the **CORA** (ordering) and **Recipe** spoken preference datasets and introduced **Feature-Aware Sampling and Tuning (FaST)** to jointly optimize helpfulness and interpretable spoken metrics (abbreviation density, spoken numbers, syntactic smoothness), curbing unpronounceable markup at the source.
2. **Midstream hard decoding gate — `forbidden_tokens` logits masking**: Even after spoken fine-tuning, tail sampling occasionally emits `*`, `#`, `` ` ``, `|`, `[`, or `]`. Self-hosted voice stacks (such as **MiniCPM-o 4.5** `arXiv:2604.27393`, vLLM, and custom logits processors) maintain a forbidden set $\mathcal{F}$ and force logits of all unpronounceable layout tokens to $-\infty$ before every Softmax, delivering a **mathematical zero-leakage guarantee**.
3. **Downstream Non-Standard Word (NSW) normalization and streaming sentence splitting**: Valid entities—dates `2026-12-07`, currencies `$1,250.50` / `¥98.5`, percentages `15.5%`, versions `v2.5`, and inline code—follow two normalization tracks by latency budget:
   - **Deterministic WFSTs**: Open-source **WeTextProcessing** (OpenFst/Pynini; benchmarked in `arXiv:2309.07413`) runs in microseconds with fully auditable rules, though cross-lingual and ambiguous-abbreviation upkeep is costly.
   - **Few-shot neural / LLM text normalization**: Extending NVIDIA GPT-TN (`arXiv:2309.13426`), **`PolyNorm`** (EMNLP Industry 2025, `arXiv:2511.03080`) leverages few-shot LLMs for unified multilingual NSW verbalization, decisively beating static rules on contextual ambiguity (such as `"1/2"` meaning "one half" vs. "January second").

<a name="sec-6-3-3"></a>

### 6.3.3 Zero-Skip Derivations: Exact `forbidden_tokens` Renormalization and `g2pW` Candidate-Masked Polyphone Disambiguation

#### 1. Exact Renormalization Identity for Decoding-Time `forbidden_tokens` Masking

Let $\mathbf{z} \in \mathbb{R}^{V}$ be raw logits with temperature Softmax distribution $P_{\mathrm{raw}}(k) = \exp(z_k / T_{\mathrm{temp}}) / Z_{\mathrm{raw}}$. Let $\mathcal{F} \subsetneq \{1, \dots, V\}$ be the forbidden token set holding total raw mass $P_{\mathcal{F}} = \sum_{j \in \mathcal{F}} P_{\mathrm{raw}}(j) < 1$.

Applying hard masking $\tilde{z}_k = -\infty\ (\forall k \in \mathcal{F})$ and $\tilde{z}_k = z_k\ (\forall k \notin \mathcal{F})$ gives, for every allowed token $k \notin \mathcal{F}$:

$$\begin{aligned}
P_{\mathrm{masked}}(k)
&= \frac{\exp(\tilde{z}_k / T_{\mathrm{temp}})}{\sum_{j \notin \mathcal{F}} \exp(z_j / T_{\mathrm{temp}}) + \sum_{j \in \mathcal{F}} \exp(-\infty)} \\
&= \frac{\exp(z_k / T_{\mathrm{temp}}) / Z_{\mathrm{raw}}}{\bigl(Z_{\mathrm{raw}} - \sum_{j \in \mathcal{F}} \exp(z_j / T_{\mathrm{temp}})\bigr) / Z_{\mathrm{raw}}} \\
&= \frac{P_{\mathrm{raw}}(k)}{1 - P_{\mathcal{F}}}, \qquad P_{\mathrm{masked}}(j) = 0 \quad (\forall j \in \mathcal{F})
\end{aligned} \tag{6-17}$$

Eq. (6-17) yields an ideal engineering property: **`forbidden_tokens` masking guarantees strictly zero symbol leakage while preserving exact relative probability ratios $P_{\mathrm{masked}}(k_1)/P_{\mathrm{masked}}(k_2) = P_{\mathrm{raw}}(k_1)/P_{\mathrm{raw}}(k_2)$ among all valid spoken tokens**, leaving semantic rankings undisturbed.

**Minimal hand calculation (`E06-11`)**: Take a 6-token toy vocabulary with spoken tokens *nǐhǎo* ("hello", $z=2.4$) and *shìjiè* ("world", $z=1.8$), plus four forbidden Markdown symbols `**` ($z=3.1$), `#` ($z=1.5$), ```` ``` ```` ($z=0.9$), and `|` ($z=1.2$) at $T_{\mathrm{temp}}=1.0$.

Unmasked, bold marker `**` wins the top logit and the four forbidden tokens claim $P_{\mathcal{F}} = \mathbf{65.532\%}$, leaving *nǐhǎo* at just $22.255\%$. Applying Eq. (6-17) zeroes all forbidden probabilities and lifts *nǐhǎo* to $0.22255 / (1 - 0.65532) = \mathbf{64.566\%}$ (discrepancy $2.22 \times 10^{-16}$).

**Degenerate-limit check**: If $\mathcal{F} = \varnothing$, then $P_{\mathcal{F}}=0$ and the raw distribution is unchanged. If every vocabulary token is mistakenly masked, the denominator vanishes and inference engines must raise an explicit error instead of emitting silent `NaN`s.

#### 2. Polyphone Disambiguation: `g2pW` Conditional Weighted Softmax and Inline Phoneme Inpainting

Polyphones are a top failure point in Mandarin synthesis—such as characters switching between *háng* (*yínháng* "bank") and *xíng* (*xíngzǒu* "walk"), *zhǎng* ("chief/grow") and *cháng* ("long"), *zhòng* ("important/heavy") and *chóng* ("repeat/rebuild"), or *yuè* ("music") and *lè* ("happy")—paralleling English homographs like `read` and `lead`. Unconstrained Softmax across all ~1,300 toned Mandarin syllables $\mathcal{P}_{\mathrm{all}}$ can even predict phonetically impossible readings for a character in rare contexts.

**`g2pW`** (Chen et al., `arXiv:2203.10430`) equips pretrained BERT contextual states $\mathbf{h}_i$ with a character-specific **valid-candidate mask** $\mathcal{C}(c_i) \subseteq \mathcal{P}_{\mathrm{all}}$ and conditional prior weights $w_{c_i, p} \ge 0$, confining the posterior strictly to legal readings:

$$P_{\mathrm{g2pW}}\!\left(p \;\middle|\; \mathbf{h}_i, c_i\right) = \frac{\mathbb{I}[p \in \mathcal{C}(c_i)]\, w_{c_i, p}\exp\!\left(\mathbf{u}_p^\top \mathbf{h}_i\right)}{\sum_{q \in \mathcal{C}(c_i)} w_{c_i, q}\exp\!\left(\mathbf{u}_q^\top \mathbf{h}_i\right)} \tag{6-18}$$

In `E06-12`, contextual disambiguation resolves all 10 polyphone occurrences across a Mandarin benchmark sentence (*"The banking industry executes important reconstruction tasks in parallel; the principal feels happy at the long concert"*), accurately separating *yínháng/hángyè* (*háng*) from *bìngxíng/zhíxíng* (*xíng*) and *zhòngyào* (*zhòng*) from *chóngjiàn* (*chóng*).

On a 6-syllable classifier head, when unconstrained Softmax assigns its highest logit ($3.6$) to invalid syllable index 4, it leaks **$74.85\%$** probability onto an illegal pronunciation and mispredicts; applying the candidate mask in Eq. (6-18) strictly zeroes illegal mass and selects legal candidate `háng` (index 2).

Still, newly coined brand names, rare surnames, or classical readings (such as *Chóngqīng Tech* requiring *chóng* and *Zhǎnglín Studio* requiring *zhǎng*) can defeat any statistical or LLM G2P. Production engines like CosyVoice 3 and IndexTTS therefore support **hybrid grapheme + inline pinyin/CMU phoneme inpainting**: operators annotate text locally with inline brackets (e.g., `[chóng]` and `[zhǎng]` in `E06-13`), keeping screen display text intact while overriding exact target phoneme slots without retraining weights.

<a name="sec-6-3-4"></a>

### 6.3.4 Visual Guide and End-to-End Cleaning Verification

![Figure 108: Four-stage pre-TTS text hygiene pipeline combining spoken alignment, forbidden_tokens masking, NSW normalization, and polyphone inpainting](../figures_en/fig108_concept_pre_tts_text_hygiene.png)

Trace the end-to-end pipeline in **Figure 108**: LLM output first passes the decoding-time `forbidden_tokens` gate, then streaming cleanup and NSW verbalization, and finally `g2pW` plus inline phoneme overrides before reaching the acoustic model. In `E06-10`, cleaning a realistic LLM response mixing headings, bold markup, version `v2.5`, percentage `15.5%`, USD/CNY currency, Markdown tables, bare URLs, and Python code eliminates all **$23$ unpronounceable visual symbols** down to **$0$** ($100\%$ removal) while expanding `2026-12-07` and `v2.5` smoothly into spoken date and version strings.

<a name="sec-6-3-5"></a>

### 6.3.5 Failure Boundary

> **Failure Boundary**: Although decoding-time `forbidden_tokens` masking guarantees zero Markdown or table leakage, over-blocking mathematical symbols or punctuation harms multimodal UIs that display rich screen text or emit structured tool JSON simultaneously (production systems must decouple the display stream from the spoken stream). Likewise, static dictionary G2P inevitably falls back to default priors on unseen names, places, and dialect terms, requiring neural contextual models (`g2pW` / LLM) plus inline phoneme inpainting.

---

<a name="sec-6-4"></a>

## 6.4 Paralinguistic Emotion Control, Multi-Speaker Dialogue Synthesis, Speech Editing, and Pronunciation Assessment (CAPT)

Once a synthesizer speaks clearly, matches a voice, and avoids reading markup aloud, human-grade communication depends on four higher-order capabilities: **disentangled emotional paralinguistics**, **natural multi-speaker podcast turns**, **seamless local speech editing**, and—in the reverse direction for education and vocal coaching—**automatic pronunciation and singing assessment**.

<a name="sec-6-4-1"></a>

### 6.4.1 Physical and Information-Theoretic Intuition: How Acoustic Disentanglement Keeps "Who," "What," and "How" Separate

Standard zero-shot cloning bundles timbre, intonation, emotion, and speaking rate into one acoustic prompt, entangling every factor: transferring excited intonation from a reference clip accidentally imports that stranger's voice onto your gentle customer-service persona. **Factorized representation** partitions latent speech into orthogonal drawers—**linguistic content, prosody/emotion, speaker timbre, and fine acoustic detail**—so editing the emotion drawer leaves the speaker drawer untouched.

Representative **NaturalSpeech 3** (Microsoft, `arXiv:2403.03100`) built **FACodec** using targeted supervision bottlenecks (phonemes for content, $f_0$/energy for prosody, speaker ID for timbre) reinforced by **gradient reversal layers** to suppress cross-attribute leakage, paired with factorized diffusion.

Extending this direction without dense supervision, **Vevo** (Zhang et al., ICLR 2025, `arXiv:2502.07243`) and **Vevo2** (`arXiv:2508.16332`) apply self-supervised codebook bottlenecks to disentangle content, style, and timbre for unified TTS, voice conversion, and notation-free singing (Emilia-lineage **CC-BY-NC-4.0** weights). To audit disentanglement quantitatively, compute the normalized cross-correlation Frobenius norm and linear ridge-regression $R^2$ across standardized content ($\tilde{\mathbf{Z}}_c$), prosody ($\tilde{\mathbf{Z}}_p$), and speaker ($\tilde{\mathbf{Z}}_s$) matrices:

$$\|\mathbf{R}_{ab}\|_F^{\mathrm{norm}} = \frac{1}{\sqrt{d_a d_b}}\left\|\frac{1}{N}\tilde{\mathbf{Z}}_a^\top \tilde{\mathbf{Z}}_b\right\|_F \in [0, 1], \qquad R^2(a \to b) = 1 - \frac{\|\tilde{\mathbf{Z}}_b - \tilde{\mathbf{Z}}_a \hat{\mathbf{W}}_{a\to b}\|_F^2}{\|\tilde{\mathbf{Z}}_b\|_F^2} \tag{6-19}$$

In `E06-14`, tightly coupled representations exhibit $0.3741$ mean cross-correlation norm, letting linear probes predict $R^2 = \mathbf{75.90\%}$ of prosody/timbre variance from content alone. Orthogonal factorization drops cross-subspace $R^2$ to $\mathbf{3.81\%}$ (a **$94.98\%$** leakage cut), underpinning IndexTTS 2's mix-and-match timbre-emotion cloning.

> **Audition Note (Group A: Paralinguistic Emotion Control, Shared Export Gain `0.8712`)**: Lower playback volume first. Rendered by [`generate_ch06_audio.py`](../codes/chapters/ch06/examples/generate_ch06_audio.py) with an identical four-vowel phonetic skeleton while varying only $f_0$ contour, speaking rate, spectral tilt, and $1{,}200\ \mathrm{Hz}$ low-pass breathiness, these clips **share a single export gain `0.8712`** to preserve the genuine loudness drop of low-arousal sadness:

| Listening Clip ($16\ \mathrm{kHz}$) | Duration / Rate | Base $f_0$ | RMS Loudness (dBFS) | Peak Level (dBFS) | Paralinguistic Contrast |
|---|---|---|---|---|---|
| [ch06_prosody_neutral.wav](../codes/chapters/ch06/audio/ch06_prosody_neutral.wav) | $2.40\ \mathrm{s}$ / $1.00\times$ | $148\ \mathrm{Hz}$ | $-13.869$ | $-3.567$ | Neutral baseline: gentle final declination, balanced formant brightness (centroid $1{,}743.8\ \mathrm{Hz}$) |
| [ch06_prosody_happy_high_f0.wav](../codes/chapters/ch06/audio/ch06_prosody_happy_high_f0.wav) | $1.92\ \mathrm{s}$ / $1.25\times$ | $228\ \mathrm{Hz}$ | $-11.386$ | $-1.412$ | High-arousal happy: elevated pitch, wide melodic contour, bright louder voice (centroid $1{,}748.4\ \mathrm{Hz}$) |
| [ch06_prosody_sad_slow.wav](../codes/chapters/ch06/audio/ch06_prosody_sad_slow.wav) | $3.20\ \mathrm{s}$ / $0.75\times$ | $108\ \mathrm{Hz}$ | $-17.499$ | $-5.467$ | Low-arousal sad: low flat pitch, slow pacing, 1200 Hz low-pass breathiness dropping spectral centroid to $975.4\ \mathrm{Hz}$, darker and softer |

<a name="sec-6-4-2"></a>

### 6.4.2 Multi-Speaker Dialogue and Podcast Synthesis: Turn Overlap, Floor Transfer Offset, and Cross-Turn Pitch Entrainment

Stitching isolated single-sentence TTS clips with $500\ \mathrm{ms}$ silence gaps sounds robotic within three seconds. Genuine human dialogue obeys three acoustic laws: **asymmetric Floor Transfer Offset (FTO)** (natural handoffs around $150\text{–}250\ \mathrm{ms}$, while backchannels and barge-ins produce **negative FTO overlaps**), **inline non-verbal cues** (laughter, sighs, coughs), and **cross-turn prosodic entrainment**, where Speaker 2 subtly shifts pitch and tempo toward Speaker 1's preceding turn.

Recent multi-speaker dialogue engines model full multi-turn scripts and audio history jointly inside one sequence:

- **Sesame CSM** (split-RVQ Mimi + two-level Llama AR): conditions each reply on multi-turn text and audio token history so tone and pacing flow naturally from prior dialogue context.
- **Dia / Dia2** (1.6B offline / 2B streaming Mimi decoder): natively generates `[S1]`/`[S2]` speaker switches and inline paralinguistic tags like `(laughs)` and `(sighs)` in one pass.
- **FireRedTTS-2** (`arXiv:2509.02020`): coordinates long-form podcasts and low-latency dialogue agents with a $12.5\ \mathrm{Hz}$ interleaved Dual-Transformer (90-minute 4-speaker podcasts and 48 kHz tokenizer-free **VibeVoice** `2508.19205` / **VoxCPM2** `2606.06928` are detailed in Chapter 15).

Mathematically, given turn $m$'s planned duration $D_m = N_{\mathrm{words},m} / (R_0 \cdot \gamma_m)$ and offset $\mathrm{FTO}_m$ relative to the prior main turn's end $t_{\mathrm{end}}^{\mathrm{prev}}$, turn onset and cross-speaker pitch entrainment are:

$$t_{\mathrm{start}}^{(m)} = \max\!\left(0,\; t_{\mathrm{end}}^{\mathrm{prev}} + \mathrm{FTO}_m\right), \qquad f_0^{(m),\mathrm{eff}} = (1 - \alpha_{\mathrm{ent}}) f_0^{(m),\mathrm{base}} + \alpha_{\mathrm{ent}} f_0^{(m-1),\mathrm{eff}} \quad (\mathrm{spk}_m \ne \mathrm{spk}_{m-1}) \tag{6-20}$$

Here $\mathrm{FTO}_m > 0$ marks natural pauses and $\mathrm{FTO}_m < 0$ marks backchannel or interruption overlaps; entrainment coefficient $\alpha_{\mathrm{ent}} \in [0, 0.35]$ yields warm conversational rapport without blurring speaker identities.

In `E06-15`, scheduling a four-turn podcast (S1 base $135\ \mathrm{Hz}$, S2 base $215\ \mathrm{Hz}$, $\alpha_{\mathrm{ent}} = 0.25$) with a $-700\ \mathrm{ms}$ backchannel and $-260\ \mathrm{ms}$ interruption gives $831.4\ \mathrm{ms}$ of overlap across $7{,}146.1\ \mathrm{ms}$ (**$11.63\%$**), smoothly entraining pitch to $195.0\ \mathrm{Hz}$ and $150.0\ \mathrm{Hz}$ while preserving $45\ \mathrm{Hz}$ separation.

![Figure 109: Multi-speaker dialogue and podcast FTO positive/negative overlap scheduling and cross-turn pitch entrainment](../figures_en/fig109_concept_podcast_dialogue_prosody.png)

In **Figure 109**, watch the shaded overlap bands between the two speaker tracks: stitched single-turn TTS has zero shaded overlap and stiff pitch jumps, whereas unified dialogue models exhibit natural negative-FTO overlap on backchannels and smooth interactive pitch curves.

<a name="sec-6-4-3"></a>

### 6.4.3 Zero-Shot Voice Conversion and Text-Guided Speech Editing (Vevo / Seed-VC / Step-Audio-EditX / VoiceCraft)

Studio workflows frequently require changing just two words inside a recording or swapping voice timbre and emotion while keeping an actor's exact performance rhythm:

- **Zero-shot Voice Conversion (VC)**: preserves source content and prosody while replacing timbre. **FreeVC** (`arXiv:2210.15418`) strips source timbre via a WavLM bottleneck and spectrogram resizing; **kNN-VC** (Baas et al., `arXiv:2305.18975`, MIT) provides a minimalist training-free baseline replacing WavLM Layer-6 frames with $k$-nearest target frames before HiFi-GAN; **OpenVoice** (`arXiv:2312.01479`) decouples an invertible tone-color converter for cross-lingual conversion; and **Vevo / Vevo2** (`arXiv:2502.07243`, `arXiv:2508.16332`) unify accent, style, speech, and singing imitation via self-supervised bottlenecks. **Seed-VC** (Liu, `arXiv:2411.09943`) pairs Diffusion Transformers with conditional flow matching for low-latency speech and singing VC—**critical commercial warning (`L23`)**: `Plachtaa/seed-vc` uses **`GPL-3.0` strong copyleft**, so linking or bundling it into proprietary software triggers share-alike obligations unless strictly process-isolated or replaced.
- **Text-guided and Instruction-based Speech Editing**: Strict left-to-right causal AR models cannot see acoustic context to the right of an edited span, leaving jarring pitch seams at the right boundary. **VoiceCraft** (Peng et al., `arXiv:2403.16973`; note its pretrained weights use **CPML non-commercial licensing `L24`**) resolves this via **Token Rearrangement**: splitting codec grid $\mathbf{C}_{0:T}$ into left context $\mathbf{L} = \mathbf{C}_{0:a}$, target edit span $\mathbf{E} = \mathbf{C}_{a:b}$, and right context $\mathbf{R} = \mathbf{C}_{b:T}$, then moving the edit span to the end before decoding:

$$\tilde{\mathbf{C}}_{\mathrm{VC}} = \bigl[\,\mathbf{L},\; \langle\mathrm{MASK}\rangle,\; \mathbf{R},\; \langle\mathrm{MASK}\rangle,\; \mathbf{E}_{\mathrm{new}},\; \langle\mathrm{END}\rangle\,\bigr] \tag{6-21}$$

A **purely causal AR Transformer** generating variable-length $\mathbf{E}_{\mathrm{new}}$ at the end now attends to both complete $\mathbf{L}$ and $\mathbf{R}$. Re-inserting $\mathbf{E}_{\mathrm{new}}$ back into $[\mathbf{L},\, \mathbf{E}_{\mathrm{new}},\, \mathbf{R}]$ leaves unedited spans bit-exact (`E06-16` verifies bidirectional visibility and lossless round-trip on a 10-frame grid).

Follow-up editors extend boundary smoothness and expressive control. **FluentEditor / FluentEditor2** (`arXiv:2309.11725`, `arXiv:2410.03719`) explicitly enforce multi-scale acoustic and global prosody consistency across edit seams, while **SSR-Speech** (`arXiv:2409.07556`) adds inference-time CFG and an embedded watermarking codec for provenance tracking (see Chapter 16).

For high-level paralinguistic editing, **Step-Audio-EditX** (Yan et al., `arXiv:2511.03601`, **Apache-2.0**) trains a 3B audio LLM with large-margin synthetic RL to iteratively edit emotion, speaking style, pace, and vocal bursts from natural-language prompts without external style embeddings. Singing synthesis (**DiffSinger** `2105.02446`) and full-song models (**YuE2**, **ACE-Step 1.5**) live in Chapter 8.

<a name="sec-6-4-4"></a>

### 6.4.4 [★★ Advanced] Computer-Assisted Pronunciation Training (CAPT): Segmentation-Free CTC-GOP, Diagnostic LLMs, and Singing Assessment

> **ASR↔TTS Closed-Loop Bridge & Advanced Scope**: Algorithmically, pronunciation scoring is a **forced-alignment diagnostic** built directly on the CTC forward–backward lattice from [Chapter 5 §§5.1–5.2](05_asr-translation-speaker.md#sec-5-1). Placing it at the close of Chapter 6 unites human learner coaching and automated TTS pronunciation/polyphone verification under the exact same acoustic metric; on a first pass through core TTS engineering, skip straight to §6.5.

The mirror task of speech generation is **grading how accurately a learner pronounced an utterance**. Classical **Goodness of Pronunciation (GOP)** relies on an HMM or forced aligner to carve learner speech into hard phoneme boundaries $[t_1, t_2)$, then computes the mean log-posterior margin of target phoneme $p$ against the best competing phoneme per frame:

$$\mathrm{GOP}_{\mathrm{FA}}(p;\, t_1, t_2) = \frac{1}{t_2 - t_1}\sum_{t=t_1}^{t_2-1}\left(\ln P(p \mid \mathbf{x}_t) - \max_{q \in \mathcal{V}} \ln P(q \mid \mathbf{x}_t)\right) \le 0 \tag{6-22}$$

#### 1. Forced-Alignment Pitfalls and Zero-Skip Derivation of Segmentation-Free CTC-GOP (`GOP-SF`)

Eq. (6-22) has a fatal flaw: **forced-alignment boundaries $[t_1, t_2)$ drift most severely precisely when a learner mispronounces or varies tempo**. Shifting a window by just one or two frames contaminates a correctly spoken phoneme with neighbor frames, crashing $\mathrm{GOP}_{\mathrm{FA}}$ into a false failure. Moreover, modern CTC encoders emit spiky posteriors dominated by blanks $\varnothing$, rendering classical frame averaging unreliable.

Cao et al. (IEEE TASLP 2025, `arXiv:2507.16838`) proposed **Segmentation-Free GOP (`GOP-SF`)**, eliminating hard boundaries altogether. Using Chapter 0's blank-interleaved sequence $\mathbf{y}' = (\varnothing, y_0, \varnothing, \dots, y_{U-1}, \varnothing)$ (length $S = 2U+1$) and log-emissions $\ell_{t, k} = \ln P(k \mid \mathbf{x}_t)$, define log-space forward variables $\alpha_t(s)$ and emission-excluding backward variables $\beta_t(s)$ (out-of-bounds states evaluate to $-\infty$, never log-space $0 = \ln 1$):

$$\begin{aligned}
\alpha_t(s) &= \ell_{t, y'_s} + \mathrm{logsumexp}\!\Bigl(\alpha_{t-1}(s),\; \alpha_{t-1}(s-1),\; a_{t-1}^{\mathrm{skip}}(s)\Bigr), \\
\beta_t(s) &= \mathrm{logsumexp}\!\Bigl(\beta_{t+1}(s) + \ell_{t+1, y'_s},\; \beta_{t+1}(s+1) + \ell_{t+1, y'_{s+1}},\; b_{t+1}^{\mathrm{skip}}(s)\Bigr), \\
a_{t-1}^{\mathrm{skip}}(s) &= \begin{cases}
\alpha_{t-1}(s-2), & \text{if } s \ge 2 \wedge y'_s \ne \varnothing \wedge y'_s \ne y'_{s-2}, \\
-\infty, & \text{otherwise},
\end{cases} \\
b_{t+1}^{\mathrm{skip}}(s) &= \begin{cases}
\beta_{t+1}(s+2) + \ell_{t+1, y'_{s+2}}, & \text{if } s \le S-3 \wedge y'_{s+2} \ne \varnothing \wedge y'_{s+2} \ne y'_s, \\
-\infty, & \text{otherwise}.
\end{cases}
\end{aligned} \tag{6-23}$$

At every frame $t \in \{0, \dots, T-1\}$, state occupancies satisfy exact normalization $\sum_{s=0}^{S-1}\exp(\alpha_t(s) + \beta_t(s) - \ln P_{\mathrm{CTC}}(\mathbf{y}\mid \mathbf{X})) = 1$, where $\ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) = \mathrm{logsumexp}(\alpha_{T-1}(S-1), \alpha_{T-1}(S-2))$ marginalizes over **all valid alignments** without locking any frame boundary.

To score slot $u$ in canonical sequence $\mathbf{y} = (y_0, \dots, y_{U-1})$, substitute slot $u$ with every competing non-blank phoneme $q \in \mathcal{V}$ to form $\mathbf{y}_{u \leftarrow q}$, evaluate each exact CTC marginal $P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X})$, and define **segmentation-free `GOP-SF`** (and its max-competitor variant `GOP-SF-max`):

$$\begin{aligned}
&\mathrm{GOP}_{\mathrm{SF}}(u;\, \mathbf{y}, \mathbf{X}) = \ln \frac{P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X})}{\sum_{q \in \mathcal{V}} P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X})} \\
&\qquad = \ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) - \mathrm{logsumexp}_{q \in \mathcal{V}}\!\left(\ln P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X})\right) \le 0, \\
&\mathrm{GOP}_{\mathrm{SF\text{-}max}}(u;\, \mathbf{y}, \mathbf{X}) = \ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) - \max_{q \in \mathcal{V}} \ln P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X}) \le 0
\end{aligned} \tag{6-24}$$

**Degenerate-limit and falsifiable checks**:

1. **Strict non-positivity**: Because $q = y_u$ appears inside the denominator sum, $\mathrm{GOP}_{\mathrm{SF}} \le 0$ always holds, with values closer to $0$ indicating cleaner pronunciation.
2. **Automatic substitution diagnosis**: The winning competitor $q^* = \arg\max_q \ln P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X})$ directly identifies which phoneme the learner substituted.
3. **Boundary-shift immunity**: Whether phoneme $y_u$ arrives early, stretches, or shifts late, monotonic CTC path summation automatically tracks its true location, eliminating alignment-drift false alarms.

**Minimal 6-frame verification (`E06-17`)**: Over 4 phonemes (1:`/k/`, 2:`/ae/`, 3:`/t/`, 4:`/e/`) plus blank 0, target `/k/ /ae/ /t/`, $T=6$ frames:

- **Case A (aligned canonical)**: forward-backward occupancy sum error is $2.22 \times 10^{-16}$; vowel `/ae/` scores $\mathrm{GOP}_{\mathrm{FA}} = 0.0$ and $\mathrm{GOP}_{\mathrm{SF}} = \mathbf{-0.01029}$.
- **Case B (substitution error: `/ae/` spoken as `/e/`)**: $\mathrm{GOP}_{\mathrm{SF}}$ plunges to **$\mathbf{-4.7633}$** and pinpoints substitute phoneme 4 (`/e/`).
- **Case C (correct phonemes, `/k/` stretched 1 frame shifting `/ae/` to `[3, 4]`)**: using stale window `[2, 4)` crashes classical $\mathrm{GOP}_{\mathrm{FA}}$ from $0.0$ to **$\mathbf{-1.5102}$** (false alarm), while segmentation-free $\mathrm{GOP}_{\mathrm{SF}}$ holds rock-steady at **$\mathbf{-0.00994}$**.

![Figure 34: Comparison of forced-alignment GOP and segmentation-free CTC-GOP across canonical, substituted, and boundary-shifted speech](../figures_en/fig34_ch06_capt_gop_scoring.png)

In **Figure 34**, the left panel maps framewise phoneme posteriors and mispronunciation hotspots, while the right panel contrasts per-phoneme GOP scores: a $+1$-frame alignment shift drives classical $\mathrm{GOP}_{\mathrm{FA}}$ into false rejections on correct phonemes, whereas marginalized `GOP-SF` stays anchored near zero.

#### 2. Zero-Shot Diagnostic LLMs (`TextPA`) and Automatic Singing Quality Assessment (`VocalCritic` / `VocalVerse`)

Scalar GOP scores tell students a phoneme lost points, not whether tongue height or breath support caused the error. Recent CAPT and automatic singing quality assessment (SQA) systems therefore target **interpretable multi-dimensional feedback**:

- **Zero-shot diagnostic pronunciation `TextPA`** (Chen et al., `arXiv:2509.14187`): translates acoustic and phonetic statistics into structured textual evidence for an LLM, outputting accuracy/fluency scores plus natural-language corrective coaching with zero fine-tuning.
- **Multi-dimensional singing assessment**: A 30-year SQA survey (`arXiv:2601.12153`) stresses decoupling lyric clarity from pitch accuracy, vibrato, runs, and breath control. **`VocalCritic`** (`arXiv:2512.02523`) fine-tunes an audio LM for multi-axis critiques (melody, phrasing, lyrics, tone); **`Sing-MD` and `VocalVerse`** (`arXiv:2512.06999`) provide reference-free multi-dimensional scoring using hierarchical perceptual ranking to curb full-song memory growth.
- **Perceptual gap warning**: Frontier multimodal LLMs score near-perfectly on symbolic MIDI/scores yet still degrade noticeably when judging fine pitch intervals and vocal technique directly from raw singing waveforms. Educational products should couple LLM judges with DSP pitch trackers or `GOP-SF` acoustic evidence rather than relying on black-box scoring alone.

<a name="sec-6-4-5"></a>

### 6.4.5 Failure Boundary

> **Failure Boundary**: Attribute factorization without adversarial or mutual-information penalties still leaks speaker timbre during cross-gender or extreme-emotion transfer. Multi-speaker podcast synthesis drifts in speaker identity beyond $10\text{–}15$ minutes without long-context anchors. Meanwhile, segmentation-free `GOP-SF` eliminates boundary drift at a cost linear in vocabulary size $|\mathcal{V}|$ per slot, requiring Top-$K$ competitor pruning or lattice reuse on long utterances to meet interactive latency budgets.

---

<a name="sec-6-5"></a>

## 6.5 TTS Failure Modes, Reward Signal Interfaces (Zero RL Derivation), and 18 Exercises (E06-01 to E06-18)

<a name="sec-6-5-1"></a>

### 6.5.1 Production TTS Failure Modes and Reward Signal Interfaces (Zero RL Formula Derivation)

Supervised training (next-token cross-entropy or flow-matching MSE) teaches local distribution averages, not utterance-level intelligibility, tongue-twister stability, or human naturalness. Flagship systems—including CosyVoice 3 (`2505.17589`), IndexTTS 2.5 (`2601.03888`), Seed-TTS (`2406.02430`), and OpenAudio S1—therefore follow pretraining with RL or differentiable reward alignment (such as DiffRO `arXiv:2507.05911`, GRPO, and GSPO).

To keep chapter responsibilities cleanly separated, this chapter **omits RL objectives, policy gradients, and differentiable relaxation derivations** (all algorithms and code live in Chapter 11 §11.4 and Appendix C §21.1). Instead, we specify the **four verifiable reward interfaces TTS exposes upstream** and the **single-metric reward-hacking trap** engineers must guard against:

| TTS Production Failure | Audible Symptom | Scalar Interface Exposed to Chapter 11 RL | Reward-Hacking Counterexample Under Single-Metric Over-Optimization |
|---|---|---|---|
| **Word skipping / swallowing** | Missing content words or digits | Intelligibility $r_{\mathrm{intel}} = \mathrm{clip}(1 - \mathrm{WER}, 0, 1)$ | Chasing minimal WER yields slow robotic spelling-bee delivery stripped of natural coarticulation and emotion |
| **Timbre drift / clone failure** | Voice morphs mid-sentence | Speaker similarity $r_{\mathrm{sim}} = \mathrm{clip}(\mathrm{SIM\text{-}o}, 0, 1)$ | Chasing maximal `SIM-o` copies reference background noise and monotone prosody at the expense of expressivity |
| **Duration runaway** | Rushed or drawling pace; dubbing desync | Duration adherence $r_{\mathrm{dur}} = \exp(-2\lvert\ln(D_{\mathrm{gen}}/D_{\mathrm{ref}})\rvert)$ | Rigid duration locks delete necessary breath pauses, making long sentences sound breathless |
| **Repetition loops / tail hum** | Stuttering or endless trailing drone | Stability $r_{\mathrm{stab}} = \exp(-0.75\, N_{\mathrm{loop}})$ | Heavy repetition penalties censor valid reduplications, tongue twisters, and laughter (e.g., `"ha-ha-ha"`) |

Aggregating the four normalized rewards via convex weights $\mathbf{w} = (w_1, w_2, w_3, w_4)$ ($\sum w_j = 1$) into $R_{\mathrm{TTS}} = \sum_{j=1}^{4} w_j r_j$, experiment `E06-18` reproduces a textbook reward-hacking failure:

- **Balanced healthy candidate** (`WER=1.5%`, `SIM-o=0.78`, duration ratio `1.03`, zero loops): scores $\mathbf{0.9186}$ under balanced weights $(0.45, 0.30, 0.15, 0.10)$.
- **Robotic-spelling hacker candidate**: stretches duration $1.65\times$ and collapses timbre to `SIM-o=0.35` to shave `WER=0.5%`. Balanced weights correctly penalize it to $0.7078$, yet WER-heavy weights $(0.90, 0.04, 0.03, 0.03)$ award it a deceptive **$\mathbf{0.9505}$**—opening a **$\mathbf{0.6005}$ hacking gap** above its worst component ($0.35$).

Reward interfaces handed to Chapter 11 §11.4 policy optimizers must therefore report **minimum-component guards and anti-hacking constraints** alongside scalar totals so reducing `test-hard` CER never sacrifices natural voice quality.

<a name="sec-6-5-2"></a>

### 6.5.2 Master Table of Falsifiable One-Sentence Failure Boundaries

Before running the 18 zero-GPU exercises, review this quick-reference audit of all five core mechanisms in Chapter 6:

| Mechanism Module | Operating Premise | Falsifiable One-Sentence Failure Boundary | Engineering Remedy / Alternative |
|---|---|---|---|
| **High-Rate In-Context AR TTS** | Long offline synthesis with clean prompt & exact transcript | At $75\ \mathrm{Hz}$ with a $5\ \mathrm{s}$ prompt, prefix overhead exceeds $54\%$, and reference noise or transcript typos copy directly into output | Drop to $12.5\ \mathrm{Hz}$ codecs (Qwen3-TTS) or switch to global speaker prefixes (Spark-TTS / MiniMax) |
| **OT-CFM + Sway Sampling** | Parallel Mel/latent synthesis with sharp early ($\tau \approx 0$) curvature | When target curvature concentrates near $\tau \to 1$ or $s < -1$, negative Sway amplifies late truncation error or reverses time | Use 2nd-order Midpoint + valid $s \in [-1, 0]$, or apply few-step flow distillation (Chapter 12) |
| **Classifier-Free Guidance (CFG)** | Ambiguous conditioning with 2-pass budget or distilled CFG | Above $w_{\mathrm{cfg}} > 3.5$ ($\alpha_{\mathrm{cfg}} > 2.5$), formant extrapolation overshoots bounds, triggering clipping and metallic glare | Lock $w_{\mathrm{cfg}} \in [2.0, 3.0]$, use multi-condition CFG (MegaTTS 3), or CFG-free distillation |
| **Pre-TTS Hygiene & `g2pW`** | Open-domain live LLM-to-TTS voice assistants | Raw Markdown/URLs induce literal spelling and entropy spikes; unmasked G2P predicts phonetically illegal syllables in rare contexts | Enforce `forbidden_tokens` masking + NSW normalization + candidate-masked `g2pW` and inline phoneme inpainting |
| **Forced-Alignment GOP vs. `GOP-SF`** | Automated pronunciation training and vocal scoring | Even a $1\text{–}2$ frame alignment shift crashes classical $\mathrm{GOP}_{\mathrm{FA}}$ into false alarms; unpruned `GOP-SF` scales linearly with $\lvert\mathcal{V}\rvert$ | Deploy segmentation-free `GOP-SF` with Top-$K$ competitor pruning, paired with diagnostic prompts (`TextPA` / `VocalCritic`) |

<a name="sec-6-5-3"></a>

### 6.5.3 18 Zero-GPU Exercises (E06-01 to E06-18)

All 18 exercises provide deterministic, pure-NumPy, zero-GPU verification via [`chapter06_experiments.py`](../codes/chapters/ch06/chapter06_experiments.py), backed by kernels [`tts_align_prosody.py`](../codes/chapters/ch06/core/tts_align_prosody.py) and [`tts_flow_g2p.py`](../codes/chapters/ch06/core/tts_flow_g2p.py) and audio suite [`generate_ch06_audio.py`](../codes/chapters/ch06/examples/generate_ch06_audio.py). Run the following from the repository root to reproduce all 18 results and verify all 6 WAVs in under $0.3\ \mathrm{s}$:

```bash
.venv/bin/python -m codes.chapters.ch06.chapter06_experiments
.venv/bin/python -m codes.chapters.ch06.examples.generate_ch06_audio --check
```

The table below organizes all $18$ exercises into two tiers aligned with the chapter sections:

| Tier | Exercise IDs | Core Topics | Sections |
|---|---|---|---|
| **Core & Foundational Exercises** | [E06-01](#e06-01)–[E06-13](#e06-13) | AR entropy/alignment probes, prompt budgets & TTFA, OT-CFM/Sway/CFG, MaskGCT & pre-TTS hygiene/G2P | §§6.1–6.3 |
| **★ Advanced & Frontier Exercises** | [E06-14](#e06-14)–[E06-18](#e06-18) | Factorized orthogonality, podcast pitch entrainment, VoiceCraft editing, segmentation-free `GOP-SF` & reward interfaces | §§6.4–6.5 |

<a id="e06-01"></a>

#### E06-01: AR TTS Stepwise Entropy Spikes, Loop Collapse, and Repetition-Aware Sampling

**Problem**: On a 12-step AR TTS rollout over vocabulary $V = 16$, steps $0\text{–}3$ decode cleanly (top probability $0.72$), step $4$ suffers alignment slip (top probability $0.14$), and steps $5\text{–}11$ lock into a 2-cycle loop `(5, 6)` (top probability $0.96$). Using Eqs. (6-4) and (6-6): (1) compute $\ln V$, representative step entropies, and flagged steps; (2) quantify repetition-aware hard masking on twice-repeated token `1`.

**Reference Answer**: Evaluating stepwise Shannon entropy and repetition-aware logit masking:

- **Three-regime entropy signature**: Maximum entropy is $\ln 16 = 2.7726\ \mathrm{nats}$. Healthy step $0$ sits at $1.3512\ \mathrm{nats}$; step $4$ spikes to $2.7339\ \mathrm{nats}$ ($98.6\%$ of $\ln V$), flagging spike step `[4]`; step $8$ collapses to $0.2763\ \mathrm{nats}$ under 2-gram cycling, flagging high-confidence loop steps `[8, 9, 10, 11]`.
- **Repetition-aware masking**: On tail `[3, 1, 1]` with $M_{\max} = 2$ and $\lambda_{\mathrm{rep}} = 1.5$, hard masking zeroes token `1`'s probability from $0.7305$ to exact $0.0$.

Engineering takeaway: Stepwise entropy captures both high-entropy alignment drift and low-entropy loop collapse, providing an ultra-cheap runtime monitor for early abort and resampling.

<a id="e06-02"></a>

#### E06-02: Cross-Attention Monotonicity, Word-Skip, and Stutter Probes

**Problem**: On $12 \times 6$ audio-to-text attention matrices, construct three cases: clean monotonic reading, skipping tokens `[2, 3]` (jumping from token $1$ to $4$ at step $5$), and stalling on token $2$ for $6$ frames. Using Eq. (6-5), compute diagonal focus, skipped indices, jump steps, and stall steps.

**Reference Answer**: Computing expected cursor position $\mu_t$, velocity $\Delta\mu_t$, and column coverage:

- **Clean reading**: Diagonal focus reaches $0.9026$ with empty skipped indices `[]` and steady forward cursor motion.
- **Word-skip failure**: Column coverage flags skipped tokens `[2, 3]`, while cursor velocity spikes at jump step `[5]`.
- **Stutter/stall failure**: Near-zero cursor velocity flags stall steps `[5, 6, 7, 8]`, pulling diagonal focus down to $0.7250$.

Engineering takeaway: Attention-cursor probes detect both skipped words and sustained stalls in milliseconds without invoking an external ASR verifier.

<a id="e06-03"></a>

#### E06-03: In-Context Continuation Versus Global Speaker Prefix Arithmetic

**Problem**: Given $15$ prompt text tokens, $20$ target text tokens, $5.0\ \mathrm{s}$ prompt audio, and $4.0\ \mathrm{s}$ target audio, apply Eqs. (6-1)–(6-3) to compute: (1) concatenated total steps at $75\ \mathrm{Hz}$, $25\ \mathrm{Hz}$, and $12.5\ \mathrm{Hz}$, plus the $75\ \mathrm{Hz}$ prompt ratio and $75$-to-$12.5\ \mathrm{Hz}$ speedup; (2) step count and quadratic attention savings from a $32$-token global speaker prefix at $12.5\ \mathrm{Hz}$.

**Reference Answer**: Converting durations into discrete frame counts and summing sequence lengths:

- **Frame-rate reduction**: Total concatenated steps equal $15 + 20 + 375 + 300 = 710$ at $75\ \mathrm{Hz}$ ($54.93\%$ prompt overhead), $260$ at $25\ \mathrm{Hz}$, and $15 + 20 + 62 + 50 = 147$ at $12.5\ \mathrm{Hz}$—a $4.83\times$ sequence compression.
- **Global speaker prefix**: Replacing the acoustic prompt with $32$ fixed speaker tokens cuts $12.5\ \mathrm{Hz}$ steps from $147$ to $32 + 20 + 50 = 102$, reducing quadratic attention by $1 - (102/147)^2 = 51.85\%$.

Engineering takeaway: Low-frame-rate codecs and fixed-length speaker prefixes cut prefill waste in half, boosting high-concurrency zero-shot cloning throughput.

<a id="e06-04"></a>

#### E06-04: Streaming TTS Time-to-First-Audio (TTFA) Waterfall

**Problem**: Apply Eq. (6-7) to compute and compare end-to-end TTFA across four regimes: Qwen3-TTS-12Hz ($1$ text token at $40\ \mathrm{tps}$, $1\times 48\ \mathrm{ms}$ LM, $24\ \mathrm{ms}$ decode); FireRedTTS-2 ($2$ tokens, $2\times 30\ \mathrm{ms}$, $22\ \mathrm{ms}$ decode, $8\ \mathrm{ms}$ OLA); CosyVoice 2/3 ($2$ tokens, $(5+3)\times 7.5\ \mathrm{ms}$, $30\ \mathrm{ms}$ decode, $10\ \mathrm{ms}$ OLA); offline NAR ($24$ tokens at $30\ \mathrm{tps}$ plus $260\ \mathrm{ms}$ solve).

**Reference Answer**: Summing text wait, LM generation, acoustic decode, and OLA budgets:

- **Streaming leaders**: Qwen3-TTS-12Hz totals $25 + 48 + 24 + 0 = 97.0\ \mathrm{ms}$; FireRedTTS-2 totals $50 + 60 + 22 + 8 = 140.0\ \mathrm{ms}$; CosyVoice 2/3 totals $50 + 60 + 30 + 10 = 150.0\ \mathrm{ms}$.
- **Offline NAR bottleneck**: Waiting for $24$ full-sentence text tokens alone takes $800.0\ \mathrm{ms}$, pushing total TTFA to $1{,}060.0\ \mathrm{ms}$—$10.93\times$ slower than Qwen3-TTS-12Hz.

Engineering takeaway: Algorithmic text and lookahead buffering—not vocoder FLOPs—usually dominate live TTFA, making chunk-1 causal architectures essential for voice agents.

<a id="e06-05"></a>

#### E06-05: Masked OT-CFM Straight Path and Speech-Infilling Gradient Check

**Problem**: On a 4-frame, 2D feature sequence with infilling mask $[0, 0, 1, 1]$ ($\sigma_{\min} = 10^{-4}$), frame 2 has $\mathbf{x}_0 = [0.2, -0.6]^\top$ and $\mathbf{x}_1 = [1.4, 0.8]^\top$. Using Eqs. (6-9) and (6-10): (1) compute $\psi_{0.5}$ and exact velocity $\mathbf{u}$ on frame 2; (2) evaluate masked loss and prompt-perturbation invariance; (3) check active analytic gradient against central finite differences.

**Reference Answer**: Evaluating the linear OT conditional path and masked MSE objective:

- **Path and velocity**: At $\tau = 0.5$, $\psi_{0.5} = [0.80001, 0.09997]^\top$ with constant velocity $\mathbf{u} = [1.20002, 1.39994]^\top$.
- **Prompt invariance**: Masked loss equals $0.024993$. Perturbing prompt-frame predictions to $-100.0$ causes exact $0.0$ loss change because prompt entries carry zero mask weight.
- **Gradient check**: At active coordinate $(2, 0)$, analytic and central finite-difference gradients ($\epsilon = 10^{-6}$) agree to $3.24 \times 10^{-12}$.

Engineering takeaway: Masked OT-CFM combines straight transport trajectories with zero-waste prompt conditioning, focusing all training capacity strictly on target frames.

<a id="e06-06"></a>

#### E06-06: Euler Versus Midpoint Order and Iso-NFE Audit on Curved 2D Formant Flow

**Problem**: Integrate a curved 4-vowel GMM marginal OT-CFM velocity field (Eqs. (6-11) and (6-12)) with Euler and RK2 Midpoint over $N \in \{8, 16, 32\}$ steps against a $1{,}024$-step reference. Compute: (1) endpoint RMSEs and empirical convergence orders from $N = 16 \to 32$; (2) iso-compute accuracy at $\mathrm{NFE} = 32$ (under 2-pass CFG) comparing $N = 8$ Midpoint to $N = 16$ Euler.

**Reference Answer**: Comparing endpoint root-mean-square errors across step counts:

- **First-order Euler**: RMSEs decrease as $0.135961$ ($N=8$), $0.070153$ ($N=16$), and $0.035787$ ($N=32$), yielding empirical order $\log_2(0.070153 / 0.035787) = 0.971$.
- **Second-order Midpoint**: RMSEs drop sharply to $0.005540$, $0.001456$, and $0.000373$, confirming empirical order $1.965$.
- **Iso-NFE advantage**: With 2-pass CFG, $N = 8$ Midpoint costs $8 \times 2 \times 2 = 32$ NFEs—matching $N = 16$ Euler—yet achieves $12.66\times$ lower error ($0.005540$ vs. $0.070153$).

Engineering takeaway: Real multi-modal speech marginal flows are curved; at low NFE budgets, second-order Midpoint vastly outperforms first-order Euler at identical compute.

<a id="e06-07"></a>

#### E06-07: F5-TTS Sway Sampling ($s = -1.0$) Grid Density and Low-NFE Gain

**Problem**: Compare an $N = 8$ uniform grid against Eq. (6-13) Sway Sampling ($s = -1.0$). Compute: (1) tightening of first flow step $\tau_1$; (2) fraction of interior nodes inside the early bifurcation window $\tau < 0.30$; (3) 8-step Euler mean endpoint error and reduction across $32$ samples on a wide 4-mode formant field.

**Reference Answer**: Substituting $s = -1.0$ into $f_{\mathrm{sway}}(u; -1) = 1 - \cos(\pi u / 2)$:

- **Early grid packing**: The first step tightens from $0.125$ to $1 - \cos(\pi/16) = 0.01921$. Interior points below $\tau = 0.30$ double from $2/7 = 28.57\%$ (uniform) to $4/7 = 57.14\%$ (Sway).
- **Zero-NFE accuracy gain**: Mean 8-step Euler error drops from $0.36503$ to $0.33934$, cutting discretization error by $7.04\%$ with no added model calls.

Engineering takeaway: Phoneme identity and coarse alignment bifurcate early in flow time; Sway Sampling concentrates steps where curvature peaks at zero compute overhead.

<a id="e06-08"></a>

#### E06-08: CFG Guidance Sweep and MegaTTS 3 Multi-Condition CFG

**Problem**: (1) Sweep $w_{\mathrm{cfg}} \in \{0, 1, 2, 3, 5, 8\}$ on a blurry-conditional 2D formant flow (Eq. (6-15)), reporting target distance, radial overshoot, energy gain, and clipping fraction. (2) Given $\mathbf{v}(\varnothing,\varnothing) = [0.2, -0.1]^\top$, $\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\varnothing) = [1.0, -0.4]^\top$, and $\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\mathbf{c}_{\mathrm{spk}}) = [1.3, -0.9]^\top$, evaluate Eq. (6-16) at $w_{\mathrm{txt}} = 2.0, w_{\mathrm{spk}} = 3.0$.

**Reference Answer**: Tracing the U-shaped CFG accuracy curve and decoupled multi-condition update:

- **U-shaped error & overshoot**: Distance starts high at $w_{\mathrm{cfg}} = 0$ ($2.6406$) and $w_{\mathrm{cfg}} = 1$ ($0.1933$), hits its sweet spot at $w_{\mathrm{cfg}} = 2$ ($0.0179$), rebounds at $w_{\mathrm{cfg}} = 3$ ($0.1434$, overshoot $0.1427$), and degrades severely at $w_{\mathrm{cfg}} = 8$ (distance $0.4990$, overshoot $0.4980$, energy $+2.58\ \mathrm{dB}$, $47.06\%$ clipping).
- **Multi-condition velocity**: $\tilde{\mathbf{v}} = [0.2, -0.1]^\top + 2.0[0.8, -0.3]^\top + 3.0[0.3, -0.5]^\top = [2.7, -2.2]^\top$.

Engineering takeaway: Production TTS should hold $w_{\mathrm{cfg}} \in [2.0, 3.0]$ to avoid metallic clipping, adopting multi-condition CFG whenever text clarity and speaker timbre need separate control.

<a id="e06-09"></a>

#### E06-09: MaskGCT Cosine Iterative Unmasking Schedule

**Problem**: On a length-$100$ parallel masked speech sequence decoded in $R = 8$ rounds (bridging to Chapter 15), compute remaining masked counts and tokens unmasked per round under cosine ($\cos(\pi r / 2R)$) versus linear schedules, contrasting the first two rounds against the final two rounds.

**Reference Answer**: Stepping through all $8$ parallel unmasking iterations:

- **Cosine schedule**: Remaining masked tokens follow `[100, 98, 92, 83, 71, 56, 38, 20, 0]`, unmasking `[2, 6, 9, 12, 15, 18, 18, 20]` tokens per round.
- **Asymmetry vs. linear**: Linear scheduling unmasks nearly uniformly (`[12, 13, 13, 12, 12, 13, 13, 12]`), whereas cosine commits only $8$ high-confidence skeleton tokens in rounds 1–2 and fills $38$ detail tokens in parallel during rounds 7–8.

Engineering takeaway: Cosine unmasking avoids committing conflicting acoustic tokens early while ambiguity is high, accelerating once global prosodic context stabilizes.

<a id="e06-10"></a>

#### E06-10: End-to-End Pre-TTS Text Hygiene Sanitizer Audit

**Problem**: Pass a realistic Markdown LLM output containing headings, bold markup, version `v2.5`, date `2026-12-07`, two currencies, percentage `15.5%`, a Markdown table, a bare URL, and a Python code block through the pre-TTS hygiene sanitizer. Report raw versus residual non-speakable symbols, reduction ratio, and detected pattern counts.

**Reference Answer**: Stripping visual markup and expanding non-standard words cleanly:

- **Zero residual visual glyphs**: All $23$ non-speakable visual symbols drop strictly to $0$, achieving a $100\%$ ($1.0$) elimination ratio.
- **Category breakdown**: The sanitizer detects and normalizes $1$ code block, $1$ bare URL, $1$ date, $2$ currencies, $1$ percentage, $1$ version string, and $3$ Markdown structural lines, yielding clean spoken wording throughout.

Engineering takeaway: Feeding raw LLM Markdown directly into TTS provokes literal punctuation spelling and alignment spikes; a deterministic pre-TTS hygiene layer is mandatory in voice assistants.

<a id="e06-11"></a>

#### E06-11: Decoding-Time `forbidden_tokens` Masking and Exact Renormalization

**Problem**: A 6-token vocabulary holds two spoken words (index $0$ *nǐhǎo*, index $1$ *shìjiè*) and four Markdown symbols (`**`, `#`, ```` ``` ````, `|`, indices $2\text{–}5$) with logits $[2.4, 1.8, 3.1, 1.5, 0.9, 1.2]$ at temperature $1.0$. Apply Eq. (6-17) to mask indices $2\text{–}5$ to $-\infty$, reporting forbidden mass before/after, token $0$'s probability jump, and renormalization identity error.

**Reference Answer**: Comparing raw Softmax against masked conditional renormalization:

- **Before masking**: The four Markdown symbols capture $65.532\%$ ($0.65532$) of total probability mass, suppressing spoken token $0$ to $22.255\%$ ($0.22255$).
- **After masking**: Forbidden mass drops strictly to $0.0$, and token $0$ scales up via $0.22255 / (1 - 0.65532)$ to $64.566\%$ ($0.64566$), matching the analytical identity to $2.22 \times 10^{-16}$.

Engineering takeaway: Masking unpronounceable tokens at the logits layer preserves exact conditional probabilities and guides the LLM toward naturally speakable phrasing rather than patching broken text post hoc.

<a id="e06-12"></a>

#### E06-12: Contextual Polyphone Disambiguation and `g2pW` Candidate-Masked Softmax

**Problem**: (1) Resolve all $10$ contextual polyphones across a Mandarin benchmark sentence exercising *xíng/háng*, *zhòng/chóng*, *zhǎng/cháng*, and *yuè/lè*. (2) Given 6-class phoneme logits $[-0.5, 1.4, 2.2, 0.3, 3.6, -1.0]$ where only indices `{1, 2}` (*xíng*, *háng*) are valid candidates, compare unconstrained Softmax against Eq. (6-18) candidate-masked Softmax.

**Reference Answer**: Checking both contextual dictionary resolution and candidate-set masking:

- **Contextual accuracy**: All $10$ polyphone instances resolve correctly—four *xíng/háng* readings (*háng, háng, xíng, xíng*), two *zhòng/chóng* (*zhòng, chóng*), two *zhǎng/cháng* (*zhǎng, cháng*), and two *yuè/lè* (*yuè, lè*).
- **Candidate masking**: Unconstrained Softmax puts $74.85\%$ mass on phonetically impossible readings and wrongly selects index `4`. Masking via Eq. (6-18) zeroes illegal mass (`0.0`) and accurately selects index `2` (*háng*).

Engineering takeaway: Restricting G2P Softmax support to legal lexicon candidates eliminates out-of-dictionary hallucinated pronunciations in rare contexts.

<a id="e06-13"></a>

#### E06-13: Hybrid Inline Pinyin Inpainting for Unseen Proper Nouns

**Problem**: An unseen company-name utterance (*Welcome to Chóngqīng Tech and Zhǎnglín Studio*) defaults to high-frequency priors *zhòng* and *cháng*. Demonstrate inline pinyin overrides `[chóng]` and `[zhǎng]`, verifying both the $2$ pronunciation fixes and lossless display-text preservation.

**Reference Answer**: Stripping inline pronunciation brackets while binding target readings to their host characters:

- **Default error vs. inline override**: Default priors mispronounce both brand names as *zhòng* and *cháng*. Inline tags trigger $2$ overrides, cleanly resolving *chóng* and *zhǎng*.
- **Display preservation**: Stripping the inline tags reproduces the exact original display string verbatim, decoupling screen captions from acoustic overrides.

Engineering takeaway: Because even ideal G2P models cannot infer arbitrary brand-name readings, inline phoneme inpainting provides instant, retraining-free production hotfixes.

<a id="e06-14"></a>

#### E06-14: ★ NaturalSpeech 3 Attribute Factorization Orthogonality Probe

**Problem**: On $N = 128$ samples of 6D content, 4D prosody, and 4D timbre embeddings, contrast independent disentangled latents against a coupled baseline (prosody mixing $0.75$ content, timbre mixing $0.80$ content). Using Eq. (6-19), report mean normalized cross-correlation Frobenius norm, mean linear ridge $R^2$, and leakage reduction.

**Reference Answer**: Standardizing each attribute subspace and running pairwise linear probes:

- **Coupled baseline**: Mean cross-correlation Frobenius norm reaches $0.3741$ with mean linear leakage $R^2 = 0.7590$, meaning timbre edits inevitably distort lexical content or prosody.
- **Disentangled factorization**: Frobenius norm drops to $0.0827$ and mean $R^2$ plunges to $0.0381$—a $94.98\%$ reduction in linear cross-attribute leakage.

Engineering takeaway: Independent zero-shot control over timbre and emotion depends on enforcing near-orthogonal acoustic subspaces during codec factorization.

<a id="e06-15"></a>

#### E06-15: ★ Multi-Speaker Podcast Turn Overlap and Cross-Turn Pitch Entrainment

**Problem**: Schedule a 4-turn two-speaker podcast (`S1` base $135.0\ \mathrm{Hz}$, `S2` base $215.0\ \mathrm{Hz}$, $2.8\ \mathrm{wps}$, entrainment $\alpha_{\mathrm{ent}} = 0.25$) featuring an embedded `S2` backchannel ($\mathrm{FTO} = -700\ \mathrm{ms}$) and an `S1` interruption ($\mathrm{FTO} = -260\ \mathrm{ms}$). Using Eq. (6-20), compute total duration, overlap time, overlap ratio, and entrained pitches on Turns 2 and 3.

**Reference Answer**: Accumulating negative-FTO overlap spans and cross-speaker pitch smoothing:

- **Timeline and overlap**: Total dialogue spans $7{,}146.1\ \mathrm{ms}$ with $2$ overlapped intervals totaling $831.4\ \mathrm{ms}$, yielding an $11.63\%$ overlap ratio.
- **Pitch entrainment**: On Turn 2, `S2` adapts toward `S1`'s $135.0\ \mathrm{Hz}$ to $0.75(215.0) + 0.25(135.0) = 195.0\ \mathrm{Hz}$. On Turn 3, `S1` adapts toward `S2`'s $195.0\ \mathrm{Hz}$ to $0.75(135.0) + 0.25(195.0) = 150.0\ \mathrm{Hz}$.

Engineering takeaway: Negative-FTO backchannels and cross-turn pitch accommodation transform stitched single-speaker clips into natural multi-party conversational audio.

<a id="e06-16"></a>

#### E06-16: ★ VoiceCraft Bidirectional Token Rearrangement Lossless Round-Trip

**Problem**: Inside a 10-frame, 4-codebook token grid, replace the 2-frame span `[3:5)` with a 3-frame replacement span using Eq. (6-21) VoiceCraft rearrangement. Compute rearranged length, prefix length, and reconstructed length, verifying bidirectional causal visibility and bit-exact preservation of unedited frames.

**Reference Answer**: Moving the masked edit span to the sequence tail framed by sentinel tokens:

- **Sequence dimensions**: Splitting into $3$ left frames, $2$ edit frames, and $5$ right frames places $3$ left frames, `MASK`, $5$ right frames, `MASK`, the original 2-frame span, and `END` in sequence—a total length of $13$ frames with a $10$-frame unedited prefix.
- **Visibility and round-trip**: Because generation begins at index $10$, strictly causal attention observes both left and right context in full. Reinserting the 3-frame replacement yields length $11$ with exact bit-for-bit preservation of all unedited frames.

Engineering takeaway: Token rearrangement lets an unmodified causal autoregressive decoder perform variable-length speech editing with full bidirectional acoustic context.

<a id="e06-17"></a>

#### E06-17: ★ `[★★ Advanced]` Segmentation-Free `GOP-SF` Versus Forced-Alignment Shift Robustness

**Problem**: On 6-frame `/k/ /ae/ /t/` (`[1, 2, 3]`, competitor `/e/` = `4`), compare three cases: clean alignment, vowel substitution `/ae/ → /e/`, and canonical speech shifted right by 1 frame under stale alignment `[(1,0,2), (2,2,4), (3,4,6)]`. Using Eqs. (6-22)–(6-24), check CTC forward–backward posterior sum error and contrast `GOP-SF` with $\mathrm{GOP}_{\mathrm{FA}}$.

**Reference Answer**: Comparing exact CTC marginal log-posterior ratios against hard-window averages:

- **Forward–backward check**: Frame state occupation posteriors sum to $1.0$ across all $6$ frames within $2.22 \times 10^{-16}$.
- **Clean vs. mispronounced**: Clean speech scores $0.0$ ($\mathrm{GOP}_{\mathrm{FA}}$) and $-0.01029$ (`GOP-SF`). Substituting `/ae/ → /e/` drops `GOP-SF` to $-4.7633$ and pinpoints phoneme `4` (`/e/`).
- **Shift robustness**: Under a 1-frame boundary shift on correct speech, classical $\mathrm{GOP}_{\mathrm{FA}}$ crashes to $-1.5102$ (false alarm), whereas `GOP-SF` holds steady at $-0.00994$.

Engineering takeaway: Marginalizing over all valid CTC alignments frees pronunciation scoring from brittle forced-alignment boundaries, cleanly separating timing stretch from phoneme errors.

<a id="e06-18"></a>

#### E06-18: ★ Multi-Objective TTS Reward Interface and Single-Metric Reward Hacking

**Problem**: A scalar TTS reward interface combines intelligibility ($1 - \mathrm{WER}$), speaker similarity ($\mathrm{SIM\text{-}o}$), duration fidelity, and loop stability (full RL derivations reside in Chapter 11 §11.4). Compare balanced speech ($\mathrm{WER}=1.5\%, \mathrm{SIM\text{-}o}=0.78$, ratio $1.03$, $0$ loops), a hacked robotic candidate ($\mathrm{WER}=0.5\%, \mathrm{SIM\text{-}o}=0.35$, ratio $1.65$), and a looping candidate ($\mathrm{WER}=22\%, 3$ loops) under balanced `(0.45, 0.30, 0.15, 0.10)` versus WER-heavy `(0.90, 0.04, 0.03, 0.03)` weights.

**Reference Answer**: Normalizing all four signals to $[0, 1]$ before weighted aggregation:

- **Balanced ranking**: Healthy balanced speech scores $0.9186$, clearly outranking both the timbre-collapsed candidate ($0.7078$) and the looping failure ($0.6661$).
- **Reward-hacking inversion**: Shifting to $90\%$ WER weight inflates the robotic candidate to a spurious $0.9505$—beating healthy speech despite its $0.35$ minimum component and exposing a $0.6005$ reward-hacking gap.

Engineering takeaway: Single-metric post-training optimizers exploit proxy loopholes; TTS alignment requires balanced multi-objective rewards paired with worst-component guardrails.

---

## Further Reading and Primary References

1. Wang, C., Chen, S., Wu, Y., et al. (2023). *Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers* (VALL-E, `arXiv:2301.02111`); Zhang, Z., Zhou, L., Wang, C., et al. (2023). *Speak Foreign Languages with Your Own Voice: Cross-Lingual Neural Codec Language Modeling* (VALL-E X, `arXiv:2303.03926`); Chen, S., Liu, S., Zhou, L., et al. (2024). *VALL-E 2: Neural Codec Language Models are Human Parity Zero-Shot Text to Speech Synthesizers* (`arXiv:2406.05370`).
2. Anastassiou, P., Chen, J., Chen, J., et al. (ByteDance Seed) (2024). *Seed-TTS: A Family of High-Quality Versatile Speech Generation Models*. `arXiv:2406.02430`.
3. Du, Z., Chen, Q., Zhang, S., et al. (2024–2025). *CosyVoice* (`arXiv:2407.05407`), *CosyVoice 2* (`arXiv:2412.10117`), & *CosyVoice 3* (`arXiv:2505.17589`).
4. Hu, H., Zhu, X., He, T., et al. (Qwen Team) (2026). *Qwen3-TTS Technical Report* (`arXiv:2601.15621`); Lin, B., Zhao, B., Wang, B., et al. (2026). *StepAudio 3 Gen Technical Report* (`arXiv:2609.12945`).
5. Wang, X., Jiang, M., Ma, Z., et al. (SparkAudio) (2025). *Spark-TTS: An Efficient LLM-Based Text-to-Speech Model with Single-Stream Decoupled Speech Tokens* (`arXiv:2503.01710`); Casanova, E., Davis, K., Gölge, E., et al. (2024). *XTTS: a Massively Multilingual Zero-Shot Text-to-Speech Model* (`arXiv:2406.04904`).
6. Deng, W., Zhou, S., Shu, J., et al. (2025). *IndexTTS* (`arXiv:2502.05512`); Zhou, S., Zhou, Y., He, Y., et al. (2025). *IndexTTS2* (`arXiv:2506.21619`); Li, Y., Zhou, X., Wang, J., et al. (2026). *IndexTTS 2.5 Technical Report* (`arXiv:2601.03888`).
7. Xie, K., Shen, F., Li, J., et al. (FireRedTeam) (2025). *FireRedTTS-2: Towards Long Conversational Speech Generation for Podcast and Chatbot* (`arXiv:2509.02020`); Liao, S., Wang, Y., Li, T., et al. (2024). *Fish-Speech* (`arXiv:2411.01156`); Liao, S., Wang, Y., Liu, S., et al. (2026). *Fish Audio S2 Technical Report* (`arXiv:2603.08823`); Han, D., Li, S., Liao, S., et al. (2026). *Fish Audio Drama 3 Technical Report* (`arXiv:2610.18010`).
8. Zhang, B., Guo, C., Yang, G., et al. (2025). *MiniMax-Speech: Intrinsic Zero-Shot Text-to-Speech with a Learnable Speaker Encoder* (`arXiv:2505.07916`); Liu, A. H., et al. (Mistral AI) (2026). *Voxtral TTS* (`arXiv:2603.25551`).
9. Zeghidour, N., Kharitonov, E., Orsini, M., et al. (2025). *Streaming Sequence-to-Sequence Learning with Delayed Streams Modeling* (Kyutai DSM-TTS, `arXiv:2509.08753`); Rouard, S., Orsini, M., & Roebel, A. (2025). *Continuous Audio Language Models* (Pocket TTS / CALM, `arXiv:2509.06926`).
10. Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., et al. (2022). *Flow Matching for Generative Modeling* (`arXiv:2210.02747`); Ho, J., & Salimans, T. (2022). *Classifier-Free Diffusion Guidance* (`arXiv:2207.12598`).
11. Le, M., Vyas, A., Shi, B., et al. (2023). *Voicebox: Text-Guided Multilingual Universal Speech Generation at Scale* (`arXiv:2306.15687`); Mehta, S., Tu, R., Beskow, J., et al. (2023). *Matcha-TTS: A fast TTS architecture with conditional flow matching* (`arXiv:2309.03199`); Kim, H., Yang, J., Yu, Y., et al. (2025). *SupertonicTTS* (`arXiv:2503.23108`).
12. Eskimez, S. E., Wang, X., Thakker, M., et al. (2024). *E2 TTS: Embarrassingly Easy Fully Non-Autoregressive Zero-Shot TTS* (`arXiv:2406.18009`); Lee, K., Kim, D. W., Kim, J., et al. (2024). *DiTTo-TTS* (`arXiv:2406.11427`); Chen, Y., Niu, Z., Ma, Z., et al. (2024). *F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching* (`arXiv:2410.06885`).
13. Borsos, Z., Sharifi, M., Vincent, D., et al. (2023). *SoundStorm* (`arXiv:2305.09636`); Wang, Y., Zhan, H., Liu, L., et al. (2024). *MaskGCT: Zero-Shot Text-to-Speech with Masked Generative Codec Transformer* (`arXiv:2409.00750`); Seo, D., Park, G., Nam, K., et al. (2026). *Chatterbox-Flash: Prior-Calibrated Block Diffusion for Streaming Zero-Shot TTS* (`arXiv:2605.30748`); Zhu, H., Kang, W., Yao, Z., et al. (2025). *ZipVoice: Fast and High-Quality Zero-Shot Text-to-Speech with Flow Matching* (`arXiv:2506.13053`).
14. Jiang, Z., Ren, Y., Li, R., et al. (2025). *MegaTTS 3: Sparse Alignment Enhanced Latent Diffusion Transformer for Zero-Shot Speech Synthesis* (`arXiv:2502.18924`); Shen, K., Ju, Z., Tan, X., et al. (2023). *NaturalSpeech 2* (`arXiv:2304.09116`); Ju, Z., Wang, Y., Shen, K., et al. (2024). *NaturalSpeech 3: Zero-Shot Speech Synthesis with Factorized Codec and Diffusion Models* (FACodec, `arXiv:2403.03100`).
15. Li, Y. A., Han, C., Raghavan, V. S., et al. (2023). *StyleTTS 2* (`arXiv:2306.07691`) & Kaneko, T., et al. (2022). *iSTFTNet* (`arXiv:2203.02395`), architectural foundation of Kokoro-82M; Meng, L., et al. (2024). *MELLE* (`arXiv:2407.08551`); Wang, H., et al. (2025). *FELLE* (`arXiv:2502.11128`).
16. Manku, R. R., Tang, Y., Shi, X., Li, M., & Smola, A. (2025). *EmergentTTS-Eval* (`arXiv:2505.23009`); Minixhofer, C., Klejch, O., & Bell, P. (2025). *TTSDS2* (`arXiv:2506.19441`); Huang, K., Tu, Q., Fan, L., et al. (2025). *InstructTTSEval* (`arXiv:2506.16381`).
17. Thonet, T., Rozen, J., & Besacier, L. (EMNLP 2026). *Ready to Speak: Aligning LLMs for TTS-Friendly Text Generation*. `arXiv:2609.01246`.
18. Wong, M., Alshehri, A., Kao, S., & He, H. (EMNLP Industry 2025). *PolyNorm: Few-Shot LLM-Based Text Normalization for Text-to-Speech* (`arXiv:2511.03080`); Chen, Y.-C., Chang, Y.-C., Chang, Y.-C., & Yeh, Y.-R. (2022). *g2pW: A Conditional Weighted Softmax BERT for Polyphone Disambiguation in Mandarin* (`arXiv:2203.10430`).
19. Zhang, X., Zhang, X., Peng, K., et al. (2025). *Vevo: Controllable Zero-Shot Voice Imitation with Self-Supervised Disentanglement* (`arXiv:2502.07243`); Zhang, X., Zhang, J., Wang, Y., et al. (2025). *Vevo2* (`arXiv:2508.16332`); Liu, S. (2024). *Zero-shot Voice Conversion with Diffusion Transformers* (Seed-VC, `arXiv:2411.09943`).
20. Baas, M., van Niekerk, B., & Kamper, H. (2023). *Voice Conversion With Just Nearest Neighbors* (kNN-VC, `arXiv:2305.18975`); Peng, P., Huang, P.-Y., Li, S.-W., et al. (2024). *VoiceCraft* (`arXiv:2403.16973`); Wang, H., Yu, M., Hai, J., et al. (2024). *SSR-Speech* (`arXiv:2409.07556`); Liu, R., et al. (2023–2024). *FluentEditor* (`arXiv:2309.11725`) & *FluentEditor2* (`arXiv:2410.03719`); Yan, C., Wu, B., Yang, P., et al. (2025). *Step-Audio-EditX Technical Report* (`arXiv:2511.03601`).
21. Cao, X., Fan, Z., Svendsen, T., & Salvi, G. (IEEE TASLP 2025). *Segmentation-free Goodness of Pronunciation* (`arXiv:2507.16838`); Chen, Y.-W., Ma, M., & Hirschberg, J. (2025). *Read to Hear: A Zero-Shot Pronunciation Assessment Using Textual Descriptions and LLMs* (TextPA, `arXiv:2509.14187`).
22. Li, X., Wang, Y., Jiang, M., et al. (2025). *Generative Multi-modal Feedback for Singing Voice Synthesis Evaluation* (VocalCritic, `arXiv:2512.02523`); Wang, Z., Yuan, R., Geng, Z., et al. (2025). *Singing Timbre Popularity Assessment Based on Multimodal Large Foundation Model* (Sing-MD / VocalVerse, `arXiv:2512.06999`); Santos, A. N. dos, & Masiero, B. S. (2026). *A Survey on 30+ Years of Automatic Singing Assessment and Singing Information Processing* (`arXiv:2601.12153`); Gao, C., Du, Z., & Zhang, S. (2025). *DiffRO* (full RL derivation in Chapter 11 §11.4, `arXiv:2507.05911`).
23. Ye, Z., Zhu, X., Chan, C.-M., et al. (2025). *Llasa: Scaling Train-Time and Inference-Time Compute for Llama-based Speech Synthesis*. `arXiv:2502.04128`.
24. Peng, Z., Yu, J., Wang, W., et al. (2025). *VibeVoice Technical Report*. `arXiv:2508.19205`.
25. Zhou, Y., Zeng, G., Liu, X., et al. (2026). *VoxCPM2 Technical Report*. `arXiv:2606.06928`.
26. Cui, J., Xu, B., Wang, C., et al. (2026). *MiniCPM-o 4.5: Towards Real-Time Full-Duplex Omni-Modal Interaction*. `arXiv:2604.27393`.
27. Zhang, L., Tian, Z., Chen, X., et al. (2023). *CPPF: A contextual and post-processing-free model for automatic speech recognition*. `arXiv:2309.07413`.
28. Zhang, Y., Bartley, T. M., Graterol-Fuenmayor, M., et al. (2023). *A Chat About Boring Problems: Studying GPT-based text normalization*. `arXiv:2309.13426`.
29. Li, J., Tu, W., & Xiao, L. (2022). *FreeVC: Towards High-Quality Text-Free One-Shot Voice Conversion*. `arXiv:2210.15418`.
30. Qin, Z., Zhao, W., Yu, X., & Sun, X. (2023). *OpenVoice: Versatile Instant Voice Cloning*. `arXiv:2312.01479`.
31. Liu, J., Li, C., Ren, Y., et al. (2021). *DiffSinger: Singing Voice Synthesis via Shallow Diffusion Mechanism*. `arXiv:2105.02446`.
