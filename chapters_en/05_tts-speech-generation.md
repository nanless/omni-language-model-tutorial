# Chapter 5: Text-to-Speech, Zero-Shot Cloning, Flow Matching & Conversational Synthesis

🌐 [简体中文](../chapters/05_tts-speech-generation.md) ｜ **English**

> **Estimated Reading Time**: ~45 minutes (~18 minutes for the core track) | **Prerequisites**: [Chapter 0](00_math-foundations.md) (signals and attention), [Chapter 3](03_neural-codecs-tokenizers.md) (discrete codecs), and [Chapter 4 §4.1–§4.2](04_asr-translation-speaker.md#sec-4-1) (CTC alignment and `Post-ASR ITN`).
>
> **Skip-to-Audio-Delta (Fast Track for LLM Engineers)**
>
> - **Safe to skim (isomorphic to text LLMs)**: Standard causal Transformer decoding, temperature-scaled Softmax, and basic repetition penalties.
> - **Genuinely new acoustic barriers in this chapter**:
>   - High-frame-rate audio exhibits strong frame-to-frame autocorrelation, splitting exposure bias into **low-entropy stutter loops** and **high-entropy word omissions** that require step-level entropy and attention-cursor guards (§5.1).
>   - **OT-CFM flow matching + Sway Sampling + Dual-CFG** sculpt continuous spectrograms in 2–16 parallel steps, where pushing $w_{\mathrm{cfg}} > 3.5$ drives formants directly into metallic clipping (§5.2, the book's primary reference for flow matching).
>   - The 300–500 ms startup gap separating **sentence-level chunking** from **bidirectional interleaved streaming** (§5.1.3).
>   - **Pre-TTS text hygiene**—the exact inverse of Chapter 4's `Post-ASR ITN` (§5.3)—plus same-speaker, same-text emotional disentanglement (§5.4).

Picture an ordinary remark: *"Sure, you did a fantastic job."* Spoken slowly by a deep male voice with a drawn-out cadence, it drips with sarcasm. Spoken brightly by a light female voice with an upward lilt, it sounds genuinely warm. Not a single word changed, yet the underlying Mel spectrogram, pitch contour, and pause rhythm belong to two different worlds.

[Chapter 4](04_asr-translation-speaker.md) solved the many-to-one mapping from continuous waveforms to discrete text. This chapter tackles the exact opposite **one-to-many inverse problem**: given just `3 seconds` of reference audio, synthesize arbitrary text into intelligible, speaker-faithful, low-latency, and stable speech. Modern zero-shot TTS replaces brittle five-stage cascades with two primary backbones—**autoregressive and hybrid streaming architectures (§5.1)** and **non-autoregressive flow matching and masked generation (§5.2)**—reinforced by **Pre-TTS text hygiene (§5.3)**, **attribute disentanglement and multi-speaker podcasts (§5.4)**, and a **four-dimensional reward interface (§5.5)**. Continuous tokenizer-free routes reside in [Chapter 17](17_continuous-and-diffusion-audio-lm.md), reinforcement learning derivations belong to [Chapter 13 §13.2](13_audio-reinforcement-learning.md#sec-13-2), and full ecosystem tables and commercial pricing live in [`ecosystem.html#tab-sota`](../site_en/ecosystem.html#tab-sota) and [`HB-02 §4`](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md#sec-4).

> **Minimal Operational Metrics Box (Four TTS Evaluation Suites; full protocol in [Chapter 15 §15.4](15_evaluation-benchmarks-selection.md#sec-15-4))**
>
> - **Intelligibility `WER` / `CER` (%, $\downarrow$)**: Scored by transcribing synthesized audio with a locked reference ASR (`Whisper-large-v3` for English, `Paraformer-zh` for Mandarin). Cross-system comparisons must hold both the recognizer and text normalizer fixed.
> - **Speaker Similarity `SIM-o` vs. `SIM-r` ($[-1, 1]$, $\uparrow$)**: Both extract embeddings via `WavLM-large`. `SIM-o` compares against raw reference audio, while `SIM-r` compares against codec-reconstructed audio; sharing the same codec filter artificially inflates `SIM-r`.
> - **Subjective Proxies `UTMOS` / `TTSDS2` ($\uparrow$)**: `TTSDS2` tracks human perception via 2-Wasserstein feature distance (`2506.19441`). Neither metric replaces matched-panel blind MOS or CMOS listening tests.
> - **Startup Latency `TTFA` (`ms`, $\downarrow$) & Steady `RTF` ($\downarrow$)**: Real-time synthesis requires `RTF < 1`. Normalize strictly by newly emitted playable audio duration, excluding overlapping lookahead frames.

---

<a name="sec-5-1"></a>

## 5.1 Autoregressive & Hybrid Streaming TTS: From VALL-E to Qwen3-TTS & CosyVoice 3

Building a zero-shot TTS engine from scratch means answering four questions in sequence. First, how do we pronounce numbers, symbols, and heteronyms accurately (§5.3)? Second, how do we clone a voice from `3 seconds` of audio via in-context continuation or a global speaker prefix? Third, how do we convert discrete text into continuous waves through frame-by-frame autoregression or parallel flow matching? Fourth, how do we block stutter loops and metallic clipping?

<a name="sec-5-1-1"></a>

### 5.1.1 Physical & Information-Theoretic Intuition: Why Exposure Bias Triggers Stutters and Skips

Think of speech synthesis as reading aloud on the fly. Non-autoregressive models lock in the sentence duration up front and fill the spectrogram in parallel—neat, but prone to flat cadence. Autoregressive speech language models listen to their own previous frames as they speak, naturally pacing breaths, stress, and pauses.

That flexibility comes with **exposure bias**. During training, teacher forcing feeds ground-truth audio tokens at every step. At inference time, the model must condition on its own imperfect samples. At high codec frame rates such as `75 Hz`, adjacent frames are strongly autocorrelated, so small drifts bifurcate into two failure modes. If recent tokens resemble earlier frames, the model gets trapped in a self-reinforcing **low-entropy repetition loop (stuttering)** as probability mass collapses onto one token. If the trajectory wanders into an unseen acoustic state, the vocabulary distribution flattens and the attention cursor loses track, causing **high-entropy word omissions**.

<a name="sec-5-1-2"></a>

### 5.1.2 Two Autoregressive Engineering Backbones & Representative Anchors

![Figure 107: Side-by-side comparison of three zero-shot TTS backbones—AR with exposure bias, parallel OT-CFM straight flow, and parallel MaskGCT](../figures_en/fig107_concept_ar_vs_cfm_maskgct.png)

Figure 107 compares the three zero-shot TTS blueprints side by side. All three take a `3 s` reference clip and target text, but diverge in generation order: the left AR branch predicts frames sequentially and propagates exposure bias, the middle OT-CFM branch integrates an entire utterance in parallel along straight vector fields, and the right MaskGCT branch unmasks discrete tokens over cosine-scheduled rounds.

![Figure 5-ARCH-1: Autoregressive and hybrid streaming TTS flagship comparison (CosyVoice 2/3 / Qwen3-TTS / VALL-E)](../figures_en/svg/svg_arch_ch05_cosyvoice3_qwen3tts_pipeline.svg)

*Figure 5-ARCH-1 compares three generations of autoregressive and hybrid streaming TTS: utterance-level AR+NAR (`VALL-E/2`), `5:15` bidirectional 25 Hz FSQ with chunked causal flow matching (`CosyVoice 2/3`), and 12.5 Hz dual-track MTP with direct causal-conv `Code2Wav` (`Qwen3-TTS-12Hz`).*

**Three-Generation Autoregressive Flagship 1-2-1 Architecture Dissection**:

- **One evolutionary thread**: All three generations tackle the same bottleneck—compressing Time-to-First-Audio from multi-second utterance waits into `100–150 ms` without losing natural zero-shot prosody.
- **Two decisive contrasts**: First, **utterance-level AR+NAR (`VALL-E / VALL-E 2`) vs. hybrid streaming AR+CFM (`CosyVoice 2/3`)**. `VALL-E` generates the entire primary codebook `CB1` autoregressively before seven non-autoregressive passes fill `CB2..8`, pioneering 3-second continuation (`VALL-E 2` adds RAS against loops) but forcing full-sentence waits. `CosyVoice 2/3` switches to a single `25 Hz` Finite Scalar Quantization (FSQ) semantic stream with `5:15` bidirectional text–audio interleaving, feeding chunked causal OT-CFM and streaming HiFTNet to reach `150 ms` TTFA plus differentiable reward alignment (DiffRO). Second, **chunked causal CFM vs. pure discrete direct waveforms (`Qwen3-TTS-12Hz`)**. `Qwen3-TTS-12Hz` predicts primary `CB0` and 15 multi-token prediction (MTP) residual layers at `12.5 Hz`, then synthesizes `24 kHz` waveforms in one lightweight causal-conv `Code2Wav` pass—dropping multi-step ODE loops and fitting vLLM natively (a sibling `25 Hz` + chunked CFM track remains for acoustic comparison).
- **One selection boundary**: Pick `Qwen3-TTS-12Hz` for high-concurrency vLLM serving and `~100 ms` startup; pick `CosyVoice 2/3` for fine-grained Chinese prosody tuning and the open `0.5B-2512` streaming ecosystem (always separate closed 1.5B from Apache-2.0 `0.5B-2512`).

In production, autoregressive and hybrid streaming TTS converge on two designs. **Pure Discrete Codec AR** predicts discrete speech tokens directly and decodes waveforms through causal convolutions, skipping multi-step ODE solvers and fitting vLLM stacks natively. **Hybrid Streaming AR + Causal Flow Matching** uses an LLM to emit low-rate semantic tokens, then refines acoustic detail with chunked causal CFM. The table below retains five architectural anchors; full commercial pricing, sunset notices, and four-layer licenses (`L03/L05/L10/L16/L22/L24`) live in [`ecosystem.html#tab-license`](../site_en/ecosystem.html#tab-license):

| Representative System (Status & License) | Paradigm & Audio Representation | Core Engineering Traits | Reported Latency / Accuracy |
|---|---|---|---|
| **Qwen3-TTS-12Hz** (Open, **Apache-2.0**; sibling **`25Hz`** single-codebook + chunked CFM track) | Pure discrete dual-track AR, `12.5 Hz` (1 semantic + 15 RVQ); `25Hz` sibling uses hybrid CFM | `12Hz` causal conv waveform decoder with zero ODE steps and native vLLM streaming; `25Hz` mirrors chunked CFM | Official single-stream TTFA: `0.6B = 97 ms` (`93 + 4`), `1.7B = 101 ms` |
| **CosyVoice 3** (1.5B closed / `0.5B-2512` **Apache-2.0**) | Hybrid streaming, `25 Hz` FSQ + chunked causal CFM | In-context continuation + differentiable reward alignment (DiffRO/RL) | CosyVoice 2 measured `150 ms` (2-token lookahead); 1.5B RL `ZH 0.71%` |
| **FireRedTTS-2** / **MOSS-TTS** (**Apache-2.0**) | `12.5 Hz` causal discrete AR (dual Transformer / MOSS Tokenizer) | Native long-dialogue context, multi-speaker podcasts, cross-turn anchoring | FireRedTTS-2 TTFA `~140 ms`; Seed-TTS-Eval `ZH 1.14% / EN 1.95%` |
| **Fish Audio S2-Pro / Drama 3** (`L10` split) | Pure LLM dual-layer discrete AR + `44.1 kHz` streaming DAC | Strong multilingual cloning and dramatic prosody | `S2-Pro` Research License; `Drama 3` FACL (`<\$500k` revenue cap) |
| **VibeVoice-Realtime-0.5B** / **Kyutai Pocket TTS** | Lightweight continuous streaming AR (`7.5 Hz` / CALM; Pocket gated CC-BY-4.0) | Bypasses discrete quantization ceilings; targets pure CPU & light streaming | Pocket 100M runs `6×` real time on CPU, `~200 ms` TTFA (see Ch. 17) |

<a name="sec-5-1-3"></a>

### 5.1.3 Core Mathematical Derivations: Zero-Shot Continuation, Step Entropy & RAS, Streaming TTFA

#### Key Equation 1: In-Context Acoustic Continuation (`E05-03`)

The simplest zero-shot cloning mechanism concatenates the prompt transcript $\mathbf{w}_p$ with target text $\mathbf{w}_y$, prepends the discrete tokens $\mathbf{a}_{1:T_p}^{(p)}$ of a 3–5 s reference clip, and lets the model continue speaking as the same person. The reference transcript $\mathbf{w}_p$ is indispensable: it anchors how the speaker maps words to articulation and pace. Converting prompt duration $D_p$ and target duration $D_y$ (seconds) via frame rate $f_r$ (`Hz`) gives integer lengths $T_p = \mathrm{round}(D_p f_r)$ and $T_y = \mathrm{round}(D_y f_r)$. The target joint probability factorizes step by step:

$$
P_{\theta}\!\left(\mathbf{a}_{1:T_y} \;\middle|\; \mathbf{w}_p, \mathbf{w}_y, \mathbf{a}_{1:T_p}^{(p)}\right) = \prod_{t=1}^{T_y} P_{\theta}\!\left(a_t \;\middle|\; \mathbf{w}_p, \mathbf{w}_y, \mathbf{a}_{1:T_p}^{(p)}, \mathbf{a}_{<t}\right) \tag{5-1}
$$

Here $a_t$ is the speech token predicted at step $t$, $\mathbf{a}_{<t}$ denotes all prior target tokens, and $\theta$ holds the autoregressive weights.

**Quick integer sanity check**: Take `15` prompt words, `20` target words, `4 s` of prompt audio, and `4 s` of target audio. At `50 Hz`, prompt and target each occupy `200` frames, totaling `435` steps (`215/435 ≈ 49%` spent on the prompt). Dropping to `12.5 Hz` trims each clip to `50` frames, cutting total length to `135` steps—an order-of-magnitude drop in quadratic attention. Swapping the audio-text prompt for a `32`-step global speaker prefix trims total length further to `32 + 20 + 50 = 102` steps (in `E05-03` with `5 s / 4 s` clips, saving another `51.85%` quadratic attention over `12.5 Hz` concatenation). Beware **prompt leakage**: trailing background noise or typos in $\mathbf{w}_p$ carry straight into the generated audio.

<details data-pdf-mode="open-compact"><summary>Proof Drawer: Prompt Step Share and Global-Prefix Quadratic Attention Savings (Eqs. 5-2, 5-3; E05-03)</summary>

Let $L_{\mathrm{txt},p}$ and $L_{\mathrm{txt},y}$ denote prompt and target text lengths, and $T_p, T_y$ denote prompt and target acoustic frame counts. The concatenated sequence length $S_{\mathrm{concat}}$ and prompt share $r_{\mathrm{prompt}} \in [0, 1)$ are:

$$
S_{\mathrm{concat}} = L_{\mathrm{txt},p} + L_{\mathrm{txt},y} + T_p + T_y, \qquad r_{\mathrm{prompt}} = \frac{L_{\mathrm{txt},p} + T_p}{S_{\mathrm{concat}}} \tag{5-2}
$$

Replacing the prompt with a fixed $K_{\mathrm{spk}}$-step global speaker prefix lowers total length to $S_{\mathrm{global}} = K_{\mathrm{spk}} + L_{\mathrm{txt},y} + T_y$. Under $\mathcal{O}(S^2)$ self-attention, the theoretical quadratic compute saving $\eta_{\mathrm{quad}} \in [0, 1)$ is:

$$
\eta_{\mathrm{quad}} = 1 - \left(\frac{S_{\mathrm{global}}}{S_{\mathrm{concat}}}\right)^2 \tag{5-3}
$$

Limiting behavior: for long narration ($T_y \gg T_p$), $r_{\mathrm{prompt}} \to 0$; for short conversational turns ($1\text{–}3\ \mathrm{s}$), prompt tokens exceed half the context, strongly favoring low frame rates or global prefixes.

</details>

#### Key Equation 2: Step-Level Shannon Entropy & Repetition-Aware Sampling (`E05-01`, `E05-02`)

The lightest online probe for catching stutter loops and word skips is the Shannon entropy $H_t$ of the step-$t$ vocabulary distribution $\mathbf{p}_t$ (vocabulary size $V$). Treating $-\ln p_{t,k}$ as the surprisal of selecting token $k$, its expectation over the vocabulary gives $H_t$ in `nats`, bounded above by $\ln V$ for a uniform distribution:

$$
H_t = -\sum_{k=1}^{V} p_{t,k}\ln p_{t,k} \in [0, \ln V], \qquad \tilde{H}_t = \frac{H_t}{\ln V} \in [0, 1] \tag{5-4}
$$

Here $p_{t,k}$ denotes the predicted probability of codebook token $k$ at step $t$, $V$ is the discrete vocabulary size, and $H_t$ and $\tilde{H}_t$ are raw Shannon entropy (`nats`) and normalized entropy. **Quick sanity check**: For $V = 16$, maximum entropy is $\ln 16 \approx 2.77\ \mathrm{nats}$ ($\tilde{H}_t = 100\%$). When probability collapses to `96%` on one token, normalized entropy plunges to `10%`, flagging a stutter risk. When the distribution flattens so the top token holds only `14%`, $\tilde{H}_t$ spikes to `99%`, flagging attention drift and likely skips (`E05-01`). Because sustained vowels also exhibit low entropy, production monitors pair low $H_t$ with sliding-window $n$-gram repeats or a stalled cross-attention text cursor (Eq. 5-5 below).

<details data-pdf-mode="open-compact"><summary>Proof Drawer: Cross-Attention Cursor Position, Velocity, and Diagonal Focus (Eq. 5-5; E05-02)</summary>

Given a row-normalized cross-attention matrix $\mathbf{A} \in \mathbb{R}^{T_y \times L_{\mathrm{txt}}}$ ($\sum_{i=0}^{L_{\mathrm{txt}}-1} A_{t,i} = 1$), the expected text cursor position $\mu_t$ (in token indices) and per-step advance speed $\Delta\mu_t$ are:

$$
\mu_t = \sum_{i=0}^{L_{\mathrm{txt}}-1} i \cdot A_{t,i}, \qquad \Delta\mu_t = \mu_t - \mu_{t-1} \quad (t \ge 1) \tag{5-5}
$$

Using normalized coordinates $\hat{t} = t/(T_y-1)$ and $\hat{i} = i/(L_{\mathrm{txt}}-1)$, diagonal focus is $F_{\mathrm{diag}} = \frac{1}{T_y}\sum_{t,i} A_{t,i}\exp\!\bigl(-(\hat{t}-\hat{i})^2/(2\sigma_{\mathrm{diag}}^2)\bigr)$ with $\sigma_{\mathrm{diag}} = 0.18$. In `E05-02`, healthy reading scores $F_{\mathrm{diag}} = 0.90$, while a stalled stutter drops to `0.73`.

</details>

Once a local loop emerges inside sliding window $\mathcal{W}_t$, VALL-E 2's **Repetition-Aware Sampling (RAS)** intervenes before Softmax in two steps. If the last $M_{\max}$ tokens are all identical to $k$, its raw logit $z_{t,k}$ is masked to $-\infty$ (zeroing its probability). Every other token appearing $\mathrm{count}_{\mathcal{W}_t}(k)$ times in $\mathcal{W}_t$ receives a linear penalty $\lambda_{\mathrm{rep}} \ge 0$ before temperature-$T_{\mathrm{temp}}$ Softmax:

$$
\begin{aligned}
\text{Step 1 (Adjust logits):}\quad \tilde{z}_{t,k} &= \begin{cases} -\infty, & \text{if } a_{t-M_{\max}:t-1} = (k,\dots,k), \\ z_{t,k} - \lambda_{\mathrm{rep}}\,\mathrm{count}_{\mathcal{W}_t}(k), & \text{otherwise}, \end{cases} \\
\text{Step 2 (Softmax):}\quad \tilde{p}_{t,k} &= \frac{\exp(\tilde{z}_{t,k}/T_{\mathrm{temp}})}{\sum_{j} \exp(\tilde{z}_{t,j}/T_{\mathrm{temp}})}
\end{aligned} \tag{5-6}
$$

Here $z_{t,k}$ and $\tilde{z}_{t,k}$ denote raw and adjusted logits, $\mathcal{W}_t$ is the recent history window, $M_{\max}$ caps consecutive identical emissions, $\lambda_{\mathrm{rep}}$ is the repetition penalty, $T_{\mathrm{temp}}$ is sampling temperature, and $\tilde{p}_{t,k}$ is the renormalized probability.

**Quick integer sanity check**: Suppose the top logit is $z_1 = 5$, runner-up is $z_2 = 3$, token `1` has already repeated twice in the window, and $\lambda_{\mathrm{rep}} = 2$. Under soft penalty alone, token `1` loses `2 × 2 = 4` points and falls from `5` to **`1`**, slipping 2 points behind untouched token `2` (`3`), which immediately takes the lead. Triggering the $M_{\max}=2$ hard mask zeroes token `1` outright (`E05-01`). Never set $M_{\max} = 1$ at `75 Hz`, or you will chop natural sustained vowels and laughter in half.

#### Key Equation 3: Four-Stage Streaming TTFA Budget & Steady RTF (`E05-04`)

In streaming TTS, Time-to-First-Audio (`TTFA`, in `ms`) sums four strict wall-clock stages: waiting for the upstream LLM (emitting at $R_{\mathrm{txt}}$ `tokens/s`) to deliver $N_{\mathrm{txt}}^{\mathrm{wait}}$ startup tokens; generating the first $N_{\mathrm{chunk}}$ audio frames plus $N_{\mathrm{la}}$ co-articulation lookahead frames at $t_{\mathrm{LM}}$ `ms/frame`; running the causal vocoder ($t_{\mathrm{dec}}$); and applying an overlap-add cross-fade window ($t_{\mathrm{ola}}$) to prevent boundary clicks:

$$
\mathrm{TTFA} = \underbrace{1000\cdot\frac{N_{\mathrm{txt}}^{\mathrm{wait}}}{R_{\mathrm{txt}}}}_{L_{\mathrm{txt\_wait}}} + \underbrace{(N_{\mathrm{chunk}} + N_{\mathrm{la}})\,t_{\mathrm{LM}}}_{L_{\mathrm{LM\_gen}}} + \underbrace{t_{\mathrm{dec}}}_{L_{\mathrm{dec}}} + \underbrace{t_{\mathrm{ola}}}_{L_{\mathrm{ola}}} \tag{5-7}
$$

Here the four additive terms denote text-wait time $L_{\mathrm{txt\_wait}}$, initial chunk plus lookahead AR generation $L_{\mathrm{LM\_gen}}$, acoustic and vocoder decoding $L_{\mathrm{dec}}$, and overlap-add cross-fade buffering $L_{\mathrm{ola}}$. From the second packet onward, incoming text arrives in the background, cross-fading hides behind playback, and the previously computed $N_{\mathrm{la}}$ lookahead frames roll into the new chunk. Each steady-state step computes only $N_{\mathrm{chunk}}$ fresh frames plus one decode call. Playback never underruns as long as compute stays shorter than the newly emitted audio duration $N_{\mathrm{chunk}} / f_r$:

$$
\mathrm{RTF}_{\mathrm{steady}} = \frac{(N_{\mathrm{chunk}}\,t_{\mathrm{LM}} + t_{\mathrm{dec}})/1000}{N_{\mathrm{chunk}} / f_r} = \frac{f_r\,(t_{\mathrm{LM}} + t_{\mathrm{dec}}/N_{\mathrm{chunk}})}{1000} < 1 \tag{5-8}
$$

Here $f_r$ is the discrete speech frame rate (`Hz`), $N_{\mathrm{chunk}}/f_r$ is the newly playable audio duration per chunk (seconds), and reused lookahead frames $N_{\mathrm{la}}$ are excluded from the denominator.

**Quick integer sanity check**: Assume an LLM running at `40 tok/s` (`25 ms/token`) that buffers `2` tokens (`50 ms`). At `12.5 Hz`, each audio frame spans `80 ms`. Generating `2` chunk frames plus `2` lookahead frames at `15 ms/frame` takes `60 ms`, decoding takes `20 ms`, and cross-fading takes `10 ms`—totaling `50 + 60 + 20 + 10 = 140 ms`, safely under the `200 ms` bar. In steady state, computing `2` fresh frames takes `2 × 15 + 20 = 50 ms` to emit `160 ms` of audio, giving `RTF = 50 / 160 ≈ 0.31 < 1`. This aligns closely with published benchmarks: `Qwen3-TTS-12Hz (0.6B)` hits `97 ms` (`93 ms LM + 4 ms Code2Wav`, zero lookahead), `FireRedTTS-2` sits near `140 ms`, and `CosyVoice 2` (2-token lookahead) near `150 ms`. By contrast, offline full-utterance NAR waits for `~24` tokens (`~800 ms`) before running a full integration pass (`~260 ms`), landing near `1,060 ms`—nearly an order of magnitude slower.

**Worked Ledger: `CosyVoice 2` Streaming a 4-Token Phrase (`25 Hz`) Inside a `200 ms` Budget**. Suppose the upstream LLM emits `"Hello | there | my | friend"` at `40 tok/s` (`25 ms/token`), corresponding to a `0.80 s` spoken utterance (`25 Hz × 0.80 s = 20` semantic frames at `40 ms/frame`). Under `5:15` bidirectional interleaving, `CosyVoice 2` does not wait for all four tokens. Once the first two tokens `"Hello there"` land at `t = 50 ms`, the AR backbone generates `3` chunk frames plus `2` lookahead frames (`5 × 14 ms = 70 ms`). Ten-step chunked causal OT-CFM plus HiFTNet decodes the first `120 ms` of audio in `65 ms`, and OLA cross-fading adds `15 ms`. Adding all four terms yields `50 + 70 + 65 + 15 = 200 ms` to begin speaking `"Hello"` (dropping to the official `150 ms` mark with a 2-frame start on faster GPUs). While that `120 ms` opening packet plays, the background stream ingests `"my friend"` and generates the remaining `17` frames with zero gaps.

![Figure 5-SVG-1: Streaming TTS Time-to-First-Audio (TTFA) waterfall breakdown](../figures_en/svg/svg_ch05_ttfa_waterfall.svg)

Figure 5-SVG-1 contrasts the three startup waterfalls. Both streaming pipelines open their green playback window within `100–150 ms` while computing subsequent chunks concurrently (the dashed compute bar stays shorter than playback, confirming $\mathrm{RTF}_{\mathrm{steady}} < 1$). The brick-red bar at the bottom exposes why waiting for an entire sentence dominates offline NAR latency.

**The decisive engineering divide: sentence-level chunking vs. bidirectional interleaved streaming**. Many production voice assistants pair a `100 ms` TTS engine with a half-second silence before the first syllable. Almost always, the bottleneck hides inside the first term of Eq. `(5-7)`, $L_{\mathrm{txt\_wait}}$:

- **Sentence-Level Chunking (Unidirectional TTS)**: A punctuation splitter sits between the LLM and TTS, buffering a full clause of 8–15 words (`300–500 ms` of LLM generation) before calling the synthesizer. Complete right-hand context steadies heteronym disambiguation and question intonation, but hard-wires a `300–500 ms` floor onto TTFA that breaks conversational responsiveness.
- **Bidirectional Streaming / Interleaved-Input TTS**: Modern streaming engines such as CosyVoice 2/3 and Qwen3-TTS drop the full-clause requirement. Synthesis starts as soon as the LLM emits **`2–5` text tokens** (`~50–120 ms`), then continuously ingests incremental tokens while playing the first packet via fixed text–audio interleaving (e.g., CosyVoice 2's `5:15` ratio) and a small lookahead $N_{\mathrm{la}}$. This compresses end-to-end TTFA back into `100–150 ms`, at the cost of occasional flat clause-final prosody that must be co-tuned with streaming text hygiene (§5.3).

<a name="sec-5-1-4"></a>

### 5.1.4 Exposure-Bias Diagnostic Plot & Rollback Boundary

![Figure 30: AR TTS exposure-bias entropy collapse and instability rate across temperature and codec frame rate](../figures_en/fig30_ch06_ar_tts_entropy_loop.png)

Figure 30 completes the stability picture. On the left `(a)`, greedy decoding drops below the `1.1–2.6 nats` healthy corridor at step `46` and locks into a `< 0.25 nats` repetition attractor, whereas RAS + Top-$p$ remains inside the corridor throughout. On the right `(b)`, the U-shaped curve places the temperature sweet spot in $T_{\mathrm{temp}} \in [0.65, 0.95]$; at $T_{\mathrm{temp}} = 0.8$, the `12.5 Hz` codec suffers far fewer failures (`0.70%`) than `25 Hz` (`1.26%`) or `75 Hz` (`2.09%`). When a user interrupts mid-utterance—especially during repeated digit strings—dialogue state must still roll back to the client's verified playback clock ([Chapter 10 §10.3.2](10_voice-agent-engineering.md#sec-10-3-2), `AFTER`, `2612.21839`).

---

<a name="sec-5-2"></a>

## 5.2 Non-Autoregressive Flow Matching & Masked TTS: OT-CFM, Sway Sampling & Dual-CFG

Autoregression listens to itself frame by frame. Full-utterance non-autoregressive (NAR) synthesis instead fixes the canvas length up front and sculpts white noise into a clean spectrogram in parallel. Locking total frame count eliminates infinite repetition loops, though it shifts risk onto duration estimation. Block-autoregressive hybrids like `LongCat-AudioDiT2-AR-2.5B` strike a middle ground: parallel flow matching inside each block, sequential chaining across blocks.

<a name="sec-5-2-1"></a>

### 5.2.1 Physical & Information-Theoretic Intuition: 1D Straight-Line Mean Velocity Fields, DiT & Front-Loaded Grids

Picture a Mel spectrogram as a point $\mathbf{x}_\tau$ moving through continuous space from white noise at $\tau = 0$ to crisp speech at $\tau = 1$. Classic diffusion (VP-SDE) follows curved paths that demand dozens of tiny integration steps. **Optimal-Transport Conditional Flow Matching (OT-CFM, Lipman et al., `arXiv:2210.02747`)** connects each noise sample $\mathbf{x}_0$ directly to its target spectrogram $\mathbf{x}_1$ with a constant-velocity straight line. The neural network answers just one question: *"Given my current position and time, which way should I push, and how fast?"*

**If every training trajectory is straight, why does the inference path still bend near the start?** A **1D straight-line mean velocity field** makes the geometry unmistakable. Suppose the target speech distribution on a 1D line consists of just two symmetric modes at $-2$ and $+2$, and every training particle flies along a straight line at constant speed from noise to its target. During inference, the true endpoint is unknown, so a single spacetime point $(x, \tau)$ is crossed simultaneously by straight lines heading toward $-2$ and straight lines heading toward $+2$.

Under MSE loss, the network learns the **conditional mean velocity of all straight lines passing through that point**. At the congested origin crossroads ($\tau \approx 0$), leftward and rightward pulls cancel out, yielding near-zero velocity and sharp turning. Once a particle drifts slightly right of center, paths aiming for $+2$ overwhelmingly dominate the posterior, snapping the mean velocity straight toward $+2$ for the rest of the trip. That sharp early turn followed by a straight cruise is the exact physical reason **Sway Sampling** concentrates finite ODE steps near $\tau = 0$.

> **Architecture Note**: Most models in this section use a **DiT (Diffusion Transformer)**, treating noisy Mel frames as a sequence processed by bidirectional self-attention. **AdaLN-Zero** injects time $\tau$ and conditioning into each layer's normalization scale and shift, while zero-initializing residual gates for stable deep training (detailed in [Chapter 8 §8.1](08_music-sfx-av-generation.md#sec-8-1)). Discrete non-autoregressive **MaskGCT** instead unmasks high-confidence speech tokens over cosine-scheduled rounds (continuous-time discrete diffusion theory lives in [Chapter 17 §17.3](17_continuous-and-diffusion-audio-lm.md#sec-17-3)).

![Figure 92: Straight OT-CFM trajectories versus curved diffusion paths and CFG vector extrapolation](../figures_en/fig92_concept_otcfm_vs_diffusion.png)

Figure 92 summarizes the geometry: curved diffusion paths force tiny steps, straight OT-CFM conditionals dramatically reduce step count, and CFG (right panel) sharpens conditioning by extrapolating along the difference between conditional and unconditional velocities.

<a name="sec-5-2-2"></a>

### 5.2.2 Non-Autoregressive & Ultra-Light Edge Anchors

![Figure 5-ARCH-2: Non-autoregressive flow-matching and ultra-fast lightweight TTS comparison (F5-TTS / MaskGCT / ZipVoice / Kokoro-82M)](../figures_en/svg/svg_arch_ch05_f5tts_maskgct_kokoro.svg)

*Figure 5-ARCH-2 contrasts three aligner-free non-autoregressive blueprints: continuous straight-line flow matching (`F5-TTS`), two-stage cosine masked discrete synthesis (`MaskGCT`), and dual ultra-fast edge tracks via 4-step mean-velocity distillation or 82M diffusion-free feed-forward synthesis (`ZipVoice-Distill` / `Kokoro-82M`).*

**Three-Track Non-Autoregressive 1-2-1 Architecture Dissection**:

- **One evolutionary thread**: All three tracks discard brittle external phoneme-duration aligners and synthesize full utterances in parallel across continuous spectrograms, discrete codes, or lightweight feed-forward features.
- **Two decisive contrasts**: First, **continuous straight flows (`F5-TTS`) vs. discrete cosine unmasking (`MaskGCT`)**. `F5-TTS` pads text to acoustic frame length with `<filler>` tokens, refines text via ConvNeXt V2, integrates a masked DiT with OT-CFM + Sway Sampling + Dual-CFG (32 NFE default), and vocodes with Vocos. `MaskGCT` stays fully discrete, unmasking Stage 1 (text to semantic codes) and Stage 2 (semantic to acoustic codes) over cosine rounds with complete immunity to AR exposure bias. Second, **few-step distillation (`ZipVoice-Distill`) vs. diffusion-free feed-forward (`Kokoro-82M`)**. Under tight edge budgets, `ZipVoice-Distill` compresses flow matching to 4 NFE via mean-velocity distillation (`23.7×` speedup), while `Kokoro-82M` (Apache-2.0) follows StyleTTS to skip ODE iterations altogether and run well faster than real time on CPU alone.
- **One selection boundary**: Choose `F5-TTS`, `MaskGCT`, or `LongCat-AudioDiT2` for expressive offline zero-shot cloning; choose `ZipVoice-Distill` (4 NFE) or `Kokoro-82M` (ODE-free, Apache-2.0) for low-latency CPU or edge commercial baselines.

Recent NAR and edge TTS advances follow three tracks: few-step distillation, aligner-free infilling, and sub-15 MB on-device synthesis (full lineage and four-layer licenses in [`ecosystem.html#tab-repos`](../site_en/ecosystem.html#tab-repos)):

| Representative Model (Date & License) | Paradigm & Core Mechanism | Steps / Speed & Footprint | Key Benchmarks & Compliance Notes |
|---|---|---|---|
| **LongCat-AudioDiT2** (`2026-12`, **MIT**) | NAR 3.5B / Block-AR 2.5B DiT + **NFT + DMDR 2-step distillation** | **2 steps** at **`33.6× RTFx`** | Seed-TTS-Eval `ZH CER 1.08%`, `ZH SIM-o 0.822`, `ZH-Hard 5.01%` |
| **F5-TTS** (`2410.06885`, `L05` NC) / **Matcha-TTS** (MIT) | ConvNeXt V2 + DiT + **Sway Sampling** / MAS + 1D U-Net | F5 default 32 NFE; ZipVoice-Distill 4 NFE gives `23.7×` speedup | F5-TTS weights inherit Emilia `CC-BY-NC-4.0` |
| **Chatterbox-Flash** (`2605.30748`, MIT) / **MaskGCT** | Prior-calibrated block diffusion / 2-stage cosine masked generation | Chatterbox-Flash **8-step** streaming block diffusion | EN WER `1.96%` (streaming `1.73%`, UTMOS `4.09`); no phoneme aligner |
| **Gradium Phonon** (`2026-12-15`) | Ultra-light edge synthesis (`4.5M / 6.8M / 13M` + `2.7M` codec) | Download as small as **`11.5 MB`** (decimal), 15 languages | Built for browsers, wearables, and MCU storage budgets |
| **KittenTTS 2** (`L22`) / **Kokoro-82M** (**Apache-2.0**) | `1.6-bit` ternary 1.7B / 82M diffusion-free feed-forward | Faster than real time on pure CPU; zero ODE loop | `KittenTTS 2` carries `<\$1M` revenue cap; use `Kokoro-82M` commercially |

<a name="sec-5-2-3"></a>

### 5.2.3 Step-by-Step Mathematical Derivations: OT-CFM, ODE Solvers, Sway Sampling & Dual-CFG

Throughout the book, continuous flow time is denoted $\tau \in [0, 1]$ (`N2`) and classifier-free guidance scale is $w_{\mathrm{cfg}}$ (`N5`). Figure 147 maps the three-stage inference pipeline—masked conditioning, Sway time warping, and CFG extrapolation—before we derive each equation.

![Figure 147: Three stages of modern flow-matching TTS inference—masked context conditioning, Sway non-uniform grid, and CFG velocity guidance](../figures_en/fig147_concept_masked_otcfm_sway_cfg.png)

Figure 147 traces inference end to end: the left panel freezes reference Mel frames ($m=0$) and denoises only the target span ($m=1$); the middle panel shows `Sway (s=-1)` packing over half the nodes into $\tau < 0.30$; the right panel highlights where $w_{\mathrm{cfg}} > 3.5$ overshoots into clipping distortion.

#### Key Equation 4: OT-CFM Straight Path & Masked Speech-Infilling Loss (`E05-05`, `E05-06`)

Given Gaussian noise $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ and target spectrogram $\mathbf{x}_1 \in \mathbb{R}^{L \times D}$, we keep a tiny terminal noise floor $\sigma_{\min} = 10^{-4}$ so the target density never collapses to a Dirac delta. Differentiating the linear interpolant $\psi_\tau$ with respect to $\tau$ yields a constant conditional target velocity $\mathbf{u}_\tau$:

$$
\begin{aligned}
\text{Position:}\quad \psi_\tau(\mathbf{x}_0 \mid \mathbf{x}_1) &= \bigl(1 - (1 - \sigma_{\min})\tau\bigr)\mathbf{x}_0 + \tau \mathbf{x}_1, \\
\text{Velocity:}\quad \mathbf{u}_\tau(\mathbf{x}_0 \mid \mathbf{x}_1) &= \frac{\mathrm{d}\psi_\tau}{\mathrm{d}\tau} = \mathbf{x}_1 - (1 - \sigma_{\min})\mathbf{x}_0
\end{aligned} \tag{5-9}
$$

Here $\tau \in [0, 1]$ is continuous flow time, $\psi_\tau$ is the linear interpolant state, $\mathbf{u}_\tau$ is the constant conditional target velocity, and $\sigma_{\min} = 10^{-4}$ is the tiny terminal noise floor. Zero-shot infilling applies a frame-level binary mask $\mathbf{m}_{\mathrm{bin}} \in \{0, 1\}^L$ ($0$ keeps the prompt, $1$ marks target frames to generate). The network receives the noisy canvas $\psi_\tau$, time $\tau$, text condition $\mathbf{c}$, and unmasked reference $(1-\mathbf{m}_{\mathrm{bin}})\odot\mathbf{x}_1$, computing mean squared velocity error strictly over the $\|\mathbf{m}_{\mathrm{bin}}\|_1 D$ masked entries ($\odot$ is elementwise product; $\Vert\cdot\Vert_F^2$ sums squared errors over all entries):

$$
\mathcal{L}_{\mathrm{OT\text{-}CFM}}(\theta) = \mathbb{E}_{\tau \sim \mathcal{U}[0,1],\, \mathbf{x}_0,\, (\mathbf{x}_1, \mathbf{c})}\!\left[\frac{1}{\|\mathbf{m}_{\mathrm{bin}}\|_1 D} \Bigl\| \mathbf{m}_{\mathrm{bin}} \odot \Bigl(\mathbf{v}_\theta\bigl(\psi_\tau, \tau, \mathbf{c}, (1-\mathbf{m}_{\mathrm{bin}})\odot\mathbf{x}_1\bigr) - \mathbf{u}_\tau\Bigr) \Bigr\|_F^2 \right] \tag{5-10}
$$

Here $\mathbf{v}_\theta$ denotes the parameterized velocity field, $\|\mathbf{m}_{\mathrm{bin}}\|_1 D$ counts all active masked target cells, and $(1-\mathbf{m}_{\mathrm{bin}})\odot\mathbf{x}_1$ supplies unmasked reference audio context. **Quick integer sanity check**: Take the $\sigma_{\min} \approx 0$ limit with $x_0 = 2$ and $x_1 = 6$. At $\tau = 0.5$, the interpolant lands at $(2 + 6)/2 = \mathbf{4}$ and the target velocity is constant at $u = 6 - 2 = \mathbf{4}$. Any prediction error on prompt frames ($m=0$) is zeroed by the mask. If two target cells ($m=1$) miss the velocity by `1` and `-1`, the masked MSE is $(1^2 + (-1)^2)/2 = \mathbf{1}$ with zero gradient leaking into the prompt (`E05-05`).

**1D crossroads tug-of-war: why straight conditionals produce curved marginals (`E05-06`)**: Return to §5.2.1's symmetric bimodal target at $\mu_1 = -2$ and $\mu_2 = +2$ (50% weight each, $\sigma_1 = \sigma_{\min} = 0$). Any straight line passing through $(\tau, x)$ toward $\mu_m$ travels at velocity "remaining distance over remaining time," $u = (\mu_m - x)/(1 - \tau)$:

- **At the origin crossroads $(\tau = 0,\; x = 0)$**: Both modes hold equal `50%` posterior weight. Left pull `-2` and right pull `+2` cancel exactly to **`0`**. Even nudged right to $x = 0.2$, left pull `-2.2` and right pull `+1.8` yield a net velocity of just `-0.2`.
- **Midway lane commitment $(\tau = 0.5,\; x = 0.5)$**: The two modes' halfway centers sit at $-1$ and $+1$. Being `0.5` from $+1$ versus `1.5` from $-1$ (3× closer, a `+4` exponent advantage at variance $0.25$) snaps the right-mode posterior to $e^4/(1+e^4) \approx \mathbf{98\%}$, kicking the velocity sharply up to **`+2.86`** straight toward $+2$.

<details data-pdf-mode="open-compact"><summary>Proof Drawer: Closed-Form Multimodal GMM Marginal Velocity Field (Eq. 5-11; E05-06)</summary>

Consider a Gaussian mixture target $p_1(\mathbf{x}_1) = \sum_{m=1}^{M} \pi_m \mathcal{N}(\boldsymbol{\mu}_m, \sigma_1^2 \mathbf{I})$. Under $\mathbf{X}_\tau = a_\tau \mathbf{X}_0 + \tau \mathbf{X}_1$ where $a_\tau = 1 - (1-\sigma_{\min})\tau$, each component has marginal variance $s_\tau^2 = a_\tau^2 + \tau^2\sigma_1^2$. Weighting bivariate Gaussian conditional expectations by Bayes posterior $p(m \mid \mathbf{x}, \tau)$ yields the exact marginal velocity field:

$$
\begin{aligned}
p(m \mid \mathbf{x}, \tau) &= \frac{\pi_m \exp\!\left(-\|\mathbf{x} - \tau \boldsymbol{\mu}_m\|_2^2 / (2 s_\tau^2)\right)}{\sum_{j=1}^{M} \pi_j \exp\!\left(-\|\mathbf{x} - \tau \boldsymbol{\mu}_j\|_2^2 / (2 s_\tau^2)\right)}, \\
\mathbf{v}_\tau(\mathbf{x}) &= \sum_{m=1}^{M} p(m \mid \mathbf{x}, \tau)\,\mathbb{E}\!\left[\mathbf{X}_1 - (1-\sigma_{\min})\mathbf{X}_0 \;\middle|\; \mathbf{X}_\tau = \mathbf{x},\, m\right] \\
&= \sum_{m=1}^{M} p(m \mid \mathbf{x}, \tau)\left[\boldsymbol{\mu}_m + \frac{\tau \sigma_1^2 - (1-\sigma_{\min}) a_\tau}{s_\tau^2}(\mathbf{x} - \tau \boldsymbol{\mu}_m)\right]
\end{aligned} \tag{5-11}
$$

Setting $\sigma_1 = \sigma_{\min} = 0$ immediately recovers the 1D intuition $(\mu_m - x)/(1-\tau)$.

</details>

#### Key Equation 5: ODE Solvers (Euler vs. Midpoint) & Sway Sampling (`E05-06`, `E05-07`)

Inference integrates from noise $\mathbf{x}_0$ along a time grid $0 = \tau_0 < \dots < \tau_N = 1$ with steps $\Delta\tau_k = \tau_{k+1} - \tau_k$. **First-order Euler** marches blindly along the starting tangent and drifts on curves. **Second-order Midpoint (RK2)** probes halfway first, evaluates the slope at the midpoint, and then takes the full step, upgrading global convergence from $\mathcal{O}(1/N)$ to $\mathcal{O}(1/N^2)$:

$$
\begin{aligned}
\mathrm{Euler:}\quad & \mathbf{x}_{k+1} = \mathbf{x}_k + \Delta\tau_k\,\tilde{\mathbf{v}}_\theta(\mathbf{x}_k, \tau_k), \\
\mathrm{Midpoint:}\quad & \mathbf{x}_{k+1/2} = \mathbf{x}_k + \frac{\Delta\tau_k}{2}\,\tilde{\mathbf{v}}_\theta(\mathbf{x}_k, \tau_k), \\
& \mathbf{x}_{k+1} = \mathbf{x}_k + \Delta\tau_k\,\tilde{\mathbf{v}}_\theta\!\left(\mathbf{x}_{k+1/2},\, \tau_k + \frac{\Delta\tau_k}{2}\right)
\end{aligned} \tag{5-12}
$$

Here $\mathbf{x}_k$ and $\mathbf{x}_{k+1/2}$ denote the step-$k$ state and half-step probe, $\Delta\tau_k = \tau_{k+1}-\tau_k$ is the step size, and $\tilde{\mathbf{v}}_\theta$ is the guided inference velocity field. **Quick sanity check**: Integrate $\dot{x} = x,\; x(0)=1$ (exact solution $e \approx 2.72$) in one step. Euler gives `1 + 1 = 2.0` (error `0.72`). Midpoint probes half a step to `1.5`, then advances to `1 + 1.5 = 2.5` (cutting error over `3×`). At matched compute (`NFE = 32` in `E05-06`), Midpoint beats Euler by **`12.7×`**. To compress further to 1–2 NFE, **MeanFlow** trains the network to predict interval-averaged velocity directly so distillation jumps curves in one or two shots (see [Chapter 14](14_streaming-serving-edge.md)).

Because trajectory curvature concentrates near $\tau \approx 0$, F5-TTS (`arXiv:2410.06885`) introduces **Sway Sampling**. It subtracts a diagonal from a quarter-cosine arc to build a zero-endpoint arch $h(u) = \cos(\frac{\pi}{2}u) - 1 + u$, then presses it downward with $s \in [-1, 0)$ to cluster nodes early at zero extra NFE:

$$
f_{\mathrm{sway}}(u; s) = u + s\left(\cos\!\left(\frac{\pi}{2} u\right) - 1 + u\right), \qquad u \in [0, 1] \tag{5-13}
$$

Here $u \in [0, 1]$ is the uniform grid coordinate, $s \in [-1, 0)$ is the front-loading skew parameter, and $f_{\mathrm{sway}}(u; s)$ is the warped non-uniform flow time. At the default $s = -1$, Eq. `(5-13)` simplifies to $1 - \cos(\frac{\pi}{2}u)$. In an 8-step grid, the first four interior nodes all land inside $\tau < 0.30$ (doubling early density from `29%` to **`57%`**) and cut `E05-07` error by `7.0%` for free. Pushing $s < -1$ turns the initial derivative negative, reversing flow time illegally.

<details data-pdf-mode="open-compact"><summary>Proof Drawer: Sway Sampling Derivative and Non-Reversing Monotonicity Bounds (Eq. 5-14; E05-07)</summary>

Differentiating Eq. (5-13) with respect to $u$ gives:

$$
f'_{\mathrm{sway}}(u; s) = 1 + s\left(1 - \frac{\pi}{2}\sin\!\left(\frac{\pi}{2} u\right)\right) \tag{5-14}
$$

Since the parenthesized term spans $[1 - \pi/2,\; 1]$ over $u \in [0, 1]$, enforcing $f'_{\mathrm{sway}} \ge 0$ everywhere yields the exact valid range $s \in [-1,\; 2/(\pi - 2)] \approx [-1, 1.75]$, with $s = 0$ recovering a uniform grid.

</details>

#### Key Equation 6: Classifier-Free Guidance (CFG) & MegaTTS 3 Dual-CFG (`E05-08`)

At inference, **CFG** (`arXiv:2207.12598`) starts from the unconditional velocity $\mathbf{v}_\theta(\cdot, \varnothing)$—learned via random condition dropout during training—and extrapolates along the conditional difference by factor $w_{\mathrm{cfg}}$ to sharpen phoneme boundaries. Note that many codebases pass `cfg_strength` $\alpha = w_{\mathrm{cfg}} - 1$, so `cfg_strength = 2.0` corresponds to $w_{\mathrm{cfg}} = 3.0$ here:

$$
\tilde{\mathbf{v}}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) = (1 - w_{\mathrm{cfg}})\,\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing) + w_{\mathrm{cfg}}\,\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) = \mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing) + w_{\mathrm{cfg}}\bigl(\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) - \mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing)\bigr) \tag{5-15}
$$

Here $\mathbf{v}_\theta(\cdot, \varnothing)$ and $\mathbf{v}_\theta(\cdot, \mathbf{c})$ are unconditional and conditional velocity predictions, $w_{\mathrm{cfg}}$ is the guidance scale, and $\tilde{\mathbf{v}}_\theta$ is the extrapolated velocity. **Quick integer sanity check**: Place a target vowel at `10`, with unconditional velocity $v_u = 2$ and under-conditioned velocity $v_c = 6$ (difference `4`). Setting $w_{\mathrm{cfg}} = 1$ stops muffled at `6`; $w_{\mathrm{cfg}} = 2$ nails `2 + 2 × 4 = 10`; cranking $w_{\mathrm{cfg}} = 8$ blasts to `2 + 8 × 4 = 34`, shoving formants past `0 dBFS` into harsh metallic clipping. Keep production guidance inside $w_{\mathrm{cfg}} \in [2.0, 3.0]$.

A single scalar $w_{\mathrm{cfg}}$ couples articulation clarity with accent intensity. **MegaTTS 3** (`arXiv:2502.18924`) splits conditioning into text $\mathbf{c}_{\mathrm{txt}}$ and speaker timbre $\mathbf{c}_{\mathrm{spk}}$, applying separate weights $w_{\mathrm{txt}}$ and $w_{\mathrm{spk}}$ via a telescoping sum. Subtracting the intermediate velocity $\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \varnothing)$ in the second term guarantees exact recovery of the joint velocity at $w_{\mathrm{txt}} = w_{\mathrm{spk}} = 1$ without double-counting text:

$$
\tilde{\mathbf{v}}_\theta = \mathbf{v}_\theta(\varnothing, \varnothing) + w_{\mathrm{txt}}\bigl(\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \varnothing) - \mathbf{v}_\theta(\varnothing, \varnothing)\bigr) + w_{\mathrm{spk}}\bigl(\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \mathbf{c}_{\mathrm{spk}}) - \mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \varnothing)\bigr) \tag{5-16}
$$

Here $w_{\mathrm{txt}}$ and $w_{\mathrm{spk}}$ independently scale the pure text delta and pure timbre delta above the fully unconditional baseline $\mathbf{v}_\theta(\varnothing, \varnothing)$. **Quick integer sanity check**: Let unconditional velocity be `0`, text-only be `3` (pure text delta `+3`), and joint text+speaker be `5` (pure speaker delta `+2`). Setting $w_{\mathrm{txt}} = 2,\; w_{\mathrm{spk}} = 3$ immediately yields `0 + 2 × 3 + 3 × 2 = 12`. Dual-CFG requires three forward passes per step (50% more compute than standard CFG) and independent dropout of both conditions during training.

![Figure 5-SVG-2: OT-CFM bimodal crossroads tug-of-war and Dual-CFG telescoping vector extrapolation](../figures_en/svg/svg_ch05_flow_crossroads.svg)

Figure 5-SVG-2 visualizes the early bimodal turn on the left and the head-to-tail Dual-CFG vector decomposition on the right, showing how text clarity and timbre strength scale cleanly without double-counting.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab03_flow_matching_ode.html?embed=1&lang=en" data-sim-title="Lab 3: OT-CFM Straight Flow, 1–2 Step Distillation & CFG Overshoot">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Lab 3: OT-CFM Straight Flow, 1–2 Step Distillation &amp; CFG Overshoot
      <span class="sim-embed-sub">Lazy-loaded · Switch 5 presets, tune NFE &amp; w_cfg sliders, and audition both failure modes</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Launch Interactive Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab03_flow_matching_ode.html?lang=en" target="_blank" rel="noopener">Open in new tab</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Lab 3 Hands-On Guide** ([offline link](../assets/readme/lab/lab03_flow_matching_ode.html?lang=en)): Compare `OT-CFM` against `VP-SDE` drift at `NFE = 2/4/8`, toggle `2-Step MeanFlow` to inspect distilled jumps, and drag $w_{\mathrm{cfg}}$ to `8.0` to hear formant clipping directly.

In discrete non-autoregressive synthesis, **MaskGCT** (`arXiv:2409.00750`) drops explicit phoneme aligners and unmasks tokens in two stages (`T2S` then `S2A`) along a cosine schedule $\gamma(r/R) = \cos(\frac{\pi r}{2R})$, retaining $M_r = \mathrm{round}(L \cdot \gamma(r/R))$ masked slots at round $r$. Early rounds lock only the highest-confidence vowel anchors (just `8` of `100` slots across the first two rounds of `E05-09`), while the final two rounds rapidly fill `38` fine-grained slots—preventing early missteps from snowballing while remaining immune to repetition loops.

<a name="sec-5-2-4"></a>

### 5.2.4 Quantitative Figures, CFG Audition & `omni-lab toy 05`

![Figure 31: ODE step-error convergence across vector fields and few-step distillation latency reduction](../figures_en/fig31_ch06_otcfm_nfe_tradeoff.png)

Figure 31 confirms the first-order $\mathcal{O}(1/N)$ Euler slope versus second-order $\mathcal{O}(1/N^2)$ Midpoint slope on the left, while the right panel shows CFG distillation combined with 1–2 step flow distillation compressing acoustic integration below `31 ms`.

![Figure 32: Spectral formant amplification, high-frequency ripple, and distortion-alignment tradeoff from CFG 1 to 8](../figures_en/fig32_ch06_cfg_formant_overshoot.png)

Figure 32 brings Eq. `(5-15)` into the frequency domain: $w_{\mathrm{cfg}} = 2.0$ keeps crisp peaks safely below `0 dBFS`, whereas $w_{\mathrm{cfg}} = 5.0 / 8.0$ breaches full scale and injects harsh `3–8 kHz` spectral ripple.

> **10-Second Micro-Toy (`omni-lab toy 05`) + Group B Real Female Voice CFG Audition (shared gain `0.9565`)**: Lower your volume before playing `w8`. Run `.venv/bin/python scripts/omni_lab.py toy 05` (supports `--in your_voice.wav` for your own voice; adding `--student` reuses and verifies the dual-condition CFG velocity stub from [Chapter 8 `E08-05`](../exercises_en/ex08_music-sfx-av-generation.md#e08-05)) to synthesize `w=1 muffled / w=3 balanced / w=8 clipped` clips. The bundled clips below come from [`generate_ch06_audio.py`](../codes/chapters/ch06/examples/generate_ch06_audio.py) modulating a real English female source; compare them with two LibriVox readings (Public Domain Mark 1.0, [rv_002_50.wav](../assets/audio/real_voice/rv_002_50.wav), [rv_002_80.wav](../assets/audio/real_voice/rv_002_80.wav)) to hear natural breath:

| Audio Clip (2.40 s, real female source) | $w_{\mathrm{cfg}}$ | RMS / Peak (dBFS) | Clipping / HF Share ($\ge 2.4$ kHz) | Listening Focus |
|---|---:|---:|---:|---|
| [ch06_cfg_w1_under.wav](../codes/chapters/ch06/audio/ch06_cfg_w1_under.wav) | $1.0$ | `-20.10` / `-3.74` | `0.00%` / `0.25%` | High-frequency roll-off; muffled and veiled |
| [ch06_cfg_w3_balanced.wav](../codes/chapters/ch06/audio/ch06_cfg_w3_balanced.wav) | $3.0$ | `-18.02` / `-1.90` | `0.00%` / `3.72%` | Crisp, natural, zero-clipping baseline |
| [ch06_cfg_w8_overshoot.wav](../codes/chapters/ch06/audio/ch06_cfg_w8_overshoot.wav) | $8.0$ | **`-5.60`** / `-1.11` | **`14.36%`** / **`17.14%`** | `+12.42 dB` louder than `w3`; harsh metallic hard clipping |

![Figure 33: Seed-TTS-Eval zero-shot cloning Pareto frontier of intelligibility and speaker similarity](../figures_en/fig33_ch06_seed_tts_frontier.png)

Figure 33 (teal circles open, blue triangles closed, brick-red star human reference; top-right is better) underscores two evaluation rules. First, beating human `SIM-o` (`0.755`) does not prove higher naturalness—it often means cloning static timbre too rigidly. Second, clean read-speech sets are nearly saturated, so selection must add `test-hard`, multilingual `CV3-Eval`, `TTSDS2` (where matched-panel `F5-TTS` $3.33 \pm 0.14$ and `MaskGCT` $3.28 \pm 0.14$ overlap heavily, reinforcing why cross-panel MOS is invalid), and live blind arenas. Quarterly snapshots and commercial matrices live in [`ecosystem.html#tab-sota`](../site_en/ecosystem.html#tab-sota) and [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json).

---

<a name="sec-5-3"></a>

## 5.3 Pre-TTS Text Hygiene: Spoken Rewriting, Polyphone G2P & Forbidden-Token Masking

Even when acoustic WER drops below `1%`, over half of live Voice Agent embarrassments happen at the LLM-to-TTS boundary: reading `**important**` as *"asterisk asterisk important,"* spelling out raw URLs, or mispronouncing heteronyms like English *lead* or Mandarin *yínháng hángyè*. LLMs write two-dimensional visual markup, whereas speech is a linear, un-rewound stream—and unfamiliar punctuation tokens trigger §5.1's entropy-spike skips.

<a name="sec-5-3-1"></a>

### 5.3.1 Three-Layer Defense in Depth: Spoken Alignment, Hard Masking & Two-Stage Normalization

Production Voice Agents place three defenses ahead of acoustic synthesis:

- **Upstream Spoken-Style Alignment**: `Ready to Speak` (`arXiv:2609.01246`) fine-tunes the LLM with spoken-style preferences so it writes naturally speakable prose rather than relying on fragile post-hoc stripping.
- **Midstream Decoding Hard Mask (`forbidden_tokens`)**: Engines like MiniCPM-o 4.5 (`2604.27393`) and vLLM clamp formatting logits (`*`, `#`, `` ` ``, `|`) to $-\infty$ before every Softmax, mathematically guaranteeing zero markup leakage.
- **Downstream Non-Standard Word (NSW) Normalization & G2P**: **NSWs**—dates, currencies, version numbers—cannot be read literally. Microsecond deterministic **WFSTs** (such as `WeTextProcessing`, the exact inverse of [Chapter 4 §4.2.4](04_asr-translation-speaker.md#sec-4-2-4)'s `Post-ASR ITN`; see also end-to-end ASR normalizer `CPPF`, `2309.07413`) handle regular templates, while ambiguous spans like `1/2` (fraction vs. date) route to few-shot neural normalizers such as `PolyNorm` (`2511.03080`).

<a name="sec-5-3-2"></a>

### 5.3.2 Core Mathematical Derivations: Exact Forbidden-Token Renormalization & `g2pW` Candidate Masking

#### Key Equation 7: Exact Decoding-Time `forbidden_tokens` Renormalization (`E05-11`)

Let the raw step distribution be $P_{\mathrm{raw}}(k) = \exp(z_k / T_{\mathrm{temp}}) / Z_{\mathrm{raw}}$, where the forbidden formatting set $\mathcal{F}$ absorbs total probability mass $P_{\mathcal{F}} = \sum_{j \in \mathcal{F}} P_{\mathrm{raw}}(j) < 1$. Setting every forbidden logit to $-\infty$ rescales all surviving spoken tokens uniformly, keeping their pairwise probability ratios untouched:

$$
\begin{aligned}
P_{\mathrm{masked}}(k)
&= \frac{\exp(\tilde{z}_k / T_{\mathrm{temp}})}{\sum_{j \notin \mathcal{F}} \exp(z_j / T_{\mathrm{temp}}) + \sum_{j \in \mathcal{F}} \exp(-\infty)}
= \frac{\exp(z_k / T_{\mathrm{temp}})}{Z_{\mathrm{raw}}(1 - P_{\mathcal{F}})} \\
&= \frac{P_{\mathrm{raw}}(k)}{1 - P_{\mathcal{F}}}, \qquad P_{\mathrm{masked}}(j) = 0 \quad (\forall j \in \mathcal{F})
\end{aligned} \tag{5-17}
$$

Here $\mathcal{F}$ is the forbidden markup set, $P_{\mathcal{F}}$ is its original mass, $Z_{\mathrm{raw}}$ is the raw partition function, and $P_{\mathrm{masked}}(k)$ is the renormalized valid-token probability.

**Quick integer sanity check**: Suppose forbidden tokens `**` and `#` consume `60%` of the raw distribution, leaving `24%` for *"hello"* and `16%` for *"world"* (a `3:2` ratio). Masking the markup leaves a `40%` valid pool. Dividing by `0.4` (`2.5×` scaling) promotes *"hello"* to **`60%`** and *"world"* to **`40%`**, preserving the exact `3:2` ratio (`E05-11`). If your UI must still render rich Markdown tables or JSON tool calls, split the **display stream** from the **speech stream** instead of masking `{}` or `*` globally.

#### Key Equation 8: Mandarin Polyphone `g2pW` Candidate-Masked Weighted Softmax (`E05-12`)

Unconstrained classification across all 1,300+ tonal Mandarin syllables $\mathcal{P}_{\mathrm{all}}$ can assign a character a pronunciation that does not exist in any dictionary. **`g2pW`** (`arXiv:2203.10430`) combines contextual hidden state $\mathbf{h}_i$, syllable template $\mathbf{u}_p$, and dictionary frequency prior $w_{c_i, p} \ge 0$, using an indicator mask $\mathbb{I}[p \in \mathcal{C}(c_i)]$ to lock predictions strictly inside character $c_i$'s legal reading set $\mathcal{C}(c_i)$:

$$
P_{\mathrm{g2pW}}\!\left(p \;\middle|\; \mathbf{h}_i, c_i\right) = \frac{\mathbb{I}[p \in \mathcal{C}(c_i)]\, w_{c_i, p}\exp\!\left(\mathbf{u}_p^\top \mathbf{h}_i\right)}{\sum_{q \in \mathcal{C}(c_i)} w_{c_i, q}\exp\!\left(\mathbf{u}_q^\top \mathbf{h}_i\right)} \tag{5-18}
$$

Here $\mathcal{C}(c_i)$ is the dictionary set of legal pronunciations for character $c_i$, $\mathbf{h}_i$ is the contextual hidden state, $\mathbf{u}_p$ is syllable template $p$, and $w_{c_i,p}$ is the lexicon prior weight.

**Quick sanity check**: The same context-disambiguation problem hits both English heteronyms (*read* `/riːd/` vs. `/rɛd/`, *lead* `/liːd/` vs. `/lɛd/`) and Mandarin polyphones. In `E05-12`, the Mandarin character `xíng`/`háng` permits only those two readings in `g2pW`. Unconstrained Softmax lets an illegal high-logit syllable hijack `70%` of the mass, causing a misread. Candidate masking zeroes all illegal syllables and cleanly selects `háng` (`69%` vs. `31%`). For rare surnames, brand names, or tricky heteronyms, production engines (`CosyVoice 3`, `IndexTTS`) add **inline pronunciation overrides** (`E05-13`) without retraining.

![Figure 108: Four-stage Pre-TTS text hygiene pipeline and its strict inverse symmetry with Post-ASR ITN](../figures_en/fig108_concept_pre_tts_text_hygiene.png)

Figure 108 lays out the four Pre-TTS defense stages and highlights their strict inverse pairing with Chapter 4's `Post-ASR ITN`; production test suites should run both directions as paired regression tests.

---

<a name="sec-5-4"></a>

## 5.4 Paralinguistic Disentanglement, Multi-Speaker Podcasts & Local Voice Editing

Once a system speaks accurately, clones reliably, and avoids markup glitches, three capabilities define expressive synthesis: **attribute disentanglement** (separating content, prosody, and timbre), **multi-speaker dialogue synthesis** (capturing overlaps and pitch convergence), and **zero-shot local speech editing**.

<a name="sec-5-4-1"></a>

### 5.4.1 Attribute Factorization & Audio Pack v2 Same-Text Four-Emotion Audition

Standard cloning entangles timbre, emotion, and speaking rate inside one reference clip—swapping in a cheerful prompt accidentally imports an unfamiliar voice too. **NaturalSpeech 3**'s **FACodec** (`arXiv:2403.03100`) uses phoneme/$f_0$/speaker bottlenecks and gradient reversal layers to force these subspaces near-orthogonal, while **Vevo / Vevo2** (`2502.07243`, `2508.16332`) achieve label-free disentanglement via self-supervised codebooks. In `E05-14`, orthogonal factorization slashes cross-attribute linear predictability $R^2$ from `75.9%` down to **`3.8%`**—a `95%` drop in timbre leakage.

> **Audio Pack v2 Same-Speaker, Same-Text Four-Emotion Audition (strictly shared `export_gain = 1.004`)**: Lower your volume before listening. These four `16 kHz` WAVs come from `omni_audio_pack_v2` (`controlled_tts_demo` offline controlled synthetic teaching pairs—explicitly labeled by provenance, never passed off as human studio recordings). Every track speaks the exact same Mandarin sentence (*"Let's discuss the new plan in the conference room at 3 p.m. today"*). Listen top to bottom to verify how emotion alone cleanly separates three physical measurements while voice identity and wording stay locked: duration follows `sad > neutral > happy > angry`, whereas median $f_0$ and $f_0$ IQR rise strictly as `sad < neutral < happy < angry`:

| Audio Track (16 kHz, same speaker & text, shared gain) | Duration | Median $f_0$ / $f_0$ IQR | RMS (dBFS) | Listening Focus (Fixed Timbre & Text) |
|---|---:|---:|---:|---|
| [emo_same_text_sad.wav](../assets/audio/v2/scenes/emo_same_text_sad.wav) | **`4.99 s`** | `148 Hz` / `71 Hz` | `-18.5` | Slowest pace, lowest pitch, narrowest contour, darkest spectrum |
| [emo_same_text_neutral.wav](../assets/audio/v2/scenes/emo_same_text_neutral.wav) | `3.24 s` | `237 Hz` / `104 Hz` | `-18.1` | Neutral meeting-announcement cadence and pitch baseline |
| [emo_same_text_happy.wav](../assets/audio/v2/scenes/emo_same_text_happy.wav) | `2.57 s` | `310 Hz` / `146 Hz` | `-17.8` | Faster pace, lifted pitch, lively intonation swings |
| [emo_same_text_angry.wav](../assets/audio/v2/scenes/emo_same_text_angry.wav) | **`2.09 s`** | **`356 Hz` / `183 Hz`** | `-17.6` | Fastest delivery, highest stressed pitch, sharp 4–8 kHz energy |

> **Cross-Speaker Contrast Note**: If you instead compare real human clips across *different* speakers (such as the three arousal tracks in [`MANIFEST.json`](../codes/chapters/ch06/audio/MANIFEST.json)), a high-arousal male voice can still exhibit a lower absolute $f_0$ than a neutral female voice. That is precisely why disentangled architectures separate speaker baseline pitch range from speaking rate, pitch excursion, and spectral brightness.

<a name="sec-5-4-2"></a>

### 5.4.2 Multi-Speaker Podcasts & Zero-Shot Local Voice Editing

Stitching single-speaker clips with fixed `500 ms` silence gaps sounds unmistakably robotic. Natural conversation combines **asymmetric Floor Transfer Offset (FTO)**—around `+150–250 ms` for smooth turn handoffs, turning negative during backchannels and interruptions—with **cross-turn pitch entrainment**. Incoming speakers subtly converge toward the prior speaker's pitch. **Sesame CSM**, **Dia / Dia2**, **FireRedTTS-2**, **MOSS-TTS**, and Chapter 17's **VibeVoice / VoxCPM2** fold multi-turn text and audio history into one unified context to schedule dual-track overlaps in a single pass (isolated deployment and multi-turn podcast recipes `ARCH-35` live in [`HB-02 §4`](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md#sec-4)).

![Figure 109: Multi-speaker podcast synthesis comparing naive silence stitching against negative-FTO overlap scheduling and cross-turn pitch entrainment](../figures_en/fig109_concept_podcast_dialogue_prosody.png)

Figure 109 exposes the gap between stitched monologues and natural podcasts: three colored negative-FTO overlap bands (`-700 ms` backchannel, `-260 ms` laugh interruption, totaling `11.6%` overlap) plus soft pitch entrainment ($\alpha_{\mathrm{ent}} = 0.25$) remove the abrupt jumps seen in the middle panel.

**How Does a Unidirectional Causal Transformer Perform Bidirectional Local Editing? — VoiceCraft 4-Step Walkthrough**. Using only left-to-right attention, how can a model replace a middle phrase in recorded audio, match both left pacing and right tail prosody, and freely change phrase length? Take our bundled Audio Pack v2 clip [`hero_en_cafe_clean_3200ms.wav`](../assets/audio/v2/hero/hero_en_cafe_clean_3200ms.wav) (`3.20 s`, `-18.0 dBFS`, closing clause `"...send it to the third-floor cafe"`, lower volume first). Consider editing a bracketed span—as in `"Deliver to [the third-floor cafe] please"`—to swap the 10-frame span **`[the third-floor cafe]`** for the longer 14-frame destination **`"the fourth-floor conference hall"`** in four steps (formalized in Eq. 5-21 below and `E05-16`):

1. **Segment into three blocks**: Split the discrete codec sequence along time into left context $\mathbf{L}$ (`"Deliver to"`, `6` frames), edited span $\mathbf{E}$ (`"the third-floor cafe"`, `10` frames), and right context $\mathbf{R}$ (`"please"`, `4` frames), totaling `20` frames.
2. **Relocate the gap to the tail**: Drop old span $\mathbf{E}$, leave a single `<MASK>` placeholder in its slot, pull right context $\mathbf{R}$ directly after `<MASK>`, and append a second `<MASK>` as the generation prompt. The rearranged causal prefix becomes **`[ L("Deliver to") , <MASK> , R("please") , <MASK> ]`**.
3. **Variable-length causal continuation**: Generate new acoustic codes $\mathbf{E}_{\mathrm{new}}$ for `"the fourth-floor conference hall"` after the second `<MASK>` until the decoder emits `<END>` (`14` frames). Because both $\mathbf{L}$ and $\mathbf{R}$ sit strictly to the **left**, the standard lower-triangular causal mask attends to both left trailing acoustics and right onset acoustics without a fixed `10`-frame cage.
4. **Lossless splice-back**: Strip `<MASK>` and `<END>`, then splice the `14`-frame $\mathbf{E}_{\mathrm{new}}$ back between $\mathbf{L}$ and $\mathbf{R}$ to form a `24`-frame sequence **`[ L("Deliver to") , E_new("the fourth-floor conference hall") , R("please") ]`**. Unedited audio stays bit-exact while breath and cadence blend naturally across both seams.

Zero-shot voice conversion and local editing fall into three practical routes:

| Application Route | Representative Models & Sources | Core Mechanism & License Notes |
|---|---|---|
| **Zero-Shot Voice Conversion (VC)** | `kNN-VC` (MIT), `OpenVoice`, `Vevo`, `Seed-VC` | Training-free nearest neighbors, cross-lingual tone transfer, disentangled flow; note `Seed-VC` is `GPL-3.0` (`L23`) |
| **Causal Local Word Editing** | **VoiceCraft** (`2403.16973`) | Moves the edited span to sequence end so a causal Transformer sees both left and right context (`E05-16`); non-commercial CPML weights (`L24`) |
| **Instruction Editing & Watermarking** | `FluentEditor2`, `SSR-Speech`, **Step-Audio-EditX** (`2511.03601`) | Local infilling, watermark-aware editing, and Apache-2.0 iterative natural-language emotion/laughter edits |

<details data-pdf-mode="open-compact"><summary>Proof Drawer: Attribute Orthogonality Probe, Podcast FTO/Entrainment & VoiceCraft Rearrangement (Eqs. 5-19 – 5-21)</summary>

**(1) Attribute Orthogonality & Linear Leakage Probe (Eq. 5-19; `E05-14`)**: For $N$ standardized attribute embeddings $\tilde{\mathbf{Z}}_a \in \mathbb{R}^{N \times d_a}$ and $\tilde{\mathbf{Z}}_b \in \mathbb{R}^{N \times d_b}$, the normalized cross-correlation Frobenius norm and cross-subspace ridge-regression $R^2$ are:

$$
\|\mathbf{R}_{ab}\|_F^{\mathrm{norm}} = \frac{1}{\sqrt{d_a d_b}}\left\|\frac{1}{N}\tilde{\mathbf{Z}}_a^\top \tilde{\mathbf{Z}}_b\right\|_F \in [0, 1], \qquad R^2(a \to b) = 1 - \frac{\|\tilde{\mathbf{Z}}_b - \tilde{\mathbf{Z}}_a \hat{\mathbf{W}}_{a\to b}\|_F^2}{\|\tilde{\mathbf{Z}}_b\|_F^2} \tag{5-19}
$$

where $\hat{\mathbf{W}}_{a\to b} = (\tilde{\mathbf{Z}}_a^\top \tilde{\mathbf{Z}}_a + \lambda N \mathbf{I})^{-1}\tilde{\mathbf{Z}}_a^\top \tilde{\mathbf{Z}}_b$ ($\lambda = 10^{-4}$).

**(2) Podcast FTO & Cross-Turn Pitch Entrainment (Eq. 5-20; `E05-15`)**: Turn $m$ starts offset by $\mathrm{FTO}_m$ from the previous main turn's end $t_{\mathrm{end}}^{\mathrm{prev}}$ (negative for overlap). With entrainment factor $\alpha_{\mathrm{ent}} \in [0, 0.35]$:

$$
t_{\mathrm{start}}^{(m)} = \max\!\left(0,\; t_{\mathrm{end}}^{\mathrm{prev}} + \mathrm{FTO}_m\right), \qquad f_0^{(m),\mathrm{eff}} = \begin{cases} (1 - \alpha_{\mathrm{ent}}) f_0^{(m),\mathrm{base}} + \alpha_{\mathrm{ent}} f_0^{\mathrm{prev},\mathrm{eff}}, & \text{if } m \ge 1 \text{ and } \mathrm{spk}_m \ne \mathrm{spk}_{\mathrm{prev}}, \\ f_0^{(m),\mathrm{base}}, & \text{otherwise} \end{cases} \tag{5-20}
$$

Short backchannels finishing before the main turn ends do not overwrite the main floor clock or prior main-speaker reference.

**(3) VoiceCraft Bidirectional Rearrangement (Eq. 5-21; `E05-16`)**: Splitting codec grid $\mathbf{C} \in \mathbb{Z}^{T \times Q}$ at edit span $[a, b)$ into left context $\mathbf{L}$, edited span $\mathbf{E}$, and right context $\mathbf{R}$, VoiceCraft relocates the edited span to the tail so a causal Transformer generates variable-length replacement $\mathbf{E}_{\mathrm{new}}$:

$$
\tilde{\mathbf{C}}_{\mathrm{VC}} = \bigl[\,\mathbf{L},\; \langle\mathrm{MASK}\rangle,\; \mathbf{R},\; \langle\mathrm{MASK}\rangle,\; \mathbf{E}_{\mathrm{new}},\; \langle\mathrm{END}\rangle\,\bigr] \tag{5-21}
$$

Stripping the sentinel tokens stitches $\mathbf{E}_{\mathrm{new}}$ seamlessly back between $\mathbf{L}$ and $\mathbf{R}$.

</details>

<a id="sec-5-4-3"></a>
<a id="sec-5-4-4"></a>

<details data-pdf-mode="open-compact"><summary>Optional Advanced Reading: Pronunciation Assessment (CAPT), Segmentation-Free GOP-SF & Singing QA (Eqs. 5-22 – 5-24)</summary>

`GOP-SF` powers both language-learning pronunciation coaching and **pre-release automated TTS pronunciation QA**, catching polyphone errors and swallowed syllables without brittle hard alignment. Classic forced-alignment $\mathrm{GOP}_{\mathrm{FA}}$ relies on a prior frame window $[t_1, t_2)$, averaging the log-posterior gap between target phoneme $p$ and the strongest non-blank competitor $q \in \mathcal{V}$ (`0` is perfect; more negative is worse):

$$
\mathrm{GOP}_{\mathrm{FA}}(p;\, t_1, t_2) = \frac{1}{t_2 - t_1}\sum_{t=t_1}^{t_2-1}\left(\ln P(p \mid \mathbf{x}_t) - \max_{q \in \mathcal{V}} \ln P(q \mid \mathbf{x}_t)\right) \le 0 \tag{5-22}
$$

Just a 1–2 frame rate shift causes stale forced windows to falsely penalize accurate speech. Cao et al. (`arXiv:2507.16838`) eliminate hard boundaries via **segmentation-free CTC-GOP (`GOP-SF`)**, reusing Chapter 4's CTC forward–backward variables $\alpha_t(s), \beta_t(s)$ (expanded length $S = 2U + 1$, [§4.1.1](04_asr-translation-speaker.md#sec-4-1-1)) to marginalize over all valid alignments:

$$
\ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) = \mathrm{logsumexp}\!\bigl(\alpha_{T-1}(S-1),\; \alpha_{T-1}(S-2)\bigr), \qquad \sum_{s=0}^{S-1}\exp\!\bigl(\alpha_t(s) + \beta_t(s) - \ln P_{\mathrm{CTC}}(\mathbf{y}\mid\mathbf{X})\bigr) = 1 \tag{5-23}
$$

Substituting every candidate phoneme $q \in \mathcal{V}$ into target slot $u$ to form $\mathbf{y}_{u \leftarrow q}$ yields the utterance-level log posterior ratio `GOP-SF` and its max-competitor variant `GOP-SF-max`:

$$
\begin{aligned}
\mathrm{GOP}_{\mathrm{SF}}(u;\, \mathbf{y}, \mathbf{X}) &= \ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) - \mathrm{logsumexp}_{q \in \mathcal{V}}\!\left(\ln P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X})\right) \le 0, \\
\mathrm{GOP}_{\mathrm{SF\text{-}max}}(u;\, \mathbf{y}, \mathbf{X}) &= \ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) - \max_{q \in \mathcal{V}} \ln P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X}) \le 0
\end{aligned} \tag{5-24}
$$

In `E05-17`, shifting `/ae/` right by one frame drops stale-window $\mathrm{GOP}_{\mathrm{FA}}$ to `-1.51` (false alarm), while full-path $\mathrm{GOP}_{\mathrm{SF}}$ stays clean at `-0.01` and penalizes only a genuine `/e/` mispronunciation (`-4.76`). Production pipelines add Top-$K$ competitor pruning for speed; interpretable coaching and singing QA extend via `TextPA` (`2509.14187`), `VocalCritic` (`2512.02523`), and `Sing-MD` (`2512.06999`).

![Figure 34: Forced-alignment GOP-FA versus segmentation-free GOP-SF under boundary drift](../figures_en/fig34_ch06_capt_gop_scoring.png)

Figure 34 shows how stale window `[2, 4)` absorbs a `/k/` frame and crashes `GOP-FA`, while `GOP-SF` marginalizes smoothly over the shifted `[3, 5)` span.

</details>

---

<a name="sec-5-5"></a>

## 5.5 Failure-Mode Summary, Reward Interface (Zero RL Derivation) & Workbook

<a name="sec-5-5-1"></a>

### 5.5.1 Four-Dimensional Reward Interface for Upstream RL & Flow Post-Training

Flagship systems (CosyVoice 3, IndexTTS 2.5, LongCat-AudioDiT2) routinely follow pretraining with reward alignment. Leaving all RL policy-gradient derivations strictly to [Chapter 13 §13.2](13_audio-reinforcement-learning.md#sec-13-2), this section defines the normalized four-dimensional reward interface $R_{\mathrm{TTS}} = \sum_{j=1}^{4} w_j r_j$ and the hacking modes triggered by single-metric optimization:

| TTS Failure Mode | Normalized Reward Exposed to Ch. 13 | Single-Metric Reward-Hacking Counterexample |
|---|---|---|
| **Omissions / slurring** | Intelligibility $r_{\mathrm{intel}} = \mathrm{clip}(1 - \mathrm{WER}, 0, 1)$ | Chasing pure WER slows delivery into a flat robotic announcer |
| **Timbre drift** | Speaker fidelity $r_{\mathrm{sim}} = \mathrm{clip}(\mathrm{SIM\text{-}o}, 0, 1)$ | Chasing pure `SIM-o` copies prompt background noise and stiff cadence |
| **Duration drift** | Duration fit $r_{\mathrm{dur}} = \exp(-2\lvert\ln(D_{\mathrm{gen}}/D_{\mathrm{ref}})\rvert)$ | Rigidly locking duration strips natural breaths, making speech breathless |
| **Loops / buzz** | Stability $r_{\mathrm{stab}} = \exp(-0.75\, N_{\mathrm{loop}})$ | Heavy repetition penalties damage valid reduplications, tongue twisters, and laughs |

Flow-matching post-training consumes this interface in two ways. **`FlowTTS-GRPO`** converts the deterministic ODE into an equivalent SDE to sample stochastic rollouts for group relative advantages. **`DiffusionNFT`** (paired with DMDR in `LongCat-AudioDiT2`) applies positive/negative reward weighting directly to the forward velocity target, avoiding reverse-noise damage to high frequencies. Both routes require a **worst-component minimum guardrail**: in `E05-18`, under heavy WER weighting, a robotic sample whose timbre collapses to `0.35` and pace drags `1.65×` still games an inflated `0.95` composite score, overtaking natural human speech.

<a name="sec-5-5-2"></a>

### 5.5.2 Chapter-Wide Falsifiable Failure-Boundary Matrix

| Mechanism Module | Valid Regime | Falsifiable One-Line Failure Boundary | Engineering Remedy |
|---|---|---|---|
| **High-Rate In-Context AR** | Clean prompt + exact transcript | At `75 Hz`, a 5 s prompt consumes `> 54%` of steps and leaks noise/typos | Drop to `12.5 Hz` or switch to a global speaker prefix |
| **Sentence-Chunked Streaming** | Tolerates `> 500 ms` startup latency | Buffering 8–15 words injects a `300–500 ms` hard wait, missing live targets | Switch to bidirectional interleaved streaming (2–5 token start) |
| **OT-CFM + Sway + CFG** | Parallel synthesis with sharp early forks | $s < -1$ reverses flow time; $w_{\mathrm{cfg}} > 3.5$ clips formants metallically | Lock $s \in [-1, 0]$, $w_{\mathrm{cfg}} \in [2, 3]$, or 2-step CFG-free distillation |
| **Pre-TTS Hygiene & `g2pW`** | LLM-driven live voice output | Raw markup triggers literal spelling and entropy spikes; unmasked G2P invents syllables | Split display/speech streams + `forbidden_tokens` + candidate mask & inline overrides |
| **Reward Alignment & Podcasts** | Post-training & 10+ min dialogues | Pure-WER objectives favor robotic delivery; long podcasts drift speaker identity | Enforce 4D minimum floor; add persistent cross-turn speaker anchors |

<a id="omni-mini-4"></a>

> **Omni-Mini Zero-GPU Station 4 / 9 (Day 6 · Single-Stream Speaking Loop)**: Continuing from [Chapter 4 Station 3](04_asr-translation-speaker.md#omni-mini-3), inspect OT-CFM and CFG overshoot in [Lab 3](../assets/readme/lab/lab03_flow_matching_ode.html?lang=en), then run `python3 -m codes.chapters.ch06.chapter06_experiments --exercise E05-07` and `--mode student --check-student` to finish `codes/chapters/ch06/student/stubs.py`. Next stop: [Chapter 6 Station 5](06_multistream-omni-architectures.md#omni-mini-5).

> **Baton Pass (`Ch 5 → Ch 6`)**: You have now closed the loop on single-stream listening (Chapter 4) and single-stream speaking (Chapter 5), complete with startup budgets and prosody guardrails. Packing listening, speaking, and vision into a single omni-modal brain immediately hits three new walls: multi-codebook scheduling, vocabulary probability contention, and long-dialogue KV-cache explosion. [Chapter 6: Multi-Stream Autoregressive & Unified Omni Architectures](06_multistream-omni-architectures.md) opens with the first-principles showdown between native early fusion and adapter bridging, then dissects Thinker–Talker decoupling, 3D TMRoPE clocks, and constant-memory linear recurrence.

### Hands-On Micro-Toy & Standalone Workbook (E05-01 – E05-18, 18 Exercises, including CAP-05)

> To keep the main text focused on core principles without spoiling answers inline, all **18 zero-GPU exercises (`E05-01 – E05-18`)** and the standalone system design capstone **`CAP-05`** live in Volume III.
>
- **10-Second Audible-Collapse Micro-Toy (`toy05`)**: Run `.venv/bin/python scripts/omni_lab.py toy 05` to audition OT-CFM CFG clipping firsthand (supports `--in your_voice.wav`; `--student` maps to and checks the dual-condition CFG velocity stub in [Chapter 8 `E08-05`](../exercises_en/ex08_music-sfx-av-generation.md#e08-05)).
- **Open full workbook & step-by-step solutions**: [Chapter 5: Text-to-Speech, Zero-Shot Cloning, Flow Matching & Conversational Synthesis Workbook (18 exercises, including CAP-05)](../exercises_en/ex05_tts-speech-generation.md) · [CAP-05 System Design Capstone](../exercises_en/ex05_tts-speech-generation.md#cap-05)
- **Check student implementation**: `.venv/bin/python scripts/omni_lab.py check E05-01` or `check ch05`

## Further Reading & Core References

1. **Discrete AR & Hybrid Streaming TTS**: VALL-E / X / 2 (`arXiv:2301.02111`, `2303.03926`, `2406.05370`); XTTS-v2 (`arXiv:2406.04904`); Seed-TTS (`arXiv:2406.02430`); CosyVoice 1–3 (`arXiv:2407.05407`, `2412.10117`, `2505.17589`); Qwen3-TTS (`arXiv:2601.15621`); Spark-TTS (`arXiv:2503.01710`); IndexTTS 1–2.5 (`arXiv:2502.05512`, `2506.21619`, `2601.03888`); MiniMax-Speech (`arXiv:2505.07916`); Voxtral TTS (`arXiv:2603.25551`); Fish Audio S1/S2/Drama 3 (`arXiv:2411.01156`, `2603.08823`, `2610.18010`); StepAudio 3 Gen (`arXiv:2609.12945`); FireRedTTS-2 (`arXiv:2509.02020`); Kyutai DSM-TTS & Pocket TTS (`arXiv:2509.08753`, `2509.06926`); AFTER (`arXiv:2612.21839`).
2. **Flow Matching, Guidance, Masked Diffusion & Edge TTS**: OT-CFM (`arXiv:2210.02747`); CFG (`arXiv:2207.12598`); Voicebox (`arXiv:2306.15687`); Matcha-TTS (`arXiv:2309.03199`); E2-TTS (`arXiv:2406.18009`); DiTTo-TTS (`arXiv:2406.11427`); F5-TTS (`arXiv:2410.06885`); MegaTTS 3 (`arXiv:2502.18924`); ZipVoice (`arXiv:2506.13053`); SupertonicTTS (`arXiv:2503.23108`); SoundStorm (`arXiv:2305.09636`); MaskGCT (`arXiv:2409.00750`); Chatterbox-Flash (`arXiv:2605.30748`); StyleTTS 2 & iSTFTNet (`arXiv:2306.07691`, `2203.02395`); VibeVoice (`arXiv:2508.19205`); VoxCPM2 (`arXiv:2606.06928`).
3. **Pre-TTS Text Hygiene & Polyphone Disambiguation**: Ready to Speak (`arXiv:2609.01246`); MiniCPM-o 4.5 (`arXiv:2604.27393`); PolyNorm (`arXiv:2511.03080`); GPT-TN (`arXiv:2309.13426`); CPPF (`arXiv:2309.07413`); g2pW (`arXiv:2203.10430`).
4. **Disentanglement, Voice Editing, Pronunciation & Benchmarks**: NaturalSpeech 2/3 (`arXiv:2304.09116`, `2403.03100`); Vevo / Vevo2 (`arXiv:2502.07243`, `2508.16332`); FreeVC (`arXiv:2210.15418`); kNN-VC (`arXiv:2305.18975`); OpenVoice (`arXiv:2312.01479`); Seed-VC (`arXiv:2411.09943`); VoiceCraft (`arXiv:2403.16973`); FluentEditor 1–2 (`arXiv:2309.11725`, `2410.03719`); SSR-Speech (`arXiv:2409.07556`); Step-Audio-EditX (`arXiv:2511.03601`); GOP-SF (`arXiv:2507.16838`); TextPA (`arXiv:2509.14187`); VocalCritic (`arXiv:2512.02523`); Sing-MD / VocalVerse (`arXiv:2512.06999`); Singing Survey (`arXiv:2601.12153`); EmergentTTS-Eval (`arXiv:2505.23009`); TTSDS2 (`arXiv:2506.19441`); InstructTTSEval (`arXiv:2506.16381`); DiffRO (`arXiv:2507.05911`).
