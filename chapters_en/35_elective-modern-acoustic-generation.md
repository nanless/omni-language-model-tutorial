# Chapter 35 · Elective Monograph: Modern Acoustic Generation, Flow Matching, Continuous Latent Space, and Discrete Diffusion Audio Language Models

🌐 [简体中文](../chapters/35_elective-modern-acoustic-generation.md) ｜ **English**

> **Vol.6 Elective Positioning and Mathematical SSOT Statement**: As part of ***Vol.6: Extended Frontiers and Electives***, this chapter serves as the book's **single source of truth (SSOT)** for the mathematics of modern acoustic generation: autoregressive TTS, optimal-transport flow matching and few-step distillation, tokenizer-free continuous-latent audio LMs, and absorbing-state and block discrete diffusion. Readers focused on the Thinker backbone can cover the six pluggable streaming interfaces and core codecs in [Chapter 17](17_pluggable-speech-output-codecs.md) and return here on demand. Engineers building expressive Talkers, zero-shot voice cloning, long-form podcasts, or in-place speech editing should use this chapter as their complete derivation and numerical verification reference.
>
> - **Cross-Chapter Handoff**: [Chapter 17](17_pluggable-speech-output-codecs.md) already details the six Thinker-to-Talker interfaces, VQ/RVQ/FSQ, Griffin-Lim, and causal ring overlap-add, so none of that material is repeated here. Online RL optimizers reside in [Chapter 25](25_audio-online-rl-optimizers.md), while Talker-side `DiffRO` and `DiffusionNFT` boundaries live in [Chapter 26 §26.5](26_audio-online-rl-domains.md#sec-26-5); §35.2.4 completes the loop with the `FlowTTS-GRPO` reverse-SDE derivation and the four-dimensional vocal reward interface.
> - **Dual-Track Reading Path (`Skip-to-Delta`)**: Engineers already comfortable with autoregressive models and diffusion basics can skim §35.1.1 and §35.2.1, then focus on `RAS`, the `G39` equal-NFE benchmark, the `Sway` monotone domain, `IntMeanFlow` and `LSD`, `FlowTTS-GRPO`, the $\sigma$-VAE stability corridor, `BD3-LM`, and `VRPO`. Beginners should read sequentially while running [`g39_otcfm_bimodal_euler_heun.py`](../codes/kernels/g39_otcfm_bimodal_euler_heun.py) and [`toy05_cfg_overshoot.py`](../codes/toys/toy05_cfg_overshoot.py).
> - **Estimated Reading Budget**: High-level overview of all four generation tracks, selection matrix, and failure boundaries `25 min` | Complete derivations for OT-CFM, Dual-CFG, the $\sigma$-VAE corridor, block diffusion, and VRPO `75 min` | Running `G39`, `toy05`, and exploring `Lab 3` / `Sim-14` `30 min`.
> - **Companion Zero-GPU Assets**: Kernel `G39`, micro-toy `toy05` (`omni_lab.py toy 05`), and interactive browser tools [**Lab 3**](../assets/readme/lab/lab03_flow_matching_ode.html?lang=en) and [**Sim-14**](../assets/readme/lab/sim14_masked_diffusion_lm.html?lang=en).

Consider an ordinary remark: *"Sure, you did a fantastic job."* Delivered in a low, drawn-out tone, it drips with sarcasm; spoken brightly with a rising inflection, it conveys genuine praise. Not a single word changed, yet the Mel spectrogram, fundamental-frequency contour, and pause timing diverge completely. Unlike the many-to-one reduction from waveform to text, modern acoustic generation confronts a **one-to-many inverse problem**: given only `3 s` of reference audio and incremental text, synthesize continuous speech that is intelligible, speaker-faithful, fast to start, loop-free, and editable in place. This chapter follows four main lines: autoregressive and hybrid streaming TTS (§35.1), OT-CFM flow matching with few-step distillation, vocoding, and RL (§35.2), tokenizer-free continuous-latent audio LMs (§35.3), and absorbing-state and block discrete diffusion (§35.4).

> **Minimal Operational Metrics Box (Four Audio Evaluation Redlines and Eight-Element Reporting Standard)**
>
> Quantitative comparisons must state eight elements: dataset and split, acoustic condition, causal or lookahead setup, metric definition and direction, matched baseline, statistical aggregation, hardware-latency context, and primary source. They must also enforce four audio redlines. First, **never compare absolute MOS scores across separate listening panels**; restrict claims to same-panel blind tests, CMOS, MUSHRA, or confidence intervals. Second, **proxy scores never equal human blind listening**: lock `WER / CER` to a reference ASR (`Whisper-large-v3` or `Paraformer-zh`), distinguish original-reference `SIM-o` from inflated codec-reconstructed `SIM-r`, and never substitute `UTMOS` or `TTSDS2` (`arXiv:2506.19441`) for human panels. Third, **separate streaming, strictly causal, and measured real-time operation**, normalizing `RTF < 1` by **newly playable audio duration** while stating lookahead frames, hardware SKU, and concurrency. Fourth, **always run artifact probes** covering tonal $f_0$, breathiness, and `4–8 kHz` voiceless fricatives.

### Unified Time Axes and Core Symbol Reference

To prevent cross-paper sign collisions, this chapter locks three distinct time variables throughout:

- **Forward generative flow time** $\tau \in [0, 1]$ runs from `0` (pure noise) to `1` (clean speech), governing OT-CFM, Euler/Heun integration, Sway sampling, and LSD.
- **Continuous reverse noising time** $\tau_{\mathrm{rev}} \in [0, 1]$ runs from `0` (clean speech) to `1` (pure noise) with inference along $1 \to 0$, governing NTD and the `FlowTTS-GRPO` SDE.
- **Discrete absorbing-mask time** $\tau_{\mathrm{mask}} \in (0, 1]$ runs from `0` (clean) to `1` (fully masked `[M]`), matching Appendix C §C.2 verbatim across §35.4 absorbing diffusion and VRPO.

| Symbol | Meaning and Engineering Intuition | First Seen |
|---|---|---|
| $H_t,\ \tilde{H}_t,\ \mu_t,\ \Delta\mu_t$ | Step-level Shannon entropy, normalized entropy, cross-attention text cursor centroid, and cursor advance speed | §35.1.2 |
| $M_{\max},\ \lambda_{\mathrm{rep}},\ \mathcal{W}_t$ | `RAS` consecutive-repeat hard cap, sliding-window linear repetition penalty, and history window | §35.1.2 |
| $\psi_\tau,\ \mathbf{u}_\tau,\ u_\tau(x),\ f_{\mathrm{sway}}$ | OT-CFM straight interpolation path, conditional velocity, closed-form bimodal marginal velocity, and Sway time warp | §35.2.1 |
| $w_{\mathrm{cfg}},\ w_{\mathrm{txt}},\ w_{\mathrm{spk}}$ | Standard CFG guidance scale and Dual-CFG decoupled text and speaker weights | §35.2.3 |
| $m[n],\ S \mid K,\ \mathbf{u}(\cdot,\tau_{\mathrm{src}},\tau_{\mathrm{dst}})$ | Transposed-convolution overlap multiplicity, artifact-free divisibility condition, and interval mean chord velocity | §35.2.4 |
| $C_{\mathrm{frame}},\ \mathcal{L}_{\mathrm{flux}},\ \sigma_{\mathrm{inj}},\ \lambda_{\mathrm{cl}}$ | Continuous per-frame Shannon capacity, MELLE spectral flux loss, $\sigma$-VAE noise scale, and closed-loop spectral radius | §35.3.1 |
| $\bar{\alpha}_{\tau_{\mathrm{mask}}},\ B_{\mathrm{blk}},\ S_{\mathrm{blk}},\ N_{\mathrm{mc}},\ \rho$ | Absorbing survival rate, block width, intra-block unmasking steps, VRPO budget, and antithetic pair correlation | §35.4.1 |

---

<a name="sec-35-1"></a>

## 35.1 Autoregressive and Hybrid Streaming TTS: Stability, Anti-Looping, and Bidirectional Startup

Non-autoregressive models fix utterance pacing up front and refine the spectrogram in parallel, producing clean alignment that can sometimes sound flat. Autoregressive speech language models speak like a human listener—hearing each preceding beat as they go—so they place stress and pauses naturally. Yet that sequential freedom comes with two hard engineering bills: **exposure bias** and the **text-wait tax** at streaming startup.

<a name="sec-35-1-1"></a>

### 35.1.1 Physical Intuition: Why Exposure Bias Splits into Repetition Loops and Skipped Words

During training, teacher forcing feeds ground-truth audio history at every step; during inference, the model must condition on its own slightly drifted samples. In a `25–75 Hz` audio token stream, adjacent frames exhibit strong self-similarity, causing small drifts to bifurcate into opposite failure modes. If a generated snippet accidentally resembles recent history, the model hears a loop, probability mass collapses onto one token, and decoding locks into a **low-entropy repetition stall**. Conversely, if drift carries the state into an unseen acoustic region, token probabilities flatten, the cross-attention text cursor loses focus and jumps over content words, and the utterance suffers **high-entropy word skipping**.

![Figure 35-1: Side-by-side comparison of three zero-shot speech synthesis blueprints—AR exposure bias, parallel OT-CFM straight flow, and parallel MaskGCT](../figures_en/fig107_concept_ar_vs_cfm_maskgct.png)

*Figure 35-1 contrasts three zero-shot synthesis backbones: the left AR branch depends sequentially on past outputs and propagates exposure bias, the middle OT-CFM branch integrates in parallel along straight velocity fields, and the right MaskGCT branch unmasks discrete tokens over cosine-scheduled rounds.*

![Figure 35-2: Three-generation comparison of autoregressive and hybrid streaming acoustic TTS flagships (VALL-E / CosyVoice 2 and 3 / Qwen3-TTS-12Hz)](../figures_en/svg/svg_arch_ch05_cosyvoice3_qwen3tts_pipeline.svg)

*Figure 35-2 traces three generations of streaming evolution. `VALL-E` runs utterance-level AR plus NAR and waits for the full sentence. `CosyVoice 2/3` pairs `25 Hz` FSQ semantic tokens with `5:15` bidirectional interleaving and chunked CFM to cut startup to `150 ms`. `Qwen3-TTS-12Hz` combines a `12.5 Hz` dual-track backbone, 15 residual layers, and causal `Code2Wav` to emit `24 kHz` waveforms in one pass without multi-step ODE loops.*

In production, autoregressive and hybrid streaming designs have converged onto two main families: **pure discrete-codec AR** (zero ODE steps, natively compatible with `vLLM`) and **hybrid streaming AR plus causal CFM**. Alongside them, **Spark-TTS** (`arXiv:2503.01710`) uses a single-stream dual-factor `BiCodec` to support both zero-shot cloning and direct attribute control. The table below compares representative architectures, while live snapshots and four-layer licenses reside in [`ecosystem.html#tab-sota`](../site_en/ecosystem.html#tab-sota):

| Representative System and License | Paradigm and Speech Representation | Core Mechanism | Startup and Accuracy Anchor |
|---|---|---|---|
| **Qwen3-TTS-12Hz** (`2601.15621`, Apache-2.0; plus `25Hz` CFM sibling) | Pure discrete dual-track AR, `12.5 Hz` (1 semantic + 15 RVQ) | Causal `Code2Wav` direct waveform pass, no multi-step ODE | Single-stream `0.6B = 97 ms`, `1.7B = 101 ms` |
| **CosyVoice 3** (`2505.17589`, 1.5B closed / `0.5B-2512` Apache-2.0) | Hybrid streaming, `25 Hz` FSQ + chunked causal OT-CFM | `5:15` bidirectional interleaving + `DiffRO` differentiable reward | CosyVoice 2 measured `150 ms`; 1.5B `ZH 0.71%` |
| **Spark-TTS** (`2503.01710`, Apache-2.0) | Single-stream discrete `BiCodec` (semantic + global factor) | Pure LLM backbone for zero-shot cloning and pitch/speed control | Lightweight open baseline for attribute-controlled cloning |
| **FireRedTTS-2** (`2509.02020`, Apache-2.0) | `12.5 Hz` causal discrete dual-Transformer | Native multi-turn dialogue context and cross-turn timbre anchoring | First packet `~140 ms`; `ZH 1.14% / EN 1.95%` |
| **VALL-E / VALL-E 2** (`2301.02111`, `2406.05370`) | Utterance-level AR (`CB1`) + NAR (`CB2..8`) | `3 s` continuation paradigm; VALL-E 2 introduces `RAS` anti-looping | Offline utterance-level baseline and theoretical anchor |
| **VibeVoice-Realtime** / **Pocket-TTS** | Lightweight continuous streaming AR (`7.5 Hz` / `12.5 Hz` latents) | Removes discrete quantization ceilings for CPU edge devices | Pocket 100M pure CPU `6×` real-time (detailed in §35.3) |

<a name="sec-35-1-2"></a>

### 35.1.2 Core Derivations: Zero-Shot Continuation, Step Entropy, Cursor Tracking, and `RAS` Anti-Looping

Zero-shot acoustic continuation concatenates reference text $\mathbf{w}_p$, target text $\mathbf{w}_y$, and reference discrete audio codes $\mathbf{a}_{1:T_p}^{(p)}$ as a prefix ($T_p = \mathrm{round}(D_p f_r)$ and $T_y = \mathrm{round}(D_y f_r)$), then generates target speech frames sequentially by matching the reference text-to-voice mapping:

$$
P_{\theta}\!\left(\mathbf{a}_{1:T_y} \;\middle|\; \mathbf{w}_p, \mathbf{w}_y, \mathbf{a}_{1:T_p}^{(p)}\right) = \prod_{t=1}^{T_y} P_{\theta}\!\left(a_t \;\middle|\; \mathbf{w}_p, \mathbf{w}_y, \mathbf{a}_{1:T_p}^{(p)}, \mathbf{a}_{<t}\right) \tag{35-1}
$$

Here, $a_t$ denotes the discrete audio token predicted at step $t$, $\mathbf{a}_{<t}$ represents the generated audio history, and $\theta$ denotes the autoregressive parameters. Consider a quick hand check with `15` reference words, `20` target words, and `4 s` each for reference and target speech. At `50 Hz`, the sequence spans `435` steps (`49.4%` spent on the prompt). Dropping to `12.5 Hz` slashes total length to `135` steps (shrinking quadratic attention by roughly `10×`), and swapping the acoustic prefix for `32` global speaker tokens leaves just `102` steps while blocking trailing reference noise or transcript typos from leaking into synthesis.

The lightest online probe for catching loops and word skips is step-level Shannon entropy $H_t$ and its normalized counterpart $\tilde{H}_t$ (in `nats`, peaking at $\ln V$ under a uniform guess):

$$
H_t = -\sum_{k=1}^{V} p_{t,k}\ln p_{t,k} \in [0, \ln V], \qquad \tilde{H}_t = \frac{H_t}{\ln V} \in [0, 1] \tag{35-2}
$$

Here, $p_{t,k}$ denotes the predicted probability for vocabulary token $k$ at step $t$, and $V$ represents discrete codebook size. Take $V = 16$ (maximum entropy $\ln 16 \approx 2.77\ \mathrm{nats}$): when one token captures `96%` probability, $\tilde{H}_t \approx 10\%$ triggers a low-entropy repetition alert; when the top token reaches only `14%`, $\tilde{H}_t \approx 99\%$ triggers a high-entropy alignment-loss alert.

To avoid false alarms on natural sustained vowels, production guardrails combine entropy with row-normalized cross-attention $\mathbf{A} \in \mathbb{R}^{T_y \times L_{\mathrm{txt}}}$, tracking the **text cursor centroid** $\mu_t$, **advance speed** $\Delta\mu_t$, and **diagonal focus** $F_{\mathrm{diag}}$:

$$
\mu_t = \sum_{i=0}^{L_{\mathrm{txt}}-1} i \cdot A_{t,i}, \qquad \Delta\mu_t = \mu_t - \mu_{t-1}, \qquad F_{\mathrm{diag}} = \frac{1}{T_y}\sum_{t=0}^{T_y-1}\sum_{i=0}^{L_{\mathrm{txt}}-1} A_{t,i}\exp\!\left(-\frac{(\hat{t}-\hat{i})^2}{2\sigma_{\mathrm{diag}}^2}\right) \tag{35-3}
$$

Here, $A_{t,i}$ denotes the attention weight from acoustic frame $t$ to text position $i$, $\hat{t} = t/(T_y-1)$ and $\hat{i} = i/(L_{\mathrm{txt}}-1)$ represent normalized progress coordinates, and $\sigma_{\mathrm{diag}} = 0.18$. Healthy speech maintains positive $\Delta\mu_t$ and $F_{\mathrm{diag}} \approx 0.90$. Stuttering stalls or reverses $\Delta\mu_t$ while pulling $F_{\mathrm{diag}}$ below `0.73`, whereas skipped words appear as abrupt forward jumps in $\Delta\mu_t$.

Once a history sliding window $\mathcal{W}_t$ shows signs of looping, **Repetition-Aware Sampling (RAS)** from **VALL-E 2** intervenes on raw logits $z_{t,k}$ in two steps before Softmax. Any token emitted $M_{\max}$ consecutive times is hard-masked to $-\infty$; all other tokens appearing $\mathrm{count}_{\mathcal{W}_t}(k)$ times inside $\mathcal{W}_t$ incur a linear penalty $\lambda_{\mathrm{rep}} \ge 0$, followed by temperature rescaling with $T_{\mathrm{temp}} > 0$:

$$
\tilde{z}_{t,k} = \begin{cases} -\infty, & \text{if } a_{t-M_{\max}:t-1} = (k,\dots,k), \\ z_{t,k} - \lambda_{\mathrm{rep}}\,\mathrm{count}_{\mathcal{W}_t}(k), & \text{otherwise}, \end{cases}
\qquad
\tilde{p}_{t,k} = \frac{\exp(\tilde{z}_{t,k}/T_{\mathrm{temp}})}{\sum_{j=1}^{V} \exp(\tilde{z}_{t,j}/T_{\mathrm{temp}})} \tag{35-4}
$$

Here, $z_{t,k}$ and $\tilde{z}_{t,k}$ denote raw and penalized logits, $M_{\max}$ is the hard consecutive-repeat cap, $\lambda_{\mathrm{rep}}$ is the linear repetition penalty, $T_{\mathrm{temp}}$ is sampling temperature, and $\tilde{p}_{t,k}$ represents the adjusted sampling probability. For a quick hand check, let $z_1 = 5$ and $z_2 = 3$, suppose token `1` already appeared `2` consecutive times in the window, and set $\lambda_{\mathrm{rep}} = 2,\ T_{\mathrm{temp}} = 1$. The soft penalty lowers token `1` to `5 - 4 = 1`, placing it two logit points below unseen token `2` (`3`) so token `2` jumps to `88.1%`; adding $M_{\max} = 2$ zeroes out token `1` outright. Never set $M_{\max} = 1$ at `75 Hz`, or natural held vowels and laughter will fracture.

![Figure 35-3: Autoregressive exposure-bias entropy collapse loop and joint instability curves across sampling temperature and codec frame rate](../figures_en/fig30_ch06_ar_tts_entropy_loop.png)

*Figure 35-3 (left) shows greedy decoding dropping below the `1.1–2.6 nats` healthy corridor at step `46` and locking under `< 0.25 nats`, whereas `RAS + Top-p` stays steady throughout. The right panel locates the temperature sweet spot at $T_{\mathrm{temp}} \in [0.65, 0.95]$ and confirms that at $T_{\mathrm{temp}} = 0.8$, `12.5 Hz` (`0.70%` instability) beats `25 Hz` (`1.26%`) and `75 Hz` (`2.09%`).*

<a name="sec-35-1-3"></a>

### 35.1.3 Streaming `TTFA` Budget, Bidirectional Startup, and Pre-TTS Hygiene Handoff

Following the exact accounting in [Chapter 17 §17.4.3](17_pluggable-speech-output-codecs.md#sec-17-4-3), Time-to-First-Audio (`TTFA`, in `ms`) sums four startup stages, while steady-state real-time factor $\mathrm{RTF}_{\mathrm{steady}}$ from the second packet onward normalizes compute by the **newly playable chunk duration** $N_{\mathrm{chunk}}/f_r$:

$$
\mathrm{TTFA} = \underbrace{1000\cdot\frac{N_{\mathrm{txt}}^{\mathrm{wait}}}{R_{\mathrm{txt}}}}_{L_{\mathrm{txt\_wait}}} + \underbrace{(N_{\mathrm{chunk}} + N_{\mathrm{la}})\,t_{\mathrm{LM}}}_{L_{\mathrm{LM\_gen}}} + t_{\mathrm{dec}} + t_{\mathrm{ola}},
\qquad
\mathrm{RTF}_{\mathrm{steady}} = \frac{f_r\,(t_{\mathrm{LM}} + t_{\mathrm{dec}}/N_{\mathrm{chunk}})}{1000} < 1 \tag{35-5}
$$

Here, $N_{\mathrm{txt}}^{\mathrm{wait}}$ denotes the number of initial text tokens buffered before synthesis starts, $R_{\mathrm{txt}}$ is the upstream text generation rate (`tok/s`), $N_{\mathrm{chunk}}$ and $N_{\mathrm{la}}$ denote first-chunk and lookahead frame counts, $t_{\mathrm{LM}}, t_{\mathrm{dec}}, t_{\mathrm{ola}}$ denote per-frame LM, acoustic/vocoder decode, and overlap-add crossfade times (`ms`), and $f_r$ is codec frame rate.

Consider a concrete `200 ms` startup budget on `CosyVoice 2` speaking `"Hello, world"`. With an upstream LLM emitting `40 tok/s`, bidirectional interleaving buffers only the first `2` tokens (`"Hello,"`, `50 ms`), generates `3` first-chunk frames plus `2` lookahead frames (`14 ms/frame`, totaling `70 ms`), and finishes chunked CFM plus HiFTNet decoding (`65 ms`) and crossfade (`15 ms`). Playback starts at `200 ms` with `120 ms` of audio while `"world"` synthesizes concurrently. By contrast, **clause-level punctuation-chunked unidirectional TTS** waits for 8–15 tokens before starting, burning **`300–500 ms`** inside $L_{\mathrm{txt\_wait}}$ alone and breaking natural dialogue flow.

![Figure 35-4: Streaming TTS Time-to-First-Audio (TTFA) waterfall breakdown comparing bidirectional interleaved streaming against offline full-sentence NAR](../figures_en/svg/svg_ch05_ttfa_waterfall.svg)

*Figure 35-4 contrasts three startup waterfalls: the top two streaming routes open the green first-packet playback window within `100–150 ms` while continuing synthesis in parallel, whereas the bottom offline NAR path exposes the full-sentence waiting wall.*

Upstream text also requires a Pre-TTS text hygiene layer. Connecting with the `forbidden_tokens` mask and `g2pW` (`arXiv:2203.10430`) heteronym disambiguation derived in [Chapter 17 §17.1.3](17_pluggable-speech-output-codecs.md#sec-17-1-3), the spoken synthesis stream must stay strictly isolated from the screen-display stream; banning `{}` or `*` globally in the LLM backbone breaks Markdown rendering and JSON tool calls.

Inside the spoken branch, production pipelines chain spoken-style alignment (`Ready to Speak`, `arXiv:2609.01246`), decoding-time token bans, and non-standard word normalization (`PolyNorm`, `arXiv:2511.03080`—built as the strict inverse of ASR inverse text normalization), supplemented by inline phonetic overrides for rare names and brands. When a user interrupts mid-utterance, dialogue-context rollback must anchor to the client playback clock (`AFTER`, `arXiv:2612.21839`).

![Figure 35-5: Four-stage Pre-TTS text hygiene defense—spoken-style alignment, hard forbidden_tokens masking, NSW normalization, and heteronym repair](../figures_en/fig108_concept_pre_tts_text_hygiene.png)

*Figure 35-5 outlines the four-stage text hygiene pipeline and marks its strict round-trip inverse pairing with upstream Post-ASR ITN.*

---

<a name="sec-35-2"></a>

## 35.2 OT-CFM Mathematical SSOT: `G39`, Solvers, Sway, Dual-CFG, Vocoders, and Few-Step Distillation

Non-autoregressive flow matching treats an entire utterance or chunk in continuous Mel or latent space as a particle $\mathbf{x}_\tau$, transporting noise $\mathbf{x}_0$ to clean speech $\mathbf{x}_1$ in parallel along a smooth velocity field and eliminating repetition loops by construction. This section derives every core formula and cross-checks each number against kernel [`g39_otcfm_bimodal_euler_heun.py`](../codes/kernels/g39_otcfm_bimodal_euler_heun.py).

![Figure 35-6: Modern acoustic generation mathematical SSOT panorama—OT-CFM bimodal velocity field, equal-NFE Euler vs. Heun, Sway monotone domain, Dual-CFG overshoot, and σ-VAE dual corridor](../figures_en/svg/svg_v3_v6_01_acoustic_gen_ssot_otcfm_sigma_vae.svg)

*Figure 35-6 spans three panels. Left Panel A uses the `G39` 1D bimodal `+8 / -8` testbed to show OT-CFM velocity trajectories, equal-NFE (`4/8/16`) Euler-versus-Heun error checks, and the `Sway` monotone safe band $s \in [-1, 1.7519]$. Middle Panel B dissects Dual-CFG (`B1`, three forwards per step over `c_txt / c_spk` with the $w_1 + w_2 \le 9$ ceiling) alongside `IntMeanFlow` and `Kyutai LSD` `1–4 NFE` few-step flow distillation (`B2`). Right Panel C bridges to §35.3 with the $\sigma$-VAE dual Shannon corridor and the `VibeVoice` 120-step closed-loop spectral-radius comparison.*

<a name="sec-35-2-1"></a>

### 35.2.1 OT-CFM Straight Paths and the `G39` 1D Bimodal `+8 / -8` Closed-Form Marginal Velocity

**Optimal-Transport Conditional Flow Matching (OT-CFM, `arXiv:2210.02747`)** bypasses curved diffusion SDEs by connecting Gaussian noise $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ and target spectrogram $\mathbf{x}_1 \in \mathbb{R}^{L \times D}$ with a constant-velocity straight segment (retaining tiny endpoint noise $\sigma_{\min} = 10^{-4}$). For zero-shot voice cloning, a frame-level binary mask $\mathbf{m}_{\mathrm{bin}} \in \{0, 1\}^L$ restricts the velocity MSE loss strictly to the target span:

$$
\begin{aligned}
\psi_\tau(\mathbf{x}_0 \mid \mathbf{x}_1) &= \bigl(1 - (1 - \sigma_{\min})\tau\bigr)\mathbf{x}_0 + \tau \mathbf{x}_1, \qquad
\mathbf{u}_\tau(\mathbf{x}_0 \mid \mathbf{x}_1) = \mathbf{x}_1 - (1 - \sigma_{\min})\mathbf{x}_0, \\
\mathcal{L}_{\mathrm{OT\text{-}CFM}}(\theta) &= \mathbb{E}_{\tau \sim \mathcal{U}[0,1],\, \mathbf{x}_0,\, (\mathbf{x}_1, \mathbf{c})}\!\left[\frac{1}{\|\mathbf{m}_{\mathrm{bin}}\|_1 D} \Bigl\| \mathbf{m}_{\mathrm{bin}} \odot \Bigl(\mathbf{v}_\theta\bigl(\psi_\tau, \tau, \mathbf{c}, (1-\mathbf{m}_{\mathrm{bin}})\odot\mathbf{x}_1\bigr) - \mathbf{u}_\tau\Bigr) \Bigr\|_F^2 \right]
\end{aligned} \tag{35-6}
$$

Here, $\tau \in [0, 1]$ denotes forward flow time, $\psi_\tau$ is the interpolated state, $\mathbf{u}_\tau$ is the constant conditional velocity, $\mathbf{v}_\theta$ denotes the velocity network (typically an AdaLN-Zero DiT), $\mathbf{c}$ represents text conditioning, and `0 / 1` entries of $\mathbf{m}_{\mathrm{bin}}$ lock the reference prefix and target region. Taking $\sigma_{\min} \approx 0,\ x_0 = 2,\ x_1 = 6$ gives an instant check: at midpoint $\tau = 0.5$, the interpolated state equals `4`, the constant velocity equals `4`, and zero gradient leaks into the reference half.

![Figure 35-7: Comparison of OT-CFM straight conditional paths against curved diffusion trajectories and CFG guidance vector geometry](../figures_en/fig92_concept_otcfm_vs_diffusion.png)

*Figure 35-7 contrasts high-curvature diffusion paths, straight OT-CFM conditional trajectories, and the CFG difference-vector extrapolation shown in the right panel.*

![Figure 35-8: Architecture comparison of alignment-free non-autoregressive and lightweight TTS models (F5-TTS / MaskGCT / ZipVoice-Distill / Kokoro-82M)](../figures_en/svg/svg_arch_ch05_f5tts_maskgct_kokoro.svg)

*Figure 35-8 compares four parallel topologies: continuous straight-flow `F5-TTS` (`arXiv:2410.06885`), two-stage discrete masked `MaskGCT` (`arXiv:2409.00750`), 4-step distilled `ZipVoice-Distill` (`arXiv:2506.13053`), and diffusion-free feedforward `Kokoro-82M` (Apache-2.0).*

Why do straight training lines still curve near the start of inference? Examine the 1D symmetric bimodal target inside kernel `G39`: source noise $x_0 \sim \mathcal{N}(0, \sigma_0^2)$ flows toward an equal mixture $\frac{1}{2}\mathcal{N}(+\mu, \sigma_1^2) + \frac{1}{2}\mathcal{N}(-\mu, \sigma_1^2)$ with $\mu = 8.0$ and $\sigma_0 = 1.0$, giving component marginal variance $\sigma_\tau^2 = (1-\tau)^2\sigma_0^2 + \tau^2\sigma_1^2$. The MSE-optimal marginal velocity field equals the posterior mean of all conditional velocities passing through $(x, \tau)$, yielding an exact closed form:

$$
\begin{aligned}
m_{\mathrm{post}}(x, \tau) &= \mu \tanh\!\left(\frac{\tau \mu x}{\sigma_\tau^2}\right), \qquad
u_\tau(x) = m_{\mathrm{post}}(x, \tau) + \frac{\tau \sigma_1^2 - (1 - \tau)\sigma_0^2}{\sigma_\tau^2}\Bigl(x - \tau\, m_{\mathrm{post}}(x, \tau)\Bigr), \\
u_\tau(x)\big|_{\sigma_1 = 0} &= \frac{\mu \tanh\!\left(\frac{\tau \mu x}{(1 - \tau)^2 \sigma_0^2}\right) - x}{1 - \tau}
\end{aligned} \tag{35-7}
$$

Here, $m_{\mathrm{post}}(x, \tau)$ denotes the posterior mean of the target mode, $\sigma_\tau^2$ denotes the per-component marginal variance, $u_\tau(x)$ represents the exact marginal velocity field, and the final line gives the two-point Dirac limit ($\sigma_1 = 0$).

**Why does $\tau = 0,\ x = 0$ give exactly $u_0(0) = 0.0$?** At the origin crossroads, conditional trajectories aiming for `+8` and `-8` carry identical `50% : 50%` posterior weight, so $\tanh(0) = 0$ cancels left and right pulls identically and produces **`u_0(0) = 0.0`** (`G39` reports `u0_at_zero = 0.0`). As soon as time nudges forward and a particle drifts slightly right, $\tanh$ saturates rapidly, the posterior mean snaps toward `+8`, and the velocity field bends sharply before straightening out—the geometric origin of "curved early, straight late."

A quick midpoint check on a smaller symmetric target $\mu = \pm 2$ ($\sigma_1 = 0$) makes this jump tangible. At $(\tau = 0.5,\ x = 0.5)$, the two mode midpoints sit at `-1` and `+1`, leaving the particle `0.5` from the right branch versus `1.5` from the left. Posterior weight on the right branch surges to $e^4 / (1 + e^4) \approx \mathbf{98\%}$, snapping instantaneous velocity to **`+2.86`** straight toward `+2` as early tug-of-war vanishes.

<a name="sec-35-2-2"></a>

### 35.2.2 Explicit Euler (`1 NFE/Step`) vs. Second-Order Heun (`2 NFE/Step`) Hand Check and `G39` Equal-NFE Benchmark

Inference integrates the learned velocity field across a time grid $0 = \tau_0 < \dots < \tau_N = 1$ with step sizes $\Delta\tau_k$. **Explicit Euler (`1 NFE/step`)** marches blindly along the start-of-step slope (global error $\mathcal{O}(1/N)$), whereas **second-order Heun (`2 NFE/step`)** probes the endpoint and averages start and predicted-end slopes (global error $\mathcal{O}(1/N^2)$):

$$
\begin{aligned}
\mathrm{Euler:}\quad & \mathbf{x}_{k+1} = \mathbf{x}_k + \Delta\tau_k\,\tilde{\mathbf{v}}_\theta(\mathbf{x}_k, \tau_k), \\
\mathrm{Heun:}\quad & \mathbf{k}_1 = \tilde{\mathbf{v}}_\theta(\mathbf{x}_k, \tau_k), \quad \mathbf{k}_2 = \tilde{\mathbf{v}}_\theta(\mathbf{x}_k + \Delta\tau_k\,\mathbf{k}_1,\, \tau_{k+1}), \quad \mathbf{x}_{k+1} = \mathbf{x}_k + \frac{\Delta\tau_k}{2}(\mathbf{k}_1 + \mathbf{k}_2)
\end{aligned} \tag{35-8}
$$

Here, $\mathbf{x}_k$ denotes the state at grid node $\tau_k$, $\Delta\tau_k$ is the step size, and $\mathbf{k}_1, \mathbf{k}_2$ represent the start and predictor-endpoint velocities. Testing $x'(\tau) = 2\tau$ with $x(0) = 0$ (exact endpoint $x(1) = 1.0$) in a single step confirms the order gap immediately: Euler reads only the initial slope `0` and stalls at `0.0` (**error `1.0`**), whereas Heun averages start slope `0` and end slope `2` to hit `1.0` (**error `0.0`**). On the `G39` bimodal `+8 / -8` field ($\sigma_1 = 0.5$, benchmarked against 50-step RK4) under strict **equal-NFE** budgets, Heun beats Euler decisively even with half as many steps:

| Total Forward Budget (NFE) | Explicit Euler Steps | Explicit Euler MAE | Second-Order Heun Steps | Second-Order Heun MAE | Equal-NFE Accuracy Gain |
|---:|---:|---:|---:|---:|---:|
| **`4 NFE`** | `4` steps | `0.887` | `2` steps | **`0.350`** | Heun leads by **`2.54×`** |
| **`8 NFE`** | `8` steps | `0.430` | `4` steps | **`0.221`** | Heun leads by **`1.94×`** |
| **`16 NFE`** | `16` steps | `0.207` | `8` steps | **`0.081`** | Heun leads by **`2.54×`** |

![Figure 35-9: ODE step-error convergence across vector fields and latency compression from CFG-free few-step flow distillation](../figures_en/fig31_ch06_otcfm_nfe_tradeoff.png)

*Figure 35-9 verifies the convergence-slope gap between first- and second-order solvers on the left, while the right panel shows CFG removal plus few-step distillation compressing acoustic integration into `31 ms`.*

<a name="sec-35-2-3"></a>

### 35.2.3 Sway Sampling Monotone Domain, Dual-CFG Overshoot, and `toy05` Real-Voice Audition

Because trajectory curvature concentrates near $\tau \approx 0$, **Sway Sampling** from **F5-TTS** (`arXiv:2410.06885`) applies a nonlinear warp to the uniform grid $u \in [0, 1]$ and enforces a non-negative first derivative so time never runs backward:

$$
f_{\mathrm{sway}}(u; s) = u + s\left(\cos\!\left(\frac{\pi}{2} u\right) - 1 + u\right),
\qquad
f'_{\mathrm{sway}}(u; s) = 1 + s\left(1 - \frac{\pi}{2}\sin\!\left(\frac{\pi}{2} u\right)\right) \ge 0 \tag{35-9}
$$

Here, $u \in [0, 1]$ denotes the uniform grid coordinate, $s$ represents the sway concentration parameter, and $f_{\mathrm{sway}}(u; s)$ denotes the warped flow-time timestamp.

**Derivation of the exact monotone domain**: On $u \in [0, 1]$, the factor $g(u) = 1 - \frac{\pi}{2}\sin(\frac{\pi}{2}u)$ decreases monotonically, so its extrema occur strictly at the endpoints: $g(0) = 1$ and $g(1) = 1 - \frac{\pi}{2} \approx -0.5708$. Requiring $f'(0; s) = 1 + s \ge 0$ yields the lower bound $s \ge -1$, and requiring $f'(1; s) = 1 + s(1 - \frac{\pi}{2}) \ge 0$ yields the upper bound $s \le \frac{2}{\pi - 2} \approx 1.7519$.

Thus, the necessary and sufficient non-reversing domain is $s \in [-1,\; 2/(\pi - 2) \approx 1.7519]$. Kernel `G39` confirms numerically that $s = 1.75$ stays strictly monotone, whereas $s = -1.2$ and $s = 1.80$ reverse time immediately. The default choice $s = -1$ simplifies to $1 - \cos(\frac{\pi}{2}u)$, packing over half of all integration nodes into the early bifurcation zone $\tau < 0.30$ at zero extra NFE.

![Figure 35-10: Three-part flow-matching inference pipeline—masked context conditioning, Sway non-uniform grid, and CFG velocity guidance](../figures_en/fig147_concept_masked_otcfm_sway_cfg.png)

*Figure 35-10 links masked infilling, early grid clustering under `Sway (s=-1)`, and the CFG extrapolation overshoot redline on the right.*

To sharpen conditioning, **CFG** (`arXiv:2207.12598`) extrapolates along the conditional velocity difference by $w_{\mathrm{cfg}}$ (often parameterized in code as `cfg_strength` $\alpha = w_{\mathrm{cfg}} - 1$). **Dual-CFG** from **MegaTTS 3** (`arXiv:2502.18924`) further separates pure text intelligibility and pure speaker timbre through telescoping cancellation:

$$
\begin{aligned}
\mathrm{CFG:}\quad & \tilde{\mathbf{v}}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) = \mathbf{v}_\theta(\varnothing) + w_{\mathrm{cfg}}\bigl(\mathbf{v}_\theta(\mathbf{c}) - \mathbf{v}_\theta(\varnothing)\bigr), \\
\mathrm{Dual\text{-}CFG:}\quad & \tilde{\mathbf{v}}_\theta = \mathbf{v}_\theta(\varnothing, \varnothing) + w_{\mathrm{txt}}\bigl(\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \varnothing) - \mathbf{v}_\theta(\varnothing, \varnothing)\bigr) + w_{\mathrm{spk}}\bigl(\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \mathbf{c}_{\mathrm{spk}}) - \mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \varnothing)\bigr)
\end{aligned} \tag{35-10}
$$

Here, $\mathbf{v}_\theta(\varnothing, \varnothing)$, $\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \varnothing)$, and $\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \mathbf{c}_{\mathrm{spk}})$ denote the unconditional, text-only, and joint-conditioned velocities, while $w_{\mathrm{txt}}$ and $w_{\mathrm{spk}}$ represent independent guidance scales. Each step requires **3 forward passes** (`50%` more compute than standard CFG). On the `G39` test vector $\mathbf{v}_u = [0, 1],\ \mathbf{v}_a = [1, 2],\ \mathbf{v}_{ab} = [3, 5]$ with $w_{\mathrm{txt}} = 1.5$ and $w_{\mathrm{spk}} = 2.0$, Dual-CFG yields **`[5.5, 8.5]`** exactly.

An integer mental check explains CFG overshoot instantly. Suppose a target vowel sits at `10`, unconditional velocity is $v_u = 2$, and blurred conditional velocity is $v_c = 6$ (difference `4`). Setting $w_{\mathrm{cfg}} = 1$ stalls at `6` and sounds muffled; setting $w_{\mathrm{cfg}} = 2$ lands squarely on `2 + 2 × 4 = 10`; cranking to $w_{\mathrm{cfg}} = 8$ blasts past to `2 + 8 × 4 = 34`, pushing formants over `0 dBFS` into harsh metallic clipping.

![Figure 35-11: OT-CFM crossroads curvature from bimodal competition and Dual-CFG telescoping vector scaling](../figures_en/svg/svg_ch05_flow_crossroads.svg)

*Figure 35-11 illustrates early bimodal tug-of-war followed by late straightening on the left, alongside non-overlapping Dual-CFG directional scaling on the right.*

![Figure 35-12: Formant envelope overshoot, high-frequency ripple, and distortion-alignment trade-off as CFG guidance rises from 1 to 8](../figures_en/fig32_ch06_cfg_formant_overshoot.png)

*Figure 35-12 confirms that $w_{\mathrm{cfg}} = 2.0$ remains safely under `0 dBFS`, whereas $w_{\mathrm{cfg}} \ge 5.0$ breaches full scale and injects `3–8 kHz` spectral ripple (sweet spot $w_{\mathrm{cfg}} \in [2.0, 3.0]$).*

Audition the bundled `rb_add_03` cross-lingual timbre pair below (shared export gain `0.866462`, LibriVox Public Domain Mark 1.0; lower volume before playing) to hear the perceptual target of zero-shot cloning and Dual-CFG decoupling—preserving a Mandarin source speaker's spectral envelope while keeping natural English prosody:

| Cross-Lingual Timbre Pair (Shared Gain `0.866462`) | Duration / RMS | Acoustic Construction and Listening Cues |
|---|---:|---|
| [`rb_add_03_01_src_timbre_zh_female.ogg`](../assets/audio/real_bench/part2/rb_add_03_01_src_timbre_zh_female.ogg) | `3.77 s` / `-19.35 dBFS` | **Mandarin source speaker reference**: real Mandarin female voice (median $f_0 \approx 210\ \mathrm{Hz}$) serving as the target timbre envelope |
| [`rb_add_03_02_crosslingual_en_matched.ogg`](../assets/audio/real_bench/part2/rb_add_03_02_crosslingual_en_matched.ogg) | `3.84 s` / `-19.25 dBFS` | **Spectrally matched English target**: real English female voice tilted `70%` toward the Mandarin long-term spectral envelope while retaining English prosody |

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab03_flow_matching_ode.html?embed=1&amp;lang=en" data-sim-title="Lab 3: OT-CFM Straight Flow, 1–2 Step Distillation, and CFG Overshoot">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 3 — OT-CFM Straight Flow, 1–2 Step Distillation, and CFG Overshoot Audition
      <span class="sim-embed-sub">Load on demand · Compare OT-CFM against VP-SDE, test 2-step MeanFlow, and push w_cfg to 8.0 to hear clipping</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab03_flow_matching_ode.html?lang=en" target="_blank" rel="noopener">Open in New Tab</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Micro-Toy `toy05` and Group B Real Female Voice CFG Overshoot Audition (Shared Gain `0.9565`; Lower Volume Before Playing `w8`)**: Run `.venv/bin/python scripts/omni_lab.py toy 05` (supports `--in your_voice.wav`) to reproduce all three settings locally. The three tracks below modulate a real female voice master and can be compared against clean LibriVox recordings ([`rv_002_50.wav`](../assets/audio/real_voice/rv_002_50.wav), [`rv_002_80.wav`](../assets/audio/real_voice/rv_002_80.wav)):

| Audition Track (`2.40 s`) | $w_{\mathrm{cfg}}$ | RMS / Peak (`dBFS`) | Clipping / High-Freq ($\ge 2.4\ \mathrm{kHz}$) | Listening Focus |
|---|---:|---:|---:|---|
| [`ch06_cfg_w1_under.wav`](../codes/chapters/ch06/audio/ch06_cfg_w1_under.wav) | `1.0` | `-20.10` / `-3.74` | `0.00%` / `0.25%` | High-frequency roll-off, muffled and dull |
| [`ch06_cfg_w3_balanced.wav`](../codes/chapters/ch06/audio/ch06_cfg_w3_balanced.wav) | `3.0` | `-18.02` / `-1.90` | `0.00%` / `3.72%` | Crisp, natural sweet spot with zero clipping |
| [`ch06_cfg_w8_overshoot.wav`](../codes/chapters/ch06/audio/ch06_cfg_w8_overshoot.wav) | **`8.0`** | **`-5.60`** / `-1.11` | **`14.36%`** / **`17.14%`** | Loudness jumps `+12.42 dB`, harsh metallic clipping |

![Figure 35-13: Seed-TTS-Eval zero-shot cloning intelligibility versus speaker-similarity Pareto frontier](../figures_en/fig33_ch06_seed_tts_frontier.png)

*Figure 35-13 flags two evaluation boundaries: `SIM-o` exceeding the `0.755` human reference can reflect copying static prompt background noise, and near-saturated clean splits must always be paired with hard splits and same-panel blind confidence intervals.*

<a name="sec-35-2-4"></a>

### 35.2.4 Sliding-Window Flow Matching, Vocoder Checkerboard Artifacts, Few-Step Distillation, and Flow RL

Production streaming deployment still faces three engineering gates: **chunked finite-lookahead attention**, **artifact-free vocoding**, and **`1–4 NFE` few-step distillation paired with flow-matching RL**.

First, to break the multi-second startup latency of full-sentence DiT models, the Talker flow-matching decoder in **Qwen2.5-Omni** (`arXiv:2503.20215`) applies **sliding-window block attention with finite lookahead**: each `Current Block` attends only to a bounded number of `Past Block` and fixed `Future Block` chunks, capping startup latency to a fixed window (Figure 35-14). Moving further, `Qwen3-TTS-12Hz` eliminates future lookahead blocks altogether by combining 16 codebook layers with causal `Code2Wav`.

![Figure 35-14: Original Qwen2.5-Omni Talker sliding-window chunked flow-matching attention mask showing Past, Current, and finite Future Blocks](../figures/papers/tier1/PF-71.png)

*Figure 35-14 (Tier-1 paper figure `PF-71`) displays the diagonal-band mask of the sliding-window chunked flow-matching acoustic decoder: each current block sees only bounded historical blocks and a fixed lookahead block while masking all out-of-window frames, balancing local prosody continuity against a hard startup cap.*

Second comes **vocoder checkerboard suppression**. Time-domain transposed convolutions (`HiFi-GAN`, `arXiv:2010.05646`; `BigVGAN`, `arXiv:2206.04658`) act like a stamp of width $K$ stepped by stride $S$: overlap multiplicity $m[n]$ stays flat if and only if $S \mid K$, otherwise injecting a checkerboard buzz at $f_s / S$. Frequency-domain vocoders with fixed iSTFT (`Vocos`, `arXiv:2306.00814`; `HiFTNet`) instead predict log-magnitude and unit-circle phase $(\cos\hat{\phi}, \sin\hat{\phi})$, sidestepping transposed convolutions by design:

$$
m[n] = \sum_{t=0}^{N_{\mathrm{in}}-1}\mathbb{I}(tS \le n < tS + K) \ \text{uniform} \iff S \mid K,
\qquad
\hat{X}[k,\ell] = \exp(\hat{a}[k,\ell])\bigl(\cos\hat{\phi}[k,\ell] + \mathrm{j}\sin\hat{\phi}[k,\ell]\bigr), \quad L_{\mathrm{tail}} = N_{\mathrm{fft}} - H \tag{35-11}
$$

Here, $m[n]$ denotes the overlap multiplicity at output sample $n$, $S$ and $K$ represent stride and kernel width, $\hat{X}[k,\ell]$ is the predicted complex spectrogram, and $L_{\mathrm{tail}}$ is the streaming iSTFT tail buffer length (`1024 - 256 = 768` samples). A quick check at $S = 2$ makes the rule obvious: $K = 5$ leaves an alternating **`3, 2, 3, 2, 3`** overlap sawtooth across interior samples, whereas $K = 4$ flattens multiplicity to **`2, 2, 2, 2, 2`** and eliminates checkerboard hum (see [Chapter 17 §17.4.2](17_pluggable-speech-output-codecs.md#sec-17-4-2) for click-free causal ring buffers).

The third gate compresses 16–32 NFE into **`1–4 NFE` few-step flow distillation**. Truncating an undistilled curved field to 2 Euler steps overshoots the bend and collapses audio quality (compare [`16-step reference`](../codes/chapters/ch13/audio/ch13_ode_16step_reference.wav) against [`naive 2-step Euler`](../codes/chapters/ch13/audio/ch13_ode_2step_naive_euler_collapse.wav) at `-19.7 dB` and [`2-step MeanFlow`](../codes/chapters/ch13/audio/ch13_ode_2step_meanflow_clean.wav) at `+18.9 dB`). Following early consistency and shortcut work, modern recipes converge on JVP-free **`IntMeanFlow`** (`arXiv:2510.07979`, evolving from `MeanFlow`, `arXiv:2505.13447`) and teacher-free **`Kyutai LSD`** (`arXiv:2505.18825`):

$$
\begin{aligned}
\mathrm{IntMeanFlow:}\quad & \mathbf{u}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) = \frac{1}{\tau_{\mathrm{dst}} - \tau_{\mathrm{src}}}\int_{\tau_{\mathrm{src}}}^{\tau_{\mathrm{dst}}}\mathbf{v}(\mathbf{z}_s, s)\,\mathrm{d}s = \mathbf{v} + (\tau_{\mathrm{dst}} - \tau_{\mathrm{src}})\!\left(\frac{\partial \mathbf{u}}{\partial \mathbf{z}}\mathbf{v} + \frac{\partial \mathbf{u}}{\partial \tau_{\mathrm{src}}}\right), \\
\mathrm{Kyutai\ LSD:}\quad & \frac{\partial}{\partial \tau_{\mathrm{dst}}}\, f_\phi(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}, \mathbf{h}_t) = \mathbf{b}_{\tau_{\mathrm{dst}}}\!\bigl(f_\phi(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}, \mathbf{h}_t),\; \mathbf{h}_t\bigr)
\end{aligned} \tag{35-12}
$$

Here, $\mathbf{u}$ denotes the interval-average chord velocity over $[\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}]$, $\mathbf{v}$ denotes instantaneous velocity, $f_\phi$ represents the two-time flow map head, $\mathbf{b}_{\tau_{\mathrm{dst}}}$ is the endpoint tangent velocity field, and $\mathbf{h}_t$ is the backbone hidden state. `IntMeanFlow` drops expensive JVP backpropagation and can absorb CFG during distillation; `Kyutai LSD` enforces semigroup consistency and endpoint tangent matching to learn a 1-step jump, though production systems prefer **`2–4 NFE`** to keep fricatives crisp.

For post-training reinforcement learning, deterministic ODEs lack step-level probability densities. Alongside forward push-pull **`DiffusionNFT`** (`arXiv:2509.16117`) and discrete straight-through **`DiffRO`** (`arXiv:2507.05911`) covered in [Chapter 26 §26.5](26_audio-online-rl-domains.md#sec-26-5), audio-native **`FlowTTS-GRPO`** (`arXiv:2606.23190`, adapted from vision `Flow-GRPO`, `arXiv:2505.05470`) builds a stochastic transition along reverse denoising time $\tau_{\mathrm{rev}} = 1 - \tau \in (0, 1)$.

Crucially, the velocity field $\mathbf{v}_\theta$ here follows increasing reverse noising time $\tau_{\mathrm{rev}}$ ($\boldsymbol{\epsilon} - \mathbf{x}_{\mathrm{data}}$), carrying the exact opposite sign to the forward flow velocity $\mathbf{x}_1 - \mathbf{x}_0$ in Eq. `(35-6)`. Applying Tweedie's score $\nabla_{\mathbf{x}}\ln p_{\tau_{\mathrm{rev}}} = -[\mathbf{x}_{\tau_{\mathrm{rev}}} + (1-\tau_{\mathrm{rev}})\mathbf{v}_\theta]/\tau_{\mathrm{rev}}$ yields a marginal-preserving reverse SDE whose Euler–Maruyama discretization produces a closed-form Gaussian step log-likelihood:

$$
\begin{aligned}
\mathrm{d}\mathbf{x}_{\tau_{\mathrm{rev}}} &= \left[\mathbf{v}_\theta(\mathbf{x}_{\tau_{\mathrm{rev}}}, \tau_{\mathrm{rev}}) - \frac{\sigma_{\tau_{\mathrm{rev}}}^2}{2}\,\nabla_{\mathbf{x}}\ln p_{\tau_{\mathrm{rev}}}(\mathbf{x}_{\tau_{\mathrm{rev}}})\right]\mathrm{d}\tau_{\mathrm{rev}} + \sigma_{\tau_{\mathrm{rev}}}\,\mathrm{d}\bar{\mathbf{w}}_{\tau_{\mathrm{rev}}}, \\
\boldsymbol{\mu}_\theta &= \mathbf{x}_{\tau_{\mathrm{rev}}} - \left[\mathbf{v}_\theta + \frac{\sigma_{\tau_{\mathrm{rev}}}^2}{2\tau_{\mathrm{rev}}}\bigl(\mathbf{x}_{\tau_{\mathrm{rev}}} + (1-\tau_{\mathrm{rev}})\mathbf{v}_\theta\bigr)\right]\Delta\tau_{\mathrm{rev}}, \\
\ln \pi_\theta(\mathbf{x}_{\tau_{\mathrm{rev}}-\Delta\tau_{\mathrm{rev}}} \mid \mathbf{x}_{\tau_{\mathrm{rev}}}) &= -\frac{\|\mathbf{x}_{\tau_{\mathrm{rev}}-\Delta\tau_{\mathrm{rev}}} - \boldsymbol{\mu}_\theta\|_2^2}{2\sigma_{\tau_{\mathrm{rev}}}^2 \Delta\tau_{\mathrm{rev}}} + \mathrm{const}
\end{aligned} \tag{35-13}
$$

Here, $\sigma_{\tau_{\mathrm{rev}}}$ denotes the injected step noise scale, $\mathrm{d}\bar{\mathbf{w}}_{\tau_{\mathrm{rev}}}$ represents the reverse Wiener increment, $\boldsymbol{\mu}_\theta$ denotes the single-step transition mean, and $\ln \pi_\theta$ provides the exact policy log-likelihood consumed by Chapter 25 GRPO/DAPO optimizers. Mind both singular boundaries: $1/\tau_{\mathrm{rev}}$ diverges as $\tau_{\mathrm{rev}} \to 0^+$, and a vanishing denominator $\sigma_{\tau_{\mathrm{rev}}} \to 0^+$ explodes importance ratios. Implementations set $\sigma_{\tau_{\mathrm{rev}}} = a\sqrt{\tau_{\mathrm{rev}}/(1-\tau_{\mathrm{rev}})}$, skip the terminal step, and retune the noise schedule for high-frequency speech detail.

Regardless of which optimizer sits downstream, TTS exposes a uniform **four-dimensional normalized reward interface** $R_{\mathrm{TTS}} = \sum_{j=1}^4 w_j r_j$ paired with a minimum-component guardrail to stop single-metric reward hacking such as the robotic cadence exposed by `WaveRL` (`arXiv:2612.18324`):

| Typical TTS Failure | Normalized Reward Interface | Single-Metric Reward-Hacking Counterexample |
|---|---|---|
| **Word skips / mumbling** | Intelligibility $r_{\mathrm{intel}} = \mathrm{clip}(1 - \mathrm{WER}, 0, 1)$ | Chasing minimum WER alone induces slow, robotic announcer speech |
| **Timbre drift** | Speaker fidelity $r_{\mathrm{sim}} = \mathrm{clip}(\mathrm{SIM\text{-}o}, 0, 1)$ | Chasing `SIM-o` alone copies prompt background noise and flat pitch |
| **Duration drift** | Duration match $r_{\mathrm{dur}} = \exp(-2\lvert\ln(D_{\mathrm{gen}}/D_{\mathrm{ref}})\rvert)$ | Over-constraining length deletes breathing pauses and sounds rushed |
| **Loops / buzzing** | Stability $r_{\mathrm{stab}} = \exp(-0.75\, N_{\mathrm{loop}})$ | Over-penalizing repetition damages natural reduplication and laughter |

<a name="sec-35-2-5"></a>

### 35.2.5 Emotion Disentanglement, Multi-Speaker Podcast Prosody, In-Place Editing, and Alignment-Free Pronunciation QA

Attribute disentanglement (`NaturalSpeech 3`, `arXiv:2403.03100`; `Vevo` and `Vevo2`, `arXiv:2502.07243`, `arXiv:2508.16332`) factors content, prosody, and speaker timbre into near-orthogonal subspaces, cutting cross-attribute linear leakage $R^2$ by over `95%`. Audition the four controlled Audio Pack v2 clips below, which lock one Mandarin speaker and one sentence (*"Let's discuss the new proposal at three o'clock in the conference room this afternoon."*). Rendered via offline controlled synthesis at shared gain `1.004` (lower volume before playing), they confirm strict monotonic duration ordering (`sad > neutral > happy > angry`) and exact inverse monotonic separation in median $f_0$ and $f_0$ IQR:

| Audition Track (`16 kHz`, Same Speaker and Text) | Duration | Median $f_0$ / $f_0$ IQR | RMS (`dBFS`) | Listening Focus |
|---|---:|---:|---:|---|
| [`emo_same_text_sad.wav`](../assets/audio/v2/scenes/emo_same_text_sad.wav) | **`4.99 s`** | `148 Hz` / `71 Hz` | `-18.5` | Slowest pace, lowest pitch, narrow flat contour |
| [`emo_same_text_neutral.wav`](../assets/audio/v2/scenes/emo_same_text_neutral.wav) | `3.24 s` | `237 Hz` / `104 Hz` | `-18.1` | Steady baseline speaking rate and pitch |
| [`emo_same_text_happy.wav`](../assets/audio/v2/scenes/emo_same_text_happy.wav) | `2.57 s` | `310 Hz` / `146 Hz` | `-17.8` | Brisk upward lilt with lively pitch swings |
| [`emo_same_text_angry.wav`](../assets/audio/v2/scenes/emo_same_text_angry.wav) | **`2.09 s`** | **`356 Hz` / `183 Hz`** | `-17.6` | Urgent high pitch with sharp `4–8 kHz` energy |

Multi-speaker podcasts avoid artificial silence padding by combining **asymmetric floor-transfer offsets (FTO)** (`+150–250 ms` on regular turns, negative-FTO overlap on backchannels and interruptions) with **cross-turn pitch entrainment** ($\alpha_{\mathrm{ent}} = 0.25$, Figure 35-15). On the discrete non-autoregressive side, **MaskGCT** (`arXiv:2409.00750`) unmasks two stages (`T2S / S2A`) under a cosine mask ratio $\gamma(r/R) = \cos(\frac{\pi r}{2R})$. For $L = 100$ and $R = 8$, the first two rounds reveal only `8` slots to anchor stressed vowels, while the last two rounds rapidly fill `38` fine-detail slots—curbing early error amplification and setting the stage for continuous-time absorbing discrete diffusion in §35.4.

![Figure 35-15: Multi-speaker podcast dual parallel tracks showing negative-FTO overlap scheduling and cross-turn pitch entrainment](../figures_en/fig109_concept_podcast_dialogue_prosody.png)

*Figure 35-15 shows how `11.6%` total negative-FTO backchannel overlap and gentle cross-turn pitch convergence eliminate robotic turn-cutting.*

Even strictly causal decoders can perform variable-length bidirectional editing. **`VoiceCraft`** (`arXiv:2403.16973`) splits a clip—such as replacing the 5-character span `[third-floor cafe]` inside bundled reference [`hero_zh_cafe_clean_3200ms.wav`](../assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav) with the 7-character phrase `"fourth-floor conference lobby"`—into `[L, E, R]`. It deletes `E` leaving `<MASK>`, moves right context `R` forward, appends a trailing `<MASK>` to form `[L, <MASK>, R, <MASK>]`, and lets the causal decoder generate arbitrary-length replacement tokens until `<END>` before splicing them back seamlessly. Because both `L` and `R` lie strictly to the left of the generation cursor, standard lower-triangular masking sees full bidirectional context with no fixed-duration constraint (see `kNN-VC`, `arXiv:2305.18975`, for training-free voice conversion and `Step-Audio-EditX`, `arXiv:2511.03601`, for instruction-driven editing).

To catch misread heteronyms and dropped syllables automatically before launch, **segmentation-free CTC goodness-of-pronunciation (`GOP-SF`, `arXiv:2507.16838`)** replaces brittle forced-alignment `GOP-FA`:

$$
\mathrm{GOP}_{\mathrm{SF}}(u;\, \mathbf{y}, \mathbf{X}) = \ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) - \mathrm{logsumexp}_{q \in \mathcal{V}}\!\left(\ln P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X})\right) \le 0 \tag{35-14}
$$

Here, $\mathbf{y}$ denotes the target phoneme sequence, $\mathbf{y}_{u \leftarrow q}$ substitutes candidate phoneme $q \in \mathcal{V}$ at slot $u$, and $\ln P_{\mathrm{CTC}}$ denotes full-path marginalized CTC log-likelihood. When speaking rate shifts `/ae/` right by 1 frame, `GOP-FA` drops falsely to `-1.51`, whereas `GOP-SF` holds steady at `-0.01` and penalizes only genuine mispronunciation down to `-4.76` (Figure 35-16).

![Figure 35-16: Robustness comparison of forced-alignment GOP-FA versus segmentation-free GOP-SF under boundary drift](../figures_en/fig34_ch06_capt_gop_scoring.png)

*Figure 35-16 shows stale alignment boundaries triggering false alarms in `GOP-FA`, while full-path marginalization keeps `GOP-SF` near zero unless a genuine pronunciation error occurs.*

---

<a name="sec-35-3"></a>

## 35.3 Tokenizer-Free Continuous-Latent Audio Language Models: Shannon Capacity, MELLE, $\sigma$-VAE, and Asymmetric AudioVAE

Quantizing continuous speech into discrete codebooks turns an oil painting into mosaic tiles, imposing a rate-distortion ceiling, $Q\times$ multi-codebook sequence inflation, $(Q-1)$-frame delay-pattern lag, and straight-through estimator gradient bias. This section examines continuous-latent audio language models that remove discrete codebooks altogether.

<a name="sec-35-3-1"></a>

### 35.3.1 Continuous Shannon Capacity Ledger and Tokenizer-Free Dual-Architecture Panorama

Under equivalent Gaussian floor noise combining encoding distortion, VAE noise injection, and prediction uncertainty, a $D$-dimensional continuous latent frame at frame rate $f_r$ and linear signal-to-noise ratio $\mathrm{SNR} = 10^{\mathrm{SNR}_{\mathrm{dB}}/10}$ carries effective per-frame Shannon capacity $C_{\mathrm{frame}}$ and equivalent bitrate $R_{\mathrm{cont}}$:

$$
C_{\mathrm{frame}} = \frac{D}{2}\log_2\!\bigl(1 + \mathrm{SNR}\bigr), \qquad R_{\mathrm{cont}} = f_r\,C_{\mathrm{frame}} \tag{35-15}
$$

Here, $D$ denotes latent dimensionality, $\mathrm{SNR}$ is the linear signal-to-noise ratio, and $f_r$ is the frame rate. At `12.5 Hz` (`80 ms/frame`, `125` frames per `10 s`), a 32-dimensional continuous stream at `20 dB` ($\mathrm{SNR} = 100$) achieves $16\log_2(101) \approx \mathbf{106.53\ \mathrm{bits/frame}}$ and **`1,331.6 bps`**—surpassing an 8-layer discrete `Mimi` stream by `1.21×` with zero sequence inflation and zero codebook lag:

| Accounting Dimension | 8-RVQ Discrete Stream (`Mimi`, $V_q=2{,}048$) | 32-D Continuous Latent Stream (`CALM`, `20 dB` SNR) |
|---|---|---|
| **`10 s` backbone sequence length** | Flattened `1,000` tokens (`8×` expansion) | Only **`125` frames** (1 slot per frame) |
| **Intrinsic delay-pattern lag** | $(8 - 1) \times 80 = \mathbf{560\ \mathrm{ms}}$ | **`0 ms`** |
| **Effective per-frame capacity / bitrate** | `88 bits/frame` / `1,100.0 bps` | **`106.53 bits/frame` / `1,331.6 bps`** |

![Figure 35-17: Side-by-side comparison of tokenizer-free continuous-latent audio LM architectures—Kyutai CALM / Pocket-TTS and Microsoft VibeVoice](../figures_en/fig132_concept_continuous_lm_calm_vibevoice.png)

*Figure 35-17 panel `(a)` shows a `12.5 Hz` continuous Mimi-VAE paired with a 1-step LSD flow-map head; panel `(b)` shows a `7.5 Hz` dual-branch $\sigma$-VAE packing 90-minute podcasts into a `64K` context window inside a stable posterior band.*

![Figure 35-18: Full landscape of tokenizer-free continuous-latent autoregressive models and absorbing-mask discrete diffusion audio LMs](../figures_en/svg/svg_arch_ch17_continuous_diffusion_full_map.svg)

*Figure 35-18 traces the continuous progression `MELLE → VibeVoice → CALM → VoxCPM2` across the top row, while the bottom row compares `DIFFA-2` full-sequence bidirectional unmasking against `BD3-LM` block-causal KV-cache acceleration.*

<a name="sec-35-3-2"></a>

### 35.3.2 Variational Gaussian Continuous Autoregression and `MELLE` Spectral Flux Loss

Deterministic MSE regression on continuous Mel frames blurs multimodal syllables into dull averages. Because adjacent `10 ms` frames correlate tightly, it also invites frame-copying stalls. **MELLE** (`arXiv:2407.08551`) restores stochasticity with a reparameterized diagonal Gaussian head, centers its analytical KL prior on the ground-truth frame $\mathcal{N}(\mathbf{y}_t^{\mathrm{gt}}, \mathbf{I})$ to regulate variance, and adds a negatively signed **spectral flux loss** $\mathcal{L}_{\mathrm{flux}}$ that pushes predictions away from simply copying the preceding frame:

$$
\begin{aligned}
\bigl[\boldsymbol{\mu}_t,\; \ln\boldsymbol{\sigma}_t^2\bigr] &= \mathbf{W}_G \mathbf{h}_t + \mathbf{b}_G, \qquad \mathbf{z}_t = \boldsymbol{\mu}_t + \boldsymbol{\sigma}_t \odot \boldsymbol{\epsilon}, \qquad \mathcal{L}_{\mathrm{MELLE}} = \mathcal{L}_{\mathrm{reg}} + \lambda_{\mathrm{KL}}\mathcal{L}_{\mathrm{KL}} + \lambda_{\mathrm{flux}}\mathcal{L}_{\mathrm{flux}} + \lambda_{\mathrm{stop}}\mathcal{L}_{\mathrm{stop}}, \\
\mathcal{L}_{\mathrm{KL}} &= \frac{1}{2}\sum_{t=0}^{T-1}\sum_{d=1}^{D}\Bigl(\sigma_{t,d}^2 + (\mu_{t,d} - y_{t,d}^{\mathrm{gt}})^2 - 1 - \ln\sigma_{t,d}^2\Bigr), \qquad \mathcal{L}_{\mathrm{flux}} = -\sum_{t=1}^{T-1}\bigl\|\boldsymbol{\mu}_t - \mathbf{y}_{t-1}^{\mathrm{gt}}\bigr\|_1
\end{aligned} \tag{35-16}
$$

Here, $\boldsymbol{\mu}_t$ and $\boldsymbol{\sigma}_t$ denote the variational head mean and standard deviation, $\mathcal{L}_{\mathrm{reg}}$ represents the pre-net and PostNet $L_1 + L_2$ regression loss, and the paper sets $\lambda_{\mathrm{KL}}, \lambda_{\mathrm{flux}}, \lambda_{\mathrm{stop}}$ to `0.1 / 0.5 / 1.0`. A 4-D diagonal Gaussian single-step check ($\sigma = 0.5$, squared residual sum `0.18`) yields a negative log-likelihood of `1.26 nats`. On an evolving spectrogram, copying the previous frame gives `0.00` flux and a total loss of **`8.28`**, whereas tracking the moving formant lowers flux to **`-3.46`** and total loss to **`0.62`**.

<a name="sec-35-3-3"></a>

### 35.3.3 $\sigma$-VAE Dual Shannon Corridor, Lyapunov Stability Lower Bound, and `VibeVoice` 120-Step Closed-Loop Spectral Radius

Long-form continuous autoregression acts like photocopying a photocopy: if step-$t$ error amplifies when fed back into step $t+1$, audio collapses into screeching distortion within tens of seconds. **VibeVoice** (`arXiv:2508.19205`) blocks that collapse by injecting fixed-distribution noise via $\sigma$-VAE so the encoder cannot drive variance to zero (the left cliff). Its six-stage stride chain `[8, 5, 5, 4, 2, 2]` compresses `24 kHz` speech down to `7.5 Hz`, fitting **`116.5 minutes`** into a `64k` context window after reserving `20%` for text—`53×` longer than `50 Hz` 8-RVQ streams:

$$
\mathbf{z}_t = \boldsymbol{\mu}_\phi(\mathbf{x})_t + |\sigma_{\mathrm{inj}}| \odot \boldsymbol{\epsilon}_t \quad \bigl(\boldsymbol{\epsilon}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{64})\bigr),
\qquad
R_{\mathrm{VibeVoice}} = 8 \times 5 \times 5 \times 4 \times 2 \times 2 = 3{,}200 \implies f_r = 7.5\ \mathrm{Hz} \tag{35-17}
$$

Here, $\boldsymbol{\mu}_\phi(\mathbf{x})_t \in \mathbb{R}^{64}$ denotes the acoustic encoder mean, $\sigma_{\mathrm{inj}} \sim \mathcal{N}(0, C_\sigma^2)$ is folded to its magnitude as the injected noise scale (used directly as the equivalent scale $\sigma_{\mathrm{inj}}$ in the stability analysis below), and $R_{\mathrm{VibeVoice}}$ represents the total downsampling factor.

Training-time noise injection forces the predictor to apply a Wiener ridge-shrinkage damping factor $\gamma(\sigma_{\mathrm{inj}}) = \sigma_z^2 / (\sigma_z^2 + \sigma_{\mathrm{inj}}^2)$. Under steady transition $a$ and open-loop perturbation gain $\eta$, the closed-loop spectral radius becomes $\lambda_{\mathrm{cl}} = \gamma(\sigma_{\mathrm{inj}})(a + \eta)$. Enforcing Lyapunov stability $|\lambda_{\mathrm{cl}}| < 1$ yields the **stability lower bound** $\sigma_{\min}$, while preserving a minimum effective bitrate $R_{\min}$ across $D$ dimensions yields the **Shannon capacity upper bound** $\sigma_{\max}$ against over-noised posterior collapse (the right cliff):

$$
\sigma_{\mathrm{inj}} > \sigma_{\min} \triangleq \sigma_z\sqrt{\max(a + \eta - 1,\; 0)},
\qquad
\sigma_{\mathrm{inj}} \le \sigma_{\max} \triangleq \frac{\sigma_z}{\sqrt{2^{2 R_{\min} / (D f_r)} - 1}} \tag{35-18}
$$

Here, $\sigma_z$ denotes the per-dimension signal standard deviation, $a$ and $\eta$ represent the transition and perturbation coefficients, and $[\sigma_{\min}, \sigma_{\max}]$ defines the safe operating corridor. A 3-step check makes the damping concrete: starting from offset `1.00` with open-loop gain `1.1`, unregularized rollout grows to `1.33` in 3 steps; enabling $\sigma$-VAE with $\gamma = 0.8$ lowers the spectral radius to `0.88` and pulls error back down to **`0.68`**.

Plugging VibeVoice parameters $a = 0.96,\ \eta = 0.08,\ \sigma_z^2 = 0.50,\ D = 64,\ f_r = 7.5\ \mathrm{Hz}$ gives $\sigma_{\min} = 0.1414$. Carrying a full single-branch acoustic budget (`1,000 bps`) squeezes the corridor to `[0.1414, 0.172]`, whereas adding a parallel semantic branch cuts acoustic load to `500 bps` and widens the safe band to `[0.172, 0.393]` (by contrast, narrowing latent width to $D = 16$ collapses the upper bound to `0.0022 < 0.1414`, closing the corridor completely). The table below records the complete **VibeVoice 120-step closed-loop spectral-radius measurements**:

| Noise Level $\sigma_{\mathrm{inj}}$ | Ridge Shrinkage $\gamma$ | Closed-Loop Radius $\lambda_{\mathrm{cl}}$ | 120-Step Error and Final-Frame RMS | Effective Acoustic Bitrate | Dual-Corridor Verdict |
|---|---:|---:|---|---:|---|
| `0.00` (no noise) | `1.000` | `1.040 > 1` | Amplifies `111×` / RMS **`12.62`** | Unbounded injection | Left cliff: exponential blowup |
| `0.10` (under-noised) | `0.980` | `1.020 > 1` | Amplifies `10.3×` / keeps climbing | `1,361 bps` | Below `0.1414`, unstable |
| **`0.35` (stable)** | **`0.803`** | **`0.835 < 1`** | RMS drops to **`0.094`** (**`134×`** lower) | **`563 bps`** | Safely inside dual band `[0.172, 0.393]` |
| `2.00` (over-noised) | `0.111` | `0.116 < 1` | Converges but buries signal | **`40.8 bps`** | Right cliff: posterior collapse |

![Figure 35-19: Continuous-latent exposure-bias drift and the σ-VAE dual-tier Shannon stability corridor (134× 120-step error compression)](../figures_en/fig72_ch15_sigma_vae_posterior.png)

*Figure 35-19 confirms on the left that $\sigma = 0.35$ slashes 120-step final-frame RMS from `12.62` down to `0.094`, while the right panel marks the narrow solo band `[0.1414, 0.172]` and wider dual-branch band `[0.172, 0.393]`.*

To model multimodal per-step acoustic distributions, VibeVoice attaches a lightweight 4-layer diffusion head atop Qwen2.5 and optimizes next-token diffusion (NTD) along reverse time $\tau_{\mathrm{rev}} \in [0, 1]$:

$$
\mathcal{L}_{\mathrm{NTD}}(\theta, \psi) = \mathbb{E}_{t,\, \tau_{\mathrm{rev}},\, \boldsymbol{\epsilon}}\!\left[\Bigl\|\boldsymbol{\epsilon}_\psi\!\bigl(\sqrt{\bar{\alpha}_{\tau_{\mathrm{rev}}}}\,\mathbf{z}_t + \sqrt{1 - \bar{\alpha}_{\tau_{\mathrm{rev}}}}\,\boldsymbol{\epsilon},\; \tau_{\mathrm{rev}},\; \mathbf{h}_t\bigr) - \boldsymbol{\epsilon}\Bigr\|_2^2\right] \tag{35-19}
$$

Here, $\bar{\alpha}_{\tau_{\mathrm{rev}}}$ denotes the reverse signal-retention coefficient, $\boldsymbol{\epsilon}_\psi$ represents the 4-layer diffusion head (`123M / 40M`), and $\mathbf{h}_t$ is the backbone hidden state. On GPU, 10 steps with CFG (`20 NFE`) take roughly `51 ms` per frame ($\mathrm{RTF} \approx 0.38$), yet porting multi-step NFE directly to CPU quickly bottlenecks latency.

<a name="sec-35-3-4"></a>

### 35.3.4 `Kyutai CALM / Pocket-TTS` 1-Step LSD and `VoxCPM2` Asymmetric AudioVAE

To clear the pure-CPU real-time bar, **Kyutai CALM** (`arXiv:2509.06926`) and 100M **Pocket-TTS** strip RVQ from Mimi to form a `12.5 Hz`, 32-dimensional continuous Mimi-VAE and replace multi-step sampling with a 1-step MLP flow-map head trained via **LSD** in Eq. `(35-12)`. At inference, the model draws one temperature-scaled Gaussian sample $\boldsymbol{\epsilon}' \sim \mathcal{N}(\mathbf{0}, T_{\mathrm{temp}}\mathbf{I})$ and emits the latent frame directly in **`1 NFE`**: $\hat{\mathbf{z}}_t = f_\phi(\boldsymbol{\epsilon}', 0, 1, \mathbf{h}_t)$.

On a `12.5 Hz` (`80 ms/frame`) laptop CPU budget (`11.0 ms` backbone, `2.0 ms` per flow-head pass), 16-step CFG flow matching (`32 NFE`) takes `75.0 ms` ($\mathrm{RTF} = 0.94$), whereas **1-step LSD** finishes in just **`13.0 ms`** ($\mathrm{RTF} = 0.16$, reaching **`6.15×` real-time** and speeding up by `5.77×`). Along the same research axis, open-source `MingTok-Audio` (`arXiv:2511.05516`) demonstrates unifying understanding and generation over `50 Hz` VQ-free continuous latents.

Why cannot ordinary flow matching simply drop to 1-step Euler? Consider a 2D rotating spiral $\mathbf{x}(\tau) = \mathbf{z}_t + (1 - \tau)\mathbf{R}(\omega\tau)(\mathbf{x}_0 - \mathbf{z}_t)$ targeting `[0, 0]` from `[1, 0]` with angle $\omega = \pi/2$. The starting tangent velocity is `[-1, +1.57]`, so 1-step Euler flies straight along the tangent to `[0, +1.57]` with error `1.57` (rising to `8.08` on a strongly curved 4D spiral with $\omega = 2.4\ \mathrm{rad}$). Only `LSD`, which regresses the direct endpoint chord map, clears curved trajectories in `1 NFE`.

Addressing asymmetric pipelines that ingest `16 kHz` input yet emit `48 kHz` studio full-band speech, **VoxCPM2** (`arXiv:2606.06928`, Apache-2.0) introduces **Asymmetric AudioVAE V2**. Its encoder downsamples by `[2, 5, 8, 8]` ($R_{\mathrm{enc}} = 640$) into `25 Hz`, 64-D latents, while its decoder upsamples by `[8, 6, 5, 2, 2, 2]` ($R_{\mathrm{dec}} = 1{,}920$) to synthesize native `48 kHz` audio; a 512-D 9-level semi-discrete FSQ bottleneck stabilizes deep semantics before a 12-layer local block flow-matching module (`LocDiT`) restores fine detail:

$$
\rho_{\mathrm{asym}} = \frac{R_{\mathrm{dec}}}{R_{\mathrm{enc}}} = \frac{1{,}920}{640} = 3.0,
\qquad
\Delta f_{\mathrm{Nyquist}} = \frac{f_{s,\mathrm{out}} - f_{s,\mathrm{in}}}{2} = 24.0 - 8.0 = +16.0\ \mathrm{kHz} \tag{35-20}
$$

Here, $\rho_{\mathrm{asym}}$ denotes the asymmetric super-resolution ratio and $\Delta f_{\mathrm{Nyquist}}$ represents the one-sided Nyquist bandwidth gain. Keep the physics clear: this upsampling is generative high-frequency reconstruction grounded in human vocal priors and offers no physical fidelity guarantee for out-of-distribution instrument harmonics or industrial acoustic fingerprints.

---

<a name="sec-35-4"></a>

## 35.4 Absorbing-Mask Discrete Diffusion, Block-Diffusion KV Reuse, and `VRPO` Antithetic Preference Alignment

Bidirectional discrete diffusion breaks strict left-to-right decoding, natively enabling seamless in-place word replacement and multi-slot parallel generation. Production viability rests on three pillars: **ELBO hazard-rate balancing**, **`BD3-LM` block-diffusion KV reuse**, and **`VRPO` antithetic variance reduction**.

![Figure 35-20: Panorama of absorbing-mask discrete diffusion, BD3-LM block-diffusion KV reuse, VRPO antithetic variance reduction, and AR RAS entropy guard](../figures_en/svg/svg_v3_v6_02_discrete_diff_vrpo_bd3lm.svg)

*Figure 35-20 traces four mechanisms across three panels. The left panel walks through the 4-step negative-entropy unmasking of `Case-11` (8-word sentence), while the middle panel shows `BD3-LM` freezing inter-block KV caches to cut startup latency to `17.2 ms` (`26.45×` faster). Top-right Panel C1 depicts `VRPO` antithetic pairing achieving `5.94×` variance reduction and `6.4×` Jensen debiasing. Bottom-right Panel C2 shows the AR `RAS` step-level Shannon entropy $H_t$ loop guard staying inside the `1.1–2.6 nats` corridor and preventing greedy lockup at step `46`.*

<a name="sec-35-4-1"></a>

### 35.4.1 Absorbing `[M]` Forward Noising, the ELBO Balance Scale, `Case-11` Walkthrough, and Six Bundled Audition Clips

Absorbing-state discrete diffusion (`MDLM`, `arXiv:2406.07524`; `LLaDA`, `arXiv:2502.09992`) steps along discrete masking time $\tau_{\mathrm{mask}} \in (0, 1]$, retaining each token with probability $\bar{\alpha}_{\tau_{\mathrm{mask}}}$ or masking it permanently to `[M]`. Under SUBS parameterization, the continuous-time negative ELBO reduces to masked cross-entropy weighted by the hazard ratio $w(\tau_{\mathrm{mask}}) = -\bar{\alpha}'_{\tau_{\mathrm{mask}}}/(1 - \bar{\alpha}_{\tau_{\mathrm{mask}}})$:

$$
\begin{aligned}
q(x_{\tau_{\mathrm{mask}},i} \mid x_{0,i}) &= \bar{\alpha}_{\tau_{\mathrm{mask}}}\,\delta_{x_{\tau_{\mathrm{mask}},i},\, x_{0,i}} + (1 - \bar{\alpha}_{\tau_{\mathrm{mask}}})\,\delta_{x_{\tau_{\mathrm{mask}},i},\, [\mathrm{M}]}, \\
\mathcal{L}_{\mathrm{MDM}}(\theta) &= -\mathbb{E}_{\tau_{\mathrm{mask}} \sim \mathcal{U}(0,1],\, (\mathbf{p}_0, \mathbf{r}_0),\, \mathbf{r}_{\tau_{\mathrm{mask}}} \sim q}\!\left[\frac{-\bar{\alpha}'_{\tau_{\mathrm{mask}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}}\sum_{i=1}^{L'} \mathbb{I}\!\bigl[r_{\tau_{\mathrm{mask}},i} = [\mathrm{M}]\bigr]\,\ln p_\theta\!\bigl(r_{0,i} \mid \mathbf{p}_0, \mathbf{r}_{\tau_{\mathrm{mask}}}\bigr)\right]
\end{aligned} \tag{35-21}
$$

Here, $\mathbf{p}_0$ denotes the fixed prompt, $\mathbf{r}_0 \in \mathcal{V}^{L'}$ is the target sequence, and $\delta_{a,b}$ denotes the Kronecker indicator. Under a linear schedule $\bar{\alpha}_{\tau_{\mathrm{mask}}} = 1 - \tau_{\mathrm{mask}}$, the weight becomes $w(\tau_{\mathrm{mask}}) = 1/\tau_{\mathrm{mask}}$, balancing every masking level identically: on a 4-token phrase (*"It is raining today"*, each token carrying `0.693 nats` raw entropy), masking 1 token at $\tau_{\mathrm{mask}} = 0.25$ times `4.0` and masking 3 tokens at $\tau_{\mathrm{mask}} = 0.75$ times `1.333` both equal **`2.773 nats`** exactly.

A deeper theoretical property follows in the continuous-time limit: the negative ELBO integral of the Bayes-optimal denoiser is strictly invariant to the masking schedule and **equals the exact sequence joint entropy** $H(X_1, \dots, X_L)$ with zero variational gap; a cosine schedule simply shifts more gradient weight onto final-stage refinement.

![Figure 35-21: Absorbing-mask diffusion balance scale on a four-token phrase and forward versus reverse time-axis polarity comparison](../figures_en/svg/svg_ch17_masked_diff_balance.svg)

*Figure 35-21 illustrates the `2.773 nats` balance between light and heavy masking, equal-area conservation $\tau_{\mathrm{mask}} \cdot (1/\tau_{\mathrm{mask}}) \equiv 1$, and the opposite polarities of forward and reverse time axes.*

During reverse unmasking, decoding too many coupled slots in a single step violates conditional independence and tears local seams via a KL penalty. **ReMDM** (`arXiv:2503.00307`) unlocks the most certain anchors first by negative Shannon entropy and optionally remasks uncertain slots. For fixed-canvas omni-modal diffusion, **Omni-Diffusion** (`arXiv:2603.06577`) adds a position penalty on trailing `[PAD]` slots so early rounds do not waste steps filling silence:

$$
H_i = -\sum_{v \in \mathcal{V}} p_\theta(v \mid \mathbf{p}_0, \mathbf{x}_{\tau_{\mathrm{mask},s-1}})\ln p_\theta(v \mid \mathbf{p}_0, \mathbf{x}_{\tau_{\mathrm{mask},s-1}}),
\qquad
\mathrm{Score}_i^{\mathrm{ent}} = -H_i,
\qquad
\mathrm{Score}_i^{\mathrm{omni}} = -H_i - \mathbb{I}[i \ge 100]\,\gamma_p\,\frac{i}{L} \tag{35-22}
$$

Here, $H_i$ denotes predictive Shannon entropy at masked slot $i$, $\gamma_p = 0.5$ is the tail-position penalty weight, and $L$ is total canvas length. A confident slot at `(0.90, 0.10)` has entropy `0.325 nats`, automatically unlocking before a hesitant `(0.50, 0.50)` slot at `0.693 nats`. Finite-step unmasking probabilities must use the exact ratio $(\bar{\alpha}_{\tau_{\mathrm{mask}}-\Delta\tau_{\mathrm{mask}}} - \bar{\alpha}_{\tau_{\mathrm{mask}}})/(1 - \bar{\alpha}_{\tau_{\mathrm{mask}}})$ to stay within `[0, 1]`.

![Figure 35-22: Three-stage evolution of absorbing discrete diffusion—DIFFA-2, LLaDA-TTS in-place infilling, and block-diffusion KV caching](../figures_en/fig133_concept_discrete_diffusion_diffa.png)

*Figure 35-22 traces full-sequence unmasking with `VRPO` in `DIFFA-2` (`arXiv:2601.23161`), seamless in-place word editing in `LLaDA-TTS` (`arXiv:2603.26364`), and streaming block-diffusion KV reuse.*

![Figure 35-23: Absorbing-mask discrete diffusion step phase transition and schedule profiles—confidence-guided unmasking hits 99.1% in 4 steps](../figures_en/fig73_ch15_masked_diffusion_steps.png)

*Figure 35-23 (left) shows confidence-guided unmasking climbing **`47.8% → 72.4% → 99.1% → 99.6%`** across $S = 1 \to 2 \to 4 \to 8$ steps, hitting a sharp knee at `4` steps and far outperforming 8-step random unmasking (`69.0%`); the right panel highlights heavy late-stage cosine weighting.*

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim14_masked_diffusion_lm.html?embed=1&amp;lang=en" data-sim-title="Sim-14 Kernel Lab: Absorbing-Mask Parallel Unmasking and σ-VAE Dual-Corridor Audit Bench">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-14 Kernel Lab — Absorbing-Mask Parallel Unmasking and σ-VAE Dual-Corridor Audit Bench
      <span class="sim-embed-sub">Load on demand · Tab 1 tests absorbing-mask unmasking and 1/τ balancing (2.773 nats); Tab 2 audits σ-VAE solo/dual bands and 120-step rollouts</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/sim14_masked_diffusion_lm.html?lang=en" target="_blank" rel="noopener">Open in New Tab</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

#### `Case-11`: 4-Step Absorbing Unmasking Walkthrough on an 8-Word Sentence and Six-Clip Bundled Audio Verification

Below is a 4-step negative-entropy unmasking walkthrough on the 8-word target **`"Today PM 3pm in room talk new plan"`** (matching Figure 35-20 Panel A slot for slot), contrasted against the `Step = 1` blind-guess counterexample:

| Unmasking Step ($\tau_{\mathrm{mask}}$) | Slot-Locking Policy (by $-H_i$) | Current 8-Slot Sequence State | Physical and Semantic Diagnosis |
|---|---|---|---|
| **Step 0** (`1.00`) | Initial fully absorbed canvas | `[M] [M] [M] [M] [M] [M] [M] [M]` | All 8 slots masked; no global frame established yet |
| **Step 1** (`0.75`) | Lock lowest-entropy `"Today"` (slot 1), `"plan"` (slot 8) | **`Today`** `[M] [M] [M] [M] [M] [M]` **`plan`** | Opening time word and closing object anchor both ends |
| **Step 2** (`0.50`) | Reveal next lowest `"PM"` (slot 2), `"talk"` (slot 6) | `Today` **`PM`** `[M] [M] [M]` **`talk`** `[M] plan` | Time phrase and main verb crystallize, narrowing modifiers |
| **Step 3** (`0.25`) | Lock `"in"` (slot 4), `"room"` (slot 5) | `Today PM [M]` **`in room`** `talk [M] plan` | Action aligns with location, leaving two local modifiers |
| **Step 4** (`0.00`) | Refine `"3pm"` (slot 3), `"new"` (slot 7) | **`Today PM 3pm in room talk new plan`** | Seamless 4-step recovery matching the `99.1%` knee in Figure 35-23 |
| **Counterexample: `Step = 1`** | One-shot independent blind guess on all 8 `[M]` slots | `Today night talk in plan 3pm room new` | Conditional independence tears neighbor coupling and word order |

Auditioning all six `16 kHz / 2.56 s` tracks below—derived from real English male voice master `en_male_clean.wav` under shared gain `1.0752` (lower volume before playing)—verifies all four physical boundaries across §35.3 and §35.4 in one pass:

| Bundled Audio (Master `en_male_clean.wav`) | Underlying Mechanism and Audible Window | Log-Mel RMSE | Key Diagnostic Takeaway |
|---|---|---:|---|
| [`ch16_ref_clean_phrase.wav`](../codes/chapters/ch16/audio/ch16_ref_clean_phrase.wav) | Clean continuous original (`0.00–2.56 s`) | `0.00` | Reference for natural pitch contour and smooth spectral envelope |
| [`ch16_discrete_low_bitrate_buzz.wav`](../codes/chapters/ch16/audio/ch16_discrete_low_bitrate_buzz.wav) | Low-bitrate coarse discrete quantization (`0.58–2.02 s`) | `4.49` | `12.5 Hz` four-centroid collapse plus high-frequency buzz |
| [`ch16_cont_ar_drift_no_sigma.wav`](../codes/chapters/ch16/audio/ch16_cont_ar_drift_no_sigma.wav) | Continuous AR drift without $\sigma$-VAE (`1.28–2.56 s`) | `2.60` (2nd half **`3.48`**) | Spectral radius `1.07 > 1`; metallic distortion erupts in second half |
| [`ch16_cont_ar_sigma_vae_stable.wav`](../codes/chapters/ch16/audio/ch16_cont_ar_sigma_vae_stable.wav) | Continuous AR stabilized by $\sigma$-VAE (`1.28–2.56 s`) | `0.29` (2nd half **`0.32`**) | Spectral radius `0.92`; second-half distortion cut by **`11.0×`** |
| [`ch16_discrete_diff_2step.wav`](../codes/chapters/ch16/audio/ch16_discrete_diff_2step.wav) | Discrete diffusion 2-step unmasking (`0.58–2.02 s`) | `1.81` | `56.3%` accuracy with abrupt timbre seam jumps |
| [`ch16_discrete_diff_8step.wav`](../codes/chapters/ch16/audio/ch16_discrete_diff_8step.wav) | Discrete diffusion 8-step refinement (full clip) | **`0.027`** | **`100%`** accuracy, seamless recovery cleaner than continuous rollout |

<a name="sec-35-4-2"></a>

### 35.4.2 Block-Diffusion Streaming KV-Cache Reuse (`BD3-LM`) and Engineering Routes

Full-sequence bidirectional diffusion recomputes the entire utterance at every step: **KV caching fails completely**, and startup latency equals full-sentence duration. **Block Diffusion (`BD3-LM`, `arXiv:2503.09573`)** partitions target length $L = N_b B_{\mathrm{blk}}$ into fixed blocks, **freezing causal KV caches across finished blocks while running $S_{\mathrm{blk}}$ bidirectional unmasking steps inside the active block**, so playback begins as soon as block `0` locks. Total attention-pair counts across the three paradigms are:

$$
\mathcal{C}_{\mathrm{full}} = S_{\mathrm{full}}\,(L_p + L)^2,
\qquad
\mathcal{C}_{\mathrm{block}} = \sum_{b=0}^{N_b - 1} S_{\mathrm{blk}}\,B_{\mathrm{blk}}\,\bigl(L_p + (b + 1)B_{\mathrm{blk}}\bigr),
\qquad
\mathcal{C}_{\mathrm{AR}} = \sum_{t=0}^{L - 1} \bigl(L_p + t + 1\bigr) \tag{35-23}
$$

Here, $L_p$ and $L$ denote prompt and target lengths, $S_{\mathrm{full}}$ and $S_{\mathrm{blk}}$ represent full-sequence and intra-block step counts, and $B_{\mathrm{blk}}$ is the block width (reducing identically to pure AR when $B_{\mathrm{blk}} = S_{\mathrm{blk}} = 1$). On `12.5 Hz`, `10.24 s` speech ($L_p = 32,\ L = 128$), full-sequence diffusion ($S_{\mathrm{full}} = 32$) evaluates `819,200` attention pairs with **`455.7 ms`** TTFA. **Block diffusion ($B_{\mathrm{blk}} = 16,\ S_{\mathrm{blk}} = 4$)** needs only **`3,072`** pairs for block `0` (`267×` smaller) and **`53,248`** pairs overall (`15.4×` less compute), locking startup at **`17.2 ms`** (**`26.45×`** faster) and holding `17.2 ms` even on `30 s` speech (**`130×`** faster). Production adopters include 8-step streaming block-diffusion **Chatterbox-Flash** (`arXiv:2605.30748`, MIT) and multilingual single-stage **OmniVoice** (`arXiv:2604.00688`).

![Figure 35-24: 8×8 attention mask and KV-cache comparison across pure AR, full-sequence discrete diffusion (DIFFA-2), and block diffusion (BD3-LM)](../figures_en/fig167_concept_block_diffusion_kv_masks.png)

*Figure 35-24 compares lower-triangular causal, full-bidirectional recompute, and block-staircase masks (choose block width `8–16` frames; widths $\le 2$ pay multi-step overhead and underperform pure AR).*

<a name="sec-35-4-3"></a>

### 35.4.3 `VRPO`: Antithetic ELBO Variance Reduction for Discrete-Diffusion Preference Alignment (`5.94×` Variance Cut and `6.4×` Debiasing)

Bidirectional discrete diffusion has no exact closed-form total log-likelihood, so DPO must estimate the preference margin via Monte Carlo ELBO: $\hat{\Delta}_{\mathrm{ELBO}} = (\hat{\mathcal{B}}_{\pi_\theta}(\mathbf{y}_w) - \hat{\mathcal{B}}_{\pi_{\mathrm{ref}}}(\mathbf{y}_w)) - (\hat{\mathcal{B}}_{\pi_\theta}(\mathbf{y}_l) - \hat{\mathcal{B}}_{\pi_{\mathrm{ref}}}(\mathbf{y}_l))$. Because the DPO loss $f(z) = -\ln\operatorname{sigmoid}(z)$ forms a strictly upward-curving convex bowl ($f''(z) \le 1/4$), **Jensen's inequality** ensures that even an unbiased estimator systematically inflates expected loss, with a second-order bias upper bound proportional to $\frac{1}{8}\beta_{\mathrm{DPO}}^2\mathrm{Var}(\hat{\Delta}_{\mathrm{ELBO}})$:

$$
\mathcal{L}_{\mathrm{DPO\text{-}E}}(\theta) = -\ln\operatorname{sigmoid}\!\bigl(\beta_{\mathrm{DPO}}\,\hat{\Delta}_{\mathrm{ELBO}}\bigr),
\qquad
\mathbb{E}\!\bigl[-\ln\operatorname{sigmoid}(\beta_{\mathrm{DPO}}\,\hat{\Delta}_{\mathrm{ELBO}})\bigr] - \Bigl(-\ln\operatorname{sigmoid}\!\bigl(\beta_{\mathrm{DPO}}\,\mathbb{E}[\hat{\Delta}_{\mathrm{ELBO}}]\bigr)\Bigr) \le \frac{1}{8}\beta_{\mathrm{DPO}}^2\,\mathrm{Var}(\hat{\Delta}_{\mathrm{ELBO}}) \tag{35-24}
$$

Here, $\beta_{\mathrm{DPO}} > 0$ denotes the preference inverse temperature and $\operatorname{sigmoid}(\cdot)$ represents the sigmoid function. A quick hand check exposes the trap: at true margin $\Delta = 0$ and $\beta_{\mathrm{DPO}} = 1$, exact loss is $\ln 2 \approx \mathbf{0.6931}$, yet an unbiased estimator oscillating equally between $\pm 2$ averages $\frac{1}{2}[\ln(1+e^{-2}) + \ln(1+e^2)] \approx \mathbf{1.1269}$—a **`+62.6%`** phantom inflation! Sampling must also truncate time to $[\epsilon_\tau, 1]$ (such as `[0.02, 1]`) so the second moment of $1/\tau_{\mathrm{mask}}$ remains finite.

Under a fixed forward budget $N_{\mathrm{mc}} = n_{\tau_{\mathrm{mask}}}\,n_{\mathrm{mask}}$, **VRPO** from **LLaDA 1.5** (`arXiv:2505.19223`) and **DIFFA-2** (`arXiv:2601.23161`) slashes variance at zero extra compute via two pillars. First, by the law of total variance, the second term is fixed once $N_{\mathrm{mc}}$ is fixed, so setting $n_{\mathrm{mask}} = 1$ allocates all $n_{\tau_{\mathrm{mask}}} = N_{\mathrm{mc}}$ passes to distinct timesteps and minimizes variance. Second, pairing mirrored times $\tau'_{\mathrm{mask},k} = 1 + \epsilon_\tau - \tau_{\mathrm{mask},k}$ with complementary masks $\mathbf{1} - \mathbf{u}_k$ (sharing seeds with the reference model) multiplies total variance by $(1 + \rho)$ whenever pair correlation $\rho < 0$:

$$
\begin{aligned}
\mathrm{Var}\!\bigl(\bar{Z}_{n_{\tau_{\mathrm{mask}}}, n_{\mathrm{mask}}}\bigr) &= \frac{\mathrm{Var}_{\tau_{\mathrm{mask}}}\bigl(\mu(\tau_{\mathrm{mask}})\bigr)}{n_{\tau_{\mathrm{mask}}}} + \frac{\mathbb{E}_{\tau_{\mathrm{mask}}}\bigl[v(\tau_{\mathrm{mask}})\bigr]}{N_{\mathrm{mc}}}, \\
\tilde{\mathcal{B}}_{\pi_\theta}(\mathbf{y}) &= \frac{1}{N_{\mathrm{mc}}}\sum_{k=1}^{N_{\mathrm{mc}}/2}\Bigl[\hat{\mathcal{B}}_1(\mathbf{y};\, \tau_{\mathrm{mask},k}, \mathbf{u}_k) + \hat{\mathcal{B}}_1(\mathbf{y};\, \tau'_{\mathrm{mask},k}, \mathbf{1}-\mathbf{u}_k)\Bigr], \qquad
\mathrm{Var}\!\bigl(\tilde{\mathcal{B}}\bigr) = (1 + \rho)\,\mathrm{Var}\!\bigl(\hat{\mathcal{B}}_{N_{\mathrm{mc}}}^{\mathrm{iid}}\bigr)
\end{aligned} \tag{35-25}
$$

Here, $\mu(\tau_{\mathrm{mask}})$ and $v(\tau_{\mathrm{mask}})$ denote conditional mean and variance, $\hat{\mathcal{B}}_1$ represents a single-sample ELBO estimate, $\tilde{\mathcal{B}}_{\pi_\theta}$ is the antithetic mean, and $\rho$ is the pair correlation coefficient. At a fixed budget of `8` forward passes, VRPO achieves **`5.94×` variance reduction** and **`6.4×` Jensen debiasing**:

| Sampling Strategy (Fixed $N_{\mathrm{mc}} = 8$) | Forward Allocation | Pair Correlation $\rho$ | ELBO Variance | Variance Reduction | DPO Jensen Bias |
|---|---|---:|---:|---:|---:|
| Naive allocation | `1 × 8` | `0.00` | `3.42` | `1.00×` | `0.0230` |
| VRPO optimal allocation | `8 × 1` | `0.00` | `0.95` | **`3.60×`** | `0.0082` |
| **VRPO antithetic pairing** | **4 pairs (8 passes)** | **`-0.48`** | **`0.58`** | **`5.94×`** | **`0.0036`** (**`6.4×`** lower) |

*Table note: `-0.48` is the measured antithetic correlation of the time-axis / single component; after combining with mask-noise variance, the full-estimator equivalent correlation is approximately `-0.39` (matching the measured variance ratio `0.5753 / 0.95 ≈ 0.606 = 1 - 0.394`), closing Eq. `(35-25)` exactly.*

![Figure 35-25: Mechanism of VRPO Jensen convex-bowl inflation and variance shrinkage via complementary antithetic pairing](../figures_en/svg/svg_ch17_vrpo_jensen_antithetic.svg)

*Figure 35-25 shows visually how tightening estimator endpoints collapses the convex-bowl midpoint lift (Jensen bias) linearly with variance.*

![Figure 35-26: Empirical comparison of discrete-diffusion VRPO antithetic variance reduction and block-diffusion streaming TTFA compression](../figures_en/fig74_ch15_vrpo_block_diffusion.png)

*Figure 35-26 (left) confirms the `5.94×` variance cut and `6.4×` debiasing at 8 forward passes; the right panel shows full-sequence diffusion breaching the `200 ms` real-time bar at `3.44 s`, while block diffusion holds `17.2 ms` (`26.45×` faster at `10.24 s`, `130×` faster at `30 s`).*

> **VRPO Failure Boundary**: Antithetic pairing reduces variance only when measured $\rho < 0$. If the target is even-symmetric around the interval midpoint (such as $(\tau_{\mathrm{mask}} - 0.5)^2$, which forces $\rho = +1$), variance doubles instead—always verify the empirical sign of $\rho$ before enabling antithetic pairing.

---

<a name="sec-35-5"></a>

## 35.5 Chapter-Wide Failure-Boundary Selection Matrix, Local Hands-On Verification, and Selected Exercises

| Acoustic Generation Route | Best-Fit Scenario | One-Sentence Falsifiable Failure Boundary | Engineering Mitigation |
|---|---|---|---|
| **Discrete AR / Hybrid Streaming** | Low-TTFA dialogue, high-concurrency `vLLM` serving, expressive pacing | `75 Hz` triggers low-entropy loops; punctuation chunking adds `300–500 ms` dead wait | Use `12.5–25 Hz` + `RAS` with cursor tracking + bidirectional interleaved startup |
| **OT-CFM + Sway + Dual-CFG + Distillation** | Expressive zero-shot cloning, independent timbre and clarity tuning | $s \notin [-1, 1.7519]$ reverses time; $w_{\mathrm{cfg}} > 3.5$ clips; undistilled 2-step collapses | Use Heun/RK2, lock $s \in [-1,0]$ and $w_{\mathrm{cfg}} \in [2,3]$, add `2–4 NFE` distillation |
| **Time-Domain Vocoder vs. Frequency iSTFT** | Reconstructing acoustic features into `24–48 kHz` continuous waveforms | Transposed conv with $S \nmid K$ injects $f_s / S$ checkerboard hum; heavy OLA doubles compute | Enforce $S \mid K$ or switch to `Vocos / iSTFT`; use causal ring buffers for streaming |
| **Continuous-Latent Audio LM** | Ultra-long podcasts, pure-CPU real-time edge, native `48 kHz` synthesis | Without $\sigma$-VAE, $\lambda_{\mathrm{cl}} > 1$ blows up; excess noise breaks solo bitrate floor | Set $\sigma_{\mathrm{inj}}$ inside solo/dual corridor; swap in 1-step LSD for CPU edge |
| **Absorbing and Block Discrete Diffusion** | Seamless in-place word editing, bidirectional generation, low-latency blocks | Full-seq disables KV and stalls TTFA; $S \le 2$ tears seams; naive DPO carries Jensen bias | Switch to `BD3-LM` ($B_{\mathrm{blk}} = 8\text{–}16$); align with `VRPO` and verify $\rho < 0$ |

### Zero-GPU Local Hands-On Verification

```bash
# 1. Run G39: verify u_0(0)=0.0, 1-step check on x'=2*tau, equal-NFE 4/8/16 Euler vs Heun, Sway domain, and Dual-CFG
.venv/bin/python codes/kernels/g39_otcfm_bimodal_euler_heun.py

# 2. Run Toy 05: verify and render w=1 muffled / w=3 sweet-spot / w=8 clipping audition WAVs
.venv/bin/python codes/toys/toy05_cfg_overshoot.py --verify && .venv/bin/python scripts/omni_lab.py toy 05
```

### Selected Chapter Exercises (`E35-01`–`E35-12`, Step-by-Step Solutions in Vol.7 Standalone Workbook)

> The 12 exercises below provide self-contained prompts with fresh numerical parameters; complete step-by-step derivations, Python verification scripts, and non-circular test assertions live in the Chapter 35 module of ***Vol.7: Standalone Solutions and Code Experiments***.

<a id="q-e35-01"></a>

1. **`E35-01` (Zero-Shot Continuation Frame Rate and Global Prefix Ledger)**: Suppose reference text has `12` words, target text has `28` words, reference audio lasts `6 s`, and target audio lasts `5 s`. Compute total sequence length for `50 Hz` concatenation, `12.5 Hz` concatenation, and a `24`-step global speaker prefix, plus each option's quadratic-attention savings relative to `50 Hz`.

<a id="q-e35-02"></a>

2. **`E35-02` (Step Entropy and `RAS` Joint Check)**: Let $V = 32$. (1) If the top token holds `92%` probability and the remaining 31 share `8%` uniformly, compute $H_t$ and $\tilde{H}_t$. (2) Given $z_1 = 6.2,\ z_2 = 4.4$, with token `1` appearing `3` times in the window, $\lambda_{\mathrm{rep}} = 1.5$, and $T_{\mathrm{temp}} = 0.8$, compute the post-penalty probability ratio $\tilde{p}_{t,2} / \tilde{p}_{t,1}$.

<a id="q-e35-03"></a>

3. **`E35-03` (Bidirectional Interleaved Startup vs. Punctuation-Chunked `TTFA`)**: A `20 Hz` TTS engine spends `12 ms` per LM frame, uses `3` first-chunk frames plus `1` lookahead frame, `35 ms` decoding, and `10 ms` crossfade, driven by an LLM at `30 tok/s`. Compare `TTFA` and steady-state $\mathrm{RTF}_{\mathrm{steady}}$ between `3`-token bidirectional streaming and `12`-token punctuation chunking.

<a id="q-e35-04"></a>

4. **`E35-04` (1D Bimodal `±6` Closed-Form Velocity Verification)**: In Eq. `(35-7)`, set $\mu = 6.0,\ \sigma_0 = 1.0,\ \sigma_1 = 0$. (1) Prove that $u_\tau(0) = 0$ for every $\tau \in [0, 1)$. (2) Compute $m_{\mathrm{post}}$ and $u_{0.4}(0.5)$ at $(\tau = 0.4,\ x = 0.5)$ and explain why early integration nodes should be clustered tightly.

<a id="q-e35-05"></a>

5. **`E35-05` (Equal-NFE Euler vs. Heun on a Cubic Trajectory)**: Consider $x'(\tau) = 3\tau^2$ with $x(0) = 0$ (exact endpoint `1.0`). Compute by hand the endpoint prediction and absolute error for `2` uniform Euler steps versus `1` Heun step (both `2 NFE`), and connect the gap to `G39`.

<a id="q-e35-06"></a>

6. **`E35-06` (Sway Grid Spacing and Out-of-Bounds Reversal Diagnosis)**: For $N = 4$, evaluate Eq. `(35-9)` at $u \in \{0, 0.25, 0.5, 0.75, 1\}$ for $s = 0$, $s = -0.8$, and $s = 2.0$, compute every step size, and pinpoint the interval where $s = 2.0$ illegally reverses time.

<a id="q-e35-07"></a>

7. **`E35-07` (Dual-CFG Telescoping Cancellation Check)**: Given $\mathbf{v}_\theta(\varnothing,\varnothing) = [-0.5, 0.5]$, $\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}},\varnothing) = [1.5, 1.5]$, and $\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}},\mathbf{c}_{\mathrm{spk}}) = [2.5, 4.0]$, compute the guided velocity at $(w_{\mathrm{txt}}, w_{\mathrm{spk}}) = (2.0, 1.5)$ and prove that mistakenly subtracting the unconditional velocity in the second term double-counts text guidance.

<a id="q-e35-08"></a>

8. **`E35-08` (Checkerboard Divisibility Rule and iSTFT Tail Buffer)**: (1) For $S = 3$, compute overlap multiplicity $m[n]$ over `n = 6..11` for $K = 7$ versus $K = 6$, along with the artifact fundamental frequency at `24 kHz`. (2) Compute the streaming iSTFT tail buffer size in samples and milliseconds for $N_{\mathrm{fft}} = 2{,}048$ and $H = 512$.

<a id="q-e35-09"></a>

9. **`E35-09` (Few-Step Distillation Trade-Offs and `FlowTTS-GRPO` Singular Limits)**: (1) Contrast `IntMeanFlow` and `Kyutai LSD` on JVP memory overhead and teacher dependence. (2) Under $\sigma_{\tau_{\mathrm{rev}}} = a\sqrt{\tau_{\mathrm{rev}}/(1-\tau_{\mathrm{rev}})}$ in Eq. `(35-13)`, evaluate the drift limit as $\tau_{\mathrm{rev}} \to 0^+$ and explain why the terminal step must still be truncated.

<a id="q-e35-10"></a>

10. **`E35-10` ($\sigma$-VAE Stability Lower Bound and Dual-Corridor Sizing)**: Let $f_r = 10\ \mathrm{Hz},\ D = 48,\ \sigma_z^2 = 0.64,\ a = 0.95,\ \eta = 0.14$. Compute $\sigma_{\min}$ and the Shannon upper bounds $\sigma_{\max}$ for $R_{\min} = 1{,}200\ \mathrm{bps}$ and `600 bps`, then determine whether each operating corridor stays open.

<a id="q-e35-11"></a>

11. **`E35-11` (Cosine Hazard Weighting and `BD3-LM` Compression Ratio)**: (1) Derive the hazard weight $w(\tau_{\mathrm{mask}})$ for $\bar{\alpha}_{\tau_{\mathrm{mask}}} = \cos(\frac{\pi}{2}\tau_{\mathrm{mask}})$ and compute its ratio between $\tau_{\mathrm{mask}} = 0.20$ and `0.80`. (2) For $L_p = 48$ and $L = 192$, compare total attention pairs and first-block compression ratio between $S_{\mathrm{full}} = 24$ and block diffusion ($B_{\mathrm{blk}} = 12,\ S_{\mathrm{blk}} = 4$).

<a id="q-e35-12"></a>

12. **`E35-12` (`VRPO` Jensen Upper Bound and Even-Symmetric Failure)**: (1) At $\Delta = 0.5$ and $\beta_{\mathrm{DPO}} = 0.5$, compare the Eq. `(35-24)` Jensen upper bound for standard deviation `2.0` against a `4×` variance reduction. (2) Construct a target even-symmetric around $\tau_{\mathrm{mask}} = 0.5$ and prove that mirrored pairing induces $\rho = +1$ and doubles variance.

> **Cross-Chapter Handoff**: This closes the book's unified mathematical SSOT for modern acoustic generation—covering AR TTS, OT-CFM, few-step distillation, vocoders, continuous-latent audio LMs, and block discrete diffusion. To revisit the six decoupled Thinker-to-Talker interfaces and causal ring overlap-add, return to [Chapter 17](17_pluggable-speech-output-codecs.md); to plug the four-dimensional vocal reward and `FlowTTS-GRPO` into large-scale online RL pipelines, proceed to [Chapters 25–26](26_audio-online-rl-domains.md#sec-26-5); and for live model snapshots and four-layer license matrices across all acoustic generators, consult [`ecosystem.html`](../site_en/ecosystem.html#tab-sota) and [`HB-06`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3).

## Further Reading and Primary References

1. **Autoregressive, Hybrid Streaming, and Pre-TTS Text Hygiene**: VALL-E & VALL-E 2 (`arXiv:2301.02111`, `arXiv:2406.05370`); CosyVoice 1–3 (`arXiv:2407.05407`, `arXiv:2412.10117`, `arXiv:2505.17589`); Qwen2.5-Omni & Qwen3-TTS (`arXiv:2503.20215`, `arXiv:2601.15621`); Spark-TTS (`arXiv:2503.01710`); FireRedTTS-2 (`arXiv:2509.02020`); AFTER (`arXiv:2612.21839`); Ready to Speak (`arXiv:2609.01246`); PolyNorm (`arXiv:2511.03080`); CPPF (`arXiv:2309.07413`); g2pW (`arXiv:2203.10430`).
2. **OT-CFM, Few-Step Distillation, Vocoders, and Flow-Matching RL**: OT-CFM (`arXiv:2210.02747`); CFG (`arXiv:2207.12598`); F5-TTS (`arXiv:2410.06885`); MegaTTS 3 (`arXiv:2502.18924`); ZipVoice (`arXiv:2506.13053`); MaskGCT (`arXiv:2409.00750`); HiFi-GAN (`arXiv:2010.05646`); BigVGAN (`arXiv:2206.04658`); Vocos (`arXiv:2306.00814`); MeanFlow & IntMeanFlow (`arXiv:2505.13447`, `arXiv:2510.07979`); DiffRO (`arXiv:2507.05911`); Flow-GRPO (`arXiv:2505.05470`); DiffusionNFT (`arXiv:2509.16117`); FlowTTS-GRPO (`arXiv:2606.23190`); WaveRL (`arXiv:2612.18324`).
3. **Disentanglement, Speech Editing, and Pronunciation QA**: NaturalSpeech 3 (`arXiv:2403.03100`); Vevo & Vevo2 (`arXiv:2502.07243`, `arXiv:2508.16332`); kNN-VC (`arXiv:2305.18975`); VoiceCraft (`arXiv:2403.16973`); Step-Audio-EditX (`arXiv:2511.03601`); GOP-SF (`arXiv:2507.16838`); TTSDS2 (`arXiv:2506.19441`).
4. **Continuous-Latent and Discrete-Diffusion Audio LMs**: MELLE (`arXiv:2407.08551`); LSD (`arXiv:2505.18825`); VibeVoice (`arXiv:2508.19205`); CALM / Pocket-TTS (`arXiv:2509.06926`); MingTok-Audio (`arXiv:2511.05516`); VoxCPM2 (`arXiv:2606.06928`); MDLM (`arXiv:2406.07524`); LLaDA (`arXiv:2502.09992`); ReMDM (`arXiv:2503.00307`); BD3-LM (`arXiv:2503.09573`); LLaDA 1.5 / VRPO (`arXiv:2505.19223`); DIFFA-2 (`arXiv:2601.23161`); LLaDA-TTS (`arXiv:2603.26364`); Omni-Diffusion (`arXiv:2603.06577`); OmniVoice (`arXiv:2604.00688`); Chatterbox-Flash (`arXiv:2605.30748`).
