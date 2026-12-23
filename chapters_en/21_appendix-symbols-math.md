# Appendix A: Global Notation, Tensor Axis Bridge, Glossary & Traps

🌐 [简体中文](../chapters/21_appendix-symbols-math.md) ｜ **English**

> **Companion Handbooks & Browser Labs**: Bridge Layer-1 NumPy kernels to Layer-2 upstream code in [HB-00](../codes/chapters/ch00/research_en/README.md), verify `(B,Q,T)` versus `(B,T,Q)` layouts and Split-RVQ/FSQ conventions in [HB-01](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md), and browse the 338-exercise and 36-kernel master map in [HB-05](../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md); interactively test Mel/RVQ, Delay Pattern/TMRoPE, and binary `GiB` KV or quantization traps in [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en), [Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en), and [Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en).

When reading a monograph that spans digital signal processing, neural network architectures, neural audio codecs, optimal-transport flow matching, reinforcement learning alignment, and spatial acoustics, the hardest barrier is rarely any single theorem. More often, momentum breaks because the same letter changes meaning from one paper to the next.

For example, $t$ denotes continuous noise time in diffusion papers, acoustic frame index in speech recognition, and physical seconds in signal processing. Likewise, $Q$ stands for the query matrix in attention, the number of quantizer codebooks in RVQ, and the absorbing-state Markov transition matrix in discrete diffusion.

This appendix serves as the **authoritative global notation reference** and cross-repository engineering handbook across all 26 core documents (including Chapter 11 on data engineering and split Chapters 12–13 on preference SFT and audio RL). §21.1 establishes nine conflict-free global notation rules (`N1`–`N9`) and complete domain-stratified symbol tables; §21.2 bridges tensor axis layouts and mathematical conventions across open-source codebases; §21.3 provides a unified English technical glossary spanning Documents 0–23; §21.4 distills four printable formula quick-reference cards; and §21.5 verifies 15 recurring numerical and convention traps (`E21-01`–`E21-15`) in pure NumPy without a GPU.

> **Zero-GPU Verification Entry & Usage Guide**: All 15 numerical and engineering-convention traps in this appendix are deterministically implemented by the pure-NumPy kernel [`numerical_traps.py`](../codes/chapters/appendix_a/core/numerical_traps.py) and verified under 40 ms by the standalone check script [`verify_appendix_a.py`](../codes/chapters/appendix_a/verify_appendix_a.py). Before integrating a new codec, porting a flow-matching inference loop, or comparing external benchmarks, consult §21.2 and §21.5 to verify axis orders, flow-time directions, and normalization rules.

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures | Experiments / Exercises |
|---|---|---|---|
| Nine Conflict-Free Notation Laws (`N1`–`N9`) & Symbol Ledger ([§21.1](#sec-21-1)) | — (Global symbol ledger) | — | [`E21-01`](#e21-01)–[`E21-03`](#e21-03) |
| Cross-Repo Tensor Axis Order, Flow Direction & FOA Bridge ([§21.2](#sec-21-2)) | Eq. (21-1)–Eq. (21-6) | Fig. 140 | [`E21-04`](#e21-04)–[`E21-10`](#e21-10) |
| Core Glossary & 151-Term `docs/glossary.md` Master Index ([§21.3](#sec-21-3)) | — | — | `docs/glossary.md` |
| Four Formula Cheat Cards & 15 Numerical Trap Verifiers ([§21.4](#sec-21-4), [§21.5](#sec-21-5)) | Eq. (21-7)–Eq. (21-18) | Fig. 83 | [`E21-11`](#e21-11)–[`E21-15`](#e21-15) |

---

<a name="sec-21-1"></a>

## 21.1 Authoritative Global Notation Standard (N1–N9) and Conflict Disambiguation

This section collects the unified notation conventions obeyed across every chapter of the book. Whenever a symbol is shared across chapters, the definition below is authoritative. If an individual subsection temporarily adopts notation from a foundational paper, it provides an explicit mapping back to this table upon first appearance.

<a name="sec-21-1-1"></a>

### 21.1.1 Nine Global Notation Disambiguation Rules (N1–N9)

To eliminate cross-disciplinary symbol collisions at the root, this monograph enforces nine global naming rules (`N1`–`N9`). Rules `N1`–`N8` govern mathematical typesetting and physical dimensions in prose and equations, while Rule `N9` bridges equation subscript orders to the actual in-memory tensor layouts of upstream open-source repositories.

| Rule ID | Domain Scope | Unified Book Notation & Units | Explicit Exclusions & Anti-Collision Guards |
|---|---|---|---|
| **N1** | Separation of Discrete Time & Six Index Types | Physical continuous time $t_{\mathrm{c}}$ ($\mathrm{s}$); waveform sample index $n\in\{0,\dots,N_{\mathrm{sig}}-1\}$ (rate $f_s$); STFT frequency bin & frame $[k,\ell]$ (window $N_{\mathrm{win}}$, FFT $N_{\mathrm{fft}}$, hop $H$); discrete audio token step $t\in\{1,\dots,T\}$ (frame rate $f_r$); codebook layer $q\in\{1,\dots,Q\}$ (token $a_{t,q}$); text token index $i\in\{1,\dots,I\}$ ($w_i$); RNN-T output label index $u\in\{0,\dots,U\}$ | Never use $t$ for continuous flow or diffusion time; never overload $N_w$ for both window length and text word count; index network/conv layers as $l\in\{1,\dots,L_{\mathrm{lyr}}\}$ (or $\ell_{\mathrm{lyr}}$), never conflating with STFT frame index $\ell$ |
| **N2** | Continuous Flow Time vs. Streaming Delay Offset | Continuous flow-matching time is $\tau\in[0,1]$, defaulting to the OT-CFM noise-to-data direction ($\tau=0$ Gaussian prior $\mathbf{x}_0$, $\tau=1$ target data $\mathbf{x}_1$); absorbing discrete-diffusion forward masking time uses $\tau_{\mathrm{mask}}=1-\tau\in[0,1]$ ($0$ clean $\to 1$ fully masked); MeanFlow and Shortcut endpoints use $\tau_{\mathrm{src}},\tau_{\mathrm{dst}}$; multi-stream delay offsets use $\Delta\in\mathbb{Z}_{\ge 0}$ (codebook $q$ delay $\Delta_q$, physical latency $\Delta/f_r$) | Never confuse $\tau$ with discrete token step $t$ or sample index $n$; when citing reverse-time DDPM ($t:T\to 0$) papers, state the exact direction conversion beside the equation |
| **N3** | Tensors, Vectors, Masks & Vocabularies | Column vectors use bold lowercase $\mathbf{h}_t,\mathbf{z}_t,\mathbf{e}_{q,k}$; matrices use bold uppercase $\mathbf{W},\mathbf{Q},\mathbf{K},\mathbf{V}$; Mel spectrogram matrix is $\mathbf{M}_{\mathrm{mel}}$; binary mask is $\mathbf{m}_{\mathrm{bin}}\in\{0,1\}^T$; codebook embeddings are $\mathbf{e}_{q,k}$ or $\mathbf{e}_k^{(q)}$; text and audio vocabulary sizes are $V_{\mathrm{txt}},V_{\mathrm{aud}}$ (codebook $q$ size $V_q$) | Reserve overhead arrows $\vec{u},\vec{I}_a$ strictly for 3D Euclidean spatial acoustics in Chapter 18 and Appendix C §23.4; distinguish scalar codebook depth $Q$, query matrix $\mathbf{Q}$, and discrete diffusion generator $\mathbf{Q}_{\mathrm{abs}}$ |
| **N4** | Dual-Stream Interaction & Dual-System Superscripts | Full-duplex user and system streams use parenthesized superscripts $^{(\mathrm{usr})},^{(\mathrm{sys})}$; Thinker–Talker decoupled hidden states use upright superscripts $\mathbf{h}^{\mathrm{think}},\mathbf{h}^{\mathrm{talk}}$ | Never use subscripts $u,s$ for user and system, avoiding collision with RNN-T label index $u$ and sampling-rate subscript $s$ |
| **N5** | Guidance Weights, Temperatures & RL Variables | Classifier-free guidance weight is $w_{\mathrm{cfg}}\ge 1$ ($w_{\mathrm{cfg}}=1$ means unguided); Softmax temperature is $T_{\mathrm{temp}}$, DiffRO Gumbel-Softmax temperature is $T_g$, multi-domain mixing temperature is $T_{\mathrm{mix}}$; policy, reference, and behavior policies are $\pi_\theta,\pi_{\mathrm{ref}},\pi_{\mathrm{old}}$; group relative advantage is $\hat{A}_j$; every $\beta$ carries an explicit subscript: $\beta_{\mathrm{cmt}},\beta_{\mathrm{KL}},\beta_{\mathrm{DPO}},\beta_\tau$ | Never write bare $T$ for temperature (collides with audio sequence length $T$); never write bare $w$ for CFG weight (collides with text token $w_i$ and window $w_{\mathrm{win}}[n]$) |
| **N6** | Fundamental Frequency, Spatial Channels & Discriminator | Pitch fundamental frequency is always $f_0$ ($\mathrm{Hz}$); First-Order Ambisonics pressure channel is $W_{\mathrm{FOA}}$; adversarial discriminator is $\mathcal{D}_\phi$; WER edit counts (substitutions, deletions, insertions) are $N_S,N_D,N_I$ (shorthand contexts note non-negative integer counts) | Separate pitch $f_0$ from sampling rate $f_s$ and token rate $f_r$; separate pressure channel $W_{\mathrm{FOA}}$ from weight matrix $\mathbf{W}$; separate discriminator $\mathcal{D}_\phi$ from deletion count $N_D$ |
| **N7** | Decimal Bitrate, Binary Memory & Hop-Normalized RTF | Audio bitrates and network bandwidth use decimal `bps / kbps` ($1\ \mathrm{kbps}=1000\ \mathrm{bps}$); GPU VRAM, RAM, and checkpoint sizes use binary `KiB / MiB / GiB` ($1\ \mathrm{GiB}=2^{30}\ \mathrm{B}$); Real-Time Factor $\mathrm{RTF}=T_{\mathrm{comp}}/D_{\mathrm{hop}}$ normalizes strictly by **new hop duration** $D_{\mathrm{hop}}$, with $\mathrm{RTFx}=1/\mathrm{RTF}$ | Never equate `GiB` with decimal `GB` (`7.37%` error); never divide streaming compute time by overlapping window length $D_{\mathrm{win}}$; separate quantization widths $b_w,b_{\mathrm{kv}}$ from PCM bit depth $B_{\mathrm{bit}}$ |
| **N8** | Mathematical Operators & TeX Typesetting Hygiene | Imaginary unit is upright `\mathrm{j}`; real transpose is `^\top`, Hermitian transpose is `^H`; expectation is `\mathbb{E}[\cdot]`; Hadamard product is `\odot`; stop-gradient is `\operatorname{sg}[\cdot]`; use only `$` and `$$` delimiters; equation tags `\tag{c-k}` increase strictly monotonically within each chapter | Zero non-ASCII punctuation inside math; upright subscripts always use `\mathrm{...}`; ban deprecated `\rm` and unescaped underscores inside math |
| **N9** | Cross-Repository Tensor Axis Bridge | Pure-NumPy kernels default to time-first layouts: waveform `(B, C, N_sig)`, STFT `(C, F, L_stft)`, Log-Mel `(B, B_mel, L_stft)`, discrete audio tokens `(B, T, Q)`, hidden states `(B, T, d_model)`; §21.2 supplies exact axis swaps and formula conversions for external repositories | Never substitute `reshape` for `swapaxes / transpose` between `(B, Q, T)` and `(B, T, Q)`; never confuse `np.repeat` with `np.tile` when expanding GQA KV heads |

<a name="sec-21-1-2"></a>

### 21.1.2 Cross-Disciplinary High-Collision Symbol Reference Table

The table below catalogs the 16 Latin and Greek symbol families that collide most frequently across speech, audio, and machine learning papers. Keep this lookup table handy when translating equations from external publications or auditing third-party code.

| Colliding Symbol | Conflicting Meanings in Literature | Unified Book Disambiguation | Primary Chapters |
|---|---|---|---|
| $t,\ \tau$ | Diffusion time vs. discrete token step vs. physical seconds vs. inter-mic delay | $t$: discrete token step; $\tau,\tau_{\mathrm{mask}}\in[0,1]$: flow / masking time; $t_{\mathrm{c}}$: continuous seconds; $\tau_{ij}$: pairwise TDOA | All; Ch 17–18 |
| $T$ | Audio frame length vs. Softmax temperature vs. reverberation time vs. text set | $T$: audio token length; $T_{\mathrm{temp}}$: sampling temp; $T_g$: Gumbel temp; $T_{\mathrm{mix}}$: mixing temp; $T_{60}$: reverb time | Ch 0, 6, 9, 10, 15 |
| $w,\ W,\ \mathbf{W}$ | Text token vs. STFT window vs. CFG scale vs. weight matrix vs. FOA pressure | $w_i$: text token; $w_{\mathrm{win}}[n]$: window; $w_{\mathrm{cfg}}$: guidance weight; $\mathbf{W}$: weight matrix; $W_{\mathrm{FOA}}$: Ambisonics pressure | Ch 0, 2, 5, 8, 15 |
| $Q,\ \mathbf{Q}$ | RVQ codebook count vs. attention query matrix vs. Markov generator | $Q$: codebook layers; $\mathbf{Q}$: query matrix; $\mathbf{Q}_{\mathrm{abs}}$: discrete diffusion generator; $\mathbf{Q}_{\mathrm{ctmc}}$: turn generator | Ch 0, 3, 6, 11, 16, App C |
| $B,\ b$ | Batch size vs. PCM bit depth vs. Mel bands vs. quantization bit width | $B$: batch size; $B_{\mathrm{bit}}$: PCM bit depth; $B_{\mathrm{mel}}$: Mel bands; $b_w,b_{\mathrm{kv}}$: weight & KV bit widths | Ch 0, 2, 13 |
| $L,\ \mathcal{L}$ | Transformer layers vs. loss function vs. latency vs. STFT frames vs. FSQ levels | $L_{\mathrm{lyr}}$: layers; $\mathcal{L}$: loss; $L_{\mathrm{V2V}}$: end-to-end latency; $L_{\mathrm{stft}}$: STFT frames; $L_j$: FSQ levels in dim $j$ | Ch 0, 3, 10, 12, 13 |
| $\beta$ | VQ commitment weight vs. RL KL penalty vs. DPO inverse temp vs. noise schedule | $\beta_{\mathrm{cmt}}$ (VQ), $\beta_{\mathrm{KL}}$ (KL reg), $\beta_{\mathrm{DPO}}$ (DPO), $\beta_\tau$ (diffusion noise rate); never bare | Ch 3, 10, 16, App C |
| $D,\ \mathcal{D}$ | Hidden dim vs. GAN discriminator vs. divergence vs. WER deletions | $d_{\mathrm{model}}$: model dim; $\mathcal{D}_\phi$: discriminator; $D_{\mathrm{KL}}$: KL divergence; $N_D$: WER deletions; $D_{\mathrm{hop}}$: hop duration | Ch 0, 3, 4, 10, 13, 14 |
| $M,\ \mathbf{M}$ | Mel spectrogram vs. mask matrix vs. microphone count vs. speaker count | $\mathbf{M}_{\mathrm{mel}}$: Mel spec; $\mathbf{m}_{\mathrm{bin}}$: binary mask; $M_{\mathrm{mic}}$: mic count; $M_{\mathrm{spk}}$: speaker count | Ch 0, 2, 4, 8, 15 |
| $f$ | Continuous frequency vs. sampling rate vs. token rate vs. vocal pitch | $f$: frequency ($\mathrm{Hz}$); $f_s$: sampling rate; $f_{\mathrm{stft}}$: STFT rate; $f_r$: token frame rate; $f_0$: pitch | Ch 0, 1, 2, 3, 5, 19 |
| $r,\ \rho,\ s$ | Reward vs. residual vector vs. importance & ref ratios vs. replay & utilization | $r(x,y)$: reward; $\mathbf{r}_{t,q}$: RVQ residual; $\rho_{j,t}$: token ratio; $\rho_{\mathrm{ref}}$: $k_3$ ref ratio; $s_j$: GSPO ratio; $\rho_{\mathrm{txt}}$: text replay; $\rho_{\mathrm{util}}$: utilization | Ch 3, 11, 13, 14, App C |
| $\alpha$ | Cosine signal amplitude vs. survival prob vs. CTC forward var vs. sampling exponent | $\alpha_\tau,\bar{\alpha}_{\tau_{\mathrm{mask}}}$: schedule/survival; $\alpha_t(s)$: CTC forward prob; $\alpha_{\mathrm{cfg}}=w_{\mathrm{cfg}}-1$: offset CFG; $\alpha_{\mathrm{mix}}=1/T_{\mathrm{mix}}$ | Ch 4, 5, 8, 11, 13, 17, App C |
| $H,\ \mathbf{H}$ | STFT hop size vs. Shannon entropy vs. Hessian matrix vs. frame height | $H$: STFT hop samples; $H(p)$: Shannon entropy; $\mathbf{H}_l$: layer-$l$ Hessian; $H_{\mathrm{img}}$: video height | Ch 0, 2, 6, 13, App C |
| $V,\ \mathcal{V}$ | Codebook/vocab size vs. attention value matrix vs. particle velocity | $V_{\mathrm{txt}},V_q$: vocab/codebook size; $\mathbf{V}$: value matrix; $\vec{V}$: acoustic particle velocity vector | Ch 0, 3, 6, 15, App C |
| $K,\ \mathbf{K}$ | Kernel width vs. negative count vs. iteration steps vs. attention key matrix | $k_l$: layer-$l$ conv kernel; $K$: batch/negatives or sampling steps; $\mathbf{K}$: attention key matrix | Ch 0, 2, 6, 7, 16, App C |
| $u,\ \vec{u}$ | RNN-T output step vs. conditional velocity field vs. unit DOA vector | $u$: RNN-T label step; $\mathbf{u}_\tau$: OT-CFM conditional velocity; $\vec{u}$: 3D unit source direction vector | Ch 4, 5, 8, 15, App C |

<a name="sec-21-1-3"></a>

### 21.1.3 Six-Domain Stratified Symbol Reference Handbook

To make chapter-by-chapter lookup effortless, the core notation of the book is organized below into six compact domain tables listing exact symbols, mathematical definitions, typical units with real-world anchors, and home chapters.

#### 1. Signal Front-End, Time–Frequency Transforms & SSL Representations (Chapters 0–2)

| Symbol | Meaning & Mathematical Definition | Unit & Real-World Anchor | Home Chapter |
|---|---|---|---|
| $x[n]$ | Discrete time-domain audio waveform sequence, $x[n]=x_{\mathrm{c}}(n/f_s)$ | Dimensionless, $[-1, 1]$ (normalized PCM amplitude) | Ch 0 §0.1 |
| $f_s,\ f_{\mathrm{Nyq}}$ | Sampling rate and Nyquist frequency, $f_{\mathrm{Nyq}}=f_s/2$ | $16\ \mathrm{kHz}$ (ASR, $f_{\mathrm{Nyq}}=8\ \mathrm{kHz}$); $24\ \mathrm{kHz}$ (Mimi); $48\ \mathrm{kHz}$ (music) | Ch 0 §0.1 |
| $B_{\mathrm{bit}},\ \mathrm{SQNR}_{\mathrm{dB}}$ | Uniform PCM bit depth and full-scale sine quantization SNR | `16 bit` $\approx 98.09\ \mathrm{dB}$; `24 bit` $\approx 146.26\ \mathrm{dB}$ | Ch 0 §0.1 |
| $X[k,\ell]$ | Short-Time Fourier Transform (STFT) complex spectrum at bin $k$, frame $\ell$ | Complex $\mathbb{C}$ (magnitude and phase spectrum) | Ch 0 §0.2, Ch 2 |
| $w_{\mathrm{win}}[n],\ N_{\mathrm{win}},\ H,\ N_{\mathrm{fft}}$ | Analysis window, window length, hop size, and FFT length | Whisper `16 kHz`: $N_{\mathrm{win}}=400$ ($25\ \mathrm{ms}$), $H=160$ ($10\ \mathrm{ms}$), $N_{\mathrm{fft}}=512$ | Ch 0 §0.2, Ch 2 |
| $\mathbf{W}_{\mathrm{mel}},\ \mathbf{M}_{\mathrm{mel}},\ B_{\mathrm{mel}}$ | Triangular Mel filterbank matrix, Log-Mel spectrogram, and Mel band count | $\mathbb{R}^{B_{\mathrm{mel}}\times (N_{\mathrm{fft}}/2+1)}$; classic ASR $B_{\mathrm{mel}}=80$, Whisper v3 uses $128$ | Ch 0 §0.2, Ch 2 |
| $k_l,\ s_l,\ d_l,\ S_l,\ R_l$ | Layer-$l$ 1D conv kernel width, stride, dilation, cumulative stride, and receptive field | Positive integer samples (e.g., 3 layers $k=3, d\in\{1,2,4\} \Rightarrow R_3=15$) | Ch 0 §0.2, Ch 2 |
| $f_r,\ S_{\mathrm{stride}}$ | Encoder or codec output token frame rate and total downsampling stride $f_s/f_r$ | Mimi: $f_r=12.5\ \mathrm{Hz}$ ($80\ \mathrm{ms}$/frame, $S_{\mathrm{stride}}=1920$); HuBERT: $50\ \mathrm{Hz}$ | Ch 1–3 |

#### 2. Neural Audio Codecs, Quantization & Vocoders (Chapter 3)

| Symbol | Meaning & Mathematical Definition | Unit & Real-World Anchor | Home Chapter |
|---|---|---|---|
| $\mathbf{z}_t,\ \hat{\mathbf{z}}_t$ | Pre-quantization continuous latent vector and quantized reconstruction | $\mathbb{R}^{d_z}$ (typical $d_z\in\{128, 256, 512\}$) | Ch 3 §3.1–3.2 |
| $\mathbf{e}_{q,k},\ a_{t,q}$ | Layer-$q$, entry-$k$ codebook vector and frame-$t$ discrete token ID | $\mathbb{R}^{d_z}$; $\{1,\dots,V_q\}$ (often $V_q=1024$ or $2048$) | Ch 3 §3.1–3.2 |
| $\mathbf{r}_{t,q}$ | RVQ residual after stage $q$, $\mathbf{r}_{t,q}=\mathbf{r}_{t,q-1}-\mathbf{e}_{q,a_{t,q}}$ | $\mathbb{R}^{d_z}$, nonincreasing expected energy under optimal centroids, Eq. `(21-10)` | Ch 3 §3.1–3.2 |
| $\beta_{\mathrm{cmt}},\ \operatorname{sg}[\cdot]$ | VQ commitment loss weight and straight-through stop-gradient operator | Typically $\beta_{\mathrm{cmt}}=0.25$ (range $[0.1, 1.0]$) | Ch 3 §3.1–3.2 |
| $L_j,\ V_{\mathrm{FSQ}}$ | FSQ quantization levels in dimension $j$ and implicit vocabulary $\prod_{j=1}^{d_{\mathrm{fsq}}} L_j$ | Example: `[8, 5, 5, 5]` $\Rightarrow V_{\mathrm{FSQ}}=1000$ | Ch 3 §3.1–3.2 |
| $R_{\mathrm{aud}}$ | Discrete audio token bitrate, $R_{\mathrm{aud}}=f_r\sum_{q=1}^Q \log_2 V_q$ | Mimi 8 books $\times 11\ \mathrm{bit}\times 12.5\ \mathrm{Hz} = 1.1\ \mathrm{kbps}$ (decimal) | Ch 0 §0.1, Ch 3 |
| $\mathcal{D}_\phi,\ \mathrm{Snake}_\alpha(x)$ | Multi-scale/multi-period GAN discriminator and periodic activation $x+\alpha^{-1}\sin^2(\alpha x)$ | Scalar score / periodic waveform activation (BigVGAN, DAC) | Ch 3, Ch 14 |

#### 3. Omni Backbones, Attention, Positional Embeddings & Speech Alignment (Chapters 6–6)

| Symbol | Meaning & Mathematical Definition | Unit & Real-World Anchor | Home Chapter |
|---|---|---|---|
| $\mathbf{Q},\mathbf{K},\mathbf{V},\ d_k$ | Attention query, key, and value matrices and per-head dimension $d_{\mathrm{model}}/n_h$ | $\mathbb{R}^{T\times d_k}$ (7B backbones commonly use $d_k=128$) | Ch 0 §0.2, Ch 6 |
| $n_h,\ n_{\mathrm{kv}},\ g_{\mathrm{gqa}}$ | Query head count, KV head count, and GQA sharing ratio $n_h/n_{\mathrm{kv}}$ | Example: Qwen 7B $n_h=28,\ n_{\mathrm{kv}}=4,\ g_{\mathrm{gqa}}=7$ | Ch 0 §0.2, Ch 6, 13 |
| $\mathbf{R}(\theta_j m),\ \theta_{\mathrm{base}}$ | RoPE 2D rotation matrix and rotary base frequency | $\mathrm{SO}(2)$ matrix; short context $10^4$, long audio context $10^6$ | Ch 0 §0.2, Ch 6, 13 |
| $(t_{\mathrm{clk}}, h_{\mathrm{pos}}, w_{\mathrm{pos}})$ | 3D TMRoPE shared physical clock coordinate and spatial coordinates | Non-negative integer triple (Qwen2.5-Omni: $40\ \mathrm{ms}$/tick) | Ch 6 §6.3 |
| $\Delta_q,\ \Delta_{\mathrm{ac}}$ | Codebook-$q$ delay offset steps in multi-stream delay patterns | Moshi delays acoustic streams by $\Delta_{\mathrm{ac}}=1$ frame ($80\ \mathrm{ms}$) | Ch 6 §6.1, Ch 9 |
| $\mathbf{h}^{\mathrm{think}},\ \mathbf{h}^{\mathrm{talk}}$ | Thinker semantic-reasoning hidden state and Talker acoustic-generation state | $\mathbb{R}^{d_{\mathrm{model}}}$ (decoupled semantic conditioning) | Ch 6, Ch 10, Ch 14 |
| $\mathcal{B}(\boldsymbol{\pi}),\ \varnothing$ | CTC many-to-one path collapsing map and blank symbol | Symbol sequence (merge adjacent repeats first, then strip $\varnothing$) | Ch 4 §4.1 |
| $\alpha_t(s),\ \beta_t(s)$ | CTC forward and backward dynamic-programming probability variables | $[0, 1]$ or log domain (`logsumexp` to prevent underflow) | Ch 4 §4.1 |
| $\mathrm{AL},\ \mathrm{LAAL}$ | Simultaneous translation Average Lagging and Length-Adaptive Average Lagging | Words or $\mathrm{ms}$ (live interpretation typically $1.5\text{–}3.0\ \mathrm{s}$) | Ch 4 §4.3 |

#### 4. Flow Matching, Contrastive Learning & Discrete Diffusion (Chapters 5, 7, 8, 16)

| Symbol | Meaning & Mathematical Definition | Unit & Real-World Anchor | Home Chapter |
|---|---|---|---|
| $\tau,\ \tau_{\mathrm{mask}}\in[0,1]$ | Continuous flow time ($\tau=0$ noise $\to \tau=1$ data); absorbing discrete-diffusion forward masking time $\tau_{\mathrm{mask}}=1-\tau$ ($0$ clean $\to 1$ masked) | Dimensionless $[0, 1]$ ($4\text{–}32$ Euler / parallel unmasking steps) | Ch 5, 8, 14, 17 |
| $\mathbf{x}_\tau,\ \mathbf{u}_\tau,\ \mathbf{v}_\theta$ | OT-CFM linear interpolation state, conditional velocity, and learned velocity field | $\mathbb{R}^{T\times D}$ (constant velocity $\mathbf{u}_\tau=\mathbf{x}_1-\mathbf{x}_0$) | Ch 5, 8 |
| $w_{\mathrm{cfg}},\ (w_1, w_2)$ | Single-condition CFG weight and Dual-CFG two-modality guidance weights | $w_{\mathrm{cfg}}\ge 1$ (speech/SFX typically $2.0\text{–}4.5$) | Ch 5, 8 |
| $\rho_{\mathrm{len}},\ S_{\mathrm{curv}}$ | ODE trajectory tortuosity ratio and Rectified Flow velocity curvature functional | Straight line $\rho_{\mathrm{len}}=1.0,\ S_{\mathrm{curv}}=0$; higher means curvier | Ch 8 §8.1 |
| $\tau_{\mathrm{src}},\ \tau_{\mathrm{dst}}$ | Source and destination flow times in few-step distillation (MeanFlow / Shortcut) | $0\le \tau_{\mathrm{src}}\le \tau_{\mathrm{dst}}\le 1$ (1–4 steps straight to data) | Ch 14 §14.4 |
| $\mathcal{L}_{\mathrm{InfoNCE}},\ I(A;T)$ | Cross-modal contrastive loss (CLAP) and audio–text mutual information | $\mathrm{nats}$; lower bound capped at $\ln K$ (e.g., $K=64 \Rightarrow \le 4.16$) | Ch 7 §7.1, App C §23.3 |
| $\mathbf{Q}_{\mathrm{abs}},\ \bar{\alpha}_{\tau_{\mathrm{mask}}}$ | Absorbing-state discrete diffusion rate generator and clean-token survival probability | $\mathbf{Q}_{\mathrm{abs}}^2=-\mathbf{Q}_{\mathrm{abs}}$ (anti-idempotent); $\bar{\alpha}_{\tau_{\mathrm{mask}}}\in[0,1]$ | Ch 17 §17.3, App C §23.2 |

#### 5. Full-Duplex Dialogue, Voice Agent Systems & Streaming Serving (Chapters 11, 12, 13)

| Symbol | Meaning & Mathematical Definition | Unit & Real-World Anchor | Home Chapter |
|---|---|---|---|
| $a_{t,q}^{(\mathrm{usr})},\ a_{t,q}^{(\mathrm{sys})}$ | Synchronized user and system audio tokens under a shared full-duplex clock | Discrete token IDs (Moshi runs on a $12.5\ \mathrm{Hz}$ shared clock) | Ch 9 §9.3 |
| $\Delta_{\mathrm{TRP}},\ T_{\mathrm{plan}},\ T_{\mathrm{lead}}$ | Human inter-turn gap, speech-planning latency, and anticipatory lead time | Human mean $\Delta_{\mathrm{TRP}}\approx 200\ \mathrm{ms}$, $T_{\mathrm{plan}}\approx 600\ \mathrm{ms}$ | Ch 9 §9.1 |
| $L_{\mathrm{V2V}},\ \mathrm{TTFA},\ \mathrm{ITL}$ | End-to-end voice-to-voice latency, time-to-first-audio, and inter-chunk latency | Smooth interaction target: $L_{\mathrm{V2V}}<500\ \mathrm{ms}$, $\mathrm{TTFA}<250\ \mathrm{ms}$ | Ch 1, 11, 12, 13 |
| $\rho_{\mathrm{phantom}},\ g_j$ | Unplayed phantom token ratio on barge-in and `TaskLedger` execution generation | $[0, 1]$; $\mathbb{Z}_+$ (generation increments $+1$ on each barge-in) | Ch 10 §10.1, §10.3 |
| $\mathrm{ERLE},\ c_{\mathrm{min}},\ M^*$ | Echo Return Loss Enhancement, unit per-minute cost, and self-host breakeven volume | Production AEC needs $\mathrm{ERLE}>15\text{–}20\ \mathrm{dB}$; $\mathrm{USD/min}$ | Ch 10 §10.3, §10.4 |
| $I,\ I^*,\ B_{\mathrm{HBM}}$ | Arithmetic intensity, hardware roofline ridge point, and peak HBM bandwidth | H100 SXM: $B_{\mathrm{HBM}}=3.35\ \mathrm{TB/s}$, FP16 $I^*\approx 295\ \mathrm{FLOP/B}$ | Ch 14 §14.1 |
| $C_{\max},\ \mathrm{RTF},\ \mathrm{RTFx}$ | HBM real-time concurrency ceiling, hop-normalized real-time factor, and inverse RTF | Real-time floor: $\mathrm{RTF}_{\mathrm{hop}}<1.0$ ($\mathrm{RTFx}>1.0$) | Ch 14 §14.1, Ch 15 |
| $\mathbf{H}_l,\ \operatorname{Tr}(\mathbf{H}_l),\ \kappa$ | Layer-$l$ loss Hessian matrix, Hessian trace, and activation kurtosis | Gaussian baseline $\kappa=3$; encoder outlier activations often $\kappa>30$ | Ch 14 §14.3, App C §23.6 |

#### 6. Data Engineering, RL Alignment, Evaluation, Spatial Acoustics & Frontier Topics (Chapters 9, 10, 14, 15, 17–19)

| Symbol | Meaning & Mathematical Definition | Unit & Real-World Anchor | Home Chapter |
|---|---|---|---|
| $\rho_{\mathrm{txt}},\ J(A,B),\ P_{\mathrm{cand}}$ | Text replay ratio, acoustic shingle Jaccard similarity, and LSH collision prob $1-(1-s^r)^b$ | $[0, 1]$ (`15–30%` for balanced SFT vs. `~50%` for continual pretraining / heavy-audio LoRA; see [Appendix B](22_appendix-guide.md)) | Ch 11, Ch 12–13 |
| $\pi_\theta,\ \pi_{\mathrm{ref}},\ \pi_{\mathrm{old}}$ | Optimized policy, frozen reference policy, and rollout behavior policy | Conditional distributions (online & offline RL anchors) | Ch 12–13 §12.3–§13.2, App C §23.1 |
| $\hat{A}_j,\ \rho_{j,t},\ s_j(\theta)$ | GRPO group advantage, token importance ratio, and GSPO sequence geometric ratio | GSPO clip radius $\varepsilon_{\mathrm{GSPO}}\approx 3\times 10^{-4}\text{–}4\times 10^{-4}$ | Ch 13 §13.2, App C §23.1 |
| $\widehat{D}_{\mathrm{KL}}^{(k_3)}$ | Nonnegative KL estimator, unbiased under policy sampling with common support and integrable log ratio $\rho_{\mathrm{ref}}-\ln\rho_{\mathrm{ref}}-1$ ($\rho_{\mathrm{ref}}=\pi_{\mathrm{ref}}/\pi_\theta$) | $\ge 0\ \mathrm{nats}$ (vanishes identically at $\rho_{\mathrm{ref}}=1$) | Ch 13 §13.2, App C §23.1 |
| $\mathrm{WER},\ \mathrm{CER},\ \mathrm{cpWER}$ | Word Error Rate, Character Error Rate, and concatenated minimum-permutation WER | $\%$ ($\downarrow$; LibriSpeech clean SOTA $<2\%$) | Ch 4, Ch 15 |
| $\mathrm{SIM\text{-}o},\ \mathrm{SIM\text{-}r}$ | Speaker cosine similarity against original prompt vs. codec-reconstructed prompt | $[-1, 1]$ ($\uparrow$; lock on $\mathrm{SIM\text{-}o}$ across models) | Ch 3, Ch 5, Ch 15 |
| $\mathrm{FAD},\ \mathrm{FAD}_\infty$ | Gaussian-embedding Fréchet Audio Distance and population limit, subject to checking any $1/n$ fit | $\ge 0$ ($\downarrow$; $0$ for population self-comparison) | Ch 8, Ch 15, App C §23.3 |
| $[W_{\mathrm{FOA}}, Y, Z, X]^\top,\ \vec{I}_a,\ \psi$ | AmbiX ACN/SN3D FOA channels, active sound intensity vector, and diffuseness | Free field $\psi=0$, isotropic diffuse field $\psi=1$ | Ch 18, App C §23.4 |
| $\mathbf{D}^{(1)}(\mathbf{R}),\ \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}),\ \mathrm{SO}(3)$ | First-order Wigner-D dipole rotation ($3\times 3$) and AmbiX 4-channel operator $\operatorname{diag}(1,\mathbf{D}^{(1)}(\mathbf{R}))$ | $3\times 3$ / $4\times 4$ orthogonal ($\det=+1$) | Ch 18, App C §23.4 |
| $\mathrm{EER},\ \mathrm{tIoU}$ | Anti-spoofing Equal Error Rate ($\mathrm{FAR}=\mathrm{FRR}$) and temporal forgery IoU | $\%$ ($\downarrow$); $[0,1]$ ($\uparrow$) | Ch 16 |
| $\Delta_{\mathrm{sync}},\ \mathrm{LSE\text{-}D/C}$ | Audio–video sync offset and SyncNet lip-sync error distance / confidence | ITU-R BT.1359 window $[-125, +45]\ \mathrm{ms}$ (EBU R37 $[-60, +40]\ \mathrm{ms}$); lower $\mathrm{LSE\text{-}D}$ is tighter | Ch 19 §19.1–19.2 |
| $\mathrm{TCR}$ | Embodied Audio-VLA contact-manipulation Task Completion Rate | $\%$ ($\uparrow$; physical end-state success on occluded assembly/capping) | Ch 19 §19.5 |
| $f_0,\ F_1 / F_2$ | Vocal pitch fundamental frequency and first two vocal-tract vowel formants | Male $f_0\approx 85\text{–}180\ \mathrm{Hz}$; `/a/` $(F_1,F_2)\approx(730,1090)\ \mathrm{Hz}$ | Ch 3 §3.3.4, Ch 5, Ch 20 §20.1 |
| $\mathrm{VSA},\ \mathrm{FCR},\ \mathrm{CMI}$ | Vowel Space Area, Formant Centralization Ratio, and Code-Mixing Index | Healthy $\mathrm{FCR}\approx 1.0$ (rises in dysarthria); $\mathrm{CMI}\in[0,50]$ | Ch 20 §20.1, Ch 4 §4.2.5 |
| $\mathrm{BPFO},\ \mathrm{pAUC}_{0.1}$ | Bearing outer-race ball-pass frequency and partial ROC AUC at low false alarms | Example: $\mathrm{BPFO}=107.3\ \mathrm{Hz}$; $\mathrm{pAUC}_{0.1}$ integrates $\mathrm{FPR}\in[0,0.1]$ | Ch 20 §20.3 |

#### Quick A–Z & Greek Symbol Reverse-Lookup Index

When you encounter an unfamiliar symbol in any chapter, jump directly to its table (`T1`–`T6`) or the collision table (`§21.1.2`):

| Letter / Greek Band | High-Frequency Symbol Lookup (→ Table) |
|---|---|
| **A – D** | $a_{t,q}$ (T2/T5), $\hat{A}_j$ (T6), $\mathrm{AL/LAAL}$ (T3), $B_{\mathrm{bit}}, B_{\mathrm{mel}}$ (T1), $B_{\mathrm{HBM}}$ (T5), $\mathrm{BPFO}$ (T6), $\mathcal{B}(\boldsymbol{\pi})$ (T3), $C_{\max}, c_{\mathrm{min}}$ (T5), $\mathrm{CMI}$ (T6), $d_k$ (T3), $\mathcal{D}_\phi$ (T2), $\mathbf{D}^{(1)}(\mathbf{R})$ (T6) |
| **E – H** | $\mathbf{e}_{q,k}$ (T2), $\mathrm{EER}$ (T6), $\mathrm{ERLE}$ (T5), $f_s, f_{\mathrm{Nyq}}, f_r$ (T1), $f_0, F_1/F_2, \mathrm{FAD}, \mathrm{FCR}$ (T6), $g_{\mathrm{gqa}}$ (T3), $g_j$ (T5), $H$ (T1), $\mathbf{H}_l$ (T5), $\mathbf{h}^{\mathrm{think}/\mathrm{talk}}$ (T3) |
| **I – N** | $I, I^*$ (T5), $I(A;T)$ (T4), $\vec{I}_a$ (T6), $\mathrm{ITL}$ (T5), $J(A,B)$ (T6), $k_l$ (T1), $\mathbf{K}$, $n_h, n_{\mathrm{kv}}$ (T3), $L_j$ (T2), $L_{\mathrm{V2V}}$ (T5), $\mathrm{LSE\text{-}D/C}$ (T6), $\mathbf{M}_{\mathrm{mel}}, N_{\mathrm{win}}, N_{\mathrm{fft}}$ (T1) |
| **P – S** | $\mathrm{pAUC}_{0.1}, P_{\mathrm{cand}}$ (T6), $\mathbf{Q}$ (T3), $\mathbf{Q}_{\mathrm{abs}}$ (T4), $\mathbf{r}_{t,q}, R_{\mathrm{aud}}$ (T2), $\mathbf{R}(\theta_j m)$ (T3), $\mathrm{RTF/RTFx}$ (T5), $s_j(\theta), \mathrm{SIM\text{-}o/r}, \mathrm{SO}(3)$ (T6), $S_{\mathrm{curv}}$ (T4), $\mathrm{SQNR}_{\mathrm{dB}}$ (T1) |
| **T – Z** | $\mathrm{TCR}, \mathrm{tIoU}$ (T6), $\mathrm{TTFA}$ (T5), $T_{\mathrm{temp}}, T_g, T_{\mathrm{mix}}$ (§21.1.2), $\mathbf{u}_\tau, \mathbf{v}_\theta, w_{\mathrm{cfg}}$ (T4), $\mathbf{V}$, $V_{\mathrm{FSQ}}$ (T2/T3), $\mathrm{VSA}, \mathrm{WER}, W_{\mathrm{FOA}}$ (T6), $x[n], X[k,\ell]$ (T1), $\mathbf{z}_t, \hat{\mathbf{z}}_t$ (T2) |
| **Greek $\alpha$ – $\kappa$** | $\alpha_t(s), \beta_t(s)$ (T3), $\bar{\alpha}_{\tau_{\mathrm{mask}}}$ (T4), $\beta_{\mathrm{cmt}}$ (T2), $\beta_{\mathrm{KL}}, \beta_{\mathrm{DPO}}$ (§21.1.2), $\Delta_q$ (T3), $\Delta_{\mathrm{TRP}}$ (T5), $\Delta_{\mathrm{sync}}$ (T6), $\theta_{\mathrm{base}}$ (T3), $\kappa$ (T5) |
| **Greek $\pi$ – $\psi$** | $\pi_\theta, \pi_{\mathrm{ref}}, \pi_{\mathrm{old}}$ (T6), $\rho_{\mathrm{len}}$ (T4), $\rho_{\mathrm{phantom}}$ (T5), $\rho_{\mathrm{ref}}, \rho_{\mathrm{txt}}, \rho_{j,t}$ (T6), $\tau, \tau_{\mathrm{mask}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}$ (T4), $\psi$ (T6), $\varnothing$ (T3) |

---

<a name="sec-21-2"></a>

## 21.2 Cross-Repository Tensor Axis Order and Implementation Convention Bridge (N9)

In production engineering, teams almost never train an audio encoder, neural codec, omni-modal language model, and streaming vocoder from scratch inside one codebase. Instead, they stitch open-source modules from different labs—wiring `Mimi` into `Moshi` or a `Qwen` backbone, feeding `Whisper` features into `FunASR` or `ESPnet`, or coupling an `F5-TTS` velocity field to a `CosyVoice` vocoder.

In these multi-repo pipelines, the most dangerous bugs do not crash with a shape exception. Instead, shapes happen to match by coincidence, the code runs silently, and acoustic semantics are completely scrambled.

![Figure 140: Cross-repository audio tensor axis order, flow-time direction, and CFG parameterization bridge topology](../figures_en/fig140_concept_tensor_axis_bridge.png)

**How to Read Figure 140 in Three Steps (Expanded 4-Boundary Cheat Poster)**:

1. **Scan the four top mechanism diagrams left-to-right**: `Boundary 1 · Waveform & Mel` contrasts 2D Mel transposition `(B_mel, L) ↔ (L, B_mel)` and `center=False (causal)` vs. `Future Leakage`; `Boundary 2 · Codec & Multi-Stream LM` uses a 3D cube to illustrate `(B, Q, T) → (B, T, Q)` via `swap` (`No reshape`) plus `GQA: repeat [K1,K1,K2,K2] (no tile)`; `Boundary 3 · Flow Time & CFG` maps forward OT-CFM ($\tau:0\to 1$, $\mathbf{v}_{\mathrm{OT}}$), reverse EDM ($s=1-\tau$, $\mathbf{v}_{\mathrm{rev}}=-\mathbf{v}_{\mathrm{OT}}$), and $\alpha_{\mathrm{cfg}}=w_{\mathrm{cfg}}-1$; `Boundary 4 · Spatial & OLA` details `FuMa → AmbiX` channel permutation, $W\times\sqrt{2}$, and click-free complementary OLA.
2. **Read each column top-to-bottom from middle rules to red `Bug:` boxes**: Each middle box distills three assertion-ready rules, while the red footer flags the silent failure when omitted—such as `reshape` passing silently at $T=Q$ while dropping SNR below $0\ \mathrm{dB}$, or unswapped FOA channels rotating DOA by $90^\circ$.
3. **Wire the bottom global guard bar into CI**: Enforcing `assert F = N_fft/2 + 1`, passing `cu_seqlens` for varlen packing, and running `T = Q` boundary unit tests blocks all four silent corruption classes before launch.

<a name="sec-21-2-1"></a>

### 21.2.1 Tensor Axis Order Across Major Audio and Omni Open-Source Frameworks

| Mathematical Object & Symbol | Book Pure-NumPy Layout | Upstream Open-Source Layouts | Safe Bridge Operation | High-Risk Silent Failure |
|---|---|---|---|---|
| Raw waveform $x[n]$ | `(B, C, N_sig)` | `torchaudio` / `Mimi`: `(B, C, N)`; `soundfile` / `scipy.io.wavfile`: `(N, C)` | Transpose `wav.T` then unsqueeze; mono explicitly `reshape(1, 1, -1)` | Treating stereo `(N, 2)` as `(C, N)` shrinks time axis to 2 samples |
| STFT complex spec $X[k,\ell]$ | `(C, F, L_stft)` | `torch.stft` / `librosa`: `(..., F, L)`; some C++ engines: `(L, F)` | Pin `F = N_fft // 2 + 1` and assert axis lengths explicitly | `center=True` reflection padding leaks half a future window on frame 0 |
| Log-Mel spec $\mathbf{M}_{\mathrm{mel}}$ | `(B, B_mel, L_stft)` | `Whisper` / `Qwen-Audio`: `(B, 80/128, L)`; `ESPnet` / `WeNet`: `(B, L, 80)` | `np.swapaxes(mel, 1, 2)` plus explicit `B_mel` & `HTK/Slaney` check | Mixing HTK and Slaney shifts low-frequency formants by 2–3 Mel bins |
| Discrete audio tokens $a_{t,q}$ | `(B, T, Q)` (time-first) | `EnCodec` / `DAC` / `Mimi`: `(B, Q, T)`; `Moshi` LM / `Qwen-TTS`: `(B, T, Q)` | Enforce `np.swapaxes(codes, 1, 2)`; never use `reshape` | When $T = Q$, `reshape` passes silently and collapses SNR below $0\ \mathrm{dB}$ |
| Transformer hidden state $\mathbf{h}_t$ | `(B, T, d_model)` | `HF Transformers`: `(B, T, D)`; `FlashAttention varlen`: `(T_total, D)` + `cu_seqlens` | Unpack per sequence via `cu_seqlens` and verify `max_seqlen` | Omitting `cu_seqlens` causes cross-speaker attention leakage across sequences |
| GQA KV cache | `(L_lyr, 2, B, n_kv, T, d_k)` | `vLLM-Omni` PagedAttention: `(num_blocks, block_size, n_kv, d_k)`; HF: `(B, n_kv, T, d_k)` | Expand KV groups via `np.repeat(K, n_h // n_kv, axis=head_axis)` | Misusing `np.tile` pairs half the query heads with the wrong KV heads |
| First-Order Ambisonics (FOA) | `(4, N_sig)` ACN $[W_{\mathrm{FOA}}, Y, Z, X]$ | AmbiX (ACN/SN3D): $[W_{\mathrm{FOA}}, Y, Z, X]$; FuMa: $[W_{\mathrm{FOA}}/\sqrt{2}, X, Y, Z]$ | Reorder channels `[0, 2, 3, 1]` and multiply FuMa $W$ by $\sqrt{2}$ | Unconverted channels rotate azimuth by $90^\circ$ and invert elevation |
| 3D TMRoPE & video frame tensors | IDs `(3, B, T)`; video `(B, T_vid, C, H, W)` | `Qwen2.5/3-Omni`: IDs `(3, B, T)`; `LTX-2` / video VAEs: `(B, C, T_vid, H, W)` | Swap `T_vid` and `C` via `np.moveaxis(vid, 1, 2)`; verify wall-clock `t_clk` | Swapping `T_vid` and `C` treats color channels as time, or floored TMRoPE drifts AV sync |
| Dual-stream full-duplex tokens $a_{t,q}^{(\mathrm{usr/sys})}$ | `(B, 2, T, Q)` (explicit stream axis) | `Moshi` / `PersonaPlex`: concatenated `(B, T, Q_usr + Q_sys)` or `(B, Q_tot, T)` | Apply `swapaxes` then assert `Q_usr` and `Q_sys` offsets before splitting streams | Misaligned slices decode user tokens as system audio, causing echo loops or broken barge-in |

**Intuition for variable-length packing and `cu_seqlens`**: To avoid wasting GPU compute on `<pad>` tokens, training and serving engines pack utterances of unequal length end-to-end into a single flat sequence `(T_total, D)`. The prefix-sum array `cu_seqlens = [0, L1, L1 + L2, ...]` marks exact utterance boundaries so FlashAttention cuts attention masks cleanly between speakers without crosstalk.

**Concrete 2×2 tensor slice walkthrough (`T=2, Q=2`): why `reshape` silently scrambles audio codebooks**: Consider one utterance ($B=1$) with $Q=2$ codebooks (layer 0 = semantic stream `s`, layer 1 = fine acoustic stream `a`) across $T=2$ frames. In row-major memory, the codec's `(Q=2, T=2)` output stores `s0, s1, a0, a1` linearly. Calling `reshape(1, 2, 2)` leaves memory order untouched—so frame 0 mistakenly receives two semantic tokens (`s0, s1`) from different timestamps—whereas `swapaxes(1, 2)` swaps strides so each frame pairs its own semantic and acoustic tokens:

```python
import numpy as np

# Codec output (B=1, Q=2, T=2): row 0 = semantic [s0, s1], row 1 = acoustic [a0, a1]
codes_bqt = np.array([[["s0", "s1"], ["a0", "a1"]]])  # Flat memory: [s0, s1, a0, a1]

# ❌ Bug: reshape keeps row-major order -> frame0=['s0','s1'], frame1=['a0','a1']
bad_btq = codes_bqt.reshape(1, 2, 2)

# ✅ Fix: swapaxes(1, 2) swaps Q and T -> frame0=['s0','a0'], frame1=['s1','a1']
good_btq = np.swapaxes(codes_bqt, 1, 2)
```

<a name="sec-21-2-2"></a>

### 21.2.2 Exact Mathematical Conversion Formulas Across Repositories

Six recurring cross-repository convention mismatches admit exact closed-form conversions, removing all guesswork during code audits and reproductions:

1. **HTK vs. Slaney Mel-scale conversion**: HTK uses a single logarithmic curve across the full band, whereas the Slaney scale used by Whisper and `librosa` is linear below $1000\ \mathrm{Hz}$, logarithmic above $1000\ \mathrm{Hz}$, and normalizes each triangular filter by area factor $2 / (f_{m+1} - f_{m-1})$:

    $$\begin{aligned}
    m_{\mathrm{HTK}}(f) &= 2595 \log_{10}\!\left(1 + \frac{f}{700}\right), \\
    m_{\mathrm{Slaney}}(f) &= \begin{cases}
    \dfrac{3 f}{200}, & f < 1000\ \mathrm{Hz}, \\[6pt]
    15 + \dfrac{27}{\ln 6.4}\ln\!\left(\dfrac{f}{1000}\right), & f \ge 1000\ \mathrm{Hz}.
    \end{cases}
    \end{aligned} \tag{21-1}$$

2. **Even-level FSQ pre-shift rounding (Mentzer convention vs. Chapter 3 §3.2.4 convention)**: When a dimension has an even level count $L_j$ (e.g., $L_j = 4$, half-width $h_j = (L_j - 1)/2 = 1.5$), rounding $h_j\tanh(z)$ directly reaches only $\{-1, 0, +1\}$, killing all boundary codes. One must either shift before rounding or apply the Mentzer offset $\delta_j = 0.5$ with $\psi_j = \operatorname{atanh}(\delta_j / \tilde{h}_j)$ (where $1 - \varepsilon$ keeps saturated $\tanh$ values strictly inside rounding bounds and off half-integer cliffs):

    $$\begin{aligned}
    d_j^{\mathrm{pre}} &= \operatorname{clip}\!\left(\operatorname{round}\!\bigl(h_j\tanh(z) + h_j\bigr),\; 0,\; L_j - 1\right) \in \{0, 1, \dots, L_j - 1\}, \\
    \hat{z}_j^{\mathrm{Mentzer}} &= \operatorname{round}\!\bigl(\tilde{h}_j\tanh(z + \psi_j) - \delta_j\bigr),\qquad \tilde{h}_j = \frac{(L_j - 1)(1 - \varepsilon)}{2}.
    \end{aligned} \tag{21-2}$$

3. **OT-CFM forward time $\tau:0\to 1$ vs. DDPM/Rectified reverse time $s:1\to 0$**: Setting $s = 1 - \tau$ along the path from noise $\mathbf{x}_0$ to data $\mathbf{x}_1$, the two velocity conventions are exact negatives of one another:

    $$\mathbf{x}_\tau = (1 - \tau)\mathbf{x}_0 + \tau \mathbf{x}_1, \qquad \frac{\mathrm{d}\mathbf{x}_\tau}{\mathrm{d}\tau} = \mathbf{v}_{\mathrm{OT}}(\mathbf{x}_\tau, \tau) = -\,\mathbf{v}_{\mathrm{rev}}(\mathbf{x}_{1-s}, s) = \mathbf{x}_1 - \mathbf{x}_0 \tag{21-3}$$

4. **Two equivalent Classifier-Free Guidance (CFG) parameterizations**: This book uses Form A anchored at the unconditional velocity ($w_{\mathrm{cfg}} = 1$ is unguided). Several diffusion and music codebases use Form B anchored at the conditional velocity ($\alpha_{\mathrm{cfg}} = 0$ is unguided), linked strictly by $\alpha_{\mathrm{cfg}} = w_{\mathrm{cfg}} - 1$:

    $$\tilde{\mathbf{v}}_{\mathrm{A}}(w_{\mathrm{cfg}}) = \mathbf{v}_u + w_{\mathrm{cfg}}(\mathbf{v}_c - \mathbf{v}_u) = \mathbf{v}_c + (w_{\mathrm{cfg}} - 1)(\mathbf{v}_c - \mathbf{v}_u) = \tilde{\mathbf{v}}_{\mathrm{B}}(\alpha_{\mathrm{cfg}}) \tag{21-4}$$

5. **Hop-normalized streaming RTF and queue backlog law**: For a streaming module with window duration $D_{\mathrm{win}}$, hop duration $D_{\mathrm{hop}}$, and per-step compute time $T_{\mathrm{comp}}$, the true real-time factor and accumulated queue lag after $T_{\mathrm{stream}}$ seconds satisfy:

    $$\mathrm{RTF}_{\mathrm{hop}} = \frac{T_{\mathrm{comp}}}{D_{\mathrm{hop}}} = \frac{D_{\mathrm{win}}}{D_{\mathrm{hop}}}\,\mathrm{RTF}_{\mathrm{win}}, \qquad L_{\mathrm{queue}}(T_{\mathrm{stream}}) = \max\!\left(0,\; \bigl(\mathrm{RTF}_{\mathrm{hop}} - 1\bigr)\,T_{\mathrm{stream}}\right) \tag{21-5}$$

6. **Exact decimal bitrate vs. binary memory conversion ratios**: Memory budgets and audio network budgets must separate powers of $10^3$ from powers of $2^{10}$:

    $$\frac{1\ \mathrm{MiB}}{1\ \mathrm{MB}} = \frac{2^{20}}{10^6} \approx 1.048576, \qquad \frac{1\ \mathrm{GiB}}{1\ \mathrm{GB}} = \frac{2^{30}}{10^9} \approx 1.073742, \qquad \frac{1\ \mathrm{KiB/s}}{1\ \mathrm{kbps}} = \frac{8 \times 1024}{1000} = 8.192 \tag{21-6}$$

---

<a name="sec-21-3"></a>

## 21.3 Core Technical Glossary & `docs/glossary.md` Master Index (Covering Documents 0–23)

This section pairs plain-language engineering intuition cards with a direct thematic index into the standalone **151-term** bilingual reference glossary [`docs/glossary.md`](../docs/glossary.md#english).

> **Master Bilingual Glossary Index ([`docs/glossary.md`](../docs/glossary.md#english), 151 Terms + A–Z Acronym Lookup)**: Alongside the intuition cards below, the complete **151-entry** bilingual glossary (canonical Chinese/English terms, one-sentence definitions, first-appearance chapters, and [A–Z acronym index](../docs/glossary.md#az-index)) lives in [`docs/glossary.md`](../docs/glossary.md#english):

| Entry Span | Glossary Section Link | Chapter Coverage | Count |
|---|---|---|---:|
| [`#001–#030`](../docs/glossary.md#group-1) | **Signal Processing, Math Foundations & Acoustic Front-Ends** | `Ch 0–2` | `30` |
| [`#031–#047`](../docs/glossary.md#group-2) | **Neural Audio Codecs, Discrete Quantizers & Streaming Vocoders** | `Ch 3` | `17` |
| [`#048–#078`](../docs/glossary.md#group-3) | **ASR, TTS, Multi-Stream Omni Backbones & Audio-Visual Generation** | `Ch 4–8` | `31` |
| [`#079–#092`](../docs/glossary.md#group-4) | **Data Engineering, Multimodal Pretraining, SFT & Audio RL** | `Ch 11–13` | `14` |
| [`#093–#109`](../docs/glossary.md#group-5) | **Full-Duplex Spoken Dialogue & Voice Agent Engineering** | `Ch 9–10` | `17` |
| [`#110–#124`](../docs/glossary.md#group-6) | **Streaming Serving, Heterogeneous Edge Quantization & Evaluation** | `Ch 14–15` | `15` |
| [`#125–#151`](../docs/glossary.md#group-7) | **Spatial Audio, Diffusion LM, Safety, Embodied Avatars, Clinical/Scientific Acoustics & Proofs** | `Ch 16–23` | `27` |

#### Group 1: Signal Processing, Acoustic Front-Ends & Self-Supervised Representations (Chapters 0–2)

| Canonical English Term | Plain-Language Definition & Engineering Intuition | Abbrev. | Home Chapter |
|---|---|---|---|
| Nyquist Sampling Theorem / Spectral Aliasing | Sample faster than twice the highest frequency ($f_s > 2 f_{\max}$), or high tones fold backward into fake low noise like spinning wagon wheels (`16 kHz` caps at `8 kHz`) | — | Ch 0 §0.1 |
| Pulse-Code Modulation / Signal-to-Quantization-Noise Ratio | Digitizing continuous waveform amplitude onto uniform steps; each extra bit buys `6.02 dB` cleaner signal (16-bit PCM reaches `~98 dB`) | PCM / SQNR | Ch 0 §0.1 |
| Short-Time Fourier Transform / Constant Overlap-Add | Slicing audio into overlapping short windows to inspect frequencies over time; overlapping window weights must sum to a flat constant to invert cleanly | STFT / COLA | Ch 0 §0.2, Ch 2 |
| Log-Mel Spectrogram | Log-compressed spectrogram mimicking human hearing—fine resolution at low frequencies, coarser at highs (Whisper uses 80 or 128 Mel bands) | Log-Mel | Ch 0 §0.2, Ch 2 |
| Cepstral Mean and Variance Normalization | Subtracting mean and dividing by std per utterance or stream so microphone loudness and room coloration do not skew acoustic features | CMVN | Ch 2 §2.1 |
| Causal Dilated 1D Convolution | Left-padded convolution that never peeks at future frames while skipping samples to widen temporal receptive field—the core streaming encoder block | Causal Conv1d | Ch 0 §0.2, Ch 2 |
| Modality Rate Mismatch | The huge frame-rate gap between raw waveforms (thousands of samples/s), audio tokens (tens/s), and text (a few tokens/s) that omni models must bridge | — | Ch 1 §1.2 |
| Voice Tax | Accuracy drop in reasoning or instruction following when the exact same LLM hears spoken audio instead of reading clean text | — | Ch 1 §1.4, Ch 12 |
| Audio Language Model / Speech Language Model | Foundation model that natively ingests and generates general audio (music, SFX) or speech sequences directly | ALM / SLM | Ch 1 §1.1 |
| Omni Language Model (Any-to-Any MLLM) | Single unified backbone that understands and generates text, speech, general audio, and video streams jointly in real time | OLM | Ch 1 §1.1, Ch 6 |
| Self-Supervised Speech Representation Learning | Pre-training speech encoders without transcripts by masking spans and predicting hidden targets (e.g., HuBERT, WavLM) to learn phonetic structure | Speech SSL | Ch 2 §2.3 |
| Cross-Modal Projector / Audio Adapter | Lightweight bridge sitting between an audio encoder and text LLM, downsampling frame rates and projecting features into LLM hidden space | Adapter | Ch 2 §2.4 |
| Continuous Integrate-and-Fire | Like dripping water into a cup until it hits `1.0` and pours out: accumulates frame weights monotonically to emit variable-length token boundaries | CIF | Ch 2 §2.4 |
| Window-Level Querying Transformer | Cross-attention bottleneck using a few fixed queries to compress dozens of local acoustic frames into compact embeddings | Q-Former | Ch 2 §2.4 |

#### Group 2: Neural Audio Codecs, Discrete Tokenizers & Vocoders (Chapter 3)

| Canonical English Term | Plain-Language Definition & Engineering Intuition | Abbrev. | Home Chapter |
|---|---|---|---|
| Vector-Quantized Variational Autoencoder | Compresses continuous audio latents by snapping each frame to its nearest entry in a finite lookup dictionary (codebook) to emit discrete tokens | VQ-VAE | Ch 3 §3.1–3.2 |
| Straight-Through Estimator | Because argmin/rounding has zero gradient, backprop copies the decoder's input gradient straight back to the encoder unchanged | STE | Ch 3 §3.1–3.2 |
| Exponential Moving Average Codebook Update | Moves each codebook centroid smoothly toward the running average of assigned encoder vectors—far steadier than raw gradient updates | EMA | Ch 3 §3.1–3.2 |
| Codebook Collapse / Dead-Code Reset | Most codebook entries go unused ("dead codes"); re-seeding idle centroids near active batch features restores full vocabulary entropy | — | Ch 3 §3.1–3.2 |
| Residual Vector Quantization | Like sketching a rough outline first then refining details layer by layer: each quantizer encodes the leftover residual error from previous stages | RVQ | Ch 3 §3.1–3.2 |
| Split Residual Vector Quantization | Splits off stream 1 purely for semantic content while deeper residual streams encode timbre and acoustic texture (signature design of Mimi) | Split-RVQ | Ch 3 §3.3 |
| Finite Scalar Quantization / Lookup-Free Quantization | Replaces lookup tables with rounding each bounded coordinate onto a fixed integer hypercube grid—naturally immune to codebook collapse | FSQ / LFQ | Ch 3 §3.1–3.2 |
| Binary Spherical Quantization | Projects latents onto the unit hypersphere and keeps only per-dimension signs (`±1`), bounding distortion with ultra-compact bitstreams | BSQ | Ch 3 §3.2 |
| Semantic-Acoustic Distillation | Trains early codec layers to mimic SSL semantic teachers (e.g., WavLM) for "what was said," leaving deeper layers for speaker timbre | — | Ch 3 §3.3 |
| Multi-Resolution STFT Loss | Evaluates spectral error across multiple FFT window lengths at once, balancing crisp frequency pitch (long windows) with sharp transients (short windows) | MR-STFT | Ch 3 §3.1 |
| Checkerboard Upsampling Artifacts | Periodic high-pitched metallic buzz caused when transposed-convolution kernels overlap unevenly across output samples | — | Ch 3 §3.5 |
| Complementary Overlap-Add Streaming Decoding | Cross-fades overlapping edges of consecutive audio chunks with complementary windows to eliminate audible boundary clicks | OLA | Ch 3 §3.5, Ch 14 |
| Neural Vocoder | Final neural synthesis stage converting Mel spectrograms or codec latents back into natural time-domain audio waveforms (e.g., HiFi-GAN, BigVGAN) | — | Ch 3 §3.5 |

#### Group 3: Omni Backbones, ASR, TTS, Audio Understanding & AV Generation (Chapters 4–8)

| Canonical English Term | Plain-Language Definition & Engineering Intuition | Abbrev. | Home Chapter |
|---|---|---|---|
| Grouped-Query Attention | Shares one key–value head across a group of $g_{\mathrm{gqa}}$ query heads, slashing streaming KV-cache memory and bandwidth with minimal quality loss | GQA | Ch 0 §0.2, Ch 6 |
| Rotary Position Embedding | Rotates paired feature dimensions in the complex plane by position-proportional angles so attention dot products depend solely on relative distance | RoPE | Ch 0 §0.2, Ch 6 |
| Time-Aligned Multimodal RoPE | Anchors text, audio, and video tokens onto one shared physical wall-clock grid (e.g., `40 ms`/tick) so cross-modal events stay synchronized | TMRoPE | Ch 6 §6.3 |
| Multi-Stream Delay Pattern | Shifts finer acoustic codebooks later by $\Delta_q$ frames so parallel per-step generation lets fine layers causally condition on coarse ones | — | Ch 6 §6.1 |
| Residual Quantization Transformer (Temporal + Depth) | Two-level hierarchy pairing a slow temporal Transformer across frames with a fast depth Transformer inside each frame to shorten sequence length | RQ-Transformer | Ch 6 §6.1 |
| Inner Monologue Text Prefix | Generates silent aligned text tokens just ahead of speech tokens, stabilizing semantics, spelling, and factual accuracy during spoken replies | — | Ch 6 §6.2, Ch 9 §9.3 |
| Thinker–Talker Decoupled Architecture | Splits high-level reasoning ("Thinker" brain) from low-latency speech generation ("Talker" mouth) so both intelligence and speed scale cleanly | Thinker–Talker | Ch 6 §6.3 |
| Sparse Mixture-of-Experts Routing | Per-token router activates only a few feed-forward experts per step, multiplying model capacity while holding per-token FLOPs nearly flat | MoE | Ch 6 §6.4, Ch 12–13 |
| Gated DeltaNet Hybrid Attention | Interleaves linear-time gated delta-rule recurrence layers with occasional full attention layers, slashing KV-cache growth on long streams | — | Ch 6 §6.4 |
| Connectionist Temporal Classification | Alignment-free ASR loss summing all monotonic frame-to-label paths using blanks (e.g., `h_e_l_l_o`) without manual frame timestamps | CTC | Ch 4 §4.1 |
| Recurrent Neural Network Transducer | Classic on-device streaming ASR architecture combining encoder, text predictor, and joint lattice to emit words live while listening | RNN-T | Ch 4 §4.1 |
| Inverse Text Normalization | Formats raw spoken ASR words into written conventions—turning "twenty twenty six twenty dollars" into `2026 $20` | ITN | Ch 4 §4.2 |
| Permutation Invariant / Serialized Output Training | Solves multi-speaker label ambiguity by picking the best speaker permutation (PIT) or serializing overlapping utterances in start-time order (SOT) | PIT / SOT | Ch 4 §4.4 |
| Speaker Diarization / Speaker Verification | Diarization segments audio by "who spoke when," whereas verification compares voiceprints to decide "is this the same speaker?" | SD / SV | Ch 4 §4.4 |
| Optimal-Transport Conditional Flow Matching | Regresses constant-velocity straight-line paths from Gaussian noise to target audio features, enabling high-quality synthesis in only a few ODE steps | OT-CFM | Ch 5, 8 |
| Classifier-Free Guidance / Dual-CFG | Extrapolates along the conditional-minus-unconditional velocity direction by weight $w_{\mathrm{cfg}}$ at inference to sharpen prompt adherence | CFG / Dual-CFG | Ch 5, 8 |
| Zero-Shot Voice Cloning | Synthesizes speech in an unseen person's voice from just `3–10 s` of reference audio with zero gradient updates | — | Ch 5 §5.1–5.2 |
| Grapheme-to-Phoneme Conversion | Translates written spelling into phonetic pronunciation to disambiguate heteronyms and polyphones (e.g., "read" present vs. past) | G2P | Ch 5 §5.3 |
| Computer-Assisted Pronunciation Training | Acts like an automated language coach, using forced alignment and phoneme posteriors (GOP) to score pronunciation error phoneme by phoneme | CAPT / GOP | Ch 5 §5.4 |
| Contrastive Language-Audio Pretraining | Dual-encoder InfoNCE pre-training pulling matched audio clips and captions together while pushing mismatches apart—basis for audio retrieval | CLAP | Ch 7 §7.1 |
| Speech Emotion Recognition & Paralinguistics | Classifies non-verbal vocal cues beyond text—emotion, laughter, sighs, hesitation, and prosodic emphasis—vital for empathetic agents | SER | Ch 7 §7.3 |
| Audio Chain-of-Thought Inverted Scaling | Counterintuitive failure mode where longer verbose text reasoning causes an audio QA model to forget acoustic evidence and score worse | Audio-CoT | Ch 7 §7.4 |
| Mechanistic Interpretability / Audio Sparse Autoencoder | Opens the audio model black box by decomposing tangled neuron activations into sparse, human-interpretable concepts (e.g., siren, male pitch) | AudioSAE | Ch 7 §7.5 |
| Diffusion Transformer with AdaLN-Zero | Denoising Transformer injecting flow time and conditioning through adaptive layer norm with zero-initialized residual gates for stable scaling | DiT / AdaLN-Zero | Ch 8 §8.1 |
| Promptable Universal Audio Separation | "Magic wand" for sound: isolates target audio stems from dense mixtures given text prompts, visual masks, or timestamp clicks | SAM Audio | Ch 8 §8.4 |

#### Group 4: Full-Duplex Dialogue, Voice Agents & Production Engineering (Chapters 9–10)

| Canonical English Term | Plain-Language Definition & Engineering Intuition | Abbrev. | Home Chapter |
|---|---|---|---|
| Spoken Dialogue Model | End-to-end conversational model built directly for live spoken turns, handling pauses, overlaps, and vocal tone naturally | SDM | Ch 1, Ch 9 |
| Turn-Constructional Unit / Transition-Relevance Place | One complete spoken thought unit and the natural conversational seam where another speaker can smoothly take the floor | TCU / TRP | Ch 9 §9.1 |
| Five-State Full-Duplex FSM (`IDLE/LISTEN/WAIT/SPEAK/DUAL`) | Traffic-light dialogue controller cleanly separating idle, listening, pause-wait, speaking, and overlap states to prevent deadlocks or rude cut-ins | 5-State FSM | Ch 9 §9.1 |
| Voice Activity Detection | Fast frame-level acoustic gatekeeper deciding whether the microphone currently hears human speech versus silence or background noise | VAD | Ch 9 §9.2 |
| Semantic End-of-Turn Prediction | Distinguishes a mid-thought breath pause from a finished question using meaning and prosody, slashing premature interruptions | EOT | Ch 9 §9.2 |
| Backchanneling | Short listener cues ("uh-huh", "got it") signaling attention without stealing the conversational floor | BC | Ch 9 §9.1 |
| Barge-In & Interruption Handling | Detects when a user talks over the agent, stops audio playback within ~100 ms, and pivots cleanly to the new request | Barge-In | Ch 9–10 |
| Time-Division Multiplexing Full-Duplex | Interleaves user and system audio frames in alternating slots on one causal timeline so a single autoregressive backbone can listen while speaking | TDM | Ch 9 §9.3 |
| Continuous-Time Markov Chain Turn Hazard | Rate-matrix stochastic model capturing continuous-time transition probabilities across silence, user, system, and double-talk states | CTMC | Ch 9 §9.4, App C §23.5 |
| Real-Time Voice Agent | Production system uniting low-latency transport, speech intelligence, async tool calling, and barge-in recovery | Voice Agent | Ch 1, Ch 10 |
| Cerebellum–Brain Dual-System Agent (`Gander`) | Pairs a fast reflex conversational loop ("cerebellum") for sub-second replies with an asynchronous deep reasoning and tool engine ("brain") | — | Ch 10 §10.1 |
| Execution-Generation Fencing & `TaskLedger` | Increments a generation ID on every user barge-in so stale results from old async tool calls are discarded instead of polluting the new turn | — | Ch 10 §10.1 |
| Phantom Unplayed Context Rollback | Trims generated tokens that never actually played out of the speaker from dialogue history after an interruption | — | Ch 10 §10.3 |
| Packet-Loss Concealment / Jitter Buffer | PLC smoothly synthesizes missing audio across dropped packets, while a jitter buffer holds a tiny cushion to smooth erratic network arrivals | PLC / JB | Ch 10 §10.2 |
| Bluetooth Hands-Free Profile (SCO/CVSD/mSBC) | Narrowband headset mic mode triggered on voice calls that crushes bandwidth to `3.4–7 kHz`, making wideband audio sound muffled | HFP | Ch 10 §10.2, §10.3 |
| Acoustic Echo Cancellation / Echo Return Loss Enhancement | Subtracts the agent's own loudspeaker playback from the mic so it does not trigger itself; `ERLE` measures echo attenuation in dB (target `>15 dB`) | AEC / ERLE | Ch 10 §10.3, Ch 18 |
| Voice-to-Voice Latency | Wall-clock gap from the user's final syllable to the first audible millisecond of the agent's reply (target `<500 ms` for natural feel) | V2V | Ch 1, Ch 10 |

#### Group 5: Data Engineering, Pre-Training, Audio RL, Streaming Serving, Quantization & Evaluation (Chapters 11–15)

| Canonical English Term | Plain-Language Definition & Engineering Intuition | Abbrev. | Home Chapter |
|---|---|---|---|
| Acoustic MinHash Near-Deduplication & LSH Banding | Hashes audio clips into compact fingerprints and bucket-matches near-duplicates across millions of hours to stop pre-training memorization | MinHash / LSH | Ch 11 |
| Temperature-Scaled Multi-Domain Sampling | Samples each corpus proportional to $N_d^{1/T_{\mathrm{mix}}}$ so scarce languages and domains get up-weighted without drowning in web-scale data | — | Ch 11, Ch 12 §12.1 |
| Catastrophic Forgetting & Text Replay | Heavy speech fine-tuning erodes base text reasoning; mix back `15–30%` pure text replay for balanced SFT, or `~50%` for continual pretraining / heavy-audio LoRA (see [§21.1.3 Table 6](#sec-21-1-3)) | — | Ch 11, Ch 12 §12.1 |
| Mixture of LoRA Experts | Attaches multiple lightweight low-rank adapters routed by modality or task, keeping frozen base text weights interference-free | MoLoRA | Ch 11, Ch 12 §12.1 |
| Direct / Simple Preference Optimization | Trains directly on chosen-vs-rejected pairs without a reward model; SimPO also drops $\pi_{\mathrm{ref}}$ and divides by length to prevent short-reply bias | DPO / SimPO | Ch 12 §12.3, App C §23.1 |
| Group Relative Policy Optimization | Drops the memory-heavy critic network by sampling a group of rollouts per prompt and rewarding those beating the group mean | GRPO | Ch 13 §13.2, App C §23.1 |
| Group Sequence Policy Optimization | Replaces noisy per-token GRPO ratios with a length-normalized sequence geometric mean, reducing linear ratio variance by a factor of 249.5 in the E23-01 routing simulation | GSPO | Ch 13 §13.2, App C §23.1 |
| Zero-Variance Collapse | Degenerate GRPO batch where every rollout in a group ties on reward (all right or all wrong), yielding zero advantage and frozen gradients | — | Ch 13 §13.2, App C §23.1 |
| Differentiable Reward Optimization | Relaxes discrete audio token sampling with Gumbel-Softmax so frozen multi-task reward gradients flow directly into LM logits | DiffRO | Ch 13 §13.2, App C §23.1 |
| Modality-Grounded Reasoning Distillation | Distills concise reasoning traces tied explicitly to heard acoustic cues so the model stops guessing from text priors alone | MGRD | Ch 7, Ch 13 §13.3 |
| Factorized Dynamic Reward Duplex Alignment | Separates full-duplex RL rewards into latency, interruption control, and content channels so timing penalties do not erase QA quality | DuplexPO / FCDR | Ch 9, Ch 13 §13.3 |
| Prefill–Decode Hardware Roofline Model | Visualizes whether inference is compute-bound (prompt prefill) or HBM memory-bandwidth-bound (token-by-token decode) on a GPU | Roofline | Ch 14 §14.1 |
| Disaggregated Serving & SM Spatial Partitioning | Isolates heavy Thinker reasoning from latency-sensitive Talker/vocoder across GPUs or partitioned SM groups to protect tail latency | — | Ch 14 §14.2 |
| Few-Step Consistency / MeanFlow / LSD Distillation | Straightens 20–50 step flow-matching ODE trajectories into `1–4` deterministic inference steps for real-time audio generation | MeanFlow / LSD | Ch 14 §14.4 |
| Sliding-Window KV Eviction & RoPE Suffix Shift | Drops oldest middle KV-cache entries under a memory cap while shifting remaining RoPE phases cleanly to sustain long streams | — | Ch 14 §14.5 |
| Three-Subsystem Heterogeneous Quantization | Matches precision to second-order sensitivity: aggressive 4–6 bit on the huge LLM backbone while holding the tiny vocoder tail at FP16 | — | Ch 14 §14.3, App C §23.6 |
| Lexical Blindspot | Stealth quantization bug where clean ASR WER looks unchanged while emotion, pitch contours, and subtle sighs quietly collapse | — | Ch 14 §14.3 |
| Real-Time Factor / Time-to-First-Audio | `RTF` is compute time divided by new hop duration (must stay `<1` to avoid backlog); `TTFA` measures delay before the first audio plays | RTF / TTFA | Ch 14, Ch 15 |
| Fréchet Audio Distance | Fits Gaussians to real and generated audio embeddings and measures their Wasserstein-2 gap—lower means closer fidelity and diversity | FAD | Ch 8, Ch 15, App C §23.3 |
| Pause Take-Over Rate / Backchannel Resumption | Full-duplex etiquette metrics: how often the agent rudely hijacks a mid-sentence pause (TOR, lower is better) and resumes smoothly after "uh-huh" (BAR) | TOR / BAR | Ch 9, Ch 15 |

#### Group 6: Spatial Acoustics, Continuous/Diffusion LMs, Safety & Frontier Domains (Chapters 17–20)

| Canonical English Term | Plain-Language Definition & Engineering Intuition | Abbrev. | Home Chapter |
|---|---|---|---|
| First-Order Ambisonics (AmbiX ACN/SN3D) | Records a full 3D soundfield in four channels (`W` omni pressure + `Y, Z, X` orthogonal dipoles); rotating the head is a single `4×4` matrix multiply | FOA | Ch 18, App C §23.4 |
| Active Sound Intensity Vector & Diffuseness | Intensity acts like a 3D compass pointing toward the sound source; diffuseness separates dry direct sound (`0`) from isotropic reverb (`1`) | $\vec{I}_a / \psi$ | Ch 18, App C §23.4 |
| Sound Event Localization and Detection | Simultaneously identifies "what sound happened" (e.g., siren, knock) and tracks its 3D azimuth and elevation trajectory over time | SELD | Ch 18, Ch 19 |
| SE–ASR Mismatch & Observation Adding | Aggressive neural denoisers introduce weird artifacts that hurt ASR; blending a small fraction of raw noisy input back in (OA) recovers WER | OA | Ch 18 §18.1 |
| Generative Speech Enhancement & Restoration | Uses flow matching or diffusion like an audio restorer to repaint missing bands, clipping, or heavy reverb rather than merely filtering | Gen-SE | Ch 18 §18.2 |
| Tokenizer-Free Continuous Latent Audio LM | Skips discrete quantization loss by predicting continuous VAE or Mel frame vectors directly through per-step flow or diffusion heads | CALM / MELLE | Ch 17 §17.2 |
| Absorbing-Mask Discrete Diffusion Audio LM | Starts from all `[M]` masks and unmasks high-confidence audio tokens in parallel rounds—like iterative fill-in-the-blank beyond left-to-right AR | MDLM / DIFFA | Ch 17 §17.3, App C §23.2 |
| Variance-Reduced Preference Optimization | Shares random mask times across winner/loser pairs plus antithetic $(u, 1-u)$ pairing to reduce preference margin estimator variance by a factor of 12,475 in the quadratic example of E23-02 | VRPO | Ch 17 §17.3, App C §23.2 |
| Audio Jailbreak & Acoustic Prompt Injection | Adversarial waveforms or hidden acoustic cues that slip past safety filters and hijack a speech or omni model's responses | — | Ch 16 §16.1 |
| Partial-Spoof Temporal Forgery Localization | Pinpoints the exact fractional-second spliced or fake word (e.g., an altered dollar amount) hidden inside an otherwise genuine recording | PartialSpoof | Ch 16 §16.2 |
| Codec-Latent / Token-Intrinsic Watermarking | Embeds imperceptible provenance marks directly inside codec latents or token sampling so ownership survives compression and cropping | — | Ch 16 §16.3 |
| Real-Time Audio-Driven Talking Avatar | Animates lip motion, blinking, and listening micro-expressions causally from live streaming speech within tens of milliseconds | — | Ch 19 §19.2 |
| Embodied Audio-Vision-Language-Action Model | Robot control policy combining contact clicks, pouring pitch, and verbal stop commands with vision to overcome visual occlusion blind spots | Audio-VLA | Ch 19 §19.5 |
| Tonal Pitch Collapse & Code-Switching | Low-bitrate codecs flattening lexical tones (e.g., Mandarin pitch contours), and speakers switching languages smoothly mid-sentence | CS | Ch 3 §3.3.4, Ch 4 §4.2.5 |
| Neural Speech Decoding & Articulatory Inversion | Reconstructing intended speech from brain/muscle signals (ECoG/sEMG), or inferring tongue and lip trajectories from ordinary audio | ECoG / sEMG | Ch 20 §20.2 |
| Bioacoustics & Industrial Anomaly Detection | Extending audio foundation models beyond human voice to monitor bird/whale ecosystems and catch early bearing faults in factory machinery | ASD | Ch 20 §20.3 |

---

<a name="sec-21-4"></a>

## 21.4 Four Core Formula Quick-Reference Cards

This section condenses the most frequently consulted equations of the monograph into four subsystem reference cards. Every formula adheres strictly to global rules `N1`–`N8` for fast derivation checks, capacity sizing, and on-call troubleshooting.

<a name="sec-21-4-1"></a>

### 21.4.1 Card 1: Signal Front-End, STFT, Mel Spectrogram, and Convolutional Receptive Field

1. **Nyquist aliasing, PCM quantization SNR, and bitrate arithmetic**: Raw PCM audio at sampling rate $f_s$, bit depth $B_{\mathrm{bit}}$, and $C$ channels compared against $Q$-level discrete audio tokens:

    $$\begin{aligned}
    f_{\mathrm{alias}}(f, f_s) &= \left\lvert f - \operatorname{round}\!\left(\frac{f}{f_s}\right) f_s \right\rvert, \qquad
    \mathrm{SQNR}_{\mathrm{dB}} \approx 6.0206\,B_{\mathrm{bit}} + 1.7609\ \mathrm{dB}, \\
    R_{\mathrm{PCM}} &= f_s B_{\mathrm{bit}} C, \qquad
    R_{\mathrm{aud}} = f_r \sum_{q=1}^{Q} \log_2 V_q.
    \end{aligned} \tag{21-7}$$

2. **STFT perfect reconstruction (COLA) and stable Log-Mel spectrogram**: A periodic (DFT-even) Hann window at $50\%$ overlap ($H = N_{\mathrm{win}}/2$) satisfies linear COLA $\sum_\ell w_{\mathrm{win}}[n - \ell H] = 1.0$. Under identical analysis and synthesis windows, $\sum_\ell w_{\mathrm{win}}^2[n - \ell H]$ oscillates over $[0.5, 1.0]$ at $50\%$ overlap; squared COLA requires $75\%$ overlap ($25\%$ hop, constant $1.5$) or a root-Hann window at $50\%$ overlap (constant $1.0$). Clamping the energy floor prevents $-\infty$ and exploding gradients in digital silence:

    $$\begin{aligned}
    X[k,\ell] &= \sum_{n=0}^{N_{\mathrm{win}}-1} x[\ell H + n]\, w_{\mathrm{win}}[n]\, e^{-\mathrm{j} 2\pi k n / N_{\mathrm{fft}}}, \\
    \mathbf{M}_{\mathrm{mel}} &= \ln\!\left(\max\!\left(\mathbf{W}_{\mathrm{mel}} \lvert \mathbf{X}\rvert^2,\; \varepsilon_{\mathrm{floor}}\right)\right).
    \end{aligned} \tag{21-8}$$

3. **Multi-layer 1D conv cumulative stride, receptive field, and causal left padding**: Given $L$ layers with kernel width $k_l$, stride $s_l$, dilation $d_l$, and base $S_0 = 1, R_0 = 1$:

    $$S_l = \prod_{j=1}^{l} s_j, \qquad R_l = R_{l-1} + (k_l - 1)\, d_l\, S_{l-1}, \qquad P_{\mathrm{left}}^{(l)} = (k_l - 1)\, d_l, \qquad P_{\mathrm{right}}^{(l)} = 0 \tag{21-9}$$

<a name="sec-21-4-2"></a>

### 21.4.2 Card 2: Neural Codecs, Multi-Stream Autoregression, GQA, and 3D TMRoPE

1. **VQ-VAE straight-through estimator and RVQ residual energy.** For the current residual distribution, each cell’s conditional mean minimizes its squared error, so it does at least as well as zero reconstruction. Weighting by cell probabilities gives the expectation inequality in Eq. `(21-10)`. Including zero among nearest-neighbor candidates also guarantees nonincreasing energy for every sample.

    Consider equiprobable residuals $0.1$ and $1.9$. With the sole centroid $1$, mean squared error falls from $(0.01+3.61)/2=1.81$ to $0.81$, yet the first squared error increases from $0.01$ to $0.81$. Adding a zero codeword keeps the first error at $0.01$.

    $$\begin{aligned}
    \mathbf{r}_{t,0} &= \mathbf{z}_t, \qquad a_{t,q} = \arg\min_{k} \|\mathbf{r}_{t,q-1} - \mathbf{e}_{q,k}\|_2^2, \qquad \mathbf{r}_{t,q} = \mathbf{r}_{t,q-1} - \mathbf{e}_{q,a_{t,q}}, \\
    \hat{\mathbf{z}}_t &= \mathbf{z}_t + \operatorname{sg}\!\left[\sum_{q=1}^{Q}\mathbf{e}_{q,a_{t,q}} - \mathbf{z}_t\right], \qquad \mathbb{E}\!\left[\|\mathbf{r}_{t,q}\|_2^2\right] \le \mathbb{E}\!\left[\|\mathbf{r}_{t,q-1}\|_2^2\right].
    \end{aligned} \tag{21-10}$$

2. **Multi-stream delay-pattern joint probability and lookahead cost**: With codebook-$q$ delay offset $\Delta_q \in \mathbb{Z}_{\ge 0}$, total rollout steps equal $T + \max_q \Delta_q$ and first-frame full-codebook lookahead equals $\max_q \Delta_q / f_r$:

    $$P(\mathbf{a}_{1:T,1:Q}) = \prod_{s=1}^{T + \Delta_{\max}} \prod_{q=1}^{Q} P\!\left(a_{s-\Delta_q,\, q} \,\Big|\, \{a_{s'-\Delta_{q'},\, q'} : s' < s\}\right) \tag{21-11}$$

3. **GQA attention, 1D RoPE relative-shift invariance, and KV-cache byte ledger**: With frequencies $\theta_j = \theta_{\mathrm{base}}^{-2(j-1)/d_k}$, text-only 3D TMRoPE at $(t,t,t)$ reduces identically to 1D RoPE:

    $$\begin{aligned}
    \mathbf{R}(\theta_j m)^\top \mathbf{R}(\theta_j n) &= \mathbf{R}\!\bigl(\theta_j(n - m)\bigr), \\
    \mathrm{VRAM}_{\mathrm{KV}} &= 2 \cdot L_{\mathrm{lyr}} \cdot B \cdot n_{\mathrm{kv}} \cdot T \cdot d_k \cdot \frac{b_{\mathrm{kv}}}{8}\ \mathrm{bytes}.
    \end{aligned} \tag{21-12}$$

<a name="sec-21-4-3"></a>

### 21.4.3 Card 3: CTC/RNN-T Alignment, OT-CFM Flow Matching, and Audio Reinforcement Learning

1. **CTC path-collapsing likelihood and exact logit gradient**: Over expanded target sequence $\mathbf{y}' = (\varnothing, y_1, \varnothing, \dots, y_U, \varnothing)$, forward–backward summation yields total likelihood and exact gradients:

    $$P(\mathbf{y}\mid \mathbf{X}) = \sum_{\boldsymbol{\pi}\in \mathcal{B}^{-1}(\mathbf{y})} \prod_{t=1}^{T} p_{t,\pi_t}, \qquad \frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{t,k}} = p_{t,k} - \frac{1}{P(\mathbf{y}\mid \mathbf{X})}\sum_{s:\, y'_s = k} \alpha_t(s)\,\beta_t(s) \tag{21-13}$$

    Here $\beta_t(s)$ follows Chapter 4's **exclusive** backward convention, excluding the step-$t$ emission $p_{t,y'_s}$ (Graves' inclusive convention divides the sum term by $p_{t,k}$).

2. **OT-CFM straight-line flow matching and Dual-CFG**: Under Rule `N2`'s default direction, flow time $\tau \in [0, 1]$ transports Gaussian noise $\mathbf{x}_0$ linearly to target data $\mathbf{x}_1$:

    $$\begin{aligned}
    \mathcal{L}_{\mathrm{CFM}}(\theta) &= \mathbb{E}_{\tau,\mathbf{x}_0,\mathbf{x}_1}\!\left[\big\|\mathbf{v}_\theta(\mathbf{x}_\tau,\tau,\mathbf{c}) - (\mathbf{x}_1 - \mathbf{x}_0)\big\|_2^2\right], \\
    \tilde{\mathbf{v}} &= \mathbf{v}(\varnothing,\varnothing) + w_1\bigl(\mathbf{v}(\mathbf{c}_1,\varnothing) - \mathbf{v}(\varnothing,\varnothing)\bigr) + w_2\bigl(\mathbf{v}(\mathbf{c}_1,\mathbf{c}_2) - \mathbf{v}(\mathbf{c}_1,\varnothing)\bigr).
    \end{aligned} \tag{21-14}$$

    **Absorbing-mask discrete diffusion (MDLM) ELBO (Rule `N2` reverse-time conversion)**: Reversing OT-CFM's axis, Chapter 17 §17.3 and Appendix C Eq. `(23-20)` uniformly use forward masking time $\tau_{\mathrm{mask}} = 1 - \tau \in [0, 1]$ ($0$ clean $\to 1$ fully masked, opposite to OT-CFM's $\tau$) transporting clean discrete tokens $\mathbf{x}_0$ toward `[M]`, giving the continuous-time variational bound:

    $$-\ln p_\theta(\mathbf{x}_0) \le \int_0^1 \frac{-\bar{\alpha}'_{\tau_{\mathrm{mask}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}}\,\mathbb{E}_{q(\mathbf{x}_{\tau_{\mathrm{mask}}}\mid \mathbf{x}_0)}\!\left[\sum_{i:\, x_{\tau_{\mathrm{mask}},i}=\mathrm{[M]}} -\ln p_\theta(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}})\right]\mathrm{d}\tau_{\mathrm{mask}}.$$

3. **Core objectives for DPO, GRPO, GSPO, and DiffRO** (full proofs in Appendix C §23.1):

    $$\begin{aligned}
    \mathcal{L}_{\mathrm{DPO}}(\theta) &= -\mathbb{E}\!\left[\ln \sigma\!\left(\beta_{\mathrm{DPO}}\ln\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)} - \beta_{\mathrm{DPO}}\ln\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right)\right], \\
    \hat{A}_j &= \frac{r_j - \mu_R}{\sigma_R + \delta}, \qquad s_j(\theta) = \left(\frac{\pi_\theta(y_j\mid x)}{\pi_{\mathrm{old}}(y_j\mid x)}\right)^{1/|y_j|}, \\
    \frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial z_{t,k}} &= \frac{1}{T_g}\,\tilde{y}_{t,k}\!\left(\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial \tilde{y}_{t,k}} - \sum_{v=1}^{V}\tilde{y}_{t,v}\,\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial \tilde{y}_{t,v}}\right).
    \end{aligned} \tag{21-15}$$

The last line of Eq. `(21-15)` differentiates the loss at the soft output. The straight-through variant evaluates that derivative at the hard one-hot output and uses the same soft Jacobian. See Appendix C §23.1.6 for a bias counterexample.

<a name="sec-21-4-4"></a>

### 21.4.4 Card 4: Streaming Serving, Heterogeneous Quantization, Queueing Latency, and Evaluation Protocols

1. **Roofline arithmetic intensity and HBM-bandwidth concurrency ceiling**: With ridge point $I^* = P_{\max}/B_{\mathrm{HBM}}$, bit widths $b_w, b_a$ (converted to bytes via $b_w/8,\ b_a/8$), and context length $S$ per stream at frame rate $f_r$:

    $$\begin{aligned}
    I(M, d_{\mathrm{in}}, d_{\mathrm{out}}) &= \frac{2}{\dfrac{b_w / 8}{M} + \dfrac{b_a}{8}\!\left(\dfrac{1}{d_{\mathrm{in}}} + \dfrac{1}{d_{\mathrm{out}}}\right)} \\
    &= \frac{16}{\dfrac{b_w}{M} + b_a\!\left(\dfrac{1}{d_{\mathrm{in}}} + \dfrac{1}{d_{\mathrm{out}}}\right)}, \\
    C_{\max} &= \left\lfloor \frac{\dfrac{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}}{f_r} - W_{\mathrm{bytes}}}{S \cdot K_{\mathrm{tok}}} \right\rfloor
    \end{aligned} \tag{21-16}$$

    Here $M$ is the batched token count per step, $d_{\mathrm{in}}$ and $d_{\mathrm{out}}$ are linear layer input/output dimensions, $\eta_{\mathrm{bw}}$ is achieved HBM bandwidth efficiency, $W_{\mathrm{bytes}}$ is total model weight footprint in bytes, and $K_{\mathrm{tok}} = 2 L_{\mathrm{lyr}} n_{\mathrm{kv}} d_k (b_{\mathrm{kv}}/8)$ is per-token KV-cache bytes.

2. **Second-order Hessian quantization bound, KKT optimal bit allocation, and Kingman queueing delay** (full proofs in Appendix C §23.5–§23.6):

    $$\begin{aligned}
    \mathbb{E}[\Delta\mathcal{L}_l] &\approx \frac{\Delta_l^2}{24}\operatorname{Tr}(\mathbf{H}_l), \qquad
    B_l^* = \bar{B} + \frac{1}{2}\log_2\!\left(\frac{\rho_l}{\prod_m \rho_m^{N_m / N_{\mathrm{tot}}}}\right), \\
    W_q^{\mathrm{Kingman}} &\approx \frac{\rho_{\mathrm{util}}}{1 - \rho_{\mathrm{util}}}\cdot\frac{c_a^2 + c_s^2}{2}\cdot\mathbb{E}[S].
    \end{aligned} \tag{21-17}$$

3. **Core audio evaluation definitions and PSD-safe FAD**: Keep original-reference `SIM-o` separate from reconstructed-reference `SIM-r`, and clip tiny negative eigenvalues $\lambda_k^+ = \max(\lambda_k, 0)$ after symmetric eigendecomposition:

    $$\begin{aligned}
    \mathrm{WER} &= \frac{N_S + N_D + N_I}{N_{\mathrm{ref}}}, \qquad \mathrm{SIM\text{-}o} = \frac{\mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{orig}}}{\|\mathbf{e}_{\mathrm{gen}}\|_2 \|\mathbf{e}_{\mathrm{orig}}\|_2}, \\
    \mathrm{FAD}_{\mathrm{PSD}} &= \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g) - 2\sum_{k=1}^{d}\sqrt{\lambda_k^+\!\left(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}\right)}.
    \end{aligned} \tag{21-18}$$

---

<a name="sec-21-5"></a>

## 21.5 Fifteen Numerical and Convention Trap Re-Calculations (E21-01–E21-15)

When translating textbook equations into production code, the costliest incidents rarely stem from poor algorithm choice. Far more often, they come from **half-precision overflow, silence underflow, scale mismatch, wrong tensor reshapes, sign inversions, and inconsistent evaluation rules**.

This section examines 15 recurring real-world traps across omni-modal and speech engineering. Each exercise pairs the flawed baseline against the canonical fix with exact reproducible numbers verified by [`verify_appendix_a.py`](../codes/chapters/appendix_a/verify_appendix_a.py).

![Figure 83: Error magnitude comparison across fifteen recurring audio and omni numerical/convention traps](../figures_en/fig83_appa_numerical_traps_error.png)

**How to Read Figure 83 in Three Steps**:

1. **Survey the three-color bar overview in Panel `(a)`**: The x-axis plots a relative harm index while each bar annotates the concrete physical or numerical failure magnitude. Rust-red Group 1 (`E21-01–05`) hits front-ends, quantization, and tensor memory (`NaN Crash`, `Grad` $10^{12}$, `68.4% Dead Codes`, `-2.2 dB`); gold Group 2 (`E21-06–10`) hits flow matching, RTF, units, and `SIM` (`2× Chord Rebound 7.21`, `10 s lag: 2500 ms`); navy Group 3 (`E21-11–15`) hits CTC, causal convs, RoPE, GQA, and WER (up to a `100 pp Phantom Swing`).
2. **Backlog in panel (b).** Exercise `E21-08` adds `80 ms` of audio per hop. Dividing `100 ms` of work by the `320 ms` window gives a misleading `0.31`. Actual RTF is `1.25`, so the red line accumulates $125\times(100-80)=2500\ \mathrm{ms}$ over `10 s`. With an initially empty queue and fixed `64.8 ms` service time, RTF is `0.81`. The dashed teal line stays at zero backlog with `15.2 ms` spare per hop.
3. **Zoom into the top-left inset bar chart inside Panel `(b)` (`E21-04 Even-L FSQ Dead`)**: Skipping pre-shift in even-level FSQ drops only $1/4$ of levels in `1D`, yet dead-code rates compound as $1 - (3/4)^D$ from `1D` to `6D`, reaching the red-highlighted **`68.4%`** already at `4D`.

Because Appendix A is an **on-demand reference manual**, these 15 convention-audit cards (retaining stable anchors `E21-01`–`E21-15` with collapsible hints and answers) are indexed for **targeted lookup** when porting external repos or auditing leaderboards rather than sequential cover-to-cover drilling (for theorem-proof exercises, see [Appendix C](23_appendix-advanced-math.md)); run `.venv/bin/python -m codes.chapters.appendix_a.verify_appendix_a --lang en` to verify all 15 cards in one pass:

| Tier | Exercise IDs | Core Triage Topics & Cross-Chapter Spiral Links |
|---|---|---|
| **`[T1 Warmup]` Warmup Intuition** | [E21-01](#e21-01), [E21-09](#e21-09), [E21-11](#e21-11), [E21-15](#e21-15) | Half-precision overflow, `GiB/GB` & `kbps`, CTC order, WER normalization (back-links `E04-01` / `E15-01`) |
| **`[T2 Derive]` Hand Derivation** | [E21-04](#e21-04), [E21-06](#e21-06), [E21-07](#e21-07), [E21-08](#e21-08), [E21-10](#e21-10), [E21-12](#e21-12) | Even FSQ dead codes, OT-CFM sign, CFG map, hop RTF (back-links `E15-09`), `SIM-o/r`, causal convs |
| **`[T3 Lab]` Coding Experiment** | [E21-02](#e21-02), [E21-03](#e21-03), [E21-05](#e21-05), [E21-14](#e21-14) | Log-Mel silence gradient, HTK vs. Slaney, `(B,Q,T)` `reshape` negative SNR, GQA `tile` corruption |
| **`[T4 System]` System Design** | [E21-13](#e21-13) | Long-context RoPE base mismatch and high-frequency phase decoherence |

<a name="sec-21-5-1"></a>

### 21.5.1 Front-End Numerical Stability, Quantization, and Tensor Axis Traps (E21-01–E21-05)

<a id="e21-01"></a>

#### E21-01: `[T1 Warmup]` Half-Precision Softmax Exponential Overflow and Log-Sum-Exp Stabilization

**Problem**: Take baseline logits $\mathbf{z} = [2.0, 1.0, 0.0]^\top$, shifted during mixed-precision residual accumulation to $\mathbf{z} + 100$ (`float16`) and $\mathbf{z} + 1000$ (`float64`). Given that the largest finite `float16` value is $65{,}504$, find the `float16` exponential overflow threshold, explain why naive $\exp(z_i)/\sum_j \exp(z_j)$ fails on both shifted inputs, and compute the max-shifted stabilized probabilities and errors.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: The `float16` exponential ceiling is simply $\ln 65504$; Softmax is strictly shift-invariant, so $\exp(z_i - m)/\sum_j \exp(z_j - m)$ matches the original expression identically.
- **Common Pitfall**: Assuming switching to `bfloat16` eliminates the need for max subtraction—even though `bfloat16` shares `float32`'s exponent range, unshifted exponentiation still suffers severe underflow or precision collapse on large logits.

</details>

<details>
<summary>🔑 Key Step</summary>

The safe exponential ceiling in `float16` is only $\ln 65504 \approx 11.0899$ (and $\approx 709.78$ in `float64`). Consequently, naive exponentiation overflows to $+\infty$ on both $\mathbf{z} + 100$ (`float16`) and $\mathbf{z} + 1000$ (`float64`), producing `inf / inf = NaN` in both precisions.

</details>

<details>
<summary>✅ Final Answer</summary>

Subtracting $m = \max_j z_j$ before exponentiation and accumulating in `float32/float64` exploits Softmax shift invariance:

$$
\mathrm{softmax}(\mathbf{z})_i = \frac{e^{z_i - m}}{\sum_j e^{z_j - m}} = \frac{[e^0, e^{-1}, e^{-2}]_i}{1 + e^{-1} + e^{-2}} \approx [0.665241,\; 0.244728,\; 0.090031].
$$

Both `float16` and `float64` shifted inputs recover the reference probabilities with $0.0$ maximum error. Production Softmax and cross-entropy kernels must always embed max-subtraction with high-precision accumulation.

Likewise, two-step FP32 $\ln(\mathrm{softmax}(z)_i)$ underflows $e^{z_i - m}$ to zero once $z_i - m < -87.34$ ($\ln 2^{-126}$ normal floor / FTZ flush) or $-103.97$ (rounds to exact `0` at $\ln 2^{-150}$, past the smallest subnormal $\ln 2^{-149} \approx -103.28$), yielding $\ln 0 = -\infty$. Cross-entropy must therefore use the fused identity $\operatorname{log\_softmax}(z)_i = (z_i - m) - \ln\sum_j e^{z_j - m}$ to remain exact in FP32.

```python
# ❌ Bug: naive exp() overflows above 11.09 in float16 -> inf / inf = NaN
probs_bad = np.exp(z_fp16) / np.sum(np.exp(z_fp16))
# ✅ Fix: upcast and subtract row max; shift-invariant with 0.0 error
z64 = z_fp16.astype(np.float64); ex = np.exp(z64 - z64.max(axis=-1, keepdims=True))
probs_ok = ex / ex.sum(axis=-1, keepdims=True)
```

</details>

<a id="e21-02"></a>

#### E21-02: `[T3 Lab]` Log-Mel Silence Underflow, Dynamic-Range Distortion, and Gradient Explosion

**Problem**: Consider a Mel frame energy sequence $\mathbf{E} = [1.0, 0.25, 10^{-4}, 0.0]$ whose last frame is exact digital silence. Compare three front ends: (a) bare $\ln E$; (b) additive $\ln(E + 10^{-12})$; and (c) floor clamping $\ln\max(E, 10^{-5})$. Evaluate silence values, dynamic range, derivative at $E = 0$, and the resulting $L_2$ CMVN shift across the three active speech frames.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Evaluate $\frac{\mathrm{d}}{\mathrm{d}E}\ln(E + \varepsilon) = \frac{1}{E + \varepsilon}$ at $E = 0$, and compare it with the zero derivative of piecewise $\ln\max(E, 10^{-5})$ inside the clamped silence zone $E < 10^{-5}$.
- **Common Pitfall**: Thinking a smaller additive $\varepsilon$ (like $10^{-12}$) is more accurate—smaller $\varepsilon$ drives silence deeper negative, skewing utterance CMVN stats harder while blowing backprop gradients up to $1/\varepsilon$.

</details>

<details>
<summary>🔑 Key Step</summary>

Bare $\ln 0$ immediately emits $-\infty$ and corrupts downstream tensors. Comparing the two finite guards reveals a sharp numerical gap:

| Stabilization Guard | Silence Floor Value | Dynamic Range | Gradient at $E=0$ | Practical Impact |
|---|---|---|---|---|
| Additive $\ln(E + 10^{-12})$ | $-27.6310\ \mathrm{nats}$ | $27.6310\ \mathrm{nats}$ | $1.0 \times 10^{12}$ | Skews utterance stats; backprop gradient spikes |
| Clamp $\ln\max(E, 10^{-5})$ | $-11.5129\ \mathrm{nats}$ | $11.5129\ \mathrm{nats}$ | $0.0$ | Ratio of finite log ranges $\approx 2.4\times$; zero dead-zone gradient |

</details>

<details>
<summary>✅ Final Answer</summary>

The extreme $-27.6310\ \mathrm{nats}$ outlier pulls per-utterance CMVN statistics so hard that active speech frames shift by $0.825242$ in $L_2$ norm. Acoustic front ends should enforce explicit energy floor clamping (such as $10^{-5}$) to bound feature scale and silence gradients cleanly.

```python
# ❌ Bug: log(0) emits -inf; +1e-12 explodes silence gradient to 1e12 and skews CMVN
log_bad = np.log(mel_energy + 1e-12)
# ✅ Fix: clamp floor at 1e-5; tightens dynamic range with zero dead-zone gradient
log_ok = np.log(np.maximum(mel_energy, 1e-5))
```

</details>

<a id="e21-03"></a>

#### E21-03: `[T3 Lab]` HTK vs. Slaney Mel-Filterbank Mismatch Across Pretrained Encoders

**Problem**: At $f_s = 16\ \mathrm{kHz}$, $N_{\mathrm{fft}} = 512$, and $B_{\mathrm{mel}} = 80$, compute HTK and Slaney (Whisper default, with area normalization $2 / (f_r - f_l)$) Log-Mel spectra on one voiced frame ($f_0 = 140\ \mathrm{Hz}$) containing three formants at $700$, $1{,}200$, and $2{,}500\ \mathrm{Hz}$. Report bin 10's center-frequency shift, peak center difference and bin index, $F_1$ peak bin shift, and Log-Mel MAE.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Under Eq. `(21-1)`, HTK compresses logarithmically across the full band, whereas Slaney spaces bins linearly below $1\ \mathrm{kHz}$ and adds triangular area normalization—shifting both bin centers and overall amplitude baseline.
- **Common Pitfall**: Checking only `n_mels = 80` and `n_fft = 512` while overlooking `htk=False` and `norm="slaney"` defaults between feature libraries.

</details>

<details>
<summary>🔑 Key Step</summary>

HTK follows $2595\log_{10}(1 + f / 700)$ across the entire band, whereas Slaney spaces bins linearly below $1\ \mathrm{kHz}$, logarithmically above $1\ \mathrm{kHz}$, and scales triangles by inverse bandwidth. Evaluating both on the identical voiced frame yields:

- **Center-frequency shift**: Bin 10 jumps from $285.65\ \mathrm{Hz}$ (HTK) to $409.63\ \mathrm{Hz}$ (Slaney); maximum discrepancy reaches $262.15\ \mathrm{Hz}$ at bin 63.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Spectral mismatch**: The $700\ \mathrm{Hz}$ $F_1$ peak shifts from bin $21$ (HTK) to bin $18$ (Slaney), and area normalization drives full-spectrum Log-Mel MAE to $3.4452\ \mathrm{nats}$.

</details>

<a id="e21-04"></a>

#### E21-04: `[T2 Derive]` ★ 68.36% Dead-Code Trap from Naive Rounding in Even-Level FSQ

**Problem**: Implement even-level Finite Scalar Quantization ($L = 4$, half-width $h = 1.5$) over $z \in [-6, 6]$ using four variants: (a) rounding $1.5\tanh(z)$ directly; (b) rounding $2.0\tanh(z)$; (c) pre-shift rounding $\operatorname{round}(1.5\tanh(z) + 1.5) - 1.5$; and (d) Mentzer offset $\psi = \operatorname{atanh}(0.5 / \tilde{h})$. Compute active level counts, 4D `[4, 4, 4, 4]` dead-code percentage for (a), symmetric mean error for (c), and output at $z = 0$ for (d).

<details>
<summary>💡 Hint</summary>

- **Key Hook**: For finite real $z$, $\tanh(z)$ lies strictly in $(-1,1)$, so $1.5\tanh(z)$ never reaches $\pm1.5$. The fraction of reachable codes falls from $3/4$ in one dimension to $(3/4)^D$ in $D$ dimensions. See the **Figure 83(b)** inset and [Chapter 3 §3.2.4](03_neural-codecs-tokenizers.md#sec-3-2-4).
- **Common Pitfall**: Changing the multiplier casually to $L/2 = 2.0$ to "recover" 4 levels—rounding on $(-2, +2)$ emits 5 integers and causes out-of-bounds codebook index crashes.

</details>

<details>
<summary>🔑 Key Step</summary>

Because $\tanh(z) \in (-1, +1)$ strictly, $1.5\tanh(z)$ never hits $\pm 1.5$ with positive measure, so direct rounding reaches only $\{-1, 0, +1\}$ ($3$ levels). In a 4D codebook, active states shrink from $4^4 = 256$ to $3^4 = 81$, leaving

$$
R_{\mathrm{dead}} = \left(1 - \frac{3^4}{4^4}\right)\times 100\% = \frac{175}{256}\times 100\% = 68.3594\%
$$

</details>

<details>
<summary>✅ Final Answer</summary>

of codes permanently dead. Scaling by $L / 2 = 2.0$ instead emits $5$ levels $\{-2, -1, 0, +1, +2\}$, causing out-of-bounds index errors. Both pre-shift rounding and Mentzer's offset cover all $4$ levels cleanly: pre-shift attains $0.0$ symmetric mean error over $\{-1.5, -0.5, +0.5, +1.5\}$, while Mentzer maps $z = 0$ cleanly to $0.0$ away from half-integer tie boundaries.

```python
# ❌ Bug: rounding (-1.5, +1.5) hits only {-1, 0, +1} -> 68.36% dead codes in 4D
q_bad = np.round(1.5 * np.tanh(z))
# ✅ Fix: pre-shift by half-width h=1.5 into (0, 3) before rounding -> all 4 levels active
q_ok = np.clip(np.round(1.5 * np.tanh(z) + 1.5), 0, 3) - 1.5
```

</details>

<a id="e21-05"></a>

#### E21-05: `[T3 Lab]` Silent Negative SNR from Using `reshape` Between `(B, Q, T)` and `(B, T, Q)`

**Problem**: An `EnCodec / Mimi`-style discrete code tensor has shape $(B, Q, T) = (2, 8, 8)$ with $Q = 8$ geometrically decaying RVQ codebooks (scale $0.65^q$), while the downstream decoder expects time-first layout $(B, T, Q)$. Compare misusing `reshape(2, 8, 8)` against proper axis transposition (`swapaxes` / `transpose`) on token mismatch rate, reconstructed feature SNR, and round-trip error.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Recall the $2\times 2$ walkthrough in §21.2.1—`reshape` rewrites shape metadata without permuting strides, so when $Q = T$ it packs semantic tokens from separate frames into one frame's RVQ layers.
- **Common Pitfall**: Writing unit tests with square shapes ($Q = 8, T = 8$) that assert only `.shape == (2, 8, 8)`—shape assertions miss silent transposition bugs completely; test non-square shapes ($Q = 8, T = 13$) and element values.

</details>

<details>
<summary>🔑 Key Step</summary>

Because $Q = T = 8$ forms a square inner slice, `reshape(2, 8, 8)` passes shape validation silently without raising an exception, yet reads row-major memory across mismatched time frames and quantizer depths.

</details>

<details>
<summary>✅ Final Answer</summary>

Measurements show that `reshape` scrambles $82.81\%$ of token coordinates and collapses decoded feature SNR to $-2.2324\ \mathrm{dB}$ (error power exceeds signal power). Replacing `reshape` with `swapaxes(1, 2)` or `transpose(0, 2, 1)` restores exact $0.0$ reconstruction error. Always transpose explicitly and unit-test axis bridges using non-square shapes ($Q \ne T$; see the 2×2 slice in §21.2.1).

```python
# ❌ Bug: when Q==T, reshape passes silently yet scrambles 82.81% tokens (-2.23 dB SNR)
codes_bad = codes_bqt.reshape(B, T, Q)
# ✅ Fix: explicitly swap Q and T axes -> exact 0.0 reconstruction error
codes_ok = np.swapaxes(codes_bqt, 1, 2)  # equivalent to np.transpose(codes_bqt, (0, 2, 1))
```

</details>

<a name="sec-21-5-2"></a>

### 21.5.2 Flow Direction, CFG, Real-Time Factor, Unit, and Speaker Metric Traps (E21-06–E21-10)

<a id="e21-06"></a>

#### E21-06: `[T2 Derive]` ★ Velocity Sign Inversion Between OT-CFM $\tau:0\to 1$ and DDPM $t:1\to 0$

**Problem**: Start from 2D noise $\mathbf{x}_0 = [-1.0, 0.5]^\top$ targeting data $\mathbf{x}_1 = [2.0, -1.5]^\top$ over $4$ Euler steps ($\Delta \tau = 0.25$). Using Eq. `(21-3)`, compare: (a) forward integration with $\mathbf{v}_{\mathrm{OT}} = \mathbf{x}_1 - \mathbf{x}_0$; (b) reverse subtraction of $\mathbf{v}_{\mathrm{rev}} = \mathbf{x}_0 - \mathbf{x}_1$; and (c) feeding $\mathbf{v}_{\mathrm{rev}}$ into a forward `+ dt * v` loop. Find terminal endpoints and Euclidean errors.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Four Euler steps of $\Delta\tau = 0.25$ on a constant field simply add the full velocity vector to $\mathbf{x}_0$; adding the negated velocity reflects the destination symmetrically across $\mathbf{x}_0$.
- **Common Pitfall**: Guessing that flipping the sign merely "walks back to $\mathbf{x}_0$"—starting at $\mathbf{x}_0$ and adding $\mathbf{x}_0 - \mathbf{x}_1$ shoots out to the mirrored point $2\mathbf{x}_0 - \mathbf{x}_1$, a full $2\times$ chord length away from $\mathbf{x}_1$.

</details>

<details>
<summary>🔑 Key Step</summary>

The true chord vector is $\mathbf{x}_1 - \mathbf{x}_0 = [3.0, -2.0]^\top$ with Euclidean length $\sqrt{3^2 + (-2)^2} = \sqrt{13} \approx 3.6056$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Canonical paths (a) and (b)**: Adding $\Delta\tau(\mathbf{x}_1 - \mathbf{x}_0)$ forward or subtracting $\Delta\tau(\mathbf{x}_0 - \mathbf{x}_1)$ backward lands exactly on $\mathbf{x}_1 = [2.0, -1.5]^\top$ with $0.0$ error.
- **Sign-flip bug (c)**: Adding $\mathbf{v}_{\mathrm{rev}}$ forward pushes the trajectory to the mirrored opposite point

$$
\mathbf{x}_{\mathrm{flip}} = \mathbf{x}_0 + (\mathbf{x}_0 - \mathbf{x}_1) = 2\mathbf{x}_0 - \mathbf{x}_1 = [-4.0,\; 2.5]^\top.
$$

The resulting terminal error is $\|\mathbf{x}_{\mathrm{flip}} - \mathbf{x}_1\|_2 = 2\sqrt{13} \approx 7.211103$—exactly twice the chord length. Always lock time direction and velocity sign when bridging OT-CFM and DDPM repositories.

```python
# ❌ Bug: adding reverse velocity v_rev = x0 - x1 in a +dt loop overshoots by 2x chord
x_bad = x_bad + dt * v_rev
# ✅ Fix: forward OT-CFM adds (x1 - x0); negate when using reverse-time v_rev
x_ok = x_ok - dt * v_rev  # identical to x_ok + dt * v_otcfm
```

</details>

<a id="e21-07"></a>

#### E21-07: `[T2 Derive]` ★ Accidental Over-Guidance from Mixing CFG Form A ($w$) and Form B ($\alpha = w - 1$)

**Problem**: Given unconditional velocity $\mathbf{v}_u = [0.4, -0.2]^\top$, conditional velocity $\mathbf{v}_c = [1.6, 0.8]^\top$, and target guidance $w_{\mathrm{cfg}} = 3.0$, compare Form A ($\mathbf{v}_u + w(\mathbf{v}_c - \mathbf{v}_u)$) against Form B ($\mathbf{v}_c + \alpha(\mathbf{v}_c - \mathbf{v}_u)$). Verify equivalence via Eq. `(21-4)`, then compute effective guidance and $L_2$ velocity error when passing $3.0$ or $1.0$ raw into Form B.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Rewrite $\mathbf{v}_c = \mathbf{v}_u + (\mathbf{v}_c - \mathbf{v}_u)$ inside Form B to obtain $\mathbf{v}_u + (\alpha + 1)(\mathbf{v}_c - \mathbf{v}_u)$, immediately revealing $w_{\mathrm{eff}} = \alpha + 1$.
- **Common Pitfall**: Setting guidance to `1.0` out of habit to disable CFG in an ablation—`1.0` turns off guidance in Form A, whereas Form B requires `0.0`.

</details>

<details>
<summary>🔑 Key Step</summary>

The guidance difference vector $\Delta \mathbf{v} = \mathbf{v}_c - \mathbf{v}_u = [1.2, 1.0]^\top$ has Euclidean norm $\|\Delta\mathbf{v}\|_2 = \sqrt{2.44} \approx 1.562050$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Converted Form B**: Setting $\alpha = w - 1 = 2.0$ via Eq. `(21-4)` matches Form A at $[4.0, 2.8]^\top$ (norm $4.882622$) to machine precision ($8.88 \times 10^{-16}$).
- **Raw pass of $3.0$**: Form B secretly enforces $w_{\mathrm{eff}} = 4.0$, inflating the velocity norm to $6.440497$ with $L_2$ error $1.562050$ and risking vocoder high-frequency clipping.
- **Misconfigured unguided pass**: Passing $1.0$ to Form B expecting no guidance secretly applies $2\times$ guidance, producing the exact same $1.562050$ error. Always verify whether unguided inference corresponds to $1$ or $0$ before porting hyperparameters.

```python
# ❌ Bug: passing Form A weight w=3.0 raw into Form B secretly applies w_eff=4.0
v_bad = v_c + w_target * (v_c - v_u)
# ✅ Fix: convert alpha = w - 1 via Eq. (20-4) -> matches Form A to 8.88e-16
v_ok = v_c + (w_target - 1.0) * (v_c - v_u)
```

</details>

<a id="e21-08"></a>

#### E21-08: `[T2 Derive]` Dividing Streaming RTF by Overlapping Window Length Instead of Hop Duration

**Problem**: A streaming speech processor uses an overlapping window $D_{\mathrm{win}} = 320\ \mathrm{ms}$, hop $D_{\mathrm{hop}} = 80\ \mathrm{ms}$, and measured step compute time $T_{\mathrm{comp}} = 100\ \mathrm{ms}$ (spiral back-link: paired with Chapter 15 `E15-09` Red Line 3). Compare erroneous window-normalized $\mathrm{RTF}_{\mathrm{win}}$ against canonical hop-normalized $\mathrm{RTF}_{\mathrm{hop}}$ (Eq. `(21-5)`), report both $\mathrm{RTFx}$ speeds, and compute the backlog accrued over $T_{\mathrm{stream}} = 10\ \mathrm{s}$.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Picture a conveyor belt delivering one new audio chunk every $80\ \mathrm{ms}$; spending $100\ \mathrm{ms}$ per chunk incurs $20\ \mathrm{ms}$ of net debt on each of the $10{,}000 / 80 = 125$ steps in 10 seconds.
- **Common Pitfall**: Trusting $\mathrm{RTF}_{\mathrm{win}} = 0.3125 < 1$ as "3.2× faster than real time" while forgetting that adjacent overlapping windows share $240\ \mathrm{ms}$ of old audio rather than advancing $320\ \mathrm{ms}$ of fresh speech (see **Figure 83(b)**).

</details>

<details>
<summary>🔑 Key Step</summary>

Dividing compute time by window length fabricates an illusory real-time margin:

$$
\mathrm{RTF}_{\mathrm{win}} = \frac{100}{320} = 0.3125 \quad (\mathrm{RTFx}_{\mathrm{win}} = 3.20).
$$

</details>

<details>
<summary>✅ Final Answer</summary>

Because new audio arrives every $80\ \mathrm{ms}$, Eq. `(21-5)` reveals that the true hop-normalized load exceeds real time:

$$
\mathrm{RTF}_{\mathrm{hop}} = \frac{100}{80} = 1.2500 > 1 \quad (\mathrm{RTFx}_{\mathrm{hop}} = 0.80).
$$

Each hop accrues $20\ \mathrm{ms}$ of compute debt; across $10\ \mathrm{s}$ ($125$ hops), unrecoverable queue lag grows to

$$
L_{\mathrm{queue}}(10\ \mathrm{s}) = (1.25 - 1.0) \times 10{,}000 = 2{,}500.0\ \mathrm{ms}.
$$

Streaming pipelines must always normalize RTF by incremental hop duration rather than overlapping window span.

```python
# ❌ Bug: dividing by 320 ms overlapping window fabricates RTF=0.3125 (fake 3.2x RT)
rtf_bad = t_comp_ms / d_win_ms
# ✅ Fix: dividing by 80 ms new hop exposes true RTF=1.25 > 1 (2500 ms lag in 10 s)
rtf_ok = t_comp_ms / d_hop_ms
```

</details>

<a id="e21-09"></a>

#### E21-09: `[T1 Warmup]` Binary `MiB/GiB` vs. Decimal `MB/GB` Memory and Bitrate Accounting Errors

**Problem**: (1) Using Eq. `(21-6)`, compute percentage premiums of `GiB` over `GB` and `MiB` over `MB`. Convert $24.5\ \mathrm{GB}$ into `GiB`, then compute the decimal `GB` footprint and OOM deficit (in `MiB`) when allocating $23.0\ \mathrm{GiB}$ inside a decimal $24\ \mathrm{GB}$ memory pool. (2) Convert `Mimi`'s $1.1\ \mathrm{kbps}$ bitrate into true $\mathrm{B/s}$ and compute the error factor from mistaking it for $1.1\ \mathrm{KiB/s}$.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Keep two conversion constants sharp—$1\ \mathrm{GiB} = 1024^3 \approx 1.07374 \times 10^9\ \mathrm{B}$, while lowercase `b` in bitrates means bits and uppercase `B` means bytes ($1\ \mathrm{B} = 8\ \mathrm{b}$).
- **Common Pitfall**: Treating `k` in `kbps` as `1024` or forgetting to divide by `8` for bytes, inflating bandwidth and storage budgets by $8.192\times$.

</details>

<details>
<summary>🔑 Key Step</summary>

(1) Eq. `(21-6)` shows `GiB` exceeds `GB` by $7.3742\%$ and `MiB` exceeds `MB` by $4.8576\%$:

- $24.5\ \mathrm{GB}$ converts to only $24.5 \times 10^9 / 2^{30} \approx 22.8174\ \mathrm{GiB}$.
- Conversely, allocating $23.0\ \mathrm{GiB}$ consumes $23.0 \times 2^{30} / 10^9 \approx 24.6961\ \mathrm{GB}$, immediately triggering an OOM deficit of $(24 \times 10^9 - 23 \times 2^{30}) / 2^{20} \approx -663.82\ \mathrm{MiB}$ inside a $24\ \mathrm{GB}$ pool.

</details>

<details>
<summary>✅ Final Answer</summary>

(2) Audio bitrates follow decimal bits per second: $1.1\ \mathrm{kbps}$ equals $1.1 \times 1000 / 8 = 137.50\ \mathrm{B/s}$. Treating $1.1\ \mathrm{kbps}$ as $1.1\ \mathrm{KiB/s}$ ($1{,}126.4\ \mathrm{B/s}$) inflates network and storage budgets by exactly $8.192\times$.

</details>

<a id="e21-10"></a>

#### E21-10: `[T2 Derive]` ★ Inflated Speaker Similarity from Substituting `SIM-r` for `SIM-o`

**Problem**: In a 192-D unit speaker-embedding space, let the clean prompt embedding be unit vector $\mathbf{e}_o$, codec coloration be orthogonal drift $\alpha_{\mathrm{codec}} \mathbf{u}_c$ ($\alpha_{\mathrm{codec}} = 0.55$), and acoustic synthesis error be orthogonal drift $\beta_{\mathrm{syn}} \mathbf{u}_s$ ($\beta_{\mathrm{syn}} = 0.40$). With reconstructed prompt $\mathbf{e}_r \propto \mathbf{e}_o + \alpha_{\mathrm{codec}}\mathbf{u}_c$ and generated speech $\mathbf{e}_g \propto \mathbf{e}_o + \alpha_{\mathrm{codec}}\mathbf{u}_c + \beta_{\mathrm{syn}}\mathbf{u}_s$, derive and evaluate $\mathrm{SIM\text{-}o}$, $\mathrm{SIM\text{-}r}$, and the inflation gap.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Because $\mathbf{e}_o, \mathbf{u}_c, \mathbf{u}_s$ are mutually orthogonal unit vectors, vector norms come straight from Pythagoras and dot products keep only matching basis coefficients.
- **Common Pitfall**: Comparing one paper's `SIM = 0.94` directly against another's `0.83` without checking whether the first reported `SIM-r` (scoring against codec-reconstructed prompts), which turns shared codec distortion $\alpha_{\mathrm{codec}}^2$ into an unearned bonus.

</details>

<details>
<summary>🔑 Key Step</summary>

Mutual orthogonality of unit vectors $\mathbf{e}_o$, $\mathbf{u}_c$, and $\mathbf{u}_s$ yields exact closed-form cosine similarities:

$$
\mathrm{SIM\text{-}o} = \mathbf{e}_g^\top \mathbf{e}_o = \frac{1}{\sqrt{1 + \alpha_{\mathrm{codec}}^2 + \beta_{\mathrm{syn}}^2}} = \frac{1}{\sqrt{1 + 0.3025 + 0.16}} \approx 0.826898,
$$

$$
\mathrm{SIM\text{-}r} = \mathbf{e}_g^\top \mathbf{e}_r = \frac{1 + \alpha_{\mathrm{codec}}^2}{\sqrt{1 + \alpha_{\mathrm{codec}}^2}\sqrt{1 + \alpha_{\mathrm{codec}}^2 + \beta_{\mathrm{syn}}^2}} = \sqrt{1 + \alpha_{\mathrm{codec}}^2}\,\mathrm{SIM\text{-}o} \approx 0.943715.
$$

</details>

<details>
<summary>✅ Final Answer</summary>

Simulation matches theory to $3.33 \times 10^{-16}$. Because $\mathbf{e}_g$ and $\mathbf{e}_r$ share the same codec coloration $\alpha_{\mathrm{codec}}\mathbf{u}_c$, their dot product rewards shared distortion and inflates similarity by $+0.116817$. Voice-cloning evaluations must lock strictly on original-prompt $\mathrm{SIM\text{-}o}$.

</details>

<a name="sec-21-5-3"></a>

### 21.5.3 CTC Collapsing, Causal Convolution, RoPE Base, GQA Broadcast, and WER Normalization Traps (E21-11–E21-15)

<a id="e21-11"></a>

#### E21-11: `[T1 Warmup]` Reversed CTC Blank-Collapse Order Erasing All Double Letters

**Problem**: Evaluate four CTC frame paths (with underscore `_` denoting blank $\varnothing$): `["a","a","_"]`, `["a","_","a"]`, `["h","e","l","l","_","l","o"]`, and `["b","o","_","o","k"]`. Decode all four under canonical CTC mapping $\mathcal{B}$ (merge consecutive duplicates first, then strip blanks) versus reversed order (strip blanks first, then merge duplicates), counting corrupted outputs and explaining the failure.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Trace both steps by hand, focusing on the underscores in `l, l, _, l` and `o, _, o`—merging first lets the blank act as a wall separating identical consecutive letters.
- **Common Pitfall**: Treating CTC blank $\varnothing$ as an ordinary silence filler whose deletion order does not matter—its core structural role is delimiting double characters.

</details>

<details>
<summary>🔑 Key Step</summary>

Comparing both decoding orders across all four test paths shows immediate double-letter loss:

| Frame Alignment Path | Canonical (Merge, Then Strip) | Reversed (Strip, Then Merge) | Match? |
|---|---|---|---|
| `["a","a","_"]` | `"a"` | `"a"` | Pass |
| `["a","_","a"]` | `"aa"` | `"a"` | Fail (drops `a`) |
| `["h","e","l","l","_","l","o"]` | `"hello"` | `"helo"` | Fail (drops `l`) |
| `["b","o","_","o","k"]` | `"book"` | `"bok"` | Fail (drops `o`) |

</details>

<details>
<summary>✅ Final Answer</summary>

In CTC, the blank symbol $\varnothing$ explicitly separates consecutive identical tokens (`l_l`, `o_o`). Removing blanks first collapses separated duplicates together, corrupting $3$ of $4$ cases systematically. Custom CTC decoders must always deduplicate before blank removal.

```python
# ❌ Bug: stripping blanks first turns "book" ["b","o","_","o","k"] into "bok"
no_b = [x for x in path if x != "_"]
bad = "".join(c for i, c in enumerate(no_b) if i == 0 or c != no_b[i - 1])
# ✅ Fix: collapse consecutive repeats first, then strip blank "_"
dedup = [c for i, c in enumerate(path) if i == 0 or c != path[i - 1]]
ok = "".join(c for c in dedup if c != "_")
```

</details>

<a id="e21-12"></a>

#### E21-12: `[T2 Derive]` 7-Sample Future Leakage in Symmetric Same-Padded 1D Convolutions

**Problem**: Stack three dilated 1D convolutions with (kernel length, dilation) pairs $(3,1)$, $(3,2)$ and $(3,4)$. With seed `2026`, draw 40 standard normal inputs followed by three zero-mean Gaussian kernels with standard deviation $0.5$. Set $t_0=20$ and add a single impulse of $5.0$ at $t_0+1$ only. Use Eq. `(21-9)` to compare symmetric and causal left padding on lookahead, contaminated outputs through $t_0$ and peak leakage.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: A dilated conv layer with width $k_l$ and dilation $d_l$ needs total padding $(k_l - 1)d_l$; symmetric `same` padding splits that evenly left and right, so right lookahead adds linearly across layers.
- **Common Pitfall**: Enabling PyTorch `padding="same"` in a streaming audio encoder—it silently pulls future samples on the right, scoring well offline before breaking during frame-by-frame live inference.

</details>

<details>
<summary>🔑 Key Step</summary>

Under symmetric padding, each layer peeks $(k_l - 1)d_l / 2$ samples into the future, giving total right lookahead:

$$
L_{\mathrm{right}} = \frac{(3-1)\times 1}{2} + \frac{(3-1)\times 2}{2} + \frac{(3-1)\times 4}{2} = 1 + 2 + 4 = 7\ \mathrm{samples}.
$$

</details>

<details>
<summary>✅ Final Answer</summary>

With symmetric padding, the impulse affects $7$ outputs through $t_0$ with peak leakage $1.410685$. Adding $5.0$ at every sample from $t_0+1$ onward gives a sustained step that affects the same $7$ positions with peak leakage $5.450844$. Strict causal left padding in Eq. `(21-9)` gives zero leakage for both inputs.

```python
# ❌ Bug: symmetric padding peeks 7 future samples across 3 dilated conv layers
x_bad = np.pad(x, (pad // 2, pad // 2))
# ✅ Fix: strict causal left padding P_left = (k - 1) * d, right=0 -> 0.0 future leak
x_ok = np.pad(x, ((k - 1) * d, 0))
```

</details>

<a id="e21-13"></a>

#### E21-13: `[T4 System]` ★ Long-Context RoPE Base Mismatch and High-Frequency Phase Decoherence

**Problem**: In a 64-D attention head over $5\ \mathrm{min}$ of $25\ \mathrm{Hz}$ audio (query position $m = 4{,}000$), evaluate identical semantic vectors $\mathbf{q} = \mathbf{k}$. Use `q = np.random.default_rng(2026).normal(size=64) / 8` and `k = q.copy()`. Rotate adjacent coordinate pairs and take the unscaled dot product. (1) Compare long-context $\theta_{\mathrm{base}} = 10^6$ versus legacy $\theta_{\mathrm{base}} = 10^4$ at lags $1{,}024$ and $3{,}000$. (2) Compare the absolute differences in zero-lag dot products between positions $100$ and $500$ under matched vs. mixed bases ($\mathbf{q}$ at $10^6$, cached $\mathbf{k}$ at $10^4$).

<details>
<summary>💡 Hint</summary>

- **Key Hook**: RoPE angular frequencies follow $\omega_i = \theta_{\mathrm{base}}^{-2i/d}$; matching bases cancel absolute position $m$ leaving only relative lag $m - n$, whereas mismatched bases leave an uncanceled phase drift proportional to $m$.
- **Common pitfall.** Equality of the vectors alone does not determine the scores. Take the first coordinate vector. Its only active pair has angular frequency 1 for both bases, giving $\cos(3000)\approx-0.975682$ at lag 3,000. This input cannot detect a base mismatch.

</details>

<details>
<summary>🔑 Key Step</summary>

(1) Self-correlation scores at query position $m = 4{,}000$ reveal severe phase collapse under the legacy base:

| Relative Lag | Long-Context $\theta_{\mathrm{base}} = 10^6$ | Legacy $\theta_{\mathrm{base}} = 10^4$ | Physical Effect |
|---|---|---|---|
| Lag $1{,}024$ | $+0.703245$ | $+0.382638$ | Fast high-frequency decoherence |
| Lag $3{,}000$ | $+0.635807$ | $-0.164554$ | Long-range correlation flips negative |

</details>

<details>
<summary>✅ Final Answer</summary>

(2) Expanding by 2D rotary pairs with $\mathbf{q} = \mathbf{k}$, matched bases satisfy $\langle \mathbf{R}_m\mathbf{q}, \mathbf{R}_n\mathbf{k}\rangle = \sum_{i=0}^{d/2-1}\|\mathbf{q}^{(i)}\|^2\cos(\omega_i(m - n))$, depending solely on relative lag $m - n$ (zero shift error between positions $100$ and $500$), with high-frequency phase-flip decoherence setting in around $\Delta m \gtrsim \frac{\pi}{2}\theta_{\mathrm{base}}^{2i/d}$.

Under mismatched bases, even at $m = n$ each pair evaluates to $\|\mathbf{q}^{(i)}\|^2\cos((\omega_i^{(q)} - \omega_i^{(k)})m)$, so the dot product generally changes with absolute position. At positions $100$ and $500$, the dot products are approximately $0.568470$ and $0.607666$. Taking the absolute difference before rounding gives $0.039195$ to six decimal places. Inference engines must pin `rope_theta` identically to the checkpoint config.

</details>

<a id="e21-14"></a>

#### E21-14: `[T3 Lab]` ★ Half-Head Corruption from Expanding GQA KV Heads with `tile` Instead of `repeat`

**Problem**: A Grouped-Query Attention (GQA) layer has $n_h = 8$ query heads sharing $n_{\mathrm{kv}} = 2$ KV heads ($4$ query heads per group), whose value tensors equal $+1.0$ and $-3.0$, respectively. Compare canonical grouped expansion (`np.repeat`) against periodic tiling (`np.tile`), reporting the head mapping, corrupted query head indices, head 1 output, and maximum absolute error.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: Write out both 8-element index vectors—`repeat([0, 1], 4)` groups contiguously while `tile([0, 1], 4)` alternates periodically; compare element-by-element to count corrupted heads.
- **Common Pitfall**: Relying on tensor shape assertions alone—both outputs have identical shapes and raise zero runtime errors, so custom C++/CUDA/ONNX GQA exports must assert exact per-head group IDs.

</details>

<details>
<summary>🔑 Key Step</summary>

The two broadcasting operators assign completely different KV heads to the 8 query heads:

- **Canonical `np.repeat`**: Produces grouped mapping $[0, 0, 0, 0, 1, 1, 1, 1]$, binding heads 0–3 to $+1.0$ and heads 4–7 to $-3.0$; query head 1 outputs $+1.0$.
- **Buggy `np.tile`**: Produces interleaved mapping $[0, 1, 0, 1, 0, 1, 0, 1]$, corrupting $4$ of $8$ query heads ($\{1, 3, 4, 6\}$, $50\%$ of all heads), flipping head 1 to $-3.0$, and creating maximum error $|1.0 - (-3.0)| = 4.0$.

</details>

<details>
<summary>✅ Final Answer</summary>

Because both tensors share identical shape, no runtime error fires; custom GQA kernels must explicitly assert per-head group indices.

```python
# ❌ Bug: np.tile interleaves [0,1,0,1,0,1,0,1], silently corrupting 50% of heads
kv_bad = np.tile(kv_heads, (1, n_h // n_kv, 1, 1))
# ✅ Fix: np.repeat groups contiguously [0,0,0,0,1,1,1,1] to match query groups
kv_ok = np.repeat(kv_heads, n_h // n_kv, axis=1)
```

</details>

<a id="e21-15"></a>

#### E21-15: `[T1 Warmup]` Custom Regexes vs. Generic Rules: Up to 100 pp Phantom WER Swings

**Problem**: Score the acoustically equivalent English reference `"In 2026, Dr. Lee is going to buy the color kit for $20."` ($N = 13$ words as written) against hypothesis `"in two thousand twenty six uh doctor lee is gonna buy the colour kit for twenty dollars"` under four pipelines: raw word matching, basic punctuation/case stripping, seven regexes tailored to this exact sentence pair, and the generic `whisper_style_normalize` from Chapter 15 §15.3.2. Compare edit counts and WER, and explain why the same pair switches among $100.00\%$, $0.00\%$, and $28.57\%$ depending on the normalization definition.

<details>
<summary>💡 Hint</summary>

- **Key Hook**: List every surface divergence between the two strings—capitalization, punctuation, digits `2026`, title `Dr.`, contraction `going to / gonna`, filler `uh`, UK/US spelling `color / colour`, and currency `$20`—then compare the two normalizers rule by rule.
- **Common Pitfall**: Copying headline WER numbers from separate papers into one comparison table without verifying which normalizer version each ran. More insidiously, hard-coding regexes for a single sentence pair until WER hits zero and then reporting that as the measured result of `Whisper EnglishTextNormalizer`; switching the script alone can swing scores by tens or even 100 percentage points.

</details>

<details>
<summary>🔑 Key Step</summary>

Four normalization settings produce wildly divergent headline WERs on the exact same transcript pair:

| Normalization Pipeline | Edits ($S / D / I$, $N$) | Measured WER | Error Source |
|---|---|---|---|
| Raw exact matching | $S=9,\ D=0,\ I=4$ ($N=13$) | $100.00\%$ | Case, punctuation, digits, currency, titles, and spelling mismatch |
| Basic lowercase + strip | $S=5,\ D=1,\ I=5$ ($N=13$) | $84.62\%$ | Still penalizes `2026`, `Dr.`, `$20`, `colour`, `gonna`, and `uh` |
| Seven hand-written regexes (pair-specific) | $S=0,\ D=0,\ I=0$ ($N=13$) | $0.00\%$ | Deletes `uh`, expands `gonna`, rewrites `Dr.` to `doctor`; the rules are tailored to this pair and are not reusable |
| Chapter 15 generic `whisper_style_normalize` | $S=2,\ D=1,\ I=1$ ($N=14$) | $28.57\%$ | Generic rules normalize the year, currency, and UK/US spelling but still leave `uh`, `gonna`, and `Dr.` vs. `doctor`; ITN expands `$20` into two tokens, hence $N=14$ |

</details>

<details>
<summary>✅ Final Answer</summary>

The $0.00\%$ figure comes solely from seven rules written line by line for this pair; it is neither Whisper's official normalization rule set nor the book's generic Chapter 15 rule set. Under the latter, four residual edits remain, WER $= 4/14 = 28.57\%$. Relative to the raw $100.00\%$, the tailored pipeline manufactures a $100.00\ \mathrm{pp}$ phantom swing, while the generic pipeline still shows $71.43\ \mathrm{pp}$. Cross-paper ASR comparisons must pin and disclose one normalizer version and must never tune rules per sentence pair.

</details>

The summary table below gathers all 15 verification benchmarks; run `.venv/bin/python -m codes.chapters.appendix_a.verify_appendix_a --lang en` to audit every number locally:

| Exercise | Trap Category | Flawed Baseline Measurement | Canonical Fix Measurement | Related Chapters |
|---|---|---|---|---|
| `E21-01` | Softmax overflow | `NaN` in `fp16/fp64` (exp input limits ≈ `11.09/709.78`) | Error `0.0`, probs `[0.6652, 0.2447, 0.0900]` | Ch 0 §0.1 |
| `E21-02` | Log-Mel silence underflow | `log(0)=-inf`; `+1e-12` deriv `1e12` | `max(E,1e-5)` floor `-11.51`, deriv `0.0` | Ch 0 §0.2, Ch 2 |
| `E21-03` | HTK vs. Slaney | Max bin shift `262.15 Hz`, MAE `3.45 nats` | Matched scale & area norm, peaks aligned | Ch 0 §0.2, Ch 2 |
| `E21-04` | Even-level FSQ rounding | Only 3 levels (4D `68.36%` dead) or 5 OOB | Pre-shift / Mentzer exact 4 levels, err `0.0` | Ch 3 §3.1–3.2 |
| `E21-05` | `(B,Q,T)` `reshape` | Silent mismatch `82.81%`, SNR `-2.23 dB` | `swapaxes(1, 2)` lossless restore (`0.0`) | Ch 3–4 |
| `E21-06` | OT-CFM sign flip | Reversed endpoint, error `7.2111` ($2\times$ chord) | Unified $\tau:0\to 1$ direction, error `0.0` | Ch 5, 8 |
| `E21-07` | CFG $w$ vs. $w-1$ | Implicit boost to $w=4$, error `1.5621` | Map $\alpha=w-1$, diff `8.88e-16` | Ch 5, 8 |
| `E21-08` | Window vs. hop RTF | Fake `0.3125` (`3.2×` real time) | True `1.2500`, 10 s backlog `2500 ms` | Ch 1, 12, 13 |
| `E21-09` | `GiB` vs. `GB` / `kbps` | `23 GiB` in `24 GB` OOM `-663.82 MiB`; `8.192×` rate err | Binary for memory, decimal for bitrate | Ch 3, 13 |
| `E21-10` | `SIM-o` vs. `SIM-r` | `SIM-r = 0.9437` inflated `+0.1168` | Pin original prompt `SIM-o = 0.8269` | Ch 3, 5, 14 |
| `E21-11` | CTC collapse order | Deletes double letters (`"book"→"bok"`, `3/4` fail) | Deduplicate then strip blanks, `4/4` exact | Ch 4 §4.1 |
| `E21-12` | Causal vs. same conv | Symmetric leaks 7 future steps, mag `1.4107` | Strict left padding, future leak `0.0` | Ch 0 §0.2, Ch 2–3 |
| `E21-13` | RoPE base mismatch | Lag 3000 flips to `-0.1646`, breaks invariance | Shared $\theta_{\mathrm{base}}=10^6$, error `0.0` | Ch 0 §0.2, Ch 6, 13 |
| `E21-14` | GQA `tile` vs. `repeat` | Corrupts 4/8 query heads, error `4.0` | `np.repeat` exact group pairing | Ch 0 §0.2, Ch 6, 13 |
| `E21-15` | WER normalization | Raw `100.0%` vs. basic `84.62%` | Generic rules `28.57%`; custom 7 regexes `0.0%` (anti-pattern only, `100 pp` swing) | Ch 4, Ch 15 |

<a name="sec-21-5-4"></a>

### 21.5.4 Four Audio Evaluation Red Lines and Eight-Element Reporting Protocol Quick Card

Beyond the 15 code-level traps above, every quantitative performance claim across papers or launch reviews must also satisfy the book's **Four Audio Evaluation Red Lines** and **Eight-Element Reporting Checklist** (detailed protocols, proxy calibration curves, and selection trees appear in [Chapter 15](15_evaluation-benchmarks-selection.md)).

| Audit Item | Mandatory Acceptance Criterion | Typical Violation Anti-Pattern |
|---|---|---|
| **Red Line 1: Listening Panel Scope** | Compare subjective scores only within matched blind panels, CMOS, MUSHRA, or Bradley-Terry CIs | Subtracting absolute MOS scores taken from separate papers and listener pools |
| **Red Line 2: Proxy Metric Boundary** | Treat UTMOS, FAD, and Whisper judges as trend aids rather than replacements for blind human listening | Declaring super-human cloning purely from UTMOS gains or `SIM-r` scores |
| **Red Line 3: Streaming Real-Time Basis** | Disclose lookahead frames, hardware SKU, concurrency, and hop-normalized $\mathrm{RTF}_{\mathrm{hop}}$ | Labeling a $320\ \mathrm{ms}$-lookahead model with window-normalized $\mathrm{RTF}_{\mathrm{win}}$ as strictly causal |
| **Red Line 4: Artifact Probe Gate** | Audit emotion, lexical tones, and high-frequency fricatives after denoising, quantization, or low-rate coding | Shipping a quantized model based only on clean WER or text chrF while ignoring emotion collapse |
| **Eight-Element Completeness** | Report dataset split, acoustic condition, causal lookahead, metric polarity, matched baseline, aggregation, latency/compute, and primary source | Quoting a bare headline number while omitting text normalizer, sample rate, or confidence interval |

To wire all 15 traps into continuous integration as a zero-GPU pre-merge gate, run the command below from the repository root to generate a full JSON verification report in under 0.1 seconds:

```bash
.venv/bin/python -m codes.chapters.appendix_a.verify_appendix_a --lang en
```
