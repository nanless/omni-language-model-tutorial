# Appendix A: Global Notation Standard, Tensor Axis Bridge, Glossary, and Numerical Traps

🌐 [简体中文](../chapters/19_appendix-symbols-math.md) ｜ **English**

When reading a monograph that spans digital signal processing, neural network architectures, neural audio codecs, optimal-transport flow matching, reinforcement learning alignment, and spatial acoustics, the hardest barrier is rarely any single theorem. More often, momentum breaks because the same letter changes meaning from one paper to the next.

For example, $t$ denotes continuous noise time in diffusion papers, acoustic frame index in speech recognition, and physical seconds in signal processing. Likewise, $Q$ stands for the query matrix in attention, the number of quantizer codebooks in RVQ, and the absorbing-state Markov transition matrix in discrete diffusion.

This appendix serves as the **authoritative global notation reference** and cross-repository engineering handbook across all 25 core documents (including Chapter 10a on data engineering and multimodal pre-training). Section 19.1 establishes nine conflict-free global notation rules (`N1`–`N9`) and complete domain-stratified symbol tables; §19.2 bridges tensor axis layouts and mathematical conventions across open-source codebases; §19.3 provides a unified English technical glossary spanning Documents 0–21; §19.4 distills four printable formula quick-reference cards; and §19.5 verifies 15 recurring numerical and convention traps (`E19-01`–`E19-15`) in pure NumPy without a GPU.

> **Zero-GPU Verification Entry & Usage Guide**: All 15 numerical and engineering-convention traps in this appendix are deterministically implemented by the pure-NumPy kernel [`numerical_traps.py`](../codes/chapters/appendix_a/core/numerical_traps.py) and verified under 40 ms by the standalone check script [`verify_appendix_a.py`](../codes/chapters/appendix_a/verify_appendix_a.py). Before integrating a new codec, porting a flow-matching inference loop, or comparing external benchmarks, consult §19.2 and §19.5 to verify axis orders, flow-time directions, and normalization rules.

---

<a name="sec-19-1"></a>

## 19.1 Authoritative Global Notation Standard (N1–N9) and Conflict Disambiguation

This section collects the unified notation conventions obeyed across every chapter of the book. Whenever a symbol is shared across chapters, the definition below is authoritative. If an individual subsection temporarily adopts notation from a foundational paper, it provides an explicit mapping back to this table upon first appearance.

<a name="sec-19-1-1"></a>

### 19.1.1 Nine Global Notation Disambiguation Rules (N1–N9)

To eliminate cross-disciplinary symbol collisions at the root, this monograph enforces nine global naming rules (`N1`–`N9`). Rules `N1`–`N8` govern mathematical typesetting and physical dimensions in prose and equations, while Rule `N9` bridges equation subscript orders to the actual in-memory tensor layouts of upstream open-source repositories.

| Rule ID | Domain Scope | Unified Book Notation & Units | Explicit Exclusions & Anti-Collision Guards |
|---|---|---|---|
| **N1** | Separation of Discrete Time & Six Index Types | Physical continuous time $t_{\mathrm{c}}$ ($\mathrm{s}$); waveform sample index $n\in\{0,\dots,N_{\mathrm{sig}}-1\}$ (rate $f_s$); STFT frequency bin & frame $[k,\ell]$ (window $N_{\mathrm{win}}$, FFT $N_{\mathrm{fft}}$, hop $H$); discrete audio token step $t\in\{1,\dots,T\}$ (frame rate $f_r$); codebook layer $q\in\{1,\dots,Q\}$ (token $a_{t,q}$); text token index $i\in\{1,\dots,I\}$ ($w_i$); RNN-T output label index $u\in\{0,\dots,U\}$ | Never use $t$ for continuous flow or diffusion time; never overload $N_w$ for both window length and text word count; never conflate frame index $\ell$ with network layer index $\ell_{\mathrm{lyr}}$ |
| **N2** | Continuous Flow Time vs. Streaming Delay Offset | Flow-matching and continuous/discrete diffusion time is always $\tau\in[0,1]$, defaulting to the OT-CFM noise-to-data direction ($\tau=0$ Gaussian prior $\mathbf{x}_0$, $\tau=1$ target data $\mathbf{x}_1$); MeanFlow and Shortcut endpoints use $\tau_{\mathrm{src}},\tau_{\mathrm{dst}}$; multi-stream delay offsets use $\Delta\in\mathbb{Z}_{\ge 0}$ (codebook $q$ delay $\Delta_q$, physical latency $\Delta/f_r$) | Never confuse $\tau$ with discrete token step $t$ or sample index $n$; when citing reverse-time DDPM ($t:T\to 0$) papers, state the exact direction conversion beside the equation |
| **N3** | Tensors, Vectors, Masks & Vocabularies | Column vectors use bold lowercase $\mathbf{h}_t,\mathbf{z}_t,\mathbf{e}_{q,k}$; matrices use bold uppercase $\mathbf{W},\mathbf{Q},\mathbf{K},\mathbf{V}$; Mel spectrogram matrix is $\mathbf{M}_{\mathrm{mel}}$; binary mask is $\mathbf{m}_{\mathrm{bin}}\in\{0,1\}^T$; codebook embeddings are $\mathbf{e}_{q,k}$ or $\mathbf{e}_k^{(q)}$; text and audio vocabulary sizes are $V_{\mathrm{txt}},V_{\mathrm{aud}}$ (codebook $q$ size $V_q$) | Reserve overhead arrows $\vec{u},\vec{I}_a$ strictly for 3D Euclidean spatial acoustics in Chapter 14 and Appendix C §21.4; distinguish scalar codebook depth $Q$, query matrix $\mathbf{Q}$, and discrete diffusion generator $\mathbf{Q}_{\mathrm{abs}}$ |
| **N4** | Dual-Stream Interaction & Dual-System Superscripts | Full-duplex user and system streams use parenthesized superscripts $^{(\mathrm{usr})},^{(\mathrm{sys})}$; Thinker–Talker decoupled hidden states use upright superscripts $\mathbf{h}^{\mathrm{think}},\mathbf{h}^{\mathrm{talk}}$ | Never use subscripts $u,s$ for user and system, avoiding collision with RNN-T label index $u$ and sampling-rate subscript $s$ |
| **N5** | Guidance Weights, Temperatures & RL Variables | Classifier-free guidance weight is $w_{\mathrm{cfg}}\ge 1$ ($w_{\mathrm{cfg}}=1$ means unguided); Softmax temperature is $T_{\mathrm{temp}}$, DiffRO Gumbel-Softmax temperature is $T_g$, multi-domain mixing temperature is $T_{\mathrm{mix}}$; policy, reference, and behavior policies are $\pi_\theta,\pi_{\mathrm{ref}},\pi_{\mathrm{old}}$; group relative advantage is $\hat{A}_j$; every $\beta$ carries an explicit subscript: $\beta_{\mathrm{cmt}},\beta_{\mathrm{KL}},\beta_{\mathrm{DPO}},\beta_\tau$ | Never write bare $T$ for temperature (collides with audio sequence length $T$); never write bare $w$ for CFG weight (collides with text token $w_i$ and window $w_{\mathrm{win}}[n]$) |
| **N6** | Fundamental Frequency, Spatial Channels & Discriminator | Pitch fundamental frequency is always $f_0$ ($\mathrm{Hz}$); First-Order Ambisonics pressure channel is $W_{\mathrm{FOA}}$; adversarial discriminator is $\mathcal{D}_\phi$; WER edit counts (substitutions, deletions, insertions) are $N_S,N_D,N_I$ (shorthand contexts note non-negative integer counts) | Separate pitch $f_0$ from sampling rate $f_s$ and token rate $f_r$; separate pressure channel $W_{\mathrm{FOA}}$ from weight matrix $\mathbf{W}$; separate discriminator $\mathcal{D}_\phi$ from deletion count $N_D$ |
| **N7** | Decimal Bitrate, Binary Memory & Hop-Normalized RTF | Audio bitrates and network bandwidth use decimal `bps / kbps` ($1\ \mathrm{kbps}=1000\ \mathrm{bps}$); GPU VRAM, RAM, and checkpoint sizes use binary `KiB / MiB / GiB` ($1\ \mathrm{GiB}=2^{30}\ \mathrm{B}$); Real-Time Factor $\mathrm{RTF}=T_{\mathrm{comp}}/D_{\mathrm{hop}}$ normalizes strictly by **new hop duration** $D_{\mathrm{hop}}$, with $\mathrm{RTFx}=1/\mathrm{RTF}$ | Never equate `GiB` with decimal `GB` (`7.37%` error); never divide streaming compute time by overlapping window length $D_{\mathrm{win}}$; separate quantization widths $b_w,b_{\mathrm{kv}}$ from PCM bit depth $B_{\mathrm{bit}}$ |
| **N8** | Mathematical Operators & TeX Typesetting Hygiene | Imaginary unit is upright `\mathrm{j}`; real transpose is `^\top`, Hermitian transpose is `^H`; expectation is `\mathbb{E}[\cdot]`; Hadamard product is `\odot`; stop-gradient is `\operatorname{sg}[\cdot]`; use only `$` and `$$` delimiters; equation tags `\tag{c-k}` increase strictly monotonically within each chapter | Zero non-ASCII punctuation inside math; upright subscripts always use `\mathrm{...}`; ban deprecated `\rm` and unescaped underscores inside math |
| **N9** | Cross-Repository Tensor Axis Bridge | Pure-NumPy kernels default to time-first layouts: waveform `(B, C, N_sig)`, STFT `(C, F, L_stft)`, Log-Mel `(B, B_mel, L_stft)`, discrete audio tokens `(B, T, Q)`, hidden states `(B, T, d_model)`; §19.2 supplies exact axis swaps and formula conversions for external repositories | Never substitute `reshape` for `swapaxes / transpose` between `(B, Q, T)` and `(B, T, Q)`; never confuse `np.repeat` with `np.tile` when expanding GQA KV heads |

<a name="sec-19-1-2"></a>

### 19.1.2 Cross-Disciplinary High-Collision Symbol Reference Table

The table below catalogs the 16 Latin and Greek symbol families that collide most frequently across speech, audio, and machine learning papers. Keep this lookup table handy when translating equations from external publications or auditing third-party code.

| Colliding Symbol | Conflicting Meanings in Literature | Unified Book Disambiguation | Primary Chapters |
|---|---|---|---|
| $t,\ \tau$ | Diffusion time vs. discrete token step vs. physical seconds vs. inter-mic delay | $t$: discrete token step; $\tau\in[0,1]$: flow/diffusion time; $t_{\mathrm{c}}$: continuous seconds; $\tau_{ij}$: pairwise TDOA | All; Ch 14 |
| $T$ | Audio frame length vs. Softmax temperature vs. reverberation time vs. text set | $T$: audio token length; $T_{\mathrm{temp}}$: sampling temp; $T_g$: Gumbel temp; $T_{\mathrm{mix}}$: mixing temp; $T_{60}$: reverb time | Ch 0, 4, 10a, 11, 14 |
| $w,\ W,\ \mathbf{W}$ | Text token vs. STFT window vs. CFG scale vs. weight matrix vs. FOA pressure | $w_i$: text token; $w_{\mathrm{win}}[n]$: window; $w_{\mathrm{cfg}}$: guidance weight; $\mathbf{W}$: weight matrix; $W_{\mathrm{FOA}}$: Ambisonics pressure | Ch 0, 2, 6, 8, 14 |
| $Q,\ \mathbf{Q}$ | RVQ codebook count vs. attention query matrix vs. Markov generator | $Q$: codebook layers; $\mathbf{Q}$: query matrix; $\mathbf{Q}_{\mathrm{abs}}$: discrete diffusion generator; $\mathbf{Q}_{\mathrm{ctmc}}$: turn generator | Ch 0, 3, 4, 9, 15, App C |
| $B,\ b$ | Batch size vs. PCM bit depth vs. Mel bands vs. quantization bit width | $B$: batch size; $B_{\mathrm{bit}}$: PCM bit depth; $B_{\mathrm{mel}}$: Mel bands; $b_w,b_{\mathrm{kv}}$: weight & KV bit widths | Ch 0, 2, 12 |
| $L,\ \mathcal{L}$ | Transformer layers vs. loss function vs. latency vs. STFT frames vs. FSQ levels | $L_{\mathrm{lyr}}$: layers; $\mathcal{L}$: loss; $L_{\mathrm{V2V}}$: end-to-end latency; $L_{\mathrm{stft}}$: STFT frames; $L_j$: FSQ levels in dim $j$ | Ch 0, 3, 10, 12 |
| $\beta$ | VQ commitment weight vs. RL KL penalty vs. DPO inverse temp vs. noise schedule | $\beta_{\mathrm{cmt}}$ (VQ), $\beta_{\mathrm{KL}}$ (KL reg), $\beta_{\mathrm{DPO}}$ (DPO), $\beta_\tau$ (diffusion noise rate); never bare | Ch 0, 3, 11, 15, App C |
| $D,\ \mathcal{D}$ | Hidden dim vs. GAN discriminator vs. divergence vs. WER deletions | $d_{\mathrm{model}}$: model dim; $\mathcal{D}_\phi$: discriminator; $D_{\mathrm{KL}}$: KL divergence; $N_D$: WER deletions; $D_{\mathrm{hop}}$: hop duration | Ch 0, 3, 5, 11, 12, 13 |
| $M,\ \mathbf{M}$ | Mel spectrogram vs. mask matrix vs. microphone count vs. speaker count | $\mathbf{M}_{\mathrm{mel}}$: Mel spec; $\mathbf{m}_{\mathrm{bin}}$: binary mask; $M_{\mathrm{mic}}$: mic count; $M_{\mathrm{spk}}$: speaker count | Ch 0, 2, 5, 8, 14 |
| $f$ | Continuous frequency vs. sampling rate vs. token rate vs. vocal pitch | $f$: frequency ($\mathrm{Hz}$); $f_s$: sampling rate; $f_{\mathrm{stft}}$: STFT rate; $f_r$: token frame rate; $f_0$: pitch | Ch 0, 1, 2, 3, 6, 18 |
| $r,\ \rho,\ s$ | Reward vs. residual vector vs. importance ratio vs. replay ratio & utilization | $r(x,y)$: reward; $\mathbf{r}_{t,q}$: RVQ residual; $\rho_{j,t}$: token ratio; $s_j$: GSPO ratio; $\rho_{\mathrm{txt}}$: text replay; $\rho_{\mathrm{util}}$: utilization | Ch 3, 10, 10a, 11, App C |
| $\alpha$ | Cosine signal amplitude vs. survival prob vs. CTC forward var vs. sampling exponent | $\alpha_\tau,\bar{\alpha}_\tau$: schedule/survival; $\alpha_t(s)$: CTC forward prob; $\alpha_{\mathrm{cfg}}=w_{\mathrm{cfg}}-1$: offset CFG; $\alpha_{\mathrm{mix}}=1/T_{\mathrm{mix}}$ | Ch 0, 5, 8, 10a, 11, 15, App C |
| $H,\ \mathbf{H}$ | STFT hop size vs. Shannon entropy vs. Hessian matrix vs. frame height | $H$: STFT hop samples; $H(p)$: Shannon entropy; $\mathbf{H}_\ell$: layer-$\ell$ Hessian; $H_{\mathrm{img}}$: video height | Ch 0, 2, 4, 12, App C |
| $V,\ \mathcal{V}$ | Codebook/vocab size vs. attention value matrix vs. particle velocity | $V_{\mathrm{txt}},V_q$: vocab/codebook size; $\mathbf{V}$: value matrix; $\vec{V}$: acoustic particle velocity vector | Ch 0, 3, 4, 14, App C |
| $K,\ \mathbf{K}$ | Kernel width vs. negative count vs. iteration steps vs. attention key matrix | $k_l$: layer-$l$ conv kernel; $K$: batch/negatives or sampling steps; $\mathbf{K}$: attention key matrix | Ch 0, 2, 4, 7, 15, App C |
| $u,\ \vec{u}$ | RNN-T output step vs. conditional velocity field vs. unit DOA vector | $u$: RNN-T label step; $\mathbf{u}_\tau$: OT-CFM conditional velocity; $\vec{u}$: 3D unit source direction vector | Ch 0, 5, 6, 8, 14, App C |

<a name="sec-19-1-3"></a>

### 19.1.3 Six-Domain Stratified Symbol Reference Handbook

To make chapter-by-chapter lookup effortless, the core notation of the book is organized below into six compact domain tables listing exact symbols, mathematical definitions, typical units or domains, and home chapters.

#### 1. Signal Front-End, Time–Frequency Transforms & SSL Representations (Chapters 0–2)

| Symbol | Meaning & Mathematical Definition | Unit / Domain | Home Chapter |
|---|---|---|---|
| $x[n]$ | Discrete time-domain audio waveform sequence, $x[n]=x_{\mathrm{c}}(n/f_s)$ | Dimensionless, $[-1, 1]$ | Ch 0 §0.1 |
| $f_s,\ f_{\mathrm{Nyq}}$ | Sampling rate and Nyquist frequency, $f_{\mathrm{Nyq}}=f_s/2$ | $\mathrm{Hz}$ (typically $16\text{k}/24\text{k}/48\text{k}$) | Ch 0 §0.1 |
| $B_{\mathrm{bit}},\ \mathrm{SQNR}_{\mathrm{dB}}$ | Uniform PCM bit depth and full-scale sine quantization SNR | $\mathrm{bit}$; $\mathrm{dB}$ | Ch 0 §0.1 |
| $X[k,\ell]$ | Short-Time Fourier Transform (STFT) complex spectrum at bin $k$, frame $\ell$ | Complex $\mathbb{C}$ | Ch 0 §0.2, Ch 2 |
| $w_{\mathrm{win}}[n],\ N_{\mathrm{win}},\ H,\ N_{\mathrm{fft}}$ | Analysis window, window length, hop size, and FFT length | Samples | Ch 0 §0.2, Ch 2 |
| $\mathbf{W}_{\mathrm{mel}},\ \mathbf{M}_{\mathrm{mel}},\ B_{\mathrm{mel}}$ | Triangular Mel filterbank matrix, Log-Mel spectrogram, and Mel band count | $\mathbb{R}^{B_{\mathrm{mel}}\times (N_{\mathrm{fft}}/2+1)}$ | Ch 0 §0.2, Ch 2 |
| $k_l,\ s_l,\ d_l,\ S_l,\ R_l$ | Layer-$l$ 1D conv kernel width, stride, dilation, cumulative stride, and receptive field | Positive integer samples | Ch 0 §0.2, Ch 2 |
| $f_r,\ S_{\mathrm{stride}}$ | Encoder or codec output token frame rate and total downsampling stride $f_s/f_r$ | $\mathrm{Hz}$ (typically $5\text{–}50\ \mathrm{Hz}$) | Ch 1–3 |

#### 2. Neural Audio Codecs, Quantization & Vocoders (Chapter 3)

| Symbol | Meaning & Mathematical Definition | Unit / Domain | Home Chapter |
|---|---|---|---|
| $\mathbf{z}_t,\ \hat{\mathbf{z}}_t$ | Pre-quantization continuous latent vector and quantized reconstruction | $\mathbb{R}^{d_z}$ | Ch 0 §0.3, Ch 3 |
| $\mathbf{e}_{q,k},\ a_{t,q}$ | Layer-$q$, entry-$k$ codebook vector and frame-$t$ discrete token ID | $\mathbb{R}^{d_z}$; $\{1,\dots,V_q\}$ | Ch 0 §0.3, Ch 3 |
| $\mathbf{r}_{t,q}$ | RVQ residual after stage $q$, $\mathbf{r}_{t,q}=\mathbf{r}_{t,q-1}-\mathbf{e}_{q,a_{t,q}}$ | $\mathbb{R}^{d_z}$ | Ch 0 §0.3, Ch 3 |
| $\beta_{\mathrm{cmt}},\ \operatorname{sg}[\cdot]$ | VQ commitment loss weight and straight-through stop-gradient operator | $\beta_{\mathrm{cmt}}\in[0.1,1.0]$ | Ch 0 §0.3, Ch 3 |
| $L_j,\ V_{\mathrm{FSQ}}$ | FSQ quantization levels in dimension $j$ and implicit vocabulary $\prod_{j=1}^{d_{\mathrm{fsq}}} L_j$ | Positive integers | Ch 0 §0.3, Ch 3 |
| $R_{\mathrm{aud}}$ | Discrete audio token bitrate, $R_{\mathrm{aud}}=f_r\sum_{q=1}^Q \log_2 V_q$ | $\mathrm{bps / kbps}$ (decimal) | Ch 0 §0.1, Ch 3 |
| $\mathcal{D}_\phi,\ \mathrm{Snake}_\alpha(x)$ | Multi-scale/multi-period GAN discriminator and periodic activation $x+\alpha^{-1}\sin^2(\alpha x)$ | Scalar score / activation | Ch 3, Ch 12 |

#### 3. Omni Backbones, Attention, Positional Embeddings & Speech Alignment (Chapters 4–6)

| Symbol | Meaning & Mathematical Definition | Unit / Domain | Home Chapter |
|---|---|---|---|
| $\mathbf{Q},\mathbf{K},\mathbf{V},\ d_k$ | Attention query, key, and value matrices and per-head dimension $d_{\mathrm{model}}/n_h$ | $\mathbb{R}^{T\times d_k}$ | Ch 0 §0.2, Ch 4 |
| $n_h,\ n_{\mathrm{kv}},\ g_{\mathrm{gqa}}$ | Query head count, KV head count, and GQA sharing ratio $n_h/n_{\mathrm{kv}}$ | Positive integers | Ch 0 §0.2, Ch 4, 12 |
| $\mathbf{R}(\theta_j m),\ \theta_{\mathrm{base}}$ | RoPE 2D rotation matrix and rotary base frequency ($10^4$ or $10^6$) | $\mathrm{SO}(2)$ matrix | Ch 0 §0.2, Ch 4, 12 |
| $(t_{\mathrm{clk}}, h_{\mathrm{pos}}, w_{\mathrm{pos}})$ | 3D TMRoPE shared physical clock coordinate (e.g., $40\ \mathrm{ms}$/tick) and spatial coordinates | Non-negative integer triple | Ch 0 §0.2, Ch 4 |
| $\Delta_q,\ \Delta_{\mathrm{ac}}$ | Codebook-$q$ delay offset steps in multi-stream delay patterns | $\mathbb{Z}_{\ge 0}$ frame steps | Ch 0 §0.4, Ch 4, 9 |
| $\mathbf{h}^{\mathrm{think}},\ \mathbf{h}^{\mathrm{talk}}$ | Thinker semantic-reasoning hidden state and Talker acoustic-generation state | $\mathbb{R}^{d_{\mathrm{model}}}$ | Ch 4, Ch 10, Ch 12 |
| $\mathcal{B}(\boldsymbol{\pi}),\ \varnothing$ | CTC many-to-one path collapsing map and blank symbol | Symbol sequence | Ch 0 §0.4, Ch 5 |
| $\alpha_t(s),\ \beta_t(s)$ | CTC forward and backward dynamic-programming probability variables | $[0, 1]$ or log domain | Ch 0 §0.4, Ch 5 |
| $\mathrm{AL},\ \mathrm{LAAL}$ | Simultaneous translation Average Lagging and Length-Adaptive Average Lagging | Words or $\mathrm{ms}$ | Ch 5 §5.3 |

#### 4. Flow Matching, Contrastive Learning & Discrete Diffusion (Chapters 6, 7, 8, 15)

| Symbol | Meaning & Mathematical Definition | Unit / Domain | Home Chapter |
|---|---|---|---|
| $\tau\in[0,1]$ | Normalized continuous flow and diffusion time (default $\tau=0$ noise, $\tau=1$ data; Ch 15 MDLM reverses: $\tau=0$ clean $\to \tau=1$ masked) | Dimensionless $[0, 1]$ | Ch 0 §0.5, Ch 6, 8, 15 |
| $\mathbf{x}_\tau,\ \mathbf{u}_\tau,\ \mathbf{v}_\theta$ | OT-CFM linear interpolation state, conditional velocity, and learned velocity field | $\mathbb{R}^{T\times D}$ | Ch 0 §0.5, Ch 6, 8 |
| $w_{\mathrm{cfg}},\ (w_1, w_2)$ | Single-condition CFG weight and Dual-CFG two-modality guidance weights | $w_{\mathrm{cfg}}\ge 1$ | Ch 0 §0.5, Ch 6, 8 |
| $\rho_{\mathrm{len}},\ S_{\mathrm{curv}}$ | ODE trajectory tortuosity ratio and Rectified Flow velocity curvature functional | $\rho_{\mathrm{len}}\ge 1$; $S_{\mathrm{curv}}\ge 0$ | Ch 8 §8.1 |
| $\tau_{\mathrm{src}},\ \tau_{\mathrm{dst}}$ | Source and destination flow times in few-step distillation (MeanFlow / Shortcut) | $0\le \tau_{\mathrm{src}}\le \tau_{\mathrm{dst}}\le 1$ | Ch 12 §12.4 |
| $\mathcal{L}_{\mathrm{InfoNCE}},\ I(A;T)$ | Cross-modal contrastive loss (CLAP) and audio–text mutual information | $\mathrm{nats}$ | Ch 7 §7.1, App C §21.3 |
| $\mathbf{Q}_{\mathrm{abs}},\ \bar{\alpha}_\tau$ | Absorbing-state discrete diffusion rate generator and clean-token survival probability | $\bar{\alpha}_\tau\in[0,1]$ | Ch 15 §15.3, App C §21.2 |

#### 5. Full-Duplex Dialogue, Voice Agent Systems & Streaming Serving (Chapters 9, 10, 12)

| Symbol | Meaning & Mathematical Definition | Unit / Domain | Home Chapter |
|---|---|---|---|
| $a_{t,q}^{(\mathrm{usr})},\ a_{t,q}^{(\mathrm{sys})}$ | Synchronized user and system audio tokens under a shared full-duplex clock | Discrete token IDs | Ch 9 §9.3 |
| $\Delta_{\mathrm{TRP}},\ T_{\mathrm{plan}},\ T_{\mathrm{lead}}$ | Human inter-turn gap, speech-planning latency, and anticipatory lead time | $\mathrm{ms}$ | Ch 9 §9.1 |
| $L_{\mathrm{V2V}},\ \mathrm{TTFA},\ \mathrm{ITL}$ | End-to-end voice-to-voice latency, time-to-first-audio, and inter-chunk latency | $\mathrm{ms}$ | Ch 1, 9, 10, 12 |
| $\rho_{\mathrm{phantom}},\ g_j$ | Unplayed phantom token ratio on barge-in and `TaskLedger` execution generation | $[0, 1]$; $\mathbb{Z}_+$ | Ch 10 §10.1, §10.3 |
| $\mathrm{ERLE},\ c_{\mathrm{min}},\ M^*$ | Echo Return Loss Enhancement, unit per-minute cost, and self-host breakeven volume | $\mathrm{dB}$; $\mathrm{USD/min}$; $\mathrm{min/mo}$ | Ch 10 §10.3, §10.4 |
| $I,\ I^*,\ B_{\mathrm{HBM}}$ | Arithmetic intensity, hardware roofline ridge point, and peak HBM bandwidth | $\mathrm{FLOP/B}$; $\mathrm{TB/s}$ | Ch 12 §12.1 |
| $C_{\max},\ \mathrm{RTF},\ \mathrm{RTFx}$ | HBM real-time concurrency ceiling, hop-normalized real-time factor, and inverse RTF | Streams; dimensionless | Ch 12 §12.1, Ch 13 |
| $\mathbf{H}_\ell,\ \operatorname{Tr}(\mathbf{H}_\ell),\ \kappa$ | Layer-$\ell$ loss Hessian matrix, Hessian trace, and activation kurtosis | $\kappa=3$ for Gaussian | Ch 12 §12.3, App C §21.6 |

#### 6. Data Engineering, RL Alignment, Evaluation, Spatial Acoustics & Frontier Topics (Chapters 10a, 11, 13, 14, 16–18)

| Symbol | Meaning & Mathematical Definition | Unit / Domain | Home Chapter |
|---|---|---|---|
| $\rho_{\mathrm{txt}},\ J(A,B),\ P_{\mathrm{cand}}$ | Text replay ratio, acoustic shingle Jaccard similarity, and LSH collision prob $1-(1-s^r)^b$ | $[0, 1]$ | Ch 10a, Ch 11 |
| $\pi_\theta,\ \pi_{\mathrm{ref}},\ \pi_{\mathrm{old}}$ | Optimized policy, frozen reference policy, and rollout behavior policy | Conditional distributions | Ch 11 §11.3–11.4, App C §21.1 |
| $\hat{A}_j,\ \rho_{j,t},\ s_j(\theta)$ | GRPO group advantage, token importance ratio, and GSPO sequence geometric ratio | Real / positive real | Ch 11 §11.4, App C §21.1 |
| $\widehat{D}_{\mathrm{KL}}^{(k_3)}$ | Schulman non-negative unbiased KL estimator $r-\ln r -1$ ($r=\pi_{\mathrm{ref}}/\pi_\theta$) | $\ge 0\ \mathrm{nats}$ | Ch 11 §11.4, App C §21.1 |
| $\mathrm{WER},\ \mathrm{CER},\ \mathrm{cpWER}$ | Word Error Rate, Character Error Rate, and concatenated minimum-permutation WER | $\%$ ($\downarrow$) | Ch 5, Ch 13 |
| $\mathrm{SIM\text{-}o},\ \mathrm{SIM\text{-}r}$ | Speaker cosine similarity against original prompt vs. codec-reconstructed prompt | $[-1, 1]$ ($\uparrow$) | Ch 3, Ch 6, Ch 13 |
| $\mathrm{FAD},\ \mathrm{FAD}_\infty$ | Gaussian-embedding Fréchet Audio Distance and $1/n$-extrapolated unbiased limit | $\ge 0$ ($\downarrow$) | Ch 8, Ch 13, App C §21.3 |
| $[W_{\mathrm{FOA}}, Y, Z, X]^\top,\ \vec{I}_a,\ \psi$ | AmbiX ACN/SN3D FOA channels, active sound intensity vector, and diffuseness | $\psi\in[0,1]$ | Ch 14, App C §21.4 |
| $\mathbf{D}^{(1)}(\mathbf{R}),\ \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}),\ \mathrm{SO}(3)$ | First-order Wigner-D dipole rotation ($3\times 3$) and AmbiX 4-channel operator $\operatorname{diag}(1,\mathbf{D}^{(1)}(\mathbf{R}))$ | $3\times 3$ / $4\times 4$ orthogonal | Ch 14, App C §21.4 |
| $\mathrm{EER},\ \mathrm{tIoU}$ | Anti-spoofing Equal Error Rate ($\mathrm{FAR}=\mathrm{FRR}$) and temporal forgery IoU | $\%$ ($\downarrow$); $[0,1]$ ($\uparrow$) | Ch 16 |

---

<a name="sec-19-2"></a>

## 19.2 Cross-Repository Tensor Axis Order and Implementation Convention Bridge (N9)

In production engineering, teams almost never train an audio encoder, neural codec, omni-modal language model, and streaming vocoder from scratch inside one codebase. Instead, they stitch open-source modules from different labs—wiring `Mimi` into `Moshi` or a `Qwen` backbone, feeding `Whisper` features into `FunASR` or `ESPnet`, or coupling an `F5-TTS` velocity field to a `CosyVoice` vocoder.

In these multi-repo pipelines, the most dangerous bugs do not crash with a shape exception. Instead, shapes happen to match by coincidence, the code runs silently, and acoustic semantics are completely scrambled.

![Figure 140: Cross-repository audio tensor axis order, flow-time direction, and CFG parameterization bridge topology](../figures_en/fig140_concept_tensor_axis_bridge.png)

When reading **Figure 140**, inspect the four handoff boundaries from microphone capture to waveform playback:

- **Waveform and spectrogram boundary**: `soundfile` loads stereo audio as `(N_sig, C)`, whereas `torchaudio` and our pure-NumPy kernels use `(C, N_sig)`. Log-Mel spectrograms are `(B, B_mel, L_stft)` in `Whisper` but `(B, L_stft, B_mel)` in `ESPnet` and `Kaldi`.
- **Codec and language model boundary**: `EnCodec`, `DAC`, and `Mimi` emit codebook-first discrete indices `(B, Q, T)`, whereas multi-stream autoregressive LMs and delay patterns expect time-first `(B, T, Q)`. Whenever a batch happens to satisfy $T = Q$, calling `reshape` raises no error while shredding coarse semantic and fine acoustic codebooks across time.
- **Generative ODE and guidance boundary**: OT-CFM integrates forward over $\tau:0\to 1$ with $\mathbf{v}=\mathbf{x}_1-\mathbf{x}_0$, whereas classical DDPM/EDM integrates backward over $t:T\to 0$. CFG likewise exists in two parameterizations, $w_{\mathrm{cfg}}$ and $\alpha_{\mathrm{cfg}}=w_{\mathrm{cfg}}-1$.
- **Spatial audio channel boundary**: Modern spatial audio LMs standardize on AmbiX (ACN/SN3D: `[W, Y, Z, X]`), while legacy acoustic corpora use FuMa (`[W, X, Y, Z]` with a $1/\sqrt{2}$ scaling factor on $W$).

<a name="sec-19-2-1"></a>

### 19.2.1 Tensor Axis Order Across Major Audio and Omni Open-Source Frameworks

| Mathematical Object & Symbol | Book Pure-NumPy Layout | Upstream Open-Source Layouts | Safe Bridge Operation | High-Risk Silent Failure |
|---|---|---|---|---|
| Raw waveform $x[n]$ | `(B, C, N_sig)` | `torchaudio` / `Mimi`: `(B, C, N)`; `soundfile` / `scipy.io.wavfile`: `(N, C)` | Transpose `wav.T` then unsqueeze; mono explicitly `reshape(1, 1, -1)` | Treating stereo `(N, 2)` as `(C, N)` shrinks time axis to 2 samples |
| STFT complex spec $X[k,\ell]$ | `(C, F, L_stft)` | `torch.stft` / `librosa`: `(..., F, L)`; some C++ engines: `(L, F)` | Pin `F = N_fft // 2 + 1` and assert axis lengths explicitly | `center=True` reflection padding leaks half a future window on frame 0 |
| Log-Mel spec $\mathbf{M}_{\mathrm{mel}}$ | `(B, B_mel, L_stft)` | `Whisper` / `Qwen-Audio`: `(B, 80/128, L)`; `ESPnet` / `WeNet`: `(B, L, 80)` | `np.swapaxes(mel, 1, 2)` plus explicit `B_mel` & `HTK/Slaney` check | Mixing HTK and Slaney shifts low-frequency formants by 2–3 Mel bins |
| Discrete audio tokens $a_{t,q}$ | `(B, T, Q)` (time-first) | `EnCodec` / `DAC` / `Mimi`: `(B, Q, T)`; `Moshi` LM / `Qwen-TTS`: `(B, T, Q)` | Enforce `np.swapaxes(codes, 1, 2)`; never use `reshape` | When $T = Q$, `reshape` passes silently and collapses SNR below $0\ \mathrm{dB}$ |
| Transformer hidden state $\mathbf{h}_t$ | `(B, T, d_model)` | `HF Transformers`: `(B, T, D)`; `FlashAttention varlen`: `(T_total, D)` + `cu_seqlens` | Unpack per sequence via `cu_seqlens` and verify `max_seqlen` | Omitting `cu_seqlens` causes cross-speaker attention leakage across sequences |
| GQA KV cache | `(L_lyr, 2, B, n_kv, T, d_k)` | `vLLM-Omni` PagedAttention: `(num_blocks, block_size, n_kv, d_k)`; HF: `(B, n_kv, T, d_k)` | Expand KV groups via `np.repeat(K, n_h // n_kv, axis=head_axis)` | Misusing `np.tile` pairs half the query heads with the wrong KV heads |
| First-Order Ambisonics (FOA) | `(4, N_sig)` ACN `[W, Y, Z, X]` | AmbiX (ACN/SN3D): `[W, Y, Z, X]`; FuMa: $[W/\sqrt{2}, X, Y, Z]$ | Reorder channels `[0, 2, 3, 1]` and multiply FuMa $W$ by $\sqrt{2}$ | Unconverted channels rotate azimuth by $90^\circ$ and invert elevation |

<a name="sec-19-2-2"></a>

### 19.2.2 Exact Mathematical Conversion Formulas Across Repositories

Six recurring cross-repository convention mismatches admit exact closed-form conversions, removing all guesswork during code audits and reproductions:

1. **HTK vs. Slaney Mel-scale conversion**: HTK uses a single logarithmic curve across the full band, whereas the Slaney scale used by Whisper and `librosa` is linear below $1000\ \mathrm{Hz}$, logarithmic above $1000\ \mathrm{Hz}$, and normalizes each triangular filter by area factor $2 / (f_{m+1} - f_{m-1})$:

$$\begin{aligned}
m_{\mathrm{HTK}}(f) &= 2595 \log_{10}\!\left(1 + \frac{f}{700}\right), \\
m_{\mathrm{Slaney}}(f) &= \begin{cases}
\dfrac{3 f}{200}, & f < 1000\ \mathrm{Hz}, \\[6pt]
15 + \dfrac{27}{\ln 6.4}\ln\!\left(\dfrac{f}{1000}\right), & f \ge 1000\ \mathrm{Hz}.
\end{cases}
\end{aligned} \tag{19-1}$$

2. **Even-level FSQ pre-shift rounding (Mentzer convention vs. Chapter 0 convention)**: When a dimension has an even level count $L_j$ (e.g., $L_j = 4$, half-width $h_j = (L_j - 1)/2 = 1.5$), rounding $h_j\tanh(z)$ directly reaches only $\{-1, 0, +1\}$, killing all boundary codes. One must either shift before rounding or apply the Mentzer offset $\delta_j = 0.5$ with $\psi_j = \operatorname{atanh}(\delta_j / \tilde{h}_j)$:

$$\begin{aligned}
d_j^{\mathrm{pre}} &= \operatorname{clip}\!\left(\operatorname{round}\!\bigl(h_j\tanh(z) + h_j\bigr),\; 0,\; L_j - 1\right) \in \{0, 1, \dots, L_j - 1\}, \\
\hat{z}_j^{\mathrm{Mentzer}} &= \operatorname{round}\!\bigl(\tilde{h}_j\tanh(z + \psi_j) - \delta_j\bigr),\qquad \tilde{h}_j = \frac{(L_j - 1)(1 - \varepsilon)}{2}.
\end{aligned} \tag{19-2}$$

3. **OT-CFM forward time $\tau:0\to 1$ vs. DDPM/Rectified reverse time $s:1\to 0$**: Setting $s = 1 - \tau$ along the path from noise $\mathbf{x}_0$ to data $\mathbf{x}_1$, the two velocity conventions are exact negatives of one another:

$$\mathbf{x}_\tau = (1 - \tau)\mathbf{x}_0 + \tau \mathbf{x}_1, \qquad \frac{\mathrm{d}\mathbf{x}_\tau}{\mathrm{d}\tau} = \mathbf{v}_{\mathrm{OT}}(\mathbf{x}_\tau, \tau) = -\,\mathbf{v}_{\mathrm{rev}}(\mathbf{x}_{1-s}, s) = \mathbf{x}_1 - \mathbf{x}_0 \tag{19-3}$$

4. **Two equivalent Classifier-Free Guidance (CFG) parameterizations**: This book uses Form A anchored at the unconditional velocity ($w_{\mathrm{cfg}} = 1$ is unguided). Several diffusion and music codebases use Form B anchored at the conditional velocity ($\alpha_{\mathrm{cfg}} = 0$ is unguided), linked strictly by $\alpha_{\mathrm{cfg}} = w_{\mathrm{cfg}} - 1$:

$$\tilde{\mathbf{v}}_{\mathrm{A}}(w_{\mathrm{cfg}}) = \mathbf{v}_u + w_{\mathrm{cfg}}(\mathbf{v}_c - \mathbf{v}_u) = \mathbf{v}_c + (w_{\mathrm{cfg}} - 1)(\mathbf{v}_c - \mathbf{v}_u) = \tilde{\mathbf{v}}_{\mathrm{B}}(\alpha_{\mathrm{cfg}}) \tag{19-4}$$

5. **Hop-normalized streaming RTF and queue backlog law**: For a streaming module with window duration $D_{\mathrm{win}}$, hop duration $D_{\mathrm{hop}}$, and per-step compute time $T_{\mathrm{comp}}$, the true real-time factor and accumulated queue lag after $T_{\mathrm{stream}}$ seconds satisfy:

$$\mathrm{RTF}_{\mathrm{hop}} = \frac{T_{\mathrm{comp}}}{D_{\mathrm{hop}}} = \frac{D_{\mathrm{win}}}{D_{\mathrm{hop}}}\,\mathrm{RTF}_{\mathrm{win}}, \qquad L_{\mathrm{queue}}(T_{\mathrm{stream}}) = \max\!\left(0,\; \bigl(\mathrm{RTF}_{\mathrm{hop}} - 1\bigr)\,T_{\mathrm{stream}}\right) \tag{19-5}$$

6. **Exact decimal bitrate vs. binary memory conversion ratios**: Memory budgets and audio network budgets must separate powers of $10^3$ from powers of $2^{10}$:

$$\frac{1\ \mathrm{MiB}}{1\ \mathrm{MB}} = \frac{2^{20}}{10^6} \approx 1.048576, \qquad \frac{1\ \mathrm{GiB}}{1\ \mathrm{GB}} = \frac{2^{30}}{10^9} \approx 1.073742, \qquad \frac{1\ \mathrm{KiB/s}}{1\ \mathrm{kbps}} = \frac{8 \times 1024}{1000} = 8.192 \tag{19-6}$$

---

<a name="sec-19-3"></a>

## 19.3 Core Technical Glossary (Covering Documents 0–21)

This glossary compiles 104 canonical technical terms spanning the entire monograph, organized into six thematic groups. Each entry pairs the standard English term with a concise engineering definition, its common abbreviation, and its authoritative home chapter.

#### Group 1: Signal Processing, Acoustic Front-Ends & Self-Supervised Representations (Chapters 0–2)

| Canonical English Term | Concise Definition & Engineering Scope | Abbrev. | Home Chapter |
|---|---|---|---|
| Nyquist Sampling Theorem / Spectral Aliasing | Bandlimit rule ($f_{\max} < f_s/2$) preventing high frequencies from folding into lower bins | — | Ch 0 §0.1 |
| Pulse-Code Modulation / Signal-to-Quantization-Noise Ratio | Uniform amplitude discretization of sampled waveforms and its $6.02 B_{\mathrm{bit}}+1.76\ \mathrm{dB}$ fidelity limit | PCM / SQNR | Ch 0 §0.1 |
| Short-Time Fourier Transform / Constant Overlap-Add | Windowed time–frequency decomposition and the unity-sum window condition for exact inversion | STFT / COLA | Ch 0 §0.2, Ch 2 |
| Log-Mel Spectrogram | Log-compressed energy across perceptually spaced triangular Mel frequency bands | Log-Mel | Ch 0 §0.2, Ch 2 |
| Cepstral Mean and Variance Normalization | Per-utterance or streaming zero-mean, unit-variance standardization of spectral features | CMVN | Ch 2 §2.1 |
| Causal Dilated 1D Convolution | Strictly left-padded dilated convolution expanding temporal receptive field without future lookahead | Causal Conv1d | Ch 0 §0.2, Ch 2 |
| Modality Rate Mismatch | Multi-order-of-magnitude frame-rate gap separating waveforms, Mel frames, audio tokens, and text | — | Ch 1 §1.2 |
| Voice Tax | Degradation in reasoning or instruction-following accuracy when an LLM operates on speech vs. text | — | Ch 1 §1.4, Ch 11 |
| Audio Language Model / Speech Language Model | Autoregressive or generative foundation model operating over general audio or speech streams | ALM / SLM | Ch 1 §1.1 |
| Omni Language Model (Any-to-Any MLLM) | Unified multimodal backbone ingesting and generating text, speech, audio, and visual streams jointly | OLM | Ch 1 §1.1, Ch 4 |
| Self-Supervised Speech Representation Learning | Pre-training speech encoders via masked prediction or contrastive targets without transcripts | Speech SSL | Ch 2 §2.3 |
| Cross-Modal Projector / Audio Adapter | Downsampling bridge projecting continuous acoustic encoder embeddings into LLM hidden space | Adapter | Ch 2 §2.4 |
| Continuous Integrate-and-Fire | Soft monotonic alignment module accumulating frame weights to emit variable-length token boundaries | CIF | Ch 2 §2.4 |
| Window-Level Querying Transformer | Fixed-query cross-attention bottleneck compressing local acoustic windows into compact embeddings | Q-Former | Ch 2 §2.4 |

#### Group 2: Neural Audio Codecs, Discrete Tokenizers & Vocoders (Chapter 3)

| Canonical English Term | Concise Definition & Engineering Scope | Abbrev. | Home Chapter |
|---|---|---|---|
| Vector-Quantized Variational Autoencoder | Autoencoder mapping continuous latents onto a finite discrete codebook via nearest-neighbor lookup | VQ-VAE | Ch 0 §0.3, Ch 3 |
| Straight-Through Estimator | Gradient bypass copying decoder input gradients directly across non-differentiable rounding or argmin | STE | Ch 0 §0.3, Ch 3 |
| Exponential Moving Average Codebook Update | Running-average centroid update stabilizing VQ codebooks without explicit codebook gradient descent | EMA | Ch 0 §0.3, Ch 3 |
| Codebook Collapse / Dead-Code Reset | Under-utilization of VQ entries and cluster-reinitialization remedies restoring active codebook entropy | — | Ch 0 §0.3, Ch 3 |
| Residual Vector Quantization | Multi-stage coarse-to-fine quantization where each codebook encodes the residual error of prior stages | RVQ | Ch 0 §0.3, Ch 3 |
| Split Residual Vector Quantization | Parallel factorization isolating a semantic first stream from residual acoustic quantization streams | Split-RVQ | Ch 3 §3.3 |
| Finite Scalar Quantization / Lookup-Free Quantization | Implicit hypercube grid quantization eliminating explicit lookup tables and codebook collapse | FSQ / LFQ | Ch 0 §0.3, Ch 3 |
| Binary Spherical Quantization | Unit-hypersphere binary quantization bounding distortion and enabling compact bit-level latents | BSQ | Ch 3 §3.2 |
| Semantic-Acoustic Distillation | Aligning early codec layers to SSL semantic teachers while preserving fine acoustic detail in deeper layers | — | Ch 3 §3.3 |
| Multi-Resolution STFT Loss | Sum of spectral convergence and log-magnitude errors across multiple FFT window lengths | MR-STFT | Ch 3 §3.1 |
| Checkerboard Upsampling Artifacts | Periodic high-frequency tonal noise caused by uneven overlap in transposed-convolution decoders | — | Ch 3 §3.5 |
| Complementary Overlap-Add Streaming Decoding | Chunked synthesis cross-fading overlapping edges to eliminate block-boundary phase clicks | OLA | Ch 3 §3.5, Ch 12 |
| Neural Vocoder | Neural decoder reconstructing high-fidelity time-domain waveforms from Mel spectra or codec latents | — | Ch 3 §3.5 |

#### Group 3: Omni Backbones, ASR, TTS, Audio Understanding & AV Generation (Chapters 4–8)

| Canonical English Term | Concise Definition & Engineering Scope | Abbrev. | Home Chapter |
|---|---|---|---|
| Grouped-Query Attention | Attention variant sharing each KV head across a group of $g_{\mathrm{gqa}}$ query heads to cut KV bandwidth | GQA | Ch 0 §0.2, Ch 4 |
| Rotary Position Embedding | Complex-plane pairwise rotation encoding relative token displacement inside attention dot products | RoPE | Ch 0 §0.2, Ch 4 |
| Time-Aligned Multimodal RoPE | 3D rotary position scheme anchoring text, audio, and video on a shared physical wall-clock grid | TMRoPE | Ch 0 §0.2, Ch 4 |
| Multi-Stream Delay Pattern | Staggering fine codebook streams by $\Delta_q$ steps so coarser codebooks condition finer ones causally | — | Ch 0 §0.4, Ch 4 |
| Residual Quantization Transformer (Temporal + Depth) | Hierarchical backbone coupling a slow temporal Transformer with a fast per-frame depth Transformer | RQ-Transformer | Ch 4 §4.1 |
| Inner Monologue Text Prefix | Generating silent text tokens aligned ahead of audio tokens to stabilize spoken semantics and factuality | — | Ch 4 §4.2, Ch 9 §9.3 |
| Thinker–Talker Decoupled Architecture | Dual-system backbone separating high-level semantic reasoning (Thinker) from low-latency speech synthesis (Talker) | Thinker–Talker | Ch 4 §4.3 |
| Sparse Mixture-of-Experts Routing | Conditional per-token routing activating a sparse subset of feed-forward experts to scale capacity cheaply | MoE | Ch 4 §4.4, Ch 11 |
| Gated DeltaNet Hybrid Attention | Hybrid architecture interleaving linear-complexity gated delta-rule layers with full attention layers | — | Ch 4 §4.4 |
| Connectionist Temporal Classification | Alignment-free sequence loss marginalizing all monotonic frame-to-label paths using blank tokens | CTC | Ch 0 §0.4, Ch 5 |
| Recurrent Neural Network Transducer | Streaming sequence-to-sequence architecture combining encoder, prediction network, and joint lattice | RNN-T | Ch 5 §5.1 |
| Inverse Text Normalization | Post-ASR conversion mapping spoken-form words into written numerals, dates, currencies, and symbols | ITN | Ch 5 §5.2 |
| Permutation Invariant / Serialized Output Training | Multi-speaker ASR training objectives resolving speaker-assignment ambiguity via optimal matching or serialization | PIT / SOT | Ch 5 §5.4 |
| Speaker Diarization / Speaker Verification | Partitioning multi-speaker audio by "who spoke when" vs. authenticating speaker identity via embeddings | SD / SV | Ch 5 §5.4 |
| Optimal-Transport Conditional Flow Matching | Simulation-free generative training regressing constant-velocity straight-line ODE trajectories from noise to data | OT-CFM | Ch 0 §0.5, Ch 6, 8 |
| Classifier-Free Guidance / Dual-CFG | Inference-time velocity extrapolation amplifying single-modality or dual-modality conditioning alignment | CFG / Dual-CFG | Ch 0 §0.5, Ch 6, 8 |
| Zero-Shot Voice Cloning | Synthesizing speech in an unseen speaker's timbre from a few seconds of reference prompt audio | — | Ch 6 §6.1–6.2 |
| Grapheme-to-Phoneme Conversion | Mapping written orthography into phonetic transcriptions to disambiguate heteronyms and polyphones | G2P | Ch 6 §6.3 |
| Computer-Assisted Pronunciation Training | Phoneme-level pronunciation scoring via Goodness-of-Pronunciation posteriors and forced alignment | CAPT / GOP | Ch 6 §6.4 |
| Contrastive Language-Audio Pretraining | Dual-encoder InfoNCE alignment embedding general audio clips and text captions into a shared space | CLAP | Ch 7 §7.1 |
| Speech Emotion Recognition & Paralinguistics | Classifying affective state, prosody, laughter, hesitation, and non-verbal vocal cues | SER | Ch 7 §7.3 |
| Audio Chain-of-Thought Inverted Scaling | Failure mode where verbose text reasoning overwrites acoustic memory and hurts auditory QA accuracy | Audio-CoT | Ch 7 §7.4 |
| Mechanistic Interpretability / Audio Sparse Autoencoder | Probing internal audio representations and decomposing polysemantic activations into monosemantic features | AudioSAE | Ch 7 §7.5 |
| Diffusion Transformer with AdaLN-Zero | Transformer denoising backbone injecting timestep and conditioning via zero-initialized adaptive layer norm | DiT / AdaLN-Zero | Ch 8 §8.1 |
| Promptable Universal Audio Separation | Extracting target sound stems conditioned on text descriptions, visual spans, or temporal prompts | SAM Audio | Ch 8 §8.4 |

#### Group 4: Full-Duplex Dialogue, Voice Agents & Production Engineering (Chapters 9–10)

| Canonical English Term | Concise Definition & Engineering Scope | Abbrev. | Home Chapter |
|---|---|---|---|
| Spoken Dialogue Model | End-to-end conversational model processing and generating interactive spoken turns directly | SDM | Ch 1, Ch 9 |
| Turn-Constructional Unit / Transition-Relevance Place | Linguistic unit of conversational speech and the natural boundary where speaker handoff becomes appropriate | TCU / TRP | Ch 9 §9.1 |
| Five-State Full-Duplex FSM (`IDLE/LISTEN/WAIT/SPEAK/DUAL`) | Deterministic dialogue controller governing listening, turn-hold, speaking, and overlapped states | 5-State FSM | Ch 9 §9.1 |
| Voice Activity Detection | Frame-level acoustic classifier distinguishing active human speech from silence and background noise | VAD | Ch 9 §9.2 |
| Semantic End-of-Turn Prediction | Context-aware prediction separating mid-thought pauses from genuine conversational turn completion | EOT | Ch 9 §9.2 |
| Backchanneling | Brief listener acknowledgments (e.g., "uh-huh", "yeah") that signal attention without claiming the floor | BC | Ch 9 §9.1 |
| Barge-In & Interruption Handling | Detecting genuine user interruptions mid-utterance, halting playback, and cleanly updating context | Barge-In | Ch 9–10 |
| Time-Division Multiplexing Full-Duplex | Interleaving user and system streams across alternating slots on a unified causal timeline | TDM | Ch 9 §9.3 |
| Continuous-Time Markov Chain Turn Hazard | Stochastic rate-matrix model of state-transition hazards across silence, user, system, and overlap | CTMC | Ch 9 §9.4, App C §21.5 |
| Real-Time Voice Agent | Full production system integrating transport, speech intelligence, tool calling, and barge-in recovery | Voice Agent | Ch 1, Ch 10 |
| Cerebellum–Brain Dual-System Agent (`Gander`) | Architecture coupling a fast reflex conversational loop with an asynchronous slow reasoning and tool engine | — | Ch 10 §10.1 |
| Execution-Generation Fencing & `TaskLedger` | Monotonic generation counter cancelling stale async tool calls after user interruptions | — | Ch 10 §10.1 |
| Phantom Unplayed Context Rollback | Truncating generated tokens that never reached the user's ears from dialogue history on barge-in | — | Ch 10 §10.3 |
| Packet-Loss Concealment / Jitter Buffer | Receiver-side audio interpolation hiding dropped packets and adaptive buffering smoothing network jitter | PLC / JB | Ch 10 §10.2 |
| Bluetooth Hands-Free Profile (SCO/CVSD/mSBC) | Narrowband/wideband Bluetooth headset mic mode that truncates capture bandwidth to $3.4\text{–}7\ \mathrm{kHz}$ | HFP | Ch 10 §10.2, §10.3 |
| Acoustic Echo Cancellation / Echo Return Loss Enhancement | Adaptive loudspeaker-echo subtraction and the decibel measure of residual echo attenuation | AEC / ERLE | Ch 10 §10.3, Ch 14 |
| Voice-to-Voice Latency | End-to-end delay from user end-of-speech to first audible millisecond of agent response | V2V | Ch 1, Ch 10 |

#### Group 5: Data Engineering, Pre-Training, Audio RL, Streaming Serving, Quantization & Evaluation (Chapters 10a, 11–13)

| Canonical English Term | Concise Definition & Engineering Scope | Abbrev. | Home Chapter |
|---|---|---|---|
| Acoustic MinHash Near-Deduplication & LSH Banding | Scalable audio shingle hashing and band-threshold filtering removing near-duplicate clips before pre-training | MinHash / LSH | Ch 10a |
| Temperature-Scaled Multi-Domain Sampling | Resampling heterogeneous audio/text corpora via $p_d \propto N_d^{1/T_{\mathrm{mix}}}$ to balance low-resource domains | — | Ch 10a, Ch 11 §11.1 |
| Catastrophic Forgetting & Text Replay | Loss of text reasoning during speech adaptation and its mitigation via interleaved text replay | — | Ch 10a, Ch 11 §11.1 |
| Mixture of LoRA Experts | Modality- or task-routed low-rank adapters protecting base text weights during omni adaptation | MoLoRA | Ch 10a, Ch 11 §11.1 |
| Direct / Simple Preference Optimization | Closed-form offline preference alignment objectives avoiding explicit reward-model training | DPO / SimPO | Ch 11 §11.3, App C §21.1 |
| Group Relative Policy Optimization | Critic-free online RL normalizing rewards within each prompt's sampled rollout group | GRPO | Ch 11 §11.4, App C §21.1 |
| Group Sequence Policy Optimization | Sequence-level geometric-mean importance ratio variant eliminating long-audio token ratio variance | GSPO | Ch 11 §11.4, App C §21.1 |
| Zero-Variance Collapse | Degenerate RL batch where identical group rewards yield zero standardized advantage and dead gradients | — | Ch 11 §11.4, App C §21.1 |
| Differentiable Reward Optimization | Backpropagating differentiable acoustic/ASR rewards through discrete audio tokens via ST Gumbel-Softmax | DiffRO | Ch 11 §11.4, App C §21.1 |
| Modality-Grounded Reasoning Distillation | Distilling concise reasoning traces anchored directly to acoustic evidence to prevent text-prior drift | MGRD | Ch 7, Ch 11 §11.5 |
| Factorized Dynamic Reward Duplex Alignment | Preference optimization balancing response latency, false-interruption rate, and conversational flow | DuplexPO / FCDR | Ch 9, Ch 11 §11.5 |
| Prefill–Decode Hardware Roofline Model | Analytical compute-vs-HBM-bandwidth bottleneck model governing prefill and autoregressive decode throughput | Roofline | Ch 12 §12.1 |
| Disaggregated Serving & SM Spatial Partitioning | Separating Thinker prefill/decode from Talker/vocoder across GPUs or partitioned streaming multiprocessors | — | Ch 12 §12.2 |
| Few-Step Consistency / MeanFlow / LSD Distillation | Compressing multi-step flow-matching ODE trajectories into 1–4 deterministic inference steps | MeanFlow / LSD | Ch 12 §12.4 |
| Sliding-Window KV Eviction & RoPE Suffix Shift | Bounded-memory streaming KV cache eviction with phase-preserving positional realignment | — | Ch 12 §12.5 |
| Three-Subsystem Heterogeneous Quantization | Assigning distinct bit widths to LLM backbone, audio encoder, and neural vocoder by Hessian sensitivity | — | Ch 12 §12.3, App C §21.6 |
| Lexical Blindspot | Quantization failure mode preserving clean-ASR WER while silently destroying emotion, pitch, and paralinguistics | — | Ch 12 §12.3 |
| Real-Time Factor / Time-to-First-Audio | Compute-to-hop-duration ratio ($\mathrm{RTF} < 1$ required for real time) and initial synthesis latency | RTF / TTFA | Ch 12, Ch 13 |
| Fréchet Audio Distance | Wasserstein-2 distance between Gaussian-fitted reference and generated audio embedding distributions | FAD | Ch 8, Ch 13, App C §21.3 |
| Pause Take-Over Rate / Backchannel Resumption | Full-duplex timing metrics tracking accidental pause hijacks and recovery after user backchannels | TOR / BAR | Ch 9, Ch 13 |

#### Group 6: Spatial Acoustics, Continuous/Diffusion LMs, Safety & Frontier Domains (Chapters 14–18)

| Canonical English Term | Concise Definition & Engineering Scope | Abbrev. | Home Chapter |
|---|---|---|---|
| First-Order Ambisonics (AmbiX ACN/SN3D) | Four-channel spherical-harmonic 3D soundfield representation (`[W, Y, Z, X]`) invariant under rotation | FOA | Ch 14, App C §21.4 |
| Active Sound Intensity Vector & Diffuseness | Net acoustic energy-flux vector pointing toward sources and scalar ratio separating direct vs. reverberant fields | $\vec{I}_a / \psi$ | Ch 14, App C §21.4 |
| Sound Event Localization and Detection | Jointly detecting sound classes and estimating 3D direction-of-arrival trajectories over time | SELD | Ch 14, Ch 17 |
| SE–ASR Mismatch & Observation Adding | Recognition degradation from nonlinear denoiser artifacts and mitigation via mixing noisy input back in | OA | Ch 14 §14.1 |
| Generative Speech Enhancement & Restoration | Flow-matching or diffusion reconstruction of severely degraded, clipped, or bandwidth-limited speech | Gen-SE | Ch 14 §14.2 |
| Tokenizer-Free Continuous Latent Audio LM | Autoregressive model predicting continuous VAE or Mel vectors directly via flow/diffusion heads | CALM / MELLE | Ch 15 §15.2 |
| Absorbing-Mask Discrete Diffusion Audio LM | Non-autoregressive iterative unmasking model generating discrete audio tokens in parallel | MDLM / DIFFA | Ch 15 §15.3, App C §21.2 |
| Variance-Reduced Preference Optimization | Paired-mask Monte Carlo preference alignment lowering gradient variance in discrete diffusion LMs | VRPO | Ch 15 §15.3, App C §21.2 |
| Audio Jailbreak & Acoustic Prompt Injection | Adversarial waveforms or hidden acoustic cues bypassing safety policies in speech/omni models | — | Ch 16 §16.1 |
| Partial-Spoof Temporal Forgery Localization | Frame-level detection pinpointing short spliced or synthesized segments inside authentic recordings | PartialSpoof | Ch 16 §16.2 |
| Codec-Latent / Token-Intrinsic Watermarking | Imperceptible provenance signatures embedded directly inside codec latents or token sampling distributions | — | Ch 16 §16.3 |
| Real-Time Audio-Driven Talking Avatar | Low-latency facial motion and lip-sync rendering conditioned causally on streaming speech | — | Ch 17 §17.2 |
| Embodied Audio-Vision-Language-Action Model | Robotic control policy fusing acoustic cues (contact, speech, alarms) with vision and language for manipulation | Audio-VLA | Ch 17 §17.5 |
| Tonal Pitch Collapse & Code-Switching | Loss of lexical tone contours under low-bitrate quantization and mid-utterance multilingual switching | CS | Ch 18 §18.1 |
| Neural Speech Decoding & Articulatory Inversion | Reconstructing speech from cortical/muscle signals or estimating vocal-tract trajectories from audio | ECoG / sEMG | Ch 18 §18.3 |
| Bioacoustics & Industrial Anomaly Detection | Acoustic foundation models applied to animal vocalization monitoring and predictive machine-fault detection | ASD | Ch 18 §18.4 |

---

<a name="sec-19-4"></a>

## 19.4 Four Core Formula Quick-Reference Cards

This section condenses the most frequently consulted equations of the monograph into four subsystem reference cards. Every formula adheres strictly to global rules `N1`–`N8` for fast derivation checks, capacity sizing, and on-call troubleshooting.

<a name="sec-19-4-1"></a>

### 19.4.1 Card 1: Signal Front-End, STFT, Mel Spectrogram, and Convolutional Receptive Field

1. **Nyquist aliasing, PCM quantization SNR, and bitrate arithmetic**: Raw PCM audio at sampling rate $f_s$, bit depth $B_{\mathrm{bit}}$, and $C$ channels compared against $Q$-level discrete audio tokens:

$$\begin{aligned}
f_{\mathrm{alias}}(f, f_s) &= \left\lvert f - \operatorname{round}\!\left(\frac{f}{f_s}\right) f_s \right\rvert, \qquad
\mathrm{SQNR}_{\mathrm{dB}} \approx 6.0206\,B_{\mathrm{bit}} + 1.7609\ \mathrm{dB}, \\
R_{\mathrm{PCM}} &= f_s B_{\mathrm{bit}} C, \qquad
R_{\mathrm{aud}} = f_r \sum_{q=1}^{Q} \log_2 V_q.
\end{aligned} \tag{19-7}$$

2. **STFT perfect reconstruction (COLA) and stable Log-Mel spectrogram**: A periodic (DFT-even) Hann window at $50\%$ overlap ($H = N_{\mathrm{win}}/2$) satisfies linear COLA $\sum_\ell w_{\mathrm{win}}[n - \ell H] = 1.0$. Under identical analysis and synthesis windows, $\sum_\ell w_{\mathrm{win}}^2[n - \ell H]$ oscillates over $[0.5, 1.0]$ at $50\%$ overlap; squared COLA requires $75\%$ overlap ($25\%$ hop, constant $1.5$) or a root-Hann window at $50\%$ overlap (constant $1.0$). Clamping the energy floor prevents $-\infty$ and exploding gradients in digital silence:

$$\begin{aligned}
X[k,\ell] &= \sum_{n=0}^{N_{\mathrm{win}}-1} x[\ell H + n]\, w_{\mathrm{win}}[n]\, e^{-\mathrm{j} 2\pi k n / N_{\mathrm{fft}}}, \\
\mathbf{M}_{\mathrm{mel}} &= \ln\!\left(\max\!\left(\mathbf{W}_{\mathrm{mel}} \lvert \mathbf{X}\rvert^2,\; \varepsilon_{\mathrm{floor}}\right)\right).
\end{aligned} \tag{19-8}$$

3. **Multi-layer 1D conv cumulative stride, receptive field, and causal left padding**: Given $L$ layers with kernel width $k_l$, stride $s_l$, dilation $d_l$, and base $S_0 = 1, R_0 = 1$:

$$S_l = \prod_{j=1}^{l} s_j, \qquad R_l = R_{l-1} + (k_l - 1)\, d_l\, S_{l-1}, \qquad P_{\mathrm{left}}^{(l)} = (k_l - 1)\, d_l, \qquad P_{\mathrm{right}}^{(l)} = 0 \tag{19-9}$$

<a name="sec-19-4-2"></a>

### 19.4.2 Card 2: Neural Codecs, Multi-Stream Autoregression, GQA, and 3D TMRoPE

1. **VQ-VAE straight-through estimator and monotone expected RVQ residual decay**: For continuous encoder latent $\mathbf{z}_t$, per-stage residual updates and the straight-through backward pass are (residual energy decays monotonically in expectation under optimal centroids, and pointwise if $\mathbf{0} \in \mathcal{E}_q$):

$$\begin{aligned}
\mathbf{r}_{t,0} &= \mathbf{z}_t, \qquad a_{t,q} = \arg\min_{k} \|\mathbf{r}_{t,q-1} - \mathbf{e}_{q,k}\|_2^2, \qquad \mathbf{r}_{t,q} = \mathbf{r}_{t,q-1} - \mathbf{e}_{q,a_{t,q}}, \\
\hat{\mathbf{z}}_t &= \mathbf{z}_t + \operatorname{sg}\!\left[\sum_{q=1}^{Q}\mathbf{e}_{q,a_{t,q}} - \mathbf{z}_t\right], \qquad \mathbb{E}\!\left[\|\mathbf{r}_{t,q}\|_2^2\right] \le \mathbb{E}\!\left[\|\mathbf{r}_{t,q-1}\|_2^2\right].
\end{aligned} \tag{19-10}$$

2. **Multi-stream delay-pattern joint probability and lookahead cost**: With codebook-$q$ delay offset $\Delta_q \in \mathbb{Z}_{\ge 0}$, total rollout steps equal $T + \max_q \Delta_q$ and first-frame full-codebook lookahead equals $\max_q \Delta_q / f_r$:

$$P(\mathbf{a}_{1:T,1:Q}) = \prod_{s=1}^{T + \Delta_{\max}} \prod_{q=1}^{Q} P\!\left(a_{s-\Delta_q,\, q} \,\Big|\, \{a_{s'-\Delta_{q'},\, q'} : s' < s\}\right) \tag{19-11}$$

3. **GQA attention, 1D RoPE relative-shift invariance, and KV-cache byte ledger**: With frequencies $\theta_j = \theta_{\mathrm{base}}^{-2(j-1)/d_k}$, text-only 3D TMRoPE at $(t,t,t)$ reduces identically to 1D RoPE:

$$\begin{aligned}
\mathbf{R}(\theta_j m)^\top \mathbf{R}(\theta_j n) &= \mathbf{R}\!\bigl(\theta_j(n - m)\bigr), \\
\mathrm{VRAM}_{\mathrm{KV}} &= 2 \cdot L_{\mathrm{lyr}} \cdot B \cdot n_{\mathrm{kv}} \cdot T \cdot d_k \cdot \frac{b_{\mathrm{kv}}}{8}\ \mathrm{bytes}.
\end{aligned} \tag{19-12}$$

<a name="sec-19-4-3"></a>

### 19.4.3 Card 3: CTC/RNN-T Alignment, OT-CFM Flow Matching, and Audio Reinforcement Learning

1. **CTC path-collapsing likelihood and exact logit gradient**: Over expanded target sequence $\mathbf{y}' = (\varnothing, y_1, \varnothing, \dots, y_U, \varnothing)$, forward–backward summation yields total likelihood and exact gradients:

$$P(\mathbf{y}\mid \mathbf{X}) = \sum_{\boldsymbol{\pi}\in \mathcal{B}^{-1}(\mathbf{y})} \prod_{t=1}^{T} p_{t,\pi_t}, \qquad \frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{t,k}} = p_{t,k} - \frac{1}{P(\mathbf{y}\mid \mathbf{X})}\sum_{s:\, y'_s = k} \alpha_t(s)\,\beta_t(s) \tag{19-13}$$

2. **OT-CFM straight-line flow matching and Dual-CFG**: Under Rule `N2`'s default direction, flow time $\tau \in [0, 1]$ transports Gaussian noise $\mathbf{x}_0$ linearly to target data $\mathbf{x}_1$:

$$\begin{aligned}
\mathcal{L}_{\mathrm{CFM}}(\theta) &= \mathbb{E}_{\tau,\mathbf{x}_0,\mathbf{x}_1}\!\left[\big\|\mathbf{v}_\theta(\mathbf{x}_\tau,\tau,\mathbf{c}) - (\mathbf{x}_1 - \mathbf{x}_0)\big\|_2^2\right], \\
\tilde{\mathbf{v}} &= \mathbf{v}(\varnothing,\varnothing) + w_1\bigl(\mathbf{v}(\mathbf{c}_1,\varnothing) - \mathbf{v}(\varnothing,\varnothing)\bigr) + w_2\bigl(\mathbf{v}(\mathbf{c}_1,\mathbf{c}_2) - \mathbf{v}(\mathbf{c}_1,\varnothing)\bigr).
\end{aligned} \tag{19-14}$$

   **Absorbing-mask discrete diffusion (MDLM) ELBO (Rule `N2` reverse-time conversion)**: Reversing OT-CFM's axis, Chapter 15 §15.3 and Appendix C Eq. `(21-19)` use forward masking time $\tau_{\mathrm{mask}} = 1 - \tau \in [0, 1]$ transporting clean discrete tokens $\mathbf{x}_0$ toward `[M]` ($\tau_{\mathrm{mask}}=0$ clean $\to \tau_{\mathrm{mask}}=1$ fully masked), yielding the continuous-time variational bound:

$$-\ln p_\theta(\mathbf{x}_0) \le \int_0^1 \frac{-\bar{\alpha}'_{\tau_{\mathrm{mask}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}}\,\mathbb{E}_{q(\mathbf{x}_{\tau_{\mathrm{mask}}}\mid \mathbf{x}_0)}\!\left[\sum_{i:\, x_{\tau_{\mathrm{mask}},i}=\mathrm{[M]}} -\ln p_\theta(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}})\right]\mathrm{d}\tau_{\mathrm{mask}}.$$

3. **Core objectives for DPO, GRPO, GSPO, and DiffRO** (full proofs in Appendix C §21.1):

$$\begin{aligned}
\mathcal{L}_{\mathrm{DPO}}(\theta) &= -\mathbb{E}\!\left[\ln \sigma\!\left(\beta_{\mathrm{DPO}}\ln\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)} - \beta_{\mathrm{DPO}}\ln\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right)\right], \\
\hat{A}_j &= \frac{r_j - \mu_R}{\sigma_R + \delta}, \qquad s_j(\theta) = \left(\frac{\pi_\theta(y_j\mid x)}{\pi_{\mathrm{old}}(y_j\mid x)}\right)^{1/|y_j|}, \\
\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial z_{t,k}} &= \frac{1}{T_g}\,\tilde{y}_{t,k}\!\left(\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial \tilde{y}_{t,k}} - \sum_{v=1}^{V}\tilde{y}_{t,v}\,\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial \tilde{y}_{t,v}}\right).
\end{aligned} \tag{19-15}$$

<a name="sec-19-4-4"></a>

### 19.4.4 Card 4: Streaming Serving, Heterogeneous Quantization, Queueing Latency, and Evaluation Protocols

1. **Roofline arithmetic intensity and HBM-bandwidth concurrency ceiling**: With ridge point $I^* = P_{\max}/B_{\mathrm{HBM}}$, bit widths $b_w, b_a$ (converted to bytes via $b_w/8,\ b_a/8$), and context length $S$ per stream at frame rate $f_r$:

$$\begin{aligned}
I(M, d_{\mathrm{in}}, d_{\mathrm{out}}) &= \frac{2}{\dfrac{b_w / 8}{M} + \dfrac{b_a}{8}\!\left(\dfrac{1}{d_{\mathrm{in}}} + \dfrac{1}{d_{\mathrm{out}}}\right)} \\
&= \frac{16}{\dfrac{b_w}{M} + b_a\!\left(\dfrac{1}{d_{\mathrm{in}}} + \dfrac{1}{d_{\mathrm{out}}}\right)}, \\
C_{\max} &= \left\lfloor \frac{\dfrac{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}}{f_r} - W_{\mathrm{bytes}}}{S \cdot K_{\mathrm{tok}}} \right\rfloor
\end{aligned} \tag{19-16}$$

2. **Second-order Hessian quantization bound, KKT optimal bit allocation, and Kingman queueing delay** (full proofs in Appendix C §21.5–§21.6):

$$\begin{aligned}
\mathbb{E}[\Delta\mathcal{L}_\ell] &\approx \frac{\Delta_\ell^2}{24}\operatorname{Tr}(\mathbf{H}_\ell), \qquad
B_\ell^* = \bar{B} + \frac{1}{2}\log_2\!\left(\frac{\rho_\ell}{\prod_m \rho_m^{N_m / N_{\mathrm{tot}}}}\right), \\
W_q^{\mathrm{Kingman}} &\approx \frac{\rho_{\mathrm{util}}}{1 - \rho_{\mathrm{util}}}\cdot\frac{c_a^2 + c_s^2}{2}\cdot\mathbb{E}[S].
\end{aligned} \tag{19-17}$$

3. **Core audio evaluation definitions and PSD-safe FAD**: Keep original-reference `SIM-o` separate from reconstructed-reference `SIM-r`, and clip tiny negative eigenvalues $\lambda_k^+ = \max(\lambda_k, 0)$ after symmetric eigendecomposition:

$$\begin{aligned}
\mathrm{WER} &= \frac{N_S + N_D + N_I}{N_{\mathrm{ref}}}, \qquad \mathrm{SIM\text{-}o} = \frac{\mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{orig}}}{\|\mathbf{e}_{\mathrm{gen}}\|_2 \|\mathbf{e}_{\mathrm{orig}}\|_2}, \\
\mathrm{FAD}_{\mathrm{PSD}} &= \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g) - 2\sum_{k=1}^{d}\sqrt{\lambda_k^+\!\left(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}\right)}.
\end{aligned} \tag{19-18}$$

---

<a name="sec-19-5"></a>

## 19.5 Fifteen Numerical and Convention Trap Re-Calculations (E19-01–E19-15)

When translating textbook equations into production code, the costliest incidents rarely stem from poor algorithm choice. Far more often, they come from **half-precision overflow, silence underflow, scale mismatch, wrong tensor reshapes, sign inversions, and inconsistent evaluation rules**.

This section examines 15 recurring real-world traps across omni-modal and speech engineering. Each exercise pairs the flawed baseline against the canonical fix with exact reproducible numbers verified by [`verify_appendix_a.py`](../codes/chapters/appendix_a/verify_appendix_a.py).

![Figure 83: Error magnitude comparison across fifteen recurring audio and omni numerical/convention traps](../figures_en/fig83_appa_numerical_traps_error.png)

When reading **Figure 83**, group the 15 traps into three failure families. Group 1 (`E19-01`–`E19-05`) strikes acoustic front-ends, quantization, and tensor memory layouts, causing `NaN`, dead codes, or negative SNR.

Group 2 (`E19-06`–`E19-10`) hits generative ODE loops, real-time factors, memory billing, and speaker metrics, where scripts finish cleanly yet invert engineering conclusions. Group 3 (`E19-11`–`E19-15`) hides inside CTC decoding, causal convolutions, long-context RoPE, GQA broadcasting, and ASR text normalization, slipping past casual smoke tests.

All 15 verification exercises are grouped into two difficulty tiers below; run `.venv/bin/python -m codes.chapters.appendix_a.verify_appendix_a` to audit every figure locally:

| Exercise Tier | IDs | Prerequisites & Core Scope |
|---|---|---|
| **Core & Foundational Exercises** | `E19-01`–`E19-03`, `E19-05`, `E19-08`, `E19-09`, `E19-11`, `E19-12`, `E19-15` | Mixed-precision stability, Log-Mel/filterbanks, tensor axes, hop-normalized RTF, binary units, CTC collapsing, causal convs, and WER normalization |
| **★ Advanced & Frontier Exercises** | `E19-04`, `E19-06`, `E19-07`, `E19-10`, `E19-13`, `E19-14` | Even-level FSQ dead codes, OT-CFM sign flips, CFG parameterization, `SIM-o`/`SIM-r` geometry, long-context RoPE decoherence, and GQA KV-head broadcasting |

<a name="sec-19-5-1"></a>

### 19.5.1 Front-End Numerical Stability, Quantization, and Tensor Axis Traps (E19-01–E19-05)

<a id="e19-01"></a>

#### E19-01: Half-Precision Softmax Exponential Overflow and Log-Sum-Exp Stabilization

Take baseline logits $\mathbf{z} = [2.0, 1.0, 0.0]^\top$, shifted during mixed-precision residual accumulation to $\mathbf{z} + 100$ (`float16`) and $\mathbf{z} + 1000$ (`float64`). Given that the largest finite `float16` value is $65{,}504$, find the `float16` exponential overflow threshold, explain why naive $\exp(z_i)/\sum_j \exp(z_j)$ fails on both shifted inputs, and compute the max-shifted stabilized probabilities and errors.

**Reference Answer**: The safe exponential ceiling in `float16` is only $\ln 65504 \approx 11.0899$ (and $\approx 709.78$ in `float64`). Consequently, naive exponentiation overflows to $+\infty$ on both $\mathbf{z} + 100$ (`float16`) and $\mathbf{z} + 1000$ (`float64`), producing `inf / inf = NaN` in both precisions.

Subtracting $m = \max_j z_j$ before exponentiation and accumulating in `float32/float64` exploits Softmax shift invariance:

$$
\mathrm{softmax}(\mathbf{z})_i = \frac{e^{z_i - m}}{\sum_j e^{z_j - m}} = \frac{[e^0, e^{-1}, e^{-2}]_i}{1 + e^{-1} + e^{-2}} \approx [0.665241,\; 0.244728,\; 0.090031].
$$

Both `float16` and `float64` shifted inputs recover the reference probabilities with $0.0$ maximum error. Production Softmax and cross-entropy kernels must always embed max-subtraction with high-precision accumulation.

<a id="e19-02"></a>

#### E19-02: Log-Mel Silence Underflow, Dynamic-Range Distortion, and Gradient Explosion

Consider a Mel frame energy sequence $\mathbf{E} = [1.0, 0.25, 10^{-4}, 0.0]$ whose last frame is exact digital silence. Compare three front ends: (a) bare $\ln E$; (b) additive $\ln(E + 10^{-12})$; and (c) floor clamping $\ln\max(E, 10^{-5})$. Evaluate silence values, dynamic range, derivative at $E = 0$, and the resulting $L_2$ CMVN shift across the three active speech frames.

**Reference Answer**: Bare $\ln 0$ immediately emits $-\infty$ and corrupts downstream tensors. Comparing the two finite guards reveals a sharp numerical gap:

| Stabilization Guard | Silence Floor Value | Dynamic Range | Gradient at $E=0$ | Practical Impact |
|---|---|---|---|---|
| Additive $\ln(E + 10^{-12})$ | $-27.6310\ \mathrm{nats}$ | $27.6310\ \mathrm{nats}$ | $1.0 \times 10^{12}$ | Skews utterance stats; backprop gradient spikes |
| Clamp $\ln\max(E, 10^{-5})$ | $-11.5129\ \mathrm{nats}$ | $11.5129\ \mathrm{nats}$ | $0.0$ | Cuts dynamic range $>2.4\times$; zero dead-zone gradient |

The extreme $-27.6310\ \mathrm{nats}$ outlier pulls per-utterance CMVN statistics so hard that active speech frames shift by $0.825242$ in $L_2$ norm. Acoustic front ends should enforce explicit energy floor clamping (such as $10^{-5}$) to bound feature scale and silence gradients cleanly.

<a id="e19-03"></a>

#### E19-03: HTK vs. Slaney Mel-Filterbank Mismatch Across Pretrained Encoders

At $f_s = 16\ \mathrm{kHz}$, $N_{\mathrm{fft}} = 512$, and $B_{\mathrm{mel}} = 80$, compute HTK and Slaney (Whisper default, with area normalization $2 / (f_r - f_l)$) Log-Mel spectra on one voiced frame ($f_0 = 140\ \mathrm{Hz}$) containing three formants at $700$, $1{,}200$, and $2{,}500\ \mathrm{Hz}$. Report bin 10's center-frequency shift, peak center difference and bin index, $F_1$ peak bin shift, and Log-Mel MAE.

**Reference Answer**: HTK follows $2595\log_{10}(1 + f / 700)$ across the entire band, whereas Slaney spaces bins linearly below $1\ \mathrm{kHz}$, logarithmically above $1\ \mathrm{kHz}$, and scales triangles by inverse bandwidth. Evaluating both on the identical voiced frame yields:

- **Center-frequency shift**: Bin 10 jumps from $285.65\ \mathrm{Hz}$ (HTK) to $409.63\ \mathrm{Hz}$ (Slaney); maximum discrepancy reaches $262.15\ \mathrm{Hz}$ at bin 63.
- **Spectral mismatch**: The $700\ \mathrm{Hz}$ $F_1$ peak shifts from bin $21$ (HTK) to bin $18$ (Slaney), and area normalization drives full-spectrum Log-Mel MAE to $3.4452\ \mathrm{nats}$.

Reusing any pretrained audio encoder across repositories requires byte-for-byte verification of both Mel frequency scale and filterbank area normalization.

<a id="e19-04"></a>

#### E19-04: ★ 68.36% Dead-Code Trap from Naive Rounding in Even-Level FSQ

Implement even-level Finite Scalar Quantization ($L = 4$, half-width $h = 1.5$) over $z \in [-6, 6]$ using four variants: (a) rounding $1.5\tanh(z)$ directly; (b) rounding $2.0\tanh(z)$; (c) pre-shift rounding $\operatorname{round}(1.5\tanh(z) + 1.5) - 1.5$; and (d) Mentzer offset $\psi = \operatorname{atanh}(0.5 / \tilde{h})$. Compute active level counts, 4D `[4, 4, 4, 4]` dead-code percentage for (a), symmetric mean error for (c), and output at $z = 0$ for (d).

**Reference Answer**: Because $\tanh(z) \in (-1, +1)$ strictly, $1.5\tanh(z)$ never hits $\pm 1.5$ with positive measure, so direct rounding reaches only $\{-1, 0, +1\}$ ($3$ levels). In a 4D codebook, active states shrink from $4^4 = 256$ to $3^4 = 81$, leaving

$$
R_{\mathrm{dead}} = \left(1 - \frac{3^4}{4^4}\right)\times 100\% = \frac{175}{256}\times 100\% = 68.3594\%
$$

of codes permanently dead. Scaling by $L / 2 = 2.0$ instead emits $5$ levels $\{-2, -1, 0, +1, +2\}$, causing out-of-bounds index errors. Both pre-shift rounding and Mentzer's offset cover all $4$ levels cleanly: pre-shift attains $0.0$ symmetric mean error over $\{-1.5, -0.5, +0.5, +1.5\}$, while Mentzer maps $z = 0$ cleanly to $0.0$ away from half-integer tie boundaries.

<a id="e19-05"></a>

#### E19-05: Silent Negative SNR from Using `reshape` Between `(B, Q, T)` and `(B, T, Q)`

An `EnCodec / Mimi`-style discrete code tensor has shape $(B, Q, T) = (2, 8, 8)$ with $Q = 8$ geometrically decaying RVQ codebooks (scale $0.65^q$), while the downstream decoder expects time-first layout $(B, T, Q)$. Compare misusing `reshape(2, 8, 8)` against proper axis transposition (`swapaxes` / `transpose`) on token mismatch rate, reconstructed feature SNR, and round-trip error.

**Reference Answer**: Because $Q = T = 8$ forms a square inner slice, `reshape(2, 8, 8)` passes shape validation silently without raising an exception, yet reads row-major memory across mismatched time frames and quantizer depths.

Measurements show that `reshape` scrambles $82.81\%$ of token coordinates and collapses decoded feature SNR to $-2.2324\ \mathrm{dB}$ (error power exceeds signal power). Replacing `reshape` with `swapaxes(1, 2)` or `transpose(0, 2, 1)` restores exact $0.0$ reconstruction error. Always transpose explicitly and unit-test axis bridges using non-square shapes ($Q \ne T$).

<a name="sec-19-5-2"></a>

### 19.5.2 Flow Direction, CFG, Real-Time Factor, Unit, and Speaker Metric Traps (E19-06–E19-10)

<a id="e19-06"></a>

#### E19-06: ★ Velocity Sign Inversion Between OT-CFM $\tau:0\to 1$ and DDPM $t:1\to 0$

Start from 2D noise $\mathbf{x}_0 = [-1.0, 0.5]^\top$ targeting data $\mathbf{x}_1 = [2.0, -1.5]^\top$ over $4$ Euler steps ($\Delta \tau = 0.25$). Using Eq. `(19-3)`, compare: (a) forward integration with $\mathbf{v}_{\mathrm{OT}} = \mathbf{x}_1 - \mathbf{x}_0$; (b) reverse subtraction of $\mathbf{v}_{\mathrm{rev}} = \mathbf{x}_0 - \mathbf{x}_1$; and (c) feeding $\mathbf{v}_{\mathrm{rev}}$ into a forward `+ dt * v` loop. Find terminal endpoints and Euclidean errors.

**Reference Answer**: The true chord vector is $\mathbf{x}_1 - \mathbf{x}_0 = [3.0, -2.0]^\top$ with Euclidean length $\sqrt{3^2 + (-2)^2} = \sqrt{13} \approx 3.6056$.

- **Canonical paths (a) and (b)**: Adding $\Delta\tau(\mathbf{x}_1 - \mathbf{x}_0)$ forward or subtracting $\Delta\tau(\mathbf{x}_0 - \mathbf{x}_1)$ backward lands exactly on $\mathbf{x}_1 = [2.0, -1.5]^\top$ with $0.0$ error.
- **Sign-flip bug (c)**: Adding $\mathbf{v}_{\mathrm{rev}}$ forward pushes the trajectory to the mirrored opposite point

$$
\mathbf{x}_{\mathrm{flip}} = \mathbf{x}_0 + (\mathbf{x}_0 - \mathbf{x}_1) = 2\mathbf{x}_0 - \mathbf{x}_1 = [-4.0,\; 2.5]^\top.
$$

The resulting terminal error is $\|\mathbf{x}_{\mathrm{flip}} - \mathbf{x}_1\|_2 = 2\sqrt{13} \approx 7.211103$—exactly twice the chord length. Always lock time direction and velocity sign when bridging OT-CFM and DDPM repositories.

<a id="e19-07"></a>

#### E19-07: ★ Accidental Over-Guidance from Mixing CFG Form A ($w$) and Form B ($\alpha = w - 1$)

Given unconditional velocity $\mathbf{v}_u = [0.4, -0.2]^\top$, conditional velocity $\mathbf{v}_c = [1.6, 0.8]^\top$, and target guidance $w_{\mathrm{cfg}} = 3.0$, compare Form A ($\mathbf{v}_u + w(\mathbf{v}_c - \mathbf{v}_u)$) against Form B ($\mathbf{v}_c + \alpha(\mathbf{v}_c - \mathbf{v}_u)$). Verify equivalence via Eq. `(19-4)`, then compute effective guidance and $L_2$ velocity error when passing $3.0$ or $1.0$ raw into Form B.

**Reference Answer**: The guidance difference vector $\Delta \mathbf{v} = \mathbf{v}_c - \mathbf{v}_u = [1.2, 1.0]^\top$ has Euclidean norm $\|\Delta\mathbf{v}\|_2 = \sqrt{2.44} \approx 1.562050$.

- **Converted Form B**: Setting $\alpha = w - 1 = 2.0$ via Eq. `(19-4)` matches Form A at $[4.0, 2.8]^\top$ (norm $4.882622$) to machine precision ($8.88 \times 10^{-16}$).
- **Raw pass of $3.0$**: Form B secretly enforces $w_{\mathrm{eff}} = 4.0$, inflating the velocity norm to $6.440497$ with $L_2$ error $1.562050$ and risking vocoder high-frequency clipping.
- **Misconfigured unguided pass**: Passing $1.0$ to Form B expecting no guidance secretly applies $2\times$ guidance, producing the exact same $1.562050$ error. Always verify whether unguided inference corresponds to $1$ or $0$ before porting hyperparameters.

<a id="e19-08"></a>

#### E19-08: Dividing Streaming RTF by Overlapping Window Length Instead of Hop Duration

A streaming speech processor uses an overlapping window $D_{\mathrm{win}} = 320\ \mathrm{ms}$, hop $D_{\mathrm{hop}} = 80\ \mathrm{ms}$, and measured step compute time $T_{\mathrm{comp}} = 100\ \mathrm{ms}$. Compare erroneous window-normalized $\mathrm{RTF}_{\mathrm{win}}$ against canonical hop-normalized $\mathrm{RTF}_{\mathrm{hop}}$ (Eq. `(19-5)`), report both $\mathrm{RTFx}$ speeds, and compute the backlog accrued over $T_{\mathrm{stream}} = 10\ \mathrm{s}$.

**Reference Answer**: Dividing compute time by window length fabricates an illusory real-time margin:

$$
\mathrm{RTF}_{\mathrm{win}} = \frac{100}{320} = 0.3125 \quad (\mathrm{RTFx}_{\mathrm{win}} = 3.20).
$$

Because new audio arrives every $80\ \mathrm{ms}$, Eq. `(19-5)` reveals that the true hop-normalized load exceeds real time:

$$
\mathrm{RTF}_{\mathrm{hop}} = \frac{100}{80} = 1.2500 > 1 \quad (\mathrm{RTFx}_{\mathrm{hop}} = 0.80).
$$

Each hop accrues $20\ \mathrm{ms}$ of compute debt; across $10\ \mathrm{s}$ ($125$ hops), unrecoverable queue lag grows to

$$
L_{\mathrm{queue}}(10\ \mathrm{s}) = (1.25 - 1.0) \times 10{,}000 = 2{,}500.0\ \mathrm{ms}.
$$

Streaming pipelines must always normalize RTF by incremental hop duration rather than overlapping window span.

<a id="e19-09"></a>

#### E19-09: Binary `MiB/GiB` vs. Decimal `MB/GB` Memory and Bitrate Accounting Errors

(1) Using Eq. `(19-6)`, compute percentage premiums of `GiB` over `GB` and `MiB` over `MB`. Convert $24.5\ \mathrm{GB}$ into `GiB`, then compute the decimal `GB` footprint and OOM deficit (in `MiB`) when allocating $23.0\ \mathrm{GiB}$ inside a decimal $24\ \mathrm{GB}$ memory pool. (2) Convert `Mimi`'s $1.1\ \mathrm{kbps}$ bitrate into true $\mathrm{B/s}$ and compute the error factor from mistaking it for $1.1\ \mathrm{KiB/s}$.

**Reference Answer**: (1) Eq. `(19-6)` shows `GiB` exceeds `GB` by $7.3742\%$ and `MiB` exceeds `MB` by $4.8576\%$:

- $24.5\ \mathrm{GB}$ converts to only $24.5 \times 10^9 / 2^{30} \approx 22.8174\ \mathrm{GiB}$.
- Conversely, allocating $23.0\ \mathrm{GiB}$ consumes $23.0 \times 2^{30} / 10^9 \approx 24.6961\ \mathrm{GB}$, immediately triggering an OOM deficit of $(24 \times 10^9 - 23 \times 2^{30}) / 2^{20} \approx -663.82\ \mathrm{MiB}$ inside a $24\ \mathrm{GB}$ pool.

(2) Audio bitrates follow decimal bits per second: $1.1\ \mathrm{kbps}$ equals $1.1 \times 1000 / 8 = 137.50\ \mathrm{B/s}$. Treating $1.1\ \mathrm{kbps}$ as $1.1\ \mathrm{KiB/s}$ ($1{,}126.4\ \mathrm{B/s}$) inflates network and storage budgets by exactly $8.192\times$.

<a id="e19-10"></a>

#### E19-10: ★ Inflated Speaker Similarity from Substituting `SIM-r` for `SIM-o`

In a 192-D unit speaker-embedding space, let the clean prompt embedding be unit vector $\mathbf{e}_o$, codec coloration be orthogonal drift $\alpha_{\mathrm{codec}} \mathbf{u}_c$ ($\alpha_{\mathrm{codec}} = 0.55$), and acoustic synthesis error be orthogonal drift $\beta_{\mathrm{syn}} \mathbf{u}_s$ ($\beta_{\mathrm{syn}} = 0.40$). With reconstructed prompt $\mathbf{e}_r \propto \mathbf{e}_o + \alpha_{\mathrm{codec}}\mathbf{u}_c$ and generated speech $\mathbf{e}_g \propto \mathbf{e}_o + \alpha_{\mathrm{codec}}\mathbf{u}_c + \beta_{\mathrm{syn}}\mathbf{u}_s$, derive and evaluate $\mathrm{SIM\text{-}o}$, $\mathrm{SIM\text{-}r}$, and the inflation gap.

**Reference Answer**: Mutual orthogonality of unit vectors $\mathbf{e}_o$, $\mathbf{u}_c$, and $\mathbf{u}_s$ yields exact closed-form cosine similarities:

$$
\mathrm{SIM\text{-}o} = \mathbf{e}_g^\top \mathbf{e}_o = \frac{1}{\sqrt{1 + \alpha_{\mathrm{codec}}^2 + \beta_{\mathrm{syn}}^2}} = \frac{1}{\sqrt{1 + 0.3025 + 0.16}} \approx 0.826898,
$$

$$
\mathrm{SIM\text{-}r} = \mathbf{e}_g^\top \mathbf{e}_r = \frac{1 + \alpha_{\mathrm{codec}}^2}{\sqrt{1 + \alpha_{\mathrm{codec}}^2}\sqrt{1 + \alpha_{\mathrm{codec}}^2 + \beta_{\mathrm{syn}}^2}} = \sqrt{1 + \alpha_{\mathrm{codec}}^2}\,\mathrm{SIM\text{-}o} \approx 0.943715.
$$

Simulation matches theory to $3.33 \times 10^{-16}$. Because $\mathbf{e}_g$ and $\mathbf{e}_r$ share the same codec coloration $\alpha_{\mathrm{codec}}\mathbf{u}_c$, their dot product rewards shared distortion and inflates similarity by $+0.116817$. Voice-cloning evaluations must lock strictly on original-prompt $\mathrm{SIM\text{-}o}$.

<a name="sec-19-5-3"></a>

### 19.5.3 CTC Collapsing, Causal Convolution, RoPE Base, GQA Broadcast, and WER Normalization Traps (E19-11–E19-15)

<a id="e19-11"></a>

#### E19-11: Reversed CTC Blank-Collapse Order Erasing All Double Letters

Evaluate four CTC frame paths (with underscore `_` denoting blank $\varnothing$): `["a","a","_"]`, `["a","_","a"]`, `["h","e","l","l","_","l","o"]`, and `["b","o","_","o","k"]`. Decode all four under canonical CTC mapping $\mathcal{B}$ (merge consecutive duplicates first, then strip blanks) versus reversed order (strip blanks first, then merge duplicates), counting corrupted outputs and explaining the failure.

**Reference Answer**: Comparing both decoding orders across all four test paths shows immediate double-letter loss:

| Frame Alignment Path | Canonical (Merge, Then Strip) | Reversed (Strip, Then Merge) | Match? |
|---|---|---|---|
| `["a","a","_"]` | `"a"` | `"a"` | Pass |
| `["a","_","a"]` | `"aa"` | `"a"` | Fail (drops `a`) |
| `["h","e","l","l","_","l","o"]` | `"hello"` | `"helo"` | Fail (drops `l`) |
| `["b","o","_","o","k"]` | `"book"` | `"bok"` | Fail (drops `o`) |

In CTC, the blank symbol $\varnothing$ explicitly separates consecutive identical tokens (`l_l`, `o_o`). Removing blanks first collapses separated duplicates together, corrupting $3$ of $4$ cases systematically. Custom CTC decoders must always deduplicate before blank removal.

<a id="e19-12"></a>

#### E19-12: 7-Sample Future Leakage in Symmetric Same-Padded 1D Convolutions

Build a 3-layer dilated 1D convolution stack with `(kernel, dilation)` pairs $(3, 1)$, $(3, 2)$, and $(3, 4)$, and add a $+5.0$ step perturbation strictly at future time $t_0 + 1$. Using Eq. `(19-9)`, compare symmetric `same` padding against strict causal left padding on right lookahead, contaminated past/present indices ($t \le t_0$), and maximum leakage amplitude.

**Reference Answer**: Under symmetric padding, each layer peeks $(k_l - 1)d_l / 2$ samples into the future, giving total right lookahead:

$$
L_{\mathrm{right}} = \frac{(3-1)\times 1}{2} + \frac{(3-1)\times 2}{2} + \frac{(3-1)\times 4}{2} = 1 + 2 + 4 = 7\ \mathrm{samples}.
$$

Consequently, the perturbation at $t_0 + 1$ leaks backward into exactly $7$ past/present outputs ($t \le t_0$) with maximum magnitude $1.410685$. Such encoders score well offline yet collapse when deployed frame-by-frame. Enforcing Eq. `(19-9)`'s strict left padding ($P_{\mathrm{left}}^{(l)} = (k_l - 1)d_l$, $P_{\mathrm{right}}^{(l)} = 0$) reduces future leakage across $t \le t_0$ identically to $0.0$.

<a id="e19-13"></a>

#### E19-13: ★ Long-Context RoPE Base Mismatch and High-Frequency Phase Decoherence

In a 64-D attention head over $5\ \mathrm{min}$ of $25\ \mathrm{Hz}$ audio (query position $m = 4{,}000$), evaluate identical semantic vectors $\mathbf{q} = \mathbf{k}$. (1) Compare long-context $\theta_{\mathrm{base}} = 10^6$ versus legacy $\theta_{\mathrm{base}} = 10^4$ at lags $1{,}024$ and $3{,}000$. (2) Compare relative-shift invariance errors between positions $100$ and $500$ under matched vs. mixed bases ($\mathbf{q}$ at $10^6$, cached $\mathbf{k}$ at $10^4$).

**Reference Answer**: (1) Self-correlation scores at query position $m = 4{,}000$ reveal severe phase collapse under the legacy base:

| Relative Lag | Long-Context $\theta_{\mathrm{base}} = 10^6$ | Legacy $\theta_{\mathrm{base}} = 10^4$ | Physical Effect |
|---|---|---|---|
| Lag $1{,}024$ | $+0.703245$ | $+0.382638$ | Fast high-frequency decoherence |
| Lag $3{,}000$ | $+0.635807$ | $-0.164554$ | Long-range correlation flips negative |

(2) When query and key share $\theta_{\mathrm{base}} = 10^6$, zero-lag dot products are identical at positions $100$ and $500$ (shift error $0.0$). Mixing bases leaves an uncanceled phase drift $(\omega_i^{(q)} - \omega_i^{(k)})m$, breaking translation invariance with error $0.039195$. Inference engines must pin `rope_theta` identically to the checkpoint config.

<a id="e19-14"></a>

#### E19-14: ★ Half-Head Corruption from Expanding GQA KV Heads with `tile` Instead of `repeat`

A Grouped-Query Attention (GQA) layer has $n_h = 8$ query heads sharing $n_{\mathrm{kv}} = 2$ KV heads ($4$ query heads per group), whose value tensors equal $+1.0$ and $-3.0$, respectively. Compare canonical grouped expansion (`np.repeat`) against periodic tiling (`np.tile`), reporting the head mapping, corrupted query head indices, head 1 output, and maximum absolute error.

**Reference Answer**: The two broadcasting operators assign completely different KV heads to the 8 query heads:

- **Canonical `np.repeat`**: Produces grouped mapping $[0, 0, 0, 0, 1, 1, 1, 1]$, binding heads 0–3 to $+1.0$ and heads 4–7 to $-3.0$; query head 1 outputs $+1.0$.
- **Buggy `np.tile`**: Produces interleaved mapping $[0, 1, 0, 1, 0, 1, 0, 1]$, corrupting $4$ of $8$ query heads ($\{1, 3, 4, 6\}$, $50\%$ of all heads), flipping head 1 to $-3.0$, and creating maximum error $|1.0 - (-3.0)| = 4.0$.

Because both tensors share identical shape, no runtime error fires; custom GQA kernels must explicitly assert per-head group indices.

<a id="e19-15"></a>

#### E19-15: 100 pp Phantom WER Swings from Whisper Text Normalization

Score the acoustically equivalent English reference `"In 2026, Dr. Lee is going to buy the color kit for $20."` ($N = 13$ words) against hypothesis `"in two thousand twenty six uh doctor lee is gonna buy the colour kit for twenty dollars"` under three pipelines: raw word matching, basic punctuation/case stripping, and Whisper's English text normalizer. Compare edit counts and WER, stating the benchmarking rule.

**Reference Answer**: Three normalization settings produce wildly divergent headline WERs on the exact same transcript pair:

| Normalization Pipeline | Edits ($S / D / I$) | Measured WER | Error Source |
|---|---|---|---|
| Raw exact matching | $S=9,\ D=0,\ I=4$ | $100.00\%$ | Case, punctuation, digits, currency, titles, and spelling mismatch |
| Basic lowercase + strip | — | $84.62\%$ | Still penalizes `2026`, `Dr.`, `$20`, `colour`, `gonna`, and `uh` |
| Whisper English normalizer | $S=0,\ D=0,\ I=0$ | $0.00\%$ | Standardizes numbers, currency, titles, contractions, spelling, and fillers |

Changing only the text normalizer creates a $100.00\ \mathrm{pp}$ phantom WER swing without altering a single acoustic weight. Cross-paper ASR benchmarks must pin and publish the exact normalizer version.

The summary table below gathers all 15 verification benchmarks; run `.venv/bin/python -m codes.chapters.appendix_a.verify_appendix_a` to audit every number locally:

| Exercise | Trap Category | Flawed Baseline Measurement | Canonical Fix Measurement | Related Chapters |
|---|---|---|---|---|
| `E19-01` | Softmax overflow | `NaN` in `fp16/fp64` (limit `11.09`) | Error `0.0`, probs `[0.6652, 0.2447, 0.0900]` | Ch 0 §0.1 |
| `E19-02` | Log-Mel silence underflow | `log(0)=-inf`; `+1e-12` deriv `1e12` | `max(E,1e-5)` floor `-11.51`, deriv `0.0` | Ch 0 §0.2, Ch 2 |
| `E19-03` | HTK vs. Slaney | Max bin shift `262.15 Hz`, MAE `3.45 nats` | Matched scale & area norm, peaks aligned | Ch 0 §0.2, Ch 2 |
| `E19-04` | Even-level FSQ rounding | Only 3 levels (4D `68.36%` dead) or 5 OOB | Pre-shift / Mentzer exact 4 levels, err `0.0` | Ch 0 §0.3, Ch 3 |
| `E19-05` | `(B,Q,T)` `reshape` | Silent mismatch `82.81%`, SNR `-2.23 dB` | `swapaxes(1, 2)` lossless restore (`0.0`) | Ch 3–4 |
| `E19-06` | OT-CFM sign flip | Reversed endpoint, error `7.2111` ($2\times$ chord) | Unified $\tau:0\to 1$ direction, error `0.0` | Ch 0 §0.5, Ch 6, 8 |
| `E19-07` | CFG $w$ vs. $w-1$ | Implicit boost to $w=4$, error `1.5621` | Map $\alpha=w-1$, diff `8.88e-16` | Ch 0 §0.5, Ch 6, 8 |
| `E19-08` | Window vs. hop RTF | Fake `0.3125` (`3.2×` real time) | True `1.2500`, 10 s backlog `2500 ms` | Ch 1, 12, 13 |
| `E19-09` | `GiB` vs. `GB` / `kbps` | `23 GiB` in `24 GB` OOM `-663.82 MiB`; `8.192×` rate err | Binary for memory, decimal for bitrate | Ch 3, 12 |
| `E19-10` | `SIM-o` vs. `SIM-r` | `SIM-r = 0.9437` inflated `+0.1168` | Pin original prompt `SIM-o = 0.8269` | Ch 3, 6, 13 |
| `E19-11` | CTC collapse order | Deletes double letters (`"book"→"bok"`, `3/4` fail) | Deduplicate then strip blanks, `4/4` exact | Ch 0 §0.4, Ch 5 |
| `E19-12` | Causal vs. same conv | Symmetric leaks 7 future steps, mag `1.4107` | Strict left padding, future leak `0.0` | Ch 0 §0.2, Ch 2–3 |
| `E19-13` | RoPE base mismatch | Lag 3000 flips to `-0.1646`, breaks invariance | Shared $\theta_{\mathrm{base}}=10^6$, error `0.0` | Ch 0 §0.2, Ch 4, 12 |
| `E19-14` | GQA `tile` vs. `repeat` | Corrupts 4/8 query heads, error `4.0` | `np.repeat` exact group pairing | Ch 0 §0.2, Ch 4, 12 |
| `E19-15` | WER normalization | Raw `100.0%` vs. basic `84.62%` | Whisper EN rules `0.0%` (`100 pp` swing) | Ch 5, Ch 13 |

<a name="sec-19-5-4"></a>

### 19.5.4 Four Audio Evaluation Red Lines and Eight-Element Reporting Protocol Quick Card

Beyond the 15 code-level traps above, every quantitative performance claim across papers or launch reviews must also satisfy the book's **Four Audio Evaluation Red Lines** and **Eight-Element Reporting Checklist** (detailed protocols, proxy calibration curves, and selection trees appear in [Chapter 13](13_evaluation-benchmarks-selection.md)).

| Audit Item | Mandatory Acceptance Criterion | Typical Violation Anti-Pattern |
|---|---|---|
| **Red Line 1: Listening Panel Scope** | Compare subjective scores only within matched blind panels, CMOS, MUSHRA, or Bradley-Terry CIs | Subtracting absolute MOS scores taken from separate papers and listener pools |
| **Red Line 2: Proxy Metric Boundary** | Treat UTMOS, FAD, and Whisper judges as trend aids rather than replacements for blind human listening | Declaring super-human cloning purely from UTMOS gains or `SIM-r` scores |
| **Red Line 3: Streaming Real-Time Basis** | Disclose lookahead frames, hardware SKU, concurrency, and hop-normalized $\mathrm{RTF}_{\mathrm{hop}}$ | Labeling a $320\ \mathrm{ms}$-lookahead model with window-normalized $\mathrm{RTF}_{\mathrm{win}}$ as strictly causal |
| **Red Line 4: Artifact Probe Gate** | Audit emotion, lexical tones, and high-frequency fricatives after denoising, quantization, or low-rate coding | Shipping a quantized model based only on clean WER or text chrF while ignoring emotion collapse |
| **Eight-Element Completeness** | Report dataset split, acoustic condition, causal lookahead, metric polarity, matched baseline, aggregation, latency/compute, and primary source | Quoting a bare headline number while omitting text normalizer, sample rate, or confidence interval |

To wire all 15 traps into continuous integration as a zero-GPU pre-merge gate, run the command below from the repository root to generate a full JSON verification report in under 0.1 seconds:

```bash
.venv/bin/python -m codes.chapters.appendix_a.verify_appendix_a
```
