# Appendix A: Global Notation, Tensor Axis Bridge, Glossary & Numerical Traps

🌐 [简体中文](../chapters/21_appendix-symbols-math.md) ｜ **English**

> **Companion Handbooks & Browser Labs**: Bridge Layer-1 pure-NumPy kernels to Layer-2 upstream code via [HB-00](../codes/chapters/ch00/research_en/README.md), check `(B,Q,T)` vs. `(B,T,Q)` layouts and Split-RVQ/FSQ conventions in [HB-01](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md), and browse all 338 exercises and 36 kernels in [HB-05](../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md). For full search across all 151 bilingual terms, open the [Interactive Glossary](../site_en/glossary.html) or [`docs/glossary.md`](../docs/glossary.md#english), and interactively test Mel/RVQ, Delay Pattern/TMRoPE, and binary `GiB` VRAM budgets in [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en), [Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en), and [Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en).

Reading a monograph that spans digital signal processing, neural architectures, neural audio codecs, flow matching, reinforcement learning alignment, and spatial acoustics often stalls on symbol collisions. In external papers, $t$ denotes diffusion time, acoustic frame index, or physical seconds, while $Q$ denotes the attention query matrix, the number of quantizer codebooks, or an absorbing discrete-diffusion transition matrix.

This appendix is the **authoritative global notation standard** and engineering reference across all 26 core documents. §21.1 sets rules `N1`–`N9`, the 18-group collision disambiguation table, and the single flat `A–Z / α–ω` symbol ledger; §21.2 bridges cross-repository tensor axis orders and mathematical conversions; §21.3 provides a Top-25 quick-reference glossary linked to the single-source [Interactive Glossary](../site_en/glossary.html); §21.4 condenses four formula cheat cards; and §21.5 verifies 15 pure-NumPy trap cards (`E21-01`–`E21-15`) quantitatively.

> **Zero-GPU Verification Entry**: All 15 numerical traps are implemented in [`numerical_traps.py`](../codes/chapters/appendix_a/core/numerical_traps.py). Run `.venv/bin/python scripts/omni_lab.py run appendix_a` (or `.venv/bin/python -m codes.chapters.appendix_a.verify_appendix_a`) to verify every assertion in under 40 ms.

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures / Labs | Experiments / Exercises |
|---|---|---|---|
| Global Notation Laws (`N1`–`N9`) & Flat `A–Z / α–ω` Symbol Ledger ([§21.1](#sec-21-1)) | — | Lab 1 | [`E21-01`](#e21-01)–[`E21-03`](#e21-03) |
| Cross-Repo Tensor Axis Order, Flow Direction & FOA Bridge ([§21.2](#sec-21-2)) | Eq. (21-1)–Eq. (21-6) | Fig. 140 | [`E21-04`](#e21-04)–[`E21-10`](#e21-10) |
| Top-25 Core Glossary & 151-Term Single-Source Dictionary ([§21.3](#sec-21-3)) | — | Lab 2 | [`../site_en/glossary.html`](../site_en/glossary.html) |
| Four Formula Cheat Cards & 15 Numerical Trap Verifiers ([§21.4](#sec-21-4), [§21.5](#sec-21-5)) | Eq. (21-7)–Eq. (21-18) | Fig. 83, Lab 6 | [`E21-11`](#e21-11)–[`E21-15`](#e21-15) |

---

<a name="sec-21-1"></a>

## 21.1 Authoritative Global Notation Standard (N1–N9) and Conflict Disambiguation

<a name="sec-21-1-1"></a>

### 21.1.1 Nine Global Notation Disambiguation Rules (N1–N9)

Rules `N1`–`N8` lock mathematical typesetting and physical dimensions across the text, while Rule `N9` bridges equation subscript orders to actual in-memory tensor axes in upstream repositories.

| Rule ID | Domain Scope | Unified Book Notation & Units | Explicit Exclusions & Anti-Collision Guards |
|---|---|---|---|
| **N1** | Separation of Time & Six Index Types | Continuous time $t_{\mathrm{c}}$ ($\mathrm{s}$); sample index $n\in\{0,\dots,N_{\mathrm{sig}}-1\}$ ($f_s$); STFT bin/frame $[k,\ell]$ ($N_{\mathrm{win}},N_{\mathrm{fft}},H$); discrete audio token step $t\in\{1,\dots,T\}$ ($f_r$); codebook layer $q\in\{1,\dots,Q\}$ ($a_{t,q}$); text index $i$ ($w_i$); RNN-T label $u$ | Never use $t$ for continuous flow/diffusion time; never overload $N_w$ for both window length and word count; index network layers as $l\in\{1,\dots,L_{\mathrm{lyr}}\}$ (or $\ell_{\mathrm{lyr}}$), never mixing with STFT frame $\ell$ |
| **N2** | Flow Time & Streaming Delay | Continuous flow time $\tau\in[0,1]$ (OT-CFM: $\tau=0$ noise $\mathbf{x}_0\to\tau=1$ data $\mathbf{x}_1$); discrete diffusion masking time $\tau_{\mathrm{mask}}=1-\tau$ ($0$ clean $\to 1$ full mask); few-step endpoints $\tau_{\mathrm{src}},\tau_{\mathrm{dst}}$; thresholds/soft temps $\tau_{\mathrm{dns}},\tau_{\mathrm{lsh}},\tau_{\mathrm{sapo}},\tau_{\mathrm{lag}}$; delay offset $\Delta\in\mathbb{Z}_{\ge 0}$ ($\Delta_q$) | Never mix with discrete step $t$ or sample $n$; when citing reverse-time DDPM $t:T\to 0$, note the direction conversion explicitly |
| **N3** | Tensors, Vectors, Masks & Vocabularies | Column vectors $\mathbf{h}_t,\mathbf{z}_t,\mathbf{e}_{q,k}$; matrices $\mathbf{W},\mathbf{Q},\mathbf{K},\mathbf{V}$; Mel spectrogram $\mathbf{M}_{\mathrm{mel}}$; binary mask $\mathbf{m}_{\mathrm{bin}}\in\{0,1\}^T$; vocabulary sizes $V_{\mathrm{txt}},V_{\mathrm{aud}}$ (layer $q$: $V_q$) | Reserve overhead arrows $\vec{u},\vec{I}_a$ strictly for 3D acoustics in App C §23.4 (Ch 18 uses the equivalent bold $\mathbf{u},\mathbf{I}_a$); separate codebook depth $Q$, query matrix $\mathbf{Q}$, and generator $\mathbf{Q}_{\mathrm{abs}}$ |
| **N4** | Dual-Stream & Dual-System Superscripts | Full-duplex user/system streams use parenthesized superscripts $^{(\mathrm{usr})},^{(\mathrm{sys})}$; Thinker–Talker hidden states use upright superscripts $\mathbf{h}^{\mathrm{think}},\mathbf{h}^{\mathrm{talk}}$ | Never use subscripts $u,s$ for user and system, avoiding collision with RNN-T label $u$ and sampling-rate subscript $s$ |
| **N5** | Guidance Weights, Temperatures & RL | CFG weight $w_{\mathrm{cfg}}\ge 1$ ($1$ unguided); temperatures carry explicit subscripts $T_{\mathrm{temp}},T_g,T_{\mathrm{mix}}$; policies $\pi_\theta,\pi_{\mathrm{ref}},\pi_{\mathrm{old}}$; group relative advantage $\hat{A}_j$; every $\beta$ carries a subscript: $\beta_{\mathrm{cmt}},\beta_{\mathrm{KL}},\beta_{\mathrm{DPO}},\beta_\tau$ | Never write bare $T$ for temperature (collides with sequence length $T$); never write bare $w$ for CFG (collides with text $w_i$ and window $w_{\mathrm{win}}[n]$) |
| **N6** | Pitch, Spatial Angles, Kurtosis & Discriminator | Fundamental frequency is always $f_0$ ($\mathrm{Hz}$); FOA pressure channel is $W_{\mathrm{FOA}}$; spatial azimuth/elevation are $(\phi,\theta_{\mathrm{el}})$; kurtosis separates raw $\kappa_{\mathrm{raw}}$ from excess $\kappa_{\mathrm{ex}}=\kappa_{\mathrm{raw}}-3$; discriminator is $\mathcal{D}_\phi$; WER edits are $N_S,N_D,N_I$ | Separate $f_0$ from $f_s,f_r$; separate $W_{\mathrm{FOA}}$ from $\mathbf{W}$; separate elevation $\theta_{\mathrm{el}}$ from parameters $\theta$ and base $\theta_{\mathrm{base}}$; separate $\mathcal{D}_\phi$ from $N_D$ |
| **N7** | Bitrate, Binary Memory & Hop-Normalized RTF | Bitrates/bandwidth use decimal `bps/kbps` ($1000\ \mathrm{bps}$); VRAM/RAM/weights use binary `KiB/MiB/GiB` ($2^{30}\ \mathrm{B}$); Real-Time Factor $\mathrm{RTF}=T_{\mathrm{comp}}/D_{\mathrm{hop}}$ normalizes strictly by **new hop duration** $D_{\mathrm{hop}}$, with $\mathrm{RTFx}=1/\mathrm{RTF}$ | Never conflate `GiB` with decimal `GB` (`7.37%` gap); never divide by overlapping window $D_{\mathrm{win}}$; separate bit widths $b_w,b_{\mathrm{kv}}$ from PCM bit depth $B_{\mathrm{bit}}$ |
| **N8** | Operators & TeX Hygiene | Imaginary unit $\mathrm{j}$; real transpose $^{\top}$, Hermitian transpose $^{H}$; expectation $\mathbb{E}[\cdot]$; elementwise product $\odot$; stop-gradient $\operatorname{sg}[\cdot]$; use only single/double dollar math delimiters; equation tags `\tag{c-k}` increase strictly monotonically | Ban CJK characters and fullwidth punctuation inside math; upright subscripts use `\mathrm{...}`; ban obsolete `\rm` and unescaped underscores |
| **N9** | Cross-Repository Tensor Axis Bridge | Pure-NumPy kernels default to time-first axes: waveform `(B,C,N_sig)`, STFT `(C,F,L_stft)`, Log-Mel `(B,B_mel,L_stft)`, tokens `(B,T,Q)`, hidden states `(B,T,d_model)`; §21.2 gives explicit bridges for external repositories | Never substitute `reshape` for `swapaxes/transpose` between `(B,Q,T)` and `(B,T,Q)`; never mix `np.repeat` and `np.tile` when expanding GQA heads |

<a name="sec-21-1-2"></a>

### 21.1.2 Cross-Disciplinary High-Collision Symbol Disambiguation Table

The table below resolves the 18 symbol groups with the highest collision rates across speech, audio, and machine learning literature.

| Colliding Symbol | Conflicting Meanings in Literature | Unique Book Disambiguation | Home Chapters |
|---|---|---|---|
| $t,\ \tau$ | Diffusion time / token step / seconds / threshold temp | $t$: token step; $\tau,\tau_{\mathrm{mask}}$: flow/mask time; $t_{\mathrm{c}}$: seconds; $\tau_{\mathrm{dns}},\tau_{\mathrm{lsh}},\tau_{\mathrm{sapo}}$: threshold/soft temp; $\tau_{ij},\tau_{\mathrm{lag}}$: delay | All; Ch 11, 13, 17–19 |
| $T$ | Frame length / temperature / reverb time / text set | $T$: audio length; $T_{\mathrm{temp}},T_g,T_{\mathrm{mix}}$: sampling/Gumbel/mixing temp; $T_{60}$: reverb time | Ch 0, 6, 11, 13, 18 |
| $w,\ W,\ \mathbf{W}$ | Text / window / CFG / weight matrix / FOA pressure | $w_i$: text; $w_{\mathrm{win}}[n]$: window; $w_{\mathrm{cfg}}$: guidance; $\mathbf{W}$: weight matrix; $W_{\mathrm{FOA}}$: FOA pressure | Ch 0, 2, 5, 8, 18 |
| $Q,\ \mathbf{Q}$ | Codebook count / query matrix / Markov generator | $Q$: codebook layers; $\mathbf{Q}$: query matrix; $\mathbf{Q}_{\mathrm{abs}}$: diffusion generator; $\mathbf{Q}_{\mathrm{ctmc}}$: turn generator | Ch 0, 3, 6, 9, 17, App C |
| $B,\ b$ | Batch / bit depth / Mel bands / quant bit width | $B$: batch; $B_{\mathrm{bit}}$: PCM bit depth; $B_{\mathrm{mel}}$: Mel bands; $b_w,b_{\mathrm{kv}}$: weight & KV bit widths | Ch 0, 2, 14 |
| $L,\ \mathcal{L}$ | Layers / loss / latency / STFT frames / FSQ levels | $L_{\mathrm{lyr}}$: layers; $\mathcal{L}$: loss; $L_{\mathrm{V2V}}$: V2V latency; $L_{\mathrm{stft}}$: STFT frames; $L_j$: FSQ levels | Ch 0, 3, 10, 12–14 |
| $\beta$ | Commitment / KL penalty / DPO inv-temp / noise rate | $\beta_{\mathrm{cmt}},\beta_{\mathrm{KL}},\beta_{\mathrm{DPO}},\beta_\tau$; never written bare | Ch 3, 12–13, 17, App C |
| $D,\ \mathcal{D}$ | Hidden dim / discriminator / divergence / deletions / hop | $d_{\mathrm{model}}$: model dim; $\mathcal{D}_\phi$: discriminator; $D_{\mathrm{KL}}$: KL; $N_D$: deletions; $D_{\mathrm{hop}}$: hop duration | Ch 0, 3, 4, 12–15 |
| $M,\ \mathbf{M}$ | Mel spec / mask / mic count / speaker count | $\mathbf{M}_{\mathrm{mel}}$: Mel spec; $\mathbf{m}_{\mathrm{bin}}$: mask; $M_{\mathrm{mic}}$: mic count; $M_{\mathrm{spk}}$: speaker count | Ch 0, 2, 4, 8, 18 |
| $f$ | Frequency / sample rate / frame rate / pitch | $f$: frequency; $f_s$: sample rate; $f_{\mathrm{stft}}$: STFT rate; $f_r$: token rate; $f_0$: pitch | Ch 0–3, 5, 20 |
| $r,\ \rho,\ s$ | Reward / residual / ratios / replay ratio / utilization | $r(x,y)$: reward; $\mathbf{r}_{t,q}$: residual; $\rho_{j,t},\rho_{\mathrm{ref}},s_j$: three ratios; $\rho_{\mathrm{txt}}$: replay; $\rho_{\mathrm{util}}$: utilization | Ch 3, 11, 13, 14, App C |
| $\alpha$ | Survival / CTC forward / offset CFG / contact angle | $\alpha_\tau,\bar{\alpha}_{\tau_{\mathrm{mask}}}$: survival; $\alpha_t(s)$: CTC; $\alpha_{\mathrm{cfg}}$: offset CFG; $\alpha_c$: bearing angle (Ch 2 also DCT-II) | Ch 2, 4, 5, 8, 11, 17, 20, App C |
| $H,\ \mathbf{H}$ | Hop size / Shannon entropy / Hessian / frame height | $H$: STFT hop; $H(p)$: entropy; $\mathbf{H}_l$: Hessian; $H_{\mathrm{img}}$: frame height | Ch 0, 2, 6, 14, App C |
| $V,\ \mathcal{V}$ | Vocabulary / attention value matrix / particle velocity | $V_{\mathrm{txt}},V_q$: vocab/codebook; $\mathbf{V}$: value matrix; $\vec{V}$: acoustic particle velocity (Ch 18 uses equivalent bold $\mathbf{v}$) | Ch 0, 3, 6, 18, App C |
| $K,\ \mathbf{K}$ | Kernel width / negatives / steps / key matrix | $k_l$: conv kernel width; $K$: negatives or sampling steps; $\mathbf{K}$: key matrix | Ch 0, 2, 6, 7, 17, App C |
| $u,\ \vec{u}$ | RNN-T step / conditional velocity / unit direction | $u$: RNN-T label step; $\mathbf{u}_\tau$: OT-CFM velocity; $\vec{u}$: 3D unit direction vector (Ch 18 uses equivalent bold $\mathbf{u}$) | Ch 4, 5, 8, 18, App C |
| $\theta,\ \phi$ | Parameters / RoPE base / spatial angles / gate | $\theta$: params; $\theta_{\mathrm{base}}$: RoPE base; $(\phi,\theta_{\mathrm{el}})$: azimuth/elevation; $\theta_g$: MGRD threshold | Ch 0, 6, 13, 18, App C |
| $\kappa$ | Raw kurtosis / excess kurtosis / dilution / reset | $\kappa_{\mathrm{raw}}$: raw kurtosis (Gaussian $=3$); $\kappa_{\mathrm{ex}}=\kappa_{\mathrm{raw}}-3$; $\kappa_{\mathrm{dil}}$: dilution; $\kappa_{\mathrm{ref}}$: `SPAR-K` reset | Ch 11, 14, 19–20, App C |

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en&embed=1" data-sim-title="Lab 1 Micro-Simulator: Mel Scale, RVQ Residual Decay & Even-Level FSQ Dead Codes">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 1 Mel Scale & RVQ/FSQ Quantization Intuition
      <span class="sim-embed-sub">Toggle HTK vs. Slaney Mel filterbanks, RVQ codebook depth Q, and even-level FSQ pre-shift rounding alongside rules N1, N3, and N7</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Launch Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-21-1-3"></a>

### 21.1.3 Master A–Z / $\alpha$–$\omega$ Alphabetical Symbol Ledger

> **Fast Letter Jump**: This single 94-row flat table sorts all canonical symbols alphabetically from Latin **`A–C`** ($a_{t,q}\dots \mathrm{CMI}$) → **`D–G`** ($d_k\dots g_j$) → **`H–M`** ($H\dots \mathrm{MER}$) → **`N–R`** ($n_h\dots \mathrm{RTF}$) → **`S–Z`** ($s_j\dots \mathbf{z}_t$) → **Greek `α–ω`** ($\alpha_c\dots \varnothing$). For interactive keyword search and tooltips, open the [Interactive Glossary & Symbol Hub](../site_en/glossary.html).

| Symbol | Meaning & Mathematical Definition | Unit / Typical Anchor | Home Chapter | Physical Intuition |
|---|---|---|---|---|
| $a_{t,q}$ | Discrete audio token ID at frame $t$, layer $q$ | $\{1,\dots,V_q\}$ ($V_q=1024/2048$) | Ch 3 §3.2 | Discrete acoustic note ID |
| $a_{t,q}^{(\mathrm{usr})},a_{t,q}^{(\mathrm{sys})}$ | Synchronized user and system full-duplex audio tokens | $12.5\ \mathrm{Hz}$ dual-stream grid | Ch 9 §9.3 | Locked ear & mouth frames |
| $\mathbf{a}(\phi,\theta_{\mathrm{el}})$ | Far-field plane-wave steering vector of a mic array | $\mathbb{C}^{M_{\mathrm{mic}}}$, unit magnitude | Ch 18 §18.1 | Arrival phase fingerprint |
| $\hat{A}_j$ | GRPO group-relative advantage $(r_j-\mu_R)/(\sigma_R+\delta)$ | Dimensionless, zero group mean | Ch 13 §13.2 | Score vs. cohort average |
| $\mathrm{AL},\ \mathrm{LAAL}$ | Simultaneous translation average & length-adaptive lagging | Words or $1.5\text{–}3.0\ \mathrm{s}$ | Ch 4 §4.3 | Interpreter wait behind speaker |
| $B_{\mathrm{bit}},\ \mathrm{SQNR}_{\mathrm{dB}}$ | Uniform PCM bit depth and full-scale quantization SNR | `16 bit` $\approx 98.09\ \mathrm{dB}$ | Ch 0 §0.1 | Ruler fineness & noise floor |
| $B_{\mathrm{HBM}}$ | Peak GPU high-bandwidth memory throughput | H100 SXM $3.35\ \mathrm{TB/s}$ | Ch 14 §14.1 | Weight-streaming pipe width |
| $B_{\mathrm{mel}}$ | Number of triangular Mel filterbank bands | ASR `80`, Whisper v3 `128` | Ch 0 §0.2, Ch 2 | Frequency-axis slice count |
| $b_w,\ b_{\mathrm{kv}}$ | Quantization bit widths of model weights and KV cache | `4/8/16 bit` | Ch 14 §14.3 | Parameter compression tier |
| $\mathrm{BPFO}$ | Ball-pass frequency outer race for rolling bearings | e.g., $107.3\ \mathrm{Hz}$ | Ch 20 §20.3 | Ball-hits-flaw beat rate |
| $\mathcal{B}(\boldsymbol{\pi})$ | CTC many-to-one path collapse map | Label sequence | Ch 4 §4.1 | Merge repeats, then drop blanks |
| $c_a^2,\ c_s^2$ | Squared coefficients of variation of arrival & service | Det. $0$, exponential $1$ | Ch 14 §14.2, App C §23.5 | Jitter unevenness measure |
| $C_{\max}$ | Real-time concurrency ceiling under HBM bandwidth | H100 7.6B FP16 BW cap `173` (VRAM `~61`) | Ch 14 §14.1 | Live calls per single GPU |
| $c_{\mathrm{min}},\ M^*$ | Per-minute blended cost and self-hosted break-even volume | `USD/min`; `347k–1,119k min/mo` | Ch 10 §10.4 | Buy API vs. self-host point |
| $\mathrm{CMI}$ | Code-mixing index across languages | $[0, 50]$, higher = denser mix | Ch 4 §4.2.5 | Intra-sentence bilingual mix |
| $d_k,\ d_{\mathrm{model}}$ | Per-head attention dimension and backbone hidden width | 7B typical $d_k=128$ | Ch 0 §0.2, Ch 6 | Feature vector channel width |
| $D_{\mathrm{hop}},\ D_{\mathrm{win}}$ | Streaming new hop duration and overlapping window length | e.g., $80\ \mathrm{ms}$ vs. $320\ \mathrm{ms}$ | Ch 1 §1.4, Ch 14 | Conveyor new-intake stride |
| $\mathcal{D}_\phi$ | GAN multi-scale / multi-period waveform discriminator | Scalar realism score | Ch 3 §3.1 | Real-vs-fake waveform critic |
| $\mathbf{D}^{(1)}(\mathbf{R}),\mathbf{D}_{\mathrm{AmbiX}}$ | Wigner-D dipole rotation & AmbiX block-diagonal operator | $3\times 3$ / $4\times 4$ $\mathrm{SO}(3)$ matrix | Ch 18 §18.3–18.4, App C §23.4 | Soundfield follows head turn |
| $\mathrm{DER}$ | Diarization Error Rate (miss + false alarm + confusion) | $\%$ ($\downarrow$) | Ch 4 §4.4, Ch 15 | Who-spoke-when error rate |
| $\mathbf{e}_{q,k}$ | Embedding vector of entry $k$ in codebook layer $q$ | $\mathbb{R}^{d_z}$ | Ch 3 §3.2 | Acoustic dictionary entry $k$ |
| $\mathrm{EER},\ \mathrm{tIoU}$ | Anti-spoofing Equal Error Rate & temporal forgery IoU | $\%$ ($\downarrow$); $[0,1]$ ($\uparrow$) | Ch 16 §16.2 | Spoof gate & splice accuracy |
| $\mathrm{ERLE}$ | Echo Return Loss Enhancement | Healthy AEC $>15\text{–}20\ \mathrm{dB}$ | Ch 10 §10.3, Ch 18 | Echo suppression depth in dB |
| $f_0,\ F_1/F_2$ | Vocal pitch fundamental frequency and first two formants | $f_0\approx 85\text{–}300\ \mathrm{Hz}$ | Ch 3 §3.3.4, Ch 20 §20.1 | Tone height & vocal-tract shape |
| $f_r,\ S_{\mathrm{stride}}$ | Discrete token frame rate and total stride $f_s/f_r$ | Mimi `12.5 Hz` ($1920\times$) | Ch 1–3 | Acoustic symbols per second |
| $f_s,\ f_{\mathrm{Nyq}}$ | Sampling rate and Nyquist frequency $f_s/2$ | `16/24/48 kHz` | Ch 0 §0.1 | Samples/s & highest safe tone |
| $\mathrm{FAD},\ \mathrm{FAD}_\infty$ | Gaussian Fréchet Audio Distance & unbiased extrapolation | $\ge 0$ ($\downarrow$, self $=0$) | Ch 8, Ch 15, App C §23.3 | Distribution gap to real audio |
| $\mathrm{FCR},\ \mathrm{VSA}$ | Formant Centralization Ratio & Vowel Space Area | Healthy $\mathrm{FCR}\approx 0.84$ (collapse $\to 2.0$) | Ch 20 §20.1 | Articulatory mouth-opening clarity |
| $g_{\mathrm{gqa}}$ | GQA query-to-KV head grouping factor $n_h/n_{\mathrm{kv}}$ | Qwen 7B uses `7` | Ch 0 §0.2, Ch 6, 14 | Queries sharing one KV head |
| $g_j$ | `TaskLedger` primary execution generation counter | $\mathbb{Z}_+$, $+1$ on pivot | Ch 10 §10.1 | Anti-stale-tool epoch badge |
| $H$ | STFT analysis hop size in samples | Whisper `160` (`10 ms`) | Ch 0 §0.2, Ch 2 | Spectral sliding step size |
| $\mathbf{H}_l,\ \operatorname{Tr}(\mathbf{H}_l)$ | Layer-$l$ loss Hessian matrix and its trace | Nonnegative real | Ch 14 §14.3, App C §23.6 | Curvature fragility of weights |
| $\mathbf{h}^{\mathrm{think}},\ \mathbf{h}^{\mathrm{talk}}$ | Thinker semantic state and Talker acoustic state | $\mathbb{R}^{d_{\mathrm{model}}}$ | Ch 6 §6.3, Ch 14 | What to say vs. how to voice |
| $I,\ I^*$ | Arithmetic intensity and hardware Roofline ridge point | H100 FP16 $I^*\approx 295\ \mathrm{FLOP/B}$ | Ch 14 §14.1 | Compute- vs. memory-bound |
| $I(A;T),\ \mathcal{L}_{\mathrm{InfoNCE}}$ | Audio–text mutual information and contrastive loss | $\mathrm{nats}$, capped at $\ln K$ | Ch 7 §7.1, App C §23.3 | Shared cross-modal bits |
| $\vec{I}_a,\ \psi$ | Active sound intensity vector (Ch 18 uses equivalent bold $\mathbf{I}_a$) and field diffuseness | Free field $\psi=0$, diffuse $1$ | Ch 18 §18.3, App C §23.4 | 3D source compass & reverb mix |
| $\mathrm{ITL},\ \mathrm{TTFA}$ | Inter-chunk latency and Time-to-First-Audio | Smooth $\mathrm{TTFA}<250\ \mathrm{ms}$ | Ch 1, 9, 10, 14 | First-word wait & chunk pacing |
| $J(A,B),\ P_{\mathrm{cand}}$ | Acoustic shingle Jaccard similarity & LSH collision prob | $[0, 1]$, $1-(1-s^r)^b$ | Ch 11 §11.4 | Near-duplicate clip overlap |
| $k_l,\ s_l,\ d_l,\ R_l$ | Layer-$l$ 1D conv kernel width, stride, dilation, RF | Positive integer samples | Ch 0 §0.2, Ch 2 | Past context seen by conv |
| $\mathbf{K},\ \mathbf{Q},\ \mathbf{V}$ | Attention key, query, and value matrices | $\mathbb{R}^{T\times d_k}$ | Ch 0 §0.2, Ch 6 | Lookup key, search & payload |
| $L_j,\ V_{\mathrm{FSQ}}$ | FSQ levels in dim $j$ and implicit vocab $\prod L_j$ | `[8,5,5,5]` $\Rightarrow 1000$ | Ch 3 §3.2 | Table-free integer grid size |
| $L_{\mathrm{lyr}},\ L_{\mathrm{stft}}$ | Total network layers and total STFT frames | 7B typical $L_{\mathrm{lyr}}=28/32$ | Ch 0, 6, 14 | Model depth & spectrogram len |
| $L_{\mathrm{V2V}}$ | End-to-end voice-to-voice wall-clock latency | Natural cap `<500 ms` | Ch 1, 9, 10, 14 | Total reply wait after finish |
| $\mathrm{LSE\text{-}D/C}$ | SyncNet lip-sync distance and confidence | Lower distance = tighter sync | Ch 19 §19.2 | Lip-to-speech alignment score |
| $\mathbf{M}_{\mathrm{mel}},\ \mathbf{m}_{\mathrm{bin}}$ | Log-Mel spectrogram matrix and binary mask vector | $\mathbb{R}^{B_{\mathrm{mel}}\times L_{\mathrm{stft}}}$; $\{0,1\}^T$ | Ch 0 §0.2, Ch 2, 8 | Auditory heatmap & on/off mask |
| $M_{\mathrm{mic}},\ M_{\mathrm{spk}}$ | Microphone element count and concurrent speaker count | Common $M_{\mathrm{mic}}=4/8$ | Ch 4 §4.4, Ch 18 | Ears listening vs. voices active |
| $\mathrm{MER}$ | Mixed Error Rate for code-switched speech | $\%$ ($\downarrow$, ZH chars + EN words) | Ch 4 §4.2.5 | Bilingual transcription error |
| $n_h,\ n_{\mathrm{kv}}$ | Attention query head count and key–value head count | Qwen 7B `28 / 4` | Ch 0 §0.2, Ch 6, 14 | Multi-view query-to-KV ratio |
| $N_S,\ N_D,\ N_I$ | WER substitution, deletion, and insertion counts | Nonnegative integers | Ch 4 §4.1, Ch 15 | Wrong, missed, extra words |
| $N_{\mathrm{win}},\ N_{\mathrm{fft}}$ | STFT analysis window length and FFT size | `400 / 512` (`16 kHz`) | Ch 0 §0.2, Ch 2 | Frame slice & frequency grid |
| $\mathrm{pAUC}_{0.1}$ | Partial ROC area over low false-alarm region $\mathrm{FPR}\in[0,0.1]$ | $[0, 1]$ ($\uparrow$) | Ch 20 §20.3 | Low-false-alarm fault recall |
| $\mathrm{PESQ},\ \mathrm{STOI}$ | Classic perceptual speech quality & intelligibility | PESQ `-0.5–4.5`; STOI `0–1` | Ch 3, Ch 15 | Legacy quality & clarity score |
| $\mathbf{Q}_{\mathrm{abs}},\ \mathbf{Q}_{\mathrm{ctmc}}$ | Absorbing discrete-diffusion & CTMC turn generators | $\mathbf{Q}_{\mathrm{abs}}^2=-\mathbf{Q}_{\mathrm{abs}}$ | Ch 9 §9.4, Ch 17 §17.3, App C §23.2, §23.5 | Masking or turn jump rates |
| $\mathbf{r}_{t,q},\ R_{\mathrm{aud}}$ | RVQ stage-$q$ residual and discrete audio bitrate | Mimi 8-layer `1.1 kbps` | Ch 3 §3.2 | Leftover detail & bit cost |
| $\mathbf{R}(\theta_j m)$ | 2D RoPE planar rotation matrix | $\mathrm{SO}(2)$ orthogonal | Ch 0 §0.2, Ch 6, 14 | Position encoded as phase angle |
| $\mathrm{RTF},\ \mathrm{RTFx}$ | Hop-normalized Real-Time Factor $T_{\mathrm{comp}}/D_{\mathrm{hop}}$ & inverse | Real-time floor $\mathrm{RTF}<1.0$ | Ch 1 §1.4, Ch 14, 15 | Faster than live speech or not |
| $s_j(\theta)$ | GSPO sequence-level geometric-mean importance ratio | Clip $\varepsilon_{\mathrm{GSPO}}\approx 4\times 10^{-4}$ | Ch 13 §13.2, App C §23.1 | Utterance average beats jitter |
| $\mathrm{SI\text{-}SDR}$ | Scale-Invariant Signal-to-Distortion Ratio | $\mathrm{dB}$ ($\uparrow$) | Ch 8 §8.4, Ch 18 | Separation/denoising cleanliness |
| $\mathrm{SIM\text{-}o},\ \mathrm{SIM\text{-}r}$ | Cosine speaker similarity vs. original vs. codec-resynth | $[-1, 1]$ (lock `SIM-o`) | Ch 3, Ch 5, Ch 15 | Sounds like human vs. codec |
| $\mathrm{Snake}_\alpha(x)$ | Periodic harmonic activation $x+\alpha^{-1}\sin^2(\alpha x)$ | BigVGAN / DAC vocoders | Ch 3 §3.5, Ch 14 | Smooth pitch wave extrapolation |
| $S_{\mathrm{curv}},\ \rho_{\mathrm{len}}$ | Rectified Flow curvature functional & path tortuosity | Straight $S_{\mathrm{curv}}=0,\rho_{\mathrm{len}}=1$ | Ch 8 §8.1 | Straightness from noise to data |
| $(t_{\mathrm{clk}},h_{\mathrm{pos}},w_{\mathrm{pos}})$ | 3D TMRoPE physical wall-clock & spatial grid coords | Qwen-Omni `40 ms`/tick | Ch 6 §6.3 | Shared AV physical wall clock |
| $T_{\mathrm{temp}},T_g,T_{\mathrm{mix}}$ | Softmax, Gumbel-Softmax, and multi-domain mixing temps | Positive reals (`0.7–2.0`) | Ch 0, 11, 13 | Sampling flatness or up-weight |
| $T_{60}$ | Room reverberation time for `60 dB` SPL decay | Meeting room `0.3–0.8 s` | Ch 18 §18.1 | Room echo tail length |
| $\mathrm{TCR}$ | Embodied Audio-VLA contact manipulation completion rate | $\%$ ($\uparrow$) | Ch 19 §19.5 | Contact task success via sound |
| $\mathrm{TOR},\ \mathrm{BAR}$ | Pause Take-Over Rate & Backchannel Resumption Rate | TOR $\downarrow$; BAR $\uparrow$ | Ch 9 §9.1, Ch 15 | Conversational etiquette gauge |
| $\mathbf{u}_\tau,\ \mathbf{v}_\theta$ | OT-CFM conditional velocity $\mathbf{x}_1-\mathbf{x}_0$ & prediction | $\mathbb{R}^{T\times D}$ | Ch 5 §5.2, Ch 8 | Straight-line drift velocity |
| $\mathrm{UTMOS}$ | Reference-free neural subjective quality proxy | `1–5` (never replaces blind test) | Ch 11, Ch 15 | Automated quality trend guide |
| $V_{\mathrm{txt}},\ V_{\mathrm{aud}}$ | Text vocabulary size and audio codebook size | Text `~150k`, codec `1024–4096` | Ch 3, Ch 6 | Text vs. sound dictionary size |
| $w_{\mathrm{cfg}},\ (w_1,w_2)$ | Single-condition and Dual-CFG guidance weights | $w_{\mathrm{cfg}}\ge 1$ (`2.0–4.5`) | Ch 5 §5.2, Ch 8 | Pull toward conditioning prompt |
| $w_{\mathrm{win}}[n]$ | Finite-length STFT analysis/synthesis window | Hann $50\%$ satisfies linear COLA | Ch 0 §0.2, Ch 2 | Soft frame edge taper |
| $\mathrm{WER},\ \mathrm{CER},\ \mathrm{cpWER}$ | Word, character, and min-permutation multi-speaker WER | $\%$ ($\downarrow$) | Ch 4, Ch 15 | Transcription mistake fraction |
| $W_{\mathrm{FOA}},Y,Z,X$ | AmbiX ACN/SN3D First-Order Ambisonics four channels | Omni pressure + 3D dipoles | Ch 18 §18.3, App C §23.4 | Four-channel 3D acoustic plate |
| $x[n],\ X[k,\ell]$ | Discrete waveform samples and STFT complex spectrum | $[-1,1]$; $\mathbb{C}$ | Ch 0 §0.1–0.2, Ch 2 | Waveform vs. time-freq grid |
| $\mathbf{z}_t,\ \hat{\mathbf{z}}_t$ | Pre-quantization continuous latent & quantized vector | $\mathbb{R}^{d_z}$ (`128/256/512`) | Ch 3 §3.2 | Feature entering/leaving VQ |
| $\alpha_c$ | Rolling bearing contact angle (sets $\mathrm{BPFO}$ factor) | rad / deg (e.g., $0^\circ\text{–}25^\circ$) | Ch 20 §20.3 | Ball load-angle tilt |
| $\alpha_t(s),\ \beta_t(s)$ | CTC forward and exclusive backward DP probabilities | $[0, 1]$ (in log `logsumexp`) | Ch 4 §4.1 | Forward/backward path sums |
| $\bar{\alpha}_{\tau_{\mathrm{mask}}}$ | Clean-token survival probability in absorbing MDLM | $[0, 1]$, monotone decreasing | Ch 17 §17.3, App C §23.2 | Fraction unmasked by `[M]` |
| $\beta_{\mathrm{cmt}},\beta_{\mathrm{KL}},\beta_{\mathrm{DPO}}$ | VQ commitment, RL KL penalty, and DPO inverse temp | $\beta_{\mathrm{cmt}}=0.25$; $\beta_{\mathrm{DPO}}=0.1$ | Ch 3, 12–13, App C | Tether preventing drift |
| $\Delta_q,\ \Delta_{\mathrm{TRP}}$ | Multi-stream codebook delay & human turn-transition gap | Moshi acoustic `1` step; TRP `200 ms` | Ch 6 §6.1, Ch 9 §9.1 | Codebook stagger & turn pause |
| $\Delta_{\mathrm{sync}}\ (\Delta_{\mathrm{AV}})$ | Audio-visual offset $t_{\mathrm{vid}}-t_{\mathrm{aud}}$ (audio lead) | BT.1359 `[-125,+45] ms` | Ch 8, Ch 11, Ch 19 §19.2 | Sound ahead of or behind lips |
| $\eta_{\mathrm{sem}},\ \kappa_{\mathrm{dil}}$ | Semantic share of acoustic stream & dilution $1/\eta_{\mathrm{sem}}$ (Ch 11 writes $\kappa$) | Mimi 8-layer `2.73%` / `36.67×` | Ch 11 §11.1 | Acoustic inflation over text |
| $\theta_{\mathrm{base}},\ \theta_g$ | RoPE frequency base & MGRD acoustic grounding gate | Long-ctx $10^6$; $\theta_g\approx 0.65$ | Ch 6, 13, 14 | Wavelength & anti-guess gate |
| $\kappa_{\mathrm{raw}},\ \kappa_{\mathrm{ex}}$ | Raw kurtosis and excess kurtosis $\kappa_{\mathrm{raw}}-3$ | Gaussian $\kappa_{\mathrm{raw}}=3,\kappa_{\mathrm{ex}}=0$ | Ch 19 §19.5.2, Ch 20 §20.3, App C §23.6 | Impulse or outlier spikiness |
| $\kappa_{\mathrm{ref}}$ | `SPAR-K` periodic full-depth refresh residual reset factor | $(0, 1)$ (typical `0.08`) | Ch 14 §14.5 | Full-layer drift reset ratio |
| $\pi_\theta,\ \pi_{\mathrm{ref}},\ \pi_{\mathrm{old}}$ | Current policy, frozen reference policy, behavior policy | Conditional distributions | Ch 12–13, App C §23.1 | Active, anchor, and rollout LM |
| $\rho_{\mathrm{phantom}}$ | Share of generated-but-unplayed tokens at barge-in | $1-\mathrm{RTF}_{\mathrm{tts}}\in[0,1]$ | Ch 10 §10.3 | Spoken-in-RAM but unheard share |
| $\rho_{\mathrm{ref}},\ \widehat{D}_{\mathrm{KL}}^{(k_3)}$ | Reference ratio $\pi_{\mathrm{ref}}/\pi_\theta$ & nonnegative $k_3$ KL | $\rho_{\mathrm{ref}}-\ln\rho_{\mathrm{ref}}-1\ge 0$ | Ch 13 §13.2, App C §23.1 | Nonnegative drift ruler |
| $\rho_{\mathrm{txt}}$ | Pure-text replay fraction mixed into audio training | Balanced SFT `15–30%`; CPT/heavy LoRA `~50%` | Ch 11 §11.5, Ch 12 §12.1 | Ballast locking text reasoning |
| $\tau,\ \tau_{\mathrm{mask}}$ | Forward OT-CFM flow time & forward masking time | $[0, 1]$, $\tau_{\mathrm{mask}}=1-\tau$ | Ch 5, 8, 17, App C §23.2 | Noise-to-data progress bar |
| $\tau_{\mathrm{dns}},\ \tau_{\mathrm{lsh}}$ | DNSMOS quality gate & LSH near-dedup threshold | $\tau_{\mathrm{dns}}=3.0$; $\tau_{\mathrm{lsh}}=0.80$ | Ch 11 §11.3–11.4 | Clean-audio & dedup sieve |
| $\tau_{\mathrm{sapo}},\ \tau_{\mathrm{lag}}$ | SAPO soft-gate temp & cross-corr AV lag $t_{\mathrm{aud}}-t_{\mathrm{vid}}$ | $\tau_{\mathrm{sapo}}>0$; $\tau_{\mathrm{lag}}=-\Delta_{\mathrm{sync}}$ | Ch 8, 11, 13 §13.2, 19 | Soft clip slope & AV lag |
| $(\phi,\ \theta_{\mathrm{el}})$ | 3D source azimuth and elevation angles | $\phi\in[-180^\circ,180^\circ)$; $\theta_{\mathrm{el}}\in[-90^\circ,90^\circ]$ | Ch 18 §18.1, §18.3, App C §23.4 | Left/right and up/down bearing |
| $\varnothing$ | CTC blank separator symbol | Extra token in CTC vocab | Ch 4 §4.1 | Divider keeping double letters |

---

<a name="sec-21-2"></a>

## 21.2 Cross-Repository Tensor Axis Order and Convention Bridge (N9)

Production pipelines routinely combine components from different research groups—wiring a `Mimi` codec into `Moshi` or a custom `Qwen` backbone, feeding `Whisper` features into `FunASR` or `ESPnet`, or pairing an `F5-TTS` velocity field with a `CosyVoice` vocoder. The most dangerous failures rarely throw shape exceptions; instead, **shapes match by coincidence while acoustic semantics silently scramble**.

![Fig. 140 Cross-Repository Audio Tensor Axis Order, Flow-Time Direction & CFG Parameterization Bridge](../figures_en/fig140_concept_tensor_axis_bridge.png)

**Three-Step Guide to Fig. 140 (Four-Junction Wall Chart)**:

1. **Scan the four mechanism tiles across the top**: From left to right, inspect the four error-prone junctions. `Junction 1` contrasts 2D Mel transposition `(B_mel, L) ↔ (L, B_mel)` and causal `center=False` framing; `Junction 2` uses 3D cubes to show why `(B, Q, T) → (B, T, Q)` requires `swap` (never `reshape`) and GQA requires `repeat` (never `tile`); `Junction 3` pairs forward OT-CFM $\tau:0\to 1$ against reverse EDM $s=1-\tau$ sign reversal and $\alpha_{\mathrm{cfg}}=w_{\mathrm{cfg}}-1$; `Junction 4` shows FuMa-to-AmbiX reordering, $W_{\mathrm{FOA}}\times\sqrt{2}$ scaling, and complementary OLA click removal.
2. **Read down each column to assertions and red failure boxes**: Middle rows distill three unit-testable rules per junction, while red callouts expose silent bugs such as `reshape` passing at $T=Q$ with sub-0 dB SNR or channel swaps rotating azimuth by $90^\circ$.
3. **Anchor the bottom global CI strip**: Enforce `F = N_fft/2 + 1`, `cu_seqlens` varlen packing isolation, and `T = Q` boundary tests in CI before deployment.

<a name="sec-21-2-1"></a>

### 21.2.1 Mainstream Audio and Omni Framework Tensor Axis Reference

| Mathematical Object | Book NumPy Standard Axes | Upstream Open-Source Layouts | Safe Bridge Operation | High-Risk Silent Failure |
|---|---|---|---|---|
| Raw waveform $x[n]$ | `(B, C, N_sig)` | `torchaudio` / `Mimi`: `(B, C, N)`; `soundfile` / `scipy`: `(N, C)` | Transpose `wav.T` then unsqueeze; mono `reshape(1, 1, -1)` | Stereo `(N, 2)` read as `(C, N)` collapses time to 2 samples |
| STFT complex spectrum $X[k,\ell]$ | `(C, F, L_stft)` | `torch.stft` / `librosa`: `(..., F, L)`; some C++ engines: `(L, F)` | Lock `F = N_fft // 2 + 1` and assert axis length | `center=True` reflection padding leaks half a future window |
| Log-Mel spectrogram $\mathbf{M}_{\mathrm{mel}}$ | `(B, B_mel, L_stft)` | `Whisper` / `Qwen-Audio`: `(B, 80/128, L)`; `ESPnet` / `WeNet`: `(B, L, 80)` | `np.swapaxes(mel, 1, 2)` plus verify `B_mel` and Mel scale | Mixing HTK and Slaney shifts low formants by `2–3` bands |
| Discrete audio tokens $a_{t,q}$ | `(B, T, Q)` (time-first) | `EnCodec` / `DAC` / `Mimi`: `(B, Q, T)`; `Moshi` / `Qwen-TTS`: `(B, T, Q)` | Enforce `np.swapaxes(codes, 1, 2)`; never call `reshape` | At $T = Q$, `reshape` passes silently and drops SNR below $0\ \mathrm{dB}$ |
| Transformer states $\mathbf{h}_t$ | `(B, T, d_model)` | `HF Transformers`: `(B, T, D)`; `FlashAttention varlen`: `(T_total, D)` + `cu_seqlens` | Unpack per sample via `cu_seqlens` and check `max_seqlen` | Omitting `cu_seqlens` leaks cross-speaker context across utterances |
| GQA KV cache | `(L_lyr, 2, B, n_kv, T, d_k)` | `vLLM-Omni`: `(num_blocks, block_size, n_kv, d_k)`; HF: `(B, n_kv, T, d_k)` | Expand via `np.repeat(K, n_h // n_kv, axis=head_axis)` | Misusing `np.tile` pairs half of query heads to wrong KV heads |
| First-Order Ambisonics FOA | `(4, N_sig)` ACN $[W_{\mathrm{FOA}}, Y, Z, X]$ | AmbiX (ACN/SN3D): $[W_{\mathrm{FOA}}, Y, Z, X]$; FuMa: $[W_{\mathrm{FOA}}/\sqrt{2}, X, Y, Z]$ | Reorder `[0, 2, 3, 1]` and multiply FuMa pressure by $\sqrt{2}$ | Unconverted channels rotate azimuth by $90^\circ$ and invert elevation |
| 3D TMRoPE & video tensors | Pos `(3, B, T)`; video `(B, T_vid, C, H, W)` | `Qwen2.5/3-Omni`: pos `(3, B, T)`; `LTX-2` / video VAE: `(B, C, T_vid, H, W)` | Explicit `np.moveaxis(vid, 1, 2)` and verify `t_clk` ticks | Swapping `T_vid` and `C` treats RGB channels as time or breaks AV sync |
| Full-duplex tokens $a_{t,q}^{(\mathrm{usr/sys})}$ | `(B, 2, T, Q)` (split streams) | `Moshi` / `PersonaPlex`: concat `(B, T, Q_usr + Q_sys)` or `(B, Q_tot, T)` | First `swapaxes`, then slice explicitly by `Q_usr` and `Q_sys` | Misaligned slice feeds user audio into system decoder, causing echo |

**Variable-length packing and `cu_seqlens`**: Training and serving pack unequal-length clips end-to-end into a flat `(T_total, D)` tensor to skip wasted `<pad>` compute. The cumulative offset vector `cu_seqlens = [0, L1, L1 + L2, ...]` tells FlashAttention exactly where to sever attention masks so different speakers never bleed across boundaries.

**2×2 toy slice demo: why `reshape` scrambles codebooks silently**: Suppose one utterance ($B=1$) has $Q=2$ codebooks (row 0 semantic `s`, row 1 acoustic `a`) across $T=2$ frames, stored row-major as `s0, s1, a0, a1`. Calling `reshape(1, 2, 2)` leaves memory untouched, misreading frame-1 semantic `s1` as frame-0 acoustic; only `swapaxes(1, 2)` aligns semantic and acoustic tokens at the same timestamp:

```python
import numpy as np

# Codec output (B=1, Q=2, T=2): row 0 semantic [s0, s1], row 1 acoustic [a0, a1]
codes_bqt = np.array([[["s0", "s1"], ["a0", "a1"]]])  # flat memory: [s0, s1, a0, a1]

# Wrong: reshape changes view only -> frame0=['s0','s1'], frame1=['a0','a1']
bad_btq = codes_bqt.reshape(1, 2, 2)

# Right: swapaxes(1, 2) exchanges Q and T -> frame0=['s0','a0'], frame1=['s1','a1']
good_btq = np.swapaxes(codes_bqt, 1, 2)
```

<a name="sec-21-2-2"></a>

### 21.2.2 Exact Cross-Repository Mathematical Conversion Formulas

These six closed-form identities reconcile the most frequent mathematical mismatches across open-source speech repositories, each followed by inline symbol explanations and a 10-second check.

**(1) HTK vs. Slaney Mel scale conversion**: HTK uses one continuous logarithmic curve, whereas the Whisper and `librosa` default Slaney scale is linear below $1000\ \mathrm{Hz}$, logarithmic above, and applies area normalization $2 / (f_{m+1} - f_{m-1})$ to each triangular filter:

$$\begin{aligned}
m_{\mathrm{HTK}}(f) &= 2595 \log_{10}\!\left(1 + \frac{f}{700}\right), \\
m_{\mathrm{Slaney}}(f) &= \begin{cases}
\dfrac{3 f}{200}, & f < 1000\ \mathrm{Hz}, \\[6pt]
15 + \dfrac{27}{\ln 6.4}\ln\!\left(\dfrac{f}{1000}\right), & f \ge 1000\ \mathrm{Hz}.
\end{cases}
\end{aligned} \tag{21-1}$$

where $f$ is physical frequency ($\mathrm{Hz}$), and $m_{\mathrm{HTK}}(f)$ and $m_{\mathrm{Slaney}}(f)$ are the Mel coordinates under each scale; at $f = 1000\ \mathrm{Hz}$, both Slaney branches meet continuously at `15.0`.

**(2) Even-level FSQ pre-shift rounding (Mentzer vs. Ch 3 §3.2.4 convention)**: When level count $L_j$ is even, grid points sit at half-integers symmetric around zero (no `0` centroid). Rounding $h_j\tanh(z)$ directly drops both extreme codes; pre-shifting or adding the Mentzer offset restores all $L_j$ levels:

$$\begin{aligned}
d_j^{\mathrm{pre}} &= \operatorname{clip}\!\left(\operatorname{round}\!\bigl(h_j\tanh(z) + h_j\bigr),\; 0,\; L_j - 1\right) \in \{0, 1, \dots, L_j - 1\}, \\
\hat{z}_j^{\mathrm{Mentzer}} &= \operatorname{round}\!\bigl(\tilde{h}_j\tanh(z + \psi_j) - \delta_j\bigr),\qquad \tilde{h}_j = \frac{(L_j - 1)(1 - \varepsilon)}{2}.
\end{aligned} \tag{21-2}$$

where $z$ is the scalar latent, $L_j$ is the level count in dimension $j$, $h_j = (L_j - 1)/2$ is the half-width, $\delta_j = 0.5$ and $\psi_j = \operatorname{atanh}(\delta_j / \tilde{h}_j)$ are the even-level center offsets, and $\varepsilon \ll 1$ prevents $\tanh$ saturation from hitting a half-integer tie or exceeding bounds. **10-second check**: For $L_j=4$ ($h_j=1.5$) and $z=2.0$, $1.5\tanh(2.0)\approx 1.4460$ rounds naively to `1` (losing the top level), whereas pre-shift rounding gives $\operatorname{round}(1.4460+1.5)=3$, covering all 4 levels.

**(3) Forward OT-CFM time $\tau:0\to 1$ vs. reverse DDPM/Rectified time $s:1\to 0$**: Along a constant-velocity straight line from noise to data, reversing the time axis flips the sign of the velocity vector; letting $s = 1 - \tau$:

$$\mathbf{x}_\tau = (1 - \tau)\mathbf{x}_0 + \tau \mathbf{x}_1, \qquad \frac{\mathrm{d}\mathbf{x}_\tau}{\mathrm{d}\tau} = \mathbf{v}_{\mathrm{OT}}(\mathbf{x}_\tau, \tau) = -\,\mathbf{v}_{\mathrm{rev}}(\mathbf{x}_{1-s}, s) = \mathbf{x}_1 - \mathbf{x}_0 \tag{21-3}$$

where $\mathbf{x}_0$ is Gaussian prior noise, $\mathbf{x}_1$ is the target acoustic feature, $\tau \in [0, 1]$ is forward flow time, $s = 1 - \tau$ is reverse diffusion time, and $\mathbf{v}_{\mathrm{OT}}, \mathbf{v}_{\mathrm{rev}}$ are the forward and reverse velocity fields. **10-second check**: With $\mathbf{x}_0=[-1.0,0.5]^\top$ and $\mathbf{x}_1=[2.0,-1.5]^\top$, $\mathbf{v}_{\mathrm{OT}}=[3.0,-2.0]^\top=-\mathbf{v}_{\mathrm{rev}}$; 4 forward steps ($\Delta\tau=0.25$) land exactly at $[2.0,-1.5]^\top$, whereas flipping the sign overshoots backward to $[-4.0,2.5]^\top$.

**(4) Two equivalent Classifier-Free Guidance (CFG) parameterizations**: Treating conditional minus unconditional velocity as the prompt pull, Form A starts at the unconditional anchor and scales by $w_{\mathrm{cfg}}$ ($w_{\mathrm{cfg}}=1$ unguided), whereas Form B starts at the conditional anchor and extrapolates by $\alpha_{\mathrm{cfg}} = w_{\mathrm{cfg}} - 1$ ($\alpha_{\mathrm{cfg}}=0$ unguided):

$$\tilde{\mathbf{v}}_{\mathrm{A}}(w_{\mathrm{cfg}}) = \mathbf{v}_u + w_{\mathrm{cfg}}(\mathbf{v}_c - \mathbf{v}_u) = \mathbf{v}_c + (w_{\mathrm{cfg}} - 1)(\mathbf{v}_c - \mathbf{v}_u) = \tilde{\mathbf{v}}_{\mathrm{B}}(\alpha_{\mathrm{cfg}}) \tag{21-4}$$

where $\mathbf{v}_u$ is the unconditional velocity, $\mathbf{v}_c$ is the conditional velocity, $w_{\mathrm{cfg}} \ge 1$ is the Form A scale, and $\alpha_{\mathrm{cfg}} = w_{\mathrm{cfg}} - 1 \ge 0$ is the Form B offset scale. **10-second check**: At $v_u=0.4,\ v_c=1.6,\ w_{\mathrm{cfg}}=3.0$, Form A gives $0.4+3.0\times 1.2=4.0$ and Form B with $\alpha_{\mathrm{cfg}}=2.0$ gives $1.6+2.0\times 1.2=4.0$ (passing `3.0` directly inflates output to `5.2`).

**(5) Hop-normalized streaming RTF and linear queue backlog law**: Real-time throughput requires computing each new hop before the next hop arrives, regardless of overlapping window length; any compute deficit per hop accumulates linearly over stream duration:

$$\mathrm{RTF}_{\mathrm{hop}} = \frac{T_{\mathrm{comp}}}{D_{\mathrm{hop}}} = \frac{D_{\mathrm{win}}}{D_{\mathrm{hop}}}\,\mathrm{RTF}_{\mathrm{win}}, \qquad L_{\mathrm{queue}}(T_{\mathrm{stream}}) = \max\!\left(0,\; \bigl(\mathrm{RTF}_{\mathrm{hop}} - 1\bigr)\,T_{\mathrm{stream}}\right) \tag{21-5}$$

where $T_{\mathrm{comp}}$ is per-step compute wall time, $D_{\mathrm{hop}}$ is new audio duration per step, $D_{\mathrm{win}}$ is overlapping window length, $T_{\mathrm{stream}}$ is total stream duration, and $L_{\mathrm{queue}}$ is unbounded backlog lag. **10-second check**: With $D_{\mathrm{win}}=320\ \mathrm{ms},\ D_{\mathrm{hop}}=80\ \mathrm{ms},\ T_{\mathrm{comp}}=100\ \mathrm{ms}$, true $\mathrm{RTF}_{\mathrm{hop}}=100/80=1.25$ (not window-normalized `0.3125`), accruing $(1.25-1)\times 10\ \mathrm{s}=2.5\ \mathrm{s}$ backlog in $10\ \mathrm{s}$.

**(6) Exact decimal bitrate vs. binary memory conversion factors**: Communications measure bitrates in decimal powers of $10^3$, while GPU memory uses binary powers of $2^{10}$; mixing the two systematically miscalculates VRAM headroom and bitrate budgets:

$$\frac{1\ \mathrm{MiB}}{1\ \mathrm{MB}} = \frac{2^{20}}{10^6} \approx 1.048576, \qquad \frac{1\ \mathrm{GiB}}{1\ \mathrm{GB}} = \frac{2^{30}}{10^9} \approx 1.073742, \qquad \frac{1\ \mathrm{KiB/s}}{1\ \mathrm{kbps}} = \frac{8 \times 1024}{1000} = 8.192 \tag{21-6}$$

where `MiB`/`GiB` are binary byte units ($2^{20}$ / $2^{30}$ bytes), `MB`/`GB` are decimal byte units ($10^6$ / $10^9$ bytes), `kbps` is decimal kilobits per second ($1000\ \mathrm{bit/s}$), and `KiB/s` is binary kibibytes per second ($8192\ \mathrm{bit/s}$). **10-second check**: $23.0\ \mathrm{GiB}\times 1.073742=24.696\ \mathrm{GB}$ overflows a decimal `24 GB` pool by `663.82 MiB`; `1.1 kbps` is `137.5 B/s`, while misreading it as `1.1 KiB/s` inflates bandwidth by `8.192×`.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en&embed=1" data-sim-title="Lab 2 Micro-Simulator: Multi-Stream Delay Pattern Grid & 3D TMRoPE AV Clock">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 2 Multi-Stream Delay Pattern & 3D TMRoPE Clock Grid
      <span class="sim-embed-sub">Compare MusicGen staircase delay vs. Moshi single-step delay and inspect 40 ms wall-clock truncation drift alongside Eq. (21-11) and (21-12)</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Launch Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a name="sec-21-3"></a>

## 21.3 Top-25 Core Glossary Quick Reference & Single-Source Dictionary Entry

To prevent definition drift across duplicate dictionaries, the full **151-term bilingual glossary** (covering A–Z acronym index, one-sentence definitions, common pitfalls, and canonical chapters) is maintained from a single source of truth:

- **Interactive Web Search (Recommended)**: Open the **[Interactive Glossary & Symbol Hub](../site_en/glossary.html)** for instant keyword filtering, letter jump, and cross-linked 18-group collision warnings.
- **Markdown SSOT Source**: Browse [`docs/glossary.md#english`](../docs/glossary.md#english) (organized into seven thematic groups and the [English A–Z acronym index](../docs/glossary.md#en-az-index)).

The single table below selects the **Top-25 high-frequency terms** most likely to trip up readers across chapters; consult the 7-group master index immediately below or the [Interactive Glossary](../site_en/glossary.html) for the remaining 126 entries:

| Canonical English Term | Plain-Language Definition & Engineering Intuition | Abbrev. | Home Chapter |
|---|---|---|---|
| Modality Rate Mismatch | Multi-order-of-magnitude rate gap between waveforms (tens of kHz), acoustic frames (`12.5–100 Hz`), and text (`2–5 tok/s`) | — | Ch 1 §1.2 |
| Voice Tax | Accuracy drop on reasoning or instruction following when the same multimodal LLM hears spoken audio instead of clean text | — | Ch 1 §1.4, Ch 12 |
| Log-Mel Spectrogram | Log-compressed auditory power spectrogram with fine low-frequency and coarse high-frequency resolution (`80/128` Mel bands) | Log-Mel | Ch 0 §0.2, Ch 2 |
| Residual Vector Quantization | Cascaded quantizer where stage 1 captures coarse structure and each deeper codebook encodes the leftover residual error | RVQ | Ch 3 §3.2 |
| Split Residual Vector Quantization | Separates semantic-distillation codebook from parallel acoustic residual codebooks so reconstruction does not crowd out semantics (e.g., Mimi) | Split-RVQ | Ch 3 §3.3 |
| Finite Scalar Quantization | Drops explicit lookup tables by rounding each bounded coordinate onto a fixed integer grid forming an implicit vocabulary immune to dead codes | FSQ | Ch 3 §3.2 |
| Complementary Overlap-Add Streaming Decoding | Applies fade-out/fade-in windows summing to `1` across chunk overlaps to eliminate boundary phase clicks | OLA | Ch 3 §3.5, Ch 14 |
| Grouped-Query Attention | Shares one key–value head across multiple query heads to slash streaming KV memory and bandwidth; always expand with `repeat` | GQA | Ch 0 §0.2, Ch 6 |
| Time-Aligned Multimodal RoPE | Anchors text, audio, and video onto one shared physical wall-clock grid (e.g., `40 ms`/tick) to align cross-modal events | TMRoPE | Ch 6 §6.3 |
| Multi-Stream Delay Pattern | Staggers fine acoustic codebooks behind coarse semantic ones so parallel per-step decoding retains causal conditioning | — | Ch 6 §6.1 |
| Thinker–Talker Decoupled Architecture | Separates heavy cross-modal reasoning (`Thinker`) from lightweight low-latency acoustic synthesis (`Talker`) for independent scaling | Thinker–Talker | Ch 6 §6.3 |
| Connectionist Temporal Classification | Introduces blank $\varnothing$ to collapse monotonic frame paths into transcripts without manual frame alignments (merge repeats, then drop blanks) | CTC | Ch 4 §4.1 |
| Optimal-Transport Conditional Flow Matching | Guides Gaussian noise along straight constant-velocity trajectories to target acoustic features for few-step Euler synthesis | OT-CFM | Ch 5 §5.2, Ch 8 |
| Classifier-Free Guidance | Extrapolates conditional minus unconditional predictions by weight $w_{\mathrm{cfg}}$ to strengthen prompt and timbre adherence | CFG | Ch 5 §5.2, Ch 8 |
| Five-State Full-Duplex FSM | Explicitly tracks idle, listening, waiting, speaking, and dual-talk overlap states using `WAIT/DUAL` to prevent premature cut-ins | 5-State FSM | Ch 9 §9.1 |
| Semantic End-of-Turn Prediction | Separates mid-thought breath pauses from completed questions to lower full-duplex pause take-over rate (`TOR`) | EOT | Ch 9 §9.2 |
| Execution-Generation Fencing & Phantom Rollback | Increments generation $g_j$ on barge-in to reject stale async tool callbacks and trims unplayed phantom history by playback timestamp | — | Ch 10 §10.1, §10.3 |
| Catastrophic Forgetting & Text Replay | Heavy speech fine-tuning erodes base text reasoning; mix back `15–30%` pure text replay for balanced SFT; `~50%` for continual pretraining or heavy audio LoRA (see [§21.1.3](#sec-21-1-3)) | — | Ch 11 §11.5, Ch 12 §12.1 |
| Group Relative / Sequence Policy Optimization | Drops the value critic via cohort-normalized advantages (GRPO); GSPO uses sequence geometric-mean ratios to suppress MoE routing jitter | GRPO / GSPO | Ch 13 §13.2, App C §23.1 |
| Differentiable Reward Optimization | Uses straight-through Gumbel-Softmax to backpropagate frozen multi-task reward gradients directly into audio LM logits | DiffRO | Ch 13 §13.2, App C §23.1 |
| Three-Subsystem Heterogeneous Quantization | Allocates bit widths by second-order Hessian curvature: compress LLM to `4–8 bit` while locking vocoder tail layers at `FP16/FP32` | — | Ch 14 §14.3, App C §23.6 |
| Quantization Lexical Blindspot | Evaluation blindspot where clean ASR WER looks flat after quantization while emotion, lexical tones, and paralinguistics collapse | — | Ch 14 §14.3 |
| Real-Time Factor / Time-to-First-Audio | `RTF` normalizes strictly by new hop duration $D_{\mathrm{hop}}$ (must stay `<1`); `TTFA` measures waiting time until the first audio chunk plays | RTF / TTFA | Ch 1 §1.4, Ch 14, 15 |
| Codec Coloration Similarity Bias (SIM-o vs. SIM-r) | Cross-model cloning evaluation must anchor to raw reference audio (`SIM-o`); scoring against codec-resynthesized prompts (`SIM-r`) inflates scores | SIM-o / SIM-r | Ch 3, Ch 5, Ch 15 |
| First-Order Ambisonics / Absorbing-Mask MDLM | FOA captures 3D rotation-equivariant soundfields in four channels; MDLM unmasks discrete audio tokens iteratively in parallel from `[MASK]` (`[M]`) | FOA / MDLM | Ch 17 §17.3, Ch 18 §18.3 |

Browse all **151 entries** by thematic group in [`docs/glossary.md#english`](../docs/glossary.md#english):

| Term Range | Full Glossary Group (`docs/glossary.md`) | Chapters | Count |
|---|---|---|---:|
| [`#001–#030`](../docs/glossary.md#en-group-1) | [Signal Processing, Math Foundations & Acoustic Front-Ends](../docs/glossary.md#en-group-1) | Ch 0–2 | `30` |
| [`#031–#047`](../docs/glossary.md#en-group-2) | [Neural Audio Codecs, Discrete Quantizers & Streaming Vocoders](../docs/glossary.md#en-group-2) | Ch 3 | `17` |
| [`#048–#078`](../docs/glossary.md#en-group-3) | [ASR, TTS, Multi-Stream Omni Backbones & Audio-Visual Generation](../docs/glossary.md#en-group-3) | Ch 4–8 | `31` |
| [`#079–#092`](../docs/glossary.md#en-group-4) | [Data Engineering, Multimodal Pretraining, Preference Optimization & Audio RL](../docs/glossary.md#en-group-4) | Ch 11–13 | `14` |
| [`#093–#109`](../docs/glossary.md#en-group-5) | [Full-Duplex Spoken Dialogue & Real-Time Voice Agent Engineering](../docs/glossary.md#en-group-5) | Ch 9–10 | `17` |
| [`#110–#124`](../docs/glossary.md#en-group-6) | [Streaming Serving, Heterogeneous Edge Quantization & Evaluation Benchmarks](../docs/glossary.md#en-group-6) | Ch 14–15 | `15` |
| [`#125–#151`](../docs/glossary.md#en-group-7) | [Spatial Acoustics, Continuous Diffusion, Safety, Embodied Avatars, Clinical/Scientific Audio & Proofs](../docs/glossary.md#en-group-7) | Ch 16–23 | `27` |

---

<a name="sec-21-4"></a>

## 21.4 Four Core Formula Quick-Reference Cards

This section condenses the highest-frequency equations in the book into four subsystem cheat cards, strictly obeying `N1`–`N8` with adjacent symbol keys and 10-second sanity checks.

<a name="sec-21-4-1"></a>

### 21.4.1 Cheat Card 1: Signal Front-End, STFT, Log-Mel & Conv Receptive Field

**(1) Nyquist aliasing, PCM quantization SNR, and bitrates**:

$$\begin{aligned}
f_{\mathrm{alias}}(f, f_s) &= \left\lvert f - \operatorname{round}\!\left(\frac{f}{f_s}\right) f_s \right\rvert, \qquad
\mathrm{SQNR}_{\mathrm{dB}} \approx 6.0206\,B_{\mathrm{bit}} + 1.7609\ \mathrm{dB}, \\
R_{\mathrm{PCM}} &= f_s B_{\mathrm{bit}} C, \qquad
R_{\mathrm{aud}} = f_r \sum_{q=1}^{Q} \log_2 V_q.
\end{aligned} \tag{21-7}$$

where $f$ is signal frequency, $f_s$ is sampling rate, $B_{\mathrm{bit}}$ is PCM bit depth, $C$ is channel count, $f_r$ is token frame rate, $Q$ is codebook count, and $V_q$ is layer-$q$ codebook size. **10-second check**: frequencies above $f_s/2$ fold back, and each extra bit lowers quantization noise by `6.02 dB/bit`; $f=9\ \mathrm{kHz}, f_s=16\ \mathrm{kHz}\Rightarrow f_{\mathrm{alias}}=7\ \mathrm{kHz}$; 16-bit PCM gives `~98.09 dB`; Mimi at $12.5\times 8\times\log_2 2048$ uses `1.1 kbps`.

**(2) STFT complex spectrum and floor-clamped Log-Mel spectrogram**: A periodic (DFT-even) Hann window at $50\%$ overlap ($H=N_{\mathrm{win}}/2$) satisfies linear COLA $\sum_\ell w_{\mathrm{win}}[n-\ell H]=1.0$; with identical analysis/synthesis windows, squared-window COLA requires $75\%$ overlap ($C=1.5$) or $50\%$ square-root Hann ($C=1.0$).

$$\begin{aligned}
X[k,\ell] &= \sum_{n=0}^{N_{\mathrm{win}}-1} x[\ell H + n]\, w_{\mathrm{win}}[n]\, e^{-\mathrm{j} 2\pi k n / N_{\mathrm{fft}}}, \\
\mathbf{M}_{\mathrm{mel}} &= \ln\!\left(\max\!\left(\mathbf{W}_{\mathrm{mel}} \lvert \mathbf{X}\rvert^2,\; \varepsilon_{\mathrm{floor}}\right)\right).
\end{aligned} \tag{21-8}$$

where $x[\cdot]$ is the time-domain waveform, $w_{\mathrm{win}}[n]$ is the window, $N_{\mathrm{win}}, H, N_{\mathrm{fft}}$ are window length, hop, and FFT size, $\mathbf{W}_{\mathrm{mel}}$ is the Mel filterbank matrix, and $\varepsilon_{\mathrm{floor}}$ (typically $10^{-5}$) is the silence clamp floor. **10-second check**: At $f_s=16\ \mathrm{kHz}, N_{\mathrm{fft}}=512$, bin spacing is `31.25 Hz`; silence $E=0$ clamps to $\ln(10^{-5})\approx -11.51\ \mathrm{nats}$ with zero gradient.

**(3) Multi-layer 1D convolution stride, receptive field, and strict causal left padding**: Pad strictly on the past side to prevent future leakage, starting from $S_0 = 1,\ R_0 = 1$:

$$S_l = \prod_{j=1}^{l} s_j, \qquad R_l = R_{l-1} + (k_l - 1)\, d_l\, S_{l-1}, \qquad P_{\mathrm{left}}^{(l)} = (k_l - 1)\, d_l, \qquad P_{\mathrm{right}}^{(l)} = 0 \tag{21-9}$$

where $k_l, s_l, d_l$ are layer-$l$ kernel width, stride, and dilation, $S_l, R_l$ are cumulative stride and receptive field, and $P_{\mathrm{left}}^{(l)}, P_{\mathrm{right}}^{(l)}$ are causal left/right padding sizes. **10-second check**: Three layers $(k_l,s_l,d_l)=(3,1,1),(3,1,2),(3,1,4)$ give $P_{\mathrm{left}}=2,4,8$ and $R_3=1+2+4+8=15$ samples.

<a name="sec-21-4-2"></a>

### 21.4.2 Cheat Card 2: Neural Codecs, Multi-Stream AR, GQA & 3D TMRoPE

**(1) VQ-VAE straight-through estimator and RVQ residual energy**: When each Voronoi cell centroid equals the conditional mean of its residuals, it minimizes cell MSE and never exceeds zero-vector reconstruction, guaranteeing nonincreasing expected energy across stages (and pointwise monotonicity if the codebook contains the zero vector). For residuals $0.1$ and $1.9$ with equal probability and one centroid $1$, MSE drops from $1.81$ to $0.81$ even though the first sample increases from $0.01$ to $0.81$; adding a zero codeword keeps the first sample at $0.01$.

$$\begin{aligned}
\mathbf{r}_{t,0} &= \mathbf{z}_t, \qquad a_{t,q} = \arg\min_{k} \|\mathbf{r}_{t,q-1} - \mathbf{e}_{q,k}\|_2^2, \qquad \mathbf{r}_{t,q} = \mathbf{r}_{t,q-1} - \mathbf{e}_{q,a_{t,q}}, \\
\hat{\mathbf{z}}_t &= \mathbf{z}_t + \operatorname{sg}\!\left[\sum_{q=1}^{Q}\mathbf{e}_{q,a_{t,q}} - \mathbf{z}_t\right], \qquad \mathbb{E}\!\left[\|\mathbf{r}_{t,q}\|_2^2\right] \le \mathbb{E}\!\left[\|\mathbf{r}_{t,q-1}\|_2^2\right].
\end{aligned} \tag{21-10}$$

where $\mathbf{z}_t, \hat{\mathbf{z}}_t$ are continuous and quantized features, $\mathbf{e}_{q,k}$ is layer-$q$ entry-$k$ codeword, $\mathbf{r}_{t,q}$ is stage-$q$ residual, $a_{t,q}$ is the selected index, and $\operatorname{sg}[\cdot]$ is stop-gradient.

**(2) Multi-stream delay-pattern joint probability**: Staggering codebook $q$ by $\Delta_q \in \mathbb{Z}_{\ge 0}$ allows parallel per-step emission over $T + \Delta_{\max}$ total steps at extra latency $\Delta_{\max}/f_r$:

$$P(\mathbf{a}_{1:T,1:Q}) = \prod_{s=1}^{T + \Delta_{\max}} \prod_{q=1}^{Q} P\!\left(a_{s-\Delta_q,\, q} \,\Big|\, \{a_{s'-\Delta_{q'},\, q'} : s' < s\}\right) \tag{21-11}$$

where $s$ is the schedule step, $T$ is frame count, $Q$ is codebook depth, $\Delta_q$ is layer-$q$ delay, and $\Delta_{\max}=\max_q \Delta_q$. **10-second check**: Moshi ($f_r=12.5\ \mathrm{Hz},\ \Delta_{\max}=1$) adds $1/12.5=80\ \mathrm{ms}$ latency and runs `101` steps for $T=100$ frames.

**(3) GQA attention, 1D RoPE relative-offset invariance, and KV-cache byte ledger**: Orthogonal 2D rotations make inner products depend solely on relative offset $n-m$ with frequencies $\theta_j = \theta_{\mathrm{base}}^{-2(j-1)/d_k}$; text-only 3D TMRoPE sets $(t,t,t)$ and collapses to 1D RoPE:

$$\begin{aligned}
\mathbf{R}(\theta_j m)^\top \mathbf{R}(\theta_j n) &= \mathbf{R}\!\bigl(\theta_j(n - m)\bigr), \\
\mathrm{VRAM}_{\mathrm{KV}} &= 2 \cdot L_{\mathrm{lyr}} \cdot B \cdot n_{\mathrm{kv}} \cdot T \cdot d_k \cdot \frac{b_{\mathrm{kv}}}{8}\ \mathrm{bytes}.
\end{aligned} \tag{21-12}$$

where $\mathbf{R}(\cdot)$ is a 2D rotation matrix, $m,n$ are query/key indices, $L_{\mathrm{lyr}}$ is layer count, $B$ is batch size, $n_{\mathrm{kv}}$ is KV head count, $d_k$ is head dimension, and $b_{\mathrm{kv}}$ is KV bit width (factor `2` counts K and V). **10-second check**: $L_{\mathrm{lyr}}=28, B=1, n_{\mathrm{kv}}=4, T=1024, d_k=128, b_{\mathrm{kv}}=16 \Rightarrow 56.0\ \mathrm{MiB}$.

<a name="sec-21-4-3"></a>

### 21.4.3 Cheat Card 3: CTC/RNN-T Alignment, OT-CFM Flow Matching & Audio RL

**(1) CTC path marginalization and exact logit gradient**: The gradient equals predicted probability minus aligned posterior occupancy; on expanded target $\mathbf{y}'=(\varnothing, y_1, \varnothing, \dots, y_U, \varnothing)$:

$$P(\mathbf{y}\mid \mathbf{X}) = \sum_{\boldsymbol{\pi}\in \mathcal{B}^{-1}(\mathbf{y})} \prod_{t=1}^{T} p_{t,\pi_t}, \qquad \frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{t,k}} = p_{t,k} - \frac{1}{P(\mathbf{y}\mid \mathbf{X})}\sum_{s:\, y'_s = k} \alpha_t(s)\,\beta_t(s) \tag{21-13}$$

where $p_{t,k}, z_{t,k}$ are probability and logit for label $k$ at frame $t$, $\alpha_t(s)$ is the forward variable, and $\beta_t(s)$ uses the **exclusive** backward convention matching Chapter 4 (excluding $p_{t,y'_s}$; Graves's inclusive form divides by $p_{t,k}$). **10-second check**: For $T=2$, target `a`, and $p(\mathrm{a})=p(\varnothing)=0.5$, three valid paths sum to $P=0.75$, giving frame-1 gradient $0.5-0.5/0.75=-1/6$.

**(2) OT-CFM straight-line flow matching and Dual-CFG**: Regresses constant straight-line velocity with dual-condition extrapolation; by rule `N2`, $\tau \in [0, 1]$ travels from noise $\mathbf{x}_0$ to data $\mathbf{x}_1$:

$$\begin{aligned}
\mathcal{L}_{\mathrm{CFM}}(\theta) &= \mathbb{E}_{\tau,\mathbf{x}_0,\mathbf{x}_1}\!\left[\big\|\mathbf{v}_\theta(\mathbf{x}_\tau,\tau,\mathbf{c}) - (\mathbf{x}_1 - \mathbf{x}_0)\big\|_2^2\right], \\
\tilde{\mathbf{v}} &= \mathbf{v}(\varnothing,\varnothing) + w_1\bigl(\mathbf{v}(\mathbf{c}_1,\varnothing) - \mathbf{v}(\varnothing,\varnothing)\bigr) + w_2\bigl(\mathbf{v}(\mathbf{c}_1,\mathbf{c}_2) - \mathbf{v}(\mathbf{c}_1,\varnothing)\bigr).
\end{aligned} \tag{21-14}$$

where $\mathbf{v}_\theta$ is the predicted velocity field, $\mathbf{c}_1,\mathbf{c}_2$ are dual modality conditions (e.g., text and video), and $w_1,w_2 \ge 1$ are guidance scales. **10-second check**: $\mathbf{v}(\varnothing,\varnothing)=0,\ \mathbf{v}(\mathbf{c}_1,\varnothing)=1,\ \mathbf{v}(\mathbf{c}_1,\mathbf{c}_2)=1.5,\ w_1=2, w_2=3 \Rightarrow \tilde{\mathbf{v}}=0+2(1)+3(0.5)=3.5$.

**Absorbing-mask discrete diffusion (MDLM) ELBO (recalled from Appendix C Eq. `(23-20)`, rule `N2` reverse masking time)**: Forward masking time $\tau_{\mathrm{mask}} = 1 - \tau \in [0, 1]$ ($0$ clean $\to 1$ full mask) absorbs clean tokens $\mathbf{x}_0$ into `[MASK]` (written `[M]`):

$$-\ln p_\theta(\mathbf{x}_0) \le \int_0^1 \frac{-\bar{\alpha}'_{\tau_{\mathrm{mask}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}}\,\mathbb{E}_{q(\mathbf{x}_{\tau_{\mathrm{mask}}}\mid \mathbf{x}_0)}\!\left[\sum_{i:\, x_{\tau_{\mathrm{mask}},i}=\mathrm{[M]}} -\ln \hat{p}_\theta(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}})\right]\mathrm{d}\tau_{\mathrm{mask}}.$$

where $\bar{\alpha}_{\tau_{\mathrm{mask}}}$ is clean-token survival probability, $\bar{\alpha}'_{\tau_{\mathrm{mask}}}$ is its derivative, and $\hat{p}_\theta(x_{0,i}\mid\mathbf{x}_{\tau_{\mathrm{mask}}})$ is the denoiser prediction. **10-second check**: Under linear schedule $\bar{\alpha}_{\tau_{\mathrm{mask}}}=1-\tau_{\mathrm{mask}}$, outer weight $1/\tau_{\mathrm{mask}}$ cancels marginal mask probability $\tau_{\mathrm{mask}}$, so per-token CE $0.40+1.20\tau_{\mathrm{mask}}$ integrates exactly to `1.0000 nats`.

**(3) DPO, GRPO, GSPO, and DiffRO core objectives** (complete derivations in Appendix C §23.1):

$$\begin{aligned}
\mathcal{L}_{\mathrm{DPO}}(\theta) &= -\mathbb{E}\!\left[\ln \sigma\!\left(\beta_{\mathrm{DPO}}\ln\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)} - \beta_{\mathrm{DPO}}\ln\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right)\right], \\
\hat{A}_j &= \frac{r_j - \mu_R}{\sigma_R + \delta}, \qquad s_j(\theta) = \left(\frac{\pi_\theta(y_j\mid x)}{\pi_{\mathrm{old}}(y_j\mid x)}\right)^{1/|y_j|}, \\
\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial z_{t,k}} &= \frac{1}{T_g}\,\tilde{y}_{t,k}\!\left(\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial \tilde{y}_{t,k}} - \sum_{v=1}^{V}\tilde{y}_{t,v}\,\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial \tilde{y}_{t,v}}\right).
\end{aligned} \tag{21-15}$$

where $y_w, y_l$ are chosen/rejected responses, $\beta_{\mathrm{DPO}}$ is inverse temperature, $\mu_R, \sigma_R$ are group mean and std, $s_j(\theta)$ is the GSPO sequence ratio, $T_g$ is Gumbel temperature, and $\tilde{y}_{t,k}$ is the soft probability (straight-through bias counterexample in Appendix C §23.1.2). **10-second check**: $\beta_{\mathrm{DPO}}=0.1$ with log-ratio gap `10` yields $-\ln\sigma(1)\approx 0.3133$; 4-step product `1.04` yields $s_j=1.04^{1/4}\approx 1.0099$.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en&embed=1" data-sim-title="Lab 6 Micro-Simulator: Binary GiB VRAM Concurrency & Heterogeneous Quantization">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 6 Binary GiB Concurrency & Three-Subsystem Quantization
      <span class="sim-embed-sub">Adjust frame rate, context length, and per-subsystem bit widths to inspect H100 concurrency limits and quantization distortion alongside Eq. (21-16) and (21-17)</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Launch Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-21-4-4"></a>

### 21.4.4 Cheat Card 4: Streaming Serving, Heterogeneous Quantization, Queueing & Evaluation

**(1) Roofline arithmetic intensity and HBM bandwidth concurrency ceiling**: When arithmetic intensity $I < I^* = P_{\max}/B_{\mathrm{HBM}}$, serving is memory-bandwidth-bound; per-step bandwidth headroom minus weights divides across per-stream KV loads (bit widths $b_w, b_a$ in bits, divided by 8 for bytes):

$$\begin{aligned}
I(M, d_{\mathrm{in}}, d_{\mathrm{out}}) &= \frac{2}{\dfrac{b_w / 8}{M} + \dfrac{b_a}{8}\!\left(\dfrac{1}{d_{\mathrm{in}}} + \dfrac{1}{d_{\mathrm{out}}}\right)} = \frac{16}{\dfrac{b_w}{M} + b_a\!\left(\dfrac{1}{d_{\mathrm{in}}} + \dfrac{1}{d_{\mathrm{out}}}\right)}, \\
C_{\max} &= \left\lfloor \frac{\dfrac{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}}{f_r} - W_{\mathrm{bytes}}}{S \cdot K_{\mathrm{tok}}} \right\rfloor
\end{aligned} \tag{21-16}$$

where $M$ is batched token count per step, $d_{\mathrm{in}}, d_{\mathrm{out}}$ are linear layer dimensions, $\eta_{\mathrm{bw}}$ is effective HBM utilization, $W_{\mathrm{bytes}}$ is total weight bytes, $S$ is per-stream context length, and $K_{\mathrm{tok}}=2 L_{\mathrm{lyr}} n_{\mathrm{kv}} d_k (b_{\mathrm{kv}}/8)$ is bytes per KV token. **10-second check**: $M=1, b_w=b_a=16, d_{\mathrm{in}}=d_{\mathrm{out}}=4096$ gives $I\approx 1.0\ \mathrm{FLOP/B}\ll I^*\approx 295$ (strictly memory-bound); H100 7.6B FP16 at $12.5\ \mathrm{Hz}$ leaves `~173.0 GiB` bandwidth headroom for `1.00 GiB` 8K-token streams, giving $C_{\max}=173$ streams (80 GiB VRAM caps earlier near `61` streams).

**(2) Second-order Hessian quantization bound, KKT bit allocation, and Kingman queueing delay**: Higher-curvature subsystems receive logarithmically more bits, while queueing wait diverges hyperbolically as utilization $\rho_{\mathrm{util}}\to 1$ (proofs in Appendix C §23.5–§23.6):

$$\begin{aligned}
\mathbb{E}[\Delta\mathcal{L}_l] &\approx \frac{\Delta_l^2}{24}\operatorname{Tr}(\mathbf{H}_l), \qquad
B_l^* = \bar{B} + \frac{1}{2}\log_2\!\left(\frac{\rho_l}{\prod_m \rho_m^{N_m / N_{\mathrm{tot}}}}\right), \\
W_q^{\mathrm{Kingman}} &\approx \frac{\rho_{\mathrm{util}}}{1 - \rho_{\mathrm{util}}}\cdot\frac{c_a^2 + c_s^2}{2}\cdot\mathbb{E}[S].
\end{aligned} \tag{21-17}$$

where $\Delta_l$ is layer-$l$ quantization step, $\operatorname{Tr}(\mathbf{H}_l)$ is Hessian trace, $\bar{B}$ is average bit budget, $\rho_l$ is per-parameter sensitivity density, $N_m/N_{\mathrm{tot}}$ is parameter share, $\rho_{\mathrm{util}}$ is server utilization, $c_a^2, c_s^2$ are squared arrival/service CVs, and $\mathbb{E}[S]$ is mean service time. **10-second check**: Sensitivity `16×` above average adds $\frac{1}{2}\log_2 16=+2\ \mathrm{bit}$; at $\rho_{\mathrm{util}}=0.8, c_a^2=c_s^2=1, \mathbb{E}[S]=50\ \mathrm{ms}$, wait is $(0.8/0.2)\times 1\times 50=200\ \mathrm{ms}$.

**(3) Core audio evaluation metrics and PSD-safe FAD**: WER measures edit share, `SIM-o` anchors to raw recordings, and `FAD` truncates tiny floating-point negative eigenvalues $\lambda_k^+=\max(\lambda_k,0)$ after symmetric eigendecomposition to avoid imaginary square roots:

$$\begin{aligned}
\mathrm{WER} &= \frac{N_S + N_D + N_I}{N_{\mathrm{ref}}}, \qquad \mathrm{SIM\text{-}o} = \frac{\mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{orig}}}{\|\mathbf{e}_{\mathrm{gen}}\|_2 \|\mathbf{e}_{\mathrm{orig}}\|_2}, \\
\mathrm{FAD}_{\mathrm{PSD}} &= \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g) - 2\sum_{k=1}^{d}\sqrt{\lambda_k^+\!\left(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}\right)}.
\end{aligned} \tag{21-18}$$

where $N_S, N_D, N_I$ are substitution, deletion, and insertion counts over $N_{\mathrm{ref}}$ reference words; $\mathbf{e}_{\mathrm{gen}}, \mathbf{e}_{\mathrm{orig}}$ are synthesized and raw reference speaker embeddings; and $(\boldsymbol{\mu}_r,\boldsymbol{\Sigma}_r), (\boldsymbol{\mu}_g,\boldsymbol{\Sigma}_g)$ are real and generated embedding statistics. **10-second check**: $N_{\mathrm{ref}}=20$ with $N_S=2, N_D=1, N_I=1$ gives $\mathrm{WER}=20.0\%$; 1D equal-variance Gaussians $\mu_r=0, \mu_g=1, \sigma_r^2=\sigma_g^2=4$ give $\mathrm{FAD}_{\mathrm{PSD}}=1^2+(4+4)-2\sqrt{16}=1.0$.

---

<a name="sec-21-5"></a>

## 21.5 Fifteen Numerical and Engineering-Convention Trap Drills (E21-01–E21-15)

When translating equations into production code, the costliest bugs stem from **FP16 overflow, silence log underflow, scale mismatch, axis scrambling, sign flips, and evaluation drift**. Each drill below contrasts the broken baseline against the canonical fix and is deterministically verified by [`verify_appendix_a.py`](../codes/chapters/appendix_a/verify_appendix_a.py).

![Fig. 83 Error Magnitude Comparison Across 15 Recurring Audio and Omni Numerical/Convention Traps](../figures_en/fig83_appa_numerical_traps_error.png)

**Three-Step Guide to Fig. 83**:

1. **Read the three color tiers in Panel `(a)`**: Rust (`E21-01–05`) covers front-end math, quantization, and tensor layout (`NaN` crash, $10^{12}$ gradient, `68.4%` dead codes, `-2.2 dB`); gold (`E21-06–10`) covers flow matching, RTF, memory units, and `SIM` (`2×` chord overshoot `7.21`, `2500 ms` 10-s backlog); navy (`E21-11–15`) covers CTC, causal conv, RoPE, GQA, and WER (`100 pp` phantom swing).
2. **Trace the queue curves in Panel `(b)`**: In `E21-08`, hop duration is `80 ms`; dividing `100 ms` compute by the `320 ms` window reports a fake `0.31`, while true $\mathrm{RTF}_{\mathrm{hop}}=1.25$ builds $125\times 20=2500\ \mathrm{ms}$ backlog in `10 s`. Dropping step time to `64.8 ms` gives $\mathrm{RTF}_{\mathrm{hop}}=0.81$ and zero backlog (dashed green).
3. **Inspect the top-left inset (`E21-04`)**: Skipping pre-shift on even-level FSQ drops $1/4$ of levels per axis; scaling from `1D` to `6D`, dead-code rate follows $1-(3/4)^D$ and hits `68.4%` by `4D`.

As a **lookup appendix**, the 15 verification cards below (`E21-01`–`E21-15`) serve on-demand porting and benchmark audits. Run `.venv/bin/python scripts/omni_lab.py run appendix_a` (or `run E21-01 --trace` for a single card) to reproduce every value:

| Exercise Tier | IDs | Core Audit Themes & Cross-Chapter Links |
|---|---|---|
| **[T1 Warmup]** | [E21-01](#e21-01), [E21-09](#e21-09), [E21-11](#e21-11), [E21-15](#e21-15) | FP16 overflow, `GiB/GB` & `kbps`, CTC collapse order, WER normalization (links `E04-01` / `E15-01`) |
| **[T2 Derivation]** | [E21-04](#e21-04), [E21-06](#e21-06), [E21-07](#e21-07), [E21-08](#e21-08), [E21-10](#e21-10), [E21-12](#e21-12) | Even FSQ dead codes, OT-CFM sign, CFG conversion, hop RTF (links `E15-09`), `SIM-o/r`, causal conv |
| **[T3 Experiment]** | [E21-02](#e21-02), [E21-03](#e21-03), [E21-05](#e21-05), [E21-14](#e21-14) | Log-Mel silence grad, HTK vs. Slaney, `(B,Q,T)` `reshape` negative SNR, GQA `tile` corruption |
| **[T4 System]** | [E21-13](#e21-13) | Long-context RoPE base mismatch & high-frequency dephasing |

<a name="sec-21-5-1"></a>

### 21.5.1 Front-End Stability, Quantization & Tensor Axis Traps (E21-01–E21-05)

<a id="e21-01"></a>

#### E21-01: `[T1 Warmup]` Half-Precision Softmax Overflow & Log-Sum-Exp Stabilization

**Problem**: Given logits $\mathbf{z} = [2.0, 1.0, 0.0]^\top$, residual shifts produce $\mathbf{z} + 100$ (`float16`) and $\mathbf{z} + 1000$ (`float64`). Since `float16` tops out at $65{,}504$, find the safe exponent ceiling, the naive failure mode, and the stabilized probabilities and max absolute error after max-subtraction.

<details>
<summary>Hint</summary>

- **Key handle**: The `float16` exponent ceiling is $\ln 65504$; Softmax is exactly invariant to constant shifts.
- **Common pitfall**: Switching to `bfloat16` does not eliminate the need for max-shift—two-step `log(softmax)` still underflows on large logits.

</details>

<details>
<summary>Key Step</summary>

The critical exponent limit is $\ln 65504 \approx 11.0899$ for `float16` and $\ln(1.7977\times 10^{308}) \approx 709.78$ for `float64`; naive exponentiation overflows to `inf/inf = NaN` in both cases.

</details>

<details>
<summary>Final Answer</summary>

Subtract $m = \max_j z_j$ and reduce in high precision:

$$
\mathrm{softmax}(\mathbf{z})_i = \frac{e^{z_i - m}}{\sum_j e^{z_j - m}} \approx [0.665241,\; 0.244728,\; 0.090031].
$$

Stabilized evaluation achieves $0.0$ max error in both precisions. Likewise, single-precision two-step $\ln(\mathrm{softmax}(z)_i)$ hits normal underflow at $z_i - m < -87.34$ and rounds to `0` ($-\infty$) at $-103.97$ ($\ln 2^{-150}$), so always use fused $\operatorname{log\_softmax}(z)_i = (z_i - m) - \ln\sum_j e^{z_j - m}$.

```python
# Wrong: direct exp overflows float16 above 11.09 -> NaN
probs_bad = np.exp(z_fp16) / np.sum(np.exp(z_fp16))
# Right: upcast and subtract row max -> shift-invariant, 0.0 error
z64 = z_fp16.astype(np.float64); ex = np.exp(z64 - z64.max(axis=-1, keepdims=True))
probs_ok = ex / ex.sum(axis=-1, keepdims=True)
```

</details>

<a id="e21-02"></a>

#### E21-02: `[T3 Experiment]` Log-Mel Silence Underflow & Gradient Explosion

**Problem**: Given Mel frame energies $\mathbf{E} = [1.0, 0.25, 10^{-4}, 0.0]$ (final frame exact digital silence), compare (a) $\ln E$, (b) $\ln(E + 10^{-12})$, and (c) $\ln\max(E, 10^{-5})$ in silence log value, dynamic range, derivative at $E=0$, and $L_2$ CMVN distortion on the first 3 speech frames.

<details>
<summary>Hint</summary>

- **Key handle**: Contrast the exploding derivative $\frac{\mathrm{d}}{\mathrm{d}E}\ln(E+\varepsilon)=1/(E+\varepsilon)$ at $E=0$ with the zero derivative inside a clamped dead zone.
- **Common pitfall**: Assuming a tinier additive epsilon is cleaner—smaller epsilons distort utterance-level CMVN statistics more severely.

</details>

<details>
<summary>Key Step</summary>

Direct $\ln 0$ yields $-\infty$. The two protection schemes compare as follows:

| Protection Formula | Silence Log Value | Dynamic Range | Derivative at $E=0$ | Training Impact |
|---|---|---|---|---|
| Additive $\ln(E + 10^{-12})$ | $-27.6310\ \mathrm{nats}$ | $27.6310\ \mathrm{nats}$ | $1.0 \times 10^{12}$ | Skews mean/std; explodes backward grad |
| Clamped $\ln\max(E, 10^{-5})$ | $-11.5129\ \mathrm{nats}$ | $11.5129\ \mathrm{nats}$ | $0.0$ | Cuts range by `~2.4×`; zero silence grad |

</details>

<details>
<summary>Final Answer</summary>

Adding $10^{-12}$ shifts the CMVN-normalized speech frames by $0.825242$ ($L_2$ norm). Acoustic front-ends should clamp with `max(E, 1e-5)` for bounded dynamic range and zero silence gradient.

```python
# Wrong: log(0) -> -inf; +1e-12 explodes silence grad to 1e12 and skews CMVN
log_bad = np.log(mel_energy + 1e-12)
# Right: floor clamp bounds range and zeroes gradient in digital silence
log_ok = np.log(np.maximum(mel_energy, 1e-5))
```

</details>

<a id="e21-03"></a>

#### E21-03: `[T3 Experiment]` HTK vs. Slaney Mel Filterbank Mismatch

**Problem**: At $f_s = 16\ \mathrm{kHz}$, $N_{\mathrm{fft}} = 512$, and $B_{\mathrm{mel}} = 80$, compute HTK and area-normalized Slaney Log-Mel spectra on a synthetic voiced frame with three formants ($700 / 1{,}200 / 2{,}500\ \mathrm{Hz}$, $f_0 = 140\ \mathrm{Hz}$). Compare band-10 center frequency, max center-frequency gap, $F_1$ peak bin, and full-spectrum MAE.

<details>
<summary>Hint</summary>

- **Key handle**: By Eq. `(21-1)`, Slaney spaces bands linearly below $1\ \mathrm{kHz}$ and multiplies by $2/(f_r-f_l)$, shifting both peak indices and amplitudes.
- **Common pitfall**: Checking only `n_mels=80` and `n_fft=512` while overlooking `htk=False` and `norm="slaney"` defaults.

</details>

<details>
<summary>Key Step</summary>

Band 10 jumps from $285.65\ \mathrm{Hz}$ (HTK) to $409.63\ \mathrm{Hz}$ (Slaney); the largest center-frequency gap occurs at band 63, reaching $262.15\ \mathrm{Hz}$.

</details>

<details>
<summary>Final Answer</summary>

The $700\ \mathrm{Hz}$ $F_1$ peak shifts from band 21 to band 18, and combined with area normalization, the Log-Mel MAE hits $3.4452\ \mathrm{nats}$. Always pin both Mel scale and area-normalization flags to match upstream checkpoints.

</details>

<a id="e21-04"></a>

#### E21-04: `[T2 Derivation]` ★ Even-Level FSQ Naive Rounding & 68.36% Dead-Code Trap

**Problem**: On $z \in [-6, 6]$ for even-level $L = 4$ (half-width $h = 1.5$) FSQ, compare (a) $\operatorname{round}(1.5\tanh z)$, (b) $\operatorname{round}(2.0\tanh z)$, (c) pre-shift rounding, and (d) Mentzer offset in realized level count, 4D `[4,4,4,4]` dead-code rate, symmetry error, and $z=0$ output.

<details>
<summary>Hint</summary>

- **Key handle**: Because $\tanh(z)\in(-1,1)$, $1.5\tanh(z)$ never reaches $\pm 1.5$, yielding only 3 levels per axis and $(3/4)^D$ reachable states in $D$ dimensions (see Fig. 83(b) inset and Ch 3 §3.2.4).
- **Common pitfall**: Multiplying by $L/2 = 2.0$ instead yields 5 levels and overflows the vocabulary.

</details>

<details>
<summary>Key Step</summary>

Formula (a) emits only $\{-1, 0, +1\}$ (3 levels), shrinking 4D codes from $256$ to $81$ for a dead-code rate of:

$$
R_{\mathrm{dead}} = \left(1 - \frac{3^4}{4^4}\right)\times 100\% = \frac{175}{256}\times 100\% = 68.3594\%.
$$

</details>

<details>
<summary>Final Answer</summary>

Formula (b) overflows with 5 levels. Both Eq. `(21-2)` fixes hit exactly 4 levels: pre-shift rounding yields $0.0$ symmetry mean error on $\{-1.5,-0.5,+0.5,+1.5\}$, while Mentzer offset maps $z=0$ to $0.0$.

```python
# Wrong: rounding (-1.5, +1.5) gives only {-1, 0, +1} -> 68.36% 4D dead codes
q_bad = np.round(1.5 * np.tanh(z))
# Right: shift by h=1.5 to (0, 3) before rounding -> all 4 levels active
q_ok = np.clip(np.round(1.5 * np.tanh(z) + 1.5), 0, 3) - 1.5
```

</details>

<a id="e21-05"></a>

#### E21-05: `[T3 Experiment]` Silent Negative SNR from `reshape` Between `(B, Q, T)` and `(B, T, Q)`

**Problem**: Suppose `EnCodec/Mimi` outputs shape $(B, Q, T) = (2, 8, 8)$ ($Q=8$ RVQ levels decaying as $0.65^q$) while a downstream LM expects $(B, T, Q)$. Compare misusing `reshape` against `swapaxes` in token mismatch rate, reconstructed SNR, and round-trip error.

<details>
<summary>Hint</summary>

- **Key handle**: `reshape` never swaps strides; when $Q=T$, shapes match identically while mixing different timestamps into the same frame's codebook stack.
- **Common pitfall**: Writing unit tests with $Q=T=8$ that assert shapes only; always test $Q\ne T$ and assert element values.

</details>

<details>
<summary>Key Step</summary>

On the $(2, 8, 8)$ square boundary, `reshape` succeeds silently while scrambling `106 / 128` tokens (`82.81%` mismatch), collapsing reconstructed SNR to $-2.23\ \mathrm{dB}$.

</details>

<details>
<summary>Final Answer</summary>

Use `np.swapaxes(codes, 1, 2)` (or `transpose(0, 2, 1)`) to swap codebook and time axes explicitly with $0.0$ round-trip error.

```python
# Wrong: at Q=T=8, reshape passes silently with 82.81% mismatch and -2.23 dB SNR
bad_btq = codes_bqt.reshape(B, T, Q)
# Right: swapaxes explicitly exchanges Q and T with 0.0 round-trip error
ok_btq = np.swapaxes(codes_bqt, 1, 2)
```

</details>

<a name="sec-21-5-2"></a>

### 21.5.2 Flow Matching, CFG, Real-Time Factor, Memory Units & Speaker Benchmarks (E21-06–E21-10)

<a id="e21-06"></a>

#### E21-06: `[T2 Derivation]` Velocity Sign Flip Between OT-CFM $\tau:0\to 1$ and DDPM $s:1\to 0$

**Problem**: Given prior noise $\mathbf{x}_0 = [-1.0, 0.5]^\top$ and target feature $\mathbf{x}_1 = [2.0, -1.5]^\top$ (chord length $\|\mathbf{x}_1 - \mathbf{x}_0\|_2 = \sqrt{13} \approx 3.605551$), run a 4-step forward Euler loop ($\Delta\tau = 0.25$) using Eq. `(21-3)` and compare endpoint errors when passing forward velocity $\mathbf{x}_1 - \mathbf{x}_0$ vs. reverse velocity $\mathbf{x}_0 - \mathbf{x}_1$.

<details>
<summary>Hint</summary>

- **Key handle**: Along a constant-velocity line, forward integration reaches $\mathbf{x}_1$, while flipping the sign walks one full chord backward from $\mathbf{x}_0$ to $2\mathbf{x}_0 - \mathbf{x}_1$.
- **Common pitfall**: Plugging a reverse-time checkpoint into `x = x + dt * v` and tuning step sizes instead of checking the sign.

</details>

<details>
<summary>Key Step</summary>

Forward velocity lands exactly on $[2.0, -1.5]^\top$ (endpoint error $0.0$); reverse velocity overshoots to $2\mathbf{x}_0 - \mathbf{x}_1 = [-4.0, 2.5]^\top$.

</details>

<details>
<summary>Final Answer</summary>

The reversed endpoint misses the target by exactly twice the chord length: $2\sqrt{13} \approx 7.211103$. Always check which endpoint corresponds to $\tau=0$ before porting flow checkpoints.

```python
# Wrong: adding reverse velocity v_rev = x0 - x1 in a +dt loop overshoots by 2x chord
x_bad = x_bad + dt * v_rev
# Right: add (x1 - x0) for forward OT-CFM, or subtract v_rev when porting reverse models
x_ok = x_ok - dt * v_rev
```

</details>

<a id="e21-07"></a>

#### E21-07: `[T2 Derivation]` ★ Over-Guidance from CFG Form A ($w$) vs. Form B ($\alpha = w - 1$)

**Problem**: Let $\mathbf{v}_u = [0.4, -0.2]^\top$, $\mathbf{v}_c = [1.6, 0.8]^\top$, and target $w_{\mathrm{cfg}} = 3.0$. Form A is $\mathbf{v}_u + w(\mathbf{v}_c - \mathbf{v}_u)$; Form B is $\mathbf{v}_c + \alpha(\mathbf{v}_c - \mathbf{v}_u)$. Verify Eq. `(21-4)`, then find the effective weight and $L_2$ error when mistakenly passing `3.0` or passing `1.0` to disable guidance in Form B.

<details>
<summary>Hint</summary>

- **Key handle**: Rewriting $\mathbf{v}_c = \mathbf{v}_u + (\mathbf{v}_c - \mathbf{v}_u)$ shows $w_{\mathrm{eff}} = \alpha + 1$.
- **Common pitfall**: Passing `1.0` to disable CFG in Form B actually applies $2\times$ guidance; pass `0.0` instead.

</details>

<details>
<summary>Key Step</summary>

The difference vector is $\Delta\mathbf{v} = \mathbf{v}_c - \mathbf{v}_u = [1.2, 1.0]^\top$ with norm $\|\Delta\mathbf{v}\|_2 = \sqrt{2.44} \approx 1.562050$.

</details>

<details>
<summary>Final Answer</summary>

- **Canonical conversion**: Passing $\alpha = 2.0$ via Eq. `(21-4)` matches Form A at $[4.0, 2.8]^\top$ (norm $4.882622$) to $8.88 \times 10^{-16}$.
- **Passing `3.0` directly**: Form B applies $w_{\mathrm{eff}} = 4.0$, inflating output to $[5.2, 3.8]^\top$ (norm $6.440497$) with $L_2$ error $1.562050$.
- **Attempting to disable with `1.0`**: Still applies $2\times$ guidance with the same $1.562050$ error.

```python
# Wrong: passing Form A w=3.0 into Form B silently applies w_eff=4.0
v_bad = v_c + w_target * (v_c - v_u)
# Right: convert via alpha = w - 1 (Eq. 21-4), matching Form A to 8.88e-16
v_ok = v_c + (w_target - 1.0) * (v_c - v_u)
```

</details>

<a id="e21-08"></a>

#### E21-08: `[T2 Derivation]` Dividing Streaming RTF by Window Length Instead of Hop Duration

**Problem**: A streaming module has window length $D_{\mathrm{win}} = 320\ \mathrm{ms}$, hop $D_{\mathrm{hop}} = 80\ \mathrm{ms}$, and step compute time $T_{\mathrm{comp}} = 100\ \mathrm{ms}$ (linking Chapter 15 `E15-09`). Using Eq. `(21-5)`, compare window-normalized vs. hop-normalized $\mathrm{RTF}/\mathrm{RTFx}$ and compute the queue backlog after $10\ \mathrm{s}$.

<details>
<summary>Hint</summary>

- **Key handle**: One new chunk arrives every $80\ \mathrm{ms}$ while compute takes $100\ \mathrm{ms}$, adding $20\ \mathrm{ms}$ of debt across 125 steps in 10 s (see Fig. 83(b)).
- **Common pitfall**: Reading $\mathrm{RTF}_{\mathrm{win}} = 0.3125$ as 3× real time ignores the `240 ms` overlap shared with the prior window.

</details>

<details>
<summary>Key Step</summary>

Dividing by window length reports an illusory $\mathrm{RTF}_{\mathrm{win}} = 100/320 = 0.3125$ ($\mathrm{RTFx}_{\mathrm{win}} = 3.20$).

</details>

<details>
<summary>Final Answer</summary>

By Rule `N7`, normalizing by new hop duration gives true $\mathrm{RTF}_{\mathrm{hop}} = 100/80 = 1.2500 > 1$ ($\mathrm{RTFx}_{\mathrm{hop}} = 0.80$). Over $10\ \mathrm{s}$, dead queue lag reaches:

$$
L_{\mathrm{queue}}(10\ \mathrm{s}) = (1.25 - 1.0) \times 10{,}000 = 2{,}500.0\ \mathrm{ms}.
$$

```python
# Wrong: dividing by 320 ms window reports fake RTF=0.3125 (3.2x real time)
rtf_bad = t_comp_ms / d_win_ms
# Right: dividing by 80 ms hop exposes RTF=1.25 > 1 (2500 ms backlog in 10 s)
rtf_ok = t_comp_ms / d_hop_ms
```

</details>

<a id="e21-09"></a>

#### E21-09: `[T1 Warmup]` Binary `MiB/GiB` vs. Decimal `MB/GB` Memory and Bitrate Errors

**Problem**: (1) Using Eq. `(21-6)`, find the relative gaps between `GiB/GB` and `MiB/MB`; compute the overflow deficit (in `MiB`) when placing a $23.0\ \mathrm{GiB}$ allocation into a decimal $24\ \mathrm{GB}$ pool, and convert $24.5\ \mathrm{GB}$ into `GiB`. (2) Convert `Mimi` `1.1 kbps` into `B/s` and find the inflation factor if misread as `1.1 KiB/s`.

<details>
<summary>Hint</summary>

- **Key handle**: $1\ \mathrm{GiB} = 1024^3 \approx 1.07374\times 10^9\ \mathrm{B}$; lowercase `b` is bits and uppercase `B` is bytes ($1\ \mathrm{B}=8\ \mathrm{b}$).
- **Common pitfall**: Treating `kbps` as `KiB/s` overestimates bandwidth by $8.192\times$.

</details>

<details>
<summary>Key Step</summary>

`GiB` exceeds `GB` by $7.3742\%$ and `MiB` exceeds `MB` by $4.8576\%$. Converting gives $24.5\ \mathrm{GB} \approx 22.8174\ \mathrm{GiB}$, while $23.0\ \mathrm{GiB} \approx 24.6961\ \mathrm{GB}$ overflows a decimal $24\ \mathrm{GB}$ pool by $-663.82\ \mathrm{MiB}$.

</details>

<details>
<summary>Final Answer</summary>

`1.1 kbps` equals $1.1\times 1000 / 8 = 137.50\ \mathrm{B/s}$; misreading it as $1.1\ \mathrm{KiB/s} = 1{,}126.4\ \mathrm{B/s}$ inflates bitrate budgets by $8.192\times$.

</details>

<a id="e21-10"></a>

#### E21-10: `[T2 Derivation]` ★ Speaker Similarity Inflation Between `SIM-o` and `SIM-r`

**Problem**: In a $192$-D speaker embedding space, raw timbre $\mathbf{e}_o$, orthogonal codec coloration $\alpha_{\mathrm{codec}}\mathbf{u}_c$ ($\alpha_{\mathrm{codec}}=0.55$), and orthogonal synthesis error $\beta_{\mathrm{syn}}\mathbf{u}_s$ ($\beta_{\mathrm{syn}}=0.40$) are mutually orthogonal. With reconstructed reference $\mathbf{e}_r \propto \mathbf{e}_o + \alpha_{\mathrm{codec}}\mathbf{u}_c$ and synthesized vector $\mathbf{e}_g \propto \mathbf{e}_o + \alpha_{\mathrm{codec}}\mathbf{u}_c + \beta_{\mathrm{syn}}\mathbf{u}_s$, compute $\mathrm{SIM\text{-}o}$, $\mathrm{SIM\text{-}r}$, and the inflation bias.

<details>
<summary>Hint</summary>

- **Key handle**: Mutual orthogonality reduces norms to Pythagoras and dot products to matching-basis coefficient products.
- **Common pitfall**: Comparing `SIM-r` from one paper against `SIM-o` from another rewards shared codec coloration $\alpha_{\mathrm{codec}}^2$.

</details>

<details>
<summary>Key Step</summary>

Closed-form evaluation gives:

$$
\mathrm{SIM\text{-}o} = \frac{1}{\sqrt{1 + 0.55^2 + 0.40^2}} \approx 0.826898, \qquad
\mathrm{SIM\text{-}r} = \sqrt{1 + 0.55^2}\,\mathrm{SIM\text{-}o} \approx 0.943715.
$$

</details>

<details>
<summary>Final Answer</summary>

Simulation matches the closed form to $3.33 \times 10^{-16}$. Shared codec coloration inflates similarity by $+0.116817$; cross-model voice cloning comparisons must lock onto raw-audio $\mathrm{SIM\text{-}o}$.

</details>

<a name="sec-21-5-3"></a>

### 21.5.3 CTC Collapse, Causal Convolution, RoPE Base, GQA Broadcast & WER Traps (E21-11–E21-15)

<a id="e21-11"></a>

#### E21-11: `[T1 Warmup]` Reversed CTC Collapse Order Swallowing Double Letters

**Problem**: Given four CTC paths (`_` denotes $\varnothing$): `["a","a","_"]`, `["a","_","a"]`, `["h","e","l","l","_","l","o"]`, and `["b","o","_","o","k"]`, compare canonical collapse (merge repeats first, delete blanks second) against reversed order and count corrupted outputs.

<details>
<summary>Hint</summary>

- **Key handle**: Watch `_` inside `l, l, _, l` and `o, _, o`—merging first lets the blank separate identical consecutive letters.
- **Common pitfall**: Treating $\varnothing$ as ordinary silence and assuming deletion order does not matter.

</details>

<details>
<summary>Key Step</summary>

| Raw Alignment Path | Canonical Order (Merge, then Drop Blank) | Reversed Order (Drop Blank, then Merge) | Match? |
|---|---|---|---|
| `["a","a","_"]` | `"a"` | `"a"` | Yes |
| `["a","_","a"]` | `"aa"` | `"a"` | No (drops double) |
| `["h","e","l","l","_","l","o"]` | `"hello"` | `"helo"` | No (drops `l`) |
| `["b","o","_","o","k"]` | `"book"` | `"bok"` | No (drops `o`) |

</details>

<details>
<summary>Final Answer</summary>

Deleting blanks first causes identical neighbors to touch and merge, corrupting 3 out of 4 utterances. Custom CTC decoders must always deduplicate adjacent symbols before stripping blanks.

```python
# Wrong: drop blanks first -> ["b","o","_","o","k"] collapses to "bok"
no_b = [x for x in path if x != "_"]
bad = "".join(c for i, c in enumerate(no_b) if i == 0 or c != no_b[i - 1])
# Right: merge adjacent repeats first, then remove "_"
dedup = [c for i, c in enumerate(path) if i == 0 or c != path[i - 1]]
ok = "".join(c for c in dedup if c != "_")
```

</details>

<a id="e21-12"></a>

#### E21-12: `[T2 Derivation]` Seven-Sample Future Leakage from Symmetric Same-Padded 1D Convolutions

**Problem**: For three dilated 1D conv layers `(3,1)`, `(3,2)`, `(3,4)`, generate a length-40 standard normal input and three zero-mean std-`0.5` kernels with seed `2026`. Perturb $t_0+1$ by `+5.0` (impulse) or $t_0+1\dots$ end by `+5.0` (step) past $t_0=20$. Using Eq. `(21-9)`, compare leaked positions and peak amplitude for symmetric `same` vs. strict causal left padding on $t \le t_0$.

<details>
<summary>Hint</summary>

- **Key handle**: Each symmetric layer peeks $(k_l-1)d_l/2$ samples into the future, summing linearly across layers.
- **Common pitfall**: Using `padding="same"` in offline training breaks streaming chunk inference when future frames do not exist.

</details>

<details>
<summary>Key Step</summary>

Across three symmetric layers, cumulative future lookahead is $L_{\mathrm{right}} = 1 + 2 + 4 = 7$ samples.

</details>

<details>
<summary>Final Answer</summary>

Symmetric padding corrupts 7 past positions ($t\le t_0$) with peak leakage $1.410685$ (impulse) and $5.450844$ (step). Switching to Eq. `(21-9)` strict causal left padding $P_{\mathrm{left}}^{(l)}=(k_l-1)d_l$ and zero right padding cuts max future leakage to exactly $0.0$.

```python
# Wrong: symmetric padding peeks 7 future samples across three dilated layers
x_bad = np.pad(x, (pad // 2, pad // 2))
# Right: strict causal left padding P_left = (k - 1) * d -> 0.0 future leakage
x_ok = np.pad(x, ((k - 1) * d, 0))
```

</details>

<a id="e21-13"></a>

#### E21-13: `[T4 System]` ★ Long-Context RoPE Base Mismatch & High-Frequency Dephasing

**Problem**: In a $d=64$ head over a $25\ \mathrm{Hz}$ long stream ($m = 4{,}000$), set `q = np.random.default_rng(2026).normal(size=64) / 8` and `k = q.copy()`, rotating adjacent pairs to compute unscaled dot products. (1) Compare $\theta_{\mathrm{base}}=10^6$ vs. $10^4$ at lags `1,024` and `3,000`. (2) Compare matched vs. mismatched bases (query $10^6$, key $10^4$) for zero-lag dot-product difference between positions `100` and `500`.

<details>
<summary>Hint</summary>

- **Key handle**: Angular frequencies $\omega_i = \theta_{\mathrm{base}}^{-2i/d}$ make matched dot products depend only on $m-n$, whereas mismatched bases leave an absolute-position drift term $(\omega_i^{(q)}-\omega_i^{(k)})m$.
- **Common pitfall**: Testing only coordinate pair 0 (where $\omega_0=1$ always) hides base-mismatch bugs.

</details>

<details>
<summary>Key Step</summary>

| Relative Lag | Long-Context Base $\theta_{\mathrm{base}} = 10^6$ | Legacy Default $\theta_{\mathrm{base}} = 10^4$ | Physical Behavior |
|---|---|---|---|
| Lag $1{,}024$ steps | $+0.703245$ | $+0.382638$ | Fast high-frequency dephasing under low base |
| Lag $3{,}000$ steps | $+0.635807$ | $-0.164554$ | Long-range self-similarity flips negative |

</details>

<details>
<summary>Final Answer</summary>

Matched bases give $0.0$ zero-lag drift between positions `100` and `500`. Mismatched bases yield `0.568470` vs. `0.607666` (unrounded absolute drift $0.039195$). Serving engines must read and lock `rope_theta` verbatim from checkpoint configs.

</details>

<a id="e21-14"></a>

#### E21-14: `[T3 Experiment]` ★ GQA KV Head Expansion Corrupting 50% of Heads via `tile`

**Problem**: A GQA layer has $n_h = 8$ query heads and $n_{\mathrm{kv}} = 2$ KV heads (constant values $+1.0$ and $-3.0$). Compare `np.repeat` against misusing `np.tile` in head mapping order, corrupted head indices, query-head-1 output, and max absolute error.

<details>
<summary>Hint</summary>

- **Key handle**: Write out both 8-element index arrays: `repeat([0,1], 4)` groups contiguously while `tile([0,1], 4)` interleaves periodically.
- **Common pitfall**: Both produce identical shapes with zero runtime errors; unit tests must check per-head group alignment.

</details>

<details>
<summary>Key Step</summary>

`repeat` maps `[0,0,0,0,1,1,1,1]` (query head 1 gets `+1.0`); `tile` maps `[0,1,0,1,0,1,0,1]`, corrupting `{1,3,4,6}` (4/8 heads, 50%), flipping head 1 to `-3.0` with max absolute error `4.0`.

</details>

<details>
<summary>Final Answer</summary>

When exporting ONNX or coding custom kernels, always expand KV heads with `repeat` and assert per-head group indices explicitly.

```python
# Wrong: np.tile interleaves [0,1,0,1,0,1,0,1], silently corrupting 50% of heads
kv_bad = np.tile(kv_heads, (1, n_h // n_kv, 1, 1))
# Right: np.repeat duplicates contiguously [0,0,0,0,1,1,1,1]
kv_ok = np.repeat(kv_heads, n_h // n_kv, axis=1)
```

</details>

<a id="e21-15"></a>

#### E21-15: `[T1 Warmup]` Custom Regex vs. General Normalization: 100 pp Phantom WER Swing

**Problem**: Consider the phonetically equivalent English reference ``"In 2026, Dr. Lee is going to buy the color kit for $20."`` ($N=13$ words) and hypothesis `"in two thousand twenty six uh doctor lee is gonna buy the colour kit for twenty dollars"` (linking `E04-01` and `E15-01`). Compare raw scoring, basic punctuation/case stripping, a 7-rule bespoke regex, and Chapter 15's general `whisper_style_normalize` to show how protocol changes fabricate up to `100 pp` WER swings.

<details>
<summary>Hint</summary>

- **Key handle**: Tally casing, digits `2026`, title `Dr.`, contraction `gonna`, filler `uh`, spelling `colour`, and currency `` `$20` ``.
- **Common pitfall**: Combining WER numbers from different papers without pinning the exact text-normalizer version.

</details>

<details>
<summary>Key Step</summary>

| Text Normalization Pipeline | Sub / Del / Ins ($N$) | Measured WER | Error Driver |
|---|---|---|---|
| Raw word-by-word comparison | $S=9,\ D=0,\ I=4$ ($N=13$) | $100.00\%$ | Case, punctuation, digits, currency, titles, and UK/US spelling all fail |
| Lowercase & strip punctuation | $S=5,\ D=1,\ I=5$ ($N=13$) | $84.62\%$ | Still penalizes `2026`, `Dr.`, `` `$20` ``, `colour`, `gonna`, and `uh` |
| 7 bespoke regexes (counterexample only) | $S=0,\ D=0,\ I=0$ ($N=13$) | $0.00\%$ | Hardcodes dropping `uh` and expanding `gonna`/`Dr.`; invalid across corpora |
| Ch 15 general `whisper_style_normalize` | $S=2,\ D=1,\ I=1$ ($N=14$) | $28.57\%$ | Normalizes year, currency (`` `$20` `` becomes two words, $N=14$), and spelling; keeps `uh/gonna/Dr.` |

</details>

<details>
<summary>Final Answer</summary>

Relative to raw `100.00%`, bespoke regexes fabricate a `100.00 pp` phantom swing, and even general normalization shifts WER by `71.43 pp` (to `28.57%`). Cross-model WER tables must pin and disclose one shared normalizer without per-sentence hacks.

</details>

The summary ledger below collects all 15 deterministic trap verifications:

| Exercise ID | Trap Category | Broken Baseline Result | Canonical Fix Result | Related Chapters |
|---|---|---|---|---|
| `E21-01` | Softmax overflow | `fp16/fp64` both `NaN` (caps `11.09/709.78`) | Error `0.0`, `[0.6652, 0.2447, 0.0900]` | Ch 0 §0.1 |
| `E21-02` | Log-Mel silence underflow | `log(0)=-inf`; `+1e-12` grad `1e12` | `max(E,1e-5)` floor `-11.51`, grad `0.0` | Ch 0 §0.2, Ch 2 |
| `E21-03` | HTK vs. Slaney | Max center gap `262.15 Hz`, MAE `3.45 nats` | Lock scale & area norm; peaks align | Ch 0 §0.2, Ch 2 |
| `E21-04` | Even FSQ rounding | Only 3 levels (`68.36%` 4D dead) or 5 overflow | Pre-shift / Mentzer exact 4 levels, err `0.0` | Ch 3 §3.2 |
| `E21-05` | `(B,Q,T)` `reshape` | Silent mismatch `82.81%`, SNR `-2.23 dB` | `swapaxes(1, 2)` lossless round-trip (`0.0`) | Ch 3, Ch 6 |
| `E21-06` | OT-CFM sign flip | Overshoots by `7.2111` ($2\times$ chord) | Align $\tau:0\to 1$ direction, err `0.0` | Ch 5, Ch 8 |
| `E21-07` | CFG $w$ vs. $w-1$ | Implicitly applies $w=4$, err `1.5621` | Convert $\alpha=w-1$, delta `8.88e-16` | Ch 5, Ch 8 |
| `E21-08` | Window vs. hop RTF | Illusory `0.3125` (`3.2×` real time) | True `1.2500`, `2500 ms` 10-s backlog | Ch 1, 14, 15 |
| `E21-09` | `GiB` vs. `GB` / `kbps` | `23 GiB` in `24 GB` overflows `-663.82 MiB`; `8.192×` | Binary for VRAM, decimal for bitrate | Ch 3, Ch 14 |
| `E21-10` | `SIM-o` vs. `SIM-r` | `SIM-r = 0.9437` inflated by `+0.1168` | Lock raw-audio reference `SIM-o = 0.8269` | Ch 3, 5, 15 |
| `E21-11` | CTC collapse order | Drops double letters (`"book"→"bok"`, `3/4` fail) | Merge repeats then drop blanks (`4/4` pass) | Ch 4 §4.1 |
| `E21-12` | Causal vs. same conv | Symmetric leaks 7 future steps, peak `1.4107` | Strict left pad, `0.0` future leakage | Ch 0 §0.2, Ch 2–3 |
| `E21-13` | RoPE base mismatch | Lag 3000 flips `-0.1646`; loses shift inv. | Lock $\theta_{\mathrm{base}}=10^6$, drift `0.0` | Ch 0 §0.2, Ch 6, 14 |
| `E21-14` | GQA `tile` vs. `repeat` | Corrupts 4/8 query heads, err `4.0` | `np.repeat` exact contiguous groups | Ch 0 §0.2, Ch 6, 14 |
| `E21-15` | WER normalization | Raw `100.0%` vs. basic `84.62%` | General `28.57%`; bespoke 7-rule `0.0%` | Ch 4, Ch 15 |

<a name="sec-21-5-4"></a>

### 21.5.4 Four Audio Evaluation Red Lines & Eight-Element Reporting Card

Every quantitative claim across papers and launch reviews must satisfy the book's **Four Audio Evaluation Red Lines** and **Eight-Element Reporting Checklist** (full rubric in [Chapter 15](15_evaluation-benchmarks-selection.md)):

| Audit Item | Mandatory Acceptance Standard | Typical Disqualifying Counterexample |
|---|---|---|
| **Red Line 1: Panel Boundary** | Compare subjective scores only within one blind panel, CMOS, MUSHRA, or Bradley–Terry CI | Subtracting absolute MOS scores from different papers and listener panels |
| **Red Line 2: Proxy Boundary** | Treat UTMOS, FAD, and Whisper/LLM judges as trend proxies, never human blind-test substitutes | Claiming human parity from UTMOS gains or mixed `SIM-r` cloning scores |
| **Red Line 3: Streaming Real-Time** | Report lookahead frames, GPU SKU, concurrency, and hop-normalized $\mathrm{RTF}_{\mathrm{hop}}$ explicitly | Calling a $320\ \mathrm{ms}$-lookahead window-normalized $\mathrm{RTF}_{\mathrm{win}}$ strictly causal real time |
| **Red Line 4: Artifact Probes** | Audit emotion, lexical tones, and high-frequency fricatives after denoising, quantization, or low-bitrate coding | Shipping quantized audio models on clean WER or translation chrF alone while emotion collapses |
| **Eight-Element Completeness** | Disclose dataset split, acoustics, causality/lookahead, metric direction, matched baseline, aggregation, compute/latency, and primary source | Reporting a bare score while omitting normalizer version, sample rate, or confidence intervals |

Run either zero-GPU command from the repository root to verify all 15 trap assertions in under 0.1 s:

```bash
.venv/bin/python scripts/omni_lab.py run appendix_a
.venv/bin/python -m codes.chapters.appendix_a.verify_appendix_a --json
```
