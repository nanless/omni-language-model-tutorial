# Appendix A · Global Notation Standard, Red-Team Anti-Collision Rules, and Tensor Axis Reference for 11 Flagship Models

🌐 [简体中文](../chapters/38_appendix-symbols-math.md) ｜ **English**

> **Vol.7 Master Reference Scope and Single-Source Links**: This appendix belongs to **Vol.7 (Exercises and Appendices)** and serves as the sole mathematical notation standard, red-team anti-collision charter, cross-repository tensor-axis dictionary, and equation-namespace registry for all **nine volumes** (`Vol.0`–`Vol.8`, structured as `1 + 8`). All **137 canonical symbols**, **30 red-team guardrails**, and **12 Tier C local disambiguation groups** take [`schema/symbols_ssot.json`](../schema/symbols_ssot.json) (`v3.0.0`) as their machine single source of truth. Bilingual terminology lives in the [Interactive Glossary](../site_en/glossary.html) and [`docs/glossary.md`](../docs/glossary.md#english), paired with [HB-01](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md#sec-2-3), `Lab 1/2/6`, and [`numerical_traps.py`](../codes/chapters/appendix_a/core/numerical_traps.py) (`.venv/bin/python scripts/omni_lab.py run appendix_a`).

| Module | Core Scope | Companion Entry |
|---|---|---|
| Global rules and legacy aliases ([§A.1](#sec-38-1)) | Rules `N1`–`N9` and `P3` legacy alias consolidation | `Lab 1` / [`symbols_ssot.json`](../schema/symbols_ssot.json) |
| 137 canonical symbols ([§A.2](#sec-38-2)) | 6 grouped symbol tables plus 12 Tier C local scopes | `Lab 2` / [Interactive Glossary](../site_en/glossary.html) |
| 30 red-team guards ([§A.3](#sec-38-3)) | 30 mandatory anti-collision rules and cross-chapter notes | Figure 140 / `sync_ssot_artifacts.py` |
| 11 flagships and 9-stage trace ([§A.4](#sec-38-4)) | `N9` baseline table, 11 flagship layouts, and Case-10 Part 1 | `Lab 6` / [`numerical_traps.py`](../codes/chapters/appendix_a/core/numerical_traps.py) |
| 90 namespaces and 20 identities ([§A.5](#sec-38-5), [§A.6](#sec-38-6)) | Eq. (A-1)–Eq. (A-20) and regex collision-freedom proof | [Vol.7 Workbook Index](../exercises_en/README.md) · `omni_lab.py check appendix_a` |

---

<a id="sec-38-1"></a>

## A.1 Global Notation Standard (N1–N9) and P3 Legacy Alias Consolidation

Notation governance across all nine volumes follows three strict rules. First, we retain standard community notation whenever it causes no cross-volume ambiguity. Second, whenever a formula touches flow time $\tau$, the temperature family $T_*$, bare $\beta$, the six-track matrix $\mathbf{Q}$, asynchronous behavior policy $\pi_{\mathrm{beh}}$, or any same-chapter collision hotspot, we enforce a single canonical single-subscript symbol. Third, we never invent bloated triple subscripts.

<a id="sec-38-1-1"></a>

### A.1.1 Nine Global Notation Rules (N1–N9)

| Rule | Scope | Canonical Book Notation | Anti-Collision Rule |
|---|---|---|---|
| **N1** | Time and indices | $t_{\mathrm{c}}$, $n$, $[k,\ell]$, $t$, $q$, $i$, $u$ | Network layer index is always $l \in \{1,\dots,L_{\mathrm{lyr}}\}$, never $\ell$; never use $t$ for flow time |
| **N2** | Flow time and lag | $\tau \in [0,1]$, $\tau_{\mathrm{rev}}$, $\tau_{\mathrm{mask}}$, $k_{\mathrm{lag}}$, $\Delta t_{\mathrm{tdoa}}$, $\Delta_q$ | Bare $\tau$ denotes forward OT-CFM only; all temperatures use $T_*$; sample lag uses $k_{\mathrm{lag}}$ |
| **N3** | Tensors and vocabs | $\mathbf{h}_t,\mathbf{z}_t,\mathbf{e}_{q,k}$, $\mathbf{W},\mathbf{Q},\mathbf{K},\mathbf{V}$, $\mathbf{M}_{\mathrm{mel}}$, $\mathbf{m}_{\mathrm{bin}}$, $V_{\mathrm{txt}},V_q$ | Six-track matrix $\mathbf{Q}$: $\mathbf{Q}$, $\mathbf{Q}_{\mathrm{int}}$, $\mathbf{Q}_{\mathrm{rot}}$, $\mathbf{Q}_{\mathrm{safe}}$, $\mathbf{Q}_{\mathrm{abs}}$, $\mathbf{Q}_{\mathrm{ctmc}}$ |
| **N4** | Dual streams and brains | User/system $^{(\mathrm{usr})},^{(\mathrm{sys})}$; Thinker/Talker $\mathbf{h}^{\mathrm{think}},\mathbf{h}^{\mathrm{talk}}$ | Avoid subscripts $u,s$ to prevent collisions with RNN-T label $u$ and sample-rate subscript $s$ |
| **N5** | Guidance, temps, and RL | $w_{\mathrm{cfg}}$, $T_{\mathrm{temp}},T_g,T_{\mathrm{mix}},T_{\mathrm{nce}}$, $\pi_\theta,\pi_{\mathrm{ref}},\pi_{\mathrm{old}},\pi_{\mathrm{beh}}$, $\hat{A}_j$, $\beta_*$ | Never write bare temperature $T$, bare guidance $w$, or bare $\beta$; retire verbose $\pi_{\mathrm{behavior}}$ |
| **N6** | Pitch and spatial cues | $f_0$, $W_{\mathrm{FOA}}$, $(\phi,\theta_{\mathrm{el}})$, $\kappa_{\mathrm{raw}},\kappa_{\mathrm{ex}}$, $\mathcal{D}_\phi$, $N_S,N_D,N_I$ | Uppercase $F_1,F_2$ denote formants only; separate $W_{\mathrm{FOA}}$ from $\mathbf{W}$ and $\theta_{\mathrm{el}}/\theta_{\mathrm{sv}}/\theta_{\mathrm{jmp},j}$ from $\theta$ |
| **N7** | Bitrate, VRAM, and RTF | Decimal `bps/kbps`; binary `KiB/MiB/GiB`; $\mathrm{RTF}=T_{\mathrm{comp}}/D_{\mathrm{hop}}$ | Never mix `GiB/GB` (`7.37%` gap); never divide by $D_{\mathrm{win}}$; separate $b_w,b_{\mathrm{kv}}$ from $B_{\mathrm{bit}}$ |
| **N8** | Operators and TeX | $\mathrm{j}$, $^{\top}$, $^{H}$, $\mathbb{E}[\cdot]$, $\odot$, $\operatorname{sg}[\cdot]$ | Zero CJK characters or fullwidth punctuation inside math; use `\lvert` and `\mid` in table math |
| **N9** | Tensor axis order | `(B,C,N_sig)`, `(C,F,L_stft)`, `(B,B_mel,L_stft)`, `(B,T,Q)`, `(B,T,d_model)` | Always use `swapaxes` for `(B,Q,T) ↔ (B,T,Q)`; always use `repeat` for GQA expansion |

<a id="sec-38-1-2"></a>

### A.1.2 P3 Legacy Alias Consolidation and Cross-Chapter Acronym Disambiguation

| Retired Alias / Forbidden Bare Form | Canonical Symbol | Consolidation Rationale |
|---|---|---|
| $H_q,\ H_{\mathrm{kv}}$; $d_h$; $M_{\mathrm{KV}}$ | $n_h,\ n_{\mathrm{kv}}$; $d_k$; $\mathrm{VRAM}_{\mathrm{KV}}$ | Avoid colliding with STFT hop $H$ and Mel matrix $\mathbf{M}_{\mathrm{mel}}$; bind to binary `GiB` |
| $B_{\mathrm{rope}}$; $(p_t,p_h,p_w)$; $\ell$ (depth index) | $\theta_{\mathrm{base}}$; $(t_{\mathrm{clk}},h_{\mathrm{pos}},w_{\mathrm{pos}})$; $l$ | Avoid bit depth $B_{\mathrm{bit}}$; emphasize physical wall clock; reserve $\ell$ for STFT frames |
| $T_{\mathrm{hop}}, T_{\mathrm{win}}$; $\tau_{\mathrm{gumbel}},\tau_{\mathrm{hub}},\tau_{\mathrm{remask}}$ | $D_{\mathrm{hop}}, D_{\mathrm{win}}$; $T_g, T_{\mathrm{hub}}, T_{\mathrm{remask}}$ | Free $T$ for sequence length; unify all temperatures under $T_*$ instead of $\tau_*$ |
| Bare lag $\tau$; $\pi_{\mathrm{behavior}}$; $C_L,C_M,C_R$ | $k_{\mathrm{lag}}, \Delta t_{\mathrm{tdoa}}$; $\pi_{\mathrm{beh}}$; $C_{\mathrm{left}},C_{\mathrm{chunk}},C_{\mathrm{right}}$ | Protect flow time $\tau\in[0,1]$; shorten async policy; retire ambiguous $C_M$ |
| Bare $T$ (temp) / $w$ (CFG) / $W$ (FOA) / $F_0$ | $T_{\mathrm{temp}}$ / $w_{\mathrm{cfg}}$ / $W_{\mathrm{FOA}}$ / $f_0$ | Ban bare temp, guidance, and pressure; keep pitch lowercase to separate from formants $F_1,F_2$ |

Across chapters, the acronym **`ARIA`** in omni-modal backbone chapters refers exclusively to Adaptive Rate Interleaving Architecture, whereas embodied GUI chapters always write **`WAI-ARIA`** for the web accessibility control tree standard.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en&embed=1" data-sim-title="Lab 1 Mel Scale and RVQ/FSQ Quantization Intuition">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">Micro-Simulator: Lab 1 Mel Scale and RVQ/FSQ Quantization Intuition<span class="sim-embed-sub">Compare HTK/Slaney scales, RVQ depth Q, and even-level FSQ pre-shift rounding against rules N1, N3, and N7</span></div>
    <div class="sim-embed-actions"><button type="button" class="sim-activate-btn" aria-expanded="false">Launch Simulator</button><a class="btn-link" href="../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en">Open Fullscreen</a></div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a id="sec-38-2"></a>

## A.2 Master Grouped Ledger of All 137 Canonical Symbols

This section lists all **`137` canonical symbols** from `schema/symbols_ssot.json` (`v3.0.0`) across six thematic groups, maintaining exact 1:1 LaTeX parity with the machine single source of truth. Entries marked with a star (`★`) belong to the 30 mandatory red-team guardrails in §A.3.

<a id="sec-38-2-1"></a>

### A.2.1 Acoustic Physics, Time Indices, and Flow Time (26 Symbols)

| Symbol | Meaning and Typical Anchor | Chapter |
|---|---|---|
| $t_{\mathrm{c}}$ | Continuous physical time (`s/ms`) | 00 |
| $n$ | Discrete waveform sample index ($\{0,\dots,N_{\mathrm{sig}}-1\}$) | 00 |
| $[k, \ell]$ | STFT frequency bin and frame index | 00 |
| $t$ | Discrete audio frame or token step ($\{1,\dots,T\}$) | 17 |
| $T$ | Total audio frame or sequence length | 01 |
| $l,\ L_{\mathrm{lyr}}$ | Network layer index and total depth (7B typically `28/32`) | 12 |
| $\tau$ ★ | OT-CFM forward continuous flow time ($[0,1]$, noise to data) | 35 |
| $\tau_{\mathrm{rev}}$ ★ | Reverse diffusion time ($\tau_{\mathrm{rev}}=1-\tau$) | 35 |
| $\tau_{\mathrm{mask}}$ ★ | Discrete diffusion masking time (`0` clean to `1` fully masked) | 35 |
| $f_s$ | Audio sampling rate (`16/24/48 kHz`) | 02 |
| $f_{\mathrm{Nyq}}$ | Nyquist frequency limit ($f_s/2$) | 02 |
| $f_r$ | Discrete token frame rate (`7.5/12.5/25/50 Hz`) | 17 |
| $f_0$ | Speech fundamental frequency or pitch (lowercase, `85–300 Hz`) | 02 |
| $B_{\mathrm{bit}}$ | Uniform PCM bit depth (commonly `16 bit`) | 02 |
| $\mathrm{SQNR}_{\mathrm{dB}}$ | Signal-to-quantization-noise ratio (`98.09 dB` for 16-bit sine) | 02 |
| $x[n]$ | Time-domain waveform ($[-1,1]$, layout `(B,C,N_sig)`) | 02 |
| $X[k, \ell]$ | Complex STFT spectrogram ($\mathbb{C}$, layout `(C,F,L_stft)`) | 02 |
| $N_{\mathrm{win}},\ N_{\mathrm{fft}}$ | Analysis window length and FFT size (`400/512`) | 02 |
| $H$ | STFT hop size in samples (`160` at `16 kHz`) | 02 |
| $w_{\mathrm{win}}[n]$ | Analysis or synthesis window function (such as Hann) | 02 |
| $B_{\mathrm{mel}}$ | Number of Mel filterbank bands (`80/128`) | 02 |
| $\mathbf{M}_{\mathrm{mel}}$ | Log-Mel spectrogram matrix ($\mathbb{R}^{B_{\mathrm{mel}}\times L_{\mathrm{stft}}}$) | 02 |
| $D_{\mathrm{hop}}$ | Streaming new hop duration (sole RTF denominator) | 22 |
| $D_{\mathrm{win}}$ | Overlapping analysis window duration (for example `320 ms`) | 22 |
| $N_{\mathrm{look}}$ | Streaming encoder lookahead frames (`0` for causal) | 04 |
| $\delta_{\mathrm{ppm}}$ ★ | Relative sample-rate offset clock drift (`ppm`) | 02 |

<a id="sec-38-2-2"></a>

### A.2.2 Neural Codecs, Quantization, and ASR Alignment (17 Symbols)

| Symbol | Meaning and Typical Anchor | Chapter |
|---|---|---|
| $Q$ | Total RVQ codebook stages (Mimi uses `8`) | 17 |
| $a_{t,q}$ | Discrete audio token at frame $t$, codebook $q$ (`(B,T,Q)`) | 17 |
| $R_{\mathrm{aud}}$ | Discrete audio bitrate (decimal `bps/kbps`) | 17 |
| $\mathbf{z}_t,\ \hat{\mathbf{z}}_t$ | Pre-quantization and quantized latent vectors ($\mathbb{R}^{d_z}$) | 17 |
| $\mathbf{e}_{q,k}$ | Codebook embedding $k$ at quantizer layer $q$ | 17 |
| $\mathbf{r}_{t,q}$ | RVQ stage-$q$ residual vector | 17 |
| $L_j,\ V_{\mathrm{FSQ}}$ | FSQ per-axis levels and implicit vocab (`[8,5,5,5]` → `1000`) | 17 |
| $\beta_{\mathrm{cmt}}$ | VQ-VAE commitment loss weight (typically `0.25`) | 17 |
| $V_{\mathrm{txt}},\ V_{\mathrm{aud}},\ V_q$ | Text vocabulary (`150k`) and audio codebook sizes (`1024–4096`) | 17 |
| $\mathcal{D}_\phi$ | Adversarial vocoder discriminator | 17 |
| $\varnothing$ | CTC blank separator symbol | 06 |
| $\alpha_t(s),\ \beta_t(s)$ | CTC forward and exclusive backward probabilities | 06 |
| $u$ | RNN-T output label step ($\{0,\dots,U\}$) | 06 |
| $\mathrm{AL},\ \mathrm{LAAL}$ | Simultaneous translation average and length-adaptive lagging (`1.5–3.0 s`) | 08 |
| $C_{\mathrm{left}},\ C_{\mathrm{chunk}},\ C_{\mathrm{right}}$ ★ | Streaming left-context, chunk width, and right-lookahead frame counts | 04 |
| $\lambda_{\mathrm{ILM}},\ \lambda_{\mathrm{ELM}}$ | Internal LM subtraction and external LM shallow-fusion weights | 06 |
| $\Delta_{\mathrm{lat}}$ | Target streaming-latency conditioning offset (`ms`) | 07 |

![Figure A-1: Symbol anchoring overview for acoustic codec quantization and six streaming speech-output interfaces](../figures_en/svg/svg_v3_v3_01_codec_vq_fsq_6interfaces.svg)

*Figure A-1 anchors the core symbols from Table A.2.2 ($Q$, $a_{t,q}$, $L_j$, $\beta_{\mathrm{cmt}}$, and $\mathcal{D}_\phi$) directly onto the six streaming speech-output interfaces.*

<a id="sec-38-2-3"></a>

### A.2.3 Omni Backbone, Attention, 3D TMRoPE, DeltaNet, and VRAM (15 Symbols)

| Symbol | Meaning and Typical Anchor | Chapter |
|---|---|---|
| $n_h$ ★ | Attention query head count (7B/8B typically `28/32`) | 12 |
| $n_{\mathrm{kv}}$ ★ | Key-value head count (`4` in Qwen 7B) | 12 |
| $d_k$ | Per-head attention channel width (typically `128`) | 12 |
| $d_{\mathrm{model}}$ | Backbone hidden dimension (typically `3584/4096`) | 12 |
| $g_{\mathrm{gqa}}$ | GQA query-to-KV sharing ratio ($n_h/n_{\mathrm{kv}}$) | 12 |
| $\mathbf{Q}$ ★ | Attention query matrix ($\mathbb{R}^{T\times d_k}$) | 12 |
| $\mathbf{K}$ | Attention key matrix ($\mathbb{R}^{T\times d_k}$) | 12 |
| $\mathbf{V}$ | Attention value matrix ($\mathbb{R}^{T\times d_k}$) | 12 |
| $\theta_{\mathrm{base}}$ | RoPE rotary frequency base ($10^4/10^6$) | 12 |
| $(t_{\mathrm{clk}},\ h_{\mathrm{pos}},\ w_{\mathrm{pos}})$ | 3D TMRoPE physical wall-clock and spatial coordinates | 12 |
| $\mathbf{h}^{\mathrm{think}},\ \mathbf{h}^{\mathrm{talk}}$ | Thinker and Talker hidden states | 13 |
| $\mathbf{S}_t$ | Gated DeltaNet fixed-size recurrent state matrix (`FP32`) | 12 |
| $\Delta_q\ (\Delta_a)$ | Codebook delay offset (Moshi uses $\Delta_a=1$) | 19 |
| $\mathrm{cu\_seqlens}$ | Cumulative sequence-length prefix sums (`int32`, length $B+1$) | 23 |
| $\mathrm{VRAM}_{\mathrm{KV}}$ ★ | KV-cache memory footprint (binary `MiB/GiB`) | 22 |

<a id="sec-38-2-4"></a>

### A.2.4 Full-Duplex Interaction, Voice Agent, Streaming Serving, and Quantization (25 Symbols)

| Symbol | Meaning and Typical Anchor | Chapter |
|---|---|---|
| $a_{t,q}^{(\mathrm{usr})},\ a_{t,q}^{(\mathrm{sys})}$ | Full-duplex user and system dual-stream tokens (`12.5 Hz`) | 19 |
| $\mathbf{Q}_{\mathrm{ctmc}}$ | Full-duplex turn-taking CTMC generator ($4\times 4$) | 18 |
| $\Delta_{\mathrm{TRP}}$ | Natural turn-transition gap (around `200 ms`) | 18 |
| $L_{\mathrm{V2V}}$ | End-to-end voice-to-voice wall-clock latency (`< 500 ms`) | 18 |
| $M_{\mathrm{hop}}$ ★ | Serial critical-path hop count (`8` vs. `4`) | 21 |
| $M_{\mathrm{vol}},\ M^*$ ★ | Monthly call volume and break-even threshold (`347k–1,119k min/mo`) | 21 |
| $g_j$ | TaskLedger execution generation epoch | 21 |
| $\rho_{\mathrm{phantom}}$ | Unplayed phantom ratio on barge-in ($\approx 1-\mathrm{RTF}_{\mathrm{tts}}$) | 21 |
| $\mathrm{ERLE}$ | Echo Return Loss Enhancement (`> 15–20 dB`) | 21 |
| $p_{\mathrm{shift}},\ c_t$ | VAP turn-shift probability and 256-state future code | 18 |
| $\mathrm{RTF},\ \mathrm{RTFx}$ | Hop-normalized real-time factor (`< 1.0`) and inverse speed ratio | 22 |
| $\mathrm{TTFA}$ | Time to first audio (`< 250 ms`) | 22 |
| $\mathrm{ITL},\ \mathrm{ICL}_i$ | Inter-token latency and inter-chunk gap (must satisfy `< D_hop`) | 22 |
| $I,\ I^*$ | Arithmetic intensity and Roofline knee (H100 `295 FLOP/B`) | 22 |
| $B_{\mathrm{HBM}}$ | Peak GPU HBM bandwidth (H100 `3.35 TB/s`) | 22 |
| $C_{\max}$ | Real-time concurrency ceiling in active streams | 22 |
| $S_{\mathrm{step}}$ ★ | Tokens processed per stream per decode step (`1` in decode) | 22 |
| $S_{\mathrm{spec}}$ ★ | Net effective speculative-decoding speedup (`> 1`) | 22 |
| $S_{\mathrm{LM}},\ S_{\mathrm{cod}},\ S_{\mathrm{tot}}$ ★ | GPU streaming multiprocessor partition counts (H100 `132`) | 22 |
| $\mathbf{Q}_{\mathrm{int}}$ ★ | Fixed-point quantized integer tensor (`4/8-bit`) | 22 |
| $\mathbf{Q}_{\mathrm{rot}}$ ★ | Orthogonal outlier-smoothing rotation matrix | 22 |
| $b_w,\ b_{\mathrm{kv}}$ | Weight and KV-cache quantization bit widths (`4/8/16 bit`) | 22 |
| $\mathbf{H}_l,\ \operatorname{Tr}(\mathbf{H}_l)$ | Layer-$l$ loss Hessian matrix and its trace | 22 |
| $c_a^2,\ c_s^2$ | Arrival and service squared coefficients of variation | 22 |
| $L_{\mathrm{alg}}$ | Algorithmic latency floor (open-fit hearing aid `≤ 5 ms`) | 22 |

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en&embed=1" data-sim-title="Lab 2 Multi-Stream Delay Pattern and 3D TMRoPE Clock Grid">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">Micro-Simulator: Lab 2 Multi-Stream Delay Pattern and 3D TMRoPE Clock Grid<span class="sim-embed-sub">Visualize multi-stream codebook delays and 40 ms wall-clock drift alongside Eq. (A-8) and Eq. (A-9)</span></div>
    <div class="sim-embed-actions"><button type="button" class="sim-activate-btn" aria-expanded="false">Launch Simulator</button><a class="btn-link" href="../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en">Open Fullscreen</a></div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a id="sec-38-2-5"></a>

### A.2.5 Data Governance, SFT, Audio RL, and Safety Anti-Spoofing (30 Symbols)

| Symbol | Meaning and Typical Anchor | Chapter |
|---|---|---|
| $\rho_{\mathrm{txt}}$ | Pure-text replay share (`15%–50%`) | 23 |
| $\kappa_{\mathrm{dil}}$ | Semantic dilution factor (`36.67×` for Mimi) | 23 |
| $\pi_\theta,\ \pi_{\mathrm{ref}},\ \pi_{\mathrm{old}},\ \pi_{\mathrm{beh}}$ | Current, reference, old-snapshot, and async behavior policies | 25 |
| $\beta_{\mathrm{DPO}}$ | DPO inverse-temperature parameter (`0.1–0.25`) | 24 |
| $\beta_{\mathrm{KL}}$ | Online RL KL penalty weight (`0.01–0.1`) | 25 |
| $\hat{A}_j$ | GRPO group-relative advantage (group mean `0`) | 25 |
| $\sigma_R$ ★ | GRPO group reward standard deviation (`ddof=0`) | 25 |
| $\operatorname{sigmoid}(\cdot)$ ★ | Logistic sigmoid activation function | 24 |
| $s_j(\theta)$ | GSPO sequence-level geometric-mean ratio | 25 |
| $\rho_{\mathrm{ref}},\ \widehat{D}_{\mathrm{KL}}^{(k_3)}$ | Reference likelihood ratio and non-negative $k_3$ KL estimator | 25 |
| $\tau_{\mathrm{sapo}}^+,\ \tau_{\mathrm{sapo}}^-$ | SAPO asymmetric soft-gate temperatures for positive and negative advantages | 25 |
| $\sigma_{\mathrm{inj}}$ ★ | Injected latent noise standard deviation in $\sigma$-VAE | 35 |
| $\mathbf{Q}_{\mathrm{abs}}$ | Absorbing-state discrete diffusion rate generator | 35 |
| $I(A; T),\ \mathcal{L}_{\mathrm{InfoNCE}}$ | Audio-text mutual information and contrastive InfoNCE loss | 23 |
| $\tau_{\mathrm{dns}},\ \tau_{\mathrm{lsh}}$ | DNSMOS (`3.0`) and LSH (`0.80`) curation thresholds | 23 |
| $\pi_{\mathrm{beh}},\ w_{\mathrm{stale}}$ ★ | Async behavior policy and staleness ratio ($\pi_{\mathrm{old}}/\pi_{\mathrm{beh}}$); Chapter 25 async pipelines use the equivalent aliases $\pi_{\mathrm{rollout}} \equiv \pi_{\mathrm{beh}}$ and $\eta_{\mathrm{drift}} \equiv w_{\mathrm{stale}}$ | 25 |
| $\theta_g,\ \lambda_g$ ★ | MGRD blind-audio threshold (`0.65`) and grounding penalty weight | 26 |
| $r_{\mathrm{lora}},\ \alpha_{\mathrm{lora}}$ ★ | LoRA adapter rank and scaling factor | 24 |
| $\epsilon_{\mathrm{low}},\ \epsilon_{\mathrm{high}},\ \varepsilon_{\mathrm{GSPO}}$ ★ | DAPO (`0.20/0.28`) and GSPO (`4e-4`) clip thresholds | 25 |
| $R_{\mathrm{rubric}},\ w_k,\ \lambda_{\mathrm{rub}}$ | AudioRubrics reward, signed rubric weight, and mixing weight | 26 |
| $\Delta_{\mathrm{sync}},\ \tau_{\mathrm{lag}}$ | Audiovisual lead offset and audio lag (`[-125,+45] ms`) | 37 |
| $\mathrm{EER},\ \mathrm{tIoU}$ | Anti-spoofing equal error rate and splice temporal IoU | 28 |
| $\kappa_{\mathrm{raw}},\ \kappa_{\mathrm{ex}}$ | Raw and excess kurtosis (Gaussian `3/0`) | 37 |
| $\mathrm{VSA},\ \mathrm{FCR}$ | Vowel space area and formant centralization ratio (`0.84`) | Ext |
| $\mathrm{BPFO},\ \mathrm{pAUC}_{0.1}$ | Outer-race ball-pass frequency and partial ROC area | Ext |
| $\mathbf{Q}_{\mathrm{safe}},\ \mathbf{P}_\perp$ ★ | Safe-subspace orthonormal basis and orthogonal projector | 16 |
| $\theta_{\mathrm{jmp},j}$ ★ | AudioSAE JumpReLU sparsity threshold for feature $j$ | 16 |
| $\beta_{\mathrm{dcf}}$ ★ | Effective cost ratio for minDCF (ASVspoof 5 uses `1.90`) | 28 |
| $\pi_{\mathrm{tar}},\ \pi_{\mathrm{spf}}$ | Target-speaker prior and spoofing impostor prior | 09 / 28 |
| $\boldsymbol{\delta}_{\mathrm{adv}},\ \epsilon_{\mathrm{adv}}$ | Adversarial waveform perturbation vector and $\ell_\infty$ budget | 27 |

> Note: Clinical and industrial acoustics symbols marked `Ext` live in the standalone online extension page [`docs/extensions/clinical-neuro-scientific-acoustics_EN.md`](../docs/extensions/clinical-neuro-scientific-acoustics_EN.md).

![Figure A-2: Six audio reinforcement learning optimizers, asynchronous off-policy drift, and key symbol anchoring](../figures_en/svg/svg_v3_v4_03_rlvr_6optimizers_offpolicy.svg)

*Figure A-2 maps the online RL symbols from Table A.2.5 ($\pi_{\mathrm{beh}}$, $w_{\mathrm{stale}}$, clipping guardrails, and dual temperatures) onto the six optimizer dataflows.*

<a id="sec-38-2-6"></a>

### A.2.6 Acoustic Generation Guidance, Evaluation Benchmarks, and Spatial Arrays (24 Symbols)

| Symbol | Meaning and Typical Anchor | Chapter |
|---|---|---|
| $\mathbf{u}_\tau,\ \mathbf{v}_\theta(\mathbf{x}_\tau, \tau)$ | OT-CFM target and predicted velocity fields | 35 |
| $w_{\mathrm{cfg}}$ | Classifier-free guidance weight (`2.0–4.5`) | 35 |
| $T_{\mathrm{temp}},\ T_g,\ T_{\mathrm{mix}},\ T_{\mathrm{nce}}$ ★ | Sampling, Gumbel, mixing, and contrastive temperatures | 35 |
| $S_{\mathrm{curv}},\ \rho_{\mathrm{len}}$ | Flow-path curvature functional and path tortuosity (`0/1`) | 35 |
| $\sigma_{\min}$ | OT-CFM minimum endpoint noise scale ($10^{-4}$) | 35 |
| $\mathrm{WER},\ \mathrm{CER},\ \mathrm{MER}$ | Word, character, and code-switching mixed error rates (`%` $\downarrow$) | 31 |
| $\mathrm{cpWER},\ \mathrm{tcpWER}$ | Concatenated and time-constrained multi-speaker WER | 31 |
| $\mathrm{SIM\text{-}o},\ \mathrm{SIM\text{-}r}$ | Original vs. reconstructed reference speaker similarity (lock `SIM-o`) | 34 |
| $\mathrm{TOR},\ \mathrm{BAR}$ | Take-over rate ($\downarrow$) and backchannel acceptance rate ($\uparrow$) | 31 |
| $\mathrm{FAD},\ \mathrm{FAD}_\infty$ | Fréchet Audio Distance and unbiased extrapolation ($\downarrow$) | 34 |
| $\mathrm{SI\text{-}SDR}$ | Scale-invariant signal-to-distortion ratio (`dB` $\uparrow$) | 31 |
| $N_S,\ N_D,\ N_I$ | WER substitution, deletion, and insertion edit counts | 31 |
| $\theta_{\mathrm{sv}}$ ★ | Speaker-verification decision threshold (cosine or LLR) | 09 |
| $\alpha_{\mathrm{proj}}$ ★ | SI-SDR scale-invariant orthogonal projection factor | 31 |
| $\mathrm{DER},\ \mathrm{MS},\ \mathrm{FA},\ \mathrm{SC}$ | Diarization error rate and missed, false-alarm, and confusion splits | 09 |
| $\pi_{\mathrm{perm}}^*$ | Optimal multi-speaker permutation ($\in\mathcal{S}_S$) | 09 |
| $\Delta_{\mathrm{blind}},\ \Delta_{\mathrm{audio}}$ | Counterfactual blind-audio likelihood delta and net acoustic gain | 31 |
| $\Gamma_a,\ \Gamma_r,\ \mathrm{LUFS}$ | ITU-R BS.1770 absolute/relative gates and integrated loudness | 31 |
| $W_{\mathrm{FOA}},\ Y,\ Z,\ X$ | First-order Ambisonics AmbiX four channels | 37 |
| $(\phi,\ \theta_{\mathrm{el}})$ | Sound-source azimuth and elevation angles | 37 |
| $\mathbf{I}_a\ (\vec{I}_a),\ \psi$ | Active sound-intensity vector and sound-field diffuseness | 37 |
| $T_{60}$ | Room reverberation time (`0.3–0.8 s`) | 37 |
| $M_{\mathrm{mic}},\ M_{\mathrm{spk}}$ | Microphone array element count (`4/8`) and speaker count | 37 |
| $\Delta t_{\mathrm{tdoa}},\ k_{\mathrm{lag}}$ ★ | Time difference of arrival and discrete sample lag | 37 |

<a id="sec-38-2-7"></a>

### A.2.7 Tier C Local-Scope Disambiguation List (12 Groups, No Triple Subscripts)

| Chapters | Local Canonical Symbols | Local Scope and Collision Notes |
|---|---|---|
| Ch 02 / 03 | $c_k$; $\xi,\ \alpha_{\mathrm{os}},\ \theta_{\mathrm{on}},\ \theta_{\mathrm{off}}$ | DCT coefficients (replacing legacy $\alpha_c$); a priori SNR, oversubtraction factor, and dual VAD hysteresis thresholds |
| Ch 05 / 06 | $\lambda_{\mathrm{div}},\ \mathcal{Q}_t,\ \alpha_{\mathrm{mask}},\ \mathbf{C}$; $\gamma_t(c),\ \beta_{\mathrm{len}},\ P_{\mathrm{gen}}$ | SSL diversity and codebook terms; CTC posterior, ILME length weight, and TCPGen copy gate |
| Ch 09 | $\theta_{y_i},\ m,\ u_t(s),\ \boldsymbol{\gamma}_{\mathrm{film}},\ \boldsymbol{\beta}_{\mathrm{film}},\ \theta_v,\ \theta_a,\ \alpha_g$ | AAM angle/margin, Sortformer exclusive score, PSE FiLM, AV-TSE gates, and zero gate |
| Ch 12 / 16 | $\alpha_t,\ \beta_t,\ \lambda_j^{\mathrm{sec}},\ \lambda_m$; $\gamma_{\mathrm{sae}},\ r_{\mathrm{safe}}$ | DeltaNet gates, TMRoPE wavelengths, MoE weights; AudioSAE steering scale and safe rank |
| Ch 21 / 25–26 | $\theta_{\mathrm{cov}}$; $C_{\mathrm{is}},\ \lambda_{\mathrm{len}}$ | Word-coverage cutoff on `played_ms`; async IS clip cap and AudioRubrics length penalty |
| Ch 28 / 31 / 35–36 | $C_{\mathrm{llr}},\ \alpha_{\mathrm{mc}}$; $\beta_{\mathrm{clip}}$; $s,\ w_{\mathrm{spk}},\ w_{\mathrm{txt}},\ \lambda_{\mathrm{aux}}$ | ASVspoof calibration and McAdams shift; STOI clip; Sway, Dual-CFG, and SAM weights |

---

<a id="sec-38-3"></a>

## A.3 Master Table of 30 Red-Team Anti-Collision Symbols

`schema/symbols_ssot.json` (`v3.0.0`) locks **`30` high-risk `red_team_required_ids` guardrails**, combining 18 baseline guards with 12 newly added P0 defenses:

| # | Canonical Symbol (SSOT ID) | Confusable Symbols | Instant Disambiguation Rule | Typical Misuse Failure |
|---:|---|---|---|---|
| **1** | $\tau$ (`tau_flow`) | $t$, temp, lag | Bare $\tau\in[0,1]$ means forward OT-CFM only | Reversed flow or mixed lag diverges ODE |
| **2** | $\tau_{\mathrm{rev}}$ (`tau_rev`) | $\tau$, bare $s$ | Subscript `rev` marks $1-\tau$ with flipped velocity | Splicing DDPM/CFM flips velocity into noise |
| **3** | $\tau_{\mathrm{mask}}$ (`tau_mask`) | $\tau$, $\tau_{\mathrm{rev}}$ | Subscript `mask` marks discrete ratio (`0` clean to `1` masked) | Swapped endpoints misalign masking steps |
| **4** | $\sigma_R$ (`sigma_r_std`) | $\operatorname{sigmoid}$, $\sigma_{\mathrm{inj}}$ | Subscript $R$ denotes GRPO group reward std dev | Misreading std dev as an activation function |
| **5** | $\operatorname{sigmoid}(\cdot)$ (`sigmoid_fn`) | $\sigma_R$, $\sigma_{\mathrm{inj}}$ | Upright name (or $\sigma_{\mathrm{sig}}$), never bare $\sigma$ | Colliding with variance breaks gradient math |
| **6** | $\sigma_{\mathrm{inj}}$ (`sigma_inj`) | sigmoid, $\sigma_{\min}$ | Subscript `inj` marks $\sigma$-VAE injected latent noise | Confusing with endpoint noise collapses AR |
| **7** | $M_{\mathrm{hop}}$ (`m_hops`) | $M_{\mathrm{vol}}$, $\mathbf{M}_{\mathrm{mel}}$ | Subscript `hop` marks serial critical-path hops | Mixing with call volume corrupts tail latency |
| **8** | $M_{\mathrm{vol}},\ M^*$ (`m_vol`) | $M_{\mathrm{hop}}$, $M_{\mathrm{mic}}$ | Subscript `vol` marks monthly minutes; $M^*$ break-even | Plugging hop count ruins unit-cost break-even |
| **9** | $S_{\mathrm{step}}$ (`s_step`) | $S_{\mathrm{spec}}$, $S_{\mathrm{LM}}$ | Subscript `step` marks per-stream tokens per step | Confusing with speedup miscomputes intensity |
| **10** | $S_{\mathrm{spec}}$ (`s_spec`) | $S_{\mathrm{step}}$, $s_j(\theta)$ | Uppercase `spec` marks net speculative speedup | Omitting draft overhead inflates throughput |
| **11** | $S_{\mathrm{LM}},\ S_{\mathrm{cod}},\ S_{\mathrm{tot}}$ (`s_sm_part`) | $S_{\mathrm{step}}$, $S_{\mathrm{spec}}$ | Module subscripts mark GPU SM partition counts | Misallocating LM/vocoder SMs causes underrun |
| **12** | $\mathbf{Q}$ (`q_attn`) | $Q$, $\mathbf{Q}_{\mathrm{int}}$ | Bare bold $\mathbf{Q}$ belongs solely to attention queries | Colliding with quant/rotation breaks shapes |
| **13** | $\mathbf{Q}_{\mathrm{int}}$ (`q_int_tensor`) | $\mathbf{Q}$, $\mathbf{Q}_{\mathrm{rot}}$ | Subscript `int` marks fixed-point 4/8-bit integers | Mixing float queries with int tensors overflows |
| **14** | $\mathbf{Q}_{\mathrm{rot}}$ (`q_rot_matrix`) | $\mathbf{Q}$, $\mathbf{Q}_{\mathrm{safe}}$ | Subscript `rot` marks orthogonal outlier rotation | Treating as low-rank breaks exact inversion |
| **15** | $n_h$ (`n_h`) | STFT $H$, old $H_q$ | Lowercase $n$ with $h$ marks attention query heads | Legacy $H_q$ collides with STFT hop $H$ |
| **16** | $n_{\mathrm{kv}}$ (`n_kv`) | $n_h$, old $H_{\mathrm{kv}}$ | Subscript `kv` marks cached GQA key-value heads | Using $n_h$ overestimates KV VRAM by $g_{\mathrm{gqa}}$ |
| **17** | $\mathrm{VRAM}_{\mathrm{KV}}$ (`vram_kv`) | `GB`, old $M_{\mathrm{KV}}$ | Strictly bound to binary `MiB/GiB` accounting | Mixing `GB/GiB` (`7.37%` gap) triggers OOM |
| **18** | $T_{\mathrm{temp}},T_g,T_{\mathrm{mix}},T_{\mathrm{nce}}$ (`t_temp`) | $T$, $T_{60}$, $\tau$ | All temperatures carry subscripts under $T_*$ | Bare $T$ hits length; $\tau$ pollutes flow time |
| **19** | $\pi_{\mathrm{beh}},\ w_{\mathrm{stale}}$ (`pi_beh_stale`) | $\pi_{\mathrm{old}},\ \pi_\theta$ | `beh` marks async rollout engine policy; Chapter 25 async pipelines use equivalent aliases $\pi_{\mathrm{rollout}} \equiv \pi_{\mathrm{beh}}$ and $\eta_{\mathrm{drift}} \equiv w_{\mathrm{stale}}$ | Ignoring staleness ratio crashes async RL |
| **20** | $\mathbf{Q}_{\mathrm{safe}},\ \mathbf{P}_\perp$ (`q_safe_proj`) | $\mathbf{Q}$, $\mathbf{Q}_{\mathrm{rot}}$ | Sixth matrix $\mathbf{Q}$ track: safe orthonormal basis | Bare $\mathbf{Q}$ hits query; bad projector harms speech |
| **21** | $\theta_{\mathrm{sv}}$ (`theta_sv`) | $\theta$, $\theta_{y_i}$ | Subscript `sv` marks speaker-verification threshold | Mixing angle and cutoff ruins false-accept rate |
| **22** | $\theta_{\mathrm{jmp},j}$ (`theta_jmp`) | $\theta$, $\theta_{\mathrm{sv}}$ | Subscript `jmp,j` marks JumpReLU sparse threshold | Mixing threshold and weights destroys sparsity |
| **23** | $\theta_g,\ \lambda_g$ (`theta_g_mgrd`) | $\theta$, $\lambda_k^+$ | Subscript `g` marks MGRD acoustic-grounding gate | Mis-tuned gate lets model guess from text |
| **24** | $r_{\mathrm{lora}},\ \alpha_{\mathrm{lora}}$ (`r_alpha_lora`) | $r_\theta$, spec $\alpha$ | Subscript `lora` marks LoRA rank and scaling | Colliding with implicit reward $r_\theta$ skews step |
| **25** | $\epsilon_{\mathrm{low}},\ \epsilon_{\mathrm{high}},\ \varepsilon_{\mathrm{GSPO}}$ (`eps_dapo_gspo`) | $\epsilon_{\mathrm{adv}}$, $\varepsilon_{\mathrm{floor}}$ | Separate DAPO (`0.20/0.28`) from GSPO (`4e-4`) | Plugging `0.2` into GSPO collapses trust region |
| **26** | $C_{\mathrm{left}},\ C_{\mathrm{chunk}},\ C_{\mathrm{right}}$ (`c_cache_aware`) | $C_{\max}$, channels $C$ | Full subscripts separate left, chunk, and lookahead | Wrong right lookahead breaks causality or lag |
| **27** | $\beta_{\mathrm{dcf}}$ (`beta_dcf`) | $\beta_{\mathrm{KL}},\ \beta_{\mathrm{DPO}}$ | Subscript `dcf` marks anti-spoof effective cost ratio | Bare $\beta$ hits RL weights and skews risk cost |
| **28** | $\Delta t_{\mathrm{tdoa}},\ k_{\mathrm{lag}}$ (`delta_tdoa_klag`) | flow $\tau$, $\Delta_{\mathrm{sync}}$ | Physical time difference $\Delta t_{\mathrm{tdoa}}$; sample lag $k_{\mathrm{lag}}$ | Bare $\tau$ in arrays/pitch pollutes flow axis |
| **29** | $\delta_{\mathrm{ppm}}$ (`delta_ppm_sro`) | GRPO $\delta$, $\boldsymbol{\delta}_{\mathrm{adv}}$ | Scalar `ppm` marks dual-oscillator clock drift | Ignoring drift unlocks AEC on long calls |
| **30** | $\alpha_{\mathrm{proj}}$ (`alpha_proj_sisdr`) | spec $\alpha$, $\alpha_{\mathrm{lora}}$ | Subscript `proj` marks SI-SDR optimal scaling | Dropping projection lets gain gaming inflate score |

Four cross-volume confusable families deserve an extra glance: (1) FOA pressure $W_{\mathrm{FOA}}$, weight matrix $\mathbf{W}$, reference word count $N_{\mathrm{ref}}$, text token $w_i$, and guidance weight $w_{\mathrm{cfg}}$; (2) discriminator $\mathcal{D}_\phi$, deletion count $N_D$, divergence $D_{\mathrm{KL}}$, and hop duration $D_{\mathrm{hop}}$; (3) pitch $f_0$ versus formants $F_1,F_2$; and (4) the interleaving architecture `ARIA` versus the accessibility tree `WAI-ARIA`.

![Figure 140: Cross-repository audio tensor axis bridge, flow-time orientation, and CFG parameterization topology](../figures_en/fig140_concept_tensor_axis_bridge.png)

**Reading Figure 140 in three steps**: Start at the four top boundary transitions—Mel transposition with `center=False`, mandatory `swapaxes` between `(B,Q,T)` and `(B,T,Q)`, opposite forward and reverse flow-time signs, and FuMa-to-AmbiX reordering. Next, inspect the red-boxed silent failures in the middle band. Finally, encode `F=N_fft/2+1`, `cu_seqlens`, and square-matrix $T=Q$ boundary tests directly into CI.

---

<a id="sec-38-4"></a>

## A.4 N9 Cross-Repository Tensor Axis Reference and 11 Flagship Layouts

<a id="sec-38-4-1"></a>

### A.4.1 Nine Core Audio Tensor Layouts Across Frameworks

| Tensor Object | Book Layout | Common Upstream Layout | Safe Conversion | Typical Silent Failure |
|---|---|---|---|---|
| Waveform $x[n]$ | `(B,C,N_sig)` | `torchaudio`/`Mimi` `(B,C,N)`; `soundfile` `(N,C)` | Transpose `wav.T`, then unsqueeze | Treating `(N,2)` as `(C,N)` leaves 2 samples |
| STFT $X[k,\ell]$ | `(C,F,L_stft)` | `torch.stft`/`librosa` `(...,F,L)` | Assert `F=N_fft//2+1` | `center=True` leaks half a future window |
| Mel $\mathbf{M}_{\mathrm{mel}}$ | `(B,B_mel,L_stft)` | Whisper `(B,80/128,L)`; ESPnet `(B,L,80)` | `swapaxes(mel,1,2)` | Mixing HTK and Slaney shifts low frequencies |
| Tokens $a_{t,q}$ | `(B,T,Q)` | EnCodec/Mimi `(B,Q,T)`; Moshi `(B,T,Q)` | Always use `swapaxes(1,2)` | `reshape` scrambles codebooks when $T=Q$ |
| Hidden $\mathbf{h}_t$ | `(B,T,d_model)` | HF `(B,T,D)`; FlashAttn `varlen` + `cu_seqlens` | Unpack via `cu_seqlens` | Omitting `cu_seqlens` leaks cross-sample context |
| GQA KV | `(L,2,B,n_kv,T,d_k)` | vLLM paged; HF `(B,n_kv,T,d_k)` | Expand with `np.repeat` | Using `np.tile` mispairs half of the heads |
| FOA Ambisonics | `(4,N_sig)` | AmbiX $[W_{\mathrm{FOA}},Y,Z,X]$; FuMa $[W_{\mathrm{FOA}}/\sqrt{2},X,Y,Z]$ | Reorder `[0,2,3,1]`; scale $W$ by $\sqrt{2}$ | Rotates azimuth `90°` and flips elevation |
| TMRoPE / Video | `(3,B,T)`; `(B,T,C,H,W)` | Qwen `(3,B,T)`; video `(B,C,T,H,W)` | `moveaxis(vid,1,2)` | Swaps color and temporal dimensions |
| Duplex streams | `(B,2,T,Q)` | Moshi concat `(B,T,Q_usr+Q_sys)` | `swapaxes`, then slice | Feeds user stream as system output, causing echo |

<a id="sec-38-4-2"></a>

### A.4.2 Tensor Axis Quick Reference for 11 Core Flagship Models

| Flagship Model | Front-End Input Layout | Backbone / Cache Layout | Output Tensor Layout | Safe Conversion | Typical Silent Failure |
|---|---|---|---|---|---|
| **Qwen3 / 3.5-Omni** | `128-Mel` `(B,1,128,L)` via `AuT` to `12.5/6.25 Hz` | Thinker `(B,T,d)` + `cu_seqlens`; TMRoPE `(3,B,T)` | Talker `(B,T_a,Q)` to `Code2Wav` | `permute(0,3,1,2)` before Conv2D; reset per sample | Missing `permute` scrambles time-freq; unreset turns collide |
| **Moshi / Mimi** | `24 kHz` via Mimi to `(B,Q,T)` (`12.5 Hz`, `Q=8/32`) | Temporal `(B,T,4096)` (17-way sum); Depth scans `q` | Downlink `(B,T,Q_sys)` back to `(B,Q_sys,T)` | Always `swapaxes(1,2)`, never `reshape`; $\Delta_a=1$ | `reshape` silently shreds codebooks at $T=Q=8$ |
| **MiniCPM-o 4.5** | `80-Mel` via Whisper pooled to `10 Hz` `(B,T_10,D)` | `1 Hz` TDM `<unit>` interleaved `(B,T_seq,d)` | Drives `25 Hz` speech tokens `(B,T_tts,Q)` | Pool within `1 s` slices and assemble `<unit>` | Pooling across `1 s` breaks causality and turn timing |
| **Step-Audio 2** | `128-Mel` into frozen `25 Hz` encoder `(B,T_25,1280)` | `2×` conv to `12.5 Hz` `(B,T_12.5,3584)` extended LM | Discrete stream `(B,T_out)` to Flow-Matching wave | Preserve continuous input; check `vocab=158,720` | Feeding discrete tokens to continuous adapter overflows vocab |
| **Kimi-Audio** | Dual path: Whisper continuous + `12.5 Hz` (`16,384`) discrete | Aligned sum `(B,T_12.5,3584)` (`vocab=168,448`) | Dual heads emit text and semantic stream `(B,T_out)` | Assert equal dual-path length; enable remote code | Truncating a 1-frame mismatch misaligns audio and text |
| **MiMo-Audio** | `24 kHz` encoded to `25 Hz × 8-RVQ` `(B,T_25,8)` | 6L Patch Enc folds `32:1` to `6.25 Hz` `(B,T_6.25,4096)` | 16L Patch Dec expands back to `(B,T_25,8)` | Right-pad to multiple of 4 frames; keep `(T_patch,4,8)` | Swapping 8 codes with 4 frames; exceeding `8,192` overflows |
| **Audio Flamingo 3** | `128-Mel` into `AF-Whisper` (`50 Hz`, `d=1280`) | `stride=2` to `25 Hz` + MLP `(B,T_25,3584)` prefix | Understanding `(B,L_txt,V_txt)`, optional `think/` LoRA | Pass `audio_attention_mask` for multi-window concat | Omitting mask attends into padded silence |
| **Meta SAM Audio** | `48 kHz` DAC-VAE `25 Hz` `(B,128,T_25)` | Transpose and concat `464d` `[z_tgt,z_res,z_mix,c_vis,c_span]` | Dual velocity `(B,T_25,256)` splits to two `(B,T_25,128)` | Resample vision `30→25 Hz`; use `split([128,128])` | `reshape(B,T,2,128)` interleaves and ruins both tracks |
| **F5-TTS / CosyVoice 3** | Mel+chars `(B,T_mel,D)` / `25 Hz` semantic stream | OT-CFM DiT time-first `(B,T_mel,B_mel)` | `Conv1d` vocoder requires channel-first `(B,B_mel,T_mel)` | `swapaxes(1,2)` before vocoder + complementary OLA | Missing transpose when $T_{\mathrm{mel}}=B_{\mathrm{mel}}$ causes screech |
| **VibeVoice** | `24 kHz` via `7.5 Hz` dual continuous tokenizer `(B,T_7.5,d_lat)` | Fully continuous backbone `(B,T_7.5,d_model)` (no `Q`) | Next-Token Diffusion emits `(B,1,d_lat)` per frame | Align dual-stream norms; lock forward $\tau\in[0,1]$ | Treating as discrete lookup or mismatched stats blurs timbre |
| **ReDimNet2** | Log-Mel `(B,1,F_mel,L_stft)` | Alternates 2D `(B,C_2d,F',L')` and 1D `(B,C_2d·F',L')` | L2-normalized speaker embedding `(B,192)` | Keep `L'` on last axis; align `L'` across scales | Swapping `L'` and `F'` destroys formant topology |

> **Four ASR and Diarization Edge Cases**: `Zipformer` keeps time first as `(T,B,D)` and needs `swapaxes(0,1)` at interfaces. `Granite-Speech-5.0-TurboCTC` takes `80-Mel (B,L,80)` and must transpose to `(T_sub,B,V)` before `CTCLoss`. `DiariZen` outputs 7-class `Powerset` `(B,T_50,7)`, where speaker embeddings should use pure single-speaker frames `c* ∈ {1,2,3}` only. `Streaming Sortformer` AOSC must concatenate `[spkcache, fifo, chunk]` strictly along `dim=1`.

**Five transposition safety rules**: Use `swapaxes` rather than `reshape` for codec axes; use `repeat` rather than `tile` for GQA heads; use `split` rather than interleaved reshaping for dual tracks; always pass `cu_seqlens` and reset `TMRoPE` during variable-length packing; and include square-matrix unit tests at $T=Q$, $B=T$, and $T_{\mathrm{mel}}=B_{\mathrm{mel}}$.

```python
import numpy as np

codes_bqt = np.array([[["s0", "s1"], ["a0", "a1"]]])          # Mimi (B=1, Q=2, T=2)
good_btq = np.swapaxes(codes_bqt, 1, 2)                       # Correct: frame0=['s0','a0']
z_btd = np.swapaxes(np.arange(12).reshape(2, 2, 3), 0, 1)     # Zipformer (T,B,D)->(B,T,D)
v_dual = np.concatenate([np.ones((1, 25, 128)), -np.ones((1, 25, 128))], axis=-1)
v_tgt, v_res = np.split(v_dual, [128], axis=-1)               # SAM Audio 256-dim dual-track split
assert good_btq[0, 0, 1] == "a0" and z_btd.shape == (2, 2, 3) and np.all(v_tgt == 1.0)
```

<a id="sec-38-4-3"></a>

### A.4.3 Case-10 Part 1: Nine-Stage End-to-End Tensor Shape Trace on 2.00 s of Real Audio

Taking the first **`2.00 s` (`32,000` samples, $B=1$)** from the bundled real recording [`hero_zh_cafe_clean_3200ms.wav`](../assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav) (`16 kHz`, `16-bit PCM`), Table A.4.3 traces all nine shape checkpoints across the full pipeline:

| Stage | Pipeline Step | Tensor Shape | Sample / Frame Rate | Step Granularity | Contract and Home Chapter |
|---:|---|---|---|---|---|
| **1** | 16 kHz raw PCM | `(1, 32000)` | `16,000 Hz` | `0.0625 ms` | Unsqueeze channel to `(1,1,32000)`, Ch 02 |
| **2** | Causal STFT and Mel | `(1, 80, 200)` | `100 Hz` | `10 ms` | Window `400`, hop `160`, left-pad $N_{\mathrm{win}}-H=240$ causal ring buffer with `center=False` for `200` frames (`198` unpadded), Ch 02 |
| **3** | Whisper / SSL encoder | `(1, 100, 1280)` | `50 Hz` | `20 ms` | $2\times$ downsampling to time-first layout, Ch 04/05 |
| **4** | AuT / adapter compression | `(1, 25, 1280)` | `12.5 Hz` | `80 ms` | $4\times$ temporal compression aligned to clock, Ch 04/12 |
| **5** | Mimi Split-RVQ | `(1, 8, 25)` | `12.5 Hz` | `80 ms` | Resampled to `24 kHz`, upstream `(B,Q,T)`, Ch 17 |
| **6** | **Red-flag `N9` transpose** | `(1, 8, 25) → (1, 25, 8)` | `12.5 Hz` | `80 ms` | Mandatory `swapaxes(1,2)` avoids $T=Q=8$ scramble, §A.4.2 |
| **7** | Moshi multi-stream LM | `(1, 25, 8)` | `12.5 Hz` | `80 ms` | Acoustic $\Delta_a=1$ step delay alignment, Ch 19 |
| **8** | 17-way hidden fusion | `(1, 25, 4096)` | `12.5 Hz` | `80 ms` | Sums 1 text + 8 system + 8 user streams, Ch 19 |
| **9** | Mimi decode at 24 kHz | `(1, 48000)` | `24,000 Hz` | `0.0417 ms` | `25×1920` reconstructs `2.00 s` via ring buffer + OLA, Ch 17 |

For live multi-alarm production incident triage continuing this trace, see Vol.7 [Appendix B](39_appendix-triage-and-review.md).

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en&embed=1" data-sim-title="Lab 6 Binary GiB VRAM Concurrency and Heterogeneous Quantization">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">Micro-Simulator: Lab 6 Binary GiB VRAM Concurrency and Three-Subsystem Heterogeneous Quantization<span class="sim-embed-sub">Verify H100 concurrency ceilings and quantization distortion alongside Eq. (A-17) and Eq. (A-18)</span></div>
    <div class="sim-embed-actions"><button type="button" class="sim-activate-btn" aria-expanded="false">Launch Simulator</button><a class="btn-link" href="../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en">Open Fullscreen</a></div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a id="sec-38-5"></a>

## A.5 Ninety Mutually Exclusive Equation Namespaces and Core Identity Cards

<a id="sec-38-5-1"></a>

### A.5.1 Master Registry of 90 Mutually Exclusive Equation Namespaces Across Nine Volumes

| Volume | Covered Files | File Count | Canonical Tag Prefix | HTML Anchor | Isolation Boundary |
|---|---|---:|---|---|---|
| **Vol.0 Foundations** | `00_overview`, `00a`, `00b`, `00c` | `4` | `0-k`, `0a-k`–`0c-k` | `eq-0-k`, `eq-0a-k`–`eq-0c-k` | Suffixes restricted to `a/b/c`; each file runs `1..N` independently |
| **Vol.1–Vol.6** | `01_*.md` – `37_*.md` | `37` | `1-k` – `37-k` (no leading zero) | `eq-1-k` – `eq-37-k` | Positive integers `1..37`; forbids `38/39/40` |
| **Vol.7 Appendices** | Appendices A (`38`), B (`39`), C (`40`) | `3` | `A-k`, `B-k`, `C-k` | `eq-A-k`, `eq-B-k`, `eq-C-k` | Single capitals `{A,B,C}` disjoint from digits and `S/H` |
| **Vol.7 Solutions** | `ex01_*.md` – `ex38_*.md` | `38` | `S1-k` – `S38-k` (no leading zero) | `eq-S1-k` – `eq-S38-k` | `S` is for derived solution equations; cite prose as `Eq. (c-k)` |
| **Vol.8 Handbooks** | `HB-00` – `HB-07` | `8` | `H0-k` – `H7-k` (no leading zero) | `eq-H0-k` – `eq-H7-k` | `H` prevents handbook equations from colliding with Ch 01–07 |
| **Total** | **All equation-bearing source files** | **`90`** | **90 disjoint prefix sets** | **`eq-<prefix>-<k>`** | Pairwise empty intersections; 1:1 ZH/EN order parity |

Four cross-volume anti-collision rules govern every equation tag. Each source file may use only its single canonical prefix. Equation indices $k\ge 1$ never start at `0`, and CI rejects leading zeros or out-of-range chapter numbers. Lowercase sub-tags must follow their parent base index immediately, and Chinese and English editions mirror every tag in exact 1:1 order.

```python
V3_EQ_PREFIX_PAT = r"(?:0[a-c]?|[1-9]|[12]\d|3[0-7]|[ABC]|S(?:[1-9]|[12]\d|3[0-8])|H[0-7])"
EQ_TAG_RE = rf"\\tag\{{({V3_EQ_PREFIX_PAT}-[1-9]\d*[a-z]?)\}}"
EQ_ANCHOR_ID_RE = rf"^eq-({V3_EQ_PREFIX_PAT})-([1-9]\d*)([a-z]?)$"
```

<a id="sec-38-5-2"></a>

### A.5.2 Core Mathematical Identity Quick-Reference Cards (Eq. A-1 to Eq. A-20)

#### Card 1: Front-End Signals, STFT/Parseval, Mel Scales, and Neural Quantization (Eq. A-1 to Eq. A-6)

**(1) Nyquist aliasing, PCM quantization SNR, discrete bitrate, and binary/decimal unit ratios**:

$$
\begin{aligned}
f_{\mathrm{alias}}(f, f_s) &= \left\lvert f - \operatorname{round}\!\left(\frac{f}{f_s}\right) f_s \right\rvert, \qquad
\mathrm{SQNR}_{\mathrm{dB}} \approx 6.0206\,B_{\mathrm{bit}} + 1.7609\ \mathrm{dB}, \\
R_{\mathrm{aud}} &= f_r \sum_{q=1}^{Q} \log_2 V_q, \qquad
\frac{1\ \mathrm{GiB}}{1\ \mathrm{GB}} = \frac{2^{30}}{10^9} \approx 1.073742, \qquad
\frac{1\ \mathrm{KiB/s}}{1\ \mathrm{kbps}} = 8.192.
\end{aligned} \tag{A-1}
$$

Here, $f$ and $f_s$ denote signal frequency and sampling rate, $B_{\mathrm{bit}}$ denotes PCM bit depth, $f_r$, $Q$, and $V_q$ denote token frame rate, codebook depth, and per-layer vocabulary size, and `GiB`/`GB` contrast binary and decimal capacity units.

**(2) Exact HTK and Slaney Mel-scale conversions**:

$$
\begin{aligned}
m_{\mathrm{HTK}}(f) &= 2595 \log_{10}\!\left(1 + \frac{f}{700}\right), \\
m_{\mathrm{Slaney}}(f) &= \begin{cases}
\dfrac{3 f}{200}, & f < 1000\ \mathrm{Hz}, \\[6pt]
15 + \dfrac{27}{\ln 6.4}\ln\!\left(\dfrac{f}{1000}\right), & f \ge 1000\ \mathrm{Hz}.
\end{cases}
\end{aligned} \tag{A-2}
$$

Here, $f$ denotes physical frequency in $\mathrm{Hz}$, and $m_{\mathrm{HTK}}$ and $m_{\mathrm{Slaney}}$ denote the two Mel-scale definitions, with both Slaney branches meeting continuously at `15.0` at $1000\ \mathrm{Hz}$.

**(3) Complex STFT spectrogram, log-Mel matrix, and Parseval energy conservation**:

$$
\begin{aligned}
X[k,\ell] &= \sum_{n=0}^{N_{\mathrm{win}}-1} x[\ell H + n]\, w_{\mathrm{win}}[n]\, e^{-\mathrm{j} 2\pi k n / N_{\mathrm{fft}}}, \qquad
\mathbf{M}_{\mathrm{mel}} = \ln\!\left(\max\!\left(\mathbf{W}_{\mathrm{mel}} \lvert \mathbf{X}\rvert^2,\; \varepsilon_{\mathrm{floor}}\right)\right), \\
\sum_{n=0}^{N_{\mathrm{win}}-1} \bigl\lvert x[\ell H + n]\, w_{\mathrm{win}}[n] \bigr\rvert^2 &= \frac{1}{N_{\mathrm{fft}}} \sum_{k=0}^{N_{\mathrm{fft}}-1} \bigl\lvert X[k,\ell] \bigr\rvert^2.
\end{aligned} \tag{A-3}
$$

Here, $x[\cdot]$ denotes the waveform, $w_{\mathrm{win}}[n]$ denotes the analysis window, $N_{\mathrm{win}}$, $H$, and $N_{\mathrm{fft}}$ denote window length, hop size, and FFT size, $\mathbf{W}_{\mathrm{mel}}$ denotes the Mel filterbank matrix, and $\varepsilon_{\mathrm{floor}}$ denotes the numerical log floor.

**(4) Multilayer 1D causal convolution receptive field and strict causal left padding** ($S_0=1, R_0=1$):

$$
S_l = \prod_{j=1}^{l} s_j, \qquad R_l = R_{l-1} + (k_l - 1)\, d_l\, S_{l-1}, \qquad P_{\mathrm{left}}^{(l)} = (k_l - 1)\, d_l, \qquad P_{\mathrm{right}}^{(l)} = 0 \tag{A-4}
$$

Here, $k_l$, $s_l$, and $d_l$ denote the kernel width, stride, and dilation of layer $l$, $S_l$ and $R_l$ denote cumulative stride and receptive field, and $P_{\mathrm{left}}^{(l)}$ and $P_{\mathrm{right}}^{(l)}$ denote causal left and right padding.

**(5) VQ-VAE straight-through estimator and monotone non-increasing RVQ residual energy**:

$$
\begin{aligned}
\mathbf{r}_{t,0} &= \mathbf{z}_t, \qquad a_{t,q} = \arg\min_{k} \|\mathbf{r}_{t,q-1} - \mathbf{e}_{q,k}\|_2^2, \qquad \mathbf{r}_{t,q} = \mathbf{r}_{t,q-1} - \mathbf{e}_{q,a_{t,q}}, \\
\hat{\mathbf{z}}_t &= \mathbf{z}_t + \operatorname{sg}\!\left[\sum_{q=1}^{Q}\mathbf{e}_{q,a_{t,q}} - \mathbf{z}_t\right], \qquad \mathbb{E}\!\left[\|\mathbf{r}_{t,q}\|_2^2\right] \le \mathbb{E}\!\left[\|\mathbf{r}_{t,q-1}\|_2^2\right].
\end{aligned} \tag{A-5}
$$

Here, $\mathbf{z}_t$ and $\hat{\mathbf{z}}_t$ denote pre- and post-quantization features, $\mathbf{e}_{q,k}$ denotes a codebook entry, $\mathbf{r}_{t,q}$ denotes the stage-$q$ residual, $a_{t,q}$ denotes the selected index, and $\operatorname{sg}[\cdot]$ denotes the stop-gradient operator.

**(6) Even-level FSQ pre-shifted rounding and Mentzer centering formula**:

$$
\begin{aligned}
d_j^{\mathrm{pre}} &= \operatorname{clip}\!\left(\operatorname{round}\!\bigl(h_j\tanh(z) + h_j\bigr),\; 0,\; L_j - 1\right), \\
\hat{z}_j^{\mathrm{Mentzer}} &= \operatorname{round}\!\bigl(\tilde{h}_j\tanh(z + \psi_j) - \delta_j\bigr),\qquad \tilde{h}_j = \frac{(L_j - 1)(1 - \varepsilon)}{2}.
\end{aligned} \tag{A-6}
$$

Here, $z$ denotes the scalar input, $L_j$ denotes level count, $h_j=(L_j-1)/2$ denotes half-width, and $\tilde{h}_j$ denotes the anti-saturation shrunk half-width with $\varepsilon \ll 1$. Even $L_j$ sets $\delta_j = 0.5$ and $\psi_j = \operatorname{atanh}(\delta_j/\tilde{h}_j)$, whereas odd $L_j$ sets $\delta_j = 0$ and $\psi_j = 0$ to prevent top-level dead codes.

#### Card 2: Numerically Stable Softmax/LSE, Complex RoPE Rotation, Multi-Stream Delays, and Matrix Calculus (Eq. A-7 to Eq. A-10)

**(7) Numerically stable Softmax, LogSumExp shift invariance, and Jacobian gradient**:

$$
\begin{aligned}
\operatorname{LSE}(\mathbf{z}) &= z_{\max} + \ln\sum_{k=1}^{V} e^{z_k - z_{\max}}, \qquad p_k = \frac{e^{(z_k - z_{\max})/T_{\mathrm{temp}}}}{\sum_{v=1}^{V} e^{(z_v - z_{\max})/T_{\mathrm{temp}}}}, \\
\frac{\partial \operatorname{LSE}(\mathbf{z})}{\partial z_k} &= \operatorname{softmax}(\mathbf{z})_k, \qquad \frac{\partial p_i}{\partial z_j} = \frac{1}{T_{\mathrm{temp}}}\,p_i(\delta_{ij} - p_j).
\end{aligned} \tag{A-7}
$$

Here, $\mathbf{z}\in\mathbb{R}^V$ denotes logits, $z_{\max}=\max_k z_k$ prevents exponential overflow, $T_{\mathrm{temp}}>0$ denotes sampling temperature, $p_k$ denotes output probability, and $\delta_{ij}$ denotes the Kronecker delta.

**(8) Complex RoPE rotation, relative-displacement invariance, and KV-cache byte budget**:

$$
\begin{aligned}
\tilde{q}_{m,j} &= q_{m,j}\,e^{\mathrm{j} m \theta_j}, \qquad \operatorname{Re}\!\left(\tilde{q}_{m,j}\,\tilde{k}_{n,j}^*\right) = \mathbf{q}_{m,j}^\top \mathbf{R}\!\bigl(\theta_j(n - m)\bigr)\,\mathbf{k}_{n,j}, \\
\theta_j &= \theta_{\mathrm{base}}^{-2(j-1)/d_k}, \qquad \mathrm{VRAM}_{\mathrm{KV}} = 2 \cdot L_{\mathrm{lyr}} \cdot B \cdot n_{\mathrm{kv}} \cdot T \cdot d_k \cdot \frac{b_{\mathrm{kv}}}{8}\ \mathrm{bytes}.
\end{aligned} \tag{A-8}
$$

Here, $q_{m,j}, k_{n,j}\in\mathbb{C}$ denote complex channel pairs, $\mathbf{R}(\cdot)$ denotes the 2D rotation matrix, $m$ and $n$ denote positions, $\theta_{\mathrm{base}}$ denotes the frequency base, and $L_{\mathrm{lyr}},B,n_{\mathrm{kv}},T,d_k,b_{\mathrm{kv}}$ denote layer count, batch size, KV heads, sequence length, head width, and bit width.

**(9) Joint probability factorization for multi-stream codebook delay patterns** (total steps $T + \Delta_{\max}$):

$$
P(\mathbf{a}_{1:T,1:Q}) = \prod_{s=1}^{T + \Delta_{\max}} \prod_{q=1}^{Q} P\!\left(a_{s-\Delta_q,\, q} \,\Big|\, \{a_{s'-\Delta_{q'},\, q'} : s' < s\}\right) \tag{A-9}
$$

Here, $s$ denotes the scheduling step index, $T$ and $Q$ denote frame length and codebook count, $\Delta_q\in\mathbb{Z}_{\ge 0}$ denotes the delay offset of codebook $q$ (Moshi sets $\Delta_a=1$), and $\Delta_{\max}=\max_q\Delta_q$.

**(10) Core matrix calculus identities and safe-subspace orthogonal projection**:

$$
\begin{aligned}
\frac{\partial \operatorname{Tr}(\mathbf{A}\mathbf{X})}{\partial \mathbf{X}} &= \mathbf{A}^\top, \qquad \frac{\partial (\mathbf{x}^\top \mathbf{A} \mathbf{x})}{\partial \mathbf{x}} = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}, \qquad \frac{\partial \ln\lvert \det \mathbf{X}\rvert}{\partial \mathbf{X}} = (\mathbf{X}^{-1})^\top, \\
\mathbf{P}_\perp &= \mathbf{I}_d - \mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top, \qquad \mathbf{P}_\perp^\top = \mathbf{P}_\perp = \mathbf{P}_\perp^2, \qquad \mathbf{P}_\perp \mathbf{Q}_{\mathrm{safe}} = \mathbf{0}.
\end{aligned} \tag{A-10}
$$

Here, $\mathbf{A}$ and $\mathbf{X}$ denote square or invertible matrices, $\mathbf{x}$ denotes a column vector, $\mathbf{Q}_{\mathrm{safe}}$ denotes the SARSteer benign orthonormal basis, and $\mathbf{P}_\perp$ denotes the symmetric idempotent orthogonal projector.

#### Card 3: CTC Alignment, Flow-Matching Continuity Equation, and Audio RL (Eq. A-11 to Eq. A-15)

**(11) CTC path-collapse probability and exact gradient via exclusive forward-backward recursion**:

$$
P(\mathbf{y}\mid \mathbf{X}) = \sum_{\boldsymbol{\pi}\in \mathcal{B}^{-1}(\mathbf{y})} \prod_{t=1}^{T} p_{t,\pi_t}, \qquad \frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{t,k}} = p_{t,k} - \frac{1}{P(\mathbf{y}\mid \mathbf{X})}\sum_{s:\, y'_s = k} \alpha_t(s)\,\beta_t(s) \tag{A-11}
$$

Here, $\mathcal{B}(\boldsymbol{\pi})$ denotes the collapse mapping, $p_{t,k}$ and $z_{t,k}$ denote token probabilities and logits, $\alpha_t(s)$ and $\beta_t(s)$ denote forward and exclusive backward variables, and $\mathbf{y}'$ denotes the blank-interleaved label sequence.

**(12) Continuity equation and OT-CFM forward/reverse flow-time velocity conversion**:

$$
\begin{aligned}
\frac{\partial p_\tau(\mathbf{x})}{\partial \tau} + \nabla_{\mathbf{x}} \cdot \bigl(p_\tau(\mathbf{x})\,\mathbf{v}_\tau(\mathbf{x})\bigr) &= 0, \\
\mathbf{x}_\tau = (1 - \tau)\mathbf{x}_0 + \tau \mathbf{x}_1, \qquad \frac{\mathrm{d}\mathbf{x}_\tau}{\mathrm{d}\tau} &= \mathbf{v}_{\mathrm{OT}}(\mathbf{x}_\tau, \tau) = -\,\mathbf{v}_{\mathrm{rev}}(\mathbf{x}_{1-\tau_{\mathrm{rev}}}, \tau_{\mathrm{rev}}) = \mathbf{x}_1 - \mathbf{x}_0.
\end{aligned} \tag{A-12}
$$

Here, $p_\tau(\mathbf{x})$ denotes probability density at $\tau\in[0,1]$, $\mathbf{x}_0$ and $\mathbf{x}_1$ denote prior noise and target data, $\tau_{\mathrm{rev}}=1-\tau$ denotes reverse time, and $\mathbf{v}_{\mathrm{OT}}$ and $\mathbf{v}_{\mathrm{rev}}$ carry opposite signs.

**(13) OT-CFM straight-line velocity regression and equivalent CFG / Dual-CFG parameterizations**:

$$
\begin{aligned}
\mathcal{L}_{\mathrm{CFM}}(\theta) &= \mathbb{E}_{\tau,\mathbf{x}_0,\mathbf{x}_1}\!\left[\big\|\mathbf{v}_\theta(\mathbf{x}_\tau,\tau,\mathbf{c}) - (\mathbf{x}_1 - \mathbf{x}_0)\big\|_2^2\right], \\
\tilde{\mathbf{v}}_{\mathrm{A}}(w_{\mathrm{cfg}}) &= \mathbf{v}_u + w_{\mathrm{cfg}}(\mathbf{v}_c - \mathbf{v}_u) = \mathbf{v}_c + \alpha_{\mathrm{cfg}}(\mathbf{v}_c - \mathbf{v}_u), \\
\tilde{\mathbf{v}}_{\mathrm{dual}} &= \mathbf{v}(\varnothing,\varnothing) + w_{\mathrm{txt}}\bigl(\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\varnothing) - \mathbf{v}(\varnothing,\varnothing)\bigr) + w_{\mathrm{spk}}\bigl(\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\mathbf{c}_{\mathrm{spk}}) - \mathbf{v}(\mathbf{c}_{\mathrm{txt}},\varnothing)\bigr).
\end{aligned} \tag{A-13}
$$

Here, $\mathbf{v}_\theta$ denotes the predicted velocity field, $\mathbf{x}_0$ and $\mathbf{x}_1$ denote noise and data, $\mathbf{c}$ denotes generic conditioning, $\mathbf{v}_u$ and $\mathbf{v}_c$ denote unconditional and conditional velocities, and $w_{\mathrm{cfg}}\ge 1$ equals $\alpha_{\mathrm{cfg}}+1$. For Dual-CFG, $\mathbf{c}_{\mathrm{txt}}$ and $\mathbf{c}_{\mathrm{spk}}$ denote text and speaker conditions, $\mathbf{v}(\varnothing,\varnothing)$, $\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\varnothing)$, and $\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\mathbf{c}_{\mathrm{spk}})$ denote unconditional, text-only, and joint velocities, and $w_{\mathrm{txt}},w_{\mathrm{spk}}$ denote their guidance weights.

**(14) Schulman non-negative unbiased $k_3$ KL-divergence estimator identity**:

$$
\rho_{\mathrm{ref}}(y\mid x) = \frac{\pi_{\mathrm{ref}}(y\mid x)}{\pi_\theta(y\mid x)}, \qquad \widehat{D}_{\mathrm{KL}}^{(k_3)}(\pi_\theta \Vert \pi_{\mathrm{ref}}) = \rho_{\mathrm{ref}} - \ln \rho_{\mathrm{ref}} - 1 \ge 0, \qquad \mathbb{E}_{y\sim \pi_\theta}\!\left[\widehat{D}_{\mathrm{KL}}^{(k_3)}\right] = D_{\mathrm{KL}}(\pi_\theta \Vert \pi_{\mathrm{ref}}) \tag{A-14}
$$

Here, $\pi_\theta$ and $\pi_{\mathrm{ref}}$ denote the current and reference policies and $\rho_{\mathrm{ref}}$ denotes their likelihood ratio; applying $e^u \ge 1 + u$ proves sample-wise non-negativity and exact unbiasedness.

**(15) Core DPO, GRPO, GSPO, and DiffRO policy objectives**:

$$
\begin{aligned}
\mathcal{L}_{\mathrm{DPO}}(\theta) &= -\mathbb{E}\!\left[\ln \operatorname{sigmoid}\!\left(\beta_{\mathrm{DPO}}\ln\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)} - \beta_{\mathrm{DPO}}\ln\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right)\right], \\
\hat{A}_j &= \frac{r_j - \mu_R}{\sigma_R + \delta}, \qquad s_j(\theta) = \left(\frac{\pi_\theta(y_j\mid x)}{\pi_{\mathrm{old}}(y_j\mid x)}\right)^{1/\lvert y_j\rvert}, \qquad w_{\mathrm{stale}} = \frac{\pi_{\mathrm{old}}(y_j\mid x)}{\pi_{\mathrm{beh}}(y_j\mid x)}, \\
\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial z_{t,k}} &= \frac{1}{T_g}\,\tilde{y}_{t,k}\!\left(\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial \tilde{y}_{t,k}} - \sum_{v=1}^{V}\tilde{y}_{t,v}\,\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial \tilde{y}_{t,v}}\right).
\end{aligned} \tag{A-15}
$$

Here, $y_w$ and $y_l$ denote preferred and dispreferred responses, $\beta_{\mathrm{DPO}}$ denotes inverse temperature, $\mu_R$ and $\sigma_R$ denote group reward mean and standard deviation, $s_j(\theta)$ denotes the GSPO ratio, $w_{\mathrm{stale}}$ denotes async staleness ratio, and $T_g,\tilde{y}_{t,k}$ denote Gumbel temperature and soft probabilities. Chapter 25 async pipelines use the equivalent aliases $\pi_{\mathrm{rollout}} \equiv \pi_{\mathrm{beh}}$ and $\eta_{\mathrm{drift}} \equiv w_{\mathrm{stale}}$.

![Figure A-3: Four heterogeneous quantization probes across three subsystems linked to the Roofline concurrency ceiling](../figures_en/svg/svg_v3_v3_10_quant_4probes_roofline.svg)

*Figure A-3 accompanies Card 4 below (Eq. A-16 through Eq. A-18), bringing arithmetic intensity $I$, concurrency ceiling $C_{\max}$, and Hessian trace $\operatorname{Tr}(\mathbf{H}_l)$ onto one decision surface.*

#### Card 4: Streaming Serving, Heterogeneous Quantization, Evaluation Metrics, and Spatial Acoustics (Eq. A-16 to Eq. A-20)

**(16) Hop-normalized streaming real-time factor and queue backlog growth law**:

$$
\mathrm{RTF}_{\mathrm{hop}} = \frac{T_{\mathrm{comp}}}{D_{\mathrm{hop}}} = \frac{D_{\mathrm{win}}}{D_{\mathrm{hop}}}\,\mathrm{RTF}_{\mathrm{win}}, \qquad L_{\mathrm{queue}}(T_{\mathrm{stream}}) = \max\!\left(0,\; \bigl(\mathrm{RTF}_{\mathrm{hop}} - 1\bigr)\,T_{\mathrm{stream}}\right) \tag{A-16}
$$

Here, $T_{\mathrm{comp}}$ denotes per-step compute latency, $D_{\mathrm{hop}}$ and $D_{\mathrm{win}}$ denote hop and window durations, $T_{\mathrm{stream}}$ denotes streaming duration, and $L_{\mathrm{queue}}$ denotes accumulated queue lag.

**(17) Roofline arithmetic intensity and HBM bandwidth concurrency ceiling**:

$$
I(M, d_{\mathrm{in}}, d_{\mathrm{out}}) = \frac{16}{\dfrac{b_w}{M} + b_a\!\left(\dfrac{1}{d_{\mathrm{in}}} + \dfrac{1}{d_{\mathrm{out}}}\right)}, \qquad C_{\max} = \left\lfloor \frac{\dfrac{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}}{f_r} - W_{\mathrm{bytes}}}{S \cdot K_{\mathrm{tok}}} \right\rfloor \tag{A-17}
$$

Here, $M$ denotes parallel tokens, $b_w$ and $b_a$ denote weight and activation bit widths, $d_{\mathrm{in}}$ and $d_{\mathrm{out}}$ denote layer dimensions, $\eta_{\mathrm{bw}}$, $B_{\mathrm{HBM}}$, and $W_{\mathrm{bytes}}$ denote bandwidth efficiency, peak HBM bandwidth, and weight bytes, and $S,K_{\mathrm{tok}}$ denote context length and KV bytes per token. Because SSOT measures $b_w,b_a$ in bits, the numerator equals `16 = 2×8`; measuring widths in bytes as in Chapter 22 Eq. (22-2) yields numerator `2`.

**(18) Second-order Hessian quantization loss, KKT optimal heterogeneous bit widths, and Kingman tail latency**:

$$
\mathbb{E}[\Delta\mathcal{L}_l] \approx \frac{\Delta_l^2}{24}\operatorname{Tr}(\mathbf{H}_l), \qquad B_l^* = \bar{B} + \frac{1}{2}\log_2\!\left(\frac{\rho_l}{\prod_m \rho_m^{N_m / N_{\mathrm{tot}}}}\right), \qquad W_q^{\mathrm{Kingman}} \approx \frac{\rho_{\mathrm{util}}}{1 - \rho_{\mathrm{util}}}\cdot\frac{c_a^2 + c_s^2}{2}\cdot\mathbb{E}[S] \tag{A-18}
$$

Here, $\Delta_l$ denotes quantization step size, $\operatorname{Tr}(\mathbf{H}_l)$ denotes Hessian trace, $\bar{B}$, $\rho_l$, and $N_m/N_{\mathrm{tot}}$ denote average bit width, sensitivity density, and parameter share, and $\rho_{\mathrm{util}},c_a^2,c_s^2,\mathbb{E}[S]$ denote utilization, squared coefficients of variation, and mean service time.

**(19) Core audio evaluation formulas: WER, scale-invariant SI-SDR, SIM-o, and PSD-safe FAD**:

$$
\begin{aligned}
\mathrm{WER} &= \frac{N_S + N_D + N_I}{N_{\mathrm{ref}}}, \qquad \alpha_{\mathrm{proj}} = \frac{\langle \hat{\mathbf{s}}, \mathbf{s}\rangle}{\|\mathbf{s}\|_2^2}, \qquad \mathrm{SI\text{-}SDR} = 10\log_{10}\frac{\|\alpha_{\mathrm{proj}}\mathbf{s}\|_2^2}{\|\hat{\mathbf{s}} - \alpha_{\mathrm{proj}}\mathbf{s}\|_2^2}, \\
\mathrm{SIM\text{-}o} &= \frac{\mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{orig}}}{\|\mathbf{e}_{\mathrm{gen}}\|_2 \|\mathbf{e}_{\mathrm{orig}}\|_2}, \qquad \mathrm{FAD}_{\mathrm{PSD}} = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g) - 2\sum_{k=1}^{d}\sqrt{\lambda_k^+\!\left(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}\right)}.
\end{aligned} \tag{A-19}
$$

Here, $N_S,N_D,N_I,N_{\mathrm{ref}}$ denote edit and reference word counts, $\hat{\mathbf{s}}$, $\mathbf{s}$, and $\alpha_{\mathrm{proj}}$ denote estimated/reference waveforms and projection gain, $\mathbf{e}_{\mathrm{gen}}$ and $\mathbf{e}_{\mathrm{orig}}$ denote speaker embeddings, $(\boldsymbol{\mu},\boldsymbol{\Sigma})$ denote real and generated Gaussian moments, and $\lambda_k^+=\max(\lambda_k,0)$.

**(20) First-order Ambisonics AmbiX conversion and microphone-array TDOA geometry**:

$$
\begin{bmatrix} W_{\mathrm{FOA}} \\ Y \\ Z \\ X \end{bmatrix}_{\mathrm{AmbiX}} = \begin{bmatrix} \sqrt{2}\,W_{\mathrm{FuMa}} \\ Y_{\mathrm{FuMa}} \\ Z_{\mathrm{FuMa}} \\ X_{\mathrm{FuMa}} \end{bmatrix}, \qquad \Delta t_{\mathrm{tdoa}} = \frac{d_{\mathrm{mic}}\sin\phi\cos\theta_{\mathrm{el}}}{c_{\mathrm{snd}}}, \qquad k_{\mathrm{lag}} = \operatorname{round}\!\left(f_s\,\Delta t_{\mathrm{tdoa}}\right) \tag{A-20}
$$

Here, $W_{\mathrm{FOA}},Y,Z,X$ denote the four AmbiX channels, $W_{\mathrm{FuMa}}$ denotes the legacy FuMa pressure channel, $d_{\mathrm{mic}}$ denotes inter-microphone spacing, $(\phi,\theta_{\mathrm{el}})$ denote azimuth and elevation, $c_{\mathrm{snd}}\approx 343\ \mathrm{m/s}$, $f_s$ denotes sampling rate, and $\Delta t_{\mathrm{tdoa}},k_{\mathrm{lag}}$ denote physical delay and integer sample lag. This linear array lies along the $y$-axis with broadside $+x$ at $\phi=0^\circ$ (matching Chapter 37); for any element baseline $\Delta\mathbf{p}$, delay equals $\Delta\mathbf{p}^\top\mathbf{u}(\phi,\theta_{\mathrm{el}})/c_{\mathrm{snd}}$ with unit arrival direction $\mathbf{u}$.

![Figure 83: Failure magnitudes across fifteen Appendix A numerical traps, hop-normalized RTF backlog, and even-level FSQ dead-code growth](../figures_en/fig83_appa_numerical_traps_error.png)

*Figure 83 summarizes the empirical failure scales of fifteen numerical and metric traps tied to the red-team symbols and Eq. (A-1) through Eq. (A-20). On the right, two silent defects stand out: dividing streaming RTF by a `320 ms` window instead of the `80 ms` hop accumulates `2,500.0 ms` of queue lag in `10 s`, and omitting the pre-shift in even-level FSQ ($L = 4$) leaves `68.4%` of a 4D codebook dead.*

---

<a id="sec-38-6"></a>

## A.6 Single-Source Bilingual Glossary and Companion Numerical-Trap Exercises

The single-source bilingual glossary lives in the **[Interactive Glossary](../site_en/glossary.html)** and **[`docs/glossary.md`](../docs/glossary.md#english)**. All **15 zero-GPU numerical-trap exercises** are implemented and verified in [`numerical_traps.py`](../codes/chapters/appendix_a/core/numerical_traps.py) and [`verify_appendix_a.py`](../codes/chapters/appendix_a/verify_appendix_a.py); see [`exercises_en/README.md`](../exercises_en/README.md) and [`capstones.md`](../exercises_en/capstones.md#cap-01) for the complete Vol.7 workbook and capstone index:

```bash
.venv/bin/python scripts/omni_lab.py run appendix_a
.venv/bin/python scripts/omni_lab.py check appendix_a
```
