# Appendix A: Global Notation Standard, Tensor Axis Bridge & Core Formula Pocket Guide

🌐 [简体中文](../chapters/21_appendix-symbols-math.md) ｜ **English**

> **Single Source & Interactive Companions**: All **113 canonical symbols** use [`schema/symbols_ssot.json`](../schema/symbols_ssot.json) as their machine single source of truth, and all **151 bilingual terms** live in the [Interactive Glossary](../site_en/glossary.html) and [`docs/glossary.md`](../docs/glossary.md#english). Pair this pocket guide with [HB-01](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md#sec-2-3), [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en), [Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en), and [Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en) to verify tensor axes, delay offsets, and binary `GiB` memory budgets.

This appendix is the book's **global notation pocket guide**. Section 21.1 locks down rules `N1`–`N9`, red-team disambiguation, and the `A–Z` pocket ledger. Section 21.2 bridges cross-framework tensor axes and six exact conversions, while Section 21.3 points to the single-source glossary. Section 21.4 condenses four formula cheat cards, and Section 21.5 points to the standalone workbook (15 exercises in [`numerical_traps.py`](../codes/chapters/appendix_a/core/numerical_traps.py); run `.venv/bin/python scripts/omni_lab.py run appendix_a` to verify all checks in 40 ms).

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures / Labs | Experiments / Exercises |
|---|---|---|---|
| Global rules (`N1`–`N9`), red-team disambiguation & `A–Z / α–ω` ledger ([§21.1](#sec-21-1)) | — | Lab 1 | [`E21-01`](../exercises_en/ex21_appendix-symbols-math.md#e21-01)–[`E21-03`](../exercises_en/ex21_appendix-symbols-math.md#e21-03) |
| Cross-repo tensor axes & six cross-convention conversions ([§21.2](#sec-21-2)) | Eq. (21-1)–Eq. (21-6) | Fig. 140, Lab 2 | [`E21-04`](../exercises_en/ex21_appendix-symbols-math.md#e21-04)–[`E21-10`](../exercises_en/ex21_appendix-symbols-math.md#e21-10) |
| Single-source bilingual glossary pointer ([§21.3](#sec-21-3)) | — | [Interactive Glossary](../site_en/glossary.html) | [`docs/glossary.md`](../docs/glossary.md#english) |
| Four core formula cheat cards & standalone workbook ([§21.4](#sec-21-4), [§21.5](#sec-21-5)) | Eq. (21-7)–Eq. (21-18) | Lab 6 | [`E21-11`](../exercises_en/ex21_appendix-symbols-math.md#e21-11)–[`E21-15`](../exercises_en/ex21_appendix-symbols-math.md#e21-15) |

---

<a name="sec-21-1"></a>

## 21.1 Global Notation Standard (N1–N9), Red-Team Disambiguation & A–Z Pocket Ledger

This section stays 100% synchronized with [`schema/symbols_ssot.json`](../schema/symbols_ssot.json) (`schema_version: 2.0.0`). It preserves familiar speech and machine-learning conventions while eliminating three red-team failure classes:

- **Unified flow-time direction**: Forward OT-CFM uses $\tau\in[0,1]$ (noise $0\to$ data $1$), and reverse DDPM/EDM uses $\tau_{\mathrm{rev}}=1-\tau$ with flipped velocity sign. Chapter 17 unifies masked-diffusion reverse time as $\tau_{\mathrm{rev}}$, numerically equivalent to earlier $\tau_{\mathrm{mask}}=1-\tau$ ($0$ clean $\to 1$ fully masked).
- **Same-chapter collision and cross-chapter acronym disambiguation**: Chapters 13 and 17 separate $\operatorname{sigmoid}/\sigma_{\mathrm{sig}}$ from $\sigma_R,\sigma_{\mathrm{inj}},\sigma_\tau$, Chapter 10 separates $M_{\mathrm{hop}}$ from $M_{\mathrm{vol}}$, and Chapter 14 separates $S_{\mathrm{step}}/S_{\mathrm{spec}}/S_{\mathrm{LM}}$ and $\mathbf{Q}/\mathbf{Q}_{\mathrm{int}}/\mathbf{Q}_{\mathrm{rot}}$. Across chapters, `ARIA` in Ch 6 and 11 refers to Adaptive Rate Interleaving Architecture, whereas Ch 19 uses `WAI-ARIA` for the web accessibility tree.
- **Legacy alias retirement and subscript hygiene**: Legacy aliases converge onto one canonical symbol, and bare temperature, bare CFG weight, bare $\beta$, and bare FOA pressure are prohibited.

<a name="sec-21-1-1"></a>

### 21.1.1 Nine Global Notation Rules (N1–N9)

| Rule | Scope | Canonical Book Notation & Units | Anti-Collision Guard |
|---|---|---|---|
| **N1** | Time & indices | Physical time $t_{\mathrm{c}}$; sample $n$; STFT $[k,\ell]$; token step $t$; codebook $q$; text $i$; RNN-T $u$ | Never use $t$ for flow time; index layers by $l\in\{1,\dots,L_{\mathrm{lyr}}\}$, never colliding with STFT frame $\ell$ |
| **N2** | Flow time & delay | Forward $\tau\in[0,1]$; reverse $\tau_{\mathrm{rev}}=1-\tau$ (Ch 17 masked diffusion unifies on $\tau_{\mathrm{rev}}$, equivalent to earlier $\tau_{\mathrm{mask}}$); gates $\tau_{\mathrm{dns}}$, $\tau_{\mathrm{lsh}}$, $\tau_{\mathrm{sapo}}$, $\tau_{\mathrm{lag}}$; delay $\Delta_q$ | Never mix with $t$, $n$; both reverse DDPM/EDM and Ch 17 masked diffusion write $\tau_{\mathrm{rev}}$ and note its inverse relation to $\tau$ |
| **N3** | Tensors & vocabs | Vectors $\mathbf{h}_t$, $\mathbf{z}_t$, $\mathbf{e}_{q,k}$; matrices $\mathbf{W}$, $\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$; Mel $\mathbf{M}_{\mathrm{mel}}$; mask $\mathbf{m}_{\mathrm{bin}}$; vocabs $V_{\mathrm{txt}}$, $V_q$ | Separate $Q$ (codebooks), $\mathbf{Q}$ (query), $\mathbf{Q}_{\mathrm{int}}$ (fixed-point), $\mathbf{Q}_{\mathrm{rot}}$ (rotation), and $\mathbf{Q}_{\mathrm{abs}}$ |
| **N4** | Dual streams & systems | User/system use superscripts $^{(\mathrm{usr})}$, $^{(\mathrm{sys})}$; Thinker–Talker use $\mathbf{h}^{\mathrm{think}}$, $\mathbf{h}^{\mathrm{talk}}$ | Never use subscripts $u$, $s$, which collide with RNN-T label $u$ and sample-rate subscript $s$ |
| **N5** | Guidance, temps & RL | $w_{\mathrm{cfg}}\ge 1$; $T_{\mathrm{temp}}$, $T_g$, $T_{\mathrm{mix}}$; $\pi_\theta$, $\pi_{\mathrm{ref}}$, $\pi_{\mathrm{old}}$; $\hat{A}_j$; $\beta_{\mathrm{cmt}}$, $\beta_{\mathrm{KL}}$, $\beta_{\mathrm{DPO}}$, $\beta_\tau$ | Never write bare $T$ for temperature, bare $w$ for CFG, or bare $\beta$ |
| **N6** | Pitch & spatial angles | Pitch is lowercase $f_0$; FOA pressure is $W_{\mathrm{FOA}}$; angles $(\phi,\theta_{\mathrm{el}})$; kurtosis $\kappa_{\mathrm{raw}},\kappa_{\mathrm{ex}}$; critic $\mathcal{D}_\phi$; edits $N_S,N_D,N_I$ | Uppercase $F_1,F_2$ denote formants only; separate $W_{\mathrm{FOA}}$ from $\mathbf{W}$ and $\theta_{\mathrm{el}}$ from $\theta$ |
| **N7** | Bitrate, VRAM & RTF | Bitrates in decimal `bps/kbps`; memory in binary `KiB/MiB/GiB`; $\mathrm{RTF}=T_{\mathrm{comp}}/D_{\mathrm{hop}}$ per hop | Never mix `GiB/GB` (`7.37%` gap); never divide by $D_{\mathrm{win}}$; separate $b_w,b_{\mathrm{kv}}$ from $B_{\mathrm{bit}}$ |
| **N8** | Operators & TeX | $\mathrm{j}$, $^{\top}$, $^{H}$, $\mathbb{E}[\cdot]$, $\odot$, $\operatorname{sg}[\cdot]$; `\tag{c-k}` strictly monotonic | Ban CJK/fullwidth punctuation and `\rm` inside math; use `\lvert`/`\mid` inside table math |
| **N9** | Tensor axis order | Time-first: `(B,C,N_sig)`, `(C,F,L_stft)`, `(B,B_mel,L_stft)`, `(B,T,Q)`, `(B,T,d_model)` | Use `swapaxes` between `(B,Q,T)` and `(B,T,Q)`; use `repeat` for GQA head expansion |

<a name="sec-21-1-2"></a>

### 21.1.2 High-Collision Symbols & Legacy Alias Consolidation

| Colliding Symbol | Common Conflicts | Canonical Book Convention | Chapters |
|---|---|---|---|
| $t,\ \tau$ | Diffusion time / token step / seconds / threshold | $t$: token step; $\tau$: forward flow time; $\tau_{\mathrm{rev}}=1-\tau$: unified reverse and Ch 17 masked-diffusion time (equivalent to earlier $\tau_{\mathrm{mask}}$); $t_{\mathrm{c}}$: seconds; $\tau_{\mathrm{dns}}$, $\tau_{\mathrm{lsh}}$, $\tau_{\mathrm{sapo}}$, $\tau_{\mathrm{lag}}$ | All |
| `ARIA` | Interleaving architecture / web accessibility tree | Ch 6 and 11 use `ARIA` exclusively for Adaptive Rate Interleaving Architecture; Ch 19 uses `WAI-ARIA` for the web accessibility tree | Ch 6, 11, 19 |
| $T$ | Length / temperature / reverb time | $T$: frame length; $T_{\mathrm{temp}}$, $T_g$, $T_{\mathrm{mix}}$: temperatures; $T_{60}$: reverb time | Ch 0, 6, 11, 13, 18 |
| $\sigma$ | Sigmoid / std dev / noise scale | $\operatorname{sigmoid}/\sigma_{\mathrm{sig}}$; std dev and diffusion scales $\sigma_R$, $\sigma_{\mathrm{inj}}$, $\sigma_\tau$ | Ch 0, 12, 13, 17 |
| $w,\ W,\ \mathbf{W}$ | Text / window / CFG / weight / FOA | $w_i$: text; $w_{\mathrm{win}}[n]$: window; $w_{\mathrm{cfg}}$: guidance; $\mathbf{W}$: weight; $W_{\mathrm{FOA}}$: pressure | Ch 0, 2, 5, 8, 18 |
| $Q,\ \mathbf{Q}$ | Codebooks / query / quant / rotation / generator | $Q$: codebooks; $\mathbf{Q}$: query; $\mathbf{Q}_{\mathrm{int}}$: fixed-point; $\mathbf{Q}_{\mathrm{rot}}$: rotation; $\mathbf{Q}_{\mathrm{abs}}$, $\mathbf{Q}_{\mathrm{ctmc}}$ | Ch 0, 3, 6, 9, 14, 17 |
| $M,\ \mathbf{M},\ S$ | Mel / mask / hops / volume / SM split | $\mathbf{M}_{\mathrm{mel}}$, $\mathbf{m}_{\mathrm{bin}}$; Ch 10: $M_{\mathrm{hop}}$, $M_{\mathrm{vol}}$, $M^*$; Ch 14: $S_{\mathrm{step}}$, $S_{\mathrm{spec}}$, $S_{\mathrm{LM}}$ | Ch 0, 2, 10, 14, 18 |
| $B,\ b,\ L,\ \mathcal{L}$ | Batch / bit depth / Mel / layers / loss / latency | $B$, $B_{\mathrm{bit}}$, $B_{\mathrm{mel}}$, $b_w$, $b_{\mathrm{kv}}$; $L_{\mathrm{lyr}}$, $\mathcal{L}$, $L_{\mathrm{V2V}}$, $L_{\mathrm{stft}}$, $L_j$ | Ch 0, 2, 3, 10, 14 |
| $\beta,\ D,\ \mathcal{D}$ | Commitment / KL / DPO; dim / critic / hop | $\beta_{\mathrm{cmt}}$, $\beta_{\mathrm{KL}}$, $\beta_{\mathrm{DPO}}$, $\beta_\tau$; $d_{\mathrm{model}}$, $\mathcal{D}_\phi$, $D_{\mathrm{KL}}$, $N_D$, $D_{\mathrm{hop}}$, $D_{\mathrm{win}}$ | Ch 0, 3, 4, 12–15 |
| $f,\ F,\ r,\ \rho,\ s$ | Freq / pitch / formants; reward / ratios | $f$, $f_s$, $f_r$, $f_0$, $F_1/F_2$; $r(x,y)$, $\mathbf{r}_{t,q}$, $\rho_{j,t}$, $\rho_{\mathrm{ref}}$, $s_j$, $\rho_{\mathrm{txt}}$, $\rho_{\mathrm{util}}$ | Ch 0–3, 11, 13, 14, 20 |
| $\alpha,\ H,\ V,\ \theta,\ \kappa$ | Survival / CTC / hop / entropy / vocab / kurtosis | $\bar{\alpha}_{\tau_{\mathrm{mask}}}$, $\alpha_t(s)$, $H$, $\mathbf{H}_l$, $V_{\mathrm{txt}}$, $\mathbf{V}$, $\theta_{\mathrm{base}}$, $\theta_{\mathrm{el}}$, $\kappa_{\mathrm{raw}}$, $\kappa_{\mathrm{ex}}$ | All |

**Cross-chapter alias lookup** (matching `schema/symbols_ssot.json` `P3`): Common aliases still seen in some earlier chapters map to the canonical book symbols as follows for cross-chapter lookup—$H_q \to n_h$, $H_{\mathrm{kv}} \to n_{\mathrm{kv}}$, $d_h \to d_k$, $M_{\mathrm{KV}} \to \mathrm{VRAM}_{\mathrm{KV}}$, $B_{\mathrm{rope}} \to \theta_{\mathrm{base}}$, $T_{\mathrm{hop}}/T_{\mathrm{win}} \to D_{\mathrm{hop}}/D_{\mathrm{win}}$, $(p_t,p_h,p_w) \to (t_{\mathrm{clk}},h_{\mathrm{pos}},w_{\mathrm{pos}})$, and $F_0 \to f_0$.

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

### 21.1.3 Master A–Z / $\alpha$–$\omega$ Pocket Symbol Ledger

> Sorted cleanly from **`A–Z`** to **`α–ω`** and aligned with `schema/symbols_ssot.json`. For live search and hover tooltips across both languages, open the [Interactive Glossary & Symbol Hub](../site_en/glossary.html).

| Symbol | Meaning | Unit / Typical Anchor | Home |
|---|---|---|---|
| $a_{t,q}$ | Discrete audio token at frame $t$, codebook $q$ | $\{1,\dots,V_q\}$ ($1024/2048$) | Ch 3 |
| $a_{t,q}^{(\mathrm{usr})},a_{t,q}^{(\mathrm{sys})}$ | Full-duplex user / system dual-stream audio tokens | `12.5 Hz` dual streams | Ch 9 |
| $\mathbf{a}(\phi,\theta_{\mathrm{el}})$ | Far-field plane-wave mic-array steering vector | $\mathbb{C}^{M_{\mathrm{mic}}}$ | Ch 18 |
| $\hat{A}_j$ | GRPO group-relative advantage $(r_j-\mu_R)/(\sigma_R+\delta)$ | Dimensionless, zero mean | Ch 13 |
| $\mathrm{AL},\ \mathrm{LAAL}$ | Simultaneous translation average / length-adaptive lagging | Words or `1.5–3.0 s` | Ch 4 |
| `ARIA` / `WAI-ARIA` | Cross-chapter acronym split: Adaptive Rate Interleaving vs. web accessibility tree | Ch 6/11 audio-text interleaving; Ch 19 DOM control grounding | Ch 6, 11, 19 |
| $B_{\mathrm{bit}},\ B_{\mathrm{mel}},\ B_{\mathrm{HBM}}$ | PCM bit depth, Mel band count, HBM bandwidth | `16 bit` / `80,128` / `3.35 TB/s` | Ch 0, 2, 14 |
| $b_w,\ b_{\mathrm{kv}}$ | Weight and KV-cache quantization bit widths | `4 / 8 / 16 bit` | Ch 14 |
| $\mathrm{BAR},\ \mathrm{TOR}$ | Full-duplex backchannel acceptance ($\uparrow$) & take-over ($\downarrow$) | $\%$ | Ch 9, 15 |
| $\mathrm{BPFO}$ | Rolling-bearing ball-pass frequency outer race | e.g., `107.3 Hz` | Ch 20 |
| $\mathcal{B}(\boldsymbol{\pi})$ | CTC path collapse map (merge repeats, drop $\varnothing$) | Label sequence | Ch 4 |
| $c_a^2,\ c_s^2,\ C_{\max}$ | Arrival/service squared CVs and concurrency ceiling | `0/1`; H100 `173` streams | Ch 14, App C |
| $\mathrm{CER},\ \mathrm{WER},\ \mathrm{cpWER}$ | Character, word, and concatenated min-perm WER | $\%$ ($\downarrow$) | Ch 4, 15 |
| $\mathrm{CMI},\ \mathrm{MER}$ | Code-mixing index and mixed error rate | $[0,50]$; $\%$ ($\downarrow$) | Ch 4 |
| $d_k,\ d_{\mathrm{model}}$ | Per-head attention width and backbone hidden dim | 7B typical `128` | Ch 0, 6 |
| $D_{\mathrm{hop}},\ D_{\mathrm{win}}$ | Streaming new hop duration and overlapping window | `80 ms` vs. `320 ms` | Ch 1, 14 |
| $\mathcal{D}_\phi,\ \mathrm{DER}$ | GAN waveform discriminator; diarization error rate | Scalar; $\%$ ($\downarrow$) | Ch 3, 4, 15 |
| $\mathbf{D}^{(1)}(\mathbf{R}),\mathbf{D}_{\mathrm{AmbiX}}$ | Wigner-D dipole and AmbiX rotation operators | $\mathrm{SO}(3)/\mathrm{SO}(4)$ | Ch 18, App C |
| $\mathbf{e}_{q,k},\ \mathrm{EER},\ \mathrm{tIoU}$ | Codebook embedding; anti-spoof EER & splice IoU | $\mathbb{R}^{d_z}$; $\%$; $[0,1]$ | Ch 3, 16 |
| $\mathrm{ERLE}$ | Echo Return Loss Enhancement | Healthy `> 15–20 dB` | Ch 10, 18 |
| $f_0,\ F_1/F_2,\ f_r,\ f_s,\ f_{\mathrm{Nyq}}$ | Pitch, formants, token rate, sample rate, Nyquist | `85–300 Hz`; `12.5 Hz`; `16/24/48 kHz` | Ch 0–3, 20 |
| $\mathrm{FAD},\ \mathrm{FAD}_\infty$ | Gaussian Fréchet Audio Distance & unbiased limit | $\ge 0$ ($\downarrow$) | Ch 8, 15, App C |
| $\mathrm{FCR},\ \mathrm{VSA}$ | Formant centralization ratio & vowel space area | `0.84`; $\mathrm{Hz}^2$ | Ch 20 |
| $g_{\mathrm{gqa}},\ g_j,\ H$ | GQA ratio $n_h/n_{\mathrm{kv}}$, task epoch, STFT hop | `7`; $\mathbb{Z}_+$; `160` | Ch 0, 6, 10 |
| $\mathbf{H}_l$, $\mathbf{h}^{\mathrm{think}}$, $\mathbf{h}^{\mathrm{talk}}$ | Hessian matrix; Thinker & Talker hidden states | Curvature; $\mathbb{R}^{d_{\mathrm{model}}}$ | Ch 6, 14, App C |
| $I$, $I^*$, $I(A;T)$ | Arithmetic intensity, Roofline knee, audio-text MI | `295 FLOP/B`; $\mathrm{nats}$ | Ch 7, 14, App C |
| $\vec{I}_a$, $\mathrm{ITL}$, $\mathrm{TTFA}$ | Active sound intensity; inter-chunk & first-audio lag | $\mathbb{R}^3$; `TTFA < 250 ms` | Ch 1, 9, 14, 18 |
| $J(A,B)$, $P_{\mathrm{cand}}$ | Acoustic shingle Jaccard & LSH collision rate | $[0,1]$, $1-(1-s^r)^b$ | Ch 11 |
| $k_l$, $s_l$, $d_l$, $R_l$ | 1D conv kernel width, stride, dilation, receptive field | Positive integer samples | Ch 0, 2 |
| $L_{\mathrm{alg}}$, $L_{\mathrm{V2V}}$, $L_{\mathrm{lyr}}$, $L_{\mathrm{stft}}$ | Algorithmic lag, V2V latency, layer count, STFT frames | `< 500 ms`; `28/32` | Ch 0, 1, 10, 14 |
| $L_j$, $V_{\mathrm{FSQ}}$ | FSQ levels on axis $j$ & implicit vocab $\prod_j L_j$ | `[8,5,5,5]` $\Rightarrow 1000$ | Ch 3 |
| $M_{\mathrm{hop}}$, $M_{\mathrm{vol}}$, $M^*$ | Ch 10 serial hops, monthly volume, break-even point | `347k–1,119k min/mo` | Ch 10, App B |
| $\mathbf{M}_{\mathrm{mel}}$, $\mathbf{m}_{\mathrm{bin}}$, $M_{\mathrm{mic}}$, $M_{\mathrm{spk}}$ | Log-Mel spectrogram, binary mask, mic & speaker counts | `4/8` mics | Ch 0, 2, 4, 18 |
| $n_h$, $n_{\mathrm{kv}}$, $N_{\mathrm{look}}$, $N_{\mathrm{win}}$, $N_{\mathrm{fft}}$ | Query/KV heads, lookahead, window length, FFT size | `28/4`; `0` causal; `400/512` | Ch 0, 1, 6, 14 |
| $N_S$, $N_D$, $N_I$ | WER substitution, deletion, and insertion counts | Non-negative integers | Ch 4, 15 |
| $\mathrm{PESQ}$, $\mathrm{STOI}$, $\mathrm{UTMOS}$ | Perceptual quality, intelligibility, reference-free MOS | `-0.5–4.5`; $[0,1]$; `1–5` | Ch 3, 11, 15 |
| $Q$, $\mathbf{Q}$, $\mathbf{Q}_{\mathrm{int}}$, $\mathbf{Q}_{\mathrm{rot}}$ | RVQ depth, query, fixed-point & smoothing rotation | Mimi `8` layers | Ch 3, 6, 14 |
| $\mathbf{Q}_{\mathrm{abs}}$, $\mathbf{Q}_{\mathrm{ctmc}}$ | Absorbing diffusion & full-duplex turn generators | Zero row sums | Ch 9, 17, App C |
| $\mathbf{r}_{t,q}$, $R_{\mathrm{aud}}$, $\mathbf{R}(\theta_j m)$ | RVQ residual, audio bitrate, 2D RoPE rotation matrix | Mimi `1.1 kbps`; $\mathrm{SO}(2)$ | Ch 0, 3, 6 |
| $\mathrm{RTF}$, $\mathrm{RTFx}$ | Hop-normalized Real-Time Factor $T_{\mathrm{comp}}/D_{\mathrm{hop}}$ & inverse | Real-time `< 1.0` | Ch 1, 14, 15 |
| $s_j(\theta)$, $\mathbf{S}_t$, $S_{\mathrm{step}}$, $S_{\mathrm{spec}}$, $S_{\mathrm{LM}}$ | GSPO ratio, GDN state; Ch 14 step/speedup/SM split | $\varepsilon_{\mathrm{GSPO}}\approx 4\times 10^{-4}$ | Ch 6, 13, 14 |
| $\mathrm{SI\text{-}SDR}$, $\mathrm{SQNR}_{\mathrm{dB}}$, $\mathrm{SIM\text{-}o}/\mathrm{r}$ | Signal-to-distortion, quant SNR, raw/recon speaker sim | `16 bit ≈ 98.09 dB`; lock `SIM-o` | Ch 0, 3, 8, 15 |
| $(t_{\mathrm{clk}},h_{\mathrm{pos}},w_{\mathrm{pos}})$ | 3D TMRoPE wall-clock and spatial grid indices | `40 ms`/tick | Ch 6 |
| $T_{\mathrm{temp}}$, $T_g$, $T_{\mathrm{mix}}$, $T_{60}$ | Softmax/Gumbel/mixing temperatures & reverb time | `0.7–2.0`; `0.3–0.8 s` | Ch 0, 11, 13, 18 |
| $\mathbf{u}_\tau$, $\mathbf{v}_\theta$, $V_{\mathrm{txt}}$, $V_{\mathrm{aud}}$, $\mathrm{VRAM}_{\mathrm{KV}}$ | OT-CFM velocity fields; vocab sizes & KV memory | `MiB / GiB` | Ch 3, 5, 6, 14 |
| $w_{\mathrm{cfg}}$, $w_{\mathrm{win}}[n]$, $W_{\mathrm{FOA}}$, $Y$, $Z$, $X$ | CFG weight, STFT window, AmbiX FOA 4 channels | $w_{\mathrm{cfg}}\ge 1$; Hann window | Ch 0, 5, 8, 18 |
| $x[n]$, $X[k,\ell]$, $\mathbf{z}_t$, $\hat{\mathbf{z}}_t$ | Waveform, STFT spectrum, pre/post-quant latents | $[-1,1]$; $\mathbb{C}$; $\mathbb{R}^{d_z}$ | Ch 0, 2, 3 |
| $\alpha_t(s)$, $\beta_t(s)$, $\bar{\alpha}_{\tau_{\mathrm{mask}}}$ | CTC forward/backward vars & clean survival prob | $[0,1]$ | Ch 4, 17, App C |
| $\beta_{\mathrm{cmt}}$, $\beta_{\mathrm{KL}}$, $\beta_{\mathrm{DPO}}$ | VQ commitment, RL KL penalty, DPO inverse temp | `0.25`; `0.01–0.1`; `0.1–0.25` | Ch 3, 12–13 |
| $\Delta_q$, $\Delta_{\mathrm{AV}}$, $\eta_{\mathrm{sem}}$, $\kappa_{\mathrm{dil}}$ | Delay step, AV lead, semantic share, dilution factor | `[-125,+45] ms`; `36.67×` | Ch 6, 11, 19 |
| $\theta_{\mathrm{base}}$, $\theta_g$, $\kappa_{\mathrm{raw}}$, $\kappa_{\mathrm{ex}}$, $\kappa_{\mathrm{ref}}$ | RoPE base, MGRD gate, kurtosis, `SPAR-K` reset | $10^6$; `0.65`; Gaussian $3/0$ | Ch 6, 13, 14, 20 |
| $\pi_\theta$, $\pi_{\mathrm{ref}}$, $\pi_{\mathrm{old}}$, $\rho_{\mathrm{phantom}}$, $\rho_{\mathrm{ref}}$, $\rho_{\mathrm{txt}}$ | Policies, phantom ratio, likelihood ratio, text replay | `15%–50%` replay | Ch 10–13, App C |
| $\sigma_{\mathrm{sig}}$, $\sigma_R$, $\sigma_{\mathrm{inj}}$, $\sigma_\tau$ | Sigmoid, reward std, VAE injection & diffusion scale | Disambiguated by subscript | Ch 12, 13, 17 |
| $\tau$, $\tau_{\mathrm{rev}}$, $\tau_{\mathrm{mask}}$, $\tau_{\mathrm{dns}}$, $\tau_{\mathrm{lsh}}$, $\tau_{\mathrm{lag}}$, $\tau_{\mathrm{sapo}}$ | Forward/reverse flow time (Ch 17 masked diffusion unifies on $\tau_{\mathrm{rev}}$, equivalent to earlier $\tau_{\mathrm{mask}}$) & four gates/lags | $[0,1]$; $\tau_{\mathrm{rev}}=1-\tau$; $\tau_{\mathrm{lag}}=-\Delta_{\mathrm{AV}}$ | Ch 5, 8, 11, 13, 17 |
| $(\phi,\ \theta_{\mathrm{el}}),\ \psi,\ \varnothing$ | 3D azimuth/elevation, diffuseness, CTC blank token | $[-180^\circ,180^\circ)$; $[0,1]$ | Ch 4, 18, App C |

---

<a name="sec-21-2"></a>

## 21.2 Cross-Repository Tensor Axis Order & Convention Bridge (N9)

When gluing together open-source audio components, the nastiest production bugs rarely raise shape exceptions. Instead, **shapes match by coincidence while acoustic semantics are silently scrambled**.

![Figure 140: Cross-repository audio tensor axis order, flow-time direction, and CFG bridge topology](../figures_en/fig140_concept_tensor_axis_bridge.png)

**How to read Fig. 140**: Scan the top row's four high-risk boundaries first—Mel transpose with `center=False`, mandatory `swapaxes` between `(B,Q,T)` and `(B,T,Q)` plus `repeat` for GQA, sign-flipped velocity between forward $\tau$ and reverse $\tau_{\mathrm{rev}}$ alongside $\alpha_{\mathrm{cfg}}=w_{\mathrm{cfg}}-1$, and FuMa-to-AmbiX reordering with complementary OLA. Next, match the middle-row assertions against the red failure boxes. Finally, wire `F = N_fft/2 + 1`, `cu_seqlens` packing isolation, and the $T = Q$ unit test directly into CI.

<a name="sec-21-2-1"></a>

### 21.2.1 Major Audio & Omni Open-Source Tensor Axis Reference

| Object | Book Axis Order | Upstream Layouts | Safe Conversion | Typical Silent Failure |
|---|---|---|---|---|
| Waveform $x[n]$ | `(B,C,N_sig)` | `torchaudio`/`Mimi` `(B,C,N)`; `soundfile` `(N,C)` | `wav.T` then unsqueeze | `(N,2)` treated as `(C,N)` leaves 2 samples |
| STFT $X[k,\ell]$ | `(C,F,L_stft)` | `torch.stft`/`librosa` `(...,F,L)` | Assert `F=N_fft//2+1` | `center=True` leaks half a future window |
| Mel $\mathbf{M}_{\mathrm{mel}}$ | `(B,B_mel,L_stft)` | Whisper `(B,80/128,L)`; ESPnet `(B,L,80)` | `swapaxes(mel,1,2)` | Mixing HTK/Slaney shifts low formants |
| Tokens $a_{t,q}$ | `(B,T,Q)` | EnCodec/Mimi `(B,Q,T)`; Moshi `(B,T,Q)` | Force `swapaxes(1,2)` | At $T=Q$, `reshape` shreds codebooks silently |
| Hidden $\mathbf{h}_t$ | `(B,T,d_model)` | HF `(B,T,D)`; FlashAttn `varlen` + `cu_seqlens` | Unpack via `cu_seqlens` | Missing `cu_seqlens` leaks cross-utterance audio |
| GQA KV | `(L,2,B,n_kv,T,d_k)` | vLLM paged blocks; HF `(B,n_kv,T,d_k)` | `np.repeat` on heads | `np.tile` mispairs half of the query heads |
| FOA | `(4,N_sig)` $[W_{\mathrm{FOA}},Y,Z,X]$ | AmbiX $[W_{\mathrm{FOA}},Y,Z,X]$; FuMa $[W_{\mathrm{FOA}}/\sqrt{2},X,Y,Z]$ | Reorder `[0,2,3,1]`, $W_{\mathrm{FOA}}\times\sqrt{2}$ | Azimuth rotates `90°` and elevation flips |
| TMRoPE / Video | `(3,B,T)`; `(B,T,C,H,W)` | Qwen `(3,B,T)`; LTX-2 `(B,C,T,H,W)` | `moveaxis(vid,1,2)` | Color channels swap with temporal frames |
| Full-duplex | `(B,2,T,Q)` | Moshi concat `(B,T,Q_usr+Q_sys)` | `swapaxes` then slice | User stream routed to system causes echo |

```python
import numpy as np
# Codec output (B=1, Q=2, T=2): row 0 semantic [s0, s1], row 1 acoustic [a0, a1]
codes_bqt = np.array([[["s0", "s1"], ["a0", "a1"]]])
bad_btq = codes_bqt.reshape(1, 2, 2)      # Bug: view only, frame0=['s0','s1'] shreds codebooks
good_btq = np.swapaxes(codes_bqt, 1, 2)   # Safe: true transpose, frame0=['s0','a0']
```

<a name="sec-21-2-2"></a>

### 21.2.2 Six Exact Cross-Repository Mathematical Conversions

**(1) HTK vs. Slaney Mel scales** (Slaney is linear below $1000\ \mathrm{Hz}$, logarithmic above, and normalizes triangle area by $2/(f_{m+1}-f_{m-1})$):

$$
\begin{aligned}
m_{\mathrm{HTK}}(f) &= 2595 \log_{10}\!\left(1 + \frac{f}{700}\right), \\
m_{\mathrm{Slaney}}(f) &= \begin{cases}
\dfrac{3 f}{200}, & f < 1000\ \mathrm{Hz}, \\[6pt]
15 + \dfrac{27}{\ln 6.4}\ln\!\left(\dfrac{f}{1000}\right), & f \ge 1000\ \mathrm{Hz}.
\end{cases}
\end{aligned} \tag{21-1}
$$

where $f$ is physical frequency ($\mathrm{Hz}$), $m_{\mathrm{HTK}}$ and $m_{\mathrm{Slaney}}$ are the two Mel scales, and both Slaney branches meet smoothly at `15.0` when $f=1000\ \mathrm{Hz}$.

**(2) Even-level FSQ pre-shift rounding** (even $L_j$ lacks a zero codepoint and must pre-shift to prevent dead boundary codes):

$$
\begin{aligned}
d_j^{\mathrm{pre}} &= \operatorname{clip}\!\left(\operatorname{round}\!\bigl(h_j\tanh(z) + h_j\bigr),\; 0,\; L_j - 1\right) \in \{0, 1, \dots, L_j - 1\}, \\
\hat{z}_j^{\mathrm{Mentzer}} &= \operatorname{round}\!\bigl(\tilde{h}_j\tanh(z + \psi_j) - \delta_j\bigr),\qquad \tilde{h}_j = \frac{(L_j - 1)(1 - \varepsilon)}{2}.
\end{aligned} \tag{21-2}
$$

where $z$ is the pre-quantization scalar, $L_j$ is the level count, $h_j=(L_j-1)/2$ is the half-width, $\delta_j=0.5$ and $\psi_j=\operatorname{atanh}(\delta_j/\tilde{h}_j)$ center the bins, and $\varepsilon\ll 1$ prevents saturation overflow.

**(3) Forward flow time $\tau:0\to 1$ vs. reverse diffusion time $\tau_{\mathrm{rev}}=1-\tau$**:

$$
\mathbf{x}_\tau = (1 - \tau)\mathbf{x}_0 + \tau \mathbf{x}_1, \qquad \frac{\mathrm{d}\mathbf{x}_\tau}{\mathrm{d}\tau} = \mathbf{v}_{\mathrm{OT}}(\mathbf{x}_\tau, \tau) = -\,\mathbf{v}_{\mathrm{rev}}(\mathbf{x}_{1-\tau_{\mathrm{rev}}}, \tau_{\mathrm{rev}}) = \mathbf{x}_1 - \mathbf{x}_0 \tag{21-3}
$$

where $\mathbf{x}_0$ is Gaussian prior noise, $\mathbf{x}_1$ is the target feature, $\tau\in[0,1]$ is forward flow time, $\tau_{\mathrm{rev}}=1-\tau$ is reverse diffusion time, and $\mathbf{v}_{\mathrm{OT}},\mathbf{v}_{\mathrm{rev}}$ are the forward and reverse velocity fields.

**(4) Two equivalent Classifier-Free Guidance (CFG) parameterizations** ($\alpha_{\mathrm{cfg}}=w_{\mathrm{cfg}}-1$):

$$
\tilde{\mathbf{v}}_{\mathrm{A}}(w_{\mathrm{cfg}}) = \mathbf{v}_u + w_{\mathrm{cfg}}(\mathbf{v}_c - \mathbf{v}_u) = \mathbf{v}_c + (w_{\mathrm{cfg}} - 1)(\mathbf{v}_c - \mathbf{v}_u) = \tilde{\mathbf{v}}_{\mathrm{B}}(\alpha_{\mathrm{cfg}}) \tag{21-4}
$$

where $\mathbf{v}_u,\mathbf{v}_c$ are the unconditional and conditional velocity fields, $w_{\mathrm{cfg}}\ge 1$ is Form A guidance (`1` means unguided), and $\alpha_{\mathrm{cfg}}=w_{\mathrm{cfg}}-1\ge 0$ is Form B offset guidance (`0` means unguided).

**(5) Hop-normalized streaming Real-Time Factor and queue backlog law**:

$$
\mathrm{RTF}_{\mathrm{hop}} = \frac{T_{\mathrm{comp}}}{D_{\mathrm{hop}}} = \frac{D_{\mathrm{win}}}{D_{\mathrm{hop}}}\,\mathrm{RTF}_{\mathrm{win}}, \qquad L_{\mathrm{queue}}(T_{\mathrm{stream}}) = \max\!\left(0,\; \bigl(\mathrm{RTF}_{\mathrm{hop}} - 1\bigr)\,T_{\mathrm{stream}}\right) \tag{21-5}
$$

where $T_{\mathrm{comp}}$ is per-step compute latency, $D_{\mathrm{hop}}$ is new hop duration, $D_{\mathrm{win}}$ is overlapping analysis window length, $T_{\mathrm{stream}}$ is stream duration, and $L_{\mathrm{queue}}$ is accumulated queue backlog.

**(6) Exact decimal bitrate vs. binary memory conversion factors**:

$$
\frac{1\ \mathrm{MiB}}{1\ \mathrm{MB}} = \frac{2^{20}}{10^6} \approx 1.048576, \qquad \frac{1\ \mathrm{GiB}}{1\ \mathrm{GB}} = \frac{2^{30}}{10^9} \approx 1.073742, \qquad \frac{1\ \mathrm{KiB/s}}{1\ \mathrm{kbps}} = \frac{8 \times 1024}{1000} = 8.192 \tag{21-6}
$$

where `MiB`/`GiB` denote binary capacity ($2^{20}/2^{30}\ \mathrm{B}$), `MB`/`GB` denote decimal capacity ($10^6/10^9\ \mathrm{B}$), `kbps` is decimal kilobits per second, and `KiB/s` is binary kibibytes per second.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en&embed=1" data-sim-title="Lab 2 Micro-Simulator: Multi-Stream Delay Patterns & 3D TMRoPE AV Sync Clock">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 2 Multi-Stream Delay Patterns & 3D TMRoPE Clock Grid
      <span class="sim-embed-sub">Compare MusicGen stair-step vs. Moshi single-step delay and inspect 40 ms wall-clock truncation drift alongside Eq. (21-11) and (21-12)</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Launch Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-21-2-3"></a>

### 21.2.3 Case-10 Part 1: Nine-Stage End-to-End Tensor Shape Trace on a 2.00 s Real Waveform

To stitch per-chapter tensor shapes into one verifiable physical pipeline, this section takes the **first `2.00 s` (exact `32,000` samples, $B = 1$)** of the bundled master clip [`hero_en_cafe_clean_3200ms.wav`](../assets/audio/v2/hero/hero_en_cafe_clean_3200ms.wav) (`16 kHz` mono `16-bit PCM`, total length `3.20 s`). The table below tracks every shape transition from raw PCM capture through codec tokenization, multi-stream fusion, and causal `24 kHz` waveform synthesis.

| Stage | Pipeline Module | Tensor Shape | Sample / Frame Rate | Per-Step Granularity | Shape Contract & Home Chapter |
|---:|---|---|---|---|---|
| **1** | 16 kHz raw PCM waveform | `(1, 32000)` | `16,000 Hz` | `0.0625 ms` | Mono slice of first `2.00 s` (expanded to `(1, 1, 32000)` under `N9`), Ch 0 / Ch 2 |
| **2** | Causal STFT & Log-Mel spectrogram | `(1, 80, 200)` | `100 Hz` | `10 ms` | Window `400`, hop `160`, `80` Mel bands; `center=False` prevents future-half-window leakage, Ch 2 |
| **3** | Whisper / SSL acoustic encoder | `(1, 100, 1280)` | `50 Hz` | `20 ms` | $2\times$ strided conv downsampling transposed to time-first `(B, T, d_model)` with `d_model=1280`, Ch 2 |
| **4** | AuT / audio adapter compression | `(1, 25, 1280)` | `12.5 Hz` | `80 ms` | Additional $4\times$ temporal pooling aligns audio frames to the low-rate omni LLM clock, Ch 2 / Ch 6 |
| **5** | Mimi Split-RVQ encoder output | `(1, 8, 25)` | `12.5 Hz` | `80 ms` | Resampled to `24 kHz` (`48,000` samples) and strided by `1920`; upstream returns `(B, Q, T)`, Ch 3 / [HB-01](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md#sec-2-1) |
| **6** | **Red-light `N9` axis transpose boundary** | `(1, 8, 25) → (1, 25, 8)` | `12.5 Hz` | `80 ms` | Enforce `np.swapaxes(codes, 1, 2)`; `reshape` silently passes at `0.64 s` ($T=Q=8$) while shredding codebooks, §21.2.1 / [HB-01](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md#sec-2-3) |
| **7** | Moshi multi-stream LM input | `(1, 25, 8)` | `12.5 Hz` | `80 ms` | Time-first `(B, T, Q)` aligned with the 1-step acoustic delay; each step carries 8 codebook tokens, Ch 6 / Ch 9 |
| **8** | 17-stream backbone fused states | `(1, 25, 4096)` | `12.5 Hz` | `80 ms` | `1` text + `8` system + `8` user streams sum into `d_model=4096` hidden states, Ch 6 / Ch 9 |
| **9** | Mimi causal decoded 24 kHz audio | `(1, 48000)` | `24,000 Hz` | `0.0417 ms` | `25` frames × `1920` samples restore exact `2.00 s` audio (`(1, 1, 48000)`); requires ring buffers + Hann OLA, Ch 3 |

This nine-stage ruler anchors end-to-end production debugging across the entire book. Stages `1→2` lock sample rate and Mel scale, stages `5→6` guard the `N9` axis red light, stages `7→8` govern 15-minute KV-cache budgets, and stages `8→9` enforce real-time streaming synthesis with zero seam clicks. For multi-alarm production fault localization and closed-loop fixes, continue to [Appendix B §22.3.3 (Case-10 Part 2)](22_appendix-guide.md#sec-22-3-3).

---

<a name="sec-21-3"></a>

## 21.3 Single-Source Bilingual Glossary (151 Canonical Terms)

To keep definitions synchronized across chapters with zero duplicate maintenance, all **151 canonical bilingual terms** (including A–Z acronyms, plain-English explanations, common traps, and home chapters) live in two synchronized views:

- **Interactive search (recommended)**: Open the **[Interactive Glossary & Symbol Hub](../site_en/glossary.html)** for instant bilingual filtering, alphabetical jump links, and collision alerts.
- **Markdown source**: [`docs/glossary.md`](../docs/glossary.md#english) catalogs entries `#001–#151` across seven domains covering signal front-ends, codecs, backbones, data and RL, full-duplex dialogue, serving and evaluation, and safety, spatial, and clinical acoustics.

---

<a name="sec-21-4"></a>

## 21.4 Four Core Formula Cheat Cards

<a name="sec-21-4-1"></a>

### 21.4.1 Cheat Card 1: Signal Front-Ends, STFT, Log-Mel & Receptive Field

**(1) Nyquist aliasing, PCM quantization SNR, and audio bitrate**:

$$
\begin{aligned}
f_{\mathrm{alias}}(f, f_s) &= \left\lvert f - \operatorname{round}\!\left(\frac{f}{f_s}\right) f_s \right\rvert, \qquad
\mathrm{SQNR}_{\mathrm{dB}} \approx 6.0206\,B_{\mathrm{bit}} + 1.7609\ \mathrm{dB}, \\
R_{\mathrm{PCM}} &= f_s B_{\mathrm{bit}} C, \qquad
R_{\mathrm{aud}} = f_r \sum_{q=1}^{Q} \log_2 V_q.
\end{aligned} \tag{21-7}
$$

where $f,f_s$ are source and sampling frequencies, $B_{\mathrm{bit}},C$ are bit depth and channel count, and $f_r,Q,V_q$ are token frame rate, codebook depth, and per-layer vocabulary size (8-layer Mimi: $12.5\times 8\times 11=1.1\ \mathrm{kbps}$).

**(2) Complex STFT and clamped Log-Mel spectrogram** (periodic Hann with $50\%$ overlap satisfies linear COLA; matched analysis/synthesis requires $75\%$ overlap or $50\%$ square-root Hann):

$$
\begin{aligned}
X[k,\ell] &= \sum_{n=0}^{N_{\mathrm{win}}-1} x[\ell H + n]\, w_{\mathrm{win}}[n]\, e^{-\mathrm{j} 2\pi k n / N_{\mathrm{fft}}}, \\
\mathbf{M}_{\mathrm{mel}} &= \ln\!\left(\max\!\left(\mathbf{W}_{\mathrm{mel}} \lvert \mathbf{X}\rvert^2,\; \varepsilon_{\mathrm{floor}}\right)\right).
\end{aligned} \tag{21-8}
$$

where $x[\cdot]$ is the waveform, $w_{\mathrm{win}}[n]$ is the window, $N_{\mathrm{win}},H,N_{\mathrm{fft}}$ are window length, hop size, and FFT size, $\mathbf{W}_{\mathrm{mel}}$ is the Mel filterbank matrix, and $\varepsilon_{\mathrm{floor}}$ (typically $10^{-5}$) clamps silence energy.

**(3) Multi-layer 1D convolution receptive field and strict causal left padding** (initialized with $S_0=1, R_0=1$):

$$
S_l = \prod_{j=1}^{l} s_j, \qquad R_l = R_{l-1} + (k_l - 1)\, d_l\, S_{l-1}, \qquad P_{\mathrm{left}}^{(l)} = (k_l - 1)\, d_l, \qquad P_{\mathrm{right}}^{(l)} = 0 \tag{21-9}
$$

where $k_l,s_l,d_l$ are layer-$l$ kernel width, stride, and dilation, $S_l,R_l$ are cumulative stride and receptive field, and $P_{\mathrm{left}}^{(l)},P_{\mathrm{right}}^{(l)}$ are causal left and right padding lengths.

<a name="sec-21-4-2"></a>

### 21.4.2 Cheat Card 2: Neural Codecs, Multi-Stream AR, GQA & 3D TMRoPE

**(1) VQ-VAE straight-through estimator and non-increasing RVQ residual energy**: Expected energy never rises when centroids match conditional means, and a zero codeword guarantees per-sample monotonicity:

$$
\begin{aligned}
\mathbf{r}_{t,0} &= \mathbf{z}_t, \qquad a_{t,q} = \arg\min_{k} \|\mathbf{r}_{t,q-1} - \mathbf{e}_{q,k}\|_2^2, \qquad \mathbf{r}_{t,q} = \mathbf{r}_{t,q-1} - \mathbf{e}_{q,a_{t,q}}, \\
\hat{\mathbf{z}}_t &= \mathbf{z}_t + \operatorname{sg}\!\left[\sum_{q=1}^{Q}\mathbf{e}_{q,a_{t,q}} - \mathbf{z}_t\right], \qquad \mathbb{E}\!\left[\|\mathbf{r}_{t,q}\|_2^2\right] \le \mathbb{E}\!\left[\|\mathbf{r}_{t,q-1}\|_2^2\right].
\end{aligned} \tag{21-10}
$$

where $\mathbf{z}_t,\hat{\mathbf{z}}_t$ are pre- and post-quantization latents, $\mathbf{e}_{q,k}$ is a codebook entry, $\mathbf{r}_{t,q}$ is the stage-$q$ residual, $a_{t,q}$ is the selected index, and $\operatorname{sg}[\cdot]$ is stop-gradient.

**(2) Multi-stream delay-pattern joint probability** (offsets $\Delta_q\in\mathbb{Z}_{\ge 0}$, total steps $T+\Delta_{\max}$, added latency $\Delta_{\max}/f_r$):

$$
P(\mathbf{a}_{1:T,1:Q}) = \prod_{s=1}^{T + \Delta_{\max}} \prod_{q=1}^{Q} P\!\left(a_{s-\Delta_q,\, q} \,\Big|\, \{a_{s'-\Delta_{q'},\, q'} : s' < s\}\right) \tag{21-11}
$$

where $s$ is the schedule step, $T,Q$ are frame length and codebook depth, $\Delta_q$ is layer-$q$ delay offset, and $\Delta_{\max}=\max_q\Delta_q$.

**(3) 1D RoPE relative shift invariance and KV-cache byte ledger** ($\theta_j=\theta_{\mathrm{base}}^{-2(j-1)/d_k}$; pure-text 3D TMRoPE sets $(t,t,t)$ and collapses cleanly to 1D RoPE):

$$
\begin{aligned}
\mathbf{R}(\theta_j m)^\top \mathbf{R}(\theta_j n) &= \mathbf{R}\!\bigl(\theta_j(n - m)\bigr), \\
\mathrm{VRAM}_{\mathrm{KV}} &= 2 \cdot L_{\mathrm{lyr}} \cdot B \cdot n_{\mathrm{kv}} \cdot T \cdot d_k \cdot \frac{b_{\mathrm{kv}}}{8}\ \mathrm{bytes}.
\end{aligned} \tag{21-12}
$$

where $\mathbf{R}(\cdot)$ is a 2D rotation matrix, $m,n$ are query and key positions, and $L_{\mathrm{lyr}},B,n_{\mathrm{kv}},d_k,b_{\mathrm{kv}}$ are layer count, batch size, KV head count, head width, and KV bit width.

<a name="sec-21-4-3"></a>

### 21.4.3 Cheat Card 3: CTC Alignment, OT-CFM Flow Matching & Audio RL

**(1) CTC collapsed path probability and exact logit gradient** ($\beta_t(s)$ follows the exclusive backward convention of Chapter 4):

$$
P(\mathbf{y}\mid \mathbf{X}) = \sum_{\boldsymbol{\pi}\in \mathcal{B}^{-1}(\mathbf{y})} \prod_{t=1}^{T} p_{t,\pi_t}, \qquad \frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{t,k}} = p_{t,k} - \frac{1}{P(\mathbf{y}\mid \mathbf{X})}\sum_{s:\, y'_s = k} \alpha_t(s)\,\beta_t(s) \tag{21-13}
$$

where $p_{t,k},z_{t,k}$ are frame-$t$ label probability and logit, $\alpha_t(s),\beta_t(s)$ are forward and exclusive backward variables, and $\mathbf{y}'$ is the blank-interleaved target sequence.

**(2) OT-CFM straight-line flow matching and Dual-CFG** (forward $\tau\in[0,1]$ maps noise $\mathbf{x}_0$ to data $\mathbf{x}_1$; absorbing discrete diffusion ELBO appears in Appendix C Eq. `(23-20)`):

$$
\begin{aligned}
\mathcal{L}_{\mathrm{CFM}}(\theta) &= \mathbb{E}_{\tau,\mathbf{x}_0,\mathbf{x}_1}\!\left[\big\|\mathbf{v}_\theta(\mathbf{x}_\tau,\tau,\mathbf{c}) - (\mathbf{x}_1 - \mathbf{x}_0)\big\|_2^2\right], \\
\tilde{\mathbf{v}} &= \mathbf{v}(\varnothing,\varnothing) + w_1\bigl(\mathbf{v}(\mathbf{c}_1,\varnothing) - \mathbf{v}(\varnothing,\varnothing)\bigr) + w_2\bigl(\mathbf{v}(\mathbf{c}_1,\mathbf{c}_2) - \mathbf{v}(\mathbf{c}_1,\varnothing)\bigr).
\end{aligned} \tag{21-14}
$$

where $\mathbf{v}_\theta$ is the predicted velocity field, $\mathbf{c}_1,\mathbf{c}_2$ are paired conditioning inputs, and $w_1,w_2\ge 1$ are dual guidance weights.

**(3) DPO, GRPO, GSPO, and DiffRO core objectives** (full proofs in Appendix C §23.1):

$$
\begin{aligned}
\mathcal{L}_{\mathrm{DPO}}(\theta) &= -\mathbb{E}\!\left[\ln \operatorname{sigmoid}\!\left(\beta_{\mathrm{DPO}}\ln\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)} - \beta_{\mathrm{DPO}}\ln\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right)\right], \\
\hat{A}_j &= \frac{r_j - \mu_R}{\sigma_R + \delta}, \qquad s_j(\theta) = \left(\frac{\pi_\theta(y_j\mid x)}{\pi_{\mathrm{old}}(y_j\mid x)}\right)^{1/|y_j|}, \\
\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial z_{t,k}} &= \frac{1}{T_g}\,\tilde{y}_{t,k}\!\left(\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial \tilde{y}_{t,k}} - \sum_{v=1}^{V}\tilde{y}_{t,v}\,\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial \tilde{y}_{t,v}}\right).
\end{aligned} \tag{21-15}
$$

where $y_w,y_l$ are preferred and dispreferred responses, $\beta_{\mathrm{DPO}}$ is inverse temperature, $\mu_R,\sigma_R$ are group mean and std, $s_j(\theta)$ is the GSPO sequence ratio, and $T_g,\tilde{y}_{t,k}$ are Gumbel temperature and soft output probability.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en&embed=1" data-sim-title="Lab 6 Micro-Simulator: Binary GiB VRAM Concurrency & Heterogeneous Quantization">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 6 Binary GiB Concurrency & Three-Subsystem Quantization
      <span class="sim-embed-sub">Tune frame rate, context length, and three-subsystem bit widths to verify H100 concurrency limits and quantization distortion alongside Eq. (21-16) and (21-17)</span>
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

**(1) Roofline arithmetic intensity and HBM bandwidth concurrency ceiling**:

$$
\begin{aligned}
I(M, d_{\mathrm{in}}, d_{\mathrm{out}}) &= \frac{2}{\dfrac{b_w / 8}{M} + \dfrac{b_a}{8}\!\left(\dfrac{1}{d_{\mathrm{in}}} + \dfrac{1}{d_{\mathrm{out}}}\right)} = \frac{16}{\dfrac{b_w}{M} + b_a\!\left(\dfrac{1}{d_{\mathrm{in}}} + \dfrac{1}{d_{\mathrm{out}}}\right)}, \\
C_{\max} &= \left\lfloor \frac{\dfrac{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}}{f_r} - W_{\mathrm{bytes}}}{S \cdot K_{\mathrm{tok}}} \right\rfloor
\end{aligned} \tag{21-16}
$$

where $M$ is batched token count, $b_w,b_a$ are weight and activation bit widths, $d_{\mathrm{in}},d_{\mathrm{out}}$ are linear dimensions, $\eta_{\mathrm{bw}}$ is effective HBM utilization, $W_{\mathrm{bytes}}$ is total weight bytes, and $S,K_{\mathrm{tok}}$ are per-stream context length and KV bytes per token.

**(2) Second-order Hessian quantization loss, KKT bit allocation, and Kingman queueing delay** (proofs in Appendix C §23.5–§23.6):

$$
\begin{aligned}
\mathbb{E}[\Delta\mathcal{L}_l] &\approx \frac{\Delta_l^2}{24}\operatorname{Tr}(\mathbf{H}_l), \qquad
B_l^* = \bar{B} + \frac{1}{2}\log_2\!\left(\frac{\rho_l}{\prod_m \rho_m^{N_m / N_{\mathrm{tot}}}}\right), \\
W_q^{\mathrm{Kingman}} &\approx \frac{\rho_{\mathrm{util}}}{1 - \rho_{\mathrm{util}}}\cdot\frac{c_a^2 + c_s^2}{2}\cdot\mathbb{E}[S].
\end{aligned} \tag{21-17}
$$

where $\Delta_l$ is quantization step, $\operatorname{Tr}(\mathbf{H}_l)$ is Hessian trace, $\bar{B},\rho_l,N_m/N_{\mathrm{tot}}$ are average bit budget, sensitivity density, and parameter share, and $\rho_{\mathrm{util}},c_a^2,c_s^2,\mathbb{E}[S]$ are utilization, arrival/service squared CVs, and mean service time.

**(3) Core audio evaluation metrics and PSD-safe FAD**:

$$
\begin{aligned}
\mathrm{WER} &= \frac{N_S + N_D + N_I}{N_{\mathrm{ref}}}, \qquad \mathrm{SIM\text{-}o} = \frac{\mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{orig}}}{\|\mathbf{e}_{\mathrm{gen}}\|_2 \|\mathbf{e}_{\mathrm{orig}}\|_2}, \\
\mathrm{FAD}_{\mathrm{PSD}} &= \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g) - 2\sum_{k=1}^{d}\sqrt{\lambda_k^+\!\left(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}\right)}.
\end{aligned} \tag{21-18}
$$

where $N_S,N_D,N_I,N_{\mathrm{ref}}$ are edit counts and reference word count, $\mathbf{e}_{\mathrm{gen}},\mathbf{e}_{\mathrm{orig}}$ are generated and raw speaker embeddings, $(\boldsymbol{\mu}_r,\boldsymbol{\Sigma}_r)$ and $(\boldsymbol{\mu}_g,\boldsymbol{\Sigma}_g)$ are real and generated statistics, and $\lambda_k^+=\max(\lambda_k,0)$ guards against negative floating-point roots.

---

<a name="sec-21-5"></a>

## 21.5 Numerical Pitfall Workbook (Standalone Volume III)

> To keep the core appendix concise without spoiling solutions inline, all **15 zero-GPU exercises (`E21-01–E21-15`)** live in Volume III.
>
- **Open full workbook & solutions**: [Appendix A: Global Notation, Tensor Axis Bridge, Glossary & Numerical Traps Workbook (15 exercises)](../exercises_en/ex21_appendix-symbols-math.md)
- **Verify student implementation**: `.venv/bin/python scripts/omni_lab.py check E21-01` or `check appendix_a`
